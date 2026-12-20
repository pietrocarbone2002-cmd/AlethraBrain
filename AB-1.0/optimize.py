import json
import os
import time

import numpy as np
import pandas as pd
import torch

import alethra_model as am
from market_data import CASH_SYMBOL, SOURCE, funding_per_bar, listing_dates, load_market


RESULTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "optimization.json")

MODES = {"long_only": False, "long_short": True}
LOOKBACKS = [50, 100, 200]
SHRINKAGE = [0.25, 1.0]     # walk-forward: pull strength towards the robust initial parameters
REFIT_EVERY = 30            # walk-forward: retrain every 30 days ...
WINDOW = 730                # ... on the last 2 years ...
MIN_WINDOW = 365            # ... (the first window starts with 1 year)

# Training data and the backtest start on 1 January 2018. The walk-forward models trade with the untrained network
# until their first one-year training window is complete, then retrain every 30 days.
# The trading period is split like the simulation (3000 / 1500 / 500 of 5000 bars):
# in-sample 60 % (Binance data), out-of-sample 30 % and forward 10 % (Hyperliquid data).
# Features are scaled with in-sample data only (the training set); the periods up to 90 % are used to choose
# the model (validation), the forward test stays untouched.
TRAINING_START = "2018-01-01"
IN_SAMPLE_SHARE = 0.6
OUT_OF_SAMPLE_SHARE = 0.3
START_CAPITAL = 10000.0
BENCHMARK = "BTC"
WARMUP_BARS = max(LOOKBACKS)                # at least this many bars before the first trade


def periods(index):
    """Positions in the daily index: training start, first trade, end of in-sample / out-of-sample, last day."""
    start = int(index.searchsorted(pd.Timestamp(TRAINING_START)))
    first_trade = start
    end = len(index) - 1
    days = end - first_trade
    in_sample_end = first_trade + round(days * IN_SAMPLE_SHARE)
    out_of_sample_end = first_trade + round(days * (IN_SAMPLE_SHARE + OUT_OF_SAMPLE_SHARE))
    return start, first_trade, in_sample_end, out_of_sample_end, end


def load_hybrid(inputs:list, refresh:bool = False):
    """Daily prices: Binance up to the end of the in-sample period, Hyperliquid after. -> (frame, junction)"""
    return load_market(inputs, lambda index: index[periods(index)[2]], refresh)


def segments(first_trade:int, in_sample_end:int, out_of_sample_end:int, end:int):
    # Each segment starts at the last bar of the previous one, so its return covers exactly its own bars
    return {
        "in_sample": (first_trade, in_sample_end),
        "out_of_sample": (in_sample_end, out_of_sample_end),
        "forward": (out_of_sample_end, end),
        "validation": (first_trade, out_of_sample_end),
    }


def run_optimization(inputs:list, refresh:bool = False, verbose:bool = True):
    frame, junction = load_hybrid(inputs, refresh)
    symbols, raw, filled = am.risky_matrix(frame, inputs)
    START, FIRST_TRADE, in_sample_end, out_of_sample_end, end = periods(frame.index)
    split = segments(FIRST_TRADE, in_sample_end, out_of_sample_end, end)
    # Perpetual funding per day (Binance before the switch, Hyperliquid after); part of training and backtests
    funding = funding_per_bar(frame.index, "1d", inputs, junction, frame)
    schedule = list(range(FIRST_TRADE, end))
    dates = [d.strftime("%Y-%m-%d") for d in frame.index]

    # Features are scaled with in-sample data only (the training set; out-of-sample and forward stay unseen).
    # The RSI signals of every ratio do not depend on the lookback; the RSI layer turns them into a feature.
    signals = am.ratio_signals(raw)
    rsi_scale = am.rsi_scale(signals, START, in_sample_end)
    features = {lb: am.combine_inputs(am.scale_features(am.build_features(raw, lb), START, in_sample_end)[0], signals)
                for lb in LOOKBACKS}

    variants, best, candidates_table = {}, {}, {}
    started = time.perf_counter()
    for mode, allow_short in MODES.items():
        candidates = []

        for lookback in LOOKBACKS:
            torch.manual_seed(0)
            model = am.AlethraNet(allow_short, rsi_scale)
            x_all, available_all = am.model_inputs(features[lookback])
            positions, cash = am.daily_positions(model, x_all, available_all, FIRST_TRADE, end)
            candidates.append({"name": f"Untrained · lookback {lookback}", "kind": "untrained", "lookback": lookback,
                               "positions": positions, "cash": cash, "model": model, "features": features[lookback],
                               "history": []})

        for shrinkage in SHRINKAGE:
            wf = am.walk_forward(features, filled, allow_short, START, end, refit_every=REFIT_EVERY, window=WINDOW,
                                 min_window=MIN_WINDOW, regularization=shrinkage, rsi_scale=rsi_scale,
                                 trade_from=FIRST_TRADE, funding=funding)
            candidates.append({"name": f"Walk-forward · shrinkage {shrinkage}", "kind": "walk_forward",
                               "lookback": wf["lookback"], "positions": wf["positions"], "cash": wf["cash"],
                               "model": wf["model"], "features": wf["features"], "history": wf["history"]})
            if verbose:
                print(f"  {mode}: walk-forward shrinkage {shrinkage} done ({time.perf_counter() - started:.0f}s)")

        for candidate in candidates:
            candidate["result"] = am.backtest_positions(candidate["positions"][:-1], candidate["cash"][:-1], filled,
                                                        schedule, end, split, START_CAPITAL, funding=funding,
                                                        fee=am.FEE)

        # Model selection on the validation period only; the forward test stays untouched
        chosen = max(candidates, key=lambda c: c["result"]["stats"]["validation"]["calmar"] or -np.inf)
        candidates_table[mode] = [{
            "name": c["name"], "kind": c["kind"], "selected": c is chosen,
            "validation": {k: c["result"]["stats"]["validation"][k] for k in ("return", "maxDrawdown", "calmar")},
            "forward": {k: c["result"]["stats"]["forward"][k] for k in ("return", "maxDrawdown", "calmar")},
        } for c in candidates]
        key = f"{mode}|1"
        variants[key] = export_variant(key, mode, chosen, symbols, end, FIRST_TRADE)
        best[mode] = key
        if verbose:
            s = chosen["result"]["stats"]
            print(f"  {mode}: selected '{chosen['name']}'  validation Calmar {s['validation']['calmar']:.2f}  "
                  f"forward {s['forward']['return'] * 100:+.1f}%  (DD {s['forward']['maxDrawdown'] * 100:.1f}%)")

    btc = filled[:, symbols.index(BENCHMARK)]
    benchmark = START_CAPITAL * btc[FIRST_TRADE:] / btc[FIRST_TRADE]

    return {
        "inputs": inputs,
        "source": SOURCE,
        "symbols": symbols,
        "cash": CASH_SYMBOL,
        "fee": am.FEE,
        "features": am.FEATURES,
        "featureNames": am.FEATURE_NAMES,
        "directionFeatures": am.DIRECTION_FEATURES,
        "gateFeatures": am.GATE_FEATURES,
        "frequencies": [1],
        "lookbacks": LOOKBACKS,
        "rsiScale": rsi_scale,
        "trainingStart": START,
        "scaleWindow": [START, in_sample_end],
        "junction": junction.strftime("%Y-%m-%d"),
        "start": FIRST_TRADE,
        "end": int(end),
        "dates": dates,
        "listed": listing_dates(frame),
        "split": {name: list(bounds) for name, bounds in split.items() if name != "validation"},
        "walkForward": {"refitEvery": REFIT_EVERY, "window": WINDOW, "minWindow": MIN_WINDOW, "shrinkage": SHRINKAGE},
        "benchmark": {"label": f"{BENCHMARK} buy & hold", "start": FIRST_TRADE,
                      "equity": [round(float(v), 2) for v in benchmark]},
        "candidates": candidates_table,
        "variants": variants,
        "best": best,
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }


def export_variant(key, mode, candidate, symbols, end, first_trade):
    result = candidate["result"]
    return {
        "key": key,
        "mode": mode,
        "allowShort": MODES[mode],
        "frequency": 1,
        "model": candidate["name"],
        "kind": candidate["kind"],
        "lookback": candidate["lookback"],
        "params": candidate["model"].describe(),
        "history": [{"day": h["day"], "lookback": h["lookback"], "temperature": round(h["temperature"], 3),
                     "halflife": round(h["halflife"], 2), "threshold": round(h["threshold"], 3),
                     "thresholdShort": round(h["thresholdShort"], 3)} for h in candidate["history"]],
        "equity": [round(float(v), 2) for v in result["equity"]],
        "rebalances": {
            "start": first_trade,
            "every": 1,
            "positions": [[round(float(v), 4) for v in p] + [round(float(c), 4)]
                          for p, c in zip(result["positions"], result["cash"])],
        },
        "stats": result["stats"],
        "live": am.live_decision(candidate["model"], candidate["features"], end, symbols),
    }


def simulator_data(inputs:list, results:dict):
    """Features and prices for the live simulator in the dashboard (manual parameters).
    Covers FIRST_TRADE - SMOOTHING_LENGTH ... end, flattened as [day][asset][feature]; NaN -> None."""
    frame = hybrid_frame(inputs, results)
    symbols, raw, filled = am.risky_matrix(frame, inputs)
    (scale_start, scale_end), first_trade = results["scaleWindow"], results["start"]
    first = first_trade - am.SMOOTHING_LENGTH
    funding = funding_per_bar(frame.index, "1d", inputs, pd.Timestamp(results["junction"]), frame)
    return rsi_simulator_data(raw, filled, len(symbols), scale_start, scale_end, first_trade, first,
                              {str(lb): am.scale_features(am.build_features(raw, lb), scale_start, scale_end)[0][first:]
                               for lb in LOOKBACKS}, funding, am.DAYS_PER_YEAR)


def extend_to_latest(inputs:list, results:dict):
    """The trained models end on the day they were made, the market data goes on. Extends the dates, the forward
    period and the benchmark to the latest finished daily candle, so the dashboard's backtests and the current
    allocation are up to date without retraining. The trained variants keep their history ("trainedEnd"); for the
    days after it the dashboard runs their last parameters. Without new data (or offline) nothing changes."""
    try:
        frame, _ = load_market(inputs, lambda index: pd.Timestamp(results["junction"]))
    except Exception as error:
        print(f"Market data not updated ({type(error).__name__}: {error}); using the data of the trained models")
        return results
    dates = [d.strftime("%Y-%m-%d") for d in frame.index]
    known = results["dates"]
    if len(dates) <= len(known) or dates[:len(known)] != known:
        return results
    symbols, _, filled = am.risky_matrix(frame, inputs)
    first_trade, end = results["start"], len(dates) - 1
    btc = filled[:, symbols.index(BENCHMARK)]
    extended = dict(results)
    extended.update({
        "dates": dates,
        "end": end,
        "trainedEnd": results.get("trainedEnd", results["end"]),
        "split": {**results["split"], "forward": [results["split"]["forward"][0], end]},
        "listed": listing_dates(frame),
        "benchmark": {**results["benchmark"],
                      "equity": [round(float(v), 2) for v in START_CAPITAL * btc[first_trade:] / btc[first_trade]]},
    })
    return extended


def hybrid_frame(inputs:list, results:dict):
    """The daily prices the models were made with (same switch day and last day)."""
    frame, _ = load_market(inputs, lambda index: pd.Timestamp(results["junction"]))
    return frame[frame.index <= results["dates"][-1]]


def rsi_simulator_data(raw, filled, assets:int, scale_start:int, scale_end:int, first_trade:int, first:int, features:dict,
                       funding:np.ndarray, periods_per_year:float):
    """Simulator data of the daily bars. The dashboard computes the RSI layer itself from the raw prices
    (whole history, so the RSI is identical to Python), which keeps the RSI lengths adjustable."""
    flat = lambda values: [None if not np.isfinite(v) else round(float(v), 4) for v in values.ravel()]
    return {
        "first": first,
        "smoothing": am.SMOOTHING_LENGTH,
        "startCapital": START_CAPITAL,
        "minTemperature": am.MIN_TEMPERATURE,
        "minHalflife": am.MIN_HALFLIFE,
        "assets": assets,
        "featureCount": len(am.FEATURES),
        "prices": [float(f"{v:.8g}") for v in filled[first_trade:].ravel()],
        "rawPrices": [None if not np.isfinite(v) else float(f"{v:.8g}") for v in raw.ravel()],
        "scaleStart": scale_start,
        "scaleEnd": scale_end,
        "features": {lb: flat(values) for lb, values in features.items()},
        "clip": am.RSI_CLIP,
        # Funding per bar and asset from the first trade on (fraction of the position value, longs pay)
        "funding": [round(float(v), 8) for v in funding[first_trade:].ravel()],
        "periodsPerYear": periods_per_year,
        "riskDefaults": am.RISK_DEFAULTS,
    }


def save(results:dict, path:str = RESULTS_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(results, file, separators=(",", ":"))


def load(path:str = RESULTS_FILE):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as file:
        return json.load(file)


if __name__ == "__main__":
    from settings import INPUTS
    save(run_optimization(INPUTS))
    print(f"Saved to {RESULTS_FILE}")
