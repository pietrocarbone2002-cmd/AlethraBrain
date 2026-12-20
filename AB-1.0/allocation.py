"""Today's AB-1.0 allocation for a set of manual parameters (settings.STANDARD_PARAMS), computed in Python.

Same calculation as the dashboard (simulator.js: Simulator.variant = forward pass, risk controls, backtest for
the drawdown brake), but on the latest finished daily candle instead of the last day of the trained models.
Used by trade.py; run it directly to print the allocation:

    python allocation.py [long_only | long_short]
"""

import math
import sys

import numpy as np
import pandas as pd

import alethra_model as am
import optimize
from market_data import funding_per_bar, load_market
from settings import INPUTS, STANDARD_PARAMS


# Keys older parameter sets may miss (same defaults as the dashboard's PARAM_DEFAULTS in app.js)
PARAM_DEFAULTS = {"rsiLength": am.RSI_LENGTH, "rsiSignal": am.RSI_SIGNAL, "rsiSteepness": am.RSI_STEEPNESS,
                  "rsiNeutral": am.RSI_NEUTRAL, "rsiNeutralLong": am.RSI_NEUTRAL_LONG, **am.RISK_DEFAULTS}


def _rsi_feature(raw:np.ndarray, params:dict, allow_short:bool, scale_start:int, scale_end:int):
    """RSI layer per day and asset: activation of every ratio signal, averaged, divided by the in-sample scale."""
    signals = am.ratio_signals(raw, int(params["rsiLength"]), int(params["rsiSignal"]))
    scale = am.rsi_scale(signals, scale_start, scale_end)
    if allow_short:
        s = 2 / (1 + np.exp(-params["rsiSteepness"] * signals)) - 1
        h = 2 * params["rsiNeutral"]
        active = np.sign(s) * np.maximum(0.0, np.abs(s) - h) / (1 - h)
    else:
        z = params["rsiNeutralLong"]
        active = np.maximum(0.0, signals - z) / (1 - z)
    finite = np.isfinite(signals)
    count = finite.sum(-1)
    total = np.where(finite, active, 0.0).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        average = np.where(count > 0, total / np.maximum(count, 1) / scale, 0.0)
    return np.clip(average, -am.RSI_CLIP, am.RSI_CLIP)


def _smooth(series:np.ndarray, halflife:float):
    """Causal EMA over the last SMOOTHING_LENGTH rows, padded with the first row (like simulator.js / AlethraNet)."""
    length = am.SMOOTHING_LENGTH
    decay = math.exp(-math.log(2.0) / halflife)
    kernel = decay ** np.arange(length)
    kernel = (kernel / kernel.sum())[::-1]                           # oldest ... newest
    padded = np.concatenate([np.repeat(series[:1], length - 1, axis=0), series], axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(padded, length, axis=0)   # [rows, assets, length]
    return windows @ kernel


def _forward(features:np.ndarray, rsi:np.ndarray, params:dict, allow_short:bool):
    """Network forward pass for every row: positions [rows, assets] (signed), like Simulator.forward."""
    available = np.isfinite(features).all(-1)
    x = np.nan_to_num(features, nan=0.0)
    weights = np.array([params["direction"].get(name, 0.0) for name in am.DIRECTION_FEATURES], dtype=float)
    weights = weights / (weights.sum() or 1.0)
    columns = [rsi if name == "rsi" else x[..., am.FEATURES.index(name)] for name in am.DIRECTION_FEATURES]
    direction = params["scale"] * sum(w * c for w, c in zip(weights, columns))
    clean = sum(params["gate"][name] * np.abs(x[..., am.FEATURES.index(name)]) for name in am.TREND_FEATURES)
    volatility = x[..., am.FEATURES.index("vol_regime")]

    direction = _smooth(direction, params["halflife"])
    clean = _smooth(clean, params["halflife"])
    volatility = _smooth(volatility, params["halflife"])

    short_side = allow_short & (direction < 0)
    w_volatility = np.where(short_side, params["volatilityShort"], params["gate"]["vol_regime"])
    threshold = np.where(short_side, params["thresholdShort"], params["threshold"])
    gate = 1 / (1 + np.exp(-params["sharpness"] * (clean + w_volatility * volatility - threshold)))
    side = np.tanh(2 * direction) if allow_short else 1 / (1 + np.exp(-4 * direction))
    strength = np.abs(direction) if allow_short else direction

    logits = np.where(available, strength / params["temperature"], -np.inf)
    top = logits.max(-1, keepdims=True)
    budget = np.where(available, np.exp(logits - np.where(np.isfinite(top), top, 0.0)), 0.0)
    total = budget.sum(-1, keepdims=True)
    budget = np.divide(budget, total, out=np.zeros_like(budget), where=total > 0)
    return budget * gate * side


def current_allocation(mode:str = "long_only", params:dict = None, last_day:str = None, refresh:bool = False):
    """Allocation for the close of the last finished day (or `last_day`, e.g. to compare with the dashboard).
    -> {"day", "mode", "weights": {symbol: signed share of the equity}, "cash", "braked"}"""
    if mode not in optimize.MODES:
        raise ValueError(f"mode must be one of {list(optimize.MODES)}")
    allow_short = optimize.MODES[mode]
    params = {**PARAM_DEFAULTS, **(params or STANDARD_PARAMS[mode])}
    results = optimize.load()
    if results is None or results.get("inputs") != INPUTS:
        raise RuntimeError("results/optimization.json is missing or made for other assets: run main.py once")

    # Daily prices with the same Binance -> Hyperliquid switch as the trained models, up to the last finished day
    junction = pd.Timestamp(results["junction"])
    frame, _ = load_market(INPUTS, lambda index: junction, refresh)
    if last_day is not None:
        frame = frame[frame.index <= pd.Timestamp(last_day)]
    symbols, raw, filled = am.risky_matrix(frame, INPUTS)
    first_trade, end = results["start"], len(frame) - 1
    scale_start, scale_end = results["scaleWindow"]
    first = first_trade - am.SMOOTHING_LENGTH

    features = am.scale_features(am.build_features(raw, int(params["lookback"])), scale_start, scale_end)[0]
    rsi = _rsi_feature(raw, params, allow_short, scale_start, scale_end)
    positions = _forward(features[first:], rsi[first:], params, allow_short)[am.SMOOTHING_LENGTH:]
    targets = am.risk_controls(positions, raw, first_trade, params, am.DAYS_PER_YEAR)

    # Drawdown brake: depends on the strategy's own equity curve, so the whole history is backtested
    braked = False
    if params["ddBrake"] > 0:
        funding = funding_per_bar(frame.index, "1d", INPUTS, junction, frame)
        run = am.backtest_loop(targets, filled[first_trade:end + 1], funding[first_trade:end + 1], am.FEE, 0,
                               params["ddBrake"], params["ddExposure"])
        equity = run["equity"]
        braked = equity[-1] / equity.max() - 1 <= -params["ddBrake"]

    # The minimum position is part of risk_controls (before the drawdown brake), exactly as in the backtest
    live = targets[-1] * (params["ddExposure"] if braked else 1.0)
    weights = {symbol: float(w) for symbol, w in zip(symbols, live)}
    return {"day": frame.index[-1].strftime("%Y-%m-%d"), "mode": mode, "weights": weights,
            "cash": float(1 - np.abs(live).sum()), "braked": bool(braked)}


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):          # Windows consoles: see trade.py
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    allocation = current_allocation(sys.argv[1] if len(sys.argv) > 1 else "long_only")
    print(f"AB-1.0 · {allocation['mode']} · close of {allocation['day']}" + (" · drawdown brake on" if allocation["braked"] else ""))
    for symbol, weight in sorted(allocation["weights"].items(), key=lambda item: -abs(item[1])):
        side = "long " if weight > 0.0005 else "short" if weight < -0.0005 else "flat "
        print(f"  {symbol:5s} {side} {abs(weight) * 100:6.2f} %")
    print(f"  USDT  cash  {allocation['cash'] * 100:6.2f} %")
