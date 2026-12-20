"""Settings shared by the dashboard (main.py) and the Hyperliquid trader (trade.py).

STANDARD_PARAMS are the inputs each strategy trades. The factory values below can be replaced from the dashboard:
"Save" in the Inputs panel writes user_settings.json next to this file, which overrides them (no code changes).
"Factory" in the Inputs panel deletes the saved inputs of a strategy again."""

import json
import os

USER_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_settings.json")

# Assets of the portfolio; USDT is the cash
INPUTS = ["BTC", "ETH", "HYPE", "SOL", "USDT", "NEAR", "INJ"]

# Factory inputs per strategy (manual parameters, adjustable in the panel).
# Direction weights are raw slider values; the model uses their shares.
FACTORY_PARAMS = {
    # Your tuning in the dashboard, 2026-12-20 10:56: score +2 (Mid), x763 on the whole backtest, max DD -44.5 %,
    # out-of-sample +253 %, forward +60 %. thresholdShort / volatilityShort / rsiSteepness / rsiNeutral are not used
    # without shorting.
    "long_only": {
        "lookback": 50,
        "temperature": 0.1,
        "halflife": 6,
        "scale": 6,
        "threshold": -0.35,
        "thresholdShort": 2.95,
        "sharpness": 2.3369,
        "gate": {
            "efficiency": 0,
            "trend": 0.8,
            "abs_sharpe": 1.5,
            "vol_regime": -0.9
        },
        "volatilityShort": -2,
        "direction": {
            "rsi": 0.44,
            "abs_sharpe": 0.02,
            "trend": 0.44,
            "momentum": 0.07,
            "efficiency": 0,
            "drawdown": 0.69,
            "state": 0.34
        },
        "rsiLength": 36,
        "rsiSignal": 34,
        "rsiSteepness": 4,
        "rsiNeutral": 0.1,
        "rsiNeutralLong": 0.21,
        "maxWeight": 1,
        "volTarget": 2.15,
        "volWindow": 9,
        "btcFilter": 0.9,
        "btcLength": 30,
        "ddBrake": 0.21,
        "ddExposure": 1
    },
    # Parameter search 2026-12-08 (1.34 million combinations, 1d): the most robust combination with score >= 2 ("Mid")
    # and >= 10,000x on the whole backtest. Score +3, 34,465x, max DD -37.7 %, out-of-sample +811 % (DD -31.5 %).
    # long_short · tuned on 1d · 2026-12-08 20:36
    "long_short": {
        "lookback": 50,
        "temperature": 0.1,
        "halflife": 1,
        "scale": 6,
        "threshold": 0,
        "thresholdShort": 4,
        "sharpness": 20,
        "gate": {
            "efficiency": 0.8897,
            "trend": 0.2021,
            "abs_sharpe": 0.1836,
            "vol_regime": -1.1851
        },
        "volatilityShort": -2.9254,
        "direction": {
            "rsi": 0.7908,
            "abs_sharpe": 0.4045,
            "trend": 0,
            "momentum": 0.7372,
            "efficiency": 0,
            "drawdown": 0.93,
            "state": 0.86
        },
        "rsiLength": 39,
        "rsiSignal": 6,
        "rsiSteepness": 16.8164,
        "rsiNeutral": 0,
        "rsiNeutralLong": 0,
        "maxWeight": 1,
        "volTarget": 1.6,
        "volWindow": 27,
        "btcFilter": 1,
        "btcLength": 35,
        "ddBrake": 0.45,
        "ddExposure": 0.7
    },
}
# Previous long/short standard (your tuning, 2026-12-08 16:08):
    # # Tuned on 1d (2026-12-08, 16:08). Direction shares: RSI 19 %, absolute strength 16 %, trend 3 %, momentum 20 %,
    # # trend efficiency 1 %, drawdown 16 %, state 26 %
    # "long_short": {
    #     "lookback": 50,
    #     "temperature": 0.10,
    #     "halflife": 1.0,
    #     "scale": 6.0,
    #     "threshold": 0.25,
    #     "thresholdShort": 3.30,
    #     "sharpness": 20.0,
    #     "gate": {"efficiency": 0.05, "trend": 0.35, "abs_sharpe": 0.45, "vol_regime": -0.40},
    #     "volatilityShort": -2.60,
    #     "direction": {"rsi": 0.73, "abs_sharpe": 0.62, "trend": 0.12, "momentum": 0.77,
    #                   "efficiency": 0.04, "drawdown": 0.62, "state": 1.0},
    #     # RSI layer (long/short: sigmoid, neutral zone off = 0.50-0.50)
    #     "rsiLength": 42, "rsiSignal": 6, "rsiSteepness": 17.1, "rsiNeutral": 0.0, "rsiNeutralLong": 0.0,
    # },



def saved_params():
    """Inputs saved from the dashboard ({mode: params}); empty when nothing was saved or the file is unreadable."""
    try:
        with open(USER_FILE, encoding="utf-8") as file:
            saved = json.load(file)
        return {mode: params for mode, params in saved.items() if mode in FACTORY_PARAMS and isinstance(params, dict)}
    except (OSError, ValueError):
        return {}


def save_params(mode:str, params:dict = None):
    """Saves the inputs of one strategy (None = back to the factory inputs). Written to a temporary file first,
    so an interruption never leaves a broken file. Updates STANDARD_PARAMS of this process too."""
    if mode not in FACTORY_PARAMS:
        raise ValueError(f"unknown strategy {mode!r}")
    saved = saved_params()
    if params is None:
        saved.pop(mode, None)
    else:
        saved[mode] = params
    if saved:
        with open(USER_FILE + ".tmp", "w", encoding="utf-8") as file:
            json.dump(saved, file, indent=4)
        os.replace(USER_FILE + ".tmp", USER_FILE)
    elif os.path.exists(USER_FILE):
        os.remove(USER_FILE)
    STANDARD_PARAMS[mode] = {**FACTORY_PARAMS[mode], **saved.get(mode, {})}
    return STANDARD_PARAMS[mode]


# What the dashboard shows as "Standard" and what trade.py trades: the factory inputs, overridden by the saved ones
STANDARD_PARAMS = {mode: {**params, **saved_params().get(mode, {})} for mode, params in FACTORY_PARAMS.items()}

# Strategy the dashboard opens with
START_MODE = "long_only"
