import numpy as np
import pandas as pd

from market_data import CASH_SYMBOL


class FilteringMatrix:

    def __init__(self, risk_free_rate:float = 0.0, omega_threshold:float = 0.0, periods_per_year:int = 365):
        # risk_free_rate and omega_threshold are annual rates, converted to per-period values
        self.periods_per_year = periods_per_year
        self.rf = risk_free_rate / periods_per_year
        self.omega_threshold = omega_threshold / periods_per_year

    @staticmethod
    def returns_from_prices(prices):
        prices = np.asarray(prices, dtype=float)
        return np.diff(prices) / prices[:-1]

    # The ratios work on the last axis, so they accept a single return series
    # or a 2D array of windows (one window per row) for rolling calculations.

    def sharpe_ratio(self, returns):
        excess = np.asarray(returns, dtype=float) - self.rf
        mean = excess.mean(axis=-1)
        std = excess.std(axis=-1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = mean / std * np.sqrt(self.periods_per_year)
        return np.where(std == 0, np.nan, ratio)[()]

    def sortino_ratio(self, returns):
        excess = np.asarray(returns, dtype=float) - self.rf
        mean = excess.mean(axis=-1)
        downside_deviation = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2, axis=-1))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = mean / downside_deviation * np.sqrt(self.periods_per_year)
        return np.where(downside_deviation == 0, np.inf, ratio)[()]

    def omega_ratio(self, returns):
        diff = np.asarray(returns, dtype=float) - self.omega_threshold
        gains = np.sum(np.maximum(diff, 0.0), axis=-1)
        losses = np.sum(np.maximum(-diff, 0.0), axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = gains / losses
        return np.where(losses == 0, np.inf, ratio)[()]

    def rolling(self, ratio, returns, lookback:int):
        # Returns one value per price: index t uses the `lookback` returns ending at price t
        returns = np.asarray(returns, dtype=float)
        result = np.full(returns.size + 1, np.nan)
        if 1 < lookback <= returns.size:
            windows = np.lib.stride_tricks.sliding_window_view(returns, lookback)
            result[lookback:] = ratio(windows)
        return result


# "direction" tells whether a higher value is better (+1) or worse (-1) for a long position
REGIME_METRICS = [
    {"key": "trend", "name": "Trend", "format": "percent", "direction": 1,
     "description": "Annualized slope of the log price (linear regression over the lookback)."},
    {"key": "momentum", "name": "Momentum", "format": "percent", "direction": 1,
     "description": "Price change over the lookback window."},
    {"key": "efficiency", "name": "Trend Efficiency", "format": "signed", "direction": 1,
     "description": "Net move divided by the total path (Kaufman). ±1 = clean trend, 0 = choppy / mean-reverting."},
    {"key": "volatility", "name": "Volatility Regime", "format": "ratio", "direction": -1,
     "description": "Volatility of the last 20 days vs. the whole lookback. Above 1 = turbulent phase."},
    {"key": "drawdown", "name": "Drawdown", "format": "percent", "direction": 1,
     "description": "Distance of the current price from the highest price in the lookback window."},
    {"key": "state", "name": "Regime State", "format": "state", "direction": 1,
     "description": "Detected market phase from momentum and trend efficiency: uptrend +1, sideways 0, downtrend −1."},
]

STATE_NAMES = {1: "uptrend", 0: "sideways", -1: "downtrend"}


def downsample(values, points:int = 40):
    values = np.asarray(values, dtype=float)
    idx = np.linspace(0, len(values) - 1, min(points, len(values))).round().astype(int)
    return [round(float(v), 6) for v in values[idx]]


def regime_metrics(prices, lookback:int):
    p = prices[-(lookback + 1):]
    returns = np.diff(p) / p[:-1]
    slope = np.polyfit(np.arange(len(p)), np.log(p), 1)[0]
    momentum = p[-1] / p[0] - 1
    path = np.abs(np.diff(p)).sum()
    efficiency = (p[-1] - p[0]) / path if path else 0.0
    volatility = returns[-20:].std() / returns.std() if returns.std() else 1.0

    state = 0
    if efficiency >= 0.15 and momentum > 0.05:
        state = 1
    elif efficiency <= -0.15 and momentum < -0.05:
        state = -1

    return {
        "trend": float(np.exp(slope * 365) - 1),
        "momentum": float(momentum),
        "efficiency": float(efficiency),
        "volatility": float(volatility),
        "drawdown": float(p[-1] / p.max() - 1),
        "state": state,
        "stateName": STATE_NAMES[state],
    }


def pair_metrics(base_prices, quote_prices, lookback:int, fm:FilteringMatrix):
    # Ratio = base priced in quote (e.g. ETH/BTC = how many BTC one ETH costs, BTC/USDT = BTC price)
    ratio = base_prices[-(lookback + 1):] / quote_prices[-(lookback + 1):]
    returns = fm.returns_from_prices(ratio)
    return {
        "change": float(ratio[-1] / ratio[0] - 1),
        "sharpe": float(fm.sharpe_ratio(returns)),
    }


def compute_display_data(frame:pd.DataFrame, lookback:int = 100):
    """Analysis of the last day, shown in the hover panels of the network."""
    fm = FilteringMatrix()
    inputs = list(frame.columns)

    assets, regime = [], {}
    for symbol in inputs:
        p = frame[symbol].dropna().to_numpy(dtype=float)
        window = p[-(lookback + 1):]
        regime[symbol] = regime_metrics(p, lookback)
        assets.append({
            "symbol": symbol,
            "cash": symbol == CASH_SYMBOL,
            "listed": frame[symbol].first_valid_index().strftime("%Y-%m-%d"),
            "price": float(p[-1]),
            "change": float(window[-1] / window[0] - 1),
            "spark": downsample(window),
        })

    pairs = []
    for base in inputs:
        for quote in inputs:
            if base != quote:
                both = frame[[base, quote]].dropna()
                pairs.append({"base": base, "quote": quote,
                              **pair_metrics(both[base].to_numpy(), both[quote].to_numpy(), lookback, fm)})

    return {
        "lookback": lookback,
        "date": frame.index[-1].strftime("%Y-%m-%d"),
        "assets": assets,
        "pairs": pairs,
        "regimeMetrics": REGIME_METRICS,
        "regime": regime,
    }
