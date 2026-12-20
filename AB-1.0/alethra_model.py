import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from brain_data import FilteringMatrix
from market_data import CASH_SYMBOL


# "rsi" is computed inside the network (RSI layer) from the ratio signals; its column in the feature array is a
# placeholder (0 where the asset is listed).
FEATURES = ["rsi", "abs_sharpe", "trend", "momentum", "efficiency", "vol_regime", "drawdown", "state"]
FEATURE_NAMES = {
    "rsi": "RSI layer (EMA signal of the RSI of every ratio, incl. USD)",
    "abs_sharpe": "Absolute strength (Ratio Analysis vs. USDT)",
    "trend": "Trend",
    "momentum": "Momentum",
    "efficiency": "Trend Efficiency",
    "vol_regime": "Volatility Regime",
    "drawdown": "Drawdown",
    "state": "Regime State",
}
# Trend-following: the direction comes only from these features, with positive weights that sum to 1,
# so an uptrend always means long and a downtrend always short. The optimizer can only choose
# which trend signals matter most, it cannot switch trend following off or invert it.
DIRECTION_FEATURES = ["rsi", "abs_sharpe", "trend", "momentum", "efficiency", "drawdown", "state"]
# Trend gate: how clean a trend is (weights >= 0) plus the volatility regime (free sign).
# When the gate closes, capital moves to cash instead of into a position.
TREND_FEATURES = ["efficiency", "trend", "abs_sharpe"]
GATE_FEATURES = TREND_FEATURES + ["vol_regime"]

FEE = 0.00045           # 0.045 % of the traded value (Hyperliquid base taker fee)
DAYS_PER_YEAR = 365
REGULARIZATION = 0.05   # L2 pull towards the initial (prior) parameters, limits overfitting
MIN_TEMPERATURE = 0.1   # prevents hard all-or-nothing allocations
SMOOTHING_LENGTH = 40   # days of history used by the signal smoothing (EMA kernel length)
MIN_HALFLIFE = 2.0      # the smoothing can never be switched off completely (daily whipsaw)
ULCER_EPSILON = 0.02    # keeps the Martin ratio stable

# RSI layer: RSI (Wilder) of every ratio of an asset (vs. every other asset and vs. USD), smoothed by an EMA = signal.
# Lengths are fixed settings of the trained models (adjustable in the dashboard); steepness and neutral zones are learned.
RSI_LENGTH = 14
RSI_SIGNAL = 10
RSI_STEEPNESS = 4.0     # long/short: p = sigmoid(k * x), x = (signal - 50) / 50
RSI_NEUTRAL = 0.10      # long/short: p within 0.5 +- 0.10 (0.40 ... 0.60) = no clear trend -> 0
RSI_NEUTRAL_LONG = 0.0  # long only: f = max(0, x - zone) / (1 - zone)
RSI_CLIP = 5.0

# Risk controls (applied to the network's positions; all off by default, adjustable in the dashboard):
#   maxWeight   cap per asset (fraction of equity, 1 = off)
#   volTarget   annual volatility target of the portfolio (0 = off), estimated from the last volWindow bars
#   btcFilter   reduction of altcoin longs while BTC is below its EMA (btcLength bars), 0 = off
#   ddBrake     drawdown of the strategy from which the exposure is cut to ddExposure (0 = off)
RISK_DEFAULTS = {"maxWeight": 1.0, "volTarget": 0.0, "volWindow": 30, "btcFilter": 0.0, "btcLength": 100,
                 "ddBrake": 0.0, "ddExposure": 0.5,
                 "minPosition": 0.01}     # positions below 1 % of the capital go to cash (not worth a trade)


# ---------------------------------------------------------------------------------------------
# Features (one row per day, only using data up to that day)
# ---------------------------------------------------------------------------------------------

def rolling_sum(x, window:int):
    cumulative = np.cumsum(np.insert(x, 0, 0.0, axis=0), axis=0)
    out = np.full(x.shape, np.nan)
    out[window - 1:] = cumulative[window:] - cumulative[:-window]
    return out


def rolling_std(x, window:int):
    mean = rolling_sum(x, window) / window
    mean_sq = rolling_sum(x * x, window) / window
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))


def rsi_series(values:np.ndarray, length:int, signal:int):
    """RSI (Wilder: RMA of gains and losses, seeded with their simple mean) and its EMA signal
    (seeded with the simple mean of the first `signal` RSI values). NaN before enough history."""
    rsi = np.full(len(values), np.nan)
    out = np.full(len(values), np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    if len(finite) == 0:
        return rsi, out
    s0 = int(finite[0])
    v = values[s0:]
    if len(v) <= length + signal:
        return rsi, out
    change = np.diff(v)
    gains, losses = np.maximum(change, 0.0), np.maximum(-change, 0.0)
    gain, loss = gains[:length].mean(), losses[:length].mean()
    r = np.full(len(v), np.nan)
    for t in range(length, len(v)):
        if t > length:
            gain = (gain * (length - 1) + gains[t - 1]) / length
            loss = (loss * (length - 1) + losses[t - 1]) / length
        r[t] = (50.0 if gain == 0 else 100.0) if loss == 0 else 100.0 - 100.0 / (1.0 + gain / loss)
    e = np.full(len(v), np.nan)
    alpha = 2.0 / (signal + 1)
    first = length + signal - 1
    e[first] = r[length:first + 1].mean()
    for t in range(first + 1, len(v)):
        e[t] = alpha * r[t] + (1 - alpha) * e[t - 1]
    rsi[s0:], out[s0:] = r, e
    return rsi, out


def ratio_signals(prices:np.ndarray, length:int = RSI_LENGTH, signal:int = RSI_SIGNAL, with_rsi:bool = False):
    """Centered RSI signal x = (EMA(RSI) - 50) / 50 in [-1, 1] of every ratio of every asset:
    [days, assets, assets + 1]; slot j < assets = asset priced in asset j (NaN on the diagonal), last slot = vs. USD."""
    days, n = prices.shape
    x = np.full((days, n, n + 1), np.nan)
    raw = np.full((days, n, n + 1), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(n):
            for j in range(n + 1):
                if j == i:
                    continue
                ratio = prices[:, i] / prices[:, j] if j < n else prices[:, i]
                r, e = rsi_series(ratio, length, signal)
                x[:, i, j] = (e - 50.0) / 50.0
                raw[:, i, j] = r
    return (x, raw) if with_rsi else x


def rsi_scale(signals:np.ndarray, start:int, end:int):
    """In-sample standard deviation of the average raw ratio signal per asset: the RSI layer output is divided by it,
    so its direction weight is comparable to the other (standardized) features."""
    window = signals[start:end]
    count = np.isfinite(window).sum(-1)
    average = np.where(count > 0, np.nansum(window, -1) / np.maximum(count, 1), np.nan)
    scale = float(np.nanstd(average))
    return scale if scale > 0 else 1.0


def combine_inputs(features:np.ndarray, signals:np.ndarray):
    """Network input: [days, assets, features + ratios (signal, NaN where missing) + ratios (1 = signal exists)]."""
    return np.concatenate([features, signals, np.isfinite(signals).astype(float)], axis=-1)


def asset_features(p:np.ndarray, lookback:int, fm:FilteringMatrix):
    """Features of one asset over its own history (no NaN inside p). Returns [days, 7] without the RSI column."""
    days = len(p)
    out = np.full((days, 7), np.nan)
    if days <= lookback + 1:
        return out
    returns = np.concatenate([[0.0], p[1:] / p[:-1] - 1])
    log_p = np.log(p)

    abs_sharpe = fm.rolling(fm.sharpe_ratio, returns[1:], lookback)

    # Rolling OLS slope of the log price over lookback + 1 points
    w = lookback + 1
    t = np.arange(days, dtype=float)
    s_t, s_y = rolling_sum(t, w), rolling_sum(log_p, w)
    s_ty, s_tt = rolling_sum(t * log_p, w), rolling_sum(t * t, w)
    trend = (w * s_ty - s_t * s_y) / (w * s_tt - s_t ** 2) * DAYS_PER_YEAR

    momentum = np.full(days, np.nan)
    momentum[lookback:] = log_p[lookback:] - log_p[:-lookback]

    path = rolling_sum(np.abs(np.concatenate([[0.0], np.diff(p)])), lookback)
    net = np.full(days, np.nan)
    net[lookback:] = p[lookback:] - p[:-lookback]
    efficiency = net / path

    vol_regime = np.log(rolling_std(returns, 20) / rolling_std(returns, lookback))
    drawdown = p / pd.Series(p).rolling(w).max().to_numpy() - 1

    state = np.where((efficiency >= 0.15) & (momentum > np.log(1.05)), 1.0,
                     np.where((efficiency <= -0.15) & (momentum < np.log(0.95)), -1.0, 0.0))

    out[:] = np.column_stack([abs_sharpe, trend, momentum, efficiency, vol_regime, drawdown, state])
    out[:lookback] = np.nan
    return out


def build_features(prices:np.ndarray, lookback:int):
    """prices: [days, assets] of the risky assets, NaN before an asset was listed.
    Returns features [days, assets, len(FEATURES)]; NaN where an asset has less than `lookback` days of history."""
    fm = FilteringMatrix()
    days, n = prices.shape
    features = np.full((days, n, len(FEATURES)), np.nan)

    for i in range(n):
        first = int(np.argmax(np.isfinite(prices[:, i])))
        features[first:, i, 1:] = asset_features(prices[first:, i], lookback, fm)

    features[:, :, 0] = 0.0          # RSI layer: computed inside the network from the ratio signals

    # An asset is only usable once all its features exist
    features[~np.isfinite(features).all(axis=-1)] = np.nan
    return features


def available_mask(features:np.ndarray):
    return np.isfinite(features[..., :len(FEATURES)]).all(axis=-1)


def scale_features(features:np.ndarray, start:int, end:int):
    """Divide by the in-sample standard deviation (no centering, so the sign keeps its meaning: up vs. down)."""
    with np.errstate(invalid="ignore"):
        scales = np.nanstd(features[start:end].reshape(-1, features.shape[-1]), axis=0)
    scales[scales == 0] = 1.0
    return np.clip(features / scales, -5, 5), scales


# ---------------------------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------------------------

class AlethraNet(nn.Module):
    """Hybrid output layer: every listed asset gets its own long / short / flat decision.

    direction s   = smoothed trend features with positive weights (uptrend -> long, downtrend -> short)
    gate g        = how clean the trend is (separate threshold + volatility weight for shorts)
    budget w      = softmax over all listed assets of |s| / T (high T: equal weight, low T: concentrated)
    position      = w * g * side(s), USDT gets whatever the gates leave unused

    The initial parameters reproduce a robust equal-weight trend-following portfolio;
    training may only move away from it where that pays off (and is pulled back towards it)."""

    def __init__(self, allow_short:bool, rsi_scale:float = 1.0):
        super().__init__()
        self.allow_short = allow_short
        # RSI layer: activation per ratio, then the average over the ratios of an asset replaces the relative strength.
        # Long only: f = max(0, x - zone) / (1 - zone). Long/short: p = sigmoid(k x), neutral zone around p = 0.5.
        self.rsi_length, self.rsi_signal = RSI_LENGTH, RSI_SIGNAL
        self.register_buffer("rsi_scale", torch.tensor(float(rsi_scale)))
        self.log_rsi_steepness = nn.Parameter(torch.tensor(math.log(RSI_STEEPNESS)))
        self.rsi_neutral = nn.Parameter(torch.tensor(RSI_NEUTRAL))
        self.rsi_neutral_long = nn.Parameter(torch.tensor(RSI_NEUTRAL_LONG))
        # Direction: softmax of these raw values gives positive weights that sum to 1 (start: all equal)
        self.direction_raw = nn.Parameter(torch.zeros(len(DIRECTION_FEATURES)))
        self.log_scale = nn.Parameter(torch.tensor(math.log(2.0)))
        # Trend gate: trend cleanliness (>= 0) and volatility regime (free).
        # Shorts get their own threshold and volatility weight: crashes are usually turbulent.
        self.w_trend = nn.Parameter(torch.tensor([1.0, 0.5, 0.5]))
        self.w_volatility = nn.Parameter(torch.tensor(-0.2))
        self.threshold = nn.Parameter(torch.tensor(0.5))
        self.w_volatility_short = nn.Parameter(torch.tensor(-0.2))
        self.threshold_short = nn.Parameter(torch.tensor(0.5))
        self.log_sharpness = nn.Parameter(torch.tensor(math.log(3.0)))
        # Budget softmax: starts close to equal weight
        self.log_temperature = nn.Parameter(torch.tensor(math.log(5.0)))
        # Signal smoothing: learned half-life of the EMA (at least MIN_HALFLIFE days, against daily whipsaw)
        self.log_halflife = nn.Parameter(torch.tensor(math.log(3.0)))
        self.direction_index = [FEATURES.index(name) for name in DIRECTION_FEATURES]
        self.trend_index = [FEATURES.index(name) for name in TREND_FEATURES]
        self.volatility_index = FEATURES.index("vol_regime")

    @property
    def w_direction(self):
        return torch.softmax(self.direction_raw, 0)

    @property
    def temperature(self):
        return MIN_TEMPERATURE + self.log_temperature.exp()

    @property
    def halflife(self):
        return MIN_HALFLIFE + self.log_halflife.exp()

    def project(self):
        """Projected gradient descent: trend cleanliness can only open the gate, never close it."""
        with torch.no_grad():
            self.w_trend.clamp_(min=0.0)
            self.rsi_neutral.clamp_(0.0, 0.45)
            self.rsi_neutral_long.clamp_(0.0, 0.9)

    def rsi_layer(self, signals:torch.Tensor, mask:torch.Tensor):
        """signals, mask: [..., assets, ratios] -> RSI feature [..., assets] (activation per ratio, then the average)."""
        if self.allow_short:
            s = 2 * torch.sigmoid(self.log_rsi_steepness.exp() * signals) - 1           # 2p - 1 in (-1, 1)
            h = 2 * self.rsi_neutral                                                    # zone in units of 2p - 1
            active = torch.sign(s) * torch.relu(s.abs() - h) / (1 - h)
        else:
            z = self.rsi_neutral_long
            active = torch.relu(signals - z) / (1 - z)
        count = mask.sum(-1)
        average = (active * mask).sum(-1) / count.clamp_min(1)
        return torch.clamp(average / self.rsi_scale, -RSI_CLIP, RSI_CLIP)

    def prior_penalty(self, prior:dict):
        return sum(((parameter - prior[name]) ** 2).sum() for name, parameter in self.named_parameters())

    def smooth(self, values:torch.Tensor):
        """Causal EMA along the time axis (dim 0): each step only uses itself and earlier steps."""
        decay = torch.exp(-math.log(2.0) / self.halflife)
        kernel = decay ** torch.arange(SMOOTHING_LENGTH, dtype=values.dtype)
        kernel = (kernel / kernel.sum()).flip(0)                        # oldest ... newest
        padded = torch.cat([values[:1].expand(SMOOTHING_LENGTH - 1, *values.shape[1:]), values], 0)
        return (padded.unfold(0, SMOOTHING_LENGTH, 1) * kernel).sum(-1)

    def forward(self, x:torch.Tensor, available:torch.Tensor = None, warmup:int = 0):
        """x: [K, assets, features] for consecutive days (0 where unavailable), available: [K, assets] bool.
        The first `warmup` days only feed the smoothing and are dropped from the output.
        -> positions [K - warmup, assets] (signed), cash [K - warmup], internals"""
        if available is None:
            available = torch.ones(x.shape[:-1], dtype=torch.bool)
        f = len(FEATURES)
        ratios = (x.shape[-1] - f) // 2
        rsi = self.rsi_layer(x[..., f:f + ratios], x[..., f + ratios:])
        x = torch.cat([rsi[..., None], x[..., 1:f]], -1)
        direction = self.smooth(self.log_scale.exp() * (x[..., self.direction_index] @ self.w_direction))[warmup:]
        clean = self.smooth(x[..., self.trend_index].abs() @ self.w_trend)[warmup:]
        volatility = self.smooth(x[..., self.volatility_index])[warmup:]
        available = available[warmup:]

        if self.allow_short:
            short_side = direction < 0
            w_volatility = torch.where(short_side, self.w_volatility_short, self.w_volatility)
            threshold = torch.where(short_side, self.threshold_short, self.threshold)
            side = torch.tanh(2 * direction)            # ~ +1 long, ~ -1 short
            strength = direction.abs()
        else:
            w_volatility, threshold = self.w_volatility, self.threshold
            side = torch.sigmoid(4 * direction)         # long only: ~1 in uptrends, ~0 in downtrends
            strength = direction
        trendiness = clean + w_volatility * volatility
        gate = torch.sigmoid(self.log_sharpness.exp() * (trendiness - threshold))

        # Capital budget per listed asset; divide by the temperature before masking (keeps gradients finite)
        budget = torch.softmax((strength / self.temperature).masked_fill(~available, -1e9), dim=-1)
        budget = budget * available.any(-1, keepdim=True)
        positions = budget * gate * side
        cash = 1 - positions.abs().sum(-1)
        internals = {"direction": direction, "trendiness": trendiness, "gate": gate, "budget": budget, "side": side,
                     "rsi": rsi[warmup:]}
        return positions, cash, internals

    def describe(self):
        return {
            "direction": {name: float(w) for name, w in zip(DIRECTION_FEATURES, self.w_direction.detach())},
            "scale": float(self.log_scale.detach().exp()),
            "gate": {**{name: float(w) for name, w in zip(TREND_FEATURES, self.w_trend.detach())},
                     "vol_regime": float(self.w_volatility.detach())},
            "volatilityShort": float(self.w_volatility_short.detach()),
            "threshold": float(self.threshold.detach()),
            "thresholdShort": float(self.threshold_short.detach()),
            "sharpness": float(self.log_sharpness.detach().exp()),
            "temperature": float(self.temperature.detach()),
            "halflife": float(self.halflife.detach()),
            "rsiLength": self.rsi_length,
            "rsiSignal": self.rsi_signal,
            "rsiSteepness": float(self.log_rsi_steepness.detach().exp()),
            "rsiNeutral": float(self.rsi_neutral.detach()),
            "rsiNeutralLong": float(self.rsi_neutral_long.detach()),
            **RISK_DEFAULTS,
        }


# ---------------------------------------------------------------------------------------------
# Differentiable backtest
# ---------------------------------------------------------------------------------------------

def simulate(positions:torch.Tensor, prices:torch.Tensor, schedule:list, end:int, funding:torch.Tensor = None):
    """Hold the positions set at the close of each rebalancing day until the next one.
    Positions are fixed share amounts in between (they drift with the prices, shorts included).
    funding [days, assets]: paid per bar by longs (received by shorts), on the position value at the rebalance.
    Returns the daily equity from schedule[0] to `end` (start value 1) and the turnover per rebalance."""
    starts = torch.tensor(schedule)
    stops = torch.tensor(schedule[1:] + [end])
    lengths = stops - starts
    horizon = int(lengths.max())
    h = torch.arange(1, horizon + 1)
    valid = h[None, :] <= lengths[:, None]                                   # [K, H]
    index = torch.minimum(starts[:, None] + h[None, :], stops[:, None])     # [K, H]

    growth = prices[index] / prices[starts][:, None, :]                     # [K, H, N]
    move = growth - 1
    if funding is not None:
        paid = torch.cumsum(funding, 0)
        move = move - (paid[index] - paid[starts][:, None, :])                 # funding since the rebalance
    path = (1 + (positions[:, None, :] * move).sum(-1)).clamp_min(1e-6)        # [K, H]
    path_end = path[torch.arange(len(schedule)), lengths - 1]

    drifted = positions * growth[torch.arange(len(schedule)), lengths - 1] / path_end[:, None]
    previous = torch.cat([torch.zeros_like(positions[:1]), drifted[:-1]])
    turnover = (positions - previous).abs().sum(-1)
    fee_factor = 1 - FEE * turnover

    period_log = torch.log(fee_factor * path_end)
    start_level = torch.exp(torch.cat([torch.zeros(1), torch.cumsum(period_log, 0)[:-1]]))
    equity = (start_level * fee_factor)[:, None] * path
    return torch.cat([torch.ones(1), equity[valid]]), turnover, previous


def martin(equity:torch.Tensor):
    """Training objective: annual log return / Ulcer index (root mean square of all drawdowns).
    Drawdown-focused like Calmar, but uses every drawdown instead of only the worst one,
    which gives smoother gradients and less fitting to a single crash."""
    years = (len(equity) - 1) / DAYS_PER_YEAR
    annual = torch.log(equity[-1]) / years
    drawdown = 1 - equity / torch.cummax(equity, 0).values
    ulcer = torch.sqrt((drawdown ** 2).mean())
    return annual / (ulcer + ULCER_EPSILON)


# ---------------------------------------------------------------------------------------------
# Training + evaluation
# ---------------------------------------------------------------------------------------------

def model_inputs(features:np.ndarray):
    """Combined inputs (combine_inputs) with NaN (asset / ratio not listed yet) -> network input (NaN replaced by 0)
    and availability mask."""
    available = torch.tensor(available_mask(features))
    x = torch.tensor(np.nan_to_num(features, nan=0.0), dtype=torch.float32)
    return x, available


def fit(model:AlethraNet, x, available, prices, schedule:list, end:int, epochs:int, prior:dict, lr:float = 0.03,
        warmup:int = 0, regularization:float = REGULARIZATION, funding:torch.Tensor = None):
    """Gradient ascent on the Martin ratio of the window `schedule` (minus an L2 pull towards `prior`).
    x may start `warmup` days before the window (history for the signal smoothing).
    Keeps the parameters with the best objective and returns that objective."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best, state, curve = -math.inf, None, []
    for _ in range(epochs):
        positions, _, _ = model(x, available, warmup)
        equity, _, _ = simulate(positions, prices, schedule, end, funding)
        score = martin(equity)
        objective = score - regularization * model.prior_penalty(prior)
        curve.append(float(score.detach()))
        # Remember the parameters that produced the best objective (before they are updated)
        if float(objective.detach()) > best:
            best = float(objective.detach())
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        optimizer.zero_grad()
        (-objective).backward()
        optimizer.step()
        model.project()
    model.load_state_dict(state)
    return best, curve


def snapshot(model:AlethraNet):
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def daily_positions(model:AlethraNet, x_all, available_all, first:int, last:int):
    """Positions for the days first..last (inclusive), with history for the smoothing."""
    span = slice(first - SMOOTHING_LENGTH, last + 1)
    with torch.no_grad():
        positions, cash, _ = model(x_all[span], available_all[span], SMOOTHING_LENGTH)
    return positions.numpy(), cash.numpy()


def walk_forward(features:dict, prices:np.ndarray, allow_short:bool, start:int, end:int,
                 refit_every:int = 30, window:int = 730, min_window:int = 365, first_epochs:int = 250,
                 refit_epochs:int = 60, selection_window:int = 180, regularization:float = REGULARIZATION,
                 verbose:bool = False, rsi_scale:float = 1.0, trade_from:int = None, funding:np.ndarray = None):
    """Walk-forward training with daily rebalancing.
    Training data starts at `start`. Trading starts at `trade_from` (default: after the first `min_window` days);
    until the first training window is complete the untrained network (robust prior) trades.
    Every `refit_every` days the network is retrained on the last `window` days (at least `min_window`)
    and then trades the following days with these parameters, so every trade is out-of-sample.
    Each retraining starts from the previous parameters, but is pulled towards the robust initial parameters
    (shrinkage with strength `regularization`), so the parameters cannot drift away step by step.
    One model per lookback runs in parallel; after each retraining the one with the best Martin ratio over the
    previous `selection_window` days of its own (out-of-sample) trading is used."""
    p_all = torch.tensor(prices, dtype=torch.float32)
    f_all = torch.tensor(funding, dtype=torch.float32) if funding is not None else None
    first_fit = start + min_window
    first_trade = first_fit if trade_from is None else min(trade_from, first_fit)
    refits = list(range(first_fit, end + 1, refit_every))
    days = end - first_trade + 1
    n = prices.shape[1]

    candidates = {}
    for lookback, feats in features.items():
        x_all, available_all = model_inputs(feats)
        torch.manual_seed(0)
        model = AlethraNet(allow_short, rsi_scale)
        prior = snapshot(model)
        positions, cash, fits, models = np.zeros((days, n)), np.zeros(days), [], []
        if first_trade < first_fit:
            # Not enough data to train yet: the untrained network (prior) trades
            pos, c = daily_positions(model, x_all, available_all, first_trade, first_fit - 1)
            positions[:first_fit - first_trade], cash[:first_fit - first_trade] = pos, c
        for k, t in enumerate(refits):
            schedule = list(range(max(start, t - window), t))
            first = schedule[0] - SMOOTHING_LENGTH          # include history for the smoothing
            x, available = x_all[first:t], available_all[first:t]
            score, _ = fit(model, x, available, p_all, schedule, t, first_epochs if k == 0 else refit_epochs,
                           prior, warmup=SMOOTHING_LENGTH, regularization=regularization, funding=f_all)
            last = min(t + refit_every, end + 1) - 1
            pos, c = daily_positions(model, x_all, available_all, t, last)
            positions[t - first_trade:last - first_trade + 1] = pos
            cash[t - first_trade:last - first_trade + 1] = c
            fits.append(score)
            models.append(model.describe())
            if verbose and k % 12 == 0:
                print(f"    lookback {lookback:3d}  refit {k + 1:3d}/{len(refits)}  window score {score:6.2f}")
        with torch.no_grad():
            equity, _, _ = simulate(torch.tensor(positions[:-1], dtype=torch.float32), p_all, list(range(first_trade, end)),
                                    end, f_all)
        candidates[lookback] = {"positions": positions, "cash": cash, "fits": fits, "params": models,
                                "equity": equity.numpy(), "model": model, "features": feats}

    # Adaptive lookback: pick the candidate that traded best over the previous selection window
    chosen, history = [], []
    lookbacks = list(candidates)
    for k, t in enumerate(refits):
        i = t - first_trade
        if i < 30:
            scores = {lb: candidates[lb]["fits"][k] for lb in lookbacks}
        else:
            scores = {}
            for lb in lookbacks:
                e = torch.tensor(candidates[lb]["equity"][max(0, i - selection_window):i + 1])
                scores[lb] = float(martin(e / e[0]))
        best = max(scores, key=scores.get)
        chosen.append(best)
        history.append({"day": t, "lookback": best, "scores": {str(lb): round(s, 3) for lb, s in scores.items()},
                        **candidates[best]["params"][k]})

    positions, cash = np.zeros((days, n)), np.zeros(days)
    if first_trade < first_fit:
        # Before the first training: the untrained network with the shortest lookback (the others lack history)
        shortest = candidates[min(candidates)]
        positions[:first_fit - first_trade] = shortest["positions"][:first_fit - first_trade]
        cash[:first_fit - first_trade] = shortest["cash"][:first_fit - first_trade]
    for k, t in enumerate(refits):
        hold = slice(t - first_trade, min(t + refit_every, end + 1) - first_trade)
        positions[hold] = candidates[chosen[k]]["positions"][hold]
        cash[hold] = candidates[chosen[k]]["cash"][hold]
    final = candidates[chosen[-1]]
    return {"first_trade": first_trade, "refits": refits, "positions": positions, "cash": cash, "history": history,
            "model": final["model"], "features": final["features"], "lookback": chosen[-1]}


def segment_stats(days:np.ndarray, equity:np.ndarray, first:int, last:int):
    mask = (days >= first) & (days <= last)
    e = equity[mask]
    n = len(e) - 1
    total = e[-1] / e[0] - 1
    cagr = (e[-1] / e[0]) ** (DAYS_PER_YEAR / n) - 1 if e[-1] > 0 else -1.0
    drawdown = float((e / np.maximum.accumulate(e) - 1).min())
    r = e[1:] / e[:-1] - 1
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return {
        "first": int(first), "last": int(last),
        "return": float(total),
        "cagr": float(cagr),
        "maxDrawdown": drawdown,
        "calmar": float(cagr / abs(drawdown)) if drawdown < 0 else None,
        "omega": float(gains / losses) if losses > 0 else None,
    }


def ema(values:np.ndarray, length:int):
    """EMA seeded with the first value (NaN before the series starts)."""
    out = np.full(len(values), np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    if len(finite) == 0:
        return out
    alpha, e = 2.0 / (length + 1), values[finite[0]]
    for t in range(finite[0], len(values)):
        if np.isfinite(values[t]):
            e = alpha * values[t] + (1 - alpha) * e
        out[t] = e
    return out


def risk_controls(positions:np.ndarray, raw:np.ndarray, first:int, params:dict, periods_per_year:float, btc:int = 0):
    """Position cap, BTC filter, volatility targeting and minimum position for the bars first, first + 1, ...
    raw: prices of the whole history (NaN before listing). Same calculation as the dashboard simulator."""
    p = dict(RISK_DEFAULTS, **(params or {}))
    out = np.clip(positions, -p["maxWeight"], p["maxWeight"])
    rows = np.arange(first, first + len(out))
    if p["btcFilter"] > 0:
        prices = raw[:, btc]
        down = (prices < ema(prices, int(p["btcLength"])))[rows]
        alt = np.ones(out.shape[1], dtype=bool)
        alt[btc] = False
        cut = down[:, None] & alt[None, :] & (out > 0)
        out = np.where(cut, out * (1 - p["btcFilter"]), out)
    if p["volTarget"] > 0:
        window = int(p["volWindow"])
        with np.errstate(invalid="ignore", divide="ignore"):
            returns = raw[1:] / raw[:-1] - 1
        returns = np.vstack([np.full((1, raw.shape[1]), np.nan), returns])
        # Annualized volatility of each asset over the last `window` returns (population std, finite values only)
        sigma = np.zeros_like(out)
        for k, t in enumerate(rows):
            r = returns[max(1, t - window + 1):t + 1]
            mask = np.isfinite(r)
            count = mask.sum(0)
            values = np.where(mask, r, 0.0)
            mean = values.sum(0) / np.maximum(count, 1)
            variance = np.where(mask, (values - mean) ** 2, 0.0).sum(0) / np.maximum(count, 1)
            sigma[k] = np.where(count >= 2, np.sqrt(variance), 0.0)
        sigma *= np.sqrt(periods_per_year)
        portfolio = (np.abs(out) * sigma).sum(1)
        scale = np.where(portfolio > 0, np.minimum(1.0, p["volTarget"] / np.where(portfolio > 0, portfolio, 1)), 1.0)
        out = out * scale[:, None]
    if p["minPosition"] > 0:
        # Tiny positions are not traded: e.g. 0.5 % BTC + 99.5 % cash -> 100 % cash
        out = np.where(np.abs(out) < p["minPosition"], 0.0, out)
    return out


def backtest_loop(targets:np.ndarray, prices:np.ndarray, funding:np.ndarray = None, fee:float = FEE, delay:int = 0,
                  brake:float = 0.0, exposure:float = 0.5):
    """Bar-by-bar backtest (same as the dashboard): targets [bars, assets] decided at each close (after the drawdown
    brake), executed `delay` bars later, drifting with the prices, fee on the turnover, funding on the held positions.
    prices / funding cover the same bars. -> dict with equity (start 1), executed positions and totals"""
    days, n = targets.shape
    equity = np.ones(days)
    decided = np.zeros_like(targets)
    executed = np.zeros_like(targets)
    previous, peak = np.zeros(n), 1.0
    trades = reallocations = 0
    fees = paid = 0.0
    for t in range(days - 1):
        peak = max(peak, equity[t])
        braked = brake > 0 and equity[t] / peak - 1 <= -brake
        decided[t] = targets[t] * (exposure if braked else 1.0)
        p = decided[t - delay] if t >= delay else np.zeros(n)
        executed[t] = p
        change = np.abs(p - previous)
        turnover = change.sum()
        trades += int((change > 0.01).sum())
        reallocations += int((change > 0.01).any())
        growth = prices[t + 1] / prices[t]
        cost = float((p * funding[t + 1]).sum()) if funding is not None else 0.0
        path = max(1 + float((p * (growth - 1)).sum()) - cost, 1e-6)
        fees += fee * turnover * equity[t]
        paid += cost * equity[t] * (1 - fee * turnover)
        equity[t + 1] = equity[t] * (1 - fee * turnover) * path
        previous = p * growth / path
    return {"equity": equity, "executed": executed, "trades": trades, "reallocations": reallocations,
            "fees": fees, "funding": paid}


def backtest_positions(positions:np.ndarray, cash:np.ndarray, prices:np.ndarray, schedule:list, end:int,
                       segments:dict, start_capital:float = 10000.0, funding:np.ndarray = None, fee:float = FEE,
                       delay:int = 0, params:dict = None, raw:np.ndarray = None, periods_per_year:float = DAYS_PER_YEAR):
    """Backtest of the network's positions (one row per day of the daily `schedule`) with drift, fees, funding,
    the risk controls of `params` (needs `raw` prices) and an optional execution delay."""
    first = schedule[0]
    days = np.arange(first, end + 1)
    targets = np.vstack([positions, np.zeros((1, positions.shape[1]))])       # last bar: no new decision needed
    p = dict(RISK_DEFAULTS, **(params or {}))
    if raw is not None:
        targets = risk_controls(targets, raw, first, p, periods_per_year)
    run = backtest_loop(targets, prices[first:end + 1], None if funding is None else funding[first:end + 1], fee, delay,
                        p["ddBrake"], p["ddExposure"])
    equity = run["equity"] * start_capital
    held = run["executed"][:-1]
    cash_held = 1 - np.abs(held).sum(1)
    stats = {
        "overall": segment_stats(days, equity, first, end),
        **{name: segment_stats(days, equity, a, b) for name, (a, b) in segments.items()},
        "rebalances": len(schedule),
        "reallocations": run["reallocations"],
        "trades": run["trades"],
        "fees": float(run["fees"] * start_capital),
        "funding": float(run["funding"] * start_capital),
        "avgCash": float(cash_held.mean()),
        "cashShare": float((cash_held > 0.5).mean()),
        "shortShare": float((held < -0.01).any(axis=1).mean()),
    }
    return {"days": days, "equity": equity, "positions": held, "cash": cash_held, "stats": stats}


def live_decision(model:AlethraNet, features:np.ndarray, day:int, symbols:list):
    """All intermediate values of the network for one day (shown in the output hover panels)."""
    x, available = model_inputs(features[day - SMOOTHING_LENGTH:day + 1])
    with torch.no_grad():
        positions, cash, internals = model(x, available, SMOOTHING_LENGTH)
    take = lambda name: [round(float(v), 5) for v in internals[name][0]]
    return {
        "day": int(day),
        "symbols": symbols,
        "available": [bool(v) for v in available[-1]],
        "features": [[round(float(v), 4) for v in row[:len(FEATURES)]] for row in x[-1]],
        "direction": take("direction"),
        "trendiness": take("trendiness"),
        "gate": take("gate"),
        "budget": take("budget"),
        "side": take("side"),
        "rsi": take("rsi"),
        "positions": [round(float(v), 5) for v in positions[0]],
        "cash": round(float(cash[0]), 5),
        "temperature": float(model.temperature.detach()),
        "halflife": float(model.halflife.detach()),
    }


def risky_matrix(frame:pd.DataFrame, inputs:list):
    """Returns the risky symbols, their prices (NaN before listing, for the features)
    and gap-free prices for the simulation (constant before listing, so an unlisted asset never moves)."""
    symbols = [symbol for symbol in inputs if symbol != CASH_SYMBOL]
    raw = frame[symbols].to_numpy(dtype=float)
    filled = frame[symbols].bfill().to_numpy(dtype=float)
    return symbols, raw, filled
