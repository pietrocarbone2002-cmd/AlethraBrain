import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd


DATA_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

CASH_SYMBOL = "USDT"
SOURCE = "hybrid-binance-hyperliquid"

# Prices: the in-sample (training) period uses the long Binance spot history, the out-of-sample and forward periods
# (and every live signal) use Hyperliquid, the exchange the trades will run on. At the switch (junction) the Binance
# history of each asset is rescaled to the Hyperliquid price, so the series continue without a jump; all features
# are scale-free (returns, ratios, RSI), so only the returns of each source matter.
# The caches keep every candle once downloaded and afterwards only fetch new ones.
MARKETS = {"BTC": "BTC", "ETH": "ETH", "SOL": "SOL", "NEAR": "NEAR", "INJ": "INJ", "HYPE": "HYPE"}
BINANCE_PAIRS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT", "NEAR": "NEARUSDT", "INJ": "INJUSDT"}

HOUR_MS = 3_600_000
INTERVALS = {"1d": 24}       # hours per candle (AB-1.0 trades daily bars)


def _file(interval:str, source:str = "hyperliquid"):
    return os.path.join(DATA_FOLDER, f"{source}_{interval}.csv")


def _request(payload:dict, attempts:int = 8):
    """Hyperliquid info request; waits and retries when the rate limit is hit (HTTP 429)."""
    for attempt in range(attempts):
        request = urllib.request.Request("https://api.hyperliquid.xyz/info", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json", "User-Agent": "AlethraBrain"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))


def fetch_binance(pair:str, interval:str = "1d", start:int = 0):
    """Closes of a Binance spot pair from `start` (ms) -> Series indexed by the candle open time (UTC)."""
    rows, step = [], INTERVALS[interval] * HOUR_MS
    while True:
        url = f"https://api.binance.com/api/v3/klines?symbol={pair}&interval={interval}&startTime={start}&limit=1000"
        request = urllib.request.Request(url, headers={"User-Agent": "AlethraBrain"})
        with urllib.request.urlopen(request, timeout=30) as response:
            batch = json.loads(response.read())
        if not batch:
            break
        rows += [(row[0], float(row[4])) for row in batch]
        start = batch[-1][0] + step
        if len(batch) < 1000:
            break
        time.sleep(0.2)
    series = pd.Series({pd.Timestamp(t, unit="ms"): close for t, close in rows}, dtype=float)
    return series[~series.index.duplicated()].sort_index()


def fetch_hyperliquid(coin:str, interval:str = "1d", start:int = 0):
    """Closes of a Hyperliquid market from `start` (ms) -> Series indexed by the candle open time (UTC)."""
    rows, step = [], INTERVALS[interval] * HOUR_MS
    end = int(time.time() * 1000)
    while start < end:
        batch = _request({"type": "candleSnapshot", "req": {"coin": coin, "interval": interval, "startTime": start, "endTime": end}})
        if not batch:
            break
        rows += [(candle["t"], float(candle["c"])) for candle in batch]
        start = batch[-1]["t"] + step
        if len(batch) < 500:
            break
        time.sleep(0.1)
    series = pd.Series({pd.Timestamp(t, unit="ms"): close for t, close in rows}, dtype=float)
    return series[~series.index.duplicated()].sort_index()


def _fill_inside(frame:pd.DataFrame):
    # Fill single missing candles inside an asset's history (never before its listing)
    for symbol in frame:
        first = frame[symbol].first_valid_index()
        if first is not None:
            frame.loc[first:, symbol] = frame.loc[first:, symbol].ffill()
    return frame


def update(risky:list, interval:str, refresh:bool = False, source:str = "hyperliquid"):
    """Closes of the risky assets for one interval, cached in data/<source>_<interval>.csv.
    Only candles after the cached ones are downloaded (refresh = download everything again)."""
    path = _file(interval, source)
    if source == "binance":
        risky = [symbol for symbol in risky if symbol in BINANCE_PAIRS]
    cached = None
    if not refresh and os.path.exists(path):
        cached = pd.read_csv(path, index_col="date", parse_dates=True)
    columns = {}
    for symbol in risky:
        old = cached[symbol].dropna() if cached is not None and symbol in cached else None
        start = 0 if old is None or len(old) < 3 else int(old.index[-3].timestamp() * 1000)
        print(f"{source.capitalize()} {interval} candles of {symbol}...")
        new = (fetch_binance(BINANCE_PAIRS[symbol], interval, start) if source == "binance"
               else fetch_hyperliquid(MARKETS[symbol], interval, start))
        if old is None or old.empty:
            columns[symbol] = new
        else:
            columns[symbol] = pd.concat([old[old.index < new.index.min()], new]) if len(new) else old

    frame = pd.DataFrame(columns)
    hours = INTERVALS[interval]
    now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    frame = frame[frame.index + pd.Timedelta(hours=hours) <= now]            # only finished candles
    frame = frame.reindex(pd.date_range(frame.index.min(), frame.index.max(), freq=f"{hours}h"))
    frame = _fill_inside(frame)
    frame.index.name = "date"
    os.makedirs(DATA_FOLDER, exist_ok=True)
    frame.to_csv(path)
    return frame


def load_source(source:str, inputs:list, interval:str, needed:pd.Timestamp = None, refresh:bool = False):
    """Risky closes of one source (only the assets it lists), from the cache or updated when `needed` is missing."""
    risky = [symbol for symbol in inputs if symbol != CASH_SYMBOL and (source != "binance" or symbol in BINANCE_PAIRS)]
    path = _file(interval, source)
    frame = None
    if not refresh and os.path.exists(path):
        frame = pd.read_csv(path, index_col="date", parse_dates=True)
        if not set(risky) <= set(frame.columns) or (needed is not None and frame.index.max() < needed):
            frame = None
    if frame is None:
        frame = update(risky, interval, refresh, source)
    return frame[risky].copy()


def stitch(history:pd.DataFrame, live:pd.DataFrame, junction:pd.Timestamp, inputs:list, hours:int):
    """Binance history up to the junction, Hyperliquid from the junction on (per asset at the earliest at its
    Hyperliquid listing). The history is rescaled to the Hyperliquid price at the switch, so returns stay intact.
    Assets without Binance history at the switch use Hyperliquid only."""
    columns = {}
    for symbol in [s for s in inputs if s != CASH_SYMBOL]:
        hl = live[symbol].dropna() if symbol in live else pd.Series(dtype=float)
        old = history[symbol].dropna() if symbol in history else pd.Series(dtype=float)
        if hl.empty:
            columns[symbol] = old
            continue
        switch = max(junction, hl.index[0])
        if switch not in old.index or switch not in hl.index:
            columns[symbol] = hl
            continue
        factor = hl[switch] / old[switch]
        columns[symbol] = pd.concat([old[old.index < switch] * factor, hl[hl.index >= switch]])
    frame = pd.DataFrame(columns)
    frame = frame.reindex(pd.date_range(frame.index.min(), frame.index.max(), freq=f"{hours}h"))
    frame = _fill_inside(frame)
    frame.index.name = "date"
    if CASH_SYMBOL in inputs:
        frame[CASH_SYMBOL] = 1.0
    return frame[[symbol for symbol in inputs]]


def load_market(inputs:list, junction_of, refresh:bool = False):
    """Daily closes for the inputs (index = UTC day, NaN before listing, USDT = 1), Binance before the junction and
    Hyperliquid after. `junction_of(index)` returns the switch day for the full daily index. -> (frame, junction)"""
    yesterday = pd.Timestamp(datetime.now(timezone.utc).date() - timedelta(days=1))
    live = load_source("hyperliquid", inputs, "1d", yesterday, refresh)
    history = load_source("binance", inputs, "1d", None, refresh)
    index = pd.date_range(min(live.index.min(), history.index.min()), live.index.max(), freq="D")
    junction = pd.Timestamp(junction_of(index))
    if history.index.max() < junction:
        history = load_source("binance", inputs, "1d", junction, refresh)
    frame = stitch(history, live, junction, inputs, 24)
    return frame[frame.index <= live.index.max()], junction


# --- Funding (perpetual futures) ---------------------------------------------------------------------
# Rates as paid per funding event: Hyperliquid hourly, Binance every 8 hours. A long position pays the rate times
# its value (shorts receive it). Before an asset had a Binance perpetual, the standard rate of 0.01 % per 8 hours
# (the interest part of the funding formula) is assumed.
DEFAULT_FUNDING_8H = 0.0001
FUNDING_START = {"binance": 1500000000000, "hyperliquid": 0}


def fetch_funding(source:str, symbol:str, start:int):
    """Funding events from `start` (ms) -> Series indexed by time, rate per event."""
    rows = []
    end = int(time.time() * 1000)
    while start < end:
        if source == "binance":
            url = (f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={BINANCE_PAIRS[symbol]}"
                   f"&startTime={start}&limit=1000")
            request = urllib.request.Request(url, headers={"User-Agent": "AlethraBrain"})
            with urllib.request.urlopen(request, timeout=30) as response:
                batch = [(row["fundingTime"], float(row["fundingRate"])) for row in json.loads(response.read())]
            full = 1000
        else:
            batch = [(row["time"], float(row["fundingRate"]))
                     for row in _request({"type": "fundingHistory", "coin": MARKETS[symbol], "startTime": start})]
            full = 500
        if not batch:
            break
        rows += batch
        start = batch[-1][0] + 1
        if len(batch) < full:
            break
        time.sleep(0.6 if source == "hyperliquid" else 0.2)
    series = pd.Series({pd.Timestamp(t, unit="ms"): rate for t, rate in rows}, dtype=float)
    return series[~series.index.duplicated()].sort_index()


def load_funding_source(source:str, symbols:list, needed:pd.Timestamp = None, refresh:bool = False):
    """Funding events of one source in long format (time, symbol, rate), cached in data/funding_<source>.csv."""
    path = os.path.join(DATA_FOLDER, f"funding_{source}.csv")
    symbols = [s for s in symbols if source != "binance" or s in BINANCE_PAIRS]
    cached = None
    if not refresh and os.path.exists(path):
        cached = pd.read_csv(path, parse_dates=["time"])
        complete = set(symbols) <= set(cached["symbol"]) and (needed is None or cached["time"].max() >= needed)
        if complete:
            return cached
    frame = cached if cached is not None else pd.DataFrame(columns=["time", "symbol", "rate"])
    os.makedirs(DATA_FOLDER, exist_ok=True)
    for symbol in symbols:
        old = frame[frame["symbol"] == symbol]
        start = FUNDING_START[source] if old.empty else int(old["time"].max().timestamp() * 1000) + 1
        print(f"{source.capitalize()} funding of {symbol}...")
        new = fetch_funding(source, symbol, start)
        parts = [p for p in (frame, pd.DataFrame({"time": new.index, "symbol": symbol, "rate": new.values})) if len(p)]
        frame = pd.concat(parts, ignore_index=True).drop_duplicates(["time", "symbol"])
        frame = frame.sort_values(["symbol", "time"]).reset_index(drop=True)
        frame.to_csv(path, index=False)            # saved after every asset, so an interruption loses little
    return frame


def funding_per_bar(index:pd.DatetimeIndex, interval:str, inputs:list, junction:pd.Timestamp, prices:pd.DataFrame):
    """Funding paid per bar and asset (fraction of the position value, positive = longs pay): sum of the events
    inside each bar [open, open + hours). Binance before the price switch of each asset, Hyperliquid after
    (same switch as the prices of this interval); the standard rate where no perpetual existed. -> [bars, assets]"""
    risky = [s for s in inputs if s != CASH_SYMBOL]
    hours = INTERVALS[interval]
    hl_prices = load_source("hyperliquid", inputs, interval)
    now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None))
    binance = load_funding_source("binance", risky, min(junction, now - pd.Timedelta(days=2)))
    hyper = load_funding_source("hyperliquid", risky, index[-1])
    edges = index.append(pd.DatetimeIndex([index[-1] + pd.Timedelta(hours=hours)]))
    out = np.zeros((len(index), len(risky)))
    default = DEFAULT_FUNDING_8H * hours / 8
    for k, symbol in enumerate(risky):
        live_prices = prices[symbol].dropna()
        hl = hyper[hyper["symbol"] == symbol].set_index("time")["rate"]
        bn = binance[binance["symbol"] == symbol].set_index("time")["rate"]
        listed = hl_prices[symbol].first_valid_index()
        switch = max(junction, listed) if listed is not None else pd.Timestamp.max
        events = pd.concat([bn[bn.index < switch], hl[hl.index >= switch]]).sort_index()
        bars = np.searchsorted(edges.values, events.index.values, side="right") - 1
        valid = (bars >= 0) & (bars < len(index))
        np.add.at(out[:, k], bars[valid], events.values[valid])
        # Bars without any funding source: standard rate (an exchange would have charged roughly that)
        first_event = events.index.min() if len(events) else pd.Timestamp.max
        out[index < first_event, k] = default
        if len(live_prices) == 0:
            out[:, k] = 0.0
    return out


def listing_dates(frame:pd.DataFrame):
    return {symbol: frame[symbol].first_valid_index().strftime("%Y-%m-%d") for symbol in frame}


if __name__ == "__main__":
    prices, switch = load_market(["BTC", "ETH", "HYPE", "SOL", "USDT", "NEAR", "INJ"], lambda index: index[len(index) // 2])
    print(f"Binance until {switch.date()}, Hyperliquid after")
    print(prices.tail(3))
    print(listing_dates(prices))
    print(f"{len(prices)} days, gaps filled: {int(np.isnan(prices.values).sum())} NaN values before listings")
