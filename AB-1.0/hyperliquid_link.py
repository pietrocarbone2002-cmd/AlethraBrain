"""Connection between AB-1.0 and a Hyperliquid account, used by the dashboard (Hyperliquid window, Rebalance now)
and by trade.py.

    settings      read_settings / write_settings: AB-1.0/.env (never committed; see .env.example)
    connection    check_connection: is the API wallet approved for the account on this network?
    account       snapshot: account value, positions, weights and the account value history
    rebalancing   rebalance_plan (dry run) and execute_plan (orders); every live rebalance is logged
    schedule      schedule: the last and the next daily close, the last rebalance

The API wallet signs the orders. It can trade but cannot withdraw. Only the AB-1.0 coins are touched; other
positions in the account stay as they are."""

import json
import os
import re
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(HERE, ".env")
LOG_FILE = os.path.join(HERE, "logs", "rebalances.jsonl")

DEFAULTS = {"HL_NETWORK": "testnet", "HL_ACCOUNT_ADDRESS": "", "HL_API_PRIVATE_KEY": "", "AB1_MODE": "long_only",
            "AB1_CAPITAL_SHARE": "1.0", "AB1_LEVERAGE": "2", "AB1_MIN_TRADE_USD": "11", "AB1_SLIPPAGE": "0.01"}
FLAT_WEIGHT = 0.0005            # below 0.05 % a target counts as flat (the 1 % minimum position comes from the model)
ADDRESS = re.compile(r"^0x[0-9a-fA-F]{40}$")
PRIVATE_KEY = re.compile(r"^(0x)?[0-9a-fA-F]{64}$")


# --- settings (.env) ---------------------------------------------------------------------------------

def read_settings(path:str = ENV_FILE) -> dict:
    """The connection settings: .env, then the environment (as trade.py always did), then the defaults."""
    values = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    values[key.strip()] = value.strip().strip('"').strip("'")
    raw = {key: values.get(key, os.environ.get(key, default)).strip() for key, default in DEFAULTS.items()}
    return {
        "network": "mainnet" if raw["HL_NETWORK"].lower() == "mainnet" else "testnet",
        "account": raw["HL_ACCOUNT_ADDRESS"],
        "key": raw["HL_API_PRIVATE_KEY"],
        "mode": raw["AB1_MODE"] if raw["AB1_MODE"] in ("long_only", "long_short") else "long_only",
        "share": min(1.0, max(0.0, float(raw["AB1_CAPITAL_SHARE"] or 1))),
        "leverage": int(raw["AB1_LEVERAGE"] or 2),
        "minTrade": float(raw["AB1_MIN_TRADE_USD"] or 11),
        "slippage": float(raw["AB1_SLIPPAGE"] or 0.01),
    }


def write_settings(updates:dict, path:str = ENV_FILE):
    """Sets KEY=VALUE lines in .env (other lines and comments stay); value None removes the line.
    The file is readable by the user only."""
    lines = open(path, encoding="utf-8").read().splitlines() if os.path.exists(path) else [
        "# AB-1.0 connection to Hyperliquid (written by the dashboard; never commit this file)"]
    done = set()
    out = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in updates:
            done.add(key)
            if updates[key] is not None:
                out.append(f"{key}={updates[key]}")
            continue
        out.append(line)
    out += [f"{key}={value}" for key, value in updates.items() if key not in done and value is not None]
    with open(path + ".tmp", "w", encoding="utf-8") as file:
        file.write("\n".join(out) + "\n")
    os.chmod(path + ".tmp", 0o600)
    os.replace(path + ".tmp", path)


def is_connected(settings:dict) -> bool:
    return bool(ADDRESS.match(settings["account"]) and PRIVATE_KEY.match(settings["key"]))


def api_url(network:str) -> str:
    from hyperliquid.utils import constants
    return constants.MAINNET_API_URL if network == "mainnet" else constants.TESTNET_API_URL


def info_client(network:str):
    from hyperliquid.info import Info
    return Info(api_url(network), skip_ws=True)


def short(address:str) -> str:
    return f"{address[:6]}…{address[-4:]}" if address else ""


def public_settings(settings:dict) -> dict:
    """What the page may see: never the private key, only the address of its API wallet."""
    agent = ""
    if PRIVATE_KEY.match(settings["key"] or ""):
        from eth_account import Account
        agent = Account.from_key(settings["key"]).address
    return {"connected": is_connected(settings), "network": settings["network"], "account": settings["account"],
            "accountShort": short(settings["account"]), "apiWallet": short(agent), "mode": settings["mode"],
            "share": settings["share"]}


# --- connection ------------------------------------------------------------------------------------------

def check_connection(network:str, account:str, key:str) -> dict:
    """Checks the inputs and asks Hyperliquid whether the API wallet may trade for the account on this network.
    Raises ValueError with a readable message when something is wrong."""
    account, key = account.strip(), key.strip()
    if not ADDRESS.match(account):
        raise ValueError("The account address must look like 0x followed by 40 hexadecimal characters.")
    if not PRIVATE_KEY.match(key):
        raise ValueError("The private key must be 64 hexadecimal characters (with or without 0x).")
    from eth_account import Account
    agent = Account.from_key(key).address
    info = info_client(network)
    state = info.user_state(account)
    value = float(state["marginSummary"]["accountValue"])
    agents = info.post("/info", {"type": "extraAgents", "user": account}) or []
    approved = next((a for a in agents if a.get("address", "").lower() == agent.lower()), None)
    main_key = agent.lower() == account.lower()
    if not approved and not main_key:
        raise ValueError(f"This API wallet ({short(agent)}) is not approved for {short(account)} on the {network}. "
                         f"Create it on the {network} API page (API wallets are per network) and authorize it.")
    valid_until = approved.get("validUntil") if approved else None
    return {
        "accountValue": value,
        "apiWallet": short(agent),
        "apiWalletName": approved.get("name", "") if approved else "",
        "validUntil": datetime.fromtimestamp(valid_until / 1000, timezone.utc).strftime("%Y-%m-%d") if valid_until else None,
        "mainKey": main_key,
    }


# --- account ---------------------------------------------------------------------------------------------

def account_history(info, account:str):
    """Perps account value over time: Hyperliquid's all-time, month, week and day series merged (finer near today).
    -> [[time in ms, value], ...] from the first non-zero value on."""
    periods = dict(info.post("/info", {"type": "portfolio", "user": account}) or [])
    points = {}
    for name in ("perpAllTime", "perpMonth", "perpWeek", "perpDay"):
        for t, v in periods.get(name, {}).get("accountValueHistory", []):
            points[int(t)] = float(v)
    series = sorted(points.items())
    first = next((i for i, (_, v) in enumerate(series) if v > 0), len(series))
    return [[t, round(v, 2)] for t, v in series[first:]]


def snapshot(settings:dict) -> dict:
    """The live portfolio: account value, positions (signed weights of the account value), cash and history."""
    info = info_client(settings["network"])
    state = info.user_state(settings["account"])
    value = float(state["marginSummary"]["accountValue"])
    positions = []
    for item in state["assetPositions"]:
        p = item["position"]
        size = float(p["szi"])
        if size == 0:
            continue
        notional = float(p["positionValue"])
        positions.append({"coin": p["coin"], "size": size, "value": notional, "weight": (notional if size > 0 else -notional) / value if value > 0 else 0.0,
                          "entry": float(p.get("entryPx") or 0), "pnl": float(p.get("unrealizedPnl") or 0)})
    used = sum(abs(p["weight"]) for p in positions)
    history = account_history(info, settings["account"])
    now = int(datetime.now(timezone.utc).timestamp() * 1000)
    # The chart ends at the current account value (the same number as the header)
    if history and history[-1][0] >= now - 60_000:
        history[-1] = [now, round(value, 2)]
    elif value > 0:
        history.append([now, round(value, 2)])
    return {"accountValue": value, "managed": value * settings["share"], "positions": positions,
            "cash": max(0.0, 1.0 - used), "history": history, "time": now}


# --- rebalancing -----------------------------------------------------------------------------------------

def plan_orders(weights:dict, equity:float, positions:dict, mids:dict, decimals:dict, min_trade:float, network:str):
    """One row per AB-1.0 coin: target and current size, and what to do to get there."""
    from market_data import MARKETS
    rows = []
    for symbol, weight in weights.items():
        coin = MARKETS[symbol]
        weight = weight if abs(weight) >= FLAT_WEIGHT else 0.0
        if coin not in mids:
            rows.append({"coin": coin, "weight": weight, "action": "skip", "note": f"no {coin} market on the {network}"})
            continue
        mid = float(mids[coin])
        target = round(weight * equity / mid, decimals[coin]) + 0.0       # + 0.0 turns -0.0 into 0.0
        current = positions.get(coin, 0.0)
        delta = round(target - current, decimals[coin]) + 0.0
        row = {"coin": coin, "weight": weight, "mid": mid, "current": current, "target": target, "delta": delta,
               "value": abs(delta) * mid, "note": ""}
        if target == 0 and current != 0:
            row["action"] = "close"
        elif delta == 0 or abs(delta) * mid < min_trade:
            row["action"] = "hold"
            if delta != 0:
                row["note"] = f"change below ${min_trade:.0f}"
        else:
            row["action"] = "buy" if delta > 0 else "sell"
        # Orders that shrink or flip a position go first: they free margin for the others
        row["reduces"] = row["action"] == "close" or abs(target) < abs(current) or target * current < 0
        rows.append(row)
    return rows


def rebalance_plan(settings:dict, mode:str = None, equity:float = None) -> dict:
    """Today's target allocation and the orders to reach it (nothing is sent). Without an account (or with `equity`)
    the plan is made for a hypothetical account without positions."""
    from allocation import current_allocation
    from market_data import MARKETS
    mode = mode or settings["mode"]
    allocation = current_allocation(mode)
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    info = info_client(settings["network"])
    mids = info.all_mids()
    decimals = {coin: info.asset_to_sz_decimals[info.name_to_asset(coin)] for coin in MARKETS.values() if coin in mids}
    positions, others, account_value = {}, [], None
    if equity is None and is_connected(settings):
        state = info.user_state(settings["account"])
        account_value = float(state["marginSummary"]["accountValue"])
        equity = account_value * settings["share"]
        positions = {p["position"]["coin"]: float(p["position"]["szi"]) for p in state["assetPositions"]}
        others = sorted(c for c in set(positions) - set(MARKETS.values()) if positions[c] != 0)
    elif equity is None:
        equity = 10_000.0
    rows = plan_orders(allocation["weights"], equity, positions, mids, decimals, settings["minTrade"], settings["network"])
    return {"mode": mode, "network": settings["network"], "day": allocation["day"], "stale": allocation["day"] < yesterday,
            "expectedDay": yesterday, "braked": allocation["braked"], "weights": allocation["weights"],
            "cash": allocation["cash"], "equity": equity, "accountValue": account_value, "share": settings["share"],
            "rows": rows, "orders": sum(r["action"] in ("buy", "sell", "close") for r in rows), "others": others,
            "hypothetical": account_value is None}


def order_result(response) -> tuple:
    """(ok, text) of one order response."""
    if not isinstance(response, dict) or response.get("status") != "ok":
        return False, f"failed: {response}"
    parts, ok = [], True
    for status in response["response"]["data"]["statuses"]:
        if "filled" in status:
            parts.append(f"filled {status['filled']['totalSz']} @ {status['filled']['avgPx']}")
        else:
            ok = False
            parts.append(str(status.get("error", status)))
    return ok, ", ".join(parts)


def execute_plan(settings:dict, plan:dict, source:str = "dashboard") -> list:
    """Sends the orders of a plan (closing and shrinking first) and logs the rebalance. -> one result per order."""
    from eth_account import Account
    from hyperliquid.exchange import Exchange
    if not is_connected(settings):
        raise ValueError("Not connected: set the account and the API wallet in the Hyperliquid window first.")
    if plan["stale"]:
        raise ValueError(f"The latest daily candle is {plan['day']}, expected {plan['expectedDay']}: "
                         "the data is not updated yet. No orders sent, try again in a few minutes.")
    wallet = Account.from_key(settings["key"])
    exchange = Exchange(wallet, api_url(settings["network"]), account_address=settings["account"])
    results = []
    for row in sorted((r for r in plan["rows"] if r["action"] in ("buy", "sell", "close")), key=lambda r: not r["reduces"]):
        coin = row["coin"]
        try:
            if row["action"] == "close":
                response = exchange.market_close(coin, slippage=settings["slippage"])
            else:
                if not row["reduces"]:
                    exchange.update_leverage(settings["leverage"], coin, is_cross=True)
                response = exchange.market_open(coin, row["delta"] > 0, abs(row["delta"]), None, settings["slippage"])
            ok, text = order_result(response)
        except Exception as error:          # one failed order must not stop the others
            ok, text = False, f"failed: {type(error).__name__}: {error}"
        results.append({"coin": coin, "action": row["action"], "size": abs(row["delta"]), "ok": ok, "result": text})
    log_rebalance({"time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"), "source": source,
                   "network": settings["network"], "account": short(settings["account"]), "mode": plan["mode"],
                   "day": plan["day"], "equity": round(plan["equity"], 2), "orders": results})
    return results


# --- schedule and log ----------------------------------------------------------------------------------

def log_rebalance(entry:dict):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")


def last_rebalance(network:str = None):
    """The latest logged rebalance (of this network), or None."""
    if not os.path.exists(LOG_FILE):
        return None
    last = None
    with open(LOG_FILE, encoding="utf-8") as file:
        for line in file:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if network is None or entry.get("network") == network:
                last = entry
    return last


def schedule(settings:dict) -> dict:
    """The last daily close (its decision can be traded), the next one, and the last rebalance. A rebalance is due
    when the newest decision has not been traded yet."""
    now = datetime.now(timezone.utc)
    last_close = now.replace(hour=0, minute=0, second=0, microsecond=0)
    last = last_rebalance(settings["network"])
    decision_day = (last_close - timedelta(days=1)).strftime("%Y-%m-%d")     # the candle that closed at last_close
    return {"now": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "lastClose": last_close.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "nextClose": (last_close + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ"), "decisionDay": decision_day,
            "last": last, "due": is_connected(settings) and (last is None or last.get("day", "") < decision_day)}
