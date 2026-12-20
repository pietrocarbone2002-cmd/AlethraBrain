"""Rebalances a Hyperliquid perps account to today's AB-1.0 allocation (command line; the dashboard does the same with
"Rebalance now").

    python trade.py                    dry run: shows the plan, sends nothing
    python trade.py --live             sends the orders
    python trade.py --equity 5000      dry run for a hypothetical account (no keys needed)

Settings come from AB-1.0/.env (written by the dashboard's Hyperliquid window, or by hand from .env.example). By
default the testnet is used; trading real money needs HL_NETWORK=mainnet and --live. Orders are signed with an API
wallet, which can trade but cannot withdraw. Only the AB-1.0 coins are touched; other positions stay as they are.
Every live run is logged in logs/rebalances.jsonl (the dashboard shows the last one).
"""

import argparse
import sys

import hyperliquid_link as hl

# Windows: the console (or a log file) may not use UTF-8; the output contains "·" -> never crash on it
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def print_plan(plan:dict, live:bool):
    print(f"AB-1.0 · {plan['mode']} · close of {plan['day']} · {plan['network']}"
          + (" · drawdown brake on" if plan["braked"] else ""))
    if plan["stale"]:
        print(f"Latest daily candle is {plan['day']}, expected {plan['expectedDay']}: data not updated yet.")
    if plan["hypothetical"]:
        print(f"No account used: planning for a hypothetical ${plan['equity']:,.0f} without open positions.")
    if plan["others"]:
        print(f"Positions outside AB-1.0 stay untouched: {', '.join(plan['others'])}")
    print(f"Managed capital ${plan['equity']:,.2f}   cash (USDC) {plan['cash'] * 100:.1f} %")
    print(f"  {'coin':5s} {'weight':>8s} {'current':>12s} {'target':>12s} {'order':>12s} {'value $':>10s}  action")
    for r in plan["rows"]:
        if r["action"] == "skip":
            print(f"  {r['coin']:5s} {r['weight'] * 100:7.1f}%  {r['note']}")
            continue
        print(f"  {r['coin']:5s} {r['weight'] * 100:7.1f}% {r['current']:12.5g} {r['target']:12.5g} {r['delta']:+12.5g} "
              f"{r['value']:10.2f}  {r['action']}{'  (' + r['note'] + ')' if r['note'] else ''}")
    if not live:
        print("Dry run: no orders sent. Add --live to trade.")


def main():
    settings = hl.read_settings()
    parser = argparse.ArgumentParser(description="Rebalance a Hyperliquid account to the AB-1.0 allocation.")
    parser.add_argument("--live", action="store_true", help="send the orders (default: dry run)")
    parser.add_argument("--mode", choices=["long_only", "long_short"], default=settings["mode"],
                        help="strategy (default: AB1_MODE)")
    parser.add_argument("--equity", type=float, help="dry run for a hypothetical account value in USD")
    args = parser.parse_args()

    if args.live and args.equity is not None:
        sys.exit("--equity is only for dry runs")
    if args.live and not hl.is_connected(settings):
        sys.exit("Set HL_ACCOUNT_ADDRESS and HL_API_PRIVATE_KEY in AB-1.0/.env first (Hyperliquid window or .env.example)")

    plan = hl.rebalance_plan(settings, args.mode, args.equity)
    print_plan(plan, args.live)
    if args.live:
        if settings["key"] and settings["account"] and settings["key"]:
            from eth_account import Account
            if Account.from_key(settings["key"]).address.lower() == settings["account"].lower():
                print("Note: HL_API_PRIVATE_KEY is the key of the main wallet itself. An API wallet is safer (it cannot withdraw).")
        try:
            results = hl.execute_plan(settings, plan, source="trade.py")
        except ValueError as error:
            sys.exit(str(error))
        for r in results:
            print(f"  {r['action']:5s} {r['coin']:5s} {r['size']:.6g}: {r['result']}")


if __name__ == "__main__":
    main()
