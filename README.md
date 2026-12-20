<p align="center">
  <img src="AB-1.0/assets/readme/banner.png" alt="AlethraBrain" width="100%">
</p>

<p align="center">
  <b>AB-1.0 · AlethraBrain Model 1.0</b><br>
  A small, readable neural network that runs a crypto portfolio on Hyperliquid.
</p>

---

## TL;DR

- **What it is:** AB-1.0, short for *AlethraBrain Model 1.0*, decides once a day how to split a portfolio between
  **BTC, ETH, SOL, HYPE, NEAR, INJ** and **cash**: long, short or out of the market.
- **How it decides:** a compact trend-following network built in PyTorch. Every weight has a meaning you can see
  and change in the dashboard. No black box.
- **How it was tested:** daily data since 2018, walk-forward training, trading fees and the funding of perpetual futures
  included, and a final stretch of data the model never saw while it was built.
- **What you can do with it:** explore the model in a desktop dashboard, connect your
  [Hyperliquid](https://hyperliquid.xyz) account and rebalance it to the brain's allocation every day.
- **Status:** a personal research project. I'm sharing it with friends for feedback. Not financial advice.

<p align="center">
  <img src="AB-1.0/assets/readme/backtest.png" alt="Backtest of the AB-1.0 long/short strategy: key figures, equity curve, drawdown, periods and strategy metrics" width="100%">
</p>

<sub>Backtest of the long/short strategy with its standard parameters, 1 January 2018 to 7 December 2026, fees and
funding included: the information of the dashboard's backtest view.</sub>

## Quick start

Runs on **Linux** and **Windows** with 64-bit Python 3.11 or newer.

```bash
git clone https://github.com/<your-user>/<this-repo>.git
cd <this-repo>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python AB-1.0/main.py              # opens the dashboard
```

Market data and the trained models are included, so the dashboard opens right away. At every start it fetches the
latest daily candles, so the backtest and the current allocation run up to the last daily close (no retraining).
`python AB-1.0/main.py --refresh` downloads all data again and retrains (about 5–10 minutes).
On Windows, use `py` instead of `python` if the `python` command is not found.

### The dashboard

- **Portfolio:** your **live** Hyperliquid portfolio: the current allocation as a donut with the coin logos, the
  account value over time (1M, 3M, 6M, 1Y, YTD, All), and when the last rebalance was and the next daily close is.
  Without a connection it shows *No portfolio connected*.
- **Network:** the brain at work. Hover a node for its analysis, click a coin to switch it off, switch between 3D and
  flat, let the signals flow (Auto-flow) or show it in black and white (B/W).
- **Backtest:** the **Strategy** switch (or the `S` key) shows long only or long/short. Key figures, the equity curve
  against the other strategy and BTC with its drawdown, the periods, the Strategy Metrics with their score, and the
  softmax output (budget and position of every coin). The switch only changes what you look at, not what is traded.
- **Inputs** (or the `I` key): every parameter of the model. Moving a slider re-runs the whole backtest instantly, so
  you can see what each part of the brain does. **Save** keeps your inputs as the standard of that strategy,
  **Factory** brings back the original ones.
- **Hyperliquid button** (next to Inputs): connects the brain to your account and sets the **live strategy**. The dot
  on it is green when connected (orange on mainnet).
- **Rebalance now** (next to Inputs): shows today's orders and sends them after you confirm. An orange dot means the
  decision of the last daily close is not traded yet.

## How the brain works

AB-1.0 looks at the market the way a careful trend follower would: *Which coins are trending, how clean is the trend,
and how much money does each deserve?* It answers that for every coin every day, and keeps the rest in cash.

<p align="center">
  <img src="AB-1.0/assets/readme/architecture.png" alt="AB-1.0 architecture: selected assets, ratio analysis, RSI layer, regime analysis, network, direction and trend gate, softmax budget, rebalance decision" width="100%">
</p>

| Layer | What it does |
|---|---|
| **Selected assets** | Daily closes of the six coins. USDT/USDC is the cash. |
| **Ratio analysis** | Prices every coin in every other coin and in USD, so strength is always *relative*. |
| **RSI layer** | RSI of each ratio, smoothed and squashed through a sigmoid (long/short) or ReLU (long only), then averaged per coin. |
| **Regime analysis** | Seven features per coin: absolute strength, trend slope, momentum, trend efficiency, volatility regime, drawdown, regime state. |
| **Output** | One decision per coin (long, short or flat), plus whatever is left as cash. |

The core of the network is four lines:

```text
direction  s = EMA( scale · Σ wₖ · featureₖ )       wₖ ≥ 0, Σ wₖ = 1   → it can only follow trends, never fight them
gate       g = σ( sharpness · (trend quality + w_vol · volatility − threshold) )
budget     b = softmax( |s| / T )                    over all listed coins (T = temperature)
position   p = b · g · side(s)                       cash = 1 − Σ |p|
```

- **Direction:** says *which way*.
- **Gate:** says *whether the trend is clean enough to trade*. When the gate closes, the coin's budget moves to cash instead of being forced into a bad trade.
- **Temperature T:** high spreads the money evenly, low concentrates it on the strongest trends.
- **Long/short mode:** shorts get their own threshold and volatility weight, because crashes behave differently from rallies.
- **Risk controls** on top, all adjustable:
  - a cap per coin
  - a minimum position (1 %): smaller positions stay in cash, not worth a trade
  - a volatility target
  - a BTC filter that cuts altcoin longs while BTC is below its average
  - a drawdown brake

<p align="center">
  <img src="AB-1.0/assets/readme/network.png" alt="The AB-1.0 network: assets, ratio nodes, RSI nodes, regime features and outputs" width="100%">
</p>

<sub>The network as the dashboard draws it: six coins and the cash, one ratio node and six RSI nodes per coin, the
regime features and one output per coin. The outputs show the long/short decision of 2026-04-09.</sub>

### Training and validation

- **Data:** daily closes since 2018. The long Binance spot history is used for the training years, Hyperliquid
  prices after that (the exchange AB-1.0 trades on). Hourly funding of the perpetuals and the 0.045 % taker fee are part
  of every backtest.
- **Objective:** the Martin ratio, annual return divided by the Ulcer index. It punishes deep *and* long drawdowns,
  not just the single worst one. Training runs a differentiable backtest, so the network learns from the real
  equity curve. A pull back towards simple, robust starting values limits overfitting.
- **Walk-forward:** the model is retrained every 30 days on the previous two years and then trades the next 30 days.
  Every trade in the backtest was decided by a model that had not seen that day.
- **Honest split:** 60 % in-sample, 30 % out-of-sample, 10 % forward test. The model is chosen on the first 90 % only;
  the forward test stays untouched and shows how it did on unseen data.

Backtests include costs, but they are not live results.

### Files

| File (in `AB-1.0/`) | Purpose |
|---|---|
| `settings.py` | Coins and the factory inputs per strategy; inputs saved in the dashboard override them (what `trade.py` trades) |
| `main.py` | Starts the app (the desktop dashboard) |
| `alethra_model.py` | Features, the network, the differentiable backtest, training |
| `optimize.py` | Walk-forward training and model selection |
| `market_data.py` | Prices and funding from Hyperliquid and Binance (public endpoints, no keys) |
| `allocation.py` | Today's allocation, the same calculation as the dashboard |
| `hyperliquid_link.py` | The connection to Hyperliquid: account, orders, rebalance log |
| `trade.py` | Rebalances from the command line (the same as Rebalance now, e.g. for cron) |
| `index.html`, `*.js`, `style.css` | The dashboard interface |

## Hyperliquid in short

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="AB-1.0/assets/readme/hyperliquid_light.svg">
  <img src="AB-1.0/assets/readme/hyperliquid_dark.svg" alt="Hyperliquid" height="40">
</picture>

[Hyperliquid](https://hyperliquid.xyz)™ is a decentralized exchange running on its own blockchain. Its order book for
**perpetual futures** is fully on-chain, and you keep custody of your funds: you log in with a wallet, not an account
at a company. AB-1.0 is built around it for a few reasons:

- **Shorting:** perpetual futures make shorting as easy as buying, which the long/short strategy needs.
- **All six coins:** every AB-1.0 coin trades there against USDC collateral, so a daily rebalance is one account and a few orders.
- **Costs match the backtests:** the base taker fee is 0.045 % and funding is paid every hour, the same costs AB-1.0 is tested with.
- **Safer keys:** an **API wallet** is a separate key that can trade but cannot withdraw. `trade.py` uses one.

**Perpetual futures** are contracts without an expiry date. Their price stays close to the spot price through
*funding*: a small hourly payment between longs and shorts.

<sub>Hyperliquid™ and the blob logo are trademarks of Hyper Foundation; they are shown here only to identify the
exchange. The screenshots below show the Hyperliquid app as it looked in December 2026.</sub>

## Tutorial: connect AB-1.0 to Hyperliquid

The dashboard turns the model into orders:
1. It computes today's allocation from the latest daily close.
2. It reads your account.
3. It shows the orders to get there and sends them when you confirm.

Start on the **testnet** (mock money). Nothing is ever sent without your confirmation.

**1 · Install**

Follow the quick start above. `requirements.txt` includes Hyperliquid's official Python SDK.

**2 · Create an account and deposit**

1. Open [app.hyperliquid.xyz](https://app.hyperliquid.xyz) and connect a wallet (Rabby, MetaMask, …) or log in with email.
2. Deposit USDC, for example from Arbitrum. Start with an amount you are fine losing while you test.

<p align="center">
  <img src="AB-1.0/assets/readme/hl_trade.png" alt="The Hyperliquid trade page with the Connect and Deposit buttons marked" width="100%">
</p>

<sub>What you should see on [app.hyperliquid.xyz/trade](https://app.hyperliquid.xyz/trade) before connecting:
**①** Connect, **②** Deposit (after connecting).</sub>

**3 · Create an API wallet**

1. In the app, go to **More → API** ([app.hyperliquid.xyz/API](https://app.hyperliquid.xyz/API)).
2. Enter a name (e.g. `AB-1.0`) and click **Generate**.
3. Click **Authorize API Wallet** and set the valid days (at most 180).
4. **Copy the private key now.** It is shown only once.
5. Confirm with your main wallet.

<p align="center">
  <img src="AB-1.0/assets/readme/hl_api.png" alt="The Hyperliquid API page with the More menu, the name field, Generate and Connect marked" width="100%">
</p>

<sub>The API page [app.hyperliquid.xyz/API](https://app.hyperliquid.xyz/API): **①** More → API, **②** name and
Generate, **③** Connect your wallet; this button then reads Authorize API Wallet. Your API wallets appear in the
table below, with their Valid Until date.</sub>

The API wallet can place orders for your account but cannot withdraw funds. Note its expiry date and renew it in time.

**4 · Connect in the app**

1. Start the app (`python AB-1.0/main.py`) and click the **Hyperliquid button** next to Inputs.
2. Choose the network, paste your **account address** (the main wallet that holds the USDC) and the **API wallet
   private key** from step 3.
3. Choose the **live strategy** (long only or long/short) and how much of the account AB-1.0 manages.
4. **Test connection** checks that the API wallet is approved for your account and shows its expiry date.
   **Connect** saves everything.

The key is stored in `AB-1.0/.env` on your computer only. It is listed in `.gitignore`, so never commit or share it.
(You can also fill in `.env` by hand from `.env.example`.)

**5 · Rebalance now**

Click **Rebalance now**. The window shows today's target allocation, your current positions and every order: coin,
size, value and action. Nothing is sent yet. **Send orders** places them as market orders (closing and shrinking
positions first). The result of every order is shown and logged in `AB-1.0/logs/rebalances.jsonl`.

The same from the command line, e.g. for a quick check or for cron:

```bash
cd AB-1.0
python trade.py                  # dry run for your account
python trade.py --equity 2000    # dry run for a hypothetical $2,000, no keys needed
python trade.py --live           # send the orders
```

**6 · Practice on the testnet**

1. The [testnet faucet](https://app.hyperliquid-testnet.xyz/drip) gives you 1,000 mock USDC. It requires a mainnet deposit from the same address.
2. Create a separate API wallet on [app.hyperliquid-testnet.xyz/API](https://app.hyperliquid-testnet.xyz/API), because API wallets are per network.
3. Connect it in the app with **Testnet** and use **Rebalance now**.

<p align="center">
  <img src="AB-1.0/assets/readme/hl_faucet.png" alt="The Hyperliquid testnet faucet with the Claim button marked" width="100%">
</p>

<sub>The testnet faucet [app.hyperliquid-testnet.xyz/drip](https://app.hyperliquid-testnet.xyz/drip): **①** Claim
(after connecting the wallet that deposited on mainnet).</sub>

**7 · Go live**

1. Create an API wallet on the **mainnet** API page.
2. In the Hyperliquid window choose **Mainnet**, paste the mainnet key and connect. The app asks you to confirm, and
   it marks mainnet in orange everywhere.

**8 · Every day**

AB-1.0 decides on the daily close (00:00 UTC). Rebalancing is **manual** in this version: open the app once a day
after the close and use **Rebalance now**. The Portfolio header shows the last rebalance and the time to the next
close; **Rebalance due** (and the orange dot on the button) means the newest decision is not traded yet.

Optional, for running without the app: a scheduled job with `trade.py`. It runs in the computer's time zone, so in
Germany use 01:05 in winter and 02:05 in summer (5 minutes after 00:00 UTC). Every run is logged in
`AB-1.0/logs/rebalances.jsonl`; if the new daily candle is not available yet, `trade.py` sends nothing.

- **Linux** (cron, `crontab -e`):

  ```cron
  5 1 * * *  cd /path/to/<this-repo>/AB-1.0 && ../.venv/bin/python trade.py --live >> logs/trade.log 2>&1
  ```

- **Windows** (Task Scheduler, once in a command prompt):

  ```bat
  schtasks /Create /SC DAILY /ST 01:05 /TN "AB-1.0 rebalance" /TR "\"C:\path\to\<this-repo>\.venv\Scripts\python.exe\" \"C:\path\to\<this-repo>\AB-1.0\trade.py\" --live"
  ```

The computer has to be on at that time.

**9 · Monitor and stop**

- **Monitor:** the Portfolio section shows your live positions and account value; every rebalance is logged in
  `AB-1.0/logs/rebalances.jsonl`.
- **Close everything:** set *Capital managed by AB-1.0* to 0 % in the Hyperliquid window, then **Rebalance now**.
- **Disconnect:** removes the key from your computer.
- **Revoke access:** remove the API wallet on the Hyperliquid API page.

**Good to know**

- AB-1.0 only touches its six coins. Other positions in the account stay as they are.
- AB-1.0 never holds more than 100 % of the managed capital in positions. `AB1_LEVERAGE` only sets how much margin is reserved per coin.
- Positions below **1 %** of the managed capital are not opened: that share stays in cash (e.g. 0.5 % BTC + 99.5 %
  USDT becomes 100 % USDT). The backtest uses the same rule; *Min. position* in the Inputs changes it.
- Changes smaller than `AB1_MIN_TRADE_USD` ($11) are skipped (Hyperliquid's minimum order is $10).
- To trade your own tuning (no code needed):
  1. Adjust the sliders in the dashboard.
  2. Click **Save** in the Inputs window. These inputs are now the standard of that strategy, in the dashboard and in `trade.py`.
  3. **Factory** brings back the original inputs. Your saved inputs live in `AB-1.0/user_settings.json` (not part of the repo).

## Feedback

This is a work in progress and I'd really like to hear what you think: about the model, the dashboard, the code,
or the tutorial. Open an issue or just message me.

## Disclaimer

AB-1.0 is a research project, not financial advice. Crypto and perpetual futures are risky, backtests are not
guarantees, and automated trading can lose money quickly. Use small amounts, start on the testnet, and only trade
what you can afford to lose.
