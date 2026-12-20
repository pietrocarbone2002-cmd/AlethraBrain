"use strict";

// Strategy Metrics: the performance statistics and the score of the Cobra Metrics library (TradingView), computed from
// the backtest of the network. A "trade" is one position of one asset: it opens when the asset gets a position,
// and closes when the position goes back to (almost) zero or changes side. Rebalancing inside a position keeps
// the trade open. Its profit includes the fees and the funding of that asset.

const TRADE_EPSILON = 0.005;          // positions below 0.5 % of the equity count as flat

// Limits of the score: +1 at or above "good", -1 at or below "poor" (drawdowns: closer to 0 is better)
const METRIC_LIMITS = {
    equityDrawdown: { good: -25, poor: -45 },
    tradeDrawdown: { good: -25, poor: -45 },
    sharpe: { good: 2, poor: 1 },
    sortino: { good: 3, poor: 2 },
    omega: { good: 1.35, poor: 1 },
    profitFactor: { good: 4, poor: 2 },
    profitable: { good: 55, poor: 40 },
};

// Number of trades that is considered healthy on daily bars (as in the original)
const TRADE_RANGE = [45, 105];

// All closed trades of a backtest: { asset, side, start, end, profit (money), adverse (worst move against it, %) }
function closedTrades(trace, prices, n, days) {
    const trades = [];
    for (let i = 0; i < n; i++) {
        let open = null;
        const close = (end) => {
            trades.push({ asset: i, side: open.side, start: open.start, end, profit: open.profit, adverse: open.adverse });
            open = null;
        };
        for (let t = 0; t < days - 1; t++) {
            const p = trace.executed[t * n + i];
            const side = Math.abs(p) < TRADE_EPSILON ? 0 : Math.sign(p);
            if (open && side !== open.side) close(t);
            if (side !== 0 && !open) open = { side, start: t, entry: prices[t * n + i], profit: 0, adverse: 0 };
            if (open) {
                open.profit += trace.pnl[t * n + i];
                const move = prices[(t + 1) * n + i] / open.entry - 1;
                open.adverse = Math.min(open.adverse, open.side * move);
            }
        }
        // a trade still open at the end is not closed yet and not counted
    }
    return trades.sort((a, b) => a.end - b.end);
}

function streak(trades, sign) {
    let best = 0, run = 0;
    for (const trade of trades) {
        if (Math.sign(trade.profit) === sign) run += 1;
        else if (trade.profit !== 0) run = 0;
        best = Math.max(best, run);
    }
    return best;
}

// Metrics of the bars first..last (relative to the first trade of the backtest)
// context: { equity, trace, prices, n, dates, start, periodsPerYear }
function strategyMetrics(context, first, last) {
    const { equity, trace, prices, n, dates, start, periodsPerYear } = context;
    const days = equity.length;

    // Equity: drawdown and return statistics of the bar returns
    let peak = equity[first], drawdown = 0;
    const returns = [];
    for (let t = first; t <= last; t++) {
        peak = Math.max(peak, equity[t]);
        drawdown = Math.min(drawdown, equity[t] / peak - 1);
        if (t > first) returns.push(equity[t] / equity[t - 1] - 1);
    }
    const mean = (values) => values.reduce((a, b) => a + b, 0) / (values.length || 1);
    const stdev = (values) => {
        const m = mean(values);
        return Math.sqrt(values.reduce((a, b) => a + (b - m) ** 2, 0) / (values.length || 1));
    };
    const negative = returns.filter((r) => r <= 0), positive = returns.filter((r) => r > 0);
    const annual = Math.sqrt(periodsPerYear);
    const sharpe = (mean(returns) / stdev(returns)) * annual;
    const sortino = (mean(returns) / stdev(negative)) * annual;
    const omega = positive.reduce((a, b) => a + b, 0) / -negative.reduce((a, b) => a + b, 0);

    // Trades closed inside the period
    const trades = closedTrades(trace, prices, n, days).filter((trade) => trade.end > first && trade.end <= last);
    const wins = trades.filter((trade) => trade.profit > 0);
    const grossProfit = wins.reduce((a, trade) => a + trade.profit, 0);
    const grossLoss = -trades.filter((trade) => trade.profit < 0).reduce((a, trade) => a + trade.profit, 0);
    const tradeDrawdown = trades.reduce((worst, trade) => Math.min(worst, trade.adverse), 0);
    const capital = equity[first];
    const longProfit = trades.filter((trade) => trade.side > 0).reduce((a, trade) => a + trade.profit, 0) / capital * 100;
    const shortProfit = trades.filter((trade) => trade.side < 0).reduce((a, trade) => a + trade.profit, 0) / capital * 100;
    const lsRatio = longProfit <= 0 || shortProfit <= 0 ? 0 : Math.max(longProfit, shortProfit) / Math.min(longProfit, shortProfit);

    // Longest stretch without any position (in days)
    let flat = 0, maxFlat = 0;
    for (let t = first; t <= Math.min(last, days - 2); t++) {
        let used = 0;
        for (let i = 0; i < n; i++) used += Math.abs(trace.executed[t * n + i]);
        flat = used < TRADE_EPSILON ? flat + 1 : 0;
        maxFlat = Math.max(maxFlat, flat);
    }

    // Completed calendar months in profit / in loss
    let monthsWon = 0, monthsLost = 0, monthStart = equity[first];
    for (let t = first + 1; t <= last; t++) {
        if (dates[start + t].slice(0, 7) !== dates[start + t - 1].slice(0, 7)) {
            const change = equity[t - 1] - monthStart;
            if (change > 0) monthsWon += 1;
            else if (change < 0) monthsLost += 1;
            monthStart = equity[t - 1];
        }
    }

    const metrics = {
        equityDrawdown: drawdown * 100,
        tradeDrawdown: tradeDrawdown * 100,
        sortino, sharpe,
        profitFactor: grossLoss > 0 ? grossProfit / grossLoss : (grossProfit > 0 ? Infinity : 0),
        profitable: trades.length ? (wins.length / trades.length) * 100 : 0,
        trades: trades.length,
        omega,
        netProfit: (equity[last] / equity[first] - 1) * 100,
        lsRatio,
        longProfit, shortProfit,
        maxWins: streak(trades, 1),
        maxLosses: streak(trades, -1),
        maxFlatDays: maxFlat,
        monthsWon, monthsLost,
    };

    // Score: +1 / 0 / -1 for each of the 8 scored metrics
    const [low, high] = TRADE_RANGE;
    metrics.tradeRange = [low, high];
    let score = 0;
    for (const [key, limit] of Object.entries(METRIC_LIMITS)) {
        const v = metrics[key];
        score += v >= limit.good ? 1 : v <= limit.poor ? -1 : 0;
    }
    score += metrics.trades >= low && metrics.trades <= high ? 1 : -1;
    metrics.score = score;
    metrics.rating = trades.length === 0 ? "No trades" : score >= 6 ? "Strong" : score < 2 ? "Weak" : "Mid";
    return metrics;
}

// Rating of one value between poor (0), neutral (0.5) and good (1), like the colour gradients of the original
function metricGrade(key, value, metrics) {
    if (key === "trades") {
        const [low, high] = metrics.tradeRange;
        return value >= low && value <= high ? 1 : value >= low - 5 && value < high ? 0.5 : 0;
    }
    if (key === "lsRatio") return value === 0 ? 0 : value > 2 ? clamp(1 - (value - 2), 0, 0.5) : clamp(1 - (value - 1) / 2, 0.5, 1);
    if (key === "profitable" && value >= 50) return 1;
    const limit = METRIC_LIMITS[key];
    if (!limit) return null;
    return clamp((value - limit.poor) / (limit.good - limit.poor), 0, 1);
}
