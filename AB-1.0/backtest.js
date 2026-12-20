"use strict";

// Turns a trained variant (backtest computed in Python / PyTorch on market data) into what the charts and the summary need.

// Period labels from the dates, e.g. "2019–2023", "2023–2025", "Forward 2026"
function segmentName(key, first, last, dates) {
    const from = dates[first].slice(0, 4), to = dates[last].slice(0, 4);
    if (key === "forward") return `Forward ${dates[first + 1].slice(0, 4)}`;
    return from === to ? from : `${from}–${to}`;
}

function drawdownOf(equity) {
    let peak = -Infinity;
    return equity.map((value) => {
        peak = Math.max(peak, value);
        return value / peak - 1;
    });
}

function backtestResult(model, variant, compare) {
    const start = model.start;
    const days = variant.equity.map((_, i) => start + i);
    const drawdown = drawdownOf(variant.equity);
    const worst = drawdown.indexOf(Math.min(...drawdown));

    // Allocations are looked up on demand (rows from Python, or one flat array from the live simulator)
    const r = variant.rebalances;
    const allocations = {
        symbols: [...model.symbols, model.cash],
        start: r.start, every: r.every,
        count: r.positions ? r.positions.length : r.flat.length / r.width,
        row: r.positions ? (k) => r.positions[k] : (k) => r.flat.subarray(k * r.width, (k + 1) * r.width),
    };

    return {
        days,
        dates: model.dates,
        equity: variant.equity,
        benchmark: model.benchmark.equity,
        benchmarkLabel: model.benchmark.label,
        compare: compare ? compare.equity : null,
        compareLabel: compare ? (compare.allowShort ? "Long / Short" : "Long only") : "",
        drawdown,
        allocations,
        segments: Object.entries(model.split).map(([key, [first, last]]) => ({ key, name: segmentName(key, first, last, model.dates), first, last })),
        cash: model.cash,
        stats: { ...variant.stats, startCapital: variant.equity[0], maxDrawdownDay: days[worst], maxDrawdownDate: model.dates[days[worst]] },
    };
}

// Allocation that was active on a given bar (last rebalance on or before it)
function allocationAt(result, day) {
    const a = result.allocations;
    const k = clamp(Math.floor((day - a.start) / a.every), 0, a.count - 1);
    const row = a.row(k);
    return { day: a.start + k * a.every, weights: Object.fromEntries(a.symbols.map((symbol, i) => [symbol, row[i]])) };
}

function segmentOf(result, day) {
    return result.segments.find((s, i) => day <= s.last || i === result.segments.length - 1);
}
