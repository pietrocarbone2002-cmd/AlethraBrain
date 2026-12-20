"use strict";

// AlethraBrain: shows the trained model in the network.
// Layers come from the analysis data, allocations and backtests from the selected model (Python).

// Regime metric shown in the network -> feature name inside the model
const METRIC_FEATURE = {
    trend: "trend", momentum: "momentum", efficiency: "efficiency",
    volatility: "vol_regime", drawdown: "drawdown", state: "state",
};

function mean(values) {
    return values.length ? values.reduce((sum, v) => sum + v, 0) / values.length : 0;
}

function pct(value, digits = 1) {
    return `${value >= 0 ? "+" : ""}${(value * 100).toFixed(digits)}%`;
}

function signed(value, digits = 2) {
    return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`;
}

function tone(value) {
    return value >= 0 ? "pos" : "neg";
}

const POSITION_EPSILON = 0.0005;

function side(position) {
    if (Math.abs(position) < POSITION_EPSILON) return `<span class="dim">flat</span>`;
    return position > 0 ? `<span class="side long">LONG</span>` : `<span class="side short">SHORT</span>`;
}

function sparkline(values, color, width = 240, height = 52) {
    const min = Math.min(...values), max = Math.max(...values);
    const span = max - min || 1;
    const points = values.map((v, i) => {
        const x = (i / (values.length - 1)) * width;
        const y = height - 4 - ((v - min) / span) * (height - 8);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const id = `g${Math.random().toString(36).slice(2, 8)}`;
    return `<svg class="spark" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">
        <defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stop-color="${color}" stop-opacity="0.35"/><stop offset="1" stop-color="${color}" stop-opacity="0"/>
        </linearGradient></defs>
        <polygon points="0,${height} ${points.join(" ")} ${width},${height}" fill="url(#${id})"/>
        <polyline points="${points.join(" ")}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"/>
    </svg>`;
}

class Brain {
    constructor(data) {
        this.displays = data.display;
        this.model = data.model;
        this.cash = this.model.cash;
        this.setVariant("long_short");
    }

    // Selects the model of a mode (long only / long-short)
    setVariant(mode) {
        this.useVariant(this.model.variants[this.model.best[mode]],
            this.model.variants[this.model.best[mode === "long_short" ? "long_only" : "long_short"]]);
    }

    // Shows any variant (selected model or one computed live from manual parameters)
    useVariant(variant, compare) {
        this.variant = variant;
        this.compare = compare;
        this.data = this.displays[String(variant.lookback)];
        this.pairs = new Map(this.data.pairs.map((p) => [`${p.base}/${p.quote}`, p]));
    }

    // Direction weights as shares (manual parameters do not have to sum to 1)
    directionShares() {
        const weights = this.variant.params.direction;
        const total = Object.values(weights).reduce((a, b) => a + b, 0) || 1;
        return Object.fromEntries(Object.entries(weights).map(([name, w]) => [name, w / total]));
    }

    // expandPairs: every ratio pair (e.g. ETH/BTC) as its own node instead of one node per asset
    layerSpecs(expandPairs = false) {
        const d = this.data;
        const risky = d.assets.filter((a) => !a.cash);
        const ratioLayer = expandPairs
            ? {
                name: "Ratio Analysis", color: COLORS.hidden, size: 0.5,
                neurons: d.pairs.map((pair) => ({ label: `${pair.base}/${pair.quote}`, meta: { type: "pair", base: pair.base, quote: pair.quote } })),
            }
            : {
                // One neuron per asset: the asset priced in every other asset (its hover lists all pairs)
                name: "Ratio Analysis", color: COLORS.hidden, size: 0.85,
                neurons: risky.map((asset) => ({ label: `${asset.symbol} vs. all`, meta: { type: "ratio", symbol: asset.symbol } })),
            };
        return [
            {
                name: "Selected Assets", color: COLORS.input, size: 1,
                neurons: d.assets.map((asset) => ({ label: asset.symbol, meta: { type: "asset", symbol: asset.symbol } })),
            },
            ratioLayer,
            {
                // One node per ratio (every other asset + USD): RSI, EMA signal and activation. The average of an
                // asset's ratio nodes replaces its relative strength.
                name: "RSI", color: COLORS.rsi, size: 0.42,
                neurons: risky.flatMap((asset) => [...risky.map((a) => a.symbol), this.cash]
                    .filter((quote) => quote !== asset.symbol)
                    .map((quote) => ({ label: `${asset.symbol}/${quote}`, meta: { type: "rsi", symbol: asset.symbol, quote } }))),
            },
            {
                name: "Regime Analysis", color: COLORS.regime, size: 0.95,
                neurons: d.regimeMetrics.map((metric) => ({ label: metric.name, meta: { type: "regime", key: metric.key } })),
            },
            {
                // Every asset gets its own long / short / flat decision; USDT holds the rest
                name: "Output", color: COLORS.output, size: 1,
                neurons: [
                    ...risky.map((asset) => ({ label: asset.symbol, meta: { type: "output", symbol: asset.symbol } })),
                    { label: this.cash, meta: { type: "cash" } },
                ],
            },
        ];
    }

    // A pair node (e.g. ETH/BTC) only depends on its two assets, an RSI node only on the ratios of its asset;
    // all other layers are fully connected
    static isConnected(source, target) {
        if (source.meta.type === "asset" && target.meta.type === "pair") {
            return target.meta.base === source.label || target.meta.quote === source.label;
        }
        if (target.meta.type === "rsi") {
            return source.meta.type === "pair"
                ? source.meta.base === target.meta.symbol && source.meta.quote === target.meta.quote
                : source.meta.symbol === target.meta.symbol;
        }
        return true;
    }

    // --- decision of the model on the last bar ------------------------------------------------

    allocation() {
        const live = this.variant.live;
        const rows = live.symbols
            .map((symbol, i) => ({ symbol, position: live.positions[i], weight: Math.abs(live.positions[i]) }))
            .filter((row) => row.weight >= POSITION_EPSILON)
            .sort((a, b) => b.weight - a.weight);
        return [...rows, { symbol: this.cash, position: live.cash, weight: live.cash, cash: true }];
    }

    // Puts the model's decision into the output neurons (labels, colors, weights)
    evaluate(network) {
        const live = this.variant.live;
        for (const neuron of network.layers[network.layers.length - 1].neurons) {
            if (neuron.meta.type === "cash") {
                neuron.weight = live.cash;
                neuron.budget = null;
                neuron.color = COLORS.cash;
                continue;
            }
            const i = live.symbols.indexOf(neuron.meta.symbol);
            const position = live.positions[i];
            const flat = Math.abs(position) < POSITION_EPSILON;
            neuron.label = `${neuron.meta.symbol} ${!neuron.on ? "off" : flat ? "–" : position > 0 ? "▲" : "▼"}`;
            neuron.weight = Math.abs(position);
            neuron.budget = live.budget[i];          // softmax share before the trend gate
            neuron.color = flat ? COLORS.off : position < 0 ? COLORS.short : COLORS.output;
        }
    }

    // --- hover panels -------------------------------------------------------------------------

    panel(neuron, network) {
        const layer = network.layers[neuron.layer];
        const header = (title, subtitle) =>
            `<div class="tip-head"><b>${title}</b><span class="layer" style="color:${rgba(layer.color, 1)}">${layer.name}</span></div>` +
            (subtitle ? `<div class="meta">${subtitle}</div>` : "");
        const metric = neuron.meta.type === "regime" ? this.data.regimeMetrics.find((m) => m.key === neuron.meta.key) : null;
        if (!neuron.on) {
            const symbol = neuron.meta.symbol ?? `${neuron.meta.base}/${neuron.meta.quote}`;
            return header(neuron.label, "Switched off") +
                `<div class="warn">${symbol} is excluded from the network: no position, and its ratios drop out of
                the RSI layer of the other assets. ${neuron.meta.type === "asset" ? "Click to switch it on again." : "Click its input node to switch it on again."}</div>`;
        }

        switch (neuron.meta.type) {
            case "asset": return header(neuron.label, neuron.label === this.cash ? "Cash · stable value" : "Click to switch off") + this.assetPanel(neuron.label);
            case "ratio": return header(`${neuron.meta.symbol} vs. all`, `${neuron.meta.symbol} priced in every other asset · last ${this.data.lookback} days`) + this.ratioPanel(neuron.meta.symbol);
            case "pair": return header(neuron.label, `${neuron.meta.base} priced in ${neuron.meta.quote} · last ${this.data.lookback} days`) + this.pairPanel(this.pairs.get(neuron.label));
            case "rsi": return header(`${neuron.label} RSI`, `${neuron.meta.symbol} priced in ${neuron.meta.quote} · last bar · one of the ${neuron.meta.symbol} ratios`) + this.rsiPanel(neuron.meta.symbol, neuron.meta.quote);
            case "regime": return header(metric.name, metric.description) + this.regimePanel(metric);
            case "output": return header(`${neuron.label}`, "Position decided by the network") + this.decisionPanel(neuron.meta.symbol);
            case "cash": return header(`Cash · ${this.cash}`, "Capital the trend gates leave unused") + this.decisionPanel(this.cash);
            default: return header(neuron.label);
        }
    }

    assetPanel(symbol) {
        const asset = this.data.assets.find((a) => a.symbol === symbol);
        const live = this.variant.live;
        if (asset.cash) {
            return `<div class="grid">
                    <span>Price</span><b>${asset.price.toFixed(2)}</b>
                    <span>Current weight</span><b class="gold">${(live.cash * 100).toFixed(1)}%</b>
                </div>
                <div class="meta">Every asset has a capital budget. Its trend gate decides how much of it is used;
                in choppy or turbulent phases the gates close and the unused budget stays in USDT.</div>`;
        }
        const regime = this.data.regime[symbol];
        const i = live.symbols.indexOf(symbol);
        const color = asset.change >= 0 ? "#0afebc" : "#ff5d7a";
        return `${sparkline(asset.spark, color)}
            <div class="grid">
                <span>Price</span><b>${asset.price >= 100 ? asset.price.toFixed(0) : asset.price.toFixed(3)} USDT</b>
                <span>Data since</span><b>${asset.listed}</b>
                <span>${this.data.lookback}-day change</span><b class="${tone(asset.change)}">${pct(asset.change)}</b>
                <span>Regime</span><b><span class="state ${regime.stateName}">${regime.stateName}</span></b>
                <span>Direction score</span><b class="${tone(live.direction[i])}">${signed(live.direction[i])}</b>
                <span>Trend gate</span><b>${(live.gate[i] * 100).toFixed(0)}% open</b>
                <span>Position</span><b>${side(live.positions[i])} ${Math.abs(live.positions[i]) >= POSITION_EPSILON ? `${(Math.abs(live.positions[i]) * 100).toFixed(1)}%` : ""}</b>
            </div>`;
    }

    ratioPanel(symbol) {
        const rows = this.data.pairs.filter((p) => p.base === symbol).sort((a, b) => b.sharpe - a.sharpe);
        const maxAbs = Math.max(...rows.map((p) => Math.abs(p.sharpe)), 1e-9);
        const relative = mean(rows.filter((p) => p.quote !== this.cash).map((p) => p.sharpe));
        const absolute = rows.find((p) => p.quote === this.cash);
        const list = rows.map((p) => `
            <div class="pair-row ${p.quote === this.cash ? "cash-row" : ""}">
                <span class="sym">${p.base}/${p.quote}</span>
                <div class="bar"><i class="${p.sharpe >= 0 ? "pos-bg" : "neg-bg"}" style="width:${Math.max(3, (100 * Math.abs(p.sharpe)) / maxAbs)}%"></i></div>
                <span class="val ${tone(p.change)}">${pct(p.change, 0)}</span>
                <span class="val ${tone(p.sharpe)}">${signed(p.sharpe)}</span>
            </div>`).join("");
        const example = rows.find((p) => p.quote !== this.cash);
        const inverse = example && this.pairs.get(`${example.quote}/${example.base}`);
        return `
            <div class="grid">
                <span>Avg. Sharpe vs. assets</span><b class="${tone(relative)}">${signed(relative)}</b>
                <span>Absolute strength · ${symbol}/${this.cash} Sharpe</span><b class="${tone(absolute.sharpe)}">${signed(absolute.sharpe)}</b>
            </div>
            <div class="pair-row pair-head"><span>Pair</span><span>Sharpe</span><span class="val">Change</span><span class="val">Sharpe</span></div>
            <div class="pairs">${list}</div>
            ${inverse ? `<div class="inverse">Inverse pairs are not mirror images: ${example.base}/${example.quote} ${pct(example.change)}
                vs. ${inverse.base}/${inverse.quote} ${pct(inverse.change)}</div>` : ""}`;
    }

    pairPanel(pair) {
        const inverse = this.pairs.get(`${pair.quote}/${pair.base}`);
        const verdict = pair.change >= 0
            ? `<span class="pos">${pair.base} outperforms ${pair.quote}</span>`
            : `<span class="neg">${pair.base} underperforms ${pair.quote}</span>`;
        const role = pair.quote === this.cash
            ? `Feeds the <b>absolute strength</b> of ${pair.base} (its trend in dollar terms) and its <b>RSI layer</b> (ratio vs. USD)`
            : pair.base === this.cash
                ? `Inverse of ${pair.quote}/${this.cash}; shown for completeness, the model uses ${pair.quote}/${this.cash}`
                : `Feeds the <b>RSI layer</b> of ${pair.base} (RSI of this ratio, activated, averaged with its other ratios)`;
        return `
            <div class="verdict">${verdict}</div>
            <div class="grid">
                <span>Ratio change</span><b class="${tone(pair.change)}">${pct(pair.change)}</b>
                <span>Ratio Sharpe</span><b class="${tone(pair.sharpe)}">${signed(pair.sharpe)}</b>
            </div>
            ${inverse ? `<div class="inverse">Inverse ${inverse.base}/${inverse.quote}: change <b class="${tone(inverse.change)}">${pct(inverse.change)}</b>,
                Sharpe <b class="${tone(inverse.sharpe)}">${signed(inverse.sharpe)}</b>, not simply the negative</div>` : ""}
            <div class="meta">${role}</div>`;
    }

    // RSI layer of one asset: per ratio RSI -> EMA signal -> activation, then the average replaces the relative strength
    rsiPanel(symbol, focus) {
        const v = this.variant, p = v.params;
        const i = v.live.symbols.indexOf(symbol);
        const d = this.simulator.rsiDetail(p, v.allowShort, i);
        const number = (value, digits = 1) => (Number.isFinite(value) ? value.toFixed(digits) : "–");
        const rows = d.rows.map((row) => `
            <tr class="${row.off ? "muted" : ""} ${row.quote === focus ? "focus" : ""}">
                <td>${symbol}/${row.quote}</td>
                <td>${number(row.rsi)}</td>
                <td class="${tone(row.x)}">${number(row.signal)}</td>
                ${v.allowShort ? `<td>${number(row.p, 2)}</td>` : ""}
                <td class="${Math.abs(row.active) < 1e-9 ? "dim" : tone(row.active)}"><b>${Number.isFinite(row.active) ? signed(row.active) : "–"}</b></td>
            </tr>`).join("");
        const activation = v.allowShort
            ? `p = sigmoid(${p.rsiSteepness.toFixed(1)} · x), neutral ${(0.5 - p.rsiNeutral).toFixed(2)}–${(0.5 + p.rsiNeutral).toFixed(2)} → 0, else 2p − 1 beyond the zone`
            : `max(0, x − ${p.rsiNeutralLong.toFixed(2)}) / (1 − ${p.rsiNeutralLong.toFixed(2)})${p.rsiNeutralLong > 0 ? ` (signal above ${(50 + 50 * p.rsiNeutralLong).toFixed(0)})` : ""}`;
        const share = this.directionShares().rsi ?? 0;
        return `
            <div class="step"><span>1</span>RSI (${p.rsiLength}) of every ratio, signal = EMA (${p.rsiSignal}) of the RSI</div>
            <div class="step"><span>2</span>x = (signal − 50) / 50, activation per ratio: ${activation}</div>
            <div class="step"><span>3</span>Average over all ${symbol} ratios ÷ ${d.scale.toFixed(3)} (in-sample spread) replaces the relative strength</div>
            <table class="softmax">
                <tr><th>Ratio</th><th>RSI</th><th>Signal</th>${v.allowShort ? "<th>p</th>" : ""}<th>Output</th></tr>
                ${rows}
            </table>
            <div class="learned">
                <span>Average activation (${symbol})</span><b class="${tone(d.average)}">${signed(d.average)}</b>
                <span>RSI feature (to the direction score)</span><b class="${tone(d.feature)}">${signed(d.feature)}</b>
                <span>Share in the direction score</span><b>${(share * 100).toFixed(0)}%</b>
            </div>`;
    }

    regimePanel(metric) {
        const values = this.data.assets.filter((a) => !a.cash).map((asset) => ({ symbol: asset.symbol, ...this.data.regime[asset.symbol] }));
        const format = (row) => {
            const v = row[metric.key];
            if (metric.format === "percent") return pct(v);
            if (metric.format === "signed") return signed(v);
            if (metric.format === "ratio") return `${v.toFixed(2)}×`;
            return `<span class="state ${row.stateName}">${row.stateName}</span>`;
        };
        const maxAbs = Math.max(...values.map((row) => Math.abs(row[metric.key])), 1e-9);
        const rows = values.map((row) => {
            const v = row[metric.key];
            const good = metric.direction * (metric.format === "ratio" ? v - 1 : v) >= 0;
            const width = metric.format === "state" ? 100 * (v + 1) / 2 : (100 * Math.abs(v)) / maxAbs;
            return `<div class="bar-row">
                <span class="sym">${row.symbol}</span>
                <div class="bar"><i class="${good ? "pos-bg" : "neg-bg"}" style="width:${Math.max(width, 3)}%"></i></div>
                <span class="val">${format(row)}</span>
            </div>`;
        }).join("");

        const feature = METRIC_FEATURE[metric.key];
        const params = this.variant.params;
        const direction = this.directionShares()[feature];
        const gate = params.gate[feature];
        return `<div class="bars">${rows}</div>
            <div class="learned">
                ${direction !== undefined ? `<span>Share in the direction score</span><b>${(direction * 100).toFixed(0)}%</b>` : ""}
                ${gate !== undefined ? `<span>Weight in the trend gate${feature === "vol_regime" ? " (long)" : ""}</span><b class="${tone(gate)}">${signed(gate)}</b>` : ""}
                ${feature === "vol_regime" && this.variant.allowShort ? `<span>Weight in the trend gate (short)</span><b class="${tone(params.volatilityShort)}">${signed(params.volatilityShort)}</b>` : ""}
            </div>`;
    }

    decisionPanel(focus) {
        const live = this.variant.live;
        const p = this.variant.params;
        const rows = live.symbols.map((symbol, i) => `
            <tr class="${symbol === focus ? "focus" : ""} ${live.available[i] ? "" : "muted"}">
                <td>${symbol}</td>
                <td class="${tone(live.direction[i])}">${signed(live.direction[i])}</td>
                <td>${(live.gate[i] * 100).toFixed(0)}%</td>
                <td>${(live.budget[i] * 100).toFixed(1)}%</td>
                <td>${signed(live.side[i])}</td>
                <td><b>${(Math.abs(live.positions[i]) * 100).toFixed(1)}%</b></td>
                <td>${side(live.positions[i])}</td>
            </tr>`).join("");

        const i = live.symbols.indexOf(focus);
        const formula = i >= 0
            ? `position<sub>${focus}</sub> = budget × gate × side = ${(live.budget[i] * 100).toFixed(1)}% × ${live.gate[i].toFixed(2)} × ${signed(live.side[i])} = <b>${pct(live.positions[i])}</b>`
            : `${this.cash} = 1 − Σ |positions| = <b>${(live.cash * 100).toFixed(1)}%</b>`;
        const sideRule = this.variant.allowShort ? "tanh(2s): +1 long, −1 short" : "sigmoid(4s): long only";

        return `
            <div class="step"><span>1</span>Direction s = trend features with positive weights, smoothed (half-life ${live.halflife.toFixed(1)} days)</div>
            <div class="step"><span>2</span>Trend gate: threshold ${p.threshold.toFixed(2)}${this.variant.allowShort ? ` long / ${p.thresholdShort.toFixed(2)} short` : ""}</div>
            <div class="step"><span>3</span>Budget = softmax(|s| / T) over listed assets, T = ${live.temperature.toFixed(2)}</div>
            <div class="step"><span>4</span>Position = budget × gate × side (${sideRule}) · ${this.cash} gets the rest</div>
            <table class="softmax">
                <tr><th>Asset</th><th>s</th><th>Gate</th><th>Budget</th><th>Side</th><th>Size</th><th></th></tr>
                ${rows}
                <tr class="${focus === this.cash ? "focus" : ""}"><td>${this.cash}</td><td></td><td></td><td></td><td></td>
                    <td><b>${(live.cash * 100).toFixed(1)}%</b></td><td><span class="side cash">CASH</span></td></tr>
            </table>
            <div class="formula">${formula}</div>`;
    }
}
