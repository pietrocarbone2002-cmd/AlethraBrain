"use strict";

// Live simulator for manual parameters: the same network forward pass and backtest as
// alethra_model.py (AlethraNet.forward + simulate), on the features computed in Python.
// Works on the daily bars of the model; "day" means one daily bar.

class Simulator {
    constructor(model, data) {
        this.model = model;
        this.data = data;
        this.n = data.assets;
        this.f = data.featureCount;
        this.offset = model.start - data.first;               // warmup days before the first trade
        this.days = model.end - model.start + 1;
        this.prices = Float64Array.from(data.prices);
        this.funding = Float64Array.from(data.funding);       // per bar and asset from the first trade (longs pay)
        this.features = {};
        this.available = {};
        for (const [lookback, values] of Object.entries(data.features)) {
            const x = new Float32Array(values.length);
            const rows = values.length / (this.n * this.f);
            const available = new Uint8Array(rows * this.n);
            for (let r = 0; r < rows; r++) {
                for (let i = 0; i < this.n; i++) {
                    let ok = 1;
                    for (let k = 0; k < this.f; k++) {
                        const v = values[(r * this.n + i) * this.f + k];
                        if (v === null) ok = 0;
                        x[(r * this.n + i) * this.f + k] = v ?? 0;
                    }
                    available[r * this.n + i] = ok;
                }
            }
            this.features[lookback] = x;
            this.available[lookback] = available;
        }
        // Originals (all assets active); switched-off assets are removed from copies of these
        this.baseFeatures = Object.fromEntries(Object.entries(this.features).map(([lb, x]) => [lb, x.slice()]));
        this.baseAvailable = Object.fromEntries(Object.entries(this.available).map(([lb, a]) => [lb, a.slice()]));
        this.excluded = new Set();
        this.excludedKey = "";
        // Raw prices of the whole history (NaN before listing) for the RSI layer
        this.rawPrices = Float64Array.from(data.rawPrices, (v) => (v === null ? NaN : v));
        this.rawRows = this.rawPrices.length / this.n;
        this.ratios = this.n + 1;                              // every other asset + USD
        this.signalCache = new Map();
        const index = (name) => model.features.indexOf(name);
        this.rsiIndex = index("rsi");
        this.directionIndex = model.directionFeatures.map(index);
        this.trendIndex = ["efficiency", "trend", "abs_sharpe"].map(index);
        this.volatilityIndex = index("vol_regime");
    }

    // Switched-off assets (indices of the risky assets): they become unavailable, and their ratios drop out of
    // the RSI layer of every other asset.
    setExcluded(excluded) {
        const key = [...excluded].sort().join(",");
        if (key === this.excludedKey) return;
        this.excludedKey = key;
        this.excluded = new Set(excluded);
        const n = this.n, f = this.f;
        for (const lookback of Object.keys(this.features)) {
            const x = this.features[lookback], available = this.available[lookback];
            x.set(this.baseFeatures[lookback]);
            available.set(this.baseAvailable[lookback]);
            if (!excluded.size) continue;
            const rows = x.length / (n * f);
            for (let r = 0; r < rows; r++) {
                for (const i of excluded) {
                    available[r * n + i] = 0;
                    for (let k = 0; k < f; k++) x[(r * n + i) * f + k] = 0;
                }
            }
        }
    }

    // --- RSI layer --------------------------------------------------------------------------------
    // Same calculation as alethra_model.rsi_series / ratio_signals / rsi_scale.

    // RSI (Wilder) and its EMA signal of one series; NaN before enough history
    static rsiSeries(values, length, signal) {
        const T = values.length;
        const rsi = new Float64Array(T).fill(NaN), out = new Float64Array(T).fill(NaN);
        let s0 = 0;
        while (s0 < T && !Number.isFinite(values[s0])) s0++;
        const m = T - s0;
        if (m <= length + signal) return { rsi, signal: out };
        let gain = 0, loss = 0;
        for (let t = 1; t <= length; t++) {
            const change = values[s0 + t] - values[s0 + t - 1];
            gain += Math.max(change, 0);
            loss += Math.max(-change, 0);
        }
        gain /= length;
        loss /= length;
        for (let t = length; t < m; t++) {
            if (t > length) {
                const change = values[s0 + t] - values[s0 + t - 1];
                gain = (gain * (length - 1) + Math.max(change, 0)) / length;
                loss = (loss * (length - 1) + Math.max(-change, 0)) / length;
            }
            rsi[s0 + t] = loss === 0 ? (gain === 0 ? 50 : 100) : 100 - 100 / (1 + gain / loss);
        }
        const alpha = 2 / (signal + 1), first = length + signal - 1;
        let e = 0;
        for (let t = length; t <= first; t++) e += rsi[s0 + t];
        e /= signal;
        out[s0 + first] = e;
        for (let t = first + 1; t < m; t++) {
            e = alpha * rsi[s0 + t] + (1 - alpha) * e;
            out[s0 + t] = e;
        }
        return { rsi, signal: out };
    }

    // Centered signals x = (EMA(RSI) - 50) / 50 of every ratio, for the feature rows (from data.first),
    // plus the raw RSI / signal on the last bar (hover panel) and the in-sample scale. Cached per lengths.
    signals(length, signal) {
        const key = `${length}|${signal}`;
        if (this.signalCache.has(key)) return this.signalCache.get(key);
        const n = this.n, R = this.ratios, T = this.rawRows, first = this.data.first;
        const rows = T - first;
        const x = new Float64Array(rows * n * R).fill(NaN);
        const last = { rsi: [], signal: [] };
        const all = new Float64Array(T * n * R).fill(NaN);     // whole history, for the scale
        const series = new Float64Array(T);
        for (let i = 0; i < n; i++) {
            last.rsi.push(new Array(R).fill(NaN));
            last.signal.push(new Array(R).fill(NaN));
            for (let j = 0; j < R; j++) {
                if (j === i) continue;
                for (let t = 0; t < T; t++) {
                    series[t] = j < n ? this.rawPrices[t * n + i] / this.rawPrices[t * n + j] : this.rawPrices[t * n + i];
                }
                const result = Simulator.rsiSeries(series, length, signal);
                for (let t = 0; t < T; t++) {
                    const v = (result.signal[t] - 50) / 50;
                    all[(t * n + i) * R + j] = v;
                    if (t >= first) x[((t - first) * n + i) * R + j] = v;
                }
                last.rsi[i][j] = result.rsi[T - 1];
                last.signal[i][j] = result.signal[T - 1];
            }
        }
        // In-sample std of the average raw signal per asset (population std over all rows and assets)
        const averages = [];
        for (let t = this.data.scaleStart; t < this.data.scaleEnd; t++) {
            for (let i = 0; i < n; i++) {
                let total = 0, count = 0;
                for (let j = 0; j < R; j++) {
                    const v = all[(t * n + i) * R + j];
                    if (Number.isFinite(v)) {
                        total += v;
                        count += 1;
                    }
                }
                if (count) averages.push(total / count);
            }
        }
        const meanAverage = averages.reduce((a, b) => a + b, 0) / (averages.length || 1);
        const variance = averages.reduce((a, b) => a + (b - meanAverage) ** 2, 0) / (averages.length || 1);
        const scale = Math.sqrt(variance) || 1;
        const result = { x, rows, last, scale };
        this.signalCache.set(key, result);
        return result;
    }

    // Activation of one centered ratio signal: long only max(0, x - zone) / (1 - zone);
    // long/short 2 * sigmoid(k x) - 1 with the neutral zone around p = 0.5 set to 0
    static rsiActivation(x, params, allowShort) {
        if (allowShort) {
            const s = 2 / (1 + Math.exp(-params.rsiSteepness * x)) - 1;
            const h = 2 * params.rsiNeutral;
            return (Math.sign(s) * Math.max(0, Math.abs(s) - h)) / (1 - h);
        }
        const z = params.rsiNeutralLong;
        return Math.max(0, x - z) / (1 - z);
    }

    // RSI layer output per feature row and asset (average activation over the active ratios / scale)
    rsiFeature(params, allowShort) {
        const { x, rows, scale } = this.signals(params.rsiLength, params.rsiSignal);
        const n = this.n, R = this.ratios, clip = this.data.clip;
        const out = new Float64Array(rows * n);
        for (let r = 0; r < rows; r++) {
            for (let i = 0; i < n; i++) {
                let total = 0, count = 0;
                for (let j = 0; j < R; j++) {
                    const v = x[(r * n + i) * R + j];
                    if (!Number.isFinite(v) || (j < n && this.excluded.has(j))) continue;
                    total += Simulator.rsiActivation(v, params, allowShort);
                    count += 1;
                }
                out[r * n + i] = count ? clamp(total / count / scale, -clip, clip) : 0;
            }
        }
        return out;
    }

    // Everything the RSI hover panel shows for one asset on the last bar
    rsiDetail(params, allowShort, i) {
        const { last, scale } = this.signals(params.rsiLength, params.rsiSignal);
        const n = this.n, rows = [];
        let total = 0, count = 0;
        for (let j = 0; j < this.ratios; j++) {
            if (j === i) continue;
            const rsi = last.rsi[i][j], signal = last.signal[i][j];
            const off = j < n && this.excluded.has(j);
            const x = (signal - 50) / 50;
            const active = Number.isFinite(x) ? Simulator.rsiActivation(x, params, allowShort) : NaN;
            if (Number.isFinite(x) && !off) {
                total += active;
                count += 1;
            }
            rows.push({ quote: j < n ? this.model.symbols[j] : this.model.cash, rsi, signal, x, active, off,
                        p: allowShort ? 1 / (1 + Math.exp(-params.rsiSteepness * x)) : null });
        }
        const average = count ? total / count : 0;
        return { rows, average, scale, feature: clamp(average / scale, -this.data.clip, this.data.clip) };
    }

    // Causal EMA over the time axis, padded with the first value (like AlethraNet.smooth).
    // Same truncated, normalized kernel of `smoothing` bars, computed with a running sum: O(rows) per asset.
    smooth(series, rows, halflife) {
        const L = this.data.smoothing, n = this.n;
        const decay = Math.exp(-Math.LN2 / halflife);
        const tail = decay ** L;
        let total = 0;
        for (let l = 0; l < L; l++) total += decay ** l;
        const out = new Float64Array(series.length);
        for (let i = 0; i < n; i++) {
            const first = series[i];
            let sum = first * total;                 // bar 0: the whole window is padding
            out[i] = sum / total;
            for (let r = 1; r < rows; r++) {
                const leaving = r - L >= 0 ? series[(r - L) * n + i] : first;
                sum = decay * sum + series[r * n + i] - tail * leaving;
                out[r * n + i] = sum / total;
            }
        }
        return out;
    }

    // params: same keys as AlethraNet.describe(); returns positions per bar + live internals
    forward(params, lookback, allowShort) {
        const x = this.features[String(lookback)], available = this.available[String(lookback)];
        const n = this.n, f = this.f;
        const rows = x.length / (n * f);
        const directionWeights = this.model.directionFeatures.map((name) => params.direction[name]);
        const weightSum = directionWeights.reduce((a, b) => a + b, 0) || 1;
        const dw = directionWeights.map((w) => w / weightSum);
        const tw = ["efficiency", "trend", "abs_sharpe"].map((name) => params.gate[name]);
        const di = this.directionIndex, ti = this.trendIndex, vi = this.volatilityIndex, ri = this.rsiIndex;
        const rsi = this.rsiFeature(params, allowShort);

        const rawDirection = new Float64Array(rows * n);
        const rawClean = new Float64Array(rows * n);
        const rawVolatility = new Float64Array(rows * n);
        for (let cell = 0; cell < rows * n; cell++) {
            const base = cell * f;
            let d = 0, c = 0;
            for (let j = 0; j < di.length; j++) d += dw[j] * (di[j] === ri ? rsi[cell] : x[base + di[j]]);
            for (let j = 0; j < ti.length; j++) c += tw[j] * Math.abs(x[base + ti[j]]);
            rawDirection[cell] = params.scale * d;
            rawClean[cell] = c;
            rawVolatility[cell] = x[base + vi];
        }
        const direction = this.smooth(rawDirection, rows, params.halflife);
        const clean = this.smooth(rawClean, rows, params.halflife);
        const volatility = this.smooth(rawVolatility, rows, params.halflife);

        const days = rows - this.offset;
        const out = { positions: new Float64Array(days * n), cash: new Float64Array(days) };
        const strength = new Float64Array(n), gate = new Float64Array(n), side = new Float64Array(n);
        const trend = new Float64Array(n), budget = new Float64Array(n);
        const T = params.temperature;
        let internals = null;
        for (let t = 0; t < days; t++) {
            const r = t + this.offset;
            let max = -Infinity;
            for (let i = 0; i < n; i++) {
                const d = direction[r * n + i];
                const shortSide = allowShort && d < 0;
                const wv = shortSide ? params.volatilityShort : params.gate.vol_regime;
                const threshold = shortSide ? params.thresholdShort : params.threshold;
                const trendiness = clean[r * n + i] + wv * volatility[r * n + i];
                trend[i] = trendiness;
                gate[i] = 1 / (1 + Math.exp(-params.sharpness * (trendiness - threshold)));
                side[i] = allowShort ? Math.tanh(2 * d) : 1 / (1 + Math.exp(-4 * d));
                strength[i] = allowShort ? Math.abs(d) : d;
                if (available[r * n + i]) max = Math.max(max, strength[i] / T);
            }
            let total = 0;
            for (let i = 0; i < n; i++) {
                budget[i] = available[r * n + i] ? Math.exp(strength[i] / T - max) : 0;
                total += budget[i];
            }
            let used = 0;
            for (let i = 0; i < n; i++) {
                budget[i] = total > 0 ? budget[i] / total : 0;
                const position = budget[i] * gate[i] * side[i];
                out.positions[t * n + i] = position;
                used += Math.abs(position);
            }
            out.cash[t] = 1 - used;
            if (t === days - 1) {
                internals = {
                    direction: Array.from({ length: n }, (_, i) => direction[r * n + i]),
                    trendiness: Array.from(trend), gate: Array.from(gate), budget: Array.from(budget), side: Array.from(side),
                    rsi: Array.from({ length: n }, (_, i) => rsi[r * n + i]),
                    available: Array.from({ length: n }, (_, i) => !!available[r * n + i]),
                };
            }
        }
        out.internals = internals;
        return out;
    }

    // --- risk controls + backtest (same as alethra_model.risk_controls / backtest_loop) ---------------

    // Position cap, BTC filter and volatility targeting for the positions of every bar from the first trade
    riskControls(positions, params) {
        const p = { ...this.data.riskDefaults, ...params };
        const n = this.n, days = positions.length / n, start = this.model.start, raw = this.rawPrices;
        const out = new Float64Array(positions.length);
        for (let k = 0; k < positions.length; k++) out[k] = clamp(positions[k], -p.maxWeight, p.maxWeight);
        if (p.btcFilter > 0) {
            const btc = 0, alpha = 2 / (Math.round(p.btcLength) + 1);
            let e = NaN;
            const below = new Uint8Array(this.rawRows);
            for (let t = 0; t < this.rawRows; t++) {
                const v = raw[t * n + btc];
                if (Number.isFinite(v)) e = Number.isFinite(e) ? alpha * v + (1 - alpha) * e : v;
                below[t] = Number.isFinite(v) && v < e ? 1 : 0;
            }
            for (let t = 0; t < days; t++) {
                if (!below[start + t]) continue;
                for (let i = 0; i < n; i++) {
                    if (i !== btc && out[t * n + i] > 0) out[t * n + i] *= 1 - p.btcFilter;
                }
            }
        }
        if (p.volTarget > 0) {
            const window = Math.round(p.volWindow), annual = Math.sqrt(this.data.periodsPerYear);
            for (let t = 0; t < days; t++) {
                const row = start + t;
                let portfolio = 0;
                for (let i = 0; i < n; i++) {
                    let count = 0, total = 0;
                    const from = Math.max(1, row - window + 1);
                    for (let r = from; r <= row; r++) {
                        const v = raw[r * n + i] / raw[(r - 1) * n + i] - 1;
                        if (Number.isFinite(v)) { total += v; count += 1; }
                    }
                    let sigma = 0;
                    if (count >= 2) {
                        const mean = total / count;
                        let variance = 0;
                        for (let r = from; r <= row; r++) {
                            const v = raw[r * n + i] / raw[(r - 1) * n + i] - 1;
                            if (Number.isFinite(v)) variance += (v - mean) ** 2;
                        }
                        sigma = Math.sqrt(variance / count) * annual;
                    }
                    portfolio += Math.abs(out[t * n + i]) * sigma;
                }
                const scale = portfolio > 0 ? Math.min(1, p.volTarget / portfolio) : 1;
                for (let i = 0; i < n; i++) out[t * n + i] *= scale;
            }
        }
        if (p.minPosition > 0) {
            // Tiny positions are not traded: e.g. 0.5 % BTC + 99.5 % cash -> 100 % cash
            for (let k = 0; k < out.length; k++) if (Math.abs(out[k]) < p.minPosition) out[k] = 0;
        }
        return out;
    }

    // Bar-by-bar backtest: targets decided at each close (after the drawdown brake), executed `delay` bars later,
    // drifting with the prices, fee on the turnover, funding on the held positions.
    // costs: { fee, funding (bool), delay (bars) }; params: drawdown brake (ddBrake, ddExposure)
    backtest(targets, costs, params = {}) {
        const n = this.n, days = this.days;
        const fee = costs.fee ?? this.model.fee, delay = Math.round(costs.delay ?? 0), withFunding = costs.funding !== false;
        const brake = params.ddBrake ?? 0, exposure = params.ddExposure ?? 0.5;
        const equity = new Float64Array(days);
        equity[0] = this.data.startCapital;
        const decided = new Float64Array(days * n), executed = new Float64Array(days * n);
        const pnl = new Float64Array(days * n);      // profit per bar and asset in money (fees and funding included)
        let previous = new Float64Array(n), peak = equity[0];
        let trades = 0, reallocations = 0, fees = 0, funding = 0, braked = false;
        for (let t = 0; t < days - 1; t++) {
            peak = Math.max(peak, equity[t]);
            braked = brake > 0 && equity[t] / peak - 1 <= -brake;
            const factor = braked ? exposure : 1;
            for (let i = 0; i < n; i++) decided[t * n + i] = targets[t * n + i] * factor;
            let turnover = 0, changed = false, move = 0, cost = 0;
            const drifted = new Float64Array(n);
            for (let i = 0; i < n; i++) {
                const p = t >= delay ? decided[(t - delay) * n + i] : 0;
                executed[t * n + i] = p;
                const change = Math.abs(p - previous[i]);
                turnover += change;
                if (change > 0.01) {
                    trades += 1;
                    changed = true;
                }
                const growth = this.prices[(t + 1) * n + i] / this.prices[t * n + i];
                move += p * (growth - 1);
                if (withFunding) cost += p * this.funding[(t + 1) * n + i];
                drifted[i] = p * growth;
            }
            const path = Math.max(1 + move - cost, 1e-6);
            for (let i = 0; i < n; i++) drifted[i] /= path;
            // Split the equity change over the assets: price move and funding of the position, minus its fee
            for (let i = 0; i < n; i++) {
                const p = executed[t * n + i];
                const r = this.prices[(t + 1) * n + i] / this.prices[t * n + i] - 1 - (withFunding ? this.funding[(t + 1) * n + i] : 0);
                pnl[t * n + i] = equity[t] * ((1 - fee * turnover) * p * r - fee * Math.abs(p - previous[i]));
            }
            if (changed) reallocations += 1;
            fees += fee * turnover * equity[t];
            funding += cost * equity[t] * (1 - fee * turnover);
            equity[t + 1] = equity[t] * (1 - fee * turnover) * path;
            previous = drifted;
        }
        // Brake state for the decision on the last bar (live)
        peak = Math.max(peak, equity[days - 1]);
        braked = brake > 0 && equity[days - 1] / peak - 1 <= -brake;

        let cashTotal = 0, cashHalf = 0, shortDays = 0;
        for (let t = 0; t < days - 1; t++) {
            let used = 0, short = false;
            for (let i = 0; i < n; i++) {
                const p = executed[t * n + i];
                used += Math.abs(p);
                if (p < -0.01) short = true;
            }
            cashTotal += 1 - used;
            if (1 - used > 0.5) cashHalf += 1;
            if (short) shortDays += 1;
        }
        const segment = (first, last) => this.segmentStats(equity, first, last);
        return {
            equity: Array.from(equity),
            executed,
            pnl,
            brakedAtEnd: braked,
            stats: {
                overall: segment(this.model.start, this.model.end),
                ...Object.fromEntries(Object.entries(this.model.split).map(([name, bounds]) => [name, segment(...bounds)])),
                rebalances: days - 1,
                reallocations, trades, fees, funding,
                avgCash: cashTotal / (days - 1),
                cashShare: cashHalf / (days - 1),
                shortShare: shortDays / (days - 1),
            },
        };
    }

    // Allocation rows [bar][asset..., cash] of executed positions
    allocationRows(executed) {
        const n = this.n;
        const flat = new Float64Array(this.days * (n + 1));
        for (let t = 0; t < this.days; t++) {
            let used = 0;
            for (let i = 0; i < n; i++) {
                flat[t * (n + 1) + i] = executed[t * n + i];
                used += Math.abs(executed[t * n + i]);
            }
            flat[t * (n + 1) + n] = 1 - used;
        }
        return { start: this.model.start, every: 1, flat, width: n + 1 };
    }

    // A variant from Python (e.g. a walk-forward model) recomputed with other costs: same decisions, new backtest
    rebacktest(variant, costs) {
        const n = this.n, r = variant.rebalances;
        const targets = new Float64Array(this.days * n);
        const count = r.positions ? r.positions.length : r.flat.length / r.width;
        for (let t = 0; t < Math.min(count, this.days); t++) {
            const row = r.positions ? r.positions[t] : r.flat.subarray(t * r.width, (t + 1) * r.width);
            for (let i = 0; i < n; i++) targets[t * n + i] = row[i];
        }
        const result = this.backtest(targets, costs, variant.params);
        return { ...variant, equity: result.equity, stats: result.stats, rebalances: this.allocationRows(result.executed),
                 trace: { executed: result.executed, pnl: result.pnl } };
    }

    segmentStats(equity, first, last) {
        const e = equity.slice(first - this.model.start, last - this.model.start + 1);
        const n = e.length - 1;
        const total = e[n] / e[0] - 1;
        const cagr = e[n] > 0 ? (e[n] / e[0]) ** ((this.model.periodsPerYear ?? 365) / n) - 1 : -1;
        let peak = -Infinity, drawdown = 0, gains = 0, losses = 0;
        for (let i = 0; i <= n; i++) {
            peak = Math.max(peak, e[i]);
            drawdown = Math.min(drawdown, e[i] / peak - 1);
            if (i > 0) {
                const r = e[i] / e[i - 1] - 1;
                if (r > 0) gains += r;
                else losses -= r;
            }
        }
        return {
            first, last, return: total, cagr, maxDrawdown: drawdown,
            calmar: drawdown < 0 ? cagr / Math.abs(drawdown) : null,
            omega: losses > 0 ? gains / losses : null,
        };
    }

    // A complete variant (same shape as the exported Python variants) for the given parameters
    variant(params, lookback, allowShort, name = "Custom parameters", excluded = new Set(), costs = {}) {
        this.setExcluded(excluded);
        const forward = this.forward(params, lookback, allowShort);
        const targets = this.riskControls(forward.positions, params);
        const result = this.backtest(targets, costs, params);
        const n = this.n, last = this.days - 1;
        const factor = result.brakedAtEnd ? params.ddExposure : 1;
        const positions = Array.from(targets.slice(last * n, (last + 1) * n), (p) => p * factor);
        return {
            key: `${allowShort ? "long_short" : "long_only"}|custom`,
            mode: allowShort ? "long_short" : "long_only",
            allowShort,
            frequency: 1,
            model: name,
            kind: "custom",
            lookback,
            params,
            history: [],
            equity: result.equity,
            rebalances: this.allocationRows(result.executed),
            stats: result.stats,
            trace: { executed: result.executed, pnl: result.pnl },
            live: {
                day: this.model.end,
                symbols: this.model.symbols,
                ...forward.internals,
                positions,
                cash: 1 - positions.reduce((a, b) => a + Math.abs(b), 0),
                braked: result.brakedAtEnd,
                temperature: params.temperature,
                halflife: params.halflife,
            },
        };
    }
}
