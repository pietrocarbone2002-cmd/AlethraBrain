"use strict";

// Top of the dashboard: the portfolio value as a plain equity curve (time range buttons, hover shows the value) and
// the current allocation as a donut with the coin logos. Colors and fonts: the --chart-* variables (charts.js).

const COINS = {
    BTC: { name: "Bitcoin", color: "#f7931a" },
    ETH: { name: "Ethereum", color: "#627eea" },
    HYPE: { name: "Hyperliquid", color: "#97fce4" },
    SOL: { name: "Solana", color: "#9945ff" },
    NEAR: { name: "NEAR", color: "#dfe3f0" },
    INJ: { name: "Injective", color: "#16a6f5" },
    USDT: { name: "Tether (cash)", color: "#26a17b" },
    USDC: { name: "USD Coin (cash)", color: "#2775ca" },
};

const KNOWN_LOGOS = new Set(Object.keys(COINS));

function coinLogo(symbol) {
    return KNOWN_LOGOS.has(symbol) ? `assets/coins/${symbol.toLowerCase()}.png` : "assets/hyperliquid_blob.svg";
}

// Time ranges of the value chart, in days (null = whole history, "ytd" = since 1 January)
const VALUE_RANGES = [["1M", 30], ["3M", 91], ["6M", 182], ["1Y", 365], ["YTD", "ytd"], ["All", null]];

class ValueChart {
    constructor(canvas, tip) {
        this.canvas = canvas;
        this.tip = tip;
        this.ctx = canvas.getContext("2d");
        this.range = "1Y";
        this.log = false;
        this.data = null;            // { values, times (ms, increasing) }
        this.hover = null;
        new ResizeObserver(() => this.draw()).observe(canvas.parentElement);
        canvas.addEventListener("pointermove", (event) => {
            const box = canvas.getBoundingClientRect();
            this.hover = { x: event.clientX - box.left, y: event.clientY - box.top };
            this.draw();
        });
        canvas.addEventListener("pointerleave", () => {
            this.hover = null;
            this.draw();
        });
    }

    setData(values, times) {
        this.data = values && values.length >= 2 ? { values, times } : null;
        this.draw();
    }

    setRange(range) {
        this.range = range;
        this.draw();
    }

    setLog(log) {
        this.log = log;
        this.draw();
    }

    // First visible index of the selected range (the last point before the range starts, so the line begins at its edge)
    first() {
        const { times } = this.data;
        const last = times.length - 1;
        const days = VALUE_RANGES.find(([key]) => key === this.range)?.[1];
        if (days === null || days === undefined) return 0;
        const end = new Date(times[last]);
        const from = days === "ytd" ? Date.UTC(end.getUTCFullYear(), 0, 1) : times[last] - days * 86400000;
        const i = times.findIndex((t) => t >= from);
        return Math.max(0, Math.min(last - 1, i - 1));
    }

    // Value change over the selected range (for the header); null without data
    change() {
        if (!this.data) return null;
        const { values } = this.data;
        return values[values.length - 1] / values[this.first()] - 1;
    }

    draw() {
        const box = this.canvas.parentElement;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = box.clientWidth, h = box.clientHeight;
        if (!w || !h) return;
        if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
            this.canvas.width = Math.round(w * dpr);
            this.canvas.height = Math.round(h * dpr);
            this.canvas.style.width = `${w}px`;
            this.canvas.style.height = `${h}px`;
        }
        const ctx = this.ctx;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);
        if (!this.data) {
            this.tip.classList.remove("show");
            return;
        }

        const { values, times } = this.data;
        const first = this.first(), last = values.length - 1;
        const t0 = times[first], t1 = times[last];
        const f = { x0: 4, x1: w - 74, y0: 10, y1: h - 24 };
        let min = Infinity, max = -Infinity;
        for (let i = first; i <= last; i++) {
            min = Math.min(min, values[i]);
            max = Math.max(max, values[i]);
        }
        const log = this.log && min > 0;
        const tf = (v) => (log ? Math.log(v) : v);
        let lo = tf(min), hi = tf(max);
        const pad = (hi - lo || Math.abs(hi) || 1) * 0.08;
        lo -= pad;
        hi += pad;
        const x = (i) => f.x0 + ((times[i] - t0) / Math.max(1, t1 - t0)) * (f.x1 - f.x0);
        const y = (v) => f.y1 - ((tf(v) - lo) / (hi - lo)) * (f.y1 - f.y0);
        const up = values[last] >= values[first];
        const color = up ? CHART_COLORS.strategy : CHART_COLORS.drawdown;
        const rgb = up ? CHART_COLORS.strategyFill : CHART_COLORS.drawdownFill;

        // Grid and price axis
        ctx.font = `11px ${CHART_MONO}`;
        ctx.textBaseline = "middle";
        ctx.textAlign = "left";
        const ticks = log ? logTicks(Math.exp(lo), Math.exp(hi)) : niceTicks(lo, hi, 4);
        for (const t of ticks) {
            const ty = y(t);
            if (ty < f.y0 - 2 || ty > f.y1 + 2) continue;
            ctx.strokeStyle = CHART_COLORS.grid;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(f.x0, Math.round(ty) + 0.5);
            ctx.lineTo(f.x1, Math.round(ty) + 0.5);
            ctx.stroke();
            if (Math.abs(ty - y(values[last])) < 15) continue;      // the last-value tag sits there
            ctx.fillStyle = CHART_COLORS.axis;
            ctx.fillText(money(t), f.x1 + 10, ty);
        }

        // Time axis: hours, days, months or years, depending on the visible span
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.fillStyle = CHART_COLORS.axis;
        const spanDays = (t1 - t0) / 86400000;
        const timeTicks = [];
        const start = new Date(t0);
        if (spanDays <= 2) {
            for (let t = Math.ceil(t0 / 21600000) * 21600000; t <= t1; t += 21600000) timeTicks.push([t, new Date(t).toISOString().slice(11, 16)]);
        } else if (spanDays <= 45) {
            const step = spanDays <= 10 ? 1 : 7;
            for (let t = Date.UTC(start.getUTCFullYear(), start.getUTCMonth(), start.getUTCDate() + 1); t <= t1; t += step * 86400000) {
                timeTicks.push([t, new Date(t).toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" })]);
            }
        } else {
            const every = spanDays > 1500 ? 12 : spanDays > 700 ? 6 : spanDays > 250 ? 3 : 1;
            for (let y = start.getUTCFullYear(), m = start.getUTCMonth() + 1; ; m++) {
                const t = Date.UTC(y, m, 1);
                if (t > t1) break;
                const month = new Date(t).getUTCMonth();
                if (month % every !== 0) continue;
                timeTicks.push([t, every === 12 ? String(new Date(t).getUTCFullYear())
                    : new Date(t).toLocaleDateString("en-US", { month: "short", year: "2-digit", timeZone: "UTC" })]);
            }
        }
        let lastLabel = -Infinity;
        for (const [t, label] of timeTicks) {
            const lx = f.x0 + ((t - t0) / Math.max(1, t1 - t0)) * (f.x1 - f.x0);
            if (lx - lastLabel < 56 || lx > f.x1 - 20 || lx < f.x0 + 10) continue;
            ctx.fillText(label, lx, f.y1 + 8);
            lastLabel = lx;
        }

        // Area and line (about one point per pixel)
        const step = Math.max(1, Math.floor((last - first) / (f.x1 - f.x0)));
        const path = () => {
            ctx.beginPath();
            for (let i = first; i <= last; i += step) (i === first ? ctx.moveTo : ctx.lineTo).call(ctx, x(i), y(values[i]));
            ctx.lineTo(x(last), y(values[last]));
        };
        path();
        ctx.lineTo(x(last), f.y1);
        ctx.lineTo(x(first), f.y1);
        ctx.closePath();
        const gradient = ctx.createLinearGradient(0, f.y0, 0, f.y1);
        gradient.addColorStop(0, `rgba(${rgb}, 0.28)`);
        gradient.addColorStop(1, `rgba(${rgb}, 0)`);
        ctx.fillStyle = gradient;
        ctx.fill();
        path();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.lineJoin = "round";
        ctx.stroke();

        // Last value tag
        const ly = y(values[last]);
        ctx.font = `600 11px ${CHART_MONO}`;
        const text = money(values[last]);
        const tw = ctx.measureText(text).width + 12;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.roundRect(f.x1 + 4, ly - 9, tw, 18, 5);
        ctx.fill();
        ctx.fillStyle = CHART_COLORS.tagText;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(text, f.x1 + 10, ly + 0.5);

        // Hover: crosshair, point and tooltip
        if (this.hover && this.hover.x >= f.x0 && this.hover.x <= f.x1) {
            // Nearest point in time
            const target = t0 + ((this.hover.x - f.x0) / (f.x1 - f.x0)) * (t1 - t0);
            let i = first;
            while (i < last && times[i + 1] <= target) i++;
            if (i < last && target - times[i] > times[i + 1] - target) i++;
            const hx = x(i), hy = y(values[i]);
            ctx.strokeStyle = CHART_COLORS.crosshair;
            ctx.lineWidth = 1;
            ctx.setLineDash([3, 4]);
            ctx.beginPath();
            ctx.moveTo(Math.round(hx) + 0.5, f.y0);
            ctx.lineTo(Math.round(hx) + 0.5, f.y1);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(hx, hy, 4, 0, Math.PI * 2);
            ctx.fill();
            const change = values[i] / values[first] - 1;
            const when = new Date(times[i]).toISOString();
            const label = spanDays <= 45 ? `${when.slice(0, 10)} ${when.slice(11, 16)} UTC` : when.slice(0, 10);
            this.tip.innerHTML = `<div class="tip-day">${label}</div><b>${money(values[i])}</b>
                <em class="${tone(change)}">${pct(change)} in this range</em>`;
            this.tip.classList.add("show");
            const left = hx + 14 + this.tip.offsetWidth > w ? hx - 14 - this.tip.offsetWidth : hx + 14;
            this.tip.style.transform = `translate(${left}px, ${Math.max(0, Math.min(h - this.tip.offsetHeight, hy - 30))}px)`;
        } else {
            this.tip.classList.remove("show");
        }
    }
}

// Donut of the current allocation (positions by absolute weight, cash included) with the coin logos on the ring.
// rows: [{ symbol, weight, side: "long" | "short" | "cash" }]
function donutSVG(rows, size = 190) {
    const r = size / 2, ring = 30, mid = r - ring / 2;
    const total = rows.reduce((a, row) => a + row.weight, 0) || 1;
    let angle = -Math.PI / 2;
    const parts = [];
    const logos = [];
    const point = (a, radius) => [r + radius * Math.cos(a), r + radius * Math.sin(a)];
    for (const row of rows) {
        const share = row.weight / total;
        if (share <= 0) continue;
        const a0 = angle, a1 = angle + share * Math.PI * 2;
        angle = a1;
        const color = COINS[row.symbol]?.color ?? "#8f97ff";
        const title = `${row.symbol} · ${row.side === "cash" ? "cash" : row.side} ${(row.weight * 100).toFixed(1)}%`;
        if (share > 0.9999) {
            parts.push(`<circle cx="${r}" cy="${r}" r="${mid}" fill="none" stroke="${color}" stroke-width="${ring}"><title>${title}</title></circle>`);
        } else {
            const gap = Math.min(0.025, (a1 - a0) / 4);
            const [x0, y0] = point(a0 + gap, mid), [x1, y1] = point(a1 - gap, mid);
            const large = a1 - a0 - 2 * gap > Math.PI ? 1 : 0;
            parts.push(`<path d="M ${x0} ${y0} A ${mid} ${mid} 0 ${large} 1 ${x1} ${y1}" fill="none" stroke="${color}"
                stroke-width="${ring}"${row.side === "short" ? ' stroke-dasharray="5 3"' : ""}><title>${title}</title></path>`);
        }
        if (share >= 0.07) {
            const [lx, ly] = point((a0 + a1) / 2, mid);
            logos.push(`<circle cx="${lx}" cy="${ly}" r="13" fill="var(--surface)"/>
                <image href="${coinLogo(row.symbol)}" x="${lx - 11}" y="${ly - 11}" width="22" height="22"/>`);
        }
    }
    return `<svg viewBox="0 0 ${size} ${size}" width="${size}" height="${size}" class="donut-svg">
        <circle cx="${r}" cy="${r}" r="${mid}" fill="none" stroke="var(--surface-3)" stroke-width="${ring}"/>
        ${parts.join("")}${logos.join("")}</svg>`;
}
