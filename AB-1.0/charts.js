"use strict";

// Interactive equity curve (log or linear, with comparison strategy and benchmark) and drawdown chart
// on one canvas, sharing the time axis. The periods are shaded.
// Scroll: zoom time · drag: pan · drag price axis: scale · drag time axis: zoom · double-click: reset

const CHART_LAYOUT = { left: 8, right: 82, top: 30, bottom: 26, gap: 22, equityShare: 0.68 };
const MIN_VISIBLE_DAYS = 30;   // smallest zoom (daily bars)

// Colors and fonts come from the CSS variables in style.css (--chart-*), see loadChartTheme()
const SEGMENT_COLORS = {};
const SEGMENT_TEXT = {};
const CHART_COLORS = {};
let CHART_FONT = "sans-serif";
let CHART_MONO = "monospace";

// "#rrggbb" -> "r, g, b" (for gradients with their own alpha)
function rgbTriplet(hex) {
    const n = parseInt(hex.replace("#", ""), 16);
    return `${n >> 16}, ${(n >> 8) & 255}, ${n & 255}`;
}

function loadChartTheme() {
    const css = getComputedStyle(document.documentElement);
    const v = (name) => css.getPropertyValue(name).trim();
    Object.assign(SEGMENT_COLORS, { in_sample: v("--chart-seg-in"), out_of_sample: v("--chart-seg-out"), forward: v("--chart-seg-fwd") });
    Object.assign(SEGMENT_TEXT, { in_sample: v("--chart-seg-in-text"), out_of_sample: v("--chart-seg-out-text"), forward: v("--chart-seg-fwd-text") });
    Object.assign(CHART_COLORS, {
        strategy: v("--chart-strategy"), strategyFill: rgbTriplet(v("--chart-strategy")), areaAlpha: Number(v("--chart-area-alpha")),
        compare: v("--chart-compare"), compareDot: v("--chart-compare"),
        benchmark: v("--chart-benchmark"), benchmarkDot: v("--chart-benchmark"),
        drawdown: v("--chart-drawdown"), drawdownFill: rgbTriplet(v("--chart-drawdown")), drawdownAlpha: Number(v("--chart-dd-alpha")),
        grid: v("--chart-grid"), axis: v("--chart-axis"), divider: v("--chart-divider"), crosshair: v("--chart-crosshair"),
        tagText: v("--chart-tag-text"),
    });
    CHART_FONT = v("--font");
    CHART_MONO = v("--chart-mono") || v("--mono");
}

function money(value) {
    if (Math.abs(value) >= 1e6) return `$${(value / 1e6).toFixed(2)}M`;
    return `$${Math.round(value).toLocaleString("en-US")}`;
}

function niceTicks(min, max, count = 4) {
    const raw = (max - min) / count;
    const magnitude = 10 ** Math.floor(Math.log10(raw));
    const norm = raw / magnitude;
    const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * magnitude;
    const ticks = [];
    for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) ticks.push(v);
    return ticks;
}

// 1-2-5 steps for a log axis, falls back to linear ticks for narrow ranges
function logTicks(min, max) {
    if (max / min < 4) return niceTicks(min, max, 4);
    const ticks = [];
    for (let e = Math.floor(Math.log10(min)); e <= Math.ceil(Math.log10(max)); e++) {
        for (const m of [1, 2, 5]) {
            const v = m * 10 ** e;
            if (v >= min && v <= max) ticks.push(v);
        }
    }
    return ticks;
}

class EquityChart {
    constructor(canvas, tip) {
        this.canvas = canvas;
        this.ctx = canvas.getContext("2d");
        this.tip = tip;
        this.result = null;
        this.hoverIndex = null;
        this.reveal = 1;
        this.scale = "log";
        this.view = null;        // visible index range { start, end }
        this.yZoom = 1;          // manual stretch of the equity axis (1 = fit to the visible data)
        this.drag = null;
        loadChartTheme();

        canvas.addEventListener("mousemove", (event) => this.onMove(event));
        canvas.addEventListener("mousedown", (event) => this.onDown(event));
        window.addEventListener("mouseup", () => this.onUp());
        canvas.addEventListener("mouseleave", () => {
            if (this.drag) return;
            this.hoverIndex = null;
            this.tip.classList.remove("show");
            this.draw();
        });
        canvas.addEventListener("wheel", (event) => this.onWheel(event), { passive: false });
        canvas.addEventListener("dblclick", () => this.resetView());
        new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    }

    resize() {
        const rect = this.canvas.parentElement.getBoundingClientRect();
        this.dpr = Math.min(window.devicePixelRatio || 1, 2);
        this.width = rect.width;
        this.height = rect.height;
        this.canvas.width = Math.max(1, rect.width * this.dpr);
        this.canvas.height = Math.max(1, rect.height * this.dpr);
        this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
        this.draw();
    }

    setResult(result, animate = false) {
        const sameLength = this.result && this.result.days.length === result.days.length;
        this.result = result;
        if (!sameLength || !this.view) this.view = { start: 0, end: result.days.length - 1 };
        if (!animate) {
            this.draw();
            return;
        }
        // Draw the curves from left to right
        this.reveal = 0;
        const start = performance.now();
        const step = (now) => {
            const t = Math.min(1, (now - start) / 1800);
            this.reveal = 1 - (1 - t) ** 3;
            this.draw();
            if (t < 1) requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
    }

    // Draws the curves from left to right again (after the loading screen)
    replay() {
        if (this.result) this.setResult(this.result, true);
    }

    setScale(scale) {
        this.scale = scale;
        this.yZoom = 1;
        this.draw();
    }

    resetView() {
        if (!this.result) return;
        this.view = { start: 0, end: this.result.days.length - 1 };
        this.yZoom = 1;
        this.draw();
    }

    // --- geometry ---------------------------------------------------------------------------

    get frame() {
        const L = CHART_LAYOUT;
        const x0 = L.left, x1 = this.width - L.right;
        const usable = this.height - L.top - L.bottom - L.gap;
        const eqTop = L.top, eqBottom = L.top + usable * L.equityShare;
        const ddTop = eqBottom + L.gap, ddBottom = this.height - L.bottom;
        return { x0, x1, eqTop, eqBottom, ddTop, ddBottom };
    }

    xAt(i) {
        const f = this.frame;
        return f.x0 + ((i - this.view.start) / (this.view.end - this.view.start)) * (f.x1 - f.x0);
    }

    indexAt(x) {
        const f = this.frame;
        return this.view.start + ((x - f.x0) / (f.x1 - f.x0)) * (this.view.end - this.view.start);
    }

    setView(start, end) {
        const last = this.result.days.length - 1;
        let span = clamp(end - start, Math.min(MIN_VISIBLE_DAYS, last), last);
        start = clamp(start, 0, last - span);
        this.view = { start, end: start + span };
    }

    // Equity axis: fitted to the visible data, then stretched by the manual zoom
    equityAxis(first, last) {
        const r = this.result;
        let low = Infinity, high = -Infinity;
        for (const series of [r.equity, r.benchmark, r.compare]) {
            if (!series) continue;
            for (let i = first; i <= last; i++) {
                low = Math.min(low, series[i]);
                high = Math.max(high, series[i]);
            }
        }
        const f = this.frame;
        const log = this.scale === "log";
        const forward = log ? Math.log : (v) => v;
        const inverse = log ? Math.exp : (v) => v;
        let a = forward(Math.max(low, 1e-9)), b = forward(high);
        const pad = (b - a) * 0.08 || Math.abs(b) * 0.05 || 1;
        a -= pad;
        b += pad;
        const middle = (a + b) / 2, half = ((b - a) / 2) * this.yZoom;
        a = middle - half;
        b = middle + half;
        return {
            low: inverse(a), high: inverse(b),
            y: (v) => f.eqBottom - ((forward(Math.max(v, 1e-9)) - a) / (b - a)) * (f.eqBottom - f.eqTop),
        };
    }

    // --- drawing ----------------------------------------------------------------------------

    draw() {
        const ctx = this.ctx;
        if (!this.width || !this.result) return;
        ctx.clearRect(0, 0, this.width, this.height);
        const r = this.result;
        const f = this.frame;
        const n = r.days.length;
        const revealed = Math.max(1, Math.floor(this.reveal * (n - 1)));
        const first = Math.max(0, Math.floor(this.view.start));
        const last = Math.min(n - 1, Math.ceil(this.view.end), revealed);

        this.drawSegments();
        const axis = this.equityAxis(first, Math.max(first + 1, Math.min(n - 1, Math.ceil(this.view.end))));
        this.drawPaneLabel(`Equity · ${this.scale}`, f.eqTop);
        const ticks = this.scale === "log" ? logTicks(axis.low, axis.high) : niceTicks(axis.low, axis.high, 5);
        // Equity cannot be negative: no labels below $0 (the linear axis can reach below 0 when stretched)
        this.drawGrid(ticks.filter((v) => v > -1e-6).map((v) => Math.max(v, 0)), axis.y, f.eqTop, f.eqBottom, money);

        ctx.save();
        ctx.beginPath();
        ctx.rect(f.x0, f.eqTop, f.x1 - f.x0, f.eqBottom - f.eqTop);
        ctx.clip();

        ctx.setLineDash([4, 5]);
        ctx.strokeStyle = CHART_COLORS.benchmark;
        ctx.lineWidth = 1.1;
        this.path(r.benchmark, first, last, axis.y);
        ctx.stroke();
        if (r.compare) {
            ctx.setLineDash([1.5, 3]);
            ctx.strokeStyle = CHART_COLORS.compare;
            ctx.lineWidth = 1.4;
            this.path(r.compare, first, last, axis.y);
            ctx.stroke();
        }
        ctx.setLineDash([]);

        const area = ctx.createLinearGradient(0, f.eqTop, 0, f.eqBottom);
        area.addColorStop(0, `rgba(${CHART_COLORS.strategyFill}, ${CHART_COLORS.areaAlpha})`);
        area.addColorStop(1, `rgba(${CHART_COLORS.strategyFill}, 0)`);
        this.path(r.equity, first, last, axis.y);
        ctx.lineTo(this.xAt(last), f.eqBottom);
        ctx.lineTo(this.xAt(first), f.eqBottom);
        ctx.closePath();
        ctx.fillStyle = area;
        ctx.fill();
        ctx.strokeStyle = CHART_COLORS.strategy;
        ctx.lineWidth = 1.6;
        this.path(r.equity, first, last, axis.y);
        ctx.stroke();
        ctx.restore();

        const lastValue = r.equity[last];
        const lastY = axis.y(lastValue);
        if (lastY >= f.eqTop && lastY <= f.eqBottom) this.drawTag(lastY, money(lastValue), CHART_COLORS.strategy, CHART_COLORS.tagText);

        // --- drawdown pane (fitted to the visible range) -----------------------------------------
        let worst = 0;
        for (let i = first; i <= last; i++) worst = Math.min(worst, r.drawdown[i]);
        const ddLow = worst * 1.1 || -0.01;
        const yDd = (v) => f.ddTop + (v / ddLow) * (f.ddBottom - f.ddTop);

        this.drawPaneLabel("Drawdown", f.ddTop);
        this.drawGrid(niceTicks(ddLow, 0, 3), yDd, f.ddTop, f.ddBottom, (v) => `${(v * 100).toFixed(0)}%`);

        ctx.save();
        ctx.beginPath();
        ctx.rect(f.x0, f.ddTop, f.x1 - f.x0, f.ddBottom - f.ddTop);
        ctx.clip();
        const ddArea = ctx.createLinearGradient(0, f.ddTop, 0, f.ddBottom);
        ddArea.addColorStop(0, `rgba(${CHART_COLORS.drawdownFill}, 0.04)`);
        ddArea.addColorStop(1, `rgba(${CHART_COLORS.drawdownFill}, ${CHART_COLORS.drawdownAlpha})`);
        this.path(r.drawdown, first, last, yDd);
        ctx.lineTo(this.xAt(last), yDd(0));
        ctx.lineTo(this.xAt(first), yDd(0));
        ctx.closePath();
        ctx.fillStyle = ddArea;
        ctx.fill();
        ctx.strokeStyle = CHART_COLORS.drawdown;
        ctx.lineWidth = 1.2;
        this.path(r.drawdown, first, last, yDd);
        ctx.stroke();
        ctx.restore();

        if (this.reveal >= 1 && worst < 0) {
            const y = yDd(worst);
            ctx.setLineDash([3, 4]);
            ctx.strokeStyle = `rgba(${CHART_COLORS.drawdownFill}, 0.6)`;
            ctx.beginPath();
            ctx.moveTo(f.x0, y);
            ctx.lineTo(f.x1, y);
            ctx.stroke();
            ctx.setLineDash([]);
            this.drawTag(y, `${(worst * 100).toFixed(1)}%`, CHART_COLORS.drawdown, CHART_COLORS.tagText);
        }

        this.drawTimeAxis(first, last);
        if (this.hoverIndex !== null && this.reveal >= 1) this.drawHover(axis.y, yDd);
    }

    drawSegments() {
        const ctx = this.ctx;
        const f = this.frame;
        ctx.save();
        ctx.beginPath();
        ctx.rect(f.x0, f.eqTop - 18, f.x1 - f.x0, f.ddBottom - f.eqTop + 18);
        ctx.clip();
        ctx.font = `700 11px ${CHART_FONT}`;
        ctx.textBaseline = "top";
        ctx.textAlign = "center";
        for (const segment of this.result.segments) {
            const a = this.xAt(Math.max(segment.first, this.result.days[0]) - this.result.days[0]);
            const b = this.xAt(segment.last - this.result.days[0]);
            ctx.fillStyle = SEGMENT_COLORS[segment.key];
            ctx.fillRect(a, f.eqTop - 18, b - a, f.ddBottom - f.eqTop + 18);
            ctx.fillStyle = SEGMENT_TEXT[segment.key];
            ctx.fillText(segment.name, clamp((a + b) / 2, f.x0 + 40, f.x1 - 40), f.eqTop - 15);
            if (segment.first > this.result.days[0]) {
                ctx.strokeStyle = CHART_COLORS.divider;
                ctx.setLineDash([2, 4]);
                ctx.beginPath();
                ctx.moveTo(a, f.eqTop - 18);
                ctx.lineTo(a, f.ddBottom);
                ctx.stroke();
                ctx.setLineDash([]);
            }
        }
        ctx.restore();
    }

    // Years, or months when zoomed in far enough (at least ~70 px between labels)
    drawTimeAxis(first, last) {
        const ctx = this.ctx;
        const r = this.result;
        const f = this.frame;
        const pxPerDay = (f.x1 - f.x0) / (this.view.end - this.view.start);
        const monthly = pxPerDay * 30 > 70 ? 1 : pxPerDay * 91 > 70 ? 3 : pxPerDay * 182 > 70 ? 6 : 0;
        ctx.fillStyle = CHART_COLORS.axis;
        ctx.font = `10px ${CHART_MONO}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (let i = first; i <= Math.min(r.days.length - 1, Math.ceil(this.view.end)); i++) {
            // First day of a month
            const date = r.dates[r.days[i]];
            if (date.slice(8, 10) !== "01") continue;
            const month = Number(date.slice(5, 7));
            let label = null;
            if (month === 1) label = monthly ? date.slice(0, 7) : date.slice(0, 4);
            else if (monthly && (month - 1) % monthly === 0) label = date.slice(0, 7);
            if (label) ctx.fillText(label, this.xAt(i), f.ddBottom + 8);
        }
    }

    path(values, first, last, y) {
        const ctx = this.ctx;
        ctx.beginPath();
        // Thin out the points to roughly one per pixel
        const step = Math.max(1, Math.floor((last - first) / (this.frame.x1 - this.frame.x0)));
        for (let i = first; i <= last; i += step) {
            if (i === first) ctx.moveTo(this.xAt(i), y(values[i]));
            else ctx.lineTo(this.xAt(i), y(values[i]));
        }
        ctx.lineTo(this.xAt(last), y(values[last]));
    }

    drawGrid(ticks, y, top, bottom, format) {
        const ctx = this.ctx;
        const f = this.frame;
        ctx.font = `10px ${CHART_MONO}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        for (const tick of ticks) {
            const ty = y(tick);
            if (ty < top - 1 || ty > bottom + 1) continue;
            ctx.strokeStyle = CHART_COLORS.grid;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(f.x0, ty);
            ctx.lineTo(f.x1, ty);
            ctx.stroke();
            ctx.fillStyle = CHART_COLORS.axis;
            ctx.fillText(format(tick), f.x1 + 8, ty);
        }
    }

    drawPaneLabel(text, top) {
        const ctx = this.ctx;
        ctx.fillStyle = CHART_COLORS.axis;
        ctx.font = `600 11px ${CHART_FONT}`;
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText(text, this.frame.x0 + 4, top + 2);
    }

    drawTag(y, text, background, color) {
        const ctx = this.ctx;
        const x = this.frame.x1 + 4;
        ctx.font = `600 10px ${CHART_MONO}`;
        const width = ctx.measureText(text).width + 10;
        ctx.fillStyle = background;
        ctx.beginPath();
        ctx.roundRect(x, y - 8, width, 16, 2);
        ctx.fill();
        ctx.fillStyle = color;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(text, x + 5, y + 0.5);
    }

    drawDot(x, y, color) {
        const ctx = this.ctx;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, 3, 0, Math.PI * 2);
        ctx.fill();
    }

    drawHover(yEq, yDd) {
        const ctx = this.ctx;
        const r = this.result;
        const f = this.frame;
        const i = this.hoverIndex;
        const x = this.xAt(i);
        ctx.strokeStyle = CHART_COLORS.crosshair;
        ctx.setLineDash([3, 4]);
        ctx.beginPath();
        ctx.moveTo(x, f.eqTop);
        ctx.lineTo(x, f.ddBottom);
        ctx.stroke();
        ctx.setLineDash([]);
        this.drawDot(x, yEq(r.benchmark[i]), CHART_COLORS.benchmarkDot);
        if (r.compare) this.drawDot(x, yEq(r.compare[i]), CHART_COLORS.compareDot);
        this.drawDot(x, yEq(r.equity[i]), CHART_COLORS.strategy);
        this.drawDot(x, yDd(r.drawdown[i]), CHART_COLORS.drawdown);
    }

    // --- interaction ------------------------------------------------------------------------

    zone(mx, my) {
        const f = this.frame;
        if (mx > f.x1 && my >= f.eqTop && my <= f.eqBottom) return "price";
        if (my > f.ddBottom && mx >= f.x0 && mx <= f.x1) return "time";
        if (mx >= f.x0 && mx <= f.x1 && my >= f.eqTop - 18 && my <= f.ddBottom) return "plot";
        return null;
    }

    position(event) {
        const rect = this.canvas.getBoundingClientRect();
        return { mx: event.clientX - rect.left, my: event.clientY - rect.top };
    }

    onDown(event) {
        if (!this.result || this.reveal < 1) return;
        const { mx, my } = this.position(event);
        const zone = this.zone(mx, my);
        if (!zone) return;
        event.preventDefault();
        this.drag = { zone, mx, my, view: { ...this.view }, yZoom: this.yZoom };
        this.hoverIndex = null;
        this.tip.classList.remove("show");
    }

    onUp() {
        this.drag = null;
    }

    onMove(event) {
        if (!this.result || this.reveal < 1) return;
        const { mx, my } = this.position(event);
        const f = this.frame;

        if (this.drag) {
            const d = this.drag;
            const span = d.view.end - d.view.start;
            if (d.zone === "plot") {
                const shift = ((mx - d.mx) / (f.x1 - f.x0)) * span;
                this.setView(d.view.start - shift, d.view.end - shift);
            } else if (d.zone === "time") {
                // drag right = zoom in, drag left = zoom out (anchored at the right edge like TradingView)
                const factor = Math.exp(-(mx - d.mx) * 0.005);
                this.setView(d.view.end - span * factor, d.view.end);
            } else if (d.zone === "price") {
                // drag down = compress, drag up = stretch
                this.yZoom = clamp(d.yZoom * Math.exp((my - d.my) * 0.006), 0.1, 20);
            }
            this.draw();
            return;
        }

        const zone = this.zone(mx, my);
        this.canvas.style.cursor = zone === "price" ? "ns-resize" : zone === "time" ? "ew-resize" : zone === "plot" ? "crosshair" : "default";
        if (zone !== "plot" || my < f.eqTop) {
            this.hoverIndex = null;
            this.tip.classList.remove("show");
            this.draw();
            return;
        }
        this.hoverIndex = clamp(Math.round(this.indexAt(mx)), 0, this.result.days.length - 1);
        this.draw();
        this.updateTip(mx, my);
    }

    onWheel(event) {
        if (!this.result || this.reveal < 1) return;
        const { mx, my } = this.position(event);
        if (this.zone(mx, my) === null) return;
        event.preventDefault();
        const anchor = clamp(this.indexAt(mx), this.view.start, this.view.end);
        const factor = Math.exp(event.deltaY * 0.0015);
        this.setView(anchor - (anchor - this.view.start) * factor, anchor + (this.view.end - anchor) * factor);
        this.draw();
        if (this.hoverIndex !== null) this.updateTip(mx, my);
    }

    updateTip(mx, my) {
        const r = this.result;
        const i = this.hoverIndex;
        const day = r.days[i];
        const allocation = allocationAt(r, day);
        const chips = Object.entries(allocation.weights)
            .filter(([, w]) => Math.abs(w) > 0.005)
            .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
            .map(([symbol, w]) => {
                const kind = symbol === r.cash ? "cash" : w < 0 ? "short" : "long";
                const arrow = kind === "cash" ? "" : w < 0 ? " ▼" : " ▲";
                return `<span class="mini-chip ${kind}">${symbol}${arrow} ${(Math.abs(w) * 100).toFixed(0)}%</span>`;
            })
            .join("");
        const profit = r.equity[i] / r.stats.startCapital - 1;
        const segment = segmentOf(r, day);

        this.tip.innerHTML = `
            <div class="tip-day">${r.dates[day]}<span style="color:${SEGMENT_TEXT[segment.key]}">${segment.name}</span></div>
            <div class="grid">
                <span>Equity</span><b>${money(r.equity[i])} <em class="${tone(profit)}">${pct(profit)}</em></b>
                ${r.compare ? `<span>${r.compareLabel}</span><b>${money(r.compare[i])}</b>` : ""}
                <span>${r.benchmarkLabel}</span><b>${money(r.benchmark[i])}</b>
                <span>Drawdown</span><b class="neg">${(r.drawdown[i] * 100).toFixed(1)}%</b>
            </div>
            <div class="chips">${chips}</div>`;

        const width = this.tip.offsetWidth;
        const left = mx + 16 + width > this.width ? mx - width - 16 : mx + 16;
        this.tip.style.left = `${left}px`;
        this.tip.style.top = `${clamp(my - 40, 0, this.height - this.tip.offsetHeight)}px`;
        this.tip.classList.add("show");
    }
}
