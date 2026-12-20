"use strict";

// Wires everything together: UI controls, mouse/keyboard interaction and the animation loop.

// main.py injects window.NETWORK_CONFIG with the trained models and the analysis data
const config = window.NETWORK_CONFIG || null;

if (!config || !config.data) {
    window.loading?.fail("No data. Start AlethraBrain with: python AB-1.0/main.py");
    document.body.insertAdjacentHTML("beforeend",
        `<div class="nodata">No data. Start AlethraBrain with: python AB-1.0/main.py</div>`);
    throw new Error("NETWORK_CONFIG.data missing");
}

const canvas = document.getElementById("scene");
const renderer = new Renderer(canvas);
const network = new Network(config);
const brain = new Brain(config.data);
const model = config.data.model;    // validated models from Python (daily bars)

const state = {
    speed: 0.7,              // signal animation speed (fixed); the animation itself is Auto-flow on / off
    mono: false,             // black-and-white network
    layout3D: true,
    mix: 1,
    autoFlow: true,
    backtestShown: false,
    hovered: null,
    mouse: null,
    drag: null,
    flowTimer: null,
    toastTimer: null,
    tooltipKey: null,
    tooltipPosition: "",
    dirty: true,             // something changed -> redraw the network in the next frame
    mode: "long_short",
    params: null,            // parameters shown in the sliders
    lookback: null,
    settings: {},            // per mode: { params, lookback, name } (manual) or null (validated model)
    customPending: false,
    pairs: true,             // show every ratio pair as its own node (fixed)
    excluded: new Set(),     // switched-off assets (symbols)
    costs: { fee: config.data.model.fee, funding: true, delay: 0 },   // trading costs for every backtest
    metricsRange: "overall",  // period of the Strategy Metrics
};

function invalidate() {
    state.dirty = true;
}

const ui = {
    shorting: document.getElementById("shorting"),
    modeLabel: document.getElementById("mode-label"),
    trained: document.getElementById("trained"),
    inputsWindow: document.getElementById("inputs-window"),
    inputsSub: document.getElementById("inputs-sub"),
    openInputs: document.getElementById("open-inputs"),
    params: document.getElementById("params"),
    standardParams: document.getElementById("standard-params"),
    saveParams: document.getElementById("save-params"),
    factoryParams: document.getElementById("factory-params"),
    fee: document.getElementById("fee"),
    feeValue: document.getElementById("fee-value"),
    funding: document.getElementById("funding"),
    delay: document.getElementById("delay"),
    delayValue: document.getElementById("delay-value"),
    modelParams: document.getElementById("model-params"),
    allocation: document.getElementById("allocation"),
    softmax: document.getElementById("softmax"),
    stage: document.getElementById("stage"),
    dockInfo: document.getElementById("dock-info"),
    legendCompare: document.getElementById("legend-compare"),
    summary: document.getElementById("summary"),
    fire: document.getElementById("fire"),
    reset: document.getElementById("reset"),
    toggles: document.querySelectorAll("[data-toggle]"),
    status: document.querySelector(".status"),
    statusText: document.getElementById("status"),
    tooltip: document.getElementById("tooltip"),
    toast: document.getElementById("toast"),
};

const chart = new EquityChart(document.getElementById("equity-chart"), document.getElementById("chart-tip"));

const scaleButtons = document.getElementById("scale-buttons");
scaleButtons.addEventListener("click", (event) => {
    const button = event.target.closest("[data-scale]");
    if (!button) return;
    chart.setScale(button.dataset.scale);
    for (const b of scaleButtons.querySelectorAll("[data-scale]")) b.classList.toggle("active", b === button);
});
document.getElementById("chart-reset").addEventListener("click", () => chart.resetView());

// --- variant selection (shorting on/off) ----------------------------------------------------------

// Shows the selected model of a mode, or the live variant of the manual parameters
function selectVariant(mode) {
    state.mode = mode;
    const other = mode === "long_short" ? "long_only" : "long_short";
    // Each mode shows its own settings; the comparison line uses the other mode's settings
    const excluded = new Set([...state.excluded].map((symbol) => model.symbols.indexOf(symbol)));
    const variantFor = (m) => {
        const own = state.settings[m];
        const selected = model.variants[model.best[m]];
        // The trained history ends where the training ended: after it, the model trades its last parameters
        if (!own && !excluded.size && !extended) return defaultCosts() ? selected : cachedRebacktest(selected);
        const without = excluded.size ? ` · without ${[...state.excluded].join(", ")}` : "";
        return own
            ? cachedVariant(own.params, own.lookback, m === "long_short", own.name + without, excluded)
            : cachedVariant(selected.params, selected.lookback, m === "long_short", selected.model + without, excluded);
    };
    brain.useVariant(variantFor(mode), variantFor(other));
    const own = state.settings[mode];
    state.params = completeParams(own ? own.params : structuredClone(brain.variant.params));
    state.lookback = own ? own.lookback : brain.variant.lookback;
    brain.evaluate(network);
    state.tooltipKey = null;
    invalidate();

    const variant = brain.variant;
    ui.shorting.classList.toggle("on", variant.allowShort);
    ui.modeLabel.textContent = variant.allowShort ? "Long / Short" : "Long only";
    ui.legendCompare.textContent = brain.compare.allowShort ? "Long / Short" : "Long only";

    renderModel();
    renderSoftmax();
    updateParamControls();
    const result = backtestResult(model, variant, brain.compare);
    chart.setResult(result, !state.backtestShown);
    state.backtestShown = true;
    renderSummary(result);
    renderMetrics();
}

// Market data newer than the trained models (main.py extends the dates to the latest daily candle)
const extended = model.trainedEnd !== undefined && model.trainedEnd < model.end;

// Parameter sets from older files may miss newer keys (e.g. the RSI layer): fill them in place, never NaN
const RSI_DEFAULTS = { rsiLength: 14, rsiSignal: 10, rsiSteepness: 4, rsiNeutral: 0.1, rsiNeutralLong: 0 };
const PARAM_DEFAULTS = { ...RSI_DEFAULTS, ...config.data.simulator.riskDefaults };

// The Python models were backtested with the default costs (fee of the model, funding, no delay)
function defaultCosts() {
    return state.costs.fee === model.fee && state.costs.funding && state.costs.delay === 0;
}

function cachedRebacktest(variant) {
    const key = JSON.stringify(["rebacktest", variant.key, variant.model, state.costs]);
    let result = variantCache.get(key);
    if (!result) {
        result = simulator.rebacktest(variant, state.costs);
        variantCache.set(key, result);
    }
    return result;
}

function completeParams(params) {
    for (const [key, value] of Object.entries(PARAM_DEFAULTS)) {
        if (!Number.isFinite(params[key])) params[key] = value;
    }
    if (params.direction.rsi === undefined) params.direction.rsi = params.direction.rel_strength ?? 0;
    for (const name of model.directionFeatures) {
        if (!Number.isFinite(params.direction[name])) params.direction[name] = 0;
    }
    return params;
}

// While a slider moves only one mode changes: the other one (comparison line) comes from this small cache
const variantCache = new Map();

function cachedVariant(params, lookback, allowShort, name, excluded) {
    completeParams(params);
    const key = JSON.stringify([params, lookback, allowShort, name, [...excluded].sort(), state.costs]);
    let variant = variantCache.get(key);
    if (!variant) {
        variant = simulator.variant(params, lookback, allowShort, name, excluded, state.costs);
        variantCache.set(key, variant);
        if (variantCache.size > 8) variantCache.delete(variantCache.keys().next().value);
    }
    return variant;
}

ui.shorting.addEventListener("click", () => selectVariant(state.mode === "long_short" ? "long_only" : "long_short"));

// --- manual parameters ------------------------------------------------------------------------

const simulator = new Simulator(model, config.data.simulator);
brain.simulator = simulator;          // the RSI hover panels compute their values with it

const FEATURE_LABELS = {
    rsi: "RSI layer", abs_sharpe: "Absolute strength", trend: "Trend", momentum: "Momentum",
    efficiency: "Trend efficiency", drawdown: "Drawdown", state: "Regime state",
};

const accessor = (key) => ({ get: (p) => p[key], set: (p, v) => { p[key] = v; } });
const nested = (group, key) => ({ get: (p) => p[group][key], set: (p, v) => { p[group][key] = v; } });

const PARAM_GROUPS = [
    {
        title: "Budget & signal",
        params: [
            { id: "temperature", label: "Temperature", min: 0.1, max: 50, log: true, digits: 2, ...accessor("temperature"),
              hint: "low = concentrated, high = equal weight" },
            { id: "halflife", label: "Signal half-life", min: 1, max: 30, step: 0.5, digits: 1, unit: " d", ...accessor("halflife") },
            { id: "scale", label: "Direction scale", min: 0.2, max: 6, step: 0.1, digits: 1, ...accessor("scale") },
        ],
    },
    {
        title: "Trend gate",
        params: [
            { id: "threshold", label: "Threshold long", min: -1, max: 4, step: 0.05, digits: 2, ...accessor("threshold") },
            { id: "thresholdShort", label: "Threshold short", min: -1, max: 4, step: 0.05, digits: 2, shortOnly: true, ...accessor("thresholdShort") },
            { id: "sharpness", label: "Sharpness", min: 0.5, max: 20, log: true, digits: 1, ...accessor("sharpness") },
            { id: "g_efficiency", label: "Weight trend efficiency", min: 0, max: 3, step: 0.05, digits: 2, ...nested("gate", "efficiency") },
            { id: "g_trend", label: "Weight trend", min: 0, max: 3, step: 0.05, digits: 2, ...nested("gate", "trend") },
            { id: "g_abs_sharpe", label: "Weight absolute strength", min: 0, max: 3, step: 0.05, digits: 2, ...nested("gate", "abs_sharpe") },
            { id: "g_vol", label: "Weight volatility (long)", min: -3, max: 3, step: 0.05, digits: 2, ...nested("gate", "vol_regime") },
            { id: "g_vol_short", label: "Weight volatility (short)", min: -3, max: 3, step: 0.05, digits: 2, shortOnly: true, ...accessor("volatilityShort") },
        ],
    },
    {
        // RSI layer: lengths in bars; long/short uses the sigmoid + neutral zone, long only the ReLU + its zone
        title: "RSI layer",
        params: [
            { id: "rsiLength", label: "RSI length", min: 2, max: 50, step: 1, digits: 0, ...accessor("rsiLength") },
            { id: "rsiSignal", label: "Signal EMA length", min: 1, max: 50, step: 1, digits: 0, ...accessor("rsiSignal") },
            { id: "rsiSteepness", label: "Sigmoid steepness", min: 0.5, max: 20, log: true, digits: 1, shortOnly: true,
              ...accessor("rsiSteepness"), hint: "p = sigmoid(k · x), x = (signal − 50) / 50" },
            { id: "rsiNeutral", label: "Neutral zone", min: 0, max: 0.45, step: 0.01, digits: 2, shortOnly: true,
              ...accessor("rsiNeutral"), hint: "p inside 0.5 ± zone: no clear trend, output 0" },
            { id: "rsiNeutralLong", label: "Neutral zone", min: 0, max: 0.9, step: 0.01, digits: 2, longOnly: true,
              ...accessor("rsiNeutralLong"), hint: "f = max(0, x − zone) / (1 − zone): signals up to 50 + 50 · zone give 0" },
        ],
    },
    {
        // Risk controls on top of the network's positions (all off by default)
        title: "Risk controls",
        params: [
            { id: "minPosition", label: "Min. position", min: 0, max: 0.05, step: 0.005, digits: 3, ...accessor("minPosition"),
              hint: "Positions below this share of the capital go to cash (not worth a trade); 0 = off" },
            { id: "maxWeight", label: "Max. weight per asset", min: 0.1, max: 1, step: 0.05, digits: 2, ...accessor("maxWeight"),
              hint: "Cap per coin (fraction of the equity); 100 % = off" },
            { id: "volTarget", label: "Volatility target (annual)", min: 0, max: 3, step: 0.05, digits: 2, ...accessor("volTarget"),
              hint: "Scales the exposure down when the portfolio volatility is above the target; 0 = off" },
            { id: "volWindow", label: "Volatility window", min: 5, max: 120, step: 1, digits: 0, ...accessor("volWindow"),
              hint: "Bars used to estimate the volatility" },
            { id: "btcFilter", label: "BTC filter", min: 0, max: 1, step: 0.05, digits: 2, ...accessor("btcFilter"),
              hint: "Cuts altcoin longs by this share while BTC is below its EMA; 0 = off" },
            { id: "btcLength", label: "BTC filter EMA length", min: 10, max: 300, step: 5, digits: 0, ...accessor("btcLength") },
            { id: "ddBrake", label: "Drawdown brake", min: 0, max: 0.8, step: 0.01, digits: 2, ...accessor("ddBrake"),
              hint: "From this drawdown of the strategy the exposure is cut until it recovers; 0 = off" },
            { id: "ddExposure", label: "Exposure while braking", min: 0, max: 1, step: 0.05, digits: 2, ...accessor("ddExposure") },
        ],
    },
    {
        title: "Direction weights",
        params: model.directionFeatures.map((name) => ({
            id: `d_${name}`, label: FEATURE_LABELS[name], min: 0, max: 1, step: 0.01, share: true, ...nested("direction", name),
        })),
    },
];
const PARAM_SPECS = PARAM_GROUPS.flatMap((group) => group.params);

function sliderPosition(spec, value) {
    return spec.log ? (1000 * Math.log(value / spec.min)) / Math.log(spec.max / spec.min) : value;
}

function sliderValue(spec, position) {
    return spec.log ? spec.min * (spec.max / spec.min) ** (position / 1000) : position;
}

function formatParam(spec, value) {
    if (spec.id === "maxWeight") return value >= 0.999 ? "off" : `${(value * 100).toFixed(0)}%`;
    if (spec.id === "minPosition") return value > 0 ? `${(value * 100).toFixed(1)}%` : "off";
    if (spec.id === "volTarget") return value > 0 ? `${(value * 100).toFixed(0)}%` : "off";
    if (spec.id === "btcFilter") return value > 0 ? `−${(value * 100).toFixed(0)}%` : "off";
    if (spec.id === "ddBrake") return value > 0 ? `at −${(value * 100).toFixed(0)}%` : "off";
    if (spec.id === "ddExposure") return `${(value * 100).toFixed(0)}%`;
    if (spec.id === "rsiNeutral") return `${(0.5 - value).toFixed(2)}–${(0.5 + value).toFixed(2)}`;
    if (spec.id === "rsiNeutralLong") return value > 0 ? `signal > ${(50 + 50 * value).toFixed(1)}` : "off";
    if (spec.id === "halflife") return `${value.toFixed(1)} d`;
    if (spec.share) {
        const total = Object.values(state.params.direction).reduce((a, b) => a + b, 0) || 1;
        return `${((value / total) * 100).toFixed(0)}%`;
    }
    return `${value.toFixed(spec.digits)}${spec.unit ?? ""}`;
}

function buildParamControls() {
    let html = `<div class="block">
        <div class="block-title">Lookback</div>
        <div class="lookbacks">${model.lookbacks.map((lb) => `<button data-lookback="${lb}">${lb}d</button>`).join("")}</div>
        <div class="hint-small">Feature lookback</div>
    </div>`;
    for (const group of PARAM_GROUPS) {
        html += `<div class="block"><div class="block-title">${group.title}</div>`;
        for (const spec of group.params) {
            html += `<div class="param" data-id="${spec.id}" title="${spec.hint ?? ""}">
                <label>${spec.label}<output></output></label>
                <input type="range" min="${spec.log ? 0 : spec.min}" max="${spec.log ? 1000 : spec.max}" step="${spec.log ? 1 : spec.step}">
            </div>`;
        }
        html += `</div>`;
    }
    ui.params.innerHTML = html;
}

function updateParamLabels() {
    for (const spec of PARAM_SPECS) {
        ui.params.querySelector(`[data-id="${spec.id}"] output`).textContent = formatParam(spec, spec.get(state.params));
    }
    fillRanges();
}

// Sliders show the filled part of their track (CSS variable --fill)
function fillRanges() {
    for (const input of document.querySelectorAll('input[type="range"]')) {
        const min = Number(input.min), max = Number(input.max);
        input.style.setProperty("--fill", `${(((Number(input.value) - min) / (max - min)) * 100).toFixed(1)}%`);
    }
}

function updateParamControls() {
    const allowShort = state.mode === "long_short";
    for (const spec of PARAM_SPECS) {
        const row = ui.params.querySelector(`[data-id="${spec.id}"]`);
        row.querySelector("input").value = sliderPosition(spec, spec.get(state.params));
        row.hidden = (spec.shortOnly && !allowShort) || (spec.longOnly && allowShort);
    }
    for (const button of ui.params.querySelectorAll("[data-lookback]")) {
        const lookback = Number(button.dataset.lookback);
        button.classList.toggle("active", lookback === state.lookback);
    }
    updateParamLabels();
}

// Standard inputs per mode: the factory inputs of settings.py, or the ones saved with "Save" (user_settings.json)
const savedModes = new Set(config.saved || []);

function standardName(mode) {
    return savedModes.has(mode) ? "Saved inputs" : "Standard inputs";
}

function useStandard(mode) {
    const { lookback, ...params } = structuredClone(config.standard[mode]);
    state.settings[mode] = { params, lookback, name: standardName(mode) };
}

function applyCustom() {
    state.settings[state.mode] = { params: state.params, lookback: state.lookback, name: "Custom parameters" };
    state.customPending = true;   // recomputed once in the next frame, even while dragging
}

ui.params.addEventListener("input", (event) => {
    const row = event.target.closest("[data-id]");
    if (!row) return;
    const spec = PARAM_SPECS.find((s) => s.id === row.dataset.id);
    spec.set(state.params, sliderValue(spec, Number(event.target.value)));
    updateParamLabels();
    applyCustom();
});

ui.params.addEventListener("click", (event) => {
    const button = event.target.closest("[data-lookback]");
    if (!button) return;
    state.lookback = Number(button.dataset.lookback);
    applyCustom();
});

ui.standardParams.addEventListener("click", () => {
    useStandard(state.mode);
    selectVariant(state.mode);
});

// --- costs ----------------------------------------------------------------------------------------

function updateCostControls() {
    ui.fee.value = state.costs.fee * 100;
    ui.feeValue.textContent = `${+(state.costs.fee * 100).toFixed(3)}%`;
    ui.funding.classList.toggle("on", state.costs.funding);
    ui.delay.value = state.costs.delay;
    ui.delayValue.textContent = state.costs.delay === 0 ? "none (at the close)"
        : `${state.costs.delay} day${state.costs.delay > 1 ? "s" : ""}`;
    fillRanges();
}

ui.fee.addEventListener("input", () => {
    state.costs = { ...state.costs, fee: Number(ui.fee.value) / 100 };
    updateCostControls();
    state.customPending = true;
});

ui.funding.addEventListener("click", () => {
    state.costs = { ...state.costs, funding: !state.costs.funding };
    updateCostControls();
    selectVariant(state.mode);
});

ui.delay.addEventListener("input", () => {
    state.costs = { ...state.costs, delay: Number(ui.delay.value) };
    updateCostControls();
    state.customPending = true;
});

// --- save the current inputs as the standard of the strategy (no code changes needed) -------------------
// The window (main.py) writes them to user_settings.json; the dashboard and trade.py use them from then on.

function currentInputs() {
    const round = (value) => (typeof value === "number" ? +value.toFixed(4) : value);
    const p = state.params;
    return {
        lookback: state.lookback,
        temperature: round(p.temperature), halflife: round(p.halflife), scale: round(p.scale),
        threshold: round(p.threshold), thresholdShort: round(p.thresholdShort), sharpness: round(p.sharpness),
        gate: Object.fromEntries(Object.entries(p.gate).map(([k, v]) => [k, round(v)])),
        volatilityShort: round(p.volatilityShort),
        direction: Object.fromEntries(Object.entries(p.direction).filter(([k]) => model.directionFeatures.includes(k)).map(([k, v]) => [k, round(v)])),
        ...Object.fromEntries(Object.keys(PARAM_DEFAULTS).map((k) => [k, round(p[k])])),
    };
}

const modeName = (mode) => (mode === "long_short" ? "Long / Short" : "Long only");

async function bridgeCall(method, ...args) {
    const bridge = await window.settingsBridge;
    if (!bridge) throw new Error("Saving only works in the AlethraBrain app (python AB-1.0/main.py)");
    const answer = JSON.parse(await bridge[method](...args));
    if (!answer.ok) throw new Error(answer.error);
    return answer;
}

ui.saveParams.addEventListener("click", async () => {
    const mode = state.mode;
    const inputs = currentInputs();
    try {
        await bridgeCall("save", mode, JSON.stringify(inputs));
        config.standard[mode] = inputs;
        savedModes.add(mode);
        useStandard(mode);
        selectVariant(mode);
        ui.saveParams.classList.add("saved");
        ui.saveParams.textContent = "Saved ✓";
        setTimeout(() => { ui.saveParams.classList.remove("saved"); ui.saveParams.textContent = "Save"; }, 2200);
        setStatus(`${modeName(mode)} inputs saved as standard`, "done");
        showToast(`<span>Saved</span>${modeName(mode)}: these inputs are the new standard (dashboard and trade.py)`);
    } catch (error) {
        setStatus(error.message);
        showToast(`<span>Not saved</span>${error.message}`);
    }
});

ui.factoryParams.addEventListener("click", async () => {
    const mode = state.mode;
    if (savedModes.has(mode) && !window.confirm(`Delete your saved ${modeName(mode)} inputs and go back to the factory inputs?`)) return;
    try {
        const answer = await bridgeCall("reset", mode);
        config.standard[mode] = answer.params;
        savedModes.delete(mode);
    } catch (error) {
        // Outside the app: only show the factory inputs, nothing is saved
        config.standard[mode] = structuredClone(config.factory[mode]);
        setStatus(error.message);
    }
    useStandard(mode);
    selectVariant(mode);
    setStatus(`${modeName(mode)}: factory inputs`, "done");
});

ui.modelParams.addEventListener("click", () => {
    state.settings[state.mode] = null;
    selectVariant(state.mode);
});

// --- inputs panel (docked on the right; the dashboard shrinks next to it, nothing is covered) ---------

const INPUTS_WIDTH = { min: 340, max: 1100 };

function setInputsOpen(open) {
    ui.inputsWindow.hidden = !open;
    ui.openInputs.classList.toggle("on", open);
}

ui.openInputs.addEventListener("click", () => setInputsOpen(ui.inputsWindow.hidden));
document.getElementById("close-inputs").addEventListener("click", () => setInputsOpen(false));

// Dragging the left edge sets the width of the panel (the dashboard keeps at least 420 px)
const inputsResizer = document.getElementById("inputs-resizer");
inputsResizer.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    inputsResizer.setPointerCapture(event.pointerId);
    inputsResizer.classList.add("active");
    const move = (e) => {
        const width = clamp(window.innerWidth - e.clientX, INPUTS_WIDTH.min, Math.min(INPUTS_WIDTH.max, window.innerWidth - 420));
        document.body.style.setProperty("--inputs-width", `${Math.round(width)}px`);
    };
    const up = () => {
        inputsResizer.classList.remove("active");
        inputsResizer.removeEventListener("pointermove", move);
        inputsResizer.removeEventListener("pointerup", up);
    };
    inputsResizer.addEventListener("pointermove", move);
    inputsResizer.addEventListener("pointerup", up);
});

// The network area changes size with the window and with the inputs panel
new ResizeObserver(() => {
    renderer.resize();
    invalidate();
}).observe(canvas.parentElement);

// --- panels -------------------------------------------------------------------------------------

// Model box: which candidate was selected on the validation period, its parameters and all candidates
function renderModel() {
    const v = brain.variant;
    const p = v.params;
    const d = model.dates;
    const validationEnd = d[model.split.out_of_sample[1]];
    const rows = model.candidates[v.mode].map((c) => `
        <tr class="${c.selected ? "chosen" : ""}">
            <td>${c.selected ? "● " : ""}${c.name.replace("Walk-forward · shrinkage", "WF · λ").replace("Untrained · lookback", "Prior · LB")}</td>
            <td>${c.validation.calmar !== null ? c.validation.calmar.toFixed(2) : "–"}</td>
            <td class="${tone(c.forward.return)}">${pct(c.forward.return, 0)}</td>
        </tr>`).join("");
    const wf = model.walkForward;
    const selected = model.variants[model.best[v.mode]];
    const origin = state.settings[v.mode]
        ? `<div class="meta warn-text">Manual settings, not validated · "Model" shows ${selected.model}</div>`
        : `<div class="meta">Chosen on ${d[model.start].slice(0, 4)}–${validationEnd.slice(0, 4)} only · daily rebalancing${extended
            ? ` · trained up to ${d[model.trainedEnd]}, its last parameters trade after that` : ""}</div>`;
    const footnote = `WF = walk-forward: retrained every ${wf.refitEvery} days on ${wf.window / 365} years,
            λ = pull towards the robust prior. Prior = untrained network.`;
    ui.inputsSub.textContent = `· ${v.allowShort ? "Long / Short" : "Long only"}`;
    ui.trained.innerHTML = `
        <div class="block-title">Model</div>
        <div class="model-name">${v.model}</div>
        ${origin}
        <div class="grid">
            <span>Lookback</span><b>${v.lookback} days</b>
            <span>Signal half-life</span><b>${p.halflife.toFixed(1)} days</b>
            <span>Budget temperature</span><b>${p.temperature > 100 ? "≫ 100 (equal)" : p.temperature.toFixed(2)}</b>
            <span>Gate threshold</span><b>${p.threshold.toFixed(2)}${v.allowShort ? ` / ${p.thresholdShort.toFixed(2)}` : ""}</b>
        </div>
        <table class="candidates">
            <tr><th>Candidate</th><th>Valid. Calmar</th><th>Forward</th></tr>
            ${rows}
        </table>
        <div class="meta">${footnote}</div>`;
}

// Softmax output (below the Strategy Metrics): one row per coin, light bar = softmax budget, solid bar = position
// after the trend gate, cash last. Built once, then only the bars and values change (smooth transitions).
function renderSoftmax() {
    const live = brain.variant.live;
    const columns = [...live.symbols, model.cash];
    const box = ui.softmax;
    if (box.dataset.key !== columns.join(",")) {
        box.dataset.key = columns.join(",");
        box.innerHTML = `
            <div class="card-head"><h4>Softmax output</h4><span class="sm-date"></span></div>
            <div class="sm-sub">Softmax budget &rarr; position after the trend gate</div>
            ${columns.map((symbol) => `
                <div class="sm-row" data-symbol="${symbol}">
                    <span class="sym">${symbol}<em></em></span>
                    <div class="bar"><i class="budget"></i><i class="pos"></i></div>
                    <span class="val"></span>
                </div>`).join("")}
            <div class="alloc-legend">
                <span class="lg budget">budget</span><span class="lg long">long</span><span class="lg short">short</span><span class="lg cash">${model.cash}</span>
            </div>`;
    }
    box.querySelector(".sm-date").textContent = model.dates[live.day];
    for (const row of box.querySelectorAll(".sm-row")) {
        const symbol = row.dataset.symbol;
        const cash = symbol === model.cash;
        const i = live.symbols.indexOf(symbol);
        const position = cash ? live.cash : live.positions[i];
        const budget = cash ? 0 : live.budget[i];
        const weight = Math.abs(position);
        const off = state.excluded.has(symbol);
        const flat = weight < POSITION_EPSILON;
        const kind = cash ? "cash" : off ? "off" : flat ? "flat" : position < 0 ? "short" : "long";
        row.className = `sm-row ${kind}`;
        row.title = cash
            ? `${symbol}: ${(weight * 100).toFixed(1)}% · everything the trend gates do not use`
            : off ? `${symbol} is switched off`
            : `${symbol}: softmax budget ${(budget * 100).toFixed(1)}% → position ${pct(position)}`;
        row.querySelector("em").textContent = kind === "long" ? " ▲" : kind === "short" ? " ▼" : "";
        row.querySelector(".val").innerHTML = cash ? `<span class="side cash">CASH</span> ${(weight * 100).toFixed(1)}%`
            : off ? `<span class="dim">off</span>`
            : flat ? `<span class="dim">flat${budget >= 0.005 ? ` · budget ${(budget * 100).toFixed(0)}%` : ""}</span>`
            : `${side(position)} ${(weight * 100).toFixed(1)}%`;
        row.querySelector(".budget").style.width = `${(budget * 100).toFixed(1)}%`;
        row.querySelector(".pos").style.width = flat ? "0" : `max(3px, ${(weight * 100).toFixed(1)}%)`;
    }
}

// --- Portfolio value (top of the dashboard): the live account value (filled by live.js) ---------------------------------------

const valueChart = new ValueChart(document.getElementById("value-chart"), document.getElementById("value-tip"));
const valueRanges = document.getElementById("value-ranges");
valueRanges.innerHTML = VALUE_RANGES.map(([key]) =>
    `<button data-range="${key}" class="${key === valueChart.range ? "active" : ""}">${key}</button>`).join("");

valueRanges.addEventListener("click", (event) => {
    const button = event.target.closest("[data-range]");
    if (!button) return;
    valueChart.setRange(button.dataset.range);
    for (const b of valueRanges.querySelectorAll("button")) b.classList.toggle("active", b === button);
});

document.getElementById("value-scale").addEventListener("click", (event) => {
    const button = event.target.closest("[data-log]");
    if (!button) return;
    valueChart.setLog(button.dataset.log === "1");
    for (const b of event.currentTarget.querySelectorAll("button")) b.classList.toggle("active", b === button);
});

// --- Strategy Metrics (right of the equity chart) ------------------------------------------------------

const METRIC_RANGES = [["overall", "All", "Whole backtest"], ["in_sample", "In", "In-sample"],
    ["out_of_sample", "Out", "Out-of-sample"], ["forward", "Fwd", "Forward test"]];

// Poor (0) -> neutral (0.5) -> good (1) as red -> white -> mint
const NEUTRAL = [242, 244, 255];

function gradeColor(grade) {
    if (grade === null || !Number.isFinite(grade)) return "var(--text)";
    const color = grade < 0.5 ? mixColor(COLORS.short, NEUTRAL, grade * 2) : mixColor(NEUTRAL, COLORS.output, (grade - 0.5) * 2);
    return rgba(color, 1);
}

function renderMetrics() {
    const v = brain.variant;
    const traced = v.trace ? v : cachedRebacktest(v);       // trades need the per-asset profits of a JS backtest
    const ranges = METRIC_RANGES.filter(([key]) => key === "overall" || model.split[key]);
    if (!ranges.some(([key]) => key === state.metricsRange)) state.metricsRange = "overall";
    const rangeBox = document.getElementById("metrics-range");
    rangeBox.innerHTML = ranges.map(([key, label, title]) =>
        `<button data-range="${key}" title="${title}" class="${key === state.metricsRange ? "active" : ""}">${label}</button>`).join("");

    const last = traced.equity.length - 1;
    const [first, end] = state.metricsRange === "overall" ? [0, last]
        : model.split[state.metricsRange].map((bar) => bar - model.start);
    const m = strategyMetrics({
        equity: traced.equity, trace: traced.trace, prices: simulator.prices, n: simulator.n, dates: model.dates,
        start: model.start, periodsPerYear: simulator.data.periodsPerYear ?? 365,
    }, first, end);

    const number = (value, digits = 2) => (value === Infinity ? "∞" : Number.isFinite(value) ? value.toFixed(digits) : "–");
    const row = (label, key, text, title = "") => {
        const grade = key ? metricGrade(key, m[key], m) : null;
        return `<div class="metric-row" title="${title}"><span>${label}</span><b style="color:${gradeColor(grade)}">${text}</b></div>`;
    };
    const group = (title) => `<div class="metric-row group">${title}</div>`;
    const [low, high] = m.tradeRange;
    const ratingClass = { Strong: "strong", Mid: "mid", Weak: "weak" }[m.rating] ?? "none";
    document.getElementById("metrics").innerHTML = `
        ${group("Drawdown")}
        ${row("Equity max DD", "equityDrawdown", `${number(m.equityDrawdown)}%`, "Largest fall of the equity from its peak")}
        ${row("Intra-trade max DD", "tradeDrawdown", `${number(m.tradeDrawdown)}%`, "Worst move against a single trade (from its entry price)")}
        ${group("Ratios")}
        ${row("Sortino ratio", "sortino", number(m.sortino), "Mean return / spread of the losing bars, annualized")}
        ${row("Sharpe ratio", "sharpe", number(m.sharpe), "Mean return / spread of all bars, annualized")}
        ${row("Omega ratio", "omega", number(m.omega), "Sum of gains / sum of losses per bar")}
        ${row("Profit factor", "profitFactor", number(m.profitFactor), "Gross profit / gross loss of the closed trades")}
        ${group("Trades")}
        ${row("Trades", "trades", `${m.trades}`, `Closed trades (one asset from entry to exit); healthy range ${low}–${high}`)}
        ${row("Profitable", "profitable", `${number(m.profitable)}%`, "Share of closed trades with a profit")}
        ${row("Net profit", null, `${number(m.netProfit, 1)}%`)}
        ${row("Net profit L/S ratio", v.allowShort ? "lsRatio" : null, v.allowShort ? number(m.lsRatio) : "– (long only)",
            `Long ${number(m.longProfit, 1)}% · short ${number(m.shortProfit, 1)}%; 0 when one side loses`)}
        ${row("Max consecutive wins", null, `${m.maxWins}`)}
        ${row("Max consecutive losses", null, `${m.maxLosses}`)}
        ${group("Time")}
        ${row("Max flat days", null, number(m.maxFlatDays, m.maxFlatDays % 1 ? 1 : 0), "Longest time without any position")}
        ${row("Months in profit", null, `${m.monthsWon}`)}
        ${row("Months in loss", null, `${m.monthsLost}`)}
        <div class="metric-score" title="+1 / 0 / −1 for drawdowns, Sortino, Sharpe, profit factor, profitable %, trades and Omega">
            <span>Score <b>${m.score > 0 ? "+" : ""}${m.score}</b> / 8</span>
            <span class="rating ${ratingClass}">${m.rating}</span>
        </div>`;
}

document.getElementById("metrics-range").addEventListener("click", (event) => {
    const button = event.target.closest("[data-range]");
    if (!button) return;
    state.metricsRange = button.dataset.range;
    renderMetrics();
});

function segmentRow(name, s) {
    return `<tr><td>${name}</td><td class="${tone(s.return)}">${pct(s.return, 0)}</td>
        <td class="neg">${(s.maxDrawdown * 100).toFixed(1)}%</td><td>${s.calmar !== null ? s.calmar.toFixed(2) : "–"}</td></tr>`;
}

function renderSummary(result) {
    const s = result.stats;
    const o = s.overall;
    ui.summary.innerHTML = `
        <div class="kpi"><span>Cumulative profit</span><b class="${tone(o.return)}">${pct(o.return)}</b>
            <small>${money(result.equity[result.equity.length - 1])} from ${money(s.startCapital)}</small></div>
        <div class="kpi"><span>Max drawdown</span><b class="neg">${(o.maxDrawdown * 100).toFixed(1)}%</b>
            <small>on ${s.maxDrawdownDate}</small></div>
        <div class="kpi"><span>Omega ratio</span><b class="${(o.omega ?? 0) >= 1 ? "pos" : "neg"}">${o.omega !== null ? o.omega.toFixed(3) : "∞"}</b>
            <small>daily returns, threshold 0</small></div>
        <div class="kpi"><span>Reallocations</span><b>${s.reallocations}</b>
            <small>${s.trades.toLocaleString("en-US")} trades · fees ${money(s.fees)}${s.funding !== undefined ? ` · funding ${money(s.funding)}` : ""}</small></div>
        <div class="kpi segments-kpi">
            <table class="segments">
                <tr><th>Period</th><th>Return</th><th>Max DD</th><th>Calmar</th></tr>
                ${result.segments.map((segment) => segmentRow(segment.name, s[segment.key])).join("")}
            </table>
            <small>${(s.avgCash * 100).toFixed(0)}% avg. in ${model.cash} · ${(s.shortShare * 100).toFixed(0)}% of rebalances with shorts</small>
        </div>`;
}

// --- network actions ---------------------------------------------------------------------------

function build() {
    network.build(brain.layerSpecs(state.pairs), Brain.isConnected);
    applyExclusions();
    network.setLayoutMix(state.mix);
    setStatus("Ready");
    invalidate();
}

// Switched-off assets: their input, ratio, pair and output nodes are shown as off
function applyExclusions() {
    const off = (symbol) => state.excluded.has(symbol);
    for (const neuron of network.neurons) {
        const m = neuron.meta;
        neuron.on = !(off(m.symbol) || off(m.base) || off(m.quote));
    }
}

function toggleAsset(symbol) {
    if (symbol === model.cash) {
        setStatus(`${model.cash} is the cash and stays on`);
        return;
    }
    if (state.excluded.has(symbol)) {
        state.excluded.delete(symbol);
    } else {
        if (state.excluded.size >= model.symbols.length - 1) {
            setStatus("At least one asset has to stay on");
            return;
        }
        state.excluded.add(symbol);
    }
    network.reset();
    applyExclusions();
    selectVariant(state.mode);
    setStatus(`${symbol} switched ${state.excluded.has(symbol) ? "off" : "on"}`);
}

function fire() {
    hideToast();
    network.fire();
}

function reset() {
    state.flowTimer = null;
    network.reset();
    setStatus("Ready");
    hideToast();
}

network.onStep = (step) => {
    setStatus(`${network.layers[step].name}  →  ${network.layers[step + 1].name}`, "running");
};

network.onFinish = () => {
    setStatus("Allocation ready", "done");
    showToast(`<span>Allocation</span>${brain.allocation().map((row) => {
        const kind = row.cash ? "cash" : row.position < 0 ? "short" : "long";
        const arrow = row.cash ? "" : row.position < 0 ? " ▼" : " ▲";
        return `<span class="chip ${kind}">${row.symbol}${arrow} ${(row.weight * 100).toFixed(1)}%</span>`;
    }).join("")}`);
    if (state.autoFlow) state.flowTimer = 1.8;
};

// --- UI helpers -----------------------------------------------------------------------------------

function setStatus(text, mode = "") {
    ui.statusText.textContent = text;
    ui.status.className = `status ${mode}`;
}

function showToast(html) {
    ui.toast.innerHTML = html;
    ui.toast.classList.add("show");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(hideToast, 3600);
}

function hideToast() {
    ui.toast.classList.remove("show");
}

function setToggle(key, value) {
    state[key] = value;
    for (const button of ui.toggles) {
        if (button.dataset.toggle === key) button.classList.toggle("on", value);
    }
    if (key === "layout3D") renderer.camera.reset(value);
    if (key === "autoFlow" && value && !network.running) fire();
    if (key === "autoFlow" && !value) state.flowTimer = null;
    if (key === "mono") {
        renderer.mono = value;
        ui.stage.classList.toggle("mono", value);
    }
    invalidate();
}


for (const button of ui.toggles) {
    button.addEventListener("click", () => setToggle(button.dataset.toggle, !state[button.dataset.toggle]));
}

ui.fire.addEventListener("click", fire);
ui.reset.addEventListener("click", reset);

function updateTooltip() {
    const neuron = state.hovered;
    if (!neuron || state.drag) {
        ui.tooltip.classList.remove("show");
        state.tooltipKey = null;
        return;
    }

    // Only rebuild the HTML when the hovered neuron or the selected variant changes
    const key = `${neuron.layer}:${neuron.index}:${neuron.label}:${neuron.on}:${brain.variant.model}:${brain.variant.key}`;
    if (key !== state.tooltipKey) {
        ui.tooltip.innerHTML = brain.panel(neuron, network);
        ui.tooltip.classList.toggle("wide", ["output", "cash", "rsi"].includes(neuron.meta.type));
        state.tooltipKey = key;
    }

    // Place the panel next to the neuron, flipping to the left side near the right edge
    const box = canvas.getBoundingClientRect();
    const sc = neuron.screen;
    const x = box.left + sc.x, y = box.top + sc.y;
    const offset = NEURON_RADIUS * neuron.size * sc.s * 1.6 + 16;
    const position = `${key}:${x.toFixed(0)}:${y.toFixed(0)}`;
    if (position !== state.tooltipPosition) {
        const width = ui.tooltip.offsetWidth, height = ui.tooltip.offsetHeight;
        let left = x + offset;
        if (left + width > window.innerWidth - 12) left = x - offset - width;
        const top = clamp(y - height / 2, 12, window.innerHeight - height - 12);
        ui.tooltip.style.transform = `translate(${left.toFixed(0)}px, ${top.toFixed(0)}px)`;
        state.tooltipPosition = position;
    }
    ui.tooltip.classList.add("show");
}

// --- mouse & keyboard ------------------------------------------------------------------------

canvas.addEventListener("pointerdown", (event) => {
    state.drag = { x: event.clientX, y: event.clientY, moved: 0 };
    renderer.camera.dragging = true;
    canvas.setPointerCapture(event.pointerId);
});

canvas.addEventListener("pointermove", (event) => {
    const box = canvas.getBoundingClientRect();
    state.mouse = { x: event.clientX - box.left, y: event.clientY - box.top };   // canvas coordinates
    if (state.hovered) invalidate();   // keep the data flowing along the hovered connections
    if (!state.drag) return;
    state.drag.moved += Math.abs(event.clientX - state.drag.x) + Math.abs(event.clientY - state.drag.y);
    renderer.camera.rotate(event.clientX - state.drag.x, event.clientY - state.drag.y);
    state.drag.x = event.clientX;
    state.drag.y = event.clientY;
});

canvas.addEventListener("pointerup", () => {
    // A click (no drag) on an asset node switches the asset on or off
    if (state.drag && state.drag.moved < 5 && state.hovered && state.hovered.meta.type === "asset") {
        toggleAsset(state.hovered.label);
    }
    state.drag = null;
    renderer.camera.dragging = false;
});

canvas.addEventListener("pointerleave", () => {
    state.mouse = null;
});

// Plain scrolling scrolls the page; Ctrl + scroll zooms the network
canvas.addEventListener("wheel", (event) => {
    if (!event.ctrlKey) return;
    event.preventDefault();
    renderer.camera.zoomBy(Math.exp(-event.deltaY * 0.0012));
}, { passive: false });

canvas.addEventListener("dblclick", () => renderer.camera.reset(state.layout3D));

window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
        // The Hyperliquid and rebalance windows close first (live.js)
        if (!document.querySelector(".hl-modal:not([hidden])")) setInputsOpen(false);
        return;
    }
    if (event.target.tagName === "TEXTAREA") return;
    if (event.target.tagName === "INPUT" && event.key !== " ") return;
    const key = event.key.toLowerCase();
    if (event.key === " ") {
        event.preventDefault();
        fire();
    } else if (key === "r") {
        reset();
    } else if (key === "f") {
        setToggle("layout3D", !state.layout3D);
    } else if (key === "a") {
        setToggle("autoFlow", !state.autoFlow);
    } else if (key === "m") {
        setToggle("mono", !state.mono);
    } else if (key === "s") {
        ui.shorting.click();
    } else if (key === "i") {
        setInputsOpen(ui.inputsWindow.hidden);
    }
});



// --- animation loop ------------------------------------------------------------------------------
// The scene is only redrawn while something moves (camera, layout morph, signal, hover) or after a change.

let last = performance.now();

function frame(now) {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;

    if (state.customPending) {
        state.customPending = false;
        selectVariant(state.mode);
    }

    let moving = renderer.camera.update(dt);
    const mixTarget = state.layout3D ? 1 : 0;
    if (Math.abs(state.mix - mixTarget) > 0.0005) {
        state.mix = approach(state.mix, mixTarget, 4, dt);
        moving = true;
    }
    if (network.update(dt, state.speed)) moving = true;

    if (state.flowTimer !== null) {
        state.flowTimer -= dt;
        if (state.flowTimer <= 0) {
            state.flowTimer = null;
            fire();
        }
    }

    for (const neuron of network.neurons) {
        const target = neuron === state.hovered ? 1 : 0;
        if (Math.abs(neuron.hover - target) > 0.003) {
            neuron.hover = approach(neuron.hover, target, 14, dt);
            moving = true;
        }
    }
    if (state.hovered) moving = true;   // data flows along the hovered connections

    if (moving || state.dirty) {
        network.setLayoutMix(state.mix);
        renderer.fit(network.extent(state.mix));
        renderer.draw(network, state.hovered);
        state.dirty = false;
    }

    const hovered = state.mouse && !state.drag ? renderer.pick(network, state.mouse.x, state.mouse.y) : state.drag ? state.hovered : null;
    if (hovered !== state.hovered) {
        state.hovered = hovered;
        canvas.style.cursor = state.drag ? "grabbing" : hovered ? (hovered.meta.type === "asset" ? "pointer" : "help") : "grab";
        invalidate();
    }
    updateTooltip();

    requestAnimationFrame(frame);
}

function updateDockInfo() {
    const split = model.split;
    const d = model.dates.map((date) => date.slice(0, 10));
    ui.dockInfo.textContent = `Daily rebalancing from ${d[model.start]} · model chosen on data up to ${d[split.out_of_sample[1]]}`
        + ` · forward test ${d[split.forward[0] + 1]} → ${d[split.forward[1]]} · fee ${+(model.fee * 100).toFixed(3)}% per trade`
        + (model.junction ? ` · prices: Binance until ${model.junction}, Hyperliquid after` : "");
}

updateDockInfo();
updateCostControls();
document.getElementById("legend-benchmark").textContent = model.benchmark.label;
renderer.camera.reset(state.layout3D);
Object.assign(renderer.camera, { yaw: renderer.camera.targetYaw, pitch: renderer.camera.targetPitch });
build();
buildParamControls();
useStandard("long_only");
useStandard("long_short");
selectVariant(config.startMode || "long_short");
for (const key of ["layout3D", "autoFlow", "mono"]) setToggle(key, state[key]);
requestAnimationFrame(frame);
// The canvases draw text too: redraw once the brand font (Figtree) is loaded, then lift the loading screen
document.fonts.ready.then(() => {
    chart.draw();
    invalidate();
    // The equity curve draws itself again once the loading screen fades, so you see it happen
    window.loading?.onHidden(() => chart.replay());
    requestAnimationFrame(() => window.loading?.done());
});

// Exposed for debugging in the browser console
window.app = {
    network, renderer, brain, state, chart, fire, reset, selectVariant, applyCustom, model, simulator,
};
