"use strict";

// Loading screen (styles: loading.css), included at the start of <body> of index.html.
// The dashboard page opens at once under this overlay; main.py reports its steps with loading.step(key),
// hands over the data (window.NETWORK_CONFIG) and calls loading.boot(), which starts app.js. Once the dashboard
// is drawn, app.js calls loading.done(). Without main.py's steps (config injected before the page loads),
// the dashboard boots right away.

window.loading = (() => {
    // Every step: its text, its share of the bar (start -> end) and how long it usually takes (the bar creeps
    // towards `end` at that pace, so it never stands still), plus a sentence about that part of the brain.
    const STEPS = {
        tools: { text: "Loading the analysis tools", detail: "PyTorch · NumPy · pandas", start: 0.03, end: 0.22, seconds: 1.4,
                 tip: "AB-1.0 is deliberately small: every weight has a meaning, and you can change all of them in the Inputs window." },
        models: { text: "Loading the trained models", start: 0.22, end: 0.28, seconds: 0.4,
                  tip: "The models were retrained every 30 days on the two years before, so every trade in the backtest is out-of-sample." },
        training: { text: "Training AlethraBrain", detail: "First start: walk-forward training on the whole history, about 5–10 minutes",
                    start: 0.22, end: 0.84, seconds: 420,
                    tip: "Training runs a differentiable backtest: the network learns straight from its own equity curve, fees and funding included." },
        market: { text: "Reading market data", detail: "Binance history and Hyperliquid prices", start: 0.28, end: 0.42, seconds: 1,
                  tip: "The training years use the long Binance history; everything after uses Hyperliquid, the exchange AB-1.0 trades on." },
        assets: { text: "Analysing the assets", start: 0.42, end: 0.52, seconds: 0.4,
                  tip: "Ratio analysis prices every coin in every other coin and in USD, so strength is always relative." },
        simulator: { text: "Preparing the simulator", detail: "Features, RSI signals and funding", start: 0.52, end: 0.84, seconds: 0.9,
                     tip: "The RSI layer turns the momentum of every ratio into one signal per coin." },
        network: { text: "Building the network", detail: "Backtest, metrics and charts", start: 0.84, end: 0.97, seconds: 1.2,
                   tip: "The trend gate decides if a trend is clean enough to trade. If not, the money waits in cash." },
        ready: { text: "Ready", start: 1, end: 1, seconds: 0.1,
                 tip: "The softmax budget gives the strongest trends the most capital, but never more than the whole portfolio." },
    };
    const TIP_ORDER = ["tools", "assets", "simulator", "network", "ready", "training", "models", "market"];
    const TIP_ROTATION = 8000;          // ms: long steps (training) cycle through all tips
    const TIP_MIN = 2200;               // ms: a tip stays at least this long, so it can be read
    const MIN_VISIBLE = 2600;           // ms: long enough for the intro animation, never just a flash

    const CLOSE_DURATION = 2700;        // ms: the closing animation (the opening in reverse)
    const ASSETS = {
        open: { mark: "assets/alethrabrain_mark_animated.svg", chart: "assets/alethrabrain_chart_background.svg" },
        close: { mark: "assets/alethrabrain_mark_closing.svg", chart: "assets/alethrabrain_chart_background_closing.svg" },
    };

    let root, bar, stepText, detailText, tip, tipText, meta, center;

    // Builds the overlay: for the start of the app, and again (with the reversed animations) when it closes
    function mount(kind) {
        root = document.createElement("div");
        root.id = "loading";
        root.innerHTML = `
            <img class="loading-chart" src="${ASSETS[kind].chart}" alt="">
            <div class="loading-calm"></div>
            <div class="loading-center">
                <img class="loading-mark" src="${ASSETS[kind].mark}" alt="">
                <img class="loading-word" src="assets/alethrabrain_wordmark.svg" alt="AlethraBrain">
                <div class="loading-model">AB-1.0 · AlethraBrain Model 1.0</div>
                <div class="loading-bar"><i></i></div>
                <div class="loading-step"></div>
                <div class="loading-detail"></div>
                <div class="loading-tip"><b>How AB-1.0 works</b><p></p></div>
            </div>
            <div class="loading-meta"></div>`;
        document.body.prepend(root);
        // No scrollbar while the overlay is up (the dashboard below would otherwise shift it by its width)
        document.documentElement.style.overflow = "hidden";
        const $ = (selector) => root.querySelector(selector);
        bar = $(".loading-bar i");
        stepText = $(".loading-step");
        detailText = $(".loading-detail");
        tip = $(".loading-tip");
        tipText = $(".loading-tip p");
        meta = $(".loading-meta");
        // Show the centre in one piece once mark and wordmark are decoded (at the latest after 800 ms)
        center = $(".loading-center");
        const images = [...center.querySelectorAll("img")].map((img) => img.decode().catch(() => {}));
        Promise.race([Promise.all(images), new Promise((resolve) => setTimeout(resolve, 800))])
            .then(() => center.classList.add("ready"));
    }

    mount("open");
    const created = performance.now();
    let current = null, from = 0, to = 0, seconds = 1, since = created, shown = 0;
    let tipKey = null, tipWanted = null, tipSince = created, running = true, booted = false;
    const hiddenCallbacks = [];

    function showTip(key) {
        if (key === null || key === tipKey) return;
        tipKey = key;
        tipSince = performance.now();
        tip.classList.add("swap");
        setTimeout(() => {
            tipText.textContent = STEPS[key].tip;
            tip.classList.remove("swap");
        }, tipText.textContent ? 250 : 0);
    }

    // Progress bar: eases towards the step's start, then creeps towards its end (never backwards).
    // Tips: the newest step's tip once the current one was readable long enough; long steps rotate.
    function frame(now) {
        if (!running) return;
        const elapsed = (now - since) / 1000;
        const goal = from + (to - from) * 0.95 * (1 - Math.exp(-elapsed / seconds));
        shown += (Math.max(goal, shown) - shown) * 0.12;
        bar.style.width = `${(shown * 100).toFixed(2)}%`;
        const age = now - tipSince;
        if (tipKey === null || (tipWanted !== tipKey && age > TIP_MIN)) showTip(tipWanted);
        else if (age > TIP_ROTATION) showTip(TIP_ORDER[(TIP_ORDER.indexOf(tipKey) + 1) % TIP_ORDER.length]);
        requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);

    function step(key, detail = "", duration = 0) {
        const s = STEPS[key];
        if (!s || !running) return;
        current = key;
        // After a long step (training) the next ones start further right: the bar never goes back
        from = Math.max(s.start, shown);
        to = Math.max(s.end, from);
        seconds = duration || s.seconds;
        since = performance.now();
        stepText.textContent = s.text;
        detailText.textContent = detail || s.detail || "";
        tipWanted = key;
    }

    let infoText = "";

    function info(text) {
        infoText = text;
        meta.textContent = text;
    }

    // Starts the dashboard (app.js) once window.NETWORK_CONFIG is there
    function boot() {
        if (booted) return;
        booted = true;
        step("network");
        // app.js (dashboard), then live.js (Hyperliquid connection and live portfolio, uses app.js)
        const start = () => {
            const script = document.createElement("script");
            script.src = "app.js";
            script.onload = () => {
                const liveScript = document.createElement("script");
                liveScript.src = "live.js";
                document.body.appendChild(liveScript);
            };
            document.body.appendChild(script);
        };
        if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
        else start();
    }

    function fail(message) {
        running = false;
        root.classList.add("failed");
        bar.style.width = "100%";
        stepText.textContent = "AlethraBrain could not start";
        detailText.textContent = message;
    }

    function done() {
        step("ready");
        const wait = Math.max(450, MIN_VISIBLE - (performance.now() - created));
        setTimeout(() => {
            running = false;
            root.classList.add("hide");
            document.documentElement.style.overflow = "";
            for (const callback of hiddenCallbacks) callback();
            setTimeout(() => root.remove(), 600);
        }, wait);
    }

    function onHidden(callback) {
        hiddenCallbacks.push(callback);
    }

    // Closing the app: the opening in reverse. The overlay fades in over the dashboard, the bar empties, the bell
    // curve and the bars withdraw, the chart line retracts, and the centre fades out. Returns the duration in ms;
    // main.py closes the window after that.
    function close() {
        running = false;
        if (root.isConnected) root.remove();
        mount("close");
        root.classList.add("closing", "hide");          // starts transparent ...
        void root.offsetWidth;
        root.classList.remove("hide");                  // ... and fades in: the reverse of the final fade-out
        stepText.textContent = "Closing AlethraBrain";
        detailText.textContent = "Until the next daily close";
        meta.textContent = infoText;
        bar.style.width = "100%";
        void bar.offsetWidth;
        bar.style.transition = "width 1.5s cubic-bezier(0.4, 0, 0.2, 1) 0.5s";
        bar.style.width = "0%";
        setTimeout(() => center.classList.add("leaving"), CLOSE_DURATION - 600);
        return CLOSE_DURATION;
    }

    // Data injected before the page loaded (e.g. by tools that take screenshots): boot right away
    document.addEventListener("DOMContentLoaded", () => {
        if (window.NETWORK_CONFIG) boot();
    });

    return { step, info, boot, fail, done, onHidden, close };
})();
