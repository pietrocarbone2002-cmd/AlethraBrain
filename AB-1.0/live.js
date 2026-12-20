"use strict";

// The live side of the dashboard: the connection to Hyperliquid (window), the live portfolio at the top (donut and
// account value), "Rebalance now" (plan -> confirm -> orders) and the last / next rebalance.
// Python does the work (main.py: HyperliquidBridge -> hyperliquid_link.py); this file only shows it.
// Loaded after app.js (uses money, pct, tone, showToast, setStatus, fillRanges, valueChart, donutSVG, COINS).

const AB_COINS = ["BTC", "ETH", "HYPE", "SOL", "NEAR", "INJ"];
const live = { settings: null, schedule: null, snapshot: null, loading: false, error: null };

// --- calls to Python (asynchronous: the answer arrives through the bridge's done signal) -----------------

const hlPending = new Map();
let hlBridge = null;
let hlSequence = 0;

async function hyperliquidBridge() {
    if (hlBridge) return hlBridge;
    await window.settingsBridge;                     // the web channel is ready
    hlBridge = window.hyperliquidBridgeObject || null;
    if (hlBridge) {
        hlBridge.done.connect((id, json) => {
            const resolve = hlPending.get(id);
            hlPending.delete(id);
            if (resolve) resolve(JSON.parse(json));
        });
    }
    return hlBridge;
}

async function hlCall(method, payload = {}) {
    const bridge = await hyperliquidBridge();
    if (!bridge) throw new Error("The Hyperliquid connection works in the AlethraBrain app (python AB-1.0/main.py)");
    const id = String(++hlSequence);
    const answer = await new Promise((resolve) => {
        hlPending.set(id, resolve);
        bridge.request(id, method, JSON.stringify(payload));
    });
    if (!answer.ok) throw new Error(answer.error);
    if (answer.settings) live.settings = answer.settings;
    if (answer.schedule) live.schedule = answer.schedule;
    if ("snapshot" in answer) live.snapshot = answer.snapshot;
    renderConnection();
    return answer;
}

const connected = () => !!live.settings?.connected;
const modeLabel = (mode) => (mode === "long_short" ? "Long / Short" : "Long only");
const escapeHtml = (text) => String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

async function refreshLive() {
    live.loading = true;
    live.error = null;
    renderLive();
    try {
        await hlCall("snapshot");
    } catch (error) {
        live.error = error.message;
    }
    live.loading = false;
    renderLive();
}

// --- live portfolio (top of the dashboard) -----------------------------------------------------------------

function renderLive() {
    const box = ui.allocation;
    const snap = connected() ? live.snapshot : null;
    const s = live.settings;
    const sub = document.getElementById("portfolio-sub");
    sub.textContent = live.error ? `Hyperliquid: ${live.error}`
        : !s ? "Live portfolio on Hyperliquid"
        : !s.connected ? "No portfolio connected · connect your account with the Hyperliquid button"
        : `Hyperliquid ${s.network} · ${s.accountShort} · live strategy ${modeLabel(s.mode)} · ${(s.share * 100).toFixed(0)}% managed`
          + (live.loading ? " · updating…" : "");
    sub.classList.toggle("neg", !!live.error);

    // Positions: the AB-1.0 coins and anything else held in the account
    const value = snap?.accountValue ?? 0;
    const held = (snap?.positions ?? []).map((p) => ({ symbol: p.coin, weight: Math.abs(p.weight), position: p.weight,
        kind: p.weight < 0 ? "short" : "long", amount: p.value, pnl: p.pnl })).sort((a, b) => b.weight - a.weight);
    const idle = AB_COINS.filter((c) => !held.some((h) => h.symbol === c)).map((symbol) => ({ symbol, weight: 0, kind: snap ? "flat" : "na" }));
    const cash = { symbol: "USDC", weight: snap ? snap.cash : 0, kind: snap ? "cash" : "na", amount: snap ? value * snap.cash : 0 };
    const invested = held.reduce((total, row) => total + row.weight, 0);

    const line = (row) => {
        const name = COINS[row.symbol]?.name ?? `${row.symbol} (not an AB-1.0 coin)`;
        const tag = row.kind === "na" ? `<span class="dim">n/a</span>`
            : row.kind === "cash" ? `<span class="side cash">CASH</span>`
            : row.kind === "long" ? `<span class="side long">LONG</span>`
            : row.kind === "short" ? `<span class="side short">SHORT</span>` : `<span class="dim">flat</span>`;
        const weight = row.kind === "na" || row.kind === "flat" ? "" : `${(row.weight * 100).toFixed(1)}%`;
        const amount = row.amount ? money(row.amount) : "";
        const pnl = row.pnl ? ` · <span class="${tone(row.pnl)}">${row.pnl >= 0 ? "+" : "−"}${money(Math.abs(row.pnl))}</span>` : "";
        return `
            <div class="hold-row ${row.kind}">
                <img src="${coinLogo(row.symbol)}" alt="">
                <span class="hold-name"><b>${row.symbol}</b><small>${name}</small></span>
                <span class="hold-bar"><i class="pos" style="width:${row.weight > 0 ? `max(3px, ${(row.weight * 100).toFixed(1)}%)` : 0}"></i></span>
                <span class="hold-val">${tag} <b>${weight}</b><small>${amount}${pnl}</small></span>
            </div>`;
    };

    const donutRows = snap ? [...held.map((row) => ({ symbol: row.symbol, weight: row.weight, side: row.kind })),
        { symbol: "USDC", weight: Math.max(0, snap.cash), side: "cash" }] : [];
    const center = snap
        ? `<b>${(invested * 100).toFixed(0)}%</b><span>invested</span><small>${held.length ? `${held.length} position${held.length > 1 ? "s" : ""}` : "all in cash"}</small>`
        : `<b>n/a</b><span>no portfolio</span><small>connect Hyperliquid</small>`;
    const updated = snap ? `live · ${new Date(snap.time).toISOString().slice(11, 16)} UTC` : "live";
    box.innerHTML = `
        <div class="card-head"><h4>Current allocation</h4><span>${updated}</span></div>
        <div class="holdings-body">
            <div class="donut">${donutSVG(donutRows)}<div class="donut-center">${center}</div></div>
            <div class="hold-list">${held.map(line).join("")}${line(cash)}${idle.map(line).join("")}</div>
        </div>`;
    renderLiveValue();
}

function renderLiveValue() {
    const snap = connected() ? live.snapshot : null;
    const card = document.querySelector(".value-card");
    card.classList.toggle("empty", !snap);
    if (!snap) {
        valueChart.setData(null);
        document.getElementById("value-total").textContent = "No portfolio connected";
        document.getElementById("value-change").innerHTML = `<button class="link-button" id="value-connect">Connect Hyperliquid</button>`;
        document.getElementById("value-mode").textContent = "";
        document.getElementById("value-connect").addEventListener("click", () => setHyperliquidOpen(true));
        return;
    }
    const values = snap.history.map(([, v]) => v);
    const times = snap.history.map(([t]) => t);
    valueChart.setData(values, times);
    document.getElementById("value-total").textContent = money(snap.accountValue);
    const change = valueChart.change();
    const range = valueChart.range === "All" ? "since the start" : valueChart.range === "YTD" ? "this year" : `in ${valueChart.range}`;
    document.getElementById("value-change").innerHTML = change === null
        ? `<span class="dim">The history builds up over the next hours</span>`
        : `<span class="${tone(change)}">${pct(change)}</span> ${range}`;
    document.getElementById("value-mode").textContent = `· Hyperliquid ${live.settings.network} · AB-1.0 manages ${money(snap.managed)}`;
}

valueRanges.addEventListener("click", () => renderLiveValue());

// --- connection state: dot on the button, last / next rebalance -----------------------------------------------

function renderConnection() {
    const s = live.settings;
    const dot = document.getElementById("hl-dot");
    dot.className = `hl-dot ${live.error ? "error" : s?.connected ? (s.network === "mainnet" ? "mainnet" : "on") : ""}`;
    document.getElementById("open-hyperliquid").title = s?.connected
        ? `Hyperliquid: connected (${s.network}, ${s.accountShort})` : "Hyperliquid: not connected";
    document.getElementById("due-dot").hidden = !live.schedule?.due;
    renderRebalanceInfo();
}

function countdown(iso) {
    const minutes = Math.max(0, Math.round((Date.parse(iso) - Date.now()) / 60000));
    return minutes >= 60 ? `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")} min` : `${minutes} min`;
}

function renderRebalanceInfo() {
    const box = document.getElementById("rebalance-info");
    const sc = live.schedule;
    if (!sc) {
        box.innerHTML = "";
        return;
    }
    const next = `Next daily close in <b>${countdown(sc.nextClose)}</b>`;
    if (!connected()) {
        box.innerHTML = `${next}`;
        return;
    }
    const last = sc.last ? `Last rebalance <b>${sc.last.time.slice(0, 16)} UTC</b>` : "No rebalance yet";
    const pill = sc.due ? `<button class="pill due" id="rebalance-due" title="The decision of the close of ${sc.decisionDay} is not traded yet">Rebalance due</button>`
        : `<span class="pill ok">Up to date</span>`;
    box.innerHTML = `${last} · ${next} ${pill}`;
    document.getElementById("rebalance-due")?.addEventListener("click", openRebalance);
}

// Countdown; after a daily close the schedule (and "due") is fetched again
setInterval(() => {
    if (live.schedule && Date.now() >= Date.parse(live.schedule.nextClose)) hlCall("status").catch(() => {});
    renderRebalanceInfo();
}, 30000);
// The live portfolio every 5 minutes while connected
setInterval(() => { if (connected() && !live.loading) refreshLive(); }, 300000);
document.getElementById("portfolio-refresh").addEventListener("click", refreshLive);

// --- Hyperliquid window -----------------------------------------------------------------------------------

const hlModal = document.getElementById("hl-modal");
const hlField = (id) => document.getElementById(id);
const activeChoice = (id, attribute) => hlField(id).querySelector("button.active")?.dataset[attribute];

function setChoice(id, attribute, value) {
    for (const b of hlField(id).querySelectorAll("button")) b.classList.toggle("active", b.dataset[attribute] === value);
}

function hlMessage(text, kind = "") {
    const box = hlField("hl-message");
    box.hidden = !text;
    box.className = `hl-message ${kind}`;
    box.innerHTML = text;
}

function fillHyperliquidWindow() {
    const s = live.settings ?? { network: "testnet", account: "", mode: "long_only", share: 1, connected: false };
    setChoice("hl-network", "network", s.network);
    setChoice("hl-mode", "mode", s.mode);
    hlField("hl-account").value = s.account || "";
    hlField("hl-key").value = "";
    hlField("hl-key").placeholder = s.connected ? `saved for API wallet ${s.apiWallet} (leave empty to keep it)` : "0x… (from app.hyperliquid.xyz/API)";
    hlField("hl-share").value = Math.round((s.share ?? 1) * 100);
    hlField("hl-share-value").textContent = `${hlField("hl-share").value}%`;
    const status = hlField("hl-status");
    status.className = `hl-status ${s.connected ? (s.network === "mainnet" ? "mainnet" : "on") : ""}`;
    status.querySelector("span").textContent = s.connected ? `Connected · ${s.network}` : "Not connected";
    hlField("hl-connect").textContent = s.connected ? "Save" : "Connect";
    hlField("hl-disconnect").hidden = !s.connected;
    fillRanges();
}

function setHyperliquidOpen(open) {
    if (open) {
        fillHyperliquidWindow();
        hlMessage("");
    }
    hlModal.hidden = !open;
    document.getElementById("open-hyperliquid").classList.toggle("on", open);
}

function windowInputs() {
    return {
        network: activeChoice("hl-network", "network"),
        account: hlField("hl-account").value.trim(),
        key: hlField("hl-key").value.trim(),
        mode: activeChoice("hl-mode", "mode"),
        share: Number(hlField("hl-share").value) / 100,
    };
}

async function busy(button, text, work) {
    const buttons = hlModal.querySelectorAll(".hl-foot button");
    const label = button.textContent;
    for (const b of buttons) b.disabled = true;
    button.textContent = text;
    try {
        return await work();
    } finally {
        for (const b of buttons) b.disabled = false;
        button.textContent = label;
    }
}

function checkText(check) {
    const wallet = check.mainKey ? "This is the key of the main wallet itself; an API wallet is safer (it cannot withdraw)."
        : `API wallet ${check.apiWallet}${check.apiWalletName ? ` (“${escapeHtml(check.apiWalletName)}”)` : ""} is approved${check.validUntil ? `, valid until ${check.validUntil}` : ""}.`;
    return `✓ ${wallet} Account value ${money(check.accountValue)}.`;
}

hlField("open-hyperliquid").addEventListener("click", () => setHyperliquidOpen(hlModal.hidden));
hlField("hl-close").addEventListener("click", () => setHyperliquidOpen(false));
hlModal.addEventListener("click", (event) => { if (event.target === hlModal) setHyperliquidOpen(false); });
for (const id of ["hl-network", "hl-mode"]) {
    hlField(id).addEventListener("click", (event) => {
        const button = event.target.closest("button");
        if (!button) return;
        for (const b of event.currentTarget.querySelectorAll("button")) b.classList.toggle("active", b === button);
        if (id === "hl-network" && live.settings?.connected && button.dataset.network !== live.settings.network) {
            hlMessage(`API wallets are per network: enter the key of an API wallet made on the ${button.dataset.network}.`);
        }
    });
}
hlField("hl-share").addEventListener("input", (event) => {
    hlField("hl-share-value").textContent = `${event.target.value}%`;
    fillRanges();
});

hlField("hl-test").addEventListener("click", (event) => busy(event.currentTarget, "Checking…", async () => {
    try {
        const answer = await hlCall("test", windowInputs());
        hlMessage(checkText(answer.check), "ok");
    } catch (error) {
        hlMessage(escapeHtml(error.message), "error");
    }
}));

hlField("hl-connect").addEventListener("click", (event) => busy(event.currentTarget, "Connecting…", async () => {
    const inputs = windowInputs();
    const s = live.settings;
    const sameAccount = s?.connected && !inputs.key && inputs.network === s.network
        && inputs.account.toLowerCase() === (s.account || "").toLowerCase();
    if (inputs.network === "mainnet" && !(sameAccount && s.network === "mainnet")
        && !window.confirm("Mainnet trades real money. AB-1.0 will place real orders when you use Rebalance now. Continue?")) return;
    try {
        if (sameAccount) {
            await hlCall("update", { mode: inputs.mode, share: inputs.share });
            hlMessage(`✓ Saved: live strategy ${modeLabel(inputs.mode)}, ${(inputs.share * 100).toFixed(0)}% of the account managed.`, "ok");
        } else {
            const answer = await hlCall("connect", inputs);
            hlMessage(checkText(answer.check) + " Connected and saved.", "ok");
        }
        fillHyperliquidWindow();
        refreshLive();
        setStatus("Hyperliquid connected", "done");
    } catch (error) {
        hlMessage(escapeHtml(error.message), "error");
    }
}));

hlField("hl-disconnect").addEventListener("click", (event) => busy(event.currentTarget, "…", async () => {
    if (!window.confirm("Disconnect? The API wallet key is removed from this computer (the API wallet itself stays on Hyperliquid).")) return;
    try {
        await hlCall("disconnect");
        live.snapshot = null;
        fillHyperliquidWindow();
        hlMessage("Disconnected. The key was removed from AB-1.0/.env.", "ok");
        renderLive();
    } catch (error) {
        hlMessage(escapeHtml(error.message), "error");
    }
}));

// --- Rebalance now: the plan (dry run), then the orders -----------------------------------------------------

const rbModal = document.getElementById("rb-modal");
const rb = (id) => document.getElementById(id);
let rbPlan = null;

function setRebalanceOpen(open) {
    rbModal.hidden = !open;
    rb("open-rebalance").classList.toggle("on", open);
}

function actionPill(action) {
    const kind = { buy: "long", sell: "short", close: "cash" }[action];
    return kind ? `<span class="side ${kind}">${action.toUpperCase()}</span>` : `<span class="dim">${action}</span>`;
}

function renderPlan(plan) {
    const network = plan.network;
    rb("rb-network").className = `net-pill ${network}`;
    rb("rb-network").textContent = network === "mainnet" ? "MAINNET · real money" : "testnet";
    const notes = [];
    if (plan.stale) notes.push(`<div class="hl-message error">The latest daily candle is ${plan.day}, expected ${plan.expectedDay}: the data is not updated yet. Try again in a few minutes.</div>`);
    if (plan.braked) notes.push(`<div class="hl-message">The drawdown brake is on: the positions are reduced.</div>`);
    if (plan.others.length) notes.push(`<div class="hl-message">Positions outside AB-1.0 stay untouched: ${plan.others.join(", ")}.</div>`);
    const rows = plan.rows.map((r) => r.action === "skip"
        ? `<tr class="skip"><td><span class="rb-coin"><img src="${coinLogo(r.coin)}" alt="">${r.coin}</span></td><td colspan="5" class="dim">${escapeHtml(r.note)}</td></tr>`
        : `<tr class="${r.action}">
            <td><span class="rb-coin"><img src="${coinLogo(r.coin)}" alt="">${r.coin}</span></td>
            <td>${r.weight ? `${(r.weight * 100).toFixed(1)}%` : "–"}</td>
            <td>${+r.current.toPrecision(6)}</td>
            <td>${+r.target.toPrecision(6)}</td>
            <td>${r.delta ? (r.delta > 0 ? "+" : "") + +r.delta.toPrecision(6) : "–"}</td>
            <td>${r.value >= 0.005 ? money(r.value) : "–"}</td>
            <td>${actionPill(r.action)}${r.note ? `<small>${escapeHtml(r.note)}</small>` : ""}</td>
        </tr>`).join("");
    rb("rb-body").innerHTML = `
        <div class="rb-summary">
            <span>Live strategy <b>${modeLabel(plan.mode)}</b></span>
            <span>Decision of the close of <b>${plan.day}</b></span>
            <span>Managed capital <b>${money(plan.equity)}</b>${plan.accountValue ? ` of ${money(plan.accountValue)}` : ""}</span>
            <span>Target cash <b>${(plan.cash * 100).toFixed(1)}%</b></span>
        </div>
        ${notes.join("")}
        <table class="rb-table">
            <tr><th>Coin</th><th>Target</th><th>Now</th><th>Target size</th><th>Order</th><th>Value</th><th>Action</th></tr>
            ${rows}
        </table>
        <div class="rb-hint">${plan.orders ? `Market orders with at most 1 % slippage. Closing and shrinking first. The plan is valid for 3 minutes.`
            : "Nothing to do: the account already matches today's allocation."}</div>`;
    const send = rb("rb-send");
    send.disabled = !plan.orders || plan.stale;
    send.textContent = plan.orders ? `Send ${plan.orders} order${plan.orders > 1 ? "s" : ""}` : "Nothing to send";
    send.classList.toggle("danger", network === "mainnet");
    rb("rb-note").textContent = "Nothing is sent before you confirm.";
}

async function openRebalance() {
    if (!connected()) {
        showToast("<span>Not connected</span>Connect your Hyperliquid account first");
        setHyperliquidOpen(true);
        return;
    }
    rbPlan = null;
    setRebalanceOpen(true);
    rb("rb-network").textContent = live.settings.network;
    rb("rb-body").innerHTML = `<div class="rb-loading">Calculating today's allocation and reading the account…</div>`;
    rb("rb-send").disabled = true;
    rb("rb-send").textContent = "Send orders";
    rb("rb-cancel").textContent = "Cancel";
    rb("rb-note").textContent = "";
    try {
        const answer = await hlCall("plan");
        rbPlan = answer.plan;
        renderPlan(rbPlan);
    } catch (error) {
        rb("rb-body").innerHTML = `<div class="hl-message error">${escapeHtml(error.message)}</div>`;
    }
}

rb("open-rebalance").addEventListener("click", openRebalance);
rb("rb-close").addEventListener("click", () => setRebalanceOpen(false));
rb("rb-cancel").addEventListener("click", () => setRebalanceOpen(false));
rbModal.addEventListener("click", (event) => { if (event.target === rbModal) setRebalanceOpen(false); });

rb("rb-send").addEventListener("click", async () => {
    if (!rbPlan) return;
    if (rbPlan.network === "mainnet" && !window.confirm(`Send ${rbPlan.orders} real order(s) on the Hyperliquid mainnet?`)) return;
    const send = rb("rb-send");
    send.disabled = true;
    rb("rb-cancel").disabled = true;
    send.textContent = "Sending…";
    try {
        const answer = await hlCall("execute");
        const failed = answer.results.filter((r) => !r.ok).length;
        rb("rb-body").innerHTML = `
            <div class="hl-message ${failed ? "error" : "ok"}">${failed ? `${failed} of ${answer.results.length} orders failed.` : "✓ All orders filled."}</div>
            <table class="rb-table results">
                <tr><th>Coin</th><th>Action</th><th>Size</th><th>Result</th></tr>
                ${answer.results.map((r) => `<tr><td><span class="rb-coin"><img src="${coinLogo(r.coin)}" alt="">${r.coin}</span></td><td>${actionPill(r.action)}</td>
                    <td>${+r.size.toPrecision(6)}</td><td class="${r.ok ? "" : "neg"}">${escapeHtml(r.result)}</td></tr>`).join("")}
            </table>`;
        rb("rb-note").textContent = "Logged in AB-1.0/logs/rebalances.jsonl.";
        send.textContent = "Done";
        renderLive();
        setStatus(failed ? "Rebalance with errors" : "Rebalanced", failed ? "" : "done");
    } catch (error) {
        rb("rb-body").insertAdjacentHTML("afterbegin", `<div class="hl-message error">${escapeHtml(error.message)}</div>`);
        send.textContent = "Not sent";
    }
    rbPlan = null;
    rb("rb-cancel").disabled = false;
    rb("rb-cancel").textContent = "Close";
});

// Esc closes the windows (the Inputs panel is handled in app.js)
window.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    if (!rbModal.hidden) setRebalanceOpen(false);
    else if (!hlModal.hidden) setHyperliquidOpen(false);
}, true);

// --- start ----------------------------------------------------------------------------------------------------

renderLive();
hlCall("status").then(() => { renderLive(); if (connected()) refreshLive(); }).catch((error) => {
    live.settings = { connected: false, network: "testnet", mode: "long_only", share: 1 };
    live.error = error.message.includes("AlethraBrain app") ? null : error.message;
    renderLive();
});
