"use strict";

// Canvas renderer: orbit camera with perspective, connections, signal pulses and neurons.
// Built for speed: no per-frame gradients or shadows, the idle connections are drawn in a single batch,
// glows come from cached sprites and the background is plain CSS.

const NEURON_RADIUS = 14;
const CAMERA_DISTANCE = 1100;
const FONT = `Figtree, "Ubuntu Sans", "Segoe UI", sans-serif`;
const STAGE_BG = [8, 13, 46];         // navy of the network area (style.css --stage-bg)
// Black-and-white style: every color becomes white, only short (mid grey) and flat / off (dark grey) stay apart
const MONO = { white: [236, 236, 236], mid: [150, 150, 150], dim: [80, 80, 80], bg: [0, 0, 0] };

function clamp(value, low, high) {
    return Math.max(low, Math.min(high, value));
}

function rgba(color, alpha) {
    return `rgba(${color[0] | 0},${color[1] | 0},${color[2] | 0},${clamp(alpha, 0, 1).toFixed(3)})`;
}

function mixColor(a, b, t) {
    return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

class Camera {
    constructor() {
        this.yaw = 0;
        this.pitch = 0;
        this.zoom = 0.94;
        this.dragging = false;
        this.reset(false);
    }

    reset(orbit) {
        this.targetYaw = orbit ? this.nearestTurn() - 0.45 : this.nearestTurn();
        this.targetPitch = orbit ? 0.22 : 0;
        this.targetZoom = 1;
    }

    // Closest multiple of a full turn, so resetting never spins around several times
    nearestTurn() {
        const turn = Math.PI * 2;
        return Math.round((this.targetYaw ?? 0) / turn) * turn;
    }

    rotate(dx, dy) {
        this.targetYaw += dx * 0.006;
        this.targetPitch = clamp(this.targetPitch + dy * 0.006, -1.2, 1.2);
    }

    zoomBy(factor) {
        this.targetZoom = clamp(this.targetZoom * factor, 0.4, 3);
    }

    // Returns true while the camera is still moving
    update(dt) {
        this.yaw = approach(this.yaw, this.targetYaw, 9, dt);
        this.pitch = approach(this.pitch, this.targetPitch, 9, dt);
        this.zoom = approach(this.zoom, this.targetZoom, 8, dt);
        return Math.abs(this.yaw - this.targetYaw) + Math.abs(this.pitch - this.targetPitch) + Math.abs(this.zoom - this.targetZoom) > 1e-4;
    }
}

class Renderer {
    constructor(canvas) {
        this.canvas = canvas;
        this.ctx = canvas.getContext("2d");
        this.camera = new Camera();
        this.focal = 1;
        this.sprites = new Map();
        this.mono = false;
        this.resize();
    }

    // The canvas fills its container (the network area of the scrollable page)
    resize() {
        const box = this.canvas.parentElement;
        this.dpr = Math.min(window.devicePixelRatio || 1, 1.5);
        this.width = box.clientWidth;
        this.height = box.clientHeight;
        this.canvas.width = this.width * this.dpr;
        this.canvas.height = this.height * this.dpr;
        this.canvas.style.width = `${this.width}px`;
        this.canvas.style.height = `${this.height}px`;
        this.viewport = { left: 12, top: 28, right: this.width - 12, bottom: this.height - 12 };
    }

    // Free screen area for the network (between control panel, title and backtest dock)
    setViewport(viewport) {
        this.viewport = viewport;
    }

    // Largest network that fits into the network area
    fit(extent) {
        const area = this.viewport;
        const scale = Math.min((area.right - area.left) * 0.97 / extent.width, (area.bottom - area.top) * 0.97 / extent.height);
        this.area = area;
        this.focal = CAMERA_DISTANCE * Math.max(0.05, scale);
    }

    get centerX() {
        const a = this.area ?? this.viewport;
        return (a.left + a.right) / 2;
    }

    get centerY() {
        const a = this.area ?? this.viewport;
        return (a.top + a.bottom) / 2;
    }

    // Pre-rendered soft glow, drawn with additive blending
    sprite(color) {
        const key = color.join(",");
        if (!this.sprites.has(key)) {
            const size = 96;
            const sprite = document.createElement("canvas");
            sprite.width = sprite.height = size;
            const ctx = sprite.getContext("2d");
            const gradient = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
            gradient.addColorStop(0, rgba(color, 0.9));
            gradient.addColorStop(0.25, rgba(color, 0.35));
            gradient.addColorStop(1, rgba(color, 0));
            ctx.fillStyle = gradient;
            ctx.fillRect(0, 0, size, size);
            this.sprites.set(key, sprite);
        }
        return this.sprites.get(key);
    }

    drawSprite(color, x, y, radius, alpha) {
        if (alpha <= 0.01 || radius <= 0) return;
        this.ctx.globalAlpha = clamp(alpha, 0, 1);
        this.ctx.drawImage(this.sprite(color), x - radius, y - radius, radius * 2, radius * 2);
        this.ctx.globalAlpha = 1;
    }

    project(p) {
        const cam = this.camera;
        const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
        const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
        const x1 = p.x * cy + p.z * sy;
        const z1 = -p.x * sy + p.z * cy;
        const y1 = p.y * cp - z1 * sp;
        const z2 = p.y * sp + z1 * cp;
        const s = (this.focal * cam.zoom) / (CAMERA_DISTANCE + z2);
        return { x: this.centerX + x1 * s, y: this.centerY + y1 * s, s, z: z2 };
    }

    // Color of the current style (brand colors, or black and white)
    paint(color) {
        if (!this.mono) return color;
        const key = color.join(",");
        return key === COLORS.off.join(",") ? MONO.dim : key === COLORS.short.join(",") ? MONO.mid : MONO.white;
    }

    // Depth fading, only in the 3D layout
    fade(z) {
        return lerp(1, clamp(1.1 - (z + 300) / 1100, 0.35, 1), this.mix);
    }

    // --- frame ---------------------------------------------------------------------

    draw(network, hovered) {
        const ctx = this.ctx;
        this.mix = network.mix ?? 0;
        ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
        ctx.clearRect(0, 0, this.width, this.height);
        for (const neuron of network.neurons) neuron.screen = this.project(neuron.pos);

        this.drawConnections(network, hovered);
        this.drawPulses(network);

        const neurons = this.mix > 0.01 ? [...network.neurons].sort((a, b) => b.screen.z - a.screen.z) : network.neurons;
        for (const neuron of neurons) this.drawNeuron(neuron);

        this.drawLayerTitles(network);
        this.drawLabels(network);
    }

    drawConnections(network, hovered) {
        const ctx = this.ctx;
        ctx.globalCompositeOperation = "source-over";

        // 1) All idle connections in one batch; connections of switched-off nodes faint and dashed
        ctx.beginPath();
        for (const c of network.connections) {
            if (!c.isOn) continue;
            const a = c.source.screen, b = c.target.screen;
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
        }
        const idle = this.mono ? "255, 255, 255" : "120, 134, 230";      // periwinkle-tinted idle connections
        ctx.strokeStyle = `rgba(${idle}, ${hovered ? 0.035 : 0.075})`;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.beginPath();
        for (const c of network.connections) {
            if (c.isOn) continue;
            const a = c.source.screen, b = c.target.screen;
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
        }
        ctx.setLineDash([2, 5]);
        ctx.strokeStyle = `rgba(${idle}, 0.05)`;
        ctx.stroke();
        ctx.setLineDash([]);

        // 2) Connections the signal travelled through
        ctx.globalCompositeOperation = "lighter";
        for (const c of network.connections) {
            let alpha = 0.22 * c.glow + 0.5 * c.energy;
            if (alpha < 0.015) continue;
            if (hovered) alpha *= 0.3;
            const a = c.source.screen, b = c.target.screen;
            ctx.strokeStyle = rgba(this.paint(c.source.color), alpha * this.fade((a.z + b.z) / 2));
            ctx.lineWidth = 1 + c.energy;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
        }

        // 3) Connections of the hovered neuron, with data flowing along them
        if (!hovered) return;
        const time = performance.now() / 1000;
        for (const c of [...hovered.incoming, ...hovered.outgoing]) {
            if (!c.isOn) continue;
            const a = c.source.screen, b = c.target.screen;
            const color = this.paint(c.target === hovered ? c.source.color : c.target.color);
            ctx.strokeStyle = rgba(color, 0.55);
            ctx.lineWidth = 1.3;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
            const t = (time * 0.6 + c.offset) % 1;
            this.drawSprite(color, lerp(a.x, b.x, t), lerp(a.y, b.y, t), 7 * a.s, 0.9);
        }
    }

    drawPulses(network) {
        const ctx = this.ctx;
        ctx.globalCompositeOperation = "lighter";
        ctx.lineCap = "round";
        for (const pulse of network.pulses) {
            if (pulse.t <= 0) continue;
            const c = pulse.conn;
            const a = c.source.screen, b = c.target.screen;
            const t = clamp(pulse.t, 0, 1), tail = Math.max(0, t - 0.18);
            const hx = lerp(a.x, b.x, t), hy = lerp(a.y, b.y, t);
            const scale = (a.s + b.s) / 2;
            const color = this.paint(c.source.color);
            ctx.strokeStyle = rgba(color, 0.5);
            ctx.lineWidth = 2 * scale;
            ctx.beginPath();
            ctx.moveTo(lerp(a.x, b.x, tail), lerp(a.y, b.y, tail));
            ctx.lineTo(hx, hy);
            ctx.stroke();
            this.drawSprite(color, hx, hy, 12 * scale, 0.9);
        }
        ctx.lineCap = "butt";
    }

    drawNeuron(neuron) {
        const ctx = this.ctx;
        const sc = neuron.screen;
        const fade = this.fade(sc.z) * (0.3 + 0.7 * neuron.power);   // switched-off nodes fade out
        const color = this.paint(neuron.color);
        const lit = neuron.lit;
        const r = NEURON_RADIUS * neuron.size * sc.s * (1 + 0.22 * neuron.hover + 0.3 * neuron.flash);

        // Glow only for active neurons (output neurons glow with their allocation)
        const allocation = neuron.meta.type === "output" || neuron.meta.type === "cash" ? 2.5 * neuron.weight * lit : 0;
        const glow = (0.4 * lit + 0.35 * neuron.hover + 0.5 * neuron.flash) * fade;
        if (glow > 0.01) {
            ctx.globalCompositeOperation = "lighter";
            this.drawSprite(color, sc.x, sc.y, r * (2.4 + 1.6 * lit + 2 * neuron.flash + allocation), glow);
        }

        ctx.globalCompositeOperation = "source-over";
        ctx.beginPath();
        ctx.arc(sc.x, sc.y, r, 0, Math.PI * 2);
        ctx.fillStyle = rgba(mixColor(this.mono ? MONO.bg : STAGE_BG, color, 0.12 + 0.7 * lit), 1);
        ctx.fill();
        ctx.strokeStyle = rgba(color, (0.5 + 0.5 * Math.max(lit, neuron.hover)) * fade);
        ctx.lineWidth = Math.max(1, 1.5 * sc.s);
        if (neuron.power < 0.5) ctx.setLineDash([3, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        for (const age of neuron.rings) {
            ctx.strokeStyle = rgba(color, (1 - age) * (1 - age) * 0.7 * fade);
            ctx.lineWidth = 1.5 * sc.s;
            ctx.beginPath();
            ctx.arc(sc.x, sc.y, r * (1 + age * 3), 0, Math.PI * 2);
            ctx.stroke();
        }
    }

    drawLayerTitles(network) {
        const ctx = this.ctx;
        ctx.globalCompositeOperation = "source-over";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        for (const layer of network.layers) {
            const top = Math.min(...layer.neurons.map((neuron) => neuron.pos.y));
            const p = this.project({ x: layer.neurons[0].pos.x, y: top - 45, z: 0 });
            ctx.font = `700 ${clamp(12.5 * p.s, 10, 14).toFixed(1)}px ${FONT}`;
            ctx.fillStyle = rgba(this.paint(layer.color), 0.85 * this.fade(p.z));
            ctx.fillText(layer.name, p.x, p.y);
        }
    }

    drawLabels(network) {
        const ctx = this.ctx;
        const last = network.layers.length - 1;
        ctx.textBaseline = "middle";
        for (const neuron of network.neurons) {
            if (!neuron.label) continue;
            const sc = neuron.screen;
            const fade = this.fade(sc.z) * (0.35 + 0.65 * neuron.power);
            const isInput = neuron.layer === 0;
            const isOutput = neuron.layer === last;
            const offset = NEURON_RADIUS * neuron.size * sc.s * 1.4 + 8;

            if (!isInput && !isOutput) {
                // Small labels for the analysis neurons; in the 3D layout only when hovered
                const alpha = (lerp(0.45, 0.08, this.mix) + 0.55 * neuron.hover) * fade;
                if (alpha < 0.03) continue;
                ctx.font = `500 ${clamp(10 * sc.s, 8, 11).toFixed(1)}px ${FONT}`;
                ctx.textAlign = "left";
                ctx.fillStyle = `rgba(${this.mono ? "200, 200, 200" : "200, 206, 240"}, ${alpha.toFixed(3)})`;
                ctx.fillText(neuron.label, sc.x + offset, sc.y);
                continue;
            }

            const size = clamp(12.5 * sc.s, 9, 15);
            ctx.font = `600 ${size.toFixed(1)}px ${FONT}`;
            ctx.textAlign = isInput ? "right" : "left";
            ctx.fillStyle = `rgba(${this.mono ? "240, 240, 240" : "242, 244, 255"}, ${((0.65 + 0.35 * neuron.lit) * fade).toFixed(3)})`;
            ctx.fillText(neuron.label, sc.x + (isInput ? -offset : offset), sc.y);
        }
    }

    pick(network, x, y) {
        let best = null;
        for (const neuron of network.neurons) {
            const sc = neuron.screen;
            if (!sc) continue;
            const radius = NEURON_RADIUS * neuron.size * sc.s * 1.3 + 5;
            if (Math.hypot(sc.x - x, sc.y - y) < radius && (!best || sc.z < best.screen.z)) best = neuron;
        }
        return best;
    }
}
