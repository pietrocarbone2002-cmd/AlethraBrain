"use strict";

// Network model: layers, neurons, connections, the two layouts (flat / 3D orbit)
// and the visual signal flow.

// Brand palette, flowing through the layers like the logo: cyan (plate) -> blue -> periwinkle -> lavender -> mint
const COLORS = {
    input: [5, 164, 253],       // selected assets: cyan of the histogram plate
    hidden: [47, 107, 255],     // ratio analysis: blue
    rsi: [91, 100, 255],        // RSI: periwinkle of the bell curve
    regime: [143, 151, 255],    // regime analysis: lavender
    output: [10, 254, 188],     // long: mint
    short: [255, 93, 122],      // short: coral
    cash: [143, 151, 255],      // cash (USDT): lavender
    off: [107, 116, 168],       // switched off / flat
};

const LAYER_SPACING = 270;
const NEURON_SPACING = 72;
const MAX_COLUMN_HEIGHT = 900;

function lerp(a, b, t) {
    return a + (b - a) * t;
}

// Frame-rate independent smoothing towards a target value
function approach(value, target, rate, dt) {
    return value + (target - value) * (1 - Math.exp(-rate * dt));
}

class Neuron {
    constructor(layer, index, label, color, size = 1, meta = {}) {
        this.layer = layer;
        this.index = index;
        this.label = label;
        this.color = color;
        this.size = size;      // radius multiplier
        this.meta = meta;      // what the neuron represents (asset, pair, metric, output)
        this.weight = 0;       // allocation share for output neurons
        this.flat = { x: 0, y: 0, z: 0 };
        this.orbit = { x: 0, y: 0, z: 0 };
        this.pos = { x: 0, y: 0, z: 0 };
        this.on = true;
        this.power = 1;        // animated on/off state (1 = on)
        this.litTarget = 0;    // 1 once the signal reached this neuron
        this.lit = 0;          // animated brightness following litTarget
        this.flash = 0;        // short burst when a signal arrives
        this.rings = [];       // expanding shockwave rings, each value is its age (0..1)
        this.hover = 0;
        this.phase = Math.random() * Math.PI * 2;
        this.incoming = [];
        this.outgoing = [];
        this.screen = null;
    }

    activate() {
        if (this.litTarget === 1) return;
        this.litTarget = 1;
        this.flash = 1;
        this.rings.push(0);
    }
}

class Connection {
    constructor(source, target) {
        this.source = source;
        this.target = target;
        this.glow = 0;         // stays bright after the signal passed
        this.energy = 0;       // short flash when a pulse arrives
        this.offset = Math.random();
        source.outgoing.push(this);
        target.incoming.push(this);
    }

    get isOn() {
        return this.source.on && this.target.on;
    }
}

class Network {
    constructor(config) {
        this.config = config;
        this.layers = [];
        this.connections = [];
        this.pulses = [];
        this.running = false;
        this.step = 0;
        this.remaining = 0;
        this.waitTimer = null;
        this.onStep = null;
        this.onFinish = null;
    }

    // layerSpecs: [{ name, color, size, neurons: [{ label, meta }] }]
    // isConnected(source, target): optional filter, by default consecutive layers are fully connected
    build(layerSpecs, isConnected = () => true) {
        this.layers = layerSpecs.map((spec, l) => ({
            name: spec.name,
            color: spec.color,
            neurons: spec.neurons.map((n, i) => new Neuron(l, i, n.label, spec.color, spec.size ?? 1, n.meta ?? {})),
        }));

        this.connections = [];
        for (let l = 0; l < this.layers.length - 1; l++) {
            for (const source of this.layers[l].neurons) {
                for (const target of this.layers[l + 1].neurons) {
                    if (isConnected(source, target)) this.connections.push(new Connection(source, target));
                }
            }
        }

        this.pulses = [];
        this.running = false;
        this.waitTimer = null;
        this.computeLayouts();
    }

    computeLayouts() {
        const count = this.layers.length;
        const x0 = -(count - 1) * LAYER_SPACING / 2;

        this.layers.forEach((layer, l) => {
            const n = layer.neurons.length;
            const x = x0 + l * LAYER_SPACING;
            const spacing = this.spacing(n);
            const radius = n === 1 ? 0 : Math.max(85, (n * spacing) / (2 * Math.PI) * 1.6);
            layer.flatHeight = (n - 1) * spacing;
            layer.orbitHeight = 2 * radius;

            layer.neurons.forEach((neuron, i) => {
                neuron.flat = { x, y: (i - (n - 1) / 2) * spacing, z: 0 };
                const angle = (i / n) * Math.PI * 2 + l * 0.6 - Math.PI / 2;
                neuron.orbit = { x, y: Math.sin(angle) * radius, z: Math.cos(angle) * radius };
            });
        });
    }

    // mix = 0: flat layout, mix = 1: 3D orbit layout
    setLayoutMix(mix) {
        this.mix = mix;
        for (const neuron of this.neurons) {
            neuron.pos.x = lerp(neuron.flat.x, neuron.orbit.x, mix);
            neuron.pos.y = lerp(neuron.flat.y, neuron.orbit.y, mix);
            neuron.pos.z = lerp(neuron.flat.z, neuron.orbit.z, mix);
        }
    }

    get neurons() {
        return this.layers.flatMap((layer) => layer.neurons);
    }

    // Large layers are packed tighter so a column never gets taller than MAX_COLUMN_HEIGHT
    spacing(count) {
        return count > 1 ? Math.min(NEURON_SPACING, MAX_COLUMN_HEIGHT / (count - 1)) : NEURON_SPACING;
    }

    // Size of the scene for the current layout mix, used to fit the camera
    extent(mix = this.mix ?? 0) {
        const tallest = Math.max(...this.layers.map((layer) => lerp(layer.flatHeight, layer.orbitHeight, mix)));
        return {
            width: (this.layers.length - 1) * LAYER_SPACING + 320,   // room for the labels
            height: tallest + 160,
        };
    }

    toggle(neuron) {
        neuron.on = !neuron.on;
        neuron.rings.push(0);
        this.reset();
    }

    reset() {
        this.running = false;
        this.waitTimer = null;
        this.pulses = this.pulses.filter((pulse) => !pulse.major);
        for (const neuron of this.neurons) {
            neuron.litTarget = 0;
        }
    }

    // --- signal flow -----------------------------------------------------------

    fire() {
        this.reset();
        this.running = true;
        for (const neuron of this.layers[0].neurons) {
            if (neuron.on) neuron.activate();
        }
        this.launch(0);
    }

    launch(step) {
        this.step = step;
        if (step >= this.layers.length - 1) {
            this.finish();
            return;
        }

        const active = this.layers[step].neurons
            .filter((neuron) => neuron.on && neuron.litTarget === 1)
            .flatMap((neuron) => neuron.outgoing)
            .filter((connection) => connection.target.on);

        if (active.length === 0) {
            this.finish();
            return;
        }

        this.remaining = active.length;
        for (const connection of active) {
            // Small random delays and speeds make the flow look organic
            this.pulses.push({ conn: connection, t: -Math.random() * 0.3, speed: 0.85 + Math.random() * 0.3, major: true });
        }
        if (this.onStep) this.onStep(step);
    }

    finish() {
        this.running = false;
        const reached = this.layers[this.layers.length - 1].neurons
            .filter((neuron) => neuron.on && neuron.litTarget === 1)
            .map((neuron) => neuron.label);
        if (this.onFinish) this.onFinish(reached);
    }

    // Advances all animations; returns true while anything is still moving (otherwise no redraw is needed)
    update(dt, speed) {
        const alive = [];
        for (const pulse of this.pulses) {
            pulse.t += dt * speed * pulse.speed;
            if (pulse.t < 1) {
                alive.push(pulse);
                continue;
            }
            if (pulse.major && this.running) {
                pulse.conn.energy = 1;
                pulse.conn.target.activate();
                this.remaining -= 1;
                if (this.remaining === 0) this.waitTimer = 0.2;
            }
        }
        this.pulses = alive;

        if (this.waitTimer !== null) {
            this.waitTimer -= dt * speed;
            if (this.waitTimer <= 0) {
                this.waitTimer = null;
                this.launch(this.step + 1);
            }
        }

        let active = this.pulses.length > 0 || this.waitTimer !== null;
        for (const neuron of this.neurons) {
            const target = neuron.on ? neuron.litTarget : 0;
            neuron.lit = approach(neuron.lit, target, 6, dt);
            neuron.power = approach(neuron.power, neuron.on ? 1 : 0, 8, dt);
            neuron.flash = Math.max(0, neuron.flash - dt * 1.8);
            neuron.rings = neuron.rings.map((age) => age + dt * 0.9).filter((age) => age < 1);
            if (Math.abs(neuron.lit - target) > 0.003 || neuron.flash > 0 || neuron.rings.length) active = true;
            if (Math.abs(neuron.power - (neuron.on ? 1 : 0)) > 0.003) active = true;
        }

        for (const connection of this.connections) {
            const passed = connection.isOn && connection.source.litTarget === 1 && connection.target.litTarget === 1;
            connection.glow = approach(connection.glow, passed ? 1 : 0, 4, dt);
            connection.energy = Math.max(0, connection.energy - dt * 1.5);
            if (Math.abs(connection.glow - (passed ? 1 : 0)) > 0.003 || connection.energy > 0) active = true;
        }
        return active;
    }
}
