import assert from "node:assert/strict";
import test from "node:test";

// Lightweight zero-dependency DOM mock for testing FilmLab Studio 2.0 UI behavior in Node.
function createClassList(el) {
    const set = new Set();
    const syncToAttr = () => {
        el._attrs.class = [...set].join(" ");
    };
    return {
        add(...names) {
            for (const n of names) if (n) set.add(n);
            syncToAttr();
        },
        remove(...names) {
            for (const n of names) set.delete(n);
            syncToAttr();
        },
        toggle(name, force) {
            const next = force === undefined ? !set.has(name) : Boolean(force);
            if (next) set.add(name);
            else set.delete(name);
            syncToAttr();
            return next;
        },
        contains(name) {
            return set.has(name);
        },
        _resetFromString(str) {
            set.clear();
            for (const n of String(str || "").split(/\s+/)) if (n) set.add(n);
        },
    };
}

function createFakeElement(tagName, ownerDoc) {
    const el = {
        tagName: tagName.toUpperCase(),
        _attrs: {},
        style: {
            setProperty(k, v) {
                this[k] = v;
            },
            removeProperty(k) {
                delete this[k];
            },
        },
        children: [],
        parentNode: null,
        _listeners: new Map(),
        _textContent: "",
        _value: "",
        dataset: {},
        disabled: false,
        checked: false,
        hidden: false,
        draggable: false,
        isConnected: true,
        naturalWidth: 1280,
        naturalHeight: 720,
        width: 1280,
        height: 720,
        get className() {
            return el._attrs.class || "";
        },
        set className(v) {
            el._attrs.class = String(v || "");
            el.classList._resetFromString(el._attrs.class);
        },
        get textContent() {
            if (el.children.length === 0) return el._textContent;
            return el._textContent + el.children.map((c) => c.textContent).join("");
        },
        set textContent(v) {
            el._textContent = String(v ?? "");
            if (v === "") el.children = [];
        },
        get value() {
            return el._value;
        },
        set value(v) {
            el._value = String(v ?? "");
        },
        get id() {
            return el._attrs.id || "";
        },
        set id(v) {
            el._attrs.id = String(v || "");
        },
        setAttribute(k, v) {
            el._attrs[k] = String(v);
            if (k === "class") el.classList._resetFromString(v);
            if (k.startsWith("data-")) {
                const camel = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
                el.dataset[camel] = String(v);
            }
        },
        getAttribute(k) {
            return Object.prototype.hasOwnProperty.call(el._attrs, k) ? el._attrs[k] : null;
        },
        removeAttribute(k) {
            delete el._attrs[k];
        },
        append(...nodes) {
            for (const n of nodes) el.appendChild(n);
        },
        appendChild(child) {
            if (!child) return child;
            if (child.parentNode && child.parentNode !== el) {
                child.parentNode.removeChild?.(child);
            }
            child.parentNode = el;
            el.children.push(child);
            return child;
        },
        removeChild(child) {
            const idx = el.children.indexOf(child);
            if (idx >= 0) {
                el.children.splice(idx, 1);
                child.parentNode = null;
            }
            return child;
        },
        replaceWith(other) {
            if (!el.parentNode) return;
            const idx = el.parentNode.children.indexOf(el);
            if (idx >= 0) {
                other.parentNode = el.parentNode;
                el.parentNode.children[idx] = other;
                el.parentNode = null;
            }
        },
        remove() {
            el.parentNode?.removeChild(el);
            el.isConnected = false;
        },
        addEventListener(type, fn) {
            if (!el._listeners.has(type)) el._listeners.set(type, []);
            el._listeners.get(type).push(fn);
        },
        removeEventListener(type, fn) {
            const arr = el._listeners.get(type);
            if (!arr) return;
            const idx = arr.indexOf(fn);
            if (idx >= 0) arr.splice(idx, 1);
        },
        dispatchEvent(ev) {
            ev.target = ev.target || el;
            ev.currentTarget = el;
            if (!ev.preventDefault) ev.preventDefault = () => {};
            if (!ev.stopPropagation) ev.stopPropagation = () => {};
            const arr = el._listeners.get(ev.type) || [];
            for (const fn of [...arr]) fn.call(el, ev);
            return true;
        },
        click() {
            if (el.disabled) return;
            el.dispatchEvent({ type: "click", button: 0, shiftKey: false });
        },
        focus() {
            ownerDoc.activeElement = el;
            el.dispatchEvent({ type: "focus" });
        },
        blur() {
            el.dispatchEvent({ type: "blur" });
        },
        select() {},
        getBoundingClientRect() {
            return { left: 0, top: 0, right: 1280, bottom: 720, width: 1280, height: 720 };
        },
        getContext() {
            const imgData = { data: new Uint8ClampedArray(64 * 64 * 4), width: 64, height: 64 };
            return {
                drawImage() {},
                clearRect() {},
                fillRect() {},
                beginPath() {},
                moveTo() {},
                lineTo() {},
                stroke() {},
                fill() {},
                getImageData() {
                    return imgData;
                },
                toDataURL() {
                    return "data:image/png;base64,AA==";
                },
                set fillStyle(_v) {},
                set strokeStyle(_v) {},
                set lineWidth(_v) {},
                set globalAlpha(_v) {},
            };
        },
        toDataURL() {
            return "data:image/png;base64,AA==";
        },
        setPointerCapture() {},
        releasePointerCapture() {},
        querySelectorAll(sel) {
            const out = [];
            const visit = (node) => {
                for (const ch of node.children || []) {
                    if (matchesSelector(ch, sel)) out.push(ch);
                    visit(ch);
                }
            };
            visit(el);
            return out;
        },
        querySelector(sel) {
            return el.querySelectorAll(sel)[0] || null;
        },
    };
    el.classList = createClassList(el);
    return el;
}

function matchesSelector(el, sel) {
    if (!sel) return false;
    if (sel.includes(",")) return sel.split(",").some((s) => matchesSelector(el, s.trim()));
    if (sel.startsWith("#")) return el.id === sel.slice(1);
    if (sel.startsWith(".")) return el.classList.contains(sel.slice(1));
    if (sel.startsWith("[") && sel.endsWith("]")) {
        const inner = sel.slice(1, -1);
        if (inner.includes("=")) {
            const [k, rawV] = inner.split("=");
            const v = rawV.replace(/^["']|["']$/g, "");
            return el.getAttribute(k) === v;
        }
        return el.getAttribute(inner) !== null;
    }
    return el.tagName === sel.toUpperCase();
}

function installDomGlobals() {
    const winListeners = new Map();
    const doc = {
        activeElement: null,
        createElement(tag) {
            return createFakeElement(tag, doc);
        },
        getElementById(id) {
            return doc.documentElement.querySelector(`#${id}`);
        },
        querySelector(sel) {
            return doc.documentElement.querySelector(sel);
        },
        querySelectorAll(sel) {
            return doc.documentElement.querySelectorAll(sel);
        },
    };
    doc.head = createFakeElement("head", doc);
    doc.body = createFakeElement("body", doc);
    doc.documentElement = createFakeElement("html", doc);
    doc.documentElement.append(doc.head, doc.body);

    const win = {
        innerWidth: 1440,
        innerHeight: 900,
        location: { origin: "http://127.0.0.1:8188" },
        addEventListener(type, fn) {
            if (!winListeners.has(type)) winListeners.set(type, []);
            winListeners.get(type).push(fn);
        },
        removeEventListener(type, fn) {
            const arr = winListeners.get(type);
            if (!arr) return;
            const idx = arr.indexOf(fn);
            if (idx >= 0) arr.splice(idx, 1);
        },
        dispatchEvent(ev) {
            ev.preventDefault = ev.preventDefault || (() => {});
            ev.stopPropagation = ev.stopPropagation || (() => {});
            for (const fn of [...(winListeners.get(ev.type) || [])]) fn(ev);
        },
        requestAnimationFrame: (cb) => {
            cb();
            return 1;
        },
        cancelAnimationFrame: () => {},
        URL: {
            createObjectURL: () => "blob:fake-preview",
            revokeObjectURL: () => {},
        },
        AbortController: globalThis.AbortController,
        Blob: globalThis.Blob,
    };

    globalThis.document = doc;
    globalThis.window = win;
    globalThis.HTMLElement = Object;
    globalThis.URL = class FakeURL extends URL {
        static createObjectURL() {
            return "blob:fake-preview";
        }
        static revokeObjectURL() {}
    };
    return { doc, win };
}

function makeFakeNode(widgets, opts = {}) {
    const node = {
        id: opts.id || 1,
        type: "FilmLabEmulation",
        comfyClass: "FilmLabEmulation",
        size: [420, 600],
        inputs: [],
        properties: opts.properties || {},
        widgets: [...widgets],
        setSize(sz) {
            node.size = sz;
        },
        setDirtyCanvas() {},
        addDOMWidget(name, _type, el, wopts) {
            const dw = { name, type: "custom", element: el, options: wopts };
            node.widgets.push(dw);
            return dw;
        },
    };
    return node;
}

test("Studio 2.0 ignores LiteGraph 10x options.step and handles unmounted virtual advanced widgets", async () => {
    const { doc, win } = installDomGlobals();
    const { setComfyRuntime } = await import("../web/filmlab/runtime.js");
    const { attachFilmLabNode } = await import("../web/filmlab/node_bridge.js");
    const { DEFAULT_PARAMS, OPTICS_PRESETS, PARAM_SPECS } = await import("../web/filmlab/constants.js");

    assert.ok(PARAM_SPECS, "PARAM_SPECS must be exported");

    const app = {
        graph: {
            _nodes: [],
            links: {},
            setDirtyCanvas() {},
            getNodeById: () => null,
        },
        nodeOutputs: {},
    };
    const api = {
        async fetchApi(path) {
            if (path === "/filmlab/presets") {
                return {
                    ok: true,
                    async json() {
                        return {
                            presets: [
                                {
                                    name: "Cinema: Neo-Noir 1999",
                                    grain_radius: 0.14,
                                    grain_strength: 0.36,
                                    grain_dev: 0.27,
                                },
                            ],
                        };
                    },
                };
            }
            if (path === "/filmlab/preview") {
                return {
                    ok: true,
                    headers: {
                        get(k) {
                            if (k === "X-FilmLab-Orig-Width") return "1280";
                            if (k === "X-FilmLab-Orig-Height") return "720";
                            if (k === "X-FilmLab-Crop-Box") return "0,0,1280,720";
                            return null;
                        },
                    },
                    async blob() {
                        return new Blob([new Uint8Array([1, 2, 3])], { type: "image/png" });
                    },
                };
            }
            return { ok: true, async json() { return { items: [] }; } };
        },
    };
    setComfyRuntime({ app, api });

    // Only mount primary widgets (simulating ComfyUI hiding advanced:true widgets from node.widgets)
    // AND multiply options.step by 10 (simulating LiteGraph bug with no step2).
    const primaryNames = [
        "film_format",
        "input_space",
        "seed",
        "output_space",
        "enable_grain",
        "grain_radius",
        "grain_strength",
        "enable_lens_optics",
        "optics_preset",
        "lens_vignette",
        "enable_halation_gate",
        "halation_strength",
        "enable_film_color",
        "film_stock",
        "readout_mode",
        "exposure_ev",
        "warmth",
        "color_strength",
    ];
    const widgets = primaryNames.map((name) => {
        const spec = PARAM_SPECS[name];
        return {
            name,
            value: DEFAULT_PARAMS[name],
            options:
                spec.kind === "slider"
                    ? { min: spec.min, max: spec.max, step: spec.step * 10 } // NO step2, 10x step!
                    : spec.options
                      ? { values: [...spec.options] }
                      : {},
        };
    });
    widgets.find((w) => w.name === "exposure_ev").value = 0.1;

    const node = makeFakeNode(widgets);
    attachFilmLabNode(node);
    node._filmlabOpenEditor();

    const studio = doc.getElementById("filmlab-fullscreen-studio");
    assert.ok(studio, "Studio overlay should mount");
    assert.equal(studio.getAttribute("role"), "dialog");
    assert.equal(studio.getAttribute("aria-modal"), "true");

    // Wait a tick for async /filmlab/presets hydration
    await new Promise((r) => setTimeout(r, 25));

    // Check accessible switches exist
    const switches = studio.querySelectorAll('[role="switch"]');
    assert.ok(switches.length >= 4, `Expected >=4 role="switch" stage toggles, got ${switches.length}`);

    // Verify LiteGraph 10x step immunity on key sliders (both mounted and virtual!)
    const sliderByName = (name) => studio.querySelector(`[data-param="${name}"]`)?.querySelector("input");
    const valTextByName = (name) => studio.querySelector(`[data-param="${name}"]`)?.querySelector(".fl-ctrl-val")?.textContent;

    assert.equal(sliderByName("exposure_ev").step, "0.1");
    assert.equal(valTextByName("exposure_ev"), "0.1");
    assert.equal(sliderByName("push_pull").step, "0.25");
    assert.equal(valTextByName("push_pull"), "0.00");
    assert.equal(sliderByName("printer_red").step, "0.5");
    assert.equal(valTextByName("printer_red"), "0.0");
    assert.equal(sliderByName("halation_radius").step, "1");
    assert.equal(valTextByName("halation_radius"), "28");
    assert.equal(sliderByName("chunk_size").step, "1");
    assert.equal(valTextByName("chunk_size"), "8");
    assert.equal(sliderByName("black_lift_offset").step, "0.002");
    assert.equal(valTextByName("black_lift_offset"), "0.000");
    assert.equal(sliderByName("pre_flash").step, "0.005");
    assert.equal(valTextByName("pre_flash"), "0.000");

    // Virtual widgets should receive Optics preset values (not get dropped!)
    const optWidget = node.widgets.find((w) => w.name === "optics_preset");
    optWidget.value = "Night Neon (Heavy Halation)";
    optWidget.callback?.("Night Neon (Heavy Halation)");
    assert.equal(
        node.properties.filmlabVirtualWidgets.diffusion_strength,
        OPTICS_PRESETS["Night Neon (Heavy Halation)"].diffusion_strength
    );
    assert.equal(
        node.properties.filmlabVirtualWidgets.halation_radius,
        OPTICS_PRESETS["Night Neon (Heavy Halation)"].halation_radius
    );

    // Match Stock Grain works for external JSON Cinema Look hydrated from /filmlab/presets
    const stockW = node.widgets.find((w) => w.name === "film_stock");
    stockW.value = "Cinema: Neo-Noir 1999";
    stockW.callback?.("Cinema: Neo-Noir 1999");
    const matchBtn = studio.querySelector('[data-param="_match_stock_grain"]');
    assert.ok(matchBtn, "Match Stock Grain button must exist");
    matchBtn.click();
    assert.equal(node.widgets.find((w) => w.name === "grain_radius").value, 0.14);
    assert.equal(node.widgets.find((w) => w.name === "grain_strength").value, 0.36);
    assert.equal(node.properties.filmlabVirtualWidgets.grain_dev, 0.27);

    // Unchecking enable_grain must NOT hide global film_format or seed
    const grainSwitch = studio.querySelector('[data-stage-switch="enable_grain"]');
    assert.ok(grainSwitch, "enable_grain switch must exist");
    grainSwitch.click();
    assert.equal(node.widgets.find((w) => w.name === "enable_grain").value, false);
    const grainCol = studio.querySelector('[data-col-id="grain"]');
    assert.ok(grainCol.classList.contains("stage-off"));
    assert.ok(studio.querySelector('[data-param="film_format"]'));
    assert.ok(studio.querySelector('[data-param="seed"]'));

    // Click-to-edit numeric readout on exposure_ev commits on Enter and reverts on Escape
    const expValEl = studio.querySelector('[data-param="exposure_ev"]').querySelector(".fl-ctrl-val");
    expValEl.click();
    const editInp = studio.querySelector('[data-param="exposure_ev"]').querySelector(".fl-ctrl-val-input");
    assert.ok(editInp, "Click on numeric readout should open inline input");
    editInp.value = "1.4";
    editInp.dispatchEvent({ type: "keydown", key: "Enter" });
    assert.equal(node.widgets.find((w) => w.name === "exposure_ev").value, 1.4);

    // Undo / Redo (Ctrl+Z / Ctrl+Shift+Z)
    win.dispatchEvent({ type: "keydown", key: "z", ctrlKey: true, shiftKey: false });
    assert.notEqual(node.widgets.find((w) => w.name === "exposure_ev").value, 1.4);
    win.dispatchEvent({ type: "keydown", key: "z", ctrlKey: true, shiftKey: true });
    assert.equal(node.widgets.find((w) => w.name === "exposure_ev").value, 1.4);

    // A/B Grade Slots
    const slotBBtn = studio.querySelector('[data-action="slot-b"]');
    const slotABtn = studio.querySelector('[data-action="slot-a"]');
    assert.ok(slotABtn && slotBBtn, "A/B grade slot buttons must exist");
    slotBBtn.click();
    const expW = node.widgets.find((w) => w.name === "exposure_ev");
    const editWarmth = studio.querySelector('[data-param="warmth"]').querySelector(".fl-ctrl-val");
    editWarmth.click();
    const wInp = studio.querySelector('[data-param="warmth"]').querySelector(".fl-ctrl-val-input");
    wInp.value = "0.72";
    wInp.dispatchEvent({ type: "keydown", key: "Enter" });
    assert.equal(node.widgets.find((w) => w.name === "warmth").value, 0.72);
    slotABtn.click();
    assert.equal(node.widgets.find((w) => w.name === "warmth").value, 0.0);
    assert.equal(expW.value, 1.4);

    // Per-Stage Reset resets only Stock stage
    const stockReset = studio.querySelector('[data-stage-reset="stock"]');
    assert.ok(stockReset, "Per-stage reset button must exist");
    stockReset.click();
    assert.equal(node.widgets.find((w) => w.name === "exposure_ev").value, DEFAULT_PARAMS.exposure_ev);

    // Split Compare (C), Scopes (S), Zoom Fit->1:1->2:1 (Z), Layout Dock/Deck (L), Motion (M)
    win.dispatchEvent({ type: "keydown", key: "c" });
    assert.equal(studio.dataset.compare, "split");
    win.dispatchEvent({ type: "keydown", key: "s" });
    assert.equal(studio.dataset.scopes, "on");
    win.dispatchEvent({ type: "keydown", key: "z" });
    assert.equal(studio.dataset.zoom, "crop");
    win.dispatchEvent({ type: "keydown", key: "z" });
    assert.equal(studio.dataset.zoom, "crop2x");
    win.dispatchEvent({ type: "keydown", key: "l" });
    assert.equal(studio.dataset.layout, "dock");
    win.dispatchEvent({ type: "keydown", key: "m" });
    assert.equal(studio.dataset.motion, "on");
    win.dispatchEvent({ type: "keydown", key: "]" });
    assert.equal(studio.dataset.frame, "1");

    // Quick Parameter Search (/)
    win.dispatchEvent({ type: "keydown", key: "/" });
    const searchInp = studio.querySelector('[data-action="param-search"]');
    assert.ok(searchInp, "Quick parameter search input must exist");
    searchInp.value = "printer";
    searchInp.dispatchEvent({ type: "input" });
    assert.equal(studio.dataset.filtering, "on");

    // Cleanup
    node._filmlabCloseEditor?.();
    studio._closeStudio?.();
    node.onRemoved?.();
});
