/** Precision accessible controls for FilmLab Studio 2.0 (unipolar/bipolar sliders, switches, pickers). */

import { DEFAULT_PARAMS, OPTICS_PRESET_FIELDS, PARAM_SPECS, PICKER_DEFS, STOCK_GRAIN_FIELDS } from "./constants.js";

export function isDefaultApprox(name, val) {
    if (!Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, name)) return true;
    const def = DEFAULT_PARAMS[name];
    if (typeof val === "number" && typeof def === "number") return Math.abs(val - def) < 1e-4;
    return val === def;
}

export function formatParamValue(val, paramSpec) {
    const p = paramSpec?.precision ?? (paramSpec?.step >= 1 ? 0 : 2);
    const num = Number(val ?? 0);
    if (!Number.isFinite(num)) return "0";
    if (p <= 0) return String(Math.round(num));
    return num.toFixed(p);
}

export function clampAndQuantize(rawVal, paramSpec) {
    const min = Number(paramSpec?.min ?? -10);
    const max = Number(paramSpec?.max ?? 10);
    const step = Number(paramSpec?.step ?? 0.01);
    let num = Number(rawVal);
    if (!Number.isFinite(num)) num = Number(paramSpec?.default ?? min);
    num = Math.max(min, Math.min(max, num));
    if (step > 0) {
        const snapped = Math.round((num - min) / step) * step + min;
        num = Math.max(min, Math.min(max, snapped));
        const p = Math.max(paramSpec?.precision ?? 2, 4);
        num = Number(num.toFixed(p));
    }
    return num;
}

export function createAccessibleSwitch({ checked = false, label = "Toggle", name = "", onChange }) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "fl-switch";
    btn.setAttribute("role", "switch");
    btn.setAttribute("aria-checked", checked ? "true" : "false");
    btn.setAttribute("aria-label", label);
    if (name) btn.setAttribute("data-stage-switch", name);

    const thumb = document.createElement("span");
    thumb.className = "fl-switch-thumb";
    btn.appendChild(thumb);

    let isOn = Boolean(checked);
    function setChecked(next) {
        isOn = Boolean(next);
        btn.classList.toggle("on", isOn);
        btn.setAttribute("aria-checked", isOn ? "true" : "false");
    }
    setChecked(isOn);

    btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const next = !isOn;
        setChecked(next);
        onChange?.(next);
    });
    return { element: btn, setChecked };
}

export function createProSliderControl({
    spec,
    getVal,
    setVal,
    getHint,
    historyCtrl,
    onAfterChange,
    tooltipCtrl,
}) {
    const paramSpec = PARAM_SPECS[spec.name] || { kind: "slider", min: 0, max: 1, step: 0.01, precision: 2, default: 0, unit: "" };
    const { min, max, step, unit } = paramSpec;
    const isBipolar = min < 0 && max > 0;
    const span = Math.max(max - min, 1e-6);

    const row = document.createElement("div");
    row.className = "fl-ctrl-row";
    row.setAttribute("data-param", spec.name);
    row.dataset.label = `${spec.label || spec.name} ${spec.name}`.toLowerCase();

    const top = document.createElement("div");
    top.className = "fl-ctrl-top";

    const lblWrap = document.createElement("span");
    lblWrap.className = "fl-ctrl-lbl";
    const dot = document.createElement("span");
    dot.className = "fl-mod-dot";
    const lblTxt = document.createElement("span");
    lblTxt.className = "fl-ctrl-name";
    lblTxt.textContent = spec.label || spec.name;
    const depTag = document.createElement("span");
    depTag.className = "fl-dep-tag";
    depTag.style.display = "none";
    lblWrap.append(dot, lblTxt, depTag);

    const rightWrap = document.createElement("span");
    rightWrap.className = "fl-ctrl-right";

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "fl-ctrl-reset";
    resetBtn.textContent = "↺";
    resetBtn.title = "Reset to default";
    resetBtn.setAttribute("aria-label", `Reset ${spec.label || spec.name}`);

    const valBtn = document.createElement("button");
    valBtn.type = "button";
    valBtn.className = "fl-ctrl-val";
    valBtn.title = "Click to type exact value";

    let unitEl = null;
    if (unit) {
        unitEl = document.createElement("span");
        unitEl.className = "fl-ctrl-unit";
        unitEl.textContent = unit;
    }

    rightWrap.append(resetBtn, valBtn);
    if (unitEl) rightWrap.appendChild(unitEl);
    top.append(lblWrap, rightWrap);

    const trackWrap = document.createElement("div");
    trackWrap.className = "fl-slider-wrap";

    const track = document.createElement("div");
    track.className = "fl-slider-track";
    const fill = document.createElement("div");
    fill.className = "fl-slider-fill";
    track.appendChild(fill);
    if (isBipolar) {
        const zeroTick = document.createElement("div");
        zeroTick.className = "fl-slider-zero";
        const zeroPct = ((0 - min) / span) * 100;
        zeroTick.style.left = `${zeroPct}%`;
        track.appendChild(zeroTick);
    }

    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "fl-slider";
    slider.min = String(min);
    slider.max = String(max);
    slider.step = String(step);
    slider.setAttribute("aria-label", spec.label || spec.name);
    slider.title = "Double-click to reset · Shift+Arrow for fine step";

    trackWrap.append(track, slider);

    function paintVisual(num) {
        const clamped = Math.max(min, Math.min(max, num));
        const pct = ((clamped - min) / span) * 100;
        if (isBipolar) {
            const zPct = ((0 - min) / span) * 100;
            const lo = Math.min(pct, zPct);
            const w = Math.abs(pct - zPct);
            fill.style.left = `${lo}%`;
            fill.style.width = `${w}%`;
        } else {
            fill.style.left = "0%";
            fill.style.width = `${pct}%`;
        }
        valBtn.textContent = formatParamValue(clamped, paramSpec);
        row.classList.toggle("modified", !isDefaultApprox(spec.name, clamped));
        const hint = getHint ? getHint(spec.name) : "";
        if (hint) {
            depTag.textContent = hint;
            depTag.style.display = "inline-flex";
            row.classList.add("has-dep");
        } else {
            depTag.textContent = "";
            depTag.style.display = "none";
            row.classList.remove("has-dep");
        }
    }

    function applyValue(nextVal, { commit = false, delayMs = 40 } = {}) {
        const clean = clampAndQuantize(nextVal, paramSpec);
        slider.value = String(clean);
        paintVisual(clean);
        setVal(spec.name, clean);
        if (commit) historyCtrl?.record();
        const needsFullSync = OPTICS_PRESET_FIELDS.has(spec.name) || STOCK_GRAIN_FIELDS.has(spec.name);
        onAfterChange?.({ refresh: true, delayMs, syncAll: needsFullSync });
    }

    slider.addEventListener("pointerdown", () => {
        historyCtrl?.beginTransaction();
    });
    slider.addEventListener("pointerup", () => {
        historyCtrl?.commitTransaction();
    });
    slider.addEventListener("pointercancel", () => {
        historyCtrl?.commitTransaction();
    });
    slider.addEventListener("change", () => {
        if (!historyCtrl?.commitTransaction()) historyCtrl?.record();
    });
    slider.addEventListener("input", () => {
        applyValue(Number(slider.value), { commit: false, delayMs: 40 });
    });
    slider.addEventListener("keydown", (ev) => {
        if (ev.key === "ArrowLeft" || ev.key === "ArrowRight" || ev.key === "ArrowUp" || ev.key === "ArrowDown") {
            if (ev.shiftKey && step < 1) {
                ev.preventDefault();
                const dir = (ev.key === "ArrowRight" || ev.key === "ArrowUp") ? 1 : -1;
                const fineStep = Math.max(0.001, step * 0.2);
                const cur = Number(getVal(spec.name) ?? paramSpec.default ?? 0);
                const raw = Math.max(min, Math.min(max, cur + dir * fineStep));
                const next = Number(raw.toFixed(Math.max((paramSpec.precision ?? 2) + 1, 3)));
                slider.value = String(next);
                paintVisual(next);
                setVal(spec.name, next);
                historyCtrl?.record();
                onAfterChange?.({ refresh: true, delayMs: 30, syncAll: OPTICS_PRESET_FIELDS.has(spec.name) || STOCK_GRAIN_FIELDS.has(spec.name) });
            }
        }
    });
    slider.addEventListener("dblclick", () => {
        if (!Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, spec.name)) return;
        applyValue(DEFAULT_PARAMS[spec.name], { commit: true, delayMs: 15 });
    });
    resetBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (!Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, spec.name)) return;
        applyValue(DEFAULT_PARAMS[spec.name], { commit: true, delayMs: 15 });
    });

    // Click-to-edit inline numeric readout
    valBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const inp = document.createElement("input");
        inp.type = "text";
        inp.className = "fl-ctrl-val-input";
        inp.setAttribute("aria-label", `Edit ${spec.label || spec.name}`);
        inp.value = formatParamValue(getVal(spec.name) ?? paramSpec.default, paramSpec);
        let done = false;
        const finish = (commit) => {
            if (done) return;
            done = true;
            const raw = inp.value.trim();
            inp.replaceWith(valBtn);
            if (commit && raw !== "") {
                const parsed = Number(raw);
                if (Number.isFinite(parsed)) {
                    applyValue(parsed, { commit: true, delayMs: 15 });
                }
            }
            valBtn.focus();
        };
        inp.addEventListener("keydown", (kev) => {
            kev.stopPropagation();
            if (kev.key === "Enter") {
                kev.preventDefault();
                finish(true);
            } else if (kev.key === "Escape") {
                kev.preventDefault();
                finish(false);
            }
        });
        inp.addEventListener("blur", () => finish(true));
        valBtn.replaceWith(inp);
        inp.focus();
        inp.select();
    });

    function sync() {
        const v = Number(getVal(spec.name) ?? paramSpec.default ?? 0);
        slider.value = String(v);
        paintVisual(v);
    }

    row.append(top, trackWrap);
    tooltipCtrl?.attach(row, spec.tooltip);
    return { element: row, sync, name: spec.name };
}

export function createProPickerCard({
    spec,
    getVal,
    getOptionsCount,
    getThumb,
    isGalleryOpen,
    onOpen,
    getHint,
    tooltipCtrl,
}) {
    const def = PICKER_DEFS[spec.name] || { label: spec.name, count: 0 };
    const card = document.createElement("button");
    card.type = "button";
    card.className = "fl-picker-card";
    card.setAttribute("data-param", spec.name);
    card.dataset.label = `${def.label} ${spec.name}`.toLowerCase();

    const mini = document.createElement("div");
    mini.className = "fl-picker-mini";
    const miniImg = document.createElement("img");
    miniImg.style.display = "none";
    const miniTxt = document.createElement("span");
    miniTxt.textContent = "GRID";
    mini.append(miniImg, miniTxt);

    const meta = document.createElement("div");
    meta.className = "fl-picker-meta";
    const kickerRow = document.createElement("div");
    kickerRow.className = "fl-picker-kicker";
    const kickerTxt = document.createElement("span");
    const depTag = document.createElement("span");
    depTag.className = "fl-dep-tag";
    depTag.style.display = "none";
    kickerRow.append(kickerTxt, depTag);

    const valSpan = document.createElement("div");
    valSpan.className = "fl-picker-val";
    meta.append(kickerRow, valSpan);

    const arrow = document.createElement("span");
    arrow.className = "fl-picker-arrow";
    arrow.textContent = "Grid ▾";

    card.append(mini, meta, arrow);
    card.addEventListener("click", () => onOpen(spec.name));

    function sync() {
        const dynamicCount = getOptionsCount(spec.name) ?? PARAM_SPECS[spec.name]?.options?.length ?? def.count;
        kickerTxt.textContent = `${def.label} (${dynamicCount})`;
        valSpan.textContent = String(getVal(spec.name) ?? "");
        card.classList.toggle("active", Boolean(isGalleryOpen(spec.name)));
        const tUrl = getThumb(spec.name);
        if (tUrl) {
            miniImg.src = tUrl;
            miniImg.style.display = "block";
            miniTxt.style.display = "none";
        } else {
            miniImg.style.display = "none";
            miniTxt.style.display = "block";
        }
        const hint = getHint ? getHint(spec.name) : "";
        if (hint) {
            depTag.textContent = hint;
            depTag.style.display = "inline-flex";
        } else {
            depTag.textContent = "";
            depTag.style.display = "none";
        }
    }

    tooltipCtrl?.attach(card, spec.tooltip);
    return { element: card, sync, name: spec.name };
}

export function createProSegmentedControl({
    spec,
    getVal,
    setVal,
    getHint,
    historyCtrl,
    onAfterChange,
    tooltipCtrl,
}) {
    const paramSpec = PARAM_SPECS[spec.name] || { options: [] };
    const values = paramSpec.options || [];

    const row = document.createElement("div");
    row.className = "fl-seg-row";
    row.setAttribute("data-param", spec.name);
    row.dataset.label = `${spec.label || spec.name} ${spec.name}`.toLowerCase();

    const top = document.createElement("div");
    top.className = "fl-ctrl-top";
    const lblWrap = document.createElement("span");
    lblWrap.className = "fl-ctrl-lbl";
    const lbl = document.createElement("span");
    lbl.textContent = spec.label || spec.name;
    const depTag = document.createElement("span");
    depTag.className = "fl-dep-tag";
    depTag.style.display = "none";
    lblWrap.append(lbl, depTag);
    top.appendChild(lblWrap);

    const wrap = document.createElement("div");
    wrap.className = "fl-seg-wrap";
    wrap.setAttribute("role", "radiogroup");
    wrap.setAttribute("aria-label", spec.label || spec.name);

    const btns = [];
    for (const opt of values) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "fl-seg-opt";
        b.setAttribute("role", "radio");
        b.textContent = opt;
        b.addEventListener("click", () => {
            setVal(spec.name, opt);
            historyCtrl?.record();
            sync();
            onAfterChange?.({ refresh: true, delayMs: 20, syncAll: true });
        });
        btns.push({ opt, b });
        wrap.appendChild(b);
    }

    function sync() {
        const cur = getVal(spec.name);
        for (const { opt, b } of btns) {
            const active = opt === cur;
            b.classList.toggle("active", active);
            b.setAttribute("aria-checked", active ? "true" : "false");
        }
        const hint = getHint ? getHint(spec.name) : "";
        if (hint) {
            depTag.textContent = hint;
            depTag.style.display = "inline-flex";
        } else {
            depTag.textContent = "";
            depTag.style.display = "none";
        }
    }
    sync();
    row.append(top, wrap);
    tooltipCtrl?.attach(row, spec.tooltip);
    return { element: row, sync, name: spec.name };
}

export function createProToggleChip({
    name,
    label,
    isOn,
    onToggle,
    tooltip = null,
    tooltipCtrl,
}) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "fl-chip-toggle";
    btn.setAttribute("role", "switch");
    btn.setAttribute("data-param", name);
    btn.dataset.label = `${label || name} ${name}`.toLowerCase();

    const lbl = document.createElement("span");
    lbl.textContent = label || name;
    const badge = document.createElement("span");
    badge.className = "fl-chip-state";
    btn.append(lbl, badge);

    btn.addEventListener("click", () => {
        onToggle(!Boolean(isOn()));
    });

    function sync() {
        const on = Boolean(isOn());
        btn.classList.toggle("on", on);
        btn.setAttribute("aria-checked", on ? "true" : "false");
        badge.textContent = on ? "ON" : "OFF";
    }
    sync();
    tooltipCtrl?.attach(btn, tooltip);
    return { element: btn, sync, name };
}

export function createProSeedControl({ spec, getVal, setVal, historyCtrl, onAfterChange, tooltipCtrl }) {
    const row = document.createElement("div");
    row.className = "fl-ctrl-row";
    row.setAttribute("data-param", spec.name);
    row.dataset.label = `${spec.label || spec.name} seed prng`.toLowerCase();

    const wrap = document.createElement("div");
    wrap.className = "fl-seed-wrap";
    const lbl = document.createElement("span");
    lbl.textContent = spec.label || "Seed";
    lbl.className = "fl-seed-lbl";

    const inp = document.createElement("input");
    inp.type = "number";
    inp.className = "fl-seed-input";
    inp.min = "0";
    inp.max = String(0x7FFFFFFF);
    inp.setAttribute("aria-label", "Random seed");

    const randBtn = document.createElement("button");
    randBtn.type = "button";
    randBtn.className = "fl-btn fl-seed-rand";
    randBtn.textContent = "Rand";

    inp.addEventListener("change", () => {
        const nv = Math.max(0, Math.min(0x7FFFFFFF, Math.round(Number(inp.value) || 0)));
        inp.value = String(nv);
        setVal(spec.name, nv);
        historyCtrl?.record();
        onAfterChange?.({ refresh: true, delayMs: 25, syncAll: false });
    });
    randBtn.addEventListener("click", () => {
        const nv = Math.floor(Math.random() * 0x7FFFFFFF);
        inp.value = String(nv);
        setVal(spec.name, nv);
        historyCtrl?.record();
        onAfterChange?.({ refresh: true, delayMs: 20, syncAll: false });
    });

    function sync() {
        inp.value = String(getVal(spec.name) ?? 12345);
    }
    sync();
    wrap.append(lbl, inp, randBtn);
    row.appendChild(wrap);
    tooltipCtrl?.attach(row, spec.tooltip);
    return { element: row, sync, name: spec.name };
}
