import { getApi } from "./runtime.js";
import { DEFAULT_PARAMS, DEFAULT_TEMPLATE_IMAGE_URL, OPTICS_PRESET_FIELDS, PICKER_DEFS, STOCK_GRAIN_FIELDS, STOCK_GRAIN_PRESETS, STUDIO_COLUMNS } from "./constants.js";
import { createGalleryController, createSegmentedEnumControl } from "./studio_gallery.js";
import { ensureStudioStyles } from "./studio_styles.js";
import { PARAM_TOOLTIPS, createStudioTooltipController } from "./tooltips.js";

function isDefaultApprox(name, val) {
    if (!Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, name)) return true;
    const def = DEFAULT_PARAMS[name];
    if (typeof val === "number" && typeof def === "number") return Math.abs(val - def) < 1e-4;
    return val === def;
}

export function openFullscreenStudio(node, state, actions) {
    ensureStudioStyles();
    const existing = document.getElementById("filmlab-fullscreen-studio");
    if (existing) {
        existing._closeStudio?.();
        existing.remove();
    }

    const overlay = document.createElement("div");
    overlay.id = "filmlab-fullscreen-studio";

    const getWidget = (name) => node.widgets?.find((w) => w?.name === name);
    const getVal = (name) => {
        const w = getWidget(name);
        if (w) return w.value;
        const vw = node.properties?.filmlabVirtualWidgets;
        if (vw && Object.prototype.hasOwnProperty.call(vw, name)) return vw[name];
        return DEFAULT_PARAMS[name];
    };

    // --- 1. Top Studio Bar ---
    const topBar = document.createElement("div");
    topBar.className = "fl-topbar";

    const topLeft = document.createElement("div");
    topLeft.className = "fl-topbar-left";

    const brand = document.createElement("span");
    brand.className = "fl-brand";
    brand.textContent = "FilmLab Studio";

    const inPill = document.createElement("button");
    inPill.type = "button";
    inPill.className = "fl-space-pill";
    const inK = document.createElement("span");
    inK.className = "fl-k";
    inK.textContent = "IN";
    const inVal = document.createElement("span");
    inPill.append(inK, inVal);

    const outPill = document.createElement("button");
    outPill.type = "button";
    outPill.className = "fl-space-pill";
    const outK = document.createElement("span");
    outK.className = "fl-k";
    outK.textContent = "OUT";
    const outVal = document.createElement("span");
    outPill.append(outK, outVal);

    const dimsEl = document.createElement("span");
    dimsEl.className = "fl-dims";

    topLeft.append(brand, inPill, outPill, dimsEl);

    const topRight = document.createElement("div");
    topRight.className = "fl-topbar-right";

    const fsModeBtn = document.createElement("button");
    fsModeBtn.type = "button";
    fsModeBtn.className = "fl-btn";
    fsModeBtn.title = "Toggle Fit / 1:1 Crop (Z)";

    const fsBypassBtn = document.createElement("button");
    fsBypassBtn.type = "button";
    fsBypassBtn.className = "fl-btn";
    fsBypassBtn.title = "Toggle Film / Raw bypass (Hold Space)";

    const advSeg = document.createElement("div");
    advSeg.className = "fl-seg";
    const basicModeBtn = document.createElement("button");
    basicModeBtn.type = "button";
    basicModeBtn.className = "fl-seg-btn active";
    basicModeBtn.textContent = "Basic";
    const advModeBtn = document.createElement("button");
    advModeBtn.type = "button";
    advModeBtn.className = "fl-seg-btn adv";
    advModeBtn.textContent = "Advanced";
    advSeg.append(basicModeBtn, advModeBtn);

    const fsResetBtn = document.createElement("button");
    fsResetBtn.type = "button";
    fsResetBtn.className = "fl-btn";
    fsResetBtn.textContent = "Reset";

    const fsCloseBtn = document.createElement("button");
    fsCloseBtn.type = "button";
    fsCloseBtn.className = "fl-btn accent";
    fsCloseBtn.textContent = "Done (Esc)";

    topRight.append(fsModeBtn, fsBypassBtn, advSeg, fsResetBtn, fsCloseBtn);
    topBar.append(topLeft, topRight);

    // --- 2. Upper Stage (Canvas + Gallery Overlay) ---
    const stage = document.createElement("div");
    stage.className = "fl-stage";

    const fsImg = document.createElement("img");
    fsImg.className = "fl-stage-img";
    fsImg.draggable = false;

    const fsDefaultImg = document.createElement("img");
    fsDefaultImg.className = "fl-stage-default-img";
    fsDefaultImg.alt = "Default template preview";
    fsDefaultImg.draggable = false;
    let defaultImgAvailable = true;
    let defaultImgDataUrl = null;
    let prevWasDefaultPreview = false;
    let activeBlobIsDefault = false;
    fsDefaultImg.addEventListener("load", () => {
        try {
            const c = document.createElement("canvas");
            c.width = fsDefaultImg.naturalWidth;
            c.height = fsDefaultImg.naturalHeight;
            if (c.width > 0 && c.height > 0) {
                c.getContext("2d").drawImage(fsDefaultImg, 0, 0);
                defaultImgDataUrl = c.toDataURL("image/png");
            }
        } catch (_) {
            defaultImgDataUrl = null;
        }
        if (closed) return;
        syncHeader();
        if (!actions.getActiveSource() && defaultImgDataUrl) {
            renderFsPreview().then(() => {
                setTimeout(async () => {
                    for (const f of ["film_stock", "readout_mode", "optics_preset"]) {
                        if (closed || actions.getActiveSource()) break;
                        await galleryCtrl.hydrateSelectedThumb(f);
                    }
                }, 120);
            });
        }
    });
    fsDefaultImg.addEventListener("error", () => {
        defaultImgAvailable = false;
        defaultImgDataUrl = null;
        fsDefaultImg.style.display = "none";
        syncHeader();
    });
    fsDefaultImg.src = DEFAULT_TEMPLATE_IMAGE_URL;

    const fsDefaultBadge = document.createElement("div");
    fsDefaultBadge.className = "fl-stage-default-badge";
    fsDefaultBadge.textContent = "Default ComfyUI template preview · Click Fetch to load your frame";

    const fsFetchingOverlay = document.createElement("div");
    fsFetchingOverlay.className = "fl-stage-fetching";
    const fsFetchingPill = document.createElement("div");
    fsFetchingPill.className = "fl-fetching-pill";
    const fsSpinner = document.createElement("span");
    fsSpinner.className = "fl-spinner";
    fsSpinner.setAttribute("aria-hidden", "true");
    const fsFetchingLabel = document.createElement("span");
    fsFetchingLabel.textContent = "Fetching...";
    fsFetchingPill.append(fsSpinner, fsFetchingLabel);
    fsFetchingOverlay.appendChild(fsFetchingPill);

    const fsEmpty = document.createElement("div");
    fsEmpty.className = "fl-stage-empty";
    const fsEmptyMsg = document.createElement("div");
    fsEmptyMsg.textContent = "Connect an image/video source or click Fetch Frame inside the viewport.";
    const fsEmptyBtn = document.createElement("button");
    fsEmptyBtn.type = "button";
    fsEmptyBtn.className = "fl-stage-empty-btn";
    fsEmptyBtn.textContent = "Fetch Frame";
    fsEmptyBtn.title = "Refresh upstream image (Shift+Click runs upstream nodes)";
    fsEmpty.append(fsEmptyMsg, fsEmptyBtn);

    const fsFetchBtn = document.createElement("button");
    fsFetchBtn.type = "button";
    fsFetchBtn.className = "fl-stage-fetch";
    const fsFetchSpinner = document.createElement("span");
    fsFetchSpinner.className = "fl-spinner fl-spinner-sm";
    fsFetchSpinner.setAttribute("aria-hidden", "true");
    fsFetchSpinner.style.display = "none";
    const fsFetchText = document.createElement("span");
    fsFetchText.textContent = "Fetch";
    fsFetchBtn.append(fsFetchSpinner, fsFetchText);
    fsFetchBtn.title = "Refresh upstream image inside viewport (Shift+Click runs upstream nodes)";

    const stageHint = document.createElement("div");
    stageHint.className = "fl-stage-hint";
    stageHint.textContent = "Click image for 1:1 Crop · Drag in 1:1 to pan · Hold Space for Raw";

    const galleryEl = document.createElement("div");
    galleryEl.className = "fl-gallery";

    stage.append(fsDefaultImg, fsEmpty, fsImg, fsDefaultBadge, fsFetchingOverlay, fsFetchBtn, stageHint, galleryEl);

    // --- 3. Resizable Splitter ---
    const splitter = document.createElement("div");
    splitter.className = "fl-splitter";
    splitter.title = "Drag to resize grading deck";

    // --- 4. Lower 4-Column Horizontal Deck ---
    const deck = document.createElement("div");
    deck.className = "fl-deck";

    const initialDeckH = Math.max(264, Math.min(320, Math.round(window.innerHeight * 0.30)));
    let deckHeight = initialDeckH;
    deck.style.height = `${deckHeight}px`;

    overlay.append(topBar, stage, splitter, deck);
    document.body.appendChild(overlay);

    let closed = false;
    let fsBlobUrl = null;
    let fsAbort = null;
    let fsTimer = null;
    let globalAdv = false;
    const colAdvOpen = new Set();
    const pickerThumbs = new Map();
    const controlSyncers = [];
    const columnSyncers = [];
    const tooltipCtrl = createStudioTooltipController(overlay);

    tooltipCtrl.attach(inPill, PARAM_TOOLTIPS.input_space);
    tooltipCtrl.attach(outPill, PARAM_TOOLTIPS.output_space);
    tooltipCtrl.attach(fsModeBtn, PARAM_TOOLTIPS.mode_toggle);
    tooltipCtrl.attach(fsBypassBtn, PARAM_TOOLTIPS.bypass_toggle);
    tooltipCtrl.attach(advSeg, PARAM_TOOLTIPS.adv_toggle);
    tooltipCtrl.attach(fsResetBtn, PARAM_TOOLTIPS.reset_btn);
    tooltipCtrl.attach(fsFetchBtn, PARAM_TOOLTIPS.fetch_btn);
    tooltipCtrl.attach(fsEmptyBtn, PARAM_TOOLTIPS.fetch_btn);

    function resolvePreviewTarget() {
        const realSrc = actions.getActiveSource();
        if (realSrc) return { source: realSrc, isDefault: false };
        if (defaultImgDataUrl) return { source: { data_url: defaultImgDataUrl }, isDefault: true };
        return { source: null, isDefault: false };
    }

    function getGallerySource() {
        return resolvePreviewTarget().source;
    }

    function buildEffectivePreviewParams(source) {
        const params = actions.buildPreviewParams(source);
        const isDefault = Boolean(defaultImgDataUrl && source?.data_url === defaultImgDataUrl);
        if (isDefault && params.input_space && params.input_space !== "sRGB" && params.input_space !== "Auto (Detect)") {
            return { ...params, input_space: "sRGB" };
        }
        return params;
    }

    const galleryCtrl = createGalleryController({
        containerEl: galleryEl,
        getActiveSource: getGallerySource,
        buildPreviewParams: buildEffectivePreviewParams,
        getWidgetValue: getVal,
        tooltipCtrl,
        onPresetsReloaded: (presets) => {
            if (!Array.isArray(presets) || !presets.length) return;
            const sw = getWidget("film_stock");
            const names = presets.map((p) => p.name).filter(Boolean);
            if (sw && sw.options && names.length) {
                sw.options.values = names;
            }
            for (const p of presets) {
                if (p?.name && typeof p.grain_radius === "number") {
                    STOCK_GRAIN_PRESETS[p.name] = {
                        grain_radius: p.grain_radius,
                        grain_strength: p.grain_strength,
                        grain_dev: p.grain_dev,
                    };
                }
            }
            if (PICKER_DEFS.film_stock && names.length) {
                PICKER_DEFS.film_stock.count = names.length;
            }
            syncAllControls();
        },
        onSelectValue: (field, value, thumbUrl) => {
            if (thumbUrl) pickerThumbs.set(field, thumbUrl);
            actions.setWidgetValue(field, value);
            syncAllControls();
            scheduleFsRefresh(15);
        },
        onThumbResolved: (field, thumbUrl) => {
            if (thumbUrl) {
                pickerThumbs.set(field, thumbUrl);
                syncAllControls();
            }
        },
        onClose: () => syncHeader(),
    });

    function setDeckHeight(nextH) {
        const maxH = Math.max(240, Math.round(window.innerHeight * 0.65));
        deckHeight = Math.max(196, Math.min(maxH, Math.round(nextH)));
        deck.style.height = `${deckHeight}px`;
    }

    function syncHeader() {
        fsModeBtn.textContent = state.mode === "crop" ? "1:1 CROP" : "FIT";
        fsModeBtn.className = state.mode === "crop" ? "fl-btn crop" : "fl-btn";
        fsImg.style.objectFit = state.mode === "crop" ? "none" : "contain";
        fsImg.style.cursor = state.mode === "crop" ? "grab" : "zoom-in";

        fsBypassBtn.textContent = state.bypass ? "Raw" : "Film";
        fsBypassBtn.className = state.bypass ? "fl-btn warn" : "fl-btn";

        const inSp = String(getVal("input_space") || "Auto (Detect)");
        const outSp = String(getVal("output_space") || "sRGB");
        inVal.textContent = inSp;
        outVal.textContent = outSp;
        const nonSrgbOut = outSp && outSp !== "sRGB";
        outPill.classList.toggle("warn", Boolean(nonSrgbOut));

        const gField = galleryCtrl.getActiveField();
        inPill.classList.toggle("active", gField === "input_space");
        outPill.classList.toggle("active", gField === "output_space");

        const dims = activeBlobIsDefault
            ? "Template preview"
            : state.origWidth && state.origHeight
              ? `${state.origWidth}×${state.origHeight}`
              : "No media";
        dimsEl.textContent = dims;

        basicModeBtn.classList.toggle("active", !globalAdv);
        advModeBtn.classList.toggle("active", globalAdv);
        const fetching = Boolean(state.fetchingUpstream);
        const hasRenderedImg = Boolean(fsBlobUrl) && fsImg.style.display !== "none";
        const showRawDefaultImg = !hasRenderedImg && defaultImgAvailable;
        const showDefaultBadge = (showRawDefaultImg || (hasRenderedImg && activeBlobIsDefault)) && !fetching && !galleryCtrl.isOpen();

        fsDefaultImg.style.display = showRawDefaultImg ? "block" : "none";
        fsDefaultImg.classList.toggle("dimmed", fetching);
        fsDefaultBadge.classList.toggle("visible", showDefaultBadge);
        fsFetchingOverlay.classList.toggle("visible", fetching && !galleryCtrl.isOpen());

        if (showRawDefaultImg || hasRenderedImg) {
            fsEmpty.style.display = "none";
        } else {
            fsEmpty.style.display = fetching ? "none" : "flex";
        }

        fsFetchText.textContent = fetching ? "Fetching..." : "Fetch";
        fsFetchSpinner.style.display = fetching ? "inline-block" : "none";
        fsFetchBtn.disabled = fetching;
        fsFetchBtn.style.display = galleryCtrl.isOpen() || (!hasRenderedImg && !showRawDefaultImg) ? "none" : "inline-flex";
        fsEmptyBtn.textContent = fetching ? "Fetching..." : "Fetch Frame";
        fsEmptyBtn.disabled = fetching;
    }

    function syncAllControls() {
        for (const fn of controlSyncers) fn();
        for (const fn of columnSyncers) fn();
        syncHeader();
    }

    function buildControlRow(spec) {
        if (spec.kind === "picker") {
            const def = PICKER_DEFS[spec.name] || { label: spec.name, count: 0 };
            const card = document.createElement("button");
            card.type = "button";
            card.className = "fl-picker-card";

            const mini = document.createElement("div");
            mini.className = "fl-picker-mini";
            const miniImg = document.createElement("img");
            miniImg.style.display = "none";
            const miniTxt = document.createElement("span");
            miniTxt.textContent = "GRID";
            mini.append(miniImg, miniTxt);

            const meta = document.createElement("div");
            meta.className = "fl-picker-meta";
            const kicker = document.createElement("div");
            kicker.className = "fl-picker-kicker";
            kicker.textContent = `${def.label} (${def.count})`;
            const valSpan = document.createElement("div");
            valSpan.className = "fl-picker-val";
            meta.append(kicker, valSpan);

            const arrow = document.createElement("span");
            arrow.className = "fl-picker-arrow";
            arrow.textContent = "Grid ▾";

            card.append(mini, meta, arrow);
            card.addEventListener("click", () => {
                galleryCtrl.open(spec.name);
                syncAllControls();
            });

            controlSyncers.push(() => {
                const dynamicCount = getWidget(spec.name)?.options?.values?.length ?? def.count;
                kicker.textContent = `${def.label} (${dynamicCount})`;
                valSpan.textContent = String(getVal(spec.name) ?? "");
                const isOpen = galleryCtrl.getActiveField() === spec.name;
                card.classList.toggle("active", isOpen);
                const tUrl = pickerThumbs.get(spec.name);
                if (tUrl) {
                    miniImg.src = tUrl;
                    miniImg.style.display = "block";
                    miniTxt.style.display = "none";
                } else {
                    miniImg.style.display = "none";
                    miniTxt.style.display = "block";
                }
            });
            tooltipCtrl.attach(card, PARAM_TOOLTIPS[spec.name]);
            return card;
        }

        if (spec.kind === "match_stock_grain") {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "fl-chip-toggle";
            const lbl = document.createElement("span");
            lbl.textContent = "Match Stock Grain (ISO)";
            const badge = document.createElement("span");
            badge.style.cssText = "font-size:10px;font-weight:700;";
            btn.append(lbl, badge);
            btn.addEventListener("click", () => {
                const next = !actions.getMatchStockGrain();
                actions.setMatchStockGrain(next);
                syncAllControls();
                scheduleFsRefresh(20);
            });
            controlSyncers.push(() => {
                const on = actions.getMatchStockGrain();
                btn.classList.toggle("on", on);
                badge.textContent = on ? "ON" : "OFF";
            });
            tooltipCtrl.attach(btn, PARAM_TOOLTIPS._match_stock_grain);
            return btn;
        }

        if (spec.kind === "bool") {
            const w = getWidget(spec.name);
            if (!w) return null;
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "fl-chip-toggle";
            const lbl = document.createElement("span");
            lbl.textContent = spec.label || w.label || spec.name;
            const badge = document.createElement("span");
            badge.style.cssText = "font-size:10px;font-weight:700;";
            btn.append(lbl, badge);
            btn.addEventListener("click", () => {
                actions.setWidgetValue(w.name, !Boolean(w.value));
                syncAllControls();
                scheduleFsRefresh(20);
            });
            controlSyncers.push(() => {
                const on = Boolean(w.value);
                btn.classList.toggle("on", on);
                badge.textContent = on ? "ON" : "OFF";
            });
            tooltipCtrl.attach(btn, PARAM_TOOLTIPS[spec.name]);
            return btn;
        }

        const w = getWidget(spec.name);
        if (!w) return null;

        if (spec.kind === "segmented") {
            const values = w.options?.values || [];
            const ctrl = createSegmentedEnumControl({
                name: w.name,
                label: spec.label || w.label || w.name,
                values,
                getValue: () => w.value,
                onChange: (opt) => {
                    actions.setWidgetValue(w.name, opt);
                    syncAllControls();
                    scheduleFsRefresh(20);
                },
            });
            controlSyncers.push(ctrl.sync);
            tooltipCtrl.attach(ctrl.element, PARAM_TOOLTIPS[w.name]);
            return ctrl.element;
        }

        if (spec.kind === "seed") {
            const row = document.createElement("div");
            row.className = "fl-ctrl-row";
            const wrap = document.createElement("div");
            wrap.className = "fl-seed-wrap";
            const lbl = document.createElement("span");
            lbl.textContent = "Seed";
            lbl.style.cssText = "font-size:10.5px;color:#b8bdd0;";
            const inp = document.createElement("input");
            inp.type = "number";
            inp.className = "fl-seed-input";
            inp.min = "0";
            inp.max = String(0x7FFFFFFF);
            const randBtn = document.createElement("button");
            randBtn.type = "button";
            randBtn.className = "fl-btn";
            randBtn.textContent = "Rand";
            randBtn.style.padding = "3px 8px";
            inp.addEventListener("change", () => {
                const nv = Math.max(0, Math.min(0x7FFFFFFF, Math.round(Number(inp.value) || 0)));
                inp.value = String(nv);
                actions.setWidgetValue(w.name, nv);
                scheduleFsRefresh(25);
            });
            randBtn.addEventListener("click", () => {
                const nv = Math.floor(Math.random() * 0x7FFFFFFF);
                inp.value = String(nv);
                actions.setWidgetValue(w.name, nv);
                scheduleFsRefresh(20);
            });
            controlSyncers.push(() => {
                inp.value = String(w.value ?? 12345);
            });
            wrap.append(lbl, inp, randBtn);
            row.appendChild(wrap);
            tooltipCtrl.attach(row, PARAM_TOOLTIPS[w.name]);
            return row;
        }

        // Standard calibrated slider with double-click reset & modified indicator dot
        const min = w.options?.min ?? -10;
        const max = w.options?.max ?? 10;
        const step = w.options?.step2 ?? w.options?.step ?? (Number.isInteger(min) && Number.isInteger(max) && max > 20 ? 1 : 0.01);
        const fmt = (v) => (step >= 1 ? String(Math.round(v)) : Number(v).toFixed(2));

        const row = document.createElement("div");
        row.className = "fl-ctrl-row";
        const top = document.createElement("div");
        top.className = "fl-ctrl-top";
        const lblWrap = document.createElement("span");
        lblWrap.className = "fl-ctrl-lbl";
        const dot = document.createElement("span");
        dot.className = "fl-mod-dot";
        const lblTxt = document.createElement("span");
        lblTxt.textContent = spec.label || w.label || w.name;
        lblWrap.append(dot, lblTxt);

        const valEl = document.createElement("span");
        valEl.className = "fl-ctrl-val";
        top.append(lblWrap, valEl);

        const slider = document.createElement("input");
        slider.type = "range";
        slider.className = "fl-slider";
        slider.min = String(min);
        slider.max = String(max);
        slider.step = String(step >= 1 ? step : Math.min(step, 0.01));
        slider.title = "Double-click to reset to default";

        slider.addEventListener("input", () => {
            const nv = Number(slider.value);
            valEl.textContent = fmt(nv);
            row.classList.toggle("modified", !isDefaultApprox(w.name, nv));
            actions.setWidgetValue(w.name, nv);
            if (OPTICS_PRESET_FIELDS.has(w.name) || STOCK_GRAIN_FIELDS.has(w.name)) {
                syncAllControls();
            }
            scheduleFsRefresh(45);
        });
        slider.addEventListener("dblclick", () => {
            if (!Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, w.name)) return;
            const dv = DEFAULT_PARAMS[w.name];
            actions.setWidgetValue(w.name, dv);
            syncAllControls();
            scheduleFsRefresh(15);
        });

        controlSyncers.push(() => {
            const v = Number(w.value ?? 0);
            slider.value = String(v);
            valEl.textContent = fmt(v);
            row.classList.toggle("modified", !isDefaultApprox(w.name, v));
        });

        row.append(top, slider);
        tooltipCtrl.attach(row, PARAM_TOOLTIPS[w.name]);
        return row;
    }

    function buildDeckColumns() {
        deck.textContent = "";
        for (const colDef of STUDIO_COLUMNS) {
            const colEl = document.createElement("div");
            colEl.className = "fl-col";

            const hdr = document.createElement("div");
            hdr.className = "fl-col-hdr";
            const titleEl = document.createElement("span");
            titleEl.className = "fl-col-title";
            titleEl.textContent = colDef.title;

            const hdrRight = document.createElement("div");
            hdrRight.className = "fl-col-hdr-right";

            const advBtn = document.createElement("button");
            advBtn.type = "button";
            advBtn.className = "fl-adv-col-btn";
            advBtn.textContent = "Lab / Adv";
            advBtn.addEventListener("click", () => {
                if (colAdvOpen.has(colDef.id)) colAdvOpen.delete(colDef.id);
                else colAdvOpen.add(colDef.id);
                if (colAdvOpen.has(colDef.id) && deckHeight < 340) {
                    setDeckHeight(Math.min(430, Math.round(window.innerHeight * 0.46)));
                }
                syncAllControls();
            });
            hdrRight.appendChild(advBtn);

            if (colDef.toggle) {
                const chk = document.createElement("input");
                chk.type = "checkbox";
                chk.style.cssText = "width:15px;height:15px;accent-color:#4d89bf;cursor:pointer;";
                chk.addEventListener("change", () => {
                    actions.setWidgetValue(colDef.toggle, chk.checked);
                    syncAllControls();
                    scheduleFsRefresh(15);
                });
                hdrRight.appendChild(chk);
                columnSyncers.push(() => {
                    chk.checked = Boolean(getVal(colDef.toggle));
                });
                tooltipCtrl.attach(chk, PARAM_TOOLTIPS[colDef.toggle]);
            }
            tooltipCtrl.attach(advBtn, PARAM_TOOLTIPS.adv_toggle);
            hdr.append(titleEl, hdrRight);

            const scroll = document.createElement("div");
            scroll.className = "fl-col-scroll";
            scroll.addEventListener("scroll", () => tooltipCtrl.hide(), { passive: true });

            for (const spec of colDef.basic) {
                const el = buildControlRow(spec);
                if (el) scroll.appendChild(el);
            }

            const advDrawer = document.createElement("div");
            advDrawer.className = "fl-adv-drawer";
            const advBanner = document.createElement("div");
            advBanner.className = "fl-adv-banner";
            const bLeft = document.createElement("span");
            bLeft.textContent = "LAB / ADVANCED";
            const bRight = document.createElement("span");
            bRight.textContent = `${colDef.advanced.length} params`;
            bRight.style.opacity = "0.75";
            advBanner.append(bLeft, bRight);
            advDrawer.appendChild(advBanner);

            for (const spec of colDef.advanced) {
                const el = buildControlRow(spec);
                if (el) advDrawer.appendChild(el);
            }
            scroll.appendChild(advDrawer);

            columnSyncers.push(() => {
                const isEnabled = colDef.toggle ? Boolean(getVal(colDef.toggle)) : true;
                const isDimmed = !isEnabled || (colDef.dimWith ? !Boolean(getVal(colDef.dimWith)) : false);
                colEl.classList.toggle("dimmed", isDimmed);
                scroll.classList.toggle("off", colDef.toggle ? !isEnabled : false);

                const isAdv = globalAdv || colAdvOpen.has(colDef.id);
                advBtn.classList.toggle("open", isAdv);
                advDrawer.classList.toggle("open", isAdv);
            });

            colEl.append(hdr, scroll);
            deck.appendChild(colEl);
        }
    }

    async function renderFsPreview(retryOnExpired = true) {
        if (closed) return;
        const { source, isDefault } = resolvePreviewTarget();
        if (!source) {
            fsImg.style.display = "none";
            if (!defaultImgAvailable) {
                fsEmptyMsg.textContent = "Connect an image/video source or click Fetch Frame inside the viewport.";
                fsEmpty.style.display = "flex";
            } else {
                fsEmpty.style.display = "none";
            }
            stageHint.style.display = "none";
            syncHeader();
            return;
        }
        if (fsAbort) fsAbort.abort();
        const controller = new AbortController();
        fsAbort = controller;
        const rect = stage.getBoundingClientRect();
        const fitSize = Math.min(1600, Math.max(768, Math.round(Math.max(rect.width || 1024, rect.height || 600))));
        const cropSize = Math.min(960, Math.max(420, Math.round(Math.min(rect.width || 800, rect.height || 600))));
        const params = buildEffectivePreviewParams(source);
        try {
            const resp = await getApi().fetchApi("/filmlab/preview", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    node_class: node.comfyClass || node.type,
                    params,
                    source,
                    mode: state.mode,
                    cx: state.cx,
                    cy: state.cy,
                    crop_size: cropSize,
                    max_fit_size: fitSize,
                    bypass: state.bypass,
                }),
                signal: controller.signal,
            });
            if (closed || controller.signal.aborted) return;
            if (!resp.ok) {
                let errMsg = `HTTP ${resp.status}`;
                try {
                    const errJson = await resp.json();
                    if (errJson?.error) errMsg = String(errJson.error);
                } catch (parseErr) {
                    if (parseErr?.name === "AbortError") throw parseErr;
                }
                if (closed || controller.signal.aborted) return;
                if (source?.cache_id && retryOnExpired && errMsg.toLowerCase().includes("expired")) {
                    actions.clearInputCache?.();
                    return renderFsPreview(false);
                }
                if (!fsBlobUrl) {
                    fsImg.style.display = "none";
                    fsEmptyMsg.textContent = `Preview unavailable (${errMsg}) — click Fetch Frame to capture upstream frame.`;
                    fsEmpty.style.display = defaultImgAvailable ? "none" : "flex";
                    stageHint.style.display = "none";
                }
                syncHeader();
                return;
            }
            const ow = Number(resp.headers.get("X-FilmLab-Orig-Width") || 0);
            const oh = Number(resp.headers.get("X-FilmLab-Orig-Height") || 0);
            if (!isDefault && ow > 0 && oh > 0) {
                state.origWidth = ow;
                state.origHeight = oh;
            }
            const blob = await resp.blob();
            if (closed || controller.signal.aborted) return;
            const url = URL.createObjectURL(blob);
            if (fsBlobUrl) URL.revokeObjectURL(fsBlobUrl);
            fsBlobUrl = url;
            activeBlobIsDefault = isDefault;
            if (!isDefault && prevWasDefaultPreview) {
                pickerThumbs.clear();
                setTimeout(async () => {
                    for (const f of ["film_stock", "readout_mode", "optics_preset"]) {
                        if (closed) break;
                        await galleryCtrl.hydrateSelectedThumb(f);
                    }
                }, 80);
            }
            prevWasDefaultPreview = isDefault;
            fsImg.src = url;
            fsImg.style.display = "block";
            fsEmpty.style.display = "none";
            stageHint.style.display = isDefault ? "none" : "block";
            syncHeader();
        } catch (err) {
            if (err?.name !== "AbortError") syncHeader();
        }
    }

    function scheduleFsRefresh(ms = 45) {
        if (closed) return;
        if (fsTimer) clearTimeout(fsTimer);
        fsTimer = setTimeout(() => {
            fsTimer = null;
            renderFsPreview();
        }, ms);
    }

    // Splitter drag
    let cleanupSplitDrag = null;
    splitter.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        cleanupSplitDrag?.();
        const startY = ev.clientY;
        const startH = deckHeight;
        splitter.setPointerCapture?.(ev.pointerId);
        const onMove = (mv) => setDeckHeight(startH + (startY - mv.clientY));
        const onUp = () => {
            cleanupSplitDrag?.();
        };
        cleanupSplitDrag = () => {
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
            window.removeEventListener("pointercancel", onUp);
            cleanupSplitDrag = null;
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
        window.addEventListener("pointercancel", onUp);
    });

    // Canvas click-to-zoom & drag-pan in 1:1 mode
    let panDragging = false;
    let panDragged = false;
    let panStartX = 0;
    let panStartY = 0;
    let panStartCx = 0.5;
    let panStartCy = 0.5;

    fsImg.addEventListener("pointerdown", (ev) => {
        if (state.mode !== "crop") return;
        panDragging = true;
        panDragged = false;
        panStartX = ev.clientX;
        panStartY = ev.clientY;
        panStartCx = state.cx;
        panStartCy = state.cy;
        fsImg.style.cursor = "grabbing";
        fsImg.setPointerCapture?.(ev.pointerId);
    });
    fsImg.addEventListener("pointermove", (ev) => {
        const refW = state.origWidth || fsImg.naturalWidth || fsDefaultImg.naturalWidth;
        const refH = state.origHeight || fsImg.naturalHeight || fsDefaultImg.naturalHeight;
        if (!panDragging || state.mode !== "crop" || !refW || !refH) return;
        const dx = ev.clientX - panStartX;
        const dy = ev.clientY - panStartY;
        if (Math.abs(dx) > 3 || Math.abs(dy) > 3) panDragged = true;
        state.cx = Math.max(0, Math.min(1, panStartCx - dx / Math.max(refW, 1)));
        state.cy = Math.max(0, Math.min(1, panStartCy - dy / Math.max(refH, 1)));
    });
    fsImg.addEventListener("pointerup", () => {
        if (!panDragging) return;
        panDragging = false;
        fsImg.style.cursor = state.mode === "crop" ? "grab" : "zoom-in";
        if (panDragged) scheduleFsRefresh(10);
    });
    fsImg.addEventListener("click", (ev) => {
        if (panDragged) {
            panDragged = false;
            return;
        }
        if (!fsImg.naturalWidth) return;
        if (state.mode === "fit") {
            const { cx, cy } = actions.computeClickNorm(fsImg, ev.clientX, ev.clientY);
            state.mode = "crop";
            state.cx = cx;
            state.cy = cy;
        } else {
            state.mode = "fit";
        }
        syncHeader();
        renderFsPreview();
    });

    // Top bar interactions
    inPill.addEventListener("click", () => {
        galleryCtrl.open("input_space");
        syncAllControls();
    });
    outPill.addEventListener("click", () => {
        galleryCtrl.open("output_space");
        syncAllControls();
    });
    fsModeBtn.addEventListener("click", () => {
        state.mode = state.mode === "crop" ? "fit" : "crop";
        syncHeader();
        renderFsPreview();
    });
    fsBypassBtn.addEventListener("click", () => {
        state.bypass = !state.bypass;
        syncHeader();
        renderFsPreview();
    });
    const triggerViewportFetch = async (ev) => {
        ev.stopPropagation();
        pickerThumbs.clear();
        const didQueue = await actions.fetchUpstream(Boolean(ev.shiftKey));
        syncAllControls();
        if (!didQueue && !state.fetchingUpstream) {
            renderFsPreview();
        }
    };
    fsFetchBtn.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    fsFetchBtn.addEventListener("click", triggerViewportFetch);
    fsEmptyBtn.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    fsEmptyBtn.addEventListener("click", triggerViewportFetch);
    const setGlobalAdvanced = (adv) => {
        globalAdv = adv;
        if (adv && deckHeight < 380) {
            setDeckHeight(Math.min(440, Math.round(window.innerHeight * 0.47)));
        } else if (!adv && colAdvOpen.size === 0) {
            setDeckHeight(initialDeckH);
        }
        syncAllControls();
    };
    basicModeBtn.addEventListener("click", () => setGlobalAdvanced(false));
    advModeBtn.addEventListener("click", () => setGlobalAdvanced(true));
    fsResetBtn.addEventListener("click", () => {
        actions.resetDefaults();
        syncAllControls();
        renderFsPreview();
    });

    function closeStudio() {
        if (closed) return;
        closed = true;
        cleanupSplitDrag?.();
        window.removeEventListener("keydown", onKeyDown);
        window.removeEventListener("keyup", onKeyUp);
        if (fsAbort) fsAbort.abort();
        if (fsTimer) clearTimeout(fsTimer);
        if (fsBlobUrl) URL.revokeObjectURL(fsBlobUrl);
        galleryCtrl.destroy();
        tooltipCtrl.destroy();
        state._closeStudio = null;
        state._onExternalRefresh = null;
        state._onSyncHeader = null;
        overlay.remove();
    }

    let spaceHeld = false;
    let bypassBeforeSpace = false;
    function isTypingTarget(target) {
        const tag = target?.tagName;
        return tag === "INPUT" || tag === "TEXTAREA" || Boolean(target?.isContentEditable);
    }
    function onKeyDown(ev) {
        if (ev.key === "Escape") {
            tooltipCtrl.hide();
            if (galleryCtrl.isOpen()) {
                galleryCtrl.close();
                syncAllControls();
            } else {
                closeStudio();
            }
            return;
        }
        if (isTypingTarget(ev.target)) return;
        if (ev.code === "Space" && !spaceHeld) {
            ev.preventDefault();
            spaceHeld = true;
            bypassBeforeSpace = state.bypass;
            if (!state.bypass) {
                state.bypass = true;
                syncHeader();
                renderFsPreview();
            }
        } else if (ev.key === "z" || ev.key === "Z") {
            state.mode = state.mode === "crop" ? "fit" : "crop";
            syncHeader();
            renderFsPreview();
        } else if (ev.key === "a" || ev.key === "A") {
            setGlobalAdvanced(!globalAdv);
        }
    }
    function onKeyUp(ev) {
        if (ev.code === "Space" && spaceHeld) {
            spaceHeld = false;
            state.bypass = bypassBeforeSpace;
            syncHeader();
            renderFsPreview();
        }
    }

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    fsCloseBtn.addEventListener("click", closeStudio);
    overlay._closeStudio = closeStudio;
    state._closeStudio = closeStudio;

    state._onExternalRefresh = () => {
        syncAllControls();
        scheduleFsRefresh(20);
    };
    state._onSyncHeader = () => {
        syncHeader();
    };

    buildDeckColumns();
    syncAllControls();
    renderFsPreview().then(() => {
        setTimeout(async () => {
            for (const f of ["film_stock", "readout_mode", "optics_preset"]) {
                if (closed) break;
                await galleryCtrl.hydrateSelectedThumb(f);
            }
        }, 120);
    });
}
