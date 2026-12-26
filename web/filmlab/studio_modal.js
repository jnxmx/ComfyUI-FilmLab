/** FilmLab Studio 2.0: full-screen grading console with split wipe, scopes, undo/redo, A/B slots, and dock mode. */

import { getApi } from "./runtime.js";
import {
    PARAM_SPECS,
    PICKER_DEFS,
    registerDynamicStockPresets,
} from "./constants.js";
import { createGalleryController } from "./studio_gallery.js";
import { PARAM_TOOLTIPS, createStudioTooltipController } from "./tooltips.js";
import { createStudioHistoryController } from "./studio_history.js";
import { buildStudioDeck } from "./studio_deck.js";
import {
    createNavigatorMiniMap,
    createPixelLoupeController,
    createScopesController,
} from "./studio_scopes.js";
import {
    attachViewportInteractions,
    buildFilterBar,
    buildShortcutsPopover,
    buildStageViewport,
    buildTopBar,
    makeEl,
} from "./studio_viewport.js";

export function openFullscreenStudio(node, state, actions) {
    const existing = document.getElementById("filmlab-fullscreen-studio");
    if (existing) {
        existing._closeStudio?.();
        existing.remove();
    }

    const overlay = makeEl("div");
    overlay.id = "filmlab-fullscreen-studio";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-modal", "true");
    overlay.setAttribute("aria-label", "FilmLab Studio 2.0");

    const top = buildTopBar();
    const vp = buildStageViewport();
    const workspace = makeEl("div", "fl-workspace");
    const splitter = makeEl("div", "fl-splitter");
    splitter.title = "Drag to resize grading console";
    const consoleEl = makeEl("div", "fl-console");
    const filter = buildFilterBar();
    const deck = makeEl("div", "fl-deck");
    consoleEl.append(filter.bar, deck);
    workspace.append(vp.stage, splitter, consoleEl);

    const scopesCtrl = createScopesController({
        onClose: () => {
            overlay.dataset.scopes = "off";
            top.scopesBtn.classList.remove("active");
        },
    });
    const loupeCtrl = createPixelLoupeController();
    vp.stage.append(scopesCtrl.element, loupeCtrl.element);

    let closed = false;
    let layoutMode = "deck"; // "deck" | "dock"
    let deckHeight = Math.max(296, Math.min(340, Math.round(window.innerHeight * 0.34)));
    let dockWidth = 356;
    const initialDeckH = deckHeight;
    consoleEl.style.height = `${deckHeight}px`;

    if (!state.compareMode) state.compareMode = state.bypass ? "raw" : "film";
    if (typeof state.splitPos !== "number") state.splitPos = 0.5;
    if (typeof state.previewMotion !== "boolean") state.previewMotion = false;
    if (typeof state.previewFrame !== "number") state.previewFrame = 0;
    if (typeof state.rawOutputSignal !== "boolean") state.rawOutputSignal = false;

    const getWidget = (name) => node.widgets?.find((w) => w?.name === name) || null;
    const getVal = (name) => (actions.getParamValue ? actions.getParamValue(name) : getWidget(name)?.value);

    let shortcutsOpen = false;
    const shortcutsPop = buildShortcutsPopover(() => setShortcutsOpen(false));
    overlay.append(top.topBar, workspace, shortcutsPop);
    document.body.appendChild(overlay);

    const tooltipCtrl = createStudioTooltipController(overlay);
    const tipBindings = [
        [top.fmtPill, PARAM_TOOLTIPS.format_pill],
        [top.inPill, PARAM_TOOLTIPS.input_space],
        [top.outPill, PARAM_TOOLTIPS.output_space],
        [top.rawSigBtn, PARAM_TOOLTIPS.raw_signal_toggle],
        [top.zoomSeg, PARAM_TOOLTIPS.zoom_2x],
        [top.cmpSeg, PARAM_TOOLTIPS.split_compare],
        [top.scopesBtn, PARAM_TOOLTIPS.scopes_toggle],
        [top.motionBtn, PARAM_TOOLTIPS.motion_sim],
        [top.framePrevBtn, PARAM_TOOLTIPS.frame_stepper],
        [top.frameNextBtn, PARAM_TOOLTIPS.frame_stepper],
        [top.undoBtn, PARAM_TOOLTIPS.undo_btn],
        [top.redoBtn, PARAM_TOOLTIPS.redo_btn],
        [top.slotGroup, PARAM_TOOLTIPS.ab_slots],
        [top.layoutBtn, PARAM_TOOLTIPS.layout_toggle],
        [top.advSeg, PARAM_TOOLTIPS.adv_toggle],
        [top.resetBtn, PARAM_TOOLTIPS.reset_btn],
        [top.helpBtn, PARAM_TOOLTIPS.shortcuts_btn],
        [filter.input, PARAM_TOOLTIPS.param_search],
        [vp.fsFetchBtn, PARAM_TOOLTIPS.fetch_btn],
        [vp.fsEmptyBtn, PARAM_TOOLTIPS.fetch_btn],
    ];
    for (const [el, spec] of tipBindings) tooltipCtrl.attach(el, spec);

    let fsBlobUrl = null;
    let lastFitBlobUrl = null;
    let fsRawBlobUrl = null;
    let lastRawKey = "";
    let fsAbort = null;
    let fsTimer = null;
    let lastCropBox = "";
    let defaultImgDataUrl = null;
    let defaultImgAvailable = false;
    let activeBlobIsDefault = false;
    let prevWasDefaultPreview = false;
    let globalAdv = false;
    let activeFilter = "";
    const colAdvOpen = new Set();
    const pickerThumbs = new Map();
    const controlRecords = [];
    const columnSyncers = [];

    const minimapCtrl = createNavigatorMiniMap({
        onPanTo: (cx, cy) => {
            state.cx = cx;
            state.cy = cy;
            scheduleFsRefresh(16);
        },
    });
    vp.stage.appendChild(minimapCtrl.element);

    const historyCtrl = createStudioHistoryController({
        captureSnapshot: () =>
            actions.captureSnapshot
                ? actions.captureSnapshot()
                : { params: {}, matchStockGrain: Boolean(actions.getMatchStockGrain?.()) },
        applySnapshot: (snap) => {
            actions.applySnapshot?.(snap);
            syncAllControls();
            scheduleFsRefresh(15);
        },
        onUpdate: ({ canUndo, canRedo, activeSlot }) => {
            top.undoBtn.disabled = !canUndo;
            top.redoBtn.disabled = !canRedo;
            top.slotABtn.classList.toggle("active", activeSlot === "A");
            top.slotBBtn.classList.toggle("active", activeSlot === "B");
            top.slotABtn.setAttribute("aria-pressed", activeSlot === "A" ? "true" : "false");
            top.slotBBtn.setAttribute("aria-pressed", activeSlot === "B" ? "true" : "false");
        },
    });

    function setShortcutsOpen(next) {
        shortcutsOpen = Boolean(next);
        shortcutsPop.classList.toggle("visible", shortcutsOpen);
        top.helpBtn.classList.toggle("active", shortcutsOpen);
    }

    function resolvePreviewTarget() {
        const realSrc = actions.getActiveSource();
        if (realSrc) return { source: realSrc, isDefault: false };
        if (defaultImgDataUrl) return { source: { data_url: defaultImgDataUrl }, isDefault: true };
        return { source: null, isDefault: false };
    }

    function buildEffectivePreviewParams(source) {
        const params = actions.buildPreviewParams(source);
        const isDefault = Boolean(defaultImgDataUrl && source?.data_url === defaultImgDataUrl);
        if (isDefault && params.input_space && params.input_space !== "sRGB" && params.input_space !== "Auto (Detect)") {
            return { ...params, input_space: "sRGB" };
        }
        return params;
    }

    function updateSplitVisual() {
        const isSplit = state.compareMode === "split";
        const pct = Math.max(2, Math.min(98, state.splitPos * 100));
        vp.fsRawImg.style.display = isSplit && fsRawBlobUrl ? "block" : "none";
        vp.fsRawImg.style.clipPath = isSplit ? `inset(0 ${100 - pct}% 0 0)` : "none";
        vp.splitDivider.classList.toggle("visible", isSplit && Boolean(fsBlobUrl));
        vp.splitDivider.style.left = `${pct}%`;
        vp.splitDivider.setAttribute("aria-valuenow", String(Math.round(pct)));
        vp.tagRaw.classList.toggle("visible", isSplit && Boolean(fsBlobUrl));
        vp.tagFilm.classList.toggle("visible", isSplit && Boolean(fsBlobUrl));
    }

    function syncHeader() {
        overlay.dataset.compare = state.compareMode;
        overlay.dataset.zoom = state.mode;
        overlay.dataset.layout = layoutMode;
        overlay.dataset.scopes = scopesCtrl.isVisible() ? "on" : "off";
        overlay.dataset.motion = state.previewMotion ? "on" : "off";
        overlay.dataset.frame = String(state.previewFrame);
        overlay.dataset.filtering = activeFilter ? "on" : "off";

        top.zoomFitBtn.classList.toggle("active", state.mode === "fit");
        top.zoomCropBtn.classList.toggle("active", state.mode === "crop");
        top.zoom2xBtn.classList.toggle("active", state.mode === "crop2x");
        const isZoomed = state.mode === "crop" || state.mode === "crop2x";
        vp.fsImg.style.objectFit = state.mode === "crop" ? "none" : "contain";
        vp.fsImg.style.imageRendering = state.mode === "crop2x" ? "pixelated" : "auto";
        vp.fsRawImg.style.objectFit = state.mode === "crop" ? "none" : "contain";
        vp.fsRawImg.style.imageRendering = state.mode === "crop2x" ? "pixelated" : "auto";
        vp.fsImg.style.cursor = isZoomed ? "grab" : "zoom-in";

        top.cmpFilmBtn.classList.toggle("active", state.compareMode === "film");
        top.cmpSplitBtn.classList.toggle("active", state.compareMode === "split");
        top.cmpRawBtn.classList.toggle("active", state.compareMode === "raw");

        top.scopesBtn.classList.toggle("active", scopesCtrl.isVisible());
        top.frameGroup.classList.toggle("active", state.previewMotion);
        top.motionBtn.classList.toggle("active", state.previewMotion);
        top.motionBtn.textContent = state.previewMotion ? "Motion ON" : "Motion";
        top.frameIdxEl.textContent = `F${state.previewFrame}`;
        top.layoutBtn.textContent = layoutMode === "dock" ? "Deck" : "Dock";
        top.layoutBtn.classList.toggle("active", layoutMode === "dock");

        const fmtVal = String(getVal("film_format") || "35mm 4-Perf");
        const inSp = String(getVal("input_space") || "Auto (Detect)");
        const outSp = String(getVal("output_space") || "sRGB");
        top.fmtVal.textContent = fmtVal;
        top.inVal.textContent = inSp;
        top.outVal.textContent = outSp;
        const nonSrgbOut = Boolean(outSp && outSp !== "sRGB" && outSp !== "Match Input");
        top.outPill.classList.toggle("warn", nonSrgbOut);
        top.rawSigBtn.style.display = nonSrgbOut ? "inline-flex" : "none";
        top.rawSigBtn.classList.toggle("active", state.rawOutputSignal);

        const gField = galleryCtrl.getActiveField();
        top.fmtPill.classList.toggle("active", gField === "film_format");
        top.inPill.classList.toggle("active", gField === "input_space");
        top.outPill.classList.toggle("active", gField === "output_space");

        top.dimsEl.textContent = activeBlobIsDefault
            ? "Template preview"
            : state.origWidth && state.origHeight
              ? `${state.origWidth}×${state.origHeight}`
              : "No media";

        top.basicBtn.classList.toggle("active", !globalAdv);
        top.advBtn.classList.toggle("active", globalAdv);

        const fetching = Boolean(state.fetchingUpstream);
        const hasRenderedImg = Boolean(fsBlobUrl) && vp.fsImg.style.display !== "none";
        const showRawDefaultImg = !hasRenderedImg && defaultImgAvailable;
        const showDefaultBadge = (showRawDefaultImg || (hasRenderedImg && activeBlobIsDefault)) && !fetching && !galleryCtrl.isOpen();

        vp.imgWrap.classList.toggle("visible", hasRenderedImg);
        vp.fsDefaultImg.style.display = showRawDefaultImg ? "block" : "none";
        vp.fsDefaultImg.classList.toggle("dimmed", fetching);
        vp.fsDefaultBadge.classList.toggle("visible", showDefaultBadge);
        vp.stageHint.style.display = hasRenderedImg && !activeBlobIsDefault && !showDefaultBadge && !galleryCtrl.isOpen() ? "block" : "none";
        vp.fsFetchingOverlay.classList.toggle("visible", fetching && !galleryCtrl.isOpen());
        vp.fsEmpty.style.display = showRawDefaultImg || hasRenderedImg || fetching ? "none" : "flex";
        vp.fsFetchText.textContent = fetching ? "Fetching..." : "Fetch";
        vp.fsFetchSpinner.style.display = fetching ? "inline-block" : "none";
        vp.fsFetchBtn.disabled = fetching;
        vp.fsFetchBtn.style.display = galleryCtrl.isOpen() || (!hasRenderedImg && !showRawDefaultImg) ? "none" : "inline-flex";
        vp.fsEmptyBtn.textContent = fetching ? "Fetching..." : "Fetch Frame";
        vp.fsEmptyBtn.disabled = fetching;

        updateSplitVisual();
        minimapCtrl.update({
            visible: isZoomed && hasRenderedImg && !galleryCtrl.isOpen(),
            src: lastFitBlobUrl || defaultImgDataUrl || fsBlobUrl || "",
            cropBoxStr: lastCropBox,
            origW: state.origWidth,
            origH: state.origHeight,
        });
    }

    function applyFilter() {
        const q = activeFilter.trim().toLowerCase();
        filter.clearBtn.style.display = q ? "inline-flex" : "none";
        let matchCount = 0;
        for (const rec of controlRecords) {
            const hay = `${rec.element.dataset.label || ""} ${rec.name || ""}`.toLowerCase();
            const match = !q || hay.includes(q);
            rec.element.style.display = match ? "" : "none";
            if (match) matchCount += 1;
        }
        for (const fn of columnSyncers) fn();
        filter.status.textContent = q
            ? `${matchCount} match${matchCount === 1 ? "" : "es"}`
            : "Click value to edit";
        overlay.dataset.filtering = q ? "on" : "off";
    }

    function syncAllControls() {
        for (const rec of controlRecords) rec.sync();
        for (const fn of columnSyncers) fn();
        syncHeader();
    }

    const galleryCtrl = createGalleryController({
        containerEl: vp.galleryEl,
        getActiveSource: () => resolvePreviewTarget().source,
        buildPreviewParams: buildEffectivePreviewParams,
        getWidgetValue: getVal,
        tooltipCtrl,
        onPresetsReloaded: (presets) => {
            if (closed || !Array.isArray(presets) || !presets.length) return;
            registerDynamicStockPresets(presets);
            const names = presets.map((p) => p.name).filter(Boolean);
            if (names.length) {
                if (PICKER_DEFS.film_stock) PICKER_DEFS.film_stock.count = names.length;
                if (PARAM_SPECS.film_stock) PARAM_SPECS.film_stock.options = names;
            }
            actions.onPresetsReloaded?.(presets);
            syncAllControls();
        },
        onSelectValue: (field, value, thumbUrl) => {
            if (closed) return;
            if (thumbUrl) pickerThumbs.set(field, thumbUrl);
            actions.setWidgetValue(field, value);
            if (field === "lens_diffusion_filter" && Number(getVal("diffusion_strength") || 0) <= 1e-4) {
                actions.setWidgetValue("diffusion_strength", 0.35);
            }
            historyCtrl.record();
            syncAllControls();
            scheduleFsRefresh(15);
        },
        onThumbResolved: (field, thumbUrl) => {
            if (closed) return;
            if (thumbUrl) {
                pickerThumbs.set(field, thumbUrl);
                syncAllControls();
            }
        },
        onClose: () => syncHeader(),
    });

    function setConsoleSize(nextVal) {
        if (layoutMode === "dock") {
            const maxW = Math.max(300, Math.round(window.innerWidth * 0.48));
            dockWidth = Math.max(280, Math.min(maxW, Math.round(nextVal)));
            consoleEl.style.width = `${dockWidth}px`;
            consoleEl.style.height = "auto";
        } else {
            const maxH = Math.max(240, Math.round(window.innerHeight * 0.65));
            deckHeight = Math.max(196, Math.min(maxH, Math.round(nextVal)));
            consoleEl.style.height = `${deckHeight}px`;
            consoleEl.style.width = "auto";
        }
    }

    const buildDeckColumns = () =>
        buildStudioDeck({
            deck, state, actions, getVal, getWidget, pickerThumbs, galleryCtrl,
            historyCtrl, tooltipCtrl, colAdvOpen,
            getGlobalAdv: () => globalAdv,
            getActiveFilter: () => activeFilter,
            controlRecords, columnSyncers, syncAllControls, syncHeader, scheduleFsRefresh,
        });

    async function fetchPreviewBlob({ source, mode, cropSize, fitSize, bypass, signal }) {
        const params = buildEffectivePreviewParams(source);
        return getApi().fetchApi("/filmlab/preview", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                node_class: node.comfyClass || node.type,
                params,
                source,
                mode,
                cx: state.cx,
                cy: state.cy,
                crop_size: cropSize,
                max_fit_size: fitSize,
                bypass,
                preview_frame: state.previewFrame,
                preview_motion: state.previewMotion,
                raw_output_signal: state.rawOutputSignal,
            }),
            signal,
        });
    }

    async function renderFsPreview(retryOnExpired = true) {
        if (closed) return;
        const { source, isDefault } = resolvePreviewTarget();
        if (!source) {
            vp.fsImg.style.display = "none";
            vp.fsRawImg.style.display = "none";
            vp.imgWrap.classList.remove("visible");
            vp.fsEmptyMsg.textContent = "Connect an image/video source or click Fetch Frame inside the viewport.";
            vp.stageHint.style.display = "none";
            syncHeader();
            return;
        }
        if (fsAbort) fsAbort.abort();
        const controller = new AbortController();
        fsAbort = controller;

        const rect = vp.stage.getBoundingClientRect();
        const fitSize = Math.min(1600, Math.max(768, Math.round(Math.max(rect.width || 1024, rect.height || 600))));
        const baseCrop = Math.min(960, Math.max(420, Math.round(Math.min(rect.width || 800, rect.height || 600))));
        const reqMode = state.mode === "crop2x" ? "crop" : state.mode;
        const cropSize = state.mode === "crop2x" ? Math.max(160, Math.round(baseCrop / 2)) : baseCrop;
        const isSplit = state.compareMode === "split";
        const mainBypass = state.compareMode === "raw";
        const effParams = buildEffectivePreviewParams(source);
        const srcKey = source?.cache_id || source?.filename || (source?.data_url ? `d:${source.data_url.length}` : "");
        const rawKey = `${srcKey}|${reqMode}|${state.cx.toFixed(4)}|${state.cy.toFixed(4)}|${cropSize}|${fitSize}|${effParams.input_space || ""}`;
        const needRawFetch = isSplit && (rawKey !== lastRawKey || !fsRawBlobUrl);

        try {
            const [resp, rawResp] = await Promise.all([
                fetchPreviewBlob({ source, mode: reqMode, cropSize, fitSize, bypass: mainBypass, signal: controller.signal }),
                needRawFetch
                    ? fetchPreviewBlob({ source, mode: reqMode, cropSize, fitSize, bypass: true, signal: controller.signal })
                    : Promise.resolve(null),
            ]);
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
                    vp.fsImg.style.display = "none";
                    vp.fsEmptyMsg.textContent = `Preview unavailable (${errMsg}) — click Fetch Frame to capture upstream frame.`;
                    vp.stageHint.style.display = "none";
                }
                syncHeader();
                return;
            }

            const ow = Number(resp.headers?.get("X-FilmLab-Orig-Width") || 0);
            const oh = Number(resp.headers?.get("X-FilmLab-Orig-Height") || 0);
            const cb = resp.headers?.get("X-FilmLab-Crop-Box") || "";
            if (!isDefault && ow > 0 && oh > 0) {
                state.origWidth = ow;
                state.origHeight = oh;
            }
            if (cb) lastCropBox = cb;

            const blob = await resp.blob();
            const rawBlob = rawResp && rawResp.ok ? await rawResp.blob() : null;
            if (closed || controller.signal.aborted) return;

            const url = URL.createObjectURL(blob);
            if (fsBlobUrl && fsBlobUrl !== lastFitBlobUrl) URL.revokeObjectURL(fsBlobUrl);
            fsBlobUrl = url;
            if (reqMode === "fit") {
                if (lastFitBlobUrl) URL.revokeObjectURL(lastFitBlobUrl);
                lastFitBlobUrl = url;
            }
            vp.fsImg.src = url;
            vp.fsImg.style.display = "block";
            vp.fsImg.style.transform = "";

            if (rawBlob) {
                const rUrl = URL.createObjectURL(rawBlob);
                if (fsRawBlobUrl) URL.revokeObjectURL(fsRawBlobUrl);
                fsRawBlobUrl = rUrl;
                lastRawKey = rawKey;
                vp.fsRawImg.src = rUrl;
                vp.fsRawImg.style.transform = "";
            } else if (!isSplit && fsRawBlobUrl) {
                URL.revokeObjectURL(fsRawBlobUrl);
                fsRawBlobUrl = null;
                lastRawKey = "";
                vp.fsRawImg.style.display = "none";
            }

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
            vp.stageHint.style.display = "none";
            loupeCtrl.invalidate();
            scopesCtrl.update(vp.fsImg);
            syncHeader();
        } catch (err) {
            if (err?.name !== "AbortError") syncHeader();
        }
    }

    function scheduleFsRefresh(ms = 40) {
        if (closed) return;
        if (fsTimer) clearTimeout(fsTimer);
        fsTimer = setTimeout(() => {
            fsTimer = null;
            renderFsPreview();
        }, ms);
    }

    function setZoomMode(nextMode) {
        state.mode = nextMode;
        syncHeader();
        renderFsPreview();
    }

    function cycleZoom(dir = 1) {
        const order = ["fit", "crop", "crop2x"];
        const idx = order.indexOf(state.mode);
        setZoomMode(order[(idx + dir + order.length) % order.length]);
    }

    function setCompareMode(nextCmp) {
        state.compareMode = nextCmp;
        state.bypass = nextCmp === "raw";
        syncHeader();
        renderFsPreview();
    }

    function setLayoutMode(nextLayout) {
        layoutMode = nextLayout === "dock" ? "dock" : "deck";
        setConsoleSize(layoutMode === "dock" ? dockWidth : deckHeight);
        syncHeader();
    }

    const vpInteractions = attachViewportInteractions({
        vp, splitter, state, actions, loupeCtrl, scopesCtrl,
        getLayoutMode: () => layoutMode,
        getConsoleSize: () => (layoutMode === "dock" ? dockWidth : deckHeight),
        setConsoleSize,
        isClosed: () => closed,
        onDefaultLoaded: (dataUrl) => {
            defaultImgDataUrl = dataUrl;
            defaultImgAvailable = true;
            syncHeader();
        },
        onDefaultUnavailable: () => {
            defaultImgAvailable = false;
            syncHeader();
        },
        updateSplitVisual,
        setZoomMode,
        cycleZoom,
        scheduleFsRefresh,
        renderFsPreview,
    });

    // Top bar wiring
    top.fmtPill.addEventListener("click", () => { galleryCtrl.open("film_format"); syncAllControls(); });
    top.inPill.addEventListener("click", () => { galleryCtrl.open("input_space"); syncAllControls(); });
    top.outPill.addEventListener("click", () => { galleryCtrl.open("output_space"); syncAllControls(); });
    top.rawSigBtn.addEventListener("click", () => { state.rawOutputSignal = !state.rawOutputSignal; syncHeader(); renderFsPreview(); });
    top.zoomFitBtn.addEventListener("click", () => setZoomMode("fit"));
    top.zoomCropBtn.addEventListener("click", () => setZoomMode("crop"));
    top.zoom2xBtn.addEventListener("click", () => setZoomMode("crop2x"));
    top.cmpFilmBtn.addEventListener("click", () => setCompareMode("film"));
    top.cmpSplitBtn.addEventListener("click", () => setCompareMode("split"));
    top.cmpRawBtn.addEventListener("click", () => setCompareMode("raw"));
    top.scopesBtn.addEventListener("click", () => { scopesCtrl.setVisible(!scopesCtrl.isVisible()); scopesCtrl.update(vp.fsImg); syncHeader(); });
    const stepPreviewFrame = (delta) => {
        state.previewFrame = Math.max(0, state.previewFrame + delta);
        if (state.previewFrame > 0 && !state.previewMotion) state.previewMotion = true;
        syncAllControls();
        renderFsPreview();
    };
    top.motionBtn.addEventListener("click", () => { state.previewMotion = !state.previewMotion; syncAllControls(); renderFsPreview(); });
    top.framePrevBtn.addEventListener("click", () => stepPreviewFrame(-1));
    top.frameNextBtn.addEventListener("click", () => stepPreviewFrame(1));
    top.undoBtn.addEventListener("click", () => historyCtrl.undo());
    top.redoBtn.addEventListener("click", () => historyCtrl.redo());
    top.slotABtn.addEventListener("click", () => historyCtrl.switchSlot("A"));
    top.slotBBtn.addEventListener("click", () => historyCtrl.switchSlot("B"));
    top.slotCopyBtn.addEventListener("click", () => {
        historyCtrl.copyActiveToOther();
        top.slotCopyBtn.textContent = "Copied";
        setTimeout(() => { top.slotCopyBtn.textContent = "A⇄B"; }, 700);
    });
    top.layoutBtn.addEventListener("click", () => setLayoutMode(layoutMode === "dock" ? "deck" : "dock"));

    const setGlobalAdvanced = (adv) => {
        globalAdv = adv;
        if (layoutMode === "deck") {
            if (adv && deckHeight < 380) setConsoleSize(Math.min(440, Math.round(window.innerHeight * 0.47)));
            else if (!adv && colAdvOpen.size === 0) setConsoleSize(initialDeckH);
        }
        syncAllControls();
    };
    top.basicBtn.addEventListener("click", () => setGlobalAdvanced(false));
    top.advBtn.addEventListener("click", () => setGlobalAdvanced(true));
    top.resetBtn.addEventListener("click", () => {
        actions.resetDefaults();
        historyCtrl.record();
        syncAllControls();
        renderFsPreview();
    });
    top.helpBtn.addEventListener("click", () => setShortcutsOpen(!shortcutsOpen));

    const triggerViewportFetch = async (ev) => {
        ev.stopPropagation();
        pickerThumbs.clear();
        const didQueue = await actions.fetchUpstream(Boolean(ev.shiftKey));
        syncAllControls();
        if (!didQueue && !state.fetchingUpstream) renderFsPreview();
    };
    vp.fsFetchBtn.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    vp.fsFetchBtn.addEventListener("click", triggerViewportFetch);
    vp.fsEmptyBtn.addEventListener("pointerdown", (ev) => ev.stopPropagation());
    vp.fsEmptyBtn.addEventListener("click", triggerViewportFetch);

    filter.input.addEventListener("input", () => { activeFilter = filter.input.value; applyFilter(); });
    filter.clearBtn.addEventListener("click", () => {
        activeFilter = "";
        filter.input.value = "";
        applyFilter();
        filter.input.focus();
    });

    function closeStudio() {
        if (closed) return;
        closed = true;
        vpInteractions.cleanup();
        window.removeEventListener("keydown", onKeyDown);
        window.removeEventListener("keyup", onKeyUp);
        window.removeEventListener("blur", onWindowBlur);
        if (fsAbort) fsAbort.abort();
        if (fsTimer) clearTimeout(fsTimer);
        if (fsBlobUrl) URL.revokeObjectURL(fsBlobUrl);
        if (lastFitBlobUrl && lastFitBlobUrl !== fsBlobUrl) URL.revokeObjectURL(lastFitBlobUrl);
        if (fsRawBlobUrl) URL.revokeObjectURL(fsRawBlobUrl);
        scopesCtrl.destroy();
        galleryCtrl.destroy();
        tooltipCtrl.destroy();
        state._closeStudio = null;
        state._onExternalRefresh = null;
        state._onSyncHeader = null;
        overlay.remove();
        actions.returnFocusEl?.focus?.();
    }

    let spaceHeld = false;
    let compareBeforeSpace = "film";
    const isTyping = (target) => {
        const tag = target?.tagName;
        return tag === "INPUT" || tag === "TEXTAREA" || Boolean(target?.isContentEditable);
    };

    function onKeyDown(ev) {
        if (ev.key === "Escape") {
            tooltipCtrl.hide();
            if (shortcutsOpen) setShortcutsOpen(false);
            else if (activeFilter) {
                activeFilter = "";
                filter.input.value = "";
                applyFilter();
            } else if (galleryCtrl.isOpen()) {
                galleryCtrl.close();
                syncAllControls();
            } else {
                closeStudio();
            }
            return;
        }
        const typing = isTyping(ev.target);
        if ((ev.ctrlKey || ev.metaKey) && !typing) {
            if (ev.key === "z" || ev.key === "Z") {
                ev.preventDefault();
                if (ev.shiftKey) historyCtrl.redo();
                else historyCtrl.undo();
                return;
            }
            if (ev.key === "y" || ev.key === "Y") {
                ev.preventDefault();
                historyCtrl.redo();
                return;
            }
        }
        if (typing) return;

        if (ev.code === "Space" && !spaceHeld && !galleryCtrl.isOpen()) {
            ev.preventDefault();
            spaceHeld = true;
            compareBeforeSpace = state.compareMode;
            if (state.compareMode !== "raw") setCompareMode("raw");
        } else if (ev.key === "z" || ev.key === "Z") {
            cycleZoom(1);
        } else if (ev.key === "c" || ev.key === "C") {
            setCompareMode(state.compareMode === "split" ? "film" : "split");
        } else if (ev.key === "s" || ev.key === "S") {
            scopesCtrl.setVisible(!scopesCtrl.isVisible());
            scopesCtrl.update(vp.fsImg);
            syncHeader();
        } else if (ev.key === "l" || ev.key === "L") {
            setLayoutMode(layoutMode === "dock" ? "deck" : "dock");
        } else if (ev.key === "m" || ev.key === "M") {
            state.previewMotion = !state.previewMotion;
            syncAllControls();
            renderFsPreview();
        } else if (ev.key === "[") {
            stepPreviewFrame(-1);
        } else if (ev.key === "]") {
            stepPreviewFrame(1);
        } else if (ev.key === "a" || ev.key === "A") {
            setGlobalAdvanced(!globalAdv);
        } else if (ev.key === "/") {
            ev.preventDefault();
            filter.input.focus();
            setTimeout(() => { if (!closed && filter.input.value === "/") { filter.input.value = ""; activeFilter = ""; } }, 0);
        } else if (ev.key === "?") {
            setShortcutsOpen(!shortcutsOpen);
        }
    }

    function onKeyUp(ev) {
        if (ev.code === "Space" && spaceHeld) {
            ev.preventDefault();
            spaceHeld = false;
            setCompareMode(compareBeforeSpace);
        }
    }

    function onWindowBlur() {
        if (spaceHeld) {
            spaceHeld = false;
            setCompareMode(compareBeforeSpace);
        }
    }

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onWindowBlur);
    top.closeBtn.addEventListener("click", closeStudio);
    overlay._closeStudio = closeStudio;
    state._closeStudio = closeStudio;

    state._onExternalRefresh = () => {
        historyCtrl.syncExternal();
        syncAllControls();
        scheduleFsRefresh(20);
    };
    state._onSyncHeader = () => syncHeader();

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
