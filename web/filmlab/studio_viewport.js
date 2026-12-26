/** Pure DOM builders and viewport gesture wiring for FilmLab Studio 2.0. */

import { DEFAULT_TEMPLATE_IMAGE_URL } from "./constants.js";

export const SHORTCUT_LIST = [
    ["Hold Space", "Momentary Raw Bypass"],
    ["C", "Toggle Split Compare Wipe"],
    ["Z / Ctrl+Wheel", "Cycle Fit → 1:1 → 2:1"],
    ["S", "Toggle Color Scopes HUD"],
    ["L", "Switch Deck ↔ Right Dock"],
    ["A", "Toggle Basic ↔ Advanced"],
    ["M", "Toggle Motion Preview"],
    ["[ / ]", "Step Frame Back / Forward"],
    ["Ctrl/Cmd + Z", "Undo Grade Change"],
    ["Ctrl/Cmd + Shift + Z", "Redo Grade Change"],
    ["/", "Focus Parameter Filter"],
    ["?", "Toggle Shortcuts Help"],
    ["Esc", "Clear / Close Layer"],
];

export function makeEl(tag, className, text = "") {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text) el.textContent = text;
    return el;
}

export function makeBtn(className, text, attrs = {}) {
    const btn = makeEl("button", className, text);
    btn.type = "button";
    for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null) btn.setAttribute(k, String(v));
    }
    return btn;
}

function makeSegGroup(label, buttons) {
    const wrap = makeEl("div", "fl-seg");
    wrap.setAttribute("role", "group");
    wrap.setAttribute("aria-label", label);
    wrap.append(...buttons);
    return wrap;
}

export function buildShortcutsPopover(onClose) {
    const pop = makeEl("div", "fl-shortcuts-popover");
    pop.setAttribute("role", "dialog");
    pop.setAttribute("aria-label", "Keyboard Shortcuts");
    const hdr = makeEl("div", "fl-shortcuts-title");
    hdr.appendChild(makeEl("span", "", "Studio 2.0 Shortcuts"));
    const closeBtn = makeBtn("fl-scopes-close", "×", { "aria-label": "Close shortcuts" });
    closeBtn.addEventListener("click", onClose);
    hdr.appendChild(closeBtn);
    pop.appendChild(hdr);
    for (const [key, desc] of SHORTCUT_LIST) {
        const row = makeEl("div", "fl-shortcut-row");
        row.append(makeEl("span", "", desc), makeEl("kbd", "", key));
        pop.appendChild(row);
    }
    return pop;
}

export function buildTopBar() {
    const topBar = makeEl("div", "fl-topbar");

    const left = makeEl("div", "fl-topbar-left");
    const brand = makeEl("div", "fl-brand-wrap");
    brand.append(makeEl("span", "fl-brand", "FilmLab Studio"), makeEl("span", "fl-brand-ver", "2.0"));

    const fmtPill = makeBtn("fl-space-pill");
    const fmtVal = makeEl("span", "", "35mm 4-Perf");
    fmtPill.append(makeEl("span", "fl-k", "FMT"), fmtVal);

    const inPill = makeBtn("fl-space-pill");
    const inVal = makeEl("span", "", "Auto (Detect)");
    inPill.append(makeEl("span", "fl-k", "IN"), inVal);

    const outPill = makeBtn("fl-space-pill");
    const outVal = makeEl("span", "", "sRGB");
    outPill.append(makeEl("span", "fl-k", "OUT"), outVal);

    const rawSigBtn = makeBtn("fl-btn", "Raw Sig");
    rawSigBtn.style.display = "none";

    const dimsEl = makeEl("span", "fl-dims", "—");
    left.append(brand, fmtPill, inPill, makeEl("span", "fl-arrow-sep", "→"), outPill, rawSigBtn, dimsEl);

    const center = makeEl("div", "fl-topbar-center");
    const zoomFitBtn = makeBtn("fl-seg-btn", "FIT");
    const zoomCropBtn = makeBtn("fl-seg-btn", "1:1");
    const zoom2xBtn = makeBtn("fl-seg-btn", "2:1");
    const zoomSeg = makeSegGroup("Viewport Zoom", [zoomFitBtn, zoomCropBtn, zoom2xBtn]);

    const cmpFilmBtn = makeBtn("fl-seg-btn", "Film");
    const cmpSplitBtn = makeBtn("fl-seg-btn", "Split");
    const cmpRawBtn = makeBtn("fl-seg-btn warn", "Raw");
    const cmpSeg = makeSegGroup("Compare Mode", [cmpFilmBtn, cmpSplitBtn, cmpRawBtn]);

    const scopesBtn = makeBtn("fl-btn", "Scopes", { "data-action": "toggle-scopes" });

    const frameGroup = makeEl("div", "fl-frame-group");
    const motionBtn = makeBtn("fl-frame-btn", "Motion", { "data-action": "toggle-motion" });
    const framePrevBtn = makeBtn("fl-frame-btn", "◀", { "aria-label": "Previous frame" });
    const frameIdxEl = makeEl("span", "fl-frame-idx", "F0");
    const frameNextBtn = makeBtn("fl-frame-btn", "▶", { "aria-label": "Next frame" });
    frameGroup.append(motionBtn, framePrevBtn, frameIdxEl, frameNextBtn);

    center.append(zoomSeg, cmpSeg, scopesBtn, frameGroup);

    const right = makeEl("div", "fl-topbar-right");
    const undoBtn = makeBtn("fl-btn fl-btn-icon", "↶", { "aria-label": "Undo", "data-action": "undo" });
    const redoBtn = makeBtn("fl-btn fl-btn-icon", "↷", { "aria-label": "Redo", "data-action": "redo" });

    const slotGroup = makeEl("div", "fl-slot-group");
    const slotABtn = makeBtn("fl-slot-btn", "A", { "data-action": "slot-a", "aria-label": "Grade Slot A" });
    const slotBBtn = makeBtn("fl-slot-btn", "B", { "data-action": "slot-b", "aria-label": "Grade Slot B" });
    const slotCopyBtn = makeBtn("fl-slot-btn fl-slot-copy", "A⇄B", { "data-action": "slot-copy", "aria-label": "Copy active grade to other slot" });
    slotGroup.append(slotABtn, slotBBtn, slotCopyBtn);

    const layoutBtn = makeBtn("fl-btn", "Dock", { "data-action": "toggle-layout" });
    const basicBtn = makeBtn("fl-seg-btn", "Basic");
    const advBtn = makeBtn("fl-seg-btn adv", "Adv");
    const advSeg = makeSegGroup("Control Complexity", [basicBtn, advBtn]);
    const resetBtn = makeBtn("fl-btn", "Reset");
    const helpBtn = makeBtn("fl-btn fl-btn-icon", "?", { "aria-label": "Keyboard shortcuts" });
    const closeBtn = makeBtn("fl-btn accent", "Done");

    right.append(undoBtn, redoBtn, slotGroup, layoutBtn, advSeg, resetBtn, helpBtn, closeBtn);
    topBar.append(left, center, right);

    return {
        topBar, fmtPill, fmtVal, inPill, inVal, outPill, outVal, rawSigBtn, dimsEl,
        zoomFitBtn, zoomCropBtn, zoom2xBtn, zoomSeg,
        cmpFilmBtn, cmpSplitBtn, cmpRawBtn, cmpSeg,
        scopesBtn, frameGroup, motionBtn, framePrevBtn, frameIdxEl, frameNextBtn,
        undoBtn, redoBtn, slotGroup, slotABtn, slotBBtn, slotCopyBtn,
        layoutBtn, basicBtn, advBtn, advSeg, resetBtn, helpBtn, closeBtn,
    };
}

export function buildFilterBar() {
    const bar = makeEl("div", "fl-filter-bar");
    const wrap = makeEl("div", "fl-filter-wrap");
    const input = makeEl("input", "fl-filter-input");
    input.type = "text";
    input.placeholder = "Filter controls... (/)";
    input.setAttribute("data-action", "param-search");
    input.setAttribute("aria-label", "Filter parameters");
    const clearBtn = makeBtn("fl-filter-clear", "×", { "aria-label": "Clear parameter filter" });
    wrap.append(input, clearBtn);
    const status = makeEl("span", "fl-filter-status", "Click value to edit");
    bar.append(wrap, status);
    return { bar, input, clearBtn, status };
}

export function buildStageViewport() {
    const stage = makeEl("div", "fl-stage");
    const imgWrap = makeEl("div", "fl-stage-img-wrap");
    const fsImg = makeEl("img", "fl-stage-img");
    fsImg.draggable = false;
    fsImg.style.display = "none";
    const fsRawImg = makeEl("img", "fl-stage-img-raw");
    fsRawImg.draggable = false;
    const splitDivider = makeEl("div", "fl-split-divider");
    splitDivider.setAttribute("role", "slider");
    splitDivider.setAttribute("aria-label", "Split compare position");
    splitDivider.appendChild(makeEl("div", "fl-split-handle", "↔"));
    const tagRaw = makeEl("div", "fl-split-tag raw", "RAW");
    const tagFilm = makeEl("div", "fl-split-tag film", "FILM");
    imgWrap.append(fsImg, fsRawImg, splitDivider, tagRaw, tagFilm);

    const fsDefaultImg = makeEl("img", "fl-stage-default-img");
    fsDefaultImg.draggable = false;
    fsDefaultImg.style.display = "none";
    const fsDefaultBadge = makeEl("div", "fl-stage-default-badge", "Default template preview · Click Fetch to load your frame");

    const fsFetchingOverlay = makeEl("div", "fl-stage-fetching");
    const pill = makeEl("div", "fl-fetching-pill");
    const spin = makeEl("span", "fl-spinner");
    spin.setAttribute("aria-hidden", "true");
    pill.append(spin, makeEl("span", "", "Fetching..."));
    fsFetchingOverlay.appendChild(pill);

    const fsEmpty = makeEl("div", "fl-stage-empty");
    const fsEmptyMsg = makeEl("div", "", "Connect an image/video source or click Fetch Frame inside the viewport.");
    const fsEmptyBtn = makeBtn("fl-stage-empty-btn", "Fetch Frame");
    fsEmpty.append(fsEmptyMsg, fsEmptyBtn);

    const fsFetchBtn = makeBtn("fl-stage-fetch", "");
    const fsFetchSpinner = makeEl("span", "fl-spinner fl-spinner-sm");
    fsFetchSpinner.setAttribute("aria-hidden", "true");
    fsFetchSpinner.style.display = "none";
    const fsFetchText = makeEl("span", "", "Fetch");
    fsFetchBtn.append(fsFetchSpinner, fsFetchText);

    const stageHint = makeEl("div", "fl-stage-hint", "Click for 1:1 · Drag to pan · Hold Space for Raw · C Split · S Scopes");
    const galleryEl = makeEl("div", "fl-gallery");

    stage.append(
        fsDefaultImg, fsEmpty, imgWrap, fsDefaultBadge,
        fsFetchingOverlay, fsFetchBtn, stageHint, galleryEl
    );
    return {
        stage, imgWrap, fsImg, fsRawImg, splitDivider, tagRaw, tagFilm,
        fsDefaultImg, fsDefaultBadge, fsFetchingOverlay, fsEmpty, fsEmptyMsg, fsEmptyBtn,
        fsFetchBtn, fsFetchSpinner, fsFetchText, stageHint, galleryEl,
    };
}

export function attachViewportInteractions({
    vp,
    splitter,
    state,
    actions,
    loupeCtrl,
    scopesCtrl,
    getLayoutMode,
    getConsoleSize,
    setConsoleSize,
    isClosed,
    onDefaultLoaded,
    onDefaultUnavailable,
    updateSplitVisual,
    setZoomMode,
    cycleZoom,
    scheduleFsRefresh,
    renderFsPreview,
}) {
    // Async PNG decode hook so live scopes/loupe always read newly decoded frame pixels.
    vp.fsImg.addEventListener("load", () => {
        if (isClosed()) return;
        loupeCtrl.invalidate();
        scopesCtrl.update(vp.fsImg);
    });

    // Default template image capture
    vp.fsDefaultImg.addEventListener("load", () => {
        if (isClosed()) return;
        try {
            const c = document.createElement("canvas");
            c.width = vp.fsDefaultImg.naturalWidth;
            c.height = vp.fsDefaultImg.naturalHeight;
            c.getContext("2d").drawImage(vp.fsDefaultImg, 0, 0);
            onDefaultLoaded(c.toDataURL("image/png"));
            if (!actions.getActiveSource()) renderFsPreview();
        } catch (_) {
            onDefaultUnavailable();
        }
    });
    vp.fsDefaultImg.addEventListener("error", () => onDefaultUnavailable());
    vp.fsDefaultImg.src = DEFAULT_TEMPLATE_IMAGE_URL;

    // Splitter drag (vertical in deck mode, horizontal in dock mode)
    let cleanupSplitDrag = null;
    splitter.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        cleanupSplitDrag?.();
        const isDock = getLayoutMode() === "dock";
        const startPos = isDock ? ev.clientX : ev.clientY;
        const startSize = getConsoleSize();
        splitter.setPointerCapture?.(ev.pointerId);
        const onMove = (mv) => setConsoleSize(startSize + (startPos - (isDock ? mv.clientX : mv.clientY)));
        const onUp = () => cleanupSplitDrag?.();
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

    // Split-screen compare wipe drag
    let wipeDragging = false;
    const updateWipeFromEvent = (ev) => {
        const rect = vp.imgWrap.getBoundingClientRect();
        if (rect.width <= 0) return;
        state.splitPos = Math.max(0.02, Math.min(0.98, (ev.clientX - rect.left) / rect.width));
        updateSplitVisual();
    };
    vp.splitDivider.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        wipeDragging = true;
        vp.splitDivider.setPointerCapture?.(ev.pointerId);
        updateWipeFromEvent(ev);
    });
    vp.splitDivider.addEventListener("pointermove", (ev) => {
        if (wipeDragging) updateWipeFromEvent(ev);
    });
    const endWipeDrag = () => {
        wipeDragging = false;
    };
    vp.splitDivider.addEventListener("pointerup", endWipeDrag);
    vp.splitDivider.addEventListener("pointercancel", endWipeDrag);

    // Viewport pan, click-zoom, wheel zoom & pixel loupe
    let panDragging = false;
    let panDragged = false;
    let panStartX = 0;
    let panStartY = 0;
    let panStartCx = 0.5;
    let panStartCy = 0.5;

    const endPan = (commit) => {
        if (!panDragging) return;
        panDragging = false;
        vp.fsImg.style.cursor = state.mode === "fit" ? "zoom-in" : "grab";
        vp.fsImg.style.transform = "";
        vp.fsRawImg.style.transform = "";
        if (commit && panDragged) scheduleFsRefresh(10);
    };

    vp.fsImg.addEventListener("pointerdown", (ev) => {
        if (state.mode === "fit") return;
        panDragging = true;
        panDragged = false;
        panStartX = ev.clientX;
        panStartY = ev.clientY;
        panStartCx = state.cx;
        panStartCy = state.cy;
        vp.fsImg.style.cursor = "grabbing";
        vp.fsImg.setPointerCapture?.(ev.pointerId);
    });
    vp.fsImg.addEventListener("pointermove", (ev) => {
        if (actions.computeClickNorm && vp.fsImg.naturalWidth && !panDragging) {
            const { cx, cy } = actions.computeClickNorm(vp.fsImg, ev.clientX, ev.clientY);
            loupeCtrl.update(vp.fsImg, vp.fsRawImg, cx, cy, state.compareMode === "split");
        }
        const refW = state.origWidth || vp.fsImg.naturalWidth;
        const refH = state.origHeight || vp.fsImg.naturalHeight;
        if (!panDragging || state.mode === "fit" || !refW || !refH) return;
        const dx = ev.clientX - panStartX;
        const dy = ev.clientY - panStartY;
        if (Math.abs(dx) > 3 || Math.abs(dy) > 3) panDragged = true;
        const scale = state.mode === "crop2x" ? 2.0 : 1.0;
        state.cx = Math.max(0, Math.min(1, panStartCx - dx / Math.max(refW * scale, 1)));
        state.cy = Math.max(0, Math.min(1, panStartCy - dy / Math.max(refH * scale, 1)));
        const tr = `translate3d(${dx}px, ${dy}px, 0)`;
        vp.fsImg.style.transform = tr;
        vp.fsRawImg.style.transform = tr;
    });
    vp.fsImg.addEventListener("pointerup", () => endPan(true));
    vp.fsImg.addEventListener("pointercancel", () => endPan(false));
    vp.fsImg.addEventListener("pointerleave", () => loupeCtrl.hide());
    vp.fsImg.addEventListener("click", (ev) => {
        if (panDragged) {
            panDragged = false;
            return;
        }
        if (!vp.fsImg.naturalWidth) return;
        if (state.mode === "fit") {
            const { cx, cy } = actions.computeClickNorm(vp.fsImg, ev.clientX, ev.clientY);
            state.cx = cx;
            state.cy = cy;
            setZoomMode("crop");
        } else {
            setZoomMode("fit");
        }
    });
    vp.stage.addEventListener("wheel", (ev) => {
        if (!ev.ctrlKey && !ev.metaKey) return;
        ev.preventDefault();
        cycleZoom(ev.deltaY < 0 ? 1 : -1);
    }, { passive: false });

    return {
        cleanup: () => {
            cleanupSplitDrag?.();
        },
    };
}
