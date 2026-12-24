import { getApi, getApp } from "./runtime.js";
import {
    ADVANCED_WIDGET_NAMES,
    DEFAULT_NODE_WIDTH,
    DEFAULT_PARAMS,
    EDITOR_BAR_HEIGHT,
    OPTICS_PRESETS,
    OPTICS_PRESET_FIELDS,
    SECTION_CHILDREN,
    STOCK_GRAIN_FIELDS,
    STOCK_GRAIN_PRESETS,
} from "./constants.js";
import { openFullscreenStudio } from "./studio_modal.js";
import { ensureStudioStyles } from "./studio_styles.js";
import { buildSingleFrameFetchPrompt, getFetchSinkId } from "./fetch_graph.js";

const PLAIN_MEDIA_LOADER_CLASSES = new Set([
    "LoadImage",
    "LoadImageMask",
    "LoadVideo",
    "VHS_LoadVideo",
    "VHS_LoadVideoPath",
]);

let cachedFetchCapabilities = null;

async function detectFetchNodes(api) {
    if (cachedFetchCapabilities?.hasFetchSink) {
        return cachedFetchCapabilities;
    }
    try {
        const fetcher = typeof api?.fetchApi === "function"
            ? (path) => api.fetchApi(path)
            : (path) => fetch(path);
        const [sinkRes, vidRes] = await Promise.all([
            fetcher("/object_info/FilmLabPreviewFetch"),
            fetcher("/object_info/FilmLabLoadVideoFrame"),
        ]);
        let hasFetchSink = false;
        let hasVideoFrameLoader = false;
        if (sinkRes?.ok) {
            const data = await sinkRes.json().catch(() => null);
            hasFetchSink = Boolean(data && data.FilmLabPreviewFetch);
        }
        if (vidRes?.ok) {
            const data = await vidRes.json().catch(() => null);
            hasVideoFrameLoader = Boolean(data && data.FilmLabLoadVideoFrame);
        }
        if (hasFetchSink) {
            cachedFetchCapabilities = { hasFetchSink, hasVideoFrameLoader };
            return cachedFetchCapabilities;
        }
    } catch (_) {
        // Fallback cleanly to legacy node partial execution below
    }
    return { hasFetchSink: false, hasVideoFrameLoader: false };
}

function isShowAdvancedEnabled(node) {
    return Boolean(node?.showAdvanced || node?.properties?.showAdvanced);
}

function isWidgetAdvancedHidden(w, showAdv) {
    if (!w || showAdv) return false;
    return Boolean(w.advanced || w.options?.advanced || ADVANCED_WIDGET_NAMES.has(w.name));
}

function parseAnnotatedPath(rawValue) {
    if (typeof rawValue !== "string" || !rawValue.trim()) return null;
    let text = rawValue.trim();
    let type = "input";
    const match = text.match(/^(.*)\s+\[(input|output|temp)\]$/);
    if (match) {
        text = match[1].trim();
        type = match[2];
    }
    const slashIdx = text.lastIndexOf("/");
    if (slashIdx >= 0) {
        return { subfolder: text.slice(0, slashIdx), filename: text.slice(slashIdx + 1), type };
    }
    return { subfolder: "", filename: text, type };
}

function parseViewUrl(src) {
    if (!src || typeof src !== "string") return null;
    if (src.startsWith("data:")) return { data_url: src };
    try {
        const url = new URL(src, window.location.origin);
        const filename = url.searchParams.get("filename");
        if (filename) {
            return {
                filename,
                subfolder: url.searchParams.get("subfolder") || "",
                type: url.searchParams.get("type") || "input",
            };
        }
    } catch (_) {
        // Ignore parse error
    }
    return null;
}

function mediaElementToDataUrl(el) {
    if (!el) return null;
    try {
        if (el.tagName === "VIDEO") {
            if (el.readyState < 2 || !el.videoWidth || !el.videoHeight) return null;
            const c = document.createElement("canvas");
            c.width = el.videoWidth;
            c.height = el.videoHeight;
            c.getContext("2d").drawImage(el, 0, 0);
            return c.toDataURL("image/png");
        }
        if (el.tagName === "IMG") {
            if (!el.complete || !el.naturalWidth || !el.naturalHeight) return null;
            const c = document.createElement("canvas");
            c.width = el.naturalWidth;
            c.height = el.naturalHeight;
            c.getContext("2d").drawImage(el, 0, 0);
            return c.toDataURL("image/png");
        }
    } catch (_) {
        return null;
    }
    return null;
}

function findAnnotatedMediaWidget(upNode) {
    if (!upNode?.widgets?.length) return null;
    for (const wName of ["image", "file", "video"]) {
        const w = upNode.widgets.find((item) => item?.name === wName && typeof item.value === "string" && item.value.trim());
        if (!w) continue;
        const parsed = parseAnnotatedPath(w.value);
        if (parsed) {
            return { ...parsed, hasExplicitType: /\s+\[(input|output|temp)\]$/.test(w.value.trim()) };
        }
    }
    return null;
}

function extractMediaFromNode(upNode, onAsyncReady) {
    const app = getApp();
    const nodeOut = app.nodeOutputs?.[String(upNode.id)];
    const annotatedWidget = findAnnotatedMediaWidget(upNode);
    for (const key of ["filmlab_preview", "images", "gifs", "videos"]) {
        if (nodeOut?.[key]?.length) {
            const meta = nodeOut[key][0];
            if (meta?.filename) {
                const sub = meta.subfolder || "";
                const useWidgetType =
                    annotatedWidget?.hasExplicitType &&
                    annotatedWidget.filename === meta.filename &&
                    annotatedWidget.subfolder === sub;
                return {
                    filename: meta.filename,
                    subfolder: sub,
                    type: useWidgetType ? annotatedWidget.type : meta.type || "temp",
                };
            }
        }
    }
    if (upNode.imgs?.length) {
        const imgEl = upNode.imgs[0];
        const parsed = parseViewUrl(imgEl?.src);
        if (parsed) return parsed;
        const dataUrl = mediaElementToDataUrl(imgEl);
        if (dataUrl) return { data_url: dataUrl };
    }
    if (upNode.widgets?.length) {
        for (const w of upNode.widgets) {
            const els = [];
            if (w?.videoEl) els.push(w.videoEl);
            if (w?.imgEl) els.push(w.imgEl);
            if (w?.element instanceof HTMLElement) {
                if (w.element.tagName === "VIDEO" || w.element.tagName === "IMG") els.push(w.element);
                else {
                    const nested = w.element.querySelectorAll?.("video, img");
                    if (nested) els.push(...nested);
                }
            }
            for (const el of els) {
                if (el.tagName === "VIDEO") {
                    const du = mediaElementToDataUrl(el);
                    if (du) return { data_url: du };
                    const parsed = parseViewUrl(el.currentSrc || el.src);
                    if (parsed) return parsed;
                    if (onAsyncReady && !el._filmlabListening) {
                        el._filmlabListening = true;
                        el.addEventListener("loadeddata", () => onAsyncReady(), { once: true });
                    }
                } else if (el.tagName === "IMG") {
                    const parsed = parseViewUrl(el.currentSrc || el.src);
                    if (parsed) return parsed;
                    const du = mediaElementToDataUrl(el);
                    if (du) return { data_url: du };
                }
            }
        }
        if (annotatedWidget) {
            return { filename: annotatedWidget.filename, subfolder: annotatedWidget.subfolder, type: annotatedWidget.type };
        }
    }
    return null;
}

export function getMediaInputLinks(node) {
    const app = getApp();
    if (!node?.inputs?.length || !app.graph?.links) return [];
    const links = [];
    for (const inp of node.inputs) {
        if (!inp || inp.link == null) continue;
        if (inp.name === "mask" || inp.type === "MASK") continue;
        const link = app.graph.links[inp.link];
        if (link) links.push(link);
    }
    return links;
}

export function resolveUpstreamSource(node, onAsyncReady) {
    const app = getApp();
    if (!node || !app.graph) return null;
    const visited = new Set([node.id]);
    const queue = [];
    for (const link of getMediaInputLinks(node)) queue.push({ id: link.origin_id, depth: 1 });
    let hops = 0;
    while (queue.length > 0 && hops < 20) {
        const { id: upId, depth } = queue.shift();
        if (visited.has(upId)) continue;
        visited.add(upId);
        hops++;
        const upNode = app.graph.getNodeById?.(upId);
        if (!upNode) continue;
        const found = extractMediaFromNode(upNode, onAsyncReady);
        if (found) return { ...found, direct: depth === 1 };
        for (const upLink of getMediaInputLinks(upNode)) {
            if (!visited.has(upLink.origin_id)) queue.push({ id: upLink.origin_id, depth: depth + 1 });
        }
    }
    return null;
}

export function collectUpstreamNodeIds(node) {
    const app = getApp();
    const ids = new Set();
    if (!node || !app.graph) return ids;
    const queue = [];
    for (const link of getMediaInputLinks(node)) queue.push(link.origin_id);
    while (queue.length > 0 && ids.size < 24) {
        const upId = queue.shift();
        if (ids.has(upId) || upId === node.id) continue;
        ids.add(upId);
        const upNode = app.graph.getNodeById?.(upId);
        if (upNode) {
            for (const upLink of getMediaInputLinks(upNode)) queue.push(upLink.origin_id);
        }
    }
    return ids;
}

function collectNodeParams(node) {
    const params = { ...(node?.properties?.filmlabVirtualWidgets || {}) };
    if (!node?.widgets) return params;
    for (const w of node.widgets) {
        if (!w || !w.name || w.name === "filmlab_editor_bar" || w.name === "filmlab_preview") continue;
        params[w.name] = w.value;
    }
    return params;
}

function computeImageClickNormalized(imgEl, clientX, clientY) {
    const rect = imgEl.getBoundingClientRect();
    const nw = imgEl.naturalWidth || 1;
    const nh = imgEl.naturalHeight || 1;
    if (rect.width <= 0 || rect.height <= 0) return { cx: 0.5, cy: 0.5 };
    const boxAspect = rect.width / rect.height;
    const imgAspect = nw / nh;
    let drawW = rect.width;
    let drawH = rect.height;
    let offsetX = 0;
    let offsetY = 0;
    if (imgAspect > boxAspect) {
        drawH = rect.width / imgAspect;
        offsetY = (rect.height - drawH) * 0.5;
    } else {
        drawW = rect.height * imgAspect;
        offsetX = (rect.width - drawW) * 0.5;
    }
    const relX = (clientX - rect.left - offsetX) / Math.max(drawW, 1);
    const relY = (clientY - rect.top - offsetY) / Math.max(drawH, 1);
    return { cx: Math.min(1.0, Math.max(0.0, relX)), cy: Math.min(1.0, Math.max(0.0, relY)) };
}

function writeWidgetValue(node, w, value, fireCallback = true) {
    if (!w) return;
    w.value = value;
    if (w.inputEl) {
        if (w.inputEl.type === "checkbox") w.inputEl.checked = Boolean(value);
        else w.inputEl.value = value;
    }
    if (fireCallback && typeof w.callback === "function") {
        w.callback(value);
    }
    if (typeof node.onWidgetChanged === "function") {
        node.onWidgetChanged(w.name, value, undefined, w);
    }
}

export function attachFilmLabNode(node) {
    if (node._filmlabAttached) return;
    node._filmlabAttached = true;
    const app = getApp();
    const api = getApi();
    ensureStudioStyles();

    node.properties = node.properties || {};
    if (typeof node.properties.filmlabMatchStockGrain !== "boolean") {
        node.properties.filmlabMatchStockGrain = false;
    }
    if (!node.properties.filmlabVirtualWidgets || typeof node.properties.filmlabVirtualWidgets !== "object") {
        node.properties.filmlabVirtualWidgets = {};
    }

    const state = {
        mode: "fit",
        cx: 0.5,
        cy: 0.5,
        bypass: false,
        ownOutput: null,
        inputCacheId: null,
        expiredCacheIds: new Set(),
        lastExecutedPromptId: null,
        pendingPromptId: null,
        fetchSafetyTimer: null,
        fetchingUpstream: false,
        removed: false,
        origWidth: 0,
        origHeight: 0,
        lastShowAdvanced: isShowAdvancedEnabled(node),
        bulkUpdatingDepth: 0,
        _updatingFromStudio: false,
        _closeStudio: null,
        _onExternalRefresh: null,
        _onSyncHeader: null,
    };

    function withBulkUpdate(fn) {
        state.bulkUpdatingDepth += 1;
        try {
            return fn();
        } finally {
            state.bulkUpdatingDepth = Math.max(0, state.bulkUpdatingDepth - 1);
        }
    }

    const bar = document.createElement("div");
    bar.className = "filmlab-node-bar";

    const openBtn = document.createElement("button");
    openBtn.type = "button";
    openBtn.className = "filmlab-node-open-btn";
    openBtn.textContent = "Open Editor";
    openBtn.title = "Open Fullscreen FilmLab Studio v2";

    const statusSpinner = document.createElement("span");
    statusSpinner.className = "fl-spinner fl-spinner-sm";
    statusSpinner.setAttribute("aria-hidden", "true");
    statusSpinner.style.display = "none";

    const statusEl = document.createElement("span");
    statusEl.className = "filmlab-node-status";

    const fetchBtn = document.createElement("button");
    fetchBtn.type = "button";
    fetchBtn.className = "filmlab-node-fetch-btn";
    fetchBtn.textContent = "Fetch";
    fetchBtn.title = "Fetch preview frame from upstream (Shift+Click runs upstream nodes)";

    bar.append(openBtn, statusSpinner, statusEl, fetchBtn);

    if (Array.isArray(node.widgets)) {
        for (const w of node.widgets) {
            if (!w || w.name === "filmlab_editor_bar") continue;
            if (w._filmlabInitialValue === undefined) w._filmlabInitialValue = w.value;
        }
    }

    const domWidget = node.addDOMWidget("filmlab_editor_bar", "custom", bar, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => EDITOR_BAR_HEIGHT,
        getMaxHeight: () => EDITOR_BAR_HEIGHT + 4,
        getHeight: () => EDITOR_BAR_HEIGHT,
    });
    if (domWidget) {
        domWidget.computeSize = (width) => [Math.max(DEFAULT_NODE_WIDTH, width || DEFAULT_NODE_WIDTH), EDITOR_BAR_HEIGHT];
        const idx = node.widgets.indexOf(domWidget);
        if (idx > 0) {
            node.widgets.splice(idx, 1);
            node.widgets.unshift(domWidget);
        }
    }

    function updateStatusBar() {
        const stock = node.widgets?.find((w) => w?.name === "film_stock")?.value || "Kodak Vision3 500T";
        const fmt = node.widgets?.find((w) => w?.name === "film_format")?.value || "35mm 4-Perf";
        const outW = node.widgets?.find((w) => w?.name === "output_space")?.value || "sRGB";
        const inW = node.widgets?.find((w) => w?.name === "input_space")?.value || "Auto (Detect)";
        const effOut = !outW || outW === "Match Input" ? inW : outW;
        const nonSrgbOut = effOut && effOut !== "sRGB" && effOut !== "Auto (Detect)";
        statusEl.className = nonSrgbOut ? "filmlab-node-status warn" : "filmlab-node-status";
        if (state.fetchingUpstream) {
            statusSpinner.style.display = "inline-block";
            statusEl.textContent = "Fetching...";
        } else if (nonSrgbOut) {
            statusSpinner.style.display = "none";
            statusEl.textContent = `${stock} · OUT: ${effOut}`;
        } else {
            statusSpinner.style.display = "none";
            statusEl.textContent = `${stock} · ${fmt}`;
        }
        fetchBtn.textContent = state.fetchingUpstream ? "..." : "Fetch";
        fetchBtn.disabled = Boolean(state.fetchingUpstream);
        state._onSyncHeader?.();
    }

    function computeVisibleWidgetsHeight(curW) {
        let sum = 76;
        if (!Array.isArray(node.widgets)) return sum;
        const nodeW = curW || node.size?.[0] || DEFAULT_NODE_WIDTH;
        const showAdv = isShowAdvancedEnabled(node);
        for (const w of node.widgets) {
            if (!w || w === domWidget || w.hidden || w.options?.hidden) continue;
            if (w.type === "hidden") continue;
            if (isWidgetAdvancedHidden(w, showAdv)) continue;
            let h = 24;
            if (typeof w.computeSize === "function") {
                const sz = w.computeSize(nodeW);
                if (Array.isArray(sz)) {
                    if (sz[1] <= 0) continue;
                    h = sz[1];
                }
            } else if (typeof w.computedHeight === "number" && w.computedHeight > 0) {
                h = w.computedHeight;
            }
            sum += h + 5;
        }
        return sum;
    }

    function relayoutNodeSize(ensureMinWidth = false) {
        const curW = Math.max(ensureMinWidth ? DEFAULT_NODE_WIDTH : 320, node.size?.[0] || DEFAULT_NODE_WIDTH);
        const targetH = Math.max(200, computeVisibleWidgetsHeight(curW) + EDITOR_BAR_HEIGHT + 12);
        node.setSize?.([curW, targetH]);
        app.graph?.setDirtyCanvas?.(true, true);
    }

    function syncSectionVisibility() {
        if (!Array.isArray(node.widgets)) return;
        let changed = false;
        for (const [toggleName, children] of Object.entries(SECTION_CHILDREN)) {
            const tw = node.widgets.find((w) => w?.name === toggleName);
            const vw = node.properties?.filmlabVirtualWidgets?.[toggleName];
            const enabled = tw ? Boolean(tw.value) : vw !== undefined ? Boolean(vw) : true;
            for (const childName of children) {
                const cw = node.widgets.find((w) => w?.name === childName);
                if (!cw) continue;
                if (Boolean(cw.disabled) !== !enabled) changed = true;
                cw.disabled = !enabled;
            }
        }
        if (changed) app.graph?.setDirtyCanvas?.(true, true);
    }

    function snapshotWatchedWidgets() {
        const pw = node.widgets?.find((cw) => cw?.name === "optics_preset");
        state.lastOpticsPreset = pw ? pw.value : "Modern Cinema (Clean)";
        state.lastOpticsSnapshot = {};
        for (const field of OPTICS_PRESET_FIELDS) {
            const fw = node.widgets?.find((cw) => cw?.name === field);
            if (fw) state.lastOpticsSnapshot[field] = fw.value;
        }
        state.lastGrainSnapshot = {};
        for (const field of STOCK_GRAIN_FIELDS) {
            const gw = node.widgets?.find((cw) => cw?.name === field);
            if (gw) state.lastGrainSnapshot[field] = gw.value;
        }
        const sw = node.widgets?.find((cw) => cw?.name === "film_stock");
        state.lastFilmStock = sw ? sw.value : "Kodak Vision3 500T";
    }
    snapshotWatchedWidgets();

    function applyStockGrainToSliders(stockName) {
        const cfg = STOCK_GRAIN_PRESETS[stockName];
        if (!cfg || !Array.isArray(node.widgets)) return false;
        withBulkUpdate(() => {
            for (const [k, v] of Object.entries(cfg)) {
                const tw = node.widgets.find((cw) => cw?.name === k);
                if (tw) {
                    writeWidgetValue(node, tw, v, true);
                    state.lastGrainSnapshot[k] = v;
                }
            }
            node.setDirtyCanvas?.(true, true);
            app.graph?.setDirtyCanvas?.(true, true);
        });
        return true;
    }

    function applyOpticsPresetToSliders(presetName) {
        const cfg = OPTICS_PRESETS[presetName];
        state.lastOpticsPreset = presetName;
        if (!cfg || Object.keys(cfg).length === 0 || !Array.isArray(node.widgets)) return false;
        withBulkUpdate(() => {
            for (const [k, v] of Object.entries(cfg)) {
                const tw = node.widgets.find((cw) => cw?.name === k);
                if (tw) {
                    writeWidgetValue(node, tw, v, true);
                    state.lastOpticsSnapshot[k] = v;
                }
            }
            node.setDirtyCanvas?.(true, true);
            app.graph?.setDirtyCanvas?.(true, true);
        });
        return true;
    }

    function syncPresetChangeFromWidget(wName, wVal) {
        if (wName === "film_stock") {
            state.lastFilmStock = wVal;
            if (node.properties.filmlabMatchStockGrain) {
                applyStockGrainToSliders(wVal);
            }
            updateStatusBar();
            return true;
        }
        if (wName === "optics_preset") {
            applyOpticsPresetToSliders(wVal);
            return true;
        }
        if (STOCK_GRAIN_FIELDS.has(wName)) {
            state.lastGrainSnapshot[wName] = wVal;
            if (node.properties.filmlabMatchStockGrain) {
                node.properties.filmlabMatchStockGrain = false;
                node.setDirtyCanvas?.(true, true);
                app.graph?.setDirtyCanvas?.(true, true);
            }
            return false;
        }
        if (OPTICS_PRESET_FIELDS.has(wName)) {
            state.lastOpticsSnapshot[wName] = wVal;
            const pw = node.widgets?.find((cw) => cw?.name === "optics_preset");
            if (pw && pw.value !== "Custom (Manual)") {
                withBulkUpdate(() => {
                    writeWidgetValue(node, pw, "Custom (Manual)", false);
                    state.lastOpticsPreset = "Custom (Manual)";
                    node.setDirtyCanvas?.(true, true);
                    app.graph?.setDirtyCanvas?.(true, true);
                });
            }
        }
        return false;
    }

    function setWidgetValueFromExternal(name, value) {
        const w = node.widgets?.find((cw) => cw?.name === name);
        if (!w) {
            node.properties = node.properties || {};
            node.properties.filmlabVirtualWidgets = node.properties.filmlabVirtualWidgets || {};
            node.properties.filmlabVirtualWidgets[name] = value;
            if (Object.prototype.hasOwnProperty.call(SECTION_CHILDREN, name)) {
                syncSectionVisibility();
            }
            updateStatusBar();
            node.setDirtyCanvas?.(true, true);
            app.graph?.setDirtyCanvas?.(true, true);
            return;
        }
        state._updatingFromStudio = true;
        try {
            withBulkUpdate(() => {
                writeWidgetValue(node, w, value, true);
                syncPresetChangeFromWidget(name, value);
                if (Object.prototype.hasOwnProperty.call(SECTION_CHILDREN, name)) {
                    syncSectionVisibility();
                }
                updateStatusBar();
            });
            node.setDirtyCanvas?.(true, true);
            app.graph?.setDirtyCanvas?.(true, true);
        } finally {
            state._updatingFromStudio = false;
        }
    }

    function getMatchStockGrain() {
        return Boolean(node.properties.filmlabMatchStockGrain);
    }

    function setMatchStockGrain(enabled) {
        node.properties.filmlabMatchStockGrain = Boolean(enabled);
        if (enabled) {
            const curStock = node.widgets?.find((w) => w?.name === "film_stock")?.value || "Kodak Vision3 500T";
            applyStockGrainToSliders(curStock);
        }
    }

    function clearInputCache() {
        if (state.inputCacheId) state.expiredCacheIds.add(state.inputCacheId);
        state.inputCacheId = null;
    }

    function hydrateOwnOutputFromApp() {
        const fetchSinkId = getFetchSinkId(node.id);
        const ownOut =
            app.nodeOutputs?.[String(node.id)]?.filmlab_preview?.[0] ||
            app.nodeOutputs?.[fetchSinkId]?.filmlab_preview?.[0];
        if (ownOut) {
            state.ownOutput = ownOut;
            const cid = ownOut.input_cache_id;
            if (cid && !state.expiredCacheIds.has(cid)) {
                state.inputCacheId = cid;
            }
        }
        return ownOut || null;
    }

    function getDirectMediaOriginNode() {
        const links = getMediaInputLinks(node);
        if (!links.length) return null;
        return app.graph?.getNodeById?.(links[0].origin_id) || null;
    }

    function getActiveSource() {
        const upstreamSrc = resolveUpstreamSource(node, () => state._onExternalRefresh?.());
        const hasInputLinks = getMediaInputLinks(node).length > 0;
        if (!hasInputLinks) {
            state.inputCacheId = null;
            return upstreamSrc || state.ownOutput;
        }
        if (!state.inputCacheId) hydrateOwnOutputFromApp();
        return state.inputCacheId ? { cache_id: state.inputCacheId } : upstreamSrc || state.ownOutput;
    }

    function buildPreviewParamsForSource(source) {
        const params = collectNodeParams(node);
        const usingCacheId = Boolean(source?.cache_id);
        if (
            !usingCacheId &&
            source &&
            source.direct === false &&
            params.input_space &&
            params.input_space !== "sRGB" &&
            params.input_space !== "Auto (Detect)"
        ) {
            params.input_space = "sRGB";
        }
        return params;
    }

    async function fetchUpstreamFrame(forceQueue = false) {
        if (state.fetchingUpstream || state.removed) return false;
        const hasLinks = getMediaInputLinks(node).length > 0;
        const upstreamSrc = resolveUpstreamSource(node);
        const directNode = getDirectMediaOriginNode();
        const directCls = directNode?.comfyClass || directNode?.type || "";
        const isPlainLoader = PLAIN_MEDIA_LOADER_CLASSES.has(directCls);
        const needsQueue =
            forceQueue ||
            (hasLinks && (!upstreamSrc || upstreamSrc.direct === false || !isPlainLoader));
        if (!needsQueue || !hasLinks) {
            updateStatusBar();
            state._onExternalRefresh?.();
            return false;
        }
        state.fetchingUpstream = true;
        state.pendingPromptId = null;
        updateStatusBar();
        if (state.fetchSafetyTimer) {
            clearTimeout(state.fetchSafetyTimer);
            state.fetchSafetyTimer = null;
        }
        let queued = false;
        try {
            if (typeof app.graphToPrompt === "function" && typeof api.queuePrompt === "function") {
                const [prompt, caps] = await Promise.all([
                    app.graphToPrompt(),
                    detectFetchNodes(api),
                ]);
                if (state.removed) return false;
                const fetchPlan = caps.hasFetchSink
                    ? buildSingleFrameFetchPrompt(prompt.output, node.id, {
                          supportsVideoFrameLoader: caps.hasVideoFrameLoader,
                      })
                    : null;
                const promptPayload = fetchPlan
                    ? { output: fetchPlan.output, workflow: {} }
                    : { output: prompt.output, workflow: prompt.workflow };
                const targets = fetchPlan ? [fetchPlan.targetId] : [String(node.id)];
                const res = await api.queuePrompt(0, promptPayload, {
                    partialExecutionTargets: targets,
                });
                state.pendingPromptId = res?.prompt_id || null;
                queued = true;
            } else if (typeof app.queuePrompt === "function") {
                await app.queuePrompt(0, 1);
                queued = true;
            }
            if (queued && !state.removed) {
                state.fetchSafetyTimer = setTimeout(() => {
                    if (state.fetchingUpstream && !state.removed) {
                        state.fetchingUpstream = false;
                        state.pendingPromptId = null;
                        state.fetchSafetyTimer = null;
                        hydrateOwnOutputFromApp();
                        updateStatusBar();
                        state._onExternalRefresh?.();
                    }
                }, 60000);
            } else if (!state.removed) {
                state.fetchingUpstream = false;
                updateStatusBar();
            }
            return queued;
        } catch (err) {
            state.fetchingUpstream = false;
            state.pendingPromptId = null;
            updateStatusBar();
            return false;
        }
    }

    function resetAllDefaults() {
        if (!Array.isArray(node.widgets)) return;
        withBulkUpdate(() => {
            for (const w of node.widgets) {
                if (!w || w === domWidget || w.name === "filmlab_editor_bar") continue;
                const targetVal = Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, w.name)
                    ? DEFAULT_PARAMS[w.name]
                    : w._filmlabInitialValue;
                if (targetVal !== undefined) writeWidgetValue(node, w, targetVal, true);
            }
            node.properties.filmlabMatchStockGrain = false;
            node.properties.filmlabVirtualWidgets = {};
            state.bypass = false;
            snapshotWatchedWidgets();
            syncSectionVisibility();
            updateStatusBar();
            relayoutNodeSize(false);
        });
    }

    function openEditor() {
        openFullscreenStudio(node, state, {
            getActiveSource,
            clearInputCache,
            buildPreviewParams: buildPreviewParamsForSource,
            setWidgetValue: setWidgetValueFromExternal,
            fetchUpstream: fetchUpstreamFrame,
            resetDefaults: resetAllDefaults,
            getMatchStockGrain,
            setMatchStockGrain,
            computeClickNorm: computeImageClickNormalized,
        });
    }

    openBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        openEditor();
    });
    fetchBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        fetchUpstreamFrame(Boolean(ev.shiftKey));
    });

    if (Array.isArray(node.widgets)) {
        for (const w of node.widgets) {
            if (!w || w === domWidget || w.name === "filmlab_editor_bar") continue;
            const origCb = w.callback;
            const isToggle = Object.prototype.hasOwnProperty.call(SECTION_CHILDREN, w.name);
            w.callback = function (...args) {
                const res = origCb?.apply(this, args);
                if (state.bulkUpdatingDepth === 0) {
                    syncPresetChangeFromWidget(w.name, w.value);
                    if (isToggle) syncSectionVisibility();
                    updateStatusBar();
                    if (!state._updatingFromStudio) state._onExternalRefresh?.();
                }
                return res;
            };
        }
    }

    const pollTimer = setInterval(() => {
        if (state.bulkUpdatingDepth > 0 || !Array.isArray(node.widgets)) return;
        const showAdv = isShowAdvancedEnabled(node);
        if (showAdv !== state.lastShowAdvanced) {
            state.lastShowAdvanced = showAdv;
            relayoutNodeSize(false);
        }
        let changed = false;
        const sw = node.widgets.find((cw) => cw?.name === "film_stock");
        if (sw && sw.value !== state.lastFilmStock) {
            syncPresetChangeFromWidget("film_stock", sw.value);
            changed = true;
        }
        const pw = node.widgets.find((cw) => cw?.name === "optics_preset");
        if (pw && pw.value !== state.lastOpticsPreset) {
            syncPresetChangeFromWidget("optics_preset", pw.value);
            changed = true;
        }
        for (const field of OPTICS_PRESET_FIELDS) {
            const fw = node.widgets.find((cw) => cw?.name === field);
            if (fw && state.lastOpticsSnapshot[field] !== undefined && fw.value !== state.lastOpticsSnapshot[field]) {
                syncPresetChangeFromWidget(field, fw.value);
                changed = true;
                break;
            }
        }
        for (const field of STOCK_GRAIN_FIELDS) {
            const gw = node.widgets.find((cw) => cw?.name === field);
            if (gw && state.lastGrainSnapshot[field] !== undefined && gw.value !== state.lastGrainSnapshot[field]) {
                syncPresetChangeFromWidget(field, gw.value);
                changed = true;
                break;
            }
        }
        if (changed) state._onExternalRefresh?.();
        updateStatusBar();
    }, 250);

    const origComputeSize = node.computeSize;
    node.computeSize = function (out) {
        const res = origComputeSize ? origComputeSize.apply(this, arguments) : [DEFAULT_NODE_WIDTH, 320];
        const curW = Math.max(DEFAULT_NODE_WIDTH, out?.[0] || res?.[0] || DEFAULT_NODE_WIDTH);
        return [curW, Math.max(200, computeVisibleWidgetsHeight(curW) + EDITOR_BAR_HEIGHT + 12)];
    };

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        const res = origOnConfigure?.apply(this, arguments);
        setTimeout(() => {
            snapshotWatchedWidgets();
            state.lastShowAdvanced = isShowAdvancedEnabled(node);
            syncSectionVisibility();
            relayoutNodeSize(true);
            updateStatusBar();
            state._onExternalRefresh?.();
        }, 20);
        return res;
    };

    const origConn = node.onConnectionsChange;
    node.onConnectionsChange = function (side, slot, connect) {
        const res = origConn?.apply(this, arguments);
        if (side === 1) {
            state.inputCacheId = null;
            if (!connect) {
                state.ownOutput = null;
                state.mode = "fit";
            }
            updateStatusBar();
            state._onExternalRefresh?.();
        }
        return res;
    };

    function finishPendingFetch(refreshStudio = false) {
        state.fetchingUpstream = false;
        state.pendingPromptId = null;
        if (state.fetchSafetyTimer) {
            clearTimeout(state.fetchSafetyTimer);
            state.fetchSafetyTimer = null;
        }
        updateStatusBar();
        if (refreshStudio) state._onExternalRefresh?.();
    }

    function applyExecutedOutput(output, promptId = null) {
        if (promptId) state.lastExecutedPromptId = promptId;
        const list = output?.filmlab_preview || output?.images;
        if (list?.length) {
            state.ownOutput = list[0];
            const cid = list[0]?.input_cache_id || null;
            if (cid) state.expiredCacheIds.delete(cid);
            state.inputCacheId = cid;
        } else {
            hydrateOwnOutputFromApp();
        }
        finishPendingFetch(true);
    }

    const origOnExecuted = node.onExecuted;
    node.onExecuted = function (msg) {
        const res = origOnExecuted?.apply(this, arguments);
        applyExecutedOutput(msg);
        return res;
    };

    const origRemoved = node.onRemoved;
    node.onRemoved = function () {
        state.removed = true;
        clearInterval(pollTimer);
        if (state.fetchSafetyTimer) {
            clearTimeout(state.fetchSafetyTimer);
            state.fetchSafetyTimer = null;
        }
        state._closeStudio?.();
        state._onExternalRefresh = null;
        state._onSyncHeader = null;
        return origRemoved?.apply(this, arguments);
    };

    node._filmlabFetchNodeId = getFetchSinkId(node.id);
    node._filmlabOnExecutedOutput = applyExecutedOutput;
    node._filmlabOnAncestorExecuted = (promptId = null) => {
        if (promptId && state.lastExecutedPromptId === promptId) return;
        clearInputCache();
        updateStatusBar();
        state._onExternalRefresh?.();
    };
    node._filmlabOnExecutionComplete = (promptId = null, isError = false) => {
        if (state.pendingPromptId && promptId && state.pendingPromptId !== promptId) return;
        if (!isError) {
            if (promptId) state.lastExecutedPromptId = promptId;
            hydrateOwnOutputFromApp();
        }
        finishPendingFetch(true);
    };
    node._filmlabInvalidateInputCache = () => {
        clearInputCache();
    };
    node._filmlabScheduleRefresh = () => {
        updateStatusBar();
        state._onExternalRefresh?.();
    };
    node._filmlabOpenEditor = openEditor;

    relayoutNodeSize(true);
    syncSectionVisibility();
    updateStatusBar();
    setTimeout(() => {
        relayoutNodeSize(true);
        syncSectionVisibility();
        updateStatusBar();
    }, 80);
}
