import { getApi, getApp } from "./runtime.js";
import {
    ADVANCED_WIDGET_NAMES,
    DEFAULT_NODE_WIDTH,
    DEFAULT_PARAMS,
    EDITOR_BAR_HEIGHT,
    OPTICS_PRESETS,
    OPTICS_PRESET_FIELDS,
    PARAM_SPECS,
    PICKER_DEFS,
    SECTION_CHILDREN,
    STOCK_GRAIN_FIELDS,
    STUDIO_COLUMNS,
    getStockGrainConfig,
    registerDynamicStockPresets,
} from "./constants.js";
import {
    PLAIN_MEDIA_LOADER_CLASSES,
    collectNodeParams,
    collectUpstreamNodeIds,
    computeImageClickNormalized,
    detectFetchNodes,
    getMediaInputLinks,
    resolveUpstreamSource,
    writeWidgetValue,
} from "./media_source.js";
import { openFullscreenStudio } from "./studio_modal.js";
import { ensureStudioStyles } from "./studio_styles.js";
import { buildSingleFrameFetchPrompt, getFetchSinkId } from "./fetch_graph.js";

export { collectUpstreamNodeIds };

let _presetsHydrationPromise = null;

function ensurePresetsHydrated(api, onDone) {
    if (!_presetsHydrationPromise) {
        _presetsHydrationPromise = (async () => {
            try {
                const fetcher = typeof api?.fetchApi === "function"
                    ? (p) => api.fetchApi(p)
                    : (p) => fetch(p);
                const resp = await fetcher("/filmlab/presets");
                if (!resp?.ok) return null;
                const data = await resp.json();
                const presets = data?.presets || [];
                if (Array.isArray(presets) && presets.length) {
                    registerDynamicStockPresets(presets);
                    const names = presets.map((p) => p.name).filter(Boolean);
                    if (names.length) {
                        if (PICKER_DEFS.film_stock) PICKER_DEFS.film_stock.count = names.length;
                        if (PARAM_SPECS.film_stock) PARAM_SPECS.film_stock.options = names;
                    }
                    return presets;
                }
            } catch (_) {
                _presetsHydrationPromise = null;
            }
            return null;
        })();
    }
    _presetsHydrationPromise.then((presets) => {
        if (presets && typeof onDone === "function") onDone(presets);
    });
    return _presetsHydrationPromise;
}

function isShowAdvancedEnabled(node) {
    return Boolean(node?.showAdvanced || node?.properties?.showAdvanced);
}

function isWidgetAdvancedHidden(w, showAdv) {
    if (!w || showAdv) return false;
    return Boolean(w.advanced || w.options?.advanced || ADVANCED_WIDGET_NAMES.has(w.name));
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
        compareMode: "film",
        splitPos: 0.5,
        previewMotion: false,
        previewFrame: 0,
        rawOutputSignal: false,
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

    const findWidget = (name) => node.widgets?.find((cw) => cw?.name === name) || null;

    function readParamValue(name) {
        const w = findWidget(name);
        if (w) return w.value;
        const vw = node.properties?.filmlabVirtualWidgets;
        if (vw && Object.prototype.hasOwnProperty.call(vw, name)) return vw[name];
        return DEFAULT_PARAMS[name];
    }

    function writeParamValue(name, value, fireCallback = true) {
        const w = findWidget(name);
        node.properties = node.properties || {};
        node.properties.filmlabVirtualWidgets = node.properties.filmlabVirtualWidgets || {};
        if (w) {
            writeWidgetValue(node, w, value, fireCallback);
            if (Object.prototype.hasOwnProperty.call(node.properties.filmlabVirtualWidgets, name)) {
                delete node.properties.filmlabVirtualWidgets[name];
            }
        } else {
            node.properties.filmlabVirtualWidgets[name] = value;
        }
    }

    const bar = document.createElement("div");
    bar.className = "filmlab-node-bar";

    const openBtn = document.createElement("button");
    openBtn.type = "button";
    openBtn.className = "filmlab-node-open-btn";
    openBtn.textContent = "Open Studio 2.0";
    openBtn.title = "Open Fullscreen FilmLab Studio 2.0";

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
        const stock = readParamValue("film_stock") || "Kodak Vision3 500T";
        const fmt = readParamValue("film_format") || "35mm 4-Perf";
        const outW = readParamValue("output_space") || "sRGB";
        const inW = readParamValue("input_space") || "Auto (Detect)";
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
            const enabled = Boolean(readParamValue(toggleName));
            for (const childName of children) {
                const cw = findWidget(childName);
                if (!cw) continue;
                if (Boolean(cw.disabled) !== !enabled) changed = true;
                cw.disabled = !enabled;
            }
        }
        if (changed) app.graph?.setDirtyCanvas?.(true, true);
    }

    function snapshotWatchedWidgets() {
        state.lastOpticsPreset = readParamValue("optics_preset") ?? "Modern Cinema (Clean)";
        state.lastOpticsSnapshot = {};
        for (const field of OPTICS_PRESET_FIELDS) {
            const fw = findWidget(field);
            if (fw) state.lastOpticsSnapshot[field] = fw.value;
        }
        state.lastGrainSnapshot = {};
        for (const field of STOCK_GRAIN_FIELDS) {
            const gw = findWidget(field);
            if (gw) state.lastGrainSnapshot[field] = gw.value;
        }
        state.lastFilmStock = readParamValue("film_stock") ?? "Kodak Vision3 500T";
    }
    snapshotWatchedWidgets();

    function applyStockGrainToSliders(stockName) {
        const cfg = getStockGrainConfig(stockName);
        if (!cfg) return false;
        withBulkUpdate(() => {
            for (const [k, v] of Object.entries(cfg)) {
                writeParamValue(k, v, true);
                state.lastGrainSnapshot[k] = v;
            }
            node.setDirtyCanvas?.(true, true);
            app.graph?.setDirtyCanvas?.(true, true);
        });
        return true;
    }

    function applyOpticsPresetToSliders(presetName) {
        const cfg = OPTICS_PRESETS[presetName];
        state.lastOpticsPreset = presetName;
        if (!cfg || Object.keys(cfg).length === 0) return false;
        withBulkUpdate(() => {
            for (const [k, v] of Object.entries(cfg)) {
                writeParamValue(k, v, true);
                state.lastOpticsSnapshot[k] = v;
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
            if (readParamValue("optics_preset") !== "Custom (Manual)") {
                withBulkUpdate(() => {
                    writeParamValue("optics_preset", "Custom (Manual)", false);
                    state.lastOpticsPreset = "Custom (Manual)";
                    node.setDirtyCanvas?.(true, true);
                    app.graph?.setDirtyCanvas?.(true, true);
                });
            }
        }
        return false;
    }

    function setWidgetValueFromExternal(name, value) {
        state._updatingFromStudio = true;
        try {
            withBulkUpdate(() => {
                writeParamValue(name, value, true);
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

    function captureParamSnapshot() {
        const params = {};
        for (const key of Object.keys(DEFAULT_PARAMS)) {
            params[key] = readParamValue(key);
        }
        return { params, matchStockGrain: Boolean(node.properties.filmlabMatchStockGrain) };
    }

    function applyParamSnapshot(snapshot) {
        if (!snapshot || !snapshot.params) return;
        state._updatingFromStudio = true;
        try {
            withBulkUpdate(() => {
                for (const [k, v] of Object.entries(snapshot.params)) {
                    if (Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, k) && v !== undefined) {
                        writeParamValue(k, v, true);
                    }
                }
                node.properties.filmlabMatchStockGrain = Boolean(snapshot.matchStockGrain);
                snapshotWatchedWidgets();
                syncSectionVisibility();
                updateStatusBar();
            });
            node.setDirtyCanvas?.(true, true);
            app.graph?.setDirtyCanvas?.(true, true);
        } finally {
            state._updatingFromStudio = false;
        }
    }

    function resetStageDefaults(colId) {
        const colDef = STUDIO_COLUMNS.find((c) => c.id === colId);
        if (!colDef) return false;
        const keys = new Set();
        if (colDef.toggle) keys.add(colDef.toggle);
        for (const spec of [...colDef.basic, ...colDef.advanced]) {
            if (Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, spec.name)) {
                keys.add(spec.name);
            }
        }
        state._updatingFromStudio = true;
        try {
            withBulkUpdate(() => {
                for (const k of keys) {
                    writeParamValue(k, DEFAULT_PARAMS[k], true);
                }
                if (colId === "grain") {
                    node.properties.filmlabMatchStockGrain = false;
                }
                snapshotWatchedWidgets();
                syncSectionVisibility();
                updateStatusBar();
            });
            node.setDirtyCanvas?.(true, true);
            app.graph?.setDirtyCanvas?.(true, true);
        } finally {
            state._updatingFromStudio = false;
        }
        return true;
    }

    function getMatchStockGrain() {
        return Boolean(node.properties.filmlabMatchStockGrain);
    }

    function setMatchStockGrain(enabled) {
        node.properties.filmlabMatchStockGrain = Boolean(enabled);
        if (enabled) {
            const curStock = readParamValue("film_stock") || "Kodak Vision3 500T";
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
        const params = { ...DEFAULT_PARAMS, ...collectNodeParams(node) };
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
        withBulkUpdate(() => {
            node.properties.filmlabVirtualWidgets = {};
            for (const [k, v] of Object.entries(DEFAULT_PARAMS)) {
                writeParamValue(k, v, true);
            }
            node.properties.filmlabMatchStockGrain = false;
            state.bypass = false;
            state.compareMode = "film";
            snapshotWatchedWidgets();
            syncSectionVisibility();
            updateStatusBar();
            relayoutNodeSize(false);
        });
    }

    function syncStockWidgetOptions(presets) {
        if (!Array.isArray(presets) || !presets.length) return;
        const names = presets.map((p) => p.name).filter(Boolean);
        const sw = findWidget("film_stock");
        if (sw && sw.options && names.length) {
            sw.options.values = names;
        }
        if (PICKER_DEFS.film_stock && names.length) {
            PICKER_DEFS.film_stock.count = names.length;
        }
        if (PARAM_SPECS.film_stock && names.length) {
            PARAM_SPECS.film_stock.options = names;
        }
        state._onSyncHeader?.();
    }

    function openEditor() {
        ensurePresetsHydrated(api, syncStockWidgetOptions);
        openFullscreenStudio(node, state, {
            getActiveSource,
            clearInputCache,
            buildPreviewParams: buildPreviewParamsForSource,
            getParamValue: readParamValue,
            setWidgetValue: setWidgetValueFromExternal,
            fetchUpstream: fetchUpstreamFrame,
            resetDefaults: resetAllDefaults,
            resetStageDefaults,
            captureSnapshot: captureParamSnapshot,
            applySnapshot: applyParamSnapshot,
            getMatchStockGrain,
            setMatchStockGrain,
            computeClickNorm: computeImageClickNormalized,
            returnFocusEl: openBtn,
            onPresetsReloaded: syncStockWidgetOptions,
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
        const sw = findWidget("film_stock");
        if (sw && sw.value !== state.lastFilmStock) {
            syncPresetChangeFromWidget("film_stock", sw.value);
            changed = true;
        }
        const pw = findWidget("optics_preset");
        if (pw && pw.value !== state.lastOpticsPreset) {
            syncPresetChangeFromWidget("optics_preset", pw.value);
            changed = true;
        }
        for (const field of OPTICS_PRESET_FIELDS) {
            const fw = findWidget(field);
            if (fw && state.lastOpticsSnapshot[field] !== undefined && fw.value !== state.lastOpticsSnapshot[field]) {
                syncPresetChangeFromWidget(field, fw.value);
                changed = true;
                break;
            }
        }
        for (const field of STOCK_GRAIN_FIELDS) {
            const gw = findWidget(field);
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
            if (state.removed) return;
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
    node._filmlabInvalidateInputCache = () => clearInputCache();
    node._filmlabScheduleRefresh = () => {
        updateStatusBar();
        state._onExternalRefresh?.();
    };
    node._filmlabOpenEditor = openEditor;
    node._filmlabCloseEditor = () => state._closeStudio?.();

    ensurePresetsHydrated(api, syncStockWidgetOptions);
    relayoutNodeSize(true);
    syncSectionVisibility();
    updateStatusBar();
    setTimeout(() => { if (!state.removed) { relayoutNodeSize(true); syncSectionVisibility(); updateStatusBar(); } }, 80);
}
