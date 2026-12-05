import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET_NODES = new Set(["NewsonFilmEmulation"]);

const MIN_EMPTY_HEIGHT = 136;
const MIN_MEDIA_HEIGHT = 176;
const DEFAULT_MEDIA_HEIGHT = 244;

const SECTION_CHILDREN = {
    enable_grain: [
        "quality",
        "grain_mode",
        "grain_radius",
        "grain_strength",
        "grain_dev",
        "sigma_filter",
        "color_correlation",
        "augment_radius_jitter",
        "temporal_seed",
        "constant_planes",
        "backend",
    ],
    enable_halation_gate: [
        "halation_strength",
        "halation_radius",
        "halation_threshold",
        "bloom_strength",
        "highlight_expansion",
        "pre_mtf_blur",
        "gate_weave",
        "scanner_acutance",
    ],
    enable_film_color: [
        "film_stock",
        "color_strength",
        "warmth",
        "subtractive_sat_offset",
        "shadow_toe_offset",
        "black_lift_offset",
        "dither",
    ],
};

const DEFAULT_PARAMS = {
    film_format: "35mm 4-Perf",
    seed: 12345,
    input_space: "sRGB",
    chunk_size: 8,
    enable_grain: true,
    quality: "balanced",
    grain_mode: "dye_clouds",
    grain_radius: 0.11,
    grain_strength: 0.85,
    grain_dev: 0.22,
    sigma_filter: 0.45,
    color_correlation: 0.35,
    augment_radius_jitter: 0.0,
    temporal_seed: "per_frame",
    constant_planes: false,
    backend: "auto",
    enable_halation_gate: true,
    halation_strength: 0.35,
    halation_radius: 28.0,
    halation_threshold: 0.55,
    bloom_strength: 0.10,
    highlight_expansion: 0.80,
    pre_mtf_blur: 0.25,
    gate_weave: 0.15,
    scanner_acutance: 0.15,
    enable_film_color: true,
    film_stock: "Kodak Vision3 500T",
    color_strength: 0.65,
    warmth: 0.0,
    subtractive_sat_offset: 0.0,
    shadow_toe_offset: 0.0,
    black_lift_offset: 0.0,
    dither: "8-bit",
};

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
        return {
            subfolder: text.slice(0, slashIdx),
            filename: text.slice(slashIdx + 1),
            type,
        };
    }
    return {
        subfolder: "",
        filename: text,
        type,
    };
}

function parseViewUrl(src) {
    if (!src || typeof src !== "string") return null;
    if (src.startsWith("data:")) {
        return { data_url: src };
    }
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
        // Ignore URL parse error
    }
    return null;
}

function mediaElementToDataUrl(el) {
    if (!el) return null;
    try {
        if (el.tagName === "VIDEO") {
            if (el.readyState < 2 || !el.videoWidth || !el.videoHeight) return null;
            const canvas = document.createElement("canvas");
            canvas.width = el.videoWidth;
            canvas.height = el.videoHeight;
            canvas.getContext("2d").drawImage(el, 0, 0);
            return canvas.toDataURL("image/png");
        }
        if (el.tagName === "IMG") {
            if (!el.complete || !el.naturalWidth || !el.naturalHeight) return null;
            const canvas = document.createElement("canvas");
            canvas.width = el.naturalWidth;
            canvas.height = el.naturalHeight;
            canvas.getContext("2d").drawImage(el, 0, 0);
            return canvas.toDataURL("image/png");
        }
    } catch (_) {
        return null;
    }
    return null;
}

function extractMediaFromNode(upNode, onAsyncReady) {
    // 1. Execution output cache (Newson*, PreviewImage, SaveImage, VHS, etc.)
    const nodeOut = app.nodeOutputs?.[String(upNode.id)];
    for (const key of ["newson_preview", "images", "gifs", "videos"]) {
        if (nodeOut?.[key]?.length) {
            const meta = nodeOut[key][0];
            if (meta?.filename) {
                return {
                    filename: meta.filename,
                    subfolder: meta.subfolder || "",
                    type: meta.type || "temp",
                };
            }
        }
    }

    // 2. Native node.imgs cache
    if (upNode.imgs?.length) {
        const imgEl = upNode.imgs[0];
        const parsed = parseViewUrl(imgEl?.src);
        if (parsed) return parsed;
        const dataUrl = mediaElementToDataUrl(imgEl);
        if (dataUrl) return { data_url: dataUrl };
    }

    // 3. DOM <video> / <img> elements inside node widgets (e.g. core Load Video, Trim Video, VHS)
    if (upNode.widgets?.length) {
        for (const w of upNode.widgets) {
            const candidateEls = [];
            if (w?.videoEl) candidateEls.push(w.videoEl);
            if (w?.imgEl) candidateEls.push(w.imgEl);
            if (w?.element instanceof HTMLElement) {
                if (w.element.tagName === "VIDEO" || w.element.tagName === "IMG") {
                    candidateEls.push(w.element);
                } else {
                    const nested = w.element.querySelectorAll?.("video, img");
                    if (nested) candidateEls.push(...nested);
                }
            }

            for (const el of candidateEls) {
                if (el.tagName === "VIDEO") {
                    const dataUrl = mediaElementToDataUrl(el);
                    if (dataUrl) return { data_url: dataUrl };
                    const parsed = parseViewUrl(el.currentSrc || el.src);
                    if (parsed) return parsed;
                    if (onAsyncReady && !el._newsonListening) {
                        el._newsonListening = true;
                        el.addEventListener("loadeddata", () => onAsyncReady(), { once: true });
                    }
                } else if (el.tagName === "IMG") {
                    const parsed = parseViewUrl(el.currentSrc || el.src);
                    if (parsed) return parsed;
                    const dataUrl = mediaElementToDataUrl(el);
                    if (dataUrl) return { data_url: dataUrl };
                }
            }
        }

        // 4. Filename widgets ("image", "file", "video") on LoadImage / LoadVideo / VHS
        for (const wName of ["image", "file", "video"]) {
            const w = upNode.widgets.find(
                (item) => item?.name === wName && typeof item.value === "string" && item.value.trim()
            );
            if (w) {
                const parsed = parseAnnotatedPath(w.value);
                if (parsed) return parsed;
            }
        }
    }

    return null;
}

function getMediaInputLinks(node) {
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

function resolveUpstreamSource(node, onAsyncReady) {
    if (!node || !app.graph) return null;
    const visited = new Set([node.id]);
    const queue = [];

    for (const link of getMediaInputLinks(node)) {
        queue.push(link.origin_id);
    }

    let hops = 0;
    while (queue.length > 0 && hops < 16) {
        const upId = queue.shift();
        if (visited.has(upId)) continue;
        visited.add(upId);
        hops++;

        const upNode = app.graph.getNodeById?.(upId);
        if (!upNode) continue;

        const found = extractMediaFromNode(upNode, onAsyncReady);
        if (found) return found;

        for (const upLink of getMediaInputLinks(upNode)) {
            if (!visited.has(upLink.origin_id)) {
                queue.push(upLink.origin_id);
            }
        }
    }
    return null;
}

function collectUpstreamNodeIds(node) {
    const ids = new Set();
    if (!node || !app.graph) return ids;
    const queue = [];
    for (const link of getMediaInputLinks(node)) {
        queue.push(link.origin_id);
    }
    while (queue.length > 0 && ids.size < 24) {
        const upId = queue.shift();
        if (ids.has(upId) || upId === node.id) continue;
        ids.add(upId);
        const upNode = app.graph.getNodeById?.(upId);
        if (upNode) {
            for (const upLink of getMediaInputLinks(upNode)) {
                queue.push(upLink.origin_id);
            }
        }
    }
    return ids;
}

function collectNodeParams(node) {
    const params = {};
    if (!node.widgets) return params;
    for (const w of node.widgets) {
        if (!w || !w.name || w.name === "newson_preview") continue;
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
    return {
        cx: Math.min(1.0, Math.max(0.0, relX)),
        cy: Math.min(1.0, Math.max(0.0, relY)),
    };
}

function createEmptyPlaceholderElement() {
    const wrap = document.createElement("div");
    wrap.style.cssText = [
        "width:calc(100% - 18px)",
        "height:calc(100% - 18px)",
        "margin:9px",
        "border:1px dashed #383842",
        "border-radius:6px",
        "display:flex",
        "flex-direction:column",
        "align-items:center",
        "justify-content:center",
        "gap:8px",
        "padding:14px",
        "box-sizing:border-box",
        "pointer-events:none",
        "color:#868694",
        "text-align:center",
    ].join(";");

    const svgNS = "http://www.w3.org/2000/svg";
    const icon = document.createElementNS(svgNS, "svg");
    icon.setAttribute("width", "22");
    icon.setAttribute("height", "22");
    icon.setAttribute("viewBox", "0 0 24 24");
    icon.setAttribute("fill", "none");
    icon.setAttribute("stroke", "currentColor");
    icon.setAttribute("stroke-width", "1.6");
    icon.setAttribute("stroke-linecap", "round");
    icon.setAttribute("stroke-linejoin", "round");
    icon.style.opacity = "0.72";

    const rect = document.createElementNS(svgNS, "rect");
    rect.setAttribute("x", "3");
    rect.setAttribute("y", "5");
    rect.setAttribute("width", "18");
    rect.setAttribute("height", "14");
    rect.setAttribute("rx", "2");
    icon.appendChild(rect);

    const path = document.createElementNS(svgNS, "path");
    path.setAttribute("d", "M7 5v14M17 5v14M3 9h4M3 15h4M17 9h4M17 15h4");
    icon.appendChild(path);

    const text = document.createElement("div");
    text.textContent = "Connect image or video to preview or edit";
    text.style.cssText = [
        "font-size:11.5px",
        "line-height:1.35",
        "max-width:210px",
    ].join(";");

    wrap.append(icon, text);
    return wrap;
}

function attachPreviewWidget(node) {
    if (node._newsonPreviewAttached) return;
    node._newsonPreviewAttached = true;

    const state = {
        mode: "fit", // "fit" | "crop"
        cx: 0.5,
        cy: 0.5,
        bypass: false,
        hasMedia: false,
        ownOutput: null,
        lastBlobUrl: null,
        abortCtrl: null,
        debounceTimer: null,
        resizeTimer: null,
        origWidth: 0,
        origHeight: 0,
        previewHeight: MIN_EMPTY_HEIGHT,
        lastObservedVpMax: 0,
        bulkUpdating: false,
    };

    const root = document.createElement("div");
    root.style.cssText = [
        "display:flex",
        "flex-direction:column",
        "width:100%",
        "height:100%",
        `min-height:${MIN_EMPTY_HEIGHT}px`,
        "flex:1 1 auto",
        "background:#141416",
        "border:1px solid #2b2b30",
        "border-radius:6px",
        "overflow:hidden",
        "box-sizing:border-box",
        "user-select:none",
        "font-family:ui-sans-serif,system-ui,-apple-system,sans-serif",
    ].join(";");

    const header = document.createElement("div");
    header.style.cssText = [
        "display:flex",
        "align-items:center",
        "justify-content:space-between",
        "gap:6px",
        "padding:3px 7px",
        "height:24px",
        "min-height:24px",
        "background:#1d1d22",
        "border-bottom:1px solid #2b2b30",
        "font-size:11px",
        "color:#b8b8c2",
        "box-sizing:border-box",
        "flex-shrink:0",
    ].join(";");

    const modeBadge = document.createElement("span");
    modeBadge.textContent = "FIT";
    modeBadge.title = "Toggle Fit / 1:1 100% Crop";
    modeBadge.style.cssText = [
        "padding:1px 6px",
        "border-radius:3px",
        "font-weight:600",
        "font-size:10px",
        "letter-spacing:0.03em",
        "background:#2f323b",
        "color:#e4e4eb",
        "cursor:pointer",
        "flex-shrink:0",
    ].join(";");

    const infoLabel = document.createElement("span");
    infoLabel.textContent = "Ready";
    infoLabel.style.cssText = [
        "flex:1",
        "text-align:center",
        "overflow:hidden",
        "text-overflow:ellipsis",
        "white-space:nowrap",
        "font-size:10px",
        "color:#8e8e9a",
    ].join(";");

    const rightControls = document.createElement("div");
    rightControls.style.cssText = [
        "display:flex",
        "align-items:center",
        "gap:4px",
        "flex-shrink:0",
    ].join(";");

    const abBtn = document.createElement("button");
    abBtn.type = "button";
    abBtn.textContent = "Film";
    abBtn.title = "Toggle Film / Raw bypass in preview";
    abBtn.style.cssText = [
        "padding:1px 6px",
        "border-radius:3px",
        "border:1px solid #3a3a44",
        "background:#282830",
        "color:#d8d8e2",
        "font-size:10px",
        "cursor:pointer",
        "line-height:14px",
    ].join(";");

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.textContent = "Reset";
    resetBtn.title = "Reset all node settings to defaults";
    resetBtn.style.cssText = [
        "padding:1px 6px",
        "border-radius:3px",
        "border:1px solid #3a3a44",
        "background:#25252c",
        "color:#c8c8d4",
        "font-size:10px",
        "cursor:pointer",
        "line-height:14px",
    ].join(";");

    rightControls.append(abBtn, resetBtn);
    header.append(modeBadge, infoLabel, rightControls);

    const viewport = document.createElement("div");
    viewport.style.cssText = [
        "position:relative",
        "flex:1 1 auto",
        "min-height:0",
        "width:100%",
        "display:flex",
        "align-items:center",
        "justify-content:center",
        "overflow:hidden",
        "background:#0f0f12",
    ].join(";");

    const placeholder = createEmptyPlaceholderElement();

    const img = document.createElement("img");
    img.draggable = false;
    img.style.cssText = [
        "display:none",
        "width:100%",
        "height:100%",
        "object-fit:contain",
        "cursor:zoom-in",
    ].join(";");

    viewport.append(placeholder, img);
    root.append(header, viewport);

    // Snapshot initial widget values & original computeSize/type for visibility toggling
    if (Array.isArray(node.widgets)) {
        for (const w of node.widgets) {
            if (!w || w.name === "newson_preview") continue;
            if (w._newsonInitialValue === undefined) {
                w._newsonInitialValue = w.value;
            }
            if (w._newsonOrigType === undefined) {
                w._newsonOrigType = w.type;
            }
            if (w._newsonOrigComputeSize === undefined) {
                w._newsonOrigComputeSize = w.computeSize;
            }
        }
    }

    function computeOtherWidgetsHeight(domWidget) {
        let sum = 62; // node header + input/output slots + padding
        if (!Array.isArray(node.widgets)) return sum;
        const nodeW = node.size?.[0] || 320;
        for (const w of node.widgets) {
            if (!w || w === domWidget || w.hidden || w.type === "converted-widget") continue;
            let h = 22;
            if (typeof w.computedHeight === "number" && w.computedHeight > 0) {
                h = w.computedHeight;
            } else if (typeof w._newsonOrigComputeSize === "function") {
                const sz = w._newsonOrigComputeSize.call(w, nodeW);
                if (Array.isArray(sz) && sz[1] > 0) h = sz[1];
            } else if (typeof w.computeSize === "function") {
                const sz = w.computeSize(nodeW);
                if (Array.isArray(sz) && sz[1] > 0) h = sz[1];
            }
            sum += h + 4;
        }
        return sum;
    }

    let domWidget = null;

    function applyPreviewHeight(targetH) {
        const clamped = Math.max(MIN_EMPTY_HEIGHT, Math.round(targetH));
        state.previewHeight = clamped;
        root.style.minHeight = `${clamped}px`;
        if (domWidget) {
            domWidget.computedHeight = clamped + 6;
        }
    }

    function relayoutNodeSize(preferMediaHeight = false) {
        if (!domWidget) return;
        const curW = Math.max(290, node.size?.[0] || 340);
        const minH = state.hasMedia ? MIN_MEDIA_HEIGHT : MIN_EMPTY_HEIGHT;
        const otherH = computeOtherWidgetsHeight(domWidget);

        let nextPreviewH = state.previewHeight;
        if (preferMediaHeight) {
            nextPreviewH = state.hasMedia
                ? Math.max(minH, Math.min(540, Math.round(curW * 0.62)), DEFAULT_MEDIA_HEIGHT)
                : MIN_EMPTY_HEIGHT;
        } else {
            nextPreviewH = Math.max(minH, state.previewHeight);
        }
        applyPreviewHeight(nextPreviewH);

        const targetNodeH = otherH + state.previewHeight + 10;
        node.setSize?.([curW, targetNodeH]);
        app.graph?.setDirtyCanvas?.(true, true);
    }

    function syncSectionVisibility(forceRelayout = false) {
        if (!Array.isArray(node.widgets)) return;
        let changed = false;

        for (const [toggleName, children] of Object.entries(SECTION_CHILDREN)) {
            const toggleWidget = node.widgets.find((w) => w?.name === toggleName);
            const enabled = toggleWidget ? Boolean(toggleWidget.value) : true;
            for (const childName of children) {
                const cw = node.widgets.find((w) => w?.name === childName);
                if (!cw) continue;
                if (cw._newsonOrigType === undefined) cw._newsonOrigType = cw.type;
                if (cw._newsonOrigComputeSize === undefined) cw._newsonOrigComputeSize = cw.computeSize;

                const shouldHide = !enabled;
                if (Boolean(cw.hidden) !== shouldHide) {
                    changed = true;
                }
                cw.hidden = shouldHide;
                if (shouldHide) {
                    cw.type = "converted-widget";
                    cw.computeSize = () => [0, -4];
                } else {
                    cw.type = cw._newsonOrigType;
                    cw.computeSize = cw._newsonOrigComputeSize;
                }
            }
        }

        if (changed || forceRelayout) {
            relayoutNodeSize(false);
        }
    }

    function updateHeaderVisuals(cropBoxStr) {
        if (state.mode === "crop") {
            modeBadge.textContent = "100% CROP (1:1)";
            modeBadge.style.background = "#c96a1b";
            modeBadge.style.color = "#fff";
            img.style.cursor = "zoom-out";
            img.style.imageRendering = "pixelated";
            img.style.objectFit = "none";
        } else {
            modeBadge.textContent = "FIT";
            modeBadge.style.background = "#2f323b";
            modeBadge.style.color = "#e4e4eb";
            img.style.cursor = "zoom-in";
            img.style.imageRendering = "auto";
            img.style.objectFit = "contain";
        }

        if (state.bypass) {
            abBtn.textContent = "Raw";
            abBtn.style.background = "#443228";
            abBtn.style.borderColor = "#8a5c3c";
        } else {
            abBtn.textContent = "Film";
            abBtn.style.background = "#282830";
            abBtn.style.borderColor = "#3a3a44";
        }

        if (state.origWidth && state.origHeight) {
            if (state.mode === "crop" && cropBoxStr) {
                const [x0, y0, x1, y1] = cropBoxStr.split(",");
                infoLabel.textContent = `${Number(x1) - Number(x0)}×${Number(y1) - Number(y0)} @ ${x0},${y0} (${state.origWidth}×${state.origHeight})`;
            } else {
                infoLabel.textContent = `${state.origWidth}×${state.origHeight}`;
            }
        } else if (!state.hasMedia) {
            infoLabel.textContent = "Ready";
        }
    }

    function clearPreview() {
        if (state.abortCtrl) {
            state.abortCtrl.abort();
            state.abortCtrl = null;
        }
        if (state.lastBlobUrl) {
            URL.revokeObjectURL(state.lastBlobUrl);
            state.lastBlobUrl = null;
        }
        const wasMedia = state.hasMedia;
        state.hasMedia = false;
        img.style.display = "none";
        img.removeAttribute("src");
        placeholder.style.display = "flex";
        state.origWidth = 0;
        state.origHeight = 0;
        updateHeaderVisuals();
        if (wasMedia) {
            relayoutNodeSize(true);
        }
    }

    async function refreshPreview() {
        const upstreamSrc = resolveUpstreamSource(node, () => scheduleRefresh(40));
        const usingOwnOutput = !upstreamSrc && Boolean(state.ownOutput);
        const source = upstreamSrc || state.ownOutput;

        if (!source) {
            clearPreview();
            return;
        }

        const firstConnect = !state.hasMedia;
        state.hasMedia = true;
        if (firstConnect) {
            relayoutNodeSize(true);
        }

        abBtn.style.display = usingOwnOutput ? "none" : "inline-block";

        if (state.abortCtrl) {
            state.abortCtrl.abort();
        }
        state.abortCtrl = new AbortController();

        const vpMax = Math.max(viewport.clientWidth || 320, viewport.clientHeight || 220);
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const fitTargetSize = Math.min(1024, Math.max(384, Math.round(vpMax * dpr)));
        const cropSize = Math.min(512, Math.max(200, Math.round(vpMax)));

        const body = {
            node_class: node.comfyClass || node.type,
            params: collectNodeParams(node),
            source,
            mode: state.mode,
            cx: state.cx,
            cy: state.cy,
            crop_size: cropSize,
            max_fit_size: fitTargetSize,
            bypass: usingOwnOutput ? true : state.bypass,
        };

        try {
            const resp = await api.fetchApi("/newson_grain/preview", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
                signal: state.abortCtrl.signal,
            });
            if (!resp.ok) {
                throw new Error(`HTTP ${resp.status}`);
            }

            const ow = Number(resp.headers.get("X-Newson-Orig-Width") || 0);
            const oh = Number(resp.headers.get("X-Newson-Orig-Height") || 0);
            const cropBox = resp.headers.get("X-Newson-Crop-Box") || "";
            if (ow > 0 && oh > 0) {
                state.origWidth = ow;
                state.origHeight = oh;
            }

            const blob = await resp.blob();
            const nextUrl = URL.createObjectURL(blob);
            if (state.lastBlobUrl) {
                URL.revokeObjectURL(state.lastBlobUrl);
            }
            state.lastBlobUrl = nextUrl;

            img.src = nextUrl;
            img.style.display = "block";
            placeholder.style.display = "none";
            updateHeaderVisuals(cropBox);
        } catch (err) {
            if (err?.name === "AbortError") return;
            if (source.data_url) {
                img.src = source.data_url;
                img.style.display = "block";
                placeholder.style.display = "none";
                updateHeaderVisuals();
            }
        }
    }

    function scheduleRefresh(delayMs = 120) {
        if (state.debounceTimer) {
            clearTimeout(state.debounceTimer);
        }
        state.debounceTimer = setTimeout(() => {
            state.debounceTimer = null;
            refreshPreview();
        }, delayMs);
    }

    img.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (!img.naturalWidth) return;
        if (state.mode === "fit") {
            const { cx, cy } = computeImageClickNormalized(img, ev.clientX, ev.clientY);
            state.mode = "crop";
            state.cx = cx;
            state.cy = cy;
        } else {
            state.mode = "fit";
        }
        updateHeaderVisuals();
        scheduleRefresh(0);
    });

    modeBadge.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.mode = state.mode === "crop" ? "fit" : "crop";
        updateHeaderVisuals();
        scheduleRefresh(0);
    });

    abBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.bypass = !state.bypass;
        updateHeaderVisuals();
        scheduleRefresh(0);
    });

    resetBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (!Array.isArray(node.widgets)) return;
        state.bulkUpdating = true;
        try {
            for (const w of node.widgets) {
                if (!w || w === domWidget || w.name === "newson_preview") continue;
                if (Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, w.name)) {
                    w.value = DEFAULT_PARAMS[w.name];
                } else if (w._newsonInitialValue !== undefined) {
                    w.value = w._newsonInitialValue;
                }
            }
            state.bypass = false;
            syncSectionVisibility(true);
            updateHeaderVisuals();
        } finally {
            state.bulkUpdating = false;
        }
        scheduleRefresh(0);
    });

    domWidget = node.addDOMWidget("newson_preview", "preview", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => (state.hasMedia ? MIN_MEDIA_HEIGHT : MIN_EMPTY_HEIGHT) + 6,
        getHeight: () => state.previewHeight + 6,
    });

    if (domWidget) {
        domWidget.computeSize = (width) => [Math.max(260, width || 340), state.previewHeight + 6];
    }

    // Move preview widget to top (right below node title & input/output sockets)
    if (domWidget && Array.isArray(node.widgets)) {
        const idx = node.widgets.indexOf(domWidget);
        if (idx > 0) {
            node.widgets.splice(idx, 1);
            node.widgets.unshift(domWidget);
        }
    }

    // Observe viewport resizes so Fit preview stays crisp and scales smoothly with the node window
    if (typeof ResizeObserver !== "undefined") {
        const ro = new ResizeObserver((entries) => {
            const cr = entries[0]?.contentRect;
            if (!cr) return;
            const curMax = Math.max(cr.width, cr.height);
            if (!state.hasMedia) return;
            if (Math.abs(curMax - state.lastObservedVpMax) > 56) {
                state.lastObservedVpMax = curMax;
                if (state.resizeTimer) clearTimeout(state.resizeTimer);
                state.resizeTimer = setTimeout(() => {
                    state.resizeTimer = null;
                    scheduleRefresh(60);
                }, 140);
            }
        });
        ro.observe(viewport);
        state._ro = ro;
    }

    // Hook widget callbacks for live preview + section toggle collapse/expand
    if (Array.isArray(node.widgets)) {
        for (const w of node.widgets) {
            if (!w || w === domWidget || w.name === "newson_preview") continue;
            const origCb = w.callback;
            const isToggle = Object.prototype.hasOwnProperty.call(SECTION_CHILDREN, w.name);
            w.callback = function (...args) {
                const res = origCb?.apply(this, args);
                if (!state.bulkUpdating) {
                    if (isToggle) {
                        syncSectionVisibility(true);
                    }
                    scheduleRefresh(isToggle ? 20 : 110);
                }
                return res;
            };
        }
    }

    const origOnResize = node.onResize;
    node.onResize = function (size) {
        const res = origOnResize?.apply(this, arguments);
        if (Array.isArray(size) && domWidget) {
            const minH = state.hasMedia ? MIN_MEDIA_HEIGHT : MIN_EMPTY_HEIGHT;
            const otherH = computeOtherWidgetsHeight(domWidget);
            const avail = Math.max(minH, size[1] - otherH - 10);
            applyPreviewHeight(avail);
        }
        return res;
    };

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        const res = origOnConfigure?.apply(this, arguments);
        setTimeout(() => {
            syncSectionVisibility(true);
            scheduleRefresh(60);
        }, 20);
        return res;
    };

    const origConn = node.onConnectionsChange;
    node.onConnectionsChange = function (side, slot, connect, linkInfo, output) {
        const res = origConn?.apply(this, arguments);
        if (side === 1) {
            if (!connect) {
                state.ownOutput = null;
                state.mode = "fit";
            }
            scheduleRefresh(30);
        }
        return res;
    };

    const origOnExecuted = node.onExecuted;
    node.onExecuted = function (message) {
        const res = origOnExecuted?.apply(this, arguments);
        const previewList = message?.newson_preview || message?.images;
        if (previewList?.length) {
            state.ownOutput = previewList[0];
            scheduleRefresh(20);
        }
        return res;
    };

    const origRemoved = node.onRemoved;
    node.onRemoved = function () {
        if (state._ro) {
            state._ro.disconnect();
            state._ro = null;
        }
        if (state.resizeTimer) {
            clearTimeout(state.resizeTimer);
            state.resizeTimer = null;
        }
        clearPreview();
        return origRemoved?.apply(this, arguments);
    };

    node._newsonScheduleRefresh = scheduleRefresh;

    // Initial layout pass + initial preview resolve
    syncSectionVisibility(true);
    setTimeout(() => {
        syncSectionVisibility(false);
        scheduleRefresh(60);
    }, 150);
}

app.registerExtension({
    name: "ComfyUI.NewsonGrain.LivePreview",
    async setup() {
        api.addEventListener("executed", (event) => {
            const detail = event?.detail;
            const execId = detail?.node != null ? String(detail.node) : null;
            if (!execId || !app.graph?._nodes) return;

            for (const node of app.graph._nodes) {
                if (!node || !TARGET_NODES.has(node.comfyClass || node.type)) continue;
                if (typeof node._newsonScheduleRefresh !== "function") continue;
                const ancestors = collectUpstreamNodeIds(node);
                if (ancestors.has(Number(execId)) || ancestors.has(execId)) {
                    node._newsonScheduleRefresh(40);
                }
            }
        });
    },
    async nodeCreated(node) {
        const clsName = node.comfyClass || node.type;
        if (TARGET_NODES.has(clsName)) {
            attachPreviewWidget(node);
        }
    },
});
