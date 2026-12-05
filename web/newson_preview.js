import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET_NODES = new Set([
    "NewsonFilmEmulation",
    "NewsonGrain",
    "NewsonHalationWeave",
    "NewsonFilmColorSRGB",
]);

const WIDGET_HEIGHT = 244;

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
        // Prefer IMAGE/VIDEO/any-matched media slots, ignore MASK unless it's the only slot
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

        // Walk further upstream through GetVideoComponents, TrimVideo, Reroute, ImageScale, etc.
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

function attachPreviewWidget(node) {
    if (node._newsonPreviewAttached) return;
    node._newsonPreviewAttached = true;

    const state = {
        mode: "fit", // "fit" | "crop"
        cx: 0.5,
        cy: 0.5,
        bypass: false,
        ownOutput: null,
        lastBlobUrl: null,
        abortCtrl: null,
        debounceTimer: null,
        origWidth: 0,
        origHeight: 0,
    };

    const root = document.createElement("div");
    root.style.cssText = [
        "display:flex",
        "flex-direction:column",
        "width:100%",
        `height:${WIDGET_HEIGHT}px`,
        `min-height:${WIDGET_HEIGHT}px`,
        `max-height:${WIDGET_HEIGHT}px`,
        "flex-shrink:0",
        "margin-top:4px",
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
        "height:22px",
        "min-height:22px",
        "background:#1d1d22",
        "border-bottom:1px solid #2b2b30",
        "font-size:11px",
        "color:#b8b8c2",
        "box-sizing:border-box",
    ].join(";");

    const modeBadge = document.createElement("span");
    modeBadge.textContent = "FIT";
    modeBadge.style.cssText = [
        "padding:1px 6px",
        "border-radius:3px",
        "font-weight:600",
        "font-size:10px",
        "letter-spacing:0.03em",
        "background:#2f323b",
        "color:#e4e4eb",
        "cursor:pointer",
    ].join(";");

    const infoLabel = document.createElement("span");
    infoLabel.textContent = "No image";
    infoLabel.style.cssText = [
        "flex:1",
        "text-align:center",
        "overflow:hidden",
        "text-overflow:ellipsis",
        "white-space:nowrap",
        "font-size:10px",
        "color:#8e8e9a",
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

    header.append(modeBadge, infoLabel, abBtn);

    const viewport = document.createElement("div");
    viewport.style.cssText = [
        "position:relative",
        "flex:1",
        "min-height:0",
        "display:flex",
        "align-items:center",
        "justify-content:center",
        "overflow:hidden",
        "background:#0f0f12",
    ].join(";");

    const placeholder = document.createElement("div");
    placeholder.textContent = "Connect IMAGE or VIDEO for live preview\n(click to toggle 100% zoom crop)";
    placeholder.style.cssText = [
        "white-space:pre-line",
        "text-align:center",
        "color:#6f6f7a",
        "font-size:11px",
        "padding:12px",
        "pointer-events:none",
    ].join(";");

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
        img.style.display = "none";
        img.removeAttribute("src");
        placeholder.style.display = "block";
        state.origWidth = 0;
        state.origHeight = 0;
        infoLabel.textContent = "No image";
        updateHeaderVisuals();
    }

    async function refreshPreview() {
        const upstreamSrc = resolveUpstreamSource(node, () => scheduleRefresh(40));
        const usingOwnOutput = !upstreamSrc && Boolean(state.ownOutput);
        const source = upstreamSrc || state.ownOutput;

        if (!source) {
            clearPreview();
            return;
        }

        abBtn.style.display = usingOwnOutput ? "none" : "inline-block";

        if (state.abortCtrl) {
            state.abortCtrl.abort();
        }
        state.abortCtrl = new AbortController();

        const cropSize = Math.min(
            512,
            Math.max(200, Math.round(Math.max(viewport.clientWidth || 320, viewport.clientHeight || 200)))
        );

        const body = {
            node_class: node.comfyClass || node.type,
            params: collectNodeParams(node),
            source,
            mode: state.mode,
            cx: state.cx,
            cy: state.cy,
            crop_size: cropSize,
            max_fit_size: 512,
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

    const domWidget = node.addDOMWidget("newson_preview", "preview", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => WIDGET_HEIGHT + 8,
        getHeight: () => WIDGET_HEIGHT + 8,
    });
    if (domWidget) {
        domWidget.computeSize = (width) => [Math.max(240, width || 280), WIDGET_HEIGHT + 8];
    }

    // Ensure node height expands cleanly to avoid overlapping adjacent widgets
    const sz = node.computeSize?.();
    if (sz && node.size) {
        node.setSize?.([Math.max(node.size[0], sz[0]), Math.max(node.size[1], sz[1])]);
    }

    if (node.widgets) {
        for (const w of node.widgets) {
            if (!w || w === domWidget || w.name === "newson_preview") continue;
            const origCb = w.callback;
            w.callback = function (...args) {
                const res = origCb?.apply(this, args);
                scheduleRefresh(120);
                return res;
            };
        }
    }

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
        clearPreview();
        return origRemoved?.apply(this, arguments);
    };

    node._newsonScheduleRefresh = scheduleRefresh;

    setTimeout(() => scheduleRefresh(60), 150);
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
