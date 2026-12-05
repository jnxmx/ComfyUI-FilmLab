import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET_NODES = new Set([
    "NewsonFilmEmulation",
    "NewsonGrain",
    "NewsonHalationWeave",
    "NewsonFilmColorSRGB",
]);

const PASSTHROUGH_TYPES = new Set([
    "Reroute",
    "PrimitiveNode",
    "GetNode",
]);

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

function imageElementToDataUrl(imgEl) {
    if (!imgEl || !imgEl.complete || !imgEl.naturalWidth || !imgEl.naturalHeight) {
        return null;
    }
    try {
        const canvas = document.createElement("canvas");
        canvas.width = imgEl.naturalWidth;
        canvas.height = imgEl.naturalHeight;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(imgEl, 0, 0);
        return canvas.toDataURL("image/png");
    } catch (_) {
        return null;
    }
}

function resolveUpstreamSource(node) {
    if (!node || !node.inputs || !node.inputs.length || !app.graph) {
        return null;
    }
    const visited = new Set();
    let cur = node;

    for (let depth = 0; depth < 8; depth++) {
        const imgInput = cur.inputs?.find((inp) => inp.type === "IMAGE") || cur.inputs?.[0];
        if (!imgInput || imgInput.link == null) return null;

        const link = app.graph.links?.[imgInput.link];
        if (!link) return null;

        const upNode = app.graph.getNodeById?.(link.origin_id);
        if (!upNode || visited.has(upNode.id)) return null;
        visited.add(upNode.id);

        // 1. Check ComfyUI execution outputs cache (PreviewImage, SaveImage, VHS, Newson*, etc.)
        const nodeOut = app.nodeOutputs?.[String(upNode.id)];
        if (nodeOut?.images?.length) {
            const meta = nodeOut.images[0];
            if (meta?.filename) {
                return {
                    filename: meta.filename,
                    subfolder: meta.subfolder || "",
                    type: meta.type || "temp",
                };
            }
        }
        if (nodeOut?.gifs?.length) {
            const meta = nodeOut.gifs[0];
            if (meta?.filename) {
                return {
                    filename: meta.filename,
                    subfolder: meta.subfolder || "",
                    type: meta.type || "temp",
                };
            }
        }

        // 2. Check DOM imgs cached on the upstream node
        if (upNode.imgs?.length) {
            const imgEl = upNode.imgs[0];
            const parsed = parseViewUrl(imgEl?.src);
            if (parsed) return parsed;
            const dataUrl = imageElementToDataUrl(imgEl);
            if (dataUrl) return { data_url: dataUrl };
        }

        // 3. Check loader widget (e.g. LoadImage / LoadImageMask)
        const imgWidget = upNode.widgets?.find(
            (w) => w.name === "image" && typeof w.value === "string" && w.value.trim()
        );
        if (imgWidget) {
            const parsed = parseAnnotatedPath(imgWidget.value);
            if (parsed) return parsed;
        }

        // 4. Walk through passthrough / reroute nodes if needed
        if (PASSTHROUGH_TYPES.has(upNode.type) || PASSTHROUGH_TYPES.has(upNode.comfyClass)) {
            cur = upNode;
            continue;
        }
        return null;
    }
    return null;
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

    // Account for object-fit: contain letterboxing inside <img> box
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

    // Build compact dark studio widget DOM
    const root = document.createElement("div");
    root.style.cssText = [
        "display:flex",
        "flex-direction:column",
        "width:100%",
        "height:230px",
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
    placeholder.textContent = "Connect IMAGE for live preview\n(click to toggle 100% zoom crop)";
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
        const upstreamSrc = resolveUpstreamSource(node);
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
            // Fallback: show raw upstream file directly via /view if server preview is unavailable
            if (source.filename) {
                const qs = new URLSearchParams({
                    filename: source.filename,
                    subfolder: source.subfolder || "",
                    type: source.type || "input",
                });
                img.src = api.apiURL(`/view?${qs.toString()}`);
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

    // Attach DOM widget to node
    const domWidget = node.addDOMWidget("newson_preview", "preview", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 230,
    });
    if (domWidget) {
        domWidget.computeSize = (width) => [Math.max(220, width || 260), 234];
    }

    // Hook widget callbacks so tweaking sliders live-updates the preview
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

    // Hook connection changes so connecting immediately shows preview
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

    // Hook node execution output (handles VAEDecode or batch outputs)
    const origOnExecuted = node.onExecuted;
    node.onExecuted = function (message) {
        const res = origOnExecuted?.apply(this, arguments);
        if (message?.images?.length) {
            state.ownOutput = message.images[0];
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

    // Trigger initial check if loaded from saved workflow
    setTimeout(() => scheduleRefresh(50), 150);
}

app.registerExtension({
    name: "ComfyUI.NewsonGrain.LivePreview",
    async setup() {
        // Refresh any connected Newson* nodes when an upstream node finishes executing
        api.addEventListener("executed", (event) => {
            const detail = event?.detail;
            const execId = detail?.node != null ? String(detail.node) : null;
            if (!execId || !app.graph?._nodes) return;

            for (const node of app.graph._nodes) {
                if (!node || !TARGET_NODES.has(node.comfyClass || node.type)) continue;
                if (typeof node._newsonScheduleRefresh !== "function") continue;
                const imgInput = node.inputs?.find((inp) => inp.type === "IMAGE") || node.inputs?.[0];
                if (!imgInput || imgInput.link == null) continue;
                const link = app.graph.links?.[imgInput.link];
                if (link && String(link.origin_id) === execId) {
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
