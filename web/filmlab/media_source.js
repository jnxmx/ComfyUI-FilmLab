import { getApp } from "./runtime.js";

export const PLAIN_MEDIA_LOADER_CLASSES = new Set([
    "LoadImage",
    "LoadImageMask",
    "LoadVideo",
    "VHS_LoadVideo",
    "VHS_LoadVideoPath",
]);

let cachedFetchCapabilities = null;

export async function detectFetchNodes(api) {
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

export function collectNodeParams(node) {
    const params = { ...(node?.properties?.filmlabVirtualWidgets || {}) };
    if (!node?.widgets) return params;
    for (const w of node.widgets) {
        if (!w || !w.name || w.name === "filmlab_editor_bar" || w.name === "filmlab_preview") continue;
        params[w.name] = w.value;
    }
    return params;
}

export function computeImageClickNormalized(imgEl, clientX, clientY) {
    const rect = imgEl.getBoundingClientRect();
    const nw = imgEl.naturalWidth || 1;
    const nh = imgEl.naturalHeight || 1;
    if (rect.width <= 0 || rect.height <= 0) return { cx: 0.5, cy: 0.5 };
    let drawW = rect.width;
    let drawH = rect.height;
    let offsetX = 0;
    let offsetY = 0;
    if (imgEl.style?.objectFit === "none") {
        drawW = nw;
        drawH = nh;
        offsetX = (rect.width - nw) * 0.5;
        offsetY = (rect.height - nh) * 0.5;
    } else {
        const boxAspect = rect.width / rect.height;
        const imgAspect = nw / nh;
        if (imgAspect > boxAspect) {
            drawH = rect.width / imgAspect;
            offsetY = (rect.height - drawH) * 0.5;
        } else {
            drawW = rect.height * imgAspect;
            offsetX = (rect.width - drawW) * 0.5;
        }
    }
    const relX = (clientX - rect.left - offsetX) / Math.max(drawW, 1);
    const relY = (clientY - rect.top - offsetY) / Math.max(drawH, 1);
    return { cx: Math.min(1.0, Math.max(0.0, relX)), cy: Math.min(1.0, Math.max(0.0, relY)) };
}

export function writeWidgetValue(node, w, value, fireCallback = true) {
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
