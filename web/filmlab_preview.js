import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TARGET_NODES = new Set(["FilmLabEmulation"]);

const DEFAULT_NODE_WIDTH = 420;
const MIN_EMPTY_HEIGHT = 120;
const MIN_MEDIA_HEIGHT = 160;
const DEFAULT_MEDIA_HEIGHT = 220;
const MAX_MEDIA_HEIGHT = 300;

const SECTION_CHILDREN = {
    enable_grain: [
        "grain_radius",
        "grain_strength",
        "quality",
        "grain_mode",
        "print_grain_strength",
        "cloud_softness",
        "grain_dev",
        "sigma_filter",
        "color_correlation",
        "augment_radius_jitter",
        "temporal_seed",
        "constant_planes",
        "backend",
    ],
    enable_halation_gate: [
        "optics_preset",
        "diffusion_strength",
        "turbidity_strength",
        "halation_strength",
        "lens_vignette",
        "film_damage",
        "lens_diffusion_filter",
        "veiling_glare",
        "halation_radius",
        "halation_aura",
        "halation_threshold",
        "bloom_strength",
        "highlight_expansion",
        "pre_mtf_blur",
        "gate_weave",
        "film_breath",
        "callier_factor",
        "scanner_acutance",
    ],
    enable_film_color: [
        "film_stock",
        "readout_mode",
        "exposure_ev",
        "push_pull",
        "bleach_bypass",
        "warmth",
        "color_strength",
        "illuminant_filter",
        "printer_red",
        "printer_green",
        "printer_blue",
        "pre_flash",
        "dir_strength",
        "subtractive_sat_offset",
        "shadow_toe_offset",
        "black_lift_offset",
        "dither",
    ],
};

const ADVANCED_WIDGET_NAMES = new Set([
    "chunk_size",
    "quality",
    "grain_mode",
    "print_grain_strength",
    "cloud_softness",
    "grain_dev",
    "sigma_filter",
    "color_correlation",
    "augment_radius_jitter",
    "temporal_seed",
    "constant_planes",
    "backend",
    "lens_diffusion_filter",
    "veiling_glare",
    "halation_radius",
    "halation_aura",
    "halation_threshold",
    "bloom_strength",
    "highlight_expansion",
    "pre_mtf_blur",
    "gate_weave",
    "film_breath",
    "callier_factor",
    "scanner_acutance",
    "illuminant_filter",
    "printer_red",
    "printer_green",
    "printer_blue",
    "pre_flash",
    "dir_strength",
    "subtractive_sat_offset",
    "shadow_toe_offset",
    "black_lift_offset",
    "dither",
]);

function isShowAdvancedEnabled(node) {
    return Boolean(node?.showAdvanced || node?.properties?.showAdvanced);
}

function isWidgetAdvancedHidden(w, showAdv) {
    if (!w || showAdv) return false;
    return Boolean(w.advanced || w.options?.advanced || ADVANCED_WIDGET_NAMES.has(w.name));
}

const OPTICS_PRESETS = {
    "Modern Cinema (Clean)": {
        lens_diffusion_filter: "Black Pro-Mist",
        diffusion_strength: 0.0,
        turbidity_strength: 0.75,
        halation_strength: 0.28,
        halation_radius: 28.0,
        halation_aura: 0.25,
        halation_threshold: 0.62,
        bloom_strength: 0.06,
        lens_vignette: 0.0,
        veiling_glare: 0.60,
        pre_mtf_blur: 0.0,
        gate_weave: 0.50,
        film_breath: 0.0,
        film_damage: 0.0,
        scanner_acutance: 0.08,
    },
    "Black Pro-Mist 1/4": {
        lens_diffusion_filter: "Black Pro-Mist",
        diffusion_strength: 0.45,
        turbidity_strength: 0.80,
        halation_strength: 0.35,
        halation_radius: 30.0,
        halation_aura: 0.30,
        halation_threshold: 0.55,
        bloom_strength: 0.14,
        lens_vignette: 0.15,
        veiling_glare: 0.75,
        pre_mtf_blur: 0.10,
        gate_weave: 0.50,
        film_breath: 0.0,
        film_damage: 0.0,
        scanner_acutance: 0.06,
    },
    "Glimmerglass (Dreamy Glow)": {
        lens_diffusion_filter: "Glimmerglass",
        diffusion_strength: 0.65,
        turbidity_strength: 0.85,
        halation_strength: 0.32,
        halation_radius: 34.0,
        halation_aura: 0.40,
        halation_threshold: 0.50,
        bloom_strength: 0.22,
        lens_vignette: 0.12,
        veiling_glare: 0.80,
        pre_mtf_blur: 0.05,
        gate_weave: 0.40,
        film_breath: 0.0,
        film_damage: 0.0,
        scanner_acutance: 0.06,
    },
    "Vintage 1970s Prime": {
        lens_diffusion_filter: "Hollywood Black Magic",
        diffusion_strength: 0.25,
        turbidity_strength: 1.05,
        halation_strength: 0.40,
        halation_radius: 32.0,
        halation_aura: 0.35,
        halation_threshold: 0.52,
        bloom_strength: 0.18,
        lens_vignette: 0.55,
        veiling_glare: 1.40,
        pre_mtf_blur: 0.35,
        gate_weave: 0.75,
        film_breath: 0.08,
        film_damage: 0.0,
        scanner_acutance: 0.04,
    },
    "Night Neon (Heavy Halation)": {
        lens_diffusion_filter: "Black Pro-Mist",
        diffusion_strength: 0.35,
        turbidity_strength: 0.85,
        halation_strength: 0.85,
        halation_radius: 44.0,
        halation_aura: 0.75,
        halation_threshold: 0.38,
        bloom_strength: 0.24,
        lens_vignette: 0.25,
        veiling_glare: 0.90,
        pre_mtf_blur: 0.0,
        gate_weave: 0.50,
        film_breath: 0.0,
        film_damage: 0.0,
        scanner_acutance: 0.08,
    },
    "Archival / Home Movie": {
        lens_diffusion_filter: "Black Pro-Mist",
        diffusion_strength: 0.20,
        turbidity_strength: 1.25,
        halation_strength: 0.45,
        halation_radius: 36.0,
        halation_aura: 0.40,
        halation_threshold: 0.50,
        bloom_strength: 0.15,
        lens_vignette: 0.65,
        veiling_glare: 1.60,
        pre_mtf_blur: 0.45,
        gate_weave: 1.60,
        film_breath: 0.35,
        film_damage: 0.55,
        scanner_acutance: 0.02,
    },
    "Studio Technical (Crisp)": {
        lens_diffusion_filter: "Black Pro-Mist",
        diffusion_strength: 0.0,
        turbidity_strength: 0.35,
        halation_strength: 0.10,
        halation_radius: 18.0,
        halation_aura: 0.10,
        halation_threshold: 0.75,
        bloom_strength: 0.0,
        lens_vignette: 0.0,
        veiling_glare: 0.15,
        pre_mtf_blur: 0.0,
        gate_weave: 0.0,
        film_breath: 0.0,
        film_damage: 0.0,
        scanner_acutance: 0.14,
    },
    "Custom (Manual)": {},
};

const OPTICS_PRESET_FIELDS = new Set(Object.keys(OPTICS_PRESETS["Modern Cinema (Clean)"]));

const STOCK_GRAIN_PRESETS = {
    "Clean (Grain Only)": { grain_radius: 0.11, grain_strength: 0.28, grain_dev: 0.20 },
    "Kodak Vision3 500T": { grain_radius: 0.13, grain_strength: 0.32, grain_dev: 0.25 },
    "CineStill 800T (Remjet Off)": { grain_radius: 0.15, grain_strength: 0.38, grain_dev: 0.28 },
    "Kodak Vision3 250D": { grain_radius: 0.10, grain_strength: 0.26, grain_dev: 0.20 },
    "Kodak Portra 400": { grain_radius: 0.11, grain_strength: 0.28, grain_dev: 0.22 },
    "Kodak Ektar 100": { grain_radius: 0.07, grain_strength: 0.20, grain_dev: 0.15 },
    "Kodak Gold 200": { grain_radius: 0.12, grain_strength: 0.28, grain_dev: 0.24 },
    "Fujifilm Eterna 250D": { grain_radius: 0.10, grain_strength: 0.26, grain_dev: 0.20 },
    "Kodak Ektachrome E100": { grain_radius: 0.08, grain_strength: 0.22, grain_dev: 0.15 },
    "Fujichrome Velvia 50": { grain_radius: 0.06, grain_strength: 0.18, grain_dev: 0.12 },
    "Kodak Tri-X 400 (B&W)": { grain_radius: 0.15, grain_strength: 0.38, grain_dev: 0.32 },
    "Ilford HP5 Plus (B&W)": { grain_radius: 0.13, grain_strength: 0.34, grain_dev: 0.28 },
};

const DEFAULT_PARAMS = {
    film_format: "35mm 4-Perf",
    input_space: "Auto (Detect)",
    seed: 12345,
    output_space: "sRGB",
    chunk_size: 8,
    enable_grain: true,
    grain_radius: 0.13,
    grain_strength: 0.32,
    quality: "balanced",
    grain_mode: "dye_clouds",
    print_grain_strength: 0.35,
    cloud_softness: 1.0,
    grain_dev: 0.22,
    sigma_filter: 0.65,
    color_correlation: 0.68,
    augment_radius_jitter: 0.0,
    temporal_seed: "per_frame",
    constant_planes: false,
    backend: "auto",
    enable_halation_gate: true,
    optics_preset: "Modern Cinema (Clean)",
    diffusion_strength: 0.0,
    turbidity_strength: 0.75,
    halation_strength: 0.28,
    lens_vignette: 0.0,
    film_damage: 0.0,
    lens_diffusion_filter: "Black Pro-Mist",
    veiling_glare: 0.60,
    halation_radius: 28.0,
    halation_aura: 0.25,
    halation_threshold: 0.62,
    bloom_strength: 0.06,
    highlight_expansion: 0.65,
    pre_mtf_blur: 0.0,
    gate_weave: 0.50,
    film_breath: 0.0,
    callier_factor: 0.20,
    scanner_acutance: 0.08,
    enable_film_color: true,
    film_stock: "Kodak Vision3 500T",
    readout_mode: "Scanner (Direct)",
    exposure_ev: 0.0,
    push_pull: 0.0,
    bleach_bypass: 0.0,
    warmth: 0.0,
    color_strength: 0.85,
    illuminant_filter: "Auto (Stock Balanced)",
    printer_red: 0.0,
    printer_green: 0.0,
    printer_blue: 0.0,
    pre_flash: 0.0,
    dir_strength: 0.85,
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
    for (const key of ["filmlab_preview", "images", "gifs", "videos"]) {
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
                    if (onAsyncReady && !el._filmlabListening) {
                        el._filmlabListening = true;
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
        queue.push({ id: link.origin_id, depth: 1 });
    }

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
            if (!visited.has(upLink.origin_id)) {
                queue.push({ id: upLink.origin_id, depth: depth + 1 });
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
        if (!w || !w.name || w.name === "filmlab_preview") continue;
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
    if (node._filmlabPreviewAttached) return;
    node._filmlabPreviewAttached = true;

    const state = {
        mode: "fit", // "fit" | "crop"
        cx: 0.5,
        cy: 0.5,
        bypass: false,
        splitEnabled: false,
        splitPct: 50,
        scopeMode: "off", // "off" | "zones" | "parade"
        hasMedia: false,
        ownOutput: null,
        inputCacheId: null,
        proxyWarning: false,
        lastBlobUrl: null,
        rawBlobUrl: null,
        rawCacheKey: null,
        abortCtrl: null,
        rawAbortCtrl: null,
        debounceTimer: null,
        resizeTimer: null,
        origWidth: 0,
        origHeight: 0,
        previewHeight: MIN_EMPTY_HEIGHT,
        lastObservedVpMax: 0,
        lastShowAdvanced: isShowAdvancedEnabled(node),
        bulkUpdating: false,
        suppressNextClick: false,
    };

    const root = document.createElement("div");
    root.style.cssText = [
        "display:flex",
        "flex-direction:column",
        "width:100%",
        "height:100%",
        "max-height:100%",
        "min-height:0",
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

    const splitBtn = document.createElement("button");
    splitBtn.type = "button";
    splitBtn.textContent = "Split";
    splitBtn.title = "Draggable Raw | Film split-screen comparison";
    splitBtn.style.cssText = [
        "padding:1px 6px",
        "border-radius:3px",
        "border:1px solid #3a3a44",
        "background:#25252c",
        "color:#c8c8d4",
        "font-size:10px",
        "cursor:pointer",
        "line-height:14px",
    ].join(";");

    const scopeBtn = document.createElement("button");
    scopeBtn.type = "button";
    scopeBtn.textContent = "Scope";
    scopeBtn.title = "Cycle Colorist Scopes: Off -> Exposure Zones -> RGB Parade";
    scopeBtn.style.cssText = [
        "padding:1px 6px",
        "border-radius:3px",
        "border:1px solid #3a3a44",
        "background:#25252c",
        "color:#c8c8d4",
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

    rightControls.append(abBtn, splitBtn, scopeBtn, resetBtn);
    header.append(modeBadge, infoLabel, rightControls);

    const viewport = document.createElement("div");
    viewport.style.cssText = [
        "position:relative",
        "flex:1 1 auto",
        "min-height:0",
        "width:100%",
        "height:100%",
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
        "max-width:100%",
        "max-height:100%",
        "object-fit:contain",
        "cursor:zoom-in",
    ].join(";");

    const rawImg = document.createElement("img");
    rawImg.draggable = false;
    rawImg.style.cssText = [
        "display:none",
        "position:absolute",
        "inset:0",
        "width:100%",
        "height:100%",
        "max-width:100%",
        "max-height:100%",
        "object-fit:contain",
        "pointer-events:none",
        "clip-path:inset(0 50% 0 0)",
    ].join(";");

    const splitLine = document.createElement("div");
    splitLine.style.cssText = [
        "display:none",
        "position:absolute",
        "top:0",
        "bottom:0",
        "left:50%",
        "width:14px",
        "margin-left:-7px",
        "cursor:ew-resize",
        "z-index:4",
        "align-items:center",
        "justify-content:center",
    ].join(";");
    const splitBar = document.createElement("div");
    splitBar.style.cssText = [
        "width:2px",
        "height:100%",
        "background:rgba(255,255,255,0.85)",
        "box-shadow:0 0 4px rgba(0,0,0,0.8)",
        "position:relative",
    ].join(";");
    const splitKnob = document.createElement("div");
    splitKnob.style.cssText = [
        "position:absolute",
        "top:50%",
        "left:50%",
        "transform:translate(-50%,-50%)",
        "width:14px",
        "height:24px",
        "border-radius:7px",
        "background:#1e1e24",
        "border:1px solid rgba(255,255,255,0.8)",
        "box-shadow:0 1px 4px rgba(0,0,0,0.6)",
    ].join(";");
    splitBar.appendChild(splitKnob);
    splitLine.appendChild(splitBar);

    const scopeCanvas = document.createElement("canvas");
    scopeCanvas.style.cssText = [
        "display:none",
        "position:absolute",
        "inset:0",
        "width:100%",
        "height:100%",
        "pointer-events:none",
        "z-index:3",
    ].join(";");

    viewport.append(placeholder, img, rawImg, scopeCanvas, splitLine);
    root.append(header, viewport);

    // Snapshot initial widget values for Reset
    if (Array.isArray(node.widgets)) {
        for (const w of node.widgets) {
            if (!w || w.name === "filmlab_preview") continue;
            if (w._filmlabInitialValue === undefined) {
                w._filmlabInitialValue = w.value;
            }
        }
    }

    function computeVisibleWidgetsHeight(domWidget, curW) {
        let sum = 82; // node header + input/output slots + advanced toggle footer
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

    let domWidget = null;

    function applyPreviewHeight(targetH) {
        const clamped = Math.max(MIN_EMPTY_HEIGHT, Math.min(520, Math.round(targetH)));
        state.previewHeight = clamped;
        root.style.height = `${clamped}px`;
        root.style.maxHeight = `${clamped}px`;
        root.style.minHeight = `${clamped}px`;
        if (domWidget) {
            domWidget.computedHeight = clamped;
        }
    }

    function computePreferredMediaHeight(curW) {
        const minH = MIN_MEDIA_HEIGHT;
        const maxH = Math.min(MAX_MEDIA_HEIGHT, Math.round(curW * 0.72));
        if (state.origWidth > 0 && state.origHeight > 0) {
            const aspect = state.origWidth / state.origHeight;
            const fitH = Math.round((curW - 16) / Math.max(aspect, 0.35)) + 26;
            return Math.max(minH, Math.min(maxH, fitH));
        }
        return Math.max(minH, Math.min(maxH, DEFAULT_MEDIA_HEIGHT));
    }

    function relayoutNodeSize(preferMediaHeight = false, ensureMinWidth = false) {
        if (!domWidget) return;
        const baseW = node.size?.[0] || DEFAULT_NODE_WIDTH;
        const curW = Math.max(ensureMinWidth ? DEFAULT_NODE_WIDTH : 320, baseW);
        const minH = state.hasMedia ? MIN_MEDIA_HEIGHT : MIN_EMPTY_HEIGHT;
        const otherH = computeVisibleWidgetsHeight(domWidget, curW);

        let nextPreviewH = state.previewHeight;
        if (preferMediaHeight) {
            nextPreviewH = state.hasMedia
                ? computePreferredMediaHeight(curW)
                : MIN_EMPTY_HEIGHT;
        } else {
            nextPreviewH = Math.max(minH, Math.min(MAX_MEDIA_HEIGHT, state.previewHeight));
        }
        applyPreviewHeight(nextPreviewH);

        const targetH = Math.max(260, otherH + state.previewHeight + 12);
        node.setSize?.([curW, targetH]);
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
                const shouldDisable = !enabled;
                if (Boolean(cw.disabled) !== shouldDisable) {
                    changed = true;
                }
                // Strictly use `.disabled` instead of mutating `type` or `hidden`
                // so ComfyUI never converts disabled parameters into input sockets.
                cw.disabled = shouldDisable;
            }
        }

        if (changed) {
            app.graph?.setDirtyCanvas?.(true, true);
        }
        if (forceRelayout) {
            relayoutNodeSize(false);
        }
    }

    function updateSplitOverlay() {
        const active = state.hasMedia && state.splitEnabled && Boolean(state.rawBlobUrl) && !state.bypass;
        rawImg.style.objectFit = state.mode === "crop" ? "none" : "contain";
        if (active) {
            rawImg.src = state.rawBlobUrl;
            rawImg.style.display = "block";
            rawImg.style.clipPath = `inset(0 ${Math.max(0, Math.min(100, 100 - state.splitPct))}% 0 0)`;
            splitLine.style.display = "flex";
            splitLine.style.left = `${state.splitPct}%`;
        } else {
            rawImg.style.display = "none";
            splitLine.style.display = "none";
        }
    }

    function renderScopeOverlay() {
        if (!state.hasMedia || state.scopeMode === "off" || !img.complete || !img.naturalWidth) {
            scopeCanvas.style.display = "none";
            return;
        }
        const cw = Math.max(1, viewport.clientWidth || 320);
        const ch = Math.max(1, viewport.clientHeight || 220);
        scopeCanvas.width = cw;
        scopeCanvas.height = ch;
        const ctx = scopeCanvas.getContext("2d");
        ctx.clearRect(0, 0, cw, ch);
        scopeCanvas.style.display = "block";

        const nw = img.naturalWidth;
        const nh = img.naturalHeight;
        let drawX = 0;
        let drawY = 0;
        let drawW = cw;
        let drawH = ch;
        if (state.mode === "fit") {
            const boxAsp = cw / ch;
            const imgAsp = nw / nh;
            if (imgAsp > boxAsp) {
                drawH = cw / imgAsp;
                drawY = (ch - drawH) * 0.5;
            } else {
                drawW = ch * imgAsp;
                drawX = (cw - drawW) * 0.5;
            }
        } else {
            drawW = Math.min(cw, nw);
            drawH = Math.min(ch, nh);
            drawX = (cw - drawW) * 0.5;
            drawY = (ch - drawH) * 0.5;
        }

        if (state.scopeMode === "zones") {
            const sw = Math.max(16, Math.round(drawW));
            const sh = Math.max(16, Math.round(drawH));
            const off = document.createElement("canvas");
            off.width = sw;
            off.height = sh;
            const octx = off.getContext("2d");
            if (state.mode === "crop") {
                const sx = Math.max(0, (nw - drawW) * 0.5);
                const sy = Math.max(0, (nh - drawH) * 0.5);
                octx.drawImage(img, sx, sy, drawW, drawH, 0, 0, sw, sh);
            } else {
                octx.drawImage(img, 0, 0, sw, sh);
            }
            const idata = octx.getImageData(0, 0, sw, sh);
            const px = idata.data;
            for (let i = 0; i < px.length; i += 4) {
                const luma = (0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]) / 255.0;
                if (luma >= 0.988) {
                    px[i] = 255; px[i + 1] = 36; px[i + 2] = 36; px[i + 3] = 210; // Clip red
                } else if (luma >= 0.86) {
                    px[i] = 255; px[i + 1] = 200; px[i + 2] = 40; px[i + 3] = 155; // Highlight shoulder amber
                } else if (luma >= 0.42 && luma <= 0.50) {
                    px[i] = 52; px[i + 1] = 211; px[i + 2] = 102; px[i + 3] = 165; // 18% middle gray band
                } else if (luma > 0.015 && luma <= 0.06) {
                    px[i] = 38; px[i + 1] = 185; px[i + 2] = 235; px[i + 3] = 150; // Shadow toe cyan
                } else if (luma <= 0.015) {
                    px[i] = 155; px[i + 1] = 55; px[i + 2] = 245; px[i + 3] = 210; // Black crush violet
                } else {
                    const g = Math.round(luma * 195);
                    px[i] = g; px[i + 1] = g; px[i + 2] = g; px[i + 3] = 95;
                }
            }
            octx.putImageData(idata, 0, 0);
            ctx.drawImage(off, drawX, drawY, drawW, drawH);
            return;
        }

        if (state.scopeMode === "parade") {
            const sampleN = 96;
            const off = document.createElement("canvas");
            off.width = sampleN;
            off.height = sampleN;
            const octx = off.getContext("2d");
            octx.drawImage(img, 0, 0, sampleN, sampleN);
            const px = octx.getImageData(0, 0, sampleN, sampleN).data;
            const bins = 64;
            const hr = new Uint32Array(bins);
            const hg = new Uint32Array(bins);
            const hb = new Uint32Array(bins);
            for (let i = 0; i < px.length; i += 4) {
                hr[px[i] >> 2]++;
                hg[px[i + 1] >> 2]++;
                hb[px[i + 2] >> 2]++;
            }
            let maxCnt = 1;
            for (let k = 0; k < bins; k++) {
                if (hr[k] > maxCnt) maxCnt = hr[k];
                if (hg[k] > maxCnt) maxCnt = hg[k];
                if (hb[k] > maxCnt) maxCnt = hb[k];
            }
            const pw = Math.min(156, Math.max(108, Math.round(cw * 0.42)));
            const ph = Math.min(72, Math.max(48, Math.round(ch * 0.28)));
            const px0 = cw - pw - 6;
            const py0 = ch - ph - 6;
            ctx.fillStyle = "rgba(12, 12, 16, 0.78)";
            ctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
            ctx.lineWidth = 1;
            ctx.fillRect(px0, py0, pw, ph);
            ctx.strokeRect(px0 + 0.5, py0 + 0.5, pw - 1, ph - 1);

            const drawCurve = (arr, color) => {
                ctx.beginPath();
                ctx.strokeStyle = color;
                ctx.lineWidth = 1.4;
                for (let k = 0; k < bins; k++) {
                    const vx = px0 + 3 + (k / (bins - 1)) * (pw - 6);
                    const vy = py0 + ph - 3 - Math.sqrt(arr[k] / maxCnt) * (ph - 6);
                    if (k === 0) ctx.moveTo(vx, vy);
                    else ctx.lineTo(vx, vy);
                }
                ctx.stroke();
            };
            drawCurve(hr, "rgba(255, 90, 90, 0.92)");
            drawCurve(hg, "rgba(95, 235, 130, 0.92)");
            drawCurve(hb, "rgba(95, 165, 255, 0.92)");
        }
    }

    function updateHeaderVisuals(cropBoxStr) {
        if (state.mode === "crop") {
            modeBadge.textContent = "100% CROP (1:1)";
            modeBadge.style.background = "#c96a1b";
            modeBadge.style.color = "#fff";
            img.style.cursor = "zoom-out";
            img.style.imageRendering = "auto";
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

        splitBtn.style.background = state.splitEnabled ? "#264663" : "#25252c";
        splitBtn.style.borderColor = state.splitEnabled ? "#4d89bf" : "#3a3a44";
        splitBtn.style.color = state.splitEnabled ? "#fff" : "#c8c8d4";

        if (state.scopeMode === "zones") {
            scopeBtn.textContent = "Zones";
            scopeBtn.style.background = "#2e4b36";
            scopeBtn.style.borderColor = "#519966";
            scopeBtn.style.color = "#fff";
        } else if (state.scopeMode === "parade") {
            scopeBtn.textContent = "Parade";
            scopeBtn.style.background = "#3d335c";
            scopeBtn.style.borderColor = "#7e68bd";
            scopeBtn.style.color = "#fff";
        } else {
            scopeBtn.textContent = "Scope";
            scopeBtn.style.background = "#25252c";
            scopeBtn.style.borderColor = "#3a3a44";
            scopeBtn.style.color = "#c8c8d4";
        }

        const outW = node.widgets?.find((cw) => cw?.name === "output_space")?.value || "sRGB";
        const inW = node.widgets?.find((cw) => cw?.name === "input_space")?.value || "Auto (Detect)";
        const effOut = (!outW || outW === "Match Input") ? inW : outW;
        const nonSrgbOut = effOut && effOut !== "sRGB" && effOut !== "Auto (Detect)";
        const outBadge = nonSrgbOut ? ` · OUT: ${effOut} (raw HDR/Log)` : "";

        if (state.origWidth && state.origHeight) {
            const suffix = state.proxyWarning ? " · SDR proxy (Run for HDR)" : "";
            if (state.mode === "crop" && cropBoxStr) {
                const [x0, y0, x1, y1] = cropBoxStr.split(",");
                infoLabel.textContent = `${Number(x1) - Number(x0)}×${Number(y1) - Number(y0)} @ ${x0},${y0} (${state.origWidth}×${state.origHeight})${suffix}${outBadge}`;
            } else {
                infoLabel.textContent = `${state.origWidth}×${state.origHeight}${suffix}${outBadge}`;
            }
        } else if (!state.hasMedia) {
            infoLabel.textContent = nonSrgbOut ? `Ready${outBadge}` : "Ready";
        }
        infoLabel.style.color = nonSrgbOut ? "#e0a96d" : "#8e8e9a";
        updateSplitOverlay();
    }

    function clearPreview() {
        if (state.abortCtrl) {
            state.abortCtrl.abort();
            state.abortCtrl = null;
        }
        if (state.rawAbortCtrl) {
            state.rawAbortCtrl.abort();
            state.rawAbortCtrl = null;
        }
        if (state.lastBlobUrl) {
            URL.revokeObjectURL(state.lastBlobUrl);
            state.lastBlobUrl = null;
        }
        if (state.rawBlobUrl) {
            URL.revokeObjectURL(state.rawBlobUrl);
            state.rawBlobUrl = null;
        }
        state.rawCacheKey = null;
        state.proxyWarning = false;
        const wasMedia = state.hasMedia;
        state.hasMedia = false;
        img.style.display = "none";
        img.removeAttribute("src");
        rawImg.style.display = "none";
        rawImg.removeAttribute("src");
        splitLine.style.display = "none";
        scopeCanvas.style.display = "none";
        placeholder.style.display = "flex";
        state.origWidth = 0;
        state.origHeight = 0;
        updateHeaderVisuals();
        if (wasMedia) {
            relayoutNodeSize(true);
        }
    }

    async function ensureRawSplitFrame(source, previewInputSpace, mode, cx, cy, cropSize, fitTargetSize) {
        const srcKey = source.cache_id
            ? `c:${source.cache_id}`
            : source.data_url
                ? `d:${source.data_url.slice(-48)}`
                : `${source.type}:${source.subfolder}/${source.filename}`;
        const cacheKey = `${srcKey}|${previewInputSpace}|${mode}|${cx.toFixed(4)}|${cy.toFixed(4)}|${cropSize}|${fitTargetSize}`;
        if (state.rawCacheKey === cacheKey && state.rawBlobUrl) {
            updateSplitOverlay();
            return;
        }
        if (state.rawAbortCtrl) {
            state.rawAbortCtrl.abort();
        }
        state.rawAbortCtrl = new AbortController();
        try {
            const resp = await api.fetchApi("/filmlab/preview", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    node_class: node.comfyClass || node.type,
                    params: { input_space: previewInputSpace },
                    source,
                    mode,
                    cx,
                    cy,
                    crop_size: cropSize,
                    max_fit_size: fitTargetSize,
                    bypass: true,
                }),
                signal: state.rawAbortCtrl.signal,
            });
            if (!resp.ok) return;
            const blob = await resp.blob();
            const nextRawUrl = URL.createObjectURL(blob);
            if (state.rawBlobUrl) {
                URL.revokeObjectURL(state.rawBlobUrl);
            }
            state.rawBlobUrl = nextRawUrl;
            state.rawCacheKey = cacheKey;
            updateSplitOverlay();
        } catch (err) {
            if (err?.name !== "AbortError") {
                updateSplitOverlay();
            }
        }
    }

    async function refreshPreview(allowCacheRetry = true) {
        const upstreamSrc = resolveUpstreamSource(node, () => scheduleRefresh(40));
        const hasInputLinks = getMediaInputLinks(node).length > 0;
        if (!hasInputLinks) {
            state.inputCacheId = null;
        }
        const usingCacheId = hasInputLinks && Boolean(state.inputCacheId);
        const source = usingCacheId
            ? { cache_id: state.inputCacheId }
            : upstreamSrc || (!hasInputLinks ? state.ownOutput : null) || state.ownOutput;
        const usingOwnOutput = !usingCacheId && !upstreamSrc && Boolean(state.ownOutput);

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
        splitBtn.style.display = usingOwnOutput ? "none" : "inline-block";

        if (state.abortCtrl) {
            state.abortCtrl.abort();
        }
        state.abortCtrl = new AbortController();

        const vpMax = Math.max(viewport.clientWidth || 320, viewport.clientHeight || 220);
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const fitTargetSize = Math.min(1024, Math.max(384, Math.round(vpMax * dpr)));
        const cropSize = Math.min(512, Math.max(200, Math.round(vpMax)));

        const previewParams = collectNodeParams(node);
        // Before the graph executes, jumping across color-transform nodes lands on the raw LoadImage
        // file (which is still sRGB). Avoid double-decoding it as LogC3/PQ/HLG until cache_id exists.
        if (
            !usingCacheId &&
            upstreamSrc &&
            upstreamSrc.direct === false &&
            previewParams.input_space &&
            previewParams.input_space !== "sRGB" &&
            previewParams.input_space !== "Auto (Detect)"
        ) {
            previewParams.input_space = "sRGB";
            state.proxyWarning = true;
        } else {
            state.proxyWarning = false;
        }

        if (state.splitEnabled && !usingOwnOutput) {
            ensureRawSplitFrame(
                source,
                previewParams.input_space || "Auto (Detect)",
                state.mode,
                state.cx,
                state.cy,
                cropSize,
                fitTargetSize
            );
        }

        const body = {
            node_class: node.comfyClass || node.type,
            params: previewParams,
            source,
            mode: state.mode,
            cx: state.cx,
            cy: state.cy,
            crop_size: cropSize,
            max_fit_size: fitTargetSize,
            bypass: usingOwnOutput ? true : state.bypass,
        };

        try {
            const resp = await api.fetchApi("/filmlab/preview", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
                signal: state.abortCtrl.signal,
            });
            if (!resp.ok) {
                if (usingCacheId && allowCacheRetry) {
                    state.inputCacheId = null;
                    return refreshPreview(false);
                }
                throw new Error(`HTTP ${resp.status}`);
            }

            const ow = Number(resp.headers.get("X-FilmLab-Orig-Width") || 0);
            const oh = Number(resp.headers.get("X-FilmLab-Orig-Height") || 0);
            const cropBox = resp.headers.get("X-FilmLab-Crop-Box") || "";
            if (ow > 0 && oh > 0) {
                const dimsChanged = ow !== state.origWidth || oh !== state.origHeight;
                state.origWidth = ow;
                state.origHeight = oh;
                if (dimsChanged) {
                    relayoutNodeSize(true);
                }
            }

            const blob = await resp.blob();
            const nextUrl = URL.createObjectURL(blob);
            if (state.lastBlobUrl) {
                URL.revokeObjectURL(state.lastBlobUrl);
            }
            state.lastBlobUrl = nextUrl;

            img.onload = () => renderScopeOverlay();
            img.src = nextUrl;
            img.style.display = "block";
            placeholder.style.display = "none";
            updateHeaderVisuals(cropBox);
        } catch (err) {
            if (err?.name === "AbortError") return;
            if (source.data_url) {
                img.onload = () => renderScopeOverlay();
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

    splitLine.addEventListener("pointerdown", (ev) => {
        ev.stopPropagation();
        ev.preventDefault();
        state.suppressNextClick = true;
        const onMove = (mEv) => {
            const rect = viewport.getBoundingClientRect();
            if (rect.width <= 0) return;
            const pct = ((mEv.clientX - rect.left) / rect.width) * 100.0;
            state.splitPct = Math.max(2, Math.min(98, pct));
            updateSplitOverlay();
        };
        const onUp = () => {
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
            setTimeout(() => { state.suppressNextClick = false; }, 30);
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
    });

    img.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (state.suppressNextClick) return;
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

    splitBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.splitEnabled = !state.splitEnabled;
        updateHeaderVisuals();
        if (state.splitEnabled) {
            scheduleRefresh(0);
        }
    });

    scopeBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const order = ["off", "zones", "parade"];
        const idx = (order.indexOf(state.scopeMode) + 1) % order.length;
        state.scopeMode = order[idx];
        updateHeaderVisuals();
        renderScopeOverlay();
    });

    resetBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (!Array.isArray(node.widgets)) return;
        state.bulkUpdating = true;
        try {
            for (const w of node.widgets) {
                if (!w || w === domWidget || w.name === "filmlab_preview") continue;
                if (Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, w.name)) {
                    w.value = DEFAULT_PARAMS[w.name];
                } else if (w._filmlabInitialValue !== undefined) {
                    w.value = w._filmlabInitialValue;
                }
            }
            state.bypass = false;
            snapshotOpticsWidgets();
            syncSectionVisibility(true);
            updateHeaderVisuals();
        } finally {
            state.bulkUpdating = false;
        }
        scheduleRefresh(0);
    });

    domWidget = node.addDOMWidget("filmlab_preview", "preview", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => (state.hasMedia ? MIN_MEDIA_HEIGHT : MIN_EMPTY_HEIGHT),
        getMaxHeight: () => 520,
        getHeight: () => state.previewHeight,
    });

        function snapshotOpticsWidgets() {
            const pw = node.widgets?.find((cw) => cw?.name === "optics_preset");
            state.lastOpticsPreset = pw ? pw.value : "Modern Cinema (Clean)";
            state.lastOpticsSnapshot = {};
            for (const field of OPTICS_PRESET_FIELDS) {
                const fw = node.widgets?.find((cw) => cw?.name === field);
                if (fw) state.lastOpticsSnapshot[field] = fw.value;
            }
            const sw = node.widgets?.find((cw) => cw?.name === "film_stock");
            state.lastFilmStock = sw ? sw.value : "Kodak Vision3 500T";
            const fmtW = node.widgets?.find((cw) => cw?.name === "film_format");
            state.lastFilmFormat = fmtW ? fmtW.value : "35mm 4-Perf";
        }
        snapshotOpticsWidgets();

        function syncFilmStockGrainWidgets(stockName) {
            const cfg = STOCK_GRAIN_PRESETS[stockName];
            state.lastFilmStock = stockName;
            if (!cfg || !Array.isArray(node.widgets)) return false;
            state.bulkUpdating = true;
            try {
                for (const [k, v] of Object.entries(cfg)) {
                    const targetW = node.widgets.find((cw) => cw?.name === k);
                    if (targetW) {
                        targetW.value = v;
                    }
                }
                node.setDirtyCanvas?.(true, true);
                app.graph?.setDirtyCanvas?.(true, true);
            } finally {
                state.bulkUpdating = false;
            }
            return true;
        }

        function syncOpticsPresetWidgets(newPresetName) {
            const presetCfg = OPTICS_PRESETS[newPresetName];
            state.lastOpticsPreset = newPresetName;
            if (!presetCfg || Object.keys(presetCfg).length === 0) return false;
            state.bulkUpdating = true;
            try {
                for (const [k, v] of Object.entries(presetCfg)) {
                    const targetW = node.widgets.find((cw) => cw?.name === k);
                    if (targetW) {
                        targetW.value = v;
                        state.lastOpticsSnapshot[k] = v;
                    }
                }
                node.setDirtyCanvas?.(true, true);
                app.graph?.setDirtyCanvas?.(true, true);
            } finally {
                state.bulkUpdating = false;
            }
            return true;
        }

        function pollVueWidgetSync() {
            const showAdv = isShowAdvancedEnabled(node);
            if (showAdv !== state.lastShowAdvanced) {
                state.lastShowAdvanced = showAdv;
                relayoutNodeSize(false, false);
            }
            if (state.bulkUpdating || !Array.isArray(node.widgets)) return;
            const outW = node.widgets.find((cw) => cw?.name === "output_space");
            const inW = node.widgets.find((cw) => cw?.name === "input_space");
            const curSpaceKey = `${inW?.value || ""}|${outW?.value || ""}`;
            if (state.lastSpaceKey !== curSpaceKey) {
                state.lastSpaceKey = curSpaceKey;
                updateHeaderVisuals();
            }
            const sw = node.widgets.find((cw) => cw?.name === "film_stock");
            if (sw && sw.value !== state.lastFilmStock) {
                syncFilmStockGrainWidgets(sw.value);
                scheduleRefresh(20);
                return;
            }
            const fmtW = node.widgets.find((cw) => cw?.name === "film_format");
            if (fmtW && fmtW.value !== state.lastFilmFormat) {
                state.lastFilmFormat = fmtW.value;
                scheduleRefresh(20);
                return;
            }
            const pw = node.widgets.find((cw) => cw?.name === "optics_preset");
            if (pw && pw.value !== state.lastOpticsPreset) {
                const changed = syncOpticsPresetWidgets(pw.value);
                scheduleRefresh(changed ? 20 : 80);
                return;
            }
            for (const field of OPTICS_PRESET_FIELDS) {
                const fw = node.widgets.find((cw) => cw?.name === field);
                if (fw && state.lastOpticsSnapshot[field] !== undefined && fw.value !== state.lastOpticsSnapshot[field]) {
                    state.lastOpticsSnapshot[field] = fw.value;
                    if (pw && pw.value !== "Custom (Manual)") {
                        state.bulkUpdating = true;
                        try {
                            pw.value = "Custom (Manual)";
                            state.lastOpticsPreset = "Custom (Manual)";
                            node.setDirtyCanvas?.(true, true);
                            app.graph?.setDirtyCanvas?.(true, true);
                        } finally {
                            state.bulkUpdating = false;
                        }
                    }
                    scheduleRefresh(110);
                    break;
                }
            }
        }

    if (domWidget) {
        domWidget.computeSize = (width) => [Math.max(DEFAULT_NODE_WIDTH, width || DEFAULT_NODE_WIDTH), state.previewHeight];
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

    // Hook widget callbacks for live preview + section toggle collapse/expand + optics_preset sync
    if (Array.isArray(node.widgets)) {
        for (const w of node.widgets) {
            if (!w || w === domWidget || w.name === "filmlab_preview") continue;
            const origCb = w.callback;
            const isToggle = Object.prototype.hasOwnProperty.call(SECTION_CHILDREN, w.name);
            w.callback = function (...args) {
                const res = origCb?.apply(this, args);
                if (!state.bulkUpdating) {
                    if (w.name === "film_stock") {
                        syncFilmStockGrainWidgets(w.value);
                        scheduleRefresh(20);
                        return res;
                    } else if (w.name === "film_format") {
                        state.lastFilmFormat = w.value;
                        scheduleRefresh(20);
                        return res;
                    } else if (w.name === "optics_preset") {
                        syncOpticsPresetWidgets(w.value);
                        scheduleRefresh(20);
                        return res;
                    } else if (OPTICS_PRESET_FIELDS.has(w.name)) {
                        state.lastOpticsSnapshot[w.name] = w.value;
                        const presetW = node.widgets.find((cw) => cw?.name === "optics_preset");
                        if (presetW && presetW.value !== "Custom (Manual)") {
                            state.bulkUpdating = true;
                            try {
                                presetW.value = "Custom (Manual)";
                                state.lastOpticsPreset = "Custom (Manual)";
                                node.setDirtyCanvas?.(true, true);
                                app.graph?.setDirtyCanvas?.(true, true);
                            } finally {
                                state.bulkUpdating = false;
                            }
                        }
                    }
                    if (isToggle) {
                        syncSectionVisibility(false);
                    }
                    scheduleRefresh(isToggle ? 20 : 110);
                }
                return res;
            };
        }
    }

    const origComputeSize = node.computeSize;
    node.computeSize = function (out) {
        const res = origComputeSize ? origComputeSize.apply(this, arguments) : [DEFAULT_NODE_WIDTH, 320];
        const curW = Math.max(DEFAULT_NODE_WIDTH, out?.[0] || res?.[0] || DEFAULT_NODE_WIDTH);
        const totalH = Math.max(260, computeVisibleWidgetsHeight(domWidget, curW) + state.previewHeight + 12);
        return [curW, totalH];
    };

    const origDrawFg = node.onDrawForeground;
    node.onDrawForeground = function () {
        pollVueWidgetSync();
        return origDrawFg?.apply(this, arguments);
    };

    const origOnResize = node.onResize;
    node.onResize = function (size) {
        const res = origOnResize?.apply(this, arguments);
        if (Array.isArray(size) && domWidget) {
            const curW = Math.max(DEFAULT_NODE_WIDTH, size[0] || node.size?.[0] || DEFAULT_NODE_WIDTH);
            const minH = state.hasMedia ? MIN_MEDIA_HEIGHT : MIN_EMPTY_HEIGHT;
            const otherH = computeVisibleWidgetsHeight(domWidget, curW);
            const avail = Math.max(minH, Math.min(size[1] - otherH - 12, 520));
            applyPreviewHeight(avail);
        }
        return res;
    };

    const origOnConfigure = node.onConfigure;
    node.onConfigure = function () {
        const res = origOnConfigure?.apply(this, arguments);
        setTimeout(() => {
            snapshotOpticsWidgets();
            state.lastShowAdvanced = isShowAdvancedEnabled(node);
            syncSectionVisibility(false);
            relayoutNodeSize(true, true);
            updateHeaderVisuals();
            scheduleRefresh(60);
        }, 20);
        return res;
    };

    const origConn = node.onConnectionsChange;
    node.onConnectionsChange = function (side, slot, connect, linkInfo, output) {
        const res = origConn?.apply(this, arguments);
        if (side === 1) {
            state.inputCacheId = null;
            if (!connect) {
                state.ownOutput = null;
                state.mode = "fit";
            }
            scheduleRefresh(30);
        }
        return res;
    };

    function applyExecutedOutput(output) {
        const previewList = output?.filmlab_preview || output?.images;
        if (previewList?.length) {
            state.ownOutput = previewList[0];
            state.inputCacheId = previewList[0]?.input_cache_id || null;
            scheduleRefresh(20);
        }
    }

    const origOnExecuted = node.onExecuted;
    node.onExecuted = function (message) {
        const res = origOnExecuted?.apply(this, arguments);
        applyExecutedOutput(message);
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

    node._filmlabScheduleRefresh = scheduleRefresh;
    node._filmlabOnExecutedOutput = applyExecutedOutput;
    node._filmlabInvalidateInputCache = () => {
        state.inputCacheId = null;
    };

    // Initial layout pass + initial preview resolve (ensure clean 420px studio width on fresh node)
    relayoutNodeSize(false, true);
    syncSectionVisibility(true);
    setTimeout(() => {
        syncSectionVisibility(false);
        scheduleRefresh(60);
    }, 150);
}

app.registerExtension({
    name: "ComfyUI.FilmLab.LivePreview",
    async setup() {
        api.addEventListener("executed", (event) => {
            const detail = event?.detail;
            const execId = detail?.node != null ? String(detail.node) : null;
            if (!execId || !app.graph?._nodes) return;

            for (const node of app.graph._nodes) {
                if (!node || !TARGET_NODES.has(node.comfyClass || node.type)) continue;
                if (execId === String(node.id)) {
                    node._filmlabOnExecutedOutput?.(detail?.output);
                    continue;
                }
                if (typeof node._filmlabScheduleRefresh !== "function") continue;
                const ancestors = collectUpstreamNodeIds(node);
                if (ancestors.has(Number(execId)) || ancestors.has(execId)) {
                    node._filmlabInvalidateInputCache?.();
                    node._filmlabScheduleRefresh(40);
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
