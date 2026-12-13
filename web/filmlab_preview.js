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
    "diffusion_strength",
    "turbidity_strength",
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
    "push_pull",
    "bleach_bypass",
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
    "Kodak Vision3 50D": { grain_radius: 0.07, grain_strength: 0.22, grain_dev: 0.18 },
    "Kodak Vision3 200T": { grain_radius: 0.10, grain_strength: 0.28, grain_dev: 0.22 },
    "CineStill 50D (Remjet Off)": { grain_radius: 0.08, grain_strength: 0.25, grain_dev: 0.20 },
    "Fujifilm Eterna 500T": { grain_radius: 0.13, grain_strength: 0.31, grain_dev: 0.24 },
    "Kodak Portra 160": { grain_radius: 0.08, grain_strength: 0.23, grain_dev: 0.19 },
    "Kodak Portra 800": { grain_radius: 0.14, grain_strength: 0.35, grain_dev: 0.26 },
    "Kodak Ultramax 400": { grain_radius: 0.13, grain_strength: 0.33, grain_dev: 0.25 },
    "Fujifilm Pro 400H": { grain_radius: 0.11, grain_strength: 0.28, grain_dev: 0.23 },
    "Fujifilm Superia 400": { grain_radius: 0.13, grain_strength: 0.32, grain_dev: 0.25 },
    "Fujichrome Provia 100F": { grain_radius: 0.07, grain_strength: 0.22, grain_dev: 0.19 },
    "Kodak 5222 Double-X (B&W)": { grain_radius: 0.13, grain_strength: 0.34, grain_dev: 0.27 },
    "Ilford Delta 100 (B&W)": { grain_radius: 0.08, grain_strength: 0.24, grain_dev: 0.20 },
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

const FULLSCREEN_GROUPS = [
    {
        title: "Source & Format",
        names: ["film_format", "input_space", "output_space", "seed"],
    },
    {
        title: "Film Stock & Color",
        toggle: "enable_film_color",
        names: ["film_stock", "color_strength", "exposure_ev", "warmth", "push_pull", "subtractive_sat_offset", "shadow_toe_offset", "black_lift_offset"],
    },
    {
        title: "Print & Lab Chemistry",
        names: ["readout_mode", "illuminant_filter", "bleach_bypass", "dir_strength", "pre_flash", "printer_red", "printer_green", "printer_blue", "dither"],
    },
    {
        title: "Optics & Halation",
        toggle: "enable_halation_gate",
        names: [
            "optics_preset", "halation_strength", "halation_radius", "halation_aura", "halation_threshold",
            "bloom_strength", "lens_vignette", "diffusion_strength", "lens_diffusion_filter",
            "turbidity_strength", "veiling_glare", "highlight_expansion", "pre_mtf_blur",
            "gate_weave", "film_breath", "film_damage", "callier_factor", "scanner_acutance",
        ],
    },
    {
        title: "Film Grain",
        toggle: "enable_grain",
        names: [
            "grain_strength", "grain_radius", "grain_dev", "print_grain_strength",
            "cloud_softness", "sigma_filter", "color_correlation", "quality", "grain_mode",
        ],
    },
];

function createStudioBtnStyle(accent = false) {
    return [
        "padding:4px 10px",
        "border-radius:5px",
        `border:1px solid ${accent ? "#4d89bf" : "#3a3a46"}`,
        `background:${accent ? "#264663" : "#25262e"}`,
        `color:${accent ? "#ffffff" : "#d8d8e4"}`,
        "font-size:12px",
        "font-weight:500",
        "cursor:pointer",
        "line-height:16px",
    ].join(";");
}

function openFullscreenStudio(node, state, actions) {
    const existing = document.getElementById("filmlab-fullscreen-studio");
    if (existing) existing.remove();

    const overlay = document.createElement("div");
    overlay.id = "filmlab-fullscreen-studio";
    overlay.style.cssText = [
        "position:fixed",
        "inset:0",
        "z-index:99999",
        "background:rgba(10,11,15,0.95)",
        "backdrop-filter:blur(6px)",
        "display:flex",
        "flex-direction:column",
        "color:#e5e5ee",
        "font-family:ui-sans-serif,system-ui,-apple-system,sans-serif",
    ].join(";");

    const topBar = document.createElement("div");
    topBar.style.cssText = [
        "display:flex",
        "align-items:center",
        "justify-content:space-between",
        "padding:10px 16px",
        "background:#16171d",
        "border-bottom:1px solid #2b2c36",
        "gap:12px",
        "flex-shrink:0",
    ].join(";");

    const titleWrap = document.createElement("div");
    titleWrap.style.cssText = "display:flex;align-items:center;gap:12px;min-width:0;";
    const titleEl = document.createElement("strong");
    titleEl.textContent = "FilmLab Studio";
    titleEl.style.cssText = "font-size:14px;letter-spacing:0.02em;color:#fff;";
    const statusEl = document.createElement("span");
    statusEl.style.cssText = "font-size:12px;color:#9898a8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;";
    titleWrap.append(titleEl, statusEl);

    const barBtns = document.createElement("div");
    barBtns.style.cssText = "display:flex;align-items:center;gap:8px;flex-shrink:0;";

    const fsModeBtn = document.createElement("button");
    fsModeBtn.type = "button";
    fsModeBtn.style.cssText = createStudioBtnStyle();

    const fsBypassBtn = document.createElement("button");
    fsBypassBtn.type = "button";
    fsBypassBtn.style.cssText = createStudioBtnStyle();

    const fsFetchBtn = document.createElement("button");
    fsFetchBtn.type = "button";
    fsFetchBtn.textContent = "Fetch";
    fsFetchBtn.title = "Refresh upstream image (Shift+Click runs upstream nodes)";
    fsFetchBtn.style.cssText = createStudioBtnStyle();

    const fsGridBtn = document.createElement("button");
    fsGridBtn.type = "button";
    fsGridBtn.textContent = "Stock Grid";
    fsGridBtn.title = "Preview all 24 film stocks side-by-side";
    fsGridBtn.style.cssText = createStudioBtnStyle();

    const fsResetBtn = document.createElement("button");
    fsResetBtn.type = "button";
    fsResetBtn.textContent = "Reset";
    fsResetBtn.style.cssText = createStudioBtnStyle();

    const fsCloseBtn = document.createElement("button");
    fsCloseBtn.type = "button";
    fsCloseBtn.textContent = "Close (Esc)";
    fsCloseBtn.style.cssText = createStudioBtnStyle();

    barBtns.append(fsModeBtn, fsBypassBtn, fsFetchBtn, fsGridBtn, fsResetBtn, fsCloseBtn);
    topBar.append(titleWrap, barBtns);

    const body = document.createElement("div");
    body.style.cssText = "flex:1 1 auto;min-height:0;display:flex;overflow:hidden;";

    const stage = document.createElement("div");
    stage.style.cssText = [
        "position:relative",
        "flex:1 1 auto",
        "min-width:0",
        "display:flex",
        "align-items:center",
        "justify-content:center",
        "background:#0a0b0e",
        "overflow:hidden",
    ].join(";");

    const fsImg = document.createElement("img");
    fsImg.draggable = false;
    fsImg.style.cssText = "max-width:100%;max-height:100%;width:100%;height:100%;object-fit:contain;cursor:zoom-in;display:none;";

    const fsEmpty = document.createElement("div");
    fsEmpty.textContent = "Click Fetch or connect an image/video source to preview.";
    fsEmpty.style.cssText = "color:#7b7b8a;font-size:13px;padding:24px;text-align:center;";

    const gridPane = document.createElement("div");
    gridPane.style.cssText = [
        "display:none",
        "position:absolute",
        "inset:0",
        "background:#0e0f14",
        "overflow-y:auto",
        "padding:18px 20px",
        "z-index:5",
    ].join(";");

    stage.append(fsEmpty, fsImg, gridPane);

    const sidebar = document.createElement("div");
    sidebar.style.cssText = [
        "width:360px",
        "flex-shrink:0",
        "background:#14151b",
        "border-left:1px solid #2b2c36",
        "overflow-y:auto",
        "padding:12px",
        "display:flex",
        "flex-direction:column",
        "gap:10px",
    ].join(";");

    body.append(stage, sidebar);
    overlay.append(topBar, body);
    document.body.appendChild(overlay);

    let gridOpen = false;
    let fsBlobUrl = null;
    let fsAbort = null;
    let gridAbort = null;
    let fsTimer = null;
    const controlSyncers = [];
    let closed = false;

    function syncHeaderButtons() {
        fsModeBtn.textContent = state.mode === "crop" ? "1:1 CROP" : "FIT";
        fsModeBtn.style.background = state.mode === "crop" ? "#c96a1b" : "#25262e";
        fsModeBtn.style.color = state.mode === "crop" ? "#fff" : "#d8d8e4";
        fsImg.style.objectFit = state.mode === "crop" ? "none" : "contain";
        fsImg.style.cursor = state.mode === "crop" ? "grab" : "zoom-in";

        fsBypassBtn.textContent = state.bypass ? "Raw" : "Film";
        fsBypassBtn.style.background = state.bypass ? "#443228" : "#25262e";
        fsBypassBtn.style.borderColor = state.bypass ? "#8a5c3c" : "#3a3a46";

        fsGridBtn.style.background = gridOpen ? "#264663" : "#25262e";
        fsGridBtn.style.borderColor = gridOpen ? "#4d89bf" : "#3a3a46";
        fsGridBtn.style.color = gridOpen ? "#fff" : "#d8d8e4";

        const stock = node.widgets?.find((w) => w?.name === "film_stock")?.value || "";
        const fmt = node.widgets?.find((w) => w?.name === "film_format")?.value || "";
        const dims = state.origWidth && state.origHeight ? `${state.origWidth}×${state.origHeight}` : "No media";
        statusEl.textContent = `${stock} · ${fmt} · ${dims}`;
    }

    async function renderFsPreview() {
        if (closed) return;
        const source = actions.getActiveSource();
        if (!source) {
            fsImg.style.display = "none";
            fsEmpty.style.display = "block";
            syncHeaderButtons();
            return;
        }
        if (fsAbort) fsAbort.abort();
        fsAbort = new AbortController();
        const rect = stage.getBoundingClientRect();
        const fitSize = Math.min(1600, Math.max(768, Math.round(Math.max(rect.width || 1024, rect.height || 768))));
        const cropSize = Math.min(960, Math.max(480, Math.round(Math.min(rect.width || 800, rect.height || 700))));
        const params = actions.buildPreviewParams(source);
        try {
            const resp = await api.fetchApi("/filmlab/preview", {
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
                signal: fsAbort.signal,
            });
            if (!resp.ok || closed) return;
            const blob = await resp.blob();
            if (closed) return;
            const url = URL.createObjectURL(blob);
            if (fsBlobUrl) URL.revokeObjectURL(fsBlobUrl);
            fsBlobUrl = url;
            fsImg.src = url;
            fsImg.style.display = "block";
            fsEmpty.style.display = "none";
            syncHeaderButtons();
        } catch (err) {
            if (err?.name !== "AbortError") syncHeaderButtons();
        }
    }

    function scheduleFsRefresh(ms = 60) {
        if (closed) return;
        if (fsTimer) clearTimeout(fsTimer);
        fsTimer = setTimeout(() => {
            fsTimer = null;
            renderFsPreview();
        }, ms);
    }

    async function loadStockGrid() {
        if (closed || !gridOpen) return;
        const source = actions.getActiveSource();
        if (!source) {
            gridPane.textContent = "";
            const emptyDiv = document.createElement("div");
            emptyDiv.style.cssText = "padding:32px;color:#8e8e9e;text-align:center;";
            emptyDiv.textContent = "No image loaded. Click Fetch first.";
            gridPane.appendChild(emptyDiv);
            return;
        }
        if (gridAbort) gridAbort.abort();
        gridAbort = new AbortController();
        gridPane.textContent = "";
        const loadingDiv = document.createElement("div");
        loadingDiv.style.cssText = "padding:32px;color:#9898a8;text-align:center;";
        loadingDiv.textContent = "Rendering 24 film stocks...";
        gridPane.appendChild(loadingDiv);
        try {
            const params = actions.buildPreviewParams(source);
            const resp = await api.fetchApi("/filmlab/stock_gallery", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ source, params, thumb_width: 220 }),
                signal: gridAbort.signal,
            });
            if (closed || !gridOpen) return;
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            if (closed || !gridOpen) return;
            const stocks = data.stocks || [];
            const curStock = node.widgets?.find((w) => w?.name === "film_stock")?.value;

            const byCat = new Map();
            for (const item of stocks) {
                const cat = item.category || "Other";
                if (!byCat.has(cat)) byCat.set(cat, []);
                byCat.get(cat).push(item);
            }

            gridPane.innerHTML = "";
            for (const [cat, items] of byCat.entries()) {
                const secTitle = document.createElement("div");
                secTitle.textContent = cat;
                secTitle.style.cssText = "font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#9fa3b8;margin:8px 0 10px 0;";
                gridPane.appendChild(secTitle);

                const grid = document.createElement("div");
                grid.style.cssText = "display:grid;grid-template-columns:repeat(auto-fill,minmax(168px,1fr));gap:10px;margin-bottom:18px;";

                for (const item of items) {
                    const card = document.createElement("button");
                    card.type = "button";
                    const selected = item.name === curStock;
                    card.style.cssText = [
                        "display:flex",
                        "flex-direction:column",
                        "padding:6px",
                        "border-radius:7px",
                        `border:2px solid ${selected ? "#4d89bf" : "#282a34"}`,
                        `background:${selected ? "#1c2532" : "#171820"}`,
                        "cursor:pointer",
                        "text-align:left",
                        "gap:6px",
                    ].join(";");
                    const thumb = document.createElement("img");
                    thumb.src = item.data_url;
                    thumb.style.cssText = "width:100%;aspect-ratio:4/3;object-fit:contain;background:#0a0b0e;border-radius:4px;";
                    const label = document.createElement("div");
                    label.textContent = item.name;
                    label.style.cssText = "font-size:11px;font-weight:600;color:#e5e5ee;line-height:1.25;";
                    card.append(thumb, label);

                    card.addEventListener("click", () => {
                        actions.setWidgetValue("film_stock", item.name);
                        for (const fn of controlSyncers) fn();
                        for (const c of gridPane.querySelectorAll("button")) {
                            c.style.borderColor = "#282a34";
                            c.style.background = "#171820";
                        }
                        card.style.borderColor = "#4d89bf";
                        card.style.background = "#1c2532";
                        syncHeaderButtons();
                        scheduleFsRefresh(10);
                    });
                    card.addEventListener("dblclick", () => {
                        gridOpen = false;
                        gridPane.style.display = "none";
                        syncHeaderButtons();
                    });
                    grid.appendChild(card);
                }
                gridPane.appendChild(grid);
            }
        } catch (err) {
            gridPane.textContent = "";
            const errDiv = document.createElement("div");
            errDiv.style.cssText = "padding:32px;color:#d67a7a;text-align:center;";
            errDiv.textContent = `Stock Grid failed: ${err?.message || err}`;
            gridPane.appendChild(errDiv);
        }
    }

    function buildSidebarControls() {
        sidebar.innerHTML = "";
        controlSyncers.length = 0;

        for (const grp of FULLSCREEN_GROUPS) {
            const card = document.createElement("div");
            card.style.cssText = "flex-shrink:0;background:#191b22;border:1px solid #2b2d38;border-radius:8px;overflow:hidden;";

            const hdr = document.createElement("div");
            hdr.style.cssText = "display:flex;align-items:center;justify-content:space-between;padding:8px 10px;background:#1f212a;border-bottom:1px solid #2b2d38;";
            const hdrTitle = document.createElement("span");
            hdrTitle.textContent = grp.title;
            hdrTitle.style.cssText = "font-size:12px;font-weight:700;color:#ececf4;";
            hdr.appendChild(hdrTitle);

            const bodyDiv = document.createElement("div");
            bodyDiv.style.cssText = "padding:8px 10px;display:flex;flex-direction:column;gap:8px;";

            if (grp.toggle) {
                const tw = node.widgets?.find((w) => w?.name === grp.toggle);
                if (tw) {
                    const chk = document.createElement("input");
                    chk.type = "checkbox";
                    chk.checked = Boolean(tw.value);
                    chk.style.cssText = "width:16px;height:16px;accent-color:#4d89bf;cursor:pointer;";
                    bodyDiv.style.display = chk.checked ? "flex" : "none";
                    chk.addEventListener("change", () => {
                        actions.setWidgetValue(tw.name, chk.checked);
                        bodyDiv.style.display = chk.checked ? "flex" : "none";
                        scheduleFsRefresh(10);
                    });
                    controlSyncers.push(() => {
                        chk.checked = Boolean(tw.value);
                        bodyDiv.style.display = chk.checked ? "flex" : "none";
                    });
                    hdr.appendChild(chk);
                }
            }

            for (const name of grp.names) {
                const w = node.widgets?.find((cw) => cw?.name === name);
                if (!w) continue;

                const row = document.createElement("div");
                row.style.cssText = "display:flex;flex-direction:column;gap:3px;";
                const top = document.createElement("div");
                top.style.cssText = "display:flex;justify-content:space-between;align-items:center;font-size:11px;color:#b8bac8;";
                const lbl = document.createElement("span");
                lbl.textContent = w.label || name;
                top.appendChild(lbl);

                const values = w.options?.values;
                if (Array.isArray(values)) {
                    const sel = document.createElement("select");
                    sel.style.cssText = "width:100%;padding:4px 6px;border-radius:4px;border:1px solid #353744;background:#121318;color:#ececf4;font-size:11px;";
                    for (const opt of values) {
                        const o = document.createElement("option");
                        o.value = opt;
                        o.textContent = opt;
                        sel.appendChild(o);
                    }
                    sel.value = w.value;
                    sel.addEventListener("change", () => {
                        actions.setWidgetValue(w.name, sel.value);
                        for (const fn of controlSyncers) fn();
                        syncHeaderButtons();
                        scheduleFsRefresh(20);
                    });
                    controlSyncers.push(() => { sel.value = w.value; });
                    row.append(top, sel);
                } else if (typeof w.value === "number") {
                    const min = w.options?.min ?? -10;
                    const max = w.options?.max ?? 10;
                    if (w.name === "seed" || max > 10000) {
                        const seedWrap = document.createElement("div");
                        seedWrap.style.cssText = "display:flex;gap:6px;align-items:center;";
                        const numInp = document.createElement("input");
                        numInp.type = "number";
                        numInp.min = String(min);
                        numInp.max = String(max);
                        numInp.step = "1";
                        numInp.value = String(w.value);
                        numInp.style.cssText = "flex:1;padding:4px 6px;border-radius:4px;border:1px solid #353744;background:#121318;color:#ececf4;font-size:11px;font-variant-numeric:tabular-nums;";
                        const randBtn = document.createElement("button");
                        randBtn.type = "button";
                        randBtn.textContent = "Rand";
                        randBtn.style.cssText = "padding:3px 8px;border-radius:4px;border:1px solid #3a3a46;background:#25262e;color:#d8d8e4;font-size:11px;cursor:pointer;";
                        numInp.addEventListener("change", () => {
                            const nv = Math.max(min, Math.min(max, Math.round(Number(numInp.value) || 0)));
                            numInp.value = String(nv);
                            actions.setWidgetValue(w.name, nv);
                            scheduleFsRefresh(40);
                        });
                        randBtn.addEventListener("click", () => {
                            const nv = Math.floor(Math.random() * 0x7FFFFFFF);
                            numInp.value = String(nv);
                            actions.setWidgetValue(w.name, nv);
                            scheduleFsRefresh(20);
                        });
                        controlSyncers.push(() => { numInp.value = String(w.value); });
                        seedWrap.append(numInp, randBtn);
                        row.append(top, seedWrap);
                    } else {
                        const step = w.options?.step2 ?? w.options?.step ?? (Number.isInteger(min) && Number.isInteger(max) && max > 100 ? 1 : 0.01);
                        const valEl = document.createElement("span");
                        valEl.style.cssText = "font-variant-numeric:tabular-nums;color:#e5e5ee;font-weight:600;";
                        const fmtNum = (v) => (step >= 1 ? String(Math.round(v)) : Number(v).toFixed(2));
                        valEl.textContent = fmtNum(w.value);
                        top.appendChild(valEl);

                        const slider = document.createElement("input");
                        slider.type = "range";
                        slider.min = String(min);
                        slider.max = String(max);
                        slider.step = String(step);
                        slider.value = String(w.value);
                        slider.style.cssText = "width:100%;accent-color:#4d89bf;cursor:pointer;";
                        slider.addEventListener("input", () => {
                            const nv = Number(slider.value);
                            valEl.textContent = fmtNum(nv);
                            actions.setWidgetValue(w.name, nv);
                            if (OPTICS_PRESET_FIELDS.has(w.name)) {
                                for (const fn of controlSyncers) fn();
                            }
                            scheduleFsRefresh(60);
                        });
                        controlSyncers.push(() => {
                            slider.value = String(w.value);
                            valEl.textContent = fmtNum(w.value);
                        });
                        row.append(top, slider);
                    }
                }
                bodyDiv.appendChild(row);
            }

            card.append(hdr, bodyDiv);
            sidebar.appendChild(card);
        }
    }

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
        if (!panDragging || state.mode !== "crop" || !state.origWidth || !state.origHeight) return;
        const dx = ev.clientX - panStartX;
        const dy = ev.clientY - panStartY;
        if (Math.abs(dx) > 3 || Math.abs(dy) > 3) panDragged = true;
        state.cx = Math.max(0, Math.min(1, panStartCx - dx / Math.max(state.origWidth, 1)));
        state.cy = Math.max(0, Math.min(1, panStartCy - dy / Math.max(state.origHeight, 1)));
    });
    fsImg.addEventListener("pointerup", () => {
        if (!panDragging) return;
        panDragging = false;
        fsImg.style.cursor = state.mode === "crop" ? "grab" : "zoom-in";
        if (panDragged) {
            scheduleFsRefresh(10);
            actions.scheduleNodeRefresh(10);
        }
    });
    fsImg.addEventListener("click", (ev) => {
        if (panDragged) {
            panDragged = false;
            return;
        }
        if (!fsImg.naturalWidth) return;
        if (state.mode === "fit") {
            const { cx, cy } = computeImageClickNormalized(fsImg, ev.clientX, ev.clientY);
            state.mode = "crop";
            state.cx = cx;
            state.cy = cy;
        } else {
            state.mode = "fit";
        }
        syncHeaderButtons();
        actions.syncHeader();
        renderFsPreview();
        actions.scheduleNodeRefresh(0);
    });

    fsModeBtn.addEventListener("click", () => {
        state.mode = state.mode === "crop" ? "fit" : "crop";
        syncHeaderButtons();
        actions.syncHeader();
        renderFsPreview();
        actions.scheduleNodeRefresh(0);
    });
    fsBypassBtn.addEventListener("click", () => {
        state.bypass = !state.bypass;
        syncHeaderButtons();
        actions.syncHeader();
        renderFsPreview();
        actions.scheduleNodeRefresh(0);
    });
    fsFetchBtn.addEventListener("click", async (ev) => {
        await actions.fetchUpstream(Boolean(ev.shiftKey));
        syncHeaderButtons();
        renderFsPreview();
        if (gridOpen) loadStockGrid();
    });
    fsGridBtn.addEventListener("click", () => {
        gridOpen = !gridOpen;
        gridPane.style.display = gridOpen ? "block" : "none";
        syncHeaderButtons();
        if (gridOpen) loadStockGrid();
    });
    fsResetBtn.addEventListener("click", () => {
        actions.resetDefaults();
        for (const fn of controlSyncers) fn();
        syncHeaderButtons();
        renderFsPreview();
    });

    function closeStudio() {
        if (closed) return;
        closed = true;
        window.removeEventListener("keydown", onKeyDown);
        if (fsAbort) fsAbort.abort();
        if (gridAbort) gridAbort.abort();
        if (fsTimer) clearTimeout(fsTimer);
        if (fsBlobUrl) URL.revokeObjectURL(fsBlobUrl);
        state._onExternalRefresh = null;
        overlay.remove();
    }
    function onKeyDown(ev) {
        if (ev.key === "Escape") closeStudio();
    }
    window.addEventListener("keydown", onKeyDown);
    fsCloseBtn.addEventListener("click", closeStudio);
    overlay.addEventListener("click", (ev) => {
        if (ev.target === overlay) closeStudio();
    });

    state._onExternalRefresh = () => {
        for (const fn of controlSyncers) fn();
        syncHeaderButtons();
        scheduleFsRefresh(20);
    };

    buildSidebarControls();
    syncHeaderButtons();
    renderFsPreview();
}

function attachPreviewWidget(node) {
    if (node._filmlabPreviewAttached) return;
    node._filmlabPreviewAttached = true;

    const state = {
        mode: "fit", // "fit" | "crop"
        cx: 0.5,
        cy: 0.5,
        bypass: false,
        hasMedia: false,
        ownOutput: null,
        inputCacheId: null,
        proxyWarning: false,
        fetchingUpstream: false,
        lastBlobUrl: null,
        abortCtrl: null,
        debounceTimer: null,
        resizeTimer: null,
        origWidth: 0,
        origHeight: 0,
        previewHeight: MIN_EMPTY_HEIGHT,
        lastObservedVpMax: 0,
        lastShowAdvanced: isShowAdvancedEnabled(node),
        bulkUpdating: false,
        _updatingFromStudio: false,
        suppressNextClick: false,
        _onExternalRefresh: null,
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

    const btnCss = [
        "padding:1px 6px",
        "border-radius:3px",
        "border:1px solid #3a3a44",
        "background:#25252c",
        "color:#c8c8d4",
        "font-size:10px",
        "cursor:pointer",
        "line-height:14px",
    ].join(";");

    const abBtn = document.createElement("button");
    abBtn.type = "button";
    abBtn.textContent = "Film";
    abBtn.title = "Toggle Film / Raw bypass in preview";
    abBtn.style.cssText = btnCss;

    const fetchBtn = document.createElement("button");
    fetchBtn.type = "button";
    fetchBtn.textContent = "Fetch";
    fetchBtn.title = "Fetch preview from upstream chain (Shift+Click runs upstream nodes)";
    fetchBtn.style.cssText = btnCss;

    const fullBtn = document.createElement("button");
    fullBtn.type = "button";
    fullBtn.textContent = "Fullscreen";
    fullBtn.title = "Open Fullscreen FilmLab Studio & Stock Grid";
    fullBtn.style.cssText = btnCss;

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.textContent = "Reset";
    resetBtn.title = "Reset all node settings to defaults";
    resetBtn.style.cssText = btnCss;

    rightControls.append(abBtn, fetchBtn, fullBtn, resetBtn);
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

    viewport.append(placeholder, img);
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

    function updateHeaderVisuals(cropBoxStr) {
        if (state.mode === "crop") {
            modeBadge.textContent = "1:1 CROP";
            modeBadge.style.background = "#c96a1b";
            modeBadge.style.color = "#fff";
            img.style.cursor = "grab";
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

        fetchBtn.style.opacity = state.fetchingUpstream ? "0.6" : "1";
        fetchBtn.textContent = state.fetchingUpstream ? "..." : "Fetch";

        const outW = node.widgets?.find((cw) => cw?.name === "output_space")?.value || "sRGB";
        const inW = node.widgets?.find((cw) => cw?.name === "input_space")?.value || "Auto (Detect)";
        const effOut = (!outW || outW === "Match Input") ? inW : outW;
        const nonSrgbOut = effOut && effOut !== "sRGB" && effOut !== "Auto (Detect)";
        const outBadge = nonSrgbOut ? ` · OUT: ${effOut} (raw HDR/Log)` : "";

        if (state.fetchingUpstream) {
            infoLabel.textContent = "Fetching upstream frame...";
        } else if (state.origWidth && state.origHeight) {
            const suffix = state.proxyWarning ? " · SDR proxy (Fetch for HDR)" : "";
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
        state.proxyWarning = false;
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

    function getActiveSource() {
        const upstreamSrc = resolveUpstreamSource(node, () => scheduleRefresh(40));
        const hasInputLinks = getMediaInputLinks(node).length > 0;
        if (!hasInputLinks) {
            state.inputCacheId = null;
        }
        const usingCacheId = hasInputLinks && Boolean(state.inputCacheId);
        return usingCacheId ? { cache_id: state.inputCacheId } : upstreamSrc || state.ownOutput;
    }

    function buildPreviewParamsForSource(source) {
        const previewParams = collectNodeParams(node);
        const usingCacheId = Boolean(source?.cache_id);
        if (
            !usingCacheId &&
            source &&
            source.direct === false &&
            previewParams.input_space &&
            previewParams.input_space !== "sRGB" &&
            previewParams.input_space !== "Auto (Detect)"
        ) {
            previewParams.input_space = "sRGB";
            state.proxyWarning = true;
        } else {
            state.proxyWarning = false;
        }
        return previewParams;
    }

    async function fetchUpstreamFrame(forceQueue = false) {
        const hasLinks = getMediaInputLinks(node).length > 0;
        const upstreamSrc = resolveUpstreamSource(node, () => scheduleRefresh(40));
        const needsQueue = forceQueue || (hasLinks && (!upstreamSrc || upstreamSrc.direct === false));

        if (!needsQueue || !hasLinks) {
            state.inputCacheId = null;
            state.ownOutput = null;
            await refreshPreview(false);
            return;
        }

        const prevCacheId = state.inputCacheId;
        const prevOwnOutput = state.ownOutput;
        state.fetchingUpstream = true;
        updateHeaderVisuals();
        let queued = false;
        try {
            if (typeof app.graphToPrompt === "function" && typeof api.queuePrompt === "function") {
                const prompt = await app.graphToPrompt();
                await api.queuePrompt(0, {
                    output: prompt.output,
                    workflow: prompt.workflow,
                    partial_execution_targets: [String(node.id)],
                });
                queued = true;
            } else if (typeof app.queuePrompt === "function") {
                await app.queuePrompt(0, 1);
                queued = true;
            }
            if (queued) {
                state.inputCacheId = null;
                state.ownOutput = null;
            }
        } catch (err) {
            state.inputCacheId = prevCacheId;
            state.ownOutput = prevOwnOutput;
            state.fetchingUpstream = false;
            updateHeaderVisuals();
            console.debug("[FilmLab] Fetch upstream execution skipped:", err);
        } finally {
            if (queued) {
                setTimeout(() => {
                    if (state.fetchingUpstream) {
                        state.fetchingUpstream = false;
                        updateHeaderVisuals();
                    }
                }, 8000);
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
        const source = getActiveSource();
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

        if (state.abortCtrl) {
            state.abortCtrl.abort();
        }
        state.abortCtrl = new AbortController();

        const vpMax = Math.max(viewport.clientWidth || 320, viewport.clientHeight || 220);
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const fitTargetSize = Math.min(1024, Math.max(384, Math.round(vpMax * dpr)));
        const cropSize = Math.min(512, Math.max(200, Math.round(vpMax)));

        const previewParams = buildPreviewParamsForSource(source);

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

            img.onload = null;
            img.src = nextUrl;
            img.style.display = "block";
            placeholder.style.display = "none";
            updateHeaderVisuals(cropBox);
        } catch (err) {
            if (err?.name === "AbortError") return;
            if (source.data_url) {
                img.onload = null;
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

    let nodePanning = false;
    let nodePanMoved = false;
    let nodePanX = 0;
    let nodePanY = 0;
    let nodeStartCx = 0.5;
    let nodeStartCy = 0.5;

    img.addEventListener("pointerdown", (ev) => {
        if (state.mode !== "crop") return;
        nodePanning = true;
        nodePanMoved = false;
        nodePanX = ev.clientX;
        nodePanY = ev.clientY;
        nodeStartCx = state.cx;
        nodeStartCy = state.cy;
        img.style.cursor = "grabbing";
        img.setPointerCapture?.(ev.pointerId);
    });

    img.addEventListener("pointermove", (ev) => {
        if (!nodePanning || state.mode !== "crop" || !state.origWidth || !state.origHeight) return;
        const dx = ev.clientX - nodePanX;
        const dy = ev.clientY - nodePanY;
        if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
            nodePanMoved = true;
            state.suppressNextClick = true;
        }
        state.cx = Math.max(0, Math.min(1, nodeStartCx - dx / Math.max(state.origWidth, 1)));
        state.cy = Math.max(0, Math.min(1, nodeStartCy - dy / Math.max(state.origHeight, 1)));
    });

    img.addEventListener("pointerup", () => {
        if (!nodePanning) return;
        nodePanning = false;
        img.style.cursor = state.mode === "crop" ? "grab" : "zoom-in";
        if (nodePanMoved) {
            scheduleRefresh(10);
            state._onExternalRefresh?.();
            setTimeout(() => { state.suppressNextClick = false; }, 30);
        }
    });

    img.addEventListener("dblclick", (ev) => {
        ev.stopPropagation();
        if (state.mode !== "fit") {
            state.mode = "fit";
            updateHeaderVisuals();
            scheduleRefresh(0);
            state._onExternalRefresh?.();
        }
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
        state._onExternalRefresh?.();
    });

    modeBadge.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.mode = state.mode === "crop" ? "fit" : "crop";
        updateHeaderVisuals();
        scheduleRefresh(0);
        state._onExternalRefresh?.();
    });

    abBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.bypass = !state.bypass;
        updateHeaderVisuals();
        scheduleRefresh(0);
        state._onExternalRefresh?.();
    });

    fetchBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        fetchUpstreamFrame(Boolean(ev.shiftKey));
    });

    function setWidgetValueFromExternal(name, value) {
        const w = node.widgets?.find((cw) => cw?.name === name);
        if (!w) return;
        state._updatingFromStudio = true;
        try {
            w.value = value;
            if (typeof w.callback === "function") {
                w.callback(value);
            }
            node.setDirtyCanvas?.(true, true);
            app.graph?.setDirtyCanvas?.(true, true);
        } finally {
            state._updatingFromStudio = false;
        }
    }

    function resetAllDefaults() {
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
    }

    fullBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        openFullscreenStudio(node, state, {
            getActiveSource,
            buildPreviewParams: buildPreviewParamsForSource,
            setWidgetValue: setWidgetValueFromExternal,
            syncHeader: () => updateHeaderVisuals(),
            scheduleNodeRefresh: scheduleRefresh,
            fetchUpstream: fetchUpstreamFrame,
            resetDefaults: resetAllDefaults,
        });
    });

    resetBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        resetAllDefaults();
        state._onExternalRefresh?.();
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
                    if (!state._updatingFromStudio) {
                        state._onExternalRefresh?.();
                    }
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
        state.fetchingUpstream = false;
        const previewList = output?.filmlab_preview || output?.images;
        if (previewList?.length) {
            state.ownOutput = previewList[0];
            state.inputCacheId = previewList[0]?.input_cache_id || null;
            scheduleRefresh(20);
            state._onExternalRefresh?.();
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
        if (state.debounceTimer) {
            clearTimeout(state.debounceTimer);
            state.debounceTimer = null;
        }
        clearPreview();
        return origRemoved?.apply(this, arguments);
    };

    node._filmlabScheduleRefresh = (delayMs = 120) => {
        scheduleRefresh(delayMs);
        state._onExternalRefresh?.();
    };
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
