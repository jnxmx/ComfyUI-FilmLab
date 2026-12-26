import { getApi } from "./runtime.js";
import { PICKER_DEFS, registerDynamicStockPresets } from "./constants.js";

function getSourceKey(source) {
    if (!source) return "none";
    if (source.cache_id) return `c:${source.cache_id}`;
    if (source.filename) return `f:${source.type || ""}:${source.subfolder || ""}:${source.filename}`;
    if (source.data_url) return `d:${source.data_url.length}:${source.data_url.slice(-24)}`;
    return "other";
}

function getRelevantGalleryKey(field, source, params, thumbWidth) {
    const sk = getSourceKey(source);
    const grade = [
        `ev=${params.exposure_ev ?? 0}`,
        `wrm=${params.warmth ?? 0}`,
        `pp=${params.push_pull ?? 0}`,
        `bb=${params.bleach_bypass ?? 0}`,
        `ill=${params.illuminant_filter ?? ""}`,
        `pr=${params.printer_red ?? 0}`,
        `pg=${params.printer_green ?? 0}`,
        `pb=${params.printer_blue ?? 0}`,
        `pf=${params.pre_flash ?? 0}`,
        `sat=${params.subtractive_sat_offset ?? 0}`,
        `toe=${params.shadow_toe_offset ?? 0}`,
        `bl=${params.black_lift_offset ?? 0}`,
        `dir=${params.dir_strength ?? 0.85}`,
    ].join("|");
    const base = `${field}|tw=${thumbWidth}|${sk}|in=${params.input_space || ""}|out=${params.output_space || ""}|${grade}`;
    if (field === "film_stock") {
        return `${base}|rm=${params.readout_mode}|lo=${params.enable_lens_optics}|hal=${params.enable_halation_gate}|hs=${params.halation_strength}|lv=${params.lens_vignette}|cs=${params.color_strength}`;
    }
    if (field === "readout_mode") {
        return `${base}|st=${params.film_stock}|cs=${params.color_strength}|fc=${params.enable_film_color}`;
    }
    if (field === "film_format" || field === "grain_mode") {
        return `${base}|st=${params.film_stock}|fmt=${params.film_format}|gs=${params.grain_strength}|gr=${params.grain_radius}|gd=${params.grain_dev}|csf=${params.cloud_softness}|cc=${params.color_correlation}|sf=${params.sigma_filter}|sq=${params.anamorphic_squeeze}`;
    }
    if (field === "optics_preset" || field === "lens_diffusion_filter") {
        return `${base}|st=${params.film_stock}|fc=${params.enable_film_color}|ds=${params.diffusion_strength}|hs=${params.halation_strength}|lv=${params.lens_vignette}`;
    }
    if (field === "illuminant_filter") {
        return `${base}|st=${params.film_stock}|rm=${params.readout_mode}|cs=${params.color_strength}`;
    }
    return base;
}

export function createSegmentedEnumControl({ name, label, values, getValue, onChange }) {
    const row = document.createElement("div");
    row.className = "fl-seg-row";

    const top = document.createElement("div");
    top.className = "fl-ctrl-top";
    const lbl = document.createElement("span");
    lbl.textContent = label || name;
    top.appendChild(lbl);

    const wrap = document.createElement("div");
    wrap.className = "fl-seg-wrap";
    const btns = [];
    for (const opt of values) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "fl-seg-opt";
        b.textContent = opt;
        b.addEventListener("click", () => {
            onChange(opt);
            sync();
        });
        btns.push({ opt, b });
        wrap.appendChild(b);
    }

    function sync() {
        const cur = getValue();
        for (const { opt, b } of btns) {
            b.classList.toggle("active", opt === cur);
        }
    }
    sync();
    row.append(top, wrap);
    return { element: row, sync };
}

export function createGalleryController({
    containerEl,
    getActiveSource,
    buildPreviewParams,
    getWidgetValue,
    onSelectValue,
    onThumbResolved,
    onClose,
    tooltipCtrl = null,
    onPresetsReloaded = null,
}) {
    const cache = new Map(); // key -> items[]
    let activeField = null;
    let activeAbort = null;
    let hydrateAbort = null;
    let lastItems = [];

    let activeCategory = "";

    const bar = document.createElement("div");
    bar.className = "fl-gallery-bar";

    const titleWrap = document.createElement("div");
    titleWrap.className = "fl-gallery-title";
    const titleSpan = document.createElement("span");
    const countBadge = document.createElement("span");
    countBadge.className = "fl-pill-badge";
    const cropBadge = document.createElement("span");
    cropBadge.className = "fl-pill-badge";
    cropBadge.textContent = "1:1 CROP";
    cropBadge.style.display = "none";
    cropBadge.style.color = "#ffd29e";
    cropBadge.style.background = "#3d2914";
    titleWrap.append(titleSpan, countBadge, cropBadge);

    const rightBar = document.createElement("div");
    rightBar.style.cssText = "display:flex;align-items:center;gap:8px;";

    const searchWrap = document.createElement("div");
    searchWrap.className = "fl-gallery-search-wrap";
    const searchInp = document.createElement("input");
    searchInp.type = "text";
    searchInp.className = "fl-gallery-search";
    searchInp.placeholder = "Filter presets...";
    const clearSearchBtn = document.createElement("button");
    clearSearchBtn.type = "button";
    clearSearchBtn.className = "fl-gallery-search-clear";
    clearSearchBtn.title = "Clear filter";
    clearSearchBtn.textContent = "×";
    searchWrap.append(searchInp, clearSearchBtn);

    const reloadBtn = document.createElement("button");
    reloadBtn.type = "button";
    reloadBtn.className = "fl-gallery-reload";
    reloadBtn.textContent = "Reload JSON";
    reloadBtn.style.display = "none";
    reloadBtn.title = "Rescan presets/looks/ and presets/user/ for external JSON looks";
    reloadBtn.addEventListener("click", async () => {
        if (reloadBtn.disabled) return;
        reloadBtn.disabled = true;
        reloadBtn.textContent = "Reloading...";
        try {
            const resp = await getApi().fetchApi("/filmlab/reload_presets", { method: "POST" });
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            const presets = data.presets || [];
            if (Array.isArray(presets)) {
                syncGrainPresetsFromList(presets);
                if (onPresetsReloaded) onPresetsReloaded(presets);
            }
            for (const key of Array.from(cache.keys())) {
                if (key.startsWith("film_stock|")) cache.delete(key);
            }
            if (activeField === "film_stock") {
                countBadge.textContent = `${presets.length} options`;
                const items = await fetchGallery("film_stock", 200);
                if (items && activeField === "film_stock") {
                    lastItems = items;
                    renderItems(items);
                }
            }
        } catch (err) {
            bodyEl.textContent = "";
            const errEl = document.createElement("div");
            errEl.style.cssText = "padding:32px;color:#e07a7a;text-align:center;";
            errEl.textContent = `Reload failed: ${err?.message || err}`;
            bodyEl.appendChild(errEl);
        } finally {
            reloadBtn.disabled = false;
            reloadBtn.textContent = "Reload JSON";
        }
    });

    const backBtn = document.createElement("button");
    backBtn.type = "button";
    backBtn.className = "fl-btn accent";
    backBtn.textContent = "Back to Canvas (Esc)";
    backBtn.addEventListener("click", () => close());

    rightBar.append(reloadBtn, searchWrap, backBtn);
    bar.append(titleWrap, rightBar);

    function syncGrainPresetsFromList(items) {
        registerDynamicStockPresets(items);
    }

    const pillsBar = document.createElement("div");
    pillsBar.className = "fl-gallery-pills";
    pillsBar.style.display = "none";

    const bodyEl = document.createElement("div");
    bodyEl.className = "fl-gallery-body";
    containerEl.append(bar, pillsBar, bodyEl);

    function renderCategoryPills(items) {
        const cats = [];
        for (const it of items) {
            const c = it.category || "Options";
            if (!cats.includes(c)) cats.push(c);
        }
        pillsBar.textContent = "";
        if (cats.length <= 1) {
            pillsBar.style.display = "none";
            return;
        }
        pillsBar.style.display = "flex";
        const allCats = ["", ...cats];
        for (const cat of allCats) {
            const pill = document.createElement("button");
            pill.type = "button";
            pill.className = "fl-gallery-pill";
            if (activeCategory === cat) pill.classList.add("active");
            pill.textContent = cat || "All";
            pill.addEventListener("click", () => {
                if (activeCategory === cat) return;
                activeCategory = cat;
                renderItems(lastItems);
            });
            pillsBar.appendChild(pill);
        }
    }

    function renderItems(items) {
        renderCategoryPills(items);
        const query = searchInp.value.trim().toLowerCase();
        const filtered = items.filter((it) => {
            if (activeCategory && (it.category || "Options") !== activeCategory) return false;
            if (!query) return true;
            return (
                it.name.toLowerCase().includes(query) ||
                (it.category || "").toLowerCase().includes(query) ||
                (it.subtitle || "").toLowerCase().includes(query)
            );
        });

        bodyEl.textContent = "";
        if (!filtered.length) {
            const empty = document.createElement("div");
            empty.style.cssText = "padding:32px;color:#8e94a8;text-align:center;";
            empty.textContent = "No matching options.";
            bodyEl.appendChild(empty);
            return;
        }

        const curVal = getWidgetValue(activeField);
        const byCat = new Map();
        for (const item of filtered) {
            const cat = item.category || "Options";
            if (!byCat.has(cat)) byCat.set(cat, []);
            byCat.get(cat).push(item);
        }

        for (const [cat, catItems] of byCat.entries()) {
            const catHdr = document.createElement("div");
            catHdr.className = "fl-gallery-cat";
            catHdr.textContent = cat;
            bodyEl.appendChild(catHdr);

            const grid = document.createElement("div");
            grid.className = "fl-gallery-grid";

            for (const item of catItems) {
                const isSelected = item.name === curVal;
                const card = document.createElement("button");
                card.type = "button";
                card.className = "fl-gallery-card";
                if (isSelected) card.classList.add("selected");

                const thumbWrap = document.createElement("div");
                thumbWrap.className = `fl-gallery-thumb-wrap${item.is_crop ? " is-crop" : ""}`;
                const thumb = document.createElement("img");
                thumb.className = "fl-gallery-thumb";
                thumb.loading = "lazy";
                thumb.src = item.data_url;
                thumb.alt = item.name;
                thumbWrap.appendChild(thumb);
                if (isSelected) {
                    const activeBadge = document.createElement("span");
                    activeBadge.className = "fl-gallery-active-badge";
                    activeBadge.textContent = "Active";
                    thumbWrap.appendChild(activeBadge);
                }

                const meta = document.createElement("div");
                meta.className = "fl-gallery-card-meta";
                const nameEl = document.createElement("div");
                nameEl.className = "fl-gallery-card-name";
                nameEl.textContent = item.name;

                const subEl = document.createElement("div");
                subEl.className = "fl-gallery-card-sub";
                subEl.textContent = item.subtitle || "";
                meta.append(nameEl, subEl);

                card.append(thumbWrap, meta);
                if (tooltipCtrl && (item.description || item.subtitle)) {
                    tooltipCtrl.attach(card, {
                        title: item.name,
                        badge: item.is_external ? "JSON" : (item.category || ""),
                        summary: item.description || item.subtitle,
                        tip: item.description && item.subtitle ? item.subtitle : "",
                    });
                }
                card.addEventListener("click", () => {
                    tooltipCtrl?.hide();
                    onSelectValue(activeField, item.name, item.data_url);
                    close();
                });
                grid.appendChild(card);
            }
            bodyEl.appendChild(grid);
        }
    }

    searchInp.addEventListener("input", () => {
        clearSearchBtn.style.display = searchInp.value ? "inline-flex" : "none";
        if (activeField && lastItems.length) {
            renderItems(lastItems);
        }
    });
    clearSearchBtn.addEventListener("click", () => {
        searchInp.value = "";
        clearSearchBtn.style.display = "none";
        if (activeField && lastItems.length) {
            renderItems(lastItems);
        }
        searchInp.focus();
    });

    async function fetchGallery(field, thumbWidth = 200, signal = null) {
        const source = getActiveSource();
        if (!source) return null;
        const params = buildPreviewParams(source);
        const key = getRelevantGalleryKey(field, source, params, thumbWidth);
        if (cache.has(key)) {
            const hit = cache.get(key);
            cache.delete(key);
            cache.set(key, hit);
            return hit;
        }
        const resp = await getApi().fetchApi("/filmlab/option_gallery", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ field, source, params, thumb_width: thumbWidth }),
            signal: signal || activeAbort?.signal,
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();
        const items = data.items || [];
        if (field === "film_stock") {
            syncGrainPresetsFromList(items);
        }
        cache.set(key, items);
        if (cache.size > 24) {
            const oldestKey = cache.keys().next().value;
            cache.delete(oldestKey);
        }
        return items;
    }

    async function open(field) {
        if (activeField === field && containerEl.style.display === "flex") {
            close();
            return;
        }
        activeField = field;
        activeCategory = "";
        const def = PICKER_DEFS[field] || { title: field, searchable: false, count: 0, isCrop: false };
        titleSpan.textContent = def.title;
        countBadge.textContent = def.count ? `${def.count} options` : "";
        cropBadge.style.display = def.isCrop ? "inline-block" : "none";
        reloadBtn.style.display = field === "film_stock" ? "inline-flex" : "none";
        searchInp.value = "";
        clearSearchBtn.style.display = "none";
        searchWrap.style.display = def.searchable ? "flex" : "none";
        pillsBar.style.display = "none";
        containerEl.style.display = "flex";

        const source = getActiveSource();
        if (!source) {
            bodyEl.textContent = "";
            const empty = document.createElement("div");
            empty.style.cssText = "padding:32px;color:#8e94a8;text-align:center;";
            empty.textContent = "Connect an image/video or click Fetch first to render visual previews.";
            bodyEl.appendChild(empty);
            return;
        }

        if (activeAbort) activeAbort.abort();
        activeAbort = new AbortController();

        bodyEl.textContent = "";
        const loading = document.createElement("div");
        loading.style.cssText = "padding:36px;color:#9da4ba;text-align:center;font-size:13px;";
        loading.textContent = `Rendering ${def.title}...`;
        bodyEl.appendChild(loading);

        try {
            const items = await fetchGallery(field, 200);
            if (!items || activeField !== field) return;
            lastItems = items;
            countBadge.textContent = `${items.length} options`;
            const curVal = getWidgetValue(field);
            const activeItem = items.find((it) => it.name === curVal);
            if (activeItem && onThumbResolved) {
                onThumbResolved(field, activeItem.data_url);
            }
            renderItems(items);
            if (def.searchable) searchInp.focus();
        } catch (err) {
            if (err?.name === "AbortError" || activeField !== field) return;
            bodyEl.textContent = "";
            const errEl = document.createElement("div");
            errEl.style.cssText = "padding:32px;color:#e07a7a;text-align:center;";
            errEl.textContent = `Preview grid failed: ${err?.message || err}`;
            bodyEl.appendChild(errEl);
        }
    }

    async function hydrateSelectedThumb(field) {
        try {
            const source = getActiveSource();
            if (!source) return;
            if (!hydrateAbort) hydrateAbort = new AbortController();
            const items = await fetchGallery(field, 200, hydrateAbort.signal);
            if (!items) return;
            const curVal = getWidgetValue(field);
            const match = items.find((it) => it.name === curVal);
            if (match && onThumbResolved) {
                onThumbResolved(field, match.data_url);
            }
        } catch (_) {
            // Best-effort mini preview hydration (ignore AbortError on Studio close)
        }
    }

    function close() {
        if (!activeField && containerEl.style.display === "none") return;
        activeField = null;
        if (activeAbort) {
            activeAbort.abort();
            activeAbort = null;
        }
        containerEl.style.display = "none";
        if (onClose) onClose();
    }

    function isOpen() {
        return activeField !== null && containerEl.style.display === "flex";
    }

    function getActiveField() {
        return activeField;
    }

    function destroy() {
        close();
        if (hydrateAbort) {
            hydrateAbort.abort();
            hydrateAbort = null;
        }
        cache.clear();
    }

    return { open, close, isOpen, getActiveField, hydrateSelectedThumb, destroy };
}
