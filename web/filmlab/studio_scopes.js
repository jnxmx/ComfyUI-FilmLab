/** Live Color Scopes (Histogram / RGB Parade), Pixel Loupe, and 1:1 Navigator Mini-Map. */

function drawHistogram(ctx, w, h, data, pixelCount) {
    const rBins = new Float32Array(256);
    const gBins = new Float32Array(256);
    const bBins = new Float32Array(256);
    const yBins = new Float32Array(256);
    let blacks = 0;
    let clips = 0;

    for (let i = 0; i < data.length; i += 4) {
        const r = data[i];
        const g = data[i + 1];
        const b = data[i + 2];
        const y = Math.min(255, Math.max(0, Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b)));
        rBins[r]++;
        gBins[g]++;
        bBins[b]++;
        yBins[y]++;
        if (y <= 1) blacks++;
        if (r >= 254 || g >= 254 || b >= 254) clips++;
    }

    let maxVal = 1;
    for (let i = 1; i < 255; i++) {
        if (rBins[i] > maxVal) maxVal = rBins[i];
        if (gBins[i] > maxVal) maxVal = gBins[i];
        if (bBins[i] > maxVal) maxVal = bBins[i];
        if (yBins[i] > maxVal) maxVal = yBins[i];
    }

    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    for (let q = 1; q < 4; q++) {
        const x = Math.round((w * q) / 4) + 0.5;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
    }

    const curves = [
        [rBins, "rgba(240, 88, 88, 0.78)"],
        [gBins, "rgba(92, 210, 128, 0.75)"],
        [bBins, "rgba(96, 165, 250, 0.80)"],
        [yBins, "rgba(232, 236, 245, 0.85)"],
    ];
    for (const [bins, color] of curves) {
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        for (let i = 0; i < 256; i++) {
            const x = (i / 255) * w;
            const norm = Math.sqrt(Math.min(1, bins[i] / maxVal));
            const y = h - norm * (h - 6) - 2;
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.stroke();
    }
    return {
        blkPct: ((blacks / Math.max(pixelCount, 1)) * 100).toFixed(1),
        clipPct: ((clips / Math.max(pixelCount, 1)) * 100).toFixed(1),
    };
}

function drawParade(ctx, w, h, imgData, srcW, srcH) {
    const data = imgData.data;
    ctx.clearRect(0, 0, w, h);
    const thirdW = w / 3;
    const cols = Math.max(16, Math.min(srcW, Math.floor(thirdW)));
    const colors = [
        [0, "rgba(244, 92, 92, 0.42)"],
        [1, "rgba(88, 214, 132, 0.40)"],
        [2, "rgba(96, 168, 255, 0.44)"],
    ];

    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    for (let g = 1; g < 4; g++) {
        const gy = Math.round((h * g) / 4) + 0.5;
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
    }
    for (let ch = 1; ch < 3; ch++) {
        const gx = Math.round(thirdW * ch) + 0.5;
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.stroke();
    }

    let blacks = 0;
    let clips = 0;
    for (let i = 0; i < data.length; i += 4) {
        const y = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
        if (y <= 1) blacks++;
        if (data[i] >= 254 || data[i + 1] >= 254 || data[i + 2] >= 254) clips++;
    }

    for (const [chIdx, color] of colors) {
        ctx.fillStyle = color;
        const xOff = chIdx * thirdW;
        for (let cx = 0; cx < cols; cx++) {
            const sx = Math.min(srcW - 1, Math.floor((cx / cols) * srcW));
            const px = xOff + (cx / cols) * thirdW;
            const stepY = Math.max(1, Math.floor(srcH / 48));
            for (let sy = 0; sy < srcH; sy += stepY) {
                const v = data[(sy * srcW + sx) * 4 + chIdx];
                const py = h - (v / 255) * (h - 4) - 2;
                ctx.fillRect(px, py, 1.4, 1.4);
            }
        }
    }
    const pixelCount = Math.max(srcW * srcH, 1);
    return {
        blkPct: ((blacks / pixelCount) * 100).toFixed(1),
        clipPct: ((clips / pixelCount) * 100).toFixed(1),
    };
}

export function createScopesController({ onClose = null } = {}) {
    let visible = false;
    let mode = "hist"; // "hist" | "parade"
    let rafId = null;
    let sampleCanvas = null;

    const panel = document.createElement("div");
    panel.className = "fl-scopes-hud";
    panel.setAttribute("role", "region");
    panel.setAttribute("aria-label", "Color Scopes");

    const hdr = document.createElement("div");
    hdr.className = "fl-scopes-hdr";

    const modeBtn = document.createElement("button");
    modeBtn.type = "button";
    modeBtn.className = "fl-scopes-mode";
    modeBtn.textContent = "RGB+Y HIST";
    modeBtn.title = "Switch Histogram ↔ RGB Parade";

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "fl-scopes-close";
    closeBtn.textContent = "×";
    closeBtn.setAttribute("aria-label", "Close scopes");

    hdr.append(modeBtn, closeBtn);

    const canvas = document.createElement("canvas");
    canvas.className = "fl-scopes-canvas";
    canvas.width = 240;
    canvas.height = 96;

    const foot = document.createElement("div");
    foot.className = "fl-scopes-foot";
    const blkEl = document.createElement("span");
    blkEl.textContent = "BLK 0.0%";
    const clipEl = document.createElement("span");
    clipEl.textContent = "CLIP 0.0%";
    foot.append(blkEl, clipEl);

    panel.append(hdr, canvas, foot);

    let lastImgEl = null;

    function renderNow(imgEl) {
        if (!visible || !imgEl || !imgEl.naturalWidth || !imgEl.naturalHeight) return;
        try {
            const maxDim = 220;
            const scale = Math.min(1, maxDim / Math.max(imgEl.naturalWidth, imgEl.naturalHeight));
            const sw = Math.max(16, Math.round(imgEl.naturalWidth * scale));
            const sh = Math.max(16, Math.round(imgEl.naturalHeight * scale));
            if (!sampleCanvas) sampleCanvas = document.createElement("canvas");
            sampleCanvas.width = sw;
            sampleCanvas.height = sh;
            const sctx = sampleCanvas.getContext("2d", { willReadFrequently: true });
            sctx.drawImage(imgEl, 0, 0, sw, sh);
            const imgData = sctx.getImageData(0, 0, sw, sh);
            const ctx = canvas.getContext("2d");
            const stats = mode === "parade"
                ? drawParade(ctx, canvas.width, canvas.height, imgData, sw, sh)
                : drawHistogram(ctx, canvas.width, canvas.height, imgData.data, sw * sh);
            blkEl.textContent = `BLK ${stats.blkPct}%`;
            clipEl.textContent = `CLIP ${stats.clipPct}%`;
            clipEl.classList.toggle("warn", Number(stats.clipPct) > 0.5);
        } catch (_) {
            // Tainted or unavailable canvas
        }
    }

    function update(imgEl) {
        lastImgEl = imgEl;
        if (!visible) return;
        if (typeof window.cancelAnimationFrame === "function" && rafId !== null) {
            window.cancelAnimationFrame(rafId);
        }
        if (typeof window.requestAnimationFrame === "function") {
            rafId = window.requestAnimationFrame(() => {
                rafId = null;
                renderNow(imgEl);
            });
        } else {
            renderNow(imgEl);
        }
    }

    function setVisible(next) {
        visible = Boolean(next);
        panel.classList.toggle("visible", visible);
        if (visible && lastImgEl) update(lastImgEl);
    }

    modeBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        mode = mode === "hist" ? "parade" : "hist";
        modeBtn.textContent = mode === "hist" ? "RGB+Y HIST" : "RGB PARADE";
        if (lastImgEl) renderNow(lastImgEl);
    });
    closeBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        setVisible(false);
        onClose?.();
    });

    function destroy() {
        if (typeof window.cancelAnimationFrame === "function" && rafId !== null) {
            window.cancelAnimationFrame(rafId);
            rafId = null;
        }
        sampleCanvas = null;
        panel.remove();
    }

    return {
        element: panel,
        update,
        setVisible,
        isVisible: () => visible,
        getMode: () => mode,
        destroy,
    };
}

function rgbToHex(r, g, b) {
    const h = (n) => Math.max(0, Math.min(255, n)).toString(16).padStart(2, "0");
    return `#${h(r)}${h(g)}${h(b)}`.toUpperCase();
}

export function createPixelLoupeController() {
    const pill = document.createElement("div");
    pill.className = "fl-loupe-pill";
    let cacheMap = new WeakMap();

    function sampleImage(imgEl, normX, normY) {
        if (!imgEl || !imgEl.naturalWidth || !imgEl.naturalHeight) return null;
        try {
            let entry = cacheMap.get(imgEl);
            if (!entry || entry.src !== imgEl.src) {
                const canvas = document.createElement("canvas");
                canvas.width = imgEl.naturalWidth;
                canvas.height = imgEl.naturalHeight;
                canvas.getContext("2d", { willReadFrequently: true }).drawImage(imgEl, 0, 0);
                entry = { canvas, src: imgEl.src };
                cacheMap.set(imgEl, entry);
            }
            const px = Math.max(0, Math.min(imgEl.naturalWidth - 1, Math.floor(normX * imgEl.naturalWidth)));
            const py = Math.max(0, Math.min(imgEl.naturalHeight - 1, Math.floor(normY * imgEl.naturalHeight)));
            const d = entry.canvas.getContext("2d").getImageData(px, py, 1, 1).data;
            return { x: px, y: py, r: d[0], g: d[1], b: d[2] };
        } catch (_) {
            return null;
        }
    }

    function update(imgEl, rawImgEl, normX, normY, isSplit) {
        const s = sampleImage(imgEl, normX, normY);
        if (!s) {
            pill.classList.remove("visible");
            return;
        }
        const ire = Math.round(((0.2126 * s.r + 0.7152 * s.g + 0.0722 * s.b) / 255) * 100);
        const hex = rgbToHex(s.r, s.g, s.b);
        if (isSplit && rawImgEl && rawImgEl.naturalWidth) {
            const rs = sampleImage(rawImgEl, normX, normY);
            if (rs) {
                pill.textContent = `${s.x},${s.y} · RAW ${rs.r},${rs.g},${rs.b} → FILM ${s.r},${s.g},${s.b} · ${ire}% IRE`;
                pill.classList.add("visible");
                return;
            }
        }
        pill.textContent = `${s.x},${s.y} · RGB ${s.r},${s.g},${s.b} · ${ire}% IRE · ${hex}`;
        pill.classList.add("visible");
    }

    function hide() {
        pill.classList.remove("visible");
    }

    function invalidate() {
        cacheMap = new WeakMap();
    }

    return { element: pill, update, hide, invalidate };
}

export function createNavigatorMiniMap({ onPanTo }) {
    const wrap = document.createElement("div");
    wrap.className = "fl-minimap";
    wrap.setAttribute("aria-label", "Crop navigator");

    const img = document.createElement("img");
    img.className = "fl-minimap-img";
    img.draggable = false;

    const box = document.createElement("div");
    box.className = "fl-minimap-box";

    wrap.append(img, box);

    let dragging = false;
    function panFromEvent(ev) {
        const rect = wrap.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const cx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
        const cy = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
        onPanTo?.(cx, cy);
    }

    wrap.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        dragging = true;
        wrap.setPointerCapture?.(ev.pointerId);
        panFromEvent(ev);
    });
    wrap.addEventListener("pointermove", (ev) => {
        if (!dragging) return;
        panFromEvent(ev);
    });
    const endDrag = () => {
        dragging = false;
    };
    wrap.addEventListener("pointerup", endDrag);
    wrap.addEventListener("pointercancel", endDrag);

    function update({ visible, src, cropBoxStr, origW, origH }) {
        wrap.classList.toggle("visible", Boolean(visible && src));
        if (!visible || !src) return;
        if (img.src !== src) img.src = src;
        const parts = String(cropBoxStr || "").split(",").map(Number);
        if (parts.length === 4 && origW > 0 && origH > 0 && parts.every(Number.isFinite)) {
            const [x0, y0, x1, y1] = parts;
            box.style.left = `${(x0 / origW) * 100}%`;
            box.style.top = `${(y0 / origH) * 100}%`;
            box.style.width = `${Math.max(6, ((x1 - x0) / origW) * 100)}%`;
            box.style.height = `${Math.max(6, ((y1 - y0) / origH) * 100)}%`;
        }
    }

    return { element: wrap, update };
}
