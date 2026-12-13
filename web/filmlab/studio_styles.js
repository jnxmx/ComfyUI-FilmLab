const STYLE_ID = "filmlab-studio-v2-styles";

const CSS_TEXT = `
.filmlab-node-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    width: 100%;
    height: 100%;
    padding: 5px 8px;
    box-sizing: border-box;
    background: linear-gradient(180deg, #1a1d26 0%, #14161e 100%);
    border: 1px solid #2b2f3d;
    border-radius: 7px;
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    user-select: none;
}
.filmlab-node-open-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 5px;
    border: 1px solid #4d89bf;
    background: linear-gradient(180deg, #2d557a 0%, #234361 100%);
    color: #ffffff;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    flex-shrink: 0;
    transition: background 120ms ease, border-color 120ms ease;
}
.filmlab-node-open-btn:hover {
    background: linear-gradient(180deg, #376691 0%, #2a5175 100%);
    border-color: #6aa7de;
}
.filmlab-node-status {
    flex: 1;
    min-width: 0;
    font-size: 11px;
    color: #a4a9ba;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.filmlab-node-status.warn {
    color: #e0a96d;
}
.filmlab-node-fetch-btn {
    padding: 5px 9px;
    border-radius: 5px;
    border: 1px solid #353948;
    background: #20232d;
    color: #cfd4e2;
    font-size: 11px;
    font-weight: 500;
    cursor: pointer;
    flex-shrink: 0;
}
.filmlab-node-fetch-btn:hover {
    background: #2b2f3c;
    color: #ffffff;
}

#filmlab-fullscreen-studio {
    position: fixed;
    inset: 0;
    z-index: 99999;
    background: #090a0e;
    color: #e7e9f0;
    display: flex;
    flex-direction: column;
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    user-select: none;
}
#filmlab-fullscreen-studio * {
    box-sizing: border-box;
}
.fl-topbar {
    height: 44px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 0 14px;
    background: #12141b;
    border-bottom: 1px solid #242733;
}
.fl-topbar-left, .fl-topbar-right {
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
}
.fl-brand {
    font-size: 13.5px;
    font-weight: 700;
    letter-spacing: 0.02em;
    color: #ffffff;
    white-space: nowrap;
}
.fl-space-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 9px;
    border-radius: 5px;
    border: 1px solid #2e3342;
    background: #191c25;
    color: #cfd5e6;
    font-size: 11px;
    cursor: pointer;
    white-space: nowrap;
}
.fl-space-pill:hover {
    border-color: #4d89bf;
    color: #ffffff;
}
.fl-space-pill.active {
    border-color: #4d89bf;
    background: #1f3347;
    color: #ffffff;
}
.fl-space-pill.warn {
    border-color: #8c6239;
    color: #e6b073;
}
.fl-space-pill .fl-k {
    color: #7c8398;
    font-weight: 600;
}
.fl-dims {
    font-size: 11px;
    color: #848a9e;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.fl-btn {
    padding: 5px 10px;
    border-radius: 5px;
    border: 1px solid #323645;
    background: #1d2029;
    color: #d7dbe8;
    font-size: 11.5px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
    line-height: 15px;
}
.fl-btn:hover {
    background: #272b37;
    color: #ffffff;
}
.fl-btn.accent {
    background: #244462;
    border-color: #4d89bf;
    color: #ffffff;
}
.fl-btn.warn {
    background: #463124;
    border-color: #9e653a;
    color: #ffd7b5;
}
.fl-btn.crop {
    background: #b85d19;
    border-color: #e07b32;
    color: #ffffff;
}
.fl-seg {
    display: inline-flex;
    background: #111319;
    border: 1px solid #2c303e;
    border-radius: 5px;
    padding: 2px;
    gap: 2px;
}
.fl-seg-btn {
    border: 0;
    background: transparent;
    color: #8c92a6;
    font-size: 11px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 3px;
    cursor: pointer;
    white-space: nowrap;
}
.fl-seg-btn.active {
    background: #244462;
    color: #ffffff;
}
.fl-seg-btn.adv.active {
    background: #5a3d1c;
    color: #ffd9a8;
}

.fl-stage {
    position: relative;
    flex: 1 1 auto;
    min-height: 180px;
    background: #08090c;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}
.fl-stage-img {
    width: 100%;
    height: 100%;
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    display: none;
}
.fl-stage-empty {
    color: #7d8396;
    font-size: 13px;
    padding: 24px;
    text-align: center;
}
.fl-stage-hint {
    position: absolute;
    bottom: 10px;
    left: 50%;
    transform: translateX(-50%);
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(13, 15, 21, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.08);
    color: #a9afbf;
    font-size: 10.5px;
    pointer-events: none;
    white-space: nowrap;
}

.fl-gallery {
    display: none;
    position: absolute;
    inset: 0;
    background: #0c0e13;
    flex-direction: column;
    z-index: 6;
}
.fl-gallery-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 16px;
    background: #13161f;
    border-bottom: 1px solid #252936;
    flex-shrink: 0;
}
.fl-gallery-title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    font-weight: 700;
    color: #f0f2f8;
}
.fl-pill-badge {
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    background: #232836;
    color: #9bb8d6;
    letter-spacing: 0.03em;
}
.fl-gallery-search {
    width: 220px;
    padding: 5px 9px;
    border-radius: 5px;
    border: 1px solid #303545;
    background: #0c0e13;
    color: #eceff7;
    font-size: 11.5px;
    outline: none;
}
.fl-gallery-search:focus {
    border-color: #4d89bf;
}
.fl-gallery-body {
    flex: 1 1 auto;
    overflow-y: auto;
    padding: 14px 18px 20px;
}
.fl-gallery-cat {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #8f96ab;
    margin: 10px 0 8px;
}
.fl-gallery-cat:first-child {
    margin-top: 0;
}
.fl-gallery-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(168px, 1fr));
    gap: 10px;
    margin-bottom: 14px;
}
.fl-gallery-card {
    display: flex;
    flex-direction: column;
    gap: 6px;
    padding: 6px;
    border-radius: 7px;
    border: 2px solid #252834;
    background: #141720;
    cursor: pointer;
    text-align: left;
    transition: border-color 110ms ease, background 110ms ease;
}
.fl-gallery-card:hover {
    border-color: #3f5873;
    background: #181c27;
}
.fl-gallery-card.selected {
    border-color: #4d89bf;
    background: #192636;
}
.fl-gallery-thumb {
    width: 100%;
    aspect-ratio: 4 / 3;
    object-fit: contain;
    background: #08090c;
    border-radius: 4px;
}
.fl-gallery-card-name {
    font-size: 11.5px;
    font-weight: 600;
    color: #edf0f7;
    line-height: 1.25;
}
.fl-gallery-card-sub {
    font-size: 10px;
    color: #8c92a6;
    line-height: 1.2;
}

.fl-splitter {
    height: 6px;
    flex-shrink: 0;
    background: #161820;
    border-top: 1px solid #242834;
    border-bottom: 1px solid #242834;
    cursor: row-resize;
    display: flex;
    align-items: center;
    justify-content: center;
}
.fl-splitter::after {
    content: "";
    width: 44px;
    height: 2px;
    border-radius: 2px;
    background: #3d4354;
}
.fl-splitter:hover::after {
    background: #679ed1;
}

.fl-deck {
    flex-shrink: 0;
    background: #111319;
    padding: 8px 12px 10px;
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    overflow: hidden;
}
.fl-col {
    display: flex;
    flex-direction: column;
    min-height: 0;
    background: #171922;
    border: 1px solid #262a37;
    border-radius: 8px;
    overflow: hidden;
    transition: opacity 120ms ease;
}
.fl-col.dimmed {
    opacity: 0.48;
}
.fl-col-hdr {
    height: 30px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 10px;
    background: #1d202b;
    border-bottom: 1px solid #272b39;
}
.fl-col-title {
    font-size: 11.5px;
    font-weight: 700;
    color: #f0f2f8;
    letter-spacing: 0.02em;
}
.fl-col-hdr-right {
    display: flex;
    align-items: center;
    gap: 6px;
}
.fl-adv-col-btn {
    border: 1px solid #353949;
    background: #161822;
    color: #959bb0;
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 2px 6px;
    border-radius: 4px;
    cursor: pointer;
    text-transform: uppercase;
}
.fl-adv-col-btn.open {
    border-color: #8c6239;
    background: #352716;
    color: #f2c086;
}
.fl-col-scroll {
    flex: 1 1 auto;
    min-height: 0;
    overflow-y: auto;
    padding: 7px 9px;
    display: flex;
    flex-direction: column;
    gap: 6px;
}
.fl-col-scroll.off {
    display: none;
}

.fl-picker-card {
    display: flex;
    align-items: center;
    gap: 8px;
    width: 100%;
    padding: 4px 7px 4px 4px;
    border-radius: 6px;
    border: 1px solid #2d3242;
    background: #11131b;
    cursor: pointer;
    text-align: left;
}
.fl-picker-card:hover {
    border-color: #4d89bf;
    background: #151926;
}
.fl-picker-card.active {
    border-color: #5b9ad5;
    background: #182536;
}
.fl-picker-mini {
    width: 48px;
    height: 34px;
    flex-shrink: 0;
    border-radius: 4px;
    background: linear-gradient(135deg, #1d2230 0%, #101218 100%);
    border: 1px solid #292e3d;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 9px;
    font-weight: 700;
    color: #7c849b;
}
.fl-picker-mini img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.fl-picker-meta {
    flex: 1;
    min-width: 0;
}
.fl-picker-kicker {
    font-size: 9px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #7f869c;
}
.fl-picker-val {
    font-size: 11px;
    font-weight: 600;
    color: #eef1f8;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.fl-picker-arrow {
    font-size: 10px;
    color: #7c849b;
    flex-shrink: 0;
}

.fl-ctrl-row {
    display: flex;
    flex-direction: column;
    gap: 2px;
}
.fl-ctrl-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 10.5px;
    color: #b8bdd0;
}
.fl-ctrl-lbl {
    display: inline-flex;
    align-items: center;
    gap: 5px;
}
.fl-mod-dot {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: #4d89bf;
    display: none;
}
.fl-ctrl-row.modified .fl-mod-dot {
    display: inline-block;
}
.fl-ctrl-val {
    font-variant-numeric: tabular-nums;
    font-weight: 600;
    color: #eef1f8;
    font-size: 10.5px;
}
.fl-slider {
    width: 100%;
    height: 14px;
    margin: 0;
    accent-color: #4d89bf;
    cursor: pointer;
}
.fl-inline-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}
.fl-chip-toggle {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 4px 8px;
    border-radius: 5px;
    border: 1px solid #2b303f;
    background: #12151d;
    font-size: 10.5px;
    color: #c7cde0;
    cursor: pointer;
}
.fl-chip-toggle.on {
    border-color: #3f6d99;
    background: #172433;
    color: #ffffff;
}
.fl-seed-wrap {
    display: flex;
    align-items: center;
    gap: 6px;
}
.fl-seed-input {
    flex: 1;
    min-width: 0;
    padding: 3px 6px;
    border-radius: 4px;
    border: 1px solid #303545;
    background: #0e1017;
    color: #eef1f8;
    font-size: 11px;
    font-variant-numeric: tabular-nums;
}

.fl-adv-drawer {
    display: none;
    flex-direction: column;
    gap: 6px;
    margin-top: 4px;
    padding: 7px 8px;
    border-radius: 6px;
    background: #0d0f15;
    border: 1px dashed #3d3326;
}
.fl-adv-drawer.open {
    display: flex;
}
.fl-adv-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #e0a763;
    padding-bottom: 3px;
    border-bottom: 1px solid #25201a;
}
.fl-seg-row {
    display: flex;
    flex-direction: column;
    gap: 3px;
}
.fl-seg-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 3px;
}
.fl-seg-opt {
    flex: 1 1 auto;
    padding: 3px 6px;
    border-radius: 4px;
    border: 1px solid #2b2f3d;
    background: #141720;
    color: #9ba1b6;
    font-size: 10px;
    font-weight: 600;
    cursor: pointer;
    text-align: center;
}
.fl-seg-opt.active {
    border-color: #4d89bf;
    background: #203850;
    color: #ffffff;
}
`;

export function ensureStudioStyles() {
    if (typeof document === "undefined") return;
    if (document.getElementById(STYLE_ID)) return;
    const styleEl = document.createElement("style");
    styleEl.id = STYLE_ID;
    styleEl.textContent = CSS_TEXT;
    document.head.appendChild(styleEl);
}
