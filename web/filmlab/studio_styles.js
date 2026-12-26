import { STUDIO_V2_CSS } from "./studio_theme_v2.js";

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
.fl-stage-default-img {
    width: 100%;
    height: 100%;
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    display: block;
    user-select: none;
    pointer-events: none;
    transition: opacity 150ms ease, filter 150ms ease;
}
.fl-stage-default-img.dimmed {
    opacity: 0.72;
    filter: brightness(0.85);
}
.fl-stage-fetching {
    position: absolute;
    inset: 0;
    z-index: 5;
    display: none;
    align-items: center;
    justify-content: center;
    background: rgba(8, 9, 12, 0.34);
    backdrop-filter: blur(2px);
    pointer-events: none;
}
.fl-stage-fetching.visible {
    display: flex;
}
.fl-fetching-pill {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 10px 18px;
    border-radius: 999px;
    background: rgba(16, 19, 26, 0.9);
    border: 1px solid rgba(255, 255, 255, 0.16);
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
    color: #f0f3fa;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.01em;
}
@keyframes fl-spin {
    to {
        transform: rotate(360deg);
    }
}
.fl-spinner {
    width: 15px;
    height: 15px;
    border-radius: 50%;
    border: 2px solid rgba(255, 255, 255, 0.22);
    border-top-color: #6aa7de;
    animation: fl-spin 0.75s linear infinite;
    flex-shrink: 0;
}
.fl-spinner-sm {
    width: 11px;
    height: 11px;
    border-width: 1.8px;
}
.fl-stage-default-badge {
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 4;
    display: none;
    align-items: center;
    gap: 8px;
    padding: 5px 12px;
    border-radius: 999px;
    background: rgba(13, 15, 21, 0.82);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #d6dbe8;
    font-size: 11px;
    pointer-events: none;
    white-space: nowrap;
}
.fl-stage-default-badge.visible {
    display: inline-flex;
}
.fl-stage-empty {
    color: #9ba1b4;
    font-size: 13px;
    padding: 24px;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
}
.fl-stage-empty-btn {
    padding: 7px 16px;
    border-radius: 7px;
    border: 1px solid var(--primary-background, #2786e5);
    background: var(--primary-background, #2786e5);
    color: #ffffff;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 120ms ease, transform 120ms ease;
}
.fl-stage-empty-btn:hover:not(:disabled) {
    opacity: 0.92;
}
.fl-stage-empty-btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
}
.fl-stage-fetch {
    position: absolute;
    top: 12px;
    right: 12px;
    z-index: 4;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 7px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: rgba(18, 20, 27, 0.78);
    backdrop-filter: blur(8px);
    color: #eef1f8;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    transition: border-color 120ms ease, background 120ms ease, color 120ms ease;
}
.fl-stage-fetch:hover:not(:disabled) {
    border-color: var(--primary-background, #4d89bf);
    background: rgba(25, 32, 46, 0.92);
    color: #ffffff;
}
.fl-stage-fetch:disabled {
    opacity: 0.55;
    cursor: not-allowed;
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
    background: var(--background, #171718);
    font-family: var(--font-inter, Inter, system-ui, -apple-system, sans-serif);
    color: var(--foreground, #ffffff);
    flex-direction: column;
    z-index: 6;
}
.fl-gallery-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 16px;
    background: var(--card, #202227);
    border-bottom: 1px solid var(--border, #323540);
    flex-shrink: 0;
    flex-wrap: wrap;
}
.fl-gallery-title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 14px;
    font-weight: 600;
    color: var(--foreground, #ffffff);
}
.fl-pill-badge {
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 600;
    border: 1px solid var(--border, #3a3d49);
    background: var(--secondary, #262729);
    color: var(--muted-foreground, #9aa1b4);
    font-variant-numeric: tabular-nums;
}
.fl-gallery-search-wrap {
    position: relative;
    display: flex;
    align-items: center;
    width: 240px;
}
.fl-gallery-search {
    width: 100%;
    height: 32px;
    padding: 0 28px 0 10px;
    border-radius: 8px;
    border: 1px solid var(--border, #3a3d49);
    background: var(--background, #171718);
    color: var(--foreground, #ffffff);
    font-family: inherit;
    font-size: 12px;
    outline: none;
    transition: border-color 120ms ease;
}
.fl-gallery-search:focus {
    border-color: var(--ring, #8a8a8a);
}
.fl-gallery-search-clear {
    position: absolute;
    right: 6px;
    width: 20px;
    height: 20px;
    border: none;
    border-radius: 4px;
    background: transparent;
    color: var(--muted-foreground, #8a8a8a);
    font-size: 13px;
    line-height: 1;
    cursor: pointer;
    display: none;
    align-items: center;
    justify-content: center;
}
.fl-gallery-search-clear:hover {
    color: var(--foreground, #ffffff);
    background: var(--accent, #313235);
}
.fl-gallery-pills {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 8px 16px;
    border-bottom: 1px solid var(--border, #323540);
    background: var(--background, #171718);
    overflow-x: auto;
    flex-shrink: 0;
}
.fl-gallery-pill {
    height: 26px;
    padding: 0 11px;
    border-radius: 999px;
    border: 1px solid var(--border, #3a3d49);
    background: var(--secondary, #262729);
    color: var(--muted-foreground, #9aa1b4);
    font-family: inherit;
    font-size: 11.5px;
    font-weight: 500;
    cursor: pointer;
    white-space: nowrap;
    transition: background-color 120ms ease, color 120ms ease, border-color 120ms ease;
}
.fl-gallery-pill:hover {
    background: var(--accent, #313235);
    color: var(--foreground, #ffffff);
}
.fl-gallery-pill.active {
    background: var(--primary-background, #2786e5);
    border-color: transparent;
    color: #ffffff;
}
.fl-gallery-body {
    flex: 1 1 auto;
    overflow-y: auto;
    padding: 16px;
}
.fl-gallery-cat {
    font-size: 10.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted-foreground, #8a8a8a);
    margin: 14px 0 10px;
}
.fl-gallery-cat:first-child {
    margin-top: 0;
}
.fl-gallery-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(176px, 1fr));
    gap: 12px;
    margin-bottom: 16px;
}
.fl-gallery-card {
    position: relative;
    display: flex;
    flex-direction: column;
    padding: 0;
    border-radius: 10px;
    border: 1px solid var(--border, #3a3d49);
    background: var(--card, #22242a);
    overflow: hidden;
    cursor: pointer;
    text-align: left;
    transition: border-color 120ms ease, transform 120ms ease, box-shadow 120ms ease;
}
.fl-gallery-card:hover {
    border-color: var(--ring, #8a8a8a);
    transform: translateY(-1px);
}
.fl-gallery-card.selected {
    border-color: var(--primary-background, #2786e5);
    box-shadow: 0 0 0 1px var(--primary-background, #2786e5);
}
.fl-gallery-thumb-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 4 / 3;
    background: var(--secondary, #16171b);
    overflow: hidden;
}
.fl-gallery-thumb-wrap.is-crop {
    aspect-ratio: 1 / 1;
}
.fl-gallery-thumb {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 160ms ease;
}
.fl-gallery-card:hover .fl-gallery-thumb {
    transform: scale(1.03);
}
.fl-gallery-active-badge {
    position: absolute;
    top: 8px;
    right: 8px;
    padding: 2px 7px;
    border-radius: 5px;
    background: var(--primary-background, #2786e5);
    color: #ffffff;
    font-size: 10px;
    font-weight: 600;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
    pointer-events: none;
}
.fl-gallery-card-meta {
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 3px;
}
.fl-gallery-card-name {
    font-size: 12px;
    font-weight: 600;
    line-height: 1.3;
    color: var(--foreground, #ffffff);
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.fl-gallery-card-sub {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted-foreground, #8a8a8a);
    line-height: 1.25;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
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
    grid-template-columns: repeat(5, minmax(215px, 1fr));
    gap: 8px;
    overflow-x: auto;
    overflow-y: hidden;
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
    display: flex;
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
.fl-gallery-reload {
    height: 32px;
    padding: 0 11px;
    border-radius: 8px;
    border: 1px solid var(--border, #3a3d49);
    background: var(--secondary, #262729);
    color: #d6dbea;
    font-family: inherit;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    transition: border-color 120ms ease, background 120ms ease, color 120ms ease;
}
.fl-gallery-reload:hover:not(:disabled) {
    border-color: var(--primary-background, #4d89bf);
    background: #1b2838;
    color: #ffffff;
}
.fl-gallery-reload:disabled {
    opacity: 0.55;
    cursor: not-allowed;
}
.fl-tooltip {
    position: fixed;
    z-index: 20;
    max-width: 280px;
    padding: 9px 11px;
    border-radius: 8px;
    border: 1px solid #353b4f;
    background: rgba(16, 18, 25, 0.96);
    backdrop-filter: blur(10px);
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
    color: #e6e9f2;
    font-family: var(--font-inter, Inter, system-ui, -apple-system, sans-serif);
    pointer-events: none;
    opacity: 0;
    transform: translateY(3px);
    transition: opacity 110ms ease, transform 110ms ease;
}
.fl-tooltip.visible {
    opacity: 1;
    transform: translateY(0);
}
.fl-tooltip-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 4px;
}
.fl-tooltip-title {
    font-size: 11.5px;
    font-weight: 700;
    color: #ffffff;
}
.fl-tooltip-badge {
    display: inline-flex;
    align-items: center;
    padding: 1px 5px;
    border-radius: 4px;
    background: #232a3c;
    border: 1px solid #38425e;
    color: #8cc2f2;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.04em;
    white-space: nowrap;
}
.fl-tooltip-body {
    font-size: 10.8px;
    line-height: 1.4;
    color: #c5cbd9;
}
.fl-tooltip-tip {
    margin-top: 5px;
    padding-top: 4px;
    border-top: 1px solid #262b3a;
    font-size: 10px;
    line-height: 1.35;
    color: #9bb1cc;
}
`;

export function ensureStudioStyles() {
    if (typeof document === "undefined") return;
    if (document.getElementById(STYLE_ID)) return;
    const styleEl = document.createElement("style");
    styleEl.id = STYLE_ID;
    styleEl.textContent = CSS_TEXT + "\n" + STUDIO_V2_CSS;
    document.head.appendChild(styleEl);
}
