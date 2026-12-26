/** Studio 2.0 layout, transport bar, custom sliders, scopes HUD, split wipe, dock mode, and a11y styles. */

export const STUDIO_V2_CSS = `
/* --- Top Transport Bar v2 --- */
#filmlab-fullscreen-studio {
    background: #0a0b0f;
}
.fl-topbar {
    height: 46px;
    padding: 0 10px;
    gap: 6px;
    background: #12141b;
    border-bottom: 1px solid #232734;
    overflow-x: auto;
    overflow-y: hidden;
}
.fl-topbar-left, .fl-topbar-right {
    display: flex;
    align-items: center;
    gap: 5px;
    min-width: 0;
    flex-shrink: 1;
}
.fl-topbar-right {
    flex-shrink: 0;
}
.fl-topbar-center {
    display: flex;
    align-items: center;
    gap: 5px;
    flex-shrink: 0;
}
.fl-topbar .fl-brand {
    font-size: 12px;
}
.fl-topbar .fl-space-pill {
    padding: 3px 6px;
    font-size: 10px;
    gap: 4px;
    max-width: 152px;
    overflow: hidden;
    text-overflow: ellipsis;
}
.fl-topbar .fl-space-pill > span:last-child {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.fl-topbar .fl-dims {
    font-size: 10px;
    max-width: 96px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    flex-shrink: 1;
}
.fl-topbar .fl-btn {
    padding: 4px 7px;
    font-size: 10.5px;
}
.fl-topbar .fl-seg-btn {
    padding: 3px 6.5px;
    font-size: 10px;
}
.fl-topbar .fl-btn-icon {
    padding: 4px 6px;
    min-width: 24px;
}
.fl-brand-wrap {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
}
.fl-brand-ver {
    padding: 1px 5px;
    border-radius: 4px;
    background: #1e2c3d;
    border: 1px solid #35587a;
    color: #8cc2f2;
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.04em;
}
.fl-arrow-sep {
    color: #5b6278;
    font-size: 11px;
}
.fl-btn-icon {
    padding: 4px 8px;
    min-width: 28px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.fl-btn:disabled {
    opacity: 0.38;
    cursor: not-allowed;
}
.fl-btn.active {
    background: #1f3347;
    border-color: #4d89bf;
    color: #ffffff;
}
.fl-seg-btn.warn.active {
    background: #5a3420;
    color: #ffd7b5;
}
.fl-frame-group {
    display: inline-flex;
    align-items: center;
    background: #101218;
    border: 1px solid #2a2e3c;
    border-radius: 5px;
    overflow: hidden;
}
.fl-frame-btn {
    border: 0;
    background: transparent;
    color: #9ba2b7;
    font-size: 10.5px;
    font-weight: 600;
    padding: 4px 6px;
    cursor: pointer;
}
.fl-frame-btn:hover {
    background: #1d222e;
    color: #ffffff;
}
.fl-frame-idx {
    font-size: 10.5px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: #dbe1ef;
    padding: 0 5px;
    min-width: 26px;
    text-align: center;
}
.fl-frame-group.active {
    border-color: #4d89bf;
    background: #162231;
}
.fl-slot-group {
    display: inline-flex;
    background: #101218;
    border: 1px solid #2a2e3c;
    border-radius: 5px;
    padding: 2px;
    gap: 2px;
}
.fl-slot-btn {
    border: 0;
    background: transparent;
    color: #8f96ab;
    font-size: 10.5px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 3px;
    cursor: pointer;
}
.fl-slot-btn:hover {
    color: #ffffff;
    background: #1d222f;
}
.fl-slot-btn.active {
    background: #244462;
    color: #ffffff;
}
.fl-slot-copy {
    font-size: 10px;
    color: #9aa7bf;
    padding: 2px 5px;
}

/* --- Main Workspace (Deck vs Right Dock) --- */
.fl-workspace {
    flex: 1 1 auto;
    min-height: 0;
    display: flex;
    flex-direction: column;
    overflow: hidden;
}
#filmlab-fullscreen-studio[data-layout="dock"] .fl-workspace {
    flex-direction: row;
}
#filmlab-fullscreen-studio[data-layout="dock"] .fl-splitter {
    width: 6px;
    height: auto;
    cursor: col-resize;
    border-top: 0;
    border-bottom: 0;
    border-left: 1px solid #242834;
    border-right: 1px solid #242834;
}
#filmlab-fullscreen-studio[data-layout="dock"] .fl-splitter::after {
    width: 2px;
    height: 44px;
}
.fl-console {
    flex-shrink: 0;
    display: flex;
    flex-direction: column;
    min-height: 0;
    min-width: 0;
    background: #11131a;
}
#filmlab-fullscreen-studio[data-layout="dock"] .fl-console {
    width: 340px;
    height: auto !important;
    min-width: 280px;
    max-width: 48vw;
}

/* --- Quick Parameter Filter Bar --- */
.fl-filter-bar {
    height: 30px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 0 12px;
    background: #101218;
    border-bottom: 1px solid #1f2330;
}
.fl-filter-wrap {
    position: relative;
    display: flex;
    align-items: center;
    flex: 0 1 240px;
    min-width: 140px;
}
.fl-filter-input {
    width: 100%;
    height: 21px;
    padding: 0 22px 0 8px;
    border-radius: 4px;
    border: 1px solid #272c3a;
    background: #0c0e13;
    color: #e4e8f2;
    font-size: 10.5px;
    outline: none;
}
.fl-filter-input:focus {
    border-color: #4d89bf;
}
.fl-filter-clear {
    position: absolute;
    right: 3px;
    border: 0;
    background: transparent;
    color: #7c849b;
    font-size: 12px;
    cursor: pointer;
    display: none;
    line-height: 1;
    padding: 1px 4px;
}
.fl-filter-clear:hover {
    color: #ffffff;
}
.fl-filter-status {
    font-size: 10px;
    color: #7c849b;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    min-width: 0;
}
#filmlab-fullscreen-studio[data-layout="dock"] .fl-filter-wrap {
    flex: 1 1 140px;
    min-width: 110px;
}
#filmlab-fullscreen-studio[data-layout="dock"] .fl-filter-status {
    font-size: 9.5px;
    max-width: 150px;
}
.fl-gallery-reload {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    white-space: nowrap;
    flex-shrink: 0;
}
.fl-deck {
    flex: 1 1 auto;
    min-height: 0;
    padding: 8px 10px 10px;
}
#filmlab-fullscreen-studio[data-layout="dock"] .fl-deck {
    display: flex;
    flex-direction: column;
    overflow-x: hidden;
    overflow-y: auto;
    gap: 8px;
}
#filmlab-fullscreen-studio[data-layout="dock"] .fl-col {
    flex: 0 0 auto;
}

/* --- Split-Screen Compare Wipe --- */
.fl-stage-img-wrap {
    position: relative;
    width: 100%;
    height: 100%;
    display: none;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}
.fl-stage-img-wrap.visible {
    display: flex;
}
.fl-stage-img-raw {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    pointer-events: none;
    display: none;
}
.fl-split-divider {
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 24px;
    transform: translateX(-50%);
    z-index: 4;
    display: none;
    align-items: center;
    justify-content: center;
    cursor: ew-resize;
    touch-action: none;
}
.fl-split-divider.visible {
    display: flex;
}
.fl-split-divider::before {
    content: "";
    position: absolute;
    top: 0;
    bottom: 0;
    width: 1.5px;
    background: rgba(255, 255, 255, 0.85);
    box-shadow: 0 0 8px rgba(0, 0, 0, 0.8);
}
.fl-split-handle {
    position: relative;
    width: 24px;
    height: 36px;
    border-radius: 6px;
    background: rgba(16, 19, 26, 0.9);
    border: 1px solid rgba(255, 255, 255, 0.45);
    color: #eef2fa;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
    font-weight: 700;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.5);
}
.fl-split-tag {
    position: absolute;
    top: 12px;
    z-index: 3;
    padding: 3px 8px;
    border-radius: 4px;
    background: rgba(10, 12, 17, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.14);
    color: #e4e8f2;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.06em;
    pointer-events: none;
    display: none;
}
.fl-split-tag.visible {
    display: inline-flex;
}
.fl-split-tag.raw {
    left: 12px;
}
#filmlab-fullscreen-studio[data-scopes="on"] .fl-split-tag.raw {
    left: 278px;
}
.fl-split-tag.film {
    right: 84px;
}

/* --- Scopes HUD, Pixel Loupe & Mini-Map --- */
.fl-scopes-hud {
    position: absolute;
    top: 12px;
    left: 12px;
    z-index: 5;
    width: 256px;
    padding: 6px 8px;
    border-radius: 8px;
    background: rgba(11, 13, 19, 0.88);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.13);
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.5);
    display: none;
    flex-direction: column;
    gap: 5px;
}
.fl-scopes-hud.visible {
    display: flex;
}
.fl-scopes-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.fl-scopes-mode {
    border: 1px solid #2e3446;
    background: #171a24;
    color: #9ec8f2;
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    padding: 2px 6px;
    border-radius: 4px;
    cursor: pointer;
}
.fl-scopes-close {
    border: 0;
    background: transparent;
    color: #8f96ab;
    font-size: 14px;
    line-height: 1;
    cursor: pointer;
    padding: 0 4px;
}
.fl-scopes-close:hover {
    color: #ffffff;
}
.fl-scopes-canvas {
    width: 240px;
    height: 96px;
    border-radius: 4px;
    background: #07080c;
    border: 1px solid #1e222f;
    display: block;
}
.fl-scopes-foot {
    display: flex;
    justify-content: space-between;
    font-size: 9.5px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    color: #8e96ac;
}
.fl-scopes-foot .warn {
    color: #f08a6b;
}
.fl-loupe-pill {
    position: absolute;
    bottom: 12px;
    left: 12px;
    z-index: 4;
    padding: 4px 9px;
    border-radius: 6px;
    background: rgba(11, 13, 19, 0.84);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #dce2f0;
    font-size: 10px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    pointer-events: none;
    display: none;
}
.fl-loupe-pill.visible {
    display: inline-flex;
}
.fl-minimap {
    position: absolute;
    bottom: 12px;
    right: 12px;
    z-index: 4;
    width: 124px;
    height: 76px;
    border-radius: 6px;
    overflow: hidden;
    background: rgba(9, 10, 15, 0.9);
    border: 1px solid rgba(255, 255, 255, 0.22);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.5);
    display: none;
    cursor: crosshair;
}
.fl-minimap.visible {
    display: block;
}
.fl-minimap-img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    pointer-events: none;
    opacity: 0.85;
}
.fl-minimap-box {
    position: absolute;
    border: 1.5px solid #e07b32;
    background: rgba(224, 123, 50, 0.16);
    pointer-events: none;
    box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.5);
}

/* --- Stage Headers, Accessible Switch & Bypassed State --- */
.fl-col-title-wrap {
    display: flex;
    align-items: center;
    gap: 5px;
    min-width: 0;
    flex: 1 1 auto;
    overflow: hidden;
}
.fl-col-title {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    min-width: 0;
}
.fl-col-hdr-right {
    flex-shrink: 0;
    gap: 4px;
}
.fl-adv-col-btn {
    white-space: nowrap;
    flex-shrink: 0;
}
.fl-stage-num {
    font-size: 9.5px;
    font-weight: 700;
    color: #5f8bb8;
    font-variant-numeric: tabular-nums;
}
.fl-stage-mod-badge {
    display: none;
    padding: 0 5px;
    border-radius: 999px;
    background: #1d3247;
    color: #8cc2f2;
    font-size: 9px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}
.fl-stage-mod-badge.visible {
    display: inline-flex;
}
.fl-stage-reset-btn {
    border: 0;
    background: transparent;
    color: #7c849b;
    font-size: 12px;
    line-height: 1;
    padding: 2px 4px;
    border-radius: 4px;
    cursor: pointer;
}
.fl-stage-reset-btn:hover {
    color: #ffffff;
    background: #272d3d;
}
.fl-switch {
    position: relative;
    width: 28px;
    height: 15px;
    border-radius: 999px;
    border: 1px solid #394054;
    background: #191d28;
    padding: 0;
    cursor: pointer;
    flex-shrink: 0;
    transition: background 120ms ease, border-color 120ms ease;
}
.fl-switch.on {
    background: #2e608e;
    border-color: #5a9bd6;
}
.fl-switch-thumb {
    position: absolute;
    top: 2px;
    left: 2px;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #b8c0d4;
    transition: transform 120ms ease, background 120ms ease;
}
.fl-switch.on .fl-switch-thumb {
    transform: translateX(13px);
    background: #ffffff;
}
.fl-col.stage-off .fl-col-scroll > :not([data-global="true"]) {
    opacity: 0.42;
}
.fl-col.stage-off .fl-col-hdr {
    border-bottom-color: #362520;
}
.fl-stage-bypass-banner {
    display: none;
    padding: 2px 8px;
    background: #2b1d18;
    border-bottom: 1px solid #4d2e24;
    color: #e6a47e;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    text-align: center;
}
.fl-col.stage-off .fl-stage-bypass-banner {
    display: block;
}

/* --- Pro Custom Sliders (Unipolar & Bipolar + Inline Edit) --- */
.fl-ctrl-right {
    display: inline-flex;
    align-items: center;
    gap: 3px;
}
.fl-ctrl-reset {
    border: 0;
    background: transparent;
    color: #6d758c;
    font-size: 11px;
    line-height: 1;
    padding: 0 3px;
    cursor: pointer;
    opacity: 0;
    transition: opacity 100ms ease, color 100ms ease;
}
.fl-ctrl-row:hover .fl-ctrl-reset,
.fl-ctrl-row.modified .fl-ctrl-reset:focus-visible {
    opacity: 1;
}
.fl-ctrl-reset:hover {
    color: #ffffff;
}
.fl-ctrl-val {
    border: 1px solid transparent;
    background: transparent;
    color: #eef1f8;
    font-family: inherit;
    font-size: 10.5px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    padding: 0 3px;
    border-radius: 3px;
    cursor: text;
    line-height: 14px;
}
.fl-ctrl-val:hover {
    border-color: #353d52;
    background: #10131a;
}
.fl-ctrl-val-input {
    width: 48px;
    height: 16px;
    padding: 0 3px;
    border-radius: 3px;
    border: 1px solid #4d89bf;
    background: #0a0c12;
    color: #ffffff;
    font-family: inherit;
    font-size: 10.5px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    text-align: right;
    outline: none;
}
.fl-ctrl-unit {
    font-size: 9px;
    color: #6f778e;
    font-weight: 600;
}
.fl-dep-tag {
    display: inline-flex;
    align-items: center;
    padding: 0 4px;
    border-radius: 3px;
    background: #2b2419;
    border: 1px solid #4a3b24;
    color: #deb275;
    font-size: 8.5px;
    font-weight: 600;
    white-space: nowrap;
}
.fl-slider-wrap {
    position: relative;
    height: 16px;
    display: flex;
    align-items: center;
}
.fl-slider-track {
    position: relative;
    width: 100%;
    height: 4px;
    border-radius: 999px;
    background: #242938;
    overflow: hidden;
    pointer-events: none;
}
.fl-slider-fill {
    position: absolute;
    top: 0;
    bottom: 0;
    background: linear-gradient(90deg, #3c78b0 0%, #63a4de 100%);
    border-radius: 999px;
}
.fl-slider-zero {
    position: absolute;
    top: -1px;
    bottom: -1px;
    width: 1.5px;
    background: rgba(255, 255, 255, 0.45);
    transform: translateX(-50%);
}
.fl-slider-wrap .fl-slider {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 16px;
    margin: 0;
    background: transparent;
    -webkit-appearance: none;
    appearance: none;
    cursor: pointer;
}
.fl-slider-wrap .fl-slider::-webkit-slider-thumb {
    -webkit-appearance: none;
    appearance: none;
    width: 11px;
    height: 11px;
    border-radius: 50%;
    background: #f0f3fa;
    border: 1.5px solid #2b4c6b;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.55);
    transition: transform 80ms ease;
}
.fl-slider-wrap .fl-slider:hover::-webkit-slider-thumb {
    transform: scale(1.18);
    background: #ffffff;
}
.fl-slider-wrap .fl-slider::-moz-range-thumb {
    width: 11px;
    height: 11px;
    border-radius: 50%;
    background: #f0f3fa;
    border: 1.5px solid #2b4c6b;
}
.fl-chip-state {
    font-size: 9.5px;
    font-weight: 700;
}
.fl-seed-lbl {
    font-size: 10.5px;
    color: #b8bdd0;
}
.fl-seed-rand {
    padding: 3px 8px;
}

/* --- Shortcuts Modal Popover --- */
.fl-shortcuts-popover {
    position: fixed;
    top: 54px;
    right: 16px;
    z-index: 100005;
    width: 286px;
    padding: 12px 14px;
    border-radius: 10px;
    background: rgba(16, 19, 27, 0.96);
    backdrop-filter: blur(12px);
    border: 1px solid #32394d;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.6);
    display: none;
    flex-direction: column;
    gap: 6px;
}
.fl-shortcuts-popover.visible {
    display: flex;
}
.fl-shortcuts-title {
    font-size: 11.5px;
    font-weight: 700;
    color: #ffffff;
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 4px;
    border-bottom: 1px solid #262b3b;
}
.fl-shortcut-row {
    display: flex;
    justify-content: space-between;
    font-size: 10.5px;
    color: #bcc3d6;
}
.fl-shortcut-row kbd {
    padding: 1px 5px;
    border-radius: 3px;
    background: #232838;
    border: 1px solid #3a4157;
    color: #eef2fa;
    font-size: 9.5px;
    font-family: ui-monospace, SFMono-Regular, monospace;
}

/* --- Accessibility: focus rings & reduced motion --- */
#filmlab-fullscreen-studio button:focus-visible,
#filmlab-fullscreen-studio input:focus-visible {
    outline: 2px solid #6aa7de;
    outline-offset: 1px;
}
@media (prefers-reduced-motion: reduce) {
    #filmlab-fullscreen-studio *,
    #filmlab-fullscreen-studio *::before,
    #filmlab-fullscreen-studio *::after {
        transition: none !important;
        animation: none !important;
    }
}
`;
