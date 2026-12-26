/** Contextual hover tooltip definitions and floating tooltip controller for FilmLab Studio. */

export const PARAM_TOOLTIPS = {
    // --- Top Bar ---
    input_space: {
        title: "Input Color Space",
        badge: "IO",
        summary: "Declares the encoding of the incoming image/video tensor before linearization.",
        tip: "Use Auto (Detect) for mixed workflows, or lock ARRI LogC3/C4, S-Log3, ACEScg, or HDR PQ explicitly.",
    },
    output_space: {
        title: "Output Encoding Space",
        badge: "IO",
        summary: "Target transfer curve written to the output IMAGE tensor.",
        tip: "Keep sRGB for direct viewing; choose Linear/ACEScg/Log when continuing downstream color grading.",
    },
    mode_toggle: {
        title: "Fit / 1:1 Crop Mode",
        badge: "VIEW",
        summary: "Switches between full-frame overview and true native 1:1 pixel inspection.",
        tip: "Shortcut: Z. Click the image in Fit mode to zoom straight to that pixel coordinate.",
    },
    bypass_toggle: {
        title: "Film / Raw Bypass",
        badge: "VIEW",
        summary: "Compares the processed film render against the untouched original frame.",
        tip: "Hold Space for momentary A/B inspection without losing your current view.",
    },
    adv_toggle: {
        title: "Basic / Advanced Mode",
        badge: "UI",
        summary: "Expands or collapses Lab / Advanced drawers across all five studio columns.",
        tip: "Shortcut: A. Individual columns can also toggle their own Lab / Adv drawer.",
    },
    reset_btn: {
        title: "Reset Controls",
        badge: "UI",
        summary: "Restores every grading, optics, halation, and grain control back to default values.",
        tip: "Double-click any individual slider to reset just that single parameter.",
    },
    fetch_btn: {
        title: "Fetch Upstream Frame",
        badge: "MEDIA",
        summary: "Captures the latest image or first video frame from the connected upstream node.",
        tip: "Shift+Click executes upstream nodes when no cached frame exists yet.",
    },
    format_pill: {
        title: "Global Film Gauge",
        badge: "FORMAT",
        summary: "Quick-switch physical gate size (65mm IMAX → Super 8) scaling grain, MTF, halation, and weave together.",
        tip: "Opens the live 1:1 Crop format comparison grid.",
    },
    zoom_2x: {
        title: "Viewport Zoom (Fit / 1:1 / 2:1)",
        badge: "VIEW",
        summary: "Cycles between full-frame Fit, native 1:1 pixel inspection, and 2:1 loupe zoom for dye-cloud grain.",
        tip: "Shortcut: Z (or Ctrl/Cmd + Scroll Wheel). Drag inside zoomed viewport to pan.",
    },
    split_compare: {
        title: "A/B Split-Screen Wipe",
        badge: "VIEW",
        summary: "Compares untouched Raw (left) against FilmLab Grade (right) with a draggable vertical wipe divider.",
        tip: "Shortcut: C. Hold Space anytime for instant full-frame Raw bypass.",
    },
    scopes_toggle: {
        title: "Live Color Scopes",
        badge: "HUD",
        summary: "Displays real-time RGB+Luma Histogram or RGB Parade plus shadow black/highlight clipping percentages.",
        tip: "Shortcut: S. Click mode label inside the HUD to switch Histogram ↔ Parade.",
    },
    motion_sim: {
        title: "Motion & Frame Simulation",
        badge: "VIDEO",
        summary: "Enables Gate Weave, Film Breath, and Temporal Seed previews across stepped frames F0, F1, F2…",
        tip: "Shortcut: M. Keep OFF for dead-still pixel registration while grading.",
    },
    frame_stepper: {
        title: "Frame Index Stepper",
        badge: "VIDEO",
        summary: "Steps the simulated frame index forward/backward to verify temporal grain, dust, weave, and breath.",
        tip: "Shortcuts: [ (previous frame) and ] (next frame).",
    },
    undo_btn: {
        title: "Undo Grade Change",
        badge: "HISTORY",
        summary: "Reverts the last slider drag, preset switch, or stage reset.",
        tip: "Shortcut: Ctrl/Cmd + Z.",
    },
    redo_btn: {
        title: "Redo Grade Change",
        badge: "HISTORY",
        summary: "Reapplies a previously undone grading change.",
        tip: "Shortcut: Ctrl/Cmd + Shift + Z (or Ctrl + Y).",
    },
    ab_slots: {
        title: "A/B Grade Slots",
        badge: "COMPARE",
        summary: "Stores two independent full grades in memory so you can rapidly switch and compare looks.",
        tip: "Click A or B to switch; click A⇄B to copy active grade to the other slot.",
    },
    layout_toggle: {
        title: "Deck / Right Dock Layout",
        badge: "UI",
        summary: "Switches between 5-column horizontal grading deck (ultrawide/16:9) and compact right-side inspector dock.",
        tip: "Shortcut: L.",
    },
    param_search: {
        title: "Quick Parameter Filter",
        badge: "UI",
        summary: "Filters controls across all five stages and temporarily expands matching Lab / Advanced drawers.",
        tip: "Shortcut: / to focus, Esc to clear filter.",
    },
    stage_reset: {
        title: "Reset This Stage",
        badge: "UI",
        summary: "Restores only this stage's parameters to defaults without disturbing other stages.",
        tip: "Use Reset in the top bar to restore the entire pipeline.",
    },
    raw_signal_toggle: {
        title: "Raw Output Signal View",
        badge: "VFX",
        summary: "Shows the exact encoded output tensor (e.g. LogC3/PQ/ACEScg) without display sRGB tone mapping.",
        tip: "Useful when authoring Log/HDR intermediates for downstream nodes.",
    },
    shortcuts_btn: {
        title: "Keyboard Shortcuts",
        badge: "HELP",
        summary: "Shows all Studio 2.0 navigation, grading, and inspection keyboard shortcuts.",
        tip: "Shortcut: ?.",
    },

    // --- Column Enable Toggles ---
    enable_film_color: {
        title: "Film Stock & Lab Pipeline",
        badge: "STAGE 4–6",
        summary: "Toggles spectral capture, dual-sublayer H&D curve, DIR couplers, and print/scanner readout.",
        tip: "Turn off to use FilmLab purely as a grain/halation/optics processor.",
    },
    enable_lens_optics: {
        title: "Lens & Anamorphic Optics",
        badge: "STAGE 1",
        summary: "Toggles pre-emulsion glass optics: vignette, diffusion, edge MTF, lateral CA, glare, and streak flare.",
        tip: "Operates in linear light before photons hit the film emulsion.",
    },
    enable_halation_gate: {
        title: "Halation & Mechanical Gate",
        badge: "STAGE 2–3",
        summary: "Toggles Frieser emulsion turbidity, rear-base Fresnel halation, gate weave, film damage, and acutance.",
        tip: "Keep ON for authentic motion-picture emulsion MTF and highlight backscatter.",
    },
    enable_grain: {
        title: "Stochastic Film Grain",
        badge: "STAGE 5",
        summary: "Toggles physically modeled translucent dye-cloud or silver-halide grain generation.",
        tip: "Includes automatic micro-edge breakup and shared optical readout aperture coupling.",
    },

    // --- Column 1: Film Stock & Color ---
    film_stock: {
        title: "Film Stock & Cinema Looks",
        badge: "SPECTRAL",
        summary: "Selects a calibrated physical film stock or an external JSON Cinema Look using 2D Hue×Luma tables.",
        tip: "Open the grid to browse categories and click Reload JSON after adding files to presets/user/.",
    },
    color_strength: {
        title: "Color Strength",
        badge: "BLEND",
        summary: "Blends the film stock's spectral color & tone rendering in perceptual space against the source.",
        tip: "0.0 preserves source colors while keeping grain/halation; 1.0 applies full stock character.",
    },
    exposure_ev: {
        title: "Camera Exposure (EV)",
        badge: "STOPS",
        summary: "Shifts scene exposure in stops prior to the negative H&D curve with automatic lab print density tracking.",
        tip: "Underexpose slightly for richer shadow grain; overexpose to compress highlights into the shoulder.",
    },
    warmth: {
        title: "Print Warmth",
        badge: "BALANCE",
        summary: "Balances highlights warm vs shadows cool in the optical readout stage without breaking gray tracking.",
        tip: "Complements Illuminant Filter for subtle tungsten/daylight creative shifts.",
    },
    subtractive_sat_offset: {
        title: "Subtractive Saturation",
        badge: "LAB / ADV",
        summary: "Adjusts Beer-Lambert subtractive dye density saturation (richer hues darken slightly, unlike HSV sat).",
        tip: "Positive values deepen reds/blues filmically; negative values give a muted archival look.",
    },
    shadow_toe_offset: {
        title: "Shadow Toe Slope",
        badge: "LAB / ADV",
        summary: "Modifies the fast-emulsion sublayer slope governing deep shadow rolloff and separation.",
        tip: "Negative values crush and steepen shadows; positive values open up shadow detail.",
    },
    black_lift_offset: {
        title: "Black Lift (D-min)",
        badge: "LAB / ADV",
        summary: "Offsets minimum optical density / scanner black floor, tinted by the stock's shadow bias.",
        tip: "Small positive values (0.004–0.014) emulate matte darkroom prints or faded negative scans.",
    },

    // --- Column 2: Print & Lab Chemistry ---
    readout_mode: {
        title: "Print & Scanner Readout",
        badge: "BEER-LAMBERT",
        summary: "Chooses whether the negative is scanned directly (Frontier/Noritsu) or optically printed onto 2383/3513/Endura.",
        tip: "Optical prints trigger true negative→print double-pass contrast and optional print-stock grain.",
    },
    push_pull: {
        title: "Push / Pull Processing",
        badge: "CHEMISTRY",
        summary: "Simulates extended/shortened chemical development in stops: alters gamma, base fog, Eberhard edge, and grain size.",
        tip: "+1 to +2 EV yields punchier contrast, larger grain clouds, and slightly lifted D-min fog.",
    },
    bleach_bypass: {
        title: "Bleach Bypass (ENR)",
        badge: "SILVER",
        summary: "Retains metallic silver density alongside CMY dyes inside the Beer-Lambert readout integration.",
        tip: "Produces gritty desaturated steel tones, deep shadows, and high-contrast highlights.",
    },
    illuminant_filter: {
        title: "Scene Illuminant & Filter",
        badge: "LAB / ADV",
        summary: "Matches daylight/tungsten capture illuminants or applies physical 85B / 80A optical conversion filters.",
        tip: "Auto (Stock Balanced) adapts any source neutrally to the selected stock's native Kelvin.",
    },
    dir_strength: {
        title: "DIR Couplers & Adjacency",
        badge: "LAB / ADV",
        summary: "Controls wet-chemical inhibitor diffusion: bandpass Eberhard Mackie lines and interlayer chroma separation.",
        tip: "Boosts mid-frequency photographic acutance without restoring harsh 1px digital ringing.",
    },
    pre_flash: {
        title: "Pre-Flash (Flashing)",
        badge: "LAB / ADV",
        summary: "Adds uniform sub-threshold fog exposure before filming to lift shadow toe without flattening midtones.",
        tip: "0.01–0.04 opens harsh contrasty shadows organically prior to H&D mapping.",
    },
    printer_red: {
        title: "Printer Light: Red",
        badge: "LAB / ADV",
        summary: "Adjusts optical enlarger/printer exposure in Red Cineon printer points (~0.025 logE per point).",
        tip: "Positive points shift color balance warmer/redder; negative shifts toward cyan.",
    },
    printer_green: {
        title: "Printer Light: Green",
        badge: "LAB / ADV",
        summary: "Adjusts optical enlarger/printer exposure in Green Cineon printer points.",
        tip: "Positive points shift greener; negative points shift toward magenta.",
    },
    printer_blue: {
        title: "Printer Light: Blue",
        badge: "LAB / ADV",
        summary: "Adjusts optical enlarger/printer exposure in Blue Cineon printer points.",
        tip: "Positive points shift cooler/bluer; negative points shift toward yellow.",
    },
    dither: {
        title: "TPDF Dither",
        badge: "LAB / ADV",
        summary: "Adds achromatic triangular-PDF quantization dither after encoding to prevent sky/shadow banding.",
        tip: "Keep 8-bit for PNG/video delivery; set Off for clean unit measurement or 16-bit mastering.",
    },

    // --- Column 3: Lens & Anamorphic ---
    optics_preset: {
        title: "Optical Look Preset",
        badge: "GLASS",
        summary: "Applies a cohesive bundle of glass diffusion, flare, vignette, turbidity, halation, and gate settings.",
        tip: "Editing any covered slider automatically switches the selector to Custom (Manual).",
    },
    anamorphic_squeeze: {
        title: "Anamorphic Squeeze",
        badge: "OPTICS",
        summary: "Simulates horizontal desqueeze stretching across grain clouds, halation, turbidity, CA, and edge MTF.",
        tip: "Use 2.0x for classic Scope oval grain and elongated horizontal specular halos.",
    },
    lens_vignette: {
        title: "Optical Lens Vignette",
        badge: "COS⁴(θ)",
        summary: "Applies physical cos⁴(θ) corner illumination falloff in linear light before emulsion exposure.",
        tip: "Because it runs pre-H&D, darkened corners naturally shift contrast and grain density like real lenses.",
    },
    diffusion_strength: {
        title: "Pro-Mist / Diffusion Glow",
        badge: "MIE SCATTER",
        summary: "Pre-lens Mie forward-scatter glass filter wrapping specular highlights with zero black-level fog leak.",
        tip: "Choose filter glass type (Black Pro-Mist, Glimmerglass, HBM) inside Lab / Adv.",
    },
    anamorphic_flare: {
        title: "Anamorphic Streak Flare",
        badge: "STREAK",
        summary: "DC-compensated horizontal cylindrical streak flare triggered by bright specular highlights.",
        tip: "Works even on 1.0x spherical framing; tune tint (Blue/Amber/Neutral) in Lab / Adv.",
    },
    lens_diffusion_filter: {
        title: "Diffusion Filter Glass",
        badge: "LAB / ADV",
        summary: "Selects the scatter profile: Black Pro-Mist (warm mist), Glimmerglass (crisp sparkle), or HBM (soft core).",
        tip: "Raise Pro-Mist / Glow above 0.0 to see the glass difference clearly.",
    },
    lens_edge_softness: {
        title: "Peripheral Edge MTF",
        badge: "LAB / ADV",
        summary: "Simulates field curvature and off-axis MTF rolloff—center stays crisp while frame corners soften.",
        tip: "Matches full-frame normalized coordinates even in 1:1 Crop preview.",
    },
    chromatic_aberration: {
        title: "Lateral Chromatic Aberration",
        badge: "LAB / ADV",
        summary: "Radial dispersion separating Red and Blue magnification relative to Green toward frame edges.",
        tip: "Keep subtle (0.15–0.35) for realistic vintage cinema lenses.",
    },
    anamorphic_flare_tint: {
        title: "Streak Flare Tint",
        badge: "LAB / ADV",
        summary: "Sets anti-reflective coating tint of horizontal anamorphic flares (Blue, Amber, or Neutral).",
        tip: "Blue suits night neon/sci-fi; Amber matches vintage tungsten glass.",
    },
    veiling_glare: {
        title: "Veiling Glare",
        badge: "LAB / ADV",
        summary: "Energy-conserving internal lens element flare that gently lowers micro-contrast near bright scenes.",
        tip: "Automatically scales with film format (slightly stronger on smaller gates).",
    },
    pre_mtf_blur: {
        title: "Pre-MTF Lens Blur",
        badge: "LAB / ADV",
        summary: "Optional manual Gaussian softening before emulsion exposure for vintage lenses or overly crisp AI sources.",
        tip: "Emulsion MTF already tames 1px digital sharpness automatically; use 0.25–0.60 only for extra softness.",
    },

    // --- Column 4: Halation & Gate ---
    halation_strength: {
        title: "Rear-Base Halation",
        badge: "FRESNEL",
        summary: "Models 2-layer light backscatter off the rear substrate: warm yellow-amber inner core to crimson fringe.",
        tip: "Automatically scales with stock remjet transmission (strongest on CineStill 800T).",
    },
    halation_radius: {
        title: "Halation Radius",
        badge: "FRESNEL",
        summary: "Controls scatter spread in pixels (scaled physically by film base thickness and gate format).",
        tip: "Smaller gauges (16mm / Super 8) automatically produce proportionally wider halos.",
    },
    halation_threshold: {
        title: "Halation Threshold",
        badge: "FRESNEL",
        summary: "C¹-smooth highlight luminance knee above which backscatter photons trigger halation and bloom.",
        tip: "Lower values bleed onto bright skin/walls; 0.58–0.72 isolates lamps, neon, and windows.",
    },
    bloom_strength: {
        title: "Halation Bloom",
        badge: "OPTICAL",
        summary: "Neutral achromatic highlight scatter halo wrapping intense speculars alongside colored halation.",
        tip: "Balances red-orange halation with natural white glare around naked bulbs and sunlit chrome.",
    },
    halation_aura: {
        title: "Substrate Aura",
        badge: "LAB / ADV",
        summary: "Wide secondary multi-bounce reflection aura inside the film base surrounding very bright areas.",
        tip: "Best visible in dark night exteriors and neon signage.",
    },
    turbidity_strength: {
        title: "Emulsion Turbidity (MIE)",
        badge: "LAB / ADV",
        summary: "Heinz Frieser finite-aperture multi-layer PSF (Red deepest > Green > Blue top) scaling with film format.",
        tip: "Automatically tames sterile 1px digital sharpness so film grain integrates naturally.",
    },
    highlight_expansion: {
        title: "Highlight Expansion",
        badge: "LAB / ADV",
        summary: "Reconstructs HDR-like headroom above 1.0 for SDR inputs so bloom/halation respond to clipped lights.",
        tip: "Disabled automatically for true scene-referred Log/Linear/HDR inputs.",
    },
    scanner_acutance: {
        title: "Scanner Acutance",
        badge: "LAB / ADV",
        summary: "Bandpass optical scanner clump sharpening applied after grain and shared readout MTF.",
        tip: "Keep subtle (0.04–0.14) to avoid over-sharpening coarse dye clouds.",
    },
    callier_factor: {
        title: "Callier Q-Factor",
        badge: "LAB / ADV",
        summary: "Directional condenser contrast boost modeling light scattering off silver/dye density clumps.",
        tip: "Raises midtone punch and perceived crispness on dense negatives.",
    },
    gate_weave: {
        title: "Gate Weave (Video)",
        badge: "LAB / ADV",
        summary: "Chunk-invariant per-frame horizontal/vertical micro-registration jitter and subtle roll.",
        tip: "Scaled in physical micrometers by film format (heavier on Super 8 than 65mm IMAX).",
    },
    film_breath: {
        title: "Film Breath (Video)",
        badge: "LAB / ADV",
        summary: "Low-frequency exposure and white-balance flicker emulating development tank and projector lamp drift.",
        tip: "Only visible across multi-frame video batches.",
    },
    film_damage: {
        title: "Film Damage (Dust & Lint)",
        badge: "LAB / ADV",
        summary: "Procedural chunk-invariant dust specks and curved lint fibers scaled to frame resolution.",
        tip: "0.0 is clean; 0.25–0.65 suits archival or home-movie looks.",
    },

    // --- Column 5: Format & Grain ---
    film_format: {
        title: "Film Gauge & Gate",
        badge: "FORMAT",
        summary: "Sets physical gate width in mm, scaling grain size, Selwyn RMS, Frieser MTF, halation, and weave together.",
        tip: "Preview grid renders true 1:1 Crop so grain clump scale differences are immediately visible.",
    },
    _match_stock_grain: {
        title: "Match Stock Grain (ISO)",
        badge: "AUTO",
        summary: "Automatically applies each film stock's calibrated ISO grain radius, strength, and size dispersion.",
        tip: "Velvia 50 uses ultra-fine grain; Vision3 500T and Tri-X 400 use coarser clumps.",
    },
    grain_strength: {
        title: "Grain Strength",
        badge: "SELVYN",
        summary: "Scales stochastic grain amplitude relative to the film format's calibrated physical RMS baseline.",
        tip: "Also drives automatic micro-edge breakup and shared scanner readout aperture strength.",
    },
    grain_radius: {
        title: "Grain Radius",
        badge: "MICRONS",
        summary: "Mean radius of Boolean/Campbell dye clouds (scaled automatically by frame width and film format).",
        tip: "Use 1:1 Crop preview to judge true clump size accurately.",
    },
    seed: {
        title: "Random Seed",
        badge: "PRNG",
        summary: "Stateless Philox-4x32-7 seed driving deterministic grain, edge breakup, weave, breath, and dust.",
        tip: "Guaranteed identical across chunked video batches.",
    },
    grain_mode: {
        title: "Grain Physics Mode",
        badge: "LAB / ADV",
        summary: "dye_clouds (luma core + diffused chroma), luminance (achromatic silver), or rgb (independent channels).",
        tip: "B&W stocks automatically switch to luminance mode when Film Color is active.",
    },
    grain_dev: {
        title: "Size Dispersion (Dev)",
        badge: "LAB / ADV",
        summary: "Log-normal spread of grain radii with exact truncated-moment brightness preservation.",
        tip: "Higher dispersion gives more organic mixed-clump texture without drifting exposure.",
    },
    print_grain_strength: {
        title: "Print Stock Grain",
        badge: "LAB / ADV",
        summary: "Adds secondary fine print-stock grain when using optical print modes (2383 / 2393 / 3513 / Endura).",
        tip: "Has no effect in direct Scanner modes.",
    },
    cloud_softness: {
        title: "Dye Cloud Softness",
        badge: "LAB / ADV",
        summary: "Controls Campbell translucent biweight profile (soft dye clouds vs hard Boolean silver disks at 0.0).",
        tip: "Higher values soften individual cloud edges while preserving exact expected coverage.",
    },
    sigma_filter: {
        title: "Reconstruction Filter Sigma",
        badge: "LAB / ADV",
        summary: "QMC optical aperture filter controlling grain crispness vs smoothness (suppresses 1px aliasing).",
        tip: "Lower to 0.40–0.55 for crisper bite; raise above 0.80 for softer organic clumps.",
    },
    color_correlation: {
        title: "Luma / Chroma Coupling",
        badge: "LAB / ADV",
        summary: "Controls how tightly dye-cloud fluctuations couple across RGB channels (1.0 = monochrome luma grain).",
        tip: "Lower values allow slightly more diffused opponent dye-color grain.",
    },
    augment_radius_jitter: {
        title: "Per-Frame Radius Jitter",
        badge: "LAB / ADV",
        summary: "Applies bounded random grain-size variation per frame (useful for training/synthetic augmentation).",
        tip: "Keep 0.0 for normal film grading.",
    },
    constant_planes: {
        title: "Static Grain Planes",
        badge: "LAB / ADV",
        summary: "Reuses identical spatial grain seed across R/G/B planes for tightly registered monochrome noise.",
        tip: "Default OFF gives realistic independent emulsion layers.",
    },
    quality: {
        title: "Monte Carlo Quality",
        badge: "LAB / ADV",
        summary: "Sets QMC sample count per pixel (draft=8, fast=16, balanced=32, high=64, ultra=128).",
        tip: "balanced or high is recommended for final renders; draft disables reconstruction filtering.",
    },
    temporal_seed: {
        title: "Temporal Seed Mode",
        badge: "LAB / ADV",
        summary: "per_frame advances grain naturally every frame; fixed freezes a static grain plate across video.",
        tip: "Use per_frame for cinema motion; fixed only for stylized static overlays.",
    },
    backend: {
        title: "Compute Backend",
        badge: "LAB / ADV",
        summary: "Selects grain kernel engine: auto (CUDA C++ → Triton → PyTorch), or force a specific backend.",
        tip: "All backends share Philox statistical parity.",
    },
    chunk_size: {
        title: "Video Chunk Size",
        badge: "LAB / ADV",
        summary: "Number of frames processed per VRAM-safe streaming chunk (auto-capped for 1080p/4K+).",
        tip: "Output is chunk-invariant regardless of chunk size.",
    },
};

export function createStudioTooltipController(overlayEl) {
    const tipEl = document.createElement("div");
    tipEl.className = "fl-tooltip";
    tipEl.setAttribute("role", "tooltip");

    const hdr = document.createElement("div");
    hdr.className = "fl-tooltip-hdr";
    const titleEl = document.createElement("span");
    titleEl.className = "fl-tooltip-title";
    const badgeEl = document.createElement("span");
    badgeEl.className = "fl-tooltip-badge";
    hdr.append(titleEl, badgeEl);

    const bodyEl = document.createElement("div");
    bodyEl.className = "fl-tooltip-body";
    const hintEl = document.createElement("div");
    hintEl.className = "fl-tooltip-tip";

    tipEl.append(hdr, bodyEl, hintEl);
    overlayEl.appendChild(tipEl);

    let showTimer = null;
    let activeTarget = null;

    function hide() {
        if (showTimer) {
            clearTimeout(showTimer);
            showTimer = null;
        }
        activeTarget = null;
        tipEl.classList.remove("visible");
    }

    function positionFor(targetEl) {
        if (!targetEl || !targetEl.isConnected) return;
        const rect = targetEl.getBoundingClientRect();
        const tipRect = tipEl.getBoundingClientRect();
        const pad = 10;
        const vw = window.innerWidth || 1280;
        const vh = window.innerHeight || 720;

        let left = rect.left + (rect.width - tipRect.width) * 0.5;
        left = Math.max(pad, Math.min(vw - tipRect.width - pad, left));

        let top = rect.top - tipRect.height - 8;
        if (top < pad) {
            top = Math.min(vh - tipRect.height - pad, rect.bottom + 8);
        }
        tipEl.style.left = `${Math.round(left)}px`;
        tipEl.style.top = `${Math.round(top)}px`;
    }

    function show(targetEl, spec) {
        if (!spec || !spec.title || !spec.summary) return;
        activeTarget = targetEl;
        titleEl.textContent = spec.title;
        if (spec.badge) {
            badgeEl.textContent = spec.badge;
            badgeEl.style.display = "inline-flex";
        } else {
            badgeEl.style.display = "none";
        }
        bodyEl.textContent = spec.summary;
        if (spec.tip) {
            hintEl.textContent = spec.tip;
            hintEl.style.display = "block";
        } else {
            hintEl.style.display = "none";
        }
        tipEl.style.left = "-9999px";
        tipEl.style.top = "-9999px";
        tipEl.classList.add("visible");
        positionFor(targetEl);
    }

    function attach(el, specOrFn) {
        if (!el || !specOrFn) return;
        const onEnter = () => {
            if (showTimer) clearTimeout(showTimer);
            showTimer = setTimeout(() => {
                showTimer = null;
                const spec = typeof specOrFn === "function" ? specOrFn() : specOrFn;
                if (spec) show(el, spec);
            }, 260);
        };
        const onLeave = () => {
            if (activeTarget === el || showTimer) hide();
        };
        el.addEventListener("pointerenter", onEnter);
        el.addEventListener("pointerleave", onLeave);
        el.addEventListener("pointerdown", hide);
        el.addEventListener("wheel", hide, { passive: true });
    }

    function destroy() {
        hide();
        tipEl.remove();
    }

    return { attach, hide, destroy };
}
