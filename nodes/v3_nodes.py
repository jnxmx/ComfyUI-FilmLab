"""ComfyUI V3 schema for the unified Newson Film Emulation node (IMAGE / VIDEO dual-type)."""

from __future__ import annotations

from comfy_api.latest import io  # type: ignore

if __package__ and "." in __package__:
    from ..newson_grain.color_srgb import DITHER_MODES, INPUT_COLOR_SPACES, OUTPUT_COLOR_SPACES
    from ..newson_grain.dispatch import BACKENDS, run_film_pipeline_streaming
    from ..newson_grain.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from ..newson_grain.spectral import READOUT_MODES
    from ._common import execute_on_media, make_progress_callback
else:
    from newson_grain.color_srgb import DITHER_MODES, INPUT_COLOR_SPACES, OUTPUT_COLOR_SPACES
    from newson_grain.dispatch import BACKENDS, run_film_pipeline_streaming
    from newson_grain.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from newson_grain.spectral import READOUT_MODES
    from nodes._common import execute_on_media, make_progress_callback


def _media_template() -> io.MatchType.Template:
    return io.MatchType.Template("media", allowed_types=[io.Image, io.Video])


class NewsonFilmEmulationV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        media_t = _media_template()
        return io.Schema(
            node_id="NewsonFilmEmulation",
            display_name="Newson Film Emulation (sRGB Studio)",
            category="image/film",
            search_aliases=[
                "film grain",
                "halation",
                "newson",
                "chickendream",
                "film emulation",
                "film color",
                "gate weave",
                "kodak 2383",
                "cinestill",
            ],
            inputs=[
                # Core / Media
                io.MatchType.Input("images", template=media_t, display_name="image / video"),
                io.Mask.Input("mask", optional=True),
                io.Combo.Input(
                    "film_format",
                    options=list(FILM_FORMATS.keys()),
                    default="35mm 4-Perf",
                ),
                io.Int.Input(
                    "seed",
                    default=12345,
                    min=0,
                    max=0x7FFFFFFF,
                    control_after_generate=True,
                ),
                io.Combo.Input(
                    "input_space",
                    options=list(INPUT_COLOR_SPACES),
                    default="sRGB",
                ),
                io.Combo.Input(
                    "output_space",
                    options=list(OUTPUT_COLOR_SPACES),
                    default="Match Input",
                ),
                io.Int.Input("chunk_size", default=8, min=1, max=32),
                # Section 1: Grain
                io.Boolean.Input(
                    "enable_grain",
                    default=True,
                    display_name="Grain",
                    tooltip="Enable or disable translucent dye-cloud / stochastic film grain synthesis.",
                ),
                io.Combo.Input(
                    "quality",
                    options=list(QUALITY_PRESETS.keys()),
                    default="balanced",
                ),
                io.Combo.Input(
                    "grain_mode",
                    options=list(GRAIN_MODES),
                    default="dye_clouds",
                ),
                io.Float.Input(
                    "grain_radius",
                    default=0.16,
                    min=0.01,
                    max=1.50,
                    step=0.01,
                    tooltip="Mean grain radius at 1920px reference width (scaled physically by film_format).",
                ),
                io.Float.Input(
                    "grain_strength",
                    default=0.65,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    tooltip="Blend strength of stochastic film grain.",
                ),
                io.Float.Input(
                    "cloud_softness",
                    default=1.0,
                    min=0.0,
                    max=2.5,
                    step=0.05,
                    tooltip="Dye-cloud translucency (0 = hard binary silver disks, 1.0 = physical datasheet dye clouds).",
                ),
                io.Float.Input(
                    "grain_dev",
                    default=0.22,
                    min=0.0,
                    max=0.60,
                    step=0.01,
                    tooltip="Log-normal grain size dispersion (ChickenDream dev). 0 disables size variation for max speed.",
                ),
                io.Float.Input(
                    "sigma_filter",
                    default=0.55,
                    min=0.0,
                    max=1.50,
                    step=0.01,
                    tooltip="Gaussian vision/scanner filter sigma in pixels (0 uses 1px box filter).",
                ),
                io.Float.Input(
                    "color_correlation",
                    default=0.45,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    tooltip="Couples R/G/B dye clouds toward luminance grain (0 = pure chromatic, 1 = pure luminance).",
                ),
                io.Float.Input(
                    "augment_radius_jitter",
                    default=0.0,
                    min=0.0,
                    max=0.50,
                    step=0.01,
                    tooltip="Per-frame stochastic jitter of grain radius for temporal/data augmentation.",
                ),
                io.Combo.Input(
                    "temporal_seed",
                    options=["per_frame", "fixed"],
                    default="per_frame",
                ),
                io.Boolean.Input(
                    "constant_planes",
                    default=False,
                    tooltip="Reuse single grain crystal realization across all frames (static grain test).",
                ),
                io.Combo.Input("backend", options=list(BACKENDS), default="auto"),
                # Section 2: Halation & Gate
                io.Boolean.Input(
                    "enable_halation_gate",
                    default=True,
                    display_name="Halation & Gate",
                    tooltip="Enable or disable Frieser emulsion turbidity, veiling glare, halation, bloom, gate weave, and scanner acutance.",
                ),
                io.Float.Input(
                    "turbidity_strength",
                    default=0.75,
                    min=0.0,
                    max=2.5,
                    step=0.05,
                    tooltip="Frieser multi-layer emulsion light scattering multiplier (1.0 = physical datasheet, R > G > B).",
                ),
                io.Float.Input(
                    "veiling_glare",
                    default=0.60,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    tooltip="Format-scaled optical lens veiling glare multiplier (1.0 = physical format default).",
                ),
                io.Float.Input(
                    "halation_strength",
                    default=0.28,
                    min=0.0,
                    max=2.0,
                    step=0.02,
                    tooltip="Pre-H&D physical base halation multiplier (auto-scaled by stock remjet & format).",
                ),
                io.Float.Input(
                    "halation_radius",
                    default=28.0,
                    min=2.0,
                    max=120.0,
                    step=1.0,
                ),
                io.Float.Input(
                    "halation_threshold",
                    default=0.62,
                    min=0.05,
                    max=1.50,
                    step=0.02,
                    tooltip="Perceptual highlight threshold above which halation & bloom trigger.",
                ),
                io.Float.Input(
                    "bloom_strength",
                    default=0.06,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                ),
                io.Float.Input(
                    "highlight_expansion",
                    default=0.65,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    tooltip="Reversible SDR highlight recovery above knee=0.75 (ignored for scene-referred Log/Linear inputs).",
                ),
                io.Float.Input(
                    "pre_mtf_blur",
                    default=0.0,
                    min=0.0,
                    max=6.0,
                    step=0.05,
                    tooltip="Optional extra Gaussian pre-blur in 1920px-reference pixels (0.0 uses pure physical Frieser turbidity).",
                ),
                io.Float.Input(
                    "gate_weave",
                    default=0.60,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    tooltip="Format-scaled physical gate weave multiplier (1.0 = physical µm weave for chosen format).",
                ),
                io.Float.Input(
                    "scanner_acutance",
                    default=0.12,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    tooltip="Post-scan optical aperture micro-contrast.",
                ),
                # Section 3: Film Color
                io.Boolean.Input(
                    "enable_film_color",
                    default=True,
                    display_name="Film Color",
                    tooltip="Enable or disable 71-band spectral capture, H&D curves, DIR couplers, and Beer-Lambert readout/print.",
                ),
                io.Combo.Input(
                    "film_stock",
                    options=list(FILM_STOCK_PRESETS.keys()),
                    default="Kodak Vision3 500T",
                ),
                io.Combo.Input(
                    "readout_mode",
                    options=list(READOUT_MODES),
                    default="Scanner (Direct)",
                    tooltip="Direct narrowband LED film scan (ARRISCAN) or 2-stage optical cinema print (Kodak 2383 / Fuji 3513).",
                ),
                io.Float.Input(
                    "dir_strength",
                    default=0.85,
                    min=0.0,
                    max=2.5,
                    step=0.05,
                    tooltip="Wet-chemical DIR coupler interlayer inhibition & Eberhard edge adjacency multiplier (1.0 = datasheet).",
                ),
                io.Float.Input(
                    "color_strength",
                    default=0.85,
                    min=0.0,
                    max=1.5,
                    step=0.02,
                    tooltip="Blend strength of physical film stock colorimetry (1.0 = full physical film response).",
                ),
                io.Float.Input(
                    "warmth",
                    default=0.0,
                    min=-1.0,
                    max=1.0,
                    step=0.02,
                ),
                io.Float.Input(
                    "subtractive_sat_offset",
                    default=0.0,
                    min=-0.5,
                    max=0.8,
                    step=0.02,
                ),
                io.Float.Input(
                    "shadow_toe_offset",
                    default=0.0,
                    min=-0.3,
                    max=0.5,
                    step=0.02,
                ),
                io.Float.Input(
                    "black_lift_offset",
                    default=0.0,
                    min=-0.02,
                    max=0.05,
                    step=0.002,
                ),
                io.Combo.Input(
                    "dither",
                    options=list(DITHER_MODES),
                    default="8-bit",
                ),
            ],
            outputs=[
                io.MatchType.Output(template=media_t, display_name="image / video"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images,
        mask=None,
        film_format="35mm 4-Perf",
        seed=12345,
        input_space="sRGB",
        output_space="Match Input",
        chunk_size=8,
        enable_grain=True,
        quality="balanced",
        grain_mode="dye_clouds",
        grain_radius=0.16,
        grain_strength=0.65,
        cloud_softness=1.0,
        grain_dev=0.22,
        sigma_filter=0.55,
        color_correlation=0.45,
        augment_radius_jitter=0.0,
        temporal_seed="per_frame",
        constant_planes=False,
        backend="auto",
        enable_halation_gate=True,
        turbidity_strength=0.75,
        veiling_glare=0.60,
        halation_strength=0.28,
        halation_radius=28.0,
        halation_threshold=0.62,
        bloom_strength=0.06,
        highlight_expansion=0.65,
        pre_mtf_blur=0.0,
        gate_weave=0.60,
        scanner_acutance=0.12,
        enable_film_color=True,
        film_stock="Kodak Vision3 500T",
        readout_mode="Scanner (Direct)",
        dir_strength=0.85,
        color_strength=0.85,
        warmth=0.0,
        subtractive_sat_offset=0.0,
        shadow_toe_offset=0.0,
        black_lift_offset=0.0,
        dither="8-bit",
    ) -> io.NodeOutput:
        def _process(frames):
            progress_cb = make_progress_callback(frames.shape[0])
            return run_film_pipeline_streaming(
                frames,
                mask=mask,
                enable_grain=enable_grain,
                enable_halation_gate=enable_halation_gate,
                enable_film_color=enable_film_color,
                film_stock=film_stock,
                film_format=film_format,
                readout_mode=readout_mode,
                quality=quality,
                grain_mode=grain_mode,
                grain_radius=grain_radius,
                grain_dev=grain_dev,
                sigma_filter=sigma_filter,
                grain_strength=grain_strength,
                cloud_softness=cloud_softness,
                color_correlation=color_correlation,
                highlight_expansion=highlight_expansion,
                halation_strength=halation_strength,
                halation_radius=halation_radius,
                halation_threshold=halation_threshold,
                bloom_strength=bloom_strength,
                turbidity_strength=turbidity_strength,
                veiling_glare=veiling_glare,
                pre_mtf_blur=pre_mtf_blur,
                gate_weave=gate_weave,
                dir_strength=dir_strength,
                color_strength=color_strength,
                warmth=warmth,
                subtractive_sat_offset=subtractive_sat_offset,
                shadow_toe_offset=shadow_toe_offset,
                black_lift_offset=black_lift_offset,
                scanner_acutance=scanner_acutance,
                dither=dither,
                seed=seed,
                temporal_seed=temporal_seed,
                constant_planes=constant_planes,
                augment_radius_jitter=augment_radius_jitter,
                input_space=input_space,
                output_space=output_space,
                chunk_size=chunk_size,
                backend=backend,
                progress_callback=progress_cb,
            )

        out_media, ui_payload = execute_on_media(images, _process)
        return io.NodeOutput(out_media, ui=ui_payload)


V3_NODES = [
    NewsonFilmEmulationV3,
]
