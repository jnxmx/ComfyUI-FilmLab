"""ComfyUI V3 schema nodes supporting dual-type IMAGE / VIDEO inputs & dynamically matched outputs."""

from __future__ import annotations

from comfy_api.latest import io  # type: ignore

if __package__ and "." in __package__:
    from ..newson_grain.color_srgb import DITHER_MODES, INPUT_COLOR_SPACES
    from ..newson_grain.dispatch import BACKENDS, run_film_pipeline_streaming
    from ..newson_grain.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from ._common import execute_on_media, make_progress_callback
    from .modular_nodes import (
        process_color_srgb_tensor,
        process_grain_tensor,
        process_halation_weave_tensor,
    )
else:
    from newson_grain.color_srgb import DITHER_MODES, INPUT_COLOR_SPACES
    from newson_grain.dispatch import BACKENDS, run_film_pipeline_streaming
    from newson_grain.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from nodes._common import execute_on_media, make_progress_callback
    from nodes.modular_nodes import (
        process_color_srgb_tensor,
        process_grain_tensor,
        process_halation_weave_tensor,
    )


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
            search_aliases=["film grain", "halation", "newson", "chickendream", "film emulation"],
            inputs=[
                io.MatchType.Input("images", template=media_t, display_name="image / video"),
                io.Mask.Input("mask", optional=True),
                io.Combo.Input(
                    "film_stock",
                    options=list(FILM_STOCK_PRESETS.keys()),
                    default="Kodak Vision3 500T",
                ),
                io.Combo.Input(
                    "film_format",
                    options=list(FILM_FORMATS.keys()),
                    default="35mm 4-Perf",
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
                    default=0.11,
                    min=0.01,
                    max=1.50,
                    step=0.01,
                    tooltip="Mean grain radius at 1920px reference width (scaled by film_format).",
                ),
                io.Float.Input(
                    "grain_strength",
                    default=0.85,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    tooltip="Blend strength of stochastic film grain.",
                ),
                io.Float.Input(
                    "halation_strength",
                    default=0.25,
                    min=0.0,
                    max=2.0,
                    step=0.02,
                    tooltip="Intensity of red-orange emulsion backscatter around bright highlights.",
                ),
                io.Float.Input(
                    "color_strength",
                    default=0.65,
                    min=0.0,
                    max=1.5,
                    step=0.02,
                    tooltip="Intensity of sRGB-safe film stock colorimetry and subtractive saturation.",
                ),
                io.Int.Input(
                    "seed",
                    default=12345,
                    min=0,
                    max=0x7FFFFFFF,
                    control_after_generate=True,
                ),
                io.Combo.Input("backend", options=list(BACKENDS), default="auto"),
                io.Float.Input(
                    "grain_dev",
                    default=0.22,
                    min=0.0,
                    max=0.60,
                    step=0.01,
                    optional=True,
                    tooltip="Log-normal grain size dispersion (ChickenDream dev). 0 disables size variation for max speed.",
                ),
                io.Float.Input(
                    "sigma_filter",
                    default=0.45,
                    min=0.0,
                    max=1.50,
                    step=0.01,
                    optional=True,
                    tooltip="Gaussian vision/scanner filter sigma in pixels (0 uses 1px box filter).",
                ),
                io.Float.Input(
                    "color_correlation",
                    default=0.35,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    optional=True,
                    tooltip="Couples R/G/B dye clouds toward luminance grain (0 = pure chromatic, 1 = pure luminance).",
                ),
                io.Float.Input(
                    "highlight_expansion",
                    default=0.80,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    optional=True,
                    tooltip="Reversible highlight recovery above knee=0.75 for realistic sRGB halation.",
                ),
                io.Float.Input(
                    "halation_radius",
                    default=24.0,
                    min=2.0,
                    max=120.0,
                    step=1.0,
                    optional=True,
                ),
                io.Float.Input(
                    "halation_threshold",
                    default=0.85,
                    min=0.30,
                    max=1.50,
                    step=0.02,
                    optional=True,
                ),
                io.Float.Input(
                    "bloom_strength",
                    default=0.08,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    optional=True,
                ),
                io.Float.Input(
                    "pre_mtf_blur",
                    default=0.25,
                    min=0.0,
                    max=1.50,
                    step=0.02,
                    optional=True,
                    tooltip="Pre-grain optical MTF softening to remove digital/AI oversharpening.",
                ),
                io.Float.Input(
                    "gate_weave",
                    default=0.15,
                    min=0.0,
                    max=2.0,
                    step=0.02,
                    optional=True,
                    tooltip="Temporally smoothed sub-pixel film gate weave amplitude in pixels.",
                ),
                io.Float.Input(
                    "scanner_acutance",
                    default=0.15,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    optional=True,
                    tooltip="Post-grain optical scanner micro-contrast.",
                ),
                io.Combo.Input(
                    "dither",
                    options=list(DITHER_MODES),
                    default="8-bit",
                    optional=True,
                ),
                io.Combo.Input(
                    "temporal_seed",
                    options=["per_frame", "fixed"],
                    default="per_frame",
                    optional=True,
                ),
                io.Int.Input(
                    "chunk_size",
                    default=8,
                    min=1,
                    max=32,
                    optional=True,
                ),
                io.Combo.Input(
                    "input_space",
                    options=list(INPUT_COLOR_SPACES),
                    default="sRGB",
                    optional=True,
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
        film_stock="Kodak Vision3 500T",
        film_format="35mm 4-Perf",
        quality="balanced",
        grain_mode="dye_clouds",
        grain_radius=0.11,
        grain_strength=0.85,
        halation_strength=0.25,
        color_strength=0.65,
        seed=12345,
        backend="auto",
        mask=None,
        grain_dev=0.22,
        sigma_filter=0.45,
        color_correlation=0.35,
        highlight_expansion=0.80,
        halation_radius=24.0,
        halation_threshold=0.85,
        bloom_strength=0.08,
        pre_mtf_blur=0.25,
        gate_weave=0.15,
        scanner_acutance=0.15,
        dither="8-bit",
        temporal_seed="per_frame",
        chunk_size=8,
        input_space="sRGB",
    ) -> io.NodeOutput:
        def _run(frames):
            return run_film_pipeline_streaming(
                frames,
                mask=mask,
                film_stock=film_stock,
                film_format=film_format,
                quality=quality,
                grain_mode=grain_mode,
                grain_radius=grain_radius,
                grain_dev=grain_dev,
                sigma_filter=sigma_filter,
                grain_strength=grain_strength,
                color_correlation=color_correlation,
                highlight_expansion=highlight_expansion,
                halation_strength=halation_strength,
                halation_radius=halation_radius,
                halation_threshold=halation_threshold,
                bloom_strength=bloom_strength,
                pre_mtf_blur=pre_mtf_blur,
                gate_weave=gate_weave,
                color_strength=color_strength,
                scanner_acutance=scanner_acutance,
                dither=dither,
                seed=seed,
                temporal_seed=temporal_seed,
                input_space=input_space,
                chunk_size=chunk_size,
                backend=backend,
                progress_callback=make_progress_callback(frames.shape[0]),
            )

        out_media, ui_payload = execute_on_media(images, _run)
        return io.NodeOutput(out_media, ui=ui_payload)


class NewsonGrainV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        media_t = _media_template()
        return io.Schema(
            node_id="NewsonGrain",
            display_name="Newson Stochastic Grain",
            category="image/film",
            search_aliases=["film grain", "newson", "chickendream", "silvergrain"],
            inputs=[
                io.MatchType.Input("images", template=media_t, display_name="image / video"),
                io.Combo.Input(
                    "film_format",
                    options=list(FILM_FORMATS.keys()),
                    default="35mm 4-Perf",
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
                io.Float.Input("grain_radius", default=0.11, min=0.005, max=2.0, step=0.005),
                io.Float.Input("grain_dev", default=0.22, min=0.0, max=0.60, step=0.01),
                io.Float.Input("sigma_filter", default=0.45, min=0.0, max=1.50, step=0.01),
                io.Float.Input("grain_strength", default=1.0, min=0.0, max=1.0, step=0.02),
                io.Int.Input(
                    "seed",
                    default=12345,
                    min=0,
                    max=0x7FFFFFFF,
                    control_after_generate=True,
                ),
                io.Combo.Input("backend", options=list(BACKENDS), default="auto"),
                io.Float.Input(
                    "color_correlation",
                    default=0.35,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    optional=True,
                ),
                io.Combo.Input(
                    "temporal_seed",
                    options=["per_frame", "fixed"],
                    default="per_frame",
                    optional=True,
                ),
                io.Boolean.Input("constant_planes", default=False, optional=True),
                io.Float.Input(
                    "augment_radius_jitter",
                    default=0.0,
                    min=0.0,
                    max=0.50,
                    step=0.02,
                    optional=True,
                    tooltip="Randomize radius per frame by +-fraction (Silvergrain-style dataset augmentation).",
                ),
                io.Combo.Input(
                    "input_space",
                    options=list(INPUT_COLOR_SPACES),
                    default="sRGB",
                    optional=True,
                ),
                io.Int.Input("chunk_size", default=8, min=1, max=32, optional=True),
            ],
            outputs=[
                io.MatchType.Output(template=media_t, display_name="image / video"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images,
        film_format="35mm 4-Perf",
        quality="balanced",
        grain_mode="dye_clouds",
        grain_radius=0.11,
        grain_dev=0.22,
        sigma_filter=0.45,
        grain_strength=1.0,
        seed=12345,
        backend="auto",
        color_correlation=0.35,
        temporal_seed="per_frame",
        constant_planes=False,
        augment_radius_jitter=0.0,
        input_space="sRGB",
        chunk_size=8,
    ) -> io.NodeOutput:
        out_media, ui_payload = execute_on_media(
            images,
            lambda frames: process_grain_tensor(
                frames,
                film_format=film_format,
                quality=quality,
                grain_mode=grain_mode,
                grain_radius=grain_radius,
                grain_dev=grain_dev,
                sigma_filter=sigma_filter,
                grain_strength=grain_strength,
                seed=seed,
                backend=backend,
                color_correlation=color_correlation,
                temporal_seed=temporal_seed,
                constant_planes=constant_planes,
                augment_radius_jitter=augment_radius_jitter,
                input_space=input_space,
                chunk_size=chunk_size,
            ),
        )
        return io.NodeOutput(out_media, ui=ui_payload)


class NewsonHalationWeaveV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        media_t = _media_template()
        return io.Schema(
            node_id="NewsonHalationWeave",
            display_name="Newson Halation & Gate Weave",
            category="image/film",
            search_aliases=["halation", "bloom", "gate weave", "mtf"],
            inputs=[
                io.MatchType.Input("images", template=media_t, display_name="image / video"),
                io.Float.Input("halation_strength", default=0.30, min=0.0, max=2.0, step=0.02),
                io.Float.Input("halation_radius", default=24.0, min=2.0, max=120.0, step=1.0),
                io.Float.Input("halation_threshold", default=0.85, min=0.30, max=1.50, step=0.02),
                io.Float.Input("bloom_strength", default=0.08, min=0.0, max=1.0, step=0.02),
                io.Float.Input("pre_mtf_blur", default=0.25, min=0.0, max=1.50, step=0.02),
                io.Float.Input("gate_weave", default=0.15, min=0.0, max=2.0, step=0.02),
                io.Int.Input(
                    "seed",
                    default=12345,
                    min=0,
                    max=0x7FFFFFFF,
                    control_after_generate=True,
                ),
                io.Float.Input(
                    "highlight_expansion",
                    default=0.80,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    optional=True,
                ),
                io.Float.Input("halation_red", default=1.0, min=0.0, max=1.5, step=0.02, optional=True),
                io.Float.Input("halation_green", default=0.25, min=0.0, max=1.5, step=0.02, optional=True),
                io.Float.Input("halation_blue", default=0.04, min=0.0, max=1.5, step=0.02, optional=True),
                io.Combo.Input(
                    "input_space",
                    options=list(INPUT_COLOR_SPACES),
                    default="sRGB",
                    optional=True,
                ),
                io.Int.Input("chunk_size", default=8, min=1, max=32, optional=True),
            ],
            outputs=[
                io.MatchType.Output(template=media_t, display_name="image / video"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images,
        halation_strength=0.30,
        halation_radius=24.0,
        halation_threshold=0.85,
        bloom_strength=0.08,
        pre_mtf_blur=0.25,
        gate_weave=0.15,
        seed=12345,
        highlight_expansion=0.80,
        halation_red=1.0,
        halation_green=0.25,
        halation_blue=0.04,
        input_space="sRGB",
        chunk_size=8,
    ) -> io.NodeOutput:
        out_media, ui_payload = execute_on_media(
            images,
            lambda frames: process_halation_weave_tensor(
                frames,
                halation_strength=halation_strength,
                halation_radius=halation_radius,
                halation_threshold=halation_threshold,
                bloom_strength=bloom_strength,
                pre_mtf_blur=pre_mtf_blur,
                gate_weave=gate_weave,
                seed=seed,
                highlight_expansion=highlight_expansion,
                halation_red=halation_red,
                halation_green=halation_green,
                halation_blue=halation_blue,
                input_space=input_space,
                chunk_size=chunk_size,
            ),
        )
        return io.NodeOutput(out_media, ui=ui_payload)


class NewsonFilmColorSRGBV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        media_t = _media_template()
        return io.Schema(
            node_id="NewsonFilmColorSRGB",
            display_name="Newson Film Color (sRGB)",
            category="image/film",
            search_aliases=["film color", "vision3", "portra", "subtractive saturation"],
            inputs=[
                io.MatchType.Input("images", template=media_t, display_name="image / video"),
                io.Combo.Input(
                    "film_stock",
                    options=list(FILM_STOCK_PRESETS.keys()),
                    default="Kodak Vision3 500T",
                ),
                io.Float.Input("color_strength", default=0.75, min=0.0, max=1.5, step=0.02),
                io.Combo.Input("dither", options=list(DITHER_MODES), default="8-bit"),
                io.Int.Input(
                    "seed",
                    default=12345,
                    min=0,
                    max=0x7FFFFFFF,
                    control_after_generate=True,
                ),
                io.Float.Input(
                    "subtractive_sat_offset",
                    default=0.0,
                    min=-0.5,
                    max=0.8,
                    step=0.02,
                    optional=True,
                ),
                io.Float.Input(
                    "shadow_toe_offset",
                    default=0.0,
                    min=-0.3,
                    max=0.5,
                    step=0.02,
                    optional=True,
                ),
                io.Float.Input(
                    "black_lift_offset",
                    default=0.0,
                    min=-0.02,
                    max=0.05,
                    step=0.002,
                    optional=True,
                ),
                io.Float.Input("warmth", default=0.0, min=-1.0, max=1.0, step=0.02, optional=True),
                io.Combo.Input(
                    "input_space",
                    options=list(INPUT_COLOR_SPACES),
                    default="sRGB",
                    optional=True,
                ),
                io.Int.Input("chunk_size", default=8, min=1, max=32, optional=True),
            ],
            outputs=[
                io.MatchType.Output(template=media_t, display_name="image / video"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images,
        film_stock="Kodak Vision3 500T",
        color_strength=0.75,
        dither="8-bit",
        seed=12345,
        subtractive_sat_offset=0.0,
        shadow_toe_offset=0.0,
        black_lift_offset=0.0,
        warmth=0.0,
        input_space="sRGB",
        chunk_size=8,
    ) -> io.NodeOutput:
        out_media, ui_payload = execute_on_media(
            images,
            lambda frames: process_color_srgb_tensor(
                frames,
                film_stock=film_stock,
                color_strength=color_strength,
                dither=dither,
                seed=seed,
                subtractive_sat_offset=subtractive_sat_offset,
                shadow_toe_offset=shadow_toe_offset,
                black_lift_offset=black_lift_offset,
                warmth=warmth,
                input_space=input_space,
                chunk_size=chunk_size,
            ),
        )
        return io.NodeOutput(out_media, ui=ui_payload)


V3_NODES = [
    NewsonFilmEmulationV3,
    NewsonGrainV3,
    NewsonHalationWeaveV3,
    NewsonFilmColorSRGBV3,
]
