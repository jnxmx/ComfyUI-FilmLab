"""ComfyUI V3 schema for the unified Newson Film Emulation node (IMAGE / VIDEO dual-type)."""

from __future__ import annotations

import os
from comfy_api.latest import io  # type: ignore

if __package__ and "." in __package__:
    from ..film_lab.color_srgb import (
        DITHER_MODES,
        NODE_INPUT_COLOR_SPACES,
        OUTPUT_COLOR_SPACES,
    )
    from ..film_lab.dispatch import BACKENDS, run_film_pipeline_streaming
    from ..film_lab.optics import (
        ANAMORPHIC_FLARE_TINTS,
        ANAMORPHIC_SQUEEZE_MODES,
        LENS_DIFFUSION_FILTERS,
        OPTICS_PRESET_NAMES,
    )
    from ..film_lab.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from ..film_lab.preview_api import (
        load_video_first_frame_tensor,
        resolve_annotated_media_path,
    )
    from ..film_lab.spectral import ILLUMINANT_FILTERS, READOUT_MODES
    from ._common import (
        execute_on_media,
        extract_first_frame_for_preview,
        make_progress_callback,
    )
else:
    from film_lab.color_srgb import (
        DITHER_MODES,
        NODE_INPUT_COLOR_SPACES,
        OUTPUT_COLOR_SPACES,
    )
    from film_lab.dispatch import BACKENDS, run_film_pipeline_streaming
    from film_lab.optics import (
        ANAMORPHIC_FLARE_TINTS,
        ANAMORPHIC_SQUEEZE_MODES,
        LENS_DIFFUSION_FILTERS,
        OPTICS_PRESET_NAMES,
    )
    from film_lab.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from film_lab.preview_api import (
        load_video_first_frame_tensor,
        resolve_annotated_media_path,
    )
    from film_lab.spectral import ILLUMINANT_FILTERS, READOUT_MODES
    from nodes._common import (
        execute_on_media,
        extract_first_frame_for_preview,
        make_progress_callback,
    )


def _media_template() -> io.MatchType.Template:
    return io.MatchType.Template("media", allowed_types=[io.Image, io.Video])


class FilmLabEmulationV3(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        media_t = _media_template()
        return io.Schema(
            node_id="FilmLabEmulation",
            display_name="FilmLab (Film Emulation Studio)",
            category="image/film",
            is_output_node=True,
            search_aliases=[
                "film grain",
                "halation",
                "filmlab",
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
                io.Combo.Input(
                    "input_space",
                    options=list(NODE_INPUT_COLOR_SPACES),
                    default="Auto (Detect)",
                ),
                io.Int.Input(
                    "seed",
                    default=12345,
                    min=0,
                    max=0x7FFFFFFF,
                    control_after_generate=True,
                ),
                io.Combo.Input(
                    "output_space",
                    options=list(OUTPUT_COLOR_SPACES),
                    default="sRGB",
                    tooltip="Output color space. Keep 'sRGB' for standard Preview Image / Save Image; use 'Match Input' or an HDR/Log space only when feeding HDR-aware nodes.",
                ),
                io.Int.Input("chunk_size", default=8, min=1, max=32, advanced=True),
                # Section 1: Grain (Negative + Positive 2nd stage)
                io.Boolean.Input(
                    "enable_grain",
                    default=True,
                    display_name="Grain",
                    tooltip="Enable or disable translucent dye-cloud / stochastic film grain synthesis.",
                ),
                io.Float.Input(
                    "grain_radius",
                    default=0.13,
                    min=0.01,
                    max=1.50,
                    step=0.01,
                    tooltip="Mean grain radius at 1920px reference width (scaled physically by film_format).",
                ),
                io.Float.Input(
                    "grain_strength",
                    default=0.32,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    tooltip="Blend strength of stochastic film grain.",
                ),
                io.Combo.Input(
                    "quality",
                    options=list(QUALITY_PRESETS.keys()),
                    default="balanced",
                    advanced=True,
                ),
                io.Combo.Input(
                    "grain_mode",
                    options=list(GRAIN_MODES),
                    default="dye_clouds",
                    advanced=True,
                ),
                io.Float.Input(
                    "print_grain_strength",
                    default=0.35,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Secondary fine positive grain added when printing onto 2383/2393/3513 or RA-4 paper.",
                    advanced=True,
                ),
                io.Float.Input(
                    "cloud_softness",
                    default=1.0,
                    min=0.0,
                    max=2.5,
                    step=0.05,
                    tooltip="Dye-cloud translucency (0 = hard binary silver disks, 1.0 = physical datasheet dye clouds).",
                    advanced=True,
                ),
                io.Float.Input(
                    "grain_dev",
                    default=0.22,
                    min=0.0,
                    max=0.60,
                    step=0.01,
                    tooltip="Log-normal grain size dispersion (ChickenDream dev). 0 disables size variation for max speed.",
                    advanced=True,
                ),
                io.Float.Input(
                    "sigma_filter",
                    default=0.65,
                    min=0.0,
                    max=1.50,
                    step=0.01,
                    tooltip="Gaussian vision/scanner filter sigma in pixels (0 uses 1px box filter).",
                    advanced=True,
                ),
                io.Float.Input(
                    "color_correlation",
                    default=0.68,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    tooltip="Couples R/G/B dye clouds toward luminance grain (0 = pure chromatic, 1 = pure luminance).",
                    advanced=True,
                ),
                io.Float.Input(
                    "augment_radius_jitter",
                    default=0.0,
                    min=0.0,
                    max=0.50,
                    step=0.01,
                    tooltip="Per-frame stochastic jitter of grain radius for temporal/data augmentation.",
                    advanced=True,
                ),
                io.Combo.Input(
                    "temporal_seed",
                    options=["per_frame", "fixed"],
                    default="per_frame",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "constant_planes",
                    default=False,
                    tooltip="Reuse single grain crystal realization across all frames (static grain test).",
                    advanced=True,
                ),
                io.Combo.Input("backend", options=list(BACKENDS), default="auto", advanced=True),
                # Section 2: Lens & Anamorphic
                io.Boolean.Input(
                    "enable_lens_optics",
                    default=True,
                    display_name="Lens & Anamorphic",
                    tooltip="Enable or disable optical lens character (anamorphic squeeze, edge MTF falloff, lateral CA, diffusion, vignette, glare, flare).",
                ),
                io.Combo.Input(
                    "optics_preset",
                    options=list(OPTICS_PRESET_NAMES),
                    default="Modern Cinema (Clean)",
                    tooltip="Lens diffusion, anamorphic, halation, vignette, and camera gate optical character preset.",
                ),
                io.Float.Input(
                    "lens_vignette",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Physical cos^4(theta) lens falloff in linear photons before emulsion exposure.",
                ),
                io.Float.Input(
                    "diffusion_strength",
                    default=0.0,
                    min=0.0,
                    max=1.5,
                    step=0.05,
                    tooltip="Pre-lens optical Mie diffusion filter strength (Black Pro-Mist / Glimmerglass / HBM).",
                    advanced=True,
                ),
                io.Combo.Input(
                    "lens_diffusion_filter",
                    options=list(LENS_DIFFUSION_FILTERS),
                    default="Black Pro-Mist",
                    advanced=True,
                ),
                io.Combo.Input(
                    "anamorphic_squeeze",
                    options=list(ANAMORPHIC_SQUEEZE_MODES),
                    default="1.0x",
                    tooltip="Anamorphic squeeze/desqueeze factor stretching grain, turbidity, halation, and edge astigmatism.",
                    advanced=True,
                ),
                io.Float.Input(
                    "lens_edge_softness",
                    default=0.0,
                    min=0.0,
                    max=1.5,
                    step=0.05,
                    tooltip="Peripheral field-curvature MTF falloff (center stays crisp while corners soften).",
                    advanced=True,
                ),
                io.Float.Input(
                    "chromatic_aberration",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Lateral chromatic aberration (radial R/B dispersion toward frame edges).",
                    advanced=True,
                ),
                io.Float.Input(
                    "anamorphic_flare",
                    default=0.0,
                    min=0.0,
                    max=1.5,
                    step=0.05,
                    tooltip="Horizontal cylindrical anamorphic streak flare from bright specular highlights.",
                    advanced=True,
                ),
                io.Combo.Input(
                    "anamorphic_flare_tint",
                    options=list(ANAMORPHIC_FLARE_TINTS),
                    default="Blue",
                    tooltip="Cylindrical lens coating tint for anamorphic streak flares.",
                    advanced=True,
                ),
                io.Float.Input(
                    "veiling_glare",
                    default=0.60,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    tooltip="Format-scaled optical lens veiling glare multiplier (1.0 = physical format default).",
                    advanced=True,
                ),
                io.Float.Input(
                    "pre_mtf_blur",
                    default=0.0,
                    min=0.0,
                    max=6.0,
                    step=0.05,
                    tooltip="Optional extra Gaussian pre-blur in 1920px-reference pixels (0.0 uses pure physical Frieser turbidity).",
                    advanced=True,
                ),
                # Section 3: Halation & Gate
                io.Boolean.Input(
                    "enable_halation_gate",
                    default=True,
                    display_name="Halation & Gate",
                    tooltip="Enable or disable Frieser turbidity, Fresnel halation, bloom, gate weave, film breath, damage, and scanner acutance.",
                ),
                io.Float.Input(
                    "halation_strength",
                    default=0.28,
                    min=0.0,
                    max=2.0,
                    step=0.02,
                    tooltip="Pre-H&D 3-layer Fresnel backscatter halation (auto-scaled by stock remjet & format).",
                ),
                io.Float.Input(
                    "turbidity_strength",
                    default=0.75,
                    min=0.0,
                    max=2.5,
                    step=0.05,
                    tooltip="Frieser multi-layer emulsion light scattering multiplier (1.0 = physical datasheet, R > G > B).",
                    advanced=True,
                ),
                io.Float.Input(
                    "film_damage",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Procedural dust specks, lint hairs, and transport micro-scratches.",
                    advanced=True,
                ),
                io.Float.Input(
                    "halation_radius",
                    default=28.0,
                    min=2.0,
                    max=120.0,
                    step=1.0,
                    advanced=True,
                ),
                io.Float.Input(
                    "halation_aura",
                    default=0.25,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Wide multiple-bounce substrate Aura scattering around halation sources.",
                    advanced=True,
                ),
                io.Float.Input(
                    "halation_threshold",
                    default=0.62,
                    min=0.0,
                    max=1.50,
                    step=0.02,
                    tooltip="Perceptual highlight threshold (0.0 = pure threshold-free Fresnel physical backscatter).",
                    advanced=True,
                ),
                io.Float.Input(
                    "bloom_strength",
                    default=0.06,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    advanced=True,
                ),
                io.Float.Input(
                    "highlight_expansion",
                    default=0.65,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    tooltip="Reversible SDR highlight recovery above knee=0.75 (ignored for scene-referred Log/Linear inputs).",
                    advanced=True,
                ),
                io.Float.Input(
                    "gate_weave",
                    default=0.50,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    tooltip="Format-scaled physical gate weave multiplier (1.0 = physical um weave for chosen format).",
                    advanced=True,
                ),
                io.Float.Input(
                    "film_breath",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Chunk-invariant temporal exposure & color-balance breathing for video.",
                    advanced=True,
                ),
                io.Float.Input(
                    "callier_factor",
                    default=0.20,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Callier Q-factor directional scanner micro-contrast in silver/dye clouds.",
                    advanced=True,
                ),
                io.Float.Input(
                    "scanner_acutance",
                    default=0.08,
                    min=0.0,
                    max=1.0,
                    step=0.02,
                    tooltip="Post-scan optical aperture micro-contrast.",
                    advanced=True,
                ),
                # Section 3: Film Color & Lab
                io.Boolean.Input(
                    "enable_film_color",
                    default=True,
                    display_name="Film Stock & Lab",
                    tooltip="Enable or disable Jakob-Hanika spectral capture, H&D curves, Lab Push/Pull, DIR couplers, and Beer-Lambert readout/print.",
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
                    tooltip="Film scanner (Direct / Frontier / Noritsu), cinema print (2383 / 2393 / 3513), or Kodak Endura RA-4 photo paper.",
                ),
                io.Float.Input(
                    "exposure_ev",
                    default=0.0,
                    min=-3.0,
                    max=3.0,
                    step=0.1,
                    tooltip="Camera exposure in stops (EV) prior to negative H&D curve with automatic lab print compensation.",
                ),
                io.Float.Input(
                    "push_pull",
                    default=0.0,
                    min=-2.0,
                    max=3.0,
                    step=0.25,
                    tooltip="Push/Pull chemical processing in stops (synchronously shifts contrast, base fog, Eberhard edge, and grain size).",
                    advanced=True,
                ),
                io.Float.Input(
                    "bleach_bypass",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Retained metallic silver density (ENR/Bleach Bypass) in Beer-Lambert spectral integration.",
                    advanced=True,
                ),
                io.Float.Input(
                    "warmth",
                    default=0.0,
                    min=-1.0,
                    max=1.0,
                    step=0.02,
                ),
                io.Float.Input(
                    "color_strength",
                    default=0.85,
                    min=0.0,
                    max=1.5,
                    step=0.02,
                    tooltip="Blend strength of physical film stock colorimetry (1.0 = full physical film response).",
                ),
                io.Combo.Input(
                    "illuminant_filter",
                    options=list(ILLUMINANT_FILTERS),
                    default="Auto (Stock Balanced)",
                    tooltip="Scene illuminant spectrum & optical conversion filter (5500K / 3200K / Wratten 85B / 80A).",
                    advanced=True,
                ),
                io.Float.Input(
                    "printer_red",
                    default=0.0,
                    min=-15.0,
                    max=15.0,
                    step=0.5,
                    tooltip="Bell & Howell RGB Printer Lights Red trim (points).",
                    advanced=True,
                ),
                io.Float.Input(
                    "printer_green",
                    default=0.0,
                    min=-15.0,
                    max=15.0,
                    step=0.5,
                    tooltip="Bell & Howell RGB Printer Lights Green trim (points).",
                    advanced=True,
                ),
                io.Float.Input(
                    "printer_blue",
                    default=0.0,
                    min=-15.0,
                    max=15.0,
                    step=0.5,
                    tooltip="Bell & Howell RGB Printer Lights Blue trim (points).",
                    advanced=True,
                ),
                io.Float.Input(
                    "pre_flash",
                    default=0.0,
                    min=0.0,
                    max=0.15,
                    step=0.005,
                    tooltip="Optical pre-flash exposure lift prior to negative toe to gently open shadows.",
                    advanced=True,
                ),
                io.Float.Input(
                    "dir_strength",
                    default=0.85,
                    min=0.0,
                    max=2.5,
                    step=0.05,
                    tooltip="Wet-chemical DIR coupler interlayer inhibition & Eberhard edge adjacency multiplier (1.0 = datasheet).",
                    advanced=True,
                ),
                io.Float.Input(
                    "subtractive_sat_offset",
                    default=0.0,
                    min=-0.5,
                    max=0.8,
                    step=0.02,
                    advanced=True,
                ),
                io.Float.Input(
                    "shadow_toe_offset",
                    default=0.0,
                    min=-0.3,
                    max=0.5,
                    step=0.02,
                    advanced=True,
                ),
                io.Float.Input(
                    "black_lift_offset",
                    default=0.0,
                    min=-0.02,
                    max=0.05,
                    step=0.002,
                    advanced=True,
                ),
                io.Combo.Input(
                    "dither",
                    options=list(DITHER_MODES),
                    default="8-bit",
                    advanced=True,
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
        input_space="Auto (Detect)",
        seed=12345,
        output_space="sRGB",
        chunk_size=8,
        enable_grain=True,
        grain_radius=0.13,
        grain_strength=0.32,
        quality="balanced",
        grain_mode="dye_clouds",
        print_grain_strength=0.35,
        cloud_softness=1.0,
        grain_dev=0.22,
        sigma_filter=0.65,
        color_correlation=0.68,
        augment_radius_jitter=0.0,
        temporal_seed="per_frame",
        constant_planes=False,
        backend="auto",
        enable_lens_optics=None,
        enable_halation_gate=True,
        optics_preset="Modern Cinema (Clean)",
        diffusion_strength=0.0,
        anamorphic_squeeze="1.0x",
        lens_edge_softness=0.0,
        chromatic_aberration=0.0,
        anamorphic_flare=0.0,
        anamorphic_flare_tint="Blue",
        turbidity_strength=0.75,
        halation_strength=0.28,
        lens_vignette=0.0,
        film_damage=0.0,
        lens_diffusion_filter="Black Pro-Mist",
        veiling_glare=0.60,
        halation_radius=28.0,
        halation_aura=0.25,
        halation_threshold=0.62,
        bloom_strength=0.06,
        highlight_expansion=0.65,
        pre_mtf_blur=0.0,
        gate_weave=0.50,
        film_breath=0.0,
        callier_factor=0.20,
        scanner_acutance=0.08,
        enable_film_color=True,
        film_stock="Kodak Vision3 500T",
        readout_mode="Scanner (Direct)",
        exposure_ev=0.0,
        push_pull=0.0,
        bleach_bypass=0.0,
        warmth=0.0,
        color_strength=0.85,
        illuminant_filter="Auto (Stock Balanced)",
        printer_red=0.0,
        printer_green=0.0,
        printer_blue=0.0,
        pre_flash=0.0,
        dir_strength=0.85,
        subtractive_sat_offset=0.0,
        shadow_toe_offset=0.0,
        black_lift_offset=0.0,
        dither="8-bit",
    ) -> io.NodeOutput:
        def _process(frames, video_color_space=None):
            progress_cb = make_progress_callback(frames.shape[0])
            return run_film_pipeline_streaming(
                frames,
                mask=mask,
                enable_grain=enable_grain,
                enable_lens_optics=enable_lens_optics,
                enable_halation_gate=enable_halation_gate,
                enable_film_color=enable_film_color,
                film_stock=film_stock,
                film_format=film_format,
                readout_mode=readout_mode,
                illuminant_filter=illuminant_filter,
                quality=quality,
                grain_mode=grain_mode,
                grain_radius=grain_radius,
                grain_dev=grain_dev,
                sigma_filter=sigma_filter,
                grain_strength=grain_strength,
                print_grain_strength=print_grain_strength,
                cloud_softness=cloud_softness,
                color_correlation=color_correlation,
                optics_preset=optics_preset,
                highlight_expansion=highlight_expansion,
                lens_diffusion_filter=lens_diffusion_filter,
                diffusion_strength=diffusion_strength,
                anamorphic_squeeze=anamorphic_squeeze,
                lens_edge_softness=lens_edge_softness,
                chromatic_aberration=chromatic_aberration,
                anamorphic_flare=anamorphic_flare,
                anamorphic_flare_tint=anamorphic_flare_tint,
                lens_vignette=lens_vignette,
                halation_strength=halation_strength,
                halation_radius=halation_radius,
                halation_aura=halation_aura,
                halation_threshold=halation_threshold,
                bloom_strength=bloom_strength,
                turbidity_strength=turbidity_strength,
                veiling_glare=veiling_glare,
                pre_mtf_blur=pre_mtf_blur,
                gate_weave=gate_weave,
                film_breath=film_breath,
                film_damage=film_damage,
                gate_overscan=0.0,
                callier_factor=callier_factor,
                exposure_ev=exposure_ev,
                push_pull=push_pull,
                printer_red=printer_red,
                printer_green=printer_green,
                printer_blue=printer_blue,
                bleach_bypass=bleach_bypass,
                pre_flash=pre_flash,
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
                video_color_space=video_color_space,
            )

        out_media, ui_payload = execute_on_media(
            images,
            _process,
            input_space=input_space,
            output_space=output_space,
        )
        return io.NodeOutput(out_media, ui=ui_payload)


class FilmLabPreviewFetchV3(io.ComfyNode):
    """Internal single-frame preview sink used by Fetch to slice batches without running FilmLabEmulation."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        media_t = _media_template()
        return io.Schema(
            node_id="FilmLabPreviewFetch",
            display_name="FilmLab Preview Fetch (Internal)",
            category="image/film/_internal",
            is_output_node=True,
            is_dev_only=True,
            inputs=[
                io.MatchType.Input("images", template=media_t, display_name="image / video"),
                io.Combo.Input(
                    "input_space",
                    options=list(NODE_INPUT_COLOR_SPACES),
                    default="Auto (Detect)",
                ),
            ],
            outputs=[],
        )

    @classmethod
    def execute(cls, images, input_space: str = "Auto (Detect)") -> io.NodeOutput:
        ui_payload = extract_first_frame_for_preview(images, input_space=input_space)
        return io.NodeOutput(ui=ui_payload)


class FilmLabLoadVideoFrameV3(io.ComfyNode):
    """Internal single-frame video loader emitting frame 0 as IMAGE without LoadVideo UI preview downloads."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FilmLabLoadVideoFrame",
            display_name="FilmLab Load Video Frame 0 (Internal)",
            category="image/film/_internal",
            is_output_node=False,
            is_dev_only=True,
            inputs=[
                io.String.Input("file", default=""),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
            ],
        )

    @classmethod
    def execute(cls, file: str) -> io.NodeOutput:
        path = resolve_annotated_media_path(file)
        frame0 = load_video_first_frame_tensor(path)
        return io.NodeOutput(frame0)

    @classmethod
    def fingerprint_inputs(cls, file: str):
        try:
            path = resolve_annotated_media_path(file)
            return (path, os.path.getmtime(path))
        except Exception:
            return str(file or "")


V3_NODES = [
    FilmLabEmulationV3,
    FilmLabPreviewFetchV3,
    FilmLabLoadVideoFrameV3,
]
