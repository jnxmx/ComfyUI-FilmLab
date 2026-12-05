"""Unified ComfyUI studio node for physically-based sRGB cinema film emulation."""

from __future__ import annotations

import torch

if __package__ and "." in __package__:
    from ..newson_grain.color_srgb import DITHER_MODES, INPUT_COLOR_SPACES
    from ..newson_grain.dispatch import BACKENDS, run_film_pipeline_streaming
    from ..newson_grain.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from ._common import make_progress_callback, save_temp_preview_and_return
else:
    from newson_grain.color_srgb import DITHER_MODES, INPUT_COLOR_SPACES
    from newson_grain.dispatch import BACKENDS, run_film_pipeline_streaming
    from newson_grain.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from nodes._common import make_progress_callback, save_temp_preview_and_return


class NewsonFilmEmulation:
    """All-in-one sRGB cinema film emulation combining Grain, Halation & Gate, and Film Color."""

    CATEGORY = "image/film"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "emulate_film"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # Core / Media
                "images": ("IMAGE",),
                "film_format": (list(FILM_FORMATS.keys()), {"default": "35mm 4-Perf"}),
                "seed": ("INT", {"default": 12345, "min": 0, "max": 0x7FFFFFFF}),
                "input_space": (list(INPUT_COLOR_SPACES), {"default": "sRGB"}),
                "chunk_size": ("INT", {"default": 8, "min": 1, "max": 32}),
                # Section 1: Grain
                "enable_grain": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "Grain: ON",
                        "label_off": "Grain: OFF",
                        "tooltip": "Enable or disable stochastic film grain synthesis.",
                    },
                ),
                "quality": (list(QUALITY_PRESETS.keys()), {"default": "balanced"}),
                "grain_mode": (list(GRAIN_MODES), {"default": "dye_clouds"}),
                "grain_radius": (
                    "FLOAT",
                    {
                        "default": 0.11,
                        "min": 0.01,
                        "max": 1.50,
                        "step": 0.01,
                        "tooltip": "Mean grain radius at 1920px reference width (scaled by film_format).",
                    },
                ),
                "grain_strength": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.02,
                        "tooltip": "Blend strength of stochastic film grain.",
                    },
                ),
                "grain_dev": (
                    "FLOAT",
                    {
                        "default": 0.22,
                        "min": 0.0,
                        "max": 0.60,
                        "step": 0.01,
                        "tooltip": "Log-normal grain size dispersion (ChickenDream dev). 0 disables size variation for max speed.",
                    },
                ),
                "sigma_filter": (
                    "FLOAT",
                    {
                        "default": 0.45,
                        "min": 0.0,
                        "max": 1.50,
                        "step": 0.01,
                        "tooltip": "Gaussian vision/scanner filter sigma in pixels (0 uses 1px box filter).",
                    },
                ),
                "color_correlation": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.02,
                        "tooltip": "Couples R/G/B dye clouds toward luminance grain (0 = pure chromatic, 1 = pure luminance).",
                    },
                ),
                "augment_radius_jitter": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 0.50,
                        "step": 0.01,
                        "tooltip": "Per-frame stochastic jitter of grain radius for temporal/data augmentation.",
                    },
                ),
                "temporal_seed": (["per_frame", "fixed"], {"default": "per_frame"}),
                "constant_planes": ("BOOLEAN", {"default": False}),
                "backend": (list(BACKENDS), {"default": "auto"}),
                # Section 2: Halation & Gate
                "enable_halation_gate": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "Halation & Gate: ON",
                        "label_off": "Halation & Gate: OFF",
                        "tooltip": "Enable or disable halation, bloom, pre-MTF optics, gate weave, and scanner acutance.",
                    },
                ),
                "halation_strength": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.02,
                        "tooltip": "Intensity of red-orange emulsion backscatter around bright highlights.",
                    },
                ),
                "halation_radius": (
                    "FLOAT",
                    {"default": 28.0, "min": 2.0, "max": 120.0, "step": 1.0},
                ),
                "halation_threshold": (
                    "FLOAT",
                    {"default": 0.55, "min": 0.05, "max": 1.50, "step": 0.02},
                ),
                "bloom_strength": (
                    "FLOAT",
                    {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.02},
                ),
                "highlight_expansion": (
                    "FLOAT",
                    {
                        "default": 0.80,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.05,
                        "tooltip": "Reversible highlight recovery above knee=0.75 for realistic sRGB halation.",
                    },
                ),
                "pre_mtf_blur": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.0,
                        "max": 1.50,
                        "step": 0.02,
                        "tooltip": "Pre-grain optical MTF softening to remove digital/AI oversharpening.",
                    },
                ),
                "gate_weave": (
                    "FLOAT",
                    {
                        "default": 0.15,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.02,
                        "tooltip": "Temporally smoothed sub-pixel film gate weave amplitude in pixels.",
                    },
                ),
                "scanner_acutance": (
                    "FLOAT",
                    {
                        "default": 0.15,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.02,
                        "tooltip": "Post-grain optical scanner micro-contrast.",
                    },
                ),
                # Section 3: Film Color
                "enable_film_color": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "Film Color: ON",
                        "label_off": "Film Color: OFF",
                        "tooltip": "Enable or disable film stock colorimetry, subtractive saturation, tone curve, and dithering.",
                    },
                ),
                "film_stock": (list(FILM_STOCK_PRESETS.keys()), {"default": "Kodak Vision3 500T"}),
                "color_strength": (
                    "FLOAT",
                    {
                        "default": 0.65,
                        "min": 0.0,
                        "max": 1.5,
                        "step": 0.02,
                        "tooltip": "Intensity of sRGB-safe film stock colorimetry and subtractive saturation.",
                    },
                ),
                "warmth": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.02}),
                "subtractive_sat_offset": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.8, "step": 0.02}),
                "shadow_toe_offset": ("FLOAT", {"default": 0.0, "min": -0.3, "max": 0.5, "step": 0.02}),
                "black_lift_offset": ("FLOAT", {"default": 0.0, "min": -0.02, "max": 0.05, "step": 0.002}),
                "dither": (list(DITHER_MODES), {"default": "8-bit"}),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    def emulate_film(
        self,
        images: torch.Tensor,
        film_format: str = "35mm 4-Perf",
        seed: int = 12345,
        input_space: str = "sRGB",
        chunk_size: int = 8,
        enable_grain: bool = True,
        quality: str = "balanced",
        grain_mode: str = "dye_clouds",
        grain_radius: float = 0.11,
        grain_strength: float = 0.85,
        grain_dev: float = 0.22,
        sigma_filter: float = 0.45,
        color_correlation: float = 0.35,
        augment_radius_jitter: float = 0.0,
        temporal_seed: str = "per_frame",
        constant_planes: bool = False,
        backend: str = "auto",
        enable_halation_gate: bool = True,
        halation_strength: float = 0.35,
        halation_radius: float = 28.0,
        halation_threshold: float = 0.55,
        bloom_strength: float = 0.10,
        highlight_expansion: float = 0.80,
        pre_mtf_blur: float = 0.25,
        gate_weave: float = 0.15,
        scanner_acutance: float = 0.15,
        enable_film_color: bool = True,
        film_stock: str = "Kodak Vision3 500T",
        color_strength: float = 0.65,
        warmth: float = 0.0,
        subtractive_sat_offset: float = 0.0,
        shadow_toe_offset: float = 0.0,
        black_lift_offset: float = 0.0,
        dither: str = "8-bit",
        mask: torch.Tensor | None = None,
    ):
        progress_cb = make_progress_callback(images.shape[0])
        out = run_film_pipeline_streaming(
            images,
            mask=mask,
            enable_grain=enable_grain,
            enable_halation_gate=enable_halation_gate,
            enable_film_color=enable_film_color,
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
            chunk_size=chunk_size,
            backend=backend,
            progress_callback=progress_cb,
        )
        return save_temp_preview_and_return(out)
