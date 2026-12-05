"""All-in-One ComfyUI studio node for physically-based sRGB cinema film emulation."""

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
    """All-in-one sRGB cinema film emulation combining Newson/ChickenDream grain, halation, and dye color."""

    CATEGORY = "image/film"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "emulate_film"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "film_stock": (list(FILM_STOCK_PRESETS.keys()), {"default": "Kodak Vision3 500T"}),
                "film_format": (list(FILM_FORMATS.keys()), {"default": "35mm 4-Perf"}),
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
                "halation_strength": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.02,
                        "tooltip": "Intensity of red-orange emulsion backscatter around bright highlights.",
                    },
                ),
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
                "seed": ("INT", {"default": 12345, "min": 0, "max": 0x7FFFFFFF}),
                "backend": (list(BACKENDS), {"default": "auto"}),
            },
            "optional": {
                "mask": ("MASK",),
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
                "halation_radius": (
                    "FLOAT",
                    {"default": 24.0, "min": 2.0, "max": 120.0, "step": 1.0},
                ),
                "halation_threshold": (
                    "FLOAT",
                    {"default": 0.85, "min": 0.30, "max": 1.50, "step": 0.02},
                ),
                "bloom_strength": (
                    "FLOAT",
                    {"default": 0.08, "min": 0.0, "max": 1.0, "step": 0.02},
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
                "dither": (list(DITHER_MODES), {"default": "8-bit"}),
                "temporal_seed": (["per_frame", "fixed"], {"default": "per_frame"}),
                "chunk_size": ("INT", {"default": 8, "min": 1, "max": 32}),
                "input_space": (list(INPUT_COLOR_SPACES), {"default": "sRGB"}),
            },
        }

    def emulate_film(
        self,
        images: torch.Tensor,
        film_stock: str = "Kodak Vision3 500T",
        film_format: str = "35mm 4-Perf",
        quality: str = "balanced",
        grain_mode: str = "dye_clouds",
        grain_radius: float = 0.11,
        grain_strength: float = 0.85,
        halation_strength: float = 0.25,
        color_strength: float = 0.65,
        seed: int = 12345,
        backend: str = "auto",
        mask: torch.Tensor | None = None,
        grain_dev: float = 0.22,
        sigma_filter: float = 0.45,
        color_correlation: float = 0.35,
        highlight_expansion: float = 0.80,
        halation_radius: float = 24.0,
        halation_threshold: float = 0.85,
        bloom_strength: float = 0.08,
        pre_mtf_blur: float = 0.25,
        gate_weave: float = 0.15,
        scanner_acutance: float = 0.15,
        dither: str = "8-bit",
        temporal_seed: str = "per_frame",
        chunk_size: int = 8,
        input_space: str = "sRGB",
    ):
        progress_cb = make_progress_callback(images.shape[0])
        out = run_film_pipeline_streaming(
            images,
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
            progress_callback=progress_cb,
        )
        return save_temp_preview_and_return(out)
