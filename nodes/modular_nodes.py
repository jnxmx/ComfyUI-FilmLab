"""Modular ComfyUI nodes: standalone Grain, Halation & Gate Weave, and sRGB Film Color."""

from __future__ import annotations

import torch

if __package__ and "." in __package__:
    from ..newson_grain.color_srgb import (
        DITHER_MODES,
        INPUT_COLOR_SPACES,
        apply_film_stock_color,
        apply_tpdf_dither,
        compress_highlights,
        expand_highlights,
        from_linear,
        to_linear,
    )
    from ..newson_grain.dispatch import BACKENDS, render_stochastic_grain
    from ..newson_grain.optics import apply_gate_weave, apply_halation_and_bloom, apply_pre_mtf
    from ..newson_grain.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from ._common import (
        make_progress_callback,
        resolve_compute_device,
        save_temp_preview_and_return,
    )
else:
    from newson_grain.color_srgb import (
        DITHER_MODES,
        INPUT_COLOR_SPACES,
        apply_film_stock_color,
        apply_tpdf_dither,
        compress_highlights,
        expand_highlights,
        from_linear,
        to_linear,
    )
    from newson_grain.dispatch import BACKENDS, render_stochastic_grain
    from newson_grain.optics import apply_gate_weave, apply_halation_and_bloom, apply_pre_mtf
    from newson_grain.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from nodes._common import (
        make_progress_callback,
        resolve_compute_device,
        save_temp_preview_and_return,
    )


def process_grain_tensor(
    images: torch.Tensor,
    *,
    film_format: str = "35mm 4-Perf",
    quality: str = "balanced",
    grain_mode: str = "dye_clouds",
    grain_radius: float = 0.11,
    grain_dev: float = 0.22,
    sigma_filter: float = 0.45,
    grain_strength: float = 1.0,
    seed: int = 12345,
    backend: str = "auto",
    color_correlation: float = 0.35,
    temporal_seed: str = "per_frame",
    constant_planes: bool = False,
    augment_radius_jitter: float = 0.0,
    input_space: str = "sRGB",
    chunk_size: int = 8,
    reference_frame_width: int | None = None,
) -> torch.Tensor:
    if grain_strength <= 1e-6:
        return images

    b, _, _, c = images.shape
    orig_device = images.device
    orig_dtype = images.dtype
    compute_device = resolve_compute_device(orig_device)
    safe_chunk = 1 if augment_radius_jitter > 1e-5 else max(1, int(chunk_size))
    constant_frame = temporal_seed == "fixed"
    pbar = make_progress_callback(b)

    out_chunks = []
    with torch.inference_mode():
        for start in range(0, b, safe_chunk):
            end = min(b, start + safe_chunk)
            chunk = images[start:end].to(device=compute_device, dtype=torch.float32)
            alpha = chunk[..., 3:4] if c == 4 else None
            rgb = chunk[..., :3]
            x = to_linear(rgb.permute(0, 3, 1, 2).contiguous(), input_space)

            eff_rad = grain_radius
            if augment_radius_jitter > 1e-5:
                gen = torch.Generator(device="cpu")
                gen.manual_seed((int(seed) + start) & 0x7FFFFFFF)
                j = (torch.rand((1,), generator=gen).item() * 2.0 - 1.0) * float(augment_radius_jitter)
                eff_rad = max(0.005, float(grain_radius) * (1.0 + j))

            x = render_stochastic_grain(
                x,
                grain_radius=eff_rad,
                grain_dev=grain_dev,
                sigma_filter=sigma_filter,
                quality=quality,
                grain_mode=grain_mode,
                grain_strength=grain_strength,
                color_correlation=color_correlation,
                film_format=film_format,
                seed=seed,
                frame_offset=start,
                constant_frame=constant_frame,
                constant_planes=constant_planes,
                backend=backend,
                reference_frame_width=reference_frame_width,
            )

            rgb_out = from_linear(x, input_space).permute(0, 2, 3, 1).contiguous()
            res = torch.cat([rgb_out, alpha], dim=-1) if alpha is not None else rgb_out
            out_chunks.append(res.clamp(0.0, 1.0).to(device=orig_device, dtype=orig_dtype))
            if pbar is not None:
                pbar(end, b)

    return torch.cat(out_chunks, dim=0)


def process_halation_weave_tensor(
    images: torch.Tensor,
    *,
    halation_strength: float = 0.30,
    halation_radius: float = 24.0,
    halation_threshold: float = 0.85,
    bloom_strength: float = 0.08,
    pre_mtf_blur: float = 0.25,
    gate_weave: float = 0.15,
    seed: int = 12345,
    highlight_expansion: float = 0.80,
    halation_red: float = 1.0,
    halation_green: float = 0.25,
    halation_blue: float = 0.04,
    input_space: str = "sRGB",
    chunk_size: int = 8,
) -> torch.Tensor:
    b, _, _, c = images.shape
    orig_device = images.device
    orig_dtype = images.dtype
    compute_device = resolve_compute_device(orig_device)
    safe_chunk = max(1, int(chunk_size))
    pbar = make_progress_callback(b)

    out_chunks = []
    with torch.inference_mode():
        for start in range(0, b, safe_chunk):
            end = min(b, start + safe_chunk)
            chunk = images[start:end].to(device=compute_device, dtype=torch.float32)
            alpha = chunk[..., 3:4] if c == 4 else None
            rgb = chunk[..., :3]

            x = to_linear(rgb.permute(0, 3, 1, 2).contiguous(), input_space)
            x = expand_highlights(x, highlight_expansion)
            x = apply_gate_weave(x, gate_weave, seed=seed, frame_offset=start)
            x = apply_pre_mtf(x, pre_mtf_blur)
            x = apply_halation_and_bloom(
                x,
                halation_strength=halation_strength,
                halation_radius=halation_radius,
                halation_threshold=halation_threshold,
                halation_tint=(halation_red, halation_green, halation_blue),
                bloom_strength=bloom_strength,
            )
            x = compress_highlights(x, highlight_expansion)
            rgb_out = from_linear(x, input_space).permute(0, 2, 3, 1).contiguous()
            res = torch.cat([rgb_out, alpha], dim=-1) if alpha is not None else rgb_out
            out_chunks.append(res.clamp(0.0, 1.0).to(device=orig_device, dtype=orig_dtype))
            if pbar is not None:
                pbar(end, b)

    return torch.cat(out_chunks, dim=0)


def process_color_srgb_tensor(
    images: torch.Tensor,
    *,
    film_stock: str = "Kodak Vision3 500T",
    color_strength: float = 0.75,
    dither: str = "8-bit",
    seed: int = 12345,
    subtractive_sat_offset: float = 0.0,
    shadow_toe_offset: float = 0.0,
    black_lift_offset: float = 0.0,
    warmth: float = 0.0,
    input_space: str = "sRGB",
    chunk_size: int = 8,
) -> torch.Tensor:
    b, _, _, c = images.shape
    orig_device = images.device
    orig_dtype = images.dtype
    compute_device = resolve_compute_device(orig_device)
    safe_chunk = max(1, int(chunk_size))
    stock = FILM_STOCK_PRESETS.get(film_stock, FILM_STOCK_PRESETS["Clean (Grain Only)"])
    pbar = make_progress_callback(b)

    sub_sat = max(-0.5, stock.subtractive_sat + float(subtractive_sat_offset))
    toe = max(0.0, stock.shadow_toe + float(shadow_toe_offset))
    lift = max(0.0, stock.black_lift + float(black_lift_offset))

    out_chunks = []
    with torch.inference_mode():
        for start in range(0, b, safe_chunk):
            end = min(b, start + safe_chunk)
            chunk = images[start:end].to(device=compute_device, dtype=torch.float32)
            alpha = chunk[..., 3:4] if c == 4 else None
            rgb = chunk[..., :3]

            x = to_linear(rgb.permute(0, 3, 1, 2).contiguous(), input_space)
            x = apply_film_stock_color(
                x,
                stock,
                color_strength=color_strength,
                subtractive_sat_override=sub_sat,
                black_lift_override=lift,
                shadow_toe_override=toe,
                warmth=warmth,
            )
            x = from_linear(x, input_space)
            x = apply_tpdf_dither(x, mode=dither, seed=seed, frame_offset=start)
            rgb_out = x.permute(0, 2, 3, 1).contiguous()
            res = torch.cat([rgb_out, alpha], dim=-1) if alpha is not None else rgb_out
            out_chunks.append(res.clamp(0.0, 1.0).to(device=orig_device, dtype=orig_dtype))
            if pbar is not None:
                pbar(end, b)

    return torch.cat(out_chunks, dim=0)


class NewsonGrain:
    """Pure Newson/ChickenDream/Silvergrain stochastic grain node."""

    CATEGORY = "image/film"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply_grain"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "film_format": (list(FILM_FORMATS.keys()), {"default": "35mm 4-Perf"}),
                "quality": (list(QUALITY_PRESETS.keys()), {"default": "balanced"}),
                "grain_mode": (list(GRAIN_MODES), {"default": "dye_clouds"}),
                "grain_radius": ("FLOAT", {"default": 0.11, "min": 0.005, "max": 2.0, "step": 0.005}),
                "grain_dev": ("FLOAT", {"default": 0.22, "min": 0.0, "max": 0.60, "step": 0.01}),
                "sigma_filter": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 1.50, "step": 0.01}),
                "grain_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.02}),
                "seed": ("INT", {"default": 12345, "min": 0, "max": 0x7FFFFFFF}),
                "backend": (list(BACKENDS), {"default": "auto"}),
            },
            "optional": {
                "color_correlation": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.02}),
                "temporal_seed": (["per_frame", "fixed"], {"default": "per_frame"}),
                "constant_planes": ("BOOLEAN", {"default": False}),
                "augment_radius_jitter": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 0.50,
                        "step": 0.02,
                        "tooltip": "Randomize radius per frame by +-fraction (Silvergrain-style dataset augmentation).",
                    },
                ),
                "input_space": (list(INPUT_COLOR_SPACES), {"default": "sRGB"}),
                "chunk_size": ("INT", {"default": 8, "min": 1, "max": 32}),
            },
        }

    def apply_grain(
        self,
        images: torch.Tensor,
        film_format: str = "35mm 4-Perf",
        quality: str = "balanced",
        grain_mode: str = "dye_clouds",
        grain_radius: float = 0.11,
        grain_dev: float = 0.22,
        sigma_filter: float = 0.45,
        grain_strength: float = 1.0,
        seed: int = 12345,
        backend: str = "auto",
        color_correlation: float = 0.35,
        temporal_seed: str = "per_frame",
        constant_planes: bool = False,
        augment_radius_jitter: float = 0.0,
        input_space: str = "sRGB",
        chunk_size: int = 8,
    ):
        out = process_grain_tensor(
            images,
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
        )
        return save_temp_preview_and_return(out)


class NewsonHalationWeave:
    """Standalone linear-light optical Halation, Bloom, MTF softening, and temporal Gate Weave."""

    CATEGORY = "image/film"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply_optics"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "halation_strength": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 2.0, "step": 0.02}),
                "halation_radius": ("FLOAT", {"default": 24.0, "min": 2.0, "max": 120.0, "step": 1.0}),
                "halation_threshold": ("FLOAT", {"default": 0.85, "min": 0.30, "max": 1.50, "step": 0.02}),
                "bloom_strength": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 1.0, "step": 0.02}),
                "pre_mtf_blur": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.50, "step": 0.02}),
                "gate_weave": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 2.0, "step": 0.02}),
                "seed": ("INT", {"default": 12345, "min": 0, "max": 0x7FFFFFFF}),
            },
            "optional": {
                "highlight_expansion": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 3.0, "step": 0.05}),
                "halation_red": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.02}),
                "halation_green": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.5, "step": 0.02}),
                "halation_blue": ("FLOAT", {"default": 0.04, "min": 0.0, "max": 1.5, "step": 0.02}),
                "input_space": (list(INPUT_COLOR_SPACES), {"default": "sRGB"}),
                "chunk_size": ("INT", {"default": 8, "min": 1, "max": 32}),
            },
        }

    def apply_optics(
        self,
        images: torch.Tensor,
        halation_strength: float = 0.30,
        halation_radius: float = 24.0,
        halation_threshold: float = 0.85,
        bloom_strength: float = 0.08,
        pre_mtf_blur: float = 0.25,
        gate_weave: float = 0.15,
        seed: int = 12345,
        highlight_expansion: float = 0.80,
        halation_red: float = 1.0,
        halation_green: float = 0.25,
        halation_blue: float = 0.04,
        input_space: str = "sRGB",
        chunk_size: int = 8,
    ):
        out = process_halation_weave_tensor(
            images,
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
        )
        return save_temp_preview_and_return(out)


class NewsonFilmColorSRGB:
    """Standalone sRGB-safe film stock color grading, Beer-Lambert subtractive saturation, and TPDF dither."""

    CATEGORY = "image/film"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply_color"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "film_stock": (list(FILM_STOCK_PRESETS.keys()), {"default": "Kodak Vision3 500T"}),
                "color_strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.5, "step": 0.02}),
                "dither": (list(DITHER_MODES), {"default": "8-bit"}),
                "seed": ("INT", {"default": 12345, "min": 0, "max": 0x7FFFFFFF}),
            },
            "optional": {
                "subtractive_sat_offset": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.8, "step": 0.02}),
                "shadow_toe_offset": ("FLOAT", {"default": 0.0, "min": -0.3, "max": 0.5, "step": 0.02}),
                "black_lift_offset": ("FLOAT", {"default": 0.0, "min": -0.02, "max": 0.05, "step": 0.002}),
                "warmth": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.02}),
                "input_space": (list(INPUT_COLOR_SPACES), {"default": "sRGB"}),
                "chunk_size": ("INT", {"default": 8, "min": 1, "max": 32}),
            },
        }

    def apply_color(
        self,
        images: torch.Tensor,
        film_stock: str = "Kodak Vision3 500T",
        color_strength: float = 0.75,
        dither: str = "8-bit",
        seed: int = 12345,
        subtractive_sat_offset: float = 0.0,
        shadow_toe_offset: float = 0.0,
        black_lift_offset: float = 0.0,
        warmth: float = 0.0,
        input_space: str = "sRGB",
        chunk_size: int = 8,
    ):
        out = process_color_srgb_tensor(
            images,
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
        )
        return save_temp_preview_and_return(out)
