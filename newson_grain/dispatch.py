"""Multi-backend GPU/CPU dispatcher (CUDA C++ -> Triton -> PyTorch) & streaming video pipeline."""

from __future__ import annotations

import logging
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from .color_srgb import (
    apply_film_stock_color,
    apply_tpdf_dither,
    compress_highlights,
    expand_highlights,
    from_linear,
    to_linear,
)
from .grain_reference import compute_cell_size, newson_grain_forward_pytorch
from .grain_triton import HAS_TRITON, newson_grain_forward_triton
from .optics import (
    apply_gate_weave,
    apply_halation_and_bloom,
    apply_pre_mtf,
    apply_scanner_acutance,
)
from .presets import (
    FILM_STOCK_PRESETS,
    QUALITY_PRESETS,
    FilmStockPreset,
    build_qmc_offset_table,
    compute_lognormal_params,
    resolve_grain_radius,
)

logger = logging.getLogger("ComfyUI-NewsonGrain")

BACKENDS = ("auto", "cuda", "triton", "pytorch")
_CUDA_EXT_ATTEMPTED = False
_CUDA_EXT_MODULE: Any = None
_LOGGED_BACKEND: Optional[str] = None


def _package_root() -> Path:
    return Path(__file__).resolve().parent


def _load_cuda_extension() -> Any:
    """Lazily JIT-compile native CUDA C++ extension for active GPU arch (sm_86/sm_89/sm_120)."""
    global _CUDA_EXT_ATTEMPTED, _CUDA_EXT_MODULE
    if _CUDA_EXT_ATTEMPTED:
        return _CUDA_EXT_MODULE
    _CUDA_EXT_ATTEMPTED = True

    if not torch.cuda.is_available():
        return None

    csrc_dir = _package_root() / "csrc"
    cu_file = csrc_dir / "newson_grain_cuda.cu"
    cpp_file = csrc_dir / "bindings.cpp"
    if not cu_file.exists() or not cpp_file.exists():
        return None

    try:
        from torch.utils.cpp_extension import load

        major, minor = torch.cuda.get_device_capability()
        cuda_ver = (torch.version.cuda or "unknown").replace(".", "")
        pt_ver = torch.__version__.split("+")[0]
        build_dir = (
            _package_root().parent
            / ".build_cache"
            / f"cu{cuda_ver}_sm{major}{minor}_pt{pt_ver}"
        )
        build_dir.mkdir(parents=True, exist_ok=True)

        arch_flag = f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
        ptx_flag = f"-gencode=arch=compute_{major}{minor},code=compute_{major}{minor}"
        nvcc_flags = [
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            arch_flag,
            ptx_flag,
        ]
        cxx_flags = ["/O2", "/std:c++17"] if os.name == "nt" else ["-O3", "-std=c++17"]

        _CUDA_EXT_MODULE = load(
            name="newson_grain_cuda_ext",
            sources=[str(cpp_file), str(cu_file)],
            extra_cflags=cxx_flags,
            extra_cuda_cflags=nvcc_flags,
            build_directory=str(build_dir),
            verbose=False,
        )
        logger.info(
            "Compiled native CUDA extension for sm_%d%d (CUDA %s).",
            major,
            minor,
            torch.version.cuda,
        )
    except Exception as exc:
        logger.warning(
            "Native CUDA extension compilation unavailable (%s). Falling back to Triton/PyTorch.",
            exc,
        )
        _CUDA_EXT_MODULE = None

    return _CUDA_EXT_MODULE


@lru_cache(maxsize=1)
def get_available_backends() -> Dict[str, bool]:
    cuda_ok = False
    triton_ok = False
    if torch.cuda.is_available():
        triton_ok = bool(HAS_TRITON)
        cuda_ok = _load_cuda_extension() is not None
    return {
        "cuda": cuda_ok,
        "triton": triton_ok,
        "pytorch": True,
    }


def _select_backend(requested: str, device: torch.device) -> str:
    global _LOGGED_BACKEND
    req = (requested or "auto").lower()

    if device.type != "cuda":
        chosen = "pytorch"
    elif req == "cuda":
        chosen = "cuda" if _load_cuda_extension() is not None else ("triton" if HAS_TRITON else "pytorch")
    elif req == "triton":
        chosen = "triton" if HAS_TRITON else "pytorch"
    elif req == "pytorch":
        chosen = "pytorch"
    else:
        # Auto dispatch order: CUDA C++ -> Triton -> PyTorch
        if _load_cuda_extension() is not None:
            chosen = "cuda"
        elif HAS_TRITON:
            chosen = "triton"
        else:
            chosen = "pytorch"

    if _LOGGED_BACKEND != chosen:
        logger.info("NewsonGrain using backend=%s on device=%s", chosen, device)
        _LOGGED_BACKEND = chosen
    return chosen


def _run_grain_plane_kernel(
    u_bchw: torch.Tensor,
    rad: float,
    dev: float,
    sigma_filter: float,
    n_samples: int,
    seed: int,
    frame_offset: int,
    constant_frame: bool,
    constant_planes: bool,
    backend: str,
) -> torch.Tensor:
    rad = max(float(rad), 0.005)
    dev = max(float(dev), 0.0)
    sigma_filter = max(float(sigma_filter), 0.0)

    mu_ln, sigma_ln, r_max, e_r2 = compute_lognormal_params(rad, dev)
    delta, _ = compute_cell_size(r_max)
    inv_pi_er2 = 1.0 / (math.pi * e_r2)

    qmc_offsets = build_qmc_offset_table(
        n_samples=n_samples,
        sigma_filter=sigma_filter,
        n_variants=64,
        device=u_bchw.device,
    )

    chosen = _select_backend(backend, u_bchw.device)

    if chosen == "cuda" and u_bchw.is_cuda:
        ext = _load_cuda_extension()
        if ext is not None:
            return ext.newson_grain_forward_cuda(
                u_bchw,
                qmc_offsets,
                rad,
                dev,
                sigma_filter,
                delta,
                mu_ln,
                sigma_ln,
                r_max,
                inv_pi_er2,
                int(seed),
                int(frame_offset),
                bool(constant_frame),
                bool(constant_planes),
            )

    if chosen == "triton" and u_bchw.is_cuda and HAS_TRITON:
        return newson_grain_forward_triton(
            u_bchw,
            qmc_offsets,
            rad,
            dev,
            sigma_filter,
            delta,
            mu_ln,
            sigma_ln,
            r_max,
            inv_pi_er2,
            int(seed),
            int(frame_offset),
            bool(constant_frame),
            bool(constant_planes),
        )

    return newson_grain_forward_pytorch(
        u_bchw,
        qmc_offsets,
        rad,
        dev,
        sigma_filter,
        delta,
        mu_ln,
        sigma_ln,
        r_max,
        inv_pi_er2,
        int(seed),
        int(frame_offset),
        bool(constant_frame),
        bool(constant_planes),
    )


def render_stochastic_grain(
    linear_bchw: torch.Tensor,
    grain_radius: float = 0.11,
    grain_dev: float = 0.22,
    sigma_filter: float = 0.45,
    quality: str = "balanced",
    grain_mode: str = "dye_clouds",
    grain_strength: float = 1.0,
    color_correlation: float = 0.35,
    dye_channel_mult: Tuple[float, float, float] = (1.0, 0.85, 1.20),
    film_format: str = "35mm 4-Perf",
    seed: int = 12345,
    frame_offset: int = 0,
    constant_frame: bool = False,
    constant_planes: bool = False,
    backend: str = "auto",
    reference_frame_width: Optional[int] = None,
) -> torch.Tensor:
    """Apply stochastic Newson/ChickenDream film grain in linear light [B, C, H, W]."""
    strength = min(max(float(grain_strength), 0.0), 1.0)
    if strength <= 1e-6:
        return linear_bchw

    b, c, h, w = linear_bchw.shape
    q_preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["balanced"])
    eff_sigma = (
        q_preset.filter_override
        if q_preset.filter_override is not None
        else float(sigma_filter)
    )
    ref_w = int(reference_frame_width) if reference_frame_width is not None else w
    eff_rad = resolve_grain_radius(grain_radius, film_format, ref_w)

    # Preserve HDR specular energy above 1.0 while running Boolean coverage on [0, 1]
    u_base = linear_bchw.clamp(0.0, 1.0)
    specular_excess = (linear_bchw - 1.0).clamp(min=0.0)

    def _run_luminance() -> torch.Tensor:
        if c == 1:
            luma = u_base
        else:
            luma = (
                0.2126 * u_base[:, 0:1]
                + 0.7152 * u_base[:, 1:2]
                + 0.0722 * u_base[:, 2:3]
            ).clamp(0.0, 1.0)

        luma_g = _run_grain_plane_kernel(
            luma,
            rad=eff_rad,
            dev=grain_dev,
            sigma_filter=eff_sigma,
            n_samples=q_preset.n_samples,
            seed=seed,
            frame_offset=frame_offset,
            constant_frame=constant_frame,
            constant_planes=True,
            backend=backend,
        )
        if c == 1:
            return luma_g
        ratio = torch.where(luma > 1e-4, luma_g / luma.clamp(min=1e-4), torch.ones_like(luma))
        return torch.where(luma > 1e-4, (u_base * ratio).clamp(min=0.0), luma_g.expand_as(u_base))

    def _run_dye_clouds() -> torch.Tensor:
        if c != 3:
            return _run_grain_plane_kernel(
                u_base,
                rad=eff_rad,
                dev=grain_dev,
                sigma_filter=eff_sigma,
                n_samples=q_preset.n_samples,
                seed=seed,
                frame_offset=frame_offset,
                constant_frame=constant_frame,
                constant_planes=constant_planes,
                backend=backend,
            )

        # Run each channel with its physical crystal scale if multipliers differ
        m0, m1, m2 = dye_channel_mult
        if abs(m0 - m1) < 1e-4 and abs(m1 - m2) < 1e-4:
            return _run_grain_plane_kernel(
                u_base,
                rad=eff_rad * m0,
                dev=grain_dev,
                sigma_filter=eff_sigma,
                n_samples=q_preset.n_samples,
                seed=seed,
                frame_offset=frame_offset,
                constant_frame=constant_frame,
                constant_planes=constant_planes,
                backend=backend,
            )

        planes = []
        for ci, mult in enumerate(dye_channel_mult):
            p_seed = seed if constant_planes else (seed ^ (ci * 0x45D9F3B))
            g_c = _run_grain_plane_kernel(
                u_base[:, ci : ci + 1],
                rad=eff_rad * float(mult),
                dev=grain_dev,
                sigma_filter=eff_sigma * (1.0 + 0.08 * float(mult)),
                n_samples=q_preset.n_samples,
                seed=p_seed,
                frame_offset=frame_offset,
                constant_frame=constant_frame,
                constant_planes=True,
                backend=backend,
            )
            planes.append(g_c)
        return torch.cat(planes, dim=1)

    if grain_mode == "luminance" or c == 1:
        grained_base = _run_luminance()
    elif grain_mode == "rgb":
        grained_base = _run_grain_plane_kernel(
            u_base,
            rad=eff_rad,
            dev=grain_dev,
            sigma_filter=eff_sigma,
            n_samples=q_preset.n_samples,
            seed=seed,
            frame_offset=frame_offset,
            constant_frame=constant_frame,
            constant_planes=constant_planes,
            backend=backend,
        )
    else:
        # dye_clouds: variance-preserving blend between independent CMY dye clouds & luminance grain
        corr = min(max(float(color_correlation), 0.0), 1.0)
        if corr >= 0.999:
            grained_base = _run_luminance()
        elif corr <= 0.001:
            grained_base = _run_dye_clouds()
        else:
            g_rgb = _run_dye_clouds()
            g_lum = _run_luminance()
            w_lum = corr
            w_rgb = math.sqrt(max(0.0, 1.0 - corr * corr))
            grained_base = (u_base + w_rgb * (g_rgb - u_base) + w_lum * (g_lum - u_base)).clamp(0.0, 1.0)

    grained_full = grained_base + specular_excess
    if strength < 1.0 - 1e-6:
        return linear_bchw + strength * (grained_full - linear_bchw)
    return grained_full


def _get_compute_device(input_device: torch.device) -> torch.device:
    if input_device.type == "cuda":
        return input_device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if input_device.type == "mps":
        return input_device
    return input_device


def run_film_pipeline_streaming(
    images_bhwc: torch.Tensor,
    *,
    mask: Optional[torch.Tensor] = None,
    enable_grain: bool = True,
    enable_halation_gate: bool = True,
    enable_film_color: bool = True,
    film_stock: str = "Kodak Vision3 500T",
    film_format: str = "35mm 4-Perf",
    quality: str = "balanced",
    grain_mode: str = "dye_clouds",
    grain_radius: float = 0.11,
    grain_dev: float = 0.22,
    sigma_filter: float = 0.45,
    grain_strength: float = 0.85,
    color_correlation: float = 0.35,
    highlight_expansion: float = 0.80,
    halation_strength: float = 0.35,
    halation_radius: float = 28.0,
    halation_threshold: float = 0.55,
    bloom_strength: float = 0.10,
    pre_mtf_blur: float = 0.25,
    gate_weave: float = 0.15,
    color_strength: float = 0.65,
    warmth: float = 0.0,
    subtractive_sat_offset: float = 0.0,
    shadow_toe_offset: float = 0.0,
    black_lift_offset: float = 0.0,
    scanner_acutance: float = 0.15,
    dither: str = "8-bit",
    seed: int = 12345,
    temporal_seed: str = "per_frame",
    constant_planes: bool = False,
    augment_radius_jitter: float = 0.0,
    input_space: str = "sRGB",
    chunk_size: int = 8,
    backend: str = "auto",
    progress_callback: Optional[Callable[[int, int], None]] = None,
    reference_frame_width: Optional[int] = None,
) -> torch.Tensor:
    """Execute the full sRGB-ready cinema film emulation pipeline in VRAM-safe chunks."""
    if images_bhwc.dim() != 4:
        raise ValueError(f"Expected BHWC image tensor, got shape {tuple(images_bhwc.shape)}")

    b, h, w, c = images_bhwc.shape
    if c not in (3, 4):
        raise ValueError(f"Expected 3 (RGB) or 4 (RGBA) channels, got {c}")

    orig_device = images_bhwc.device
    orig_dtype = images_bhwc.dtype
    compute_device = _get_compute_device(orig_device)

    stock: FilmStockPreset = FILM_STOCK_PRESETS.get(
        film_stock, FILM_STOCK_PRESETS["Clean (Grain Only)"]
    )
    eff_grain_mode = "luminance" if (enable_film_color and stock.bw) else grain_mode
    eff_dye_mult = stock.dye_channel_mult if enable_film_color else (1.0, 1.0, 1.0)
    eff_halation_tint = stock.halation_tint if enable_film_color else (1.0, 0.25, 0.04)
    eff_hi_exp = highlight_expansion if enable_halation_gate else 0.0
    constant_frame = temporal_seed == "fixed"

    # Cap chunk size automatically for large frames (4K+) to keep VRAM usage low
    pixels_per_frame = h * w
    safe_chunk = max(1, int(chunk_size))
    if enable_grain and augment_radius_jitter > 1e-5:
        safe_chunk = 1
    elif pixels_per_frame > 2_500_000:
        safe_chunk = min(safe_chunk, 2)
    elif pixels_per_frame > 1_000_000:
        safe_chunk = min(safe_chunk, 4)

    out_chunks = []

    with torch.inference_mode():
        for start in range(0, b, safe_chunk):
            end = min(b, start + safe_chunk)
            chunk = images_bhwc[start:end].to(device=compute_device, dtype=torch.float32)

            alpha = None
            if c == 4:
                alpha = chunk[..., 3:4]
                chunk_rgb = chunk[..., :3]
            else:
                chunk_rgb = chunk

            if not enable_grain and not enable_halation_gate and not enable_film_color:
                processed_rgb = chunk_rgb
            else:
                # Convert BHWC -> BCHW
                x = chunk_rgb.permute(0, 3, 1, 2).contiguous()

                # Stage 1: Exact Transfer Decode + Inverse Highlight Recovery
                x = to_linear(x, input_space)
                if eff_hi_exp > 1e-6:
                    x = expand_highlights(x, eff_hi_exp)

                # Stage 2 & 3: Gate Weave, MTF Pre-Softening & Dual-Exponential Halation / Bloom
                if enable_halation_gate:
                    x = apply_gate_weave(x, gate_weave, seed=seed, frame_offset=start)
                    x = apply_pre_mtf(x, pre_mtf_blur)
                    x = apply_halation_and_bloom(
                        x,
                        halation_strength=halation_strength,
                        halation_radius=halation_radius,
                        halation_threshold=halation_threshold,
                        halation_tint=eff_halation_tint,
                        bloom_strength=bloom_strength,
                    )

                # Stage 4: sRGB-Safe Film Stock Colorimetry
                if enable_film_color:
                    sub_sat = max(-0.5, stock.subtractive_sat + float(subtractive_sat_offset))
                    toe = max(0.0, stock.shadow_toe + float(shadow_toe_offset))
                    lift = max(0.0, stock.black_lift + float(black_lift_offset))
                    x = apply_film_stock_color(
                        x,
                        stock,
                        color_strength=color_strength,
                        subtractive_sat_override=sub_sat,
                        black_lift_override=lift,
                        shadow_toe_override=toe,
                        warmth=float(warmth),
                    )

                # Stage 5: Stochastic Newson / ChickenDream Film Grain
                if enable_grain:
                    eff_radius = grain_radius
                    if augment_radius_jitter > 1e-5:
                        gen = torch.Generator(device="cpu")
                        gen.manual_seed((int(seed) + start) & 0x7FFFFFFF)
                        j_val = (torch.rand((1,), generator=gen).item() * 2.0 - 1.0) * float(augment_radius_jitter)
                        eff_radius = max(0.005, float(grain_radius) * (1.0 + j_val))

                    x = render_stochastic_grain(
                        x,
                        grain_radius=eff_radius,
                        grain_dev=grain_dev,
                        sigma_filter=sigma_filter,
                        quality=quality,
                        grain_mode=eff_grain_mode,
                        grain_strength=grain_strength,
                        color_correlation=color_correlation,
                        dye_channel_mult=eff_dye_mult,
                        film_format=film_format,
                        seed=seed,
                        frame_offset=start,
                        constant_frame=constant_frame,
                        constant_planes=constant_planes,
                        backend=backend,
                        reference_frame_width=reference_frame_width,
                    )

                # Stage 6: Scanner PSF Acutance, Re-Tonemap, Display Transfer, TPDF Dither
                if enable_halation_gate:
                    x = apply_scanner_acutance(x, scanner_acutance)
                if eff_hi_exp > 1e-6:
                    x = compress_highlights(x, eff_hi_exp)
                x = from_linear(x, input_space)
                if enable_film_color:
                    x = apply_tpdf_dither(x, mode=dither, seed=seed, frame_offset=start)

                # Back to BHWC
                processed_rgb = x.permute(0, 2, 3, 1).contiguous()

            # Optional MASK blending (1.0 = full effect, 0.0 = original)
            if mask is not None:
                m_chunk = mask[start:end] if mask.shape[0] == b else mask[0:1].expand(end - start, -1, -1)
                if m_chunk.dim() == 3:
                    m_chunk = m_chunk.unsqueeze(-1)
                elif m_chunk.dim() == 2:
                    m_chunk = m_chunk.unsqueeze(0).unsqueeze(-1)
                m_chunk = m_chunk.to(device=compute_device, dtype=torch.float32).clamp(0.0, 1.0)
                if m_chunk.shape[1] != h or m_chunk.shape[2] != w:
                    m_chunk = torch.nn.functional.interpolate(
                        m_chunk.permute(0, 3, 1, 2),
                        size=(h, w),
                        mode="bilinear",
                        align_corners=False,
                    ).permute(0, 2, 3, 1)
                processed_rgb = chunk_rgb + m_chunk * (processed_rgb - chunk_rgb)

            if alpha is not None:
                processed = torch.cat([processed_rgb, alpha], dim=-1)
            else:
                processed = processed_rgb

            out_chunks.append(processed.clamp(0.0, 1.0).to(device=orig_device, dtype=orig_dtype))

            if progress_callback is not None:
                progress_callback(end, b)

    return torch.cat(out_chunks, dim=0)
