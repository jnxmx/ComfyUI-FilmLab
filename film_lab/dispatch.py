"""Multi-backend GPU/CPU dispatcher (CUDA C++ -> Triton -> PyTorch) & streaming video pipeline."""

from __future__ import annotations

import logging
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .chemistry import apply_dir_couplers_and_adjacency, exposure_to_normalized_density
from .color_srgb import (
    _from_perceptual,
    _to_perceptual,
    apply_stock_hue_response,
    apply_stock_zonal_tint,
    apply_subtractive_saturation,
    apply_tpdf_dither,
    compress_highlights,
    compress_rgb_gamut,
    detect_input_color_space,
    expand_highlights,
    from_linear,
    is_scene_referred,
    is_unbounded_linear,
    to_linear,
    tone_map_extended_reinhard,
    tone_map_hdr_to_sdr,
)
from .grain_reference import compute_cell_size, film_lab_grain_forward_pytorch
from .grain_triton import HAS_TRITON, film_lab_grain_forward_triton
from .optics import (
    OPTICS_PRESETS,
    _separable_erf_blur,
    _separable_erf_blur_aniso,
    _separable_gaussian_blur,
    apply_anamorphic_flare,
    apply_callier_contrast,
    apply_film_breath,
    apply_film_damage,
    apply_frieser_turbidity,
    apply_gate_overscan,
    apply_gate_weave,
    apply_halation_and_bloom,
    apply_lateral_chromatic_aberration,
    apply_lens_diffusion,
    apply_lens_edge_falloff,
    apply_lens_vignette,
    apply_pre_mtf,
    apply_scanner_acutance,
    apply_scanner_readout_mtf,
    apply_veiling_glare,
    compute_readout_mtf_rms_comp,
    parse_anamorphic_squeeze,
)
from .presets import (
    FILM_FORMAT_SPECS,
    FILM_STOCK_PRESETS,
    QUALITY_PRESETS,
    FilmStockPreset,
    build_qmc_offset_table,
    compute_campbell_area_factor,
    compute_lognormal_params,
    get_film_format_spec,
    get_px_per_um,
    resolve_grain_radius,
)
from .print_media import apply_optical_print_medium, is_print_readout
from .spectral import (
    _WL,
    _illuminant_spd,
    _soft_highlight_shoulder,
    _wratten_filter_transmittance,
    apply_spectral_capture,
    apply_spectral_readout,
)

logger = logging.getLogger("ComfyUI-FilmLab")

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
    cu_file = csrc_dir / "film_lab_cuda.cu"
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
            name="film_lab_cuda_ext",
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
        logger.info("FilmLab using backend=%s on device=%s", chosen, device)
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
    cloud_kappa: float = 0.0,
) -> torch.Tensor:
    rad = max(float(rad), 0.005)
    dev = max(float(dev), 0.0)
    sigma_filter = max(float(sigma_filter), 0.0)

    mu_ln, sigma_ln, r_max, e_r2 = compute_lognormal_params(rad, dev)
    delta, _ = compute_cell_size(r_max)
    c_kappa = compute_campbell_area_factor(cloud_kappa)
    inv_pi_er2 = 1.0 / (math.pi * c_kappa * e_r2)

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
            return ext.film_lab_forward_cuda(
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
                float(cloud_kappa),
            )

    if chosen == "triton" and u_bchw.is_cuda and HAS_TRITON:
        return film_lab_grain_forward_triton(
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
            cloud_kappa=float(cloud_kappa),
        )

    return film_lab_grain_forward_pytorch(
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
        cloud_kappa=float(cloud_kappa),
    )


def _apply_grain_edge_breakup(
    x_bchw: torch.Tensor,
    amp_px: float,
    sigma_disp: float,
    seed: int = 12345,
    frame_offset: int = 0,
    constant_frame: bool = False,
) -> torch.Tensor:
    """Micro-displace crisp digital edges on the exact dye-cloud spatial scale (zero drift on flat areas)."""
    amp = max(float(amp_px), 0.0)
    if amp <= 1e-4:
        return x_bchw
    b, _, h, w = x_bchw.shape
    if h < 4 or w < 4:
        return x_bchw

    dev = x_bchw.device
    mask32 = 0xFFFFFFFF
    xs = torch.arange(w, device=dev, dtype=torch.int64).view(1, 1, w)
    ys = torch.arange(h, device=dev, dtype=torch.int64).view(1, h, 1)
    ts = torch.arange(b, device=dev, dtype=torch.int64)
    if constant_frame:
        ts = ts.zero_()
    else:
        ts = ts + int(frame_offset)
    t_term = (ts.view(b, 1, 1) * 0x45D9F3B) & mask32
    s_term = (int(seed) * 0x27D4EB2F) & mask32
    base_h = ((xs * 0x517CC1B7 + ys * 0x3C6EF35F + t_term + s_term) & mask32)

    def _hash_plane(salt: int) -> torch.Tensor:
        z = (base_h ^ int(salt)) & mask32
        z = (z ^ (z >> 16)) & mask32
        z = (z * 0x7FEB352D) & mask32
        z = (z ^ (z >> 15)) & mask32
        z = (z * 0x7A6D4E59) & mask32
        z = (z ^ (z >> 16)) & mask32
        return ((z >> 8) & 0xFFFFFF).to(dtype=torch.float32) * (1.0 / 8388607.5) - 1.0

    noise = torch.stack([_hash_plane(0x13579BDF), _hash_plane(0x2468ACE1)], dim=1)
    sig = max(float(sigma_disp), 0.35)
    r = max(1, min(12, w - 1, h - 1, int(math.ceil(2.8 * sig))))
    coords = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (coords / sig) ** 2)
    k = k / k.sum().clamp(min=1e-8)
    k_h = k.view(1, 1, 1, -1).expand(2, 1, 1, -1)
    k_v = k.view(1, 1, -1, 1).expand(2, 1, -1, 1)
    disp = F.conv2d(F.pad(noise, (r, r, 0, 0), mode="reflect"), k_h, groups=2)
    disp = F.conv2d(F.pad(disp, (0, 0, r, r), mode="reflect"), k_v, groups=2)
    expected_std = (1.0 / math.sqrt(3.0)) * float((k * k).sum().item())
    disp = (disp / max(expected_std, 1e-4)).clamp(-2.5, 2.5)

    gx_base = torch.linspace(-1.0, 1.0, w, device=dev, dtype=torch.float32).view(1, 1, w)
    gy_base = torch.linspace(-1.0, 1.0, h, device=dev, dtype=torch.float32).view(1, h, 1)
    wx = gx_base + disp[:, 0] * (amp * 2.0 / max(float(w - 1), 1.0))
    wy = gy_base + disp[:, 1] * (amp * 2.0 / max(float(h - 1), 1.0))
    grid = torch.stack([wx, wy], dim=-1)
    return F.grid_sample(x_bchw, grid, mode="bilinear", padding_mode="border", align_corners=True).clamp(min=0.0)


def render_stochastic_grain(
    linear_bchw: torch.Tensor,
    grain_radius: float = 0.13,
    grain_dev: float = 0.22,
    sigma_filter: float = 0.65,
    quality: str = "balanced",
    grain_mode: str = "dye_clouds",
    grain_strength: float = 0.32,
    color_correlation: float = 0.68,
    dye_channel_mult: Tuple[float, float, float] = (1.0, 0.85, 1.20),
    film_format: str = "35mm 4-Perf",
    seed: int = 12345,
    frame_offset: int = 0,
    constant_frame: bool = False,
    constant_planes: bool = False,
    backend: str = "auto",
    reference_frame_width: Optional[int] = None,
    cloud_kappa: float = 1.75,
    sublayer_rolloff: bool = False,
    anamorphic_squeeze: float = 1.0,
) -> torch.Tensor:
    """Apply stochastic translucent dye-cloud / Boolean film grain in [B, C, H, W]."""
    strength = min(max(float(grain_strength), 0.0), 1.0)
    if strength <= 1e-6:
        return linear_bchw

    b, c, h, w = linear_bchw.shape
    sq = max(float(anamorphic_squeeze), 1.0)
    if sq > 1.01 and w >= 8:
        w_sq = max(4, int(round(float(w) / sq)))
        if w_sq < w:
            ref_w_eff = int(reference_frame_width) if reference_frame_width is not None else w
            u_sq = F.interpolate(linear_bchw, size=(h, w_sq), mode="area")
            g_sq = render_stochastic_grain(
                u_sq,
                grain_radius=grain_radius,
                grain_dev=grain_dev,
                sigma_filter=sigma_filter,
                quality=quality,
                grain_mode=grain_mode,
                grain_strength=grain_strength,
                color_correlation=color_correlation,
                dye_channel_mult=dye_channel_mult,
                film_format=film_format,
                seed=seed,
                frame_offset=frame_offset,
                constant_frame=constant_frame,
                constant_planes=constant_planes,
                backend=backend,
                reference_frame_width=ref_w_eff,
                cloud_kappa=cloud_kappa,
                sublayer_rolloff=sublayer_rolloff,
                anamorphic_squeeze=1.0,
            )
            delta_sq = g_sq - u_sq
            delta_desq = F.interpolate(delta_sq, size=(h, w), mode="bicubic", align_corners=False)
            return (linear_bchw + delta_desq).clamp(min=0.0)

    q_preset = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["balanced"])
    eff_sigma = (
        q_preset.filter_override
        if q_preset.filter_override is not None
        else float(sigma_filter)
    )
    ref_w = int(reference_frame_width) if reference_frame_width is not None else w
    fmt_spec = get_film_format_spec(film_format)
    eff_rad = resolve_grain_radius(grain_radius, film_format, ref_w)

    # Selwyn's Granularity Law anti-undersampling floor (sigma_D proportional to r):
    # keeps QMC sample rays overlapping grains cleanly when eff_rad < 0.22 px.
    r_selwyn_floor = 0.22
    if eff_rad < r_selwyn_floor:
        kernel_rad = r_selwyn_floor
        selwyn_atten = max(eff_rad / r_selwyn_floor, 0.0)
    else:
        kernel_rad = eff_rad
        selwyn_atten = 1.0

    # Preserve HDR specular energy above 1.0 while running coverage on [0, 1]
    u_base = linear_bchw.clamp(0.0, 1.0)
    specular_excess = (linear_bchw - 1.0).clamp(min=0.0)

    def _run_luminance() -> torch.Tensor:
        if c == 1:
            carrier = u_base
        else:
            # Max-channel carrier prevents saturated primaries (red/blue) from dividing by
            # low Rec.709 luma (0.2126*R / 0.0722*B) and exploding 3.5x-13.8x in amplitude.
            carrier = u_base.amax(dim=1, keepdim=True).clamp(0.0, 1.0)

        carrier_g = _run_grain_plane_kernel(
            carrier,
            rad=kernel_rad,
            dev=grain_dev,
            sigma_filter=eff_sigma,
            n_samples=q_preset.n_samples,
            seed=seed,
            frame_offset=frame_offset,
            constant_frame=constant_frame,
            constant_planes=True,
            backend=backend,
            cloud_kappa=cloud_kappa,
        )
        if eff_sigma > 1e-4:
            # Continuous QMC anti-aliasing PSF with Selwyn variance preservation;
            # Stage 7 shared scanner aperture brings image detail and grain into the same focus plane.
            sigma_recon = min(0.52 * eff_sigma + 0.32 * max(eff_rad - 0.14, 0.0), 1.05)
            sigma_comp = min(sigma_recon, 0.58)
            d_lum_s = _separable_gaussian_blur(carrier_g - carrier, sigma_recon) * math.sqrt(
                1.0 + 3.2 * sigma_comp * sigma_comp
            )
            carrier_g = (carrier + d_lum_s).clamp(0.0, 1.0)
        if c == 1:
            return carrier_g
        d_carrier = carrier_g - carrier
        scale_c = torch.where(carrier > 1e-4, u_base / carrier.clamp(min=1e-4), torch.ones_like(u_base))
        return (u_base + d_carrier * scale_c).clamp(0.0, 1.0)

    def _run_dye_clouds() -> torch.Tensor:
        if c != 3:
            return _run_grain_plane_kernel(
                u_base,
                rad=kernel_rad,
                dev=grain_dev,
                sigma_filter=eff_sigma,
                n_samples=q_preset.n_samples,
                seed=seed,
                frame_offset=frame_offset,
                constant_frame=constant_frame,
                constant_planes=constant_planes,
                backend=backend,
                cloud_kappa=cloud_kappa,
            )

        m0, m1, m2 = dye_channel_mult
        if constant_planes or (abs(m0 - m1) < 1e-4 and abs(m1 - m2) < 1e-4):
            m_avg = (float(m0) + float(m1) + float(m2)) / 3.0 if constant_planes else float(m0)
            return _run_grain_plane_kernel(
                u_base,
                rad=kernel_rad * m_avg,
                dev=grain_dev,
                sigma_filter=eff_sigma,
                n_samples=q_preset.n_samples,
                seed=seed,
                frame_offset=frame_offset,
                constant_frame=constant_frame,
                constant_planes=constant_planes,
                backend=backend,
                cloud_kappa=cloud_kappa,
            )

        planes = []
        for ci, mult in enumerate(dye_channel_mult):
            p_seed = seed if constant_planes else (seed ^ (ci * 0x45D9F3B))
            g_c = _run_grain_plane_kernel(
                u_base[:, ci : ci + 1],
                rad=kernel_rad * float(mult),
                dev=grain_dev,
                sigma_filter=eff_sigma * (1.0 + 0.08 * float(mult)),
                n_samples=q_preset.n_samples,
                seed=p_seed,
                frame_offset=frame_offset,
                constant_frame=constant_frame,
                constant_planes=True,
                backend=backend,
                cloud_kappa=cloud_kappa,
            )
            planes.append(g_c)
        return torch.cat(planes, dim=1)

    if grain_mode == "luminance" or c == 1:
        grained_base = _run_luminance()
    elif grain_mode == "rgb":
        grained_base = _run_grain_plane_kernel(
            u_base,
            rad=kernel_rad,
            dev=grain_dev,
            sigma_filter=eff_sigma,
            n_samples=q_preset.n_samples,
            seed=seed,
            frame_offset=frame_offset,
            constant_frame=constant_frame,
            constant_planes=constant_planes,
            backend=backend,
            cloud_kappa=cloud_kappa,
        )
    else:
        corr = min(max(float(color_correlation), 0.0), 1.0)
        g_lum = _run_luminance()
        if corr >= 0.999:
            grained_base = g_lum
        else:
            # Physically model chromogenic dye clouds: clumped luminance core + laterally
            # diffused zero-luminance opponent color clouds from oxidized CD-3/CD-4 developer.
            g_rgb = _run_dye_clouds()
            d_rgb = g_rgb - u_base
            d_rgb_y = (
                0.2126 * d_rgb[:, 0:1] + 0.7152 * d_rgb[:, 1:2] + 0.0722 * d_rgb[:, 2:3]
            )
            d_chroma = d_rgb - d_rgb_y
            sigma_coupler = min(max(1.25, 1.35 * kernel_rad), 3.0)
            d_chroma = _separable_gaussian_blur(d_chroma, sigma_coupler) * (2.2 * sigma_coupler)
            if sublayer_rolloff:
                luma_ref = (
                    0.2126 * u_base[:, 0:1] + 0.7152 * u_base[:, 1:2] + 0.0722 * u_base[:, 2:3]
                ).clamp(0.0, 1.0)
                # Keep organic dye-layer chroma alive through mid-shadows and skin tones
                # while still suppressing rainbow confetti near D_min base fog.
                d_chroma = d_chroma * ((luma_ref / (luma_ref + 0.11)) ** 1.8)
            w_chroma = (1.0 - corr) * 0.62
            grained_base = (g_lum + w_chroma * d_chroma).clamp(0.0, 1.0)

    grain_delta = grained_base - u_base
    grain_scale_amp = selwyn_atten * fmt_spec.grain_strength_mult
    if abs(grain_scale_amp - 1.0) > 1e-6:
        grain_delta = grain_delta * grain_scale_amp
    if sublayer_rolloff:
        # Silver-halide latent-image shadow toe threshold + slow-sublayer highlight rolloff
        # (fast sublayer holds full grain through skin/midtones; fine slow sublayer takes over > 0.42)
        toe_env = u_base / (u_base + 0.065)
        slow_t = ((u_base - 0.42).clamp(min=0.0) / 0.58) ** 1.3
        hi_env = (1.0 - 0.92 * slow_t).clamp(min=0.14)
        grain_delta = grain_delta * toe_env * hi_env

    amp_px = min((0.18 + 0.65 * eff_rad) * fmt_spec.grain_strength_mult * (strength ** 0.70), 0.85)
    sigma_disp = min(max(0.45, 0.55 * eff_sigma + 0.40 * eff_rad), 1.25)
    base_warped = _apply_grain_edge_breakup(
        linear_bchw,
        amp_px=amp_px,
        sigma_disp=sigma_disp,
        seed=seed,
        frame_offset=frame_offset,
        constant_frame=constant_frame,
    )
    return (base_warped + strength * grain_delta).clamp(min=0.0)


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
    enable_lens_optics: Optional[bool] = None,
    enable_halation_gate: bool = True,
    enable_film_color: bool = True,
    film_stock: str = "Kodak Vision3 500T",
    film_format: str = "35mm 4-Perf",
    readout_mode: str = "Scanner (Direct)",
    illuminant_filter: str = "Auto (Stock Balanced)",
    quality: str = "balanced",
    grain_mode: str = "dye_clouds",
    grain_radius: float = 0.13,
    grain_dev: float = 0.22,
    sigma_filter: float = 0.65,
    grain_strength: float = 0.32,
    print_grain_strength: float = 0.35,
    cloud_softness: float = 1.0,
    color_correlation: float = 0.68,
    optics_preset: str = "Custom (Manual)",
    highlight_expansion: float = 0.65,
    lens_diffusion_filter: str = "Black Pro-Mist",
    diffusion_strength: float = 0.0,
    anamorphic_squeeze: str = "1.0x",
    lens_edge_softness: float = 0.0,
    chromatic_aberration: float = 0.0,
    anamorphic_flare: float = 0.0,
    anamorphic_flare_tint: str = "Blue",
    lens_vignette: float = 0.0,
    halation_strength: float = 0.28,
    halation_radius: float = 28.0,
    halation_aura: float = 0.25,
    halation_threshold: float = 0.62,
    bloom_strength: float = 0.06,
    turbidity_strength: float = 0.75,
    veiling_glare: float = 0.60,
    pre_mtf_blur: float = 0.0,
    gate_weave: float = 0.50,
    film_breath: float = 0.0,
    film_damage: float = 0.0,
    gate_overscan: float = 0.0,
    callier_factor: float = 0.20,
    exposure_ev: float = 0.0,
    push_pull: float = 0.0,
    printer_red: float = 0.0,
    printer_green: float = 0.0,
    printer_blue: float = 0.0,
    bleach_bypass: float = 0.0,
    pre_flash: float = 0.0,
    dir_strength: float = 0.85,
    color_strength: float = 0.85,
    warmth: float = 0.0,
    subtractive_sat_offset: float = 0.0,
    shadow_toe_offset: float = 0.0,
    black_lift_offset: float = 0.0,
    scanner_acutance: float = 0.08,
    dither: str = "8-bit",
    seed: int = 12345,
    temporal_seed: str = "per_frame",
    constant_planes: bool = False,
    augment_radius_jitter: float = 0.0,
    input_space: str = "sRGB",
    output_space: str = "Match Input",
    chunk_size: int = 8,
    backend: str = "auto",
    progress_callback: Optional[Callable[[int, int], None]] = None,
    reference_frame_width: Optional[int] = None,
    video_color_space: Optional[str] = None,
    crop_uv_rect: Optional[Tuple[float, float, float, float]] = None,
    full_aspect: Optional[float] = None,
    match_stock_grain: bool = False,
    frame_offset: int = 0,
) -> torch.Tensor:
    """Execute the 8-stage physical & chemical film emulation pipeline in VRAM-safe chunks."""
    if images_bhwc.dim() != 4:
        raise ValueError(f"Expected BHWC image tensor, got shape {tuple(images_bhwc.shape)}")

    b, h, w, c = images_bhwc.shape
    if c not in (3, 4):
        raise ValueError(f"Expected 3 (RGB) or 4 (RGBA) channels, got {c}")

    orig_device = images_bhwc.device
    orig_dtype = images_bhwc.dtype
    compute_device = _get_compute_device(orig_device)

    eff_in_space = (
        detect_input_color_space(images_bhwc[:1], video_color_space=video_color_space)
        if input_space == "Auto (Detect)"
        else input_space
    )
    eff_out_space = eff_in_space if (not output_space or output_space == "Match Input") else output_space
    unbounded_out = is_unbounded_linear(eff_out_space)
    hdr_out_headroom = is_scene_referred(eff_out_space)

    stock: FilmStockPreset = FILM_STOCK_PRESETS.get(
        film_stock, FILM_STOCK_PRESETS["Clean (Grain Only)"]
    )
    if match_stock_grain and stock.name != "Clean (Grain Only)":
        grain_radius = float(stock.default_radius)
        grain_strength = float(stock.default_strength)
        grain_dev = float(stock.default_dev)
    fmt_spec = get_film_format_spec(film_format)
    ref_w = int(reference_frame_width) if reference_frame_width is not None else w
    px_per_um = get_px_per_um(film_format, ref_w)
    eff_lens_optics = bool(enable_halation_gate) if enable_lens_optics is None else bool(enable_lens_optics)
    # Apply optional named Optics preset without clobbering explicitly overridden kwargs
    opt_cfg = OPTICS_PRESETS.get(optics_preset, {})
    if opt_cfg and optics_preset != "Modern Cinema (Clean)":
        _opt_def = OPTICS_PRESETS["Modern Cinema (Clean)"]

        def _pick_opt(key: str, cur_val):
            def_val = _opt_def[key]
            if isinstance(def_val, str):
                return str(opt_cfg[key]) if cur_val == def_val else cur_val
            return float(opt_cfg[key]) if abs(float(cur_val) - float(def_val)) < 1e-6 else cur_val

        lens_diffusion_filter = _pick_opt("lens_diffusion_filter", lens_diffusion_filter)
        diffusion_strength = _pick_opt("diffusion_strength", diffusion_strength)
        anamorphic_squeeze = _pick_opt("anamorphic_squeeze", anamorphic_squeeze)
        lens_edge_softness = _pick_opt("lens_edge_softness", lens_edge_softness)
        chromatic_aberration = _pick_opt("chromatic_aberration", chromatic_aberration)
        anamorphic_flare = _pick_opt("anamorphic_flare", anamorphic_flare)
        anamorphic_flare_tint = _pick_opt("anamorphic_flare_tint", anamorphic_flare_tint)
        turbidity_strength = _pick_opt("turbidity_strength", turbidity_strength)
        halation_strength = _pick_opt("halation_strength", halation_strength)
        halation_radius = _pick_opt("halation_radius", halation_radius)
        halation_aura = _pick_opt("halation_aura", halation_aura)
        halation_threshold = _pick_opt("halation_threshold", halation_threshold)
        bloom_strength = _pick_opt("bloom_strength", bloom_strength)
        lens_vignette = _pick_opt("lens_vignette", lens_vignette)
        veiling_glare = _pick_opt("veiling_glare", veiling_glare)
        pre_mtf_blur = _pick_opt("pre_mtf_blur", pre_mtf_blur)
        gate_weave = _pick_opt("gate_weave", gate_weave)
        film_breath = _pick_opt("film_breath", film_breath)
        film_damage = _pick_opt("film_damage", film_damage)
        scanner_acutance = _pick_opt("scanner_acutance", scanner_acutance)
    # In FIT preview `ref_w == fw` (already downscaled); in 1:1 CROP `ref_w == orig_w` (native 1:1 pixels).
    # Therefore `px_per_um` and `res_scale = ref_w / 1920.0` are exact in Run, FIT, and 1:1 CROP!
    res_scale = max(float(ref_w) / 1920.0, 0.1)
    eff_squeeze = parse_anamorphic_squeeze(anamorphic_squeeze) if eff_lens_optics else 1.0
    q_preset_pipe = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["balanced"])
    eff_grain_sigma = (
        float(q_preset_pipe.filter_override)
        if q_preset_pipe.filter_override is not None
        else float(sigma_filter)
    )

    has_clean_manual_overrides = (
        abs(float(warmth)) > 1e-5
        or abs(float(subtractive_sat_offset)) > 1e-5
        or abs(float(shadow_toe_offset)) > 1e-5
        or abs(float(black_lift_offset)) > 1e-5
        or abs(float(push_pull)) > 1e-5
        or abs(float(bleach_bypass)) > 1e-5
        or abs(float(pre_flash)) > 1e-6
        or abs(float(printer_red)) > 1e-5
        or abs(float(printer_green)) > 1e-5
        or abs(float(printer_blue)) > 1e-5
        or str(illuminant_filter or "Auto (Stock Balanced)") != "Auto (Stock Balanced)"
        or is_print_readout(readout_mode)
    )
    use_physical_color = (
        enable_film_color
        and float(color_strength) > 1e-6
        and stock.name != "Clean (Grain Only)"
    )
    use_clean_manual_grade = (
        enable_film_color
        and float(color_strength) > 1e-6
        and stock.name == "Clean (Grain Only)"
        and has_clean_manual_overrides
    )
    pipe_has_grain = enable_grain and float(grain_strength) > 1e-6
    turb_sig = (
        0.30 * (min(float(turbidity_strength), 1.5) ** 0.5)
        if (enable_halation_gate and float(turbidity_strength) > 1e-5)
        else 0.0
    )
    grain_sig = (
        0.36
        * min(eff_grain_sigma / 0.65, 1.3)
        * min(1.0, (float(grain_strength) / 0.22) ** 0.5)
        if (pipe_has_grain and eff_grain_sigma > 1e-4)
        else 0.0
    )
    sigma_readout = min(max(turb_sig, grain_sig), 0.48)
    if use_physical_color and is_print_readout(readout_mode):
        sigma_readout *= 0.75
    readout_grain_comp = compute_readout_mtf_rms_comp(
        sigma_readout, anamorphic_squeeze=eff_squeeze
    )
    eff_grain_mode = "luminance" if (use_physical_color and stock.bw) else grain_mode
    eff_dye_mult = stock.dye_channel_mult if use_physical_color else (1.0, 1.0, 1.0)
    eff_halation_tint = stock.halation_tint if enable_film_color else (1.0, 0.25, 0.04)
    eff_hi_exp = (
        highlight_expansion
        if ((enable_halation_gate or eff_lens_optics) and not is_scene_referred(eff_in_space))
        else 0.0
    )
    constant_frame = temporal_seed == "fixed"

    # Resolve Campbell translucent dye-cloud kappa
    if float(cloud_softness) <= 0.02:
        eff_kappa = 0.0  # Classic hard Boolean silver disk
    else:
        eff_kappa = stock.cloud_kappa / max(float(cloud_softness), 0.05)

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
    hdr_to_sdr_tonemap = (
        is_scene_referred(eff_in_space)
        and (not hdr_out_headroom)
        and (enable_grain or eff_lens_optics or enable_halation_gate or enable_film_color)
    )
    batch_hdr_peak: Optional[float] = None

    with torch.inference_mode():
        if hdr_to_sdr_tonemap:
            peak_val = 1.0
            for start_p in range(0, b, safe_chunk):
                end_p = min(b, start_p + safe_chunk)
                ch_p = images_bhwc[start_p:end_p, ..., :3].to(device=compute_device, dtype=torch.float32)
                lin_p = to_linear(ch_p.permute(0, 3, 1, 2).contiguous(), eff_in_space).clamp(min=0.0)
                lum_w = lin_p.new_tensor((0.2126390058715103, 0.7151686787677559, 0.0721923153607337)).view(1, 3, 1, 1)
                lum_p = (lin_p * lum_w).sum(dim=1)
                if lum_p.numel() > 0:
                    peak_val = max(peak_val, float(lum_p.amax().item()))
            batch_hdr_peak = peak_val

        for start in range(0, b, safe_chunk):
            end = min(b, start + safe_chunk)
            chunk = images_bhwc[start:end].to(device=compute_device, dtype=torch.float32)

            alpha = None
            if c == 4:
                alpha = chunk[..., 3:4]
                chunk_rgb = chunk[..., :3]
            else:
                chunk_rgb = chunk

            if (
                not enable_grain
                and not eff_lens_optics
                and not enable_halation_gate
                and not enable_film_color
                and eff_out_space == eff_in_space
            ):
                processed_rgb = chunk_rgb
            else:
                x = chunk_rgb.permute(0, 3, 1, 2).contiguous()

                # Stage 0: Input Radiometry (Log/Linear/HDR or SDR + highlight reconstruction)
                x = to_linear(x, eff_in_space)
                if hdr_to_sdr_tonemap:
                    x = tone_map_extended_reinhard(x, peak_override=batch_hdr_peak)
                elif eff_hi_exp > 1e-6:
                    x = expand_highlights(x, eff_hi_exp)

                # Stage 1: Lens & Anamorphic Optics (Edge MTF, Lateral CA, Diffusion, Vignette, Glare, Flare)
                if eff_lens_optics:
                    if float(lens_edge_softness) > 1e-5:
                        x = apply_lens_edge_falloff(
                            x,
                            float(lens_edge_softness),
                            anamorphic_squeeze=eff_squeeze,
                            res_scale=res_scale,
                            crop_uv_rect=crop_uv_rect,
                            full_aspect=full_aspect,
                        )
                    if float(chromatic_aberration) > 1e-5:
                        x = apply_lateral_chromatic_aberration(
                            x,
                            float(chromatic_aberration),
                            anamorphic_squeeze=eff_squeeze,
                            crop_uv_rect=crop_uv_rect,
                        )
                    if float(diffusion_strength) > 1e-5:
                        x = apply_lens_diffusion(
                            x,
                            strength=float(diffusion_strength),
                            filter_type=lens_diffusion_filter,
                            res_scale=res_scale,
                            anamorphic_squeeze=eff_squeeze,
                        )
                    if float(lens_vignette) > 1e-5:
                        x = apply_lens_vignette(
                            x,
                            float(lens_vignette),
                            crop_uv_rect=crop_uv_rect,
                            full_aspect=full_aspect,
                        )
                    if float(veiling_glare) > 1e-5:
                        x = apply_veiling_glare(x, fmt_spec.veiling_glare * 10.0 * float(veiling_glare))
                    if float(pre_mtf_blur) > 1e-5:
                        x = apply_pre_mtf(x, float(pre_mtf_blur) * res_scale)
                    if float(anamorphic_flare) > 1e-5:
                        flare_thresh = (
                            min(max(float(halation_threshold), 0.65), 0.92)
                            if enable_halation_gate
                            else 0.68
                        )
                        x = apply_anamorphic_flare(
                            x,
                            strength=float(anamorphic_flare),
                            tint_mode=anamorphic_flare_tint,
                            threshold=flare_thresh,
                            res_scale=res_scale,
                        )

                # Stage 2 & 3: Mechanical Gate, Emulsion Turbidity & Fresnel Halation
                abs_frame_offset = int(frame_offset) + start
                if enable_halation_gate:
                    if float(gate_weave) > 1e-5:
                        weave_px = (
                            float(gate_weave)
                            if fmt_spec.gate_width_mm is None
                            else float(gate_weave) * fmt_spec.weave_um * px_per_um
                        )
                        x = apply_gate_weave(x, weave_px, seed=seed, frame_offset=abs_frame_offset)

                    if float(film_breath) > 1e-5:
                        x = apply_film_breath(x, float(film_breath), seed=seed, frame_offset=abs_frame_offset)

                    if float(turbidity_strength) > 1e-5:
                        x = apply_frieser_turbidity(
                            x,
                            turbidity_um=stock.turbidity_um,
                            unscattered_frac=stock.turbidity_unscattered,
                            px_per_um=px_per_um,
                            strength=float(turbidity_strength),
                            anamorphic_squeeze=eff_squeeze,
                        )

                    # Format-scaled & remjet-scaled 3-layer Fresnel halation + Aura (added BEFORE H&D)
                    base_scale = (stock.halation_base_um * px_per_um) / 11.2
                    eff_hal_rad = max(2.0, float(halation_radius) * max(base_scale, 0.25))
                    remjet_scale = (stock.remjet_transmission / 0.26) ** 0.70 if enable_film_color else 1.0
                    eff_hal_s = float(halation_strength) * remjet_scale
                    x = apply_halation_and_bloom(
                        x,
                        halation_strength=eff_hal_s,
                        halation_radius=eff_hal_rad,
                        halation_threshold=halation_threshold,
                        halation_tint=eff_halation_tint,
                        bloom_strength=bloom_strength,
                        halation_aura=halation_aura,
                        anamorphic_squeeze=eff_squeeze,
                    )

                # Compute per-frame grain radius (with optional augment_radius_jitter)
                eff_radius = grain_radius
                if enable_grain and augment_radius_jitter > 1e-5:
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed((int(seed) + abs_frame_offset) & 0x7FFFFFFF)
                    j_val = (torch.rand((1,), generator=gen).item() * 2.0 - 1.0) * float(augment_radius_jitter)
                    eff_radius = max(0.005, float(grain_radius) * (1.0 + j_val))

                # Stage 4, 5 & 6: Spectral Capture -> H&D -> Lab Push/Pull & DIR -> Grain -> Print/Scan
                if use_physical_color:
                    need_blend_base = abs(float(color_strength) - 1.0) > 1e-5
                    x_pre_color = x if need_blend_base else None
                    e_emulsion = apply_spectral_capture(x, stock, illuminant_filter=illuminant_filter)
                    eff_exposure_ev = float(exposure_ev) + float(stock.exposure_bias_ev)
                    u_dens_clean = exposure_to_normalized_density(
                        e_emulsion,
                        stock,
                        shadow_toe_offset=shadow_toe_offset,
                        exposure_ev=eff_exposure_ev,
                        push_pull=push_pull,
                        pre_flash=pre_flash,
                    )

                    # Push development physically enlarges silver halide & dye clouds
                    push_clamped = min(max(float(push_pull), -2.0), 3.0)
                    neg_radius = eff_radius * max(0.75, 1.0 + 0.14 * push_clamped)
                    has_grain = enable_grain and float(grain_strength) > 1e-6

                    def _apply_paired_or_split(
                        fn: Callable[[torch.Tensor], torch.Tensor],
                        first: torch.Tensor,
                        second: torch.Tensor,
                        max_elems: int = 16_000_000,
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
                        """Batch two tensors to amortize kernel overhead while bounding 4K VRAM peak."""
                        if first.numel() <= max_elems:
                            return fn(torch.cat([first, second], dim=0)).chunk(2, dim=0)
                        return fn(first), fn(second)

                    if has_grain:
                        u_dens_grained = render_stochastic_grain(
                            u_dens_clean,
                            grain_radius=neg_radius,
                            grain_dev=grain_dev,
                            sigma_filter=sigma_filter,
                            quality=quality,
                            grain_mode=eff_grain_mode,
                            grain_strength=grain_strength,
                            color_correlation=color_correlation,
                            dye_channel_mult=eff_dye_mult,
                            film_format=film_format,
                            seed=seed,
                            frame_offset=abs_frame_offset,
                            constant_frame=constant_frame,
                            constant_planes=constant_planes,
                            backend=backend,
                            reference_frame_width=ref_w,
                            cloud_kappa=eff_kappa,
                            sublayer_rolloff=True,
                            anamorphic_squeeze=eff_squeeze,
                        )
                        # Coupled dye-cloud / emulsion scatter PSF applied identically to BOTH
                        # image and grain density BEFORE DIR development so crisp digital edges
                        # soften and fuse into the dye clouds on one optical plane.
                        if eff_grain_sigma > 1e-4:
                            eff_rad_neg = resolve_grain_radius(neg_radius, film_format, ref_w)
                            cloud_phys_px = 4.2 * px_per_um * (eff_grain_sigma / 0.65)
                            cloud_sy = min(
                                max(0.24 + 0.95 * cloud_phys_px + 0.20 * max(eff_rad_neg - 0.12, 0.0), 0.28),
                                1.05,
                            )
                            cloud_sx = min(cloud_sy * (eff_squeeze ** 0.35), 1.25)
                            u_dens_clean, u_dens_grained = _apply_paired_or_split(
                                lambda dens: _separable_erf_blur_aniso(dens, cloud_sx, cloud_sy).clamp(
                                    0.0, 1.0 - 1e-5
                                ),
                                u_dens_clean,
                                u_dens_grained,
                            )

                        # Run wet-chemical DIR couplers & Eberhard adjacency on BOTH clean and
                        # grained density so stochastic dye clouds participate in interlayer inhibition.
                        u_dens_clean, u_dens_grained = _apply_paired_or_split(
                            lambda dens: apply_dir_couplers_and_adjacency(
                                dens,
                                stock,
                                px_per_um=px_per_um,
                                dir_strength=dir_strength,
                                edge_strength=dir_strength,
                                push_pull=push_pull,
                            ),
                            u_dens_clean,
                            u_dens_grained,
                        )
                    else:
                        u_dens_clean = apply_dir_couplers_and_adjacency(
                            u_dens_clean,
                            stock,
                            px_per_um=px_per_um,
                            dir_strength=dir_strength,
                            edge_strength=dir_strength,
                            push_pull=push_pull,
                        )
                        u_dens_grained = u_dens_clean

                    is_print_medium = is_print_readout(readout_mode)
                    neg_readout_mode = "Scanner (Direct)" if is_print_medium else readout_mode
                    neg_bleach_bypass = 0.0 if is_print_medium else bleach_bypass
                    # Callier Q-factor for directional optical condensation (boosted on Frontier SP-3000)
                    base_callier = 0.22 if "Frontier" in readout_mode else 0.0
                    eff_callier = base_callier + (float(callier_factor) if enable_halation_gate else 0.0)
                    if eff_callier > 1e-5:
                        if has_grain:
                            u_dens_clean, u_dens_grained = _apply_paired_or_split(
                                lambda dens: apply_callier_contrast(dens, eff_callier),
                                u_dens_clean,
                                u_dens_grained,
                            )
                        else:
                            u_dens_clean = apply_callier_contrast(u_dens_clean, eff_callier)
                            u_dens_grained = u_dens_clean

                    # Optical printer lens MTF integrates negative detail and grain into one optical plane
                    if is_print_medium and (has_grain or (enable_halation_gate and float(turbidity_strength) > 1e-5)):
                        printer_sigma = min(max(0.38 * max(res_scale, 0.65), 0.30), 0.72)
                        if has_grain:
                            u_dens_clean, u_dens_grained = _apply_paired_or_split(
                                lambda dens: _separable_erf_blur(dens, printer_sigma).clamp(0.0, 1.0),
                                u_dens_clean,
                                u_dens_grained,
                            )
                        else:
                            u_dens_clean = _separable_erf_blur(u_dens_clean, printer_sigma).clamp(0.0, 1.0)
                            u_dens_grained = u_dens_clean

                    p_lights = (
                        float(printer_red),
                        float(printer_green),
                        float(printer_blue),
                    )

                    def _finalize_stock_color(y_lut: torch.Tensor) -> torch.Tensor:
                        y = y_lut
                        if not stock.bw:
                            mat = y.new_tensor(stock.matrix)
                            y = torch.einsum("ij,bjhw->bihw", mat, y).clamp(min=0.0)
                            eff_sub_sat = max(-0.5, stock.subtractive_sat + float(subtractive_sat_offset))
                            if abs(eff_sub_sat) > 1e-5:
                                y = apply_subtractive_saturation(y, eff_sub_sat)
                        y = apply_stock_hue_response(y, stock)
                        y = apply_stock_zonal_tint(
                            y,
                            stock,
                            black_lift_offset=black_lift_offset,
                            extra_warmth=float(warmth) if stock.bw else 0.0,
                        )
                        return compress_rgb_gamut(y) if not hdr_out_headroom else y.clamp(min=0.0)

                    if has_grain:
                        # Pass BOTH clean and grained density through spectral readout, full
                        # stock colorimetry (matrix, subtractive sat, 2D Hue×Luma, zonal tint),
                        # and optical print medium so grain carries authentic film color coupling.
                        y_clean_lut, y_grain_lut = _apply_paired_or_split(
                            lambda dens: apply_spectral_readout(
                                dens,
                                stock,
                                readout_mode=neg_readout_mode,
                                warmth=warmth,
                                printer_lights=p_lights,
                                bleach_bypass=neg_bleach_bypass,
                                hdr_headroom=hdr_out_headroom,
                            ),
                            u_dens_clean,
                            u_dens_grained,
                        )
                        x_neg_clean, x_neg_grain = _apply_paired_or_split(
                            _finalize_stock_color,
                            y_clean_lut,
                            y_grain_lut,
                        )
                        if is_print_medium:
                            x_film_clean, x_film_grain = _apply_paired_or_split(
                                lambda img_t: apply_optical_print_medium(
                                    img_t,
                                    readout_mode,
                                    bleach_bypass=bleach_bypass,
                                    hdr_headroom=hdr_out_headroom,
                                    is_bw=stock.bw,
                                ),
                                x_neg_clean,
                                x_neg_grain,
                            )
                        else:
                            x_film_clean, x_film_grain = x_neg_clean, x_neg_grain

                        s_film_clean = _to_perceptual(x_film_clean)
                        s_grain_delta = (_to_perceptual(x_film_grain) - s_film_clean) * readout_grain_comp

                        if is_print_medium and float(print_grain_strength) > 1e-5:
                            print_rad = max(0.08, eff_radius * 0.48)
                            print_s = min(1.0, float(grain_strength) * float(print_grain_strength) * 0.50)
                            y_macro = _separable_gaussian_blur(x_film_clean.clamp(0.0, 1.0), 1.0)
                            y_p_grained = render_stochastic_grain(
                                y_macro,
                                grain_radius=print_rad,
                                grain_dev=grain_dev * 0.7,
                                sigma_filter=max(sigma_filter * 0.8, 0.45),
                                quality="fast" if quality in ("balanced", "high", "ultra") else quality,
                                grain_mode=eff_grain_mode,
                                grain_strength=print_s,
                                color_correlation=min(1.0, float(color_correlation) + 0.18),
                                dye_channel_mult=eff_dye_mult,
                                film_format=film_format,
                                seed=(int(seed) ^ 0x5BF03635) & 0x7FFFFFFF,
                                frame_offset=abs_frame_offset,
                                constant_frame=constant_frame,
                                constant_planes=constant_planes,
                                backend=backend,
                                reference_frame_width=ref_w,
                                cloud_kappa=max(eff_kappa * 1.15, 1.8) if eff_kappa > 0.0 else 0.0,
                                sublayer_rolloff=False,
                                anamorphic_squeeze=eff_squeeze,
                            )
                            s_print_delta = (
                                _to_perceptual((x_film_clean + (y_p_grained - y_macro)).clamp(min=0.0))
                                - s_film_clean
                            )
                            s_grain_delta = s_grain_delta + s_print_delta * readout_grain_comp

                        if abs(float(color_strength) - 1.0) > 1e-5:
                            if stock.bw:
                                bw_w = x_pre_color.new_tensor(stock.bw_weights).view(1, 3, 1, 1)
                                x_base = (x_pre_color * bw_w).sum(dim=1, keepdim=True).expand_as(x_pre_color)
                            else:
                                x_base = x_pre_color
                            if not hdr_out_headroom:
                                x_base = compress_rgb_gamut(
                                    _soft_highlight_shoulder(x_base, knee=0.72, ceiling=0.996)
                                )
                            # Blend color grade and ride coupled grain delta in perceptual space
                            s_base = _to_perceptual(x_base)
                            s_graded = s_base + float(color_strength) * (s_film_clean - s_base)
                            x = _from_perceptual((s_graded + s_grain_delta).clamp(min=0.0))
                        elif (
                            abs(readout_grain_comp - 1.0) <= 1e-4
                            and not (is_print_medium and float(print_grain_strength) > 1e-5)
                        ):
                            x = x_film_grain.clamp(min=0.0)
                        else:
                            x = _from_perceptual((s_film_clean + s_grain_delta).clamp(min=0.0))
                    else:
                        y_clean_lut = apply_spectral_readout(
                            u_dens_clean,
                            stock,
                            readout_mode=neg_readout_mode,
                            warmth=warmth,
                            printer_lights=p_lights,
                            bleach_bypass=neg_bleach_bypass,
                            hdr_headroom=hdr_out_headroom,
                        )
                        x_film_clean = _finalize_stock_color(y_clean_lut)
                        if is_print_medium:
                            x_film_clean = apply_optical_print_medium(
                                x_film_clean,
                                readout_mode,
                                bleach_bypass=bleach_bypass,
                                hdr_headroom=hdr_out_headroom,
                                is_bw=stock.bw,
                            )
                        if abs(float(color_strength) - 1.0) > 1e-5:
                            if stock.bw:
                                bw_w = x_pre_color.new_tensor(stock.bw_weights).view(1, 3, 1, 1)
                                x_base = (x_pre_color * bw_w).sum(dim=1, keepdim=True).expand_as(x_pre_color)
                            else:
                                x_base = x_pre_color
                            if not hdr_out_headroom:
                                x_base = compress_rgb_gamut(
                                    _soft_highlight_shoulder(x_base, knee=0.72, ceiling=0.996)
                                )
                            s_base = _to_perceptual(x_base)
                            s_film = _to_perceptual(x_film_clean)
                            x = _from_perceptual(s_base + float(color_strength) * (s_film - s_base))
                        else:
                            x = x_film_clean.clamp(min=0.0)
                else:
                    if enable_film_color and abs(float(exposure_ev)) > 1e-5:
                        x = (x * (2.0 ** float(exposure_ev))).clamp(min=0.0)
                    if use_clean_manual_grade:
                        x_clean_ref = x
                        g = x.clamp(min=0.0)
                        if float(pre_flash) > 1e-6:
                            g = g + 0.04 * float(pre_flash)
                        ill_mode = str(illuminant_filter or "Auto (Stock Balanced)")
                        if ill_mode != "Auto (Stock Balanced)" and g.shape[1] == 3:
                            wl_d = _WL.to(device=g.device, dtype=torch.float32)
                            spd_eff = _wratten_filter_transmittance(ill_mode, 5500.0, wl_d)
                            spd_ref = _illuminant_spd(5500.0, wl_d)
                            band_idx = (45, 31, 14)  # R, G, B centroid bands
                            ratio = (spd_eff[list(band_idx)] / spd_ref[list(band_idx)].clamp(min=1e-6)).clamp(0.4, 2.2)
                            ratio = ratio / ratio[1].clamp(min=1e-6)
                            g = (g * ratio.view(1, 3, 1, 1).to(dtype=g.dtype)).clamp(min=0.0)
                        if (
                            abs(float(printer_red)) > 1e-5
                            or abs(float(printer_green)) > 1e-5
                            or abs(float(printer_blue)) > 1e-5
                        ) and g.shape[1] == 3:
                            pl_gain = g.new_tensor(
                                (
                                    10.0 ** (0.035 * float(printer_red)),
                                    10.0 ** (0.035 * float(printer_green)),
                                    10.0 ** (0.035 * float(printer_blue)),
                                )
                            ).view(1, 3, 1, 1)
                            g = (g * pl_gain).clamp(min=0.0)
                        if abs(float(warmth)) > 1e-5 and g.shape[1] == 3:
                            w_gain = g.new_tensor(
                                (1.0 + 0.09 * float(warmth), 1.0, 1.0 - 0.09 * float(warmth))
                            ).view(1, 3, 1, 1).clamp(min=0.4)
                            g = (g * w_gain).clamp(min=0.0)
                        push_c = min(max(float(push_pull), -2.0), 3.0)
                        if abs(push_c) > 1e-5:
                            exp_g = min(max(1.0 + 0.18 * push_c, 0.62), 1.65)
                            g = (0.18 * torch.pow((g.clamp(min=1e-6) / 0.18), exp_g) + 0.004 * max(push_c, 0.0)).clamp(min=0.0)
                            eff_radius = eff_radius * max(0.75, 1.0 + 0.14 * push_c)
                        bb_c = min(max(float(bleach_bypass), 0.0), 1.0)
                        if bb_c > 1e-5 and g.shape[1] == 3:
                            lum_g = (
                                0.2126 * g[:, 0:1] + 0.7152 * g[:, 1:2] + 0.0722 * g[:, 2:3]
                            ).clamp(min=0.0)
                            g = (g * (1.0 - 0.38 * bb_c) + lum_g * (0.38 * bb_c)).clamp(min=0.0)
                            sg = _to_perceptual(g)
                            sg_n = sg.clamp(0.0, 1.0)
                            sg_hr = (sg - 1.0).clamp(min=0.0)
                            g = _from_perceptual(
                                sg_n + (0.28 * bb_c) * sg_n * (1.0 - sg_n) * (2.0 * sg_n - 1.0) + sg_hr
                            )
                        if abs(float(subtractive_sat_offset)) > 1e-5 and g.shape[1] == 3:
                            g = apply_subtractive_saturation(g, max(-0.5, float(subtractive_sat_offset)))
                        if abs(float(shadow_toe_offset)) > 1e-5:
                            toe = float(shadow_toe_offset)
                            c_toe = 0.12
                            if toe > 0.0:
                                norm = (1.0 + c_toe + toe) / (1.0 + c_toe)
                                g = (norm * g * (g + c_toe) / (g + c_toe + toe)).clamp(min=0.0)
                            else:
                                t_pos = -toe
                                norm = (1.0 + c_toe) / (1.0 + c_toe + t_pos)
                                g = (norm * g * (g + c_toe + t_pos) / (g + c_toe)).clamp(min=0.0)
                        if abs(float(black_lift_offset)) > 1e-5:
                            bl = float(black_lift_offset)
                            g = (g * (1.0 - bl) + bl).clamp(min=0.0)
                        if is_print_readout(readout_mode):
                            g = apply_optical_print_medium(
                                g,
                                readout_mode,
                                bleach_bypass=bb_c,
                                hdr_headroom=hdr_out_headroom,
                                is_bw=False,
                            )
                        if abs(float(color_strength) - 1.0) > 1e-5:
                            s_ref = _to_perceptual(x_clean_ref)
                            s_g = _to_perceptual(g)
                            x = _from_perceptual((s_ref + float(color_strength) * (s_g - s_ref)).clamp(min=0.0))
                        else:
                            x = g.clamp(min=0.0)
                    if enable_grain and float(grain_strength) > 1e-6:
                        if hdr_out_headroom:
                            log_hdr_scale = math.log(17.0)
                            u_hdr = (torch.log1p(x.clamp(min=0.0)) / log_hdr_scale).clamp(0.0, 1.0)
                            u_hdr_g = render_stochastic_grain(
                                u_hdr,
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
                                frame_offset=abs_frame_offset,
                                constant_frame=constant_frame,
                                constant_planes=constant_planes,
                                backend=backend,
                                reference_frame_width=ref_w,
                                cloud_kappa=eff_kappa,
                                sublayer_rolloff=True,
                                anamorphic_squeeze=eff_squeeze,
                            )
                            if readout_grain_comp > 1.001:
                                u_hdr_g = (u_hdr + (u_hdr_g - u_hdr) * readout_grain_comp).clamp(min=0.0)
                            x = torch.expm1(u_hdr_g.clamp(min=0.0) * log_hdr_scale)
                        else:
                            # Render Clean/color-disabled grain in perceptual sRGB density space so
                            # linear->sRGB gamma never amplifies deep-shadow grain by ~12.9x.
                            x_sdr = from_linear(x.clamp(0.0, 1.0), "sRGB")
                            spec_ex = (x - 1.0).clamp(min=0.0)
                            u_sdr_g = render_stochastic_grain(
                                x_sdr,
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
                                frame_offset=abs_frame_offset,
                                constant_frame=constant_frame,
                                constant_planes=constant_planes,
                                backend=backend,
                                reference_frame_width=ref_w,
                                cloud_kappa=eff_kappa,
                                sublayer_rolloff=True,
                                anamorphic_squeeze=eff_squeeze,
                            )
                            if readout_grain_comp > 1.001:
                                u_sdr_g = (x_sdr + (u_sdr_g - x_sdr) * readout_grain_comp).clamp(0.0, 1.0)
                            x = to_linear(u_sdr_g.clamp(0.0, 1.0), "sRGB") + spec_ex
                        if use_clean_manual_grade and is_print_readout(readout_mode) and float(print_grain_strength) > 1e-5:
                            print_rad = max(0.08, eff_radius * 0.48)
                            print_s = min(1.0, float(grain_strength) * float(print_grain_strength) * 0.50)
                            y_macro = _separable_gaussian_blur(x.clamp(0.0, 1.0), 1.0)
                            y_p_g = render_stochastic_grain(
                                y_macro,
                                grain_radius=print_rad,
                                grain_dev=grain_dev * 0.7,
                                sigma_filter=max(sigma_filter * 0.8, 0.45),
                                quality="fast" if quality in ("balanced", "high", "ultra") else quality,
                                grain_mode=eff_grain_mode,
                                grain_strength=print_s,
                                color_correlation=min(1.0, float(color_correlation) + 0.18),
                                dye_channel_mult=eff_dye_mult,
                                film_format=film_format,
                                seed=(int(seed) ^ 0x5BF03635) & 0x7FFFFFFF,
                                frame_offset=abs_frame_offset,
                                constant_frame=constant_frame,
                                constant_planes=constant_planes,
                                backend=backend,
                                reference_frame_width=ref_w,
                                cloud_kappa=max(eff_kappa * 1.15, 1.8) if eff_kappa > 0.0 else 0.0,
                                sublayer_rolloff=False,
                                anamorphic_squeeze=eff_squeeze,
                            )
                            x = (x + (y_p_g - y_macro) * readout_grain_comp).clamp(min=0.0)
                # Stage 7: Shared Scanner Readout MTF, Film Damage, Scanner Acutance, Gate Overscan & Output Encode
                if sigma_readout > 0.08:
                    x = apply_scanner_readout_mtf(x, sigma_readout, anamorphic_squeeze=eff_squeeze)
                if enable_halation_gate and float(film_damage) > 1e-5:
                    x = apply_film_damage(x, film_damage, px_per_um=px_per_um, seed=seed, frame_offset=abs_frame_offset)
                if enable_halation_gate and float(scanner_acutance) > 1e-5:
                    x = apply_scanner_acutance(x, scanner_acutance)
                if enable_halation_gate and float(gate_overscan) > 1e-5:
                    x = apply_gate_overscan(x, gate_overscan, film_format=film_format)
                if eff_hi_exp > 1e-6 and not use_physical_color:
                    x = compress_highlights(x, eff_hi_exp)
                if not hdr_out_headroom:
                    if use_physical_color:
                        x = compress_rgb_gamut(x)
                    elif hdr_to_sdr_tonemap or eff_hi_exp > 1e-6 or (
                        enable_film_color and float(exposure_ev) > 1e-5
                    ) or (
                        enable_halation_gate
                        and (float(halation_strength) > 1e-5 or float(bloom_strength) > 1e-5)
                    ) or (eff_lens_optics and float(anamorphic_flare) > 1e-5):
                        # Smoothly roll off additive bloom/halation or post-Reinhard peaks above 0.93
                        # instead of flat-clipping specular highlights at 1.000.
                        x = tone_map_hdr_to_sdr(x, knee=0.93, ceiling=0.996)
                    elif is_scene_referred(eff_in_space):
                        x = tone_map_hdr_to_sdr(x, knee=0.58, ceiling=0.985)
                    elif enable_grain:
                        x = compress_rgb_gamut(x)

                x = from_linear(x, eff_out_space)
                if enable_film_color and not unbounded_out:
                    x = apply_tpdf_dither(x, mode=dither, seed=seed, frame_offset=abs_frame_offset)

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

            out_bounded = processed.clamp(min=0.0) if unbounded_out else processed.clamp(0.0, 1.0)
            out_chunks.append(out_bounded.to(device=orig_device, dtype=orig_dtype))

            if progress_callback is not None:
                progress_callback(end, b)

    return torch.cat(out_chunks, dim=0)
