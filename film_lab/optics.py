"""Optical & mechanical cinema film effects: Gate Weave, MTF pre-softening, Halation/Bloom, Scanner PSF."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

LENS_DIFFUSION_FILTERS = (
    "Black Pro-Mist",
    "Glimmerglass",
    "Hollywood Black Magic",
)

ANAMORPHIC_SQUEEZE_MODES = ("1.0x", "1.33x", "1.5x", "1.8x", "2.0x")
ANAMORPHIC_SQUEEZE_FACTORS: Dict[str, float] = {
    "1.0x": 1.0,
    "1.33x": 1.33,
    "1.5x": 1.5,
    "1.8x": 1.8,
    "2.0x": 2.0,
}

ANAMORPHIC_FLARE_TINTS = ("Blue", "Amber", "Neutral")
ANAMORPHIC_FLARE_TINT_RGB: Dict[str, Tuple[float, float, float]] = {
    "Blue": (0.18, 0.50, 1.00),
    "Amber": (1.00, 0.58, 0.16),
    "Neutral": (0.95, 0.97, 1.00),
}


def parse_anamorphic_squeeze(mode: Any) -> float:
    """Resolve anamorphic squeeze string or numeric factor into [1.0, 2.5]."""
    if isinstance(mode, (int, float)):
        return max(1.0, min(float(mode), 2.5))
    s = str(mode or "1.0x").strip()
    if s in ANAMORPHIC_SQUEEZE_FACTORS:
        return ANAMORPHIC_SQUEEZE_FACTORS[s]
    try:
        return max(1.0, min(float(s.rstrip("xX")), 2.5))
    except ValueError:
        return 1.0


OPTICS_PRESETS: Dict[str, Dict[str, Any]] = {
    "Modern Cinema (Clean)": {
        "lens_diffusion_filter": "Black Pro-Mist",
        "diffusion_strength": 0.0,
        "anamorphic_squeeze": "1.0x",
        "lens_edge_softness": 0.0,
        "chromatic_aberration": 0.0,
        "anamorphic_flare": 0.0,
        "anamorphic_flare_tint": "Blue",
        "turbidity_strength": 0.75,
        "halation_strength": 0.28,
        "halation_radius": 28.0,
        "halation_aura": 0.25,
        "halation_threshold": 0.62,
        "bloom_strength": 0.06,
        "lens_vignette": 0.0,
        "veiling_glare": 0.60,
        "pre_mtf_blur": 0.0,
        "gate_weave": 0.50,
        "film_breath": 0.0,
        "film_damage": 0.0,
        "scanner_acutance": 0.08,
    },
    "Black Pro-Mist 1/4": {
        "lens_diffusion_filter": "Black Pro-Mist",
        "diffusion_strength": 0.45,
        "anamorphic_squeeze": "1.0x",
        "lens_edge_softness": 0.0,
        "chromatic_aberration": 0.0,
        "anamorphic_flare": 0.0,
        "anamorphic_flare_tint": "Blue",
        "turbidity_strength": 0.80,
        "halation_strength": 0.35,
        "halation_radius": 30.0,
        "halation_aura": 0.30,
        "halation_threshold": 0.58,
        "bloom_strength": 0.14,
        "lens_vignette": 0.15,
        "veiling_glare": 0.75,
        "pre_mtf_blur": 0.10,
        "gate_weave": 0.50,
        "film_breath": 0.0,
        "film_damage": 0.0,
        "scanner_acutance": 0.06,
    },
    "Glimmerglass (Dreamy Glow)": {
        "lens_diffusion_filter": "Glimmerglass",
        "diffusion_strength": 0.65,
        "anamorphic_squeeze": "1.0x",
        "lens_edge_softness": 0.0,
        "chromatic_aberration": 0.0,
        "anamorphic_flare": 0.0,
        "anamorphic_flare_tint": "Blue",
        "turbidity_strength": 0.85,
        "halation_strength": 0.32,
        "halation_radius": 34.0,
        "halation_aura": 0.40,
        "halation_threshold": 0.56,
        "bloom_strength": 0.22,
        "lens_vignette": 0.12,
        "veiling_glare": 0.80,
        "pre_mtf_blur": 0.05,
        "gate_weave": 0.40,
        "film_breath": 0.0,
        "film_damage": 0.0,
        "scanner_acutance": 0.06,
    },
    "Vintage 1970s Prime": {
        "lens_diffusion_filter": "Hollywood Black Magic",
        "diffusion_strength": 0.25,
        "anamorphic_squeeze": "1.0x",
        "lens_edge_softness": 0.25,
        "chromatic_aberration": 0.18,
        "anamorphic_flare": 0.0,
        "anamorphic_flare_tint": "Amber",
        "turbidity_strength": 1.05,
        "halation_strength": 0.40,
        "halation_radius": 32.0,
        "halation_aura": 0.35,
        "halation_threshold": 0.58,
        "bloom_strength": 0.18,
        "lens_vignette": 0.55,
        "veiling_glare": 1.40,
        "pre_mtf_blur": 0.35,
        "gate_weave": 0.75,
        "film_breath": 0.08,
        "film_damage": 0.0,
        "scanner_acutance": 0.04,
    },
    "Night Neon (Heavy Halation)": {
        "lens_diffusion_filter": "Black Pro-Mist",
        "diffusion_strength": 0.35,
        "anamorphic_squeeze": "1.0x",
        "lens_edge_softness": 0.0,
        "chromatic_aberration": 0.0,
        "anamorphic_flare": 0.0,
        "anamorphic_flare_tint": "Blue",
        "turbidity_strength": 0.85,
        "halation_strength": 0.85,
        "halation_radius": 44.0,
        "halation_aura": 0.75,
        "halation_threshold": 0.52,
        "bloom_strength": 0.24,
        "lens_vignette": 0.25,
        "veiling_glare": 0.90,
        "pre_mtf_blur": 0.0,
        "gate_weave": 0.50,
        "film_breath": 0.0,
        "film_damage": 0.0,
        "scanner_acutance": 0.08,
    },
    "Archival / Home Movie": {
        "lens_diffusion_filter": "Black Pro-Mist",
        "diffusion_strength": 0.20,
        "anamorphic_squeeze": "1.0x",
        "lens_edge_softness": 0.30,
        "chromatic_aberration": 0.22,
        "anamorphic_flare": 0.0,
        "anamorphic_flare_tint": "Amber",
        "turbidity_strength": 1.25,
        "halation_strength": 0.45,
        "halation_radius": 36.0,
        "halation_aura": 0.40,
        "halation_threshold": 0.56,
        "bloom_strength": 0.15,
        "lens_vignette": 0.65,
        "veiling_glare": 1.60,
        "pre_mtf_blur": 0.45,
        "gate_weave": 1.60,
        "film_breath": 0.35,
        "film_damage": 0.55,
        "scanner_acutance": 0.02,
    },
    "Studio Technical (Crisp)": {
        "lens_diffusion_filter": "Black Pro-Mist",
        "diffusion_strength": 0.0,
        "anamorphic_squeeze": "1.0x",
        "lens_edge_softness": 0.0,
        "chromatic_aberration": 0.0,
        "anamorphic_flare": 0.0,
        "anamorphic_flare_tint": "Neutral",
        "turbidity_strength": 0.35,
        "halation_strength": 0.10,
        "halation_radius": 18.0,
        "halation_aura": 0.10,
        "halation_threshold": 0.75,
        "bloom_strength": 0.0,
        "lens_vignette": 0.0,
        "veiling_glare": 0.15,
        "pre_mtf_blur": 0.0,
        "gate_weave": 0.0,
        "film_breath": 0.0,
        "film_damage": 0.0,
        "scanner_acutance": 0.14,
    },
    "Anamorphic Scope (2x)": {
        "lens_diffusion_filter": "Black Pro-Mist",
        "diffusion_strength": 0.20,
        "anamorphic_squeeze": "2.0x",
        "lens_edge_softness": 0.35,
        "chromatic_aberration": 0.25,
        "anamorphic_flare": 0.45,
        "anamorphic_flare_tint": "Blue",
        "turbidity_strength": 0.85,
        "halation_strength": 0.34,
        "halation_radius": 30.0,
        "halation_aura": 0.30,
        "halation_threshold": 0.58,
        "bloom_strength": 0.10,
        "lens_vignette": 0.25,
        "veiling_glare": 0.85,
        "pre_mtf_blur": 0.0,
        "gate_weave": 0.50,
        "film_breath": 0.0,
        "film_damage": 0.0,
        "scanner_acutance": 0.06,
    },
    "Custom (Manual)": {},
}

OPTICS_PRESET_NAMES: Tuple[str, ...] = tuple(OPTICS_PRESETS.keys())


def _hash_to_unit(seed: int, frame_idx: int, channel: int) -> float:
    """Deterministic stateless integer hash mapped to [-1.0, 1.0]."""
    x = (int(seed) * 0x9E3779B1 + int(frame_idx) * 0x85EBCA77 + int(channel) * 0xC2B2AE3D) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    return (x / 2147483647.5) - 1.0


def apply_gate_weave(
    x_bchw: torch.Tensor,
    amplitude_px: float,
    seed: int = 12345,
    frame_offset: int = 0,
) -> torch.Tensor:
    """Chunk-invariant temporal gate weave (translation + micro-rotation).

    Uses a symmetric 5-tap FIR filter over pure per-frame hashes so processing
    video in chunks gives bit-identical motion to processing the whole batch.
    """
    amp = max(float(amplitude_px), 0.0)
    if amp <= 1e-5:
        return x_bchw

    b, _, h, w = x_bchw.shape
    if h < 4 or w < 4:
        return x_bchw

    fir_weights = (0.10, 0.20, 0.40, 0.20, 0.10)
    thetas = torch.zeros((b, 2, 3), device=x_bchw.device, dtype=torch.float32)

    for i in range(b):
        t = int(frame_offset) + i
        dx = 0.0
        dy = 0.0
        ang = 0.0
        for k, wt in enumerate(fir_weights, start=-2):
            dx += wt * _hash_to_unit(seed, t + k, 11)
            dy += wt * _hash_to_unit(seed, t + k, 23)
            ang += wt * _hash_to_unit(seed, t + k, 37)

        # Normalized coordinates in [-1, 1] correspond to half-extent (W/2, H/2)
        tx = (dx * amp * 2.0) / max(float(w), 1.0)
        ty = (dy * amp * 2.0) / max(float(h), 1.0)
        # Subtle micro-roll proportional to amplitude (max ~0.04 deg per 1 px weave)
        rad = ang * amp * 0.0007
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)

        thetas[i, 0, 0] = cos_a
        thetas[i, 0, 1] = -sin_a * (float(h) / max(float(w), 1.0))
        thetas[i, 0, 2] = tx
        thetas[i, 1, 0] = sin_a * (float(w) / max(float(h), 1.0))
        thetas[i, 1, 1] = cos_a
        thetas[i, 1, 2] = ty

    grid = F.affine_grid(thetas, size=x_bchw.shape, align_corners=False)
    return F.grid_sample(
        x_bchw,
        grid,
        mode="bicubic",
        padding_mode="reflection",
        align_corners=False,
    ).clamp(min=0.0)


@lru_cache(maxsize=128)
def _cached_gaussian_1d(
    radius: int,
    sigma_q: float,
    device_type: str,
    device_index: int,
    dtype_str: str = "float32",
) -> torch.Tensor:
    device = torch.device(device_type, device_index) if device_type == "cuda" else torch.device(device_type)
    dtype = torch.float16 if dtype_str == "float16" else torch.float32
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    kernel_1d = torch.exp(-0.5 * (coords / max(sigma_q, 1e-4)) ** 2)
    return (kernel_1d / kernel_1d.sum().clamp(min=1e-8)).to(dtype=dtype)


def _separable_gaussian_blur_aniso(
    x_bchw: torch.Tensor,
    sigma_x: float,
    sigma_y: float,
    keep_dtype: bool = False,
) -> torch.Tensor:
    sx = float(sigma_x)
    sy = float(sigma_y)
    if sx <= 1e-4 and sy <= 1e-4:
        return x_bchw
    _, c, h, w = x_bchw.shape
    compute_dtype = torch.float16 if x_bchw.device.type == "cuda" else torch.float32
    dtype_str = "float16" if compute_dtype == torch.float16 else "float32"
    dev_idx = x_bchw.device.index if x_bchw.device.index is not None else 0

    y = x_bchw.to(dtype=compute_dtype)
    if sx > 1e-4 and w >= 2:
        rx = max(1, min(12, w - 1, int(math.ceil(2.8 * sx))))
        kx = _cached_gaussian_1d(rx, round(sx, 4), x_bchw.device.type, dev_idx, dtype_str)
        k_h = kx.view(1, 1, 1, -1).expand(c, 1, 1, -1)
        y = F.pad(y, (rx, rx, 0, 0), mode="reflect")
        y = F.conv2d(y, k_h, groups=c)

    if sy > 1e-4 and h >= 2:
        ry = max(1, min(12, h - 1, int(math.ceil(2.8 * sy))))
        ky = _cached_gaussian_1d(ry, round(sy, 4), x_bchw.device.type, dev_idx, dtype_str)
        k_v = ky.view(1, 1, -1, 1).expand(c, 1, -1, 1)
        y = F.pad(y, (0, 0, ry, ry), mode="reflect")
        y = F.conv2d(y, k_v, groups=c)

    return y if keep_dtype else y.to(dtype=torch.float32)


def _separable_gaussian_blur(
    x_bchw: torch.Tensor,
    sigma: float,
    keep_dtype: bool = False,
) -> torch.Tensor:
    return _separable_gaussian_blur_aniso(x_bchw, sigma, sigma, keep_dtype=keep_dtype)


@lru_cache(maxsize=128)
def _cached_erf_1d(
    radius: int,
    sigma_q: float,
    device_type: str,
    device_index: int,
    dtype_str: str = "float32",
) -> torch.Tensor:
    """Pixel-integrated Gaussian PSF kernel via erf(x +/- 0.5)."""
    device = torch.device(device_type, device_index) if device_type == "cuda" else torch.device(device_type)
    dtype = torch.float16 if dtype_str == "float16" else torch.float32
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    inv = 1.0 / (math.sqrt(2.0) * max(sigma_q, 1e-4))
    kernel_1d = 0.5 * (torch.erf((coords + 0.5) * inv) - torch.erf((coords - 0.5) * inv))
    return (kernel_1d / kernel_1d.sum().clamp(min=1e-8)).to(dtype=dtype)


def _separable_erf_blur_aniso(
    x_bchw: torch.Tensor,
    sigma_x: float,
    sigma_y: float,
    keep_dtype: bool = False,
) -> torch.Tensor:
    sx = float(sigma_x)
    sy = float(sigma_y)
    if sx <= 0.08 and sy <= 0.08:
        return x_bchw
    _, c, h, w = x_bchw.shape
    compute_dtype = torch.float32
    dtype_str = "float32"
    dev_idx = x_bchw.device.index if x_bchw.device.index is not None else 0

    y = x_bchw.to(dtype=compute_dtype)
    if sx > 0.08 and w >= 2:
        rx = max(1, min(12, w - 1, int(math.ceil(2.8 * sx + 0.5))))
        kx = _cached_erf_1d(rx, round(sx, 4), x_bchw.device.type, dev_idx, dtype_str)
        k_h = kx.view(1, 1, 1, -1).expand(c, 1, 1, -1)
        y = F.pad(y, (rx, rx, 0, 0), mode="reflect")
        y = F.conv2d(y, k_h, groups=c)

    if sy > 0.08 and h >= 2:
        ry = max(1, min(12, h - 1, int(math.ceil(2.8 * sy + 0.5))))
        ky = _cached_erf_1d(ry, round(sy, 4), x_bchw.device.type, dev_idx, dtype_str)
        k_v = ky.view(1, 1, -1, 1).expand(c, 1, -1, 1)
        y = F.pad(y, (0, 0, ry, ry), mode="reflect")
        y = F.conv2d(y, k_v, groups=c)

    return y if keep_dtype else y.to(dtype=torch.float32)


def _separable_erf_blur(
    x_bchw: torch.Tensor,
    sigma: float,
    keep_dtype: bool = False,
) -> torch.Tensor:
    return _separable_erf_blur_aniso(x_bchw, sigma, sigma, keep_dtype=keep_dtype)


def apply_pre_mtf(x_bchw: torch.Tensor, blur_sigma: float) -> torch.Tensor:
    """Soften digital/AI sharpness before exposing the simulated emulsion."""
    sig = float(blur_sigma)
    if sig <= 1e-4:
        return x_bchw
    if sig < 0.85:
        blurred = _separable_erf_blur(x_bchw, max(sig, 0.081)).clamp(min=0.0)
        if sig <= 0.12:
            t = sig / 0.12
            return (x_bchw + t * (blurred - x_bchw)).clamp(min=0.0)
        return blurred
    return _separable_gaussian_blur(x_bchw, sig).clamp(min=0.0)


def apply_veiling_glare(
    linear_bchw: torch.Tensor,
    glare_amount: float = 0.04,
) -> torch.Tensor:
    """Energy-conserving wide optical lens veiling glare prior to emulsion exposure."""
    g = min(max(float(glare_amount), 0.0), 0.45)
    if g <= 1e-5:
        return linear_bchw
    _, _, h, w = linear_bchw.shape
    glare_radius = max(24.0, 0.14 * float(max(h, w)))
    x_pos = linear_bchw.clamp(min=0.0)
    x_cap = x_pos / (1.0 + x_pos / 2.2)
    local_veil = _multi_scale_scatter(x_cap, glare_radius)
    global_veil = x_cap.mean(dim=(2, 3), keepdim=True)
    scattered = 0.72 * local_veil + 0.28 * global_veil
    return ((1.0 - g) * linear_bchw + g * scattered).clamp(min=0.0)


def apply_frieser_turbidity(
    linear_bchw: torch.Tensor,
    turbidity_um: Tuple[float, float, float] = (8.5, 5.2, 3.2),
    unscattered_frac: Tuple[float, float, float] = (0.64, 0.72, 0.80),
    px_per_um: float = 0.08,
    strength: float = 1.0,
    anamorphic_squeeze: float = 1.0,
) -> torch.Tensor:
    """Heinz Frieser multi-layer emulsion turbidity PSF in linear exposure [B, 3, H, W].

    Calibrated to real motion-picture emulsion MTF (~35-45 cy/mm at 50% response):
    each layer (Red deepest > Green middle > Blue top) retains a sharp unscattered
    Dirac core plus a 3-scale exponential-tail scatter halo without digital Gaussian mush.
    When `anamorphic_squeeze > 1.0`, horizontal emulsion scatter stretches upon desqueeze.
    """
    s = max(float(strength), 0.0)
    if s <= 1e-5 or linear_bchw.shape[1] != 3:
        return linear_bchw

    _, _, h, w = linear_bchw.shape
    if h < 2 or w < 2:
        return linear_bchw

    sq = max(float(anamorphic_squeeze), 1.0)
    scale_mults = (0.55, 1.65, 4.00)
    scale_wts = (0.42, 0.36, 0.22)
    ell_pxs = [float(turbidity_um[ci]) * 2.2 * float(px_per_um) * s for ci in range(3)]
    w_scats = [
        0.0
        if ell_pxs[ci] <= 0.02
        else min(1.0 - (min(max(float(unscattered_frac[ci]), 0.15), 0.95) ** (1.35 * s)), 0.92)
        for ci in range(3)
    ]
    if max(w_scats) <= 1e-6:
        return linear_bchw

    compute_dtype = torch.float16 if linear_bchw.device.type == "cuda" else torch.float32
    x_c = linear_bchw.to(dtype=compute_dtype)
    max_rx_allowed = min(12, w - 1)
    max_ry_allowed = min(12, h - 1)

    def _build_rgb_erf_kernel(sigmas_rgb: list[float], max_r: int) -> torch.Tensor:
        coords = torch.arange(-max_r, max_r + 1, device=linear_bchw.device, dtype=torch.float32)
        rows = []
        for ci in range(3):
            sig = sigmas_rgb[ci]
            if sig <= 0.08:
                row = torch.zeros_like(coords)
                row[max_r] = 1.0
            else:
                inv = 1.0 / (math.sqrt(2.0) * sig)
                row = 0.5 * (torch.erf((coords + 0.5) * inv) - torch.erf((coords - 0.5) * inv))
                row = row / row.sum().clamp(min=1e-8)
            rows.append(row)
        return torch.stack(rows, dim=0).to(dtype=compute_dtype)

    # Physical finite-aperture emulsion core PSF (eliminates artificial 1px Nyquist digital spike
    # while scaling with film format px_per_um, layer depth R>G>B, and anamorphic squeeze).
    s_core = min(s, 2.5) ** 0.75
    core_um = [math.sqrt(2.8 * 2.8 + (0.52 * float(turbidity_um[ci])) ** 2) * s_core for ci in range(3)]
    core_sy = [min(core_um[ci] * float(px_per_um), 8.0) for ci in range(3)]
    core_sx = [min(core_sy[ci] * sq, 10.0) for ci in range(3)]
    if max(core_sx) > 0.08 or max(core_sy) > 0.08:
        c_rx = max(1, min(max_rx_allowed, int(math.ceil(2.8 * max(core_sx) + 0.5))))
        c_ry = max(1, min(max_ry_allowed, int(math.ceil(2.8 * max(core_sy) + 0.5))))
        kc_h = _build_rgb_erf_kernel(core_sx, c_rx).view(3, 1, 1, -1)
        kc_v = _build_rgb_erf_kernel(core_sy, c_ry).view(3, 1, -1, 1)
        core_c = F.pad(x_c, (c_rx, c_rx, 0, 0), mode="reflect")
        core_c = F.conv2d(core_c, kc_h, groups=3)
        core_c = F.pad(core_c, (0, 0, c_ry, c_ry), mode="reflect")
        core_c = F.conv2d(core_c, kc_v, groups=3)
    else:
        core_c = x_c

    halo = torch.zeros_like(x_c)
    for mult, wt in zip(scale_mults, scale_wts):
        sigmas_y = [min(max(ell_pxs[ci] * mult, 0.35), 14.0) if w_scats[ci] > 1e-6 else 0.0 for ci in range(3)]
        sigmas_x = [min(max(ell_pxs[ci] * mult * sq, 0.35), 14.0) if w_scats[ci] > 1e-6 else 0.0 for ci in range(3)]
        max_rx = max(1, min(max_rx_allowed, int(math.ceil(2.8 * max(sigmas_x) + 0.5))))
        max_ry = max(1, min(max_ry_allowed, int(math.ceil(2.8 * max(sigmas_y) + 0.5))))
        k_h = _build_rgb_erf_kernel(sigmas_x, max_rx).view(3, 1, 1, -1)
        k_v = _build_rgb_erf_kernel(sigmas_y, max_ry).view(3, 1, -1, 1)
        y = F.pad(x_c, (max_rx, max_rx, 0, 0), mode="reflect")
        y = F.conv2d(y, k_h, groups=3)
        y = F.pad(y, (0, 0, max_ry, max_ry), mode="reflect")
        y = F.conv2d(y, k_v, groups=3)
        halo = halo + wt * y

    w_t = linear_bchw.new_tensor(w_scats, dtype=compute_dtype).view(1, 3, 1, 1)
    return ((1.0 - w_t) * core_c + w_t * halo).to(dtype=torch.float32).clamp(min=0.0)


def _multi_scale_scatter(src: torch.Tensor, radius: float, anamorphic_squeeze: float = 1.0) -> torch.Tensor:
    """O(HW) 4-octave dual-exponential pyramid scatter (independent of radius up to 120+ px)."""
    _, _, h, w = src.shape
    weights = (0.22, 0.28, 0.28, 0.22)
    eff_radius = float(radius)
    sq = max(float(anamorphic_squeeze), 1.0)

    # Wide diffuse scatter has negligible energy above half-Nyquist: process at 0.5x for large images.
    did_pre_down = eff_radius >= 14.0 and h >= 256 and w >= 256
    if did_pre_down:
        cur = F.interpolate(src, size=(h // 2, w // 2), mode="area")
        eff_radius *= 0.5
        wh, ww = cur.shape[2], cur.shape[3]
    else:
        cur = src
        wh, ww = h, w

    compute_dtype = torch.float16 if src.device.type == "cuda" else torch.float32
    accum = torch.zeros_like(cur, dtype=compute_dtype)
    cur = cur.to(dtype=compute_dtype)
    base_sigma = max(0.8, eff_radius / 5.0)

    for lvl, wt in enumerate(weights):
        sigma_lvl = min(max(base_sigma / (1.0 + 0.35 * lvl), 0.7), 8.0)
        sigma_x = min(sigma_lvl * sq, 12.0)
        blurred = _separable_gaussian_blur_aniso(cur, sigma_x, sigma_lvl, keep_dtype=True)
        up = (
            blurred
            if lvl == 0
            else F.interpolate(blurred, size=(wh, ww), mode="bilinear", align_corners=False)
        )
        accum.add_(up, alpha=wt)

        if lvl < len(weights) - 1:
            nh = max(2, blurred.shape[2] // 2)
            nw = max(2, blurred.shape[3] // 2)
            if nh >= 2 and nw >= 2:
                cur = F.interpolate(blurred, size=(nh, nw), mode="bilinear", align_corners=False)
            else:
                cur = blurred

    accum = accum.to(dtype=torch.float32)
    if did_pre_down:
        accum = F.interpolate(accum, size=(h, w), mode="bilinear", align_corners=False)
    return accum


def apply_lens_diffusion(
    linear_bchw: torch.Tensor,
    strength: float,
    filter_type: str = "Black Pro-Mist",
    res_scale: float = 1.0,
    anamorphic_squeeze: float = 1.0,
) -> torch.Tensor:
    """Pre-lens Mie forward-scatter optical diffusion filter (Pro-Mist, Glimmerglass, HBM).

    Uses zero-leak _smooth_excess (pure black stays exact 0.0) and DC-compensated outward
    specular bloom so flat fields preserve scene energy and neutrality while highlights bloom
    into adjacent darker regions. Supports anamorphic horizontal stretch.
    """
    s = max(float(strength), 0.0)
    if s <= 1e-5:
        return linear_bchw

    x = linear_bchw.clamp(min=0.0)
    sq = max(float(anamorphic_squeeze), 1.0)
    x_cap = x / (1.0 + x / 3.0)
    sc = max(float(res_scale), 0.25)
    near = _multi_scale_scatter(x_cap, max(4.0, 10.0 * sc), anamorphic_squeeze=sq)
    wide = _multi_scale_scatter(x_cap, max(12.0, 38.0 * sc), anamorphic_squeeze=sq)
    halo = 0.55 * near + 0.45 * wide

    ftype = str(filter_type or "Black Pro-Mist")
    if ftype == "Glimmerglass":
        # Preserves deeper contrast while wrapping speculars in pearlescent bloom
        hi = _smooth_excess(x, 0.35, knee=0.08)
        hi = hi / (1.0 + hi / 4.2)
        hi_scatter = (
            0.60 * _multi_scale_scatter(hi, max(6.0, 14.0 * sc), anamorphic_squeeze=sq)
            + 0.40 * _multi_scale_scatter(hi, max(14.0, 42.0 * sc), anamorphic_squeeze=sq)
        )
        hi_spill = (hi_scatter - hi).clamp(min=0.0)
        return ((1.0 - min(0.08 * s, 0.25)) * x + min(0.08 * s, 0.25) * halo + 0.62 * s * hi_spill).clamp(min=0.0)

    if ftype == "Hollywood Black Magic":
        sig_c = min(max(1.1 * sc, 0.4), 6.0)
        soft_core = _separable_gaussian_blur_aniso(x, min(sig_c * sq, 10.0), sig_c)
        mix_c = min(0.24 * s, 0.60)
        base = (1.0 - mix_c) * x + mix_c * soft_core
        hi = _smooth_excess(x, 0.30, knee=0.08)
        hi = hi / (1.0 + hi / 4.2)
        hi_scatter = _multi_scale_scatter(hi, max(10.0, 32.0 * sc), anamorphic_squeeze=sq)
        hi_spill = (hi_scatter - hi).clamp(min=0.0)
        return (base + 0.48 * s * hi_spill).clamp(min=0.0)

    # Black Pro-Mist: gentle contrast-lowering veiling mist + warm highlight halation bloom
    mist_w = min(0.14 * s, 0.38)
    hi = _smooth_excess(x, 0.28, knee=0.08)
    hi = hi / (1.0 + hi / 4.2)
    hi_halo = (
        0.50 * _multi_scale_scatter(hi, max(6.0, 12.0 * sc), anamorphic_squeeze=sq)
        + 0.50 * _multi_scale_scatter(hi, max(14.0, 40.0 * sc), anamorphic_squeeze=sq)
    )
    hi_spill = (hi_halo - hi).clamp(min=0.0)
    warm_tint = x.new_tensor((1.03, 1.00, 0.96)).view(1, 3, 1, 1) if x.shape[1] == 3 else 1.0
    return ((1.0 - mist_w) * x + mist_w * halo + 0.56 * s * hi_spill * warm_tint).clamp(min=0.0)


def apply_lens_edge_falloff(
    linear_bchw: torch.Tensor,
    strength: float,
    anamorphic_squeeze: float = 1.0,
    res_scale: float = 1.0,
    crop_uv_rect: Optional[Tuple[float, float, float, float]] = None,
    full_aspect: Optional[float] = None,
) -> torch.Tensor:
    """Field-curvature & peripheral MTF rolloff (center stays crisp, corners soften smoothly)."""
    s = max(float(strength), 0.0)
    if s <= 1e-5:
        return linear_bchw
    _, _, h, w = linear_bchw.shape
    if h < 4 or w < 4:
        return linear_bchw

    sq = max(float(anamorphic_squeeze), 1.0)
    u0, v0, u1, v1 = (-1.0, -1.0, 1.0, 1.0) if crop_uv_rect is None else crop_uv_rect
    ys = torch.linspace(v0, v1, h, device=linear_bchw.device, dtype=torch.float32)
    xs = torch.linspace(u0, u1, w, device=linear_bchw.device, dtype=torch.float32)
    aspect = float(full_aspect) if full_aspect is not None else (float(h) / max(float(w), 1.0))
    gy, gx = torch.meshgrid(ys * aspect, xs, indexing="ij")
    x_wt = 0.65 + 0.35 * sq if sq > 1.01 else 1.0
    r2 = (gx * gx * x_wt + gy * gy) / max(x_wt + aspect * aspect, 1e-4)

    t = ((r2 - 0.12) / 0.88).clamp(0.0, 1.0)
    w_edge = t * t * (3.0 - 2.0 * t)

    base_sig = min(max(2.6 * s * max(float(res_scale), 0.35), 0.4), 10.0)
    if sq > 1.01:
        sig_x = min(base_sig * (sq ** 0.55), 12.0)
        sig_y = max(base_sig / (sq ** 0.20), 0.35)
    else:
        sig_x = base_sig
        sig_y = base_sig

    blurred = _separable_gaussian_blur_aniso(linear_bchw, sig_x, sig_y)
    mix_w = (w_edge * min(0.85 * s, 0.95)).view(1, 1, h, w)
    return ((1.0 - mix_w) * linear_bchw + mix_w * blurred).clamp(min=0.0)


def apply_lateral_chromatic_aberration(
    linear_bchw: torch.Tensor,
    strength: float,
    anamorphic_squeeze: float = 1.0,
    crop_uv_rect: Optional[Tuple[float, float, float, float]] = None,
) -> torch.Tensor:
    """Lateral chromatic aberration in linear light: radial R/B dispersion, G stays crisp."""
    s = min(max(float(strength), 0.0), 2.5)
    if s <= 1e-5 or linear_bchw.shape[1] != 3:
        return linear_bchw
    b, _, h, w = linear_bchw.shape
    if h < 4 or w < 4:
        return linear_bchw

    sq = max(float(anamorphic_squeeze), 1.0)
    kx = 0.0024 * s * (sq ** 0.45)
    ky = 0.0024 * s / (sq ** 0.20)

    u0, v0, u1, v1 = (-1.0, -1.0, 1.0, 1.0) if crop_uv_rect is None else crop_uv_rect
    ys = torch.linspace(v0, v1, h, device=linear_bchw.device, dtype=torch.float32)
    xs = torch.linspace(u0, u1, w, device=linear_bchw.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    wx_r, wy_r = gx / (1.0 + kx), gy / (1.0 + ky)
    wx_b, wy_b = gx * (1.0 + kx), gy * (1.0 + ky)
    if crop_uv_rect is not None:
        du = max(u1 - u0, 1e-6)
        dv = max(v1 - v0, 1e-6)
        wx_r = 2.0 * (wx_r - u0) / du - 1.0
        wy_r = 2.0 * (wy_r - v0) / dv - 1.0
        wx_b = 2.0 * (wx_b - u0) / du - 1.0
        wy_b = 2.0 * (wy_b - v0) / dv - 1.0

    grid_r = torch.stack([wx_r, wy_r], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
    grid_b = torch.stack([wx_b, wy_b], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)

    r_warp = F.grid_sample(linear_bchw[:, 0:1], grid_r, mode="bilinear", padding_mode="border", align_corners=True)
    b_warp = F.grid_sample(linear_bchw[:, 2:3], grid_b, mode="bilinear", padding_mode="border", align_corners=True)
    return torch.cat([r_warp, linear_bchw[:, 1:2], b_warp], dim=1).clamp(min=0.0)


def _horizontal_streak_scatter(src: torch.Tensor, streak_len: float) -> torch.Tensor:
    """O(HW) 4-octave horizontal-only streak pyramid for cylindrical anamorphic flares."""
    _, _, h, w = src.shape
    weights = (0.16, 0.26, 0.30, 0.28)
    compute_dtype = torch.float16 if src.device.type == "cuda" else torch.float32
    accum = torch.zeros_like(src, dtype=compute_dtype)
    cur = src.to(dtype=compute_dtype)
    base_sigma = max(1.6, float(streak_len) / 6.0)

    for lvl, wt in enumerate(weights):
        sigma_lvl = min(max(base_sigma / (1.0 + 0.20 * lvl), 1.2), 11.0)
        blurred = _separable_gaussian_blur_aniso(cur, sigma_x=sigma_lvl, sigma_y=0.0, keep_dtype=True)
        up = (
            blurred
            if lvl == 0
            else F.interpolate(blurred, size=(h, w), mode="bilinear", align_corners=False)
        )
        accum.add_(up, alpha=wt)

        if lvl < len(weights) - 1:
            nw = max(2, blurred.shape[3] // 2)
            if nw >= 2:
                cur = F.interpolate(blurred, size=(h, nw), mode="bilinear", align_corners=False)
            else:
                cur = blurred

    accum = accum.to(dtype=torch.float32)
    return _separable_gaussian_blur_aniso(accum, sigma_x=0.0, sigma_y=0.55)


def apply_anamorphic_flare(
    linear_bchw: torch.Tensor,
    strength: float,
    tint_mode: str = "Blue",
    threshold: float = 0.68,
    res_scale: float = 1.0,
) -> torch.Tensor:
    """DC-compensated horizontal anamorphic streak flare from bright specular highlights."""
    s = min(max(float(strength), 0.0), 2.0)
    if s <= 1e-5:
        return linear_bchw
    _, c, h, w = linear_bchw.shape
    if h < 2 or w < 8:
        return linear_bchw

    if c == 3:
        luma = (
            0.38 * linear_bchw[:, 0:1]
            + 0.52 * linear_bchw[:, 1:2]
            + 0.10 * linear_bchw[:, 2:3]
        )
    else:
        luma = linear_bchw

    t = max(float(threshold), 0.65)
    t_lin = (t ** 2.2) if t <= 1.0 else t
    excess = _smooth_excess(luma, t_lin, knee=0.06)
    excess = excess / (1.0 + excess / 1.60)

    streak_len = max(16.0, 0.22 * float(w))
    streak = _horizontal_streak_scatter(excess, streak_len)
    spill = (streak - excess).clamp(min=0.0)

    if c == 3:
        tint_rgb = ANAMORPHIC_FLARE_TINT_RGB.get(str(tint_mode), ANAMORPHIC_FLARE_TINT_RGB["Blue"])
        tint_t = linear_bchw.new_tensor(tint_rgb).view(1, 3, 1, 1)
        return (linear_bchw + (1.15 * s) * spill * tint_t).clamp(min=0.0)
    return (linear_bchw + (1.15 * s) * spill).clamp(min=0.0)


def apply_lens_vignette(
    linear_bchw: torch.Tensor,
    strength: float,
    crop_uv_rect: Optional[Tuple[float, float, float, float]] = None,
    full_aspect: Optional[float] = None,
) -> torch.Tensor:
    """Physical optical cos^4(theta) lens falloff applied in linear photons before exposure."""
    s = max(float(strength), 0.0)
    if s <= 1e-5:
        return linear_bchw
    _, _, h, w = linear_bchw.shape
    u0, v0, u1, v1 = (-1.0, -1.0, 1.0, 1.0) if crop_uv_rect is None else crop_uv_rect
    ys = torch.linspace(v0, v1, h, device=linear_bchw.device, dtype=torch.float32)
    xs = torch.linspace(u0, u1, w, device=linear_bchw.device, dtype=torch.float32)
    aspect = float(full_aspect) if full_aspect is not None else (float(h) / max(float(w), 1.0))
    gy, gx = torch.meshgrid(ys * aspect, xs, indexing="ij")
    diag_norm = 1.0 + aspect * aspect
    r2 = (gx * gx + gy * gy) / max(diag_norm * 0.5, 1e-4)
    cos_theta = torch.rsqrt(1.0 + 0.34 * s * r2)
    falloff = (cos_theta * cos_theta * cos_theta * cos_theta).view(1, 1, h, w)
    return (linear_bchw * falloff).clamp(min=0.0)


def _smooth_excess(val: torch.Tensor, t_lin: float, knee: float = 0.08) -> torch.Tensor:
    """C1-smooth excess above t_lin that is strictly 0.0 for all val <= t_lin."""
    if t_lin <= 1e-5:
        return val.clamp(min=0.0)
    d = (val - t_lin).clamp(min=0.0)
    return (d * d) / (d + knee)


def apply_halation_and_bloom(
    linear_bchw: torch.Tensor,
    halation_strength: float = 0.25,
    halation_radius: float = 24.0,
    halation_threshold: float = 0.55,
    halation_tint: Tuple[float, float, float] = (1.0, 0.25, 0.04),
    bloom_strength: float = 0.0,
    bloom_radius: Optional[float] = None,
    halation_aura: float = 0.25,
    anamorphic_squeeze: float = 1.0,
) -> torch.Tensor:
    """Multi-layer physical Fresnel backscatter Halation + Aura + optical Bloom in linear light.

    Photons penetrating top Blue & middle Green emulsion layers reflect off the rear film base
    (governed by TIR angle & remjet absorption), re-exposing the deep Red layer tightly while
    intense highlights penetrate upward into the Green layer (warm amber/yellow inner core -> crimson fringe).
    Uses DC-compensated outward spill so uniform flat fields stay neutral and shadows have zero
    leakage, while supporting threshold-free mode when `halation_threshold <= 0.02`.
    """
    hal_s = max(float(halation_strength), 0.0)
    blm_s = max(float(bloom_strength), 0.0)
    if hal_s <= 1e-5 and blm_s <= 1e-5:
        return linear_bchw

    t = float(halation_threshold)
    t_lin = 0.0 if t <= 0.02 else ((t ** 2.2) if t <= 1.0 else t)
    sq = max(float(anamorphic_squeeze), 1.0)

    out = linear_bchw

    if hal_s > 1e-5 and linear_bchw.shape[1] == 3:
        # Per-layer spectral backscatter energy reaching rear substrate (Carey Lea yellow filter attenuates B)
        r_en = 0.62 * linear_bchw[:, 0:1] + 0.32 * linear_bchw[:, 1:2] + 0.06 * linear_bchw[:, 2:3]
        g_en = 0.30 * linear_bchw[:, 0:1] + 0.62 * linear_bchw[:, 1:2] + 0.08 * linear_bchw[:, 2:3]

        r_exc = _smooth_excess(r_en, t_lin, knee=0.08)
        r_exc = r_exc / (1.0 + r_exc / 2.20)

        g_exc = _smooth_excess(g_en, t_lin, knee=0.08)
        g_exc = g_exc / (1.0 + g_exc / 2.20)

        # Tier 1: Tight Fresnel/TIR core (yellow-amber inner core -> crimson outer fringe)
        core_rad = max(2.0, float(halation_radius))
        red_scatter = _multi_scale_scatter(r_exc, core_rad * 1.15, anamorphic_squeeze=sq)
        red_spill = (red_scatter - r_exc).clamp(min=0.0)
        # Green re-exposure only from stronger specular core (tighter inner penetration radius)
        green_src = g_exc * (g_exc / (g_exc + 0.30))
        green_penetration = _multi_scale_scatter(green_src, core_rad * 0.48, anamorphic_squeeze=sq)
        green_spill = (green_penetration - green_src).clamp(min=0.0)
        tint_r, tint_g, tint_b = float(halation_tint[0]), float(halation_tint[1]), float(halation_tint[2])
        is_mono_tint = abs(tint_r - tint_g) < 1e-4 and abs(tint_r - tint_b) < 1e-4
        if is_mono_tint:
            halo_rgb = (tint_r * (0.75 * red_spill + 0.25 * green_spill)).expand(-1, 3, -1, -1)
        else:
            stock_g_rel = min(max(tint_g / 0.25, 0.55), 1.45)
            halo_rgb = torch.cat(
                [
                    tint_r * red_spill,
                    tint_g * red_spill + (0.58 * stock_g_rel) * green_spill,
                    tint_b * red_spill + (0.06 * stock_g_rel) * green_spill,
                ],
                dim=1,
            )

        # Tier 2: Wide multiple-bounce substrate Aura
        aura = max(float(halation_aura), 0.0)
        if aura > 1e-5:
            aura_scatter = _multi_scale_scatter(r_exc, min(core_rad * 2.8, 180.0), anamorphic_squeeze=sq)
            aura_spill = (aura_scatter - r_exc).clamp(min=0.0)
            if is_mono_tint:
                halo_rgb = halo_rgb + (0.90 * aura * tint_r) * aura_spill.expand(-1, 3, -1, -1)
            else:
                tint_t = linear_bchw.new_tensor((tint_r, tint_g * 0.65, tint_b * 0.50)).view(1, 3, 1, 1)
                halo_rgb = halo_rgb + (0.90 * aura) * aura_spill * tint_t

        out = out + hal_s * halo_rgb
    elif hal_s > 1e-5:
        excess = _smooth_excess(linear_bchw, t_lin, knee=0.08)
        excess = excess / (1.0 + excess / 2.20)
        scatter = _multi_scale_scatter(excess, max(2.0, float(halation_radius)), anamorphic_squeeze=sq)
        out = out + hal_s * (scatter - excess).clamp(min=0.0)

    if blm_s > 1e-5:
        t_blm = 0.0 if t_lin <= 1e-5 else t_lin * 0.85
        excess_rgb = _smooth_excess(linear_bchw, t_blm, knee=0.08)
        excess_rgb = excess_rgb / (1.0 + excess_rgb / 1.45)
        eff_blm_rad = max(4.0, float(bloom_radius)) if bloom_radius is not None else max(12.0, float(halation_radius) * 1.25)
        bloom = _multi_scale_scatter(excess_rgb, eff_blm_rad, anamorphic_squeeze=sq)
        out = out + blm_s * (bloom - excess_rgb).clamp(min=0.0)

    return out.clamp(min=0.0)


def apply_callier_contrast(
    u_density_bchw: torch.Tensor,
    callier_factor: float = 0.0,
) -> torch.Tensor:
    """Simulate Callier Q-factor (directional/collimated condenser vs diffuse light contrast)."""
    q = max(float(callier_factor), 0.0)
    if q <= 1e-5:
        return u_density_bchw
    u = u_density_bchw.clamp(0.0, 1.0)
    fine = _separable_gaussian_blur(u, 0.55)
    coarse = _separable_gaussian_blur(u, 1.65)
    mid_weight = 4.0 * u * (1.0 - u)
    return (u + mid_weight * (0.78 * q * (fine - coarse) + 0.45 * (q * q) * (coarse - 0.5))).clamp(0.0, 1.0)


def compute_readout_mtf_rms_comp(
    sigma_px: float,
    anamorphic_squeeze: float = 1.0,
    rho_lag1: float = 0.42,
) -> float:
    """Wiener-Khinchin inverse RMS factor so shared scanner aperture preserves calibrated Selwyn grain RMS."""
    sig = float(sigma_px)
    if sig <= 0.08:
        return 1.0
    sq = max(float(anamorphic_squeeze), 1.0)
    sig_y = min(sig, 0.75)
    sig_x = min(sig_y * (sq ** 0.35), 0.90)

    def _var_1d(s_axis: float) -> float:
        r = max(1, min(12, int(math.ceil(2.8 * s_axis + 0.5))))
        k = _cached_erf_1d(r, round(s_axis, 4), "cpu", 0, "float32")
        return float((k * k).sum().item()) + float(rho_lag1) * float((k[:-1] * k[1:]).sum().item())

    rms_2d = math.sqrt(max(_var_1d(sig_x) * _var_1d(sig_y), 0.20))
    return min(1.0 / rms_2d, 1.45)


def apply_scanner_readout_mtf(
    x_bchw: torch.Tensor,
    sigma_px: float,
    anamorphic_squeeze: float = 1.0,
) -> torch.Tensor:
    """Shared optical aperture PSF of scanner/enlarger reading film detail and grain together."""
    sig = float(sigma_px)
    if sig <= 0.08:
        return x_bchw
    sq = max(float(anamorphic_squeeze), 1.0)
    sig_y = min(sig, 0.75)
    sig_x = min(sig_y * (sq ** 0.35), 0.90)
    return _separable_erf_blur_aniso(x_bchw, sig_x, sig_y).clamp(min=0.0)


def apply_scanner_acutance(
    x_bchw: torch.Tensor,
    amount: float,
    sigma: float = 0.7,
) -> torch.Tensor:
    """Post-grain optical scanner clump-bandpass acutance (avoids sharpening 1px noise)."""
    amt = max(float(amount), 0.0)
    if amt <= 1e-5:
        return x_bchw
    fine = _separable_gaussian_blur(x_bchw, 0.50)
    coarse = _separable_gaussian_blur(x_bchw, max(float(sigma) * 2.0, 1.4))
    return (x_bchw + 1.45 * amt * (fine - coarse)).clamp(min=0.0)


def apply_film_breath(
    linear_bchw: torch.Tensor,
    strength: float,
    seed: int = 12345,
    frame_offset: int = 0,
) -> torch.Tensor:
    """Chunk-invariant frame-to-frame emulsion development & projection lamp flicker/breath."""
    s = max(float(strength), 0.0)
    if s <= 1e-5:
        return linear_bchw
    b = linear_bchw.shape[0]
    fir = (0.06, 0.12, 0.20, 0.24, 0.20, 0.12, 0.06)
    scales = torch.ones((b, linear_bchw.shape[1], 1, 1), device=linear_bchw.device, dtype=torch.float32)
    for i in range(b):
        t = int(frame_offset) + i
        ev_jitter = 0.0
        wb_jitter = 0.0
        for k, wt in enumerate(fir, start=-3):
            ev_jitter += wt * _hash_to_unit(seed ^ 0x51A7, t + k, 71)
            wb_jitter += wt * _hash_to_unit(seed ^ 0x9C3D, t + k, 89)
        exp_gain = 2.0 ** (0.045 * s * ev_jitter)
        if linear_bchw.shape[1] == 3:
            scales[i, 0, 0, 0] = exp_gain * (1.0 + 0.018 * s * wb_jitter)
            scales[i, 1, 0, 0] = exp_gain
            scales[i, 2, 0, 0] = exp_gain * (1.0 - 0.018 * s * wb_jitter)
        else:
            scales[i, :, 0, 0] = exp_gain
    return (linear_bchw * scales).clamp(min=0.0)


def apply_film_damage(
    x_bchw: torch.Tensor,
    strength: float,
    px_per_um: float = 0.08,
    seed: int = 12345,
    frame_offset: int = 0,
) -> torch.Tensor:
    """Chunk-invariant procedural dust specks and bent lint fibers."""
    s = min(max(float(strength), 0.0), 2.0)
    if s <= 1e-5:
        return x_bchw
    b, _, h, w = x_bchw.shape
    if h < 16 or w < 16:
        return x_bchw

    res_sc = max(min(w, h) / 1080.0, 0.35)
    n_specks = max(2, int(round(12 * s)))
    n_hairs = max(1, int(round(3 * s))) if s >= 0.15 else 0

    mask_total = torch.ones((b, 1, h, w), device=x_bchw.device, dtype=torch.float32)

    for i in range(b):
        t = int(frame_offset) + i
        frame_att = torch.ones((1, 1, h, w), device=x_bchw.device, dtype=torch.float32)

        # Dust specks (sub-pixel optical soft spots)
        for p in range(n_specks):
            cx = int((0.5 * (_hash_to_unit(seed, t * 97 + p, 101) + 1.0)) * (w - 4)) + 2
            cy = int((0.5 * (_hash_to_unit(seed, t * 97 + p, 203) + 1.0)) * (h - 4)) + 2
            rad = (0.9 + 1.6 * (0.5 * (_hash_to_unit(seed, t * 97 + p, 307) + 1.0))) * res_sc
            opacity = (0.35 + 0.50 * (0.5 * (_hash_to_unit(seed, t * 97 + p, 409) + 1.0))) * min(s, 1.2)
            box = max(2, int(math.ceil(rad * 2.2)))
            x0, x1 = max(0, cx - box), min(w, cx + box + 1)
            y0, y1 = max(0, cy - box), min(h, cy + box + 1)
            yy = torch.arange(y0, y1, device=x_bchw.device, dtype=torch.float32).unsqueeze(1) - cy
            xx = torch.arange(x0, x1, device=x_bchw.device, dtype=torch.float32).unsqueeze(0) - cx
            d2 = (xx * xx + yy * yy) / max(rad * rad, 0.25)
            spot = 1.0 - min(opacity, 0.92) * torch.exp(-1.3 * d2)
            frame_att[0, 0, y0:y1, x0:x1] *= spot

        # Tiny bent lint fibers via 12-segment rasterization inside a local bounding box
        for l_idx in range(n_hairs):
            cx = (0.5 * (_hash_to_unit(seed ^ 0x1F2E, t * 31 + l_idx, 11) + 1.0)) * (w - 16) + 8
            cy = (0.5 * (_hash_to_unit(seed ^ 0x1F2E, t * 31 + l_idx, 29) + 1.0)) * (h - 16) + 8
            ang = _hash_to_unit(seed, t * 31 + l_idx, 43) * math.pi
            length = (8.0 + 14.0 * abs(_hash_to_unit(seed, t * 31 + l_idx, 59))) * res_sc
            bend = _hash_to_unit(seed, t * 31 + l_idx, 73) * length * 0.45
            dx, dy = math.cos(ang) * length * 0.5, math.sin(ang) * length * 0.5
            p0x, p0y = cx - dx, cy - dy
            p2x, p2y = cx + dx, cy + dy
            p1x, p1y = cx - math.sin(ang) * bend, cy + math.cos(ang) * bend

            box = max(6, int(math.ceil(length * 0.8)) + 3)
            x0, x1 = max(0, int(cx) - box), min(w, int(cx) + box + 1)
            y0, y1 = max(0, int(cy) - box), min(h, int(cy) + box + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            ts = torch.linspace(0.0, 1.0, 14, device=x_bchw.device, dtype=torch.float32)
            bx = (1 - ts) ** 2 * p0x + 2 * (1 - ts) * ts * p1x + ts * ts * p2x
            by = (1 - ts) ** 2 * p0y + 2 * (1 - ts) * ts * p1y + ts * ts * p2y
            yy = torch.arange(y0, y1, device=x_bchw.device, dtype=torch.float32).view(-1, 1, 1)
            xx = torch.arange(x0, x1, device=x_bchw.device, dtype=torch.float32).view(1, -1, 1)
            min_d2 = ((xx - bx.view(1, 1, -1)) ** 2 + (yy - by.view(1, 1, -1)) ** 2).min(dim=-1).values
            lw = max(0.55 * res_sc, 0.55)
            hair = 1.0 - min(0.80 * s, 0.90) * torch.exp(-min_d2 / (lw * lw))
            frame_att[0, 0, y0:y1, x0:x1] *= hair

        mask_total[i : i + 1] = frame_att

    return (x_bchw * mask_total).clamp(min=0.0)


def apply_gate_overscan(
    x_bchw: torch.Tensor,
    strength: float,
    film_format: str = "35mm 4-Perf",
) -> torch.Tensor:
    """Physical camera/projector film-gate frame border with format-appropriate corner rounding."""
    s = min(max(float(strength), 0.0), 1.0)
    if s <= 1e-5:
        return x_bchw
    _, _, h, w = x_bchw.shape
    if h < 16 or w < 16:
        return x_bchw

    border_frac = 0.038 * s
    bx = max(2.0, float(w) * border_frac)
    by = max(2.0, float(h) * border_frac)
    rad_mult = 2.6 if ("8mm" in film_format or "Super 8" in film_format) else (1.7 if "16mm" in film_format else 1.0)
    corner_r = max(3.0, min(w, h) * 0.018 * rad_mult * (0.4 + 0.6 * s))

    half_w = float(w) * 0.5 - bx - corner_r
    half_h = float(h) * 0.5 - by - corner_r
    yy = (torch.arange(h, device=x_bchw.device, dtype=torch.float32) + 0.5 - float(h) * 0.5).abs().unsqueeze(1)
    xx = (torch.arange(w, device=x_bchw.device, dtype=torch.float32) + 0.5 - float(w) * 0.5).abs().unsqueeze(0)

    qx = (xx - max(half_w, 1.0)).clamp(min=0.0)
    qy = (yy - max(half_h, 1.0)).clamp(min=0.0)
    sdf = torch.sqrt(qx * qx + qy * qy) - corner_r
    softness = max(0.45, min(w, h) * 0.0020)
    gate_mask = torch.sigmoid(-sdf / softness).view(1, 1, h, w)
    return (x_bchw * gate_mask).clamp(min=0.0)
