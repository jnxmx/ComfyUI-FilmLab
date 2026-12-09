"""Optical & mechanical cinema film effects: Gate Weave, MTF pre-softening, Halation/Bloom, Scanner PSF."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

LENS_DIFFUSION_FILTERS = (
    "Black Pro-Mist",
    "Glimmerglass",
    "Hollywood Black Magic",
)

OPTICS_PRESETS: Dict[str, Dict[str, Any]] = {
    "Modern Cinema (Clean)": {
        "lens_diffusion_filter": "Black Pro-Mist",
        "diffusion_strength": 0.0,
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
        "turbidity_strength": 0.80,
        "halation_strength": 0.35,
        "halation_radius": 30.0,
        "halation_aura": 0.30,
        "halation_threshold": 0.55,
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
        "turbidity_strength": 0.85,
        "halation_strength": 0.32,
        "halation_radius": 34.0,
        "halation_aura": 0.40,
        "halation_threshold": 0.50,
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
        "turbidity_strength": 1.05,
        "halation_strength": 0.40,
        "halation_radius": 32.0,
        "halation_aura": 0.35,
        "halation_threshold": 0.52,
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
        "turbidity_strength": 0.85,
        "halation_strength": 0.85,
        "halation_radius": 44.0,
        "halation_aura": 0.75,
        "halation_threshold": 0.38,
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
        "turbidity_strength": 1.25,
        "halation_strength": 0.45,
        "halation_radius": 36.0,
        "halation_aura": 0.40,
        "halation_threshold": 0.50,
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


def _separable_gaussian_blur(x_bchw: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 1e-4:
        return x_bchw
    b, c, h, w = x_bchw.shape
    radius = max(1, min(12, int(math.ceil(2.8 * sigma))))
    coords = torch.arange(-radius, radius + 1, device=x_bchw.device, dtype=torch.float32)
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    # Keep padding smaller than spatial dims for tiny test tensors
    pad_x = min(radius, max(w - 1, 0))
    pad_y = min(radius, max(h - 1, 0))
    if pad_x == 0 or pad_y == 0:
        return x_bchw

    if pad_x != radius or pad_y != radius:
        # Fallback cropped kernel if tensor is tiny
        r = min(pad_x, pad_y)
        coords = torch.arange(-r, r + 1, device=x_bchw.device, dtype=torch.float32)
        kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
        kernel_1d = kernel_1d / kernel_1d.sum()
        radius = r

    k_h = kernel_1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    k_v = kernel_1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)

    compute_dtype = torch.float16 if x_bchw.device.type == "cuda" else torch.float32
    y = x_bchw.to(dtype=compute_dtype)
    k_h = k_h.to(dtype=compute_dtype)
    k_v = k_v.to(dtype=compute_dtype)

    y = F.pad(y, (radius, radius, 0, 0), mode="reflect")
    y = F.conv2d(y, k_h, groups=c)
    y = F.pad(y, (0, 0, radius, radius), mode="reflect")
    y = F.conv2d(y, k_v, groups=c)
    return y.to(dtype=torch.float32)


def apply_pre_mtf(x_bchw: torch.Tensor, blur_sigma: float) -> torch.Tensor:
    """Soften digital/AI sharpness before exposing the simulated emulsion."""
    if blur_sigma <= 1e-4:
        return x_bchw
    return _separable_gaussian_blur(x_bchw, float(blur_sigma)).clamp(min=0.0)


def apply_veiling_glare(
    linear_bchw: torch.Tensor,
    glare_amount: float = 0.004,
) -> torch.Tensor:
    """Energy-conserving wide optical lens veiling glare prior to emulsion exposure."""
    g = min(max(float(glare_amount), 0.0), 0.25)
    if g <= 1e-5:
        return linear_bchw
    _, _, h, w = linear_bchw.shape
    glare_radius = max(16.0, 0.06 * float(max(h, w)))
    scattered = _multi_scale_scatter(linear_bchw.clamp(min=0.0), glare_radius)
    return ((1.0 - g) * linear_bchw + g * scattered).clamp(min=0.0)


def apply_frieser_turbidity(
    linear_bchw: torch.Tensor,
    turbidity_um: Tuple[float, float, float] = (8.5, 5.2, 3.2),
    unscattered_frac: Tuple[float, float, float] = (0.64, 0.72, 0.80),
    px_per_um: float = 0.08,
    strength: float = 1.0,
) -> torch.Tensor:
    """Heinz Frieser multi-layer emulsion turbidity PSF in linear exposure [B, 3, H, W].

    Calibrated to real motion-picture emulsion MTF (~35-45 cy/mm at 50% response):
    each layer (Red deepest > Green middle > Blue top) retains a sharp unscattered
    Dirac core plus a 3-scale exponential-tail scatter halo without digital Gaussian mush.
    """
    s = max(float(strength), 0.0)
    if s <= 1e-5 or linear_bchw.shape[1] != 3:
        return linear_bchw

    out_channels = []
    # 3-scale exponential/Bessel-K0 approximation ratios & weights
    scale_mults = (0.55, 1.65, 4.00)
    scale_wts = (0.42, 0.36, 0.22)

    for ci in range(3):
        ch = linear_bchw[:, ci : ci + 1]
        # 2.2x physical emulsion+gate MTF calibration so 50% MTF matches ~35-45 cy/mm datasheets
        ell_px = float(turbidity_um[ci]) * 2.2 * float(px_per_um) * s
        if ell_px <= 0.02:
            out_channels.append(ch)
            continue

        # Smooth physical scattering weight: 0 at s=0, base_scatter at s=1.0, up to 0.92 at high s
        unscat = min(max(float(unscattered_frac[ci]), 0.15), 0.95)
        w_scat = min(1.0 - (unscat ** (1.35 * s)), 0.92)

        halo = torch.zeros_like(ch)
        for mult, wt in zip(scale_mults, scale_wts):
            sigma = min(max(ell_px * mult, 0.35), 14.0)
            halo = halo + wt * _separable_gaussian_blur(ch, sigma)

        out_channels.append((1.0 - w_scat) * ch + w_scat * halo)

    return torch.cat(out_channels, dim=1).clamp(min=0.0)


def _multi_scale_scatter(src: torch.Tensor, radius: float) -> torch.Tensor:
    """O(HW) 4-octave dual-exponential pyramid scatter (independent of radius up to 120+ px)."""
    _, _, h, w = src.shape
    weights = (0.22, 0.28, 0.28, 0.22)
    accum = torch.zeros_like(src)
    cur = src

    base_sigma = max(0.8, float(radius) / 5.0)

    for lvl, wt in enumerate(weights):
        sigma_lvl = min(max(base_sigma / (1.0 + 0.35 * lvl), 0.7), 8.0)
        blurred = _separable_gaussian_blur(cur, sigma_lvl)
        if lvl > 0:
            blurred = F.interpolate(
                blurred, size=(h, w), mode="bilinear", align_corners=False
            )
        accum = accum + wt * blurred

        if lvl < len(weights) - 1:
            nh = max(2, cur.shape[2] // 2)
            nw = max(2, cur.shape[3] // 2)
            if nh >= 2 and nw >= 2:
                cur = F.interpolate(blurred, size=(nh, nw), mode="bilinear", align_corners=False)
            else:
                cur = blurred

    return accum


def apply_lens_diffusion(
    linear_bchw: torch.Tensor,
    strength: float,
    filter_type: str = "Black Pro-Mist",
    res_scale: float = 1.0,
) -> torch.Tensor:
    """Pre-lens Mie forward-scatter optical diffusion filter (Pro-Mist, Glimmerglass, HBM)."""
    s = max(float(strength), 0.0)
    if s <= 1e-5:
        return linear_bchw

    x = linear_bchw.clamp(min=0.0)
    sc = max(float(res_scale), 0.25)
    near = _multi_scale_scatter(x, max(4.0, 10.0 * sc))
    wide = _multi_scale_scatter(x, max(12.0, 38.0 * sc))
    halo = 0.55 * near + 0.45 * wide

    ftype = str(filter_type or "Black Pro-Mist")
    if ftype == "Glimmerglass":
        # Preserves deeper contrast while wrapping speculars in pearlescent bloom
        hi = F.softplus((x - 0.35) * 8.0) / 8.0
        hi_scatter = 0.60 * _multi_scale_scatter(hi, max(6.0, 14.0 * sc)) + 0.40 * _multi_scale_scatter(hi, max(14.0, 42.0 * sc))
        return ((1.0 - min(0.08 * s, 0.25)) * x + min(0.08 * s, 0.25) * halo + 0.42 * s * hi_scatter).clamp(min=0.0)

    if ftype == "Hollywood Black Magic":
        soft_core = _separable_gaussian_blur(x, min(max(1.1 * sc, 0.4), 6.0))
        mix_c = min(0.24 * s, 0.60)
        base = (1.0 - mix_c) * x + mix_c * soft_core
        hi = F.softplus((x - 0.30) * 8.0) / 8.0
        return (base + 0.30 * s * _multi_scale_scatter(hi, max(10.0, 32.0 * sc))).clamp(min=0.0)

    # Black Pro-Mist: gentle shadow-lifting veiling mist + warm highlight halation bloom
    mist_w = min(0.14 * s, 0.38)
    hi = F.softplus((x - 0.28) * 8.0) / 8.0
    hi_halo = 0.50 * _multi_scale_scatter(hi, max(6.0, 12.0 * sc)) + 0.50 * _multi_scale_scatter(hi, max(14.0, 40.0 * sc))
    warm_tint = x.new_tensor((1.03, 1.00, 0.96)).view(1, 3, 1, 1) if x.shape[1] == 3 else 1.0
    return ((1.0 - mist_w) * x + mist_w * halo + 0.32 * s * hi_halo * warm_tint).clamp(min=0.0)


def apply_lens_vignette(linear_bchw: torch.Tensor, strength: float) -> torch.Tensor:
    """Physical optical cos^4(theta) lens falloff applied in linear photons before exposure."""
    s = max(float(strength), 0.0)
    if s <= 1e-5:
        return linear_bchw
    _, _, h, w = linear_bchw.shape
    ys = torch.linspace(-1.0, 1.0, h, device=linear_bchw.device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, w, device=linear_bchw.device, dtype=torch.float32)
    aspect = float(h) / max(float(w), 1.0)
    gy, gx = torch.meshgrid(ys * aspect, xs, indexing="ij")
    diag_norm = 1.0 + aspect * aspect
    r2 = (gx * gx + gy * gy) / max(diag_norm * 0.5, 1e-4)
    cos_theta = torch.rsqrt(1.0 + 0.34 * s * r2)
    falloff = (cos_theta * cos_theta * cos_theta * cos_theta).view(1, 1, h, w)
    return (linear_bchw * falloff).clamp(min=0.0)


def apply_halation_and_bloom(
    linear_bchw: torch.Tensor,
    halation_strength: float = 0.25,
    halation_radius: float = 24.0,
    halation_threshold: float = 0.55,
    halation_tint: Tuple[float, float, float] = (1.0, 0.25, 0.04),
    bloom_strength: float = 0.0,
    bloom_radius: float = 28.0,
    halation_aura: float = 0.25,
) -> torch.Tensor:
    """Multi-layer physical Fresnel backscatter Halation + Aura + optical Bloom in linear light.

    Photons penetrating top Blue & middle Green emulsion layers reflect off the rear film base
    (governed by TIR angle & remjet absorption), re-exposing the deep Red layer tightly while
    intense highlights penetrate upward into the Green layer (warm amber inner core -> crimson halo).
    Supports threshold-free physical mode when `halation_threshold <= 0.02`.
    """
    hal_s = max(float(halation_strength), 0.0)
    blm_s = max(float(bloom_strength), 0.0)
    if hal_s <= 1e-5 and blm_s <= 1e-5:
        return linear_bchw

    t = float(halation_threshold)
    t_lin = 0.0 if t <= 0.02 else ((t ** 2.2) if t <= 1.0 else t)

    out = linear_bchw

    if hal_s > 1e-5 and linear_bchw.shape[1] == 3:
        # Wavelength transmission reaching rear substrate through B/G/R layers
        luma = (
            0.38 * linear_bchw[:, 0:1]
            + 0.52 * linear_bchw[:, 1:2]
            + 0.10 * linear_bchw[:, 2:3]
        )
        if t_lin <= 1e-5:
            excess = luma.clamp(min=0.0)
        else:
            excess = F.softplus((luma - t_lin) * 10.0) / 10.0

        # Tier 1: Tight Fresnel/TIR core (inner amber-red core + wider deep red fringe)
        core_rad = max(2.0, float(halation_radius))
        red_scatter = _multi_scale_scatter(excess, core_rad * 1.15)
        # Green re-exposure only from stronger specular core (tighter inner penetration radius)
        green_penetration = _multi_scale_scatter(excess * (excess / (excess + 0.55)), core_rad * 0.65)
        tint_r, tint_g, tint_b = float(halation_tint[0]), float(halation_tint[1]), float(halation_tint[2])
        is_mono_tint = abs(tint_r - tint_g) < 1e-4 and abs(tint_r - tint_b) < 1e-4
        if is_mono_tint:
            halo_rgb = (tint_r * (0.75 * red_scatter + 0.25 * green_penetration)).expand(-1, 3, -1, -1)
        else:
            halo_rgb = torch.cat(
                [
                    tint_r * red_scatter,
                    tint_g * (0.45 * red_scatter + 0.90 * green_penetration),
                    tint_b * red_scatter,
                ],
                dim=1,
            )

        # Tier 2: Wide multiple-bounce substrate Aura
        aura = max(float(halation_aura), 0.0)
        if aura > 1e-5:
            aura_scatter = _multi_scale_scatter(excess, min(core_rad * 2.6, 160.0))
            if is_mono_tint:
                halo_rgb = halo_rgb + (0.45 * aura * tint_r) * aura_scatter.expand(-1, 3, -1, -1)
            else:
                tint_t = linear_bchw.new_tensor((tint_r, tint_g * 0.75, tint_b * 0.6)).view(1, 3, 1, 1)
                halo_rgb = halo_rgb + (0.45 * aura) * aura_scatter * tint_t

        out = out + hal_s * halo_rgb
    elif hal_s > 1e-5:
        excess = linear_bchw.clamp(min=0.0) if t_lin <= 1e-5 else (F.softplus((linear_bchw - t_lin) * 10.0) / 10.0)
        out = out + hal_s * _multi_scale_scatter(excess, max(2.0, float(halation_radius)))

    if blm_s > 1e-5:
        t_blm = 0.0 if t_lin <= 1e-5 else t_lin * 0.85
        excess_rgb = linear_bchw.clamp(min=0.0) if t_blm <= 1e-5 else (F.softplus((linear_bchw - t_blm) * 10.0) / 10.0)
        bloom = _multi_scale_scatter(excess_rgb, max(12.0, float(halation_radius) * 1.25))
        out = out + blm_s * bloom

    return out.clamp(min=0.0)


def apply_callier_contrast(
    u_density_bchw: torch.Tensor,
    callier_factor: float = 0.0,
) -> torch.Tensor:
    """Simulate Callier Q-factor (directional/collimated scanner vs diffuse light micro-contrast)."""
    q = max(float(callier_factor), 0.0)
    if q <= 1e-5:
        return u_density_bchw
    u = u_density_bchw.clamp(0.0, 1.0)
    fine = _separable_gaussian_blur(u, 0.55)
    coarse = _separable_gaussian_blur(u, 1.65)
    mid_weight = 4.0 * u * (1.0 - u)
    return (u + 0.70 * q * mid_weight * (fine - coarse)).clamp(0.0, 1.0)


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
    """Chunk-invariant procedural dust specks, bent lint hairs, and micro-scratches."""
    s = min(max(float(strength), 0.0), 2.0)
    if s <= 1e-5:
        return x_bchw
    b, _, h, w = x_bchw.shape
    if h < 16 or w < 16:
        return x_bchw

    res_sc = max(min(w, h) / 1080.0, 0.35)
    n_specks = max(2, int(round(12 * s)))
    n_hairs = max(1, int(round(3 * s))) if s >= 0.15 else 0
    has_scratch = s >= 0.45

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

        # Persistent subtle vertical transport micro-scratch (chunk-invariant piecewise drift)
        if has_scratch:
            sc_prob = 0.5 * (_hash_to_unit(seed ^ 0x7711, t // 3, 97) + 1.0)
            if sc_prob > 0.35:
                sx = (0.15 + 0.70 * 0.5 * (_hash_to_unit(seed ^ 0x7711, t // 3, 13) + 1.0)) * w
                sx += _hash_to_unit(seed, t, 53) * 1.2 * res_sc
                xs = torch.arange(w, device=x_bchw.device, dtype=torch.float32)
                sw = max(0.75 * res_sc, 0.65)
                col_mask = 1.0 - min(0.32 * s, 0.60) * torch.exp(-((xs - sx) ** 2) / (sw * sw))
                frame_att[0, 0] *= col_mask.view(1, w)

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
