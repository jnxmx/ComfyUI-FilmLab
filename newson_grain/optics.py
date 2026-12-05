"""Optical & mechanical cinema film effects: Gate Weave, MTF pre-softening, Halation/Bloom, Scanner PSF."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn.functional as F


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


def apply_halation_and_bloom(
    linear_bchw: torch.Tensor,
    halation_strength: float = 0.25,
    halation_radius: float = 24.0,
    halation_threshold: float = 0.55,
    halation_tint: Tuple[float, float, float] = (1.0, 0.25, 0.04),
    bloom_strength: float = 0.0,
    bloom_radius: float = 28.0,
) -> torch.Tensor:
    """Apply physical red-orange film halation and optional neutral optical bloom in linear light."""
    hal_s = max(float(halation_strength), 0.0)
    blm_s = max(float(bloom_strength), 0.0)
    if hal_s <= 1e-5 and blm_s <= 1e-5:
        return linear_bchw

    t = float(halation_threshold)
    t_lin = (max(t, 0.0) ** 2.2) if t <= 1.0 else t

    out = linear_bchw

    if hal_s > 1e-5:
        # Smooth softplus excess above perceptual-to-linear threshold; weighted toward R/G specular light
        luma = (
            0.35 * linear_bchw[:, 0:1]
            + 0.55 * linear_bchw[:, 1:2]
            + 0.10 * linear_bchw[:, 2:3]
        )
        excess = F.softplus((luma - t_lin) * 10.0) / 10.0
        scatter = _multi_scale_scatter(excess, float(halation_radius))
        tint = linear_bchw.new_tensor(halation_tint).view(1, 3, 1, 1)
        out = out + hal_s * scatter * tint

    if blm_s > 1e-5:
        excess_rgb = F.softplus((linear_bchw - t_lin * 0.85) * 10.0) / 10.0
        bloom = _multi_scale_scatter(excess_rgb, max(12.0, float(halation_radius) * 1.25))
        out = out + blm_s * bloom

    return out.clamp(min=0.0)


def apply_scanner_acutance(
    x_bchw: torch.Tensor,
    amount: float,
    sigma: float = 0.7,
) -> torch.Tensor:
    """Post-grain optical scanner unsharp mask emphasizing grain edge acutance."""
    amt = max(float(amount), 0.0)
    if amt <= 1e-5:
        return x_bchw
    blurred = _separable_gaussian_blur(x_bchw, float(sigma))
    return (x_bchw + amt * (x_bchw - blurred)).clamp(min=0.0)
