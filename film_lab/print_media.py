"""Calibrated two-stage optical print media presets and Beer-Lambert print transform."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from .color_srgb import (
    _channel_dot,
    _from_perceptual,
    _to_perceptual,
    apply_stock_hue_response_params,
    compress_rgb_gamut,
)


@dataclass(frozen=True)
class PrintMediumPreset:
    """Calibrated optical print / RA-4 paper stock characteristics."""

    name: str
    exposure_gain: float
    matrix: Tuple[
        Tuple[float, float, float],
        Tuple[float, float, float],
        Tuple[float, float, float],
    ]
    subtractive_sat: float
    black_crush: float
    toe_gamma: float
    contrast_gain: float
    pivot: float
    white_ceil: float
    dmax_rgb: Tuple[float, float, float]
    hue_shifts: Tuple[float, float, float, float, float, float]
    sat_scales: Tuple[float, float, float, float, float, float]
    lum_shifts: Tuple[float, float, float, float, float, float]
    shadow_tint_rgb: Tuple[float, float, float]
    mid_tint_rgb: Tuple[float, float, float]
    high_tint_rgb: Tuple[float, float, float]


PRINT_MEDIA_PRESETS: Dict[str, PrintMediumPreset] = {
    "Fuji 3513 Print": PrintMediumPreset(
        name="Fuji 3513 Print",
        exposure_gain=0.92312,
        matrix=(
            (1.010, 0.085, -0.120),
            (0.114, 0.890, 0.001),
            (-0.035, 0.065, 0.970),
        ),
        subtractive_sat=0.04,
        black_crush=0.16,
        toe_gamma=0.88,
        contrast_gain=2.45,
        pivot=0.38,
        white_ceil=0.962,
        dmax_rgb=(0.052, 0.062, 0.058),
        hue_shifts=(0.28, 0.27125, 0.28, -0.04893, 0.27994, -0.28),
        sat_scales=(-0.18, -0.18, -0.18, -0.18, -0.18, -0.17582),
        lum_shifts=(-0.07622, 0.0702, 0.15, 0.14956, 0.04145, 0.15),
        shadow_tint_rgb=(-0.035, 0.022, 0.005),
        mid_tint_rgb=(-0.012, 0.016, -0.008),
        high_tint_rgb=(-0.005, 0.008, -0.022),
    ),
    "Kodak 2383 Print": PrintMediumPreset(
        name="Kodak 2383 Print",
        exposure_gain=0.92312,
        matrix=(
            (0.98179, -0.00746, -0.05263),
            (0.12121, 0.91983, 0.08536),
            (-0.03347, 0.17999, 0.87672),
        ),
        subtractive_sat=0.03,
        black_crush=0.16,
        toe_gamma=0.85,
        contrast_gain=2.29742,
        pivot=0.38,
        white_ceil=0.95,
        dmax_rgb=(0.055, 0.07133, 0.09072),
        hue_shifts=(0.05037, -0.28, 0.27996, 0.05306, 0.1412, -0.02865),
        sat_scales=(-0.18, -0.18, -0.03363, -0.18, -0.18, -0.18),
        lum_shifts=(-0.00524, 0.03003, 0.00506, 0.09027, 0.01167, 0.04005),
        shadow_tint_rgb=(0.06, -0.06, -0.06),
        mid_tint_rgb=(0.045, -0.045, -0.045),
        high_tint_rgb=(0.00408, -0.045, -0.04215),
    ),
    "Kodak Endura Paper (RA-4)": PrintMediumPreset(
        name="Kodak Endura Paper (RA-4)",
        exposure_gain=1.00504,
        matrix=(
            (1.08642, 0.01084, -0.10241),
            (0.0533, 0.91504, 0.01779),
            (0.02616, -0.00375, 0.98019),
        ),
        subtractive_sat=0.03,
        black_crush=0.10484,
        toe_gamma=1.19562,
        contrast_gain=1.6,
        pivot=0.38,
        white_ceil=0.985,
        dmax_rgb=(0.055, 0.055, 0.055),
        hue_shifts=(-0.07573, -0.05642, -0.02164, 0.01249, -0.04143, 0.27382),
        sat_scales=(0.34597, -0.0024, -0.01849, -0.10249, -0.04612, 0.35),
        lum_shifts=(0.15, 0.07731, 0.14981, 0.12688, 0.10556, 0.04431),
        shadow_tint_rgb=(0.0484, 0.05342, 0.04496),
        mid_tint_rgb=(-0.0189, -0.01127, -0.0279),
        high_tint_rgb=(-0.04244, -0.03872, -0.045),
    ),
}


def is_print_readout(readout_mode: str) -> bool:
    """Return True if readout_mode represents an optical print film or RA-4 paper stage."""
    return readout_mode in PRINT_MEDIA_PRESETS


def _soft_above(v: torch.Tensor, eps: float = 0.022) -> torch.Tensor:
    return 0.5 * (v + torch.sqrt(v * v + eps * eps))


def _diff_subtractive_sat(linear: torch.Tensor, amount: torch.Tensor | float) -> torch.Tensor:
    amt = amount if isinstance(amount, torch.Tensor) else linear.new_tensor(float(amount))
    x_safe = linear.clamp(min=1e-4)
    density = -torch.log10(x_safe)
    d_ref = density.min(dim=1, keepdim=True).values
    mean_d = density.mean(dim=1, keepdim=True)
    pos_d = density + amt * (density - d_ref).clamp(max=3.0)
    neg_d = mean_d + (1.0 + amt).clamp(min=0.0) * (density - mean_d)
    density_out = torch.where(amt >= 0.0, pos_d, neg_d)
    out = torch.pow(10.0, (-density_out).clamp(min=-6.0, max=6.0))
    return torch.where(linear > 1e-6, out, linear)


def _apply_print_tone_curve(
    s_sdr: torch.Tensor,
    black_crush: torch.Tensor | float,
    toe_gamma: torch.Tensor | float,
    contrast_gain: torch.Tensor | float,
    pivot: torch.Tensor | float,
) -> torch.Tensor:
    """Apply smooth shadow-crush, toe steepness, and anchored logistic H&D S-curve."""
    bc = black_crush if isinstance(black_crush, torch.Tensor) else s_sdr.new_tensor(float(black_crush))
    bc = bc.clamp(0.0, 0.30)
    denom = (1.0 - bc).clamp(min=1e-4)
    u0 = _soft_above(-bc / denom)
    u1 = _soft_above((1.0 - bc) / denom)
    t_lin = ((_soft_above((s_sdr - bc) / denom) - u0) / (u1 - u0).clamp(min=1e-4)).clamp(0.0, 1.0)

    tg = toe_gamma if isinstance(toe_gamma, torch.Tensor) else s_sdr.new_tensor(float(toe_gamma))
    tg = tg.clamp(0.55, 2.2)
    t_toe = (t_lin + 1e-6).pow(tg) - (1e-6 ** tg)
    t_toe_max = ((1.0 + 1e-6) ** tg) - (1e-6 ** tg)
    t = (t_toe / t_toe_max.clamp(min=1e-4)).clamp(0.0, 1.0)

    gain = contrast_gain if isinstance(contrast_gain, torch.Tensor) else s_sdr.new_tensor(float(contrast_gain))
    gain = gain.clamp(0.15, 7.5)
    piv = pivot if isinstance(pivot, torch.Tensor) else s_sdr.new_tensor(float(pivot))
    piv = piv.clamp(0.20, 0.70)
    sig_t = torch.sigmoid(gain * (t - piv))
    sig_0 = torch.sigmoid(gain * (0.0 - piv))
    sig_1 = torch.sigmoid(gain * (1.0 - piv))
    return ((sig_t - sig_0) / (sig_1 - sig_0).clamp(min=1e-5)).clamp(0.0, 1.0)


def _apply_print_zonal_and_headroom(
    s_toned: torch.Tensor,
    s_ex: torch.Tensor,
    *,
    white_ceil: torch.Tensor | float,
    dmax_rgb: torch.Tensor,
    shadow_tint_rgb: torch.Tensor,
    mid_tint_rgb: torch.Tensor,
    high_tint_rgb: torch.Tensor,
    hdr_headroom: bool,
    is_bw: bool,
) -> torch.Tensor:
    """Apply zonal print split-toning, Dmax/Dmin scaling, HDR highlight recovery, and linear output."""
    if not is_bw:
        p_y = _channel_dot(s_toned, (0.2126, 0.7152, 0.0722)).clamp(0.0, 1.0)
        sh_w = (1.0 - p_y) * (1.0 - p_y)
        hi_w = p_y * p_y
        mid_w = 2.0 * p_y * (1.0 - p_y)
        tint_gain = (
            1.0
            + sh_w * shadow_tint_rgb.view(1, 3, 1, 1)
            + mid_w * mid_tint_rgb.view(1, 3, 1, 1)
            + hi_w * high_tint_rgb.view(1, 3, 1, 1)
        ).clamp(0.45, 1.65)
        s_toned = (s_toned * tint_gain).clamp(0.0, 1.2)

    wc = white_ceil if isinstance(white_ceil, torch.Tensor) else s_toned.new_tensor(float(white_ceil))
    wc = wc.clamp(0.82, 0.992)
    dmax = dmax_rgb.mean().view(1, 1, 1, 1) if is_bw else dmax_rgb.view(1, 3, 1, 1)
    dmax = dmax.clamp(0.0, 0.35)
    s_sdr_out = dmax + (wc - dmax) * s_toned

    if hdr_headroom:
        s_out = s_sdr_out + s_ex
    else:
        headroom_cap = (0.990 - wc).clamp(min=0.012)
        s_out = s_sdr_out + headroom_cap * (s_ex / (s_ex + headroom_cap * 1.35))

    y_out = _from_perceptual(s_out)
    if hdr_headroom:
        return y_out.clamp(min=0.0)
    return compress_rgb_gamut(y_out) if not is_bw else y_out.clamp(0.0, 1.0)


def apply_optical_print_medium_params(
    linear_bchw: torch.Tensor,
    *,
    exposure_gain: torch.Tensor | float,
    matrix: torch.Tensor,
    subtractive_sat: torch.Tensor | float,
    black_crush: torch.Tensor | float,
    toe_gamma: torch.Tensor | float,
    contrast_gain: torch.Tensor | float,
    pivot: torch.Tensor | float,
    white_ceil: torch.Tensor | float,
    dmax_rgb: torch.Tensor,
    hue_shifts: torch.Tensor,
    sat_scales: torch.Tensor,
    lum_shifts: torch.Tensor,
    shadow_tint_rgb: torch.Tensor,
    mid_tint_rgb: torch.Tensor,
    high_tint_rgb: torch.Tensor,
    bleach_bypass: float = 0.0,
    hdr_headroom: bool = False,
    is_bw: bool = False,
) -> torch.Tensor:
    """Differentiable Beer-Lambert + perceptual S-curve optical print stage in [B, 3, H, W]."""
    x = linear_bchw.clamp(min=0.0) * exposure_gain
    bb = min(max(float(bleach_bypass), 0.0), 1.0)

    if not is_bw:
        x = torch.einsum("ij,bjhw->bihw", matrix, x).clamp(min=0.0)
        if bb > 1e-5:
            # ENR / Bleach-Bypass print silver retention: desaturates dye chroma while silver boosts contrast
            lum = _channel_dot(x, (0.2126, 0.7152, 0.0722)).clamp(min=0.0)
            x = (x * (1.0 - 0.34 * bb) + lum * (0.34 * bb)).clamp(min=0.0)
        x = _diff_subtractive_sat(x, subtractive_sat)
        x = apply_stock_hue_response_params(x, hue_shifts, sat_scales, lum_shifts)

    s = _to_perceptual(x)
    eff_contrast = contrast_gain * (1.0 + 0.42 * bb) if bb > 1e-5 else contrast_gain
    s_toned = _apply_print_tone_curve(s.clamp(0.0, 1.0), black_crush, toe_gamma, eff_contrast, pivot)
    return _apply_print_zonal_and_headroom(
        s_toned,
        (s - 1.0).clamp(min=0.0),
        white_ceil=white_ceil,
        dmax_rgb=dmax_rgb,
        shadow_tint_rgb=shadow_tint_rgb,
        mid_tint_rgb=mid_tint_rgb,
        high_tint_rgb=high_tint_rgb,
        hdr_headroom=hdr_headroom,
        is_bw=is_bw,
    )


def apply_optical_print_medium(
    linear_bchw: torch.Tensor,
    readout_mode: str,
    *,
    bleach_bypass: float = 0.0,
    hdr_headroom: bool = False,
    is_bw: bool = False,
) -> torch.Tensor:
    """Apply calibrated optical print film or RA-4 paper transform on top of scanned negative light."""
    preset = PRINT_MEDIA_PRESETS.get(readout_mode)
    if preset is None:
        return linear_bchw

    return apply_optical_print_medium_params(
        linear_bchw,
        exposure_gain=preset.exposure_gain,
        matrix=linear_bchw.new_tensor(preset.matrix),
        subtractive_sat=preset.subtractive_sat,
        black_crush=preset.black_crush,
        toe_gamma=preset.toe_gamma,
        contrast_gain=preset.contrast_gain,
        pivot=preset.pivot,
        white_ceil=preset.white_ceil,
        dmax_rgb=linear_bchw.new_tensor(preset.dmax_rgb),
        hue_shifts=linear_bchw.new_tensor(preset.hue_shifts),
        sat_scales=linear_bchw.new_tensor(preset.sat_scales),
        lum_shifts=linear_bchw.new_tensor(preset.lum_shifts),
        shadow_tint_rgb=linear_bchw.new_tensor(preset.shadow_tint_rgb),
        mid_tint_rgb=linear_bchw.new_tensor(preset.mid_tint_rgb),
        high_tint_rgb=linear_bchw.new_tensor(preset.high_tint_rgb),
        bleach_bypass=bleach_bypass,
        hdr_headroom=hdr_headroom,
        is_bw=is_bw,
    )
