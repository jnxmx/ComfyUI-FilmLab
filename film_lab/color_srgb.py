"""Modular color-transfer profiles, highlight recovery, film stock grading, and TPDF dithering."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Dict, Optional

import torch

from .presets import FilmStockPreset

INPUT_COLOR_SPACES = (
    "sRGB",
    "Rec.709",
    "Linear",
    "HDR",
    "HDR ACEScct",
    "HDR LogC3",
    "HDR PQ",
    "ACEScg",
    "ARRI LogC3",
    "ARRI LogC4",
    "Sony S-Log3",
    "DaVinci Intermediate",
    "RED Log3G10",
    "Cineon",
)
NODE_INPUT_COLOR_SPACES = ("Auto (Detect)",) + INPUT_COLOR_SPACES
OUTPUT_COLOR_SPACES = ("Match Input",) + INPUT_COLOR_SPACES
SCENE_REFERRED_SPACES = {
    "Linear",
    "HDR",
    "HDR ACEScct",
    "HDR LogC3",
    "HDR PQ",
    "ACEScg",
    "ARRI LogC3",
    "ARRI LogC4",
    "Sony S-Log3",
    "DaVinci Intermediate",
    "RED Log3G10",
    "Cineon",
}
UNBOUNDED_LINEAR_SPACES = {"Linear", "ACEScg"}
DITHER_MODES = ("8-bit", "10-bit", "Off")


def _channel_dot(x: torch.Tensor, weights: tuple[float, float, float]) -> torch.Tensor:
    """Compute channel-wise weighted sum supporting [B, 3, H, W] and [..., 3] tensors."""
    if x.dim() == 4 and x.shape[1] == 3:
        w = x.new_tensor(weights).view(1, 3, 1, 1)
        return (x * w).sum(dim=1, keepdim=True)
    w = x.new_tensor(weights)
    return (x * w).sum(dim=-1, keepdim=True)


def is_scene_referred(color_space: str) -> bool:
    return color_space in SCENE_REFERRED_SPACES


def is_unbounded_linear(color_space: str) -> bool:
    return color_space in UNBOUNDED_LINEAR_SPACES


def detect_input_color_space(
    images_bhwc: torch.Tensor,
    video_color_space: Optional[str] = None,
) -> str:
    """Best-effort color-space auto-detection from VIDEO container metadata or tensor range."""
    if video_color_space:
        s = str(video_color_space).strip().lower()
        if "acescct" in s:
            return "HDR ACEScct"
        if "acescg" in s:
            return "ACEScg"
        if "logc4" in s:
            return "ARRI LogC4"
        if "logc" in s:
            return "HDR LogC3" if "hdr" in s else "ARRI LogC3"
        if "pq" in s or "2084" in s:
            return "HDR PQ"
        if "hlg" in s or "b67" in s or "bt2020" in s or "rec2020" in s or "hdr" in s:
            return "HDR"
        if "linear" in s:
            return "Linear"
        if "709" in s:
            return "Rec.709"
        if "srgb" in s:
            return "sRGB"

    rgb = images_bhwc[..., :3].float()
    if rgb.numel() > 0:
        max_val = float(rgb.max().item())
        min_val = float(rgb.min().item())
        if max_val > 1.05 or min_val < -0.01:
            return "Linear"
    return "sRGB"


class ColorTransferProfile(ABC):
    """Abstract OETF/EOTF color-space bridge (extensible for future RAW/Log profiles)."""

    name: str

    @abstractmethod
    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        """Convert encoded tensor in [0, 1] to scene-like linear light."""

    @abstractmethod
    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        """Convert linear light tensor back to encoded display space."""


class SRGBTransferProfile(ColorTransferProfile):
    """Exact IEC 61966-2-1 sRGB transfer function."""

    name = "sRGB"

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(min=0.0)
        low = x / 12.92
        high = torch.pow(((x + 0.055) / 1.055).clamp(min=0.0), 2.4)
        return torch.where(x <= 0.04045, low, high)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(min=0.0)
        low = x * 12.92
        high = 1.055 * torch.pow(x.clamp(min=1e-12), 1.0 / 2.4) - 0.055
        return torch.where(x <= 0.0031308, low, high)


class Rec709TransferProfile(ColorTransferProfile):
    """ITU-R BT.709 camera/broadcast transfer function."""

    name = "Rec.709"

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(min=0.0)
        low = x / 4.5
        high = torch.pow(((x + 0.099) / 1.099).clamp(min=0.0), 1.0 / 0.45)
        return torch.where(x < 0.081, low, high)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(min=0.0)
        low = x * 4.5
        high = 1.099 * torch.pow(x.clamp(min=1e-12), 0.45) - 0.099
        return torch.where(x < 0.018, low, high)


class LinearTransferProfile(ColorTransferProfile):
    """Identity linear-light pass-through."""

    name = "Linear"

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(min=0.0)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(min=0.0)


class ACEScgTransferProfile(LinearTransferProfile):
    """Scene-linear ACEScg pass-through."""

    name = "ACEScg"


class HDRHLGTransferProfile(ColorTransferProfile):
    """ComfyUI HDR (ITU-R BT.2100 HLG OETF + OOTF) with 203-nit white and 1000-nit peak."""

    name = "HDR"
    _A = 0.17883277
    _B = 0.28466892
    _C = 0.55991072928
    _PEAK_NITS = 1000.0
    _SDR_WHITE_NITS = 203.0
    _GAMMA = 1.2
    _REC2020_LUMA = (0.2627, 0.6780, 0.0593)

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        xd = x.to(torch.float64).clamp(min=0.0)
        low = (xd * xd) / 3.0
        high = (torch.exp((xd.clamp(min=0.5) - self._C) / self._A) + self._B) / 12.0
        scene = torch.where(xd <= 0.5, low, high).clamp(min=0.0)
        lum = _channel_dot(scene, self._REC2020_LUMA).clamp(min=0.0)
        disp = scene * torch.pow(lum.clamp(min=1e-30), self._GAMMA - 1.0) * (self._PEAK_NITS / self._SDR_WHITE_NITS)
        return torch.where(lum > 1e-30, disp, torch.zeros_like(disp)).to(x.dtype)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        d_norm = (x.to(torch.float64) * (self._SDR_WHITE_NITS / self._PEAK_NITS)).clamp(min=0.0)
        lum = _channel_dot(d_norm, self._REC2020_LUMA).clamp(min=0.0)
        scene = d_norm * torch.pow(lum.clamp(min=1e-30), 1.0 / self._GAMMA - 1.0)
        scene = torch.where(lum > 1e-30, scene, torch.zeros_like(scene))
        low = torch.sqrt((3.0 * scene).clamp(min=0.0))
        high = self._A * torch.log((12.0 * scene.clamp(min=1.0 / 12.0) - self._B).clamp(min=1e-30)) + self._C
        return torch.where(scene <= 1.0 / 12.0, low, high).to(x.dtype)


class ACEScctTransferProfile(ColorTransferProfile):
    """Academy ACEScct piecewise log transfer function (AP1 primaries)."""

    name = "HDR ACEScct"
    _LIN_CUT = 0.0078125
    _LOG_CUT = 0.155251141552511
    _A = 10.5402377416545
    _B = 0.0729055341958355

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        low = (x - self._B) / self._A
        high = torch.pow(2.0, (x * 17.52 - 9.72).clamp(-30.0, 30.0))
        return torch.where(x <= self._LOG_CUT, low, high).clamp(min=0.0)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        x_c = x.clamp(min=0.0)
        low = self._A * x_c + self._B
        high = (torch.log2(x_c.clamp(min=1e-12)) + 9.72) / 17.52
        return torch.where(x_c <= self._LIN_CUT, low, high)


class HDRPQTransferProfile(ColorTransferProfile):
    """SMPTE ST.2084 PQ EOTF/OETF normalized to 10,000 nits with 1.0 linear = 203 nits (ComfyUI standard)."""

    name = "HDR PQ"
    _M1 = 2610.0 / 16384.0
    _M2 = (2523.0 / 4096.0) * 128.0
    _C1 = 3424.0 / 4096.0
    _C2 = (2413.0 / 4096.0) * 32.0
    _C3 = (2392.0 / 4096.0) * 32.0
    _REF_WHITE_NITS = 203.0
    _MAX_NITS = 10000.0

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        xd = x.to(torch.float64).clamp(0.0, 1.0)
        p = torch.pow(xd, 1.0 / self._M2)
        num = (p - self._C1).clamp(min=0.0)
        den = (self._C2 - self._C3 * p).clamp(min=1e-18)
        y = torch.pow(num / den, 1.0 / self._M1)
        return (y * (self._MAX_NITS / self._REF_WHITE_NITS)).to(x.dtype)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        y = (x.to(torch.float64).clamp(min=0.0) * (self._REF_WHITE_NITS / self._MAX_NITS)).clamp(0.0, 1.0)
        ym1 = torch.pow(y.clamp(min=1e-18), self._M1)
        val = ((self._C1 + self._C2 * ym1) / (1.0 + self._C3 * ym1)).clamp(min=0.0)
        out = torch.pow(val, self._M2)
        return torch.where(y <= 1e-18, torch.zeros_like(out), out).to(x.dtype)


class ARRILogC3TransferProfile(ColorTransferProfile):
    """ARRI LogC3 (EI 800) exact piecewise transfer function."""

    name = "ARRI LogC3"
    _CUT = 0.010591
    _A = 5.555556
    _B = 0.052272
    _C = 0.247190
    _D = 0.385537
    _E = 5.367655
    _F = 0.092809
    _LOG_CUT = _E * _CUT + _F

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        low = (x - self._F) / self._E
        high = (torch.pow(10.0, ((x - self._D) / self._C).clamp(-10.0, 10.0)) - self._B) / self._A
        return torch.where(x <= self._LOG_CUT, low, high).clamp(min=0.0)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        x_c = x.clamp(min=0.0)
        low = self._E * x_c + self._F
        high = self._C * torch.log10((self._A * x_c + self._B).clamp(min=1e-12)) + self._D
        return torch.where(x_c <= self._CUT, low, high)


class HDRLogC3TransferProfile(ARRILogC3TransferProfile):
    """ComfyUI HDR LogC3 transfer curve (ARRI LogC3 EI 800 curve with Rec.709 primaries)."""

    name = "HDR LogC3"

    def to_linear(self, encoded: torch.Tensor) -> torch.Tensor:
        return super().to_linear(encoded.clamp(0.0, 1.0))


def compress_rgb_gamut(linear_bchw: torch.Tensor) -> torch.Tensor:
    """Desaturate out-of-gamut RGB values smoothly while preserving Rec.709 luminance."""
    if linear_bchw.shape[1] != 3:
        return linear_bchw.clamp(0.0, 1.0)
    weights = linear_bchw.new_tensor((0.2126, 0.7152, 0.0722)).view(1, 3, 1, 1)
    luminance = (linear_bchw * weights).sum(dim=1, keepdim=True).clamp(0.0, 1.0)
    chroma = linear_bchw - luminance
    tiny = torch.finfo(linear_bchw.dtype).tiny
    minimum = linear_bchw.amin(dim=1, keepdim=True)
    maximum = linear_bchw.amax(dim=1, keepdim=True)
    upper = (1.0 - luminance) / (maximum - luminance).clamp_min(tiny)
    lower = luminance / (luminance - minimum).clamp_min(tiny)
    saturation = torch.minimum(upper, lower).clamp(0.0, 1.0)
    in_gamut = (minimum >= -1e-5) & (maximum <= 1.00001)
    return torch.where(in_gamut, linear_bchw, torch.addcmul(luminance, chroma, saturation)).clamp(0.0, 1.0)


def tone_map_hdr_to_sdr(
    linear_bchw: torch.Tensor,
    knee: float = 0.58,
    ceiling: float = 0.985,
) -> torch.Tensor:
    """C1-smooth channel-peak HDR-to-SDR highlight rolloff with gamut compression."""
    x = linear_bchw.clamp(min=0.0)
    if x.shape[1] != 3:
        excess = (x - knee).clamp(min=0.0)
        span = max(ceiling - knee, 1e-4)
        return torch.where(x > knee, knee + span * (excess / (excess + span)), x).clamp(0.0, 1.0)
    # Channel-peak C1 shoulder guarantees max(RGB) <= ceiling < 1.0 while preserving
    # hue ratios on saturated HDR primaries (even after additive warm halation bloom).
    metric = x.amax(dim=1, keepdim=True)
    span = max(ceiling - knee, 1e-4)
    excess = (metric - knee).clamp(min=0.0)
    mapped = torch.where(metric > knee, knee + span * (excess / (excess + span)), metric)
    scale = torch.where(metric > 1e-6, mapped / metric.clamp_min(1e-6), torch.ones_like(metric))
    return compress_rgb_gamut(x * scale)


def tone_map_extended_reinhard(
    linear_bchw: torch.Tensor,
    peak_override: Optional[float] = None,
) -> torch.Tensor:
    """Batch-consistent Extended Reinhard HDR->SDR tone map matching ComfyUI ImageColorSpace."""
    x = linear_bchw.clamp(min=0.0)
    if x.shape[1] != 3:
        return x.clamp(0.0, 1.0)
    lum = _channel_dot(
        x, (0.2126390058715103, 0.7151686787677559, 0.0721923153607337)
    ).clamp(min=0.0)
    peak_val = float(lum.amax().item()) if (peak_override is None and lum.numel() > 0) else float(peak_override or 1.0)
    if peak_val <= 1.0001:
        return compress_rgb_gamut(x)
    p = max(peak_val, 1.0001)
    scale = (1.0 + lum / (p * p)) / (1.0 + lum)
    return compress_rgb_gamut(x * scale)


_PERCEPTUAL_OFFSET = 1e-6 ** 0.45
_HUE_SECTOR_ANGLES = (
    0.0,
    math.pi / 3.0,
    2.0 * math.pi / 3.0,
    math.pi,
    -2.0 * math.pi / 3.0,
    -math.pi / 3.0,
)


def _to_perceptual(y: torch.Tensor) -> torch.Tensor:
    return (y.clamp(min=0.0) + 1e-6).pow(0.45) - _PERCEPTUAL_OFFSET


def _from_perceptual(s: torch.Tensor) -> torch.Tensor:
    return ((s.clamp(min=0.0) + _PERCEPTUAL_OFFSET).pow(1.0 / 0.45) - 1e-6).clamp(min=0.0)


def _eval_hue_sector_shift(
    w_norm: torch.Tensor,
    luma_p: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor:
    """Evaluate 1D [6] or 2D [6, L] hue-sector shift with C1 partition-of-unity lightness interpolation."""
    if shift.dim() == 2 and shift.shape[1] == 1:
        shift = shift[:, 0]
    if shift.dim() == 1:
        return (w_norm * shift.view(1, 6, 1, 1)).sum(dim=1, keepdim=True)
    n_luma = int(shift.shape[1])
    pos = luma_p.clamp(0.0, 1.0) * float(n_luma - 1)
    grid_l = torch.arange(n_luma, device=luma_p.device, dtype=luma_p.dtype).view(1, n_luma, 1, 1)
    t_l = (1.0 - (pos - grid_l).abs()).clamp(0.0, 1.0)
    w_l = t_l * t_l * (3.0 - 2.0 * t_l)
    return torch.einsum("bshw,sl,blhw->bhw", w_norm, shift, w_l).unsqueeze(1)


def apply_stock_hue_response_params(
    y_bchw: torch.Tensor,
    hue_shift: torch.Tensor,
    sat_shift: torch.Tensor,
    lum_shift: torch.Tensor,
) -> torch.Tensor:
    """Apply smooth 6-sector chroma-gated Hue/Sat/Lum dye response (1D [6] or 2D [6, L] over lightness)."""
    y = y_bchw.clamp(min=0.0)
    if y.shape[1] != 3:
        return y
    s = _to_perceptual(y)
    luma = 0.2126 * s[:, 0:1] + 0.7152 * s[:, 1:2] + 0.0722 * s[:, 2:3]
    u = s[:, 0:1] - luma
    v = s[:, 2:3] - luma
    chroma_sq = u * u + v * v
    chroma = (chroma_sq + 1e-8).sqrt()
    theta = torch.atan2(v, u)

    anchors = s.new_tensor(_HUE_SECTOR_ANGLES).view(1, 6, 1, 1)
    delta = torch.atan2(torch.sin(theta - anchors), torch.cos(theta - anchors))
    w_sec = 0.5 + 0.5 * torch.cos((delta * 3.0).clamp(-math.pi, math.pi))
    w_sum = w_sec.sum(dim=1, keepdim=True).clamp_min(1e-6)
    w_norm = w_sec / w_sum

    # Smooth zero-exact chroma gate guarantees neutral grays (u=v=0) remain 100% invariant
    gate = (chroma / (chroma + 0.035)) * (chroma_sq / (chroma_sq + 1e-6))
    dtheta = gate * _eval_hue_sector_shift(w_norm, luma, hue_shift)
    dsat = gate * _eval_hue_sector_shift(w_norm, luma, sat_shift)
    dlum = gate * _eval_hue_sector_shift(w_norm, luma, lum_shift)

    cos_r = torch.cos(dtheta)
    sin_r = torch.sin(dtheta)
    u_rot = u * cos_r - v * sin_r
    v_rot = u * sin_r + v * cos_r

    sat_scale = torch.exp(dsat.clamp(-0.85, 0.85))
    lum_scale = torch.exp(dlum.clamp(-0.65, 0.65))
    u2 = u_rot * sat_scale
    v2 = v_rot * sat_scale
    l2 = (luma * lum_scale).clamp(min=0.0)

    sr = l2 + u2
    sb = l2 + v2
    sg = (l2 - 0.2126 * sr - 0.0722 * sb) / 0.7152
    return _from_perceptual(torch.cat([sr, sg, sb], dim=1))


def _has_nonzero_2d(grid: Optional[tuple]) -> bool:
    return bool(grid) and any(abs(v) > 1e-6 for row in grid for v in row)


def apply_stock_hue_response(
    y_bchw: torch.Tensor,
    stock: FilmStockPreset,
) -> torch.Tensor:
    """Apply preset 6-sector 1D or 2D Hue×Luma dye shifts (no-op for B&W or zero shifts)."""
    if stock.bw:
        return y_bchw.clamp(min=0.0)
    has_1d = (
        any(abs(v) > 1e-6 for v in stock.hue_shift_6)
        or any(abs(v) > 1e-6 for v in stock.sat_shift_6)
        or any(abs(v) > 1e-6 for v in stock.lum_shift_6)
    )
    has_2d = (
        _has_nonzero_2d(stock.hue_shift_luma)
        or _has_nonzero_2d(stock.sat_shift_luma)
        or _has_nonzero_2d(stock.lum_shift_luma)
    )
    if not has_1d and not has_2d:
        return y_bchw.clamp(min=0.0)

    def _combine_shift(vec6: tuple, grid2d: Optional[tuple]) -> torch.Tensor:
        t1 = y_bchw.new_tensor(vec6)
        if grid2d is None:
            return t1
        return y_bchw.new_tensor(grid2d) + t1.view(6, 1)

    h_t = _combine_shift(stock.hue_shift_6, stock.hue_shift_luma)
    s_t = _combine_shift(stock.sat_shift_6, stock.sat_shift_luma)
    l_t = _combine_shift(stock.lum_shift_6, stock.lum_shift_luma)
    return apply_stock_hue_response_params(y_bchw, h_t, s_t, l_t)


def apply_stock_zonal_tint_params(
    y_bchw: torch.Tensor,
    shadow_tint_rgb: torch.Tensor,
    mid_tint_rgb: torch.Tensor,
    highlight_tint_rgb: torch.Tensor,
    dmax_tint_rgb: torch.Tensor,
    tone_contrast: torch.Tensor | float,
    black_lift: torch.Tensor | float,
    bw: bool = False,
    highlight_warmth: float = 0.0,
    shadow_coolth: float = 0.0,
    black_lift_offset: float = 0.0,
    extra_warmth: float = 0.0,
    has_zonal_rgb: Optional[bool] = None,
) -> torch.Tensor:
    """Differentiable core for zonal split-tone, perceptual S-contrast, Dmax tint, and black lift."""
    y = y_bchw.clamp(min=0.0)

    c_tc = tone_contrast if isinstance(tone_contrast, torch.Tensor) else y.new_tensor(float(tone_contrast))
    c_tc = c_tc.clamp(-0.85, 0.85)
    if isinstance(tone_contrast, torch.Tensor) or abs(float(tone_contrast)) > 1e-6:
        s = _to_perceptual(y)
        s_norm = s.clamp(0.0, 1.0)
        headroom = (s - 1.0).clamp(min=0.0)
        s_scurve = s_norm + c_tc * s_norm * (1.0 - s_norm) * (2.0 * s_norm - 1.0) + headroom
        y = _from_perceptual(s_scurve)

    if has_zonal_rgb is None:
        has_zonal_rgb = not bw

    luma_y = _channel_dot(y, (0.2126, 0.7152, 0.0722)).clamp(0.0, 1.0)
    p_y = _to_perceptual(luma_y).clamp(0.0, 1.0)

    if (not bw) and has_zonal_rgb:
        sh_w = (1.0 - p_y) * (1.0 - p_y)
        hi_w = p_y * p_y
        mid_w = 2.0 * p_y * (1.0 - p_y)
        sh_t = shadow_tint_rgb.view(1, 3, 1, 1)
        mid_t = mid_tint_rgb.view(1, 3, 1, 1)
        hi_t = highlight_tint_rgb.view(1, 3, 1, 1)
        gain = (1.0 + sh_w * sh_t + mid_w * mid_t + hi_w * hi_t).clamp(0.35, 1.85)
        if abs(float(extra_warmth)) > 1e-6:
            w_sh = (1.0 - 2.0 * p_y).clamp(min=0.0) ** 2
            w_hi = (2.0 * p_y - 1.0).clamp(min=0.0) ** 2
            w_rb = 0.08 * float(extra_warmth) * w_hi + 0.06 * float(extra_warmth) * w_sh
            gain = gain * torch.cat([1.0 + w_rb, torch.ones_like(w_rb), 1.0 - w_rb], dim=1)
        y = (y * gain).clamp(min=0.0)
    elif not bw:
        hi_w = highlight_warmth + 0.08 * float(extra_warmth)
        sh_c = shadow_coolth - 0.06 * float(extra_warmth)
        if abs(hi_w) > 1e-6 or abs(sh_c) > 1e-6:
            hi_m = (2.0 * p_y - 1.0).clamp(min=0.0) ** 2
            sh_m = (1.0 - 2.0 * p_y).clamp(min=0.0) ** 2
            sr = 1.0 + hi_w * hi_m - sh_c * sh_m
            sg = torch.ones_like(luma_y)
            sb = 1.0 - hi_w * hi_m + sh_c * sh_m
            y = (y * torch.cat([sr, sg, sb], dim=1)).clamp(min=0.0)
    elif abs(float(extra_warmth)) > 1e-6:
        # Darkroom silver-gelatin warmtone/cooltone paper split-tone (pure black stays 0.0)
        w = float(extra_warmth)
        tone_w = p_y * (1.2 - 0.2 * p_y)
        gain_bw = torch.cat(
            [
                1.0 + 0.11 * w * tone_w,
                1.0 + 0.015 * w * tone_w,
                1.0 - 0.12 * w * tone_w,
            ],
            dim=1,
        ).clamp(min=0.45, max=1.55)
        y = (y * gain_bw).clamp(min=0.0)

    if not bw:
        dmax_w = (1.0 - p_y) ** 4
        y = (y + dmax_w * dmax_tint_rgb.view(1, 3, 1, 1)).clamp(min=0.0)

    eff_lift = black_lift + float(black_lift_offset)
    if isinstance(eff_lift, torch.Tensor) or abs(float(eff_lift)) > 1e-6:
        if not bw:
            sh_vec = shadow_tint_rgb if has_zonal_rgb else y.new_tensor([-shadow_coolth, 0.0, shadow_coolth])
            lift_mult = (1.0 + 0.65 * sh_vec).clamp(0.35, 1.75).view(1, 3, 1, 1)
            lift_rgb = eff_lift * lift_mult
            y = y * (1.0 - lift_rgb) + lift_rgb
        else:
            y = y * (1.0 - eff_lift) + eff_lift
    return y.clamp(min=0.0)


def apply_stock_zonal_tint(
    y_bchw: torch.Tensor,
    stock: FilmStockPreset,
    black_lift_offset: float = 0.0,
    extra_warmth: float = 0.0,
) -> torch.Tensor:
    """Apply smooth 3-channel shadow/midtone/highlight tint, S-contrast, Dmax tint, and black lift."""
    has_zonal_rgb = (not stock.bw) and (
        any(abs(v) > 1e-6 for v in stock.shadow_tint_rgb)
        or any(abs(v) > 1e-6 for v in stock.mid_tint_rgb)
        or any(abs(v) > 1e-6 for v in stock.highlight_tint_rgb)
    )
    sh_t = y_bchw.new_tensor(stock.shadow_tint_rgb)
    mid_t = y_bchw.new_tensor(stock.mid_tint_rgb)
    hi_t = y_bchw.new_tensor(stock.highlight_tint_rgb)
    dmax_t = y_bchw.new_tensor(stock.dmax_tint_rgb)
    return apply_stock_zonal_tint_params(
        y_bchw,
        shadow_tint_rgb=sh_t,
        mid_tint_rgb=mid_t,
        highlight_tint_rgb=hi_t,
        dmax_tint_rgb=dmax_t,
        tone_contrast=stock.tone_contrast,
        black_lift=stock.black_lift,
        bw=stock.bw,
        highlight_warmth=stock.highlight_warmth,
        shadow_coolth=stock.shadow_coolth,
        black_lift_offset=black_lift_offset,
        extra_warmth=extra_warmth,
        has_zonal_rgb=has_zonal_rgb,
    )


class ARRILogC4TransferProfile(ColorTransferProfile):
    """ARRI LogC4 exact piecewise transfer function."""

    name = "ARRI LogC4"
    _A = (262144.0 - 16.0) / 117.45
    _B = (1023.0 - 95.0) / 1023.0
    _C = 95.0 / 1023.0
    _S = (7.0 * math.log(2.0) * (2.0 ** (7.0 - 14.0 * _C / _B))) / (_A * _B)
    _T = ((2.0 ** (14.0 * (-_C / _B) + 6.0)) - 64.0) / _A

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        low = x * self._S + self._T
        exp_arg = (14.0 * (x - self._C) / self._B + 6.0).clamp(-30.0, 30.0)
        high = (torch.pow(2.0, exp_arg) - 64.0) / self._A
        return torch.where(x < 0.0, low, high).clamp(min=0.0)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        low = (x - self._T) / self._S
        high = (torch.log2((self._A * x + 64.0).clamp(min=1e-12)) - 6.0) / 14.0 * self._B + self._C
        return torch.where(x < self._T, low, high)


class SonySLog3TransferProfile(ColorTransferProfile):
    """Sony S-Log3 exact piecewise transfer function."""

    name = "Sony S-Log3"
    _LIN_CUT = 0.01125000
    _LOG_CUT = 171.2102946929 / 1023.0

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        low = (x * 1023.0 - 95.0) * self._LIN_CUT / (171.2102946929 - 95.0)
        exp_arg = ((x * 1023.0 - 420.0) / 261.5).clamp(-10.0, 10.0)
        high = torch.pow(10.0, exp_arg) * (0.18 + 0.01) - 0.01
        return torch.where(x < self._LOG_CUT, low, high).clamp(min=0.0)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        x_c = x.clamp(min=0.0)
        low = (x_c * (171.2102946929 - 95.0) / self._LIN_CUT + 95.0) / 1023.0
        high = (420.0 + torch.log10(((x_c + 0.01) / (0.18 + 0.01)).clamp(min=1e-12)) * 261.5) / 1023.0
        return torch.where(x_c < self._LIN_CUT, low, high)


class DaVinciIntermediateTransferProfile(ColorTransferProfile):
    """Blackmagic DaVinci Intermediate exact piecewise transfer function."""

    name = "DaVinci Intermediate"
    _A = 0.0075
    _B = 7.0
    _C = 0.07329248
    _M = 10.44426855
    _LIN_CUT = 0.00262409
    _LOG_CUT = 0.02740668

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        low = x / self._M
        exp_arg = (x / self._C - self._B).clamp(-30.0, 30.0)
        high = torch.pow(2.0, exp_arg) - self._A
        return torch.where(x <= self._LOG_CUT, low, high).clamp(min=0.0)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        x_c = x.clamp(min=0.0)
        low = x_c * self._M
        high = (torch.log2((x_c + self._A).clamp(min=1e-12)) + self._B) * self._C
        return torch.where(x_c <= self._LIN_CUT, low, high)


class CineonTransferProfile(ColorTransferProfile):
    """Kodak Cineon 10-bit printing-density log transfer function."""

    name = "Cineon"
    _REF_WHITE = 685.0
    _REF_BLACK = 95.0
    _GAMMA = 0.6
    _BLACK_LIN = 10.0 ** ((_REF_BLACK - _REF_WHITE) * 0.002 / _GAMMA)
    _GAIN = 1.0 / (1.0 - _BLACK_LIN)
    _OFFSET = _GAIN - 1.0

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        exp_arg = ((x * 1023.0 - self._REF_WHITE) * (0.002 / self._GAMMA)).clamp(-10.0, 10.0)
        return (self._GAIN * torch.pow(10.0, exp_arg) - self._OFFSET).clamp(min=0.0)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        x_c = x.clamp(min=0.0)
        val = ((x_c + self._OFFSET) / self._GAIN).clamp(min=1e-12)
        return ((self._REF_WHITE + torch.log10(val) * (self._GAMMA / 0.002)) / 1023.0).clamp(min=0.0)


class REDLog3G10TransferProfile(ColorTransferProfile):
    """RED Log3G10 (REDWideGamutRGB) exact piecewise transfer function."""

    name = "RED Log3G10"
    _A = 0.224282
    _B = 155.975327
    _C = 0.01
    _G = 15.1927

    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        low = (x / self._G) - self._C
        high = (torch.pow(10.0, (x / self._A).clamp(-10.0, 10.0)) - 1.0) / self._B - self._C
        return torch.where(x < 0.0, low, high)

    def from_linear(self, x: torch.Tensor) -> torch.Tensor:
        x_s = x + self._C
        low = x_s * self._G
        high = self._A * torch.log10((x_s * self._B + 1.0).clamp(min=1e-12))
        return torch.where(x_s < 0.0, low, high)


def _xy_to_xyz_col(xy: tuple[float, float]) -> torch.Tensor:
    x, y = xy
    return torch.tensor([x / y, 1.0, (1.0 - x - y) / y], dtype=torch.float64)


def _rgb_to_xyz_matrix_d65(
    r_xy: tuple[float, float],
    g_xy: tuple[float, float],
    b_xy: tuple[float, float],
    w_xy: tuple[float, float],
) -> torch.Tensor:
    """Compute 3x3 linear-RGB -> CIE XYZ (Bradford-adapted to D65) in float64."""
    m_prim = torch.stack([_xy_to_xyz_col(r_xy), _xy_to_xyz_col(g_xy), _xy_to_xyz_col(b_xy)], dim=1)
    w_src = _xy_to_xyz_col(w_xy)
    s = torch.linalg.solve(m_prim, w_src)
    rgb_to_xyz = m_prim * s.unsqueeze(0)

    d65_xy = (0.3127, 0.3290)
    if abs(w_xy[0] - d65_xy[0]) > 1e-6 or abs(w_xy[1] - d65_xy[1]) > 1e-6:
        m_bradford = torch.tensor(
            [
                [0.8951, 0.2664, -0.1614],
                [-0.7502, 1.7135, 0.0367],
                [0.0389, -0.0685, 1.0296],
            ],
            dtype=torch.float64,
        )
        w_dst = _xy_to_xyz_col(d65_xy)
        cone_src = m_bradford @ w_src
        cone_dst = m_bradford @ w_dst
        m_adapt = torch.linalg.inv(m_bradford) @ torch.diag(cone_dst / cone_src) @ m_bradford
        rgb_to_xyz = m_adapt @ rgb_to_xyz
    return rgb_to_xyz


_REC709_TO_XYZ_64 = _rgb_to_xyz_matrix_d65(
    (0.6400, 0.3300), (0.3000, 0.6000), (0.1500, 0.0600), (0.3127, 0.3290)
)
_XYZ_TO_REC709_64 = torch.linalg.inv(_REC709_TO_XYZ_64)

REC709_TO_XYZ = _REC709_TO_XYZ_64.to(torch.float32)
XYZ_TO_REC709 = _XYZ_TO_REC709_64.to(torch.float32)

_GAMUT_SPECS = {
    "ACEScg": ((0.7130, 0.2930), (0.1650, 0.8300), (0.1280, 0.0440), (0.32168, 0.33767)),
    "HDR": ((0.7080, 0.2920), (0.1700, 0.7970), (0.1310, 0.0460), (0.3127, 0.3290)),
    "HDR ACEScct": ((0.7130, 0.2930), (0.1650, 0.8300), (0.1280, 0.0440), (0.32168, 0.33767)),
    "HDR PQ": ((0.7080, 0.2920), (0.1700, 0.7970), (0.1310, 0.0460), (0.3127, 0.3290)),
    "ARRI LogC3": ((0.6840, 0.3130), (0.2210, 0.8480), (0.0861, -0.1020), (0.3127, 0.3290)),
    "ARRI LogC4": ((0.7347, 0.2653), (0.1424, 0.8576), (0.0991, -0.0308), (0.3127, 0.3290)),
    "Sony S-Log3": ((0.7660, 0.2750), (0.2250, 0.8000), (0.0890, -0.0870), (0.3127, 0.3290)),
    "DaVinci Intermediate": ((0.8000, 0.3130), (0.1682, 0.9877), (0.0790, -0.1155), (0.3127, 0.3290)),
    "RED Log3G10": ((0.780308, 0.304253), (0.121595, 1.493994), (0.095612, -0.084589), (0.3127, 0.3290)),
}

GAMUT_TO_REC709: Dict[str, torch.Tensor] = {}
REC709_TO_GAMUT: Dict[str, torch.Tensor] = {}
for _name, (_r, _g, _b, _w) in _GAMUT_SPECS.items():
    _m_to_709 = _XYZ_TO_REC709_64 @ _rgb_to_xyz_matrix_d65(_r, _g, _b, _w)
    _m_from_709 = torch.linalg.inv(_m_to_709)
    GAMUT_TO_REC709[_name] = _m_to_709.to(torch.float32)
    REC709_TO_GAMUT[_name] = _m_from_709.to(torch.float32)


def _apply_3x3(x: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    """Apply a 3x3 color matrix to [B, 3, H, W] or [..., 3] tensors."""
    m = mat.to(device=x.device, dtype=x.dtype)
    if x.dim() == 4 and x.shape[1] == 3:
        return torch.einsum("ij,bjhw->bihw", m, x)
    if x.dim() >= 1 and x.shape[-1] == 3:
        return torch.einsum("ij,...j->...i", m, x)
    return x


COLOR_TRANSFER_PROFILES: Dict[str, ColorTransferProfile] = {
    "sRGB": SRGBTransferProfile(),
    "Rec.709": Rec709TransferProfile(),
    "Linear": LinearTransferProfile(),
    "HDR": HDRHLGTransferProfile(),
    "HDR ACEScct": ACEScctTransferProfile(),
    "HDR LogC3": HDRLogC3TransferProfile(),
    "HDR PQ": HDRPQTransferProfile(),
    "ACEScg": ACEScgTransferProfile(),
    "ARRI LogC3": ARRILogC3TransferProfile(),
    "ARRI LogC4": ARRILogC4TransferProfile(),
    "Sony S-Log3": SonySLog3TransferProfile(),
    "DaVinci Intermediate": DaVinciIntermediateTransferProfile(),
    "RED Log3G10": REDLog3G10TransferProfile(),
    "Cineon": CineonTransferProfile(),
}


def to_linear(x: torch.Tensor, color_space: str = "sRGB") -> torch.Tensor:
    profile = COLOR_TRANSFER_PROFILES.get(color_space, COLOR_TRANSFER_PROFILES["sRGB"])
    lin = profile.to_linear(x.float())
    mat = GAMUT_TO_REC709.get(color_space)
    if mat is not None:
        # Preserve wide-gamut excursions in Linear Rec.709 D65 so downstream CIE XYZ
        # conversion stays exact and lossless across camera color spaces.
        lin = _apply_3x3(lin, mat)
    return lin


def from_linear(x: torch.Tensor, color_space: str = "sRGB") -> torch.Tensor:
    profile = COLOR_TRANSFER_PROFILES.get(color_space, COLOR_TRANSFER_PROFILES["sRGB"])
    lin = x.float()
    mat = REC709_TO_GAMUT.get(color_space)
    if mat is not None:
        lin = _apply_3x3(lin, mat)
    return profile.from_linear(lin)


def to_display_srgb(tensor_bhwc: torch.Tensor, source_space: str = "sRGB") -> torch.Tensor:
    """Convert any tensor [B, H, W, 3] in `source_space` into tone-mapped display sRGB [0, 1] for previews."""
    rgb = tensor_bhwc[..., :3].float()
    eff_space = detect_input_color_space(rgb) if source_space == "Auto (Detect)" else str(source_space or "sRGB")
    if eff_space == "sRGB":
        if rgb.numel() == 0 or (float(rgb.max().item()) <= 1.05 and float(rgb.min().item()) >= -0.01):
            return rgb.clamp(0.0, 1.0)
        lin = to_linear(rgb, "sRGB").clamp(min=0.0)
    else:
        lin = to_linear(rgb, eff_space).clamp(min=0.0)

    lum = _channel_dot(lin, (0.2126, 0.7152, 0.0722)).clamp(min=0.0)
    peak = float(lum.max().item()) if lum.numel() > 0 else 1.0
    if peak > 1.02:
        p = max(peak, 1.05)
        scale = (1.0 + lum / (p * p)) / (1.0 + lum)
        lin = lin * scale
    return from_linear(lin.clamp(0.0, 1.0), "sRGB").clamp(0.0, 1.0)


def _expansion_alpha(strength: float) -> float:
    s = max(float(strength), 0.0)
    if s <= 0.0:
        return 0.0
    return min(max(1.0 - 1.0 / (1.0 + 2.5 * s), 0.0), 0.92)


def expand_highlights(
    linear: torch.Tensor,
    strength: float,
    knee: float = 0.48,
) -> torch.Tensor:
    """Invert sRGB highlight compression cleanly above `knee` so halation/grain see HDR speculars."""
    alpha = _expansion_alpha(strength)
    if alpha <= 1e-7:
        return linear
    scale = 1.0 - knee
    d = ((linear - knee) / scale).clamp(min=0.0, max=1.0)
    expanded = knee + scale * (d / (1.0 - alpha * d).clamp(min=1e-4))
    return torch.where(linear > knee, expanded, linear)


def compress_highlights(
    linear: torch.Tensor,
    strength: float,
    knee: float = 0.48,
) -> torch.Tensor:
    """Exact analytical inverse of `expand_highlights` for returning to display-referred range."""
    alpha = _expansion_alpha(strength)
    if alpha <= 1e-7:
        return linear
    scale = 1.0 - knee
    e = ((linear - knee) / scale).clamp(min=0.0)
    compressed = knee + scale * (e / (1.0 + alpha * e))
    return torch.where(linear > knee, compressed, linear)


def apply_subtractive_saturation(linear: torch.Tensor, amount: float) -> torch.Tensor:
    """Beer-Lambert optical density saturation: deepens minor dyes without blowing out dominant primaries."""
    if abs(amount) <= 1e-6:
        return linear
    x_safe = linear.clamp(min=1e-4)
    density = -torch.log10(x_safe)
    if amount >= 0.0:
        # Subtractive CMY deepening leaves brightest channel intact and adds density to weaker channels
        d_ref = density.min(dim=1, keepdim=True).values
        density_out = density + amount * (density - d_ref).clamp(max=3.0)
    else:
        mean_d = density.mean(dim=1, keepdim=True)
        density_out = mean_d + max(1.0 + amount, 0.0) * (density - mean_d)
    out = torch.pow(10.0, (-density_out).clamp(min=-6.0, max=6.0))
    return torch.where(linear > 1e-6, out, linear)


def apply_film_stock_color(
    linear_bchw: torch.Tensor,
    stock: FilmStockPreset,
    color_strength: float = 1.0,
    subtractive_sat_override: Optional[float] = None,
    black_lift_override: Optional[float] = None,
    shadow_toe_override: Optional[float] = None,
    warmth: float = 0.0,
) -> torch.Tensor:
    """Apply sRGB-safe film stock color science in linear light [B, 3, H, W]."""
    strength = max(float(color_strength), 0.0)
    if strength <= 1e-6:
        return linear_bchw

    x = linear_bchw.clamp(min=0.0)

    if stock.bw:
        w = x.new_tensor(stock.bw_weights).view(1, 3, 1, 1)
        luma = (x * w).sum(dim=1, keepdim=True)
        graded = luma.expand_as(x)
    else:
        mat = x.new_tensor(stock.matrix)
        # Apply 3x3 interlayer crosstalk matrix: [B, 3, H, W]
        graded = torch.einsum("ij,bjhw->bihw", mat, x).clamp(min=0.0)
        sub_sat = (
            stock.subtractive_sat
            if subtractive_sat_override is None
            else float(subtractive_sat_override)
        )
        graded = apply_subtractive_saturation(graded, sub_sat)

    # Smooth shadow toe preserving peak white = 1.0
    toe = stock.shadow_toe if shadow_toe_override is None else float(shadow_toe_override)
    if abs(toe) > 1e-6:
        c = 0.12
        # Normalize so f(1.0) == 1.0 for values around [0, 1] while remaining smooth above 1.0
        norm = (1.0 + c + toe) / (1.0 + c)
        graded = norm * graded * (graded + c) / (graded + c + toe).clamp(min=1e-5)

    # Sectoral opponent hue/sat/lum dye response + zonal split-tone + black-point lift
    graded = apply_stock_hue_response(graded, stock)
    lift = stock.black_lift if black_lift_override is None else float(black_lift_override)
    graded = apply_stock_zonal_tint(
        graded,
        stock,
        black_lift_offset=lift - stock.black_lift,
        extra_warmth=float(warmth),
    )

    if abs(strength - 1.0) > 1e-6:
        graded = linear_bchw + strength * (graded - linear_bchw)

    return graded.clamp(min=0.0)


def apply_tpdf_dither(
    display_bchw: torch.Tensor,
    mode: str = "8-bit",
    seed: int = 12345,
    frame_offset: int = 0,
    clamp_max: Optional[float] = 1.0,
) -> torch.Tensor:
    """Apply deterministic Triangular PDF dither to prevent codec banding in sky/shadows."""
    if mode == "Off":
        return (
            display_bchw.clamp(0.0, clamp_max)
            if clamp_max is not None
            else display_bchw.clamp(min=0.0)
        )

    levels = 255.0 if mode == "8-bit" else 1023.0
    b, c, h, w = display_bchw.shape
    out = display_bchw.clone()

    for idx in range(b):
        gen = torch.Generator(device="cpu")
        gen.manual_seed((int(seed) + int(frame_offset) + idx) & 0x7FFFFFFF)
        # Achromatic 1-channel TPDF dither prevents colored RGB speckles in deep shadows
        u1 = torch.rand((1, 1, h, w), generator=gen, dtype=torch.float32)
        u2 = torch.rand((1, 1, h, w), generator=gen, dtype=torch.float32)
        noise = ((u1 + u2 - 1.0) / levels).expand(1, c, h, w).to(device=display_bchw.device, dtype=display_bchw.dtype)
        summed = out[idx : idx + 1] + noise
        out[idx : idx + 1] = (
            summed.clamp(0.0, clamp_max)
            if clamp_max is not None
            else summed.clamp(min=0.0)
        )

    return out
