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
    "ACEScg",
    "ARRI LogC3",
    "ARRI LogC4",
    "Sony S-Log3",
    "DaVinci Intermediate",
    "Cineon",
)
OUTPUT_COLOR_SPACES = ("Match Input",) + INPUT_COLOR_SPACES
SCENE_REFERRED_SPACES = {
    "Linear",
    "ACEScg",
    "ARRI LogC3",
    "ARRI LogC4",
    "Sony S-Log3",
    "DaVinci Intermediate",
    "Cineon",
}
DITHER_MODES = ("8-bit", "10-bit", "Off")


def is_scene_referred(color_space: str) -> bool:
    return color_space in SCENE_REFERRED_SPACES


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


COLOR_TRANSFER_PROFILES: Dict[str, ColorTransferProfile] = {
    "sRGB": SRGBTransferProfile(),
    "Rec.709": Rec709TransferProfile(),
    "Linear": LinearTransferProfile(),
    "ACEScg": ACEScgTransferProfile(),
    "ARRI LogC3": ARRILogC3TransferProfile(),
    "ARRI LogC4": ARRILogC4TransferProfile(),
    "Sony S-Log3": SonySLog3TransferProfile(),
    "DaVinci Intermediate": DaVinciIntermediateTransferProfile(),
    "Cineon": CineonTransferProfile(),
}


def to_linear(x: torch.Tensor, color_space: str = "sRGB") -> torch.Tensor:
    profile = COLOR_TRANSFER_PROFILES.get(color_space, COLOR_TRANSFER_PROFILES["sRGB"])
    return profile.to_linear(x.float())


def from_linear(x: torch.Tensor, color_space: str = "sRGB") -> torch.Tensor:
    profile = COLOR_TRANSFER_PROFILES.get(color_space, COLOR_TRANSFER_PROFILES["sRGB"])
    return profile.from_linear(x.float())


def _expansion_alpha(strength: float) -> float:
    s = max(float(strength), 0.0)
    if s <= 0.0:
        return 0.0
    return min(max(1.0 - 1.0 / (1.0 + 2.5 * s), 0.0), 0.92)


def expand_highlights(
    linear: torch.Tensor,
    strength: float,
    knee: float = 0.75,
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
    knee: float = 0.75,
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
    """Beer-Lambert optical density saturation: deepens rich colors instead of neon clipping."""
    if abs(amount) <= 1e-6:
        return linear
    x_safe = linear.clamp(min=1e-4)
    density = -torch.log10(x_safe)
    mean_d = density.mean(dim=1, keepdim=True)
    density_out = mean_d + (1.0 + amount) * (density - mean_d)
    out = torch.pow(10.0, (-density_out).clamp(min=-2.0, max=6.0))
    return torch.where(linear > 1e-5, out, linear)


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

    # Subtle highlight warmth & shadow coolth split-tone
    hi_w = stock.highlight_warmth + 0.08 * float(warmth)
    sh_c = stock.shadow_coolth - 0.06 * float(warmth)
    if abs(hi_w) > 1e-6 or abs(sh_c) > 1e-6:
        luma_g = (
            0.2126 * graded[:, 0:1] + 0.7152 * graded[:, 1:2] + 0.0722 * graded[:, 2:3]
        ).clamp(0.0, 1.0)
        hi_mask = luma_g * luma_g
        sh_mask = (1.0 - luma_g) * (1.0 - luma_g)
        shift_r = 1.0 + hi_w * hi_mask - sh_c * sh_mask
        shift_g = torch.ones_like(luma_g)
        shift_b = 1.0 - hi_w * hi_mask + sh_c * sh_mask
        graded = graded * torch.cat([shift_r, shift_g, shift_b], dim=1)

    # Print black-point density lift (2383-style milky shadows)
    lift = stock.black_lift if black_lift_override is None else float(black_lift_override)
    if abs(lift) > 1e-6:
        graded = graded * (1.0 - lift) + lift

    if abs(strength - 1.0) > 1e-6:
        graded = linear_bchw + strength * (graded - linear_bchw)

    return graded.clamp(min=0.0)


def apply_tpdf_dither(
    display_bchw: torch.Tensor,
    mode: str = "8-bit",
    seed: int = 12345,
    frame_offset: int = 0,
) -> torch.Tensor:
    """Apply deterministic Triangular PDF dither to prevent codec banding in sky/shadows."""
    if mode == "Off":
        return display_bchw.clamp(0.0, 1.0)

    levels = 255.0 if mode == "8-bit" else 1023.0
    b, c, h, w = display_bchw.shape
    out = display_bchw.clone()

    for idx in range(b):
        gen = torch.Generator(device="cpu")
        gen.manual_seed((int(seed) + int(frame_offset) + idx) & 0x7FFFFFFF)
        u1 = torch.rand((1, c, h, w), generator=gen, dtype=torch.float32)
        u2 = torch.rand((1, c, h, w), generator=gen, dtype=torch.float32)
        noise = ((u1 + u2 - 1.0) / levels).to(device=display_bchw.device, dtype=display_bchw.dtype)
        out[idx : idx + 1] = (out[idx : idx + 1] + noise).clamp(0.0, 1.0)

    return out
