"""Modular color-transfer profiles, highlight recovery, film stock grading, and TPDF dithering."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Dict, Optional

import torch

from .presets import FilmStockPreset

INPUT_COLOR_SPACES = ("sRGB", "Rec.709", "Linear")
DITHER_MODES = ("8-bit", "10-bit", "Off")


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


COLOR_TRANSFER_PROFILES: Dict[str, ColorTransferProfile] = {
    "sRGB": SRGBTransferProfile(),
    "Rec.709": Rec709TransferProfile(),
    "Linear": LinearTransferProfile(),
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
