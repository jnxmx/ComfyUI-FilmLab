"""Sensitometry (dual-sublayer H&D curves) & wet-chemical development (DIR couplers / Eberhard adjacency)."""

from __future__ import annotations

import math

import torch

from .optics import _separable_erf_blur, _separable_gaussian_blur
from .presets import FilmStockPreset


def exposure_to_normalized_density(
    exposure_bchw: torch.Tensor,
    stock: FilmStockPreset,
    shadow_toe_offset: float = 0.0,
    exposure_ev: float = 0.0,
    push_pull: float = 0.0,
    pre_flash: float = 0.0,
) -> torch.Tensor:
    """Map linear emulsion exposure [B, 3, H, W] to normalized optical density u in [0, 1].

    Uses an asymmetric per-channel dual-sublayer (Fast + Slow emulsion) H&D characteristic
    curve with camera exposure (EV), pre-flash base fog, and Push/Pull development kinetics.
    """
    x = exposure_bchw.clamp(min=0.0)
    ev = float(exposure_ev)
    if abs(ev) > 1e-5:
        x = x * (2.0 ** ev)
    flash = max(float(pre_flash), 0.0)
    if flash > 1e-6:
        x = x + 0.04 * flash

    log_h = torch.log10((x + 1e-5) / 0.18)  # 0.0 at 18% gray, ~+0.74 at 1.0 diffuse white

    push = min(max(float(push_pull), -2.0), 3.0)
    push_gamma_mult = min(max(1.0 + 0.16 * push, 0.65), 1.65)

    gamma_t = x.new_tensor(stock.hd_gamma).view(1, 3, 1, 1) * push_gamma_mult
    toe_vec = x.new_tensor(stock.hd_toe_slope).view(1, 3, 1, 1)
    split_vec = x.new_tensor(stock.hd_shoulder_split).view(1, 3, 1, 1)

    # Fast sublayer governs toe/shadows, slow sublayer governs extended highlight shoulder
    toe_mod = max(0.35, 1.0 - 0.55 * float(shadow_toe_offset))
    k_fast = (3.1 * gamma_t * toe_vec * toe_mod).clamp(min=0.8, max=6.8)
    k_slow = (2.4 * gamma_t).clamp(min=0.8, max=6.2)

    # Exact identity at log_h = 0: 0.5*sigmoid(+split) + 0.5*sigmoid(-split) == 0.5
    u_raw = 0.5 * (
        torch.sigmoid(k_fast * log_h + split_vec)
        + torch.sigmoid(k_slow * log_h - split_vec)
    )

    # Zero-exposure base anchor (preserved cleanly when pre_flash==0 and push<=0;
    # positive Push/Pre-Flash introduce small physical chemical base-fog D_min lift).
    log_h0 = math.log10((1e-5 + 0.04 * flash) / 0.18)
    u0 = 0.5 * (
        torch.sigmoid(k_fast * log_h0 + split_vec)
        + torch.sigmoid(k_slow * log_h0 - split_vec)
    )
    shadow_w = ((1.0 - 2.0 * u_raw) / (1.0 - 2.0 * u0).clamp(min=0.1)).clamp(min=0.0)
    base_fog = (0.008 * max(push, 0.0) + 0.05 * flash) * (1.0 - 2.0 * u_raw).clamp(min=0.0)
    u = u_raw - u0 * shadow_w + base_fog
    return u.clamp(0.0, 1.0 - 1e-5)


def apply_dir_couplers_and_adjacency(
    u_density_bchw: torch.Tensor,
    stock: FilmStockPreset,
    px_per_um: float,
    dir_strength: float = 1.0,
    edge_strength: float = 1.0,
    push_pull: float = 0.0,
) -> torch.Tensor:
    """Apply wet-chemical development effects in optical density space [B, 3, H, W]:

    1. Eberhard / Mackie-line spatial adjacency effect (fresh developer diffusion at density edges)
    2. DIR-coupler interlayer chemical inhibition (enhances subtractive chromatic purity while
       keeping neutral grays strictly invariant).
    """
    d_s = max(float(dir_strength), 0.0)
    e_s = max(float(edge_strength), 0.0)
    if d_s <= 1e-5 and e_s <= 1e-5:
        return u_density_bchw

    u = u_density_bchw.clamp(0.0, 1.0)
    out = u
    push = min(max(float(push_pull), -2.0), 3.0)

    # 1. Spatial Eberhard adjacency effect (bandpass mid-frequency Mackie lines; avoids 1px overshoot)
    eff_edge = stock.dir_edge_strength * e_s * max(0.7, 1.0 + 0.18 * push)
    if eff_edge > 1e-5:
        sigma_edge = min(max(stock.dir_diffusion_um * float(px_per_um), 0.6), 6.0)
        sigma_fine = min(max(0.22 * sigma_edge, 0.34), 0.90)
        fine_edge = _separable_erf_blur(u, sigma_fine)
        blur_edge = _separable_gaussian_blur(u, sigma_edge)
        activity = 4.0 * u * (1.0 - u)  # Peaks at 1.0 in midtones, 0 at base/shoulder saturation
        out = out + eff_edge * activity * (fine_edge - blur_edge)

    # 2. Interlayer DIR coupler chemical inhibition (color emulsions only)
    eff_inter = stock.dir_interlayer * d_s * max(0.5, 1.0 - 0.08 * push)
    if not stock.bw and eff_inter > 1e-5:
        sigma_inter = min(max(0.55 * stock.dir_diffusion_um * float(px_per_um), 0.5), 4.5)
        blur_inter = _separable_gaussian_blur(u, sigma_inter)
        # Zero-mean across channels guarantees neutral gray (R==G==B) has zero color cast
        chroma_dev = blur_inter - blur_inter.mean(dim=1, keepdim=True)
        out = out + eff_inter * chroma_dev

    return out.clamp(1e-5, 1.0 - 1e-5)
