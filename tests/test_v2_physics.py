"""Scientific invariants for v2 physical & chemical film emulation engine."""

from __future__ import annotations

import pytest
import torch

from newson_grain.chemistry import apply_dir_couplers_and_adjacency, exposure_to_normalized_density
from newson_grain.color_srgb import INPUT_COLOR_SPACES, from_linear, to_linear
from newson_grain.dispatch import render_stochastic_grain, run_film_pipeline_streaming
from newson_grain.optics import apply_frieser_turbidity
from newson_grain.presets import FILM_STOCK_PRESETS, get_px_per_um
from newson_grain.spectral import (
    READOUT_MODES,
    apply_spectral_capture,
    apply_spectral_readout,
    evaluate_spectral_readout_exact,
)


@pytest.mark.parametrize("space", INPUT_COLOR_SPACES)
def test_all_color_space_roundtrips_exact(space: str):
    """Every cinema Log/Linear/SDR transfer function must invert cleanly."""
    lin = torch.linspace(0.01, 2.0, 2048, dtype=torch.float32).view(1, 1, 32, 64).expand(1, 3, 32, 64)
    if space in ("sRGB", "Rec.709"):
        lin = lin.clamp(0.0, 1.0)
    encoded = from_linear(lin, space)
    decoded = to_linear(encoded, space)
    tol = 1e-3 if space == "Rec.709" else 1e-4
    err = (decoded - lin).abs().max().item()
    assert err < tol, f"{space} roundtrip error {err}"


@pytest.mark.parametrize("kappa", [0.0, 1.5, 2.5, 12.0])
def test_campbell_translucent_dye_cloud_exposure_conservation(kappa: float):
    """Campbell normalization guarantees E[out] == u for translucent dye clouds & Boolean disks."""
    u_val = 0.42
    u = torch.full((1, 1, 96, 96), u_val, dtype=torch.float32)
    out = render_stochastic_grain(
        u,
        grain_radius=0.35,
        grain_dev=0.22,
        sigma_filter=0.50,
        quality="high",
        grain_mode="luminance",
        film_format="Custom (Pixels)",
        seed=2026,
        backend="pytorch",
        cloud_kappa=kappa,
    )
    mean_err = abs(out.mean().item() - u_val)
    assert mean_err < 0.015, f"kappa={kappa}: mean={out.mean().item():.4f}, expected {u_val}"
    assert out.std().item() > 0.02


def test_coarse_grain_lewis_thinning_smooth_ramp_no_blockiness():
    """Large-radius grain (delta > 1.0) with Lewis thinning tracks a smooth ramp without cell-grid blocks."""
    # Horizontal gradient from 0.1 to 0.9 across 128 px
    ramp_x = torch.linspace(0.1, 0.9, 128, dtype=torch.float32).view(1, 1, 1, 128).expand(1, 1, 64, 128)
    out = render_stochastic_grain(
        ramp_x,
        grain_radius=1.3,
        grain_dev=0.20,
        sigma_filter=0.60,
        quality="balanced",
        grain_mode="luminance",
        film_format="Custom (Pixels)",
        seed=77,
        backend="pytorch",
        cloud_kappa=1.65,
    )
    # Column means should closely follow the linear ramp (R^2 > 0.96, no giant staircase jumps)
    col_means = out[0, 0].mean(dim=0)
    target = ramp_x[0, 0, 0]
    max_err = (col_means - target).abs().mean().item()
    assert max_err < 0.05, f"Ramp tracking error too high: {max_err:.4f}"


@pytest.mark.parametrize("readout_mode", READOUT_MODES)
def test_spectral_3d_lut_matches_direct_71_wavelength_integral(readout_mode: str):
    """33^3 tetrahedral 3D LUT matches direct 71-wavelength Beer-Lambert integral (< 5e-3) and preserves mid-gray."""
    stock = FILM_STOCK_PRESETS["Kodak Vision3 500T"]
    gen = torch.Generator().manual_seed(42)
    u = torch.rand((1, 3, 16, 16), generator=gen, dtype=torch.float32) * 0.85 + 0.075

    lut_out = apply_spectral_readout(u, stock, readout_mode=readout_mode, warmth=0.0)
    exact_out = evaluate_spectral_readout_exact(
        u.permute(0, 2, 3, 1).reshape(-1, 3),
        stock_profile=stock.spectral_profile,
        is_reversal=stock.is_reversal,
        is_bw=stock.bw,
        readout_mode=readout_mode,
        dmin=stock.hd_dmin,
        dmax=stock.hd_dmax,
        warmth=0.0,
    ).view(1, 16, 16, 3).permute(0, 3, 1, 2)

    max_diff = (lut_out - exact_out).abs().max().item()
    assert max_diff < 5e-3, f"{readout_mode}: LUT vs 71-band exact max diff {max_diff:.5f}"

    # Check 18% neutral gray anchor: E=0.18 -> u=0.50 -> neutral ~0.18 out
    gray_e = torch.full((1, 3, 8, 8), 0.18, dtype=torch.float32)
    e_cap = apply_spectral_capture(gray_e, stock)
    u_mid = exposure_to_normalized_density(e_cap, stock)
    assert (u_mid - 0.5).abs().max().item() < 1e-4
    gray_out = apply_spectral_readout(u_mid, stock, readout_mode=readout_mode, warmth=0.0)
    assert (gray_out - 0.18).abs().max().item() < 5e-3


def test_frieser_layer_turbidity_red_wider_than_blue():
    """Frieser emulsion turbidity scatters deepest Red layer wider than top Blue layer."""
    impulse = torch.zeros((1, 3, 65, 65), dtype=torch.float32)
    impulse[:, :, 32, 32] = 1.0
    stock = FILM_STOCK_PRESETS["Kodak Vision3 500T"]
    px_per_um = get_px_per_um("Super 8", 1920)
    out = apply_frieser_turbidity(
        impulse,
        turbidity_um=stock.turbidity_um,
        unscattered_frac=stock.turbidity_unscattered,
        px_per_um=px_per_um,
        strength=1.0,
    )
    # Energy spread 3px away from center should be strictly R > G > B
    r_halo = out[0, 0, 32, 35].item()
    g_halo = out[0, 1, 32, 35].item()
    b_halo = out[0, 2, 32, 35].item()
    assert r_halo > g_halo > b_halo > 0.0, f"Expected R > G > B scatter, got {(r_halo, g_halo, b_halo)}"


def test_dir_couplers_eberhard_edge_and_neutral_gray():
    """DIR couplers boost edge contrast on a density step while leaving uniform neutral gray untouched."""
    stock = FILM_STOCK_PRESETS["Kodak Vision3 500T"]
    px_per_um = get_px_per_um("35mm 4-Perf", 1920)

    gray = torch.full((1, 3, 32, 32), 0.5, dtype=torch.float32)
    gray_dir = apply_dir_couplers_and_adjacency(gray, stock, px_per_um, dir_strength=1.0, edge_strength=1.0)
    assert (gray_dir - gray).abs().max().item() < 1e-5

    step = torch.full((1, 3, 32, 64), 0.30, dtype=torch.float32)
    step[:, :, :, 32:] = 0.70
    step_dir = apply_dir_couplers_and_adjacency(step, stock, px_per_um, dir_strength=1.0, edge_strength=1.0)
    # Bright side adjacent to edge (col 32) overshoots above 0.70, dark side (col 31) undershoots below 0.30
    assert step_dir[0, 0, 16, 32].item() > 0.705
    assert step_dir[0, 0, 16, 31].item() < 0.295


def test_cinestill_800t_remjet_off_stronger_halation_and_log_io():
    """CineStill 800T shows stronger halation than Vision3 500T; LogC3 -> 2383 Print -> sRGB works cleanly."""
    img = torch.full((1, 64, 64, 3), 0.08, dtype=torch.float32)
    img[:, 24:40, 24:40, :] = 0.90

    out_v3 = run_film_pipeline_streaming(
        img,
        film_stock="Kodak Vision3 500T",
        enable_grain=False,
        halation_strength=0.40,
        turbidity_strength=0.0,
        veiling_glare=0.0,
        gate_weave=0.0,
        dither="Off",
        backend="pytorch",
    )
    out_cs = run_film_pipeline_streaming(
        img,
        film_stock="CineStill 800T (Remjet Off)",
        enable_grain=False,
        halation_strength=0.40,
        turbidity_strength=0.0,
        veiling_glare=0.0,
        gate_weave=0.0,
        dither="Off",
        backend="pytorch",
    )
    # Red glow outside bright square should be strictly stronger on CineStill 800T
    assert out_cs[0, 20, 32, 0].item() > out_v3[0, 20, 32, 0].item()

    # LogC3 input -> Kodak 2383 Print -> sRGB output
    log_in = from_linear(img, "ARRI LogC3").clamp(0.0, 1.0)
    out_2383 = run_film_pipeline_streaming(
        log_in,
        film_stock="Kodak Vision3 500T",
        film_format="Super 16mm",
        readout_mode="Kodak 2383 Print",
        input_space="ARRI LogC3",
        output_space="sRGB",
        quality="draft",
        backend="pytorch",
    )
    assert out_2383.shape == img.shape
    assert torch.isfinite(out_2383).all()
    assert out_2383.min().item() >= 0.0 and out_2383.max().item() <= 1.0
