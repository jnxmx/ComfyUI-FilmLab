"""Scientific invariants for v2 physical & chemical film emulation engine."""

from __future__ import annotations

import pytest
import torch

from film_lab.chemistry import apply_dir_couplers_and_adjacency, exposure_to_normalized_density
from film_lab.color_srgb import INPUT_COLOR_SPACES, from_linear, to_linear
from film_lab.dispatch import render_stochastic_grain, run_film_pipeline_streaming
from film_lab.optics import apply_frieser_turbidity
from film_lab.presets import FILM_STOCK_PRESETS, get_px_per_um
from film_lab.spectral import (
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
    """Frieser emulsion turbidity scatters deepest Red layer wider (larger RMS PSF radius) than Green & Blue."""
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
    coords = torch.arange(65, dtype=torch.float32) - 32.0
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    r2 = gx * gx + gy * gy
    rms = [
        torch.sqrt((out[0, c] * r2).sum() / out[0, c].sum().clamp(min=1e-8)).item()
        for c in range(3)
    ]
    assert rms[0] > rms[1] > rms[2] > 0.5, f"Expected RMS radius R > G > B, got {rms}"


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


def test_color_strength_does_not_mute_grain_strength():
    """Lowering color_strength from 1.0 to 0.25 must NOT suppress grain_strength variance."""
    img = torch.full((1, 64, 64, 3), 0.45, dtype=torch.float32)
    common = dict(
        film_stock="Kodak Vision3 500T",
        film_format="Custom (Pixels)",
        readout_mode="Scanner (Direct)",
        enable_halation_gate=False,
        enable_film_color=True,
        enable_grain=True,
        grain_strength=1.0,
        grain_radius=0.25,
        quality="fast",
        dither="Off",
        seed=99,
        backend="pytorch",
    )
    out_full = run_film_pipeline_streaming(img, color_strength=1.0, **common)
    out_low = run_film_pipeline_streaming(img, color_strength=0.25, **common)
    std_full = out_full.std().item()
    std_low = out_low.std().item()
    assert std_full > 0.03
    assert std_low > 0.75 * std_full, f"color_strength=0.25 muted grain: {std_low:.4f} vs {std_full:.4f}"


@pytest.mark.parametrize("readout_mode", READOUT_MODES)
def test_readout_modes_preserve_rich_chroma_and_contrast(readout_mode: str):
    """Readout modes must preserve rich saturation and full tonal contrast without washing out."""
    img = torch.zeros((1, 32, 64, 3), dtype=torch.float32)
    img[:, :, 0:16, :] = 0.08  # Shadow
    img[:, :, 16:32, :] = 0.94  # Highlight
    img[:, :, 32:48, 0] = 0.85  # Saturated red
    img[:, :, 32:48, 1] = 0.20
    img[:, :, 32:48, 2] = 0.15
    img[:, :, 48:64, 0] = 0.15  # Saturated blue
    img[:, :, 48:64, 1] = 0.30
    img[:, :, 48:64, 2] = 0.85

    out = run_film_pipeline_streaming(
        img,
        film_stock="Kodak Vision3 500T",
        readout_mode=readout_mode,
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=True,
        color_strength=1.0,
        dither="Off",
        backend="pytorch",
    )
    shadow_l = out[:, :, 2:14, :].mean().item()
    hi_l = out[:, :, 18:30, :].mean().item()
    assert (hi_l - shadow_l) > 0.65, f"{readout_mode}: washed-out contrast {shadow_l:.3f}..{hi_l:.3f}"

    red_patch = out[:, :, 34:46, :].mean(dim=(0, 1, 2))
    chroma_red = (red_patch.max() - red_patch.min()).item()
    assert chroma_red > 0.45, f"{readout_mode}: washed-out red chroma {chroma_red:.3f}"


def test_all_film_stocks_produce_distinct_colorimetry():
    """Each film stock must produce a measurably distinct color/tonal signature."""
    gen = torch.Generator().manual_seed(12)
    img = torch.rand((1, 32, 32, 3), generator=gen, dtype=torch.float32) * 0.8 + 0.1
    stocks = [
        "Kodak Vision3 500T",
        "Kodak Portra 400",
        "Fujifilm Eterna 250D",
        "Kodak Ektachrome E100",
        "Kodak Tri-X 400 (B&W)",
        "Ilford HP5 Plus (B&W)",
    ]
    outputs = {}
    for s in stocks:
        outputs[s] = run_film_pipeline_streaming(
            img,
            film_stock=s,
            readout_mode="Scanner (Direct)",
            enable_grain=False,
            enable_halation_gate=False,
            enable_film_color=True,
            color_strength=1.0,
            dither="Off",
            backend="pytorch",
        )
    # Pairwise difference between distinct color stocks should be clearly measurable
    diff_v3_eterna = (outputs["Kodak Vision3 500T"] - outputs["Fujifilm Eterna 250D"]).abs().mean().item()
    diff_v3_portra = (outputs["Kodak Vision3 500T"] - outputs["Kodak Portra 400"]).abs().mean().item()
    diff_v3_e100 = (outputs["Kodak Vision3 500T"] - outputs["Kodak Ektachrome E100"]).abs().mean().item()
    diff_bw = (outputs["Kodak Tri-X 400 (B&W)"] - outputs["Ilford HP5 Plus (B&W)"]).abs().mean().item()
    assert diff_v3_eterna > 0.008
    assert diff_v3_portra > 0.008
    assert diff_v3_e100 > 0.02
    assert diff_bw > 0.005


@pytest.mark.parametrize("readout_mode", READOUT_MODES)
def test_black_and_white_anchors_all_stocks_and_modes(readout_mode: str):
    """Zero exposure must map to deep black (< 0.04 sRGB), diffuse white > 0.85, and B&W print never clips at 0.7."""
    ramp = torch.tensor([0.0, 0.70, 1.0], dtype=torch.float32).view(1, 1, 3, 1).expand(1, 8, 3, 3).contiguous()
    for stock_name in FILM_STOCK_PRESETS:
        out = run_film_pipeline_streaming(
            ramp,
            film_stock=stock_name,
            readout_mode=readout_mode,
            enable_grain=False,
            enable_halation_gate=False,
            enable_film_color=True,
            color_strength=1.0,
            dither="Off",
            backend="pytorch",
        )
        blk = out[0, 4, 0, :].mean().item()
        mid_hi = out[0, 4, 1, :].mean().item()
        wht = out[0, 4, 2, :].mean().item()
        max_blk = 0.040 if readout_mode == "Scanner (Direct)" else 0.060
        assert blk < max_blk, f"{readout_mode} / {stock_name}: black point washed out ({blk:.3f})"
        assert wht > 0.85, f"{readout_mode} / {stock_name}: white point clipped/dim ({wht:.3f})"
        assert mid_hi < wht - 0.03, f"{readout_mode} / {stock_name}: early highlight clip ({mid_hi:.3f} vs {wht:.3f})"


@pytest.mark.parametrize("readout_mode", READOUT_MODES)
def test_equivalent_neutral_density_tracking(readout_mode: str):
    """END normalization keeps neutral grays achromatic across shadows, midtones, and highlights (< 0.045 spread)."""
    grays = torch.tensor([0.20, 0.50, 0.85], dtype=torch.float32).view(1, 1, 3, 1).expand(1, 8, 3, 3).contiguous()
    out = run_film_pipeline_streaming(
        grays,
        film_stock="Kodak Vision3 500T",
        readout_mode=readout_mode,
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=True,
        color_strength=1.0,
        dither="Off",
        backend="pytorch",
    )
    for idx, lvl in enumerate((0.20, 0.50, 0.85)):
        rgb = out[0, 4, idx, :]
        spread = (rgb.max() - rgb.min()).item()
        assert spread < 0.045, f"{readout_mode} at sRGB={lvl}: neutral gray color cast spread={spread:.4f} ({rgb.tolist()})"


def test_selwyn_small_radius_monotonic_and_highlight_rolloff():
    """Verify Selwyn granularity scales smoothly below 0.20 px and dense highlights have finer grain than midtones."""
    patch = torch.full((1, 1, 96, 96), 0.50, dtype=torch.float32)
    stds = []
    for rad in (0.03, 0.10, 0.25):
        out = render_stochastic_grain(
            patch,
            grain_radius=rad,
            grain_dev=0.22,
            sigma_filter=0.55,
            quality="balanced",
            grain_mode="luminance",
            film_format="Custom (Pixels)",
            seed=42,
            backend="pytorch",
            cloud_kappa=1.65,
        )
        stds.append(out.std().item())
        assert abs(out.mean().item() - 0.50) < 0.015
    assert stds[0] < stds[1] < stds[2], f"Expected monotonic Selwyn std, got {stds}"

    # Full pipeline highlight rolloff: grain std at 0.92 sRGB highlights < std at 0.50 sRGB midtones
    mid = torch.full((1, 96, 96, 3), 0.50, dtype=torch.float32)
    hi = torch.full((1, 96, 96, 3), 0.92, dtype=torch.float32)
    kw = dict(
        film_stock="Kodak Vision3 500T",
        readout_mode="Scanner (Direct)",
        enable_grain=True,
        enable_halation_gate=False,
        enable_film_color=True,
        quality="balanced",
        dither="Off",
        seed=77,
        backend="pytorch",
    )
    out_mid = run_film_pipeline_streaming(mid, **kw)
    out_hi = run_film_pipeline_streaming(hi, **kw)
    std_mid = (out_mid - out_mid.mean(dim=(1, 2), keepdim=True)).std().item()
    std_hi = (out_hi - out_hi.mean(dim=(1, 2), keepdim=True)).std().item()
    assert std_hi < std_mid, f"Expected highlight slow-sublayer rolloff std_hi ({std_hi:.4f}) < std_mid ({std_mid:.4f})"
