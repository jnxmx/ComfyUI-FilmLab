"""Strict calibration regression tests for tone curves, HDR highlight protection, formats, grain, and optics presets."""

from __future__ import annotations

import math

import pytest
import torch

from film_lab.chemistry import exposure_to_normalized_density
from film_lab.color_srgb import apply_stock_hue_response, apply_subtractive_saturation, from_linear, to_linear
from film_lab.dispatch import run_film_pipeline_streaming
from film_lab.optics import OPTICS_PRESET_NAMES, OPTICS_PRESETS
from film_lab.presets import FILM_FORMAT_SPECS, FILM_STOCK_PRESETS, get_film_format_spec
from film_lab.preview_api import render_preview_tensor
from film_lab.spectral import READOUT_MODES, apply_spectral_readout, evaluate_spectral_readout_exact


def _midtone_linear_gamma(stock_name: str, readout_mode: str) -> float:
    stock = FILM_STOCK_PRESETS[stock_name]
    srgb_pts = torch.tensor([0.25, 0.65], dtype=torch.float32)
    lin_pts = to_linear(srgb_pts.view(1, 1, 2, 1).expand(1, 3, 2, 1), "sRGB")
    u_n3 = exposure_to_normalized_density(lin_pts, stock)[0, :, :, 0].t()
    out_lin = evaluate_spectral_readout_exact(
        u_n3,
        stock.spectral_profile,
        stock.is_reversal,
        stock.bw,
        readout_mode,
        stock.hd_dmin,
        stock.hd_dmax,
        hdr_headroom=False,
    )
    return math.log(max(out_lin[1, 1].item(), 1e-6) / max(out_lin[0, 1].item(), 1e-6)) / math.log(
        lin_pts[0, 1, 1, 0].item() / lin_pts[0, 1, 0, 0].item()
    )


def test_readout_mode_gamma_ordering_and_neutrality():
    """Scanners sit cleanly below print contrast; Scanner (Direct) stays neutral (~1.08), never harsher than 2383 Print."""
    g_noritsu = _midtone_linear_gamma("Kodak Vision3 500T", "Scanner (Noritsu HS-1800)")
    g_direct = _midtone_linear_gamma("Kodak Vision3 500T", "Scanner (Direct)")
    g_frontier = _midtone_linear_gamma("Kodak Vision3 500T", "Scanner (Frontier SP-3000)")
    g_endura = _midtone_linear_gamma("Kodak Vision3 500T", "Kodak Endura Paper (RA-4)")
    g_3513 = _midtone_linear_gamma("Kodak Vision3 500T", "Fuji 3513 Print")
    g_2383 = _midtone_linear_gamma("Kodak Vision3 500T", "Kodak 2383 Print")

    assert g_noritsu < g_direct < g_frontier
    assert g_direct < g_endura <= g_3513 < g_2383
    assert 0.96 <= g_direct <= 1.12, f"Scanner (Direct) gamma drifted: {g_direct:.3f}"
    assert 1.12 <= g_2383 <= 1.32, f"Kodak 2383 gamma drifted: {g_2383:.3f}"

    g_bw_direct = _midtone_linear_gamma("Kodak Tri-X 400 (B&W)", "Scanner (Direct)")
    assert 1.10 <= g_bw_direct <= 1.38, f"Tri-X 400 Scanner (Direct) gamma too harsh: {g_bw_direct:.3f}"


@pytest.mark.parametrize("readout_mode", READOUT_MODES)
def test_hdr_highlights_650_nits_preserve_srgb_detail(readout_mode: str):
    """HDR highlights at 1.5x, 3.2x (650 nits), and 6.0x linear roll off strictly monotonically below sRGB 0.996."""
    hdr = torch.tensor([1.5, 3.2, 6.0], dtype=torch.float32).view(1, 1, 3, 1).expand(1, 8, 3, 3).contiguous()
    out = run_film_pipeline_streaming(
        hdr,
        input_space="Linear",
        output_space="sRGB",
        film_stock="Kodak Vision3 500T",
        readout_mode=readout_mode,
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=True,
        dither="Off",
        backend="pytorch",
    )
    vals = [out[0, 4, i, :].mean().item() for i in range(3)]
    assert vals[0] < vals[1] < vals[2] < 0.996, f"{readout_mode} clipped HDR highlights: {vals}"


def test_film_format_cleanup_and_monotonic_grain_calibration():
    """Five physical formats + Custom (no duplicate 8mm), realistic 35mm RMS, and clear size progression."""
    assert list(FILM_FORMAT_SPECS.keys()) == [
        "65mm IMAX",
        "35mm VistaVision",
        "35mm 4-Perf",
        "Super 16mm",
        "Super 8",
        "Custom (Pixels)",
    ]
    assert get_film_format_spec("8mm").name == "Super 8"

    patch = torch.full((1, 80, 80, 3), 0.50, dtype=torch.float32)
    stats = {}
    for fmt in ("65mm IMAX", "35mm VistaVision", "35mm 4-Perf", "Super 16mm", "Super 8"):
        out = run_film_pipeline_streaming(
            patch,
            film_format=fmt,
            quality="fast",
            backend="pytorch",
            reference_frame_width=1184,
            dither="Off",
        )
        c = out[:, 12:-12, 12:-12, :]
        rms = c.std().item()
        p = c[0, :, :, 1] - c[0, :, :, 1].mean()
        lag1 = (p[:, :-1] * p[:, 1:]).mean().item() / (p.var().item() + 1e-8)
        stats[fmt] = (rms, lag1)

    assert (
        stats["65mm IMAX"][0]
        < stats["35mm VistaVision"][0]
        < stats["35mm 4-Perf"][0]
        < stats["Super 16mm"][0]
        < stats["Super 8"][0]
    ), f"Non-monotonic grain RMS across formats: {stats}"

    rms_35 = stats["35mm 4-Perf"][0]
    assert 2.0 / 255.0 <= rms_35 <= 4.8 / 255.0, f"35mm 4-Perf default RMS out of range: {rms_35 * 255:.2f}/255"
    assert stats["Super 8"][1] > stats["35mm 4-Perf"][1] > 0.22, f"Grain spatial size broken: {stats}"


def test_all_optics_presets_execute_and_differentiate():
    """All 8 OPTICS_PRESETS produce valid finite images with clear optical differentiation."""
    img = torch.full((1, 64, 64, 3), 0.25, dtype=torch.float32)
    img[:, 24:40, 24:40, :] = 0.92  # bright highlight target for halation/diffusion

    outputs = {}
    for preset in OPTICS_PRESET_NAMES:
        assert preset in OPTICS_PRESETS
        out = run_film_pipeline_streaming(
            img,
            optics_preset=preset,
            enable_grain=False,
            enable_halation_gate=True,
            enable_film_color=True,
            dither="Off",
            backend="pytorch",
            reference_frame_width=1184,
        )
        assert torch.isfinite(out).all()
        assert out.min().item() >= 0.0 and out.max().item() <= 1.0
        outputs[preset] = out

    # Night Neon should create more halation spill adjacent to bright square than Studio Technical
    halo_neon = outputs["Night Neon (Heavy Halation)"][:, 16:22, 24:40, 0].mean().item()
    halo_studio = outputs["Studio Technical (Crisp)"][:, 16:22, 24:40, 0].mean().item()
    assert halo_neon > halo_studio + 0.015, f"Night Neon halation too weak vs Studio ({halo_neon:.4f} vs {halo_studio:.4f})"

    # Vintage 1970s Prime should darken corners more than Modern Cinema due to lens_vignette
    corner_vintage = outputs["Vintage 1970s Prime"][:, 2, 2, :].mean().item()
    corner_modern = outputs["Modern Cinema (Clean)"][:, 2, 2, :].mean().item()
    assert corner_vintage < corner_modern - 0.01, f"Vintage vignette not darkening corner ({corner_vintage:.4f} vs {corner_modern:.4f})"


def test_saturated_red_preserves_crimson_hue_without_orange_brown_shift():
    """Saturated red flower tones keep rich crimson hue matching Vision3 500T without orange-brown blowout."""
    red_srgb = torch.tensor([0.75, 0.02, 0.02], dtype=torch.float32).view(1, 1, 1, 3).expand(1, 32, 32, 3).contiguous()
    out = run_film_pipeline_streaming(
        red_srgb,
        film_stock="Kodak Vision3 500T",
        readout_mode="Scanner (Direct)",
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=True,
        dither="Off",
        backend="pytorch",
    )
    r, g, b = out[0, 16, 16].tolist()
    assert r > 0.62, f"Red too dim/muddy: {[r, g, b]}"
    assert g < 0.20 and (g / max(r, 1e-6)) < 0.28, f"Red shifted orange-brown (G={g:.3f}, G/R={g / max(r, 1e-6):.2f}): {[r, g, b]}"
    assert b < 0.10, f"Red shifted magenta (B={b:.3f}): {[r, g, b]}"

    # Direct subtractive saturation guard: zero minor channels never blow up dominant primary
    lin_pure_r = torch.tensor([0.65, 0.0, 0.0], dtype=torch.float32).view(1, 3, 1, 1)
    sat_out = apply_subtractive_saturation(lin_pure_r, 0.30)
    assert sat_out[0, 0, 0, 0].item() <= 0.651, f"Subtractive sat blew up pure primary: {sat_out.flatten().tolist()}"


def test_preview_respects_optics_preset_even_when_sliders_at_default():
    """Preview API must apply Night Neon halation/diffusion even if UI sliders still carry default values."""
    img = torch.full((1, 64, 64, 3), 0.15, dtype=torch.float32)
    img[:, 24:40, 24:40, :] = 0.94

    prev_modern, _, _ = render_preview_tensor(
        img,
        node_class="FilmLabEmulation",
        params={"optics_preset": "Modern Cinema (Clean)", "enable_grain": False, "halation_strength": 0.28, "diffusion_strength": 0.0},
        mode="fit",
        backend="pytorch",
    )
    prev_neon, _, _ = render_preview_tensor(
        img,
        node_class="FilmLabEmulation",
        params={"optics_preset": "Night Neon (Heavy Halation)", "enable_grain": False, "halation_strength": 0.28, "diffusion_strength": 0.0},
        mode="fit",
        backend="pytorch",
    )
    halo_modern = prev_modern[:, 14:20, 24:40, 0].mean().item()
    halo_neon = prev_neon[:, 14:20, 24:40, 0].mean().item()
    assert halo_neon > halo_modern + 0.05, f"Preview ignored optics_preset halation ({halo_neon:.4f} vs {halo_modern:.4f})"


def test_clean_grain_only_matches_film_stock_shadow_and_midtone_scaling():
    """Clean (Grain Only) runs in perceptual density space with sublayer rolloff so shadows aren't 5x louder."""
    dark = torch.full((1, 80, 80, 3), 0.05, dtype=torch.float32)
    mid = torch.full((1, 80, 80, 3), 0.50, dtype=torch.float32)

    clean_dark = run_film_pipeline_streaming(
        dark, film_stock="Clean (Grain Only)", quality="fast", backend="pytorch", reference_frame_width=1010, dither="Off"
    )[:, 12:-12, 12:-12, :].std().item() * 255.0
    clean_mid = run_film_pipeline_streaming(
        mid, film_stock="Clean (Grain Only)", quality="fast", backend="pytorch", reference_frame_width=1010, dither="Off"
    )[:, 12:-12, 12:-12, :].std().item() * 255.0
    v3_mid = run_film_pipeline_streaming(
        mid, film_stock="Kodak Vision3 500T", quality="fast", backend="pytorch", reference_frame_width=1010, dither="Off"
    )[:, 12:-12, 12:-12, :].std().item() * 255.0

    assert clean_dark < 2.5, f"Clean (Grain Only) dark shadow grain amplified too hard: {clean_dark:.2f}/255"
    ratio = clean_mid / max(v3_mid, 1e-4)
    assert 0.65 <= ratio <= 1.35, f"Clean vs Vision3 500T midtone grain mismatch: {clean_mid:.2f} vs {v3_mid:.2f} ({ratio:.2f}x)"


def test_saturated_primary_grain_does_not_explode():
    """Saturated reds/blues must not exceed ~1.35x neutral midtone grain amplitude."""
    colors = {
        "mid_gray": [0.45, 0.45, 0.45],
        "red_petal": [0.71, 0.01, 0.03],
        "blue_sky": [0.08, 0.22, 0.80],
    }
    res = {}
    for name, col in colors.items():
        patch = torch.tensor(col, dtype=torch.float32).view(1, 1, 1, 3).expand(1, 64, 64, 3).contiguous()
        c0 = run_film_pipeline_streaming(
            patch,
            film_format="35mm 4-Perf",
            enable_grain=False,
            enable_halation_gate=False,
            enable_film_color=True,
            film_stock="Kodak Vision3 500T",
            reference_frame_width=1920,
            dither="Off",
            backend="pytorch",
        )
        cg = run_film_pipeline_streaming(
            patch,
            film_format="35mm 4-Perf",
            enable_grain=True,
            enable_halation_gate=False,
            enable_film_color=True,
            film_stock="Kodak Vision3 500T",
            grain_radius=0.13,
            grain_strength=0.32,
            reference_frame_width=1920,
            dither="Off",
            backend="pytorch",
            seed=42,
        )
        d = (cg[:, 8:-8, 8:-8, :] - c0[:, 8:-8, 8:-8, :]) * 255.0
        y_d = 0.2126 * d[0, ..., 0] + 0.7152 * d[0, ..., 1] + 0.0722 * d[0, ..., 2]
        res[name] = (
            d[0, ..., 0].std().item(),
            d[0, ..., 1].std().item(),
            d[0, ..., 2].std().item(),
            y_d.std().item(),
        )

    y_mid = res["mid_gray"][3]
    r_red = res["red_petal"][0]
    b_blue = res["blue_sky"][2]
    assert r_red < 6.0, f"Red petal R_std exploded: {r_red:.2f}/255"
    assert r_red <= 1.35 * y_mid, f"Red petal grain {r_red:.2f} exceeded 1.35x mid_gray {y_mid:.2f}"
    assert b_blue <= 1.35 * y_mid, f"Blue sky grain {b_blue:.2f} exceeded 1.35x mid_gray {y_mid:.2f}"


def test_all_film_stocks_have_calibrated_grain_defaults():
    """All 24 film stocks expose calibrated radius/strength presets ordered monotonically by ISO speed."""
    for name, stock in FILM_STOCK_PRESETS.items():
        assert 0.04 <= stock.default_radius <= 0.18, f"{name} radius out of range: {stock.default_radius}"
        assert 0.15 <= stock.default_strength <= 0.45, f"{name} strength out of range: {stock.default_strength}"

    velvia = FILM_STOCK_PRESETS["Fujichrome Velvia 50"]
    v250d = FILM_STOCK_PRESETS["Kodak Vision3 250D"]
    v500t = FILM_STOCK_PRESETS["Kodak Vision3 500T"]
    cs800t = FILM_STOCK_PRESETS["CineStill 800T (Remjet Off)"]
    assert velvia.default_radius < v250d.default_radius < v500t.default_radius < cs800t.default_radius
    assert velvia.default_strength < v250d.default_strength < v500t.default_strength < cs800t.default_strength


def test_fast_grid_sample_lut_matches_exact_71_band():
    """Fast 5D grid_sample LUT lookup must stay within <0.005 max abs error and preserve R/G/B orientation."""
    torch.manual_seed(42)
    pts = torch.rand(256, 3)
    asym = torch.tensor([[0.90, 0.10, 0.20], [0.10, 0.85, 0.15], [0.15, 0.20, 0.92]], dtype=torch.float32)
    test_u = torch.cat([pts, asym], dim=0)
    u_bchw = test_u.t().view(1, 3, -1, 1)

    for stock_name in ("Kodak Vision3 500T", "Kodak Portra 160", "Fujichrome Provia 100F", "Kodak 5222 Double-X (B&W)"):
        st = FILM_STOCK_PRESETS[stock_name]
        for rmode in READOUT_MODES:
            exact = evaluate_spectral_readout_exact(
                test_u,
                st.spectral_profile,
                st.is_reversal,
                st.bw,
                rmode,
                st.hd_dmin,
                st.hd_dmax,
                orange_mask=st.orange_mask_strength,
                hdr_headroom=False,
            )
            fast = apply_spectral_readout(u_bchw, st, readout_mode=rmode, hdr_headroom=False)[0, :, :, 0].t()
            err = (exact - fast).abs().max().item()
            assert err < 0.005, f"LUT err {err:.5f} >= 0.005 for {stock_name} / {rmode}"


def test_hdr_to_sdr_shadow_midtone_parity_and_headroom():
    """HDR inputs mapped to sRGB keep shadow/midtone parity with SDR and unclipped highlight rolloff."""
    sdr_vals = torch.tensor([0.05, 0.18, 0.40, 0.65, 0.85, 0.96], dtype=torch.float32)
    sdr_strip = sdr_vals.view(1, 1, 6, 1).expand(1, 32, 6, 3).clone()
    sdr_big = torch.nn.functional.interpolate(
        sdr_strip.permute(0, 3, 1, 2), size=(96, 384), mode="nearest"
    ).permute(0, 2, 3, 1).contiguous()

    hdr_lin = torch.tensor([0.0044, 0.0308, 0.1655, 0.5896, 1.4742, 2.5553], dtype=torch.float32)
    hdr_strip = hdr_lin.view(1, 1, 6, 1).expand(1, 32, 6, 3).clone()
    hdr_big = from_linear(
        torch.nn.functional.interpolate(hdr_strip.permute(0, 3, 1, 2), size=(96, 384), mode="nearest"),
        "HDR",
    ).permute(0, 2, 3, 1).contiguous()

    def _cols(t: torch.Tensor):
        return [float(t[0, 48, c, 0]) for c in (32, 96, 160, 224, 288, 352)]

    for kw in (
        dict(enable_grain=False, enable_halation_gate=True, enable_film_color=False, film_stock="Clean (Grain Only)"),
        dict(enable_grain=False, enable_halation_gate=False, enable_film_color=True, film_stock="Kodak Vision3 500T"),
        dict(enable_grain=False, enable_halation_gate=True, enable_film_color=True, film_stock="Kodak Vision3 500T"),
    ):
        cs = _cols(run_film_pipeline_streaming(sdr_big, input_space="sRGB", output_space="sRGB", dither="Off", **kw))
        ch = _cols(run_film_pipeline_streaming(hdr_big, input_space="HDR", output_space="sRGB", dither="Off", **kw))
        assert abs(ch[0] - cs[0]) < 0.025, f"Shadow diverged: HDR {ch[0]:.4f} vs SDR {cs[0]:.4f}"
        assert abs(ch[1] - cs[1]) < 0.035, f"Midtone diverged: HDR {ch[1]:.4f} vs SDR {cs[1]:.4f}"
        assert abs(ch[2] - cs[2]) < 0.045, f"Upper-mid diverged: HDR {ch[2]:.4f} vs SDR {cs[2]:.4f}"
        assert abs(ch[3] - cs[3]) < 0.055, f"Skin/hi-mid diverged: HDR {ch[3]:.4f} vs SDR {cs[3]:.4f}"
        assert abs(ch[4] - cs[4]) < 0.065, f"Highlight diverged: HDR {ch[4]:.4f} vs SDR {cs[4]:.4f}"
        assert ch[4] <= ch[5] <= 0.9999, f"Highlights not smooth: {ch}"

    hdr_lin_out = run_film_pipeline_streaming(
        hdr_big,
        input_space="HDR",
        output_space="Linear",
        dither="Off",
        enable_grain=False,
        enable_halation_gate=True,
        enable_film_color=True,
    )
    assert hdr_lin_out.max().item() > 1.20, f"Linear HDR headroom lost: {hdr_lin_out.max().item():.4f}"


def test_reversal_velvia_no_neon_clipping_or_shadow_crush():
    """Reversal slide readout preserves shadow/highlight ramp and vibrant colors without neon clipping."""
    sh_img = torch.full((1, 16, 16, 3), 0.15, dtype=torch.float32)
    hi_img = torch.full((1, 16, 16, 3), 0.85, dtype=torch.float32)
    orange_img = torch.tensor([214.0 / 255.0, 126.0 / 255.0, 44.0 / 255.0], dtype=torch.float32).view(1, 1, 1, 3).expand(1, 16, 16, 3).contiguous()
    for stock_name in ("Fujichrome Velvia 50", "Kodak Ektachrome E100", "Fujichrome Provia 100F"):
        kw = dict(
            film_stock=stock_name,
            readout_mode="Scanner (Direct)",
            enable_grain=False,
            enable_halation_gate=False,
            enable_film_color=True,
            color_strength=1.0,
            dither="Off",
            backend="pytorch",
        )
        sh = float(run_film_pipeline_streaming(sh_img, **kw)[0, 8, 8, :].mean())
        hi = float(run_film_pipeline_streaming(hi_img, **kw)[0, 8, 8, :].mean())
        r_o, g_o, b_o = run_film_pipeline_streaming(orange_img, **kw)[0, 8, 8, :].tolist()
        assert sh >= 0.095, f"{stock_name} crushed 15% shadow: {sh:.4f}"
        assert hi <= 0.94, f"{stock_name} clipped 85% highlight: {hi:.4f}"
        assert r_o < 0.985 and g_o > 0.28 and b_o > 0.09, f"{stock_name} neon-clipped Orange: {[r_o, g_o, b_o]}"


def test_stock_grid_portrait_diversity():
    """Stock Grid stocks show unmistakable visual separation on a natural low-key portrait palette."""
    img = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
    img[:, :16, :16, :] = torch.tensor([0.22, 0.22, 0.17])
    img[:, :16, 16:, :] = torch.tensor([0.78, 0.62, 0.52])
    img[:, 16:, :16, :] = torch.tensor([0.38, 0.18, 0.12])
    img[:, 16:, 16:, :] = torch.tensor([0.05, 0.05, 0.05])

    color_stocks = (
        "Kodak Vision3 500T",
        "CineStill 800T (Remjet Off)",
        "Fujifilm Eterna 250D",
        "Kodak Portra 160",
        "Kodak Gold 200",
        "Fujifilm Pro 400H",
        "Fujifilm Superia 400",
        "Kodak Ektachrome E100",
        "Fujichrome Velvia 50",
    )
    outs = {}
    for s in color_stocks:
        outs[s] = run_film_pipeline_streaming(
            img,
            film_stock=s,
            readout_mode="Scanner (Direct)",
            enable_grain=False,
            enable_halation_gate=False,
            enable_film_color=True,
            color_strength=0.85,
            dither="Off",
            backend="pytorch",
        )

    pair_maes = []
    for i in range(len(color_stocks)):
        for j in range(i + 1, len(color_stocks)):
            a, b = color_stocks[i], color_stocks[j]
            pair_maes.append((outs[a] - outs[b]).abs().mean().item() * 255.0)
    mean_pair_mae = sum(pair_maes) / len(pair_maes)
    assert mean_pair_mae >= 4.5, f"Color stocks collapsed together on portrait: mean_pair_mae={mean_pair_mae:.2f}/255"

    base = outs["Kodak Vision3 500T"]
    for ref_stock, min_mae in (
        ("Kodak Gold 200", 5.5),
        ("Fujifilm Pro 400H", 6.5),
        ("CineStill 800T (Remjet Off)", 5.5),
        ("Fujifilm Eterna 250D", 6.0),
        ("Fujifilm Superia 400", 5.5),
        ("Kodak Ektachrome E100", 5.5),
        ("Fujichrome Velvia 50", 4.5),
    ):
        mae = (outs[ref_stock] - base).abs().mean().item() * 255.0
        assert mae >= min_mae, f"{ref_stock} too close to 500T on portrait: {mae:.2f}/255"

    bw_outs = {}
    for s in ("Kodak Tri-X 400 (B&W)", "Ilford HP5 Plus (B&W)", "Kodak 5222 Double-X (B&W)", "Ilford Delta 100 (B&W)"):
        o = run_film_pipeline_streaming(
            img,
            film_stock=s,
            readout_mode="Scanner (Direct)",
            enable_grain=False,
            enable_halation_gate=False,
            enable_film_color=True,
            color_strength=0.85,
            dither="Off",
            backend="pytorch",
        )
        assert (o[..., 0] - o[..., 1]).abs().max().item() < 1e-4
        assert (o[..., 1] - o[..., 2]).abs().max().item() < 1e-4
        bw_outs[s] = o

    assert (bw_outs["Kodak Tri-X 400 (B&W)"] - bw_outs["Ilford HP5 Plus (B&W)"]).abs().mean().item() * 255.0 >= 4.0
    assert (bw_outs["Kodak Tri-X 400 (B&W)"] - bw_outs["Kodak 5222 Double-X (B&W)"]).abs().mean().item() * 255.0 >= 4.0


def test_dehancer_grounded_stock_colorimetry_and_neutral_invariance():
    """6-sector Hue/Sat/Lum stays neutral-gray invariant, E100 keeps warm skin & plum bg, Clean stays exact identity."""
    grays = torch.linspace(0.05, 0.95, 16, dtype=torch.float32).view(1, 1, 16, 1).expand(1, 3, 16, 1).clone()
    for name, stock in FILM_STOCK_PRESETS.items():
        if stock.bw:
            continue
        out_gray = apply_stock_hue_response(grays, stock)
        assert (out_gray - grays).abs().max().item() < 1e-6, f"{name}: 6-sector hue shifted neutral grays"

    # Portrait swatches: olive background + Caucasian skin
    portrait_sw = torch.zeros((1, 16, 32, 3), dtype=torch.float32)
    portrait_sw[:, :, :16, :] = torch.tensor([0.22, 0.22, 0.17])
    portrait_sw[:, :, 16:, :] = torch.tensor([0.78, 0.62, 0.52])

    e100 = run_film_pipeline_streaming(
        portrait_sw,
        film_stock="Kodak Ektachrome E100",
        readout_mode="Scanner (Direct)",
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=True,
        color_strength=1.0,
        dither="Off",
        backend="pytorch",
    )
    bg_r, bg_g, bg_b = e100[0, 8, 8].tolist()
    sk_r, sk_g, sk_b = e100[0, 8, 24].tolist()
    assert sk_r - sk_b > 0.16, f"E100 skin too cool/pale: {[sk_r, sk_g, sk_b]}"
    assert bg_g <= bg_r + 0.015, f"E100 olive background shifted green: {[bg_r, bg_g, bg_b]}"

    # Distinct colorimetric signatures across key stock families
    swatches = {
        s: run_film_pipeline_streaming(
            portrait_sw,
            film_stock=s,
            readout_mode="Scanner (Direct)",
            enable_grain=False,
            enable_halation_gate=False,
            enable_film_color=True,
            color_strength=1.0,
            dither="Off",
            backend="pytorch",
        )
        for s in (
            "Kodak Vision3 500T",
            "Kodak Ektachrome E100",
            "Kodak Gold 200",
            "Fujifilm Pro 400H",
            "Fujichrome Velvia 50",
            "Ilford HP5 Plus (B&W)",
        )
    }
    assert (swatches["Kodak Ektachrome E100"] - swatches["Kodak Vision3 500T"]).abs().mean().item() * 255.0 >= 7.0
    assert (swatches["Fujichrome Velvia 50"] - swatches["Kodak Gold 200"]).abs().mean().item() * 255.0 >= 6.0
    assert (swatches["Ilford HP5 Plus (B&W)"][..., 0] - swatches["Ilford HP5 Plus (B&W)"][..., 2]).abs().max().item() < 1e-4

    # Clean (Grain Only) remains strict identity with grain & halation off
    clean = run_film_pipeline_streaming(
        portrait_sw,
        film_stock="Clean (Grain Only)",
        readout_mode="Scanner (Direct)",
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=True,
        color_strength=1.0,
        dither="Off",
        backend="pytorch",
    )
    assert (clean - portrait_sw).abs().max().item() < 1e-5


def test_print_media_deepen_shadows_vs_scanner_direct():
    """Optical print media crush negative base+fog into deeper shadows and higher contrast than flat Scanner (Direct)."""
    ramp = torch.zeros((1, 8, 24, 3), dtype=torch.float32)
    ramp[:, :, 0:8, :] = 0.06   # Deep shadow / sweater
    ramp[:, :, 8:16, :] = 0.22  # Dark background
    ramp[:, :, 16:24, :] = 0.78  # Upper midtone highlight

    pairs = (
        ("Kodak Ultramax 400", "Kodak Endura Paper (RA-4)"),
        ("Fujifilm Eterna 500T", "Fuji 3513 Print"),
        ("Kodak Vision3 500T", "Kodak 2383 Print"),
    )
    for stock_name, print_mode in pairs:
        for cs in (0.85, 1.0):
            base = run_film_pipeline_streaming(
                ramp,
                film_stock=stock_name,
                readout_mode="Scanner (Direct)",
                enable_grain=False,
                enable_halation_gate=False,
                enable_film_color=True,
                color_strength=cs,
                dither="Off",
                backend="pytorch",
            )
            printed = run_film_pipeline_streaming(
                ramp,
                film_stock=stock_name,
                readout_mode=print_mode,
                enable_grain=False,
                enable_halation_gate=False,
                enable_film_color=True,
                color_strength=cs,
                dither="Off",
                backend="pytorch",
            )
            sh_base = base[:, :, 2:6, :].mean().item()
            sh_print = printed[:, :, 2:6, :].mean().item()
            bg_base = base[:, :, 10:14, :].mean().item()
            bg_print = printed[:, :, 10:14, :].mean().item()
            hi_print = printed[:, :, 18:22, :].mean().item()
            hi_base = base[:, :, 18:22, :].mean().item()
            assert sh_print < sh_base - 0.012, f"{stock_name}+{print_mode} (cs={cs}): shadow {sh_print:.3f} not deeper than {sh_base:.3f}"
            assert bg_print < bg_base - 0.018, f"{stock_name}+{print_mode} (cs={cs}): dark bg {bg_print:.3f} not deeper than {bg_base:.3f}"
            assert (hi_print - sh_print) > (hi_base - sh_base), f"{stock_name}+{print_mode} (cs={cs}): print did not increase contrast"


def test_print_media_preserve_bw_achromaticity():
    """B&W negatives printed onto color print stocks/papers stay strictly monochrome."""
    img = torch.linspace(0.05, 0.95, 12, dtype=torch.float32).view(1, 1, 12, 1).expand(1, 8, 12, 3).contiguous()
    for pm in ("Fuji 3513 Print", "Kodak 2383 Print", "Kodak Endura Paper (RA-4)"):
        out = run_film_pipeline_streaming(
            img,
            film_stock="Kodak Tri-X 400 (B&W)",
            readout_mode=pm,
            enable_grain=False,
            enable_halation_gate=False,
            enable_film_color=True,
            color_strength=1.0,
            dither="Off",
            backend="pytorch",
        )
        spread = (out.amax(dim=-1) - out.amin(dim=-1)).max().item()
        assert spread < 1e-4, f"{pm} introduced color cast on B&W print: spread={spread:.6f}"


def test_print_media_hdr_headroom_monotonic():
    """Output in Linear preserves strictly monotonic >1.0 HDR highlight headroom for all print media."""
    hdr = torch.tensor([0.5, 1.5, 3.2, 6.0], dtype=torch.float32).view(1, 1, 4, 1).expand(1, 4, 4, 3).contiguous()
    for pm in ("Fuji 3513 Print", "Kodak 2383 Print", "Kodak Endura Paper (RA-4)"):
        out = run_film_pipeline_streaming(
            hdr,
            film_stock="Kodak Vision3 500T",
            readout_mode=pm,
            input_space="Linear",
            output_space="Linear",
            enable_grain=False,
            enable_halation_gate=False,
            enable_film_color=True,
            color_strength=1.0,
            dither="Off",
            backend="pytorch",
        )
        vals = [out[0, 2, i, :].mean().item() for i in range(4)]
        assert 1.0 < vals[1] < vals[2] < vals[3], f"{pm} HDR headroom not monotonic >1.0: {vals}"


def test_js_stock_grain_presets_match_python_presets():
    """JS STOCK_GRAIN_PRESETS in web/filmlab/constants.js must match Python BUILTIN_FILM_STOCK_PRESETS defaults."""
    import re
    from pathlib import Path
    from film_lab.presets import BUILTIN_FILM_STOCK_PRESETS

    js_path = Path(__file__).resolve().parent.parent / "web" / "filmlab" / "constants.js"
    js_text = js_path.read_text(encoding="utf-8")
    m = re.search(r"export const STOCK_GRAIN_PRESETS = \{(.*?)\n\};", js_text, re.S)
    assert m is not None, "STOCK_GRAIN_PRESETS block not found in constants.js"
    js_grain = {}
    for line in m.group(1).splitlines():
        mm = re.search(
            r'"([^"]+)":\s*\{\s*grain_radius:\s*([\d.]+),\s*grain_strength:\s*([\d.]+),\s*grain_dev:\s*([\d.]+)\s*\}',
            line,
        )
        if mm:
            js_grain[mm.group(1)] = (float(mm.group(2)), float(mm.group(3)), float(mm.group(4)))

    assert set(js_grain.keys()) == set(BUILTIN_FILM_STOCK_PRESETS.keys())
    for name, st in BUILTIN_FILM_STOCK_PRESETS.items():
        jr, js_s, jd = js_grain[name]
        assert abs(jr - st.default_radius) < 1e-6, f"{name} grain_radius mismatch"
        assert abs(js_s - st.default_strength) < 1e-6, f"{name} grain_strength mismatch"
        assert abs(jd - st.default_dev) < 1e-6, f"{name} grain_dev mismatch"


def test_match_stock_grain_uses_stock_iso_defaults():
    """match_stock_grain=True automatically applies each film stock's calibrated ISO grain parameters."""
    from film_lab.presets import get_stock_grain_defaults

    patch = torch.full((1, 80, 80, 3), 0.50, dtype=torch.float32)
    common = dict(
        enable_grain=True,
        enable_lens_optics=False,
        enable_halation_gate=False,
        enable_film_color=True,
        film_format="Custom (Pixels)",
        quality="fast",
        dither="Off",
        seed=77,
        backend="pytorch",
    )
    velvia = run_film_pipeline_streaming(patch, film_stock="Fujichrome Velvia 50", match_stock_grain=True, **common)
    cs800t = run_film_pipeline_streaming(patch, film_stock="CineStill 800T (Remjet Off)", match_stock_grain=True, **common)
    cr, cs, cd = get_stock_grain_defaults("CineStill 800T (Remjet Off)")
    cs_explicit = run_film_pipeline_streaming(
        patch,
        film_stock="CineStill 800T (Remjet Off)",
        match_stock_grain=False,
        grain_radius=cr,
        grain_strength=cs,
        grain_dev=cd,
        **common,
    )
    assert (cs800t - cs_explicit).abs().max().item() < 1e-6

    def _spatial_luma_std(t: torch.Tensor) -> float:
        y = 0.2126 * t[:, 8:-8, 8:-8, 0] + 0.7152 * t[:, 8:-8, 8:-8, 1] + 0.0722 * t[:, 8:-8, 8:-8, 2]
        return float(y.std().item())

    assert _spatial_luma_std(cs800t) > _spatial_luma_std(velvia) * 3.0


def test_stock_halation_physics_single_source_of_truth():
    """Derived halation properties reflect physical remjet_transmission and base thickness monotonically."""
    velvia = FILM_STOCK_PRESETS["Fujichrome Velvia 50"]
    v500t = FILM_STOCK_PRESETS["Kodak Vision3 500T"]
    p160 = FILM_STOCK_PRESETS["Kodak Portra 160"]
    p400 = FILM_STOCK_PRESETS["Kodak Portra 400"]
    p800 = FILM_STOCK_PRESETS["Kodak Portra 800"]
    cs800t = FILM_STOCK_PRESETS["CineStill 800T (Remjet Off)"]
    clean = FILM_STOCK_PRESETS["Clean (Grain Only)"]

    assert abs(clean.remjet_transmission - 0.26) < 1e-6
    assert velvia.halation_strength < v500t.halation_strength < p400.halation_strength < cs800t.halation_strength
    assert p160.halation_strength < p400.halation_strength < p800.halation_strength
    assert velvia.halation_radius < v500t.halation_radius < cs800t.halation_radius
