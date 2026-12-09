"""Physical, colorimetric, optical, and UI-schema verification for NewsonGrain v3 flagship."""

from __future__ import annotations

import importlib
import sys

import pytest
import torch

from newson_grain.color_srgb import INPUT_COLOR_SPACES, from_linear, to_linear
from newson_grain.dispatch import run_film_pipeline_streaming
from newson_grain.optics import apply_halation_and_bloom, apply_lens_diffusion, apply_lens_vignette
from newson_grain.presets import FILM_STOCK_PRESETS
from newson_grain.spectral import ILLUMINANT_FILTERS, READOUT_MODES
from nodes import NewsonFilmEmulation
from tests.test_v3_dual_media import _install_comfy_api_stub


def test_wide_gamut_camera_matrices_and_red_log3g10():
    """Wide-gamut camera profiles invert cleanly on colored RGBs and apply real gamut matrices."""
    gen = torch.Generator().manual_seed(303)
    rgb = torch.rand((1, 3, 16, 16), generator=gen, dtype=torch.float32) * 0.7 + 0.08
    for space in INPUT_COLOR_SPACES:
        lin = rgb if space not in ("sRGB", "Rec.709") else rgb.clamp(0.0, 1.0)
        enc = from_linear(lin, space)
        dec = to_linear(enc, space)
        tol = 5e-4 if space == "Rec.709" else 5e-5
        assert (dec - lin).abs().max().item() < tol, f"{space} colored roundtrip failed"

    # Saturated AP1 primary (ACEScg) must convert differently from sRGB/Linear Rec.709
    sat_red = torch.tensor([0.9, 0.05, 0.05], dtype=torch.float32).view(1, 3, 1, 1)
    lin_ap1 = to_linear(sat_red, "ACEScg")
    lin_709 = to_linear(sat_red, "Linear")
    assert (lin_ap1 - lin_709).abs().max().item() > 0.15


def test_illuminant_and_wratten_85b_spectral_behavior():
    """Tungsten 500T shoots cool in Daylight 5500K and warms back with Wratten 85B filter."""
    gray = torch.full((1, 24, 24, 3), 0.5, dtype=torch.float32)
    common = dict(
        film_stock="Kodak Vision3 500T",
        readout_mode="Scanner (Direct)",
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=True,
        color_strength=1.0,
        dither="Off",
        backend="pytorch",
    )
    out_auto = run_film_pipeline_streaming(gray, illuminant_filter="Auto (Stock Balanced)", **common)
    out_day = run_film_pipeline_streaming(gray, illuminant_filter="Daylight 5500K", **common)
    out_85b = run_film_pipeline_streaming(gray, illuminant_filter="Daylight + 85B Filter", **common)

    # Neutral gray stays neutral in Auto
    rgb_auto = out_auto[0, 12, 12]
    assert (rgb_auto.max() - rgb_auto.min()).item() < 0.025

    # Daylight on 3200K tungsten shifts strongly blue/cool (B - R grows)
    br_auto = (rgb_auto[2] - rgb_auto[0]).item()
    br_day = (out_day[0, 12, 12, 2] - out_day[0, 12, 12, 0]).item()
    br_85b = (out_85b[0, 12, 12, 2] - out_85b[0, 12, 12, 0]).item()
    assert br_day > br_auto + 0.08
    # 85B optical conversion pulls color balance significantly back toward neutral vs unfiltered Daylight
    assert br_85b < br_day - 0.08


def test_photochemical_lab_push_pull_printer_lights_and_bleach_bypass():
    """Verify Push/Pull contrast+grain growth, Printer Lights color balance, and Bleach Bypass ENR."""
    ramp = torch.zeros((1, 48, 80, 3), dtype=torch.float32)
    ramp[:, :, 0:16, :] = 0.15
    ramp[:, :, 16:32, :] = 0.72
    ramp[:, :, 32:48, 0] = 0.85  # Red swatch
    ramp[:, :, 32:48, 1] = 0.25
    ramp[:, :, 32:48, 2] = 0.20
    ramp[:, :, 48:80, :] = 0.45  # Midtone gray patch for grain std

    base_kw = dict(
        film_stock="Kodak Vision3 500T",
        readout_mode="Kodak 2383 Print",
        film_format="Custom (Pixels)",
        enable_halation_gate=False,
        enable_film_color=True,
        enable_grain=True,
        grain_radius=0.18,
        grain_strength=0.65,
        print_grain_strength=0.0,
        quality="fast",
        color_strength=1.0,
        dither="Off",
        seed=42,
        backend="pytorch",
    )
    out_norm = run_film_pipeline_streaming(ramp, push_pull=0.0, bleach_bypass=0.0, **base_kw)
    out_push = run_film_pipeline_streaming(ramp, push_pull=1.5, bleach_bypass=0.0, **base_kw)
    out_bb = run_film_pipeline_streaming(ramp, push_pull=0.0, bleach_bypass=0.85, **base_kw)
    out_pred = run_film_pipeline_streaming(ramp, push_pull=0.0, printer_red=8.0, **base_kw)

    # 1. Push +1.5 steepens contrast AND enlarges midtone grain std
    c_norm = (out_norm[:, :, 18:30, :].mean() - out_norm[:, :, 2:14, :].mean()).item()
    c_push = (out_push[:, :, 18:30, :].mean() - out_push[:, :, 2:14, :].mean()).item()
    assert c_push > c_norm + 0.04
    std_norm = out_norm[:, :, 50:78, :].std().item()
    std_push = out_push[:, :, 50:78, :].std().item()
    assert std_push > std_norm * 1.10

    # 2. Bleach bypass raises contrast while desaturating red swatch
    c_bb = (out_bb[:, :, 18:30, :].mean() - out_bb[:, :, 2:14, :].mean()).item()
    chroma_norm = (out_norm[:, :, 34:46, 0] - out_norm[:, :, 34:46, 2]).mean().item()
    chroma_bb = (out_bb[:, :, 34:46, 0] - out_bb[:, :, 34:46, 2]).mean().item()
    assert c_bb > c_norm + 0.02
    assert chroma_bb < chroma_norm - 0.05

    # 3. Red Printer Light shifts midtones warmer/redder
    rb_norm = (out_norm[:, :, 18:30, 0] - out_norm[:, :, 18:30, 2]).mean().item()
    rb_pred = (out_pred[:, :, 18:30, 0] - out_pred[:, :, 18:30, 2]).mean().item()
    assert rb_pred > rb_norm + 0.08


def test_fresnel_multilayer_halation_diffusion_vignette_and_print_grain():
    """Verify spectral core-to-fringe halation shift, Pro-Mist, cos^4 vignette, and two-stage print grain."""
    # Intense specular dot -> inner ring hotter (higher G/R) than outer crimson fringe
    spot = torch.zeros((1, 3, 96, 96), dtype=torch.float32)
    spot[:, :, 44:52, 44:52] = 6.0
    hal = apply_halation_and_bloom(
        spot,
        halation_strength=0.75,
        halation_radius=24.0,
        halation_threshold=0.0,
        halation_aura=0.35,
    )
    inner_r = hal[0, 0, 42, 48].item()
    inner_g = hal[0, 1, 42, 48].item()
    outer_r = hal[0, 0, 28, 48].item()
    outer_g = hal[0, 1, 28, 48].item()
    assert outer_r > 0.01
    assert (inner_g / max(inner_r, 1e-6)) > (outer_g / max(outer_r, 1e-6))

    # cos^4 optical vignette darkens corners relative to center
    flat = torch.ones((1, 3, 64, 64), dtype=torch.float32) * 0.5
    vig = apply_lens_vignette(flat, strength=1.2)
    assert vig[0, 0, 32, 32].item() > vig[0, 0, 2, 2].item() + 0.12

    # Pro-Mist spreads bright source highlight glow
    mist = apply_lens_diffusion(spot, strength=0.8, filter_type="Black Pro-Mist", res_scale=1.0)
    assert mist[0, 1, 28, 48].item() > 0.01

    # Two-stage print grain adds secondary variance over single negative grain
    patch = torch.full((1, 64, 64, 3), 0.45, dtype=torch.float32)
    common_pg = dict(
        film_stock="Kodak Portra 400",
        readout_mode="Kodak Endura Paper (RA-4)",
        film_format="Custom (Pixels)",
        enable_halation_gate=False,
        enable_film_color=True,
        enable_grain=True,
        grain_radius=0.20,
        grain_strength=0.65,
        quality="fast",
        dither="Off",
        seed=55,
        backend="pytorch",
    )
    out_single = run_film_pipeline_streaming(patch, print_grain_strength=0.0, **common_pg)
    out_two = run_film_pipeline_streaming(patch, print_grain_strength=0.9, **common_pg)
    assert out_two.std().item() > out_single.std().item()


def test_celluloid_video_chunking_equivalence():
    """Film Breath, Film Damage, Gate Weave, and Gate Overscan remain bit-identical across chunk sizes."""
    gen = torch.Generator().manual_seed(909)
    video = torch.rand((6, 48, 64, 3), generator=gen, dtype=torch.float32)
    kw = dict(
        film_stock="Kodak Gold 200",
        readout_mode="Scanner (Frontier SP-3000)",
        film_format="Super 8",
        quality="draft",
        grain_strength=0.6,
        film_breath=0.8,
        film_damage=0.9,
        gate_weave=0.7,
        gate_overscan=0.5,
        dither="Off",
        seed=888,
        backend="pytorch",
    )
    out_c2 = run_film_pipeline_streaming(video, chunk_size=2, **kw)
    out_c6 = run_film_pipeline_streaming(video, chunk_size=6, **kw)
    assert (out_c2 - out_c6).abs().max().item() < 1e-5
    # Verify Gate Overscan actually masks outer corner to 0
    assert out_c6[0, 0, 0, :].max().item() < 0.01


def test_all_18_stocks_and_collapsed_advanced_schema(monkeypatch: pytest.MonkeyPatch):
    """Ensure all 18 stocks are valid and V3/V1 schemas expose a clean collapsed core + advanced=True secondary tier."""
    assert len(FILM_STOCK_PRESETS) == 18
    assert len(READOUT_MODES) == 7
    assert len(ILLUMINANT_FILTERS) == 5

    # Check V1 schema
    v1_req = NewsonFilmEmulation.INPUT_TYPES()["required"]
    v1_primary = [k for k, v in v1_req.items() if not (v[1] if len(v) > 1 else {}).get("advanced", False)]
    v1_adv = [k for k, v in v1_req.items() if (v[1] if len(v) > 1 else {}).get("advanced", False)]
    assert 16 <= len(v1_primary) <= 24
    assert len(v1_adv) >= 20

    # Check V3 schema
    _install_comfy_api_stub(monkeypatch)
    sys.modules.pop("nodes.v3_nodes", None)
    v3_mod = importlib.import_module("nodes.v3_nodes")
    try:
        schema = v3_mod.V3_NODES[0].define_schema()
        v3_adv = [inp["id"] for inp in schema.inputs if inp.get("advanced", False)]
        v3_primary = [inp["id"] for inp in schema.inputs if not inp.get("advanced", False)]
        assert "exposure_ev" in v3_primary
        assert "push_pull" in v3_primary
        assert "bleach_bypass" in v3_primary
        assert "diffusion_strength" in v3_primary
        assert "film_damage" in v3_primary
        assert "printer_red" in v3_adv
        assert "illuminant_filter" in v3_adv
        assert "gate_overscan" in v3_adv
        assert "print_grain_strength" in v3_adv
    finally:
        sys.modules.pop("nodes.v3_nodes", None)


def test_dye_cloud_grain_is_clumped_and_not_digital_chroma_confetti():
    """Ensure default studio grain yields organic clumped luma + diffused chroma clouds (not 1px RGB confetti)."""
    dark_bg = torch.full((1, 128, 128, 3), 0.05, dtype=torch.float32)
    dim_skin = torch.tensor([0.38, 0.35, 0.33], dtype=torch.float32).view(1, 1, 1, 3).expand(1, 128, 128, 3).contiguous()

    def _stats(patch: torch.Tensor):
        out = run_film_pipeline_streaming(patch, reference_frame_width=1024, backend="pytorch", seed=42)
        r, g, b = out[0, ..., 0], out[0, ..., 1], out[0, ..., 2]
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        yc = y - y.mean()
        rg = (r - g) - (r - g).mean()
        y_std = yc.std().item()
        rg_std = rg.std().item()
        lag1_y = (yc[:, :-1] * yc[:, 1:]).mean().item() / max(yc.var().item(), 1e-12)
        lag1_c = (rg[:, :-1] * rg[:, 1:]).mean().item() / max(rg.var().item(), 1e-12)
        return y_std, rg_std, rg_std / max(y_std, 1e-8), lag1_y, lag1_c

    y_s_bg, rg_s_bg, c2l_bg, ly_bg, _ = _stats(dark_bg)
    y_s_sk, rg_s_sk, c2l_sk, ly_sk, lc_sk = _stats(dim_skin)

    # Low-light skin: visible organic grain, restrained diffused dye chroma, clumped autocorrelation
    assert y_s_sk > 0.012
    assert c2l_sk < 0.38, f"Too much digital chromatic noise on skin: chroma/luma={c2l_sk:.2f}"
    assert ly_sk > 0.35, f"Luma grain lacks spatial clumping: lag1={ly_sk:.3f}"
    assert lc_sk > 0.65, f"Dye chroma clouds lack lateral diffusion: lag1_chroma={lc_sk:.3f}"

    # Deep shadow background: < 0.4 of one 8-bit code value, no rainbow noise, positive clumping
    assert rg_s_bg < 0.0015, f"Chromatic shadow speckles too high: rg_std={rg_s_bg:.4f}"
    assert c2l_bg < 0.45, f"Too much chromatic shadow confetti: chroma/luma={c2l_bg:.2f}"
    assert ly_bg > 0.25, f"Shadow grain degenerated to white noise: lag1={ly_bg:.3f}"
