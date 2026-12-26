"""Comprehensive slider/parameter audit tests for FilmLabEmulation & preview API."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from film_lab.dispatch import render_stochastic_grain, run_film_pipeline_streaming
from film_lab.optics import apply_pre_mtf
from film_lab.preview_api import render_preview_tensor
from nodes.studio_node import FilmLabEmulation

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_js_param_specs() -> dict:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node not installed")
    script = (
        "import('./web/filmlab/constants.js')"
        ".then(m => console.log(JSON.stringify({PARAM_SPECS: m.PARAM_SPECS, DEFAULT_PARAMS: m.DEFAULT_PARAMS})))"
    )
    res = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"node failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    return json.loads(res.stdout)


def test_js_param_specs_exact_parity_with_python_schema():
    """PARAM_SPECS in constants.js must match FilmLabEmulation.INPUT_TYPES required specs 1-to-1."""
    data = _load_js_param_specs()
    js_specs = data.get("PARAM_SPECS")
    assert isinstance(js_specs, dict) and js_specs, "PARAM_SPECS missing from constants.js"

    req = FilmLabEmulation.INPUT_TYPES()["required"]
    py_keys = {k for k in req.keys() if k != "images"}
    js_keys = set(js_specs.keys())
    assert js_keys == py_keys, (
        f"PARAM_SPECS mismatch. Missing: {sorted(py_keys - js_keys)}, Extra: {sorted(js_keys - py_keys)}"
    )

    for name in sorted(py_keys):
        spec_def = req[name]
        py_type = spec_def[0]
        py_meta = spec_def[1] if len(spec_def) > 1 and isinstance(spec_def[1], dict) else {}
        js = js_specs[name]

        assert js["default"] == py_meta["default"], (
            f"{name}: default mismatch js={js['default']!r} py={py_meta['default']!r}"
        )
        if isinstance(py_type, list):
            assert list(js["options"]) == py_type, (
                f"{name}: options mismatch js={js['options']!r} py={py_type!r}"
            )
        elif py_type in ("FLOAT", "INT"):
            assert float(js["min"]) == pytest.approx(float(py_meta["min"])), f"{name}: min mismatch"
            assert float(js["max"]) == pytest.approx(float(py_meta["max"])), f"{name}: max mismatch"
            if "step" in py_meta:
                assert float(js["step"]) == pytest.approx(float(py_meta["step"])), f"{name}: step mismatch"
            elif py_type == "INT":
                assert float(js["step"]) == pytest.approx(1.0), f"{name}: INT step must be 1"
        elif py_type == "BOOLEAN":
            assert js["kind"] == "bool", f"{name}: expected kind='bool', got {js['kind']!r}"


def test_preview_honors_explicit_dither_and_defaults_off_when_omitted():
    """render_preview_tensor honors explicit dither='8-bit' vs 'Off', and defaults to Off when omitted."""
    img = torch.linspace(0.15, 0.85, 64, dtype=torch.float32).view(1, 1, 64, 1).expand(1, 48, 64, 3).contiguous()
    base_p = {
        "enable_grain": False,
        "enable_lens_optics": False,
        "enable_halation_gate": False,
        "enable_film_color": True,
        "film_stock": "Kodak Vision3 500T",
        "backend": "pytorch",
    }
    out_off, _, _ = render_preview_tensor(img, "FilmLabEmulation", {**base_p, "dither": "Off"}, mode="fit", max_fit_size=64)
    out_8, _, _ = render_preview_tensor(img, "FilmLabEmulation", {**base_p, "dither": "8-bit"}, mode="fit", max_fit_size=64)
    out_omitted, _, _ = render_preview_tensor(img, "FilmLabEmulation", base_p, mode="fit", max_fit_size=64)

    assert (out_8 - out_off).abs().max().item() > 1e-3, "Explicit dither='8-bit' must affect preview output"
    assert (out_omitted - out_off).abs().max().item() < 1e-6, "Omitted dither must stay deterministic Off"


def test_preview_crop_honors_high_and_ultra_quality():
    """1:1 Crop preview must NOT cap quality='high' or 'ultra' down to 'balanced'."""
    img = torch.full((1, 64, 64, 3), 0.45, dtype=torch.float32)
    base_p = {
        "enable_grain": True,
        "enable_lens_optics": False,
        "enable_halation_gate": False,
        "enable_film_color": False,
        "film_format": "Custom (Pixels)",
        "grain_mode": "luminance",
        "grain_radius": 0.42,
        "grain_dev": 0.20,
        "sigma_filter": 0.45,
        "grain_strength": 1.0,
        "seed": 42,
        "backend": "pytorch",
    }
    out_bal, _, _ = render_preview_tensor(img, "FilmLabEmulation", {**base_p, "quality": "balanced"}, mode="crop", crop_size=64)
    out_high, _, _ = render_preview_tensor(img, "FilmLabEmulation", {**base_p, "quality": "high"}, mode="crop", crop_size=64)
    out_ultra, _, _ = render_preview_tensor(img, "FilmLabEmulation", {**base_p, "quality": "ultra"}, mode="crop", crop_size=64)

    assert (out_high - out_bal).abs().max().item() > 1e-3, "crop preview capped quality='high' to balanced"
    assert (out_ultra - out_high).abs().max().item() > 1e-3, "crop preview capped quality='ultra' to high"


def test_preview_motion_frame_stepper_and_temporal_seed():
    """preview_motion=True & preview_frame expose gate_weave, film_breath, and temporal_seed in preview."""
    torch.manual_seed(17)
    img = torch.rand((1, 64, 64, 3), dtype=torch.float32) * 0.6 + 0.15
    img[:, 16:48, 16:48, :] = 0.85

    p_weave = {
        "film_format": "Custom (Pixels)",
        "enable_grain": False,
        "enable_lens_optics": False,
        "enable_halation_gate": True,
        "enable_film_color": False,
        "gate_weave": 2.5,
        "film_breath": 0.0,
        "halation_strength": 0.0,
        "bloom_strength": 0.0,
        "turbidity_strength": 0.0,
        "scanner_acutance": 0.0,
        "seed": 123,
        "backend": "pytorch",
    }
    w_static, _, _ = render_preview_tensor(img, "FilmLabEmulation", p_weave, mode="fit", max_fit_size=64)
    w_f0, _, _ = render_preview_tensor(img, "FilmLabEmulation", p_weave, mode="fit", max_fit_size=64, preview_motion=True, preview_frame=0)
    w_f2, _, _ = render_preview_tensor(img, "FilmLabEmulation", p_weave, mode="fit", max_fit_size=64, preview_motion=True, preview_frame=2)
    assert (w_f2 - w_f0).abs().max().item() > 0.01, "preview_motion failed to activate gate_weave"
    assert (w_f0 - w_static).abs().max().item() > 0.01 or (w_f2 - w_static).abs().max().item() > 0.01

    p_breath = {**p_weave, "gate_weave": 0.0, "film_breath": 1.8}
    b_f0, _, _ = render_preview_tensor(img, "FilmLabEmulation", p_breath, mode="fit", max_fit_size=64, preview_motion=True, preview_frame=0)
    b_f5, _, _ = render_preview_tensor(img, "FilmLabEmulation", p_breath, mode="fit", max_fit_size=64, preview_motion=True, preview_frame=5)
    assert (b_f5 - b_f0).abs().max().item() > 0.005, "preview_motion failed to activate film_breath"

    p_grain = {
        "enable_grain": True,
        "enable_lens_optics": False,
        "enable_halation_gate": False,
        "enable_film_color": False,
        "film_format": "Custom (Pixels)",
        "grain_mode": "luminance",
        "grain_radius": 0.25,
        "grain_strength": 0.85,
        "quality": "fast",
        "seed": 42,
        "backend": "pytorch",
    }
    g_pf0, _, _ = render_preview_tensor(img, "FilmLabEmulation", {**p_grain, "temporal_seed": "per_frame"}, mode="fit", max_fit_size=64, preview_motion=True, preview_frame=0)
    g_pf2, _, _ = render_preview_tensor(img, "FilmLabEmulation", {**p_grain, "temporal_seed": "per_frame"}, mode="fit", max_fit_size=64, preview_motion=True, preview_frame=2)
    g_fx0, _, _ = render_preview_tensor(img, "FilmLabEmulation", {**p_grain, "temporal_seed": "fixed"}, mode="fit", max_fit_size=64, preview_motion=True, preview_frame=0)
    g_fx2, _, _ = render_preview_tensor(img, "FilmLabEmulation", {**p_grain, "temporal_seed": "fixed"}, mode="fit", max_fit_size=64, preview_motion=True, preview_frame=2)

    assert (g_pf2 - g_pf0).abs().max().item() > 0.02, "per_frame temporal_seed must vary across preview frames"
    assert (g_fx2 - g_fx0).abs().max().item() < 1e-6, "fixed temporal_seed must stay identical across preview frames"


def test_preview_raw_output_signal_toggle():
    """raw_output_signal=True outputs raw encoded signal (e.g. ARRI LogC3) distinct from display sRGB."""
    img = torch.linspace(0.05, 0.90, 48, dtype=torch.float32).view(1, 1, 48, 1).expand(1, 24, 48, 3).contiguous()
    p = {
        "input_space": "sRGB",
        "output_space": "ARRI LogC3",
        "enable_grain": False,
        "enable_lens_optics": False,
        "enable_halation_gate": False,
        "enable_film_color": True,
        "film_stock": "Kodak Vision3 500T",
        "dither": "Off",
        "backend": "pytorch",
    }
    disp, _, _ = render_preview_tensor(img, "FilmLabEmulation", p, mode="fit", max_fit_size=64, raw_output_signal=False)
    raw, _, _ = render_preview_tensor(img, "FilmLabEmulation", p, mode="fit", max_fit_size=64, raw_output_signal=True)
    assert (raw - disp).abs().mean().item() > 0.05, "raw_output_signal=True must show encoded LogC3 signal"


def test_constant_planes_aligns_rgb_dye_clouds():
    """constant_planes=True in dye_clouds mode must align R/G/B grain planes (Pearson r > 0.92)."""
    base = torch.full((1, 3, 96, 96), 0.45, dtype=torch.float32)
    kw = dict(
        grain_radius=0.28,
        grain_dev=0.20,
        sigma_filter=0.50,
        quality="balanced",
        grain_mode="dye_clouds",
        grain_strength=1.0,
        color_correlation=0.0,
        dye_channel_mult=(1.02, 0.85, 1.28),
        film_format="Custom (Pixels)",
        seed=12345,
        backend="pytorch",
    )

    def _mean_pair_corr(t: torch.Tensor) -> float:
        d = t[0] - 0.45
        flat = d.reshape(3, -1)
        flat = flat - flat.mean(dim=1, keepdim=True)
        norms = flat.norm(dim=1).clamp(min=1e-8)
        unit = flat / norms.unsqueeze(1)
        c_rg = float((unit[0] * unit[1]).sum().item())
        c_rb = float((unit[0] * unit[2]).sum().item())
        c_gb = float((unit[1] * unit[2]).sum().item())
        return (c_rg + c_rb + c_gb) / 3.0

    out_indep = render_stochastic_grain(base, constant_planes=False, **kw)
    out_const = render_stochastic_grain(base, constant_planes=True, **kw)
    r_indep = _mean_pair_corr(out_indep)
    r_const = _mean_pair_corr(out_const)

    assert r_const > 0.92, f"constant_planes=True dye_clouds correlation too low: r={r_const:.3f}"
    assert r_const > r_indep + 0.15, f"Expected aligned > unaligned corr: const={r_const:.3f} vs indep={r_indep:.3f}"


def test_apply_pre_mtf_subpixel_no_dead_zone():
    """Sub-pixel pre_mtf_blur=0.22 must visibly soften a 1px Nyquist grating while keeping flat/zero exact."""
    cols = (torch.arange(64) % 2).to(dtype=torch.float32).view(1, 1, 1, 64)
    grating = (0.2 + 0.6 * cols).expand(1, 3, 48, 64).clone()
    flat = torch.full((1, 3, 32, 32), 0.42, dtype=torch.float32)

    assert (apply_pre_mtf(grating, 0.0) - grating).abs().max().item() < 1e-6
    assert (apply_pre_mtf(flat, 0.22) - flat).abs().max().item() < 1e-6

    soft = apply_pre_mtf(grating, 0.22)
    assert (soft - grating).abs().max().item() > 0.01, "pre_mtf_blur=0.22 collapsed to identity dead zone"
    soft_35 = apply_pre_mtf(grating, 0.35)
    assert (soft_35 - grating).abs().max().item() > 0.05, "pre_mtf_blur=0.35 should visibly soften grating"


def test_clean_grain_only_supports_manual_color_and_lab_overrides():
    """Clean (Grain Only) stays strict identity at defaults, yet honors manual grading/lab overrides."""
    torch.manual_seed(11)
    img = torch.zeros((1, 48, 64, 3), dtype=torch.float32)
    img[:, :, 0:16, :] = 0.08
    img[:, :, 16:32, :] = 0.45
    img[:, :, 32:48, :] = 0.82
    img[:, :, 48:64, 0] = 0.78
    img[:, :, 48:64, 1] = 0.22
    img[:, :, 48:64, 2] = 0.18

    base_kw = dict(
        film_stock="Clean (Grain Only)",
        readout_mode="Scanner (Direct)",
        enable_grain=False,
        enable_lens_optics=False,
        enable_halation_gate=False,
        enable_film_color=True,
        color_strength=1.0,
        dither="Off",
        backend="pytorch",
    )
    out_id = run_film_pipeline_streaming(img, **base_kw)
    assert (out_id - img).abs().max().item() < 1e-5, "Clean (Grain Only) default must remain strict identity"

    overrides = {
        "warmth": 0.6,
        "subtractive_sat_offset": 0.4,
        "shadow_toe_offset": 0.3,
        "black_lift_offset": 0.03,
        "push_pull": 1.5,
        "bleach_bypass": 0.7,
        "pre_flash": 0.08,
        "printer_red": 6.0,
        "printer_green": 6.0,
        "printer_blue": 6.0,
        "readout_mode": "Kodak 2383 Print",
        "illuminant_filter": "Tungsten 3200K",
    }
    for k, val in overrides.items():
        out_ov = run_film_pipeline_streaming(img, **{**base_kw, k: val})
        diff = (out_ov - out_id).abs().max().item()
        assert diff > 0.015, f"Clean (Grain Only) override {k}={val!r} had negligible effect (max_diff={diff:.5f})"

    # Negative shadow_toe_offset must stay strictly bounded, finite, and monotonic (no div-by-1e-5 blowout).
    ramp = torch.linspace(0.0, 1.0, 64, dtype=torch.float32).view(1, 1, 64, 1).expand(1, 8, 64, 3).contiguous()
    out_neg_toe = run_film_pipeline_streaming(ramp, **{**base_kw, "shadow_toe_offset": -0.3})
    assert torch.isfinite(out_neg_toe).all(), "Negative shadow_toe_offset produced non-finite values"
    assert float(out_neg_toe.max().item()) <= 1.0001, f"Negative shadow_toe_offset blew out: max={out_neg_toe.max().item()}"
    diffs = out_neg_toe[0, 0, 1:, 0] - out_neg_toe[0, 0, :-1, 0]
    assert bool((diffs >= -1e-6).all().item()), "Negative shadow_toe_offset curve is not monotonic"


def test_bw_stock_warmth_split_tone_and_neutral_at_zero():
    """B&W stocks remain strictly achromatic at warmth=0.0, and warm/cool cleanly when warmth != 0.0."""
    ramp = torch.linspace(0.0, 0.9, 32, dtype=torch.float32).view(1, 1, 32, 1).expand(1, 16, 32, 3).contiguous()
    kw = dict(
        film_stock="Kodak Tri-X 400 (B&W)",
        readout_mode="Scanner (Direct)",
        enable_grain=False,
        enable_lens_optics=False,
        enable_halation_gate=False,
        enable_film_color=True,
        color_strength=1.0,
        dither="Off",
        backend="pytorch",
    )
    out_0 = run_film_pipeline_streaming(ramp, warmth=0.0, **kw)
    out_w = run_film_pipeline_streaming(ramp, warmth=0.6, **kw)
    out_c = run_film_pipeline_streaming(ramp, warmth=-0.6, **kw)

    assert (out_0[..., 0] - out_0[..., 2]).abs().max().item() < 1e-4
    assert (out_w[0, 8, 20, 0] - out_w[0, 8, 20, 2]).item() > 0.02, "B&W warmth=+0.6 did not warm tones"
    assert (out_c[0, 8, 20, 2] - out_c[0, 8, 20, 0]).item() > 0.02, "B&W warmth=-0.6 did not cool tones"
    assert out_w[0, 8, 0, :].max().item() < 0.01, "B&W warmth must keep pure black clean"


def test_anamorphic_flare_decoupled_when_halation_gate_disabled():
    """anamorphic_flare still fires even when enable_halation_gate=False and halation_threshold=1.45."""
    scene = torch.full((1, 48, 128, 3), 0.06, dtype=torch.float32)
    scene[:, 20:28, 60:68, :] = 0.96
    kw = dict(
        enable_grain=False,
        enable_lens_optics=True,
        enable_halation_gate=False,
        enable_film_color=False,
        halation_threshold=1.45,
        anamorphic_flare_tint="Blue",
        dither="Off",
        backend="pytorch",
    )
    out_off = run_film_pipeline_streaming(scene, anamorphic_flare=0.0, **kw)
    out_on = run_film_pipeline_streaming(scene, anamorphic_flare=0.85, **kw)
    streak_delta = (out_on[:, 24, 25:55, 2] - out_off[:, 24, 25:55, 2]).mean().item()
    assert streak_delta > 0.02, f"anamorphic_flare suppressed by disabled halation_threshold: delta={streak_delta:.5f}"
