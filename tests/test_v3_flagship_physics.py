"""Physical, colorimetric, optical, and UI-schema verification for FilmLab v3 flagship."""

from __future__ import annotations

import importlib
import sys

import pytest
import torch

from film_lab.color_srgb import (
    INPUT_COLOR_SPACES,
    NODE_INPUT_COLOR_SPACES,
    detect_input_color_space,
    from_linear,
    to_display_srgb,
    to_linear,
)
from film_lab.dispatch import (
    _apply_grain_edge_breakup,
    render_stochastic_grain,
    run_film_pipeline_streaming,
)
from film_lab.optics import (
    apply_anamorphic_flare,
    apply_film_damage,
    apply_frieser_turbidity,
    apply_halation_and_bloom,
    apply_lateral_chromatic_aberration,
    apply_lens_diffusion,
    apply_lens_edge_falloff,
    apply_lens_vignette,
    apply_veiling_glare,
)
from film_lab.presets import FILM_STOCK_PRESETS, get_px_per_um
from film_lab.preview_api import cache_input_tensor, render_preview_tensor
from film_lab.spectral import ILLUMINANT_FILTERS, READOUT_MODES
from nodes import FilmLabEmulation

try:
    from tests.test_v3_dual_media import _install_comfy_api_stub
except ModuleNotFoundError:
    import importlib.util
    from pathlib import Path

    _dm_path = Path(__file__).resolve().with_name("test_v3_dual_media.py")
    _dm_spec = importlib.util.spec_from_file_location("test_v3_dual_media", _dm_path)
    _dm_mod = importlib.util.module_from_spec(_dm_spec)
    sys.modules["test_v3_dual_media"] = _dm_mod
    _dm_spec.loader.exec_module(_dm_mod)
    _install_comfy_api_stub = _dm_mod._install_comfy_api_stub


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
    tol = 5e-4 if torch.cuda.is_available() else 1e-5
    assert (out_c2 - out_c6).abs().max().item() < tol
    # Verify Gate Overscan actually masks outer corner to 0
    assert out_c6[0, 0, 0, :].max().item() < 0.01


def test_all_12_stocks_and_collapsed_advanced_schema(monkeypatch: pytest.MonkeyPatch):
    """Ensure 24 built-in stocks + external JSON Cinema Looks + 6 readouts are valid and UI stays concise."""
    from film_lab.presets import BUILTIN_FILM_STOCK_PRESETS

    assert len(BUILTIN_FILM_STOCK_PRESETS) == 24
    assert len(FILM_STOCK_PRESETS) >= 32
    assert len(READOUT_MODES) == 6
    assert len(ILLUMINANT_FILTERS) == 5

    # Check V1 schema
    assert getattr(FilmLabEmulation, "OUTPUT_NODE", False) is True
    v1_req = FilmLabEmulation.INPUT_TYPES()["required"]
    v1_primary = [k for k, v in v1_req.items() if not (v[1] if len(v) > 1 else {}).get("advanced", False)]
    v1_adv = [k for k, v in v1_req.items() if (v[1] if len(v) > 1 else {}).get("advanced", False)]
    assert 11 <= len(v1_primary) <= 20
    assert len(v1_adv) >= 24
    assert v1_req["output_space"][1]["default"] == "sRGB"

    # Check V3 schema
    _install_comfy_api_stub(monkeypatch)
    sys.modules.pop("nodes.v3_nodes", None)
    v3_mod = importlib.import_module("nodes.v3_nodes")
    try:
        schema = v3_mod.V3_NODES[0].define_schema()
        assert getattr(schema, "is_output_node", False) is True
        v3_adv = [inp["id"] for inp in schema.inputs if inp.get("advanced", False)]
        v3_primary = [inp["id"] for inp in schema.inputs if not inp.get("advanced", False)]
        assert "exposure_ev" in v3_primary
        assert "warmth" in v3_primary
        assert "color_strength" in v3_primary
        assert "halation_strength" in v3_primary
        assert "lens_vignette" in v3_primary
        assert "output_space" in v1_primary
        assert "output_space" in v3_primary
        for adv_key in ("push_pull", "bleach_bypass", "diffusion_strength", "turbidity_strength", "film_damage", "printer_red", "illuminant_filter", "print_grain_strength"):
            assert adv_key in v3_adv
            assert adv_key in v1_adv
        assert "gate_overscan" not in v3_adv and "gate_overscan" not in v3_primary
        assert "gate_overscan" not in v1_req
        input_space_schema = next(inp for inp in schema.inputs if inp["id"] == "input_space")
        output_space_schema = next(inp for inp in schema.inputs if inp["id"] == "output_space")
        assert input_space_schema["default"] == "Auto (Detect)"
        assert output_space_schema["default"] == "sRGB"
        for hdr_space in ("Auto (Detect)", "HDR", "HDR ACEScct", "HDR LogC3", "HDR PQ"):
            assert hdr_space in input_space_schema["options"]
            assert hdr_space in NODE_INPUT_COLOR_SPACES
    finally:
        sys.modules.pop("nodes.v3_nodes", None)


def test_hdr_color_spaces_roundtrip_and_gamuts():
    """All ComfyUI HDR color spaces roundtrip accurately across diffuse and HDR highlights (1000 nits / 4.9x)."""
    hdr_samples = torch.tensor(
        [
            [0.01, 0.18, 1.0, 3.2],
            [0.05, 0.45, 1.8, 4.2],
            [0.02, 0.25, 1.4, 2.8],
        ],
        dtype=torch.float32,
    ).view(1, 3, 1, 4).expand(1, 3, 4, 4).clone()

    for space in ("HDR", "HDR ACEScct", "HDR LogC3", "HDR PQ"):
        enc = from_linear(hdr_samples, space)
        dec = to_linear(enc, space)
        assert (dec - hdr_samples).abs().max().item() < 5e-4, f"{space} HDR roundtrip failed"

    # HDR (BT.2020 HLG), HDR PQ (BT.2020 PQ), and HDR ACEScct (AP1) all differ from Rec.709 Linear
    sat_red = torch.tensor([0.75, 0.10, 0.10], dtype=torch.float32).view(1, 3, 1, 1)
    lin_rec709 = to_linear(sat_red, "Linear")
    lin_hlg = to_linear(sat_red, "HDR")
    lin_pq = to_linear(sat_red, "HDR PQ")
    lin_cct = to_linear(sat_red, "HDR ACEScct")
    assert (lin_hlg - lin_rec709).abs().max().item() > 0.2
    assert (lin_pq - lin_rec709).abs().max().item() > 0.2
    assert (lin_cct - lin_rec709).abs().max().item() > 0.2


def test_comfyui_color_spaces_produce_identical_result():
    """All ComfyUI HDR/Linear color spaces encoding the same scene light produce identical film output."""
    scene_lin = torch.tensor(
        [
            [[0.03, 0.18, 1.0, 3.2], [0.55, 0.30, 0.22, 0.18]],
            [[0.03, 0.18, 1.0, 3.2], [0.18, 0.45, 0.20, 0.72]],
            [[0.03, 0.18, 1.0, 3.2], [0.15, 0.28, 0.68, 0.85]],
        ],
        dtype=torch.float32,
    ).unsqueeze(0)  # [1, 3, 2, 4]

    kw = dict(
        film_stock="Kodak Vision3 500T",
        readout_mode="Kodak 2383 Print",
        film_format="Custom (Pixels)",
        enable_grain=False,
        enable_halation_gate=True,
        enable_film_color=True,
        output_space="sRGB",
        dither="Off",
        backend="pytorch",
    )
    outs = {}
    for space in ("HDR", "HDR PQ", "HDR ACEScct", "HDR LogC3", "Linear", "ACEScg"):
        enc = from_linear(scene_lin, space).permute(0, 2, 3, 1).contiguous()
        outs[space] = run_film_pipeline_streaming(enc, input_space=space, **kw)

    ref = outs["Linear"]
    for space, out in outs.items():
        diff = (out - ref).abs().max().item()
        assert diff < 3e-3, f"Color space {space} diverged from Linear by {diff:.4f}"


def test_hdr_extended_range_preserved_end_to_end():
    """Extended HDR highlights (>1.0 linear / 650+ nits) survive full film emulation into Linear/ACEScg/PQ."""
    ramp_hdr = torch.zeros((1, 24, 64, 3), dtype=torch.float32)
    ramp_hdr[:, :, 0:16, :] = 0.18
    ramp_hdr[:, :, 16:32, :] = 1.0
    ramp_hdr[:, :, 32:48, :] = 2.2
    ramp_hdr[:, :, 48:64, :] = 3.5

    common = dict(
        film_stock="Kodak Vision3 500T",
        readout_mode="Scanner (Direct)",
        film_format="Custom (Pixels)",
        enable_grain=True,
        enable_halation_gate=True,
        enable_film_color=True,
        grain_radius=0.18,
        grain_strength=0.45,
        quality="fast",
        dither="Off",
        seed=77,
        backend="pytorch",
    )
    out_lin = run_film_pipeline_streaming(ramp_hdr, input_space="Linear", output_space="Match Input", **common)
    w_hdr = out_lin[:, :, 18:30, :].mean().item()
    hi_hdr = out_lin[:, :, 50:62, :].mean().item()
    assert hi_hdr > 1.30, f"HDR highlights clipped near 1.0: hi={hi_hdr:.3f}"
    assert hi_hdr > w_hdr + 0.25

    for space in ("HDR", "HDR ACEScct", "HDR PQ", "HDR LogC3"):
        enc_in = from_linear(ramp_hdr.permute(0, 3, 1, 2), space).permute(0, 2, 3, 1).contiguous()
        out_match = run_film_pipeline_streaming(enc_in, input_space=space, output_space="Match Input", **common)
        dec_lin = to_linear(out_match.permute(0, 3, 1, 2), space).permute(0, 2, 3, 1)
        w_val = dec_lin[:, :, 18:30, :].mean().item()
        hi_val = dec_lin[:, :, 50:62, :].mean().item()
        assert hi_val > 1.25, f"{space} lost HDR highlight headroom: hi={hi_val:.3f}"
        assert hi_val > w_val + 0.22

    # Clean (Grain Only) on Linear HDR keeps extended highlights > 2.0
    out_clean_hdr = run_film_pipeline_streaming(
        ramp_hdr,
        film_stock="Clean (Grain Only)",
        film_format="Custom (Pixels)",
        input_space="Linear",
        output_space="Match Input",
        enable_grain=True,
        enable_halation_gate=False,
        enable_film_color=False,
        grain_radius=0.18,
        grain_strength=0.5,
        quality="fast",
        backend="pytorch",
    )
    assert out_clean_hdr[:, :, 50:62, :].mean().item() > 2.0


def test_auto_detect_color_space():
    """Auto (Detect) identifies Linear HDR tensors (>1.0), bounded sRGB tensors, and VIDEO color-space metadata."""
    sdr = torch.full((1, 8, 8, 3), 0.5, dtype=torch.float32)
    hdr_lin = torch.full((1, 8, 8, 3), 3.5, dtype=torch.float32)
    assert detect_input_color_space(sdr) == "sRGB"
    assert detect_input_color_space(hdr_lin) == "Linear"
    assert detect_input_color_space(sdr, video_color_space="BT2020_PQ") == "HDR PQ"
    assert detect_input_color_space(sdr, video_color_space="BT2020_HLG") == "HDR"
    assert detect_input_color_space(sdr, video_color_space="BT709") == "Rec.709"
    assert detect_input_color_space(sdr, video_color_space="ACEScct") == "HDR ACEScct"

    out_auto = run_film_pipeline_streaming(
        hdr_lin,
        film_stock="Kodak Vision3 500T",
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=True,
        input_space="Auto (Detect)",
        output_space="Match Input",
        dither="Off",
        backend="pytorch",
    )
    assert out_auto.mean().item() > 1.2


def test_bw_stocks_are_strictly_achromatic_with_default_settings():
    """B&W stocks must stay strictly neutral gray (zero red/orange residual tint) with default color_strength & halation."""
    swatch = torch.tensor([0.82, 0.25, 0.18], dtype=torch.float32).view(1, 1, 1, 3).expand(1, 32, 32, 3).contiguous()
    for bw_stock in ("Kodak Tri-X 400 (B&W)", "Ilford HP5 Plus (B&W)"):
        out = run_film_pipeline_streaming(
            swatch,
            film_stock=bw_stock,
            readout_mode="Kodak 2383 Print",
            enable_grain=False,
            enable_halation_gate=True,
            enable_film_color=True,
            halation_strength=0.6,
            color_strength=0.85,
            dither="Off",
            backend="pytorch",
        )
        max_chroma_diff = max(
            (out[..., 0] - out[..., 1]).abs().max().item(),
            (out[..., 1] - out[..., 2]).abs().max().item(),
        )
        assert max_chroma_diff < 1e-4, f"{bw_stock} leaked color chroma={max_chroma_diff:.5f}"


def test_stocks_and_readouts_are_distinct_and_not_muddy_yellow():
    """Foliage green stays green (no muddy yellow cast) and stocks/readouts show unmistakable separation."""
    foliage = torch.tensor([0.28, 0.52, 0.26], dtype=torch.float32).view(1, 1, 1, 3).expand(1, 16, 16, 3).contiguous()
    skin = torch.tensor([0.78, 0.62, 0.52], dtype=torch.float32).view(1, 1, 1, 3).expand(1, 16, 16, 3).contiguous()

    out_500t = run_film_pipeline_streaming(
        foliage, film_stock="Kodak Vision3 500T", readout_mode="Scanner (Direct)",
        enable_grain=False, enable_halation_gate=False, enable_film_color=True, dither="Off", backend="pytorch",
    )
    assert out_500t[0, 8, 8, 1].item() > out_500t[0, 8, 8, 0].item() + 0.15, "Foliage green turned yellow/red"

    out_2383 = run_film_pipeline_streaming(
        skin, film_stock="Kodak Vision3 500T", readout_mode="Kodak 2383 Print",
        enable_grain=False, enable_halation_gate=False, enable_film_color=True, color_strength=1.0, dither="Off", backend="pytorch",
    )
    assert out_2383[0, 8, 8, 0].item() < 0.88, f"2383 skin blown out: {out_2383[0, 8, 8].tolist()}"

    # Fuji 3513 Print must differ visibly from Kodak 2383 Print on foliage/skin
    out_3513 = run_film_pipeline_streaming(
        skin, film_stock="Kodak Vision3 500T", readout_mode="Fuji 3513 Print",
        enable_grain=False, enable_halation_gate=False, enable_film_color=True, color_strength=1.0, dither="Off", backend="pytorch",
    )
    assert (out_2383 - out_3513).abs().mean().item() > 0.015


def test_preview_cached_hdr_tensor_no_blowout():
    """Caching a non-sRGB HDR LogC3 / Linear tensor produces accurate display-sRGB preview without blowout."""
    lin = torch.zeros((1, 24, 48, 3), dtype=torch.float32)
    lin[:, :, 0:16, :] = 0.18
    lin[:, :, 16:32, :] = 0.50
    lin[:, :, 32:48, :] = 3.2
    logc3_enc = from_linear(lin.permute(0, 3, 1, 2), "HDR LogC3").permute(0, 2, 3, 1).contiguous()
    cache_id = cache_input_tensor(logc3_enc)
    assert cache_id.startswith("tensor:")

    prev_film, _, _ = render_preview_tensor(
        logc3_enc,
        node_class="FilmLabEmulation",
        params={
            "input_space": "HDR LogC3",
            "output_space": "sRGB",
            "enable_grain": False,
            "enable_halation_gate": False,
            "dither": "Off",
        },
        mode="fit",
        backend="pytorch",
    )
    assert prev_film[0, 12, 8, 0].item() < 0.65
    assert prev_film[0, 12, 40, 0].item() > prev_film[0, 12, 8, 0].item() + 0.30

    disp_lin = to_display_srgb(lin, "Linear")
    assert disp_lin[0, 12, 40, 0].item() <= 1.0 and disp_lin[0, 12, 40, 0].item() > disp_lin[0, 12, 24, 0].item()


def test_dye_cloud_grain_is_clumped_and_not_digital_chroma_confetti():
    """Ensure default studio grain yields organic clumped luma + diffused chroma clouds (not 1px RGB confetti)."""
    dark_bg = torch.full((1, 128, 128, 3), 0.05, dtype=torch.float32)
    dim_skin = torch.tensor([0.38, 0.35, 0.33], dtype=torch.float32).view(1, 1, 1, 3).expand(1, 128, 128, 3).contiguous()

    def _stats(patch: torch.Tensor, dither: str = "Off"):
        out = run_film_pipeline_streaming(
            patch, reference_frame_width=1024, backend="pytorch", seed=42, dither=dither
        )
        r, g, b = out[0, ..., 0], out[0, ..., 1], out[0, ..., 2]
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        yc = y - y.mean()
        rg = (r - g) - (r - g).mean()
        # Normalize out multiplicative luminance projection (r_bar - g_bar)*eps_Y to isolate dye-cloud chroma diffusion
        rg_pure = (r / r.mean().clamp(min=1e-4)) - (g / g.mean().clamp(min=1e-4))
        rg_pure = rg_pure - rg_pure.mean()
        y_std = yc.std().item()
        rg_std = rg.std().item()
        pure_c2l = (rg_pure.std().item() * y.mean().item()) / max(y_std, 1e-8)
        lag1_y = (yc[:, :-1] * yc[:, 1:]).mean().item() / max(yc.var().item(), 1e-12)
        lag1_c = (rg_pure[:, :-1] * rg_pure[:, 1:]).mean().item() / max(rg_pure.var().item(), 1e-12)
        return y_std, rg_std, pure_c2l, lag1_y, lag1_c

    y_s_bg, rg_s_bg, c2l_bg, ly_bg, _ = _stats(dark_bg, dither="Off")
    _, rg_s_bg_dither, _, _, _ = _stats(dark_bg, dither="8-bit")
    y_s_sk, rg_s_sk, c2l_sk, ly_sk, lc_sk = _stats(dim_skin, dither="Off")

    # Low-light skin: visible organic grain, restrained diffused dye chroma, clumped autocorrelation
    assert y_s_sk > 0.0065
    assert c2l_sk < 0.38, f"Too much digital chromatic noise on skin: chroma/luma={c2l_sk:.2f}"
    assert ly_sk > 0.35, f"Luma grain lacks spatial clumping: lag1={ly_sk:.3f}"
    assert lc_sk > 0.65, f"Dye chroma clouds lack lateral diffusion: lag1_chroma={lc_sk:.3f}"

    # Deep shadow background: < 0.4 of one 8-bit code value, no rainbow noise, positive clumping
    assert rg_s_bg < 0.0015, f"Chromatic shadow speckles too high: rg_std={rg_s_bg:.4f}"
    assert rg_s_bg_dither < 0.0015, f"Achromatic TPDF dither introduced chromatic speckles: rg_std={rg_s_bg_dither:.4f}"
    assert c2l_bg < 0.45, f"Too much chromatic shadow confetti: chroma/luma={c2l_bg:.2f}"
    assert ly_bg > 0.25, f"Shadow grain degenerated to white noise: lag1={ly_bg:.3f}"


def test_all_toggles_off_hdr_pq_to_srgb_exact_roundtrip():
    """With all 3 sections OFF, HDR PQ -> sRGB roundtrips cleanly while Match Input preserves raw PQ."""
    srgb_ref = torch.tensor(
        [[[[0.709, 0.004, 0.030], [0.031, 0.031, 0.024]]]],
        dtype=torch.float32,
    )
    pq_in = from_linear(to_linear(srgb_ref.permute(0, 3, 1, 2), "sRGB"), "HDR PQ").permute(0, 2, 3, 1).contiguous()

    out_srgb = run_film_pipeline_streaming(
        pq_in,
        input_space="HDR PQ",
        output_space="sRGB",
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=False,
        backend="pytorch",
    )
    assert (out_srgb - srgb_ref).abs().max().item() < 1e-4

    out_match = run_film_pipeline_streaming(
        pq_in,
        input_space="HDR PQ",
        output_space="Match Input",
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=False,
        backend="pytorch",
    )
    assert (out_match - pq_in).abs().max().item() < 1e-6


def test_lens_edge_falloff_lateral_ca_and_anamorphic_flare():
    """Verify peripheral MTF falloff, radial lateral CA, and DC-compensated horizontal streak flares."""
    # 1. Edge MTF falloff: flat-field invariant, crisp center, softer corners
    flat = torch.full((1, 3, 64, 64), 0.42, dtype=torch.float32)
    assert (apply_lens_edge_falloff(flat, strength=0.9, anamorphic_squeeze=2.0) - flat).abs().max().item() < 1e-5

    yy, xx = torch.meshgrid(
        torch.arange(96, dtype=torch.float32),
        torch.arange(96, dtype=torch.float32),
        indexing="ij",
    )
    checker = (((xx.long() + yy.long()) % 2) == 0).float().view(1, 1, 96, 96).expand(1, 3, 96, 96).contiguous() * 0.8 + 0.1
    soft = apply_lens_edge_falloff(checker, strength=0.85, anamorphic_squeeze=2.0, res_scale=1.0)
    center_diff = (soft[:, :, 40:56, 40:56] - checker[:, :, 40:56, 40:56]).abs().max().item()
    corner_std = soft[:, :, :14, :14].std().item()
    center_std = soft[:, :, 40:56, 40:56].std().item()
    assert center_diff < 1e-5, f"Center sharpness degraded by edge falloff: {center_diff}"
    assert corner_std < center_std * 0.65, f"Corners not softened enough: corner={corner_std:.4f}, center={center_std:.4f}"

    # 2. Lateral CA: flat-field invariant, zero center shift, opposite radial R/B shift, B&W achromatic
    assert (apply_lateral_chromatic_aberration(flat, strength=1.5, anamorphic_squeeze=2.0) - flat).abs().max().item() < 1e-5
    edge_img = torch.zeros((1, 3, 97, 97), dtype=torch.float32)
    edge_img[:, :, 44:53, 44:53] = 0.9  # centered box
    edge_img[:, :, 40:57, 84:88] = 0.9  # right-edge white bar
    ca_out = apply_lateral_chromatic_aberration(edge_img, strength=1.5, anamorphic_squeeze=2.0)
    # Exact center pixel (48, 48) stays neutral
    assert abs(ca_out[0, 0, 48, 48].item() - ca_out[0, 2, 48, 48].item()) < 1e-5
    # On outer side of right-edge bar (col 88, immediately right of 84:88), Red extends farther outward than Blue (R > B);
    # on inner side (col 83), Blue shifts inward more than Red (B > R)
    assert ca_out[0, 0, 48, 88].item() > ca_out[0, 2, 48, 88].item() + 0.02
    assert ca_out[0, 2, 48, 83].item() > ca_out[0, 0, 48, 83].item() + 0.02

    # B&W stock stays strictly achromatic even with strong lateral CA & Blue flare
    bw_bar = torch.zeros((1, 97, 97, 3), dtype=torch.float32)
    bw_bar[:, 40:57, 82:90, :] = 0.95
    bw_out = run_film_pipeline_streaming(
        bw_bar,
        film_stock="Kodak Tri-X 400 (B&W)",
        enable_grain=False,
        enable_lens_optics=True,
        enable_halation_gate=False,
        enable_film_color=True,
        chromatic_aberration=1.2,
        anamorphic_flare=0.8,
        anamorphic_flare_tint="Blue",
        dither="Off",
        backend="pytorch",
    )
    bw_chroma = max((bw_out[..., 0] - bw_out[..., 1]).abs().max().item(), (bw_out[..., 1] - bw_out[..., 2]).abs().max().item())
    assert bw_chroma < 1e-4, f"B&W stock leaked color under CA/flare: {bw_chroma}"

    # 3. Anamorphic Streak Flare: zero flat-field shift, horizontal streak >> vertical, Blue vs Amber tint
    for val in (0.0, 0.5, 0.95):
        p = torch.full((1, 3, 48, 96), val, dtype=torch.float32)
        assert (apply_anamorphic_flare(p, strength=1.2, tint_mode="Blue") - p).abs().max().item() < 1e-5

    spot = torch.zeros((1, 3, 64, 160), dtype=torch.float32)
    spot[:, :, 29:35, 77:83] = 2.5
    flare_blue = apply_anamorphic_flare(spot, strength=0.9, tint_mode="Blue")
    flare_amber = apply_anamorphic_flare(spot, strength=0.9, tint_mode="Amber")
    horiz_spill = flare_blue[0, 2, 32, 40:75].mean().item()
    horiz_tail = flare_blue[0, 2, 32, 20:40].mean().item()
    vert_spill = flare_blue[0, 2, 6:22, 80].mean().item()
    assert horiz_spill > 0.03 and horiz_tail > 0.005 and horiz_spill > vert_spill * 4.0, (
        f"Expected horizontal streak: h={horiz_spill:.4f}, tail={horiz_tail:.4f}, v={vert_spill:.4f}"
    )
    # Blue vs Amber tint separation
    assert flare_blue[0, 2, 32, 40].item() > flare_blue[0, 0, 32, 40].item() * 2.0
    assert flare_amber[0, 0, 32, 40].item() > flare_amber[0, 2, 32, 40].item() * 2.0


def test_anamorphic_squeeze_stretches_grain_halation_and_turbidity_horizontally():
    """Verify 2.0x squeeze stretches grain, halation, and turbidity horizontally, and Lens/Halation toggle independently."""
    patch = torch.full((1, 3, 96, 192), 0.48, dtype=torch.float32)
    g_1x = render_stochastic_grain(
        patch,
        grain_radius=0.18,
        grain_dev=0.22,
        sigma_filter=0.55,
        quality="balanced",
        grain_mode="luminance",
        grain_strength=1.0,
        film_format="Custom (Pixels)",
        seed=77,
        backend="pytorch",
        anamorphic_squeeze=1.0,
    )
    g_1x_repeat = render_stochastic_grain(
        patch,
        grain_radius=0.18,
        grain_dev=0.22,
        sigma_filter=0.55,
        quality="balanced",
        grain_mode="luminance",
        grain_strength=1.0,
        film_format="Custom (Pixels)",
        seed=77,
        backend="pytorch",
        anamorphic_squeeze=1.0,
    )
    assert (g_1x - g_1x_repeat).abs().max().item() < 1e-6

    g_2x = render_stochastic_grain(
        patch,
        grain_radius=0.18,
        grain_dev=0.22,
        sigma_filter=0.55,
        quality="balanced",
        grain_mode="luminance",
        grain_strength=1.0,
        film_format="Custom (Pixels)",
        seed=77,
        backend="pytorch",
        anamorphic_squeeze=2.0,
    )
    assert abs(g_2x.mean().item() - 0.48) < 0.015
    d2 = (g_2x[0, 0, 8:-8, 8:-8] - 0.48)
    var2 = (d2 * d2).mean().item()
    lag1_x = (d2[:, :-1] * d2[:, 1:]).mean().item() / max(var2, 1e-8)
    lag1_y = (d2[:-1, :] * d2[1:, :]).mean().item() / max(var2, 1e-8)
    assert lag1_x > lag1_y + 0.10, f"2.0x grain not stretched horizontally: lag1_x={lag1_x:.3f}, lag1_y={lag1_y:.3f}"

    # Anamorphic halation & Frieser turbidity spread wider horizontally than vertically
    dot = torch.zeros((1, 3, 96, 96), dtype=torch.float32)
    dot[:, :, 45:51, 45:51] = 4.0
    hal_2x = apply_halation_and_bloom(dot, halation_strength=0.8, halation_radius=18.0, halation_threshold=0.0, anamorphic_squeeze=2.0)
    assert hal_2x[0, 0, 48, 30].item() > hal_2x[0, 0, 30, 48].item() * 1.15

    turb_2x = apply_frieser_turbidity(dot, px_per_um=0.12, strength=1.2, anamorphic_squeeze=2.0)
    assert turb_2x[0, 0, 48, 42].item() > turb_2x[0, 0, 42, 48].item() * 1.10

    # Independent toggles & Anamorphic Scope (2x) preset
    scene = torch.full((1, 64, 128, 3), 0.10, dtype=torch.float32)
    scene[:, 26:38, 58:70, :] = 0.94
    lens_only = run_film_pipeline_streaming(
        scene,
        optics_preset="Anamorphic Scope (2x)",
        enable_grain=False,
        enable_lens_optics=True,
        enable_halation_gate=False,
        enable_film_color=False,
        dither="Off",
        backend="pytorch",
    )
    hal_only = run_film_pipeline_streaming(
        scene,
        optics_preset="Anamorphic Scope (2x)",
        enable_grain=False,
        enable_lens_optics=False,
        enable_halation_gate=True,
        enable_film_color=False,
        dither="Off",
        backend="pytorch",
    )
    # Lens-only produces horizontal blue streak without red halation; Halation-only produces red glow without blue streak
    assert lens_only[0, 32, 24, 2].item() > lens_only[0, 32, 24, 0].item() + 0.02
    assert hal_only[0, 22, 64, 0].item() > hal_only[0, 22, 64, 2].item() + 0.02


def test_exposure_ev_strictly_monotonic_across_stocks():
    """exposure_ev (-2..+2) produces strictly monotonic image brightness on stocks & Clean mode."""
    ramp = torch.linspace(0.08, 0.85, 64, dtype=torch.float32).view(1, 1, 64, 1).expand(1, 16, 64, 3).contiguous()
    stocks = (
        "Kodak Vision3 500T",
        "Kodak Portra 400",
        "Fujichrome Velvia 50",
        "Kodak Tri-X 400 (B&W)",
        "Clean (Grain Only)",
    )
    for stock_name in stocks:
        means = []
        for ev in (-2.0, -1.0, 0.0, 1.0, 2.0):
            out = run_film_pipeline_streaming(
                ramp,
                film_stock=stock_name,
                enable_grain=False,
                enable_lens_optics=False,
                enable_halation_gate=False,
                enable_film_color=True,
                exposure_ev=ev,
                dither="Off",
                backend="pytorch",
            )
            means.append(float(out.mean().item()))
        for idx in range(len(means) - 1):
            assert means[idx + 1] > means[idx] + 0.015, (
                f"{stock_name} exposure_ev not strictly monotonic: {means}"
            )


def test_veiling_glare_visible_and_preserves_pure_black():
    """Veiling glare visibly softens dark regions adjacent to bright highlights while zero-black stays zero."""
    black = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    black_out = run_film_pipeline_streaming(
        black,
        enable_grain=False,
        enable_lens_optics=True,
        enable_halation_gate=False,
        enable_film_color=False,
        veiling_glare=3.0,
        dither="Off",
        backend="pytorch",
    )
    assert black_out.abs().max().item() < 1e-6

    scene = torch.full((1, 96, 96, 3), 0.05, dtype=torch.float32)
    scene[:, 16:80, 48:88, :] = 0.92
    out_off = run_film_pipeline_streaming(
        scene,
        film_stock="Kodak Vision3 500T",
        enable_grain=False,
        enable_lens_optics=True,
        enable_halation_gate=False,
        enable_film_color=True,
        veiling_glare=0.0,
        dither="Off",
        backend="pytorch",
    )
    out_hi = run_film_pipeline_streaming(
        scene,
        film_stock="Kodak Vision3 500T",
        enable_grain=False,
        enable_lens_optics=True,
        enable_halation_gate=False,
        enable_film_color=True,
        veiling_glare=3.0,
        dither="Off",
        backend="pytorch",
    )
    diff = (out_hi - out_off).abs()
    assert float(torch.quantile(diff.flatten(), 0.99).item()) > 0.02
    assert float(out_hi[:, 48, 20, :].mean().item()) > float(out_off[:, 48, 20, :].mean().item()) + 0.015


def test_film_damage_has_no_vertical_line_scratch():
    """apply_film_damage produces dust specks and bent lint fibers without a vertical line scratch."""
    patch = torch.full((1, 3, 180, 240), 0.50, dtype=torch.float32)
    damaged = apply_film_damage(patch, strength=1.5, seed=42)
    att = 0.50 - damaged[0, 0]
    assert att.max().item() > 0.15, "Expected visible dust specks / lint fibers"
    col_fraction = (att > 0.02).float().mean(dim=0)
    assert col_fraction.max().item() < 0.35, (
        f"Unexpected vertical scratch detected: max column coverage={col_fraction.max().item():.2f}"
    )


def test_halation_two_layer_yellow_core_to_crimson_fringe():
    """Strong white speculars yield yellow-amber inner core transitioning to crimson outer fringe without flattening."""
    spec = torch.full((1, 3, 128, 128), 0.04, dtype=torch.float32)
    spec[:, :, 58:70, 58:70] = 2.0
    hal = apply_halation_and_bloom(
        spec,
        halation_strength=0.80,
        halation_radius=28.0,
        halation_threshold=0.55,
        halation_tint=(1.0, 0.24, 0.04),
        halation_aura=0.30,
    )
    inner = hal[0, :, 64, 72] - 0.04
    outer = hal[0, :, 64, 95] - 0.04
    inner_gr = float((inner[1] / inner[0].clamp(min=1e-6)).item())
    outer_gr = float((outer[1] / outer[0].clamp(min=1e-6)).item())
    assert 0.60 < inner_gr < 0.95, f"Expected yellow-amber inner core (0.60<G/R<0.95), got {inner_gr:.3f}"
    assert outer_gr < 0.36, f"Expected crimson outer fringe (G/R<0.36), got {outer_gr:.3f}"

    red_neon = torch.full((1, 3, 128, 128), 0.04, dtype=torch.float32)
    red_neon[:, 0, 58:70, 58:70] = 2.0
    hal_red = apply_halation_and_bloom(
        red_neon, halation_strength=0.80, halation_radius=28.0, halation_threshold=0.55
    )
    red_inner = hal_red[0, :, 64, 72] - 0.04
    assert float((red_inner[1] / red_inner[0].clamp(min=1e-6)).item()) < 0.45

    blue_light = torch.full((1, 3, 128, 128), 0.04, dtype=torch.float32)
    blue_light[:, 2, 58:70, 58:70] = 2.0
    hal_blue = apply_halation_and_bloom(
        blue_light, halation_strength=0.80, halation_radius=28.0, halation_threshold=0.55
    )
    assert float((hal_blue - blue_light).abs().max().item()) < 1e-4

    # bloom_radius parameter is actively honored
    b_tight = apply_halation_and_bloom(
        spec, halation_strength=0.0, bloom_strength=0.5, bloom_radius=6.0, halation_threshold=0.5
    )
    b_wide = apply_halation_and_bloom(
        spec, halation_strength=0.0, bloom_strength=0.5, bloom_radius=45.0, halation_threshold=0.5
    )
    assert (b_wide - b_tight).abs().max().item() > 0.01

    # Flat field neutrality remains exact
    for lv in (0.0, 0.25, 0.5, 0.95, 2.0):
        flat = torch.full((1, 3, 32, 32), lv, dtype=torch.float32)
        assert (apply_halation_and_bloom(flat, halation_threshold=0.0) - flat).abs().max().item() < 1e-5


def test_lens_diffusion_pure_black_and_flat_field_conservation():
    """Diffusion filters keep pure black at exact zero, flat fields neutral, and respect anamorphic squeeze."""
    black = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    flat = torch.full((1, 3, 64, 64), 0.50, dtype=torch.float32)
    for ftype in ("Black Pro-Mist", "Glimmerglass", "Hollywood Black Magic"):
        assert apply_lens_diffusion(black, strength=1.0, filter_type=ftype).max().item() < 1e-6
        f_out = apply_lens_diffusion(flat, strength=0.8, filter_type=ftype)
        px = f_out[0, :, 32, 32]
        assert (px.max() - px.min()).item() < 1e-5, f"{ftype} shifted flat gray tint: {px.tolist()}"
        assert px.mean().item() <= 0.501, f"{ftype} violated flat energy conservation: {px.mean().item():.4f}"

    spot = torch.zeros((1, 3, 96, 96), dtype=torch.float32)
    spot[:, :, 45:51, 45:51] = 4.0
    mist_2x = apply_lens_diffusion(spot, strength=0.8, filter_type="Black Pro-Mist", anamorphic_squeeze=2.0)
    assert mist_2x[0, 1, 48, 30].item() > mist_2x[0, 1, 30, 48].item() * 1.10


def test_crop_preview_matches_full_frame_lens_optics():
    """1:1 Crop preview uses full-frame normalized coordinates so vignette, edge MTF, and CA match full-frame."""
    full = torch.full((1, 512, 512, 3), 0.35, dtype=torch.float32)
    full[:, 180:332, 180:332, :] = 0.70
    full[:, :, 250:254, :] = 0.90
    full[:, 250:254, :, :] = 0.90
    params = dict(
        enable_grain=False,
        enable_lens_optics=True,
        enable_halation_gate=False,
        enable_film_color=False,
        lens_vignette=0.80,
        lens_edge_softness=0.80,
        chromatic_aberration=0.80,
        veiling_glare=0.0,
        dither="Off",
        backend="pytorch",
        input_space="sRGB",
        output_space="sRGB",
    )
    ref_full = run_film_pipeline_streaming(full, **params)
    for cx, cy in ((0.5, 0.5), (0.15, 0.15)):
        crop_out, _, (x0, y0, x1, y1) = render_preview_tensor(
            full, "FilmLabEmulation", params, mode="crop", cx=cx, cy=cy, crop_size=128
        )
        diff = (crop_out - ref_full[:, y0:y1, x0:x1, :]).abs()
        assert diff.mean().item() < 3e-3
        assert diff.max().item() < 1.5e-2


def test_emulsion_mtf_scales_with_format_stock_and_layer_depth():
    """Frieser finite-aperture MTF preserves black/flat fields and scales across format, RGB depth, and stock speed."""
    black = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    flat = torch.full((1, 3, 64, 64), 0.42, dtype=torch.float32)
    stock_500t = FILM_STOCK_PRESETS["Kodak Vision3 500T"]
    px_35 = get_px_per_um("35mm 4-Perf", 1920)

    assert apply_frieser_turbidity(black, stock_500t.turbidity_um, stock_500t.turbidity_unscattered, px_35, 1.0).max().item() < 1e-6
    assert (apply_frieser_turbidity(flat, stock_500t.turbidity_um, stock_500t.turbidity_unscattered, px_35, 1.0) - 0.42).abs().max().item() < 1e-6

    # 1px vertical Nyquist grating [0.2, 0.8, 0.2, 0.8, ...]
    cols = (torch.arange(64) % 2).to(dtype=torch.float32).view(1, 1, 1, 64)
    grating = (0.2 + 0.6 * cols).expand(1, 3, 64, 64).clone()

    def _amp(t: torch.Tensor, ch: int = 1) -> float:
        sl = t[0, ch, 16:-16, 16:-16]
        return float((sl.max() - sl.min()).item())

    # 1. Layer depth ordering on 35mm Vision3 500T: Blue (top) sharpest > Green > Red (deepest)
    out_35 = apply_frieser_turbidity(grating, stock_500t.turbidity_um, stock_500t.turbidity_unscattered, px_35, 0.75)
    amp_r, amp_g, amp_b = _amp(out_35, 0), _amp(out_35, 1), _amp(out_35, 2)
    assert amp_b > amp_g > amp_r, f"Expected B > G > R MTF ordering, got {(amp_r, amp_g, amp_b)}"

    # 2. Format ordering: 65mm IMAX > 35mm 4-Perf > Super 16mm > Super 8
    fmt_amps = []
    for fmt in ("65mm IMAX", "35mm 4-Perf", "Super 16mm", "Super 8"):
        o = apply_frieser_turbidity(
            grating, stock_500t.turbidity_um, stock_500t.turbidity_unscattered, get_px_per_um(fmt, 1920), 0.75
        )
        fmt_amps.append(_amp(o, 1))
    assert fmt_amps[0] > fmt_amps[1] > fmt_amps[2] > fmt_amps[3], f"Expected IMAX > 35mm > S16 > S8, got {fmt_amps}"

    # 3. Stock speed ordering at 35mm: Velvia 50 > Vision3 500T > CineStill 800T
    stock_amps = []
    for sname in ("Fujichrome Velvia 50", "Kodak Vision3 500T", "CineStill 800T (Remjet Off)"):
        st = FILM_STOCK_PRESETS[sname]
        o = apply_frieser_turbidity(grating, st.turbidity_um, st.turbidity_unscattered, px_35, 0.75)
        stock_amps.append(_amp(o, 1))
    assert stock_amps[0] > stock_amps[1] > stock_amps[2], f"Expected Velvia > 500T > 800T, got {stock_amps}"


def test_grain_edge_breakup_and_automatic_pipeline_sharpness_coupling():
    """Edge breakup preserves flat fields, chunks deterministically, and pipeline auto-couples 1px MTF across formats."""
    flat = torch.full((1, 3, 64, 64), 0.50, dtype=torch.float32)
    warped_flat = _apply_grain_edge_breakup(flat, amp_px=0.55, sigma_disp=0.75, seed=99, frame_offset=0)
    assert (warped_flat - flat).abs().max().item() < 1e-6

    step = torch.full((4, 3, 64, 64), 0.25, dtype=torch.float32)
    step[:, :, :, 32:] = 0.75
    w_full = _apply_grain_edge_breakup(step, amp_px=0.55, sigma_disp=0.75, seed=99, frame_offset=0, constant_frame=False)
    w_c1 = _apply_grain_edge_breakup(step[:2], amp_px=0.55, sigma_disp=0.75, seed=99, frame_offset=0, constant_frame=False)
    w_c2 = _apply_grain_edge_breakup(step[2:], amp_px=0.55, sigma_disp=0.75, seed=99, frame_offset=2, constant_frame=False)
    assert (w_full - torch.cat([w_c1, w_c2], dim=0)).abs().max().item() < 1e-6
    # Edge columns must exhibit genuine spatial micro-displacement across rows (non-uniform along Y)
    assert w_full[0, 1, :, 32].std().item() > 0.02
    assert (w_full[0] - w_full[1]).abs().max().item() > 0.01

    # Full pipeline with default Modern Cinema (Clean) (pre_mtf_blur=0.0):
    # sharp 1px checkerboard drops monotonically across formats while 16px macro stripes retain strong contrast
    yy, xx = torch.meshgrid(torch.arange(96), torch.arange(96), indexing="ij")
    checker_1px = (0.30 + 0.40 * ((xx + yy) % 2)).to(dtype=torch.float32).view(1, 96, 96, 1).expand(1, 96, 96, 3).clone()
    stripes_16px = (0.25 + 0.50 * ((xx // 16) % 2)).to(dtype=torch.float32).view(1, 96, 96, 1).expand(1, 96, 96, 3).clone()

    def _luma_ptp(t: torch.Tensor) -> float:
        c = t[0, 16:-16, 16:-16, :]
        lum = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
        return float((lum.max() - lum.min()).item())

    fmt_1px = {}
    for fmt in ("65mm IMAX", "35mm 4-Perf", "Super 16mm", "Super 8"):
        out_1px = run_film_pipeline_streaming(
            checker_1px,
            film_stock="Kodak Vision3 500T",
            film_format=fmt,
            optics_preset="Modern Cinema (Clean)",
            match_stock_grain=True,
            enable_grain=False,
            quality="fast",
            reference_frame_width=1920,
            dither="Off",
            backend="pytorch",
        )
        fmt_1px[fmt] = _luma_ptp(out_1px)

    assert fmt_1px["65mm IMAX"] > fmt_1px["35mm 4-Perf"] > fmt_1px["Super 16mm"] > fmt_1px["Super 8"], (
        f"Expected monotonic 1px MTF rolloff with smaller gauges: {fmt_1px}"
    )
    out_macro_35 = run_film_pipeline_streaming(
        stripes_16px,
        film_stock="Kodak Vision3 500T",
        film_format="35mm 4-Perf",
        optics_preset="Modern Cinema (Clean)",
        match_stock_grain=True,
        enable_grain=False,
        quality="fast",
        reference_frame_width=1920,
        dither="Off",
        backend="pytorch",
    )
    macro_contrast = _luma_ptp(out_macro_35)
    assert macro_contrast > 0.35, f"35mm macro stripe contrast dropped too far (mushy defocus): {macro_contrast:.4f}"
    assert fmt_1px["35mm 4-Perf"] < macro_contrast * 0.80, (
        f"35mm 1px Nyquist not sufficiently tamed vs macro detail: 1px={fmt_1px['35mm 4-Perf']:.4f}, macro={macro_contrast:.4f}"
    )


def test_2d_hue_luma_response_zones_and_invariants():
    """2D Hue×Luma matches 1D when rows are constant, splits shadow vs highlight response, and keeps grays invariant."""
    from film_lab.color_srgb import apply_stock_hue_response, apply_stock_hue_response_params

    # Constant 2D table == 1D vector
    h1 = torch.tensor([0.05, -0.04, 0.12, -0.06, 0.08, -0.03], dtype=torch.float32)
    s1 = torch.tensor([0.10, 0.05, -0.15, 0.20, -0.08, 0.12], dtype=torch.float32)
    l1 = torch.tensor([0.02, -0.03, 0.04, -0.02, -0.05, 0.01], dtype=torch.float32)
    h2 = h1.unsqueeze(1).expand(6, 3).contiguous()
    s2 = s1.unsqueeze(1).expand(6, 3).contiguous()
    l2 = l1.unsqueeze(1).expand(6, 3).contiguous()

    torch.manual_seed(7)
    patch = torch.rand((1, 3, 24, 24), dtype=torch.float32)
    out_1d = apply_stock_hue_response_params(patch, h1, s1, l1)
    out_2d = apply_stock_hue_response_params(patch, h2, s2, l2)
    assert (out_1d - out_2d).abs().max().item() < 1e-6

    # Distinct shadow vs highlight saturation on same hue (reddish patch at dark vs bright)
    zero6 = torch.zeros((6, 3), dtype=torch.float32)
    sat_split = torch.zeros((6, 3), dtype=torch.float32)
    sat_split[0, 0] = -0.45  # desaturate dark reds
    sat_split[0, 2] = +0.45  # boost bright reds
    dark_red = torch.tensor([0.12, 0.03, 0.03], dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, 8, 8)
    bright_red = torch.tensor([0.95, 0.62, 0.62], dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, 8, 8)

    def _chroma(t: torch.Tensor) -> float:
        return float((t[:, 0] - t[:, 1]).mean().item())

    dr_out = apply_stock_hue_response_params(dark_red, zero6, sat_split, zero6)
    br_out = apply_stock_hue_response_params(bright_red, zero6, sat_split, zero6)
    assert _chroma(dr_out) < _chroma(dark_red) * 0.85
    assert _chroma(br_out) > _chroma(bright_red) * 1.15

    # Exact neutral-gray invariance across arbitrary 2D tables
    grays = torch.linspace(0.02, 0.98, 24, dtype=torch.float32).view(1, 1, 24, 1).expand(1, 3, 24, 1).clone()
    g_out = apply_stock_hue_response_params(grays, h2 * 3.0, sat_split, l2 * 2.0)
    assert (g_out - grays).abs().max().item() < 1e-6

    # Loaded 2D Cinema Look preserves neutral grays strictly
    neo = FILM_STOCK_PRESETS["Cinema: Neo-Noir 1999"]
    assert neo.hue_shift_luma is not None and len(neo.hue_shift_luma) == 6
    assert (apply_stock_hue_response(grays, neo) - grays).abs().max().item() < 1e-6


def test_external_json_preset_loader_and_cinema_looks(tmp_path):
    """External JSON presets load safely, reject malformed/escaping entries, and differentiate Cinema Looks."""
    import json
    from film_lab.preset_loader import load_json_stock_presets
    from film_lab.presets import BUILTIN_FILM_STOCK_PRESETS, EXTERNAL_STOCK_PRESETS

    assert len(EXTERNAL_STOCK_PRESETS) >= 8
    expected_looks = {
        "Cinema: Neo-Noir 1999",
        "Cinema: Hong Kong 2000",
        "Cinema: Teal & Orange 2383",
        "Cinema: Desert Amber 2049",
        "Cinema: Nordic Winter",
        "Cinema: Pastel Storybook",
        "Cinema: Tokyo Neon Night",
        "Cinema: Silver Noir (B&W)",
    }
    assert expected_looks.issubset(set(FILM_STOCK_PRESETS.keys()))

    # Verify visual differentiation vs base Kodak Vision3 500T
    scene = torch.rand((1, 48, 48, 3), dtype=torch.float32, generator=torch.Generator().manual_seed(12))
    kw = dict(enable_grain=False, enable_lens_optics=False, enable_halation_gate=False, color_strength=1.0, dither="Off", backend="pytorch")
    base_out = run_film_pipeline_streaming(scene, film_stock="Kodak Vision3 500T", **kw)
    noir_out = run_film_pipeline_streaming(scene, film_stock="Cinema: Neo-Noir 1999", **kw)
    assert (noir_out - base_out).abs().mean().item() * 255.0 > 4.0

    # Custom user directory: 1 valid, 1 malformed JSON, 1 bad shape, 1 overwrite attempt, 1 escaping symlink
    user_dir = tmp_path / "user"
    user_dir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"name": "Escaped Look", "extends": "Kodak Portra 400"}), encoding="utf-8")
    (user_dir / "valid_look.json").write_text(
        json.dumps(
            {
                "schema": "filmlab_look@1.0",
                "name": "User: Test Amber",
                "extends": "Kodak Portra 400",
                "category": "User Looks",
                "overrides": {
                    "tone_contrast": 0.12,
                    "sat_shift_luma": [[0.1, 0.2, 0.0]] * 6,
                },
            }
        ),
        encoding="utf-8",
    )
    (user_dir / "broken.json").write_text("{not valid json", encoding="utf-8")
    (user_dir / "bad_shape.json").write_text(
        json.dumps({"name": "Bad Grid", "overrides": {"hue_shift_luma": [[0.0, 0.1]]}}),
        encoding="utf-8",
    )
    (user_dir / "overwrite_builtin.json").write_text(
        json.dumps({"name": "Kodak Vision3 500T", "extends": "Kodak Portra 400"}),
        encoding="utf-8",
    )
    try:
        (user_dir / "escape.json").symlink_to(outside)
    except OSError:
        pass

    loaded = load_json_stock_presets(BUILTIN_FILM_STOCK_PRESETS, directories=[user_dir])
    assert list(loaded.keys()) == ["User: Test Amber"]
    assert loaded["User: Test Amber"].category == "User Looks"
    assert loaded["User: Test Amber"].sat_shift_luma == ((0.1, 0.2, 0.0),) * 6


def test_coupled_grain_colorimetry_and_cloud_fusion():
    """Grain passes through full stock colorimetry + coupled cloud blur in both Scanner and Print modes."""
    sat_red = torch.tensor([0.75, 0.22, 0.18], dtype=torch.float32).view(1, 1, 1, 3).expand(1, 96, 96, 3).contiguous()
    for mode in ("Scanner (Direct)", "Kodak 2383 Print"):
        out = run_film_pipeline_streaming(
            sat_red,
            film_stock="Kodak Vision3 500T",
            readout_mode=mode,
            enable_grain=True,
            reference_frame_width=1920,
            dither="Off",
            seed=42,
            backend="pytorch",
        )
        r, g, b = out[0, ..., 0], out[0, ..., 1], out[0, ..., 2]
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        yc = y - y.mean()
        rg_pure = (r / r.mean().clamp(min=1e-4)) - (g / g.mean().clamp(min=1e-4))
        rg_pure = rg_pure - rg_pure.mean()
        c2l = (rg_pure.std().item() * y.mean().item()) / max(yc.std().item(), 1e-8)
        lag1_y = (yc[:, :-1] * yc[:, 1:]).mean().item() / max(yc.var().item(), 1e-12)
        # Previously Scanner bypassed _finalize_stock_color (c2l=1.205, lag1_y=0.496)
        # and Print muted dye chroma (c2l=0.050, lag1_y=0.561).
        assert 0.12 < c2l < 0.65, f"{mode}: uncoupled grain chroma/luma={c2l:.3f}"
        assert lag1_y > 0.60, f"{mode}: grain lacks coupled emulsion cloud clumping lag1_y={lag1_y:.3f}"
