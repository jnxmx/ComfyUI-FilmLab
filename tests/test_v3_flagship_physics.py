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
from film_lab.dispatch import run_film_pipeline_streaming
from film_lab.optics import apply_halation_and_bloom, apply_lens_diffusion, apply_lens_vignette
from film_lab.presets import FILM_STOCK_PRESETS
from film_lab.preview_api import cache_input_tensor, render_preview_tensor
from film_lab.spectral import ILLUMINANT_FILTERS, READOUT_MODES
from nodes import FilmLabEmulation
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


def test_all_12_stocks_and_collapsed_advanced_schema(monkeypatch: pytest.MonkeyPatch):
    """Ensure 24 distinct stocks + 6 readouts are valid, output node flags are set, and collapsed UI stays concise."""
    assert len(FILM_STOCK_PRESETS) == 24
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
