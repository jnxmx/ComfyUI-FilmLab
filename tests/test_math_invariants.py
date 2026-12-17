"""Mathematical invariants, exposure conservation, chunking, and ComfyUI node smoke tests."""

from __future__ import annotations

import pytest
import torch

from __init__ import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from film_lab.color_srgb import (
    compress_highlights,
    expand_highlights,
    from_linear,
    to_linear,
)
from film_lab.dispatch import render_stochastic_grain, run_film_pipeline_streaming
from film_lab.optics import apply_halation_and_bloom
from film_lab.presets import FILM_STOCK_PRESETS, GRAIN_MODES
from nodes import FilmLabEmulation


def test_transfer_roundtrip_exact():
    x = torch.linspace(0.0, 1.0, 4096, dtype=torch.float32).view(1, 1, 64, 64).expand(1, 3, 64, 64)
    for space, tol in (("sRGB", 1e-6), ("Rec.709", 5e-4), ("Linear", 1e-6)):
        rt = from_linear(to_linear(x, space), space)
        err = (rt - x).abs().max().item()
        assert err < tol, f"{space} roundtrip max error {err}"


@pytest.mark.parametrize("strength", [0.0, 0.5, 1.0, 2.5])
def test_highlight_expand_compress_roundtrip(strength: float):
    x = torch.linspace(0.0, 1.0, 2048, dtype=torch.float32).view(1, 1, 32, 64).expand(1, 3, 32, 64)
    expanded = expand_highlights(x, strength)
    compressed = compress_highlights(expanded, strength)
    err = (compressed - x).abs().max().item()
    assert err < 1e-5, f"Highlight expand/compress roundtrip error {err} at strength={strength}"


@pytest.mark.parametrize("rad,dev", [(0.05, 0.0), (0.12, 0.25), (0.35, 0.45)])
def test_grain_exposure_preservation(rad: float, dev: float):
    """Verify E[grain(u)] == u across a 10-step ramp (ChickenDream truncated log-normal fix)."""
    levels = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    patch_h, patch_w = (64, 64) if rad >= 0.3 else (48, 48)
    drifts = []

    for idx, val in enumerate(levels):
        u = torch.full((1, 1, patch_h, patch_w), val, dtype=torch.float32)
        out = render_stochastic_grain(
            u,
            grain_radius=rad,
            grain_dev=dev,
            sigma_filter=0.45,
            quality="high",
            grain_mode="luminance",
            grain_strength=1.0,
            film_format="Custom (Pixels)",
            seed=1000 + idx,
            backend="pytorch",
        )
        drift = abs(out.mean().item() - val)
        drifts.append(drift)

    max_drift = max(drifts)
    mean_drift = sum(drifts) / len(drifts)
    assert mean_drift < 0.006, f"Mean exposure drift {mean_drift:.5f} too high (rad={rad}, dev={dev})"
    assert max_drift < 0.020, f"Max exposure drift {max_drift:.5f} too high (rad={rad}, dev={dev})"


def test_luminance_mode_preserves_chromaticity():
    """Luminance mode must preserve RGB chromaticity ratios without color cast."""
    base_rgb = torch.tensor([0.80, 0.25, 0.10], dtype=torch.float32).view(1, 3, 1, 1)
    img = base_rgb.expand(1, 3, 64, 64).clone()

    out = render_stochastic_grain(
        img,
        grain_radius=0.14,
        grain_dev=0.25,
        sigma_filter=0.45,
        quality="balanced",
        grain_mode="luminance",
        grain_strength=1.0,
        film_format="Custom (Pixels)",
        seed=42,
        backend="pytorch",
    )
    # Chromaticity ratio R/G and B/G should match input exactly wherever grain > 0
    eps = 1e-4
    valid = out[:, 1] > eps
    ratio_rg = (out[:, 0][valid] / out[:, 1][valid]) - (0.80 / 0.25)
    ratio_bg = (out[:, 2][valid] / out[:, 1][valid]) - (0.10 / 0.25)
    assert ratio_rg.abs().max().item() < 1e-4
    assert ratio_bg.abs().max().item() < 1e-4


def test_zero_strength_identity():
    gen = torch.Generator().manual_seed(7)
    images = torch.rand((2, 64, 64, 3), generator=gen, dtype=torch.float32)

    x_bchw = images.permute(0, 3, 1, 2).contiguous()
    out_g = render_stochastic_grain(x_bchw, grain_strength=0.0, backend="pytorch")
    assert (out_g - x_bchw).abs().max().item() < 1e-6

    node_studio = FilmLabEmulation()
    (out_s,) = node_studio.emulate_film(
        images,
        film_stock="Clean (Grain Only)",
        grain_strength=0.0,
        halation_strength=0.0,
        color_strength=0.0,
        highlight_expansion=0.0,
        bloom_strength=0.0,
        turbidity_strength=0.0,
        veiling_glare=0.0,
        pre_mtf_blur=0.0,
        gate_weave=0.0,
        scanner_acutance=0.0,
        dither="Off",
        backend="pytorch",
    )
    assert (out_s - images).abs().max().item() < 1e-5

    (out_off,) = node_studio.emulate_film(
        images,
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=False,
        backend="pytorch",
    )
    assert (out_off - images).abs().max().item() < 1e-6


def test_video_chunking_equivalence():
    """Chunking a video batch must yield bit-identical output (including Gate Weave & grain seeds)."""
    gen = torch.Generator().manual_seed(99)
    video = torch.rand((6, 64, 80, 3), generator=gen, dtype=torch.float32)

    common = dict(
        film_stock="Kodak Vision3 500T",
        film_format="Custom (Pixels)",
        quality="fast",
        grain_mode="dye_clouds",
        grain_radius=0.14,
        grain_dev=0.20,
        grain_strength=0.85,
        halation_strength=0.30,
        gate_weave=0.35,
        color_strength=0.65,
        dither="8-bit",
        seed=777,
        temporal_seed="per_frame",
        backend="pytorch",
    )
    out_c2 = run_film_pipeline_streaming(video, chunk_size=2, **common)
    out_c6 = run_film_pipeline_streaming(video, chunk_size=6, **common)
    diff = (out_c2 - out_c6).abs()
    err = float(diff.max().item())
    if torch.cuda.is_available():
        mean_err = float(diff.mean().item())
        p999 = float(torch.quantile(diff.flatten(), 0.999).item())
        assert mean_err < 1e-5, f"CUDA chunking systemic mean drift={mean_err}"
        assert p999 < 5e-4, f"CUDA chunking p999 error={p999}"
        assert err < 5e-3, f"Chunking mismatch max error={err}"
    else:
        assert err < 1e-5, f"Chunking mismatch max error={err}"


def test_alpha_and_mask_preservation():
    gen = torch.Generator().manual_seed(123)
    rgba = torch.rand((2, 64, 64, 4), generator=gen, dtype=torch.float32)
    mask = torch.zeros((2, 64, 64), dtype=torch.float32)
    mask[:, :, 32:] = 1.0

    out = run_film_pipeline_streaming(
        rgba,
        mask=mask,
        film_stock="Kodak Portra 400",
        quality="fast",
        grain_strength=0.9,
        halation_strength=0.3,
        gate_weave=0.0,
        dither="Off",
        backend="pytorch",
    )
    assert out.shape == rgba.shape
    assert (out[..., 3] - rgba[..., 3]).abs().max().item() < 1e-6
    assert (out[:, :, :32, :3] - rgba[:, :, :32, :3]).abs().max().item() < 1e-6
    assert (out[:, :, 32:, :3] - rgba[:, :, 32:, :3]).abs().mean().item() > 0.005


def test_all_nodes_smoke_and_presets():
    assert set(NODE_CLASS_MAPPINGS.keys()) == {
        "FilmLabEmulation",
        "FilmLabPreviewFetch",
        "FilmLabLoadVideoFrame",
    }
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == set(NODE_CLASS_MAPPINGS.keys())

    for cls in NODE_CLASS_MAPPINGS.values():
        schema = cls.INPUT_TYPES()
        assert "required" in schema
        assert hasattr(cls, "RETURN_TYPES")
        assert hasattr(cls, "FUNCTION")

    gen = torch.Generator().manual_seed(321)
    images = torch.rand((2, 64, 80, 3), generator=gen, dtype=torch.float32)

    studio = FilmLabEmulation()
    for stock_name in FILM_STOCK_PRESETS:
        (res,) = studio.emulate_film(
            images,
            film_stock=stock_name,
            quality="draft",
            grain_mode="dye_clouds",
            backend="pytorch",
        )
        assert res.shape == images.shape
        assert torch.isfinite(res).all()
        assert res.min().item() >= 0.0 and res.max().item() <= 1.0

    for mode in GRAIN_MODES:
        (res,) = studio.emulate_film(
            images,
            quality="draft",
            grain_mode=mode,
            augment_radius_jitter=0.1,
            enable_halation_gate=False,
            enable_film_color=False,
            backend="pytorch",
        )
        assert res.shape == images.shape
        assert torch.isfinite(res).all()


def test_calibrated_halation_visible_halo_on_srgb_highlights():
    """Calibrated perceptual halation threshold (0.55) creates visible red-orange halo around 0.85 sRGB highlights."""
    img = torch.full((1, 96, 96, 3), 0.05, dtype=torch.float32)
    img[:, 36:60, 36:60, :] = 0.85  # Bright sRGB square (linear ~0.69)

    studio = FilmLabEmulation()
    (no_hal,) = studio.emulate_film(
        img,
        enable_grain=False,
        enable_halation_gate=False,
        enable_film_color=False,
        backend="pytorch",
    )
    (with_hal,) = studio.emulate_film(
        img,
        enable_grain=False,
        enable_halation_gate=True,
        enable_film_color=False,
        halation_strength=0.60,
        halation_radius=28.0,
        halation_threshold=0.55,
        bloom_strength=0.0,
        turbidity_strength=0.0,
        veiling_glare=0.0,
        pre_mtf_blur=0.0,
        gate_weave=0.0,
        scanner_acutance=0.0,
        backend="pytorch",
    )
    # Sample adjacent ring outside bright square (rows 28:35, cols 36:60)
    ring_diff = (with_hal[:, 28:35, 36:60, :] - no_hal[:, 28:35, 36:60, :]).mean(dim=(0, 1, 2))
    assert ring_diff[0].item() > 0.02, f"Expected visible red halo bleed, got {ring_diff[0].item():.4f}"
    assert ring_diff[0].item() > ring_diff[2].item() * 3.0


def test_halation_flat_field_neutrality_no_global_red_cast():
    """Uniform flat fields (black, gray, white) must have zero red cast while contrast edges retain rich halation."""
    # 1. Direct apply_halation_and_bloom on uniform linear patches
    configs = [
        dict(halation_strength=0.28, halation_threshold=0.62, halation_aura=0.25, bloom_strength=0.06),
        dict(halation_strength=1.10, halation_threshold=0.62, halation_aura=0.25, bloom_strength=0.0),
        dict(halation_strength=0.85, halation_threshold=0.52, halation_aura=0.75, bloom_strength=0.24),
        dict(halation_strength=0.85, halation_threshold=0.0, halation_aura=0.50, bloom_strength=0.25),
    ]
    for srgb_val in (0.0, 0.25, 0.46, 0.70, 0.95):
        x_lin = to_linear(torch.full((1, 3, 64, 64), srgb_val, dtype=torch.float32), "sRGB")
        for cfg in configs:
            out = apply_halation_and_bloom(x_lin, halation_radius=28.0, **cfg)
            diff = (out - x_lin).abs().max().item()
            assert diff < 1e-4, f"Flat-field halation leaked {diff:.6f} at sRGB={srgb_val}, cfg={cfg}"

    # 2. Full pipeline comparison: halation=0.0 vs Night Neon halation (0.85) on uniform frames
    for stock in ("Kodak Vision3 500T", "CineStill 800T (Remjet Off)"):
        for srgb_val in (0.05, 0.46, 0.85):
            img = torch.full((1, 64, 64, 3), srgb_val, dtype=torch.float32)
            common = dict(
                film_stock=stock,
                optics_preset="Custom (Manual)",
                enable_grain=False,
                enable_halation_gate=True,
                enable_film_color=True,
                diffusion_strength=0.0,
                turbidity_strength=0.0,
                veiling_glare=0.0,
                lens_vignette=0.0,
                gate_weave=0.0,
                film_breath=0.0,
                film_damage=0.0,
                callier_factor=0.0,
                scanner_acutance=0.0,
                halation_radius=44.0,
                halation_aura=0.75,
                halation_threshold=0.52,
                bloom_strength=0.0,
                dither="Off",
                backend="pytorch",
            )
            no_hal = run_film_pipeline_streaming(img, halation_strength=0.0, **common)
            with_hal = run_film_pipeline_streaming(img, halation_strength=0.85, **common)
            diff = (with_hal - no_hal).abs().max().item()
            assert diff < 1e-3, f"Full pipeline flat-field cast {diff:.6f} for {stock} at sRGB={srgb_val}"

    # 3. Bright square on dark background: center stays neutral while dark ring gets red-orange halo
    scene = torch.full((1, 3, 96, 96), 0.15, dtype=torch.float32)
    scene[:, :, 36:60, 36:60] = 0.94
    scene_lin = to_linear(scene, "sRGB")
    hal_lin = apply_halation_and_bloom(
        scene_lin,
        halation_strength=0.85,
        halation_radius=28.0,
        halation_threshold=0.52,
        halation_aura=0.50,
        bloom_strength=0.0,
    )
    hal_srgb = from_linear(hal_lin.clamp(0.0, 1.0), "sRGB")
    center_rb = abs(hal_srgb[0, 0, 48, 48].item() - hal_srgb[0, 2, 48, 48].item())
    assert center_rb < 1e-3, f"Bright square center tinted (|R-B|={center_rb:.5f})"
    ring_delta = (hal_srgb[:, :, 28:35, 36:60] - scene[:, :, 28:35, 36:60]).mean(dim=(0, 2, 3))
    assert ring_delta[0].item() > 0.04, f"Expected strong red halo on edge, got {ring_delta[0].item():.4f}"
    assert ring_delta[0].item() > 3.0 * ring_delta[2].item(), f"Expected red-orange halo spectrum, got {ring_delta.tolist()}"
