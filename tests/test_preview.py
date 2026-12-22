"""Tests for live Fit & 1:1 100%-Crop preview engine across all 4 ComfyUI nodes."""

from __future__ import annotations

import pytest
import torch

from __init__ import NODE_CLASS_MAPPINGS, WEB_DIRECTORY
from film_lab.preview_api import render_option_gallery, render_preview_tensor, render_stock_gallery


def test_web_directory_exported():
    assert WEB_DIRECTORY == "./web"


@pytest.mark.parametrize("node_name", ["FilmLabEmulation"])
def test_preview_fit_and_crop_all_nodes(node_name: str):
    gen = torch.Generator().manual_seed(555)
    img = torch.rand((1, 360, 640, 3), generator=gen, dtype=torch.float32)

    params = {
        "film_stock": "Kodak Vision3 500T",
        "film_format": "35mm 4-Perf",
        "quality": "draft",
        "grain_mode": "dye_clouds",
        "grain_radius": 0.14,
        "grain_dev": 0.20,
        "grain_strength": 0.85,
        "halation_strength": 0.25,
        "color_strength": 0.65,
        "seed": 42,
        "backend": "pytorch",
    }

    fit_out, orig_hw, fit_box = render_preview_tensor(
        img,
        node_class=node_name,
        params=params,
        mode="fit",
        max_fit_size=320,
        backend="pytorch",
    )
    assert orig_hw == (360, 640)
    assert fit_box == (0, 0, 640, 360)
    assert fit_out.shape == (1, 180, 320, 3)
    assert torch.isfinite(fit_out).all()

    crop_out, orig_hw_c, (x0, y0, x1, y1) = render_preview_tensor(
        img,
        node_class=node_name,
        params=params,
        mode="crop",
        cx=0.25,
        cy=0.75,
        crop_size=128,
        backend="pytorch",
    )
    assert orig_hw_c == (360, 640)
    assert (x1 - x0, y1 - y0) == (128, 128)
    assert crop_out.shape == (1, 128, 128, 3)
    assert torch.isfinite(crop_out).all()


def test_preview_bypass_matches_exact_crop():
    gen = torch.Generator().manual_seed(77)
    img = torch.rand((1, 256, 320, 3), generator=gen, dtype=torch.float32)

    raw_crop, _, (x0, y0, x1, y1) = render_preview_tensor(
        img,
        node_class="FilmLabEmulation",
        params={},
        mode="crop",
        cx=0.5,
        cy=0.5,
        crop_size=96,
        bypass=True,
    )
    expected = img[:, y0:y1, x0:x1, :]
    assert (raw_crop - expected).abs().max().item() < 1e-6


def test_crop_uses_original_frame_width_for_grain_scaling():
    """Verify 100% crop on a wide frame keeps full-res format grain scaling, not crop width."""
    img = torch.full((1, 200, 1920, 3), 0.5, dtype=torch.float32)
    params = {
        "film_format": "35mm 4-Perf",
        "enable_grain": True,
        "enable_halation_gate": False,
        "enable_film_color": False,
        "quality": "fast",
        "grain_mode": "luminance",
        "grain_radius": 0.25,
        "grain_dev": 0.0,
        "sigma_filter": 0.0,
        "grain_strength": 1.0,
        "seed": 11,
        "backend": "pytorch",
    }
    crop_out, _, _ = render_preview_tensor(
        img,
        node_class="FilmLabEmulation",
        params=params,
        mode="crop",
        cx=0.5,
        cy=0.5,
        crop_size=128,
    )
    # With rad=0.25 at 1920px (translucent dye clouds, box filter), spatial variance should reflect full-res grain
    small_img = torch.full((1, 128, 128, 3), 0.5, dtype=torch.float32)
    small_out, _, _ = render_preview_tensor(
        small_img,
        node_class="FilmLabEmulation",
        params=params,
        mode="crop",
        cx=0.5,
        cy=0.5,
        crop_size=128,
    )
    assert crop_out.std().item() > 0.075
    assert crop_out.std().item() > small_out.std().item() * 1.25


def test_render_stock_gallery_returns_all_stocks_and_cinema_looks():
    from film_lab.presets import FILM_STOCK_PRESETS

    img = torch.rand((1, 96, 128, 3), dtype=torch.float32)
    items = render_stock_gallery(img, params={"readout_mode": "Scanner (Direct)"}, thumb_width=96)
    assert len(items) == len(FILM_STOCK_PRESETS) >= 32
    categories = {item["category"] for item in items}
    assert {"Cinema Negative", "Still Negative", "Slide / Reversal", "B&W", "Cinema Looks"}.issubset(categories)
    for item in items:
        assert item["data_url"].startswith("data:image/png;base64,")
        assert "grain" in item and "description" in item


@pytest.mark.parametrize(
    ("field_name", "expected_count", "expect_crop"),
    [
        ("film_stock", 32, False),
        ("readout_mode", 6, False),
        ("optics_preset", 9, False),
        ("film_format", 6, True),
        ("illuminant_filter", 5, False),
        ("lens_diffusion_filter", 3, False),
        ("grain_mode", 3, True),
        ("input_space", 15, False),
        ("output_space", 15, False),
    ],
)
def test_render_option_gallery_supports_all_visual_pickers(
    field_name: str,
    expected_count: int,
    expect_crop: bool,
):
    gen = torch.Generator().manual_seed(99)
    img = torch.rand((1, 144, 192, 3), generator=gen, dtype=torch.float32)
    items = render_option_gallery(
        img,
        field_name=field_name,
        params={"readout_mode": "Scanner (Direct)", "backend": "pytorch"},
        thumb_width=96,
    )
    assert len(items) == expected_count
    for item in items:
        assert item["name"]
        assert item["category"]
        assert item["subtitle"]
        assert item["is_crop"] is expect_crop
        assert item["data_url"].startswith("data:image/png;base64,")


def test_render_option_gallery_rejects_unknown_field():
    img = torch.rand((1, 64, 64, 3), dtype=torch.float32)
    with pytest.raises(ValueError, match="Unsupported gallery field"):
        render_option_gallery(img, field_name="nonexistent_selector")


def test_load_source_image_blocks_path_traversal(tmp_path, monkeypatch):
    import sys
    import types
    from film_lab.preview_api import _load_source_image

    fake_fp = types.ModuleType("folder_paths")
    fake_fp.get_directory_by_type = lambda _t: str(tmp_path)
    monkeypatch.setitem(sys.modules, "folder_paths", fake_fp)

    with pytest.raises(ValueError, match="Invalid source path"):
        _load_source_image({"filename": "../etc/passwd", "type": "input"})


def test_web_subdir_modules_do_not_use_broken_scripts_imports():
    """Modules inside web/filmlab/ must never import ../../scripts/* (resolves to 404 /extensions/scripts/* in ComfyUI)."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    entry = (root / "web" / "filmlab_preview.js").read_text(encoding="utf-8")
    assert '../../scripts/app.js' in entry
    assert '../../scripts/api.js' in entry

    sub_files = sorted((root / "web" / "filmlab").glob("*.js"))
    assert len(sub_files) >= 5
    for js_file in sub_files:
        text = js_file.read_text(encoding="utf-8")
        assert "scripts/app.js" not in text, f"{js_file.name} imports scripts/app.js"
        assert "scripts/api.js" not in text, f"{js_file.name} imports scripts/api.js"


def test_preview_nan_sanitization_and_gpu_render_lock():
    """_tensor_to_png_bytes sanitizes NaN/Inf cleanly and GPU route serialization lock exists."""
    from film_lab import preview_api

    assert hasattr(preview_api, "_GPU_RENDER_LOCK")
    bad = torch.tensor(
        [[[[float("nan"), float("inf"), float("-inf")], [0.2, 0.5, 0.8]]]],
        dtype=torch.float32,
    )
    png_bytes = preview_api._tensor_to_png_bytes(bad)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_load_source_image_fallbacks_to_output_folder_and_preserves_security(tmp_path, monkeypatch):
    """When ComfyUI LoadVideo reports type='input' for an [output] video, fallback safely finds it in output/."""
    import sys
    import types
    from film_lab import preview_api

    dirs = {}
    for folder_type in ("input", "output", "temp"):
        d = tmp_path / folder_type
        d.mkdir(parents=True, exist_ok=True)
        dirs[folder_type] = str(d)

    clip = tmp_path / "output" / "video" / "clip.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"stub-mp4")

    fake_fp = types.ModuleType("folder_paths")
    fake_fp.get_directory_by_type = lambda t: dirs.get(t)
    monkeypatch.setitem(sys.modules, "folder_paths", fake_fp)

    seen_paths = []
    monkeypatch.setattr(preview_api, "_load_first_video_frame_pil", lambda p: seen_paths.append(p) or object())
    monkeypatch.setattr(preview_api, "_pil_to_tensor_bhwc", lambda _img: torch.full((1, 16, 16, 3), 0.25))

    out = preview_api._load_source_image({"filename": "clip.mp4", "subfolder": "video", "type": "input"})
    assert out.shape == (1, 16, 16, 3)
    assert len(seen_paths) == 1 and seen_paths[0].replace("\\", "/").endswith("output/video/clip.mp4")

    with pytest.raises(ValueError, match="Invalid source path"):
        preview_api._load_source_image({"filename": "../output/video/clip.mp4", "subfolder": "", "type": "input"})


def test_js_fetch_uses_partial_execution_targets_and_prompt_id_guard():
    """Fetch must pass partialExecutionTargets in queuePrompt's 3rd options arg so SaveVideo never runs."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    bridge = (root / "web" / "filmlab" / "node_bridge.js").read_text(encoding="utf-8")
    entry = (root / "web" / "filmlab_preview.js").read_text(encoding="utf-8")

    assert "partialExecutionTargets" in bridge
    assert "partial_execution_targets" not in bridge
    assert "execution_success" in entry
    assert "execution_cached" in entry
    assert "_filmlabOnAncestorExecuted" in entry
    assert "_filmlabOnExecutionComplete" in entry
    assert "_filmlabFetchNodeId" in entry


def test_js_fetch_graph_builder_unit_tests():
    """Run Node unit tests for web/filmlab/fetch_graph.js when Node.js is available."""
    import shutil
    import subprocess
    from pathlib import Path

    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node not installed")
    root = Path(__file__).resolve().parent.parent
    res = subprocess.run(
        [node_bin, str(root / "tests" / "test_fetch_graph.mjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
