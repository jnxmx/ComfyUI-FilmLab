"""Tests for V3 dual-type IMAGE/VIDEO support, custom UI key, and video source preview decoding."""

from __future__ import annotations

import importlib
import os
import sys
import types
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from film_lab import preview_api
from nodes import _common


def _install_comfy_api_stub(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Install a minimal `comfy_api.latest` stub into `sys.modules` for testing without ComfyUI."""

    @dataclass
    class _VideoComponents:
        images: torch.Tensor
        audio: Any = None
        frame_rate: Any = 24

    class _FakeVideo:
        def __init__(
            self,
            components: _VideoComponents,
            bit_depth: int = 8,
            color_space: str = "sRGB",
        ) -> None:
            self._components = components
            self._bit_depth = bit_depth
            self._color_space = color_space

        def get_components(self) -> _VideoComponents:
            return self._components

        def get_bit_depth(self) -> int:
            return self._bit_depth

        def get_color_space(self) -> str:
            return self._color_space

    class _Schema:
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _NodeOutput:
        def __init__(self, *args: Any, ui: Any = None) -> None:
            self.args = args
            self.ui = ui

    class _InputType:
        @classmethod
        def Input(cls, id_name: str, **kwargs: Any) -> dict[str, Any]:
            return {"kind": cls.__name__, "id": id_name, **kwargs}

    class _MatchTemplate:
        def __init__(self, id_name: str, allowed_types: list[Any]) -> None:
            self.id = id_name
            self.allowed_types = list(allowed_types)

    class _MatchType:
        Template = _MatchTemplate

        @staticmethod
        def Input(id_name: str, template: _MatchTemplate, **kwargs: Any) -> dict[str, Any]:
            return {"kind": "MatchType", "id": id_name, "template": template, **kwargs}

        @staticmethod
        def Output(template: _MatchTemplate, **kwargs: Any) -> dict[str, Any]:
            return {"kind": "MatchTypeOutput", "template": template, **kwargs}

    class _ImageType:
        @staticmethod
        def Output(**kwargs: Any) -> dict[str, Any]:
            return {"kind": "ImageOutput", **kwargs}

    class _IO:
        ComfyNode = object
        Schema = _Schema
        NodeOutput = _NodeOutput
        Image = _ImageType
        Video = object()
        MatchType = _MatchType
        Mask = type("Mask", (_InputType,), {})
        Combo = type("Combo", (_InputType,), {})
        String = type("String", (_InputType,), {})
        Float = type("Float", (_InputType,), {})
        Int = type("Int", (_InputType,), {})
        Boolean = type("Boolean", (_InputType,), {})

    class _InputImpl:
        @staticmethod
        def VideoFromComponents(
            components: _VideoComponents,
            bit_depth: int = 8,
            color_space: str = "sRGB",
        ) -> _FakeVideo:
            return _FakeVideo(components, bit_depth=bit_depth, color_space=color_space)

    class _Types:
        VideoComponents = _VideoComponents

    latest = types.ModuleType("comfy_api.latest")
    latest.io = _IO
    latest.InputImpl = _InputImpl
    latest.Types = _Types
    latest.ComfyExtension = object
    latest._FakeVideo = _FakeVideo

    pkg = types.ModuleType("comfy_api")
    pkg.latest = latest

    monkeypatch.setitem(sys.modules, "comfy_api", pkg)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", latest)
    return latest


def _install_pil_and_folder_paths_stub(
    monkeypatch: pytest.MonkeyPatch, temp_dir: str, input_dir: str = ""
) -> None:
    class _FakePILImage:
        def __init__(self, width: int, height: int, data: bytes) -> None:
            self.width = width
            self.height = height
            self.data = data

        def convert(self, _mode: str) -> "_FakePILImage":
            return self

        def tobytes(self) -> bytes:
            return self.data

        def save(self, path: str, **_kwargs: Any) -> None:
            with open(path, "wb") as f:
                f.write(b"PNG_STUB:" + self.data[:16])

    class _ImageMod:
        @staticmethod
        def frombytes(_mode: str, size: tuple[int, int], data: bytes) -> _FakePILImage:
            w, h = size
            return _FakePILImage(w, h, data)

        @staticmethod
        def open(_src: Any) -> _FakePILImage:
            return _FakePILImage(8, 8, bytes([128] * (8 * 8 * 3)))

    class _ImageOpsMod:
        @staticmethod
        def exif_transpose(img: Any) -> Any:
            return img

    pil_pkg = types.ModuleType("PIL")
    pil_pkg.Image = _ImageMod
    pil_pkg.ImageOps = _ImageOpsMod

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_temp_directory = lambda: temp_dir
    folder_paths.get_directory_by_type = lambda t: input_dir if t == "input" else None

    monkeypatch.setitem(sys.modules, "PIL", pil_pkg)
    monkeypatch.setitem(sys.modules, "PIL.Image", _ImageMod)
    monkeypatch.setitem(sys.modules, "PIL.ImageOps", _ImageOpsMod)
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)


def test_save_temp_preview_ui_uses_custom_key_not_images(monkeypatch: pytest.MonkeyPatch, tmp_path):
    _install_pil_and_folder_paths_stub(monkeypatch, str(tmp_path))
    img = torch.rand((1, 16, 16, 3), dtype=torch.float32)

    ui_payload = _common.save_temp_preview_ui(img)
    assert ui_payload is not None
    assert "filmlab_preview" in ui_payload
    assert "images" not in ui_payload
    entry = ui_payload["filmlab_preview"][0]
    assert entry["type"] == "temp"
    assert os.path.isfile(os.path.join(tmp_path, entry["filename"]))


def test_execute_on_media_image_and_video(monkeypatch: pytest.MonkeyPatch, tmp_path):
    latest = _install_comfy_api_stub(monkeypatch)
    _install_pil_and_folder_paths_stub(monkeypatch, str(tmp_path))

    # 1. IMAGE input
    frames = torch.full((2, 16, 16, 3), 0.25, dtype=torch.float32)
    out_img, ui_img = _common.execute_on_media(frames, lambda x: x * 2.0)
    assert isinstance(out_img, torch.Tensor)
    assert torch.allclose(out_img, torch.full_like(frames, 0.5))
    assert ui_img is not None and "filmlab_preview" in ui_img

    # 2. VIDEO input preserves audio, frame_rate, bit_depth, color_space
    audio_obj = {"waveform": "stub_audio"}
    comp = latest.Types.VideoComponents(images=frames, audio=audio_obj, frame_rate=29.97)
    in_video = latest.InputImpl.VideoFromComponents(comp, bit_depth=10, color_space="BT709")

    out_vid, ui_vid = _common.execute_on_media(in_video, lambda x: (x + 0.25).clamp(0.0, 1.0))
    assert not isinstance(out_vid, torch.Tensor)
    assert hasattr(out_vid, "get_components")
    assert out_vid.get_bit_depth() == 10
    assert out_vid.get_color_space() == "BT709"
    out_comp = out_vid.get_components()
    assert out_comp.audio is audio_obj
    assert out_comp.frame_rate == pytest.approx(29.97)
    assert torch.allclose(out_comp.images, torch.full_like(frames, 0.5))
    assert ui_vid is not None and "filmlab_preview" in ui_vid

    # 3. Invalid input
    with pytest.raises(TypeError):
        _common.execute_on_media("not_media", lambda x: x)


def test_v3_nodes_schema_and_dual_media_execution(monkeypatch: pytest.MonkeyPatch, tmp_path):
    latest = _install_comfy_api_stub(monkeypatch)
    _install_pil_and_folder_paths_stub(monkeypatch, str(tmp_path))

    # Ensure clean import of nodes.v3_nodes under stubbed comfy_api.latest
    sys.modules.pop("nodes.v3_nodes", None)
    v3_mod = importlib.import_module("nodes.v3_nodes")
    try:
        assert len(v3_mod.V3_NODES) == 3

        gen = torch.Generator().manual_seed(101)
        frames = torch.rand((2, 32, 48, 3), generator=gen, dtype=torch.float32)
        audio_obj = {"waveform": "audio_track"}
        comp = latest.Types.VideoComponents(images=frames, audio=audio_obj, frame_rate=24.0)
        in_video = latest.InputImpl.VideoFromComponents(comp, bit_depth=8, color_space="sRGB")

        node_cls = v3_mod.FilmLabEmulationV3
        schema = node_cls.define_schema()
        assert schema.node_id == "FilmLabEmulation"
        assert schema.inputs[0]["kind"] == "MatchType"
        assert schema.inputs[0]["id"] == "images"
        assert schema.inputs[0]["template"].allowed_types == [latest.io.Image, latest.io.Video]
        assert schema.outputs[0]["kind"] == "MatchTypeOutput"
        assert schema.outputs[0]["template"] is schema.inputs[0]["template"]

        input_ids = [inp["id"] for inp in schema.inputs]
        assert "enable_grain" in input_ids
        assert "enable_halation_gate" in input_ids
        assert "enable_film_color" in input_ids
        assert "augment_radius_jitter" in input_ids
        # Only `mask` should carry optional=True so ComfyUI preserves section ordering
        optional_ids = [inp["id"] for inp in schema.inputs if inp.get("optional")]
        assert optional_ids == ["mask"]
        assert input_ids.index("enable_grain") < input_ids.index("quality")
        assert input_ids.index("backend") < input_ids.index("enable_halation_gate")
        assert input_ids.index("enable_halation_gate") < input_ids.index("halation_strength")
        assert input_ids.index("scanner_acutance") < input_ids.index("enable_film_color")
        assert input_ids.index("enable_film_color") < input_ids.index("film_stock")
        assert input_ids.index("film_stock") < input_ids.index("dither")

        # Run with IMAGE input
        res_img = node_cls.execute(images=frames)
        out_t = res_img.args[0]
        assert isinstance(out_t, torch.Tensor)
        assert out_t.shape == frames.shape
        assert torch.isfinite(out_t).all()
        assert res_img.ui is not None and "filmlab_preview" in res_img.ui

        # Run with VIDEO input
        res_vid = node_cls.execute(images=in_video)
        out_v = res_vid.args[0]
        assert hasattr(out_v, "get_components")
        out_vc = out_v.get_components()
        assert out_vc.audio is audio_obj
        assert out_vc.frame_rate == 24.0
        assert out_vc.images.shape == frames.shape
        assert torch.isfinite(out_vc.images).all()
        assert res_vid.ui is not None and "filmlab_preview" in res_vid.ui
    finally:
        sys.modules.pop("nodes.v3_nodes", None)


def test_filmlab_preview_fetch_v3_slices_batch_and_video_fast_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    latest = _install_comfy_api_stub(monkeypatch)
    _install_pil_and_folder_paths_stub(monkeypatch, str(tmp_path))

    class _FakeFrame:
        def to_image(self) -> Any:
            pil_mod = sys.modules["PIL.Image"]
            return pil_mod.frombytes("RGB", (8, 6), bytes([32, 96, 160] * (8 * 6)))

    class _FakeContainer:
        def __enter__(self) -> "_FakeContainer":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def decode(self, video: int = 0) -> list[_FakeFrame]:
            assert video == 0
            return [_FakeFrame()]

    fake_av = types.ModuleType("av")
    fake_av.open = lambda _src: _FakeContainer()
    monkeypatch.setitem(sys.modules, "av", fake_av)

    sys.modules.pop("nodes.v3_nodes", None)
    v3_mod = importlib.import_module("nodes.v3_nodes")
    try:
        fetch_cls = v3_mod.FilmLabPreviewFetchV3
        schema = fetch_cls.define_schema()
        assert schema.node_id == "FilmLabPreviewFetch"
        assert schema.is_dev_only is True
        assert schema.is_output_node is True
        assert schema.outputs == []
        assert schema.inputs[0]["template"].allowed_types == [latest.io.Image, latest.io.Video]

        # 1. Batch IMAGE [8, 64, 64, 3]: only frame 0 cached pixel-for-pixel, no `images` UI key
        preview_api._TENSOR_CACHE.clear()
        batch = torch.rand((8, 64, 64, 3), dtype=torch.float32)
        res_batch = fetch_cls.execute(images=batch, input_space="HDR")
        assert res_batch.ui is not None
        assert "filmlab_preview" in res_batch.ui
        assert "images" not in res_batch.ui
        cid = res_batch.ui["filmlab_preview"][0]["input_cache_id"]
        cached_frame0 = preview_api._tensor_cache_get(cid)
        assert cached_frame0 is not None
        assert cached_frame0.shape == (1, 64, 64, 3)
        assert torch.allclose(cached_frame0[0], batch[0], atol=1e-6)

        # 2. VideoFromFile-like stub: uses get_stream_source() without calling get_components()
        vid_file = tmp_path / "demo.mp4"
        vid_file.write_bytes(b"mp4-bytes")

        class _VideoFileStub:
            def get_stream_source(self) -> str:
                return str(vid_file)

            def get_color_space(self) -> str:
                return "sRGB"

            def get_components(self) -> Any:
                raise AssertionError("must not decode full video!")

        res_vid = fetch_cls.execute(images=_VideoFileStub(), input_space="Auto (Detect)")
        assert res_vid.ui is not None and "filmlab_preview" in res_vid.ui
        vid_cid = res_vid.ui["filmlab_preview"][0]["input_cache_id"]
        vid_frame0 = preview_api._tensor_cache_get(vid_cid)
        assert vid_frame0 is not None
        assert vid_frame0.shape == (1, 6, 8, 3)
        assert torch.isclose(vid_frame0[0, 0, 0, 1], torch.tensor(96.0 / 255.0), atol=1e-4)
    finally:
        sys.modules.pop("nodes.v3_nodes", None)


def test_filmlab_load_video_frame_v3_schema_and_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    _install_comfy_api_stub(monkeypatch)
    output_dir = tmp_path / "output"
    input_dir = tmp_path / "input"
    temp_dir = tmp_path / "temp"
    (output_dir / "video").mkdir(parents=True)
    input_dir.mkdir(parents=True)
    temp_dir.mkdir(parents=True)

    clip = output_dir / "video" / "ComfyUI_00084_.mp4"
    clip.write_bytes(b"mp4-stub")

    _install_pil_and_folder_paths_stub(monkeypatch, str(temp_dir), str(input_dir))
    dirs = {"input": str(input_dir), "output": str(output_dir), "temp": str(temp_dir)}
    sys.modules["folder_paths"].get_directory_by_type = lambda t: dirs.get(t)

    class _FakeFrame:
        def to_image(self) -> Any:
            pil_mod = sys.modules["PIL.Image"]
            return pil_mod.frombytes("RGB", (10, 8), bytes([48, 112, 200] * (10 * 8)))

    class _FakeContainer:
        def __enter__(self) -> "_FakeContainer":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def decode(self, video: int = 0) -> list[_FakeFrame]:
            assert video == 0
            return [_FakeFrame()]

    fake_av = types.ModuleType("av")
    fake_av.open = lambda p: _FakeContainer() if os.path.realpath(p) == os.path.realpath(clip) else None
    monkeypatch.setitem(sys.modules, "av", fake_av)

    sys.modules.pop("nodes.v3_nodes", None)
    v3_mod = importlib.import_module("nodes.v3_nodes")
    try:
        loader_cls = v3_mod.FilmLabLoadVideoFrameV3
        schema = loader_cls.define_schema()
        assert schema.node_id == "FilmLabLoadVideoFrame"
        assert schema.is_dev_only is True
        assert schema.is_output_node is False

        out = loader_cls.execute(file="video/ComfyUI_00084_.mp4 [output]")
        assert out.ui is None
        frame0 = out.args[0]
        assert isinstance(frame0, torch.Tensor)
        assert frame0.shape == (1, 8, 10, 3)
        assert torch.isclose(frame0[0, 0, 0, 2], torch.tensor(200.0 / 255.0), atol=1e-4)

        fp = loader_cls.fingerprint_inputs(file="video/ComfyUI_00084_.mp4 [output]")
        assert fp[0] == os.path.realpath(clip)

        # Verify path traversal containment even when folder_paths.get_annotated_filepath is permissive
        outside = tmp_path / "secret.mp4"
        outside.write_bytes(b"secret")
        sys.modules["folder_paths"].get_annotated_filepath = lambda raw: str(outside)
        with pytest.raises(ValueError, match="Invalid source path"):
            preview_api.resolve_annotated_media_path("/etc/passwd")
        with pytest.raises(ValueError, match="Invalid source path"):
            preview_api.resolve_annotated_media_path("../../secret.mp4")
    finally:
        sys.modules.pop("nodes.v3_nodes", None)


def test_load_source_image_decodes_video_file_first_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    input_dir = tmp_path / "input"
    temp_dir = tmp_path / "temp"
    input_dir.mkdir()
    temp_dir.mkdir()
    video_path = input_dir / "clip.mp4"
    video_path.write_bytes(b"fake_mp4")

    _install_pil_and_folder_paths_stub(monkeypatch, str(temp_dir), str(input_dir))

    class _FakeFrame:
        def to_image(self) -> Any:
            pil_mod = sys.modules["PIL.Image"]
            return pil_mod.frombytes("RGB", (6, 4), bytes([64, 128, 192] * (6 * 4)))

    class _FakeContainer:
        def __enter__(self) -> "_FakeContainer":
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def decode(self, video: int = 0) -> list[_FakeFrame]:
            assert video == 0
            return [_FakeFrame()]

    fake_av = types.ModuleType("av")
    fake_av.open = lambda _path: _FakeContainer()
    monkeypatch.setitem(sys.modules, "av", fake_av)

    # Clear source cache before loading
    preview_api._SOURCE_CACHE.clear()
    tensor = preview_api._load_source_image({"filename": "clip.mp4", "subfolder": "", "type": "input"})
    assert tensor.shape == (1, 4, 6, 3)
    assert tensor.dtype == torch.float32
    assert torch.isclose(tensor[0, 0, 0, 0], torch.tensor(64.0 / 255.0), atol=1e-4)
    assert torch.isclose(tensor[0, 0, 0, 1], torch.tensor(128.0 / 255.0), atol=1e-4)
    assert torch.isclose(tensor[0, 0, 0, 2], torch.tensor(192.0 / 255.0), atol=1e-4)
