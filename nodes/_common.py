"""Shared helpers for ComfyUI node wrappers (V1 & V3 IMAGE/VIDEO dual-type support)."""

from __future__ import annotations

import inspect
import os
import uuid
from typing import Any, Callable, Dict, Optional, Tuple

import torch

if __package__ and "." in __package__:
    from ..film_lab.color_srgb import detect_input_color_space, to_display_srgb
    from ..film_lab.preview_api import (
        cache_input_tensor,
        load_video_stream_first_frame_tensor,
    )
else:
    from film_lab.color_srgb import detect_input_color_space, to_display_srgb
    from film_lab.preview_api import (
        cache_input_tensor,
        load_video_stream_first_frame_tensor,
    )


def make_progress_callback(total: int) -> Optional[Callable[[int, int], None]]:
    """Return a ComfyUI ProgressBar updater when running inside ComfyUI, else None."""
    try:
        from comfy.utils import ProgressBar  # type: ignore

        pbar = ProgressBar(total)
        state = {"last": 0}

        def _cb(done: int, _total: int) -> None:
            delta = done - state["last"]
            if delta > 0:
                pbar.update(delta)
                state["last"] = done

        return _cb
    except Exception:
        return None


def resolve_compute_device(tensor_device: torch.device) -> torch.device:
    if tensor_device.type == "cuda":
        return tensor_device
    if torch.cuda.is_available():
        return torch.device("cuda")
    return tensor_device


def save_temp_preview_ui(
    out_bhwc: torch.Tensor,
    output_space: str = "sRGB",
    input_cache_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Save frame 0 to ComfyUI temp dir under custom `filmlab_preview` UI key.

    Using `filmlab_preview` (instead of `images`) prevents ComfyUI from spawning
    a duplicate built-in image preview below our interactive DOMWidget.
    """
    try:
        import folder_paths  # type: ignore
        from PIL import Image

        temp_dir = folder_paths.get_temp_directory()
        os.makedirs(temp_dir, exist_ok=True)
        fname = f"film_lab_{uuid.uuid4().hex[:12]}.png"
        fpath = os.path.join(temp_dir, fname)

        rgb0 = to_display_srgb(out_bhwc[:1, ..., :3], output_space)[0]

        frame0 = (
            (rgb0.clamp(0.0, 1.0) * 255.0)
            .round()
            .to(torch.uint8)
            .cpu()
            .contiguous()
        )
        h, w, _ = frame0.shape
        try:
            raw_bytes = frame0.numpy().tobytes()
        except Exception:
            raw_bytes = bytes(frame0.view(-1).tolist())
        img = Image.frombytes("RGB", (w, h), raw_bytes)
        img.save(fpath, compress_level=1)

        entry: Dict[str, Any] = {
            "filename": fname,
            "subfolder": "",
            "type": "temp",
        }
        if input_cache_id is not None:
            entry["input_cache_id"] = input_cache_id
        return {"filmlab_preview": [entry]}
    except Exception:
        return None


def save_temp_preview_and_return(
    out_bhwc: torch.Tensor,
    output_space: str = "sRGB",
    input_cache_id: Optional[str] = None,
) -> Any:
    """Return V1 UI dict when inside ComfyUI, or plain `(out_bhwc,)` in standalone tests."""
    ui_payload = save_temp_preview_ui(
        out_bhwc,
        output_space=output_space,
        input_cache_id=input_cache_id,
    )
    if ui_payload is not None:
        return {"ui": ui_payload, "result": (out_bhwc,)}
    return (out_bhwc,)


def _wrap_video_output(orig_video: Any, out_frames: torch.Tensor, components: Any) -> Any:
    """Rebuild a ComfyUI VideoInput preserving audio, frame_rate, bit_depth, and color_space."""
    from comfy_api.latest import InputImpl, Types  # type: ignore

    vid_comp = Types.VideoComponents(
        images=out_frames,
        audio=getattr(components, "audio", None),
        frame_rate=getattr(components, "frame_rate", 24),
    )
    bit_depth = orig_video.get_bit_depth() if hasattr(orig_video, "get_bit_depth") else 8
    color_space = orig_video.get_color_space() if hasattr(orig_video, "get_color_space") else "sRGB"

    try:
        return InputImpl.VideoFromComponents(
            vid_comp,
            bit_depth=bit_depth if bit_depth in (8, 10, 12, 16) else 8,
            color_space=color_space or "sRGB",
        )
    except Exception:
        return InputImpl.VideoFromComponents(vid_comp)


def execute_on_media(
    media: Any,
    process_fn: Callable[..., torch.Tensor],
    input_space: str = "sRGB",
    output_space: str = "sRGB",
) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """Process either an IMAGE tensor [B,H,W,C] or a ComfyUI VIDEO object, returning matching type."""
    sig = inspect.signature(process_fn)
    accepts_vcs = "video_color_space" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    def _eff_out(frames: torch.Tensor, vcs: Optional[str]) -> str:
        eff_in = detect_input_color_space(frames, video_color_space=vcs) if input_space == "Auto (Detect)" else input_space
        return eff_in if (not output_space or output_space == "Match Input") else output_space

    if isinstance(media, torch.Tensor):
        cache_id = cache_input_tensor(media)
        out_frames = process_fn(media, video_color_space=None) if accepts_vcs else process_fn(media)
        ui = save_temp_preview_ui(
            out_frames,
            output_space=_eff_out(media, None),
            input_cache_id=cache_id,
        )
        return out_frames, ui

    if hasattr(media, "get_components"):
        components = media.get_components()
        frames = components.images
        cache_id = cache_input_tensor(frames)
        video_cs = media.get_color_space() if hasattr(media, "get_color_space") else None
        out_frames = process_fn(frames, video_color_space=video_cs) if accepts_vcs else process_fn(frames)
        out_video = _wrap_video_output(media, out_frames, components)
        ui = save_temp_preview_ui(
            out_frames,
            output_space=_eff_out(frames, video_cs),
            input_cache_id=cache_id,
        )
        return out_video, ui

    raise TypeError(f"Expected IMAGE tensor or ComfyUI VIDEO input, got {type(media)!r}")


def extract_first_frame_for_preview(
    media: Any,
    input_space: str = "Auto (Detect)",
) -> Optional[Dict[str, Any]]:
    """Extract & cache strictly frame 0 from an IMAGE batch or VIDEO without running film processing."""
    frame0: Optional[torch.Tensor] = None
    video_cs: Optional[str] = None

    if isinstance(media, torch.Tensor):
        if media.dim() == 3:
            frame0 = media.unsqueeze(0)[..., :3]
        elif media.dim() == 4:
            if media.shape[0] < 1:
                raise ValueError("Empty IMAGE batch passed to FilmLabPreviewFetch")
            frame0 = media[:1, ..., :3]
        else:
            raise ValueError(f"Expected 3D/4D IMAGE tensor, got shape {tuple(media.shape)}")
    else:
        if hasattr(media, "get_color_space"):
            try:
                video_cs = media.get_color_space()
            except Exception:
                video_cs = None

        if hasattr(media, "get_stream_source"):
            try:
                stream_src = media.get_stream_source()
                if stream_src is not None:
                    frame0 = load_video_stream_first_frame_tensor(stream_src)
            except Exception:
                frame0 = None

        if frame0 is None and hasattr(media, "get_components"):
            components = media.get_components()
            frames = components.images
            if frames.shape[0] < 1:
                raise ValueError("Empty VIDEO frame tensor passed to FilmLabPreviewFetch")
            frame0 = frames[:1, ..., :3]

    if frame0 is None:
        raise TypeError(f"Expected IMAGE tensor or ComfyUI VIDEO input, got {type(media)!r}")

    cache_id = cache_input_tensor(frame0)
    eff_space = (
        detect_input_color_space(frame0, video_color_space=video_cs)
        if input_space == "Auto (Detect)"
        else input_space
    )
    return save_temp_preview_ui(
        frame0,
        output_space=eff_space,
        input_cache_id=cache_id,
    )
