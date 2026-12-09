"""Shared helpers for ComfyUI node wrappers (V1 & V3 IMAGE/VIDEO dual-type support)."""

from __future__ import annotations

import inspect
import os
import uuid
from typing import Any, Callable, Dict, Optional, Tuple

import torch

if __package__ and "." in __package__:
    from ..newson_grain.color_srgb import from_linear
else:
    from newson_grain.color_srgb import from_linear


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


def save_temp_preview_ui(out_bhwc: torch.Tensor) -> Optional[Dict[str, Any]]:
    """Save frame 0 to ComfyUI temp dir under custom `newson_preview` UI key.

    Using `newson_preview` (instead of `images`) prevents ComfyUI from spawning
    a duplicate built-in image preview below our interactive DOMWidget.
    """
    try:
        import folder_paths  # type: ignore
        from PIL import Image

        temp_dir = folder_paths.get_temp_directory()
        os.makedirs(temp_dir, exist_ok=True)
        fname = f"newson_grain_{uuid.uuid4().hex[:12]}.png"
        fpath = os.path.join(temp_dir, fname)

        rgb0 = out_bhwc[0, ..., :3].float()
        if rgb0.numel() > 0 and float(rgb0.max().item()) > 1.05:
            tm = rgb0.clamp(min=0.0)
            tm = tm / (1.0 + 0.35 * tm)
            rgb0 = from_linear(tm, "sRGB")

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

        return {
            "newson_preview": [
                {
                    "filename": fname,
                    "subfolder": "",
                    "type": "temp",
                }
            ]
        }
    except Exception:
        return None


def save_temp_preview_and_return(out_bhwc: torch.Tensor) -> Any:
    """Return V1 UI dict when inside ComfyUI, or plain `(out_bhwc,)` in standalone tests."""
    ui_payload = save_temp_preview_ui(out_bhwc)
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
) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """Process either an IMAGE tensor [B,H,W,C] or a ComfyUI VIDEO object, returning matching type."""
    sig = inspect.signature(process_fn)
    accepts_vcs = "video_color_space" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    if isinstance(media, torch.Tensor):
        out_frames = process_fn(media, video_color_space=None) if accepts_vcs else process_fn(media)
        return out_frames, save_temp_preview_ui(out_frames)

    if hasattr(media, "get_components"):
        components = media.get_components()
        frames = components.images
        video_cs = media.get_color_space() if hasattr(media, "get_color_space") else None
        out_frames = process_fn(frames, video_color_space=video_cs) if accepts_vcs else process_fn(frames)
        out_video = _wrap_video_output(media, out_frames, components)
        return out_video, save_temp_preview_ui(out_frames)

    raise TypeError(f"Expected IMAGE tensor or ComfyUI VIDEO input, got {type(media)!r}")
