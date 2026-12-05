"""Shared helpers for ComfyUI node wrappers."""

from __future__ import annotations

import os
import uuid
from typing import Any, Callable, Optional

import torch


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


def save_temp_preview_and_return(out_bhwc: torch.Tensor) -> Any:
    """Save frame 0 to ComfyUI temp dir for node preview UI when running inside ComfyUI.

    Falls back to returning `(out_bhwc,)` directly in standalone / unit-test environments
    where `folder_paths` is not installed.
    """
    try:
        import folder_paths  # type: ignore
        from PIL import Image

        temp_dir = folder_paths.get_temp_directory()
        os.makedirs(temp_dir, exist_ok=True)
        fname = f"newson_grain_{uuid.uuid4().hex[:12]}.png"
        fpath = os.path.join(temp_dir, fname)

        frame0 = (out_bhwc[0, ..., :3].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().contiguous()
        h, w, _ = frame0.shape
        try:
            raw_bytes = frame0.numpy().tobytes()
        except Exception:
            raw_bytes = bytes(frame0.view(-1).tolist())
        img = Image.frombytes("RGB", (w, h), raw_bytes)
        img.save(fpath, compress_level=1)

        return {
            "ui": {
                "images": [
                    {
                        "filename": fname,
                        "subfolder": "",
                        "type": "temp",
                    }
                ]
            },
            "result": (out_bhwc,),
        }
    except Exception:
        return (out_bhwc,)
