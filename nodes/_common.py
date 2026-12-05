"""Shared helpers for ComfyUI node wrappers."""

from __future__ import annotations

from typing import Callable, Optional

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
