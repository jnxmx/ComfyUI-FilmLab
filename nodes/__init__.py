"""ComfyUI node exports for ComfyUI-FilmLab (unified studio node + internal fetch helpers)."""

from .studio_node import (
    FilmLabEmulation,
    FilmLabLoadVideoFrame,
    FilmLabPreviewFetch,
)

NODE_CLASS_MAPPINGS = {
    "FilmLabEmulation": FilmLabEmulation,
    "FilmLabPreviewFetch": FilmLabPreviewFetch,
    "FilmLabLoadVideoFrame": FilmLabLoadVideoFrame,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FilmLabEmulation": "FilmLab (Film Emulation Studio)",
    "FilmLabPreviewFetch": "FilmLab Preview Fetch (Internal)",
    "FilmLabLoadVideoFrame": "FilmLab Load Video Frame 0 (Internal)",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "FilmLabEmulation",
    "FilmLabPreviewFetch",
    "FilmLabLoadVideoFrame",
]
