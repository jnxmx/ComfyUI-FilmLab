"""ComfyUI node exports for ComfyUI-FilmLab (unified studio node)."""

from .studio_node import FilmLabEmulation

NODE_CLASS_MAPPINGS = {
    "FilmLabEmulation": FilmLabEmulation,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FilmLabEmulation": "FilmLab (Film Emulation Studio)",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "FilmLabEmulation",
]
