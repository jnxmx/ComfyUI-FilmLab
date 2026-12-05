"""ComfyUI node exports for ComfyUI-NewsonGrain (unified studio node)."""

from .studio_node import NewsonFilmEmulation

NODE_CLASS_MAPPINGS = {
    "NewsonFilmEmulation": NewsonFilmEmulation,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NewsonFilmEmulation": "Newson Film Emulation (sRGB Studio)",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "NewsonFilmEmulation",
]
