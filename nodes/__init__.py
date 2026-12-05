"""ComfyUI node exports for ComfyUI-NewsonGrain."""

from .modular_nodes import NewsonFilmColorSRGB, NewsonGrain, NewsonHalationWeave
from .studio_node import NewsonFilmEmulation

NODE_CLASS_MAPPINGS = {
    "NewsonFilmEmulation": NewsonFilmEmulation,
    "NewsonGrain": NewsonGrain,
    "NewsonHalationWeave": NewsonHalationWeave,
    "NewsonFilmColorSRGB": NewsonFilmColorSRGB,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NewsonFilmEmulation": "Newson Film Emulation (sRGB Studio)",
    "NewsonGrain": "Newson Stochastic Grain",
    "NewsonHalationWeave": "Newson Halation & Gate Weave",
    "NewsonFilmColorSRGB": "Newson Film Color (sRGB)",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "NewsonFilmEmulation",
    "NewsonGrain",
    "NewsonHalationWeave",
    "NewsonFilmColorSRGB",
]
