"""ComfyUI-NewsonGrain extension entry point."""

from __future__ import annotations

if __package__:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    from .newson_grain.preview_api import register_preview_routes
else:
    from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    from newson_grain.preview_api import register_preview_routes

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

register_preview_routes()

try:
    from comfy_api.latest import ComfyExtension, io  # type: ignore

    # Keep V1/V2 mappings authoritative while exposing a clean V3 entrypoint when available.
    class _NewsonGrainExtension(ComfyExtension):
        async def get_node_list(self):
            return []

    async def comfy_entrypoint() -> ComfyExtension:
        return _NewsonGrainExtension()

except Exception:
    pass
