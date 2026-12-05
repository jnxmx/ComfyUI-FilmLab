"""ComfyUI-NewsonGrain extension entry point."""

from __future__ import annotations

if __package__:
    from .newson_grain.preview_api import register_preview_routes
else:
    from newson_grain.preview_api import register_preview_routes

WEB_DIRECTORY = "./web"

register_preview_routes()

_HAS_V3 = False
try:
    from comfy_api.latest import ComfyExtension  # type: ignore

    if __package__:
        from .nodes.v3_nodes import V3_NODES
    else:
        from nodes.v3_nodes import V3_NODES

    class _NewsonGrainExtension(ComfyExtension):
        async def get_node_list(self):
            return list(V3_NODES)

    async def comfy_entrypoint() -> ComfyExtension:
        return _NewsonGrainExtension()

    _HAS_V3 = True
except Exception:
    pass

# In ComfyUI `nodes.py`, `if hasattr(module, "NODE_CLASS_MAPPINGS")` preempts `elif hasattr(module, "comfy_entrypoint")`.
# Therefore expose V1 mappings only when ComfyUI V3 (`comfy_api.latest`) is unavailable.
if not _HAS_V3:
    if __package__:
        from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
    else:
        from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
else:
    __all__ = ["comfy_entrypoint", "WEB_DIRECTORY"]
