"""ComfyUI-NewsonGrain: GPU-accelerated stochastic film grain and sRGB film emulation."""

from .dispatch import (
    get_available_backends,
    render_stochastic_grain,
    run_film_pipeline_streaming,
)
from .presets import (
    FILM_FORMATS,
    FILM_STOCK_PRESETS,
    GRAIN_MODES,
    QUALITY_PRESETS,
    FilmStockPreset,
    QualityPreset,
    build_qmc_offset_table,
    compute_lognormal_params,
    resolve_grain_radius,
)

__all__ = [
    "FILM_FORMATS",
    "FILM_STOCK_PRESETS",
    "GRAIN_MODES",
    "QUALITY_PRESETS",
    "FilmStockPreset",
    "QualityPreset",
    "build_qmc_offset_table",
    "compute_lognormal_params",
    "get_available_backends",
    "render_stochastic_grain",
    "resolve_grain_radius",
    "run_film_pipeline_streaming",
]
