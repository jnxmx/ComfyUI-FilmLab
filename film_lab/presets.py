"""Presets, resolution scaling, truncated log-normal moments, and Morton-sorted QMC offsets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Tuple

import torch


@dataclass(frozen=True)
class QualityPreset:
    """Sampling configuration for stochastic Monte Carlo integration."""

    name: str
    n_samples: int
    filter_override: Optional[float] = None


@dataclass(frozen=True)
class FilmFormatSpec:
    """Physical motion-picture film gate dimensions & mechanical tolerances."""

    name: str
    gate_width_mm: Optional[float]
    grain_scale: Optional[float]
    weave_um: float
    veiling_glare: float
    grain_strength_mult: float = 1.0


@dataclass(frozen=True)
class FilmStockPreset:
    """Physical & sensitometric film stock datasheet (capture, emulsion, chemistry, grain)."""

    name: str
    bw: bool
    bw_weights: Tuple[float, float, float]
    matrix: Tuple[
        Tuple[float, float, float],
        Tuple[float, float, float],
        Tuple[float, float, float],
    ]
    subtractive_sat: float
    black_lift: float
    shadow_toe: float
    highlight_warmth: float
    shadow_coolth: float
    halation_strength: float
    halation_radius: float
    halation_tint: Tuple[float, float, float]
    default_radius: float
    default_dev: float
    dye_channel_mult: Tuple[float, float, float]
    # Physical emulsion & chemical parameters (clean-room datasheet model)
    is_reversal: bool = False
    turbidity_um: Tuple[float, float, float] = (8.5, 5.2, 3.2)  # (R_deep, G_mid, B_top)
    turbidity_unscattered: Tuple[float, float, float] = (0.64, 0.72, 0.80)
    halation_base_um: float = 145.0
    remjet_transmission: float = 0.28  # 0.15-0.30 remjet stocks, ~1.0 remjet-removed (CineStill 800T)
    hd_gamma: Tuple[float, float, float] = (0.64, 0.65, 0.67)
    hd_dmin: Tuple[float, float, float] = (0.14, 0.14, 0.14)
    hd_dmax: Tuple[float, float, float] = (2.15, 2.20, 2.25)
    hd_shoulder: float = 0.35
    hd_toe: float = 0.25
    dir_edge_strength: float = 0.18
    dir_interlayer: float = 0.14
    dir_diffusion_um: float = 34.0
    cloud_kappa: float = 1.75  # Translucent CMY dye cloud (~1.4-2.2); high (~12+) for B&W silver
    spectral_profile: str = "vision3_500t"
    hd_toe_slope: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    hd_shoulder_split: Tuple[float, float, float] = (0.75, 0.75, 0.75)
    native_kelvin: float = 5500.0
    orange_mask_strength: float = 0.0
    default_strength: float = 0.30
    shadow_tint_rgb: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    mid_tint_rgb: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    highlight_tint_rgb: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    exposure_bias_ev: float = 0.0


FILM_FORMAT_SPECS: Dict[str, FilmFormatSpec] = {
    "65mm IMAX": FilmFormatSpec("65mm IMAX", 70.41, 0.50, 1.5, 0.002, 0.78),
    "35mm VistaVision": FilmFormatSpec("35mm VistaVision", 36.00, 0.78, 2.2, 0.003, 0.90),
    "35mm 4-Perf": FilmFormatSpec("35mm 4-Perf", 24.89, 1.00, 3.0, 0.004, 1.00),
    "Super 16mm": FilmFormatSpec("Super 16mm", 12.52, 1.85, 5.5, 0.008, 0.96),
    "Super 8": FilmFormatSpec("Super 8", 5.79, 3.20, 10.5, 0.014, 1.18),
    "Custom (Pixels)": FilmFormatSpec("Custom (Pixels)", None, None, 3.0, 0.004, 1.00),
}

LEGACY_FORMAT_ALIASES: Dict[str, str] = {
    "8mm": "Super 8",
}

FILM_FORMATS: Dict[str, Optional[float]] = {
    k: v.grain_scale for k, v in FILM_FORMAT_SPECS.items()
}


def get_film_format_spec(film_format: str) -> FilmFormatSpec:
    """Resolve a film format string (including legacy aliases) to its physical spec."""
    resolved = LEGACY_FORMAT_ALIASES.get(film_format, film_format)
    return FILM_FORMAT_SPECS.get(resolved, FILM_FORMAT_SPECS["35mm 4-Perf"])


def get_px_per_um(film_format: str, frame_width: int) -> float:
    """Return physical pixels per micrometer for a film gate width at `frame_width` px."""
    spec = get_film_format_spec(film_format)
    gate_mm = spec.gate_width_mm if spec.gate_width_mm is not None else 24.89
    return max(float(frame_width) / (1000.0 * gate_mm), 1e-4)


def um_to_px(um: float, film_format: str, frame_width: int) -> float:
    """Convert a physical distance on the film emulsion (in µm) to pixels."""
    return float(um) * get_px_per_um(film_format, frame_width)

GRAIN_MODES = ("dye_clouds", "luminance", "rgb")

QUALITY_PRESETS: Dict[str, QualityPreset] = {
    "balanced": QualityPreset(name="balanced", n_samples=32, filter_override=None),
    "fast": QualityPreset(name="fast", n_samples=16, filter_override=None),
    "high": QualityPreset(name="high", n_samples=64, filter_override=None),
    "ultra": QualityPreset(name="ultra", n_samples=128, filter_override=None),
    "draft": QualityPreset(name="draft", n_samples=8, filter_override=0.0),
}

FILM_STOCK_PRESETS: Dict[str, FilmStockPreset] = {
    "Clean (Grain Only)": FilmStockPreset(
        name="Clean (Grain Only)",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        subtractive_sat=0.0,
        black_lift=0.0,
        shadow_toe=0.0,
        highlight_warmth=0.0,
        shadow_coolth=0.0,
        halation_strength=0.0,
        halation_radius=20.0,
        halation_tint=(1.0, 0.25, 0.04),
        default_radius=0.11,
        default_dev=0.20,
        default_strength=0.28,
        dye_channel_mult=(1.0, 1.0, 1.0),
    ),
    "Kodak Vision3 500T": FilmStockPreset(
        name="Kodak Vision3 500T",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.02, -0.01, -0.01),
            (-0.01, 1.01, 0.00),
            (-0.01, 0.01, 1.00),
        ),
        subtractive_sat=0.08,
        black_lift=0.0005,
        shadow_toe=0.14,
        highlight_warmth=0.02,
        shadow_coolth=0.14,
        halation_strength=0.35,
        halation_radius=24.0,
        halation_tint=(1.0, 0.24, 0.04),
        default_radius=0.13,
        default_dev=0.25,
        default_strength=0.32,
        dye_channel_mult=(1.02, 0.85, 1.28),
        turbidity_um=(9.5, 5.8, 3.6),
        turbidity_unscattered=(0.62, 0.70, 0.78),
        halation_base_um=145.0,
        remjet_transmission=0.26,
        hd_gamma=(0.66, 0.66, 0.66),
        dir_edge_strength=0.18,
        dir_interlayer=0.11,
        cloud_kappa=1.65,
        spectral_profile="vision3_500t",
        hd_toe_slope=(1.01, 1.00, 0.99),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=3200.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(-0.05, 0.00, 0.06),
        mid_tint_rgb=(0.0, 0.0, 0.0),
        highlight_tint_rgb=(0.03, 0.01, -0.04),
        exposure_bias_ev=0.0,
    ),
    "CineStill 800T (Remjet Off)": FilmStockPreset(
        name="CineStill 800T (Remjet Off)",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.06, -0.03, -0.03),
            (-0.03, 1.01, 0.02),
            (-0.04, 0.05, 0.99),
        ),
        subtractive_sat=0.14,
        black_lift=0.0008,
        shadow_toe=0.15,
        highlight_warmth=0.06,
        shadow_coolth=0.22,
        halation_strength=0.95,
        halation_radius=36.0,
        halation_tint=(1.0, 0.18, 0.02),
        default_radius=0.15,
        default_dev=0.28,
        default_strength=0.38,
        dye_channel_mult=(1.05, 0.86, 1.32),
        turbidity_um=(10.5, 6.2, 3.8),
        turbidity_unscattered=(0.58, 0.68, 0.76),
        halation_base_um=175.0,
        remjet_transmission=1.00,
        hd_gamma=(0.74, 0.76, 0.78),
        dir_edge_strength=0.20,
        dir_interlayer=0.12,
        cloud_kappa=1.55,
        spectral_profile="cinestill_800t",
        hd_toe_slope=(1.04, 1.00, 0.94),
        hd_shoulder_split=(0.73, 0.75, 0.77),
        native_kelvin=3200.0,
        orange_mask_strength=0.28,
        shadow_tint_rgb=(-0.40, 0.06, 0.52),
        mid_tint_rgb=(-0.14, 0.03, 0.18),
        highlight_tint_rgb=(0.26, 0.04, -0.22),
        exposure_bias_ev=-0.16,
    ),
    "Kodak Vision3 250D": FilmStockPreset(
        name="Kodak Vision3 250D",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.04, 0.01, -0.05),
            (-0.01, 1.02, -0.01),
            (-0.02, -0.01, 1.03),
        ),
        subtractive_sat=0.09,
        black_lift=0.0004,
        shadow_toe=0.11,
        highlight_warmth=0.03,
        shadow_coolth=0.00,
        halation_strength=0.25,
        halation_radius=20.0,
        halation_tint=(1.0, 0.25, 0.04),
        default_radius=0.10,
        default_dev=0.20,
        default_strength=0.26,
        dye_channel_mult=(1.00, 0.85, 1.20),
        turbidity_um=(8.0, 4.9, 3.0),
        turbidity_unscattered=(0.68, 0.75, 0.82),
        halation_base_um=140.0,
        remjet_transmission=0.22,
        hd_gamma=(0.63, 0.64, 0.65),
        dir_edge_strength=0.18,
        dir_interlayer=0.10,
        cloud_kappa=1.80,
        spectral_profile="vision3_250d",
        hd_toe_slope=(1.00, 1.00, 1.00),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(0.10, 0.04, -0.14),
        mid_tint_rgb=(0.18, 0.05, -0.22),
        highlight_tint_rgb=(0.20, 0.06, -0.24),
        exposure_bias_ev=0.08,
    ),
    "Kodak Portra 400": FilmStockPreset(
        name="Kodak Portra 400",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.03, 0.02, -0.05),
            (-0.01, 1.02, -0.01),
            (-0.02, 0.02, 1.00),
        ),
        subtractive_sat=0.04,
        black_lift=0.0010,
        shadow_toe=0.20,
        highlight_warmth=0.05,
        shadow_coolth=-0.02,
        halation_strength=0.18,
        halation_radius=18.0,
        halation_tint=(1.0, 0.28, 0.05),
        default_radius=0.11,
        default_dev=0.22,
        default_strength=0.28,
        dye_channel_mult=(1.00, 0.88, 1.18),
        turbidity_um=(8.4, 5.2, 3.3),
        turbidity_unscattered=(0.66, 0.74, 0.81),
        halation_base_um=130.0,
        remjet_transmission=0.35,
        hd_gamma=(0.59, 0.59, 0.60),
        dir_edge_strength=0.16,
        dir_interlayer=0.09,
        cloud_kappa=1.55,
        spectral_profile="portra_400",
        hd_toe_slope=(0.91, 0.90, 0.89),
        hd_shoulder_split=(0.76, 0.75, 0.73),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(0.08, 0.04, -0.08),
        mid_tint_rgb=(0.16, 0.05, -0.16),
        highlight_tint_rgb=(0.10, 0.05, -0.08),
        exposure_bias_ev=0.18,
    ),
    "Kodak Ektar 100": FilmStockPreset(
        name="Kodak Ektar 100",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.05, -0.03, -0.02),
            (-0.02, 1.04, -0.02),
            (-0.01, -0.01, 1.02),
        ),
        subtractive_sat=0.24,
        black_lift=0.0001,
        shadow_toe=0.09,
        highlight_warmth=0.02,
        shadow_coolth=0.04,
        halation_strength=0.16,
        halation_radius=16.0,
        halation_tint=(1.0, 0.24, 0.04),
        default_radius=0.07,
        default_dev=0.15,
        default_strength=0.20,
        dye_channel_mult=(0.96, 0.84, 1.12),
        turbidity_um=(6.0, 3.7, 2.3),
        turbidity_unscattered=(0.76, 0.82, 0.88),
        halation_base_um=125.0,
        remjet_transmission=0.30,
        hd_gamma=(0.74, 0.75, 0.76),
        dir_edge_strength=0.22,
        dir_interlayer=0.14,
        cloud_kappa=2.05,
        spectral_profile="ektar_100",
        hd_toe_slope=(1.04, 1.02, 1.00),
        hd_shoulder_split=(0.75, 0.74, 0.72),
        native_kelvin=5500.0,
        orange_mask_strength=0.32,
        shadow_tint_rgb=(-0.10, -0.02, 0.14),
        mid_tint_rgb=(0.06, -0.02, -0.04),
        highlight_tint_rgb=(0.08, 0.00, -0.08),
        exposure_bias_ev=-0.10,
    ),
    "Kodak Gold 200": FilmStockPreset(
        name="Kodak Gold 200",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.06, 0.03, -0.09),
            (-0.02, 1.03, -0.01),
            (-0.05, 0.03, 1.02),
        ),
        subtractive_sat=0.12,
        black_lift=0.0009,
        shadow_toe=0.16,
        highlight_warmth=0.14,
        shadow_coolth=-0.04,
        halation_strength=0.22,
        halation_radius=20.0,
        halation_tint=(1.0, 0.26, 0.04),
        default_radius=0.12,
        default_dev=0.24,
        default_strength=0.28,
        dye_channel_mult=(1.02, 0.88, 1.22),
        turbidity_um=(8.6, 5.4, 3.4),
        turbidity_unscattered=(0.64, 0.72, 0.80),
        halation_base_um=135.0,
        remjet_transmission=0.36,
        hd_gamma=(0.66, 0.67, 0.69),
        dir_edge_strength=0.17,
        dir_interlayer=0.10,
        cloud_kappa=1.60,
        spectral_profile="gold_200",
        hd_toe_slope=(1.02, 0.99, 0.93),
        hd_shoulder_split=(0.80, 0.75, 0.68),
        native_kelvin=5500.0,
        orange_mask_strength=0.36,
        shadow_tint_rgb=(0.24, 0.10, -0.34),
        mid_tint_rgb=(0.30, 0.12, -0.38),
        highlight_tint_rgb=(0.26, 0.10, -0.34),
        exposure_bias_ev=0.06,
    ),
    "Fujifilm Eterna 250D": FilmStockPreset(
        name="Fujifilm Eterna 250D",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (0.97, 0.00, 0.03),
            (-0.04, 1.06, -0.02),
            (-0.02, 0.04, 0.98),
        ),
        subtractive_sat=0.05,
        black_lift=0.0010,
        shadow_toe=0.19,
        highlight_warmth=-0.03,
        shadow_coolth=0.09,
        halation_strength=0.22,
        halation_radius=22.0,
        halation_tint=(1.0, 0.24, 0.04),
        default_radius=0.10,
        default_dev=0.20,
        default_strength=0.26,
        dye_channel_mult=(0.98, 0.84, 1.22),
        turbidity_um=(8.2, 5.0, 3.1),
        turbidity_unscattered=(0.66, 0.74, 0.81),
        halation_base_um=140.0,
        remjet_transmission=0.24,
        hd_gamma=(0.56, 0.57, 0.58),
        dir_edge_strength=0.16,
        dir_interlayer=0.10,
        cloud_kappa=1.70,
        spectral_profile="eterna_250d",
        hd_toe_slope=(0.93, 0.96, 0.95),
        hd_shoulder_split=(0.74, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(-0.30, 0.28, 0.12),
        mid_tint_rgb=(-0.14, 0.14, 0.04),
        highlight_tint_rgb=(-0.06, 0.07, 0.02),
        exposure_bias_ev=0.06,
    ),
    "Kodak Ektachrome E100": FilmStockPreset(
        name="Kodak Ektachrome E100",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.04, -0.03, -0.01),
            (-0.02, 1.03, -0.01),
            (-0.01, -0.01, 1.02),
        ),
        subtractive_sat=0.18,
        black_lift=0.0001,
        shadow_toe=0.06,
        highlight_warmth=-0.06,
        shadow_coolth=0.14,
        halation_strength=0.08,
        halation_radius=12.0,
        halation_tint=(1.0, 0.22, 0.03),
        default_radius=0.08,
        default_dev=0.15,
        default_strength=0.22,
        dye_channel_mult=(0.95, 0.85, 1.10),
        is_reversal=True,
        turbidity_um=(6.2, 3.8, 2.4),
        turbidity_unscattered=(0.76, 0.82, 0.88),
        halation_base_um=125.0,
        remjet_transmission=0.16,
        hd_gamma=(0.93, 0.94, 0.96),
        hd_dmin=(0.10, 0.10, 0.10),
        hd_dmax=(2.85, 2.90, 2.95),
        dir_edge_strength=0.22,
        dir_interlayer=0.14,
        cloud_kappa=2.20,
        spectral_profile="ektachrome_e100",
        hd_toe_slope=(1.02, 1.02, 1.02),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.0,
        shadow_tint_rgb=(-0.22, 0.02, 0.30),
        mid_tint_rgb=(-0.12, 0.00, 0.18),
        highlight_tint_rgb=(-0.06, 0.01, 0.10),
        exposure_bias_ev=-0.06,
    ),
    "Fujichrome Velvia 50": FilmStockPreset(
        name="Fujichrome Velvia 50",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.05, -0.03, -0.02),
            (-0.03, 1.05, -0.02),
            (-0.01, -0.02, 1.03),
        ),
        subtractive_sat=0.20,
        black_lift=0.0001,
        shadow_toe=0.04,
        highlight_warmth=0.01,
        shadow_coolth=0.08,
        halation_strength=0.06,
        halation_radius=10.0,
        halation_tint=(1.0, 0.20, 0.02),
        default_radius=0.06,
        default_dev=0.12,
        default_strength=0.18,
        dye_channel_mult=(0.94, 0.82, 1.08),
        is_reversal=True,
        turbidity_um=(5.2, 3.2, 2.0),
        turbidity_unscattered=(0.80, 0.86, 0.90),
        halation_base_um=120.0,
        remjet_transmission=0.14,
        hd_gamma=(0.92, 0.92, 0.93),
        hd_dmin=(0.09, 0.09, 0.09),
        hd_dmax=(2.90, 2.95, 3.00),
        dir_edge_strength=0.24,
        dir_interlayer=0.14,
        cloud_kappa=2.45,
        spectral_profile="velvia_50",
        hd_toe_slope=(1.02, 1.02, 1.02),
        hd_shoulder_split=(0.75, 0.75, 0.74),
        native_kelvin=5500.0,
        orange_mask_strength=0.0,
        shadow_tint_rgb=(0.12, -0.12, 0.10),
        mid_tint_rgb=(0.08, -0.04, 0.04),
        highlight_tint_rgb=(0.10, -0.08, 0.12),
        exposure_bias_ev=-0.10,
    ),
    "Kodak Tri-X 400 (B&W)": FilmStockPreset(
        name="Kodak Tri-X 400 (B&W)",
        bw=True,
        bw_weights=(0.42, 0.50, 0.08),
        matrix=(
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        subtractive_sat=0.0,
        black_lift=0.0002,
        shadow_toe=0.14,
        highlight_warmth=0.0,
        shadow_coolth=0.0,
        halation_strength=0.12,
        halation_radius=16.0,
        halation_tint=(1.0, 1.0, 1.0),
        default_radius=0.15,
        default_dev=0.32,
        default_strength=0.38,
        dye_channel_mult=(1.0, 1.0, 1.0),
        turbidity_um=(7.5, 7.5, 7.5),
        turbidity_unscattered=(0.66, 0.66, 0.66),
        halation_base_um=130.0,
        remjet_transmission=0.30,
        hd_gamma=(0.82, 0.82, 0.82),
        dir_edge_strength=0.26,
        dir_interlayer=0.0,
        cloud_kappa=12.0,
        spectral_profile="trix_400",
        exposure_bias_ev=-0.06,
    ),
    "Ilford HP5 Plus (B&W)": FilmStockPreset(
        name="Ilford HP5 Plus (B&W)",
        bw=True,
        bw_weights=(0.24, 0.62, 0.14),
        matrix=(
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        subtractive_sat=0.0,
        black_lift=0.0011,
        shadow_toe=0.26,
        highlight_warmth=0.0,
        shadow_coolth=0.0,
        halation_strength=0.10,
        halation_radius=14.0,
        halation_tint=(1.0, 1.0, 1.0),
        default_radius=0.13,
        default_dev=0.28,
        default_strength=0.34,
        dye_channel_mult=(1.0, 1.0, 1.0),
        turbidity_um=(7.0, 7.0, 7.0),
        turbidity_unscattered=(0.68, 0.68, 0.68),
        halation_base_um=125.0,
        remjet_transmission=0.25,
        hd_gamma=(0.60, 0.60, 0.60),
        dir_edge_strength=0.20,
        dir_interlayer=0.0,
        cloud_kappa=10.5,
        spectral_profile="hp5_plus",
        hd_toe_slope=(0.88, 0.88, 0.88),
        exposure_bias_ev=0.14,
    ),
    "Kodak Vision3 50D": FilmStockPreset(
        name="Kodak Vision3 50D",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.02, -0.01, -0.01),
            (-0.01, 1.02, -0.01),
            (0.00, 0.00, 1.00),
        ),
        subtractive_sat=0.08,
        black_lift=0.0002,
        shadow_toe=0.11,
        highlight_warmth=0.02,
        shadow_coolth=0.05,
        halation_strength=0.22,
        halation_radius=18.0,
        halation_tint=(1.0, 0.25, 0.04),
        default_radius=0.07,
        default_dev=0.18,
        default_strength=0.22,
        dye_channel_mult=(0.94, 0.80, 1.18),
        turbidity_um=(7.2, 4.4, 2.8),
        turbidity_unscattered=(0.68, 0.76, 0.84),
        halation_base_um=130.0,
        remjet_transmission=0.24,
        hd_gamma=(0.68, 0.69, 0.70),
        dir_edge_strength=0.16,
        dir_interlayer=0.10,
        cloud_kappa=1.85,
        spectral_profile="vision3_50d",
        hd_toe_slope=(1.00, 1.00, 1.00),
        hd_shoulder_split=(0.76, 0.75, 0.74),
        native_kelvin=5500.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(-0.06, 0.02, 0.04),
        mid_tint_rgb=(0.08, 0.03, -0.08),
        highlight_tint_rgb=(0.14, 0.05, -0.14),
        exposure_bias_ev=0.18,
    ),
    "Kodak Vision3 200T": FilmStockPreset(
        name="Kodak Vision3 200T",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.02, -0.02, 0.00),
            (-0.01, 1.01, 0.00),
            (-0.02, 0.02, 1.00),
        ),
        subtractive_sat=0.09,
        black_lift=0.0004,
        shadow_toe=0.13,
        highlight_warmth=0.02,
        shadow_coolth=0.13,
        halation_strength=0.28,
        halation_radius=21.0,
        halation_tint=(1.0, 0.24, 0.04),
        default_radius=0.10,
        default_dev=0.22,
        default_strength=0.28,
        dye_channel_mult=(0.98, 0.83, 1.24),
        turbidity_um=(8.5, 5.2, 3.2),
        turbidity_unscattered=(0.65, 0.73, 0.81),
        halation_base_um=138.0,
        remjet_transmission=0.25,
        hd_gamma=(0.65, 0.65, 0.66),
        dir_edge_strength=0.17,
        dir_interlayer=0.11,
        cloud_kappa=1.75,
        spectral_profile="vision3_200t",
        hd_toe_slope=(1.01, 1.00, 0.99),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=3200.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(-0.24, -0.06, 0.36),
        mid_tint_rgb=(-0.10, 0.00, 0.16),
        highlight_tint_rgb=(0.02, 0.02, -0.02),
        exposure_bias_ev=-0.08,
    ),
    "CineStill 50D (Remjet Off)": FilmStockPreset(
        name="CineStill 50D (Remjet Off)",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.05, 0.01, -0.06),
            (-0.01, 1.02, -0.01),
            (-0.02, 0.01, 1.01),
        ),
        subtractive_sat=0.12,
        black_lift=0.0004,
        shadow_toe=0.13,
        highlight_warmth=0.05,
        shadow_coolth=0.08,
        halation_strength=0.82,
        halation_radius=30.0,
        halation_tint=(1.0, 0.22, 0.03),
        default_radius=0.08,
        default_dev=0.20,
        default_strength=0.25,
        dye_channel_mult=(0.96, 0.82, 1.20),
        turbidity_um=(7.8, 4.8, 3.0),
        turbidity_unscattered=(0.66, 0.74, 0.82),
        halation_base_um=165.0,
        remjet_transmission=1.00,
        hd_gamma=(0.66, 0.67, 0.68),
        dir_edge_strength=0.18,
        dir_interlayer=0.11,
        cloud_kappa=1.78,
        spectral_profile="cinestill_50d",
        hd_toe_slope=(1.02, 1.00, 0.98),
        hd_shoulder_split=(0.76, 0.75, 0.74),
        native_kelvin=5500.0,
        orange_mask_strength=0.28,
        shadow_tint_rgb=(0.12, 0.04, -0.14),
        mid_tint_rgb=(0.20, 0.06, -0.22),
        highlight_tint_rgb=(0.24, 0.08, -0.26),
        exposure_bias_ev=0.16,
    ),
    "Fujifilm Eterna 500T": FilmStockPreset(
        name="Fujifilm Eterna 500T",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (0.98, 0.01, 0.01),
            (-0.04, 1.06, -0.02),
            (-0.02, 0.04, 0.98),
        ),
        subtractive_sat=0.06,
        black_lift=0.0009,
        shadow_toe=0.17,
        highlight_warmth=0.01,
        shadow_coolth=0.18,
        halation_strength=0.30,
        halation_radius=22.0,
        halation_tint=(1.0, 0.24, 0.05),
        default_radius=0.13,
        default_dev=0.24,
        default_strength=0.31,
        dye_channel_mult=(1.00, 0.84, 1.25),
        turbidity_um=(9.2, 5.6, 3.5),
        turbidity_unscattered=(0.63, 0.71, 0.79),
        halation_base_um=142.0,
        remjet_transmission=0.25,
        hd_gamma=(0.60, 0.61, 0.62),
        dir_edge_strength=0.16,
        dir_interlayer=0.10,
        cloud_kappa=1.68,
        spectral_profile="eterna_500t",
        hd_toe_slope=(0.95, 0.98, 0.99),
        hd_shoulder_split=(0.74, 0.75, 0.76),
        native_kelvin=3200.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(-0.38, 0.24, 0.32),
        mid_tint_rgb=(-0.20, 0.12, 0.16),
        highlight_tint_rgb=(-0.08, 0.06, 0.10),
        exposure_bias_ev=-0.12,
    ),
    "Kodak Portra 160": FilmStockPreset(
        name="Kodak Portra 160",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.03, 0.01, -0.04),
            (0.00, 1.01, -0.01),
            (-0.01, 0.01, 1.00),
        ),
        subtractive_sat=0.04,
        black_lift=0.0010,
        shadow_toe=0.13,
        highlight_warmth=0.04,
        shadow_coolth=0.04,
        halation_strength=0.14,
        halation_radius=16.0,
        halation_tint=(1.0, 0.26, 0.05),
        default_radius=0.08,
        default_dev=0.19,
        default_strength=0.23,
        dye_channel_mult=(0.95, 0.82, 1.20),
        turbidity_um=(7.4, 4.6, 2.9),
        turbidity_unscattered=(0.67, 0.75, 0.83),
        halation_base_um=122.0,
        remjet_transmission=0.18,
        hd_gamma=(0.56, 0.56, 0.57),
        dir_edge_strength=0.15,
        dir_interlayer=0.09,
        cloud_kappa=1.82,
        spectral_profile="portra_160",
        hd_toe_slope=(0.90, 0.90, 0.89),
        hd_shoulder_split=(0.76, 0.75, 0.74),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(0.06, 0.04, 0.00),
        mid_tint_rgb=(0.14, 0.06, -0.10),
        highlight_tint_rgb=(0.10, 0.06, -0.04),
        exposure_bias_ev=0.24,
    ),
    "Kodak Portra 800": FilmStockPreset(
        name="Kodak Portra 800",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.06, -0.02, -0.04),
            (-0.01, 1.02, -0.01),
            (-0.03, 0.02, 1.01),
        ),
        subtractive_sat=0.09,
        black_lift=0.0008,
        shadow_toe=0.16,
        highlight_warmth=0.06,
        shadow_coolth=0.07,
        halation_strength=0.22,
        halation_radius=20.0,
        halation_tint=(1.0, 0.25, 0.04),
        default_radius=0.14,
        default_dev=0.26,
        default_strength=0.35,
        dye_channel_mult=(1.03, 0.88, 1.29),
        turbidity_um=(9.8, 6.0, 3.8),
        turbidity_unscattered=(0.60, 0.68, 0.76),
        halation_base_um=135.0,
        remjet_transmission=0.22,
        hd_gamma=(0.68, 0.69, 0.71),
        dir_edge_strength=0.18,
        dir_interlayer=0.10,
        cloud_kappa=1.58,
        spectral_profile="portra_800",
        hd_toe_slope=(1.03, 1.00, 0.96),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(0.18, -0.10, 0.10),
        mid_tint_rgb=(0.24, 0.06, -0.26),
        highlight_tint_rgb=(0.20, 0.06, -0.22),
        exposure_bias_ev=0.04,
    ),
    "Kodak Ultramax 400": FilmStockPreset(
        name="Kodak Ultramax 400",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.05, -0.02, -0.03),
            (-0.01, 1.02, -0.01),
            (-0.02, -0.01, 1.03),
        ),
        subtractive_sat=0.13,
        black_lift=0.0008,
        shadow_toe=0.17,
        highlight_warmth=0.07,
        shadow_coolth=0.09,
        halation_strength=0.20,
        halation_radius=18.0,
        halation_tint=(1.0, 0.24, 0.04),
        default_radius=0.13,
        default_dev=0.25,
        default_strength=0.33,
        dye_channel_mult=(1.02, 0.87, 1.28),
        turbidity_um=(9.2, 5.6, 3.5),
        turbidity_unscattered=(0.62, 0.70, 0.78),
        halation_base_um=128.0,
        remjet_transmission=0.20,
        hd_gamma=(0.74, 0.75, 0.76),
        dir_edge_strength=0.19,
        dir_interlayer=0.11,
        cloud_kappa=1.62,
        spectral_profile="ultramax_400",
        hd_toe_slope=(1.03, 1.00, 0.96),
        hd_shoulder_split=(0.74, 0.75, 0.76),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(-0.22, -0.06, 0.34),
        mid_tint_rgb=(0.18, 0.06, -0.18),
        highlight_tint_rgb=(0.24, 0.08, -0.28),
        exposure_bias_ev=-0.04,
    ),
    "Fujifilm Pro 400H": FilmStockPreset(
        name="Fujifilm Pro 400H",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (0.98, 0.00, 0.02),
            (-0.03, 1.05, -0.02),
            (-0.02, 0.03, 0.99),
        ),
        subtractive_sat=0.05,
        black_lift=0.0010,
        shadow_toe=0.15,
        highlight_warmth=0.01,
        shadow_coolth=0.10,
        halation_strength=0.16,
        halation_radius=17.0,
        halation_tint=(1.0, 0.26, 0.05),
        default_radius=0.11,
        default_dev=0.23,
        default_strength=0.28,
        dye_channel_mult=(0.98, 0.83, 1.24),
        turbidity_um=(8.4, 5.1, 3.2),
        turbidity_unscattered=(0.64, 0.73, 0.81),
        halation_base_um=124.0,
        remjet_transmission=0.19,
        hd_gamma=(0.58, 0.59, 0.60),
        dir_edge_strength=0.16,
        dir_interlayer=0.10,
        cloud_kappa=1.74,
        spectral_profile="pro_400h",
        hd_toe_slope=(0.96, 0.98, 0.97),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(-0.28, 0.22, 0.34),
        mid_tint_rgb=(-0.16, 0.12, 0.22),
        highlight_tint_rgb=(-0.06, 0.08, 0.12),
        exposure_bias_ev=0.20,
    ),
    "Fujifilm Superia 400": FilmStockPreset(
        name="Fujifilm Superia 400",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.04, -0.02, -0.02),
            (-0.03, 1.07, -0.04),
            (-0.02, 0.02, 1.00),
        ),
        subtractive_sat=0.11,
        black_lift=0.0007,
        shadow_toe=0.16,
        highlight_warmth=0.02,
        shadow_coolth=0.12,
        halation_strength=0.18,
        halation_radius=18.0,
        halation_tint=(1.0, 0.25, 0.05),
        default_radius=0.13,
        default_dev=0.25,
        default_strength=0.32,
        dye_channel_mult=(1.00, 0.86, 1.27),
        turbidity_um=(8.9, 5.4, 3.4),
        turbidity_unscattered=(0.63, 0.71, 0.79),
        halation_base_um=128.0,
        remjet_transmission=0.20,
        hd_gamma=(0.73, 0.72, 0.75),
        dir_edge_strength=0.18,
        dir_interlayer=0.11,
        cloud_kappa=1.64,
        spectral_profile="superia_400",
        hd_toe_slope=(1.04, 0.94, 1.04),
        hd_shoulder_split=(0.74, 0.75, 0.76),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(-0.38, 0.44, -0.10),
        mid_tint_rgb=(0.18, -0.14, 0.14),
        highlight_tint_rgb=(0.14, -0.06, 0.08),
        exposure_bias_ev=-0.08,
    ),
    "Fujichrome Provia 100F": FilmStockPreset(
        name="Fujichrome Provia 100F",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.04, -0.03, -0.01),
            (-0.02, 1.05, -0.03),
            (-0.02, 0.01, 1.01),
        ),
        subtractive_sat=0.19,
        black_lift=0.0002,
        shadow_toe=0.14,
        highlight_warmth=0.01,
        shadow_coolth=0.06,
        halation_strength=0.15,
        halation_radius=15.0,
        halation_tint=(1.0, 0.25, 0.04),
        default_radius=0.07,
        default_dev=0.19,
        default_strength=0.22,
        dye_channel_mult=(0.94, 0.82, 1.16),
        is_reversal=True,
        turbidity_um=(5.8, 3.6, 2.3),
        turbidity_unscattered=(0.76, 0.82, 0.88),
        halation_base_um=122.0,
        remjet_transmission=0.16,
        hd_gamma=(0.94, 0.95, 0.96),
        hd_dmin=(0.10, 0.10, 0.10),
        hd_dmax=(2.85, 2.90, 2.95),
        dir_edge_strength=0.18,
        dir_interlayer=0.14,
        cloud_kappa=2.20,
        spectral_profile="provia_100f",
        hd_toe_slope=(1.02, 1.02, 1.02),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.0,
        shadow_tint_rgb=(-0.20, 0.08, 0.24),
        mid_tint_rgb=(-0.08, 0.04, 0.12),
        highlight_tint_rgb=(0.00, 0.04, 0.08),
        exposure_bias_ev=0.08,
    ),
    "Kodak 5222 Double-X (B&W)": FilmStockPreset(
        name="Kodak 5222 Double-X (B&W)",
        bw=True,
        bw_weights=(0.12, 0.66, 0.22),
        matrix=(
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        subtractive_sat=0.0,
        black_lift=0.0012,
        shadow_toe=0.24,
        highlight_warmth=0.0,
        shadow_coolth=0.0,
        halation_strength=0.14,
        halation_radius=16.0,
        halation_tint=(1.0, 1.0, 1.0),
        default_radius=0.13,
        default_dev=0.27,
        default_strength=0.34,
        dye_channel_mult=(1.0, 1.0, 1.0),
        turbidity_um=(7.4, 7.4, 7.4),
        turbidity_unscattered=(0.67, 0.67, 0.67),
        halation_base_um=130.0,
        remjet_transmission=0.26,
        hd_gamma=(0.73, 0.73, 0.73),
        dir_edge_strength=0.22,
        dir_interlayer=0.0,
        cloud_kappa=11.0,
        spectral_profile="double_x_5222",
        exposure_bias_ev=-0.12,
    ),
    "Ilford Delta 100 (B&W)": FilmStockPreset(
        name="Ilford Delta 100 (B&W)",
        bw=True,
        bw_weights=(0.30, 0.58, 0.12),
        matrix=(
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        subtractive_sat=0.0,
        black_lift=0.0004,
        shadow_toe=0.20,
        highlight_warmth=0.0,
        shadow_coolth=0.0,
        halation_strength=0.09,
        halation_radius=12.0,
        halation_tint=(1.0, 1.0, 1.0),
        default_radius=0.08,
        default_dev=0.20,
        default_strength=0.24,
        dye_channel_mult=(1.0, 1.0, 1.0),
        turbidity_um=(5.8, 5.8, 5.8),
        turbidity_unscattered=(0.74, 0.74, 0.74),
        halation_base_um=115.0,
        remjet_transmission=0.22,
        hd_gamma=(0.68, 0.68, 0.68),
        dir_edge_strength=0.18,
        dir_interlayer=0.0,
        cloud_kappa=12.0,
        spectral_profile="delta_100",
        exposure_bias_ev=0.14,
    ),
}


def resolve_grain_radius(
    grain_radius: float,
    film_format: str,
    frame_width: int,
    reference_width: float = 1920.0,
) -> float:
    """Scale grain radius proportionally to frame width unless Custom (Pixels) is chosen."""
    rad = max(float(grain_radius), 1e-4)
    scale = get_film_format_spec(film_format).grain_scale
    if scale is None:
        return rad
    return max(rad * (float(frame_width) / reference_width) * scale, 1e-4)


def compute_campbell_area_factor(kappa: float) -> float:
    """Exact Campbell integral C(kappa) = int_0^1 (1 - exp(-kappa * (1 - t)^2)) dt.

    Guarantees E[1 - exp(-tau)] == u for Poisson biweight dye clouds tau(d) = kappa * (1 - d^2/r^2)_+^2.
    For kappa <= 0 or kappa >= 50.0, returns 1.0 (classic Boolean hard-disk limit).
    """
    k = float(kappa)
    if k <= 0.0 or k >= 50.0:
        return 1.0
    # 16-point Gauss-Legendre nodes & weights on [-1, 1]
    nodes = (
        -0.9894009349916499, -0.9445750230732326, -0.8656312023878318, -0.7554044083550030,
        -0.6178762444026438, -0.4580167776572274, -0.2816035507792589, -0.0950125098376374,
         0.0950125098376374,  0.2816035507792589,  0.4580167776572274,  0.6178762444026438,
         0.7554044083550030,  0.8656312023878318,  0.9445750230732326,  0.9894009349916499,
    )
    weights = (
        0.0271524594117541, 0.0622535239386479, 0.0951585116824928, 0.1246289712555339,
        0.1495959888165767, 0.1691565193950025, 0.1826034150449236, 0.1894506104550685,
        0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
        0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541,
    )
    acc = 0.0
    for x, w in zip(nodes, weights):
        t = 0.5 * (x + 1.0)
        u = 1.0 - t
        acc += 0.5 * w * (1.0 - math.exp(-k * u * u))
    return max(acc, 1e-6)


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def compute_lognormal_params(
    rad: float,
    dev: float,
    z_trunc: float = 3.0,
) -> Tuple[float, float, float, float]:
    """Compute log-normal parameters and exact truncated E[min(R, r_max)^2].

    Guarantees exact Boolean-model coverage E[out] == u without brightness drift
    even when grain_dev > 0 and radii are clamped at exp(mu_ln + z_trunc * sigma_ln).
    """
    rad = max(float(rad), 1e-5)
    dev = max(float(dev), 0.0)
    if dev <= 1e-6:
        return math.log(rad), 0.0, rad, rad * rad

    sigma_ln_sq = math.log(1.0 + dev * dev)
    sigma_ln = math.sqrt(sigma_ln_sq)
    mu_ln = math.log(rad) - 0.5 * sigma_ln_sq
    r_max = math.exp(mu_ln + z_trunc * sigma_ln)

    # Exact second moment of min(R, r_max) for R ~ LogNormal(mu_ln, sigma_ln):
    # E[R^2 * 1_{R <= r_max}] = exp(2*mu_ln + 2*sigma_ln^2) * Phi(z_trunc - 2*sigma_ln)
    # plus r_max^2 * P(R > r_max).
    untruncated_e_r2 = rad * rad * (1.0 + dev * dev)
    tail_prob = 1.0 - _norm_cdf(z_trunc)
    e_r2 = (
        untruncated_e_r2 * _norm_cdf(z_trunc - 2.0 * sigma_ln)
        + (r_max * r_max) * tail_prob
    )
    return mu_ln, sigma_ln, r_max, max(e_r2, 1e-12)


def _part1by1(n: int) -> int:
    n &= 0xFFFF
    n = (n | (n << 8)) & 0x00FF00FF
    n = (n | (n << 4)) & 0x0F0F0F0F
    n = (n | (n << 2)) & 0x33333333
    n = (n | (n << 1)) & 0x55555555
    return n


def _morton2d(x: int, y: int) -> int:
    return _part1by1(x) | (_part1by1(y) << 1)


@lru_cache(maxsize=64)
def _cached_qmc_table(
    n_samples: int,
    sigma_filter_rounded: float,
    n_variants: int,
) -> torch.Tensor:
    # 2D Roberts R2 quasirandom sequence constants
    phi2 = 1.32471795724474602596
    alpha1 = 1.0 / phi2
    alpha2 = 1.0 / (phi2 * phi2)

    # Cranley-Patterson shifts per variant using secondary irrational steps
    beta1 = 0.6180339887498949
    beta2 = 0.7548776662466927

    z_trunc = 3.0
    exp_neg_half_z2 = math.exp(-0.5 * z_trunc * z_trunc)
    two_pi = 2.0 * math.pi

    table = torch.empty((n_variants, n_samples, 2), dtype=torch.float32)

    for v in range(n_variants):
        shift_u = (0.5 + (v + 1) * beta1) % 1.0
        shift_v = (0.5 + (v + 1) * beta2) % 1.0
        pts = []
        for i in range(n_samples):
            u = (0.5 + i * alpha1 + shift_u) % 1.0
            w = (0.5 + i * alpha2 + shift_v) % 1.0
            if sigma_filter_rounded <= 0.0:
                dx = u - 0.5
                dy = w - 0.5
            else:
                # Truncated 2D Gaussian via radial inverse transform
                u_trunc = exp_neg_half_z2 + (1.0 - exp_neg_half_z2) * u
                r = sigma_filter_rounded * math.sqrt(max(-2.0 * math.log(u_trunc), 0.0))
                theta = two_pi * w
                dx = r * math.cos(theta)
                dy = r * math.sin(theta)
            pts.append((dx, dy))

        # Sort points by 2D Morton Z-order for spatial cell-cache locality on GPU
        bound = max(0.5, 3.0 * sigma_filter_rounded) if sigma_filter_rounded > 0.0 else 0.5
        span = 2.0 * bound
        indexed = []
        for dx, dy in pts:
            qx = min(65535, max(0, int(((dx + bound) / span) * 65535.0)))
            qy = min(65535, max(0, int(((dy + bound) / span) * 65535.0)))
            indexed.append((_morton2d(qx, qy), dx, dy))
        indexed.sort(key=lambda item: item[0])

        for i, (_, dx, dy) in enumerate(indexed):
            table[v, i, 0] = dx
            table[v, i, 1] = dy

    return table


def build_qmc_offset_table(
    n_samples: int,
    sigma_filter: float,
    n_variants: int = 64,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return a [n_variants, n_samples, 2] Morton-sorted QMC filter offset table."""
    sigma_key = round(max(float(sigma_filter), 0.0), 4)
    cpu_table = _cached_qmc_table(int(n_samples), sigma_key, int(n_variants))
    if device is not None and device.type != "cpu":
        return cpu_table.to(device=device, non_blocking=True)
    return cpu_table
