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
    hue_shift_6: Tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    sat_shift_6: Tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    lum_shift_6: Tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    tone_contrast: float = 0.0
    dmax_tint_rgb: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Optional 2D Hue × Luma tables (6 hue sectors × L perceptual lightness nodes, L >= 2)
    hue_shift_luma: Optional[Tuple[Tuple[float, ...], ...]] = None
    sat_shift_luma: Optional[Tuple[Tuple[float, ...], ...]] = None
    lum_shift_luma: Optional[Tuple[Tuple[float, ...], ...]] = None
    category: Optional[str] = None
    subtitle: Optional[str] = None
    description: str = ""
    source_file: Optional[str] = None

    @property
    def halation_strength(self) -> float:
        """Derived relative halation strength from physical anti-halation/remjet transmission."""
        return round(0.28 * ((self.remjet_transmission / 0.26) ** 0.70), 3)

    @property
    def halation_radius(self) -> float:
        """Derived relative halation radius (px at 1080p 35mm) from physical base thickness."""
        return round(28.0 * (self.halation_base_um / 145.0), 1)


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

BUILTIN_FILM_STOCK_PRESETS: Dict[str, FilmStockPreset] = {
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
        halation_tint=(1.0, 0.25, 0.04),
        default_radius=0.11,
        default_dev=0.20,
        default_strength=0.28,
        dye_channel_mult=(1.0, 1.0, 1.0),
        remjet_transmission=0.26,
    ),
    "Kodak Vision3 500T": FilmStockPreset(
        name="Kodak Vision3 500T",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0204, -0.0706, 0.0501),
            (0.0487, 0.8908, 0.0605),
            (-0.0272, -0.0232, 1.0503),
        ),
        subtractive_sat=0.1193,
        black_lift=0.00083,
        shadow_toe=0.14,
        highlight_warmth=0.02,
        shadow_coolth=0.14,
        halation_tint=(1.0, 0.24, 0.04),
        default_radius=0.13,
        default_dev=0.25,
        default_strength=0.32,
        dye_channel_mult=(1.02, 0.85, 1.28),
        turbidity_um=(9.5, 5.8, 3.6),
        turbidity_unscattered=(0.62, 0.70, 0.78),
        halation_base_um=145.0,
        remjet_transmission=0.26,
        hd_gamma=(0.5948, 0.6599, 0.5628),
        dir_edge_strength=0.18,
        dir_interlayer=0.11,
        cloud_kappa=1.65,
        spectral_profile="vision3_500t",
        hd_toe_slope=(0.8935, 0.9583, 0.8404),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=3200.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(0.2074, 0.2953, -0.0495),
        mid_tint_rgb=(0.0483, 0.0892, 0.0667),
        highlight_tint_rgb=(0.0798, -0.0354, 0.2762),
        exposure_bias_ev=-0.0019,
        tone_contrast=-0.1312,
        dmax_tint_rgb=(0.00109, 0.00112, 0.00111),
        hue_shift_6=(0.0032, -0.0544, -0.1008, -0.0699, 0.0007, 0.0045),
        sat_shift_6=(-0.1397, 0.2306, -0.0287, 0.3511, 0.0559, -0.0112),
        lum_shift_6=(0.0312, -0.1810, -0.0264, -0.0184, 0.0768, -0.0251),
    ),
    "CineStill 800T (Remjet Off)": FilmStockPreset(
        name="CineStill 800T (Remjet Off)",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0374, -0.0075, -0.0300),
            (-0.0025, 0.9791, 0.0234),
            (-0.0269, -0.0821, 1.1090),
        ),
        subtractive_sat=0.0592,
        black_lift=0.00064,
        shadow_toe=0.15,
        highlight_warmth=0.06,
        shadow_coolth=0.22,
        halation_tint=(1.0, 0.18, 0.02),
        default_radius=0.15,
        default_dev=0.28,
        default_strength=0.38,
        dye_channel_mult=(1.05, 0.86, 1.32),
        turbidity_um=(10.5, 6.2, 3.8),
        turbidity_unscattered=(0.58, 0.68, 0.76),
        halation_base_um=175.0,
        remjet_transmission=1.00,
        hd_gamma=(0.6550, 0.6948, 0.7268),
        dir_edge_strength=0.20,
        dir_interlayer=0.12,
        cloud_kappa=1.55,
        spectral_profile="cinestill_800t",
        hd_toe_slope=(0.8990, 0.9397, 0.8268),
        hd_shoulder_split=(0.73, 0.75, 0.77),
        native_kelvin=3200.0,
        orange_mask_strength=0.28,
        shadow_tint_rgb=(-0.2305, 0.0830, -0.0042),
        mid_tint_rgb=(0.2621, 0.1760, 0.2200),
        highlight_tint_rgb=(0.2813, 0.0699, 0.1517),
        exposure_bias_ev=-0.0189,
        tone_contrast=-0.0500,
        dmax_tint_rgb=(0.00102, 0.00069, 0.00022),
        hue_shift_6=(-0.0031, 0.0882, 0.0247, -0.0094, 0.1157, 0.0443),
        sat_shift_6=(-0.2313, -0.0631, 0.0995, 0.1954, -0.1058, 0.0282),
        lum_shift_6=(0.0757, 0.0254, -0.0130, -0.0211, -0.0159, -0.0037),
    ),
    "Kodak Vision3 250D": FilmStockPreset(
        name="Kodak Vision3 250D",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.1128, -0.0059, -0.1069),
            (-0.0043, 1.0364, -0.0321),
            (-0.0227, -0.0753, 1.0980),
        ),
        subtractive_sat=0.0357,
        black_lift=0.00002,
        shadow_toe=0.11,
        highlight_warmth=0.03,
        shadow_coolth=0.00,
        halation_tint=(1.0, 0.25, 0.04),
        default_radius=0.10,
        default_dev=0.20,
        default_strength=0.26,
        dye_channel_mult=(1.00, 0.85, 1.20),
        turbidity_um=(8.0, 4.9, 3.0),
        turbidity_unscattered=(0.68, 0.75, 0.82),
        halation_base_um=140.0,
        remjet_transmission=0.22,
        hd_gamma=(0.5916, 0.6901, 0.6998),
        dir_edge_strength=0.18,
        dir_interlayer=0.10,
        cloud_kappa=1.80,
        spectral_profile="vision3_250d",
        hd_toe_slope=(0.8528, 1.1064, 0.9287),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(-0.3615, 0.3347, 0.1098),
        mid_tint_rgb=(0.0163, 0.2652, 0.3159),
        highlight_tint_rgb=(0.1029, 0.0165, -0.0143),
        exposure_bias_ev=0.0473,
        tone_contrast=0.2167,
        dmax_tint_rgb=(0.00062, 0.00004, 0.00001),
        hue_shift_6=(-0.0040, 0.1177, 0.0855, 0.0232, 0.1187, 0.0588),
        sat_shift_6=(-0.3458, -0.2741, -0.0381, 0.1837, -0.0843, -0.0382),
        lum_shift_6=(0.0988, 0.0348, -0.0149, -0.0058, -0.0074, 0.0268),
    ),
    "Kodak Portra 400": FilmStockPreset(
        name="Kodak Portra 400",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0647, 0.0113, -0.0760),
            (0.0128, 0.9780, 0.0091),
            (-0.0155, -0.0860, 1.1015),
        ),
        subtractive_sat=0.0448,
        black_lift=0.00080,
        shadow_toe=0.20,
        highlight_warmth=0.05,
        shadow_coolth=-0.02,
        halation_tint=(1.0, 0.28, 0.05),
        default_radius=0.11,
        default_dev=0.22,
        default_strength=0.28,
        dye_channel_mult=(1.00, 0.88, 1.18),
        turbidity_um=(8.4, 5.2, 3.3),
        turbidity_unscattered=(0.66, 0.74, 0.81),
        halation_base_um=130.0,
        remjet_transmission=0.32,
        hd_gamma=(0.6249, 0.6341, 0.6454),
        dir_edge_strength=0.16,
        dir_interlayer=0.09,
        cloud_kappa=1.55,
        spectral_profile="portra_400",
        hd_toe_slope=(0.9137, 0.9545, 0.8815),
        hd_shoulder_split=(0.76, 0.75, 0.73),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(-0.3242, 0.1257, 0.2436),
        mid_tint_rgb=(0.1065, 0.0967, 0.1695),
        highlight_tint_rgb=(0.1494, 0.1118, 0.1019),
        exposure_bias_ev=0.0866,
        tone_contrast=0.1402,
        dmax_tint_rgb=(0.00095, 0.00109, 0.00104),
        hue_shift_6=(0.0625, 0.1371, 0.0632, 0.0494, 0.1318, 0.0613),
        sat_shift_6=(-0.2331, -0.0393, 0.0417, 0.1628, 0.0486, 0.0312),
        lum_shift_6=(0.0985, 0.0182, -0.0275, -0.0568, -0.0466, 0.0196),
    ),
    "Kodak Ektar 100": FilmStockPreset(
        name="Kodak Ektar 100",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.1262, -0.0376, -0.0885),
            (0.0095, 0.9952, -0.0048),
            (-0.0225, -0.0892, 1.1117),
        ),
        subtractive_sat=0.0476,
        black_lift=0.00049,
        shadow_toe=0.09,
        highlight_warmth=0.02,
        shadow_coolth=0.04,
        halation_tint=(1.0, 0.24, 0.04),
        default_radius=0.07,
        default_dev=0.15,
        default_strength=0.20,
        dye_channel_mult=(0.96, 0.84, 1.12),
        turbidity_um=(6.0, 3.7, 2.3),
        turbidity_unscattered=(0.76, 0.82, 0.88),
        halation_base_um=125.0,
        remjet_transmission=0.26,
        hd_gamma=(0.6741, 0.6866, 0.7140),
        dir_edge_strength=0.22,
        dir_interlayer=0.14,
        cloud_kappa=2.05,
        spectral_profile="ektar_100",
        hd_toe_slope=(0.9396, 0.9986, 0.8806),
        hd_shoulder_split=(0.75, 0.74, 0.72),
        native_kelvin=5500.0,
        orange_mask_strength=0.32,
        shadow_tint_rgb=(-0.3733, 0.0396, 0.2610),
        mid_tint_rgb=(-0.0957, 0.2635, 0.2677),
        highlight_tint_rgb=(-0.0416, 0.1498, 0.1398),
        exposure_bias_ev=-0.0070,
        tone_contrast=0.0213,
        dmax_tint_rgb=(0.00029, 0.00051, 0.00033),
        hue_shift_6=(0.0492, 0.1327, 0.0549, 0.0170, 0.0787, 0.0529),
        sat_shift_6=(-0.1959, -0.0608, 0.0556, 0.2431, -0.0632, -0.0059),
        lum_shift_6=(0.1058, 0.0213, -0.0322, -0.0573, -0.0477, 0.0187),
    ),
    "Kodak Gold 200": FilmStockPreset(
        name="Kodak Gold 200",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0907, 0.0149, -0.1056),
            (0.0046, 1.0191, -0.0237),
            (-0.0197, -0.0878, 1.1075),
        ),
        subtractive_sat=0.0456,
        black_lift=0.00079,
        shadow_toe=0.16,
        highlight_warmth=0.14,
        shadow_coolth=-0.04,
        halation_tint=(1.0, 0.26, 0.04),
        default_radius=0.12,
        default_dev=0.24,
        default_strength=0.28,
        dye_channel_mult=(1.02, 0.88, 1.22),
        turbidity_um=(8.6, 5.4, 3.4),
        turbidity_unscattered=(0.64, 0.72, 0.80),
        halation_base_um=135.0,
        remjet_transmission=0.30,
        hd_gamma=(0.6374, 0.6832, 0.7368),
        dir_edge_strength=0.17,
        dir_interlayer=0.10,
        cloud_kappa=1.60,
        spectral_profile="gold_200",
        hd_toe_slope=(0.8653, 0.9910, 0.8438),
        hd_shoulder_split=(0.80, 0.75, 0.68),
        native_kelvin=5500.0,
        orange_mask_strength=0.36,
        shadow_tint_rgb=(-0.2584, -0.0031, -0.0218),
        mid_tint_rgb=(0.0383, 0.1783, 0.2604),
        highlight_tint_rgb=(0.3327, 0.0556, -0.0809),
        exposure_bias_ev=-0.1208,
        tone_contrast=-0.0951,
        dmax_tint_rgb=(0.00112, 0.00054, 0.00025),
        hue_shift_6=(0.0700, 0.1697, 0.1026, 0.0514, 0.1434, 0.0805),
        sat_shift_6=(-0.1252, 0.0119, 0.1161, 0.1554, 0.0815, 0.0597),
        lum_shift_6=(0.0976, 0.0191, -0.0153, -0.0334, 0.0013, 0.0277),
    ),
    "Fujifilm Eterna 250D": FilmStockPreset(
        name="Fujifilm Eterna 250D",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0741, 0.0337, -0.1078),
            (0.0438, 0.9974, -0.0412),
            (-0.0249, -0.0875, 1.1124),
        ),
        subtractive_sat=0.1085,
        black_lift=0.00030,
        shadow_toe=0.19,
        highlight_warmth=-0.03,
        shadow_coolth=0.09,
        halation_tint=(1.0, 0.24, 0.04),
        default_radius=0.10,
        default_dev=0.20,
        default_strength=0.26,
        dye_channel_mult=(0.98, 0.84, 1.22),
        turbidity_um=(8.2, 5.0, 3.1),
        turbidity_unscattered=(0.66, 0.74, 0.81),
        halation_base_um=140.0,
        remjet_transmission=0.24,
        hd_gamma=(0.5534, 0.6273, 0.6380),
        dir_edge_strength=0.16,
        dir_interlayer=0.10,
        cloud_kappa=1.70,
        spectral_profile="eterna_250d",
        hd_toe_slope=(0.8859, 1.0376, 0.9700),
        hd_shoulder_split=(0.74, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(-0.3691, 0.2102, 0.2705),
        mid_tint_rgb=(-0.1735, 0.1775, 0.1856),
        highlight_tint_rgb=(0.0528, 0.1248, 0.1202),
        exposure_bias_ev=0.0475,
        tone_contrast=0.1584,
        dmax_tint_rgb=(0.00043, 0.00048, 0.00005),
        hue_shift_6=(0.0324, 0.1803, 0.0970, 0.0348, 0.1469, 0.0580),
        sat_shift_6=(-0.3667, -0.1588, 0.0290, 0.0999, -0.0254, -0.0123),
        lum_shift_6=(0.1069, 0.0167, -0.0303, -0.0239, -0.0029, 0.0249),
    ),
    "Kodak Ektachrome E100": FilmStockPreset(
        name="Kodak Ektachrome E100",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.1253, -0.0351, -0.0902),
            (-0.0177, 1.1337, -0.1160),
            (-0.0444, -0.1222, 1.1666),
        ),
        subtractive_sat=0.0456,
        black_lift=0.00078,
        shadow_toe=0.06,
        highlight_warmth=-0.06,
        shadow_coolth=0.14,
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
        hd_gamma=(0.8280, 0.9052, 0.8790),
        hd_dmin=(0.10, 0.10, 0.10),
        hd_dmax=(2.85, 2.90, 2.95),
        dir_edge_strength=0.22,
        dir_interlayer=0.14,
        cloud_kappa=2.20,
        spectral_profile="ektachrome_e100",
        hd_toe_slope=(0.8704, 0.9923, 0.9052),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.0,
        shadow_tint_rgb=(0.0595, 0.2270, 0.2453),
        mid_tint_rgb=(0.2897, 0.2032, 0.0646),
        highlight_tint_rgb=(0.1301, -0.0127, 0.0321),
        exposure_bias_ev=0.2049,
        tone_contrast=-0.0020,
        dmax_tint_rgb=(0.00109, 0.00100, 0.00090),
        hue_shift_6=(-0.0276, 0.1110, 0.0931, -0.0337, 0.0834, -0.0376),
        sat_shift_6=(-0.3169, -0.1488, 0.0755, 0.2918, -0.0165, 0.0640),
        lum_shift_6=(0.0172, -0.0100, -0.0140, 0.0048, 0.0251, -0.0091),
    ),
    "Fujichrome Velvia 50": FilmStockPreset(
        name="Fujichrome Velvia 50",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.1466, -0.0386, -0.1080),
            (-0.0167, 1.1273, -0.1106),
            (-0.0422, -0.1129, 1.1552),
        ),
        subtractive_sat=0.0586,
        black_lift=0.00082,
        shadow_toe=0.04,
        highlight_warmth=0.01,
        shadow_coolth=0.08,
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
        hd_gamma=(0.8018, 0.8584, 0.8782),
        hd_dmin=(0.09, 0.09, 0.09),
        hd_dmax=(2.90, 2.95, 3.00),
        dir_edge_strength=0.24,
        dir_interlayer=0.14,
        cloud_kappa=2.45,
        spectral_profile="velvia_50",
        hd_toe_slope=(0.8628, 1.0388, 0.9378),
        hd_shoulder_split=(0.75, 0.75, 0.74),
        native_kelvin=5500.0,
        orange_mask_strength=0.0,
        shadow_tint_rgb=(0.1561, 0.2242, 0.1579),
        mid_tint_rgb=(0.2114, 0.0677, 0.1485),
        highlight_tint_rgb=(0.1449, -0.1358, 0.0092),
        exposure_bias_ev=-0.0182,
        tone_contrast=-0.0736,
        dmax_tint_rgb=(0.00111, 0.00108, 0.00101),
        hue_shift_6=(-0.0334, 0.1124, 0.0929, -0.0287, 0.1074, 0.0240),
        sat_shift_6=(-0.2674, -0.1813, 0.1107, 0.3365, -0.0294, 0.1050),
        lum_shift_6=(0.0274, -0.0281, -0.0352, 0.0149, 0.0593, -0.0052),
    ),
    "Kodak Tri-X 400 (B&W)": FilmStockPreset(
        name="Kodak Tri-X 400 (B&W)",
        bw=True,
        bw_weights=(0.2598, 0.5417, 0.1985),
        matrix=(
            (1.0000, 0.0000, 0.0000),
            (0.0000, 1.0000, 0.0000),
            (0.0000, 0.0000, 1.0000),
        ),
        subtractive_sat=0.0000,
        black_lift=0.00064,
        shadow_toe=0.14,
        highlight_warmth=0.0,
        shadow_coolth=0.0,
        halation_tint=(1.0, 1.0, 1.0),
        default_radius=0.15,
        default_dev=0.32,
        default_strength=0.38,
        dye_channel_mult=(1.0, 1.0, 1.0),
        turbidity_um=(7.5, 7.5, 7.5),
        turbidity_unscattered=(0.66, 0.66, 0.66),
        halation_base_um=130.0,
        remjet_transmission=0.30,
        hd_gamma=(0.7693, 0.7693, 0.7693),
        dir_edge_strength=0.26,
        dir_interlayer=0.0,
        cloud_kappa=12.0,
        spectral_profile="trix_400",
        exposure_bias_ev=0.0633,
        hd_toe_slope=(0.9299, 0.9299, 0.9299),
        shadow_tint_rgb=(0.0000, 0.0000, 0.0000),
        mid_tint_rgb=(0.0000, 0.0000, 0.0000),
        highlight_tint_rgb=(0.0000, 0.0000, 0.0000),
        tone_contrast=-0.2138,
        dmax_tint_rgb=(0.00000, 0.00000, 0.00000),
        hue_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
        sat_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
        lum_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
    ),
    "Ilford HP5 Plus (B&W)": FilmStockPreset(
        name="Ilford HP5 Plus (B&W)",
        bw=True,
        bw_weights=(0.2542, 0.5677, 0.1781),
        matrix=(
            (1.0000, 0.0000, 0.0000),
            (0.0000, 1.0000, 0.0000),
            (0.0000, 0.0000, 1.0000),
        ),
        subtractive_sat=0.0000,
        black_lift=0.00080,
        shadow_toe=0.26,
        highlight_warmth=0.0,
        shadow_coolth=0.0,
        halation_tint=(1.0, 1.0, 1.0),
        default_radius=0.13,
        default_dev=0.28,
        default_strength=0.34,
        dye_channel_mult=(1.0, 1.0, 1.0),
        turbidity_um=(7.0, 7.0, 7.0),
        turbidity_unscattered=(0.68, 0.68, 0.68),
        halation_base_um=125.0,
        remjet_transmission=0.25,
        hd_gamma=(0.6894, 0.6894, 0.6894),
        dir_edge_strength=0.20,
        dir_interlayer=0.0,
        cloud_kappa=10.5,
        spectral_profile="hp5_plus",
        hd_toe_slope=(0.7902, 0.7902, 0.7902),
        exposure_bias_ev=0.3315,
        shadow_tint_rgb=(0.0000, 0.0000, 0.0000),
        mid_tint_rgb=(0.0000, 0.0000, 0.0000),
        highlight_tint_rgb=(0.0000, 0.0000, 0.0000),
        tone_contrast=0.1631,
        dmax_tint_rgb=(0.00000, 0.00000, 0.00000),
        hue_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
        sat_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
        lum_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
    ),
    "Kodak Vision3 50D": FilmStockPreset(
        name="Kodak Vision3 50D",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0049, -0.0167, 0.0118),
            (0.0448, 0.9225, 0.0328),
            (-0.0232, -0.0363, 1.0595),
        ),
        subtractive_sat=0.0594,
        black_lift=0.00082,
        shadow_toe=0.11,
        highlight_warmth=0.02,
        shadow_coolth=0.05,
        halation_tint=(1.0, 0.25, 0.04),
        default_radius=0.07,
        default_dev=0.18,
        default_strength=0.22,
        dye_channel_mult=(0.94, 0.80, 1.18),
        turbidity_um=(7.2, 4.4, 2.8),
        turbidity_unscattered=(0.68, 0.76, 0.84),
        halation_base_um=130.0,
        remjet_transmission=0.24,
        hd_gamma=(0.6693, 0.6267, 0.6291),
        dir_edge_strength=0.16,
        dir_interlayer=0.10,
        cloud_kappa=1.85,
        spectral_profile="vision3_50d",
        hd_toe_slope=(0.8873, 0.8977, 0.8553),
        hd_shoulder_split=(0.76, 0.75, 0.74),
        native_kelvin=5500.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(0.0031, 0.0587, 0.1024),
        mid_tint_rgb=(0.0342, 0.0584, -0.0396),
        highlight_tint_rgb=(0.0260, 0.1985, 0.2333),
        exposure_bias_ev=-0.0482,
        tone_contrast=-0.1065,
        dmax_tint_rgb=(0.00107, 0.00111, 0.00110),
        hue_shift_6=(-0.0079, 0.0244, 0.0059, -0.0355, 0.0750, 0.0356),
        sat_shift_6=(-0.1667, -0.0653, 0.0747, 0.3751, -0.1070, 0.0632),
        lum_shift_6=(0.0598, 0.0482, -0.0105, -0.0141, -0.0025, 0.0201),
    ),
    "Kodak Vision3 200T": FilmStockPreset(
        name="Kodak Vision3 200T",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0135, -0.0284, 0.0149),
            (0.0177, 1.0159, -0.0336),
            (-0.0296, -0.0205, 1.0501),
        ),
        subtractive_sat=0.0617,
        black_lift=0.00084,
        shadow_toe=0.13,
        highlight_warmth=0.02,
        shadow_coolth=0.13,
        halation_tint=(1.0, 0.24, 0.04),
        default_radius=0.10,
        default_dev=0.22,
        default_strength=0.28,
        dye_channel_mult=(0.98, 0.83, 1.24),
        turbidity_um=(8.5, 5.2, 3.2),
        turbidity_unscattered=(0.65, 0.73, 0.81),
        halation_base_um=138.0,
        remjet_transmission=0.25,
        hd_gamma=(0.5884, 0.6412, 0.6012),
        dir_edge_strength=0.17,
        dir_interlayer=0.11,
        cloud_kappa=1.75,
        spectral_profile="vision3_200t",
        hd_toe_slope=(0.8536, 0.9086, 0.8454),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=3200.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(0.2237, 0.0187, -0.1455),
        mid_tint_rgb=(-0.2990, -0.2613, -0.3032),
        highlight_tint_rgb=(0.2447, 0.1806, 0.2807),
        exposure_bias_ev=-0.0319,
        tone_contrast=-0.1833,
        dmax_tint_rgb=(0.00112, 0.00113, 0.00113),
        hue_shift_6=(-0.0381, 0.0131, 0.0036, -0.0667, 0.0602, 0.0092),
        sat_shift_6=(-0.1349, 0.0004, 0.2536, 0.4574, 0.0699, 0.1957),
        lum_shift_6=(0.0485, 0.0380, -0.0135, 0.0006, 0.0382, 0.0109),
    ),
    "CineStill 50D (Remjet Off)": FilmStockPreset(
        name="CineStill 50D (Remjet Off)",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.1025, -0.0287, -0.0737),
            (0.0365, 0.9190, 0.0445),
            (-0.0260, -0.0725, 1.0985),
        ),
        subtractive_sat=0.0681,
        black_lift=0.00076,
        shadow_toe=0.13,
        highlight_warmth=0.05,
        shadow_coolth=0.08,
        halation_tint=(1.0, 0.22, 0.03),
        default_radius=0.08,
        default_dev=0.20,
        default_strength=0.25,
        dye_channel_mult=(0.96, 0.82, 1.20),
        turbidity_um=(7.8, 4.8, 3.0),
        turbidity_unscattered=(0.66, 0.74, 0.82),
        halation_base_um=165.0,
        remjet_transmission=1.00,
        hd_gamma=(0.5825, 0.6410, 0.7130),
        dir_edge_strength=0.18,
        dir_interlayer=0.11,
        cloud_kappa=1.78,
        spectral_profile="cinestill_50d",
        hd_toe_slope=(0.8745, 0.9989, 0.8932),
        hd_shoulder_split=(0.76, 0.75, 0.74),
        native_kelvin=5500.0,
        orange_mask_strength=0.28,
        shadow_tint_rgb=(-0.1340, -0.0257, 0.0439),
        mid_tint_rgb=(-0.0779, 0.1498, 0.2377),
        highlight_tint_rgb=(0.0628, 0.1588, 0.2104),
        exposure_bias_ev=0.0132,
        tone_contrast=-0.0900,
        dmax_tint_rgb=(0.00111, 0.00086, 0.00008),
        hue_shift_6=(0.0014, 0.0852, 0.0654, -0.0048, 0.0836, 0.0573),
        sat_shift_6=(-0.2376, -0.0523, 0.1078, 0.2600, -0.1157, -0.0153),
        lum_shift_6=(0.0826, 0.0378, -0.0244, -0.0398, -0.0211, 0.0090),
    ),
    "Fujifilm Eterna 500T": FilmStockPreset(
        name="Fujifilm Eterna 500T",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0667, 0.0292, -0.0959),
            (0.0321, 1.0192, -0.0513),
            (-0.0221, -0.0735, 1.0956),
        ),
        subtractive_sat=0.0599,
        black_lift=0.00072,
        shadow_toe=0.17,
        highlight_warmth=0.01,
        shadow_coolth=0.18,
        halation_tint=(1.0, 0.24, 0.05),
        default_radius=0.13,
        default_dev=0.24,
        default_strength=0.31,
        dye_channel_mult=(1.00, 0.84, 1.25),
        turbidity_um=(9.2, 5.6, 3.5),
        turbidity_unscattered=(0.63, 0.71, 0.79),
        halation_base_um=142.0,
        remjet_transmission=0.25,
        hd_gamma=(0.6016, 0.6488, 0.6795),
        dir_edge_strength=0.16,
        dir_interlayer=0.10,
        cloud_kappa=1.68,
        spectral_profile="eterna_500t",
        hd_toe_slope=(0.8179, 1.0246, 0.8517),
        hd_shoulder_split=(0.74, 0.75, 0.76),
        native_kelvin=3200.0,
        orange_mask_strength=0.26,
        shadow_tint_rgb=(-0.3046, -0.0135, 0.0218),
        mid_tint_rgb=(0.0729, 0.1829, 0.0675),
        highlight_tint_rgb=(0.1949, 0.1155, 0.0134),
        exposure_bias_ev=-0.0235,
        tone_contrast=-0.0155,
        dmax_tint_rgb=(0.00102, 0.00076, 0.00085),
        hue_shift_6=(0.0300, 0.1492, 0.0613, 0.0183, 0.1528, 0.0510),
        sat_shift_6=(-0.2387, -0.1175, 0.0343, 0.1372, 0.0384, 0.1159),
        lum_shift_6=(0.0797, 0.0119, -0.0364, -0.0190, 0.0222, 0.0313),
    ),
    "Kodak Portra 160": FilmStockPreset(
        name="Kodak Portra 160",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0895, -0.0059, -0.0836),
            (0.0019, 0.9880, 0.0101),
            (-0.0180, -0.0795, 1.0975),
        ),
        subtractive_sat=0.0636,
        black_lift=0.00083,
        shadow_toe=0.13,
        highlight_warmth=0.04,
        shadow_coolth=0.04,
        halation_tint=(1.0, 0.26, 0.05),
        default_radius=0.08,
        default_dev=0.19,
        default_strength=0.23,
        dye_channel_mult=(0.95, 0.82, 1.20),
        turbidity_um=(7.4, 4.6, 2.9),
        turbidity_unscattered=(0.67, 0.75, 0.83),
        halation_base_um=122.0,
        remjet_transmission=0.26,
        hd_gamma=(0.5860, 0.6115, 0.6228),
        dir_edge_strength=0.15,
        dir_interlayer=0.09,
        cloud_kappa=1.82,
        spectral_profile="portra_160",
        hd_toe_slope=(0.8688, 0.9691, 0.9152),
        hd_shoulder_split=(0.76, 0.75, 0.74),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(-0.2353, 0.1565, 0.3430),
        mid_tint_rgb=(0.0025, 0.1164, 0.1733),
        highlight_tint_rgb=(0.1270, 0.1469, 0.1442),
        exposure_bias_ev=0.1191,
        tone_contrast=0.1126,
        dmax_tint_rgb=(0.00113, 0.00112, 0.00108),
        hue_shift_6=(0.0521, 0.1301, 0.0687, 0.0529, 0.1075, 0.0385),
        sat_shift_6=(-0.2348, -0.0063, 0.0911, 0.2561, 0.1071, 0.0296),
        lum_shift_6=(0.0996, 0.0260, -0.0147, -0.0490, -0.0501, 0.0071),
    ),
    "Kodak Portra 800": FilmStockPreset(
        name="Kodak Portra 800",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0810, 0.0100, -0.0910),
            (0.0055, 1.0265, -0.0320),
            (-0.0187, -0.0839, 1.1026),
        ),
        subtractive_sat=0.0356,
        black_lift=0.00083,
        shadow_toe=0.16,
        highlight_warmth=0.06,
        shadow_coolth=0.07,
        halation_tint=(1.0, 0.25, 0.04),
        default_radius=0.14,
        default_dev=0.26,
        default_strength=0.35,
        dye_channel_mult=(1.03, 0.88, 1.29),
        turbidity_um=(9.8, 6.0, 3.8),
        turbidity_unscattered=(0.60, 0.68, 0.76),
        halation_base_um=135.0,
        remjet_transmission=0.36,
        hd_gamma=(0.6259, 0.6683, 0.7030),
        dir_edge_strength=0.18,
        dir_interlayer=0.10,
        cloud_kappa=1.58,
        spectral_profile="portra_800",
        hd_toe_slope=(0.8882, 0.9453, 0.8398),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(-0.3471, 0.1961, 0.2115),
        mid_tint_rgb=(0.0497, -0.0374, 0.1473),
        highlight_tint_rgb=(0.2615, 0.0246, 0.0030),
        exposure_bias_ev=-0.1317,
        tone_contrast=-0.0376,
        dmax_tint_rgb=(0.00112, 0.00112, 0.00111),
        hue_shift_6=(0.0656, 0.1590, 0.0731, 0.0518, 0.1297, 0.0608),
        sat_shift_6=(-0.1844, -0.0210, 0.0481, 0.1221, 0.0656, 0.0396),
        lum_shift_6=(0.0891, 0.0052, -0.0314, -0.0512, -0.0250, 0.0167),
    ),
    "Kodak Ultramax 400": FilmStockPreset(
        name="Kodak Ultramax 400",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0801, 0.0062, -0.0864),
            (0.0071, 0.9983, -0.0054),
            (-0.0181, -0.0841, 1.1022),
        ),
        subtractive_sat=0.0305,
        black_lift=0.00075,
        shadow_toe=0.17,
        highlight_warmth=0.07,
        shadow_coolth=0.09,
        halation_tint=(1.0, 0.24, 0.04),
        default_radius=0.13,
        default_dev=0.25,
        default_strength=0.33,
        dye_channel_mult=(1.02, 0.87, 1.28),
        turbidity_um=(9.2, 5.6, 3.5),
        turbidity_unscattered=(0.62, 0.70, 0.78),
        halation_base_um=128.0,
        remjet_transmission=0.34,
        hd_gamma=(0.6621, 0.7093, 0.7561),
        dir_edge_strength=0.19,
        dir_interlayer=0.11,
        cloud_kappa=1.62,
        spectral_profile="ultramax_400",
        hd_toe_slope=(0.8886, 0.9413, 0.8454),
        hd_shoulder_split=(0.74, 0.75, 0.76),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(-0.2538, 0.1258, 0.0898),
        mid_tint_rgb=(0.1074, 0.0822, 0.2301),
        highlight_tint_rgb=(0.2135, 0.0545, 0.0389),
        exposure_bias_ev=-0.1496,
        tone_contrast=-0.1083,
        dmax_tint_rgb=(0.00106, 0.00099, 0.00078),
        hue_shift_6=(0.0869, 0.1603, 0.0721, 0.0575, 0.1263, 0.0759),
        sat_shift_6=(-0.1192, 0.0731, 0.1300, 0.1650, 0.0735, 0.0565),
        lum_shift_6=(0.0903, 0.0177, -0.0235, -0.0491, -0.0258, 0.0143),
    ),
    "Fujifilm Pro 400H": FilmStockPreset(
        name="Fujifilm Pro 400H",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0760, -0.0228, -0.0533),
            (0.0195, 1.0080, -0.0275),
            (-0.0196, -0.0688, 1.0884),
        ),
        subtractive_sat=0.0327,
        black_lift=0.00047,
        shadow_toe=0.15,
        highlight_warmth=0.01,
        shadow_coolth=0.10,
        halation_tint=(1.0, 0.26, 0.05),
        default_radius=0.11,
        default_dev=0.23,
        default_strength=0.28,
        dye_channel_mult=(0.98, 0.83, 1.24),
        turbidity_um=(8.4, 5.1, 3.2),
        turbidity_unscattered=(0.64, 0.73, 0.81),
        halation_base_um=124.0,
        remjet_transmission=0.30,
        hd_gamma=(0.6067, 0.6253, 0.6424),
        dir_edge_strength=0.16,
        dir_interlayer=0.10,
        cloud_kappa=1.74,
        spectral_profile="pro_400h",
        hd_toe_slope=(0.9401, 1.0218, 0.9293),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(-0.2547, 0.0542, -0.1284),
        mid_tint_rgb=(0.1465, 0.0993, 0.1699),
        highlight_tint_rgb=(0.0927, 0.1210, 0.1270),
        exposure_bias_ev=0.0546,
        tone_contrast=0.0257,
        dmax_tint_rgb=(0.00005, 0.00081, 0.00014),
        hue_shift_6=(0.0432, 0.1107, 0.0054, 0.0251, 0.0896, 0.0306),
        sat_shift_6=(-0.1015, 0.0841, 0.1593, 0.3399, 0.1336, 0.1449),
        lum_shift_6=(0.0975, 0.0310, -0.0355, -0.0548, -0.0383, 0.0190),
    ),
    "Fujifilm Superia 400": FilmStockPreset(
        name="Fujifilm Superia 400",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.0874, 0.0245, -0.1119),
            (0.0124, 1.0265, -0.0389),
            (-0.0229, -0.0863, 1.1092),
        ),
        subtractive_sat=0.0682,
        black_lift=0.00046,
        shadow_toe=0.16,
        highlight_warmth=0.02,
        shadow_coolth=0.12,
        halation_tint=(1.0, 0.25, 0.05),
        default_radius=0.13,
        default_dev=0.25,
        default_strength=0.32,
        dye_channel_mult=(1.00, 0.86, 1.27),
        turbidity_um=(8.9, 5.4, 3.4),
        turbidity_unscattered=(0.63, 0.71, 0.79),
        halation_base_um=128.0,
        remjet_transmission=0.34,
        hd_gamma=(0.6311, 0.7209, 0.7340),
        dir_edge_strength=0.18,
        dir_interlayer=0.11,
        cloud_kappa=1.64,
        spectral_profile="superia_400",
        hd_toe_slope=(0.8950, 0.9238, 0.9052),
        hd_shoulder_split=(0.74, 0.75, 0.76),
        native_kelvin=5500.0,
        orange_mask_strength=0.34,
        shadow_tint_rgb=(-0.3335, 0.0870, 0.0355),
        mid_tint_rgb=(0.1958, 0.1021, 0.2693),
        highlight_tint_rgb=(0.1941, -0.0770, 0.0630),
        exposure_bias_ev=-0.1309,
        tone_contrast=-0.1155,
        dmax_tint_rgb=(0.00077, 0.00067, 0.00005),
        hue_shift_6=(0.0306, 0.1763, 0.0796, 0.0209, 0.1576, 0.0814),
        sat_shift_6=(-0.2074, -0.1168, 0.0678, 0.1103, -0.0582, 0.0580),
        lum_shift_6=(0.0869, 0.0172, -0.0313, -0.0100, 0.0227, 0.0291),
    ),
    "Fujichrome Provia 100F": FilmStockPreset(
        name="Fujichrome Provia 100F",
        bw=False,
        bw_weights=(0.2126, 0.7152, 0.0722),
        matrix=(
            (1.1309, -0.0459, -0.0850),
            (-0.0032, 1.1262, -0.1230),
            (-0.0415, -0.0973, 1.1387),
        ),
        subtractive_sat=0.0319,
        black_lift=0.00082,
        shadow_toe=0.14,
        highlight_warmth=0.01,
        shadow_coolth=0.06,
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
        hd_gamma=(0.8431, 0.8587, 0.8677),
        hd_dmin=(0.10, 0.10, 0.10),
        hd_dmax=(2.85, 2.90, 2.95),
        dir_edge_strength=0.18,
        dir_interlayer=0.14,
        cloud_kappa=2.20,
        spectral_profile="provia_100f",
        hd_toe_slope=(0.8699, 1.0032, 0.8865),
        hd_shoulder_split=(0.75, 0.75, 0.75),
        native_kelvin=5500.0,
        orange_mask_strength=0.0,
        shadow_tint_rgb=(0.0233, 0.2076, 0.2369),
        mid_tint_rgb=(0.2070, -0.0453, 0.1253),
        highlight_tint_rgb=(0.1268, -0.0181, 0.0943),
        exposure_bias_ev=0.1899,
        tone_contrast=-0.0120,
        dmax_tint_rgb=(0.00111, 0.00108, 0.00106),
        hue_shift_6=(-0.0409, 0.0569, 0.0868, -0.0251, 0.1008, -0.0680),
        sat_shift_6=(-0.2032, -0.1083, 0.1048, 0.3323, 0.0136, 0.1239),
        lum_shift_6=(0.0655, -0.0039, -0.0619, -0.0113, 0.0355, 0.0068),
    ),
    "Kodak 5222 Double-X (B&W)": FilmStockPreset(
        name="Kodak 5222 Double-X (B&W)",
        bw=True,
        bw_weights=(0.3139, 0.5282, 0.1579),
        matrix=(
            (1.0000, 0.0000, 0.0000),
            (0.0000, 1.0000, 0.0000),
            (0.0000, 0.0000, 1.0000),
        ),
        subtractive_sat=0.0000,
        black_lift=0.00063,
        shadow_toe=0.24,
        highlight_warmth=0.0,
        shadow_coolth=0.0,
        halation_tint=(1.0, 1.0, 1.0),
        default_radius=0.13,
        default_dev=0.27,
        default_strength=0.34,
        dye_channel_mult=(1.0, 1.0, 1.0),
        turbidity_um=(7.4, 7.4, 7.4),
        turbidity_unscattered=(0.67, 0.67, 0.67),
        halation_base_um=130.0,
        remjet_transmission=0.26,
        hd_gamma=(0.6867, 0.6867, 0.6867),
        dir_edge_strength=0.22,
        dir_interlayer=0.0,
        cloud_kappa=11.0,
        spectral_profile="double_x_5222",
        exposure_bias_ev=0.3489,
        hd_toe_slope=(0.9408, 0.9408, 0.9408),
        shadow_tint_rgb=(0.0000, 0.0000, 0.0000),
        mid_tint_rgb=(0.0000, 0.0000, 0.0000),
        highlight_tint_rgb=(0.0000, 0.0000, 0.0000),
        tone_contrast=-0.1644,
        dmax_tint_rgb=(0.00000, 0.00000, 0.00000),
        hue_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
        sat_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
        lum_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
    ),
    "Ilford Delta 100 (B&W)": FilmStockPreset(
        name="Ilford Delta 100 (B&W)",
        bw=True,
        bw_weights=(0.2932, 0.5553, 0.1515),
        matrix=(
            (1.0000, 0.0000, 0.0000),
            (0.0000, 1.0000, 0.0000),
            (0.0000, 0.0000, 1.0000),
        ),
        subtractive_sat=0.0000,
        black_lift=0.00079,
        shadow_toe=0.20,
        highlight_warmth=0.0,
        shadow_coolth=0.0,
        halation_tint=(1.0, 1.0, 1.0),
        default_radius=0.08,
        default_dev=0.20,
        default_strength=0.24,
        dye_channel_mult=(1.0, 1.0, 1.0),
        turbidity_um=(5.8, 5.8, 5.8),
        turbidity_unscattered=(0.74, 0.74, 0.74),
        halation_base_um=115.0,
        remjet_transmission=0.22,
        hd_gamma=(0.7131, 0.7131, 0.7131),
        dir_edge_strength=0.18,
        dir_interlayer=0.0,
        cloud_kappa=12.0,
        spectral_profile="delta_100",
        exposure_bias_ev=0.3231,
        hd_toe_slope=(0.8413, 0.8413, 0.8413),
        shadow_tint_rgb=(0.0000, 0.0000, 0.0000),
        mid_tint_rgb=(0.0000, 0.0000, 0.0000),
        highlight_tint_rgb=(0.0000, 0.0000, 0.0000),
        tone_contrast=-0.0089,
        dmax_tint_rgb=(0.00000, 0.00000, 0.00000),
        hue_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
        sat_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
        lum_shift_6=(0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000),
    ),
}


def reload_stock_presets(directories=None) -> Dict[str, FilmStockPreset]:
    """Reload external JSON look presets in-place while preserving FILM_STOCK_PRESETS dict identity."""
    from .preset_loader import load_json_stock_presets

    loaded = load_json_stock_presets(BUILTIN_FILM_STOCK_PRESETS, directories=directories)
    EXTERNAL_STOCK_PRESETS.clear()
    EXTERNAL_STOCK_PRESETS.update(loaded)
    FILM_STOCK_PRESETS.clear()
    FILM_STOCK_PRESETS.update(BUILTIN_FILM_STOCK_PRESETS)
    FILM_STOCK_PRESETS.update(EXTERNAL_STOCK_PRESETS)
    return EXTERNAL_STOCK_PRESETS


def list_stock_presets_metadata() -> list[Dict[str, object]]:
    """Return lightweight metadata for built-in stocks and loaded external JSON looks."""
    out = []
    for name, st in FILM_STOCK_PRESETS.items():
        out.append(
            {
                "name": name,
                "category": st.category or "",
                "subtitle": st.subtitle or "",
                "description": st.description or "",
                "is_external": bool(st.source_file),
                "grain_radius": float(st.default_radius),
                "grain_strength": float(st.default_strength),
                "grain_dev": float(st.default_dev),
            }
        )
    return out


def get_stock_grain_defaults(film_stock: str) -> Tuple[float, float, float]:
    """Return calibrated (grain_radius, grain_strength, grain_dev) for a film stock."""
    st = FILM_STOCK_PRESETS.get(film_stock, BUILTIN_FILM_STOCK_PRESETS["Clean (Grain Only)"])
    return (float(st.default_radius), float(st.default_strength), float(st.default_dev))


EXTERNAL_STOCK_PRESETS: Dict[str, FilmStockPreset] = {}
FILM_STOCK_PRESETS: Dict[str, FilmStockPreset] = dict(BUILTIN_FILM_STOCK_PRESETS)
reload_stock_presets()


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
