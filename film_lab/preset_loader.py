"""External JSON preset & Cinema Look loader with strict schema and path validation."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger("ComfyUI-FilmLab")

LOOK_SCHEMA_VERSION = "filmlab_look@1.0"
_MAX_PRESET_BYTES = 262_144

_TUPLE3_FIELDS = (
    "bw_weights",
    "halation_tint",
    "dye_channel_mult",
    "turbidity_um",
    "turbidity_unscattered",
    "hd_gamma",
    "hd_dmin",
    "hd_dmax",
    "hd_toe_slope",
    "hd_shoulder_split",
    "shadow_tint_rgb",
    "mid_tint_rgb",
    "highlight_tint_rgb",
    "dmax_tint_rgb",
)
_TUPLE6_FIELDS = ("hue_shift_6", "sat_shift_6", "lum_shift_6")
_LUMA_GRID_BOUNDS: Dict[str, Tuple[float, float]] = {
    "hue_shift_luma": (-0.80, 0.80),
    "sat_shift_luma": (-0.85, 0.85),
    "lum_shift_luma": (-0.65, 0.65),
}
_BOOL_FIELDS = ("bw", "is_reversal")
_STR_FIELDS = ("spectral_profile",)
_FLOAT_FIELDS = (
    "subtractive_sat",
    "black_lift",
    "shadow_toe",
    "highlight_warmth",
    "shadow_coolth",
    "default_radius",
    "default_dev",
    "default_strength",
    "halation_base_um",
    "remjet_transmission",
    "hd_shoulder",
    "hd_toe",
    "dir_edge_strength",
    "dir_interlayer",
    "dir_diffusion_um",
    "cloud_kappa",
    "native_kelvin",
    "orange_mask_strength",
    "exposure_bias_ev",
    "tone_contrast",
)
_RECOGNIZED_OVERRIDE_FIELDS = frozenset(
    ("matrix",)
    + _TUPLE3_FIELDS
    + _TUPLE6_FIELDS
    + tuple(_LUMA_GRID_BOUNDS.keys())
    + _BOOL_FIELDS
    + _STR_FIELDS
    + _FLOAT_FIELDS
)


def get_default_preset_dirs() -> Tuple[Path, ...]:
    """Return built-in Cinema Looks and user drop-in JSON preset directories."""
    repo_root = Path(__file__).resolve().parent.parent
    return (repo_root / "presets" / "looks", repo_root / "presets" / "user")


def _to_finite_float(val: Any, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{field_name}: expected finite number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{field_name}: non-finite float value")
    return out


def _validate_float_tuple(val: Any, length: int, field_name: str) -> Tuple[float, ...]:
    if not isinstance(val, (list, tuple)) or len(val) != length:
        raise ValueError(f"{field_name}: expected sequence of length {length}")
    return tuple(_to_finite_float(x, field_name) for x in val)


def _validate_matrix3x3(val: Any) -> Tuple[Tuple[float, float, float], ...]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError("matrix: expected 3x3 nested list")
    rows = []
    for row in val:
        r3 = _validate_float_tuple(row, 3, "matrix")
        rows.append((r3[0], r3[1], r3[2]))
    return tuple(rows)


def _validate_luma_grid(val: Any, field_name: str) -> Optional[Tuple[Tuple[float, ...], ...]]:
    if val is None:
        return None
    if not isinstance(val, (list, tuple)) or len(val) != 6:
        raise ValueError(f"{field_name}: expected 6 hue rows × L lightness nodes (L >= 2)")
    lo, hi = _LUMA_GRID_BOUNDS[field_name]
    rows = []
    expected_len: Optional[int] = None
    for row in val:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            raise ValueError(f"{field_name}: each hue row must have at least 2 lightness nodes")
        if expected_len is None:
            expected_len = len(row)
        elif len(row) != expected_len:
            raise ValueError(f"{field_name}: all 6 hue rows must share the same lightness node count")
        clamped = tuple(min(max(_to_finite_float(x, field_name), lo), hi) for x in row)
        rows.append(clamped)
    return tuple(rows)


def _validate_override_value(key: str, val: Any) -> Any:
    if key == "matrix":
        return _validate_matrix3x3(val)
    if key in _TUPLE3_FIELDS:
        return _validate_float_tuple(val, 3, key)
    if key in _TUPLE6_FIELDS:
        return _validate_float_tuple(val, 6, key)
    if key in _LUMA_GRID_BOUNDS:
        return _validate_luma_grid(val, key)
    if key in _BOOL_FIELDS:
        if not isinstance(val, bool):
            raise ValueError(f"{key}: expected boolean")
        return val
    if key in _STR_FIELDS:
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{key}: expected non-empty string")
        return val.strip()
    if key in _FLOAT_FIELDS:
        num = _to_finite_float(val, key)
        if key == "default_radius":
            num = min(max(num, 0.04), 0.18)
        elif key == "default_strength":
            num = min(max(num, 0.15), 0.45)
        elif key == "default_dev":
            num = min(max(num, 0.0), 0.60)
        elif key == "remjet_transmission":
            num = min(max(num, 0.05), 1.50)
        elif key == "halation_base_um":
            num = min(max(num, 30.0), 400.0)
        elif key == "tone_contrast":
            num = min(max(num, -0.85), 0.85)
        return num
    raise ValueError(f"Unrecognized override field: {key}")


def parse_look_json_dict(
    data: Dict[str, Any],
    base_presets: Mapping[str, Any],
    source_file: Optional[str] = None,
) -> Any:
    """Validate a JSON look dict and instantiate a derived FilmStockPreset via dataclasses.replace."""
    if not isinstance(data, dict):
        raise ValueError("Preset JSON root must be an object")

    schema = data.get("schema")
    if schema is not None and str(schema) != LOOK_SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema '{schema}' (expected '{LOOK_SCHEMA_VERSION}')")

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Preset JSON requires a non-empty string 'name'")
    name = name.strip()

    extends = str(data.get("extends", "Kodak Vision3 500T")).strip() or "Kodak Vision3 500T"
    if extends not in base_presets:
        raise ValueError(f"Preset '{name}' extends unknown base stock '{extends}'")
    base = base_presets[extends]

    raw_category = data.get("category")
    category = str(raw_category).strip() if isinstance(raw_category, str) and raw_category.strip() else "Cinema Looks"
    raw_subtitle = data.get("subtitle")
    subtitle = str(raw_subtitle).strip() if isinstance(raw_subtitle, str) and raw_subtitle.strip() else None
    raw_desc = data.get("description")
    description = str(raw_desc).strip() if isinstance(raw_desc, str) else ""

    raw_overrides: Dict[str, Any] = {}
    nested_ov = data.get("overrides")
    if nested_ov is not None:
        if not isinstance(nested_ov, dict):
            raise ValueError("'overrides' must be a JSON object")
        raw_overrides.update(nested_ov)
    for k, v in data.items():
        if k in _RECOGNIZED_OVERRIDE_FIELDS and k not in raw_overrides:
            raw_overrides[k] = v

    validated: Dict[str, Any] = {}
    for k, v in raw_overrides.items():
        if k not in _RECOGNIZED_OVERRIDE_FIELDS:
            logger.debug("Ignoring unknown field '%s' in preset '%s'", k, name)
            continue
        validated[k] = _validate_override_value(k, v)

    return dataclasses.replace(
        base,
        name=name,
        category=category,
        subtitle=subtitle,
        description=description,
        source_file=source_file,
        **validated,
    )


def load_json_stock_presets(
    base_presets: Mapping[str, Any],
    directories: Optional[Sequence[Path]] = None,
) -> Dict[str, Any]:
    """Scan preset directories for *.json look definitions, skipping invalid or escaping files."""
    dirs = get_default_preset_dirs() if directories is None else tuple(Path(d) for d in directories)
    loaded: Dict[str, Any] = {}

    for dir_path in dirs:
        if not dir_path.exists() or not dir_path.is_dir():
            continue
        dir_real = os.path.realpath(str(dir_path))
        for json_path in sorted(dir_path.glob("*.json")):
            try:
                file_real = os.path.realpath(str(json_path))
                if not (file_real == dir_real or file_real.startswith(dir_real + os.sep)):
                    logger.warning("Skipping preset symlink outside %s: %s", dir_path, json_path.name)
                    continue
                if os.path.getsize(file_real) > _MAX_PRESET_BYTES:
                    logger.warning("Skipping oversized preset (>%d bytes): %s", _MAX_PRESET_BYTES, json_path.name)
                    continue
                with open(file_real, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                preset = parse_look_json_dict(data, base_presets, source_file=str(json_path))
                if preset.name in base_presets:
                    logger.warning(
                        "Skipping external preset '%s' (%s): cannot overwrite built-in stock",
                        preset.name,
                        json_path.name,
                    )
                    continue
                loaded[preset.name] = preset
            except Exception as exc:
                logger.warning("Skipping invalid JSON preset %s: %s", json_path, exc)

    return loaded
