"""Fast backend preview renderer (Fit & true 1:1 100% Crop) + ComfyUI PromptServer route."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import logging
import os
import struct
import threading
import uuid
import zlib
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .color_srgb import (
    NODE_INPUT_COLOR_SPACES,
    OUTPUT_COLOR_SPACES,
    apply_film_stock_color,
    compress_highlights,
    detect_input_color_space,
    expand_highlights,
    from_linear,
    to_display_srgb,
    to_linear,
)
from .dispatch import render_stochastic_grain, run_film_pipeline_streaming
from .optics import LENS_DIFFUSION_FILTERS, OPTICS_PRESET_NAMES, OPTICS_PRESETS, apply_halation_and_bloom, apply_pre_mtf
from .presets import (
    FILM_FORMATS,
    FILM_STOCK_PRESETS,
    GRAIN_MODES,
    list_stock_presets_metadata,
    reload_stock_presets,
)
from .spectral import ILLUMINANT_FILTERS, READOUT_MODES

logger = logging.getLogger("ComfyUI-FilmLab")

_ROUTES_REGISTERED = False
_CACHE_LOCK = threading.Lock()
_GPU_RENDER_LOCK = threading.Lock()
_SOURCE_CACHE: "OrderedDict[str, torch.Tensor]" = OrderedDict()
_TENSOR_CACHE: "OrderedDict[str, torch.Tensor]" = OrderedDict()
_MAX_CACHE_ITEMS = 8
_MAX_TENSOR_ITEMS = 16


def cache_input_tensor(tensor_bhwc: torch.Tensor) -> str:
    """Cache frame 0 of an exact float32 input tensor so live preview matches HDR/Log/ACES nodes."""
    key = f"tensor:{uuid.uuid4().hex[:16]}"
    snap = tensor_bhwc[:1, ..., :3].detach().float().cpu().contiguous()
    with _CACHE_LOCK:
        _TENSOR_CACHE[key] = snap
        _TENSOR_CACHE.move_to_end(key)
        while len(_TENSOR_CACHE) > _MAX_TENSOR_ITEMS:
            _TENSOR_CACHE.popitem(last=False)
    return key


def _tensor_cache_get(key: str) -> Optional[torch.Tensor]:
    with _CACHE_LOCK:
        val = _TENSOR_CACHE.get(key)
        if val is not None:
            _TENSOR_CACHE.move_to_end(key)
        return val


def _cache_put(key: str, tensor_bhwc: torch.Tensor) -> None:
    with _CACHE_LOCK:
        _SOURCE_CACHE[key] = tensor_bhwc
        _SOURCE_CACHE.move_to_end(key)
        while len(_SOURCE_CACHE) > _MAX_CACHE_ITEMS:
            _SOURCE_CACHE.popitem(last=False)


def _cache_get(key: str) -> Optional[torch.Tensor]:
    with _CACHE_LOCK:
        val = _SOURCE_CACHE.get(key)
        if val is not None:
            _SOURCE_CACHE.move_to_end(key)
        return val


def _resolve_optics_kwargs(p: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve effective optics kwargs with optics_preset fallback without overwriting explicit sliders."""
    preset_name = str(p.get("optics_preset", "Custom (Manual)"))
    opt_cfg = OPTICS_PRESETS.get(preset_name, {})
    opt_def = OPTICS_PRESETS["Modern Cinema (Clean)"]

    def _opt(key: str, default: Any) -> Any:
        if key not in p:
            return opt_cfg.get(key, default)
        cur_val = p[key]
        if not opt_cfg or preset_name == "Modern Cinema (Clean)":
            return cur_val
        def_val = opt_def.get(key, default)
        if isinstance(def_val, str):
            return opt_cfg[key] if cur_val == def_val else cur_val
        return opt_cfg[key] if abs(float(cur_val) - float(def_val)) < 1e-6 else cur_val

    return {
        "lens_diffusion_filter": str(_opt("lens_diffusion_filter", "Black Pro-Mist")),
        "diffusion_strength": float(_opt("diffusion_strength", 0.0)),
        "anamorphic_squeeze": str(_opt("anamorphic_squeeze", "1.0x")),
        "lens_edge_softness": float(_opt("lens_edge_softness", 0.0)),
        "chromatic_aberration": float(_opt("chromatic_aberration", 0.0)),
        "anamorphic_flare": float(_opt("anamorphic_flare", 0.0)),
        "anamorphic_flare_tint": str(_opt("anamorphic_flare_tint", "Blue")),
        "lens_vignette": float(_opt("lens_vignette", 0.0)),
        "halation_strength": float(_opt("halation_strength", 0.28)),
        "halation_radius": max(2.0, float(_opt("halation_radius", 28.0))),
        "halation_aura": float(_opt("halation_aura", 0.25)),
        "halation_threshold": float(_opt("halation_threshold", 0.62)),
        "bloom_strength": float(_opt("bloom_strength", 0.06)),
        "turbidity_strength": float(_opt("turbidity_strength", 0.75)),
        "veiling_glare": float(_opt("veiling_glare", 0.60)),
        "pre_mtf_blur": float(_opt("pre_mtf_blur", 0.0)),
        "film_damage": float(_opt("film_damage", 0.0)),
        "scanner_acutance": float(_opt("scanner_acutance", 0.08)),
    }


def _stock_category(stock_name: str, stock: Any) -> str:
    custom_cat = getattr(stock, "category", None)
    if isinstance(custom_cat, str) and custom_cat.strip():
        return custom_cat.strip()
    if getattr(stock, "bw", False):
        return "B&W"
    if getattr(stock, "is_reversal", False):
        return "Slide / Reversal"
    if any(k in stock_name for k in ("Vision3", "CineStill", "Eterna")):
        return "Cinema Negative"
    if stock_name == "Clean (Grain Only)":
        return "Neutral"
    return "Still Negative"


def _stock_subtitle(stock_name: str, stock: Any) -> str:
    custom_sub = getattr(stock, "subtitle", None)
    if isinstance(custom_sub, str) and custom_sub.strip():
        return custom_sub.strip()
    if stock_name == "Clean (Grain Only)":
        return "Identity Color · Grain Only"
    if getattr(stock, "bw", False):
        return f"B&W Silver · {int(round(stock.native_kelvin))}K"
    if getattr(stock, "is_reversal", False):
        return "E-6 Slide · Reversal"
    kelvin = int(round(getattr(stock, "native_kelvin", 5500.0)))
    if getattr(stock, "remjet_transmission", 0.3) >= 0.9:
        return f"{kelvin}K · No Remjet"
    if any(k in stock_name for k in ("Vision3", "Eterna")):
        return f"{kelvin}K · Cinema Neg"
    return f"{kelvin}K · Still Neg"


def _space_category(name: str, is_output: bool = False) -> str:
    if name in ("Auto (Detect)", "Match Input", "sRGB", "Rec.709"):
        return "Display" if is_output else "Auto & Display"
    if name.startswith("HDR") or name in ("Linear", "ACEScg"):
        return "HDR & Linear"
    return "Cinema Log"


def _resize_thumb(frame: torch.Tensor, thumb_width: int) -> Tuple[torch.Tensor, int, int]:
    _, orig_h, orig_w, _ = frame.shape
    tw = max(64, min(int(thumb_width), 320))
    scale = min(1.0, float(tw) / max(orig_h, orig_w))
    fh = max(16, int(round(orig_h * scale)))
    fw = max(16, int(round(orig_w * scale)))
    if fh != orig_h or fw != orig_w:
        thumb = (
            F.interpolate(frame.permute(0, 3, 1, 2), size=(fh, fw), mode="area")
            .permute(0, 2, 3, 1)
            .contiguous()
        )
    else:
        thumb = frame.contiguous()
    return thumb, fw, fh


def _gallery_base_kwargs(p: Dict[str, Any], eff_in: str, raw_out_space: str, ref_w: int) -> Dict[str, Any]:
    return {
        "film_stock": str(p.get("film_stock", "Kodak Vision3 500T")),
        "film_format": str(p.get("film_format", "35mm 4-Perf")),
        "readout_mode": str(p.get("readout_mode", "Scanner (Direct)")),
        "illuminant_filter": str(p.get("illuminant_filter", "Auto (Stock Balanced)")),
        "quality": "draft",
        "optics_preset": "Custom (Manual)",
        "highlight_expansion": float(p.get("highlight_expansion", 0.65)),
        "gate_weave": 0.0,
        "film_breath": 0.0,
        "gate_overscan": 0.0,
        "callier_factor": float(p.get("callier_factor", 0.20)),
        "exposure_ev": float(p.get("exposure_ev", 0.0)),
        "push_pull": float(p.get("push_pull", 0.0)),
        "printer_red": float(p.get("printer_red", 0.0)),
        "printer_green": float(p.get("printer_green", 0.0)),
        "printer_blue": float(p.get("printer_blue", 0.0)),
        "bleach_bypass": float(p.get("bleach_bypass", 0.0)),
        "pre_flash": float(p.get("pre_flash", 0.0)),
        "dir_strength": float(p.get("dir_strength", 0.85)),
        "color_strength": float(p.get("color_strength", 0.85)),
        "warmth": float(p.get("warmth", 0.0)),
        "subtractive_sat_offset": float(p.get("subtractive_sat_offset", 0.0)),
        "shadow_toe_offset": float(p.get("shadow_toe_offset", 0.0)),
        "black_lift_offset": float(p.get("black_lift_offset", 0.0)),
        "dither": "Off",
        "input_space": eff_in,
        "output_space": raw_out_space,
        "chunk_size": 1,
        "backend": str(p.get("backend", "auto")),
        "reference_frame_width": ref_w,
        "seed": int(p.get("seed", 12345)),
        "temporal_seed": "fixed",
    }


def _encode_tensor_data_url(vis_bhwc: torch.Tensor) -> str:
    b64 = base64.b64encode(_tensor_to_png_bytes(vis_bhwc)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _prepare_gallery_context(
    img_bhwc: torch.Tensor,
    params: Optional[Dict[str, Any]],
    thumb_width: int,
) -> Dict[str, Any]:
    if img_bhwc.dim() == 3:
        img_bhwc = img_bhwc.unsqueeze(0)
    frame = img_bhwc[:1, ..., :3].float().cpu()
    p = params or {}
    input_space = str(p.get("input_space", "Auto (Detect)"))
    detected_space = detect_input_color_space(frame)
    eff_in = detected_space if input_space == "Auto (Detect)" else input_space
    raw_out_space = str(p.get("output_space", "sRGB"))
    eff_out = eff_in if (not raw_out_space or raw_out_space == "Match Input") else raw_out_space
    thumb, fw, _ = _resize_thumb(frame, thumb_width)
    _, orig_h, orig_w, _ = frame.shape
    return {
        "frame": frame,
        "p": p,
        "detected_space": detected_space,
        "eff_in": eff_in,
        "raw_out_space": raw_out_space,
        "eff_out": eff_out,
        "thumb": thumb,
        "fw": fw,
        "orig_h": orig_h,
        "orig_w": orig_w,
        "opt_args": _resolve_optics_kwargs(p),
        "base_kw": _gallery_base_kwargs(p, eff_in, raw_out_space, fw),
    }


def _render_gallery_item(
    patch: torch.Tensor,
    *,
    name: str,
    category: str,
    subtitle: str,
    is_crop: bool,
    display_space: str,
    run_kwargs: Dict[str, Any],
    raw_display: bool = False,
) -> Dict[str, Any]:
    rendered = run_film_pipeline_streaming(patch, **run_kwargs)
    if raw_display:
        vis = rendered.clamp(0.0, 1.0)
    elif display_space != "sRGB" or float(rendered.max().item()) > 1.05 or float(rendered.min().item()) < -0.01:
        vis = to_display_srgb(rendered, display_space)
    else:
        vis = rendered
    return {
        "name": name,
        "category": category,
        "subtitle": subtitle,
        "is_crop": is_crop,
        "data_url": _encode_tensor_data_url(vis),
    }


def _render_grain_crop_item(
    crop_patch: torch.Tensor,
    ctx: Dict[str, Any],
    *,
    name: str,
    category: str,
    subtitle: str,
    crop_quality: str,
    overrides: Dict[str, Any],
) -> Dict[str, Any]:
    p = ctx["p"]
    kw = {
        **ctx["base_kw"],
        **ctx["opt_args"],
        "enable_grain": True,
        "enable_lens_optics": False,
        "enable_halation_gate": False,
        "enable_film_color": bool(p.get("enable_film_color", True)),
        "quality": crop_quality,
        "grain_mode": str(p.get("grain_mode", "dye_clouds")),
        "grain_radius": float(p.get("grain_radius", 0.13)),
        "grain_dev": float(p.get("grain_dev", 0.22)),
        "sigma_filter": float(p.get("sigma_filter", 0.65)),
        "grain_strength": float(p.get("grain_strength", 0.32)),
        "cloud_softness": float(p.get("cloud_softness", 1.0)),
        "color_correlation": float(p.get("color_correlation", 0.68)),
        "reference_frame_width": ctx["orig_w"],
        **overrides,
    }
    return _render_gallery_item(
        crop_patch,
        name=name,
        category=category,
        subtitle=subtitle,
        is_crop=True,
        display_space=ctx["eff_out"],
        run_kwargs=kw,
    )


def render_stock_gallery(
    img_bhwc: torch.Tensor,
    params: Optional[Dict[str, Any]] = None,
    thumb_width: int = 192,
) -> list[Dict[str, Any]]:
    """Render fast grain-free thumbnail previews for every film stock in FILM_STOCK_PRESETS."""
    ctx = _prepare_gallery_context(img_bhwc, params, thumb_width)
    p = ctx["p"]

    results = []
    for stock_name, stock in FILM_STOCK_PRESETS.items():
        kw = {
            **ctx["base_kw"],
            **ctx["opt_args"],
            "enable_grain": False,
            "enable_lens_optics": bool(p.get("enable_lens_optics", p.get("enable_halation_gate", True))),
            "enable_halation_gate": bool(p.get("enable_halation_gate", True)),
            "enable_film_color": True,
            "film_stock": stock_name,
        }
        item = _render_gallery_item(
            ctx["thumb"],
            name=stock_name,
            category=_stock_category(stock_name, stock),
            subtitle=_stock_subtitle(stock_name, stock),
            is_crop=False,
            display_space=ctx["eff_out"],
            run_kwargs=kw,
        )
        item["bw"] = bool(stock.bw)
        item["is_reversal"] = bool(stock.is_reversal)
        item["description"] = str(getattr(stock, "description", "") or "")
        item["is_external"] = bool(getattr(stock, "source_file", None))
        item["grain"] = {
            "grain_radius": float(stock.default_radius),
            "grain_strength": float(stock.default_strength),
            "grain_dev": float(stock.default_dev),
        }
        results.append(item)
    return results


_FORMAT_SUBTITLES = {
    "65mm IMAX": "70.4mm Gate · Ultra-Fine",
    "35mm VistaVision": "36.0mm Gate · Full Frame",
    "35mm 4-Perf": "24.9mm Gate · Standard",
    "Super 16mm": "12.5mm Gate · Gritty 16mm",
    "Super 8": "5.8mm Gate · Heavy 8mm",
    "Custom (Pixels)": "Manual Radius in px",
}

_GRAIN_MODE_META = {
    "dye_clouds": ("Grain Physics", "Translucent CMY Dye Clouds"),
    "luminance": ("Grain Physics", "Achromatic Silver Luma"),
    "rgb": ("Grain Physics", "Uncorrelated RGB Channels"),
}

_OPTICS_SUBTITLES = {
    "Modern Cinema (Clean)": "Clean glass · Subtle halation",
    "Black Pro-Mist 1/4": "Highlight mist · Contrast bloom",
    "Glimmerglass (Dreamy Glow)": "Dreamy sparkle glow",
    "Vintage 1970s Prime": "Warm veil · Vignette · Soft MTF",
    "Night Neon (Heavy Halation)": "Strong red backscatter",
    "Archival / Home Movie": "Heavy weave · Dust · Bloom",
    "Studio Technical (Crisp)": "Razor sharp · Minimal flare",
    "Anamorphic Scope (2x)": "2x squeeze · Blue flare · Edge MTF",
    "Custom (Manual)": "Uses your manual sliders",
}

_DIFFUSION_SUBTITLES = {
    "Black Pro-Mist": "Shadow-preserving halation mist",
    "Glimmerglass": "Crisp sparkle highlight halo",
    "Hollywood Black Magic": "Warm vintage soft veil",
}


def render_option_gallery(
    img_bhwc: torch.Tensor,
    field_name: str,
    params: Optional[Dict[str, Any]] = None,
    thumb_width: int = 192,
) -> list[Dict[str, Any]]:
    """Render live visual preview thumbnails for any supported FilmLab selector field."""
    if field_name == "film_stock":
        return render_stock_gallery(img_bhwc, params=params, thumb_width=thumb_width)

    ctx = _prepare_gallery_context(img_bhwc, params, thumb_width)
    p = ctx["p"]
    thumb = ctx["thumb"]
    opt_args = ctx["opt_args"]
    base_kw = ctx["base_kw"]
    eff_out = ctx["eff_out"]

    crop_sz = max(96, min(int(thumb_width), ctx["orig_h"], ctx["orig_w"], 160))
    crop_quality = "fast" if torch.cuda.is_available() else "draft"
    x0, y0, x1, y1 = _compute_crop_rect(ctx["orig_h"], ctx["orig_w"], 0.5, 0.5, crop_sz)
    crop_patch = ctx["frame"][:, y0:y1, x0:x1, :].contiguous()

    if field_name == "readout_mode":
        return [
            _render_gallery_item(
                thumb,
                name=m,
                category="Film Scanners" if m.startswith("Scanner") else "Optical Prints & Paper",
                subtitle="Flat / Lab Scan" if m.startswith("Scanner") else "Beer-Lambert Print LUT",
                is_crop=False,
                display_space=eff_out,
                run_kwargs={
                    **base_kw,
                    **opt_args,
                    "enable_grain": False,
                    "enable_lens_optics": bool(p.get("enable_lens_optics", p.get("enable_halation_gate", True))),
                    "enable_halation_gate": bool(p.get("enable_halation_gate", True)),
                    "enable_film_color": True,
                    "readout_mode": m,
                },
            )
            for m in READOUT_MODES
        ]

    if field_name == "optics_preset":
        return [
            _render_gallery_item(
                thumb,
                name=preset_name,
                category="Optical Look Presets",
                subtitle=_OPTICS_SUBTITLES.get(preset_name, "Optical character"),
                is_crop=False,
                display_space=eff_out,
                run_kwargs={
                    **base_kw,
                    **_resolve_optics_kwargs(
                        {**p, "optics_preset": "Custom (Manual)"}
                        if preset_name == "Custom (Manual)"
                        else {"optics_preset": preset_name}
                    ),
                    "enable_grain": False,
                    "enable_lens_optics": True,
                    "enable_halation_gate": True,
                    "enable_film_color": bool(p.get("enable_film_color", True)),
                },
            )
            for preset_name in OPTICS_PRESET_NAMES
        ]

    if field_name == "film_format":
        g_strength = max(float(p.get("grain_strength", 0.32)), 0.36)
        return [
            _render_grain_crop_item(
                crop_patch,
                ctx,
                name=fmt_name,
                category="1:1 Sensor / Gate Crops",
                subtitle=_FORMAT_SUBTITLES.get(fmt_name, "Film Gate"),
                crop_quality=crop_quality,
                overrides={"film_format": fmt_name, "grain_strength": g_strength},
            )
            for fmt_name in FILM_FORMATS.keys()
        ]

    if field_name == "illuminant_filter":
        return [
            _render_gallery_item(
                thumb,
                name=ill_name,
                category="Illuminant & Wratten Filters",
                subtitle="Color Temperature Balance",
                is_crop=False,
                display_space=eff_out,
                run_kwargs={
                    **base_kw,
                    **opt_args,
                    "illuminant_filter": ill_name,
                    "enable_grain": False,
                    "enable_lens_optics": bool(p.get("enable_lens_optics", p.get("enable_halation_gate", True))),
                    "enable_halation_gate": bool(p.get("enable_halation_gate", True)),
                    "enable_film_color": True,
                },
            )
            for ill_name in ILLUMINANT_FILTERS
        ]

    if field_name == "lens_diffusion_filter":
        diff_opt = {**opt_args, "diffusion_strength": max(float(opt_args.get("diffusion_strength", 0.0)), 0.55)}
        return [
            _render_gallery_item(
                thumb,
                name=flt_name,
                category="Diffusion Filter Glass",
                subtitle=_DIFFUSION_SUBTITLES.get(flt_name, "Pre-lens diffusion"),
                is_crop=False,
                display_space=eff_out,
                run_kwargs={
                    **base_kw,
                    **diff_opt,
                    "lens_diffusion_filter": flt_name,
                    "enable_grain": False,
                    "enable_lens_optics": True,
                    "enable_halation_gate": bool(p.get("enable_halation_gate", True)),
                    "enable_film_color": bool(p.get("enable_film_color", True)),
                },
            )
            for flt_name in LENS_DIFFUSION_FILTERS
        ]

    if field_name == "grain_mode":
        g_strength = max(float(p.get("grain_strength", 0.32)), 0.48)
        g_rad = max(float(p.get("grain_radius", 0.13)), 0.16)
        return [
            _render_grain_crop_item(
                crop_patch,
                ctx,
                name=gm,
                category=_GRAIN_MODE_META.get(gm, ("Grain Physics", gm))[0],
                subtitle=_GRAIN_MODE_META.get(gm, ("Grain Physics", gm))[1],
                crop_quality=crop_quality,
                overrides={"grain_mode": gm, "grain_strength": g_strength, "grain_radius": g_rad},
            )
            for gm in GRAIN_MODES
        ]

    if field_name == "input_space":
        detected = ctx["detected_space"]
        return [
            {
                "name": sp,
                "category": _space_category(sp, is_output=False),
                "subtitle": f"Detected: {detected}" if sp == "Auto (Detect)" else f"Decode {sp} -> Linear",
                "is_crop": False,
                "data_url": _encode_tensor_data_url(to_display_srgb(thumb, detected if sp == "Auto (Detect)" else sp)),
            }
            for sp in NODE_INPUT_COLOR_SPACES
        ]

    if field_name == "output_space":
        eff_in = ctx["eff_in"]
        return [
            _render_gallery_item(
                thumb,
                name=sp,
                category=_space_category(sp, is_output=True),
                subtitle=f"Keep {eff_in}" if sp == "Match Input" else ("Standard View" if sp == "sRGB" else f"Raw {sp} Signal"),
                is_crop=False,
                display_space="sRGB",
                run_kwargs={
                    **base_kw,
                    **opt_args,
                    "enable_grain": False,
                    "enable_lens_optics": bool(p.get("enable_lens_optics", p.get("enable_halation_gate", True))),
                    "enable_halation_gate": bool(p.get("enable_halation_gate", True)),
                    "enable_film_color": bool(p.get("enable_film_color", True)),
                    "output_space": sp,
                },
                raw_display=True,
            )
            for sp in OUTPUT_COLOR_SPACES
        ]

    raise ValueError(f"Unsupported gallery field: {field_name}")


def _resolve_motion_kwarg(p: Dict[str, Any], key: str, default: float) -> float:
    preset_name = str(p.get("optics_preset", "Custom (Manual)"))
    opt_cfg = OPTICS_PRESETS.get(preset_name, {})
    opt_def = OPTICS_PRESETS["Modern Cinema (Clean)"]
    if key not in p:
        return float(opt_cfg.get(key, default))
    cur_val = float(p[key])
    if not opt_cfg or preset_name == "Modern Cinema (Clean)":
        return cur_val
    def_val = float(opt_def.get(key, default))
    return float(opt_cfg[key]) if abs(cur_val - def_val) < 1e-6 else cur_val


def _cap_preview_quality(quality: str, mode: str = "fit", max_fit_size: int = 512) -> str:
    q = str(quality or "balanced")
    if mode == "crop":
        return q
    if q == "ultra" and not torch.cuda.is_available() and int(max_fit_size) > 768:
        return "high"
    return q


def _compute_crop_rect(
    orig_h: int,
    orig_w: int,
    cx: float,
    cy: float,
    crop_size: int,
) -> Tuple[int, int, int, int]:
    cw = min(max(64, int(crop_size)), orig_w)
    ch = min(max(64, int(crop_size)), orig_h)
    center_x = min(max(float(cx), 0.0), 1.0) * orig_w
    center_y = min(max(float(cy), 0.0), 1.0) * orig_h
    x0 = int(round(center_x - cw * 0.5))
    y0 = int(round(center_y - ch * 0.5))
    x0 = max(0, min(orig_w - cw, x0))
    y0 = max(0, min(orig_h - ch, y0))
    return x0, y0, x0 + cw, y0 + ch


def render_preview_tensor(
    image_bhwc: torch.Tensor,
    node_class: str,
    params: Dict[str, Any],
    *,
    mode: str = "fit",
    cx: float = 0.5,
    cy: float = 0.5,
    crop_size: int = 384,
    max_fit_size: int = 512,
    bypass: bool = False,
    backend: str = "auto",
    preview_frame: int = 0,
    preview_motion: bool = False,
    raw_output_signal: bool = False,
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int, int, int]]:
    """Render a Fit or exact 1:1 100%-Crop preview tensor for any FilmLab node.

    Returns (preview_bhwc [1, h, w, 3], (orig_h, orig_w), (x0, y0, x1, y1)).
    """
    if image_bhwc.dim() != 4 or image_bhwc.shape[0] < 1:
        raise ValueError(f"Expected [B, H, W, C] tensor, got {tuple(image_bhwc.shape)}")

    frame = image_bhwc[:1, ..., :3].float()
    _, orig_h, orig_w, _ = frame.shape

    if mode == "crop":
        x0, y0, x1, y1 = _compute_crop_rect(orig_h, orig_w, cx, cy, crop_size)
        pad = 0 if bypass else 32
        px0 = max(0, x0 - pad)
        py0 = max(0, y0 - pad)
        px1 = min(orig_w, x1 + pad)
        py1 = min(orig_h, y1 + pad)
        patch = frame[:, py0:py1, px0:px1, :].contiguous()
        ref_w = orig_w
        rad_scale = 1.0
        opt_scale = 1.0
        u0 = (2.0 * px0 / max(orig_w - 1, 1)) - 1.0
        u1 = (2.0 * (px1 - 1) / max(orig_w - 1, 1)) - 1.0
        v0 = (2.0 * py0 / max(orig_h - 1, 1)) - 1.0
        v1 = (2.0 * (py1 - 1) / max(orig_h - 1, 1)) - 1.0
        crop_uv_rect: Optional[Tuple[float, float, float, float]] = (u0, v0, u1, v1)
        full_aspect: Optional[float] = float(orig_h) / max(float(orig_w), 1.0)
    else:
        x0, y0, x1, y1 = 0, 0, orig_w, orig_h
        max_dim = max(orig_h, orig_w)
        if max_dim > max_fit_size:
            scale = float(max_fit_size) / float(max_dim)
            fh = max(16, int(round(orig_h * scale)))
            fw = max(16, int(round(orig_w * scale)))
            patch = (
                F.interpolate(
                    frame.permute(0, 3, 1, 2),
                    size=(fh, fw),
                    mode="area",
                )
                .permute(0, 2, 3, 1)
                .contiguous()
            )
            rad_scale = float(fw) / float(orig_w)
            opt_scale = rad_scale
            ref_w = fw
        else:
            patch = frame
            rad_scale = 1.0
            opt_scale = 1.0
            ref_w = orig_w
        px0, py0 = 0, 0
        crop_uv_rect = None
        full_aspect = None

    p = params or {}
    input_space = str(p.get("input_space", "Auto (Detect)"))

    if bypass:
        out_patch = to_display_srgb(patch, input_space)
    else:
        raw_out_space = str(p.get("output_space", "sRGB"))
        eff_in_space = detect_input_color_space(patch) if input_space == "Auto (Detect)" else input_space
        eff_out_space = eff_in_space if (not raw_out_space or raw_out_space == "Match Input") else raw_out_space
        film_format = str(p.get("film_format", "35mm 4-Perf"))
        grain_radius = float(p.get("grain_radius", 0.13))
        if film_format == "Custom (Pixels)":
            grain_radius = max(0.005, grain_radius * rad_scale)

        quality = _cap_preview_quality(str(p.get("quality", "balanced")), mode=mode, max_fit_size=max_fit_size)
        seed = int(p.get("seed", 12345))
        be = str(p.get("backend", backend))

        if node_class == "FilmLabEmulation":
            opt_args = _resolve_optics_kwargs(p)
            eff_dither = str(p["dither"]) if "dither" in p else "Off"
            motion_active = bool(preview_motion) or int(preview_frame) > 0
            eff_weave = _resolve_motion_kwarg(p, "gate_weave", 0.50) if motion_active else 0.0
            eff_breath = _resolve_motion_kwarg(p, "film_breath", 0.0) if motion_active else 0.0
            eff_temporal = str(p.get("temporal_seed", "per_frame")) if motion_active else "fixed"
            eff_frame_offset = max(0, int(preview_frame))

            out_patch = run_film_pipeline_streaming(
                patch,
                enable_grain=bool(p.get("enable_grain", True)),
                enable_lens_optics=bool(p.get("enable_lens_optics", p.get("enable_halation_gate", True))),
                enable_halation_gate=bool(p.get("enable_halation_gate", True)),
                enable_film_color=bool(p.get("enable_film_color", True)),
                film_stock=str(p.get("film_stock", "Kodak Vision3 500T")),
                film_format=film_format,
                readout_mode=str(p.get("readout_mode", "Scanner (Direct)")),
                illuminant_filter=str(p.get("illuminant_filter", "Auto (Stock Balanced)")),
                quality=quality,
                grain_mode=str(p.get("grain_mode", "dye_clouds")),
                grain_radius=grain_radius,
                grain_dev=float(p.get("grain_dev", 0.22)),
                sigma_filter=float(p.get("sigma_filter", 0.65)),
                grain_strength=float(p.get("grain_strength", 0.32)),
                print_grain_strength=float(p.get("print_grain_strength", 0.35)),
                cloud_softness=float(p.get("cloud_softness", 1.0)),
                color_correlation=float(p.get("color_correlation", 0.68)),
                optics_preset="Custom (Manual)",
                highlight_expansion=float(p.get("highlight_expansion", 0.65)),
                **opt_args,
                gate_weave=eff_weave,
                film_breath=eff_breath,
                gate_overscan=0.0,
                callier_factor=float(p.get("callier_factor", 0.20)),
                exposure_ev=float(p.get("exposure_ev", 0.0)),
                push_pull=float(p.get("push_pull", 0.0)),
                printer_red=float(p.get("printer_red", 0.0)),
                printer_green=float(p.get("printer_green", 0.0)),
                printer_blue=float(p.get("printer_blue", 0.0)),
                bleach_bypass=float(p.get("bleach_bypass", 0.0)),
                pre_flash=float(p.get("pre_flash", 0.0)),
                dir_strength=float(p.get("dir_strength", 0.85)),
                color_strength=float(p.get("color_strength", 0.85)),
                warmth=float(p.get("warmth", 0.0)),
                subtractive_sat_offset=float(p.get("subtractive_sat_offset", 0.0)),
                shadow_toe_offset=float(p.get("shadow_toe_offset", 0.0)),
                black_lift_offset=float(p.get("black_lift_offset", 0.0)),
                dither=eff_dither,
                seed=seed,
                temporal_seed=eff_temporal,
                constant_planes=bool(p.get("constant_planes", False)),
                augment_radius_jitter=float(p.get("augment_radius_jitter", 0.0)),
                input_space=eff_in_space,
                output_space=raw_out_space,
                chunk_size=1,
                backend=be,
                reference_frame_width=ref_w,
                crop_uv_rect=crop_uv_rect,
                full_aspect=full_aspect,
                frame_offset=eff_frame_offset,
            )
            if not raw_output_signal and (
                eff_out_space != "sRGB" or float(out_patch.max().item()) > 1.05 or float(out_patch.min().item()) < -0.01
            ):
                out_patch = to_display_srgb(out_patch, eff_out_space)
        elif node_class == "FilmLab":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            with torch.inference_mode():
                x = to_linear(patch.to(device=device).permute(0, 3, 1, 2).contiguous(), input_space)
                x = render_stochastic_grain(
                    x,
                    grain_radius=grain_radius,
                    grain_dev=float(p.get("grain_dev", 0.22)),
                    sigma_filter=float(p.get("sigma_filter", 0.45)),
                    quality=quality,
                    grain_mode=str(p.get("grain_mode", "dye_clouds")),
                    grain_strength=float(p.get("grain_strength", 1.0)),
                    color_correlation=float(p.get("color_correlation", 0.35)),
                    film_format=film_format,
                    seed=seed,
                    constant_frame=True,
                    constant_planes=bool(p.get("constant_planes", False)),
                    backend=be,
                    reference_frame_width=ref_w,
                )
                out_patch = from_linear(x, input_space).permute(0, 2, 3, 1).contiguous().cpu()
        elif node_class == "FilmLabHalationWeave":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            with torch.inference_mode():
                x = to_linear(patch.to(device=device).permute(0, 3, 1, 2).contiguous(), input_space)
                hi_exp = float(p.get("highlight_expansion", 0.80))
                x = expand_highlights(x, hi_exp)
                x = apply_pre_mtf(x, float(p.get("pre_mtf_blur", 0.25)) * opt_scale)
                x = apply_halation_and_bloom(
                    x,
                    halation_strength=float(p.get("halation_strength", 0.30)),
                    halation_radius=max(2.0, float(p.get("halation_radius", 24.0)) * opt_scale),
                    halation_threshold=float(p.get("halation_threshold", 0.85)),
                    halation_tint=(
                        float(p.get("halation_red", 1.0)),
                        float(p.get("halation_green", 0.25)),
                        float(p.get("halation_blue", 0.04)),
                    ),
                    bloom_strength=float(p.get("bloom_strength", 0.08)),
                )
                x = compress_highlights(x, hi_exp)
                out_patch = from_linear(x, input_space).permute(0, 2, 3, 1).contiguous().cpu()
        elif node_class == "FilmLabColorSRGB":
            stock_name = str(p.get("film_stock", "Kodak Vision3 500T"))
            stock = FILM_STOCK_PRESETS.get(stock_name, FILM_STOCK_PRESETS["Clean (Grain Only)"])
            sub_sat = max(-0.5, stock.subtractive_sat + float(p.get("subtractive_sat_offset", 0.0)))
            toe = max(0.0, stock.shadow_toe + float(p.get("shadow_toe_offset", 0.0)))
            lift = max(0.0, stock.black_lift + float(p.get("black_lift_offset", 0.0)))
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            with torch.inference_mode():
                x = to_linear(patch.to(device=device).permute(0, 3, 1, 2).contiguous(), input_space)
                x = apply_film_stock_color(
                    x,
                    stock,
                    color_strength=float(p.get("color_strength", 0.75)),
                    subtractive_sat_override=sub_sat,
                    black_lift_override=lift,
                    shadow_toe_override=toe,
                    warmth=float(p.get("warmth", 0.0)),
                )
                out_patch = from_linear(x, input_space).permute(0, 2, 3, 1).contiguous().cpu()
        else:
            out_patch = patch

    if mode == "crop":
        tx0 = x0 - px0
        ty0 = y0 - py0
        tx1 = tx0 + (x1 - x0)
        ty1 = ty0 + (y1 - y0)
        out_patch = out_patch[:, ty0:ty1, tx0:tx1, :].contiguous()

    return out_patch.clamp(min=0.0), (orig_h, orig_w), (x0, y0, x1, y1)


def _pil_to_tensor_bhwc(pil_img: Any) -> torch.Tensor:
    rgb = pil_img.convert("RGB")
    raw = bytearray(rgb.tobytes())
    t = torch.frombuffer(raw, dtype=torch.uint8).view(rgb.height, rgb.width, 3).float() / 255.0
    return t.unsqueeze(0).contiguous()


def _encode_png_stdlib(width: int, height: int, rgb_bytes: bytes) -> bytes:
    """Minimal uncompressed/zlib RGB PNG encoder fallback when Pillow is unavailable."""
    stride = width * 3
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        start = y * stride
        rows.extend(rgb_bytes[start : start + stride])

    def _chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack("!I", len(data)) + body + struct.pack("!I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=1)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _tensor_to_png_bytes(tensor_bhwc: torch.Tensor) -> bytes:
    rgb0 = torch.nan_to_num(tensor_bhwc[0].float(), nan=0.0, posinf=1.0, neginf=0.0)
    if rgb0.numel() > 0 and float(rgb0.max().item()) > 1.05:
        tm = rgb0.clamp(min=0.0)
        tm = tm / (1.0 + 0.35 * tm)
        rgb0 = from_linear(tm, "sRGB")

    arr = (rgb0.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().contiguous()
    h, w, _ = arr.shape
    try:
        raw_bytes = arr.numpy().tobytes()
    except Exception:
        raw_bytes = bytes(arr.view(-1).tolist())
    try:
        from PIL import Image

        img = Image.frombytes("RGB", (w, h), raw_bytes)
        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()
    except ImportError:
        return _encode_png_stdlib(w, h, raw_bytes)


_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}


def _load_first_video_frame_pil_from_source(source_obj: Any) -> Any:
    """Decode the first frame of a video file path or stream via PyAV."""
    import av  # type: ignore

    if isinstance(source_obj, (str, os.PathLike)):
        open_target: Any = os.fspath(source_obj)
    else:
        if hasattr(source_obj, "seek"):
            try:
                source_obj.seek(0)
            except Exception:
                pass
        open_target = source_obj

    with av.open(open_target) as container:
        for frame in container.decode(video=0):
            return frame.to_image()
    raise RuntimeError("No video frames found in stream")


def _load_first_video_frame_pil(path: str) -> Any:
    """Decode the first frame of a video file as a PIL Image using PyAV or OpenCV."""
    from PIL import Image

    try:
        return _load_first_video_frame_pil_from_source(path)
    except ImportError:
        pass
    except Exception:
        pass

    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(path)
        try:
            ok, bgr = cap.read()
        finally:
            cap.release()
        if ok and bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb)
    except ImportError:
        pass

    raise RuntimeError(f"Unable to decode first video frame from: {os.path.basename(path)}")


def load_video_first_frame_tensor(path: str) -> torch.Tensor:
    """Decode strictly frame 0 of a video file as a [1, H, W, 3] float32 sRGB tensor."""
    pil_img = _load_first_video_frame_pil(path)
    return _pil_to_tensor_bhwc(pil_img)


def load_video_stream_first_frame_tensor(stream_source: Any) -> torch.Tensor:
    """Decode strictly frame 0 from a ComfyUI video stream source (path or file-like object)."""
    if isinstance(stream_source, (str, os.PathLike)):
        return load_video_first_frame_tensor(os.fspath(stream_source))
    pil_img = _load_first_video_frame_pil_from_source(stream_source)
    return _pil_to_tensor_bhwc(pil_img)


def _resolve_comfy_folder_file(filename: str, subfolder: str = "", img_type: str = "input") -> str:
    """Resolve a ComfyUI file safely inside input/output/temp directories with path-traversal checks."""
    import folder_paths  # type: ignore

    clean_name = str(filename or "").strip()
    clean_sub = str(subfolder or "").strip()
    req_type = str(img_type or "input").strip() or "input"
    if not clean_name:
        raise ValueError("Missing source filename")

    search_types = [req_type] + [t for t in ("output", "temp", "input") if t != req_type]
    for cur_type in search_types:
        base_dir = folder_paths.get_directory_by_type(cur_type)
        if base_dir is None:
            if cur_type == req_type:
                raise ValueError(f"Unknown folder type: {req_type}")
            continue
        base_real = os.path.realpath(base_dir)
        cand = os.path.realpath(os.path.join(base_real, clean_sub, clean_name))
        if not (cand == base_real or cand.startswith(base_real + os.sep)):
            raise ValueError("Invalid source path outside ComfyUI directory")
        if os.path.isfile(cand):
            return cand

    raise FileNotFoundError(f"Image not found: {clean_name}")


def resolve_annotated_media_path(annotated_file: str) -> str:
    """Resolve ComfyUI annotated path strings such as `'video/clip.mp4 [output]'`."""
    import folder_paths  # type: ignore

    raw = str(annotated_file or "").strip()
    if not raw:
        raise ValueError("Missing annotated file path")

    rel = raw
    folder_type = "input"
    if rel.endswith("]") and " [" in rel:
        prefix, _, tag = rel.rpartition(" [")
        candidate_type = tag[:-1].strip()
        if candidate_type in ("input", "output", "temp"):
            rel = prefix.strip()
            folder_type = candidate_type

    rel_norm = rel.replace("\\", "/")
    if "/" in rel_norm:
        subfolder, _, filename = rel_norm.rpartition("/")
    else:
        subfolder, filename = "", rel_norm

    if hasattr(folder_paths, "get_annotated_filepath"):
        allowed_roots = []
        for cur_type in ("input", "output", "temp"):
            base_dir = folder_paths.get_directory_by_type(cur_type)
            if base_dir:
                allowed_roots.append(os.path.realpath(base_dir))
        try:
            resolved = folder_paths.get_annotated_filepath(raw)
        except Exception:
            resolved = None
        if resolved:
            resolved_real = os.path.realpath(resolved)
            if not any(
                resolved_real == root or resolved_real.startswith(root + os.sep)
                for root in allowed_roots
            ):
                raise ValueError("Invalid source path outside ComfyUI directory")
            if os.path.isfile(resolved_real):
                return resolved_real

    return _resolve_comfy_folder_file(filename, subfolder, folder_type)


def _load_source_image(source: Dict[str, Any]) -> torch.Tensor:
    cache_id = source.get("cache_id")
    if isinstance(cache_id, str) and cache_id.startswith("tensor:"):
        cached_t = _tensor_cache_get(cache_id)
        if cached_t is None:
            raise FileNotFoundError("Cached tensor expired")
        return cached_t

    data_url = source.get("data_url")
    if isinstance(data_url, str) and data_url.startswith("data:"):
        key = "data:" + hashlib.sha1(data_url.encode("utf-8")).hexdigest()
        cached = _cache_get(key)
        if cached is not None:
            return cached
        from PIL import Image, ImageOps

        _, b64 = data_url.split(",", 1)
        raw_bytes = base64.b64decode(b64)
        pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes)))
        tensor = _pil_to_tensor_bhwc(pil_img)
        _cache_put(key, tensor)
        return tensor

    candidate = _resolve_comfy_folder_file(
        str(source.get("filename", "")).strip(),
        str(source.get("subfolder", "")).strip(),
        str(source.get("type", "input")).strip() or "input",
    )

    mtime = os.path.getmtime(candidate)
    key = f"file:{candidate}:{mtime}"
    cached = _cache_get(key)
    if cached is not None:
        return cached

    ext = os.path.splitext(candidate)[1].lower()
    if ext in _VIDEO_EXTENSIONS:
        tensor = load_video_first_frame_tensor(candidate)
    else:
        from PIL import Image, ImageOps

        pil_img = ImageOps.exif_transpose(Image.open(candidate))
        tensor = _pil_to_tensor_bhwc(pil_img)
    _cache_put(key, tensor)
    return tensor


def register_preview_routes() -> None:
    """Register POST /filmlab/preview on ComfyUI's PromptServer if running inside ComfyUI."""
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return

    try:
        from aiohttp import web  # type: ignore
        import server  # type: ignore

        if getattr(server, "PromptServer", None) is None or server.PromptServer.instance is None:
            return

        @server.PromptServer.instance.routes.post("/filmlab/preview")
        async def film_lab_preview_handler(request):
            try:
                payload = await request.json()
                source = payload.get("source") or {}
                node_class = str(payload.get("node_class", "FilmLabEmulation"))
                params = payload.get("params") or {}
                mode = str(payload.get("mode", "fit"))
                cx = float(payload.get("cx", 0.5))
                cy = float(payload.get("cy", 0.5))
                crop_size = int(payload.get("crop_size", 384))
                max_fit_size = int(payload.get("max_fit_size", 512))
                bypass = bool(payload.get("bypass", False))
                preview_frame = int(payload.get("preview_frame", 0))
                preview_motion = bool(payload.get("preview_motion", False))
                raw_output_signal = bool(payload.get("raw_output_signal", False))

                def _work() -> Tuple[bytes, Tuple[int, int], Tuple[int, int, int, int]]:
                    with _GPU_RENDER_LOCK:
                        src_tensor = _load_source_image(source)
                        prev_tensor, orig_hw, crop_box = render_preview_tensor(
                            src_tensor,
                            node_class=node_class,
                            params=params,
                            mode=mode,
                            cx=cx,
                            cy=cy,
                            crop_size=crop_size,
                            max_fit_size=max_fit_size,
                            bypass=bypass,
                            preview_frame=preview_frame,
                            preview_motion=preview_motion,
                            raw_output_signal=raw_output_signal,
                        )
                        return _tensor_to_png_bytes(prev_tensor), orig_hw, crop_box

                png_bytes, (oh, ow), (x0, y0, x1, y1) = await asyncio.to_thread(_work)
                return web.Response(
                    body=png_bytes,
                    content_type="image/png",
                    headers={
                        "X-FilmLab-Orig-Width": str(ow),
                        "X-FilmLab-Orig-Height": str(oh),
                        "X-FilmLab-Crop-Box": f"{x0},{y0},{x1},{y1}",
                        "Cache-Control": "no-store",
                    },
                )
            except Exception as exc:
                logger.debug("Preview request failed: %s", exc)
                return web.json_response({"error": str(exc)}, status=400)

        @server.PromptServer.instance.routes.post("/filmlab/stock_gallery")
        async def film_lab_stock_gallery_handler(request):
            try:
                payload = await request.json()
                source = payload.get("source") or {}
                params = payload.get("params") or {}
                thumb_width = int(payload.get("thumb_width", 192))

                def _work():
                    with _GPU_RENDER_LOCK:
                        src_tensor = _load_source_image(source)
                        return render_stock_gallery(src_tensor, params=params, thumb_width=thumb_width)

                stocks = await asyncio.to_thread(_work)
                return web.json_response({"stocks": stocks}, headers={"Cache-Control": "no-store"})
            except Exception as exc:
                logger.debug("Stock gallery request failed: %s", exc)
                return web.json_response({"error": str(exc)}, status=400)

        @server.PromptServer.instance.routes.post("/filmlab/option_gallery")
        async def film_lab_option_gallery_handler(request):
            try:
                payload = await request.json()
                source = payload.get("source") or {}
                field = str(payload.get("field", "film_stock"))
                params = payload.get("params") or {}
                thumb_width = int(payload.get("thumb_width", 192))

                def _work():
                    with _GPU_RENDER_LOCK:
                        src_tensor = _load_source_image(source)
                        return render_option_gallery(src_tensor, field_name=field, params=params, thumb_width=thumb_width)

                items = await asyncio.to_thread(_work)
                return web.json_response({"field": field, "items": items}, headers={"Cache-Control": "no-store"})
            except Exception as exc:
                logger.debug("Option gallery request failed: %s", exc)
                return web.json_response({"error": str(exc)}, status=400)

        @server.PromptServer.instance.routes.get("/filmlab/presets")
        async def film_lab_list_presets_handler(request):
            try:
                presets = list_stock_presets_metadata()
                return web.json_response(
                    {"presets": presets, "count": len(presets)},
                    headers={"Cache-Control": "no-store"},
                )
            except Exception as exc:
                logger.debug("List presets failed: %s", exc)
                return web.json_response({"error": str(exc)}, status=500)

        @server.PromptServer.instance.routes.post("/filmlab/reload_presets")
        async def film_lab_reload_presets_handler(request):
            try:
                def _work():
                    with _GPU_RENDER_LOCK:
                        reload_stock_presets()
                        return list_stock_presets_metadata()

                presets = await asyncio.to_thread(_work)
                return web.json_response(
                    {"presets": presets, "count": len(presets)},
                    headers={"Cache-Control": "no-store"},
                )
            except Exception as exc:
                logger.debug("Reload presets failed: %s", exc)
                return web.json_response({"error": str(exc)}, status=500)

        _ROUTES_REGISTERED = True
        logger.info(
            "Registered ComfyUI live preview routes /filmlab/preview, /filmlab/stock_gallery, /filmlab/option_gallery, /filmlab/presets, and /filmlab/reload_presets"
        )
    except Exception:
        pass
