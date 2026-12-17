"""Unified ComfyUI studio node for physically-based cinema film emulation."""

from __future__ import annotations

import os
import torch

if __package__ and "." in __package__:
    from ..film_lab.color_srgb import (
        DITHER_MODES,
        NODE_INPUT_COLOR_SPACES,
        OUTPUT_COLOR_SPACES,
        detect_input_color_space,
    )
    from ..film_lab.dispatch import BACKENDS, run_film_pipeline_streaming
    from ..film_lab.optics import (
        ANAMORPHIC_FLARE_TINTS,
        ANAMORPHIC_SQUEEZE_MODES,
        LENS_DIFFUSION_FILTERS,
        OPTICS_PRESET_NAMES,
    )
    from ..film_lab.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from ..film_lab.preview_api import (
        load_video_first_frame_tensor,
        resolve_annotated_media_path,
    )
    from ..film_lab.spectral import ILLUMINANT_FILTERS, READOUT_MODES
    from ._common import (
        cache_input_tensor,
        extract_first_frame_for_preview,
        make_progress_callback,
        save_temp_preview_and_return,
    )
else:
    from film_lab.color_srgb import (
        DITHER_MODES,
        NODE_INPUT_COLOR_SPACES,
        OUTPUT_COLOR_SPACES,
        detect_input_color_space,
    )
    from film_lab.dispatch import BACKENDS, run_film_pipeline_streaming
    from film_lab.optics import (
        ANAMORPHIC_FLARE_TINTS,
        ANAMORPHIC_SQUEEZE_MODES,
        LENS_DIFFUSION_FILTERS,
        OPTICS_PRESET_NAMES,
    )
    from film_lab.presets import (
        FILM_FORMATS,
        FILM_STOCK_PRESETS,
        GRAIN_MODES,
        QUALITY_PRESETS,
    )
    from film_lab.preview_api import (
        load_video_first_frame_tensor,
        resolve_annotated_media_path,
    )
    from film_lab.spectral import ILLUMINANT_FILTERS, READOUT_MODES
    from nodes._common import (
        cache_input_tensor,
        extract_first_frame_for_preview,
        make_progress_callback,
        save_temp_preview_and_return,
    )


class FilmLabEmulation:
    """All-in-one cinema film emulation combining Grain, Halation & Gate, and Film Color."""

    CATEGORY = "image/film"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "emulate_film"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "film_format": (list(FILM_FORMATS.keys()), {"default": "35mm 4-Perf"}),
                "input_space": (list(NODE_INPUT_COLOR_SPACES), {"default": "Auto (Detect)"}),
                "seed": ("INT", {"default": 12345, "min": 0, "max": 0x7FFFFFFF}),
                "output_space": (list(OUTPUT_COLOR_SPACES), {
                    "default": "sRGB",
                    "tooltip": "Output color space. Keep 'sRGB' for standard Preview Image / Save Image; use 'Match Input' or an HDR/Log space only when feeding HDR-aware nodes.",
                }),
                "chunk_size": ("INT", {"default": 8, "min": 1, "max": 32, "advanced": True}),
                # Section 1: Grain
                "enable_grain": ("BOOLEAN", {"default": True, "label_on": "Grain: ON", "label_off": "Grain: OFF"}),
                "grain_radius": ("FLOAT", {"default": 0.13, "min": 0.01, "max": 1.50, "step": 0.01}),
                "grain_strength": ("FLOAT", {"default": 0.32, "min": 0.0, "max": 1.0, "step": 0.02}),
                "quality": (list(QUALITY_PRESETS.keys()), {"default": "balanced", "advanced": True}),
                "grain_mode": (list(GRAIN_MODES), {"default": "dye_clouds", "advanced": True}),
                "print_grain_strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05, "advanced": True}),
                "cloud_softness": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.5, "step": 0.05, "advanced": True}),
                "grain_dev": ("FLOAT", {"default": 0.22, "min": 0.0, "max": 0.60, "step": 0.01, "advanced": True}),
                "sigma_filter": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.50, "step": 0.01, "advanced": True}),
                "color_correlation": ("FLOAT", {"default": 0.68, "min": 0.0, "max": 1.0, "step": 0.02, "advanced": True}),
                "augment_radius_jitter": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.50, "step": 0.01, "advanced": True}),
                "temporal_seed": (["per_frame", "fixed"], {"default": "per_frame", "advanced": True}),
                "constant_planes": ("BOOLEAN", {"default": False, "advanced": True}),
                "backend": (list(BACKENDS), {"default": "auto", "advanced": True}),
                # Section 2: Lens & Anamorphic
                "enable_lens_optics": ("BOOLEAN", {"default": True, "label_on": "Lens & Anamorphic: ON", "label_off": "Lens & Anamorphic: OFF"}),
                "optics_preset": (list(OPTICS_PRESET_NAMES), {"default": "Modern Cinema (Clean)"}),
                "lens_vignette": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "diffusion_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.5, "step": 0.05, "advanced": True}),
                "lens_diffusion_filter": (list(LENS_DIFFUSION_FILTERS), {"default": "Black Pro-Mist", "advanced": True}),
                "anamorphic_squeeze": (list(ANAMORPHIC_SQUEEZE_MODES), {"default": "1.0x", "advanced": True}),
                "lens_edge_softness": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.5, "step": 0.05, "advanced": True}),
                "chromatic_aberration": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "advanced": True}),
                "anamorphic_flare": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.5, "step": 0.05, "advanced": True}),
                "anamorphic_flare_tint": (list(ANAMORPHIC_FLARE_TINTS), {"default": "Blue", "advanced": True}),
                "veiling_glare": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 3.0, "step": 0.05, "advanced": True}),
                "pre_mtf_blur": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 6.0, "step": 0.05, "advanced": True}),
                # Section 3: Halation & Gate
                "enable_halation_gate": ("BOOLEAN", {"default": True, "label_on": "Halation & Gate: ON", "label_off": "Halation & Gate: OFF"}),
                "halation_strength": ("FLOAT", {"default": 0.28, "min": 0.0, "max": 2.0, "step": 0.02}),
                "turbidity_strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 2.5, "step": 0.05, "advanced": True}),
                "film_damage": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "advanced": True}),
                "halation_radius": ("FLOAT", {"default": 28.0, "min": 2.0, "max": 120.0, "step": 1.0, "advanced": True}),
                "halation_aura": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 2.0, "step": 0.05, "advanced": True}),
                "halation_threshold": ("FLOAT", {"default": 0.62, "min": 0.0, "max": 1.50, "step": 0.02, "advanced": True}),
                "bloom_strength": ("FLOAT", {"default": 0.06, "min": 0.0, "max": 1.0, "step": 0.02, "advanced": True}),
                "highlight_expansion": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 3.0, "step": 0.05, "advanced": True}),
                "gate_weave": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 3.0, "step": 0.05, "advanced": True}),
                "film_breath": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05, "advanced": True}),
                "callier_factor": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.05, "advanced": True}),
                "scanner_acutance": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 1.0, "step": 0.02, "advanced": True}),
                # Section 3: Film Color & Lab
                "enable_film_color": ("BOOLEAN", {"default": True, "label_on": "Film & Lab: ON", "label_off": "Film & Lab: OFF"}),
                "film_stock": (list(FILM_STOCK_PRESETS.keys()), {"default": "Kodak Vision3 500T"}),
                "readout_mode": (list(READOUT_MODES), {"default": "Scanner (Direct)"}),
                "exposure_ev": ("FLOAT", {"default": 0.0, "min": -3.0, "max": 3.0, "step": 0.1}),
                "push_pull": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 3.0, "step": 0.25, "advanced": True}),
                "bleach_bypass": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "advanced": True}),
                "warmth": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.02}),
                "color_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.5, "step": 0.02}),
                "illuminant_filter": (list(ILLUMINANT_FILTERS), {"default": "Auto (Stock Balanced)", "advanced": True}),
                "printer_red": ("FLOAT", {"default": 0.0, "min": -15.0, "max": 15.0, "step": 0.5, "advanced": True}),
                "printer_green": ("FLOAT", {"default": 0.0, "min": -15.0, "max": 15.0, "step": 0.5, "advanced": True}),
                "printer_blue": ("FLOAT", {"default": 0.0, "min": -15.0, "max": 15.0, "step": 0.5, "advanced": True}),
                "pre_flash": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.15, "step": 0.005, "advanced": True}),
                "dir_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 2.5, "step": 0.05, "advanced": True}),
                "subtractive_sat_offset": ("FLOAT", {"default": 0.0, "min": -0.5, "max": 0.8, "step": 0.02, "advanced": True}),
                "shadow_toe_offset": ("FLOAT", {"default": 0.0, "min": -0.3, "max": 0.5, "step": 0.02, "advanced": True}),
                "black_lift_offset": ("FLOAT", {"default": 0.0, "min": -0.02, "max": 0.05, "step": 0.002, "advanced": True}),
                "dither": (list(DITHER_MODES), {"default": "8-bit", "advanced": True}),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    def emulate_film(
        self,
        images: torch.Tensor,
        film_format: str = "35mm 4-Perf",
        input_space: str = "Auto (Detect)",
        seed: int = 12345,
        output_space: str = "sRGB",
        chunk_size: int = 8,
        enable_grain: bool = True,
        grain_radius: float = 0.13,
        grain_strength: float = 0.32,
        quality: str = "balanced",
        grain_mode: str = "dye_clouds",
        print_grain_strength: float = 0.35,
        cloud_softness: float = 1.0,
        grain_dev: float = 0.22,
        sigma_filter: float = 0.65,
        color_correlation: float = 0.68,
        augment_radius_jitter: float = 0.0,
        temporal_seed: str = "per_frame",
        constant_planes: bool = False,
        backend: str = "auto",
        enable_lens_optics: bool | None = None,
        enable_halation_gate: bool = True,
        optics_preset: str = "Modern Cinema (Clean)",
        diffusion_strength: float = 0.0,
        anamorphic_squeeze: str = "1.0x",
        lens_edge_softness: float = 0.0,
        chromatic_aberration: float = 0.0,
        anamorphic_flare: float = 0.0,
        anamorphic_flare_tint: str = "Blue",
        turbidity_strength: float = 0.75,
        halation_strength: float = 0.28,
        lens_vignette: float = 0.0,
        film_damage: float = 0.0,
        lens_diffusion_filter: str = "Black Pro-Mist",
        veiling_glare: float = 0.60,
        halation_radius: float = 28.0,
        halation_aura: float = 0.25,
        halation_threshold: float = 0.62,
        bloom_strength: float = 0.06,
        highlight_expansion: float = 0.65,
        pre_mtf_blur: float = 0.0,
        gate_weave: float = 0.50,
        film_breath: float = 0.0,
        callier_factor: float = 0.20,
        scanner_acutance: float = 0.08,
        enable_film_color: bool = True,
        film_stock: str = "Kodak Vision3 500T",
        readout_mode: str = "Scanner (Direct)",
        exposure_ev: float = 0.0,
        push_pull: float = 0.0,
        bleach_bypass: float = 0.0,
        warmth: float = 0.0,
        color_strength: float = 0.85,
        illuminant_filter: str = "Auto (Stock Balanced)",
        printer_red: float = 0.0,
        printer_green: float = 0.0,
        printer_blue: float = 0.0,
        pre_flash: float = 0.0,
        dir_strength: float = 0.85,
        subtractive_sat_offset: float = 0.0,
        shadow_toe_offset: float = 0.0,
        black_lift_offset: float = 0.0,
        dither: str = "8-bit",
        mask: torch.Tensor | None = None,
    ):
        cache_id = cache_input_tensor(images)
        progress_cb = make_progress_callback(images.shape[0])
        out = run_film_pipeline_streaming(
            images,
            mask=mask,
            enable_grain=enable_grain,
            enable_lens_optics=enable_lens_optics,
            enable_halation_gate=enable_halation_gate,
            enable_film_color=enable_film_color,
            film_stock=film_stock,
            film_format=film_format,
            readout_mode=readout_mode,
            illuminant_filter=illuminant_filter,
            quality=quality,
            grain_mode=grain_mode,
            grain_radius=grain_radius,
            grain_dev=grain_dev,
            sigma_filter=sigma_filter,
            grain_strength=grain_strength,
            print_grain_strength=print_grain_strength,
            cloud_softness=cloud_softness,
            color_correlation=color_correlation,
            optics_preset=optics_preset,
            highlight_expansion=highlight_expansion,
            lens_diffusion_filter=lens_diffusion_filter,
            diffusion_strength=diffusion_strength,
            anamorphic_squeeze=anamorphic_squeeze,
            lens_edge_softness=lens_edge_softness,
            chromatic_aberration=chromatic_aberration,
            anamorphic_flare=anamorphic_flare,
            anamorphic_flare_tint=anamorphic_flare_tint,
            lens_vignette=lens_vignette,
            halation_strength=halation_strength,
            halation_radius=halation_radius,
            halation_aura=halation_aura,
            halation_threshold=halation_threshold,
            bloom_strength=bloom_strength,
            turbidity_strength=turbidity_strength,
            veiling_glare=veiling_glare,
            pre_mtf_blur=pre_mtf_blur,
            gate_weave=gate_weave,
            film_breath=film_breath,
            film_damage=film_damage,
            gate_overscan=0.0,
            callier_factor=callier_factor,
            exposure_ev=exposure_ev,
            push_pull=push_pull,
            printer_red=printer_red,
            printer_green=printer_green,
            printer_blue=printer_blue,
            bleach_bypass=bleach_bypass,
            pre_flash=pre_flash,
            dir_strength=dir_strength,
            color_strength=color_strength,
            warmth=warmth,
            subtractive_sat_offset=subtractive_sat_offset,
            shadow_toe_offset=shadow_toe_offset,
            black_lift_offset=black_lift_offset,
            scanner_acutance=scanner_acutance,
            dither=dither,
            seed=seed,
            temporal_seed=temporal_seed,
            constant_planes=constant_planes,
            augment_radius_jitter=augment_radius_jitter,
            input_space=input_space,
            output_space=output_space,
            chunk_size=chunk_size,
            backend=backend,
            progress_callback=progress_cb,
        )
        eff_in = detect_input_color_space(images) if input_space == "Auto (Detect)" else input_space
        eff_out = eff_in if (not output_space or output_space == "Match Input") else output_space
        return save_temp_preview_and_return(out, output_space=eff_out, input_cache_id=cache_id)


class FilmLabPreviewFetch:
    """V1 fallback single-frame preview sink used by Fetch."""

    CATEGORY = "image/film/_internal"
    RETURN_TYPES = ()
    FUNCTION = "fetch_frame"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "input_space": (list(NODE_INPUT_COLOR_SPACES), {"default": "Auto (Detect)"}),
            }
        }

    def fetch_frame(self, images: torch.Tensor, input_space: str = "Auto (Detect)"):
        ui_payload = extract_first_frame_for_preview(images, input_space=input_space)
        return {"ui": ui_payload or {}, "result": ()}


class FilmLabLoadVideoFrame:
    """V1 fallback single-frame video loader decoding only frame 0."""

    CATEGORY = "image/film/_internal"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "load_frame"
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "file": ("STRING", {"default": ""}),
            }
        }

    @classmethod
    def IS_CHANGED(cls, file: str = ""):
        try:
            path = resolve_annotated_media_path(file)
            return f"{path}:{os.path.getmtime(path)}"
        except Exception:
            return str(file or "")

    def load_frame(self, file: str = ""):
        path = resolve_annotated_media_path(file)
        return (load_video_first_frame_tensor(path),)
