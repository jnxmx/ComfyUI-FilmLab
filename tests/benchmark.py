"""Throughput and peak-VRAM benchmark for ComfyUI-NewsonGrain across resolutions & backends."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from newson_grain.dispatch import get_available_backends, run_film_pipeline_streaming


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def bench_case(
    name: str,
    b: int,
    h: int,
    w: int,
    backend: str,
    quality: str,
    device: torch.device,
) -> None:
    x = torch.rand((b, h, w, 3), device=device, dtype=torch.float32)

    # Warmup
    _ = run_film_pipeline_streaming(
        x[:1],
        quality=quality,
        backend=backend,
        chunk_size=1,
    )
    _sync(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    out = run_film_pipeline_streaming(
        x,
        film_stock="Kodak Vision3 500T",
        quality=quality,
        grain_mode="dye_clouds",
        backend=backend,
        chunk_size=min(b, 8),
    )
    _sync(device)
    dt = time.perf_counter() - t0

    assert torch.isfinite(out).all(), "Benchmark produced NaN/Inf!"
    ms_per_frame = (dt / b) * 1000.0
    fps = b / dt
    vram_str = ""
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        vram_str = f" | peak VRAM: {peak_mb:.1f} MB"
    print(f"[{name}] backend={backend:7s} quality={quality:8s} | {ms_per_frame:7.2f} ms/frame | {fps:6.2f} FPS{vram_str}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ComfyUI-NewsonGrain")
    parser.add_argument("--smoke", action="store_true", help="Run quick low-res smoke benchmark")
    args = parser.parse_args()

    backends_info = get_available_backends()
    if torch.cuda.is_available():
        device = torch.device("cuda")
        dev_name = torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        dev_name = "Apple MPS"
    else:
        device = torch.device("cpu")
        dev_name = "CPU"

    print(f"Device: {dev_name} ({device}) | PyTorch: {torch.__version__} | Backends: {backends_info}")

    if args.smoke:
        bench_case("Smoke 256x256x4", 4, 256, 256, "auto", "fast", device)
        return

    active_backends = [k for k, ok in backends_info.items() if ok]
    if device.type == "cuda":
        resolutions = [("720p x 8", 8, 720, 1280), ("1080p x 8", 8, 1080, 1920), ("4K x 4", 4, 2160, 3840)]
    else:
        resolutions = [("540p x 2", 2, 540, 960)]

    for res_name, b, h, w in resolutions:
        for be in active_backends:
            if device.type == "cuda" and be == "pytorch" and h >= 1080:
                continue
            bench_case(res_name, b, h, w, be, "balanced", device)


if __name__ == "__main__":
    main()
