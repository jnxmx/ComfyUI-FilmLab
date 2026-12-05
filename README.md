# ComfyUI-NewsonGrain

Physically-based stochastic film grain and sRGB cinema film emulation for **ComfyUI**, designed for high-speed video and image post-processing on **RTX 30 / 40 / 50 (CUDA 12.8 – 13.2)**, **Triton**, and **PyTorch (MPS / CPU)**.

Clean-room **MIT-licensed** implementation combining:
- **Newson et al. (2017)** Boolean Poisson-disk stochastic geometry (*Realistic Film Grain Rendering*, IPOL)
- **ChickenDream (WTFPL)** mathematical improvements (exact log-normal $\lambda$ exposure invariance, Roberts $R_2$ quasirandom sampling, and $O(1)$ large-$\lambda$ Cornish-Fisher Poisson approximation)
- **Multi-backend GPU dispatch** (`cuda` C++ $\rightarrow$ `triton` JIT $\rightarrow$ `pytorch` fallback)
- **Full display-referred sRGB cinema pipeline** (reversible highlight expansion, temporal gate weave, MTF pre-softening, multi-scale linear halation & bloom, Beer-Lambert subtractive saturation, CMY dye-cloud grain, scanner acutance, and TPDF dithering)

---

## Key GPU Optimizations (RTX 30 / 40 / 50 & CUDA 13.2)

1. **Shared-Memory Pre-Log Tile + Uniform-Tile Fast Exit:** $-\ln(1-u)$ is computed once per tile pixel in SMEM; uniform black/white tiles (letterbox bars) exit immediately without skipping neighbor boundary bleeding.
2. **Morton-Sorted 2D Roberts $R_2$ QMC:** Quasirandom $O(N^{-1.5})$ convergence allows `32–64` samples to match or beat `400–800` pure Monte Carlo samples, sorted along a 2D Morton Z-order curve for cell-cache locality.
3. **Stateless `Philox-4x32-7` PRNG:** Pure register-based integer arithmetic (zero `curandState` register spill).
4. **Dual-Regime CUDA Kernels:**
   - **Regime A (Coarse/Medium grain):** Cooperative tile grain generation quantized to `uint16` in Shared Memory + 32-bit coverage bitmask early-exit + hardware `__popc`.
   - **Regime B (Fine/Micro grain):** $3 \times 3$ spiral micro-cell scan with immediate hit exit.
5. **VRAM-Safe Streaming:** Automatically chunks video batches `[B, H, W, C]` with chunk-invariant temporal gate weave and per-frame seeding.

---

## Included ComfyUI Nodes (`image/film`)

| Node | Purpose |
| :--- | :--- |
| **Newson Film Emulation (sRGB Studio)** | Complete all-in-one sRGB cinema emulation node with 8 film stocks, format scaling (`8mm`, `Super 16mm`, `35mm 4-Perf`, `65mm IMAX`), `MASK` support, and streaming batch execution. |
| **Newson Stochastic Grain** | Standalone Newson/ChickenDream/Dye-Clouds grain node with `luminance`, `rgb`, and `dye_clouds` modes plus dataset augmentation radius jitter. |
| **Newson Halation & Gate Weave** | Standalone linear-light red-orange halation, neutral bloom, optical pre-MTF softening, and chunk-invariant temporal gate weave. |
| **Newson Film Color (sRGB)** | Standalone sRGB-safe film stock grading, Beer-Lambert subtractive saturation, shadow toe, black lift, and TPDF dithering. |

---

## Installation

Clone into `ComfyUI/custom_nodes/`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/jnxmx/ComfyUI-NewsonGrain.git
```

Requirements: `torch>=2.1.0` (already present in ComfyUI).
- **Linux / Windows with CUDA 12.8 – 13.2 Toolkit:** The native CUDA C++ kernel (`sm_86`, `sm_89`, `sm_120`) JIT-compiles automatically on first run into `.build_cache/`.
- **Zero-compiler CUDA (with `triton`):** Automatically runs the Triton GPU kernel without needing `nvcc` or MSVC.
- **macOS (MPS / CPU):** Runs seamlessly on the vectorized PyTorch backend.

---

## Quick Verification & Benchmark

```bash
pytest -v tests/
python tests/benchmark.py --smoke
```

On an RTX GPU, run the full 1080p / 4K backend comparison:

```bash
python tests/benchmark.py
```

---

## Быстрый старт (RU)

Ноды появляются в ComfyUI в категории **`image/film`**:
- Для готового видео из ComfyUI / Wan / Sora / Flux используйте **`Newson Film Emulation (sRGB Studio)`** в режиме `film_stock = Kodak Vision3 500T`, `film_format = 35mm 4-Perf`, `quality = balanced`, `grain_mode = dye_clouds`.
- На RTX 30 / 40 / 50 (`backend = auto`) автоматически выбирается нативный CUDA C++ кернел (или Triton, если в системе не установлен `nvcc`).
