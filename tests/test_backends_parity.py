"""Static kernel validation & cross-backend parity tests (PyTorch / Triton / CUDA C++)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from newson_grain.dispatch import get_available_backends, render_stochastic_grain
from newson_grain.grain_triton import HAS_TRITON

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_triton_module_ast_valid():
    triton_path = REPO_ROOT / "newson_grain" / "grain_triton.py"
    src = triton_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(triton_path))
    assert tree is not None
    assert "tl.umulhi" not in src, "Use portable uint64 multiply in Triton instead of non-standard tl.umulhi"
    assert "tl.constexpr(" in src


def test_cuda_sources_structural_integrity():
    cu_path = REPO_ROOT / "newson_grain" / "csrc" / "newson_grain_cuda.cu"
    cpp_path = REPO_ROOT / "newson_grain" / "csrc" / "bindings.cpp"
    assert cu_path.exists() and cpp_path.exists()

    cu_src = cu_path.read_text(encoding="utf-8")
    cpp_src = cpp_path.read_text(encoding="utf-8")

    assert "M_PI" not in cu_src, "Avoid non-portable M_PI macro in CUDA C++ for MSVC compat"
    assert "kTwoPi" in cu_src
    assert "philox4x32_7" in cu_src
    assert "__popc" in cu_src
    assert "launch_newson_grain_cuda" in cu_src
    assert "newson_grain_forward_cuda" in cpp_src
    assert "PYBIND11_MODULE" in cpp_src


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for cross-backend parity")
@pytest.mark.parametrize("rad,dev", [(0.10, 0.22), (0.65, 0.15)])
def test_cuda_triton_pytorch_statistical_parity(rad: float, dev: float):
    """Verify statistical parity (mean & std) across PyTorch, Triton, and native CUDA C++."""
    backends = get_available_backends()
    u = torch.full((1, 1, 128, 128), 0.45, device="cuda", dtype=torch.float32)

    ref = render_stochastic_grain(
        u,
        grain_radius=rad,
        grain_dev=dev,
        sigma_filter=0.45,
        quality="high",
        grain_mode="luminance",
        film_format="Custom (Pixels)",
        seed=2026,
        backend="pytorch",
    )

    if backends["cuda"]:
        out_cuda = render_stochastic_grain(
            u,
            grain_radius=rad,
            grain_dev=dev,
            sigma_filter=0.45,
            quality="high",
            grain_mode="luminance",
            film_format="Custom (Pixels)",
            seed=2026,
            backend="cuda",
        )
        assert abs(out_cuda.mean().item() - ref.mean().item()) < 0.005
        assert abs(out_cuda.std().item() - ref.std().item()) < 0.01

    if backends["triton"] and HAS_TRITON:
        out_triton = render_stochastic_grain(
            u,
            grain_radius=rad,
            grain_dev=dev,
            sigma_filter=0.45,
            quality="high",
            grain_mode="luminance",
            film_format="Custom (Pixels)",
            seed=2026,
            backend="triton",
        )
        assert abs(out_triton.mean().item() - ref.mean().item()) < 0.005
        assert abs(out_triton.std().item() - ref.std().item()) < 0.01
