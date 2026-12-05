"""Vectorized PyTorch reference implementation (MPS/CPU/CUDA fallback & test oracle).

Implements Newson et al. (2017) pixel-wise Boolean grain synthesis with:
- ChickenDream exact lambda & truncated log-normal moment correction
- Roberts R2 Morton-sorted QMC filter offsets
- Stateless Philox-4x32-7 PRNG emulated via int64 for exact CPU/MPS compatibility
- Cornish-Fisher large-lambda Poisson approximation
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

_MASK32 = 0xFFFFFFFF
_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_U32_TO_FLOAT = 5.960464477539063e-08  # 2^-24 on (x >> 8) -> [0, 1)


def compute_cell_size(r_max: float) -> Tuple[float, int]:
    """Choose cell grid step delta >= r_max, pixel-aligned when r_max <= 1.0."""
    if r_max <= 1.0:
        n_sub = max(1, int(math.floor(1.0 / max(r_max, 1e-4))))
        return 1.0 / float(n_sub), n_sub
    return float(r_max), 0


def _philox4x32_7_torch(
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
    k0_init: int,
    k1_init: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized 7-round Philox-4x32 using int64 arithmetic (safe on CPU/MPS/CUDA)."""
    x0 = c0 & _MASK32
    x1 = c1 & _MASK32
    x2 = c2 & _MASK32
    x3 = c3 & _MASK32
    k0 = k0_init & _MASK32
    k1 = k1_init & _MASK32

    for _ in range(7):
        p0 = x0 * _PHILOX_M0
        p1 = x2 * _PHILOX_M1
        hi0 = (p0 >> 32) & _MASK32
        lo0 = p0 & _MASK32
        hi1 = (p1 >> 32) & _MASK32
        lo1 = p1 & _MASK32

        x0 = (hi1 ^ x1 ^ k0) & _MASK32
        x1 = lo1
        x2 = (hi0 ^ x3 ^ k1) & _MASK32
        x3 = lo0

        k0 = (k0 + _PHILOX_W0) & _MASK32
        k1 = (k1 + _PHILOX_W1) & _MASK32

    return x0, x1, x2, x3


def _u32_to_unit_torch(x: torch.Tensor) -> torch.Tensor:
    return ((x >> 8) & 0xFFFFFF).to(dtype=torch.float32) * _U32_TO_FLOAT


def _sample_poisson_torch(
    lam: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    seed_key: int,
) -> torch.Tensor:
    """Hybrid Knuth (lam <= 12) + 2nd-order Cornish-Fisher (lam > 12) Poisson sampler."""
    counts = torch.zeros_like(lam, dtype=torch.int64)
    small_mask = (lam > 0.0) & (lam <= 12.0)
    large_mask = lam > 12.0

    if small_mask.any():
        lam_s = lam[small_mask]
        cx_s = cx[small_mask]
        cy_s = cy[small_mask]
        exp_neg_lam = torch.exp(-lam_s)
        prod = torch.ones_like(lam_s)
        k_s = torch.zeros_like(lam_s, dtype=torch.int64)
        active = torch.ones_like(lam_s, dtype=torch.bool)
        step = 0
        key_poisson = (seed_key ^ 0x9E3779B9) & _MASK32

        while active.any() and step < 48:
            c2 = torch.full_like(cx_s, step)
            c3 = torch.full_like(cx_s, 0x80000000)
            r0, r1, r2, r3 = _philox4x32_7_torch(cx_s, cy_s, c2, c3, key_poisson, 0xA5A55A5A)
            for r_word in (r0, r1, r2, r3):
                if not active.any():
                    break
                u = _u32_to_unit_torch(r_word).clamp(min=1e-7)
                prod = torch.where(active, prod * u, prod)
                still_in = active & (prod > exp_neg_lam)
                k_s = torch.where(still_in, k_s + 1, k_s)
                active = still_in
            step += 1

        counts[small_mask] = k_s

    if large_mask.any():
        lam_l = lam[large_mask]
        cx_l = cx[large_mask]
        cy_l = cy[large_mask]
        c2 = torch.zeros_like(cx_l)
        c3 = torch.full_like(cx_l, 0x80000001)
        key_poisson = (seed_key ^ 0x9E3779B9) & _MASK32
        r0, r1, _, _ = _philox4x32_7_torch(cx_l, cy_l, c2, c3, key_poisson, 0xA5A55A5A)
        u1 = _u32_to_unit_torch(r0).clamp(min=1e-7, max=1.0 - 1e-7)
        u2 = _u32_to_unit_torch(r1)
        z = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos((2.0 * math.pi) * u2)
        cf = lam_l + torch.sqrt(lam_l) * z + (1.0 / 6.0) * (z * z - 1.0) + 0.5
        counts[large_mask] = torch.floor(cf).clamp(min=0.0).to(dtype=torch.int64)

    return counts


def newson_grain_forward_pytorch(
    input_bchw: torch.Tensor,
    qmc_offsets: torch.Tensor,
    rad: float,
    dev: float,
    sigma_filter: float,
    delta: float,
    mu_ln: float,
    sigma_ln: float,
    r_max: float,
    inv_pi_er2: float,
    seed: int,
    frame_offset: int,
    constant_frame: bool,
    constant_planes: bool,
) -> torch.Tensor:
    """Vectorized PyTorch Boolean film grain rendering on [B, C, H, W] in [0, 1]."""
    b, c, h, w = input_bchw.shape
    device = input_bchw.device
    n_variants, n_samples, _ = qmc_offsets.shape

    u = input_bchw.float().clamp(0.0, 1.0)
    lam_scale = delta * delta * inv_pi_er2
    lambda_map = -torch.log1p(-u.clamp(max=0.9995)) * lam_scale

    ys = torch.arange(h, device=device, dtype=torch.float32) + 0.5
    xs = torch.arange(w, device=device, dtype=torch.float32) + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]

    # Per-pixel variant index from integer hash to prevent spatial QMC repetition
    ix = torch.arange(w, device=device, dtype=torch.int64).view(1, w)
    iy = torch.arange(h, device=device, dtype=torch.int64).view(h, 1)
    var_idx = ((ix * 73856093) ^ (iy * 19349663) ^ (seed & _MASK32)) % n_variants  # [H, W]

    offsets_hw = qmc_offsets.to(device=device)[var_idx]  # [H, W, S, 2]
    offsets_dx = offsets_hw[..., 0].permute(2, 0, 1)  # [S, H, W]
    offsets_dy = offsets_hw[..., 1].permute(2, 0, 1)  # [S, H, W]

    out = torch.empty_like(u)
    s_chunk = min(16, n_samples)
    inv_delta = 1.0 / delta
    two_pi = 2.0 * math.pi
    has_dev = dev > 1e-6 and sigma_ln > 1e-6

    for bi in range(b):
        f_seed = 0 if constant_frame else (int(frame_offset) + bi)
        for ci in range(c):
            p_seed = 0 if constant_planes else ci
            plane_key = ((int(seed) & _MASK32) ^ (f_seed * 0x9E3779B1) ^ (p_seed * 0x85EBCA77)) & _MASK32
            lam_plane = lambda_map[bi, ci]  # [H, W]

            # Exact uniform-plane fast exit
            u_plane = u[bi, ci]
            if float(u_plane.max()) <= 1e-6:
                out[bi, ci].zero_()
                continue
            if float(u_plane.min()) >= 1.0 - 1e-6:
                out[bi, ci].fill_(1.0)
                continue

            hit_sum = torch.zeros((h, w), device=device, dtype=torch.float32)

            for s0 in range(0, n_samples, s_chunk):
                s1 = min(n_samples, s0 + s_chunk)
                cur_s = s1 - s0
                sx = grid_x.unsqueeze(0) + offsets_dx[s0:s1]  # [cur_s, H, W]
                sy = grid_y.unsqueeze(0) + offsets_dy[s0:s1]
                gx = torch.floor(sx * inv_delta).to(dtype=torch.int64)
                gy = torch.floor(sy * inv_delta).to(dtype=torch.int64)

                covered = torch.zeros((cur_s, h, w), device=device, dtype=torch.bool)

                # Check center cell (0,0) first for maximum early-exit rate, then 8 neighbors
                for ox, oy in (
                    (0, 0),
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (1, -1),
                    (-1, 1),
                    (1, 1),
                ):
                    active_mask = ~covered
                    if not active_mask.any():
                        break

                    cx = gx[active_mask] + ox
                    cy = gy[active_mask] + oy
                    sx_a = sx[active_mask]
                    sy_a = sy[active_mask]

                    px = torch.floor((cx.to(dtype=torch.float32) + 0.5) * delta).to(dtype=torch.int64).clamp(0, w - 1)
                    py = torch.floor((cy.to(dtype=torch.float32) + 0.5) * delta).to(dtype=torch.int64).clamp(0, h - 1)
                    lam_a = lam_plane[py, px]

                    k_counts = _sample_poisson_torch(lam_a, cx, cy, plane_key)
                    max_k = int(k_counts.max().item()) if k_counts.numel() > 0 else 0
                    if max_k <= 0:
                        continue

                    hit_local = torch.zeros_like(k_counts, dtype=torch.bool)
                    for gi in range(max_k):
                        need = (gi < k_counts) & (~hit_local)
                        if not need.any():
                            break
                        cx_g = cx[need]
                        cy_g = cy[need]
                        c2_g = torch.full_like(cx_g, gi)
                        c3_g = torch.zeros_like(cx_g)
                        r0, r1, r2, r3 = _philox4x32_7_torch(
                            cx_g, cy_g, c2_g, c3_g, plane_key, 0x243F6A88
                        )
                        gx_pos = (cx_g.to(dtype=torch.float32) + _u32_to_unit_torch(r0)) * delta
                        gy_pos = (cy_g.to(dtype=torch.float32) + _u32_to_unit_torch(r1)) * delta

                        if has_dev:
                            u1 = _u32_to_unit_torch(r2).clamp(min=1e-7, max=1.0 - 1e-7)
                            u2 = _u32_to_unit_torch(r3)
                            z = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(two_pi * u2)
                            r_val = torch.exp(mu_ln + sigma_ln * z).clamp(max=r_max)
                            r_sq = r_val * r_val
                        else:
                            r_sq = rad * rad

                        dx_g = sx_a[need] - gx_pos
                        dy_g = sy_a[need] - gy_pos
                        inside = (dx_g * dx_g + dy_g * dy_g) <= r_sq
                        hit_local[need] = inside

                    if hit_local.any():
                        covered[active_mask] |= hit_local

                hit_sum += covered.to(dtype=torch.float32).sum(dim=0)

            out[bi, ci] = (hit_sum / float(n_samples)).clamp(0.0, 1.0)

    return out
