"""Triton GPU backend for Newson stochastic film grain (zero-C++-compiler acceleration on CUDA)."""

from __future__ import annotations

import math
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:
    _PHILOX_M0 = tl.constexpr(0xD2511F53)
    _PHILOX_M1 = tl.constexpr(0xCD9E8D57)
    _PHILOX_W0 = tl.constexpr(0x9E3779B9)
    _PHILOX_W1 = tl.constexpr(0xBB67AE85)
    _MASK32 = tl.constexpr(0xFFFFFFFF)
    _U32_TO_UNIT = tl.constexpr(5.960464477539063e-08)
    _TWO_PI = tl.constexpr(6.283185307179586)

    @triton.jit
    def _philox4x32_7_triton(c0, c1, c2, c3, k0_init, k1_init):
        x0 = c0 & _MASK32
        x1 = c1 & _MASK32
        x2 = c2 & _MASK32
        x3 = c3 & _MASK32
        k0 = k0_init & _MASK32
        k1 = k1_init & _MASK32

        for _ in tl.static_range(7):
            p0 = x0.to(tl.uint64) * _PHILOX_M0
            p1 = x2.to(tl.uint64) * _PHILOX_M1
            hi0 = ((p0 >> 32) & _MASK32).to(tl.uint32)
            lo0 = (p0 & _MASK32).to(tl.uint32)
            hi1 = ((p1 >> 32) & _MASK32).to(tl.uint32)
            lo1 = (p1 & _MASK32).to(tl.uint32)

            x0 = hi1 ^ x1 ^ k0
            x1 = lo1
            x2 = hi0 ^ x3 ^ k1
            x3 = lo0

            k0 = (k0 + _PHILOX_W0) & _MASK32
            k1 = (k1 + _PHILOX_W1) & _MASK32

        return x0, x1, x2, x3

    @triton.jit
    def _u32_to_unit(x):
        return (x >> 8).to(tl.float32) * _U32_TO_UNIT

    @triton.jit
    def _sample_poisson_scalar(lam, cx, cy, plane_key):
        # Evaluated per-element inside vectorized Triton block via masked loop
        k_out = tl.zeros(cx.shape, dtype=tl.int32)
        small = (lam > 0.0) & (lam <= 12.0)
        large = lam > 12.0

        # Small-lambda exact Knuth loop
        exp_neg_lam = tl.exp(-tl.where(small, lam, 0.0))
        prod = tl.full(cx.shape, 1.0, dtype=tl.float32)
        active = small
        k0_p = plane_key ^ 0x9E3779B9
        k1_p = tl.full(cx.shape, 0xA5A55A5A, dtype=tl.uint32)

        for step in range(12):
            if tl.max(active.to(tl.int32), axis=0) > 0:
                c2 = tl.full(cx.shape, step, dtype=tl.uint32)
                c3 = tl.full(cx.shape, 0x80000000, dtype=tl.uint32)
                r0, r1, r2, r3 = _philox4x32_7_triton(cx, cy, c2, c3, k0_p, k1_p)

                u0 = tl.maximum(_u32_to_unit(r0), 1e-7)
                prod = tl.where(active, prod * u0, prod)
                active = active & (prod > exp_neg_lam)
                k_out = tl.where(active, k_out + 1, k_out)

                u1 = tl.maximum(_u32_to_unit(r1), 1e-7)
                prod = tl.where(active, prod * u1, prod)
                active = active & (prod > exp_neg_lam)
                k_out = tl.where(active, k_out + 1, k_out)

                u2 = tl.maximum(_u32_to_unit(r2), 1e-7)
                prod = tl.where(active, prod * u2, prod)
                active = active & (prod > exp_neg_lam)
                k_out = tl.where(active, k_out + 1, k_out)

                u3 = tl.maximum(_u32_to_unit(r3), 1e-7)
                prod = tl.where(active, prod * u3, prod)
                active = active & (prod > exp_neg_lam)
                k_out = tl.where(active, k_out + 1, k_out)

        # Large-lambda 2nd-order Cornish-Fisher approximation
        if tl.max(large.to(tl.int32), axis=0) > 0:
            c2_l = tl.zeros(cx.shape, dtype=tl.uint32)
            c3_l = tl.full(cx.shape, 0x80000001, dtype=tl.uint32)
            r0_l, r1_l, _, _ = _philox4x32_7_triton(cx, cy, c2_l, c3_l, k0_p, k1_p)
            u1_l = tl.minimum(tl.maximum(_u32_to_unit(r0_l), 1e-7), 1.0 - 1e-7)
            u2_l = _u32_to_unit(r1_l)
            z = tl.sqrt(-2.0 * tl.log(u1_l)) * tl.cos(_TWO_PI * u2_l)
            cf = lam + tl.sqrt(tl.maximum(lam, 0.0)) * z + (1.0 / 6.0) * (z * z - 1.0) + 0.5
            k_large = tl.maximum(0, tl.floor(cf).to(tl.int32))
            k_out = tl.where(large, k_large, k_out)

        return k_out

    @triton.jit
    def _newson_grain_triton_kernel(
        lam_ptr,
        out_ptr,
        qmc_ptr,
        C: tl.constexpr,
        H,
        W,
        n_variants: tl.constexpr,
        n_samples: tl.constexpr,
        rad_sq,
        mu_ln,
        sigma_ln,
        r_max,
        delta,
        inv_delta,
        base_seed: tl.uint32,
        frame_offset,
        constant_frame: tl.constexpr,
        constant_planes: tl.constexpr,
        HAS_DEV: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid_x = tl.program_id(0)
        bc = tl.program_id(1)
        bi = bc // C
        ci = bc - bi * C

        offs = pid_x * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        n_pix = H * W
        mask = offs < n_pix

        y = offs // W
        x = offs - y * W

        f_seed = 0 if constant_frame else (frame_offset + bi)
        p_seed = 0 if constant_planes else ci
        plane_key = (
            base_seed
            ^ (tl.full(offs.shape, f_seed, dtype=tl.uint32) * 0x9E3779B1)
            ^ (tl.full(offs.shape, p_seed, dtype=tl.uint32) * 0x85EBCA77)
        )

        var_idx = (
            (x.to(tl.uint32) * 73856093) ^ (y.to(tl.uint32) * 19349663) ^ base_seed
        ) % n_variants

        px_c = x.to(tl.float32) + 0.5
        py_c = y.to(tl.float32) + 0.5
        plane_base = bc * n_pix

        hits = tl.zeros(offs.shape, dtype=tl.int32)

        for m in range(n_samples):
            q_idx = var_idx * (n_samples * 2) + m * 2
            dx_q = tl.load(qmc_ptr + q_idx, mask=mask, other=0.0)
            dy_q = tl.load(qmc_ptr + q_idx + 1, mask=mask, other=0.0)

            sx = px_c + dx_q
            sy = py_c + dy_q
            gx = tl.floor(sx * inv_delta).to(tl.int32)
            gy = tl.floor(sy * inv_delta).to(tl.int32)

            covered = tl.zeros(offs.shape, dtype=tl.int1)

            for ox in tl.static_range(-1, 2):
                for oy in tl.static_range(-1, 2):
                    need_cell = mask & (~covered)
                    if tl.max(need_cell.to(tl.int32), axis=0) > 0:
                        cx_i = gx + ox
                        cy_i = gy + oy
                        px = tl.minimum(
                            tl.maximum(tl.floor((cx_i.to(tl.float32) + 0.5) * delta).to(tl.int32), 0),
                            W - 1,
                        )
                        py = tl.minimum(
                            tl.maximum(tl.floor((cy_i.to(tl.float32) + 0.5) * delta).to(tl.int32), 0),
                            H - 1,
                        )
                        lam = tl.load(lam_ptr + plane_base + py * W + px, mask=need_cell, other=0.0)
                        k_cnt = _sample_poisson_scalar(
                            lam, cx_i.to(tl.uint32), cy_i.to(tl.uint32), plane_key
                        )
                        k_cnt = tl.where(need_cell, k_cnt, 0)
                        max_k = tl.max(k_cnt, axis=0)

                        gi = tl.zeros((), dtype=tl.int32)
                        while gi < max_k:
                            active_g = need_cell & (~covered) & (gi < k_cnt)
                            if tl.max(active_g.to(tl.int32), axis=0) > 0:
                                c2 = tl.full(offs.shape, gi, dtype=tl.uint32)
                                c3 = tl.zeros(offs.shape, dtype=tl.uint32)
                                k1_g = tl.full(offs.shape, 0x243F6A88, dtype=tl.uint32)
                                r0, r1, r2, r3 = _philox4x32_7_triton(
                                    cx_i.to(tl.uint32), cy_i.to(tl.uint32), c2, c3, plane_key, k1_g
                                )
                                gx_pos = (cx_i.to(tl.float32) + _u32_to_unit(r0)) * delta
                                gy_pos = (cy_i.to(tl.float32) + _u32_to_unit(r1)) * delta

                                if HAS_DEV:
                                    u1 = tl.minimum(tl.maximum(_u32_to_unit(r2), 1e-7), 1.0 - 1e-7)
                                    u2 = _u32_to_unit(r3)
                                    z = tl.sqrt(-2.0 * tl.log(u1)) * tl.cos(_TWO_PI * u2)
                                    r_val = tl.minimum(tl.exp(mu_ln + sigma_ln * z), r_max)
                                    cur_r_sq = r_val * r_val
                                else:
                                    cur_r_sq = tl.full(offs.shape, rad_sq, dtype=tl.float32)

                                ddx = sx - gx_pos
                                ddy = sy - gy_pos
                                inside = (ddx * ddx + ddy * ddy) <= cur_r_sq
                                covered = covered | (active_g & inside)
                            gi += 1

            hits += covered.to(tl.int32)

        out_val = hits.to(tl.float32) / float(n_samples)
        tl.store(out_ptr + plane_base + offs, out_val, mask=mask)


def newson_grain_forward_triton(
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
    """Execute stochastic Boolean film grain synthesis via Triton JIT kernel on CUDA."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed in this Python environment.")
    if not input_bchw.is_cuda:
        raise RuntimeError("Triton kernel requires CUDA tensors.")

    b, c, h, w = input_bchw.shape
    n_variants, n_samples, _ = qmc_offsets.shape

    u = input_bchw.float().clamp(0.0, 1.0).contiguous()
    lam_scale = delta * delta * inv_pi_er2
    lam_map = (-torch.log1p(-u.clamp(max=0.9995)) * lam_scale).contiguous()
    out = torch.empty_like(u)
    qmc_flat = qmc_offsets.to(device=u.device, dtype=torch.float32).contiguous()

    block_size = 256
    n_pix = h * w
    grid = ((n_pix + block_size - 1) // block_size, b * c)
    has_dev = (dev > 1e-6) and (sigma_ln > 1e-6)

    _newson_grain_triton_kernel[grid](
        lam_map,
        out,
        qmc_flat,
        C=c,
        H=h,
        W=w,
        n_variants=n_variants,
        n_samples=n_samples,
        rad_sq=rad * rad,
        mu_ln=mu_ln,
        sigma_ln=sigma_ln,
        r_max=r_max,
        delta=delta,
        inv_delta=1.0 / delta,
        base_seed=int(seed) & 0xFFFFFFFF,
        frame_offset=int(frame_offset),
        constant_frame=constant_frame,
        constant_planes=constant_planes,
        HAS_DEV=has_dev,
        BLOCK_SIZE=block_size,
    )
    return out
