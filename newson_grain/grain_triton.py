"""OpenAI Triton JIT GPU kernel for translucent dye-cloud & Boolean stochastic film grain.

Supports both:
- Campbell-exact translucent biweight dye clouds (SOFT_CLOUD=True, 0 < cloud_kappa < 50)
- Classic Newson et al. (2017) hard Boolean silver disks (SOFT_CLOUD=False)
- Continuous Lewis-Shedler inhomogeneous Poisson thinning with bilinear lookup when delta > 1.0
"""

from __future__ import annotations

import math

import torch

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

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
        k_out = tl.zeros(cx.shape, dtype=tl.int32)
        small = (lam > 0.0) & (lam <= 12.0)
        large = lam > 12.0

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
    def _bilinear_u_triton(u_ptr, plane_base, gx_pos, gy_pos, H, W, mask):
        w_max = tl.full(gx_pos.shape, W - 1, dtype=tl.float32)
        h_max = tl.full(gy_pos.shape, H - 1, dtype=tl.float32)
        fx = tl.minimum(tl.maximum(gx_pos - 0.5, 0.0), w_max)
        fy = tl.minimum(tl.maximum(gy_pos - 0.5, 0.0), h_max)
        x0 = tl.floor(fx).to(tl.int32)
        y0 = tl.floor(fy).to(tl.int32)
        x1 = tl.minimum(x0 + 1, W - 1)
        y1 = tl.minimum(y0 + 1, H - 1)
        wx = fx - x0.to(tl.float32)
        wy = fy - y0.to(tl.float32)

        v00 = tl.load(u_ptr + plane_base + y0 * W + x0, mask=mask, other=0.0)
        v10 = tl.load(u_ptr + plane_base + y0 * W + x1, mask=mask, other=0.0)
        v01 = tl.load(u_ptr + plane_base + y1 * W + x0, mask=mask, other=0.0)
        v11 = tl.load(u_ptr + plane_base + y1 * W + x1, mask=mask, other=0.0)
        return (v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) + (v01 * (1.0 - wx) + v11 * wx) * wy

    @triton.jit
    def _newson_grain_triton_kernel(
        u_ptr,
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
        lam_scale,
        cloud_kappa,
        base_seed: tl.uint32,
        frame_offset,
        constant_frame: tl.constexpr,
        constant_planes: tl.constexpr,
        HAS_DEV: tl.constexpr,
        SOFT_CLOUD: tl.constexpr,
        USE_THINNING: tl.constexpr,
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

        acc_out = tl.zeros(offs.shape, dtype=tl.float32)

        for m in range(n_samples):
            q_idx = var_idx * (n_samples * 2) + m * 2
            dx_q = tl.load(qmc_ptr + q_idx, mask=mask, other=0.0)
            dy_q = tl.load(qmc_ptr + q_idx + 1, mask=mask, other=0.0)

            sx = px_c + dx_q
            sy = py_c + dy_q
            gx = tl.floor(sx * inv_delta).to(tl.int32)
            gy = tl.floor(sy * inv_delta).to(tl.int32)

            tau = tl.zeros(offs.shape, dtype=tl.float32)
            covered = tl.zeros(offs.shape, dtype=tl.int1)

            for ox in tl.static_range(-1, 2):
                for oy in tl.static_range(-1, 2):
                    if SOFT_CLOUD:
                        need_cell = mask & (tau < 9.0)
                    else:
                        need_cell = mask & (~covered)
                    if tl.max(need_cell.to(tl.int32), axis=0) > 0:
                        cx_i = gx + ox
                        cy_i = gy + oy
                        cx_f = cx_i.to(tl.float32)
                        cy_f = cy_i.to(tl.float32)

                        px_c0 = tl.minimum(tl.maximum(tl.floor((cx_f + 0.5) * delta).to(tl.int32), 0), W - 1)
                        py_c0 = tl.minimum(tl.maximum(tl.floor((cy_f + 0.5) * delta).to(tl.int32), 0), H - 1)
                        lam = tl.load(lam_ptr + plane_base + py_c0 * W + px_c0, mask=need_cell, other=0.0)

                        if USE_THINNING:
                            px_l = tl.minimum(tl.maximum(tl.floor(cx_f * delta).to(tl.int32), 0), W - 1)
                            px_r = tl.minimum(tl.maximum(tl.floor((cx_f + 1.0) * delta).to(tl.int32), 0), W - 1)
                            py_t = tl.minimum(tl.maximum(tl.floor(cy_f * delta).to(tl.int32), 0), H - 1)
                            py_b = tl.minimum(tl.maximum(tl.floor((cy_f + 1.0) * delta).to(tl.int32), 0), H - 1)
                            lam = tl.maximum(lam, tl.load(lam_ptr + plane_base + py_t * W + px_l, mask=need_cell, other=0.0))
                            lam = tl.maximum(lam, tl.load(lam_ptr + plane_base + py_t * W + px_r, mask=need_cell, other=0.0))
                            lam = tl.maximum(lam, tl.load(lam_ptr + plane_base + py_b * W + px_l, mask=need_cell, other=0.0))
                            lam = tl.maximum(lam, tl.load(lam_ptr + plane_base + py_b * W + px_r, mask=need_cell, other=0.0))

                        k_cnt = _sample_poisson_scalar(
                            lam, cx_i.to(tl.uint32), cy_i.to(tl.uint32), plane_key
                        )
                        k_cnt = tl.where(need_cell, k_cnt, 0)
                        max_k = tl.max(k_cnt, axis=0)

                        gi = tl.zeros((), dtype=tl.int32)
                        while gi < max_k:
                            if SOFT_CLOUD:
                                active_g = need_cell & (tau < 9.0) & (gi < k_cnt)
                            else:
                                active_g = need_cell & (~covered) & (gi < k_cnt)
                            if tl.max(active_g.to(tl.int32), axis=0) > 0:
                                c2 = tl.full(offs.shape, gi, dtype=tl.uint32)
                                c3 = tl.zeros(offs.shape, dtype=tl.uint32)
                                k1_g = tl.full(offs.shape, 0x243F6A88, dtype=tl.uint32)
                                r0, r1, r2, r3 = _philox4x32_7_triton(
                                    cx_i.to(tl.uint32), cy_i.to(tl.uint32), c2, c3, plane_key, k1_g
                                )
                                gx_pos = (cx_f + _u32_to_unit(r0)) * delta
                                gy_pos = (cy_f + _u32_to_unit(r1)) * delta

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
                                d2 = ddx * ddx + ddy * ddy
                                inside = d2 <= cur_r_sq

                                if USE_THINNING:
                                    hit_cand = active_g & inside
                                    if tl.max(hit_cand.to(tl.int32), axis=0) > 0:
                                        u_g = tl.minimum(
                                            _bilinear_u_triton(u_ptr, plane_base, gx_pos, gy_pos, H, W, hit_cand),
                                            0.9995,
                                        )
                                        lam_ex = -tl.log(1.0 - u_g) * lam_scale
                                        c3_t = tl.full(offs.shape, 1, dtype=tl.uint32)
                                        rt0, _, _, _ = _philox4x32_7_triton(
                                            cx_i.to(tl.uint32), cy_i.to(tl.uint32), c2, c3_t, plane_key, k1_g
                                        )
                                        keep = (_u32_to_unit(rt0) * lam) < lam_ex
                                        inside = inside & keep

                                if SOFT_CLOUD:
                                    t_w = tl.maximum(1.0 - d2 / cur_r_sq, 0.0)
                                    tau = tau + tl.where(active_g & inside, cloud_kappa * t_w * t_w, 0.0)
                                else:
                                    covered = covered | (active_g & inside)
                            gi += 1

            if SOFT_CLOUD:
                acc_out += 1.0 - tl.exp(-tau)
            else:
                acc_out += covered.to(tl.float32)

        out_val = acc_out / float(n_samples)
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
    cloud_kappa: float = 0.0,
) -> torch.Tensor:
    """Execute stochastic translucent dye-cloud / Boolean grain via Triton JIT kernel on CUDA."""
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
    qmc_contig = qmc_offsets.to(device=u.device, dtype=torch.float32).contiguous()

    n_pix = h * w
    block_size = 256
    grid = (triton.cdiv(n_pix, block_size), b * c)

    has_dev = bool(dev > 1e-6 and sigma_ln > 1e-6)
    soft_cloud = bool(0.0 < float(cloud_kappa) < 50.0)
    use_thinning = bool(delta > 1.0 + 1e-5)

    _newson_grain_triton_kernel[grid](
        u,
        lam_map,
        out,
        qmc_contig,
        C=c,
        H=h,
        W=w,
        n_variants=n_variants,
        n_samples=n_samples,
        rad_sq=float(rad * rad),
        mu_ln=float(mu_ln),
        sigma_ln=float(sigma_ln),
        r_max=float(r_max),
        delta=float(delta),
        inv_delta=float(1.0 / delta),
        lam_scale=float(lam_scale),
        cloud_kappa=float(cloud_kappa),
        base_seed=int(seed) & 0xFFFFFFFF,
        frame_offset=int(frame_offset),
        constant_frame=bool(constant_frame),
        constant_planes=bool(constant_planes),
        HAS_DEV=has_dev,
        SOFT_CLOUD=soft_cloud,
        USE_THINNING=use_thinning,
        BLOCK_SIZE=block_size,
    )
    return out
