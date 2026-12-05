// MIT License - Copyright (c) 2026 ComfyUI-NewsonGrain Contributors
// Clean-room CUDA 12.8 - 13.2 (Ampere sm_86 / Ada sm_89 / Blackwell sm_120)
// stochastic film grain kernels implementing Newson et al. (2017) + QMC + SMEM.

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kU32ToUnit = 5.960464477539063e-08f; // 2^-24 applied to (x >> 8)

constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;
constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;

constexpr int kBlockDim = 16;
constexpr int kMaxTileGrains = 1024;
constexpr float kTileQuantScale = 512.0f;

struct __align__(16) Uint4 {
    uint32_t x, y, z, w;
};

__device__ __forceinline__ Uint4 philox4x32_7(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1
) {
    uint32_t x0 = c0, x1 = c1, x2 = c2, x3 = c3;
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        uint32_t lo0 = x0 * kPhiloxM0;
        uint32_t hi0 = __umulhi(x0, kPhiloxM0);
        uint32_t lo1 = x2 * kPhiloxM1;
        uint32_t hi1 = __umulhi(x2, kPhiloxM1);

        x0 = hi1 ^ x1 ^ k0;
        x1 = lo1;
        x2 = hi0 ^ x3 ^ k1;
        x3 = lo0;

        k0 += kPhiloxW0;
        k1 += kPhiloxW1;
    }
    return {x0, x1, x2, x3};
}

__device__ __forceinline__ float u32_to_unit(uint32_t x) {
    return static_cast<float>(x >> 8) * kU32ToUnit;
}

__device__ __forceinline__ int sample_poisson(
    float lam, uint32_t cx, uint32_t cy, uint32_t plane_key
) {
    if (lam <= 0.0f) return 0;
    const uint32_t k0 = plane_key ^ 0x9E3779B9u;
    const uint32_t k1 = 0xA5A55A5Au;

    if (lam <= 12.0f) {
        const float exp_neg_lam = __expf(-lam);
        float prod = 1.0f;
        int k = 0;
        for (uint32_t step = 0; step < 12; ++step) {
            Uint4 r = philox4x32_7(cx, cy, step, 0x80000000u, k0, k1);
            const uint32_t words[4] = {r.x, r.y, r.z, r.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                prod *= fmaxf(u32_to_unit(words[j]), 1e-7f);
                if (prod <= exp_neg_lam) {
                    return k;
                }
                ++k;
            }
        }
        return k;
    }

    // Large-lambda O(1) 2nd-order Cornish-Fisher approximation (ChickenDream-inspired)
    Uint4 r = philox4x32_7(cx, cy, 0u, 0x80000001u, k0, k1);
    float u1 = fminf(fmaxf(u32_to_unit(r.x), 1e-7f), 1.0f - 1e-7f);
    float u2 = u32_to_unit(r.y);
    float z = sqrtf(-2.0f * __logf(u1)) * __cosf(kTwoPi * u2);
    float cf = lam + sqrtf(lam) * z + (1.0f / 6.0f) * (z * z - 1.0f) + 0.5f;
    return max(0, static_cast<int>(floorf(cf)));
}

__device__ __forceinline__ float fetch_lambda_px(
    const float* __restrict__ smem_lambda,
    const float* __restrict__ plane_u,
    int tile_x0, int tile_y0, int halo_px, int tile_w, int tile_h,
    int H, int W, float lam_scale,
    int px, int py
) {
    px = max(0, min(W - 1, px));
    py = max(0, min(H - 1, py));

    int lx = px - (tile_x0 - halo_px);
    int ly = py - (tile_y0 - halo_px);
    if (lx >= 0 && lx < tile_w && ly >= 0 && ly < tile_h) {
        return smem_lambda[ly * tile_w + lx];
    }
    float u = fminf(fmaxf(__ldg(&plane_u[py * W + px]), 0.0f), 0.9995f);
    return -__logf(1.0f - u) * lam_scale;
}

__device__ __forceinline__ float fetch_lambda(
    const float* __restrict__ smem_lambda,
    const float* __restrict__ plane_u,
    int tile_x0, int tile_y0, int halo_px, int tile_w, int tile_h,
    int H, int W, float delta, float lam_scale,
    int cx, int cy
) {
    int px = static_cast<int>(floorf((static_cast<float>(cx) + 0.5f) * delta));
    int py = static_cast<int>(floorf((static_cast<float>(cy) + 0.5f) * delta));
    return fetch_lambda_px(
        smem_lambda, plane_u, tile_x0, tile_y0, halo_px, tile_w, tile_h,
        H, W, lam_scale, px, py
    );
}

__device__ __forceinline__ float fetch_cell_max_lambda(
    const float* __restrict__ smem_lambda,
    const float* __restrict__ plane_u,
    int tile_x0, int tile_y0, int halo_px, int tile_w, int tile_h,
    int H, int W, float delta, float lam_scale,
    int cx, int cy
) {
    const float cxf = static_cast<float>(cx);
    const float cyf = static_cast<float>(cy);
    float lam = fetch_lambda_px(
        smem_lambda, plane_u, tile_x0, tile_y0, halo_px, tile_w, tile_h,
        H, W, lam_scale,
        static_cast<int>(floorf((cxf + 0.5f) * delta)),
        static_cast<int>(floorf((cyf + 0.5f) * delta))
    );
    const int pxl = static_cast<int>(floorf(cxf * delta));
    const int pxr = static_cast<int>(floorf((cxf + 1.0f) * delta));
    const int pyt = static_cast<int>(floorf(cyf * delta));
    const int pyb = static_cast<int>(floorf((cyf + 1.0f) * delta));
    lam = fmaxf(lam, fetch_lambda_px(smem_lambda, plane_u, tile_x0, tile_y0, halo_px, tile_w, tile_h, H, W, lam_scale, pxl, pyt));
    lam = fmaxf(lam, fetch_lambda_px(smem_lambda, plane_u, tile_x0, tile_y0, halo_px, tile_w, tile_h, H, W, lam_scale, pxr, pyt));
    lam = fmaxf(lam, fetch_lambda_px(smem_lambda, plane_u, tile_x0, tile_y0, halo_px, tile_w, tile_h, H, W, lam_scale, pxl, pyb));
    lam = fmaxf(lam, fetch_lambda_px(smem_lambda, plane_u, tile_x0, tile_y0, halo_px, tile_w, tile_h, H, W, lam_scale, pxr, pyb));
    return lam;
}

__device__ __forceinline__ float bilinear_u_global(
    const float* __restrict__ plane_u, int H, int W, float gx_pos, float gy_pos
) {
    float fx = fminf(fmaxf(gx_pos - 0.5f, 0.0f), static_cast<float>(W - 1));
    float fy = fminf(fmaxf(gy_pos - 0.5f, 0.0f), static_cast<float>(H - 1));
    int x0 = static_cast<int>(floorf(fx));
    int y0 = static_cast<int>(floorf(fy));
    int x1 = min(x0 + 1, W - 1);
    int y1 = min(y0 + 1, H - 1);
    float wx = fx - static_cast<float>(x0);
    float wy = fy - static_cast<float>(y0);

    float v00 = __ldg(&plane_u[y0 * W + x0]);
    float v10 = __ldg(&plane_u[y0 * W + x1]);
    float v01 = __ldg(&plane_u[y1 * W + x0]);
    float v11 = __ldg(&plane_u[y1 * W + x1]);
    return (v00 * (1.0f - wx) + v10 * wx) * (1.0f - wy) + (v01 * (1.0f - wx) + v11 * wx) * wy;
}

template <bool HAS_DEV, bool SOFT_CLOUD, bool USE_THINNING>
__device__ __forceinline__ float eval_point_microcells(
    float sx, float sy,
    const float* __restrict__ smem_lambda,
    const float* __restrict__ plane_u,
    int tile_x0, int tile_y0, int halo_px, int tile_w, int tile_h,
    int H, int W, float delta, float inv_delta, float lam_scale,
    float rad_sq, float mu_ln, float sigma_ln, float r_max,
    float cloud_kappa,
    uint32_t plane_key
) {
    const int gx = static_cast<int>(floorf(sx * inv_delta));
    const int gy = static_cast<int>(floorf(sy * inv_delta));

    constexpr int kOffsets[9][2] = {
        {0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1},
        {-1, -1}, {1, -1}, {-1, 1}, {1, 1}
    };

    float tau = 0.0f;

    #pragma unroll
    for (int ni = 0; ni < 9; ++ni) {
        const int cx = gx + kOffsets[ni][0];
        const int cy = gy + kOffsets[ni][1];
        const float lam = USE_THINNING
            ? fetch_cell_max_lambda(
                smem_lambda, plane_u, tile_x0, tile_y0, halo_px, tile_w, tile_h,
                H, W, delta, lam_scale, cx, cy
              )
            : fetch_lambda(
                smem_lambda, plane_u, tile_x0, tile_y0, halo_px, tile_w, tile_h,
                H, W, delta, lam_scale, cx, cy
              );
        if (lam <= 0.0f) continue;

        const int k_count = sample_poisson(
            lam, static_cast<uint32_t>(cx), static_cast<uint32_t>(cy), plane_key
        );
        for (int gi = 0; gi < k_count; ++gi) {
            Uint4 r = philox4x32_7(
                static_cast<uint32_t>(cx),
                static_cast<uint32_t>(cy),
                static_cast<uint32_t>(gi),
                0u,
                plane_key,
                0x243F6A88u
            );
            float grain_x = (static_cast<float>(cx) + u32_to_unit(r.x)) * delta;
            float grain_y = (static_cast<float>(cy) + u32_to_unit(r.y)) * delta;
            float cur_r_sq = rad_sq;
            if constexpr (HAS_DEV) {
                float u1 = fminf(fmaxf(u32_to_unit(r.z), 1e-7f), 1.0f - 1e-7f);
                float u2 = u32_to_unit(r.w);
                float z = sqrtf(-2.0f * __logf(u1)) * __cosf(kTwoPi * u2);
                float r_val = fminf(__expf(mu_ln + sigma_ln * z), r_max);
                cur_r_sq = r_val * r_val;
            }
            float dx = sx - grain_x;
            float dy = sy - grain_y;
            float d2 = dx * dx + dy * dy;
            if (d2 <= cur_r_sq) {
                if constexpr (USE_THINNING) {
                    float u_g = fminf(fmaxf(bilinear_u_global(plane_u, H, W, grain_x, grain_y), 0.0f), 0.9995f);
                    float lam_ex = -__logf(1.0f - u_g) * lam_scale;
                    Uint4 rt = philox4x32_7(
                        static_cast<uint32_t>(cx),
                        static_cast<uint32_t>(cy),
                        static_cast<uint32_t>(gi),
                        1u,
                        plane_key,
                        0x243F6A88u
                    );
                    if (u32_to_unit(rt.x) * lam >= lam_ex) {
                        continue;
                    }
                }
                if constexpr (SOFT_CLOUD) {
                    float t = fmaxf(1.0f - d2 / cur_r_sq, 0.0f);
                    tau += cloud_kappa * t * t;
                    if (tau >= 9.0f) {
                        return 1.0f - __expf(-tau);
                    }
                } else {
                    return 1.0f;
                }
            }
        }
    }
    if constexpr (SOFT_CLOUD) {
        return 1.0f - __expf(-tau);
    }
    return 0.0f;
}

template <bool HAS_DEV, bool ENABLE_TILED_BITMASK, bool SOFT_CLOUD, bool USE_THINNING>
__global__ void newson_grain_kernel(
    const float* __restrict__ input_bchw,
    float* __restrict__ output_bchw,
    const float* __restrict__ qmc_offsets,
    int B, int C, int H, int W,
    int n_variants, int n_samples,
    int halo_px,
    float rad_sq, float mu_ln, float sigma_ln, float r_max,
    float delta, float inv_delta, float lam_scale,
    float cloud_kappa,
    uint32_t base_seed, int64_t frame_offset,
    bool constant_frame, bool constant_planes
) {
    extern __shared__ unsigned char smem_raw[];

    const int tile_w = kBlockDim + 2 * halo_px;
    const int tile_h = kBlockDim + 2 * halo_px;
    const int tile_pixels = tile_w * tile_h;

    float* smem_lambda = reinterpret_cast<float*>(smem_raw);
    int* smem_flags = reinterpret_cast<int*>(smem_lambda + tile_pixels);

    // Optional Regime A tiled bitmask buffers placed right after flags
    uint16_t* smem_gx = reinterpret_cast<uint16_t*>(smem_flags + 4);
    uint16_t* smem_gy = smem_gx + kMaxTileGrains;
    uint16_t* smem_gr = smem_gy + kMaxTileGrains;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * kBlockDim + tx;

    const int tile_x0 = blockIdx.x * kBlockDim;
    const int tile_y0 = blockIdx.y * kBlockDim;
    const int x = tile_x0 + tx;
    const int y = tile_y0 + ty;

    const int bc = blockIdx.z;
    const int bi = bc / C;
    const int ci = bc - bi * C;

    const int64_t plane_stride = static_cast<int64_t>(H) * static_cast<int64_t>(W);
    const float* plane_u = input_bchw + static_cast<int64_t>(bc) * plane_stride;
    float* plane_out = output_bchw + static_cast<int64_t>(bc) * plane_stride;

    if (tid < 4) {
        // [0]=all_zero, [1]=all_one, [2]=grain_count, [3]=overflow_flag
        smem_flags[tid] = (tid < 2) ? 1 : 0;
    }
    __syncthreads();

    // Cooperatively load Pre-Log lambda tile + halo into Shared Memory
    int local_zero = 1;
    int local_one = 1;
    for (int idx = tid; idx < tile_pixels; idx += (kBlockDim * kBlockDim)) {
        const int ly = idx / tile_w;
        const int lx = idx - ly * tile_w;
        const int gx = max(0, min(W - 1, tile_x0 - halo_px + lx));
        const int gy = max(0, min(H - 1, tile_y0 - halo_px + ly));
        const float u_raw = __ldg(&plane_u[gy * W + gx]);
        const float u = fminf(fmaxf(u_raw, 0.0f), 1.0f);
        if (u > 1e-6f) local_zero = 0;
        if (u < 1.0f - 1e-6f) local_one = 0;
        const float u_clamped = fminf(u, 0.9995f);
        smem_lambda[idx] = -__logf(1.0f - u_clamped) * lam_scale;
    }
    if (local_zero == 0) atomicAnd(&smem_flags[0], 0);
    if (local_one == 0) atomicAnd(&smem_flags[1], 0);
    __syncthreads();

    const bool inside_img = (x < W && y < H);
    if (smem_flags[0] == 1) {
        if (inside_img) plane_out[y * W + x] = 0.0f;
        return;
    }
    if (smem_flags[1] == 1) {
        if (inside_img) plane_out[y * W + x] = 1.0f;
        return;
    }

    const uint32_t f_seed = constant_frame ? 0u : static_cast<uint32_t>(frame_offset + bi);
    const uint32_t p_seed = constant_planes ? 0u : static_cast<uint32_t>(ci);
    const uint32_t plane_key = base_seed ^ (f_seed * 0x9E3779B1u) ^ (p_seed * 0x85EBCA77u);

    // Regime A: Cooperative Shared-Memory Tiled Grain Cache + 32-bit Bitmask Early Exit
    if constexpr (ENABLE_TILED_BITMASK) {
        const float origin_x = static_cast<float>(tile_x0 - halo_px);
        const float origin_y = static_cast<float>(tile_y0 - halo_px);
        const int c_x0 = static_cast<int>(floorf((origin_x - r_max) * inv_delta));
        const int c_y0 = static_cast<int>(floorf((origin_y - r_max) * inv_delta));
        const int c_x1 = static_cast<int>(floorf((static_cast<float>(tile_x0 + kBlockDim + halo_px) + r_max) * inv_delta));
        const int c_y1 = static_cast<int>(floorf((static_cast<float>(tile_y0 + kBlockDim + halo_px) + r_max) * inv_delta));
        const int nc_x = c_x1 - c_x0 + 1;
        const int nc_y = c_y1 - c_y0 + 1;
        const int total_cells = nc_x * nc_y;

        if (total_cells > 0 && total_cells <= 1024 && (static_cast<float>(tile_w) * kTileQuantScale) < 46000.0f) {
            for (int c_idx = tid; c_idx < total_cells; c_idx += (kBlockDim * kBlockDim)) {
                const int cy_off = c_idx / nc_x;
                const int cx_off = c_idx - cy_off * nc_x;
                const int cx = c_x0 + cx_off;
                const int cy = c_y0 + cy_off;
                const float lam = fetch_lambda(
                    smem_lambda, plane_u, tile_x0, tile_y0, halo_px, tile_w, tile_h,
                    H, W, delta, lam_scale, cx, cy
                );
                if (lam <= 0.0f) continue;

                const int k_count = sample_poisson(
                    lam, static_cast<uint32_t>(cx), static_cast<uint32_t>(cy), plane_key
                );
                if (k_count <= 0) continue;

                const int base_slot = atomicAdd(&smem_flags[2], k_count);
                if (base_slot + k_count > kMaxTileGrains) {
                    atomicExch(&smem_flags[3], 1);
                    break;
                }

                for (int gi = 0; gi < k_count; ++gi) {
                    Uint4 r = philox4x32_7(
                        static_cast<uint32_t>(cx),
                        static_cast<uint32_t>(cy),
                        static_cast<uint32_t>(gi),
                        0u,
                        plane_key,
                        0x243F6A88u
                    );
                    float gx_f = (static_cast<float>(cx) + u32_to_unit(r.x)) * delta - origin_x;
                    float gy_f = (static_cast<float>(cy) + u32_to_unit(r.y)) * delta - origin_y;
                    float cur_r = sqrtf(rad_sq);
                    if constexpr (HAS_DEV) {
                        float u1 = fminf(fmaxf(u32_to_unit(r.z), 1e-7f), 1.0f - 1e-7f);
                        float u2 = u32_to_unit(r.w);
                        float z = sqrtf(-2.0f * __logf(u1)) * __cosf(kTwoPi * u2);
                        cur_r = fminf(__expf(mu_ln + sigma_ln * z), r_max);
                    }
                    const int slot = base_slot + gi;
                    const int qx = max(0, min(65535, static_cast<int>(lrintf(gx_f * kTileQuantScale))));
                    const int qy = max(0, min(65535, static_cast<int>(lrintf(gy_f * kTileQuantScale))));
                    const int qr = max(1, min(65535, static_cast<int>(lrintf(cur_r * kTileQuantScale))));
                    smem_gx[slot] = static_cast<uint16_t>(qx);
                    smem_gy[slot] = static_cast<uint16_t>(qy);
                    smem_gr[slot] = static_cast<uint16_t>(qr);
                }
            }
            __syncthreads();

            if (smem_flags[3] == 0) {
                if (!inside_img) return;
                const int n_grains = smem_flags[2];
                const int var_idx = static_cast<int>(
                    ((static_cast<uint32_t>(x) * 73856093u) ^
                     (static_cast<uint32_t>(y) * 19349663u) ^ base_seed) %
                    static_cast<uint32_t>(n_variants)
                );
                const float* var_ptr = qmc_offsets + static_cast<int64_t>(var_idx) * n_samples * 2;
                const float px_rel = (static_cast<float>(x) + 0.5f) - origin_x;
                const float py_rel = (static_cast<float>(y) + 0.5f) - origin_y;

                int total_hits = 0;
                for (int s0 = 0; s0 < n_samples; s0 += 32) {
                    const int cur_s = min(32, n_samples - s0);
                    const uint32_t target_mask = (cur_s == 32) ? 0xFFFFFFFFu : ((1u << cur_s) - 1u);
                    uint32_t covered_mask = 0u;

                    int32_t qsx[32];
                    int32_t qsy[32];
                    for (int m = 0; m < cur_s; ++m) {
                        const float dx = __ldg(&var_ptr[(s0 + m) * 2 + 0]);
                        const float dy = __ldg(&var_ptr[(s0 + m) * 2 + 1]);
                        qsx[m] = static_cast<int32_t>(lrintf((px_rel + dx) * kTileQuantScale));
                        qsy[m] = static_cast<int32_t>(lrintf((py_rel + dy) * kTileQuantScale));
                    }

                    for (int g = 0; g < n_grains; ++g) {
                        if (covered_mask == target_mask) break;
                        const int32_t gx_q = static_cast<int32_t>(smem_gx[g]);
                        const int32_t gy_q = static_cast<int32_t>(smem_gy[g]);
                        const int32_t gr_q = static_cast<int32_t>(smem_gr[g]);
                        const int32_t gr_sq = gr_q * gr_q;

                        for (int m = 0; m < cur_s; ++m) {
                            const uint32_t bit = (1u << m);
                            if (covered_mask & bit) continue;
                            const int32_t dx_q = qsx[m] - gx_q;
                            const int32_t dy_q = qsy[m] - gy_q;
                            if (dx_q * dx_q + dy_q * dy_q <= gr_sq) {
                                covered_mask |= bit;
                            }
                        }
                    }
                    total_hits += __popc(covered_mask);
                }
                plane_out[y * W + x] = static_cast<float>(total_hits) / static_cast<float>(n_samples);
                return;
            }
            // If SMEM grain buffer overflowed, fall through seamlessly to Regime B below
        }
    }

    if (!inside_img) return;

    // Regime B: Register-level 3x3 micro-cell scan with Morton-sorted QMC
    const int var_idx = static_cast<int>(
        ((static_cast<uint32_t>(x) * 73856093u) ^
         (static_cast<uint32_t>(y) * 19349663u) ^ base_seed) %
        static_cast<uint32_t>(n_variants)
    );
    const float* var_ptr = qmc_offsets + static_cast<int64_t>(var_idx) * n_samples * 2;
    const float px_c = static_cast<float>(x) + 0.5f;
    const float py_c = static_cast<float>(y) + 0.5f;

    float hits = 0.0f;
    for (int m = 0; m < n_samples; ++m) {
        const float sx = px_c + __ldg(&var_ptr[m * 2 + 0]);
        const float sy = py_c + __ldg(&var_ptr[m * 2 + 1]);
        hits += eval_point_microcells<HAS_DEV, SOFT_CLOUD, USE_THINNING>(
            sx, sy,
            smem_lambda, plane_u,
            tile_x0, tile_y0, halo_px, tile_w, tile_h,
            H, W, delta, inv_delta, lam_scale,
            rad_sq, mu_ln, sigma_ln, r_max,
            cloud_kappa,
            plane_key
        );
    }

    plane_out[y * W + x] = hits / static_cast<float>(n_samples);
}

} // namespace

template <bool HAS_DEV, bool ENABLE_TILED_BITMASK, bool SOFT_CLOUD, bool USE_THINNING>
static inline void dispatch_grain_kernel(
    dim3 grid, dim3 block, size_t smem_bytes, cudaStream_t stream,
    const float* input_bchw, float* output_bchw, const float* qmc_offsets,
    int B, int C, int H, int W, int n_variants, int n_samples, int halo_px,
    float rad_sq, float mu_ln, float sigma_ln, float r_max,
    float delta, float inv_delta, float lam_scale, float cloud_kappa,
    uint32_t base_seed, int64_t frame_offset, bool constant_frame, bool constant_planes
) {
    newson_grain_kernel<HAS_DEV, ENABLE_TILED_BITMASK, SOFT_CLOUD, USE_THINNING>
        <<<grid, block, smem_bytes, stream>>>(
            input_bchw, output_bchw, qmc_offsets,
            B, C, H, W, n_variants, n_samples, halo_px,
            rad_sq, mu_ln, sigma_ln, r_max,
            delta, inv_delta, lam_scale, cloud_kappa,
            base_seed, frame_offset, constant_frame, constant_planes
        );
}

extern "C" void launch_newson_grain_cuda(
    const float* input_bchw,
    float* output_bchw,
    const float* qmc_offsets,
    int B, int C, int H, int W,
    int n_variants, int n_samples,
    float rad, float dev, float sigma_filter,
    float delta, float mu_ln, float sigma_ln, float r_max,
    float inv_pi_er2,
    float cloud_kappa,
    uint32_t base_seed, int64_t frame_offset,
    bool constant_frame, bool constant_planes,
    cudaStream_t stream
) {
    const float inv_delta = 1.0f / delta;
    const float lam_scale = delta * delta * inv_pi_er2;
    const float rad_sq = rad * rad;

    const float filter_reach = (sigma_filter > 0.0f) ? (3.0f * sigma_filter) : 0.5f;
    const int halo_px = max(1, min(12, static_cast<int>(ceilf(filter_reach + r_max + 0.5f))));
    const int tile_w = kBlockDim + 2 * halo_px;
    const int tile_h = kBlockDim + 2 * halo_px;
    const size_t base_smem = static_cast<size_t>(tile_w * tile_h) * sizeof(float) + 16;

    const bool soft_cloud = (cloud_kappa > 0.0f) && (cloud_kappa < 50.0f);
    const bool use_thinning = (delta > 1.00001f);
    const bool use_tiled_bitmask =
        (!soft_cloud) && (!use_thinning) && (delta >= 0.45f) && ((tile_w * kTileQuantScale) < 46000.0f);
    const size_t smem_bytes = use_tiled_bitmask
        ? base_smem + static_cast<size_t>(kMaxTileGrains) * 3 * sizeof(uint16_t)
        : base_smem;

    const dim3 block(kBlockDim, kBlockDim, 1);
    const dim3 grid((W + kBlockDim - 1) / kBlockDim, (H + kBlockDim - 1) / kBlockDim, B * C);

    const bool has_dev = (dev > 1e-6f) && (sigma_ln > 1e-6f);

    if (use_tiled_bitmask) {
        if (has_dev) {
            dispatch_grain_kernel<true, true, false, false>(
                grid, block, smem_bytes, stream, input_bchw, output_bchw, qmc_offsets,
                B, C, H, W, n_variants, n_samples, halo_px, rad_sq, mu_ln, sigma_ln, r_max,
                delta, inv_delta, lam_scale, cloud_kappa, base_seed, frame_offset, constant_frame, constant_planes
            );
        } else {
            dispatch_grain_kernel<false, true, false, false>(
                grid, block, smem_bytes, stream, input_bchw, output_bchw, qmc_offsets,
                B, C, H, W, n_variants, n_samples, halo_px, rad_sq, mu_ln, sigma_ln, r_max,
                delta, inv_delta, lam_scale, cloud_kappa, base_seed, frame_offset, constant_frame, constant_planes
            );
        }
        return;
    }

    if (soft_cloud) {
        if (use_thinning) {
            if (has_dev) {
                dispatch_grain_kernel<true, false, true, true>(
                    grid, block, smem_bytes, stream, input_bchw, output_bchw, qmc_offsets,
                    B, C, H, W, n_variants, n_samples, halo_px, rad_sq, mu_ln, sigma_ln, r_max,
                    delta, inv_delta, lam_scale, cloud_kappa, base_seed, frame_offset, constant_frame, constant_planes
                );
            } else {
                dispatch_grain_kernel<false, false, true, true>(
                    grid, block, smem_bytes, stream, input_bchw, output_bchw, qmc_offsets,
                    B, C, H, W, n_variants, n_samples, halo_px, rad_sq, mu_ln, sigma_ln, r_max,
                    delta, inv_delta, lam_scale, cloud_kappa, base_seed, frame_offset, constant_frame, constant_planes
                );
            }
        } else {
            if (has_dev) {
                dispatch_grain_kernel<true, false, true, false>(
                    grid, block, smem_bytes, stream, input_bchw, output_bchw, qmc_offsets,
                    B, C, H, W, n_variants, n_samples, halo_px, rad_sq, mu_ln, sigma_ln, r_max,
                    delta, inv_delta, lam_scale, cloud_kappa, base_seed, frame_offset, constant_frame, constant_planes
                );
            } else {
                dispatch_grain_kernel<false, false, true, false>(
                    grid, block, smem_bytes, stream, input_bchw, output_bchw, qmc_offsets,
                    B, C, H, W, n_variants, n_samples, halo_px, rad_sq, mu_ln, sigma_ln, r_max,
                    delta, inv_delta, lam_scale, cloud_kappa, base_seed, frame_offset, constant_frame, constant_planes
                );
            }
        }
    } else {
        if (use_thinning) {
            if (has_dev) {
                dispatch_grain_kernel<true, false, false, true>(
                    grid, block, smem_bytes, stream, input_bchw, output_bchw, qmc_offsets,
                    B, C, H, W, n_variants, n_samples, halo_px, rad_sq, mu_ln, sigma_ln, r_max,
                    delta, inv_delta, lam_scale, cloud_kappa, base_seed, frame_offset, constant_frame, constant_planes
                );
            } else {
                dispatch_grain_kernel<false, false, false, true>(
                    grid, block, smem_bytes, stream, input_bchw, output_bchw, qmc_offsets,
                    B, C, H, W, n_variants, n_samples, halo_px, rad_sq, mu_ln, sigma_ln, r_max,
                    delta, inv_delta, lam_scale, cloud_kappa, base_seed, frame_offset, constant_frame, constant_planes
                );
            }
        } else {
            if (has_dev) {
                dispatch_grain_kernel<true, false, false, false>(
                    grid, block, smem_bytes, stream, input_bchw, output_bchw, qmc_offsets,
                    B, C, H, W, n_variants, n_samples, halo_px, rad_sq, mu_ln, sigma_ln, r_max,
                    delta, inv_delta, lam_scale, cloud_kappa, base_seed, frame_offset, constant_frame, constant_planes
                );
            } else {
                dispatch_grain_kernel<false, false, false, false>(
                    grid, block, smem_bytes, stream, input_bchw, output_bchw, qmc_offsets,
                    B, C, H, W, n_variants, n_samples, halo_px, rad_sq, mu_ln, sigma_ln, r_max,
                    delta, inv_delta, lam_scale, cloud_kappa, base_seed, frame_offset, constant_frame, constant_planes
                );
            }
        }
    }
}
