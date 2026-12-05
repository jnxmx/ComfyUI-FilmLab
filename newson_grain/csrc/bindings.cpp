// MIT License - Copyright (c) 2026 ComfyUI-NewsonGrain Contributors

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <stdint.h>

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
);

torch::Tensor newson_grain_forward_cuda(
    torch::Tensor input_bchw,
    torch::Tensor qmc_offsets,
    double rad,
    double dev,
    double sigma_filter,
    double delta,
    double mu_ln,
    double sigma_ln,
    double r_max,
    double inv_pi_er2,
    int64_t seed,
    int64_t frame_offset,
    bool constant_frame,
    bool constant_planes,
    double cloud_kappa = 0.0
) {
    TORCH_CHECK(input_bchw.is_cuda(), "input_bchw must be a CUDA tensor");
    TORCH_CHECK(qmc_offsets.is_cuda(), "qmc_offsets must be a CUDA tensor");
    TORCH_CHECK(input_bchw.dim() == 4, "input_bchw must have shape [B, C, H, W]");
    TORCH_CHECK(qmc_offsets.dim() == 3 && qmc_offsets.size(2) == 2,
                "qmc_offsets must have shape [n_variants, n_samples, 2]");

    const at::cuda::OptionalCUDAGuard device_guard(device_of(input_bchw));

    auto in_contig = input_bchw.to(torch::kFloat32).contiguous();
    auto qmc_contig = qmc_offsets.to(torch::kFloat32).contiguous();
    auto output = torch::empty_like(in_contig);

    const int B = static_cast<int>(in_contig.size(0));
    const int C = static_cast<int>(in_contig.size(1));
    const int H = static_cast<int>(in_contig.size(2));
    const int W = static_cast<int>(in_contig.size(3));
    const int n_variants = static_cast<int>(qmc_contig.size(0));
    const int n_samples = static_cast<int>(qmc_contig.size(1));

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(in_contig.get_device()).stream();

    launch_newson_grain_cuda(
        in_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        qmc_contig.data_ptr<float>(),
        B, C, H, W,
        n_variants, n_samples,
        static_cast<float>(rad),
        static_cast<float>(dev),
        static_cast<float>(sigma_filter),
        static_cast<float>(delta),
        static_cast<float>(mu_ln),
        static_cast<float>(sigma_ln),
        static_cast<float>(r_max),
        static_cast<float>(inv_pi_er2),
        static_cast<float>(cloud_kappa),
        static_cast<uint32_t>(seed & 0xFFFFFFFFLL),
        frame_offset,
        constant_frame,
        constant_planes,
        stream
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("newson_grain_forward_cuda", &newson_grain_forward_cuda,
          "Newson stochastic film grain forward CUDA kernel");
}
