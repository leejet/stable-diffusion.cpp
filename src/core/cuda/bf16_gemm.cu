#include <cutlass/bfloat16.h>
#include <cutlass/gemm/device/gemm.h>
#include "bf16_gemm.h"

#ifndef SD_CUDA_FORCE_CUBLAS
using BF16LinearCombination = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;

struct BF16LoRAEpilogue : BF16LinearCombination {
    float scale;

    CUTLASS_HOST_DEVICE explicit BF16LoRAEpilogue(const Params& params)
        : BF16LinearCombination(params), scale(params.alpha) {}

    using BF16LinearCombination::operator();

    CUTLASS_DEVICE FragmentOutput operator()(const FragmentAccumulator& acc, const FragmentSource& base) const {
        FragmentOutput out;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kCount; ++i)
            out[i] = __fadd_rn(base[i], __fmul_rn(acc[i], scale));
        return out;
    }
};

template <typename Epilogue>
static SDBF16GemmResult bf16_gemm(const void* weight, const void* input, const float* base, float* output, int64_t rows, int64_t n, int64_t k, typename Epilogue::Params epilogue, cudaStream_t stream) {
    using Gemm = cutlass::gemm::device::Gemm<
        cutlass::bfloat16_t, cutlass::layout::RowMajor, cutlass::bfloat16_t, cutlass::layout::ColumnMajor,
        float, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<64, 128, 32>, cutlass::gemm::GemmShape<32, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>,
        Epilogue, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3>;
    Gemm gemm;
    const typename Gemm::Arguments args({int(rows), int(n), int(k)},
                                        {static_cast<const cutlass::bfloat16_t*>(input), k},
                                        {static_cast<const cutlass::bfloat16_t*>(weight), k}, {base, n}, {output, n}, epilogue);
    if (gemm.can_implement(args) != cutlass::Status::kSuccess)
        return SDBF16GemmResult::Unsupported;
    return gemm(args, nullptr, stream) == cutlass::Status::kSuccess ? SDBF16GemmResult::Success : SDBF16GemmResult::Failed;
}
#endif

SDBF16GemmResult sd_cuda_bf16_gemm(const void* weight, const void* input, float* output, int64_t rows, int64_t n, int64_t k, cudaStream_t stream) {
#ifdef SD_CUDA_FORCE_CUBLAS
    return SDBF16GemmResult::Unsupported;
#else
    if (rows < 512 || rows > 2048 || (n < 4096 && (n < 2048 || k < 2 * n)) || k % 8 || n % 4 ||
        (reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) % 16)
        return SDBF16GemmResult::Unsupported;
    return bf16_gemm<BF16LinearCombination>(weight, input, output, output, rows, n, k, {1.f, 0.f}, stream);
#endif
}

#ifndef SD_CUDA_FORCE_CUBLAS
SDBF16GemmResult sd_cuda_bf16_lora_gemm(const void* weight, const void* input, const float* base, float* output, int64_t rows, int64_t n, int64_t k, float scale, cudaStream_t stream) {
    return bf16_gemm<BF16LoRAEpilogue>(weight, input, base, output, rows, n, k, {scale, 1.f}, stream);
}
#endif
