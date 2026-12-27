#include "core/cpu/int8_gemm.h"
#include "core/ggml_extensions.h"

#ifndef SD_USE_UPSTREAM_GGML
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define SD_I8_X86
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

// The library is built for a baseline CPU, so the kernels enable their instruction sets per function.
#if defined(__GNUC__) || defined(__clang__)
#define SD_TARGET(isa) __attribute__((target(isa)))
#else
#define SD_TARGET(isa)
#endif

#if defined(__clang__)
#define SD_I8_AVX_VNNI (__clang_major__ >= 12)
#elif defined(__GNUC__)
#define SD_I8_AVX_VNNI (__GNUC__ >= 11)
#else
#define SD_I8_AVX_VNNI (_MSC_VER >= 1929)
#endif
#endif

namespace sd_cpu {

    // One tile is input_rows x weight_rows dot products: with 16 vector registers their sums stay in registers.
    static constexpr int tile_input_rows  = 2;
    static constexpr int tile_weight_rows = 4;

    // Threads take whole blocks. The input rows of a block have to stay in the L2 cache while the weights stream past.
    static constexpr int64_t block_input_rows = 128;
    // One cache line of the output, so that threads do not write to the same line.
    static constexpr int64_t cache_line_bytes  = 64;
    static constexpr int64_t block_weight_rows = cache_line_bytes / sizeof(float);
    static_assert(block_weight_rows % tile_weight_rows == 0);

    using TileFn = void (*)(const int8_t* const* x, const int8_t* const* w, int64_t k, int32_t* sums);

    struct TileKernel {
        TileFn run;
        int64_t step;         // k must be a multiple of this
        int32_t input_shift;  // added to every input value, the caller subtracts input_shift * sum(w)
    };

#ifdef SD_I8_X86
    enum class SIMDLevel { NONE,
                           AVX2,
                           AVX_VNNI };

    static void cpuid(int leaf, int subleaf, int regs[4]) {
#ifdef _MSC_VER
        __cpuidex(regs, leaf, subleaf);
#else
        __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
    }

    SD_TARGET("xsave")
    static bool os_saves_ymm() {
        constexpr uint64_t xmm_ymm_state = 0x6;
        return (_xgetbv(0) & xmm_ymm_state) == xmm_ymm_state;
    }

    static SIMDLevel detect_simd_level() {
        constexpr int osxsave_ecx = 1 << 27, avx2_ebx = 1 << 5, avx_vnni_eax = 1 << 4;
        int regs[4];
        cpuid(0, 0, regs);
        if (regs[0] < 7)
            return SIMDLevel::NONE;
        cpuid(1, 0, regs);
        if (!(regs[2] & osxsave_ecx) || !os_saves_ymm())
            return SIMDLevel::NONE;
        cpuid(7, 0, regs);
        if (!(regs[1] & avx2_ebx))
            return SIMDLevel::NONE;
        if (regs[0] >= 1) {
            cpuid(7, 1, regs);
            if (regs[0] & avx_vnni_eax)
                return SIMDLevel::AVX_VNNI;
        }
        return SIMDLevel::AVX2;
    }

    static SIMDLevel simd_level() {
        static const SIMDLevel level = detect_simd_level();
        return level;
    }

    SD_TARGET("avx2")
    static inline int32_t horizontal_sum(__m256i v) {
        __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        sum         = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2)));
        sum         = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(sum);
    }

    // maddubs needs an unsigned operand: |w| * (x with the sign of w). Weights may be -128, whose absolute value fits
    // uint8, while x is never -128. Two products are at most 2 * 128 * 127, so the int16 sums do not saturate.
    SD_TARGET("avx2")
    static void tile_avx2(const int8_t* const* x, const int8_t* const* w, int64_t k, int32_t* sums) {
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i acc[tile_input_rows][tile_weight_rows];
        for (auto& row : acc)
            for (auto& v : row)
                v = _mm256_setzero_si256();
        for (int64_t i = 0; i < k; i += sizeof(__m256i)) {
            for (int c = 0; c < tile_weight_rows; ++c) {
                const __m256i wv    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[c] + i));
                const __m256i w_abs = _mm256_abs_epi8(wv);
                for (int r = 0; r < tile_input_rows; ++r) {
                    const __m256i xv    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[r] + i));
                    const __m256i pairs = _mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(xv, wv));
                    acc[r][c]           = _mm256_add_epi32(acc[r][c], _mm256_madd_epi16(pairs, ones));
                }
            }
        }
        for (int r = 0; r < tile_input_rows; ++r)
            for (int c = 0; c < tile_weight_rows; ++c)
                sums[r * tile_weight_rows + c] = horizontal_sum(acc[r][c]);
    }

#if SD_I8_AVX_VNNI
    // dpbusd needs an unsigned operand: flipping the top bit adds 128 (-INT8_MIN) to x.
    SD_TARGET("avx2,avxvnni")
    static void tile_avx_vnni(const int8_t* const* x, const int8_t* const* w, int64_t k, int32_t* sums) {
        const __m256i top_bit = _mm256_set1_epi8(INT8_MIN);
        __m256i acc[tile_input_rows][tile_weight_rows];
        for (auto& row : acc)
            for (auto& v : row)
                v = _mm256_setzero_si256();
        for (int64_t i = 0; i < k; i += sizeof(__m256i)) {
            for (int r = 0; r < tile_input_rows; ++r) {
                const __m256i xv = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[r] + i)), top_bit);
                for (int c = 0; c < tile_weight_rows; ++c)
                    acc[r][c] = _mm256_dpbusd_avx_epi32(acc[r][c], xv, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[c] + i)));
            }
        }
        for (int r = 0; r < tile_input_rows; ++r)
            for (int c = 0; c < tile_weight_rows; ++c)
                sums[r * tile_weight_rows + c] = horizontal_sum(acc[r][c]);
    }
#endif

    SD_TARGET("avx2")
    static inline void butterfly(__m128& a, __m128& b, __m128& c, __m128& d) {
        const __m128 minus_a = _mm_xor_ps(a, _mm_set1_ps(-0.f));
        const __m128 out_a   = _mm_sub_ps(_mm_add_ps(_mm_add_ps(a, b), c), d);
        const __m128 out_b   = _mm_add_ps(_mm_sub_ps(_mm_add_ps(a, b), c), d);
        const __m128 out_c   = _mm_add_ps(_mm_add_ps(_mm_sub_ps(a, b), c), d);
        const __m128 out_d   = _mm_add_ps(_mm_add_ps(_mm_add_ps(minus_a, b), c), d);
        a = out_a, b = out_b, c = out_c, d = out_d;
    }

    SD_TARGET("avx2")
    static inline void butterfly(__m256& a, __m256& b, __m256& c, __m256& d) {
        const __m256 minus_a = _mm256_xor_ps(a, _mm256_set1_ps(-0.f));
        const __m256 out_a   = _mm256_sub_ps(_mm256_add_ps(_mm256_add_ps(a, b), c), d);
        const __m256 out_b   = _mm256_add_ps(_mm256_sub_ps(_mm256_add_ps(a, b), c), d);
        const __m256 out_c   = _mm256_add_ps(_mm256_add_ps(_mm256_sub_ps(a, b), c), d);
        const __m256 out_d   = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(minus_a, b), c), d);
        a = out_a, b = out_b, c = out_c, d = out_d;
    }

    // Strides 1 and 4 of the rotation mix values inside one 4x4 square.
    static constexpr int rotate_square = 16;

    // Same operations in the same order as sd_ggml_rotate_convrot, so the result is bit-identical.
    SD_TARGET("avx2")
    static void rotate_avx2(float* values, int64_t k, int group) {
        constexpr int lanes = sizeof(__m256) / sizeof(float);
        const __m256 scale  = _mm256_set1_ps(1.f / std::sqrt(static_cast<float>(group)));
        for (int64_t i = 0; i < k; i += lanes)
            _mm256_storeu_ps(values + i, _mm256_mul_ps(_mm256_loadu_ps(values + i), scale));
        for (int64_t base = 0; base < k; base += rotate_square) {
            __m128 a = _mm_loadu_ps(values + base), b = _mm_loadu_ps(values + base + 4);
            __m128 c = _mm_loadu_ps(values + base + 8), d = _mm_loadu_ps(values + base + 12);
            _MM_TRANSPOSE4_PS(a, b, c, d);
            butterfly(a, b, c, d);
            _MM_TRANSPOSE4_PS(a, b, c, d);
            butterfly(a, b, c, d);
            _mm_storeu_ps(values + base, a);
            _mm_storeu_ps(values + base + 4, b);
            _mm_storeu_ps(values + base + 8, c);
            _mm_storeu_ps(values + base + 12, d);
        }
        for (int stride = rotate_square; stride < group; stride *= 4) {
            for (int64_t base = 0; base < k; base += 4 * stride) {
                for (int j = 0; j < stride; j += lanes) {
                    float* p = values + base + j;
                    __m256 a = _mm256_loadu_ps(p), b = _mm256_loadu_ps(p + stride);
                    __m256 c = _mm256_loadu_ps(p + 2 * stride), d = _mm256_loadu_ps(p + 3 * stride);
                    butterfly(a, b, c, d);
                    _mm256_storeu_ps(p, a);
                    _mm256_storeu_ps(p + stride, b);
                    _mm256_storeu_ps(p + 2 * stride, c);
                    _mm256_storeu_ps(p + 3 * stride, d);
                }
            }
        }
    }

    // Returns how many leading values were processed.
    SD_TARGET("avx2")
    static int64_t max_abs_avx2(const float* values, int64_t k, float* maximum) {
        constexpr int lanes  = sizeof(__m256) / sizeof(float);
        const __m256 no_sign = _mm256_castsi256_ps(_mm256_set1_epi32(INT32_MAX));
        __m256 result        = _mm256_setzero_ps();
        int64_t i            = 0;
        for (; i + lanes <= k; i += lanes)
            result = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(values + i), no_sign), result);  // a NaN is skipped, as by std::max
        float lane_max[lanes];
        _mm256_storeu_ps(lane_max, result);
        *maximum = *std::max_element(lane_max, lane_max + lanes);
        return i;
    }

    // Returns how many leading values were processed. cvtps rounds like lrintf.
    SD_TARGET("avx2")
    static int64_t quantize_avx2(const float* values, int64_t k, float inverse, int8_t* dst) {
        constexpr int lanes = sizeof(__m256) / sizeof(float);
        const __m256 scale  = _mm256_set1_ps(inverse);
        const __m256i low = _mm256_set1_epi32(-127), high = _mm256_set1_epi32(127);
        const __m256i lane_order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);  // packs works within 128-bit halves
        int64_t i                = 0;
        for (; i + int64_t(sizeof(__m256i)) <= k; i += sizeof(__m256i)) {
            __m256i q[4];
            for (int j = 0; j < 4; ++j) {
                q[j] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(values + i + lanes * j), scale));
                q[j] = _mm256_min_epi32(high, _mm256_max_epi32(low, q[j]));
            }
            const __m256i packed = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_permutevar8x32_epi32(packed, lane_order));
        }
        return i;
    }
#endif

    static TileKernel select_tile_kernel() {
#ifdef SD_I8_X86
        switch (simd_level()) {
            case SIMDLevel::AVX_VNNI:
#if SD_I8_AVX_VNNI
                return {tile_avx_vnni, sizeof(__m256i), -INT8_MIN};
#endif
            case SIMDLevel::AVX2:
                return {tile_avx2, sizeof(__m256i), 0};
            default:
                break;
        }
#endif
        return {nullptr, 0, 0};
    }

    // Unsigned, so that an overflow wraps instead of being undefined.
    static uint32_t dot(const int8_t* x, const int8_t* w, int64_t k) {
        uint32_t sum = 0;
        for (int64_t i = 0; i < k; ++i)
            sum += uint32_t(int32_t(x[i]) * int32_t(w[i]));
        return sum;
    }

    static void unpack_w4(const uint8_t* packed, int64_t k, int8_t* dst) {
        for (int64_t i = 0; i < k / 2; ++i) {
            dst[2 * i]     = static_cast<int8_t>(((packed[i] & 15) ^ 8) - 8);
            dst[2 * i + 1] = static_cast<int8_t>(((packed[i] >> 4) ^ 8) - 8);
        }
    }

    void i8_quantize_row(const float* src, int64_t k, int group, int8_t* dst, float* scale) {
        thread_local std::vector<float> rotated;
        const float* values = src;
#ifdef SD_I8_X86
        const bool avx2 = simd_level() != SIMDLevel::NONE;
#endif
        if (group > 1) {
            rotated.assign(src, src + k);
#ifdef SD_I8_X86
            if (avx2 && group >= rotate_square)
                rotate_avx2(rotated.data(), k, group);
            else
#endif
                sd_ggml_rotate_convrot(rotated.data(), k, group);
            values = rotated.data();
        }

        float maximum = 0.f;
        int64_t i     = 0;
#ifdef SD_I8_X86
        if (avx2)
            i = max_abs_avx2(values, k, &maximum);
#endif
        for (; i < k; ++i)
            maximum = std::max(maximum, std::fabs(values[i]));
        *scale = maximum / 127.f;
        if (*scale == 0.f) {
            std::memset(dst, 0, k);
            return;
        }

        const float inverse = 1.f / *scale;
        i                   = 0;
#ifdef SD_I8_X86
        if (avx2)
            i = quantize_avx2(values, k, inverse, dst);
#endif
        for (; i < k; ++i)
            dst[i] = static_cast<int8_t>(std::max(-127L, std::min(127L, std::lrintf(values[i] * inverse))));
    }

    void i8_gemm(const I8GemmArgs& args, int ith, int nth) {
        static const TileKernel kernel = select_tile_kernel();
        thread_local std::vector<int8_t> unpacked;

        const int64_t k             = args.k;
        const int64_t k_tiled       = kernel.run ? k / kernel.step * kernel.step : 0;
        const int64_t input_blocks  = (args.rows + block_input_rows - 1) / block_input_rows;
        const int64_t weight_blocks = (args.n + block_weight_rows - 1) / block_weight_rows;
        if (args.packed_w4)
            unpacked.resize(block_weight_rows * k);

        for (int64_t block = ith; block < input_blocks * weight_blocks; block += nth) {
            const int64_t row_begin = block / weight_blocks * block_input_rows;
            const int64_t row_end   = std::min(args.rows, row_begin + block_input_rows);
            const int64_t col_begin = block % weight_blocks * block_weight_rows;
            const int64_t col_end   = std::min(args.n, col_begin + block_weight_rows);

            const int8_t* weights[block_weight_rows];
            uint32_t shift_sums[block_weight_rows] = {};
            for (int64_t col = col_begin; col < col_end; ++col) {
                const int64_t j = col - col_begin;
                if (args.packed_w4) {
                    unpack_w4(static_cast<const uint8_t*>(args.weight) + col * (k / 2), k, unpacked.data() + j * k);
                    weights[j] = unpacked.data() + j * k;
                } else {
                    weights[j] = static_cast<const int8_t*>(args.weight) + col * k;
                }
                if (kernel.input_shift) {
                    int32_t weight_sum = 0;
                    for (int64_t i = 0; i < k_tiled; ++i)
                        weight_sum += weights[j][i];
                    shift_sums[j] = uint32_t(kernel.input_shift) * uint32_t(weight_sum);
                }
            }

            for (int64_t col = col_begin; col < col_end; col += tile_weight_rows) {
                // A tile at the edge repeats its last row; the repeated sums are not used.
                const int64_t tile_cols = std::min<int64_t>(tile_weight_rows, col_end - col);
                const int8_t* w[tile_weight_rows];
                for (int64_t j = 0; j < tile_weight_rows; ++j)
                    w[j] = weights[col - col_begin + std::min(j, tile_cols - 1)];
                for (int64_t row = row_begin; row < row_end; row += tile_input_rows) {
                    const int64_t tile_rows = std::min<int64_t>(tile_input_rows, row_end - row);
                    const int8_t* x[tile_input_rows];
                    for (int64_t j = 0; j < tile_input_rows; ++j)
                        x[j] = args.input + (row + std::min(j, tile_rows - 1)) * k;
                    int32_t sums[tile_input_rows * tile_weight_rows] = {};
                    if (k_tiled)
                        kernel.run(x, w, k_tiled, sums);

                    for (int64_t r = 0; r < tile_rows; ++r) {
                        for (int64_t c = 0; c < tile_cols; ++c) {
                            const uint32_t sum = uint32_t(sums[r * tile_weight_rows + c]) - shift_sums[col - col_begin + c] +
                                                 dot(x[r] + k_tiled, w[c] + k_tiled, k - k_tiled);
                            int32_t signed_sum;
                            std::memcpy(&signed_sum, &sum, sizeof(sum));
                            float value = float(signed_sum) * args.input_scale[row + r];
                            if (args.weight_scale)
                                value *= args.weight_scale[col + c];
                            if (args.bias)
                                value += args.bias[col + c];
                            args.output[(row + r) * args.n + col + c] = value;
                        }
                    }
                }
            }
        }
    }

}
#endif
