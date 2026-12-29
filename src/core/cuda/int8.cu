#include <cstdlib>
#include "convrot_kernel.h"
#include "core/ggml_extensions.h"
#ifdef SD_CUDA_I8_CUTLASS
#include "core/cuda/i8_gemm.h"
#else
struct SDI8CudaGemmPlan;
#endif

#include "int8_common.h"
#if defined(SD_CUDA_VENDOR_HIP)
#include "hip_i8_gemm.h"
#elif !defined(SD_CUDA_VENDOR_MUSA)
#include <cublas_v2.h>
#endif
#include <algorithm>
#include <climits>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace SD_CUDA_NAMESPACE {
    namespace sd_i8_cuda {
        using i8::aligned;
        using i8::blas_supported;
        using i8::warp_reduce_max;

        static __global__ void quantize_rowwise_i8_cuda(const float* src, int8_t* dst, float* scales, int64_t k, int64_t rows) {
            const int64_t row = blockIdx.x;
            const int tid     = threadIdx.x;
            if (row >= rows) {
                return;
            }

            __shared__ float maxima[256];
            const float* src_row = src + row * k;
            int8_t* dst_row      = dst + row * k;
            float local_max      = 0.0f;
            for (int64_t i = tid; i < k; i += blockDim.x) {
                local_max = fmaxf(local_max, fabsf(src_row[i]));
            }
            maxima[tid] = local_max;
            __syncthreads();

            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
                }
                __syncthreads();
            }

            const float scale = maxima[0] / 127.0f;
            if (tid == 0) {
                scales[row] = scale;
            }
            if (scale == 0.0f) {
                for (int64_t i = tid; i < k; i += blockDim.x) {
                    dst_row[i] = 0;
                }
                return;
            }

            const float inv_scale = 1.0f / scale;
            for (int64_t i = tid; i < k; i += blockDim.x) {
                int value  = __float2int_rn(src_row[i] * inv_scale);
                value      = max(-127, min(127, value));
                dst_row[i] = (int8_t)value;
            }
        }
        static __device__ __forceinline__ float convrot_h4_cuda(float a, float b, float c, float d, int index) {
            a = index == 3 ? -a : a;
            b = index == 2 ? -b : b;
            c = index == 1 ? -c : c;
            d = index == 0 ? -d : d;
            return __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
        }
        static __global__ void quantize_convrot(const float* src, int8_t* dst, float* scales, int64_t k, int64_t rows, int64_t dst_stride) {
            constexpr int group_size = 256;
            const int64_t row        = blockIdx.x;
            const int tid            = threadIdx.x;
            if (row >= rows)
                return;
            extern __shared__ float values[];
            __shared__ float maxima[32];
            const float* src_row = src + row * k;
            int8_t* dst_row      = dst + row * dst_stride;
            {
                const int lane = tid % 32;
                for (int64_t group = tid / 32; group < k / group_size; group += blockDim.x / 32) {
                    float v[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int64_t i   = group * group_size + j * 32 + lane;
                        const float value = src_row[i];
                        v[j]              = value * (1.0f / 16.0f);
                    }
                    // One logical warp owns H256, keeping every butterfly in registers.
#pragma unroll
                    for (int stride = 1; stride <= 4; stride *= 4) {
                        const int base = lane & ~(3 * stride);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float a = cuda_shuffle(v[j], base, 32);
                            const float b = cuda_shuffle(v[j], base + stride, 32);
                            const float c = cuda_shuffle(v[j], base + 2 * stride, 32);
                            const float d = cuda_shuffle(v[j], base + 3 * stride, 32);
                            v[j]          = convrot_h4_cuda(a, b, c, d, (lane / stride) % 4);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        const float a = cuda_shuffle(v[j], lane % 16, 32);
                        const float b = cuda_shuffle(v[j], lane % 16 + 16, 32);
                        const float c = cuda_shuffle(v[j + 1], lane % 16, 32);
                        const float d = cuda_shuffle(v[j + 1], lane % 16 + 16, 32);
                        v[j]          = convrot_h4_cuda(a, b, c, d, lane / 16);
                        v[j + 1]      = convrot_h4_cuda(a, b, c, d, 2 + lane / 16);
                    }
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float a = v[j], b = v[j + 2], c = v[j + 4], d = v[j + 6];
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            values[group * group_size + (j + 2 * t) * 32 + lane] = convrot_h4_cuda(a, b, c, d, t);
                        }
                    }
                }
                __syncthreads();
            }
            float local_max = 0.0f;
            for (int64_t i = tid; i < k; i += blockDim.x) {
                local_max = fmaxf(local_max, fabsf(values[i]));
            }
            local_max      = warp_reduce_max<32>(local_max);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            if (lane == 0) {
                maxima[warp] = local_max;
            }
            __syncthreads();

            if (warp == 0) {
                local_max = lane < blockDim.x / 32 ? maxima[lane] : 0.0f;
                local_max = warp_reduce_max<32>(local_max);
                if (lane == 0) {
                    maxima[0] = local_max / 127.0f;
                    if (scales != nullptr) {
                        scales[row] = maxima[0];
                    } else {
                        *((float*)(dst_row + k)) = maxima[0];
                    }
                }
            }
            __syncthreads();

            const float row_scale = maxima[0];
            const float inv_scale = row_scale == 0.0f ? 0.0f : 1.0f / row_scale;
            for (int64_t i = tid; i < k; i += blockDim.x) {
                int value  = row_scale == 0.0f ? 0 : __float2int_rn(values[i] * inv_scale);
                value      = max(-127, min(127, value));
                dst_row[i] = (int8_t)value;
            }
        }

        template <typename Input>
        static __global__ void convrot_group_amax_i8_cuda(
            Input input,
            float* partial_max,
            int64_t k,
            int64_t groups,
            int64_t total_groups) {
            const int64_t index = blockIdx.x;
            const int tid       = threadIdx.x;
            if (index >= total_groups) {
                return;
            }

            __shared__ float values[256];
            __shared__ float maxima[2];
            const int64_t row   = index / groups;
            const int64_t group = index - row * groups;
#pragma unroll
            for (int i = tid; i < 256; i += 64) {
                values[i] = input.load(row, group * 256 + i, k) * (1.0f / 16.0f);
            }
            __syncthreads();

#pragma unroll
            for (int stride = 1; stride < 256; stride *= 4) {
                const int base = (tid / stride) * 4 * stride + tid % stride;
                const int i0   = base;
                const int i1   = i0 + stride;
                const int i2   = i1 + stride;
                const int i3   = i2 + stride;
                const float a  = values[i0];
                const float b  = values[i1];
                const float c  = values[i2];
                const float d  = values[i3];
                values[i0]     = a + b + c - d;
                values[i1]     = a + b - c + d;
                values[i2]     = a - b + c + d;
                values[i3]     = -a + b + c + d;
                __syncthreads();
            }

#pragma unroll
            for (int i = tid; i < 256; i += 64)
                input.store(row * k + group * 256 + i, values[i]);
            float value = fmaxf(fabsf(values[tid]), fabsf(values[tid + 64]));
            value       = fmaxf(value, fabsf(values[tid + 128]));
            value       = fmaxf(value, fabsf(values[tid + 192]));
            value       = warp_reduce_max<32>(value);
            if ((tid & 31) == 0) {
                maxima[tid >> 5] = value;
            }
            __syncthreads();
            if (tid == 0) {
                partial_max[index] = fmaxf(maxima[0], maxima[1]);
            }
        }

        struct ConvrotInput {
            const float* values;

            __device__ float load(int64_t row, int64_t col, int64_t width) const {
                return values[row * width + col];
            }
            __device__ void store(int64_t, float) const {}
        };

#if defined(SD_CUDA_VENDOR_HIP)
        struct SplitSwiGLUInput {
            const int32_t* gate;
            int32_t* up;
            const float* row_scales;
            const float* gate_scales;
            const float* up_scales;

            __device__ float load(int64_t row, int64_t col, int64_t width) const {
                const int64_t index = row * width + col;
                const float scale   = row_scales[row];
                const float g       = __fmul_rn(__fmul_rn(float(gate[index]), scale), gate_scales[col]);
                const float u       = __fmul_rn(__fmul_rn(float(up[index]), scale), up_scales[col]);
                const float silu    = __fdiv_rn(g, __fadd_rn(1.0f, __ocml_exp_f32(-g)));
                return __fmul_rn(silu, u);
            }

            __device__ void store(int64_t index, float value) const {
                // Reuse the up accumulator after the block has read its entire tile.
                up[index] = __float_as_int(value);
            }
        };
#endif

        static __global__ void reduce_convrot_row_amax_i8_cuda(
            const float* partial_max,
            float* scales,
            int64_t groups,
            int64_t rows) {
            const int64_t row = blockIdx.x;
            const int tid     = threadIdx.x;
            if (row >= rows) {
                return;
            }

            __shared__ float maxima[256];
            float value = 0.0f;
            for (int64_t group = tid; group < groups; group += blockDim.x) {
                value = fmaxf(value, partial_max[row * groups + group]);
            }
            maxima[tid] = value;
            __syncthreads();
            for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
                }
                __syncthreads();
            }
            if (tid == 0) {
                scales[row] = maxima[0] / 127.0f;
            }
        }

        template <bool pre_rotated = false>
        static __global__ void convrot_group_quantize_i8_cuda(
            const float* src,
            int8_t* dst,
            const float* scales,
            int64_t k,
            int64_t groups,
            int64_t total_groups,
            int64_t dst_stride) {
            const int64_t index = blockIdx.x;
            const int tid       = threadIdx.x;
            if (index >= total_groups) {
                return;
            }

            __shared__ float values[256];
            const int64_t row   = index / groups;
            const int64_t group = index - row * groups;
            const float* input  = src + row * k + group * 256;
            int8_t* output      = dst + row * dst_stride + group * 256;
            if constexpr (!pre_rotated) {
#pragma unroll
                for (int i = tid; i < 256; i += 64)
                    values[i] = input[i] * (1.0f / 16.0f);
                __syncthreads();

#pragma unroll
                for (int stride = 1; stride < 256; stride *= 4) {
                    const int base = (tid / stride) * 4 * stride + tid % stride;
                    const int i0   = base;
                    const int i1   = i0 + stride;
                    const int i2   = i1 + stride;
                    const int i3   = i2 + stride;
                    const float a  = values[i0];
                    const float b  = values[i1];
                    const float c  = values[i2];
                    const float d  = values[i3];
                    values[i0]     = a + b + c - d;
                    values[i1]     = a + b - c + d;
                    values[i2]     = a - b + c + d;
                    values[i3]     = -a + b + c + d;
                    __syncthreads();
                }
            }

            const float row_scale = scales[row];
            const float inv_scale = row_scale == 0.0f ? 0.0f : 1.0f / row_scale;
            const int indices[4]  = {tid, tid + 64, tid + 128, tid + 192};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float rotated;
                if constexpr (pre_rotated) {
                    rotated = __int_as_float(reinterpret_cast<const int32_t*>(input)[indices[i]]);
                } else {
                    rotated = values[indices[i]];
                }
                int value          = row_scale == 0.0f ? 0 : __float2int_rn(rotated * inv_scale);
                value              = max(-127, min(127, value));
                output[indices[i]] = (int8_t)value;
            }
            if (group == 0 && tid == 0 && dst_stride != k) {
                *((float*)(dst + row * dst_stride + k)) = row_scale;
            }
        }

        static __global__ void dequantize_i32_rows_cuda(
            const int32_t* src,
            const float* scales,
            const float* weight_scales,
            const float* bias,
            float* dst,
            int64_t n,
            int64_t rows) {
            const int64_t output = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            const int64_t row    = blockIdx.y + int64_t(blockIdx.z) * 65535;
            if (output < n && row < rows) {
                const int64_t index          = row * n + output;
                const float activation_scale = scales[row];
                float value                  = (float)src[index] * activation_scale;
                if (weight_scales != nullptr) {
                    value *= weight_scales[output];
                }
                if (bias != nullptr) {
                    value += bias[output];
                }
                dst[index] = value;
            }
        }

        static __global__ void dequantize_i32_rows_vec4_cuda(
            const int4* src,
            const float* scales,
            const float4* weight_scales,
            const float4* bias,
            float4* dst,
            int64_t n4,
            int64_t rows) {
            const int64_t output = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
            const int64_t row    = blockIdx.y + int64_t(blockIdx.z) * 65535;
            if (output >= n4 || row >= rows) {
                return;
            }
            const int64_t index = row * n4 + output;
            const int4 v        = src[index];
            const float scale   = scales[row];
            float4 value        = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
            if (weight_scales != nullptr) {
                const float4 w = weight_scales[output];
                value.x *= w.x;
                value.y *= w.y;
                value.z *= w.z;
                value.w *= w.w;
            }
            if (bias != nullptr) {
                const float4 b = bias[output];
                value.x += b.x;
                value.y += b.y;
                value.z += b.z;
                value.w += b.w;
            }
            dst[index] = value;
        }

#if defined(SD_CUDA_VENDOR_HIP)
        static __device__ __forceinline__ float dequantize_gated_residual(int32_t accum, float row_scale, float weight_scale, float output_scale, float gate, float residual) {
            // Keep the separate dequantize, scale and gate rounding points under HIP fast math.
#pragma clang fp reassociate(off)
            const float value = float(accum) * row_scale * weight_scale * output_scale;
            return __fadd_rn(__fmul_rn(value, gate), residual);
        }

        static __global__ void dequantize_gated_residual_vec4(
            const int4* accum,
            const float* scales,
            const float4* weight_scales,
            float output_scale,
            const float4* gates,
            const float4* residual,
            float4* dst,
            int64_t n4,
            int64_t rows) {
            const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            const int64_t row = blockIdx.y + int64_t(blockIdx.z) * 65535;
            if (col >= n4 || row >= rows)
                return;

            const int64_t index = row * n4 + col;
            const int4 a        = accum[index];
            const float scale   = scales[row];
            const float4 w      = weight_scales[col];
            const float4 g      = gates[col];
            const float4 r      = residual[index];
            dst[index]          = make_float4(dequantize_gated_residual(a.x, scale, w.x, output_scale, g.x, r.x),
                                              dequantize_gated_residual(a.y, scale, w.y, output_scale, g.y, r.y),
                                              dequantize_gated_residual(a.z, scale, w.z, output_scale, g.z, r.z),
                                              dequantize_gated_residual(a.w, scale, w.w, output_scale, g.w, r.w));
        }
#endif

        static __global__ void mul_mat_i8_dot(const int* weights, const int* activations, int* output, int64_t words, int64_t n, int64_t rows) {
            constexpr int tile  = 32;
            constexpr int slice = 8;
            __shared__ int w_tile[tile][slice];
            __shared__ int x_tile[tile][slice];
            const int lx = threadIdx.x, ly = threadIdx.y;
            const int lane     = ly * 16 + lx;
            const int load_row = lane / slice, load_word = lane % slice;
            for (int64_t row = int64_t(blockIdx.y) * tile; row < rows; row += int64_t(gridDim.y) * tile) {
                for (int64_t col = int64_t(blockIdx.x) * tile; col < n; col += int64_t(gridDim.x) * tile) {
                    int sum[2][2] = {};
                    for (int64_t k = 0; k < words; k += slice) {
                        const int64_t word          = k + load_word;
                        w_tile[load_row][load_word] = col + load_row < n && word < words ? weights[(col + load_row) * words + word] : 0;
                        x_tile[load_row][load_word] = row + load_row < rows && word < words ? activations[(row + load_row) * words + word] : 0;
                        __syncthreads();
#pragma unroll
                        for (int i = 0; i < slice; ++i) {
                            sum[0][0] = cuda_dot_i8x4(w_tile[lx][i], x_tile[ly][i], sum[0][0]);
                            sum[0][1] = cuda_dot_i8x4(w_tile[lx + 16][i], x_tile[ly][i], sum[0][1]);
                            sum[1][0] = cuda_dot_i8x4(w_tile[lx][i], x_tile[ly + 16][i], sum[1][0]);
                            sum[1][1] = cuda_dot_i8x4(w_tile[lx + 16][i], x_tile[ly + 16][i], sum[1][1]);
                        }
                        __syncthreads();
                    }
                    for (int j = 0; j < 2; ++j) {
                        const int64_t r = row + ly + 16 * j;
                        for (int i = 0; i < 2; ++i) {
                            const int64_t c = col + lx + 16 * i;
                            if (r < rows && c < n)
                                output[r * n + c] = sum[j][i];
                        }
                    }
                }
            }
        }

        static bool run_i8_dot(CUDAStream stream, const void* weight, const int8_t* input, int32_t* output, int64_t k, int64_t n, int64_t rows) {
            const dim3 grid(unsigned(std::min<int64_t>((n + 31) / 32, 65535)), unsigned(std::min<int64_t>((rows + 31) / 32, 65535)));
            mul_mat_i8_dot<<<grid, dim3(16, 16), 0, stream>>>(static_cast<const int*>(weight),
                                                              reinterpret_cast<const int*>(input), output, k / 4, n, rows);
            return cuda_last_error() == cuda_success;
        }

#if !defined(SD_CUDA_VENDOR_MUSA)
        static void* i8_blas_handle(ggml_backend_t backend) {
            auto reg   = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
            auto query = reinterpret_cast<ggml_ext_gpu_blas_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_gpu_blas_v1"));
            return query ? query(backend) : nullptr;
        }

        static bool run_i8_blas(const ggml_ext_gpu_context& context, void* handle, const void* weight, const int8_t* input, int32_t* output, int64_t k, int64_t n, int64_t rows, int64_t padded) {
            if (!handle)
                return false;
            auto stream = static_cast<CUDAStream>(context.stream);
#if defined(SD_CUDA_VENDOR_HIP)
            const HipI8Gemm gemm{int(n), int(padded), int(k), weight, input, output, static_cast<hipblasHandle_t>(handle), stream};
#ifdef SD_HIP_I8_LT
            const auto lt_status = hip_i8_gemm_lt(context.device, gemm);
            if (!hip_i8_gemm_unsupported(lt_status))
                return lt_status == HIPBLAS_STATUS_SUCCESS && cuda_last_error() == cuda_success;
            const auto lt_error = cuda_last_error();
            if (lt_error != cuda_success && lt_error != hipErrorNotSupported)
                return false;
#endif
            const auto status                  = gemm.run_hipblas();
            const bool success                 = status == HIPBLAS_STATUS_SUCCESS;
            const bool unsupported             = hip_i8_gemm_unsupported(status);
            constexpr auto runtime_unsupported = hipErrorNotSupported;
#else
            const int32_t alpha = 1, beta = 0;
            const auto status                  = cublasGemmEx(static_cast<cublasHandle_t>(handle), CUBLAS_OP_T, CUBLAS_OP_N,
                                                              int(n), int(padded), int(k), &alpha,
                                                              weight, CUDA_R_8I, int(k), input, CUDA_R_8I, int(k),
                                                              &beta, output, CUDA_R_32I, int(n), CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            const bool success                 = status == CUBLAS_STATUS_SUCCESS;
            const bool unsupported             = status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH;
            constexpr auto runtime_unsupported = cudaErrorNotSupported;
#endif
            const auto error = cuda_last_error();
            if (success)
                return error == cuda_success;
            return unsupported && (error == cuda_success || error == runtime_unsupported) &&
                   run_i8_dot(stream, weight, input, output, k, n, rows);
        }
#endif

        static __global__ void decode_w4a8(const uint8_t* packed, const float* codebook, const uint8_t* scales, int8_t* decoded, int64_t groups) {
            const int64_t stride = int64_t(blockDim.x) * gridDim.x;
            for (int64_t g = int64_t(blockDim.x) * blockIdx.x + threadIdx.x; g < groups; g += stride) {
                const uint8_t bits = scales[g];
                const int exponent = (bits >> 3) & 15, mantissa = bits & 7;
                const float magnitude = exponent == 0 ? float(mantissa) * (1.f / 512.f)
                                                      : __int_as_float(((exponent + 120) << 23) | (mantissa << 20));
                const float relative  = bits & 128 ? -magnitude : magnitude;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint8_t byte = packed[g * 8 + i];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float value           = codebook[(byte >> (4 * j)) & 15] * relative;
                        const bool invalid          = (bits & 127) == 127 || (__float_as_uint(value) & 0x7fffffff) > 0x7f800000;
                        decoded[g * 16 + 2 * i + j] = invalid ? 0 : int8_t(__float2int_rn(fminf(127.f, fmaxf(-127.f, value))));
                    }
                }
            }
        }

        static CUDAError decode_w4a8_weights(const SDI8Operation& op, int8_t* decoded, int64_t first, int64_t cols, CUDAStream stream) {
            const int64_t groups_per_col = op.k() / 16;
            const int64_t groups         = cols * groups_per_col;
            const auto blocks            = unsigned(std::min<int64_t>((groups + 127) / 128, 65535));
            decode_w4a8<<<blocks, 128, 0, stream>>>(
                static_cast<const uint8_t*>(op.weight->data) + first * (op.k() / 2),
                static_cast<const float*>(op.codebook->data),
                static_cast<const uint8_t*>(op.relative_scale->data) + first * groups_per_col, decoded, groups);
            return cuda_last_error();
        }

        // Signed-nibble W4A4 weights decode exactly like the int8 model's
        // weight bytes; the column scale stays separate, as for W4A8.
        static __global__ void decode_w4a4(const uint32_t* __restrict__ packed, uint64_t* __restrict__ decoded, int64_t quads) {
            const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= quads) {
                return;
            }
            auto pair = [](uint32_t byte) {
                const uint32_t lo = byte & 15, hi = (byte >> 4) & 15;
                return uint64_t(uint8_t(int((lo ^ 8) - 8))) | (uint64_t(uint8_t(int((hi ^ 8) - 8))) << 8);
            };
            const uint32_t b = packed[i];
            decoded[i]       = pair(b) | (pair(b >> 8) << 16) | (pair(b >> 16) << 32) | (pair(b >> 24) << 48);
        }

        static CUDAError decode_w4a4_weights(const SDI8Operation& op, int8_t* decoded, CUDAStream stream) {
            const int64_t quads = op.k() * op.weight->ne[1] / 8;
            decode_w4a4<<<unsigned((quads + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint32_t*>(op.weight->data), reinterpret_cast<uint64_t*>(decoded), quads);
            return cuda_last_error();
        }

        static bool supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
            SDI8Operation op;
            if (!sd_ggml_i8_describe(node, &op) || !aligned(node))
                return false;
            const int64_t k = op.k(), n = op.weight->ne[1], rows = ggml_nrows(node);
            if (k > INT_MAX || n > INT_MAX || rows > INT_MAX - 3 || k % 4 || (op.input->type == GGML_TYPE_F32 && op.group_size && (op.group_size != 256 || rows > INT_MAX / (k / 256))))
                return false;
            for (auto* input : node->src)
                if (!aligned(input))
                    return false;
            return cuda_device_info(device).device >= 0;
        }
        template <bool Quantize>
        static __global__ void convrot_h64(const float* src, int8_t* dst, float* partial, const float* scales, int64_t k) {
            const int64_t group = blockIdx.x, groups = k / 64, row = group / groups;
            const int tid = threadIdx.x;
            __shared__ float values[64];
            __shared__ float maxima[16];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                values[tid + j * 16] = src[group * 64 + tid + j * 16] * (1.f / 8.f);
            __syncthreads();
#pragma unroll
            for (int stride = 1; stride < 64; stride *= 4) {
                const int i   = (tid / stride) * 4 * stride + tid % stride;
                const float a = values[i], b = values[i + stride], c = values[i + 2 * stride], d = values[i + 3 * stride];
                values[i]              = convrot_h4_cuda(a, b, c, d, 0);
                values[i + stride]     = convrot_h4_cuda(a, b, c, d, 1);
                values[i + 2 * stride] = convrot_h4_cuda(a, b, c, d, 2);
                values[i + 3 * stride] = convrot_h4_cuda(a, b, c, d, 3);
                __syncthreads();
            }
            if constexpr (Quantize) {
                const float inverse = scales[row] == 0.f ? 0.f : 1.f / scales[row];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int value                = __float2int_rn(values[tid + j * 16] * inverse);
                    dst[group * 64 + tid + j * 16] = int8_t(max(-127, min(127, value)));
                }
            } else {
                float amax = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    amax = fmaxf(amax, fabsf(values[tid + j * 16]));
                maxima[tid] = amax;
                __syncthreads();
                for (int stride = 8; stride; stride >>= 1) {
                    if (tid < stride)
                        maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
                    __syncthreads();
                }
                if (!tid)
                    partial[group] = maxima[0];
            }
        }
        static bool convrot_supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
            int group;
            if (!sd_ggml_convrot_describe(node, &group) || (group != 1 && group != 64 && group != sd_convrot::rotation_group) || !aligned(node) || !aligned(node->src[0]))
                return false;
            const int64_t k = node->ne[0], rows = ggml_nrows(node->src[0]);
            return k <= INT_MAX && rows <= INT_MAX && (group == 1 || rows <= INT_MAX / (k / group)) && cuda_device_info(device).device >= 0;
        }
        enum Kind { MAT,
                    QUANTIZE,
                    GATED,
                    GATED_RESIDUAL,
                    GELU_QUANTIZE,
                    SWIGLU_QUANTIZE,
                    CONCAT };
        static bool fusion_disabled() {
            static const bool disabled = [] { const char* v = std::getenv("GGML_CUDA_DISABLE_FUSION"); return v && std::atoi(v) != 0; }();
            return disabled;
        }
#ifdef SD_CUDA_I8_CUTLASS
        // Keep the rotated groups live until the row scale is known.
        constexpr int gelu_groups_per_warp = 4;
        static __global__ __launch_bounds__(sd_convrot::reduction_threads) void gelu_quantize_registers(
            const float* src,
            int8_t* dst,
            float* scales,
            int width) {
            using sd_convrot::convrot_h4_cuda;
            using sd_convrot::logical_warp;
            using sd_convrot::rotation_group;
            // The first and last H4 stages are local to a lane. Only the two
            // middle stages exchange values, each within a 16-lane group.
            constexpr int radix       = 4;
            constexpr int group_lanes = radix * radix;
            constexpr int stride      = group_lanes * radix;
            constexpr int batches     = gelu_groups_per_warp * group_lanes / logical_warp;
            static_assert(stride * radix == rotation_group && logical_warp % group_lanes == 0);
            static_assert(batches * logical_warp == gelu_groups_per_warp * group_lanes);
            const int lane    = threadIdx.x % logical_warp;
            const int local   = lane % group_lanes;
            const int warp    = threadIdx.x / logical_warp;
            const int warps   = blockDim.x / logical_warp;
            const int64_t row = int64_t(blockIdx.x) * width;
            float values[batches][radix][radix];
            float peak = 0.f;
#pragma unroll
            for (int g = 0; g < batches; ++g) {
                const int base = (threadIdx.x + g * blockDim.x) / group_lanes * rotation_group + local * radix;
                auto& data     = values[g];
#pragma unroll
                for (int j = 0; j < radix; ++j) {
                    // Even an inactive group must participate in the full-mask shuffles.
                    const float4 v = base < width ? *reinterpret_cast<const float4*>(src + row + base + j * stride) : float4{};
                    const float a  = sd_convrot::gelu_tanh(v.x) * sd_convrot::h256_scale;
                    const float b  = sd_convrot::gelu_tanh(v.y) * sd_convrot::h256_scale;
                    const float c  = sd_convrot::gelu_tanh(v.z) * sd_convrot::h256_scale;
                    const float d  = sd_convrot::gelu_tanh(v.w) * sd_convrot::h256_scale;
#pragma unroll
                    for (int i = 0; i < radix; ++i)
                        data[j][i] = convrot_h4_cuda(a, b, c, d, i);
                }
#pragma unroll
                for (int step = 1; step < group_lanes; step *= radix) {
                    const int first = local & ~((radix - 1) * step);
#pragma unroll
                    for (int j = 0; j < radix; ++j) {
#pragma unroll
                        for (int i = 0; i < radix; ++i) {
                            const float v = data[j][i];
                            const float a = cuda_shuffle(v, first, group_lanes);
                            const float b = cuda_shuffle(v, first + step, group_lanes);
                            const float c = cuda_shuffle(v, first + 2 * step, group_lanes);
                            const float d = cuda_shuffle(v, first + 3 * step, group_lanes);
                            data[j][i]    = convrot_h4_cuda(a, b, c, d, (local / step) % radix);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < radix; ++i) {
                    const float a = data[0][i], b = data[1][i], c = data[2][i], d = data[3][i];
#pragma unroll
                    for (int j = 0; j < radix; ++j) {
                        data[j][i] = convrot_h4_cuda(a, b, c, d, j);
                        peak       = fmaxf(peak, fabsf(data[j][i]));
                    }
                }
            }
            __shared__ float maxima[logical_warp];
            peak = sd_convrot::warp_reduce_max<logical_warp>(peak);
            if (lane == 0)
                maxima[warp] = peak;
            __syncthreads();
            const float scale = sd_convrot::warp_reduce_max<logical_warp>(lane < warps ? maxima[lane] : 0.f) / 127.f;
            if (threadIdx.x == 0)
                scales[blockIdx.x] = scale;
            const float inverse = scale == 0.f ? 0.f : 1.f / scale;
#pragma unroll
            for (int g = 0; g < batches; ++g) {
                const int base = (threadIdx.x + g * blockDim.x) / group_lanes * rotation_group + local * radix;
                if (base >= width)
                    continue;
#pragma unroll
                for (int j = 0; j < radix; ++j) {
                    uint32_t packed = 0;
#pragma unroll
                    for (int i = 0; i < radix; ++i) {
                        const int value = scale == 0.f ? 0 : __float2int_rn(values[g][j][i] * inverse);
                        packed |= uint32_t(uint8_t(max(-127, min(127, value)))) << (8 * i);
                    }
                    *reinterpret_cast<uint32_t*>(dst + row + base + j * stride) = packed;
                }
            }
        }

        struct GeluChunks {
            SDI8CudaGemmPlan* full                   = nullptr;
            SDI8CudaGemmPlan* tail                   = nullptr;
            int64_t rows                             = 0;
            size_t workspace                         = 0;
            int register_threads                     = 0;
            GeluChunks()                             = default;
            GeluChunks(const GeluChunks&)            = delete;
            GeluChunks& operator=(const GeluChunks&) = delete;

            ~GeluChunks() {
                sd_cuda_i8_gemm_free(full);
                sd_cuda_i8_gemm_free(tail);
            }
            bool prepare(ggml_backend_dev_t device, const ggml_tensor* mat, const SDI8Operation& op) {
                const auto info  = cuda_device_info(device);
                const auto n     = mat->ne[0];
                const auto total = ggml_nrows(mat);
                int cache        = 0;
                if (info.device < 0 || info.shared_memory < sd_convrot::reduction_bytes ||
                    cudaDeviceGetAttribute(&cache, cudaDevAttrL2CacheSize, info.device) != cudaSuccess || cache <= 0 ||
                    ggml_nbytes(op.weight) > size_t(cache))
                    return false;
                const int groups  = int(n / sd_convrot::rotation_group);
                const int threads = (groups + gelu_groups_per_warp - 1) / gelu_groups_per_warp * sd_convrot::logical_warp;
                if (threads <= sd_convrot::reduction_threads)
                    register_threads = threads;
                else if (size_t(n) * sizeof(float) + sd_convrot::reduction_bytes > info.shared_memory)
                    return false;
                // Keep the F32 intermediate within L2 and at most half its
                // original size. Power-of-two chunks preserve GEMM tile alignment.
                const int64_t capacity = cache / (sizeof(float) * n);
                rows                   = 1;
                while (rows <= capacity / 2)
                    rows *= 2;
                if (total < 2 * rows || rows % (alignof(float4) / sizeof(float)))
                    return false;
                if (register_threads)
                    rows = sd_cuda_i8_gemm_chunk_rows(device, total, n, rows);
                full = sd_cuda_i8_gemm_prepare(device, rows, n, op.k(), SDI8GemmActivation::None, &workspace);
                if (!full)
                    return false;
                if (total % rows) {
                    size_t bytes = 0;
                    tail         = sd_cuda_i8_gemm_prepare(device, total % rows, n, op.k(), SDI8GemmActivation::None, &bytes);
                    if (!tail)
                        return false;
                    workspace = std::max(workspace, bytes);
                }
                return true;
            }
        };

        static int64_t decoded_chunk_cols(int64_t k) {
            constexpr int64_t decoded_bytes = 16 * 1024 * 1024;
            constexpr int64_t alignment     = 256;
            return std::max(alignment, decoded_bytes / k / alignment * alignment);
        }

        static bool cutlass_compatible(const SDI8Operation& op, const ggml_tensor* dst) {
            constexpr int max_product = INT8_MIN * INT8_MIN;
            return op.weight_scale && op.k() <= INT_MAX / max_product && aligned(op.bias, 16) &&
                   aligned(op.weight, 16) && aligned(op.weight_scale, 16) && aligned(dst, 16) &&
                   (op.input->type == GGML_TYPE_F32 || (aligned(op.input, 16) && aligned(op.input_scale, 16)));
        }
#endif
        static const ggml_tensor* residual_input(const ggml_tensor* mul, const ggml_tensor* add) {
            return add->src[0] == mul ? add->src[1] : add->src[1] == mul ? add->src[0]
                                                                         : nullptr;
        }

#if defined(SD_CUDA_VENDOR_HIP)
        static bool match_gated_residual(const ggml_tensor* mat, const ggml_tensor* mul, const ggml_tensor* add, const SDI8Operation& op) {
            if (mat->ne[0] % 4 || mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD || !aligned(op.weight_scale, 16))
                return false;
            const auto* projected = mul->src[0];
            if (projected != mat && (projected->op != GGML_OP_SCALE || projected->src[0] != mat || projected->op_params[1] != 0 || projected->view_src))
                return false;
            const auto* gate     = mul->src[1];
            const auto* residual = residual_input(mul, add);
            if (!gate || gate == mat || gate == projected || gate->ne[0] != mat->ne[0] || ggml_nelements(gate) != mat->ne[0] ||
                !residual || residual == mat || residual == projected || residual == mul)
                return false;
            for (const auto* tensor : {mat, projected, mul, add, gate, residual}) {
                if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor) || !aligned(tensor, 16) ||
                    (tensor != gate && !ggml_are_same_shape(mat, tensor)))
                    return false;
            }
            return true;
        }

        static void optimize_gated_residual(ggml_backend_dev_t device, ggml_cgraph* graph, void*) {
            if (fusion_disabled())
                return;
            const int total = ggml_graph_n_nodes(graph);
            for (int i = 2; i + 1 < total; ++i) {
                const auto* mul = ggml_graph_node(graph, i);
                if (mul->op != GGML_OP_MUL)
                    continue;
                const auto* projected = mul->src[0];
                const auto* mat       = projected->op == GGML_OP_SCALE ? projected->src[0] : projected;
                const auto* add       = ggml_graph_node(graph, i + 1);
                SDI8Operation op;
                if (!sd_ggml_i8_describe(mat, &op) || !op.weight_scale || op.bias ||
                    !match_gated_residual(mat, mul, add, op) || !supports(device, mat, nullptr))
                    continue;
                for (int j = i - 2; j >= 0 && j >= i - 32; --j) {
                    if (ggml_graph_node(graph, j) == mat) {
                        if (projected == mat || ggml_graph_node(graph, j + 1) == projected)
                            ggml_ext_graph_delay(graph, j, projected == mat ? 1 : 2, i);
                        break;
                    }
                }
            }
        }
#endif

        static int match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (fusion_disabled() || first + 1 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* mat = ggml_graph_node(g, first);
            SDI8Operation op;
            if (!supports(device, mat, nullptr) || !sd_ggml_i8_describe(mat, &op) || !op.weight_scale)
                return 0;
#ifndef SD_CUDA_I8_CUTLASS
            if (op.bias)
                return 0;
#else
            if (op.codebook && mat->ne[0] > decoded_chunk_cols(op.k()))
                return 0;
#endif
            const auto* next = ggml_graph_node(g, first + 1);
#ifdef SD_CUDA_I8_CUTLASS
            if (next->op == GGML_OP_UNARY && ggml_get_unary_op(next) == GGML_UNARY_OP_GELU && next->src[0] == mat &&
                first + 2 < ggml_graph_n_nodes(g) && op.packed && !op.codebook && !op.w4a4 && !op.bias) {
                const auto* quant = ggml_graph_node(g, first + 2);
                int group;
                GeluChunks chunks;
                if (quant->src[0] == next && sd_ggml_convrot_describe(quant, &group) && group == sd_convrot::rotation_group &&
                    ggml_are_same_shape(mat, next) && !quant->data && !quant->buffer && !quant->view_src && cutlass_compatible(op, quant) &&
                    blas_supported(device, cuda_device_info(device), mat->ne[0]) && chunks.prepare(device, mat, op))
                    return 3;
            }
#endif
#if defined(SD_CUDA_VENDOR_HIP)
            const int mul = first + (next->op == GGML_OP_SCALE ? 2 : 1);
            if (mul + 1 < ggml_graph_n_nodes(g) && ggml_graph_node(g, mul)->src[0] == ggml_graph_node(g, mul - 1) &&
                match_gated_residual(mat, ggml_graph_node(g, mul), ggml_graph_node(g, mul + 1), op))
                return mul - first + 2;
#endif
            if (!op.bias && next->op == GGML_OP_CONCAT && next->src[1] == mat && next->src[0] != mat && next->op_params[0] == 1 &&
                next->type == GGML_TYPE_F32 && mat->ne[2] == 1 && mat->ne[3] == 1 &&
                next->ne[2] == 1 && next->ne[3] == 1 && ggml_is_contiguous(next) && ggml_is_contiguous(next->src[0]))
                return 2;
            if (next->op != GGML_OP_GLU ||
                next->src[0] != mat || next->src[1] || next->type != GGML_TYPE_F32 || !ggml_is_contiguous(next) ||
                ggml_nelements(next) > int64_t(INT_MAX) * 256)
                return 0;
            const auto activation = ggml_get_glu_op(next);
            const bool situ       = activation == GGML_GLU_OP_SITU && next->op_params[1] != 0;
            if (!situ && (activation != GGML_GLU_OP_SWIGLU || next->op_params[1] != 0))
                return 0;
#ifdef SD_CUDA_I8_CUTLASS
            if (op.bias || situ) {
                if (op.bias && (situ || op.codebook || !blas_supported(device, cuda_device_info(device), mat->ne[0])))
                    return 0;
                if ((situ && (next->data || next->buffer)) || next->view_src || !cutlass_compatible(op, next))
                    return 0;
                size_t workspace = 0;
                const auto kind  = situ ? SDI8GemmActivation::Situ : SDI8GemmActivation::SwigluBias;
                auto* gemm       = sd_cuda_i8_gemm_prepare(device, ggml_nrows(mat), mat->ne[0], op.k(), kind, &workspace);
                if (!gemm)
                    return 0;
                sd_cuda_i8_gemm_free(gemm);
                return 2;
            }
#elif !defined(SD_CUDA_VENDOR_HIP)
            if (situ)
                return 0;
#endif
            if (first + 2 < ggml_graph_n_nodes(g)) {
                const auto* quant = ggml_graph_node(g, first + 2);
                int group;
                if (quant->src[0] == next && sd_ggml_convrot_describe(quant, &group) && group == sd_convrot::rotation_group && convrot_supports(device, quant, nullptr) &&
                    size_t(next->ne[0]) * sizeof(float) + sd_convrot::reduction_bytes <= cuda_device_info(device).shared_memory) {
#ifdef SD_CUDA_I8_CUTLASS
                    if (!next->data && !next->buffer && !next->view_src && cutlass_compatible(op, next)) {
                        size_t workspace          = 0;
                        auto* gemm                = sd_cuda_i8_gemm_prepare(device, ggml_nrows(mat), mat->ne[0], op.k(), SDI8GemmActivation::Swiglu, &workspace);
                        const bool fused_epilogue = gemm != nullptr;
                        sd_cuda_i8_gemm_free(gemm);
                        // ConvRot is a separate launch either way. Keep its input in the
                        // tensor arena so other operations can reuse this large allocation.
                        if (fused_epilogue)
                            return 2;
                    }
#endif
                    return 3;
                }
            }
            return situ ? 0 : 2;
        }
        struct Plan {
            ggml_ext_gpu_device_info device;
            Kind kind;
            int group;
            int64_t k, n, rows, padded;
            size_t quant, scales, decoded_weight, accum, partial, output, gemm_offset;
            SDI8CudaGemmPlan* gemm = nullptr;
#ifdef SD_CUDA_I8_CUTLASS
            SDI8CudaGemmPlan* tail_gemm = nullptr;
            GeluChunks gelu;
#endif
            int64_t chunk_cols    = 0;
            bool use_blas         = false;
            bool fused_activation = false;
            bool situ             = false;
        };
#ifdef SD_CUDA_I8_CUTLASS
        static void prepare_decoded_chunks(ggml_backend_dev_t device, Plan& p, size_t& workspace) {
            const int64_t cols = decoded_chunk_cols(p.k);
            if (p.n <= cols || p.n % 128)
                return;
            size_t chunk_bytes = 0, tail_bytes = 0;
            auto* gemm = sd_cuda_i8_gemm_prepare_strided(device, p.rows, cols, p.k, p.n, &chunk_bytes);
            if (!gemm)
                return;
            const int64_t tail_cols = p.n % cols;
            if (tail_cols) {
                p.tail_gemm = sd_cuda_i8_gemm_prepare_strided(device, p.rows, tail_cols, p.k, p.n, &tail_bytes);
                if (!p.tail_gemm) {
                    sd_cuda_i8_gemm_free(gemm);
                    return;
                }
            }
            p.gemm       = gemm;
            p.chunk_cols = cols;
            workspace    = std::max(chunk_bytes, tail_bytes);
        }
#endif
        static size_t reserve(size_t& total, size_t bytes) {
            const size_t offset = total;
            total += (bytes + 255) / 256 * 256;
            return offset;
        }
        static ggml_status prepare_impl(ggml_backend_t backend, ggml_tensor* const* nodes, int count, void** state, size_t* workspace, void*, const SDI8Operation* w4op) {
            const auto* dst  = nodes[count - 1];
            SDI8Operation op = {};
            const bool mat   = w4op ? true : sd_ggml_i8_describe(nodes[0], &op);
            if (w4op)
                op = *w4op;
            auto* p     = new Plan{};
            *state      = p;
            auto device = ggml_backend_get_device(backend);
            p->device   = cuda_device_info(device);
            if (!mat)
                p->kind = QUANTIZE;
            else if (count >= 3 && dst->op == GGML_OP_ADD)
                p->kind = GATED_RESIDUAL;
            else if (count == 3)
                p->kind = nodes[1]->op == GGML_OP_UNARY ? GELU_QUANTIZE : SWIGLU_QUANTIZE;
            else
                p->kind = count == 1 ? MAT : dst->op == GGML_OP_CONCAT ? CONCAT
                                                                       : GATED;
            p->situ   = (p->kind == GATED || p->kind == SWIGLU_QUANTIZE) && ggml_get_glu_op(nodes[1]) == GGML_GLU_OP_SITU;
            p->k      = mat ? op.k() : dst->ne[0];
            p->n      = mat ? nodes[0]->ne[0] : 0;
            p->rows   = mat ? ggml_nrows(nodes[0]) : ggml_nrows(dst->src[0]);
            p->padded = sd_convrot::padded_rows(p->rows);
            p->group  = mat ? op.group_size : 0;
            if (!mat)
                sd_ggml_convrot_describe(dst, &p->group);
            size_t total = 0;
#ifdef SD_CUDA_I8_CUTLASS
            if (p->kind == GELU_QUANTIZE) {
                if (!p->gelu.prepare(device, nodes[0], op))
                    return GGML_STATUS_FAILED;
                p->gemm_offset = reserve(total, p->gelu.workspace);
                p->accum       = reserve(total, p->gelu.rows * p->n * sizeof(float));
                *workspace     = total;
                return GGML_STATUS_SUCCESS;
            }
#endif
            if (mat) {
                p->use_blas = blas_supported(device, p->device, p->n);
                p->quant    = reserve(total, op.input->type == GGML_TYPE_F32 || (!op.packed && p->rows != p->padded) ? size_t(p->k) * p->padded : 0);
                p->scales   = reserve(total, op.input->type == GGML_TYPE_F32 ? size_t(p->rows) * sizeof(float) : 0);
#ifdef SD_CUDA_I8_CUTLASS
                size_t gemm_bytes = 0;
                // Retain cuBLAS when I32 accumulation can overflow.
                if (p->use_blas && cutlass_compatible(op, dst) && (!op.bias || p->kind == MAT || (p->kind == GATED && !p->situ)) &&
                    (p->kind != CONCAT || ggml_nbytes(dst->src[0]) % 16 == 0)) {
                    if (op.codebook && p->kind == MAT)
                        prepare_decoded_chunks(device, *p, gemm_bytes);
                    if (p->kind == GATED || p->kind == SWIGLU_QUANTIZE) {
                        const auto activation = op.bias   ? SDI8GemmActivation::SwigluBias
                                                : p->situ ? SDI8GemmActivation::Situ
                                                          : SDI8GemmActivation::Swiglu;
                        p->gemm               = sd_cuda_i8_gemm_prepare(device, p->rows, p->n, p->k, activation, &gemm_bytes);
                        p->fused_activation   = p->gemm != nullptr;
                    }
                    if (!p->gemm)
                        p->gemm = sd_cuda_i8_gemm_prepare(device, p->rows, p->n, p->k, SDI8GemmActivation::None, &gemm_bytes);
                }
                p->gemm_offset = reserve(total, gemm_bytes);
#endif
                p->decoded_weight       = reserve(total, p->chunk_cols ? size_t(p->chunk_cols) * p->k : op.decoded_weight_bytes());
                const bool intermediate = !p->gemm || p->kind == SWIGLU_QUANTIZE || (p->kind == GATED && !p->fused_activation);
                p->accum                = reserve(total, intermediate ? size_t(p->fused_activation ? p->n / 2 : p->n) * p->padded * sizeof(float) : 0);
            }
            const bool large_rotation = (!mat || (op.input->type == GGML_TYPE_F32 && op.group_size == sd_convrot::rotation_group)) && size_t(p->k) * sizeof(float) + sd_convrot::reduction_bytes > p->device.shared_memory;
            p->partial                = reserve(total, p->group == 64 ? size_t(p->rows) * (p->k / 64) * sizeof(float) : large_rotation ? size_t(p->rows) * (p->k / 256) * sizeof(float)
                                                                                                                                       : 0);
            // Custom/concat outputs and packed GLU cannot reuse their input storage.
            const bool fresh_output = !dst->data && !dst->buffer && !dst->view_src &&
                                      (dst->op == GGML_OP_CUSTOM || dst->op == GGML_OP_CONCAT ||
                                       (dst->op == GGML_OP_GLU && !dst->src[1]));
            p->output               = fresh_output || (p->gemm && p->kind == SWIGLU_QUANTIZE) ? SIZE_MAX : reserve(total, ggml_nbytes(dst));
            *workspace              = total;
            return GGML_STATUS_SUCCESS;
        }
        static void destroy(void* state, void*) {
            auto* p = static_cast<Plan*>(state);
#ifdef SD_CUDA_I8_CUTLASS
            if (p) {
                sd_cuda_i8_gemm_free(p->gemm);
                sd_cuda_i8_gemm_free(p->tail_gemm);
            }
#endif
            delete p;
        }
        static bool overlaps(const ggml_tensor* a, const ggml_tensor* b) {
            if (!b)
                return false;
            const auto x = reinterpret_cast<uintptr_t>(a->data), y = reinterpret_cast<uintptr_t>(b->data);
            return x <= y ? y - x < ggml_nbytes(a) : x - y < ggml_nbytes(b);
        }
#if defined(SD_CUDA_I8_CUTLASS) || defined(SD_CUDA_VENDOR_HIP)
        static bool split_describe(ggml_backend_dev_t device, ggml_tensor* const* nodes, SDI8Operation& gate, SDI8Operation& up) {
            const auto* glu = nodes[2];
            if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0 ||
                !glu->src[0] || !glu->src[1] || glu->src[0] == glu->src[1] || glu->view_src ||
                glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !aligned(glu, 16) ||
                !((nodes[0] == glu->src[0] && nodes[1] == glu->src[1]) || (nodes[1] == glu->src[0] && nodes[0] == glu->src[1])))
                return false;
            for (const auto* mat : {glu->src[0], glu->src[1]})
                if (mat->view_src || !supports(device, mat, nullptr) || !ggml_are_same_shape(mat, glu))
                    return false;
            if (!sd_ggml_i8_describe(glu->src[0], &gate) || !sd_ggml_i8_describe(glu->src[1], &up) ||
                gate.codebook || up.codebook || gate.input != up.input || gate.input_scale != up.input_scale || gate.packed != up.packed ||
                gate.input->type != GGML_TYPE_I8 || gate.bias || up.bias || !gate.weight_scale || !up.weight_scale ||
                !ggml_are_same_shape(gate.weight, up.weight))
                return false;
            for (const auto* t : {gate.input, gate.input_scale, gate.weight, up.weight, gate.weight_scale, up.weight_scale})
                if (!aligned(t, 16))
                    return false;
            return true;
        }
#endif
#ifdef SD_CUDA_I8_CUTLASS
        static void split_optimize(ggml_backend_dev_t device, ggml_cgraph* graph, void*) {
            if (fusion_disabled())
                return;
            for (int i = 3; i < ggml_graph_n_nodes(graph); ++i) {
                auto* glu = ggml_graph_node(graph, i);
                if (glu->op != GGML_OP_GLU || !glu->src[1])
                    continue;
                auto* second = ggml_graph_node(graph, i - 1);
                if (second != glu->src[0] && second != glu->src[1])
                    continue;
                auto* first = second == glu->src[0] ? glu->src[1] : glu->src[0];
                if (ggml_graph_node(graph, i - 2) == first)
                    continue;
                ggml_tensor* nodes[] = {first, second, glu};
                SDI8Operation gate, up;
                if (!split_describe(device, nodes, gate, up))
                    continue;
                // Preparing the second weight can separate the two projections in the graph.
                for (int j = i - 3; j >= std::max(0, i - 32); --j) {
                    if (ggml_graph_node(graph, j) == first) {
                        ggml_ext_graph_delay(graph, j, 1, i - 1);
                        break;
                    }
                }
            }
        }

        static int split_match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (fusion_disabled() || first + 2 >= ggml_graph_n_nodes(g))
                return 0;
            ggml_tensor* nodes[] = {ggml_graph_node(g, first), ggml_graph_node(g, first + 1), ggml_graph_node(g, first + 2)};
            SDI8Operation gate, up;
            if (!split_describe(device, nodes, gate, up))
                return 0;
            size_t workspace     = 0;
            auto* gemm           = sd_cuda_i8_gemm_prepare_split(device, ggml_nrows(nodes[2]), nodes[2]->ne[0], gate.weight->ne[0], &workspace);
            const bool supported = gemm != nullptr;
            sd_cuda_i8_gemm_free(gemm);
            return supported ? 3 : 0;
        }
        struct SplitPlan {
            SDI8CudaGemmPlan* gemm = nullptr;
            size_t output          = SIZE_MAX;
            int device;
        };
        static ggml_status split_prepare(ggml_backend_t backend, ggml_tensor* const* nodes, int count, void** state, size_t* workspace, void*) {
            auto* p     = new SplitPlan;
            *state      = p;
            auto device = ggml_backend_get_device(backend);
            p->device   = cuda_device_info(device).device;
            SDI8Operation gate, up;
            if (count != 3 || !split_describe(device, nodes, gate, up))
                return GGML_STATUS_FAILED;
            auto* dst    = nodes[2];
            size_t bytes = 0;
            p->gemm      = sd_cuda_i8_gemm_prepare_split(device, ggml_nrows(dst), dst->ne[0], gate.weight->ne[0], &bytes);
            if (!p->gemm)
                return GGML_STATUS_FAILED;
            size_t total = (bytes + 255) / 256 * 256;
            if (dst->data || dst->buffer || dst->view_src)
                p->output = reserve(total, ggml_nbytes(dst));
            *workspace = total;
            return GGML_STATUS_SUCCESS;
        }
        static void split_destroy(void* state, void*) {
            auto* p = static_cast<SplitPlan*>(state);
            if (p)
                sd_cuda_i8_gemm_free(p->gemm);
            delete p;
        }
        static ggml_status split_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void* state, void*) {
            auto& p   = *static_cast<SplitPlan*>(state);
            auto* dst = nodes[2];
            SDI8Operation gate, up;
            if (!sd_ggml_i8_describe(dst->src[0], &gate) || !sd_ggml_i8_describe(dst->src[1], &up))
                return GGML_STATUS_FAILED;
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context) || context.device != p.device)
                return GGML_STATUS_FAILED;
            auto stream   = static_cast<CUDAStream>(context.stream);
            auto* scratch = static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace));
            bool alias    = false;
            for (const auto* t : {gate.input, gate.input_scale, gate.weight, up.weight, gate.weight_scale, up.weight_scale})
                alias |= overlaps(dst, t);
            if (alias && p.output == SIZE_MAX)
                return GGML_STATUS_FAILED;
            auto* output         = alias ? reinterpret_cast<float*>(scratch + p.output) : static_cast<float*>(dst->data);
            const auto* input    = static_cast<const int8_t*>(gate.input->data);
            const int64_t padded = sd_convrot::padded_rows(ggml_nrows(dst));
            const auto* scales   = gate.packed ? reinterpret_cast<const float*>(input + gate.weight->ne[0] * padded) : static_cast<const float*>(gate.input_scale->data);
            auto status          = sd_cuda_i8_gemm_execute_split(p.gemm, input, static_cast<const int8_t*>(gate.weight->data), static_cast<const int8_t*>(up.weight->data),
                                                                 scales, static_cast<const float*>(gate.weight_scale->data), static_cast<const float*>(up.weight_scale->data),
                                                                 output, scratch, stream);
            if (status != GGML_STATUS_SUCCESS || (alias && cuda_copy_async(dst->data, output, ggml_nbytes(dst), stream) != cuda_success))
                return GGML_STATUS_FAILED;
            return GGML_STATUS_SUCCESS;
        }
#endif
        static CUDAError convrot_launch(const Plan& p, CUDAStream stream, const ggml_tensor* input, int8_t* dst, float* scales, float* partial) {
            const auto* src = static_cast<const float*>(input->data);
            if (p.padded > p.rows) {
                auto error = cuda_memset_async(dst + p.k * p.rows, 0, size_t(p.k) * (p.padded - p.rows), stream);
                if (error != cuda_success)
                    return error;
            }
            const size_t shared = size_t(p.k) * sizeof(float);
            if (p.group == 1) {
                quantize_rowwise_i8_cuda<<<unsigned(p.rows), 256, 0, stream>>>(src, dst, scales, p.k, p.rows);
                return cuda_last_error();
            }
            if (p.group == 64) {
                const auto groups = p.k / 64;
                convrot_h64<false><<<unsigned(p.rows * groups), 16, 0, stream>>>(src, dst, partial, scales, p.k);
                reduce_convrot_row_amax_i8_cuda<<<unsigned(p.rows), 256, 0, stream>>>(partial, scales, groups, p.rows);
                convrot_h64<true><<<unsigned(p.rows * groups), 16, 0, stream>>>(src, dst, partial, scales, p.k);
                return cuda_last_error();
            }
            if (shared + sd_convrot::reduction_bytes <= p.device.shared_memory) {
                static std::mutex mutex;
                static std::unordered_map<int, bool> configured;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (!configured[p.device.device]) {
                        auto error = cuda_set_shared_memory(quantize_convrot, int(p.device.shared_memory - 128));
                        if (error != cuda_success)
                            return error;
                        configured[p.device.device] = true;
                    }
                }
                int threads = p.k <= 1024 ? 128 : p.k <= 8192 ? 256
                                                              : 1024;
#if defined(SD_CUDA_VENDOR_HIP)
                // Keep the fused SwiGLU epilogue's butterfly order when WMMA
                // materializes the activation but skips its packed projection.
                if (input->op == GGML_OP_GLU && ggml_get_glu_op(input) == GGML_GLU_OP_SWIGLU && !input->src[1] && !input->src[0]->data &&
                    ggml_ext_op_get(input->src[0]) == sd_ggml_i8_op()) {
                    sd_convrot::quantize<false, false, false, false, true><<<unsigned(p.rows), threads, shared, stream>>>(
                        src, dst, scales, p.k, p.rows, p.k, nullptr, p.k, p.k);
                    return cuda_last_error();
                }
#endif
                quantize_convrot<<<unsigned(p.rows), threads, shared, stream>>>(src, dst, scales, p.k, p.rows, p.k);
            } else {
                const int64_t groups = p.k / 256, total_groups = p.rows * groups;
                convrot_group_amax_i8_cuda<<<unsigned(total_groups), 64, 0, stream>>>(ConvrotInput{src}, partial, p.k, groups, total_groups);
                reduce_convrot_row_amax_i8_cuda<<<unsigned(p.rows), 256, 0, stream>>>(partial, scales, groups, p.rows);
                convrot_group_quantize_i8_cuda<><<<unsigned(total_groups), 64, 0, stream>>>(src, dst, scales, p.k, groups, total_groups, p.k);
            }
            return cuda_last_error();
        }
        template <bool Dequantize>
        static __global__ void gated_activation(const float* src, const float* xs, const float* ws, float* dst, int64_t n, int64_t rows, bool situ) {
            const int64_t i    = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
            const int64_t half = n / 2;
            if (i >= rows * half)
                return;
            const int64_t row = i / half, col = i % half;
            float gate, up;
            if constexpr (Dequantize) {
                gate = float(reinterpret_cast<const int32_t*>(src)[row * n + col]) * xs[row];
                up   = float(reinterpret_cast<const int32_t*>(src)[row * n + half + col]) * xs[row];
                gate *= ws[col];
                up *= ws[half + col];
            } else {
                gate = src[row * n + col];
                up   = src[row * n + half + col];
            }
            dst[i] = situ ? sd_convrot::situ(up, gate) : __fmul_rn(gate / (1.f + expf(-gate)), up);
        }
        template <bool Swiglu, bool Dequantize, bool Rotated, bool Situ = false>
        static CUDAError quantize_epilogue(const Plan& p, const float* src, const float* xs, const float* ws, int8_t* output, CUDAStream stream) {
            const int64_t hidden = p.n / 2;
            auto kernel          = sd_convrot::quantize<Swiglu, Dequantize, false, false, Rotated, float, false, false, false, Situ>;
            static std::mutex mutex;
            static std::unordered_map<int, bool> initialized;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!initialized[p.device.device]) {
                    auto error = cuda_set_shared_memory(kernel, int(p.device.shared_memory - 128));
                    if (error != cuda_success)
                        return error;
                    initialized[p.device.device] = true;
                }
            }
            if (p.padded > p.rows) {
                auto error = cuda_memset_async(output + hidden * p.rows, 0, size_t(hidden) * (p.padded - p.rows), stream);
                if (error != cuda_success)
                    return error;
            }
            int threads = Situ && hidden >= 8192 ? 512 : 256;
            if constexpr (Rotated && !Swiglu && !Dequantize) {
                threads = hidden <= 1024 ? 128 : hidden <= 8192 ? 256
                                                                : 1024;
            }
            const auto* gate  = Situ ? src + hidden : src;
            const auto* up    = Swiglu ? src + (Situ ? 0 : hidden) : nullptr;
            const auto stride = Swiglu ? p.n : hidden;
            kernel<<<unsigned(p.rows), threads, size_t(hidden) * sizeof(float), stream>>>(
                gate, output, reinterpret_cast<float*>(output + hidden * p.padded), hidden, p.rows, hidden,
                up, stride, stride, xs, ws, nullptr, 0.f, 1.f, 0.f, nullptr, nullptr, nullptr, 0);
            return cuda_last_error();
        }
        static ggml_status execute_impl(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void* state, void*, const SDI8Operation* w4op) {
            const auto& p = *static_cast<const Plan*>(state);
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context) || context.device != p.device.device)
                return GGML_STATUS_FAILED;
            auto stream      = static_cast<CUDAStream>(context.stream);
            auto* scratch    = execution->workspace ? static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace)) : nullptr;
            auto scratch_at  = [scratch](size_t offset) { return scratch ? scratch + offset : nullptr; };
            auto* dst        = nodes[count - 1];
            SDI8Operation op = {};
            const bool mat   = w4op ? true : sd_ggml_i8_describe(nodes[0], &op);
            if (w4op)
                op = *w4op;
            const auto* residual = p.kind == GATED_RESIDUAL ? residual_input(nodes[count - 2], dst) : nullptr;
#ifdef SD_CUDA_I8_CUTLASS
            if (p.kind == GELU_QUANTIZE) {
                if (overlaps(dst, op.input) || overlaps(dst, op.weight) || overlaps(dst, op.weight_scale))
                    return GGML_STATUS_FAILED;
                auto kernel = sd_convrot::quantize<false, false, false, false, true, float, false, false, false, false, true>;
                if (!p.gelu.register_threads &&
                    cuda_set_shared_memory(kernel, int(p.device.shared_memory - sd_convrot::reduction_bytes)) != cuda_success)
                    return GGML_STATUS_FAILED;
                const auto* input = static_cast<const int8_t*>(op.input->data);
                const auto* xs    = reinterpret_cast<const float*>(input + p.padded * p.k);
                auto* temp        = reinterpret_cast<float*>(scratch_at(p.accum));
                auto* output      = static_cast<int8_t*>(dst->data);
                auto* scales      = reinterpret_cast<float*>(output + p.padded * p.n);
                if (p.padded > p.rows && cuda_memset_async(output + p.n * p.rows, 0, p.n * (p.padded - p.rows), stream) != cuda_success)
                    return GGML_STATUS_FAILED;
                for (int64_t row = 0; row < p.rows; row += p.gelu.rows) {
                    const int64_t rows = std::min(p.rows - row, p.gelu.rows);
                    auto* gemm         = rows == p.gelu.rows ? p.gelu.full : p.gelu.tail;
                    if (sd_cuda_i8_gemm_execute(gemm, input + row * p.k, static_cast<const int8_t*>(op.weight->data), xs + row,
                                                static_cast<const float*>(op.weight_scale->data), temp, scratch_at(p.gemm_offset), stream) != GGML_STATUS_SUCCESS)
                        return GGML_STATUS_FAILED;
                    if (p.gelu.register_threads) {
                        gelu_quantize_registers<<<unsigned(rows), p.gelu.register_threads, 0, stream>>>(temp, output + row * p.n, scales + row, int(p.n));
                    } else {
                        kernel<<<unsigned(rows), sd_convrot::gelu_threads(p.n), p.n * sizeof(float), stream>>>(
                            temp, output + row * p.n, scales + row, p.n, rows, p.n, nullptr, p.n, p.n,
                            nullptr, nullptr, nullptr, 0.f, 1.f, 0.f, nullptr, nullptr, nullptr, 0);
                    }
                    if (cuda_last_error() != cuda_success)
                        return GGML_STATUS_FAILED;
                }
                return GGML_STATUS_SUCCESS;
            }
#endif
            bool alias = false;
            for (int i = 0; i < count; ++i)
                for (auto* input : nodes[i]->src) {
                    bool internal = false;
                    for (int j = 0; j < count; ++j)
                        internal |= input == nodes[j];
                    if (!internal && !(residual && i == count - 1 && input == residual && dst->data == residual->data))
                        alias |= overlaps(dst, input);
                }
            // CUTLASS quantization epilogues read only the workspace intermediate after GEMM completes.
            if (p.gemm && p.kind == SWIGLU_QUANTIZE)
                alias = false;
            if (alias && p.output == SIZE_MAX)
                return GGML_STATUS_FAILED;
            void* output    = alias ? scratch_at(p.output) : dst->data;
            CUDAError error = cuda_success;
            if (!mat) {
                auto* quant  = static_cast<int8_t*>(output);
                auto* scales = reinterpret_cast<float*>(quant + p.k * p.padded);
                error        = convrot_launch(p, stream, dst->src[0], quant, scales, reinterpret_cast<float*>(scratch_at(p.partial)));
            } else {
                auto* quant = reinterpret_cast<int8_t*>(scratch_at(p.quant));
                const float* scales;
                if (op.input->type == GGML_TYPE_F32) {
                    auto* temporary_scales = reinterpret_cast<float*>(scratch_at(p.scales));
                    scales                 = temporary_scales;
                    if (op.group_size)
                        error = convrot_launch(p, stream, op.input, quant, temporary_scales, reinterpret_cast<float*>(scratch_at(p.partial)));
                    else {
                        if (p.padded > p.rows)
                            error = cuda_memset_async(quant + p.k * p.rows, 0, size_t(p.k) * (p.padded - p.rows), stream);
                        if (error == cuda_success)
                            quantize_rowwise_i8_cuda<<<unsigned(p.rows), 256, 0, stream>>>(static_cast<const float*>(op.input->data), quant, temporary_scales, p.k, p.rows);
                    }
                } else {
                    auto* data = static_cast<int8_t*>(op.input->data);
                    scales     = op.packed ? reinterpret_cast<const float*>(data + p.k * p.padded) : static_cast<const float*>(op.input_scale->data);
                    if (op.packed || p.rows == p.padded)
                        quant = data;
                    else {
                        error = cuda_copy_async(quant, data, size_t(p.k) * p.rows, stream);
                        if (error == cuda_success)
                            error = cuda_memset_async(quant + p.k * p.rows, 0, size_t(p.k) * (p.padded - p.rows), stream);
                    }
                }
                if (error != cuda_success || cuda_last_error() != cuda_success)
                    return GGML_STATUS_FAILED;
                const auto* weight = static_cast<const int8_t*>(op.weight->data);
                if (op.w4a4 && !p.chunk_cols) {
                    auto* decoded = reinterpret_cast<int8_t*>(scratch_at(p.decoded_weight));
                    if (decode_w4a4_weights(op, decoded, stream) != cuda_success)
                        return GGML_STATUS_FAILED;
                    weight = decoded;
                } else if (op.codebook && !p.chunk_cols) {
                    auto* decoded = reinterpret_cast<int8_t*>(scratch_at(p.decoded_weight));
                    if (decode_w4a8_weights(op, decoded, 0, p.n, stream) != cuda_success)
                        return GGML_STATUS_FAILED;
                    weight = decoded;
                }
                const auto* ws          = op.weight_scale ? static_cast<const float*>(op.weight_scale->data) : nullptr;
                const auto* bias        = op.bias ? static_cast<const float*>(op.bias->data) : nullptr;
                const size_t prefix     = p.kind == CONCAT ? ggml_nbytes(dst->src[0]) : 0;
                auto* gemm_output       = reinterpret_cast<float*>(static_cast<char*>(output) + prefix);
                auto* accum             = reinterpret_cast<int32_t*>(scratch_at(p.accum));
                const bool intermediate = p.kind == SWIGLU_QUANTIZE || (p.kind == GATED && !p.fused_activation);
#ifdef SD_CUDA_I8_CUTLASS
                if (p.chunk_cols) {
                    auto* decoded = reinterpret_cast<int8_t*>(scratch_at(p.decoded_weight));
                    // A weight slice can stay in L2 across activation tiles.
                    for (int64_t first = 0; first < p.n; first += p.chunk_cols) {
                        const int64_t cols = std::min(p.chunk_cols, p.n - first);
                        if (decode_w4a8_weights(op, decoded, first, cols, stream) != cuda_success)
                            return GGML_STATUS_FAILED;
                        auto* gemm  = cols == p.chunk_cols ? p.gemm : p.tail_gemm;
                        auto status = sd_cuda_i8_gemm_execute(gemm, quant, decoded, scales, ws + first, gemm_output + first,
                                                              scratch_at(p.gemm_offset), stream, bias ? bias + first : nullptr);
                        if (status != GGML_STATUS_SUCCESS)
                            return status;
                    }
                } else if (p.gemm) {
                    auto status = sd_cuda_i8_gemm_execute(p.gemm, quant, weight, scales, ws,
                                                          intermediate ? reinterpret_cast<float*>(accum) : gemm_output, scratch_at(p.gemm_offset), stream, bias);
                    if (status != GGML_STATUS_SUCCESS)
                        return status;
                } else
#endif
#if !defined(SD_CUDA_VENDOR_MUSA)
                    if (p.use_blas) {
                    if (!run_i8_blas(context, i8_blas_handle(execution->backend), weight, quant, accum, p.k, p.n, p.rows, p.padded))
                        return GGML_STATUS_FAILED;
                } else
#endif
                    if (!run_i8_dot(stream, weight, quant, accum, p.k, p.n, p.rows)) {
                    return GGML_STATUS_FAILED;
                }
                const auto* values = reinterpret_cast<const float*>(accum);
                if (p.kind == SWIGLU_QUANTIZE) {
                    if (p.fused_activation)
                        error = quantize_epilogue<false, false, true>(p, values, nullptr, nullptr, static_cast<int8_t*>(output), stream);
                    else if (p.gemm)
                        error = quantize_epilogue<true, false, false>(p, values, nullptr, nullptr, static_cast<int8_t*>(output), stream);
#if defined(SD_CUDA_VENDOR_HIP)
                    else if (p.situ)
                        error = quantize_epilogue<true, true, false, true>(p, values, scales, ws, static_cast<int8_t*>(output), stream);
#endif
                    else
                        error = quantize_epilogue<true, true, false>(p, values, scales, ws, static_cast<int8_t*>(output), stream);
                } else if (p.kind == GATED && !p.fused_activation) {
                    const unsigned blocks = unsigned((p.rows * (p.n / 2) + 255) / 256);
                    if (p.gemm)
                        gated_activation<false><<<blocks, 256, 0, stream>>>(values, scales, ws, static_cast<float*>(output), p.n, p.rows, p.situ);
                    else
                        gated_activation<true><<<blocks, 256, 0, stream>>>(values, scales, ws, static_cast<float*>(output), p.n, p.rows, p.situ);
                    error = cuda_last_error();
                } else if (!p.gemm) {
                    const unsigned gy = unsigned(std::min<int64_t>(p.rows, 65535)), gz = unsigned((p.rows + 65534) / 65535);
#if defined(SD_CUDA_VENDOR_HIP)
                    if (p.kind == GATED_RESIDUAL) {
                        float output_scale = 1.f;
                        if (nodes[1]->op == GGML_OP_SCALE)
                            std::memcpy(&output_scale, nodes[1]->op_params, sizeof(output_scale));
                        dequantize_gated_residual_vec4<<<dim3(unsigned((p.n + 1023) / 1024), gy, gz), 256, 0, stream>>>(
                            reinterpret_cast<const int4*>(accum), scales, reinterpret_cast<const float4*>(ws), output_scale,
                            static_cast<const float4*>(nodes[count - 2]->src[1]->data), static_cast<const float4*>(residual->data),
                            reinterpret_cast<float4*>(gemm_output), p.n / 4, p.rows);
                    } else
#endif
                        if (p.n % 4 == 0 && (reinterpret_cast<uintptr_t>(ws) | reinterpret_cast<uintptr_t>(bias) | reinterpret_cast<uintptr_t>(gemm_output)) % 16 == 0) {
                        dequantize_i32_rows_vec4_cuda<<<dim3(unsigned((p.n + 1023) / 1024), gy, gz), 256, 0, stream>>>(
                            reinterpret_cast<const int4*>(accum), scales, reinterpret_cast<const float4*>(ws), reinterpret_cast<const float4*>(bias), reinterpret_cast<float4*>(gemm_output), p.n / 4, p.rows);
                    } else {
                        dequantize_i32_rows_cuda<<<dim3(unsigned((p.n + 255) / 256), gy, gz), 256, 0, stream>>>(accum, scales, ws, bias, gemm_output, p.n, p.rows);
                    }
                    error = cuda_last_error();
                }
                if (error == cuda_success && prefix)
                    error = cuda_copy_async(output, dst->src[0]->data, prefix, stream);
            }
            if (error == cuda_success && alias)
                error = cuda_copy_async(dst->data, output, ggml_nbytes(dst), stream);
            return error == cuda_success ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }

        static ggml_status prepare(ggml_backend_t backend, ggml_tensor* const* nodes, int count, void** state, size_t* workspace, void* user_data) {
            return prepare_impl(backend, nodes, count, state, workspace, user_data, nullptr);
        }
        static ggml_status execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void* state, void* user_data) {
            return execute_impl(execution, nodes, count, state, user_data, nullptr);
        }
#if defined(SD_CUDA_VENDOR_HIP)
        static bool w4a4_forced() {
            static const bool forced = [] { const char* v = std::getenv("GGML_CUDA_W4_FORCE_DP4A"); return v && std::atoi(v); }();
            return forced;
        }
        static bool describe_w4a4(const ggml_tensor* node, SDI8Operation* op) {
            SDW4Operation w4;
            if (!sd_ggml_w4_describe(node, &w4) || w4.input->type != GGML_TYPE_I8)
                return false;
            *op = {w4.weight, w4.input, nullptr, w4.weight_scale, w4.bias, 0, true, nullptr, nullptr, true};
            return true;
        }
        static bool w4a4_supports(ggml_backend_dev_t device, const ggml_tensor* node, void*) {
            SDI8Operation op;
            if (w4a4_forced() || !describe_w4a4(node, &op) || !aligned(node) || !aligned(op.weight, 8) || !aligned(op.input, 8))
                return false;
            const int64_t k = op.k(), n = node->ne[0], rows = ggml_nrows(node);
            const auto info = cuda_device_info(device);
            // Without BLAS the whole matrix would be expanded only to feed the
            // generic INT8 dot kernel; the packed DP4A kernel is faster there.
            // Bound the decode buffer so large shapes stay on that path too.
            constexpr size_t max_decode_bytes = 96 * 1024 * 1024;
            return k % 64 == 0 && k <= INT_MAX && n <= INT_MAX && rows <= INT_MAX - 3 &&
                   size_t(k) * size_t(n) <= max_decode_bytes && info.device >= 0 &&
                   blas_supported(device, info, n);
        }
        static ggml_status w4a4_prepare(ggml_backend_t backend, ggml_tensor* const* nodes, int count, void** state, size_t* workspace, void* user_data) {
            SDI8Operation op;
            if (!describe_w4a4(nodes[0], &op))
                return GGML_STATUS_FAILED;
            return prepare_impl(backend, nodes, count, state, workspace, user_data, &op);
        }
        static ggml_status w4a4_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int count, void* state, void* user_data) {
            SDI8Operation op;
            if (!describe_w4a4(nodes[0], &op))
                return GGML_STATUS_FAILED;
            return execute_impl(execution, nodes, count, state, user_data, &op);
        }
#endif

#if defined(SD_CUDA_VENDOR_HIP)
        struct SplitConvrotPlan {
            int64_t k, n, rows, padded;
            size_t partial, output;
        };

        static int split_convrot_match(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (fusion_disabled() || first + 3 >= ggml_graph_n_nodes(g))
                return 0;
            ggml_tensor* nodes[] = {ggml_graph_node(g, first), ggml_graph_node(g, first + 1), ggml_graph_node(g, first + 2), ggml_graph_node(g, first + 3)};
            SDI8Operation gate, up;
            int group;
            if (!blas_supported(device, cuda_device_info(device), nodes[2]->ne[0]) ||
                !split_describe(device, nodes, gate, up) || !gate.packed ||
                nodes[3]->src[0] != nodes[2] || !sd_ggml_convrot_describe(nodes[3], &group) || group != sd_convrot::rotation_group ||
                !convrot_supports(device, nodes[3], nullptr) ||
                size_t(nodes[2]->ne[0]) * sizeof(float) + sd_convrot::reduction_bytes <= cuda_device_info(device).shared_memory)
                return 0;
            return 4;
        }

        static ggml_status split_convrot_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void** state, size_t* workspace, void*) {
            SDI8Operation op;
            if (!sd_ggml_i8_describe(nodes[0], &op))
                return GGML_STATUS_FAILED;
            auto* p         = new SplitConvrotPlan{};
            *state          = p;
            p->rows         = ggml_nrows(nodes[2]);
            p->padded       = sd_convrot::padded_rows(p->rows);
            p->n            = nodes[2]->ne[0];
            p->k            = op.weight->ne[0];
            size_t total    = 2 * size_t(p->n) * p->padded * sizeof(int32_t);
            p->partial      = reserve(total, size_t(p->rows) * (p->n / 256) * sizeof(float));
            const auto* dst = nodes[3];
            p->output       = dst->data || dst->buffer || dst->view_src ? reserve(total, ggml_nbytes(dst)) : SIZE_MAX;
            *workspace      = total;
            return GGML_STATUS_SUCCESS;
        }

        static ggml_status split_convrot_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void* state, void*) {
            const auto& p = *static_cast<const SplitConvrotPlan*>(state);
            auto* dst     = nodes[3];
            SDI8Operation gate, up;
            if (!sd_ggml_i8_describe(nodes[2]->src[0], &gate) || !sd_ggml_i8_describe(nodes[2]->src[1], &up))
                return GGML_STATUS_FAILED;
            ggml_ext_gpu_context context;
            if (!cuda_context(execution->backend, &context))
                return GGML_STATUS_FAILED;
            auto handle = i8_blas_handle(execution->backend);
            if (!handle)
                return GGML_STATUS_FAILED;

            auto stream       = static_cast<CUDAStream>(context.stream);
            auto* scratch     = static_cast<char*>(ggml_backend_buffer_get_base(execution->workspace));
            auto* gate_accum  = reinterpret_cast<int32_t*>(scratch);
            auto* up_accum    = gate_accum + p.n * p.padded;
            const auto* input = static_cast<const int8_t*>(gate.input->data);
            if (!run_i8_blas(context, handle, gate.weight->data, input, gate_accum, p.k, p.n, p.rows, p.padded) ||
                !run_i8_blas(context, handle, up.weight->data, input, up_accum, p.k, p.n, p.rows, p.padded))
                return GGML_STATUS_FAILED;

            bool alias = false;
            for (const auto* tensor : {gate.input, gate.weight, up.weight, gate.weight_scale, up.weight_scale})
                alias |= overlaps(dst, tensor);
            if (alias && p.output == SIZE_MAX)
                return GGML_STATUS_FAILED;
            auto* output = static_cast<int8_t*>(alias ? scratch + p.output : dst->data);
            if (p.padded > p.rows && cuda_memset_async(output + p.n * p.rows, 0, size_t(p.n) * (p.padded - p.rows), stream) != cuda_success)
                return GGML_STATUS_FAILED;
            auto* row_scales        = reinterpret_cast<float*>(output + p.n * p.padded);
            auto* partial           = reinterpret_cast<float*>(scratch + p.partial);
            const auto groups       = p.n / 256;
            const auto total_groups = p.rows * groups;
            const SplitSwiGLUInput glu{gate_accum, up_accum, reinterpret_cast<const float*>(input + p.k * p.padded),
                                       static_cast<const float*>(gate.weight_scale->data), static_cast<const float*>(up.weight_scale->data)};
            convrot_group_amax_i8_cuda<<<unsigned(total_groups), 64, 0, stream>>>(glu, partial, p.n, groups, total_groups);
            if (cuda_last_error() != cuda_success)
                return GGML_STATUS_FAILED;
            reduce_convrot_row_amax_i8_cuda<<<unsigned(p.rows), 256, 0, stream>>>(partial, row_scales, groups, p.rows);
            if (cuda_last_error() != cuda_success)
                return GGML_STATUS_FAILED;
            convrot_group_quantize_i8_cuda<true><<<unsigned(total_groups), 64, 0, stream>>>(
                reinterpret_cast<const float*>(up_accum), output, row_scales, p.n, groups, total_groups, p.n);
            if (cuda_last_error() != cuda_success || (alias && cuda_copy_async(dst->data, output, ggml_nbytes(dst), stream) != cuda_success))
                return GGML_STATUS_FAILED;
            return GGML_STATUS_SUCCESS;
        }

        static void split_convrot_destroy(void* state, void*) {
            delete static_cast<SplitConvrotPlan*>(state);
        }
#endif

    }

    void register_i8(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.linear_i8." SD_CUDA_NAME ".v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_i8_op();
        desc.priority             = 100;
        desc.supports             = sd_i8_cuda::supports;
        desc.prepare              = sd_i8_cuda::prepare;
        desc.execute              = sd_i8_cuda::execute;
        desc.destroy              = sd_i8_cuda::destroy;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.name     = "sd.linear_i8.epilogue." SD_CUDA_NAME ".v1";
        desc.priority = 240;
        desc.supports = nullptr;
        desc.match    = sd_i8_cuda::match;
#if defined(SD_CUDA_VENDOR_HIP)
        desc.optimize = sd_i8_cuda::optimize_gated_residual;
#endif
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
        desc.priority  = 100;
        desc.match     = nullptr;
        desc.optimize  = nullptr;
        desc.name      = "sd.quantize_i8_convrot." SD_CUDA_NAME ".v1";
        desc.custom_op = sd_ggml_convrot_op();
        desc.supports  = sd_i8_cuda::convrot_supports;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
#ifdef SD_CUDA_I8_CUTLASS
        desc.name      = "sd.linear_i8.swiglu_split.cuda.v1";
        desc.custom_op = sd_ggml_i8_op();
        desc.priority  = 260;
        desc.supports  = nullptr;
        desc.match     = sd_i8_cuda::split_match;
        desc.optimize  = sd_i8_cuda::split_optimize;
        desc.prepare   = sd_i8_cuda::split_prepare;
        desc.execute   = sd_i8_cuda::split_execute;
        desc.destroy   = sd_i8_cuda::split_destroy;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
#endif
#if defined(SD_CUDA_VENDOR_HIP)
        desc.name      = "sd.linear_i8.swiglu_split_convrot.hip.v1";
        desc.custom_op = sd_ggml_i8_op();
        desc.priority  = 260;
        desc.supports  = nullptr;
        desc.match     = sd_i8_cuda::split_convrot_match;
        desc.prepare   = sd_i8_cuda::split_convrot_prepare;
        desc.execute   = sd_i8_cuda::split_convrot_execute;
        desc.destroy   = sd_i8_cuda::split_convrot_destroy;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
#endif
#if defined(SD_CUDA_VENDOR_HIP)
        desc.name      = "sd.linear_w4a4." SD_CUDA_NAME ".v1";
        desc.custom_op = sd_ggml_w4_op();
        desc.priority  = 200;
        desc.supports  = sd_i8_cuda::w4a4_supports;
        desc.preferred = nullptr;
        desc.match     = nullptr;
        desc.optimize  = nullptr;
        desc.prepare   = sd_i8_cuda::w4a4_prepare;
        desc.execute   = sd_i8_cuda::w4a4_execute;
        desc.destroy   = sd_i8_cuda::destroy;
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_CAPTURE_SAFE | GGML_EXT_KERNEL_REPLAY_REUSABLE));
#endif
    }

}
