#ifndef __SD_MODEL_KANDINSKY_S2V_COMMON_CUH__
#define __SD_MODEL_KANDINSKY_S2V_COMMON_CUH__
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "model_io/safetensors_io.h"
namespace KandinskyS2V::gpu {
    using namespace std;
    using bf = __nv_bfloat16;
    using fp = __half;
    void ck(cudaError_t e) {
        if (e != cudaSuccess)
            throw runtime_error(cudaGetErrorString(e));
    }
    void check(bool v, string s) {
        if (!v)
            throw runtime_error(s);
    }
    struct Blas {
        cublasHandle_t h;
        Blas() { check(cublasCreate(&h) == CUBLAS_STATUS_SUCCESS, "cuBLAS init"); }
        ~Blas() { cublasDestroy(h); }
    };
    template <class T>
    struct Buf {
        shared_ptr<T> data;
        size_t size = 0;
        T* ptr() const { return data.get(); }
        Buf() = default;
        explicit Buf(size_t n)
            : size(n) {
            T* p = nullptr;
            ck(cudaMallocAsync(&p, n * sizeof(T), 0));
            data = shared_ptr<T>(p, [](T* v) { cudaFreeAsync(v, 0); });
        }
        void upload(const T* p) { ck(cudaMemcpy(ptr(), p, size * sizeof(T), cudaMemcpyHostToDevice)); }
        vector<T> cpu() const {
            vector<T> v(size);
            ck(cudaMemcpy(v.data(), ptr(), size * sizeof(T), cudaMemcpyDeviceToHost));
            return v;
        }
    };
    int blocks(size_t n) {
        return (n + 255) / 256;
    }
    template <class T, class U>
    __global__ void cast_data(T* y, const U* x, int n, float scale) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
            y[i] = T(float(x[i]) * scale);
    }
    template <class T, class U>
    Buf<T> convert(Buf<U> x, float scale = 1) {
        Buf<T> y(x.size);
        cast_data<<<blocks(x.size), 256>>>(y.ptr(), x.ptr(), int(x.size), scale);
        return y;
    }
    template <class T>
    void gemm(cublasHandle_t h, T* out, const T* a, const T* b, int m, int n, int k, bool transpose = true, float scale = 1) {
        constexpr cudaDataType_t dtype = std::is_same<T, bf>::value ? CUDA_R_16BF : std::is_same<T, float>::value ? CUDA_R_32F
                                                                                                                  : CUDA_R_16F;
        float zero                     = 0;
        check(cublasGemmEx(h, transpose ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &scale, a, dtype, transpose ? k : m, b, dtype, k, &zero, out, dtype, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS, "gemm");
    }
    template <class T>
    __global__ void post(T* y, const T* bias, const T* skip, int n, int c) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            T a = y[i];
            if (bias)
                a = T(float(a) + float(bias[i % c]));
            y[i] = skip ? T(float(a) + float(skip[i])) : a;
        }
    }
    template <class T>
    __global__ void reorder(T* y, const float* x, int n, int c, int k) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            int j = i % (c * k);
            y[i]  = T(float(fp(x[i - j + (j % c) * k + j / c])));
        }
    }
    struct File {
        ifstream file;
        vector<TensorStorage> all;
        File(string path)
            : file(filesystem::u8path(path), ios::binary) {
            string err;
            bool ok = read_safetensors_file(path, all, &err);
            check(ok, err);
            sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.offset < b.offset; });
        }
        template <class T>
        Buf<T> read(const TensorStorage& d) {
            check(d.nelements() > 0 && d.nelements() <= INT32_MAX, "unsupported tensor size: " + d.name);
            Buf<T> v(d.nelements());
            check(d.nbytes_to_read() == int64_t(v.size * sizeof(T)), "bad size " + d.name);
            vector<T> data(v.size);
            check(bool(file.seekg(d.offset).read((char*)data.data(), v.size * sizeof(T))), d.name);
            v.upload(data.data());
            return v;
        }
    };
    template <class T>
    struct Weights {
        map<string, Buf<T>> w;
        Blas blas;
        Buf<T> get(string key, size_t count = 0) {
            auto it = w.find(key);
            check(it != w.end(), "missing " + key);
            check(!count || it->second.size == count, "shape " + key);
            return it->second;
        }
        Buf<T> linear(Buf<T> x, string key, int in, int out, bool bias = true, Buf<T> skip = {}) {
            int n = x.size / in;
            check(x.size % in == 0 && (!skip.size || skip.size == size_t(n) * out), "shape " + key);
            auto weight = get(key + ".weight", size_t(in) * out);
            Buf<T> y(size_t(n) * out);
            gemm(blas.h, y.ptr(), weight.ptr(), x.ptr(), out, n, in);
            if (bias || skip.size)
                post<<<blocks(y.size), 256>>>(y.ptr(), bias ? get(key + ".bias", out).ptr() : nullptr, skip.ptr(), int(y.size), out);
            return y;
        }
    };
    __device__ float reduce(float x, bool maximum = false) {
        __shared__ float vals[32];
        int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        for (int k = 16; k; k /= 2) {
            float y = __shfl_xor_sync(0xffffffff, x, k);
            x       = maximum ? fmaxf(x, y) : x + y;
        }
        __syncthreads();
        if (!lane)
            vals[warp] = x;
        __syncthreads();
        x = lane < blockDim.x / 32 ? vals[lane] : (maximum ? -INFINITY : 0.f);
        for (int k = 16; k; k /= 2) {
            float y = __shfl_xor_sync(0xffffffff, x, k);
            x       = maximum ? fmaxf(x, y) : x + y;
        }
        return x;
    }
    template <class T>
    __global__ void softmax(T* x, int stride, int causal = 0) {
        int row = blockIdx.x, n = causal ? row % stride + 1 : stride;
        x += row * stride;
        float m = -INFINITY;
        for (int j = threadIdx.x; j < n; j += blockDim.x)
            m = fmaxf(m, float(x[j]));
        m         = reduce(m, true);
        float sum = 0;
        for (int j = threadIdx.x; j < n; j += blockDim.x)
            sum += expf(float(x[j]) - m);
        float inv = 1.f / reduce(sum);
        for (int j = threadIdx.x; j < stride; j += blockDim.x)
            x[j] = T(j < n ? expf(float(x[j]) - m) * inv : 0.f);
    }
}
#endif  // __SD_MODEL_KANDINSKY_S2V_COMMON_CUH__
