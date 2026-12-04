#include "core/cpu/registration.h"
#include "core/ggml_extensions.h"

#ifndef SD_USE_UPSTREAM_GGML
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-ext.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <vector>

// The backend compiles ops.cpp without -march=native on some toolchains, so the
// intrinsics in this file need an explicit target attribute. The runtime gate in
// conv2d_supports keeps this code unreachable on non-AVX2 machines.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#elif defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#endif

// AVX2 6x16 implicit-GEMM conv2d for the CPU VAE decoder (v1).
//
// Registered as an extension kernel for GGML_OP_CONV_2D. Those nodes are only
// created by ggml_conv_2d_direct(), which sd's CPU path selects only when the
// user asks for it (--conv-direct vae=on); the default auto probe still reports
// "off (no implicit GEMM path)" on CPU, so nothing changes unless enabled.
//
// Dispatch gate (zero-regression): the kernel only claims shapes it was
// measured to win on; everything else declines and runs ggml's native
// CONV_2D (F32 im2col in wdata + mul_mat):
//   * AVX2 + FMA present, F16 weights, F32 activation, contiguous, 4-D
//   * stride 1, dilation 1 (all decoder convs), pad 1 for 3x3 / pad 0 for 1x1
//   * (oh*ow >= 128*128 and K = IC*KH*KW >= 1024) or
//     (oc <= 16 and oh*ow >= 64*64)  -- up.1/up.0 and conv_out
//   up.3 (32x32), up.2 (64x64), conv_in 512<-16 and small 1x1 shortcuts
//   therefore fall back.
//
// Kernel design (same as test/conv_v1.cpp):
//   * implicit GEMM: the 16-pixel patch window is gathered on the fly, no
//     materialised im2col tensor (at full 896x1152 that tensor is 4.4 GB)
//   * MR=6 output channels x NR=16 pixels, 12 ymm accumulators; per k step
//     2 pixel loads + 6 broadcast weight loads + 12 FMAs
//   * weights pre-packed once as F16->F32 [oc_block][k][6] and cached, so the
//     48 tiles of a tiled VAE decode reuse one pack (LRU, 512 MB budget,
//     pointer+shape/nb+content-fingerprint key so recycled buffers cannot hit)
//   * loop order y -> x0 -> ob keeps the input window hot in L1/L2 for all
//     output-channel blocks
//   * output written directly in ggml's WHCN layout, no permute pass
//   * threading: ggml's own pool via ggml_ext_cpu_parallel_v1 (ith/nth), tasks
//     stolen from a shared atomic counter over (batch x y-band x oc-group).
//     No nested OpenMP.

namespace sd_cpu {
    namespace {
    constexpr int NR                  = 16;  // output pixels per micro-kernel
    constexpr int MR                  = 6;   // output channels per micro-kernel
    constexpr int YCH                 = 16;  // output rows per task band
    constexpr int OB_GROUP            = 16;  // target number of oc groups
    constexpr int TASK_TARGET         = 16;  // target tasks per thread
    constexpr size_t CACHE_BUDGET     = size_t(512) << 20;
    constexpr size_t CACHE_MAX_ENTRY  = size_t(256) << 20;
    constexpr size_t CACHE_MAX_ENTRIES = 128;
    constexpr int K_MIN               = 1024;
    constexpr int64_t SPATIAL_BIG     = 128 * 128;
    constexpr int64_t SPATIAL_SMALL   = 64 * 64;
    constexpr int OC_SMALL            = 16;

    struct PackedWeights {
        std::vector<float> data;  // [oc_pad/6][k][6]
        int ic = 0, oc = 0, kw = 0, kh = 0, k = 0, oc_pad = 0;
        size_t bytes() const { return data.size() * sizeof(float); }
    };

    struct CacheKey {
        const void* ptr;
        int64_t ne[4];
        size_t nb[4];
        uint64_t fingerprint;
    };

    bool cache_key_equal(const CacheKey& a, const CacheKey& b) {
        return a.ptr == b.ptr && a.fingerprint == b.fingerprint &&
               a.ne[0] == b.ne[0] && a.ne[1] == b.ne[1] && a.ne[2] == b.ne[2] && a.ne[3] == b.ne[3] &&
               a.nb[0] == b.nb[0] && a.nb[1] == b.nb[1] && a.nb[2] == b.nb[2] && a.nb[3] == b.nb[3];
    }

    // FNV-1a over a fixed sample of 256-byte chunks: cheap (~16 KB) but
    // enough that a recycled allocation cannot alias a stale entry.
    uint64_t weight_fingerprint(const void* data, size_t bytes) {
        const auto* base          = static_cast<const uint8_t*>(data);
        uint64_t h                = 1469598103934665603ull ^ uint64_t(bytes);
        constexpr size_t chunk_n  = 256;
        if (bytes <= 4 * chunk_n) {
            for (size_t i = 0; i < bytes; ++i) {
                h = (h ^ base[i]) * 1099511628211ull;
            }
            return h;
        }
        constexpr size_t samples = 64;
        for (size_t s = 0; s < samples; ++s) {
            const size_t off = (bytes - chunk_n) * s / (samples - 1);
            for (size_t i = 0; i < chunk_n; ++i) {
                h = (h ^ base[off + i]) * 1099511628211ull;
            }
        }
        return h;
    }

    class WeightCache {
        struct Entry {
            CacheKey key;
            std::shared_ptr<const PackedWeights> packed;
            size_t bytes;
        };

        std::mutex mutex_;
        std::list<Entry> lru_;  // front = most recently used
        size_t bytes_ = 0;

    public:
        std::shared_ptr<const PackedWeights> get(const ggml_tensor* weight) {
            const size_t nbytes = ggml_nbytes(weight);
            if (nbytes == 0 || nbytes > CACHE_MAX_ENTRY || weight->type != GGML_TYPE_F16 ||
                !ggml_is_contiguous(weight)) {
                return nullptr;
            }
            CacheKey key = {};
            key.ptr      = weight->data;
            for (int i = 0; i < 4; ++i) {
                key.ne[i] = weight->ne[i];
                key.nb[i] = weight->nb[i];
            }
            key.fingerprint = weight_fingerprint(weight->data, nbytes);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (auto it = lru_.begin(); it != lru_.end(); ++it) {
                    if (cache_key_equal(it->key, key)) {
                        lru_.splice(lru_.begin(), lru_, it);
                        return it->packed;
                    }
                }
            }

            auto packed     = std::make_shared<PackedWeights>();
            const int kw    = int(weight->ne[0]), kh = int(weight->ne[1]);
            const int ic    = int(weight->ne[2]), oc = int(weight->ne[3]);
            packed->ic      = ic;
            packed->oc      = oc;
            packed->kw      = kw;
            packed->kh      = kh;
            packed->k       = ic * kh * kw;
            packed->oc_pad  = (oc + MR - 1) / MR * MR;
            packed->data.assign(size_t(packed->oc_pad) * size_t(packed->k) * MR, 0.0f);
            const auto* src = static_cast<const ggml_fp16_t*>(weight->data);
            for (int o = 0; o < oc; ++o) {
                const int ob = o / MR, i = o % MR;
                for (int c = 0; c < ic; ++c)
                    for (int ky = 0; ky < kh; ++ky)
                        for (int kx = 0; kx < kw; ++kx) {
                            const size_t si = (((size_t)o * ic + c) * kh + ky) * kw + kx;
                            const int kk    = (c * kh + ky) * kw + kx;
                            packed->data[((size_t(ob) * packed->k + kk) * MR) + i] =
                                ggml_fp16_to_fp32(src[si]);
                        }
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                for (auto it = lru_.begin(); it != lru_.end(); ++it) {
                    if (cache_key_equal(it->key, key)) {  // packed concurrently
                        lru_.splice(lru_.begin(), lru_, it);
                        return it->packed;
                    }
                }
                const size_t bytes = packed->bytes();
                while (!lru_.empty() &&
                       (bytes_ + bytes > CACHE_BUDGET || lru_.size() >= CACHE_MAX_ENTRIES)) {
                    bytes_ -= lru_.back().bytes;
                    lru_.pop_back();
                }
                lru_.push_front({key, packed, bytes});
                bytes_ += bytes;
            }
            return packed;
        }
    };

    WeightCache& weight_cache() {
        static WeightCache cache;
        return cache;
    }

    inline void fma6(__m256 acc[MR][2], const float* wk, __m256 b0, __m256 b1) {
        for (int i = 0; i < MR; ++i) {
            const __m256 a = _mm256_broadcast_ss(wk + i);
            acc[i][0]      = _mm256_fmadd_ps(a, b0, acc[i][0]);
            acc[i][1]      = _mm256_fmadd_ps(a, b1, acc[i][1]);
        }
    }

    // zero-padded load of 16 consecutive floats starting at row[sx]
    inline void load_pair(const float* row, int w, int sx, __m256& b0, __m256& b1) {
        if (sx >= 0 && sx + NR <= w) {
            b0 = _mm256_loadu_ps(row + sx);
            b1 = _mm256_loadu_ps(row + sx + 8);
            return;
        }
        if (sx >= 0 && sx < w) {
            const __m256i idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            const int n0      = w - sx;
            b0 = _mm256_maskload_ps(row + sx, _mm256_cmpgt_epi32(_mm256_set1_epi32(n0), idx));
            b1 = _mm256_maskload_ps(row + sx + 8, _mm256_cmpgt_epi32(_mm256_set1_epi32(n0 - 8), idx));
            return;
        }
        alignas(32) float tmp[NR] = {0};
        const int lo = std::max(0, -sx), hi = std::min(NR, w - sx);
        for (int j = lo; j < hi; ++j) {
            tmp[j] = row[sx + j];
        }
        b0 = _mm256_load_ps(tmp);
        b1 = _mm256_load_ps(tmp + 8);
    }

    // generic (stride > 1) tile: gather 16 pixels of one k into buf
    inline void gather_px(const float* row, int sx, int w, int stride, float* buf) {
        for (int j = 0; j < NR; ++j) {
            const int xx = sx + j * stride;
            buf[j]       = unsigned(xx) < unsigned(w) ? row[xx] : 0.0f;
        }
    }

    // MR=6 x NR=16 tile over one y-row chunk and one group of oc blocks.
    template<int KW, int KH>
    void run_rows(const float* src, int ic, int w, int h, int stride, int pad, const float* wp, int k, float* dst,
                  int m, int ow, int oh, int oc, int ob_begin, int ob_end, int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const int sy0     = y * stride - pad;
            const bool row_ok = sy0 >= 0 && sy0 + (KH - 1) < h;
            for (int x0 = 0; x0 < ow; x0 += NR) {
                const int nx    = std::min(NR, ow - x0);
                const int sxmin = x0 * stride - pad;
                const int sxmax = sxmin + (NR - 1) * stride + (KW - 1);
                const bool fast = row_ok && sxmin >= 0 && sxmax < w;

                for (int ob = ob_begin; ob < ob_end; ++ob) {
                    const int obc     = ob * MR;
                    const float* wpob = wp + size_t(ob) * size_t(k) * MR;
                    __m256 acc[MR][2];
                    for (int i = 0; i < MR; ++i) {
                        acc[i][0] = _mm256_setzero_ps();
                        acc[i][1] = _mm256_setzero_ps();
                    }
                    int kk = 0;
                    if (fast) {
                        for (int c = 0; c < ic; ++c) {
                            const float* rc = src + size_t(c) * size_t(h) * size_t(w);
                            for (int ky = 0; ky < KH; ++ky) {
                                const float* r = rc + size_t(sy0 + ky) * w + sxmin;
                                for (int kx = 0; kx < KW; ++kx) {
                                    const __m256 b0 = _mm256_loadu_ps(r + kx);
                                    const __m256 b1 = _mm256_loadu_ps(r + kx + 8);
                                    fma6(acc, wpob + size_t(kk) * MR, b0, b1);
                                    ++kk;
                                }
                            }
                        }
                    } else {
                        alignas(32) float buf[NR];
                        for (int c = 0; c < ic; ++c) {
                            const float* rc = src + size_t(c) * size_t(h) * size_t(w);
                            for (int ky = 0; ky < KH; ++ky) {
                                const int sy = sy0 + ky;
                                const bool ok = unsigned(sy) < unsigned(h);
                                for (int kx = 0; kx < KW; ++kx) {
                                    const int sx = x0 * stride + kx - pad;
                                    __m256 b0, b1;
                                    if (ok) {
                                        gather_px(rc + size_t(sy) * w, sx, w, stride, buf);
                                        b0 = _mm256_load_ps(buf);
                                        b1 = _mm256_load_ps(buf + 8);
                                    } else {
                                        b0 = _mm256_setzero_ps();
                                        b1 = _mm256_setzero_ps();
                                    }
                                    fma6(acc, wpob + size_t(kk) * MR, b0, b1);
                                    ++kk;
                                }
                            }
                        }
                    }

                    const size_t row_off = size_t(y) * ow + x0;
                    if (nx == NR) {
                        for (int i = 0; i < MR; ++i) {
                            const int o = obc + i;
                            if (o >= oc) break;
                            float* out = dst + size_t(o) * m + row_off;
                            _mm256_storeu_ps(out, acc[i][0]);
                            _mm256_storeu_ps(out + 8, acc[i][1]);
                        }
                    } else {
                        alignas(32) float tmp[NR];
                        for (int i = 0; i < MR; ++i) {
                            const int o = obc + i;
                            if (o >= oc) break;
                            _mm256_store_ps(tmp, acc[i][0]);
                            _mm256_store_ps(tmp + 8, acc[i][1]);
                            std::memcpy(dst + size_t(o) * m + row_off, tmp, size_t(nx) * sizeof(float));
                        }
                    }
                }
            }
        }
        (void) load_pair;
        (void) oh;
    }

    struct Job {
        int src_off = 0;  // elements to the first input pixel of this batch
        int dst_off = 0;  // elements to the first output pixel of this batch
        int y0, y1;
        int ob_begin, ob_end;
    };

    struct Execution {
        const float* src;
        float* dst;
        const PackedWeights* packed;
        int w, h, ow, oh, pad, m;
        int n_ob, n_yc, n_batch;
        std::vector<Job> jobs;
        std::once_flag jobs_built;
        std::atomic<int> next{0};
    };

    void build_jobs(Execution& e, int nth) {
        const int tmax = TASK_TARGET * nth;
        const int ng   = std::max(1, std::min(std::min(e.n_ob, OB_GROUP), std::max(1, tmax / e.n_yc)));
        const int g    = (e.n_ob + ng - 1) / ng;
        const int n_og = (e.n_ob + g - 1) / g;
        e.jobs.reserve(size_t(e.n_batch) * size_t(n_og) * size_t(e.n_yc));
        for (int batch = 0; batch < e.n_batch; ++batch) {
            for (int yc = 0; yc < e.n_yc; ++yc) {
                const int y0 = yc * YCH, y1 = std::min(e.oh, y0 + YCH);
                for (int og = 0; og < n_og; ++og) {
                    const int ob0 = og * g, ob1 = std::min(e.n_ob, ob0 + g);
                    Job job      = {};
                    job.src_off  = int(size_t(batch) * size_t(e.packed->ic) * size_t(e.w) * size_t(e.h));
                    job.dst_off  = int(size_t(batch) * size_t(e.packed->oc) * size_t(e.m));
                    job.y0       = y0;
                    job.y1       = y1;
                    job.ob_begin = ob0;
                    job.ob_end   = ob1;
                    e.jobs.push_back(job);
                }
            }
        }
    }

    void conv2d_worker(ggml_tensor*, int ith, int nth, void* user_data) {
        auto& e      = *static_cast<Execution*>(user_data);
        const auto& p = *e.packed;
        std::call_once(e.jobs_built, build_jobs, std::ref(e), std::max(1, nth));
        const int total = int(e.jobs.size());
        for (int t = e.next.fetch_add(1, std::memory_order_relaxed); t < total;
             t = e.next.fetch_add(1, std::memory_order_relaxed)) {
            const auto& job = e.jobs[size_t(t)];
            if (p.kw == 3 && p.kh == 3) {
                run_rows<3, 3>(e.src + job.src_off, p.ic, e.w, e.h, 1, e.pad, p.data.data(), p.k, e.dst + job.dst_off,
                               e.m, e.ow, e.oh, p.oc, job.ob_begin, job.ob_end, job.y0, job.y1);
            } else if (p.kw == 1 && p.kh == 1) {
                run_rows<1, 1>(e.src + job.src_off, p.ic, e.w, e.h, 1, e.pad, p.data.data(), p.k, e.dst + job.dst_off,
                               e.m, e.ow, e.oh, p.oc, job.ob_begin, job.ob_end, job.y0, job.y1);
            }
        }
        (void) ith;
    }

    bool conv2d_shape(const ggml_tensor* node, int& w, int& h, int& ic, int& oc, int& kw, int& kh, int& stride,
                      int& pad) {
        const ggml_tensor* kernel = node->src[0];
        const ggml_tensor* input  = node->src[1];
        if (kernel == nullptr || input == nullptr || node->type != GGML_TYPE_F32) {
            return false;
        }
        if (kernel->type != GGML_TYPE_F16 || input->type != GGML_TYPE_F32) {
            return false;
        }
        // Weights are always 4-D; activations may be 3-D (single-image VAE decode,
        // implicit batch) or 4-D. Trailing singleton dims are not stored in ne[].
        if (ggml_n_dims(kernel) != 4 || ggml_n_dims(input) < 3 || ggml_n_dims(input) > 4 ||
            ggml_n_dims(node) < 3 || ggml_n_dims(node) > 4) {
            return false;
        }
        if (!ggml_is_contiguous(kernel) || !ggml_is_contiguous(input) || !ggml_is_contiguous(node)) {
            return false;
        }
        int32_t params[6];
        std::memcpy(params, node->op_params, sizeof(params));
        const int s0 = params[0], s1 = params[1], p0 = params[2], p1 = params[3];
        const int d0 = params[4], d1 = params[5];
        if (s0 != 1 || s1 != 1 || d0 != 1 || d1 != 1 || p0 != p1) {
            return false;
        }
        kw = int(kernel->ne[0]);
        kh = int(kernel->ne[1]);
        ic = int(kernel->ne[2]);
        oc = int(kernel->ne[3]);
        if (!((kw == 3 && kh == 3 && p0 <= 1) || (kw == 1 && kh == 1 && p0 == 0))) {
            return false;
        }
        if (input->ne[2] != ic || node->ne[2] != oc || node->ne[3] != input->ne[3]) {
            return false;
        }
        w      = int(input->ne[0]);
        h      = int(input->ne[1]);
        stride = s0;
        pad    = p0;
        return true;
    }

    bool conv2d_supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        if (getenv("SD_CONV2D_DISABLE")) {  // diagnostics: force the native ggml path
            return false;
        }
        if (!ggml_cpu_has_avx2() || !ggml_cpu_has_fma()) {
            return false;
        }
        int w, h, ic, oc, kw, kh, stride, pad;
        if (!conv2d_shape(node, w, h, ic, oc, kw, kh, stride, pad)) {
            return false;
        }
        const int64_t spatial = node->ne[0] * node->ne[1];
        const int64_t k       = int64_t(ic) * kh * kw;
        const bool big        = spatial >= SPATIAL_BIG && k >= K_MIN;
        const bool small_oc   = oc <= OC_SMALL && spatial >= SPATIAL_SMALL;
        if (getenv("SD_CONV2D_TRACE")) {
            fprintf(stderr, "conv2d_v1 supports: oc=%d %dx%d k=%dx%d spatial=%lld big=%d small_oc=%d -> %d\n", oc, w, h,
                    kw, kh, (long long) spatial, int(big), int(small_oc), int(big || small_oc));
        }
        return big || small_oc;
    }

    bool conv2d_preferred(ggml_backend_dev_t device, const ggml_tensor* node, void* user_data) {
        return conv2d_supports(device, node, user_data);
    }

    ggml_status conv2d_execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int,
                               void*, void*) {
        auto* dst                 = nodes[0];
        const ggml_tensor* kernel = dst->src[0];
        const ggml_tensor* input  = dst->src[1];
        int w, h, ic, oc, kw, kh, stride, pad;
        if (!conv2d_shape(dst, w, h, ic, oc, kw, kh, stride, pad)) {
            return GGML_STATUS_FAILED;
        }
        if (getenv("SD_CONV2D_TRACE")) {
            fprintf(stderr, "conv2d_v1: ic=%d oc=%d %dx%d k=%dx%d pad=%d\n", ic, oc, w, h, kw, kh, pad);
        }
        auto packed = weight_cache().get(kernel);
        if (!packed) {
            return GGML_STATUS_FAILED;
        }
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(context->backend));
        auto run = reinterpret_cast<ggml_ext_cpu_parallel_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_ext_cpu_parallel_v1"));
        if (!run) {
            return GGML_STATUS_FAILED;
        }
        const int ow = int(dst->ne[0]), oh = int(dst->ne[1]);

        // The ggml CPU planner never aliases a fresh CONV_2D output with its
        // inputs; refuse to proceed if that invariant is ever violated.
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst->data);
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(input->data);
        if (d0 < s0 + ggml_nbytes(input) && s0 < d0 + ggml_nbytes(dst)) {
            return GGML_STATUS_FAILED;
        }

        Execution e = {};
        e.src       = static_cast<const float*>(input->data);
        e.dst       = static_cast<float*>(dst->data);
        e.packed    = packed.get();
        e.w         = w;
        e.h         = h;
        e.ow        = ow;
        e.oh        = oh;
        e.pad       = pad;
        e.m         = ow * oh;
        e.n_ob      = packed->oc_pad / MR;
        e.n_yc      = (oh + YCH - 1) / YCH;
        e.n_batch   = int(dst->ne[3]);
        return run(context->backend, dst, conv2d_worker, &e);
    }

    void register_conv2d(ggml_backend_dev_t device) {
        // A device may be visited by both the init-time registration and a lazy
        // per-op registration; registering the same name twice returns false, so
        // make it idempotent instead of asserting.
        static std::mutex reg_mutex;
        static std::vector<ggml_backend_dev_t> registered;
        {
            std::lock_guard<std::mutex> lock(reg_mutex);
            if (std::find(registered.begin(), registered.end(), device) != registered.end()) {
                return;
            }
            registered.push_back(device);
        }
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.conv2d_avx2_v1.cpu";
        desc.op                   = GGML_OP_CONV_2D;
        desc.priority             = 100;
        desc.supports             = conv2d_supports;
        desc.preferred            = conv2d_preferred;
        desc.execute              = conv2d_execute;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    }

    }  // namespace

    void register_conv2d_avx2(ggml_backend_dev_t device) {
        if (getenv("SD_CONV2D_TRACE")) {
            fprintf(stderr, "conv2d_v1 register: device=%p\n", (void*) device);
        }
        register_conv2d(device);
    }
}  // namespace sd_cpu

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#elif defined(__clang__)
#pragma clang attribute pop
#endif
#endif  // avx2 enabled build guard
#endif  // !SD_USE_UPSTREAM_GGML
