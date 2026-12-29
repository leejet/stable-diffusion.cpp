#include "core/console_output.h"
#include "core/cuda/host_upload.h"
#include "core/cuda/runtime.h"

#include <map>
#include <mutex>

namespace sd_hip {
    // Linux SDMA can copy stale data when registered CPU pages migrate during an upload.
    static __global__ void copy_registered(char* dst, const char* src, size_t bytes, bool aligned) {
        const size_t step = blockDim.x * gridDim.x;
        size_t i          = blockIdx.x * blockDim.x + threadIdx.x;
        if (aligned) {
            auto* out          = reinterpret_cast<uint4*>(dst);
            const auto* in     = reinterpret_cast<const uint4*>(src);
            const size_t count = bytes / sizeof(uint4);
            size_t j           = i;
            // Keep two PCIe reads in flight per thread with fewer waves competing with compute.
            for (; j + step < count; j += 2 * step) {
                const uint4 a = in[j], b = in[j + step];
                out[j]        = a;
                out[j + step] = b;
            }
            if (j < count)
                out[j] = in[j];
            i += bytes - bytes % sizeof(uint4);
        }
        for (; i < bytes; i += step)
            dst[i] = src[i];
    }

    // The GPU's own PCIe link can be faster than the upstream bridge. Compare
    // actual transfers on the upload stream without waiting for a benchmark.
    struct UploadTuning {
        static constexpr int trials = 3;
        ggml_backend_t queue        = nullptr;
        hipEvent_t start            = nullptr;
        hipEvent_t stop             = nullptr;
        size_t pending              = 0;
        int samples                 = 0;
        int wins                    = 0;
        int blocks                  = 1;
        float single                = 0;

        void finish() {
            if (start)
                (void)hipEventDestroy(start);
            if (stop)
                (void)hipEventDestroy(stop);
            start = stop = nullptr;
            queue        = nullptr;
            pending      = 0;
            samples      = 2 * trials;
        }

        ~UploadTuning() { finish(); }

        bool measure(ggml_backend_t backend, hipStream_t stream, size_t bytes, int& result) {
            if (samples == 2 * trials || (queue && queue != backend))
                return false;
            if (pending) {
                float ms    = 0;
                auto status = hipEventQuery(stop);
                if (status == hipSuccess)
                    status = hipEventElapsedTime(&ms, start, stop);
                if (status != hipSuccess) {
                    (void)hipGetLastError();
                    if (status != hipErrorNotReady)
                        finish();
                    return false;
                }
                const float rate = ms > 0 ? pending / ms : 0;
                pending          = 0;
                if (samples % 2 == 0)
                    single = rate;
                else if (single > 0 && rate > 1.2f * single)
                    ++wins;
                if (++samples == 2 * trials) {
                    blocks = wins > trials / 2 ? 2 : 1;
                    result = wins;
                    finish();
                    return false;
                }
            }
            if (bytes < 16 * 1024 * 1024)
                return false;
            queue = backend;
            if ((!start && (hipEventCreate(&start) != hipSuccess || hipEventCreate(&stop) != hipSuccess)) ||
                hipEventRecord(start, stream) != hipSuccess) {
                finish();
                (void)hipGetLastError();
                return false;
            }
            return true;
        }
    };

    static std::mutex tuning_mutex;
    static std::map<int, UploadTuning> tuning;

    void release_upload_queue(ggml_backend_t backend) {
        std::lock_guard<std::mutex> lock(tuning_mutex);
        for (auto it = tuning.begin(); it != tuning.end(); ++it) {
            if (it->second.queue == backend) {
                tuning.erase(it);
                break;
            }
        }
    }

    bool upload_registered(ggml_backend_t backend, const ggml_tensor& source, ggml_tensor& destination, bool prefetch) {
        ggml_ext_gpu_context context;
        if (!cuda_context(backend, &context))
            return false;
        auto* base   = static_cast<char*>(ggml_backend_buffer_get_base(source.buffer));
        void* mapped = nullptr;
        if (hipHostGetDevicePointer(&mapped, base, 0) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        const auto offset = static_cast<const char*>(source.data) - base;
        const auto* src   = static_cast<const char*>(mapped) + offset;
        auto* dst         = static_cast<char*>(destination.data);
        // Long-lived PCIe reads in many workgroups can stall concurrent attention.
        const bool aligned = ((uintptr_t(src) | uintptr_t(dst)) & (alignof(uint4) - 1)) == 0;
        auto stream        = static_cast<CUDAStream>(context.stream);
        const size_t bytes = ggml_nbytes(&source);
        if (!prefetch || !aligned) {
            copy_registered<<<16, 256, 0, stream>>>(dst, src, bytes, aligned);
            return cuda_last_error() == cuda_success;
        }
        std::unique_lock<std::mutex> lock(tuning_mutex);
        auto& config       = tuning[context.device];
        int wins           = -1;
        const bool measure = config.measure(backend, stream, bytes, wins);
        const int blocks   = measure ? 1 + config.samples % 2 : config.blocks;
        if (!measure) {
            lock.unlock();
            if (wins >= 0)
                LOG_DEBUG("HIP%d registered prefetch selected %d workgroup(s), two groups won %d/%d comparisons",
                          context.device, blocks, wins, UploadTuning::trials);
        }
        copy_registered<<<blocks, 128, 0, stream>>>(dst, src, bytes, true);
        if (cuda_last_error() != cuda_success)
            return false;
        if (measure) {
            if (hipEventRecord(config.stop, stream) == hipSuccess)
                config.pending = bytes;
            else {
                config.finish();
                (void)hipGetLastError();
            }
        }
        return true;
    }
}
