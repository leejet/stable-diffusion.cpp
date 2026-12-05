#ifndef __SD_CORE_RUNNER_CACHE_H__
#define __SD_CORE_RUNNER_CACHE_H__

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_set>

#include "ggml-backend.h"

namespace sd::ggml_graph_cut {
    struct Segment;
}

namespace sd {
    struct CachedTensor {
        ggml_context* context        = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_tensor* tensor          = nullptr;
        ~CachedTensor();
        static std::unique_ptr<CachedTensor> allocate(ggml_backend_t backend, const std::string& name, ggml_tensor* source, bool reuse_only = false);
        static std::unique_ptr<CachedTensor> copy(ggml_backend_t backend,
                                                  const std::string& name,
                                                  ggml_tensor* source,
                                                  ggml_status& status);
    };
    using CachedTensors = std::map<std::string, std::unique_ptr<CachedTensor>>;

    class RunnerCache {
        ggml_backend_t backend_;
        CachedTensors committed_;
        CachedTensors pending_;
        std::map<std::string, ggml_tensor*> outputs_;

    public:
        explicit RunnerCache(ggml_backend_t backend)
            : backend_(backend) {}
        RunnerCache(const RunnerCache&)            = delete;
        RunnerCache& operator=(const RunnerCache&) = delete;

        ggml_tensor* get(const std::string& name) const;
        void stage(const std::string& name, ggml_tensor* tensor);
        const std::map<std::string, ggml_tensor*>& outputs() const { return outputs_; }
        size_t pending_bytes(ggml_cgraph* graph) const;
        size_t resident_bytes(ggml_backend_dev_t device) const;
        bool empty() const { return committed_.empty(); }
        ggml_status capture(ggml_cgraph* graph);
        void graph_end(bool success);
        void clear();
    };

    class GraphCutTensorCache {
        ggml_backend_t backend_;
        CachedTensors tensors_;
        // Consumer-side local copies for cross-device cut consumption (layer split).
        std::map<ggml_backend_t, CachedTensors> local_copies_;
        ggml_tensor* local_copy(ggml_backend_t consumer, const std::string& name, ggml_tensor* source);
        void invalidate_local_copies(const std::string& name);

    public:
        using BackendResolver = std::function<ggml_backend_t(const ggml_tensor*)>;

        explicit GraphCutTensorCache(ggml_backend_t backend)
            : backend_(backend) {}
        ggml_tensor* get(const std::string& name) const;
        // Cached tensor usable by a consumer on `consumer`: the shared entry when it already
        // lives on that device, otherwise a maintained local copy on the consumer's device.
        ggml_tensor* get_local(ggml_backend_t consumer, const std::string& name);
        size_t resident_bytes(ggml_backend_dev_t device) const;
        size_t estimate_output_bytes(ggml_cgraph* graph,
                                     const ggml_graph_cut::Segment& segment) const;
        static bool can_bind_output(ggml_backend_t backend, const ggml_tensor* tensor);
        bool bind_outputs(const std::unordered_set<const ggml_tensor*>& outputs,
                          CachedTensors* unused_outputs = nullptr,
                          const BackendResolver& backend_for_output = nullptr);
        ggml_status capture(ggml_cgraph* graph, const ggml_graph_cut::Segment& segment, const char* log_desc,
                            const BackendResolver& backend_for_output = nullptr);
        CachedTensors prune(const std::unordered_set<std::string>& keep_names);
        void clear() { tensors_.clear(); local_copies_.clear(); }
    };
}

#endif  // __SD_CORE_RUNNER_CACHE_H__
