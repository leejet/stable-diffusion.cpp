#include "core/runner_cache.h"

#include <algorithm>
#include <iterator>
#include <unordered_set>

#include "core/ggml_extend_backend.h"
#include "core/ggml_graph_cut.h"
#include "core/util.h"
#include "ggml-alloc.h"

namespace sd {
    static std::unordered_set<const ggml_tensor*> cache_graph_tensors(ggml_cgraph* graph) {
        std::unordered_set<const ggml_tensor*> tensors;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            tensors.insert(ggml_graph_node(graph, i));
        }
        for (int i = 0; i < ggml_graph_cut::leaf_count(graph); ++i) {
            tensors.insert(ggml_graph_cut::leaf_tensor(graph, i));
        }
        return tensors;
    }

    CachedTensor::~CachedTensor() {
        ggml_backend_buffer_free(buffer);
        ggml_free(context);
    }

    std::unique_ptr<CachedTensor> CachedTensor::allocate(ggml_backend_t backend, const std::string& name, ggml_tensor* source, bool reuse_only) {
        auto entry     = std::make_unique<CachedTensor>();
        entry->context = ggml_init({2 * ggml_tensor_overhead(), nullptr, true});
        if (entry->context == nullptr) {
            return nullptr;
        }
        entry->tensor = ggml_dup_tensor(entry->context, source);
        // Cut views are rebound with their original strides and offsets.
        std::copy(std::begin(source->nb), std::end(source->nb), std::begin(entry->tensor->nb));
        ggml_set_name(entry->tensor, name.c_str());
        if (reuse_only) {
            auto buft = ggml_backend_get_default_buffer_type(backend);
            if (buft == nullptr) {
                return nullptr;
            }
            const auto bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, entry->tensor), ggml_backend_buft_get_alignment(buft));
            entry->buffer    = sd_backend_try_alloc_buffer_from_cache(buft, bytes);
            if (entry->buffer == nullptr) {
                return nullptr;
            }
            auto allocator = ggml_tallocr_new(entry->buffer);
            if (ggml_tallocr_alloc(&allocator, entry->tensor) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
        } else {
            entry->buffer = ggml_backend_alloc_ctx_tensors(entry->context, backend);
        }
        if (entry->buffer == nullptr) {
            return nullptr;
        }
        return entry;
    }

    std::unique_ptr<CachedTensor> CachedTensor::copy(ggml_backend_t backend,
                                                     const std::string& name,
                                                     ggml_tensor* source,
                                                     ggml_status& status) {
        status = GGML_STATUS_FAILED;
        if (ggml_graph_cut::tensor_buffer(source) == nullptr) {
            return nullptr;
        }
        status     = GGML_STATUS_ALLOC_FAILED;
        auto entry = allocate(backend, name, source);
        if (entry == nullptr) {
            return nullptr;
        }
        if (source->view_src != nullptr || !ggml_is_contiguous(source) || source->buffer == nullptr) {
            std::vector<uint8_t> data(ggml_nbytes(source));
            ggml_backend_tensor_get(source, data.data(), 0, data.size());
            ggml_backend_tensor_set(entry->tensor, data.data(), 0, data.size());
        } else {
            ggml_backend_tensor_copy(source, entry->tensor);
        }
        status = GGML_STATUS_SUCCESS;
        return entry;
    }

    static ggml_tensor* cached_tensor(const CachedTensors& tensors, const std::string& name) {
        auto entry = tensors.find(name);
        return entry == tensors.end() ? nullptr : entry->second->tensor;
    }

    static size_t resident_bytes(const CachedTensors& tensors, ggml_backend_dev_t device) {
        size_t bytes = 0;
        for (const auto& entry : tensors) {
            auto buffer = entry.second->buffer;
            if (!ggml_backend_buffer_is_host(buffer) &&
                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer)) == device) {
                const size_t size = ggml_backend_buffer_get_size(buffer);
                bytes             = size > SIZE_MAX - bytes ? SIZE_MAX : bytes + size;
            }
        }
        return bytes;
    }

    ggml_tensor* RunnerCache::get(const std::string& name) const {
        return cached_tensor(committed_, name);
    }

    void RunnerCache::stage(const std::string& name, ggml_tensor* tensor) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
            outputs_[name] = tensor;
        }
    }

    size_t RunnerCache::pending_bytes(ggml_cgraph* graph) const {
        if (outputs_.empty()) {
            return 0;
        }
        auto tensors = cache_graph_tensors(graph);
        auto buft    = ggml_backend_get_default_buffer_type(backend_);
        size_t bytes = 0;
        for (const auto& output : outputs_) {
            if (pending_.count(output.first) || !tensors.count(output.second)) {
                continue;
            }
            const size_t size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, output.second),
                                         ggml_backend_buft_get_alignment(buft));
            bytes             = size > SIZE_MAX - bytes ? SIZE_MAX : bytes + size;
        }
        return bytes;
    }

    size_t RunnerCache::resident_bytes(ggml_backend_dev_t device) const {
        const size_t committed = sd::resident_bytes(committed_, device);
        const size_t pending   = sd::resident_bytes(pending_, device);
        return pending > SIZE_MAX - committed ? SIZE_MAX : committed + pending;
    }

    ggml_status RunnerCache::capture(ggml_cgraph* graph) {
        if (outputs_.empty()) {
            return GGML_STATUS_SUCCESS;
        }
        const auto tensors = cache_graph_tensors(graph);
        for (const auto& output : outputs_) {
            if (pending_.count(output.first) || !tensors.count(output.second)) {
                continue;
            }
            GGML_ASSERT(ggml_is_contiguous(output.second));
            ggml_status status;
            auto entry = CachedTensor::copy(backend_, output.first, output.second, status);
            if (entry == nullptr) {
                return status;
            }
            pending_[output.first] = std::move(entry);
        }
        ggml_backend_synchronize(backend_);
        return GGML_STATUS_SUCCESS;
    }

    void RunnerCache::graph_end(bool success) {
        // Graph inputs can still reference the previous generation until graph end.
        if (success) {
            for (auto& entry : pending_) {
                committed_[entry.first] = std::move(entry.second);
            }
        }
        pending_.clear();
        outputs_.clear();
    }

    void RunnerCache::clear() {
        graph_end(false);
        committed_.clear();
    }

    ggml_tensor* GraphCutTensorCache::get(const std::string& name) const {
        return cached_tensor(tensors_, name);
    }

    ggml_tensor* GraphCutTensorCache::local_copy(ggml_backend_t consumer, const std::string& name, ggml_tensor* source) {
        auto& per_backend = local_copies_[consumer];
        auto found        = per_backend.find(name);
        if (found != per_backend.end()) {
            return found->second->tensor;
        }
        ggml_status status;
        auto entry = CachedTensor::copy(consumer, name, source, status);
        if (entry == nullptr || status != GGML_STATUS_SUCCESS) {
            LOG_ERROR("graph cut cache failed to copy tensor to consumer backend: %s", name.c_str());
            per_backend.erase(name);
            return nullptr;
        }
        ggml_tensor* result = entry->tensor;
        per_backend[name]   = std::move(entry);
        return result;
    }

    ggml_tensor* GraphCutTensorCache::get_local(ggml_backend_t consumer, const std::string& name) {
        ggml_tensor* tensor = get(name);
        if (tensor == nullptr || consumer == nullptr) {
            return tensor;
        }
        ggml_backend_buffer_t buffer = ggml_graph_cut::tensor_buffer(tensor);
        if (buffer == nullptr) {
            return tensor;
        }
        ggml_backend_dev_t source_device   = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buffer));
        ggml_backend_dev_t consumer_device = ggml_backend_get_device(consumer);
        if (source_device == nullptr || source_device == consumer_device) {
            return tensor;
        }
        return local_copy(consumer, name, tensor);
    }

    void GraphCutTensorCache::invalidate_local_copies(const std::string& name) {
        for (auto& per_backend : local_copies_) {
            per_backend.second.erase(name);
        }
    }

    size_t GraphCutTensorCache::resident_bytes(ggml_backend_dev_t device) const {
        size_t bytes = sd::resident_bytes(tensors_, device);
        for (const auto& per_backend : local_copies_) {
            bytes += sd::resident_bytes(per_backend.second, device);
        }
        return bytes;
    }

    bool GraphCutTensorCache::can_bind_output(ggml_backend_t backend, const ggml_tensor* tensor) {
        return tensor != nullptr && tensor->view_src == nullptr && tensor->op != GGML_OP_NONE &&
               ggml_is_contiguous(tensor) && ggml_backend_supports_op(backend, tensor);
    }

    bool GraphCutTensorCache::bind_outputs(const std::unordered_set<const ggml_tensor*>& outputs,
                                           CachedTensors* unused_outputs,
                                           const BackendResolver& backend_for_output) {
        for (const ggml_tensor* output : outputs) {
            auto tensor       = const_cast<ggml_tensor*>(output);
            const auto cached = get(tensor->name);
            if (cached != nullptr && tensor->buffer == cached->buffer && tensor->data == cached->data) {
                continue;
            }
            ggml_backend_t target = backend_for_output ? backend_for_output(tensor) : nullptr;
            if (target == nullptr) {
                target = backend_;
            }
            std::unique_ptr<CachedTensor> entry;
            if (unused_outputs != nullptr) {
                const auto target_device = ggml_backend_get_device(target);
                auto match               = std::find_if(unused_outputs->begin(), unused_outputs->end(), [&](const auto& item) {
                    const auto* previous = item.second->tensor;
                    return tensor->type == previous->type && ggml_are_same_shape(tensor, previous) &&
                           std::equal(std::begin(tensor->nb), std::end(tensor->nb), std::begin(previous->nb)) &&
                           ggml_backend_buft_get_device(ggml_backend_buffer_get_type(item.second->buffer)) == target_device;
                });
                if (match != unused_outputs->end()) {
                    entry = std::move(match->second);
                    unused_outputs->erase(match);
                    ggml_set_name(entry->tensor, tensor->name);
                }
            }
            if (entry == nullptr) {
                entry = CachedTensor::allocate(target, tensor->name, tensor, unused_outputs != nullptr);
            }
            if (entry == nullptr) {
                if (unused_outputs != nullptr) {
                    continue;
                }
                return false;
            }
            tensor->buffer         = entry->tensor->buffer;
            tensor->data           = entry->tensor->data;
            tensor->extra          = entry->tensor->extra;
            invalidate_local_copies(tensor->name);
            tensors_[tensor->name] = std::move(entry);
        }
        return true;
    }

    size_t GraphCutTensorCache::estimate_output_bytes(
        ggml_cgraph* graph,
        const ggml_graph_cut::Segment& segment) const {
        ggml_backend_buffer_type_t buffer_type =
            ggml_backend_get_default_buffer_type(backend_);
        if (buffer_type == nullptr) {
            return SIZE_MAX;
        }
        const size_t alignment = ggml_backend_buft_get_alignment(buffer_type);
        size_t total_size      = 0;
        for (size_t output_idx = 0; output_idx < segment.output_node_indices.size(); ++output_idx) {
            ggml_tensor* output = ggml_graph_cut::output_tensor(graph, segment, output_idx);
            if (output == nullptr || !ggml_graph_cut::is_graph_cut_tensor(output) ||
                !segment.future_cut_names.count(output->name)) {
                continue;
            }
            const ggml_tensor* cached = get(output->name);
            if (cached != nullptr && output->buffer == cached->buffer && output->data == cached->data) {
                continue;
            }
            ggml_tensor* source      = ggml_graph_cut::cache_source_tensor(output);
            const size_t tensor_size = GGML_PAD(
                ggml_backend_buft_get_alloc_size(buffer_type, source), alignment);
            total_size = tensor_size > SIZE_MAX - total_size ? SIZE_MAX : total_size + tensor_size;
        }
        return total_size;
    }

    CachedTensors GraphCutTensorCache::prune(const std::unordered_set<std::string>& keep_names) {
        CachedTensors unused_outputs;
        for (auto it = tensors_.begin(); it != tensors_.end();) {
            auto current = it++;
            if (!keep_names.count(current->first)) {
                unused_outputs.insert(tensors_.extract(current));
            }
        }
        for (auto& per_backend : local_copies_) {
            for (auto it = per_backend.second.begin(); it != per_backend.second.end();) {
                it = keep_names.count(it->first) ? std::next(it) : per_backend.second.erase(it);
            }
        }
        return unused_outputs;
    }

    ggml_status GraphCutTensorCache::capture(ggml_cgraph* graph,
                                             const ggml_graph_cut::Segment& segment,
                                             const char* log_desc,
                                             const BackendResolver& backend_for_output) {
        size_t copied_bytes = 0;
        size_t copied_count = 0;
        for (int index : segment.output_node_indices) {
            auto output = ggml_graph_node(graph, index);
            if (!ggml_graph_cut::is_graph_cut_tensor(output) ||
                !segment.future_cut_names.count(output->name)) {
                continue;
            }
            const ggml_tensor* cached = get(output->name);
            if (cached != nullptr && output->buffer == cached->buffer && output->data == cached->data) {
                continue;
            }
            ggml_backend_t target = backend_for_output ? backend_for_output(output) : nullptr;
            if (target == nullptr) {
                target = backend_;
            }
            ggml_status status;
            auto entry = CachedTensor::copy(target, output->name, ggml_graph_cut::cache_source_tensor(output), status);
            if (entry == nullptr) {
                LOG_ERROR("%s failed to capture graph cut tensor: %s", log_desc, output->name);
                return status;
            }
            const size_t size = ggml_backend_buffer_get_size(entry->buffer);
            copied_bytes      = size > SIZE_MAX - copied_bytes ? SIZE_MAX : copied_bytes + size;
            ++copied_count;
            invalidate_local_copies(output->name);
            tensors_[output->name] = std::move(entry);
        }
        ggml_backend_synchronize(backend_);
        if (copied_count > 0) {
            LOG_DEBUG("%s graph cut cache added %6.2f MB (%zu tensors)",
                      log_desc, copied_bytes / (1024.f * 1024.f), copied_count);
        }
        return GGML_STATUS_SUCCESS;
    }
}
