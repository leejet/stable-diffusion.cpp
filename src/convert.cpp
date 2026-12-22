#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/util.h"
#include "model_io/gguf_io.h"
#include "model_io/safetensors_io.h"
#include "model_io/streaming_writer.h"
#include "model_loader.h"
#include "model_manager.h"
#include "name_conversion.h"
#include "runtime/imatrix.h"

struct TensorExportInfo {
    TensorStorage storage;
    ggml_type type;
    // GGML_TYPE_I8 as export type means a ComfyUI `int8_tensorwise` linear weight: the
    // I8 weight, its F32 per-row `.weight_scale` and the U8 `.comfy_quant` marker, with
    // ConvRot (regular Hadamard, groups of `convrot_group` input features) when the
    // input width allows it. Format: docs/guides/int8_convrot.md.
    int convrot_group = 0;
    size_t plan_index = 0;

    // A source tensor that is already I8 is copied as it is, not quantized again.
    bool is_int8() const { return type == GGML_TYPE_I8 && storage.type != GGML_TYPE_I8; }
};

static constexpr int INT8_CONVROT_GROUP = 256;

// --type i8 (alias int8_convrot) picks the linear weights inside the repeated
// transformer blocks, as ComfyUI's INT8 ConvRot checkpoints and the comfy-quants
// recipes do (qwen_image, flux2, ltx2: "*blocks.*", norms excluded). That includes the
// modulation weights of a block (img_mod, txt_mod); embedders, modulation outside the
// blocks and the input and output projections keep their source type. A
// `--tensor-type-rules` entry `<regex>=i8` selects other linear weights explicitly.
static bool int8_export_eligible(const TensorStorage& tensor_storage, bool explicit_rule) {
    const std::string& name = tensor_storage.name;
    if (tensor_storage.n_dims != 2 || !ends_with(name, ".weight") || tensor_storage.is_int8_tensorwise ||
        tensor_storage.w4_convrot_kind != 0 || tensor_storage.type == GGML_TYPE_I8 ||
        tensor_storage.ne[0] <= 0 || tensor_storage.ne[1] <= 0) {
        return false;
    }
    if (explicit_rule) {
        return true;
    }
    static const std::regex block_pattern("(^|[._])blocks\\.[0-9]+\\.");
    return std::regex_search(name, block_pattern) && !contains(name, "norm");
}

struct TensorExportJob {
    TensorExportInfo info;
    std::vector<uint8_t> data;
    std::string error;
    bool success = false;
};

// `<module>.weight.<n>` is a part of a weight the runtime registers as one fused tensor
// (qkv from separate to_q, to_k, to_v): returns `<module>.weight`, or "" for any other name.
static std::string split_weight_base(const std::string& name) {
    const size_t dot = name.rfind('.');
    if (dot == std::string::npos || dot + 1 == name.size() ||
        name.find_first_not_of("0123456789", dot + 1) != std::string::npos) {
        return "";
    }
    const std::string base = name.substr(0, dot);
    return ends_with(base, ".weight") ? base : "";
}

// Source names of every weight that the name conversion splits into parts, the first part
// and all the others. The runtime reads one scale for the whole fused weight, so such a
// group is not exported as INT8.
static std::set<std::string> find_split_weights(const String2TensorStorage& storage_map, SDVersion version) {
    std::set<std::string> bases;
    std::map<std::string, std::string> converted;
    for (const auto& kv : storage_map) {
        const std::string name = convert_tensor_name(kv.first, version);
        const std::string base = split_weight_base(name);
        if (!base.empty()) {
            bases.insert(base);
        }
        converted.emplace(kv.first, name);
    }
    std::set<std::string> result;
    for (const auto& kv : converted) {
        if (bases.count(kv.second) != 0 || !split_weight_base(kv.second).empty()) {
            result.insert(kv.first);
        }
    }
    return result;
}

static ggml_type get_export_tensor_type(ModelLoader& model_loader,
                                        const TensorStorage& tensor_storage,
                                        ggml_type type,
                                        const TensorTypeRules& tensor_type_rules,
                                        const std::set<std::string>& split_weights) {
    const std::string& name = tensor_storage.name;
    ggml_type tensor_type   = tensor_storage.type;
    ggml_type dst_type      = type;
    bool explicit_rule      = false;

    for (const auto& tensor_type_rule : tensor_type_rules) {
        std::regex pattern(tensor_type_rule.first);
        if (std::regex_search(name, pattern)) {
            dst_type      = tensor_type_rule.second;
            explicit_rule = true;
            break;
        }
    }

    if (dst_type == GGML_TYPE_I8) {
        if (split_weights.count(name) != 0) {
            return tensor_storage.type;
        }
        const bool convertible = explicit_rule || model_loader.tensor_should_be_converted(tensor_storage, GGML_TYPE_F16);
        return convertible && int8_export_eligible(tensor_storage, explicit_rule) ? GGML_TYPE_I8 : tensor_storage.type;
    }

    if (model_loader.tensor_should_be_converted(tensor_storage, dst_type)) {
        tensor_type = dst_type;
    }

    return tensor_type;
}

// ComfyUI's tensor-type rules name INT8 ConvRot `int8_convrot`; ggml's name is `i8`.
// Neither has a ggml to_float trait, so parse_tensor_type_rules would drop them.
static TensorTypeRules parse_export_tensor_type_rules(const std::string& tensor_type_rules) {
    TensorTypeRules result;
    std::string others;
    for (const auto& item : split_string(tensor_type_rules, ',')) {
        const auto pos = item.find('=');
        if (pos != std::string::npos && (item.substr(pos + 1) == "i8" || item.substr(pos + 1) == "int8_convrot")) {
            // Keep the rule order: the first matching rule wins.
            for (auto& rule : parse_tensor_type_rules(others)) {
                result.push_back(std::move(rule));
            }
            others.clear();
            result.emplace_back(item.substr(0, pos), GGML_TYPE_I8);
            continue;
        }
        others += (others.empty() ? "" : ",") + item;
    }
    for (auto& rule : parse_tensor_type_rules(others)) {
        result.push_back(std::move(rule));
    }
    return result;
}

static bool collect_tensors_for_export(ModelLoader& model_loader,
                                       ggml_type type,
                                       const TensorTypeRules& tensor_type_rules,
                                       std::vector<TensorExportInfo>& tensors) {
    tensors.clear();
    tensors.reserve(model_loader.get_tensor_storage_map().size());
    const std::set<std::string> split_weights =
        find_split_weights(model_loader.get_tensor_storage_map(), model_loader.get_sd_version());
    for (const auto& kv : model_loader.get_tensor_storage_map()) {
        const TensorStorage& tensor_storage = kv.second;
        TensorExportInfo info;
        info.storage = tensor_storage;
        info.type    = get_export_tensor_type(model_loader, tensor_storage, type, tensor_type_rules, split_weights);
        if (info.is_int8() && tensor_storage.ne[0] % INT8_CONVROT_GROUP == 0) {
            info.convrot_group = INT8_CONVROT_GROUP;
        }
        tensors.push_back(std::move(info));
    }
    size_t int8_count = 0, convrot_count = 0;
    for (const auto& info : tensors) {
        int8_count += info.is_int8() ? 1 : 0;
        convrot_count += info.convrot_group != 0 ? 1 : 0;
    }
    LOG_INFO("collected %zu tensors for export", tensors.size());
    if (int8_count > 0) {
        LOG_INFO("INT8 tensorwise: %zu linear weights, %zu of them with ConvRot H%d",
                 int8_count, convrot_count, INT8_CONVROT_GROUP);
        if (!split_weights.empty()) {
            LOG_INFO("%zu weights are parts of a fused weight and keep their source type", split_weights.size());
        }
    }
    return true;
}

static size_t export_tensor_nbytes(const TensorExportInfo& info) {
    TensorStorage output_storage = info.storage;
    // An INT8 weight is quantized from F32 rows into an I8 buffer; the budget counts both.
    output_storage.type = info.is_int8() ? GGML_TYPE_F32 : info.type;
    const size_t bytes  = static_cast<size_t>(output_storage.nbytes());
    return info.is_int8() ? bytes + bytes / 4 : bytes;
}

static std::string int8_marker_json(int convrot_group) {
    // Byte-identical to ComfyUI's own save path (json.dumps defaults, insertion order).
    if (convrot_group == 0) {
        return "{\"format\": \"int8_tensorwise\"}";
    }
    return "{\"format\": \"int8_tensorwise\", \"convrot\": true, \"convrot_groupsize\": " +
           std::to_string(convrot_group) + "}";
}

static std::string module_name_of_weight(const std::string& weight_name) {
    if (!ends_with(weight_name, ".weight")) {
        return weight_name;
    }
    return weight_name.substr(0, weight_name.size() - std::string(".weight").size());
}

// A weight with its own scale is stored scaled: its values alone are not the weight, and the
// scale written with the INT8 codes would take the same name.
static bool check_int8_weights_unscaled(const std::vector<TensorExportInfo>& tensors, std::string* error) {
    std::set<std::string> names;
    for (const auto& info : tensors) {
        names.insert(info.storage.name);
    }
    for (const auto& info : tensors) {
        if (!info.is_int8()) {
            continue;
        }
        // Loading a model renames .scale_weight to .weight_scale.
        for (const char* suffix : {".weight_scale", ".scale_weight"}) {
            const std::string scale_name = module_name_of_weight(info.storage.name) + suffix;
            if (names.count(scale_name) != 0) {
                *error = "tensor '" + info.storage.name + "' is scaled by '" + scale_name +
                         "': convert from the bf16, f16 or f32 checkpoint";
                return false;
            }
        }
    }
    return true;
}

// Per-output-row INT8 of one linear weight, after the optional ConvRot rotation, in
// F32: scale = amax / 127, code = round half to even (weight / scale), clamped to
// [-127, 127]. Measured against Comfy-Org's qwen_image_2.1_int8_convrot.safetensors
// from its bf16 source: this recipe gives 1 differing code of 16777216 in
// transformer_blocks.0.attn.to_q (the comfy-quants >= 0.2.15 bf16-math recipe: 9 %).
// The rotation is the runtime's own (sd_ggml_rotate_convrot), so weights and
// activations turn by the same matrix. `values` holds `rows` x `width` F32 values;
// it is rotated in place.
static bool quantize_int8_rows(float* values,
                               int64_t rows,
                               int64_t width,
                               int convrot_group,
                               int8_t* quant,
                               float* scales) {
    for (int64_t row = 0; row < rows; row++) {
        float* w = values + row * width;
        sd_ggml_rotate_convrot(w, width, convrot_group);
        float amax = 0.f;
        for (int64_t i = 0; i < width; i++) {
            // std::max drops a NaN, and the rotation spreads one over the whole row: check every value.
            if (!std::isfinite(w[i])) {
                return false;
            }
            amax = std::max(amax, std::fabs(w[i]));
        }
        const float scale = amax / 127.f;
        scales[row]       = scale;
        int8_t* q         = quant + row * width;
        for (int64_t i = 0; i < width; i++) {
            const float v = scale == 0.f ? 0.f : std::nearbyint(w[i] / scale);
            q[i]          = static_cast<int8_t>(std::clamp(v, -127.f, 127.f));
        }
    }
    return true;
}

static TensorWritePlan tensor_write_plan_from_export_info(const TensorExportInfo& info, const std::string& name) {
    TensorWritePlan plan;
    plan.name   = name;
    plan.type   = info.type;
    plan.n_dims = info.storage.n_dims;
    for (int i = 0; i < SD_MAX_DIMS; i++) {
        plan.ne[i] = info.storage.ne[i];
    }
    return plan;
}

static std::vector<TensorWritePlan> tensor_write_plans_from_export_infos(std::vector<TensorExportInfo>& tensors,
                                                                         bool convert_name,
                                                                         SDVersion version) {
    std::vector<TensorWritePlan> plans;
    plans.reserve(tensors.size());
    for (TensorExportInfo& info : tensors) {
        const std::string name = convert_name ? convert_tensor_name(info.storage.name, version) : info.storage.name;
        info.plan_index        = plans.size();
        plans.push_back(tensor_write_plan_from_export_info(info, name));
        if (!info.is_int8()) {
            continue;
        }
        const std::string module = module_name_of_weight(name);
        TensorWritePlan scale;
        scale.name   = module + ".weight_scale";
        scale.type   = GGML_TYPE_F32;
        scale.n_dims = 2;  // [out_features, 1], as ComfyUI writes it
        scale.ne[0]  = 1;
        scale.ne[1]  = info.storage.ne[1];
        plans.push_back(scale);
        TensorWritePlan marker;
        marker.name              = module + ".comfy_quant";
        marker.type              = GGML_TYPE_I8;
        marker.safetensors_dtype = "U8";
        marker.n_dims            = 1;
        marker.ne[0]             = static_cast<int64_t>(int8_marker_json(info.convrot_group).size());
        plans.push_back(marker);
    }
    return plans;
}

static bool preallocate_output_file(const std::string& output_path, uint64_t file_size, std::string* error) {
    if (file_size == 0) {
        return true;
    }

    std::fstream file(std::filesystem::u8path(output_path), std::ios::binary | std::ios::in | std::ios::out);
    if (!file.is_open()) {
        if (error != nullptr) {
            *error = "failed to open output file '" + output_path + "' for preallocation";
        }
        return false;
    }

    // This portable fallback sets the final file size. A platform-specific
    // posix_fallocate/ftruncate path can replace it later.
    file.seekp(static_cast<std::streamoff>(file_size - 1), std::ios::beg);
    file.put('\0');
    file.flush();
    if (!file) {
        if (error != nullptr) {
            *error = "failed to preallocate output file '" + output_path + "'";
        }
        return false;
    }
    return true;
}

static bool load_tensor_for_export(ModelLoader& model_loader, TensorExportJob& job) {
    // INT8 weights are read as F32 rows and quantized afterwards.
    const ggml_type load_type = job.info.is_int8() ? GGML_TYPE_F32 : job.info.type;
    size_t mem_size           = 1 * 1024 * 1024;
    mem_size += ggml_tensor_overhead();
    TensorStorage output_storage = job.info.storage;
    output_storage.type          = load_type;
    mem_size += static_cast<size_t>(output_storage.nbytes());

    ggml_context* ggml_ctx = ggml_init({mem_size, nullptr, false});
    if (ggml_ctx == nullptr) {
        job.error = "ggml_init failed for tensor '" + job.info.storage.name + "'";
        return false;
    }

    ggml_tensor* tensor = ggml_new_tensor(ggml_ctx, load_type, job.info.storage.n_dims, job.info.storage.ne);
    if (tensor == nullptr) {
        ggml_free(ggml_ctx);
        job.error = "ggml_new_tensor failed for tensor '" + job.info.storage.name + "'";
        return false;
    }
    ggml_set_name(tensor, job.info.storage.name.c_str());

    const size_t tensor_nbytes = ggml_nbytes(tensor);
    if (tensor_nbytes > 0 && !model_loader.load_tensor(job.info.storage, tensor)) {
        ggml_free(ggml_ctx);
        job.error = "failed to load tensor '" + job.info.storage.name + "'";
        return false;
    }

    job.data.resize(tensor_nbytes);
    if (tensor_nbytes > 0) {
        memcpy(job.data.data(), tensor->data, tensor_nbytes);
    }
    ggml_free(ggml_ctx);
    return true;
}

static bool export_tensor_from_memory(const TensorExportInfo& info,
                                      const std::map<std::string, ggml_tensor*>& mem,
                                      SDVersion version,
                                      std::vector<uint8_t>& out) {
    auto found = mem.find(info.storage.name);
    if (found == mem.end() || found->second == nullptr || found->second->data == nullptr) {
        return false;
    }
    const TensorStorage& storage = info.storage;
    // INT8: the F32 rows only; export_tensor_nbytes also budgets the I8 output.
    out.resize(info.is_int8() ? static_cast<size_t>(storage.nelements()) * sizeof(float) : export_tensor_nbytes(info));
    if (out.size() > 0) {
        std::vector<float> imatrix;
        if (!info.is_int8()) {
            imatrix = get_imatrix_collector().get_values(convert_tensor_name(info.storage.name, version));
        }
        convert_tensor(found->second->data,
                       found->second->type,
                       out.data(),
                       info.is_int8() ? GGML_TYPE_F32 : info.type,
                       (int)(storage.nelements() / storage.ne[0]),
                       (int)storage.ne[0],
                       std::move(imatrix));
    }
    return true;
}

// Quantizes the F32 rows in `job.data` and writes the I8 weight, the scale and the marker.
static bool write_int8_export(const StreamingModelWriter& writer,
                              std::ostream& output,
                              TensorExportJob& job,
                              std::string* error) {
    const TensorExportInfo& info = job.info;
    const int64_t width          = info.storage.ne[0];
    const int64_t rows           = info.storage.ne[1];
    std::vector<int8_t> quant(static_cast<size_t>(width * rows));
    std::vector<float> scales(static_cast<size_t>(rows));
    if (!quantize_int8_rows(reinterpret_cast<float*>(job.data.data()), rows, width, info.convrot_group,
                            quant.data(), scales.data())) {
        *error = "tensor '" + info.storage.name + "' has a non-finite value; INT8 needs finite weights";
        return false;
    }
    const std::string marker = int8_marker_json(info.convrot_group);
    return writer.write_tensor(output, info.plan_index, reinterpret_cast<const uint8_t*>(quant.data()), quant.size(), error) &&
           writer.write_tensor(output, info.plan_index + 1, reinterpret_cast<const uint8_t*>(scales.data()),
                               scales.size() * sizeof(float), error) &&
           writer.write_tensor(output, info.plan_index + 2, reinterpret_cast<const uint8_t*>(marker.data()), marker.size(), error);
}

static bool stream_tensor_data(ModelLoader& model_loader,
                               const std::string& output_path,
                               const std::vector<TensorExportInfo>& tensors,
                               const StreamingModelWriter& writer,
                               int n_threads,
                               const std::map<std::string, ggml_tensor*>* mem,
                               std::string* error) {
    n_threads = n_threads > 0 ? n_threads : sd_get_num_physical_cores();
    n_threads = std::max(1, n_threads);
    LOG_INFO("streaming convert with %d threads", n_threads);

    const SDVersion version = model_loader.get_sd_version();

    int64_t start_time       = ggml_time_ms();
    uint64_t bytes_written   = 0;
    size_t tensors_written   = 0;
    size_t next_tensor_index = 0;
    bool failed              = false;
    std::string failure;

    const size_t memory_budget = 1024ull * 1024ull * 1024ull;
    size_t reserved_bytes      = 0;

    std::mutex work_mutex;
    std::mutex progress_mutex;
    std::condition_variable memory_cv;
    std::vector<std::thread> workers;
    workers.reserve(n_threads);

    auto reserve_memory = [&](size_t bytes) -> bool {
        std::unique_lock<std::mutex> lock(work_mutex);
        memory_cv.wait(lock, [&]() {
            return failed || reserved_bytes == 0 || reserved_bytes + bytes <= memory_budget;
        });
        if (failed) {
            return false;
        }
        reserved_bytes += bytes;
        return true;
    };

    auto release_memory = [&](size_t bytes) {
        {
            std::lock_guard<std::mutex> lock(work_mutex);
            reserved_bytes -= std::min(reserved_bytes, bytes);
        }
        memory_cv.notify_all();
    };

    auto fail = [&](const std::string& message) {
        {
            std::lock_guard<std::mutex> lock(work_mutex);
            if (!failed) {
                failed  = true;
                failure = message;
            }
        }
        memory_cv.notify_all();
    };

    for (int worker = 0; worker < n_threads; worker++) {
        workers.emplace_back([&]() {
            std::fstream output_file(std::filesystem::u8path(output_path), std::ios::binary | std::ios::in | std::ios::out);
            if (!output_file.is_open()) {
                fail("failed to open output file '" + output_path + "' for tensor writing");
                return;
            }

            while (true) {
                size_t tensor_index = 0;
                {
                    std::lock_guard<std::mutex> lock(work_mutex);
                    if (failed || next_tensor_index >= tensors.size()) {
                        return;
                    }
                    tensor_index = next_tensor_index++;
                }

                const size_t tensor_bytes = export_tensor_nbytes(tensors[tensor_index]);
                if (!reserve_memory(tensor_bytes)) {
                    return;
                }

                TensorExportJob job;
                job.info = tensors[tensor_index];
                try {
                    job.success = (mem != nullptr) && export_tensor_from_memory(job.info, *mem, version, job.data);
                    if (!job.success) {
                        job.success = load_tensor_for_export(model_loader, job);
                    }
                } catch (const std::exception& e) {
                    job.error   = e.what();
                    job.success = false;
                }

                if (!job.success) {
                    release_memory(tensor_bytes);
                    fail(job.error.empty() ? "streaming conversion failed" : job.error);
                    return;
                }

                std::string write_error;
                bool written = false;
                try {
                    written = job.info.is_int8()
                                  ? write_int8_export(writer, output_file, job, &write_error)
                                  : writer.write_tensor(output_file,
                                                        job.info.plan_index,
                                                        job.data.empty() ? nullptr : job.data.data(),
                                                        job.data.size(),
                                                        &write_error);
                } catch (const std::exception& e) {
                    write_error = e.what();
                }
                if (!written) {
                    release_memory(tensor_bytes);
                    fail(write_error.empty() ? "streaming conversion write failed" : write_error);
                    return;
                }

                {
                    std::lock_guard<std::mutex> lock(progress_mutex);
                    bytes_written += job.data.size();
                    tensors_written++;
                    float elapsed_seconds = (ggml_time_ms() - start_time) / 1000.0f;
                    pretty_bytes_progress(static_cast<int>(tensors_written),
                                          static_cast<int>(tensors.size()),
                                          bytes_written,
                                          elapsed_seconds);
                }
                release_memory(tensor_bytes);
            }
        });
    }

    for (auto& worker : workers) {
        worker.join();
    }
    sd::console_progress_newline();
    if (failed) {
        if (error != nullptr) {
            *error = failure;
        }
        return false;
    }
    LOG_INFO("streaming conversion completed, taking %.2fs", (ggml_time_ms() - start_time) / 1000.f);
    return true;
}

static bool write_model_file_streaming(ModelLoader& model_loader,
                                       const std::string& output_path,
                                       std::vector<TensorExportInfo>& tensors,
                                       StreamingModelWriter& writer,
                                       int n_threads,
                                       bool convert_name,
                                       const std::map<std::string, ggml_tensor*>* mem,
                                       std::string* error) {
    std::vector<TensorWritePlan> plans = tensor_write_plans_from_export_infos(tensors, convert_name, model_loader.get_sd_version());
    std::set<std::string> output_names;
    for (const auto& plan : plans) {
        if (!output_names.insert(plan.name).second) {
            if (error != nullptr) {
                *error = "duplicate output tensor name '" + plan.name + "'";
            }
            return false;
        }
    }
    if (!writer.write_metadata(output_path, plans, error)) {
        return false;
    }
    if (!preallocate_output_file(output_path, writer.file_size(), error)) {
        return false;
    }
    model_loader.process_model_files(false, false);
    return stream_tensor_data(model_loader, output_path, tensors, writer, n_threads, mem, error);
}

static bool init_convert_path(ModelLoader& model_loader, const char* path, const char* prefix, bool& loaded_any) {
    if (path == nullptr || strlen(path) == 0) {
        return true;
    }
    if (!model_loader.init_from_file(path, prefix)) {
        LOG_ERROR("init model loader from file failed: '%s'", path);
        return false;
    }
    loaded_any = true;
    return true;
}

static bool export_loaded_model(ModelLoader& model_loader,
                                const char* output_path,
                                sd_type_t output_type,
                                const char* tensor_type_rules,
                                int n_threads,
                                bool convert_name,
                                const std::map<std::string, ggml_tensor*>* mem = nullptr) {
    ggml_type type             = sd_type_to_ggml_type(output_type);
    bool output_is_safetensors = ends_with(output_path, ".safetensors");
    TensorTypeRules type_rules = parse_export_tensor_type_rules(SAFE_STR(tensor_type_rules));

    std::vector<TensorExportInfo> tensors;
    bool success = collect_tensors_for_export(model_loader, type, type_rules, tensors);
    std::string error;
    if (success && !output_is_safetensors &&
        (type == GGML_TYPE_I8 ||
         std::any_of(tensors.begin(), tensors.end(), [](const TensorExportInfo& info) { return info.is_int8(); }))) {
        error   = "INT8 ConvRot (--type i8) is a safetensors format: give an output path ending in .safetensors";
        success = false;
    }
    if (success && output_is_safetensors) {
        for (const auto& info : tensors) {
            if (info.storage.type == GGML_TYPE_I8) {
                error   = "tensor '" + info.storage.name + "' is already INT8: convert from the bf16, f16 or f32 checkpoint";
                success = false;
                break;
            }
        }
        success = success && check_int8_weights_unscaled(tensors, &error);
    }
    if (success) {
        std::unique_ptr<StreamingModelWriter> writer;
        if (output_is_safetensors) {
            writer = std::make_unique<SafetensorsStreamingWriter>();
        } else {
            writer = std::make_unique<GGUFStreamingWriter>();
        }
        success = write_model_file_streaming(model_loader, output_path, tensors, *writer, n_threads, convert_name, mem, &error);
    }

    if (!success && !error.empty()) {
        LOG_ERROR("%s", error.c_str());
    }

    return success;
}

static bool has_active_loras(const sd_lora_t* loras, int lora_count) {
    if (loras == nullptr) {
        return false;
    }
    for (int i = 0; i < lora_count; i++) {
        if (loras[i].multiplier != 0.0f) {
            return true;
        }
    }
    return false;
}

static std::vector<ModelManager::LoraSpec> build_lora_specs(const sd_lora_t* loras, int lora_count) {
    std::vector<ModelManager::LoraSpec> specs;
    specs.reserve(lora_count);
    for (int i = 0; i < lora_count; i++) {
        ModelManager::LoraSpec spec;
        spec.path          = loras[i].path != nullptr ? loras[i].path : "";
        spec.multiplier    = loras[i].multiplier;
        spec.is_high_noise = loras[i].is_high_noise;
        spec.required      = true;
        specs.push_back(std::move(spec));
    }
    return specs;
}

static ModelComponent component_for_tensor_name(const std::string& name) {
    if (starts_with(name, "text_encoders.") || starts_with(name, "cond_stage_model.")) {
        return ModelComponent::Conditioner;
    }
    if (starts_with(name, "model.high_noise_diffusion_model.")) {
        return ModelComponent::HighNoiseDiffusion;
    }
    if (starts_with(name, "model.diffusion_model.")) {
        return ModelComponent::Diffusion;
    }
    if (starts_with(name, "vae.") || starts_with(name, "first_stage_model.")) {
        return ModelComponent::VAE;
    }
    return ModelComponent::Diffusion;
}

static bool load_model_into_memory(ModelLoader& model_loader,
                                   const sd_lora_t* loras,
                                   int lora_count,
                                   int n_threads,
                                   ModelManager& manager,
                                   ggml_backend_t cpu,
                                   ggml_context* ctx,
                                   std::map<std::string, ggml_tensor*>& mem,
                                   std::vector<ggml_tensor*>& all_tensors,
                                   ggml_type output_type,
                                   const TensorTypeRules& type_rules) {
    const String2TensorStorage& storage_map = model_loader.get_tensor_storage_map();
    if (storage_map.empty()) {
        LOG_ERROR("no tensors to load into memory for convert");
        return false;
    }

    const SDVersion version                   = model_loader.get_sd_version();
    const std::set<std::string> split_weights = find_split_weights(storage_map, version);
    ModelLoader merge_loader                  = model_loader;
    merge_loader.convert_tensors_name();

    std::map<ModelComponent, std::map<std::string, ggml_tensor*>> groups;
    size_t total_bytes = 0;
    for (const auto& [name, storage] : storage_map) {
        ggml_type load_type         = storage.type;
        const ggml_type export_type = get_export_tensor_type(model_loader, storage, output_type, type_rules, split_weights);
        const bool quant_src        = ggml_is_quantized(storage.type);
        const bool quant_dst        = ggml_is_quantized(export_type);
        const bool half_src         = storage.type == GGML_TYPE_F16 || storage.type == GGML_TYPE_BF16;
        if (export_type == GGML_TYPE_I8 && storage.type != GGML_TYPE_I8) {
            // INT8 is quantized from the merged weight in F32; a stored I8 tensor is copied.
            load_type = GGML_TYPE_F32;
        } else if (quant_src && quant_dst) {
            load_type = GGML_TYPE_F16;
        } else if (quant_src) {
            load_type = export_type;
        } else if (storage.type == GGML_TYPE_F32 || export_type == GGML_TYPE_F32 ||
                   (half_src && export_type != storage.type)) {
            // LoRA deltas can be smaller than half an F16/BF16 ulp of the weight. Merge in F32
            // when the export converts the tensor again, so the merged weight is rounded once.
            load_type = GGML_TYPE_F32;
        }
        ggml_tensor* tensor = ggml_new_tensor(ctx, load_type, storage.n_dims, storage.ne);
        if (tensor == nullptr) {
            LOG_ERROR("failed to create tensor '%s' for in-memory convert", name.c_str());
            return false;
        }
        const std::string merge_name = convert_tensor_name(name, version);
        auto& group                  = groups[component_for_tensor_name(merge_name)];
        if (!group.emplace(merge_name, tensor).second) {
            LOG_ERROR("duplicate tensor name '%s' after name conversion", merge_name.c_str());
            return false;
        }
        mem[name] = tensor;
        all_tensors.push_back(tensor);
        total_bytes += ggml_nbytes(tensor);
    }
    LOG_INFO("loading %zu tensors (%.2f GB) into memory for convert",
             all_tensors.size(), total_bytes / (1024.0 * 1024.0 * 1024.0));

    manager.set_n_threads(n_threads);
    manager.set_enable_mmap(false);
    if (!manager.set_loader(std::move(merge_loader))) {
        LOG_ERROR("failed to set model loader for in-memory convert");
        return false;
    }

    for (const auto& [component, tensors] : groups) {
        if (!manager.register_param_tensors(component, tensors, ModelManager::ResidencyMode::ParamBackend, cpu, cpu)) {
            LOG_ERROR("failed to register %s tensors for in-memory convert", model_component_name(component));
            return false;
        }
    }

    std::vector<ModelManager::LoraSpec> lora_specs = build_lora_specs(loras, lora_count);
    if (!manager.prepare_lora_sources(lora_specs)) {
        LOG_ERROR("failed to prepare LoRA sources for convert");
        return false;
    }
    if (!manager.set_loras(lora_specs, version)) {
        LOG_ERROR("failed to set LoRAs for convert");
        return false;
    }
    if (manager.residency().prepare(all_tensors) != sd::AllocStatus::Success) {
        LOG_ERROR("failed to load model into memory for convert");
        return false;
    }

    return true;
}

static bool convert_model_in_memory(ModelLoader& model_loader,
                                    const char* output_path,
                                    sd_type_t output_type,
                                    const char* tensor_type_rules,
                                    bool convert_name,
                                    int n_threads,
                                    const sd_lora_t* loras,
                                    int lora_count) {
    auto cpu = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>(sd_backend_cpu_init(), ggml_backend_free);
    if (cpu == nullptr) {
        LOG_ERROR("failed to init CPU backend for in-memory convert");
        return false;
    }

    ggml_init_params ctx_params;
    ctx_params.mem_size   = model_loader.get_tensor_storage_map().size() * ggml_tensor_overhead();
    ctx_params.mem_buffer = nullptr;
    ctx_params.no_alloc   = true;
    ggml_context* ctx     = ggml_init(ctx_params);
    if (ctx == nullptr) {
        LOG_ERROR("ggml_init failed for in-memory convert");
        return false;
    }

    ggml_type type             = sd_type_to_ggml_type(output_type);
    TensorTypeRules type_rules = parse_export_tensor_type_rules(SAFE_STR(tensor_type_rules));

    std::vector<ggml_tensor*> all_tensors;
    std::map<std::string, ggml_tensor*> mem;
    bool success = false;
    {
        // The manager owns the buffers backing `mem` and must outlive the export; it is
        // destroyed (freeing those buffers) before the tensor context is freed below.
        ModelManager manager;
        if (load_model_into_memory(model_loader, loras, lora_count, n_threads, manager, cpu.get(), ctx, mem, all_tensors, type, type_rules)) {
            success = export_loaded_model(model_loader, output_path, output_type, tensor_type_rules, n_threads, convert_name, &mem);
        }
    }
    ggml_free(ctx);
    return success;
}

bool convert_with_components(const char* model_path,
                             const char* clip_l_path,
                             const char* clip_g_path,
                             const char* t5xxl_path,
                             const char* diffusion_model_path,
                             const char* vae_path,
                             const char* output_path,
                             sd_type_t output_type,
                             const char* tensor_type_rules,
                             bool convert_name,
                             int n_threads,
                             const sd_lora_t* loras,
                             int lora_count) {
    if (!validate_tensor_types(output_type, tensor_type_rules)) {
        return false;
    }

    if (loras != nullptr) {
        for (int i = 0; i < lora_count; i++) {
            LOG_INFO("lora %d: '%s' (multiplier %.2f%s)",
                     i + 1, loras[i].path != nullptr ? loras[i].path : "",
                     loras[i].multiplier,
                     loras[i].is_high_noise ? ", high noise" : "");
        }
    }

    ModelLoader model_loader;
    bool loaded_any = false;

    if (!init_convert_path(model_loader, model_path, "", loaded_any) ||
        !init_convert_path(model_loader, clip_l_path, "text_encoders.clip_l.transformer.", loaded_any) ||
        !init_convert_path(model_loader, clip_g_path, "text_encoders.clip_g.transformer.", loaded_any) ||
        !init_convert_path(model_loader, t5xxl_path, "text_encoders.t5xxl.transformer.", loaded_any) ||
        !init_convert_path(model_loader, diffusion_model_path, "model.diffusion_model.", loaded_any) ||
        !init_convert_path(model_loader, vae_path, "vae.", loaded_any)) {
        return false;
    }

    if (!loaded_any) {
        LOG_ERROR("no input model path provided for convert");
        return false;
    }

    if (has_active_loras(loras, lora_count)) {
        LOG_INFO("loading the full model into memory to apply LoRAs");
        return convert_model_in_memory(model_loader, output_path, output_type, tensor_type_rules, convert_name, n_threads,
                                       loras, lora_count);
    }

    if (convert_name) {
        model_loader.convert_tensors_name();
    }

    return export_loaded_model(model_loader, output_path, output_type, tensor_type_rules, n_threads, false, nullptr);
}

bool convert(const char* input_path,
             const char* vae_path,
             const char* output_path,
             sd_type_t output_type,
             const char* tensor_type_rules,
             bool convert_name) {
    return convert_with_components(input_path,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   vae_path,
                                   output_path,
                                   output_type,
                                   tensor_type_rules,
                                   convert_name,
                                   0,
                                   nullptr,
                                   0);
}
