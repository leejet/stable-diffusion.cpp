#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <regex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "conditioning/conditioner.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/util.h"
#include "dgl/models/component_builders.h"
#include "dgl/models/component_sources.h"
#include "model/diffusion/model.hpp"
#include "model/vae/vae.hpp"
#include "model_io/gguf_io.h"
#include "model_io/int8_export.h"
#include "model_io/safetensors_io.h"
#include "model_io/streaming_writer.h"
#include "model_loader.h"
#include "model_manager.h"
#include "name_conversion.h"
#include "runtime/imatrix.h"

enum class ExportQuant {
    None,  // the tensor is converted to `output_type` or copied
    Int8,  // ComfyUI int8_tensorwise: weight, `.weight_scale` and `.comfy_quant` (model_io/int8_export.h)
};

// One source tensor of the export. The export plan is built once (build_export_plan) and
// shared by the streaming writer and the LoRA merge.
struct ExportEntry {
    TensorStorage storage;  // storage.name is the source name
    std::string output_name;
    ggml_type load_type   = GGML_TYPE_F32;  // type the data is read in before it is written or quantized
    ggml_type output_type = GGML_TYPE_F32;  // type of the tensor in the output file
    ExportQuant quant     = ExportQuant::None;
    int convrot_group     = 0;  // Int8: rotation group, 0 for none
    size_t output_index   = 0;  // position of the tensor in ExportPlan::outputs
    Int8Outputs int8;           // Int8: positions of weight, scale and marker in ExportPlan::outputs
};

struct ExportPlan {
    std::vector<ExportEntry> entries;
    std::vector<TensorWritePlan> outputs;
    bool safetensors_output = false;
};

struct TensorExportJob {
    ExportEntry entry;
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

// INT8 weights the runtime cannot load as INT8, by source name. The checkpoint is named and
// its family detected as the runtime's diffusion model loader does it (`model_file`, given
// with -m, gets the runtime's prefix), and the runtime's own model is built over it to read
// the weight type each layer takes.
//  - `split`: a weight the name conversion splits into parts (to_q, to_k and to_v of a fused
//    qkv). The runtime reads one scale for the whole fused weight, so the group stays as it is.
//  - `f32`: a layer the runtime keeps in F32 (Linear with force_f32). It would assert on I8.
static bool find_int8_runtime_exclusions(const ModelLoader& model_loader,
                                         const std::optional<ModelLoader::FileId>& model_file,
                                         const std::vector<ExportEntry>& entries,
                                         std::set<std::string>& split,
                                         std::set<std::string>& f32,
                                         std::string* error) {
    ModelLoader probe        = model_loader;
    SDVersion version        = probe.get_sd_version();
    const std::string prefix = model_file ? sd::dgl::models::diffusion_file_prefix(probe.file_tensors(*model_file)) : "";
    if (model_file && !probe.set_file_prefix(*model_file, prefix)) {
        *error = "failed to name the input tensors as the runtime does";
        return false;
    }
    if (version == VERSION_COUNT) {
        version = probe.get_sd_version();
    }
    if (version == VERSION_COUNT) {
        *error = "INT8 export needs a model family the runtime recognizes, and none was found in the input";
        return false;
    }
    probe.convert_tensors_name(version);

    // Per tensor, so that two source tensors with the same runtime name both count.
    std::vector<std::string> runtime_names;
    std::set<std::string> split_bases;
    for (const ExportEntry& entry : entries) {
        std::string name = entry.storage.name;
        if (model_file && entry.storage.file_id == *model_file && !starts_with(name, prefix)) {
            name = prefix + name;
        }
        runtime_names.push_back(convert_tensor_name(name, version));
        const std::string base = split_weight_base(runtime_names.back());
        if (!base.empty()) {
            split_bases.insert(base);
        }
    }

    String2TensorStorage typed = probe.get_tensor_storage_map();
    std::map<std::string, std::string> candidates;  // runtime name -> source name
    for (size_t i = 0; i < entries.size(); i++) {
        const ExportEntry& entry = entries[i];
        const std::string& name  = runtime_names[i];
        if (entry.quant != ExportQuant::Int8) {
            continue;
        }
        if (split_bases.count(name) != 0 || !split_weight_base(name).empty()) {
            split.insert(entry.storage.name);
            continue;
        }
        auto runtime = typed.find(name);
        if (runtime != typed.end()) {
            // F16 is what a layer takes from its weight unless it forces F32.
            runtime->second.expected_type = GGML_TYPE_F16;
            candidates.emplace(name, entry.storage.name);
        }
    }
    if (candidates.empty()) {
        return true;
    }

    std::set<ModelComponent> components;
    for (const auto& kv : candidates) {
        components.insert(component_for_tensor_name(kv.first));
    }
    SDBackendManager backends;
    std::string backend_error;
    if (!backends.init("cpu", "cpu", "", &backend_error)) {
        *error = "failed to init the CPU backend to check the INT8 weights: " + backend_error;
        return false;
    }
    sd::model_builders::ModelBuildParams params;
    params.build_high_noise = components.count(ModelComponent::HighNoiseDiffusion) != 0;
    sd::model_builders::Context ctx{params, version, typed, backends, nullptr};
    ctx.build_conditioner = components.count(ModelComponent::Conditioner) != 0;
    ctx.build_diffusion   = components.count(ModelComponent::Diffusion) != 0 || params.build_high_noise;
    ctx.build_auxiliary   = false;

    std::map<std::string, ggml_tensor*> runtime_params;
    sd::model_builders::CoreRunners runners;
    if ((ctx.build_conditioner || ctx.build_diffusion) &&
        !sd::dgl::models::component_builders::build_family_runners(ctx, runners)) {
        *error = std::string("failed to build the ") + sd_version_name(version) + " model to check the INT8 weights";
        return false;
    }
    if (runners.diffusion) {
        runners.diffusion->get_param_tensors(runtime_params);
    }
    if (runners.high_noise_diffusion) {
        runners.high_noise_diffusion->get_param_tensors(runtime_params);
    }
    if (runners.conditioner) {
        runners.conditioner->get_param_tensors(runtime_params);
    }
    std::shared_ptr<::VAE> vae;  // owns the tensors in runtime_params, like runners
    if (components.count(ModelComponent::VAE) != 0) {
        vae = sd::dgl::models::component_builders::build_vae_runner(ctx, probe);
        if (vae == nullptr) {
            *error = std::string("failed to build the ") + sd_version_name(version) + " VAE to check the INT8 weights";
            return false;
        }
        vae->get_param_tensors(runtime_params);
    }
    for (const auto& kv : candidates) {
        auto param = runtime_params.find(kv.first);
        if (param != runtime_params.end() && param->second != nullptr && param->second->type == GGML_TYPE_F32) {
            f32.insert(kv.second);
        }
    }
    return true;
}

static ExportEntry make_export_entry(ModelLoader& model_loader,
                                     const TensorStorage& tensor_storage,
                                     const std::string& output_name,
                                     ggml_type type,
                                     const TensorTypeRules& tensor_type_rules) {
    ExportEntry entry;
    entry.storage      = tensor_storage;
    entry.output_name  = output_name;
    entry.output_type  = tensor_storage.type;
    ggml_type dst_type = type;
    bool explicit_rule = false;

    // Rules and the selection see the output name, with or without a LoRA merge.
    TensorStorage named = tensor_storage;
    named.name          = output_name;
    for (const auto& tensor_type_rule : tensor_type_rules) {
        std::regex pattern(tensor_type_rule.first);
        if (std::regex_search(output_name, pattern)) {
            dst_type      = tensor_type_rule.second;
            explicit_rule = true;
            break;
        }
    }

    if (dst_type == GGML_TYPE_I8) {
        if (int8_export_eligible(named, explicit_rule) &&
            (explicit_rule || model_loader.tensor_should_be_converted(named, dst_type))) {
            entry.output_type   = GGML_TYPE_I8;
            entry.quant         = ExportQuant::Int8;
            entry.convrot_group = int8_convrot_group(tensor_storage);
        }
    } else if (model_loader.tensor_should_be_converted(named, dst_type)) {
        entry.output_type = dst_type;
    }
    // INT8 weights are read as F32 rows and quantized afterwards.
    entry.load_type = entry.quant == ExportQuant::Int8 ? GGML_TYPE_F32 : entry.output_type;
    return entry;
}

static void keep_source_type(ExportEntry& entry) {
    entry.quant         = ExportQuant::None;
    entry.convrot_group = 0;
    entry.output_type   = entry.storage.type;
    entry.load_type     = entry.output_type;
}

static bool build_output_plans(ExportPlan& plan, std::string* error);

// Builds the export plan once: what is loaded, what is written, how it is quantized and where
// every output tensor sits in the file. Rejects what cannot be written correctly.
static bool build_export_plan(ModelLoader& model_loader,
                              const std::optional<ModelLoader::FileId>& model_file,
                              ggml_type type,
                              const TensorTypeRules& tensor_type_rules,
                              bool output_is_safetensors,
                              bool convert_name,
                              ExportPlan& plan,
                              std::string* error) {
    const String2TensorStorage& storage_map = model_loader.get_tensor_storage_map();
    const SDVersion version                 = model_loader.get_sd_version();

    plan.safetensors_output = output_is_safetensors;
    plan.entries.reserve(storage_map.size());
    for (const auto& kv : storage_map) {
        const std::string output_name = convert_name ? convert_tensor_name(kv.first, version) : kv.first;
        plan.entries.push_back(make_export_entry(model_loader, kv.second, output_name, type, tensor_type_rules));
    }

    LOG_INFO("collected %zu tensors for export", plan.entries.size());
    const bool int8_selected = std::any_of(plan.entries.begin(), plan.entries.end(), [](const ExportEntry& entry) {
        return entry.quant == ExportQuant::Int8;
    });
    if (!output_is_safetensors && (type == GGML_TYPE_I8 || int8_selected)) {
        *error = "INT8 ConvRot (--type i8) is a safetensors format: give an output path ending in .safetensors";
        return false;
    }
    std::set<std::string> source_names;
    if (output_is_safetensors) {
        for (const auto& entry : plan.entries) {
            if (entry.storage.type == GGML_TYPE_I8) {
                *error = "tensor '" + entry.storage.name + "' is already INT8: convert from the bf16, f16 or f32 checkpoint";
                return false;
            }
            source_names.insert(entry.storage.name);
        }
    }
    if (!int8_selected) {
        return build_output_plans(plan, error);
    }

    std::set<std::string> split_weights, f32_weights;
    if (!find_int8_runtime_exclusions(model_loader, model_file, plan.entries, split_weights, f32_weights, error)) {
        return false;
    }
    size_t int8_count = 0, convrot_count = 0;
    for (ExportEntry& entry : plan.entries) {
        if (split_weights.count(entry.storage.name) != 0) {
            keep_source_type(entry);
        } else if (f32_weights.count(entry.storage.name) != 0) {
            LOG_WARN("'%s' keeps its source type: the runtime keeps this layer in F32", entry.output_name.c_str());
            keep_source_type(entry);
        }
        if (entry.quant == ExportQuant::Int8 && !int8_check_weight_unscaled(source_names, entry.storage.name, error)) {
            return false;
        }
        int8_count += entry.quant == ExportQuant::Int8 ? 1 : 0;
        convrot_count += entry.convrot_group != 0 ? 1 : 0;
    }
    if (int8_count > 0) {
        LOG_INFO("INT8 tensorwise: %zu linear weights, %zu of them with ConvRot H%d",
                 int8_count, convrot_count, INT8_CONVROT_GROUP);
    }
    if (!split_weights.empty()) {
        LOG_INFO("%zu weights are parts of a fused weight and keep their source type", split_weights.size());
    }
    return build_output_plans(plan, error);
}

// Positions of every output tensor in the file. Rejects two outputs with the same name.
static bool build_output_plans(ExportPlan& plan, std::string* error) {
    plan.outputs.reserve(plan.entries.size());
    for (ExportEntry& entry : plan.entries) {
        const std::string& name = entry.output_name;
        TensorWritePlan output;
        output.name   = name;
        output.type   = entry.output_type;
        output.n_dims = entry.storage.n_dims;
        for (int i = 0; i < SD_MAX_DIMS; i++) {
            output.ne[i] = entry.storage.ne[i];
        }
        entry.output_index = plan.outputs.size();
        plan.outputs.push_back(output);
        if (entry.quant == ExportQuant::Int8) {
            entry.int8.weight = entry.output_index;
            int8_append_output_plans(name, entry.storage, entry.convrot_group, plan.outputs, &entry.int8);
        }
    }
    std::set<std::string> output_names;
    for (const auto& output : plan.outputs) {
        if (!output_names.insert(output.name).second) {
            *error = "duplicate output tensor name '" + output.name + "'";
            return false;
        }
    }
    return true;
}

static size_t export_tensor_nbytes(const ExportEntry& entry) {
    TensorStorage output_storage = entry.storage;
    output_storage.type          = entry.load_type;
    const size_t bytes           = static_cast<size_t>(output_storage.nbytes());
    // An INT8 weight is quantized from F32 rows into an I8 buffer; the budget counts both.
    return entry.quant == ExportQuant::Int8 ? bytes + bytes / 4 : bytes;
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
    const ggml_type load_type = job.entry.load_type;
    size_t mem_size           = 1 * 1024 * 1024;
    mem_size += ggml_tensor_overhead();
    TensorStorage output_storage = job.entry.storage;
    output_storage.type          = load_type;
    mem_size += static_cast<size_t>(output_storage.nbytes());

    ggml_context* ggml_ctx = ggml_init({mem_size, nullptr, false});
    if (ggml_ctx == nullptr) {
        job.error = "ggml_init failed for tensor '" + job.entry.storage.name + "'";
        return false;
    }

    ggml_tensor* tensor = ggml_new_tensor(ggml_ctx, load_type, job.entry.storage.n_dims, job.entry.storage.ne);
    if (tensor == nullptr) {
        ggml_free(ggml_ctx);
        job.error = "ggml_new_tensor failed for tensor '" + job.entry.storage.name + "'";
        return false;
    }
    ggml_set_name(tensor, job.entry.storage.name.c_str());

    const size_t tensor_nbytes = ggml_nbytes(tensor);
    if (tensor_nbytes > 0 && !model_loader.load_tensor(job.entry.storage, tensor)) {
        ggml_free(ggml_ctx);
        job.error = "failed to load tensor '" + job.entry.storage.name + "'";
        return false;
    }

    job.data.resize(tensor_nbytes);
    if (tensor_nbytes > 0) {
        memcpy(job.data.data(), tensor->data, tensor_nbytes);
    }
    ggml_free(ggml_ctx);
    return true;
}

static bool export_tensor_from_memory(const ExportEntry& entry,
                                      const std::map<std::string, ggml_tensor*>& mem,
                                      SDVersion version,
                                      std::vector<uint8_t>& out) {
    auto found = mem.find(entry.storage.name);
    if (found == mem.end() || found->second == nullptr || found->second->data == nullptr) {
        return false;
    }
    const TensorStorage& storage = entry.storage;
    // INT8: the F32 rows only; export_tensor_nbytes also budgets the I8 output.
    out.resize(entry.quant == ExportQuant::Int8 ? static_cast<size_t>(storage.nelements()) * sizeof(float)
                                                : export_tensor_nbytes(entry));
    if (out.size() > 0) {
        std::vector<float> imatrix;
        if (entry.quant == ExportQuant::None) {
            imatrix = get_imatrix_collector().get_values(convert_tensor_name(entry.storage.name, version));
        }
        convert_tensor(found->second->data,
                       found->second->type,
                       out.data(),
                       entry.load_type,
                       (int)(storage.nelements() / storage.ne[0]),
                       (int)storage.ne[0],
                       std::move(imatrix));
    }
    return true;
}

static bool write_export_tensor(const StreamingModelWriter& writer,
                                std::ostream& output,
                                TensorExportJob& job,
                                std::string* error) {
    const ExportEntry& entry = job.entry;
    if (entry.quant == ExportQuant::Int8) {
        return int8_write_tensor(writer, output, entry.storage, entry.convrot_group, entry.int8,
                                 reinterpret_cast<float*>(job.data.data()), error);
    }
    return writer.write_tensor(output, entry.output_index, job.data.empty() ? nullptr : job.data.data(), job.data.size(), error);
}

static bool stream_tensor_data(ModelLoader& model_loader,
                               const std::string& output_path,
                               const std::vector<ExportEntry>& entries,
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
                    if (failed || next_tensor_index >= entries.size()) {
                        return;
                    }
                    tensor_index = next_tensor_index++;
                }

                const size_t tensor_bytes = export_tensor_nbytes(entries[tensor_index]);
                if (!reserve_memory(tensor_bytes)) {
                    return;
                }

                TensorExportJob job;
                job.entry = entries[tensor_index];
                try {
                    job.success = (mem != nullptr) && export_tensor_from_memory(job.entry, *mem, version, job.data);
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
                    written = write_export_tensor(writer, output_file, job, &write_error);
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
                                          static_cast<int>(entries.size()),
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

static bool init_convert_path(ModelLoader& model_loader,
                              const char* path,
                              const char* prefix,
                              bool& loaded_any,
                              std::optional<ModelLoader::FileId>* file = nullptr) {
    if (path == nullptr || strlen(path) == 0) {
        return true;
    }
    ModelLoader::FileId id = 0;
    if (!model_loader.add_file(path, prefix, &id)) {
        LOG_ERROR("init model loader from file failed: '%s'", path);
        return false;
    }
    if (file != nullptr) {
        *file = id;
    }
    loaded_any = true;
    return true;
}

static bool export_loaded_model(ModelLoader& model_loader,
                                const char* output_path,
                                const ExportPlan& plan,
                                int n_threads,
                                const std::map<std::string, ggml_tensor*>* mem = nullptr) {
    std::unique_ptr<StreamingModelWriter> writer;
    if (plan.safetensors_output) {
        writer = std::make_unique<SafetensorsStreamingWriter>();
    } else {
        writer = std::make_unique<GGUFStreamingWriter>();
    }

    std::string error;
    bool success = writer->write_metadata(output_path, plan.outputs, &error) &&
                   preallocate_output_file(output_path, writer->file_size(), &error);
    if (success) {
        model_loader.process_model_files(false, false);
        success = stream_tensor_data(model_loader, output_path, plan.entries, *writer, n_threads, mem, &error);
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

// Type of the in-memory tensor the LoRAs are merged into.
static ggml_type merge_type_for(const ExportEntry& entry) {
    const TensorStorage& storage = entry.storage;
    const bool quant_src         = ggml_is_quantized(storage.type);
    const bool quant_dst         = ggml_is_quantized(entry.output_type);
    const bool half_src          = storage.type == GGML_TYPE_F16 || storage.type == GGML_TYPE_BF16;
    if (entry.quant == ExportQuant::Int8) {
        // INT8 is quantized from the merged weight in F32.
        return GGML_TYPE_F32;
    }
    if (quant_src && quant_dst) {
        return GGML_TYPE_F16;
    }
    if (quant_src) {
        return entry.output_type;
    }
    if (storage.type == GGML_TYPE_F32 || entry.output_type == GGML_TYPE_F32 ||
        (half_src && entry.output_type != storage.type)) {
        // LoRA deltas can be smaller than half an F16/BF16 ulp of the weight. Merge in F32
        // when the export converts the tensor again, so the merged weight is rounded once.
        return GGML_TYPE_F32;
    }
    return storage.type;
}

static bool load_model_into_memory(ModelLoader& model_loader,
                                   const ExportPlan& plan,
                                   const sd_lora_t* loras,
                                   int lora_count,
                                   int n_threads,
                                   ModelManager& manager,
                                   ggml_backend_t cpu,
                                   ggml_context* ctx,
                                   std::map<std::string, ggml_tensor*>& mem,
                                   std::vector<ggml_tensor*>& all_tensors) {
    if (plan.entries.empty()) {
        LOG_ERROR("no tensors to load into memory for convert");
        return false;
    }

    const SDVersion version  = model_loader.get_sd_version();
    ModelLoader merge_loader = model_loader;
    merge_loader.convert_tensors_name();

    std::map<ModelComponent, std::map<std::string, ggml_tensor*>> groups;
    size_t total_bytes = 0;
    for (const ExportEntry& entry : plan.entries) {
        const TensorStorage& storage = entry.storage;
        ggml_tensor* tensor          = ggml_new_tensor(ctx, merge_type_for(entry), storage.n_dims, storage.ne);
        if (tensor == nullptr) {
            LOG_ERROR("failed to create tensor '%s' for in-memory convert", storage.name.c_str());
            return false;
        }
        const std::string merge_name = convert_tensor_name(storage.name, version);
        auto& group                  = groups[component_for_tensor_name(merge_name)];
        if (!group.emplace(merge_name, tensor).second) {
            LOG_ERROR("duplicate tensor name '%s' after name conversion", merge_name.c_str());
            return false;
        }
        mem[storage.name] = tensor;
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
                                    const ExportPlan& plan,
                                    const char* output_path,
                                    int n_threads,
                                    const sd_lora_t* loras,
                                    int lora_count) {
    auto cpu = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>(sd_backend_cpu_init(), ggml_backend_free);
    if (cpu == nullptr) {
        LOG_ERROR("failed to init CPU backend for in-memory convert");
        return false;
    }

    ggml_init_params ctx_params;
    ctx_params.mem_size   = plan.entries.size() * ggml_tensor_overhead();
    ctx_params.mem_buffer = nullptr;
    ctx_params.no_alloc   = true;
    ggml_context* ctx     = ggml_init(ctx_params);
    if (ctx == nullptr) {
        LOG_ERROR("ggml_init failed for in-memory convert");
        return false;
    }

    std::vector<ggml_tensor*> all_tensors;
    std::map<std::string, ggml_tensor*> mem;
    bool success = false;
    {
        // The manager owns the buffers backing `mem` and must outlive the export; it is
        // destroyed (freeing those buffers) before the tensor context is freed below.
        ModelManager manager;
        if (load_model_into_memory(model_loader, plan, loras, lora_count, n_threads, manager, cpu.get(), ctx, mem, all_tensors)) {
            success = export_loaded_model(model_loader, output_path, plan, n_threads, &mem);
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
    std::optional<ModelLoader::FileId> model_file;

    if (!init_convert_path(model_loader, model_path, "", loaded_any, &model_file) ||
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

    const bool merge_loras = has_active_loras(loras, lora_count);
    ExportPlan plan;
    std::string error;
    if (!build_export_plan(model_loader,
                           model_file,
                           sd_type_to_ggml_type(output_type),
                           parse_tensor_type_rules(SAFE_STR(tensor_type_rules), true),
                           ends_with(output_path, ".safetensors"),
                           convert_name,
                           plan,
                           &error)) {
        LOG_ERROR("%s", error.c_str());
        return false;
    }

    if (merge_loras) {
        LOG_INFO("loading the full model into memory to apply LoRAs");
        return convert_model_in_memory(model_loader, plan, output_path, n_threads, loras, lora_count);
    }
    return export_loaded_model(model_loader, output_path, plan, n_threads);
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
