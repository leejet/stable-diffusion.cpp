#include "gguf_io.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/ggml_extensions.h"
#include "core/util.h"
#include "gguf.h"
#include "gguf_reader_ext.h"
#include "json.hpp"

static void set_error(std::string* error, const std::string& message) {
    if (error != nullptr) {
        *error = message;
    }
}

bool is_gguf_file(const std::string& file_path) {
    std::ifstream file(std::filesystem::u8path(file_path), std::ios::binary);
    if (!file.is_open()) {
        return false;
    }

    char magic[4];

    file.read(magic, sizeof(magic));
    if (!file) {
        return false;
    }
    for (uint32_t i = 0; i < sizeof(magic); i++) {
        if (magic[i] != GGUF_MAGIC[i]) {
            return false;
        }
    }

    return true;
}

static bool apply_comfy_quant(const GGUFReader& reader, std::vector<TensorStorage>& tensors, std::string* error) {
    if (reader.comfy_quant().empty())
        return true;
#ifdef SD_USE_UPSTREAM_GGML
    set_error(error, "ComfyUI INT8/packed INT4 is not supported by this ggml build");
    return false;
#else
    std::unordered_map<std::string, TensorStorage*> by_name;
    for (auto& tensor : tensors) {
        if (!by_name.emplace(tensor.name, &tensor).second) {
            set_error(error, "duplicate GGUF tensor '" + tensor.name + "'");
            return false;
        }
    }

    for (const auto& entry : reader.comfy_quant()) {
        const auto& name = entry.first;
        auto fail        = [&](const std::string& reason) {
            set_error(error, reason + " for GGUF tensor '" + name + "'");
            return false;
        };
        auto w = by_name.find(name);
        auto s = by_name.find(name + "_scale");
        if (!ends_with(name, ".weight") || w == by_name.end() || s == by_name.end())
            return fail("missing ComfyUI weight or scale");
        auto& weight = *w->second;
        auto& scale  = *s->second;
        if (weight.type != GGML_TYPE_I8 || (weight.n_dims != 2 && weight.n_dims != 1) || weight.ne[0] <= 0 ||
            weight.ne[0] > INT64_MAX / 2 || weight.ne[1] <= 0)
            return fail("invalid ComfyUI weight");
        if ((scale.type != GGML_TYPE_F16 && scale.type != GGML_TYPE_F32) ||
            !((scale.n_dims == 1 && scale.ne[0] == weight.ne[1]) ||
              (scale.n_dims == 2 && scale.ne[0] == 1 && scale.ne[1] == weight.ne[1])))
            return fail("invalid ComfyUI row scales");

        auto config = nlohmann::json::parse(entry.second, nullptr, false);
        if (!config.is_object())
            return fail("invalid ComfyUI quantization metadata");
        const bool packed = config["format"] == "int4_cr";
        if (packed) {
            // Both symmetric layouts pack signed nibbles, low first, with one scale per row.
            const bool w4a8 = config["backing"] == "w4a8" && config["linear_dtype"] == "int8";
            const bool w4a4 = config["backing"] == "w4a4" && (!config.contains("linear_dtype") || config["linear_dtype"] == "int4");
            if ((!w4a8 && !w4a4) || config["sym"] != true ||
                (config.contains("quant_group_size") && (!config["quant_group_size"].is_number_integer() || config["quant_group_size"] != 64)) ||
                config["orig_shape"] != nlohmann::json::array({weight.ne[1], 2 * weight.ne[0]}))
                return fail("unsupported packed INT4 layout");
        } else if (config["format"] != "int8_tensorwise" || config["convrot"] != true ||
                   config["weight_rotated"] != true || config["per_row"] != true) {
            return fail("unsupported ComfyUI quantization");
        }

        const auto group_size = config.contains("convrot_groupsize") ? config["convrot_groupsize"] : nlohmann::json(256u);
        if (!group_size.is_number_unsigned() || group_size.get<uint64_t>() > INT_MAX)
            return fail("invalid ConvRot group size");
        const int group           = group_size.get<int>();
        weight.is_int8_tensorwise = !packed;
        weight.w4_convrot_kind    = packed ? 1 : 0;
        if (!sd_ggml_valid_convrot_group(group) || weight.logical_ne0() % group != 0)
            return fail("invalid ConvRot group size");
        weight.is_gguf_convrot         = true;
        weight.int8_convrot            = true;
        weight.int8_convrot_group_size = group;
        scale.ne[0]                    = weight.ne[1];
        scale.ne[1]                    = 1;
        scale.n_dims                   = 1;
    }
    return true;
#endif
}

bool read_gguf_file(const std::string& file_path,
                    std::vector<TensorStorage>& tensor_storages,
                    std::string* error) {
    tensor_storages.clear();

    gguf_context* ctx_gguf_ = nullptr;
    ggml_context* ctx_meta_ = nullptr;

    GGUFReader gguf_reader;
    bool probe_ok = gguf_reader.load(file_path);

    if (!probe_ok && !gguf_reader.comfy_quant().empty()) {
        set_error(error, "invalid ComfyUI GGUF metadata in '" + file_path + "'");
        return false;
    }
    if (!probe_ok || !gguf_reader.has_tensors_beyond_ggml_limits()) {
        ctx_gguf_ = gguf_init_from_file(file_path.c_str(), {true, &ctx_meta_});
    }
    if (!ctx_gguf_) {
        if (!probe_ok && !gguf_reader.load(file_path)) {
            set_error(error, "failed to open '" + file_path + "' with GGUFReader");
            return false;
        }

        size_t data_offset = gguf_reader.data_offset();
        for (const auto& gguf_tensor_info : gguf_reader.tensors()) {
#ifdef SD_USE_UPSTREAM_GGML
            if (static_cast<int>(gguf_tensor_info.type) == SD_TYPE_F8_E4M3 ||
                static_cast<int>(gguf_tensor_info.type) == SD_TYPE_F8_E5M2) {
                set_error(error, "FP8 is not supported by this ggml build (tensor '" + gguf_tensor_info.name + "')");
                return false;
            }
#endif
            if (static_cast<unsigned>(gguf_tensor_info.type) >= GGML_TYPE_COUNT ||
                ggml_get_type_traits(gguf_tensor_info.type)->type_size == 0) {
                set_error(error, "unsupported GGUF tensor type (tensor '" + gguf_tensor_info.name + "')");
                return false;
            }
            TensorStorage tensor_storage(
                gguf_tensor_info.name,
                gguf_tensor_info.type,
                gguf_tensor_info.shape.data(),
                static_cast<int>(gguf_tensor_info.shape.size()),
                0,
                data_offset + gguf_tensor_info.offset);

            tensor_storages.push_back(tensor_storage);
        }

        return apply_comfy_quant(gguf_reader, tensor_storages, error);
    }

    int n_tensors = static_cast<int>(gguf_get_n_tensors(ctx_gguf_));

    size_t data_offset = gguf_get_data_offset(ctx_gguf_);
    for (int i = 0; i < n_tensors; i++) {
        std::string name   = gguf_get_tensor_name(ctx_gguf_, i);
        ggml_tensor* dummy = ggml_get_tensor(ctx_meta_, name.c_str());
        size_t offset      = data_offset + gguf_get_tensor_offset(ctx_gguf_, i);

        TensorStorage tensor_storage(name, dummy->type, dummy->ne, ggml_n_dims(dummy), 0, offset);

        if (ggml_nbytes(dummy) != tensor_storage.nbytes()) {
            gguf_free(ctx_gguf_);
            ggml_free(ctx_meta_);
            set_error(error, "size mismatch for tensor '" + name + "'");
            return false;
        }

        tensor_storages.push_back(tensor_storage);
    }

    gguf_free(ctx_gguf_);
    ggml_free(ctx_meta_);

    return apply_comfy_quant(gguf_reader, tensor_storages, error);
}

bool write_gguf_file(const std::string& file_path,
                     const std::vector<TensorWriteInfo>& tensors,
                     std::string* error) {
    gguf_context* gguf_ctx = gguf_init_empty();
    if (gguf_ctx == nullptr) {
        set_error(error, "gguf_init_empty failed");
        return false;
    }

    for (const TensorWriteInfo& write_tensor : tensors) {
        ggml_tensor* tensor = write_tensor.tensor;
        if (tensor == nullptr) {
            set_error(error, "null tensor cannot be written to GGUF");
            gguf_free(gguf_ctx);
            return false;
        }
        gguf_add_tensor(gguf_ctx, tensor);
    }

    LOG_INFO("trying to save tensors to %s", file_path.c_str());
    bool success = gguf_write_to_file(gguf_ctx, file_path.c_str(), false);
    if (!success) {
        set_error(error, "failed to write GGUF file '" + file_path + "'");
    }
    gguf_free(gguf_ctx);
    return success;
}

GGUFStreamingWriter::~GGUFStreamingWriter() {
    close();
}

bool GGUFStreamingWriter::write_metadata(const std::string& file_path,
                                         const std::vector<TensorWritePlan>& tensors,
                                         std::string* error) {
    close();
    tensors_   = tensors;
    file_size_ = 0;

    size_t meta_mem = 1 * 1024 * 1024 + tensors.size() * ggml_tensor_overhead();
    meta_ctx_       = ggml_init({meta_mem, nullptr, true});
    if (meta_ctx_ == nullptr) {
        set_error(error, "ggml_init failed for GGUF metadata");
        return false;
    }

    gguf_ctx_ = gguf_init_empty();
    if (gguf_ctx_ == nullptr) {
        set_error(error, "gguf_init_empty failed");
        close();
        return false;
    }

    gguf_set_val_str(gguf_ctx_, "converter.name", "stable-diffusion.cpp");
    gguf_set_val_str(gguf_ctx_, "converter.url", "https://github.com/leejet/stable-diffusion.cpp");

    for (const TensorWritePlan& plan : tensors) {
        ggml_tensor* tensor = ggml_new_tensor(meta_ctx_, plan.type, plan.n_dims, plan.ne);
        if (tensor == nullptr) {
            set_error(error, "ggml_new_tensor failed for tensor '" + plan.name + "'");
            close();
            return false;
        }
        ggml_set_name(tensor, plan.name.c_str());
        gguf_add_tensor(gguf_ctx_, tensor);
    }

    LOG_INFO("trying to save tensors to %s", file_path.c_str());
    FILE* file = ggml_fopen(file_path.c_str(), "wb+");
    if (file == nullptr) {
        set_error(error, "failed to open output file '" + file_path + "'");
        close();
        return false;
    }

    // ggml exposes GGUF metadata writing through FILE* only. Keep FILE usage
    // isolated here; tensor data is written through std::fstream by the shared
    // streaming pipeline.
    if (!gguf_write_to_file_ptr(gguf_ctx_, file, true)) {
        fclose(file);
        set_error(error, "failed to write GGUF metadata to '" + file_path + "'");
        close();
        return false;
    }
    fclose(file);

    const uint64_t data_start = gguf_get_meta_size(gguf_ctx_);
    tensor_offsets_.resize(tensors.size());
    file_size_ = data_start;
    for (size_t i = 0; i < tensors.size(); i++) {
        tensor_offsets_[i] = data_start + gguf_get_tensor_offset(gguf_ctx_, static_cast<int64_t>(i));
        file_size_         = std::max(file_size_, tensor_offsets_[i] + tensors[i].nbytes());
    }
    return true;
}

bool GGUFStreamingWriter::write_tensor(std::ostream& output,
                                       size_t tensor_index,
                                       const uint8_t* data,
                                       size_t size,
                                       std::string* error) const {
    if (tensor_index >= tensors_.size() || tensor_index >= tensor_offsets_.size()) {
        set_error(error, "invalid GGUF tensor index");
        return false;
    }
    const TensorWritePlan& plan = tensors_[tensor_index];
    if (size != plan.nbytes()) {
        set_error(error, "size mismatch while writing tensor '" + plan.name + "'");
        return false;
    }
    output.seekp(static_cast<std::streamoff>(tensor_offsets_[tensor_index]), std::ios::beg);
    if (!output) {
        set_error(error, "failed to seek output for tensor '" + plan.name + "'");
        return false;
    }
    if (size > 0) {
        output.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
    if (!output) {
        set_error(error, "failed to write tensor '" + plan.name + "'");
        return false;
    }
    return true;
}

uint64_t GGUFStreamingWriter::file_size() const {
    return file_size_;
}

void GGUFStreamingWriter::close() {
    tensor_offsets_.clear();
    tensors_.clear();
    file_size_ = 0;
    if (gguf_ctx_ != nullptr) {
        gguf_free(gguf_ctx_);
        gguf_ctx_ = nullptr;
    }
    if (meta_ctx_ != nullptr) {
        ggml_free(meta_ctx_);
        meta_ctx_ = nullptr;
    }
}
