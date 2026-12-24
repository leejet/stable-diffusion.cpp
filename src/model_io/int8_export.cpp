#include "int8_export.h"

#include <algorithm>
#include <cmath>
#include <regex>

#include "core/ggml_extensions.h"
#include "core/util.h"

// Without a rule, only linear weights inside the repeated transformer blocks, as in
// ComfyUI's INT8 ConvRot checkpoints and the comfy-quants recipes ("*blocks.*", no norms).
bool int8_export_eligible(const TensorStorage& tensor_storage, bool explicit_rule) {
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

int int8_convrot_group(const TensorStorage& tensor_storage) {
    return tensor_storage.ne[0] % INT8_CONVROT_GROUP == 0 ? INT8_CONVROT_GROUP : 0;
}

static std::string marker_json(int convrot_group) {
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

void int8_append_output_plans(const std::string& weight_name,
                              const TensorStorage& tensor_storage,
                              int convrot_group,
                              std::vector<TensorWritePlan>& plans,
                              Int8Outputs* outputs) {
    const std::string module = module_name_of_weight(weight_name);

    TensorWritePlan scale;
    scale.name     = module + ".weight_scale";
    scale.type     = GGML_TYPE_F32;
    scale.n_dims   = 2;  // [out_features, 1], as ComfyUI writes it
    scale.ne[0]    = 1;
    scale.ne[1]    = tensor_storage.ne[1];
    outputs->scale = plans.size();
    plans.push_back(scale);

    TensorWritePlan marker;
    marker.name              = module + ".comfy_quant";
    marker.type              = GGML_TYPE_I8;
    marker.safetensors_dtype = "U8";
    marker.n_dims            = 1;
    marker.ne[0]             = static_cast<int64_t>(marker_json(convrot_group).size());
    outputs->marker          = plans.size();
    plans.push_back(marker);
}

bool int8_check_weight_unscaled(const std::set<std::string>& tensor_names,
                                const std::string& weight_name,
                                std::string* error) {
    // Loading a model renames .scale_weight to .weight_scale.
    for (const char* suffix : {".weight_scale", ".scale_weight"}) {
        const std::string scale_name = module_name_of_weight(weight_name) + suffix;
        if (tensor_names.count(scale_name) != 0) {
            *error = "tensor '" + weight_name + "' is scaled by '" + scale_name +
                     "': convert from the bf16, f16 or f32 checkpoint";
            return false;
        }
    }
    return true;
}

// Per-row scale = amax / 127, codes rounded half to even. The rotation is the runtime's
// own, so weights and activations turn by the same matrix. Rotates `values` in place.
static bool quantize_rows(float* values,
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

bool int8_write_tensor(const StreamingModelWriter& writer,
                       std::ostream& output,
                       const TensorStorage& tensor_storage,
                       int convrot_group,
                       const Int8Outputs& outputs,
                       float* rows,
                       std::string* error) {
    const int64_t width = tensor_storage.ne[0];
    const int64_t count = tensor_storage.ne[1];
    std::vector<int8_t> quant(static_cast<size_t>(width * count));
    std::vector<float> scales(static_cast<size_t>(count));
    if (!quantize_rows(rows, count, width, convrot_group, quant.data(), scales.data())) {
        *error = "tensor '" + tensor_storage.name + "' has a non-finite value; INT8 needs finite weights";
        return false;
    }
    const std::string marker = marker_json(convrot_group);
    return writer.write_tensor(output, outputs.weight, reinterpret_cast<const uint8_t*>(quant.data()), quant.size(), error) &&
           writer.write_tensor(output, outputs.scale, reinterpret_cast<const uint8_t*>(scales.data()),
                               scales.size() * sizeof(float), error) &&
           writer.write_tensor(output, outputs.marker, reinterpret_cast<const uint8_t*>(marker.data()), marker.size(), error);
}
