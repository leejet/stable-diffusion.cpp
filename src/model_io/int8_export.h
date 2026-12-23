#ifndef __SD_MODEL_IO_INT8_EXPORT_H__
#define __SD_MODEL_IO_INT8_EXPORT_H__

#include <cstddef>
#include <ostream>
#include <set>
#include <string>
#include <vector>

#include "streaming_writer.h"
#include "tensor_storage.h"

// INT8 export of a linear weight as a ComfyUI `int8_tensorwise` tensor group, with ConvRot
// (regular Hadamard, groups of INT8_CONVROT_GROUP input features) when the input width
// allows it: the I8 weight, its F32 per-row `.weight_scale` and the U8 `.comfy_quant`
// marker. Format: docs/guides/int8_convrot.md.

constexpr int INT8_CONVROT_GROUP = 256;

// Positions of the three tensors of one INT8 weight in the write plan.
struct Int8Outputs {
    size_t weight = 0;
    size_t scale  = 0;
    size_t marker = 0;
};

// Whether `tensor_storage` is a linear weight that can be quantized: a two-dimensional
// `.weight` that is neither stored INT8 nor quantized in another way. With
// `explicit_rule` (a `--tensor-type-rules` entry named it) any such weight is eligible,
// otherwise only those inside the repeated transformer blocks.
bool int8_export_eligible(const TensorStorage& tensor_storage, bool explicit_rule);

// INT8_CONVROT_GROUP when the input width is a multiple of it, else 0 (no rotation).
int int8_convrot_group(const TensorStorage& tensor_storage);

// Appends the plans of `.weight_scale` and `.comfy_quant` for the weight `weight_name`
// (already in the plan at `outputs->weight`) and fills in their positions.
void int8_append_output_plans(const std::string& weight_name,
                              const TensorStorage& tensor_storage,
                              int convrot_group,
                              std::vector<TensorWritePlan>& plans,
                              Int8Outputs* outputs);

// A weight with its own scale is stored scaled: its values alone are not the weight, and
// the scale written with the INT8 codes would take the same name. `tensor_names` holds
// every source tensor name.
bool int8_check_weight_unscaled(const std::set<std::string>& tensor_names,
                                const std::string& weight_name,
                                std::string* error);

// Quantizes `rows` (the F32 weight, rotated in place) and writes the three tensors.
bool int8_write_tensor(const StreamingModelWriter& writer,
                       std::ostream& output,
                       const TensorStorage& tensor_storage,
                       int convrot_group,
                       const Int8Outputs& outputs,
                       float* rows,
                       std::string* error);

#endif  // __SD_MODEL_IO_INT8_EXPORT_H__
