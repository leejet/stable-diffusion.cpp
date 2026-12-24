#ifndef __SD_MODEL_IO_INT8_EXPORT_H__
#define __SD_MODEL_IO_INT8_EXPORT_H__

#include <cstddef>
#include <ostream>
#include <set>
#include <string>
#include <vector>

#include "streaming_writer.h"
#include "tensor_storage.h"

// ComfyUI `int8_tensorwise` export with ConvRot. Format: docs/guides/int8_convrot.md.

constexpr int INT8_CONVROT_GROUP = 256;

struct Int8Outputs {
    size_t weight = 0;
    size_t scale  = 0;
    size_t marker = 0;
};

// With `explicit_rule`, any unquantized 2D `.weight` is eligible.
bool int8_export_eligible(const TensorStorage& tensor_storage, bool explicit_rule);

// 0 when the input width is no multiple of INT8_CONVROT_GROUP (no rotation).
int int8_convrot_group(const TensorStorage& tensor_storage);

void int8_append_output_plans(const std::string& weight_name,
                              const TensorStorage& tensor_storage,
                              int convrot_group,
                              std::vector<TensorWritePlan>& plans,
                              Int8Outputs* outputs);

// A weight that already has a scale is stored scaled, so its values alone are not the
// weight, and the new scale would take the same name.
bool int8_check_weight_unscaled(const std::set<std::string>& tensor_names,
                                const std::string& weight_name,
                                std::string* error);

// `rows` holds the F32 weight and is rotated in place.
bool int8_write_tensor(const StreamingModelWriter& writer,
                       std::ostream& output,
                       const TensorStorage& tensor_storage,
                       int convrot_group,
                       const Int8Outputs& outputs,
                       float* rows,
                       std::string* error);

#endif  // __SD_MODEL_IO_INT8_EXPORT_H__
