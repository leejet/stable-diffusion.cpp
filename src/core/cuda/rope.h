#ifndef __SD_CORE_CUDA_ROPE_H__
#define __SD_CORE_CUDA_ROPE_H__

#include "runtime.h"

namespace SD_CUDA_NAMESPACE {
    bool rope_interleaved(const ggml_tensor* rope);
    CUDAError sage_key_rope_launch(CUDAStream stream, ggml_tensor* const* nodes, int8_t* output, float* scales, float* mean, float* partial, int chunks);
    CUDAError sage_query_rope_launch(CUDAStream stream, ggml_tensor* const* nodes, int8_t* output, float* scales, bool vector_norm);
    bool rope_fusion_supports(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* rope);
    CUDAError rms_rope_launch(CUDAStream stream, ggml_tensor* const* nodes, void* output, bool fp16, float scale);
    bool hidden_rope_fusion_supports(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* reshape, const ggml_tensor* rope);
    bool hidden_rope_view_of(const ggml_tensor* view, const ggml_tensor* source);
    bool hidden_rope_head_major(const ggml_tensor* view, const ggml_tensor* norm, const ggml_tensor* rope);
    bool sage_hidden_rope_supports(const ggml_tensor* norm, const ggml_tensor* mul, const ggml_tensor* reshape, const ggml_tensor* rope, const ggml_tensor* view);
    CUDAError sage_hidden_qk_launch(CUDAStream stream, ggml_tensor* const* query, ggml_tensor* const* key, int8_t* q, float* scales, float* k);
    CUDAError hidden_rope_launch(CUDAStream stream, ggml_tensor* const* nodes, void* output, bool fp16, float scale);

}
#endif
