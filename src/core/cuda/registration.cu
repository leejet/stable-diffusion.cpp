#include "runtime.h"

#ifdef SD_CUDA_CUTE_ATTENTION
void sd_ggml_register_cuda_i8_gated_residual(ggml_backend_dev_t device);
void sd_ggml_register_cuda_i8_projection(ggml_backend_dev_t device);
void sd_ggml_register_cuda_attention(ggml_backend_dev_t device);
void sd_ggml_register_cuda_window_attention(ggml_backend_dev_t device);
#endif

namespace SD_CUDA_NAMESPACE {
    void register_rope(ggml_backend_dev_t device);
    void register_i8(ggml_backend_dev_t device);
    void register_requantize(ggml_backend_dev_t device);
    void register_i8_lora_merge(ggml_backend_dev_t device);
    void register_w4(ggml_backend_dev_t device);
    void register_convrot(ggml_backend_dev_t device);
    void register_affine(ggml_backend_dev_t device);
    void register_modulate(ggml_backend_dev_t device);
    void register_bf16(ggml_backend_dev_t device);
    void register_rms_affine(ggml_backend_dev_t device);
    void register_vae_pad(ggml_backend_dev_t device);
    void register_vae_frame_norm(ggml_backend_dev_t device);
    void register_audio_activation1d(ggml_backend_dev_t device);
#if !defined(SD_CUDA_VENDOR_MUSA)
    void register_conv3d(ggml_backend_dev_t device);
    void register_pixel_norm(ggml_backend_dev_t device);
    void register_depth_to_space(ggml_backend_dev_t device);
    void register_swiglu_f16(ggml_backend_dev_t device);
#endif
#if defined(SD_CUDA_VENDOR_HIP)
    void register_conv2d(ggml_backend_dev_t device);
    bool register_wmma(ggml_backend_dev_t device);
    void register_wmma_i8(ggml_backend_dev_t device);
    void register_wmma_attention(ggml_backend_dev_t device, bool projections);
    void register_sage_attention(ggml_backend_dev_t device);
#endif
#if !defined(SD_CUDA_VENDOR_HIP) && !defined(SD_CUDA_VENDOR_MUSA)
    void register_lora(ggml_backend_dev_t device);
    void register_sage_attention(ggml_backend_dev_t device);
    void register_sol_attention(ggml_backend_dev_t device);
#endif

    void register_extensions(ggml_backend_dev_t device) {
        if (cuda_device_info(device).device < 0)
            return;
        register_affine(device);
        register_modulate(device);
        register_i8(device);
        register_requantize(device);
        register_i8_lora_merge(device);
        register_w4(device);
        register_convrot(device);
        register_rope(device);
        register_bf16(device);
        register_rms_affine(device);
        register_vae_pad(device);
        register_vae_frame_norm(device);
        register_audio_activation1d(device);
#if !defined(SD_CUDA_VENDOR_MUSA)
        register_conv3d(device);
        register_pixel_norm(device);
        register_depth_to_space(device);
        register_swiglu_f16(device);
#endif
#if defined(SD_CUDA_VENDOR_HIP)
        register_conv2d(device);
        register_wmma_attention(device, register_wmma(device));
        register_wmma_i8(device);
        register_sage_attention(device);
#endif
#if !defined(SD_CUDA_VENDOR_HIP) && !defined(SD_CUDA_VENDOR_MUSA)
        register_lora(device);
        register_sage_attention(device);
        register_sol_attention(device);
#endif
#ifdef SD_CUDA_CUTE_ATTENTION
        sd_ggml_register_cuda_i8_projection(device);
        sd_ggml_register_cuda_i8_gated_residual(device);
        sd_ggml_register_cuda_attention(device);
        sd_ggml_register_cuda_window_attention(device);
#endif
    }
}
