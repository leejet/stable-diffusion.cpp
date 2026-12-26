#define SD_RMS_THREADS 512
#define SD_RMS_ITERATIONS 12
// modulate_convrot holds a vec2 reduction slot per thread.
#define SD_RMS_REDUCTION_FLOATS 2
// Match the wide reduction loop sizes in ggml's Vulkan rms_norm.comp.
#define SD_RMS_WIDE_ITERATIONS 16
#define SD_RMS_MAX_UNROLLED_ITERATIONS 32
