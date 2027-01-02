#include "core/cpu/int8_gemm.h"
#include "core/cpu/registration.h"
#include "core/ggml_extensions.h"

#ifndef SD_USE_UPSTREAM_GGML
#include <cstring>

namespace sd_cpu {
    struct W4Execution {
        SDW4Operation op;
        float* output;
        int64_t rows;
    };

    static void multiply_w4(ggml_tensor*, int ith, int nth, void* data) {
        const auto& e     = *static_cast<W4Execution*>(data);
        const auto& op    = e.op;
        const int64_t k   = op.input->ne[0];
        const auto* input = static_cast<const int8_t*>(op.input->data);
        I8GemmArgs args   = {};
        args.input        = input;
        args.input_scale  = reinterpret_cast<const float*>(input + k * ((e.rows + 3) / 4 * 4));
        args.weight       = op.weight->data;
        args.weight_scale = static_cast<const float*>(op.weight_scale->data);
        args.bias         = op.bias ? static_cast<const float*>(op.bias->data) : nullptr;
        args.packed_w4    = true;
        args.rows         = e.rows;
        args.n            = op.weight->ne[1];
        args.k            = k;
        args.output       = e.output;
        i8_gemm(args, ith, nth);
    }

    static bool w4_supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        SDW4Operation op;
        return sd_ggml_w4_describe(node, &op);
    }
    static ggml_status w4_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        *bytes = ggml_nbytes(nodes[0]);
        return GGML_STATUS_SUCCESS;
    }
    static ggml_status w4_execute(const ggml_ext_execution_context* ctx, ggml_tensor* const* nodes, int, void*, void*) {
        auto* dst     = nodes[0];
        W4Execution e = {};
        if (!sd_ggml_w4_describe(dst, &e.op))
            return GGML_STATUS_FAILED;
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(ctx->backend));
        auto run = reinterpret_cast<ggml_ext_cpu_parallel_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_cpu_parallel_v1"));
        if (!run)
            return GGML_STATUS_FAILED;
        e.rows      = ggml_nrows(dst);
        e.output    = static_cast<float*>(ggml_backend_buffer_get_base(ctx->workspace));
        auto status = run(ctx->backend, dst, multiply_w4, &e);
        if (status == GGML_STATUS_SUCCESS)
            std::memcpy(dst->data, e.output, ggml_nbytes(dst));
        return status;
    }
    void register_w4(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc d = {};
        d.abi_version          = GGML_EXT_ABI_VERSION;
        d.name                 = "sd.linear_w4_convrot.cpu.v1";
        d.op                   = GGML_OP_CUSTOM;
        d.custom_op            = sd_ggml_w4_op();
        d.priority             = 100;
        d.supports             = w4_supports;
        d.prepare              = w4_prepare;
        d.execute              = w4_execute;
        d.destroy              = [](void*, void*) {};
        GGML_ASSERT(ggml_ext_register_kernel(device, &d));
    }
}
#endif
