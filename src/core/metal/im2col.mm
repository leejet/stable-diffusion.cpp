#include "core/ggml_extensions.h"
#include "ggml-ext-metal.h"
#include "im2col_source.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace sd_metal_im2col {

    struct SDMetalIm2colArgs {
        uint64_t nb2, nb3;
        int32_t IW, IH, IC;
        int32_t OW, OH;
        int32_t KW, KH;
        int32_t s0, s1, p0, p1, d0, d1;
        uint32_t row;
    };
    static_assert(sizeof(SDMetalIm2colArgs) == 72, "im2col argument layout mismatch");

    struct Kernels {
        id<MTLComputePipelineState> f32 = nil;
        id<MTLComputePipelineState> f16 = nil;
        ggml_ext_metal_buffer_fn buffer = nullptr;
        ggml_ext_metal_submit_fn submit = nullptr;

        ~Kernels() {
            [f32 release];
            [f16 release];
        }
    };

    struct Execution {
        ggml_tensor* node;
        Kernels* kernels;
    };

    static int32_t param(const ggml_tensor* node, int i) {
        int32_t value;
        std::memcpy(&value, node->op_params + i, sizeof(value));
        return value;
    }

    static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        const auto* kernel = node->src[0];
        const auto* input  = node->src[1];
        if (!kernel || !input || param(node, 6) != 1 || input->type != GGML_TYPE_F32 ||
            (node->type != GGML_TYPE_F32 && node->type != GGML_TYPE_F16) || !ggml_is_contiguous(node))
            return false;
        // kernel_im2col reads rows as contiguous floats; only the channel and batch strides are free.
        if (input->nb[0] != sizeof(float) || input->nb[1] != input->ne[0] * sizeof(float) ||
            input->nb[2] % sizeof(float) || input->nb[3] % sizeof(float))
            return false;
        const int64_t IC = input->ne[2], OW = node->ne[1], OH = node->ne[2], N = input->ne[3];
        return node->ne[0] == IC * kernel->ne[0] * kernel->ne[1] && node->ne[3] == N && input->ne[0] <= INT_MAX &&
               input->ne[1] <= INT_MAX && IC <= INT_MAX && OH <= INT_MAX && N <= INT_MAX && OW * IC <= UINT32_MAX - 1024 &&
               OH * N <= INT_MAX;
    }

    static bool bind_tensor(Kernels* kernels, const ggml_tensor* tensor, ggml_ext_metal_buffer& result) {
        auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !tensor->data)
            return false;
        const size_t offset = uintptr_t(tensor->data) - uintptr_t(ggml_backend_buffer_get_base(buffer));
        return kernels->buffer(buffer, offset, ggml_nbytes(tensor), &result);
    }

    static ggml_status encode(void* command_buffer, void* user_data) {
        auto& e            = *static_cast<Execution*>(user_data);
        const auto* node   = e.node;
        const auto* kernel = node->src[0];
        const auto* input  = node->src[1];
        ggml_ext_metal_buffer src, dst;
        if (!bind_tensor(e.kernels, input, src) || !bind_tensor(e.kernels, node, dst))
            return GGML_STATUS_FAILED;

        SDMetalIm2colArgs args = {};
        args.nb2               = input->nb[2];
        args.nb3               = input->nb[3];
        args.IW                = int32_t(input->ne[0]);
        args.IH                = int32_t(input->ne[1]);
        args.IC                = int32_t(input->ne[2]);
        args.OW                = int32_t(node->ne[1]);
        args.OH                = int32_t(node->ne[2]);
        args.KW                = int32_t(kernel->ne[0]);
        args.KH                = int32_t(kernel->ne[1]);
        args.s0                = param(node, 0);
        args.s1                = param(node, 1);
        args.p0                = param(node, 2);
        args.p1                = param(node, 3);
        args.d0                = param(node, 4);
        args.d1                = param(node, 5);
        args.row               = uint32_t(node->ne[1] * input->ne[2]);

        id<MTLComputePipelineState> pipeline = node->type == GGML_TYPE_F16 ? e.kernels->f16 : e.kernels->f32;
        const NSUInteger threads             = std::min<NSUInteger>(256, pipeline.maxTotalThreadsPerThreadgroup);
        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBytes:&args length:sizeof(args) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)src.buffer offset:src.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)dst.buffer offset:dst.offset atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake((args.row + threads - 1) / threads, node->ne[2], node->ne[3])
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder endEncoding];
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int, void*, void* user_data) {
        Execution e = {nodes[0], static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, encode, &e);
    }

}

void sd_ggml_register_metal_im2col(ggml_backend_dev_t device) {
    using namespace sd_metal_im2col;
    auto reg        = ggml_backend_dev_backend_reg(device);
    auto get_device = reinterpret_cast<ggml_ext_metal_device_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_device_v1"));
    auto get_buffer = reinterpret_cast<ggml_ext_metal_buffer_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_buffer_v1"));
    auto submit     = reinterpret_cast<ggml_ext_metal_submit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_submit_v1"));
    if (!get_device || !get_buffer || !submit)
        return;
    if (std::getenv("SD_METAL_IM2COL_DISABLE"))
        return;
    @autoreleasepool {
        id<MTLDevice> metal = (id<MTLDevice>)get_device(device);
        if (!metal)
            return;
        auto kernels               = std::make_unique<Kernels>();
        kernels->buffer            = get_buffer;
        kernels->submit            = submit;
        NSError* error             = nil;
        MTLCompileOptions* options = [MTLCompileOptions new];
        id<MTLLibrary> library     = [metal newLibraryWithSource:[NSString stringWithUTF8String:sd_metal_im2col_source] options:options error:&error];
        [options release];
        if (!library) {
            NSLog(@"sd.cpp Metal im2col compilation failed: %@", error);
            return;
        }
        auto pipeline = [&](NSString* name) {
            id<MTLFunction> function           = [library newFunctionWithName:name];
            id<MTLComputePipelineState> result = function ? [metal newComputePipelineStateWithFunction:function error:&error] : nil;
            [function release];
            return result;
        };
        kernels->f32 = pipeline(@"sd_im2col_f32");
        kernels->f16 = pipeline(@"sd_im2col_f16");
        [library release];
        if (!kernels->f32 || !kernels->f16) {
            NSLog(@"sd.cpp Metal im2col pipeline unavailable: %@", error);
            return;
        }
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.im2col.metal.v1";
        desc.op                   = GGML_OP_IM2COL;
        desc.priority             = 100;
        desc.supports             = supports;
        desc.execute              = execute;
        desc.user_data            = kernels.get();
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        static std::vector<std::unique_ptr<Kernels>> registrations;
        registrations.push_back(std::move(kernels));
    }
}
