#include "copy_source.h"
#include "core/ggml_extensions.h"
#include "ggml-ext-metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <memory>
#include <vector>

namespace sd_metal_copy {

    struct SDMetalCopyArgs {
        int64_t ne[4];
        int64_t nb[4];
        int64_t nbk, nbp, nbq;
        int64_t dsk, dsp, dsq;
        int32_t nek, nep;
        int32_t pad[2];
    };
    static_assert(sizeof(SDMetalCopyArgs) == 128, "copy argument layout mismatch");

    enum Kind { LINEAR,
                ROWS,
                TRANSPOSE,
                KINDS };

    struct Kernels {
        // [kind][source is F16][destination is F16]
        id<MTLComputePipelineState> pipelines[KINDS][2][2] = {};
        ggml_ext_metal_buffer_fn buffer                    = nullptr;
        ggml_ext_metal_submit_fn submit                    = nullptr;

        ~Kernels() {
            for (auto& kind : pipelines)
                for (auto& source : kind)
                    for (auto& pipeline : source)
                        [pipeline release];
        }
    };

    struct Execution {
        ggml_tensor* node;
        Kernels* kernels;
    };

    static constexpr int64_t min_elements = 1 << 16;

    static bool float_type(ggml_type type) {
        return type == GGML_TYPE_F32 || type == GGML_TYPE_F16;
    }

    // Source dims tiled against dim 0 by the transpose kernel: the one with the smallest stride, then the rest.
    static void transpose_dims(const ggml_tensor* src, int& k, int& p, int& q) {
        k = 1;
        for (int d = 2; d < 4; ++d)
            if (src->ne[d] > 1 && (src->ne[k] == 1 || src->nb[d] < src->nb[k]))
                k = d;
        p = k == 1 ? 2 : 1;
        q = k == 3 ? 2 : 3;
    }

    static Kind kind_of(const ggml_tensor* src) {
        if (ggml_is_contiguous(src))
            return LINEAR;
        return src->nb[0] == ggml_type_size(src->type) && src->ne[0] >= 32 ? ROWS : TRANSPOSE;
    }

    static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        const auto* src = node->src[0];
        if (!src || !float_type(src->type) || !float_type(node->type) || !ggml_is_contiguous(node) ||
            ggml_nelements(src) != ggml_nelements(node))
            return false;
        for (int d = 0; d < 4; ++d)
            if (src->nb[d] % ggml_type_size(src->type))
                return false;
        switch (kind_of(src)) {
            case LINEAR:
                return ggml_nelements(src) <= int64_t(UINT32_MAX) * 1024;
            case ROWS:
                return src->ne[1] <= UINT32_MAX && src->ne[2] * src->ne[3] <= UINT32_MAX;
            case TRANSPOSE: {
                int k, p, q;
                transpose_dims(src, k, p, q);
                return src->ne[k] <= INT_MAX && src->ne[p] <= INT_MAX && src->ne[p] * src->ne[q] <= UINT32_MAX &&
                       (src->ne[0] + 31) / 32 <= UINT32_MAX;
            }
            default:
                return false;
        }
    }

    // Small copies stay on ggml's kernel, since each extension kernel splits the native graph around it, and so
    // do narrow transposes, where a 32 x 32 tile leaves most of each SIMD group idle.
    static bool preferred(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        const auto* src = node->src[0];
        if (ggml_nelements(node) < min_elements)
            return false;
        if (kind_of(src) != TRANSPOSE)
            return true;
        int k, p, q;
        transpose_dims(src, k, p, q);
        return src->ne[0] >= 16 && src->ne[k] >= 16;
    }

    static bool bind_tensor(Kernels* kernels, const ggml_tensor* tensor, ggml_ext_metal_buffer& result) {
        auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !tensor->data)
            return false;
        const size_t offset = uintptr_t(tensor->data) - uintptr_t(ggml_backend_buffer_get_base(buffer));
        return kernels->buffer(buffer, offset, ggml_nbytes(tensor), &result);
    }

    static ggml_status encode(void* command_buffer, void* user_data) {
        auto& e          = *static_cast<Execution*>(user_data);
        const auto* node = e.node;
        const auto* src  = node->src[0];
        ggml_ext_metal_buffer bsrc, bdst;
        if (!bind_tensor(e.kernels, src, bsrc) || !bind_tensor(e.kernels, node, bdst))
            return GGML_STATUS_FAILED;

        SDMetalCopyArgs args = {};
        for (int d = 0; d < 4; ++d) {
            args.ne[d] = src->ne[d];
            args.nb[d] = int64_t(src->nb[d]);
        }
        const Kind kind                      = kind_of(src);
        id<MTLComputePipelineState> pipeline = e.kernels->pipelines[kind][src->type == GGML_TYPE_F16][node->type == GGML_TYPE_F16];
        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:(id<MTLBuffer>)bsrc.buffer offset:bsrc.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bdst.buffer offset:bdst.offset atIndex:2];
        const NSUInteger max_threads = pipeline.maxTotalThreadsPerThreadgroup;
        if (kind == LINEAR) {
            args.ne[0]               = ggml_nelements(src);
            const NSUInteger threads = std::min<NSUInteger>(256, max_threads);
            [encoder setBytes:&args length:sizeof(args) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake((args.ne[0] + threads * 4 - 1) / (threads * 4), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else if (kind == ROWS) {
            const NSUInteger threads = std::min<NSUInteger>(std::min<NSUInteger>(256, max_threads), (src->ne[0] + 31) / 32 * 32);
            [encoder setBytes:&args length:sizeof(args) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake((src->ne[0] + threads - 1) / threads, src->ne[1], src->ne[2] * src->ne[3])
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else {
            int k, p, q;
            transpose_dims(src, k, p, q);
            int64_t ds[4] = {1, src->ne[0], src->ne[0] * src->ne[1], src->ne[0] * src->ne[1] * src->ne[2]};
            args.nbk      = args.nb[k];
            args.nbp      = args.nb[p];
            args.nbq      = args.nb[q];
            args.dsk      = ds[k];
            args.dsp      = ds[p];
            args.dsq      = ds[q];
            args.nek      = int32_t(src->ne[k]);
            args.nep      = int32_t(src->ne[p]);
            [encoder setBytes:&args length:sizeof(args) atIndex:0];
            [encoder setThreadgroupMemoryLength:32 * 33 * ggml_type_size(src->type) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake((src->ne[0] + 31) / 32, (src->ne[k] + 31) / 32, src->ne[p] * src->ne[q])
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        [encoder endEncoding];
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int, void*, void* user_data) {
        Execution e = {nodes[0], static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, encode, &e);
    }

}

void sd_ggml_register_metal_copy(ggml_backend_dev_t device) {
    using namespace sd_metal_copy;
    auto reg        = ggml_backend_dev_backend_reg(device);
    auto get_device = reinterpret_cast<ggml_ext_metal_device_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_device_v1"));
    auto get_buffer = reinterpret_cast<ggml_ext_metal_buffer_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_buffer_v1"));
    auto submit     = reinterpret_cast<ggml_ext_metal_submit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_submit_v1"));
    if (!get_device || !get_buffer || !submit)
        return;
    if (std::getenv("SD_METAL_COPY_DISABLE"))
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
        id<MTLLibrary> library     = [metal newLibraryWithSource:[NSString stringWithUTF8String:sd_metal_copy_source] options:options error:&error];
        [options release];
        if (!library) {
            NSLog(@"sd.cpp Metal copy compilation failed: %@", error);
            return;
        }
        static const char* kinds[KINDS] = {"linear", "rows", "transpose"};
        static const char* types[2]     = {"f32", "f16"};
        bool complete                   = true;
        for (int kind = 0; kind < KINDS; ++kind) {
            for (int s = 0; s < 2; ++s) {
                for (int d = 0; d < 2; ++d) {
                    NSString* name                 = [NSString stringWithFormat:@"sd_copy_%s_%s_%s", kinds[kind], types[s], types[d]];
                    id<MTLFunction> function       = [library newFunctionWithName:name];
                    kernels->pipelines[kind][s][d] = function ? [metal newComputePipelineStateWithFunction:function error:&error] : nil;
                    complete                       = complete && kernels->pipelines[kind][s][d];
                    [function release];
                }
            }
        }
        [library release];
        if (!complete) {
            NSLog(@"sd.cpp Metal copy pipeline unavailable: %@", error);
            return;
        }
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.cont.metal.v1";
        desc.op                   = GGML_OP_CONT;
        desc.priority             = 100;
        desc.supports             = supports;
        desc.preferred            = preferred;
        desc.execute              = execute;
        desc.user_data            = kernels.get();
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        desc.name = "sd.cpy.metal.v1";
        desc.op   = GGML_OP_CPY;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        static std::vector<std::unique_ptr<Kernels>> registrations;
        registrations.push_back(std::move(kernels));
    }
}
