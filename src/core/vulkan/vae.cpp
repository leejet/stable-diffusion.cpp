#include "audio_activation1d_f16.h"
#include "audio_activation1d_f32.h"
#include "bias_residual.h"
#include "conv3d_cm1.h"
#include "conv3d_cm1_unrolled.h"
#include "conv3d_filter.h"
#include "conv3d_pack.h"
#include "core/depth_to_space.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/vae_fusion.h"
#include "core/vae_tile.h"
#include "depth_to_space.h"
#include "norm_pack3d.h"
#include "pixel_norm.h"
#include "projection.hpp"
#include "swiglu_bias.h"
#include "temporal_pad.h"
#include "vae_finish.h"
#include "vae_frame_norm.h"
#include "vae_merge.h"
#include "vae_pad_3d.h"
#include "vae_split.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iterator>

namespace sd_vulkan_vae {

    struct PadParameters {
        uint32_t width, height, frames;
        uint32_t out_width, out_height, out_frames;
        uint32_t left, top, front;
        uint32_t input_offset, output_offset;
    };
    struct GLUParameters {
        uint32_t columns;
        uint32_t projection_offset, bias_offset, output_offset;
    };
    struct FrameNormParameters {
        uint32_t spatial, frames, groups, group_channels;
        float eps;
        uint32_t input_offset, weight_offset, bias_offset, output_offset;
    };
    static_assert(sizeof(PadParameters) == 44 && sizeof(GLUParameters) == 16, "VAE push constant layouts");
    static_assert(sizeof(FrameNormParameters) == 36, "VAE frame norm push constant layout");

    static const ggml_ext_vulkan_api* api(ggml_backend_dev_t device) {
        const auto reg = ggml_backend_dev_backend_reg(device);
        auto query     = reinterpret_cast<ggml_ext_vulkan_api_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_vulkan_v1"));
        return query ? query() : nullptr;
    }

    static const ggml_ext_vulkan_compute_api* compute_api(ggml_backend_dev_t device) {
        const auto reg = ggml_backend_dev_backend_reg(device);
        auto query     = reinterpret_cast<ggml_ext_vulkan_compute_api_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_vulkan_compute_v1"));
        return query ? query() : nullptr;
    }

    template <typename Parameters, size_t N>
    static bool dispatch_tile(ggml_backend_t backend, const ggml_ext_vulkan_pipeline& pipeline, const ggml_ext_vulkan_binding (&bindings)[N], Parameters& p, uint32_t items, uint32_t planes) {
        const auto device   = ggml_backend_get_device(backend);
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        if (!service || !service->device_info(device, &info) || info.max_group_invocations < 128 || info.max_group_size[0] < 128)
            return false;
        for (size_t i = 0; i < N; ++i) {
            ggml_ext_vulkan_buffer_info buffer;
            if (!service->buffer_info(backend, &bindings[i], &buffer) || buffer.shader_offset % 4 ||
                buffer.size + buffer.shader_offset > info.max_buffer_range || buffer.size > UINT32_MAX)
                return false;
            p.offsets[i] = buffer.shader_offset / 4;
        }
        const uint32_t groups[] = {(items + 127) / 128, planes, 1};
        return service->dispatch(backend, &pipeline, bindings, &p, groups) == GGML_STATUS_SUCCESS;
    }

    static bool split(ggml_backend_t backend, const sd::VAETileLayout& l, int x, int y, int start) {
        struct {
            int width, height, frames, tile_w, tile_h, tile_frames;
            int left, top, start;
            uint32_t offsets[2];
        } p{l.width, l.height, l.frames, l.tile_w, l.tile_h, l.tile_frames, x, y, start};
        const ggml_ext_vulkan_binding bindings[] = {{l.latent}, {l.tile}};
        const ggml_ext_vulkan_pipeline pipeline{"sd.vae_split.vulkan", sd_vulkan_shaders::vae_split,
                                                sizeof(sd_vulkan_shaders::vae_split), 2, sizeof(p)};
        return dispatch_tile(backend, pipeline, bindings, p, l.tile_w * l.tile_h, l.tile_frames * l.channels);
    }

    static bool merge(ggml_backend_t backend, const sd::VAETileLayout& l, TileSpan x, TileSpan y, const ggml_tensor* output) {
        const int s = l.scale;
        struct {
            int width, height, tile_w, tile_h;
            int decoded_frames, padding, stride, overlap;
            int merge_frames, frame_offset, weight_offset, blend;
            int left, top, before_x, after_x, before_y, after_y;
            uint32_t offsets[3];
        } p{l.width * s, l.height * s, l.tile_w * s, l.tile_h * s, l.decoded_frames, l.padding, l.stride, l.overlap,
            l.merge_frames, l.frame_offset, l.weight_offset, l.weights != nullptr,
            x.offset * s, y.offset * s, x.overlap_before * s, x.overlap_after * s, y.overlap_before * s, y.overlap_after * s};
        const ggml_ext_vulkan_binding bindings[] = {{output}, {l.canvas}, {l.weights ? l.weights : output}};
        const ggml_ext_vulkan_pipeline pipeline{"sd.vae_merge.vulkan", sd_vulkan_shaders::vae_merge,
                                                sizeof(sd_vulkan_shaders::vae_merge), 3, sizeof(p)};
        return dispatch_tile(backend, pipeline, bindings, p, p.tile_w * p.tile_h, l.colors * l.merge_frames);
    }

    static bool finish(ggml_backend_t backend, const sd::VAETileLayout& l, int frames, bool first, bool last) {
        struct {
            int area, stride, overlap, first, last, pack_rgb, colors, normalize;
            uint32_t offsets[3];
        } p{l.width * l.height * l.scale * l.scale, l.stride, l.overlap, first, last, l.packed != nullptr, l.colors, l.normalize};
        const ggml_ext_vulkan_binding bindings[] = {{l.canvas}, {l.tail ? l.tail : l.canvas}, {l.packed ? l.packed : l.canvas}};
        const ggml_ext_vulkan_pipeline pipeline{"sd.vae_finish.vulkan", sd_vulkan_shaders::vae_finish,
                                                sizeof(sd_vulkan_shaders::vae_finish), 3, sizeof(p)};
        return dispatch_tile(backend, pipeline, bindings, p, p.area / 4, frames);
    }

    const sd::VAETileOps vae_tile_ops{split, merge, finish};

    static bool fits_buffer(const ggml_tensor* node, const ggml_ext_vulkan_device_info& info) {
        return ggml_nbytes(node) <= UINT32_MAX && ggml_nbytes(node) <= info.max_buffer_range - (info.buffer_alignment - 1);
    }

    static bool bounded(const ggml_tensor* node, const ggml_ext_vulkan_device_info& info) {
        return node && node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) && ggml_nelements(node) > 0 && fits_buffer(node, info);
    }

    static bool fits_tile(const ggml_ext_vulkan_device_info& info, int64_t items, int64_t planes) {
        return !info.fusion_disabled && info.max_group_invocations >= 128 && info.max_group_size[0] >= 128 &&
               (items + 127) / 128 <= info.max_group_count[0] && planes <= info.max_group_count[1];
    }

    static int match_shuffle(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
        const int count = sd_depth_to_space_match(graph, first);
        if (!count)
            return 0;
        auto* g         = const_cast<ggml_cgraph*>(graph);
        const auto* src = ggml_graph_node(g, first)->src[0];
        const auto* dst = ggml_graph_node(g, first + count - 1);
        ggml_ext_vulkan_device_info info;
        return api(device)->device_info(device, &info) && fits_buffer(src, info) && bounded(dst, info) &&
                       fits_tile(info, src->ne[0], dst->ne[1] * dst->ne[3])
                   ? count
                   : 0;
    }

    static ggml_status shuffle_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        const auto* src  = nodes[0]->src[0];
        const auto* dst  = nodes[count - 1];
        const uint32_t r = uint32_t(nodes[2]->ne[0]), q = uint32_t(dst->ne[1]);
        struct {
            uint32_t w, h, frames, ft, q, r, horizontal_first, offsets[2];
        } p{uint32_t(nodes[2]->ne[1]), uint32_t(dst->ne[2]), uint32_t(src->ne[2]),
            uint32_t(src->ne[1] / (q * r)), q, r, nodes[2]->ne[2] == dst->ne[2]};
        const ggml_ext_vulkan_binding bindings[] = {{src}, {dst}};
        const ggml_ext_vulkan_pipeline pipeline{"sd.depth_to_space.vulkan", sd_vulkan_shaders::depth_to_space,
                                                sizeof(sd_vulkan_shaders::depth_to_space), 2, sizeof(p)};
        return dispatch_tile(e->backend, pipeline, bindings, p, p.w * p.h, uint32_t(q * dst->ne[3])) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    static int match_temporal_pad(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 4 > ggml_graph_n_nodes(g))
            return 0;
        auto** nodes      = ggml_graph_nodes(g) + first;
        auto* front       = nodes[0];
        auto* dst         = nodes[3];
        ggml_tensor* prev = nullptr;
        if (nodes[1]->op != GGML_OP_VIEW || nodes[1]->src[0] != front ||
            nodes[2]->op != GGML_OP_CONT || nodes[2]->src[0] != nodes[1] ||
            dst->src[0] != front || dst->src[1] != nodes[2] || !sd_depth_replicate_source(dst, &prev))
            return 0;
        ggml_ext_vulkan_device_info info;
        return api(device)->device_info(device, &info) && bounded(front->src[0], info) &&
                       bounded(front->src[1], info) && bounded(dst, info) &&
                       fits_tile(info, dst->ne[0] * dst->ne[1], dst->ne[2] * dst->ne[3])
                   ? 4
                   : 0;
    }

    static ggml_status temporal_pad_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto* src = nodes[0]->src[1];
        const auto* dst = nodes[3];
        struct {
            uint32_t area, frames, offsets[3];
        } p{uint32_t(src->ne[0] * src->ne[1]), uint32_t(src->ne[2])};
        const ggml_ext_vulkan_binding bindings[] = {{src}, {nodes[0]->src[0]}, {dst}};
        const ggml_ext_vulkan_pipeline pipeline{"sd.temporal_pad.vulkan", sd_vulkan_shaders::temporal_pad,
                                                sizeof(sd_vulkan_shaders::temporal_pad), 3, sizeof(p)};
        return dispatch_tile(e->backend, pipeline, bindings, p, p.area, uint32_t(dst->ne[2] * dst->ne[3])) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    struct PixelParameters {
        uint32_t spatial, src, dst, frame_size;
        float eps;
        uint32_t aux_offset, divisor, stride;
    };

    constexpr uint32_t pixel_tile         = 16;
    constexpr uint32_t pixel_lanes        = 16;
    constexpr uint32_t pixel_threads      = pixel_tile * pixel_lanes;
    constexpr uint32_t max_pixel_block    = 512;
    constexpr uint32_t max_pixel_channels = 2 * max_pixel_block;

    // Mirror the native RMSNorm pipeline's reduction widths.
    static uint32_t pixel_block(uint32_t channels) {
        return channels <= 128 ? 128 : channels <= 256 ? 256
                                                       : max_pixel_block;
    }

    static size_t pixel_shared_bytes(uint32_t pixels, uint32_t channels) {
        const auto block = pixel_block(channels);
        const auto slots = channels > block ? 2 * block : block;
        return pixels * (slots + 1 + block / 32 + 1) * sizeof(float);
    }

    static uint32_t pixel_positions(uint32_t channels) {
        return channels > max_pixel_block ? pixel_tile / 2 : pixel_tile;
    }

    namespace conv3d {
        constexpr uint32_t edge              = 16;
        constexpr uint32_t columns           = 4;
        constexpr uint32_t positions         = edge * columns;
        constexpr uint32_t threads           = 128;
        constexpr uint32_t filters_per_group = threads / edge;
        constexpr size_t filter_shared_bytes = threads * 27 * sizeof(ggml_fp16_t);

        struct Parameters {
            uint32_t w, h, d, ic, oc, src_offset, weight_offset, out_offset, previous_offset, bias_offset, residual_offset;
        };

        static uint32_t rows(uint32_t oc) {
            for (uint32_t n : {8u, 4u, 3u, 2u}) {
                if (oc % (edge * n) == 0)
                    return n;
            }
            return 1;
        }

        constexpr uint32_t pack_pixels  = 8;
        constexpr uint32_t pack_lanes   = 64;
        constexpr uint32_t pack_threads = pack_pixels * pack_lanes;

        static size_t packed_plane(const ggml_tensor* x) {
            const size_t width = x->ne[0];
            return (width % edge ? 3 * width : width + 2) * (x->ne[1] + 2);
        }

        static size_t input_bytes(const ggml_tensor* x) {
            return packed_plane(x) * (x->ne[2] + 2) * x->ne[3] * sizeof(ggml_fp16_t);
        }

        static bool supports(ggml_backend_dev_t device, const ggml_tensor* dst, void* data) {
            const auto* w = dst->src[0];
            const auto* x = dst->src[1];
            ggml_ext_vulkan_device_info info;
            if (!api(device)->device_info(device, &info) || !bounded(x, info) || !bounded(dst, info) ||
                !bounded(dst->src[2], info) || (dst->src[3] && !bounded(dst->src[3], info)) || !fits_buffer(w, info) ||
                w->ne[3] != x->ne[3] * dst->ne[3] || x->ne[3] % edge ||
                dst->ne[3] % edge || (x->ne[0] * x->ne[1]) % edge)
                return false;

            if (ggml_ext_op_get(dst) == sd_ggml_norm_conv3d_replicate_op()) {
                if (x->ne[0] % pack_pixels || x->ne[3] > max_pixel_channels || x->ne[0] / pack_pixels > info.max_group_count[0] ||
                    x->ne[1] + 2 > info.max_group_count[1] || x->ne[2] + 2 > info.max_group_count[2])
                    return false;
                if (x->ne[3] > max_pixel_block) {
                    const auto* compute = compute_api(device);
                    ggml_ext_vulkan_compute_info props;
                    if (!compute || !compute->properties(device, &props) ||
                        props.shared_memory < pixel_shared_bytes(pack_pixels, uint32_t(x->ne[3])))
                        return false;
                }
            }

            // Native halo uses up to 64 channels and 256 pixels per tile.
            // Keep its split-K reduction when the grid can fall below two tiles per CU.
            const auto volume = ggml_nelements(dst) / dst->ne[3];
            const auto units  = *static_cast<const uint32_t*>(data);
            if (volume % positions || uint64_t(volume / positions) > uint64_t(info.max_group_count[0]) * info.max_group_count[2] ||
                ggml_nelements(dst) / (64 * 256) < 2 * units)
                return false;
            const auto size = input_bytes(x);
            return size + ggml_nbytes(w) <= info.max_buffer_range && size % info.buffer_alignment == 0 &&
                   fits_tile(info, packed_plane(x), (x->ne[2] + 2) * (x->ne[3] / edge)) &&
                   x->ne[3] / edge <= info.max_group_count[0] && dst->ne[3] / filters_per_group <= info.max_group_count[1];
        }

        static int match_residual(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void* data) {
            auto* g = const_cast<ggml_cgraph*>(graph);
            if (first + 1 >= ggml_graph_n_nodes(g))
                return 0;
            const auto* conv              = ggml_graph_node(g, first);
            const auto* sum               = ggml_graph_node(g, first + 1);
            constexpr size_t vector_bytes = 4 * sizeof(float);
            if (sum->op != GGML_OP_ADD || sum->src[0] != conv || sum->src[1] == conv || sum->view_src ||
                !ggml_are_same_shape(conv, sum->src[1]) || sum->src[1]->view_offs % vector_bytes)
                return 0;
            ggml_ext_vulkan_device_info info;
            return api(device)->device_info(device, &info) && bounded(sum, info) && bounded(sum->src[1], info) &&
                           supports(device, conv, data)
                       ? 2
                       : 0;
        }

        template <bool unroll>
        static ggml_status execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
            const auto* dst      = nodes[0];
            const auto* w        = dst->src[0];
            const auto* x        = nodes[0]->src[1];
            const auto* prev     = dst->src[3] ? dst->src[3] : x;
            const auto* bias     = dst->src[2];
            const auto* output   = nodes[count - 1];
            const auto* residual = count == 2 ? output->src[1] : bias;
            const auto* service  = api(ggml_backend_get_device(e->backend));
            const size_t size    = input_bytes(dst->src[1]);
            Parameters p{uint32_t(dst->ne[0]), uint32_t(dst->ne[1]), uint32_t(dst->ne[2]), uint32_t(x->ne[3]), uint32_t(dst->ne[3])};
            const ggml_ext_vulkan_binding input{e->scratch, e->scratch ? nullptr : e->workspace, 0, size};
            const ggml_ext_vulkan_binding filter{e->scratch, e->scratch ? nullptr : e->workspace, size, ggml_nbytes(w)};
            const ggml_ext_vulkan_binding tensors[] = {{x}, {w}, {output}, {prev}, {bias}, {residual}};
            uint32_t* offsets[]                     = {&p.src_offset, &p.weight_offset, &p.out_offset, &p.previous_offset, &p.bias_offset, &p.residual_offset};
            for (size_t i = 0; i < std::size(tensors); ++i) {
                ggml_ext_vulkan_buffer_info info;
                if (!service->buffer_info(e->backend, &tensors[i], &info))
                    return GGML_STATUS_FAILED;
                *offsets[i] = uint32_t(info.shader_offset / ggml_element_size(tensors[i].tensor));
            }
            const ggml_ext_vulkan_binding a[] = {{x}, input, {prev}}, b[] = {{w}, filter}, c[] = {filter, input, {output}, {bias}, {residual}};
            const uint32_t ga[] = {uint32_t((packed_plane(x) + threads - 1) / threads), (p.d + 2) * (p.ic / edge), 1};
            const uint32_t gb[] = {p.ic / edge, p.oc / filters_per_group, 1};
            ggml_ext_vulkan_device_info info;
            if (!service->device_info(ggml_backend_get_device(e->backend), &info))
                return GGML_STATUS_FAILED;
            const uint32_t tiles   = p.w * p.h * p.d / positions;
            const uint32_t slices  = uint32_t((uint64_t(tiles) + info.max_group_count[0] - 1) / info.max_group_count[0]);
            const uint32_t gc[]    = {(tiles + slices - 1) / slices, p.oc / (rows(p.oc) * edge), slices};
            const uint32_t cached  = dst->src[3] != nullptr;
            const uint32_t shifted = p.w % edge != 0;
            const uint32_t pack[]  = {cached, shifted};
            const uint32_t tile[]  = {rows(p.oc), columns, count == 2, shifted};
            using namespace sd_vulkan_shaders;
            const ggml_ext_vulkan_pipeline pa{"sd.conv3d_pack.vulkan", conv3d_pack, sizeof(conv3d_pack), 3, sizeof(p), pack, 2};
            const ggml_ext_vulkan_pipeline pb{"sd.conv3d_filter.vulkan", conv3d_filter, sizeof(conv3d_filter), 2, sizeof(p)};
            const ggml_ext_vulkan_pipeline pc{"sd.conv3d_cm1.vulkan", unroll ? conv3d_cm1_unrolled : conv3d_cm1,
                                              unroll ? sizeof(conv3d_cm1_unrolled) : sizeof(conv3d_cm1), 5, sizeof(p), tile, 4, 32, true};
            if (ggml_ext_op_get(dst) == sd_ggml_norm_conv3d_replicate_op()) {
                const uint32_t groups[]    = {p.w / pack_pixels, p.h + 2, p.d + 2};
                const uint32_t constants[] = {pack_threads, pack_pixels, p.ic, pixel_block(p.ic),
                                              p.ic == 128 && info.subgroup_size == 32, cached, shifted};
                PixelParameters norm{};
                norm.src        = p.src_offset;
                norm.frame_size = p.w * p.h;
                norm.aux_offset = p.previous_offset;
                norm.divisor    = p.ic;
                norm.stride     = norm.frame_size * p.d;
                std::memcpy(&norm.eps, ggml_ext_op_attributes(dst), sizeof(norm.eps));
                const ggml_ext_vulkan_pipeline pipeline{"sd.norm_pack3d.vulkan", norm_pack3d, sizeof(norm_pack3d), 3,
                                                        sizeof(norm), constants, uint32_t(std::size(constants)), 0, true};
                if (service->dispatch(e->backend, &pipeline, a, &norm, groups) != GGML_STATUS_SUCCESS)
                    return GGML_STATUS_FAILED;
            } else if (service->dispatch(e->backend, &pa, a, &p, ga) != GGML_STATUS_SUCCESS) {
                return GGML_STATUS_FAILED;
            }
            if (service->dispatch(e->backend, &pb, b, &p, gb) != GGML_STATUS_SUCCESS)
                return GGML_STATUS_FAILED;
            return service->dispatch(e->backend, &pc, c, &p, gc);
        }

        static void register_kernels(ggml_backend_dev_t device) {
            ggml_ext_vulkan_device_info info;
            if (sizeof(sd_vulkan_shaders::conv3d_cm1) <= 4 ||
                !api(device)->device_info(device, &info) || info.fusion_disabled || !info.float16 || !info.full_subgroups ||
                !info.subgroup_size_control || info.subgroup_min_size > 32 || info.subgroup_max_size < 32 ||
                info.max_push_constants < sizeof(Parameters) || std::getenv("GGML_VK_DISABLE_CONV_HALO"))
                return;
            auto* units         = sd_vulkan_bf16::active_compute_units(device);
            const auto* compute = compute_api(device);
            ggml_ext_vulkan_compute_info props;
            if (!units || !*units || !compute || !compute->properties(device, &props) || props.graph_optimization_disabled ||
                props.shared_memory < filter_shared_bytes)
                return;
            ggml_ext_vulkan_matrix_properties prop;
            for (uint32_t i = 0; compute->matrix_properties(device, i, &prop); ++i) {
                if (prop.flexible || prop.workgroup_scope || prop.saturating || prop.a != GGML_TYPE_F16 ||
                    prop.b != GGML_TYPE_F16 || prop.accumulator != GGML_TYPE_F16 || prop.result != GGML_TYPE_F16 ||
                    prop.m != edge || prop.n != edge || prop.k != edge)
                    continue;
                ggml_ext_kernel_desc desc = {};
                desc.abi_version          = GGML_EXT_ABI_VERSION;
                desc.name                 = "sd.conv3d_replicate.vulkan.v1";
                desc.op                   = GGML_OP_CUSTOM;
                desc.custom_op            = sd_ggml_conv3d_replicate_op();
                desc.user_data            = units;
                desc.supports             = supports;
                desc.match                = match_residual;
                // Unrolling improves RDNA throughput but increases the NVIDIA driver's pipeline compilation time.
                desc.execute = sd_backend_is_amd_vulkan(device) ? execute<true> : execute<false>;
                desc.prepare = [](ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* workspace, void*) {
                    const auto* conv = nodes[0];
                    *workspace       = input_bytes(conv->src[1]) + ggml_nbytes(conv->src[0]);
                    return GGML_STATUS_SUCCESS;
                };
                desc.destroy = [](void*, void*) {};
                GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_GRAPH_SCRATCH));
                if (props.subgroup_arithmetic && info.subgroup_shuffle && (info.subgroup_size == 32 || info.subgroup_size == 64) &&
                    info.max_group_invocations >= pack_threads && info.max_group_size[0] >= pack_threads &&
                    props.shared_memory >= pixel_shared_bytes(pack_pixels, max_pixel_block)) {
                    desc.name      = "sd.norm_conv3d_replicate.vulkan.v1";
                    desc.custom_op = sd_ggml_norm_conv3d_replicate_op();
                    GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, GGML_EXT_KERNEL_GRAPH_SCRATCH));
                }
                return;
            }
        }
    }

    static int match_pixel(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
        const int count = sd_pixel_norm_match(graph, first);
        if (!count)
            return 0;
        auto* g             = const_cast<ggml_cgraph*>(graph);
        const auto* x       = ggml_graph_node(g, first)->src[0];
        const auto channels = x->ne[0];
        if (channels < pixel_lanes || channels > max_pixel_channels)
            return 0;
        const auto pixels = pixel_positions(uint32_t(channels));
        ggml_ext_vulkan_device_info info;
        if (!api(device)->device_info(device, &info) || info.fusion_disabled || !info.full_subgroups || !info.subgroup_shuffle ||
            (info.subgroup_size != 32 && info.subgroup_size != 64) || !fits_buffer(x, info) ||
            info.max_group_invocations < pixel_threads || info.max_group_size[0] < pixel_threads ||
            info.max_push_constants < sizeof(PixelParameters) ||
            (uint64_t(x->ne[1]) + pixels - 1) / pixels > uint64_t(info.max_group_count[0]) * info.max_group_count[1])
            return 0;
        const auto* compute = compute_api(device);
        ggml_ext_vulkan_compute_info props;
        if (!compute || !compute->properties(device, &props) || !props.subgroup_arithmetic ||
            props.shared_memory < pixel_shared_bytes(pixels, uint32_t(channels)))
            return 0;
        // The two edge slices, copies and concatenations must all be internal to this match.
        constexpr int tail = 8;
        if (first + count + tail <= ggml_graph_n_nodes(g)) {
            auto node    = [&](int offset) { return ggml_graph_node(g, first + count + offset); };
            auto* view   = node(0);
            auto* act    = node(1);
            auto* padded = node(tail - 1);
            if (view->op == GGML_OP_RESHAPE && view->src[0] == node(-1) && act->op == GGML_OP_UNARY &&
                act->src[0] == view && ggml_get_unary_op(act) == GGML_UNARY_OP_SILU && act->ne[3] == channels &&
                bounded(act, info) && bounded(padded, info) && sd_depth_replicate_source(padded) == act &&
                padded->src[0] == node(4) && padded->src[1] == node(6) && node(4)->src[0] == node(3) &&
                node(3)->src[0] == node(2) && node(6)->src[0] == node(5))
                return count + tail;
        }
        if (first + count + 2 <= ggml_graph_n_nodes(g)) {
            const auto* view = ggml_graph_node(g, first + count);
            const auto* act  = ggml_graph_node(g, first + count + 1);
            if (view->op == GGML_OP_RESHAPE && view->src[0] == ggml_graph_node(g, first + count - 1) &&
                act->op == GGML_OP_UNARY && !act->view_src && act->src[0] == view &&
                ggml_get_unary_op(act) == GGML_UNARY_OP_SILU && bounded(act, info))
                return count + 2;
        }
        return count;
    }

    static int match_pixel_slice(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void* data) {
        const int count = match_pixel(device, graph, first, data);
        return count == sd_pixel_norm_count + 2 && sd_pixel_norm_slice(graph, first, count) ? count + 2 : 0;
    }

    static int match_bias(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 2 > ggml_graph_n_nodes(g))
            return 0;
        const auto* add  = ggml_graph_node(g, first);
        const auto* bias = add->src[1];
        const auto* next = ggml_graph_node(g, first + 1);
        ggml_ext_vulkan_device_info info;
        if (add->src[0]->op != GGML_OP_CONV_3D || next->src[0] != add ||
            bias->ne[3] != add->ne[3] || ggml_nelements(bias) != add->ne[3] ||
            !api(device)->device_info(device, &info) || info.fusion_disabled ||
            !bounded(add, info) || !bounded(add->src[0], info) || !bounded(bias, info))
            return 0;
        const auto spatial = ggml_nelements(add) / add->ne[3];
        if (next->op == GGML_OP_ADD && ggml_are_same_shape(add, next->src[1]) &&
            bounded(next->src[1], info) && bounded(next, info) && info.max_group_invocations >= 128 &&
            info.max_group_size[0] >= 128 && (spatial + 127) / 128 <= info.max_group_count[0] &&
            add->ne[3] <= info.max_group_count[1])
            return 2;
        if (next->op != GGML_OP_RESHAPE || next->ne[0] != spatial || next->ne[1] != add->ne[3] ||
            first + 3 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* transpose = ggml_graph_node(g, first + 2);
        if (transpose->op != GGML_OP_TRANSPOSE || transpose->src[0] != next || ggml_graph_node(g, first + 3)->src[0] != transpose)
            return 0;
        const int count = match_pixel(device, graph, first + 3, nullptr);
        return count ? count + 3 : 0;
    }

    static ggml_status pixel_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        if (count == 2) {
            const auto* dst                          = nodes[1];
            const ggml_ext_vulkan_binding bindings[] = {{nodes[0]->src[0]}, {nodes[0]->src[1]}, {dst->src[1]}, {dst}};
            struct {
                uint32_t spatial, offsets[4];
            } p{uint32_t(ggml_nelements(dst) / dst->ne[3])};
            const ggml_ext_vulkan_pipeline pipeline{"sd.bias_residual.vulkan", sd_vulkan_shaders::bias_residual,
                                                    sizeof(sd_vulkan_shaders::bias_residual), 4, sizeof(p)};
            return dispatch_tile(e->backend, pipeline, bindings, p, p.spatial, uint32_t(dst->ne[3])) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
        const auto device                        = ggml_backend_get_device(e->backend);
        const auto* service                      = api(device);
        const bool biased                        = nodes[0]->op == GGML_OP_ADD;
        const auto* src                          = nodes[biased ? 3 : 0]->src[0];
        const auto* dst                          = nodes[count - 1];
        const ggml_ext_vulkan_binding bindings[] = {{biased ? nodes[0]->src[0] : src}, {dst}, {biased ? nodes[0]->src[1] : src}};
        ggml_ext_vulkan_buffer_info input, output, bias;
        ggml_ext_vulkan_device_info info;
        if (!service->device_info(device, &info) || !service->buffer_info(e->backend, &bindings[0], &input) ||
            !service->buffer_info(e->backend, &bindings[1], &output) || !service->buffer_info(e->backend, &bindings[2], &bias))
            return GGML_STATUS_FAILED;
        PixelParameters p{uint32_t(src->ne[1]), input.shader_offset / 4, output.shader_offset / 4, uint32_t(dst->ne[0] * dst->ne[1])};
        p.stride         = p.spatial;
        const bool slice = count == sd_pixel_norm_count + 4;
        if (slice) {
            p.src += uint32_t(nodes[count - 2]->view_offs / sizeof(float));
            p.spatial = uint32_t(ggml_nelements(dst) / src->ne[0]);
        }
        p.aux_offset = bias.shader_offset / 4;
        p.divisor    = uint32_t(src->ne[0]);
        std::memcpy(&p.eps, nodes[biased ? 5 : 2]->op_params, sizeof(p.eps));
        const uint32_t pixels      = pixel_positions(p.divisor);
        const uint32_t tiles       = (p.spatial + pixels - 1) / pixels;
        const uint32_t ny          = (uint64_t(tiles) + info.max_group_count[0] - 1) / info.max_group_count[0];
        const uint32_t groups[]    = {(tiles + ny - 1) / ny, ny, 1};
        const uint32_t channels    = uint32_t(src->ne[0]);
        const uint32_t constants[] = {pixel_threads, pixels, channels, pixel_block(channels), channels == 128 && info.subgroup_size == 32,
                                      dst->op == GGML_OP_CONCAT, biased, dst->op == GGML_OP_UNARY || slice};
        const ggml_ext_vulkan_pipeline pipeline{"sd.pixel_norm.vulkan", sd_vulkan_shaders::pixel_norm,
                                                sizeof(sd_vulkan_shaders::pixel_norm), 3, sizeof(p), constants,
                                                uint32_t(std::size(constants)), 0, true};
        return service->dispatch(e->backend, &pipeline, bindings, &p, groups);
    }

    struct AudioParameters {
        int32_t samples;
        float eps;
        uint32_t offsets[6];
    };
    static constexpr uint32_t audio_tile        = 128;
    static constexpr uint32_t audio_constants[] = {audio_tile, SDAudioActivation1D::taps, SDAudioActivation1D::ratio};
    static_assert(SDAudioActivation1D::ratio == 2 && SDAudioActivation1D::taps % SDAudioActivation1D::ratio == 0 &&
                  SDAudioActivation1D::taps <= audio_tile);

    static bool audio_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        return service && service->device_info(device, &info) && !info.fusion_disabled && sd_ggml_audio_activation1d_describe(dst) &&
               fits_buffer(dst, info) && fits_buffer(dst->src[0], info) && fits_buffer(dst->src[1], info) &&
               fits_buffer(dst->src[2], info) && fits_buffer(dst->src[3], info) && fits_buffer(dst->src[4], info) &&
               info.max_group_size[0] >= audio_tile && info.max_group_invocations >= audio_tile &&
               info.max_push_constants >= sizeof(AudioParameters) &&
               (dst->ne[0] + audio_tile - 1) / audio_tile <= info.max_group_count[0] && dst->ne[1] <= info.max_group_count[1];
    }

    static ggml_status audio_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto* service = api(ggml_backend_get_device(e->backend));
        const auto* dst     = nodes[0];
        if (!service)
            return GGML_STATUS_FAILED;
        const ggml_ext_vulkan_binding bindings[] = {{dst->src[0]}, {dst->src[1]}, {dst->src[2]}, {dst->src[3]}, {dst->src[4]}, {dst}};
        AudioParameters p{int32_t(dst->ne[0]), SDAudioActivation1D::eps};
        for (size_t i = 0; i < std::size(bindings); ++i) {
            ggml_ext_vulkan_buffer_info buffer;
            if (!service->buffer_info(e->backend, &bindings[i], &buffer))
                return GGML_STATUS_FAILED;
            p.offsets[i] = uint32_t(buffer.shader_offset / ggml_element_size(bindings[i].tensor));
        }
        const bool half         = dst->src[2]->type == GGML_TYPE_F16;
        const uint32_t groups[] = {(uint32_t(p.samples) + audio_tile - 1) / audio_tile, uint32_t(dst->ne[1]), 1};
        const ggml_ext_vulkan_pipeline pipeline{
            "sd.audio_activation1d.vulkan",
            half ? sd_vulkan_shaders::audio_activation1d_f16 : sd_vulkan_shaders::audio_activation1d_f32,
            half ? sizeof(sd_vulkan_shaders::audio_activation1d_f16) : sizeof(sd_vulkan_shaders::audio_activation1d_f32),
            uint32_t(std::size(bindings)), sizeof(p), audio_constants, uint32_t(std::size(audio_constants))};
        return service->dispatch(e->backend, &pipeline, bindings, &p, groups);
    }

    static bool pad_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        SDVAEPad3DParams pad;
        return service && service->device_info(device, &info) && sd_ggml_vae_pad_3d_describe(dst, &pad) &&
               bounded(dst, info) && bounded(dst->src[0], info) && info.max_group_size[0] >= 32 && info.max_group_size[1] >= 8 &&
               info.max_group_invocations >= 256 && info.max_push_constants >= sizeof(PadParameters) &&
               (dst->ne[0] + 31) / 32 <= info.max_group_count[0] && (dst->ne[1] + 7) / 8 <= info.max_group_count[1] &&
               dst->ne[2] * dst->ne[3] <= info.max_group_count[2];
    }

    static ggml_status pad_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto* service                      = api(ggml_backend_get_device(e->backend));
        const auto* dst                          = nodes[0];
        const auto* src                          = dst->src[0];
        const ggml_ext_vulkan_binding bindings[] = {{src}, {dst}};
        ggml_ext_vulkan_buffer_info input, output;
        SDVAEPad3DParams pad;
        if (!service || !sd_ggml_vae_pad_3d_describe(dst, &pad) ||
            !service->buffer_info(e->backend, &bindings[0], &input) || !service->buffer_info(e->backend, &bindings[1], &output))
            return GGML_STATUS_FAILED;
        const PadParameters p{uint32_t(src->ne[0]), uint32_t(src->ne[1]), uint32_t(src->ne[2]),
                              uint32_t(dst->ne[0]), uint32_t(dst->ne[1]), uint32_t(dst->ne[2]),
                              uint32_t(pad.left), uint32_t(pad.top), uint32_t(pad.front),
                              input.shader_offset / 4, output.shader_offset / 4};
        const uint32_t groups[] = {(p.out_width + 31) / 32, (p.out_height + 7) / 8, uint32_t(dst->ne[2] * dst->ne[3])};
        const ggml_ext_vulkan_pipeline pipeline{"sd.vae_pad_3d.vulkan", sd_vulkan_shaders::vae_pad_3d,
                                                sizeof(sd_vulkan_shaders::vae_pad_3d), 2, sizeof(p)};
        return service->dispatch(e->backend, &pipeline, bindings, &p, groups);
    }

    static bool frame_norm_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        SDVAEFrameNormParams norm;
        // Workgroup limits alone do not prevent device loss in full encoder graphs on older drivers.
        return service && service->device_info(device, &info) && !info.fusion_disabled && sd_ggml_vae_frame_norm_describe(dst, &norm) &&
               bounded(dst, info) && bounded(dst->src[0], info) && bounded(dst->src[1], info) && bounded(dst->src[2], info) &&
               info.max_group_size[0] >= 512 && info.max_group_invocations >= 512 && info.max_push_constants >= sizeof(FrameNormParameters) &&
               dst->ne[0] * dst->ne[1] % 512 == 0 && dst->ne[3] / dst->src[1]->ne[0] * norm.groups <= info.max_group_count[0] &&
               dst->ne[2] <= info.max_group_count[1] && (sd_vulkan::has_workgroup_f16_coopmat(device) || (dst->ne[2] == 1 && sd_backend_is_amd_vulkan(device)));
    }

    static ggml_status frame_norm_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int, void*, void*) {
        const auto* service                      = api(ggml_backend_get_device(e->backend));
        const auto* dst                          = nodes[0];
        const ggml_ext_vulkan_binding bindings[] = {{dst->src[0]}, {dst->src[1]}, {dst->src[2]}, {dst}};
        ggml_ext_vulkan_buffer_info buffers[4];
        SDVAEFrameNormParams norm;
        if (!service || !sd_ggml_vae_frame_norm_describe(dst, &norm))
            return GGML_STATUS_FAILED;
        for (int i = 0; i < 4; ++i)
            if (!service->buffer_info(e->backend, &bindings[i], &buffers[i]))
                return GGML_STATUS_FAILED;
        const auto channels = dst->src[1]->ne[0];
        const FrameNormParameters p{uint32_t(dst->ne[0] * dst->ne[1]), uint32_t(dst->ne[2]), uint32_t(norm.groups),
                                    uint32_t(channels / norm.groups), norm.eps, buffers[0].shader_offset / 4,
                                    buffers[1].shader_offset / 4, buffers[2].shader_offset / 4, buffers[3].shader_offset / 4};
        const uint32_t groups[] = {uint32_t(dst->ne[3] / channels * norm.groups), p.frames, 1};
        const ggml_ext_vulkan_pipeline pipeline{"sd.vae_frame_norm.vulkan", sd_vulkan_shaders::vae_frame_norm,
                                                sizeof(sd_vulkan_shaders::vae_frame_norm), 4, sizeof(p)};
        return service->dispatch(e->backend, &pipeline, bindings, &p, groups);
    }

    static bool glu_supported(ggml_backend_dev_t device, const ggml_tensor* dst, const ggml_tensor* input, const ggml_tensor* bias) {
        const auto* service = api(device);
        ggml_ext_vulkan_device_info info;
        return service && service->device_info(device, &info) && !info.fusion_disabled &&
               info.max_group_size[0] >= 256 && info.max_group_invocations >= 256 && info.max_push_constants >= sizeof(GLUParameters) &&
               bounded(dst, info) && bounded(input, info) && bounded(bias, info) &&
               (dst->ne[0] + 255) / 256 <= info.max_group_count[0] && ggml_nrows(dst) <= info.max_group_count[1];
    }

    static bool swiglu_supports(ggml_backend_dev_t device, const ggml_tensor* dst, void*) {
        return sd_ggml_swiglu_bias_describe(dst) && glu_supported(device, dst, dst->src[0], dst->src[1]);
    }

    static int match_geglu(ggml_backend_dev_t device, const ggml_cgraph* graph, int first, void*) {
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* add = ggml_graph_node(g, first);
        const auto* glu = ggml_graph_node(g, first + 1);
        if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_GEGLU || glu->op_params[1] != 1 ||
            glu->src[0] != add || glu->src[1] || glu->view_src || glu->data || glu->buffer ||
            add->view_src || add->type != GGML_TYPE_F32)
            return 0;
        const auto* input = add->src[0];
        const auto* bias  = add->src[1];
        return input->ne[0] == 2 * glu->ne[0] && bias->ne[0] == input->ne[0] && ggml_is_vector(bias) &&
                       ggml_are_same_shape(add, input) && glu_supported(device, glu, input, bias)
                   ? 2
                   : 0;
    }

    static ggml_status glu_execute(const ggml_ext_execution_context* e, ggml_tensor* const* nodes, int count, void*, void*) {
        const auto* service                      = api(ggml_backend_get_device(e->backend));
        const auto* dst                          = nodes[count - 1];
        const ggml_ext_vulkan_binding bindings[] = {{nodes[0]->src[0]}, {nodes[0]->src[1]}, {dst}};
        ggml_ext_vulkan_buffer_info buffers[3];
        if (!service)
            return GGML_STATUS_FAILED;
        for (int i = 0; i < 3; ++i)
            if (!service->buffer_info(e->backend, &bindings[i], &buffers[i]))
                return GGML_STATUS_FAILED;
        const GLUParameters p{uint32_t(dst->ne[0]), buffers[0].shader_offset / 4,
                              buffers[1].shader_offset / 4, buffers[2].shader_offset / 4};
        const uint32_t groups[] = {(p.columns + 255) / 256, uint32_t(ggml_nrows(dst)), 1};
        const uint32_t geglu    = dst->op == GGML_OP_GLU;
        const ggml_ext_vulkan_pipeline pipeline{geglu ? "sd.geglu_bias.vulkan" : "sd.swiglu_bias.vulkan",
                                                sd_vulkan_shaders::swiglu_bias, sizeof(sd_vulkan_shaders::swiglu_bias),
                                                3, sizeof(p), &geglu, 1};
        return service->dispatch(e->backend, &pipeline, bindings, &p, groups);
    }

}

void sd_ggml_register_vulkan_vae(ggml_backend_dev_t device) {
    if (!sd_vulkan_vae::api(device))
        return;
    sd_vulkan_vae::conv3d::register_kernels(device);
    ggml_ext_kernel_desc desc = {};
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "sd.vae_pad_3d.vulkan.v1";
    desc.op                   = GGML_OP_CUSTOM;
    desc.custom_op            = sd_ggml_vae_pad_3d_op();
    desc.priority             = 100;
    desc.supports             = sd_vulkan_vae::pad_supports;
    desc.execute              = sd_vulkan_vae::pad_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name      = "sd.swiglu_bias.vulkan.v1";
    desc.custom_op = sd_ggml_swiglu_bias_op();
    desc.supports  = sd_vulkan_vae::swiglu_supports;
    desc.execute   = sd_vulkan_vae::glu_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name      = "sd.vae_frame_norm.vulkan.v1";
    desc.custom_op = sd_ggml_vae_frame_norm_op();
    desc.supports  = sd_vulkan_vae::frame_norm_supports;
    desc.execute   = sd_vulkan_vae::frame_norm_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name      = "sd.audio_activation1d.vulkan.v1";
    desc.custom_op = sd_ggml_audio_activation1d_op();
    desc.supports  = sd_vulkan_vae::audio_supports;
    desc.execute   = sd_vulkan_vae::audio_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name      = "sd.temporal_pad.vulkan.v1";
    desc.op        = GGML_OP_CONCAT;
    desc.custom_op = nullptr;
    desc.supports  = nullptr;
    desc.match     = sd_vulkan_vae::match_temporal_pad;
    desc.execute   = sd_vulkan_vae::temporal_pad_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name    = "sd.depth_to_space.vulkan.v1";
    desc.op      = GGML_OP_CONT;
    desc.match   = sd_vulkan_vae::match_shuffle;
    desc.execute = sd_vulkan_vae::shuffle_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name    = "sd.pixel_norm_slice.vulkan.v1";
    desc.match   = sd_vulkan_vae::match_pixel_slice;
    desc.execute = sd_vulkan_vae::pixel_execute;
    ++desc.priority;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    --desc.priority;
    desc.name    = "sd.pixel_norm.vulkan.v1";
    desc.match   = sd_vulkan_vae::match_pixel;
    desc.execute = sd_vulkan_vae::pixel_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name  = "sd.conv3d_bias.vulkan.v1";
    desc.op    = GGML_OP_ADD;
    desc.match = sd_vulkan_vae::match_bias;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
    desc.name      = "sd.geglu_bias.vulkan.v1";
    desc.op        = GGML_OP_ADD;
    desc.custom_op = nullptr;
    desc.supports  = nullptr;
    desc.match     = sd_vulkan_vae::match_geglu;
    desc.execute   = sd_vulkan_vae::glu_execute;
    GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
}
