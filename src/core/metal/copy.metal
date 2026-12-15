#include <metal_stdlib>
using namespace metal;

// Same layout as SDMetalCopyArgs in copy.mm. The destination is contiguous and holds the source's elements in
// order; ne is the source shape and nb its strides in bytes. The transpose kernel tiles source dim 0 against
// dim k and walks dims p and q through the grid; ds* are the destination's element strides of those dims.
struct SDMetalCopyArgs {
    int64_t ne[4];
    int64_t nb[4];
    int64_t nbk, nbp, nbq;
    int64_t dsk, dsp, dsq;
    int32_t nek, nep;
    int32_t pad[2];
};

// ggml's kernel_cpy gives each thread one element and recomputes its 4-D position with 64-bit divisions,
// which keeps large copies far below memory bandwidth.
template <typename T0, typename T1>
kernel void sd_copy_linear(
    constant SDMetalCopyArgs& args [[buffer(0)]],
    device const char* src [[buffer(1)]],
    device char* dst [[buffer(2)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tpitg [[thread_index_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]]) {
    device const T0* s = (device const T0*)src;
    device T1* d       = (device T1*)dst;
    const int64_t base = int64_t(tgpig) * ntg * 4 + tpitg;
    for (int j = 0; j < 4; ++j) {
        const int64_t i = base + j * int64_t(ntg);
        if (i < args.ne[0]) {
            d[i] = T1(s[i]);
        }
    }
}

// Rows that are contiguous in the source.
template <typename T0, typename T1>
kernel void sd_copy_rows(
    constant SDMetalCopyArgs& args [[buffer(0)]],
    device const char* src [[buffer(1)]],
    device char* dst [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tpitg [[thread_index_in_threadgroup]],
    uint3 ntg [[threads_per_threadgroup]]) {
    const int64_t i0 = int64_t(tgpig.x) * ntg.x + tpitg;
    if (i0 >= args.ne[0]) {
        return;
    }
    const uint i1      = tgpig.y;
    const uint i2      = tgpig.z % uint(args.ne[2]);
    const uint i3      = tgpig.z / uint(args.ne[2]);
    device const T0* s = (device const T0*)(src + i1 * args.nb[1] + i2 * args.nb[2] + i3 * args.nb[3]);
    device T1* d       = (device T1*)dst + ((int64_t(i3) * args.ne[2] + i2) * args.ne[1] + i1) * args.ne[0];
    d[i0]              = T1(s[i0]);
}

// Permuted copies: 32 x 32 tiles staged through threadgroup memory, read along the source's dim k and written
// along the destination's dim 0, so both sides stay coalesced. Threadgroups are 32 x 8 threads.
template <typename T0, typename T1>
kernel void sd_copy_transpose(
    constant SDMetalCopyArgs& args [[buffer(0)]],
    device const char* src [[buffer(1)]],
    device char* dst [[buffer(2)]],
    threadgroup T0* tile [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tpitg [[thread_position_in_threadgroup]]) {
    const int64_t x0 = int64_t(tgpig.x) * 32;
    const int64_t y0 = int64_t(tgpig.y) * 32;
    const uint ip    = tgpig.z % uint(args.nep);
    const uint iq    = tgpig.z / uint(args.nep);
    const uint tx    = tpitg.x;
    const uint ty    = tpitg.y;

    device const char* s = src + ip * args.nbp + iq * args.nbq;
    for (uint r = 0; r < 32; r += 8) {
        const int64_t i0 = x0 + ty + r;
        const int64_t ik = y0 + tx;
        if (i0 < args.ne[0] && ik < args.nek) {
            tile[(ty + r) * 33 + tx] = *(device const T0*)(s + i0 * args.nb[0] + ik * args.nbk);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device T1* d = (device T1*)dst + ip * args.dsp + iq * args.dsq;
    for (uint r = 0; r < 32; r += 8) {
        const int64_t i0 = x0 + tx;
        const int64_t ik = y0 + ty + r;
        if (i0 < args.ne[0] && ik < args.nek) {
            d[i0 + ik * args.dsk] = T1(tile[tx * 33 + ty + r]);
        }
    }
}

#define SD_COPY_KERNELS(N0, T0, N1, T1)                                                           \
    template [[host_name("sd_copy_linear_" N0 "_" N1)]] kernel void sd_copy_linear<T0, T1>(       \
        constant SDMetalCopyArgs&, device const char*, device char*, uint, uint, uint);           \
    template [[host_name("sd_copy_rows_" N0 "_" N1)]] kernel void sd_copy_rows<T0, T1>(           \
        constant SDMetalCopyArgs&, device const char*, device char*, uint3, uint, uint3);         \
    template [[host_name("sd_copy_transpose_" N0 "_" N1)]] kernel void sd_copy_transpose<T0, T1>( \
        constant SDMetalCopyArgs&, device const char*, device char*, threadgroup T0*, uint3, uint3);

SD_COPY_KERNELS("f32", float, "f32", float)
SD_COPY_KERNELS("f32", float, "f16", half)
SD_COPY_KERNELS("f16", half, "f16", half)
SD_COPY_KERNELS("f16", half, "f32", float)
