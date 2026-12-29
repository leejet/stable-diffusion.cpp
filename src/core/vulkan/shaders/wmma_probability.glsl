#include "wmma_layout.h"
#ifdef INT8_PV
#define PROB_TYPE int8_t
#define PROB_VEC i8vec4
#define PACK_PROB pack32
#define UNPACK_PROB unpack8
#else
#define PROB_TYPE float16_t
#define PROB_VEC f16vec2
#define PACK_PROB packFloat2x16
#define UNPACK_PROB unpackFloat2x16
#endif

// The accumulator splits even and odd keys across half-waves. A packed B
// fragment needs one half of the keys, a replicated fragment needs both.
void order_probabilities(inout coopmat<PROB_TYPE, gl_ScopeSubgroup, WMMA_EDGE, WMMA_EDGE, gl_MatrixUseB> fragment) {
    const uint lane = gl_SubgroupInvocationID;
    const int width = PROB_VEC(0).length();
    PROB_VEC words[int(FRAGMENT32) / width];
    [[unroll]] for (int j = 0; j < int(FRAGMENT32) / width; ++j) {
        [[unroll]] for (int i = 0; i < width; ++i)
            words[j][i] = fragment[j * width + i];
    }
    [[unroll]] for (int j = 0; j < fragment.length() / (2 * width); ++j) {
        PROB_VEC local = words[j], send = local;
        if (fragment.length() == FRAGMENT32) {
            const PROB_VEC upper = words[j + int(FRAGMENT32) / (int(PARTS32) * width)];
            local                = lane < WMMA_EDGE ? words[j] : upper;
            send                 = lane < WMMA_EDGE ? upper : words[j];
        }
        const PROB_VEC peer = UNPACK_PROB(subgroupShuffle(PACK_PROB(send), lane ^ WMMA_EDGE));
        [[unroll]] for (int i = 0; i < width; ++i) {
            fragment[2 * (j * width + i)]     = lane < WMMA_EDGE ? local[i] : peer[i];
            fragment[2 * (j * width + i) + 1] = lane < WMMA_EDGE ? peer[i] : local[i];
        }
    }
}
#undef PROB_TYPE
#undef PROB_VEC
#undef PACK_PROB
#undef UNPACK_PROB
