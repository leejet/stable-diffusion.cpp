#pragma once

#include "core/ggml_extensions.h"
#include "runtime.h"

#include <algorithm>

namespace SD_CUDA_NAMESPACE {
    static bool token_concat_view(const ggml_tensor* view) {
        const auto* join = view->src[0];
        if (view->op != GGML_OP_VIEW || !join || join->op != GGML_OP_CONCAT || view->view_src != join ||
            view->view_offs || view->type != GGML_TYPE_F32 || view->ne[3] != 1 || !ggml_is_contiguous(join))
            return false;
        const int axis = join->op_params[0];
        if (axis != 1 && axis != 2)
            return false;
        for (const auto* part : {join->src[0], join->src[1]}) {
            if (!part || part->type != GGML_TYPE_F32 || !ggml_is_contiguous(part) || part->ne[axis] <= 0)
                return false;
        }
        return view->ne[0] == join->ne[0] && view->ne[1] == join->ne[axis] && view->ne[2] == join->ne[3 - axis] &&
               join->ne[3] == 1 && view->nb[1] == join->nb[axis] && view->nb[2] == join->nb[3 - axis];
    }

    // Bring both concat/view pairs next to attention without moving their projections.
    static void delay_key_concat(ggml_cgraph* graph, int index, const ggml_tensor* attn) {
        auto** nodes = ggml_graph_nodes(graph);
        if (nodes[index - 1] != attn->src[2] || nodes[index - 2] != attn->src[2]->src[0])
            return;
        for (int i = index - 3; i > 0; --i) {
            if (nodes[i] == attn->src[1]) {
                if (nodes[i - 1] == nodes[i]->src[0] && i < index - 3)
                    ggml_ext_graph_delay(graph, i - 1, 2, index - 2);
                return;
            }
        }
    }

    static bool concat_inputs_match(ggml_tensor* const* nodes) {
        const auto* attn = nodes[4];
        if (attn->src[1] != nodes[1] || attn->src[2] != nodes[3] || !token_concat_view(nodes[1]) || !token_concat_view(nodes[3]) ||
            nodes[1]->src[0] != nodes[0] || nodes[3]->src[0] != nodes[2])
            return false;
        for (const auto* src : {attn->src[0], nodes[2]->src[0], nodes[2]->src[1]})
            if (std::find(nodes, nodes + 4, src) != nodes + 4)
                return false;
        return true;
    }
}
