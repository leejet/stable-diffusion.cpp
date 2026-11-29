#ifndef __SD_DGL_BINDINGS_RD_FLOW_H__
#define __SD_DGL_BINDINGS_RD_FLOW_H__

#include "dgl/value.h"

namespace sd::dgl {
    struct RunState;

    Value sample_rd_flow_tensor(Values& args, RunState& state);
}  // namespace sd::dgl

#endif  // __SD_DGL_BINDINGS_RD_FLOW_H__
