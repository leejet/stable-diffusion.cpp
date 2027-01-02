#ifndef __SD_DGL_BINDINGS_KANDINSKY_S2V_H__
#define __SD_DGL_BINDINGS_KANDINSKY_S2V_H__
#include "dgl/value.h"

namespace sd::dgl {
    struct RunState;
    Value execute_kandinsky_s2v(Values& args, RunState& state, bool pro);
}
#endif  // __SD_DGL_BINDINGS_KANDINSKY_S2V_H__
