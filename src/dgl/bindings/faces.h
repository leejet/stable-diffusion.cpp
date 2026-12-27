#ifndef __SD_DGL_BINDINGS_FACES_H__
#define __SD_DGL_BINDINGS_FACES_H__

#include "dgl/registry.h"

namespace sd::dgl {
    struct RunState;

    Value detect_faces(Values& args, RunState&);
    // Replaces detect_faces in a dry run.
    Value dry_run_detect_faces(Values& args, RunState&);
    Value align_face(Values& args, RunState&);
    Value paste_face(Values& args, RunState&);
}

#endif  // __SD_DGL_BINDINGS_FACES_H__
