#ifndef __SD_DGL_OPS_RD_FLOW_SAMPLING_H__
#define __SD_DGL_OPS_RD_FLOW_SAMPLING_H__

#include "dgl/models/fwd.h"
#include "dgl/tensor.h"

#include <memory>
#include <string>
#include <vector>

namespace sd::dgl {
    class RunEvents;

    namespace ops {
        struct Predictor;

        // rdflow.flow.sample defaults (the CLI/API can move all but the head windows).
        struct RDFlowSampleArgs {
            int steps         = 16;
            float guidance    = 4.f;
            float interval_lo = 0.f, interval_hi = .9f;
            float shift         = 3.f;
            float palette_at    = .6f;
            float pointer_from  = .35f;
            float commit_from   = .55f;
            float commit_thresh = .9f;
            int max_colours     = 64;
            float merge         = .05f;
            int bg_mode         = 2;  // 1 opaque, 2 transparent
            int source          = 6;
            // One locked palette per image ("#rrggbb" tokens); empty means extract
            // the palette from the drawing.
            std::vector<std::vector<std::string>> locked;
        };

        // RD Flow draws pixels *and* the palette they came from, and the palette plus
        // the per-pixel slot is the lossless form of a drawing. The op returns all
        // three so a program can save swatches or re-decode the result.
        struct RDFlowSampleResult {
            std::shared_ptr<sd_tensor_t> image;    // [width, height, 4, batch] float RGBA in 0..1
            std::shared_ptr<sd_tensor_t> palette;  // [3, colours] sRGB bytes in draw order
            std::shared_ptr<sd_tensor_t> tokens;   // [width, height, 1, 1]: 0 transparent, else slot + 1
        };

        // RD Flow draws pixels instead of denoising a latent, so it does not use the
        // shared solver: this runs the reference loop against the drawing model held
        // by the predictor. `noise` is an image tensor, [n, n, 4, batch], or the same
        // sprite with the colour axis first (see the implementation).
        RDFlowSampleResult rd_flow_sample(const sd::Tensor<float>& noise,
                                          const Predictor& predictor,
                                          const RDFlowSampleArgs& args,
                                          RunEvents& events);
    }  // namespace ops
}  // namespace sd::dgl

#endif  // __SD_DGL_OPS_RD_FLOW_SAMPLING_H__
