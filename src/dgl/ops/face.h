#ifndef __SD_DGL_OPS_FACE_H__
#define __SD_DGL_OPS_FACE_H__

#include <array>
#include <memory>

#include "core/image_warp.h"
#include "dgl/tensor.h"

namespace sd::dgl::ops {
    // Maps image coordinates to the aligned square crop used by FFHQ-trained models.
    sd::AffineMatrix face_alignment(const std::array<float, 10>& landmarks, int size);
    // Cuts out the face as an upright square of the given size.
    std::shared_ptr<sd_tensor_t> align_face(const sd::Image& image, const sd::AffineMatrix& matrix, int size);
    // Returns a copy of the canvas with the face blended in. `matrix` is the one used
    // for alignment; `feather` is the soft border relative to the face size.
    std::shared_ptr<sd_tensor_t> paste_face(const sd::Image& canvas, const sd::Image& face, const sd::AffineMatrix& matrix, float opacity, float feather);
}

#endif
