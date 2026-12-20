#pragma once

#include "ggml-backend.h"

namespace sd_hip {
    bool upload_registered(ggml_backend_t backend, const ggml_tensor& source, ggml_tensor& destination, bool prefetch);
    void release_upload_queue(ggml_backend_t backend);
}
