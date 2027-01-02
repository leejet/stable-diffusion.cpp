#include "dgl/ops/rd_flow_sampling.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "dgl/models/dit.h"
#include "dgl/ops/predictor.h"
#include "dgl/run_events.h"
#include "model/diffusion/rd_flow.hpp"
#include "model/diffusion/rd_flow_sampler.hpp"

namespace sd::dgl::ops {
    using RDFlow::RDFlowPalette;
    using RDFlow::RDFlowRGB;
    using RDFlow::RDFlowSampler;
    using RDFlow::RDFlowSamplerParams;

    RDFlowSampleResult rd_flow_sample(const sd::Tensor<float>& noise,
                                      const Predictor& predictor,
                                      const RDFlowSampleArgs& args,
                                      RunEvents& events) {
        const auto& leaf = primary_predictor(predictor);
        auto& dit        = leaf.dit();
        // Prepare the model before touching it: the scope may (re)build the diffusion
        // model, so the runner is only taken once preparation succeeded and the
        // callbacks below then use the current model.
        models::Model::ExecutionScope scope(dit);
        scope.require_ready();
        auto* runner = dynamic_cast<RDFlow::RDFlowRunner*>(dit.diffusion_model.get());
        if (!runner)
            throw std::runtime_error("rd_flow::sample requires an RD Flow diffusion model");
        // The rd_flow conditioner keeps the prompt embeddings in c_crossattn
        // ([hidden, tokens]) and the token key-padding mask in c_vector ([tokens]).
        const auto& text = leaf.condition.c_crossattn;
        const auto& mask = leaf.condition.c_vector;
        if (text.empty() || mask.empty())
            throw std::runtime_error("rd_flow::sample needs prompt conditioning");

        // Noise is an image tensor: [n, n, 4, batch] with the colour axis second to
        // last. A [4, n, n, 1] tensor is the same sprite with the colour axis first,
        // which is also the order a fixed seed fills a tensor in when the reference
        // draws it channel-last, so both orders are accepted.
        const auto& shape = noise.shape();
        bool colour_first = shape.size() == 4 && shape[0] == 4 && shape[3] == 1;
        if (shape.size() != 4 || shape[3] < 1 || (!colour_first && (shape[2] != 4 || shape[3] != 1)))
            throw std::runtime_error("rd_flow::sample expects noise shaped [n, n, 4, batch] or [4, n, n, 1]");
        const int64_t width  = colour_first ? shape[1] : shape[0];
        const int64_t height = colour_first ? shape[2] : shape[1];
        if (width != height)
            throw std::runtime_error("rd_flow::sample draws square sprites; width and height must match");
        if (width != 64)
            throw std::runtime_error("rd_flow::sample draws 64 x 64 sprites only");
        const int64_t n     = width;
        const int64_t batch = colour_first ? 1 : shape[3];
        if (batch != 1)
            throw std::runtime_error("rd_flow::sample draws one sprite per call");

        sd::Tensor<float> start(std::vector<int64_t>{n, n, 4, batch});
        if (colour_first) {
            for (int64_t y = 0; y < n; ++y)
                for (int64_t x = 0; x < n; ++x)
                    for (int64_t c = 0; c < 4; ++c)
                        start[x + n * (y + n * c)] = noise[c + 4 * (x + n * y)];
        } else {
            std::memcpy(start.data(), noise.data(), sizeof(float) * (size_t)start.numel());
        }

        RDFlowSampler sampler;
        RDFlowSamplerParams& params = sampler.params;
        params.steps                = args.steps;
        params.guidance             = args.guidance;
        params.interval_lo          = args.interval_lo;
        params.interval_hi          = args.interval_hi;
        params.shift                = args.shift;
        params.palette_at           = args.palette_at;
        params.pointer_from         = args.pointer_from;
        params.commit_from          = args.commit_from;
        params.commit_thresh        = args.commit_thresh;
        params.max_colours          = args.max_colours;
        params.merge                = args.merge;
        params.bg_mode              = args.bg_mode;
        params.source               = args.source;
        for (const auto& colours : args.locked)
            sampler.locked.push_back(RDFlow::parse_hex(colours, true));

        // The drawing model is called directly: the sampler works in model space
        // (the network predicts the clean sprite), which is what the shared solver
        // would have to be told to believe.
        const int n_threads = dit.n_threads;
        sampler.predict     = [runner, n_threads](const RDFlow::RDFlowRunner::Request& request, sd::Tensor<float>& x_hat,
                                              sd::Tensor<float>& feats) {
            auto prediction = runner->predict(request, n_threads);
            if (prediction.x_hat.empty())
                throw std::runtime_error("rd-flow-64 prediction failed");
            x_hat = std::move(prediction.x_hat);
            feats = std::move(prediction.feats);
        };
        sampler.pointer = [runner, n_threads](const sd::Tensor<float>& feats, const RDFlowPalette& palette) {
            const auto tensors = RDFlow::rd_flow_palette_tensors(palette);
            RDFlow::RDFlowRunner::Palette pal;
            pal.rgb     = &tensors.rgb;
            pal.valid   = &tensors.valid;
            pal.ramp    = &tensors.ramp;
            pal.level   = &tensors.level;
            pal.P       = palette.P;
            auto logits = runner->pointer_logits(feats, pal, palette.B, n_threads);
            if (logits.empty())
                throw std::runtime_error("rd-flow-64 pointer head failed");
            return logits;
        };
        // Report finished steps so progress and cancel work for a model that does
        // not run through the shared solver; check_cancelled aborts the loop.
        events.begin_sample(args.steps);
        sampler.on_step = [&events](int completed, int total) {
            events.sample_step(completed, total);
            events.check_cancelled();
        };

        const auto output = sampler.run(start, text, mask, n, n_threads);

        // The palette array always has RD_FLOW_SLOTS rows; only the leading valid
        // ones were drawn with.
        const int64_t colours = output.palette.empty() ? 0 : output.palette.count_valid(0);
        const int64_t pixels  = n * n;
        std::vector<RDFlowRGB> used(output.palette.rgb.begin(), output.palette.rgb.begin() + colours);
        const auto rgba = RDFlow::palette_decode(used, output.tokens.data(), size_t(pixels));

        // Pixels leave as image tensors: [width, height, 4, batch], colour axis
        // second to last, values in 0..1 for image::to_u8.
        std::vector<float> image(size_t(pixels) * 4, 0.f);
        for (int64_t p = 0; p < pixels; ++p)
            for (int64_t c = 0; c < 4; ++c)
                image[size_t(c) * pixels + size_t(p)] = float(rgba[size_t(p) * 4 + size_t(c)]) / 255.f;
        std::vector<int32_t> rgb(size_t(colours) * 3, 0), tokens(size_t(pixels), 0);
        for (int64_t q = 0; q < colours; ++q) {
            // [3, colours] with the colour axis first, so one slot is three
            // consecutive values: red, green, blue.
            rgb[3 * q + 0] = used[size_t(q)].r;
            rgb[3 * q + 1] = used[size_t(q)].g;
            rgb[3 * q + 2] = used[size_t(q)].b;
        }
        std::copy(output.tokens.begin(), output.tokens.begin() + pixels, tokens.begin());

        // A zero-length tensor cannot be built from a null pointer, and a drawing
        // with no colours at all (too few steps) is legal.
        static const int32_t unused_colour[3] = {0, 0, 0};
        RDFlowSampleResult result;
        result.image   = make_tensor(SD_TENSOR_F32, std::vector<int64_t>{width, height, 4, batch}, image.data(), image.size() * sizeof(float));
        result.palette = make_tensor(SD_TENSOR_I32, std::vector<int64_t>{3, colours}, colours ? rgb.data() : unused_colour, size_t(colours) * 3 * sizeof(int32_t));
        result.tokens  = make_tensor(SD_TENSOR_I32, std::vector<int64_t>{width, height, 1, 1}, tokens.data(), tokens.size() * sizeof(int32_t));
        return result;
    }
}  // namespace sd::dgl::ops
