#include "dgl/bindings/rd_flow.h"

#include "dgl/bindings/arguments.h"
#include "dgl/bindings/values.h"

#include "core/file_access.h"
#include "core/util.h"
#include "dgl/diagnostic.h"
#include "dgl/ops/predictor.h"
#include "dgl/ops/rd_flow_sampling.h"
#include "model/diffusion/rd_flow_sampler.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace sd::dgl {
    // pipeline.parse_hex / read_palette_file: the "palette" argument is either a
    // comma-separated list of "#rrggbb" colours or the path of a palette file
    // (Lospec/paint.net/GIMP/JASC), like `generate.py --palette`. A path is only
    // assumed for a single token that is not a colour, so "#abc,#def" never reads a
    // file.
    static std::vector<std::string> palette_colours(const std::string& text) {
        if (text.empty()) {
            return {};
        }
        const auto is_colour = [](std::string token) {
            while (!token.empty() && (token.front() == ' ' || token.front() == '#'))
                token.erase(token.begin());
            return token.size() == 3 || token.size() == 6 || token.size() == 8;
        };
        if (text.find(',') == std::string::npos && !is_colour(text)) {
            const auto path = std::filesystem::u8path(text);
            std::error_code error;
            if (std::filesystem::is_regular_file(path, error)) {
                require_file_access(text, SD_DGL_FILE_READ);
                std::ifstream file(path);
                if (!file) {
                    throw Error(SD_STATUS_INVALID_ARGUMENT, "rd_flow::sample cannot read palette file '" + text + "'");
                }
                std::stringstream contents;
                contents << file.rdbuf();
                return RDFlow::parse_palette_text(contents.str());
            }
            throw Error(SD_STATUS_INVALID_ARGUMENT,
                        "rd_flow::sample palette '" + text + "' is neither a colour list nor a palette file");
        }
        std::vector<std::string> colours;
        std::stringstream stream(text);
        std::string colour;
        while (std::getline(stream, colour, ',')) {
            if (!colour.empty()) {
                colours.push_back(colour);
            }
        }
        return colours;
    }

    Value sample_rd_flow_tensor(Values& args, RunState& state) {
        const auto predictor = object<ops::Predictor>(args, "predict");

        ops::RDFlowSampleArgs params;
        params.steps         = (int)get_int(args, "steps");
        params.guidance      = (float)get_number(args, "guidance");
        params.interval_lo   = (float)get_number(args, "interval_lo");
        params.interval_hi   = (float)get_number(args, "interval_hi");
        params.shift         = (float)get_number(args, "shift");
        params.palette_at    = (float)get_number(args, "palette_at");
        params.pointer_from  = (float)get_number(args, "pointer_from");
        params.commit_from   = (float)get_number(args, "commit_from");
        params.commit_thresh = (float)get_number(args, "commit_thresh");
        params.max_colours   = (int)get_int(args, "max_colours");
        params.merge         = (float)get_number(args, "merge");
        params.bg_mode       = get_string(args, "background") == "opaque" ? 1 : 2;
        params.source        = (int)get_int(args, "source");
        // Optional locked palette: every pixel is drawn from these colours instead
        // of a palette the model extracts. A bad colour is an error rather than a
        // silently smaller palette.
        const auto colours = palette_colours(get_string(args, "palette"));
        if (!colours.empty()) {
            try {
                RDFlow::parse_hex(colours, true);
            } catch (const std::invalid_argument& error) {
                throw Error(SD_STATUS_INVALID_ARGUMENT, std::string("rd_flow::sample palette: ") + error.what());
            }
            params.locked.push_back(colours);
        }

        const auto result = ops::rd_flow_sample(float_tensor(args, "start"), *predictor, params, state.events);
        return Value::dict({{"image", Value::object(result.image)},
                            {"palette", Value::object(result.palette)},
                            {"tokens", Value::object(result.tokens)}});
    }
}  // namespace sd::dgl
