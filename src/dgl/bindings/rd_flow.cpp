#include "dgl/bindings/rd_flow.h"

#include "dgl/bindings/arguments.h"
#include "dgl/bindings/values.h"

#include "core/file_access.h"
#include "core/util.h"
#include "dgl/diagnostic.h"
#include "dgl/ops/predictor.h"
#include "dgl/ops/rd_flow_sampling.h"
#include "model/diffusion/rd_flow_sampler.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace sd::dgl {
    // The grammar shared with the native image validator and RDFlow::parse_hex:
    // optional surrounding spaces, CR and LF (tabs are rejected everywhere), an
    // optional leading '#', and 3, 6 or 8 hex digits.
    static bool is_hex_colour(const std::string& token) {
        std::string h = token;
        while (!h.empty() && (h.front() == ' ' || h.front() == '\r' || h.front() == '\n'))
            h.erase(h.begin());
        while (!h.empty() && (h.back() == ' ' || h.back() == '\r' || h.back() == '\n'))
            h.pop_back();
        if (!h.empty() && h.front() == '#')
            h.erase(h.begin());
        if (h.size() != 3 && h.size() != 6 && h.size() != 8)
            return false;
        return std::all_of(h.begin(), h.end(), [](char c) {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        });
    }

    // A token that names a directory or a relative path is a file even when its name
    // happens to be a hex colour ("./beef12").
    static bool looks_like_path(const std::string& text) {
        return text.find('/') != std::string::npos || text.find('\\') != std::string::npos ||
               (text.size() >= 2 && text[0] == '.' && (text[1] == '.' || text[1] == '/' || text[1] == '\\'));
    }

    // The "palette" argument is either a comma-separated list of "#rrggbb" colours
    // or the path of a palette file (Lospec/paint.net/GIMP/JASC). A path is assumed
    // for an explicit path token, otherwise only for a single token that is not a
    // colour, so "#abc,#def" never reads a file.
    static std::vector<std::string> palette_colours(const std::string& text) {
        if (text.empty()) {
            return {};
        }
        if (text.find(',') == std::string::npos && (looks_like_path(text) || !is_hex_colour(text))) {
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
                try {
                    return RDFlow::parse_palette_text(contents.str());
                } catch (const std::invalid_argument& parse_error) {
                    throw Error(SD_STATUS_INVALID_ARGUMENT,
                                "rd_flow::sample palette file '" + text + "': " + parse_error.what());
                }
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
        // The sampler owns guidance and drives the model itself, so a composite
        // predictor (cfg/apg/slg/switch) would be silently reduced to its primary
        // branch instead of having its switching behaviour evaluated.
        const auto* plain = std::get_if<ops::ModelPredictor>(&predictor->node);
        if (plain == nullptr)
            throw Error(SD_STATUS_UNSUPPORTED,
                        "rd_flow::sample takes a plain predictor(...); composite predictors are not supported");
        // The dedicated sampler drives the model itself and never consults the
        // predictor's per-step transform, so it must not be silently dropped.
        if (plain->options.transform)
            throw Error(SD_STATUS_UNSUPPORTED, "rd_flow::sample does not apply predictor transforms");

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
        // An inverted guidance window would silently apply no guidance at all.
        if (params.interval_lo > params.interval_hi)
            throw Error(SD_STATUS_INVALID_ARGUMENT, "rd_flow::sample interval_lo must not exceed interval_hi");
        // Optional locked palette: every pixel is drawn from these colours instead
        // of a palette the model extracts. A bad colour is an error rather than a
        // silently smaller palette, and a non-empty option must yield at least one
        // colour rather than quietly falling back to an extracted palette.
        const auto palette_text = get_string(args, "palette");
        const auto colours      = palette_colours(palette_text);
        if (!palette_text.empty() && colours.empty()) {
            throw Error(SD_STATUS_INVALID_ARGUMENT, "rd_flow::sample palette option names no colours");
        }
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
