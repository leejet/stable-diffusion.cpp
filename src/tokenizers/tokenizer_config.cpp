#include "tokenizer_config.h"

#include <stdexcept>

#include "core/file_access.h"
#include "core/util.h"
#include "hf_tokenizer.h"
#include "model_io/gguf_io.h"

TokenizerConfig::TokenizerConfig(const char* config) {
    if (!config || !*config) {
        return;
    }
    const std::string value = config;
    const bool assignments  = value.find('=') != std::string::npos;
    size_t begin            = 0;
    for (;;) {
        const auto end   = assignments ? value.find(',', begin) : std::string::npos;
        const auto entry = value.substr(begin, end == std::string::npos ? end : end - begin);
        const auto equal = entry.find('=');
        if (assignments && equal == std::string::npos) {
            throw std::runtime_error("invalid tokenizer entry '" + entry + "'; expected main=FILE,clip-l=FILE,clip-g=FILE");
        }
        const auto key  = assignments ? entry.substr(0, equal) : "main";
        const auto path = assignments ? entry.substr(equal + 1) : entry;
        Slot slot       = MAIN;
        if (key == "clip-l") {
            slot = CLIP_L;
        } else if (key == "clip-g") {
            slot = CLIP_G;
        } else if (key != "main") {
            throw std::runtime_error("unknown tokenizer slot '" + key + "'; expected main, clip-l or clip-g");
        }
        if (path.empty()) {
            throw std::runtime_error("tokenizer slot '" + key + "' requires a nonempty path");
        }
        if (!paths_[slot].empty()) {
            throw std::runtime_error("tokenizer slot '" + key + "' is specified more than once");
        }
        paths_[slot] = path;
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1;
    }
}

bool TokenizerConfig::has(Slot slot) const {
    return !paths_[slot].empty() || !embedded_[slot].empty();
}

std::shared_ptr<Tokenizer> TokenizerConfig::create(Slot slot, int64_t embedding_rows, int padding_id, bool pad_left, bool clip) const {
    if (!has(slot)) {
        return nullptr;
    }
    // An explicit slot path always wins over an embedded copy (add_gguf only
    // fills embedded_ when the slot has no explicit path, but keep the
    // precedence explicit here instead of relying on that alone).
    const bool embedded       = paths_[slot].empty() && !embedded_[slot].empty();
    const std::string& source = embedded ? embedded_[slot] : paths_[slot];
    try {
        if (!embedded) {
            sd::require_file_access(paths_[slot], SD_DGL_FILE_READ_MODEL);
        }
        auto tokenizer = embedded ? HFTokenizer::from_json(source) : HFTokenizer::from_file(source);
        tokenizer->set_padding(padding_id, pad_left);
        tokenizer->validate_vocab_size(embedding_rows);
        if (clip && (tokenizer->BOS_TOKEN_ID < 0 || tokenizer->EOS_TOKEN_ID < 0)) {
            throw std::runtime_error("CLIP requires a single BOS + A + EOS template");
        }
        used_[slot]         = true;
        const char* names[] = {"main", "clip-l", "clip-g"};
        if (embedded) {
            LOG_INFO("using embedded tokenizer (%s)", names[slot]);
        } else {
            LOG_INFO("using external tokenizer (%s): %s", names[slot], source.c_str());
        }
        return tokenizer;
    } catch (const std::exception& error) {
        if (embedded) {
            throw std::runtime_error(std::string("failed to load embedded tokenizer: ") + error.what());
        }
        throw std::runtime_error("failed to load tokenizer '" + source + "': " + error.what());
    }
}

void TokenizerConfig::validate_usage() const {
    const char* names[] = {"main", "clip-l", "clip-g"};
    for (size_t i = 0; i < paths_.size(); ++i) {
        if (!paths_[i].empty() && !used_[i]) {
            throw std::runtime_error(std::string("tokenizer slot '") + names[i] + "' does not target an active, supported text encoder; SD3 uses the clip-l and clip-g slots");
        }
    }
}

void TokenizerConfig::add_gguf(const std::string& path, GGUFTokenizer::Profile profile, Slot slot, bool auxiliary) {
    if (path.empty() || !is_gguf_file(path)) {
        return;
    }
    // The explicit slot path keeps priority over any embedded copy, but auxiliary
    // T5/Gemma resources may live in other GGUFs, so keep probing when it is taken.
    GGUFTokenizer::Data data;
    std::string error;
    if (!GGUFTokenizer::extract(path, data, error, profile)) {
        // Probe failures are normal: this path may simply not carry tokenizer
        // metadata, so keep them at debug level instead of warning.
        LOG_DEBUG("failed to extract tokenizer from '%s': %s", path.c_str(), error.c_str());
    }
    if (paths_[slot].empty()) {
        // This GGUF supplies the slot's active weights. A tokenizer it carries
        // replaces one reconstructed from the main file, while the first
        // auxiliary wins among auxiliaries (SDXL registers CLIP-L before
        // CLIP-G, and CLIP-L is the primary text encoder). If it carries no
        // usable CLIP tokenizer, a main-file copy is stale (a same-size,
        // differently ordered vocabulary passes validate_vocab_size), so drop
        // it and let the built-in tokenizer take over.
        if (!data.hf_json.empty() && (embedded_[slot].empty() || embedded_from_main_[slot])) {
            embedded_[slot]           = std::move(data.hf_json);
            embedded_from_main_[slot] = !auxiliary;
        } else if (auxiliary && embedded_from_main_[slot]) {
            embedded_[slot].clear();
            embedded_from_main_[slot] = false;
        }
    }
    if (!data.unigram_json.empty()) {
        // Probes run in registration order (main GGUF first, t5_path last) and
        // split T5 weights replace matching main tensors, so the LAST probe
        // carrying T5 metadata is the active embedding source. First-wins kept
        // a same-size, differently ordered main-GGUF vocabulary that passes
        // validate_vocab_size while conditioning silently used wrong IDs.
        t5_json_ = std::move(data.unigram_json);
    }
    if (gemma_vocab_json_.empty() && !data.vocab_json.empty()) {
        gemma_vocab_json_     = std::move(data.vocab_json);
        gemma_merges_         = std::move(data.merges);
        gemma_special_tokens_ = std::move(data.gemma_special_tokens);
    }
}

void TokenizerConfig::clear_embedded() {
    embedded_ = {};
    embedded_from_main_ = {};
    t5_json_.clear();
    gemma_vocab_json_.clear();
    gemma_merges_.clear();
    gemma_special_tokens_.clear();
    used_ = {};
}
