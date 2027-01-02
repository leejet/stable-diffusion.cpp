#ifndef __SD_TOKENIZERS_TOKENIZER_CONFIG_H__
#define __SD_TOKENIZERS_TOKENIZER_CONFIG_H__

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gguf_tokenizer.h"
#include "tokenizer.h"

class TokenizerConfig {
public:
    enum Slot { MAIN,
                CLIP_L,
                CLIP_G };

private:
    std::array<std::string, 3> paths_;
    mutable std::array<bool, 3> used_{};
    // Tokenizer sources reconstructed from GGUF text-encoder metadata, by
    // slot (main, clip-l, clip-g), plus the auxiliary T5/Gemma resources.
    std::array<std::string, 3> embedded_;
    // True where embedded_[slot] was reconstructed from the main model file;
    // an auxiliary (split T5/CLIP) file may replace such a copy but not one
    // carried by an earlier auxiliary.
    std::array<bool, 3> embedded_from_main_{};
    std::string t5_json_;
    std::string gemma_vocab_json_;
    std::string gemma_merges_;
    std::vector<std::string> gemma_special_tokens_;

public:
    TokenizerConfig() = default;
    explicit TokenizerConfig(const char* config);
    explicit TokenizerConfig(std::array<std::string, 3> paths)
        : paths_(std::move(paths)) {}
    const std::array<std::string, 3>& paths() const { return paths_; }
    bool has(Slot slot) const;
    // Registers a text-encoder GGUF's embedded tokenizer metadata: the HF
    // tokenizer.json into the given slot when no explicit tokenizer exists for
    // that slot, and the first auxiliary T5/Gemma resources found. May be
    // called for several GGUFs.
    void add_gguf(const std::string& path, GGUFTokenizer::Profile profile = GGUFTokenizer::Profile::DEFAULT, Slot slot = MAIN, bool auxiliary = false);
    // Drops the embedded/auxiliary resources extracted from GGUFs (embedded
    // slot JSONs, T5 JSON, Gemma vocab/merges) and resets usage tracking,
    // preserving explicit tokenizer paths. Called before re-probing on a
    // rebuild, so a replaced GGUF's tokenizer replaces the previous one
    // instead of the first-found resources being retained.
    void clear_embedded();
    const std::string& t5_json() const { return t5_json_; }
    bool has_gemma() const { return !gemma_vocab_json_.empty(); }
    const std::string& gemma_vocab_json() const { return gemma_vocab_json_; }
    const std::string& gemma_merges() const { return gemma_merges_; }
    const std::vector<std::string>& gemma_special_tokens() const { return gemma_special_tokens_; }
    std::shared_ptr<Tokenizer> create(Slot slot, int64_t embedding_rows, int padding_id, bool pad_left = false, bool clip = false) const;
    void validate_usage() const;
};

#endif  // __SD_TOKENIZERS_TOKENIZER_CONFIG_H__
