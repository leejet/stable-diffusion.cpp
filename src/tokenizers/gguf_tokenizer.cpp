#include "gguf_tokenizer.h"

#include <array>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gguf.h"
#include "json.hpp"
#include "model_io/gguf_tokenizer_io.h"

using json = nlohmann::json;

namespace {

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("GGUF tokenizer metadata: " + message);
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        fail(message);
    }
}

std::string bpe_pattern(const std::string& pre) {
    if (pre == "qwen2") {
        // Match Qwen2Tokenizer exactly: \p{L}+ without \p{M}, so combining
        // marks stay at a pre-tokenizer boundary instead of merging with
        // the preceding letter.
        return R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    }
    if (pre == "qwen35" || pre == "deepseek-r1-qwen" || pre == "kormo" || pre == "f2llmv2") {
        return R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    }
    if (pre == "gpt-2" || pre == "phi-2" || pre == "jina-es" || pre == "jina-de" ||
        pre == "gigachat" || pre == "jina-v2-es" || pre == "jina-v2-de" || pre == "a.x-4.0" ||
        pre == "mellum" || pre == "modern-bert") {
        return R"('s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+)";
    }
    if (pre == "gpt-4o" || pre == "llama4" || pre == "kanana2" || pre == "talkie") {
        return R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    }
    if (pre == "bailingmoe" || pre == "bailingmoe2" || pre == "llada-moe") {
        return R"('(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+)";
    }
    fail("unsupported tokenizer.ggml.pre '" + pre + "'");
}

void add_template_special(json& processor, const std::string& token, int id, bool before_sequence) {
    processor["special_tokens"][token] = {
        {"id", token},
        {"ids", json::array({id})},
        {"tokens", json::array({token})},
    };
    json item = {{"SpecialToken", {{"id", token}, {"type_id", 0}}}};
    if (before_sequence) {
        processor["single"].insert(processor["single"].begin(), std::move(item));
    } else {
        processor["single"].push_back(std::move(item));
    }
}

std::string serialize_bpe(gguf_tokenizer_metadata data, GGUFTokenizer::Profile profile) {
    require(data.model == "gpt2", "unsupported tokenizer.ggml.model '" + data.model + "' (BPE/gpt2 expected)");
    require(!data.merges.empty(), "missing or empty 'tokenizer.ggml.merges'");
    require(!data.normalizer_strip_accents, "strip-accents normalization is unsupported");

    if (profile == GGUFTokenizer::Profile::MOSS_IMAGE) {
        // The official MOSS-Image tokenizer extends the Qwen3.5 vocabulary with
        // seven audio/TTS added tokens at ids 248070..248076. Qwen3.5 GGUF
        // conversions differ in whether those slots exist: conversions made
        // before those tokens were introduced end at the base added-token range,
        // newer ones already carry them, and empty placeholder slots are also
        // possible. Fill what is missing, keep what already matches, and reject
        // anything else so a wrong base vocabulary never reaches the embedding
        // table.
        require(data.pre == "qwen35",
                "base vocabulary is not Qwen3.5 (tokenizer.ggml.pre = '" + data.pre + "')");
        static constexpr size_t base_end = 248070;  // one past the base added-token range
        require(data.tokens.size() >= base_end,
                "token array is too small for the MOSS-Image profile (found " +
                    std::to_string(data.tokens.size()) + " tokens)");
        // Sentinel checks identifying the Qwen3.5 base vocabulary (the vision
        // tokens matter to MOSS-Image prompts directly).
        require(data.tokens[248044] == std::string("<") + "|" + "endoftext" + "|" + ">" && data.tokens[248045] == std::string("<") + "|" + "im_start" + "|" + ">" &&
                    data.tokens[248046] == std::string("<") + "|" + "im_end" + "|" + ">" && data.tokens[248053] == std::string("<") + "|" + "vision_start" + "|" + ">" &&
                    data.tokens[248056] == std::string("<") + "|" + "image_pad" + "|" + ">",
                "base vocabulary is not compatible with MOSS-Image/Qwen3.5");
        static const std::array<const char*, 7> moss_tokens = {
            "<|audio_start|>",
            "<|audio_end|>",
            "<tts_pad>",
            "<tts_text_bos>",
            "<tts_text_eod>",
            "<tts_text_bos_single>",
            "<|audio_pad|>",
        };
        const size_t moss_end = base_end + moss_tokens.size();
        if (data.tokens.size() < moss_end) {
            data.tokens.resize(moss_end);
            data.token_types.resize(moss_end, 1);  // NORMAL
        }
        for (size_t i = 0; i < moss_tokens.size(); ++i) {
            const std::string& slot = data.tokens[base_end + i];
            require(slot.empty() || slot == moss_tokens[i],
                    "base vocabulary is not compatible with MOSS-Image/Qwen3.5");
            data.tokens[base_end + i] = moss_tokens[i];
            data.token_types[base_end + i] = 3;  // CONTROL, matching the official tokenizer
        }
    }

    json config = {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"added_tokens", json::array()},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           json::array({
               {{"type", "Split"},
                {"pattern", {{"Regex", bpe_pattern(data.pre)}}},
                {"behavior", "Isolated"},
                {"invert", false}},
               {{"type", "ByteLevel"},
                {"add_prefix_space", data.add_space_prefix},
                {"trim_offsets", true},
                {"use_regex", false}},
           })}}},
        {"post_processor", nullptr},
        {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", ""},
          {"end_of_word_suffix", ""},
          {"fuse_unk", false},
          {"byte_fallback", false},
          {"ignore_merges", false},
          {"vocab", json::object()},
          {"merges", data.merges}}},
    };

    auto& vocab = config["model"]["vocab"];
    for (size_t id = 0; id < data.tokens.size(); ++id) {
        if (data.tokens[id].empty()) {
            continue;  // HFTokenizer rejects empty added-token content
        }
        const auto found = vocab.find(data.tokens[id]);
        if (found == vocab.end()) {
            vocab[data.tokens[id]] = id;
        }
        const int32_t type = data.token_types[id];
        if (type == 3 || type == 4) {  // CONTROL or USER_DEFINED
            config["added_tokens"].push_back({
                {"id", id},
                {"content", data.tokens[id]},
                {"single_word", false},
                {"lstrip", false},
                {"rstrip", false},
                {"normalized", false},
                {"special", type == 3},
            });
        }
    }

    if (data.unk_id >= 0) {
        require(static_cast<size_t>(data.unk_id) < data.tokens.size(), "unknown token ID exceeds the token array");
        config["model"]["unk_token"] = data.tokens[data.unk_id];
    }

    if (data.normalizer_nfc && data.normalizer_lowercase) {
        config["normalizer"] = {{"type", "Sequence"},
                                {"normalizers", json::array({{{"type", "NFC"}}, {{"type", "Lowercase"}}})}};
    } else if (data.normalizer_nfc) {
        config["normalizer"] = {{"type", "NFC"}};
    } else if (data.normalizer_lowercase) {
        config["normalizer"] = {{"type", "Lowercase"}};
    }

    if (data.add_bos || data.add_eos) {
        json processor = {
            {"type", "TemplateProcessing"},
            {"single", json::array({{{"Sequence", {{"id", "A"}, {"type_id", 0}}}}})},
            {"pair", json::array()},
            {"special_tokens", json::object()},
        };
        if (data.add_bos) {
            require(data.bos_id >= 0 && static_cast<size_t>(data.bos_id) < data.tokens.size(), "BOS token ID exceeds the token array");
            add_template_special(processor, data.tokens[data.bos_id], data.bos_id, true);
        }
        if (data.add_eos) {
            require(data.eos_id >= 0 && static_cast<size_t>(data.eos_id) < data.tokens.size(), "EOS token ID exceeds the token array");
            add_template_special(processor, data.tokens[data.eos_id], data.eos_id, false);
        }
        config["post_processor"] = std::move(processor);
    }

    return config.dump();
}

std::string serialize_unigram(const gguf_tokenizer_metadata& data) {
    require(data.model == "t5", "unsupported tokenizer.ggml.model '" + data.model + "' (Unigram/t5 expected)");
    require(data.scores.size() == data.tokens.size(), "missing or incomplete 'tokenizer.ggml.scores'");
    require(!data.tokens.empty(), "missing or empty 'tokenizer.ggml.tokens'");

    json vocab = json::array();
    for (size_t id = 0; id < data.tokens.size(); ++id) {
        // T5UniGramTokenizer deliberately requires JSON floating-point scores.
        vocab.push_back(json::array({data.tokens[id], static_cast<double>(data.scores[id])}));
    }

    json config = {
        {"pre_tokenizer",
         {{"replacement", "\xE2\x96\x81"},
          {"add_prefix_space", data.add_space_prefix}}},
        {"model",
         {{"type", "Unigram"},
          {"vocab", std::move(vocab)}}},
    };
    if (data.unk_id >= 0) {
        // Omit the key otherwise: T5UniGramTokenizer then applies its own
        // flavor-aware default (2 for T5, 3 for UMT5) instead of this
        // serializer guessing 3 for both.
        require(static_cast<size_t>(data.unk_id) < data.tokens.size(), "unknown token ID exceeds the token array");
        config["model"]["unk_id"] = data.unk_id;
    }
    return config.dump();
}

void serialize_vocab_and_merges(const gguf_tokenizer_metadata& data,
                                std::string& vocab_output,
                                std::string& merges_output) {
    require(data.model == "gemma4" || data.model == "llama",
            "unsupported tokenizer.ggml.model '" + data.model + "' (Gemma BPE expected)");

    json vocab = json::object();
    for (size_t id = 0; id < data.tokens.size(); ++id) {
        if (data.tokens[id].empty()) {
            continue;  // match serialize_bpe: empty tokens are not vocab entries
        }
        const auto found = vocab.find(data.tokens[id]);
        if (found == vocab.end()) {
            vocab[data.tokens[id]] = id;
        }
    }
    vocab_output = vocab.dump();

    merges_output.clear();
    if (!data.merges.empty()) {
        for (const std::string& merge : data.merges) {
            require(merge.find(' ') != std::string::npos, "merge does not contain a token separator");
            if (merge.find_first_of("\r\n") != std::string::npos) {
                continue;  // whitespace runs are handled by GemmaTokenizer's special tokens
            }
            merges_output += merge;
            merges_output += '\n';
        }
        return;
    }

    // Gemma 3 GGUFs converted from tokenizer.model use SentencePiece's
    // `llama` representation. SentencePiece stores the BPE rank as each
    // piece's score rather than an explicit merge array. This is the same
    // slow-to-fast reconstruction used to produce the HF tokenizer merges:
    // visit normal pieces by descending score and emit every valid split,
    // rightmost split first.
    require(data.model == "llama", "missing or empty 'tokenizer.ggml.merges'");
    require(data.scores.size() == data.tokens.size(), "missing or incomplete 'tokenizer.ggml.scores'");

    std::unordered_set<std::string> token_set(data.tokens.begin(), data.tokens.end());
    std::vector<size_t> piece_ids(data.tokens.size());
    std::iota(piece_ids.begin(), piece_ids.end(), 0);
    std::stable_sort(piece_ids.begin(), piece_ids.end(), [&](size_t left, size_t right) {
        return data.scores[left] > data.scores[right];
    });

    size_t merge_count = 0;
    for (size_t id : piece_ids) {
        if (data.token_types[id] != 1) {  // NORMAL
            continue;
        }
        const std::string& piece = data.tokens[id];
        std::vector<size_t> split_offsets;
        for (size_t offset = 1; offset < piece.size(); ++offset) {
            const unsigned char byte = static_cast<unsigned char>(piece[offset]);
            if ((byte & 0xC0) != 0x80) {
                split_offsets.push_back(offset);
            }
        }
        for (auto split = split_offsets.rbegin(); split != split_offsets.rend(); ++split) {
            const std::string left = piece.substr(0, *split);
            const std::string right = piece.substr(*split);
            if (token_set.find(left) == token_set.end() || token_set.find(right) == token_set.end()) {
                continue;
            }
            if (left.find_first_of("\r\n") != std::string::npos ||
                right.find_first_of("\r\n") != std::string::npos ||
                left.find(' ') != std::string::npos) {
                continue;  // whitespace runs are handled by GemmaTokenizer's special tokens
            }
            merges_output += left;
            merges_output += ' ';
            merges_output += right;
            merges_output += '\n';
            ++merge_count;
        }
    }
    require(merge_count > 0, "could not reconstruct merges from SentencePiece scores");
}

}  // namespace

bool GGUFTokenizer::extract(const std::string& gguf_path, Data& data, std::string& error, Profile profile) {
    data = {};
    error.clear();
    try {
        gguf_context* context = gguf_init_from_file(gguf_path.c_str(), {/*.no_alloc =*/ true, /*.ctx =*/ nullptr});
        require(context != nullptr, "cannot open '" + gguf_path + "'");
        std::unique_ptr<gguf_context, decltype(&gguf_free)> owner(context, &gguf_free);

        const auto read_optional_string = [&](const char* key) -> std::string {
            const int64_t index = gguf_find_key(context, key);
            if (index < 0) {
                return {};
            }
            require(gguf_get_kv_type(context, index) == GGUF_TYPE_STRING, std::string("'") + key + "' must be a string");
            return gguf_get_val_str(context, index);
        };

        // Every profile except MOSS_IMAGE may take tokenizer.huggingface.json
        // as a fallback: under MOSS_IMAGE it is the base Qwen3.5 tokenizer,
        // which lacks the MOSS tokens and must go through the
        // tokenizer.ggml.* surgery below. Under GEMMA the JSON is only a
        // fallback; Gemma vocabulary/merges are reconstructed first.
        std::string hf_json;
        if (profile != Profile::MOSS_IMAGE) {
            hf_json = read_optional_string("tokenizer.huggingface.json");
        }
        const std::string model = read_optional_string("tokenizer.ggml.model");

        if (profile == Profile::MOSS_IMAGE) {
            gguf_tokenizer_metadata metadata = read_gguf_tokenizer_metadata(context);
            data.hf_json                     = serialize_bpe(std::move(metadata), profile);
            return true;
        }

        if (model.empty()) {
            if (hf_json.empty()) {
                fail("missing 'tokenizer.ggml.model'");
            }
            data.hf_json = std::move(hf_json);
            return true;
        }

        if (model == "gpt2") {
            if (!hf_json.empty()) {
                data.hf_json = std::move(hf_json);
            } else {
                gguf_tokenizer_metadata metadata = read_gguf_tokenizer_metadata(context);
                data.hf_json                     = serialize_bpe(std::move(metadata), profile);
            }
            return true;
        }

        if (model == "t5") {
            gguf_tokenizer_metadata metadata = read_gguf_tokenizer_metadata(context);
            data.unigram_json                = serialize_unigram(metadata);
            return true;
        }

        if (model == "gemma4" || model == "llama") {
            // Keep an embedded HF JSON as a fallback, but only reconstruct the
            // Gemma vocabulary/merges when the LTX-2 embedder needs them: other
            // models using a `llama` tokenizer (e.g. Mistral) do not consume them.
            data.hf_json = std::move(hf_json);
            if (profile == Profile::GEMMA) {
                try {
                    gguf_tokenizer_metadata metadata = read_gguf_tokenizer_metadata(context);
                    serialize_vocab_and_merges(metadata, data.vocab_json, data.merges);
                } catch (const std::exception&) {
                    if (data.hf_json.empty()) {
                        throw;
                    }
                    data.vocab_json.clear();
                    data.merges.clear();
                }
            }
            if (data.hf_json.empty() && data.vocab_json.empty()) {
                fail("no usable tokenizer data in '" + gguf_path + "' (no tokenizer.huggingface.json and no Gemma vocabulary/merges)");
            }
            return true;
        }

        if (!hf_json.empty()) {
            data.hf_json = std::move(hf_json);
            return true;
        }
        fail("unsupported tokenizer.ggml.model '" + model + "'; currently supported: gpt2/BPE, t5/Unigram, Gemma BPE");
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
}
