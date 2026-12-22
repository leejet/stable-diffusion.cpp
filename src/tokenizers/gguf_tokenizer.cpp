#include "gguf_tokenizer.h"

#include <array>
#include <cmath>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gguf.h"
#include "hf_tokenizer.h"
#include "json.hpp"
#include "model_io/gguf_tokenizer_io.h"

using json = nlohmann::json;

[[noreturn]] static void fail(const std::string& message) {
    throw std::runtime_error("GGUF tokenizer metadata: " + message);
}

static void require(bool condition, const std::string& message) {
    if (!condition) {
        fail(message);
    }
}

static bool is_hf_json(const std::string& text) {
    try {
        HFTokenizer::from_json(text);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

static bool is_unigram_json(const std::string& text) {
    json parsed;
    try {
        parsed = json::parse(text);
    } catch (const std::exception&) {
        return false;
    }
    if (!parsed.is_object() || !parsed.contains("model") || !parsed["model"].is_object() ||
        !parsed["model"].contains("vocab") || !parsed["model"]["vocab"].is_array() ||
        parsed["model"].contains("merges")) {
        return false;
    }
    for (const auto& item : parsed["model"]["vocab"]) {
        if (!item.is_array() || item.size() != 2 || !item[0].is_string() || !item[1].is_number_float()) {
            return false;
        }
    }
    // T5UniGramTokenizer fixes PAD/EOS at IDs 0..1 and the flavor-dependent
    // UNK position, and trusts those IDs without inspecting the token at
    // each position, so embedded documents must satisfy the same fixed
    // layout check that serialize_unigram applies to the ggml arrays.
    const auto& vocab = parsed["model"]["vocab"];
    if (vocab.size() < 3 || vocab[0][0] != "<pad>" || vocab[1][0] != "</s>" ||
        (vocab[2][0] != "<unk>" && !(vocab.size() >= 4 && vocab[2][0] == "<s>" && vocab[3][0] == "<unk>"))) {
        return false;
    }
    // T5UniGramTokenizer's normalizer only collapses repeated spaces; a
    // non-null embedded normalizer cannot be applied, so reject the document
    // instead of silently discarding it (serialize_unigram restricts the same
    // flags). A null normalizer declares no step and stays accepted.
    if (parsed.contains("normalizer") && !parsed["normalizer"].is_null()) {
        return false;
    }
    if (!parsed.contains("pre_tokenizer") || !parsed["pre_tokenizer"].is_object() ||
        !parsed["pre_tokenizer"].contains("replacement") || !parsed["pre_tokenizer"]["replacement"].is_string() ||
        !parsed["pre_tokenizer"].contains("add_prefix_space") || !parsed["pre_tokenizer"]["add_prefix_space"].is_boolean()) {
        return false;
    }
    return true;
}

static std::string bpe_pattern(const std::string& pre) {
    if (pre == "qwen2" || pre == "deepseek-r1-qwen" || pre == "kormo" || pre == "f2llmv2") {
        return R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    }
    if (pre == "qwen35") {
        return R"((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    }
    if (pre == "gpt-2" || pre == "phi-2" || pre == "jina-es" || pre == "jina-de" ||
        pre == "jina-v2-es" || pre == "jina-v2-de" || pre == "a.x-4.0" ||
        pre == "mellum" || pre == "modern-bert" || pre == "gigachat") {
        return R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";
    }
    if (pre == "gpt-4o" || pre == "llama4" || pre == "kanana2" || pre == "talkie") {
        return R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    }
    if (pre == "bailingmoe" || pre == "bailingmoe2" || pre == "llada-moe") {
        return R"('(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+)";
    }
    fail("unsupported tokenizer.ggml.pre '" + pre + "'");
}

static void add_template_special(json& processor, const std::string& token, int id, bool before_sequence) {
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

static std::string serialize_bpe(gguf_tokenizer_metadata data, GGUFTokenizer::Profile profile) {
    require(data.model == "gpt2", "unsupported tokenizer.ggml.model '" + data.model + "' (BPE/gpt2 expected)");
    require(!data.pre.empty(), "missing 'tokenizer.ggml.pre' (required for GPT-2 BPE)");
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
            // llama.cpp-style converters pad the Qwen3.5 array to a multiple of
            // 64 with [PAD{i}] entries typed UNUSED; those placeholders are
            // fillable, while a real token of another type is not.
            require(slot.empty() || data.token_types[base_end + i] == 5 || slot == moss_tokens[i],
                    "base vocabulary is not compatible with MOSS-Image/Qwen3.5");
            data.tokens[base_end + i]      = moss_tokens[i];
            data.token_types[base_end + i] = 3;  // CONTROL, matching the official tokenizer
        }
    }

    json::array_t normalizer_steps;
    if (data.add_space_prefix) {
        normalizer_steps.push_back({{"type", "ConditionalPrepend"}, {"prepend", " "}});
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
                {"add_prefix_space", false},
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
            // The vocab map keeps the first ID for duplicated content; HFTokenizer
            // rejects added tokens whose ID differs from the mapped one, so fail
            // here with a clear message instead of at tokenizer load.
            require(vocab.at(data.tokens[id]).get<int>() == static_cast<int>(id),
                    "conflicting ID for token '" + data.tokens[id] + "'");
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

    // HFTokenizer rejects merges referencing tokens absent from the vocab; validate
    // here so a corrupted merge array fails extraction (and thus the built-in
    // tokenizer fallback) instead of the tokenizer load.
    for (const std::string& merge : data.merges) {
        const size_t space = merge.find(' ');
        require(space != std::string::npos && merge.find(' ', space + 1) == std::string::npos,
                "invalid BPE merge '" + merge + "'");
        const std::string left  = merge.substr(0, space);
        const std::string right = merge.substr(space + 1);
        require(vocab.find(left) != vocab.end() && vocab.find(right) != vocab.end() &&
                    vocab.find(left + right) != vocab.end(),
                "BPE merge references a missing vocab token: '" + merge + "'");
    }

    if (data.unk_id >= 0) {
        require(static_cast<size_t>(data.unk_id) < data.tokens.size(), "unknown token ID exceeds the token array");
        config["model"]["unk_token"] = data.tokens[data.unk_id];
    }

    if (data.normalizer_nfc) {
        normalizer_steps.push_back({{"type", "NFC"}});
    }
    if (data.normalizer_lowercase) {
        normalizer_steps.push_back({{"type", "Lowercase"}});
    }
    if (normalizer_steps.size() == 1) {
        config["normalizer"] = normalizer_steps[0];
    } else if (normalizer_steps.size() > 1) {
        config["normalizer"] = {{"type", "Sequence"}, {"normalizers", normalizer_steps}};
    }

    if (data.add_bos > 0 || data.add_eos > 0) {
        json processor = {
            {"type", "TemplateProcessing"},
            {"single", json::array({{{"Sequence", {{"id", "A"}, {"type_id", 0}}}}})},
            {"pair", json::array()},
            {"special_tokens", json::object()},
        };
        if (data.add_bos > 0) {
            require(data.bos_id >= 0 && static_cast<size_t>(data.bos_id) < data.tokens.size(), "BOS token ID exceeds the token array");
            add_template_special(processor, data.tokens[data.bos_id], data.bos_id, true);
        }
        if (data.add_eos > 0) {
            require(data.eos_id >= 0 && static_cast<size_t>(data.eos_id) < data.tokens.size(), "EOS token ID exceeds the token array");
            add_template_special(processor, data.tokens[data.eos_id], data.eos_id, false);
        }
        config["post_processor"] = std::move(processor);
    }

    return config.dump();
}

static std::string serialize_unigram(const gguf_tokenizer_metadata& data) {
    require(data.model == "t5", "unsupported tokenizer.ggml.model '" + data.model + "' (Unigram/t5 expected)");
    require(data.scores.size() == data.tokens.size(), "missing or incomplete 'tokenizer.ggml.scores'");
    require(!data.tokens.empty(), "missing or empty 'tokenizer.ggml.tokens'");

    require(!data.normalizer_nfc && !data.normalizer_lowercase && !data.normalizer_strip_accents,
            "normalization (NFC/lowercase/strip-accents) is unsupported for the T5 Unigram tokenizer");
    require(data.eos_id == -1 || data.eos_id == 1,
            "T5 tokenizer metadata places EOS at id " + std::to_string(data.eos_id) + "; T5UniGramTokenizer fixes EOS at 1");
    // T5UniGramTokenizer also fixes PAD at 0 and the flavor-dependent
    // BOS/UNK positions (T5: <unk> at 2, with <s> at 3 optional; UMT5:
    // <s> at 2, <unk> at 3). Reject vocabularies whose leading pieces do
    // not match one of those layouts instead of silently encoding with
    // the wrong special IDs; both released vocabularies satisfy this.
    require(data.tokens.size() >= 3 && data.tokens[0] == "<pad>" && data.tokens[1] == "</s>" &&
                (data.tokens[2] == "<unk>" || (data.tokens.size() >= 4 && data.tokens[2] == "<s>" && data.tokens[3] == "<unk>")),
            "T5 tokenizer metadata does not use the fixed PAD/EOS layout at IDs 0..1 with UNK at 2 (or the UMT5 BOS/UNK layout at 2..3)");
    require(data.bos_id == -1 || ((data.bos_id == 2 && data.tokens[2] == "<s>") || (data.bos_id == 3 && data.tokens.size() >= 4 && data.tokens[3] == "<s>")),
            "T5 tokenizer metadata places BOS at id " + std::to_string(data.bos_id) + " ('<s>' is not there)");
    require(data.unk_id == -1 || ((data.unk_id == 2 && data.tokens[2] == "<unk>") || (data.unk_id == 3 && data.tokens.size() >= 4 && data.tokens[3] == "<unk>")),
            "T5 tokenizer metadata places UNK at id " + std::to_string(data.unk_id) + " ('<unk>' is not there)");
    json vocab = json::array();
    for (size_t id = 0; id < data.tokens.size(); ++id) {
        // T5UniGramTokenizer deliberately requires JSON floating-point scores;
        // NaN/inf would serialize as JSON null and fail the parse later.
        require(std::isfinite(data.scores[id]), "non-finite value in 'tokenizer.ggml.scores'");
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

// SentencePiece's `llama` representation stores space pieces as literal
// " " strings (USER_DEFINED); GemmaTokenizer normalizes ASCII spaces to
// metaspace (U+2581) before BPE, so the vocabulary must name them as ▁ runs.
static std::string metaspace_run(size_t n) {
    std::string run;
    run.reserve(n * 3);
    for (size_t i = 0; i < n; ++i) {
        run += "\xE2\x96\x81";
    }
    return run;
}

static std::string gemma_piece_key(const std::string& token) {
    return (!token.empty() && token.find_first_not_of(' ') == std::string::npos) ? metaspace_run(token.size()) : token;
}

static void serialize_vocab_and_merges(const gguf_tokenizer_metadata& data,
                                       std::string& vocab_output,
                                       std::string& merges_output,
                                       std::vector<std::string>& special_tokens_output) {
    require(data.model == "gemma4" || data.model == "llama",
            "unsupported tokenizer.ggml.model '" + data.model + "' (Gemma BPE expected)");
    require(!data.normalizer_nfc && !data.normalizer_lowercase && !data.normalizer_strip_accents,
            "normalization (NFC/lowercase/strip-accents) is unsupported for the reconstructed Gemma tokenizer");
    // GemmaTokenizer never prefixes the first piece, so an enabled
    // add_space_prefix cannot be applied; reject it so extraction falls
    // back to the embedded HF JSON (or fails) instead of silently dropping
    // the flag.
    require(!data.add_space_prefix, "add_space_prefix is unsupported for the reconstructed Gemma tokenizer");
    // GemmaTokenizer always adds BOS and never adds EOS; reject metadata
    // asking for the opposite so the embedded HF JSON fallback can run.
    // -1 means the key is absent (the usual Gemma setup, honored).
    require(data.add_bos != 0, "add_bos_token=false is unsupported for the reconstructed Gemma tokenizer");
    require(data.add_eos != 1, "add_eos_token is unsupported for the reconstructed Gemma tokenizer");
    // GemmaTokenizer fixes PAD/EOS/BOS/UNK at IDs 0..3; reject metadata
    // whose special IDs do not name those tokens at those positions
    // instead of silently encoding with the wrong special IDs. The declared
    // EOS ID itself is inert: GemmaTokenizer never appends EOS (and
    // add_eos_token=true is rejected above), so instruct checkpoints that
    // declare the end-of-turn token as EOS are accepted.
    require(data.tokens.size() >= 4 && data.tokens[0] == "<pad>" && data.tokens[1] == "<eos>" &&
                data.tokens[2] == "<bos>" && data.tokens[3] == "<unk>",
            "Gemma tokenizer metadata does not use the fixed PAD/EOS/BOS/UNK layout at IDs 0..3");
    require(data.bos_id == -1 || (data.bos_id == 2 && data.tokens[2] == "<bos>"),
            "Gemma tokenizer metadata places BOS at id " + std::to_string(data.bos_id) + " ('<bos>' is not there)");
    require(data.unk_id == -1 || (data.unk_id == 3 && data.tokens[3] == "<unk>"),
            "Gemma tokenizer metadata places UNK at id " + std::to_string(data.unk_id) + " ('<unk>' is not there)");
    // GemmaTokenizer matches special tokens against the fixed list built in
    // its constructor; CONTROL/USER_DEFINED pieces outside that list would
    // be split into characters (or byte-fallback pieces) instead of emitting
    // their vocabulary ID. Reject such metadata so the HF JSON fallback can
    // run.
    // GemmaTokenizer matches special tokens against the list built in its
    // constructor; carry the metadata's CONTROL/USER_DEFINED pieces through
    // so the consumer can register any that are missing there. Empty
    // pieces are not vocabulary entries and cannot be registered.
    {
        std::set<std::string> special;
        for (size_t id = 0; id < data.tokens.size(); ++id) {
            const int32_t type = data.token_types[id];
            if ((type == 3 || type == 4) && !data.tokens[id].empty()) {  // CONTROL or USER_DEFINED
                special.insert(gemma_piece_key(data.tokens[id]));
            }
        }
        special_tokens_output.assign(special.begin(), special.end());
    }

    json vocab = json::object();
    for (size_t id = 0; id < data.tokens.size(); ++id) {
        if (data.tokens[id].empty()) {
            continue;  // match serialize_bpe: empty tokens are not vocab entries
        }
        const std::string key = gemma_piece_key(data.tokens[id]);
        const auto found      = vocab.find(key);
        if (found == vocab.end()) {
            vocab[key] = id;
        }
    }
    vocab_output = vocab.dump();

    merges_output.clear();
    if (!data.merges.empty()) {
        for (const std::string& merge : data.merges) {
            // GemmaTokenizer silently mis-ranks merges referencing missing
            // tokens; validate like serialize_bpe so bad metadata fails
            // extraction instead of corrupting the rank table.
            const size_t space = merge.find(' ');
            require(space != std::string::npos && merge.find(' ', space + 1) == std::string::npos,
                    "invalid merge '" + merge + "'");
            const std::string left  = merge.substr(0, space);
            const std::string right = merge.substr(space + 1);
            require(vocab.find(left) != vocab.end() && vocab.find(right) != vocab.end() &&
                        vocab.find(left + right) != vocab.end(),
                    "merge references a missing vocab token: '" + merge + "'");
            if (merge.find_first_of("\r\n") != std::string::npos) {
                continue;  // whitespace runs are handled by GemmaTokenizer's special tokens
            }
            merges_output += merge;
            merges_output += '\n';
        }
        require(!merges_output.empty(), "merge table is empty after filtering whitespace-run merges");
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
    for (float score : data.scores) {
        require(std::isfinite(score), "non-finite value in 'tokenizer.ggml.scores'");
    }

    std::unordered_set<std::string> token_set;
    token_set.reserve(data.tokens.size());
    for (const std::string& token : data.tokens) {
        token_set.insert(gemma_piece_key(token));
    }
    std::vector<size_t> piece_ids(data.tokens.size());
    std::iota(piece_ids.begin(), piece_ids.end(), 0);
    std::stable_sort(piece_ids.begin(), piece_ids.end(), [&](size_t left, size_t right) {
        return data.scores[left] > data.scores[right];
    });

    // Space-only pieces are named as ▁ runs in the vocabulary; emit the merges
    // that let BPE grow a single ▁ into each longer run, before the
    // score-ordered merges (Gemma ranks space merges lowest).
    {
        std::set<size_t> space_runs;
        for (const std::string& token : data.tokens) {
            if (token.size() >= 2 && token.find_first_not_of(' ') == std::string::npos) {
                space_runs.insert(token.size());
            }
        }
        for (size_t n : space_runs) {
            // BPE applies the first matching merge to every pair at once, so
            // a run of n spaces needs a merge for every split whose two
            // halves are vocabulary entries; (n-1, 1) alone leaves runs of
            // four or more spaces as two half-runs.
            for (size_t left = n - 1; left >= 1; --left) {
                if (vocab.find(metaspace_run(left)) == vocab.end() ||
                    vocab.find(metaspace_run(n - left)) == vocab.end()) {
                    continue;
                }
                merges_output += metaspace_run(left);
                merges_output += " ";
                merges_output += metaspace_run(n - left);
                merges_output += '\n';
            }
        }
    }

    size_t merge_count = 0;
    for (size_t id : piece_ids) {
        if (data.token_types[id] != 1) {  // NORMAL
            continue;
        }
        const std::string& piece = data.tokens[id];
        // Reconstruction is O(L²) per piece (substr + hash lookup at every split
        // offset); skip pathological pieces rather than stalling loading. Only
        // reachable with unusual/malformed GGUF metadata.
        static constexpr size_t kMaxReconstructedPieceBytes = 4096;
        if (piece.size() > kMaxReconstructedPieceBytes) {
            continue;
        }
        std::vector<size_t> split_offsets;
        for (size_t offset = 1; offset < piece.size(); ++offset) {
            const unsigned char byte = static_cast<unsigned char>(piece[offset]);
            if ((byte & 0xC0) != 0x80) {
                split_offsets.push_back(offset);
            }
        }
        for (auto split = split_offsets.rbegin(); split != split_offsets.rend(); ++split) {
            const std::string left      = piece.substr(0, *split);
            const std::string right     = piece.substr(*split);
            const std::string left_key  = gemma_piece_key(left);
            const std::string right_key = gemma_piece_key(right);
            if (token_set.find(left_key) == token_set.end() || token_set.find(right_key) == token_set.end()) {
                continue;
            }
            if (left.find_first_of("\r\n") != std::string::npos ||
                right.find_first_of("\r\n") != std::string::npos ||
                (left.find(' ') != std::string::npos && left_key == left)) {
                continue;  // non-space whitespace runs are handled by GemmaTokenizer's special tokens
            }
            merges_output += left_key;
            merges_output += ' ';
            merges_output += right_key;
            merges_output += '\n';
            ++merge_count;
        }
    }
    require(merge_count > 0, "could not reconstruct merges from SentencePiece scores");
}

bool GGUFTokenizer::extract(const std::string& gguf_path, Data& data, std::string& error, Profile profile) {
    data = {};
    error.clear();
    try {
        gguf_context* context = gguf_init_from_file(gguf_path.c_str(), {/*.no_alloc =*/true, /*.ctx =*/nullptr});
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
            if (is_unigram_json(hf_json)) {
                data.unigram_json = std::move(hf_json);
                return true;
            }
            if (is_hf_json(hf_json)) {
                data.hf_json = std::move(hf_json);
                return true;
            }
            fail("embedded 'tokenizer.huggingface.json' is not a usable BPE or Unigram tokenizer");
        }

        if (model == "gpt2") {
            if (is_hf_json(hf_json)) {
                data.hf_json = std::move(hf_json);
            } else {
                gguf_tokenizer_metadata metadata = read_gguf_tokenizer_metadata(context);
                data.hf_json                     = serialize_bpe(std::move(metadata), profile);
            }
            return true;
        }

        if (model == "t5") {
            try {
                gguf_tokenizer_metadata metadata = read_gguf_tokenizer_metadata(context);
                data.unigram_json                = serialize_unigram(metadata);
            } catch (const std::exception&) {
                if (hf_json.empty()) {
                    throw;
                }
                // Broken ggml token/score arrays: keep the embedded HF Unigram
                // JSON (same shape T5UniGramTokenizer parses) instead of silently
                // swapping in the built-in vocabulary. A structurally invalid JSON
                // still throws here, failing extraction and falling back to the
                // built-in tokenizer.
                if (!is_unigram_json(hf_json)) {
                    throw;
                }
                data.unigram_json = std::move(hf_json);
            }
            return true;
        }

        if (model == "gemma4" || model == "llama") {
            // Keep an embedded HF JSON as a fallback, but only reconstruct the
            // Gemma vocabulary/merges when the LTX-2 embedder needs them: other
            // models using a `llama` tokenizer (e.g. Mistral) do not consume them.
            if (is_hf_json(hf_json)) {
                data.hf_json = std::move(hf_json);
            }
            if (profile == Profile::GEMMA) {
                try {
                    gguf_tokenizer_metadata metadata = read_gguf_tokenizer_metadata(context);
                    serialize_vocab_and_merges(metadata, data.vocab_json, data.merges, data.gemma_special_tokens);
                } catch (const std::exception&) {
                    if (data.hf_json.empty()) {
                        throw;
                    }
                    data.vocab_json.clear();
                    data.merges.clear();
                    data.gemma_special_tokens.clear();
                }
            }
            if (data.hf_json.empty() && data.vocab_json.empty()) {
                fail("no usable tokenizer data in '" + gguf_path + "' (no tokenizer.huggingface.json and no Gemma vocabulary/merges)");
            }
            return true;
        }

        if (is_hf_json(hf_json)) {
            data.hf_json = std::move(hf_json);
            return true;
        }
        fail("unsupported tokenizer.ggml.model '" + model + "'; currently supported: gpt2/BPE, t5/Unigram, Gemma BPE");
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
}
