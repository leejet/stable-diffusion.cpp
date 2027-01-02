#ifndef __SD_MODEL_IO_GGUF_TOKENIZER_IO_H__
#define __SD_MODEL_IO_GGUF_TOKENIZER_IO_H__

#include <cstdint>
#include <string>
#include <vector>

struct gguf_context;

// The tokenizer metadata embedded in a text-encoder GGUF, read straight from
// the file's key/value store. Serialization into tokenizer documents lives in
// src/tokenizers/gguf_tokenizer.cpp.
struct gguf_tokenizer_metadata {
    std::string model;
    std::string pre;  // required for BPE; an absent key must not select a regex
    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    std::vector<std::string> merges;
    std::vector<float> scores;  // Unigram log-probabilities (serialize_unigram).
    int bos_id = -1;
    int eos_id = -1;
    int unk_id = -1;
    int add_bos = -1;  // -1: key absent, 0/1: explicit (read_bool collapses both to false)
    int add_eos = -1;
    bool add_space_prefix = false;
    bool normalizer_nfc = false;
    bool normalizer_lowercase = false;
    bool normalizer_strip_accents = false;
};

// Reads the tokenizer metadata out of an open GGUF context. Throws
// std::runtime_error on missing required keys or malformed values.
gguf_tokenizer_metadata read_gguf_tokenizer_metadata(const gguf_context* context);

#endif  // __SD_MODEL_IO_GGUF_TOKENIZER_IO_H__
