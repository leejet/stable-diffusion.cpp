#include "vocab.h"

#ifndef SD_USE_EMBED_FOR_TOKENIZERS
#include "clip_merges.hpp"
#include "gemma_merges.hpp"
#include "gemma_vocab.hpp"
#include "mistral_merges.hpp"
#include "mistral_vocab.hpp"
#include "qwen_merges.hpp"
#include "t5.hpp"
#include "umt5.hpp"
#else

// https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/tokenizer/merges.txt
// 524619
// 9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a
static const unsigned char clip_merges_utf8_c_str[] = {
#embed CLIP_MERGES_HPP_BIN_ARRAY_FILE
};

// https://huggingface.co/google/gemma-3-12b-it/tree/main
// (minified?)
static const unsigned char gemma_merges_utf8_c_str[] = {
#embed GEMMA_MERGES_HPP_BIN_ARRAY_FILE
};
static const unsigned char gemma_vocab_json_utf8_c_str[] = {
#embed GEMMA_VOCAB_HPP_BIN_ARRAY_FILE
};

// https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Base-2503/tree/main
// (minified?)
static const unsigned char mistral_merges_utf8_c_str[] = {
#embed MISTRAL_MERGES_HPP_BIN_ARRAY_FILE
};
static const unsigned char mistral_vocab_json_utf8_c_str[] = {
#embed MISTRAL_VOCAB_HPP_BIN_ARRAY_FILE
};

// https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/merges.txt
// 1671839
// 599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3
static const unsigned char qwen2_merges_utf8_c_str[] = {
#embed QWEN_MERGES_HPP_BIN_ARRAY_FILE
};

// https://huggingface.co/google/flan-t5-xxl/blob/main/tokenizer.json
// 2424064 (minified)
// fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a
static const unsigned char t5_tokenizer_json_str[] = {
#embed T5_HPP_BIN_ARRAY_FILE
};

// https://huggingface.co/google/umt5-xxl/blob/main/tokenizer.json
// 16853013 (minified)
// af904105ce1071b1202bba0059a841f4a7b85b48b6ec179c4948e3483476e0dd
static const unsigned char umt5_tokenizer_json_str[] = {
#embed UMT5_HPP_BIN_ARRAY_FILE
};

#endif

std::string load_clip_merges() {
    std::string merges_utf8_str(reinterpret_cast<const char*>(clip_merges_utf8_c_str), sizeof(clip_merges_utf8_c_str));
    return merges_utf8_str;
}

std::string load_qwen2_merges() {
    std::string merges_utf8_str(reinterpret_cast<const char*>(qwen2_merges_utf8_c_str), sizeof(qwen2_merges_utf8_c_str));
    return merges_utf8_str;
}

std::string load_mistral_merges() {
    std::string merges_utf8_str(reinterpret_cast<const char*>(mistral_merges_utf8_c_str), sizeof(mistral_merges_utf8_c_str));
    return merges_utf8_str;
}

std::string load_mistral_vocab_json() {
    std::string json_str(reinterpret_cast<const char*>(mistral_vocab_json_utf8_c_str), sizeof(mistral_vocab_json_utf8_c_str));
    return json_str;
}

std::string load_t5_tokenizer_json() {
    std::string json_str(reinterpret_cast<const char*>(t5_tokenizer_json_str), sizeof(t5_tokenizer_json_str));
    return json_str;
}

std::string load_umt5_tokenizer_json() {
    std::string json_str(reinterpret_cast<const char*>(umt5_tokenizer_json_str), sizeof(umt5_tokenizer_json_str));
    return json_str;
}

std::string load_gemma_merges() {
    std::string merges_utf8_str(reinterpret_cast<const char*>(gemma_merges_utf8_c_str), sizeof(gemma_merges_utf8_c_str));
    return merges_utf8_str;
}

std::string load_gemma_vocab_json() {
    std::string json_str(reinterpret_cast<const char*>(gemma_vocab_json_utf8_c_str), sizeof(gemma_vocab_json_utf8_c_str));
    return json_str;
}
