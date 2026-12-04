// include/strata/core/lora_adapter.hpp - a llama.cpp LoRA adapter GGUF, merged into a model's projections at load.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace maya::qwen::core {

// One adapted projection: W + scale * B A, with A rank x in and B out x rank, row-major.
struct LoraPair {
    int64_t in = 0, out = 0, rank = 0;
    float scale = 0.0f;
    std::vector<float> a, b;
};

class LoraAdapter {
public:
    // Reads a LoRA for a model of architecture `arch`; a pair's scale is user_scale * alpha / rank, or user_scale.
    bool open(const std::string& path, const std::string& arch, float user_scale, std::string& err);
    // The pair for a model tensor ("blk.3.attn_q.weight"), or nullptr.
    const LoraPair* find(const std::string& name) const;
    const std::map<std::string, LoraPair>& pairs() const { return pairs_; }

private:
    std::map<std::string, LoraPair> pairs_;
};

// The ne1 rows of a ne0-wide projection of GGUF type `type` with the pair added, as Q8_0 blocks.
bool lora_merge_q8_0(uint32_t type, const void* rows, int64_t ne0, int64_t ne1, const LoraPair& pair,
                     std::vector<uint8_t>& out, std::string& err);

}  // namespace strata::core
