// include/strata/q4lite/q4_ple.hpp - the Qwen4 PLE n-gram hash (Qwen4MoeTextNGramEmbedding in ref/modeling_qwen4_moe.py), host side.
//
// Row indices of the n-gram table for every token: heads 0..7 are the bigram heads, 8..15 the trigram heads; head h of PLE layer index L has
// vocabulary size = the (L*16 + h + 1)-th prime after ngram_vocab_size_base - 1 and offset = running sum of the sizes; the layer multipliers come from a
// splitmix64 chain of `seed + 10007 * L`.  The EOS token cuts the n-gram context: a shifted token is the real one only when no EOS lies between it
// and the current position, else EOS.  Before the first token of a sequence the context is EOS.  The table (PLE-Q4.gguf / PLE-Q8_0.gguf) is read
// by strata::kernels::PleTable (row count, row format and alignment from the GGUF itself, never from constants here).
#pragma once

#include <cstdint>
#include <vector>

namespace strata::q4lite {

struct PleHash {
    int ngram = 3, heads_per = 8, n_heads = 16;
    int32_t eos = 248044;
    std::vector<uint64_t> mult;        // [ngram]
    std::vector<uint64_t> vocab;       // [n_heads]
    std::vector<uint64_t> offset;      // [n_heads]
    uint64_t total_rows = 0;           // sum of vocab (before padding to the divisor)

    // ple_layer_index: position of the layer in ple_layer_ids (0 for the single PLE layer)
    void init(int ngram_size, int heads_per_ngram, int64_t vocab_base, int unigram_vocab, int seed, int ple_layer_index, int eos_id);
    // rows [n][n_heads] for n tokens `tok[0..n)`; `ctx` = the ngram-1 tokens before tok[0] (oldest first; eos when the sequence starts)
    void rows(const int32_t* tok, int n, const int32_t* ctx, uint32_t* out) const;
    // SpecMoEOff++: preserves EOS context-cut rules AND substitutes `image_token_id` (>= 0) for any negative/placeholder token id
    void rows_spec(const int32_t* tok, int n, const int32_t* ctx, int32_t image_token_id, uint32_t* out) const;
};

}  // namespace strata::q4lite
