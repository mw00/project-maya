// include/maya/core/glm_verify_commit.hpp - shared speculative verify-window emission/commit helper.
//
// Plain C++ (no CUDA): shared directly by Glm5Model::decode_dflash (src/core/glm_dflash.cu),
// Glm5Model::decode_spec_pipe (src/core/glm_mtp.cu), and the CPU regression test
// (tests/glm_dsa/glm_verify_commit_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::core {

struct VerifyWindowCommit {
    int keep = 1;       ///< rows to commit into KV/KDA/DSA (1 anchor + emitted drafts that must be forwarded)
    int32_t y2 = -1;    ///< next anchor token to emit after window_commit when `more == true`, else -1
    bool more = true;   ///< false if emit() returned false or produced reached max_new inside the window
};

/// Emit up to `acc` accepted draft tokens from `out[0..acc]` and compute the commit count `keep` and next token `y2`.
///
/// Invariants:
/// - On `!more` (EOS, max_new, PAUSE, STOP) at offset `kept`: does NOT increment `kept` (`keep = 1 + kept`, leaving
///   `pos_ == full - 1` so pause_snapshot retains the decoded state) and does NOT invoke `forced_fn` for unused `y2`.
/// - On `more && force_tok >= 0` (think_budget / loop guard forced the next token): increments `kept` so `out[kept]`
///   is committed and returns `y2 = forced_fn(out[keep - 1])` to emit after window_commit.
template <class ForcedFn, class EmitFn>
inline VerifyWindowCommit commit_verify_window_tokens(int acc, const int32_t* out, int64_t max_new,
                                                      uint64_t& sampler_counter, int64_t& produced,
                                                      int& last_tok, const int32_t& force_tok,
                                                      ForcedFn&& forced_fn, EmitFn&& emit_fn) {
    bool more = true;
    int kept = 0;   // drafts emitted
    for (; kept < acc; ++kept) {
        sampler_counter += 1;
        ++produced;
        const int32_t tok_k = forced_fn(out[(size_t) kept]);
        last_tok = tok_k;
        more = emit_fn(tok_k) && produced < max_new;
        if (!more) break;
        if (force_tok >= 0) {
            ++kept;
            break;
        }
    }
    const int keep = 1 + kept;
    const int32_t y2 = more ? forced_fn(out[(size_t) keep - 1]) : -1;
    return {keep, y2, more};
}

}  // namespace maya::core
