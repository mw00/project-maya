// maya-hy4's CPU lane for routed experts in EXL3 form (the mul1 codebook, K 1.5, 2, 2.5 and 3 alike: K is a number in the layer,
// nothing here asks for it).  The arithmetic is maya-ds4's (src/ds4/ds4_cpu_exl3.hpp) over the same pool of threads as the
// GGUF experts' (hy4_lane.hpp, untouched: its hash is in the prompt route's key).  x86 with AVX2 and up.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "hy4_lane.hpp"

namespace hy4 {

/// A layer's routed experts in host memory, read in place: expert e is one run of bytes from at[e] (any address), its parts at
/// the same offsets in every expert of the layer (gate, up, down)
struct CpuExl3 {
    const uint8_t* const* at = nullptr;
    size_t suh[3] = {}, svh[3] = {}, trellis[3] = {};
    int n_embd = 0, n_ff = 0, k2 = 0;   // the experts' width in and out, the gate's outputs, twice K
    float limit = 0.0f;                 // the SwiGLU's clamp (0: none)
    size_t bytes = 0;                   // an expert, from its first byte to its last (warm_experts)
    /// An expert with gemm_from tokens or more in a call: 0 the row kernels as for the others, 1 GEMMs over pieces of its
    /// inputs (the same bits), 2 GEMMs over all of its inputs (the sums in another order: other last bits, about twice
    /// as fast at 16 tokens), for prompt chunks only (lane_exl3_form).  HY4_EXL3_GEMM.  Run and measured with AVX2
    /// only: the AVX-512 and VNNI tiers have GEMM kernels of their own
    int gemm = 0, gemm_from = 8;
    int window = 0;   // a token window's tokens at most (k::kMaxWin, set by the engine): never gemm 2 (lane_exl3_form)

    /// whether this CPU and these sizes can be run (err: why not)
    bool ok(std::string& err) const;
};

/// cpu_experts for them: out [T][n_embd] = each token's weighted sum of its entries' experts (rows with no entry: 0), added
/// up in the entries' order.  The same bits for any number of threads, and for an entry whatever else is in the call - but,
/// with gemm 2 in a prompt chunk (more than ex.window tokens), for whether its expert has gemm_from tokens there.
void cpu_experts(Lane& lane, const CpuExl3& ex, const std::vector<CpuEntry>& entries, const float* x, int T, float* out);

/// The form a call of T tokens takes: ex.gemm, but never 2 in a token window.  There the rows of several requests
/// (--parallel) or of a draft share a call, and a token's bits may not depend on how many others use its expert: 1
/// where its kernels were run (AVX2), else 0 - the same bits
int lane_exl3_form(const CpuExl3& ex, int T);

/// CpuExl3::gemm as HY4_EXL3_GEMM asks for it (v: its value; null or empty: 2 where the AVX2 kernels run, 0 elsewhere).
/// False: not 0, 1 or 2, `mode` is as if it were unset
bool lane_exl3_gemm(const char* v, int& mode);

/// (tests, benches) the GEMMs run so far
std::atomic<uint64_t>& lane_exl3_gemms();

/// These experts' pages read into this process, as warm_experts does for a GGUF's
void warm_experts(const CpuExl3& ex, const std::vector<int>& experts, const std::atomic<bool>& stop);
/// the build of this file and the EXL3 kernels below it - a hash of their sources, or "unknown" (the prompt route's key: the
/// rates of one build say nothing about another's)
const char* lane_exl3_kernels_id();

}  // namespace hy4
