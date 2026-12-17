// maya-hy4's CPU lane for routed experts in EXL3 form (the mul1 codebook, K 2, 2.5 and 3 alike: K is a number in the layer,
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

    /// whether this CPU and these sizes can be run (err: why not)
    bool ok(std::string& err) const;
};

/// cpu_experts for them: out [T][n_embd] = each token's weighted sum of its entries' experts (rows with no entry: 0), added
/// up in the entries' order.  The same bits for any number of threads, and for an entry whatever else is in the call.
void cpu_experts(Lane& lane, const CpuExl3& ex, const std::vector<CpuEntry>& entries, const float* x, int T, float* out);

/// These experts' pages read into this process, as warm_experts does for a GGUF's
void warm_experts(const CpuExl3& ex, const std::vector<int>& experts, const std::atomic<bool>& stop);
/// the build of this file and the EXL3 kernels below it - a hash of their sources, or "unknown" (the prompt route's key: the
/// rates of one build say nothing about another's)
const char* lane_exl3_kernels_id();

}  // namespace hy4
