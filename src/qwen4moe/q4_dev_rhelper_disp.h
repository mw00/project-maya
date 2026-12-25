// Project Maya - qwen4moe
// q4_dev_rhelper_disp.h - the lead side of the cross-vendor two-GPU remote helper: which of a
// layer's routed experts this GPU computes itself, and which go to the helper over /dev/shm.
//
// Contract (q4_rhelper.h, cold mode - NC_RH_MODE_COLD / Q4_RH_MODE_COLD): the helper loads the
// experts that did NOT fit in the lead's VRAM (a complementary VRAM extension). lead_vram_mask
// [(n_layer + 1) * n_exp] marks, per (layer, expert), whether the lead holds it. A token's picked
// expert is therefore:
//   lead_vram_mask[il * n_exp + e] != 0  ->  computed here (the lead's VRAM / the existing lane path)
//   lead_vram_mask[il * n_exp + e] == 0  ->  dispatched to the helper (a Q4RhJob per layer window)
// and if the helper is slow or dead (gpu_timeout / helper_dead in the rhelper header) the CPU lane
// (q4_dev_lane) takes those picks back - the same fallback DS4 and NemoChonk use.
//
// This header is the decision core only; it is engine-data independent (plain ids + the mask) so it
// compiles and can be unit-tested on its own. The moe() integration (q4_dev_forward.cpp) feeds it the
// layer's routed selection and acts on the split: helper experts become rhelper jobs, local experts
// stay on the grouped-GEMM / lane path; the caller handles dispatch and result merging.
#pragma once

#include "q4_rhelper.h"

#include <cstdint>
#include <vector>

namespace q4 {

// Partition the DISTINCT experts picked by this layer's step into "the helper computes them" and
// "the lead computes them", per the cold-mode contract above.
//
//   sel             n_sel routed expert ids (the step's picks; may repeat an expert across tokens)
//   il              this layer's trunk index (0 .. n_layer-1); the mask row is il * n_exp
//   lead_vram_mask  [(n_layer + 1) * n_exp] from the rhelper header; non-zero => the lead holds it
//   n_exp           this model's expert count per layer
//   helper_experts  out: the distinct experts to dispatch to the helper (ascending, first-seen order)
//   local_experts   out: the distinct experts the lead keeps (ascending, first-seen order)
//
// Returns the number of distinct helper experts. 0 means "nothing to dispatch" - the caller keeps the
// whole layer on the local path (and the rhelper stays idle). Out-of-range ids are ignored; a null
// selection or mask yields an empty split (never dispatches on bad input).
inline uint32_t q4_rh_split_selection(const int32_t * sel, int64_t n_sel, uint32_t il,
                                      const uint8_t * lead_vram_mask, uint32_t n_exp,
                                      std::vector<uint32_t> & helper_experts,
                                      std::vector<uint32_t> & local_experts) {
    helper_experts.clear();
    local_experts.clear();
    if (sel == nullptr || n_sel <= 0 || lead_vram_mask == nullptr || n_exp == 0) {
        return 0u;
    }
    std::vector<uint8_t> seen(n_exp, 0u);  // one byte per expert: has this pick been placed already
    for (int64_t i = 0; i < n_sel; ++i) {
        const int32_t e = sel[i];
        if (e < 0 || static_cast<uint32_t>(e) >= n_exp) {
            continue;  // a malformed id is skipped, not dispatched
        }
        if (seen[static_cast<size_t>(e)]) {
            continue;  // already placed on its first pick
        }
        seen[static_cast<size_t>(e)] = 1u;
        const uint8_t in_lead = lead_vram_mask[static_cast<size_t>(il) * n_exp + static_cast<size_t>(e)];
        if (in_lead != 0u) {
            local_experts.push_back(static_cast<uint32_t>(e));
        } else {
            helper_experts.push_back(static_cast<uint32_t>(e));
        }
    }
    return static_cast<uint32_t>(helper_experts.size());
}

}  // namespace q4