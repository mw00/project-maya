// src/ds4/ds4_yoco_plan.hpp - pure host-testable YOCO multi-GPU cut and cone helpers (used by ds4_model.cu).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace maya::ds4 {

// Compressed-KV / indexer-key row range shipped to remote downstream groups in layer_chunk()
// for a chunk spanning [p0 - src_put_lead, p0 + T) at compression ratio R.
// When a YOCO source layer splits a chunk at row r0 (first kv_only call over [chunk_p0, chunk_p0 + r0),
// second full call over [chunk_p0 + r0, chunk_p0 + chunk_T)):
//   - Call 1 passes src_put_skip = true and emits nothing, so sr.stage(slot) and sr.flag(slot) are untouched.
//   - Call 2 passes src_put_skip = false, src_put_lead = r0 and emits the full contiguous chunk [chunk_p0, chunk_p0 + chunk_T)
//     in a single xfer_put, matching take_src_on()'s [q0 / R, (q0 + chunk_T) / R) range exactly (#2217, #2212).
struct YocoSrcPutRange {
    bool emit = false;
    int64_t g_first = 0;
    int ng = 0;
};

inline YocoSrcPutRange yoco_src_put_range(int64_t p0, int T, int ratio, bool src_put_skip, int src_put_lead) {
    YocoSrcPutRange r;
    if (src_put_skip || ratio <= 0 || T < 0 || src_put_lead < 0) return r;
    const int64_t chunk_p0 = p0 - (int64_t) src_put_lead;
    const int64_t chunk_end = p0 + (int64_t) T;
    if (chunk_p0 < 0 || chunk_end <= chunk_p0) return r;
    r.g_first = chunk_p0 / ratio;
    r.ng = (int) std::max<int64_t>(0, chunk_end / ratio - r.g_first);
    r.emit = r.ng > 0;
    return r;
}

// Multi-GPU YOCO per-layer cone opt-in guard: DS4_YOCO_CONE=1 (--fast-prefill on) is explicitly opt-in on both
// single-GPU and multi-GPU layouts (#2212).
inline bool yoco_multi_cone_enabled(int cone_env, bool yoco_mcut, bool any_flow, bool part_srv, bool part_link,
                                    size_t n_groups, int skip, int k_yoco_min, int keep, int chunk) {
    return (cone_env == 1) && yoco_mcut && !any_flow && !part_srv && !part_link &&
           n_groups >= 2 && skip >= k_yoco_min && keep <= chunk;
}

}  // namespace maya::ds4
