// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/slot_gdn_vmm.hpp - per-slot 2 MiB elastic VMM GDN state sizing & policy (header-only, CPU).
//
// STRATA_SLOT_GDN_ELASTIC (opt-in; default OFF when STRATA_KQP_PARALLEL is off, default ON under STRATA_KQP_PARALLEL=1):
//   =1      reserve virtual addresses for each batch slot's FP32 GDN recurrent + conv buffers (62.81 MiB on Qwen4),
//           map 0 physical 2 MiB VMM chunks while idle, map on demand when a slot activates (free VRAM first, then
//           borrowing 2 MiB VMM chunks from the expert cache and returning on shrink), and unmap back to 0 when
//           uncached slots finish.  100% 0-ULP bit-exact FP32 arithmetic; addresses never move so CUDA graphs stay valid.
//   =0      keep static per-slot GDN buffers carved inside each slot's session arena.
#pragma once

#include <cstdint>

namespace strata::core {

/// Parse STRATA_SLOT_GDN_ELASTIC.
/// Sets `explicit_set = true` if `env` is non-null and non-empty.
/// Returns true when truthy (not "0", "f", "F", "n", "N").
inline bool slot_gdn_elastic_parse(const char* env, bool& explicit_set) {
    explicit_set = (env != nullptr && env[0] != '\0');
    if (!explicit_set) return false;
    return env[0] != '0' && env[0] != 'f' && env[0] != 'F' && env[0] != 'n' && env[0] != 'N';
}

/// Resolve whether STRATA_SLOT_GDN_ELASTIC is requested:
///   - explicit env wins (=0 disables even under STRATA_KQP_PARALLEL=1; =1 enables standalone)
///   - unset defaults to `kqp_parallel_on` (OFF when STRATA_KQP_PARALLEL is off).
inline bool slot_gdn_elastic_requested(const char* env, bool kqp_parallel_on) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    (void) env;
    (void) kqp_parallel_on;
    return false;
#else
    bool explicit_set = false;
    const bool parsed = slot_gdn_elastic_parse(env, explicit_set);
    return explicit_set ? parsed : kqp_parallel_on;
#endif
}

/// Whole 2 MiB VMM chunks needed to back `gdn_bytes` (0 when gdn_bytes == 0 or granule == 0).
inline int64_t slot_gdn_vmm_chunks(uint64_t gdn_bytes, uint64_t granule) {
    if (gdn_bytes == 0 || granule == 0) return 0;
    return (int64_t) ((gdn_bytes + granule - 1) / granule);
}

}  // namespace strata::core
