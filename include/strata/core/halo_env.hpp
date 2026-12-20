// include/strata/core/halo_env.hpp - how every reader of STRATA_HALO_Q4 / STRATA_HALO_Q4_EXACT and the STRATA_HALO_Q4_<SUB> switches reads its value (REVIEW-STRIX M6:
// the `strata` header said "1" only, strata-q4-lite said any value but "0", so "STRATA_HALO_Q4=true" was on in one engine and off in the other).
//
// Off: unset, empty, "0", "false", "off", "no" (any case).  On: anything else.  Header-only, no HIP.
#pragma once

#include <cctype>
#include <cstring>

namespace strata::core {

inline bool halo_env_truthy(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    char b[8] = {};
    size_t n = 0;
    for (; v[n] != '\0' && n < sizeof b - 1; ++n) b[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(v[n])));
    if (v[n] != '\0') return true;   // longer than any of the off words
    return !(std::strcmp(b, "0") == 0 || std::strcmp(b, "false") == 0 || std::strcmp(b, "off") == 0 || std::strcmp(b, "no") == 0);
}

}  // namespace strata::core
