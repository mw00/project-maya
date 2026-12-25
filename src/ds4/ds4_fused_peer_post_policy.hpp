#pragma once

#include <type_traits>

namespace maya::ds4::fused_peer_post {

// Match ds4_env's precedence, including an explicit 0 overriding the short name.
template <class Lookup>
inline bool enabled(Lookup get) {
    const char* v = get("MAYA_DS4_FUSED_PEER_POST");
    if (v == nullptr) v = get("DS4_FUSED_PEER_POST");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

struct Window {
    bool opt_in, peer_ar_ok;
    int nm, T, dim, hc;
    bool late, ar_post, late_post, hc_side, ablate_active, prefetch;
    const float* cpu_part;
    const int* cpu_flags;
};

constexpr bool valid_shape(int T, int dim, int hc, int max_rows, int max_dim) {
    return T >= 1 && T <= max_rows && T <= 32 && dim > 0 && dim <= max_dim && dim % 4 == 0 && hc >= 1 && hc <= 8;
}

// PeerAr exchanges exact F32 rows. A different wire format needs its own rounding contract.
// The host can check the mailbox pointers only. The GPU reads the flags after the answer arrives.
template <class WirePtr>
constexpr bool eligible(const Window& w, int max_rows, int max_dim) {
    return w.opt_in && w.peer_ar_ok && w.nm == 2 && valid_shape(w.T, w.dim, w.hc, max_rows, max_dim) &&
           w.late && w.ar_post && w.late_post && !w.hc_side && !w.ablate_active && !w.prefetch &&
           w.cpu_part != nullptr && w.cpu_flags != nullptr && std::is_same_v<WirePtr, float*>;
}

}  // namespace maya::ds4::fused_peer_post
