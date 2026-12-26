#pragma once

namespace hy4 {

// Each P2P wire holds one staggered half, even when the prompt runs as a whole chunk.
inline int ix_p2p_half_rows(int Tc) {
    return Tc > 0 ? static_cast<int>((Tc + 1LL) / 2) : 0;
}

inline bool ix_p2p_exchange_ok(bool ix_p2p_env, bool has_buf, int T, int Tc, int tp, int kSub) {
    if (!ix_p2p_env || !has_buf || T <= 0 || Tc <= 0 || tp <= 0 || kSub <= 0) return false;
    if (T > ix_p2p_half_rows(Tc) || T % kSub != 0) return false;
    const int nsb = T / kSub;
    const auto slabs = 2LL * tp;
    return nsb >= slabs && (nsb % slabs) == 0;
}

}  // namespace hy4
