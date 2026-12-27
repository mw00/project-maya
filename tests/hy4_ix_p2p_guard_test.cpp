#include "../src/hy4/hy4_ix_p2p_guard.hpp"

#include <climits>
#include <cstdio>
#include <initializer_list>
#include <vector>

#define CHECK(expr)                                                        \
    do {                                                                   \
        if (!(expr)) {                                                     \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);        \
            return 1;                                                      \
        }                                                                  \
    } while (0)

int main() {
    using hy4::ix_p2p_exchange_ok;
    using hy4::ix_p2p_half_rows;
    constexpr int kSub = 64;

    // 64K context, non-staggered TP4: the old gate admitted a full chunk.
    // Rank 0's second slab starts past the end of its 1,024-row wire.
    {
        constexpr int Tc = 2048, T = 2048, tp = 4;
        constexpr int nsb = (T + kSub - 1) / kSub;
        CHECK(nsb >= 2 * tp && nsb % (2 * tp) == 0 && T % kSub == 0);
        constexpr int csb = nsb / (2 * tp);
        constexpr int first = (2 * tp - 1) * csb * kSub;
        CHECK(first == 1792 && first + csb * kSub - 1 == 2047);
        CHECK(ix_p2p_half_rows(Tc) == 1024 && first >= ix_p2p_half_rows(Tc));
        CHECK(!ix_p2p_exchange_ok(true, true, T, Tc, tp, kSub));
    }
    CHECK(!ix_p2p_exchange_ok(true, true, 4096, 4096, 4, kSub));
    CHECK(ix_p2p_exchange_ok(true, true, 1024, 2048, 4, kSub));
    CHECK(ix_p2p_exchange_ok(true, true, 2048, 4096, 4, kSub));
    CHECK(ix_p2p_exchange_ok(true, true, 1024, 2049, 4, kSub));
    CHECK(ix_p2p_exchange_ok(true, true, 1024, 2047, 4, kSub));
    CHECK(!ix_p2p_exchange_ok(true, true, ix_p2p_half_rows(1920) + kSub, 1920, 4, kSub));

    CHECK(!ix_p2p_exchange_ok(false, true, 1024, 2048, 4, kSub));
    CHECK(!ix_p2p_exchange_ok(true, false, 1024, 2048, 4, kSub));
    for (int bad : {0, -1}) {
        CHECK(ix_p2p_half_rows(bad) == 0);
        CHECK(!ix_p2p_exchange_ok(true, true, bad, 2048, 4, kSub));
        CHECK(!ix_p2p_exchange_ok(true, true, 1024, bad, 4, kSub));
        CHECK(!ix_p2p_exchange_ok(true, true, 1024, 2048, bad, kSub));
        CHECK(!ix_p2p_exchange_ok(true, true, 1024, 2048, 4, bad));
    }
    CHECK(!ix_p2p_exchange_ok(true, true, 513, 2048, 4, kSub));  // partial sub-batch
    CHECK(!ix_p2p_exchange_ok(true, true, 448, 2048, 4, kSub));  // fewer than 2 * tp
    CHECK(!ix_p2p_exchange_ok(true, true, 576, 2048, 4, kSub));  // uneven slabs
    CHECK(ix_p2p_half_rows(INT_MAX) == INT_MAX / 2 + 1);
    CHECK(!ix_p2p_exchange_ok(true, true, 1024, 2048, INT_MAX, kSub));

    int tested = 0, accepted = 0;
    for (int Tc : {256, 512, 1024, 1025, 2048, 2049, 4096}) {
        const int rows = ix_p2p_half_rows(Tc);
        CHECK(rows == (Tc + 1) / 2);
        for (int tp : {1, 2, 3, 4, 8}) {
            for (int T = 0; T <= Tc + kSub; ++T) {
                const bool ok = ix_p2p_exchange_ok(true, true, T, Tc, tp, kSub);
                CHECK(ok == (T > 0 && T <= rows && T % (2 * tp * kSub) == 0));
                ++tested;
                if (!ok) continue;
                ++accepted;

                // Track the writer of every row, then check the peer chosen by ix_unpack_p2p.
                const int csb = (T / kSub) / (2 * tp);
                std::vector<int> owner(T, -1);
                for (int tpm = 0; tpm < tp; ++tpm) {
                    const int slabs[2] = {tpm * csb, (2 * tp - 1 - tpm) * csb};
                    for (int slab : slabs) {
                        for (int t = slab * kSub; t < (slab + csb) * kSub; ++t) {
                            CHECK(t >= 0 && t < rows && t < T);
                            CHECK(owner[t] == -1);
                            owner[t] = tpm;
                        }
                    }
                }
                for (int t = 0; t < T; ++t) {
                    const int grp = (t / kSub) / csb;
                    CHECK(owner[t] == (grp < tp ? grp : 2 * tp - 1 - grp));
                }
            }
        }
    }
    std::printf("hy4_ix_p2p_guard_test: %d cases, %d balanced exchanges passed\n", tested, accepted);
    return 0;
}
