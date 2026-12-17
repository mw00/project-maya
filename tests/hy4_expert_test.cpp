// maya-hy4's copies of an expert (src/hy4/hy4_expert.hpp; no GPU) against three memcpy by hand, as every copy in the engine was
// written before: gate, up and down of random sizes at padded places, the host's copy as three tensors.  The pieces in any
// order and on their own threads' turns give the same blob, the padding is left alone, and same() sees one wrong byte anywhere
// in a matrix, none in the padding.  And an EXL3 expert, one run of bytes at any address, K 2, 2.5 and 3 and small odd sizes:
// the slot holds the run from its start, nothing behind it is written, the three pieces cover it once.
#include "../src/hy4/hy4_expert.hpp"
#include "../src/hy4/hy4_lane.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {
struct Host {   // (what the helper reads of CpuExperts)
    std::vector<uint8_t> g, u, d;
    size_t g_stride = 0, d_stride = 0;
    const uint8_t* G(size_t e) const { return g.data() + e * g_stride; }
    const uint8_t* U(size_t e) const { return u.data() + e * g_stride; }
    const uint8_t* D(size_t e) const { return d.data() + e * d_stride; }
};
}  // namespace

int main() {
    std::mt19937 rng(12);
    const auto fill = [&](std::vector<uint8_t>& v, size_t n) {
        v.resize(n);
        for (uint8_t& b : v) b = (uint8_t) rng();
    };
    for (int run = 0; run < 300; ++run) {
        Host h;
        constexpr size_t N = 5;
        h.g_stride = 1 + rng() % 700, h.d_stride = 1 + rng() % 700;
        fill(h.g, N * h.g_stride), fill(h.u, N * h.g_stride), fill(h.d, N * h.d_stride);
        const auto pad = [](size_t n) { return (n + 255) / 256 * 256; };
        const size_t tr[3] = {0, pad(h.g_stride), 2 * pad(h.g_stride)}, blob = tr[2] + pad(h.d_stride);
        const auto xp = hy4::expert_pieces(h, tr);
        CHECK(xp.sum() == 2 * h.g_stride + h.d_stride && xp.end() == tr[2] + h.d_stride);
        for (size_t e = 0; e < N; ++e) {
            std::vector<uint8_t> want(blob, 0xa5), got = want, parts = want;
            std::memcpy(want.data() + tr[0], h.G(e), h.g_stride);
            std::memcpy(want.data() + tr[1], h.U(e), h.g_stride);
            std::memcpy(want.data() + tr[2], h.D(e), h.d_stride);
            xp.put(e, got.data());
            CHECK(got == want);
            int order[3] = {0, 1, 2};
            std::shuffle(order, order + 3, rng);
            for (int p : order) xp.put(e, p, parts.data());
            CHECK(parts == want && xp.same(e, want.data()));
            for (int p = 0; p < 3; ++p) {
                const size_t at = xp.to(p) + rng() % xp.bytes(p);
                want[at] ^= 1;
                CHECK(!xp.same(e, want.data()));
                want[at] ^= 1;
                if (xp.to(p) + xp.bytes(p) < (p < 2 ? tr[p + 1] : blob)) {   // (the padding behind it)
                    want[xp.to(p) + xp.bytes(p)] ^= 1;
                    CHECK(xp.same(e, want.data()));
                    want[xp.to(p) + xp.bytes(p)] ^= 1;
                }
            }
        }
    }
    // the engine's own CpuExperts in its three layouts: three tensors, one blob an expert at a step, and some experts in
    // pinned blobs of their own (HY4_PSTREAM) - where the file's copy of those is spoiled, so a read of it is seen
    for (int run = 0; run < 300; ++run) {
        constexpr size_t N = 6;
        const size_t gs = 1 + rng() % 700, ds = 1 + rng() % 700, a = (gs + 255) / 256 * 256;
        const size_t tr[3] = {0, a, 2 * a}, blob = 2 * a + (ds + 255) / 256 * 256;
        std::vector<uint8_t> all, g, u, d;
        fill(all, N * blob), fill(g, N * gs), fill(u, N * gs), fill(d, N * ds);
        hy4::CpuExperts cx;
        cx.g_stride = gs, cx.d_stride = ds;
        const int kind = run % 3;
        if (kind == 1) cx.gate = all.data(), cx.up = all.data() + tr[1], cx.down = all.data() + tr[2], cx.step = blob;
        else cx.gate = g.data(), cx.up = u.data(), cx.down = d.data();
        std::vector<const uint8_t*> own(N, nullptr);
        if (kind == 2) {
            for (size_t e = 0; e < N; e += 2) {
                own[e] = all.data() + (N - 1 - e) * blob;
                g[e * gs] = (uint8_t) ~own[e][tr[0]], u[e * gs] = (uint8_t) ~own[e][tr[1]], d[e * ds] = (uint8_t) ~own[e][tr[2]];
            }
            cx.blobp = own.data(), cx.off_g = tr[0], cx.off_u = tr[1], cx.off_d = tr[2];
        }
        const auto xp = hy4::expert_pieces(cx, tr);
        for (size_t e = 0; e < N; ++e) {
            const uint8_t* b = kind == 1 ? all.data() + e * blob : own[e];
            std::vector<uint8_t> want(blob, 0xa5), got = want;
            std::memcpy(want.data() + tr[0], b ? b + tr[0] : g.data() + e * gs, gs);
            std::memcpy(want.data() + tr[1], b ? b + tr[1] : u.data() + e * gs, gs);
            std::memcpy(want.data() + tr[2], b ? b + tr[2] : d.data() + e * ds, ds);
            xp.put(e, got.data());
            CHECK(got == want && xp.same(e, want.data()));
        }
    }
    for (int run = 0; run < 400; ++run) {
        const Host none;
        const size_t real[3] = {1787916, 2230284, 2672652};   // (suh, svh: 6,144 bytes a matrix, 12 of padding, 1536 x 1536 at K 2, 2.5 and 3)
        const size_t n = run < 12 ? real[run % 3] : 1 + rng() % 5000;
        constexpr size_t N = 3;
        std::vector<uint8_t> file;
        fill(file, N * (n + 64));
        std::vector<const uint8_t*> at;
        for (size_t e = 0; e < N; ++e) at.push_back(file.data() + (N - 1 - e) * (n + 64) + 4 * (rng() % 16));   // (any order, any multiple of 4)
        const auto xp = hy4::expert_pieces(none, at, n);
        CHECK(xp.sum() == n && xp.end() == n && xp.to(0) == 0);
        CHECK(xp.to(1) == xp.bytes(0) && xp.to(2) == xp.to(1) + xp.bytes(1) && xp.to(2) + xp.bytes(2) == n);
        const size_t slot = (n + 255) / 256 * 256;
        for (size_t e = 0; e < N; ++e) {
            std::vector<uint8_t> want(slot, 0xa5), got = want;
            std::memcpy(want.data(), at[e], n);
            for (int p : {2, 0, 1}) xp.put(e, p, got.data());
            CHECK(got == want && xp.same(e, got.data()));
            const size_t bad = rng() % n;
            got[bad] ^= 1;
            CHECK(!xp.same(e, got.data()));
            got[bad] ^= 1;
            if (slot > n) {
                got[n] ^= 1;
                CHECK(xp.same(e, got.data()));
            }
        }
    }
    std::printf("hy4_expert_test: ok\n");
    return 0;
}
