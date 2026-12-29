// tests/glm_dsa/glm_pipe_embed_spill_test.cpp - glm-dsa L1-4: which stage of the PIPELINED verify window
// (window_pipe / win_pipe_part, src/core/glm_window.cu) diverges on a GLM-5.3 744B DSA pack.  CPU only, plain C++;
// no GPU, no pack weights (the mirrored geometry of glm_state_layout_test.cpp's glm53(), spliced by glm_pipe_geom.hpp).
//
// The pipelined part embedded with gf::embed_streams - a kernel that writes 4 * n_embd floats UNCONDITIONALLY (the
// mHC convention: R[idx] = emb[idx % n_embd], idx < 4 * n_embd).  On glm-dsa hc is 1: the arena is
// [0, 2 * hc * n_embd) residual pair, then the first carried DSA layer's latent cache.  The 4E write puts
// 2E floats over the FRONT of that cache - rows 0 .. 2E/lat_pp-1, silent, on every pipelined token.  The token path
// and the batched window use glmres::res_embed (hc * E floats).  The head refusal (gf::head_prep's 4096 limit) was
// the crash, not this; a repaired head alone still picked garbage.
//
// [1] THE ARENA: with the real geometry, the residual pair is 2E, the first cache starts exactly there, lat_pp is
//     kv_lora / 2, the 4E writer's row set is whole rows 0..2E/lat_pp-1, and an mHC (hc 4) arena's 4E write stays
//     inside its 8E residual pair (zero cache rows).  res_embed's write ends at the residual pair's midpoint: it
//     can never reach a cache byte.
// [2] THE STAGE MATRIX on the CPU twins (SMALL DSA geometry, full/shared stack, chained hidden): the residual
//     input row is identical (it is the SAME write below the cache), the per-token SELECTION at layer 0 is
//     identical (index keys are untouched), and divergence appears exactly at the positions whose selection reads
//     a spilled latent row: the attention output (mla2) -> the layer-0 hidden -> (chained) every later layer's
//     hidden -> the head input -> the pick.  Every position and every selection before the spill is bit-identical.
#include "maya/core/glm_state_layout.hpp"
#include "maya/core/glm_model.hpp"
#include "glm_pipe_geom.hpp"
#include "glm_dsa_mixer_fixture.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using maya::core::GlmStateLayout;
using maya::core::GlmStateMode;
using maya::core::Glm5Geometry;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0, r = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += (double) (a[i] - b[i]) * (a[i] - b[i]);
        r += (double) b[i] * b[i];
    }
    return std::sqrt(d / std::max(r, 1e-30));
}

void print_row(const char* tag, const std::vector<float>& v) {
    std::printf("    %-12s", tag);
    const size_t k = std::min<size_t>(6, v.size());
    for (size_t i = 0; i < k; ++i) std::printf(" % .6f", v[i]);
    std::printf("\n");
}

// ---- the two embed writes, in the first carried cache's own coordinate system
struct Spill {
    int64_t node = 0;       // arena floats: the residual pair (2 * hc * n_embd)
    int64_t cache0 = 0;     // arena float offset of the first carried cache
    int64_t lat_pp = 0;     // floats a latent record
    int64_t wide_end = 0;   // 4 * n_embd: embed_streams' index bound
    int64_t hc_end = 0;     // hc * n_embd: res_embed's
    int64_t hit = 0;        // floats of the wide write that fall on the cache
    int rows = 0;           // whole cache rows it covers
    int64_t partial = 0;    // floats of the row it clips, if any
};

Spill spill_of(const Glm5Geometry& g, const GlmStateLayout& L) {
    Spill s;
    const int E = g.n_embd;
    s.node = (int64_t) 2 * g.hc * E;
    const std::vector<int> ls = L.dsa_layers();
    s.cache0 = ls.empty() ? -1 : L.dsa_lat[(size_t) ls.front()];
    s.lat_pp = L.lat_pp;
    s.wide_end = (int64_t) 4 * E;
    s.hc_end = (int64_t) g.hc * E;
    s.hit = s.cache0 >= 0 ? std::max<int64_t>(0, s.wide_end - s.cache0) : 0;
    if (s.lat_pp > 0) {
        s.rows = (int) (s.hit / s.lat_pp);
        s.partial = s.hit % s.lat_pp;
    }
    return s;
}

// ---- the CPU backend of glm_dsa_spec_rollback_test.cpp (the twins; host float memory)
struct CpuBe {
    std::vector<std::unique_ptr<uint8_t[]>> mem;
    void* alloc(size_t n) {
        mem.emplace_back(new uint8_t[std::max<size_t>(n, 64)]());
        return mem.back().get();
    }
    void put(void* d, const void* h, size_t n) { std::memcpy(d, h, n); }
    void get(void* h, const void* s, size_t n) { std::memcpy(h, s, n); }
    void sync() {}
    bool gemv(const float* W, const float* x, float* y, int in, int out, float alpha) {
        for (int o = 0; o < out; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < in; ++i) acc += W[(size_t) o * in + i] * x[i];
            y[o] = alpha * acc;
        }
        return true;
    }
    bool prep(const glmd::DsaPrep& a) { glmd::twin::dsa_prep(a); return true; }
    bool rope_q(const glmd::DsaRopeQ& a) { glmd::twin::dsa_rope_q(a); return true; }
    bool score(const glmd::IdxScore& a) { glmd::twin::idx_score(a); return true; }
    bool topk(const float* s, int ld, int n_kv, const int* pos, int top_k, int* sel) {
        glmd::twin::topk(s, ld, n_kv, 1, pos, top_k, sel);
        return true;
    }
    bool mla2(const glmd::Mla2& a) { glmd::twin::mla2(a); return true; }
};

typedef mixfx::Harness<CpuBe> Ht;

struct View {
    bool full = false;
    std::vector<float> out;
    std::vector<int> cells;   // a full layer's selection: the cells its attention reads
};

// one position through the whole stack, the hidden chained (as a residual part pipes its rows): x(il, p) is the
// previous layer's output at p, the first layer's is the preset input row
std::vector<View> chain(mixfx::Model& mm, Ht& h, const std::vector<float>& X0, int p, std::string& err) {
    const int NL = (int) mm.L.size(), E = mm.d.n_embd;
    std::vector<View> r((size_t) NL);
    std::vector<float> inx(X0.begin() + ((size_t) p * NL) * E, X0.begin() + ((size_t) p * NL + 1) * E);
    for (int il = 0; il < NL; ++il) {
        float* row = &mm.X[((size_t) p * NL + il) * E];
        std::memcpy(row, inx.data(), (size_t) E * sizeof(float));
        r[il].full = mm.L[(size_t) il].full;
        std::string e;
        if (!h.step(il, p, r[il].out, e)) {
            err = e;
            return r;
        }
        if (r[il].full && !h.dense) r[il].cells = h.cells_h;
        inx = r[il].out;
    }
    return r;
}

// the embedding kernel's write, bit faithful: for the cache's float index j in [0, hit) the float written is
// emb[(cache0 + j) % E], and its FOUR bytes land on the FP16 record bytes (two 16-bit cells a float)
void apply_spill(CpuBe& be, void* lat, const std::vector<float>& emb, int64_t cache0) {
    const int64_t E = (int64_t) emb.size();
    for (int64_t f = cache0; f < (int64_t) 4 * emb.size(); ++f) {
        const float v = emb[(size_t) (f % E)];
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof bits);
        be.put((uint8_t*) lat + (size_t) (f - cache0) * sizeof bits, &bits, sizeof bits);
    }
}

// a deterministic head over the final hidden row: the "sample" stage read through an arbitrary linear map
int head_pick(const std::vector<float>& h, int v) {
    int best = 0;
    float bval = -1e30f;
    for (int k = 0; k < v; ++k) {
        double acc = 0.0;
        for (size_t j = 0; j < h.size(); ++j) acc += (double) h[j] * std::sin((double) (k + 1) * (double) (j + 1) * 0.031);
        if ((float) acc > bval) {
            bval = (float) acc;
            best = k;
        }
    }
    return best;
}

}  // namespace

int main() {
    std::string err;
    // ===================================================================== [1] the arena, in integers
    std::printf("[1] GLM-5.3 744B DSA arena: residual pair, first cache, lat_pp, the 4E write's row set\n");
    const Glm5Geometry g = glm53(false);
    bool recr = false;
    for (int il = 0; il < g.n_layers; ++il) recr = recr || g.is_recr(il);
    check(!recr, "no recurrent layer on glm-dsa: no KDA state stage exists to diverge in the window");

    const int64_t ctx = (int64_t) g.kv_lora * g.qk_rope;
    GlmStateLayout L0, LN, Lm, L8;
    const int l1 = g.n_layers / 4;                       // a head part
    const int lN = g.n_layers - g.n_layers / 4;          // the tail part, the NextN block at g.n_layers
    const bool ok0 = maya::core::glm_state_carve(g, 0, l1, -1, ctx, GlmStateMode::Fp16, (int) ctx, L0, err);
    const bool okn = maya::core::glm_state_carve(g, lN, g.n_layers, g.n_layers, ctx, GlmStateMode::Fp16, (int) ctx, LN, err);
    const bool okm = maya::core::glm_state_carve(glm53(true), 0, l1, -1, ctx, GlmStateMode::Fp16, (int) ctx, Lm, err);
    // MAYA_GLM_KV_INT8 (the live rung of the ud lane, v1.elog: "latent INT8 + k_pe FP16"): the record stride differs,
    // the offset that matters does not - the residual pair, then the first carried cache
    const bool ok8 = maya::core::glm_state_carve(g, 0, l1, -1, ctx, GlmStateMode::Int8, (int) ctx, L8, err);
    check(ok0 && okn && okm && ok8,
          "four arenas carve (plain part, part + NextN block, the hc=4 model, the lane's INT8 mode)");

    const Spill s0 = spill_of(g, L0), sn = spill_of(g, LN), sm = spill_of(glm53(true), Lm);
    const int64_t E = g.n_embd, lp = s0.lat_pp;
    std::printf("    residual %lld | first cache %lld | lat_pp %lld | 4E write [0,%lld) | hc*E end %lld\n",
                (long long) s0.node, (long long) s0.cache0, (long long) lp, (long long) s0.wide_end, (long long) s0.hc_end);
    std::printf("    part [0,%d): the write covers %d cache rows from row 0 (last one %d), %lld clipped floats, of layer %d\n",
                l1, s0.rows, s0.rows - 1, (long long) s0.partial, L0.dsa_layers().front());
    std::printf("    tail part [%d,%d) + NextN[%d]: %d rows from row 0 of the NextN cache, whose record starts at %lld\n",
                lN, g.n_layers, g.n_layers, sn.rows, (long long) sn.cache0);
    check((int64_t) L0.residual_floats == 2LL * g.hc * E, "residual_floats == 2 * hc * n_embd (the hc 1 arena)");
    check(s0.cache0 == s0.node, "the first carried cache begins exactly where the residual pair ends");
    check(lp == g.kv_lora / 2, "lat_pp == kv_lora / 2 floats: one FP16 latent record is kv_lora bytes");
    check(s0.rows == (int) (2 * E / lp) && s0.partial == 0 && s0.hit == 2 * E,
          std::to_string(s0.rows) + " whole FP16 rows (2E / lat_pp): the 2E floats the wide write sends past the "
                                     "residual pair land on them");
    const Spill s8 = spill_of(g, L8);
    check(s8.cache0 == s8.node && s8.hit == 2 * E,
          "INT8 (the live rung): the same offset, the same 2E floats; its "+ std::to_string(s8.rows) +
              "-row record stride shrinks the row COUNT, not the overlap");
    check(s8.rows > 0 && (int64_t) s8.rows * L8.lat_pp + s8.partial == 2 * E,
          "both modes: wide write past the pair = whole rows x lat_pp + a partial row (byte-exact, nothing lost)");
    check(LN.dsa_layers().front() == g.n_layers && sn.cache0 == sn.node && sn.rows == s0.rows,
          "on the part holding the NextN block, that block's cache is the first one the wide write meets");
    check((int64_t) Lm.residual_floats == 2LL * glm53(true).hc * E && sm.rows == 0 && s0.wide_end <= 2LL * glm53(true).hc * E,
          "mHC hc=4: the 8E residual pair swallows the whole 4E write; zero cache rows - the mHC reading is right there");
    check(s0.hc_end * 2 == s0.node && s0.cache0 - s0.hc_end == E && s0.hc_end < s0.cache0,
          "res_embed writes hc * E floats, all inside the residual pair (it never reaches the cache)");

    // ===================================================================== [2] the stage matrix on the twins
    std::printf("[2] CPU twins: chained stack without / with the spill at the first pipelined position\n");
    mixfx::MixerDims dm = mixfx::small_dims(0);
    dm.max_ctx = (int64_t) dm.top_k * dm.top_k * dm.n_head * dm.n_head;   // the preset clamp, plenty for T
    const std::vector<bool> pat = {true, false, false, true, false};      // a head full layer, as GLM-5.3
    const int T = (int) dm.top_k * (int) dm.n_head, cut = (int) dm.top_k + 2;
    const int NL = (int) pat.size();
    const int Es = dm.n_embd;
    mixfx::Model mA = mixfx::make_model(dm, pat, T, 5641);   // the spilled chain
    mixfx::Model mB = mA;                                    // the token-path chain (same weights, inputs, caches)
    const std::vector<float> X0 = mA.X;
    CpuBe beA, beB;
    Ht hA(beA, mA, mixfx::Mut::None, false, 5459), hB(beB, mB, mixfx::Mut::None, false, 5461);
    const int64_t lat_b = (int64_t) dm.kv_lora * 2;        // one FP16 record: kv_lora bytes
    const int64_t extra = (int64_t) 4 * Es - (int64_t) 2 * Es;

    // the token path, positions [0, cut): above this the two chains are compared
    std::vector<std::vector<View>> histA, histB;
    for (int p = 0; p < cut; ++p) {
        histA.push_back(chain(mA, hA, X0, p, err));
        histB.push_back(chain(mB, hB, X0, p, err));
    }
    bool below_equal = true, sel_below_equal = true;
    for (int p = 0; p < cut; ++p) {
        for (int il = 0; il < NL; ++il) {
            below_equal = below_equal && same(histA[p][il].out, histB[p][il].out);
            if (histA[p][il].full) sel_below_equal = sel_below_equal && histA[p][il].cells == histB[p][il].cells;
        }
    }
    check(err.empty() && below_equal, "below the spill, every layer's hidden row at every position is bit-identical");
    check(sel_below_equal, "... and every selection (the route the attention reads) is identical");

    // the bit-faithful spill: the wide write at the arena's first pipelined token
    const std::vector<uint8_t> lat_before = [&] {
        std::vector<uint8_t> v((size_t) lat_b * (size_t) T);
        beA.get(v.data(), hA.cache[0].lat, v.size());
        return v;
    }();
    std::vector<float> emb((size_t) Es);
    for (int j = 0; j < Es; ++j) emb[(size_t) j] = 0.021f * std::sin(j * 1.7f) + 0.008f * std::cos(j * 0.31f);
    const int64_t cache0 = 2LL * Es;                       // the arena's residual pair for the hc 1 model
    apply_spill(beA, hA.cache[0].lat, emb, cache0);

    const int rows = (int) (extra / (int64_t) (dm.kv_lora / 2));
    std::printf("    SMALL geometry: n_embd %d, lat_pp %lld floats, the 4E write covers %d layer-0 rows\n", Es,
                (long long) (dm.kv_lora / 2), rows);

    // the pipelined window from here: both chains, every position
    std::vector<std::vector<View>> winA, winB;
    for (int p = cut; p < T; ++p) {
        winA.push_back(chain(mA, hA, X0, p, err));
        winB.push_back(chain(mB, hB, X0, p, err));
    }
    bool splash = false;
    for (const auto& v : winA) for (const auto& x : v) splash = splash || x.cells.size() > 0;
    (void) splash;

    // layer 0 (the root): the outcome must be exactly "some selected, unrewritten spilled cell was read"
    int n_above = T - cut, hit = 0, agree = 0, sel0_equal = 0;
    for (int p = cut; p < T; ++p) {
        const int i = p - cut;
        bool want = false;
        for (int c : winA[i][0].cells) if (c < rows && c != p) want = true;   // row p was rewritten by its own prep
        const bool got = !same(winA[i][0].out, winB[i][0].out);
        if (want == got) ++agree;
        if (want) ++hit;
        sel0_equal += (winA[i][0].cells == winB[i][0].cells);
    }
    check(err.empty(), "the pipelined positions run (no error)");
    check(sel0_equal == n_above, "layer 0's selection is unaltered at every position: the index keys are untouched");
    check(agree == n_above && hit > 0,
          "layer 0 diverges exactly where a spilled row is selected: " + std::to_string(hit) + " of " +
              std::to_string(n_above) + " positions (not at the head, not in the selection, not below the write)");

    const std::vector<uint8_t> lat_after = [&] {
        std::vector<uint8_t> v((size_t) lat_b * (size_t) T);
        beA.get(v.data(), hA.cache[0].lat, v.size());
        return v;
    }();
    int changed_rows = 0;
    for (int r = 0; r < rows; ++r) {
        bool ch = false;
        for (int64_t j = 0; j < dm.kv_lora / 2; ++j)
            for (int64_t b = 0; b < (int64_t) sizeof(float); ++b)
                ch = ch || lat_before[(size_t) (r * lat_b + j * (int64_t) sizeof(float) + b)] !=
                               lat_after[(size_t) (r * lat_b + j * (int64_t) sizeof(float) + b)];
        if (ch) ++changed_rows;
    }
    check(changed_rows == rows, "the spill changes every one the layout_ check names: " + std::to_string(changed_rows) +
                                     " layer-0 record rows (" + std::to_string(rows) + " written)");

    // the stage matrix, layer by layer: differing positions [0, n_above) and the worst relative L2
    std::printf("    %-7s %-22s %s\n", "layer", "positions differed", "max rel L2 over them");
    int last_diff = 0;
    for (int il = 0; il < NL; ++il) {
        int d = 0;
        double worst = 0.0;
        for (int i = 0; i < n_above; ++i) {
            if (!same(winA[i][il].out, winB[i][il].out)) {
                ++d;
                worst = std::max(worst, rel_l2(winA[i][il].out, winB[i][il].out));
            }
        }
        std::printf("    %-7d %3d / %-3d            %.3e\n", il, d, n_above, worst);
        if (il == NL - 1) last_diff = d;
    }
    check(last_diff > 0, "the spilled chain's final hidden differs from the token path's: the head input stage itself is "
                         "fed differently (and the sample follows it)");

    // the T = 2 tie-break rows: the two first pipelined positions, root mixer and the final hidden, side by side
    int sample_flips = 0;
    for (int i = 0; i < n_above && i < 2; ++i) {
        std::printf("  T=2 window at %d / %d (the spill fired at %d)\n", cut + i, cut + i + 1, cut);
        print_row("layer0 pid ", winB[i][0].out);
        print_row("layer0 spl ", winA[i][0].out);
        print_row("hidden   pid", winB[i][NL - 1].out);
        print_row("hidden   spl", winA[i][NL - 1].out);
        const int pb = head_pick(winB[i][NL - 1].out, Es), pa = head_pick(winA[i][NL - 1].out, Es);
        std::printf("    sample: token path picks %d, pipelined picks %d\n", pb, pa);
        if (pa != pb) ++sample_flips;
        // where the spilled rows were never read the two chains are identical through every layer: same pick
        bool want = false;
        for (int c : winA[i][0].cells) if (c < rows && c != cut + i) want = true;
        check(want || pa == pb, "sample stage unchanged where no spilled row is read (the spill's reach is the cache)");
    }
    std::printf("    sample stage flipped at %d of the shown positions (the head input moved)\n", sample_flips);

    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
