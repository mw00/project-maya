// Project Maya - qwen4moe
//
// test_qsa.cpp - the QSA indexer kernels (docs/maya-core/GPU_DESIGN.md 4.8.3 to 4.8.6; row G8 of section 8):
//   - every KV type: the raw keys of the unfinished pool (the state) and the pooled keys (the pages), the scores and
//     the picks bit for bit against the CPU twins (q4c_attn.h: the keys rounded by q4::fp32_to_fp16 and
//     q4::quantize_row(T_Q8_0)), steps of 1 to 64 inputs; the scores P(1e-6) against a double evaluation over the
//     same rounded keys;
//   - planted ties (two key directions, so most scores tie at the cut): the picks by ascending pool index, B;
//   - one step of T inputs = T steps of one (pools, state); a restore inside a pool = a fresh run (B);
//   - F32 KV against the reference on q4tiny-sparse, every step of 600 inputs across steps and after a restore
//     inside a pool: indexer_q, indexer_pool_k_new, indexer_k U(4), indexer_score P(1e-6) from the dumped inputs,
//     the selection S (a pick that differs only where the reference's k-th and (k+1)-th scores are within 1e-5
//     relative). U of a value after RoPE is measured in ulps of its rotated pair's magnitude (q4t::ulps_rot,
//     GPU_DESIGN 4.0): the rotation can cancel. A missing tiny model fails it unless Q4_TINY_OPTIONAL=1 (run from
//     the repository root or set Q4_TINY_DIR).
// One source for every backend (the emulation at widths 16, 32, 64; CUDA / HIP; SYCL through
// tests/maya-core/sycl/test_qsa_sycl.cpp).

#include "gpu/q4k_qsa.h"  // q4_gpu.h first

#if defined(Q4_GPU_SYCL)
#    if !defined(Q4T_LINKED_LAUNCHERS)
#        include "../../../maya-core/sycl/q4s_attn.cpp"
#        include "../../../maya-core/sycl/q4s_qsa.cpp"
#    else
#        include "gpu/q4k_attn.h"
#    endif
#elif defined(Q4_TEST_METAL)  // tests/maya-core/metal/test_qsa_metal.cpp: the Metal launchers
#    include "metal/q4t_metal.h"
#elif !defined(Q4T_LINKED_LAUNCHERS)
#    include "../../../maya-core/gpu/q4g_attn.cu"
#    include "../../../maya-core/gpu/q4g_qsa.cu"
#endif

#include "q4t_attn.h"

#include <cmath>
#include <string>
#include <vector>

namespace {

const char * kv_name(uint32_t kt) {
    return kt == q4a_kv_f16 ? "F16" : kt == q4a_kv_q8_0 ? "Q8_0" : "F32";
}

void select_only(q4t::attn_env & e, int T) {
#if defined(Q4_GPU_SYCL)
    q4s_qsa_select(q4t::queue(), e.sel_args(true, T), e.d.n_ctx / e.d.kp);
#else
    q4g_qsa_select((q4g_stream_t) 0, e.sel_args(true, T), e.d.n_ctx / e.d.kp);
#endif
    q4t::dev_sync();
}

// the device scores of a step of T <= 32 tokens against a double evaluation over the env's (host) keys and queries:
// the worst |s - ref| / sum_h sum_i |q k|*wgt
double score_vs_double(q4t::attn_env & e, int T) {
    const std::vector<float> sc = e.score.down();
    const q4a_qsa_sel        a  = e.sel_args(false, T);
    const q4_step &          st = e.step();
    double                   worst = 0.0;
    for (int t = 0; t < T; ++t) {
        const int nv = q4a_pools_visible(st.n_pools, st.n0 + t, e.d.kp);
        for (int p = 0; p < nv; ++p) {
            const std::vector<float> k = q4c::kv_row(e.d.kt, q4a_pool_key(a.kv, 0, p, e.d.kp, e.d.idim), e.d.idim);
            double                   s = 0, ad = 0;
            for (int h = 0; h < e.d.ih; ++h) {
                const float * q = e.iq_out.h.data() + ((size_t) t * e.d.ih + h) * e.d.idim;
                double        dd = 0;
                for (int i = 0; i < e.d.idim; ++i) {
                    dd += (double) q[i] * k[(size_t) i], ad += std::fabs((double) q[i] * k[(size_t) i]) * a.wgt;
                }
                s += std::max(dd, 0.0) * a.wgt;
            }
            worst = std::max(worst, std::fabs(sc[(size_t) t * e.ld_score + p] - s) / std::max(ad, 1e-30));
        }
    }
    return worst;
}

Q4T_CASE(qsa_steps) {
    for (uint32_t kt : { q4a_kv_f32, q4a_kv_f16, q4a_kv_q8_0 }) {
        q4t::attn_dims d;
        d.kt = kt, d.top_k = 16, d.n_ctx = 640;
        q4t::attn_env e(d);
        q4t::rng      r(41 + kt);
        q4t::random_weights(e, r);
        const int   sizes[] = { 1, 2, 3, 5, 32, 31, 1, 1, 1, 9, 30, 32, 4, 8, 17 };
        size_t      bad = 0;
        double      worst = 0;
        std::string where;
        const int n_max = kt == q4a_kv_f32 ? q4t::emu_or(600, 96) : q4t::emu_or(300, 64);
        for (int i = 0; e.n0 < n_max; ++i) {
            const int T = std::min(sizes[i % 15], n_max - e.n0);
            const std::vector<int32_t> pos = q4t::random_step(e, r, T);
            bad += q4t::run_step(e, T, q4a_attn_ta, pos, &where);
            worst = std::max(worst, score_vs_double(e, T));
        }
        const std::string n = kv_name(kt);
        Q4T_CHECK(bad == 0, "%s: %zu values differ from the twins, first: %s", n.c_str(), bad, where.c_str());
        q4t::record("qsa " + n + ": raw keys (state), pooled keys, scores, picks vs twins", "B", (double) bad, 0,
                    bad == 0);
        q4t::record("qsa " + n + ": scores vs double over the stored keys", "P", worst, 1e-6, worst <= 1e-6);
    }
}

// two key directions: most pools score the same, so the cut falls inside a run of exact ties
Q4T_CASE(qsa_ties) {
    for (uint32_t kt : { q4a_kv_f32, q4a_kv_f16, q4a_kv_q8_0 }) {
        q4t::attn_dims d;
        d.kt = kt, d.top_k = 12, d.n_rot = 0, d.n_ctx = 1024;
        q4t::attn_env e(d);
        q4t::rng      r(5);
        q4t::random_weights(e, r);
        std::vector<float> A((size_t) d.idim), Bv((size_t) d.idim);
        for (int i = 0; i < d.idim; ++i) {
            A[(size_t) i] = r.normal(), Bv[(size_t) i] = r.normal();
        }
        size_t      bad = 0, tied = 0;
        std::string where;
        while (e.n0 < q4t::emu_or(384, 96)) {
            const int                  T   = 32;
            const std::vector<int32_t> pos = q4t::random_step(e, r, T);
            for (int t = 0; t < T; ++t) {
                const int pool = (e.n0 + t) / d.kp;
                std::copy((pool % 5 == 0 ? A : Bv).begin(), (pool % 5 == 0 ? A : Bv).end(),
                          e.kraw.h.begin() + (size_t) t * d.idim);
            }
            bad += q4t::run_step(e, T, q4a_attn_ta, pos, &where);
            const std::vector<float> sc = e.score.down();
            for (int t = 0; t < T; ++t) {  // count tokens whose cut is inside a tie
                std::vector<float> s(sc.begin() + (size_t) t * e.ld_score,
                                     sc.begin() + (size_t) t * e.ld_score + q4a_pools_visible(e.step().n_pools,
                                                                                              e.step().n0 + t, d.kp));
                const int k = q4a_qsa_n_top(e.step().n_pools, d.top_k, d.kp);
                if ((int) s.size() > k) {
                    std::sort(s.begin(), s.end(), std::greater<float>());
                    tied += s[(size_t) k - 1] == s[(size_t) k] ? 1 : 0;
                }
            }
        }
        Q4T_CHECK(bad == 0 && tied > (size_t) q4t::emu_or(50, 10), "%s: %zu differ (%s), %zu tied cuts", kv_name(kt), bad, where.c_str(), tied);
        q4t::record(std::string("qsa planted ties, ") + kv_name(kt) + ": picks by ascending pool (" +
                        std::to_string(tied) + " tied cuts)",
                    "B", (double) bad, 0, bad == 0);
    }
}

// one step of 37 inputs = 37 steps of one; a restore inside a pool = a fresh run
Q4T_CASE(qsa_steps_and_restore) {
    for (uint32_t kt : { q4a_kv_f32, q4a_kv_f16, q4a_kv_q8_0 }) {
        q4t::attn_dims d;
        d.kt = kt, d.top_k = 16, d.n_ctx = 256;
        auto feed = [&](q4t::attn_env & e, q4t::rng & r, int T, int pieces) {
            std::vector<float> kraw((size_t) T * d.idim);
            for (auto & x : kraw) {
                x = r.normal();
            }
            for (int i = 0; i < pieces; ++i) {
                const int                  n   = T / pieces;
                const std::vector<int32_t> pos = q4t::random_step(e, r, n);
                std::copy(kraw.begin() + (size_t) i * n * d.idim, kraw.begin() + (size_t) (i + 1) * n * d.idim,
                          e.kraw.h.begin());
                std::string  where;
                const size_t bad = q4t::run_step(e, n, q4a_attn_ta, pos, &where);
                Q4T_CHECK(bad == 0, "%s: %zu differ: %s", kv_name(kt), bad, where.c_str());
            }
        };
        auto pooled = [&](q4t::attn_env & e) {  // the pooled keys and the state
            std::vector<uint8_t> p = e.pages.down(), s = e.state.down(), r;
            const q4a_kv         kv = e.kv(false);
            for (int k = 0; k < e.n0 / d.kp; ++k) {
                const uint8_t * row = q4a_pool_key(kv, 0, k, d.kp, d.idim) - e.pages.h.data() + p.data();
                r.insert(r.end(), row, row + q4a_kv_row_bytes(kt, d.idim));
            }
            // the live raw keys of the unfinished pool (the rows past n0 % kp are stale and never read)
            r.insert(r.end(), s.begin(), s.begin() + (size_t) (e.n0 % d.kp) * q4a_kv_row_bytes(kt, d.idim));
            return r;
        };
        q4t::attn_env one(d), many(d), fresh(d), rest(d);
        q4t::rng      r1(9), r2(9), r3(9), r4(9);
        q4t::random_weights(one, r1), q4t::random_weights(many, r2);
        feed(one, r1, 37, 1), feed(many, r2, 37, 37);
        Q4T_CHECK(pooled(one) == pooled(many), "%s: one step of 37 != 37 steps of one", kv_name(kt));
        // restore at 38 inputs (inside pool 9), 20 other inputs, back to 38, then the same 30 as the fresh run
        q4t::random_weights(fresh, r3), q4t::random_weights(rest, r4);
        feed(fresh, r3, 38, 2), feed(rest, r4, 38, 2);
        rest.state_copy(0, 1);
        q4t::rng rx(77);
        feed(rest, rx, 20, 4);
        rest.state_copy(1, 0);
        rest.n0 = 38;
        q4t::rng ra(78), rb(78);
        feed(fresh, ra, 30, 3), feed(rest, rb, 30, 3);
        Q4T_CHECK(pooled(fresh) == pooled(rest), "%s: restore inside a pool != fresh (pooled keys, state)", kv_name(kt));
        Q4T_CHECK(q4t::diff_count(fresh.out.down(), rest.out.down(), fresh.out.h.size()) == 0,
                  "%s: restore != fresh (attention)", kv_name(kt));
    }
    q4t::record("qsa one step = steps of one; restore inside a pool = fresh, every KV type", "B", 0, 0,
                q4t::failures() == 0);
}

// multi-turn snap_prev: when st.n0 % kp != 0 and c_prev0 < st.n0, leading pool cells [c_prev0, st.n0) must be preserved
Q4T_CASE(qsa_snap_prev_multiturn) {
    const int cases[][2] = { { 2, 2 }, { 1, 2 }, { 5, 3 }, { 6, 5 } };
    for (uint32_t kt : { q4a_kv_f32, q4a_kv_f16, q4a_kv_q8_0 }) {
        for (const auto & cs : cases) {
            const int n0 = cs[0], T = cs[1];
            q4t::attn_dims d;
            d.kt = kt, d.top_k = 16, d.n_ctx = 256;
            const uint64_t rbytes = q4a_kv_row_bytes(kt, d.idim);
            const size_t   live   = (size_t) ((n0 + T - 1) % d.kp) * (size_t) rbytes;

            q4t::attn_env ref(d), got(d);
            q4t::rng      r1(313 + kt * 17 + n0 * 7 + T), r2(313 + kt * 17 + n0 * 7 + T);
            q4t::random_weights(ref, r1), q4t::random_weights(got, r2);

            // Turn 1: n0 tokens (st.n0 % kp != 0)
            const std::vector<int32_t> pos1_r = q4t::random_step(ref, r1, n0);
            const std::vector<int32_t> pos1_g = q4t::random_step(got, r2, n0);
            ref.kraw.up();
            ref.begin_step(n0, pos1_r, nullptr, nullptr);
            ref.run_device(n0, q4a_attn_ta);
            ref.n0 += n0;
            got.kraw.up();
            got.begin_step(n0, pos1_g, nullptr, nullptr);
            got.run_device(n0, q4a_attn_ta);
            got.n0 += n0;

            // Turn 2: ref runs T-1 tokens; got runs T tokens with zero-initialized snap_prev
            const std::vector<int32_t> pos2_g = q4t::random_step(got, r2, T);
            std::vector<int32_t>       pos2_r(pos2_g.begin(), pos2_g.begin() + (size_t) (T - 1) * 3);
            std::copy(got.kraw.h.begin(), got.kraw.h.begin() + (size_t) (T - 1) * d.idim, ref.kraw.h.begin());
            ref.kraw.up();
            ref.begin_step(T - 1, pos2_r, nullptr, nullptr);
            ref.run_device(T - 1, q4a_attn_ta);
            ref.n0 += T - 1;

            got.kraw.up();
            got.begin_step(T, pos2_g, nullptr, nullptr);
            q4t::mirror<uint8_t> snap;
            snap.alloc((size_t) got.slot_bytes);
            std::fill(snap.h.begin(), snap.h.end(), 0);
            snap.up();
            q4a_qsa_pool pa = got.pool_args(true, T);
            pa.st.snap_prev = snap.ptr(true);
#if defined(Q4_GPU_SYCL)
            q4s_qsa_pool(q4t::queue(), pa, got.lay.pools_cap);
#else
            q4g_qsa_pool((q4g_stream_t) 0, pa, got.lay.pools_cap);
#endif
            q4t::dev_sync();

            const std::vector<uint8_t> ref_st  = ref.state.down();
            const std::vector<uint8_t> got_sp  = snap.down();
            size_t                     mism    = 0;
            for (size_t i = 0; i < live; ++i) {
                if (got_sp[i] != ref_st[i]) {
                    ++mism;
                }
            }
            Q4T_CHECK(mism == 0, "%s n0=%d T=%d: snap_prev differs on %zu/%zu live bytes", kv_name(kt), n0, T, mism,
                      live);
        }
    }
    q4t::record("qsa multi-turn snap_prev preserves leading pool cells, every KV type", "B", 0, 0,
                q4t::failures() == 0);
}

#if defined(Q4T_HAVE_REF)

std::vector<int32_t> ref_pools(const q4t::dump_tensor & sel, int t, int rank, int kp) {
    const int64_t        nc  = sel.ne[0];
    const int            lim = rank + 1 - (rank + 1) % kp;
    std::vector<int32_t> p;
    for (int c = 0; c < lim; c += kp) {
        if (sel.data[(size_t) t * nc + c] == 0.0f) {
            p.push_back(c / kp);
        }
    }
    return p;
}

Q4T_CASE(qsa_ref_sparse) {
    double wiq = 0, wnew = 0, wk = 0, wsc = 0;
    int    n_tok = 0, n_cut = 0, n_flag = 0, n_bad = 0, n_steps = 0;
    int    save_after = 0, restore_after = 0;
    const std::vector<int> steps = q4t::ref_steps(save_after, restore_after);
    const bool ran = q4t::ref_drive("sparse", steps, save_after, restore_after, [&](q4t::ref_step & s) {
        q4t::attn_env & e = *s.e;
        const int       T = s.T, n = e.d.idim, kp = e.d.kp;
        e.run_device(T, q4a_attn_ta);
        const q4t::dump_tensor & IQ = s.cap->at("indexer_q", s.il), &IK = s.cap->at("indexer_k", s.il);
        const q4t::dump_tensor * NK = s.cap->find("indexer_pool_k_new", s.il);
        const std::vector<float> iq = e.iq_out.down();
        wiq = std::max(wiq, q4t::ulps_rot(iq.data(), IQ.data.data(), IQ.data.size(), n, e.d.n_rot));
        e.pages.h                   = e.pages.down();
        const q4a_kv    kv          = e.kv(false);
        const q4_step & st          = e.step();
        for (int p = 0; p < st.n_pools; ++p) {
            const std::vector<float> k = q4c::kv_row(e.d.kt, q4a_pool_key(kv, 0, p, kp, n), n);
            if (p >= st.pool0 && NK) {
                wnew = std::max(wnew, q4t::ulps_rot(k.data(), NK->data.data() + (size_t) (p - st.pool0) * n, (size_t) n, n, e.d.n_rot));
            }
            wk = std::max(wk, q4t::ulps_rot(k.data(), IK.data.data() + (size_t) p * n, (size_t) n, n, e.d.n_rot));
            q4c::kv_put(e.d.kt, IK.data.data() + (size_t) p * n, q4a_pool_key(kv, 0, p, kp, n), n);  // re-seat
        }
        e.pages.up();
        e.iq_out.h.assign(IQ.data.begin(), IQ.data.end()), e.iq_out.up();
        select_only(e, T);
        const q4t::dump_tensor & SC = s.cap->at("indexer_score", s.il), &SEL = s.cap->at("indexer_sel", s.il);
        const std::vector<float>   sc = e.score.down();
        const std::vector<int32_t> pk = e.pools.down(), ns = e.n_sel.down();
        const int                  pad = (int) SC.ne[0];
        for (int t = 0; t < T; ++t) {
            const int nv = q4a_pools_visible(st.n_pools, st.n0 + t, kp);
            for (int p = 0; p < nv; ++p) {  // P(1e-6) over sum_h sum_i |q k|*wgt with the reference's inputs
                double ad = 0;
                for (int h = 0; h < e.d.ih; ++h) {
                    for (int i = 0; i < n; ++i) {
                        ad += std::fabs((double) IQ.data[((size_t) t * e.d.ih + h) * n + i] *
                                        IK.data[(size_t) p * n + i]) * (1.0 / std::sqrt((double) n));
                    }
                }
                wsc = std::max(wsc, std::fabs((double) sc[(size_t) t * e.ld_score + p] -
                                              SC.data[(size_t) t * pad + p]) / std::max(ad, 1e-30));
            }
            const std::vector<int32_t> rp   = ref_pools(SEL, t, st.n0 + t, kp);
            const bool                 same = ns[(size_t) t] == (int) rp.size() &&
                              std::equal(rp.begin(), rp.end(), pk.begin() + (size_t) t * e.ld_pools);
            const int k = q4a_qsa_n_top(st.n_pools, e.d.top_k, kp);
            ++n_tok;
            if (nv > k) {
                ++n_cut;
            }
            if (!same) {
                std::vector<float> r(SC.data.begin() + (size_t) t * pad, SC.data.begin() + (size_t) t * pad + nv);
                std::sort(r.begin(), r.end(), std::greater<float>());
                const bool near = nv > k && r[(size_t) k - 1] - r[(size_t) k] <= 1e-5 * std::fabs(r[(size_t) k - 1]);
                (near ? n_flag : n_bad) += 1;
            }
        }
        ++n_steps;
    });
    if (!ran) {
        return;
    }
    q4t::note("  %d layer steps, %d tokens (%d with a cut), %d flagged near-ties, %d other selections\n", n_steps,
              n_tok, n_cut, n_flag, n_bad);
    q4t::record("sparse F32 KV: indexer_q (ulps of the rotated pair)", "U", wiq, 4, wiq <= 4);
    q4t::record("sparse F32 KV: indexer_pool_k_new (rotated pair)", "U", wnew, 4, wnew <= 4);
    q4t::record("sparse F32 KV: indexer_k (ulps of the rotated pair)", "U", wk, 4, wk <= 4);
    q4t::record("sparse F32 KV: indexer_score", "P", wsc, 1e-6, wsc <= 1e-6);
    q4t::record("sparse F32 KV: selection, every step (" + std::to_string(n_cut) + " cuts)", "S", n_bad, 0,
                n_bad == 0);
    Q4T_CHECK(wiq <= 4 && wnew <= 4 && wk <= 4 && wsc <= 1e-6 && n_bad == 0 && n_cut > 0 && n_steps > 0,
              "sparse: indexer_q %.3g pool_k_new %.3g indexer_k %.3g score %.3g, %d other selections, %d layer steps",
              wiq, wnew, wk, wsc, n_bad, n_steps);
}

#else

Q4T_CASE(qsa_ref_sparse) {
    q4t::note("  (not built: no q4_ref.h on the include path; the reference cases need the CPU reference)\n");
}

#endif  // Q4T_HAVE_REF

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_qsa");
}
