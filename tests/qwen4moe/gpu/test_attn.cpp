// Project Maya - qwen4moe
//
// test_attn.cpp - the attention kernels (docs/qwen4moe/GPU_DESIGN.md 4.8.2, 4.8.7; row G8 of section 8):
//   - every KV type (F32, F16, Q8_0): steps of 1 to 64 inputs across step boundaries up to 600 inputs, QSA and
//     dense layers: q, gate, the stored K and V (the pages), the partial slots' fold and the merge, bit for bit
//     against the CPU twins (q4c_attn.h, whose KV writer is q4::quantize_row / q4::fp32_to_fp16); the output N(2e-6)
//     against an FP32 evaluation (double softmax) over the same rounded cache, whose dense cells are every cell of
//     the sequence the reference's position rule lets through (q4_ref.cpp dense mask), not the kernel's 0 .. rank;
//   - a dense layer's position mask with M-RoPE positions: masked cells inside 0 .. rank (a fully masked chunk, a
//     partly masked one, an image of one t in raster y, x cut across steps, cells masked through y and through x);
//   - the fold and merge B for 1, 33, 64, 65, 200 and 2048 chunks (a dense layer of up to 131072 cells);
//   - a step cut into sub-batches of 32, 7 and 1 tokens gives the same bits; an ns_max below a token's NS is refused;
//   - F32 KV against the reference on q4tiny-sparse (every step of 600 inputs, across steps, after a restore inside a
//     pool): Qcur and the stored K U(4), V and the gate B, kqv/attn_pregate and attn_gated N(2e-6), kq_soft_max U(16)
//     (rebuilt from the partials' m and l) from the dumped inputs (the reference's selection where a near-tie flags
//     it, plan section 5); U of a value after RoPE is measured in ulps of its rotated pair's magnitude
//     (q4t::ulps_rot, GPU_DESIGN 4.0): the rotation can cancel. A missing tiny model fails it unless
//     Q4_TINY_OPTIONAL=1 (run from the repository root or set Q4_TINY_DIR);
//   - with Q4T_BENCH=1 (hardware): timings at the real model's shapes.
// One source for every backend: the emulation at widths 16, 32, 64, CUDA / HIP on hardware, and SYCL through
// tests/qwen4moe/sycl/test_attn_sycl.cpp.

#include "gpu/q4k_qsa.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    include "../../../src/qwen4moe/sycl/q4s_attn.cpp"
#    include "../../../src/qwen4moe/sycl/q4s_qsa.cpp"
#elif defined(Q4_TEST_METAL)  // tests/qwen4moe/metal/test_attn_metal.cpp: the Metal launchers
#    include "metal/q4t_metal.h"
#elif !defined(Q4T_LINKED_LAUNCHERS)
#    include "../../../src/qwen4moe/gpu/q4g_attn.cu"
#    include "../../../src/qwen4moe/gpu/q4g_qsa.cu"
#endif

#include "q4t_attn.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

// The cells token t keeps, independently of the kernel's range: QSA layers the selected pools and the tail (the
// twin's list); dense layers every cell of the sequence, 0 .. n0 + T - 1, whose position (t, y, x) is not after
// the token's (q4_ref.cpp dense mask, llama_kv_cache::set_input_kq_mask with M-RoPE). The kernel scans 0 .. rank
// only (4.8.7): the two agree while the later cells of a step are after the token (text, raster images).
std::vector<int32_t> ref_cells(const q4a_attn & a, int t, int64_t * n_masked = nullptr) {
    if (a.kp > 0) {
        return q4c::attn_cells(a, t);
    }
    const q4_step &      st  = *a.seq.step;
    const int32_t *      pin = q4a_pin(a.seq) + (int64_t) t * 4;
    std::vector<int32_t> c;
    for (int j = 0; j < st.n0 + st.T; ++j) {
        const int32_t * cp = q4a_cell_pos(a.kv, st.slot, j);
        if (cp[0] > pin[0] || (cp[0] == pin[0] && (cp[1] > pin[1] || (cp[1] == pin[1] && cp[2] > pin[2])))) {
            if (n_masked && j <= st.n0 + t) {
                ++*n_masked;  // a masked cell inside the kernel's range
            }
            continue;
        }
        c.push_back(j);
    }
    return c;
}

// the device output against a double-precision softmax over the kept cells of the same (rounded) cache: the worst
// N ratio over the step's tokens and heads
double attn_vs_double(q4t::attn_env & e, int T, int64_t * n_masked = nullptr) {
    const q4a_attn a  = e.attn_args(false, T);
    const int      hd = e.d.hd, grp = e.d.nh / e.d.nkv;
    const std::vector<float> out = e.out.down();
    double worst = 0.0;
    std::vector<float> kr((size_t) hd);
    for (int t = 0; t < T; ++t) {
        const std::vector<int32_t> cells = ref_cells(a, t, n_masked);
        for (int h = 0; h < e.d.nh; ++h) {
            const float *       q = e.q.h.data() + ((size_t) t * e.d.nh + h) * hd;
            std::vector<double> sc, o((size_t) hd, 0.0);
            double              mx = -1e300, sum = 0.0;
            for (int c : cells) {
                if (c < 0) {
                    sc.push_back(0.0);
                    continue;
                }
                q4c::kv_row(e.d.kt, q4a_k_row(a.kv, 0, c, h / grp), hd, kr.data());
                double s = 0.0;
                for (int i = 0; i < hd; ++i) {
                    s += (double) q[i] * kr[i];
                }
                sc.push_back(s * (double) a.scale);
                mx = std::max(mx, sc.back());
            }
            for (size_t j = 0; j < cells.size(); ++j) {
                if (cells[j] < 0) {
                    continue;
                }
                const double w = std::exp(sc[j] - mx);
                sum += w;
                q4c::kv_row(e.d.kt, q4a_v_row(a.kv, 0, cells[j], h / grp), hd, kr.data());
                for (int i = 0; i < hd; ++i) {
                    o[i] += w * kr[i];
                }
            }
            const float * g = e.gate.h.data() + ((size_t) t * e.d.nh + h) * hd;
            double        se = 0, sr = 0, me = 0, mr = 0;
            for (int i = 0; i < hd; ++i) {
                const double r = o[i] / sum / (1.0 + std::exp(-(double) g[i]));
                const double d = (double) out[((size_t) t * e.d.nh + h) * hd + i] - r;
                se += d * d, sr += r * r, me = std::max(me, std::fabs(d)), mr = std::max(mr, std::fabs(r));
            }
            worst = std::max(worst, std::max(std::sqrt(se / std::max(sr, 1e-300)), me / (10.0 * std::max(mr, 1e-300))));
        }
    }
    return worst;
}

const char * kv_name(uint32_t kt) {
    return kt == q4a_kv_f16 ? "F16" : kt == q4a_kv_q8_0 ? "Q8_0" : "F32";
}

// steps of 1 to 64 inputs up to 600, B against the twins at every step, N against the double evaluation
void steps_case(uint32_t kt, bool qsa, int top_k, uint64_t seed, int n_max) {
    q4t::attn_dims d;
    d.kt = kt, d.qsa = qsa, d.top_k = top_k, d.n_ctx = 640;
    q4t::attn_env e(d);
    q4t::rng      r(seed);
    q4t::random_weights(e, r);
    const int sizes[] = { 1, 3, 7, 32, 33, 64, 1, 1, 5, 64, 63, 2, 17, 9, 40, 64, 1, 30, 31, 64, 50, 16 };
    size_t    bad = 0;
    double    worst = 0.0;
    std::string where;
    for (int i = 0; e.n0 < n_max; ++i) {
        const int T = std::min(sizes[i % 22], n_max - e.n0);
        const std::vector<int32_t> pos = q4t::random_step(e, r, T);
        bad += q4t::run_step(e, T, q4a_attn_ta, pos, &where);
        worst = std::max(worst, attn_vs_double(e, T));
    }
    const std::string name = std::string(kv_name(kt)) + (qsa ? " QSA top_k " + std::to_string(top_k) : " dense");
    Q4T_CHECK(bad == 0, "%s: %zu values differ from the twins, first: %s", name.c_str(), bad, where.c_str());
    q4t::record("attn steps to " + std::to_string(n_max) + " inputs, " + name + ": every output", "B", (double) bad, 0.0, bad == 0);
    q4t::record("attn output vs double softmax, " + name, "N", worst, 2e-6, worst <= 2e-6);
}

Q4T_CASE(attn_steps_f32) {
    steps_case(q4a_kv_f32, true, 8, 11, q4t::emu_or(600, 128));
    steps_case(q4a_kv_f32, true, 4096, 12, q4t::emu_or(600, 128));
    steps_case(q4a_kv_f32, false, 8, 13, q4t::emu_or(600, 128));
}

Q4T_CASE(attn_steps_f16) {
    steps_case(q4a_kv_f16, true, 8, 21, q4t::emu_or(300, 96));
    steps_case(q4a_kv_f16, true, 4096, 22, q4t::emu_or(300, 96));
    steps_case(q4a_kv_f16, false, 8, 23, q4t::emu_or(300, 96));
}

Q4T_CASE(attn_steps_q8_0) {
    steps_case(q4a_kv_q8_0, true, 8, 31, q4t::emu_or(300, 96));
    steps_case(q4a_kv_q8_0, true, 4096, 32, q4t::emu_or(300, 96));
    steps_case(q4a_kv_q8_0, false, 8, 33, q4t::emu_or(300, 96));
}

// one token after n_cells - 1 cells of a dense layer: ceil(n_cells/64) chunks in min(chunks, 64) slots
Q4T_CASE(attn_chunks) {
    for (uint32_t kt : { q4a_kv_f32, q4a_kv_f16, q4a_kv_q8_0 }) {
        for (int chunks : { 1, 33, 64, 65, 200, q4t::emu_or(2048, 0) }) {
            if (chunks == 0) {
                q4t::note("  2048 chunks: on hardware and SYCL only (the emulation is too slow)\n");
                continue;
            }
            q4t::attn_dims d;
            d.kt = kt, d.qsa = false, d.nh = 2, d.nkv = 1, d.hd = 32, d.n_rot = 8, d.T_cap = 1;
            d.n_ctx = chunks * 64;
            q4t::attn_env e(d);
            q4t::rng      r(100 + chunks);
            q4t::random_weights(e, r);
            const int n_cells = chunks * 64 - (chunks % 3 == 0 ? 0 : 17);  // a short last chunk too
            std::vector<float> row((size_t) d.hd);
            const q4a_kv kv = e.kv(false);
            for (int c = 0; c < n_cells - 1; ++c) {
                for (int i = 0; i < d.hd; ++i) {
                    row[(size_t) i] = r.normal();
                }
                q4c::kv_put(kt, row.data(), q4a_k_row(kv, 0, c, 0), d.hd);
                for (int i = 0; i < d.hd; ++i) {
                    row[(size_t) i] = r.normal();
                }
                q4c::kv_put(kt, row.data(), q4a_v_row(kv, 0, c, 0), d.hd);
                for (int j = 0; j < 3; ++j) {
                    e.cpos.h[(size_t) c * 3 + j] = c;
                }
            }
            e.pages.up();
            e.n0 = n_cells - 1;
            const std::vector<int32_t> pos = q4t::random_step(e, r, 1);
            std::string                where;
            const size_t               bad = q4t::run_step(e, 1, q4a_attn_ta, pos, &where);
            Q4T_CHECK(bad == 0, "%s, %d chunks: %zu values differ: %s", kv_name(kt), chunks, bad, where.c_str());
            const double w = attn_vs_double(e, 1);
            Q4T_CHECK(w <= 2e-6, "%s, %d chunks: N %.3g", kv_name(kt), chunks, w);
            q4t::note("  %s %4d chunks: B ok %d, N %.3g\n", kv_name(kt), chunks, bad == 0, w);
        }
    }
    q4t::record("attn fold and merge, 1 to 2048 chunks, every KV type", "B", 0.0, 0.0, q4t::failures() == 0);
}

// A dense layer's position mask (q4_ref.cpp:1468-1481) with M-RoPE positions (t, y, x) per cell: cells 0..69 at
// t = 1000 + c, after every later token (for those the first chunk is masked whole, the second in part); an image
// of 8 x 8 cells at one t in raster y, x, cut across two steps; text after it; 16 cells of one t in reverse raster
// order, one token per step, each masking the earlier ones through y or through x. B against the twins, N against
// the double evaluation, which keeps every cell of the sequence the reference's rule lets through.
void dense_pos(int c, int32_t * p) {
    if (c < 70) {
        p[0] = p[1] = p[2] = 1000 + c;
    } else if (c < 134) {
        p[0] = 0, p[1] = (c - 70) / 8, p[2] = (c - 70) % 8;
    } else if (c < 226) {
        p[0] = p[1] = p[2] = 8 + (c - 134);
    } else {
        p[0] = 200, p[1] = 3 - (c - 226) / 4, p[2] = 3 - (c - 226) % 4;
    }
}

Q4T_CASE(attn_dense_mask) {
    for (uint32_t kt : { q4a_kv_f32, q4a_kv_f16, q4a_kv_q8_0 }) {
        q4t::attn_dims d;
        d.kt = kt, d.qsa = false, d.n_ctx = 256;
        q4t::attn_env e(d);
        q4t::rng      r(41);
        q4t::random_weights(e, r);
        std::vector<int> sizes = { 1, 33, 36, 40, 24, 33, 50, 9 };
        sizes.insert(sizes.end(), 16, 1);
        size_t      bad = 0;
        double      worst = 0.0;
        int64_t     n_masked = 0;
        std::string where;
        for (int T : sizes) {
            std::vector<int32_t> pos = q4t::random_step(e, r, T);
            for (int t = 0; t < T; ++t) {
                dense_pos(e.n0 + t, pos.data() + (size_t) t * 3);
            }
            bad += q4t::run_step(e, T, q4a_attn_ta, pos, &where);
            worst = std::max(worst, attn_vs_double(e, T, &n_masked));
        }
        const std::string name = std::string("attn dense mask, M-RoPE positions, ") + kv_name(kt);
        Q4T_CHECK(bad == 0, "%s: %zu values differ from the twins, first: %s", name.c_str(), bad, where.c_str());
        Q4T_CHECK(worst <= 2e-6 && n_masked > 0, "%s: N %.3g, %lld masked cells", name.c_str(), worst,
                  (long long) n_masked);
        q4t::note("  %s: %lld masked cells inside 0 .. rank\n", kv_name(kt), (long long) n_masked);
        q4t::record(name + ": every output", "B", (double) bad, 0.0, bad == 0);
        q4t::record(name + ": output vs double softmax", "N", worst, 2e-6, worst <= 2e-6);
    }
}

// an ns_max below a token's NS (the merge would read slots q4k_attn never wrote) is refused before anything runs
Q4T_CASE(attn_args_refused) {
    for (bool qsa : { true, false }) {
        q4t::attn_dims d;
        d.qsa = qsa, d.top_k = 4096, d.n_ctx = 640;
        q4t::attn_env e(d);
        q4a_attn      a = e.attn_args(true, 1);
        a.ns_max        = q4a_attn_ns(d.n_ctx) - 1;  // both: n_kept reaches n_ctx (ld_pools*kp + kp - 1 > n_ctx)
        bool refused    = false;
        try {
#if defined(Q4_GPU_SYCL)
            q4s_attn(q4t::queue(), a);
#else
            q4g_attn((q4g_stream_t) 0, a);
#endif
        } catch (const q4::error &) {
            refused = true;
        }
        Q4T_CHECK(refused, "%s: ns_max %d below NS %d was not refused", qsa ? "QSA" : "dense", a.ns_max,
                  q4a_attn_ns(d.n_ctx));
    }
    q4t::record("attn: ns_max below the largest NS refused (QSA, dense)", "B", 0.0, 0.0, q4t::failures() == 0);
}

// the same steps with sub-batches of 32, 7 and 1 tokens: the same bits
Q4T_CASE(attn_subbatch) {
    for (uint32_t kt : { q4a_kv_f32, q4a_kv_f16, q4a_kv_q8_0 }) {
        std::vector<std::vector<float>> outs;
        for (int ta : { 32, 7, 1 }) {
            q4t::attn_dims d;
            d.kt = kt, d.top_k = 16, d.n_ctx = 256;
            q4t::attn_env e(d);
            q4t::rng      r(7);
            q4t::random_weights(e, r);
            std::vector<float> all;
            for (int T : { q4t::emu_or(64, 40), 33, 1, q4t::emu_or(64, 9) }) {
                const std::vector<int32_t> pos = q4t::random_step(e, r, T);
                std::string                where;
                const size_t               bad = q4t::run_step(e, T, ta, pos, &where);
                Q4T_CHECK(bad == 0, "%s ta %d: %zu differ: %s", kv_name(kt), ta, bad, where.c_str());
                const std::vector<float> o = e.out.down();
                all.insert(all.end(), o.begin(), o.begin() + (size_t) T * d.nh * d.hd);
            }
            outs.push_back(all);
        }
        q4t::check_bits(std::string("attn sub-batches 7 = 32, ") + kv_name(kt), outs[1], outs[0]);
        q4t::check_bits(std::string("attn sub-batches 1 = 32, ") + kv_name(kt), outs[2], outs[0]);
    }
}

#if defined(Q4T_HAVE_REF)

double nratio(const float * y, const float * r, size_t n) {
    double se = 0, sr = 0, me = 0, mr = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) y[i] - r[i];
        se += d * d, sr += (double) r[i] * r[i], me = std::max(me, std::fabs(d)), mr = std::max(mr, (double) std::fabs(r[i]));
    }
    return std::max(std::sqrt(se / std::max(sr, 1e-300)), me / (10.0 * std::max(mr, 1e-300)));
}

double ulps(const float * y, const float * r, size_t n) {
    double w = 0;
    for (size_t i = 0; i < n; ++i) {
        w = std::max(w, q4t::ulp_err(y[i], (double) r[i]));
    }
    return w;
}

// the kept cells of the reference (indexer_sel) as picked pools, ascending
std::vector<int32_t> ref_pools(const q4t::dump_tensor & sel, int t, int rank, int kp) {
    const int64_t        nc = sel.ne[0];
    const int            lim = rank + 1 - (rank + 1) % kp;
    std::vector<int32_t> p;
    for (int c = 0; c < lim; c += kp) {
        if (sel.data[(size_t) t * nc + c] == 0.0f) {
            p.push_back(c / kp);
        }
    }
    return p;
}

Q4T_CASE(attn_ref_sparse) {
    double wq = 0, wk = 0, wv = 0, wg = 0, wkqv = 0, wgat = 0, wq_raw = 0, wsm = 0;
    int    n_steps = 0, n_forced = 0;
    long   n_prob  = 0;
    int    save_after = 0, restore_after = 0;
    const std::vector<int> steps = q4t::ref_steps(save_after, restore_after);
    const bool ran = q4t::ref_drive("sparse", steps, save_after, restore_after, [&](q4t::ref_step & s) {
        q4t::attn_env & e = *s.e;
        const int       T = s.T, hd = e.d.hd, nh = e.d.nh, nkv = e.d.nkv;
        e.run_device(T, q4a_attn_ta);
        // prep: Qcur, the stored K (the layer's second Kcur), V, the gate
        const q4t::dump_tensor & Q = s.cap->at("Qcur", s.il), &K = s.cap->at("Kcur", s.il, 1);
        const q4t::dump_tensor & V = s.cap->at("Vcur", s.il, 1), &G = s.cap->at("gate_reshaped", s.il);
        const std::vector<float> q = e.q.down(), g = e.gate.down();
        e.pages.h                  = e.pages.down();
        const q4a_kv kv            = e.kv(false);
        std::vector<float> ks((size_t) T * nkv * hd), vs(ks.size());
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < nkv; ++h) {
                q4c::kv_row(e.d.kt, q4a_k_row(kv, 0, e.n0 + t, h), hd, ks.data() + ((size_t) t * nkv + h) * hd);
                q4c::kv_row(e.d.kt, q4a_v_row(kv, 0, e.n0 + t, h), hd, vs.data() + ((size_t) t * nkv + h) * hd);
            }
        }
        wq = std::max(wq, q4t::ulps_rot(q.data(), Q.data.data(), Q.data.size(), hd, e.d.n_rot));
        wq_raw = std::max(wq_raw, ulps(q.data(), Q.data.data(), Q.data.size()));
        wk = std::max(wk, q4t::ulps_rot(ks.data(), K.data.data(), K.data.size(), hd, e.d.n_rot));
        wv = std::max(wv, (double) q4t::diff_count(vs, V.data, V.data.size()));
        wg = std::max(wg, (double) q4t::diff_count(g, G.data, G.data.size()));
        // attention from the reference's inputs: its q, K and V of the new cells, its gate and its selection
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < nkv; ++h) {
                q4c::kv_put(e.d.kt, K.data.data() + ((size_t) t * nkv + h) * hd, q4a_k_row(kv, 0, e.n0 + t, h), hd);
                q4c::kv_put(e.d.kt, V.data.data() + ((size_t) t * nkv + h) * hd, q4a_v_row(kv, 0, e.n0 + t, h), hd);
            }
        }
        e.pages.up();
        e.q.h.assign(Q.data.begin(), Q.data.end()), e.q.up();
        e.gate.h.assign(G.data.begin(), G.data.end()), e.gate.up();
        const q4t::dump_tensor & sel = s.cap->at("indexer_sel", s.il);
        e.pools.h = e.pools.down(), e.n_sel.h = e.n_sel.down();
        for (int t = 0; t < T; ++t) {
            const std::vector<int32_t> rp = ref_pools(sel, t, e.n0 + t, e.d.kp);
            const int                  ns = e.n_sel.h[(size_t) t];
            const bool same = ns == (int) rp.size() &&
                              std::equal(rp.begin(), rp.end(), e.pools.h.begin() + (size_t) t * e.ld_pools);
            n_forced += same ? 0 : 1;  // test_qsa checks these are near-ties (class S); here: the reference's picks
            std::copy(rp.begin(), rp.end(), e.pools.h.begin() + (size_t) t * e.ld_pools);
            e.n_sel.h[(size_t) t] = (int32_t) rp.size();
        }
        e.pools.up(), e.n_sel.up();
#    if defined(Q4_GPU_SYCL)
        q4s_attn(q4t::queue(), e.attn_args(true, T));
#    else
        q4g_attn((q4g_stream_t) 0, e.attn_args(true, T));
#    endif
        q4t::dev_sync();
        const std::vector<float> pre = e.pregate.down(), out = e.out.down();
        const q4t::dump_tensor & kqv = s.cap->at("kqv", s.il), &gat = s.cap->at("attn_gated", s.il);
        std::vector<float>       pre_t((size_t) T * nh * hd);  // kqv is [nh][T][hd]
        for (int h = 0; h < nh; ++h) {
            for (int t = 0; t < T; ++t) {
                std::copy(pre.begin() + ((size_t) t * nh + h) * hd, pre.begin() + ((size_t) t * nh + h + 1) * hd,
                          pre_t.begin() + ((size_t) h * T + t) * hd);
            }
        }
        wkqv = std::max(wkqv, nratio(pre_t.data(), kqv.data.data(), kqv.data.size()));
        wgat = std::max(wgat, nratio(out.data(), gat.data.data(), gat.data.size()));
        // kq_soft_max U(16) (4.8.7): every kept cell's probability rebuilt from the device's partials (the slots' m
        // and l, merged as q4k_attn_merge merges them) and the cell's score from a twin pass (q4c_dot16 * scale);
        // one sub-batch per step (T <= 32), so the partials of token t are at y = t
        const std::vector<float> part = e.part.down();
        const q4t::dump_tensor & sm   = s.cap->at("kq_soft_max", s.il);
        const int64_t            nc   = sm.ne[0];
        const q4a_attn           ah   = e.attn_args(false, T);
        std::vector<float>       kr((size_t) hd);
        for (int t = 0; t < T; ++t) {
            const std::vector<int32_t> cells = q4c::attn_cells(ah, t);
            const int                  ns    = q4a_attn_ns((int32_t) cells.size());
            for (int h = 0; h < nh; ++h) {
                const float * base = part.data() + ((size_t) t * nh + h) * q4a_attn_slots * (hd + 2);
                float         m = q4c::ninf(), l = 0.0f;
                for (int sl = 0; sl < ns; ++sl) {
                    m = std::max(m, base[(size_t) sl * (hd + 2) + hd]);
                }
                for (int sl = 0; sl < ns; ++sl) {
                    l = q4x_fma(base[(size_t) sl * (hd + 2) + hd + 1], q4x_expf(base[(size_t) sl * (hd + 2) + hd] - m),
                                l);
                }
                const float * qh = e.q.h.data() + ((size_t) t * nh + h) * hd;
                for (int c : cells) {
                    q4c::kv_row(e.d.kt, q4a_k_row(ah.kv, 0, c, h / (nh / nkv)), hd, kr.data());
                    const float x = q4c_dot16(qh, kr.data(), hd) * ah.scale;
                    const float p = q4x_expf(x - m) / l;
                    wsm = std::max(wsm, q4t::ulp_err(p, (double) sm.data[((size_t) h * T + t) * nc + c]));
                    ++n_prob;
                }
            }
        }
        ++n_steps;
    });
    if (!ran) {
        return;
    }
    q4t::note("  %d layer steps, %d tokens with another selection than the reference's; Qcur in its own ulps %.0f\n",
              n_steps, n_forced, wq_raw);
    q4t::record("sparse F32 KV: Qcur (ulps of the rotated pair)", "U", wq, 4, wq <= 4);
    q4t::record("sparse F32 KV: stored K (Kcur; ulps of the rotated pair)", "U", wk, 4, wk <= 4);
    q4t::record("sparse F32 KV: stored V (Vcur)", "B", wv, 0, wv == 0);
    q4t::record("sparse F32 KV: gate (gate_reshaped)", "B", wg, 0, wg == 0);
    q4t::record("sparse F32 KV: kqv (attn_pregate), 600 inputs, restore", "N", wkqv, 2e-6, wkqv <= 2e-6);
    q4t::record("sparse F32 KV: attn_gated", "N", wgat, 2e-6, wgat <= 2e-6);
    q4t::record("sparse F32 KV: kq_soft_max (rebuilt from m, l; " + std::to_string(n_prob) + " probabilities)", "U",
                wsm, 16, wsm <= 16);
    Q4T_CHECK(wq <= 4 && wk <= 4 && wv == 0 && wg == 0 && wkqv <= 2e-6 && wgat <= 2e-6 && wsm <= 16 && n_steps > 0 &&
                  n_prob > 0,
              "sparse: Qcur %.3g K %.3g V %.3g gate %.3g kqv %.3g gated %.3g kq_soft_max %.3g, %d layer steps", wq, wk,
              wv, wg, wkqv, wgat, wsm, n_steps);
}

#else

Q4T_CASE(attn_ref_sparse) {
    q4t::note("  (not built: no q4_ref.h on the include path; the reference cases need the CPU reference)\n");
}

#endif  // Q4T_HAVE_REF

// the real model's shapes (2.3: nh 16, nkv 2, hd 256, ih 4 x idim 128, top_k 2048, kp 4): 8 query heads a kv head
// and rows of 256 values, which the steps cases above (2 heads a kv head, rows of 32) leave out. The cache holds
// random values of moderate size; one input after n0 = 63, 511 and 2047 cells keeps 64, 512 and 2048 entries (1, 8
// and 32 chunks), then 32 inputs keep 2048 and a tail each. B against the twins: on hardware and SYCL only (the
// emulation is too slow at these sizes).
Q4T_CASE(attn_model_shapes) {
    if (q4t::emu_or(1, 0) == 0) {
        q4t::note("  (not run in the emulation: too slow at the model's shapes)\n");
        return;
    }
    for (uint32_t kt : { q4a_kv_f32, q4a_kv_f16, q4a_kv_q8_0 }) {
        q4t::attn_dims d;
        d.nh = 16, d.nkv = 2, d.hd = 256, d.ih = 4, d.idim = 128, d.kp = 4, d.top_k = 2048, d.n_rot = 64;
        d.T_cap = 32, d.n_ctx = 2048 + 64, d.kt = kt;
        q4t::attn_env e(d);
        q4t::rng      r(80 + kt);
        q4t::random_weights(e, r);
        for (auto & x : e.pages.h) {
            x = (uint8_t) (r.u32() & 0x3b);  // F32, F16 and Q8_0 values of moderate size
        }
        e.pages.up();
        size_t      bad = 0;
        std::string where;
        for (int n0 : { 63, 511, 2047 }) {
            e.n0 = n0;
            bad += q4t::run_step(e, 1, q4a_attn_ta, q4t::random_step(e, r, 1), &where);
        }
        bad += q4t::run_step(e, 32, q4a_attn_ta, q4t::random_step(e, r, 32), &where);
        Q4T_CHECK(bad == 0, "%s: %zu values differ from the twins, first: %s", kv_name(kt), bad, where.c_str());
        q4t::record(std::string("attn at the model's shapes, 64 to 2048 kept entries, ") + kv_name(kt) +
                        ": every output", "B", (double) bad, 0.0, bad == 0);
    }
}

// timings at the real model's shapes (2.3: nh 16, nkv 2, hd 256, ih 4 x idim 128, top_k 2048, kp 4), F16 KV,
// decode (T = 1) at 4K and 32K cells and a 32-token sub-batch: only with Q4T_BENCH=1 (on hardware)
Q4T_CASE(attn_bench) {
    const char * b = std::getenv("Q4T_BENCH");
    if (!b || std::atoi(b) == 0) {
        q4t::note("  (skipped: Q4T_BENCH=1 runs it)\n");
        return;
    }
    for (int ctx : { 4096, 32768 }) {
        for (int T : { 1, 32 }) {
            q4t::attn_dims d;
            d.nh = 16, d.nkv = 2, d.hd = 256, d.ih = 4, d.idim = 128, d.kp = 4, d.top_k = 2048, d.n_rot = 64;
            d.T_cap = 32, d.n_ctx = ctx + 64, d.kt = q4a_kv_f16;
            q4t::attn_env e(d);
            q4t::rng      r(5);
            q4t::random_weights(e, r);
            for (auto & x : e.pages.h) {
                x = (uint8_t) (r.u32() & 0x3b);  // F16 values of moderate size
            }
            e.pages.up();
            e.n0 = ctx;
            const std::vector<int32_t> pos = q4t::random_step(e, r, T);
            e.begin_step(T, pos, nullptr, nullptr);
            e.qg.up(), e.k.up(), e.v.up(), e.iq.up(), e.kraw.up(), e.qn.up(), e.kn.up(), e.iqn.up(), e.ikn.up();
            e.run_device(T, q4a_attn_ta);  // warm-up
            auto time = [&](const char * what, const std::function<void()> & f) {
                const int  reps = 20;
                const auto t0   = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) {
                    f();
                }
                q4t::dev_sync();
                std::printf("  bench ctx %5d T %2d %-28s %8.3f ms\n", ctx, T, what, q4t::seconds_since(t0) * 1e3 / reps);
            };
#if defined(Q4_GPU_SYCL)
            sycl::queue & qq = q4t::queue();
            time("prep", [&] { q4s_attn_prep(qq, e.prep_args(true, T)); });
            time("pool+tail", [&] { q4s_qsa_pool(qq, e.pool_args(true, T), e.lay.pools_cap); });
            time("score+topk", [&] { q4s_qsa_select(qq, e.sel_args(true, T), d.n_ctx / d.kp); });
            time("attn+merge", [&] { q4s_attn(qq, e.attn_args(true, T)); });
#else
            time("prep", [&] { q4g_attn_prep((q4g_stream_t) 0, e.prep_args(true, T)); });
            time("pool+tail", [&] { q4g_qsa_pool((q4g_stream_t) 0, e.pool_args(true, T), e.lay.pools_cap); });
            time("score+topk", [&] { q4g_qsa_select((q4g_stream_t) 0, e.sel_args(true, T), d.n_ctx / d.kp); });
            time("attn+merge", [&] { q4g_attn((q4g_stream_t) 0, e.attn_args(true, T)); });
#endif
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_attn");
}
