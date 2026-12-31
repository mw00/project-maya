// Project Maya - qwen4moe
//
// q4t_attn.h - the shared fixture of test_qsa.cpp and test_attn.cpp (docs/maya-core/GPU_DESIGN.md 4.8, 7.3): one
// attention layer of one sequence on the test device and, side by side, on the host for the CPU twins
// (q4c_attn.h): the step record (q4_step_plan), KV pages with a shuffled page table, the per-sequence state with a
// restore-point slot, the cell positions, the step's inputs and the kernels' outputs. run_step() runs the kernels
// through the launchers (q4g_* / q4s_*) and the twins, then compares every output bit for bit (class B).

#pragma once

#include "q4c_attn.h"
#include "q4_test_util.h"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace q4t {
#ifdef Q4_ENTRY_SCOPE
inline namespace Q4_ENTRY_SCOPE {
#endif

template <class T> struct mirror {  // a host array and its device copy
    std::vector<T>              h;
    std::unique_ptr<dev_buf<T>> d;

    void   alloc(size_t n) { h.assign(n, T{}), d = std::make_unique<dev_buf<T>>(n), d->upload(h); }
    T *    ptr(bool dev) { return dev ? d->p : h.data(); }
    void   up() { d->upload(h); }
    std::vector<T> down() const { return d->download(); }
};

struct attn_dims {
    int      nh = 4, nkv = 2, hd = 32, ih = 2, idim = 32, kp = 4, top_k = 8, n_rot = 16;
    int      T_cap = 64, n_ctx = 1024;
    uint32_t kt  = q4a_kv_f32;
    float    eps = 1e-6f;
    bool     qsa = true;  // false: a dense layer
};

// test sizes: the emulation runs every barrier and shuffle as fiber switches, so it takes the smaller size; the
// hardware and the SYCL CPU device take the full one
constexpr int emu_or(int full, int emu) {
#if defined(Q4_GPU_EMU)
    return (void) full, emu;
#else
    return (void) emu, full;
#endif
}

inline void dev_sync() {
#if defined(Q4_GPU_SYCL)
    queue().wait_and_throw();
#else
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

struct attn_env {
    attn_dims      d;
    q4_step_layout lay;
    int            page_cells = 256, max_pages = 0;
    uint64_t       page_bytes = 0, k_bytes = 0, slot_bytes = 0;
    int            ld_score = 0, ld_pools = 0;
    int            n0 = 0;  // the sequence length
    mirror<uint8_t> rec, pages, state;
    mirror<int32_t> ptab, cpos, pools, n_sel;
    mirror<float>   qg, k, v, iq, kraw, q, gate, iq_out, score, part, out, pregate, qn, kn, iqn, ikn;

    explicit attn_env(const attn_dims & dd) : d(dd) {
        q4_step_dims sd;
        sd.T_cap = d.T_cap, sd.n_rot = d.n_rot, sd.n_embd = 1, sd.hc_dim = 1, sd.kpool = d.qsa ? d.kp : 0;
        sd.embd  = false;
        lay      = q4_step_plan(sd);
        max_pages  = (d.n_ctx + page_cells - 1) / page_cells;
        k_bytes    = (uint64_t) page_cells * d.nkv * q4a_kv_row_bytes(d.kt, d.hd);
        page_bytes = 2 * k_bytes + (uint64_t) (page_cells / d.kp) * q4a_kv_row_bytes(d.kt, d.idim);
        slot_bytes = (uint64_t) d.kp * q4a_kv_row_bytes(d.kt, d.idim);
        ld_score   = q4a_kpool_pad(d.n_ctx / d.kp);
        ld_pools   = q4a_qsa_n_top(d.n_ctx / d.kp, d.top_k, d.kp);
        rec.alloc(lay.bytes);
        pages.alloc((size_t) (page_bytes * (uint64_t) (2 * max_pages)));
        state.alloc((size_t) (2 * slot_bytes));
        ptab.alloc((size_t) (2 * max_pages));
        for (int i = 0; i < max_pages; ++i) {  // slot 0 takes the odd pages backwards: the table is followed
            ptab.h[(size_t) i] = 2 * max_pages - 1 - 2 * i;
            ptab.h[(size_t) (max_pages + i)] = 2 * i;
        }
        ptab.up();
        cpos.alloc((size_t) (2 * d.n_ctx * 3));
        const size_t T = (size_t) d.T_cap;
        qg.alloc(T * d.nh * 2 * d.hd), k.alloc(T * d.nkv * d.hd), v.alloc(T * d.nkv * d.hd);
        iq.alloc(T * d.ih * d.idim + 1), kraw.alloc(T * d.idim + 1);
        q.alloc(T * d.nh * d.hd), gate.alloc(T * d.nh * d.hd), iq_out.alloc(T * d.ih * d.idim + 1);
        score.alloc((size_t) q4a_attn_ta * ld_score), pools.alloc(T * ld_pools + 1), n_sel.alloc(T);
        part.alloc((size_t) q4a_attn_ta * d.nh * q4a_attn_slots * (d.hd + 2));
        out.alloc(T * d.nh * d.hd), pregate.alloc(T * d.nh * d.hd);
        qn.alloc((size_t) d.hd), kn.alloc((size_t) d.hd), iqn.alloc((size_t) d.idim + 1), ikn.alloc((size_t) d.idim + 1);
    }

    q4_step & step() { return *reinterpret_cast<q4_step *>(rec.h.data()); }

    q4a_seq seq(bool dev, int T) { return { (const q4_step *) rec.ptr(dev), rec.ptr(dev), T }; }

    q4a_kv kv(bool dev) {
        q4a_kv r;
        r.pages = pages.ptr(dev), r.page_bytes = page_bytes, r.page_cells = page_cells, r.page_tab = ptab.ptr(dev);
        r.max_pages = max_pages, r.k_off = 0, r.v_off = k_bytes, r.kp_off = 2 * k_bytes, r.kv_type = d.kt;
        r.nkv = d.nkv, r.hd = d.hd, r.cell_pos = cpos.ptr(dev), r.n_ctx = d.n_ctx;
        return r;
    }

    q4a_state st(bool dev) { return { state.ptr(dev), slot_bytes, 0 }; }

    q4a_attn_prep prep_args(bool dev, int T) {
        q4a_attn_prep a;
        a.seq = seq(dev, T), a.kv = kv(dev);
        a.qg = qg.ptr(dev), a.ldqg = d.nh * 2 * d.hd, a.k = k.ptr(dev), a.ldk = d.nkv * d.hd, a.v = v.ptr(dev);
        a.ldv = d.nkv * d.hd, a.q_norm = qn.ptr(dev), a.k_norm = kn.ptr(dev), a.q = q.ptr(dev), a.gate = gate.ptr(dev);
        a.nh = d.nh, a.n_rot = d.n_rot, a.eps = d.eps;
        if (d.qsa) {
            a.iq = iq.ptr(dev), a.ldiq = d.ih * d.idim, a.iq_norm = iqn.ptr(dev), a.iq_out = iq_out.ptr(dev);
            a.ih = d.ih, a.idim = d.idim;
        }
        return a;
    }

    q4a_qsa_pool pool_args(bool dev, int T) {
        q4a_qsa_pool a;
        a.seq = seq(dev, T), a.kv = kv(dev), a.st = st(dev), a.kraw = kraw.ptr(dev), a.ldk = d.idim;
        a.k_norm = ikn.ptr(dev), a.kp = d.kp, a.idim = d.idim, a.n_rot = d.n_rot, a.eps = d.eps;
        return a;
    }

    q4a_qsa_sel sel_args(bool dev, int T) {
        q4a_qsa_sel a;
        a.seq = seq(dev, T), a.kv = kv(dev), a.iq = iq_out.ptr(dev), a.ih = d.ih, a.idim = d.idim, a.kp = d.kp;
        a.top_k = d.top_k, a.wgt = 1.0f / std::sqrt((float) d.idim), a.score = score.ptr(dev), a.ld_score = ld_score;
        a.pools = pools.ptr(dev), a.ld_pools = ld_pools, a.n_sel = n_sel.ptr(dev);
        return a;
    }

    q4a_attn attn_args(bool dev, int T) {
        q4a_attn a;
        a.seq = seq(dev, T), a.kv = kv(dev), a.q = q.ptr(dev), a.gate = gate.ptr(dev), a.nh = d.nh;
        a.scale = 1.0f / std::sqrt((float) d.hd), a.kp = d.qsa ? d.kp : 0;
        a.pools = pools.ptr(dev), a.ld_pools = ld_pools, a.n_sel = n_sel.ptr(dev), a.part = part.ptr(dev);
        a.out = out.ptr(dev), a.pregate = pregate.ptr(dev);
        const int kept_max = d.qsa && d.top_k + d.kp - 1 < d.n_ctx ? d.top_k + d.kp - 1 : d.n_ctx;
        a.ns_max           = q4a_attn_ns(kept_max);
        return a;
    }

    // the record of a step of T inputs at positions pos[t] (t, y, x): record, RoPE rows (rope rows given, or a
    // deterministic stand-in), pool rows, cell positions; uploaded
    void begin_step(int T, const std::vector<int32_t> & pos3, const float * rope_rows, const float * pool_rows) {
        std::fill(rec.h.begin(), rec.h.end(), 0);
        q4_step & s = step();
        s.T = T, s.n0 = n0, s.slot = 0, s.n_pools = d.qsa ? (n0 + T) / d.kp : 0, s.pool0 = d.qsa ? n0 / d.kp : 0;
        s.off_pin = lay.off_pin, s.off_rope = lay.off_rope, s.off_rope_pool = lay.off_rope_pool;
        int32_t * pin  = reinterpret_cast<int32_t *>(rec.h.data() + lay.off_pin);
        float *   rope = reinterpret_cast<float *>(rec.h.data() + lay.off_rope);
        float *   prow = reinterpret_cast<float *>(rec.h.data() + lay.off_rope_pool);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < 3; ++j) {
                pin[t * 4 + j]                              = pos3[(size_t) (t * 3 + j)];
                cpos.h[(size_t) ((n0 + t) * 3 + j)] = pos3[(size_t) (t * 3 + j)];
            }
            for (int i = 0; i < d.n_rot; ++i) {
                rope[t * d.n_rot + i] = rope_rows ? rope_rows[t * d.n_rot + i]
                                                  : (i % 2 ? std::sin(0.01f * (float) (n0 + t) * (float) (i + 1))
                                                           : std::cos(0.01f * (float) (n0 + t) * (float) (i + 1)));
            }
        }
        for (int p = s.pool0; p < s.n_pools; ++p) {
            for (int i = 0; i < d.n_rot; ++i) {
                const float x = 0.01f * (float) (p * d.kp) * (float) (i + 1);  // the stand-in at the first cell
                prow[(p - s.pool0) * d.n_rot + i] =
                    pool_rows ? pool_rows[(p - s.pool0) * d.n_rot + i] : (i % 2 ? std::sin(x) : std::cos(x));
            }
        }
        rec.up(), cpos.up();
    }

    // the kernels of one step (prep, pool, select, attention) through the launchers; ta: sub-batch size
    void run_device(int T, int ta) {
#if defined(Q4_GPU_SYCL)
        sycl::queue & qq = queue();
        q4s_attn_prep(qq, prep_args(true, T));
        if (d.qsa) {
            q4s_qsa_pool(qq, pool_args(true, T), lay.pools_cap);
            q4s_qsa_select(qq, sel_args(true, T), d.n_ctx / d.kp, ta);
        }
        q4s_attn(qq, attn_args(true, T), ta);
#else
        q4g_attn_prep((q4g_stream_t) 0, prep_args(true, T));
        if (d.qsa) {
            q4g_qsa_pool((q4g_stream_t) 0, pool_args(true, T), lay.pools_cap);
            q4g_qsa_select((q4g_stream_t) 0, sel_args(true, T), d.n_ctx / d.kp, ta);
        }
        q4g_attn((q4g_stream_t) 0, attn_args(true, T), ta);
#endif
        dev_sync();
    }

    // the twins of one step; the score rows of every token go to score_all [T][ld_score]
    void run_host(int T, std::vector<float> & score_all) {
        q4c::attn_prep(prep_args(false, T));
        if (d.qsa) {
            q4c::qsa_pool(pool_args(false, T));
            const q4a_qsa_sel a = sel_args(false, T);
            score_all.assign((size_t) T * ld_score, 0.0f);
            for (int t = 0; t < T; ++t) {
                q4c::qsa_score(a, t, score_all.data() + (size_t) t * ld_score);
                const std::vector<int32_t> p = q4c::qsa_topk(a, t, score_all.data() + (size_t) t * ld_score);
                std::copy(p.begin(), p.end(), pools.h.begin() + (size_t) t * ld_pools);
                n_sel.h[(size_t) t] = (int32_t) p.size();
            }
        }
        const q4a_attn a = attn_args(false, T);
        for (int t = 0; t < T; ++t) {
            q4c::attn_token(a, t, out.h.data() + (size_t) t * d.nh * d.hd, pregate.h.data() + (size_t) t * d.nh * d.hd);
        }
    }

    // a restore point: state slot 0 copied to slot 1 (back: restore), on both sides
    void state_copy(int from, int to) {
        std::memcpy(state.h.data() + to * slot_bytes, state.h.data() + from * slot_bytes, slot_bytes);
        std::vector<uint8_t> dv = state.down();
        std::memcpy(dv.data() + to * slot_bytes, dv.data() + from * slot_bytes, slot_bytes);
        state.d->upload(dv);
    }
};

// U(n) for rows of row_len values whose first n_rot are rotated (NeoX pairs i, i + n_rot/2): the error of a rotated
// value in ulps of its pair's magnitude hypot(r_i, r_pair), which the rotation keeps (x0*c - x1*s can cancel, so the
// ulps of the value itself measure the cancellation, not the kernel); other values in their own ulps
inline double ulps_rot(const float * y, const float * r, size_t n, int row_len, int n_rot) {
    double w = 0;
    for (size_t i = 0; i < n; ++i) {
        const int    k = (int) (i % (size_t) row_len), half = n_rot / 2;
        const size_t b = i - (size_t) k;
        if (k < n_rot) {
            const int    j   = k < half ? k + half : k - half;
            const double mag = std::hypot((double) r[i], (double) r[b + (size_t) j]);
            w                = std::max(w, std::fabs((double) y[i] - r[i]) / ulp_of(mag));
        } else {
            w = std::max(w, ulp_err(y[i], (double) r[i]));
        }
    }
    return w;
}

// device outputs against the twins', bit for bit; the count of differing values is added to bad
template <class T> size_t diff_count(const std::vector<T> & a, const std::vector<T> & b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n && i < a.size() && i < b.size(); ++i) {
        c += std::memcmp(&a[i], &b[i], sizeof(T)) != 0 ? 1 : 0;
    }
    return c;
}

// one step on both sides with the inputs already in the env's host arrays (uploaded here); returns the number of
// differing values over every output (q, gate, indexer queries, pages, state, scores of the last sub-batch, picks,
// attention output and pregate)
inline size_t run_step(attn_env & e, int T, int ta, const std::vector<int32_t> & pos3, std::string * where = nullptr,
                       const float * rope_rows = nullptr, const float * pool_rows = nullptr) {
    e.begin_step(T, pos3, rope_rows, pool_rows);
    e.qg.up(), e.k.up(), e.v.up(), e.iq.up(), e.kraw.up(), e.qn.up(), e.kn.up(), e.iqn.up(), e.ikn.up();
    e.run_device(T, ta);
    std::vector<float> sc;
    e.run_host(T, sc);
    const size_t nq = (size_t) T * e.d.nh * e.d.hd;
    size_t       bad = 0, b;
    auto note = [&](const char * what, size_t n) {
        if (n && where && where->empty()) {
            *where = std::string(what) + " (" + std::to_string(n) + " values) at n0 " + std::to_string(e.n0) +
                     ", T " + std::to_string(T);
        }
        bad += n;
    };
    note("q", diff_count(e.q.down(), e.q.h, nq));
    note("gate", diff_count(e.gate.down(), e.gate.h, nq));
    note("pages", diff_count(e.pages.down(), e.pages.h, e.pages.h.size()));
    note("state", diff_count(e.state.down(), e.state.h, e.state.h.size()));
    if (e.d.qsa) {
        note("indexer q", diff_count(e.iq_out.down(), e.iq_out.h, (size_t) T * e.d.ih * e.d.idim));
        const int          t0 = ((T - 1) / ta) * ta;
        std::vector<float> ds = e.score.down(), hs((size_t) (T - t0) * e.ld_score);
        const int          pad = q4a_kpool_pad(e.step().n_pools);
        b                      = 0;
        for (int t = t0; t < T; ++t) {
            for (int p = 0; p < pad; ++p) {
                b += std::memcmp(&ds[(size_t) (t - t0) * e.ld_score + p], &sc[(size_t) t * e.ld_score + p], 4) != 0;
            }
        }
        note("scores", b);
        const std::vector<int32_t> dn = e.n_sel.down(), dp = e.pools.down();
        b = 0;
        for (int t = 0; t < T; ++t) {
            b += dn[(size_t) t] != e.n_sel.h[(size_t) t];
            for (int j = 0; j < e.n_sel.h[(size_t) t]; ++j) {
                b += dp[(size_t) t * e.ld_pools + j] != e.pools.h[(size_t) t * e.ld_pools + j];
            }
        }
        note("picks", b);
    }
    note("out", diff_count(e.out.down(), e.out.h, nq));
    note("pregate", diff_count(e.pregate.down(), e.pregate.h, nq));
    e.n0 += T;
    return bad;
}

// random inputs of a step of T tokens (text positions n0 .. n0 + T - 1)
inline std::vector<int32_t> random_step(attn_env & e, rng & r, int T) {
    for (auto * m : { &e.qg, &e.k, &e.v, &e.iq, &e.kraw }) {
        for (auto & x : m->h) {
            x = r.normal();
        }
    }
    std::vector<int32_t> pos((size_t) T * 3);
    for (int t = 0; t < T; ++t) {
        pos[(size_t) t * 3] = pos[(size_t) t * 3 + 1] = pos[(size_t) t * 3 + 2] = e.n0 + t;
    }
    return pos;
}

inline void random_weights(attn_env & e, rng & r) {
    for (auto * m : { &e.qn, &e.kn, &e.iqn, &e.ikn }) {
        for (auto & x : m->h) {
            x = r.uniform(0.5f, 1.5f);
        }
    }
}

#if defined(Q4T_HAVE_REF)

// q4_ref.cpp's dot (eight partial sums, then a serial tail): the reference's matmul of F32 weights, for inputs the
// reference does not dump (the raw indexer queries)
inline float ref_dot8(const float * a, const float * b, int64_t n) {
    float   acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    int64_t i      = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

inline std::vector<float> ref_vec(const q4::gguf_tensor * t, size_t n) {
    const float * p = reinterpret_cast<const float *>(t->data);
    return std::vector<float>(p, p + n);
}

// One QSA layer's step of the reference run: the env holds the layer's state, the dumps of the step are in cap.
struct ref_step {
    int                  il = 0, T = 0, step = 0;
    bool                 restored = false;  // the steps after the restore inside a pool
    attn_env *           e   = nullptr;
    const dump_capture * cap = nullptr;
    const q4::model *    m   = nullptr;
};

// Drives q4tiny-<variant> with F32 KV through steps of the given sizes (each <= 32 tokens, one micro-batch); after
// step save_after the state is saved (the reference: seq_save_fixed; the env: state slot 0 -> 1), after step
// restore_after it is restored (seq_cut_load; slot 1 -> 0) and the run continues with other tokens. For every step
// and QSA layer: the env's inputs are set from the dumps (wq, wk, wv and idx_k outputs; the idx_q output computed
// with ref_dot8 from hc_mixed), its record, RoPE rows (q4_rope_row) and pool rows are set, and fn runs the checks.
// The tiny model is part of the test (G2's rule, test_decode.cpp require_model): a missing one fails the case
// unless Q4_TINY_OPTIONAL=1 (then it is skipped with a note); false then. Run from the repository root or set
// Q4_TINY_DIR.
inline bool ref_drive(const std::string & variant, const std::vector<int> & steps, int save_after, int restore_after,
                      const std::function<void(ref_step &)> & fn) {
    const std::string          path = tiny_dir() + "/q4tiny-" + variant + ".gguf";
    std::unique_ptr<q4::model> m;
    if (std::ifstream(path).good()) {
        m = q4::model::load(path);
    }
    if (!m) {
        const char * opt = std::getenv("Q4_TINY_OPTIONAL");
        if (opt && std::strcmp(opt, "1") == 0) {
            note("  skipped (Q4_TINY_OPTIONAL=1): no %s\n", path.c_str());
        } else {
            Q4T_CHECK(false, "no %s (generate the tiny models, set Q4_TINY_DIR, or set Q4_TINY_OPTIONAL=1)",
                      path.c_str());
        }
        return false;
    }
    const q4::hparams & hp = m->hp();
    q4::ref_options     ro;
    ro.n_threads = 4;
    q4::ref_engine     ref(*m, ro);
    dump_capture       cap;
    const int32_t      seq = ref.seq_new();
    const q4_rope_params rp = q4_rope_params_of(*m);
    std::map<int, std::unique_ptr<attn_env>> envs;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (!hp.is_qsa(il)) {
            continue;
        }
        attn_dims d;
        d.nh = (int) hp.n_head[il], d.nkv = (int) hp.n_head_kv[il], d.hd = (int) hp.head_dim;
        d.ih = (int) hp.indexer_n_head, d.idim = (int) hp.indexer_head_size, d.kp = (int) hp.kpool;
        d.top_k = (int) hp.indexer_top_k, d.n_rot = (int) hp.n_rot, d.T_cap = 32, d.n_ctx = 1024;
        d.kt = q4a_kv_f32, d.eps = hp.f_norm_rms_eps;
        auto        e = std::make_unique<attn_env>(d);
        const auto & L = m->w().layers[il];
        e->qn.h  = ref_vec(L.attn_q_norm, (size_t) d.hd), e->kn.h = ref_vec(L.attn_k_norm, (size_t) d.hd);
        envs[(int) il] = std::move(e);
    }
    std::vector<uint8_t> saved;
    int64_t              n_tok = 0, saved_n = 0;
    cap.attach(ref);
    for (size_t si = 0; si < steps.size(); ++si) {
        const int            T = steps[si];
        const bool           restored = restore_after >= 0 && (int) si > restore_after;
        std::vector<int32_t> toks((size_t) T);
        for (int t = 0; t < T; ++t) {
            toks[(size_t) t] = (int32_t) (((n_tok + t) * (restored ? 53 : 37) + 11) % (int64_t) ref.n_vocab());
        }
        cap.clear();
        ref.forward_tokens(seq, toks, q4::ref_logits::none);
        std::vector<int32_t> pos((size_t) T * 3);
        std::vector<float>   rope((size_t) T * hp.n_rot), prow((size_t) (T + 4) * hp.n_rot);
        for (int t = 0; t < T; ++t) {
            const int32_t p = (int32_t) (n_tok + t), pin[4] = { p, p, p, 0 };
            int32_t       pr[4];
            q4_input_pos(rp, false, pin, pr);
            q4_rope_row(rp, pr, rope.data() + (size_t) t * hp.n_rot);
            pos[(size_t) t * 3] = pos[(size_t) t * 3 + 1] = pos[(size_t) t * 3 + 2] = p;
        }
        for (auto & kv : envs) {
            attn_env & e = *kv.second;
            const int  il = kv.first, kp = e.d.kp;
            const auto & L = m->w().layers[(size_t) il];
            e.iqn.h = ref_vec(L.idx_q_norm, (size_t) e.d.idim), e.ikn.h = ref_vec(L.idx_k_norm, (size_t) e.d.idim);
            const int p0 = (int) (n_tok / kp), p1 = (int) ((n_tok + T) / kp);
            for (int p = p0; p < p1; ++p) {
                const int32_t c0 = p * kp, pp[4] = { c0, c0, c0, c0 };
                q4_rope_row(rp, pp, prow.data() + (size_t) (p - p0) * hp.n_rot);
            }
            const dump_tensor & qf = cap.at("Qcur_full", il), &kr = cap.at("Kcur", il, 0), &vr = cap.at("Vcur", il, 0);
            const dump_tensor & ik = cap.at("indexer_k_raw", il), &hm = cap.at("hc_mixed", il);
            std::copy(qf.data.begin(), qf.data.end(), e.qg.h.begin());
            std::copy(kr.data.begin(), kr.data.end(), e.k.h.begin());
            std::copy(vr.data.begin(), vr.data.end(), e.v.h.begin());
            std::copy(ik.data.begin(), ik.data.end(), e.kraw.h.begin());
            const int     E   = (int) hm.ne[0], ni = e.d.ih * e.d.idim;
            const float * wiq = reinterpret_cast<const float *>(L.idx_q_proj->data);
            for (int t = 0; t < T; ++t) {
                for (int o = 0; o < ni; ++o) {
                    e.iq.h[(size_t) t * ni + o] = ref_dot8(wiq + (size_t) o * E, hm.data.data() + (size_t) t * E, E);
                }
            }
            e.begin_step(T, pos, rope.data(), prow.data());
            e.qg.up(), e.k.up(), e.v.up(), e.iq.up(), e.kraw.up(), e.qn.up(), e.kn.up(), e.iqn.up(), e.ikn.up();
            ref_step rs;
            rs.il = il, rs.T = T, rs.step = (int) si, rs.restored = restored, rs.e = &e, rs.cap = &cap, rs.m = m.get();
            fn(rs);
            e.n0 += T;
        }
        n_tok += T;
        if ((int) si == save_after) {
            saved   = ref.seq_save_fixed(seq);
            saved_n = n_tok;
            for (auto & kv : envs) {
                kv.second->state_copy(0, 1);
            }
        }
        if ((int) si == restore_after) {
            ref.seq_cut_load(seq, saved.data(), saved.size());
            n_tok = saved_n;
            for (auto & kv : envs) {
                kv.second->state_copy(1, 0);
                kv.second->n0 = (int) saved_n;
            }
        }
    }
    dump_capture::detach(ref);
    return true;
}

// the step sizes of the reference runs: 600 inputs in steps of 1 to 32 (every residue of n0 mod kp), a save at
// 301 inputs (inside a pool of 4), 40 more, then the restore and 299 other inputs
inline std::vector<int> ref_steps(int & save_after, int & restore_after) {
    const int        pat[] = { 1, 5, 32, 3, 1, 1, 17, 32, 30, 2, 7, 13, 1, 32, 9 };
    std::vector<int> s;
    int              n = 0, i = 0;
    while (n < 301) {
        const int t = std::min(pat[i++ % 15], 301 - n);
        s.push_back(t), n += t;
    }
    save_after = (int) s.size() - 1;
    s.push_back(32), s.push_back(8);
    restore_after = (int) s.size() - 1;
    n             = 301;
    while (n < 600) {
        const int t = std::min(pat[i++ % 15], 600 - n);
        s.push_back(t), n += t;
    }
    return s;
}

#endif  // Q4T_HAVE_REF

#ifdef Q4_ENTRY_SCOPE
}  // inline namespace Q4_ENTRY_SCOPE
#endif
}  // namespace q4t
