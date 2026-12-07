// Project Maya - qwen4moe
//
// q4_dev_lane.cpp - the CPU lane of the GPU backend (q4_dev_lane.h; docs/qwen4moe/GPU_DESIGN.md sections 6.2, 5.3 and
// 5.4). The routed experts a GPU backend does not hold run here, with the canonical arithmetic of the GPU kernels:
// each output is one q4c_dot16 over a row decoded by q4::dequantize_row, and the activation between the two products
// is q4x_silu. No per-tensor scale is applied, because the routed-expert kernels (q4k_moe) apply none: a descriptor
// whose q4_wdesc::scale is not 1 is refused rather than computed to other bits. Each output row is one thread's work
// and nothing is summed across threads, so any pool, or none, gives the same bits.

#include "q4_dev_lane.h"

#include "cpu/q4_cpu.h"
#include "q4_canon.h"
#include "q4_dev_weights.h"
#include "q4_exact.h"
#include "q4_exl3.h"
#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_os.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#    include <immintrin.h>
#    define Q4_LANE_PAUSE() _mm_pause()
#else
#    define Q4_LANE_PAUSE() ((void) 0)
#endif

namespace {

// the widest row or expert FFN this lane takes, in values (a descriptor whose shapes were never checked)
constexpr int64_t k_max_width = INT64_C(1) << 24;

std::string num(int64_t v) {
    return std::to_string((long long) v);
}

// One weight row, decoded once into a thread's own buffer and dotted with each of T activation rows. The row is
// decoded by q4::dequantize_row (bit-exact with the GPU decoders, gpu/q4k_decode.h) and reduced by q4c_dot16 (the 16
// FMA chains and the 16-lane tree of 5.3), so the value is the one gpu/q4k_gemv.h and gpu/q4k_moe.h compute for it.
struct row_dots {
    std::vector<float> w;  // this thread's decode buffer, grown to the widest row it met

    // y[t] = row . x[t * xs ...], for t < T
    void run(uint32_t type, const uint8_t * row, int64_t k, const float * x, int64_t xs, int32_t T, float * y) {
        if ((int64_t) w.size() < k) {
            w.resize((size_t) k);
        }
        q4::dequantize_row(type, row, w.data(), k);
        for (int32_t t = 0; t < T; ++t) {
            y[t] = q4c_dot16(w.data(), x + (int64_t) t * xs, k);
        }
    }
};

// The rows of one matrix of one expert: the tensor's base (already the expert's slice) and its row layout.
struct matrix {
    const uint8_t * data      = nullptr;
    uint64_t        row_bytes = 0;
    uint32_t        type      = 0;
    int32_t         n_in      = 0, n_out = 0;

    const uint8_t * row(int32_t r) const { return data + (uint64_t) r * row_bytes; }
};

// Throws q4::error unless w serves n_out rows of n_in values, in the blocks of its type: the shape part of
// q4_lane_check. The message is not prefixed (q4_lane_check returns it, q4_lane_expert_rows prefixes it once).
void check_desc(const q4_wdesc & w, int32_t n_in, int32_t n_out, const char * what, int32_t n_expert) {
    // No per-tensor scale: the routed-expert kernels (q4k_moe) do not apply q4_wdesc::scale, while the GEMV path
    // applies it to an F8_E4M3 weight (q4k_mm_store). Nothing sets it on a routed expert today (q4_dev_weights attaches
    // no scale to an expert tensor, and the F8_E4M3 tensor of the files is the PLE table, whose scale the plan carries
    // separately); until q4k_moe applies it too, the lane refuses rather than compute other bits than the GPU.
    if (w.scale != 1.0f) {
        throw q4::error(std::string(what) + ": q4_wdesc::scale " + std::to_string(w.scale) +
                        " is not applied by the routed-expert kernels (q4k_moe)");
    }
    if (!q4::quant_can_dequantize(w.type) || q4::get_type_info(w.type) == nullptr) {
        throw q4::error(std::string(what) + ": type " + std::to_string(w.type) + " has no decoder");
    }
    if (w.n_in != n_in || w.n_out != n_out) {
        throw q4::error(std::string(what) + " is " + num(w.n_out) + " rows of " + num(w.n_in) + " values, wanted " +
                        num(n_out) + " of " + num(n_in));
    }
    // q4::row_bytes throws for a width that is not a whole number of blocks of the type
    const uint64_t want = q4::row_bytes(w.type, n_in);
    if (w.row_bytes != 0 && w.row_bytes != want) {
        throw q4::error(std::string(what) + ": row_bytes " + num((int64_t) w.row_bytes) + ", wanted " +
                        num((int64_t) want) + " for " + num(n_in) + " values of type " + std::to_string(w.type));
    }
    if (n_expert > 0 && w.expert_stride != 0) {
        if (w.experts != nullptr) {
            throw q4::error(std::string(what) + " has both a stride and an expert table");
        }
        if (w.expert_stride < want * (uint64_t) n_out) {
            throw q4::error(std::string(what) + ": expert_stride " + num((int64_t) w.expert_stride) +
                            " is below one expert's " + num((int64_t) (want * (uint64_t) n_out)) + " bytes");
        }
    }
}

matrix to_matrix(const q4_wdesc & w) {
    matrix m;
    m.data      = w.data;
    m.row_bytes = w.row_bytes != 0 ? w.row_bytes : q4::row_bytes(w.type, w.n_in);
    m.type      = w.type;
    m.n_in      = w.n_in;
    m.n_out     = w.n_out;
    return m;
}

}  // namespace

std::string q4_lane_check(const q4_lane_layer & l, int32_t n_expert) {
    if (l.n_ff <= 0) {
        return "the expert FFN width is " + num(l.n_ff);
    }
    if (l.down.data == nullptr) {
        return "no down rows";
    }
    const bool merged = l.gate_up.data != nullptr;
    if (!merged && (l.gate.data == nullptr || l.up.data == nullptr)) {
        return "no gate/up rows (merged gate_up, or both gate and up)";
    }
    const int64_t n_embd = l.down.n_out;
    if (n_embd <= 0) {
        return "the down matrix has " + num(n_embd) + " rows, so no output width";
    }
    if (n_embd > k_max_width || l.n_ff > k_max_width) {
        return "a width above " + num(k_max_width);
    }
    try {
        if (merged) {
            if (l.gate_up.n_out != 2 * l.n_ff) {
                return "merged gate_up has " + num(l.gate_up.n_out) + " rows, wanted 2 n_ff = " +
                       num(2 * (int64_t) l.n_ff);
            }
            check_desc(l.gate_up, (int32_t) n_embd, 2 * l.n_ff, "gate_up", n_expert);
        } else {
            check_desc(l.gate, (int32_t) n_embd, l.n_ff, "gate", n_expert);
            check_desc(l.up, (int32_t) n_embd, l.n_ff, "up", n_expert);
            if (l.gate.expert_stride != l.up.expert_stride) {
                return "gate and up stride their experts differently";
            }
        }
        check_desc(l.down, l.n_ff, (int32_t) n_embd, "down", n_expert);
    } catch (const q4::error & ex) {
        return ex.what();
    }
    return std::string();
}

void q4_lane_expert_rows(const q4_lane_layer & l, int32_t expert, const float * x, int64_t xs, int32_t T, float * d,
                         int64_t ds, q4::thread_pool * pool, int32_t n_expert) {
    // 1: the expert-stride checks too (they need a bound above zero), or the caller's own bound
    const std::string why = q4_lane_check(l, n_expert > 0 ? n_expert : 1);
    if (!why.empty()) {
        throw q4::error("q4_dev_lane: " + why);
    }
    if (T < 0) {
        throw q4::error("q4_dev_lane: T is " + num(T));
    }
    if (T == 0) {
        return;
    }
    if (x == nullptr || d == nullptr) {
        throw q4::error("q4_dev_lane: a null input or output");
    }
    if (expert < 0) {
        throw q4::error("q4_dev_lane: expert id " + num(expert));
    }
    if (n_expert > 0 && expert >= n_expert) {
        throw q4::error("q4_dev_lane: expert id " + num(expert) + " is not below n_expert " + num(n_expert));
    }
    if (ds < l.down.n_out) {
        throw q4::error("q4_dev_lane: the output rows are " + num(ds) + " values apart, " + num(l.down.n_out) +
                        " wide");
    }
    if (xs < l.down.n_out) {
        throw q4::error("q4_dev_lane: the input rows are " + num(xs) + " values apart, " + num(l.down.n_out) +
                        " wide");
    }

    // The expert's three matrices: a 3-D descriptor is sliced here (expert e at data + e * expert_stride), or the
    // caller already offset it (expert_stride == 0).
    auto at_expert = [expert](const q4_wdesc & w, q4_wdesc & into) -> const q4_wdesc & {
        if (w.expert_stride == 0) {
            return w;
        }
        into      = w;
        into.data = w.data + (uint64_t) expert * w.expert_stride;
        return into;
    };
    const bool      merged = l.gate_up.data != nullptr;
    q4_wdesc        gv, uv, dv;
    const q4_wdesc & W       = at_expert(merged ? l.gate_up : l.gate, gv);  // gate rows (merged: rows [0, n_ff))
    const q4_wdesc & U       = merged ? W : at_expert(l.up, uv);           // up rows (merged: rows [n_ff, 2 n_ff))
    const q4_wdesc & D       = at_expert(l.down, dv);
    const int64_t    n_embd  = D.n_out;
    const int64_t    n_ff    = l.n_ff;
    const int32_t    up_base = merged ? l.n_ff : 0;  // where an expert's up rows start in U
    const matrix     gm      = to_matrix(W);
    const matrix     um      = merged ? gm : to_matrix(U);
    const matrix     dm      = to_matrix(D);

    // The activation rows a[t][i] = silu(gate_i . x_t) * (up_i . x_t), one thread per column i. A column is written
    // only by its thread, and silu and the dots do not depend on the depth of a column, so the pool changes nothing.
    std::vector<float> act((size_t) T * (size_t) n_ff);
    auto               up_rows = [&](int64_t b, int64_t e) {
        row_dots           rd;
        std::vector<float> g((size_t) T), u((size_t) T);
        for (int64_t i = b; i < e; ++i) {
            rd.run(gm.type, gm.row((int32_t) i), gm.n_in, x, xs, T, g.data());
            rd.run(um.type, um.row((int32_t) (i + up_base)), um.n_in, x, xs, T, u.data());
            for (int32_t t = 0; t < T; ++t) {
                act[(size_t) t * (size_t) n_ff + (size_t) i] = q4x_silu(g[(size_t) t]) * u[(size_t) t];
            }
        }
    };
    if (pool != nullptr && pool->size() > 1) {
        pool->parallel_for(n_ff, up_rows, 1);
    } else {
        up_rows(0, n_ff);
    }

    // The down projection d[t][r] = down_r . a_t, one thread per output row r.
    auto down_rows = [&](int64_t b, int64_t e) {
        row_dots           rd;
        std::vector<float> v((size_t) T);
        for (int64_t r = b; r < e; ++r) {
            rd.run(dm.type, dm.row((int32_t) r), dm.n_in, act.data(), n_ff, T, v.data());
            for (int32_t t = 0; t < T; ++t) {
                d[(int64_t) t * ds + r] = v[(size_t) t];
            }
        }
    };
    if (pool != nullptr && pool->size() > 1) {
        pool->parallel_for(n_embd, down_rows, 1);
    } else {
        down_rows(0, n_embd);
    }
}

namespace {

inline bool fitq_sign_set(const uint32_t * s, int64_t i) {
    return ((s[i >> 5] >> (i & 31)) & 1u) != 0;
}

q4::fitq_mat rebase_fitq_mat(const q4::fitq_mat & orig, const uint8_t * base) {
    q4::fitq_mat m = orig;
    if (base == nullptr || orig.span == nullptr || base == orig.span) {
        return m;
    }
    const uint8_t * lo = orig.span;
    const uint8_t * hi = orig.span + orig.span_bytes;
    auto shift         = [&](const void * p) -> const void * {
        if (p == nullptr) {
            return nullptr;
        }
        const uint8_t * b = static_cast<const uint8_t *>(p);
        return (b >= lo && b < hi) ? (base + (b - lo)) : p;
    };
    m.streams   = static_cast<const uint32_t *>(shift(orig.streams));
    m.u8        = static_cast<const uint8_t *>(shift(orig.u8));
    m.s_row     = static_cast<const uint16_t *>(shift(orig.s_row));
    m.out_signs = static_cast<const uint32_t *>(shift(orig.out_signs));
    m.in_signs  = static_cast<const uint32_t *>(shift(orig.in_signs));
    m.span      = base;
    return m;
}

struct fitq_run {
    int64_t v0, s0, n;
};

std::vector<fitq_run> fitq_runs_of(const q4::fitq_side & s, const q4::fitq_mat & m) {
    std::vector<fitq_run> r;
    if (s.rows_map.empty()) {
        r.push_back({0, 0, m.N});
        return r;
    }
    r.reserve(s.rows_map.size());
    for (size_t b = 0; b < s.rows_map.size(); ++b) {
        r.push_back({(int64_t) b * s.out_block, (int64_t) s.rows_map[b] * s.out_block, s.out_block});
    }
    return r;
}

void fitq_rotate_rows(const q4::fitq_side & s, const q4::fitq_mat & m, const float * x_src, int64_t xs,
                      const int32_t * slots, int32_t k0, int32_t n_slots, float * xr, float * sum_x) {
    const int64_t K = m.K;
    for (int32_t q = 0; q < n_slots; ++q) {
        const float * xt = slots != nullptr ? (x_src + (int64_t) (slots[q] / k0) * xs) : (x_src + (int64_t) q * xs);
        float *       o  = xr + (int64_t) q * K;
        for (int64_t i = 0; i < K; ++i) {
            float v = s.in_perm.empty() ? xt[i] : xt[s.in_perm[(size_t) i]];
            if (m.in_signs != nullptr && fitq_sign_set(m.in_signs, i)) {
                v = -v;
            }
            o[i] = v;
        }
        if (m.rot_in > 1) {
            q4::fitq_had(o, K, m.rot_in);
        }
        float sx = 0.0f;
        for (int64_t i = 0; i < K; ++i) {
            sx += o[i];
        }
        sum_x[q] = sx;
    }
}

void fitq_band_fast(const q4::fitq_mat & m, int64_t s0, const float * xr, const float * sum_x, int64_t T,
                    q4::cpu::fitq_tile16_fn tile16, float * acc) {
    const int64_t K = m.K;
    std::fill(acc, acc + T * 16, 0.0f);
    if (m.code < 0) {
        for (int64_t r = 0; r < 16; ++r) {
            const uint8_t * u  = m.u8 + (s0 + r) * K;
            const float     sc = q4::cpu::k_fp16(m.s_row[s0 + r]);
            for (int64_t t = 0; t < T; ++t) {
                const float * xt = xr + t * K;
                float         a  = 0.0f;
                for (int64_t i = 0; i < K; ++i) {
                    a += (float) u[i] * xt[i];
                }
                acc[t * 16 + r] = (a - 128.0f * sum_x[t]) * sc;
            }
        }
        return;
    }
    const q4::fitq_code & c      = q4::fitq_codes()[m.code];
    const float           centre = (float) c.centre256 / 256.0f;
    const int64_t         tiles  = K / 16;
    const uint32_t *      band   = m.streams + (s0 / 16) * tiles * c.W;
    uint8_t               q[256];
    for (int64_t j = 0; j < tiles; ++j) {
        q4::fitq_decode_ring(c, band + j * c.W, 256, q);
        tile16(q, xr + j * 16, K, T, acc);
    }
    for (int64_t t = 0; t < T; ++t) {
        const float bias = centre * sum_x[t];
        float *     at   = acc + t * 16;
        for (int r = 0; r < 16; ++r) {
            at[r] = (at[r] - bias) * (m.unit * q4::cpu::k_fp16(m.s_row[s0 + r]));
        }
    }
}

void fitq_finish_out(const q4::fitq_mat & m, const std::vector<fitq_run> & runs, const float * yt, int64_t T,
                     float * y, int64_t ys) {
    std::vector<float> blk((size_t) std::max<int64_t>(m.rot_out, 1));
    for (const fitq_run & r : runs) {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t o0 = 0; o0 < r.n; o0 += m.rot_out) {
                const int64_t bn = std::min<int64_t>(m.rot_out, r.n - o0);
                for (int64_t i = 0; i < bn; ++i) {
                    blk[(size_t) i] = yt[(size_t) ((r.v0 + o0 + i) * T + t)];
                }
                if (m.rot_out > 1) {
                    q4::fitq_had(blk.data(), bn, m.rot_out);
                }
                for (int64_t i = 0; i < bn; ++i) {
                    float v = blk[(size_t) i];
                    if (m.out_signs != nullptr && fitq_sign_set(m.out_signs, r.s0 + o0 + i)) {
                        v = -v;
                    }
                    y[t * ys + r.v0 + o0 + i] = v;
                }
            }
        }
    }
}

void run_fitq_jobs(const q4::model & m, int il, const q4_lane_job * jobs, size_t n_jobs, const float * x_cur,
                   int32_t k0, float * out, q4::thread_pool * pool) {
    const q4::hparams &        hp     = m.hp();
    const q4::layer_tensors &  lw     = m.w().layers[(size_t) il];
    const int64_t              E      = (int64_t) hp.n_embd;
    const int64_t              n_ff   = (int64_t) hp.n_ff_exp[(size_t) il];
    const bool                 merged = lw.ffn_gate_up_exps != nullptr;
    const q4::fitq_side &      sd_dn  = *lw.ffn_down_exps->fq;
    const q4::cpu::lane &      ln     = q4::cpu::default_lane();
    q4::cpu::fitq_tile16_fn    tile16 = ln.k.fitq_tile16;

    int32_t total_slots = 0;
    for (size_t j = 0; j < n_jobs; ++j) {
        total_slots = std::max(total_slots, jobs[j].out_pos + jobs[j].n_slots);
    }
    if (total_slots <= 0) {
        return;
    }

    auto par_run = [&](int64_t n, const std::function<void(int64_t, int64_t)> & fn) {
        if (pool != nullptr && pool->size() > 1 && n > 1) {
            pool->parallel_for(n, fn, 1);
        } else {
            fn(0, n);
        }
    };

    // --- Stage 1: gate_up (or separate gate + up) across all jobs ---
    struct band_work {
        size_t  job;
        int     which;  // 0: gate_up / gate, 1: up
        int64_t v0, s0;
    };

    std::vector<q4::fitq_mat>           m_gu(n_jobs), m_up(merged ? 0 : n_jobs), m_dn(n_jobs);
    std::vector<std::vector<fitq_run>>  runs_gu(n_jobs), runs_up(merged ? 0 : n_jobs), runs_dn(n_jobs);
    std::vector<float>                  xr_gu((size_t) total_slots * (size_t) E);
    std::vector<float>                  sx_gu((size_t) total_slots);
    std::vector<float>                  xr_up(merged ? 0 : (size_t) total_slots * (size_t) E);
    std::vector<float>                  sx_up(merged ? 0 : (size_t) total_slots);
    std::vector<std::vector<float>>     yt_gu(n_jobs), yt_up(merged ? 0 : n_jobs), yt_dn(n_jobs);
    std::vector<band_work>              bw_gu;

    const q4::fitq_side & sd_g = merged ? *lw.ffn_gate_up_exps->fq : *lw.ffn_gate_exps->fq;
    const q4::fitq_side * sd_u = merged ? nullptr : lw.ffn_up_exps->fq;

    for (size_t j = 0; j < n_jobs; ++j) {
        const q4_lane_job & jb = jobs[j];
        const size_t        e  = (size_t) jb.expert;
        m_gu[j]                = rebase_fitq_mat(sd_g.mats[e], merged ? jb.gate_up : jb.gate);
        runs_gu[j]             = fitq_runs_of(sd_g, m_gu[j]);
        const int64_t vg       = sd_g.view_rows();
        yt_gu[j].resize((size_t) (vg * jb.n_slots));
        for (const fitq_run & r : runs_gu[j]) {
            for (int64_t i = 0; i < r.n; i += 16) {
                bw_gu.push_back({j, 0, r.v0 + i, r.s0 + i});
            }
        }
        if (!merged) {
            m_up[j]    = rebase_fitq_mat(sd_u->mats[e], jb.up);
            runs_up[j] = fitq_runs_of(*sd_u, m_up[j]);
            const int64_t vu = sd_u->view_rows();
            yt_up[j].resize((size_t) (vu * jb.n_slots));
            for (const fitq_run & r : runs_up[j]) {
                for (int64_t i = 0; i < r.n; i += 16) {
                    bw_gu.push_back({j, 1, r.v0 + i, r.s0 + i});
                }
            }
        }
        m_dn[j]    = rebase_fitq_mat(sd_dn.mats[e], jb.down);
        runs_dn[j] = fitq_runs_of(sd_dn, m_dn[j]);
        yt_dn[j].resize((size_t) (sd_dn.view_rows() * jb.n_slots));
    }

    par_run((int64_t) n_jobs, [&](int64_t a, int64_t b) {
        for (int64_t j = a; j < b; ++j) {
            const q4_lane_job & jb = jobs[(size_t) j];
            fitq_rotate_rows(sd_g, m_gu[(size_t) j], x_cur, E, jb.slots, k0, jb.n_slots,
                             xr_gu.data() + (int64_t) jb.out_pos * E, sx_gu.data() + jb.out_pos);
            if (!merged) {
                fitq_rotate_rows(*sd_u, m_up[(size_t) j], x_cur, E, jb.slots, k0, jb.n_slots,
                                 xr_up.data() + (int64_t) jb.out_pos * E, sx_up.data() + jb.out_pos);
            }
        }
    });

    par_run((int64_t) bw_gu.size(), [&](int64_t a, int64_t b) {
        std::vector<float> acc;
        for (int64_t k = a; k < b; ++k) {
            const band_work &   w  = bw_gu[(size_t) k];
            const q4_lane_job & jb = jobs[w.job];
            const int64_t       T  = jb.n_slots;
            if ((int64_t) acc.size() < T * 16) {
                acc.resize((size_t) (T * 16));
            }
            const q4::fitq_mat & mat = w.which == 0 ? m_gu[w.job] : m_up[w.job];
            const float *        xr  = (w.which == 0 ? xr_gu.data() : xr_up.data()) + (int64_t) jb.out_pos * E;
            const float *        sx  = (w.which == 0 ? sx_gu.data() : sx_up.data()) + jb.out_pos;
            fitq_band_fast(mat, w.s0, xr, sx, T, tile16, acc.data());
            float * yt = w.which == 0 ? yt_gu[w.job].data() : yt_up[w.job].data();
            for (int r = 0; r < 16; ++r) {
                for (int64_t t = 0; t < T; ++t) {
                    yt[(size_t) ((w.v0 + r) * T + t)] = acc[(size_t) (t * 16 + r)];
                }
            }
        }
    });

    // --- Stage 2: output Hadamard + SwiGLU + rotate input for down ---
    std::vector<float> act((size_t) total_slots * (size_t) n_ff);
    std::vector<float> xr_dn((size_t) total_slots * (size_t) n_ff);
    std::vector<float> sx_dn((size_t) total_slots);

    par_run((int64_t) n_jobs, [&](int64_t a, int64_t b) {
        std::vector<float> gu_buf;
        for (int64_t j = a; j < b; ++j) {
            const q4_lane_job & jb = jobs[(size_t) j];
            const int64_t       T  = jb.n_slots;
            gu_buf.resize((size_t) (T * 2 * n_ff));
            if (merged) {
                fitq_finish_out(m_gu[(size_t) j], runs_gu[(size_t) j], yt_gu[(size_t) j].data(), T, gu_buf.data(),
                                2 * n_ff);
            } else {
                fitq_finish_out(m_gu[(size_t) j], runs_gu[(size_t) j], yt_gu[(size_t) j].data(), T, gu_buf.data(),
                                2 * n_ff);
                fitq_finish_out(m_up[(size_t) j], runs_up[(size_t) j], yt_up[(size_t) j].data(), T,
                                gu_buf.data() + n_ff, 2 * n_ff);
            }
            float * aj = act.data() + (int64_t) jb.out_pos * n_ff;
            for (int64_t t = 0; t < T; ++t) {
                const float * g = gu_buf.data() + t * 2 * n_ff;
                const float * u = g + n_ff;
                float *       o = aj + t * n_ff;
                for (int64_t i = 0; i < n_ff; ++i) {
                    o[i] = q4x_silu(g[i]) * u[i];
                }
            }
            fitq_rotate_rows(sd_dn, m_dn[(size_t) j], aj, n_ff, nullptr, 1, jb.n_slots,
                             xr_dn.data() + (int64_t) jb.out_pos * n_ff, sx_dn.data() + jb.out_pos);
        }
    });

    // --- Stage 3: down projection across all jobs ---
    std::vector<band_work> bw_dn;
    for (size_t j = 0; j < n_jobs; ++j) {
        for (const fitq_run & r : runs_dn[j]) {
            for (int64_t i = 0; i < r.n; i += 16) {
                bw_dn.push_back({j, 0, r.v0 + i, r.s0 + i});
            }
        }
    }

    par_run((int64_t) bw_dn.size(), [&](int64_t a, int64_t b) {
        std::vector<float> acc;
        for (int64_t k = a; k < b; ++k) {
            const band_work &   w  = bw_dn[(size_t) k];
            const q4_lane_job & jb = jobs[w.job];
            const int64_t       T  = jb.n_slots;
            if ((int64_t) acc.size() < T * 16) {
                acc.resize((size_t) (T * 16));
            }
            fitq_band_fast(m_dn[w.job], w.s0, xr_dn.data() + (int64_t) jb.out_pos * n_ff, sx_dn.data() + jb.out_pos, T,
                           tile16, acc.data());
            float * yt = yt_dn[w.job].data();
            for (int r = 0; r < 16; ++r) {
                for (int64_t t = 0; t < T; ++t) {
                    yt[(size_t) ((w.v0 + r) * T + t)] = acc[(size_t) (t * 16 + r)];
                }
            }
        }
    });

    par_run((int64_t) n_jobs, [&](int64_t a, int64_t b) {
        for (int64_t j = a; j < b; ++j) {
            const q4_lane_job & jb = jobs[(size_t) j];
            fitq_finish_out(m_dn[(size_t) j], runs_dn[(size_t) j], yt_dn[(size_t) j].data(), jb.n_slots,
                            out + (int64_t) jb.out_pos * E, E);
        }
    });
}

// Fast AVX-512 / SIMD path for repacked FITQ IMMA experts in pinned RAM:
// Rotates + quantizes each unique input token once per layer (when signs are shared), dispatches 128-row IMMA slabs
// directly to lane.k.fitq_imma_slab with fused output Hadamard + sign epilogue, using reusable scratch (zero mallocs).
struct fitq_imma_scratch {
    std::vector<float>        rot_tmp;
    std::vector<float>        act_row;
    std::vector<uint8_t>      tok_used;
    std::vector<int8_t>       xq127_tok, xq63_tok;
    std::vector<float>        xamax_tok;
    std::vector<int32_t>      xsum127_tok, xsum63_tok;
    std::vector<int8_t>       xq_gu, xq_dn;
    std::vector<float>        xamax_gu, xamax_dn;
    std::vector<int32_t>      xsum_gu, xsum_dn;
    std::vector<int32_t>      acc_gu;
    std::vector<float>        gu_out, dn_out;
    std::vector<int32_t>      tok_first, tok_at, tok_pos;
    std::vector<float>        tok_w;
    std::vector<q4::fitq_mat> m_gu, m_up, m_dn;
    std::vector<int32_t>      job_qmax_gu, job_qmax_up, job_qmax_dn;
    struct slab_work {
        size_t  job;
        int     half;  // -1: full 128 rows, 0/1: 64-row half-slab
        int32_t ob, sb;
        int32_t t0, tn;
    };
    std::vector<slab_work>    sw_gu, sw_dn;
};

float fitq_centre_of(int code) {
    static constexpr float c[7] = {32347.0f / 256.0f, 32347.0f / 256.0f, 32347.0f / 256.0f, 5376.0f / 256.0f,
                                   7296.0f / 256.0f,  29312.0f / 256.0f, 28800.0f / 256.0f};
    return (code >= 0 && code < 7) ? c[code] : 128.0f;
}

int fitq_words_of(int code) {
    static constexpr int w[7] = {16, 20, 24, 28, 32, 40, 48};
    return (code >= 0 && code < 7) ? w[code] : 64;
}

void fitq_rot_quant_row(const q4::fitq_side & s, const uint32_t * in_signs, int64_t K, int64_t rot_in,
                        const float * src, float * tmp, int8_t * q127, int32_t & sum127, int8_t * q63, int32_t & sum63,
                        float & amax_out) {
    for (int64_t i = 0; i < K; ++i) {
        float v = s.in_perm.empty() ? src[i] : src[s.in_perm[(size_t) i]];
        if (in_signs != nullptr && fitq_sign_set(in_signs, i)) {
            v = -v;
        }
        tmp[i] = v;
    }
    if (rot_in > 1) {
        q4::fitq_had(tmp, K, rot_in);
    }
    float amax = 0.0f;
    for (int64_t i = 0; i < K; ++i) {
        const float a = std::fabs(tmp[i]);
        if (a > amax) {
            amax = a;
        }
    }
    amax_out = amax;
    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        if (q127 != nullptr) {
            std::memset(q127, 0, (size_t) K);
            sum127 = 0;
        }
        if (q63 != nullptr) {
            std::memset(q63, 0, (size_t) K);
            sum63 = 0;
        }
        return;
    }
    if (q127 != nullptr) {
        const float sc = 127.0f / amax;
        int32_t     sm = 0;
        for (int64_t i = 0; i < K; ++i) {
            const float v = tmp[i] * sc;
            int32_t     q = (int32_t) (v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            q             = q > 127 ? 127 : (q < -127 ? -127 : q);
            q127[i]       = (int8_t) q;
            sm += q;
        }
        sum127 = sm;
    }
    if (q63 != nullptr) {
        const float sc = 63.0f / amax;
        int32_t     sm = 0;
        for (int64_t i = 0; i < K; ++i) {
            const float v = tmp[i] * sc;
            int32_t     q = (int32_t) (v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            q             = q > 63 ? 63 : (q < -63 ? -63 : q);
            q63[i]        = (int8_t) q;
            sm += q;
        }
        sum63 = sm;
    }
}

void fitq_imma_finish_slab(const q4::fitq_mat & m, int32_t sb, int32_t ob, int32_t T_s, const int32_t * acc,
                           const float * xamax, const int32_t * xsum, float qmax, float * dst, int64_t dst_stride,
                           q4::cpu::fitq_imma_finish_fn fn) {
    const float      centre = fitq_centre_of(m.code);
    const float      u_inv  = (m.code >= 0 ? m.unit : 1.0f) / qmax;
    const uint16_t * srw    = m.s_row + (size_t) sb * 128u;
    const uint32_t * osg    = m.rot_out > 1 ? m.out_signs : nullptr;
    if (fn != nullptr) {
        fn(acc, srw, osg, (int64_t) sb * 128, m.rot_out, centre, u_inv, T_s, xamax, xsum, dst + (size_t) ob * 128u,
           dst_stride);
        return;
    }
    float row_sc[128];
    for (int r = 0; r < 128; ++r) {
        row_sc[r] = u_inv * q4::cpu::k_fp16(srw[r]);
    }
    float z[128];
    for (int32_t t = 0; t < T_s; ++t) {
        const int32_t * at = acc + (size_t) t * 128u;
        const float     cx = centre * (float) xsum[t];
        const float     ax = xamax[t];
        for (int r = 0; r < 128; ++r) {
            z[r] = ((float) at[r] - cx) * (ax * row_sc[r]);
        }
        if (m.rot_out > 1) {
            q4::fitq_had(z, 128, m.rot_out);
        }
        float * out_r = dst + (size_t) t * (size_t) dst_stride + (size_t) ob * 128u;
        if (osg != nullptr) {
            const int64_t sr0 = (int64_t) sb * 128;
            for (int r = 0; r < 128; ++r) {
                out_r[r] = fitq_sign_set(osg, sr0 + r) ? -z[r] : z[r];
            }
        } else {
            std::memcpy(out_r, z, 128u * sizeof(float));
        }
    }
}

void run_fitq_imma_jobs(const q4::model & m, int il, const q4_lane_job * jobs, size_t n_jobs, const float * x_cur,
                        int32_t T_step, int32_t k0, float * out, q4::thread_pool * pool, const float * slot_wts,
                        float * y_accum) {
    const q4::hparams &       hp     = m.hp();
    const q4::layer_tensors & lw     = m.w().layers[(size_t) il];
    const int64_t             E      = (int64_t) hp.n_embd;
    const int64_t             n_ff   = (int64_t) hp.n_ff_exp[(size_t) il];
    const bool                merged = lw.ffn_gate_up_exps != nullptr;
    const q4::fitq_side &     sd_g   = merged ? *lw.ffn_gate_up_exps->fq : *lw.ffn_gate_exps->fq;
    const q4::fitq_side *     sd_u   = merged ? nullptr : lw.ffn_up_exps->fq;
    const q4::fitq_side &     sd_dn  = *lw.ffn_down_exps->fq;
    const q4::cpu::lane &           ln       = q4::cpu::default_lane();
    q4::cpu::fitq_imma_slab_fn      slab_fn  = ln.k.fitq_imma_slab;
    q4::cpu::fitq_rot_quant_fn      rot_fn   = ln.k.fitq_rot_quant;
    q4::cpu::fitq_swiglu_rot_quant_fn swg_fn = ln.k.fitq_swiglu_rot_quant;
    q4::cpu::fitq_imma_finish_fn    fin_fn   = ln.k.fitq_imma_finish;
    if (slab_fn == nullptr || !merged) {
        if (out != nullptr) {
            run_fitq_jobs(m, il, jobs, n_jobs, x_cur, k0, out, pool);
        }
        return;
    }

    int32_t total_slots = 0;
    for (size_t j = 0; j < n_jobs; ++j) {
        total_slots = std::max(total_slots, jobs[j].out_pos + jobs[j].n_slots);
    }
    if (total_slots <= 0) {
        return;
    }

    static thread_local fitq_imma_scratch sc_tls;
    fitq_imma_scratch &                   sc = sc_tls;
    sc.m_gu.resize(n_jobs);
    sc.m_dn.resize(n_jobs);
    sc.job_qmax_gu.resize(n_jobs);
    sc.job_qmax_dn.resize(n_jobs);
    sc.sw_gu.clear();
    sc.sw_dn.clear();

    bool need_127 = false, need_63 = false;
    bool shared_signs = true;
    const uint32_t * sg0      = nullptr;
    const uint32_t * sg0_orig = nullptr;
    int64_t          rot_in0  = 1;
    for (size_t j = 0; j < n_jobs; ++j) {
        const q4_lane_job & jb = jobs[j];
        const size_t        e  = (size_t) jb.expert;
        sc.m_gu[j]             = rebase_fitq_mat(sd_g.mats[e], jb.gate_up);
        sc.m_dn[j]             = rebase_fitq_mat(sd_dn.mats[e], jb.down);
        const int cg           = sc.m_gu[j].code;
        const int cd           = sc.m_dn[j].code;
        sc.job_qmax_gu[j]      = (cg == 3 || cg == 4) ? 127 : 63;
        sc.job_qmax_dn[j]      = (cd == 3 || cd == 4) ? 127 : 63;
        need_127               = need_127 || (sc.job_qmax_gu[j] == 127);
        need_63                = need_63 || (sc.job_qmax_gu[j] == 63);
        if (j == 0) {
            sg0      = sc.m_gu[j].in_signs;
            sg0_orig = sd_g.mats[e].in_signs;
            rot_in0  = sc.m_gu[j].rot_in;
        } else if (sd_g.mats[e].in_signs != sg0_orig || sc.m_gu[j].rot_in != rot_in0) {
            shared_signs = false;
        }
        const int32_t n_sl_gu  = (int32_t) (sd_g.view_rows() / 128);
        const bool    split_gu = (n_jobs * (size_t) n_sl_gu) < 24u && jb.n_slots <= 16;
        const int32_t bt_step  = T_step > 8 ? 32 : 16;
        for (int32_t bt = 0; bt < jb.n_slots; bt += bt_step) {
            const int32_t btn = std::min<int32_t>(bt_step, jb.n_slots - bt);
            for (int32_t ob = 0; ob < n_sl_gu; ++ob) {
                const int32_t sb = sd_g.rows_map.empty() ? ob : (int32_t) sd_g.rows_map[(size_t) ob];
                if (split_gu) {
                    sc.sw_gu.push_back({j, 0, ob, sb, bt, btn});
                    sc.sw_gu.push_back({j, 1, ob, sb, bt, btn});
                } else {
                    sc.sw_gu.push_back({j, -1, ob, sb, bt, btn});
                }
            }
        }
        const int32_t n_sl_dn = (int32_t) (sd_dn.view_rows() / 128);
        for (int32_t bt = 0; bt < jb.n_slots; bt += bt_step) {
            const int32_t btn = std::min<int32_t>(bt_step, jb.n_slots - bt);
            for (int32_t ob = 0; ob < n_sl_dn; ++ob) {
                const int32_t sb = sd_dn.rows_map.empty() ? ob : (int32_t) sd_dn.rows_map[(size_t) ob];
                sc.sw_dn.push_back({j, -1, ob, sb, bt, btn});
            }
        }
    }
    if (T_step > 8) {
        std::sort(sc.sw_gu.begin(), sc.sw_gu.end(), [](const fitq_imma_scratch::slab_work & a, const fitq_imma_scratch::slab_work & b) {
            return a.tn > b.tn;
        });
        std::sort(sc.sw_dn.begin(), sc.sw_dn.end(), [](const fitq_imma_scratch::slab_work & a, const fitq_imma_scratch::slab_work & b) {
            return a.tn > b.tn;
        });
    }
    (void) sd_u;

    auto par_run = [&](int64_t n, const std::function<void(int64_t, int64_t)> & fn, int64_t min_chunk = 1) {
        if (pool != nullptr && pool->size() > 1 && n > 1) {
            pool->parallel_for(n, fn, min_chunk);
        } else {
            fn(0, n);
        }
    };

    const size_t pre_slots = (T_step > 8) ? std::max<size_t>((size_t) total_slots, 2048u) : (size_t) total_slots;
    if (sc.xq_gu.capacity() < pre_slots * (size_t) E) {
        sc.xq_gu.reserve(pre_slots * (size_t) E);
        sc.gu_out.reserve(pre_slots * (size_t) (2 * n_ff));
        sc.xq_dn.reserve(pre_slots * (size_t) n_ff);
        sc.dn_out.reserve(pre_slots * (size_t) E);
    }
    sc.rot_tmp.resize((size_t) std::max(E, n_ff));
    sc.xq_gu.resize((size_t) total_slots * (size_t) E);
    sc.xamax_gu.resize((size_t) total_slots);
    sc.xsum_gu.resize((size_t) total_slots);
    sc.gu_out.resize((size_t) total_slots * (size_t) (2 * n_ff));

    // Rotate + quantize unique tokens once when all experts share in_signs (standard Qwen4 FITQ), then gather per job
    if (shared_signs && T_step > 0) {
        sc.xamax_tok.resize((size_t) T_step);
        if (need_127) {
            sc.xq127_tok.resize((size_t) T_step * (size_t) E);
            sc.xsum127_tok.resize((size_t) T_step);
        }
        if (need_63) {
            sc.xq63_tok.resize((size_t) T_step * (size_t) E);
            sc.xsum63_tok.resize((size_t) T_step);
        }
        // Track which token indices [0..T_step-1] are actually referenced by CPU jobs
        sc.tok_used.assign((size_t) T_step, 0u);
        for (size_t j = 0; j < n_jobs; ++j) {
            for (int32_t q = 0; q < jobs[j].n_slots; ++q) {
                const int32_t tok = jobs[j].slots[q] / k0;
                if (tok >= 0 && tok < T_step) {
                    sc.tok_used[(size_t) tok] = 1u;
                }
            }
        }
        const int32_t * ip_g = sd_g.in_perm.empty() ? nullptr : sd_g.in_perm.data();
        auto do_rot_tok = [&](int64_t a, int64_t b) {
            float              rot_stack[4096];
            std::vector<float> rot_big;
            float *            rtmp = (E <= 4096) ? rot_stack : (rot_big.resize((size_t) E), rot_big.data());
            for (int64_t t = a; t < b; ++t) {
                if (sc.tok_used[(size_t) t] == 0u) {
                    continue;
                }
                int32_t  s127 = 0, s63 = 0;
                int8_t * q127 = need_127 ? (sc.xq127_tok.data() + (size_t) t * (size_t) E) : nullptr;
                int8_t * q63  = need_63 ? (sc.xq63_tok.data() + (size_t) t * (size_t) E) : nullptr;
                if (rot_fn != nullptr) {
                    rot_fn(x_cur + (size_t) t * (size_t) E, sg0, ip_g, E, rot_in0, rtmp, q127, &s127, q63, &s63,
                           &sc.xamax_tok[(size_t) t]);
                } else {
                    fitq_rot_quant_row(sd_g, sg0, E, rot_in0, x_cur + (size_t) t * (size_t) E, rtmp, q127, s127, q63,
                                       s63, sc.xamax_tok[(size_t) t]);
                }
                if (need_127) sc.xsum127_tok[(size_t) t] = s127;
                if (need_63)  sc.xsum63_tok[(size_t) t]  = s63;
            }
        };
        if (T_step > 8 && pool != nullptr && pool->size() > 1) {
            par_run(T_step, do_rot_tok, 4);
        } else {
            do_rot_tok(0, T_step);
        }
        auto do_gather_jobs = [&](int64_t a, int64_t b) {
            for (int64_t j = a; j < b; ++j) {
                const q4_lane_job & jb   = jobs[j];
                const bool          q127 = sc.job_qmax_gu[(size_t) j] == 127;
                const int8_t *      srcq = q127 ? sc.xq127_tok.data() : sc.xq63_tok.data();
                const int32_t *     srcs = q127 ? sc.xsum127_tok.data() : sc.xsum63_tok.data();
                for (int32_t q = 0; q < jb.n_slots; ++q) {
                    const int32_t tok = jb.slots[q] / k0;
                    const int32_t dst = jb.out_pos + q;
                    std::memcpy(sc.xq_gu.data() + (size_t) dst * (size_t) E, srcq + (size_t) tok * (size_t) E,
                                (size_t) E);
                    sc.xamax_gu[(size_t) dst] = sc.xamax_tok[(size_t) tok];
                    sc.xsum_gu[(size_t) dst]  = srcs[(size_t) tok];
                }
            }
        };
        if (total_slots > 32 && n_jobs > 1 && pool != nullptr && pool->size() > 1) {
            par_run((int64_t) n_jobs, do_gather_jobs, 1);
        } else {
            do_gather_jobs(0, (int64_t) n_jobs);
        }
    } else {
        const int32_t * ip_g = sd_g.in_perm.empty() ? nullptr : sd_g.in_perm.data();
        auto do_rot_jobs = [&](int64_t a, int64_t b) {
            float              rot_stack[4096];
            std::vector<float> rot_big;
            float *            rtmp = (E <= 4096) ? rot_stack : (rot_big.resize((size_t) E), rot_big.data());
            for (int64_t j = a; j < b; ++j) {
                const q4_lane_job & jb   = jobs[j];
                const bool          q127 = sc.job_qmax_gu[(size_t) j] == 127;
                for (int32_t q = 0; q < jb.n_slots; ++q) {
                    const int32_t tok   = jb.slots[q] / k0;
                    const int32_t dst   = jb.out_pos + q;
                    int32_t       s127  = 0, s63 = 0;
                    int8_t *      dst_q = sc.xq_gu.data() + (size_t) dst * (size_t) E;
                    if (rot_fn != nullptr) {
                        rot_fn(x_cur + (size_t) tok * (size_t) E, sc.m_gu[(size_t) j].in_signs, ip_g, E,
                               sc.m_gu[(size_t) j].rot_in, rtmp, q127 ? dst_q : nullptr, &s127, q127 ? nullptr : dst_q,
                               &s63, &sc.xamax_gu[(size_t) dst]);
                    } else {
                        fitq_rot_quant_row(sd_g, sc.m_gu[(size_t) j].in_signs, E, sc.m_gu[(size_t) j].rot_in,
                                           x_cur + (size_t) tok * (size_t) E, rtmp, q127 ? dst_q : nullptr, s127,
                                           q127 ? nullptr : dst_q, s63, sc.xamax_gu[(size_t) dst]);
                    }
                    sc.xsum_gu[(size_t) dst] = q127 ? s127 : s63;
                }
            }
        };
        if (total_slots > 8 && n_jobs > 1 && pool != nullptr && pool->size() > 1) {
            par_run((int64_t) n_jobs, do_rot_jobs, 1);
        } else {
            do_rot_jobs(0, (int64_t) n_jobs);
        }
    }

    // Pass 1: gate_up slabs (or 64-row half-slabs when n_jobs is small so all cores stay busy)
    const int32_t n_sl_gu0 = (int32_t) (sd_g.view_rows() / 128);
    const bool    split_gu = !sc.sw_gu.empty() && sc.sw_gu[0].half >= 0;
    if (split_gu) {
        sc.acc_gu.resize((size_t) total_slots * (size_t) (2 * n_ff));
    }
    par_run((int64_t) sc.sw_gu.size(), [&](int64_t a, int64_t b) {
        int32_t acc_buf[32 * 128];
        for (int64_t k = a; k < b; ++k) {
            const auto &         w        = sc.sw_gu[(size_t) k];
            const q4_lane_job &  jb       = jobs[w.job];
            const q4::fitq_mat & mt       = sc.m_gu[w.job];
            const int32_t        T_s      = w.tn;
            const int32_t        pos0     = jb.out_pos + w.t0;
            const int            W        = fitq_words_of(mt.code);
            const uint32_t *     payload  = mt.code >= 0 ? mt.streams : reinterpret_cast<const uint32_t *>(mt.u8);
            const size_t         slab_u32 = (size_t) (E / 64) * (size_t) (W / 4) * 128u;
            const uint32_t *     slab_p   = payload + (size_t) w.sb * slab_u32;
            if (w.half >= 0) {
                int32_t * acc = sc.acc_gu.data() + ((size_t) jb.out_pos * (size_t) n_sl_gu0 + (size_t) w.ob * (size_t) T_s) * 128u;
                slab_fn(slab_p, mt.code, (int) E, sc.xq_gu.data() + (size_t) pos0 * (size_t) E, T_s, acc, w.half);
            } else {
                slab_fn(slab_p, mt.code, (int) E, sc.xq_gu.data() + (size_t) pos0 * (size_t) E, T_s, acc_buf, -1);
                fitq_imma_finish_slab(mt, w.sb, w.ob, T_s, acc_buf, sc.xamax_gu.data() + pos0,
                                      sc.xsum_gu.data() + pos0, (float) sc.job_qmax_gu[w.job],
                                      sc.gu_out.data() + (size_t) pos0 * (size_t) (2 * n_ff), 2 * n_ff, fin_fn);
            }
        }
    });
    // Bridge: (fused finish_slab when split_gu) + SwiGLU + rotate/quantize inputs for down projection (parallelized
    // across all slots when total_slots >= 2 so small T<=8 decode batches never stall on single-threaded finish/bridge)
    sc.xq_dn.resize((size_t) total_slots * (size_t) n_ff);
    sc.xamax_dn.resize((size_t) total_slots);
    sc.xsum_dn.resize((size_t) total_slots);
    const int32_t * ip_dn = sd_dn.in_perm.empty() ? nullptr : sd_dn.in_perm.data();
    if (split_gu) {
        auto do_fin_bridge = [&](int64_t a, int64_t b) {
            float              gu_stack[4096];
            float              rot_stack[4096];
            float              act_stack[4096];
            std::vector<float> gu_big, rot_big, act_big;
            float * gu_buf = (2 * n_ff <= 4096) ? gu_stack : (gu_big.resize((size_t) (2 * n_ff)), gu_big.data());
            float * rtmp   = (n_ff <= 4096) ? rot_stack : (rot_big.resize((size_t) n_ff), rot_big.data());
            float * atmp =
                swg_fn != nullptr ? nullptr : ((n_ff <= 4096) ? act_stack : (act_big.resize((size_t) n_ff), act_big.data()));
            for (int64_t s = a; s < b; ++s) {
                // Find job j owning slot s (n_jobs <= 3 when split_gu is true -> linear scan is 1-3 iterations)
                size_t j = 0;
                while (j + 1 < n_jobs && (int32_t) s >= jobs[j].out_pos + jobs[j].n_slots) {
                    ++j;
                }
                const q4_lane_job &  jb   = jobs[j];
                const q4::fitq_mat & mt   = sc.m_gu[j];
                const int32_t        q    = (int32_t) s - jb.out_pos;
                const int32_t        T_s  = jb.n_slots;
                const int32_t        pos  = (int32_t) s;
                const float          qmg  = (float) sc.job_qmax_gu[j];
                for (int32_t ob = 0; ob < n_sl_gu0; ++ob) {
                    const int32_t   sb  = sd_g.rows_map.empty() ? ob : (int32_t) sd_g.rows_map[(size_t) ob];
                    const int32_t * acc = sc.acc_gu.data() +
                                          (((size_t) jb.out_pos * (size_t) n_sl_gu0 + (size_t) ob * (size_t) T_s + (size_t) q) *
                                           128u);
                    fitq_imma_finish_slab(mt, sb, ob, 1, acc, sc.xamax_gu.data() + pos, sc.xsum_gu.data() + pos, qmg,
                                          gu_buf, 2 * n_ff, fin_fn);
                }
                const float * g     = gu_buf;
                const float * u     = gu_buf + n_ff;
                const bool    q127  = sc.job_qmax_dn[j] == 127;
                int32_t       s127  = 0, s63 = 0;
                int8_t *      dst_q = sc.xq_dn.data() + (size_t) pos * (size_t) n_ff;
                if (swg_fn != nullptr) {
                    swg_fn(g, u, sc.m_dn[j].in_signs, ip_dn, n_ff, sc.m_dn[j].rot_in, rtmp, q127 ? dst_q : nullptr,
                           &s127, q127 ? nullptr : dst_q, &s63, &sc.xamax_dn[(size_t) pos]);
                } else {
                    for (int64_t i = 0; i < n_ff; ++i) {
                        atmp[i] = q4x_silu(g[i]) * u[i];
                    }
                    fitq_rot_quant_row(sd_dn, sc.m_dn[j].in_signs, n_ff, sc.m_dn[j].rot_in, atmp, rtmp,
                                       q127 ? dst_q : nullptr, s127, q127 ? nullptr : dst_q, s63,
                                       sc.xamax_dn[(size_t) pos]);
                }
                sc.xsum_dn[(size_t) pos] = q127 ? s127 : s63;
            }
        };
        if (total_slots > 8 && pool != nullptr && pool->size() > 1) {
            par_run((int64_t) total_slots, do_fin_bridge, 1);
        } else {
            do_fin_bridge(0, (int64_t) total_slots);
        }
    } else {
        auto do_bridge = [&](int64_t a, int64_t b) {
            float              rot_stack[4096];
            float              act_stack[4096];
            std::vector<float> rot_big, act_big;
            float *            rtmp = (n_ff <= 4096) ? rot_stack : (rot_big.resize((size_t) n_ff), rot_big.data());
            float *            atmp =
                swg_fn != nullptr ? nullptr : ((n_ff <= 4096) ? act_stack : (act_big.resize((size_t) n_ff), act_big.data()));
            for (int64_t j = a; j < b; ++j) {
                const q4_lane_job & jb   = jobs[j];
                const bool          q127 = sc.job_qmax_dn[(size_t) j] == 127;
                for (int32_t q = 0; q < jb.n_slots; ++q) {
                    const int32_t pos   = jb.out_pos + q;
                    const float * g     = sc.gu_out.data() + (size_t) pos * (size_t) (2 * n_ff);
                    const float * u     = g + n_ff;
                    int32_t       s127  = 0, s63 = 0;
                    int8_t *      dst_q = sc.xq_dn.data() + (size_t) pos * (size_t) n_ff;
                    if (swg_fn != nullptr) {
                        swg_fn(g, u, sc.m_dn[(size_t) j].in_signs, ip_dn, n_ff, sc.m_dn[(size_t) j].rot_in, rtmp,
                               q127 ? dst_q : nullptr, &s127, q127 ? nullptr : dst_q, &s63, &sc.xamax_dn[(size_t) pos]);
                    } else {
                        for (int64_t i = 0; i < n_ff; ++i) {
                            atmp[i] = q4x_silu(g[i]) * u[i];
                        }
                        fitq_rot_quant_row(sd_dn, sc.m_dn[(size_t) j].in_signs, n_ff, sc.m_dn[(size_t) j].rot_in, atmp,
                                           rtmp, q127 ? dst_q : nullptr, s127, q127 ? nullptr : dst_q, s63,
                                           sc.xamax_dn[(size_t) pos]);
                    }
                    sc.xsum_dn[(size_t) pos] = q127 ? s127 : s63;
                }
            }
        };
        if (total_slots > 8 && n_jobs >= 2 && pool != nullptr && pool->size() > 1) {
            par_run((int64_t) n_jobs, do_bridge, 1);
        } else {
            do_bridge(0, (int64_t) n_jobs);
        }
    }

    float * dn_out_ptr = out;
    if (dn_out_ptr == nullptr) {
        sc.dn_out.resize((size_t) total_slots * (size_t) E);
        dn_out_ptr = sc.dn_out.data();
    }

    // Pass 2: down slabs -> fused output Hadamard + sign -> dn_out_ptr[slot][E]
    par_run((int64_t) sc.sw_dn.size(), [&](int64_t a, int64_t b) {
        int32_t acc_buf[32 * 128];
        for (int64_t k = a; k < b; ++k) {
            const auto &        w        = sc.sw_dn[(size_t) k];
            const q4_lane_job & jb       = jobs[w.job];
            const q4::fitq_mat & mt      = sc.m_dn[w.job];
            const int32_t       T_s      = w.tn;
            const int32_t       pos0     = jb.out_pos + w.t0;
            const int           W        = fitq_words_of(mt.code);
            const uint32_t *    payload  = mt.code >= 0 ? mt.streams : reinterpret_cast<const uint32_t *>(mt.u8);
            const size_t        slab_u32 = (size_t) (n_ff / 64) * (size_t) (W / 4) * 128u;
            const uint32_t *    slab_p   = payload + (size_t) w.sb * slab_u32;
            slab_fn(slab_p, mt.code, (int) n_ff, sc.xq_dn.data() + (size_t) pos0 * (size_t) n_ff, T_s, acc_buf, -1);
            fitq_imma_finish_slab(mt, w.sb, w.ob, T_s, acc_buf, sc.xamax_dn.data() + pos0,
                                  sc.xsum_dn.data() + pos0, (float) sc.job_qmax_dn[w.job],
                                  dn_out_ptr + (size_t) pos0 * (size_t) E, E, fin_fn);
        }
    });

    // Optional weighted accumulation into y_accum[T_step][E] (eliminates per-slot scatter & reduces PCIe H2D to T rows)
    if (y_accum != nullptr && slot_wts != nullptr && T_step > 0) {
        sc.tok_first.assign((size_t) T_step + 1u, 0);
        for (size_t j = 0; j < n_jobs; ++j) {
            for (int32_t q = 0; q < jobs[j].n_slots; ++q) {
                const int32_t tok = jobs[j].slots[q] / k0;
                if (tok >= 0 && tok < T_step) {
                    ++sc.tok_first[(size_t) tok + 1u];
                }
            }
        }
        for (int32_t t = 0; t < T_step; ++t) {
            sc.tok_first[(size_t) t + 1u] += sc.tok_first[(size_t) t];
        }
        const int32_t n_acc = sc.tok_first[(size_t) T_step];
        sc.tok_at.assign(sc.tok_first.begin(), sc.tok_first.end() - 1);
        sc.tok_pos.resize((size_t) n_acc);
        sc.tok_w.resize((size_t) n_acc);
        for (size_t j = 0; j < n_jobs; ++j) {
            const q4_lane_job & jb = jobs[j];
            for (int32_t q = 0; q < jb.n_slots; ++q) {
                const int32_t s   = jb.slots[q];
                const int32_t tok = s / k0;
                if (tok >= 0 && tok < T_step) {
                    const int32_t idx         = sc.tok_at[(size_t) tok]++;
                    sc.tok_pos[(size_t) idx]  = jb.out_pos + q;
                    sc.tok_w[(size_t) idx]    = slot_wts[s];
                }
            }
        }
        auto do_accum = [&](int64_t a, int64_t b) {
            for (int64_t t = a; t < b; ++t) {
                float *       yt = y_accum + (size_t) t * (size_t) E;
                const int32_t i0 = sc.tok_first[(size_t) t];
                const int32_t i1 = sc.tok_first[(size_t) t + 1u];
                if (i0 == i1) {
                    std::memset(yt, 0, (size_t) E * sizeof(float));
                    continue;
                }
                {
                    const float * src = dn_out_ptr + (size_t) sc.tok_pos[(size_t) i0] * (size_t) E;
                    const float   w0  = sc.tok_w[(size_t) i0];
                    for (int64_t c = 0; c < E; ++c) {
                        yt[c] = src[c] * w0;
                    }
                }
                for (int32_t idx = i0 + 1; idx < i1; ++idx) {
                    const float * src = dn_out_ptr + (size_t) sc.tok_pos[(size_t) idx] * (size_t) E;
                    const float   wj  = sc.tok_w[(size_t) idx];
                    for (int64_t c = 0; c < E; ++c) {
                        yt[c] += src[c] * wj;
                    }
                }
            }
        };
        if (T_step > 8 && pool != nullptr && pool->size() > 1) {
            par_run(T_step, do_accum, 4);
        } else {
            do_accum(0, T_step);
        }
    }
}

void run_exl3_jobs(const q4::model & m, int il, const q4_lane_job * jobs, size_t n_jobs, const float * x_cur,
                   int32_t k0, float * out, q4::thread_pool * pool) {
    const q4::hparams &       hp     = m.hp();
    const q4::layer_tensors & lw     = m.w().layers[(size_t) il];
    const int64_t             E      = (int64_t) hp.n_embd;
    const int64_t             n_ff   = (int64_t) hp.n_ff_exp[(size_t) il];
    const bool                merged = lw.ffn_gate_up_exps != nullptr;
    auto                      par    = [&](int64_t n, const std::function<void(int64_t, int64_t)> & fn) {
        if (pool != nullptr && pool->size() > 1 && n > 1) {
            pool->parallel_for(n, fn, 1);
        } else {
            fn(0, n);
        }
    };
    std::vector<float> x_in, gu, act;
    for (size_t j = 0; j < n_jobs; ++j) {
        const q4_lane_job & jb = jobs[j];
        const int64_t       T  = jb.n_slots;
        x_in.resize((size_t) (T * E));
        for (int64_t q = 0; q < T; ++q) {
            const float * src = x_cur + (int64_t) (jb.slots[q] / k0) * E;
            std::copy(src, src + E, x_in.data() + q * E);
        }
        gu.resize((size_t) (T * 2 * n_ff));
        act.resize((size_t) (T * n_ff));
        auto slice_exl3 = [&](const q4::gguf_tensor & orig, const uint8_t * ptr, q4::exl3_side & sd_out) {
            q4::gguf_tensor t = orig;
            sd_out            = *orig.x3;
            sd_out.suh        = orig.x3->suh + (uint64_t) jb.expert * (uint64_t) orig.ne[0];
            sd_out.svh        = orig.x3->svh + (uint64_t) jb.expert * (uint64_t) orig.ne[1];
            t.x3              = &sd_out;
            t.ne[2]           = 1;
            if (ptr != nullptr) {
                t.data = ptr;
            } else {
                t.data = orig.data + (uint64_t) jb.expert * q4::exl3_slice_bytes(orig.x3->K, orig.ne[0], orig.ne[1]);
            }
            return t;
        };
        q4::exl3_side sd_g, sd_u, sd_d;
        if (merged) {
            const q4::gguf_tensor tg = slice_exl3(*lw.ffn_gate_up_exps, jb.gate_up, sd_g);
            q4::exl3_matmul_parts(tg, 0, x_in.data(), E, T, gu.data(), 2 * n_ff, par);
        } else {
            const q4::gguf_tensor tg = slice_exl3(*lw.ffn_gate_exps, jb.gate, sd_g);
            const q4::gguf_tensor tu = slice_exl3(*lw.ffn_up_exps, jb.up, sd_u);
            q4::exl3_matmul_parts(tg, 0, x_in.data(), E, T, gu.data(), 2 * n_ff, par);
            q4::exl3_matmul_parts(tu, 0, x_in.data(), E, T, gu.data() + n_ff, 2 * n_ff, par);
        }
        for (int64_t q = 0; q < T; ++q) {
            const float * g = gu.data() + q * 2 * n_ff;
            const float * u = g + n_ff;
            float *       a = act.data() + q * n_ff;
            for (int64_t i = 0; i < n_ff; ++i) {
                a[i] = q4x_silu(g[i]) * u[i];
            }
        }
        const q4::gguf_tensor td = slice_exl3(*lw.ffn_down_exps, jb.down, sd_d);
        q4::exl3_matmul_parts(td, 0, act.data(), n_ff, T, out + (int64_t) jb.out_pos * E, E, par);
    }
}

void run_gguf_jobs(const q4::model & m, int il, const q4w_layer & L_host, const q4_lane_job * jobs, size_t n_jobs,
                   const float * x_cur, int32_t T, int32_t k0, float * out, q4::thread_pool * pool, bool fast) {
    const q4::hparams & hp     = m.hp();
    const int64_t       E      = (int64_t) hp.n_embd;
    const int64_t       n_ff   = (int64_t) hp.n_ff_exp[(size_t) il];
    const bool          merged = L_host.gate_up_exps.data != nullptr || L_host.gate_up_exps.n_out > 0;

    if (!fast) {
        std::vector<float> x_in;
        for (size_t j = 0; j < n_jobs; ++j) {
            const q4_lane_job & jb = jobs[j];
            q4_lane_layer       ll{};
            ll.n_ff = (int32_t) n_ff;
            if (merged) {
                ll.gate_up               = L_host.gate_up_exps;
                ll.gate_up.data          = jb.gate_up;
                ll.gate_up.experts       = nullptr;
                ll.gate_up.expert_stride = 0;
            } else {
                ll.gate               = L_host.gate_exps;
                ll.gate.data          = jb.gate;
                ll.gate.experts       = nullptr;
                ll.gate.expert_stride = 0;
                ll.up                 = L_host.up_exps;
                ll.up.data            = jb.up;
                ll.up.experts         = nullptr;
                ll.up.expert_stride   = 0;
            }
            ll.down               = L_host.down_exps;
            ll.down.data          = jb.down;
            ll.down.experts       = nullptr;
            ll.down.expert_stride = 0;

            x_in.resize((size_t) ((int64_t) jb.n_slots * E));
            for (int32_t q = 0; q < jb.n_slots; ++q) {
                const float * src = x_cur + (int64_t) (jb.slots[q] / k0) * E;
                std::copy(src, src + E, x_in.data() + (int64_t) q * E);
            }
            q4_lane_expert_rows(ll, 0, x_in.data(), E, jb.n_slots, out + (int64_t) jb.out_pos * E, E, pool, 1);
        }
        return;
    }

    int32_t total_slots = 0;
    for (size_t j = 0; j < n_jobs; ++j) {
        total_slots = std::max(total_slots, jobs[j].out_pos + jobs[j].n_slots);
    }
    if (total_slots <= 0) {
        return;
    }

    const q4::cpu::lane & ln     = q4::cpu::default_lane();
    const uint32_t        g_type = merged ? L_host.gate_up_exps.type : L_host.gate_exps.type;
    const uint32_t        u_type = merged ? L_host.gate_up_exps.type : L_host.up_exps.type;
    const uint32_t        d_type = L_host.down_exps.type;
    const uint64_t        g_rb   = q4::row_bytes(g_type, E);
    const uint64_t        u_rb   = q4::row_bytes(u_type, E);
    const uint64_t        d_rb   = q4::row_bytes(d_type, n_ff);
    const q4::cpu::act_format g_fmt = q4::cpu::has_kernels(g_type) ? q4::cpu::act_format_of(g_type) : q4::cpu::act_format::f32;
    const q4::cpu::act_format u_fmt = q4::cpu::has_kernels(u_type) ? q4::cpu::act_format_of(u_type) : q4::cpu::act_format::f32;
    const q4::cpu::act_format d_fmt = q4::cpu::has_kernels(d_type) ? q4::cpu::act_format_of(d_type) : q4::cpu::act_format::f32;

    q4::cpu::act_rows ax_g, ax_u;
    ax_g.set(ln, g_fmt, x_cur, E, T, E, pool);
    if (u_fmt != g_fmt) {
        ax_u.set(ln, u_fmt, x_cur, E, T, E, pool);
    }
    const q4::cpu::act_rows & ax_u_ref = (u_fmt == g_fmt) ? ax_g : ax_u;

    std::vector<float> act((size_t) total_slots * (size_t) n_ff);
    const int64_t      up_work = (int64_t) n_jobs * n_ff;
    auto               do_up   = [&](int64_t a, int64_t b) {
        for (int64_t wi = a; wi < b; ++wi) {
            const size_t        j  = (size_t) (wi / n_ff);
            const int64_t       i  = wi % n_ff;
            const q4_lane_job & jb = jobs[j];
            const uint8_t *     gr = (merged ? jb.gate_up : jb.gate) + (uint64_t) i * g_rb;
            const uint8_t *     ur = merged ? (jb.gate_up + (uint64_t) (i + n_ff) * u_rb) : (jb.up + (uint64_t) i * u_rb);
            for (int32_t q = 0; q < jb.n_slots; ++q) {
                const int32_t tok = jb.slots[q] / k0;
                const float   gv  = q4::cpu::vec_dot(ln, g_type, gr, ax_g.row(tok), E);
                const float   uv  = q4::cpu::vec_dot(ln, u_type, ur, ax_u_ref.row(tok), E);
                act[(size_t) (jb.out_pos + q) * (size_t) n_ff + (size_t) i] = q4x_silu(gv) * uv;
            }
        }
    };
    if (pool != nullptr && pool->size() > 1 && up_work > 1) {
        pool->parallel_for(up_work, do_up, 4);
    } else {
        do_up(0, up_work);
    }

    q4::cpu::act_rows ax_d;
    ax_d.set(ln, d_fmt, act.data(), n_ff, total_slots, n_ff, pool);
    const int64_t dn_work = (int64_t) n_jobs * E;
    auto          do_dn   = [&](int64_t a, int64_t b) {
        for (int64_t wi = a; wi < b; ++wi) {
            const size_t        j  = (size_t) (wi / E);
            const int64_t       r  = wi % E;
            const q4_lane_job & jb = jobs[j];
            const uint8_t *     dr = jb.down + (uint64_t) r * d_rb;
            for (int32_t q = 0; q < jb.n_slots; ++q) {
                out[(size_t) (jb.out_pos + q) * (size_t) E + (size_t) r] =
                    q4::cpu::vec_dot(ln, d_type, dr, ax_d.row(jb.out_pos + q), n_ff);
            }
        }
    };
    if (pool != nullptr && pool->size() > 1 && dn_work > 1) {
        pool->parallel_for(dn_work, do_dn, 4);
    } else {
        do_dn(0, dn_work);
    }
}

}  // namespace

bool q4_lane_layer_supported(const q4::model & m, int il, bool allow_approx) {
    const q4::hparams & hp = m.hp();
    if (il < 0 || (size_t) il >= m.w().layers.size() || (size_t) il >= hp.n_ff_exp.size() ||
        hp.n_ff_exp[(size_t) il] == 0) {
        return false;
    }
    const q4::layer_tensors & lw = m.w().layers[(size_t) il];
    if (lw.ffn_down_exps == nullptr) {
        return false;
    }
    const bool merged = lw.ffn_gate_up_exps != nullptr;
    if (!merged && (lw.ffn_gate_exps == nullptr || lw.ffn_up_exps == nullptr)) {
        return false;
    }
    const uint32_t dt = lw.ffn_down_exps->type;
    if (q4::is_fitq_type(dt)) {
        if (!allow_approx || lw.ffn_down_exps->fq == nullptr || lw.ffn_down_exps->fq->mats.size() < hp.n_expert) {
            return false;
        }
        if (merged) {
            return q4::is_fitq_type(lw.ffn_gate_up_exps->type) && lw.ffn_gate_up_exps->fq != nullptr &&
                   lw.ffn_gate_up_exps->fq->mats.size() >= hp.n_expert;
        }
        return q4::is_fitq_type(lw.ffn_gate_exps->type) && q4::is_fitq_type(lw.ffn_up_exps->type) &&
               lw.ffn_gate_exps->fq != nullptr && lw.ffn_up_exps->fq != nullptr &&
               lw.ffn_gate_exps->fq->mats.size() >= hp.n_expert && lw.ffn_up_exps->fq->mats.size() >= hp.n_expert;
    }
    if (q4::is_exl3_type(dt)) {
        if (!allow_approx || lw.ffn_down_exps->x3 == nullptr) {
            return false;
        }
        if (merged) {
            return q4::is_exl3_type(lw.ffn_gate_up_exps->type) && lw.ffn_gate_up_exps->x3 != nullptr;
        }
        return q4::is_exl3_type(lw.ffn_gate_exps->type) && q4::is_exl3_type(lw.ffn_up_exps->type) &&
               lw.ffn_gate_exps->x3 != nullptr && lw.ffn_up_exps->x3 != nullptr;
    }
    if (!q4::quant_can_dequantize(dt)) {
        return false;
    }
    if (merged) {
        return q4::quant_can_dequantize(lw.ffn_gate_up_exps->type);
    }
    return q4::quant_can_dequantize(lw.ffn_gate_exps->type) && q4::quant_can_dequantize(lw.ffn_up_exps->type);
}

void q4_lane_run_jobs(const q4::model & m, int il, const q4w_layer & L_host, const q4_lane_job * jobs, size_t n_jobs,
                      const float * x_cur, int32_t T, int32_t k0, float * out, q4::thread_pool * pool, bool fast,
                      bool fitq_imma, const float * slot_wts, float * y_accum) {
    if (n_jobs == 0 || T <= 0 || jobs == nullptr || x_cur == nullptr || (out == nullptr && y_accum == nullptr)) {
        return;
    }
    const q4::layer_tensors & lw = m.w().layers[(size_t) il];
    const uint32_t            dt = lw.ffn_down_exps->type;
    if (q4::is_fitq_type(dt)) {
        if (fitq_imma) {
            run_fitq_imma_jobs(m, il, jobs, n_jobs, x_cur, T, k0, out, pool, slot_wts, y_accum);
        } else if (out != nullptr) {
            run_fitq_jobs(m, il, jobs, n_jobs, x_cur, k0, out, pool);
        }
    } else if (q4::is_exl3_type(dt)) {
        if (out != nullptr) {
            run_exl3_jobs(m, il, jobs, n_jobs, x_cur, k0, out, pool);
        }
    } else if (out != nullptr) {
        run_gguf_jobs(m, il, L_host, jobs, n_jobs, x_cur, T, k0, out, pool, fast);
    }
}

struct q4_lane_async::impl {
    std::thread                      worker;
    std::mutex                       mtx;
    std::condition_variable          cv_start;
    std::condition_variable          cv_done;
    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<uint64_t> done_gen{0};
    alignas(64) std::atomic<bool>     worker_sleeping{false};
    alignas(64) std::atomic<bool>     caller_sleeping{false};
    std::atomic<bool>                 stop{false};
    q4_lane_task                      task{};
    std::exception_ptr                err;

    void loop(int pin_cpu) {
        if (pin_cpu >= 0) {
            std::string why;
            q4::os::set_thread_affinity(q4::os::cpu_list{pin_cpu}, &why);
        }
        uint64_t seen = 0;
        for (;;) {
            uint64_t g = gen.load(std::memory_order_acquire);
            if (g == seen && !stop.load(std::memory_order_relaxed)) {
                for (int sp = 0; sp < 32768; ++sp) {
                    Q4_LANE_PAUSE();
                    g = gen.load(std::memory_order_acquire);
                    if (g != seen || stop.load(std::memory_order_relaxed)) {
                        break;
                    }
                }
            }
            if (g == seen && !stop.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mtx);
                worker_sleeping.store(true, std::memory_order_seq_cst);
                cv_start.wait(lk, [&] {
                    return stop.load(std::memory_order_seq_cst) ||
                           gen.load(std::memory_order_seq_cst) != seen;
                });
                worker_sleeping.store(false, std::memory_order_relaxed);
                g = gen.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire)) {
                return;
            }
            seen = g;
            err  = nullptr;
            try {
                q4_lane_run_jobs(*task.m, task.il, *task.L_host, task.jobs, task.n_jobs, task.x_cur, task.T, task.k0,
                                 task.out, task.pool, task.fast, task.fitq_imma, task.slot_wts, task.y_accum);
            } catch (...) {
                err = std::current_exception();
            }
            done_gen.store(seen, std::memory_order_seq_cst);
            if (caller_sleeping.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mtx);
                cv_done.notify_one();
            }
        }
    }
};

q4_lane_async::q4_lane_async(int pin_cpu) : p_(new impl) {
    p_->worker = std::thread([this, pin_cpu] { p_->loop(pin_cpu); });
}

q4_lane_async::~q4_lane_async() {
    if (!p_) {
        return;
    }
    p_->stop.store(true, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
    }
    p_->cv_start.notify_all();
    if (p_->worker.joinable()) {
        p_->worker.join();
    }
}

void q4_lane_async::start(const q4_lane_task & task) {
    p_->task            = task;
    p_->err             = nullptr;
    const uint64_t next = p_->gen.load(std::memory_order_relaxed) + 1u;
    p_->gen.store(next, std::memory_order_seq_cst);
    if (p_->worker_sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->cv_start.notify_one();
    }
}

void q4_lane_async::wait() {
    const uint64_t target = p_->gen.load(std::memory_order_relaxed);
    if (p_->done_gen.load(std::memory_order_acquire) != target) {
        for (int sp = 0; sp < 32768; ++sp) {
            if (p_->done_gen.load(std::memory_order_acquire) == target) {
                break;
            }
            Q4_LANE_PAUSE();
        }
    }
    if (p_->done_gen.load(std::memory_order_acquire) != target) {
        std::unique_lock<std::mutex> lk(p_->mtx);
        p_->caller_sleeping.store(true, std::memory_order_seq_cst);
        p_->cv_done.wait(lk, [&] { return p_->done_gen.load(std::memory_order_seq_cst) == target; });
        p_->caller_sleeping.store(false, std::memory_order_relaxed);
    }
    if (p_->err) {
        std::exception_ptr e = p_->err;
        p_->err              = nullptr;
        std::rethrow_exception(e);
    }
}

void q4_lane_async::wait_nothrow() noexcept {
    try {
        wait();
    } catch (...) {
    }
}
