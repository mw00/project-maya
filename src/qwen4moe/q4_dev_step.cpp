// Project Maya - qwen4moe
//
// q4_dev_step.cpp - the host side of a GPU step (q4_dev_step.h): the record layout, the RoPE rows and positions,
// the cells, the PLE n-gram hash and the step builder; the state and KV layouts and the page bookkeeping; the event
// wait of q4_dev.h. The RoPE and hash arithmetic are copies of the CPU reference's (q4_ref.cpp), compiled with the
// same flags (q4_core: -ffp-contract=off), so that the host rows are the reference's bits.

#include "q4_dev_step.h"

#include "q4_dev.h"
#include "q4_dev_ple.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_kvarn.h"
#include "q4_quant.h"
#include "q4_rope_math.h"
#include "q4_threads.h"

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#        define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#    endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <thread>

namespace {

constexpr float k_pi = 3.14159265358979323846f;  // as q4_ref.cpp

[[noreturn]] void fail(const std::string & msg) {
    throw q4::error("q4_dev_step: " + msg);
}

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

// whether any layer in [0, n_layer_all) is a QSA layer: the pools exist
bool has_qsa(const q4::hparams & hp) {
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        if (hp.is_qsa(il)) {
            return true;
        }
    }
    return false;
}

}  // namespace

// ================================================================================================================
// the record layout

q4_step_layout q4_step_plan(const q4_step_dims & d) {
    if (d.T_cap < 1 || d.T_cap > (1 << 20)) {
        fail("the step capacity " + std::to_string(d.T_cap) + " is out of range");
    }
    if (d.n_rot < 0 || d.n_rot % 2 != 0 || d.n_embd < 1 || d.hc_dim < 0 || d.kpool < 0) {
        fail("the step dimensions are not usable");
    }
    q4_step_layout L;
    L.dims      = d;
    L.pools_cap = d.kpool > 0 ? (d.T_cap + d.kpool - 1) / d.kpool : 0;

    uint64_t   at   = q4_step_header_bytes;
    const auto area = [&](uint64_t bytes) {
        at                 = align_up(at, 16);
        const uint64_t off = at;
        at += bytes;
        return off;
    };
    const uint64_t T = (uint64_t) d.T_cap, E = (uint64_t) d.n_embd, R = (uint64_t) d.n_rot;
    const uint64_t off_tok       = area(T * 4);
    const uint64_t off_pin       = area(T * 16);
    const uint64_t off_rope      = area(T * R * 4);
    const uint64_t off_rope_pool = area((uint64_t) L.pools_cap * R * 4);
    const uint64_t off_embd      = area(d.embd ? T * E * 4 : 0);
    const uint64_t off_ple       = area(d.ple ? T * E * 4 : 0);
    const uint64_t off_out       = area(T * 4);
    const uint64_t off_mtp_h     = area(d.mtp ? (uint64_t) d.hc_dim * 4 : 0);
    const uint64_t off_mtp_embd  = area(d.mtp_embd ? T * E * 4 : 0);
    const uint64_t bytes         = align_up(at, 16);
    if (bytes > (uint64_t) std::numeric_limits<uint32_t>::max()) {
        fail("a step record of " + std::to_string(bytes) + " bytes does not fit 32-bit offsets");
    }
    L.off_tok       = (uint32_t) off_tok;
    L.off_pin       = (uint32_t) off_pin;
    L.off_rope      = (uint32_t) off_rope;
    L.off_rope_pool = (uint32_t) off_rope_pool;
    L.off_embd      = (uint32_t) off_embd;
    L.off_ple       = (uint32_t) off_ple;
    L.off_out       = (uint32_t) off_out;
    L.off_mtp_h     = (uint32_t) off_mtp_h;
    L.off_mtp_embd  = (uint32_t) off_mtp_embd;
    L.bytes         = (uint32_t) bytes;
    return L;
}

// ================================================================================================================
// RoPE

// The reference's rope block (q4_ref.cpp:407-451), statement for statement.
q4_rope_params q4_rope_params_of(const q4::model & m) {
    const q4::hparams & hp = m.hp();
    q4_rope_params      rp;
    {
        std::string order = "tyxz";
        m.file().get(hp.arch + ".rope.section_order", order);
        if (order == "zyxt") {
            rp.zyxt = true;
        } else if (order != "tyxz") {
            fail("unknown rope section order \"" + order + "\"");
        }
    }
    const int n_dims = (int) hp.n_rot;
    rp.n_rot         = n_dims;
    for (int i = 0; i < 4; ++i) {
        rp.sec[i] = hp.rope_sections[i];
    }
    rp.sect_dims = rp.sec[0] + rp.sec[1] + rp.sec[2] + rp.sec[3];
    if (n_dims <= 0 || n_dims % 2 != 0 || rp.sect_dims <= 0) {
        fail("the rotary geometry is not usable");
    }
    const float freq_base = hp.rope_freq_base;
    rp.freq_scale = hp.rope_scale_type == q4::rope_scaling::none ? 1.0f : hp.rope_freq_scale;
    rp.ext_factor = hp.yarn_ext_factor >= 0.0f ? hp.yarn_ext_factor
                                               : (hp.rope_scale_type == q4::rope_scaling::yarn ? 1.0f : 0.0f);
    float af = hp.yarn_attn_factor;
    if (rp.ext_factor != 0.0f) {
        const float factor = 1.0f / rp.freq_scale;
        af = factor <= 1.0f ? 1.0f : (0.1f * q4r_log(factor) + 1.0f);
        af *= 1.0f / (1.0f + 0.1f * q4r_log(factor));
    }
    rp.attn_factor = af * hp.rope_attn_factor;
    rp.theta_scale = q4r_pow(freq_base, -2.0f / (float) n_dims);
    const int   n_ctx_orig = (int) (hp.n_ctx_orig_yarn != 0 ? hp.n_ctx_orig_yarn : hp.n_ctx_train);
    const float ln_base    = q4r_log(freq_base);
    const auto  corr_dim   = [&](float n_rot) {
        return (float) n_dims * q4r_log((float) n_ctx_orig / (n_rot * 2 * k_pi)) / (2 * ln_base);
    };
    const float start = std::floor(corr_dim(hp.yarn_beta_fast));
    const float end   = std::ceil(corr_dim(hp.yarn_beta_slow));
    rp.corr_dims[0]   = std::max(0.0f, start);
    rp.corr_dims[1]   = std::min((float) (n_dims - 1), end);
    return rp;
}

// The reference's rope_cache (q4_ref.cpp:692-728), statement for statement.
void q4_rope_row(const q4_rope_params & rp, const int32_t p[4], float * row) {
    float th_t = (float) p[0];
    float th_h = (float) p[1];
    float th_w = (float) p[2];
    float th_e = (float) p[3];
    for (int64_t i0 = 0; i0 < rp.n_rot; i0 += 2) {
        const int sector = (int) ((i0 / 2) % rp.sect_dims);
        float     theta;
        if (sector % 3 == 1 && sector < 3 * rp.sec[1]) {
            theta = th_h;
        } else if (sector % 3 == 2 && sector < 3 * rp.sec[2]) {
            theta = th_w;
        } else if (sector % 3 == 0 && sector < 3 * rp.sec[0]) {
            theta = th_t;
        } else {
            theta = th_e;
        }
        const float theta_extrap = theta;
        const float theta_interp = rp.freq_scale * theta_extrap;
        float       th           = theta_interp;
        float       mscale       = rp.attn_factor;
        if (rp.ext_factor != 0.0f) {
            const int   ii   = (int) i0;
            const float y    = ((float) (ii / 2) - rp.corr_dims[0]) / std::max(0.001f, rp.corr_dims[1] - rp.corr_dims[0]);
            const float ramp = 1 - std::min(1.0f, std::max(0.0f, y));
            const float mix  = ramp * rp.ext_factor;
            th = theta_interp * (1 - mix) + theta_extrap * mix;
            mscale *= 1.0f + 0.1f * q4r_log(1.0f / rp.freq_scale);
        }
        row[i0 + 0] = q4r_cos(th) * mscale;
        row[i0 + 1] = q4r_sin(th) * mscale;

        th_t *= rp.theta_scale;
        th_w *= rp.theta_scale;
        th_h *= rp.theta_scale;
        th_e *= rp.theta_scale;
    }
}

// The reference's rope_apply (q4_ref.cpp:731-743).
void q4_rope_rotate(const float * row, int32_t n_rot, float * x) {
    const int64_t half = n_rot / 2;
    for (int64_t ic = 0; ic < half; ++ic) {
        const float c  = row[2 * ic + 0];
        const float s  = row[2 * ic + 1];
        const float x0 = x[ic];
        const float x1 = x[ic + half];
        x[ic]        = x0 * c - x1 * s;
        x[ic + half] = x0 * s + x1 * c;
    }
}

void q4_input_pos(const q4_rope_params & rp, bool embd_row, const int32_t pin[4], int32_t prope[4]) {
    if (embd_row && rp.zyxt) {
        prope[0] = pin[3];
        prope[1] = pin[1];
        prope[2] = pin[2];
        prope[3] = pin[0];
    } else {
        for (int i = 0; i < 4; ++i) {
            prope[i] = pin[i];
        }
    }
}

// ================================================================================================================
// cells

int32_t q4_cells::tok_le(int64_t p) const {
    auto it = std::upper_bound(c_.begin(), c_.end(), p, [](int64_t v, const q4_cell & c) { return v < c.t; });
    if (it == c_.begin()) {
        return -1;
    }
    return (it - 1)->tok;
}

void q4_cells::push(const q4_cell & c) {
    if (!c_.empty() && c.t < c_.back().t) {
        fail("cell position " + std::to_string(c.t) + " comes before " + std::to_string(c_.back().t));
    }
    c_.push_back(c);
}

void q4_cells::truncate(int64_t n) {
    if (n < 0) {
        n = 0;
    }
    if ((size_t) n < c_.size()) {
        c_.resize((size_t) n);
    }
}

// ================================================================================================================
// PLE rows

q4_ple_params q4_ple_params_of(const q4::model & m) {
    const q4::hparams & hp = m.hp();
    q4_ple_params       pp;
    if (!hp.has_ple()) {
        return pp;
    }
    pp.ngram    = (int32_t) hp.ple_ngram_size;
    pp.per_gram = (int32_t) hp.ple_heads_per_ngram;
    pp.n_heads  = (int32_t) hp.ple_n_heads;
    pp.head_dim = (int32_t) hp.ple_head_dim;
    pp.eos      = (int32_t) hp.ple_eos_token_id;
    pp.embd_tok = hp.ple_image_token_id != 0 ? (int32_t) hp.ple_image_token_id : (int32_t) hp.ple_eos_token_id;
    if (pp.ngram < 2 || pp.per_gram < 1 || pp.n_heads != (pp.ngram - 1) * pp.per_gram ||
        hp.ple_multipliers.size() < (size_t) pp.ngram || hp.ple_head_offsets.size() < (size_t) pp.n_heads ||
        hp.ple_head_vocab_sizes.size() < (size_t) pp.n_heads) {
        fail("the PLE hash parameters are not usable");
    }
    pp.mult.assign(hp.ple_multipliers.begin(), hp.ple_multipliers.begin() + pp.ngram);
    pp.offset.assign(hp.ple_head_offsets.begin(), hp.ple_head_offsets.begin() + pp.n_heads);
    pp.vocab.assign(hp.ple_head_vocab_sizes.begin(), hp.ple_head_vocab_sizes.begin() + pp.n_heads);
    for (uint32_t v : pp.vocab) {
        if (v == 0) {
            fail("a PLE head has an empty vocabulary");
        }
    }
    if ((int64_t) pp.n_heads * pp.head_dim != (int64_t) hp.n_embd) {
        fail("the PLE heads do not cover the embedding");
    }
    const q4::gguf_tensor * tab = m.w().ple_tok_embd;
    if (tab == nullptr || tab->ne[0] != pp.head_dim) {
        fail("the PLE table does not match its head size");
    }
    pp.n_rows = (uint64_t) tab->nrows();
    return pp;
}

// q4_ref.cpp:884-895: the rows of heads (n - 2)*per_gram + g for n = 2 .. ngram
void q4_ple_hash(const q4_ple_params & pp, const int64_t * ctx, uint32_t * rows) {
    for (int64_t n = 2; n <= pp.ngram; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * pp.mult[0];
        for (int64_t j = 1; j < n; ++j) {
            mixed ^= (uint64_t) ctx[j] * pp.mult[(size_t) j];
        }
        const int64_t base = (n - 2) * pp.per_gram;
        for (int64_t g = 0; g < pp.per_gram; ++g) {
            const int64_t  h   = base + g;
            const uint64_t row = mixed % (uint64_t) pp.vocab[(size_t) h] + (uint64_t) pp.offset[(size_t) h];
            if (row >= pp.n_rows || row > (uint64_t) std::numeric_limits<int32_t>::max()) {
                fail("PLE row " + std::to_string(row) + " is outside the table (" + std::to_string(pp.n_rows) +
                     " rows)");
            }
            rows[h] = (uint32_t) row;
        }
    }
}

namespace {

void q4_ple_rows_range(const q4_ple_params & pp, const q4_cells & cells, int64_t n0, bool by_order, int64_t b,
                       int64_t e, uint32_t * rows) {
    int64_t              ctx_stack[16];
    std::vector<int64_t> ctx_heap;
    int64_t *            ctx = ctx_stack;
    if (pp.ngram > 16) {
        ctx_heap.resize((size_t) pp.ngram);
        ctx = ctx_heap.data();
    }
    for (int64_t i = b; i < e; ++i) {
        const q4_cell & ci   = cells[n0 + i];
        const auto      pred = [&](int32_t s) -> int32_t {
            int64_t p;
            if (by_order) {
                const int64_t k = i - s;
                p = k >= 0 ? (int64_t) cells[n0 + k].t : (int64_t) cells[n0].t + k;
            } else {
                p = (int64_t) ci.t - s;
            }
            return p >= 0 ? cells.tok_le(p) : -1;
        };
        q4_ple_window(pp, ci.tok, pred, ctx);
        q4_ple_hash(pp, ctx, rows + i * pp.n_heads);
    }
}

}  // namespace

void q4_ple_rows(const q4_ple_params & pp, const q4_cells & cells, int64_t T, bool by_order, uint32_t * rows) {
    if (pp.n_heads == 0 || T <= 0) {
        return;
    }
    const int64_t n0 = cells.size() - T;
    if (n0 < 0) {
        fail("q4_ple_rows: fewer cells than inputs");
    }
    q4_ple_rows_range(pp, cells, n0, by_order, 0, T, rows);
}

void q4_ple_rows_next(const q4_ple_params & pp, const q4_cells & cells, int32_t tok, uint32_t * rows) {
    if (pp.n_heads == 0) {
        return;
    }
    const int64_t        pos = (int64_t) cells.pos_max() + 1;
    std::vector<int64_t> ctx((size_t) pp.ngram);
    const auto           pred = [&](int32_t s) -> int32_t {
        const int64_t p = pos - s;
        return p >= 0 ? cells.tok_le(p) : -1;
    };
    q4_ple_window(pp, tok, pred, ctx.data());
    q4_ple_hash(pp, ctx.data(), rows);
}

// ================================================================================================================
// the step builder

q4_step_builder::q4_step_builder(const q4::model & m, int32_t T_cap, bool mtp, const q4_step_options & opt,
                                 q4_ple_cache * ple) :
    m_(m),
    opt_(opt),
    ple_(ple) {
    const q4::hparams & hp = m.hp();
    rp_                    = q4_rope_params_of(m);
    pp_                    = q4_ple_params_of(m);
    kpool_                 = has_qsa(hp) ? (int32_t) hp.kpool : 0;
    if (pp_.n_heads > 0) {
        tab_ = q4_ple_table_of(m);  // once; the no-cache path of build reuses it
        if (ple_ != nullptr) {
            const q4_ple_table & c = ple_->table();
            if (c.data != tab_.data || c.fitq != tab_.fitq || c.n_rows != tab_.n_rows ||
                c.row_bytes != tab_.row_bytes || c.type != tab_.type || c.head_dim != tab_.head_dim ||
                c.has_scale != tab_.has_scale || std::memcmp(&c.scale, &tab_.scale, sizeof(float)) != 0) {
                fail("the PLE cache was made for another table");
            }
        }
        if (ple_ == nullptr) {
            prefault_.start(tab_);  // every row of every step comes from the mapping: have it in memory
        }
    }
    if (opt_.n_slots < 0) {
        fail("n_slots " + std::to_string(opt_.n_slots));
    }
    q4_step_dims d;
    d.T_cap  = T_cap;
    d.n_rot  = rp_.n_rot;
    d.n_embd = (int32_t) hp.n_embd;
    d.hc_dim = (int32_t) hp.hc_dim();
    d.kpool  = kpool_;
    d.embd     = true;
    d.ple      = pp_.n_heads > 0;
    d.mtp      = mtp;
    d.mtp_embd = opt_.mtp_tok_rows && opt_.tok_rows && m_.w().mtp_tok_embd != nullptr &&
                 m_.w().mtp_tok_embd != m_.w().tok_embd;
    lay_       = q4_step_plan(d);
}

namespace {

// writes n bytes of data at off and zeroes the rest of the area (cap bytes)
void put_area(uint8_t * rec, uint32_t off, const void * data, size_t n, size_t cap, bool zero_tail = true) {
    if (n > 0 && rec + off != data) {
        std::memcpy(rec + off, data, n);
    }
    if (zero_tail && cap > n) {
        std::memset(rec + off + n, 0, cap - n);
    }
}

}  // namespace

q4_step q4_step_builder::build(q4_cells & cells, const q4_step_input & in, uint8_t * rec, bool defer_ple,
                               bool compact) {
    const q4::hparams & hp    = m_.hp();
    const int64_t       T     = in.T;
    const int64_t       E     = hp.n_embd;
    const int64_t       Tcap  = lay_.dims.T_cap;
    const int32_t       n_rot = rp_.n_rot;
    const bool          embd  = in.embd != nullptr;

    // ---- input checks, before anything changes
    if (T < 1 || T > Tcap) {
        fail("a step of " + std::to_string(T) + " inputs (capacity " + std::to_string(Tcap) + ")");
    }
    if ((in.tokens != nullptr) == embd) {
        fail("give either tokens or embedding rows");
    }
    if (embd && in.pos == nullptr) {
        fail("embedding rows need explicit positions");
    }
    if (in.n_out < 0 || in.n_out > T) {
        fail("n_out " + std::to_string(in.n_out) + " for a step of " + std::to_string(T) + " inputs");
    }
    if (in.out != nullptr) {
        for (int32_t i = 0; i < in.n_out; ++i) {
            if (in.out[i] < 0 || in.out[i] >= T || (i > 0 && in.out[i] <= in.out[i - 1])) {
                fail("the output rows must be ascending inputs of the step");
            }
        }
    }
    if (rec == nullptr || (reinterpret_cast<uintptr_t>(rec) & 15) != 0) {
        fail("the record must be 16-byte aligned");
    }
    if (in.slot < 0 || (opt_.n_slots > 0 && in.slot >= opt_.n_slots)) {
        fail("slot " + std::to_string(in.slot) + " is not a sequence slot");
    }
    if ((in.flags & q4_step_mtp) != 0 && !lay_.dims.mtp) {
        fail("an MTP step on a builder made without MTP (the record has no room for the MTP input)");
    }
    pin_.resize((size_t) (T * 4));
    {
        int32_t prev = cells.pos_max();
        for (int64_t i = 0; i < T; ++i) {
            int32_t * p = pin_.data() + i * 4;
            if (!embd) {
                const int32_t tok = in.tokens[i];
                if (tok < 0 || (uint32_t) tok >= hp.n_vocab) {
                    fail("token " + std::to_string(tok) + " is out of the vocabulary");
                }
                int32_t t;
                if (in.pos) {
                    t = in.pos[i];
                } else {
                    if (prev == std::numeric_limits<int32_t>::max()) {
                        fail("position overflow");
                    }
                    t = prev + 1;
                }
                if (t < 0 || t <= prev) {
                    fail("token position " + std::to_string(t) + " does not come after the last position " +
                         std::to_string(prev));
                }
                p[0] = t;
                p[1] = t;
                p[2] = t;
                p[3] = 0;
            } else {
                const int32_t * q = in.pos + 4 * i;
                if (q[0] < 0 || q[0] < prev) {
                    fail("embedding row position " + std::to_string(q[0]) + " comes before the last position " +
                         std::to_string(prev));
                }
                p[0] = q[0];
                p[1] = q[1];
                p[2] = q[2];
                p[3] = q[3];
            }
            prev = p[0];
        }
    }

    // ---- the cells, then everything that can throw on them (undone on a throw)
    const int64_t n0 = cells.size();
    for (int64_t i = 0; i < T; ++i) {
        q4_cell c;
        c.tok = embd ? pp_.embd_tok : in.tokens[i];
        c.t   = pin_[(size_t) (i * 4 + 0)];
        c.y   = pin_[(size_t) (i * 4 + 1)];
        c.x   = pin_[(size_t) (i * 4 + 2)];
        cells.push(c);
    }
    struct undo_cells {  // a throw from here on takes the step's cells back off
        q4_cells & c;
        int64_t    n0;
        bool       armed;
        ~undo_cells() {
            if (armed) {
                c.truncate(n0);
            }
        }
    } undo{ cells, n0, true };
    if (pp_.n_heads > 0) {
        rows_.resize((size_t) (T * pp_.n_heads));
        if (opt_.pool != nullptr && T >= 64) {
            opt_.pool->parallel_for(
                T,
                [&](int64_t b, int64_t e) { q4_ple_rows_range(pp_, cells, n0, embd, b, e, rows_.data()); },
                32);
        } else {
            q4_ple_rows_range(pp_, cells, n0, embd, 0, T, rows_.data());
        }
    }

    // Size the prefix through off_out for the active rows. MTP fields keep their fixed offsets
    // because the draft graph also reads them via the full-capacity layout.
    q4_step_layout active = lay_;
    if (compact && T <= 8 && in.mtp_h == nullptr && !opt_.zero_tail) {
        auto dims  = lay_.dims;
        dims.T_cap = (int32_t) T;
        active     = q4_step_plan(dims);
    }

    const bool              do_tok     = !embd && opt_.tok_rows;
    const q4::gguf_tensor * te         = do_tok ? m_.w().tok_embd : nullptr;
    const uint64_t          te_rb      = do_tok ? q4::row_bytes(te->type, E) : 0;
    const bool              do_tok_raw = do_tok && opt_.tok_raw_ok && T >= 32 && te != nullptr && te_rb > 0 &&
                                         te_rb < (uint64_t) E * 4u;

    q4_step h;
    h.T     = (int32_t) T;
    h.n0    = (int32_t) n0;
    h.slot  = in.slot;
    h.n_out = in.n_out;
    h.flags = in.flags & (q4_step_mtp | q4_step_repeatable | q4_step_window | q4_step_win_rows | q4_step_argmax);
    if (embd) {
        h.flags |= q4_step_embd;
    } else if (opt_.tok_rows) {
        h.flags |= q4_step_tok_rows;
        if (do_tok_raw) {
            h.flags |= q4_step_tok_raw;
        }
    }
    h.n_pools       = kpool_ > 0 ? (int32_t) ((n0 + T) / kpool_) : 0;
    h.pool0         = kpool_ > 0 ? (int32_t) (n0 / kpool_) : 0;
    h.off_tok       = active.off_tok;
    h.off_pin       = active.off_pin;
    h.off_rope      = active.off_rope;
    h.off_rope_pool = active.off_rope_pool;
    h.off_embd      = active.off_embd;
    h.off_ple       = active.off_ple;
    h.off_out       = active.off_out;
    h.off_mtp_h     = lay_.off_mtp_h;
    std::memset(rec, 0, q4_step_header_bytes);
    std::memcpy(rec, &h, sizeof h);

    // ---- tokens and positions
    {
        auto * tok = reinterpret_cast<int32_t *>(rec + h.off_tok);
        for (int64_t i = 0; i < T; ++i) {
            tok[i] = embd ? pp_.embd_tok : in.tokens[i];
        }
        put_area(rec, h.off_tok, tok, (size_t) T * 4, (size_t) Tcap * 4, opt_.zero_tail);
        put_area(rec, h.off_pin, pin_.data(), (size_t) T * 16, (size_t) Tcap * 16, opt_.zero_tail);
    }

    // ---- RoPE rows and token embeddings (fused parallel pass on opt_.pool for prompt-sized steps)
    {
        auto *                  rope     = reinterpret_cast<float *>(rec + h.off_rope);
        auto *                  embd_dst = reinterpret_cast<float *>(rec + h.off_embd);
        uint8_t *               embd_raw = rec + h.off_embd;
        auto *                  mtp_dst  = lay_.dims.mtp_embd ? reinterpret_cast<float *>(rec + lay_.off_mtp_embd) : nullptr;
        const bool              do_mtp   = lay_.dims.mtp_embd && do_tok;
        const q4::gguf_tensor * mte      = do_mtp ? m_.w().mtp_tok_embd : nullptr;
        const uint64_t          mte_rb   = do_mtp ? q4::row_bytes(mte->type, E) : 0;

        const auto per_tok = [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                int32_t prope[4];
                q4_input_pos(rp_, embd, pin_.data() + i * 4, prope);
                q4_rope_row(rp_, prope, rope + i * n_rot);
                if (do_tok_raw) {
                    std::memcpy(embd_raw + (uint64_t) i * te_rb, te->data + (uint64_t) in.tokens[i] * te_rb,
                                (size_t) te_rb);
                } else if (do_tok) {
                    q4::dequantize_row(te->type, te->data + (uint64_t) in.tokens[i] * te_rb, embd_dst + i * E, E);
                }
                if (do_mtp) {
                    q4::dequantize_row(mte->type, mte->data + (uint64_t) in.tokens[i] * mte_rb, mtp_dst + i * E, E);
                }
            }
        };
        if (opt_.pool != nullptr && T >= 64) {
            opt_.pool->parallel_for(T, per_tok, 32);
        } else {
            per_tok(0, T);
        }
        put_area(rec, h.off_rope, rope, (size_t) (T * n_rot) * 4, (size_t) (Tcap * n_rot) * 4, opt_.zero_tail);

        auto *        pool  = reinterpret_cast<float *>(rec + h.off_rope_pool);
        const int32_t n_new = h.n_pools - h.pool0;
        for (int32_t k = 0; k < n_new; ++k) {
            const q4_cell & c0   = cells[(int64_t) (h.pool0 + k) * kpool_];
            const int32_t   p[4] = { c0.t, c0.y, c0.x, c0.t };
            q4_rope_row(rp_, p, pool + (int64_t) k * n_rot);
        }
        put_area(rec, h.off_rope_pool, pool, (size_t) n_new * (size_t) n_rot * 4,
                 (size_t) active.pools_cap * (size_t) n_rot * 4, opt_.zero_tail);

        size_t n_embd_bytes = 0;
        if (embd) {
            n_embd_bytes = (size_t) (T * E) * 4;
            std::memcpy(embd_dst, in.embd, n_embd_bytes);
        } else if (do_tok_raw) {
            n_embd_bytes = (size_t) ((uint64_t) T * te_rb);
        } else if (do_tok) {
            n_embd_bytes = (size_t) (T * E) * 4;
        }
        put_area(rec, h.off_embd, embd_dst, n_embd_bytes, (size_t) (Tcap * E) * 4, opt_.zero_tail);
        if (lay_.dims.mtp_embd) {
            put_area(rec, lay_.off_mtp_embd, mtp_dst, do_mtp ? (size_t) (T * E) * 4 : 0, (size_t) (Tcap * E) * 4,
                     opt_.zero_tail);
        }
    }

    // ---- PLE rows through the row cache (q4_dev_ple.h), or straight from the mapped table
    ple_offset_ = h.off_ple;
    if (lay_.dims.ple && !defer_ple) {
        finish_ple(T, rec);
    }

    // ---- the output rows
    {
        auto * out = reinterpret_cast<int32_t *>(rec + h.off_out);
        for (int32_t i = 0; i < in.n_out; ++i) {
            out[i] = in.out ? in.out[i] : (int32_t) (T - in.n_out + i);
        }
        put_area(rec, h.off_out, out, (size_t) in.n_out * 4, (size_t) Tcap * 4, opt_.zero_tail);
    }

    // ---- the MTP input
    if (lay_.dims.mtp) {
        const size_t n = (size_t) lay_.dims.hc_dim * 4;
        put_area(rec, lay_.off_mtp_h, in.mtp_h, in.mtp_h ? n : 0, n);
    }
    undo.armed = false;
    return h;
}

void q4_step_builder::predecode_last_ple() {
    if (!lay_.dims.ple || ple_ != nullptr || rows_.empty() || tab_.head_dim <= 0) {
        return;
    }
    const size_t hd = (size_t) tab_.head_dim;
    if (pre_row_ids_.empty()) {
        pre_row_vals_.resize(k_ple_pre_cap * hd);
        pre_row_ids_.assign(k_ple_pre_cap, UINT32_MAX);
    }
    for (uint32_t row : rows_) {
        const size_t slot = ((size_t) row * 2654435761u) & (k_ple_pre_cap - 1u);
        if (pre_row_ids_[slot] != row) {
            q4_ple_decode_row(tab_, row, pre_row_vals_.data() + slot * hd);
            pre_row_ids_[slot] = row;
        }
    }
}

void q4_step_builder::finish_ple(int64_t T, uint8_t * rec) {
    if (!lay_.dims.ple) {
        return;
    }
    auto * dst = reinterpret_cast<float *>(rec + ple_offset_);
    if (ple_ != nullptr) {
        ple_->gather(rows_.data(), rows_.size(), dst, opt_.ple_prefetch, opt_.pool);
    } else {
        const size_t hd = (size_t) tab_.head_dim;
        if (pre_row_ids_.empty() && hd > 0 && rows_.size() <= 128) {
            pre_row_vals_.resize(k_ple_pre_cap * hd);
            pre_row_ids_.assign(k_ple_pre_cap, UINT32_MAX);
        }
        std::vector<int64_t> miss;
        if (!pre_row_ids_.empty() && rows_.size() <= 128) {
            miss.reserve(rows_.size());
            for (size_t r = 0; r < rows_.size(); ++r) {
                const uint32_t row  = rows_[r];
                const size_t   slot = ((size_t) row * 2654435761u) & (k_ple_pre_cap - 1u);
                if (pre_row_ids_[slot] == row) {
                    std::memcpy(dst + r * hd, pre_row_vals_.data() + slot * hd, hd * sizeof(float));
                } else {
                    miss.push_back((int64_t) r);
                }
            }
            const auto decode_miss = [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) {
                    const int64_t r = miss[(size_t) i];
                    q4_ple_decode_row(tab_, rows_[(size_t) r], dst + (size_t) r * hd);
                }
            };
            if (opt_.pool != nullptr && miss.size() >= 32) {
                opt_.pool->parallel_for((int64_t) miss.size(), decode_miss, 8);
            } else if (!miss.empty()) {
                decode_miss(0, (int64_t) miss.size());
            }
            for (int64_t r : miss) {
                const uint32_t row  = rows_[(size_t) r];
                const size_t   slot = ((size_t) row * 2654435761u) & (k_ple_pre_cap - 1u);
                std::memcpy(pre_row_vals_.data() + slot * hd, dst + (size_t) r * hd, hd * sizeof(float));
                pre_row_ids_[slot] = row;
            }
        } else {
            const auto decode = [&](int64_t b, int64_t e) {
                for (int64_t r = b; r < e; ++r) {
                    q4_ple_decode_row(tab_, rows_[(size_t) r], dst + (size_t) r * hd);
                }
            };
            if (opt_.pool != nullptr && rows_.size() > 64) {
                opt_.pool->parallel_for((int64_t) rows_.size(), decode, 64);
            } else {
                decode(0, (int64_t) rows_.size());
            }
        }
    }
    const int64_t E    = m_.hp().n_embd;
    const int64_t Tcap = lay_.dims.T_cap;
    put_area(rec, ple_offset_, dst, (size_t) (T * E) * 4, (size_t) (Tcap * E) * 4, opt_.zero_tail);
}

bool q4_step_builder::start_ple_async(int64_t T, uint8_t * rec) {
    if (!lay_.dims.ple) {
        return false;
    }
    if (ple_ != nullptr || opt_.pool == nullptr || opt_.pool->size() <= 1 || rows_.size() <= 64) {
        finish_ple(T, rec);
        return false;
    }
    auto *             dst  = reinterpret_cast<float *>(rec + ple_offset_);
    const q4_ple_table tab  = tab_;
    const uint32_t *   rows = rows_.data();
    const size_t       hd   = (size_t) tab.head_dim;
    opt_.pool->start_async(
        (int64_t) rows_.size(),
        [tab, rows, dst, hd](int64_t b, int64_t e) {
            for (int64_t r = b; r < e; ++r) {
                q4_ple_decode_row(tab, rows[(size_t) r], dst + (size_t) r * hd);
            }
        },
        64);
    return true;
}

void q4_step_builder::wait_ple_async(int64_t T, uint8_t * rec) {
    if (opt_.pool != nullptr) {
        opt_.pool->wait_async();
    }
    if (lay_.dims.ple && opt_.zero_tail) {
        auto *        dst  = reinterpret_cast<float *>(rec + lay_.off_ple);
        const int64_t E    = m_.hp().n_embd;
        const int64_t Tcap = lay_.dims.T_cap;
        put_area(rec, lay_.off_ple, dst, (size_t) (T * E) * 4, (size_t) (Tcap * E) * 4, true);
    }
}

// One iteration of the MTP draft loop (design 6.4, G11): the record of a draft token on the MTP block's memory
q4_step q4_step_builder::build_draft(q4_cells & mtp_cells, int32_t tok, int32_t pos, int32_t slot, int32_t flags,
                                     uint8_t * rec) {
    const q4::hparams & hp    = m_.hp();
    const int64_t       E     = (int64_t) hp.n_embd;
    const int32_t       n_rot = rp_.n_rot;
    const int64_t       Tcap  = lay_.dims.T_cap;

    if (!lay_.dims.mtp) {
        fail("a draft step on a builder made without MTP (the record has no MTP block)");
    }
    if (Tcap < 1) {
        fail("a draft step on a record with no room for an input");
    }
    if (tok < 0 || (uint32_t) tok >= hp.n_vocab) {
        fail("token " + std::to_string(tok) + " is out of the vocabulary");
    }
    const int64_t n0   = mtp_cells.size();
    const int32_t last = mtp_cells.pos_max();
    if (pos < 0 || pos <= last) {
        fail("the draft position " + std::to_string(pos) + " does not come after the MTP memory's last position " +
             std::to_string(last));
    }
    if (slot < 0 || (opt_.n_slots > 0 && slot >= opt_.n_slots)) {
        fail("slot " + std::to_string(slot) + " is not a sequence slot");
    }
    if (rec == nullptr || (reinterpret_cast<uintptr_t>(rec) & 15) != 0) {
        fail("the record must be 16-byte aligned");
    }
    const q4::gguf_tensor * te = nullptr;  // the MTP block's embedding, for host token rows
    if (opt_.tok_rows) {
        te = (opt_.mtp_tok_rows && m_.w().mtp_tok_embd != nullptr) ? m_.w().mtp_tok_embd : m_.w().tok_embd;
        if (te == nullptr) {
            fail("a draft step with host token rows, but the model has no token embedding");
        }
    }

    // ---- the header: one input, its logits row only, and the pools this token completes
    q4_step h;
    h.T             = 1;
    h.n0            = (int32_t) n0;
    h.slot          = slot;
    h.n_out         = 1;
    h.flags         = flags & (q4_step_mtp | q4_step_repeatable | q4_step_window | q4_step_win_rows);
    if (opt_.tok_rows) {
        h.flags |= q4_step_tok_rows;
    }
    h.n_pools       = kpool_ > 0 ? (int32_t) ((n0 + 1) / kpool_) : 0;
    h.pool0         = kpool_ > 0 ? (int32_t) (n0 / kpool_) : 0;
    h.off_tok       = lay_.off_tok;
    h.off_pin       = lay_.off_pin;
    h.off_rope      = lay_.off_rope;
    h.off_rope_pool = lay_.off_rope_pool;
    h.off_embd      = lay_.off_embd;
    h.off_ple       = lay_.off_ple;
    h.off_out       = lay_.off_out;
    h.off_mtp_h     = lay_.off_mtp_h;
    std::memset(rec, 0, q4_step_header_bytes);
    std::memcpy(rec, &h, sizeof h);

    // ---- the cell (after the checks that could fail on it), then the areas
    q4_cell c;
    c.tok = tok;
    c.t   = pos;
    c.y   = pos;
    c.x   = pos;
    mtp_cells.push(c);
    {
        auto * t = reinterpret_cast<int32_t *>(rec + lay_.off_tok);
        t[0]     = tok;
        put_area(rec, lay_.off_tok, t, 4, (size_t) Tcap * 4);
        const int32_t pin[4] = { pos, pos, pos, 0 };
        put_area(rec, lay_.off_pin, pin, 16, (size_t) Tcap * 16);
    }
    {
        auto * rope = reinterpret_cast<float *>(rec + lay_.off_rope);
        const int32_t p[4] = { pos, pos, pos, 0 };
        q4_rope_row(rp_, p, rope);  // the input's rotary position (a token: pin as it stands)
        put_area(rec, lay_.off_rope, rope, (size_t) n_rot * 4, (size_t) (Tcap * n_rot) * 4);
        auto *        pool  = reinterpret_cast<float *>(rec + lay_.off_rope_pool);
        const int32_t n_new = h.n_pools - h.pool0;
        for (int32_t k = 0; k < n_new; ++k) {
            const q4_cell & c0    = mtp_cells[(int64_t) (h.pool0 + k) * kpool_];
            const int32_t   pk[4] = { c0.t, c0.y, c0.x, c0.t };  // [t, y, x, t] of the pool's first cell
            q4_rope_row(rp_, pk, pool + (int64_t) k * n_rot);
        }
        put_area(rec, lay_.off_rope_pool, pool, (size_t) n_new * (size_t) n_rot * 4,
                 (size_t) lay_.pools_cap * (size_t) n_rot * 4);
    }
    {
        const int32_t out = 0;
        put_area(rec, lay_.off_out, &out, 4, (size_t) Tcap * 4);
        auto * dst = reinterpret_cast<float *>(rec + lay_.off_embd);
        size_t n   = 0;
        if (te != nullptr) {  // the MTP block's embedding rows decoded on the host (3.3), as build's token rows
            q4::dequantize_row(te->type, te->data + (uint64_t) tok * q4::row_bytes(te->type, E), dst, E);
            n = (size_t) E * 4;
        }
        put_area(rec, lay_.off_embd, dst, n, (size_t) (Tcap * E) * 4);
        if (lay_.dims.ple) {
            put_area(rec, lay_.off_ple, nullptr, 0, (size_t) (Tcap * E) * 4);
        }
        if (lay_.dims.mtp) {
            put_area(rec, lay_.off_mtp_h, nullptr, 0, (size_t) lay_.dims.hc_dim * 4);
        }
        if (lay_.dims.mtp_embd) {
            put_area(rec, lay_.off_mtp_embd, n > 0 ? dst : nullptr, n, (size_t) (Tcap * E) * 4);
        }
    }
    return h;
}

void q4_step_builder::prefetch_next(const q4_cells & cells, const int32_t * cand, int n_cand) {
    if (ple_ == nullptr || pp_.n_heads == 0 || n_cand <= 0) {
        return;
    }
    std::vector<uint32_t> rows((size_t) n_cand * (size_t) pp_.n_heads);
    int                   n = 0;
    for (int i = 0; i < n_cand; ++i) {
        if (cand[i] < 0 || (uint32_t) cand[i] >= m_.hp().n_vocab) {
            continue;
        }
        q4_ple_rows_next(pp_, cells, cand[i], rows.data() + (size_t) n * (size_t) pp_.n_heads);
        ++n;
    }
    ple_->prefetch(rows.data(), (size_t) n * (size_t) pp_.n_heads, opt_.pool);
}

// ================================================================================================================
// the per-sequence state block and the KV pages

namespace {

// the layers a device holds: the trunk range, then the MTP layers when asked
std::vector<uint32_t> device_layers(const q4::hparams & hp, int32_t il0, int32_t il1, bool mtp) {
    if (il0 < 0 || il1 < il0 || (uint32_t) il1 > hp.n_layer) {
        fail("the layer range [" + std::to_string(il0) + ", " + std::to_string(il1) + ") is not in the trunk");
    }
    std::vector<uint32_t> ls;
    for (int32_t il = il0; il < il1; ++il) {
        ls.push_back((uint32_t) il);
    }
    if (mtp) {
        for (uint32_t il = hp.n_layer; il < hp.n_layer_all; ++il) {
            ls.push_back(il);
        }
    }
    return ls;
}

}  // namespace

q4_state_layout q4_plan_state(const q4::hparams & hp, int32_t il0, int32_t il1, bool last, bool mtp,
                              uint32_t kv_type) {
    q4_state_layout L;
    L.conv.assign(hp.n_layer_all, q4_none);
    L.ssm.assign(hp.n_layer_all, q4_none);
    L.pool.assign(hp.n_layer_all, q4_none);
    uint64_t   at   = 0;
    const auto part = [&](uint64_t floats) {
        const uint64_t off = at;
        at                 = align_up(at + floats * 4, 256);
        return off;
    };
    const auto part_bytes = [&](uint64_t bytes) {
        const uint64_t off = at;
        at                 = align_up(at + bytes, 256);
        return off;
    };
    bool ple = false;
    for (uint32_t il : device_layers(hp, il0, il1, mtp)) {
        if (hp.is_recr[il]) {
            L.conv[il] = part(hp.gdn_conv_state_floats());
            L.ssm[il]  = part(hp.gdn_ssm_state_floats());
        } else if (hp.is_qsa(il)) {
            // the raw keys of the unfinished pool, in the KV type (3.6, 3.7)
            L.pool[il] = part_bytes((uint64_t) hp.kpool * q4_kv_row_bytes(kv_type, (int32_t) hp.indexer_head_size));
        }
        ple = ple || (il < hp.is_ple.size() && hp.is_ple[il] && hp.has_ple());
    }
    if (ple) {
        L.ple_hist = part(hp.ple_state_floats());
    }
    if (last) {
        L.last_h = part(hp.hc_dim());
    }
    L.slot_bytes = std::max<uint64_t>(at, 256);
    return L;
}

uint64_t q4_kv_row_bytes(uint32_t kv_type, int32_t hd) {
    if (kv_type != q4::T_F16 && kv_type != q4::T_Q8_0 && kv_type != q4::T_F32) {
        fail("KV type " + std::string(q4::type_name(kv_type) ? q4::type_name(kv_type) : "?") +
             " is not F16, Q8_0 or F32");
    }
    if (hd < 1 || (kv_type == q4::T_Q8_0 && hd % 32 != 0)) {
        fail("a head of " + std::to_string(hd) + " values does not fit KV type " + q4::type_name(kv_type));
    }
    return q4::row_bytes(kv_type, hd);
}

q4_kv_layout q4_plan_kv(const q4::hparams & hp, int32_t il0, int32_t il1, bool mtp, uint32_t kv_type) {
    using F = q4::kv_format;
    if (kv_type != q4::T_F32 && kv_type != q4::T_F16 && kv_type != q4::T_Q8_0) {
        fail("unsupported KV type");
    }
    const F f = kv_type == q4::T_F32 ? F::f32 : kv_type == q4::T_F16 ? F::f16 : F::q8;
    return q4_plan_kv(hp, il0, il1, mtp, {f, f}, 1, 1);
}

q4_kv_layout q4_plan_kv(const q4::hparams & hp, int32_t il0, int32_t il1, bool mtp, const q4::kv_config & cfg,
                        int64_t n_ctx, int32_t max_append, int32_t resident) {
    if (n_ctx < 1 || n_ctx > INT32_MAX || max_append < 1) {
        fail("invalid KV context or append size");
    }
    q4::kv_options opts;
    opts.base_k = cfg.k;
    opts.base_v = cfg.v;
    opts.tail = cfg.tail;
    opts.fit_iters = cfg.fit_iters;
    q4::kv_config checked;
    if (const auto reason = opts.resolve(n_ctx, checked); !reason.empty()) {
        fail(reason);
    }
    using F = q4::kv_format;
    q4_kv_layout L;
    L.kv_type = cfg.k == F::f32 ? q4::T_F32 : cfg.k == F::f16 ? q4::T_F16 : q4::T_Q8_0;
    const int bits = q4::kvarn_bits(cfg.k);
    if (bits && hp.head_dim % 128 != 0) {
        fail("KVarN needs a multiple of 128 channels per head");
    }
    if (bits || cfg.tail) {
        // Prep writes the whole batch before its first query. Reserve another group
        // for speculative rewind and, for KVarN, one for the open group.
        const int64_t need = std::min(n_ctx, int64_t(max_append) + cfg.tail + 128 + (bits ? 128 : 0));
        L.ring_cells = 1;
        while (L.ring_cells < need) {
            L.ring_cells *= 2;
        }
    }
    const int32_t kp = has_qsa(hp) ? (int32_t) hp.kpool : 0;
    L.page_cells     = kp > 0 ? (int32_t) std::lcm(256, kp) : 256;
    if (resident) {
        if (resident < 0 || L.kv_type != q4::T_Q8_0 || kp != 4) {
            fail("KV streaming requires a positive resident count, quantized KV and four-token QSA pools");
        }
        L.clock_off.assign(hp.n_layer_all, q4_none);
        L.clocks.resize(hp.n_layer_all);
    }
    L.formats.resize(hp.n_layer_all);
    L.k_off.assign(hp.n_layer_all, q4_none);
    L.v_off.assign(hp.n_layer_all, q4_none);
    L.kp_off.assign(hp.n_layer_all, q4_none);
    L.ring_k_off.assign(hp.n_layer_all, q4_none);
    L.ring_v_off.assign(hp.n_layer_all, q4_none);
    const uint64_t rb = q4_kv_row_bytes(L.kv_type, (int32_t) hp.head_dim);
    const auto span = [&](int plane_bits, bool q4) -> uint64_t {
        if (plane_bits) {
            return uint64_t(L.page_cells / 128) * (hp.head_dim / 128) * q4::kvarn::tile_bytes(plane_bits);
        }
        return uint64_t(L.page_cells) * (q4 ? q4::row_bytes(q4::T_Q4_0, hp.head_dim) : rb);
    };
    uint64_t       at   = 0;
    const auto     part = [&](uint64_t bytes) {
        const uint64_t off = at;
        at                 = align_up(at + bytes, 256);
        return off;
    };
    for (uint32_t il : device_layers(hp, il0, il1, mtp)) {
        if (hp.is_recr[il]) {
            continue;
        }
        auto & format = L.formats[il];
        format = cfg;
        // Speculative MTP rows can be rewritten individually, even within a sealed group.
        if (il >= hp.n_layer && bits) {
            format.k = format.v = bits <= 4 ? F::q4_0 : F::q8;
        }
        const int kb = q4::kvarn_bits(format.k), vb = q4::kvarn_bits(format.v);
        const bool k4 = format.k == F::q4_0, v4 = format.v == F::q4_0;
        if (resident) {
            auto & cache = L.clocks[il];
            cache = q4::kv_clock::layout::make((int)n_ctx, resident, hp.n_head_kv[il], hp.head_dim,
                                                kb, vb, k4, v4);
            if (!cache.bytes || !hp.is_qsa(il)) {
                fail("KV streaming requires 256-wide QSA attention layers");
            }
            L.clock_off[il] = L.clock_slot_bytes;
            L.clock_slot_bytes += cache.bytes;
        }
        L.k_off[il] = part(hp.n_head_kv[il] * span(kb, k4));
        L.v_off[il] = part(hp.n_head_kv[il] * span(vb, v4));
        if (kb || format.tail) {
            const uint64_t bytes = align_up(uint64_t(L.ring_cells) * hp.n_head_kv[il] * hp.head_dim * 2, 256);
            L.ring_k_off[il] = L.ring_slot_bytes;
            L.ring_v_off[il] = L.ring_slot_bytes + bytes;
            L.ring_slot_bytes += 2 * bytes;
        }
        if (hp.is_qsa(il)) {
            // the pooled keys, in the KV type (3.6)
            L.kp_off[il] = part((uint64_t) (L.page_cells / kp) *
                                q4_kv_row_bytes(L.kv_type, (int32_t) hp.indexer_head_size));
        }
    }
    L.page_bytes = std::max<uint64_t>(at, 256);
    return L;
}

q4_kv_pages::q4_kv_pages(int32_t n_pages, int32_t page_cells, int32_t n_slots, int32_t max_pages) :
    page_cells_(page_cells),
    n_slots_(n_slots),
    max_pages_(max_pages) {
    if (n_pages < 0 || page_cells < 1 || n_slots < 1 || max_pages < 1) {
        fail("q4_kv_pages: bad geometry");
    }
    tab_.assign((size_t) n_slots * (size_t) max_pages, -1);
    count_.assign((size_t) n_slots, 0);
    free_.resize((size_t) n_pages);
    // the lowest page is handed out first
    for (int32_t i = 0; i < n_pages; ++i) {
        free_[(size_t) i] = n_pages - 1 - i;
    }
}

void q4_kv_pages::set_ordered(bool on) {
    if (ordered_ == on) {
        return;
    }
    ordered_ = on;
    if (ordered_) {
        std::make_heap(free_.begin(), free_.end(), std::greater<int32_t>());
    }
}

bool q4_kv_pages::reserve(int32_t slot, int64_t n_cells) {
    if (slot < 0 || slot >= n_slots_ || n_cells < 0) {
        fail("q4_kv_pages: bad slot or length");
    }
    const int64_t need = (n_cells + page_cells_ - 1) / page_cells_;
    if (need > max_pages_) {
        return false;
    }
    const int32_t have = count_[(size_t) slot];
    if (need <= have) {
        return true;
    }
    if (need - have > (int64_t) free_.size()) {
        return false;
    }
    for (int32_t k = have; k < (int32_t) need; ++k) {
        if (ordered_) {
            std::pop_heap(free_.begin(), free_.end(), std::greater<int32_t>());
        }
        tab_[(size_t) slot * (size_t) max_pages_ + (size_t) k] = free_.back();
        free_.pop_back();
    }
    count_[(size_t) slot] = (int32_t) need;
    ++version_;
    return true;
}

void q4_kv_pages::truncate(int32_t slot, int64_t n_cells) {
    if (slot < 0 || slot >= n_slots_) {
        fail("q4_kv_pages: bad slot");
    }
    const int64_t keep = std::max<int64_t>(0, (n_cells + page_cells_ - 1) / page_cells_);
    int32_t &     have = count_[(size_t) slot];
    if (keep >= have) {
        return;
    }
    for (int32_t k = have - 1; k >= (int32_t) keep; --k) {
        int32_t & e = tab_[(size_t) slot * (size_t) max_pages_ + (size_t) k];
        free_.push_back(e);
        if (ordered_) {
            std::push_heap(free_.begin(), free_.end(), std::greater<int32_t>());
        }
        e = -1;
    }
    have = (int32_t) keep;
    ++version_;
}

std::vector<std::pair<int32_t, int32_t>> q4_kv_pages::copy(int32_t src, int32_t dst) {
    if (src < 0 || src >= n_slots_ || dst < 0 || dst >= n_slots_) {
        fail("q4_kv_pages: bad slot");
    }
    std::vector<std::pair<int32_t, int32_t>> pairs;
    if (src == dst) {
        return pairs;
    }
    // dst's own pages come back first, so they count as free; checked before dst changes
    const int32_t n = count_[(size_t) src];
    if ((int64_t) n > (int64_t) free_.size() + (int64_t) count_[(size_t) dst]) {
        fail("q4_kv_pages: no free pages for a copy");
    }
    truncate(dst, 0);
    reserve(dst, (int64_t) n * page_cells_);
    for (int32_t k = 0; k < n; ++k) {
        pairs.emplace_back(tab_[(size_t) src * (size_t) max_pages_ + (size_t) k],
                           tab_[(size_t) dst * (size_t) max_pages_ + (size_t) k]);
    }
    ++version_;
    return pairs;
}

bool q4_kv_pages::lend(int32_t limit, int32_t n_pages, int32_t & first) {
    if (limit <= 0 || n_pages <= 0) {
        return false;
    }
    std::vector<char> is_free((size_t) limit, 0);
    for (int32_t pg : free_) {
        if (pg >= 0 && pg < limit) {
            is_free[(size_t) pg] = 1;
        }
    }
    int32_t run_start = -1;
    int32_t run_len   = 0;
    for (int32_t pg = 0; pg < limit; ++pg) {
        if (is_free[(size_t) pg]) {
            if (run_len == 0) {
                run_start = pg;
            }
            ++run_len;
            if (run_len == n_pages) {
                break;
            }
        } else {
            run_len = 0;
        }
    }
    if (run_len < n_pages) {
        return false;
    }
    // Take the run out of the free list so reserve cannot hand it out while the borrower holds it. Compacting in
    // place keeps whatever order the heap invariant needs; a rebuild restores it when ordered_.
    size_t w = 0;
    for (size_t k = 0; k < free_.size(); ++k) {
        const int32_t pg = free_[k];
        if (!(pg >= run_start && pg < run_start + n_pages)) {
            free_[w++] = pg;
        }
    }
    free_.resize(w);
    if (ordered_) {
        std::make_heap(free_.begin(), free_.end(), std::greater<int32_t>());
    }
    first = run_start;
    ++version_;
    return true;
}

void q4_kv_pages::release_lent(int32_t first, int32_t n_pages) {
    for (int32_t k = 0; k < n_pages; ++k) {
        free_.push_back(first + k);
        if (ordered_) {
            std::push_heap(free_.begin(), free_.end(), std::greater<int32_t>());
        }
    }
    ++version_;
}

int32_t q4_kv_pages::page(int32_t slot, int64_t cell) const {
    if (slot < 0 || slot >= n_slots_ || cell < 0) {
        return -1;
    }
    const int64_t k = cell / page_cells_;
    if (k >= count_[(size_t) slot]) {
        return -1;
    }
    return tab_[(size_t) slot * (size_t) max_pages_ + (size_t) k];
}

int32_t q4_kv_pages::n_pages(int32_t slot) const {
    return slot < 0 || slot >= n_slots_ ? 0 : count_[(size_t) slot];
}

// ================================================================================================================
// q4_dev.h: the host's wait for an event (design 3.8)

namespace {

// About 250 us of sleep. On Windows std::this_thread::sleep_for becomes Sleep() in whole milliseconds, which lasts up
// to about 15.6 ms at the default timer resolution; a high-resolution waitable timer (Windows 10 1803 and newer)
// keeps the gap between polls well under 1 ms. Where it is not available the thread yields instead.
void q4_dev_nap_250us() {
#if defined(_WIN32)
    struct timer {
        HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        ~timer() {
            if (h != nullptr) {
                CloseHandle(h);
            }
        }
    };
    thread_local timer t;
    LARGE_INTEGER      due;
    due.QuadPart = -2500;  // relative, in units of 100 ns
    if (t.h != nullptr && SetWaitableTimer(t.h, &due, 0, nullptr, nullptr, FALSE)) {
        WaitForSingleObject(t.h, INFINITE);
    } else {
        std::this_thread::yield();
    }
#else
    std::this_thread::sleep_for(std::chrono::microseconds(250));
#endif
}

}  // namespace

void q4_dev_wait(q4_dev_ops & ops, int ev) {
    using clk         = std::chrono::steady_clock;
    const auto t0     = clk::now();
    const auto spin   = std::chrono::microseconds(50);
    const auto yields = std::chrono::milliseconds(2);
    for (;;) {
        if (ops.event_done(ev)) {
            return;
        }
        const auto dt = clk::now() - t0;
        if (dt < spin) {
            continue;
        }
        if (dt < yields) {
            std::this_thread::yield();
        } else {
            // never longer than 1 ms between polls (HIP on Windows releases queued work only when the host asks)
            q4_dev_nap_250us();
        }
    }
}
