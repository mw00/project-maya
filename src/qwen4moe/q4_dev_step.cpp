// Project Maya - qwen4moe
//
// q4_dev_step.cpp - the host side of a GPU step (q4_dev_step.h): the record layout, the RoPE rows and positions,
// the cells, the PLE n-gram hash and the step builder; the state and KV layouts and the page bookkeeping; the event
// wait of q4_dev.h. The RoPE and hash arithmetic are copies of the CPU reference's (q4_ref.cpp), compiled with the
// same flags (q4_core: -ffp-contract=off), so that the host rows are the reference's bits.

#include "q4_dev_step.h"

#include "q4_dev.h"
#include "q4_dev_ple.h"
#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_model.h"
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
    if (p >= 0 && (size_t) p < c_.size() && c_[(size_t) p].t == p &&
        ((size_t) p + 1 == c_.size() || c_[(size_t) p + 1].t > p)) {
        return c_[(size_t) p].tok;
    }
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

void q4_ple_rows(const q4_ple_params & pp, const q4_cells & cells, int64_t T, bool by_order, uint32_t * rows) {
    if (pp.n_heads == 0 || T <= 0) {
        return;
    }
    const int64_t n0 = cells.size() - T;
    if (n0 < 0) {
        fail("q4_ple_rows: fewer cells than inputs");
    }
    std::vector<int64_t> ctx((size_t) pp.ngram);
    for (int64_t i = 0; i < T; ++i) {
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
        q4_ple_window(pp, ci.tok, pred, ctx.data());
        q4_ple_hash(pp, ctx.data(), rows + i * pp.n_heads);
    }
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
            if (c.data != tab_.data || c.n_rows != tab_.n_rows || c.row_bytes != tab_.row_bytes ||
                c.type != tab_.type || c.head_dim != tab_.head_dim || c.has_scale != tab_.has_scale ||
                std::memcmp(&c.scale, &tab_.scale, sizeof(float)) != 0) {
                fail("the PLE cache was made for another table");
            }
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
    d.embd   = true;
    d.ple    = pp_.n_heads > 0;
    d.mtp    = mtp;
    lay_     = q4_step_plan(d);
}

namespace {

}  // namespace

void q4_step_builder::begin_record(uint8_t * rec) {
    ranges_.clear();
    if (rec != fill_rec_) {  // (another buffer: nothing known of it)
        fill_.clear();
        fill_rec_ = rec;
    }
    ranges_.emplace_back(0u, q4_step_header_bytes);
}

// an area of the record: n bytes of data, then zeros to its cap (only as far as an earlier build into this buffer
// left bytes; past that it holds zeros already)
void q4_step_builder::put_area(uint8_t * rec, uint32_t off, const void * data, size_t n, size_t cap, bool zero_tail) {
    if (cap == 0) {
        return;
    }
    size_t     prev = cap;
    const auto it   = fill_.find(off);
    if (it != fill_.end()) {
        prev = it->second;
    }
    if (n > 0 && data != rec + off) {
        std::memmove(rec + off, data, n);
    }
    const size_t z = zero_tail ? std::min(cap, std::max(prev, n)) : std::min(cap, n);
    if (zero_tail && z > n) {
        std::memset(rec + off + n, 0, z - n);
    }
    fill_[off] = zero_tail ? n : std::max(prev, n);
    if (z > 0) {
        ranges_.emplace_back(off, (uint32_t) z);
    }
}

q4_step q4_step_builder::build(q4_cells & cells, const q4_step_input & in, uint8_t * rec) {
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
    std::vector<int32_t> pin((size_t) (T * 4));
    {
        int32_t prev = cells.pos_max();
        for (int64_t i = 0; i < T; ++i) {
            int32_t * p = pin.data() + i * 4;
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
        c.t   = pin[(size_t) (i * 4 + 0)];
        c.y   = pin[(size_t) (i * 4 + 1)];
        c.x   = pin[(size_t) (i * 4 + 2)];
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
    const bool fused_host = opt_.pool != nullptr && T >= 32 && ple_ == nullptr;
    const bool compact = (in.flags & 4096) != 0 && T <= 8 && in.mtp_h == nullptr && !opt_.zero_tail && !fused_host;
    const int32_t skip_n = (!embd && ple_ == nullptr && !fused_host) ? std::min<int32_t>((int32_t) T, (in.flags >> 8) & 15) : 0;
    auto a16 = [](uint32_t v) -> uint32_t { return (v + 15u) & ~15u; };
    auto a64 = [](uint32_t v) -> uint32_t { return (v + 63u) & ~63u; };
    uint32_t o_tok = lay_.off_tok, o_pin = lay_.off_pin, o_rope = lay_.off_rope, o_rpool = lay_.off_rope_pool;
    uint32_t o_embd = lay_.off_embd, o_ple = lay_.off_ple, o_out = lay_.off_out, compact_tot = 0u;
    if (compact) {
        const uint32_t max_np = kpool_ > 0 ? (uint32_t) (T / kpool_ + 2) : 0u;
        o_tok       = q4_step_header_bytes;
        o_pin       = a16(o_tok + (uint32_t) T * 4u);
        o_out       = a16(o_pin + (uint32_t) T * 16u);
        o_rope      = a64(o_out + (uint32_t) T * 4u);
        o_rpool     = a64(o_rope + (uint32_t) (T * n_rot) * 4u);
        o_embd      = a64(o_rpool + max_np * (uint32_t) n_rot * 4u);
        o_ple       = a64(o_embd + (uint32_t) (T * E) * 4u);
        compact_tot = lay_.dims.ple ? (o_ple + (uint32_t) (T * E) * 4u) : o_ple;
        if (compact_tot > lay_.bytes) {
            o_tok = lay_.off_tok; o_pin = lay_.off_pin; o_rope = lay_.off_rope; o_rpool = lay_.off_rope_pool;
            o_embd = lay_.off_embd; o_ple = lay_.off_ple; o_out = lay_.off_out; compact_tot = 0u;
        }
    }
    if (pp_.n_heads > 0 && !fused_host) {
        rows_.resize((size_t) (T * pp_.n_heads));
        if (opt_.pool != nullptr && T >= 32) {
            opt_.pool->parallel_for(
                T,
                [&](int64_t b, int64_t e) {
                    std::vector<int64_t> ctx((size_t) pp_.ngram);
                    for (int64_t i = b; i < e; ++i) {
                        const q4_cell & ci   = cells[n0 + i];
                        const auto      pred = [&](int32_t s) -> int32_t {
                            int64_t p;
                            if (embd) {
                                const int64_t k = i - s;
                                p = k >= 0 ? (int64_t) cells[n0 + k].t : (int64_t) cells[n0].t + k;
                            } else {
                                p = (int64_t) ci.t - s;
                            }
                            return p >= 0 ? cells.tok_le(p) : -1;
                        };
                        q4_ple_window(pp_, ci.tok, pred, ctx.data());
                        q4_ple_hash(pp_, ctx.data(), rows_.data() + i * pp_.n_heads);
                    }
                },
                16);
        } else if (skip_n > 0) {
            int64_t              ctx_s[16];
            std::vector<int64_t> ctx_v;
            int64_t *            ctx = pp_.ngram <= 16 ? ctx_s : (ctx_v.resize((size_t) pp_.ngram), ctx_v.data());
            for (int64_t i = skip_n; i < T; ++i) {
                const q4_cell & ci   = cells[n0 + i];
                const auto      pred = [&](int32_t s) -> int32_t {
                    const int64_t p = (int64_t) ci.t - s;
                    return p >= 0 ? cells.tok_le(p) : -1;
                };
                q4_ple_window(pp_, ci.tok, pred, ctx);
                q4_ple_hash(pp_, ctx, rows_.data() + i * pp_.n_heads);
            }
        } else {
            q4_ple_rows(pp_, cells, T, embd, rows_.data());
        }
    }

    // ---- the header
    q4_step h;
    h.T     = (int32_t) T;
    h.n0    = (int32_t) n0;
    h.slot  = in.slot;
    h.n_out = in.n_out;
    h.flags = in.flags & (q4_step_mtp | q4_step_repeatable | q4_step_window | q4_step_win_rows | 128u);
    if (embd) {
        h.flags |= q4_step_embd;
    } else if (opt_.tok_rows) {
        h.flags |= q4_step_tok_rows;
    }
    h.n_pools       = kpool_ > 0 ? (int32_t) ((n0 + T) / kpool_) : 0;
    h.pool0         = kpool_ > 0 ? (int32_t) (n0 / kpool_) : 0;
    h.off_tok       = o_tok;
    h.off_pin       = o_pin;
    h.off_rope      = o_rope;
    h.off_rope_pool = o_rpool;
    h.off_embd      = o_embd;
    h.off_ple       = o_ple;
    h.off_out       = o_out;
    h.off_mtp_h     = lay_.off_mtp_h;
    begin_record(rec);
    std::memset(rec, 0, q4_step_header_bytes);
    std::memcpy(rec, &h, sizeof h);

    // ---- tokens and positions
    {
        auto * tok = reinterpret_cast<int32_t *>(rec + o_tok);
        for (int64_t i = 0; i < T; ++i) {
            tok[i] = embd ? pp_.embd_tok : in.tokens[i];
        }
        if (compact_tot > 0u) {
            std::memcpy(rec + o_pin, pin.data(), (size_t) T * 16);
        } else {
            put_area(rec, o_tok, tok, (size_t) T * 4, (size_t) Tcap * 4, opt_.zero_tail);
            put_area(rec, o_pin, pin.data(), (size_t) T * 16, (size_t) Tcap * 16, opt_.zero_tail);
        }
    }

    if (fused_host) {
        // Single fused parallel pass over T: RoPE + pool RoPE + tok_embd + PLE hash & table decode (1 barrier vs 5).
        // When bit 6 (64) is set in in.flags (fast prefill, T >= 64), pack embd & ple as BF16 to halve host writes + PCIe H2D.
        const bool              bf16_io = (in.flags & 64) != 0 && (E & 3) == 0;
        auto *                  rope    = reinterpret_cast<float *>(rec + lay_.off_rope);
        auto *                  pool    = reinterpret_cast<float *>(rec + lay_.off_rope_pool);
        auto *                  edst    = reinterpret_cast<float *>(rec + lay_.off_embd);
        auto *                  edst16  = reinterpret_cast<uint16_t *>(rec + lay_.off_embd);
        auto *                  pdst    = lay_.dims.ple ? reinterpret_cast<float *>(rec + lay_.off_ple) : nullptr;
        auto *                  pdst16  = lay_.dims.ple ? reinterpret_cast<uint16_t *>(rec + lay_.off_ple) : nullptr;
        const int32_t           n_new   = h.n_pools - h.pool0;
        const q4::gguf_tensor * te      = (!embd && opt_.tok_rows) ? m_.w().tok_embd : nullptr;
        const uint64_t          te_rb   = te != nullptr ? q4::row_bytes(te->type, E) : 0u;
        auto                    f32_to_bf16_row = [](const float * src, uint16_t * dst, int64_t n) {
            for (int64_t k = 0; k < n; ++k) {
                uint32_t u;
                std::memcpy(&u, src + k, 4);
                const uint32_t r = ((u >> 16) & 1u) + 0x7FFFu;
                dst[k]           = (uint16_t) ((u + r) >> 16);
            }
        };
        opt_.pool->parallel_for(
            T,
            [&](int64_t b, int64_t e) {
                int64_t               ctx_s[16];
                uint32_t              row_s[32];
                float                 ftmp_s[2048];
                std::vector<int64_t>  ctx_v;
                std::vector<uint32_t> row_v;
                std::vector<float>    ftmp_v;
                float *               ftmp_p = ftmp_s;
                if (bf16_io) {
                    const size_t need = (size_t) std::max<int64_t>(E, tab_.head_dim);
                    if (need > 2048u) {
                        ftmp_v.resize(need);
                        ftmp_p = ftmp_v.data();
                    }
                }
                int64_t *  ctx  = pp_.ngram <= 16 ? ctx_s : (ctx_v.resize((size_t) pp_.ngram), ctx_v.data());
                uint32_t * rbuf = pp_.n_heads <= 32 ? row_s : (row_v.resize((size_t) pp_.n_heads), row_v.data());
                for (int64_t i = b; i < e; ++i) {
                    int32_t prope[4];
                    q4_input_pos(rp_, embd, pin.data() + i * 4, prope);
                    q4_rope_row(rp_, prope, rope + i * n_rot);
                    if (i < n_new) {
                        const q4_cell & c0   = cells[(int64_t) (h.pool0 + i) * kpool_];
                        const int32_t   p[4] = { c0.t, c0.y, c0.x, c0.t };
                        q4_rope_row(rp_, p, pool + i * n_rot);
                    }
                    if (embd) {
                        if (bf16_io) {
                            f32_to_bf16_row(in.embd + i * E, edst16 + i * E, E);
                        } else {
                            std::memcpy(edst + i * E, in.embd + i * E, (size_t) E * 4);
                        }
                    } else if (te != nullptr) {
                        if (bf16_io) {
                            if (te->type == q4::T_BF16) {
                                std::memcpy(edst16 + i * E, te->data + (uint64_t) in.tokens[i] * te_rb, (size_t) E * 2);
                            } else {
                                q4::dequantize_row(te->type, te->data + (uint64_t) in.tokens[i] * te_rb, ftmp_p, E);
                                f32_to_bf16_row(ftmp_p, edst16 + i * E, E);
                            }
                        } else {
                            q4::dequantize_row(te->type, te->data + (uint64_t) in.tokens[i] * te_rb, edst + i * E, E);
                        }
                    }
                    if (lay_.dims.ple && pp_.n_heads > 0) {
                        const q4_cell & ci   = cells[n0 + i];
                        const auto      pred = [&](int32_t s) -> int32_t {
                            int64_t p;
                            if (embd) {
                                const int64_t k = i - s;
                                p = k >= 0 ? (int64_t) cells[n0 + k].t : (int64_t) cells[n0].t + k;
                            } else {
                                p = (int64_t) ci.t - s;
                            }
                            return p >= 0 ? cells.tok_le(p) : -1;
                        };
                        q4_ple_window(pp_, ci.tok, pred, ctx);
                        q4_ple_hash(pp_, ctx, rbuf);
                        if (bf16_io) {
                            uint16_t * pbase16 = pdst16 + i * E;
                            if (tab_.fitq != nullptr && tab_.fitq->fq != nullptr) {
                                const auto & fs = *tab_.fitq->fq;
                                for (int32_t hd = 0; hd < pp_.n_heads; ++hd) {
                                    uint64_t r = rbuf[hd];
                                    for (const auto & sh : fs.shards) {
                                        if (r < (uint64_t) sh.rows) {
                                            const uint8_t * ptr =
                                                (sh.code < 0)
                                                    ? (sh.data + r * (uint64_t) sh.stride)
                                                    : reinterpret_cast<const uint8_t *>(
                                                          reinterpret_cast<const uint32_t *>(sh.data) +
                                                          r * (uint64_t) sh.stride);
#if defined(__GNUC__) || defined(__clang__)
                                            __builtin_prefetch(ptr, 0, 0);
                                            __builtin_prefetch(ptr + 64, 0, 0);
                                            __builtin_prefetch(sh.scale + r, 0, 0);
#endif
                                            break;
                                        }
                                        r -= (uint64_t) sh.rows;
                                    }
                                }
                            }
                            for (int32_t hd = 0; hd < pp_.n_heads; ++hd) {
                                q4_ple_decode_row(tab_, rbuf[hd], ftmp_p);
                                f32_to_bf16_row(ftmp_p, pbase16 + (size_t) hd * (size_t) tab_.head_dim,
                                                tab_.head_dim);
                            }
                        } else {
                            float * pbase = pdst + i * E;
                            for (int32_t hd = 0; hd < pp_.n_heads; ++hd) {
                                q4_ple_decode_row(tab_, rbuf[hd], pbase + (size_t) hd * (size_t) tab_.head_dim);
                            }
                        }
                    }
                }
            },
            16);
        put_area(rec, lay_.off_rope, rope, (size_t) (T * n_rot) * 4, (size_t) (Tcap * n_rot) * 4, opt_.zero_tail);
        put_area(rec, lay_.off_rope_pool, pool, (size_t) n_new * (size_t) n_rot * 4,
                 (size_t) lay_.pools_cap * (size_t) n_rot * 4, opt_.zero_tail);
        const size_t elem_b = bf16_io ? 2u : 4u;
        const size_t en     = (embd || te != nullptr) ? (size_t) (T * E) * elem_b : 0u;
        put_area(rec, lay_.off_embd, edst, en, (size_t) (Tcap * E) * 4, opt_.zero_tail);
        if (lay_.dims.ple) {
            put_area(rec, lay_.off_ple, pdst, (size_t) (T * E) * elem_b, (size_t) (Tcap * E) * 4, opt_.zero_tail);
        }
    } else {
    // ---- RoPE rows: the input's rotary position; each new pool at [t, y, x, t] of its first cell
    {
        auto * rope = reinterpret_cast<float *>(rec + o_rope);
        if (opt_.pool != nullptr && T >= 32) {
            opt_.pool->parallel_for(
                T,
                [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        int32_t prope[4];
                        q4_input_pos(rp_, embd, pin.data() + i * 4, prope);
                        q4_rope_row(rp_, prope, rope + i * n_rot);
                    }
                },
                16);
        } else {
            for (int64_t i = 0; i < T; ++i) {
                int32_t prope[4];
                q4_input_pos(rp_, embd, pin.data() + i * 4, prope);
                q4_rope_row(rp_, prope, rope + i * n_rot);
            }
        }
        if (compact_tot == 0u) {
            put_area(rec, o_rope, rope, (size_t) (T * n_rot) * 4, (size_t) (Tcap * n_rot) * 4, opt_.zero_tail);
        }
        auto *        pool  = reinterpret_cast<float *>(rec + o_rpool);
        const int32_t n_new = h.n_pools - h.pool0;
        if (opt_.pool != nullptr && n_new >= 32) {
            opt_.pool->parallel_for(
                n_new,
                [&](int64_t b, int64_t e) {
                    for (int64_t k = b; k < e; ++k) {
                        const q4_cell & c0   = cells[(int64_t) (h.pool0 + k) * kpool_];
                        const int32_t   p[4] = { c0.t, c0.y, c0.x, c0.t };
                        q4_rope_row(rp_, p, pool + k * n_rot);
                    }
                },
                16);
        } else {
            for (int32_t k = 0; k < n_new; ++k) {
                const q4_cell & c0   = cells[(int64_t) (h.pool0 + k) * kpool_];
                const int32_t   p[4] = { c0.t, c0.y, c0.x, c0.t };
                q4_rope_row(rp_, p, pool + (int64_t) k * n_rot);
            }
        }
        if (compact_tot == 0u) {
            put_area(rec, o_rpool, pool, (size_t) n_new * (size_t) n_rot * 4,
                     (size_t) lay_.pools_cap * (size_t) n_rot * 4, opt_.zero_tail);
        }
    }

    // ---- embedding rows, or the token rows decoded on the host
    {
        auto * dst = reinterpret_cast<float *>(rec + o_embd);
        size_t n   = 0;
        if (embd) {
            n = (size_t) (T * E) * 4;
            std::memcpy(dst, in.embd, n);
        } else if (opt_.tok_rows) {
            const q4::gguf_tensor * te = m_.w().tok_embd;
            const uint64_t          rb = q4::row_bytes(te->type, E);
            if (opt_.pool != nullptr && T >= 32) {
                opt_.pool->parallel_for(
                    T,
                    [&](int64_t b, int64_t e) {
                        for (int64_t i = b; i < e; ++i) {
                            q4::dequantize_row(te->type, te->data + (uint64_t) in.tokens[i] * rb, dst + i * E, E);
                        }
                    },
                    16);
            } else {
                for (int64_t i = skip_n; i < T; ++i) {
                    q4::dequantize_row(te->type, te->data + (uint64_t) in.tokens[i] * rb, dst + i * E, E);
                }
            }
            n = (size_t) (T * E) * 4;
        }
        if (compact_tot == 0u) {
            put_area(rec, o_embd, dst, n, (size_t) (Tcap * E) * 4, opt_.zero_tail);
        }
    }

    // ---- PLE rows through the row cache (q4_dev_ple.h), or straight from the mapped table
    if (lay_.dims.ple) {
        auto * dst = reinterpret_cast<float *>(rec + o_ple);
        if (ple_ != nullptr) {
            ple_->gather(rows_.data(), rows_.size(), dst, opt_.ple_prefetch, opt_.pool);
        } else if (opt_.pool != nullptr && rows_.size() >= 512) {
            opt_.pool->parallel_for(
                (int64_t) rows_.size(),
                [&](int64_t b, int64_t e) {
                    for (int64_t r = b; r < e; ++r) {
                        q4_ple_decode_row(tab_, rows_[(size_t) r], dst + (size_t) r * (size_t) tab_.head_dim);
                    }
                },
                32);
        } else {
            const size_t r0 = (size_t) skip_n * (size_t) pp_.n_heads;
            if (tab_.fitq != nullptr && tab_.fitq->fq != nullptr && r0 < rows_.size()) {
                const auto & fs = *tab_.fitq->fq;
                for (size_t r = r0; r < rows_.size(); ++r) {
                    uint64_t rr = rows_[r];
                    for (const auto & sh : fs.shards) {
                        if (rr < (uint64_t) sh.rows) {
                            const uint8_t * ptr =
                                (sh.code < 0)
                                    ? (sh.data + rr * (uint64_t) sh.stride)
                                    : reinterpret_cast<const uint8_t *>(
                                          reinterpret_cast<const uint32_t *>(sh.data) + rr * (uint64_t) sh.stride);
#if defined(__GNUC__) || defined(__clang__)
                            __builtin_prefetch(ptr, 0, 0);
                            __builtin_prefetch(ptr + 64, 0, 0);
                            __builtin_prefetch(sh.scale + rr, 0, 0);
#endif
                            break;
                        }
                        rr -= (uint64_t) sh.rows;
                    }
                }
            }
            for (size_t r = r0; r < rows_.size(); ++r) {
                q4_ple_decode_row(tab_, rows_[r], dst + r * (size_t) tab_.head_dim);
            }
        }
        if (compact_tot == 0u) {
            put_area(rec, o_ple, dst, (size_t) (T * E) * 4, (size_t) (Tcap * E) * 4, opt_.zero_tail);
        }
    }
    }

    // ---- the output rows
    {
        auto * out = reinterpret_cast<int32_t *>(rec + o_out);
        for (int32_t i = 0; i < in.n_out; ++i) {
            out[i] = in.out ? in.out[i] : (int32_t) (T - in.n_out + i);
        }
        if (compact_tot == 0u) {
            put_area(rec, o_out, out, (size_t) in.n_out * 4, (size_t) Tcap * 4, opt_.zero_tail);
        }
    }

    // ---- the MTP input
    if (compact_tot > 0u) {
        ranges_.clear();
        ranges_.emplace_back(0u, compact_tot);
    } else if (lay_.dims.mtp) {
        const size_t n = (size_t) lay_.dims.hc_dim * 4;
        put_area(rec, lay_.off_mtp_h, in.mtp_h, in.mtp_h ? n : 0, n);
    }
    undo.armed = false;
    return h;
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
        te = m_.w().mtp_tok_embd != nullptr ? m_.w().mtp_tok_embd : m_.w().tok_embd;
        if (te == nullptr) {
            fail("a draft step with host token rows, but the model has no token embedding");
        }
    }

    const bool compact = (flags & 4096) != 0 && !opt_.zero_tail;
    auto       a16     = [](uint32_t v) -> uint32_t { return (v + 15u) & ~15u; };
    auto       a64     = [](uint32_t v) -> uint32_t { return (v + 63u) & ~63u; };
    uint32_t o_tok = lay_.off_tok, o_pin = lay_.off_pin, o_rope = lay_.off_rope, o_rpool = lay_.off_rope_pool;
    uint32_t o_embd = lay_.off_embd, o_out = lay_.off_out, compact_tot = 0u;
    if (compact) {
        const uint32_t max_np = kpool_ > 0 ? 1u : 0u;
        o_tok       = q4_step_header_bytes;
        o_pin       = a16(o_tok + 4u);
        o_out       = a16(o_pin + 16u);
        o_rope      = a64(o_out + 4u);
        o_rpool     = a64(o_rope + (uint32_t) n_rot * 4u);
        o_embd      = a64(o_rpool + max_np * (uint32_t) n_rot * 4u);
        compact_tot = o_embd + (uint32_t) E * 4u;
        if (compact_tot > lay_.bytes) {
            o_tok = lay_.off_tok; o_pin = lay_.off_pin; o_rope = lay_.off_rope; o_rpool = lay_.off_rope_pool;
            o_embd = lay_.off_embd; o_out = lay_.off_out; compact_tot = 0u;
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
    h.off_tok       = o_tok;
    h.off_pin       = o_pin;
    h.off_rope      = o_rope;
    h.off_rope_pool = o_rpool;
    h.off_embd      = o_embd;
    h.off_ple       = lay_.off_ple;
    h.off_out       = o_out;
    h.off_mtp_h     = lay_.off_mtp_h;
    begin_record(rec);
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
        auto * t = reinterpret_cast<int32_t *>(rec + o_tok);
        t[0]     = tok;
        const int32_t pin[4] = { pos, pos, pos, 0 };
        if (compact_tot > 0u) {
            std::memcpy(rec + o_pin, pin, 16);
        } else {
            put_area(rec, o_tok, t, 4, (size_t) Tcap * 4);
            put_area(rec, o_pin, pin, 16, (size_t) Tcap * 16);
        }
    }
    {
        auto * rope = reinterpret_cast<float *>(rec + o_rope);
        const int32_t p[4] = { pos, pos, pos, 0 };
        q4_rope_row(rp_, p, rope);  // the input's rotary position (a token: pin as it stands)
        auto *        pool  = reinterpret_cast<float *>(rec + o_rpool);
        const int32_t n_new = h.n_pools - h.pool0;
        for (int32_t k = 0; k < n_new; ++k) {
            const q4_cell & c0    = mtp_cells[(int64_t) (h.pool0 + k) * kpool_];
            const int32_t   pk[4] = { c0.t, c0.y, c0.x, c0.t };  // [t, y, x, t] of the pool's first cell
            q4_rope_row(rp_, pk, pool + (int64_t) k * n_rot);
        }
        if (compact_tot == 0u) {
            put_area(rec, o_rope, rope, (size_t) n_rot * 4, (size_t) (Tcap * n_rot) * 4);
            put_area(rec, o_rpool, pool, (size_t) n_new * (size_t) n_rot * 4,
                     (size_t) lay_.pools_cap * (size_t) n_rot * 4);
        }
    }
    {
        const int32_t out = 0;
        auto *        dst = reinterpret_cast<float *>(rec + o_embd);
        size_t        n   = 0;
        if (te != nullptr) {  // the MTP block's embedding rows decoded on the host (3.3), as build's token rows
            q4::dequantize_row(te->type, te->data + (uint64_t) tok * q4::row_bytes(te->type, E), dst, E);
            n = (size_t) E * 4;
        }
        if (compact_tot > 0u) {
            std::memcpy(rec + o_out, &out, 4);
            ranges_.clear();
            ranges_.emplace_back(0u, compact_tot);
        } else {
            put_area(rec, o_out, &out, 4, (size_t) Tcap * 4);
            put_area(rec, o_embd, dst, n, (size_t) (Tcap * E) * 4);
            if (lay_.dims.ple) {
                put_area(rec, lay_.off_ple, nullptr, 0, (size_t) (Tcap * E) * 4);
            }
            if (lay_.dims.mtp) {
                put_area(rec, lay_.off_mtp_h, nullptr, 0, (size_t) lay_.dims.hc_dim * 4);
            }
        }
    }
    return h;
}

q4_step q4_step_builder::build_batch(q4_cells * const * seq_cells, const int32_t * tokens, const int32_t * slots,
                                     int32_t B, int32_t flags, uint8_t * rec, q4_batch_item * out_items,
                                     float * pool_rope_out, bool * any_pool_out) {
    const q4::hparams & hp    = m_.hp();
    const int64_t       E     = (int64_t) hp.n_embd;
    const int32_t       n_rot = rp_.n_rot;
    const int64_t       Tcap  = lay_.dims.T_cap;

    if (B < 1 || B > Tcap) {
        fail("batch size " + std::to_string(B) + " is outside 1.." + std::to_string(Tcap));
    }
    if (seq_cells == nullptr || tokens == nullptr || slots == nullptr || out_items == nullptr) {
        fail("build_batch: null arguments");
    }
    if (rec == nullptr || (reinterpret_cast<uintptr_t>(rec) & 15) != 0) {
        fail("the record must be 16-byte aligned");
    }
    if (opt_.tok_rows && m_.w().tok_embd == nullptr) {
        fail("host token rows asked for, but the model has no token embedding");
    }
    for (int32_t b = 0; b < B; ++b) {
        if (seq_cells[b] == nullptr) {
            fail("build_batch: null cells for item " + std::to_string(b));
        }
        if (tokens[b] < 0 || (uint32_t) tokens[b] >= hp.n_vocab) {
            fail("token " + std::to_string(tokens[b]) + " is out of the vocabulary");
        }
        if (slots[b] < 0 || (opt_.n_slots > 0 && slots[b] >= opt_.n_slots)) {
            fail("slot " + std::to_string(slots[b]) + " is not a sequence slot");
        }
    }

    q4_step h{};
    h.T             = B;
    h.n0            = 0;
    h.slot          = slots[0];
    h.n_out         = B;
    h.flags         = flags & (q4_step_mtp | q4_step_repeatable);
    if (opt_.tok_rows) {
        h.flags |= q4_step_tok_rows;
    }
    h.n_pools       = 0;
    h.pool0         = 0;
    h.off_tok       = lay_.off_tok;
    h.off_pin       = lay_.off_pin;
    h.off_rope      = lay_.off_rope;
    h.off_rope_pool = lay_.off_rope_pool;
    h.off_embd      = lay_.off_embd;
    h.off_ple       = lay_.off_ple;
    h.off_out       = lay_.off_out;
    h.off_mtp_h     = lay_.off_mtp_h;

    begin_record(rec);
    std::memset(rec, 0, q4_step_header_bytes);
    std::memcpy(rec, &h, sizeof h);

    std::vector<int64_t> prev_len((size_t) B);
    for (int32_t b = 0; b < B; ++b) {
        prev_len[(size_t) b] = seq_cells[b]->size();
    }
    struct undo_all {
        q4_cells * const *          c;
        const std::vector<int64_t> & n;
        bool                        armed = true;
        ~undo_all() {
            if (armed) {
                for (size_t b = 0; b < n.size(); ++b) {
                    c[b]->truncate(n[b]);
                }
            }
        }
    } undo{seq_cells, prev_len};

    auto *   tok_dst  = reinterpret_cast<int32_t *>(rec + lay_.off_tok);
    auto *   pin_dst  = reinterpret_cast<int32_t *>(rec + lay_.off_pin);
    auto *   rope_dst = reinterpret_cast<float *>(rec + lay_.off_rope);
    bool     any_pool = false;
    for (int32_t b = 0; b < B; ++b) {
        q4_cells &    cells = *seq_cells[b];
        const int64_t n0    = cells.size();
        const int32_t pos   = cells.pos_max() + 1;
        q4_cell       c;
        c.tok = tokens[b];
        c.t   = pos;
        c.y   = pos;
        c.x   = pos;
        cells.push(c);

        tok_dst[b] = tokens[b];
        const int32_t pin[4] = { pos, pos, pos, 0 };
        std::memcpy(pin_dst + (int64_t) b * 4, pin, 16);
        int32_t prope[4];
        q4_input_pos(rp_, false, pin, prope);
        q4_rope_row(rp_, prope, rope_dst + (int64_t) b * n_rot);

        q4_batch_item bi{};
        bi.slot    = slots[b];
        bi.n0      = (int32_t) n0;
        bi.n_pools = kpool_ > 0 ? (int32_t) ((n0 + 1) / kpool_) : 0;
        bi.pool0   = kpool_ > 0 ? (int32_t) (n0 / kpool_) : 0;
        out_items[b] = bi;
        if (bi.n_pools > bi.pool0 && pool_rope_out != nullptr) {
            const q4_cell & c0    = cells[(int64_t) bi.pool0 * kpool_];
            const int32_t   pk[4] = { c0.t, c0.y, c0.x, c0.t };
            q4_rope_row(rp_, pk, pool_rope_out + (int64_t) b * n_rot);
            any_pool = true;
        }
    }
    if (any_pool_out != nullptr) {
        *any_pool_out = any_pool;
    }
    put_area(rec, lay_.off_tok, tok_dst, (size_t) B * 4, (size_t) Tcap * 4);
    put_area(rec, lay_.off_pin, pin_dst, (size_t) B * 16, (size_t) Tcap * 16);
    put_area(rec, lay_.off_rope, rope_dst, (size_t) ((int64_t) B * n_rot) * 4, (size_t) (Tcap * n_rot) * 4);
    put_area(rec, lay_.off_rope_pool, nullptr, 0, (size_t) lay_.pools_cap * (size_t) n_rot * 4);

    // Token embeddings [B][E]
    {
        auto * dst = reinterpret_cast<float *>(rec + lay_.off_embd);
        size_t n   = 0;
        if (opt_.tok_rows) {
            const q4::gguf_tensor * te = m_.w().tok_embd;
            const uint64_t          rb = q4::row_bytes(te->type, E);
            for (int32_t b = 0; b < B; ++b) {
                q4::dequantize_row(te->type, te->data + (uint64_t) tokens[b] * rb, dst + (int64_t) b * E, E);
            }
            n = (size_t) ((int64_t) B * E) * 4;
        }
        put_area(rec, lay_.off_embd, dst, n, (size_t) (Tcap * E) * 4);
    }

    // PLE rows [B][n_heads] -> [B][E]
    if (lay_.dims.ple) {
        rows_.resize((size_t) ((int64_t) B * pp_.n_heads));
        for (int32_t b = 0; b < B; ++b) {
            q4_ple_rows(pp_, *seq_cells[b], 1, false, rows_.data() + (size_t) b * (size_t) pp_.n_heads);
        }
        auto * dst = reinterpret_cast<float *>(rec + lay_.off_ple);
        if (ple_ != nullptr) {
            ple_->gather(rows_.data(), rows_.size(), dst, opt_.ple_prefetch, opt_.pool);
        } else {
            for (size_t r = 0; r < rows_.size(); ++r) {
                q4_ple_decode_row(tab_, rows_[r], dst + r * (size_t) tab_.head_dim);
            }
        }
        put_area(rec, lay_.off_ple, dst, (size_t) ((int64_t) B * E) * 4, (size_t) (Tcap * E) * 4);
    }

    {
        auto * out = reinterpret_cast<int32_t *>(rec + lay_.off_out);
        for (int32_t b = 0; b < B; ++b) {
            out[b] = b;
        }
        put_area(rec, lay_.off_out, out, (size_t) B * 4, (size_t) Tcap * 4);
    }
    if (lay_.dims.mtp) {
        put_area(rec, lay_.off_mtp_h, nullptr, 0, (size_t) lay_.dims.hc_dim * 4);
    }
    undo.armed = false;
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
    q4_kv_layout L;
    L.kv_type        = kv_type;
    const int32_t kp = has_qsa(hp) ? (int32_t) hp.kpool : 0;
    L.page_cells     = kp > 0 ? (int32_t) std::lcm(256, kp) : 256;
    L.k_off.assign(hp.n_layer_all, q4_none);
    L.v_off.assign(hp.n_layer_all, q4_none);
    L.kp_off.assign(hp.n_layer_all, q4_none);
    const uint64_t rb   = q4_kv_row_bytes(kv_type, (int32_t) hp.head_dim);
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
        const uint64_t kv = (uint64_t) L.page_cells * hp.n_head_kv[il] * rb;
        L.k_off[il]       = part(kv);
        L.v_off[il]       = part(kv);
        if (hp.is_qsa(il)) {
            // the pooled keys, in the KV type (3.6)
            L.kp_off[il] = part((uint64_t) (L.page_cells / kp) *
                                q4_kv_row_bytes(kv_type, (int32_t) hp.indexer_head_size));
        }
    }
    L.page_bytes = std::max<uint64_t>(at, 256);
    return L;
}

q4_kv_pages::q4_kv_pages(int32_t n_pages, int32_t page_cells, int32_t n_slots, int32_t max_pages, int32_t n_dev,
                         int32_t window) :
    page_cells_(page_cells),
    n_slots_(n_slots),
    max_pages_(max_pages) {
    if (n_pages < 0 || page_cells < 1 || n_slots < 1 || max_pages < 1 || window < 0) {
        fail("q4_kv_pages: bad geometry");
    }
    n_dev_  = n_dev < 0 || n_dev > n_pages ? n_pages : n_dev;
    window_ = n_dev_ < n_pages ? window : 0;
    tab_.assign((size_t) n_slots * (size_t) max_pages, -1);
    count_.assign((size_t) n_slots, 0);
    // the lowest page is handed out first (VRAM pages, then host pages)
    for (int32_t i = n_dev_ - 1; i >= 0; --i) {
        free_.push_back(i);
    }
    for (int32_t i = n_pages - 1; i >= n_dev_; --i) {
        free_host_.push_back(i);
    }
}

int32_t q4_kv_pages::take_page(bool host_first) {
    std::vector<int32_t> & a    = host_first ? free_host_ : free_;
    std::vector<int32_t> & b    = host_first ? free_ : free_host_;
    std::vector<int32_t> & from = !a.empty() ? a : b;
    const int32_t          p    = from.back();
    from.pop_back();
    return p;
}

void q4_kv_pages::give_page(int32_t p) {
    (p < n_dev_ ? free_ : free_host_).push_back(p);
}

std::vector<std::pair<int32_t, int32_t>> q4_kv_pages::take_moves() {
    std::vector<std::pair<int32_t, int32_t>> m;
    m.swap(moves_);
    return m;
}

int32_t q4_kv_pages::n_on_dev(int32_t slot) const {
    int32_t n = 0;
    for (int32_t k = 0; slot >= 0 && slot < n_slots_ && k < count_[(size_t) slot]; ++k) {
        n += tab_[(size_t) slot * (size_t) max_pages_ + (size_t) k] < n_dev_ ? 1 : 0;
    }
    return n;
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
    if (need - have > (int64_t) n_free()) {
        return false;
    }
    // streaming: the slot's pages that leave its newest window_ go to host pages first (their VRAM pages are then free
    // for the new ones); a new page inside the window comes from VRAM while there is one, one outside it from RAM
    const int32_t keep_from = window_ > 0 ? std::max<int32_t>(0, (int32_t) need - window_) : 0;
    for (int32_t k = 0; k < std::min<int32_t>(have, keep_from) && !free_host_.empty(); ++k) {
        int32_t & e = tab_[(size_t) slot * (size_t) max_pages_ + (size_t) k];
        if (e < n_dev_) {
            const int32_t to = free_host_.back();
            free_host_.pop_back();
            moves_.emplace_back(e, to);  // (written before: the device copies it)
            free_.push_back(e);
            e = to;
        }
    }
    for (int32_t k = have; k < (int32_t) need; ++k) {
        tab_[(size_t) slot * (size_t) max_pages_ + (size_t) k] = take_page(k < keep_from);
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
        give_page(e);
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
    if ((int64_t) n > (int64_t) n_free() + (int64_t) count_[(size_t) dst]) {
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
