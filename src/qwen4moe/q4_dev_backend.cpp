// Project Maya - qwen4moe
//
// q4_dev_backend.cpp - the q4::backend contract (q4_backend.h) over any q4_dev_ops (docs/qwen4moe/GPU_DESIGN.md 3.9;
// row G12 of section 8): sequences as state slots and KV pages, appends cut into steps (q4_step_builder, then the
// schedule of q4_dev_forward.cpp), logits rows read back, restore points, taps. make_dev_backend runs it over the
// q4_dev_ops it is given: the CUDA/HIP one (gpu/q4g_backend.cu: make_gpu_backend), or the CPU emulation's in the tests.
//
// Step 1 of G12 (one device; the routed experts that do not fit VRAM in RAM or read from the drive, and the KV pages
// in RAM from 64K up: q4_dev_tiers.h): F32, F16 and Q8_0 KV; token inputs (embedding rows are refused: the
// backend says embd_input = false); restore points are host copies of the state block; the MTP block of the model
// file alongside the trunk and draft()/draft_p() as one draft step per token (design 6.4; the draft sampler on the
// host, over the logits row read back).
//
// STATE AS BYTES (state_io): the reference's record, byte for byte (docs/qwen4moe/STATE.md sections 1 to 3, the bytes
// q4_ref.cpp seq_save/seq_save_fixed writes), read out of and into the device's own memory through q4_dev_ops::copy:
// the cells, every layer's K and V rows and pooled keys of the pages (per slot, only the rows the sequence uses), the
// raw keys of every cell (the backend keeps them per cell for each QSA layer, in the KV type, for a cut into a block
// that is already pooled to re-pool it as the reference does), the recurrent (GDN) state, the PLE convolution
// window, the last hidden state, and the MTP block's memory. A file written here loads on the reference and one
// written there loads here. Every length, the geometry and the MTP flag are checked before anything changes, and a
// record of another K/V type has another size and is refused.

#include "q4_dev_forward.h"
#include "q4_dev_tiers.h"
#include "q4_exl3.h"
#include "q4_model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>

namespace {

using q4::error;

std::string fmt_mib(uint64_t b) {
    return std::to_string((b + (1u << 19)) >> 20) + " MiB";
}

// ---- the state records (docs/qwen4moe/STATE.md): the reference's little-endian bytes ------------------------------

constexpr uint32_t k_state_magic   = 0x53523451u;  // "Q4RS", a whole sequence state
constexpr uint32_t k_state_version = 1;
constexpr uint32_t k_fixed_magic   = 0x46523451u;  // "Q4RF", a restore point
constexpr uint32_t k_fixed_version = 1;

struct st_writer {  // the reference's writer (q4_ref.cpp): numbers little-endian, buffers as count then values
    std::vector<uint8_t> & out;
    void bytes(const void * p, size_t k) {
        if (k == 0) {
            return;  // (an empty buffer's data() may be null)
        }
        const uint8_t * b = static_cast<const uint8_t *>(p);
        out.insert(out.end(), b, b + k);
    }
    void u32(uint32_t v) { bytes(&v, 4); }
    void u64(uint64_t v) { bytes(&v, 8); }
};

struct st_reader {  // trusts no length: every take() is checked against the bytes that are left
    const uint8_t * p    = nullptr;
    size_t          n    = 0;
    size_t          off  = 0;
    const char *    kind = "sequence state";
    size_t          left() const { return n - off; }
    const uint8_t * take(size_t k) {
        if (k > left()) {
            throw error(std::string(kind) + ": truncated data");
        }
        const uint8_t * q = p + off;
        off += k;
        return q;
    }
    uint32_t u32() {
        uint32_t v;
        std::memcpy(&v, take(4), 4);
        return v;
    }
    uint64_t u64() {
        uint64_t v;
        std::memcpy(&v, take(8), 8);
        return v;
    }
    void expect_end() const {
        if (off != n) {
            throw error(std::string(kind) + ": trailing bytes");
        }
    }
};

// A checked record, as the segments the copying pass needs: nothing is written to the device before the last check
// has passed (the points of a validated record are the input to apply_*).
struct st_view {
    int64_t        n     = 0;  // inputs
    const uint8_t *cells = nullptr;  // n cells, 16 bytes each
    struct mem {
        std::vector<const uint8_t *> k, v, kraw, kpool;  // per attention layer of the memory
    };
    mem trunk, mtp;
    std::vector<std::pair<const uint8_t *, const uint8_t *>> gdn;  // (conv, ssm) per linear layer
    const uint8_t *                                          ple  = nullptr;
    const uint8_t *                                          last = nullptr;
};

class dev_backend final : public q4::backend {
  public:
    dev_backend(const q4::model & m, const q4::gpu_backend_options & opt, std::unique_ptr<q4_dev_ops> ops) :
        m_(m), opt_(opt), ops_(std::move(ops)) {
        const q4::hparams & hp = m.hp();
        if (!ops_ || ops_->n_devices() < 1) {
            throw error("GPU backend: no device");
        }
        fb_ = dynamic_cast<q4_dev_fb *>(ops_.get());
        if (fb_ == nullptr) {
            throw error("GPU backend: the device library has no fallback kernels");
        }
        if (opt.kv_type == "f32") {
            kv_type_ = q4::T_F32;
        } else if (opt.kv_type == "f16") {
            kv_type_ = q4::T_F16;
        } else if (opt.kv_type == "q8") {
            kv_type_ = q4::T_Q8_0;
        } else {
            throw error("GPU backend: unknown KV type " + opt.kv_type + " (f16, q8 or f32)");
        }
        if (opt.n_ctx < 1 || opt.n_seq_max < 1 || opt.n_ubatch < 1) {
            throw error("GPU backend: n_ctx, n_seq_max and n_ubatch must be at least 1");
        }
        if (hp.n_expert == 0) {
            throw error("GPU backend: a model without routed experts is not supported");
        }
        const q4_dev_info di = ops_->info(0);
        fb_->set_fast(!opt.repeatable && std::getenv("MAYA_Q4_GPU_FAST") != nullptr);
        L_   = q4_launch{0, q4_queue_compute};
        Tc_  = (int32_t) std::min<uint32_t>(opt.n_ubatch, 4096);
        n_s_ = opt.n_seq_max;

        // the MTP block (6.4): the block of the model file only (a separate MTP file drafts with its own embedding
        // and output, which the plan does not hold yet)
        mtp_ = opt.mtp;
        if (mtp_ && !m.has_mtp()) {
            throw error("GPU backend: MTP was requested, but " + m.mtp_note());
        }
        if (mtp_ && (m.w().mtp_tok_embd != m.w().tok_embd || m.w().mtp_output != m.w().output)) {
            throw error("GPU backend: an MTP block from a separate file is not built yet (its own embedding and output)");
        }

        // state slots, KV pages, the record, the scratch: planned first, the weights get the memory they leave
        sl_       = q4_plan_state(hp, 0, (int32_t) hp.n_layer, true, mtp_, kv_type_);
        kl_       = q4_plan_kv(hp, 0, (int32_t) hp.n_layer, mtp_, kv_type_);

        // the layers of a state record (docs/qwen4moe/STATE.md section 2): the trunk's attention layers and its
        // linear layers in layer order, and the MTP block's one layer. A record is one device's whole state, so the
        // layers must all be here.
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            if (hp.is_recr[il]) {
                gdn_layers_.push_back((int32_t) il);
            } else {
                attn_layers_.push_back((int32_t) il);
            }
        }
        if (mtp_) {
            mtp_layers_.push_back((int32_t) hp.n_layer);
        }
        for (int32_t il : attn_layers_) {
            if (kl_.k_off[(size_t) il] == q4_none || kl_.v_off[(size_t) il] == q4_none) {
                throw error("GPU backend: layer " + std::to_string(il) + " is not on this device; a state record "
                            "holds every layer of the model");
            }
        }
        for (int32_t il : gdn_layers_) {
            if (sl_.conv[(size_t) il] == q4_none || sl_.ssm[(size_t) il] == q4_none) {
                throw error("GPU backend: layer " + std::to_string(il) + " is not on this device; a state record "
                            "holds every layer of the model");
            }
        }
        for (int32_t il : mtp_layers_) {
            if (hp.is_recr[(size_t) il] || kl_.k_off[(size_t) il] == q4_none || kl_.v_off[(size_t) il] == q4_none) {
                throw error("GPU backend: the MTP block's layer " + std::to_string(il) +
                            " is not an attention layer on this device; a state record cannot hold it");
            }
        }
        if (sl_.last_h == q4_none) {
            throw error("GPU backend: the device does not hold the model's end, so its state cannot be written");
        }

        // The raw indexer keys of every cell (docs/qwen4moe/STATE.md section 2): a record holds them for every cell,
        // and a cut into a block that is already pooled re-pools that block from them, so every QSA layer keeps
        // them per cell, in the KV type, beside the unfinished pool of the state block (design 3.6/3.7). One row
        // per cell of a slot: n_ctx rows, per sequence. The plan (below) says which layers are QSA layers; the
        // memory plan must leave their bytes, so it is given the most they can take: every attention layer the
        // hyperparameters call QSA (the plan's QSA layers are those that also have an indexer).
        const auto align = [](uint64_t v, uint64_t a) { return (v + a - 1) / a * a; };
        {
            uint64_t most = 0;
            for (uint32_t il = 0; il < hp.n_layer_all && il < hp.is_recr.size(); ++il) {
                if (!hp.is_recr[il] && hp.is_qsa(il)) {
                    most = align(most + (uint64_t) opt.n_ctx * kraw_row_bytes(), 256);
                }
            }
            kraw_need_ = align(most, 256) * (uint64_t) n_s_;
        }

        max_pg_   = (int32_t) ((opt.n_ctx + kl_.page_cells - 1) / kl_.page_cells);
        pages_.reset(new q4_kv_pages(n_s_ * max_pg_, kl_.page_cells, n_s_, max_pg_));
        q4_step_options so;
        so.tok_rows = true;
        so.n_slots  = n_s_;
        builder_.reset(new q4_step_builder(m, Tc_, false, so, nullptr));
        const q4_step_layout & lay = builder_->layout();
        const int64_t  k0      = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const int64_t  np      = hp.kpool > 0 ? opt.n_ctx / hp.kpool + 1 : 0;
        out_cap_               = std::min<int32_t>(64, Tc_);
        const uint64_t b_state = sl_.slot_bytes * (uint64_t) n_s_;
        const uint64_t b_pages = kl_.page_bytes * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const uint64_t b_ptab  = sizeof(int32_t) * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const uint64_t b_i32   = sizeof(int32_t) * (uint64_t) (Tc_ * (k0 + np));
        const uint64_t b_f32   = sizeof(float) * (uint64_t) (Tc_ * k0);
        const uint64_t b_logit = sizeof(float) * (uint64_t) out_cap_ * hp.n_vocab;
        const std::vector<uint64_t> b_bufs = q4_dev_forward_bufs(m, Tc_, opt.n_ctx, mtp_);
        rec_h_.assign(lay.bytes + 16, 0);
        const uint64_t kv_bytes = b_pages;

        // weights on device 0 (the token embedding stays on the host: its rows come in the record); the routed
        // experts that do not fit VRAM in RAM or on the drive (q4_dev_tiers.h), the KV pages in RAM from 64K up
        q4w_options wo;
        wo.mtp     = mtp_;
        wo.embd    = 0;
        wo.backend = di.backend;
        const q4_mem_knobs knobs = q4_mem_knobs_env();
        const q4_mem_need  need  = dev_need(m, lay.bytes, kv_bytes);
        q4_mem_split       ms;
        const bool         split = plan_split(m, wo, need, knobs, opt);  // several devices, every weight in VRAM
        if (!split) {
            ms = q4_mem_plan(m, wo, di, opt.vram_reserve, opt.ram_experts, need, knobs, plan_);
        }
        q4w_upload(*ops_, plan_);
        tiers_.reset(new q4_expert_tiers(*ops_, plan_, Tc_, ms.hot, opt.lane_threads));
        tiers_->profile_out = knobs.profile_out;

        // the raw indexer keys' rows (see above), now that the plan names the QSA layers
        uint64_t kraw_at = 0;
        kraw_off_.assign(hp.n_layer_all, q4_none);
        for (size_t il = 0; il < kraw_off_.size() && il < plan_.dev.layers.size(); ++il) {
            if (!plan_.dev.layers[il].qsa) {
                continue;
            }
            if (kl_.k_off[il] == q4_none) {
                throw error("GPU backend: the indexer keys of layer " + std::to_string(il) + " have no KV pages");
            }
            kraw_off_[il] = kraw_at;
            kraw_at       = align(kraw_at + (uint64_t) opt.n_ctx * kraw_row_bytes(), 256);
        }
        if (kraw_at > 0) {
            kraw_slot_   = align(kraw_at, 256);
            f_.kraw      = static_cast<uint8_t *>(take(kraw_slot_ * (uint64_t) n_s_));
            f_.kraw_slot = kraw_slot_;
            ops_->fill(L_, f_.kraw, 0, (size_t) (kraw_slot_ * (uint64_t) n_s_));
        }
        f_.kraw_off = kraw_off_;

        f_.ops       = ops_.get();
        f_.fb        = fb_;
        f_.m         = &m;
        f_.plan      = &plan_;
        f_.lay       = &lay;
        f_.sl        = &sl_;
        f_.kl        = &kl_;
        f_.L         = L_;
        f_.T_cap     = Tc_;
        f_.n_ctx     = (int32_t) opt.n_ctx;
        f_.max_pages = max_pg_;
        f_.n_slots   = n_s_;
        f_.mtp       = mtp_;
        f_.tiers     = tiers_.get();
        f_.rec       = static_cast<uint8_t *>(take(lay.bytes));
        f_.state     = static_cast<uint8_t *>(take(b_state));
        ops_->fill(L_, f_.state, 0, (size_t) b_state);
        if (rp_on_dev()) {  // a sequence's newest restore point on the device (rp_take)
            for (int32_t s = 0; s < n_s_; ++s) {
                rp_dev_.push_back(static_cast<uint8_t *>(take(sl_.slot_bytes)));
            }
            rp_dev_id_.assign((size_t) n_s_, -1);
        }
        if (kl_.page_bytes > 0) {
            f_.pages = static_cast<uint8_t *>(ms.kv_ram ? tiers_->map_alloc(kv_bytes) : take(kv_bytes));
        }
        f_.page_tab = static_cast<int32_t *>(take(b_ptab));
        upload_pages(true);
        f_.dev_i32 = static_cast<int32_t *>(take(b_i32));
        f_.dev_f32 = static_cast<float *>(take(b_f32));
        if (ops_->mm_group_built()) {  // an MoE layer's grouped EXL3 matrices: gate, up and down of every expert
            f_.dev_gm = static_cast<q4a_mm_gm *>(take(3ull * hp.n_expert * sizeof(q4a_mm_gm)));
            f_.group  = std::getenv("MAYA_Q4_NO_GROUP") == nullptr;
        }
        // the device router (q4_fwd::droute): not with a drive tier (its ring is filled from the host) or expert
        // groups (routed on the host)
        if (f_.dev_gm != nullptr && ops_->route_built() && hp.n_expert_groups <= 1 &&
            (tiers_ == nullptr || tiers_->n_file() == 0)) {
            f_.dev_sel    = static_cast<int32_t *>(take(64 * sizeof(int32_t)));
            f_.dev_gn     = static_cast<int32_t *>(take(4 * sizeof(int32_t)));
            f_.dev_counts = static_cast<uint32_t *>(take((uint64_t) plan_.n_planned * hp.n_expert * sizeof(uint32_t)));
            ops_->fill(L_, f_.dev_counts, 0, (size_t) plan_.n_planned * hp.n_expert * sizeof(uint32_t));
            f_.droute = f_.group && std::getenv("MAYA_Q4_HOST_ROUTE") == nullptr;
        }
        f_.logits  = static_cast<float *>(take(b_logit));
        for (uint64_t n : b_bufs) {
            f_.buf.push_back(static_cast<float *>(take(n * sizeof(float))));
        }
        ops_->sync(L_);
        if (split) {
            setup_parts(lay.bytes, b_bufs, b_state, kv_bytes, b_ptab, b_i32, b_f32, b_logit);
        } else {
            setup_helpers(ms);
        }

        seqs_.resize((size_t) n_s_);
        info_.name          = di.backend;
        info_.description   = di.name + " (" + di.arch + "), " + opt.kv_type + " KV, weights " +
                            fmt_mib(plan_.dev_bytes.empty() ? 0 : plan_.dev_bytes[0]) + " in VRAM, step 1 kernels";
        uint64_t n_tier[3] = {0, 0, 0};  // trunk experts per tier
        for (uint32_t il = 0; il < hp.n_layer && il < plan_.host.layers.size(); ++il) {
            for (q4w_tier t : plan_.host.layers[il].expert_tier) {
                ++n_tier[(int) t];
            }
        }
        if (tiers_->n_ram() + tiers_->n_file() > 0) {
            info_.description += ", routed experts " + std::to_string(tiers_->n_vram()) + " in VRAM, " +
                                 std::to_string(tiers_->n_ram()) + " in RAM (" + fmt_mib(tiers_->ram_bytes()) + ")";
            if (tiers_->n_file() > 0) {
                info_.description += ", " + std::to_string(tiers_->n_file()) +
                                     " read from the drive when picked (slower; ring " +
                                     fmt_mib(tiers_->ring_bytes()) + ")";
            }
        }
        info_.description += helper_note_;  // the routed experts the helper GPUs hold (those of the RAM or drive tier)
        info_.description += split_note_;   // the layer split's ranges
        info_.n_vocab      = hp.n_vocab;
        info_.n_embd        = hp.n_embd;
        info_.n_ctx         = opt.n_ctx;
        info_.n_seq_max     = n_s_;
        info_.n_threads     = 1;
        info_.kv_type       = opt.kv_type;
        info_.experts_total = (uint64_t) hp.n_layer * hp.n_expert;
        info_.experts_vram  = n_tier[0];
        info_.experts_ram   = n_tier[1];
        info_.embd_input    = false;
        info_.mtp           = mtp_;
        if (mtp_) {
            info_.description += ", MTP block";
        }
        for (const std::string & n : ms.notes) {  // the memory plan's notes (the KV pages in RAM among them)
            info_.description += "; " + n;
        }
    }

    ~dev_backend() override {
        for (int p = 0; p < n_parts() && tiers_ != nullptr; ++p) {  // the device router's counts into the profile
            if (pf(p).dev_counts == nullptr) {
                continue;
            }
            try {
                std::vector<uint32_t> c((size_t) plan_.n_planned * m_.hp().n_expert);
                ops_->copy(pf(p).L, c.data(), pf(p).dev_counts, c.size() * sizeof(uint32_t));
                tiers_->add_counts(c);
            } catch (...) {
            }
        }
        try {
            ops_->sync(L_);
        } catch (...) {
        }
        for (void * p : allocs_) {
            try {
                ops_->release(0, p, q4_mem::device);
            } catch (...) {
            }
        }
        for (void * p : taps_dev_) {
            try {
                ops_->release(0, p, q4_mem::device);
            } catch (...) {
            }
        }
        for (const auto & h : helper_allocs_) {
            try {
                ops_->sync(q4_launch{h.first, q4_queue_compute});
                ops_->release(h.first, h.second, q4_mem::device);
            } catch (...) {
            }
        }
        try {
            tiers_.reset();  // the RAM tier, the ring, the KV pages in RAM (and the profile when asked)
        } catch (...) {
        }
        try {
            q4w_release(*ops_, plan_);
        } catch (...) {
        }
    }

    const q4::backend_info & info() const override { return info_; }

    q4::backend_memory memory() const override {
        q4::backend_memory b;
        for (uint64_t x : plan_.dev_bytes) {
            b.weights += x;
        }
        b.weights += plan_.host_bytes + plan_.ram_bytes + plan_.file_bytes;
        b.state_per_seq = sl_.slot_bytes * (uint64_t) n_parts();
        b.kv_per_input  = kl_.page_cells > 0 ? kl_.page_bytes / (uint64_t) kl_.page_cells : 0;
        for (int32_t s = 0; s < n_s_; ++s) {
            if (seqs_[(size_t) s].used) {
                b.sequences += sl_.slot_bytes + (uint64_t) pages_->n_pages(s) * kl_.page_bytes + kraw_slot_;
            }
        }
        b.restore_points = (uint64_t) rps_.size() * sl_.slot_bytes;
        b.vram_used      = alloc_bytes_;
        for (uint64_t x : plan_.dev_bytes) {
            b.vram_used += x;
        }
        b.ram_used = b.restore_points + tiers_->ram_bytes() + tiers_->ring_bytes() + tiers_->map_bytes();
        return b;
    }

    q4::backend_counters counters() const override {
        q4::backend_counters c = counters_;
        c.expert_hits          = tiers_->hits();  // the drive tier's ring
        c.expert_lookups       = tiers_->lookups();
        return c;
    }

    int32_t seq_new() override {
        for (int32_t s = 0; s < n_s_; ++s) {
            if (!seqs_[(size_t) s].used) {
                seqs_[(size_t) s].used = true;
                clear(s);
                return s;
            }
        }
        throw error("GPU backend: " + std::to_string(n_s_) + " sequences exist already");
    }

    void seq_free(int32_t seq) override {
        check_seq(seq);
        clear(seq);
        seqs_[(size_t) seq].used = false;
    }

    void seq_clear(int32_t seq) override {
        check_seq(seq);
        clear(seq);
    }

    void seq_copy(int32_t src, int32_t dst) override {
        check_seq(src);
        check_seq(dst);
        if (src == dst) {
            return;
        }
        const auto prs = pages_->copy(src, dst);
        for (int p = 0; p < n_parts(); ++p) {
            const q4_fwd & f = pf(p);
            for (const auto & pr : prs) {
                ops_->copy(f.L, f.pages + (uint64_t) pr.second * kl_.page_bytes,
                           f.pages + (uint64_t) pr.first * kl_.page_bytes, (size_t) kl_.page_bytes);
            }
            ops_->copy(f.L, slot_ptr_p(p, dst), slot_ptr_p(p, src), (size_t) sl_.slot_bytes);
        }
        // the raw indexer keys of every cell (a copy's cuts re-pool from them, as the source's do)
        const int64_t nk = seqs_[(size_t) src].cells.size();
        if (f_.kraw != nullptr && nk > 0) {
            const uint64_t rb = kraw_row_bytes();
            for (size_t il = 0; il < kraw_off_.size(); ++il) {
                if (kraw_off_[il] == q4_none) {
                    continue;
                }
                ops_->copy(pf(part_of((int32_t) il)).L, kraw_ptr(dst, (int32_t) il), kraw_ptr(src, (int32_t) il),
                           (size_t) ((uint64_t) nk * rb));
            }
        }
        seqs_[(size_t) dst].cells = seqs_[(size_t) src].cells;
        upload_pages(false);
    }

    int64_t seq_len(int32_t seq) const override {
        check_seq(seq);
        return seqs_[(size_t) seq].cells.size();
    }

    // --- state as bytes (docs/qwen4moe/STATE.md) --------------------------------------------------------------
    bool state_io() const override { return true; }

    void seq_write(int32_t seq, std::vector<uint8_t> & out) const override {
        check_seq(seq);
        const int64_t n = seqs_[(size_t) seq].cells.size();
        st_writer     w{out};
        w.u32(k_state_magic);
        w.u32(k_state_version);
        put_geometry(w);
        put_mem(w, seq, n, false);
        w.u32((uint32_t) gdn_layers_.size());
        for (int32_t il : gdn_layers_) {
            put_floats(w, part_of(il), seq, sl_.conv[(size_t) il], m_.hp().gdn_conv_state_floats());
            put_floats(w, part_of(il), seq, sl_.ssm[(size_t) il], m_.hp().gdn_ssm_state_floats());
        }
        put_floats(w, ple_part_, seq, sl_.ple_hist, m_.hp().ple_state_floats());
        put_floats(w, last_part(), seq, sl_.last_h, m_.hp().hc_dim());
        put_mem(w, seq, n, true);
    }

    void seq_read(int32_t seq, const uint8_t * data, size_t n) override {
        check_seq(seq);
        const st_view v = read_state(data, n);  // every check first: the sequence is untouched when it is refused
        if (!pages_->reserve(seq, v.n)) {
            throw error("GPU backend: no room in the KV pages for " + std::to_string(v.n) + " inputs");
        }
        pages_->truncate(seq, v.n);
        upload_pages(false);
        apply_state(seq, v);
        upload_kraw(seq, v);
        seqs_[(size_t) seq].cells = read_cells(v);
        if (!taps_.empty()) {
            taps_[(size_t) seq].clear();
        }
        sync_all();
    }

    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        check_seq(seq);
        q4::append_result res;
        seq_t &           S    = seqs_[(size_t) seq];
        const int64_t     len0 = S.cells.size();
        if (in.n < 0 || (in.n > 0 && in.tokens == nullptr && in.embd == nullptr)) {
            throw error("append: malformed input");
        }
        if (in.embd != nullptr) {
            throw error("append: this backend does not take embedding rows yet");
        }
        if (in.pos != nullptr) {
            throw error("append: token inputs take no positions");
        }
        if (len0 + in.n > info_.n_ctx) {
            throw error("append: the sequence would hold " + std::to_string(len0 + in.n) + " inputs, above n_ctx " +
                        std::to_string(info_.n_ctx));
        }
        for (int64_t i = 0; i < in.n; ++i) {
            if (in.tokens[i] < 0 || (uint32_t) in.tokens[i] >= info_.n_vocab) {
                throw error("append: token " + std::to_string(in.tokens[i]) + " is outside the vocabulary");
            }
        }
        int64_t prev = len0;
        for (int64_t s : opt.snap_at) {
            if (s <= prev || s > len0 + in.n) {
                throw error("append: snap_at must ascend inside the call's inputs");
            }
            prev = s;
        }
        if (in.n == 0) {
            if (opt.logits_out) {
                opt.logits_out->clear();
            }
            return res;
        }
        if (!pages_->reserve(seq, len0 + in.n)) {
            throw error("append: no room in the KV pages");
        }
        upload_pages(false);
        if (!taps_.empty()) {
            taps_[seq].assign(tap_ids_.size(), std::vector<float>());
        }
        const int64_t      V    = info_.n_vocab;
        const bool         all  = opt.logits == q4::logits_mode::all;
        int64_t            cap  = std::min<int64_t>(Tc_, opt.chunk > 0 ? opt.chunk : Tc_);
        std::vector<float> rows;
        if (all) {
            cap = std::min<int64_t>(cap, out_cap_);
            rows.resize((size_t) (in.n * V));
        }
        size_t snap_i = 0;
        try {
            int64_t done = 0;
            while (done < in.n) {
                int64_t T = std::min<int64_t>(cap, in.n - done);
                if (snap_i < opt.snap_at.size()) {
                    T = std::min<int64_t>(T, opt.snap_at[snap_i] - (len0 + done));
                }
                const bool last_step = done + T == in.n;
                int32_t    n_out     = 0;
                if (all) {
                    n_out = (int32_t) T;
                } else if (opt.logits == q4::logits_mode::last && last_step) {
                    n_out = 1;
                }
                q4_step_input si;
                si.T      = T;
                si.tokens = in.tokens + done;
                si.n_out  = n_out;
                si.slot   = seq;
                si.flags  = opt_.repeatable ? q4_step_repeatable : 0;
                uint8_t *     rec = align16(rec_h_.data());
                const q4_step st  = builder_->build(S.cells, si, rec);
                put_rec(rec, T);
                run_step(st);
                if (n_out > 0) {
                    float * dst = all ? rows.data() + done * V : (rows.resize((size_t) V), rows.data());
                    ops_->copy(flast().L, dst, flast().logits, (size_t) (n_out * V) * sizeof(float));
                }
                for (size_t k = 0; k < tap_ids_.size(); ++k) {
                    std::vector<float> & tr  = taps_[seq][k];
                    const size_t         old = tr.size();
                    tr.resize(old + (size_t) (T * info_.n_embd));
                    ops_->copy(L_, tr.data() + old, f_.tap_rows[k], (size_t) (T * info_.n_embd) * sizeof(float));
                }
                done += T;
                counters_.inputs += (uint64_t) T;
                res.n_done = done;
                if (snap_i < opt.snap_at.size() && len0 + done == opt.snap_at[snap_i]) {
                    res.snaps.push_back(rp_take(seq));
                    ++snap_i;
                }
                if (opt.progress && !opt.progress(done, in.n) && done < in.n) {
                    break;
                }
            }
            sync_all();
        } catch (...) {
            for (const q4::restore_point & r : res.snaps) {
                rp_free(r.id);
            }
            throw;
        }
        pages_->truncate(seq, S.cells.size());
        upload_pages(false);
        if (res.n_done == in.n && opt.logits_out != nullptr) {
            if (opt.logits == q4::logits_mode::none) {
                opt.logits_out->clear();
            } else {
                *opt.logits_out = std::move(rows);
            }
        }
        return res;
    }

    q4::restore_point rp_take(int32_t seq) override {
        check_seq(seq);
        const int64_t len = seqs_[(size_t) seq].cells.size();
        if (len <= 0) {
            throw error("rp_take: the sequence is empty");
        }
        rp_t          r;
        const int32_t id = next_rp_++;
        r.pos            = len;
        if (!rp_dev_.empty()) {
            // the sequence's device buffer: a point that still holds it moves to the host first (the drafting rounds
            // take a point and free it each round, so it is mostly free; a conversation's points are kept long)
            const int32_t old = rp_dev_id_[(size_t) seq];
            if (old >= 0) {
                rp_t & o = rps_.at(old);
                slot_image([&](int p) { return rp_buf(p, seq); }, o.state);
                o.dev = -1;
            }
            for (int p = 0; p < n_parts(); ++p) {
                ops_->copy(pf(p).L, rp_buf(p, seq), slot_ptr_p(p, seq), (size_t) sl_.slot_bytes);
            }
            r.dev                       = seq;
            rp_dev_id_[(size_t) seq]    = id;
        } else {
            slot_image([&](int p) { return slot_ptr_p(p, seq); }, r.state);
        }
        rps_[id] = std::move(r);
        q4::restore_point p;
        p.id    = id;
        p.pos   = len;
        p.bytes = sl_.slot_bytes;
        return p;
    }

    void rp_free(int32_t rp) override {
        const auto it = rps_.find(rp);
        if (it != rps_.end() && it->second.dev >= 0) {
            rp_dev_id_[(size_t) it->second.dev] = -1;
        }
        rps_.erase(rp);
    }

    void seq_restore(int32_t seq, int32_t rp) override {
        check_seq(seq);
        auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error("seq_restore: unknown restore point " + std::to_string(rp));
        }
        seq_t & S = seqs_[(size_t) seq];
        if (S.cells.size() < it->second.pos) {
            throw error("seq_restore: the sequence holds fewer inputs than the restore point");
        }
        if (it->second.dev >= 0) {  // (device to device, on every part)
            for (int p = 0; p < n_parts(); ++p) {
                ops_->copy(pf(p).L, slot_ptr_p(p, seq), rp_buf(p, it->second.dev), (size_t) sl_.slot_bytes);
            }
        } else if (it->second.pool) {
            slot_put(seq, it->second.state.data());
        } else {
            // A point read from a file holds no unfinished pool (STATE.md section 3 has none): put the point's state
            // in, then put the raw keys of its block back into the pool, which the reference does too (a cut block
            // is pooled again from the raw keys it kept, q4_ref.cpp truncate_mem / 1341-1360). The device keeps
            // those of every cell, so the block's pooled key is the one the never-cut sequence has.
            slot_put(seq, it->second.state.data());
            const int64_t  pos = it->second.pos;
            const int64_t  kp  = (int64_t) m_.hp().kpool;
            const int64_t  r   = kp > 0 ? pos % kp : 0;  // the cells of the point's block that are already there
            std::vector<int32_t> qsa = attn_layers_;
            qsa.insert(qsa.end(), mtp_layers_.begin(), mtp_layers_.end());
            for (int32_t il : qsa) {
                if (!plan_.dev.layers[(size_t) il].qsa) {
                    continue;
                }
                if (sl_.pool[(size_t) il] == q4_none) {
                    throw error("GPU backend: the state block has no room for layer " + std::to_string(il) +
                                "'s unfinished pool");
                }
                if (r > 0) {
                    const uint64_t rb = kraw_row_bytes();
                    const int      pt = part_of(il);
                    ops_->copy(pf(pt).L, slot_ptr_p(pt, seq) + sl_.pool[(size_t) il],
                               kraw_ptr(seq, il) + (uint64_t) (pos - r) * rb, (size_t) ((uint64_t) r * rb));
                }
            }
        }
        S.cells.truncate(it->second.pos);
        pages_->truncate(seq, it->second.pos);
        upload_pages(false);
    }

    uint64_t rp_bytes_at(int64_t) const override { return sl_.slot_bytes; }

    void rp_write(int32_t rp, std::vector<uint8_t> & out) const override {
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error("no restore point " + std::to_string(rp));
        }
        rp_t host;
        if (it->second.dev >= 0) {
            host.pos      = it->second.pos;
            const int32_t sq = it->second.dev;
            slot_image([&](int p) { return rp_buf(p, sq); }, host.state);
        }
        const rp_t & r = it->second.dev >= 0 ? host : it->second;
        st_writer    w{out};
        w.u32(k_fixed_magic);
        w.u32(k_fixed_version);
        put_geometry(w);
        w.u64((uint64_t) r.pos);
        w.u32((uint32_t) gdn_layers_.size());
        for (int32_t il : gdn_layers_) {
            put_slot_bytes(w, r, sl_.conv[(size_t) il], m_.hp().gdn_conv_state_floats());
            put_slot_bytes(w, r, sl_.ssm[(size_t) il], m_.hp().gdn_ssm_state_floats());
        }
        put_slot_bytes(w, r, sl_.ple_hist, m_.hp().ple_state_floats());
        put_slot_bytes(w, r, sl_.last_h, m_.hp().hc_dim());
    }

    q4::restore_point rp_read(const uint8_t * data, size_t n) override {
        if (data == nullptr) {
            throw error("restore point: no data");
        }
        const q4::hparams & hp = m_.hp();
        st_reader          r{data, n, 0, "restore point"};
        if (r.u32() != k_fixed_magic) {
            throw error("restore point: not a restore point of this engine");
        }
        if (r.u32() != k_fixed_version) {
            throw error("restore point: unsupported version");
        }
        read_geometry(r);
        const int64_t pos = (int64_t) r.u64();
        if (pos <= 0 || pos > info_.n_ctx) {
            throw error("restore point: at " + std::to_string(pos) + " inputs; the context holds " +
                        std::to_string(info_.n_ctx));
        }
        rp_t p;
        p.pos  = pos;
        p.pool = false;  // the record holds no unfinished pool: the target sequence's own rows stay
        p.state.assign((size_t) sl_.slot_bytes, 0);
        if ((int64_t) r.u32() != (int64_t) gdn_layers_.size()) {
            throw error("restore point: unexpected number of linear-attention layers");
        }
        for (int32_t il : gdn_layers_) {
            take_slot_bytes(r, p.state, sl_.conv[(size_t) il], hp.gdn_conv_state_floats());
            take_slot_bytes(r, p.state, sl_.ssm[(size_t) il], hp.gdn_ssm_state_floats());
        }
        take_slot_bytes(r, p.state, sl_.ple_hist, hp.ple_state_floats());
        take_slot_bytes(r, p.state, sl_.last_h, hp.hc_dim());
        r.expect_end();
        const int32_t id = next_rp_++;
        rps_[id]         = std::move(p);
        return q4::restore_point{id, pos, (uint64_t) sl_.slot_bytes};
    }

    bool tap_layers(const std::vector<int32_t> & layers) override {
        if (!parts_.empty() && !layers.empty()) {
            return false;  // (taps are device 0's: not with a layer split yet)
        }
        const int32_t nl = (int32_t) m_.hp().n_layer;
        for (int32_t il : layers) {
            if (il < 0 || il >= nl) {
                throw error("tap_layers: layer " + std::to_string(il) + " is not a trunk layer (0.." +
                            std::to_string(nl - 1) + ")");
            }
        }
        ops_->sync(L_);
        for (void * p : taps_dev_) {
            ops_->release(0, p, q4_mem::device);
        }
        taps_dev_.clear();
        f_.tap_rows.clear();
        tap_ids_ = layers;
        for (size_t k = 0; k < layers.size(); ++k) {
            void * p = ops_->alloc(0, sizeof(float) * (size_t) Tc_ * info_.n_embd, q4_mem::device);
            taps_dev_.push_back(p);
            f_.tap_rows.push_back(static_cast<float *>(p));
        }
        f_.tap_layers = layers;
        taps_.clear();
        if (!layers.empty()) {
            taps_.resize((size_t) n_s_);
        }
        return true;
    }

    bool tap_read(int32_t seq, std::vector<float> & out) override {
        check_seq(seq);
        out.clear();
        if (tap_ids_.empty()) {
            return false;
        }
        for (const std::vector<float> & r : taps_[(size_t) seq]) {
            out.insert(out.end(), r.begin(), r.end());
        }
        return true;
    }

    int32_t draft(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) override {
        std::vector<float> p;
        return draft_p(seq, last, n_max, p_min, out, p);
    }

    // q4_ref.cpp mtp_draft: step i drafts at position len + i from h (the slot's last_h, then the block's residual
    // of the step before); the draft sampler takes the top 10 logits (ties to the lower id) and a softmax over them;
    // a top probability below p_min stops. The cells, pages and the MTP layer's unfinished pool are put back after.
    int32_t draft_p(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                    std::vector<float> & p_out) override {
        out.clear();
        p_out.clear();
        check_seq(seq);
        if (!mtp_ || n_max <= 0) {
            return 0;
        }
        if (last < 0 || (uint32_t) last >= info_.n_vocab) {
            throw error("draft: token " + std::to_string(last) + " is outside the vocabulary");
        }
        seq_t &       S   = seqs_[(size_t) seq];
        const int64_t len = S.cells.size();
        const int64_t V   = info_.n_vocab;
        n_max             = (int32_t) std::min<int64_t>(n_max, info_.n_ctx - len);
        if (n_max <= 0 || !pages_->reserve(seq, len + n_max)) {
            return 0;
        }
        upload_pages(false);
        // the MTP block, last_h and the head are on the last part of a layer split
        const int      PL       = last_part();
        q4_fwd &       FL       = pf(PL);
        const uint64_t pool_off = sl_.pool.size() > m_.hp().n_layer ? sl_.pool[m_.hp().n_layer] : q4_none;
        std::vector<uint8_t> pool_save;
        if (pool_off != q4_none) {
            pool_save.resize((size_t) ((uint64_t) m_.hp().kpool *
                                       q4_kv_row_bytes(kv_type_, (int32_t) m_.hp().indexer_head_size)));
            ops_->copy(FL.L, pool_save.data(), slot_ptr_p(PL, seq) + pool_off, pool_save.size());
        }
        const auto put_back = [&]() {
            if (pool_off != q4_none) {
                ops_->copy(FL.L, slot_ptr_p(PL, seq) + pool_off, pool_save.data(), pool_save.size());
            }
            S.cells.truncate(len);
            pages_->truncate(seq, len);
            upload_pages(false);
            ops_->sync(FL.L);
        };
        try {
            float *              h[2] = {q4_dev_mtp_h(FL, 0), q4_dev_mtp_h(FL, 1)};
            const uint64_t       D    = m_.hp().hc_dim();
            std::vector<float>   lg((size_t) V);
            std::vector<int32_t> ord((size_t) V);
            ops_->copy(FL.L, h[0], slot_ptr_p(PL, seq) + sl_.last_h, (size_t) D * sizeof(float));
            int32_t tok = last;
            for (int32_t i = 0; i < n_max; ++i) {
                q4_step_input si;
                si.T          = 1;
                si.tokens     = &tok;
                si.n_out      = 1;
                si.slot       = seq;
                si.flags      = opt_.repeatable ? q4_step_repeatable : 0;
                uint8_t *     rec = align16(rec_h_.data());
                const q4_step st  = builder_->build(S.cells, si, rec);
                put_rec(rec, 1, PL);
                q4_dev_mtp_step(FL, st, h[i & 1], h[(i + 1) & 1]);
                ops_->copy(FL.L, lg.data(), FL.logits, (size_t) V * sizeof(float));
                const int64_t k = std::min<int64_t>(10, V);
                std::iota(ord.begin(), ord.end(), 0);
                std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [&](int32_t a, int32_t b) {
                    return lg[(size_t) a] > lg[(size_t) b] || (lg[(size_t) a] == lg[(size_t) b] && a < b);
                });
                const float mx  = lg[(size_t) ord[0]];
                float       sum = 0.0f;
                for (int64_t j = 0; j < k; ++j) {
                    sum += std::exp(lg[(size_t) ord[(size_t) j]] - mx);
                }
                const float p_top = 1.0f / sum;
                if (p_top < p_min) {
                    break;
                }
                out.push_back(ord[0]);
                p_out.push_back(p_top);
                tok = ord[0];
            }
        } catch (...) {
            try {
                put_back();
            } catch (...) {
            }
            out.clear();
            p_out.clear();
            throw;
        }
        put_back();
        return (int32_t) out.size();
    }

  private:
    struct seq_t {
        bool     used = false;
        q4_cells cells;
    };
    struct rp_t {
        int64_t              pos  = 0;
        bool                 pool = true;  // the block is the point's own (a point read from a file has no pool)
        int32_t              dev  = -1;    // >= 0: the state is in rp_dev_[dev] (state empty)
        std::vector<uint8_t> state;
    };

    // what the constructor takes on the device besides the weights and the KV pages (q4_dev_tiers.h)
    q4_mem_need dev_need(const q4::model & m, uint64_t rec_bytes, uint64_t kv_bytes) const {
        const q4::hparams & hp = m.hp();
        const uint64_t      T  = (uint64_t) Tc_;
        const uint64_t      k0 = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const uint64_t      np = hp.kpool > 0 ? (uint64_t) opt_.n_ctx / hp.kpool + 1 : 0;
        q4_mem_need         n;
        n.n_ctx = opt_.n_ctx;
        n.kv    = kv_bytes;
        n.t_cap = Tc_;
        n.fixed = rec_bytes + sl_.slot_bytes * (uint64_t) n_s_ * (rp_on_dev() ? 2 : 1) +
                  4 * (uint64_t) n_s_ * (uint64_t) max_pg_ +
                  4 * T * (k0 + np) + 4 * T * k0 + 4 * std::min<uint64_t>(64, T) * hp.n_vocab +
                  3ull * hp.n_expert * 48 + 256 +  // (the grouped EXL3 table, q4a_mm_gm)
                  64 * 4 + 16 + 4ull * hp.n_layer_all * hp.n_expert + 1024;  // (the device router's buffers)
        for (uint64_t x : q4_dev_forward_bufs(m, Tc_, opt_.n_ctx, mtp_)) {
            n.fixed += 4 * x + 256;
        }
        n.fixed += kraw_need_;     // the raw indexer keys' rows (the most the QSA layers can take)
        n.fixed += (64ull << 20);  // the taps, the alignment of every allocation, the runtime's own
        return n;
    }

    // ---- a state record (docs/qwen4moe/STATE.md): the reference's bytes, over the device's memory ---------------
    //
    // The bytes are laid out exactly as q4_ref.cpp seq_save writes them: the geometry, a memory (cells, then per
    // attention layer K, V and, on a QSA layer, the raw and pooled indexer keys), the linear layers' conv and
    // recurrent state, the PLE window, the last hidden state and, when the MTP block runs, its memory. The K/V rows
    // are in the KV type's bytes (the file's key carries the type; another type has another size and is refused).
    // A QSA layer's raw keys are the record's cells * idx_dim values, which the device keeps per cell (q4_fwd::kraw).

    uint64_t cell_kv_bytes(int32_t il) const {  // one cell's K (or V) block: its KV heads' rows
        return (uint64_t) m_.hp().n_head_kv[(size_t) il] * q4::row_bytes(kv_type_, (int64_t) m_.hp().head_dim);
    }
    uint64_t kraw_row_bytes() const {
        return q4::row_bytes(kv_type_, (int64_t) m_.hp().indexer_head_size);
    }

    uint8_t * page_ptr(int32_t slot, int64_t cell, int part = 0) const {  // (on that part's device)
        const int32_t pg = pages_->page(slot, cell);
        if (pg < 0) {
            throw error("GPU backend: a cell of the sequence has no KV page");
        }
        return pf(part).pages + (uint64_t) pg * kl_.page_bytes;
    }

    void put_geometry(st_writer & w) const {
        const q4::hparams & hp = m_.hp();
        w.u64((uint64_t) hp.n_embd);
        w.u64((uint64_t) hp.hc_mult);
        w.u64((uint64_t) hp.n_layer);
        w.u64((uint64_t) attn_layers_.size());
        w.u64((uint64_t) gdn_layers_.size());
        w.u64((uint64_t) hp.indexer_head_size);
        w.u64((uint64_t) hp.kpool);
        w.u64((uint64_t) hp.gdn_conv_dim());
        w.u64((uint64_t) hp.ssm_d_conv);
        w.u64((uint64_t) hp.ssm_dt_rank);
        w.u64((uint64_t) hp.ssm_d_state);
        w.u64((uint64_t) hp.ple_hist());
        w.u32(mtp_ ? 1u : 0u);
    }

    // a buffer of floats of a state block on the device (read back into the record)
    void put_floats(st_writer & w, int part, int32_t seq, uint64_t off, uint64_t count) const {
        w.u64(count);
        if (count == 0) {
            return;
        }
        if (off == q4_none) {
            throw error("GPU backend: the state block has no room for one of this model's buffers");
        }
        std::vector<uint8_t> h((size_t) (count * sizeof(float)));
        ops_->copy(pf(part).L, h.data(), slot_ptr_p(part, seq) + off, h.size());
        w.bytes(h.data(), h.size());
    }

    // a buffer of floats of a restore point that is already on the host
    void put_slot_bytes(st_writer & w, const rp_t & r, uint64_t off, uint64_t count) const {
        w.u64(count);
        if (count == 0) {
            return;
        }
        if (off == q4_none) {
            throw error("GPU backend: the state block has no room for one of this model's buffers");
        }
        w.bytes(r.state.data() + off, (size_t) (count * sizeof(float)));
    }

    void put_mem(st_writer & w, int32_t seq, int64_t n, bool mtp) const {
        if (mtp && !mtp_) {
            w.u64(0);
            w.u32(0);
            return;
        }
        const q4_cells & cells = seqs_[(size_t) seq].cells;
        w.u64((uint64_t) n);
        for (int64_t c = 0; c < n; ++c) {
            w.u32((uint32_t) cells[c].tok);
            w.u32((uint32_t) cells[c].t);
            w.u32((uint32_t) cells[c].y);
            w.u32((uint32_t) cells[c].x);
        }
        const std::vector<int32_t> & layers = mtp ? mtp_layers_ : attn_layers_;
        w.u32((uint32_t) layers.size());
        for (int32_t il : layers) {
            put_attn(w, seq, n, il);
        }
    }

    void put_attn(st_writer & w, int32_t seq, int64_t n, int32_t il) const {
        const q4::hparams & hp = m_.hp();
        w.u64((uint64_t) hp.head_dim * hp.n_head_kv[(size_t) il]);
        put_kv(w, seq, n, il, kl_.k_off[(size_t) il]);
        put_kv(w, seq, n, il, kl_.v_off[(size_t) il]);
        if (plan_.dev.layers[(size_t) il].qsa) {
            put_kraw(w, seq, n, il);
            put_kpool(w, seq, n, il);
        } else {
            w.u64(0);
            w.u64(0);
        }
    }

    void put_kv(st_writer & w, int32_t seq, int64_t n, int32_t il, uint64_t off) const {
        const q4::hparams &  hp = m_.hp();
        const uint64_t       cb = cell_kv_bytes(il);
        const int32_t        pc = kl_.page_cells;
        std::vector<uint8_t> h((size_t) ((uint64_t) pc * cb));
        const int            pt = part_of(il);
        w.u64((uint64_t) hp.head_dim * hp.n_head_kv[(size_t) il] * (uint64_t) n);
        for (int64_t c = 0; c < n; c += pc) {
            const int64_t k   = std::min<int64_t>(pc, n - c);
            const size_t  len = (size_t) ((uint64_t) k * cb);
            ops_->copy(pf(pt).L, h.data(), page_ptr(seq, c, pt) + off, len);
            w.bytes(h.data(), len);
        }
    }

    // the raw keys of every cell, in the KV type: the rows the backend keeps per cell (a cut into an already
    // pooled block re-pools it from them, as the reference does, q4_ref.cpp truncate_mem). The record's buffer is
    // the raw values rounded to the KV type, which is what the kernel stored.
    void put_kraw(st_writer & w, int32_t seq, int64_t n, int32_t il) const {
        const q4::hparams & hp = m_.hp();
        const uint64_t      rb = kraw_row_bytes();
        w.u64((uint64_t) n * hp.indexer_head_size);
        if (n == 0) {
            return;
        }
        if (kraw_off_[(size_t) il] == q4_none || f_.kraw == nullptr) {
            throw error("GPU backend: the device does not keep layer " + std::to_string(il) + "'s raw indexer keys");
        }
        std::vector<uint8_t> h((size_t) ((uint64_t) n * rb));
        ops_->copy(pf(part_of(il)).L, h.data(), kraw_ptr(seq, il), h.size());
        w.bytes(h.data(), h.size());
    }

    void put_kpool(st_writer & w, int32_t seq, int64_t n, int32_t il) const {
        const q4::hparams &  hp  = m_.hp();
        const uint64_t       rb  = kraw_row_bytes();
        const int64_t        kp  = (int64_t) hp.kpool;
        const int64_t        np  = n / kp;
        const int64_t        ppp = (int64_t) kl_.page_cells / kp;  // pools in one page
        std::vector<uint8_t> h((size_t) ((uint64_t) ppp * rb));
        const int            pt = part_of(il);
        w.u64((uint64_t) np * hp.indexer_head_size);
        for (int64_t p = 0; p < np; p += ppp) {
            const int64_t k   = std::min<int64_t>(ppp, np - p);
            const size_t  len = (size_t) ((uint64_t) k * rb);
            ops_->copy(pf(pt).L, h.data(), page_ptr(seq, p * kp, pt) + kl_.kp_off[(size_t) il], len);
            w.bytes(h.data(), len);
        }
    }

    // ---- a state record: the checking pass (nothing is written to the device before it has passed) -----------

    uint64_t mem_bytes(int64_t n, const std::vector<int32_t> & layers) const {
        const q4::hparams & hp = m_.hp();
        uint64_t            b  = 8 + (uint64_t) n * 16 + 4;  // length, cells, layers
        for (int32_t il : layers) {
            const uint64_t cb = cell_kv_bytes(il);
            b += 8;                      // the layer's K/V width
            b += 8 + (uint64_t) n * cb;  // K
            b += 8 + (uint64_t) n * cb;  // V
            if (plan_.dev.layers[(size_t) il].qsa) {
                const uint64_t rb = kraw_row_bytes();
                b += 8 + (uint64_t) n * rb;                             // the raw keys
                b += 8 + (uint64_t) (n / (int64_t) hp.kpool) * rb;      // the pooled keys
            } else {
                b += 8 + 8;
            }
        }
        return b;
    }

    uint64_t state_bytes(int64_t n) const {
        const q4::hparams & hp = m_.hp();
        uint64_t            b  = 8 + 12 * 8 + 4;  // magic, version, geometry, MTP flag
        b += mem_bytes(n, attn_layers_);
        b += 4;  // the linear layers' count
        for (size_t k = 0; k < gdn_layers_.size(); ++k) {
            b += 8 + hp.gdn_conv_state_floats() * 4;
            b += 8 + hp.gdn_ssm_state_floats() * 4;
        }
        b += 8 + hp.ple_state_floats() * 4;
        b += 8 + (uint64_t) hp.hc_dim() * 4;
        b += mtp_ ? mem_bytes(n, mtp_layers_) : 8 + 4;
        return b;
    }

    void read_geometry(st_reader & r) const {
        const q4::hparams & hp    = m_.hp();
        const uint64_t      geo[] = {(uint64_t) hp.n_embd,
                                     (uint64_t) hp.hc_mult,
                                     (uint64_t) hp.n_layer,
                                     (uint64_t) attn_layers_.size(),
                                     (uint64_t) gdn_layers_.size(),
                                     (uint64_t) hp.indexer_head_size,
                                     (uint64_t) hp.kpool,
                                     (uint64_t) hp.gdn_conv_dim(),
                                     (uint64_t) hp.ssm_d_conv,
                                     (uint64_t) hp.ssm_dt_rank,
                                     (uint64_t) hp.ssm_d_state,
                                     (uint64_t) hp.ple_hist()};
        for (uint64_t g : geo) {
            if (r.u64() != g) {
                throw error(std::string(r.kind) + ": saved for a model of another geometry");
            }
        }
        if (r.u32() != (mtp_ ? 1u : 0u)) {
            throw error(std::string(r.kind) + ": saved with MTP " + (mtp_ ? "off" : "on") +
                        ", the engine runs with MTP " + (mtp_ ? "on" : "off"));
        }
    }

    const uint8_t * take_floats(st_reader & r, uint64_t count) const {
        if (r.u64() != count) {
            throw error(std::string(r.kind) + ": a buffer has an unexpected size");
        }
        return r.take((size_t) (count * sizeof(float)));
    }

    void read_mem(st_reader & r, st_view::mem & m, const std::vector<int32_t> & layers, st_view & v,
                  const char * which) const {
        const q4::hparams & hp = m_.hp();
        const int64_t       n  = (int64_t) r.u64();
        if (n != v.n) {
            throw error(std::string(r.kind) + ": " + which + " holds " + std::to_string(n) + " inputs, " +
                        std::to_string(v.n) + " were read");
        }
        const uint8_t * cells = r.take((size_t) ((uint64_t) n * 16));
        int32_t         prev  = std::numeric_limits<int32_t>::min();
        for (int64_t c = 0; c < n; ++c) {
            int32_t f[4];
            std::memcpy(f, cells + c * 16, 16);
            if (f[1] < 0 || f[1] < prev) {
                throw error(std::string(r.kind) + ": cell positions out of order");
            }
            prev = f[1];
        }
        if (v.cells == nullptr) {
            v.cells = cells;
        }
        if ((int64_t) r.u32() != (int64_t) layers.size()) {
            throw error(std::string(r.kind) + ": a memory has an unexpected number of layers");
        }
        const uint64_t rb = kraw_row_bytes();
        for (int32_t il : layers) {
            const int64_t nkv = (int64_t) hp.head_dim * (int64_t) hp.n_head_kv[(size_t) il];
            if ((int64_t) r.u64() != nkv) {
                throw error(std::string(r.kind) + ": layer " + std::to_string(il) + " has an unexpected width");
            }
            const uint64_t cb = cell_kv_bytes(il);
            const uint64_t nv = (uint64_t) n * (uint64_t) nkv;  // a buffer's count is its values
            for (int which = 0; which < 2; ++which) {
                if (r.u64() != nv) {
                    throw error(std::string(r.kind) + ": layer " + std::to_string(il) + "'s " +
                                (which == 0 ? "K" : "V") + " has an unexpected size");
                }
                (which == 0 ? m.k : m.v).push_back(r.take((size_t) ((uint64_t) n * cb)));
            }
            if (plan_.dev.layers[(size_t) il].qsa) {
                if ((int64_t) r.u64() != n * (int64_t) hp.indexer_head_size) {
                    throw error(std::string(r.kind) + ": layer " + std::to_string(il) + "'s raw keys have an "
                                "unexpected size");
                }
                m.kraw.push_back(r.take((size_t) ((uint64_t) n * rb)));
                if ((int64_t) r.u64() != (n / (int64_t) hp.kpool) * (int64_t) hp.indexer_head_size) {
                    throw error(std::string(r.kind) + ": layer " + std::to_string(il) + "'s pooled keys have an "
                                "unexpected size");
                }
                m.kpool.push_back(r.take((size_t) ((uint64_t) (n / (int64_t) hp.kpool) * rb)));
            } else if (r.u64() != 0 || r.u64() != 0) {
                throw error(std::string(r.kind) + ": layer " + std::to_string(il) + " holds indexer keys");
            } else {
                m.kraw.push_back(nullptr);
                m.kpool.push_back(nullptr);
            }
        }
    }

    st_view read_state(const uint8_t * data, size_t n_bytes) const {
        if (data == nullptr && n_bytes > 0) {
            throw error("sequence state: no data");
        }
        const q4::hparams & hp = m_.hp();
        st_reader           r{data, n_bytes, 0, "sequence state"};
        if (r.u32() != k_state_magic) {
            throw error("sequence state: not a state of this engine");
        }
        if (r.u32() != k_state_version) {
            throw error("sequence state: unsupported version");
        }
        read_geometry(r);
        if (r.left() < 8) {
            throw error("sequence state: truncated data");
        }
        uint64_t n64;
        std::memcpy(&n64, data + r.off, 8);
        if (n64 > (uint64_t) std::numeric_limits<int32_t>::max()) {
            throw error("sequence state: an impossible length");
        }
        const int64_t n = (int64_t) n64;
        if (n > info_.n_ctx) {
            throw error("sequence state: it holds " + std::to_string(n) + " inputs; the context holds " +
                        std::to_string(info_.n_ctx));
        }
        if (state_bytes(n) != (uint64_t) n_bytes) {
            throw error("sequence state: " + std::to_string(n_bytes) + " bytes, but " + std::to_string(n) +
                        " inputs of this model with " + opt_.kv_type + " K/V take " + std::to_string(state_bytes(n)) +
                        " (another model, another K/V type or a cut record)");
        }
        st_view v;
        v.n = n;
        read_mem(r, v.trunk, attn_layers_, v, "the trunk");
        if ((int64_t) r.u32() != (int64_t) gdn_layers_.size()) {
            throw error("sequence state: unexpected number of linear-attention layers");
        }
        v.gdn.resize(gdn_layers_.size());
        for (size_t k = 0; k < gdn_layers_.size(); ++k) {
            v.gdn[k].first  = take_floats(r, hp.gdn_conv_state_floats());
            v.gdn[k].second = take_floats(r, hp.gdn_ssm_state_floats());
        }
        v.ple  = take_floats(r, hp.ple_state_floats());
        v.last = take_floats(r, hp.hc_dim());
        if (mtp_) {
            read_mem(r, v.mtp, mtp_layers_, v, "the MTP block");
        } else if (r.u64() != 0 || r.u32() != 0) {
            throw error("sequence state: an MTP block's memory without MTP");
        }
        r.expect_end();
        return v;
    }

    // ---- a state record: the copying pass --------------------------------------------------------------------

    void copy_up(int part, int32_t seq, uint64_t off, const void * src, uint64_t bytes) const {
        if (bytes == 0) {
            return;
        }
        if (off == q4_none) {
            throw error("GPU backend: the state block has no room for one of this model's buffers");
        }
        ops_->copy(pf(part).L, slot_ptr_p(part, seq) + off, src, (size_t) bytes);
    }

    void put_kv_dev(int32_t seq, const uint8_t * src, int64_t n, int32_t il, uint64_t off) const {
        const uint64_t cb = cell_kv_bytes(il);
        const int32_t  pc = kl_.page_cells;
        const int      pt = part_of(il);
        for (int64_t c = 0; c < n; c += pc) {
            const int64_t k   = std::min<int64_t>(pc, n - c);
            const size_t  len = (size_t) ((uint64_t) k * cb);
            ops_->copy(pf(pt).L, page_ptr(seq, c, pt) + off, src + (size_t) ((uint64_t) c * cb), len);
        }
    }

    void put_pool_dev(int32_t seq, const uint8_t * kraw, const uint8_t * kpool, int64_t n, int32_t il) const {
        const q4::hparams & hp  = m_.hp();
        const uint64_t      rb  = kraw_row_bytes();
        const int64_t       kp  = (int64_t) hp.kpool;
        const int64_t       np  = n / kp;
        const int64_t       ppp = (int64_t) kl_.page_cells / kp;
        const int           pt  = part_of(il);
        for (int64_t p = 0; p < np; p += ppp) {
            const int64_t k   = std::min<int64_t>(ppp, np - p);
            const size_t  len = (size_t) ((uint64_t) k * rb);
            ops_->copy(pf(pt).L, page_ptr(seq, p * kp, pt) + kl_.kp_off[(size_t) il],
                       kpool + (size_t) ((uint64_t) p * rb), len);
        }
        const int64_t done = np * kp;
        if (done < n) {
            if (sl_.pool[(size_t) il] == q4_none) {
                throw error("GPU backend: the state block has no room for layer " + std::to_string(il) +
                            "'s unfinished pool");
            }
            // the cells after the last complete pool: their rows are in cell order, and so are the state's rows
            ops_->copy(pf(pt).L, slot_ptr_p(pt, seq) + sl_.pool[(size_t) il], kraw + (size_t) ((uint64_t) done * rb),
                       (size_t) ((uint64_t) (n - done) * rb));
        }
    }

    void apply_state(int32_t seq, const st_view & v) const {
        const q4::hparams & hp = m_.hp();
        for (size_t j = 0; j < attn_layers_.size(); ++j) {
            const int32_t il = attn_layers_[j];
            put_kv_dev(seq, v.trunk.k[j], v.n, il, kl_.k_off[(size_t) il]);
            put_kv_dev(seq, v.trunk.v[j], v.n, il, kl_.v_off[(size_t) il]);
            if (plan_.dev.layers[(size_t) il].qsa) {
                put_pool_dev(seq, v.trunk.kraw[j], v.trunk.kpool[j], v.n, il);
            }
        }
        for (size_t k = 0; k < gdn_layers_.size(); ++k) {
            const int32_t il = gdn_layers_[k];
            copy_up(part_of(il), seq, sl_.conv[(size_t) il], v.gdn[k].first, hp.gdn_conv_state_floats() * 4);
            copy_up(part_of(il), seq, sl_.ssm[(size_t) il], v.gdn[k].second, hp.gdn_ssm_state_floats() * 4);
        }
        copy_up(ple_part_, seq, sl_.ple_hist, v.ple, hp.ple_state_floats() * 4);
        copy_up(last_part(), seq, sl_.last_h, v.last, (uint64_t) hp.hc_dim() * 4);
        if (mtp_) {
            const int32_t il = mtp_layers_[0];
            put_kv_dev(seq, v.mtp.k[0], v.n, il, kl_.k_off[(size_t) il]);
            put_kv_dev(seq, v.mtp.v[0], v.n, il, kl_.v_off[(size_t) il]);
            if (plan_.dev.layers[(size_t) il].qsa) {
                put_pool_dev(seq, v.mtp.kraw[0], v.mtp.kpool[0], v.n, il);
            }
        }
    }

    // the record's raw keys of every cell into the rows the device keeps: a cut into a block that is already
    // pooled re-pools it from these, with the record's own values
    void upload_kraw(int32_t seq, const st_view & v) const {
        if (v.n == 0) {
            return;
        }
        const uint64_t rb = kraw_row_bytes();
        for (size_t j = 0; j < attn_layers_.size(); ++j) {
            const int32_t il = attn_layers_[j];
            if (!plan_.dev.layers[(size_t) il].qsa) {
                continue;
            }
            ops_->copy(pf(part_of(il)).L, kraw_ptr(seq, il), v.trunk.kraw[j], (size_t) ((uint64_t) v.n * rb));
        }
        if (mtp_ && plan_.dev.layers[(size_t) mtp_layers_[0]].qsa) {
            ops_->copy(pf(part_of(mtp_layers_[0])).L, kraw_ptr(seq, mtp_layers_[0]), v.mtp.kraw[0],
                       (size_t) ((uint64_t) v.n * rb));
        }
    }

    q4_cells read_cells(const st_view & v) const {
        q4_cells c;
        for (int64_t i = 0; i < v.n; ++i) {
            int32_t f[4];
            std::memcpy(f, v.cells + (size_t) i * 16, 16);
            q4_cell x;
            x.tok = f[0];
            x.t   = f[1];
            x.y   = f[2];
            x.x   = f[3];
            c.push(x);  // (the positions were checked already)
        }
        return c;
    }

    void take_slot_bytes(st_reader & r, std::vector<uint8_t> & state, uint64_t off, uint64_t count) const {
        if (r.u64() != count) {
            throw error(std::string(r.kind) + ": a buffer has an unexpected size");
        }
        if (count == 0) {
            return;
        }
        if (off == q4_none) {
            throw error("GPU backend: the state block has no room for one of this model's buffers");
        }
        const void * src = r.take((size_t) (count * sizeof(float)));
        std::memcpy(state.data() + off, src, (size_t) (count * sizeof(float)));
    }

    // The layer split (design 6.1) over every device the backend has: each device's memory less the reserve and what
    // one device's state, KV pages and scratch take (every part keeps the one-device layouts), the weights plan
    // giving each device a contiguous range of layers in proportion (or gpu_backend_options::split); taken only when
    // every weight fits VRAM - else one device, with the routed experts past it on helper GPUs, in RAM or on the
    // drive. MAYA_Q4_NO_SPLIT=1: one device.
    bool plan_split(const q4::model & m, q4w_options wo, const q4_mem_need & need, const q4_mem_knobs & knobs,
                    const q4::gpu_backend_options & opt) {
        const int nd = ops_->n_devices();
        if (nd < 2 || std::getenv("MAYA_Q4_NO_SPLIT") != nullptr || knobs.kv_ram == 1 || knobs.experts_vram_pct >= 0 ||
            knobs.expert_tables) {
            return false;
        }
        const q4::os::memory_info mi = q4::os::query_memory();
        wo.budget.clear();
        for (int d = 0; d < nd; ++d) {
            const q4_dev_info inf = ops_->info(d);
            if (inf.integrated) {
                return false;
            }
            const uint64_t usable = q4_dev_usable(inf, opt.vram_reserve, mi, knobs.vram_cap);
            const uint64_t other  = need.fixed + need.kv;
            wo.budget.push_back(usable > other ? usable - other : 0);
        }
        if (!opt.split.empty() && (int) opt.split.size() == nd) {
            wo.split = opt.split;
        }
        wo.ram_experts = 0;
        wo.hot.clear();
        q4w_plan p;
        try {
            p = q4w_make_plan(m, wo);
        } catch (const q4::error &) {
            return false;  // (the weights do not fit the devices' VRAM)
        }
        if (p.ram_bytes > 0 || p.file_bytes > 0 || p.layer_dev.empty()) {
            return false;
        }
        // the ranges must be contiguous and in device order, the last device holding the head (6.1)
        int at = p.layer_dev[0];
        if (at != 0) {
            return false;
        }
        for (uint32_t il = 0; il < p.n_layer; ++il) {
            const int d = p.layer_dev[il];
            if (d != at && d != at + 1) {
                return false;
            }
            at = d;
        }
        if (at == 0 || p.head_dev != at || (p.n_planned > p.n_layer && p.layer_dev[p.n_layer] != at)) {
            return false;  // (one device took everything: no split)
        }
        plan_ = std::move(p);
        return true;
    }

    // Each further device of the split: its trunk range and its own forward - the record, the state slots, the KV
    // pages, the raw indexer keys and the scratch in the one-device sizes, the router's buffers - and device 0's
    // range cut to its own layers.
    void setup_parts(uint64_t rec_bytes, const std::vector<uint64_t> & b_bufs, uint64_t b_state, uint64_t kv_bytes,
                     uint64_t b_ptab, uint64_t b_i32, uint64_t b_f32, uint64_t b_logit) {
        const q4::hparams & hp = m_.hp();
        layer_part_.assign(hp.n_layer_all, 0);
        int n_dev = 1;
        for (uint32_t il = 0; il < plan_.n_planned && il < layer_part_.size(); ++il) {
            layer_part_[il] = (int8_t) plan_.layer_dev[il];
            n_dev           = std::max(n_dev, plan_.layer_dev[il] + 1);
        }
        std::vector<int32_t> start((size_t) n_dev + 1, (int32_t) hp.n_layer);
        for (uint32_t il = hp.n_layer; il-- > 0;) {
            start[(size_t) plan_.layer_dev[il]] = (int32_t) il;
        }
        for (uint32_t il = 0; il < plan_.n_planned && il < plan_.host.layers.size(); ++il) {
            if (plan_.host.layers[il].ple) {
                ple_part_ = plan_.layer_dev[il];
            }
        }
        f_.il0  = 0;
        f_.il1  = start[1];
        f_.last = false;
        for (int d = 1; d < n_dev; ++d) {
            part_t    P;
            q4_fwd &  f = P.f;
            f           = f_;  // the shared fields; the device's own below
            f.L         = q4_launch{d, q4_queue_compute};
            f.il0       = start[(size_t) d];
            f.il1       = d + 1 < n_dev ? start[(size_t) d + 1] : -1;
            f.first     = false;
            f.last      = d + 1 == n_dev;
            f.buf.clear();
            f.tap_layers.clear();
            f.tap_rows.clear();
            f.helpers.clear();
            f.helper_of.clear();
            f.helper_layer.clear();
            f.dev_loc = nullptr;
            f.down_in = nullptr;
            const auto tk = [&](uint64_t n) { return take_on(d, n); };
            f.rec   = static_cast<uint8_t *>(tk(rec_bytes));
            f.state = static_cast<uint8_t *>(tk(b_state));
            ops_->fill(f.L, f.state, 0, (size_t) b_state);
            f.pages    = kl_.page_bytes > 0 ? static_cast<uint8_t *>(tk(kv_bytes)) : nullptr;
            f.page_tab = static_cast<int32_t *>(tk(b_ptab));
            f.dev_i32  = static_cast<int32_t *>(tk(b_i32));
            f.dev_f32  = static_cast<float *>(tk(b_f32));
            if (f_.dev_gm != nullptr) {
                f.dev_gm = static_cast<q4a_mm_gm *>(tk(3ull * hp.n_expert * sizeof(q4a_mm_gm)));
            }
            if (f_.droute) {
                f.dev_sel    = static_cast<int32_t *>(tk(64 * sizeof(int32_t)));
                f.dev_gn     = static_cast<int32_t *>(tk(4 * sizeof(int32_t)));
                const uint64_t cb = (uint64_t) plan_.n_planned * hp.n_expert * sizeof(uint32_t);
                f.dev_counts = static_cast<uint32_t *>(tk(cb));
                ops_->fill(f.L, f.dev_counts, 0, (size_t) cb);
            }
            f.logits = f.last ? static_cast<float *>(tk(b_logit)) : nullptr;
            if (f_.kraw != nullptr) {
                f.kraw = static_cast<uint8_t *>(tk(kraw_slot_ * (uint64_t) n_s_));
                ops_->fill(f.L, f.kraw, 0, (size_t) (kraw_slot_ * (uint64_t) n_s_));
            }
            for (uint64_t n : b_bufs) {
                f.buf.push_back(static_cast<float *>(tk(n * sizeof(float))));
            }
            if (rp_on_dev()) {
                for (int32_t sq = 0; sq < n_s_; ++sq) {
                    P.rp_dev.push_back(static_cast<uint8_t *>(tk(sl_.slot_bytes)));
                }
            }
            ops_->sync(f.L);
            parts_.push_back(std::move(P));
        }
        pages_ver_ = ~(uint64_t) 0;
        upload_pages(true);
        split_note_ = "; layer split:";
        for (int d = 0; d < n_dev; ++d) {
            const int32_t a = start[(size_t) d], b = start[(size_t) d + 1];
            split_note_ += std::string(d > 0 ? "," : "") + " device " + std::to_string(d) + " layers " +
                           std::to_string(a) + "-" + std::to_string(b - 1) + (d + 1 == n_dev ? " and the head" : "") +
                           " (" + fmt_mib(d < (int) plan_.dev_bytes.size() ? plan_.dev_bytes[(size_t) d] : 0) + ")";
        }
    }

    // Helper devices (design 6.2; q4_dev_forward.h q4_fwd::helper): every device after the first takes, in hot order,
    // routed experts that device 0's VRAM does not hold, as many as its free memory leaves room for beside its scratch
    // and the reserve; the MoE step computes them there. MAYA_Q4_NO_HELPER=1 keeps to device 0.
    void setup_helpers(const q4_mem_split & ms) {
        const int nd = ops_->n_devices();
        if (nd < 2 || std::getenv("MAYA_Q4_NO_HELPER") != nullptr) {
            return;
        }
        const q4::hparams & hp = m_.hp();
        const uint32_t      np = plan_.n_planned, ne = hp.n_expert;
        const int64_t       k0 = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const int64_t       nff = hp.n_ff_exp.empty() ? 0 : hp.n_ff_exp[0], E = hp.n_embd;
        const auto          al = [](uint64_t v) { return (v + 255) / 256 * 256; };
        // per planned layer: the expert tensors (gate, up, gate_up, down) and one expert's bytes of each
        struct ltens {
            const q4::gguf_tensor * t[4] = {nullptr, nullptr, nullptr, nullptr};
            uint64_t                eb[4] = {0, 0, 0, 0};
        };
        std::vector<ltens> lt(np);
        for (uint32_t il = 0; il < np; ++il) {
            const q4::layer_tensors & L = m_.w().layers[il];
            const q4::gguf_tensor *   ts[4] = {L.ffn_gate_exps, L.ffn_up_exps, L.ffn_gate_up_exps, L.ffn_down_exps};
            for (int k = 0; k < 4; ++k) {
                if (ts[k] != nullptr) {
                    lt[il].t[k]  = ts[k];
                    lt[il].eb[k] = q4::row_bytes(ts[k]->type, ts[k]->ne[0]) * (uint64_t) ts[k]->ne[1];
                }
            }
        }
        // the sign-scale vectors of EXL3 expert tensors: every layer's, on every helper (small)
        uint64_t sides = 0;
        for (uint32_t il = 0; il < np; ++il) {
            for (int k = 0; k < 4; ++k) {
                const q4::gguf_tensor * t = lt[il].t[k];
                if (t != nullptr && q4::is_exl3_type(t->type)) {
                    sides += al((uint64_t) ne * (uint64_t) t->ne[0] * 2) + al((uint64_t) ne * (uint64_t) t->ne[1] * 2);
                }
            }
        }
        const uint64_t scratch = al(4ull * (uint64_t) Tc_ * (uint64_t) E) +
                                 al(4ull * (uint64_t) (Tc_ * k0) * (uint64_t) (E + 2 * nff + nff + E)) +
                                 al(4ull * (uint64_t) (Tc_ * k0)) + (256ull << 20);  // + the EXL3 kernels' scratch
        // the experts device 0's VRAM does not hold, in hot order (the plan's; by index when it has none)
        std::vector<uint32_t> order = ms.hot;
        if (order.empty()) {
            for (uint32_t e = 0; e < ne; ++e) {
                for (uint32_t il = 0; il < np; ++il) {
                    order.push_back(il * ne + e);
                }
            }
        }
        f_.helper_of.assign(np, std::vector<int8_t>(ne, -1));
        std::vector<uint64_t> budget((size_t) nd, 0), used((size_t) nd, 0);
        for (int d = 1; d < nd; ++d) {
            const q4_dev_info di = ops_->info(d);
            const uint64_t    need = opt_.vram_reserve + scratch + sides;
            budget[(size_t) d]     = di.mem_free > need ? di.mem_free - need : 0;
        }
        int      d_at = 1;
        uint64_t n_placed = 0, b_placed = 0;
        for (uint32_t x : order) {
            const uint32_t il = x / ne, e = x % ne;
            if (il >= np || plan_.host.layers[il].expert_tier.size() <= e ||
                plan_.host.layers[il].expert_tier[e] == q4w_tier::vram || f_.helper_of[il][e] >= 0) {
                continue;
            }
            uint64_t bytes = 0;
            for (int k = 0; k < 4; ++k) {
                bytes += lt[il].t[k] != nullptr ? al(lt[il].eb[k]) : 0;
            }
            while (d_at < nd && used[(size_t) d_at] + bytes > budget[(size_t) d_at]) {
                ++d_at;
            }
            if (d_at >= nd) {
                break;
            }
            used[(size_t) d_at] += bytes;
            f_.helper_of[il][e] = (int8_t) (d_at - 1);
            ++n_placed;
            b_placed += bytes;
        }
        if (n_placed == 0) {
            f_.helper_of.clear();
            return;
        }
        // each helper: one pool for its experts and the sides, the scratch, then the copies (from the host bytes)
        for (int d = 1; d < nd && used[(size_t) d] > 0; ++d) {
            q4_fwd::helper h;
            h.L                  = q4_launch{d, q4_queue_compute};
            const q4_launch lc   = q4_launch{d, q4_queue_copy};
            const auto      take_d = [&](uint64_t n) {
                void * p = ops_->alloc(d, (size_t) std::max<uint64_t>(n, 16), q4_mem::device);
                helper_allocs_.emplace_back(d, p);
                return static_cast<uint8_t *>(p);
            };
            uint8_t * pool = take_d(used[(size_t) d] + sides);
            uint64_t  off  = 0;
            auto      put  = [&](const void * src, uint64_t n) {
                uint8_t * dst = pool + off;
                ops_->copy(lc, dst, src, (size_t) n);  // (from pageable host memory: synchronous)
                off += al(n);
                return dst;
            };
            h.gate.assign(np, {});
            h.up.assign(np, {});
            h.gate_up.assign(np, {});
            h.down.assign(np, {});
            std::vector<const uint16_t *> * sv[4][2] = {{&h.gate_suh, &h.gate_svh}, {&h.up_suh, &h.up_svh},
                                                        {&h.gu_suh, &h.gu_svh}, {&h.down_suh, &h.down_svh}};
            std::vector<std::vector<const uint8_t *>> * pv[4] = {&h.gate, &h.up, &h.gate_up, &h.down};
            for (int k = 0; k < 4; ++k) {
                sv[k][0]->assign(np, nullptr);
                sv[k][1]->assign(np, nullptr);
            }
            for (uint32_t il = 0; il < np; ++il) {
                for (int k = 0; k < 4; ++k) {
                    const q4::gguf_tensor * t = lt[il].t[k];
                    if (t == nullptr) {
                        continue;
                    }
                    (*pv[k])[il].assign(ne, nullptr);
                    if (q4::is_exl3_type(t->type)) {
                        (*sv[k][0])[il] = reinterpret_cast<const uint16_t *>(
                            put(t->x3->suh, (uint64_t) ne * (uint64_t) t->ne[0] * 2));
                        (*sv[k][1])[il] = reinterpret_cast<const uint16_t *>(
                            put(t->x3->svh, (uint64_t) ne * (uint64_t) t->ne[1] * 2));
                    }
                    for (uint32_t e = 0; e < ne; ++e) {
                        if (f_.helper_of[il][e] == d - 1) {
                            (*pv[k])[il][e] = put(t->data + (uint64_t) e * lt[il].eb[k], lt[il].eb[k]);
                        }
                    }
                }
            }
            h.s_cur  = reinterpret_cast<float *>(take_d(4ull * (uint64_t) Tc_ * (uint64_t) E));
            h.s_xs   = reinterpret_cast<float *>(take_d(4ull * (uint64_t) (Tc_ * k0) * (uint64_t) E));
            h.s_gu   = reinterpret_cast<float *>(take_d(4ull * (uint64_t) (Tc_ * k0) * (uint64_t) (2 * nff)));
            h.s_act  = reinterpret_cast<float *>(take_d(4ull * (uint64_t) (Tc_ * k0) * (uint64_t) nff));
            h.s_down = reinterpret_cast<float *>(take_d(4ull * (uint64_t) (Tc_ * k0) * (uint64_t) E));
            h.s_cols = reinterpret_cast<int32_t *>(take_d(4ull * (uint64_t) (Tc_ * k0)));
            if (f_.droute) {  // the device router's: this helper's expert addresses (on device 0) and staging blocks
                std::vector<const uint8_t *> addr((size_t) np * 3 * ne, nullptr);
                for (uint32_t il = 0; il < np; ++il) {
                    const std::vector<std::vector<const uint8_t *>> * src[3] = {&h.gate, &h.up, &h.down};
                    for (int k = 0; k < 3; ++k) {
                        const auto & v = (*src[k])[il];
                        for (uint32_t e = 0; e < ne && e < v.size(); ++e) {
                            addr[((size_t) il * 3 + (size_t) k) * ne + e] = v[e];
                        }
                    }
                }
                h.rt_addr = static_cast<const uint8_t **>(take(addr.size() * sizeof(const uint8_t *)));
                ops_->copy(L_, h.rt_addr, addr.data(), addr.size() * sizeof(const uint8_t *));
                h.stage0 = static_cast<uint8_t *>(take(q4_route_stage_bytes(E)));
                h.stage  = take_d(q4_route_stage_bytes(E));
            }
            ops_->sync(lc);
            f_.helpers.push_back(std::move(h));
        }
        f_.down_in = static_cast<float *>(take(4ull * (uint64_t) (Tc_ * k0) * (uint64_t) E));
        if (f_.droute) {  // where each expert lies, for the device router: 0 here, h + 1 on helper h
            std::vector<int8_t> loc((size_t) np * ne, 0);
            f_.helper_layer.assign(np, 0);
            for (uint32_t il = 0; il < np; ++il) {
                for (uint32_t e = 0; e < ne; ++e) {
                    const int8_t h = f_.helper_of[il][e];
                    loc[(size_t) il * ne + e] = (int8_t) (h + 1);
                    f_.helper_layer[il]       = f_.helper_layer[il] || h >= 0;
                }
            }
            f_.dev_loc = static_cast<int8_t *>(take(loc.size()));
            ops_->copy(L_, f_.dev_loc, loc.data(), loc.size());
        }
        helper_note_ = ", " + std::to_string(n_placed) + " routed experts (" + fmt_mib(b_placed) + ") on " +
                       std::to_string(f_.helpers.size()) + " helper GPU" + (f_.helpers.size() > 1 ? "s" : "");
    }

    // Restore points on the device when the MTP block drafts: a drafting round takes one before its verify step and
    // restores it on a rejected draft, a device-to-device copy of the slot (tens of MB) instead of two trips over
    // PCIe. MAYA_Q4_RP_HOST=1 keeps them on the host.
    bool rp_on_dev() const { return mtp_ && std::getenv("MAYA_Q4_RP_HOST") == nullptr; }

    // the step record to the device: the bytes of a step of T inputs (q4_step_used; no kernel reads the embedding or
    // PLE rows past T, and the areas are sized for T_cap)
    void put_rec(const uint8_t * rec, int64_t T, int part = -1) {  // part -1: every part
        for (int p = 0; p < n_parts(); ++p) {
            if (part >= 0 && p != part) {
                continue;
            }
            const q4_fwd & f = pf(p);
            for (const q4_step_range & r : q4_step_used(builder_->layout(), T)) {
                if (r.bytes > 0) {
                    ops_->copy(f.L, f.rec + r.off, rec + r.off, (size_t) r.bytes);
                }
            }
        }
    }

    // a step over the parts in layer order: each part's layers, the residual over to the next part's device
    void run_step(const q4_step & st) {
        for (int p = 0; p < n_parts(); ++p) {
            q4_fwd & f = pf(p);
            if (p > 0) {
                q4_fwd & prev = pf(p - 1);
                ops_->copy_peer(f.L.dev, q4_dev_res(f), prev.L.dev, q4_dev_res(prev),
                                (size_t) st.T * (size_t) m_.hp().hc_dim() * sizeof(float));
            }
            q4_dev_forward_step(f, st);
        }
    }

    void * take(uint64_t bytes) {
        void * p = ops_->alloc(0, (size_t) std::max<uint64_t>(bytes, 16), q4_mem::device);
        allocs_.push_back(p);
        alloc_bytes_ += bytes;
        return p;
    }
    void * take_on(int dev, uint64_t bytes) {  // device memory of another device (released with the backend)
        if (dev == 0) {
            return take(bytes);
        }
        void * p = ops_->alloc(dev, (size_t) std::max<uint64_t>(bytes, 16), q4_mem::device);
        helper_allocs_.emplace_back(dev, p);
        alloc_bytes_ += bytes;
        return p;
    }
    int            n_parts() const { return 1 + (int) parts_.size(); }
    q4_fwd &       pf(int p) { return p == 0 ? f_ : parts_[(size_t) p - 1].f; }
    const q4_fwd & pf(int p) const { return p == 0 ? f_ : parts_[(size_t) p - 1].f; }
    q4_fwd &       flast() { return pf(n_parts() - 1); }
    int            last_part() const { return n_parts() - 1; }
    int            part_of(int32_t il) const {
        return layer_part_.empty() || il < 0 || (size_t) il >= layer_part_.size() ? 0 : layer_part_[(size_t) il];
    }
    uint8_t * slot_ptr_p(int p, int32_t s) const { return pf(p).state + (uint64_t) s * sl_.slot_bytes; }
    uint8_t * rp_buf(int p, int32_t s) const {  // part p's device restore point buffer of sequence s
        return p == 0 ? rp_dev_[(size_t) s] : parts_[(size_t) p - 1].rp_dev[(size_t) s];
    }
    void      sync_all() {
        for (int p = 0; p < n_parts(); ++p) {
            ops_->sync(pf(p).L);
        }
    }
    // The regions of a slot each part owns beyond part 0's (its layers' state, the PLE history, last_h): (offset,
    // bytes) of part p
    std::vector<std::pair<uint64_t, uint64_t>> owned(int p) const {
        const q4::hparams &                         hp = m_.hp();
        std::vector<std::pair<uint64_t, uint64_t>> r;
        for (int32_t il : gdn_layers_) {
            if (part_of(il) == p) {
                r.emplace_back(sl_.conv[(size_t) il], hp.gdn_conv_state_floats() * 4);
                r.emplace_back(sl_.ssm[(size_t) il], hp.gdn_ssm_state_floats() * 4);
            }
        }
        const uint64_t pool_b = (uint64_t) hp.kpool * q4_kv_row_bytes(kv_type_, (int32_t) hp.indexer_head_size);
        for (size_t il = 0; il < sl_.pool.size(); ++il) {
            if (sl_.pool[il] != q4_none && part_of((int32_t) il) == p) {
                r.emplace_back(sl_.pool[il], pool_b);
            }
        }
        if (sl_.ple_hist != q4_none && ple_part_ == p) {
            r.emplace_back(sl_.ple_hist, hp.ple_state_floats() * 4);
        }
        if (sl_.last_h != q4_none && last_part() == p) {
            r.emplace_back(sl_.last_h, (uint64_t) hp.hc_dim() * 4);
        }
        return r;
    }
    // A slot as one image of the one-device layout: part 0's slot, each other part's regions from that part. src(p):
    // the device address of part p's copy (a live slot or a restore point's buffer).
    template <class Src> void slot_image(Src src, std::vector<uint8_t> & out) const {
        out.resize((size_t) sl_.slot_bytes);
        ops_->copy(f_.L, out.data(), src(0), (size_t) sl_.slot_bytes);
        for (int p = 1; p < n_parts(); ++p) {
            for (const auto & rg : owned(p)) {
                if (rg.first != q4_none && rg.second > 0) {
                    ops_->copy(pf(p).L, out.data() + rg.first, src(p) + rg.first, (size_t) rg.second);
                }
            }
        }
    }
    // an image into every part's slot (each part reads its own regions of it)
    void slot_put(int32_t seq, const uint8_t * img) {
        for (int p = 0; p < n_parts(); ++p) {
            ops_->copy(pf(p).L, slot_ptr_p(p, seq), img, (size_t) sl_.slot_bytes);
        }
    }
    static uint8_t * align16(uint8_t * p) { return (uint8_t *) (((uintptr_t) p + 15) & ~(uintptr_t) 15); }
    uint8_t *        slot_ptr(int32_t s) const { return f_.state + (uint64_t) s * sl_.slot_bytes; }
    uint8_t *        kraw_ptr(int32_t s, int32_t il) const {  // (on the layer's part)
        return pf(part_of(il)).kraw + (uint64_t) s * kraw_slot_ + kraw_off_[(size_t) il];
    }

    void check_seq(int32_t seq) const {
        if (seq < 0 || seq >= n_s_ || !seqs_[(size_t) seq].used) {
            throw error("GPU backend: unknown sequence " + std::to_string(seq));
        }
    }

    void clear(int32_t s) {
        seqs_[(size_t) s].cells.clear();
        pages_->truncate(s, 0);
        upload_pages(false);
        for (int p = 0; p < n_parts(); ++p) {
            ops_->fill(pf(p).L, slot_ptr_p(p, s), 0, (size_t) sl_.slot_bytes);
        }
        if (!taps_.empty()) {
            taps_[(size_t) s].clear();
        }
    }

    void upload_pages(bool force) {
        if (!force && pages_->version() == pages_ver_) {
            return;
        }
        const std::vector<int32_t> & t = pages_->table();
        for (int p = 0; p < n_parts(); ++p) {
            ops_->copy(pf(p).L, const_cast<int32_t *>(pf(p).page_tab), t.data(), t.size() * sizeof(int32_t));
        }
        pages_ver_ = pages_->version();
    }

    const q4::model &                m_;
    q4::gpu_backend_options          opt_;
    std::unique_ptr<q4_dev_ops>      ops_;
    q4_dev_fb *                      fb_ = nullptr;
    q4_launch                        L_;
    int32_t                          Tc_ = 1, n_s_ = 1, max_pg_ = 1, out_cap_ = 1;
    uint32_t                         kv_type_ = q4::T_F16;
    bool                             mtp_     = false;
    q4w_plan                         plan_;
    std::unique_ptr<q4_expert_tiers> tiers_;
    q4_state_layout                  sl_;
    q4_kv_layout                     kl_;
    std::unique_ptr<q4_kv_pages>     pages_;
    uint64_t                         pages_ver_ = ~(uint64_t) 0;
    std::unique_ptr<q4_step_builder> builder_;
    std::vector<uint8_t>             rec_h_;
    q4_fwd                           f_;
    std::vector<void *>              allocs_;
    std::vector<std::pair<int, void *>> helper_allocs_;  // (device, memory) beyond device 0 (helpers, split parts)
    // The layer split (design 6.1): the devices after the first, each running its trunk layers with its own forward.
    // Every part keeps the one-device layouts of the state slots, the KV pages and the raw indexer keys (offsets are
    // the same on every part; a part fills its layers' regions), so a state record or a restore point is the merged
    // image of the parts' slots (slot_image). Empty: one device (and maybe helper GPUs).
    struct part_t {
        q4_fwd                 f;
        std::vector<uint8_t *> rp_dev;  // per sequence: the slot's copy for the device restore points
    };
    std::vector<part_t> parts_;
    std::vector<int8_t> layer_part_;  // [n_layer_all]: the part of each layer (empty: one device)
    int                 ple_part_ = 0;  // the part of the PLE layer (its history in the state)
    std::string         split_note_;
    std::vector<uint8_t *>              rp_dev_;         // per sequence: a device copy of the slot (rp_take)
    std::vector<int32_t>                rp_dev_id_;      // the point holding it, -1: free
    std::string                         helper_note_;
    uint64_t                         alloc_bytes_ = 0;
    std::vector<seq_t>               seqs_;
    std::map<int32_t, rp_t>          rps_;
    int32_t                          next_rp_ = 0;
    std::vector<int32_t>             tap_ids_;
    std::vector<void *>              taps_dev_;
    std::vector<std::vector<std::vector<float>>> taps_;  // [seq][tapped layer]: rows of the last append
    // the layers of a state record (docs/qwen4moe/STATE.md section 2), in layer order
    std::vector<int32_t> attn_layers_;  // the trunk's attention layers
    std::vector<int32_t> gdn_layers_;   // its linear (Gated DeltaNet) layers
    std::vector<int32_t> mtp_layers_;   // the MTP block's one layer (empty without MTP)
    // the whole-cell raw indexer keys (STATE.md section 2): a slot at kraw_off_[layer] + cell * row_bytes inside
    // the slot's kraw_slot_ bytes (q4_dev_forward.h q4_fwd::kraw)
    std::vector<uint64_t>            kraw_off_;
    uint64_t                         kraw_slot_ = 0;
    uint64_t                         kraw_need_ = 0;  // what the memory plan leaves for the raw indexer keys
    q4::backend_info                 info_;
    q4::backend_counters             counters_;
};

}  // namespace

namespace q4 {

std::unique_ptr<backend> make_dev_backend(const model & m, const gpu_backend_options & opt,
                                          std::unique_ptr<q4_dev_ops> ops) {
    return std::unique_ptr<backend>(new dev_backend(m, opt, std::move(ops)));
}

}  // namespace q4
