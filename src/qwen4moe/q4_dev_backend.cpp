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

#include "gpu/q4a_head.h"
#include "q4_dev_forward.h"
#include "q4_dev_tiers.h"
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

// A placement that failed for want of device memory (q4_dev_ops::alloc's own words: q4g_ctx "out of memory", the CUDA
// runtime's "out of memory", HIP's hipErrorOutOfMemory), the one failure a start recovers from: the plan is made
// again with more of the card left free (dev_backend::place), which keeps fewer routed experts in VRAM.
bool is_out_of_memory(const std::exception & e) {
    const std::string w = e.what();
    return w.find("out of memory") != std::string::npos || w.find("OutOfMemory") != std::string::npos;
}

// What each retry leaves more of the device free than opt.vram_reserve (0, 256 MiB, 768 MiB, 1792 MiB): enough for a
// browser or a compositor on the card the display is on, and for the case where the card was already short.
constexpr uint64_t k_retry_step = 256ull << 20;

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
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
// The fast GEMV's quantised-input scratch (gpu/q4k_gemvf.h: q4_xq_row_floats): the widest weight input of the
// architecture (every projection reads n_embd, the FFNs their own width), in whole 32-blocks, as one prec-2 row
// (P * n / 4 codes and 2 * n / 32 scale floats, rounded up to 4 floats), and the rows of one step: an mm quantises at
// most T_cap columns, the MoE down and up passes T * k0 <= 8 * k0 slot rows.
int64_t fast_n_in(const q4::hparams & hp) {
    int64_t n = std::max<int64_t>((int64_t) hp.n_embd, (int64_t) hp.n_ff_shexp);
    for (uint32_t f : hp.n_ff_exp) {
        n = std::max<int64_t>(n, (int64_t) f);
    }
    n = std::max<int64_t>(n, (int64_t) hp.ssm_d_inner);
    n = std::max<int64_t>(n, (int64_t) hp.indexer_head_size * (int64_t) hp.indexer_n_head);
    for (uint32_t h : hp.n_head) {
        n = std::max<int64_t>(n, (int64_t) h * (int64_t) hp.head_dim);
    }
    for (uint32_t h : hp.n_head_kv) {
        n = std::max<int64_t>(n, (int64_t) h * (int64_t) hp.head_dim);
    }
    return (n + 31) / 32 * 32;
}

uint64_t fast_scratch_floats(const q4::hparams & hp, int64_t tc, int64_t k0) {
    const int64_t n = fast_n_in(hp);
    const int64_t f = 2 * (n / 4) + 2 * (n / 32);
    return (uint64_t) ((f + 3) & ~(int64_t) 3) * (uint64_t) std::max<int64_t>(tc, 8 * k0);
}

class dev_backend final : public q4::backend {
  public:
    // One stage of the layer split: device dev runs the trunk layers [il0, il1), first embeds the step's token rows,
    // last holds the output head (and the MTP block). A start without a split is one stage over every layer.
    struct stage_spec {
        int  dev   = 0;
        int  il0   = 0;
        int  il1   = 0;  // 0: n_layer
        bool first = true;
        bool last  = true;
    };

    dev_backend(const q4::model & m, const q4::gpu_backend_options & opt, std::shared_ptr<q4_dev_ops> ops,
                const stage_spec & sp) :
        m_(m), opt_(opt), ops_(std::move(ops)), dev_(sp.dev), il0_(sp.il0), il1_(sp.il1), first_(sp.first),
        last_(sp.last) {
        const q4::hparams & hp = m.hp();
        if (!ops_ || ops_->n_devices() <= dev_ || dev_ < 0) {
            throw error("GPU backend: no device");
        }
        if (il1_ <= 0) {
            il1_ = (int) hp.n_layer;
        }
        if (il0_ < 0 || il1_ < il0_ || (uint32_t) il1_ > hp.n_layer || (first_ && il0_ != 0) ||
            (!first_ && il0_ == 0) || (last_ && il1_ != (int) hp.n_layer) || (!last_ && il1_ == (int) hp.n_layer)) {
            throw error("GPU backend: the stage's layer range [" + std::to_string(il0_) + ", " + std::to_string(il1_) +
                        ") is not a part of the trunk");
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
        const q4_dev_info di = ops_->info(dev_);
        // the fast GEMV per weight class (q4fast_*, q4_dev_forward.h): the default set is the classes that pass the
        // end-to-end check against the CPU reference; MAYA_Q4_GPU_FAST=<mask> picks another set (0: none);
        // --repeatable: none
        uint32_t fast = q4_fast_default;
        if (const char * e = std::getenv("MAYA_Q4_GPU_FAST")) {
            fast = (uint32_t) std::strtoul(e, nullptr, 0);
        }
        f_.fast = opt.repeatable ? 0u : fast;
        // the batched prompt steps (4.7): the option, or MAYA_Q4_GPU_PREFILL over it (-1: with the fast paths)
        f_.prefill = opt.prefill;
        if (const char * e = std::getenv("MAYA_Q4_GPU_PREFILL")) {
            f_.prefill = std::atoi(e);
        }
        // decode steps as captured graphs (design 6.3) where the device runs them and the vendor gains from them: not
        // on HIP RDNA (gfx10xx-gfx12xx); MAYA_Q4_GPU_GRAPHS=0/1 overrides
        graphs_ = di.graphs && !(di.backend == "hip" && di.arch.rfind("gfx1", 0) == 0);
        win_rows_ = di.backend == "cuda" && di.arch == "sm_86";
        if (const char * e = std::getenv("MAYA_Q4_GPU_GRAPHS")) {
            graphs_ = di.graphs && std::atoi(e) != 0;
        }
        fb_->set_fast(false);
        L_   = q4_launch{dev_, q4_queue_compute};
        Tc_  = (int32_t) std::min<uint32_t>(opt.n_ubatch, 4096);
        if ((di.backend == "cuda" || di.backend == "hip") && opt.n_ubatch == 512) {
            const uint64_t avail = di.mem_free > opt.vram_reserve ? di.mem_free - opt.vram_reserve : 0;
            if (avail >= (16ULL << 30)) {
                Tc_ = 2048;
            }
        } else if (di.backend == "sycl" && opt.n_ubatch == 512) {
            const uint64_t avail = di.mem_free > opt.vram_reserve ? di.mem_free - opt.vram_reserve : 0;
            if (avail >= (10ULL << 30)) {
                Tc_ = 2048;
            }
        }
        if (const char * e = std::getenv("MAYA_Q4_GPU_UBATCH")) {
            const int u = std::atoi(e);
            if (u >= 1 && u <= 4096) {
                Tc_ = u;
            }
        }
        n_s_ = opt.n_seq_max;
        win_cap_ = opt.verify_window;
        if (const char * e = std::getenv("MAYA_Q4_GPU_WINDOW")) {
            win_cap_ = std::atoi(e);
        }
        win_cap_ = std::min<int32_t>(win_cap_, std::min<int32_t>(16, Tc_));
        if (win_cap_ < 2) {
            win_cap_ = 0;
        }

        // the MTP block (6.4): hosted on the last stage only, and from the model file only (a separate MTP file
        // drafts with its own embedding and output, which the plan does not hold yet)
        mtp_ = opt.mtp && last_;
        if (mtp_ && !m.has_mtp()) {
            throw error("GPU backend: MTP was requested, but " + m.mtp_note());
        }
        if (mtp_ && (m.w().mtp_tok_embd != m.w().tok_embd || m.w().mtp_output != m.w().output)) {
            throw error("GPU backend: an MTP block from a separate file is not built yet (its own embedding and output)");
        }

        // state slots, KV pages, the record, the scratch: planned first, the weights get the memory they leave. A
        // stage plans the state its own layers hold; its last stage also the last hidden state (and the MTP block).
        sl_       = q4_plan_state(hp, il0_, il1_, last_, mtp_, kv_type_);
        kl_       = q4_plan_kv(hp, il0_, il1_, mtp_, kv_type_);

        // the layers of a state record (docs/qwen4moe/STATE.md section 2): the trunk's attention layers and its
        // linear layers in layer order, and the MTP block's one layer. A record is one stage's part of the state.
        for (int32_t il = il0_; il < il1_; ++il) {
            if (hp.is_recr[(size_t) il]) {
                gdn_layers_.push_back(il);
            } else {
                attn_layers_.push_back(il);
            }
        }
        if (mtp_) {
            mtp_layers_.push_back((int32_t) hp.n_layer);
        }
        for (int32_t il : attn_layers_) {
            if (kl_.k_off[(size_t) il] == q4_none || kl_.v_off[(size_t) il] == q4_none) {
                throw error("GPU backend: layer " + std::to_string(il) + " is not on this device; a state record "
                            "holds it on the stage that runs it");
            }
        }
        for (int32_t il : gdn_layers_) {
            if (sl_.conv[(size_t) il] == q4_none || sl_.ssm[(size_t) il] == q4_none) {
                throw error("GPU backend: layer " + std::to_string(il) + " is not on this device; a state record "
                            "holds it on the stage that runs it");
            }
        }
        for (int32_t il : mtp_layers_) {
            if (hp.is_recr[(size_t) il] || kl_.k_off[(size_t) il] == q4_none || kl_.v_off[(size_t) il] == q4_none) {
                throw error("GPU backend: the MTP block's layer " + std::to_string(il) +
                            " is not an attention layer on this device; a state record cannot hold it");
            }
        }
        if (last_ && sl_.last_h == q4_none) {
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
            const int32_t il_end = mtp_ ? (int32_t) hp.n_layer + 1 : il1_;
            for (int32_t il = il0_; il < il_end && il < (int32_t) hp.n_layer_all && il < (int32_t) hp.is_recr.size(); ++il) {
                if (!hp.is_recr[(size_t) il] && hp.is_qsa((uint32_t) il)) {
                    most = align(most + (uint64_t) opt.n_ctx * kraw_row_bytes(), 256);
                }
            }
            kraw_need_ = align(most, 256) * (uint64_t) n_s_;
        }

        max_pg_   = (int32_t) ((opt.n_ctx + kl_.page_cells - 1) / kl_.page_cells);
        pages_.reset(new q4_kv_pages(n_s_ * max_pg_, kl_.page_cells, n_s_, max_pg_));
        q4_step_options so;
        so.tok_rows  = true;
        so.zero_tail = false;
        so.n_slots  = n_s_;
        builder_.reset(new q4_step_builder(m, Tc_, false, so, nullptr));
        const q4_step_layout & lay = builder_->layout();
        out_cap_ = std::min<int32_t>(64, Tc_);
        const uint64_t kv_bytes = kl_.page_bytes * (uint64_t) n_s_ * (uint64_t) max_pg_;
        if (di.backend != "emu") {
            try {
                rec_pin_ = static_cast<uint8_t *>(ops_->alloc(dev_, (size_t) lay.bytes + 16, q4_mem::host_pinned));
                std::memset(rec_pin_, 0, (size_t) lay.bytes + 16);
            } catch (...) {
                rec_pin_ = nullptr;
            }
        }
        if (rec_pin_ == nullptr) {
            rec_h_.assign(lay.bytes + 16, 0);
        }

        struct undo {  // a throw from here on frees what the constructor took (the destructor does not run)
            dev_backend * b;
            bool          armed;
            ~undo() {
                if (armed) {
                    b->free_all();
                }
            }
        } guard{ this, true };
        // The placement: the plan of this one device, its upload and every allocation that depends on them. A device
        // whose free memory has shrunk since the plan was made - another program took it (a browser or the desktop on
        // the card the display is on) - refuses an allocation; the start does not die there: the plan is made again
        // with more of the card left free, so fewer routed experts stay in VRAM and the rest are served from RAM
        // (q4_dev_tiers.h). Only a device that is still short after the last attempt refuses the start, with the
        // message of what was being placed and what to change (take()).
        q4_mem_split ms;
        std::string  refused;
        for (const uint64_t extra : {uint64_t{0}, k_retry_step, 3 * k_retry_step, 7 * k_retry_step}) {
            try {
                ms = place(lay, kv_bytes, di, extra);
                refused.clear();
                break;
            } catch (const std::exception & e) {
                if (!is_out_of_memory(e)) {
                    throw;
                }
                refused = e.what();
                unplace();
            }
        }
        if (!refused.empty()) {
            throw error("GPU backend: " + di.name + " has no room for this start after planning again with more of " +
                        "it left free: " + refused);
        }
        guard.armed = false;

        seqs_.resize((size_t) n_s_);
        info_.name          = di.backend;
        std::string devtxt  = di.name + " (" + di.arch + ")";
        if (il0_ != 0 || il1_ != (int) hp.n_layer) {
            devtxt += ", stage layers " + std::to_string(il0_) + "-" + std::to_string(il1_ - 1);
        }
        info_.description   = devtxt + ", " + opt.kv_type + " KV, weights " +
                            fmt_mib(plan_.dev_bytes.empty() ? 0 : plan_.dev_bytes[0]) + " in VRAM, step 1 kernels";
        uint64_t n_tier[3] = {0, 0, 0};  // trunk experts per tier, of this stage's layers
        for (int32_t il = il0_; il < il1_ && il < (int32_t) plan_.host.layers.size(); ++il) {
            for (q4w_tier t : plan_.host.layers[(size_t) il].expert_tier) {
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
        info_.n_vocab      = hp.n_vocab;
        info_.n_embd        = hp.n_embd;
        info_.n_ctx         = opt.n_ctx;
        info_.n_seq_max     = n_s_;
        info_.n_threads     = 1;
        info_.kv_type       = opt.kv_type;
        info_.experts_total = (uint64_t) (il1_ - il0_) * hp.n_expert;
        info_.experts_vram  = n_tier[0];
        info_.experts_ram   = n_tier[1];
        info_.embd_input    = false;
        info_.mtp           = mtp_;
        info_.verify_window = win_cap_;
        if (mtp_) {
            info_.description += ", MTP block";
        }
        for (const std::string & n : ms.notes) {  // the memory plan's notes (the KV pages in RAM among them)
            info_.description += "; " + n;
        }
    }

    ~dev_backend() override { free_all(); }

    // every device allocation (also of a partly made backend: q4w_release takes a partly uploaded plan)
    void free_all() noexcept {
        try {
            ops_->sync(L_);
        } catch (...) {
        }
        drop_graphs();
        if (rec_pin_ != nullptr) {
            try {
                ops_->release(dev_, rec_pin_, q4_mem::host_pinned);
            } catch (...) {
            }
            rec_pin_ = nullptr;
        }
        for (void * p : allocs_) {
            try {
                ops_->release(dev_, p, q4_mem::device);
            } catch (...) {
            }
        }
        allocs_.clear();
        for (void * p : taps_dev_) {
            try {
                ops_->release(dev_, p, q4_mem::device);
            } catch (...) {
            }
        }
        taps_dev_.clear();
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
        b.state_per_seq = sl_.slot_bytes;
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

    // --- the layer split's seams (q4_dev_backend.cpp's stage_chain) -----------------------------------------------
    int device() const { return dev_; }
    uint64_t weights_vram() const {  // the plan's weight bytes on this stage's device
        uint64_t n = 0;
        for (uint64_t x : plan_.dev_bytes) {
            n += x;
        }
        return n;
    }
    // the B_RES scratch of the last step: [T][hc_dim] floats, the residual the next stage reads (q4_dev_forward.cpp)
    float * residual_rows() const { return f_.buf.empty() ? nullptr : f_.buf[0]; }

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
        for (const auto & pr : pages_->copy(src, dst)) {
            ops_->copy(L_, f_.pages + (uint64_t) pr.second * kl_.page_bytes,
                       f_.pages + (uint64_t) pr.first * kl_.page_bytes, (size_t) kl_.page_bytes);
        }
        ops_->copy(L_, slot_ptr(dst), slot_ptr(src), (size_t) sl_.slot_bytes);
        // the raw indexer keys of every cell (a copy's cuts re-pool from them, as the source's do)
        const int64_t nk = seqs_[(size_t) src].cells.size();
        if (f_.kraw != nullptr && nk > 0) {
            const uint64_t rb = kraw_row_bytes();
            for (size_t il = 0; il < kraw_off_.size(); ++il) {
                if (kraw_off_[il] == q4_none) {
                    continue;
                }
                ops_->copy(L_, kraw_ptr(dst, (int32_t) il), kraw_ptr(src, (int32_t) il),
                           (size_t) ((uint64_t) nk * rb));
            }
        }
        const size_t cp = sizeof(int32_t) * 3u * (size_t) info_.n_ctx;  // the cell positions of the slot
        ops_->copy(L_, reinterpret_cast<uint8_t *>(f_.cell_pos) + (size_t) dst * cp,
                   reinterpret_cast<const uint8_t *>(f_.cell_pos) + (size_t) src * cp, cp);
        seqs_[(size_t) dst].cells = seqs_[(size_t) src].cells;
        if (win_seq_ == dst) {
            win_seq_ = -1;
        }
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
            put_floats(w, seq, sl_.conv[(size_t) il], m_.hp().gdn_conv_state_floats());
            put_floats(w, seq, sl_.ssm[(size_t) il], m_.hp().gdn_ssm_state_floats());
        }
        put_floats(w, seq, sl_.ple_hist, m_.hp().ple_state_floats());
        put_floats(w, seq, sl_.last_h, m_.hp().hc_dim());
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
        if (win_seq_ == seq) {
            win_seq_ = -1;
        }
        if (!taps_.empty()) {
            taps_[(size_t) seq].clear();
        }
        ops_->sync(L_);
    }

    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        return append_stage(seq, in, opt, false);
    }

    // One stage's append of the layer split (the chain calls it): res_in: the step's residual [T][D] of the inputs
    // is already in this stage's B_RES buffer (copied from the stage before); false: it embeds the record's rows.
    q4::append_result append_stage(int32_t seq, const q4::seq_input & in, const q4::append_options & opt,
                                   bool res_in) {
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
        if (opt.verify_window) {
            if (win_cap_ < 2 || f_.win == nullptr) {
                throw error("append: this backend has no verify window");
            }
            if (in.n < 2 || in.n > win_cap_) {
                throw error("append: verify window takes 2 to " + std::to_string(win_cap_) + " inputs");
            }
            if (!opt.snap_at.empty()) {
                throw error("append: verify window cannot take restore points");
            }
            if (opt.chunk > 0 && opt.chunk < in.n) {
                throw error("append: verify window must fit in one step");
            }
        }
        if (in.n == 0) {
            if (opt.logits_out) {
                opt.logits_out->clear();
            }
            return res;
        }
        win_seq_ = -1;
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
            f_.res_in    = res_in;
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
                si.flags  = (opt_.repeatable ? q4_step_repeatable : 0) | (opt.verify_window ? q4_step_window | (win_rows_ ? q4_step_win_rows : 0) : 0);
                uint8_t *     rec = align16(rec_pin_ != nullptr ? rec_pin_ : rec_h_.data());
                const q4_step st  = builder_->build(S.cells, si, rec);
                upload_step_record(st, rec);
                try {
                    run_step(st);
                } catch (const std::exception & e) {
                    // a stage of the layer split says which layers it was running (the weights' names are not in
                    // the step), a single stage keeps the message as it was
                    if (il0_ != 0 || il1_ != (int) m_.hp().n_layer) {
                        throw error("GPU backend: stage on device " + std::to_string(dev_) + ", layers [" +
                                    std::to_string(il0_) + ", " + std::to_string(il1_) + "): " + e.what());
                    }
                    throw;
                }
                if (n_out > 0) {
                    float * dst = all ? rows.data() + done * V : (rows.resize((size_t) V), rows.data());
                    ops_->copy(L_, dst, f_.logits, (size_t) (n_out * V) * sizeof(float));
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
            ops_->sync(L_);
        } catch (...) {
            for (const q4::restore_point & r : res.snaps) {
                rp_free(r.id);
            }
            throw;
        }
        pages_->truncate(seq, S.cells.size());
        upload_pages(false);
        if (opt.verify_window && res.n_done == in.n) {
            win_seq_  = seq;
            win_len0_ = len0;
            win_len1_ = len0 + in.n;
        }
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
        rp_t r;
        r.pos = len;
        r.state.resize((size_t) sl_.slot_bytes);
        ops_->copy(L_, r.state.data(), slot_ptr(seq), (size_t) sl_.slot_bytes);
        const int32_t id = next_rp_++;
        rps_[id]         = std::move(r);
        q4::restore_point p;
        p.id    = id;
        p.pos   = len;
        p.bytes = sl_.slot_bytes;
        return p;
    }

    void rp_free(int32_t rp) override { rps_.erase(rp); }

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
        if (it->second.pool) {
            ops_->copy(L_, slot_ptr(seq), it->second.state.data(), (size_t) sl_.slot_bytes);
        } else {
            // A point read from a file holds no unfinished pool (STATE.md section 3 has none): put the point's state
            // in, then put the raw keys of its block back into the pool, which the reference does too (a cut block
            // is pooled again from the raw keys it kept, q4_ref.cpp truncate_mem / 1341-1360). The device keeps
            // those of every cell, so the block's pooled key is the one the never-cut sequence has.
            ops_->copy(L_, slot_ptr(seq), it->second.state.data(), (size_t) sl_.slot_bytes);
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
                    ops_->copy(L_, slot_ptr(seq) + sl_.pool[(size_t) il],
                               kraw_ptr(seq, il) + (uint64_t) (pos - r) * rb, (size_t) ((uint64_t) r * rb));
                }
            }
        }
        S.cells.truncate(it->second.pos);
        pages_->truncate(seq, it->second.pos);
        if (win_seq_ == seq) {
            win_seq_ = -1;
        }
        upload_pages(false);
    }

    void window_keep(int32_t seq, int64_t len) override {
        check_seq(seq);
        if (win_seq_ != seq) {
            throw error("window_keep: no active verify window on sequence " + std::to_string(seq));
        }
        if (len <= win_len0_ || len > win_len1_) {
            throw error("window_keep: length " + std::to_string(len) + " is outside the active verify window (" +
                        std::to_string(win_len0_) + ", " + std::to_string(win_len1_) + "]");
        }
        const int64_t len0 = win_len0_;
        const int64_t len1 = win_len1_;
        win_seq_           = -1;
        if (len == len1) {
            return;
        }
        const int64_t snap = len - len0 - 1;
        ops_->copy(L_, slot_ptr(seq), f_.win + (uint64_t) snap * sl_.slot_bytes, (size_t) sl_.slot_bytes);
        const int64_t kp = (int64_t) m_.hp().kpool;
        const int64_t r  = kp > 0 ? len % kp : 0;
        if (r > 0) {
            const uint64_t rb      = kraw_row_bytes();
            auto           fix_qsa = [&](int32_t il) {
                if (!plan_.dev.layers[(size_t) il].qsa) {
                    return;
                }
                if (sl_.pool[(size_t) il] == q4_none) {
                    throw error("GPU backend: the state block has no room for layer " + std::to_string(il) +
                                "'s unfinished pool");
                }
                ops_->copy(L_, slot_ptr(seq) + sl_.pool[(size_t) il],
                           kraw_ptr(seq, il) + (uint64_t) (len - r) * rb, (size_t) ((uint64_t) r * rb));
            };
            for (int32_t il : attn_layers_) {
                fix_qsa(il);
            }
            for (int32_t il : mtp_layers_) {
                fix_qsa(il);
            }
        }
        seqs_[(size_t) seq].cells.truncate(len);
        pages_->truncate(seq, len);
        upload_pages(false);
        if (!taps_.empty()) {
            const size_t keep_f = (size_t) ((len - len0) * (int64_t) info_.n_embd);
            for (std::vector<float> & v : taps_[(size_t) seq]) {
                if (v.size() > keep_f) {
                    v.resize(keep_f);
                }
            }
        }
    }

    uint64_t rp_bytes_at(int64_t) const override { return sl_.slot_bytes; }

    void rp_write(int32_t rp, std::vector<uint8_t> & out) const override {
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error("no restore point " + std::to_string(rp));
        }
        const rp_t & r = it->second;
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
        const int32_t nl = (int32_t) m_.hp().n_layer;
        for (int32_t il : layers) {
            if (il < 0 || il >= nl) {
                throw error("tap_layers: layer " + std::to_string(il) + " is not a trunk layer (0.." +
                            std::to_string(nl - 1) + ")");
            }
        }
        ops_->sync(L_);
        drop_graphs();  // they write the old tap rows
        for (void * p : taps_dev_) {
            ops_->release(dev_, p, q4_mem::device);
        }
        taps_dev_.clear();
        f_.tap_rows.clear();
        tap_ids_ = layers;
        for (size_t k = 0; k < layers.size(); ++k) {
            void * p = ops_->alloc(dev_, sizeof(float) * (size_t) Tc_ * info_.n_embd, q4_mem::device);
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
        const uint64_t pool_off = sl_.pool.size() > m_.hp().n_layer ? sl_.pool[m_.hp().n_layer] : q4_none;
        const size_t   pool_bytes =
            pool_off != q4_none ? (size_t) ((uint64_t) m_.hp().kpool *
                                            q4_kv_row_bytes(kv_type_, (int32_t) m_.hp().indexer_head_size))
                                : 0;
        if (pool_bytes > 0) {
            ops_->copy(L_, mtp_pool_save_, slot_ptr(seq) + pool_off, pool_bytes);
        }
        const auto put_back = [&]() {
            if (pool_bytes > 0) {
                ops_->copy(L_, slot_ptr(seq) + pool_off, mtp_pool_save_, pool_bytes);
            }
            S.cells.truncate(len);
            pages_->truncate(seq, len);
            upload_pages(false);
        };
        try {
            float *        h0 = q4_dev_mtp_h(f_, 0);
            const uint64_t D  = m_.hp().hc_dim();
            ops_->copy(L_, h0, slot_ptr(seq) + sl_.last_h, (size_t) D * sizeof(float));
            int32_t tok = last;
            for (int32_t i = 0; i < n_max; ++i) {
                q4_step_input si;
                si.T          = 1;
                si.tokens     = &tok;
                si.n_out      = 1;
                si.slot       = seq;
                si.flags      = opt_.repeatable ? q4_step_repeatable : 0;
                uint8_t *     rec = align16(rec_pin_ != nullptr ? rec_pin_ : rec_h_.data());
                const q4_step st  = builder_->build(S.cells, si, rec);
                upload_step_record(st, rec);
                run_mtp_step(st, i & 1);
                ops_->fill(L_, draft_buf_, 0, sizeof(int32_t));
                q4a_head ha{};
                ha.logits  = f_.logits;
                ha.n_vocab = (int32_t) V;
                ha.k       = Q4A_DRAFT_K;
                ha.p_min   = p_min;
                ha.i       = 0;
                ha.n_max   = 1;
                ha.stop    = reinterpret_cast<int32_t *>(draft_buf_);
                ha.tokens  = reinterpret_cast<int32_t *>(draft_buf_ + 16);
                ha.p_top   = reinterpret_cast<float *>(draft_buf_ + 32);
                ha.scratch = reinterpret_cast<q4a_top *>(draft_buf_ + 128);
                ops_->draft_pick(L_, ha);
                uint8_t res_h[48];
                ops_->copy(L_, res_h, draft_buf_, sizeof(res_h));
                int32_t stop_v = 0, pick_tok = 0;
                float   pick_p = 0.0f;
                std::memcpy(&stop_v, res_h, 4);
                std::memcpy(&pick_tok, res_h + 16, 4);
                std::memcpy(&pick_p, res_h + 32, 4);
                if (stop_v != 0 || pick_p < p_min) {
                    break;
                }
                out.push_back(pick_tok);
                p_out.push_back(pick_p);
                tok = pick_tok;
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
        std::vector<uint8_t> state;
    };

    // what the constructor takes on the device besides the weights and the KV pages (q4_dev_tiers.h)
    q4_mem_need dev_need(const q4::model & m, uint64_t rec_bytes, uint64_t kv_bytes) const {
        const q4::hparams & hp = m.hp();
        const uint64_t      T  = (uint64_t) Tc_;
        const uint64_t      k0 = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        q4_mem_need         n;
        n.n_ctx = opt_.n_ctx;
        n.kv    = kv_bytes;
        n.t_cap = Tc_;
        const uint64_t win_bytes = win_cap_ >= 2 ? sl_.slot_bytes * (uint64_t) (win_cap_ - 1) : 0;
        n.fixed = rec_bytes + sl_.slot_bytes * (uint64_t) n_s_ + win_bytes + 4 * (uint64_t) n_s_ * (uint64_t) max_pg_ +
                  4 * (uint64_t) q4_dev_forward_ints(m, Tc_, opt_.n_ctx) + 12 * (uint64_t) n_s_ * (uint64_t) opt_.n_ctx +
                  4 * T * k0 + 4 * std::min<uint64_t>(64, T) * hp.n_vocab;
        for (uint64_t x : q4_dev_forward_bufs(m, Tc_, opt_.n_ctx, mtp_)) {
            n.fixed += 4 * x + 256;
        }
        n.fixed += kraw_need_;     // the raw indexer keys' rows (the most the QSA layers can take)
        if (f_.fast != 0) {  // the fast GEMV's quantised-input scratch, taken at creation (reserve_fast)
            n.fixed += 4 * fast_scratch_floats(hp, Tc_, (int64_t) k0) + 256;
        }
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

    uint8_t * page_ptr(int32_t slot, int64_t cell) const {
        const int32_t pg = pages_->page(slot, cell);
        if (pg < 0) {
            throw error("GPU backend: a cell of the sequence has no KV page");
        }
        return f_.pages + (uint64_t) pg * kl_.page_bytes;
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
    void put_floats(st_writer & w, int32_t seq, uint64_t off, uint64_t count) const {
        w.u64(count);
        if (count == 0) {
            return;
        }
        if (off == q4_none) {
            throw error("GPU backend: the state block has no room for one of this model's buffers");
        }
        std::vector<uint8_t> h((size_t) (count * sizeof(float)));
        ops_->copy(L_, h.data(), slot_ptr(seq) + off, h.size());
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
        w.u64((uint64_t) hp.head_dim * hp.n_head_kv[(size_t) il] * (uint64_t) n);
        for (int64_t c = 0; c < n; c += pc) {
            const int64_t k   = std::min<int64_t>(pc, n - c);
            const size_t  len = (size_t) ((uint64_t) k * cb);
            ops_->copy(L_, h.data(), page_ptr(seq, c) + off, len);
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
        ops_->copy(L_, h.data(), kraw_ptr(seq, il), h.size());
        w.bytes(h.data(), h.size());
    }

    void put_kpool(st_writer & w, int32_t seq, int64_t n, int32_t il) const {
        const q4::hparams &  hp  = m_.hp();
        const uint64_t       rb  = kraw_row_bytes();
        const int64_t        kp  = (int64_t) hp.kpool;
        const int64_t        np  = n / kp;
        const int64_t        ppp = (int64_t) kl_.page_cells / kp;  // pools in one page
        std::vector<uint8_t> h((size_t) ((uint64_t) ppp * rb));
        w.u64((uint64_t) np * hp.indexer_head_size);
        for (int64_t p = 0; p < np; p += ppp) {
            const int64_t k   = std::min<int64_t>(ppp, np - p);
            const size_t  len = (size_t) ((uint64_t) k * rb);
            ops_->copy(L_, h.data(), page_ptr(seq, p * kp) + kl_.kp_off[(size_t) il], len);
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

    void copy_up(int32_t seq, uint64_t off, const void * src, uint64_t bytes) const {
        if (bytes == 0) {
            return;
        }
        if (off == q4_none) {
            throw error("GPU backend: the state block has no room for one of this model's buffers");
        }
        ops_->copy(L_, slot_ptr(seq) + off, src, (size_t) bytes);
    }

    void put_kv_dev(int32_t seq, const uint8_t * src, int64_t n, int32_t il, uint64_t off) const {
        const uint64_t cb = cell_kv_bytes(il);
        const int32_t  pc = kl_.page_cells;
        for (int64_t c = 0; c < n; c += pc) {
            const int64_t k   = std::min<int64_t>(pc, n - c);
            const size_t  len = (size_t) ((uint64_t) k * cb);
            ops_->copy(L_, page_ptr(seq, c) + off, src + (size_t) ((uint64_t) c * cb), len);
        }
    }

    void put_pool_dev(int32_t seq, const uint8_t * kraw, const uint8_t * kpool, int64_t n, int32_t il) const {
        const q4::hparams & hp  = m_.hp();
        const uint64_t      rb  = kraw_row_bytes();
        const int64_t       kp  = (int64_t) hp.kpool;
        const int64_t       np  = n / kp;
        const int64_t       ppp = (int64_t) kl_.page_cells / kp;
        for (int64_t p = 0; p < np; p += ppp) {
            const int64_t k   = std::min<int64_t>(ppp, np - p);
            const size_t  len = (size_t) ((uint64_t) k * rb);
            ops_->copy(L_, page_ptr(seq, p * kp) + kl_.kp_off[(size_t) il], kpool + (size_t) ((uint64_t) p * rb),
                       len);
        }
        const int64_t done = np * kp;
        if (done < n) {
            if (sl_.pool[(size_t) il] == q4_none) {
                throw error("GPU backend: the state block has no room for layer " + std::to_string(il) +
                            "'s unfinished pool");
            }
            // the cells after the last complete pool: their rows are in cell order, and so are the state's rows
            ops_->copy(L_, slot_ptr(seq) + sl_.pool[(size_t) il], kraw + (size_t) ((uint64_t) done * rb),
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
            copy_up(seq, sl_.conv[(size_t) il], v.gdn[k].first, hp.gdn_conv_state_floats() * 4);
            copy_up(seq, sl_.ssm[(size_t) il], v.gdn[k].second, hp.gdn_ssm_state_floats() * 4);
        }
        copy_up(seq, sl_.ple_hist, v.ple, hp.ple_state_floats() * 4);
        copy_up(seq, sl_.last_h, v.last, (uint64_t) hp.hc_dim() * 4);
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
            ops_->copy(L_, kraw_ptr(seq, il), v.trunk.kraw[j], (size_t) ((uint64_t) v.n * rb));
        }
        if (mtp_ && plan_.dev.layers[(size_t) mtp_layers_[0]].qsa) {
            ops_->copy(L_, kraw_ptr(seq, mtp_layers_[0]), v.mtp.kraw[0], (size_t) ((uint64_t) v.n * rb));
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

    // One placement attempt: the memory plan of this device (extra: bytes left free beyond opt_.vram_reserve, 0 for
    // the first), the weights' upload, the expert tiers and every buffer the step reads, into f_.  Throws when the
    // device refuses one of them; unplace() then gives back what the attempt took.
    //
    // weights on device 0 (the token embedding stays on the host: its rows come in the record); the routed experts
    // that do not fit VRAM in RAM or on the drive (q4_dev_tiers.h), the KV pages in RAM from 64K up
    q4_mem_split place(const q4_step_layout & lay, uint64_t kv_bytes, const q4_dev_info & di, uint64_t extra) {
        const q4::hparams & hp = m_.hp();
        const int64_t       k0 = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const uint64_t b_state = sl_.slot_bytes * (uint64_t) n_s_;
        const uint64_t b_ptab  = sizeof(int32_t) * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const int64_t  n_i32   = q4_dev_forward_ints(m_, Tc_, opt_.n_ctx);
        const uint64_t b_i32   = sizeof(int32_t) * (uint64_t) n_i32;
        const uint64_t cpos    = sizeof(int32_t) * 3u * (uint64_t) n_s_ * (uint64_t) opt_.n_ctx;
        const uint64_t b_f32   = sizeof(float) * (uint64_t) (Tc_ * k0);
        const uint64_t b_logit = sizeof(float) * (uint64_t) out_cap_ * hp.n_vocab;
        const std::vector<uint64_t> b_bufs = q4_dev_forward_bufs(m_, Tc_, opt_.n_ctx, mtp_);

        q4w_options wo;
        wo.mtp      = mtp_;
        wo.embd     = 0;
        wo.backend  = di.backend;
        wo.layer_lo = il0_;
        wo.layer_hi = il1_;
        wo.first    = first_;
        wo.last     = last_;
        wo.dev_base = dev_;
        const q4_mem_knobs knobs = q4_mem_knobs_env();
        const q4_mem_split ms    = q4_mem_plan(m_, wo, di, opt_.vram_reserve + extra, opt_.ram_experts,
                                               dev_need(m_, lay.bytes, kv_bytes), knobs, plan_);
        try {
            q4w_upload(*ops_, plan_);
        } catch (const std::exception & e) {
            throw error(std::string("GPU backend: while placing the weights: ") + e.what());
        }
        tiers_.reset(new q4_expert_tiers(*ops_, plan_, Tc_, ms.hot, opt_.lane_threads, UINT64_MAX, dev_));
        tiers_->profile_out = knobs.profile_out;
        // a step that reads its selection back to the host (the routing profile, the experts on the drive)
        f_.host_sel = tiers_->has_drive() || !tiers_->profile_out.empty();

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
            kraw_at       = align_up(kraw_at + (uint64_t) opt_.n_ctx * kraw_row_bytes(), 256);
        }
        if (kraw_at > 0) {
            kraw_slot_   = align_up(kraw_at, 256);
            f_.kraw      = static_cast<uint8_t *>(take(kraw_slot_ * (uint64_t) n_s_, "the indexer keys"));
            f_.kraw_slot = kraw_slot_;
            ops_->fill(L_, f_.kraw, 0, (size_t) (kraw_slot_ * (uint64_t) n_s_));
        }
        f_.kraw_off = kraw_off_;

        f_.ops       = ops_.get();
        f_.fb        = fb_;
        f_.m         = &m_;
        f_.plan      = &plan_;
        f_.lay       = &lay;
        f_.sl        = &sl_;
        f_.kl        = &kl_;
        f_.L         = L_;
        f_.T_cap     = Tc_;
        f_.n_ctx     = (int32_t) opt_.n_ctx;
        f_.max_pages = max_pg_;
        f_.n_slots   = n_s_;
        f_.il0       = il0_;
        f_.il1       = il1_;
        f_.mtp       = mtp_;
        f_.tiers     = tiers_.get();
        f_.rec       = static_cast<uint8_t *>(take(lay.bytes, "the step record"));
        f_.state     = static_cast<uint8_t *>(take(b_state, "the sequences' state"));
        ops_->fill(L_, f_.state, 0, (size_t) b_state);
        if (win_cap_ >= 2) {
            const uint64_t b_win = sl_.slot_bytes * (uint64_t) (win_cap_ - 1);
            f_.win               = static_cast<uint8_t *>(take(b_win, "the verify window snapshots"));
            ops_->fill(L_, f_.win, 0, (size_t) b_win);
        }
        if (kl_.page_bytes > 0) {
            f_.pages = static_cast<uint8_t *>(ms.kv_ram ? tiers_->map_alloc(kv_bytes)
                                                       : take(kv_bytes, "the KV pages"));
        }
        f_.page_tab = static_cast<int32_t *>(take(b_ptab, "the KV page table"));
        upload_pages(true);
        f_.dev_i32       = static_cast<int32_t *>(take(b_i32, "the step's expert columns"));
        f_.cell_pos      = static_cast<int32_t *>(take(cpos, "the sequences' cell positions"));
        ops_->fill(L_, f_.cell_pos, 0, (size_t) cpos);
        f_.dev_f32 = static_cast<float *>(take(b_f32, "the step's routing weights"));
        f_.logits  = static_cast<float *>(take(b_logit, "the logits rows"));
        for (uint64_t n : b_bufs) {
            f_.buf.push_back(static_cast<float *>(take(n * sizeof(float), "the step's scratch")));
        }
        if (mtp_) {
            draft_buf_ = static_cast<uint8_t *>(
                take(128 + 64 * (uint64_t) Q4A_DRAFT_K * sizeof(q4a_top), "the MTP draft pick scratch"));
            if (sl_.pool.size() > hp.n_layer && sl_.pool[hp.n_layer] != q4_none) {
                const uint64_t pb = (uint64_t) hp.kpool * q4_kv_row_bytes(kv_type_, (int32_t) hp.indexer_head_size);
                mtp_pool_save_    = static_cast<uint8_t *>(take(pb, "the MTP pool save"));
            }
        }
        if (f_.fast != 0) {  // the fast GEMV's quantised inputs: prec-2 rows of the widest input, max(T_cap, 8 k0) rows
            fb_->reserve_fast(dev_, fast_scratch_floats(hp, Tc_, k0));
        }
        ops_->sync(L_);
        return ms;
    }

    // Gives back everything a failed place() took: its device allocations, the expert tiers (their RAM chunks, the
    // drive tier's ring, the KV pages in RAM) and the plan's own device memory. The ops object outlives the attempt,
    // so the next one starts from the device as this one found it.
    void unplace() {
        for (void * p : allocs_) {
            try {
                ops_->release(dev_, p, q4_mem::device);
            } catch (...) {
            }
        }
        allocs_.clear();
        alloc_bytes_ = 0;
        f_           = q4_fwd();
        if (tiers_) {
            try {
                tiers_.reset();
            } catch (...) {
            }
        }
        if (plan_.uploaded || !plan_.allocs.empty()) {
            try {
                q4w_release(*ops_, plan_);
            } catch (...) {
            }
        }
        plan_ = q4w_plan();
        kraw_off_.clear();
        kraw_slot_     = 0;
        draft_buf_     = nullptr;
        mtp_pool_save_ = nullptr;
    }

    void * take(uint64_t bytes, const char * what) {
        void * p = nullptr;
        try {
            p = ops_->alloc(dev_, (size_t) std::max<uint64_t>(bytes, 16), q4_mem::device);
        } catch (const std::exception & e) {
            // what the start was doing and what changes the number: the message a user can act on
            throw error(std::string("GPU backend: while placing ") + what + " (" + fmt_mib(bytes) + "): " + e.what() +
                        " - a shorter --max-context, --kv q8 or more --reserve-gb leaves the card the room (the routed "
                        "experts that no longer fit are kept in RAM)");
        }
        allocs_.push_back(p);
        alloc_bytes_ += bytes;
        return p;
    }
    // one trunk step whose record is on the device: eagerly, or, for a short step (decode, drafts + 1) with graphs
    // on, by replaying the graph captured at the first step of the same shape (6.3). What a captured step reads from
    // the host is fixed by T, n_out, the slot (its last_h) and the flags; the rest (n0, the pools, the page table)
    // the kernels read from the device.
    void copy_step_rec(const q4_step & st, const uint8_t * rec) {
        const q4_step_layout & L = builder_->layout();
        if (st.T * 2 >= Tc_) {
            ops_->copy(L_, f_.rec, rec, L.bytes);
            return;
        }
        auto cp = [&](uint32_t off, size_t n) {
            if (n > 0) {
                ops_->copy(L_, static_cast<uint8_t *>(f_.rec) + off, rec + off, n);
            }
        };
        cp(0, q4_step_header_bytes);
        cp(L.off_tok, (size_t) st.T * 4);
        cp(L.off_pin, (size_t) st.T * 16);
        cp(L.off_rope, (size_t) st.T * (size_t) L.dims.n_rot * 4);
        if (st.n_pools > st.pool0) {
            cp(L.off_rope_pool, (size_t) (st.n_pools - st.pool0) * (size_t) L.dims.n_rot * 4);
        }
        if (L.dims.embd) {
            cp(L.off_embd, (size_t) st.T * (size_t) L.dims.n_embd * 4);
        }
        if (L.dims.ple) {
            cp(L.off_ple, (size_t) st.T * (size_t) L.dims.n_embd * 4);
        }
        if (st.n_out > 0) {
            cp(L.off_out, (size_t) st.n_out * 4);
        }
        if (L.dims.mtp) {
            cp(L.off_mtp_h, (size_t) L.dims.hc_dim * 4);
        }
    }

    void run_step(const q4_step & st) {
        // a step that reads its selection back to the host (q4_dev_forward.cpp, moe) cannot be captured
        if (!graphs_ || st.T > 8 || f_.host_sel) {
            q4_dev_forward_step(f_, st);
            return;
        }
        const uint64_t key = (uint64_t) (uint32_t) st.T | (uint64_t) (uint32_t) st.n_out << 8 |
                             (uint64_t) (uint32_t) st.flags << 16 | (uint64_t) (uint32_t) st.slot << 32;
        auto it = graphs_map_.find(key);
        if (it == graphs_map_.end()) {
            ops_->graph_begin(L_);
            try {
                q4_dev_forward_step(f_, st);
            } catch (...) {
                try {
                    ops_->graph_free(ops_->graph_end(L_));
                } catch (...) {
                }
                throw;
            }
            it = graphs_map_.emplace(key, ops_->graph_end(L_)).first;
        }
        ops_->graph_launch(L_, it->second);
    }

    void run_mtp_step(const q4_step & st, int parity) {
        float * h[2] = {q4_dev_mtp_h(f_, 0), q4_dev_mtp_h(f_, 1)};
        if (!graphs_ || f_.host_sel) {
            q4_dev_mtp_step(f_, st, h[parity], h[parity ^ 1]);
            return;
        }
        const uint64_t key = (uint64_t) (uint32_t) st.slot | ((uint64_t) (uint32_t) parity << 32) |
                             ((uint64_t) (uint32_t) st.flags << 40);
        auto it = mtp_graphs_.find(key);
        if (it == mtp_graphs_.end()) {
            ops_->graph_begin(L_);
            try {
                q4_dev_mtp_step(f_, st, h[parity], h[parity ^ 1]);
            } catch (...) {
                try {
                    ops_->graph_free(ops_->graph_end(L_));
                } catch (...) {
                }
                throw;
            }
            it = mtp_graphs_.emplace(key, ops_->graph_end(L_)).first;
        }
        ops_->graph_launch(L_, it->second);
    }

    void drop_graphs() noexcept {
        for (const auto & g : graphs_map_) {
            try {
                ops_->graph_free(g.second);
            } catch (...) {
            }
        }
        graphs_map_.clear();
        for (const auto & g : mtp_graphs_) {
            try {
                ops_->graph_free(g.second);
            } catch (...) {
            }
        }
        mtp_graphs_.clear();
    }

    static uint8_t * align16(uint8_t * p) { return (uint8_t *) (((uintptr_t) p + 15) & ~(uintptr_t) 15); }
    uint8_t *        slot_ptr(int32_t s) const { return f_.state + (uint64_t) s * sl_.slot_bytes; }
    uint8_t *        kraw_ptr(int32_t s, int32_t il) const {
        return f_.kraw + (uint64_t) s * kraw_slot_ + kraw_off_[(size_t) il];
    }

    void check_seq(int32_t seq) const {
        if (seq < 0 || seq >= n_s_ || !seqs_[(size_t) seq].used) {
            throw error("GPU backend: unknown sequence " + std::to_string(seq));
        }
    }

    void clear(int32_t s) {
        if (win_seq_ == s) {
            win_seq_ = -1;
        }
        seqs_[(size_t) s].cells.clear();
        pages_->truncate(s, 0);
        upload_pages(false);
        ops_->fill(L_, slot_ptr(s), 0, (size_t) sl_.slot_bytes);
        if (!taps_.empty()) {
            taps_[(size_t) s].clear();
        }
    }

    void upload_step_record(const q4_step & st, const uint8_t * rec) {
        const q4_step_layout & lay = builder_->layout();
        if (st.T <= 0 || st.T * 2 >= lay.dims.T_cap) {
            ops_->copy(L_, f_.rec, rec, lay.bytes);
            return;
        }
        ops_->copy(L_, f_.rec, rec, q4_step_header_bytes);
        ops_->copy(L_, f_.rec + st.off_tok, rec + st.off_tok, (size_t) st.T * sizeof(int32_t));
        ops_->copy(L_, f_.rec + st.off_pin, rec + st.off_pin, (size_t) st.T * 4 * sizeof(int32_t));
        if (lay.dims.n_rot > 0) {
            ops_->copy(L_, f_.rec + st.off_rope, rec + st.off_rope,
                       (size_t) st.T * (size_t) lay.dims.n_rot * sizeof(float));
            if (st.n_pools > st.pool0) {
                ops_->copy(L_, f_.rec + st.off_rope_pool, rec + st.off_rope_pool,
                           (size_t) (st.n_pools - st.pool0) * (size_t) lay.dims.n_rot * sizeof(float));
            }
        }
        if (lay.dims.embd && (st.flags & (q4_step_embd | q4_step_tok_rows)) != 0) {
            ops_->copy(L_, f_.rec + st.off_embd, rec + st.off_embd,
                       (size_t) st.T * (size_t) lay.dims.n_embd * sizeof(float));
        }
        if (lay.dims.ple) {
            ops_->copy(L_, f_.rec + st.off_ple, rec + st.off_ple,
                       (size_t) st.T * (size_t) lay.dims.n_embd * sizeof(float));
        }
        if (st.n_out > 0) {
            ops_->copy(L_, f_.rec + st.off_out, rec + st.off_out, (size_t) st.n_out * sizeof(int32_t));
        }
        if (lay.dims.mtp && (st.flags & q4_step_mtp) != 0) {
            ops_->copy(L_, f_.rec + st.off_mtp_h, rec + st.off_mtp_h, (size_t) lay.dims.hc_dim * sizeof(float));
        }
    }

    void upload_pages(bool force) {
        if (!force && pages_->version() == pages_ver_) {
            return;
        }
        const std::vector<int32_t> & t = pages_->table();
        ops_->copy(L_, const_cast<int32_t *>(f_.page_tab), t.data(), t.size() * sizeof(int32_t));
        pages_ver_ = pages_->version();
    }

    const q4::model &                m_;
    q4::gpu_backend_options          opt_;
    std::shared_ptr<q4_dev_ops>      ops_;
    q4_dev_fb *                      fb_ = nullptr;
    q4_launch                        L_;
    int                              dev_ = 0;            // the absolute device this stage runs on
    int                              il0_ = 0, il1_ = 0;  // its trunk layers
    bool                             first_ = true, last_ = true;
    int32_t                          Tc_ = 1, n_s_ = 1, max_pg_ = 1, out_cap_ = 1, win_cap_ = 0;
    int32_t                          win_seq_  = -1;
    int64_t                          win_len0_ = 0, win_len1_ = 0;
    uint32_t                         kv_type_ = q4::T_F16;
    bool                             mtp_     = false;
    bool                             win_rows_ = false;  // q4_step_win_rows on a verify window
    bool                             graphs_  = false;  // decode steps as captured graphs (run_step)
    std::map<uint64_t, int>          graphs_map_;        // step shape -> graph handle
    std::map<uint64_t, int>          mtp_graphs_;        // (slot, parity, flags) -> MTP graph handle
    uint8_t *                        draft_buf_     = nullptr;
    uint8_t *                        mtp_pool_save_ = nullptr;
    q4w_plan                         plan_;
    std::unique_ptr<q4_expert_tiers> tiers_;
    q4_state_layout                  sl_;
    q4_kv_layout                     kl_;
    std::unique_ptr<q4_kv_pages>     pages_;
    uint64_t                         pages_ver_ = ~(uint64_t) 0;
    std::unique_ptr<q4_step_builder> builder_;
    std::vector<uint8_t>             rec_h_;
    uint8_t *                        rec_pin_ = nullptr;
    q4_fwd                           f_;
    std::vector<void *>              allocs_;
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

// ---------------------------------------------------------------------------------------------------------------
// The layer split: the per-stage backends above as one backend (the maintainer's per-stage sessions). Stage i runs
// its trunk layers on its own device; the stage's B_RES buffer holds the step's residual, which the next stage reads
// through a device-to-device copy between the stages' steps. Logits (and the MTP block, drafts) only from the last.

namespace {

void chain_put_u64(std::vector<uint8_t> & out, uint64_t v) {
    uint8_t b[8];
    std::memcpy(b, &v, 8);
    out.insert(out.end(), b, b + 8);
}

bool chain_take_u64(const uint8_t *& p, size_t & left, uint64_t & v) {
    if (left < 8) {
        return false;
    }
    std::memcpy(&v, p, 8);
    p += 8;
    left -= 8;
    return true;
}

}  // namespace

class stage_chain final : public q4::backend {
  public:
    struct chain_rp {
        int64_t                        pos   = 0;
        uint64_t                       bytes = 0;
        std::vector<q4::restore_point> parts;
    };

    stage_chain(const q4::model & m, const q4::gpu_backend_options & opt, std::shared_ptr<q4_dev_ops> ops,
                std::vector<std::unique_ptr<dev_backend>> stages, std::vector<std::pair<int, int>> bounds) :
        m_(m), opt_(opt), ops_(std::move(ops)), stages_(std::move(stages)), bounds_(std::move(bounds)) {
        const q4::backend_info & i0 = stages_[0]->info();
        info_.name       = i0.name;
        info_.n_vocab    = i0.n_vocab;
        info_.n_embd     = i0.n_embd;
        info_.n_ctx      = i0.n_ctx;
        info_.n_seq_max  = i0.n_seq_max;
        info_.n_threads  = i0.n_threads;
        info_.kv_type    = i0.kv_type;
        info_.embd_input    = false;
        info_.mtp           = stages_.back()->info().mtp;
        info_.verify_window = i0.verify_window;
        uint64_t wv = 0;
        for (const std::unique_ptr<dev_backend> & s : stages_) {
            info_.verify_window = std::min(info_.verify_window, s->info().verify_window);
            info_.experts_total += s->info().experts_total;
            info_.experts_vram += s->info().experts_vram;
            info_.experts_ram += s->info().experts_ram;
            wv += s->weights_vram();
        }
        std::string d = "layer split over " + std::to_string(stages_.size()) + " devices";
        for (size_t i = 0; i < stages_.size(); ++i) {
            const q4_dev_info di = ops_->info(stages_[i]->device());
            d += "; " + di.name + " (" + di.arch + ") layers " + std::to_string(bounds_[i].first) + "-" +
                 std::to_string(bounds_[i].second - 1);
            if (i + 1 == stages_.size()) {
                d += " + head";
            }
        }
        d += ", " + info_.kv_type + " KV, weights " + fmt_mib(wv) + " in VRAM, step 1 kernels";
        if (info_.mtp) {
            d += ", MTP block";
        }
        info_.description = d;
    }

    const q4::backend_info & info() const override { return info_; }

    q4::backend_memory memory() const override {
        q4::backend_memory b;
        for (const std::unique_ptr<dev_backend> & s : stages_) {
            const q4::backend_memory x = s->memory();
            b.weights += x.weights;
            b.state_per_seq += x.state_per_seq;
            b.kv_per_input += x.kv_per_input;
            b.sequences += x.sequences;
            b.restore_points += x.restore_points;
            b.vram_used += x.vram_used;
            b.ram_used += x.ram_used;
        }
        return b;
    }

    q4::backend_counters counters() const override {
        q4::backend_counters c = stages_[0]->counters();  // the logical inputs (each stage runs the same ones)
        c.expert_hits          = 0;
        c.expert_lookups       = 0;
        for (const std::unique_ptr<dev_backend> & s : stages_) {
            const q4::backend_counters x = s->counters();
            c.expert_hits += x.expert_hits;
            c.expert_lookups += x.expert_lookups;
        }
        return c;
    }

    int32_t seq_new() override {
        std::vector<int32_t> got;
        try {
            for (const std::unique_ptr<dev_backend> & s : stages_) {
                got.push_back(s->seq_new());
            }
        } catch (...) {
            for (size_t i = 0; i < got.size(); ++i) {
                try {
                    stages_[i]->seq_free(got[i]);
                } catch (...) {
                }
            }
            throw;
        }
        for (size_t i = 1; i < got.size(); ++i) {
            if (got[i] != got[0]) {
                for (size_t k = 0; k < got.size(); ++k) {
                    try {
                        stages_[k]->seq_free(got[k]);
                    } catch (...) {
                    }
                }
                throw error("layer split: the stages handed out different sequence ids");
            }
        }
        return got[0];
    }

    void seq_free(int32_t seq) override {
        for (const std::unique_ptr<dev_backend> & s : stages_) {
            s->seq_free(seq);
        }
    }
    void seq_clear(int32_t seq) override {
        for (const std::unique_ptr<dev_backend> & s : stages_) {
            s->seq_clear(seq);
        }
    }
    void seq_copy(int32_t src, int32_t dst) override {
        for (const std::unique_ptr<dev_backend> & s : stages_) {
            s->seq_copy(src, dst);
        }
    }
    int64_t seq_len(int32_t seq) const override { return stages_[0]->seq_len(seq); }

    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        const int64_t len0 = stages_[0]->seq_len(seq);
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
        q4::append_result res;
        if (in.n == 0) {
            if (opt.logits_out) {
                opt.logits_out->clear();
            }
            return res;
        }
        int64_t cap = std::min<int64_t>(std::min<uint32_t>(opt_.n_ubatch, 4096), INT64_MAX);
        if (opt.chunk > 0) {
            cap = std::min<int64_t>(cap, opt.chunk);
        }
        cap = std::max<int64_t>(cap, 1);
        const int64_t D = m_.hp().hc_dim();
        std::vector<float> rows, lastrow;
        size_t             snap_i = 0;
        int64_t            done   = 0;
        try {
            while (done < in.n) {
                int64_t T = std::min<int64_t>(cap, in.n - done);
                bool    snap_here = false;
                if (snap_i < opt.snap_at.size()) {
                    const int64_t s = opt.snap_at[snap_i];
                    if (s < len0 + done + T) {
                        T = s - (len0 + done);  // end this chunk at the point
                    }
                    snap_here = s == len0 + done + T;
                }
                const bool final_chunk = done + T == in.n;
                q4::seq_input one;
                one.n      = T;
                one.tokens = in.tokens + done;
                std::vector<q4::append_result> rs(stages_.size());
                for (size_t i = 0; i < stages_.size(); ++i) {
                    q4::append_options ao;
                    ao.chunk         = T;
                    ao.logits        = q4::logits_mode::none;  // only the last stage computes logits (its head)
                    ao.verify_window = opt.verify_window;
                    if (snap_here) {
                        ao.snap_at.push_back(len0 + done + T);
                    }
                    std::vector<float> tmp;
                    const bool         is_last = i + 1 == stages_.size();
                    if (is_last && opt.logits != q4::logits_mode::none &&
                        (final_chunk || opt.logits == q4::logits_mode::all)) {
                        ao.logits     = opt.logits;
                        ao.logits_out = &tmp;
                    }
                    rs[i] = stages_[i]->append_stage(seq, one, ao, i > 0);
                    if (rs[i].n_done != T) {
                        throw error("layer split: stage " + std::to_string(i) + " appended " +
                                    std::to_string(rs[i].n_done) + " of " + std::to_string(T) + " inputs");
                    }
                    if (is_last && !tmp.empty()) {
                        if (opt.logits == q4::logits_mode::all) {
                            rows.insert(rows.end(), tmp.begin(), tmp.end());
                        } else {
                            lastrow = std::move(tmp);
                        }
                    }
                    if (!is_last) {  // the residual this stage produced is the next stage's input
                        float * src = stages_[i]->residual_rows();
                        float * dst = stages_[i + 1]->residual_rows();
                        if (src == nullptr || dst == nullptr) {
                            throw error("layer split: a stage has no residual buffer");
                        }
                        ops_->copy_peer(stages_[i + 1]->device(), dst, stages_[i]->device(), src,
                                        (size_t) (T * D) * sizeof(float));
                    }
                }
                if (snap_here) {
                    chain_rp e;
                    e.pos = len0 + done + T;
                    for (size_t i = 0; i < stages_.size(); ++i) {
                        if (rs[i].snaps.size() != 1) {
                            throw error("layer split: stage " + std::to_string(i) + " took no restore point at " +
                                        std::to_string(e.pos));
                        }
                        e.bytes += rs[i].snaps[0].bytes;
                        e.parts.push_back(rs[i].snaps[0]);
                    }
                    const int32_t id = next_rp_++;
                    rps_.emplace(id, std::move(e));
                    res.snaps.push_back({id, len0 + done + T, rps_[id].bytes});
                    ++snap_i;
                }
                done += T;
                res.n_done = done;
                if (opt.progress && !opt.progress(done, in.n) && done < in.n) {
                    break;
                }
            }
        } catch (...) {
            for (const q4::restore_point & r : res.snaps) {
                rp_free(r.id);
            }
            throw;
        }
        if (res.n_done == in.n && opt.logits_out != nullptr) {
            if (opt.logits == q4::logits_mode::none) {
                opt.logits_out->clear();
            } else if (opt.logits == q4::logits_mode::all) {
                *opt.logits_out = std::move(rows);
            } else {
                *opt.logits_out = std::move(lastrow);
            }
        }
        return res;
    }

    q4::restore_point rp_take(int32_t seq) override {
        chain_rp e;
        try {
            for (const std::unique_ptr<dev_backend> & s : stages_) {
                const q4::restore_point p = s->rp_take(seq);
                e.pos                     = p.pos;
                e.bytes += p.bytes;
                e.parts.push_back(p);
            }
        } catch (...) {
            for (size_t i = 0; i < e.parts.size(); ++i) {
                try {
                    stages_[i]->rp_free(e.parts[i].id);
                } catch (...) {
                }
            }
            throw;
        }
        const int32_t id = next_rp_++;
        rps_.emplace(id, std::move(e));
        return q4::restore_point{id, rps_[id].pos, rps_[id].bytes};
    }

    void rp_free(int32_t rp) override {
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            return;
        }
        for (size_t i = 0; i < it->second.parts.size(); ++i) {
            stages_[i]->rp_free(it->second.parts[i].id);
        }
        rps_.erase(it);
    }

    void seq_restore(int32_t seq, int32_t rp) override {
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error("seq_restore: unknown restore point " + std::to_string(rp));
        }
        if (it->second.parts.size() != stages_.size()) {
            throw error("seq_restore: the restore point has " + std::to_string(it->second.parts.size()) +
                        " parts, the backend " + std::to_string(stages_.size()) + " stages");
        }
        for (size_t i = 0; i < stages_.size(); ++i) {
            stages_[i]->seq_restore(seq, it->second.parts[i].id);
        }
    }

    void window_keep(int32_t seq, int64_t len) override {
        for (const std::unique_ptr<dev_backend> & s : stages_) {
            s->window_keep(seq, len);
        }
    }

    uint64_t rp_bytes_at(int64_t pos) const override {
        uint64_t n = 0;
        for (const std::unique_ptr<dev_backend> & s : stages_) {
            n += s->rp_bytes_at(pos);
        }
        return n;
    }

    bool state_io() const override { return true; }

    void seq_write(int32_t seq, std::vector<uint8_t> & out) const override {
        for (const std::unique_ptr<dev_backend> & s : stages_) {
            std::vector<uint8_t> tmp;
            s->seq_write(seq, tmp);
            chain_put_u64(out, (uint64_t) tmp.size());
            out.insert(out.end(), tmp.begin(), tmp.end());
        }
    }

    void seq_read(int32_t seq, const uint8_t * data, size_t n) override {
        const auto frames = split_frames(data, n, "sequence state");
        for (size_t i = 0; i < stages_.size(); ++i) {
            stages_[i]->seq_read(seq, frames[i].first, frames[i].second);
        }
    }

    void rp_write(int32_t rp, std::vector<uint8_t> & out) const override {
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error("no restore point " + std::to_string(rp));
        }
        if (it->second.parts.size() != stages_.size()) {
            throw error("rp_write: the restore point has " + std::to_string(it->second.parts.size()) +
                        " parts, the backend " + std::to_string(stages_.size()) + " stages");
        }
        for (size_t i = 0; i < stages_.size(); ++i) {
            std::vector<uint8_t> tmp;
            stages_[i]->rp_write(it->second.parts[i].id, tmp);
            chain_put_u64(out, (uint64_t) tmp.size());
            out.insert(out.end(), tmp.begin(), tmp.end());
        }
    }

    q4::restore_point rp_read(const uint8_t * data, size_t n) override {
        const auto frames = split_frames(data, n, "restore point");
        chain_rp   e;
        try {
            for (size_t i = 0; i < stages_.size(); ++i) {
                const q4::restore_point p = stages_[i]->rp_read(frames[i].first, frames[i].second);
                e.pos                     = p.pos;
                e.bytes += p.bytes;
                e.parts.push_back(p);
            }
        } catch (...) {
            for (size_t i = 0; i < e.parts.size(); ++i) {
                try {
                    stages_[i]->rp_free(e.parts[i].id);
                } catch (...) {
                }
            }
            throw;
        }
        const int32_t id = next_rp_++;
        rps_.emplace(id, std::move(e));
        return q4::restore_point{id, rps_[id].pos, rps_[id].bytes};
    }

    int32_t draft(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) override {
        std::vector<float> p;
        return stages_.back()->draft_p(seq, last, n_max, p_min, out, p);
    }

    int32_t draft_p(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                    std::vector<float> & p_out) override {
        return stages_.back()->draft_p(seq, last, n_max, p_min, out, p_out);
    }

    bool tap_layers(const std::vector<int32_t> & layers) override {
        for (int32_t il : layers) {
            if (il < 0 || (uint32_t) il >= (uint32_t) m_.hp().n_layer) {
                throw error("tap_layers: layer " + std::to_string(il) + " is not a trunk layer");
            }
        }
        tap_layers_ = layers;
        for (size_t i = 0; i < stages_.size(); ++i) {
            std::vector<int32_t> sub;
            for (int32_t il : layers) {
                if (il >= bounds_[i].first && il < bounds_[i].second) {
                    sub.push_back(il);
                }
            }
            stages_[i]->tap_layers(sub);
        }
        return true;
    }

    bool tap_read(int32_t seq, std::vector<float> & out) override {
        out.clear();
        if (tap_layers_.empty()) {
            return false;
        }
        for (const std::unique_ptr<dev_backend> & s : stages_) {
            std::vector<float> tmp;
            s->tap_read(seq, tmp);
            out.insert(out.end(), tmp.begin(), tmp.end());
        }
        return true;
    }

  private:
    // [u64 length][bytes] per stage
    std::vector<std::pair<const uint8_t *, size_t>> split_frames(const uint8_t * data, size_t n,
                                                                const char * what) const {
        if (data == nullptr && n > 0) {
            throw error(std::string(what) + ": no data");
        }
        std::vector<std::pair<const uint8_t *, size_t>> frames;
        const uint8_t *                                 p    = data;
        size_t                                          left = n;
        for (size_t i = 0; i < stages_.size(); ++i) {
            uint64_t len = 0;
            if (!chain_take_u64(p, left, len) || len > left) {
                throw error(std::string(what) + ": stage " + std::to_string(i) + "'s part is truncated");
            }
            frames.emplace_back(p, (size_t) len);
            p += len;
            left -= (size_t) len;
        }
        if (left != 0) {
            throw error(std::string(what) + ": trailing bytes");
        }
        return frames;
    }

    const q4::model &                            m_;
    q4::gpu_backend_options                      opt_;
    std::shared_ptr<q4_dev_ops>                  ops_;
    std::vector<std::unique_ptr<dev_backend>>    stages_;
    std::vector<std::pair<int, int>>             bounds_;
    std::map<int32_t, chain_rp>                  rps_;
    int32_t                                      next_rp_ = 0;
    std::vector<int32_t>                         tap_layers_;
    q4::backend_info                             info_;
};

}  // namespace

namespace q4 {

std::unique_ptr<backend> make_dev_backend(const model & m, const gpu_backend_options & opt,
                                          std::unique_ptr<q4_dev_ops> ops) {
    std::shared_ptr<q4_dev_ops> shared(std::move(ops));
    const int                   n_layer = (int) m.hp().n_layer;
    std::vector<int>            split   = opt.layer_split;
    if (split.empty() && opt.layer_split_auto && shared != nullptr && shared->n_devices() > 1) {
        const int n_dev = shared->n_devices();
        if (n_layer >= 2 + (n_dev - 1)) {
            std::vector<double> w((size_t) n_dev, 1.0);
            double              wsum = 0.0;
            for (int d = 0; d < n_dev; ++d) {
                const q4_dev_info di     = shared->info(d);
                const uint64_t    avail  = di.mem_free > 0 ? di.mem_free : di.mem_total;
                const uint64_t    usable = avail > opt.vram_reserve ? avail - opt.vram_reserve : avail;
                w[(size_t) d]            = usable > 0 ? (double) usable : 1.0;
                wsum += w[(size_t) d];
            }
            // Stage 0 needs at least 2 layers (layer 1 is PLE); every later stage needs at least 1.
            std::vector<int> counts((size_t) n_dev, 1);
            counts[0] = 2;
            int rem   = n_layer - (2 + (n_dev - 1));
            std::vector<double> frac((size_t) n_dev, 0.0);
            int                 given = 0;
            for (int d = 0; d < n_dev; ++d) {
                const double ideal = wsum > 0.0 ? (double) rem * (w[(size_t) d] / wsum) : (double) rem / (double) n_dev;
                const int    add   = (int) std::floor(ideal);
                counts[(size_t) d] += add;
                frac[(size_t) d] = ideal - (double) add;
                given += add;
            }
            while (given < rem) {
                int best = 0;
                for (int d = 1; d < n_dev; ++d) {
                    if (frac[(size_t) d] > frac[(size_t) best]) {
                        best = d;
                    }
                }
                counts[(size_t) best] += 1;
                frac[(size_t) best] = -1.0;
                ++given;
            }
            int acc = 0;
            for (int d = 0; d + 1 < n_dev; ++d) {
                acc += counts[(size_t) d];
                split.push_back(acc);
            }
        }
    }
    if (split.empty()) {
        dev_backend::stage_spec sp;
        sp.dev   = 0;
        sp.il0   = 0;
        sp.il1   = n_layer;
        sp.first = true;
        sp.last  = true;
        return std::unique_ptr<backend>(new dev_backend(m, opt, shared, sp));
    }
    int prev = 0;
    for (size_t i = 0; i < split.size(); ++i) {
        const int k = split[i];
        if (k < 2) {
            throw error("layer split: split point " + std::to_string(k) +
                        " is not at least 2 (layer 1 is the PLE layer)");
        }
        if (k <= prev) {
            throw error("layer split: the split points must ascend (point " + std::to_string(i + 1) + " is " +
                        std::to_string(k) + ", the one before " + std::to_string(prev) + ")");
        }
        if (k >= n_layer) {
            throw error("layer split: split point " + std::to_string(k) + " is not below the model's " +
                        std::to_string(n_layer) + " trunk layers");
        }
        prev = k;
    }
    const int n_stage = (int) split.size() + 1;
    if (shared == nullptr || shared->n_devices() < n_stage) {
        throw error("layer split: " + std::to_string(n_stage) + " stages, but the GPU backend opened " +
                    std::to_string(shared == nullptr ? 0 : shared->n_devices()) + " device(s) (--gpus)");
    }
    std::vector<std::unique_ptr<dev_backend>> stages;
    std::vector<std::pair<int, int>>          bounds;
    int                                       lo = 0;
    for (int i = 0; i < n_stage; ++i) {
        const int hi = i < (int) split.size() ? split[(size_t) i] : n_layer;
        dev_backend::stage_spec sp;
        sp.dev   = i;
        sp.il0   = lo;
        sp.il1   = hi;
        sp.first = i == 0;
        sp.last  = i == n_stage - 1;
        bounds.emplace_back(lo, hi);
        stages.emplace_back(new dev_backend(m, opt, shared, sp));
        lo = hi;
    }
    return std::unique_ptr<backend>(new stage_chain(m, opt, shared, std::move(stages), std::move(bounds)));
}

}  // namespace q4
