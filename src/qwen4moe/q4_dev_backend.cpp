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
//
// STEERING: the refusal direction (--ablate; q4_backend.h steer_kind::ablation) on the device: set_steer uploads the
// table's rows, an append with append_options::ablate projects them out of the trunk's two writes of every layer
// (q4_dev_forward.h q4_fwd::ablate, q4_dev_ops::steer). A captured decode graph is keyed on the setting, and a new or
// cleared table drops every graph (they hold its rows and scales as launch arguments). Control vectors are not built
// here (steering(control_vector) is false: the engine refuses one before it starts).

#include "gpu/q4a_gdn.h"
#include "gpu/q4a_hc.h"
#include "gpu/q4a_head.h"
#include "gpu/q4a_moe_exl3.h"
#include "q4_ablate_capture.h"
#include "q4_dev_forward.h"
#include "q4_dev_tiers.h"
#include "q4_dev_tp.h"
#include "q4_exl3.h"
#include "q4_model.h"
#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#if defined(_MSC_VER)
#    include <intrin.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif
#if defined(__linux__)
#    include <pthread.h>
#    include <sched.h>
#endif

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
        // the fast GEMV per weight class (q4fast_*, q4_dev_forward.h): the default set is the classes that pass the
        // end-to-end check against the CPU reference; MAYA_Q4_GPU_FAST=<mask> picks another set (0: none);
        // --repeatable: none
        uint32_t fast = q4_fast_default;
        if (const char * e = std::getenv("MAYA_Q4_GPU_FAST")) {
            fast = (uint32_t) std::strtoul(e, nullptr, 0);
        }
        fast_mask_ = opt.repeatable ? 0u : fast;
        f_.fast    = fast_mask_;
        // the batched prompt steps (4.7): the option, or MAYA_Q4_GPU_PREFILL over it (-1: with the fast paths)
        prefill_mode_ = opt.prefill;
        if (const char * e = std::getenv("MAYA_Q4_GPU_PREFILL")) {
            prefill_mode_ = std::atoi(e);
        }
        f_.prefill = prefill_mode_;
        // decode steps as captured graphs (design 6.3) where the device runs them and the vendor gains from them: not
        // on HIP RDNA (gfx10xx-gfx12xx); MAYA_Q4_GPU_GRAPHS=0/1 overrides
        graphs_   = di.graphs && !(di.backend == "hip" && di.arch.rfind("gfx1", 0) == 0);
        win_rows_ = di.backend == "cuda" && di.arch == "sm_86";
        if (const char * e = std::getenv("MAYA_Q4_GPU_GRAPHS")) {
            graphs_ = di.graphs && std::atoi(e) != 0;
        }
        fb_->set_fast(false);
        fb_->set_prefill_fast(!opt.repeatable && std::getenv("MAYA_Q4_NO_TC_PREFILL") == nullptr);
        L_   = q4_launch{0, q4_queue_compute};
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

        // the MTP block (6.4): the block of the model file only (a separate MTP file drafts with its own embedding
        // and output, which the plan does not hold yet)
        mtp_ = opt.mtp;
        if (mtp_ && !m.has_mtp()) {
            throw error("GPU backend: MTP was requested, but " + m.mtp_note());
        }
        if (mtp_ && (m.w().mtp_tok_embd != m.w().tok_embd || m.w().mtp_output != m.w().output)) {
            throw error("GPU backend: an MTP block from a separate file is not built yet (its own embedding and output)");
        }

        // Tensor Parallel (--tp N): shard trunk GDN/Attention heads + round-robin routed experts + layer-alternating
        // shared experts across devices 0 .. tp_n - 1; head/output/MTP live unsharded on rank 0.
        tp_n_ = std::max(1, opt.tp);
        const bool want_hc_fuse = !opt.repeatable && ops_->hc_fused_built() && std::getenv("MAYA_Q4_NO_HC_FUSE") == nullptr;
        if (tp_n_ > 1) {
            tp_plan_ = q4_tp_build(*ops_, m, tp_n_, mtp_, want_hc_fuse);
        }
        const q4::hparams & rhp = tp_n_ > 1 ? tp_plan_.rank_hp : hp;

        // state slots, KV pages, the record, the scratch: planned first, the weights get the memory they leave
        sl_       = q4_plan_state(rhp, 0, (int32_t) hp.n_layer, true, mtp_, kv_type_);
        kl_       = q4_plan_kv(rhp, 0, (int32_t) hp.n_layer, mtp_, kv_type_);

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
        q4_mem_knobs knobs = q4_mem_knobs_env();
        if (!opt.profile.empty()) {
            std::error_code ec;
            if (knobs.profile.empty() && std::filesystem::exists(std::filesystem::u8path(opt.profile), ec)) {
                knobs.profile = opt.profile;
            }
            if (knobs.profile_out.empty()) {
                knobs.profile_out = opt.profile;
            }
        }
        // Sliding-window KV streaming (--kv-streaming on|auto, --kv-resident N): keep the newest kv_resident positions
        // per sequence in VRAM pages [0..kv_vram_pg_) and older pages in pinned zero-copy host RAM [kv_vram_pg_..).
        // On a single GPU where model weights spill experts to RAM, auto mode at >= 8K context keeps 4K KV in VRAM and
        // streams older pages from pinned RAM so hundreds of extra expert slots fit in VRAM.
        bool single_spill = false;
        if (tp_n_ <= 1 && ops_->n_devices() == 1 && opt.kv_streaming == "auto" && opt.kv_resident == 0 &&
            opt.n_ctx >= 8192) {
            q4w_options wo_est;
            wo_est.pack_hc_i8 = want_hc_fuse && std::getenv("MAYA_Q4_NO_HC_I8") == nullptr;
            wo_est.mtp     = mtp_;
            wo_est.embd    = 0;
            wo_est.backend = di.backend;
            const q4w_plan p_est  = q4w_make_plan(m, wo_est);
            const uint64_t w_est  = p_est.dev_bytes.empty() ? 0 : p_est.dev_bytes[0];
            const uint64_t kv_est = kl_.page_bytes * (uint64_t) n_s_ * (uint64_t) max_pg_;
            const uint64_t free_b = di.mem_free > opt.vram_reserve ? di.mem_free - opt.vram_reserve : 0;
            single_spill          = w_est + kv_est > free_b;
        }
        int32_t kv_res_pg = max_pg_;
        if (kl_.page_bytes > 0 && max_pg_ > 1 && knobs.kv_ram != 1 && opt.kv_streaming != "off") {
            const bool explicit_on =
                opt.kv_streaming == "on" || (opt.kv_streaming == "auto" && opt.kv_resident > 0 && opt.kv_resident < opt.n_ctx);
            const bool auto_long = opt.kv_streaming == "auto" && opt.kv_resident == 0 && (opt.n_ctx >= 65536 || single_spill);
            if (explicit_on || auto_long) {
                const int64_t res_pos = opt.kv_resident > 0
                                            ? opt.kv_resident
                                            : std::min<int64_t>(single_spill ? 8192 : 32768, opt.n_ctx);
                const int32_t rp      = (int32_t) std::clamp<int64_t>((res_pos + kl_.page_cells - 1) / kl_.page_cells, 1, max_pg_);
                if (rp < max_pg_) {
                    kv_stream_       = true;
                    kv_res_pg        = rp;
                    kv_vram_pg_      = n_s_ * rp;
                    kv_ram_pg_       = n_s_ * (max_pg_ - rp);
                    kv_resident_pos_ = (int64_t) rp * (int64_t) kl_.page_cells;
                }
            }
        }
        pages_.reset(kv_stream_
                         ? new q4_kv_pages(n_s_ * max_pg_, kl_.page_cells, n_s_, max_pg_, kv_vram_pg_, kv_res_pg)
                         : new q4_kv_pages(n_s_ * max_pg_, kl_.page_cells, n_s_, max_pg_));
        const int nth_pool = opt.lane_threads > 0 ? opt.lane_threads
                                                  : std::min(44, std::max(1, q4::physical_core_count()));
        if (nth_pool > 1) {
            cpu_pool_.reset(new q4::thread_pool(nth_pool));
        }
        q4_step_options so;
        so.tok_rows  = true;
        so.zero_tail = false;
        so.n_slots  = n_s_;
        so.pool     = cpu_pool_.get();
        builder_.reset(new q4_step_builder(m, Tc_, false, so, nullptr));
        const q4_step_layout & lay = builder_->layout();
        const int64_t  k0      = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const int64_t  np      = hp.kpool > 0 ? opt.n_ctx / hp.kpool + 1 : 0;
        const int64_t  n_i32   = std::max<int64_t>(q4_dev_forward_ints(m, Tc_, opt.n_ctx), Tc_ * (k0 + np));
        out_cap_               = std::min<int32_t>(16, Tc_);
        const uint64_t b_state = sl_.slot_bytes * (uint64_t) n_s_;
        const uint64_t b_pages = kl_.page_bytes * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const uint64_t b_ptab  = sizeof(int32_t) * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const uint64_t b_i32   = sizeof(int32_t) * (uint64_t) n_i32;
        const uint64_t b_f32   = sizeof(float) * (uint64_t) (Tc_ * k0);
        const int64_t  v_shard = (tp_n_ > 1 && tp_plan_.tp_head) ? (int64_t) (hp.n_vocab / (uint32_t) tp_n_)
                                                                 : (int64_t) hp.n_vocab;
        const uint64_t b_logit = sizeof(float) * (uint64_t) out_cap_ * (uint64_t) v_shard;
        rec_h_bytes_ = lay.bytes + 16;
        const uint64_t kv_vram_bytes = kv_stream_ ? kl_.page_bytes * (uint64_t) kv_vram_pg_ : b_pages;
        const uint64_t kv_ram_bytes  = kv_stream_ ? kl_.page_bytes * (uint64_t) kv_ram_pg_ : 0;
        const uint64_t kv_bytes      = kv_vram_bytes;

        {
            auto is_gguf_q = [](const q4::gguf_tensor * t) {
                return t != nullptr && t->type != q4::T_F32 && t->type != q4::T_F16 && t->type != q4::T_BF16 &&
                       !q4::is_exl3_type(t->type);
            };
            const auto & W = m.w();
            has_gguf_quant_ = is_gguf_q(W.output) || is_gguf_q(W.mtp_output);
            for (const auto & L : W.layers) {
                if (has_gguf_quant_) {
                    break;
                }
                has_gguf_quant_ = is_gguf_q(L.wq) || is_gguf_q(L.wk) || is_gguf_q(L.wv) || is_gguf_q(L.wqkv) ||
                                  is_gguf_q(L.wo) || is_gguf_q(L.wqkv_gate) || is_gguf_q(L.wqkv_lin) ||
                                  is_gguf_q(L.wgate_lin) || is_gguf_q(L.ssm_out) || is_gguf_q(L.ssm_beta_alpha) ||
                                  is_gguf_q(L.ssm_beta) || is_gguf_q(L.ssm_alpha) || is_gguf_q(L.ffn_gate_exps) ||
                                  is_gguf_q(L.ffn_up_exps) || is_gguf_q(L.ffn_gate_up_exps) ||
                                  is_gguf_q(L.ffn_down_exps) || is_gguf_q(L.ffn_gate_shexp) ||
                                  is_gguf_q(L.ffn_up_shexp) || is_gguf_q(L.ffn_down_shexp) ||
                                  is_gguf_q(L.nextn_eh_proj) || is_gguf_q(L.nextn_eh_proj_embd) ||
                                  is_gguf_q(L.nextn_eh_proj_hidden);
            }
        }
        compact_moe_ = !opt.repeatable && !has_gguf_quant_ && ops_->moe_exl3_fast_built() &&
                       std::getenv("MAYA_Q4_NO_MOE_FAST") == nullptr &&
                       std::getenv("MAYA_Q4_NO_TC_PREFILL") == nullptr && !m.w().layers.empty() &&
                       m.w().layers[0].ffn_gate_exps != nullptr &&
                       q4::is_exl3_type(m.w().layers[0].ffn_gate_exps->type);
        const uint64_t b_arena = q4_dev_forward_arena_floats(rhp, Tc_, opt.n_ctx, mtp_, compact_moe_);
        // Multi-GPU and zero-replay fast verify (which uses ~10 MiB snapshots instead of 7x state slots) do not need
        // the large verify_window buffer unless the user explicitly requested MAYA_Q4_GPU_WINDOW.
        if (std::getenv("MAYA_Q4_GPU_WINDOW") == nullptr && win_cap_ >= 2) {
            bool will_fast_v = mtp_ && !opt.repeatable && std::getenv("MAYA_Q4_NO_FAST_VERIFY") == nullptr &&
                               rp_on_dev() && ops_->gdn_fast_built() && ops_->ple_built() && ops_->head_built() &&
                               ops_->attn_fast_built() && std::getenv("MAYA_Q4_NO_GDN_FAST") == nullptr &&
                               std::getenv("MAYA_Q4_NO_PLE_FAST") == nullptr &&
                               std::getenv("MAYA_Q4_NO_HEAD_FAST") == nullptr &&
                               std::getenv("MAYA_Q4_NO_ATTN_FAST") == nullptr && hp.ssm_d_state == 128 &&
                               hp.ssm_d_conv >= 1 && hp.ssm_d_conv <= 8 && (hp.n_embd & 7) == 0;
            if (will_fast_v) {
                const auto & wl = m.w().layers;
                for (int32_t il : gdn_layers_) {
                    if ((size_t) il >= wl.size()) {
                        will_fast_v = false;
                        break;
                    }
                    const auto & L = wl[(size_t) il];
                    if (L.ssm_beta_alpha != nullptr || L.ssm_beta == nullptr || L.ssm_alpha == nullptr ||
                        (L.ssm_beta->type != q4::T_F16 && L.ssm_beta->type != q4::T_F32) ||
                        L.ssm_alpha->type != L.ssm_beta->type) {
                        will_fast_v = false;
                        break;
                    }
                }
                for (size_t il = 0; will_fast_v && il < wl.size(); ++il) {
                    if (wl[il].ple_norm_conv != nullptr && wl[il].ple_norm_conv->ne[0] != (int64_t) hp.hc_dim()) {
                        will_fast_v = false;
                    }
                }
            }
            if (tp_n_ > 1 || will_fast_v) {
                win_cap_ = 0;
            }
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

        // The placement: the plan of this device (or split/TP), its upload and every allocation that depends on them.
        // On a single device whose free memory has shrunk since the plan was made, retry with more of the card left
        // free so fewer routed experts stay in VRAM and the rest are served from RAM (q4_dev_tiers.h).
        q4_mem_split ms;
        std::string  refused;
        for (const uint64_t extra : {uint64_t{0}, k_retry_step, 3 * k_retry_step, 7 * k_retry_step}) {
            try {
                ms = place(lay, kv_bytes, kv_ram_bytes, b_arena, b_state, b_ptab, b_i32, b_f32, b_logit, v_shard, di,
                           knobs, want_hc_fuse, extra);
                refused.clear();
                break;
            } catch (const std::exception & e) {
                if (tp_n_ > 1 || !is_out_of_memory(e)) {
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
        rec_h_.alloc(*ops_, (size_t) rec_h_bytes_);
        std::memset(rec_h_.ptr, 0, (size_t) rec_h_bytes_);
        logits_h_cap_ = std::min<int32_t>(8, out_cap_);
        logits_h_.alloc(*ops_, (size_t) ((uint64_t) logits_h_cap_ * hp.n_vocab * sizeof(float)));
        if (!rp_dev_.empty() && sl_.slot_bytes > 0) {
            rp_ev_.assign((size_t) n_parts() * (size_t) n_s_, -1);
            const size_t rp_tot = (size_t) (tp_n_ > 1 ? sl_.slot_bytes * (uint64_t) n_parts() : sl_.slot_bytes);
            if (rp_tot > 0 && rp_tot <= (512ull << 20)) {
                rp_stage_.alloc(*ops_, rp_tot);
                const size_t n_pre = std::max<size_t>(2u, std::min<size_t>(8u, (1024ull << 20) / rp_tot));
                rp_pool_.resize(n_pre);
                for (auto & buf : rp_pool_) {
                    buf.assign(rp_tot, 0);
                }
            }
        }
        auto graph_safe_model = [&]() -> bool {
            const q4::hparams & ghp = tp_n_ > 1 ? tp_plan_.rank_hp : hp;
            const q4w_views &   gv  = tp_n_ > 1 ? tp_plan_.views[0] : plan_.dev;
            if (ghp.head_dim != 256 || ghp.n_expert_groups > 1 || (tp_n_ <= 1 && !f_.droute)) {
                return false;
            }
            const uint32_t nl = mtp_ ? ghp.n_layer + 1 : ghp.n_layer;
            for (uint32_t il = 0; il < nl && il < gv.layers.size(); ++il) {
                const q4w_layer & L = gv.layers[il];
                if (L.recr) {
                    if (L.qkvz.data != nullptr || L.ba.data != nullptr || ghp.ssm_dt_rank > 128 ||
                        ghp.ssm_d_state != 128) {
                        return false;
                    }
                } else {
                    const uint32_t nh = ghp.n_head[il], nkvh = ghp.n_head_kv[il];
                    if (nkvh == 0 || nh % nkvh != 0 || (nh / nkvh) > 8) {
                        return false;
                    }
                }
                const bool merged = L.gate_up_exps.data != nullptr || L.gate_up_exps.experts != nullptr;
                if (merged || !q4::is_exl3_type(L.gate_exps.type) || !q4::is_exl3_type(L.down_exps.type)) {
                    return false;
                }
            }
            return true;
        };
        const bool tp_graph_ok = tp_n_ <= 1 || (tp_n_ == 2 && f_.tp_ar_data != nullptr && f_.tp_ar_flags != nullptr);
        use_graphs_ = graphs_ && tp_graph_ok && !opt.repeatable && std::getenv("MAYA_Q4_NO_GRAPHS") == nullptr &&
                      f_.hc_fused && f_.exl3_fast && f_.moe_fast && f_.gdn_fast && f_.attn_fast && f_.ple_fast &&
                      f_.head_fast && f_.helpers.empty() && (tiers_ == nullptr || tiers_->n_file() == 0) &&
                      graph_safe_model();
        for (int p = 0; p < n_parts() && use_graphs_; ++p) {
            use_graphs_ = use_graphs_ && ops_->info(pf(p).L.dev).graphs;
        }
        setup_cpu_rpc();
        setup_ram_mask();
        graph_scratch_gen_ = ops_->scratch_gen();
        precapture_graphs();

        seqs_.resize((size_t) n_s_);
        info_.name = di.backend;
        info_.tp   = tp_n_;
        {
            const int ngpu = std::max(1, (int) ops_->n_devices());
            info_.host_gpu = di.name + " x" + std::to_string(ngpu) +
                             (tp_n_ > 1 ? (" tp" + std::to_string(tp_n_)) : std::string());
            std::string drv = "unknown";
#if defined(__linux__)
            std::ifstream df("/sys/module/nvidia/version");
            if (df) {
                std::string line;
                if (std::getline(df, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) {
                        line.pop_back();
                    }
                    if (!line.empty()) {
                        drv = line;
                    }
                }
            }
#endif
            info_.host_driver = drv;
        }
        if (tp_n_ > 1) {
            uint64_t tot_w = 0;
            for (uint64_t x : tp_plan_.dev_bytes) {
                tot_w += x;
            }
            info_.description = di.name + " (" + di.arch + "), " + opt.kv_type + " KV, tensor parallel x" +
                                std::to_string(tp_n_) + " (" + fmt_mib(tot_w) + " total across " +
                                std::to_string(tp_n_) + " GPUs)";
        } else {
            info_.description = di.name + " (" + di.arch + "), " + opt.kv_type + " KV, weights " +
                                fmt_mib(plan_.dev_bytes.empty() ? 0 : plan_.dev_bytes[0]) + " in VRAM, step 1 kernels";
        }
        uint64_t n_tier[3]   = {0, 0, 0};  // trunk experts per tier
        uint64_t b_tier[3]   = {0, 0, 0};  // trunk expert bytes per tier
        expert_tier_flat_.assign((size_t) hp.n_layer * (size_t) hp.n_expert, 0);
        if (tp_n_ > 1) {
            n_tier[0] = (uint64_t) hp.n_layer * (uint64_t) hp.n_expert;
            for (uint64_t eb : tp_plan_.exp_bytes) {
                b_tier[0] += eb;
            }
        } else {
            std::vector<uint64_t> layer_eb(hp.n_layer, 0);
            for (const q4w_tensor & t : plan_.tensors) {
                if (t.experts && t.layer >= 0 && t.layer < (int) hp.n_layer) {
                    layer_eb[(size_t) t.layer] += t.expert_bytes;
                }
            }
            for (uint32_t il = 0; il < hp.n_layer && il < plan_.host.layers.size(); ++il) {
                const auto & et = plan_.host.layers[il].expert_tier;
                for (uint32_t e = 0; e < et.size() && e < hp.n_expert; ++e) {
                    int ti = (int) et[e];
                    if (il < f_.helper_of.size() && e < f_.helper_of[il].size() && f_.helper_of[il][e] >= 0) {
                        ti = 0;  // moved from RAM/file onto a helper GPU's VRAM
                    }
                    if (ti < 0 || ti > 2) {
                        ti = 0;
                    }
                    ++n_tier[ti];
                    b_tier[ti] += layer_eb[il];
                    expert_tier_flat_[(size_t) il * (size_t) hp.n_expert + (size_t) e] = (uint8_t) ti;
                }
            }
        }
        experts_vram_bytes_ = b_tier[0];
        experts_ram_bytes_  = b_tier[1];
        experts_disk_bytes_ = b_tier[2];
        // Build per-GPU VRAM breakdown for the Monitor's "What fills the GPU" map (serve/gpu_map.py).
        {
            const uint64_t buf_b  = b_arena * sizeof(float);
            const uint64_t rp_b   = rp_on_dev() ? sl_.slot_bytes * (uint64_t) n_s_ : 0;
            const uint64_t kraw_b = kraw_slot_ * (uint64_t) n_s_;
            if (tp_n_ > 1) {
                vram_report_.assign((size_t) tp_n_, q4::backend_vram{});
                for (int d = 0; d < tp_n_; ++d) {
                    const q4_dev_info  dn = ops_->info(d);
                    q4::backend_vram & r  = vram_report_[(size_t) d];
                    r.dev     = d;
                    r.pci     = dn.pci;
                    r.total   = dn.mem_total;
                    r.free    = dn.mem_free;
                    r.tp_n    = tp_n_;
                    r.l0      = 0;
                    r.l1      = (int) hp.n_layer;
                    r.ctx     = opt.n_ctx;
                    r.pool    = tp_plan_.exp_bytes[(size_t) d];
                    r.drafter = tp_plan_.mtp_bytes[(size_t) d];
                    r.weights = tp_plan_.dev_bytes[(size_t) d] > (r.pool + r.drafter)
                                    ? tp_plan_.dev_bytes[(size_t) d] - r.pool - r.drafter
                                    : 0;
                    r.slots   = tp_plan_.exp_slots[(size_t) d];
                    r.kv      = kv_bytes + b_state + rp_b + kraw_b;
                    r.kv_ram  = kv_ram_bytes;
                    r.act     = lay.bytes + b_ptab + b_i32 + (uint64_t) Tc_ * sizeof(int32_t) + b_f32 +
                                ((d == 0 || tp_plan_.tp_head) ? b_logit : 0) + buf_b +
                                (uint64_t) Tc_ * hp.n_embd * sizeof(float);
                }
            } else {
                const int nd = std::max(n_parts(), 1 + (int) f_.helpers.size());
                vram_report_.assign((size_t) nd, q4::backend_vram{});
                std::vector<uint64_t> layer_eb(hp.n_layer, 0);
                for (const q4w_tensor & t : plan_.tensors) {
                    if (t.experts && t.layer >= 0 && t.layer < (int) hp.n_layer) {
                        layer_eb[(size_t) t.layer] += t.expert_bytes;
                    }
                    if (t.dev < 0 || t.dev >= nd) {
                        continue;
                    }
                    if (t.layer >= (int) hp.n_layer) {
                        vram_report_[(size_t) t.dev].drafter += t.bytes;
                    } else if (t.experts) {
                        vram_report_[(size_t) t.dev].pool += t.bytes;
                    } else {
                        vram_report_[(size_t) t.dev].weights += t.bytes;
                    }
                }
                for (int p = 0; p < n_parts(); ++p) {
                    const int d = pf(p).L.dev;
                    if (d < 0 || d >= nd) {
                        continue;
                    }
                    q4::backend_vram & r = vram_report_[(size_t) d];
                    r.l0     = pf(p).il0;
                    r.l1     = pf(p).il1 < 0 ? (int) hp.n_layer : pf(p).il1;
                    r.ctx    = opt.n_ctx;
                    r.kv     = ((p == 0 && ms.kv_ram) ? 0 : kv_bytes) + b_state + rp_b + kraw_b;
                    r.kv_ram = ((p == 0 && ms.kv_ram) ? kv_bytes : 0) + kv_ram_bytes;
                    r.act    = lay.bytes + b_ptab + b_i32 + (uint64_t) Tc_ * sizeof(int32_t) + b_f32 +
                               (pf(p).last ? b_logit : 0) + buf_b;
                    int64_t sl_n = 0;
                    for (uint32_t il = (uint32_t) r.l0; il < (uint32_t) r.l1 && il < plan_.host.layers.size(); ++il) {
                        for (q4w_tier tr : plan_.host.layers[il].expert_tier) {
                            if (tr == q4w_tier::vram) {
                                ++sl_n;
                            }
                        }
                    }
                    r.slots = sl_n;
                }
                for (size_t hi = 0; hi < f_.helpers.size(); ++hi) {
                    const int d = f_.helpers[hi].L.dev;
                    if (d < 0 || d >= nd) {
                        continue;
                    }
                    q4::backend_vram & r = vram_report_[(size_t) d];
                    r.ctx                = opt.n_ctx;
                    for (uint32_t il = 0; il < hp.n_layer && il < f_.helper_of.size(); ++il) {
                        for (uint32_t e = 0; e < hp.n_expert && e < f_.helper_of[il].size(); ++e) {
                            if (f_.helper_of[il][e] == (int8_t) hi) {
                                r.helper += layer_eb[il];
                                ++r.slots;
                            }
                        }
                    }
                }
                for (int d = 0; d < nd; ++d) {
                    const q4_dev_info dn = ops_->info(d);
                    vram_report_[(size_t) d].dev   = d;
                    vram_report_[(size_t) d].pci   = dn.pci;
                    vram_report_[(size_t) d].total = dn.mem_total;
                    vram_report_[(size_t) d].free  = dn.mem_free;
                }
            }
        }
        if (tiers_ != nullptr && tiers_->n_ram() + tiers_->n_file() > 0) {
            info_.description += ", routed experts " + std::to_string(tiers_->n_vram()) + " in VRAM, " +
                                 std::to_string(tiers_->n_ram()) + " in RAM (" + fmt_mib(tiers_->ram_bytes()) + ")";
            if (tiers_->n_file() > 0) {
                info_.description += ", " + std::to_string(tiers_->n_file()) +
                                     " read from the drive when picked (slower; ring " +
                                     fmt_mib(tiers_->ring_bytes()) +
                                     (tiers_->direct_io() ? ", direct I/O" : "") + ")";
            }
        }
        info_.description += helper_note_;  // the routed experts the helper GPUs hold (those of the RAM or drive tier)
        info_.description += split_note_;   // the layer split's ranges
        info_.n_vocab      = hp.n_vocab;
        info_.n_embd        = hp.n_embd;
        info_.n_ctx         = opt.n_ctx;
        info_.n_seq_max     = n_s_;
        // Hybrid CPU expert lane thread pool when experts live outside VRAM (for --pcie-share < 1 or GEN pcie_frac=)
        if (tiers_ != nullptr && tiers_->n_ram() + tiers_->n_file() > 0) {
            if (cpu_pool_ == nullptr) {
                const int nth = opt.lane_threads > 0 ? opt.lane_threads : std::max(1, q4::physical_core_count());
                cpu_pool_.reset(new q4::thread_pool(nth));
            }
            f_.cpu_pool = cpu_pool_.get();
            info_.n_threads = cpu_pool_->size();
            if (tiers_->n_ram() > 0 && tp_n_ <= 1 && n_parts() == 1 && ops_->moe_exl3_prefill_built() &&
                hp.n_expert > 0 && hp.n_expert <= 256 && k0 > 0) {
                try {
                    const auto al64 = [](size_t b) { return (b + 63u) & ~(size_t) 63u; };
                    const size_t s_max  = (size_t) Tc_ * (size_t) k0;
                    const size_t o_x    = 0u;
                    const size_t o_mask = o_x + al64((size_t) Tc_ * (size_t) hp.n_embd * sizeof(float));
                    const size_t o_cnt  = o_mask + al64(256u);
                    const size_t o_off  = o_cnt + al64(256u * sizeof(int32_t));
                    const size_t o_sl   = o_off + al64(257u * sizeof(int32_t));
                    const size_t o_wt   = o_sl + al64(s_max * sizeof(int32_t));
                    const size_t o_out0 = o_wt + al64(s_max * sizeof(float));
                    const size_t o_out1 = o_out0 + al64(s_max * (size_t) hp.n_embd * sizeof(uint16_t));
                    const size_t o_os0  = o_out1 + al64(s_max * (size_t) hp.n_embd * sizeof(uint16_t));
                    const size_t o_os1  = o_os0 + al64(s_max * sizeof(int32_t));
                    const size_t total  = o_os1 + al64(s_max * sizeof(int32_t));
                    uint8_t *    base   = static_cast<uint8_t *>(tiers_->map_alloc((uint64_t) total));
                    pf_cpu_.h_x           = reinterpret_cast<float *>(base + o_x);
                    pf_cpu_.cpu_mask      = base + o_mask;
                    pf_cpu_.h_cnt         = reinterpret_cast<int32_t *>(base + o_cnt);
                    pf_cpu_.h_off         = reinterpret_cast<int32_t *>(base + o_off);
                    pf_cpu_.h_slot        = reinterpret_cast<int32_t *>(base + o_sl);
                    pf_cpu_.h_wt          = reinterpret_cast<float *>(base + o_wt);
                    pf_cpu_.h_out_f16[0]  = reinterpret_cast<uint16_t *>(base + o_out0);
                    pf_cpu_.h_out_f16[1]  = reinterpret_cast<uint16_t *>(base + o_out1);
                    pf_cpu_.h_out_slot[0] = reinterpret_cast<int32_t *>(base + o_os0);
                    pf_cpu_.h_out_slot[1] = reinterpret_cast<int32_t *>(base + o_os1);
                    pf_cpu_.ev_sc[0]      = -1;
                    pf_cpu_.ev_sc[1]      = -1;
                    pf_cpu_.t_cap         = Tc_;
                    pf_cpu_.k0_cap        = (int32_t) k0;
                    pf_cpu_.e_cap         = (int32_t) hp.n_embd;
                    f_.pf_cpu             = &pf_cpu_;
                } catch (...) {
                    f_.pf_cpu = nullptr;
                }
            }
        } else {
            info_.n_threads = opt.lane_threads > 0 ? opt.lane_threads : 1;
        }
        f_.pcie_share       = std::max(0.0f, std::min(1.0f, opt.pcie_share));
        info_.pcie_share    = f_.pcie_share;
        if (f_.cpu_pool != nullptr && f_.pcie_share < 0.9999f) {
            char ps_buf[64];
            std::snprintf(ps_buf, sizeof(ps_buf), ", hybrid CPU lane (%d threads, pcie_share=%.2f)", info_.n_threads,
                          (double) f_.pcie_share);
            info_.description += ps_buf;
        }
        info_.kv_type       = opt.kv_type;
        info_.experts_total = (uint64_t) hp.n_layer * hp.n_expert;
        info_.experts_vram  = n_tier[0];
        info_.experts_ram   = n_tier[1];
        info_.embd_input    = true;
        info_.mtp           = mtp_;
        info_.kv_streaming  = kv_stream_;
        info_.kv_resident   = kv_stream_ ? kv_resident_pos_ : 0;
        info_.kv_host_bytes = kv_host_bytes_;
        info_.direct_io     = tiers_ != nullptr && tiers_->direct_io();
        adapt_every_        = (std::getenv("MAYA_Q4_NO_PROMO") == nullptr && opt.adapt_every > 0 && opt.adapt_swaps > 0 &&
                        tiers_ != nullptr && tiers_->can_promote())
                                  ? opt.adapt_every
                                  : 0;
        adapt_swaps_        = opt.adapt_swaps;
        info_.hot_cache     = adapt_every_ > 0;
        info_.fast_offload  = cpu_rpc_ != nullptr;
        info_.verify_window = win_cap_;
        if (info_.hot_cache) {
            info_.description += ", hot cache (every " + std::to_string(adapt_every_) + ", up to " +
                                 std::to_string(adapt_swaps_) + " swaps)";
        }
        prev_dev_counts_.assign((size_t) plan_.n_planned * (size_t) hp.n_expert, 0);
        prev_tier_counts_.assign((size_t) hp.n_layer * (size_t) hp.n_expert, 0);
        if (kv_stream_) {
            info_.description += ", KV streaming (" + std::to_string(kv_resident_pos_) + " resident in VRAM, " +
                                 fmt_mib(kv_ram_bytes * (uint64_t) n_parts()) + " in RAM)";
        }
        if (mtp_) {
            info_.description += ", MTP block";
        }
        for (const std::string & n : ms.notes) {  // the memory plan's notes (the KV pages in RAM among them)
            info_.description += "; " + n;
        }
        guard.armed = false;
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
        free_all();
    }

    // every device allocation (also of a partly made backend: q4w_release takes a partly uploaded plan)
    void free_all() noexcept {
        for (int i = 0; i < 2; ++i) {
            if (pf_cpu_.ev_sc[i] >= 0) {
                try {
                    ops_->event_free(pf_cpu_.ev_sc[i]);
                } catch (...) {
                }
                pf_cpu_.ev_sc[i] = -1;
            }
        }
        try {
            sync_all();
        } catch (...) {
        }
        stop_cpu_rpc();
        try {
            sync_rp_copy();
        } catch (...) {
        }
        for (int ev : rp_ev_) {
            if (ev >= 0) {
                try {
                    ops_->event_free(ev);
                } catch (...) {
                }
            }
        }
        rp_ev_.clear();
        clear_graphs();
        try {
            sync_all();
        } catch (...) {
        }
        rp_stage_.reset();
        logits_h_.reset();
        rec_h_.reset();
        draft_h_.reset();
        draft_top_h_.reset();
        v_step_h_.reset();
        greedy_h_.reset();
        greedy_top_h_.reset();
        for (void * p : allocs_) {
            try {
                ops_->release(0, p, q4_mem::device);
            } catch (...) {
            }
        }
        allocs_.clear();
        for (const tap_buf_t & tb : taps_dev_) {
            try {
                ops_->sync(q4_launch{tb.dev, q4_queue_compute});
                ops_->release(tb.dev, tb.ptr, q4_mem::device);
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
        helper_allocs_.clear();
        for (const auto & h : mapped_allocs_) {
            try {
                ops_->sync(q4_launch{h.first, q4_queue_compute});
                ops_->release(h.first, h.second, q4_mem::host_mapped);
            } catch (...) {
            }
        }
        mapped_allocs_.clear();
        taps_dev_.clear();
        parts_.clear();
        rp_dev_.clear();
        alloc_bytes_ = 0;
        try {
            tiers_.reset();  // the RAM tier, the ring, the KV pages in RAM (and the profile when asked)
        } catch (...) {
        }
        try {
            q4_tp_release(*ops_, tp_plan_);
        } catch (...) {
        }
        try {
            q4w_release(*ops_, plan_);
        } catch (...) {
        }
    }

    const q4::backend_info & info() const override { return info_; }

    void set_pcie_share(float frac) override {
        const float f   = std::max(0.0f, std::min(1.0f, frac));
        opt_.pcie_share = f;
        info_.pcie_share = f;
        for (int p = 0; p < n_parts(); ++p) {
            pf(p).pcie_share = f;
        }
    }

    q4::backend_memory memory() const override {
        q4::backend_memory b;
        if (tp_n_ > 1) {
            for (uint64_t x : tp_plan_.dev_bytes) {
                b.weights += x;
                b.vram_used += x;
            }
        } else {
            for (uint64_t x : plan_.dev_bytes) {
                b.weights += x;
                b.vram_used += x;
            }
            b.weights += plan_.host_bytes + plan_.ram_bytes + plan_.file_bytes;
        }
        b.state_per_seq = sl_.slot_bytes * (uint64_t) n_parts();
        b.kv_per_input  = kl_.page_cells > 0 ? (kl_.page_bytes * (uint64_t) (tp_n_ > 1 ? tp_n_ : 1)) /
                                                   (uint64_t) kl_.page_cells
                                             : 0;
        for (int32_t s = 0; s < n_s_; ++s) {
            if (seqs_[(size_t) s].used) {
                b.sequences += (sl_.slot_bytes + (uint64_t) pages_->n_pages(s) * kl_.page_bytes + kraw_slot_) *
                               (uint64_t) (tp_n_ > 1 ? tp_n_ : 1);
            }
        }
        b.restore_points = (uint64_t) rps_.size() * sl_.slot_bytes * (uint64_t) (tp_n_ > 1 ? tp_n_ : 1);
        b.vram_used += alloc_bytes_;
        b.ram_used           = b.restore_points +
                               (tiers_ != nullptr ? (tiers_->ram_bytes() + tiers_->ring_bytes() + tiers_->map_bytes()) : 0) +
                               kv_host_bytes_;
        b.experts_vram_bytes = experts_vram_bytes_;
        b.experts_ram_bytes  = experts_ram_bytes_;
        b.experts_disk_bytes = experts_disk_bytes_;
        return b;
    }

    std::vector<q4::backend_vram> vram_report() const override { return vram_report_; }

    q4::backend_counters counters() const override {
        q4::backend_counters c = counters_;
        c.expert_hits          = tiers_ != nullptr ? tiers_->hits() : 0;  // the drive tier's ring
        c.expert_lookups       = tiers_ != nullptr ? tiers_->lookups() : 0;
        const uint32_t nl = m_.hp().n_layer;
        const uint32_t ne = m_.hp().n_expert;
        const size_t   n_trunk = (size_t) nl * (size_t) ne;
        if (n_trunk > 0 && expert_tier_flat_.size() == n_trunk) {
            uint64_t by_tier[3] = {routed_acc_[0], routed_acc_[1], routed_acc_[2]};
            std::vector<uint64_t> cur_tot(n_trunk, 0);
            if (tiers_ != nullptr) {
                const auto & hc = tiers_->counts();
                for (size_t i = 0; i < n_trunk && i < hc.size(); ++i) {
                    cur_tot[i] += hc[i];
                }
            }
            const size_t dev_n = (size_t) (tp_n_ > 1 ? (mtp_ ? m_.hp().n_layer_all : nl) : plan_.n_planned) * (size_t) ne;
            for (int p = 0; p < n_parts(); ++p) {
                if (pf(p).dev_counts == nullptr || dev_n == 0) {
                    continue;
                }
                cnt_tmp_.resize(dev_n);
                ops_->copy(pf(p).L, cnt_tmp_.data(), pf(p).dev_counts, dev_n * sizeof(uint32_t));
                for (size_t i = 0; i < n_trunk && i < cnt_tmp_.size(); ++i) {
                    cur_tot[i] += cnt_tmp_[i];
                }
            }
            for (size_t i = 0; i < n_trunk; ++i) {
                const uint64_t d = cur_tot[i] >= prev_tier_counts_[i] ? cur_tot[i] - prev_tier_counts_[i] : 0;
                if (d > 0) {
                    by_tier[expert_tier_flat_[i]] += d;
                }
            }
            c.routed_vram = by_tier[0];
            c.routed_ram  = by_tier[1];
            c.routed_disk = by_tier[2];
        }
        c.routed_cpu = f_.cpu_routed;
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
        rollback_draft_chain(seq);
        clear(seq);
        seqs_[(size_t) seq].used = false;
    }

    void seq_clear(int32_t seq) override {
        check_seq(seq);
        rollback_draft_chain(seq);
        clear(seq);
    }

    void seq_copy(int32_t src, int32_t dst) override {
        check_seq(src);
        check_seq(dst);
        if (src == dst) {
            return;
        }
        rollback_draft_chain(src);
        rollback_draft_chain(dst);
        const auto prs = pages_->copy(src, dst);
        for (int p = 0; p < n_parts(); ++p) {
            const q4_fwd & f = pf(p);
            for (const auto & pr : prs) {
                ops_->copy(f.L, page_ptr_by_id(pr.second, p), page_ptr_by_id(pr.first, p), (size_t) kl_.page_bytes);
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
                if (tp_n_ > 1) {
                    for (int p = 0; p < n_parts(); ++p) {
                        uint8_t * ks = pf(p).kraw + (uint64_t) src * kraw_slot_ + kraw_off_[il];
                        uint8_t * kd = pf(p).kraw + (uint64_t) dst * kraw_slot_ + kraw_off_[il];
                        ops_->copy(pf(p).L, kd, ks, (size_t) ((uint64_t) nk * rb));
                    }
                } else {
                    ops_->copy(pf(part_of((int32_t) il)).L, kraw_ptr(dst, (int32_t) il), kraw_ptr(src, (int32_t) il),
                               (size_t) ((uint64_t) nk * rb));
                }
            }
        }
        const size_t cp = sizeof(int32_t) * 3u * (size_t) info_.n_ctx;  // the cell positions of the slot
        for (int p = 0; p < n_parts(); ++p) {
            if (pf(p).cell_pos != nullptr) {
                ops_->copy(pf(p).L, reinterpret_cast<uint8_t *>(pf(p).cell_pos) + (size_t) dst * cp,
                           reinterpret_cast<const uint8_t *>(pf(p).cell_pos) + (size_t) src * cp, cp);
            }
        }
        seqs_[(size_t) dst].cells      = seqs_[(size_t) src].cells;
        seqs_[(size_t) dst].has_3d_pos = seqs_[(size_t) src].has_3d_pos;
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
    bool state_io() const override { return tp_n_ <= 1; }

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
        verify_.active = false;
        const st_view v = read_state(data, n);  // every check first: the sequence is untouched when it is refused
        if (!reserve_pages(seq, v.n)) {
            throw error("GPU backend: no room in the KV pages for " + std::to_string(v.n) + " inputs");
        }
        pages_->truncate(seq, v.n);
        upload_pages(false);
        apply_state(seq, v);
        upload_kraw(seq, v);
        seqs_[(size_t) seq].cells = read_cells(v);
        {
            const q4_cells & cells = seqs_[(size_t) seq].cells;
            bool             is_3d = false;
            std::vector<int32_t> cp((size_t) v.n * 3u, 0);
            for (int64_t i = 0; i < v.n; ++i) {
                cp[(size_t) i * 3u + 0u] = cells[i].t;
                cp[(size_t) i * 3u + 1u] = cells[i].y;
                cp[(size_t) i * 3u + 2u] = cells[i].x;
                if (cells[i].y != 0 || cells[i].x != 0 || (i > 0 && cells[i].t <= cells[i - 1].t)) {
                    is_3d = true;
                }
            }
            seqs_[(size_t) seq].has_3d_pos = is_3d;
            if (!cp.empty()) {
                const size_t slot_off = (size_t) seq * 3u * (size_t) info_.n_ctx * sizeof(int32_t);
                for (int p = 0; p < n_parts(); ++p) {
                    if (pf(p).cell_pos != nullptr) {
                        ops_->copy(pf(p).L, reinterpret_cast<uint8_t *>(pf(p).cell_pos) + slot_off, cp.data(),
                                   cp.size() * sizeof(int32_t));
                    }
                }
            }
        }
        if (win_seq_ == seq) {
            win_seq_ = -1;
        }
        if (!taps_.empty()) {
            taps_[(size_t) seq].clear();
        }
        sync_all();
    }

    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        check_seq(seq);
        rollback_draft_chain(seq);
        verify_.active = false;
        q4::append_result res;
        seq_t &           S    = seqs_[(size_t) seq];
        const int64_t     len0 = S.cells.size();
        if (in.n < 0 || (in.n > 0 && (in.tokens == nullptr) == (in.embd == nullptr))) {
            throw error("append: give either tokens or embedding rows");
        }
        if (in.embd != nullptr && in.pos == nullptr) {
            throw error("append: embedding rows need their positions");
        }
        if (len0 + in.n > info_.n_ctx) {
            throw error("append: the sequence would hold " + std::to_string(len0 + in.n) + " inputs, above n_ctx " +
                        std::to_string(info_.n_ctx));
        }
        if (in.tokens != nullptr) {
            int32_t prev_p = S.cells.pos_max();
            for (int64_t i = 0; i < in.n; ++i) {
                if (in.tokens[i] < 0 || (uint32_t) in.tokens[i] >= info_.n_vocab) {
                    throw error("append: token " + std::to_string(in.tokens[i]) + " is outside the vocabulary");
                }
                if (in.pos != nullptr) {
                    if (in.pos[i] < 0 || in.pos[i] <= prev_p) {
                        throw error("append: token position " + std::to_string(in.pos[i]) +
                                    " does not come after " + std::to_string(prev_p));
                    }
                    prev_p = in.pos[i];
                }
            }
        } else if (in.embd != nullptr) {
            int32_t prev_p = S.cells.pos_max();
            for (int64_t i = 0; i < in.n; ++i) {
                const int32_t pt = in.pos[4 * i];
                if (pt < 0 || pt < prev_p) {
                    throw error("append: embedding row position " + std::to_string(pt) +
                                " comes before " + std::to_string(prev_p));
                }
                prev_p = pt;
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
        if (!reserve_pages(seq, len0 + in.n)) {
            throw error("append: no room in the KV pages");
        }
        if (!taps_.empty()) {
            taps_[seq].assign(tap_ids_.size(), std::vector<float>());
        }
        const int64_t V   = info_.n_vocab;
        const bool    all = opt.logits == q4::logits_mode::all;
        int64_t       cap = std::min<int64_t>(Tc_, opt.chunk > 0 ? opt.chunk : Tc_);
        if (all) {
            cap = std::min<int64_t>(cap, out_cap_);
        }
        const bool want_out = opt.logits_out != nullptr && opt.logits != q4::logits_mode::none;
        const bool want_greedy = opt.greedy_out != nullptr && opt.logits_out == nullptr &&
                                 opt.logits != q4::logits_mode::none && supports_greedy_out();
        if (want_out) {
            const size_t want_sz = (size_t) ((all ? in.n : 1) * V);
            if (opt.logits_out->size() != want_sz) {
                opt.logits_out->resize(want_sz);
            }
        }
        if (want_greedy) {
            opt.greedy_out->clear();
            opt.greedy_out->reserve((size_t) (all ? in.n : 1));
        }
        const bool do_cvec   = opt.cvec && steer_set_[0];
        const bool do_ablate = opt.ablate && steer_set_[1];
        const int32_t steer_mask = (do_cvec ? 1 : 0) | (do_ablate ? 2 : 0);
        const float   step_pcie  = opt.pcie_frac >= 0.0f ? std::max(0.0f, std::min(1.0f, opt.pcie_frac))
                                                         : std::max(0.0f, std::min(1.0f, opt_.pcie_share));
        if (in.embd != nullptr) {
            S.has_3d_pos = true;
        }
        for (int p = 0; p < n_parts(); ++p) {
            pf(p).steer_cvec_on = do_cvec;
            pf(p).ablate        = do_ablate;
            pf(p).pcie_share      = step_pcie;
            pf(p).has_3d_pos      = S.has_3d_pos;
        }
        const bool do_verify = opt.spec_verify && supports_fast_verify() && in.n >= 2 && in.n <= 8 &&
                               opt.snap_at.empty() && opt.logits == q4::logits_mode::all && in.n <= cap;
        if (do_verify) {
            const int32_t old = rp_dev_id_[(size_t) seq];
            if (old >= 0) {
                rp_t & o = rps_.at(old);
                slot_image_evict(seq, o.state, old);
                o.dev                    = -1;
                rp_dev_id_[(size_t) seq] = -1;
            }
            for (int p = 0; p < n_parts(); ++p) {
                for (const auto & rg : owned_spans(p)) {
                    ops_->copy(pf(p).L, rp_buf(p, seq) + rg.first, slot_ptr_p(p, seq) + rg.first, (size_t) rg.second);
                }
            }
        }
        size_t snap_i      = 0;
        bool   synced_last = false;
        int    put_ev      = -1;
        cpu_rpc_guard rpc_g(this);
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
                if (in.tokens != nullptr) {
                    si.tokens = in.tokens + done;
                    si.pos    = in.pos != nullptr ? in.pos + done : nullptr;
                } else {
                    si.embd = in.embd + done * (int64_t) info_.n_embd;
                    si.pos  = in.pos + 4 * done;
                }
                si.n_out    = n_out;
                si.slot     = seq;
                si.flags    = (opt_.repeatable ? q4_step_repeatable : 0) |
                              (opt.verify_window ? q4_step_window | (win_rows_ ? q4_step_win_rows : 0) : 0);
                si.skip_pad = !opt_.repeatable && !opt.verify_window;
                const bool overlap_build = done > 0 && !synced_last && put_ev >= 0;
                if (overlap_build) {
                    q4_dev_wait(*ops_, put_ev);
                    ops_->event_free(put_ev);
                    put_ev = -1;
                } else {
                    if (put_ev >= 0) {
                        ops_->event_free(put_ev);
                        put_ev = -1;
                    }
                    if (done > 0 && !synced_last) {
                        sync_all();
                    }
                }
                uint8_t * rec = align16(rec_h_.as<uint8_t>());
                q4_step   st  = builder_->build(S.cells, si, rec);
                if (overlap_build) {
                    sync_all();
                }
                if (tp_n_ == 2 && f_.tp_ar_data != nullptr) {
                    st.tp_ar_base                                 = tp_ar_seq_;
                    reinterpret_cast<q4_step *>(rec)->tp_ar_base = tp_ar_seq_;
                }
                put_rec(rec, st);
                if (n_parts() == 1 && !last_step && T >= 16) {
                    put_ev = ops_->event_record(L_);
                }
                if (st.T >= 1 && st.T <= 8) {
                    rpc_g.activate();
                } else {
                    rpc_g.release_and_park();
                }
                run_step(st, steer_mask);
                synced_last = false;
                if (n_out > 0 && want_greedy && n_out <= 8) {
                    if (tp_n_ > 1 && tp_plan_.tp_head) {
                        for (int p = 0; p < n_parts(); ++p) {
                            q4_fwd & f = pf(p);
                            q4a_head ga{};
                            ga.logits  = f.logits;
                            ga.n_vocab = f.tp_vn;
                            ga.n_max   = n_out;
                            ga.id_off  = f.tp_v0;
                            ga.top_out = greedy_top_dev_[(size_t) p];
                            ops_->greedy_pick(f.L, ga);
                        }
                        if (use_graphs_) {
                            check_graph_gen();
                        }
                        q4a_top * th = greedy_top_h_.as<q4a_top>();
                        for (int p = 0; p < n_parts(); ++p) {
                            ops_->copy(pf(p).L, th + (size_t) p * 8u, greedy_top_dev_[(size_t) p],
                                       (size_t) n_out * sizeof(q4a_top));
                        }
                        sync_all();
                        for (int32_t r = 0; r < n_out; ++r) {
                            float   bv  = -std::numeric_limits<float>::infinity();
                            int32_t bi  = -1;
                            bool    bad = false;
                            for (int p = 0; p < n_parts(); ++p) {
                                const q4a_top e = th[(size_t) p * 8u + (size_t) r];
                                if (e.id < 0 || !std::isfinite(e.v)) {
                                    bad = true;
                                } else if (bi < 0 || e.v > bv || (e.v == bv && e.id < bi)) {
                                    bv = e.v;
                                    bi = e.id;
                                }
                            }
                            opt.greedy_out->push_back(bad ? -1 : bi);
                        }
                        synced_last = true;
                    } else {
                        q4a_head ga{};
                        ga.logits  = flast().logits;
                        ga.n_vocab = (int32_t) V;
                        ga.n_max   = n_out;
                        ga.tokens  = greedy_dev_;
                        ops_->greedy_pick(flast().L, ga);
                        if (use_graphs_) {
                            check_graph_gen();
                        }
                        ops_->copy(flast().L, greedy_h_.ptr, greedy_dev_, (size_t) n_out * sizeof(int32_t));
                        ops_->sync(flast().L);
                        const int32_t * gp = greedy_h_.as<int32_t>();
                        opt.greedy_out->insert(opt.greedy_out->end(), gp, gp + n_out);
                        synced_last = true;
                    }
                } else if (n_out > 0 && want_out) {
                    float * dst = all ? opt.logits_out->data() + done * V : opt.logits_out->data();
                    read_logits(dst, n_out, synced_last);
                }
                for (size_t k = 0; k < tap_ids_.size(); ++k) {
                    std::vector<float> & tr  = taps_[seq][k];
                    const size_t         old = tr.size();
                    tr.resize(old + (size_t) (T * info_.n_embd));
                    const tap_buf_t & tb = taps_dev_[k];
                    ops_->copy(pf(tb.part).L, tr.data() + old, tb.ptr, (size_t) (T * info_.n_embd) * sizeof(float));
                }
                done += T;
                counters_.inputs += (uint64_t) T;
                res.n_done = done;
                if (snap_i < opt.snap_at.size() && len0 + done == opt.snap_at[snap_i]) {
                    res.snaps.push_back(rp_take(seq));
                    ++snap_i;
                    synced_last = false;
                }
                if (opt.progress && !opt.progress(done, in.n) && done < in.n) {
                    break;
                }
            }
            if (put_ev >= 0) {
                ops_->event_free(put_ev);
                put_ev = -1;
            }
            if (!synced_last || !tap_ids_.empty()) {
                sync_all();
            }
        } catch (...) {
            if (put_ev >= 0) {
                ops_->event_free(put_ev);
                put_ev = -1;
            }
            for (const q4::restore_point & r : res.snaps) {
                rp_free(r.id);
            }
            throw;
        }
        pages_->truncate(seq, S.cells.size());
        upload_pages(false);
        if (do_verify && res.n_done == in.n) {
            verify_.active = true;
            verify_.seq    = seq;
            verify_.len0   = len0;
            verify_.T      = (int32_t) in.n;
        }
        if (opt.verify_window && res.n_done == in.n) {
            win_seq_  = seq;
            win_len0_ = len0;
            win_len1_ = len0 + in.n;
        }
        if (opt.logits_out != nullptr && (opt.logits == q4::logits_mode::none || res.n_done < in.n)) {
            opt.logits_out->clear();
        }
        if (!do_verify) {
            maybe_promote(res.n_done);
        }
        return res;
    }

    // Batched multi-sequence decode step (--parallel): runs up to min(Tc_, out_cap_, b_steps_cap_) distinct
    // sequences in ONE GPU forward pass (sharing all dense/HC/MoE/head weight reads across all active chats while
    // keeping each sequence's GDN/PLE/KV/QSA/MTP state strictly isolated).
    void step_batch(const std::vector<q4::step_input> & in) override {
        std::vector<const q4::step_input *> valid;
        valid.reserve(in.size());
        for (const q4::step_input & s : in) {
            if (s.seq >= 0 && s.logits_out != nullptr) {
                valid.push_back(&s);
            }
        }
        if (valid.empty()) {
            return;
        }
        if (valid.size() == 1) {
            const q4::step_input & s = *valid[0];
            q4::seq_input          one;
            one.n      = 1;
            one.tokens = &s.token;
            q4::append_options ao;
            ao.logits     = q4::logits_mode::last;
            ao.logits_out = s.logits_out;
            append(s.seq, one, ao);
            return;
        }

        const int64_t V     = info_.n_vocab;
        const int32_t B_cap = std::min<int32_t>({Tc_, out_cap_, b_steps_cap_});
        const int32_t kpool = builder_->layout().dims.kpool;
        const int32_t p_cap = builder_->layout().pools_cap;
        const int32_t flags = opt_.repeatable ? q4_step_repeatable : 0;

        for (int p = 0; p < n_parts(); ++p) {
            pf(p).steer_cvec_on = false;
            pf(p).ablate        = false;
            pf(p).pcie_share      = opt_.pcie_share;
        }

        size_t pos = 0;
        while (pos < valid.size()) {
            std::vector<const q4::step_input *> chunk;
            int32_t                             new_pools = 0;
            while (pos < valid.size() && (int32_t) chunk.size() < B_cap) {
                const q4::step_input * s   = valid[pos];
                bool                   dup = false;
                for (const q4::step_input * prev : chunk) {
                    if (prev->seq == s->seq) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    break;
                }
                check_seq(s->seq);
                rollback_draft_chain(s->seq);
                const int64_t len0 = seqs_[(size_t) s->seq].cells.size();
                if (kpool > 0) {
                    const int32_t np = (int32_t) ((len0 + 1) / kpool) - (int32_t) (len0 / kpool);
                    if (!chunk.empty() && new_pools + np > p_cap) {
                        break;
                    }
                    new_pools += np;
                }
                chunk.push_back(s);
                ++pos;
            }
            if (chunk.size() == 1) {
                const q4::step_input & s = *chunk[0];
                q4::seq_input          one;
                one.n      = 1;
                one.tokens = &s.token;
                q4::append_options ao;
                ao.logits     = q4::logits_mode::last;
                ao.logits_out = s.logits_out;
                append(s.seq, one, ao);
                continue;
            }

            const int64_t B = (int64_t) chunk.size();
            for (int64_t i = 0; i < B; ++i) {
                const q4::step_input & s = *chunk[(size_t) i];
                if (s.token < 0 || (uint32_t) s.token >= info_.n_vocab) {
                    throw error("step_batch: token " + std::to_string(s.token) + " is outside the vocabulary");
                }
                const int64_t len0 = seqs_[(size_t) s.seq].cells.size();
                if (len0 + 1 > info_.n_ctx) {
                    throw error("step_batch: sequence would exceed n_ctx (" + std::to_string(info_.n_ctx) + ")");
                }
                if (!reserve_pages(s.seq, len0 + 1)) {
                    throw error("GPU backend: out of KV pages");
                }
                s.logits_out->resize((size_t) V);
                if (!tap_ids_.empty()) {
                    taps_[(size_t) s.seq].assign(tap_ids_.size(), {});
                }
            }

            std::vector<q4_batch_item> bitems((size_t) B);
            for (int64_t i = 0; i < B; ++i) {
                bitems[(size_t) i].cells = &seqs_[(size_t) chunk[(size_t) i]->seq].cells;
                bitems[(size_t) i].slot  = chunk[(size_t) i]->seq;
                bitems[(size_t) i].token = chunk[(size_t) i]->token;
            }

            uint8_t *             rec = align16(rec_h_.as<uint8_t>());
            const q4_batch_record br  = builder_->build_batch(bitems, flags, rec);
            put_rec(rec, br.step);

            std::vector<uint8_t> hsteps((size_t) B * q4_step_header_bytes, 0);
            for (int64_t i = 0; i < B; ++i) {
                std::memcpy(hsteps.data() + (size_t) i * q4_step_header_bytes, &br.item_steps[(size_t) i],
                            sizeof(q4_step));
            }
            struct clear_batch_guard {
                dev_backend * self;
                ~clear_batch_guard() {
                    for (int p = 0; p < self->n_parts(); ++p) {
                        q4_fwd & f = self->pf(p);
                        f.b_slot.clear();
                        f.b_n0.clear();
                        f.b_n_pools.clear();
                        f.b_pool0.clear();
                        f.b_pool_rope_off.clear();
                    }
                }
            } guard{this};

            for (int p = 0; p < n_parts(); ++p) {
                q4_fwd & f = pf(p);
                ops_->copy(f.L, f.b_steps, hsteps.data(), hsteps.size());
                f.b_slot          = br.slot;
                f.b_n0            = br.n0;
                f.b_n_pools       = br.n_pools;
                f.b_pool0         = br.pool0;
                f.b_pool_rope_off = br.pool_rope_off;
            }

            cpu_rpc_guard rpc_g(this);
            if (br.step.T >= 1 && br.step.T <= 8) {
                rpc_g.activate();
            }
            run_step(br.step, 0);

            if (tp_n_ > 1 && tp_plan_.tp_head) {
                const int64_t vr      = pf(0).tp_vn;
                const size_t  chunk_b = (size_t) ((uint64_t) B * (uint64_t) vr) * sizeof(float);
                if (logits_h_.ptr != nullptr && B <= logits_h_cap_) {
                    float * hb = logits_h_.as<float>();
                    for (int p = 0; p < n_parts(); ++p) {
                        ops_->copy(pf(p).L, hb + (size_t) p * (size_t) B * (size_t) vr, pf(p).logits, chunk_b);
                    }
                    sync_all();
                    for (int64_t i = 0; i < B; ++i) {
                        for (int p = 0; p < n_parts(); ++p) {
                            std::memcpy(chunk[(size_t) i]->logits_out->data() + (size_t) pf(p).tp_v0,
                                        hb + ((size_t) p * (size_t) B + (size_t) i) * (size_t) vr,
                                        (size_t) vr * sizeof(float));
                        }
                    }
                } else {
                    for (int64_t i = 0; i < B; ++i) {
                        for (int p = 0; p < n_parts(); ++p) {
                            ops_->copy(pf(p).L, chunk[(size_t) i]->logits_out->data() + (size_t) pf(p).tp_v0,
                                       pf(p).logits + (size_t) i * (size_t) vr, (size_t) vr * sizeof(float));
                        }
                    }
                    sync_all();
                }
            } else if (logits_h_.ptr != nullptr && B <= logits_h_cap_) {
                const size_t bytes = (size_t) ((uint64_t) B * (uint64_t) V) * sizeof(float);
                ops_->copy(flast().L, logits_h_.ptr, flast().logits, bytes);
                ops_->sync(flast().L);
                const float * src = logits_h_.as<float>();
                for (int64_t i = 0; i < B; ++i) {
                    std::memcpy(chunk[(size_t) i]->logits_out->data(), src + i * V, (size_t) V * sizeof(float));
                }
            } else {
                for (int64_t i = 0; i < B; ++i) {
                    ops_->copy(flast().L, chunk[(size_t) i]->logits_out->data(), flast().logits + i * V,
                               (size_t) V * sizeof(float));
                }
                ops_->sync(flast().L);
            }

            if (!tap_ids_.empty()) {
                for (size_t k = 0; k < tap_ids_.size(); ++k) {
                    const tap_buf_t & tb = taps_dev_[k];
                    for (int64_t i = 0; i < B; ++i) {
                        std::vector<float> & tr = taps_[(size_t) chunk[(size_t) i]->seq][k];
                        tr.resize(info_.n_embd);
                        ops_->copy(pf(tb.part).L, tr.data(), tb.ptr + i * (int64_t) info_.n_embd,
                                   (size_t) info_.n_embd * sizeof(float));
                    }
                }
                sync_all();
            }

            counters_.inputs += (uint64_t) B;
            for (int64_t i = 0; i < B; ++i) {
                const int32_t sq = chunk[(size_t) i]->seq;
                pages_->truncate(sq, seqs_[(size_t) sq].cells.size());
            }
            upload_pages(false);
            maybe_promote(B);
        }
    }

    bool supports_fast_verify() const override { return fast_verify_ok_ && tap_ids_.empty(); }
    bool supports_greedy_out() const override {
        const bool sharded = tp_n_ > 1 && tp_plan_.tp_head;
        const bool has_buf = sharded ? (!greedy_top_dev_.empty() && greedy_top_h_.ptr != nullptr)
                                     : (greedy_dev_ != nullptr && greedy_h_.ptr != nullptr);
        return !opt_.repeatable && ops_->head_built() && has_buf && std::getenv("MAYA_Q4_NO_GPU_GREEDY") == nullptr;
    }

    void verify_commit(int32_t seq, int32_t keep) override {
        check_seq(seq);
        if (!verify_.active || verify_.seq != seq) {
            throw error("verify_commit: no active speculative verify for sequence " + std::to_string(seq));
        }
        if (keep < 1 || keep > verify_.T) {
            verify_.active = false;
            throw error("verify_commit: keep " + std::to_string(keep) + " outside 1.." + std::to_string(verify_.T));
        }
        const int64_t len0 = verify_.len0;
        const int32_t T    = verify_.T;
        verify_.active     = false;
        if (keep == T) {
            maybe_promote(keep);
            return;  // all drafts accepted: every state slot and KV page is already exact
        }
        const int64_t       pos = len0 + keep;
        const q4::hparams & hp  = m_.hp();
        q4_step             stc{};
        stc.T    = keep;
        stc.slot = seq;
        *v_step_h_.as<q4_step>() = stc;
        for (int p = 0; p < n_parts(); ++p) {
            ops_->copy(pf(p).L, v_step_dev_[(size_t) p], v_step_h_.ptr, sizeof(q4_step));
        }
        // Interleave GDN rollback launches across ranks so TP GPUs execute all 30 layers concurrently.
        for (int32_t il : gdn_layers_) {
            for (int p = 0; p < n_parts(); ++p) {
                if (tp_n_ <= 1 && part_of(il) != p) {
                    continue;
                }
                q4_fwd &            f   = pf(p);
                const q4::hparams & rhp = f.hp_ov != nullptr ? *f.hp_ov : hp;
                const uint64_t      cf  = rhp.gdn_conv_state_floats();
                if (f.v_gdn_conv[(size_t) il] != nullptr && cf > 0) {
                    ops_->copy(f.L, slot_ptr_p(p, seq) + sl_.conv[(size_t) il],
                               f.v_gdn_conv[(size_t) il] + (uint64_t) (keep - 1) * cf, (size_t) (cf * sizeof(float)));
                }
                q4a_gdn g{};
                g.seq.step      = reinterpret_cast<const q4_step *>(v_step_dev_[(size_t) p]);
                g.seq.T_cap     = keep;
                g.st.base       = f.state;
                g.st.slot_bytes = sl_.slot_bytes;
                g.st.off        = sl_.conv[(size_t) il];
                g.ssm_off       = sl_.ssm[(size_t) il];
                g.ssm_src_base  = rp_buf(p, seq);
                g.Hk            = (int32_t) rhp.ssm_n_group;
                g.Hv            = (int32_t) rhp.ssm_dt_rank;
                g.S             = (int32_t) rhp.ssm_d_state;
                g.dc            = (int32_t) rhp.ssm_d_conv;
                g.x             = f.v_gdn_x[(size_t) il];
                g.beta          = f.v_gdn_beta[(size_t) il];
                g.g             = f.v_gdn_g[(size_t) il];
                g.o             = nullptr;
                ops_->gdn_scan_fast(f.L, g);
            }
        }
        for (int p = 0; p < n_parts(); ++p) {
            q4_fwd & f = pf(p);
            if (sl_.ple_hist != q4_none && f.v_ple_hist != nullptr) {
                const uint64_t pf_n = hp.ple_state_floats();
                ops_->copy(f.L, slot_ptr_p(p, seq) + sl_.ple_hist,
                           f.v_ple_hist + (uint64_t) (keep - 1) * pf_n, (size_t) (pf_n * sizeof(float)));
            }
            if ((f.last || f.tp_mtp) && sl_.last_h != q4_none && f.v_res != nullptr) {
                const uint64_t dh = hp.hc_dim();
                ops_->copy(f.L, slot_ptr_p(p, seq) + sl_.last_h, f.v_res + (uint64_t) (keep - 1) * dh,
                           (size_t) (dh * sizeof(float)));
            }
        }
        const int64_t kp = (int64_t) hp.kpool;
        const int64_t r  = kp > 0 ? pos % kp : 0;
        if (r > 0 && f_.kraw != nullptr) {
            const uint64_t       rb  = kraw_row_bytes();
            std::vector<int32_t> qsa = attn_layers_;
            qsa.insert(qsa.end(), mtp_layers_.begin(), mtp_layers_.end());
            for (int32_t il : qsa) {
                if (sl_.pool[(size_t) il] == q4_none || kraw_off_[(size_t) il] == q4_none) {
                    continue;
                }
                if (tp_n_ > 1) {
                    for (int p = 0; p < n_parts(); ++p) {
                        if (il >= (int32_t) hp.n_layer && !tp_plan_.tp_mtp && p != last_part()) {
                            continue;
                        }
                        const q4w_views & rv = pf(p).dev_ov != nullptr ? *pf(p).dev_ov : plan_.dev;
                        if ((size_t) il >= rv.layers.size() || !rv.layers[(size_t) il].qsa) {
                            continue;
                        }
                        uint8_t * kr = pf(p).kraw + (uint64_t) seq * kraw_slot_ + kraw_off_[(size_t) il];
                        ops_->copy(pf(p).L, slot_ptr_p(p, seq) + sl_.pool[(size_t) il], kr + (uint64_t) (pos - r) * rb,
                                   (size_t) ((uint64_t) r * rb));
                    }
                } else {
                    if ((size_t) il >= plan_.dev.layers.size() || !plan_.dev.layers[(size_t) il].qsa) {
                        continue;
                    }
                    const int pt = part_of(il);
                    ops_->copy(pf(pt).L, slot_ptr_p(pt, seq) + sl_.pool[(size_t) il],
                               kraw_ptr(seq, il) + (uint64_t) (pos - r) * rb, (size_t) ((uint64_t) r * rb));
                }
            }
        }
        seqs_[(size_t) seq].cells.truncate(pos);
        pages_->truncate(seq, pos);
        upload_pages(false);
        maybe_promote(keep);
    }

    q4::restore_point rp_take(int32_t seq) override {
        check_seq(seq);
        rollback_draft_chain(seq);
        verify_.active = false;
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
                slot_image_evict(seq, o.state, old);
                o.dev = -1;
            }
            for (int p = 0; p < n_parts(); ++p) {
                for (const auto & rg : owned_spans(p)) {
                    ops_->copy(pf(p).L, rp_buf(p, seq) + rg.first, slot_ptr_p(p, seq) + rg.first, (size_t) rg.second);
                }
                const size_t ei = (size_t) p * (size_t) n_s_ + (size_t) seq;
                if (ei < rp_ev_.size()) {
                    if (rp_ev_[ei] >= 0) {
                        ops_->event_free(rp_ev_[ei]);
                    }
                    rp_ev_[ei] = ops_->event_record(pf(p).L);
                }
            }
            // When fast_verify is active, rp_take is only called for persistent prompt/conversation checkpoints and
            // the very next verify step will need rp_buf(seq) as its GDN rollback buffer. Kick off the D2H DMA to
            // pinned rp_stage_ right now on q4_queue_copy so it overlaps logits readback, sampling, and MTP drafting.
            if (fast_verify_ok_ && rp_stage_.ptr != nullptr && sl_.slot_bytes > 0) {
                sync_rp_copy();
                uint8_t *    stg   = rp_stage_.as<uint8_t>();
                const size_t total = (size_t) (tp_n_ > 1 ? sl_.slot_bytes * (uint64_t) n_parts() : sl_.slot_bytes);
                if (tp_n_ <= 1 && n_parts() > 1) {
                    std::memset(stg, 0, total);
                }
                for (int p = 0; p < n_parts(); ++p) {
                    const q4_launch lc{pf(p).L.dev, q4_queue_copy};
                    const size_t    ei = (size_t) p * (size_t) n_s_ + (size_t) seq;
                    if (ei < rp_ev_.size() && rp_ev_[ei] >= 0) {
                        ops_->event_wait(lc, rp_ev_[ei]);
                    }
                    if (tp_n_ > 1) {
                        ops_->copy(lc, stg + (uint64_t) p * sl_.slot_bytes, rp_buf(p, seq), (size_t) sl_.slot_bytes);
                    } else {
                        for (const auto & rg : owned_spans(p)) {
                            ops_->copy(lc, stg + rg.first, rp_buf(p, seq) + rg.first, (size_t) rg.second);
                        }
                    }
                }
                rp_stage_owner_ = id;
                rp_stage_seq_   = seq;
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
        if (it != rps_.end()) {
            if (rp_stage_owner_ == rp) {
                sync_rp_copy();
            }
            if (it->second.dev >= 0) {
                rp_dev_id_[(size_t) it->second.dev] = -1;
            }
            if (!it->second.state.empty() && rp_pool_.size() < 16) {
                rp_pool_.push_back(std::move(it->second.state));
            }
            rps_.erase(it);
        }
    }

    void seq_restore(int32_t seq, int32_t rp) override {
        check_seq(seq);
        rollback_draft_chain(seq);
        verify_.active = false;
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
                for (const auto & rg : owned_spans(p)) {
                    ops_->copy(pf(p).L, slot_ptr_p(p, seq) + rg.first, rp_buf(p, it->second.dev) + rg.first,
                               (size_t) rg.second);
                }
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
        if (win_seq_ == seq) {
            win_seq_ = -1;
        }
        upload_pages(false);
    }

    void window_keep(int32_t seq, int64_t len) override {
        check_seq(seq);
        rollback_draft_chain(seq);
        verify_.active = false;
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

    uint64_t rp_bytes_at(int64_t) const override {
        return sl_.slot_bytes * (uint64_t) (tp_n_ > 1 ? tp_n_ : 1);
    }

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

    bool steering(q4::steer_kind kind) const override {
        (void) kind;
        return true;
    }

    void set_steer(const q4::steer_table & table) override {
        const q4::hparams & hp = m_.hp();
        if (table.n_embd <= 0 || table.n_embd != (int32_t) hp.n_embd) {
            throw error("steering: a direction of " + std::to_string(table.n_embd) +
                        " values; the model's hidden size is " + std::to_string(hp.n_embd));
        }
        if ((int64_t) table.scale.size() != (int64_t) hp.n_layer) {
            throw error("steering: the table holds " + std::to_string(table.scale.size()) +
                        " layers; the model has " + std::to_string(hp.n_layer));
        }
        const uint64_t need = (uint64_t) hp.n_layer * (uint64_t) hp.n_embd;
        if ((uint64_t) table.dir.size() < need) {
            throw error("steering: the table's directions are shorter than its layers and hidden size");
        }
        for (float v : table.scale) {
            if (!std::isfinite(v)) {
                throw error("steering: a layer's scale is not a finite number");
            }
        }
        const int    k     = (int) table.kind;
        const size_t bytes = (size_t) (need * sizeof(float));
        sync_all();
        clear_graphs();
        if (steer_dev_[k].empty()) {
            steer_dev_[k].resize((size_t) n_parts(), nullptr);
            for (int p = 0; p < n_parts(); ++p) {
                steer_dev_[k][(size_t) p] = static_cast<float *>(take_on(pf(p).L.dev, bytes));
            }
        }
        for (int p = 0; p < n_parts(); ++p) {
            ops_->copy(pf(p).L, steer_dev_[k][(size_t) p], table.dir.data(), bytes);
            if (table.kind == q4::steer_kind::control_vector) {
                pf(p).steer_cvec_dir   = steer_dev_[k][(size_t) p];
                pf(p).steer_cvec_scale = table.scale;
                pf(p).steer_cvec_add   = table.add;
            } else {
                pf(p).abl_dir   = steer_dev_[k][(size_t) p];
                pf(p).abl_scale = table.scale;
            }
        }
        steer_set_[k] = true;
        sync_all();
    }

    void clear_steer(q4::steer_kind kind) override {
        const int k = (int) kind;
        sync_all();
        clear_graphs();
        steer_set_[k] = false;
        for (int p = 0; p < n_parts(); ++p) {
            if (kind == q4::steer_kind::control_vector) {
                pf(p).steer_cvec_dir = nullptr;
                pf(p).steer_cvec_scale.clear();
                pf(p).steer_cvec_add = false;
                pf(p).steer_cvec_on  = false;
            } else {
                pf(p).abl_dir = nullptr;
                pf(p).abl_scale.clear();
                pf(p).ablate = false;
            }
        }
    }

    bool tap_layers(const std::vector<int32_t> & layers) override {
        const int32_t nl = (int32_t) m_.hp().n_layer;
        for (int32_t il : layers) {
            if (il < 0 || il >= nl) {
                throw error("tap_layers: layer " + std::to_string(il) + " is not a trunk layer (0.." +
                            std::to_string(nl - 1) + ")");
            }
        }
        sync_all();
        clear_graphs();  // they write the old tap rows
        for (const tap_buf_t & tb : taps_dev_) {
            ops_->release(tb.dev, tb.ptr, q4_mem::device);
        }
        taps_dev_.clear();
        for (int p = 0; p < n_parts(); ++p) {
            pf(p).tap_layers.clear();
            pf(p).tap_rows.clear();
        }
        tap_ids_ = layers;
        for (size_t k = 0; k < layers.size(); ++k) {
            const int32_t il = layers[k];
            const int     p  = part_of(il);
            const int     dv = pf(p).L.dev;
            float *       pr = static_cast<float *>(ops_->alloc(dv, sizeof(float) * (size_t) Tc_ * info_.n_embd, q4_mem::device));
            taps_dev_.push_back({dv, p, il, pr});
            pf(p).tap_layers.push_back(il);
            pf(p).tap_rows.push_back(pr);
        }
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
        return draft_p_impl(seq, last, n_max, 0, p_min, -1.0f, out, p_out);
    }

    int32_t draft_p_free(int32_t seq, int32_t last, int32_t n_max, int32_t n_free, float p_min,
                         std::vector<int32_t> & out, std::vector<float> & p_out,
                         float p_min_first = -1.0f) override {
        return draft_p_impl(seq, last, n_max, n_free, p_min, p_min_first, out, p_out);
    }

    int32_t draft_p_impl(int32_t seq, int32_t last, int32_t n_max, int32_t n_free, float p_min, float p_min_first,
                         std::vector<int32_t> & out, std::vector<float> & p_out) {
        const auto keep_floor = [&](int32_t step) -> float {
            if (step < n_free) {
                return 0.0f;
            }
            if (step == 0 && p_min_first >= 0.0f) {
                return p_min_first;
            }
            return p_min;
        };
        out.clear();
        p_out.clear();
        check_seq(seq);
        rollback_draft_chain(seq);
        verify_.active = false;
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
        if (n_max <= 0 || !reserve_pages(seq, len + n_max)) {
            return 0;
        }
        // the MTP block, last_h and the head are on the last part of a layer split, or sharded across all TP ranks
        const bool     sharded_mtp  = tp_n_ > 1 && tp_plan_.tp_mtp && tp_plan_.tp_head;
        const int      PL           = last_part();
        q4_fwd &       FL           = pf(PL);
        const uint64_t pool_off     = sl_.pool.size() > m_.hp().n_layer ? sl_.pool[m_.hp().n_layer] : q4_none;
        const bool     use_dev_pool = pool_off != q4_none && !pool_save_dev_.empty() &&
                                      pool_save_dev_[(size_t) PL] != nullptr && pool_save_bytes_ > 0;
        std::vector<std::vector<uint8_t>> pool_save;
        if (pool_off != q4_none) {
            if (use_dev_pool) {
                if (sharded_mtp) {
                    for (int p = 0; p < n_parts(); ++p) {
                        ops_->copy(pf(p).L, pool_save_dev_[(size_t) p], slot_ptr_p(p, seq) + pool_off,
                                   (size_t) pool_save_bytes_);
                    }
                } else {
                    ops_->copy(FL.L, pool_save_dev_[(size_t) PL], slot_ptr_p(PL, seq) + pool_off,
                               (size_t) pool_save_bytes_);
                }
            } else {
                const size_t pb = (size_t) ((uint64_t) m_.hp().kpool *
                                            q4_kv_row_bytes(kv_type_, (int32_t) m_.hp().indexer_head_size));
                pool_save.resize((size_t) n_parts());
                if (sharded_mtp) {
                    for (int p = 0; p < n_parts(); ++p) {
                        pool_save[(size_t) p].resize(pb);
                        ops_->copy(pf(p).L, pool_save[(size_t) p].data(), slot_ptr_p(p, seq) + pool_off, pb);
                    }
                } else {
                    pool_save[(size_t) PL].resize(pb);
                    ops_->copy(FL.L, pool_save[(size_t) PL].data(), slot_ptr_p(PL, seq) + pool_off, pb);
                }
            }
        }
        const auto put_back = [&](bool do_sync) {
            if (pool_off != q4_none) {
                if (use_dev_pool) {
                    if (sharded_mtp) {
                        for (int p = 0; p < n_parts(); ++p) {
                            ops_->copy(pf(p).L, slot_ptr_p(p, seq) + pool_off, pool_save_dev_[(size_t) p],
                                       (size_t) pool_save_bytes_);
                        }
                    } else {
                        ops_->copy(FL.L, slot_ptr_p(PL, seq) + pool_off, pool_save_dev_[(size_t) PL],
                                   (size_t) pool_save_bytes_);
                    }
                } else {
                    if (sharded_mtp) {
                        for (int p = 0; p < n_parts(); ++p) {
                            ops_->copy(pf(p).L, slot_ptr_p(p, seq) + pool_off, pool_save[(size_t) p].data(),
                                       pool_save[(size_t) p].size());
                        }
                    } else {
                        ops_->copy(FL.L, slot_ptr_p(PL, seq) + pool_off, pool_save[(size_t) PL].data(),
                                   pool_save[(size_t) PL].size());
                    }
                }
            }
            S.cells.truncate(len);
            pages_->truncate(seq, len);
            upload_pages(false);
            if (do_sync || !use_dev_pool) {
                if (sharded_mtp) {
                    sync_all();
                } else {
                    ops_->sync(FL.L);
                }
            }
        };
        try {
            const uint64_t D = m_.hp().hc_dim();
            if (sharded_mtp) {
                std::vector<q4_fwd *> ranks((size_t) n_parts());
                std::vector<float *>  h0s((size_t) n_parts()), h1s((size_t) n_parts());
                for (int p = 0; p < n_parts(); ++p) {
                    ranks[(size_t) p] = &pf(p);
                    h0s[(size_t) p]   = q4_dev_mtp_h(pf(p), 0);
                    h1s[(size_t) p]   = q4_dev_mtp_h(pf(p), 1);
                    ops_->copy(pf(p).L, h0s[(size_t) p], slot_ptr_p(p, seq) + sl_.last_h, (size_t) D * sizeof(float));
                }
                const bool dev_pick = !opt_.repeatable && ops_->head_built() && !draft_top_dev_.empty() &&
                                      draft_top_h_.ptr != nullptr && std::getenv("MAYA_Q4_NO_DRAFT_PICK") == nullptr;
                std::vector<float>   lg;
                std::vector<int32_t> ord;
                if (!dev_pick) {
                    lg.resize((size_t) V);
                    ord.resize((size_t) V);
                }
                int32_t tok = last;
                for (int32_t i = 0; i < n_max; ++i) {
                    q4_step_input si;
                    si.T        = 1;
                    si.tokens   = &tok;
                    si.n_out    = 1;
                    si.slot     = seq;
                    si.flags    = opt_.repeatable ? q4_step_repeatable : 0;
                    si.skip_pad = !opt_.repeatable;
                    si.skip_ple = true;
                    uint8_t * rec = align16(rec_h_.as<uint8_t>());
                    q4_step   st  = builder_->build(S.cells, si, rec);
                    if (tp_n_ == 2 && f_.tp_ar_data != nullptr) {
                        st.tp_ar_base                                 = tp_ar_seq_;
                        reinterpret_cast<q4_step *>(rec)->tp_ar_base = tp_ar_seq_;
                    }
                    put_rec(rec, st, -1, true);
                    std::vector<const float *> hin((size_t) n_parts());
                    std::vector<float *>       hout((size_t) n_parts());
                    for (int p = 0; p < n_parts(); ++p) {
                        hin[(size_t) p]  = (i & 1) == 0 ? h0s[(size_t) p] : h1s[(size_t) p];
                        hout[(size_t) p] = (i & 1) == 0 ? h1s[(size_t) p] : h0s[(size_t) p];
                    }
                    if (dev_pick) {
                        const int32_t k_top = (int32_t) std::min<int64_t>(Q4A_DRAFT_K, pf(0).tp_vn);
                        auto make_da = [&](int p) {
                            q4a_head da{};
                            da.logits  = pf(p).logits;
                            da.n_vocab = pf(p).tp_vn;
                            da.k       = k_top;
                            da.id_off  = pf(p).tp_v0;
                            da.top_out = draft_top_dev_[(size_t) p];
                            return da;
                        };
                        if (tp_n_ == 2 && use_graphs_ && f_.tp_ar_data != nullptr && tap_ids_.empty()) {
                            check_graph_gen();
                            const int32_t         qmp = qsa_bucket(st.n_pools);
                            const draft_graph_key k0{0, i & 1, qmp, 0};
                            const draft_graph_key k1{1, i & 1, qmp, 0};
                            auto                  it0 = draft_graphs_.find(k0);
                            auto                  it1 = draft_graphs_.find(k1);
                            if (it0 != draft_graphs_.end() && it1 != draft_graphs_.end() && it0->second >= 0 &&
                                it1->second >= 0) {
                                const uint32_t sites = draft_graph_sites_[k0];
                                ops_->graph_launch(pf(0).L, it0->second);
                                ops_->graph_launch(pf(1).L, it1->second);
                                tp_ar_seq_ += sites;
                            } else {
                                uint32_t s0 = 0, s1 = 0;
                                int      g0 = -1, g1 = -1;
                                try {
                                    ops_->graph_begin(pf(0).L);
                                    s0 = q4_dev_mtp_step_tp_rank(pf(0), st, hin[0], hout[0]);
                                    ops_->draft_pick(pf(0).L, make_da(0));
                                    g0 = ops_->graph_end(pf(0).L);
                                    ops_->graph_begin(pf(1).L);
                                    s1 = q4_dev_mtp_step_tp_rank(pf(1), st, hin[1], hout[1]);
                                    ops_->draft_pick(pf(1).L, make_da(1));
                                    g1 = ops_->graph_end(pf(1).L);
                                    if (s0 != s1) {
                                        throw error("TP=2 draft graph capture: AllReduce site count mismatch");
                                    }
                                } catch (...) {
                                    try { (void) ops_->graph_end(pf(0).L); } catch (...) {}
                                    try { (void) ops_->graph_end(pf(1).L); } catch (...) {}
                                    if (g0 >= 0) ops_->graph_free(g0);
                                    if (g1 >= 0) ops_->graph_free(g1);
                                    use_graphs_ = false;
                                    clear_graphs();
                                    throw;
                                }
                                draft_graphs_[k0]      = g0;
                                draft_graphs_[k1]      = g1;
                                draft_graph_sites_[k0] = s0;
                                draft_graph_sites_[k1] = s1;
                                ops_->graph_launch(pf(0).L, g0);
                                ops_->graph_launch(pf(1).L, g1);
                                tp_ar_seq_ += s0;
                            }
                        } else {
                            q4_dev_mtp_step_tp(ranks, st, hin, hout);
                            for (int p = 0; p < n_parts(); ++p) {
                                ops_->draft_pick(pf(p).L, make_da(p));
                            }
                        }
                        q4a_top * th = draft_top_h_.as<q4a_top>();
                        for (int p = 0; p < n_parts(); ++p) {
                            ops_->copy(pf(p).L, th + (size_t) p * Q4A_DRAFT_K, draft_top_dev_[(size_t) p],
                                       (size_t) k_top * sizeof(q4a_top));
                        }
                        sync_all();
                        std::vector<q4a_top> merged;
                        merged.reserve((size_t) n_parts() * (size_t) k_top);
                        for (int p = 0; p < n_parts(); ++p) {
                            for (int32_t j = 0; j < k_top; ++j) {
                                const q4a_top e = th[(size_t) p * Q4A_DRAFT_K + (size_t) j];
                                if (e.id >= 0) {
                                    merged.push_back(e);
                                }
                            }
                        }
                        if (merged.empty()) {
                            break;
                        }
                        const size_t k_use = std::min<size_t>((size_t) Q4A_DRAFT_K, merged.size());
                        std::partial_sort(merged.begin(), merged.begin() + (ptrdiff_t) k_use, merged.end(),
                                          [](const q4a_top & a, const q4a_top & b) {
                                              const bool an = std::isnan(a.v), bn = std::isnan(b.v);
                                              if (an != bn) {
                                                  return !an;
                                              }
                                              if (a.v != b.v) {
                                                  return a.v > b.v;
                                              }
                                              return a.id < b.id;
                                          });
                        const float mx  = merged[0].v;
                        float       sum = 0.0f;
                        for (size_t j = 0; j < k_use; ++j) {
                            sum += std::exp(merged[j].v - mx);
                        }
                        const float p_top = 1.0f / sum;
                        if (p_top < keep_floor(i)) {
                            break;
                        }
                        out.push_back(merged[0].id);
                        p_out.push_back(p_top);
                        tok = merged[0].id;
                        if (i + 1 < n_max && i + 1 >= n_free && p_top < p_min) {
                            break;
                        }
                    } else {
                        q4_dev_mtp_step_tp(ranks, st, hin, hout);
                        bool dummy_synced = false;
                        read_logits(lg.data(), 1, dummy_synced);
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
                        if (p_top < keep_floor(i)) {
                            break;
                        }
                        out.push_back(ord[0]);
                        p_out.push_back(p_top);
                        tok = ord[0];
                        if (i + 1 < n_max && i + 1 >= n_free && p_top < p_min) {
                            break;
                        }
                    }
                }
            } else {
                float *    h[2]     = {q4_dev_mtp_h(FL, 0), q4_dev_mtp_h(FL, 1)};
                const bool dev_pick = !opt_.repeatable && draft_dev_ != nullptr && draft_h_.ptr != nullptr &&
                                      std::getenv("MAYA_Q4_NO_DRAFT_PICK") == nullptr;
                std::vector<float>   lg;
                std::vector<int32_t> ord;
                if (!dev_pick) {
                    lg.resize((size_t) V);
                    ord.resize((size_t) V);
                } else {
                    ops_->fill(FL.L, &draft_dev_->stop, 0, sizeof(int32_t));
                }
                ops_->copy(FL.L, h[0], slot_ptr_p(PL, seq) + sl_.last_h, (size_t) D * sizeof(float));
                cpu_rpc_guard rpc_g(this);
                rpc_g.activate();
                int32_t        tok         = last;
                const uint32_t p_min_bits  = 0u;
                int32_t        draft_vocab = 0;
                if (dev_pick && FL.exl3_fast && V >= 65536 && (V & 127) == 0 && m_.w().output != nullptr &&
                    q4::is_exl3_type(m_.w().output->type) && std::getenv("MAYA_Q4_NO_DRAFT_VOCAB") == nullptr) {
                    int64_t n_tok = 0, n_hi_48k = 0, n_hi_64k = 0, n_hi_96k = 0, n_hi_144k = 0;
                    auto    note_tok = [&](int32_t t) {
                        if (t < 0) {
                            return;
                        }
                        ++n_tok;
                        if (t >= 49152) {
                            ++n_hi_48k;
                            if (t >= 65536) {
                                ++n_hi_64k;
                                if (t >= 98304) {
                                    ++n_hi_96k;
                                    if (t >= 147456) {
                                        ++n_hi_144k;
                                    }
                                }
                            }
                        }
                    };
                    const int64_t k0 = S.cells.size() > 256 ? S.cells.size() - 256 : 0;
                    for (int64_t k = k0; k < S.cells.size(); ++k) {
                        note_tok(S.cells[(size_t) k].tok);
                    }
                    note_tok(last);
                    if (n_tok == 0 || n_hi_48k * 50 <= n_tok) {
                        draft_vocab = 49152;
                    } else if (n_hi_64k * 50 <= n_tok) {
                        draft_vocab = 65536;
                    } else if (n_hi_96k * 50 <= n_tok) {
                        draft_vocab = 98304;
                    } else if (n_hi_144k * 50 <= n_tok) {
                        draft_vocab = 147456;
                    }
                    if (draft_vocab >= V) {
                        draft_vocab = 0;
                    }
                }
                for (int32_t i = 0; i < n_max; ++i) {
                    q4_step_input si;
                    si.T        = 1;
                    si.tokens   = &tok;
                    si.n_out    = 1;
                    si.slot     = seq;
                    si.flags    = opt_.repeatable ? q4_step_repeatable : 0;
                    si.skip_pad = !opt_.repeatable;
                    si.skip_ple = true;
                    uint8_t *     rec = align16(rec_h_.as<uint8_t>());
                    const q4_step st  = builder_->build(S.cells, si, rec);
                    put_rec(rec, st, PL, true);
                    if (dev_pick) {
                        const int32_t eff_v = draft_vocab > 0 ? draft_vocab : (int32_t) V;
                        q4a_head      da{};
                        da.logits  = FL.logits;
                        da.n_vocab = eff_v;
                        da.k       = (int32_t) std::min<int32_t>(Q4A_DRAFT_K, eff_v);
                        da.p_min   = 0.0f;
                        da.i       = 0;
                        da.n_max   = 1;
                        da.stop    = &draft_dev_->stop;
                        da.tokens  = &draft_dev_->tok;
                        da.p_top   = &draft_dev_->p_top;
                        da.scratch = draft_scratch_;
                        if (use_graphs_ && tap_ids_.empty()) {
                            check_graph_gen();
                            const draft_graph_key key{PL, i & 1, qsa_bucket(st.n_pools), p_min_bits, draft_vocab};
                            auto                  it = draft_graphs_.find(key);
                            if (it == draft_graphs_.end()) {
                                ops_->graph_begin(FL.L);
                                int gid = -1;
                                try {
                                    q4_dev_mtp_step(FL, st, h[i & 1], h[(i + 1) & 1], draft_vocab);
                                    ops_->draft_pick(FL.L, da);
                                    gid = ops_->graph_end(FL.L);
                                } catch (...) {
                                    try {
                                        (void) ops_->graph_end(FL.L);
                                    } catch (...) {
                                    }
                                    use_graphs_ = false;
                                    clear_graphs();
                                    throw;
                                }
                                draft_graphs_[key] = gid;
                                ops_->graph_launch(FL.L, gid);
                            } else {
                                ops_->graph_launch(FL.L, it->second);
                            }
                        } else if (graphs_ && n_parts() == 1 && tap_ids_.empty() && !f_.host_sel && !f_.droute &&
                                   f_.helpers.empty() && draft_vocab == 0) {
                            run_mtp_step_gguf(st, i & 1);
                            ops_->draft_pick(FL.L, da);
                        } else {
                            q4_dev_mtp_step(FL, st, h[i & 1], h[(i + 1) & 1], draft_vocab);
                            ops_->draft_pick(FL.L, da);
                        }
                        draft_out_t * dh = draft_h_.as<draft_out_t>();
                        ops_->copy(FL.L, dh, draft_dev_, sizeof(draft_out_t));
                        ops_->sync(FL.L);
                        if (dh->stop != 0 || dh->p_top < keep_floor(i)) {
                            break;
                        }
                        out.push_back(dh->tok);
                        p_out.push_back(dh->p_top);
                        tok = dh->tok;
                        if (i + 1 < n_max && i + 1 >= n_free && dh->p_top < p_min) {
                            break;
                        }
                    } else {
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
                        if (p_top < keep_floor(i)) {
                            break;
                        }
                        out.push_back(ord[0]);
                        p_out.push_back(p_top);
                        tok = ord[0];
                        if (i + 1 < n_max && i + 1 >= n_free && p_top < p_min) {
                            break;
                        }
                    }
                }
            }
        } catch (...) {
            try {
                put_back(true);
            } catch (...) {
            }
            out.clear();
            p_out.clear();
            throw;
        }
        put_back(false);
        return (int32_t) out.size();
    }

    bool draft_row(int32_t seq, int32_t last, bool first, std::vector<float> & row, float & p_top) override {
        row.clear();
        p_top = 0.0f;
        check_seq(seq);
        verify_.active = false;
        if (!mtp_ || last < 0 || (uint32_t) last >= info_.n_vocab) {
            return false;
        }
        seq_t &       S  = seqs_[(size_t) seq];
        const int     PL = last_part();
        q4_fwd &      FL = pf(PL);
        const int64_t V  = info_.n_vocab;
        const uint64_t D = m_.hp().hc_dim();
        const uint64_t pool_off = sl_.pool.size() > m_.hp().n_layer ? sl_.pool[m_.hp().n_layer] : q4_none;
        draft_chain_t & ch = draft_chains_[seq];
        if (first || !ch.active) {
            rollback_draft_chain(seq);
            ch.saved_len = S.cells.size();
            ch.h.resize((size_t) D);
            ops_->copy(FL.L, ch.h.data(), slot_ptr_p(PL, seq) + sl_.last_h, (size_t) D * sizeof(float));
            if (pool_off != q4_none) {
                ch.pool_save.resize((size_t) ((uint64_t) m_.hp().kpool *
                                              q4_kv_row_bytes(kv_type_, (int32_t) m_.hp().indexer_head_size)));
                ops_->copy(FL.L, ch.pool_save.data(), slot_ptr_p(PL, seq) + pool_off, ch.pool_save.size());
            } else {
                ch.pool_save.clear();
            }
            ch.active = true;
        }
        if (S.cells.size() >= info_.n_ctx || !reserve_pages(seq, S.cells.size() + 1)) {
            rollback_draft_chain(seq);
            return false;
        }
        q4_step_input si;
        si.T        = 1;
        si.tokens   = &last;
        si.n_out    = 1;
        si.slot     = seq;
        si.flags    = opt_.repeatable ? q4_step_repeatable : 0;
        si.skip_pad = !opt_.repeatable;
        si.skip_ple = true;
        uint8_t * rec = align16(rec_h_.as<uint8_t>());
        cpu_rpc_guard rpc_g(this);
        rpc_g.activate();
        q4_step   st  = builder_->build(S.cells, si, rec);
        row.resize((size_t) V);
        if (tp_n_ > 1 && tp_plan_.tp_mtp && tp_plan_.tp_head) {
            if (tp_n_ == 2 && f_.tp_ar_data != nullptr) {
                st.tp_ar_base                                 = tp_ar_seq_;
                reinterpret_cast<q4_step *>(rec)->tp_ar_base = tp_ar_seq_;
            }
            std::vector<q4_fwd *>      ranks((size_t) n_parts());
            std::vector<const float *> h0s((size_t) n_parts());
            std::vector<float *>       h1s((size_t) n_parts());
            for (int p = 0; p < n_parts(); ++p) {
                ranks[(size_t) p] = &pf(p);
                float * p0        = q4_dev_mtp_h(pf(p), 0);
                ops_->copy(pf(p).L, p0, ch.h.data(), (size_t) D * sizeof(float));
                h0s[(size_t) p] = p0;
                h1s[(size_t) p] = q4_dev_mtp_h(pf(p), 1);
            }
            put_rec(rec, st, -1, true);
            if (tp_n_ == 2 && use_graphs_ && f_.tp_ar_data != nullptr && tap_ids_.empty()) {
                check_graph_gen();
                const int32_t         qmp = qsa_bucket(st.n_pools);
                const draft_graph_key k0{0, 2, qmp, 0};
                const draft_graph_key k1{1, 2, qmp, 0};
                auto                  it0 = draft_graphs_.find(k0);
                auto                  it1 = draft_graphs_.find(k1);
                if (it0 != draft_graphs_.end() && it1 != draft_graphs_.end() && it0->second >= 0 &&
                    it1->second >= 0) {
                    const uint32_t sites = draft_graph_sites_[k0];
                    ops_->graph_launch(pf(0).L, it0->second);
                    ops_->graph_launch(pf(1).L, it1->second);
                    tp_ar_seq_ += sites;
                } else {
                    uint32_t s0 = 0, s1 = 0;
                    int      g0 = -1, g1 = -1;
                    try {
                        ops_->graph_begin(pf(0).L);
                        s0 = q4_dev_mtp_step_tp_rank(pf(0), st, h0s[0], h1s[0]);
                        g0 = ops_->graph_end(pf(0).L);
                        ops_->graph_begin(pf(1).L);
                        s1 = q4_dev_mtp_step_tp_rank(pf(1), st, h0s[1], h1s[1]);
                        g1 = ops_->graph_end(pf(1).L);
                        if (s0 != s1) {
                            throw error("TP=2 draft_row graph capture: AllReduce site count mismatch");
                        }
                    } catch (...) {
                        try { (void) ops_->graph_end(pf(0).L); } catch (...) {}
                        try { (void) ops_->graph_end(pf(1).L); } catch (...) {}
                        if (g0 >= 0) ops_->graph_free(g0);
                        if (g1 >= 0) ops_->graph_free(g1);
                        use_graphs_ = false;
                        clear_graphs();
                        throw;
                    }
                    draft_graphs_[k0]      = g0;
                    draft_graphs_[k1]      = g1;
                    draft_graph_sites_[k0] = s0;
                    draft_graph_sites_[k1] = s1;
                    ops_->graph_launch(pf(0).L, g0);
                    ops_->graph_launch(pf(1).L, g1);
                    tp_ar_seq_ += s0;
                }
            } else {
                q4_dev_mtp_step_tp(ranks, st, h0s, h1s);
            }
            ops_->copy(FL.L, ch.h.data(), h1s[(size_t) PL], (size_t) D * sizeof(float));
            bool dummy_synced = false;
            read_logits(row.data(), 1, dummy_synced);
            if (!dummy_synced) {
                sync_all();
            }
        } else {
            float * h0 = q4_dev_mtp_h(FL, 0);
            float * h1 = q4_dev_mtp_h(FL, 1);
            ops_->copy(FL.L, h0, ch.h.data(), (size_t) D * sizeof(float));
            put_rec(rec, st, PL, true);
            q4_dev_mtp_step(FL, st, h0, h1);
            ops_->copy(FL.L, ch.h.data(), h1, (size_t) D * sizeof(float));
            ops_->copy(FL.L, row.data(), FL.logits, (size_t) V * sizeof(float));
            ops_->sync(FL.L);
        }
        const size_t         k = std::min<size_t>(10, row.size());
        std::vector<int32_t> ord(row.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + (ptrdiff_t) k, ord.end(), [&](int32_t a, int32_t b) {
            return row[(size_t) a] > row[(size_t) b] || (row[(size_t) a] == row[(size_t) b] && a < b);
        });
        const float mx  = row[(size_t) ord[0]];
        double      sum = 0.0;
        for (size_t j = 0; j < k; ++j) {
            sum += std::exp((double) (row[(size_t) ord[j]] - mx));
        }
        p_top = (float) (1.0 / sum);
        return true;
    }

  private:
    struct seq_t {
        bool     used       = false;
        bool     has_3d_pos = false;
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
        q4_mem_need         n;
        n.n_ctx = opt_.n_ctx;
        n.kv    = kv_bytes;
        n.t_cap = Tc_;
        const uint64_t np        = hp.kpool > 0 ? (uint64_t) (opt_.n_ctx / hp.kpool + 1) : 0;
        const uint64_t n_i32     = (uint64_t) std::max<int64_t>(q4_dev_forward_ints(m, Tc_, opt_.n_ctx),
                                                                (int64_t) (T * (k0 + np)));
        const uint64_t win_bytes = win_cap_ >= 2 ? sl_.slot_bytes * (uint64_t) (win_cap_ - 1) : 0;
        n.fixed = rec_bytes + (uint64_t) out_cap_ * q4_step_header_bytes +
                  sl_.slot_bytes * (uint64_t) n_s_ * (rp_on_dev() ? 2 : 1) + win_bytes +
                  4 * (uint64_t) n_s_ * (uint64_t) max_pg_ +
                  4 * n_i32 + 4 * T + 12 * (uint64_t) n_s_ * (uint64_t) opt_.n_ctx +
                  4 * T * k0 + 4 * (uint64_t) out_cap_ * hp.n_vocab +
                  3ull * hp.n_expert * 48 + 256 +  // (the grouped EXL3 table, q4a_mm_gm)
                  64 * 4 + 16 + 4ull * hp.n_layer_all * hp.n_expert + 1024;  // (the device router's buffers)
        n.fixed += 4 * q4_dev_forward_arena_floats(hp, Tc_, opt_.n_ctx, mtp_, compact_moe_) + 256;
        n.fixed += kraw_need_;     // the raw indexer keys' rows (the most the QSA layers can take)
        if (fast_mask_ != 0 && has_gguf_quant_) {
            n.fixed += 4 * fast_scratch_floats(hp, Tc_, (int64_t) k0) + 256;
        }
        n.fixed += (24ull << 20);  // the taps, fast-verify snapshots, graph nodes, and allocator rounding
        if (!opt_.repeatable && Tc_ >= 512 && ops_->moe_exl3_prefill_built()) {
            n.fixed += (56ull << 20);  // lazy tc_buf.w16 (64 MiB) + x3_part + CUDA graphs headroom
        }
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

    uint8_t * page_ptr_by_id(int32_t pg, int part = 0) const {
        const q4_fwd & f = pf(part);
        if (f.pages_ram != nullptr && pg >= f.vram_pages) {
            return f.pages_ram + (uint64_t) (pg - f.vram_pages) * kl_.page_bytes;
        }
        return f.pages + (uint64_t) pg * kl_.page_bytes;
    }

    uint8_t * page_ptr(int32_t slot, int64_t cell, int part = 0) const {  // (on that part's device)
        const int32_t pg = pages_->page(slot, cell);
        if (pg < 0) {
            throw error("GPU backend: a cell of the sequence has no KV page");
        }
        return page_ptr_by_id(pg, part);
    }

    bool reserve_pages(int32_t slot, int64_t n_cells) {
        std::vector<std::pair<int32_t, int32_t>> evictions;
        if (!pages_->reserve(slot, n_cells, kv_stream_ ? &evictions : nullptr)) {
            return false;
        }
        for (const auto & ev : evictions) {
            for (int p = 0; p < n_parts(); ++p) {
                ops_->copy(pf(p).L, page_ptr_by_id(ev.second, p), page_ptr_by_id(ev.first, p), (size_t) kl_.page_bytes);
            }
        }
        upload_pages(false);
        return true;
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

    // Repacks F16 HC up-projection matrices in place from [4 * E, lr] to [4, E / 4, lr, 4] on each device so
    // q4k_hc_gr_finalize can stream them with coalesced 16-byte loads. Uses one temporary 4 MiB buffer per device.
    void repack_hc_up() {
        const q4::hparams & hp = m_.hp();
        const int64_t       hc = hp.hc_mult, E = hp.n_embd;
        struct item {
            int      dev;
            q4_wdesc up;
        };
        std::vector<item>                 jobs;
        std::unordered_set<const uint8_t *> seen;
        auto consider = [&](int dev, const q4_wdesc & down, const q4_wdesc & up, const q4_wdesc & inj,
                            const q4_wdesc & di, int32_t di_lo) {
            if (up.hc_i8 == 0 && q4_hc_site_fusable(down, up, inj, di, di_lo, hc, E) && seen.insert(up.data).second) {
                jobs.push_back({dev, up});
            }
        };
        for (size_t il = 0; il < plan_.dev.layers.size(); ++il) {
            const q4w_layer & L   = plan_.dev.layers[il];
            const int         dev = il < plan_.layer_dev.size() ? plan_.layer_dev[il] : 0;
            consider(dev, L.hc_attn_down, L.hc_attn_up, L.hc_attn_inj, L.hc_attn_di, L.hc_attn_n_lo);
            consider(dev, L.hc_ffn_down, L.hc_ffn_up, L.hc_ffn_inj, L.hc_ffn_di, L.hc_ffn_n_lo);
            if (L.mtp) {
                consider(dev, L.head_down, L.head_up, q4_wdesc{}, q4_wdesc{}, 0);
            }
        }
        consider(plan_.head_dev, plan_.dev.head_down, plan_.dev.head_up, q4_wdesc{}, q4_wdesc{}, 0);
        for (int d = 0; d < plan_.n_dev; ++d) {
            uint64_t max_b = 0;
            for (const item & it : jobs) {
                if (it.dev == d) {
                    max_b = std::max(max_b, (uint64_t) it.up.n_out * it.up.row_bytes);
                }
            }
            if (max_b == 0) {
                continue;
            }
            const q4_launch l{d, q4_queue_compute};
            void *          tmp = ops_->alloc(d, (size_t) max_b, q4_mem::device);
            try {
                for (const item & it : jobs) {
                    if (it.dev != d) {
                        continue;
                    }
                    const size_t bytes = (size_t) ((uint64_t) it.up.n_out * it.up.row_bytes);
                    q4a_hc_repack r{};
                    r.src    = reinterpret_cast<const uint16_t *>(it.up.data);
                    r.dst    = static_cast<uint16_t *>(tmp);
                    r.hc     = (int32_t) hc;
                    r.n_embd = (int32_t) E;
                    r.n_rank = it.up.n_in;
                    ops_->hc_repack_up(l, r);
                    ops_->copy(l, const_cast<uint8_t *>(it.up.data), tmp, bytes);
                }
                ops_->sync(l);
            } catch (...) {
                ops_->release(d, tmp, q4_mem::device);
                throw;
            }
            ops_->release(d, tmp, q4_mem::device);
        }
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
    void setup_parts(uint64_t rec_bytes, uint64_t b_arena, uint64_t b_state, uint64_t kv_bytes,
                     uint64_t kv_ram_bytes, uint64_t b_ptab, uint64_t b_i32, uint64_t b_f32, uint64_t b_logit) {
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
            f.win     = nullptr;
            const auto tk = [&](uint64_t n) { return take_on(d, n); };
            f.rec         = static_cast<uint8_t *>(tk(rec_bytes));
            f.b_steps     = static_cast<uint8_t *>(tk((uint64_t) b_steps_cap_ * q4_step_header_bytes));
            f.b_steps_cap = b_steps_cap_;
            f.state       = static_cast<uint8_t *>(tk(b_state));
            ops_->fill(f.L, f.state, 0, (size_t) b_state);
            f.pages = kl_.page_bytes > 0 ? static_cast<uint8_t *>(tk(kv_bytes)) : nullptr;
            if (kv_stream_ && kv_ram_bytes > 0) {
                void * pr = ops_->alloc(d, (size_t) kv_ram_bytes, q4_mem::host_mapped);
                mapped_allocs_.emplace_back(d, pr);
                f.pages_ram  = static_cast<uint8_t *>(pr);
                f.vram_pages = kv_vram_pg_;
                kv_host_bytes_ += kv_ram_bytes;
            } else {
                f.pages_ram  = nullptr;
                f.vram_pages = 0;
            }
            f.page_tab = static_cast<int32_t *>(tk(b_ptab));
            f.dev_i32  = static_cast<int32_t *>(tk(b_i32));
            f.dev_nsel = static_cast<int32_t *>(tk((uint64_t) Tc_ * sizeof(int32_t)));
            const uint64_t cpos = sizeof(int32_t) * 3u * (uint64_t) n_s_ * (uint64_t) opt_.n_ctx;
            f.cell_pos = static_cast<int32_t *>(tk(cpos));
            ops_->fill(f.L, f.cell_pos, 0, (size_t) cpos);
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
            q4_dev_forward_bind(hp, Tc_, opt_.n_ctx, mtp_, static_cast<float *>(tk(b_arena * sizeof(float))), f.buf,
                                compact_moe_);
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

    // Tensor Parallel ranks 1 .. tp_n_ - 1: each gets its own sharded state, KV pages, record, b_steps, scratch, and
    // AllReduce peer buffer on device d.
    void setup_tp_parts(uint64_t rec_bytes, uint64_t b_arena, uint64_t b_state, uint64_t kv_bytes,
                        uint64_t kv_ram_bytes, uint64_t b_ptab, uint64_t b_i32, uint64_t b_f32, uint64_t b_logit) {
        const q4::hparams & hp      = m_.hp();
        const int32_t       v_shard = tp_plan_.tp_head ? (int32_t) (hp.n_vocab / (uint32_t) tp_n_) : 0;
        for (int d = 1; d < tp_n_; ++d) {
            part_t   P;
            q4_fwd & f   = P.f;
            f            = f_;
            f.L          = q4_launch{d, q4_queue_compute};
            f.il0        = 0;
            f.il1        = -1;
            f.first      = true;
            f.last       = false;
            f.mtp        = tp_plan_.tp_mtp;
            f.hp_ov      = &tp_plan_.rank_hp;
            f.dev_ov     = &tp_plan_.views[(size_t) d];
            f.tp_exps    = &tp_plan_.exps[(size_t) d];
            f.tp_rank    = d;
            f.tp_n       = tp_n_;
            f.tp_gdn     = tp_plan_.tp_gdn;
            f.tp_head    = tp_plan_.tp_head;
            f.tp_mtp     = tp_plan_.tp_mtp;
            f.tp_v0      = tp_plan_.tp_head ? d * v_shard : 0;
            f.tp_vn      = v_shard;
            f.tp_ar_data   = f_.tp_ar_data;
            f.tp_ar_flags  = f_.tp_ar_flags;
            f.tp_ar_stride = f_.tp_ar_stride;
            f.tp_attn      = tp_plan_.tp_attn;
            f.tp_moe_ff    = tp_plan_.tp_moe_ff;
            f.buf.clear();
            f.tap_layers.clear();
            f.tap_rows.clear();
            f.helpers.clear();
            f.helper_of.clear();
            f.helper_layer.clear();
            f.dev_loc    = nullptr;
            f.down_in    = nullptr;
            f.dev_counts = nullptr;
            f.win        = nullptr;
            const auto tk = [&](uint64_t n) { return take_on(d, n); };
            f.logits      = tp_plan_.tp_head ? static_cast<float *>(tk(b_logit)) : nullptr;
            f.tp_peer     = static_cast<float *>(tk((uint64_t) Tc_ * (uint64_t) hp.n_embd * sizeof(float)));
            f.rec         = static_cast<uint8_t *>(tk(rec_bytes));
            f.b_steps     = static_cast<uint8_t *>(tk((uint64_t) b_steps_cap_ * q4_step_header_bytes));
            f.b_steps_cap = b_steps_cap_;
            f.state       = static_cast<uint8_t *>(tk(b_state));
            ops_->fill(f.L, f.state, 0, (size_t) b_state);
            f.pages = kl_.page_bytes > 0 ? static_cast<uint8_t *>(tk(kv_bytes)) : nullptr;
            if (kv_stream_ && kv_ram_bytes > 0) {
                void * pr = ops_->alloc(d, (size_t) kv_ram_bytes, q4_mem::host_mapped);
                mapped_allocs_.emplace_back(d, pr);
                f.pages_ram  = static_cast<uint8_t *>(pr);
                f.vram_pages = kv_vram_pg_;
                kv_host_bytes_ += kv_ram_bytes;
            } else {
                f.pages_ram  = nullptr;
                f.vram_pages = 0;
            }
            f.page_tab = static_cast<int32_t *>(tk(b_ptab));
            f.dev_i32  = static_cast<int32_t *>(tk(b_i32));
            f.dev_nsel = static_cast<int32_t *>(tk((uint64_t) Tc_ * sizeof(int32_t)));
            const uint64_t cpos = sizeof(int32_t) * 3u * (uint64_t) n_s_ * (uint64_t) opt_.n_ctx;
            f.cell_pos = static_cast<int32_t *>(tk(cpos));
            ops_->fill(f.L, f.cell_pos, 0, (size_t) cpos);
            f.dev_f32  = static_cast<float *>(tk(b_f32));
            if (f_.dev_gm != nullptr) {
                f.dev_gm = static_cast<q4a_mm_gm *>(tk(3ull * hp.n_expert * sizeof(q4a_mm_gm)));
            }
            if (f_.kraw != nullptr) {
                f.kraw = static_cast<uint8_t *>(tk(kraw_slot_ * (uint64_t) n_s_));
                ops_->fill(f.L, f.kraw, 0, (size_t) (kraw_slot_ * (uint64_t) n_s_));
            }
            q4_dev_forward_bind(tp_plan_.rank_hp, Tc_, opt_.n_ctx, mtp_,
                                static_cast<float *>(tk(b_arena * sizeof(float))), f.buf, compact_moe_);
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
        int n_attn_sh = 0, n_moe_ff = 0;
        for (uint8_t x : tp_plan_.tp_attn) {
            n_attn_sh += x != 0 ? 1 : 0;
        }
        for (uint8_t x : tp_plan_.tp_moe_ff) {
            n_moe_ff += x != 0 ? 1 : 0;
        }
        split_note_ = "; tensor parallel x" + std::to_string(tp_n_) + ": GDN " +
                      (tp_plan_.tp_gdn ? "sharded" : "replicated") + ", attn " + std::to_string(n_attn_sh) + "/" +
                      std::to_string(attn_layers_.size() + (tp_plan_.tp_mtp ? mtp_layers_.size() : 0)) +
                      " sharded, MoE " + (n_moe_ff > 0 ? "n_ff-sharded" : "expert-parallel") +
                      (tp_plan_.tp_head ? ", head vocab-sharded" : "") +
                      (tp_plan_.tp_mtp ? ", MTP sharded" : "");
        for (int d = 0; d < tp_n_; ++d) {
            split_note_ += ", device " + std::to_string(d) + " (" + fmt_mib(tp_plan_.dev_bytes[(size_t) d]) + ")";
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

    // Allocates per-part snapshot buffers for zero-replay speculative verify (verify_commit): GDN scan inputs
    // (v_gdn_{x,beta,g}) + per-token conv snapshots, PLE history snapshots, and last_h residual snapshots.
    void setup_fast_verify() {
        fast_verify_ok_ = false;
        const q4::hparams & hp = m_.hp();
        if (!mtp_ || opt_.repeatable || std::getenv("MAYA_Q4_NO_FAST_VERIFY") != nullptr || !rp_on_dev() ||
            !f_.gdn_fast || !f_.ple_fast || !f_.head_fast || !f_.attn_fast || hp.ssm_d_state != 128 ||
            hp.ssm_d_conv < 1 || hp.ssm_d_conv > 8 || (hp.n_embd & 7) != 0) {
            return;
        }
        bool any_qsa = false;
        for (int p = 0; p < n_parts(); ++p) {
            const q4_fwd &      f   = pf(p);
            const q4::hparams & rhp = f.hp_ov != nullptr ? *f.hp_ov : hp;
            const q4w_views &   rv  = f.dev_ov != nullptr ? *f.dev_ov : plan_.dev;
            for (int32_t il : gdn_layers_) {
                if (tp_n_ <= 1 && part_of(il) != p) {
                    continue;
                }
                if ((size_t) il >= rv.layers.size()) {
                    return;
                }
                const q4w_layer & L     = rv.layers[(size_t) il];
                const bool        ba_ok = L.ba.data == nullptr && L.beta.data != nullptr && L.alpha.data != nullptr &&
                                          (L.beta.type == q4::T_F16 || L.beta.type == q4::T_F32) &&
                                          L.alpha.type == L.beta.type && L.beta.n_in == (int32_t) rhp.n_embd &&
                                          L.beta.n_out == (int32_t) rhp.ssm_dt_rank &&
                                          L.alpha.n_in == (int32_t) rhp.n_embd &&
                                          L.alpha.n_out == (int32_t) rhp.ssm_dt_rank;
                if (!ba_ok) {
                    return;
                }
            }
            for (size_t il = 0; il < rv.layers.size(); ++il) {
                if (rv.layers[il].ple && rv.layers[il].ple_norm_conv.n != (int64_t) hp.hc_dim()) {
                    return;
                }
                if (rv.layers[il].qsa) {
                    any_qsa = true;
                }
            }
        }
        if (any_qsa && f_.kraw == nullptr) {
            return;
        }
        v_step_h_.alloc(*ops_, sizeof(q4_step));
        std::memset(v_step_h_.ptr, 0, sizeof(q4_step));
        v_step_dev_.assign((size_t) n_parts(), nullptr);
        for (int p = 0; p < n_parts(); ++p) {
            q4_fwd &            f   = pf(p);
            const int           dv  = f.L.dev;
            const q4::hparams & rhp = f.hp_ov != nullptr ? *f.hp_ov : hp;
            v_step_dev_[(size_t) p] = static_cast<uint8_t *>(take_on(dv, sizeof(q4_step)));
            f.v_gdn_x.assign(hp.n_layer, nullptr);
            f.v_gdn_beta.assign(hp.n_layer, nullptr);
            f.v_gdn_g.assign(hp.n_layer, nullptr);
            f.v_gdn_conv.assign(hp.n_layer, nullptr);
            const uint64_t cd = (uint64_t) rhp.gdn_conv_dim();
            const uint64_t hv = (uint64_t) rhp.ssm_dt_rank;
            const uint64_t cf = rhp.gdn_conv_state_floats();
            for (int32_t il : gdn_layers_) {
                if (tp_n_ <= 1 && part_of(il) != p) {
                    continue;
                }
                f.v_gdn_x[(size_t) il]    = static_cast<float *>(take_on(dv, 8ull * cd * sizeof(float)));
                f.v_gdn_beta[(size_t) il] = static_cast<float *>(take_on(dv, 8ull * hv * sizeof(float)));
                f.v_gdn_g[(size_t) il]    = static_cast<float *>(take_on(dv, 8ull * hv * sizeof(float)));
                if (cf > 0) {
                    f.v_gdn_conv[(size_t) il] = static_cast<float *>(take_on(dv, 7ull * cf * sizeof(float)));
                }
            }
            if (sl_.ple_hist != q4_none && hp.ple_state_floats() > 0 && (tp_n_ > 1 || ple_part_ == p)) {
                f.v_ple_hist = static_cast<float *>(take_on(dv, 7ull * hp.ple_state_floats() * sizeof(float)));
            }
            if ((f.last || f.tp_mtp) && sl_.last_h != q4_none) {
                f.v_res = static_cast<float *>(take_on(dv, 7ull * hp.hc_dim() * sizeof(float)));
            }
            f.v_ready = true;
        }
        fast_verify_ok_ = true;
    }

    // Restore points on the device when the MTP block drafts: a drafting round takes one before its verify step and
    // restores it on a rejected draft, a device-to-device copy of the slot (tens of MB) instead of two trips over
    // PCIe. MAYA_Q4_RP_HOST=1 keeps them on the host.
    bool rp_on_dev() const { return mtp_ && std::getenv("MAYA_Q4_RP_HOST") == nullptr; }

    // the step record to the device: for short decode/verify/draft steps (T <= 8), upload only the active slices each
    // part actually reads (header+tok, pin, rope, new rope_pool, embd on part 0 / MTP last part, ple on ple_part_,
    // out on last part) instead of the full T_cap-padded [0..off_embd) and tail areas.
    void put_rec(const uint8_t * rec, const q4_step & st, int part = -1, bool is_draft = false) {
        const q4_step_layout & L = builder_->layout();
        const int              lp = last_part();
        for (int p = 0; p < n_parts(); ++p) {
            if (part >= 0 && p != part) {
                continue;
            }
            const q4_fwd & f = pf(p);
            if ((!opt_.repeatable && L.dims.T_cap > 1) || (st.T <= 8 && L.dims.T_cap > 8)) {
                const auto cp = [&](uint64_t off, uint64_t n) {
                    if (n > 0) {
                        ops_->copy(f.L, f.rec + off, rec + off, (size_t) n);
                    }
                };
                cp(0, (uint64_t) L.off_tok + (uint64_t) st.T * 4u);
                cp(L.off_pin, (uint64_t) st.T * 16u);
                cp(L.off_rope, (uint64_t) st.T * (uint64_t) L.dims.n_rot * 4u);
                if (st.n_pools > st.pool0) {
                    cp(L.off_rope_pool, (uint64_t) (st.n_pools - st.pool0) * (uint64_t) L.dims.n_rot * 4u);
                }
                if (L.dims.embd && (tp_n_ > 1 || p == 0 || (mtp_ && p == lp))) {
                    cp(L.off_embd, (uint64_t) st.T * (uint64_t) L.dims.n_embd * 4u);
                }
                if (L.dims.ple && !is_draft && (tp_n_ > 1 || p == ple_part_)) {
                    cp(L.off_ple, (uint64_t) st.T * (uint64_t) L.dims.n_embd * 4u);
                }
                if (st.n_out > 0 && (p == lp || (tp_n_ > 1 && tp_plan_.tp_head))) {
                    cp(L.off_out, (uint64_t) st.n_out * 4u);
                }
                if (L.dims.mtp && (st.flags & q4_step_mtp) != 0) {
                    cp(L.off_mtp_h, (uint64_t) L.dims.hc_dim * 4u);
                }
            } else {
                for (const q4_step_range & r : q4_step_used(L, st.T)) {
                    if (r.bytes > 0) {
                        ops_->copy(f.L, f.rec + r.off, rec + r.off, (size_t) r.bytes);
                    }
                }
            }
        }
    }

    int32_t qsa_bucket(int32_t n_pools) const {
        const q4::hparams & hp = m_.hp();
        if (hp.kpool <= 0) {
            return 0;
        }
        const int32_t max_top = (int32_t) (hp.indexer_top_k / hp.kpool);
        if (n_pools <= max_top) {
            return 0;
        }
        const int32_t ctx_pools = (int32_t) (opt_.n_ctx / hp.kpool);
        int32_t       mp        = 1024;
        while (mp < n_pools && mp < ctx_pools) {
            mp <<= 1;
        }
        return mp > ctx_pools ? ctx_pools : mp;
    }

    void clear_graphs() {
        for (auto & kv : step_graphs_) {
            if (kv.second >= 0) {
                try {
                    ops_->graph_free(kv.second);
                } catch (...) {
                }
            }
        }
        step_graphs_.clear();
        step_graph_sites_.clear();
        for (auto & kv : draft_graphs_) {
            if (kv.second >= 0) {
                try {
                    ops_->graph_free(kv.second);
                } catch (...) {
                }
            }
        }
        draft_graphs_.clear();
        draft_graph_sites_.clear();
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
        graph_scratch_gen_ = ops_->scratch_gen();
    }

    void check_graph_gen() {
        if (ops_->scratch_gen() != graph_scratch_gen_) {
            clear_graphs();
        }
    }

    void read_logits(float * dst, int32_t n_out, bool & synced_last) {
        const int64_t V = info_.n_vocab;
        if (tp_n_ > 1 && tp_plan_.tp_head) {
            const int64_t vr    = pf(0).tp_vn;
            const size_t  chunk = (size_t) ((uint64_t) n_out * (uint64_t) vr) * sizeof(float);
            if (logits_h_.ptr != nullptr && n_out <= logits_h_cap_) {
                float * hb = logits_h_.as<float>();
                for (int p = 0; p < n_parts(); ++p) {
                    ops_->copy(pf(p).L, hb + (size_t) p * (size_t) n_out * (size_t) vr, pf(p).logits, chunk);
                }
                sync_all();
                if (n_out == 1) {
                    std::memcpy(dst, hb, (size_t) V * sizeof(float));
                } else {
                    for (int32_t r = 0; r < n_out; ++r) {
                        for (int p = 0; p < n_parts(); ++p) {
                            std::memcpy(dst + (size_t) r * (size_t) V + (size_t) pf(p).tp_v0,
                                        hb + ((size_t) p * (size_t) n_out + (size_t) r) * (size_t) vr,
                                        (size_t) vr * sizeof(float));
                        }
                    }
                }
                synced_last = true;
            } else {
                for (int32_t r = 0; r < n_out; ++r) {
                    for (int p = 0; p < n_parts(); ++p) {
                        ops_->copy(pf(p).L, dst + (size_t) r * (size_t) V + (size_t) pf(p).tp_v0,
                                   pf(p).logits + (size_t) r * (size_t) vr, (size_t) vr * sizeof(float));
                    }
                }
                sync_all();
                synced_last = true;
            }
            return;
        }
        const size_t bytes = (size_t) ((uint64_t) n_out * (uint64_t) V) * sizeof(float);
        if (logits_h_.ptr != nullptr && n_out <= logits_h_cap_) {
            ops_->copy(flast().L, logits_h_.ptr, flast().logits, bytes);
            ops_->sync(flast().L);
            std::memcpy(dst, logits_h_.ptr, bytes);
            synced_last = true;
        } else {
            ops_->copy(flast().L, dst, flast().logits, bytes);
        }
    }

    // Pre-capture decode and MTP verify graphs (qmp == 0) at backend startup with zero GPU execution, so the first
    // timed verify steps never pay cudaGraphInstantiate latency spikes (which would skew spec_decoder's timing EMA).
    void precapture_graphs() {
        if (!use_graphs_) {
            return;
        }
        sync_all();
        const q4_step_layout & L       = builder_->layout();
        const int32_t          max_t   = std::min<int32_t>(8, Tc_);
        const auto             cap_one = [&](int p, int32_t T, int32_t n_out) {
            const bool           has_head = p == last_part() || (tp_n_ > 1 && tp_plan_.tp_head);
            const step_graph_key key{p, T, has_head ? n_out : 0, 0, 0};
            if (step_graphs_.find(key) != step_graphs_.end()) {
                return;
            }
            q4_step st{};
            st.T             = T;
            st.n_out         = n_out;
            st.n_pools       = 0;
            st.pool0         = 0;
            st.flags         = q4_step_tok_rows;
            st.off_rope      = L.off_rope;
            st.off_rope_pool = L.off_rope_pool;
            st.off_embd      = L.off_embd;
            st.off_ple       = L.off_ple;
            q4_fwd & f       = pf(p);
            ops_->graph_begin(f.L);
            try {
                if (tp_n_ == 2) {
                    step_graph_sites_[key] = q4_dev_forward_step_tp_rank(f, st);
                } else {
                    q4_dev_forward_step(f, st);
                }
                step_graphs_[key] = ops_->graph_end(f.L);
            } catch (...) {
                try {
                    (void) ops_->graph_end(f.L);
                } catch (...) {
                }
                throw;
            }
        };
        try {
            for (int p = 0; p < n_parts(); ++p) {
                cap_one(p, 1, std::min<int32_t>(1, out_cap_));
            }
            if (mtp_) {
                for (int32_t T = 2; T <= max_t; ++T) {
                    const int32_t no = std::min<int32_t>(T, out_cap_);
                    for (int p = 0; p < n_parts(); ++p) {
                        cap_one(p, T, no);
                    }
                    if (T <= 4 && out_cap_ >= 1) {
                        if (tp_n_ == 2 && tp_plan_.tp_head) {
                            for (int p = 0; p < n_parts(); ++p) {
                                cap_one(p, T, 1);
                            }
                        } else {
                            cap_one(last_part(), T, 1);
                        }
                    }
                }
                // Pre-capture sharded TP=2 MTP draft graphs (parity 0 and 1, qmp == 0).
                if (tp_n_ == 2 && tp_plan_.tp_mtp && tp_plan_.tp_head && ops_->head_built() &&
                    !draft_top_dev_.empty() && std::getenv("MAYA_Q4_NO_DRAFT_PICK") == nullptr) {
                    q4_step st{};
                    st.T             = 1;
                    st.n_out         = 1;
                    st.n_pools       = 0;
                    st.pool0         = 0;
                    st.flags         = q4_step_tok_rows;
                    st.off_rope      = L.off_rope;
                    st.off_rope_pool = L.off_rope_pool;
                    st.off_embd      = L.off_embd;
                    st.off_ple       = L.off_ple;
                    const int32_t k_top = (int32_t) std::min<int64_t>(Q4A_DRAFT_K, pf(0).tp_vn);
                    for (int32_t par = 0; par < 2; ++par) {
                        for (int p = 0; p < 2; ++p) {
                            q4_fwd &              f = pf(p);
                            const draft_graph_key key{p, par, 0, 0};
                            q4a_head              da{};
                            da.logits  = f.logits;
                            da.n_vocab = f.tp_vn;
                            da.k       = k_top;
                            da.id_off  = f.tp_v0;
                            da.top_out = draft_top_dev_[(size_t) p];
                            ops_->graph_begin(f.L);
                            try {
                                draft_graph_sites_[key] = q4_dev_mtp_step_tp_rank(
                                    f, st, q4_dev_mtp_h(f, par), q4_dev_mtp_h(f, par ^ 1));
                                ops_->draft_pick(f.L, da);
                                draft_graphs_[key] = ops_->graph_end(f.L);
                            } catch (...) {
                                try {
                                    (void) ops_->graph_end(f.L);
                                } catch (...) {
                                }
                                throw;
                            }
                        }
                    }
                } else if (ops_->head_built() && draft_dev_ != nullptr &&
                           std::getenv("MAYA_Q4_NO_DRAFT_PICK") == nullptr) {
                    // Pre-capture 1-GPU / layer-split MTP draft graphs (parity 0 and 1, qmp == 0) so the first
                    // drafting round never incurs cudaGraphCapture/Instantiate latency spikes.
                    const int PL = last_part();
                    q4_fwd &  FL = pf(PL);
                    q4_step   st{};
                    st.T             = 1;
                    st.n_out         = 1;
                    st.n_pools       = 0;
                    st.pool0         = 0;
                    st.flags         = q4_step_tok_rows;
                    st.off_rope      = L.off_rope;
                    st.off_rope_pool = L.off_rope_pool;
                    st.off_embd      = L.off_embd;
                    st.off_ple       = L.off_ple;
                    q4a_head da{};
                    da.logits  = FL.logits;
                    da.n_vocab = (int32_t) m_.hp().n_vocab;
                    da.k       = (int32_t) std::min<int64_t>(Q4A_DRAFT_K, m_.hp().n_vocab);
                    da.p_min   = 0.0f;
                    da.i       = 0;
                    da.n_max   = 1;
                    da.stop    = &draft_dev_->stop;
                    da.tokens  = &draft_dev_->tok;
                    da.p_top   = &draft_dev_->p_top;
                    for (int32_t par = 0; par < 2; ++par) {
                        const draft_graph_key key{PL, par, 0, 0u};
                        ops_->graph_begin(FL.L);
                        try {
                            q4_dev_mtp_step(FL, st, q4_dev_mtp_h(FL, par), q4_dev_mtp_h(FL, par ^ 1));
                            ops_->draft_pick(FL.L, da);
                            draft_graphs_[key] = ops_->graph_end(FL.L);
                        } catch (...) {
                            try {
                                (void) ops_->graph_end(FL.L);
                            } catch (...) {
                            }
                            throw;
                        }
                    }
                }
            }
            graph_scratch_gen_ = ops_->scratch_gen();
        } catch (...) {
            use_graphs_ = false;
            clear_graphs();
        }
    }

    // a step over the parts in layer order: each part's layers (captured as a CUDA graph per part for decode/verify
    // T <= 8 when graphs are active), the residual over to the next part's device between graphs
    void run_step(const q4_step & st, int32_t steer_mask = 0) {
        const bool ablate_cap = (steer_mask & 2) != 0 && q4::ablate_capture_on();
        if (tp_n_ > 1) {
            const bool can_graph = tp_n_ == 2 && use_graphs_ && !ablate_cap && f_.tp_ar_data != nullptr &&
                                   tap_ids_.empty() && f_.b_slot.empty() && st.T >= 1 && st.T <= 8;
            if (can_graph) {
                check_graph_gen();
                const int32_t        qmp = qsa_bucket(st.n_pools);
                const step_graph_key k0{0, st.T, st.n_out, qmp, steer_mask};
                const step_graph_key k1{1, st.T, tp_plan_.tp_head ? st.n_out : 0, qmp, steer_mask};
                auto                 it0 = step_graphs_.find(k0);
                auto                 it1 = step_graphs_.find(k1);
                if (it0 != step_graphs_.end() && it1 != step_graphs_.end() && it0->second >= 0 && it1->second >= 0) {
                    const uint32_t sites = step_graph_sites_[k0];
                    ops_->graph_launch(pf(0).L, it0->second);
                    ops_->graph_launch(pf(1).L, it1->second);
                    tp_ar_seq_ += sites;
                    return;
                }
                if (it0 != step_graphs_.end() && it1 != step_graphs_.end() && it0->second < 0 && it1->second < 0) {
                    uint32_t s0 = 0, s1 = 0;
                    int      g0 = -1, g1 = -1;
                    try {
                        ops_->graph_begin(pf(0).L);
                        s0 = q4_dev_forward_step_tp_rank(pf(0), st);
                        g0 = ops_->graph_end(pf(0).L);
                        ops_->graph_begin(pf(1).L);
                        s1 = q4_dev_forward_step_tp_rank(pf(1), st);
                        g1 = ops_->graph_end(pf(1).L);
                        if (s0 != s1) {
                            throw error("TP=2 graph capture: AllReduce site count mismatch");
                        }
                    } catch (...) {
                        try { (void) ops_->graph_end(pf(0).L); } catch (...) {}
                        try { (void) ops_->graph_end(pf(1).L); } catch (...) {}
                        if (g0 >= 0) ops_->graph_free(g0);
                        if (g1 >= 0) ops_->graph_free(g1);
                        use_graphs_ = false;
                        clear_graphs();
                        throw;
                    }
                    it0->second           = g0;
                    it1->second           = g1;
                    step_graph_sites_[k0] = s0;
                    step_graph_sites_[k1] = s1;
                    ops_->graph_launch(pf(0).L, g0);
                    ops_->graph_launch(pf(1).L, g1);
                    tp_ar_seq_ += s0;
                    return;
                }
                std::vector<q4_fwd *> ranks((size_t) n_parts());
                for (int p = 0; p < n_parts(); ++p) {
                    ranks[(size_t) p] = &pf(p);
                }
                q4_dev_forward_step_tp(ranks, st);
                check_graph_gen();
                step_graphs_[k0] = -1;
                step_graphs_[k1] = -1;
                return;
            }
            std::vector<q4_fwd *> ranks((size_t) n_parts());
            for (int p = 0; p < n_parts(); ++p) {
                ranks[(size_t) p] = &pf(p);
            }
            q4_dev_forward_step_tp(ranks, st);
            if (use_graphs_) {
                check_graph_gen();
            }
            return;
        }
        const bool can_graph = use_graphs_ && !ablate_cap && tap_ids_.empty() && f_.b_slot.empty() && st.T >= 1 &&
                               st.T <= 8 && (st.flags & q4_step_window) == 0;
        if (can_graph) {
            check_graph_gen();
        }
        if (!can_graph && graphs_ && !ablate_cap && n_parts() == 1 && tap_ids_.empty() && f_.b_slot.empty() &&
            st.T >= 1 && st.T <= 8 && !f_.host_sel && !f_.droute && f_.helpers.empty() && (steer_mask & 1) == 0) {
            const uint64_t key = (uint64_t) (uint32_t) st.T | (uint64_t) (uint32_t) st.n_out << 8 |
                                 (uint64_t) (uint32_t) st.flags << 16 | (uint64_t) (uint32_t) st.slot << 32 |
                                 ((steer_mask & 2) != 0 ? 1ull << 63 : 0ull);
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
            return;
        }
        const int32_t qmp = can_graph ? qsa_bucket(st.n_pools) : 0;
        for (int p = 0; p < n_parts(); ++p) {
            q4_fwd & f = pf(p);
            if (p > 0) {
                q4_fwd & prev = pf(p - 1);
                ops_->copy_peer(f.L.dev, q4_dev_res(f), prev.L.dev, q4_dev_res(prev),
                                (size_t) st.T * (size_t) m_.hp().hc_dim() * sizeof(float));
            }
            if (can_graph) {
                const step_graph_key key{p, st.T, p == last_part() ? st.n_out : 0, qmp, steer_mask};
                auto                 it = step_graphs_.find(key);
                if (it == step_graphs_.end()) {
                    q4_dev_forward_step(f, st);
                    check_graph_gen();
                    step_graphs_[key] = -1;  // warmed up
                } else if (it->second < 0) {
                    ops_->graph_begin(f.L);
                    try {
                        q4_dev_forward_step(f, st);
                        it->second = ops_->graph_end(f.L);
                    } catch (...) {
                        try {
                            (void) ops_->graph_end(f.L);
                        } catch (...) {
                        }
                        use_graphs_ = false;
                        clear_graphs();
                        throw;
                    }
                    ops_->graph_launch(f.L, it->second);
                } else {
                    ops_->graph_launch(f.L, it->second);
                }
            } else {
                q4_dev_forward_step(f, st);
                if (use_graphs_) {
                    check_graph_gen();
                }
            }
        }
    }

    void run_mtp_step_gguf(const q4_step & st, int parity) {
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

    // One placement attempt: the memory plan (extra: bytes left free beyond opt_.vram_reserve, 0 for the first),
    // the weights' upload, the expert tiers and every buffer the step reads, into f_ (and split/TP parts or helpers).
    // Throws when the device refuses an allocation; unplace() then gives back what the attempt took.
    q4_mem_split place(const q4_step_layout & lay, uint64_t kv_bytes, uint64_t kv_ram_bytes, uint64_t b_arena,
                       uint64_t b_state, uint64_t b_ptab, uint64_t b_i32, uint64_t b_f32, uint64_t b_logit,
                       int64_t v_shard, const q4_dev_info & di, const q4_mem_knobs & knobs, bool want_hc_fuse,
                       uint64_t extra) {
        const q4::hparams & hp  = m_.hp();
        const q4::hparams & rhp = tp_n_ > 1 ? tp_plan_.rank_hp : hp;
        const int64_t       k0  = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const uint64_t      cpos = sizeof(int32_t) * 3u * (uint64_t) n_s_ * (uint64_t) opt_.n_ctx;

        // weights on device 0 (the token embedding stays on the host: its rows come in the record); the routed
        // experts that do not fit VRAM in RAM or on the drive (q4_dev_tiers.h), the KV pages in RAM from 64K up
        q4_mem_split ms;
        bool         split = false;
        if (tp_n_ <= 1) {
            q4w_options wo;
            wo.mtp        = mtp_;
            wo.embd       = 0;
            wo.backend    = di.backend;
            wo.pack_hc_i8 = want_hc_fuse && std::getenv("MAYA_Q4_NO_HC_I8") == nullptr;
            const q4_mem_need need = dev_need(m_, lay.bytes, kv_bytes);
            if (extra == 0) {
                split = plan_split(m_, wo, need, knobs, opt_);  // several devices, every weight in VRAM
            }
            if (split) {
                win_cap_ = 0;  // verify_window is single-device only
            } else {
                ms = q4_mem_plan(m_, wo, di, opt_.vram_reserve + extra, opt_.ram_experts, need, knobs, plan_);
            }
            try {
                q4w_upload(*ops_, plan_);
            } catch (const std::exception & e) {
                throw error(std::string("GPU backend: while placing the weights: ") + e.what() +
                            " - a shorter --max-context, --kv q8 or more --reserve-gb leaves the card the room");
            }
            {
                const scoped_numa_pin numa_pin(split ? std::vector<int>{} : query_local_phys_cpus(di.pci));
                tiers_.reset(new q4_expert_tiers(*ops_, plan_, Tc_, ms.hot, opt_.lane_threads, UINT64_MAX,
                                                 opt_.direct_io || knobs.direct_io));
            }
            tiers_->profile_out = knobs.profile_out;
            if (!ms.profile_counts.empty()) {
                tiers_->set_profile_prior(knobs.profile, ms.profile_counts);
            }
            f_.host_sel = tiers_->has_drive() || !tiers_->profile_out.empty();
        }

        // the raw indexer keys' rows (see above), now that the plan names the QSA layers
        const q4w_views & views0  = tp_n_ > 1 ? tp_plan_.views[0] : plan_.dev;
        uint64_t          kraw_at = 0;
        kraw_off_.assign(hp.n_layer_all, q4_none);
        for (size_t il = 0; il < kraw_off_.size() && il < views0.layers.size(); ++il) {
            if (!views0.layers[il].qsa) {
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
        f_.fast      = fast_mask_;
        f_.prefill   = prefill_mode_;
        if (tp_n_ > 1) {
            f_.hp_ov     = &tp_plan_.rank_hp;
            f_.dev_ov    = &tp_plan_.views[0];
            f_.tp_exps   = &tp_plan_.exps[0];
            f_.tp_rank   = 0;
            f_.tp_n      = tp_n_;
            f_.tp_gdn    = tp_plan_.tp_gdn;
            f_.tp_attn   = tp_plan_.tp_attn;
            f_.tp_moe_ff = tp_plan_.tp_moe_ff;
            f_.tp_head   = tp_plan_.tp_head;
            f_.tp_mtp    = tp_plan_.tp_mtp;
            f_.tp_v0     = 0;
            f_.tp_vn     = tp_plan_.tp_head ? (int32_t) v_shard : 0;
            f_.tp_peer   = static_cast<float *>(take((uint64_t) Tc_ * (uint64_t) hp.n_embd * sizeof(float), "the TP peer buffer"));
            if (tp_n_ == 2 && ops_->tp_ar2_built() && std::getenv("MAYA_Q4_NO_TP_AR2") == nullptr) {
                tp_ar_stride_           = ((uint32_t) (8u * hp.n_embd) + 31u) & ~31u;
                const size_t data_bytes = (size_t) (4u * tp_ar_stride_) * sizeof(float);
                const size_t flag_bytes = 4u * 32u * sizeof(uint32_t);  // 4 flags, each on its own 128B cache line
                tp_ar_mem_              = ops_->alloc(0, data_bytes + flag_bytes, q4_mem::host_mapped);
                mapped_allocs_.emplace_back(0, tp_ar_mem_);
                std::memset(tp_ar_mem_, 0, data_bytes + flag_bytes);
                f_.tp_ar_data   = static_cast<float *>(tp_ar_mem_);
                f_.tp_ar_flags  = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(tp_ar_mem_) + data_bytes);
                f_.tp_ar_stride = tp_ar_stride_;
            }
        }
        f_.L           = L_;
        f_.T_cap       = Tc_;
        f_.n_ctx       = (int32_t) opt_.n_ctx;
        f_.max_pages   = max_pg_;
        f_.n_slots     = n_s_;
        f_.mtp         = mtp_;
        f_.tiers       = tiers_.get();
        f_.rec         = static_cast<uint8_t *>(take(lay.bytes, "the step record"));
        b_steps_cap_   = out_cap_;
        f_.b_steps     = static_cast<uint8_t *>(take((uint64_t) b_steps_cap_ * q4_step_header_bytes, "the batched step records"));
        f_.b_steps_cap = b_steps_cap_;
        f_.state       = static_cast<uint8_t *>(take(b_state, "the sequences' state"));
        ops_->fill(L_, f_.state, 0, (size_t) b_state);
        if (rp_on_dev()) {  // a sequence's newest restore point on the device (rp_take)
            for (int32_t s = 0; s < n_s_; ++s) {
                rp_dev_.push_back(static_cast<uint8_t *>(take(sl_.slot_bytes, "the device restore points")));
            }
            rp_dev_id_.assign((size_t) n_s_, -1);
        }
        if (win_cap_ >= 2 && tp_n_ <= 1 && !split) {
            const uint64_t b_win = sl_.slot_bytes * (uint64_t) (win_cap_ - 1);
            f_.win               = static_cast<uint8_t *>(take(b_win, "the verify window snapshots"));
            ops_->fill(L_, f_.win, 0, (size_t) b_win);
        }
        if (kl_.page_bytes > 0) {
            if (kv_stream_) {
                if (tiers_ != nullptr) {
                    f_.pages     = static_cast<uint8_t *>(ms.kv_ram ? tiers_->map_alloc(kv_bytes) : take(kv_bytes, "the KV pages"));
                    f_.pages_ram = static_cast<uint8_t *>(tiers_->map_alloc(kv_ram_bytes));
                } else {
                    f_.pages = static_cast<uint8_t *>(take(kv_bytes, "the KV pages"));
                    void * pr = ops_->alloc(0, (size_t) kv_ram_bytes, q4_mem::host_mapped);
                    mapped_allocs_.emplace_back(0, pr);
                    f_.pages_ram = static_cast<uint8_t *>(pr);
                }
                f_.vram_pages  = kv_vram_pg_;
                kv_host_bytes_ = kv_ram_bytes + (ms.kv_ram ? kv_bytes : 0);
            } else {
                f_.pages       = static_cast<uint8_t *>(ms.kv_ram && tiers_ != nullptr ? tiers_->map_alloc(kv_bytes)
                                                                                       : take(kv_bytes, "the KV pages"));
                f_.pages_ram   = nullptr;
                f_.vram_pages  = 0;
                kv_host_bytes_ = ms.kv_ram ? kv_bytes : 0;
            }
        }
        f_.page_tab = static_cast<int32_t *>(take(b_ptab, "the KV page table"));
        upload_pages(true);
        f_.dev_i32  = static_cast<int32_t *>(take(b_i32, "the step's expert columns"));
        f_.dev_nsel = static_cast<int32_t *>(take((uint64_t) Tc_ * sizeof(int32_t), "the QSA selection counts"));
        f_.cell_pos = static_cast<int32_t *>(take(cpos, "the sequences' cell positions"));
        ops_->fill(L_, f_.cell_pos, 0, (size_t) cpos);
        f_.dev_f32  = static_cast<float *>(take(b_f32, "the step's routing weights"));
        if (ops_->mm_group_built()) {  // an MoE layer's grouped EXL3 matrices: gate, up and down of every expert
            f_.dev_gm = static_cast<q4a_mm_gm *>(take(3ull * hp.n_expert * sizeof(q4a_mm_gm), "the grouped expert table"));
            f_.group  = std::getenv("MAYA_Q4_NO_GROUP") == nullptr;
        }
        // the device router (q4_fwd::droute): not with a drive tier (its ring is filled from the host) or expert
        // groups (routed on the host)
        const uint32_t n_lay_cnt = tp_n_ > 1 ? (mtp_ ? hp.n_layer_all : hp.n_layer) : plan_.n_planned;
        if (tp_n_ > 1) {
            f_.dev_counts = static_cast<uint32_t *>(take((uint64_t) n_lay_cnt * hp.n_expert * sizeof(uint32_t), "the routing counts"));
            ops_->fill(L_, f_.dev_counts, 0, (size_t) n_lay_cnt * hp.n_expert * sizeof(uint32_t));
            f_.droute = false;  // TP uses fused moe_exl3_fast (T <= 8) or moe_host (prefill / GGUF)
        } else if (f_.dev_gm != nullptr && ops_->route_built() && hp.n_expert_groups <= 1 &&
                   (tiers_ == nullptr || tiers_->n_file() == 0)) {
            f_.dev_sel    = static_cast<int32_t *>(take(64 * sizeof(int32_t), "the device router selection"));
            f_.dev_gn     = static_cast<int32_t *>(take(4 * sizeof(int32_t), "the device router counts"));
            f_.dev_counts = static_cast<uint32_t *>(take((uint64_t) n_lay_cnt * hp.n_expert * sizeof(uint32_t), "the routing counts"));
            ops_->fill(L_, f_.dev_counts, 0, (size_t) n_lay_cnt * hp.n_expert * sizeof(uint32_t));
            f_.droute = f_.group && std::getenv("MAYA_Q4_HOST_ROUTE") == nullptr;
        }
        if (want_hc_fuse) {
            if (tp_n_ <= 1) {
                repack_hc_up();
            }
            f_.hc_fused = true;
        }
        f_.exl3_fast = !opt_.repeatable && ops_->exl3_fast_built() && std::getenv("MAYA_Q4_NO_EXL3_FAST") == nullptr;
        f_.moe_fast  = !opt_.repeatable && ops_->moe_exl3_fast_built() && std::getenv("MAYA_Q4_NO_MOE_FAST") == nullptr;
        f_.gdn_fast  = !opt_.repeatable && ops_->gdn_fast_built() && std::getenv("MAYA_Q4_NO_GDN_FAST") == nullptr;
        f_.attn_fast = !opt_.repeatable && ops_->attn_fast_built() && std::getenv("MAYA_Q4_NO_ATTN_FAST") == nullptr;
        f_.ple_fast  = !opt_.repeatable && ops_->ple_built() && std::getenv("MAYA_Q4_NO_PLE_FAST") == nullptr;
        f_.head_fast = !opt_.repeatable && ops_->head_built() && std::getenv("MAYA_Q4_NO_HEAD_FAST") == nullptr;
        f_.logits    = static_cast<float *>(take(b_logit, "the logits rows"));
        float * arena_ptr = static_cast<float *>(take(b_arena * sizeof(float), "the step's scratch"));
        q4_dev_forward_bind(rhp, Tc_, opt_.n_ctx, mtp_, arena_ptr, f_.buf, compact_moe_);
        f_.arena_end = reinterpret_cast<uint8_t *>(arena_ptr + b_arena);
        if (f_.fast != 0 && has_gguf_quant_) {
            fb_->reserve_fast(0, fast_scratch_floats(hp, Tc_, k0));
        }
        ops_->sync(L_);
        if (tp_n_ > 1) {
            setup_tp_parts(lay.bytes, b_arena, b_state, kv_bytes, kv_ram_bytes, b_ptab, b_i32, b_f32, b_logit);
        } else if (split) {
            setup_parts(lay.bytes, b_arena, b_state, kv_bytes, kv_ram_bytes, b_ptab, b_i32, b_f32, b_logit);
        } else {
            setup_helpers(ms);
        }
        if (mtp_) {
            const int lp = last_part();
            draft_dev_   = static_cast<draft_out_t *>(take_on(pf(lp).L.dev, sizeof(draft_out_t)));
            draft_h_.alloc(*ops_, sizeof(draft_out_t));
            if (di.backend == "sycl") {
                draft_scratch_ = static_cast<q4a_top *>(
                    take_on(pf(lp).L.dev, 64u * (uint64_t) Q4A_DRAFT_K * sizeof(q4a_top)));
            }
            if (tp_n_ > 1 && tp_plan_.tp_head) {
                draft_top_dev_.assign((size_t) n_parts(), nullptr);
                for (int p = 0; p < n_parts(); ++p) {
                    draft_top_dev_[(size_t) p] =
                        static_cast<q4a_top *>(take_on(pf(p).L.dev, (uint64_t) Q4A_DRAFT_K * sizeof(q4a_top)));
                }
                draft_top_h_.alloc(*ops_, (size_t) ((uint64_t) n_parts() * (uint64_t) Q4A_DRAFT_K * sizeof(q4a_top)));
            }
            if (sl_.pool.size() > hp.n_layer && sl_.pool[hp.n_layer] != q4_none) {
                pool_save_bytes_ = (uint64_t) hp.kpool * q4_kv_row_bytes(kv_type_, (int32_t) hp.indexer_head_size);
                pool_save_dev_.assign((size_t) n_parts(), nullptr);
                for (int p = 0; p < n_parts(); ++p) {
                    if (p == lp || (tp_n_ > 1 && tp_plan_.tp_mtp)) {
                        pool_save_dev_[(size_t) p] = static_cast<uint8_t *>(take_on(pf(p).L.dev, pool_save_bytes_));
                    }
                }
            }
        }
        if (!opt_.repeatable && ops_->head_built()) {
            const int lp = last_part();
            if (tp_n_ > 1 && tp_plan_.tp_head) {
                greedy_top_dev_.assign((size_t) n_parts(), nullptr);
                for (int p = 0; p < n_parts(); ++p) {
                    greedy_top_dev_[(size_t) p] = static_cast<q4a_top *>(take_on(pf(p).L.dev, 8u * sizeof(q4a_top)));
                }
                greedy_top_h_.alloc(*ops_, (size_t) ((uint64_t) n_parts() * 8u * sizeof(q4a_top)));
            } else {
                greedy_dev_ = static_cast<int32_t *>(take_on(pf(lp).L.dev, 8u * sizeof(int32_t)));
                greedy_h_.alloc(*ops_, 8u * sizeof(int32_t));
            }
        }
        setup_fast_verify();
        ops_->sync(L_);
        return ms;
    }

    // Gives back everything a failed place() took: its device allocations, the expert tiers (their RAM chunks, the
    // drive tier's ring, the KV pages in RAM) and the plan's own device memory. The ops object outlives the attempt,
    // so the next one starts from the device as this one found it.
    void unplace() {
        draft_h_.reset();
        draft_top_h_.reset();
        v_step_h_.reset();
        greedy_h_.reset();
        greedy_top_h_.reset();
        for (void * p : allocs_) {
            try {
                ops_->release(0, p, q4_mem::device);
            } catch (...) {
            }
        }
        allocs_.clear();
        for (const auto & h : helper_allocs_) {
            try {
                ops_->release(h.first, h.second, q4_mem::device);
            } catch (...) {
            }
        }
        helper_allocs_.clear();
        for (const auto & h : mapped_allocs_) {
            try {
                ops_->release(h.first, h.second, q4_mem::host_mapped);
            } catch (...) {
            }
        }
        mapped_allocs_.clear();
        parts_.clear();
        layer_part_.clear();
        ple_part_ = 0;
        split_note_.clear();
        helper_note_.clear();
        rp_dev_.clear();
        rp_dev_id_.clear();
        draft_top_dev_.clear();
        pool_save_dev_.clear();
        v_step_dev_.clear();
        greedy_top_dev_.clear();
        draft_dev_       = nullptr;
        draft_scratch_   = nullptr;
        greedy_dev_      = nullptr;
        pool_save_bytes_ = 0;
        fast_verify_ok_  = false;
        alloc_bytes_     = 0;
        kv_host_bytes_   = 0;
        steer_dev_[0].clear();
        steer_dev_[1].clear();
        steer_set_[0]    = false;
        steer_set_[1]    = false;
        f_               = q4_fwd();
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
        kraw_slot_ = 0;
        pages_ver_ = ~(uint64_t) 0;
    }

    void * take(uint64_t bytes, const char * what = "device buffer") {
        void * p = nullptr;
        try {
            p = ops_->alloc(0, (size_t) std::max<uint64_t>(bytes, 16), q4_mem::device);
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
    q4_fwd &       flast() { return pf(last_part()); }
    int            last_part() const { return tp_n_ > 1 ? 0 : n_parts() - 1; }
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
    // Coalesced byte spans of a slot that part p owns (merging 256-byte alignment padding within part p).
    std::vector<std::pair<uint64_t, uint64_t>> owned_spans(int p) const {
        if (n_parts() <= 1 || tp_n_ > 1) {
            return {{0, sl_.slot_bytes}};
        }
        auto r = owned(p);
        std::sort(r.begin(), r.end());
        std::vector<std::pair<uint64_t, uint64_t>> s;
        for (const auto & rg : r) {
            if (rg.first == q4_none || rg.second == 0) {
                continue;
            }
            if (!s.empty()) {
                const uint64_t prev_end = (s.back().first + s.back().second + 255ull) & ~255ull;
                if (rg.first <= prev_end) {
                    const uint64_t new_end = std::max(s.back().first + s.back().second, rg.first + rg.second);
                    s.back().second        = new_end - s.back().first;
                    continue;
                }
            }
            s.push_back(rg);
        }
        return s;
    }
    void copy_host_fast(uint8_t * dst, const uint8_t * src, size_t n) const {
        if (cpu_pool_ != nullptr && n >= (4ull << 20)) {
            constexpr size_t chunk = 1ull << 20;
            const int64_t    nb    = (int64_t) ((n + chunk - 1) / chunk);
            cpu_pool_->parallel_for(
                nb,
                [&](int64_t b, int64_t e) {
                    const size_t off = (size_t) b * chunk;
                    const size_t end = std::min(n, (size_t) e * chunk);
                    if (end > off) {
                        std::memcpy(dst + off, src + off, end - off);
                    }
                },
                1);
        } else if (n > 0) {
            std::memcpy(dst, src, n);
        }
    }
    void sync_rp_copy() const {
        if (rp_stage_owner_ < 0) {
            return;
        }
        for (int p = 0; p < n_parts(); ++p) {
            ops_->sync(q4_launch{pf(p).L.dev, q4_queue_copy});
        }
        rp_stage_owner_ = -1;
        rp_stage_seq_   = -1;
    }
    // Evict a device-resident restore point on q4_queue_copy using its completion event rp_ev_, overlapping D2H DMA
    // with any in-flight compute kernels on pf(p).L. When rp_take() already started the async D2H into rp_stage_,
    // simply finish waiting on q4_queue_copy and copy into a pre-touched host buffer.
    void slot_image_evict(int32_t seq, std::vector<uint8_t> & out, int32_t rp_id = -1) const {
        const size_t total = (size_t) (tp_n_ > 1 ? sl_.slot_bytes * (uint64_t) n_parts() : sl_.slot_bytes);
        if (rp_stage_.ptr == nullptr && total > 0) {
            rp_stage_.alloc(*ops_, total);
        }
        if (out.capacity() < total && !rp_pool_.empty()) {
            out = std::move(rp_pool_.back());
            rp_pool_.pop_back();
        }
        out.resize(total);
        uint8_t * stg = rp_stage_.as<uint8_t>();
        if (rp_id >= 0 && rp_stage_owner_ == rp_id && rp_stage_seq_ == seq) {
            sync_rp_copy();
            copy_host_fast(out.data(), stg, total);
            return;
        }
        sync_rp_copy();
        if (tp_n_ <= 1 && n_parts() > 1) {
            std::memset(stg, 0, total);
        }
        for (int p = 0; p < n_parts(); ++p) {
            const q4_launch lc{pf(p).L.dev, q4_queue_copy};
            const size_t    ei = (size_t) p * (size_t) n_s_ + (size_t) seq;
            if (ei < rp_ev_.size() && rp_ev_[ei] >= 0) {
                ops_->event_wait(lc, rp_ev_[ei]);
            } else {
                const int tmp_ev = ops_->event_record(pf(p).L);
                ops_->event_wait(lc, tmp_ev);
                ops_->event_free(tmp_ev);
            }
            if (tp_n_ > 1) {
                ops_->copy(lc, stg + (uint64_t) p * sl_.slot_bytes, rp_buf(p, seq), (size_t) sl_.slot_bytes);
            } else {
                for (const auto & rg : owned_spans(p)) {
                    ops_->copy(lc, stg + rg.first, rp_buf(p, seq) + rg.first, (size_t) rg.second);
                }
            }
        }
        for (int p = 0; p < n_parts(); ++p) {
            ops_->sync(q4_launch{pf(p).L.dev, q4_queue_copy});
        }
        copy_host_fast(out.data(), stg, total);
    }
    // A slot as one image of the one-device layout: each part contributes its own coalesced spans. Uses a reusable
    // pinned host staging buffer so GPU->host evictions run at full PCIe DMA bandwidth instead of pageable bounce.
    template <class Src> void slot_image(Src src, std::vector<uint8_t> & out) const {
        sync_rp_copy();
        const size_t total = (size_t) (tp_n_ > 1 ? sl_.slot_bytes * (uint64_t) n_parts() : sl_.slot_bytes);
        if (rp_stage_.ptr == nullptr && total > 0) {
            rp_stage_.alloc(*ops_, total);
        }
        if (out.capacity() < total && !rp_pool_.empty()) {
            out = std::move(rp_pool_.back());
            rp_pool_.pop_back();
        }
        uint8_t * stg = rp_stage_.as<uint8_t>();
        if (tp_n_ > 1) {
            out.resize(total);
            for (int p = 0; p < n_parts(); ++p) {
                ops_->copy(pf(p).L, stg + (uint64_t) p * sl_.slot_bytes, src(p), (size_t) sl_.slot_bytes);
            }
            for (int p = 0; p < n_parts(); ++p) {
                ops_->sync(pf(p).L);
            }
            copy_host_fast(out.data(), stg, total);
            return;
        }
        out.resize(total);
        if (n_parts() > 1) {
            std::memset(stg, 0, total);
        }
        for (int p = 0; p < n_parts(); ++p) {
            for (const auto & rg : owned_spans(p)) {
                ops_->copy(pf(p).L, stg + rg.first, src(p) + rg.first, (size_t) rg.second);
            }
        }
        for (int p = 0; p < n_parts(); ++p) {
            ops_->sync(pf(p).L);
        }
        copy_host_fast(out.data(), stg, total);
    }
    // an image into every part's slot (each part reads its own regions of it)
    void slot_put(int32_t seq, const uint8_t * img) {
        for (int p = 0; p < n_parts(); ++p) {
            const uint8_t * src = tp_n_ > 1 ? (img + (uint64_t) p * sl_.slot_bytes) : img;
            ops_->copy(pf(p).L, slot_ptr_p(p, seq), src, (size_t) sl_.slot_bytes);
        }
    }

    static uint8_t * align16(uint8_t * p) { return (uint8_t *) (((uintptr_t) p + 15) & ~(uintptr_t) 15); }
    uint8_t *        slot_ptr(int32_t s) const { return f_.state + (uint64_t) s * sl_.slot_bytes; }
    uint8_t *        kraw_ptr(int32_t s, int32_t il) const {  // (on the layer's part)
        return pf(part_of(il)).kraw + (uint64_t) s * kraw_slot_ + kraw_off_[(size_t) il];
    }

    void maybe_promote(int64_t n_inputs) {
        if (adapt_every_ <= 0 || tiers_ == nullptr || n_inputs <= 0 || n_inputs >= 512) {
            return;
        }
        const bool    has_profile = !tiers_->profile_in.empty();
        const int32_t base_ev     = has_profile ? std::max<int32_t>(adapt_every_, 64) : adapt_every_;
        const int32_t eff_ev      = recent_cool_ ? std::min<int32_t>(adapt_every_, has_profile ? 16 : 8) : base_ev;
        const bool    prompt_end  = (!has_profile || recent_cool_) && n_inputs >= 16 && n_inputs < 512;
        adapt_ticks_ += n_inputs;
        if (!prompt_end && adapt_ticks_ < eff_ev) {
            return;
        }
        adapt_ticks_ = 0;
        const uint32_t nl = m_.hp().n_layer, ne = m_.hp().n_expert;
        const size_t   n_trunk = (size_t) nl * (size_t) ne;
        const size_t   dev_n   = (size_t) plan_.n_planned * (size_t) ne;
        std::vector<uint32_t> dev_delta(dev_n, 0);
        if (f_.dev_counts != nullptr && dev_n > 0) {
            cnt_tmp_.resize(dev_n);
            ops_->copy(L_, cnt_tmp_.data(), f_.dev_counts, dev_n * sizeof(uint32_t));
            for (size_t i = 0; i < dev_n; ++i) {
                dev_delta[i]       = cnt_tmp_[i] >= prev_dev_counts_[i] ? cnt_tmp_[i] - prev_dev_counts_[i] : 0;
                prev_dev_counts_[i] = cnt_tmp_[i];
            }
        }
        // Snapshot routing counts by current tier BEFORE any swap changes expert_tier_flat_.
        uint64_t d_vram = 0, d_tot = 0;
        if (n_trunk > 0 && expert_tier_flat_.size() == n_trunk) {
            const auto & hc = tiers_->counts();
            for (size_t i = 0; i < n_trunk; ++i) {
                const uint64_t cur = (i < hc.size() ? hc[i] : 0) + (i < prev_dev_counts_.size() ? prev_dev_counts_[i] : 0);
                const uint64_t d   = cur >= prev_tier_counts_[i] ? cur - prev_tier_counts_[i] : 0;
                if (d > 0) {
                    const uint8_t tr = expert_tier_flat_[i];
                    routed_acc_[tr] += d;
                    d_tot += d;
                    if (tr == 0) {
                        d_vram += d;
                    }
                    prev_tier_counts_[i] = cur;
                }
            }
        }
        if (d_tot > 0) {
            if (win_tot_ > 8192u) {
                win_vram_ >>= 1;
                win_tot_ >>= 1;
            }
            win_vram_ += d_vram;
            win_tot_ += d_tot;
        }
        const bool window_cool = d_tot > 0 ? (d_vram * 1000u < d_tot * 955u)
                                           : (win_tot_ > 0 && win_vram_ * 1000u < win_tot_ * 955u);
        const bool cold        = d_tot > 0 ? (d_vram * 1000u < d_tot * 930u)
                                           : (win_tot_ > 0 && win_vram_ * 1000u < win_tot_ * 930u);
        recent_cool_ = window_cool;
        // Protect a loaded general profile from PCIe promotion stalls when VRAM hit rate is already hot (>= 97.5% on
        // decode, or >= 93.0% on large prefills). A real domain shift (< 95.5%) still triggers fast promotion.
        if (has_profile) {
            if (n_inputs >= 64 && !cold) {
                return;
            }
            if (!window_cool && d_tot > 0 && d_vram * 1000u >= d_tot * 975u) {
                return;
            }
        }
        const int32_t eff_sw = (!has_profile && prompt_end)
                                   ? std::max<int32_t>(adapt_swaps_, 128)
                                   : ((!has_profile && n_inputs <= 16 && cold)
                                          ? std::max<int32_t>(adapt_swaps_, 48)
                                          : (window_cool ? std::max<int32_t>(adapt_swaps_,
                                                                             (!has_profile && n_inputs <= 16) ? 24 : 12)
                                                         : (has_profile ? std::min<int32_t>(adapt_swaps_, 4)
                                                                        : adapt_swaps_)));
        std::vector<q4_expert_tiers::swap_record> swaps;
        const size_t n_swapped = tiers_->promote(L_, &dev_delta, eff_sw,
                                                 f_.helper_of.empty() ? nullptr : &f_.helper_of, &swaps);
        if (n_swapped > 0) {
            counters_.routed_promo += (uint64_t) n_swapped;
            for (const auto & sw : swaps) {
                const size_t x0 = (size_t) sw.layer * (size_t) ne;
                if (x0 + (size_t) sw.promoted < expert_tier_flat_.size()) {
                    expert_tier_flat_[x0 + (size_t) sw.promoted] = 0;
                }
                if (x0 + (size_t) sw.demoted < expert_tier_flat_.size()) {
                    expert_tier_flat_[x0 + (size_t) sw.demoted] = sw.demoted_tier == q4w_tier::file ? 2 : 1;
                }
            }
            refresh_cpu_rpc_mask();
            refresh_ram_mask();
        }
    }

    void rollback_draft_chain(int32_t seq) {
        auto it = draft_chains_.find(seq);
        if (it == draft_chains_.end() || !it->second.active) {
            return;
        }
        draft_chain_t & ch       = it->second;
        const int       PL       = last_part();
        const uint64_t  pool_off = sl_.pool.size() > m_.hp().n_layer ? sl_.pool[m_.hp().n_layer] : q4_none;
        if (pool_off != q4_none && !ch.pool_save.empty()) {
            if (tp_n_ > 1 && tp_plan_.tp_mtp) {
                for (int p = 0; p < n_parts(); ++p) {
                    ops_->copy(pf(p).L, slot_ptr_p(p, seq) + pool_off, ch.pool_save.data(), ch.pool_save.size());
                }
                sync_all();
            } else {
                ops_->copy(pf(PL).L, slot_ptr_p(PL, seq) + pool_off, ch.pool_save.data(), ch.pool_save.size());
                ops_->sync(pf(PL).L);
            }
        }
        seqs_[(size_t) seq].cells.truncate(ch.saved_len);
        pages_->truncate(seq, ch.saved_len);
        upload_pages(false);
        ch.active = false;
    }

    void check_seq(int32_t seq) const {
        if (seq < 0 || seq >= n_s_ || !seqs_[(size_t) seq].used) {
            throw error("GPU backend: unknown sequence " + std::to_string(seq));
        }
    }

    void clear(int32_t s) {
        verify_.active = false;
        if (win_seq_ == s) {
            win_seq_ = -1;
        }
        seqs_[(size_t) s].has_3d_pos = false;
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
        for (int p = 0; p < n_parts(); ++p) {
            ops_->copy(pf(p).L, const_cast<int32_t *>(pf(p).page_tab), t.data(), t.size() * sizeof(int32_t));
        }
        pages_ver_ = pages_->version();
    }

    static inline void cpu_rpc_pause() {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    static inline int64_t cpu_rpc_now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    struct cpu_rpc_guard {
        dev_backend * self = nullptr;
        bool          on   = false;
        explicit cpu_rpc_guard(dev_backend * s) : self(s) {}
        void activate() {
            if (on || self == nullptr || self->cpu_rpc_ == nullptr) {
                return;
            }
            on = true;
            self->cpu_rpc_park_.store(false, std::memory_order_seq_cst);
            self->cpu_rpc_active_.fetch_add(1, std::memory_order_seq_cst);
            if (self->cpu_rpc_sleeping_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(self->cpu_rpc_mu_);
                self->cpu_rpc_cv_.notify_all();
            }
        }
        void release_and_park() {
            if (self == nullptr || self->cpu_rpc_ == nullptr) {
                return;
            }
            if (on) {
                self->cpu_rpc_last_end_ns_.store(cpu_rpc_now_ns(), std::memory_order_relaxed);
                self->cpu_rpc_active_.fetch_sub(1, std::memory_order_seq_cst);
                on = false;
            }
            self->cpu_rpc_park_.store(true, std::memory_order_release);
        }
        ~cpu_rpc_guard() {
            if (on && self != nullptr) {
                if (std::uncaught_exceptions() > 0) {
                    try {
                        self->sync_all();
                    } catch (...) {
                    }
                }
                self->cpu_rpc_last_end_ns_.store(cpu_rpc_now_ns(), std::memory_order_relaxed);
                self->cpu_rpc_active_.fetch_sub(1, std::memory_order_seq_cst);
                on = false;
            }
        }
    };

    struct scoped_numa_pin {
#if defined(__linux__)
        bool      pinned = false;
        cpu_set_t prev{};
#endif
        explicit scoped_numa_pin(const std::vector<int> & cpus) {
#if defined(__linux__)
            if (!cpus.empty() && pthread_getaffinity_np(pthread_self(), sizeof(prev), &prev) == 0) {
                cpu_set_t next;
                CPU_ZERO(&next);
                for (int c : cpus) {
                    CPU_SET(c, &next);
                }
                if (pthread_setaffinity_np(pthread_self(), sizeof(next), &next) == 0) {
                    pinned = true;
                }
            }
#else
            (void) cpus;
#endif
        }
        ~scoped_numa_pin() {
#if defined(__linux__)
            if (pinned) {
                (void) pthread_setaffinity_np(pthread_self(), sizeof(prev), &prev);
            }
#endif
        }
    };

    static std::vector<int> query_local_phys_cpus(const std::string & pci) {
        std::vector<int> cpus;
#if defined(__linux__)
        if (pci.empty()) {
            return cpus;
        }
        int numa = -1;
        {
            std::ifstream nf("/sys/bus/pci/devices/" + pci + "/numa_node");
            if (nf) {
                nf >> numa;
            }
        }
        if (numa < 0) {
            return cpus;
        }
        std::string list;
        {
            std::ifstream cf("/sys/devices/system/node/node" + std::to_string(numa) + "/cpulist");
            if (!cf || !std::getline(cf, list)) {
                return cpus;
            }
        }
        std::vector<int> raw;
        size_t           p = 0;
        while (p < list.size()) {
            size_t comma = list.find(',', p);
            if (comma == std::string::npos) {
                comma = list.size();
            }
            const std::string tok  = list.substr(p, comma - p);
            const size_t      dash = tok.find('-');
            if (dash == std::string::npos) {
                raw.push_back(std::atoi(tok.c_str()));
            } else {
                const int a = std::atoi(tok.substr(0, dash).c_str());
                const int b = std::atoi(tok.substr(dash + 1).c_str());
                for (int c = a; c <= b; ++c) {
                    raw.push_back(c);
                }
            }
            p = comma + 1;
        }
        // Keep only the primary sibling of each physical core to avoid SMT contention.
        for (int c : raw) {
            std::ifstream sf("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list");
            std::string   sl;
            if (sf && std::getline(sf, sl) && !sl.empty()) {
                const int first = std::atoi(sl.c_str());
                if (first != c) {
                    continue;
                }
            }
            cpus.push_back(c);
        }
#else
        (void) pci;
#endif
        return cpus;
    }

    void refresh_ram_mask() {
        if (f_.dev_ram_mask == nullptr || tiers_ == nullptr) {
            return;
        }
        const uint32_t       np = plan_.n_planned, ne = m_.hp().n_expert;
        std::vector<uint8_t> hmask((size_t) np * (size_t) ne, 0);
        for (uint32_t il = 0; il < np && il < plan_.dev.layers.size(); ++il) {
            const auto & et = plan_.dev.layers[il].expert_tier;
            for (uint32_t e = 0; e < ne && e < et.size(); ++e) {
                hmask[(size_t) il * (size_t) ne + (size_t) e] = (et[e] != q4w_tier::vram) ? 1u : 0u;
            }
        }
        ops_->copy(L_, f_.dev_ram_mask, hmask.data(), hmask.size());
        ops_->sync(L_);
    }

    void setup_ram_mask() {
        const uint32_t np = plan_.n_planned, ne = m_.hp().n_expert;
        if (tp_n_ > 1 || n_parts() > 1 || tiers_ == nullptr || (tiers_->n_ram() + tiers_->n_file()) == 0 || np == 0 ||
            ne == 0) {
            return;
        }
        f_.dev_ram_mask = static_cast<uint8_t *>(ops_->alloc(0, (size_t) np * (size_t) ne, q4_mem::device));
        allocs_.push_back(f_.dev_ram_mask);
        refresh_ram_mask();
    }

    void refresh_cpu_rpc_mask() {
        if (cpu_rpc_ == nullptr || dev_cpu_mask_ == nullptr || tiers_ == nullptr) {
            return;
        }
        const q4::hparams & hp = m_.hp();
        const uint32_t      np = plan_.n_planned, ne = hp.n_expert;
        std::vector<uint8_t> hmask((size_t) np * (size_t) ne, 0);
        for (uint32_t il = 0; il < np && il < plan_.dev.layers.size() && il < m_.w().layers.size(); ++il) {
            const q4w_layer &         L   = plan_.dev.layers[il];
            const q4::layer_tensors & mL  = m_.w().layers[il];
            cpu_dec_layer &           dl  = cpu_dec_layers_[il];
            const bool                ok  = !L.gate_up_exps.data && !L.gate_up_exps.experts &&
                                            L.gate_exps.experts != nullptr && L.up_exps.experts != nullptr &&
                                            L.down_exps.experts != nullptr && q4::is_exl3_type(L.gate_exps.type) &&
                                            q4::exl3_bits(L.gate_exps.type) == 4 && L.gate_exps.cb == 2 &&
                                            q4::is_exl3_type(L.up_exps.type) && q4::exl3_bits(L.up_exps.type) == 4 &&
                                            L.up_exps.cb == 2 && q4::is_exl3_type(L.down_exps.type) &&
                                            q4::exl3_bits(L.down_exps.type) == 4 && L.down_exps.cb == 2 &&
                                            mL.ffn_gate_exps != nullptr && mL.ffn_gate_exps->x3 != nullptr &&
                                            mL.ffn_up_exps != nullptr && mL.ffn_up_exps->x3 != nullptr &&
                                            mL.ffn_down_exps != nullptr && mL.ffn_down_exps->x3 != nullptr;
            if (!ok) {
                continue;
            }
            dl.g_suh = mL.ffn_gate_exps->x3->suh;
            dl.g_svh = mL.ffn_gate_exps->x3->svh;
            dl.u_suh = mL.ffn_up_exps->x3->suh;
            dl.u_svh = mL.ffn_up_exps->x3->svh;
            dl.d_suh = mL.ffn_down_exps->x3->suh;
            dl.d_svh = mL.ffn_down_exps->x3->svh;
            for (uint32_t e = 0; e < ne; ++e) {
                const bool helped = il < f_.helper_of.size() && e < f_.helper_of[il].size() && f_.helper_of[il][e] >= 0;
                if (!helped && tiers_->tier_of((int) il, (int) e) == q4w_tier::ram) {
                    hmask[(size_t) il * (size_t) ne + (size_t) e] = 1;
                    dl.g_tr[e] = tiers_->expert(L.gate_exps.experts, (int64_t) e);
                    dl.u_tr[e] = tiers_->expert(L.up_exps.experts, (int64_t) e);
                    dl.d_tr[e] = tiers_->expert(L.down_exps.experts, (int64_t) e);
                } else {
                    dl.g_tr[e] = nullptr;
                    dl.u_tr[e] = nullptr;
                    dl.d_tr[e] = nullptr;
                }
            }
        }
        ops_->copy(L_, dev_cpu_mask_, hmask.data(), hmask.size());
        ops_->sync(L_);
    }

    void setup_cpu_rpc() {
        const q4::hparams & hp = m_.hp();
        if (tp_n_ > 1 || n_parts() > 1 || opt_.repeatable || !f_.moe_fast || !f_.droute || !f_.helpers.empty() ||
            tiers_ == nullptr || tiers_->n_ram() == 0 || tiers_->n_file() > 0 || !ops_->tp_ar2_built() ||
            q4::exl3_simd_best() != 2 || std::getenv("MAYA_Q4_NO_CPU_DEC_RPC") != nullptr || hp.n_embd > 4096 ||
            (hp.n_embd & 127) != 0 || hp.n_expert > 256 || hp.n_ff_exp.empty() || (hp.n_ff_exp[0] & 127) != 0) {
            return;
        }
        const q4_dev_info di0 = ops_->info(0);
        cpu_rpc_pin_cpus_     = query_local_phys_cpus(di0.pci);
        int nth               = !cpu_rpc_pin_cpus_.empty()
                                    ? std::min<int>(24, (int) cpu_rpc_pin_cpus_.size())
                                    : std::min(22, std::max(1, q4::physical_core_count()));
        if (const char * e = std::getenv("MAYA_Q4_DEC_CPU_THREADS")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 128) {
                nth = v;
            }
        }
        if (nth < 2) {
            return;
        }
        const scoped_numa_pin numa_pin(cpu_rpc_pin_cpus_);
        void * mem = ops_->alloc(0, sizeof(q4a_moe_cpu_rpc), q4_mem::host_mapped);
        mapped_allocs_.emplace_back(0, mem);
        std::memset(mem, 0, sizeof(q4a_moe_cpu_rpc));
        cpu_rpc_        = static_cast<q4a_moe_cpu_rpc *>(mem);
        dev_cpu_mask_   = static_cast<uint8_t *>(take((uint64_t) plan_.n_planned * (uint64_t) hp.n_expert));
        f_.cpu_rpc      = cpu_rpc_;
        f_.dev_cpu_mask = dev_cpu_mask_;
        cpu_dec_layers_.assign(plan_.n_planned, cpu_dec_layer{});
        refresh_cpu_rpc_mask();

        const int64_t E_max   = (int64_t) hp.n_embd;
        int64_t       nff_max = 0;
        for (uint32_t v : hp.n_ff_exp) {
            nff_max = std::max<int64_t>(nff_max, (int64_t) v);
        }
        cpu_rpc_xh_g_.assign((size_t) (64 * E_max), 0.0f);
        cpu_rpc_xh_u_.assign((size_t) (64 * E_max), 0.0f);
        cpu_rpc_yr_g_.assign((size_t) (64 * nff_max), 0.0f);
        cpu_rpc_yr_u_.assign((size_t) (64 * nff_max), 0.0f);
        cpu_rpc_xh_d_.assign((size_t) (64 * nff_max), 0.0f);
        cpu_rpc_yr_d_.assign((size_t) (64 * E_max), 0.0f);

        cpu_rpc_n_thr_ = (uint32_t) nth;
        cpu_rpc_quit_.store(false, std::memory_order_relaxed);
        cpu_rpc_active_.store(0, std::memory_order_relaxed);
        cpu_rpc_park_.store(true, std::memory_order_relaxed);
        cpu_rpc_last_end_ns_.store(0, std::memory_order_relaxed);
        cpu_rpc_threads_.reserve((size_t) nth);
        for (int t = 0; t < nth; ++t) {
            cpu_rpc_threads_.emplace_back([this, t]() { cpu_rpc_worker_loop(t); });
        }
    }

    void stop_cpu_rpc() {
        if (cpu_rpc_threads_.empty()) {
            return;
        }
        cpu_rpc_quit_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(cpu_rpc_mu_);
            cpu_rpc_cv_.notify_all();
        }
        for (auto & th : cpu_rpc_threads_) {
            if (th.joinable()) {
                th.join();
            }
        }
        cpu_rpc_threads_.clear();
        cpu_rpc_        = nullptr;
        f_.cpu_rpc      = nullptr;
        f_.dev_cpu_mask = nullptr;
    }

    static inline uint32_t rpc_load_acq(const uint32_t * p) {
#if defined(_MSC_VER)
        return (uint32_t) _InterlockedOr(reinterpret_cast<volatile long *>(const_cast<uint32_t *>(p)), 0);
#else
        return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
    }

    static inline void rpc_store_rel(uint32_t * p, uint32_t v) {
#if defined(_MSC_VER)
        _InterlockedExchange(reinterpret_cast<volatile long *>(p), (long) v);
#else
        __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
    }

    void cpu_rpc_worker_loop(int tid) {
#if defined(__linux__)
        if (!cpu_rpc_pin_cpus_.empty() && (size_t) tid < cpu_rpc_pin_cpus_.size() &&
            cpu_rpc_n_thr_ <= (uint32_t) cpu_rpc_pin_cpus_.size()) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cpu_rpc_pin_cpus_[(size_t) tid], &mask);
            (void) pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
        }
#endif
        q4a_moe_cpu_rpc * const rpc   = cpu_rpc_;
        const uint32_t          n_thr = cpu_rpc_n_thr_;
        const int32_t           nt_i  = (int32_t) n_thr;
        uint32_t                seq   = 1u;
        float * const           xh_g  = cpu_rpc_xh_g_.data();
        float * const           xh_u  = cpu_rpc_xh_u_.data();
        float * const           yr_g  = cpu_rpc_yr_g_.data();
        float * const           yr_u  = cpu_rpc_yr_u_.data();
        float * const           xh_d  = cpu_rpc_xh_d_.data();
        float * const           yr_d  = cpu_rpc_yr_d_.data();

        auto barrier_wait = [&](cpu_rpc_barrier & b) {
            const uint32_t g = b.gen.load(std::memory_order_relaxed);
            if (b.cnt.fetch_add(1u, std::memory_order_acq_rel) + 1u == n_thr) {
                b.cnt.store(0u, std::memory_order_relaxed);
                b.gen.store(g + 1u, std::memory_order_release);
            } else {
                while (b.gen.load(std::memory_order_acquire) == g) {
                    cpu_rpc_pause();
                }
            }
        };

        for (;;) {
            // Never sleep while a GPU decode/verify/draft step is active (cpu_rpc_active_ > 0). When idle or during
            // prefill (cpu_rpc_park_ == true), park cleanly on cpu_rpc_cv_ at 0% CPU.
            uint32_t spins = 0;
            while (rpc_load_acq(&rpc->req_seq) < seq) {
                if (cpu_rpc_quit_.load(std::memory_order_acquire)) {
                    return;
                }
                if ((++spins & 4095u) == 0u && cpu_rpc_active_.load(std::memory_order_acquire) == 0) {
                    const bool want_park =
                        cpu_rpc_park_.load(std::memory_order_acquire) ||
                        (cpu_rpc_now_ns() - cpu_rpc_last_end_ns_.load(std::memory_order_acquire) > 15000000LL);
                    if (want_park) {
                        std::unique_lock<std::mutex> lk(cpu_rpc_mu_);
                        cpu_rpc_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                        const bool stay_awake =
                            cpu_rpc_quit_.load(std::memory_order_seq_cst) ||
                            cpu_rpc_active_.load(std::memory_order_seq_cst) > 0 ||
                            rpc_load_acq(&rpc->req_seq) >= seq;
                        if (!stay_awake) {
                            cpu_rpc_cv_.wait(lk, [&]() {
                                return cpu_rpc_quit_.load(std::memory_order_seq_cst) ||
                                       cpu_rpc_active_.load(std::memory_order_seq_cst) > 0 ||
                                       rpc_load_acq(&rpc->req_seq) >= seq;
                            });
                        }
                        cpu_rpc_sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                        spins = 0;
                    }
                } else {
                    cpu_rpc_pause();
                }
            }

            const int32_t         layer = rpc->layer;
            const int32_t         T     = rpc->T;
            const int32_t         E     = rpc->n_embd;
            const int32_t         nff   = rpc->n_ff;
            const int32_t         nj    = rpc->n_jobs;
            const cpu_dec_layer & dl    = cpu_dec_layers_[(size_t) layer];

            // Group missed (tok, exp, wt) pairs by unique expert id deterministically on every worker.
            struct u_grp {
                int32_t exp;
                int32_t off;
                int32_t nt;
                int32_t tok[8];
                float   wt[8];
            };
            u_grp   ug[64];
            int32_t nu = 0;
            for (int32_t i = 0; i < nj; ++i) {
                const int32_t tk = rpc->jobs[i].tok;
                const int32_t ex = rpc->jobs[i].exp;
                const float   wt = rpc->jobs[i].wt;
                int32_t       g  = -1;
                for (int32_t k = 0; k < nu; ++k) {
                    if (ug[k].exp == ex && ug[k].nt < 8) {
                        g = k;
                        break;
                    }
                }
                if (g < 0) {
                    g         = nu++;
                    ug[g].exp = ex;
                    ug[g].nt  = 0;
                }
                const int32_t p = ug[g].nt++;
                ug[g].tok[p]    = tk;
                ug[g].wt[p]     = wt;
            }
            int32_t sl_tok[64], sl_exp[64];
            float   sl_wt[64];
            int32_t cur_off = 0;
            for (int32_t k = 0; k < nu; ++k) {
                ug[k].off = cur_off;
                for (int32_t p = 0; p < ug[k].nt; ++p) {
                    sl_tok[cur_off] = ug[k].tok[p];
                    sl_exp[cur_off] = ug[k].exp;
                    sl_wt[cur_off]  = ug[k].wt[p];
                    ++cur_off;
                }
            }

            // Phase 0: Input Had128 for gate & up (128-element chunks across all workers).
            const int32_t n_ec   = E >> 7;
            const int32_t p0_tot = nj * 2 * n_ec;
            for (int32_t idx = tid; idx < p0_tot; idx += nt_i) {
                const int32_t    c128  = idx % n_ec;
                const int32_t    rem   = idx / n_ec;
                const bool       is_up = (rem & 1) != 0;
                const int32_t    sl    = rem >> 1;
                const int32_t    tok   = sl_tok[sl];
                const int32_t    exp   = sl_exp[sl];
                const float *    x128  = rpc->x + (size_t) tok * (size_t) E + (size_t) (c128 << 7);
                const uint16_t * suh   = (is_up ? dl.u_suh : dl.g_suh) + (size_t) exp * (size_t) E + (size_t) (c128 << 7);
                float *          dst   = (is_up ? xh_u : xh_g) + (size_t) sl * (size_t) E + (size_t) (c128 << 7);
                q4::exl3_in_chunk128_k4(x128, suh, dst);
            }
            barrier_wait(cpu_rpc_bar_[0]);

            // Phase 1: gate + up raw K=4 MUL1 tiles (contiguous tile slice per worker).
            const int32_t nt_ff  = nff >> 4;
            const int32_t p1_tot = nu * 2 * nt_ff;
            const int32_t p1_lo  = (p1_tot * tid) / nt_i;
            const int32_t p1_hi  = (p1_tot * (tid + 1)) / nt_i;
            if (p1_lo < p1_hi) {
                int32_t base = 0;
                for (int32_t u = 0; u < nu; ++u) {
                    const int32_t ex = ug[u].exp;
                    for (int is_up = 0; is_up < 2; ++is_up) {
                        const int32_t lo = std::max(p1_lo, base);
                        const int32_t hi = std::min(p1_hi, base + nt_ff);
                        if (lo < hi) {
                            const uint8_t * tr  = is_up ? dl.u_tr[ex] : dl.g_tr[ex];
                            const float *   xhp = (is_up ? xh_u : xh_g) + (size_t) ug[u].off * (size_t) E;
                            float *         yrp = (is_up ? yr_u : yr_g) + (size_t) ug[u].off * (size_t) nff;
                            q4::exl3_k4_mul1_raw(tr, E, nff, xhp, ug[u].nt, lo - base, hi - base, yrp);
                        }
                        base += nt_ff;
                    }
                }
            }
            barrier_wait(cpu_rpc_bar_[1]);

            // Phase 2: Fused Had128(g)*svh, Had128(u)*svh, SiLU*u*d_suh, Had128 -> xh_d.
            const int32_t n_fc   = nff >> 7;
            const int32_t p2_tot = nj * n_fc;
            for (int32_t idx = tid; idx < p2_tot; idx += nt_i) {
                const int32_t sl   = idx / n_fc;
                const int32_t c128 = idx % n_fc;
                const int32_t exp  = sl_exp[sl];
                const size_t  so   = (size_t) sl * (size_t) nff + (size_t) (c128 << 7);
                const size_t  eo   = (size_t) exp * (size_t) nff + (size_t) (c128 << 7);
                q4::exl3_gu_swiglu_chunk128_k4(yr_g + so, dl.g_svh + eo, yr_u + so, dl.u_svh + eo, dl.d_suh + eo,
                                               xh_d + so);
            }
            barrier_wait(cpu_rpc_bar_[2]);

            // Phase 3: down raw K=4 MUL1 tiles (contiguous tile slice per worker).
            const int32_t nt_e   = E >> 4;
            const int32_t p3_tot = nu * nt_e;
            const int32_t p3_lo  = (p3_tot * tid) / nt_i;
            const int32_t p3_hi  = (p3_tot * (tid + 1)) / nt_i;
            if (p3_lo < p3_hi) {
                int32_t base = 0;
                for (int32_t u = 0; u < nu; ++u) {
                    const int32_t lo = std::max(p3_lo, base);
                    const int32_t hi = std::min(p3_hi, base + nt_e);
                    if (lo < hi) {
                        q4::exl3_k4_mul1_raw(dl.d_tr[ug[u].exp], nff, E, xh_d + (size_t) ug[u].off * (size_t) nff,
                                             ug[u].nt, lo - base, hi - base, yr_d + (size_t) ug[u].off * (size_t) E);
                    }
                    base += nt_e;
                }
            }
            barrier_wait(cpu_rpc_bar_[3]);

            // Phase 4: down Had128 * d_svh * wt + weighted sum directly into rpc->out[tok, c128*128..].
            const int32_t p4_tot = T * n_ec;
            for (int32_t idx = tid; idx < p4_tot; idx += nt_i) {
                const int32_t tok    = idx / n_ec;
                const int32_t c128   = idx % n_ec;
                float *       out128 = rpc->out + (size_t) tok * (size_t) E + (size_t) (c128 << 7);
                bool          first  = true;
                for (int32_t sl = 0; sl < nj; ++sl) {
                    if (sl_tok[sl] != tok) {
                        continue;
                    }
                    const int32_t exp = sl_exp[sl];
                    q4::exl3_down_out_chunk128_k4(yr_d + (size_t) sl * (size_t) E + (size_t) (c128 << 7),
                                                  dl.d_svh + (size_t) exp * (size_t) E + (size_t) (c128 << 7), sl_wt[sl],
                                                  first, out128);
                    first = false;
                }
                if (first) {
                    std::memset(out128, 0, 128u * sizeof(float));
                }
            }

            // Final barrier + publish done_seq to GPU (last thread publishes before releasing workers for next seq).
            const uint32_t dg = cpu_rpc_bar_[4].gen.load(std::memory_order_relaxed);
            if (cpu_rpc_bar_[4].cnt.fetch_add(1u, std::memory_order_acq_rel) + 1u == n_thr) {
                cpu_rpc_bar_[4].cnt.store(0u, std::memory_order_relaxed);
                rpc_store_rel(&rpc->done_seq, seq);
                cpu_rpc_bar_[4].gen.store(dg + 1u, std::memory_order_release);
            } else {
                while (cpu_rpc_bar_[4].gen.load(std::memory_order_acquire) == dg) {
                    cpu_rpc_pause();
                }
            }
            ++seq;
        }
    }

    const q4::model &                m_;
    q4::gpu_backend_options          opt_;
    std::unique_ptr<q4_dev_ops>      ops_;
    q4_dev_fb *                      fb_ = nullptr;
    q4_launch                        L_;
    int32_t                          Tc_ = 1, n_s_ = 1, max_pg_ = 1, out_cap_ = 1, b_steps_cap_ = 1, win_cap_ = 0;
    int32_t                          win_seq_  = -1;
    int64_t                          win_len0_ = 0, win_len1_ = 0;
    bool                             kv_stream_       = false;
    int32_t                          kv_vram_pg_      = 0, kv_ram_pg_ = 0;
    int64_t                          kv_resident_pos_ = 0;
    uint64_t                         kv_host_bytes_   = 0;
    uint32_t                         kv_type_         = q4::T_F16;
    bool                             mtp_             = false;
    bool                             win_rows_        = false;  // q4_step_win_rows on a verify window
    bool                             graphs_          = false;  // decode steps as captured graphs
    bool                             has_gguf_quant_  = false;  // model has GGUF quantized tensors using fast GEMV scratch
    bool                             compact_moe_     = false;  // fast EXL3 MoE prefill: omit unused B_XS / B_GU scratch
    uint32_t                         fast_mask_       = 0;
    int                              prefill_mode_    = -1;
    std::map<uint64_t, int>          graphs_map_;               // GGUF single-GPU step shape -> graph handle
    std::map<uint64_t, int>          mtp_graphs_;               // GGUF single-GPU (slot, parity, flags) -> MTP graph handle
    int                              tp_n_            = 1;
    q4_tp_plan                       tp_plan_;
    q4w_plan                         plan_;
    std::unique_ptr<q4_expert_tiers> tiers_;
    q4_state_layout                  sl_;
    q4_kv_layout                     kl_;
    std::unique_ptr<q4_kv_pages>     pages_;
    std::unique_ptr<q4::thread_pool> cpu_pool_;
    q4_fwd::pf_cpu_buf               pf_cpu_;
    struct cpu_dec_layer {
        const uint16_t * g_suh     = nullptr;
        const uint16_t * g_svh     = nullptr;
        const uint16_t * u_suh     = nullptr;
        const uint16_t * u_svh     = nullptr;
        const uint16_t * d_suh     = nullptr;
        const uint16_t * d_svh     = nullptr;
        const uint8_t *  g_tr[256] = {};
        const uint8_t *  u_tr[256] = {};
        const uint8_t *  d_tr[256] = {};
    };
    struct alignas(64) cpu_rpc_barrier {
        std::atomic<uint32_t> cnt{0};
        std::atomic<uint32_t> gen{0};
    };
    q4a_moe_cpu_rpc *                cpu_rpc_      = nullptr;
    uint8_t *                        dev_cpu_mask_ = nullptr;
    std::vector<cpu_dec_layer>       cpu_dec_layers_;
    std::vector<float>               cpu_rpc_xh_g_, cpu_rpc_xh_u_, cpu_rpc_yr_g_, cpu_rpc_yr_u_, cpu_rpc_xh_d_,
                                     cpu_rpc_yr_d_;
    std::vector<int>                 cpu_rpc_pin_cpus_;
    std::vector<std::thread>         cpu_rpc_threads_;
    uint32_t                         cpu_rpc_n_thr_ = 0;
    cpu_rpc_barrier                  cpu_rpc_bar_[5];
    std::atomic<bool>                cpu_rpc_quit_{false};
    std::atomic<int32_t>             cpu_rpc_active_{0};
    std::atomic<bool>                cpu_rpc_park_{true};
    std::atomic<int64_t>             cpu_rpc_last_end_ns_{0};
    std::atomic<int32_t>             cpu_rpc_sleeping_{0};
    std::mutex                       cpu_rpc_mu_;
    std::condition_variable          cpu_rpc_cv_;
    uint64_t                         pages_ver_ = ~(uint64_t) 0;
    std::unique_ptr<q4_step_builder> builder_;
    struct pinned_buf {
        q4_dev_ops * ops = nullptr;
        void *       ptr = nullptr;
        ~pinned_buf() { reset(); }
        void alloc(q4_dev_ops & o, size_t n) {
            reset();
            ops = &o;
            ptr = o.alloc(0, n, q4_mem::host_pinned);
        }
        void reset() {
            if (ptr != nullptr && ops != nullptr) {
                try {
                    ops->release(0, ptr, q4_mem::host_pinned);
                } catch (...) {
                }
            }
            ptr = nullptr;
            ops = nullptr;
        }
        template <class T> T * as() const { return static_cast<T *>(ptr); }
    };
    uint64_t                         rec_h_bytes_ = 0;
    pinned_buf                       rec_h_;
    pinned_buf                       logits_h_;
    mutable pinned_buf               rp_stage_;
    mutable int32_t                  rp_stage_owner_ = -1;
    mutable int32_t                  rp_stage_seq_   = -1;
    mutable std::vector<std::vector<uint8_t>> rp_pool_;
    int32_t                          logits_h_cap_ = 0;
    struct step_graph_key {
        int32_t part       = 0;
        int32_t T          = 0;
        int32_t n_out      = 0;
        int32_t qsa_mp     = 0;
        int32_t steer_mask = 0;
        bool operator<(const step_graph_key & o) const {
            if (part != o.part) return part < o.part;
            if (T != o.T) return T < o.T;
            if (n_out != o.n_out) return n_out < o.n_out;
            if (qsa_mp != o.qsa_mp) return qsa_mp < o.qsa_mp;
            return steer_mask < o.steer_mask;
        }
    };
    struct draft_graph_key {
        int32_t  part        = 0;
        int32_t  parity      = 0;
        int32_t  qsa_mp      = 0;
        uint32_t p_min_bits  = 0;
        int32_t  draft_vocab = 0;
        bool operator<(const draft_graph_key & o) const {
            if (part != o.part) return part < o.part;
            if (parity != o.parity) return parity < o.parity;
            if (qsa_mp != o.qsa_mp) return qsa_mp < o.qsa_mp;
            if (p_min_bits != o.p_min_bits) return p_min_bits < o.p_min_bits;
            return draft_vocab < o.draft_vocab;
        }
    };
    bool                                 use_graphs_        = false;
    uint64_t                             graph_scratch_gen_ = 0;
    std::map<step_graph_key, int>        step_graphs_;
    std::map<step_graph_key, uint32_t>   step_graph_sites_;
    std::map<draft_graph_key, int>       draft_graphs_;
    std::map<draft_graph_key, uint32_t>  draft_graph_sites_;
    void *                               tp_ar_mem_         = nullptr;
    uint32_t                             tp_ar_stride_      = 0;
    uint32_t                             tp_ar_seq_         = 0;
    q4a_top *                            draft_scratch_     = nullptr;
    q4_fwd                           f_;
    std::vector<void *>              allocs_;
    std::vector<std::pair<int, void *>> helper_allocs_;  // (device, memory) beyond device 0 (helpers, split parts)
    std::vector<std::pair<int, void *>> mapped_allocs_;  // (device, host_mapped) beyond device 0 (split KV streaming)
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
    std::vector<int>                    rp_ev_;          // [n_parts * n_s_]: event recorded after rp_dev_ fill
    std::string                         helper_note_;
    uint64_t                         alloc_bytes_ = 0;
    std::vector<seq_t>               seqs_;
    std::map<int32_t, rp_t>          rps_;
    int32_t                          next_rp_ = 0;
    struct tap_buf_t {
        int     dev   = 0;
        int     part  = 0;
        int32_t layer = 0;
        float * ptr   = nullptr;
    };
    struct draft_chain_t {
        bool                 active    = false;
        int64_t              saved_len = 0;
        std::vector<float>   h;
        std::vector<uint8_t> pool_save;
    };
    std::vector<int32_t>             tap_ids_;
    std::vector<tap_buf_t>           taps_dev_;
    std::vector<std::vector<std::vector<float>>> taps_;  // [seq][tapped layer]: rows of the last append
    std::map<int32_t, draft_chain_t> draft_chains_;
    bool                             steer_set_[2] = {false, false};
    std::vector<float *>             steer_dev_[2];      // [kind][part]: device direction tables [n_layer][n_embd]
    // the layers of a state record (docs/qwen4moe/STATE.md section 2), in layer order
    std::vector<int32_t> attn_layers_;  // the trunk's attention layers
    std::vector<int32_t> gdn_layers_;   // its linear (Gated DeltaNet) layers
    std::vector<int32_t> mtp_layers_;   // the MTP block's one layer (empty without MTP)
    // the whole-cell raw indexer keys (STATE.md section 2): a slot at kraw_off_[layer] + cell * row_bytes inside
    // the slot's kraw_slot_ bytes (q4_dev_forward.h q4_fwd::kraw)
    std::vector<uint64_t>            kraw_off_;
    uint64_t                         kraw_slot_ = 0;
    uint64_t                         kraw_need_ = 0;  // what the memory plan leaves for the raw indexer keys
    struct draft_out_t {
        int32_t stop  = 0;
        int32_t tok   = 0;
        float   p_top = 0.0f;
    };
    draft_out_t *                    draft_dev_       = nullptr;
    pinned_buf                       draft_h_;
    std::vector<q4a_top *>           draft_top_dev_;
    pinned_buf                       draft_top_h_;
    std::vector<uint8_t *>           pool_save_dev_;
    uint64_t                         pool_save_bytes_ = 0;
    bool                             fast_verify_ok_  = false;
    pinned_buf                       v_step_h_;
    std::vector<uint8_t *>           v_step_dev_;
    int32_t *                        greedy_dev_      = nullptr;
    pinned_buf                       greedy_h_;
    std::vector<q4a_top *>           greedy_top_dev_;
    pinned_buf                       greedy_top_h_;
    struct verify_state_t {
        bool    active = false;
        int32_t seq    = -1;
        int64_t len0   = 0;
        int32_t T      = 0;
    } verify_;
    q4::backend_info                 info_;
    q4::backend_counters             counters_;
    uint64_t                         experts_vram_bytes_ = 0;
    uint64_t                         experts_ram_bytes_  = 0;
    uint64_t                         experts_disk_bytes_ = 0;
    std::vector<uint8_t>             expert_tier_flat_;  // [n_layer * n_expert]: 0=VRAM/helper, 1=RAM, 2=disk
    mutable std::vector<uint32_t>    cnt_tmp_;           // scratch for copying dev_counts on STAT/DONE
    int32_t                          adapt_every_ = 0, adapt_swaps_ = 8;
    int64_t                          adapt_ticks_ = 0;
    std::vector<uint32_t>            prev_dev_counts_;   // last device-router counts read for promotion deltas
    std::vector<uint64_t>            prev_tier_counts_;  // counts already folded into routed_acc_ before tier swaps
    uint64_t                         routed_acc_[3] = {0, 0, 0};
    uint64_t                         win_vram_      = 0;
    uint64_t                         win_tot_       = 0;
    bool                             recent_cool_   = false;
    std::vector<q4::backend_vram>    vram_report_;       // per-GPU memory map for Monitor VRAM lines
};

}  // namespace

namespace q4 {

std::unique_ptr<backend> make_dev_backend(const model & m, const gpu_backend_options & opt,
                                          std::unique_ptr<q4_dev_ops> ops) {
    return std::unique_ptr<backend>(new dev_backend(m, opt, std::move(ops)));
}

}  // namespace q4
