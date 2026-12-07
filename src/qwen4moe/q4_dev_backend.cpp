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

#include "cpu/q4_cpu.h"
#include "gpu/q4a_attn.h"
#include "gpu/q4a_head.h"
#include "q4_ablate_capture.h"
#include "q4_dev_forward.h"
#include "q4_dev_lane.h"
#include "q4_dev_tiers.h"
#include "q4_fitq.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#if defined(__unix__) || defined(__APPLE__)
#    include <sys/mman.h>
#    include <unistd.h>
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
        dev_alloc_bytes_.assign((size_t) ops_->n_devices(), 0);
        std::vector<uint64_t> dev_kv_bytes((size_t) ops_->n_devices(), 0);
        std::vector<uint64_t> dev_kv_ram((size_t) ops_->n_devices(), 0);
        std::vector<uint64_t> dev_tp_bytes((size_t) ops_->n_devices(), 0);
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
        if (m.file().is_fitq() && di.backend == "sycl") {  // (FITQ's kernels are CUDA / HIP's: gpu/q4k_fitq.h)
            throw error("GPU backend: a FITQ model runs on the CUDA or HIP backend or the CPU, not on SYCL yet");
        }
        // the fast GEMV per weight class (q4fast_*, q4_dev_forward.h): the default set is the classes that pass the
        // end-to-end check against the CPU reference; MAYA_Q4_GPU_FAST=<mask> picks another set (0: none);
        // --repeatable or MAYA_Q4_GPU_EXACT=1: none
        const char * exact_env = std::getenv("MAYA_Q4_GPU_EXACT");
        const bool   exact     = opt.repeatable || (exact_env != nullptr && *exact_env == '1');
        uint32_t     fast      = q4_fast_default;
        if (const char * e = std::getenv("MAYA_Q4_GPU_FAST")) {
            fast = (uint32_t) std::strtoul(e, nullptr, 0);
        }
        fast_mask_ = exact ? 0u : fast;
        f_.fast    = fast_mask_;
        // the batched prompt steps (4.7): the option, or MAYA_Q4_GPU_PREFILL over it (-1: with the fast paths)
        prefill_opt_ = opt.prefill;
        if (const char * e = std::getenv("MAYA_Q4_GPU_PREFILL")) {
            prefill_opt_ = std::atoi(e);
        }
        f_.prefill = prefill_opt_;
        // decode steps as captured graphs (design 6.3): segmented graphs when opt.graphs (or MAYA_Q4_GPU_GRAPHS=1),
        // whole-step graphs on upstream GGUF paths (graphs_up_) where the vendor gains from them (not HIP RDNA)
        win_rows_   = di.backend == "cuda" && di.arch == "sm_86";
        const bool trellis_file = m_.file().is_fitq() || m_.file().is_exl3();
        graphs_     = opt.graphs && di.graphs;
        graphs_up_  = !trellis_file && di.graphs && !(di.backend == "hip" && di.arch.rfind("gfx1", 0) == 0);
        if (const char * e = std::getenv("MAYA_Q4_GPU_GRAPHS")) {
            const bool on = std::atoi(e) != 0;
            graphs_       = di.graphs && on;
            graphs_up_    = !trellis_file && di.graphs && on;
        }
        fb_->set_fast(fast_mask_ != 0u);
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
        bool win_cap_env = false;
        if (const char * e = std::getenv("MAYA_Q4_GPU_WINDOW")) {
            win_cap_    = std::atoi(e);
            win_cap_env = true;
        }
        win_cap_ = std::min<int32_t>(win_cap_, std::min<int32_t>(16, Tc_));
        if (win_cap_ < 2) {
            win_cap_ = 0;
        }

        // the MTP block (6.4): supports both an in-file MTP layer and a separate external MTP file (--mtp),
        // which may carry its own mtp_tok_embd (host-decoded) and mtp_output (planned & uploaded on device).
        mtp_ = opt.mtp;
        if (mtp_ && !m.has_mtp()) {
            throw error("GPU backend: MTP was requested, but " + m.mtp_note());
        }
        has_sep_mtp_embd_ = mtp_ && m.w().mtp_tok_embd != nullptr && m.w().mtp_tok_embd != m.w().tok_embd;

        // tensor parallel by heads (q4w_heads_split): every device its heads' GDN state and K/V in the local layouts
        // of a model with 1/tp of the heads (the trunk's layers; htp_sl_, htp_kl_), at the first device's page numbers;
        // the first device's own pages then hold the trunk's indexer pools and the MTP layer's K/V only
        // MAYA_Q4_TP_SPLIT (measuring): "rows" every large matrix by rows and no heads, "both" the heads and every
        // matrix's rows; unset: the heads where they split, and the output head's rows (q4w_options::tp_rows)
        const char *      tpm = std::getenv("MAYA_Q4_TP_SPLIT");
        const std::string tps = tpm != nullptr ? tpm : "";
        std::string       no_heads;
        const bool heads = tps != "rows" && opt.tp > 1 && (int) opt.devices.size() >= opt.tp;
        htp_n_           = heads && q4w_heads_ok(m, opt.tp, &no_heads) ? opt.tp : 1;
        tp_rows_ = htp_n_ > 1 && tps != "both" ? 1 : 2;
        if (opt.tp > 1 && htp_n_ == 1 && tps != "rows") {
            tp_note_ = ", by rows only (" + no_heads + ")";
        }
        q4::hparams hp_main = hp;
        if (htp_n_ > 1) {
            q4::hparams hl = hp;
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                hl.n_head[il] /= (uint32_t) htp_n_;
                hl.n_head_kv[il] /= (uint32_t) htp_n_;
                hp_main.n_head_kv[il] = hp.is_recr[il] ? hp.n_head_kv[il] : 0;
            }
            hl.ssm_n_group /= (uint32_t) htp_n_;
            hl.ssm_dt_rank /= (uint32_t) htp_n_;
            htp_sl_ = q4_plan_state(hl, 0, (int32_t) hp.n_layer, false, false, kv_type_);
            htp_kl_ = q4_plan_kv(hl, 0, (int32_t) hp.n_layer, false, kv_type_);
            htp_buf_  = 0;
            htp_part_ = 0;
            const bool trellis = m_.file().is_fitq() || m_.file().is_exl3();
            uint64_t   nh_loc_max = 0;
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                const uint64_t nq = (uint64_t) hl.n_head[il] * hp.head_dim;
                const uint64_t nk = (uint64_t) hl.n_head_kv[il] * hp.head_dim;
                nh_loc_max        = std::max<uint64_t>(nh_loc_max, (uint64_t) hl.n_head[il]);
                htp_buf_          = std::max<uint64_t>(htp_buf_, (trellis ? 4u : 5u) * nq + 2 * nk);  // qf, q, att(, gate); k, v
            }
            if (!trellis && nh_loc_max > 0) {
                const uint64_t Ta = (uint64_t) std::min<int32_t>(Tc_, q4a_attn_ta);
                htp_part_         = Ta * nh_loc_max * (uint64_t) q4a_attn_slots * (uint64_t) (hp.head_dim + 2);
            }
            const uint64_t cdl = hl.gdn_conv_dim(), vdl = (uint64_t) hl.ssm_dt_rank * hl.ssm_d_state;
            htp_gbuf_ = 2 * (cdl + vdl) + cdl + 4 * (uint64_t) hl.ssm_dt_rank + 2 * vdl;  // qkvz, ba, gx, beta, g, o, y
        }

        // state slots, KV pages, the record, the scratch: planned first, the weights get the memory they leave
        sl_       = q4_plan_state(hp, 0, (int32_t) hp.n_layer, true, mtp_, kv_type_);
        kl_       = q4_plan_kv(hp_main, 0, (int32_t) hp.n_layer, mtp_, kv_type_);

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
        const int step_threads = std::min(44, std::max(1, q4::physical_core_count()));
        if (step_threads > 1) {
            step_pool_.reset(new q4::thread_pool(step_threads, q4::numa::mode::off));
        }
        q4_step_options so;
        so.tok_rows  = true;
        so.zero_tail = false;
        so.n_slots  = n_s_;
        so.pool     = step_pool_.get();
        builder_.reset(new q4_step_builder(m, Tc_, mtp_, so, nullptr));
        if (m_.hp().has_ple()) {
            ple_pp_  = q4_ple_params_of(m_);
            ple_tab_ = q4_ple_table_of(m_);
            pre_ple_.resize((size_t) (8 * (int64_t) m_.hp().n_embd));
#if defined(__unix__) || defined(__APPLE__)
            // Background page-cache warming for mmap'd FITQ PLE shards (mirrors q4_ple_cache::background_load for GGUF)
            // when the host has ample free RAM, preventing 70-1300us NVMe page faults on cold n-grams during decode.
            if (!opt.repeatable && ple_tab_.fitq != nullptr && ple_tab_.fitq->fq != nullptr) {
                const auto & fs    = *ple_tab_.fitq->fq;
                uint64_t     tot_b = 0u;
                for (const auto & sh : fs.shards) {
                    const uint64_t eb = (sh.code < 0) ? (uint64_t) sh.stride : ((uint64_t) sh.stride * 4u);
                    tot_b += (uint64_t) sh.rows * eb + (uint64_t) sh.rows * sizeof(uint16_t);
                }
                const long pg_sz = sysconf(_SC_PAGESIZE);
                const long av_pg = sysconf(_SC_AVPHYS_PAGES);
                if (tot_b > 0u && pg_sz > 0 && av_pg > 0 &&
                    (uint64_t) av_pg * (uint64_t) pg_sz >= tot_b + (4ull << 30)) {
                    struct span_t { const uint8_t * ptr; size_t len; };
                    std::vector<span_t> spans;
                    for (const auto & sh : fs.shards) {
                        const uint64_t eb = (sh.code < 0) ? (uint64_t) sh.stride : ((uint64_t) sh.stride * 4u);
                        if (sh.data != nullptr && sh.rows > 0) {
                            spans.push_back({ sh.data, (size_t) ((uint64_t) sh.rows * eb) });
                        }
                        if (sh.scale != nullptr && sh.rows > 0) {
                            spans.push_back({ reinterpret_cast<const uint8_t *>(sh.scale),
                                              (size_t) ((uint64_t) sh.rows * sizeof(uint16_t)) });
                        }
                    }
                    const size_t pmask = (size_t) pg_sz - 1u;
                    ple_warm_thr_      = std::thread([this, spans = std::move(spans), pmask]() {
                        constexpr size_t k_chunk = 16u << 20;
                        for (const auto & sp : spans) {
                            for (size_t off = 0; off < sp.len; off += k_chunk) {
                                if (ple_warm_stop_.load(std::memory_order_relaxed)) {
                                    return;
                                }
                                const uintptr_t a = reinterpret_cast<uintptr_t>(sp.ptr + off) & ~pmask;
                                const size_t    n = std::min(k_chunk, sp.len - off) +
                                                 (size_t) (reinterpret_cast<uintptr_t>(sp.ptr + off) - a);
                                (void) posix_madvise(reinterpret_cast<void *>(a), n, POSIX_MADV_WILLNEED);
                            }
                        }
                    });
                }
            }
#endif
        }
        pre_embd_.resize((size_t) (8 * (int64_t) m_.hp().n_embd));
        const q4_step_layout & lay = builder_->layout();
        // Keep verify_window compact on large MoE models (sl_.slot_bytes >= 8 MiB) for FITQ or <=16 GiB GPUs so
        // it shares the 2-slot speculative snapshot buffer with zero extra VRAM (while q4tiny-* and 24 GiB+ GGUF
        // keep the full 8-input window, and explicit MAYA_Q4_GPU_WINDOW is always honored).
        if (htp_n_ > 1 || (!win_cap_env && mtp_ && m.file().is_fitq() && !opt.repeatable && sl_.slot_bytes >= (8ull << 20))) {
            win_cap_ = 0;
        } else if (!win_cap_env && sl_.slot_bytes >= (8ull << 20) &&
                   (m.file().is_fitq() || di.mem_total < (20ull << 30))) {
            win_cap_ = std::min<int32_t>(win_cap_, 3);
        }
        tp_note_base_ = tp_note_;
        out_cap_      = std::min<int32_t>(di.mem_total >= (20ull << 30) ? 64 : 16, Tc_);
        const uint64_t b_pages     = kl_.page_bytes * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const uint64_t b_pages_loc = htp_n_ > 1 ? htp_kl_.page_bytes * (uint64_t) n_s_ * (uint64_t) max_pg_ : 0;
        const uint64_t kv_bytes    = b_pages + b_pages_loc;  // (the first device's own pages and its heads' pages)
        rec_h_.assign(lay.bytes + 16, 0);
        if (di.backend != "emu") {
            try {
                pin_rec_ = static_cast<uint8_t *>(ops_->alloc(0, (size_t) lay.bytes + 16, q4_mem::host_pinned));
                std::memset(pin_rec_, 0, (size_t) lay.bytes + 16);
            } catch (...) {
                pin_rec_ = nullptr;
            }
            if (pin_rec_ != nullptr) {
                try {
                    pin_rec2_ = static_cast<uint8_t *>(ops_->alloc(0, (size_t) lay.bytes + 16, q4_mem::host_pinned));
                    std::memset(pin_rec2_, 0, (size_t) lay.bytes + 16);
                } catch (...) {
                    pin_rec2_ = nullptr;
                }
            }
        }
        const int n_ep = opt.devices.size() > 1 ? ops_->n_devices() - 1 : 0;
        struct undo {  // a throw from here on frees what the constructor took (the destructor does not run)
            dev_backend * b;
            bool          armed;
            ~undo() {
                if (armed) {
                    b->free_all();
                }
            }
        } guard{ this, true };
        // The placement: the plan, its upload and every allocation that depends on them. A device whose free memory
        // has shrunk since the plan was made refuses an allocation; the start retries with more left free, keeping
        // fewer routed experts in VRAM and serving the rest from RAM (q4_dev_tiers.h).
        q4_mem_split ms;
        std::string  refused;
        for (const uint64_t extra : {uint64_t{0}, k_retry_step, 3 * k_retry_step, 7 * k_retry_step}) {
            try {
                ms = place(lay, kv_bytes, di, extra, dev_kv_bytes, dev_kv_ram, dev_tp_bytes);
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
                                     fmt_mib(tiers_->ring_bytes()) +
                                     (tiers_->direct_io_active() ? ", direct I/O)" : ")");
            } else if (tiers_->direct_io_active()) {
                info_.description += " (direct I/O)";
            }
        }
        info_.n_vocab      = hp.n_vocab;
        info_.n_embd        = hp.n_embd;
        info_.n_ctx         = opt.n_ctx;
        info_.n_seq_max     = n_s_;
        info_.n_threads     = f_.cpu_lane ? lane_threads_ : 1;
        info_.kv_type       = opt.kv_type;
        info_.experts_total = (uint64_t) hp.n_layer * hp.n_expert;
        info_.experts_vram  = n_tier[0];
        info_.experts_ram   = n_tier[1];
        // Per-tier trunk expert bytes and per-GPU VRAM breakdown (Monitor's "Where the experts live" & "What fills the GPU")
        {
            const int n_devs = ops_->n_devices();
            info_.vram.assign((size_t) n_devs, q4::backend_vram{});
            for (int dv = 0; dv < n_devs; ++dv) {
                const q4_dev_info dj  = ops_->info(dv);
                q4::backend_vram & vr = info_.vram[(size_t) dv];
                vr.dev     = dv;
                vr.pci     = dj.pci;
                vr.total   = dj.mem_total;
                vr.free    = dj.mem_free;
                vr.kv      = dev_kv_bytes[(size_t) dv];
                vr.kv_ram  = dev_kv_ram[(size_t) dv];
                vr.tp      = dev_tp_bytes[(size_t) dv];
                const uint64_t kt = dev_kv_bytes[(size_t) dv] + dev_tp_bytes[(size_t) dv];
                vr.act     = dev_alloc_bytes_[(size_t) dv] > kt ? (dev_alloc_bytes_[(size_t) dv] - kt) : 0;
                vr.layer_a = 0;
                vr.layer_b = (int32_t) hp.n_layer;
                vr.ctx     = opt.n_ctx;
                vr.tp_n    = opt.tp > 1 ? opt.tp : 0;
            }
            for (uint32_t il = 0; il < hp.n_layer && il < plan_.host.layers.size(); ++il) {
                const q4w_layer & L = plan_.host.layers[il];
                const int         ldev = il < plan_.layer_dev.size() ? plan_.layer_dev[il] : 0;
                for (size_t e = 0; e < L.expert_tier.size(); ++e) {
                    if (L.expert_tier[e] == q4w_tier::vram) {
                        const int edev = (e < L.expert_dev.size() && L.expert_dev[e] >= 0) ? (int) L.expert_dev[e] : ldev;
                        if (edev >= 0 && edev < n_devs) {
                            ++info_.vram[(size_t) edev].slots;
                        }
                    }
                }
            }
            for (const q4w_tensor & t : plan_.tensors) {
                if (t.kind == q4w_kind::host || t.dev < 0) {
                    continue;
                }
                const bool is_mtp = t.layer >= (int) hp.n_layer;
                if (t.experts) {
                    if (t.layer < 0 || (size_t) t.layer >= plan_.host.layers.size()) {
                        continue;
                    }
                    const q4w_layer & L = plan_.host.layers[(size_t) t.layer];
                    for (size_t e = 0; e < L.expert_tier.size(); ++e) {
                        const uint64_t esz = t.expert_size(e);
                        if (L.expert_tier[e] == q4w_tier::vram) {
                            const int edev = (e < L.expert_dev.size() && L.expert_dev[e] >= 0) ? (int) L.expert_dev[e] : t.dev;
                            if (edev >= 0 && edev < n_devs) {
                                if (is_mtp) {
                                    info_.vram[(size_t) edev].drafter += esz;
                                } else {
                                    info_.vram[(size_t) edev].pool += esz;
                                }
                            }
                            if (!is_mtp) {
                                info_.experts_vram_bytes += esz;
                            }
                        } else if (!is_mtp && L.expert_tier[e] == q4w_tier::ram) {
                            info_.experts_ram_bytes += esz;
                        } else if (!is_mtp) {
                            info_.experts_file_bytes += esz;
                        }
                    }
                    continue;
                }
                auto add_dense = [&](int d, uint64_t bytes) {
                    if (d >= 0 && d < n_devs) {
                        if (is_mtp) {
                            info_.vram[(size_t) d].drafter += bytes;
                        } else {
                            info_.vram[(size_t) d].weights += bytes;
                        }
                    }
                };
                if (!t.tp_parts.empty()) {
                    uint64_t tot_rows = 0;
                    for (const q4_tp_part & prt : t.tp_parts) {
                        tot_rows += (uint64_t) std::max<int64_t>(0, prt.rows);
                    }
                    for (const q4_tp_part & prt : t.tp_parts) {
                        const uint64_t b = tot_rows > 0 ? (uint64_t) ((double) t.bytes * (double) prt.rows / (double) tot_rows)
                                                        : t.bytes / (uint64_t) t.tp_parts.size();
                        add_dense(prt.dev, b);
                    }
                } else if (t.head_split && plan_.head_tp > 1) {
                    const uint64_t part = t.bytes / (uint64_t) plan_.head_tp;
                    for (int q = 0; q < plan_.head_tp; ++q) {
                        add_dense(q, part);
                    }
                } else {
                    add_dense(t.dev, t.bytes);
                    if (t.ep_sym && n_devs > 1) {
                        info_.vram[1].tp += t.bytes;
                    } else if ((t.ep_sh == 1 || t.ep_sh == 2) && n_devs > 1) {
                        const uint64_t hb = (t.ep_sh == 2 && t.i8_dense)
                                                ? (uint64_t) t.t->ne[1] * q4::i8g128_row_bytes(t.t->ne[0] / 2)
                                                : t.bytes / 2;
                        add_dense(1, hb);
                    }
                }
            }
        }
        info_.embd_input    = true;  // (pictures: the tower's rows, read like host-decoded token rows)
        info_.mtp           = mtp_;
        info_.verify_window = win_cap_;
        info_.kv_streaming  = kv_win_ > 0;
        info_.gpus          = ops_->n_devices();
        info_.tp            = std::max(1, opt.tp);
        info_.tp_heads      = htp_n_ > 1;
        info_.graphs        = graphs_ || graphs_up_ || fast_graphs_ || mtp_graphs_ || (fast_graphs_ok_ && f_.cpu_lane_min_t > 1);
        info_.hot_cache     = opt.adapt_every > 0 && opt.adapt_swaps > 0 && tiers_->n_ram() + tiers_->n_file() > 0;
        info_.cpu_lane      = f_.cpu_lane;
        info_.direct_io     = tiers_->direct_io_active();
        info_.kv_resident   = (int64_t) kv_win_ * kl_.page_cells;
        info_.kv_host_bytes = kv_host_;
        for (int dv = 1; dv <= n_ep; ++dv) {
            uint64_t held = 0;
            for (uint32_t il = 0; il < plan_.n_planned && il < plan_.host.layers.size(); ++il) {
                for (int8_t x : plan_.host.layers[il].expert_dev) {
                    held += x == dv ? 1 : 0;
                }
            }
            const q4_dev_info dj = ops_->info(dv);
            info_.description += ", expert parallel: " + dj.name + " holds " + std::to_string(held) +
                                 " routed experts (" + fmt_mib(plan_.dev_bytes[(size_t) dv]) + ")";
        }
        info_.description += tp_note_;
        desc_prefix_ = info_.description;
        if (mtp_) {
            desc_suffix_ += m_.mtp_file() != nullptr ? (", external MTP drafter (" + m_.mtp_file()->path() + ")")
                                                     : std::string(", MTP block");
        }
        for (const std::string & n : ms.notes) {  // the memory plan's notes (the KV pages in RAM among them)
            desc_suffix_ += "; " + n;
        }
        refresh_description();
    }

    ~dev_backend() override {
        ple_warm_stop_.store(true, std::memory_order_relaxed);
        if (ple_warm_thr_.joinable()) {
            ple_warm_thr_.join();
        }
        free_all();
    }

    // every device allocation (also of a partly made backend: q4w_release takes a partly uploaded plan)
    void free_all() noexcept {
        try {
            flush_moe_counts(true);
        } catch (...) {
        }
        try {
            ops_->sync(L_);
        } catch (...) {
        }
        try {
            ops_->sync(q4_launch{ 0, q4_queue_copy });
        } catch (...) {
        }
        if (f_.stage_free_ev >= 0) {
            try {
                ops_->event_free(f_.stage_free_ev);
            } catch (...) {
            }
            f_.stage_free_ev = -1;
        }
        if (adapt_ev_ >= 0) {
            try {
                ops_->event_free(adapt_ev_);
            } catch (...) {
            }
            adapt_ev_ = -1;
        }
        if (ops_->n_devices() == 2) {
            try {
                ops_->sync(q4_launch{ 1, q4_queue_compute });
            } catch (...) {
            }
        }
        drop_graphs();
        release_steer();
        for (void * p : allocs_) {
            try {
                ops_->release(0, p, q4_mem::device);
            } catch (...) {
            }
        }
        allocs_.clear();
        for (const auto & dp : ep_allocs_) {
            try {
                ops_->release(dp.first, dp.second, q4_mem::device);
            } catch (...) {
            }
        }
        ep_allocs_.clear();
        for (void * p : taps_dev_) {
            try {
                ops_->release(0, p, q4_mem::device);
            } catch (...) {
            }
        }
        taps_dev_.clear();
        for (void * p : steer_dev_) {
            if (p != nullptr) {
                try {
                    ops_->release(0, p, q4_mem::device);
                } catch (...) {
                }
            }
        }
        steer_dev_[0] = steer_dev_[1] = nullptr;
        for (void * p : {static_cast<void *>(pin_), static_cast<void *>(pin_logits_), static_cast<void *>(pin_rec_),
                         static_cast<void *>(pin_rec2_), static_cast<void *>(pin_top_), static_cast<void *>(pin_argmax_),
                         static_cast<void *>(pin_moe_counts_), static_cast<void *>(lane_h_cur_),
                         static_cast<void *>(lane_h_y_), static_cast<void *>(lane_h_out_),
                         static_cast<void *>(lane_h_idx_), static_cast<void *>(stage_h_gu_),
                         static_cast<void *>(stage_h_dn_), static_cast<void *>(stage_meta_h_),
                         static_cast<void *>(moe_pack_h_)}) {
            if (p != nullptr) {
                try {
                    ops_->release(0, p, q4_mem::host_pinned);
                } catch (...) {
                }
            }
        }
        pin_            = nullptr;
        pin_logits_     = nullptr;
        pin_rec_        = nullptr;
        pin_rec2_       = nullptr;
        pin_top_        = nullptr;
        pin_argmax_     = nullptr;
        pin_moe_counts_ = nullptr;
        lane_h_cur_     = nullptr;
        lane_h_y_       = nullptr;
        lane_h_out_     = nullptr;
        lane_h_idx_     = nullptr;
        stage_h_gu_     = nullptr;
        stage_h_dn_     = nullptr;
        stage_meta_h_   = nullptr;
        moe_pack_h_     = nullptr;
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

    bool cpu_lane_tunable() const override { return cpu_lane_ready_ && tiers_ && (tiers_->n_ram() + tiers_->n_file() > 0); }

    void set_cpu_lane(bool on, int threads = 0) override {
        if (!cpu_lane_ready_) {
            return;
        }
        ops_->sync(L_);
        ops_->sync(q4_launch{0, q4_queue_copy});
        if (adapt_ev_ >= 0) {
            ops_->event_free(adapt_ev_);
            adapt_ev_ = -1;
        }
        if (threads > 0 && threads != lane_threads_) {
            lane_threads_ = threads;
            lane_pool_.reset();
            f_.lane_pool = nullptr;
        }
        if (on && !lane_pool_ && lane_threads_ > 1) {
            lane_pool_.reset(new q4::thread_pool(lane_threads_, q4::numa::mode::cores, false));
        }
        if (on && !lane_async_) {
            lane_async_.reset(new q4_lane_async(lane_pool_ ? lane_pool_->worker_cpu(0) : -1));
        }
        f_.lane_pool    = on ? lane_pool_.get() : nullptr;
        f_.lane_async   = on ? lane_async_.get() : nullptr;
        f_.cpu_lane     = on;
        fast_graphs_    = fast_graphs_ok_ && !on;
        clear_wg_cache();
        info_.cpu_lane  = on;
        info_.graphs    = graphs_ || graphs_up_ || fast_graphs_ || mtp_graphs_ || (fast_graphs_ok_ && f_.cpu_lane && f_.cpu_lane_min_t > 1);
        info_.n_threads = on ? lane_threads_ : 1;
        refresh_description();
    }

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
                b.sequences += sl_.slot_bytes + (uint64_t) pages_->n_pages(s) * kl_.page_bytes +
                               (kraw_host_ ? 0u : kraw_slot_);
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
        c.promotions           = tiers_->promotions();
        const uint64_t vh      = gpu_vram_picks_ + tiers_->vram_hits();
        const uint64_t rf      = tiers_->ram_fetches();
        const uint64_t fp      = tiers_->file_picks();
        c.vram_hits            = vh;
        c.vram_lookups         = vh + rf + fp;
        c.ram_fetches          = rf;
        c.disk_fetches         = tiers_->file_reads();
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
        spec_cut_seq_ = -1;
        if (src == dst) {
            return;
        }
        const std::vector<std::pair<int32_t, int32_t>> pairs = pages_->copy(src, dst);
        for (const auto & pr : pairs) {
            ops_->copy(L_, page_addr(pr.second), page_addr(pr.first), (size_t) kl_.page_bytes);
        }
        ops_->copy(L_, slot_ptr(dst), slot_ptr(src), (size_t) sl_.slot_bytes);
        for (const q4_fwd_htp & X : f_.htp) {  // (tensor parallel by heads: every device's pages and slot)
            const q4_launch Lk{X.dev, q4_queue_compute};
            for (const auto & pr : pairs) {
                ops_->copy(Lk, htp_page_addr(X, pr.second), htp_page_addr(X, pr.first), (size_t) htp_kl_.page_bytes);
            }
            ops_->copy(Lk, X.state + (uint64_t) dst * htp_sl_.slot_bytes, X.state + (uint64_t) src * htp_sl_.slot_bytes,
                       (size_t) htp_sl_.slot_bytes);
        }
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
        for (size_t k = 1; k < f_.htp.size(); ++k) {
            if (f_.htp[k].cell_pos != nullptr) {
                const q4_launch Lk{f_.htp[k].dev, q4_queue_compute};
                ops_->copy(Lk, reinterpret_cast<uint8_t *>(f_.htp[k].cell_pos) + (size_t) dst * cp,
                           reinterpret_cast<const uint8_t *>(f_.htp[k].cell_pos) + (size_t) src * cp, cp);
            }
        }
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

    // --- steering (q4_backend.h steer_table): refusal ablation via q4_dev_ops::steer (abl_dev_/f_.ablate),
    // control vectors via steer_dev_[0]/f_.steer[0] ------------------------------------------------------------
    bool steering(q4::steer_kind) const override { return true; }

    void set_steer(const q4::steer_table & t) override {
        if (t.kind == q4::steer_kind::ablation) {
            const uint32_t n_layer = m_.hp().n_layer;
            if (t.n_embd <= 0 || (uint32_t) t.n_embd != info_.n_embd) {
                throw error("steering: a direction of " + std::to_string(t.n_embd) +
                            " values; the model's hidden size is " + std::to_string(info_.n_embd));
            }
            if (t.scale.size() != (size_t) n_layer) {
                throw error("steering: the table holds " + std::to_string(t.scale.size()) +
                            " layers; the model has " + std::to_string(n_layer));
            }
            if (t.dir.size() < (size_t) n_layer * (size_t) t.n_embd) {
                throw error("steering: the table's directions are shorter than its layers and hidden size");
            }
            for (float v : t.scale) {
                if (!std::isfinite(v)) {
                    throw error("steering: a layer's scale is not a finite number");
                }
            }
            const size_t bytes = (size_t) n_layer * (size_t) t.n_embd * sizeof(float);
            ops_->sync(L_);
            drop_graphs();
            if (abl_dev_ == nullptr) {
                abl_dev_ = static_cast<float *>(ops_->alloc(0, bytes, q4_mem::device));
            }
            ops_->copy(L_, abl_dev_, t.dir.data(), bytes);
            f_.abl_dir   = abl_dev_;
            f_.abl_scale = t.scale;
            return;
        }
        const q4::hparams & hp = m_.hp();
        if (t.n_embd != (int32_t) hp.n_embd) {
            throw error("steering: a direction of " + std::to_string(t.n_embd) + " values; the model's hidden size is " +
                        std::to_string(hp.n_embd));
        }
        if (t.scale.size() > hp.n_layer_all || t.dir.size() < t.scale.size() * (size_t) t.n_embd) {
            throw error("steering: the table's layers or directions do not fit the model");
        }
        const int k = (int) t.kind;
        ops_->sync(L_);
        drop_graphs();
        if (steer_dev_[k] != nullptr) {
            ops_->release(0, steer_dev_[k], q4_mem::device);
            steer_dev_[k] = nullptr;
        }
        const size_t n = t.scale.size() * (size_t) t.n_embd;
        steer_dev_[k]  = n > 0 ? ops_->alloc(0, n * sizeof(float), q4_mem::device) : nullptr;
        if (n > 0) {
            ops_->copy(L_, steer_dev_[k], t.dir.data(), n * sizeof(float));
        }
        steer_scale_[k]    = t.scale;
        f_.steer[k].dir    = static_cast<const float *>(steer_dev_[k]);
        f_.steer[k].scale  = &steer_scale_[k];
        f_.steer[k].add    = t.add;
        f_.steer[k].on     = false;
    }

    void clear_steer(q4::steer_kind kind) override {
        if (kind == q4::steer_kind::ablation) {
            if (abl_dev_ == nullptr) {
                return;
            }
            ops_->sync(L_);
            drop_graphs();
            release_steer();
            return;
        }
        const int k = (int) kind;
        ops_->sync(L_);
        drop_graphs();
        if (steer_dev_[k] != nullptr) {
            ops_->release(0, steer_dev_[k], q4_mem::device);
            steer_dev_[k] = nullptr;
        }
        steer_scale_[k].clear();
        f_.steer[k] = q4_fwd::steer_ref{};
    }

    void seq_write(int32_t seq, std::vector<uint8_t> & out) const override {
        check_seq(seq);
        const int64_t n = seqs_[(size_t) seq].cells.size();
        htp_pull(seq);  // (tensor parallel by heads: the heads' GDN state into the block first)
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
        htp_push(seq);  // (tensor parallel by heads: the heads' GDN state out to every device)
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
        check_seq(seq);
        spec_cut_seq_ = -1;
        f_.ablate     = opt.ablate && f_.abl_dir != nullptr;
        q4::append_result res;
        seq_t &           S    = seqs_[(size_t) seq];
        const int64_t     len0 = S.cells.size();
        if (in.n < 0 || (in.n > 0 && in.tokens == nullptr && in.embd == nullptr)) {
            throw error("append: malformed input");
        }
        if (in.embd != nullptr && in.pos == nullptr) {  // (pictures: rows with their M-RoPE positions, q4_backend.h)
            throw error("append: embedding rows need their positions");
        }
        // this call's steering (append_options::cvec; ablation is handled via f_.ablate)
        f_.steer[0].on = opt.cvec && f_.steer[0].dir != nullptr;
        f_.steer[1].on = false;

        if (len0 + in.n > info_.n_ctx) {
            throw error("append: the sequence would hold " + std::to_string(len0 + in.n) + " inputs, above n_ctx " +
                        std::to_string(info_.n_ctx));
        }
        for (int64_t i = 0; i < in.n && in.tokens != nullptr; ++i) {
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
        const int64_t      V            = info_.n_vocab;
        const bool         all          = opt.logits == q4::logits_mode::all;
        const bool         reuse_logits = (all || opt.logits == q4::logits_mode::last) && opt.logits_out != nullptr && !opt.progress;
        int64_t            cap          = std::min<int64_t>(Tc_, opt.chunk > 0 ? opt.chunk : Tc_);
        std::vector<float> rows;
        if (all) {
            cap = std::min<int64_t>(cap, out_cap_);
            if (reuse_logits) {
                opt.logits_out->resize((size_t) (in.n * V));
            } else {
                rows.resize((size_t) (in.n * V));
            }
        }
        const bool snap_step = !opt.verify_window && opt.spec_cut && spec_cut_max_ >= 2 && in.n >= 2 &&
                               in.n <= spec_cut_max_ && opt.snap_at.empty() && cap >= in.n;
        struct snap_guard {
            bool & flag;
            explicit snap_guard(bool & f, bool on) : flag(f) { flag = on; }
            ~snap_guard() { flag = false; }
        } sg(f_.spec_snap_on, snap_step);
        size_t snap_i = 0;
        try {
            int64_t done      = 0;
            int64_t chunk_idx = 0;
            bool    synced    = false;
            while (done < in.n) {
                int64_t       T             = std::min<int64_t>(cap, in.n - done);
                int32_t       inline_snap_k = -1;
                const auto &  hp            = m_.hp();
                if (snap_i < opt.snap_at.size()) {
                    const bool can_inline_n1 =
                        opt.snap_at[snap_i] == len0 + in.n - 1 && done + T == in.n && T >= 32 && !opt_.repeatable &&
                        f_.fast != 0u && f_.htp.empty() && !opt.verify_window && !rpd_main_.empty() &&
                        fb_ != nullptr && fb_->hc_fast_supported(0) && hp.ssm_d_state == 128 && hp.ssm_d_conv == 4 &&
                        hp.ssm_dt_rank > 0 && hp.ssm_dt_rank <= 128 &&
                        ((hp.hc_dim() & 3) == 0) && (hp.kpool == 0 || T >= hp.kpool);
                    if (can_inline_n1) {
                        inline_snap_k = rpd_take();
                    }
                    if (inline_snap_k < 0) {
                        T = std::min<int64_t>(T, opt.snap_at[snap_i] - (len0 + done));
                    }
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
                si.tokens = in.tokens != nullptr ? in.tokens + done : nullptr;
                si.embd   = in.embd != nullptr ? in.embd + done * (int64_t) m_.hp().n_embd : nullptr;
                si.pos    = in.pos != nullptr ? in.pos + done * (in.embd != nullptr ? 4 : 1) : nullptr;
                si.n_out  = n_out;
                si.slot   = seq;
                const bool bf16_io   = T >= 64 && !opt_.repeatable && f_.fast != 0u && f_.htp.empty() &&
                                       step_pool_ != nullptr && fb_ != nullptr && fb_->hc_fast_supported(0) &&
                                       !f_.buf.empty() && f_.buf[0] != nullptr && ((m_.hp().n_embd & 3) == 0);
                const bool ple_pinned = (chunk_idx == 0 && pin_rec_ != nullptr) ||
                                        (chunk_idx == 1 && pin_rec2_ != nullptr);
                const bool ple_async  = bf16_io && ple_pinned && m_.hp().has_ple() && !m_.hp().is_ple.empty() &&
                                        !m_.hp().is_ple[0];
                si.flags  = (opt_.repeatable ? q4_step_repeatable : 0) |
                            (opt.verify_window ? (q4_step_window | (win_rows_ ? q4_step_win_rows : 0)) : 0) |
                            (bf16_io ? 64 : 0) | (ple_async ? 128 : 0);
                uint8_t *     rec = align16((chunk_idx == 0 && pin_rec_ != nullptr)  ? pin_rec_
                                          : (chunk_idx == 1 && pin_rec2_ != nullptr) ? pin_rec2_
                                                                                     : rec_h_.data());
                const q4_step st  = builder_->build(S.cells, si, rec);
                ++chunk_idx;
                upload_record(rec, bf16_io, ple_async);
                if (has_sep_mtp_embd_) {
                    upload_mtp_embd(si.tokens, si.embd, T);
                }
                f_.kv_slot_has_host = f_.kv_stage != nullptr && pages_->n_on_dev(st.slot) < pages_->n_pages(st.slot);
                wait_adapt();
                struct pfs_guard {
                    uint8_t *& p;
                    pfs_guard(uint8_t *& ptr, uint8_t * v) : p(ptr) { p = v; }
                    ~pfs_guard() { p = nullptr; }
                } pfsg(f_.prefill_snap_rp,
                       inline_snap_k >= 0 ? static_cast<uint8_t *>(rpd_main_[(size_t) inline_snap_k]) : nullptr);
                graph_step(st, 0, [&] { q4_dev_forward_step(f_, st); });
                f_.prefill_snap_rp = nullptr;
                if (f_.moe_counts != nullptr) {
                    moe_counts_dirty_ = true;
                    moe_counts_toks_ += T;
                }
                synced = false;
                if (n_out > 0) {
                    float * dst = nullptr;
                    if (all) {
                        dst = (reuse_logits ? opt.logits_out->data() : rows.data()) + done * V;
                    } else if (reuse_logits) {
                        opt.logits_out->resize((size_t) V);
                        dst = opt.logits_out->data();
                    } else {
                        rows.resize((size_t) V);
                        dst = rows.data();
                    }
                    read_logits(dst, (size_t) (n_out * V));
                    synced = true;
                }
                for (size_t k = 0; k < tap_ids_.size(); ++k) {
                    std::vector<float> & tr  = taps_[seq][k];
                    const size_t         old = tr.size();
                    tr.resize(old + (size_t) (T * info_.n_embd));
                    ops_->copy(L_, tr.data() + old, f_.tap_rows[k], (size_t) (T * info_.n_embd) * sizeof(float));
                    synced = false;
                }
                done += T;
                counters_.inputs += (uint64_t) T;
                res.n_done = done;
                if (inline_snap_k >= 0) {
                    rp_t r;
                    r.pos                      = len0 + done - 1;
                    const int32_t id           = next_rp_++;
                    r.dslot                    = inline_snap_k;
                    rpd_owner_[inline_snap_k]  = id;
                    rps_[id]                   = std::move(r);
                    q4::restore_point p;
                    p.id    = id;
                    p.pos   = len0 + done - 1;
                    p.bytes = sl_.slot_bytes;
                    res.snaps.push_back(p);
                    ++snap_i;
                }
                if (snap_i < opt.snap_at.size() && len0 + done == opt.snap_at[snap_i]) {
                    res.snaps.push_back(rp_take(seq));
                    ++snap_i;
                    synced = false;
                }
                if (opt.progress && !opt.progress(done, in.n) && done < in.n) {
                    break;
                }
            }
            if (!synced) {
                ops_->sync(L_);
                if (ops_->n_devices() == 2) {
                    ops_->sync(q4_launch{ 1, q4_queue_compute });
                }
            }
            if (snap_step && res.n_done == in.n) {
                spec_cut_seq_  = seq;
                spec_cut_len0_ = len0;
                spec_cut_len1_ = len0 + in.n;
            }
        } catch (...) {
            for (const q4::restore_point & r : res.snaps) {
                rp_free(r.id);
            }
            throw;
        }
        pages_->truncate(seq, S.cells.size());
        upload_pages(false);
        // the hot cache: after enough routed inputs the hottest experts move up a tier (queued after this call's
        // work; the next call's steps read them where they are then)
        adapt_seen_ += res.n_done;
        const bool do_adapt = opt_.adapt_every > 0 && adapt_seen_ >= opt_.adapt_every;
        flush_moe_counts(do_adapt);
        if (do_adapt) {
            adapt_seen_ = 0;
            run_adapt();
        }
        if (opt.verify_window && res.n_done == in.n) {
            win_seq_  = seq;
            win_len0_ = len0;
            win_len1_ = len0 + in.n;
        }
        if (res.n_done == in.n && opt.logits_out != nullptr) {
            if (opt.logits == q4::logits_mode::none) {
                opt.logits_out->clear();
            } else if (!reuse_logits) {
                *opt.logits_out = std::move(rows);
            }
        }
        return res;
    }

    bool append_argmax(int32_t seq, const q4::seq_input & in, const q4::append_options & opt,
                       std::vector<int32_t> & ids_out, q4::append_result & res_out) override {
        if (!f_.fast || opt.verify_window || pin_argmax_ == nullptr || f_.argmax_out[0] == nullptr ||
            !fb_->argmax_supported(0) || in.n <= 0 || opt.logits == q4::logits_mode::none || !opt.snap_at.empty() ||
            !tap_ids_.empty() || opt.progress) {
            return false;
        }
        const int64_t cap = std::min<int64_t>(std::min<int64_t>(Tc_, out_cap_), opt.chunk > 0 ? opt.chunk : Tc_);
        if (in.n > cap) {
            return false;
        }
        check_seq(seq);
        spec_cut_seq_ = -1;
        if (win_seq_ == seq) {
            win_seq_ = -1;
        }
        res_out       = q4::append_result{};
        ids_out.clear();
        seq_t &       S    = seqs_[(size_t) seq];
        const int64_t len0 = S.cells.size();
        if (in.tokens == nullptr && in.embd == nullptr) {
            throw error("append: malformed input");
        }
        if (in.embd != nullptr && in.pos == nullptr) {
            throw error("append: embedding rows need their positions");
        }
        f_.ablate      = opt.ablate && f_.abl_dir != nullptr;
        f_.steer[0].on = opt.cvec && f_.steer[0].dir != nullptr;
        f_.steer[1].on = false;
        if (len0 + in.n > info_.n_ctx) {
            throw error("append: the sequence would hold " + std::to_string(len0 + in.n) + " inputs, above n_ctx " +
                        std::to_string(info_.n_ctx));
        }
        for (int64_t i = 0; i < in.n && in.tokens != nullptr; ++i) {
            if (in.tokens[i] < 0 || (uint32_t) in.tokens[i] >= info_.n_vocab) {
                throw error("append: token " + std::to_string(in.tokens[i]) + " is outside the vocabulary");
            }
        }
        if (!pages_->reserve(seq, len0 + in.n)) {
            throw error("append: no room in the KV pages");
        }
        upload_pages(false);
        const int32_t n_out     = opt.logits == q4::logits_mode::all ? (int32_t) in.n : 1;
        const bool    snap_step = opt.spec_cut && spec_cut_max_ >= 2 && in.n >= 2 && in.n <= spec_cut_max_;
        const bool    tp2_arg   = q4_dev_can_sym_tp2(f_, in.n) && plan_.dev.output.tp != nullptr &&
                             plan_.dev.output.tp->n_parts == 2 && plan_.dev.output.tp->parts[0].dev == 0 &&
                             plan_.dev.output.tp->parts[1].dev == 1 && plan_.dev_sym.head_down.data != nullptr &&
                             plan_.dev_sym.head_up.data != nullptr && f_.argmax_out[1] != nullptr &&
                             fb_->argmax_supported(1);
        struct argmax_guard {
            q4_fwd & f;
            argmax_guard(q4_fwd & ff, bool snap, bool tp2) : f(ff) {
                f.spec_snap_on = snap;
                f.argmax_only  = true;
                f.argmax_tp2   = tp2;
            }
            ~argmax_guard() {
                f.spec_snap_on = false;
                f.argmax_only  = false;
                f.argmax_tp2   = false;
            }
        } guard(f_, snap_step, tp2_arg);
        q4_step_input si;
        si.T      = in.n;
        si.tokens = in.tokens;
        si.embd   = in.embd;
        si.pos    = in.pos;
        si.n_out  = n_out;
        si.slot   = seq;
        si.flags  = opt_.repeatable ? q4_step_repeatable : 0;
        int32_t match_n = 0;
        if (!opt_.repeatable && in.tokens != nullptr && in.pos == nullptr && seq == pre_seq_ && len0 == pre_len0_ &&
            pre_n_ > 0) {
            const int32_t pos0 = S.cells.pos_max() + 1;
            const int32_t lim  = std::min<int32_t>((int32_t) in.n, pre_n_);
            while (match_n < lim && in.tokens[match_n] == pre_tok_[match_n] && (pos0 + match_n) == pre_pos_[match_n]) {
                ++match_n;
            }
        }
        pre_seq_ = -1;
        pre_n_   = 0;
        if (match_n > 0) {
            si.flags |= (match_n << 8);
        }
        if ((f_.htp.empty() || f_.sym_ok) && !opt_.repeatable && in.n <= 8) {
            si.flags |= 4096;
        }
        uint8_t *     rec = align16(pin_rec_ != nullptr ? pin_rec_ : rec_h_.data());
        const q4_step st  = builder_->build(S.cells, si, rec);
        if (match_n > 0) {
            const size_t nb = (size_t) match_n * (size_t) m_.hp().n_embd * sizeof(float);
            std::memcpy(rec + st.off_embd, pre_embd_.data(), nb);
            if (m_.hp().has_ple()) {
                std::memcpy(rec + st.off_ple, pre_ple_.data(), nb);
            }
        }
        upload_record(rec);
        if (has_sep_mtp_embd_) {
            upload_mtp_embd(si.tokens, si.embd, in.n);
        }
        f_.kv_slot_has_host = f_.kv_stage != nullptr && pages_->n_on_dev(st.slot) < pages_->n_pages(st.slot);
        wait_adapt();
        graph_step(st, 0, [&] { q4_dev_forward_step(f_, st); });
        if (f_.moe_counts != nullptr) {
            moe_counts_dirty_ = true;
            moe_counts_toks_ += in.n;
        }
        const size_t n_copy = (size_t) (tp2_arg ? (2 * n_out) : n_out);
        ops_->copy(L_, pin_argmax_, f_.argmax_out[0], n_copy * sizeof(q4a_argmax));
        ops_->sync(L_);
        ids_out.resize((size_t) n_out);
        const int64_t r0 = in.n - n_out;
        for (int32_t r = 0; r < n_out; ++r) {
            q4a_argmax best = pin_argmax_[r];
            if (tp2_arg) {
                const q4a_argmax p1 = pin_argmax_[n_out + r];
                best.bad |= p1.bad;
                if (best.id < 0 || (p1.id >= 0 && (p1.v > best.v || (p1.v == best.v && p1.id < best.id)))) {
                    best.v  = p1.v;
                    best.id = p1.id;
                }
            }
            if (best.bad != 0u || best.id < 0) {
                throw error("non-finite logits (NaN or infinity) at position " +
                            std::to_string((long long) (len0 + r0 + r + 1)) + ": the conversation's state was dropped");
            }
            ids_out[(size_t) r] = best.id;
        }
        counters_.inputs += (uint64_t) in.n;
        res_out.n_done = in.n;
        if (snap_step) {
            spec_cut_seq_  = seq;
            spec_cut_len0_ = len0;
            spec_cut_len1_ = len0 + in.n;
        }
        pages_->truncate(seq, S.cells.size());
        upload_pages(false);
        adapt_seen_ += res_out.n_done;
        const bool do_adapt = opt_.adapt_every > 0 && adapt_seen_ >= opt_.adapt_every;
        flush_moe_counts(do_adapt);
        if (do_adapt) {
            adapt_seen_ = 0;
            run_adapt();
        }
        return true;
    }

    void step_batch(const std::vector<q4::step_input> & in) override {
        std::vector<q4::step_input> valid;
        valid.reserve(in.size());
        bool dup_seq   = false;
        bool any_steer = false;
        for (const q4::step_input & s : in) {
            if (s.seq < 0 || s.logits_out == nullptr) {
                continue;
            }
            if ((s.cvec && f_.steer[0].dir != nullptr) || (s.ablate && f_.abl_dir != nullptr)) {
                any_steer = true;
            }
            for (const q4::step_input & prev : valid) {
                if (prev.seq == s.seq) {
                    dup_seq = true;
                }
            }
            valid.push_back(s);
        }
        if (valid.size() <= 1 || dup_seq || any_steer || !tap_ids_.empty()) {
            q4::backend::step_batch(in);
            return;
        }
        spec_cut_seq_  = -1;
        win_seq_       = -1;
        f_.ablate      = false;
        f_.steer[0].on = false;
        f_.steer[1].on = false;
        const int64_t V     = info_.n_vocab;
        const int32_t max_b = std::min<int32_t>(out_cap_, Tc_);
        for (size_t off = 0; off < valid.size(); off += (size_t) max_b) {
            const int32_t B = (int32_t) std::min<size_t>((size_t) max_b, valid.size() - off);
            if (B == 1) {
                q4::backend::step_batch({valid[off]});
                continue;
            }
            std::vector<q4_cells *>    cells_p((size_t) B);
            std::vector<int32_t>       toks((size_t) B), slots((size_t) B);
            std::vector<q4_batch_item> bitems((size_t) B);
            for (int32_t b = 0; b < B; ++b) {
                const q4::step_input & s = valid[off + (size_t) b];
                check_seq(s.seq);
                if (s.token < 0 || (uint32_t) s.token >= info_.n_vocab) {
                    throw error("step_batch: token " + std::to_string(s.token) + " is outside the vocabulary");
                }
                seq_t & S = seqs_[(size_t) s.seq];
                if (S.cells.size() + 1 > info_.n_ctx) {
                    throw error("step_batch: sequence would pass n_ctx " + std::to_string(info_.n_ctx));
                }
                if (!pages_->reserve(s.seq, S.cells.size() + 1)) {
                    throw error("step_batch: no room in the KV pages");
                }
                cells_p[(size_t) b] = &S.cells;
                toks[(size_t) b]    = s.token;
                slots[(size_t) b]   = s.seq;
            }
            upload_pages(false);

            const int32_t      n_rot = (int32_t) m_.hp().n_rot;
            std::vector<float> pool_rope_h((size_t) B * (size_t) std::max<int32_t>(1, n_rot), 0.0f);
            bool               any_pool = false;
            const int32_t      flags    = opt_.repeatable ? q4_step_repeatable : 0;
            uint8_t *          rec      = align16((B <= 8 && pin_rec_ != nullptr) ? pin_rec_ : rec_h_.data());
            const q4_step      st =
                builder_->build_batch(cells_p.data(), toks.data(), slots.data(), B, flags, rec, bitems.data(),
                                      pool_rope_h.data(), &any_pool);
            for (int32_t b = 0; b < B; ++b) {
                bitems[(size_t) b].has_host =
                    f_.kv_stage != nullptr && pages_->n_on_dev(slots[(size_t) b]) < pages_->n_pages(slots[(size_t) b]);
            }
            upload_record(rec);
            if (any_pool && n_rot > 0) {
                ops_->copy(L_, f_.batch_pool_rope, pool_rope_h.data(), (size_t) ((int64_t) B * n_rot) * sizeof(float));
            }
            if (has_sep_mtp_embd_) {
                upload_mtp_embd(toks.data(), nullptr, B);
            }
            wait_adapt();
            q4_dev_forward_batch_step(f_, st, bitems.data(), B);
            if (f_.moe_counts != nullptr) {
                moe_counts_dirty_ = true;
                moe_counts_toks_ += B;
            }

            batch_lg_.resize((size_t) ((int64_t) B * V));
            read_logits(batch_lg_.data(), (size_t) ((int64_t) B * V));
            for (int32_t b = 0; b < B; ++b) {
                std::vector<float> & dst = *valid[off + (size_t) b].logits_out;
                dst.resize((size_t) V);
                std::memcpy(dst.data(), batch_lg_.data() + (int64_t) b * V, (size_t) V * sizeof(float));
                pages_->truncate(slots[(size_t) b], cells_p[(size_t) b]->size());
            }
            upload_pages(false);
            counters_.inputs += (uint64_t) B;
            adapt_seen_ += B;
            const bool do_adapt = opt_.adapt_every > 0 && adapt_seen_ >= opt_.adapt_every;
            flush_moe_counts(do_adapt);
            if (do_adapt) {
                adapt_seen_ = 0;
                run_adapt();
            }
        }
    }

    q4::restore_point rp_take(int32_t seq) override {
        check_seq(seq);
        const int64_t len = seqs_[(size_t) seq].cells.size();
        if (len <= 0) {
            throw error("rp_take: the sequence is empty");
        }
        rp_t r;
        r.pos            = len;
        const int32_t id = next_rp_++;
        const int32_t k  = rpd_take();
        if (k >= 0) {  // a device slot: the block (and each device's heads' block) copied on the device
            r.dslot       = k;
            rpd_owner_[k] = id;
            ops_->copy(L_, rpd_main_[(size_t) k], slot_ptr(seq), (size_t) sl_.slot_bytes);
            for (size_t d = 0; d < f_.htp.size(); ++d) {
                const q4_fwd_htp & X = f_.htp[d];
                ops_->copy(q4_launch{X.dev, q4_queue_compute}, rpd_htp_[d][(size_t) k],
                           X.state + (uint64_t) seq * htp_sl_.slot_bytes, (size_t) htp_sl_.slot_bytes);
            }
        } else {
            r.state.resize((size_t) sl_.slot_bytes);
            htp_pull(seq);  // (tensor parallel by heads: the heads' state into the block first)
            ops_->copy(L_, r.state.data(), slot_ptr(seq), (size_t) sl_.slot_bytes);
        }
        rps_[id] = std::move(r);
        q4::restore_point p;
        p.id    = id;
        p.pos   = len;
        p.bytes = sl_.slot_bytes;
        return p;
    }

    void rp_free(int32_t rp) override {
        auto it = rps_.find(rp);
        if (it != rps_.end() && it->second.dslot >= 0) {
            rpd_owner_[(size_t) it->second.dslot] = -1;
        }
        rps_.erase(rp);
    }

    // ---- restore points in device slots (a draft round's: the state block is tens of MB, its copy to the host and
    // back cost more than the round): rpd_slots_ slots on the first device (and each head device's share with the
    // heads split); when they are all held the oldest point moves to the host, so the newest - the ones a round
    // restores - stay on the device
    int32_t rpd_take() {
        if (rpd_main_.empty()) {
            return -1;
        }
        for (size_t k = 0; k < rpd_owner_.size(); ++k) {
            if (rpd_owner_[k] < 0) {
                return (int32_t) k;
            }
        }
        size_t oldest = 0;  // (ids grow: the smallest id is the oldest)
        for (size_t k = 1; k < rpd_owner_.size(); ++k) {
            oldest = rpd_owner_[k] < rpd_owner_[oldest] ? k : oldest;
        }
        rp_to_host(rpd_owner_[oldest]);
        return (int32_t) oldest;
    }

    // a device point's block to the host: the first device's block, then each head device's heads written into it
    // at their places in the reference layout (htp_move's runs)
    void rp_to_host(int32_t id) {
        rp_t &        r = rps_.at(id);
        const int32_t k = r.dslot;
        r.state.resize((size_t) sl_.slot_bytes);
        ops_->copy(L_, r.state.data(), rpd_main_[(size_t) k], (size_t) sl_.slot_bytes);
        const q4::hparams & hp  = m_.hp();
        const int           n   = (int) f_.htp.size();
        const uint64_t      dcm = hp.ssm_d_conv > 0 ? hp.ssm_d_conv - 1 : 0;
        const uint64_t      SS  = (uint64_t) hp.ssm_d_state * hp.ssm_d_state;
        for (int d = 0; d < n; ++d) {
            const q4_launch     Ld{f_.htp[(size_t) d].dev, q4_queue_compute};
            const q4w_gdn_heads g  = q4w_gdn_split(hp, d, n);
            const uint8_t *     ls = static_cast<const uint8_t *>(rpd_htp_[(size_t) d][(size_t) k]);
            for (int32_t il : gdn_layers_) {
                for (const auto & run : id_runs(g.channels)) {
                    ops_->copy(Ld, r.state.data() + sl_.conv[(size_t) il] + (uint64_t) run[1] * dcm * 4,
                               ls + htp_sl_.conv[(size_t) il] + (uint64_t) run[0] * dcm * 4, (size_t) (run[2] * dcm * 4));
                }
                for (const auto & run : id_runs(g.vheads)) {
                    ops_->copy(Ld, r.state.data() + sl_.ssm[(size_t) il] + (uint64_t) run[1] * SS * 4,
                               ls + htp_sl_.ssm[(size_t) il] + (uint64_t) run[0] * SS * 4, (size_t) (run[2] * SS * 4));
                }
            }
        }
        rpd_owner_[(size_t) k] = -1;
        r.dslot                = -1;
    }

    void seq_restore(int32_t seq, int32_t rp) override {
        check_seq(seq);
        spec_cut_seq_ = -1;
        pre_seq_      = -1;
        pre_n_        = 0;
        if (win_seq_ == seq) {
            win_seq_ = -1;
        }
        auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error("seq_restore: unknown restore point " + std::to_string(rp));
        }
        seq_t & S = seqs_[(size_t) seq];
        if (S.cells.size() < it->second.pos) {
            throw error("seq_restore: the sequence holds fewer inputs than the restore point");
        }
        if (it->second.dslot >= 0) {  // a device point: copied back on each device
            const size_t k = (size_t) it->second.dslot;
            ops_->copy(L_, slot_ptr(seq), rpd_main_[k], (size_t) sl_.slot_bytes);
            for (size_t d = 0; d < f_.htp.size(); ++d) {
                const q4_fwd_htp & X = f_.htp[d];
                ops_->copy(q4_launch{X.dev, q4_queue_compute}, X.state + (uint64_t) seq * htp_sl_.slot_bytes,
                           rpd_htp_[d][k], (size_t) htp_sl_.slot_bytes);
            }
            S.cells.truncate(it->second.pos);
            pages_->truncate(seq, it->second.pos);
            upload_pages(false);
            return;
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
        htp_push(seq);  // (tensor parallel by heads: the block's heads' state out to every device)
        S.cells.truncate(it->second.pos);
        pages_->truncate(seq, it->second.pos);
        if (win_seq_ == seq) {
            win_seq_ = -1;
        }
        upload_pages(false);
    }

    int32_t seq_cut_max() const override { return spec_cut_max_; }

    bool seq_cut(int32_t seq, int64_t new_len) override {
        check_seq(seq);
        if (seq != spec_cut_seq_ || new_len <= spec_cut_len0_ || new_len >= spec_cut_len1_) {
            return false;
        }
        const int64_t idx = new_len - spec_cut_len0_ - 1;
        spec_cut_seq_     = -1;
        pre_seq_          = -1;
        pre_n_            = 0;
        if (win_seq_ == seq) {
            win_seq_ = -1;
        }
        const q4::hparams & hp = m_.hp();
        const uint64_t      D  = hp.hc_dim();
        if (!f_.htp.empty()) {
            for (size_t d = 0; d < f_.htp.size(); ++d) {
                const q4_fwd_htp & X = f_.htp[d];
                ops_->copy(q4_launch{ X.dev, q4_queue_compute }, X.state + (uint64_t) seq * htp_sl_.slot_bytes,
                           f_.spec_snap_htp[d] + (uint64_t) idx * htp_sl_.slot_bytes, (size_t) htp_sl_.slot_bytes);
            }
            if (f_.spec_snap_ple0 != nullptr && sl_.ple_hist != q4_none) {
                ops_->copy(L_, slot_ptr(seq) + sl_.ple_hist,
                           f_.spec_snap_ple0 + (uint64_t) idx * f_.spec_snap_ple0_stride,
                           (size_t) f_.spec_snap_ple0_stride);
            }
        } else if (spec_snap_bf16_) {
            const uint64_t half_sb = sl_.slot_bytes >> 1;
            fb_->bf16_to_f32(L_, reinterpret_cast<float *>(slot_ptr(seq)),
                             reinterpret_cast<const uint16_t *>(f_.spec_snap_main + (uint64_t) idx * half_sb),
                             sl_.slot_bytes >> 2);
        } else {
            ops_->copy(L_, slot_ptr(seq), f_.spec_snap_main + (uint64_t) idx * sl_.slot_bytes, (size_t) sl_.slot_bytes);
        }
        ops_->copy(L_, slot_ptr(seq) + sl_.last_h, f_.spec_snap_last_h + (uint64_t) idx * D,
                   (size_t) D * sizeof(float));
        const int64_t kp = (int64_t) hp.kpool;
        const int64_t r  = kp > 0 ? new_len % kp : 0;
        if (r > 0) {
            const uint64_t rb = kraw_row_bytes();
            for (int32_t il : attn_layers_) {
                if (plan_.dev.layers[(size_t) il].qsa && sl_.pool[(size_t) il] != q4_none) {
                    ops_->copy(L_, slot_ptr(seq) + sl_.pool[(size_t) il],
                               kraw_ptr(seq, il) + (uint64_t) (new_len - r) * rb, (size_t) ((uint64_t) r * rb));
                }
            }
            for (int32_t il : mtp_layers_) {
                if (plan_.dev.layers[(size_t) il].qsa && sl_.pool[(size_t) il] != q4_none) {
                    ops_->copy(L_, slot_ptr(seq) + sl_.pool[(size_t) il],
                               kraw_ptr(seq, il) + (uint64_t) (new_len - r) * rb, (size_t) ((uint64_t) r * rb));
                }
            }
        }
        seqs_[(size_t) seq].cells.truncate(new_len);
        pages_->truncate(seq, new_len);
        upload_pages(false);
        return true;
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
        if (spec_cut_seq_ == seq) {
            spec_cut_seq_ = -1;
        }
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
        const rp_t &         r   = it->second;
        std::vector<uint8_t> tmp;
        const uint8_t *      src = r.state.data();
        if (r.dslot >= 0) {
            tmp.resize((size_t) sl_.slot_bytes);
            const int32_t k = r.dslot;
            ops_->copy(L_, tmp.data(), rpd_main_[(size_t) k], (size_t) sl_.slot_bytes);
            const q4::hparams & hp  = m_.hp();
            const int           n   = (int) f_.htp.size();
            const uint64_t      dcm = hp.ssm_d_conv > 0 ? hp.ssm_d_conv - 1 : 0;
            const uint64_t      SS  = (uint64_t) hp.ssm_d_state * hp.ssm_d_state;
            for (int d = 0; d < n; ++d) {
                const q4_launch     Ld{f_.htp[(size_t) d].dev, q4_queue_compute};
                const q4w_gdn_heads g  = q4w_gdn_split(hp, d, n);
                const uint8_t *     ls = static_cast<const uint8_t *>(rpd_htp_[(size_t) d][(size_t) k]);
                for (int32_t il : gdn_layers_) {
                    for (const auto & run : id_runs(g.channels)) {
                        ops_->copy(Ld, tmp.data() + sl_.conv[(size_t) il] + (uint64_t) run[1] * dcm * 4,
                                   ls + htp_sl_.conv[(size_t) il] + (uint64_t) run[0] * dcm * 4,
                                   (size_t) (run[2] * dcm * 4));
                    }
                    for (const auto & run : id_runs(g.vheads)) {
                        ops_->copy(Ld, tmp.data() + sl_.ssm[(size_t) il] + (uint64_t) run[1] * SS * 4,
                                   ls + htp_sl_.ssm[(size_t) il] + (uint64_t) run[0] * SS * 4,
                                   (size_t) (run[2] * SS * 4));
                    }
                }
            }
            ops_->sync(L_);
            for (int d = 0; d < n; ++d) {
                if (f_.htp[(size_t) d].dev != L_.dev) {
                    ops_->sync(q4_launch{f_.htp[(size_t) d].dev, q4_queue_compute});
                }
            }
            src = tmp.data();
        }
        st_writer    w{out};
        w.u32(k_fixed_magic);
        w.u32(k_fixed_version);
        put_geometry(w);
        w.u64((uint64_t) r.pos);
        w.u32((uint32_t) gdn_layers_.size());
        for (int32_t il : gdn_layers_) {
            put_slot_bytes(w, src, sl_.conv[(size_t) il], m_.hp().gdn_conv_state_floats());
            put_slot_bytes(w, src, sl_.ssm[(size_t) il], m_.hp().gdn_ssm_state_floats());
        }
        put_slot_bytes(w, src, sl_.ple_hist, m_.hp().ple_state_floats());
        put_slot_bytes(w, src, sl_.last_h, m_.hp().hc_dim());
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
        spec_cut_seq_ = -1;
        if (!mtp_ || n_max <= 0) {
            return 0;
        }
        if (last < 0 || (uint32_t) last >= info_.n_vocab) {
            throw error("draft: token " + std::to_string(last) + " is outside the vocabulary");
        }
        seq_t &       S    = seqs_[(size_t) seq];
        const int64_t len  = S.cells.size();
        const int64_t V    = info_.n_vocab;
        const int32_t npg0 = pages_->n_pages(seq);
        n_max              = (int32_t) std::min<int64_t>(n_max, info_.n_ctx - len);
        if (n_max <= 0 || !pages_->reserve(seq, len + n_max)) {
            return 0;
        }
        const bool pg_changed = pages_->n_pages(seq) != npg0;
        if (pg_changed) {
            upload_pages(false);
        }
        const uint64_t       pool_off = sl_.pool.size() > m_.hp().n_layer ? sl_.pool[m_.hp().n_layer] : q4_none;
        const bool           pool_dev = pool_off != q4_none && mtp_pool_save_ != nullptr && mtp_pool_bytes_ > 0;
        std::vector<uint8_t> pool_save;
        if (pool_off != q4_none) {
            if (pool_dev) {
                ops_->copy(L_, mtp_pool_save_, slot_ptr(seq) + pool_off, (size_t) mtp_pool_bytes_);
            } else {
                pool_save.resize((size_t) ((uint64_t) m_.hp().kpool *
                                           q4_kv_row_bytes(kv_type_, (int32_t) m_.hp().indexer_head_size)));
                ops_->copy(L_, pool_save.data(), slot_ptr(seq) + pool_off, pool_save.size());
            }
        }
        const auto put_back = [&]() {
            if (pool_off != q4_none) {
                if (pool_dev) {
                    ops_->copy(L_, slot_ptr(seq) + pool_off, mtp_pool_save_, (size_t) mtp_pool_bytes_);
                } else {
                    ops_->copy(L_, slot_ptr(seq) + pool_off, pool_save.data(), pool_save.size());
                }
            }
            S.cells.truncate(len);
            pages_->truncate(seq, len);
            if (pg_changed) {
                upload_pages(false);
            }
            if (!pool_dev) {
                ops_->sync(L_);
            }
        };
        const q4_wdesc & Wout    = plan_.dev.mtp_output.data != nullptr ? plan_.dev.mtp_output : plan_.dev.output;
        const bool       tp2_top = Wout.tp != nullptr && Wout.tp->n_parts == 2 && Wout.tp->parts[0].dev == 0 &&
                             Wout.tp->parts[1].dev == 1 && f_.tp_mb && f_.draft_top[1] != nullptr &&
                             fb_->topk10_supported(1);
        const bool use_gpu_top = f_.fast && pin_top_ != nullptr && f_.draft_top[0] != nullptr &&
                                 fb_->topk10_supported(0) && (Wout.tp == nullptr || tp2_top);
        try {
            float *        h[2] = {q4_dev_mtp_h(f_, 0), q4_dev_mtp_h(f_, 1)};
            const uint64_t D    = m_.hp().hc_dim();
            const bool     use_dev_pick = !use_gpu_top && draft_buf_ != nullptr;
            if (!use_gpu_top && !use_dev_pick) {
                draft_lg_.resize((size_t) V);
            }
            ops_->copy(L_, h[0], slot_ptr(seq) + sl_.last_h, (size_t) D * sizeof(float));
            static const float cum_next_floor = []() -> float {
                if (const char * ev = std::getenv("MAYA_Q4_DRAFT_CUM_NEXT")) {
                    return std::max(0.0f, std::min(1.0f, std::strtof(ev, nullptr)));
                }
                return 0.20f;
            }();
            // Adaptive BPE-prefix draft shortlist for large FITQ plain8 vocabularies (e.g. Qwen4 248,320 -> 49K/65K/98K
            // or 147K rows): lossless because every draft token is verified against the full exact trunk lm_head,
            // zero extra VRAM, and auto-expands when high-ID tokens appear in context. On TP2, shortlists <= P0.rows
            // run entirely on GPU 0 without any TP2 broadcast/gather round-trips.
            int32_t          draft_vocab = 0;
            const q4_wdesc & Wshort      = (tp2_top && Wout.tp->parts[0].row0 == 0) ? Wout.tp->parts[0].w : Wout;
            const int32_t    short_lim   = (tp2_top && Wout.tp->parts[0].row0 == 0) ? Wout.tp->parts[0].rows : (int32_t) V;
            const bool       short_ok =
                !opt_.repeatable && use_gpu_top &&
                (Wout.tp == nullptr || (tp2_top && Wout.tp->parts[0].row0 == 0 && Wout.tp->parts[0].rows >= 98304)) &&
                Wshort.data != nullptr && q4::is_fitq_type(Wshort.type) && Wshort.fq != nullptr &&
                Wshort.fq->repacked && Wshort.fq->rows_map == nullptr && V >= 147456 && Wshort.fq_slice >= 0 &&
                Wshort.fq_slice < Wshort.fq->n_slices && Wshort.fq->slices[Wshort.fq_slice].rot_out <= 128;
            if (short_ok) {
                static const int32_t env_dv = []() -> int32_t {
                    if (const char * ev = std::getenv("MAYA_Q4_DRAFT_VOCAB")) {
                        return std::atoi(ev);
                    }
                    return -1;
                }();
                if (env_dv >= 0) {
                    draft_vocab = (env_dv > 0 && env_dv <= short_lim && env_dv < (int32_t) V && (env_dv % 128) == 0)
                                      ? env_dv
                                      : 0;
                } else {
                    const int64_t n_scan    = std::min<int64_t>(len, 64);
                    const int32_t spec_cut  = (int32_t) std::max<int64_t>(0, V - 512);
                    int32_t       n_tok     = 0;
                    int32_t       n_hi_48k  = 0;
                    int32_t       n_hi_64k  = 0;
                    int32_t       n_hi_96k  = 0;
                    int32_t       n_hi_144k = 0;
                    auto          note_tok  = [&](int32_t id) {
                        if (id >= 0 && id < spec_cut) {
                            ++n_tok;
                            if (id >= 49152) ++n_hi_48k;
                            if (id >= 65536) ++n_hi_64k;
                            if (id >= 98304) ++n_hi_96k;
                            if (id >= 147456) ++n_hi_144k;
                        }
                    };
                    for (int64_t k = len - n_scan; k < len; ++k) {
                        note_tok(S.cells[k].tok);
                    }
                    note_tok(last);
                    if (n_tok == 0 || n_hi_48k * 40 <= n_tok) {
                        draft_vocab = 49152;
                    } else if (n_hi_64k * 12 <= n_tok) {
                        draft_vocab = 65536;
                    } else if (n_hi_96k * 16 <= n_tok) {
                        draft_vocab = 98304;
                    } else if (n_hi_144k * 20 <= n_tok) {
                        draft_vocab = 147456;
                    } else {
                        draft_vocab = 0;
                    }
                    if (draft_vocab > short_lim) {
                        draft_vocab = 0;
                    }
                }
            }
            const bool tp2_short     = tp2_top && draft_vocab > 0 && draft_vocab <= Wout.tp->parts[0].rows;
            const int  n_top_in      = (tp2_top && !tp2_short) ? (2 * Q4A_DRAFT_K) : Q4A_DRAFT_K;
            const bool early_cum     = !opt_.repeatable && p_min > 0.0f && tiers_->n_ram() > 0 && cum_next_floor > 0.0f;
            const bool compact_draft = !opt_.repeatable;
            const bool pre_ok        = !opt_.repeatable && m_.w().tok_embd != nullptr && !pre_embd_.empty();
            pre_seq_                 = -1;
            pre_n_                   = 0;
            float   p_cum            = 1.0f;
            int32_t tok              = last;
            for (int32_t i = 0; i < n_max; ++i) {
                if (early_cum && i > 0 && p_cum < cum_next_floor) {
                    break;
                }
                uint8_t *     rec  = align16(pin_rec_ != nullptr ? pin_rec_ : rec_h_.data());
                const int32_t dpos = S.cells.pos_max() + 1;
                const int32_t dflg = (opt_.repeatable ? q4_step_repeatable : 0) | (compact_draft ? 4096 : 0);
                const q4_step st   = builder_->build_draft(S.cells, tok, dpos, seq, dflg, rec);
                if (has_sep_mtp_embd_) {
                    decode_mtp_rows(&tok, nullptr, 1, reinterpret_cast<float *>(rec + st.off_embd));
                }
                if (compact_draft) {
                    upload_record(rec, false, false, true);
                } else if (f_.htp.empty()) {
                    upload_draft_record(rec, st);
                } else {
                    upload_record(rec);
                }
                f_.kv_slot_has_host = f_.kv_stage != nullptr && pages_->n_on_dev(st.slot) < pages_->n_pages(st.slot);
                graph_step(
                    st, 1 + (i & 1),
                    [&] { q4_dev_mtp_step(f_, st, h[i & 1], h[(i + 1) & 1], use_gpu_top, draft_vocab); },
                    draft_vocab);
                if (f_.moe_counts != nullptr) {
                    moe_counts_dirty_ = true;
                    ++moe_counts_toks_;
                }
                int32_t best_id = -1;
                float   p_top   = 0.0f;
                if (use_gpu_top) {
                    ops_->copy(L_, pin_top_, f_.draft_top[0], (size_t) n_top_in * sizeof(q4a_top));
                    // Overlap CPU tok_embd + PLE row decoding for verify token i behind the ~350us GPU draft step!
                    if (pre_ok && i < 8) {
                        const int64_t E = (int64_t) m_.hp().n_embd;
                        if (!has_sep_mtp_embd_ && m_.w().mtp_tok_embd == nullptr) {
                            std::memcpy(pre_embd_.data() + (size_t) i * (size_t) E, rec + st.off_embd,
                                        (size_t) E * sizeof(float));
                        } else {
                            const q4::gguf_tensor * te = m_.w().tok_embd;
                            const uint64_t          rb = q4::row_bytes(te->type, E);
                            q4::dequantize_row(te->type, te->data + (uint64_t) tok * rb,
                                               pre_embd_.data() + (size_t) i * (size_t) E, E);
                        }
                        if (m_.hp().has_ple() && ple_pp_.n_heads > 0) {
                            int64_t  ctx[16];
                            uint32_t rbuf[32];
                            if (ple_pp_.ngram <= 16 && ple_pp_.n_heads <= 32) {
                                const q4_cell & ci   = S.cells[len + i];
                                const auto      pred = [&](int32_t s) -> int32_t {
                                    const int64_t p = (int64_t) ci.t - s;
                                    return p >= 0 ? S.cells.tok_le(p) : -1;
                                };
                                q4_ple_window(ple_pp_, ci.tok, pred, ctx);
                                q4_ple_hash(ple_pp_, ctx, rbuf);
                                if (ple_tab_.fitq != nullptr && ple_tab_.fitq->fq != nullptr) {
                                    const auto & fs = *ple_tab_.fitq->fq;
                                    for (int32_t hd = 0; hd < ple_pp_.n_heads; ++hd) {
                                        uint64_t rr = rbuf[hd];
                                        for (const auto & sh : fs.shards) {
                                            if (rr < (uint64_t) sh.rows) {
                                                const uint8_t * ptr =
                                                    (sh.code < 0)
                                                        ? (sh.data + rr * (uint64_t) sh.stride)
                                                        : reinterpret_cast<const uint8_t *>(
                                                              reinterpret_cast<const uint32_t *>(sh.data) +
                                                              rr * (uint64_t) sh.stride);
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
                                float * pdst = pre_ple_.data() + (size_t) i * (size_t) E;
                                for (int32_t hd = 0; hd < ple_pp_.n_heads; ++hd) {
                                    q4_ple_decode_row(ple_tab_, rbuf[hd], pdst + (size_t) hd * (size_t) ple_tab_.head_dim);
                                }
                                pre_seq_    = seq;
                                pre_len0_   = len;
                                pre_tok_[i] = tok;
                                pre_pos_[i] = dpos;
                                pre_n_      = i + 1;
                            }
                        } else {
                            pre_seq_    = seq;
                            pre_len0_   = len;
                            pre_tok_[i] = tok;
                            pre_pos_[i] = dpos;
                            pre_n_      = i + 1;
                        }
                    }
                    ops_->sync(L_);
                    q4a_top top[Q4A_DRAFT_K];
                    int     have   = 0;
                    const int k    = (int) std::min<int64_t>(Q4A_DRAFT_K, V);
                    auto    before = [](const q4a_top & a, const q4a_top & b) {
                        if (a.id < 0) return false;
                        if (b.id < 0) return true;
                        const bool an = a.v != a.v, bn = b.v != b.v;
                        if (an || bn) return an != bn ? bn : a.id < b.id;
                        return a.v > b.v || (a.v == b.v && a.id < b.id);
                    };
                    for (int m = 0; m < n_top_in; ++m) {
                        const q4a_top cand = pin_top_[m];
                        if (cand.id < 0) {
                            continue;
                        }
                        if (have == k && !before(cand, top[k - 1])) {
                            continue;
                        }
                        int at = have < k ? have++ : k - 1;
                        while (at > 0 && before(cand, top[at - 1])) {
                            top[at] = top[at - 1];
                            --at;
                        }
                        top[at] = cand;
                    }
                    if (have <= 0) {
                        break;
                    }
                    const float mx  = top[0].v;
                    float       sum = 0.0f;
                    for (int j = 0; j < have; ++j) {
                        sum += std::exp(top[j].v - mx);
                    }
                    best_id = top[0].id;
                    p_top   = 1.0f / sum;
                } else if (use_dev_pick) {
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
                    int32_t stop_v = 0;
                    std::memcpy(&stop_v, res_h, 4);
                    std::memcpy(&best_id, res_h + 16, 4);
                    std::memcpy(&p_top, res_h + 32, 4);
                    if (stop_v != 0) {
                        break;
                    }
                } else {
                    read_logits(draft_lg_.data(), (size_t) V);
                    const int64_t k = std::min<int64_t>(Q4A_DRAFT_K, V);
                    int32_t       ord[Q4A_DRAFT_K];
                    int64_t       have = 0;
                    for (int64_t j = 0; j < V; ++j) {
                        const float v = draft_lg_[(size_t) j];
                        if (have == k && !(v > draft_lg_[(size_t) ord[(size_t) (k - 1)]])) {
                            continue;
                        }
                        int64_t at = have < k ? have++ : k - 1;
                        while (at > 0 && v > draft_lg_[(size_t) ord[(size_t) (at - 1)]]) {
                            ord[(size_t) at] = ord[(size_t) (at - 1)];
                            --at;
                        }
                        ord[(size_t) at] = (int32_t) j;
                    }
                    const float mx  = draft_lg_[(size_t) ord[0]];
                    float       sum = 0.0f;
                    for (int64_t j = 0; j < k; ++j) {
                        sum += std::exp(draft_lg_[(size_t) ord[(size_t) j]] - mx);
                    }
                    best_id = ord[0];
                    p_top   = 1.0f / sum;
                }
                if (p_top < p_min) {
                    break;
                }
                out.push_back(best_id);
                p_out.push_back(p_top);
                p_cum *= p_top;
                tok = best_id;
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
        std::vector<uint8_t> state;        // the block on the host (empty while it is in a device slot)
        int32_t              dslot = -1;   // the device slot that holds it (rpd_*), -1: the host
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
        const uint64_t np    = hp.kpool > 0 ? (uint64_t) opt_.n_ctx / hp.kpool + 1 : 0;
        const uint64_t n_i32 = std::max<uint64_t>(T * (k0 + np), (uint64_t) q4_dev_forward_ints(m, Tc_, opt_.n_ctx));
        n.fixed = rec_bytes + sl_.slot_bytes * (uint64_t) n_s_ + 4 * (uint64_t) n_s_ * (uint64_t) max_pg_ +
                  4 * n_i32 + 12 * (uint64_t) n_s_ * (uint64_t) opt_.n_ctx + 4 * T * (k0 + 1) +
                  4 * (uint64_t) out_cap_ * hp.n_vocab;
        n.fixed += 4 * q4_dev_forward_arena(m, Tc_, opt_.n_ctx, mtp_, compact_moe_).total_floats + 256;
        n.kraw = kraw_need_;  // QSA raw indexer keys (in VRAM unless KV streaming pins them in RAM)
        if (fast_mask_ != 0u) {  // the fast GEMV's quantised-input scratch, taken at creation (reserve_fast)
            n.fixed += 4 * fast_scratch_floats(hp, Tc_, (int64_t) k0) + 256;
        }
        n.fixed += (32ull << 20);  // the taps, the alignment of every allocation, the runtime's own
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
        return page_addr(pg);
    }

    // page p: in VRAM, or (KV streaming) from f_.n_dev_pages up in pinned RAM
    uint8_t * page_addr(int32_t p) const {
        return f_.pages_host != nullptr && p >= f_.n_dev_pages
                   ? f_.pages_host + (uint64_t) (p - f_.n_dev_pages) * kl_.page_bytes
                   : f_.pages + (uint64_t) p * kl_.page_bytes;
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
    void put_slot_bytes(st_writer & w, const uint8_t * state, uint64_t off, uint64_t count) const {
        w.u64(count);
        if (count == 0) {
            return;
        }
        if (off == q4_none) {
            throw error("GPU backend: the state block has no room for one of this model's buffers");
        }
        w.bytes(state + off, (size_t) (count * sizeof(float)));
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
        put_kv(w, seq, n, il, 0);
        put_kv(w, seq, n, il, 1);
        if (plan_.dev.layers[(size_t) il].qsa) {
            put_kraw(w, seq, n, il);
            put_kpool(w, seq, n, il);
        } else {
            w.u64(0);
            w.u64(0);
        }
    }

    // layer il's K (part 0) or V (part 1) of the sequence's first n cells
    void put_kv(st_writer & w, int32_t seq, int64_t n, int32_t il, int part) const {
        const q4::hparams &  hp  = m_.hp();
        const uint64_t       cb  = cell_kv_bytes(il);
        const int32_t        pc  = kl_.page_cells;
        const uint64_t       off = (part == 0 ? kl_.k_off : kl_.v_off)[(size_t) il];
        std::vector<uint8_t> h((size_t) ((uint64_t) pc * cb));
        w.u64((uint64_t) hp.head_dim * hp.n_head_kv[(size_t) il] * (uint64_t) n);
        for (int64_t c = 0; c < n; c += pc) {
            const int64_t k   = std::min<int64_t>(pc, n - c);
            const size_t  len = (size_t) ((uint64_t) k * cb);
            if (htp_kv(il)) {
                htp_kv_io(seq, c, k, il, part, h.data(), true);
            } else {
                ops_->copy(L_, h.data(), page_ptr(seq, c) + off, len);
            }
            w.bytes(h.data(), len);
        }
    }

    // ---- tensor parallel by heads: the trunk's attention layers' K/V live in the devices' local pages
    bool htp_kv(int32_t il) const { return !f_.htp.empty() && il < (int32_t) m_.hp().n_layer; }

    // page p of device X's local pages: in its VRAM, or (KV streaming) from X.n_dev_pages up in pinned RAM
    uint8_t * htp_page_addr(const q4_fwd_htp & X, int32_t p) const {
        return X.pages_host != nullptr && p >= X.n_dev_pages
                   ? X.pages_host + (uint64_t) (p - X.n_dev_pages) * htp_kl_.page_bytes
                   : X.pages + (uint64_t) p * htp_kl_.page_bytes;
    }

    // the largest attention layer's region of a local page (KV streaming's stage)
    uint64_t htp_region_max() const {
        uint64_t r = 0;
        for (uint32_t il = 0; il < m_.hp().n_layer; ++il) {
            if (htp_kl_.k_off[il] == q4_none) {
                continue;
            }
            const uint64_t last = htp_kl_.kp_off[il] == q4_none ? htp_kl_.v_off[il] : htp_kl_.kp_off[il];
            uint64_t       end  = htp_kl_.page_bytes;
            for (const std::vector<uint64_t> * v : {&htp_kl_.k_off, &htp_kl_.v_off, &htp_kl_.kp_off}) {
                for (uint64_t o : *v) {
                    end = o != q4_none && o > last && o < end ? o : end;
                }
            }
            r = std::max<uint64_t>(r, end - htp_kl_.k_off[il]);
        }
        return r;
    }

    // cells [c, c + k) of one page of the sequence, layer il's K (part 0) or V (part 1): h holds them as one device
    // does ([k][n_head_kv][row]); every device's local page holds its kv heads' rows of them. to_host: into h, else out
    void htp_kv_io(int32_t seq, int64_t c, int64_t k, int32_t il, int part, uint8_t * h, bool to_host) const {
        const q4::hparams & hp  = m_.hp();
        const int           n   = (int) f_.htp.size();
        const uint64_t      rb  = q4::row_bytes(kv_type_, (int64_t) hp.head_dim);
        const uint64_t      nkv = hp.n_head_kv[(size_t) il], nkl = nkv / (uint64_t) n;
        const int32_t       pg  = pages_->page(seq, c);
        if (pg < 0) {
            throw error("GPU backend: a cell of the sequence has no KV page");
        }
        const uint64_t       cell0 = (uint64_t) (c % kl_.page_cells);
        std::vector<uint8_t> loc((size_t) ((uint64_t) k * nkl * rb));
        for (int d = 0; d < n; ++d) {
            const q4_fwd_htp & X  = f_.htp[(size_t) d];
            uint8_t *          lp = htp_page_addr(X, pg) + (part == 0 ? htp_kl_.k_off : htp_kl_.v_off)[(size_t) il] +
                           cell0 * nkl * rb;
            if (to_host) {
                ops_->copy(q4_launch{X.dev, q4_queue_compute}, loc.data(), lp, loc.size());
            }
            for (int64_t i = 0; i < k; ++i) {  // cell i: kv heads [d nkl, (d + 1) nkl)
                uint8_t * a = h + ((uint64_t) i * nkv + (uint64_t) d * nkl) * rb;
                uint8_t * b = loc.data() + (uint64_t) i * nkl * rb;
                std::memcpy(to_host ? a : b, to_host ? b : a, (size_t) (nkl * rb));
            }
            if (!to_host) {
                ops_->copy(q4_launch{X.dev, q4_queue_compute}, lp, loc.data(), loc.size());
            }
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

    void put_kv_dev(int32_t seq, const uint8_t * src, int64_t n, int32_t il, int part) const {
        const uint64_t cb  = cell_kv_bytes(il);
        const int32_t  pc  = kl_.page_cells;
        const uint64_t off = (part == 0 ? kl_.k_off : kl_.v_off)[(size_t) il];
        for (int64_t c = 0; c < n; c += pc) {
            const int64_t k   = std::min<int64_t>(pc, n - c);
            const size_t  len = (size_t) ((uint64_t) k * cb);
            if (htp_kv(il)) {
                htp_kv_io(seq, c, k, il, part, const_cast<uint8_t *>(src) + (size_t) ((uint64_t) c * cb), false);
            } else {
                ops_->copy(L_, page_ptr(seq, c) + off, src + (size_t) ((uint64_t) c * cb), len);
            }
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
            put_kv_dev(seq, v.trunk.k[j], v.n, il, 0);
            put_kv_dev(seq, v.trunk.v[j], v.n, il, 1);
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
            put_kv_dev(seq, v.mtp.k[0], v.n, il, 0);
            put_kv_dev(seq, v.mtp.v[0], v.n, il, 1);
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

    // ---- tensor parallel by heads: the reference's block and pages <-> every device's local ones
    // runs of consecutive global ids: (local start, global start, length)
    static std::vector<std::array<int64_t, 3>> id_runs(const std::vector<int32_t> & ids) {
        std::vector<std::array<int64_t, 3>> r;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (!r.empty() && r.back()[1] + r.back()[2] == ids[i]) {
                ++r.back()[2];
            } else {
                r.push_back({(int64_t) i, (int64_t) ids[i], 1});
            }
        }
        return r;
    }

    // the device-to-device copy of a run: local (device k's) <-> the first device's
    void htp_copy(int k, bool pull, uint8_t * local, uint8_t * full, uint64_t bytes) const {
        if (bytes == 0) {
            return;
        }
        if (k == 0) {
            ops_->copy(L_, pull ? full : local, pull ? local : full, (size_t) bytes);
        } else if (pull) {
            ops_->copy_peer(0, full, k, local, (size_t) bytes);
        } else {
            ops_->copy_peer(k, local, 0, full, (size_t) bytes);
        }
    }

    // the heads' GDN state of sequence seq from every device's local block into the reference layout of the first
    // device's block (pull), or back (push); the K/V stay where they are (htp_kv_io reads and writes them in place)
    void htp_move(int32_t seq, bool pull) const {
        if (f_.htp.empty()) {
            return;
        }
        const q4::hparams & hp  = m_.hp();
        const int           n   = (int) f_.htp.size();
        const uint64_t      dcm = hp.ssm_d_conv > 0 ? hp.ssm_d_conv - 1 : 0;
        const uint64_t      SS  = (uint64_t) hp.ssm_d_state * hp.ssm_d_state;
        for (int k = 0; k < n; ++k) {
            const q4_fwd_htp &  X  = f_.htp[(size_t) k];
            const q4w_gdn_heads g  = q4w_gdn_split(hp, k, n);
            uint8_t *           ls = X.state + (uint64_t) seq * htp_sl_.slot_bytes;
            for (int32_t il : gdn_layers_) {
                for (const auto & r : id_runs(g.channels)) {
                    htp_copy(k, pull, ls + htp_sl_.conv[(size_t) il] + (uint64_t) r[0] * dcm * 4,
                             slot_ptr(seq) + sl_.conv[(size_t) il] + (uint64_t) r[1] * dcm * 4,
                             (uint64_t) r[2] * dcm * 4);
                }
                for (const auto & r : id_runs(g.vheads)) {
                    htp_copy(k, pull, ls + htp_sl_.ssm[(size_t) il] + (uint64_t) r[0] * SS * 4,
                             slot_ptr(seq) + sl_.ssm[(size_t) il] + (uint64_t) r[1] * SS * 4, (uint64_t) r[2] * SS * 4);
                }
            }
            if (!pull && f_.sym_ok && k == 1 && htp_sl_.ple_hist != q4_none && sl_.ple_hist != q4_none) {
                htp_copy(k, false, ls + htp_sl_.ple_hist, slot_ptr(seq) + sl_.ple_hist, 4 * hp.ple_state_floats());
            }
        }
    }
    void htp_pull(int32_t seq) const { htp_move(seq, true); }
    void htp_push(int32_t seq) const { htp_move(seq, false); }

    // the record the builder just wrote to the device (and, tensor parallel by heads, the small areas each further
    // device reads; in symmetric TP2 device 1 also reads embd and ple)
    void upload_record(const uint8_t * rec, bool bf16_io = false, bool ple_async = false, bool dev0_only = false) {
        const q4_step_layout & lay = builder_->layout();
        const auto &           rgs = builder_->last_ranges();
        // Coalesce adjacent small ranges (e.g. header + tok + pin) when gap <= 4096B to cut H2D launch overhead
        for (size_t i = 0; i < rgs.size(); ) {
            const uint32_t off = rgs[i].first;
            uint32_t       end = off + rgs[i].second;
            if (bf16_io && off == lay.off_ple && ple_async && rgs[i].second > 0u) {
                // Overlap PLE BF16 H2D on q4_queue_copy behind Layer 0 compute (waited on + expanded in Layer 1 ple()).
                const q4_launch Lc{ L_.dev, q4_queue_copy };
                const int       ev = ops_->event_record(L_);
                ops_->event_wait(Lc, ev);
                ops_->event_free(ev);
                ops_->copy(Lc, f_.rec + off, rec + off, rgs[i].second);
                ++i;
                continue;
            }
            if (bf16_io && (off == lay.off_embd || off == lay.off_ple) && rgs[i].second > 0u) {
                ops_->copy(L_, f_.buf[0], rec + off, rgs[i].second);
                fb_->bf16_to_f32(L_, reinterpret_cast<float *>(f_.rec + off),
                                 reinterpret_cast<const uint16_t *>(f_.buf[0]), rgs[i].second >> 1);
                ++i;
                continue;
            }
            size_t j = i + 1;
            while (j < rgs.size() && rgs[j].first >= end && (rgs[j].first - end) <= 4096u &&
                   (rgs[j].first + rgs[j].second - off) <= 16384u &&
                   !(bf16_io && (rgs[j].first == lay.off_embd || rgs[j].first == lay.off_ple))) {
                end = rgs[j].first + rgs[j].second;
                ++j;
            }
            ops_->copy(L_, f_.rec + off, rec + off, end - off);
            i = j;
        }
        if (!dev0_only) {
            for (size_t k = 1; k < f_.htp.size(); ++k) {
                const q4_launch Lk{ f_.htp[k].dev, q4_queue_compute };
                const bool      copy_all = f_.sym_ok && k == 1;
                for (const auto & r : rgs) {
                    if (copy_all || (r.first != lay.off_embd && r.first != lay.off_ple)) {
                        ops_->copy(Lk, f_.htp[k].rec + r.first, rec + r.first, r.second);
                    }
                }
            }
        }
    }

    // Minimal H2D upload for a single-token MTP draft record (skips unused PLE / mtp_h areas and coalesces header+meta)
    void upload_draft_record(const uint8_t * rec, const q4_step & st) {
        const q4_step_layout & lay   = builder_->layout();
        const uint32_t         n_rot = m_.hp().n_rot;
        const uint32_t         E     = m_.hp().n_embd;
        // Header + tok + pin are contiguous within <= 4KB
        const uint32_t meta_end = lay.off_pin + 16u;
        ops_->copy(L_, f_.rec, rec, meta_end);
        if (n_rot > 0) {
            ops_->copy(L_, f_.rec + lay.off_rope, rec + lay.off_rope, (size_t) n_rot * sizeof(float));
            const int32_t n_new = st.n_pools - st.pool0;
            if (n_new > 0) {
                ops_->copy(L_, f_.rec + lay.off_rope_pool, rec + lay.off_rope_pool,
                           (size_t) n_new * (size_t) n_rot * sizeof(float));
            }
        }
        ops_->copy(L_, f_.rec + lay.off_out, rec + lay.off_out, sizeof(int32_t));
        if (E > 0) {
            ops_->copy(L_, f_.rec + lay.off_embd, rec + lay.off_embd, (size_t) E * sizeof(float));
        }
    }

    // n floats of the logits rows back to the host: through pinned memory when they fit it (a pageable copy is staged
    // by the runtime: a decode step's one row took 1.6 ms that way, 0.2 ms pinned)
    void read_logits(float * dst, size_t n) {
        if (pin_logits_ == nullptr && !pin_logits_tried_) {
            pin_logits_tried_ = true;
            try {
                pin_logits_ = static_cast<float *>(
                    ops_->alloc(0, sizeof(float) * (size_t) 8 * (size_t) m_.hp().n_vocab, q4_mem::host_pinned));
            } catch (const std::exception &) {
                pin_logits_ = nullptr;
            }
        }
        if (pin_logits_ == nullptr || n > (size_t) 8 * (size_t) m_.hp().n_vocab) {
            ops_->copy(L_, dst, f_.logits, n * sizeof(float));
            return;
        }
        ops_->copy(L_, pin_logits_, f_.logits, n * sizeof(float));
        ops_->sync(L_);
        std::memcpy(dst, pin_logits_, n * sizeof(float));
    }

    void flush_moe_counts(bool force) {
        if (f_.moe_counts == nullptr || !moe_counts_dirty_) {
            return;
        }
        if (!force && moe_counts_toks_ < 16) {
            return;
        }
        const size_t n = f_.moe_counts_n;
        if (pin_moe_counts_ != nullptr) {
            ops_->copy(L_, pin_moe_counts_, f_.moe_counts, n * sizeof(int32_t));
            ops_->fill(L_, f_.moe_counts, 0, n * sizeof(int32_t));
            ops_->sync(L_);
            tiers_->ingest_counts(pin_moe_counts_, n);
        } else {
            std::vector<int32_t> tmp(n, 0);
            ops_->copy(L_, tmp.data(), f_.moe_counts, n * sizeof(int32_t));
            ops_->fill(L_, f_.moe_counts, 0, n * sizeof(int32_t));
            tiers_->ingest_counts(tmp.data(), n);
        }
        moe_counts_dirty_ = false;
        moe_counts_toks_  = 0;
    }

    struct wg_key {
        int32_t kind = 0, T = 0, n_out = 0, slot = 0, n_pool = 0, qsa_sp = 0, ns_bkt = 0, flags = 0;
        int32_t kv_pg0 = -1, kv_npg = 0, draft_v = 0;
        bool operator==(const wg_key & o) const {
            return kind == o.kind && T == o.T && n_out == o.n_out && slot == o.slot && n_pool == o.n_pool &&
                   qsa_sp == o.qsa_sp && ns_bkt == o.ns_bkt && flags == o.flags && kv_pg0 == o.kv_pg0 &&
                   kv_npg == o.kv_npg && draft_v == o.draft_v;
        }
    };
    struct wg_entry {
        wg_key   key;
        int      g[2]      = { -1, -1 };
        int      seen      = 0;
        uint64_t gpu_picks = 0;
    };

    wg_key make_wg_key(const q4_step & st, int kind, int32_t draft_v = 0) const {
        const auto &  hp     = m_.hp();
        const int32_t kp     = hp.kpool > 0 ? (int32_t) hp.kpool : 1;
        int32_t       n_pool = 0;
        int32_t       qsa_sp = 0;
        if (hp.kpool > 0) {
            const uint32_t np = (uint32_t) std::max<int32_t>(0, st.n_pools);
            n_pool            = (int32_t) (np == 0u ? 0u : ((np + 63u) / 64u * 64u));
            const int32_t nt  = std::min<int32_t>(n_pool, (int32_t) (hp.indexer_top_k / (uint32_t) kp));
            qsa_sp            = (nt > 0 && nt < st.n_pools) ? 1 : 0;
            if (!qsa_sp) {
                n_pool = 0;  // dense QSA does not launch score/topk, so n_pool does not affect graph shape
            }
        }
        int32_t flags = 0;
        if (f_.steer[0].on) flags |= 1;
        if (f_.steer[1].on) flags |= 2;
        if (f_.ablate) flags |= 512;
        if (!f_.tap_layers.empty()) flags |= 4;
        if (f_.spec_snap_on) flags |= 8;
        if (f_.argmax_only) flags |= 16;
        if (f_.argmax_tp2) flags |= 32;
        if ((st.flags & q4_step_window) != 0) flags |= 64;
        if ((st.flags & q4_step_win_rows) != 0) flags |= 128;
        if (st.off_embd != builder_->layout().off_embd) flags |= 256;
        wg_key k;
        k.kind   = kind;
        k.T      = st.T;
        k.n_out  = st.n_out;
        k.slot   = st.slot;
        k.n_pool = n_pool;
        k.qsa_sp = qsa_sp;
        k.ns_bkt  = q4_attn_ns_bucket(st.n0 + st.T);
        k.flags   = flags;
        k.draft_v = draft_v;
        if (f_.kv_slot_has_host && kl_.page_cells > 0) {
            k.kv_pg0 = st.n0 / kl_.page_cells;
            k.kv_npg = (st.n0 + st.T + kl_.page_cells - 1) / kl_.page_cells;
        }
        return k;
    }

    void clear_wg_cache() {
        for (const auto & e : wg_cache_) {
            for (int d = 0; d < 2; ++d) {
                if (e.g[d] >= 0) {
                    try {
                        ops_->graph_free(e.g[d]);
                    } catch (...) {
                    }
                }
            }
        }
        wg_cache_.clear();
        clear_lg_cache();
    }

    struct lg_pre_entry {
        wg_key           key;
        std::vector<int> pre;
        int              seen = 0;
    };

    struct lg_tail_entry {
        wg_key   key;
        int      tail           = -1;
        int      seen           = 0;
        uint64_t tail_gpu_picks = 0;
    };

    void free_lg_pre(lg_pre_entry & e) {
        for (int g : e.pre) {
            if (g >= 0) {
                try {
                    ops_->graph_free(g);
                } catch (...) {
                }
            }
        }
        e.pre.clear();
    }

    void free_lg_tail(lg_tail_entry & e) {
        if (e.tail >= 0) {
            try {
                ops_->graph_free(e.tail);
            } catch (...) {
            }
            e.tail = -1;
        }
    }

    void clear_lg_cache() {
        for (auto & e : lg_pre_cache_) {
            free_lg_pre(e);
        }
        lg_pre_cache_.clear();
        for (auto & e : lg_tail_cache_) {
            free_lg_tail(e);
        }
        lg_tail_cache_.clear();
    }

    void wait_adapt() {
        if (adapt_ev_ >= 0) {
            ops_->event_wait(L_, adapt_ev_);
            ops_->event_free(adapt_ev_);
            adapt_ev_ = -1;
        }
    }

    void run_adapt() {
        if (ops_->n_devices() == 1 && tiers_->n_file() == 0 && !opt_.repeatable) {
            const q4_launch Lc{0, q4_queue_copy};
            const int       ev_done = ops_->event_record(L_);
            ops_->event_wait(Lc, ev_done);
            ops_->event_free(ev_done);
            tiers_->adapt(Lc, opt_.adapt_swaps, (int) m_.hp().n_layer, f_.cpu_lane);
            if (adapt_ev_ >= 0) {
                ops_->event_free(adapt_ev_);
            }
            adapt_ev_ = ops_->event_record(Lc);
        } else {
            tiers_->adapt(L_, opt_.adapt_swaps);
        }
    }

    // A step of T inputs: whole-step concurrent CUDA graphs (1 or 2 GPUs) in fast mode with GPU MoE + mailbox,
    // else segmented decode graphs when enabled, else eager. kind: 0 trunk, 1/2 MTP draft (h0->h1 / h1->h0).
    template <class F> void graph_step(const q4_step & st, int kind, F && run, int32_t draft_v = 0) {
        const int64_t T         = st.T;
        const bool    use_wg_t1 = (kind == 0 && fast_graphs_ok_ && f_.cpu_lane && T == 1 && f_.cpu_lane_min_t > 1);
        const bool    abl_cap   = f_.ablate && q4::ablate_capture_on();
        const bool    want_wg   = (kind == 0 ? (fast_graphs_ || use_wg_t1) : mtp_graphs_) && T >= 1 && T <= 8 &&
                                  !abl_cap && !f_.steer[0].on && !f_.steer[1].on && f_.tap_layers.empty();
        const uint64_t sgen0 = fb_->scratch_gen();
        if (sgen0 != wg_scratch_gen_) {
            clear_wg_cache();
            clear_lg_cache();
            wg_scratch_gen_ = sgen0;
        }
        if (kind == 0 && !want_wg && layer_graphs_ok_ && f_.cpu_lane && T >= 1 &&
            T <= std::min<int32_t>(8, f_.cpu_lane_max_t) && !f_.ablate && !f_.steer[0].on && !f_.steer[1].on &&
            f_.tap_layers.empty()) {
            wg_key pkey = make_wg_key(st, 3);
            pkey.n_out  = 0;
            pkey.slot   = 0;           // all pre ops read slot from device step record f.rec
            pkey.flags &= ~(16 | 32);  // pre graphs are independent of n_out and argmax_only
            const wg_key tkey = make_wg_key(st, 4);

            lg_pre_entry * pe = nullptr;
            for (auto & e : lg_pre_cache_) {
                if (e.key == pkey) {
                    pe = &e;
                    break;
                }
            }
            if (pe == nullptr) {
                if (lg_pre_cache_.size() >= 32u) {
                    free_lg_pre(lg_pre_cache_.front());
                    lg_pre_cache_.erase(lg_pre_cache_.begin());
                }
                lg_pre_cache_.push_back(lg_pre_entry{pkey, {}, 0});
                pe = &lg_pre_cache_.back();
            }

            lg_tail_entry * te = nullptr;
            for (auto & e : lg_tail_cache_) {
                if (e.key == tkey) {
                    te = &e;
                    break;
                }
            }
            if (te == nullptr) {
                if (lg_tail_cache_.size() >= 64u) {
                    free_lg_tail(lg_tail_cache_.front());
                    lg_tail_cache_.erase(lg_tail_cache_.begin());
                }
                lg_tail_cache_.push_back(lg_tail_entry{tkey, -1, 0, 0});
                te = &lg_tail_cache_.back();
            }

            if (pe->seen == 0 || te->seen == 0) {
                if (pe->seen == 0) pe->seen = 1;
                if (te->seen == 0) te->seen = 1;
                run();
                const uint64_t sgen1 = fb_->scratch_gen();
                if (sgen1 != wg_scratch_gen_) {
                    clear_wg_cache();
                    wg_scratch_gen_ = sgen1;
                    lg_pre_cache_.push_back(lg_pre_entry{pkey, {}, 1});
                    lg_tail_cache_.push_back(lg_tail_entry{tkey, -1, 1, 0});
                }
                return;
            }

            const bool cap_pre  = (pe->seen == 1);
            const bool cap_tail = (te->seen == 1);
            if (cap_pre || cap_tail) {
                ops_->sync(L_);
            }
            q4_layer_graphs lg;
            lg.pre          = &pe->pre;
            lg.tail         = &te->tail;
            lg.capture_pre  = cap_pre;
            lg.capture_tail = cap_tail;
            f_.layer_graphs = &lg;
            const uint64_t p0 = gpu_vram_picks_;
            try {
                run();
                f_.layer_graphs = nullptr;
                if (cap_pre) pe->seen = 2;
                if (cap_tail) {
                    te->tail_gpu_picks = gpu_vram_picks_ - p0;
                    te->seen           = 2;
                } else if (te->tail_gpu_picks > 0) {
                    gpu_vram_picks_ += te->tail_gpu_picks;
                }
                return;
            } catch (const std::exception &) {
                f_.layer_graphs = nullptr;
                if (cap_pre) {
                    free_lg_pre(*pe);
                    pe->seen = 0;
                }
                if (cap_tail) {
                    free_lg_tail(*te);
                    te->seen = 0;
                }
                layer_graphs_ok_ = false;
                return;
            }
        }
        if (want_wg) {
            const wg_key key   = make_wg_key(st, kind, draft_v);
            wg_entry *   entry = nullptr;
            for (wg_entry & e : wg_cache_) {
                if (e.key == key) {
                    entry = &e;
                    break;
                }
            }
            if (entry == nullptr) {
                if (wg_cache_.size() >= 64u) {
                    const wg_entry & old = wg_cache_.front();
                    for (int d = 0; d < 2; ++d) {
                        if (old.g[d] >= 0) {
                            ops_->graph_free(old.g[d]);
                        }
                    }
                    wg_cache_.erase(wg_cache_.begin());
                }
                wg_cache_.push_back(wg_entry{ key, { -1, -1 }, 0, 0 });
                entry = &wg_cache_.back();
            }
            const bool two = ops_->n_devices() == 2;
            const q4_launch L1{ 1, q4_queue_compute };
            if (entry->seen == 0) {
                entry->seen = 1;
                run();  // warm up device scratch allocations before capture
                const uint64_t sgen1 = fb_->scratch_gen();
                if (sgen1 != wg_scratch_gen_) {
                    // Scratch buffer grew during warmup: drop all older captured graphs (their pointers are stale)
                    // while keeping this just-warmed key ready to capture on the next call.
                    clear_wg_cache();
                    wg_scratch_gen_ = sgen1;
                    wg_cache_.push_back(wg_entry{ key, { -1, -1 }, 1, 0 });
                }
                return;
            }
            if (entry->seen == 1) {
                ops_->sync(L_);
                if (two) {
                    ops_->sync(L1);
                }
                bool           cap0 = false, cap1 = false;
                const uint64_t p0   = gpu_vram_picks_;
                try {
                    ops_->graph_begin(L_);
                    cap0 = true;
                    if (two) {
                        ops_->graph_begin(L1);
                        cap1 = true;
                    }
                    run();
                    entry->gpu_picks = gpu_vram_picks_ - p0;
                    gpu_vram_picks_  = p0;  // counted on launch below
                    entry->g[0] = ops_->graph_end(L_);
                    cap0        = false;
                    if (two) {
                        entry->g[1] = ops_->graph_end(L1);
                        cap1        = false;
                    }
                    entry->seen = 2;
                    if (const char * st = std::getenv("MAYA_Q4_GPU_GRAPHS_STATS"); st != nullptr && *st == '1') {
                        std::fprintf(stderr, "wg_graph: captured key(kind=%d,T=%d,n_out=%d,slot=%d,np=%d,sp=%d,ns=%d) g=(%d,%d)\n",
                                     key.kind, key.T, key.n_out, key.slot, key.n_pool, key.qsa_sp, key.ns_bkt,
                                     entry->g[0], entry->g[1]);
                    }
                } catch (const std::exception & ex) {
                    gpu_vram_picks_ = p0;
                    if (const char * st = std::getenv("MAYA_Q4_GPU_GRAPHS_STATS"); st != nullptr && *st == '1') {
                        std::fprintf(stderr, "wg_graph: capture FAILED: %s\n", ex.what());
                    }
                    if (cap0) {
                        try {
                            const int h = ops_->graph_end(L_);
                            ops_->graph_free(h);
                        } catch (...) {
                        }
                    }
                    if (cap1) {
                        try {
                            const int h = ops_->graph_end(L1);
                            ops_->graph_free(h);
                        } catch (...) {
                        }
                    }
                    if (kind == 0) {
                        fast_graphs_ = false;
                    } else {
                        mtp_graphs_ = false;
                    }
                    run();
                    return;
                }
            }
            if (two) {
                ops_->graph_launch(L1, entry->g[1]);
            }
            ops_->graph_launch(L_, entry->g[0]);
            gpu_vram_picks_ += entry->gpu_picks;
            return;
        }
        if (graphs_up_ && !want_wg && T >= 1 && T <= 8 && !f_.host_sel && !abl_cap && !f_.cpu_lane && f_.ep.empty() &&
            f_.htp.empty() && f_.tp.empty() && !f_.steer[0].on && !f_.steer[1].on && f_.tap_layers.empty() &&
            !m_.file().is_fitq() && !m_.file().is_exl3()) {
            if (kind == 0) {
                const uint64_t key = (uint64_t) (uint32_t) st.T | ((uint64_t) (uint32_t) st.n_out << 8) |
                                     ((uint64_t) (uint32_t) st.flags << 16) | ((uint64_t) (uint32_t) st.slot << 32) |
                                     ((uint64_t) (f_.spec_snap_on ? 1u : 0u) << 56) |
                                     ((uint64_t) (f_.argmax_only ? 1u : 0u) << 57) |
                                     (f_.ablate ? (1ull << 63) : 0ull);
                auto it = graphs_map_.find(key);
                if (it == graphs_map_.end()) {
                    ops_->graph_begin(L_);
                    try {
                        run();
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
            if (kind == 1 || kind == 2) {
                const uint64_t parity = (uint64_t) (kind - 1);
                const uint64_t key    = (uint64_t) (uint32_t) st.slot | (parity << 32) |
                                        ((uint64_t) (uint32_t) st.flags << 40);
                auto it = mtp_graphs_map_.find(key);
                if (it == mtp_graphs_map_.end()) {
                    ops_->graph_begin(L_);
                    try {
                        run();
                    } catch (...) {
                        try {
                            ops_->graph_free(ops_->graph_end(L_));
                        } catch (...) {
                        }
                        throw;
                    }
                    it = mtp_graphs_map_.emplace(key, ops_->graph_end(L_)).first;
                }
                ops_->graph_launch(L_, it->second);
                return;
            }
        }
        if (!graphs_ || T > 8 || abl_cap) {
            run();
            return;
        }
        ops_->seg_begin(L_, (int) (kind * 64 + T));
        try {
            run();
        } catch (...) {
            ops_->seg_abort(L_);
            throw;
        }
        ops_->seg_end(L_);
    }

    // One placement attempt: the memory plan (extra: bytes left free beyond opt_.vram_reserve, 0 for the first),
    // the weights' upload, the expert tiers and every buffer the step reads, into f_. Throws when the device refuses
    // one of them; unplace() then gives back what the attempt took.
    q4_mem_split place(const q4_step_layout & lay, uint64_t kv_bytes, const q4_dev_info & di, uint64_t extra,
                       std::vector<uint64_t> & dev_kv_bytes, std::vector<uint64_t> & dev_kv_ram,
                       std::vector<uint64_t> & dev_tp_bytes) {
        const q4::hparams & hp        = m_.hp();
        const bool          fast_mode = fast_mask_ != 0u;
        const int           n_devs    = ops_->n_devices();
        dev_alloc_bytes_.assign((size_t) n_devs, 0);
        dev_kv_bytes.assign((size_t) n_devs, 0);
        dev_kv_ram.assign((size_t) n_devs, 0);
        dev_tp_bytes.assign((size_t) n_devs, 0);
        tp_note_ = tp_note_base_;

        const int64_t  k0      = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const int64_t  np      = hp.kpool > 0 ? opt_.n_ctx / hp.kpool + 1 : 0;
        const uint64_t b_state = sl_.slot_bytes * (uint64_t) n_s_;
        const uint64_t b_pages = kl_.page_bytes * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const uint64_t b_ptab  = sizeof(int32_t) * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const int64_t  n_i32   = std::max<int64_t>(Tc_ * (k0 + np), q4_dev_forward_ints(m_, Tc_, opt_.n_ctx));
        const uint64_t b_i32   = sizeof(int32_t) * (uint64_t) n_i32;
        const uint64_t cpos    = sizeof(int32_t) * 3u * (uint64_t) n_s_ * (uint64_t) opt_.n_ctx;
        const uint64_t b_f32   = sizeof(float) * (uint64_t) (Tc_ * (k0 + 1));
        const uint64_t b_logit = sizeof(float) * (uint64_t) out_cap_ * hp.n_vocab;
        const bool compact_moe_plan =
            fast_mode && m_.file().is_fitq() && !opt_.repeatable && ops_->n_devices() == 1 && hp.n_expert > 0 &&
            fb_->fitq_rot_a8_supported(0) && [&]() {
                if (hp.n_ff_exp.empty()) return false;
                for (uint32_t x : hp.n_ff_exp) {
                    if (x != 512u) return false;
                }
                return true;
            }() && (q4::cpu::default_lane().level != q4::cpu::isa::avx512);
        const q4_fwd_arena_layout arena_lay = q4_dev_forward_arena(m_, Tc_, opt_.n_ctx, mtp_, compact_moe_plan);
        compact_moe_                        = compact_moe_plan;
        const uint64_t b_pages_loc = htp_n_ > 1 ? htp_kl_.page_bytes * (uint64_t) n_s_ * (uint64_t) max_pg_ : 0;

        q4w_options wo;
        wo.mtp     = mtp_;
        wo.embd    = 0;
        wo.backend = di.backend;
        q4_mem_knobs knobs = q4_mem_knobs_env();
        if (knobs.profile.empty()) {
            knobs.profile = opt_.profile;
        }
        if (knobs.profile_out.empty()) {
            knobs.profile_out = opt_.profile_out;
        }
        knobs.kv_stream = opt_.kv_streaming == 2 ? -1 : opt_.kv_streaming;
        knobs.kv_more   = knobs.kv_more || opt_.kv_streaming == 2;
        uint64_t htp_bytes = 0;
        if (htp_n_ > 1) {
            knobs.kv_ram = 0;  // (the heads' K/V in VRAM, or streamed; never all of it in RAM)
            htp_bytes = htp_sl_.slot_bytes * (uint64_t) n_s_ * 3 + 4 * (uint64_t) Tc_ * (htp_buf_ + htp_gbuf_ + hp.n_embd) +
                        4 * htp_part_ + (htp_part_ > 0 ? cpos + 4 * (uint64_t) Tc_ : 0u) +
                        4 * (uint64_t) Tc_ * (uint64_t) (hp.kpool > 0 ? opt_.n_ctx / hp.kpool + 1 : 1) +
                        4 * (uint64_t) n_s_ * (uint64_t) max_pg_ + lay.bytes + (16u << 20);
        }
        const int n_ep = opt_.devices.size() > 1 ? ops_->n_devices() - 1 : 0;
        const int64_t kv_res =
            opt_.kv_resident > 0 ? opt_.kv_resident : ((opt_.n_ctx >= 65536 && n_ep == 0 && opt_.kv_streaming != 0) ? 4096 : 16384);
        kv_win_              = (int32_t) std::min<int64_t>(max_pg_, (kv_res + kl_.page_cells - 1) / kl_.page_cells);
        const int32_t kv_dev = (int32_t) std::min<int64_t>((int64_t) n_s_ * max_pg_, (int64_t) n_s_ * (kv_win_ + 1));
        if (opt_.tp < 1 || opt_.tp > n_ep + 1) {
            throw error("GPU backend: tensor parallel over " + std::to_string(opt_.tp) + " GPUs needs --gpus with at least "
                        "that many");
        }
        wo.tp       = opt_.tp;
        wo.tp_heads = htp_n_ > 1;
        wo.tp_rows  = tp_rows_;
        {
            const char * i8e = std::getenv("MAYA_Q4_I8_DENSE");
            const bool   off = i8e != nullptr && std::string(i8e) == "0";
            bool         hc_fast_all = fb_ != nullptr && fb_->hc_fast_supported(0);
            if (hc_fast_all && n_ep == 1) {
                hc_fast_all = fb_->hc_fast_supported(1);
            }
            wo.fast_i8_dense = !off && fast_mode && !opt_.repeatable && hc_fast_all &&
                               ((n_ep == 0 && opt_.tp == 1) ||
                                (n_ep == 1 && opt_.tp == 2 && htp_n_ == 2 && tp_rows_ < 2));
        }
        const uint64_t ep_rows = (uint64_t) Tc_ * (uint64_t) k0;
        int64_t        nff_max = 1;
        for (uint32_t x : hp.n_ff_exp) {
            nff_max = std::max<int64_t>(nff_max, x);
        }
        const uint64_t tp_bytes = opt_.tp > 1 ? 4 * ((uint64_t) Tc_ * (4 * (uint64_t) hp.n_embd + 16384) +
                                                     64 * ((uint64_t) hp.n_vocab / (uint64_t) opt_.tp + 128))
                                              : 0;
        const std::vector<uint64_t> b_sym_bufs = htp_n_ == 2 ? q4_dev_forward_sym_bufs(m_, Tc_) : std::vector<uint64_t>{};
        uint64_t                    sym_buf_bytes = 0;
        for (uint64_t x : b_sym_bufs) {
            sym_buf_bytes += 4 * x + (x > 0 ? 256u : 0u);
        }
        const uint64_t ep_dev_bytes = 4 * ep_rows * (2 * (uint64_t) hp.n_embd + 3 * (uint64_t) nff_max) + 4 * ep_rows +
                                      16 * (ep_rows + hp.n_expert) + 8 * (uint64_t) Tc_ * (uint64_t) hp.n_embd +
                                      4 * (uint64_t) Tc_ + sym_buf_bytes + (4u << 10) + tp_bytes;
        q4_mem_need need = dev_need(m_, lay.bytes, kv_bytes);
        int32_t  k_spec_plan     = 0;
        uint64_t spec_plan_bytes = 0;
        const bool snap_bf16_plan =
            fast_mode && !opt_.repeatable && htp_n_ <= 1 && fb_ != nullptr && fb_->hc_fast_supported(0) &&
            hp.ssm_d_state == 128 && hp.ssm_d_conv == 4 && hp.ssm_dt_rank > 0 && hp.ssm_dt_rank <= 128;
        {
            const char * cv = std::getenv("MAYA_Q4_SPEC_CUT");
            if (mtp_ && !opt_.repeatable && !(cv != nullptr && std::string(cv) == "0") && sl_.last_h != q4_none) {
                int32_t k_lim = (n_ep == 0 && hp.n_expert > 0) ? (snap_bf16_plan ? 3 : 2) : 3;
                if (const char * sk = std::getenv("MAYA_Q4_SPEC_K")) {
                    const int v = std::atoi(sk);
                    if (v >= 1 && v <= 7) {
                        k_lim = v;
                    }
                }
                k_spec_plan          = std::min<int32_t>(k_lim, std::max<int32_t>(0, Tc_ - 1));
                const uint64_t ple_b = (htp_n_ > 1 && hp.has_ple()) ? hp.ple_state_floats() * sizeof(float) : 0u;
                const uint64_t lh_b  = (uint64_t) hp.hc_dim() * sizeof(float);
                const uint64_t sb_b  = htp_n_ > 1 ? htp_sl_.slot_bytes : (snap_bf16_plan ? (sl_.slot_bytes >> 1) : sl_.slot_bytes);
                spec_plan_bytes      = (uint64_t) k_spec_plan * (sb_b + ple_b + lh_b + 512u);
            }
        }
        const uint64_t win_plan_bytes =
            (htp_n_ == 1 && win_cap_ >= 2) ? sl_.slot_bytes * (uint64_t) (win_cap_ - 1) : 0u;
        need.fixed += std::max<uint64_t>(spec_plan_bytes, win_plan_bytes);
        const int n_rpd_plan = k_spec_plan >= 2 ? 0 : std::min<int>(2 * n_s_, mtp_ ? 4 : 2);
        need.fixed += (uint64_t) n_rpd_plan * (sl_.slot_bytes + (htp_n_ > 1 ? htp_sl_.slot_bytes : 0) + 512);  // (rpd)
        need.fixed += htp_bytes + (htp_n_ > 1 ? 4 * (uint64_t) Tc_ * std::max(htp_buf_, htp_gbuf_) *
                                                    (uint64_t) (htp_n_ - 1) : 0);
        uint64_t kv_rb = 0;
        for (uint32_t il = 0; il < hp.n_layer_all && il < kl_.k_off.size(); ++il) {
            if (kl_.k_off[il] == q4_none) {
                continue;
            }
            const uint64_t last = kl_.kp_off.empty() || kl_.kp_off[il] == q4_none ? kl_.v_off[il] : kl_.kp_off[il];
            uint64_t       end  = kl_.page_bytes;
            for (const std::vector<uint64_t> * v : {&kl_.k_off, &kl_.v_off, &kl_.kp_off}) {
                for (uint64_t o : *v) {
                    end = o != q4_none && o > last && o < end ? o : end;
                }
            }
            kv_rb = std::max<uint64_t>(kv_rb, end - kl_.k_off[il]);
        }
        const uint64_t kv_stage_cap     = std::min<uint64_t>(kv_rb * (uint64_t) max_pg_, 64ull << 20);
        const uint64_t kv_stage         = kv_stage_cap + 4 * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const uint64_t kv_rb_loc        = htp_n_ > 1 ? htp_region_max() : 0;
        const uint64_t kv_stage_loc_cap = std::min<uint64_t>(kv_rb_loc * (uint64_t) max_pg_, 64ull << 20);
        const uint64_t loc_window =
            htp_n_ > 1 ? htp_kl_.page_bytes * (uint64_t) kv_dev + kv_stage_loc_cap +
                             4 * (uint64_t) n_s_ * (uint64_t) max_pg_
                       : 0;
        need.kv_window = kv_win_ < max_pg_ ? kl_.page_bytes * (uint64_t) kv_dev + kv_stage + loc_window : 0;
        need.fixed += (uint64_t) n_ep * (8 * ep_rows * hp.n_embd + 4 * ep_rows + (4u << 10)) +
                      tp_bytes * (uint64_t) (opt_.tp > 1 ? opt_.tp - 1 : 0);
        for (int dv = 1; dv <= n_ep; ++dv) {
            const uint64_t u    = q4_dev_usable(ops_->info(dv), opt_.vram_reserve + extra, q4::os::query_memory(), knobs.vram_cap);
            const uint64_t keep = ep_dev_bytes + (256ull << 20) +
                                  (dv < htp_n_ ? htp_bytes + (uint64_t) k_spec_plan * htp_sl_.slot_bytes +
                                                     (opt_.kv_streaming == 1 && kv_win_ < max_pg_ ? loc_window
                                                                                                  : b_pages_loc)
                                               : 0);
            wo.ep_budget.push_back(u > keep ? u - keep : 0);
        }
        const uint64_t stage_plan_bytes = [&]() -> uint64_t {
            if (!(m_.file().is_fitq() && fast_mode && n_ep == 0 && hp.n_expert > 0 && Tc_ > 8)) {
                return 0u;
            }
            uint64_t mb = Tc_ > 16 ? 64u : 32u;
            if (const char * ev = std::getenv("MAYA_Q4_STAGE_MB")) {
                const int v = std::atoi(ev);
                mb          = v <= 0 ? 0u : (uint64_t) std::min(v, 192);
            }
            return mb << 20;
        }();
        need.fixed += stage_plan_bytes +
                      (stage_plan_bytes > 0
                           ? 4u * (uint64_t) hp.n_expert * sizeof(void *) +
                                 (uint64_t) (hp.n_layer + 2u) * (uint64_t) hp.n_expert + 2048u
                           : 0u);
        const q4_mem_split ms = q4_mem_plan(m_, wo, di, opt_.vram_reserve + extra, opt_.ram_experts, need, knobs, plan_);
        try {
            q4w_upload(*ops_, plan_);
        } catch (const std::exception & e) {
            throw error(std::string("GPU backend: while placing the weights: ") + e.what() +
                        " - a shorter --max-context, --kv q8 or more --reserve-gb leaves the card the room (the routed "
                        "experts that no longer fit are kept in RAM)");
        }
        tiers_.reset(new q4_expert_tiers(*ops_, plan_, Tc_, ms.hot, opt_.lane_threads, UINT64_MAX, opt_.direct_io));
        tiers_->profile_out = knobs.profile_out;
        f_.host_sel         = tiers_->has_drive() || !tiers_->profile_out.empty();
        int cl_mode         = opt_.cpu_lane;  // -1 auto, 0 off, 1 on
        if (const char * ev = std::getenv("MAYA_Q4_GPU_CPU_LANE")) {
            const std::string sv(ev);
            if (sv == "0" || sv == "off" || sv == "false") {
                cl_mode = 0;
            } else if (sv == "1" || sv == "on" || sv == "true") {
                cl_mode = 1;
            } else if (sv == "auto") {
                cl_mode = -1;
            }
        }
        if (fast_mode) {
            // Repack VRAM experts and pinned mapped RAM experts into Tensor-Core IMMA layout (shared seamlessly by
            // GPU IMMA and the AVX-512 hybrid CPU FITQ IMMA lane); layers with drive-tier (file) experts stay raw.
            q4w_fitq_repack(*ops_, plan_, [&](const void * dtable, size_t x) -> uint8_t * {
                return const_cast<uint8_t *>(tiers_->expert(dtable, (int64_t) x));
            });
        }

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
            kraw_slot_              = align_up(kraw_at, 256);
            const uint64_t kraw_tot = kraw_slot_ * (uint64_t) n_s_;
            if (ms.kraw_host) {
                f_.kraw    = static_cast<uint8_t *>(tiers_->map_alloc(kraw_tot));
                kraw_host_ = true;
                kv_host_  += kraw_tot;
                std::memset(f_.kraw, 0, (size_t) kraw_tot);
            } else {
                f_.kraw          = static_cast<uint8_t *>(take(kraw_tot, "the indexer keys"));
                dev_kv_bytes[0] += kraw_tot;
                ops_->fill(L_, f_.kraw, 0, (size_t) kraw_tot);
            }
            f_.kraw_slot = kraw_slot_;
        }
        f_.kraw_off = kraw_off_;

        f_.ops            = ops_.get();
        f_.fb             = fb_;
        f_.m              = &m_;
        f_.plan           = &plan_;
        f_.lay            = &lay;
        f_.sl             = &sl_;
        f_.kl             = &kl_;
        f_.L              = L_;
        f_.T_cap          = Tc_;
        f_.n_ctx          = (int32_t) opt_.n_ctx;
        f_.max_pages      = max_pg_;
        f_.n_slots        = n_s_;
        f_.mtp            = mtp_;
        f_.fast           = fast_mask_;
        f_.prefill        = prefill_opt_;
        f_.tiers          = tiers_.get();
        f_.gpu_vram_picks = &gpu_vram_picks_;
        f_.rec            = static_cast<uint8_t *>(take(lay.bytes, "the step record"));
        {  // per-slot T=1 step headers and pool RoPE staging for multi-request batched decode (step_batch)
            std::vector<q4_step> hs((size_t) n_s_);
            for (int32_t s = 0; s < n_s_; ++s) {
                hs[(size_t) s].T    = 1;
                hs[(size_t) s].slot = s;
            }
            f_.batch_steps = static_cast<q4_step *>(take(hs.size() * sizeof(q4_step), "the batch step headers"));
            ops_->copy(L_, f_.batch_steps, hs.data(), hs.size() * sizeof(q4_step));
            const uint64_t pr_n = std::max<uint64_t>(1u, (uint64_t) n_s_ * (uint64_t) std::max<uint32_t>(1u, hp.n_rot));
            f_.batch_pool_rope  = static_cast<float *>(take(pr_n * sizeof(float), "the batch pool RoPE"));
        }
        f_.state         = static_cast<uint8_t *>(take(b_state, "the sequences' state"));
        dev_kv_bytes[0] += b_state;
        ops_->fill(L_, f_.state, 0, (size_t) b_state);
        if (kl_.page_bytes > 0) {
            if (ms.kv_stream) {  // the window's pages in VRAM, every page's room in pinned RAM
                f_.pages       = static_cast<uint8_t *>(take(kl_.page_bytes * (uint64_t) kv_dev, "the KV pages"));
                f_.pages_host  = static_cast<uint8_t *>(tiers_->map_alloc(b_pages));
                f_.n_dev_pages = kv_dev;
                pages_.reset(new q4_kv_pages(kv_dev + n_s_ * max_pg_, kl_.page_cells, n_s_, max_pg_, kv_dev, kv_win_));
                kv_host_         += b_pages;
                f_.kv_stage       = static_cast<uint8_t *>(take(kv_stage_cap, "the KV stage"));
                f_.kv_stage_bytes = kv_stage_cap;
                std::vector<int32_t> st_tab((size_t) n_s_ * (size_t) max_pg_);
                for (size_t i = 0; i < st_tab.size(); ++i) {
                    st_tab[i] = (int32_t) (i % (size_t) max_pg_);
                }
                int32_t * stt = static_cast<int32_t *>(take(4 * st_tab.size(), "the KV stage table"));
                ops_->copy(L_, stt, st_tab.data(), 4 * st_tab.size());
                f_.stage_tab     = stt;
                dev_kv_bytes[0] += kl_.page_bytes * (uint64_t) kv_dev + kv_stage_cap + 4 * st_tab.size();
                dev_kv_ram[0]   += b_pages;
            } else {
                f_.pages = static_cast<uint8_t *>(ms.kv_ram ? tiers_->map_alloc(b_pages) : take(b_pages, "the KV pages"));
                if (ms.kv_ram) {
                    dev_kv_ram[0] += b_pages;
                } else {
                    dev_kv_bytes[0] += b_pages;
                }
                kv_win_ = 0;
            }
        }
        f_.page_tab      = static_cast<int32_t *>(take(b_ptab, "the KV page table"));
        dev_kv_bytes[0] += b_ptab;
        upload_pages(true);
        f_.dev_i32  = static_cast<int32_t *>(take(b_i32, "the step's expert columns"));
        f_.cell_pos = static_cast<int32_t *>(take(cpos, "the sequences' cell positions"));
        ops_->fill(L_, f_.cell_pos, 0, (size_t) cpos);
        f_.dev_f32 = static_cast<float *>(take(b_f32, "the step's routing weights"));
        f_.dev_grp = static_cast<int32_t *>(
            take(sizeof(int32_t) * 4 * ((uint64_t) Tc_ * k0 + (uint64_t) hp.n_expert), "the grouped expert tiles"));
        f_.logits  = static_cast<float *>(take(b_logit, "the logits rows"));
        {  // the MoE routing's round trip through pinned memory (q4_fwd::pin): the router's rows, then the tables
            f_.pin_probs = (4 * (uint64_t) Tc_ * hp.n_expert + 255) / 256 * 256;
            f_.pin_bytes = f_.pin_probs + 4 * (6 * (uint64_t) Tc_ * (uint64_t) k0 + 3 * (uint64_t) hp.n_expert) + 4096;
            try {
                f_.pin = static_cast<uint8_t *>(ops_->alloc(0, (size_t) f_.pin_bytes, q4_mem::host_pinned));
                pin_   = f_.pin;
            } catch (const std::exception &) {
                f_.pin = nullptr;
            }
        }
        if (tiers_->n_ram() + tiers_->n_file() > 0) {
            int32_t max_t = std::max<int32_t>(1, std::min<int32_t>(Tc_, opt_.cpu_lane_max_t > 0 ? opt_.cpu_lane_max_t : 8));
            if (const char * ev = std::getenv("MAYA_Q4_CPU_LANE_MAX_T")) {
                const int v = std::atoi(ev);
                if (v >= 1) {
                    max_t = std::min<int32_t>(Tc_, v);
                }
            }
            const int phys  = std::max(1, q4::physical_core_count());
            const int def_t = phys >= 28 ? std::min(32, phys - 4) : (phys > 2 ? phys - 2 : phys);
            lane_threads_   = opt_.lane_threads > 0 ? opt_.lane_threads : def_t;
            if (const char * ev = std::getenv("MAYA_Q4_LANE_THREADS")) {
                const int v = std::atoi(ev);
                if (v >= 1) {
                    lane_threads_ = std::min(v, phys);
                }
            }
            f_.cpu_lane_max_t        = max_t;
            f_.cpu_lane_force        = cl_mode == 1;
            f_.cpu_lane_picks        = &cpu_lane_picks_;
            const uint64_t slots_max = (uint64_t) max_t * (uint64_t) k0;
            try {
                f_.lane_d_out = static_cast<float *>(take(slots_max * (uint64_t) hp.n_embd * sizeof(float), "the CPU lane output"));
                f_.lane_d_idx = static_cast<int32_t *>(take(slots_max * sizeof(int32_t), "the CPU lane indices"));
                try {
                    const uint64_t cur_t = (uint64_t) std::max<int32_t>(max_t, Tc_);
                    lane_h_cur_ = static_cast<float *>(ops_->alloc(0, (size_t) (cur_t * hp.n_embd * sizeof(float)),
                                                                   q4_mem::host_pinned));
                    lane_h_y_   = static_cast<float *>(ops_->alloc(0, (size_t) (cur_t * hp.n_embd * sizeof(float)),
                                                                   q4_mem::host_pinned));
                    lane_h_out_ = static_cast<float *>(ops_->alloc(0, (size_t) (slots_max * hp.n_embd * sizeof(float)),
                                                                   q4_mem::host_pinned));
                    lane_h_idx_ = static_cast<int32_t *>(ops_->alloc(0, (size_t) (slots_max * sizeof(int32_t)),
                                                                     q4_mem::host_pinned));
                    f_.lane_h_cur = lane_h_cur_;
                    f_.lane_h_y   = lane_h_y_;
                    f_.lane_h_out = lane_h_out_;
                    f_.lane_h_idx = lane_h_idx_;
                } catch (const std::exception &) {
                }
                const bool fitq_simd   = m_.file().is_fitq() &&
                                         q4::cpu::default_lane().k.fitq_imma_slab != nullptr &&
                                         lane_threads_ >= 8 && tiers_->n_ram() > 0 && n_ep == 0;
                const bool fitq_avx512 = fitq_simd && q4::cpu::default_lane().level == q4::cpu::isa::avx512;
                const bool high_vram   = tiers_->n_vram() >= tiers_->n_ram() * 2;
                const bool fitq_auto   = fitq_avx512 || (fitq_simd && !high_vram);
                const bool trellis     = m_.file().is_fitq() || m_.file().is_exl3();
                const bool want_on =
                    (cl_mode == 1) || (cl_mode < 0 && !opt_.repeatable && ((!trellis && lane_threads_ >= 2) || fitq_auto));
                if (want_on) {
                    if (lane_threads_ > 1) {
                        lane_pool_.reset(new q4::thread_pool(lane_threads_, q4::numa::mode::cores, false));
                    }
                    f_.lane_pool = lane_pool_.get();
                    lane_async_.reset(new q4_lane_async(lane_pool_ ? lane_pool_->worker_cpu(0) : -1));
                    f_.lane_async = lane_async_.get();
                    if (fitq_avx512 && f_.lane_h_y != nullptr) {
                        const int pf_t = std::min(40, phys > 2 ? phys - 2 : phys);
                        if (pf_t > lane_threads_) {
                            prefill_pool_.reset(new q4::thread_pool(pf_t, q4::numa::mode::cores, false));
                            f_.prefill_pool = prefill_pool_.get();
                        }
                        f_.cpu_lane_prefill = true;
                    }
                    f_.cpu_lane = true;
                }
                cpu_lane_ready_ = true;
            } catch (const std::exception &) {
                f_.lane_d_out   = nullptr;
                f_.lane_d_idx   = nullptr;
                f_.cpu_lane     = false;
                cpu_lane_ready_ = false;
            }
            if (stage_plan_bytes > 0 && tiers_->n_ram() > 0 && hp.n_expert > 0) {
                try {
                    const size_t pt_b = (size_t) hp.n_expert * sizeof(const uint8_t *);
                    f_.stage_buf      = static_cast<uint8_t *>(take(stage_plan_bytes, "the expert DMA stage"));
                    f_.stage_bytes    = (size_t) stage_plan_bytes;
                    f_.stage_d_gu     = static_cast<const uint8_t **>(take(pt_b, "the expert stage table"));
                    f_.stage_d_dn     = static_cast<const uint8_t **>(take(pt_b, "the expert stage table"));
                    stage_h_gu_       = static_cast<const uint8_t **>(ops_->alloc(0, pt_b, q4_mem::host_pinned));
                    stage_h_dn_       = static_cast<const uint8_t **>(ops_->alloc(0, pt_b, q4_mem::host_pinned));
                    std::memset(stage_h_gu_, 0, pt_b);
                    std::memset(stage_h_dn_, 0, pt_b);
                    f_.stage_h_gu      = stage_h_gu_;
                    f_.stage_h_dn      = stage_h_dn_;
                    f_.stage_d_gu2[0]  = f_.stage_d_gu;
                    f_.stage_d_dn2[0]  = f_.stage_d_dn;
                    f_.stage_d_gu2[1]  = static_cast<const uint8_t **>(take(pt_b, "the expert stage table"));
                    f_.stage_d_dn2[1]  = static_cast<const uint8_t **>(take(pt_b, "the expert stage table"));
                    f_.stage_mask_d[0] = static_cast<uint8_t *>(take((size_t) hp.n_expert, "the expert stage mask"));
                    f_.stage_mask_d[1] = static_cast<uint8_t *>(take((size_t) hp.n_expert, "the expert stage mask"));
                    f_.vram_mask_d     = static_cast<uint8_t *>(take((size_t) hp.n_layer * (size_t) hp.n_expert, "the expert vram mask"));
                    const size_t mb_h  = 2u << 20;
                    stage_meta_h_      = static_cast<uint8_t *>(ops_->alloc(0, mb_h, q4_mem::host_pinned));
                    std::memset(stage_meta_h_, 0, mb_h);
                    f_.stage_meta_h     = stage_meta_h_;
                    f_.stage_meta_bytes = mb_h;
                } catch (const std::exception &) {
                    f_.stage_buf        = nullptr;
                    f_.stage_bytes      = 0;
                    f_.stage_d_gu       = nullptr;
                    f_.stage_d_dn       = nullptr;
                    f_.stage_h_gu       = nullptr;
                    f_.stage_h_dn       = nullptr;
                    f_.stage_d_gu2[0]   = f_.stage_d_gu2[1] = nullptr;
                    f_.stage_d_dn2[0]   = f_.stage_d_dn2[1] = nullptr;
                    f_.stage_mask_d[0]  = f_.stage_mask_d[1] = nullptr;
                    f_.vram_mask_d      = nullptr;
                    f_.stage_meta_h     = nullptr;
                    f_.stage_meta_bytes = 0;
                }
            }
            try {
                const size_t pk_b = 65536u;
                f_.moe_pack_d     = static_cast<uint8_t *>(take(pk_b, "the MoE routing packet"));
                moe_pack_h_       = static_cast<uint8_t *>(ops_->alloc(0, pk_b, q4_mem::host_pinned));
                f_.moe_pack_h     = moe_pack_h_;
                f_.moe_pack_bytes = pk_b;
                const size_t xq_b = (size_t) 8u * (size_t) hp.n_embd + 512u;
                f_.moe_xq_cur     = static_cast<float *>(take(xq_b, "the MoE activation cache"));
                if (ops_->n_devices() == 1 && fb_->host_signal_supported(0)) {
                    f_.pre_flag_h = static_cast<uint32_t *>(tiers_->map_alloc(256u));
                    std::memset(f_.pre_flag_h, 0, 256u);
                    f_.pre_flag_d = f_.pre_flag_h;
                }
            } catch (const std::exception &) {
                f_.moe_pack_d     = nullptr;
                f_.moe_pack_h     = nullptr;
                f_.moe_pack_bytes = 0;
                f_.moe_xq_cur     = nullptr;
                f_.pre_flag_h     = nullptr;
                f_.pre_flag_d     = nullptr;
            }
        }
        for (int dv = 1; dv <= n_ep; ++dv) {
            q4_fwd_ep X;
            X.dev   = dv;
            X.views = &plan_.dev_ep[(size_t) dv];
            for (const q4w_tensor & t : plan_.tensors) {
                if ((size_t) dv < t.ep_dtable.size() && t.ep_dtable[(size_t) dv] != nullptr) {
                    X.slots[t.ep_dtable[(size_t) dv]] = &t.ep_ptrs;
                }
            }
            X.x     = static_cast<float *>(ep_take(dv, 4 * ep_rows * hp.n_embd));
            X.y     = static_cast<float *>(ep_take(dv, 4 * ep_rows * hp.n_embd));
            X.gu    = static_cast<float *>(ep_take(dv, 8 * ep_rows * (uint64_t) nff_max));
            X.act   = static_cast<float *>(ep_take(dv, 4 * ep_rows * (uint64_t) nff_max));
            X.ident = static_cast<int32_t *>(ep_take(dv, 4 * ep_rows));
            X.grp   = static_cast<int32_t *>(ep_take(dv, 16 * (ep_rows + hp.n_expert)));
            std::vector<int32_t> id((size_t) ep_rows);
            std::iota(id.begin(), id.end(), 0);
            ops_->copy(q4_launch{dv, q4_queue_compute}, X.ident, id.data(), id.size() * sizeof(int32_t));
            X.x0   = static_cast<float *>(take(4 * ep_rows * hp.n_embd, "the EP scratch"));
            X.y0   = static_cast<float *>(take(4 * ep_rows * hp.n_embd, "the EP scratch"));
            X.idx0 = static_cast<int32_t *>(take(4 * ep_rows, "the EP scratch"));
            f_.ep.push_back(std::move(X));
        }
        if (fast_mode && fb_->moe_gpu_supported(0) && hp.n_expert > 0 && hp.n_expert <= 512) {
            bool all_devs_ok = true;
            for (const q4_fwd_ep & X : f_.ep) {
                if (!fb_->moe_gpu_supported(X.dev)) {
                    all_devs_ok = false;
                    break;
                }
            }
            if (all_devs_ok) {
                const size_t n_lay       = std::min(plan_.host.layers.size(), plan_.dev.layers.size());
                const size_t ne          = (size_t) hp.n_expert;
                bool         any_gpu_lay = false;
                std::vector<uint8_t>              m0_all(n_lay * ne, 0);
                std::vector<std::vector<uint8_t>> mep_all(f_.ep.size(), std::vector<uint8_t>(n_lay * ne, 0));
                std::vector<char>                 lay_ok(n_lay, 0);
                for (size_t il = 0; il < n_lay; ++il) {
                    const q4w_layer & L = plan_.host.layers[il];
                    if (L.expert_tier.size() != ne || L.expert_dev.size() != ne) {
                        continue;
                    }
                    bool ok_lay = true;
                    for (size_t e = 0; e < ne; ++e) {
                        const q4w_tier tr = L.expert_tier[e];
                        if (tr == q4w_tier::vram) {
                            continue;
                        }
                        if (tr == q4w_tier::ram && f_.ep.empty()) {
                            continue;
                        }
                        ok_lay = false;
                        break;
                    }
                    if (!ok_lay) {
                        continue;
                    }
                    lay_ok[il]  = 1;
                    any_gpu_lay = true;
                    for (size_t e = 0; e < ne; ++e) {
                        if (L.expert_tier[e] == q4w_tier::ram || L.expert_dev[e] == 0) {
                            m0_all[il * ne + e] = 1;
                        }
                        for (size_t k = 0; k < f_.ep.size(); ++k) {
                            if (L.expert_tier[e] == q4w_tier::vram && L.expert_dev[e] == f_.ep[k].dev) {
                                mep_all[k][il * ne + e] = 1;
                            }
                        }
                    }
                }
                if (any_gpu_lay) {
                    uint8_t * m0_dev = static_cast<uint8_t *>(take(m0_all.size(), "the GPU MoE mask"));
                    ops_->copy(L_, m0_dev, m0_all.data(), m0_all.size());
                    f_.moe_mask.assign(n_lay, nullptr);
                    for (size_t il = 0; il < n_lay; ++il) {
                        if (lay_ok[il]) {
                            f_.moe_mask[il] = m0_dev + il * ne;
                        }
                    }
                    f_.moe_tok_in   = static_cast<int32_t *>(take(4 * ep_rows, "the GPU MoE routing"));
                    f_.moe_slot_pos = static_cast<int32_t *>(take(4 * ep_rows, "the GPU MoE routing"));
                    f_.moe_meta     = static_cast<int32_t *>(take(16, "the GPU MoE routing"));
                    if (tiers_->n_ram() > 0 || !knobs.profile_out.empty()) {
                        const size_t cnt_n = n_lay * ne;
                        f_.moe_counts      = static_cast<int32_t *>(take(cnt_n * sizeof(int32_t), "the MoE counts"));
                        ops_->fill(L_, f_.moe_counts, 0, cnt_n * sizeof(int32_t));
                        f_.moe_counts_ne = ne;
                        f_.moe_counts_n  = cnt_n;
                        try {
                            pin_moe_counts_ =
                                static_cast<int32_t *>(ops_->alloc(0, cnt_n * sizeof(int32_t), q4_mem::host_pinned));
                        } catch (const std::exception &) {
                            pin_moe_counts_ = nullptr;
                        }
                    }
                    for (size_t k = 0; k < f_.ep.size(); ++k) {
                        q4_fwd_ep &     X = f_.ep[k];
                        const q4_launch LX{X.dev, q4_queue_compute};
                        uint8_t *       mk_dev = static_cast<uint8_t *>(ep_take(X.dev, mep_all[k].size()));
                        ops_->copy(LX, mk_dev, mep_all[k].data(), mep_all[k].size());
                        X.dev_mask.assign(n_lay, nullptr);
                        for (size_t il = 0; il < n_lay; ++il) {
                            if (lay_ok[il]) {
                                X.dev_mask[il] = mk_dev + il * ne;
                            }
                        }
                        X.sel      = static_cast<int32_t *>(ep_take(X.dev, 4 * ep_rows));
                        X.wts      = static_cast<float *>(ep_take(X.dev, 4 * (ep_rows + (uint64_t) Tc_)));
                        X.tok_in   = static_cast<int32_t *>(ep_take(X.dev, 4 * ep_rows));
                        X.slot_pos = static_cast<int32_t *>(ep_take(X.dev, 4 * ep_rows));
                        X.meta     = static_cast<int32_t *>(ep_take(X.dev, 16));
                        X.y_loc    = static_cast<float *>(ep_take(X.dev, 4 * (uint64_t) Tc_ * hp.n_embd));
                        X.sh       = static_cast<float *>(ep_take(X.dev, 4 * (uint64_t) Tc_ * hp.n_embd));
                    }
                    f_.moe_gpu = true;
                }
            }
        }
        if (fast_mode && ops_->n_devices() == 2) {
            const uint64_t need_slot =
                std::max<uint64_t>(5u << 20, (uint64_t) Tc_ * (uint64_t) hp.n_embd * 4u +
                                                 (uint64_t) Tc_ * (uint64_t) k0 * 8u + 65536u);
            if (fb_->tp_mb_init(need_slot)) {
                f_.tp_mb      = true;
                f_.tp_mb_slot = (need_slot + 63u) & ~uint64_t(63u);
            }
        }
        {
            const char * gv  = std::getenv("MAYA_Q4_GPU_GRAPHS");
            const bool   off = gv != nullptr && std::string(gv) == "0";
            auto layer_gpu_moe_ready = [&](size_t il) -> bool {
                if (!f_.moe_gpu || il >= f_.moe_mask.size() || f_.moe_mask[il] == nullptr ||
                    il >= plan_.dev.layers.size() || il >= hp.n_ff_exp.size()) {
                    return false;
                }
                const q4w_layer & DL = plan_.dev.layers[il];
                if (DL.gate_up_exps.fq == nullptr || !DL.gate_up_exps.fq->repacked ||
                    DL.gate_up_exps.experts == nullptr || DL.down_exps.fq == nullptr || !DL.down_exps.fq->repacked ||
                    DL.down_exps.experts == nullptr || DL.gate_up_exps.fq->n_signs > 1 || (hp.n_ff_exp[il] % 4 != 0) ||
                    (hp.n_embd % 4 != 0)) {
                    return false;
                }
                for (const q4_fwd_ep & X : f_.ep) {
                    if (il >= X.dev_mask.size() || X.dev_mask[il] == nullptr || il >= X.views->layers.size()) {
                        return false;
                    }
                    const q4w_layer & EL = X.views->layers[il];
                    if (EL.gate_up_exps.fq == nullptr || !EL.gate_up_exps.fq->repacked ||
                        EL.gate_up_exps.experts == nullptr || EL.down_exps.fq == nullptr || !EL.down_exps.fq->repacked ||
                        EL.down_exps.experts == nullptr || EL.gate_up_exps.fq->n_signs > 1) {
                        return false;
                    }
                }
                return true;
            };
            bool all_step_gpu = f_.moe_gpu && hp.n_expert <= 512 && k0 <= 32 && hp.n_expert_groups <= 64;
            for (size_t il = 0; il < (size_t) plan_.n_planned && all_step_gpu; ++il) {
                all_step_gpu = layer_gpu_moe_ready(il);
            }
            const bool mtp_only_gpu =
                mtp_ && f_.moe_gpu && hp.n_expert <= 512 && k0 <= 32 && hp.n_expert_groups <= 64 &&
                layer_gpu_moe_ready(hp.n_layer);
            const bool dev_ok = ops_->n_devices() == 1 || (ops_->n_devices() == 2 && f_.tp_mb);
            fast_graphs_ok_   = fast_mode && !off && di.graphs && all_step_gpu && dev_ok;
            fast_graphs_      = fast_graphs_ok_ && !f_.cpu_lane;
            f_.cpu_lane_min_t =
                (fast_graphs_ok_ && f_.cpu_lane && opt_.cpu_lane != 1 && std::getenv("MAYA_Q4_CPU_LANE") == nullptr) ? 2 : 1;
            mtp_graphs_       = fast_mode && !off && di.graphs && mtp_only_gpu && dev_ok;
            bool lg_layers_ok = fast_mode && !off && di.graphs && ops_->n_devices() == 1 && f_.pin != nullptr &&
                                f_.lane_h_cur != nullptr && (!mtp_ || mtp_graphs_) && hp.n_layer > 0;
            for (uint32_t il = 0; il < hp.n_layer && lg_layers_ok; ++il) {
                lg_layers_ok = q4_lane_layer_supported(m_, (int) il, true);
            }
            layer_graphs_ok_ = lg_layers_ok;
        }
        if (htp_n_ > 1 && plan_.head_tp == htp_n_) {
            const uint64_t np_h = hp.kpool > 0 ? (uint64_t) (opt_.n_ctx / hp.kpool + 1) : 1;
            f_.htp.resize((size_t) htp_n_);
            for (int k = 0; k < htp_n_; ++k) {
                q4_fwd_htp & X     = f_.htp[(size_t) k];
                auto         alloc = [&](uint64_t bytes) { return k == 0 ? take(bytes, "the TP buffers") : ep_take(k, bytes); };
                const q4_launch Lk{k, q4_queue_compute};
                X.dev   = k;
                X.views = &plan_.heads_dev[(size_t) k];
                X.rec   = k == 0 ? f_.rec : static_cast<uint8_t *>(alloc(lay.bytes));
                if (k == 0) {
                    X.batch_steps = f_.batch_steps;
                } else {
                    std::vector<q4_step> hs((size_t) n_s_);
                    for (int32_t s = 0; s < n_s_; ++s) {
                        hs[(size_t) s].T    = 1;
                        hs[(size_t) s].slot = s;
                    }
                    X.batch_steps = static_cast<q4_step *>(alloc(hs.size() * sizeof(q4_step)));
                    ops_->copy(Lk, X.batch_steps, hs.data(), hs.size() * sizeof(q4_step));
                }
                X.state                   = static_cast<uint8_t *>(alloc(htp_sl_.slot_bytes * (uint64_t) n_s_));
                dev_kv_bytes[(size_t) k] += htp_sl_.slot_bytes * (uint64_t) n_s_;
                ops_->fill(Lk, X.state, 0, (size_t) (htp_sl_.slot_bytes * (uint64_t) n_s_));
                if (ms.kv_stream) {
                    X.pages          = static_cast<uint8_t *>(alloc(htp_kl_.page_bytes * (uint64_t) kv_dev));
                    X.pages_host     = static_cast<uint8_t *>(tiers_->map_alloc(b_pages_loc));
                    X.n_dev_pages    = kv_dev;
                    X.kv_stage       = static_cast<uint8_t *>(alloc(kv_stage_loc_cap));
                    X.kv_stage_bytes = kv_stage_loc_cap;
                    std::vector<int32_t> st_tab((size_t) n_s_ * (size_t) max_pg_);
                    for (size_t i = 0; i < st_tab.size(); ++i) {
                        st_tab[i] = (int32_t) (i % (size_t) max_pg_);
                    }
                    int32_t * stt = static_cast<int32_t *>(alloc(4 * st_tab.size()));
                    ops_->copy(Lk, stt, st_tab.data(), 4 * st_tab.size());
                    X.stage_tab               = stt;
                    kv_host_                 += b_pages_loc;
                    dev_kv_bytes[(size_t) k] += htp_kl_.page_bytes * (uint64_t) kv_dev + kv_stage_loc_cap + 4 * st_tab.size();
                    dev_kv_ram[(size_t) k]   += b_pages_loc;
                } else {
                    X.pages                   = static_cast<uint8_t *>(alloc(b_pages_loc));
                    dev_kv_bytes[(size_t) k] += b_pages_loc;
                }
                X.page_tab = k == 0 ? f_.page_tab : static_cast<int32_t *>(alloc(4 * (uint64_t) n_s_ * max_pg_));
                if (k > 0) {
                    dev_kv_bytes[(size_t) k] += 4 * (uint64_t) n_s_ * (uint64_t) max_pg_;
                }
                X.picked   = k == 0 ? nullptr : static_cast<int32_t *>(alloc(4 * (uint64_t) Tc_ * np_h));
                X.n_sel    = (k == 0 || htp_part_ == 0) ? nullptr : static_cast<int32_t *>(alloc(4 * (uint64_t) Tc_));
                if (htp_part_ > 0) {
                    X.cell_pos = k == 0 ? f_.cell_pos : static_cast<int32_t *>(alloc(cpos));
                    if (k > 0) {
                        ops_->fill(Lk, X.cell_pos, 0, (size_t) cpos);
                    }
                    X.part = static_cast<float *>(alloc(4 * htp_part_));
                }
                X.in      = k == 0 ? nullptr : static_cast<float *>(alloc(4 * (uint64_t) Tc_ * hp.n_embd));
                float * b = static_cast<float *>(alloc(4 * (uint64_t) Tc_ * (htp_buf_ + htp_gbuf_)));
                q4::hparams hl = hp;
                uint64_t    nq = 0, nk = 0;
                for (uint32_t il = 0; il < hp.n_layer; ++il) {
                    nq = std::max<uint64_t>(nq, (uint64_t) hp.n_head[il] / htp_n_ * hp.head_dim);
                    nk = std::max<uint64_t>(nk, (uint64_t) hp.n_head_kv[il] / htp_n_ * hp.head_dim);
                }
                hl.ssm_n_group /= (uint32_t) htp_n_;
                hl.ssm_dt_rank /= (uint32_t) htp_n_;
                const uint64_t cdl = hl.gdn_conv_dim(), vdl = (uint64_t) hl.ssm_dt_rank * hl.ssm_d_state;
                const uint64_t T = (uint64_t) Tc_;
                X.qf             = b;
                X.q              = X.qf + T * 2 * nq;
                X.att            = X.q + T * nq;
                X.k              = X.att + T * nq;
                X.v              = X.k + T * nk;
                X.gate           = htp_part_ > 0 ? (X.v + T * nk) : nullptr;
                X.qkvz           = b + T * htp_buf_;
                X.ba             = X.qkvz + T * (cdl + vdl);
                X.gx             = X.ba + T * 2 * hl.ssm_dt_rank;
                X.beta           = X.gx + T * cdl;
                X.g              = X.beta + T * hl.ssm_dt_rank;
                X.o              = X.g + T * hl.ssm_dt_rank;
                X.y              = X.o + T * vdl;
                X.back           = k == 0 ? nullptr : static_cast<float *>(take(4 * T * std::max(htp_buf_, htp_gbuf_), "the TP buffers"));
            }
            f_.htp_sl = &htp_sl_;
            f_.htp_kl = &htp_kl_;
            tp_note_ += ", its attention and gated DeltaNet heads split over " + std::to_string(htp_n_) +
                        " GPUs (each GPU its heads' state and K/V)";
            upload_pages(true);
        }
        {
            const int n_rpd = n_rpd_plan;
            rpd_htp_.assign(f_.htp.size(), {});
            for (int k = 0; k < n_rpd; ++k) {
                rpd_main_.push_back(take(sl_.slot_bytes, "the restore point slots"));
                dev_kv_bytes[0] += sl_.slot_bytes;
                for (size_t d = 0; d < f_.htp.size(); ++d) {
                    const int dev = f_.htp[d].dev;
                    rpd_htp_[d].push_back(dev == 0 ? take(htp_sl_.slot_bytes, "the restore point slots")
                                                   : ep_take(dev, htp_sl_.slot_bytes));
                    dev_kv_bytes[(size_t) dev] += htp_sl_.slot_bytes;
                }
            }
            rpd_owner_.assign((size_t) n_rpd, -1);
        }
        if (opt_.tp > 1) {
            uint64_t xin = 0, rows = 0;
            for (const q4w_tensor & t : plan_.tensors) {
                for (size_t q = 1; q < t.tp_parts.size(); ++q) {
                    const bool head = t.layer < 0;
                    xin             = std::max<uint64_t>(xin, (uint64_t) t.t->ne[0] * (head ? out_cap_ : Tc_));
                    rows            = std::max<uint64_t>(rows, (uint64_t) t.tp_parts[q].rows * (head ? out_cap_ : Tc_));
                }
            }
            f_.tp.resize((size_t) opt_.tp);
            for (int dv = 1; dv < opt_.tp; ++dv) {
                q4_fwd_tp & X              = f_.tp[(size_t) dv];
                X.dev                      = dv;
                X.x                        = static_cast<float *>(ep_take(dv, 4 * std::max<uint64_t>(xin, 1)));
                X.y                        = static_cast<float *>(ep_take(dv, 4 * std::max<uint64_t>(rows, 1)));
                X.back                     = static_cast<float *>(take(4 * std::max<uint64_t>(rows, 1), "the TP buffers"));
                dev_tp_bytes[(size_t) dv] += 4 * std::max<uint64_t>(xin, 1) + 4 * std::max<uint64_t>(rows, 1);
                dev_tp_bytes[0]           += 4 * std::max<uint64_t>(rows, 1);
            }
            int n_split = 0;
            for (const q4w_tensor & t : plan_.tensors) {
                n_split += t.tp_parts.empty() ? 0 : 1;
            }
            tp_note_ = ", tensor parallel over " + std::to_string(opt_.tp) + " GPUs (" + std::to_string(n_split) +
                       (n_split == 1 ? " matrix" : " matrices") + " split by rows)" + tp_note_;
        }
        float * arena_base = static_cast<float *>(take(arena_lay.total_floats * sizeof(float), "the step's scratch"));
        f_.buf.reserve(arena_lay.offsets.size());
        for (uint64_t off : arena_lay.offsets) {
            f_.buf.push_back(arena_base + off);
        }
        {
            const char * sv  = std::getenv("MAYA_Q4_SYM_TP2");
            const bool   off = sv != nullptr && std::string(sv) == "0";
            if (fast_mode && !off && plan_.sym_tp2 && f_.tp_mb && f_.moe_gpu && f_.htp.size() == 2 &&
                f_.ep.size() == 1 && f_.htp[0].dev == 0 && f_.htp[1].dev == 1 && f_.ep[0].dev == 1 &&
                !b_sym_bufs.empty()) {
                f_.sym_buf.reserve(b_sym_bufs.size());
                for (uint64_t n : b_sym_bufs) {
                    f_.sym_buf.push_back(n > 0 ? static_cast<float *>(ep_take(1, n * sizeof(float))) : nullptr);
                    if (n > 0) {
                        dev_tp_bytes[1] += n * sizeof(float);
                    }
                }
                f_.sym_views = &plan_.dev_sym;
                f_.sym_ok    = true;
            }
        }
        if (fast_mode && fb_->argmax_supported(0)) {
            try {
                const size_t n_arg = (size_t) std::max<int32_t>(1, out_cap_);
                f_.argmax_out[0]   = static_cast<q4a_argmax *>(take(2u * n_arg * sizeof(q4a_argmax), "the argmax buffer"));
                if (ops_->n_devices() >= 2 && fb_->argmax_supported(1)) {
                    f_.argmax_out[1] = static_cast<q4a_argmax *>(ep_take(1, n_arg * sizeof(q4a_argmax)));
                }
                pin_argmax_ =
                    static_cast<q4a_argmax *>(ops_->alloc(0, 2u * n_arg * sizeof(q4a_argmax), q4_mem::host_pinned));
            } catch (const std::exception &) {
                pin_argmax_ = nullptr;
            }
        }
        if (mtp_) {
            draft_buf_ = static_cast<uint8_t *>(
                take(128 + 64 * (uint64_t) Q4A_DRAFT_K * sizeof(q4a_top), "the MTP draft pick scratch"));
            if (has_sep_mtp_embd_) {
                f_.mtp_embd = static_cast<float *>(take((uint64_t) Tc_ * (uint64_t) hp.n_embd * sizeof(float), "the MTP embeddings"));
            }
            try {
                f_.draft_top[0] = static_cast<q4a_top *>(take(2u * Q4A_DRAFT_K * sizeof(q4a_top), "the MTP top-k buffer"));
                if (ops_->n_devices() >= 2) {
                    f_.draft_top[1] = static_cast<q4a_top *>(ep_take(1, (uint64_t) Q4A_DRAFT_K * sizeof(q4a_top)));
                }
                pin_top_ = static_cast<q4a_top *>(ops_->alloc(0, 2u * Q4A_DRAFT_K * sizeof(q4a_top), q4_mem::host_pinned));
            } catch (const std::exception &) {
                pin_top_ = nullptr;
            }
            if (sl_.pool.size() > hp.n_layer && sl_.pool[hp.n_layer] != q4_none && hp.kpool > 0) {
                mtp_pool_bytes_  = (uint64_t) hp.kpool * q4_kv_row_bytes(kv_type_, (int32_t) hp.indexer_head_size);
                mtp_pool_save_   = static_cast<uint8_t *>(take(mtp_pool_bytes_, "the MTP pool save"));
                dev_kv_bytes[0] += mtp_pool_bytes_;
            }
        }
        // In-pass verify window (f_.win) & speculative verify snapshots (f_.spec_snap_*): on 1-GPU (f_.htp.empty()),
        // they share the same VRAM snapshot buffer with zero extra memory overhead.
        {
            const char * cv     = std::getenv("MAYA_Q4_SPEC_CUT");
            const bool   off    = opt_.repeatable || (cv != nullptr && std::string(cv) == "0");
            bool         qsa_ok = true;
            for (size_t il = 0; il < plan_.dev.layers.size(); ++il) {
                if (plan_.dev.layers[il].qsa && (f_.kraw == nullptr || kraw_off_[il] == q4_none)) {
                    qsa_ok = false;
                    break;
                }
            }
            const uint64_t ple_b   = hp.has_ple() ? hp.ple_state_floats() * sizeof(float) : 0u;
            const uint64_t lh_b    = (uint64_t) hp.hc_dim() * sizeof(float);
            const uint64_t reserve = 224ull << 20;
            if (!f_.htp.empty()) {
                if (!off && qsa_ok && sl_.last_h != q4_none) {
                    const int32_t k_want =
                        tiers_->n_ram() > 0 ? std::min<int32_t>(2, std::max<int32_t>(0, Tc_ - 1))
                                            : std::min<int32_t>(7, std::max<int32_t>(0, Tc_ - 1));
                    uint64_t min_f = ops_->info(0).mem_free;
                    for (size_t d = 1; d < f_.htp.size(); ++d) {
                        min_f = std::min<uint64_t>(min_f, ops_->info(f_.htp[d].dev).mem_free);
                    }
                    const uint64_t per_k = htp_sl_.slot_bytes + ple_b + lh_b;
                    int32_t        k_use = 0;
                    if (per_k > 0 && min_f > reserve + per_k) {
                        k_use = (int32_t) std::min<uint64_t>((uint64_t) k_want, (min_f - reserve) / per_k);
                    }
                    if (k_use >= 1) {
                        try {
                            f_.spec_snap_last_h = static_cast<float *>(take((uint64_t) k_use * lh_b, "the speculative snapshots"));
                            if (ple_b > 0) {
                                f_.spec_snap_ple0        = static_cast<uint8_t *>(take((uint64_t) k_use * ple_b, "the speculative snapshots"));
                                f_.spec_snap_ple0_stride = ple_b;
                            }
                            f_.spec_snap_htp.resize(f_.htp.size(), nullptr);
                            for (size_t d = 0; d < f_.htp.size(); ++d) {
                                const int      dev  = f_.htp[d].dev;
                                const uint64_t b_ht = (uint64_t) k_use * htp_sl_.slot_bytes;
                                f_.spec_snap_htp[d] =
                                    static_cast<uint8_t *>(dev == 0 ? take(b_ht, "the speculative snapshots") : ep_take(dev, b_ht));
                            }
                            spec_cut_max_    = k_use + 1;
                            f_.spec_snap_max = spec_cut_max_;
                        } catch (const std::exception &) {
                            spec_cut_max_    = 0;
                            f_.spec_snap_max = 0;
                        }
                    }
                }
            } else {
                const bool     use_bf16 = snap_bf16_plan;
                const uint64_t snap_sb  = use_bf16 ? (sl_.slot_bytes >> 1) : sl_.slot_bytes;
                const uint64_t rsv_snap = use_bf16 ? (192ull << 20) : reserve;
                const int32_t  n_win    = win_cap_ >= 2 ? (win_cap_ - 1) : 0;
                const uint64_t win_b    = (uint64_t) n_win * sl_.slot_bytes;
                int32_t        k_use    = 0;
                if (!off && qsa_ok && sl_.last_h != q4_none) {
                    int32_t k_want =
                        tiers_->n_ram() > 0 ? std::min<int32_t>(use_bf16 ? 3 : 2, std::max<int32_t>(0, Tc_ - 1))
                                            : std::min<int32_t>(7, std::max<int32_t>(0, Tc_ - 1));
                    if (const char * sk = std::getenv("MAYA_Q4_SPEC_K")) {
                        const int v = std::atoi(sk);
                        if (v >= 1 && v <= 7) {
                            k_want = std::min<int32_t>(v, std::max<int32_t>(0, Tc_ - 1));
                        }
                    }
                    const int32_t k_in_win = snap_sb > 0 ? (int32_t) (win_b / snap_sb) : 0;
                    if (k_in_win >= k_want) {
                        k_use = k_want;
                    } else {
                        const uint64_t free0 = ops_->info(0).mem_free;
                        const uint64_t per_k = snap_sb + lh_b;
                        if (per_k > 0 && free0 > rsv_snap + win_b + per_k) {
                            const int32_t extra_k = (int32_t) ((free0 - rsv_snap - win_b) / per_k);
                            k_use                 = std::min<int32_t>(k_want, k_in_win + extra_k);
                        } else {
                            k_use = std::min<int32_t>(k_want, k_in_win);
                        }
                    }
                }
                const uint64_t b_snap = std::max<uint64_t>(win_b, (uint64_t) k_use * snap_sb);
                if (b_snap > 0) {
                    uint8_t * snap = static_cast<uint8_t *>(take(b_snap, "the verify window snapshots"));
                    ops_->fill(L_, snap, 0, (size_t) b_snap);
                    dev_kv_bytes[0] += b_snap;
                    if (n_win > 0) {
                        f_.win = snap;
                    }
                    if (k_use >= 1) {
                        try {
                            f_.spec_snap_last_h =
                                static_cast<float *>(take((uint64_t) k_use * lh_b, "the speculative snapshots"));
                            f_.spec_snap_main = snap;
                            spec_snap_bf16_   = use_bf16;
                            f_.spec_snap_bf16 = use_bf16;
                            spec_cut_max_     = k_use + 1;
                            f_.spec_snap_max  = spec_cut_max_;
                        } catch (const std::exception &) {
                            spec_cut_max_     = 0;
                            f_.spec_snap_max  = 0;
                            spec_snap_bf16_   = false;
                            f_.spec_snap_bf16 = false;
                        }
                    }
                }
            }
        }
        if (f_.fast != 0u) {  // the fast GEMV's quantised inputs: prec-2 rows of the widest input, max(T_cap, 8 k0) rows
            const uint64_t fs = fast_scratch_floats(hp, Tc_, k0);
            fb_->reserve_fast(0, fs);
            if (f_.sym_ok && ops_->n_devices() >= 2) {
                fb_->reserve_fast(1, fs);
            }
        }
        // Opportunistic device restore-point slots when VRAM has comfortable headroom after all model/KV/scratch
        // allocations (avoids 45+ ms pageable D2H rp_take on 24 GiB+ cards while leaving tight 16 GiB cards untouched).
        if (rpd_main_.empty() && f_.htp.empty() && sl_.slot_bytes > 0) {
            const uint64_t free0   = ops_->info(0).mem_free;
            const uint64_t rsv_rpd = 512ull << 20;
            if (free0 > rsv_rpd + 2u * sl_.slot_bytes) {
                const int n_extra = (int) std::min<uint64_t>(4u, (free0 - rsv_rpd) / sl_.slot_bytes);
                try {
                    for (int k = 0; k < n_extra; ++k) {
                        rpd_main_.push_back(take(sl_.slot_bytes, "the restore point slots"));
                        dev_kv_bytes[0] += sl_.slot_bytes;
                    }
                    rpd_owner_.assign(rpd_main_.size(), -1);
                } catch (const std::exception &) {
                    rpd_owner_.assign(rpd_main_.size(), -1);
                }
            }
        }
        ops_->sync(L_);
        return ms;
    }

    // Gives back everything a failed place() took: its device allocations, pinned buffers, expert tiers and plan.
    void unplace() {
        drop_graphs();
        release_steer();
        for (void * p : allocs_) {
            try {
                ops_->release(0, p, q4_mem::device);
            } catch (...) {
            }
        }
        allocs_.clear();
        for (const auto & dp : ep_allocs_) {
            try {
                ops_->release(dp.first, dp.second, q4_mem::device);
            } catch (...) {
            }
        }
        ep_allocs_.clear();
        for (void * p : {static_cast<void *>(pin_), static_cast<void *>(pin_top_), static_cast<void *>(pin_argmax_),
                         static_cast<void *>(pin_moe_counts_), static_cast<void *>(lane_h_cur_),
                         static_cast<void *>(lane_h_y_), static_cast<void *>(lane_h_out_),
                         static_cast<void *>(lane_h_idx_), static_cast<void *>(stage_h_gu_),
                         static_cast<void *>(stage_h_dn_), static_cast<void *>(stage_meta_h_),
                         static_cast<void *>(moe_pack_h_)}) {
            if (p != nullptr) {
                try {
                    ops_->release(0, p, q4_mem::host_pinned);
                } catch (...) {
                }
            }
        }
        pin_            = nullptr;
        pin_top_        = nullptr;
        pin_argmax_     = nullptr;
        pin_moe_counts_ = nullptr;
        lane_h_cur_     = nullptr;
        lane_h_y_       = nullptr;
        lane_h_out_     = nullptr;
        lane_h_idx_     = nullptr;
        stage_h_gu_     = nullptr;
        stage_h_dn_     = nullptr;
        stage_meta_h_   = nullptr;
        moe_pack_h_     = nullptr;
        lane_async_.reset();
        lane_pool_.reset();
        prefill_pool_.reset();
        alloc_bytes_ = 0;
        dev_alloc_bytes_.assign((size_t) ops_->n_devices(), 0);
        f_           = q4_fwd();
        f_.fast      = fast_mask_;
        f_.prefill   = prefill_opt_;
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
        kraw_slot_       = 0;
        kraw_host_       = false;
        kv_host_         = 0;
        kv_win_          = 0;
        rpd_main_.clear();
        rpd_htp_.clear();
        rpd_owner_.clear();
        draft_buf_       = nullptr;
        mtp_pool_save_   = nullptr;
        mtp_pool_bytes_  = 0;
        spec_cut_max_    = 0;
        spec_snap_bf16_  = false;
        cpu_lane_ready_  = false;
        fast_graphs_ok_  = false;
        fast_graphs_     = false;
        mtp_graphs_      = false;
        layer_graphs_ok_ = false;
        pages_ver_       = ~(uint64_t) 0;
        pages_.reset(new q4_kv_pages(n_s_ * max_pg_, kl_.page_cells, n_s_, max_pg_));
    }

    void * ep_take(int dev, uint64_t bytes) {
        void * p = ops_->alloc(dev, (size_t) std::max<uint64_t>(bytes, 16), q4_mem::device);
        ep_allocs_.emplace_back(dev, p);
        if (dev >= 0 && (size_t) dev < dev_alloc_bytes_.size()) {
            dev_alloc_bytes_[(size_t) dev] += bytes;
        }
        return p;
    }

    void * take(uint64_t bytes, const char * what = "the device buffers") {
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
        if (!dev_alloc_bytes_.empty()) {
            dev_alloc_bytes_[0] += bytes;
        }
        return p;
    }

    void drop_graphs() noexcept {
        clear_wg_cache();
        for (const auto & g : graphs_map_) {
            try {
                ops_->graph_free(g.second);
            } catch (...) {
            }
        }
        graphs_map_.clear();
        for (const auto & g : mtp_graphs_map_) {
            try {
                ops_->graph_free(g.second);
            } catch (...) {
            }
        }
        mtp_graphs_map_.clear();
    }

    // the device rows of the refusal direction, given back (the graphs that used them are dropped by the caller)
    void release_steer() noexcept {
        if (abl_dev_ != nullptr) {
            try {
                ops_->release(0, abl_dev_, q4_mem::device);
            } catch (...) {
            }
        }
        abl_dev_     = nullptr;
        f_.abl_dir   = nullptr;
        f_.ablate    = false;
        f_.abl_scale.clear();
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
        spec_cut_seq_ = -1;
        if (win_seq_ == s) {
            win_seq_ = -1;
        }
        seqs_[(size_t) s].cells.clear();
        pages_->truncate(s, 0);
        upload_pages(false);
        ops_->fill(L_, slot_ptr(s), 0, (size_t) sl_.slot_bytes);
        for (const q4_fwd_htp & X : f_.htp) {  // (tensor parallel by heads: every device's slot)
            ops_->fill(q4_launch{X.dev, q4_queue_compute}, X.state + (uint64_t) s * htp_sl_.slot_bytes, 0,
                       (size_t) htp_sl_.slot_bytes);
        }
        if (!taps_.empty()) {
            taps_[(size_t) s].clear();
        }
    }

    void upload_pages(bool force) {
        if (!force && pages_->version() == pages_ver_) {
            return;
        }
        // KV streaming: the pages that left the window move to RAM first (in the queue's order: after every write)
        for (const auto & mv : pages_->take_moves()) {
            ops_->copy(L_, page_addr(mv.second), page_addr(mv.first), (size_t) kl_.page_bytes);
            for (const q4_fwd_htp & X : f_.htp) {  // (tensor parallel by heads: the heads' pages move alike)
                ops_->copy(q4_launch{X.dev, q4_queue_compute}, htp_page_addr(X, mv.second), htp_page_addr(X, mv.first),
                           (size_t) htp_kl_.page_bytes);
            }
        }
        const std::vector<int32_t> & t = pages_->table();
        ops_->copy(L_, const_cast<int32_t *>(f_.page_tab), t.data(), t.size() * sizeof(int32_t));
        for (size_t k = 1; k < f_.htp.size(); ++k) {  // (tensor parallel by heads: the same pages on every device)
            ops_->copy(q4_launch{f_.htp[k].dev, q4_queue_compute}, const_cast<int32_t *>(f_.htp[k].page_tab), t.data(),
                       t.size() * sizeof(int32_t));
        }
        pages_ver_ = pages_->version();
    }

    void decode_mtp_rows(const int32_t * tokens, const float * embd, int64_t T, float * dst) {
        const int64_t E = (int64_t) m_.hp().n_embd;
        if (embd != nullptr) {
            std::memcpy(dst, embd, (size_t) (T * E) * sizeof(float));
            return;
        }
        const q4::gguf_tensor * te = m_.w().mtp_tok_embd != nullptr ? m_.w().mtp_tok_embd : m_.w().tok_embd;
        const uint64_t          rb = q4::row_bytes(te->type, E);
        if (step_pool_ != nullptr && T >= 32) {
            step_pool_->parallel_for(
                T,
                [&](int64_t b, int64_t e) {
                    for (int64_t i = b; i < e; ++i) {
                        q4::dequantize_row(te->type, te->data + (uint64_t) tokens[i] * rb, dst + i * E, E);
                    }
                },
                16);
        } else {
            for (int64_t i = 0; i < T; ++i) {
                q4::dequantize_row(te->type, te->data + (uint64_t) tokens[i] * rb, dst + i * E, E);
            }
        }
    }

    void upload_mtp_embd(const int32_t * tokens, const float * embd, int64_t T) {
        const int64_t E = (int64_t) m_.hp().n_embd;
        mtp_embd_h_.resize((size_t) (T * E));
        decode_mtp_rows(tokens, embd, T, mtp_embd_h_.data());
        ops_->copy(L_, f_.mtp_embd, mtp_embd_h_.data(), mtp_embd_h_.size() * sizeof(float));
    }

    const q4::model &                m_;
    q4::gpu_backend_options          opt_;
    std::unique_ptr<q4_dev_ops>      ops_;
    q4_dev_fb *                      fb_ = nullptr;
    q4_launch                        L_;
    int32_t                          Tc_ = 1, n_s_ = 1, max_pg_ = 1, out_cap_ = 1, win_cap_ = 0;
    int32_t                          win_seq_  = -1;
    int64_t                          win_len0_ = 0, win_len1_ = 0;
    uint32_t                         kv_type_ = q4::T_F16;
    bool                             mtp_     = false;
    bool                             has_sep_mtp_embd_ = false;
    std::vector<float>               mtp_embd_h_;
    bool                             win_rows_   = false;  // q4_step_win_rows on a verify window
    uint32_t                         fast_mask_  = 0;
    int32_t                          prefill_opt_ = -1;
    bool                             graphs_up_  = false;  // whole-step graphs for upstream GGUF paths
    std::map<uint64_t, int>          graphs_map_;          // step shape -> graph handle
    std::map<uint64_t, int>          mtp_graphs_map_;      // (slot, parity, flags) -> MTP graph handle
    float *                          abl_dev_    = nullptr; // the refusal direction's rows [n_layer][n_embd] (set_steer)
    uint8_t *                        draft_buf_  = nullptr;
    q4w_plan                         plan_;
    std::unique_ptr<q4_expert_tiers> tiers_;
    q4_state_layout                  sl_;
    q4_kv_layout                     kl_;
    std::unique_ptr<q4_kv_pages>     pages_;
    uint64_t                         pages_ver_ = ~(uint64_t) 0;
    std::unique_ptr<q4::thread_pool> step_pool_;
    std::unique_ptr<q4::thread_pool> lane_pool_;
    std::unique_ptr<q4::thread_pool> prefill_pool_;
    std::unique_ptr<q4_lane_async>   lane_async_;
    void refresh_description() {
        info_.description = desc_prefix_;
        if (f_.cpu_lane) {
            info_.description += ", hybrid CPU compute lane (" + std::to_string(lane_threads_) + " threads, T<=" +
                                 std::to_string(f_.cpu_lane_max_t) + ")";
        }
        info_.description += desc_suffix_;
    }

    int                              lane_threads_   = 1;
    bool                             cpu_lane_ready_ = false;
    std::string                      desc_prefix_, desc_suffix_;
    uint64_t                         cpu_lane_picks_ = 0;
    float *                          lane_h_cur_     = nullptr;
    float *                          lane_h_y_       = nullptr;
    float *                          lane_h_out_     = nullptr;
    int32_t *                        lane_h_idx_     = nullptr;
    const uint8_t **                 stage_h_gu_     = nullptr;
    const uint8_t **                 stage_h_dn_     = nullptr;
    uint8_t *                        stage_meta_h_   = nullptr;
    uint8_t *                        moe_pack_h_     = nullptr;
    bool                             compact_moe_    = false;
    int                              adapt_ev_       = -1;
    bool                             layer_graphs_ok_ = false;
    std::vector<lg_pre_entry>        lg_pre_cache_;
    std::vector<lg_tail_entry>       lg_tail_cache_;
    std::unique_ptr<q4_step_builder> builder_;
    std::vector<uint8_t>             rec_h_;
    q4_fwd                           f_;
    std::vector<void *>              allocs_;
    std::vector<std::pair<int, void *>> ep_allocs_;  // expert parallel: the further devices' buffers
    int32_t                          kv_win_  = 0;  // KV streaming: pages a sequence keeps in VRAM (0: no streaming)
    std::string                      tp_note_, tp_note_base_;
    int32_t                          htp_n_ = 1;     // tensor parallel by heads: the devices (1: not split)
    int                              tp_rows_ = 2;   // (q4w_options::tp_rows)
    q4_state_layout                  htp_sl_;        // and their local layouts
    q4_kv_layout                     htp_kl_;
    uint64_t                         htp_buf_ = 0, htp_gbuf_ = 0, htp_part_ = 0;  // floats an input of the attention / GDN buffers
    uint64_t                         kv_host_ = 0;  // and the pinned bytes of its pages in RAM
    uint64_t                         alloc_bytes_ = 0;
    std::vector<uint64_t>            dev_alloc_bytes_;
    uint64_t                         gpu_vram_picks_ = 0;
    std::vector<seq_t>               seqs_;
    std::map<int32_t, rp_t>          rps_;
    std::vector<void *>              rpd_main_;     // device restore point slots (rpd_take), [k]
    std::vector<std::vector<void *>> rpd_htp_;      // [head device][k]
    std::vector<int32_t>             rpd_owner_;    // [k]: the point it holds, -1: free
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
    bool                             kraw_host_ = false;
    q4::backend_info                 info_;
    q4::backend_counters             counters_;
    int64_t                          adapt_seen_ = 0;  // inputs since the hot cache's last adapt
    bool                             graphs_          = false;  // decode graphs (graph_step)
    bool                             fast_graphs_ok_  = false;  // whole-step CUDA graphs eligible when cpu_lane is off
    bool                             fast_graphs_     = false;  // whole-step CUDA graphs for trunk+MTP (kind=0)
    bool                             mtp_graphs_      = false;  // whole-step CUDA graphs for MTP draft (kind=1,2)
    int32_t *                        pin_moe_counts_  = nullptr;
    bool                             moe_counts_dirty_ = false;
    int64_t                          moe_counts_toks_  = 0;
    std::vector<wg_entry>            wg_cache_;
    uint64_t                         wg_scratch_gen_ = 0u;
    int32_t                          spec_cut_max_   = 0;
    bool                             spec_snap_bf16_ = false;
    int32_t                          spec_cut_seq_   = -1;
    int64_t                          spec_cut_len0_  = 0;
    int64_t                          spec_cut_len1_  = 0;
    uint8_t *                        mtp_pool_save_  = nullptr;
    uint64_t                         mtp_pool_bytes_ = 0u;
    q4a_top *                        pin_top_        = nullptr;
    q4a_argmax *                     pin_argmax_     = nullptr;
    std::vector<float>               draft_lg_;
    std::vector<float>               batch_lg_;
    uint8_t *                        pin_        = nullptr;  // q4_fwd::pin (released with the backend)
    void *                           steer_dev_[2] = {nullptr, nullptr};  // set_steer's direction rows
    std::vector<float>               steer_scale_[2];
    uint8_t *                        pin_rec_    = nullptr;  // pinned step record for async upload
    uint8_t *                        pin_rec2_   = nullptr;  // second pinned step record for 2nd chunk overlap
    float *                          pin_logits_ = nullptr;  // read_logits' pinned rows
    bool                             pin_logits_tried_ = false;
    q4_ple_params                    ple_pp_{};
    q4_ple_table                     ple_tab_{};
    int32_t                          pre_seq_    = -1;
    int64_t                          pre_len0_   = -1;
    int32_t                          pre_n_      = 0;
    int32_t                          pre_tok_[8] = {};
    int32_t                          pre_pos_[8] = {};
    std::vector<float>               pre_embd_;
    std::vector<float>               pre_ple_;
    std::atomic<bool>                ple_warm_stop_{ false };
    std::thread                      ple_warm_thr_;
};

}  // namespace

namespace q4 {

std::unique_ptr<backend> make_dev_backend(const model & m, const gpu_backend_options & opt,
                                          std::unique_ptr<q4_dev_ops> ops) {
    return std::unique_ptr<backend>(new dev_backend(m, opt, std::move(ops)));
}

}  // namespace q4
