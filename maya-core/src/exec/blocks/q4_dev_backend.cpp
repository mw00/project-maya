// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4_dev_backend.cpp - the q4::backend contract (q4_backend.h) over any q4_dev_ops (docs/maya-core/GPU_DESIGN.md 3.9,
// 6.1-6.4): sequences as state slots and KV pages, appends cut into steps (q4_step_builder, then the schedule of
// q4_dev_forward.cpp), logits rows read back, restore points, taps. make_dev_backend runs it over the q4_dev_ops it is
// given: the CUDA/HIP one (gpu/q4g_backend.cu: make_gpu_backend), SYCL (sycl/q4s_backend.cpp), or the CPU emulation in
// tests.
//
// Multi-GPU layer split (design 6.1): when ops_->n_devices() > 1, contiguous trunk layer ranges are placed across
// devices 0 .. N-1 (by --layer-split manual counts / boundaries, opt.split proportions, or auto proportional to usable
// VRAM after scratch, output head and MTP). Device 0 embeds tokens or embedding rows (pictures: embd_input = true, with
// 4-int M-RoPE positions for embedding rows and optional 1-int positions for tokens); each device runs its own layers
// with its own KV pages, GDN/PLE/QSA state, scratch and captured decode graphs; the residual stream [T][D] FP32 crosses
// device boundaries via q4_dev_ops::copy_peer (P2P DMA where supported, else staged); the last device holds the output
// head and MTP block. Multi-chunk prompts pipeline micro-batches across all devices simultaneously with double/N-buffered
// step records and receive buffers. Single-GPU (n_devices() == 1) keeps the exact same memory layout, single-graph
// decode path and bit-for-bit behaviour.
//
// STATE AS BYTES (state_io): the reference's record, byte for byte (docs/maya-core/STATE.md sections 1 to 3), gathered
// from and scattered back to whichever device owns each layer, so state files are portable across 1..N GPUs and CPU.
//
// STEERING: the refusal direction (--ablate; q4_backend.h steer_kind::ablation) on every device holding trunk layers.

#include "src/exec/program.h"
#include "src/exec/runtime_policy.h"
#include "gpu/q4a_attn.h"
#include "gpu/q4a_head.h"
#include "q4_ablate_capture.h"
#include "q4_cal.h"
#include "q4_fitq_scratch.h"
#include "q4_dev_forward.h"
#include "q4_dev_hcfast.h"
#include "q4_fitq.h"
#include "q4_dev_lane_fitq.h"
#include "q4_dev_pipeline.h"
#include "q4_dev_tiers.h"
#include "q4_dev_windows.h"
#include "q4_model.h"
#include "q4_kv_state.h"
#include "q4_mixed_history.h"
#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace {

using q4::error;

std::string fmt_mib(uint64_t b) {
    return std::to_string((b + (1u << 19)) >> 20) + " MiB";
}

bool is_out_of_memory(const std::exception & e) {
    const std::string w = e.what();
    return w.find("out of memory") != std::string::npos || w.find("OutOfMemory") != std::string::npos;
}

constexpr uint64_t k_retry_step = 256ull << 20;

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}

uint64_t sub0(uint64_t a, uint64_t b) {
    return a > b ? a - b : 0;
}

double dev_bw_score(const q4_dev_info & di) {
    return di.measured_bw_gbps > 0.0
               ? di.measured_bw_gbps
               : (di.caps.mem_bw_gbps > 0 ? static_cast<double>(di.caps.mem_bw_gbps) : 0.0);
}

double dev_speed_score(const q4_dev_info & di) {
    const double bw  = dev_bw_score(di) > 0.0 ? dev_bw_score(di) : 100.0;
    const double cu  = static_cast<double>(std::max(1, di.caps.hw_n_cu > 0 ? di.caps.hw_n_cu : di.n_cu));
    const double clk = di.clock_khz > 0 ? static_cast<double>(di.clock_khz) : 2000000.0;
    return bw * std::pow(cu * clk, 0.25);
}

// Resolve manual --layer-split integers into exact per-device counts summing to n_layer.
// Accepts either:
//   - N non-negative counts summing to n_layer (e.g. 20,20 for 2 GPUs on 40 layers), or
//   - N - 1 strictly increasing boundary layers 0 < b[0] < ... < n_layer (first layer of each later GPU,
//     e.g. 20 for 2 GPUs or 14,27 for 3 GPUs, matching serve/server.py's convention).
std::vector<int> resolve_layer_counts(const std::vector<int> & vals, int n_dev, uint32_t n_layer) {
    if (vals.empty()) {
        return {};
    }
    if ((int) vals.size() == n_dev) {
        uint64_t sum = 0;
        for (int d = 0; d < n_dev; ++d) {
            if (vals[(size_t) d] < 0) {
                throw error("--layer-split: negative layer count for device " + std::to_string(d));
            }
            sum += (uint64_t) vals[(size_t) d];
        }
        if (sum != n_layer) {
            throw error("--layer-split: layer counts sum to " + std::to_string(sum) + ", the model has " +
                        std::to_string(n_layer) + " layers");
        }
        return vals;
    }
    if (n_dev > 1 && (int) vals.size() == n_dev - 1) {
        std::vector<int> counts((size_t) n_dev, 0);
        int              prev = 0;
        for (int d = 0; d < n_dev - 1; ++d) {
            const int b = vals[(size_t) d];
            if (b <= prev || (uint32_t) b >= n_layer) {
                throw error("--layer-split: split boundary " + std::to_string(b) +
                            " must ascend strictly between 1 and " + std::to_string(n_layer - 1));
            }
            counts[(size_t) d] = b - prev;
            prev               = b;
        }
        counts[(size_t) (n_dev - 1)] = (int) n_layer - prev;
        return counts;
    }
    throw error("--layer-split: expected " + std::to_string(n_dev) + " layer counts summing to " +
                std::to_string(n_layer) +
                (n_dev > 1 ? " (or " + std::to_string(n_dev - 1) + " split boundaries)" : "") + ", got " +
                std::to_string(vals.size()) + " value(s)");
}

// ---- the state records (docs/maya-core/STATE.md): the reference's little-endian bytes ------------------------------

constexpr uint32_t k_state_magic   = 0x53523451u;  // "Q4RS", a whole sequence state
constexpr uint32_t k_state_version = 1;
constexpr uint32_t k_fixed_magic   = 0x46523451u;  // "Q4RF", a restore point
constexpr uint32_t k_fixed_version = 1;

struct st_writer {
    std::vector<uint8_t> & out;
    void bytes(const void * p, size_t k) {
        if (k == 0) {
            return;
        }
        const uint8_t * b = static_cast<const uint8_t *>(p);
        out.insert(out.end(), b, b + k);
    }
    void u32(uint32_t v) { bytes(&v, 4); }
    void u64(uint64_t v) { bytes(&v, 8); }
};

struct st_reader {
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

struct st_view {
    const uint8_t * tails = nullptr;
    int64_t         n     = 0;
    const uint8_t * cells = nullptr;
    struct mem {
        std::vector<const uint8_t *> k, v, kraw, kpool;
    };
    mem                                                      trunk, mtp;
    std::vector<std::pair<const uint8_t *, const uint8_t *>> gdn;
    const uint8_t *                                          ple  = nullptr;
    const uint8_t *                                          last = nullptr;
};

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

uint64_t fitq_scratch_floats(const q4::hparams & hp, int64_t tc, int64_t k0, const q4_gpu_caps * caps) {
    const int64_t hc_d    = (int64_t) hp.hc_dim();
    const int64_t max_k   = std::max<int64_t>(std::max<int64_t>(fast_n_in(hp), (int64_t) hp.n_embd), hc_d);
    int64_t       max_nff = hp.n_ff_shexp;
    for (uint32_t f : hp.n_ff_exp) {
        max_nff = std::max<int64_t>(max_nff, (int64_t) f);
    }
    const int64_t max_n = std::max<int64_t>(
        std::max<int64_t>(max_k, 2 * max_nff),
        std::max<int64_t>(hc_d, (int64_t) hp.gdn_conv_dim() + (int64_t) hp.gdn_value_dim()));
    return q4_fitq_reserve_floats(max_k, max_n, (int64_t) hp.n_embd, max_nff, (int64_t) hp.n_vocab, tc, k0, caps);
}

bool gpu_weight_type_supported(uint32_t t) {
    if (t == q4::T_FITQ || t == q4::T_I8G128) {
        return true;
    }
    switch (t) {
#define Q4_CASE_SUP(T) \
    case q4::T_##T:    \
        return true;
        Q4_WTYPES(Q4_CASE_SUP)
#undef Q4_CASE_SUP
        default:
            return false;
    }
}

void validate_gpu_weights(const q4w_views & dv) {
    auto is_pow2 = [](int32_t v) { return v >= 1 && (v & (v - 1)) == 0; };
    auto check   = [&](const q4_wdesc & w, const std::string & name) {
        if (w.data == nullptr && w.experts == nullptr) {
            return;
        }
        if (!gpu_weight_type_supported(w.type)) {
            throw error("GPU backend: unsupported weight type " + std::string(q4::type_name(w.type)) + " (" +
                        std::to_string(w.type) + ") for tensor \"" + name + "\" (refused at load)");
        }
        if (w.type == q4::T_FITQ) {
            if (w.fitq == nullptr) {
                throw error("GPU backend: FITQ tensor \"" + name + "\" is missing device slice metadata");
            }
            const int32_t ri = w.fitq_rot_in > 0 ? w.fitq_rot_in : 1;
            const int32_t ro = w.fitq_rot_out > 0 ? w.fitq_rot_out : 1;
            if (!is_pow2(ri) || w.n_in <= 0 || (w.n_in % ri) != 0) {
                throw error("GPU backend: FITQ tensor \"" + name + "\" has unsupported rot_in=" + std::to_string(ri) +
                            " for n_in=" + std::to_string(w.n_in));
            }
            if (!is_pow2(ro) || ro > 128 || w.n_out <= 0 || (w.n_out % ro) != 0) {
                throw error("GPU backend: FITQ tensor \"" + name + "\" has unsupported rot_out=" +
                            std::to_string(ro) + " for n_out=" + std::to_string(w.n_out));
            }
        }
    };
    check(dv.output, "output.weight");
    check(dv.mtp_output, "mtp.output.weight");
    check(dv.head_down, "head.hc_down");
    check(dv.head_up, "head.hc_up");
    for (size_t il = 0; il < dv.layers.size(); ++il) {
        const q4w_layer & L = dv.layers[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        check(L.hc_attn_up, p + "hc_attn_up");
        check(L.hc_attn_di, p + "hc_attn_di");
        check(L.hc_attn_down, p + "hc_attn_down");
        check(L.hc_attn_inj, p + "hc_attn_inj");
        check(L.hc_ffn_up, p + "hc_ffn_up");
        check(L.hc_ffn_di, p + "hc_ffn_di");
        check(L.hc_ffn_down, p + "hc_ffn_down");
        check(L.hc_ffn_inj, p + "hc_ffn_inj");
        check(L.wq, p + "attn_q");
        check(L.wk, p + "attn_k");
        check(L.wv, p + "attn_v");
        check(L.wo, p + "attn_output");
        check(L.idx_q, p + "idx_q");
        check(L.idx_k, p + "idx_k");
        check(L.qkvz, p + "ssm_in");
        check(L.qkv, p + "ssm_qkv");
        check(L.z, p + "ssm_z");
        check(L.ba, p + "ssm_ba");
        check(L.beta, p + "ssm_beta");
        check(L.alpha, p + "ssm_alpha");
        check(L.ssm_out, p + "ssm_out");
        check(L.ple_key, p + "ple_key");
        check(L.ple_value, p + "ple_value");
        check(L.gate_inp, p + "ffn_gate_inp");
        check(L.gate_up_exps, p + "ffn_gate_up_exps");
        check(L.gate_exps, p + "ffn_gate_exps");
        check(L.up_exps, p + "ffn_up_exps");
        check(L.down_exps, p + "ffn_down_exps");
        check(L.shexp_gate_inp, p + "ffn_gate_inp_shexp");
        check(L.gate_sh, p + "ffn_gate_shexp");
        check(L.up_sh, p + "ffn_up_shexp");
        check(L.down_sh, p + "ffn_down_shexp");
        check(L.eh_proj, p + "mtp_eh_proj");
        check(L.eh_proj_embd, p + "mtp_eh_proj_embd");
        check(L.eh_proj_hidden, p + "mtp_eh_proj_hidden");
        check(L.head_down, p + "mtp_head_down");
        check(L.head_up, p + "mtp_head_up");
    }
}

class dev_backend final : public q4::backend {
  public:
    dev_backend(const q4::model & m, const q4::gpu_backend_options & opt, std::unique_ptr<q4_dev_ops> ops) :
        m_(m), opt_(opt), ops_(std::move(ops)) {
        const q4::hparams & hp = m.hp();
        if (!ops_ || ops_->n_devices() < 1) {
            throw error("GPU backend: no device");
        }
        if (opt.kv_override) {
            const auto & cfg = *opt.kv_override;
            kv_type_ = q4_plan_kv(hp, 0, 0, false, cfg, opt.n_ctx, 1).kv_type;
            opt_.kv_type = q4::kv_name(cfg.k);
            if (cfg.k != cfg.v) {
                opt_.kv_type += "/" + q4::kv_name(cfg.v);
            }
        } else if (opt.kv_type == "f32") {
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

        n_dev_       = ops_->n_devices();
        head_dev_    = n_dev_ - 1;
        lm_head_dev_ = head_dev_;
        parts_.resize((size_t) n_dev_);
        std::vector<q4_dev_info> dis((size_t) n_dev_);
        for (int d = 0; d < n_dev_; ++d) {
            dis[(size_t) d]       = ops_->info(d);
            if (opt.kv_resident && (dis[(size_t) d].backend != "cuda" || kv_type_ != q4::T_Q8_0)) {
                throw error("GPU backend: KV streaming requires CUDA and quantized KV");
            }
            if (opt.kv_override && (hp.head_dim != 256 ||
                (dis[(size_t) d].backend != "cuda" && dis[(size_t) d].backend != "hip"))) {
                throw error("GPU backend: extended KV requires CUDA or HIP with 256-wide heads");
            }
            parts_[(size_t) d].dev = d;
            parts_[(size_t) d].di  = dis[(size_t) d];
            parts_[(size_t) d].L   = q4_launch{d, q4_queue_compute};
        }
        const q4_dev_info & di0 = dis[0];

        // fast GEMV mask and batched prompt setting
        uint32_t fast = q4_fast_default;
        if (const char * e = std::getenv("MAYA_Q4_GPU_FAST")) {
            fast = (uint32_t) std::strtoul(e, nullptr, 0);
        }
        fast_mask_ = opt.repeatable || (ops_->table() && !ops_->table()->reserve_fast) ? 0u : fast;
        prefill_   = opt.prefill;
        if (const char * e = std::getenv("MAYA_Q4_GPU_PREFILL")) {
            prefill_ = std::atoi(e);
        }
        // graphs: enabled per device when that device supports them. On HIP RDNA, enable by default on discrete
        // RDNA 3+ cards (gfx11+ and not integrated), keeping RDNA 1/2 (gfx10*) and integrated APUs off unless
        // overridden by MAYA_Q4_GPU_GRAPHS. Keeping this per-device lets heterogeneous HIP splits (e.g. integrated
        // APU + discrete RDNA 3) use HIP graphs on the discrete card without forcing them onto the APU.
        auto hip_graphs_default = [this](const q4_dev_info & di) -> bool {
            if (di.backend != "hip" || di.arch.rfind("gfx1", 0) != 0) {
                return true;
            }
#if defined(_WIN32)
            // Windows WDDM AMD HIP (amdhip64_7.dll): hipGraphLaunch exhibits command-buffer replay
            // races across multi-GPU fences, host-RAM expert swap-in, and gfx1151 temp > 0 sampling
            // (#2470); keep graphs off by default on Windows HIP unless overridden via MAYA_Q4_GPU_GRAPHS=1.
            if (n_dev_ >= 1) {
                return false;
            }
#endif
            if (di.integrated) {
                return n_dev_ == 1 && di.arch.compare(0, 7, "gfx1151") == 0;
            }
            return di.arch.size() >= 5 && di.arch.rfind("gfx10", 0) != 0 &&
                   di.arch[4] >= '1' && di.arch[4] <= '9';
        };
        const char * graphs_env = std::getenv("MAYA_Q4_GPU_GRAPHS");
        for (int d = 0; d < n_dev_; ++d) {
            const q4_dev_info & di = dis[(size_t) d];
            // DMA destinations depend on live slot page assignments and the append's absolute offset.
            if (opt.kv_resident && opt.kv_host_dma) {
                parts_[(size_t) d].graphs = false;
            } else if (graphs_env != nullptr) {
                parts_[(size_t) d].graphs = di.graphs && std::atoi(graphs_env) != 0;
            } else {
                parts_[(size_t) d].graphs = di.graphs && hip_graphs_default(di);
            }
        }

        const q4_mem_knobs        knobs = q4_mem_knobs_env();
        const q4::os::memory_info mi    = q4::os::query_memory();
        uint64_t                  min_avail = UINT64_MAX;
        for (int d = 0; d < n_dev_; ++d) {
            min_avail = std::min(min_avail, q4_dev_usable(dis[(size_t) d], opt.vram_reserve, mi, knobs.cap_for(d)));
        }
        Tc_ = (int32_t) std::min<uint32_t>(opt.n_ubatch, 4096);
        if ((di0.backend == "cuda" || di0.backend == "hip") && opt.n_ubatch == 512) {
            if (n_dev_ > 1 && !m_.file().is_fitq() && min_avail >= (24ULL << 30)) {
                Tc_ = 4096;
            } else if (min_avail >= (16ULL << 30)) {
                Tc_ = 2048;
            }
        } else if (di0.backend == "sycl" && opt.n_ubatch == 512) {
            if (min_avail >= (10ULL << 30)) {
                Tc_ = 2048;
            }
        }
        if (const char * e = std::getenv("MAYA_Q4_GPU_UBATCH")) {
            const int u = std::atoi(e);
            if (u >= 1 && u <= 4096) {
                Tc_ = u;
            }
        }
        // A FITQ model whose experts are placed by use and whose idle scratch is lent to them takes its chunk from
        // the sizes instead (chunk_from_sizes); a chunk asked for (--prefill-chunk, MAYA_Q4_GPU_UBATCH) stands.
        lend_on_ = expert_lend_wanted();
        if (const char * e = std::getenv("MAYA_Q4_GPU_EXPERT_LEND_CHECK")) {
            lend_check_ = lend_on_ && std::atoi(e) != 0;
        }
        chunk_note_.clear();
        if (lend_on_ && m_.file().is_fitq() && opt.n_ubatch == 512 && std::getenv("MAYA_Q4_GPU_UBATCH") == nullptr) {
            // The chunk length is part of how a prompt is computed (a chunk's rows see each other before the cache
            // does), so a PC keeps its pick: the store's record for this model, backend, engine, devices and
            // settings is used as long as that chunk still fits, whatever else holds VRAM at this start. Without a
            // calibration file the pick is made at every start (the start line names it).
            std::string gpu_key;
            for (const q4_dev_info & di : dis) {
                gpu_key += (gpu_key.empty() ? "" : "+") + di.name;
            }
            const std::string key = opt.cal_model + "#chunk" + "c" + std::to_string(opt.n_ctx) + "s" +
                                    std::to_string(opt.n_seq_max) + (opt.mtp ? "m" : "") + "u" + std::to_string(opt.n_ubatch);
            const bool        keyed = !opt.cal_file.empty() && !opt.cal_model.empty();
            int64_t           kept  = 0;
            if (keyed && !opt.cal_remeasure) {
                q4::cal_record rec;
                std::string    warn;
                if (!q4::cal_get(opt.cal_file, "prompt_chunk", key, di0.backend, opt.cal_engine, rec, &warn, gpu_key) ||
                    !rec.integer("chunk", kept)) {
                    kept = 0;
                }
            }
            Tc_ = chunk_from_sizes(dis, mi, knobs, opt, chunk_note_, (int32_t) std::min<int64_t>(kept, 4096));
            if (keyed && Tc_ != kept) {
                q4::cal_record rec;
                rec.kind = "prompt_chunk";
                rec.set("model", key);
                rec.set("backend", di0.backend);
                rec.set("engine", opt.cal_engine);
                rec.set("chunk", std::to_string(Tc_));
                std::string warn;
                q4::cal_put(opt.cal_file, rec, &warn, gpu_key);
            }
        }
        n_s_     = opt.n_seq_max;
        win_cap_ = opt.verify_window;
        if (const char * e = std::getenv("MAYA_Q4_GPU_WINDOW")) {
            win_cap_ = std::atoi(e);
        } else if (n_dev_ == 1 && dis[0].backend == "cuda" && dis[0].cc >= 60 && dis[0].cc < 70 &&
                   dis[0].mem_total <= (9ull << 30) && win_cap_ > 4) {
            win_cap_ = 4;  // 8 GB Pascal: saves ~260 MiB of verify snapshots for +130 VRAM experts
        }
        win_cap_ = std::min<int32_t>(win_cap_, std::min<int32_t>(16, Tc_));
        // the verify step's top-k lists in place of whole logits rows (MAYA_Q4_GPU_VERIFY_TOP=0 or off: the rows)
        if (const char * e = std::getenv("MAYA_Q4_GPU_VERIFY_TOP")) {
            const std::string v(e);
            top_on_ = !(v == "0" || v == "off");
        }
        if (win_cap_ < 2) {
            win_cap_ = 0;
        }

        windows_.reset(win_cap_, opt.per_slot_verify ? n_s_ : 1);

        // Pipeline depth and hop buffer capacity for multi-GPU prompt pipelining.
        pipe_slots_ = n_dev_ > 1 ? std::min(n_dev_ + 1, 4) : 1;
        pipe_mb_env_ = -1;
        if (const char * e = std::getenv("MAYA_Q4_GPU_PIPE_MB")) {
            pipe_mb_env_ = std::atoi(e);
        }
        hop_cap_ = 0;
        if (n_dev_ > 1) {
            int32_t hcap = std::min<int32_t>(Tc_, (!m_.file().is_fitq() && min_avail >= (24ULL << 30)) ? 4096 : 2048);
            if (pipe_mb_env_ > 0) {
                hcap = std::min<int32_t>(Tc_, pipe_mb_env_);
            }
            hop_cap_ = std::max<int32_t>(hcap, 1);
        }

        // the MTP block (6.4): built-in or from a separate MTP file (its own embedding stays on the host; its output
        // matrix is placed on the head device when it differs from the trunk's).
        mtp_ = opt.mtp;
        if (mtp_ && !m.has_mtp()) {
            throw error("GPU backend: MTP was requested, but " + m.mtp_note());
        }

        // Model-global layer lists for state_io.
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

        // Validate manual layer split up front if given.
        if (!opt.layer_counts.empty()) {
            manual_counts_ = resolve_layer_counts(opt.layer_counts, n_dev_, hp.n_layer);
        }

        // KV page cell size is model-global across all devices.
        const q4_kv_layout kl_ref = plan_kv(0, (int32_t) hp.n_layer, mtp_);
        page_cells_               = kl_ref.page_cells;
        max_pg_                   = (int32_t) ((opt.n_ctx + page_cells_ - 1) / page_cells_);
        pages_.reset(new q4_kv_pages(n_s_ * max_pg_, page_cells_, n_s_, max_pg_));

        const int step_threads = std::min(std::max(1, q4::physical_core_count()), 16);
        if (step_threads > 1) {
            step_pool_.reset(new q4::thread_pool(step_threads, q4::numa::mode::off));
        }

        q4_step_options so;
        so.tok_rows     = true;
        so.mtp_tok_rows = mtp_ && m.w().mtp_tok_embd != nullptr && !q4w_same_matrix(m.w().mtp_tok_embd, m.w().tok_embd);
        so.tok_raw_ok   = di0.backend != "emu" && m.w().tok_embd != nullptr &&
                          q4::row_bytes(m.w().tok_embd->type, (int64_t) hp.n_embd) < (uint64_t) hp.n_embd * 4u &&
                          (!mtp_ || so.mtp_tok_rows) && q4_dev_embed_raw_supported(*ops_, m.w().tok_embd->type);
        so.zero_tail    = false;
        so.pool         = step_pool_.get();
        so.n_slots      = n_s_;
        // the PLE row cache (MAYA_Q4_PLE_CACHE_MB, or gpu_backend_options::ple_cache_mb): default min(512, RAM/16)
        // MiB; a budget of at least the table's bytes holds the whole table, read in the background at start
        int64_t ple_mb = opt.ple_cache_mb;
        if (const char * e = std::getenv("MAYA_Q4_PLE_CACHE_MB")) {
            const std::string v(e);
            if (v == "off" || v == "0") {
                ple_mb = 0;
            } else if (v == "auto" || v.empty()) {
                ple_mb = -1;
            } else {
                ple_mb = std::atoll(e);
            }
        }
        if (m.hp().has_ple() && ple_mb != 0) {
            const q4_ple_table t   = q4_ple_table_of(m);
            const uint64_t     byt = ple_mb > 0 ? ((uint64_t) ple_mb << 20)
                                                : (ple_mb < 0 ? q4_ple_cache::default_budget() : 0ull);
            const uint64_t     cap = q4_ple_cache::rows_for_budget(t, byt);
            if (cap > 0) {
                std::fprintf(stderr, "maya-qwen4moe: PLE row cache: %llu of %llu rows (%llu bytes each), %s\n",
                             (unsigned long long) cap, (unsigned long long) t.n_rows,
                             (unsigned long long) t.row_bytes,
                             cap >= t.n_rows ? "the whole table, read in the background" : "that many rows by size");
                ple_cache_.reset(new q4_ple_cache(t, cap, true));
            }
        }
        builder_.reset(new q4_step_builder(m, Tc_, false, so, ple_cache_.get()));
        const q4_step_layout & lay = builder_->layout();
        out_cap_                   = std::min<int32_t>(64, Tc_);

        // Host step record buffers (one per pipeline slot; pinned when supported).
        rec_pin_.assign((size_t) pipe_slots_, nullptr);
        rec_h_.resize((size_t) pipe_slots_);
        for (int s = 0; s < pipe_slots_; ++s) {
            if (di0.backend != "emu") {
                try {
                    rec_pin_[(size_t) s] =
                        static_cast<uint8_t *>(ops_->alloc(0, (size_t) lay.bytes + 16, q4_mem::host_pinned));
                    std::memset(rec_pin_[(size_t) s], 0, (size_t) lay.bytes + 16);
                } catch (...) {
                    rec_pin_[(size_t) s] = nullptr;
                }
            }
            if (rec_pin_[(size_t) s] == nullptr) {
                rec_h_[(size_t) s].assign(lay.bytes + 16, 0);
            }
        }

        struct undo {
            dev_backend * b;
            bool          armed;
            ~undo() {
                if (armed) {
                    b->free_all();
                }
            }
        } guard{this, true};

        std::vector<std::string> notes;
        std::string              refused;
        int                      retries     = 0;
        uint64_t                 retry_extra = 0;
        std::string              retry_first;
        for (const uint64_t extra : {uint64_t{0}, k_retry_step, 3 * k_retry_step, 7 * k_retry_step}) {
            try {
                notes       = place(lay, dis, extra);
                retry_extra = extra;
                refused.clear();
                break;
            } catch (const std::exception & e) {
                if (!is_out_of_memory(e)) {
                    throw;
                }
                if (retry_first.empty()) {
                    retry_first = e.what();
                }
                ++retries;
                refused = e.what();
                unplace();
            }
        }
        if (!refused.empty()) {
            throw error("GPU backend: " + di0.name + " has no room for this start after planning again with more of " +
                        "it left free: " + refused);
        }
        if (retries > 0) {
            notes.push_back("placement retried " + std::to_string(retries) + "x (+" + fmt_mib(retry_extra) +
                            " reserve) after OOM: " + retry_first);
        }
        guard.armed = false;

        seqs_.resize((size_t) n_s_);
        if (m_.file().is_fitq()) {
            for (int d = 0; d < n_dev_; ++d) {
                const q4_dev_info di_cur                   = ops_->info(d);
                parts_[(size_t) d].di.caps.fitq_imma_state   = di_cur.caps.fitq_imma_state;
                parts_[(size_t) d].di.caps.i8g128_imma_state = di_cur.caps.i8g128_imma_state;
                parts_[(size_t) d].di.caps.sm75_tc_state     = di_cur.caps.sm75_tc_state;
            }
        }
        info_.name = di0.backend;
        if (n_dev_ == 2 && parts_[1].di.backend != di0.backend) {
            info_.name += "+" + parts_[1].di.backend;
        }
        auto fmt_caps = [&](const q4_dev_info & di) {
            std::string s = di.arch;
            const char * unit = di.backend == "cuda" ? "SMs" : di.backend == "sycl" ? "Xe" : "CUs";
            if (di.caps.n_cu > 0) {
                s += ", ";
                if (di.caps.n_cu_overridden()) {
                    s += std::to_string(di.caps.hw_n_cu) + "->" + std::to_string(di.caps.n_cu) + " " + unit;
                } else {
                    s += std::to_string(di.caps.n_cu) + " " + unit;
                }
                if (di.caps.hw_n_wgp > 0) {
                    s += " (" + std::to_string(di.caps.hw_n_wgp) + " WGPs)";
                } else if (di.caps.hw_n_sub_units > di.caps.hw_n_cu && di.caps.hw_n_cu > 0) {
                    const int    per = di.caps.hw_n_sub_units / di.caps.hw_n_cu;
                    const char * sub = per >= 16 ? "EUs" : "XVEs";
                    s += " (" + std::to_string(di.caps.hw_n_sub_units) + " " + sub + ")";
                }
            }
            if (di.l2_bytes >= (1ull << 20)) {
                s += ", L2 " + std::to_string(di.l2_bytes >> 20) + " MiB";
            } else if (di.l2_bytes >= 1024ull) {
                s += ", L2 " + std::to_string(di.l2_bytes >> 10) + " KiB";
            }
            if (di.caps.llc_bytes > di.l2_bytes) {
                if (di.caps.llc_bytes >= (1ull << 20)) {
                    s += ", LLC " + std::to_string(di.caps.llc_bytes >> 20) + " MiB";
                } else if (di.caps.llc_bytes >= 1024ull) {
                    s += ", LLC " + std::to_string(di.caps.llc_bytes >> 10) + " KiB";
                }
            }
            if (di.smem_optin >= 1024ull) {
                s += ", smem " + std::to_string(di.smem_optin >> 10) + " KiB";
            }
            s += opt.repeatable ? ", repeatable" : (fast_mask_ != 0 ? ", fast on" : ", fast off");
            s += std::string(", scale ") + q4_gpu_scale_mode_name(di.caps.scale_mode);
            if (di.caps.scale_mode == q4_gpu_scale_mode::auto_mode) {
                s += di.caps.scale_enabled ? ":on" : ":off";
            }
            if (m_.file().is_fitq() && di.caps.fitq_imma_state != 0) {
                const char * im = di.caps.fitq_imma_state == 2 ? "on"
                                  : di.caps.fitq_imma_state == 3 ? "off"
                                  : di.caps.fitq_imma_state == 4 ? "force_unchecked"
                                                                 : "fallback";
                s += std::string(", fitq-imma:") + im;
            }
            if (m_.file().is_fitq() && di.caps.i8g128_imma_state != 0) {
                const char * im = di.caps.i8g128_imma_state == 2 ? "on"
                                  : di.caps.i8g128_imma_state == 3 ? "off"
                                  : di.caps.i8g128_imma_state == 4 ? "force_unchecked"
                                                                   : "fallback";
                s += std::string(", dense8-imma:") + im;
            }
            if (m_.file().is_fitq() && di.caps.sm75_tc_state != 0) {
                const char * im = di.caps.sm75_tc_state == 2 ? "on"
                                  : di.caps.sm75_tc_state == 3 ? "off"
                                  : di.caps.sm75_tc_state == 4 ? "force_unchecked"
                                                               : "fallback";
                s += std::string(", hmma1688:") + im;
            }
            return s;
        };
        if (n_dev_ == 1) {
            info_.description = di0.name + " (" + fmt_caps(parts_[0].di) + "), " + opt_.kv_type + " KV, weights " +
                                fmt_mib(plan_.dev_bytes.empty() ? 0 : plan_.dev_bytes[0]) + " in VRAM, step 1 kernels";
        } else {
            info_.description = std::to_string(n_dev_) + " GPUs: ";
            for (int d = 0; d < n_dev_; ++d) {
                const dev_part & p = parts_[(size_t) d];
                if (d > 0) {
                    info_.description += ", ";
                }
                info_.description += "[" + std::to_string(d) + "] " + p.di.name + " (" + fmt_caps(p.di) + ") ";
                if (p.il0 < p.il1) {
                    info_.description += "L" + std::to_string(p.il0) + "-" + std::to_string(p.il1 - 1);
                } else {
                    info_.description += "no-trunk";
                }
                if (p.has_head) {
                    info_.description += p.has_mtp ? "+head+MTP" : "+head";
                }
                info_.description +=
                    " (" + fmt_mib((size_t) d < plan_.dev_bytes.size() ? plan_.dev_bytes[(size_t) d] : 0) + ")";
            }
            info_.description += ", " + opt_.kv_type + " KV";
            if (sharded_head_) {
                info_.description += ", head_tp=" + std::to_string(n_dev_) + "(";
                for (int d = 0; d < n_dev_; ++d) {
                    if (d > 0) info_.description += "+";
                    info_.description += "gpu" + std::to_string(d) + ":" + std::to_string(parts_[(size_t) d].head_nr);
                }
                info_.description += ")";
            } else if (relocated_head_) {
                info_.description += ", lm_head=gpu" + std::to_string(lm_head_dev_) + "(faster)";
            }
        }
        uint64_t n_tier[3] = {0, 0, 0};
        for (uint32_t il = 0; il < hp.n_layer && il < plan_.host.layers.size(); ++il) {
            for (q4w_tier t : plan_.host.layers[il].expert_tier) {
                ++n_tier[(int) t];
            }
        }
        if (tiers_->n_ram() + tiers_->n_file() > 0) {
            info_.description += ", routed experts " + std::to_string(tiers_->n_vram()) + " in VRAM, " +
                                 std::to_string(tiers_->n_ram()) + " in RAM (" + fmt_mib(tiers_->ram_bytes()) +
                                 (tiers_->has_unpinned()
                                      ? ", unpinned; ring " + fmt_mib(tiers_->ring_bytes()) +
                                            (tiers_->ring_in_vram() ? " in VRAM)" : " pinned)")
                                      : ")");
            if (tiers_->n_file() > 0) {
                info_.description += ", " + std::to_string(tiers_->n_file()) +
                                     " read from the drive when picked (slower; ring " +
                                     fmt_mib(tiers_->ring_bytes()) + ")";
            }
        }
        info_.n_vocab       = hp.n_vocab;
        info_.n_embd        = hp.n_embd;
        info_.n_ctx         = opt.n_ctx;
        info_.n_seq_max     = n_s_;
        info_.n_threads     = 1;
        info_.kv_type       = opt_.kv_type;
        info_.gpus          = n_dev_;
        info_.experts_total = (uint64_t) hp.n_layer * hp.n_expert;
        info_.experts_vram  = n_tier[0];
        info_.experts_ram   = n_tier[1];
        // Per-tier trunk expert bytes and per-GPU VRAM breakdown (Monitor's "Where the experts live" & "What fills the GPU")
        {
            info_.vram.assign((size_t) n_dev_, q4::backend_vram{});
            for (int d = 0; d < n_dev_; ++d) {
                const dev_part &  pt = parts_[(size_t) d];
                const q4_dev_info dj = ops_->info(d);
                q4::backend_vram & vr = info_.vram[(size_t) d];
                vr.dev        = d;
                vr.pci        = dj.pci;
                vr.integrated = dj.integrated;
                vr.total      = dj.mem_total;
                vr.free       = dj.mem_free;
                vr.kv         = pt.kv_vram_bytes;
                vr.kv_ram     = pt.kv_ram_bytes;
                vr.act        = pt.alloc_bytes > pt.kv_vram_bytes ? (pt.alloc_bytes - pt.kv_vram_bytes) : 0;
                vr.layer_a    = pt.il0;
                vr.layer_b    = pt.il1;
                vr.ctx        = opt.n_ctx;
            }
            for (uint32_t il = 0; il < hp.n_layer && il < plan_.host.layers.size(); ++il) {
                const q4w_layer & L    = plan_.host.layers[il];
                const int         ldev = L.dev;
                if (ldev >= 0 && ldev < n_dev_) {
                    for (q4w_tier tr : L.expert_tier) {
                        if (tr == q4w_tier::vram) {
                            ++info_.vram[(size_t) ldev].slots;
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
                            if (t.dev >= 0 && t.dev < n_dev_) {
                                if (is_mtp) {
                                    info_.vram[(size_t) t.dev].drafter += esz;
                                } else {
                                    info_.vram[(size_t) t.dev].pool += esz;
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
                if (t.dev >= 0 && t.dev < n_dev_) {
                    if (is_mtp) {
                        info_.vram[(size_t) t.dev].drafter += t.bytes;
                    } else {
                        info_.vram[(size_t) t.dev].weights += t.bytes;
                    }
                }
            }
        }
        info_.embd_input         = true;
        info_.mtp                = mtp_;
        info_.verify_window      = win_cap_;
        // Sharded head uses per-shard top_rows(k=1) reduction (run_sharded_head_argmax) or
        // split_head_ fused greedy reduction across shards; relocated_head_ runs on lm_head_dev_.
        const bool can_sharded_argmax =
            sharded_head_ && parts_[0].head_top_out != nullptr && (!ops_->table() || ops_->table()->top_rows);
        const bool can_relocated_argmax =
            relocated_head_ && parts_[(size_t) lm_head_dev_].head_top_out != nullptr &&
            (!ops_->table() || ops_->table()->top_rows);
        info_.fast_greedy_argmax =
            (((di0.backend == "sycl" ||
               ((n_dev_ > 1 || di0.caps.sched_units() >= 32) && di0.backend == "hip") ||
               (di0.backend == "cuda" && di0.cc >= 60)) &&
              !opt.repeatable &&
              ((!sharded_head_ && !relocated_head_ && argmax_scratch_ != nullptr &&
                (!ops_->table() || ops_->table()->argmax_rows)) ||
               can_sharded_argmax || can_relocated_argmax)) ||
             (n_dev_ == 1 && bp4_ctrl_ != nullptr) || split_head_);
        if (mtp_ && n_dev_ == 1) {
            info_.description += ", MTP block";
        }
        for (const std::string & n : notes) {
            info_.description += "; " + n;
        }
        try {
#if defined(__linux__)
            is_wsl2_sycl_ =
                (q4::os::query_memory().wsl == 2 && n_dev_ == 1 && !parts_.empty() && parts_[0].di.backend == "sycl");
            if (is_wsl2_sycl_) {
                try {
                    if (swap_on_) {
                        const size_t n_rows = (size_t) q4_dev_forward_sel_rows_ints(m_);
                        sel_pin_ =
                            static_cast<int32_t *>(ops_->alloc(0, n_rows * sizeof(int32_t), q4_mem::host_pinned));
                    }
                    if (mtp_ && draft_pin_ == nullptr) {
                        draft_pin_ = static_cast<uint8_t *>(
                            ops_->alloc(0, 64u * (size_t) std::max(1, n_s_), q4_mem::host_pinned));
                    }
                } catch (...) {
                    for (void * p : {(void *) sel_pin_, (void *) draft_pin_}) {
                        if (p != nullptr) {
                            try {
                                ops_->release(0, p, q4_mem::host_pinned);
                            } catch (...) {
                            }
                        }
                    }
                    sel_pin_   = nullptr;
                    draft_pin_ = nullptr;
                }
            }
#endif
            if (mtp_ && draft_pin_ == nullptr && !parts_.empty()) {
                try {
                    draft_pin_ = static_cast<uint8_t *>(
                        ops_->alloc(head_dev_, 64u * (size_t) std::max(1, n_s_), q4_mem::host_pinned));
                } catch (...) {
                    draft_pin_ = nullptr;
                }
            }
            if (swap_on_) {  // every log row reads "no pick" until a step writes it
                clear_sel_logs();
            }
            spare_kv_sync();
            setup_ram_experts();
#if defined(_WIN32)
            if (info_.name == "hip") {
                sync_all();
                for (const dev_part & pt : parts_) {
                    ops_->sync(q4_launch{pt.L.dev, q4_queue_copy});
                }
            }
#endif
        } catch (...) {
            free_all();
            throw;
        }
        if (tiers_->n_ram() + tiers_->n_file() > 0 && !use_note_.empty()) {
            info_.description += "; " + use_note_;
        }
        if (swap_on_ && tiers_->n_ram() > 0) {
            uint64_t lendable = 0;
            for (const dev_part & pt : parts_) {
                lendable += (uint64_t) pt.scratch_blocks.size() + (uint64_t) pt.kv_block.size();
            }
            if (lendable > 0) {
                info_.description += "; idle prompt scratch and unused attention cache lent to experts";
            }
        }
        if (!split_note_.empty()) {
            info_.description += "; " + split_note_;
        }
        if (!chunk_note_.empty()) {
            info_.description += "; " + chunk_note_;
        }
        if (!ram_note_.empty()) {
            info_.description += "; " + ram_note_;
        }
    }

    ~dev_backend() override {
        // MAYA_Q4_GPU_RAM_EXPERTS_STATS=1: what the host's side of the RAM-held experts cost, one line at the end
        if (const char * e = std::getenv("MAYA_Q4_GPU_RAM_EXPERTS_STATS"); e != nullptr && std::atoi(e) != 0) {
            for (size_t d = 0; d < lanes_.size(); ++d) {
                const q4_fwd_lane & l = lanes_[d];
                std::fprintf(stderr,
                             "maya-core: RAM-held experts on the CPU, device %zu: %llu slots in %llu layers, %.3f s "
                             "reading back, %.3f s computing, %.3f s uploading\n",
                             d, (unsigned long long) l.n_slots, (unsigned long long) l.n_layers, l.s_read, l.s_cpu,
                             l.s_up);
            }
        }
        if (const char * e = std::getenv("MAYA_Q4_GPU_RAM_EXPERTS_STATS"); e != nullptr && std::atoi(e) != 0 && tiers_) {
            if (lane_online_) {
                std::string sides;
                for (int t = 1; t <= 8; ++t) {
                    sides += lane_side_[0][t] ? '1' : '0';
                }
                std::fprintf(stderr, "maya-core: RAM-held experts, the side at the end by step size 1 to 8 (1: the CPU): %s, "
                                     "draft steps %c\n", sides.c_str(), lane_side_[1][1] ? '1' : '0');
            }
            use_line("at the end");
        }
        free_all();
    }

    // Idempotent per-lane pinned staging teardown (P2.3): clears each pointer before releasing it so
    // teardown, unplace(), placement retries, and allocation unwinds can never leak or double-free.
    void release_lane_pins(size_t d) noexcept {
        if (d >= lanes_.size()) return;
        q4_fwd_lane & l = lanes_[d];
        auto drop = [&](auto *& ptr) noexcept {
            if (ptr != nullptr) {
                void * raw = static_cast<void *>(ptr);
                ptr        = nullptr;
                try {
                    ops_->release((int) d, raw, q4_mem::host_pinned);
                } catch (...) {
                }
            }
        };
        drop(l.sel_pin);
        drop(l.cur_pin);
        drop(l.rows_pin);
    }

    void release_all_lane_pins() noexcept {
        for (size_t d = 0; d < lanes_.size(); ++d) {
            release_lane_pins(d);
        }
    }

    void release_placement_resources_noexcept(bool include_taps) noexcept {
        sync_all_noexcept();
        drop_graphs();
        for (dev_part & pt : parts_) {
            if (ops_ != nullptr) {
                try {
                    ops_->reserve_tc(pt.dev, q4_tc_budget{});
                    ops_->set_bp4_head(pt.dev, nullptr, 0, 0.0f, nullptr);
                } catch (...) {
                }
            }
            for (void * p : pt.allocs) {
                if (p != nullptr) {
                    try {
                        ops_->release(pt.dev, p, q4_mem::device);
                    } catch (...) {
                    }
                }
            }
            pt.allocs.clear();
            pt.alloc_bytes = 0;
            if (include_taps) {
                for (void * p : pt.taps_dev) {
                    if (p != nullptr) {
                        try {
                            ops_->release(pt.dev, p, q4_mem::device);
                        } catch (...) {
                        }
                    }
                }
                pt.taps_dev.clear();
            }
            pt.rec_slots.clear();
            pt.hop_in.clear();
            if (pt.hop_out_pinned) {
                for (float * p : pt.hop_out) {
                    if (p != nullptr) {
                        try {
                            ops_->release(pt.dev, p, q4_mem::host_pinned);
                        } catch (...) {
                        }
                    }
                }
                pt.hop_out_pinned = false;
            }
            pt.hop_out.clear();
            pt.head_r0             = 0;
            pt.head_nr             = 0;
            pt.head_cur            = nullptr;
            pt.head_logits         = nullptr;
            pt.head_arg_dev        = nullptr;
            pt.head_top_scratch    = nullptr;
            pt.head_top_out        = nullptr;
            pt.head_argmax_scratch = nullptr;
            pt.head_argmax_out     = nullptr;
            pt.head_w              = q4_wdesc{};
            pt.f            = q4_fwd();
            pt.small_buf.clear();
            pt.small_i32   = nullptr;
            pt.t_small     = 0;
            pt.scratch_blocks.clear();
            pt.scratch_at.clear();
            pt.scratch_out = true;
            pt.kv_block.clear();
            pt.kraw_off.clear();
            pt.kraw_slot = 0;
            pt.kraw_need = 0;
            pt.pages_ver = ~(uint64_t) 0;
        }
        if (head_pin_ != nullptr) {
            try {
                ops_->release(head_dev_, head_pin_, q4_mem::host_pinned);
            } catch (...) {
            }
            head_pin_      = nullptr;
            head_pin_rows_ = 0;
        }
        if (head_arg_pin_ != nullptr) {
            try {
                ops_->release(head_dev_, head_arg_pin_, q4_mem::host_pinned);
            } catch (...) {
            }
            head_arg_pin_ = nullptr;
        }
        sharded_head_   = false;
        split_head_     = false;
        relocated_head_ = false;
        lm_head_dev_    = head_dev_;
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
        release_all_lane_pins();
        plan_                 = q4w_plan();
        draft_buf_            = nullptr;
        draft_buf_stride_     = 0;
        mtp_pool_save_        = nullptr;
        mtp_pool_save_stride_ = 0;
        argmax_scratch_       = nullptr;
        argmax_out_dev_       = nullptr;
        bp4_ctrl_             = nullptr;
        win_commit_dev_       = nullptr;
        total_slot_bytes_     = 0;
    }

    static void quarantine_unconfirmed_ops(std::unique_ptr<q4_dev_ops> ops) noexcept {
        if (!ops) return;
        try {
            // Immortal quarantine container: never run ~q4_dev_ops() during process-exit static
            // teardown while unconfirmed device work may still be in flight or after runtime unload.
            static auto * mu          = new std::mutex();
            static auto * quarantined = new std::vector<std::unique_ptr<q4_dev_ops>>();
            std::lock_guard<std::mutex> lk(*mu);
            quarantined->push_back(std::move(ops));
        } catch (...) {
            // Fall back to releasing ownership rather than running unbounded stream sync in ~dev_backend.
            (void) ops.release();
        }
    }
    void free_all() noexcept {
        if (!ops_) return;
        // P1-19: enforce bounded teardown drain when any unconfirmed events remain in flight.
        if (pipeline_faulted_ || !retained_inflight_events_.empty()) {
            using clk = std::chrono::steady_clock;
            const uint64_t teardown_ms = std::min<uint64_t>(peer_wait_timeout_ms(), 250ull);
            const auto     t0          = clk::now();
            const auto     deadline    = std::chrono::milliseconds(teardown_ms > 0ull ? teardown_ms : 5ull);
            for (;;) {
                std::vector<int> still_pending;
                for (int ev : retained_inflight_events_) {
                    if (ev < 0) continue;
                    bool confirmed_done = false;
                    try {
                        confirmed_done = ops_->event_done(ev);
                    } catch (...) {
                        confirmed_done = false;
                    }
                    if (confirmed_done) {
                        try {
                            ops_->event_free(ev);
                        } catch (...) {
                        }
                    } else {
                        still_pending.push_back(ev);
                    }
                }
                retained_inflight_events_ = std::move(still_pending);
                if (retained_inflight_events_.empty()) {
                    break;
                }
                if (clk::now() - t0 >= deadline) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(250));
            }
        }
        if (pipeline_faulted_ && (!retained_inflight_events_.empty() || unconfirmed_without_event_)) {
            // P1-19: safe device drain could not be established within the bounded teardown window.
            // Keep unconfirmed events, buffers, and ops_ owned (quarantined) instead of calling
            // unbounded stream sync or freeing pinned/device memory while device work may still run.
            quarantine_unconfirmed_ops(std::move(ops_));
            return;
        }
        sync_all_noexcept();
#if defined(_WIN32)
        win_d0_ka_.release(ops_.get());
#endif
        drop_graphs();
        release_steer();
        for (uint8_t *& p : rec_pin_) {
            if (p != nullptr) {
                try {
                    ops_->release(0, p, q4_mem::host_pinned);
                } catch (...) {
                }
                p = nullptr;
            }
        }
        rec_pin_.clear();
        if (sel_pin_ != nullptr) {
            try {
                ops_->release(0, sel_pin_, q4_mem::host_pinned);
            } catch (...) {
            }
            sel_pin_ = nullptr;
        }
        if (draft_pin_ != nullptr) {
            try {
                ops_->release(head_dev_, draft_pin_, q4_mem::host_pinned);
            } catch (...) {
            }
            draft_pin_ = nullptr;
        }
        release_all_lane_pins();
        rps_.clear();
        release_placement_resources_noexcept(/*include_taps=*/true);
    }

    const q4::backend_info & info() const override { return info_; }

    std::vector<std::string> device_info() const override {
        std::vector<std::string> lines;
        for (const auto &p : parts_) {
            const bool lane = p.f.lane && lane_for(1, 0);
            const auto first = (uint32_t) std::max(0, p.f.il0);
            const auto end = p.f.il1 < 0 ? m_.hp().n_layer : std::min((uint32_t) p.f.il1, m_.hp().n_layer);
            const bool segmented = lane && q4_dev_can_segment(p.f, 1, first, end);
            const char *mode = segmented ? "segmented" : p.graphs && !p.f.host_sel && !lane ? "whole" : "eager";
            lines.push_back("INFO device=" + std::to_string(p.dev) + " fast_mask=" + std::to_string(fast_mask_) +
                            " kernels2=" + std::to_string(p.f.kernels2 && fast_mask_ != 0) +
                            " dense8=" + std::to_string(q4_gpu_dense8_active(q4_gpu_dense8_env(), m_.file().is_fitq(),
                                                                          opt_.repeatable)) +
                            " capture=" + mode + " fast_entries=" + ops_->fast_entries(p.dev));
        }
        return lines;
    }
    std::string capture_stat() const override {
        uint64_t whole = 0, segmented = 0, eager = 0;
        for (const auto &p : parts_) {
            whole += p.whole_steps;
            segmented += p.f.segmented_steps;
            eager += p.eager_steps;
        }
        return " graph_whole=" + std::to_string(whole) + " graph_segmented=" + std::to_string(segmented) +
               " eager=" + std::to_string(eager);
    }

    q4::backend_memory memory() const override {
        q4::backend_memory b;
        for (uint64_t x : plan_.dev_bytes) {
            b.weights += x;
        }
        b.weights += plan_.host_bytes + plan_.ram_bytes + plan_.file_bytes;
        b.state_per_seq = total_slot_bytes_;
        uint64_t kv_per = 0;
        for (const dev_part & pt : parts_) {
            if (pt.has_attn && pt.kl.page_cells > 0) {
                b.state_per_seq += pt.kl.ring_slot_bytes + pt.kl.clock_slot_bytes;
                kv_per += pt.kl.page_bytes / (uint64_t) pt.kl.page_cells;
            }
        }
        b.kv_per_input = kv_per;
        for (int32_t s = 0; s < n_s_; ++s) {
            if (seqs_[(size_t) s].used) {
                const uint64_t np = (uint64_t) pages_->n_pages(s);
                for (const dev_part & pt : parts_) {
                    b.sequences += pt.sl.slot_bytes + pt.kl.clock_slot_bytes + pt.kl.ring_slot_bytes + pt.kraw_slot +
                                   (pt.has_attn ? np * pt.kl.page_bytes : 0);
                }
            }
        }
        b.restore_points = (uint64_t) rps_.size() * total_slot_bytes_;
        uint64_t device_points = 0;
        for (const auto & entry : rps_) {
            b.restore_points += entry.second.tails.size();
            const auto & slots = entry.second.dev_state;
            for (size_t d = 0; d < slots.size(); ++d) {
                if (slots[d]) {
                    device_points += parts_[d].sl.slot_bytes;
                }
            }
        }
        for (const dev_part & pt : parts_) {
            b.vram_used += pt.alloc_bytes;
        }
        for (uint64_t x : plan_.dev_bytes) {
            b.vram_used += x;
        }
        b.vram_used += device_points;
        b.ram_used = b.restore_points - device_points + tiers_->ram_bytes() + tiers_->map_bytes();
        if (tiers_->ring_in_vram()) {
            b.vram_used += tiers_->ring_bytes();
        } else {
            b.ram_used += tiers_->ring_bytes();
        }
        return b;
    }

    q4::backend_counters counters() const override {
        // Of the routed experts the steps picked, the ones that were served from the fast tier: with a drive tier the
        // drive-held ones found in the ring, else (experts in RAM, placed by use) the picks served from VRAM.
        q4::backend_counters c = counters_;
        c.expert_hits          = tiers_->hits();
        c.expert_lookups       = tiers_->lookups();
        if (c.expert_lookups == 0 && swap_on_) {
            c.expert_hits    = tiers_->picks_vram();
            c.expert_lookups = tiers_->picks_vram() + tiers_->picks_other();
        }
        const uint64_t vh = tiers_->picks_vram();
        const uint64_t rf = tiers_->ram_fetches();
        const uint64_t fp = tiers_->file_picks();
        c.vram_hits       = vh;
        c.vram_lookups    = vh + rf + fp;
        c.ram_fetches     = rf;
        c.disk_fetches    = tiers_->file_reads();
        c.promotions      = tiers_->swaps();
        return c;
    }

    int32_t seq_new() override {
        require_usable();
        for (int32_t s = 0; s < n_s_; ++s) {
            if (!seqs_[(size_t) s].used) {
                seqs_[(size_t) s].used        = true;
                seqs_[(size_t) s].invalidated = false;
                clear(s);
                return s;
            }
        }
        throw error("GPU backend: " + std::to_string(n_s_) + " sequences exist already");
    }

    void seq_free(int32_t seq) override {
        if (seq < 0 || seq >= n_s_ || !seqs_[(size_t) seq].used) {
            throw error("GPU backend: unknown sequence " + std::to_string(seq));
        }
        if (pipeline_faulted_ || seqs_[(size_t) seq].invalidated) {
            seqs_[(size_t) seq].cells.clear();
            seqs_[(size_t) seq].used        = false;
            seqs_[(size_t) seq].invalidated = false;
            return;
        }
        clear(seq);
        seqs_[(size_t) seq].used = false;
    }

    void seq_clear(int32_t seq) override {
        require_usable();
        check_seq(seq);
        clear(seq);
    }

    void seq_copy(int32_t src, int32_t dst) override {
        check_seq(src);
        check_seq(dst);
        if (src == dst) {
            return;
        }
        windows_.invalidate(dst);
        const auto    pairs = pages_->copy(src, dst);
        reset_clock(dst);
        spare_kv_sync();
        const int64_t nk    = seqs_[(size_t) src].cells.size();
        const uint64_t rb   = kraw_row_bytes();
        const size_t  cp    = sizeof(int32_t) * 3u * (size_t) info_.n_ctx;
        for (dev_part & pt : parts_) {
            if (pt.f.pages != nullptr || pt.f.ram_pages != nullptr) {
                for (const auto & pr : pairs) {
                    ops_->copy(pt.L, page_addr(pt, pr.second), page_addr(pt, pr.first), (size_t) pt.kl.page_bytes);
                }
            }
            if (pt.kl.ring_slot_bytes) {
                ops_->copy(pt.L, ring_ptr(pt, dst), ring_ptr(pt, src), (size_t) pt.kl.ring_slot_bytes);
            }
            ops_->copy(pt.L, slot_ptr(pt, dst), slot_ptr(pt, src), (size_t) pt.sl.slot_bytes);
            if (pt.f.kraw != nullptr && nk > 0) {
                for (size_t il = 0; il < pt.kraw_off.size(); ++il) {
                    if (pt.kraw_off[il] == q4_none) {
                        continue;
                    }
                    ops_->copy(pt.L, kraw_ptr(pt, dst, (int32_t) il), kraw_ptr(pt, src, (int32_t) il),
                               (size_t) ((uint64_t) nk * rb));
                }
            }
            if (pt.f.cell_pos != nullptr) {
                ops_->copy(pt.L, reinterpret_cast<uint8_t *>(pt.f.cell_pos) + (size_t) dst * cp,
                           reinterpret_cast<const uint8_t *>(pt.f.cell_pos) + (size_t) src * cp, cp);
            }
        }
        seqs_[(size_t) dst].cells       = seqs_[(size_t) src].cells;
        seqs_[(size_t) dst].recent_toks = seqs_[(size_t) src].recent_toks;
        seqs_[(size_t) dst].recent_pos  = seqs_[(size_t) src].recent_pos;
        seqs_[(size_t) dst].draft_vocab = seqs_[(size_t) src].draft_vocab;
        seqs_[(size_t) dst].miss_floor  = seqs_[(size_t) src].miss_floor;
        seqs_[(size_t) dst].hit_streak  = seqs_[(size_t) src].hit_streak;
        seqs_[(size_t) dst].miss_streak = seqs_[(size_t) src].miss_streak;
        upload_pages(false);
    }

    int64_t seq_len(int32_t seq) const override {
        check_seq(seq);
        return seqs_[(size_t) seq].cells.size();
    }

    // --- steering: the refusal direction (q4_backend.h) -----------------------------------------------------------
    bool steering(q4::steer_kind kind) const override { return kind == q4::steer_kind::ablation; }

    void set_steer(const q4::steer_table & t) override {
        if (t.kind != q4::steer_kind::ablation) {
            throw error("GPU backend: a control vector is not built on this backend (only a refusal direction)");
        }
        const uint32_t n_layer = m_.hp().n_layer;
        if (t.n_embd <= 0 || (uint32_t) t.n_embd != info_.n_embd) {
            throw error("steering: a direction of " + std::to_string(t.n_embd) + " values; the model's hidden size is " +
                        std::to_string(info_.n_embd));
        }
        if (t.scale.size() != (size_t) n_layer) {
            throw error("steering: the table holds " + std::to_string(t.scale.size()) + " layers; the model has " +
                        std::to_string(n_layer));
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
        sync_all();
        drop_graphs();
        for (dev_part & pt : parts_) {
            if (pt.abl_dev == nullptr) {
                pt.abl_dev = static_cast<float *>(ops_->alloc(pt.dev, bytes, q4_mem::device));
            }
            ops_->copy(pt.L, pt.abl_dev, t.dir.data(), bytes);
            pt.f.abl_dir   = pt.abl_dev;
            pt.f.abl_scale = t.scale;
        }
        has_steer_ = true;
    }

    void clear_steer(q4::steer_kind kind) override {
        if (kind != q4::steer_kind::ablation || !has_steer_) {
            return;
        }
        sync_all();
        drop_graphs();
        release_steer();
    }

    // --- state as bytes (docs/maya-core/STATE.md) --------------------------------------------------------------
    bool state_io() const override { return true; }

    void seq_write(int32_t seq, std::vector<uint8_t> & out) const override {
        check_seq(seq);
        const int64_t n = seqs_[(size_t) seq].cells.size();
        st_writer     w{out};
        w.u32(k_state_magic);
        put_version(w, k_state_version);
        put_geometry(w);
        put_mem(w, seq, n, false);
        w.u32((uint32_t) gdn_layers_.size());
        for (int32_t il : gdn_layers_) {
            const dev_part & pt = owner_of(il);
            put_floats(w, pt, seq, pt.sl.conv[(size_t) il], m_.hp().gdn_conv_state_floats());
            put_floats(w, pt, seq, pt.sl.ssm[(size_t) il], m_.hp().gdn_ssm_state_floats());
        }
        if (ple_dev_ >= 0) {
            const dev_part & pt = parts_[(size_t) ple_dev_];
            put_floats(w, pt, seq, pt.sl.ple_hist, m_.hp().ple_state_floats());
        } else {
            w.u64(0);
        }
        {
            const dev_part & pt = parts_[(size_t) head_dev_];
            put_floats(w, pt, seq, pt.sl.last_h, m_.hp().hc_dim());
        }
        put_mem(w, seq, n, true);
        save_tails(seq, n, out);
    }

    void seq_read(int32_t seq, const uint8_t * data, size_t n) override {
        check_seq(seq);
        const st_view v = read_state(data, n);
        if (!pages_->reserve(seq, v.n)) {
            throw error("GPU backend: no room in the KV pages for " + std::to_string(v.n) + " inputs");
        }
        windows_.invalidate(seq);
        spare_kv_sync();
        reset_clock(seq);
        pages_->truncate(seq, v.n);
        upload_pages(false);
        apply_state(seq, v);
        upload_kraw(seq, v);
        load_tails(seq, v.n, v.tails);
        seqs_[(size_t) seq].cells = read_cells(v);
        if (mixed_) {
            mixed_->reset(seqs_[(size_t) seq].cells.size());
        }
        if (v.n > 0) {
            std::vector<int32_t> cp((size_t) v.n * 3u);
            const q4_cells &     cells = seqs_[(size_t) seq].cells;
            for (int64_t i = 0; i < v.n; ++i) {
                cp[(size_t) i * 3u + 0u] = cells[i].t;
                cp[(size_t) i * 3u + 1u] = cells[i].y;
                cp[(size_t) i * 3u + 2u] = cells[i].x;
            }
            for (dev_part & pt : parts_) {
                if (pt.f.cell_pos != nullptr) {
                    ops_->copy(pt.L, pt.f.cell_pos + (int64_t) seq * (int64_t) info_.n_ctx * 3, cp.data(),
                               cp.size() * sizeof(int32_t));
                }
            }
        }
        if (!taps_.empty()) {
            taps_[(size_t) seq].clear();
        }
        sync_all();
    }

    bool grouped_verify() const override { return (n_dev_ > 1 || n_s_ > 1) && opt_.per_slot_verify && win_cap_ >= 2; }

    void step_batch(const std::vector<q4::step_input> & in) override {
        if (n_dev_ == 1 || in.size() <= 1) {
            return q4::backend::step_batch(in);
        }
        std::vector<q4::append_entry> entries;
        entries.reserve(in.size());
        for (const auto & s : in) {
            if (s.seq >= 0 && s.logits_out) {
                auto & e         = entries.emplace_back();
                e.seq            = s.seq;
                e.in.tokens      = &s.token;
                e.in.n           = 1;
                e.opt.logits_out = s.logits_out;
                e.opt.cvec       = s.cvec;
                e.opt.ablate     = s.ablate;
            }
        }
        append_batch(entries);
    }

    void append_batch(const std::vector<q4::append_entry> & entries) override {
        // Keep paths needing per-step host work (expert placement, taps, callbacks) ordered.
        if (entries.size() < 2 || n_dev_ < 2 || pipe_mb_env_ == 0 || swap_on_ || parts_[0].f.host_sel ||
            !tap_ids_.empty() || mixed_ || q4::ablate_capture_on()) {
            return q4::backend::append_batch(entries);
        }
        std::vector<bool> seen((size_t) n_s_);
        for (const auto & e : entries) {
            check_seq(e.seq);
            const auto & o = e.opt;
            // A later resize of the same vector could invalidate an earlier download.
            for (const auto * prev = entries.data(); prev != &e; ++prev) {
                if (prev->opt.logits_out == o.logits_out) {
                    return q4::backend::append_batch(entries);
                }
            }
            if (seen[(size_t) e.seq] || !e.in.tokens || e.in.n < 1 || e.in.n > hop_cap_ ||
                (o.chunk > 0 && o.chunk < e.in.n) || o.logits == q4::logits_mode::none ||
                (o.logits == q4::logits_mode::all && e.in.n > out_cap_) || !o.logits_out || o.argmax_out ||
                o.progress || !o.snap_at.empty() || (o.verify_window && !grouped_verify())) {
                return q4::backend::append_batch(entries);
            }
            seen[(size_t) e.seq] = true;
        }
        for (const auto & e : entries) {
            check_append(e.seq, e.in, e.opt);
        }
        try {
            for (const auto & e : entries) {
                const int64_t end = seqs_[(size_t) e.seq].cells.size() + e.in.n;
                windows_.begin_append(e.seq);
                if (!pages_->reserve(e.seq, end)) {
                    throw error("append: no room in the KV pages");
                }
            }
            spare_kv_sync();
            upload_pages(false);
            for (size_t i = 0; i < entries.size(); i += pipe_slots_) {
                run_decode_group(entries.data() + i, (int) std::min<size_t>(pipe_slots_, entries.size() - i));
            }
        } catch (...) {
            sync_all_noexcept();
            throw;
        }
        for (const auto & e : entries) {
            const int64_t end = seqs_[(size_t) e.seq].cells.size();
            pages_->truncate(e.seq, end);
            if (e.opt.verify_window) {
                windows_.publish(e.seq, end - e.in.n, end, 0);
            }
            counters_.inputs += (uint64_t) e.in.n;
        }
        upload_pages(false);
    }

    void run_decode_group(const q4::append_entry * entries, int count) {
        std::vector<q4_step> steps((size_t) count);
        for (int s = 0; s < count; ++s) {
            const auto & e = entries[s];
            q4_step_input si;
            si.T      = e.in.n;
            si.tokens = e.in.tokens;
            si.pos    = e.in.pos;
            si.slot   = e.seq;
            si.n_out  = e.opt.logits == q4::logits_mode::all ? (int32_t) si.T : 1;
            si.flags  = (opt_.repeatable ? q4_step_repeatable : 0) | (e.opt.verify_window ? q4_step_window : 0);
            steps[(size_t) s] = builder_->build(seqs_[(size_t) e.seq].cells, si, host_rec(s));
            if (e.opt.top_out) {
                e.opt.top_out->clear();
            }
            e.opt.logits_out->resize((size_t) si.n_out * info_.n_vocab);
        }
        auto stage = [&](int s, int d) {
            const q4_step & st = steps[(size_t) s];
            dev_part &      pt = parts_[(size_t) d];
            // Keep the captured record address stable. Upload and execution are ordered on pt.L.
            pt.f.rec    = pt.rec_slots[0];
            pt.f.ablate = entries[s].opt.ablate && has_steer_;
            upload_step_record(pt, st, host_rec(s), pt.L, pt.f.rec);
            if (d > 0) {
                // A peer write on the producer stream may race the previous step on the
                // destination stream. Receive into a separate slot, then copy locally.
                const size_t bytes = (size_t) st.T * m_.hp().hc_dim() * sizeof(float);
                void * hop = pt.hop_in[(size_t) s];
                ops_->copy_peer(d, hop, d - 1, q4_dev_forward_res(parts_[(size_t) d - 1].f), bytes);
                ops_->copy(pt.L, q4_dev_forward_res(pt.f), hop, bytes);
            }
            run_stage(pt, st);
        };
        auto read = [&](int s) {
            auto & rows = *entries[s].opt.logits_out;
            if (sharded_head_) {
                run_sharded_head(steps[(size_t) s].n_out, rows.data());
            } else if (relocated_head_) {
                run_relocated_head(steps[(size_t) s].n_out, rows.data());
            } else {
                const auto & head = parts_[(size_t) head_dev_];
                ops_->copy(head.L, rows.data(), head.f.logits, rows.size() * sizeof(float));
            }
        };
        q4_decode_pipeline(count, n_dev_, stage, read);
        // On CUDA/HIP, the final read(count - 1) synchronously drains the head stream (or all
        // devices for sharded_head_), which causally follows all upstream stages via copy_peer.
        const bool synced_by_read =
            count > 0 && (parts_[0].di.backend == "cuda" || parts_[0].di.backend == "hip");
        if (!synced_by_read) {
            sync_all();  // release the pinned records and hop slots only after all consumers finish
        }
    }

    void check_append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) {
        check_seq(seq);
        seq_t &       S    = seqs_[(size_t) seq];
        const int64_t len0 = S.cells.size();
        if (in.n < 0) {
            throw error("append: a negative input count");
        }
        if (in.n > 0 && (in.tokens == nullptr) == (in.embd == nullptr)) {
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
            int32_t prev_pos = S.cells.pos_max();
            for (int64_t i = 0; i < in.n; ++i) {
                if (in.tokens[i] < 0 || (uint32_t) in.tokens[i] >= info_.n_vocab) {
                    throw error("append: token " + std::to_string(in.tokens[i]) + " is outside the vocabulary");
                }
                if (mtp_head_prefix_ok_) {
                    record_tok(S, in.tokens[i]);
                }
                if (in.pos != nullptr) {
                    const int32_t t = in.pos[i];
                    if (t < 0 || t <= prev_pos) {
                        throw error("append: token position " + std::to_string(t) + " does not come after " +
                                    std::to_string(prev_pos));
                    }
                    prev_pos = t;
                }
            }
        } else if (in.embd != nullptr) {
            int32_t prev_pos = S.cells.pos_max();
            for (int64_t i = 0; i < in.n; ++i) {
                const int32_t t = in.pos[4 * i];
                if (t < 0 || t < prev_pos) {
                    throw error("append: embedding row position " + std::to_string(t) + " comes before " +
                                std::to_string(prev_pos));
                }
                prev_pos = t;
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
            if (in.embd != nullptr) {
                throw error("append: verify window takes tokens only");
            }
            if (win_cap_ < 2 || parts_[0].win_storage == nullptr) {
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
    }

    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        check_append(seq, in, opt);
        const bool ablate_on = opt.ablate && has_steer_;
        for (dev_part & pt : parts_) {
            pt.f.ablate = ablate_on;
        }
        q4::append_result res;
        seq_t &           S    = seqs_[(size_t) seq];
        const int64_t     len0 = S.cells.size();
        if (opt.top_out) {
            opt.top_out->clear();
        }
        if (in.n == 0) {
            if (opt.logits_out) {
                opt.logits_out->clear();
            }
            return res;
        }
        windows_.begin_append(seq);
        if (!pages_->reserve(seq, len0 + in.n)) {
            throw error("append: no room in the KV pages");
        }
        spare_kv_sync();
        upload_pages(false);
        if (!taps_.empty()) {
            taps_[(size_t) seq].assign(tap_ids_.size(), std::vector<float>());
        }
        const int64_t        V           = info_.n_vocab;
        const bool           all         = opt.logits == q4::logits_mode::all;
        const bool           want_argmax = opt.argmax_out != nullptr && opt.logits_out == nullptr &&
                                           info_.fast_greedy_argmax && opt.logits != q4::logits_mode::none &&
                                           (bp4_ctrl_ == nullptr || !all || in.n <= 16) &&
                                           (!split_head_ || !all || in.n <= 8);
        int64_t              cap         = std::min<int64_t>(Tc_, opt.chunk > 0 ? opt.chunk : Tc_);
        // the verify step's top-k lists: one step's rows on one head device, every logit finite (else the rows)
        bool want_top = opt.top_out != nullptr && opt.logits_out != nullptr && !want_argmax && top_ok_ &&
                        top_out_dev_ != nullptr && opt.top_k >= 1 && opt.top_k <= Q4A_ROW_K && opt.top_k < V &&
                        opt.logits != q4::logits_mode::none && !split_head_ &&
                        (!sharded_head_ || parts_[0].head_top_out != nullptr) &&
                        (!relocated_head_ || parts_[(size_t) lm_head_dev_].head_top_out != nullptr) &&
                        (!all || in.n <= top_cap_);
        bool                 top_live = false;  // the rows' top lists are in top_host_
        std::vector<float>   rows;
        std::vector<int32_t> argmax_rows;
        if (all) {
            cap = std::min<int64_t>(cap, out_cap_);
            if (want_argmax) {
                argmax_rows.resize((size_t) in.n, -1);
            } else if (!want_top) {
                rows.resize((size_t) (in.n * V));
            }
        }
        struct greedy_flag_guard {
            q4_fwd & f;
            ~greedy_flag_guard() { f.greedy_head = false; }
        } gflag{parts_[(size_t) head_dev_].f};
        parts_[(size_t) head_dev_].f.greedy_head = split_head_ && want_argmax;

        // Decide whether to use multi-GPU pipelined micro-batching for this append.
        // (the CPU lane serves steps of 8 inputs or fewer only; a pipelined micro-batch is larger, so the lane being
        // on for short steps is no reason to read a prompt one card at a time: pipe_step_prep switches it off there)
        const bool any_host_sel = parts_[0].f.host_sel;
        const bool can_pipe = n_dev_ > 1 && pipe_mb_env_ != 0 && pipe_slots_ >= 2 && hop_cap_ > 0 && !all &&
                              (!want_argmax || split_head_ || sharded_head_ || relocated_head_) &&
                              !opt.verify_window && !any_host_sel &&
                              !(ablate_on && q4::ablate_capture_on()) && tap_ids_.empty();
        int64_t pipe_mb = 0;
        if (can_pipe) {
            if (opt.chunk > 0) {
                int64_t hlim = hop_cap_;
                if (pipe_mb_env_ <= 0 && hlim > 2048 && in.n < (int64_t) n_dev_ * 16384) {
                    hlim = 2048;
                }
                pipe_mb = std::min<int64_t>(cap, hlim);
            } else if (pipe_mb_env_ > 0) {
                pipe_mb = std::min<int64_t>(pipe_mb_env_, std::min<int64_t>(cap, hop_cap_));
            } else {
                // MoE grouped TC GEMM (256 experts, top-8) reaches peak weight amortization around 1024 tokens per
                // micro-batch (~32 tokens/expert). Use 1024 when the prompt supplies at least n_dev_ full chunks,
                // and step down to 512 (or 256 for short prompts) when fewer chunks would leave a card idle.
                int64_t target = 256;
                if (in.n >= (int64_t) n_dev_ * 1024) {
                    target = 1024;
                } else if (in.n >= 1024) {
                    target = 512;
                }
                pipe_mb = std::min<int64_t>(target, std::min<int64_t>(cap, hop_cap_));
            }
        }

        size_t  snap_i          = 0;
        int32_t win_commit_keep = 0;
        bool    win_commit_used = false;
        int     ev_rec_up       = -1;
        int    ev_ple_up    = -1;
        int    ev_slot_free = -1;
        struct rec_ev_guard {
            q4_dev_ops * ops;
            int &        ev;
            ~rec_ev_guard() {
                if (ev >= 0) {
                    try {
                        ops->event_free(ev);
                    } catch (...) {
                    }
                    ev = -1;
                }
            }
        } rec_guard{ops_.get(), ev_rec_up}, ple_guard{ops_.get(), ev_ple_up}, slot_guard{ops_.get(), ev_slot_free};
        auto wait_rec_events = [&]() {
            if (ev_rec_up >= 0) {
                q4_dev_wait(*ops_, ev_rec_up);
                ops_->event_free(ev_rec_up);
                ev_rec_up = -1;
            }
            if (ev_ple_up >= 0) {
                q4_dev_wait(*ops_, ev_ple_up);
                ops_->event_free(ev_ple_up);
                ev_ple_up = -1;
            }
            if (ev_slot_free >= 0) {
                ops_->event_free(ev_slot_free);
                ev_slot_free = -1;
            }
        };
        try {
            int64_t done = 0;
            bool    head_synced = false;
            bool    wsl_step_synced = false;
            const bool sync_chain_ok =
                (parts_[0].di.backend == "hip" || parts_[0].di.backend == "cuda") && tap_ids_.empty() && !swap_on_;
            while (done < in.n) {
                if (opt.cancel && opt.cancel->load(std::memory_order_relaxed)) {
                    break;
                }
                head_synced     = false;
                wsl_step_synced = false;
                const int64_t seg_end_raw = snap_i < opt.snap_at.size() ? (opt.snap_at[snap_i] - len0) : in.n;
                std::unique_ptr<uint8_t, slot_deleter> fused_snap(nullptr, slot_deleter{ops_.get(), parts_[0].dev});
                struct snap_prev_guard {
                    uint8_t *& p;
                    ~snap_prev_guard() { p = nullptr; }
                } snap_scope{parts_[0].f.snap_prev};
                int64_t seg_end = seg_end_raw;
                if (n_dev_ == 1 && !opt_.repeatable && !all && !opt.verify_window && !can_pipe &&
                    parts_[0].di.backend == "cuda" && !parts_[0].di.integrated &&
                    (parts_[0].di.caps.has_sm80_mma || parts_[0].di.caps.has_hmma1688) &&
                    snap_i + 1 == opt.snap_at.size() &&
                    seg_end_raw == in.n - 1 && (in.n - done) <= cap && (in.n - done) > 8 &&
                    !parts_[0].f.host_sel && !lane_step(parts_[0], (int32_t) (in.n - done)) &&
                    parts_[0].f.prefill != 0 && !parts_[0].f.ablate && tap_ids_.empty() &&
                    parts_[0].sl.slot_bytes > 0) {
                    const uint64_t keep  = std::max<uint64_t>(opt_.vram_reserve, 512ull << 20);
                    const auto     knobs = q4_mem_knobs_env();
                    if (!knobs.cap_for(parts_[0].dev)) {
                        const uint64_t avail = ops_->info(parts_[0].dev).mem_free;
                        if (avail >= keep && avail - keep >= parts_[0].sl.slot_bytes) {
                            try {
                                fused_snap.reset(static_cast<uint8_t *>(
                                    ops_->alloc(parts_[0].dev, (size_t) parts_[0].sl.slot_bytes, q4_mem::device)));
                                ops_->fill(parts_[0].L, fused_snap.get(), 0, (size_t) parts_[0].sl.slot_bytes);
                                parts_[0].f.snap_prev = fused_snap.get();
                                seg_end               = in.n;
                            } catch (const q4::error &) {
                                fused_snap.reset();
                                parts_[0].f.snap_prev = nullptr;
                            }
                        }
                    }
                }
                const int64_t seg_n = seg_end - done;
                if (can_pipe && pipe_mb > 0 && seg_n > pipe_mb) {
                    wait_rec_events();
                    const bool stopped =
                        run_pipelined_segment(seq, S, in, opt, done, seg_end, pipe_mb, rows, argmax_rows, want_argmax,
                                              res);
                    head_synced = true;
                    if (stopped) {
                        break;
                    }
                    if (snap_i < opt.snap_at.size() && len0 + done == opt.snap_at[snap_i]) {
                        res.snaps.push_back(rp_take(seq));
                        ++snap_i;
                    }
                    continue;
                }
                int64_t       T         = std::min<int64_t>(cap, seg_n);
                const bool    last_step = done + T == in.n;
                int32_t       n_out     = 0;
                if (all) {
                    n_out = (int32_t) T;
                } else if (opt.logits == q4::logits_mode::last && last_step) {
                    n_out = 1;
                }
                q4_step_input si;
                si.T = T;
                if (in.tokens != nullptr) {
                    si.tokens = in.tokens + done;
                    si.pos    = in.pos != nullptr ? in.pos + done : nullptr;
                } else {
                    si.embd = in.embd + done * (int64_t) info_.n_embd;
                    si.pos  = in.pos + 4 * done;
                }
                const bool step_bp4_am = want_argmax && bp4_ctrl_ != nullptr && n_out > 0 && n_out <= 16;
                si.n_out  = n_out;
                si.slot   = seq;
                si.flags  = (opt_.repeatable ? q4_step_repeatable : 0) | (opt.verify_window ? q4_step_window : 0) |
                            (step_bp4_am ? q4_step_argmax : 0);
                wait_rec_events();
                uint8_t *  rec       = host_rec(0);
                const bool defer_ple = builder_->layout().dims.ple && T >= 32 && ple_dev_ == 0 && parts_[0].has_ple &&
                                       parts_[0].f.plan != nullptr && !parts_[0].f.plan->dev.layers.empty() &&
                                       !parts_[0].f.plan->dev.layers[0].ple && step_pool_ != nullptr &&
                                       step_pool_->size() > 1 && !lane_step(parts_[0], (int32_t) T);
                const bool    compact_step = (n_dev_ == 1 && T <= 8 && !defer_ple);
                const q4_step st           = builder_->build(S.cells, si, rec, defer_ple, compact_step);
                bool          ple_live = defer_ple && builder_->start_ple_async(T, rec);
                struct ple_async_guard {
                    q4_step_builder * b;
                    q4_fwd &          fwd;
                    int64_t           T;
                    uint8_t *         rec;
                    bool &            live;
                    ~ple_async_guard() {
                        fwd.before_ple = nullptr;
                        if (live) {
                            live = false;
                            try {
                                b->wait_ple_async(T, rec);
                            } catch (...) {
                            }
                        }
                    }
                } ple_scope{builder_.get(), parts_[0].f, T, rec, ple_live};
                for (int d = 0; d < n_dev_; ++d) {
                    parts_[(size_t) d].f.rec = parts_[(size_t) d].rec_slots[0];
                    upload_step_record(parts_[(size_t) d], st, rec, parts_[(size_t) d].L,
                                       parts_[(size_t) d].rec_slots[0], defer_ple);
                }
                if (defer_ple) {
                    const bool async_copy = rec_pin_[0] != nullptr && parts_[0].di.backend != "emu";
                    if (async_copy) {
                        ev_slot_free = ops_->event_record(parts_[0].L);
                    }
                    parts_[0].f.before_ple = [&, async_copy]() {
                        if (ple_live) {
                            ple_live = false;
                            builder_->wait_ple_async(T, rec);
                        }
                        const size_t ple_bytes =
                            (size_t) T * (size_t) builder_->layout().dims.n_embd * sizeof(float);
                        if (async_copy) {
                            const q4_launch lc{0, q4_queue_copy};
                            ops_->event_wait(lc, ev_slot_free);
                            ops_->copy(lc, parts_[0].f.rec + st.off_ple, rec + st.off_ple, ple_bytes);
                            ev_ple_up = ops_->event_record(lc);
                            ops_->event_wait(parts_[0].L, ev_ple_up);
                        } else {
                            ops_->copy(parts_[0].L, parts_[0].f.rec + st.off_ple, rec + st.off_ple, ple_bytes);
                        }
                    };
                }
                if (n_dev_ == 1 && !last_step && rec_pin_[0] != nullptr) {
                    // rec_pin_[0] is page-locked so upload_step_record's copies are asynchronous; wait for them
                    // before the next chunk overwrites host_rec(0) in place (n_dev_ > 1 calls sync_all() below).
                    ev_rec_up = ops_->event_record(parts_[0].L);
                }
                const auto t_step       = std::chrono::steady_clock::now();
                const bool stage_argmax =
                    want_argmax && !split_head_ && !sharded_head_ && !relocated_head_ && n_out > 0 &&
                    bp4_ctrl_ == nullptr;
                const bool step_win_commit =
                    n_dev_ == 1 && !split_head_ && !sharded_head_ && !relocated_head_ && opt.verify_window &&
                    want_argmax && win_commit_dev_ != nullptr && parts_[0].win_storage != nullptr &&
                    parts_[0].graphs && T >= 2 && T <= 8 && n_out == T && in.n == T && !parts_[0].f.host_sel &&
                    !lane_step(parts_[0], (int32_t) T) && !(parts_[0].f.ablate && q4::ablate_capture_on()) &&
                    (attn_layers_.size() + mtp_layers_.size()) <= 16;
                run_step(st, stage_argmax, step_win_commit);
                parts_[0].f.before_ple = nullptr;
                const bool pre_read_sel = is_wsl2_sycl_ && n_dev_ == 1 && swap_on_ && !use_paused_ && tiers_ &&
                                          tiers_->n_ram() > 0 && sel_pin_ != nullptr && T <= q4_sel_log_rows &&
                                          n_out > 0 && tap_ids_.empty() && !lend_check_ && !parts_[0].scratch_out &&
                                          !split_head_ && !sharded_head_;
                if (pre_read_sel) {
                    small_scope  layout(parts_[0], true);
                    const size_t n_rows = (size_t) q4_dev_forward_sel_rows_ints(m_);
                    ops_->copy(parts_[0].L, sel_pin_, q4_dev_forward_sel_log(parts_[0].f), n_rows * sizeof(int32_t));
                }
                if (n_out > 0) {
                    if (want_argmax) {
                        int32_t * dst = all ? (argmax_rows.data() + done)
                                            : (argmax_rows.resize(1, -1), argmax_rows.data());
                        if (split_head_) {
                            if (sharded_head_) {
                                run_sharded_head_greedy(n_out, dst);
                            } else {
                                read_greedy_single(n_out, dst);
                            }
                            if (sync_chain_ok) {
                                head_synced = true;
                            }
                        } else if (sharded_head_) {
                            run_sharded_head_argmax(n_out, dst);
                            if (sync_chain_ok) {
                                head_synced = true;
                            }
                        } else if (relocated_head_) {
                            run_relocated_head_argmax(n_out, dst);
                            if (sync_chain_ok) {
                                head_synced = true;
                            }
                        } else {
                            const dev_part & hp_dev = parts_[(size_t) head_dev_];
                            if (step_win_commit) {
                                int32_t tmp[20];
                                ops_->copy(hp_dev.L, tmp, win_commit_dev_, (size_t) (n_out + 1) * sizeof(int32_t));
                                std::memcpy(dst, tmp, (size_t) n_out * sizeof(int32_t));
                                win_commit_keep = tmp[n_out];
                                win_commit_used = true;
                            } else {
                                const void * am_src = step_bp4_am ? static_cast<const void *>(bp4_ctrl_)
                                                                  : static_cast<const void *>(argmax_out_dev_);
                                ops_->copy(hp_dev.L, dst, am_src, (size_t) n_out * sizeof(int32_t));
                            }
                            if (sync_chain_ok) {
                                head_synced = true;
                            }
                            if (is_wsl2_sycl_ && n_dev_ == 1 && tap_ids_.empty()) {
                                wsl_step_synced = true;
                            }
                        }
                    } else {
                        bool head_mm_done = false;
                        if (want_top && (all ? (done == 0 && n_out == in.n) : n_out == 1) && n_out <= top_cap_) {
                            if (sharded_head_) {
                                run_sharded_head_top((int32_t) n_out, opt.top_k, top_host_, top_live);
                                head_mm_done = true;
                                if (top_live && sync_chain_ok) {
                                    head_synced = true;
                                }
                            } else if (relocated_head_) {
                                run_relocated_head_top((int32_t) n_out, opt.top_k, top_host_, top_live);
                                head_mm_done = true;
                                if (top_live && sync_chain_ok) {
                                    head_synced = true;
                                }
                            } else {
                                const dev_part & hp = parts_[(size_t) head_dev_];
                                if (ops_->top_rows(hp.L, hp.f.logits, (int32_t) n_out, (int32_t) V, opt.top_k,
                                                   top_scratch_, top_out_dev_)) {
                                    top_host_.resize((size_t) n_out * (Q4A_ROW_K + 1));
                                    ops_->copy(hp.L, top_host_.data(), top_out_dev_,
                                               top_host_.size() * sizeof(q4a_top));
                                    top_live = true;
                                    for (int64_t r = 0; r < n_out; ++r) {
                                        if (top_host_[(size_t) r * (Q4A_ROW_K + 1) + Q4A_ROW_K].v != 0.0f) {
                                            top_live = false;  // a NaN or an infinity: the rows themselves, below
                                        }
                                    }
                                    if (sync_chain_ok) {
                                        head_synced = true;
                                    }
                                } else {
                                    top_ok_ = false;
                                }
                            }
                        }
                        if (!top_live && want_top) {
                            want_top = false;
                            if (all) {
                                rows.resize((size_t) (in.n * V));
                            }
                        }
                        if (n_out > 0 && !top_live) {
                            float * dst = all ? rows.data() + done * V : (rows.resize((size_t) V), rows.data());
                            if (sharded_head_) {
                                // P1-12: when top_rows declined after mm, read already-computed head_logits
                                // directly without overwriting head_cur via another copy_peer + mm.
                                if (head_mm_done) {
                                    read_sharded_head_logits((int32_t) n_out, dst);
                                } else {
                                    run_sharded_head((int32_t) n_out, dst);
                                }
                                if (sync_chain_ok) {
                                    head_synced = true;
                                }
                            } else if (relocated_head_) {
                                if (head_mm_done) {
                                    read_relocated_head_logits((int32_t) n_out, dst);
                                } else {
                                    run_relocated_head((int32_t) n_out, dst);
                                }
                                if (sync_chain_ok) {
                                    head_synced = true;
                                }
                            } else {
                                ops_->copy(parts_[(size_t) head_dev_].L, dst, parts_[(size_t) head_dev_].f.logits,
                                           (size_t) (n_out * V) * sizeof(float));
                                // On CUDA/HIP, copying into pageable std::vector memory synchronously drains head_dev_.L,
                                // which has already waited on every upstream device via copy_peer.
                                if (sync_chain_ok) {
                                    head_synced = true;
                                }
                                if (is_wsl2_sycl_ && n_dev_ == 1 && tap_ids_.empty()) {
                                    wsl_step_synced = true;
                                }
                            }
                        }
                    }
                }
                if (mixed_) {
                    mixed_->append(len0 + done, T, [&](size_t k, float * dst, size_t off, size_t n) {
                        const int32_t il = tap_ids_[k];
                        const dev_part & pt = owner_of(il);
                        ops_->copy(pt.L, dst, tap_dev_ptr(pt, il) + off, n * sizeof(float));
                    });
                } else for (size_t k = 0; k < tap_ids_.size(); ++k) {
                    const int32_t        il  = tap_ids_[k];
                    const dev_part &     pt  = owner_of(il);
                    const float *        src = tap_dev_ptr(pt, il);
                    std::vector<float> & tr  = taps_[(size_t) seq][k];
                    const size_t         old = tr.size();
                    tr.resize(old + (size_t) (T * info_.n_embd));
                    ops_->copy(pt.L, tr.data() + old, src, (size_t) (T * info_.n_embd) * sizeof(float));
                }
                {
                    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_step).count();
                    lane_note(0, T, took);
                    use_step(T, took, pre_read_sel && wsl_step_synced);
                }
                done += T;
                counters_.inputs += (uint64_t) T;
                res.n_done = done;
                if (n_dev_ > 1 && done < in.n) {
                    // Non-pipelined multi-GPU steps reuse rec_slots[0] and B_RES across chunks.
                    if (sync_chain_ok) {
                        if (!head_synced) {
                            ops_->sync(parts_[(size_t) head_dev_].L);
                        }
                    } else {
                        sync_all();
                    }
                }
                if (fused_snap) {
                    parts_[0].f.snap_prev = nullptr;
                    rp_t r;
                    r.pos = len0 + done - 1;
                    save_tails(seq, r.pos, r.tails);
                    r.state.resize(1);
                    r.dev_state.reserve(1);
                    r.dev_state.push_back(std::move(fused_snap));
                    const int32_t id = next_rp_++;
                    rps_[id]         = std::move(r);
                    res.snaps.push_back(q4::restore_point{id, len0 + done - 1, rp_bytes_at(len0 + done - 1)});
                    ++snap_i;
                } else if (snap_i < opt.snap_at.size() && len0 + done == opt.snap_at[snap_i]) {
                    res.snaps.push_back(rp_take(seq));
                    ++snap_i;
                }
                if (opt.progress && !opt.progress(done, in.n) && done < in.n) {
                    break;
                }
            }
            if (sync_chain_ok && done == in.n) {
                if (!head_synced) {
                    ops_->sync(parts_[(size_t) head_dev_].L);
                }
            } else if (!(is_wsl2_sycl_ && n_dev_ == 1 && wsl_step_synced && tap_ids_.empty())) {
                sync_all();
            }
        } catch (...) {
            if (pipeline_faulted_ || S.invalidated) {
                S.invalidated = true;
                S.cells.clear();
                windows_.invalidate(seq);
            }
            for (const q4::restore_point & r : res.snaps) {
                rp_free(r.id);
            }
            throw;
        }
        if (res.n_done != in.n) {
            reset_clock(seq);
        }
        pages_->truncate(seq, S.cells.size());
        upload_pages(false);
        if (opt.verify_window && res.n_done == in.n) {
            windows_.publish(seq, len0, len0 + in.n, win_commit_used ? win_commit_keep : 0);
        }
        if (res.n_done == in.n && opt.argmax_out != nullptr && want_argmax) {
            *opt.argmax_out = std::move(argmax_rows);
        }
        if (res.n_done == in.n && opt.logits_out != nullptr) {
            if (opt.logits == q4::logits_mode::none) {
                opt.logits_out->clear();
            } else if (top_live) {
                opt.logits_out->clear();
                const size_t n_rows = top_host_.size() / (Q4A_ROW_K + 1);
                opt.top_out->resize(n_rows * (size_t) opt.top_k);
                for (size_t r = 0; r < n_rows; ++r) {
                    for (int32_t j = 0; j < opt.top_k; ++j) {
                        const q4a_top & t                              = top_host_[r * (Q4A_ROW_K + 1) + (size_t) j];
                        (*opt.top_out)[r * (size_t) opt.top_k + (size_t) j] = q4::top_logit{ t.v, t.id };
                    }
                }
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
        save_tails(seq, len, r.tails);
        r.state.resize((size_t) n_dev_);
        r.dev_state.reserve((size_t) n_dev_);
        const uint64_t keep = std::max<uint64_t>(opt_.vram_reserve, 512ull << 20);
        const auto     knobs = q4_mem_knobs_env();
        for (int d = 0; d < n_dev_; ++d) {
            const dev_part & pt = parts_[(size_t) d];
            // Own each allocation before queueing its copy: a later copy or insertion can throw.
            r.dev_state.emplace_back(nullptr, slot_deleter{ops_.get(), pt.dev});
            auto & slot = r.dev_state.back();
            if (pt.di.backend == "cuda" && !pt.di.integrated && !knobs.cap_for(pt.dev) && pt.sl.slot_bytes > 0) {
                const uint64_t avail = ops_->info(pt.dev).mem_free;
                if (avail >= keep && avail - keep >= pt.sl.slot_bytes) {
                    try {
                        slot.reset(ops_->alloc(pt.dev, (size_t) pt.sl.slot_bytes, q4_mem::device));
                    } catch (const q4::error &) {
                        // Available memory can change between the probe and the allocation. Use host storage.
                    }
                }
            }
            if (slot) {
                ops_->copy(pt.L, slot.get(), slot_ptr(pt, seq), (size_t) pt.sl.slot_bytes);
            } else {
                r.state[(size_t) d].resize((size_t) pt.sl.slot_bytes);
                ops_->copy(pt.L, r.state[(size_t) d].data(), slot_ptr(pt, seq), (size_t) pt.sl.slot_bytes);
            }
        }
        const int32_t id = next_rp_++;
        rps_[id]         = std::move(r);
        q4::restore_point p;
        p.id    = id;
        p.pos   = len;
        p.bytes = rp_bytes_at(len);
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
        windows_.invalidate(seq);
        load_tails(seq, it->second.pos, it->second.tails.data());
        for (int d = 0; d < n_dev_; ++d) {
            const dev_part & pt = parts_[(size_t) d];
            if ((size_t) d < it->second.dev_state.size() && it->second.dev_state[(size_t) d] != nullptr) {
                ops_->copy(pt.L, slot_ptr(pt, seq), it->second.dev_state[(size_t) d].get(), (size_t) pt.sl.slot_bytes);
            } else {
                ops_->copy(pt.L, slot_ptr(pt, seq), it->second.state[(size_t) d].data(), (size_t) pt.sl.slot_bytes);
            }
        }
        if (!it->second.pool) {
            const int64_t        pos = it->second.pos;
            const int64_t        kp  = (int64_t) m_.hp().kpool;
            const int64_t        r   = kp > 0 ? pos % kp : 0;
            std::vector<int32_t> qsa = attn_layers_;
            qsa.insert(qsa.end(), mtp_layers_.begin(), mtp_layers_.end());
            for (int32_t il : qsa) {
                if (!plan_.dev.layers[(size_t) il].qsa) {
                    continue;
                }
                const dev_part & pt = owner_of(il);
                if (pt.sl.pool[(size_t) il] == q4_none) {
                    throw error("GPU backend: the state block has no room for layer " + std::to_string(il) +
                                "'s unfinished pool");
                }
                if (r > 0) {
                    const uint64_t rb = kraw_row_bytes();
                    ops_->copy(pt.L, slot_ptr(pt, seq) + pt.sl.pool[(size_t) il],
                               kraw_ptr(pt, seq, il) + (uint64_t) (pos - r) * rb, (size_t) ((uint64_t) r * rb));
                }
            }
        }
        S.cells.truncate(it->second.pos);
        if (mixed_) {
            mixed_->truncate(it->second.pos);
        }
        reset_clock(seq);
        pages_->truncate(seq, it->second.pos);
        upload_pages(false);
    }

    void window_keep(int32_t seq, int64_t len) override {
        check_seq(seq);
        const auto w = windows_.consume(seq, len, seqs_[(size_t) seq].cells.size());
        const int64_t len0 = w.start;
        if (len == w.end) {
            return;
        }
        if (len != w.committed) {
            const int64_t snap = len - len0 - 1;
            for (const dev_part & pt : parts_) {
                ops_->copy(pt.L, slot_ptr(pt, seq),
                           windows_.base(pt.win_storage, pt.sl.slot_bytes, seq) + (uint64_t) snap * pt.sl.slot_bytes,
                           (size_t) pt.sl.slot_bytes);
            }
            const int64_t kp = (int64_t) m_.hp().kpool;
            const int64_t r  = kp > 0 ? len % kp : 0;
            if (r > 0) {
                const uint64_t rb      = kraw_row_bytes();
                auto           fix_qsa = [&](int32_t il) {
                    if (!plan_.dev.layers[(size_t) il].qsa) {
                        return;
                    }
                    const dev_part & pt = owner_of(il);
                    if (pt.sl.pool[(size_t) il] == q4_none) {
                        throw error("GPU backend: the state block has no room for layer " + std::to_string(il) +
                                    "'s unfinished pool");
                    }
                    ops_->copy(pt.L, slot_ptr(pt, seq) + pt.sl.pool[(size_t) il],
                               kraw_ptr(pt, seq, il) + (uint64_t) (len - r) * rb, (size_t) ((uint64_t) r * rb));
                };
                for (int32_t il : attn_layers_) {
                    fix_qsa(il);
                }
                for (int32_t il : mtp_layers_) {
                    fix_qsa(il);
                }
            }
        }
        reset_clock(seq);
        seqs_[(size_t) seq].cells.truncate(len);
        if (mixed_) {
            mixed_->truncate(len);
        }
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

    uint64_t rp_bytes_at(int64_t n) const override { return total_slot_bytes_ + tail_bytes(n); }

    void rp_write(int32_t rp, std::vector<uint8_t> & out) const override {
        const auto it = rps_.find(rp);
        if (it == rps_.end()) {
            throw error("no restore point " + std::to_string(rp));
        }
        const rp_t & r = it->second;
        std::vector<std::vector<uint8_t>> tmp_host((size_t) n_dev_);
        auto host_state = [&](int d) -> const std::vector<uint8_t> & {
            if (!r.state[(size_t) d].empty()) {
                return r.state[(size_t) d];
            }
            if (tmp_host[(size_t) d].empty() && (size_t) d < r.dev_state.size() && r.dev_state[(size_t) d] != nullptr) {
                const dev_part & pt = parts_[(size_t) d];
                tmp_host[(size_t) d].resize((size_t) pt.sl.slot_bytes);
                ops_->copy(pt.L, tmp_host[(size_t) d].data(), r.dev_state[(size_t) d].get(), (size_t) pt.sl.slot_bytes);
                ops_->sync(pt.L);
            }
            return tmp_host[(size_t) d];
        };
        st_writer    w{out};
        w.u32(k_fixed_magic);
        put_version(w, k_fixed_version);
        put_geometry(w);
        w.u64((uint64_t) r.pos);
        w.u32((uint32_t) gdn_layers_.size());
        for (int32_t il : gdn_layers_) {
            const dev_part & pt = owner_of(il);
            put_slot_bytes(w, host_state(pt.dev), pt.sl.conv[(size_t) il], m_.hp().gdn_conv_state_floats());
            put_slot_bytes(w, host_state(pt.dev), pt.sl.ssm[(size_t) il], m_.hp().gdn_ssm_state_floats());
        }
        if (ple_dev_ >= 0) {
            const dev_part & pt = parts_[(size_t) ple_dev_];
            put_slot_bytes(w, host_state(pt.dev), pt.sl.ple_hist, m_.hp().ple_state_floats());
        } else {
            w.u64(0);
        }
        {
            const dev_part & pt = parts_[(size_t) head_dev_];
            put_slot_bytes(w, host_state(pt.dev), pt.sl.last_h, m_.hp().hc_dim());
        }
        w.bytes(r.tails.data(), r.tails.size());
    }

    q4::restore_point rp_read(const uint8_t * data, size_t n) override {
        if (data == nullptr) {
            throw error("restore point: no data");
        }
        const q4::hparams & hp = m_.hp();
        st_reader           r{data, n, 0, "restore point"};
        if (r.u32() != k_fixed_magic) {
            throw error("restore point: not a restore point of this engine");
        }
        if (!match_version(r, k_fixed_version)) {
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
        p.pool = false;
        p.state.resize((size_t) n_dev_);
        for (int d = 0; d < n_dev_; ++d) {
            p.state[(size_t) d].assign((size_t) parts_[(size_t) d].sl.slot_bytes, 0);
        }
        if ((int64_t) r.u32() != (int64_t) gdn_layers_.size()) {
            throw error("restore point: unexpected number of linear-attention layers");
        }
        for (int32_t il : gdn_layers_) {
            const dev_part & pt = owner_of(il);
            take_slot_bytes(r, p.state[(size_t) pt.dev], pt.sl.conv[(size_t) il], hp.gdn_conv_state_floats());
            take_slot_bytes(r, p.state[(size_t) pt.dev], pt.sl.ssm[(size_t) il], hp.gdn_ssm_state_floats());
        }
        if (ple_dev_ >= 0) {
            const dev_part & pt = parts_[(size_t) ple_dev_];
            take_slot_bytes(r, p.state[(size_t) pt.dev], pt.sl.ple_hist, hp.ple_state_floats());
        } else {
            if (r.u64() != 0) {
                throw error("restore point: unexpected PLE history size");
            }
        }
        {
            const dev_part & pt = parts_[(size_t) head_dev_];
            take_slot_bytes(r, p.state[(size_t) pt.dev], pt.sl.last_h, hp.hc_dim());
        }
        const size_t bytes = (size_t) tail_bytes(pos);
        const auto * tails = r.take(bytes);
        r.expect_end();
        p.tails.assign(tails, tails + bytes);
        const int32_t id = next_rp_++;
        rps_[id]         = std::move(p);
        return q4::restore_point{id, pos, rp_bytes_at(pos)};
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
        drop_graphs();
        for (dev_part & pt : parts_) {
            for (void * p : pt.taps_dev) {
                ops_->release(pt.dev, p, q4_mem::device);
            }
            pt.taps_dev.clear();
            pt.f.tap_layers.clear();
            pt.f.tap_rows.clear();
            pt.f.tap_mixed = false;
        }
        mixed_.reset();
        tap_ids_ = layers;
        for (int32_t il : layers) {
            dev_part & pt = owner_of_mut(il);
            void *     p  = ops_->alloc(pt.dev, sizeof(float) * (size_t) Tc_ * info_.n_embd, q4_mem::device);
            pt.taps_dev.push_back(p);
            pt.f.tap_layers.push_back(il);
            pt.f.tap_rows.push_back(static_cast<float *>(p));
        }
        taps_.clear();
        if (!layers.empty()) {
            taps_.resize((size_t) n_s_);
        }
        return true;
    }

    bool dflash_taps() override {
        if (n_s_ != 1 || info_.n_embd != 2048 || m_.hp().n_layer <= 36 || seqs_[0].cells.size() != 0) {
            return false;
        }
        auto history = std::make_unique<q4::mixed_history>(info_.n_embd);
        tap_layers({20, 24, 28, 32, 36});
        taps_.clear();
        mixed_ = std::move(history);
        for (dev_part & pt : parts_) {
            pt.f.tap_mixed = true;
        }
        return true;
    }

    bool dflash_read(int32_t seq, int64_t first, std::vector<float> & out) override {
        check_seq(seq);
        out.clear();
        return mixed_ && mixed_->read(first, seqs_[(size_t) seq].cells.size(), out);
    }

    ::q4_dev_ops * dev_ops(int & dev_out) override {
        const int target_dev = relocated_head_ ? lm_head_dev_ : head_dev_;
        if (!ops_ || target_dev < 0 || (size_t) target_dev >= parts_.size()) {
            dev_out = 0;
            return nullptr;
        }
        dev_out = parts_[(size_t) target_dev].dev;
        return ops_.get();
    }

#if defined(_WIN32)
    void win_idle_keepalive() override {
        if (ops_ && !pipeline_faulted_) {
            (void) win_d0_ka_.pulse(*ops_);
        }
    }
#endif

    bool tap_read(int32_t seq, std::vector<float> & out) override {
        check_seq(seq);
        out.clear();
        if (tap_ids_.empty() || mixed_) {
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

    // Runs entirely on head_dev_ (where last_h, MTP block, and output head live) with zero peer hops.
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
        dev_part &    hp_dev = parts_[(size_t) head_dev_];
        seq_t &       S      = seqs_[(size_t) seq];
        const int64_t len    = S.cells.size();
        const int64_t V      = info_.n_vocab;
        // Temporary MTP writes must not lap the retained rows of the committed prefix.
        if (hp_dev.kl.ring_cells) {
            n_max = std::min(n_max, 128);
        }
        n_max                = (int32_t) std::min<int64_t>(n_max, info_.n_ctx - len);
        if (n_max <= 0 || !pages_->reserve(seq, len + n_max)) {
            return 0;
        }
        spare_kv_sync();
        upload_pages_dev(hp_dev, false);
        const uint64_t pool_off = hp_dev.sl.pool.size() > m_.hp().n_layer ? hp_dev.sl.pool[m_.hp().n_layer] : q4_none;
        const size_t   pool_bytes =
            pool_off != q4_none ? (size_t) ((uint64_t) m_.hp().kpool *
                                            q4_kv_row_bytes(kv_type_, (int32_t) m_.hp().indexer_head_size))
                                : 0;
        uint8_t * const slot_pool_save = mtp_pool_save_for(seq);
        uint8_t * const slot_draft_buf = draft_buf_for(seq);
        uint8_t * const slot_draft_pin = draft_pin_for(seq);
        if (pool_bytes > 0) {
            ops_->copy(hp_dev.L, slot_pool_save, slot_ptr(hp_dev, seq) + pool_off, pool_bytes);
        }
        const auto put_back = [&]() {
            if (pool_bytes > 0) {
                ops_->copy(hp_dev.L, slot_ptr(hp_dev, seq) + pool_off, slot_pool_save, pool_bytes);
            }
            reset_clock(seq, true);
            S.cells.truncate(len);
            pages_->truncate(seq, len);
            upload_pages(false);
        };
        const int32_t v_draft = choose_draft_vocab(S, last, (int32_t) V);
        struct draft_vocab_guard {
            int32_t & field;
            explicit draft_vocab_guard(int32_t & f, int32_t v) : field(f) { field = v; }
            ~draft_vocab_guard() { field = 0; }
        } dvg(hp_dev.f.draft_vocab, v_draft < (int32_t) V ? v_draft : 0);
        try {
            float *        h0 = q4_dev_mtp_h(hp_dev.f, 0);
            const uint64_t D  = m_.hp().hc_dim();
            ops_->copy(hp_dev.L, h0, slot_ptr(hp_dev, seq) + hp_dev.sl.last_h, (size_t) D * sizeof(float));
            int32_t tok = last;
            hp_dev.f.rec = hp_dev.rec_slots[0];
            for (int32_t i = 0; i < n_max; ++i) {
                q4_step_input si;
                si.T          = 1;
                si.tokens     = &tok;
                si.n_out      = 1;
                si.slot       = seq;
                si.flags      = opt_.repeatable ? q4_step_repeatable : 0;
                uint8_t *     rec            = host_rec(0);
                const bool    skip_ple_draft = builder_->layout().dims.ple;
                const bool    compact_draft  = (n_dev_ == 1);
                const q4_step st             = builder_->build(S.cells, si, rec, skip_ple_draft, compact_draft);
                upload_step_record(hp_dev, st, rec, hp_dev.L, hp_dev.rec_slots[0], skip_ple_draft);
                const auto t_step = std::chrono::steady_clock::now();
                q4a_head ha{};
                ha.logits  = hp_dev.f.logits;
                ha.n_vocab = v_draft;
                ha.k       = Q4A_DRAFT_K;
                ha.p_min   = p_min;
                ha.i       = 0;
                ha.n_max   = 1;
                ha.stop    = reinterpret_cast<int32_t *>(slot_draft_buf);
                ha.tokens  = reinterpret_cast<int32_t *>(slot_draft_buf + 16);
                ha.p_top   = reinterpret_cast<float *>(slot_draft_buf + 32);
                ha.scratch = reinterpret_cast<q4a_top *>(slot_draft_buf + 128);
                if (!run_mtp_step(hp_dev, st, i & 1, &ha)) {
                    ops_->fill(hp_dev.L, slot_draft_buf, 0, sizeof(int32_t));
                    ops_->draft_pick(hp_dev.L, ha);
                }
                // Overlap host PLE decode for this token while the GPU runs the MTP draft step.
                if (skip_ple_draft) {
                    builder_->predecode_last_ple();
                }
                uint8_t    res_h[48];
                const bool fast_mtp_read = is_wsl2_sycl_ && swap_on_ && !use_paused_ && tiers_ && tiers_->n_ram() > 0 &&
                                           sel_pin_ != nullptr && slot_draft_pin != nullptr && !lend_check_ &&
                                           !hp_dev.scratch_out && m_.hp().n_layer < m_.hp().n_layer_all;
                if (fast_mtp_read) {
                    const int64_t k0     = m_.hp().n_expert_used.empty() ? 1 : m_.hp().n_expert_used[0];
                    const size_t  il_mtp = (size_t) m_.hp().n_layer;
                    small_scope   layout(hp_dev, true);
                    int32_t * const log_mtp =
                        q4_dev_forward_sel_log(hp_dev.f) + il_mtp * q4_sel_log_rows * (size_t) k0;
                    ops_->copy(hp_dev.L, slot_draft_pin, slot_draft_buf, sizeof(res_h));
                    ops_->copy(hp_dev.L, sel_pin_, log_mtp, (size_t) k0 * sizeof(int32_t));
                    ops_->sync(hp_dev.L);
                    ops_->fill(hp_dev.L, log_mtp, 0xff, (size_t) k0 * sizeof(int32_t));
                    std::memcpy(res_h, slot_draft_pin, sizeof(res_h));
                    const double took =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_step).count();
                    lane_note(1, 1, took);
                    use_step_mtp(hp_dev, took);
                } else {
                    uint8_t * const draft_pin_else = draft_pin_for(st.slot);
                    if (draft_pin_else != nullptr) {
                        ops_->copy(hp_dev.L, draft_pin_else, slot_draft_buf, sizeof(res_h));
                        ops_->sync(hp_dev.L);
                        std::memcpy(res_h, draft_pin_else, sizeof(res_h));
                    } else {
                        ops_->copy(hp_dev.L, res_h, slot_draft_buf, sizeof(res_h));
                    }
                    {
                        // the drafter block's picks count as use too (its experts are placed like the trunk's)
                        const double took =
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_step).count();
                        lane_note(1, 1, took);
                        use_step(1, took);
                    }
                }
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
    struct dev_part {
        int                   dev = 0;
        q4_dev_info           di;
        q4_launch             L;
        int32_t               il0 = 0, il1 = 0;
        bool                  has_head = false;
        bool                  has_mtp  = false;
        bool                  has_ple  = false;
        bool                  has_attn = false;
        q4_state_layout       sl;
        q4_kv_layout          kl;
        q4_fwd                f;
        uint8_t *             win_storage = nullptr;
        std::vector<uint64_t> kraw_off;
        uint64_t              kraw_slot = 0;
        uint64_t              kraw_need = 0;
        std::vector<uint8_t *> rec_slots;
        std::vector<float *>   hop_in;
        std::vector<float *>   hop_out;
        bool                   hop_out_pinned = false;
        int32_t                head_r0        = 0;
        int32_t                head_nr        = 0;
        float *                head_cur         = nullptr;
        float *                head_logits      = nullptr;
        float *                head_arg_dev     = nullptr;
        void *                 head_top_scratch    = nullptr;
        q4a_top *              head_top_out        = nullptr;
        void *                 head_argmax_scratch = nullptr;
        int32_t *              head_argmax_out     = nullptr;
        q4_wdesc               head_w{};
        float *               abl_dev = nullptr;
        std::vector<void *>   allocs;
        uint64_t              alloc_bytes   = 0;
        uint64_t              kv_vram_bytes = 0;
        uint64_t              kv_ram_bytes  = 0;
        std::vector<void *>   taps_dev;
        std::map<uint64_t, int> graphs_map;
        uint64_t              fitq_gen    = 0;
        uint64_t              scratch_gen = 0;
        bool                  graphs = false;
        uint64_t              whole_steps = 0, eager_steps = 0;
        uint64_t              pages_ver = ~(uint64_t) 0;
        // a second, small set of scratch for steps of up to q4_sel_log_rows inputs (lending: the full set is then
        // idle between prompt chunks); small_i32 / t_small are what run with it (small_scope swaps them in)
        std::vector<float *>  small_buf;
        int32_t *             small_i32 = nullptr;
        int32_t               t_small   = 0;
        std::vector<int>      scratch_blocks;      // the full set's memory as spare blocks of the tiers
        std::vector<std::pair<int, uint64_t>> scratch_at;  // ... each one's buffer and byte offset in it
        bool                  scratch_out = true;  // ... not lent now
        std::vector<int>      kv_block;            // [page]: the page's spare block, -1: none
    };

    struct seq_t {
        bool                 used        = false;
        bool                 invalidated = false;
        q4_cells             cells;
        std::vector<int32_t> recent_toks;
        size_t               recent_pos  = 0;
        int32_t              draft_vocab = 0;
        int32_t              miss_floor  = 0;
        int32_t              hit_streak  = 0;
        int32_t              miss_streak = 0;
    };
    struct slot_deleter {
        q4_dev_ops * ops;
        int          dev;
        void operator()(void * p) const noexcept {
            try {
                ops->release(dev, p, q4_mem::device);
            } catch (...) {
            }
        }
    };
    struct rp_t {
        std::vector<uint8_t> tails;
        int64_t                           pos  = 0;
        bool                              pool = true;
        std::vector<std::vector<uint8_t>> state;      // per device (host fallback or rp_read)
        std::vector<std::unique_ptr<void, slot_deleter>> dev_state;  // empty for deserialized points
    };

    void sync_all() const {
        for (const dev_part & pt : parts_) {
            ops_->sync(pt.L);
        }
    }

    void sync_all_noexcept() const noexcept {
        if (!ops_) return;
        for (const dev_part & pt : parts_) {
            try {
                ops_->sync(pt.L);
            } catch (...) {
            }
        }
    }

    const dev_part & owner_of(int32_t il) const {
        const int d = (size_t) il < plan_.layer_dev.size() ? plan_.layer_dev[(size_t) il] : 0;
        return parts_[(size_t) d];
    }

    dev_part & owner_of_mut(int32_t il) {
        const int d = (size_t) il < plan_.layer_dev.size() ? plan_.layer_dev[(size_t) il] : 0;
        return parts_[(size_t) d];
    }

    const float * tap_dev_ptr(const dev_part & pt, int32_t il) const {
        for (size_t i = 0; i < pt.f.tap_layers.size(); ++i) {
            if (pt.f.tap_layers[i] == il) {
                return pt.f.tap_rows[i];
            }
        }
        throw error("GPU backend: tap buffer missing for layer " + std::to_string(il));
    }

    // The fast decode attention scans a context in partial slots, launching `slots * nkv` work-groups per token.
    // Below or at 80 units (or with scaling off): one block (64 slots). Above 80 units: scales in whole blocks of
    // 64 (up to 4 blocks = 256 slots) via q4_gpu_caps::attn_slots(min_nkv) so 82..132-unit GPUs keep 64 slots
    // (128 WGs at nkv=2), 170-unit GPUs take 128 slots (256 WGs), and 304-unit GPUs take 192 slots (384 WGs).
    int32_t dev_attn_slots(const q4_dev_info & di) const {
        const q4::hparams & hp      = m_.hp();
        int32_t             min_nkv = 0;
        for (uint32_t il = 0; il < hp.n_layer && il < hp.n_head_kv.size(); ++il) {
            if (il < hp.is_recr.size() && hp.is_recr[il]) {
                continue;
            }
            const int32_t h = (int32_t) hp.n_head_kv[il];
            if (h > 0 && (min_nkv == 0 || h < min_nkv)) {
                min_nkv = h;
            }
        }
        return di.caps.attn_slots(min_nkv > 0 ? min_nkv : 1, q4a_attn_slots);
    }

    // the second, small set of scratch a lending backend keeps for short steps (0 when it does not lend)
    uint64_t small_set_bytes(bool has_mtp, bool has_ple, int32_t attn_slots) const {
        if (!lend_on_ || Tc_ <= q4_sel_log_rows) {
            return 0;
        }
        uint64_t n = sizeof(int32_t) * (uint64_t) q4_dev_forward_ints(m_, q4_sel_log_rows, opt_.n_ctx) + 256;
        for (uint64_t x : q4_dev_forward_bufs(m_, q4_sel_log_rows, opt_.n_ctx, has_mtp, has_ple, attn_slots)) {
            n += 4 * x + 256;
        }
        return n;
    }

    // The prompt workspace of a device (q4_dev_tc_budget), when this start can run a prompt-sized tensor-core step on
    // it: a CUDA or HIP device, a chunk above 8 inputs, the batched prompt path on, not exact mode.
    q4_tc_budget tc_need(bool is_head, bool has_mtp, const q4_dev_info & di) const {
        if ((di.backend != "cuda" && di.backend != "hip") || Tc_ <= 8 || opt_.repeatable || prefill_ == 0) {
            return {};
        }
        if (di.backend == "cuda" && di.cc > 0 && di.cc < 70) {
            return {};  // Pascal has no tensor cores; reserve_tc allocates nothing
        }
        if (const char * e = std::getenv("MAYA_Q4_GPU_GEMMTC")) {
            if (std::atoi(e) == 0) {
                return {};
            }
        }
        return q4_dev_tc_budget(m_, Tc_, opt_.n_ctx, is_head, has_mtp);
    }

    uint64_t dev_base_fixed(int d, uint64_t rec_bytes) const {
        const q4::hparams & hp = m_.hp();
        const uint64_t      T  = (uint64_t) Tc_;
        const uint64_t      k0 = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const bool          is_head = d == head_dev_;
        const bool          has_mtp = mtp_ && is_head;
        uint64_t            fixed   = rec_bytes * (uint64_t) pipe_slots_ +
                           4 * (uint64_t) q4_dev_forward_ints(m_, Tc_, opt_.n_ctx) + 4 * T * k0;
        if (is_head) {
            fixed += 4 * std::min<uint64_t>(64, T) * hp.n_vocab;
        }
        if (d > 0 && hop_cap_ > 0) {
            fixed += (uint64_t) pipe_slots_ * (uint64_t) hop_cap_ * (uint64_t) hp.hc_dim() * sizeof(float);
        }
        if (d + 1 < n_dev_ && hop_cap_ > 0 && parts_[(size_t) d].di.backend == "hip" &&
            !parts_[(size_t) d].di.integrated) {
            fixed += (uint64_t) pipe_slots_ * (uint64_t) hop_cap_ * (uint64_t) hp.hc_dim() * sizeof(float);
        }
        const int32_t attn_slots = dev_attn_slots(parts_[(size_t) d].di);
        for (uint64_t x : q4_dev_forward_bufs(m_, Tc_, opt_.n_ctx, has_mtp, true, attn_slots)) {
            fixed += 4 * x + 256;
        }
        fixed += small_set_bytes(has_mtp, true, attn_slots);
        if (fast_mask_ != 0) {
            fixed += 4 * fast_scratch_floats(hp, Tc_, (int64_t) k0) + 256;
        }
        if (m_.file().is_fitq()) {
            fixed += 4 * fitq_scratch_floats(hp, Tc_, (int64_t) k0, &parts_[(size_t) d].di.caps) + 256;
        }
        fixed += tc_need(is_head, has_mtp, parts_[(size_t) d].di).bytes();
        fixed += (64ull << 20);
        return fixed;
    }

    q4_kv_layout plan_kv(int32_t first, int32_t end, bool mtp) const {
        if (!opt_.kv_override && !opt_.kv_resident) {
            return q4_plan_kv(m_.hp(), first, end, mtp, kv_type_);
        }
        const q4::kv_config q8{q4::kv_format::q8, q4::kv_format::q8};
        return q4_plan_kv(m_.hp(), first, end, mtp, opt_.kv_override.value_or(q8), opt_.n_ctx, Tc_, opt_.kv_resident);
    }

    q4_mem_need dev_need(const dev_part & pt, uint64_t rec_bytes, uint64_t kv_bytes) const {
        const q4::hparams & hp = m_.hp();
        const uint64_t      T  = (uint64_t) Tc_;
        const uint64_t      k0 = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        q4_mem_need         n;
        n.n_ctx          = opt_.n_ctx;
        n.kv             = kv_bytes;
        n.kv_page_bytes  = pt.has_attn ? pt.kl.page_bytes : 0;
        n.kv_page_cells  = pt.kl.page_cells > 0 ? pt.kl.page_cells : 256;
        n.kv_total_pages = pt.has_attn ? (int32_t) ((int64_t) n_s_ * max_pg_) : 0;
        n.kraw           = pt.kraw_need;
        n.t_cap          = Tc_;
        n.n_seq = std::max<int32_t>(1, n_s_);
        n.chunk_reads = prefill_ != 0 && !opt_.repeatable && q4_dev_forward_tables_batched(m_);
        const uint64_t win_bytes = windows_.bytes(pt.sl.slot_bytes);
        n.fixed = rec_bytes * (uint64_t) pipe_slots_ + (pt.sl.slot_bytes + pt.kl.clock_slot_bytes + pt.kl.ring_slot_bytes) * n_s_ + win_bytes +
                  (pt.has_attn ? 4 * (uint64_t) n_s_ * (uint64_t) max_pg_ : 0) +
                  4 * (uint64_t) q4_dev_forward_ints(m_, Tc_, opt_.n_ctx) +
                  (pt.has_attn ? 12 * (uint64_t) n_s_ * (uint64_t) opt_.n_ctx : 0) + 4 * T * k0 +
                  (pt.has_head ? 4 * std::min<uint64_t>(64, T) * hp.n_vocab : 0);
        if (pt.dev > 0 && hop_cap_ > 0) {
            n.fixed += (uint64_t) pipe_slots_ * (uint64_t) hop_cap_ * (uint64_t) hp.hc_dim() * sizeof(float);
        }
        if (pt.dev + 1 < n_dev_ && hop_cap_ > 0 && pt.di.backend == "hip" && !pt.di.integrated) {
            n.fixed += (uint64_t) pipe_slots_ * (uint64_t) hop_cap_ * (uint64_t) hp.hc_dim() * sizeof(float);
        }
        const int32_t attn_slots = dev_attn_slots(pt.di);
        for (uint64_t x : q4_dev_forward_bufs(m_, Tc_, opt_.n_ctx, pt.has_mtp, pt.has_ple, attn_slots)) {
            n.fixed += 4 * x + 256;
        }
        n.fixed += small_set_bytes(pt.has_mtp, pt.has_ple, attn_slots);
        n.fixed += pt.kraw_need;
        if (fast_mask_ != 0) {
            n.fixed += 4 * fast_scratch_floats(hp, Tc_, (int64_t) k0) + 256;
        }
        if (m_.file().is_fitq()) {
            n.fixed += 4 * fitq_scratch_floats(hp, Tc_, (int64_t) k0, &pt.di.caps) + 256;
        }
        n.fixed += tc_need(pt.has_head, pt.has_mtp, pt.di).bytes();
        n.fixed += (64ull << 20);
        return n;
    }

    // ---- state_io helpers ----------------------------------------------------------------------------------------

    // The v1 record stays byte-for-byte unchanged for legacy layouts. Extended
    // records identify the ordered formats even when the two spans have equal size.
    void put_version(st_writer & w, uint32_t version) const {
        // v2 encoded MTP with the trunk tiles. v3 stores independently writable draft rows.
        if (opt_.kv_override) {
            version = q4::kvarn_bits(opt_.kv_override->k) && !mtp_layers_.empty() ? 3 : 2;
        }
        w.u32(version);
        if (opt_.kv_override) {
            const auto & cfg = *opt_.kv_override;
            w.u32((uint32_t) cfg.k);
            w.u32((uint32_t) cfg.v);
            w.u32((uint32_t) cfg.tail);
            w.u32((uint32_t) cfg.fit_iters);
            w.u32(m_.hp().head_dim);
            for (const auto * layers : {&attn_layers_, &mtp_layers_}) {
                w.u32((uint32_t) layers->size());
                for (int32_t il : *layers) {
                    w.u32((uint32_t) il);
                    w.u32(m_.hp().n_head_kv[(size_t) il]);
                }
            }
        }
    }

    bool match_version(st_reader & r, uint32_t version) const {
        if (!opt_.kv_override) {
            return r.u32() == version;
        }
        std::vector<uint8_t> expected;
        st_writer w{expected};
        put_version(w, version);
        return std::memcmp(r.take(expected.size()), expected.data(), expected.size()) == 0;
    }

    uint64_t plane_bytes(int32_t il, int64_t n, bool value) const {
        if (!opt_.kv_override) {
            return (uint64_t) n * cell_kv_bytes(il);
        }
        const auto & cfg = owner_of(il).kl.formats[(size_t) il];
        const auto format = value ? cfg.v : cfg.k;
        const auto & hp = m_.hp();
        const auto type = format == q4::kv_format::q4_0 ? q4::T_Q4_0 : kv_type_;
        return q4::kv_plane_bytes(n, hp.n_head_kv[(size_t) il], hp.head_dim, q4::kvarn_bits(format),
                                  q4::row_bytes(type, hp.head_dim));
    }

    static uint8_t * ring_ptr(const dev_part & pt, int32_t seq) {
        return pt.f.ring + pt.kl.ring_slot_bytes * seq;
    }

    // Persist only live rows in layer order. Ring capacities and device splits
    // may differ when loading. Restore points carry these rows independently
    // because decoding beyond one revolution destroys the original FP16 data.
    template<class Visit>
    uint64_t visit_tails(int64_t n, Visit visit) const {
        if (!opt_.kv_override || n <= 0) {
            return 0;
        }
        uint64_t bytes = 0;
        for (const auto * layers : {&attn_layers_, &mtp_layers_}) {
            for (int32_t il : *layers) {
                const dev_part & pt = owner_of(il);
                const auto & l = pt.kl;
                const int64_t first = q4::kv_saved_first(l.formats[(size_t) il], n);
                if (first == n) {
                    continue;
                }
                const uint64_t row = uint64_t(m_.hp().head_dim) * m_.hp().n_head_kv[(size_t) il] * 2;
                for (uint64_t base : {l.ring_k_off[(size_t) il], l.ring_v_off[(size_t) il]}) {
                    q4::kv_ring_ranges(first, n, l.ring_cells, [&](uint64_t start, uint64_t count) {
                        visit(pt, base + start * row, bytes, count * row);
                        bytes += count * row;
                    });
                }
            }
        }
        return bytes;
    }

    uint64_t tail_bytes(int64_t n) const {
        return visit_tails(n, [](const dev_part &, uint64_t, uint64_t, uint64_t) {});
    }

    void save_tails(int32_t seq, int64_t n, std::vector<uint8_t> & out) const {
        const size_t at = out.size();
        out.resize(at + (size_t) tail_bytes(n));
        visit_tails(n, [&](const dev_part & pt, uint64_t off, uint64_t dst, uint64_t size) {
            ops_->copy(pt.L, out.data() + at + dst, ring_ptr(pt, seq) + off, (size_t) size);
        });
    }

    void load_tails(int32_t seq, int64_t n, const uint8_t * data) const {
        visit_tails(n, [&](const dev_part & pt, uint64_t off, uint64_t src, uint64_t size) {
            ops_->copy(pt.L, ring_ptr(pt, seq) + off, data + src, (size_t) size);
        });
    }

    uint64_t cell_kv_bytes(int32_t il) const {
        return (uint64_t) m_.hp().n_head_kv[(size_t) il] * q4::row_bytes(kv_type_, (int64_t) m_.hp().head_dim);
    }
    uint64_t kraw_row_bytes() const {
        return q4::row_bytes(kv_type_, (int64_t) m_.hp().indexer_head_size);
    }

    uint8_t * page_addr(const dev_part & pt, int32_t pg) const {
        return (pt.f.ram_pages != nullptr && pg >= pt.f.vram_pages)
                   ? pt.f.ram_pages + (uint64_t) (pg - pt.f.vram_pages) * pt.kl.page_bytes
                   : pt.f.pages + (uint64_t) pg * pt.kl.page_bytes;
    }

    uint8_t * page_ptr(const dev_part & pt, int32_t slot, int64_t cell) const {
        const int32_t pg = pages_->page(slot, cell);
        if (pg < 0) {
            throw error("GPU backend: a cell of the sequence has no KV page");
        }
        return page_addr(pt, pg);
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

    void put_floats(st_writer & w, const dev_part & pt, int32_t seq, uint64_t off, uint64_t count) const {
        w.u64(count);
        if (count == 0) {
            return;
        }
        if (off == q4_none) {
            throw error("GPU backend: the state block has no room for one of this model's buffers");
        }
        std::vector<uint8_t> h((size_t) (count * sizeof(float)));
        ops_->copy(pt.L, h.data(), slot_ptr(pt, seq) + off, h.size());
        w.bytes(h.data(), h.size());
    }

    static void put_slot_bytes(st_writer & w, const std::vector<uint8_t> & buf, uint64_t off, uint64_t count) {
        w.u64(count);
        if (count == 0) {
            return;
        }
        if (off == q4_none) {
            throw error("GPU backend: the state block has no room for one of this model's buffers");
        }
        w.bytes(buf.data() + off, (size_t) (count * sizeof(float)));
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
        const dev_part &    pt = owner_of(il);
        w.u64((uint64_t) hp.head_dim * hp.n_head_kv[(size_t) il]);
        put_kv(w, pt, seq, n, il, pt.kl.k_off[(size_t) il]);
        put_kv(w, pt, seq, n, il, pt.kl.v_off[(size_t) il]);
        if (plan_.dev.layers[(size_t) il].qsa) {
            put_kraw(w, pt, seq, n, il);
            put_kpool(w, pt, seq, n, il);
        } else {
            w.u64(0);
            w.u64(0);
        }
    }

    void put_kv(st_writer & w, const dev_part & pt, int32_t seq, int64_t n, int32_t il, uint64_t off) const {
        const q4::hparams &  hp = m_.hp();
        const bool value = off == pt.kl.v_off[(size_t) il];
        const int32_t        pc = pt.kl.page_cells;
        std::vector<uint8_t> h((size_t) plane_bytes(il, pc, value));
        w.u64((uint64_t) hp.head_dim * hp.n_head_kv[(size_t) il] * (uint64_t) n);
        for (int64_t c = 0; c < n; c += pc) {
            const int64_t k   = std::min<int64_t>(pc, n - c);
            const size_t  len = (size_t) plane_bytes(il, k, value);
            if (len) {
                ops_->copy(pt.L, h.data(), page_ptr(pt, seq, c) + off, len);
            }
            w.bytes(h.data(), len);
        }
    }

    void put_kraw(st_writer & w, const dev_part & pt, int32_t seq, int64_t n, int32_t il) const {
        const q4::hparams & hp = m_.hp();
        const uint64_t      rb = kraw_row_bytes();
        w.u64((uint64_t) n * hp.indexer_head_size);
        if (n == 0) {
            return;
        }
        if (pt.kraw_off[(size_t) il] == q4_none || pt.f.kraw == nullptr) {
            throw error("GPU backend: the device does not keep layer " + std::to_string(il) + "'s raw indexer keys");
        }
        std::vector<uint8_t> h((size_t) ((uint64_t) n * rb));
        ops_->copy(pt.L, h.data(), kraw_ptr(pt, seq, il), h.size());
        w.bytes(h.data(), h.size());
    }

    void put_kpool(st_writer & w, const dev_part & pt, int32_t seq, int64_t n, int32_t il) const {
        const q4::hparams &  hp  = m_.hp();
        const uint64_t       rb  = kraw_row_bytes();
        const int64_t        kp  = (int64_t) hp.kpool;
        const int64_t        np  = n / kp;
        const int64_t        ppp = (int64_t) pt.kl.page_cells / kp;
        std::vector<uint8_t> h((size_t) ((uint64_t) ppp * rb));
        w.u64((uint64_t) np * hp.indexer_head_size);
        for (int64_t p = 0; p < np; p += ppp) {
            const int64_t k   = std::min<int64_t>(ppp, np - p);
            const size_t  len = (size_t) ((uint64_t) k * rb);
            ops_->copy(pt.L, h.data(), page_ptr(pt, seq, p * kp) + pt.kl.kp_off[(size_t) il], len);
            w.bytes(h.data(), len);
        }
    }

    uint64_t mem_bytes(int64_t n, const std::vector<int32_t> & layers) const {
        const q4::hparams & hp = m_.hp();
        uint64_t            b  = 8 + (uint64_t) n * 16 + 4;
        for (int32_t il : layers) {
            b += 8;
            b += 8 + plane_bytes(il, n, false);
            b += 8 + plane_bytes(il, n, true);
            if (plan_.dev.layers[(size_t) il].qsa) {
                const uint64_t rb = kraw_row_bytes();
                b += 8 + (uint64_t) n * rb;
                b += 8 + (uint64_t) (n / (int64_t) hp.kpool) * rb;
            } else {
                b += 8 + 8;
            }
        }
        return b;
    }

    uint64_t state_bytes(int64_t n) const {
        const q4::hparams & hp = m_.hp();
        uint64_t            b  = 8 + 12 * 8 + 4;
        b += mem_bytes(n, attn_layers_) + tail_bytes(n);
        if (opt_.kv_override) {
            // Formats, tail, fit, head dimension, two layer counts, then (layer, heads).
            b += 7 * 4 + 8 * (attn_layers_.size() + mtp_layers_.size());
        }
        b += 4;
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
            const uint64_t nv = (uint64_t) n * (uint64_t) nkv;
            for (int which_kv = 0; which_kv < 2; ++which_kv) {
                if (r.u64() != nv) {
                    throw error(std::string(r.kind) + ": layer " + std::to_string(il) + "'s " +
                                (which_kv == 0 ? "K" : "V") + " has an unexpected size");
                }
                (which_kv == 0 ? m.k : m.v).push_back(r.take((size_t) plane_bytes(il, n, which_kv != 0)));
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
        if (!match_version(r, k_state_version)) {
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
        v.tails = r.take((size_t) tail_bytes(n));
        r.expect_end();
        return v;
    }

    void copy_up(const dev_part & pt, int32_t seq, uint64_t off, const void * src, uint64_t bytes) const {
        if (bytes == 0) {
            return;
        }
        if (off == q4_none) {
            throw error("GPU backend: the state block has no room for one of this model's buffers");
        }
        ops_->copy(pt.L, slot_ptr(pt, seq) + off, src, (size_t) bytes);
    }

    void put_kv_dev(const dev_part & pt, int32_t seq, const uint8_t * src, int64_t n, int32_t il, uint64_t off) const {
        const bool value = off == pt.kl.v_off[(size_t) il];
        const int32_t  pc = pt.kl.page_cells;
        for (int64_t c = 0; c < n; c += pc) {
            const int64_t k   = std::min<int64_t>(pc, n - c);
            const size_t  len = (size_t) plane_bytes(il, k, value);
            if (len) {
                ops_->copy(pt.L, page_ptr(pt, seq, c) + off, src + plane_bytes(il, c, value), len);
            }
        }
    }

    void put_pool_dev(const dev_part & pt, int32_t seq, const uint8_t * kraw, const uint8_t * kpool, int64_t n,
                      int32_t il) const {
        const q4::hparams & hp  = m_.hp();
        const uint64_t      rb  = kraw_row_bytes();
        const int64_t       kp  = (int64_t) hp.kpool;
        const int64_t       np  = n / kp;
        const int64_t       ppp = (int64_t) pt.kl.page_cells / kp;
        for (int64_t p = 0; p < np; p += ppp) {
            const int64_t k   = std::min<int64_t>(ppp, np - p);
            const size_t  len = (size_t) ((uint64_t) k * rb);
            ops_->copy(pt.L, page_ptr(pt, seq, p * kp) + pt.kl.kp_off[(size_t) il],
                       kpool + (size_t) ((uint64_t) p * rb), len);
        }
        const int64_t done = np * kp;
        if (done < n) {
            if (pt.sl.pool[(size_t) il] == q4_none) {
                throw error("GPU backend: the state block has no room for layer " + std::to_string(il) +
                            "'s unfinished pool");
            }
            ops_->copy(pt.L, slot_ptr(pt, seq) + pt.sl.pool[(size_t) il], kraw + (size_t) ((uint64_t) done * rb),
                       (size_t) ((uint64_t) (n - done) * rb));
        }
    }

    void apply_state(int32_t seq, const st_view & v) const {
        const q4::hparams & hp = m_.hp();
        for (size_t j = 0; j < attn_layers_.size(); ++j) {
            const int32_t    il = attn_layers_[j];
            const dev_part & pt = owner_of(il);
            put_kv_dev(pt, seq, v.trunk.k[j], v.n, il, pt.kl.k_off[(size_t) il]);
            put_kv_dev(pt, seq, v.trunk.v[j], v.n, il, pt.kl.v_off[(size_t) il]);
            if (plan_.dev.layers[(size_t) il].qsa) {
                put_pool_dev(pt, seq, v.trunk.kraw[j], v.trunk.kpool[j], v.n, il);
            }
        }
        for (size_t k = 0; k < gdn_layers_.size(); ++k) {
            const int32_t    il = gdn_layers_[k];
            const dev_part & pt = owner_of(il);
            copy_up(pt, seq, pt.sl.conv[(size_t) il], v.gdn[k].first, hp.gdn_conv_state_floats() * 4);
            copy_up(pt, seq, pt.sl.ssm[(size_t) il], v.gdn[k].second, hp.gdn_ssm_state_floats() * 4);
        }
        if (ple_dev_ >= 0) {
            const dev_part & pt = parts_[(size_t) ple_dev_];
            copy_up(pt, seq, pt.sl.ple_hist, v.ple, hp.ple_state_floats() * 4);
        }
        {
            const dev_part & pt = parts_[(size_t) head_dev_];
            copy_up(pt, seq, pt.sl.last_h, v.last, (uint64_t) hp.hc_dim() * 4);
        }
        if (mtp_) {
            const int32_t    il = mtp_layers_[0];
            const dev_part & pt = owner_of(il);
            put_kv_dev(pt, seq, v.mtp.k[0], v.n, il, pt.kl.k_off[(size_t) il]);
            put_kv_dev(pt, seq, v.mtp.v[0], v.n, il, pt.kl.v_off[(size_t) il]);
            if (plan_.dev.layers[(size_t) il].qsa) {
                put_pool_dev(pt, seq, v.mtp.kraw[0], v.mtp.kpool[0], v.n, il);
            }
        }
    }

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
            const dev_part & pt = owner_of(il);
            ops_->copy(pt.L, kraw_ptr(pt, seq, il), v.trunk.kraw[j], (size_t) ((uint64_t) v.n * rb));
        }
        if (mtp_ && plan_.dev.layers[(size_t) mtp_layers_[0]].qsa) {
            const dev_part & pt = owner_of(mtp_layers_[0]);
            ops_->copy(pt.L, kraw_ptr(pt, seq, mtp_layers_[0]), v.mtp.kraw[0], (size_t) ((uint64_t) v.n * rb));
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
            c.push(x);
        }
        return c;
    }

    static void take_slot_bytes(st_reader & r, std::vector<uint8_t> & state, uint64_t off, uint64_t count) {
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

    // ---- placement -----------------------------------------------------------------------------------------------

    std::vector<std::string> place(const q4_step_layout & lay, const std::vector<q4_dev_info> & dis, uint64_t extra) {
        const q4::hparams & hp    = m_.hp();
        const int64_t       k0    = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        q4_mem_knobs        knobs = q4_mem_knobs_env();
        if (opt_.kv_resident) {
            knobs.streaming = true;
            knobs.kv_ram = 1;
            knobs.kv_vram_ctx = -1;
        }
        const q4::os::memory_info mi = q4::os::query_memory();
        // Placement by use (q4_dev_tiers.h): without a profile named in the environment, the one this PC learned
        // for this model is read for the first placement and written back when the backend closes. It lives beside
        // the calibration store, under the name the setup gives it (the calibration tool's profile_path).
        swap_on_ = expert_swap_wanted();
        split_note_.clear();
        use_note_.clear();
        kv_lend_ver_ = ~(uint64_t) 0;
        bool own_profile = false;  // the profile is the one kept beside the store (not one named in the environment)
        if (swap_on_ && knobs.profile.empty() && knobs.profile_out.empty()) {
            const std::string pp = profile_beside_store();
            own_profile          = true;
            if (!pp.empty()) {
                knobs.profile_out = pp;
                if (profile_fits(pp, hp.n_expert)) {
                    knobs.profile = pp;
                }
            }
        }
        // What the start line says of the placement (only when an expert ends up outside VRAM, below).
        if (swap_on_) {
            use_note_ = !knobs.profile.empty()
                            ? "experts placed by the use this PC has seen and moved between VRAM and RAM as use shifts"
                        : !knobs.profile_out.empty()
                            ? "experts placed by position for this first start, then by use, and moved between VRAM "
                              "and RAM as use shifts"
                            : "experts placed by position and moved between VRAM and RAM as use shifts; no "
                              "calibration file is set, so the use is not kept and the next start places by position "
                              "again";
        } else if (opt_.repeatable) {
            use_note_ = "experts placed by position and not moved (exact mode has no placement by use)";
        } else {
            use_note_ = "experts placed by position and not moved (placement by use is switched off)";
        }

        // Determine per-device trunk layer counts.
        std::vector<int> layer_counts((size_t) n_dev_, 0);
        if (n_dev_ == 1) {
            layer_counts[0] = (int) hp.n_layer;
        } else if (!manual_counts_.empty()) {
            layer_counts = manual_counts_;
        } else {
            // Auto (or opt_.split proportions): dry-run weight plan to get layer_dev.
            q4w_options wo0;
            wo0.mtp     = mtp_;
            wo0.embd    = 0;
            wo0.backend = dis[0].backend;
            wo0.dense8  = q4_gpu_dense8_active(q4_gpu_dense8_env(), m_.file().is_fitq(), opt_.repeatable);
            if (!opt_.split.empty()) {
                wo0.split = opt_.split;
                const q4w_plan p_split = q4w_make_plan(m_, wo0);
                for (uint32_t il = 0; il < hp.n_layer; ++il) {
                    ++layer_counts[(size_t) p_split.layer_dev[il]];
                }
            } else {
                // Measure per-layer and head/MTP bytes once so auto split accounts for both VRAM and pipeline balance.
                const q4w_plan        p0 = q4w_make_plan(m_, wo0);
                uint64_t              head_mtp = 0;
                std::vector<uint64_t> lbytes(hp.n_layer, 0);
                for (const q4w_tensor & t : p0.tensors) {
                    if (t.kind == q4w_kind::host || t.t == m_.w().tok_embd) {
                        continue;
                    }
                    const uint64_t tb = align_up(t.bytes, 256);
                    if (t.layer < 0 || (uint32_t) t.layer >= hp.n_layer) {
                        head_mtp += tb;
                    } else {
                        lbytes[(size_t) t.layer] += tb;
                    }
                }
                // On homogeneous multi-GPU setups (matching unit count, memory, and capabilities) where an even
                // layer split fits within each device's reserved usable budget (weights + KV + fixed), prefer equal
                // layer counts so variable-bpw / dynamic-quant layers do not skew pipelined prefill across cards.
                bool same_dev = n_dev_ > 1 && dis[0].caps.hw_n_cu > 0;
                for (int d = 1; d < n_dev_ && same_dev; ++d) {
                    const q4_dev_info & a = dis[0];
                    const q4_dev_info & b = dis[(size_t) d];
                    if (b.caps.hw_n_cu != a.caps.hw_n_cu || b.mem_total != a.mem_total || b.cc != a.cc ||
                        b.warp != a.warp || b.mma_f16 != a.mma_f16 || b.dot_i8 != a.dot_i8) {
                        same_dev = false;
                    }
                }
                bool             even_fits = same_dev;
                std::vector<int> even_counts((size_t) n_dev_, 0);
                if (even_fits) {
                    const int base = (int) hp.n_layer / n_dev_;
                    const int rem  = (int) hp.n_layer - base * n_dev_;
                    // Put extra remainder layers on middle GPUs (keep GPU 0 and head_dev_ at base when rem < n_dev_ - 1).
                    int cur = 0;
                    for (int d = 0; d < n_dev_; ++d) {
                        const int extra_l        = (d > 0 && d <= rem) ? 1 : 0;
                        even_counts[(size_t) d]  = base + extra_l;
                        const int32_t il0        = cur;
                        const int32_t il1        = cur + even_counts[(size_t) d];
                        cur                      = il1;
                        const bool has_head_d    = (d == head_dev_);
                        const bool has_mtp_d     = mtp_ && has_head_d;
                        bool       has_attn_d    = has_mtp_d;
                        for (int32_t il = il0; il < il1; ++il) {
                            if (!hp.is_recr[(size_t) il]) {
                                has_attn_d = true;
                            }
                        }
                        const q4_state_layout sl_d = q4_plan_state(hp, il0, il1, has_head_d, has_mtp_d, kv_type_);
                        const q4_kv_layout    kl_d = plan_kv(il0, il1, has_mtp_d);
                        const uint64_t        kv_d =
                            has_attn_d ? kl_d.vram_per_slot(max_pg_) * n_s_ : 0;
                        uint64_t need = dev_base_fixed(d, lay.bytes) + sl_d.slot_bytes * (uint64_t) n_s_ + kv_d +
                                        (opt_.per_slot_verify ? windows_.bytes(sl_d.slot_bytes) : 0) +
                                        (has_head_d ? head_mtp : 0);
                        for (int32_t il = il0; il < il1; ++il) {
                            need += lbytes[(size_t) il];
                        }
                        const uint64_t u = q4_dev_usable(dis[(size_t) d], opt_.vram_reserve + extra, mi, knobs.cap_for(d));
                        if (need > u) {
                            even_fits = false;
                            break;
                        }
                    }
                }
                std::string hetero_split_note;
                if (even_fits) {
                    layer_counts = std::move(even_counts);
                } else {
                    // On heterogeneous CUDA/HIP/SYCL multi-GPU setups (e.g. RTX 3090 + RTX 5060 Ti, or
                    // integrated APU + discrete GPU), weight the layer split by each GPU's measured memory
                    // bandwidth and compute units (rather than free memory, which overloads large-RAM APUs
                    // or under-utilizes faster Lead GPUs), then cap each device to its VRAM-resident capacity
                    // when another GPU has free room and align boundaries so full-attention layers sit on the faster GPU.
                    bool                use_speed = (!same_dev && (dis[0].backend == "hip" || dis[0].backend == "cuda" ||
                                                                   dis[0].backend == "sycl"));
                    std::vector<double> spd((size_t) n_dev_, 0.0);
                    for (int d = 0; d < n_dev_ && use_speed; ++d) {
                        const double bw = dis[(size_t) d].measured_bw_gbps > 0.0
                                              ? dis[(size_t) d].measured_bw_gbps
                                              : (double) dis[(size_t) d].caps.mem_bw_gbps;
                        if (bw <= 0.0) {
                            use_speed = false;
                            break;
                        }
                        const double cu  = (double) std::max(1, dis[(size_t) d].caps.hw_n_cu > 0
                                                                    ? dis[(size_t) d].caps.hw_n_cu
                                                                    : dis[(size_t) d].n_cu);
                        const double clk = dis[(size_t) d].clock_khz > 0 ? (double) dis[(size_t) d].clock_khz : 2000000.0;
                        spd[(size_t) d]  = bw * std::pow(cu * clk, 0.25);
                    }
                    if (use_speed) {
                        std::vector<uint64_t> u_dev((size_t) n_dev_, 0);
                        for (int d = 0; d < n_dev_; ++d) {
                            u_dev[(size_t) d] =
                                q4_dev_usable(dis[(size_t) d], opt_.vram_reserve + extra, mi, knobs.cap_for(d));
                        }
                        auto dev_range_need = [&](int d, int32_t il0, int32_t il1) -> uint64_t {
                            const bool has_head_d = (d == head_dev_);
                            const bool has_mtp_d  = mtp_ && has_head_d;
                            bool       has_attn_d = has_mtp_d;
                            uint64_t   kraw_d     = 0;
                            uint64_t   w_d        = has_head_d ? head_mtp : 0;
                            for (int32_t il = il0; il < il1; ++il) {
                                w_d += lbytes[(size_t) il];
                                if (!hp.is_recr[(size_t) il]) {
                                    has_attn_d = true;
                                    if (hp.is_qsa((uint32_t) il)) {
                                        kraw_d = align_up(kraw_d + (uint64_t) opt_.n_ctx * kraw_row_bytes(), 256);
                                    }
                                }
                            }
                            if (has_mtp_d && hp.n_layer < hp.is_recr.size() && !hp.is_recr[hp.n_layer] &&
                                hp.is_qsa(hp.n_layer)) {
                                kraw_d = align_up(kraw_d + (uint64_t) opt_.n_ctx * kraw_row_bytes(), 256);
                            }
                            const q4_state_layout sl_d = q4_plan_state(hp, il0, il1, has_head_d, has_mtp_d, kv_type_);
                            const q4_kv_layout    kl_d = plan_kv(il0, il1, has_mtp_d);
                            const uint64_t        kv_d =
                                has_attn_d ? kl_d.vram_per_slot(max_pg_) * n_s_ : 0;
                            const uint64_t win_d = windows_.bytes(sl_d.slot_bytes);
                            const uint64_t attn_meta =
                                has_attn_d ? (4 * (uint64_t) n_s_ * (uint64_t) max_pg_ +
                                              12 * (uint64_t) n_s_ * (uint64_t) opt_.n_ctx)
                                           : 0;
                            return dev_base_fixed(d, lay.bytes) + sl_d.slot_bytes * (uint64_t) n_s_ + win_d + kv_d +
                                   attn_meta + align_up(kraw_d, 256) * (uint64_t) n_s_ + w_d;
                        };
                        double spd_sum = 0.0;
                        for (double s : spd) {
                            spd_sum += s;
                        }
                        std::vector<int>    cnt((size_t) n_dev_, 0);
                        std::vector<double> rem_frac((size_t) n_dev_, 0.0);
                        int                 assigned = 0;
                        for (int d = 0; d < n_dev_; ++d) {
                            const double exact = (double) hp.n_layer * spd[(size_t) d] / spd_sum;
                            cnt[(size_t) d]    = (int) std::floor(exact);
                            rem_frac[(size_t) d] = exact - (double) cnt[(size_t) d];
                            assigned += cnt[(size_t) d];
                        }
                        while (assigned < (int) hp.n_layer) {
                            int best_d = 0;
                            for (int d = 1; d < n_dev_; ++d) {
                                if (rem_frac[(size_t) d] > rem_frac[(size_t) best_d]) {
                                    best_d = d;
                                }
                            }
                            ++cnt[(size_t) best_d];
                            rem_frac[(size_t) best_d] = -1.0;
                            ++assigned;
                        }
                        auto compute_starts = [&](const std::vector<int> & c, std::vector<int32_t> & lo,
                                                  std::vector<int32_t> & hi) {
                            lo.resize((size_t) n_dev_);
                            hi.resize((size_t) n_dev_);
                            int32_t cur = 0;
                            for (int d = 0; d < n_dev_; ++d) {
                                lo[(size_t) d] = cur;
                                cur += c[(size_t) d];
                                hi[(size_t) d] = cur;
                            }
                        };
                        // Cap any device whose speed-weighted share would spill experts out of VRAM when another GPU
                        // still has free VRAM room to absorb those layers without spilling.
                        for (uint32_t step = 0; step < hp.n_layer; ++step) {
                            std::vector<int32_t> lo, hi;
                            compute_starts(cnt, lo, hi);
                            int over_d = -1;
                            for (int d = 0; d < n_dev_; ++d) {
                                if (cnt[(size_t) d] > 0 &&
                                    dev_range_need(d, lo[(size_t) d], hi[(size_t) d]) > u_dev[(size_t) d]) {
                                    over_d = d;
                                    break;
                                }
                            }
                            if (over_d < 0) {
                                break;
                            }
                            int    recv_d   = -1;
                            double recv_spd = -1.0;
                            for (int d2 = 0; d2 < n_dev_; ++d2) {
                                if (d2 == over_d) {
                                    continue;
                                }
                                std::vector<int> cand = cnt;
                                --cand[(size_t) over_d];
                                ++cand[(size_t) d2];
                                std::vector<int32_t> clo, chi;
                                compute_starts(cand, clo, chi);
                                bool ok = true;
                                for (int k = 0; k < n_dev_; ++k) {
                                    if (k == over_d) {
                                        continue;
                                    }
                                    if (dev_range_need(k, clo[(size_t) k], chi[(size_t) k]) > u_dev[(size_t) k]) {
                                        ok = false;
                                        break;
                                    }
                                }
                                if (ok && spd[(size_t) d2] > recv_spd) {
                                    recv_d   = d2;
                                    recv_spd = spd[(size_t) d2];
                                }
                            }
                            if (recv_d < 0) {
                                break;
                            }
                            --cnt[(size_t) over_d];
                            ++cnt[(size_t) recv_d];
                        }
                        // Align each heterogeneous boundary so a full-attention layer right at the edge sits on the
                        // faster GPU whenever it fits cleanly in that GPU's VRAM budget.
                        {
                            std::vector<int32_t> lo, hi;
                            compute_starts(cnt, lo, hi);
                            for (int d = 0; d + 1 < n_dev_; ++d) {
                                const int32_t cut = hi[(size_t) d];
                                if (spd[(size_t) (d + 1)] > 1.35 * spd[(size_t) d] && cnt[(size_t) d] > 1 && cut > 0 &&
                                    !hp.is_recr[(size_t) (cut - 1)]) {
                                    if (dev_range_need(d + 1, cut - 1, hi[(size_t) (d + 1)]) <= u_dev[(size_t) (d + 1)]) {
                                        --cnt[(size_t) d];
                                        ++cnt[(size_t) (d + 1)];
                                        compute_starts(cnt, lo, hi);
                                    }
                                } else if (spd[(size_t) d] > 1.35 * spd[(size_t) (d + 1)] && cnt[(size_t) (d + 1)] > 1 &&
                                           cut < (int32_t) hp.n_layer && !hp.is_recr[(size_t) cut]) {
                                    if (dev_range_need(d, lo[(size_t) d], cut + 1) <= u_dev[(size_t) d]) {
                                        ++cnt[(size_t) d];
                                        --cnt[(size_t) (d + 1)];
                                        compute_starts(cnt, lo, hi);
                                    }
                                }
                            }
                        }
                        layer_counts = std::move(cnt);
                        hetero_split_note = "speed-weighted layer split (";
                        for (int d = 0; d < n_dev_; ++d) {
                            if (d > 0) {
                                hetero_split_note += ", ";
                            }
                            char b[64];
                            std::snprintf(b, sizeof b, "dev %d: %.0f GB/s -> %dL", d, dev_bw_score(dis[(size_t) d]),
                                          layer_counts[(size_t) d]);
                            hetero_split_note += b;
                        }
                        hetero_split_note += ")";
                    } else {
                        wo0.split.resize((size_t) n_dev_, 1.0f);
                        for (int d = 0; d < n_dev_; ++d) {
                            const uint64_t u        = q4_dev_usable(dis[(size_t) d], opt_.vram_reserve + extra, mi, knobs.cap_for(d));
                            const uint64_t overhead = dev_base_fixed(d, lay.bytes) + (d == head_dev_ ? head_mtp : 0);
                            const uint64_t room     = sub0(u, overhead);
                            wo0.split[(size_t) d]   = (float) std::max<double>((double) room, 1.0);
                        }
                        const q4w_plan p_split = q4w_make_plan(m_, wo0);
                        for (uint32_t il = 0; il < hp.n_layer; ++il) {
                            ++layer_counts[(size_t) p_split.layer_dev[il]];
                        }
                    }
                }
                if (!hetero_split_note.empty()) {
                    split_note_ = std::move(hetero_split_note);
                }
            }
        }

        // Fill per-device ranges, state layouts, KV layouts, kraw needs.
        int32_t cur_il = 0;
        ple_dev_       = -1;
        total_slot_bytes_ = 0;
        std::vector<uint64_t>   kv_bytes((size_t) n_dev_, 0);
        std::vector<q4_mem_need> needs((size_t) n_dev_);
        for (int d = 0; d < n_dev_; ++d) {
            dev_part & pt = parts_[(size_t) d];
            pt.il0        = cur_il;
            pt.il1        = cur_il + layer_counts[(size_t) d];
            cur_il        = pt.il1;
            pt.has_head   = (d == head_dev_);
            pt.has_mtp    = mtp_ && pt.has_head;
            pt.has_ple    = false;
            pt.has_attn   = pt.has_mtp;
            for (int32_t il = pt.il0; il < pt.il1; ++il) {
                if ((size_t) il < hp.is_ple.size() && hp.is_ple[(size_t) il] && hp.has_ple()) {
                    pt.has_ple = true;
                    ple_dev_   = d;
                }
                if (!hp.is_recr[(size_t) il]) {
                    pt.has_attn = true;
                }
            }
            pt.sl             = q4_plan_state(hp, pt.il0, pt.il1, pt.has_head, pt.has_mtp, kv_type_);
            pt.kl             = plan_kv(pt.il0, pt.il1, pt.has_mtp);
            total_slot_bytes_ += pt.sl.slot_bytes;

            uint64_t most = 0;
            for (int32_t il = pt.il0; il < pt.il1; ++il) {
                if (!hp.is_recr[(size_t) il] && hp.is_qsa((uint32_t) il)) {
                    most = align_up(most + (uint64_t) opt_.n_ctx * kraw_row_bytes(), 256);
                }
            }
            if (pt.has_mtp) {
                const uint32_t il = hp.n_layer;
                if (il < hp.is_recr.size() && !hp.is_recr[il] && hp.is_qsa(il)) {
                    most = align_up(most + (uint64_t) opt_.n_ctx * kraw_row_bytes(), 256);
                }
            }
            pt.kraw_need         = align_up(most, 256) * (uint64_t) n_s_;
            kv_bytes[(size_t) d] = pt.has_attn ? pt.kl.page_bytes * (uint64_t) n_s_ * (uint64_t) max_pg_ : 0;
            needs[(size_t) d]    = dev_need(pt, lay.bytes, kv_bytes[(size_t) d]);
        }

        // Only IMMA consumers understand the repacked streams. Resolve the normal startup checks
        // before uploading those weights; a disabled class or failed probe needs the file layout.
        auto reserve_mm = [&](int d) {
            if (fast_mask_ != 0) {
                ops_->reserve_fast(d, fast_scratch_floats(hp, Tc_, k0));
            }
            if (m_.file().is_fitq()) {
                ops_->reserve_fitq(d, fitq_scratch_floats(hp, Tc_, k0, &parts_[(size_t) d].di.caps));
            }
        };
        bool mm_reserved = false;
        // Memory & weight plan (single-device uses existing q4_mem_plan verbatim; multi-device uses q4_mem_plan_multi).
        q4w_options wo;
        wo.mtp          = mtp_;
        wo.embd         = 0;
        wo.backend      = dis[0].backend;
        wo.dense8       = q4_gpu_dense8_active(q4_gpu_dense8_env(), m_.file().is_fitq(), opt_.repeatable);
        {
            const char * e        = std::getenv("MAYA_Q4_GPU_BP_HEAD");
            const bool   bp4_env  = (e == nullptr || std::atoi(e) != 0);
            const char * ef       = std::getenv("MAYA_Q4_GPU_FITQ_FAST");
            const bool   fitq_env = (ef == nullptr || std::atoi(ef) != 0);
            const bool   bp4_arch = (dis[0].backend == "hip" &&
                                     (dis[0].arch.compare(0, 7, "gfx1151") == 0 ||
                                      dis[0].arch.compare(0, 7, "gfx1100") == 0)) ||
                                    (dis[0].backend == "cuda" && dis[0].cc >= 61 && dis[0].cc < 70 &&
                                     m_.hp().n_embd <= 4096) ||
                                    (dis[0].backend == "cuda" && dis[0].cc >= 75) ||
                                    dis[0].backend == "sycl";
            wo.bp4_head = (!ops_->table() || ops_->table()->set_bp4_head) && bp4_env && fitq_env && n_dev_ == 1 && !opt_.repeatable && (fast_mask_ & q4fast_head) != 0 &&
                          m_.file().is_fitq() && bp4_arch;
            const char * rp     = std::getenv("MAYA_Q4_FITQ_REPACK");
            const bool   rp_env = (rp == nullptr || *rp == '\0' || std::atoi(rp) != 0);
            if (rp_env && fitq_env && m_.file().is_fitq() && (fast_mask_ & q4_fast_default) == q4_fast_default &&
                std::all_of(dis.begin(), dis.end(), [](const q4_dev_info & di) {
                    return di.backend == "cuda" && di.caps.has_sm80_mma;
                })) {
                wo.fitq_repack = true;
                for (int d = 0; d < n_dev_; ++d) {
                    reserve_mm(d);
                    const auto state = ops_->info(d).caps.fitq_imma_state;
                    if (state != 2 && state != 4) {
                        wo.fitq_repack = false;
                    }
                }
                mm_reserved = true;
            }
            const char * mq     = std::getenv("MAYA_Q4_GPU_MTP_Q4");
            const bool   mq_env = (mq == nullptr || std::atoi(mq) != 0);
            wo.mtp_q4 = mq_env && mtp_ && n_dev_ == 1 && !opt_.repeatable && (fast_mask_ & q4fast_head) != 0 &&
                        (dis[0].backend == "cuda" ||
                         (dis[0].backend == "hip" && dis[0].arch.compare(0, 7, "gfx1100") == 0));
        }
        wo.layer_counts = layer_counts;
        // experts are traded between VRAM and RAM across the layers of a device: a layer wholly in VRAM needs its
        // table too, or it can never give one up
        wo.expert_tables_partial = swap_on_;

        q4_stream_pins           streaming;
        std::vector<bool>        kv_ram((size_t) n_dev_, false);
        std::vector<int32_t>     kv_vram_pages((size_t) n_dev_, 0);
        std::vector<int32_t>     kv_ram_pages((size_t) n_dev_, 0);
        std::vector<bool>        kraw_ram((size_t) n_dev_, false);
        std::vector<uint32_t>    hot;
        std::vector<std::string> notes;
        if (n_dev_ == 1) {
            wo.layer_counts.clear();
            const uint64_t res0 = maya::policy::reserve_for_device(opt_.vram_reserves, opt_.vram_reserve, 0);
            const q4_mem_split ms =
                q4_mem_plan(m_, wo, dis[0], res0 + extra, opt_.ram_experts, needs[0], knobs, plan_);
            streaming        = ms.streaming;
            kv_ram[0]        = ms.kv_ram;
            kv_vram_pages[0] = ms.kv_vram_pages;
            kv_ram_pages[0]  = ms.kv_ram_pages;
            kraw_ram[0]      = ms.kraw_ram;
            hot              = ms.hot;
            notes            = ms.notes;
        } else {
            std::vector<uint64_t> per_dev_plus;
            if (!opt_.vram_reserves.empty()) {
                per_dev_plus.reserve((size_t) n_dev_);
                for (int d = 0; d < n_dev_; ++d) {
                    per_dev_plus.push_back(
                        maya::policy::reserve_for_device(opt_.vram_reserves, opt_.vram_reserve, (size_t) d) + extra);
                }
            }
            const q4_mem_split_multi ms = q4_mem_plan_multi(m_, wo, dis, opt_.vram_reserve + extra, opt_.ram_experts,
                                                            needs, knobs, plan_, per_dev_plus);
            streaming     = ms.streaming;
            kv_ram        = ms.kv_ram;
            kv_vram_pages = ms.kv_vram_pages;
            kv_ram_pages  = ms.kv_ram_pages;
            kraw_ram      = ms.kraw_ram;
            hot           = ms.hot;
            notes         = ms.notes;
        }

        try {
            q4w_upload(*ops_, plan_);
        } catch (const std::exception & e) {
            throw error(std::string("GPU backend: while placing the weights: ") + e.what() +
                        (is_out_of_memory(e)
                             ? " - a shorter --max-context, --kv q8 or more --reserve-gb leaves the card the room "
                               "(the routed experts that no longer fit are kept in RAM)"
                             : ""));
        }
        validate_gpu_weights(plan_.dev);
        tiers_.reset(new q4_expert_tiers(*ops_, plan_, Tc_, hot, opt_.lane_threads, UINT64_MAX, streaming));
        // Placement by use has work only when an expert is outside VRAM: with every expert in VRAM no pick is logged,
        // nothing is counted and the profile kept beside the store is left as it is.
        if (swap_on_ && tiers_->n_ram() == 0) {
            swap_on_ = false;
            use_note_.clear();
            if (own_profile) {
                knobs.profile_out.clear();
            }
        }
        tiers_->profile_out    = knobs.profile_out;
        tiers_->profile_layers = hp.n_layer_all;
        if (swap_on_ && !knobs.profile.empty()) {
            tiers_->seed_counts(knobs.profile);  // the profile goes on from what earlier sessions counted
        }
        if (swap_on_ && !tiers_->profile_out.empty()) {
            std::string why;
            if (!tiers_->profile_save(&why)) {  // (said now: a profile that cannot be written is never read either)
                use_note_ += "; the use cannot be kept for the next start (" + why + ")";
                tiers_->profile_out.clear();
            }
        }
        profile_at_ = 0;
        // the picks reach the host through the selection log when experts are placed by use: only the drive/unpinned
        // staging ring (or a profile asked for without it) needs them inside the step
        const bool host_sel = tiers_->needs_prepare() || (!tiers_->profile_out.empty() && !swap_on_);

        // Allocate per-device runtime buffers and populate each part's q4_fwd.
        const uint64_t b_ptab  = sizeof(int32_t) * (uint64_t) n_s_ * (uint64_t) max_pg_;
        const int64_t  n_i32   = q4_dev_forward_ints(m_, Tc_, opt_.n_ctx);
        const uint64_t b_i32   = sizeof(int32_t) * (uint64_t) n_i32;
        const uint64_t cpos    = sizeof(int32_t) * 3u * (uint64_t) n_s_ * (uint64_t) opt_.n_ctx;
        const uint64_t b_f32   = sizeof(float) * (uint64_t) (Tc_ * k0);
        const uint64_t b_logit = sizeof(float) * (uint64_t) out_cap_ * hp.n_vocab;

        const bool kernels2_on = q4_gpu_kernels2_active(q4_gpu_kernels2_env(), m_.file().is_fitq(), opt_.repeatable);
        draft_vocab_env_       = q4_gpu_draft_vocab_env();
        {
            const q4::gguf_tensor * ht = m_.w().mtp_output != nullptr ? m_.w().mtp_output : m_.w().output;
            const bool row_indep = ht != nullptr &&
                                   (ht->type != q4::T_FITQ ||
                                    (ht->fq != nullptr && ht->fq->n_slices() == 1 &&
                                     ht->fq->slice(0).code == q4::FITQ_PLAIN8 && ht->fq->slice(0).rot_out == 1 &&
                                     ht->fq->slice(0).rows_map == nullptr));
            mtp_head_prefix_ok_ = mtp_ && kernels2_on && !opt_.repeatable && draft_vocab_env_ != 0 && row_indep &&
                                  hp.n_vocab >= 512;
            if (mtp_head_prefix_ok_) {
                std::vector<int32_t> ttype;
                if (m_.file().get_arr("tokenizer.ggml.token_type", ttype) && !ttype.empty()) {
                    tok_is_normal_.resize(ttype.size(), 0);
                    for (size_t i = 0; i < ttype.size(); ++i) {
                        tok_is_normal_[i] = (ttype[i] == 1) ? 1u : 0u;
                    }
                }
            }
        }
        for (int d = 0; d < n_dev_; ++d) {
            dev_part & pt  = parts_[(size_t) d];
            pt.f           = q4_fwd();
            pt.f.fast      = fast_mask_;
            pt.f.kernels2  = kernels2_on;
            pt.f.is_sm70   = (pt.di.cc == 70);
            pt.f.prefill   = prefill_;
            pt.f.host_sel  = host_sel;
            pt.f.sel_log   = swap_on_;

            // Raw indexer keys for QSA layers owned by this device.
            uint64_t kraw_at = 0;
            pt.kraw_off.assign(hp.n_layer_all, q4_none);
            for (int32_t il = pt.il0; il < pt.il1; ++il) {
                if ((size_t) il < plan_.dev.layers.size() && plan_.dev.layers[(size_t) il].qsa) {
                    if (pt.kl.k_off[(size_t) il] == q4_none) {
                        throw error("GPU backend: the indexer keys of layer " + std::to_string(il) +
                                    " have no KV pages");
                    }
                    pt.kraw_off[(size_t) il] = kraw_at;
                    kraw_at                  = align_up(kraw_at + (uint64_t) opt_.n_ctx * kraw_row_bytes(), 256);
                }
            }
            if (pt.has_mtp && hp.n_layer < plan_.dev.layers.size() && plan_.dev.layers[hp.n_layer].qsa) {
                if (pt.kl.k_off[hp.n_layer] == q4_none) {
                    throw error("GPU backend: the indexer keys of the MTP layer have no KV pages");
                }
                pt.kraw_off[hp.n_layer] = kraw_at;
                kraw_at                 = align_up(kraw_at + (uint64_t) opt_.n_ctx * kraw_row_bytes(), 256);
            }
            if (kraw_at > 0) {
                pt.kraw_slot          = align_up(kraw_at, 256);
                const uint64_t kraw_b = pt.kraw_slot * (uint64_t) n_s_;
                if (kraw_ram[(size_t) d]) {
                    pt.f.kraw = static_cast<uint8_t *>(tiers_->map_alloc(kraw_b));
                    std::memset(pt.f.kraw, 0, (size_t) kraw_b);
                    pt.kv_ram_bytes += kraw_b;
                } else {
                    pt.f.kraw = static_cast<uint8_t *>(take(pt, kraw_b, "the indexer keys"));
                    ops_->fill(pt.L, pt.f.kraw, 0, (size_t) kraw_b);
                    pt.kv_vram_bytes += kraw_b;
                }
                pt.f.kraw_slot = pt.kraw_slot;
            }
            pt.f.kraw_off = pt.kraw_off;

            pt.f.ops       = ops_.get();
            pt.f.m         = &m_;
            pt.f.plan      = &plan_;
            pt.f.lay       = &lay;
            pt.f.sl        = &pt.sl;
            pt.f.kl        = &pt.kl;
            pt.f.L         = pt.L;
            pt.f.T_cap          = Tc_;
            pt.f.n_ctx          = (int32_t) opt_.n_ctx;
            pt.f.max_pages      = max_pg_;
            pt.f.n_slots        = n_s_;
            pt.f.attn_slots_max = dev_attn_slots(pt.di);
            pt.f.il0            = pt.il0;
            pt.f.il1       = pt.il1;
            pt.f.do_embed  = (d == 0);
            pt.f.do_head   = pt.has_head;
            pt.f.mtp       = pt.has_mtp;
            pt.f.tiers     = tiers_.get();

            pt.rec_slots.resize((size_t) pipe_slots_, nullptr);
            for (int s = 0; s < pipe_slots_; ++s) {
                pt.rec_slots[(size_t) s] = static_cast<uint8_t *>(take(pt, lay.bytes, "the step record"));
            }
            pt.f.rec = pt.rec_slots[0];

            if (d > 0 && hop_cap_ > 0) {
                const uint64_t hop_b = (uint64_t) hop_cap_ * (uint64_t) hp.hc_dim() * sizeof(float);
                pt.hop_in.resize((size_t) pipe_slots_, nullptr);
                for (int s = 0; s < pipe_slots_; ++s) {
                    pt.hop_in[(size_t) s] = static_cast<float *>(take(pt, hop_b, "the inter-GPU hop buffer"));
                }
            }
            if (d + 1 < n_dev_ && hop_cap_ > 0 && pt.di.backend == "hip") {
                const uint64_t hop_b = (uint64_t) hop_cap_ * (uint64_t) hp.hc_dim() * sizeof(float);
                pt.hop_out.resize((size_t) pipe_slots_, nullptr);
                pt.hop_out_pinned = false;
                if (pt.di.integrated) {
                    bool ok_pin = true;
                    for (int s = 0; s < pipe_slots_; ++s) {
                        try {
                            pt.hop_out[(size_t) s] =
                                static_cast<float *>(ops_->alloc(pt.dev, (size_t) hop_b, q4_mem::host_pinned));
                        } catch (...) {
                            ok_pin = false;
                            break;
                        }
                    }
                    if (ok_pin) {
                        pt.hop_out_pinned = true;
                    } else {
                        for (float *& p : pt.hop_out) {
                            if (p != nullptr) {
                                try {
                                    ops_->release(pt.dev, p, q4_mem::host_pinned);
                                } catch (...) {
                                }
                                p = nullptr;
                            }
                        }
                    }
                }
                if (!pt.hop_out_pinned) {
                    for (int s = 0; s < pipe_slots_; ++s) {
                        pt.hop_out[(size_t) s] = static_cast<float *>(take(pt, hop_b, "the inter-GPU hop send buffer"));
                    }
                }
            }

            const uint64_t b_state = pt.sl.slot_bytes * (uint64_t) n_s_;
            pt.f.state             = static_cast<uint8_t *>(take(pt, b_state, "the sequences' state"));
            pt.kv_vram_bytes      += b_state;
            ops_->fill(pt.L, pt.f.state, 0, (size_t) b_state);
            if (win_cap_ >= 2) {
                const uint64_t b_win = windows_.bytes(pt.sl.slot_bytes);
                pt.win_storage       = static_cast<uint8_t *>(take(pt, b_win, "the verify window snapshots"));
                ops_->fill(pt.L, pt.win_storage, 0, (size_t) b_win);
            }
            // Keep the live precision window device-local, even if older pages spill to RAM.
            if (pt.kl.clock_slot_bytes) {
                const uint64_t bytes = pt.kl.clock_slot_bytes * n_s_;
                pt.f.clock_base = static_cast<uint8_t *>(take(pt, bytes, "the resident KV cache"));
                pt.f.clock_prefetch = opt_.kv_prefetch;
                pt.kv_vram_bytes += bytes;
                ops_->fill(pt.L, pt.f.clock_base, 0, (size_t) bytes);
                notes.push_back("KV streaming on device " + std::to_string(d) + ": " + fmt_mib(bytes) +
                                " resident cache across " + std::to_string(n_s_) + " slots");
            }
            if (pt.kl.ring_slot_bytes) {
                const uint64_t bytes = pt.kl.ring_slot_bytes * n_s_;
                pt.f.ring = static_cast<uint8_t *>(take(pt, bytes, "the FP16 KV tails"));
                pt.kv_vram_bytes += bytes;
                ops_->fill(pt.L, pt.f.ring, 0, (size_t) bytes);
            }
            if (pt.has_attn && kv_bytes[(size_t) d] > 0) {
                const int32_t vp = kv_vram_pages[(size_t) d];
                const int32_t rp = kv_ram_pages[(size_t) d];
                if (vp > 0 && rp > 0) {
                    const uint64_t v_b = (uint64_t) vp * pt.kl.page_bytes;
                    const uint64_t r_b = (uint64_t) rp * pt.kl.page_bytes;
                    pt.f.pages         = static_cast<uint8_t *>(take(pt, v_b, "the VRAM KV pages"));
                    pt.f.ram_pages     = static_cast<uint8_t *>(tiers_->map_alloc(r_b));
                    pt.kv_vram_bytes  += v_b;
                    pt.kv_ram_bytes   += r_b;
                    pt.f.vram_pages    = vp;
                    pages_->set_ordered(true);
                } else {
                    pt.f.pages = static_cast<uint8_t *>(kv_ram[(size_t) d]
                                                            ? tiers_->map_alloc(kv_bytes[(size_t) d],
                                                                opt_.kv_resident && opt_.kv_host_register ? d : -1)
                                                            : take(pt, kv_bytes[(size_t) d], "the KV pages"));
                    if (kv_ram[(size_t) d]) {
                        pt.kv_ram_bytes += kv_bytes[(size_t) d];
                        if (opt_.kv_resident && opt_.kv_host_dma) {
                            pt.f.dma_host = static_cast<uint8_t *>(ops_->mapped_host_base(pt.f.pages));
                            pt.f.dma_pages = pages_.get();
                        }
                    } else {
                        pt.kv_vram_bytes += kv_bytes[(size_t) d];
                    }
                    pt.f.ram_pages  = nullptr;
                    pt.f.vram_pages = kv_ram[(size_t) d] ? 0 : vp;
                }
                if (pt.di.backend == "cuda" && pt.di.cc >= 60 && pt.di.cc < 70 && pt.f.ram_pages != nullptr) {
                    uint64_t *     ptab_raw = static_cast<uint64_t *>(take(pt, b_ptab + 16, "the KV page table"));
                    pt.kv_vram_bytes       += b_ptab + 16;
                    const uint64_t hdr[2]   = {(uint64_t) (uintptr_t) pt.f.ram_pages,
                                               (uint64_t) (uint32_t) pt.f.vram_pages};
                    ops_->copy(pt.L, ptab_raw, hdr, sizeof(hdr));
                    pt.f.page_tab = reinterpret_cast<int32_t *>(ptab_raw + 2);
                } else {
                    pt.f.page_tab     = static_cast<int32_t *>(take(pt, b_ptab, "the KV page table"));
                    pt.kv_vram_bytes += b_ptab;
                }
                upload_pages_dev(pt, true);
                pt.f.cell_pos     = static_cast<int32_t *>(take(pt, cpos, "the sequences' cell positions"));
                pt.kv_vram_bytes += cpos;
                ops_->fill(pt.L, pt.f.cell_pos, 0, (size_t) cpos);
            }
            pt.f.dev_i32 = static_cast<int32_t *>(take(pt, b_i32, "the step's expert columns"));
            pt.f.dev_f32 = static_cast<float *>(take(pt, b_f32, "the step's routing weights"));
            if (pt.has_head) {
                pt.f.logits = static_cast<float *>(take(pt, b_logit, "the logits rows"));
                const bool is_cuda_cc60 = (pt.di.backend == "cuda" && pt.di.cc >= 60);
                if ((pt.di.backend == "sycl" ||
                     ((n_dev_ > 1 || pt.di.caps.sched_units() >= 32) && pt.di.backend == "hip") || is_cuda_cc60) &&
                    !opt_.repeatable) {
                    argmax_scratch_ =
                        take(pt, (uint64_t) out_cap_ * 64ull * 16ull, "the greedy argmax scratch");
                    argmax_out_dev_ = static_cast<int32_t *>(
                        take(pt, (uint64_t) out_cap_ * sizeof(int32_t), "the greedy argmax output"));
                }
                if (top_on_) {
                    top_cap_     = std::min<int32_t>(out_cap_, 16);
                    top_scratch_ = take(pt, (uint64_t) top_cap_ * Q4A_ROW_NB * (Q4A_ROW_K + 1) * sizeof(q4a_top),
                                        "the verify step's top-k scratch");
                    top_out_dev_ = static_cast<q4a_top *>(
                        take(pt, (uint64_t) top_cap_ * (Q4A_ROW_K + 1) * sizeof(q4a_top), "the verify step's top-k lists"));
                }
                if (n_dev_ == 1 && plan_.bp4_head_dptr != nullptr && ops_ != nullptr) {
                    bp4_ctrl_ = static_cast<uint8_t *>(take(pt, 512, "the bit-plane head control"));
                    ops_->fill(pt.L, bp4_ctrl_, 0, 512);
                    ops_->set_bp4_head(d, plan_.bp4_head_dptr, plan_.bp4_head_n_out, plan_.bp4_head_max_lo_n2, bp4_ctrl_);
                }
                if (n_dev_ == 1 && !opt_.repeatable && win_cap_ >= 2 && pt.di.backend == "hip" &&
                    pt.di.arch.compare(0, 7, "gfx1100") == 0 && (!ops_->table() || ops_->table()->window_commit)) {
                    win_commit_dev_ = static_cast<int32_t *>(take(pt, 256, "the verify-window commit output"));
                    ops_->fill(pt.L, win_commit_dev_, 0, 256);
                }
            }
            const std::vector<uint64_t> b_bufs =
                q4_dev_forward_bufs(m_, Tc_, opt_.n_ctx, pt.has_mtp, pt.has_ple, pt.f.attn_slots_max);
            {
                // (the forty-odd step buffers share allocations: one each would be rounded up to the device
                // allocator's granule forty times over, which the plan does not count)
                std::vector<uint64_t> bytes;
                for (uint64_t n : b_bufs) {
                    bytes.push_back(n * sizeof(float));
                }
                for (void * p : take_pooled(pt, bytes, "the step's scratch")) {
                    pt.f.buf.push_back(static_cast<float *>(p));
                }
            }
            pt.small_buf.clear();
            pt.small_i32 = nullptr;
            pt.t_small   = 0;
            pt.scratch_blocks.clear();
            pt.scratch_at.clear();
            pt.scratch_out = true;
            pt.kv_block.clear();
            if (lend_on_ && tiers_->n_ram() > 0) {
                const uint64_t foot = tiers_->expert_footprint_max(d);
                if (Tc_ > q4_sel_log_rows && foot > 0) {
                    // short steps get their own small scratch, so the full set is idle between prompt chunks and
                    // can hold experts meanwhile, in blocks of two experts' room
                    const std::vector<uint64_t> s_bufs = q4_dev_forward_bufs(m_, q4_sel_log_rows, opt_.n_ctx, pt.has_mtp,
                                                                             pt.has_ple, pt.f.attn_slots_max);
                    const std::vector<int>      kept   = q4_dev_forward_kept_bufs();
                    // (the rows a verify window writes are not lent: a window longer than a short step runs on the
                    // full set many times a second while tokens are decoded)
                    const std::vector<uint64_t> w_bufs =
                        q4_dev_forward_bufs(m_, std::max<int32_t>(win_cap_, q4_sel_log_rows), opt_.n_ctx, pt.has_mtp,
                                            pt.has_ple, pt.f.attn_slots_max);
                    std::vector<uint64_t> s_bytes;
                    for (size_t i = 0; i < s_bufs.size(); ++i) {
                        if (std::find(kept.begin(), kept.end(), (int) i) == kept.end()) {
                            s_bytes.push_back(s_bufs[i] * sizeof(float));
                        }
                    }
                    const std::vector<void *> s_ptr = take_pooled(pt, s_bytes, "the short steps' scratch");
                    size_t                    s_at  = 0;
                    for (size_t i = 0; i < s_bufs.size(); ++i) {
                        const bool keep = std::find(kept.begin(), kept.end(), (int) i) != kept.end();
                        pt.small_buf.push_back(keep ? pt.f.buf[i] : static_cast<float *>(s_ptr[s_at++]));
                        if (keep) {
                            continue;
                        }
                        uint8_t * const base  = reinterpret_cast<uint8_t *>(pt.f.buf[i]);
                        const uint64_t  bytes = b_bufs[i] * sizeof(float);
                        for (uint64_t off = align_up(w_bufs[i] * sizeof(float), 256); off + foot <= bytes; off += 2 * foot) {
                            pt.scratch_blocks.push_back(
                                tiers_->spare_add(d, base + off, std::min<uint64_t>(2 * foot, bytes - off), 0));
                            pt.scratch_at.emplace_back((int) i, off);
                        }
                    }
                    pt.small_i32 = static_cast<int32_t *>(
                        take(pt, sizeof(int32_t) * (uint64_t) q4_dev_forward_ints(m_, q4_sel_log_rows, opt_.n_ctx),
                             "the short steps' expert columns"));
                    pt.t_small = q4_sel_log_rows;
                }
                const int64_t vram_kv_pg = kv_ram[(size_t) d]
                                               ? 0
                                               : (kv_vram_pages[(size_t) d] > 0 ? (int64_t) kv_vram_pages[(size_t) d]
                                                                                : (int64_t) n_s_ * max_pg_);
                if (pt.has_attn && vram_kv_pg > 0 && foot > 0 && pt.kl.page_bytes >= foot) {
                    // every VRAM page of the attention cache as a block: lent while no sequence holds it
                    for (int64_t pg = 0; pg < vram_kv_pg; ++pg) {
                        pt.kv_block.push_back(
                            tiers_->spare_add(d, pt.f.pages + (uint64_t) pg * pt.kl.page_bytes, pt.kl.page_bytes, 1));
                    }
                }
            }
            if (pt.has_mtp) {
                const uint64_t n_slots = (uint64_t) std::max(1, n_s_);
                const uint64_t raw_db  = 128 + 64 * (uint64_t) Q4A_DRAFT_K * sizeof(q4a_top);
                draft_buf_stride_      = (raw_db + 255ull) & ~255ull;
                draft_buf_             = static_cast<uint8_t *>(
                    take(pt, draft_buf_stride_ * n_slots, "the MTP draft pick scratch"));
                if (pt.sl.pool.size() > hp.n_layer && pt.sl.pool[hp.n_layer] != q4_none) {
                    const uint64_t pb     = (uint64_t) hp.kpool * q4_kv_row_bytes(kv_type_, (int32_t) hp.indexer_head_size);
                    mtp_pool_save_stride_ = (pb + 255ull) & ~255ull;
                    mtp_pool_save_        = static_cast<uint8_t *>(
                        take(pt, mtp_pool_save_stride_ * n_slots, "the MTP pool save"));
                }
            }
            if (!mm_reserved) {
                reserve_mm(d);
            }
            const q4_tc_budget tcb = tc_need(pt.has_head, pt.has_mtp, pt.di);
            if (tcb.bytes() > 0) {
                try {
                    ops_->reserve_tc(d, tcb);
                } catch (const std::exception & e) {
                    throw error(std::string("GPU backend: while placing the prompt workspace on device ") +
                                std::to_string(d) + " (" + fmt_mib(tcb.bytes()) + "): " + e.what() +
                                (is_out_of_memory(e)
                                     ? " - a shorter --max-context, --kv q8 or more --reserve-gb leaves the card the "
                                       "room (the routed experts that no longer fit are kept in RAM)"
                                     : ""));
                }
            }
        }
        // Volta (sm_70) in-place hi5|lo3 split-plane plain8 output head + 2-stage exact greedy argmax
        // and multi-GPU row-sharded output head across 2-3 sm_70 GPUs.
        // Only active when the fast FITQ path is enabled for the head; repacking in place when
        // MAYA_Q4_GPU_FITQ_FAST=0 or q4fast_head is off would feed split-plane bytes to the canonical kernel (NaN).
        split_head_     = false;
        sharded_head_   = false;
        relocated_head_ = false;
        lm_head_dev_    = head_dev_;
        {
            const char * ef       = std::getenv("MAYA_Q4_GPU_FITQ_FAST");
            const bool   fitq_env = (ef == nullptr || std::atoi(ef) != 0);
            bool         all_sm70 = !opt_.repeatable && fitq_env && (fast_mask_ & q4fast_head) != 0;
            for (int d = 0; d < n_dev_ && all_sm70; ++d) {
                if (parts_[(size_t) d].di.cc != 70) {
                    all_sm70 = false;
                }
            }
            const q4::gguf_tensor * ot = m_.w().output;
            if (all_sm70 && ot != nullptr && ot->type == q4::T_FITQ && ot->fq != nullptr && ot->fq->n_slices() == 1 &&
                plan_.dev.output.data != nullptr && plan_.dev.output.fitq != nullptr &&
                plan_.dev.output.n_out == (int32_t) hp.n_vocab && plan_.dev.output.n_in == (int32_t) hp.n_embd) {
                const q4::fitq_matrix_desc & md = ot->fq->slice(0);
                if (md.code == q4::FITQ_PLAIN8 && md.rot_out == 1 && md.rows_map == nullptr &&
                    md.off_out_signs == UINT64_MAX && md.span_base != nullptr &&
                    (int32_t) md.raw_n_out == (int32_t) hp.n_vocab && ((int32_t) hp.n_embd & 255) == 0 &&
                    ((int32_t) hp.n_vocab & 127) == 0) {
                    const int32_t V = (int32_t) hp.n_vocab;
                    const int32_t E = (int32_t) hp.n_embd;
                    auto pack_split = [](const uint8_t * src, uint8_t * dst_hi4, uint8_t * dst_b3, uint8_t * dst_lo2,
                                         uint8_t * dst_b2, int32_t nr, int32_t K) {
                        const int32_t K2 = K >> 1;
                        const int32_t K4 = K >> 2;
                        const int32_t K8 = K >> 3;
                        for (int32_t r = 0; r < nr; ++r) {
                            const uint8_t * sr  = src + (uint64_t) r * (uint64_t) K;
                            uint8_t *       dh4 = dst_hi4 + (uint64_t) r * (uint64_t) K2;
                            uint32_t *      db3 = reinterpret_cast<uint32_t *>(dst_b3 + (uint64_t) r * (uint64_t) K8);
                            uint8_t *       dl2 = dst_lo2 + (uint64_t) r * (uint64_t) K4;
                            uint32_t *      db2 = reinterpret_cast<uint32_t *>(dst_b2 + (uint64_t) r * (uint64_t) K8);
                            for (int32_t k = 0; k < K; k += 32) {
                                const uint8_t * c = sr + k;
                                uint8_t *       h = dh4 + (k >> 1);
                                uint8_t *       l = dl2 + (k >> 2);
                                for (int w = 0; w < 4; ++w) {
                                    for (int b = 0; b < 4; ++b) {
                                        const uint8_t u0 = c[w * 8 + b];
                                        const uint8_t u1 = c[w * 8 + 4 + b];
                                        h[w * 4 + b]     = (uint8_t) ((u0 >> 4) | (u1 & 0xF0u));
                                    }
                                }
                                for (int half = 0; half < 2; ++half) {
                                    const int o = half * 16;
                                    for (int b = 0; b < 4; ++b) {
                                        l[half * 4 + b] = (uint8_t) ((c[o + b] & 3u) | ((c[o + 4 + b] & 3u) << 2) |
                                                                     ((c[o + 8 + b] & 3u) << 4) |
                                                                     ((c[o + 12 + b] & 3u) << 6));
                                    }
                                }
                                uint32_t m3 = 0u, m2 = 0u;
                                for (int j = 0; j < 32; ++j) {
                                    m3 |= ((uint32_t) ((c[j] >> 3) & 1u)) << j;
                                    m2 |= ((uint32_t) ((c[j] >> 2) & 1u)) << j;
                                }
                                db3[k >> 5] = m3;
                                db2[k >> 5] = m2;
                            }
                        }
                    };
                    const char * sp_env = std::getenv("MAYA_Q4_V70_SPLIT_HEAD");
                    const bool   sp_ok  = (sp_env == nullptr || sp_env[0] == '\0' || sp_env[0] != '0');
                    if (sp_ok) {
                        const uint64_t       b_hi4 = (uint64_t) V * (uint64_t) (E >> 1);
                        const uint64_t       b_b3  = (uint64_t) V * (uint64_t) (E >> 3);
                        const uint64_t       b_lo2 = (uint64_t) V * (uint64_t) (E >> 2);
                        const uint64_t       tot_b = (uint64_t) V * (uint64_t) E;
                        std::vector<uint8_t> packed((size_t) tot_b);
                        uint8_t * const      p_hi4 = packed.data();
                        uint8_t * const      p_b3  = p_hi4 + b_hi4;
                        uint8_t * const      p_lo2 = p_b3 + b_b3;
                        uint8_t * const      p_b2  = p_lo2 + b_lo2;
                        const uint8_t *      raw   = md.span_base + md.off_streams;
                        if (step_pool_ != nullptr && step_pool_->size() > 1) {
                            step_pool_->parallel_for(
                                V,
                                [&](int64_t r0, int64_t r1) {
                                    pack_split(raw + (uint64_t) r0 * (uint64_t) E,
                                               p_hi4 + (uint64_t) r0 * (uint64_t) (E >> 1),
                                               p_b3 + (uint64_t) r0 * (uint64_t) (E >> 3),
                                               p_lo2 + (uint64_t) r0 * (uint64_t) (E >> 2),
                                               p_b2 + (uint64_t) r0 * (uint64_t) (E >> 3), (int32_t) (r1 - r0), E);
                                },
                                1024);
                        } else {
                            pack_split(raw, p_hi4, p_b3, p_lo2, p_b2, V, E);
                        }
                        dev_part & hpt = parts_[(size_t) head_dev_];
                        ops_->copy(hpt.L, const_cast<uint8_t *>(plan_.dev.output.data) + md.off_streams, packed.data(),
                                   packed.size());
                        hpt.head_arg_dev =
                            static_cast<float *>(take(hpt, 33024u * sizeof(float), "head argmax scratch"));
                        hpt.f.head_arg_dev = hpt.head_arg_dev;
                        hpt.f.split_head   = true;
                        head_arg_pin_      = static_cast<uint64_t *>(
                            ops_->alloc(head_dev_, (size_t) n_dev_ * 16u * sizeof(uint64_t), q4_mem::host_pinned));
                        split_head_ = true;
                    }
                    const char * sh_env = std::getenv("MAYA_Q4_V70_SHARD_HEAD");
                    const bool   ok_sh  = n_dev_ > 1 && (sh_env == nullptr || sh_env[0] == '\0' || sh_env[0] != '0');
                    if (ok_sh) {
                        const int32_t        nblk   = (V + 127) / 128;
                        const int32_t        b_base = nblk / n_dev_;
                        const int32_t        b_rem  = nblk - b_base * n_dev_;
                        std::vector<int32_t> r0s((size_t) n_dev_), nrs((size_t) n_dev_);
                        int32_t              cur_r = 0;
                        for (int d = 0; d < n_dev_; ++d) {
                            const int32_t blks = b_base + (d < b_rem ? 1 : 0);
                            const int32_t nr   = std::min<int32_t>(blks * 128, V - cur_r);
                            r0s[(size_t) d]    = cur_r;
                            nrs[(size_t) d]    = nr;
                            cur_r += nr;
                        }
                        bool fits_all = (cur_r == V);
                        const q4_mem_knobs fitq_knobs = q4_mem_knobs_env();
                        for (int d = 0; d < n_dev_ && fits_all; ++d) {
                            if (nrs[(size_t) d] <= 0) {
                                fits_all = false;
                                break;
                            }
                            const uint64_t peer_w =
                                (d == head_dev_) ? 0ull
                                                 : (uint64_t) nrs[(size_t) d] * (uint64_t) E +
                                                       align_up((uint64_t) nrs[(size_t) d] * sizeof(uint16_t), 256);
                            const uint64_t need_d =
                                peer_w + (uint64_t) out_cap_ * (uint64_t) (E + nrs[(size_t) d]) * 4ull +
                                (256ull << 20);
                            if (ops_->info(d).mem_free <= need_d) {
                                fits_all = false;
                            }
                            const uint64_t cap_d = fitq_knobs.cap_for(d);
                            if (fits_all && cap_d > 0ull) {
                                const uint64_t op_res = maya::policy::reserve_for_device(
                                    opt_.vram_reserves, opt_.vram_reserve, (size_t) d);
                                const uint64_t dev_w_d =
                                    ((size_t) d < plan_.dev_bytes.size()) ? plan_.dev_bytes[(size_t) d] : 0ull;
                                const uint64_t used_d =
                                    (parts_[(size_t) d].alloc_bytes <= UINT64_MAX - dev_w_d)
                                        ? (parts_[(size_t) d].alloc_bytes + dev_w_d)
                                        : UINT64_MAX;
                                if (cap_d <= op_res || used_d >= (cap_d - op_res) ||
                                    (cap_d - op_res - used_d) <= need_d) {
                                    fits_all = false;
                                }
                            }
                        }
                        if (fits_all) {
                            for (int d = 0; d < n_dev_; ++d) {
                                dev_part &    pt = parts_[(size_t) d];
                                const int32_t r0 = r0s[(size_t) d];
                                const int32_t nr = nrs[(size_t) d];
                                pt.head_r0       = r0;
                                pt.head_nr       = nr;
                                pt.head_cur      = static_cast<float *>(
                                    take(pt, (uint64_t) out_cap_ * (uint64_t) E * sizeof(float), "sharded head input"));
                                pt.head_logits = static_cast<float *>(take(
                                    pt, (uint64_t) out_cap_ * (uint64_t) nr * sizeof(float), "sharded head logits"));
                                if (split_head_ && pt.head_arg_dev == nullptr) {
                                    pt.head_arg_dev = static_cast<float *>(
                                        take(pt, 33024u * sizeof(float), "sharded head argmax scratch"));
                                }
                                q4_fitq_slice_desc sd{};
                                sd.off_out_signs = UINT64_MAX;
                                sd.unit          = md.unit;
                                sd.centre256     = md.centre256;
                                sd.rot_in        = md.rot_in;
                                sd.rot_out       = 1;
                                sd.raw_n_out     = (d == head_dev_ && split_head_) ? V : nr;
                                sd.code          = md.code;
                                if (md.in_signs != nullptr) {
                                    const uint64_t sb = (((uint64_t) E + 31ull) / 32ull) * sizeof(uint32_t);
                                    uint32_t * ds = static_cast<uint32_t *>(take(pt, sb, "sharded head in_signs"));
                                    ops_->copy(pt.L, ds, md.in_signs, (size_t) sb);
                                    sd.in_signs = ds;
                                }
                                if (md.in_perm != nullptr) {
                                    const uint64_t pb = (uint64_t) E * sizeof(int32_t);
                                    int32_t * dp_d = static_cast<int32_t *>(take(pt, pb, "sharded head in_perm"));
                                    ops_->copy(pt.L, dp_d, md.in_perm, (size_t) pb);
                                    sd.in_perm = dp_d;
                                }
                                pt.head_w       = plan_.dev.output;
                                pt.head_w.n_out = nr;
                                if (d == head_dev_) {
                                    sd.off_streams    = split_head_ ? md.off_streams
                                                                    : (md.off_streams + (uint64_t) r0 * (uint64_t) E);
                                    sd.row_block      = split_head_ ? r0 : 0;
                                    sd.off_s_row      = md.off_s_row + (uint64_t) r0 * sizeof(uint16_t);
                                    pt.f.head_cur     = pt.head_cur;
                                    pt.f.skip_head_mm = true;
                                } else {
                                    const uint64_t str_b  = (uint64_t) nr * (uint64_t) E;
                                    const uint64_t sc_b   = (uint64_t) nr * sizeof(uint16_t);
                                    const uint64_t span_b = align_up(str_b + sc_b, 256);
                                    uint8_t * span = static_cast<uint8_t *>(take(pt, span_b, "sharded head weights"));
                                    if (split_head_) {
                                        const uint64_t       b_hi4 = (uint64_t) nr * (uint64_t) (E >> 1);
                                        const uint64_t       b_b3  = (uint64_t) nr * (uint64_t) (E >> 3);
                                        const uint64_t       b_lo2 = (uint64_t) nr * (uint64_t) (E >> 2);
                                        std::vector<uint8_t> sp((size_t) str_b);
                                        uint8_t * const      s_hi4 = sp.data();
                                        uint8_t * const      s_b3  = s_hi4 + b_hi4;
                                        uint8_t * const      s_lo2 = s_b3 + b_b3;
                                        uint8_t * const      s_b2  = s_lo2 + b_lo2;
                                        const uint8_t *      raw =
                                            md.span_base + md.off_streams + (uint64_t) r0 * (uint64_t) E;
                                        pack_split(raw, s_hi4, s_b3, s_lo2, s_b2, nr, E);
                                        ops_->copy(pt.L, span, sp.data(), (size_t) str_b);
                                    } else {
                                        ops_->copy(pt.L, span,
                                                   md.span_base + md.off_streams + (uint64_t) r0 * (uint64_t) E,
                                                   (size_t) str_b);
                                    }
                                    ops_->copy(pt.L, span + str_b, md.span_base + md.off_s_row + (uint64_t) r0 * 2ull,
                                               (size_t) sc_b);
                                    sd.off_streams = 0;
                                    sd.off_s_row   = str_b;
                                    pt.head_w.data = span;
                                }
                                q4_fitq_slice_desc * dev_sd = static_cast<q4_fitq_slice_desc *>(
                                    take(pt, sizeof(q4_fitq_slice_desc), "sharded head desc"));
                                ops_->copy(pt.L, dev_sd, &sd, sizeof(sd));
                                pt.head_w.fitq = dev_sd;
                            }
                            head_pin_rows_ = std::min<int32_t>(out_cap_, 8);
                            head_pin_      = static_cast<float *>(ops_->alloc(
                                head_dev_, (size_t) head_pin_rows_ * (size_t) V * sizeof(float), q4_mem::host_pinned));
                            sharded_head_  = true;
                        }
                    }
                }
            }
            // Row-shard GGUF output head across CUDA/HIP TP2/TP4/TP8 (homogeneous even split, or
            // capability-derived BW-weighted asymmetric split on heterogeneous GPUs such as 2:1)
            // when all cards have room. Supports all row-independent GGUF weight types cleanly.
            const bool output_row_indep =
                plan_.dev.output.data != nullptr && plan_.dev.output.row_bytes > 0 &&
                plan_.dev.output.type != q4::T_FITQ &&
                plan_.dev.output.n_out == (int32_t) hp.n_vocab &&
                plan_.dev.output.n_in == (int32_t) hp.n_embd;

            // Identify fastest GPU purely by measured/reported memory bandwidth & compute capability.
            int fastest_dev = head_dev_;
            double best_bw  = dev_bw_score(parts_[(size_t) head_dev_].di);
            double best_spd = dev_speed_score(parts_[(size_t) head_dev_].di);
            double min_bw   = best_bw > 0.0 ? best_bw : 1.0;
            double max_bw   = min_bw;
            for (int d = 0; d < n_dev_; ++d) {
                const double bw  = dev_bw_score(parts_[(size_t) d].di);
                const double spd = dev_speed_score(parts_[(size_t) d].di);
                if (bw > 0.0) {
                    min_bw = std::min(min_bw, bw);
                    max_bw = std::max(max_bw, bw);
                }
                const bool prefer_d =
                    (parts_[(size_t) fastest_dev].di.integrated && !parts_[(size_t) d].di.integrated) ||
                    (bw > 1.05 * best_bw) ||
                    (std::fabs(bw - best_bw) <= 0.05 * std::max(1.0, best_bw) && spd > best_spd);
                if (prefer_d) {
                    fastest_dev = d;
                    best_bw     = bw;
                    best_spd    = spd;
                }
            }

            if (!sharded_head_ && !split_head_ && n_dev_ >= 2 && n_dev_ <= 8 && !opt_.repeatable &&
                output_row_indep) {
                const char * sh_env = std::getenv("MAYA_Q4_GPU_SHARD_HEAD");
                if (sh_env == nullptr || sh_env[0] == '\0') {
                    sh_env = std::getenv("MAYA_Q4_V70_SHARD_HEAD");
                }
                const bool ok_sh = (sh_env == nullptr || sh_env[0] == '\0' || sh_env[0] != '0');
                if (ok_sh) {
                    const int32_t  V           = (int32_t) hp.n_vocab;
                    const int32_t  E           = (int32_t) hp.n_embd;
                    const uint64_t rb          = plan_.dev.output.row_bytes;
                    const int32_t  block_align = (V >= n_dev_ * 128) ? 128 : ((V >= n_dev_ * 32) ? 32 : 1);
                    const int32_t  nblk        = (V + block_align - 1) / block_align;
                    std::vector<int32_t> blks((size_t) n_dev_, 0);
                    const bool asym_bw = (max_bw > 1.25 * min_bw);
                    if (asym_bw) {
                        double bw_sum = 0.0;
                        for (int d = 0; d < n_dev_; ++d) {
                            bw_sum += std::max(1.0, dev_bw_score(parts_[(size_t) d].di));
                        }
                        std::vector<double> rem((size_t) n_dev_, 0.0);
                        int32_t assigned = 0;
                        for (int d = 0; d < n_dev_; ++d) {
                            const double ex =
                                (double) nblk * std::max(1.0, dev_bw_score(parts_[(size_t) d].di)) / bw_sum;
                            blks[(size_t) d] = (int32_t) std::floor(ex);
                            rem[(size_t) d]  = ex - (double) blks[(size_t) d];
                            assigned += blks[(size_t) d];
                        }
                        while (assigned < nblk) {
                            int best = 0;
                            for (int d = 1; d < n_dev_; ++d) {
                                if (rem[(size_t) d] > rem[(size_t) best]) best = d;
                            }
                            ++blks[(size_t) best];
                            rem[(size_t) best] = -1.0;
                            ++assigned;
                        }
                        if (nblk >= n_dev_) {
                            for (int d = 0; d < n_dev_; ++d) {
                                if (blks[(size_t) d] == 0) {
                                    int donor = 0;
                                    for (int k = 1; k < n_dev_; ++k) {
                                        if (blks[(size_t) k] > blks[(size_t) donor]) donor = k;
                                    }
                                    if (blks[(size_t) donor] > 1) {
                                        --blks[(size_t) donor];
                                        ++blks[(size_t) d];
                                    }
                                }
                            }
                        }
                    } else {
                        const int32_t b_base = nblk / n_dev_;
                        const int32_t b_rem  = nblk - b_base * n_dev_;
                        for (int d = 0; d < n_dev_; ++d) {
                            blks[(size_t) d] = b_base + (d < b_rem ? 1 : 0);
                        }
                    }
                    std::vector<int32_t> r0s((size_t) n_dev_), nrs((size_t) n_dev_);
                    int32_t              cur_r = 0;
                    for (int d = 0; d < n_dev_; ++d) {
                        const int32_t nr = std::min<int32_t>(blks[(size_t) d] * block_align, V - cur_r);
                        r0s[(size_t) d]  = cur_r;
                        nrs[(size_t) d]  = nr;
                        cur_r += nr;
                    }
                    const q4_mem_knobs head_knobs = q4_mem_knobs_env();
                    const int32_t eff_top_cap_est = std::max<int32_t>(top_cap_, std::min<int32_t>(out_cap_, 16));
                    const uint64_t top_need_est   =
                        (eff_top_cap_est > 0)
                            ? ((uint64_t) eff_top_cap_est * (uint64_t) (Q4A_ROW_NB + 1) * (uint64_t) (Q4A_ROW_K + 1) *
                               sizeof(q4a_top))
                            : 0ull;
                    bool fits_all = (cur_r == V);
                    for (int d = 0; d < n_dev_ && fits_all; ++d) {
                        if (nrs[(size_t) d] <= 0) {
                            fits_all = false;
                            break;
                        }
                        const uint64_t peer_w = (d == head_dev_) ? 0ull : (uint64_t) nrs[(size_t) d] * rb;
                        const uint64_t need_d = peer_w +
                                                (uint64_t) out_cap_ * (uint64_t) (E + nrs[(size_t) d]) * 4ull +
                                                top_need_est + (128ull << 20);
                        const q4_dev_info di_d = ops_->info(d);
                        const uint64_t op_res  =
                            maya::policy::reserve_for_device(opt_.vram_reserves, opt_.vram_reserve, (size_t) d);
                        if (di_d.mem_total > 0ull) {
                            if (di_d.mem_free <= op_res || (di_d.mem_free - op_res) <= need_d) {
                                fits_all = false;
                            }
                        }
                        const uint64_t cap_d = head_knobs.cap_for(d);
                        if (fits_all && cap_d > 0ull) {
                            // P1-07: include plan_.dev_bytes resident weights in native Qwen head cap checks.
                            const uint64_t dev_w_d =
                                ((size_t) d < plan_.dev_bytes.size()) ? plan_.dev_bytes[(size_t) d] : 0ull;
                            const uint64_t used_d =
                                (parts_[(size_t) d].alloc_bytes <= UINT64_MAX - dev_w_d)
                                    ? (parts_[(size_t) d].alloc_bytes + dev_w_d)
                                    : UINT64_MAX;
                            if (cap_d <= op_res || used_d >= (cap_d - op_res) ||
                                (cap_d - op_res - used_d) <= need_d) {
                                fits_all = false;
                            }
                        }
                    }
                    if (fits_all) {
                        const int32_t eff_top_cap = std::max<int32_t>(top_cap_, std::min<int32_t>(out_cap_, 16));
                        if (top_cap_ < eff_top_cap) top_cap_ = eff_top_cap;
                        for (int d = 0; d < n_dev_; ++d) {
                            dev_part &    pt = parts_[(size_t) d];
                            const int32_t r0 = r0s[(size_t) d];
                            const int32_t nr = nrs[(size_t) d];
                            pt.head_r0       = r0;
                            pt.head_nr       = nr;
                            pt.head_cur      = static_cast<float *>(
                                take(pt, (uint64_t) out_cap_ * (uint64_t) E * sizeof(float), "sharded head input"));
                            pt.head_logits = static_cast<float *>(
                                take(pt, (uint64_t) out_cap_ * (uint64_t) nr * sizeof(float), "sharded head logits"));
                            if (eff_top_cap > 0) {
                                pt.head_top_scratch = take(
                                    pt, (uint64_t) eff_top_cap * Q4A_ROW_NB * (Q4A_ROW_K + 1) * sizeof(q4a_top),
                                    "sharded head top-k scratch");
                                pt.head_top_out = static_cast<q4a_top *>(
                                    take(pt, (uint64_t) eff_top_cap * (Q4A_ROW_K + 1) * sizeof(q4a_top),
                                         "sharded head top-k lists"));
                            }
                            pt.head_w       = plan_.dev.output;
                            pt.head_w.n_out = nr;
                            if (d == head_dev_) {
                                pt.head_w.data    = plan_.dev.output.data + (uint64_t) r0 * rb;
                                pt.f.head_cur     = pt.head_cur;
                                pt.f.skip_head_mm = true;
                            } else {
                                const uint64_t wb = (uint64_t) nr * rb;
                                uint8_t *      pw = static_cast<uint8_t *>(take(pt, wb, "sharded head weights"));
                                ops_->copy_peer(d, pw, head_dev_, plan_.dev.output.data + (uint64_t) r0 * rb, wb);
                                pt.head_w.data = pw;
                            }
                        }
                        head_pin_rows_ = std::min<int32_t>(out_cap_, 8);
                        if (parts_[0].di.backend != "emu") {
                            try {
                                head_pin_ = static_cast<float *>(ops_->alloc(
                                    head_dev_, (size_t) head_pin_rows_ * (size_t) V * sizeof(float), q4_mem::host_pinned));
                            } catch (...) {
                                head_pin_ = nullptr;
                            }
                        }
                        sharded_head_ = true;
                    }
                }
            }

            // Place unsharded lm_head on the faster GPU (by measured/reported capability) whenever
            // head sharding is off (e.g. --repeatable or MAYA_Q4_GPU_SHARD_HEAD=0) and a faster
            // GPU != head_dev_ has sufficient VRAM headroom.
            if (!sharded_head_ && !split_head_ && n_dev_ > 1 && output_row_indep && fastest_dev != head_dev_) {
                const double head_bw  = dev_bw_score(parts_[(size_t) head_dev_].di);
                const double head_spd = dev_speed_score(parts_[(size_t) head_dev_].di);
                const bool strictly_faster =
                    (best_bw > 1.15 * std::max(1.0, head_bw)) || (best_spd > 1.15 * std::max(1.0, head_spd));
                if (strictly_faster) {
                    const int32_t  V      = (int32_t) hp.n_vocab;
                    const int32_t  E      = (int32_t) hp.n_embd;
                    const uint64_t rb     = plan_.dev.output.row_bytes;
                    const uint64_t wb     = (uint64_t) V * rb;
                    const uint64_t top_need_f =
                        (top_on_ && top_cap_ > 0)
                            ? ((uint64_t) top_cap_ * (uint64_t) (Q4A_ROW_NB + 1) * (uint64_t) (Q4A_ROW_K + 1) *
                               sizeof(q4a_top))
                            : 0ull;
                    const uint64_t am_need_f =
                        !opt_.repeatable
                            ? ((uint64_t) out_cap_ * (64ull * 16ull + sizeof(int32_t)))
                            : 0ull;
                    const uint64_t need_f = wb + (uint64_t) out_cap_ * (uint64_t) (E + V) * 4ull +
                                            top_need_f + am_need_f + (128ull << 20);
                    const uint64_t need_h = (uint64_t) out_cap_ * (uint64_t) E * sizeof(float);
                    const q4_mem_knobs rel_knobs = q4_mem_knobs_env();
                    auto dev_has_headroom = [&](int dev_i, uint64_t need_b) -> bool {
                        const q4_dev_info di_x = ops_->info(dev_i);
                        const uint64_t op_res =
                            maya::policy::reserve_for_device(opt_.vram_reserves, opt_.vram_reserve, (size_t) dev_i);
                        if (di_x.mem_total > 0ull) {
                            if (di_x.mem_free <= op_res || (di_x.mem_free - op_res) <= need_b) {
                                return false;
                            }
                        }
                        const uint64_t cap_x = rel_knobs.cap_for(dev_i);
                        if (cap_x > 0ull) {
                            // P1-07: include plan_.dev_bytes resident weights in native Qwen head cap checks.
                            const uint64_t dev_w_x =
                                ((size_t) dev_i < plan_.dev_bytes.size()) ? plan_.dev_bytes[(size_t) dev_i] : 0ull;
                            const uint64_t used_x =
                                (parts_[(size_t) dev_i].alloc_bytes <= UINT64_MAX - dev_w_x)
                                    ? (parts_[(size_t) dev_i].alloc_bytes + dev_w_x)
                                    : UINT64_MAX;
                            if (cap_x <= op_res || used_x >= (cap_x - op_res) ||
                                (cap_x - op_res - used_x) <= need_b) {
                                return false;
                            }
                        }
                        return true;
                    };
                    if (dev_has_headroom(fastest_dev, need_f) && dev_has_headroom(head_dev_, need_h)) {
                        dev_part & hpt = parts_[(size_t) head_dev_];
                        dev_part & fpt = parts_[(size_t) fastest_dev];
                        hpt.head_cur = static_cast<float *>(
                            take(hpt, (uint64_t) out_cap_ * (uint64_t) E * sizeof(float), "relocated head src input"));
                        fpt.head_r0  = 0;
                        fpt.head_nr  = V;
                        fpt.head_cur = static_cast<float *>(
                            take(fpt, (uint64_t) out_cap_ * (uint64_t) E * sizeof(float), "relocated head input"));
                        fpt.head_logits = static_cast<float *>(
                            take(fpt, (uint64_t) out_cap_ * (uint64_t) V * sizeof(float), "relocated head logits"));
                        if (top_on_ && top_cap_ > 0) {
                            fpt.head_top_scratch = take(
                                fpt, (uint64_t) top_cap_ * Q4A_ROW_NB * (Q4A_ROW_K + 1) * sizeof(q4a_top),
                                "relocated head top-k scratch");
                            fpt.head_top_out = static_cast<q4a_top *>(
                                take(fpt, (uint64_t) top_cap_ * (Q4A_ROW_K + 1) * sizeof(q4a_top),
                                     "relocated head top-k lists"));
                        }
                        if (!opt_.repeatable) {
                            fpt.head_argmax_scratch = take(
                                fpt, (uint64_t) out_cap_ * 64ull * 16ull, "relocated head argmax scratch");
                            fpt.head_argmax_out = static_cast<int32_t *>(
                                take(fpt, (uint64_t) out_cap_ * sizeof(int32_t), "relocated head argmax out"));
                        }
                        uint8_t * pw = static_cast<uint8_t *>(take(fpt, wb, "relocated head weights"));
                        ops_->copy_peer(fastest_dev, pw, head_dev_, plan_.dev.output.data, wb);
                        fpt.head_w        = plan_.dev.output;
                        fpt.head_w.data   = pw;
                        hpt.f.head_cur    = hpt.head_cur;
                        hpt.f.skip_head_mm = true;
                        lm_head_dev_      = fastest_dev;
                        relocated_head_   = true;
                    }
                }
            }
        }
        sync_all();
        return notes;
    }

    void unplace() { release_placement_resources_noexcept(/*include_taps=*/false); }

    // Several buffers in as few allocations as the device's largest allocation allows, each at a 256-byte-aligned
    // address (a device that names no largest allocation: a sixteenth of its memory an allocation, as q4w_upload).
    std::vector<void *> take_pooled(dev_part & pt, const std::vector<uint64_t> & bytes, const char * what) {
        const uint64_t cap = pt.di.max_alloc > 0 ? pt.di.max_alloc
                                                 : pt.di.mem_total > 0 ? pt.di.mem_total / 16 : UINT64_MAX;
        std::vector<void *> out(bytes.size(), nullptr);
        for (size_t i = 0; i < bytes.size();) {
            uint64_t total = 0;
            size_t   j     = i;
            while (j < bytes.size()) {
                const uint64_t need = align_up(std::max<uint64_t>(bytes[j], 16), 256);
                if (j > i && (need > cap || total > cap - need)) {
                    break;
                }
                total += need;
                ++j;
            }
            uint8_t * base = static_cast<uint8_t *>(take(pt, total, what));
            uint64_t  off  = 0;
            for (size_t k = i; k < j; ++k) {
                out[k] = base + off;
                off += align_up(std::max<uint64_t>(bytes[k], 16), 256);
            }
            i = j;
        }
        return out;
    }

    void * take(dev_part & pt, uint64_t bytes, const char * what) {
        void * p = nullptr;
        try {
            p = ops_->alloc(pt.dev, (size_t) std::max<uint64_t>(bytes, 16), q4_mem::device);
        } catch (const std::exception & e) {
            throw error(std::string("GPU backend: while placing ") + what + " (" + fmt_mib(bytes) + ") on device " +
                        std::to_string(pt.dev) + ": " + e.what() +
                        " - a shorter --max-context, --kv q8 or more --reserve-gb leaves the card the room (the routed "
                        "experts that no longer fit are kept in RAM)");
        }
        pt.allocs.push_back(p);
        pt.alloc_bytes += bytes;
        return p;
    }

    // ---- experts placed by use ---------------------------------------------------------------------------------
    //
    // The most used experts live in VRAM, and they are moved as use shifts (q4_dev_tiers.h, "placement by use while
    // running"). Every step of up to q4_sel_log_rows inputs leaves its picks in a device log (q4_dev_forward.h);
    // after the step the host reads the log, counts, and swaps RAM-held experts that have become hotter than a
    // VRAM-held one of the same sizes. The time a step may spend swapping is the share of its picks that were not
    // served from VRAM, of the step's own time: a model whose picks all hit VRAM spends nothing, one that has just
    // changed subject spends up to what the misses cost it anyway. The counts are the expert profile, written
    // beside the calibration store when the backend closes and read at the next start.
    //   MAYA_Q4_GPU_EXPERT_SWAP=auto|on|off   auto (default): on
    // A --repeatable run keeps the placement it started with.
    // THE PROMPT CHUNK FROM THE SIZES. A larger chunk reads a prompt faster (an expert held in RAM crosses the bus
    // once a chunk) but its scratch takes VRAM. With the scratch lent to experts whenever no chunk is being read, the
    // only time that VRAM is missed is during the prompt itself, so the rule needs no card size:
    //   1. the largest chunk with which the whole model still fits in VRAM: nothing is given up for it;
    //   2. when the model does not fit whatever the chunk: the largest chunk whose scratch fits beside the weights
    //      that must be on the card (everything but the routed experts).
    // Candidates: the default chunk, twice and four times it (the two sizes the engine has always used, and the one
    // between). Sizes are this model's on these devices: weights from the plan, scratch from the forward's own
    // buffer list for each candidate, the attention cache at the asked context.
    // `kept`: the chunk this PC picked at an earlier start (0: none); it stands while its scratch still fits beside
    // the weights that must be in VRAM.
    int32_t chunk_from_sizes(const std::vector<q4_dev_info> & dis, const q4::os::memory_info & mi,
                             const q4_mem_knobs & knobs, const q4::gpu_backend_options & opt, std::string & note,
                             int32_t kept = 0) const {
        const q4::hparams & hp   = m_.hp();
        const int32_t       base = (int32_t) opt.n_ubatch;
        q4w_options         wo;
        wo.mtp     = opt.mtp;
        wo.embd    = 0;
        wo.backend = dis[0].backend;
        wo.dense8  = q4_gpu_dense8_active(q4_gpu_dense8_env(), m_.file().is_fitq(), opt.repeatable);
        {
            const char * mq     = std::getenv("MAYA_Q4_GPU_MTP_Q4");
            const bool   mq_env = (mq == nullptr || std::atoi(mq) != 0);
            wo.mtp_q4 = mq_env && opt.mtp && dis.size() == 1 && !opt.repeatable &&
                        (dis[0].backend == "cuda" ||
                         (dis[0].backend == "hip" && dis[0].arch.compare(0, 7, "gfx1100") == 0));
        }
        uint64_t all = 0, experts = 0, usable = 0;
        try {
            const q4w_plan p = q4w_make_plan(m_, wo);
            for (uint64_t x : p.dev_bytes) {
                all += x;
            }
            for (const q4w_tensor & t : p.tensors) {
                if (t.experts && t.kind == q4w_kind::raw) {
                    experts += t.bytes;
                }
            }
        } catch (const std::exception &) {
            return base;  // (the plan proper reports what is wrong)
        }
        for (size_t d = 0; d < dis.size(); ++d) {
            usable += q4_dev_usable(dis[d], opt.vram_reserve, mi, knobs.cap_for((int) d));
        }
        uint64_t kv = 0;
        for (uint32_t il = 0; il < hp.n_layer && il < hp.is_recr.size(); ++il) {
            if (!hp.is_recr[il]) {
                kv += cell_kv_bytes((int32_t) il) * (uint64_t) opt.n_ctx * (uint64_t) std::max(1, opt.n_seq_max);
            }
        }
        const int64_t k0    = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const auto    fixed = [&](int32_t T) {
            uint64_t f = kv;
            if (opt.kv_override || opt.kv_resident) {
                const q4::kv_config q8{q4::kv_format::q8, q4::kv_format::q8};
                const auto kl = q4_plan_kv(hp, 0, (int32_t) hp.n_layer, opt.mtp, opt.kv_override.value_or(q8),
                                           opt.n_ctx, T, opt.kv_resident);
                const uint64_t pages = ((uint64_t) opt.n_ctx + kl.page_cells - 1) / kl.page_cells;
                f = kl.vram_per_slot(pages) * opt.n_seq_max;
            }
            for (size_t d = 0; d < dis.size(); ++d) {
                const bool head = d + 1 == dis.size();
                for (uint64_t x :
                     q4_dev_forward_bufs(m_, T, opt.n_ctx, opt.mtp && head, true, dev_attn_slots(dis[d]))) {
                    f += 4 * x + 256;
                }
                f += 4 * fitq_scratch_floats(hp, T, k0, &dis[d].caps) + 4 * (uint64_t) q4_dev_forward_ints(m_, T, opt.n_ctx);
                if (fast_mask_ != 0) {
                    f += 4 * fast_scratch_floats(hp, T, k0);
                }
                if (head) {
                    f += 4 * std::min<uint64_t>(64, (uint64_t) T) * hp.n_vocab;
                }
                if ((dis[d].backend == "cuda" || dis[d].backend == "hip") && prefill_ != 0) {
                    f += q4_dev_tc_budget(m_, T, opt.n_ctx, head, opt.mtp && head).bytes();
                }
                f += 64ull << 20;
            }
            return f;
        };
        const int32_t cands[3] = {std::min(4 * base, 4096), std::min(2 * base, 4096), base};
        if (kept > 0 && (kept == cands[0] || kept == cands[1] || kept == cands[2]) &&
            all - std::min(all, experts) + fixed(kept) <= usable) {
            note = "prompt chunk " + std::to_string(kept) + " (as this PC picked for this model before)";
            return kept;
        }
        for (int32_t T : cands) {
            if (all + fixed(T) <= usable) {
                note = "prompt chunk " + std::to_string(T) + " (the largest with which the whole model fits in VRAM)";
                return T;
            }
        }
        for (int32_t T : cands) {
            if (all - std::min(all, experts) + fixed(T) <= usable) {
                note = "prompt chunk " + std::to_string(T) +
                       " (the largest whose scratch fits beside the weights that must be in VRAM; it is lent to "
                       "experts between prompts)";
                return T;
            }
        }
        return base;
    }

    // SPARE VRAM LENT TO EXPERTS (q4_dev_tiers.h). Two kinds of device memory idle most of the time: the prompt
    // chunks' scratch while tokens are decoded (short steps run on a small set of their own, small_scope), and the
    // pages of the attention cache the context has not reached. Both are handed to the tiers as blocks; the scratch
    // is taken back before any step that uses the full set and given again at the next short step, a page when a
    // sequence takes it. What is idle is read from the running backend (the page allocator's free list, the kind
    // of step), never assumed.
    //   MAYA_Q4_GPU_EXPERT_LEND=auto|on|off   auto (default): on for a FITQ model whose experts are placed by use,
    //                                         off for a GGUF model (its A/B showed no gain; "on" asks for it)
    bool expert_lend_wanted() const {
        if (!expert_swap_wanted()) {
            return false;
        }
        if (const char * v = std::getenv("MAYA_Q4_GPU_EXPERT_LEND"); v != nullptr && *v != 0 && std::string(v) != "auto") {
            return std::string(v) != "off" && std::string(v) != "0";
        }
        // auto: a FITQ model. On a GGUF model the idle memory is a few percent of the experts in VRAM and the A/B
        // showed no gain outside the noise (same tokens either way), so its behaviour stays as it was; "on" asks for it.
        return m_.file().is_fitq();
    }

    // Runs a short step on the part's small scratch set: swapped in for the scope, back at its end.
    struct small_scope {
        dev_part & pt;
        bool       on;
        small_scope(dev_part & p, bool want) : pt(p), on(want && !p.small_buf.empty()) { flip(); }
        ~small_scope() { flip(); }
        small_scope(const small_scope &)             = delete;
        small_scope & operator=(const small_scope &) = delete;
        void flip() {
            if (on) {
                pt.f.buf.swap(pt.small_buf);
                std::swap(pt.f.dev_i32, pt.small_i32);
                std::swap(pt.f.T_cap, pt.t_small);
            }
        }
    };

    // Before a step of T inputs that runs on the full scratch set: the experts staged where that step writes go back
    // to RAM. A step writes the first q4_dev_forward_bufs(T) floats of each buffer (the forward lays its rows out by
    // the step's own T; the one buffer it lays out by the capacity is smaller than an expert and holds no block), so a
    // short prompt takes back a small part and a full chunk all of it. MAYA_Q4_GPU_EXPERT_LEND_CHECK=1 compares every
    // staged expert with its RAM copy after each step (use_step).
    // before a step of a pipelined micro-batch on this part
    void pipe_step_prep(dev_part & pt, int64_t T) {
        spare_scratch_out(pt, T);
        if (pt.f.lane != nullptr) {
            pt.f.lane->on = false;  // (RAM-held experts are read by the card in these steps)
        }
    }
    void spare_scratch_out(dev_part & pt, int64_t T) {
        if (pt.scratch_blocks.empty() || !tiers_) {
            return;
        }
        const std::vector<uint64_t> need =
            q4_dev_forward_bufs(m_, (int32_t) std::min<int64_t>(T, Tc_), opt_.n_ctx, pt.has_mtp, pt.has_ple,
                                pt.f.attn_slots_max);
        std::vector<int> ids;
        for (size_t k = 0; k < pt.scratch_blocks.size(); ++k) {
            const size_t i = (size_t) pt.scratch_at[k].first;
            if (tiers_->spare_live(pt.scratch_blocks[k]) &&
                (i >= need.size() || pt.scratch_at[k].second < need[i] * sizeof(float))) {
                ids.push_back(pt.scratch_blocks[k]);
            }
        }
        if (!ids.empty()) {
            tiers_->spare_out_ids(pt.L, ids);
            pt.scratch_out = true;
        }
        if (is_wsl2_sycl_ && T >= 256 && pt.f.lane != nullptr && pt.f.lane->layer_graphs.size() > 1) {
            // Reclaim multi-T Level Zero decode command graphs before large prompt chunks so GDDR6 stays below WDDM
            // eviction thresholds during 2K/8K prompt reads.
            pt.f.lane->drop_graphs(ops_.get());
        }
    }

    // The cache pages a sequence took since the last look are needed back, the ones it gave up can be lent. Called
    // wherever pages change hands, before anything is written to them.
    void spare_kv_sync() {
        if (!lend_on_ || !tiers_ || !pages_ || pages_->version() == kv_lend_ver_) {
            return;
        }
        kv_lend_ver_ = pages_->version();
        std::vector<uint8_t> is_free((size_t) n_s_ * (size_t) max_pg_, 0);
        for (int32_t pg : pages_->free_list()) {
            if (pg >= 0 && (size_t) pg < is_free.size()) {
                is_free[(size_t) pg] = 1;
            }
        }
        for (dev_part & pt : parts_) {
            for (size_t pg = 0; pg < pt.kv_block.size() && pg < is_free.size(); ++pg) {
                const int  id   = pt.kv_block[pg];
                const bool live = tiers_->spare_live(id);
                if (live && !is_free[pg]) {
                    tiers_->spare_out(pt.L, id);
                } else if (!live && is_free[pg]) {
                    tiers_->spare_in(id);
                }
            }
        }
    }

    bool expert_swap_wanted() const {
        if (opt_.repeatable) {
            return false;
        }
        if (const char * v = std::getenv("MAYA_Q4_GPU_EXPERT_SWAP"); v != nullptr && *v != 0) {
            return std::string(v) != "off" && std::string(v) != "0";
        }
        return true;
    }

    // the calibration tool's profile_path: beside the store; "expert-profile-<quant>.bin" for a store named
    // "<module>-calibration-<quant>.<ext>", else "expert-profile.bin". Empty without a store.
    std::string profile_beside_store() const {
        if (opt_.cal_file.empty()) {
            return std::string();
        }
        const size_t      cut  = opt_.cal_file.find_last_of("/\\");
        const std::string dir  = cut == std::string::npos ? std::string() : opt_.cal_file.substr(0, cut + 1);
        std::string       stem = cut == std::string::npos ? opt_.cal_file : opt_.cal_file.substr(cut + 1);
        const size_t      dot  = stem.find_last_of('.');
        if (dot != std::string::npos) {
            stem.resize(dot);
        }
        const std::string base = std::string(m_.program().id()) + "-calibration-";
        const std::string q    = stem.compare(0, base.size(), base) == 0 ? stem.substr(base.size()) : std::string();
        return dir + (q.empty() ? std::string("expert-profile.bin") : "expert-profile-" + q + ".bin");
    }

    // (any layer count: a profile holds every layer of the model, a start reads the ones it plans)
    static bool profile_fits(const std::string & path, uint32_t n_expert) {
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
        std::string   tag;
        uint64_t      np = 0, ne = 0;
        return f && (f >> tag >> np >> ne) && tag == "q4-expert-profile" && np > 0 && ne == n_expert;
    }

    // the selection logs of every part, in the full set's layout and in the small set's
    void clear_sel_logs() {
        for (dev_part & pt : parts_) {
            ops_->fill(pt.L, q4_dev_forward_sel_log(pt.f), 0xff,
                       (size_t) (q4_dev_forward_sel_log_ints(m_) + q4_dev_forward_sel_chunk_ints(m_, Tc_)) *
                           sizeof(int32_t));
            if (!pt.small_buf.empty()) {
                small_scope sc(pt, true);
                ops_->fill(pt.L, q4_dev_forward_sel_log(pt.f), 0xff,
                           (size_t) q4_dev_forward_sel_log_ints(m_) * sizeof(int32_t));
            }
        }
    }

    void use_line(const char * when) const {
        const uint64_t v = tiers_->picks_vram(), o = tiers_->picks_other();
        std::fprintf(stderr,
                     "maya-core: expert picks %s: %.1f%% served from VRAM (%llu of %llu), %llu swaps in %.3f s "
                     "(%.3f s on the bus), %llu counted steps, lead factor %.0f; %llu experts staged in %llu MiB of lent "
                     "VRAM (%llu MiB lent, %llu stagings, %llu checks)\n",
                     when, v + o > 0 ? 100.0 * (double) v / (double) (v + o) : 100.0, (unsigned long long) v,
                     (unsigned long long) (v + o), (unsigned long long) tiers_->swaps(), tiers_->swap_seconds(),
                     tiers_->swap_bus_seconds(), (unsigned long long) use_steps_, tiers_->lead_factor(),
                     (unsigned long long) tiers_->spare_staged(), (unsigned long long) (tiers_->spare_staged_bytes() >> 20),
                     (unsigned long long) (tiers_->spare_live_bytes() >> 20),
                     (unsigned long long) tiers_->spare_stagings(), (unsigned long long) lend_checks_);

    }

    // T: the step's inputs; step: the seconds it took (queued work and the read of its results)
    void use_step(int64_t T, double step, bool sel_pre_copied = false) {
        if (!swap_on_ || !tiers_ || tiers_->n_ram() == 0 || use_paused_) {
            return;
        }
        const bool chunk = T > q4_sel_log_rows;  // a prompt chunk: its picks come as counts by expert
        using clk = std::chrono::steady_clock;
        const q4::hparams & hp   = m_.hp();
        const int64_t       k0   = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const size_t        n    = (size_t) q4_dev_forward_sel_log_ints(m_);
        const size_t        n_ch = chunk ? (size_t) hp.n_layer_all * (size_t) Tc_ * (size_t) k0 : 0;
        const uint64_t      v0 = tiers_->picks_vram(), o0 = tiers_->picks_other();
        sel_host_.resize(n);
        struct seen_layer {
            dev_part * pt;
            int        il;
        };
        std::vector<seen_layer> layers;
        if (chunk) {
            chunk_s_ = step;
        }
        if (lend_check_) {
            for (dev_part & pt : parts_) {
                const uint64_t bad = tiers_->spare_check(pt.L, pt.dev);
                if (bad > 0) {
                    throw q4::error("lent VRAM: " + std::to_string(bad) + " staged experts differ from their RAM copy "
                                    "after a step of " + std::to_string(T) + " inputs");
                }
                ++lend_checks_;
            }
        }
        for (dev_part & pt : parts_) {
            if (!chunk && pt.scratch_out && !pt.scratch_blocks.empty()) {
                // the first short step after prompt chunks: the full scratch set is idle again and takes the hottest
                // RAM-held experts, for at most as long as the last chunk took
                tiers_->spare_in_group(pt.dev, 0);
                pt.scratch_out = false;
                tiers_->spare_fill(pt.L, pt.dev, std::max(step, chunk_s_));
            }
            small_scope     layout(pt, !chunk);  // (a short step's log is in the small set's layout)
            int32_t * const log = q4_dev_forward_sel_log(pt.f);
            if (!chunk && sel_pre_copied && sel_pin_ != nullptr) {
                const size_t n_rows = (size_t) q4_dev_forward_sel_rows_ints(m_);
                std::memcpy(sel_host_.data(), sel_pin_, n_rows * sizeof(int32_t));
                ops_->fill(pt.L, log, 0xff, n_rows * sizeof(int32_t));
            } else if (!chunk && is_wsl2_sycl_) {
                const size_t n_rows = (size_t) q4_dev_forward_sel_rows_ints(m_);
                ops_->copy(pt.L, sel_host_.data(), log, n_rows * sizeof(int32_t));
                ops_->fill(pt.L, log, 0xff, n_rows * sizeof(int32_t));
            } else {
                ops_->copy(pt.L, sel_host_.data(), log, n * sizeof(int32_t));  // (done when it returns)
                ops_->fill(pt.L, log, 0xff, n * sizeof(int32_t));
            }
            bool need_ch = false;
            if (n_ch > 0) {  // a chunk on the per-slot path left its selections, a layer each (rows past T: no pick)
                need_ch = !is_wsl2_sycl_;
                if (!need_ch) {
                    for (uint32_t il = 0; il < hp.n_layer && il < plan_.layer_dev.size(); ++il) {
                        if (&parts_[(size_t) plan_.layer_dev[il]] != &pt) {
                            continue;
                        }
                        const int32_t * cnt = sel_host_.data() + (size_t) q4_dev_forward_sel_rows_ints(m_) +
                                              (size_t) il * (size_t) hp.n_expert;
                        if (cnt[0] < 0) {
                            need_ch = true;
                            break;
                        }
                    }
                }
                if (need_ch) {
                    chunk_host_.resize(n_ch);
                    int32_t * const cl = q4_dev_forward_sel_chunk(pt.f);
                    ops_->copy(pt.L, chunk_host_.data(), cl, n_ch * sizeof(int32_t));
                    ops_->fill(pt.L, cl, 0xff, n_ch * sizeof(int32_t));
                }
            }
            for (uint32_t il = 0; il < hp.n_layer_all && il < plan_.layer_dev.size(); ++il) {
                if (&parts_[(size_t) plan_.layer_dev[il]] != &pt) {
                    continue;
                }
                if (chunk) {
                    int32_t * const cnt = sel_host_.data() + (size_t) q4_dev_forward_sel_rows_ints(m_) +
                                          (size_t) il * (size_t) hp.n_expert;
                    if (cnt[0] < 0 && need_ch) {
                        // the per-slot path: count its selection here
                        const int32_t * sl   = chunk_host_.data() + (size_t) il * (size_t) Tc_ * (size_t) k0;
                        const int64_t   k_il = std::min<int64_t>(k0, il < hp.n_expert_used.size() ? hp.n_expert_used[il] : k0);
                        if (sl[0] >= 0) {
                            std::fill(cnt, cnt + hp.n_expert, 0);
                            for (int64_t t = 0; t < T && t < Tc_; ++t) {
                                for (int64_t j = 0; j < k_il; ++j) {
                                    const int32_t x = sl[t * k0 + j];
                                    if (x >= 0 && (uint32_t) x < hp.n_expert) {
                                        ++cnt[x];
                                    }
                                }
                            }
                        }
                    }
                    if (cnt[0] >= 0) {  // (the layer's counts: the batched path wrote them, or the lines above)
                        tiers_->note_counts((int) il, cnt, hp.n_expert);
                        // its picked experts as a list, for the swaps below
                        int32_t * const rows = sel_host_.data() + (size_t) il * q4_sel_log_rows * (size_t) k0;
                        int64_t         m    = 0;
                        std::vector<std::pair<int32_t, int32_t>> hot;
                        for (uint32_t e = 0; e < hp.n_expert; ++e) {
                            if (cnt[e] > 0) {
                                hot.emplace_back(-cnt[e], (int32_t) e);
                            }
                        }
                        std::sort(hot.begin(), hot.end());
                        for (int64_t q = 0; q < q4_sel_log_rows * k0; ++q) {
                            rows[q] = q < (int64_t) hot.size() ? hot[(size_t) q].second : -1;
                            m += rows[q] >= 0 ? 1 : 0;
                        }
                        if (m > 0) {
                            layers.push_back({&pt, (int) il});
                        }
                    }
                    continue;
                }
                const int64_t   k_il = std::min<int64_t>(k0, il < hp.n_expert_used.size() ? hp.n_expert_used[il] : k0);
                int32_t * const rows = sel_host_.data() + (size_t) il * q4_sel_log_rows * (size_t) k0;
                bool            any  = false;
                for (int64_t t = 0; t < q4_sel_log_rows; ++t) {
                    for (int64_t j = k_il; j < k0; ++j) {
                        rows[t * k0 + j] = -1;  // slots past the layer's own count hold no pick
                    }
                    any = any || rows[t * k0] >= 0;
                }
                if (any) {
                    tiers_->note_picks((int) il, rows, q4_sel_log_rows * k0);
                    layers.push_back({&pt, (int) il});
                }
            }
            // this part's swaps, within the time the misses of this step are worth
            const uint64_t dv = tiers_->picks_vram() - v0, d_o = tiers_->picks_other() - o0;
            double budget     = dv + d_o > 0 ? step * (double) d_o / (double) (dv + d_o) : 0.0;
            if (chunk && pt.di.backend == "cuda" && pt.di.cc >= 60 && pt.di.cc < 70 && budget > 0.05) {
                budget = 0.05;  // Pascal: cap mid-prompt swap churn; counts still train decode & spare_fill
            }

            for (const seen_layer & sl : layers) {
                if (sl.pt != &pt || budget <= 0.0) {
                    continue;
                }
                const auto t0 = clk::now();
                tiers_->rebalance(pt.L, sl.il, sel_host_.data() + (size_t) sl.il * q4_sel_log_rows * (size_t) k0,
                                  q4_sel_log_rows * k0, budget);
                budget -= std::chrono::duration<double>(clk::now() - t0).count();
            }
        }
        use_win_[0] += tiers_->picks_vram() - v0;
        use_win_[1] += tiers_->picks_other() - o0;
        // old use fades: the recent counts are halved every sixteen turns of a layer's experts through its picks
        const uint64_t every = (uint64_t) std::max<int64_t>(1, (int64_t) hp.n_expert / std::max<int64_t>(k0, 1)) * 16;
        ++use_steps_;
        // MAYA_Q4_GPU_RAM_EXPERTS_STATS=2: the share of the last 64 counted steps, as the model runs
        if (use_steps_ % 64 == 0) {
            if (const char * e = std::getenv("MAYA_Q4_GPU_RAM_EXPERTS_STATS"); e != nullptr && std::atoi(e) >= 2) {
                std::fprintf(stderr,
                             "maya-core: expert picks, steps %llu to %llu: %.1f%% served from VRAM, %llu swaps so far\n",
                             (unsigned long long) (use_steps_ - 63), (unsigned long long) use_steps_,
                             use_win_[0] + use_win_[1] > 0
                                 ? 100.0 * (double) use_win_[0] / (double) (use_win_[0] + use_win_[1])
                                 : 100.0,
                             (unsigned long long) tiers_->swaps());
            }
            use_win_[0] = use_win_[1] = 0;
        }
        // whether the swaps pay, every two turns of a layer's experts through its picks
        if (use_steps_ % std::max<uint64_t>(1, every / 8) == 0) {
            tiers_->judge();
        }
        if (use_steps_ % every == 0) {
            tiers_->cool();
        }
        // The profile is also written while the model runs (an engine that is stopped from outside never closes its
        // tiers): after the first fade period, then each time the counted steps have doubled since the last write.
        // At most half of a session's counting is lost that way, the same half every start fades the profile by, and
        // a session of any length writes it a handful of times.
        if (!tiers_->profile_out.empty() && use_steps_ >= std::max<uint64_t>(every, 2 * profile_at_)) {
            profile_at_ = use_steps_;
            std::string why;
            if (!tiers_->profile_save(&why)) {
                std::fprintf(stderr, "maya-core: WARNING: the expert use profile was not written: %s\n", why.c_str());
                tiers_->profile_out.clear();
            }
        }
    }

    // Fast single-layer use_step for MTP draft steps on WSL2 SYCL where sel_pin_ already holds layer n_layer's picks.
    void use_step_mtp(dev_part & pt, double step) {
        const q4::hparams & hp     = m_.hp();
        const uint32_t      il_mtp = hp.n_layer;
        const int64_t       k0     = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
        const int64_t       k_il   = std::min<int64_t>(k0, il_mtp < hp.n_expert_used.size() ? hp.n_expert_used[il_mtp] : k0);
        const uint64_t      v0 = tiers_->picks_vram(), o0 = tiers_->picks_other();
        if (il_mtp < plan_.layer_dev.size() && &parts_[(size_t) plan_.layer_dev[il_mtp]] == &pt && sel_pin_[0] >= 0) {
            for (int64_t j = k_il; j < k0; ++j) {
                sel_pin_[j] = -1;
            }
            tiers_->note_picks((int) il_mtp, sel_pin_, k0);
            const uint64_t dv     = tiers_->picks_vram() - v0, d_o = tiers_->picks_other() - o0;
            const double   budget = dv + d_o > 0 ? step * (double) d_o / (double) (dv + d_o) : 0.0;
            if (budget > 0.0) {
                tiers_->rebalance(pt.L, (int) il_mtp, sel_pin_, k0, budget);
            }
        }
        use_win_[0] += tiers_->picks_vram() - v0;
        use_win_[1] += tiers_->picks_other() - o0;
        const uint64_t every = (uint64_t) std::max<int64_t>(1, (int64_t) hp.n_expert / std::max<int64_t>(k0, 1)) * 16;
        ++use_steps_;
        if (use_steps_ % 64 == 0) {
            if (const char * e = std::getenv("MAYA_Q4_GPU_RAM_EXPERTS_STATS"); e != nullptr && std::atoi(e) >= 2) {
                std::fprintf(stderr,
                             "maya-core: expert picks, steps %llu to %llu: %.1f%% served from VRAM, %llu swaps so far\n",
                             (unsigned long long) (use_steps_ - 63), (unsigned long long) use_steps_,
                             use_win_[0] + use_win_[1] > 0
                                 ? 100.0 * (double) use_win_[0] / (double) (use_win_[0] + use_win_[1])
                                 : 100.0,
                             (unsigned long long) tiers_->swaps());
            }
            use_win_[0] = use_win_[1] = 0;
        }
        if (use_steps_ % std::max<uint64_t>(1, every / 8) == 0) {
            tiers_->judge();
        }
        if (use_steps_ % every == 0) {
            tiers_->cool();
        }
        if (!tiers_->profile_out.empty() && use_steps_ >= std::max<uint64_t>(every, 2 * profile_at_)) {
            profile_at_ = use_steps_;
            std::string why;
            if (!tiers_->profile_save(&why)) {
                std::fprintf(stderr, "maya-core: WARNING: the expert use profile was not written: %s\n", why.c_str());
                tiers_->profile_out.clear();
            }
        }
    }

    // ---- RAM-held FITQ experts: read by the device over the bus, or computed by the host --------------------------
    //
    // A routed expert the plan left in the RAM tier can reach a step two ways: the device reads its weights from host
    // memory (the default of every model), or, for a FITQ model on the fast path, the host computes its rows with the
    // device's own arithmetic (q4_dev_lane_fitq.h; the same bits). Which is faster depends on the PC: the bus, the
    // CPU's cores and vector width, how much of the model is outside VRAM. So it is measured here, once, with the
    // backend as it will run: the same short greedy continuation is decoded both ways, twice each, the best time of
    // each side is compared, and the logits of every token are compared bit for bit (a difference keeps the device
    // path and says so). The choice is kept in the calibration store (q4_cal.h, kind `ram_experts`, keyed by this PC,
    // the model file, the backend and the engine build, with the tiers and the thread count it was measured for).
    //   MAYA_Q4_GPU_RAM_EXPERTS=auto|cpu|gpu   auto (default): as measured; cpu / gpu: that side, nothing measured
    // The exact (--repeatable) path, a model that is not FITQ, and a start with no expert in RAM are never touched.
    enum class ram_side { automatic, cpu, gpu };

    static ram_side ram_experts_env(std::string * bad) {
        const char * v = std::getenv("MAYA_Q4_GPU_RAM_EXPERTS");
        if (v == nullptr || *v == 0) {
            return ram_side::automatic;
        }
        const std::string t(v);
        if (t == "cpu") {
            return ram_side::cpu;
        }
        if (t == "gpu") {
            return ram_side::gpu;
        }
        if (t != "auto" && bad != nullptr) {
            *bad = t;
        }
        return ram_side::automatic;
    }

    // Which steps leave the RAM-held experts to the host, by their number of inputs (the two sides give the same
    // bits, so each step size takes the side that is faster for it).
    void set_lane_steps(const bool * on) {
        lane_any_ = false;
        const bool wsl_mtp_gpu = is_wsl2_sycl_ && !parts_.empty() && parts_[0].graphs;
        for (int t = 1; t <= 8; ++t) {
            lane_t_[t] = on[t];
            lane_any_  = lane_any_ || on[t];
            lane_side_[0][t] = on[t];
            lane_side_[1][t] = wsl_mtp_gpu ? false : on[1];  // a draft step is a step of one input
        }
    }
    void set_lane(bool on) {
        const bool all[9] = {false, on, on, on, on, on, on, on, on};
        set_lane_steps(all);
    }
    // kind: 0 a trunk step, 1 a draft step of the MTP block
    bool lane_for(int64_t T, int kind = 0) const {
        if (T < 1 || T > 8) {
            return false;
        }
        return lane_side_[kind][T] != (live_[kind][T].look > 0);  // (the other side while it is being looked at)
    }
    bool lane_step(dev_part & pt, int64_t T, int kind = 0) {  // sets the part's lane for a step of T inputs
        const bool on = pt.f.lane != nullptr && lane_for(T, kind);
        if (pt.f.lane != nullptr) {
            pt.f.lane->on = on;
        }
        return on;
    }

    // THE SIDE FOLLOWS THE RUNNING MODEL. Which side is faster depends on how many of a step's picks are held in
    // RAM, and placement by use changes that as the model runs: the start's measurement is taken with the experts
    // where the plan put them, and a few answers later most picks hit VRAM. So with the side on auto (and the two
    // sides' bits found equal at the start) each kind and size of step keeps a running mean of its time, takes a
    // short look at the other side every so often, and changes side when the look was faster. Both sides give the
    // same bits, so this can never change an answer.
    void lane_go_online() {
        if (!parts_.empty() && parts_[0].di.backend == "cuda" && parts_[0].di.cc >= 60 && parts_[0].di.cc < 70) {
            return;  // Pascal PCIe zero-copy expert reads stay 2.5-3x slower than host AVX2 even at 80% VRAM hits
        }
        if (is_wsl2_sycl_) {
            return;  // WSL2 SYCL per-layer graphs capture on first use per step size; keep the start measurement
        }
        lane_online_ = true;
        for (auto & row : live_) {
            for (lane_live & L : row) {
                L   = lane_live();
                L.n = (uint32_t) (16 * k_lane_look - 2 * k_lane_look);  // the first look comes after a few steps
            }
        }
    }

    void lane_note(int kind, int64_t T, double seconds) {
        if (!lane_online_ || T < 1 || T > 8 || (is_wsl2_sycl_ && kind == 1)) {
            return;
        }
        lane_live & L    = live_[kind][T];
        const bool  cur  = lane_side_[kind][T];
        if (L.look > 0) {
            L.look_s += seconds;
            if (--L.look == 0) {
                const double other = L.look_s / (double) k_lane_look;
                if (L.mean > 0.0 && other < L.mean * (1.0 - 1.0 / 32.0)) {  // faster by more than the steps' own spread
                    lane_side_[kind][T] = !cur;
                    L.mean              = other;
                }
                lane_any_ = false;
                for (int k = 0; k < 2; ++k) {
                    for (int t = 1; t <= 8; ++t) {
                        lane_any_ = lane_any_ || lane_side_[k][t];
                    }
                }
            }
            return;
        }
        L.mean = L.mean == 0.0 ? seconds : L.mean + (seconds - L.mean) / (double) k_lane_look;
        if (++L.n % (16 * k_lane_look) == 0) {
            L.look   = k_lane_look;
            L.look_s = 0.0;
        }
    }

    // Empty when the host can compute this start's RAM-held experts, else why not.
    std::string lane_unavailable() const {
        if (!m_.file().is_fitq()) {
            return "not a FITQ model";
        }
        if (opt_.repeatable || (fast_mask_ & q4fast_experts) == 0) {
            return "the exact path is on";
        }
        if (const char * e = std::getenv("MAYA_Q4_GPU_FITQ_FAST"); e != nullptr && *e != 0 && std::atoi(e) == 0) {
            return "MAYA_Q4_GPU_FITQ_FAST=0";
        }
        if (!tiers_ || tiers_->n_ram() == 0) {
            return "no expert is held in RAM";
        }
        const bool is_pascal =
            !parts_.empty() && parts_[0].di.backend == "cuda" && parts_[0].di.cc >= 60 && parts_[0].di.cc < 70;
        for (uint32_t il = 0; il < plan_.n_planned && il < plan_.host.layers.size(); ++il) {
            const q4w_layer & H = plan_.host.layers[il];
            const q4w_layer & D = plan_.dev.layers[il];
            if (is_pascal && il >= plan_.n_layer && H.gate_up_exps.type != q4::T_FITQ) {
                bool any_ram = false;
                for (size_t e = 0; e < H.expert_tier.size(); ++e) {
                    if (tiers_->tier((int) il, (int64_t) e) == q4w_tier::ram) {
                        any_ram = true;
                        break;
                    }
                }
                if (!any_ram) {
                    continue;  // separate non-FITQ MTP block is 100% resident in VRAM; trunk FITQ layers still use CPU lane
                }
            }
            for (size_t e = 0; e < H.expert_tier.size(); ++e) {
                if (tiers_->tier((int) il, (int64_t) e) == q4w_tier::file) {  // (VRAM and RAM trade places with use)
                    continue;
                }
                if (H.gate_up_exps.type != q4::T_FITQ || H.gate_up_exps.fitq == nullptr ||
                    H.down_exps.type != q4::T_FITQ || H.down_exps.fitq == nullptr ||
                    D.gate_up_exps.experts == nullptr || D.down_exps.experts == nullptr ||
                    tiers_->lane_table(D.gate_up_exps.experts) == nullptr ||
                    tiers_->lane_table(D.down_exps.experts) == nullptr) {
                    return "layer " + std::to_string(il) + " does not keep its experts as FITQ gate_up and down";
                }
                q4_lane_fitq_mat g, w;
                g.d     = H.gate_up_exps.fitq[e];
                g.base  = tiers_->expert(D.gate_up_exps.experts, (int64_t) e);
                g.n_in  = H.gate_up_exps.n_in;
                g.n_out = H.gate_up_exps.n_out;
                w.d     = H.down_exps.fitq[e];
                w.base  = tiers_->expert(D.down_exps.experts, (int64_t) e);
                w.n_in  = H.down_exps.n_in;
                w.n_out = H.down_exps.n_out;
                std::string why = q4_lane_fitq_check(g);
                if (why.empty()) {
                    why = q4_lane_fitq_check(w);
                }
                if (why.empty() && (g.n_out != 2 * w.n_in || g.n_in != w.n_out)) {
                    why = "gate_up and down do not fit each other";
                }
                if (!why.empty()) {
                    return "layer " + std::to_string(il) + " expert " + std::to_string(e) + ": " + why;
                }
            }
        }
        return std::string();
    }

    struct lane_times {
        double      gpu1 = 0.0, cpu1 = 0.0;  // seconds a step of one input (decode without drafts), best pass
        double      gpuw = 0.0, cpuw = 0.0;  // seconds a step of w inputs (a verify window), best pass; 0: not run
        int32_t     w    = 0;
        int64_t     n    = 0;                // tokens of the measured continuation
        bool        same = true;             // every row of logits had the same bits both ways
        std::string err;                     // a pass that threw
    };

    // One pass over the measured continuation in steps of `tstep` inputs. With `toks` empty (tstep 1) it writes the
    // continuation, greedy from one token, until the time is up. With `sums` empty it records a sum of every row's
    // bits, else it compares. Returns the seconds a step took.
    double lane_pass(int32_t seq, bool lane, int32_t tstep, std::vector<int32_t> & toks, std::vector<uint64_t> & sums,
                     bool & same) {
        using clk = std::chrono::steady_clock;
        const bool          record_toks = toks.empty();
        const bool          record_sums = sums.empty();
        const int64_t       n_most = record_toks ? std::min<int64_t>(48, std::max<int64_t>(1, opt_.n_ctx - 1))
                                                 : (int64_t) toks.size() / tstep * tstep;
        const double        budget_s = 1.5;  // of the recording pass: a slow PC measures fewer tokens, at least 8
        std::vector<float>  rows;
        q4::append_options  ao;
        ao.logits     = tstep > 1 ? q4::logits_mode::all : q4::logits_mode::last;
        ao.logits_out = &rows;
        clear(seq);
        set_lane(lane);
        double  spent = 0.0;
        int64_t steps = 0;
        int32_t tok   = record_toks ? (int32_t) std::min<uint32_t>(1u, m_.hp().n_vocab - 1) : 0;
        for (int64_t i = 0; i < n_most; i += tstep) {
            q4::seq_input in;
            in.n      = tstep;
            in.tokens = record_toks ? &tok : toks.data() + i;
            const auto t0 = clk::now();
            append(seq, in, ao);
            spent += std::chrono::duration<double>(clk::now() - t0).count();
            ++steps;
            uint64_t h = 1469598103934665603ull;
            for (const float v : rows) {
                uint32_t u;
                std::memcpy(&u, &v, sizeof(u));
                h = (h ^ u) * 1099511628211ull;
            }
            if (record_sums) {
                sums.push_back(h);
            } else {
                same = same && h == sums[(size_t) (i / tstep)];
            }
            if (record_toks) {
                toks.push_back(tok);
                tok = (int32_t) (std::max_element(rows.begin(), rows.end()) - rows.begin());
                if (i + 1 >= 8 && spent > budget_s) {
                    break;
                }
            }
        }
        return steps > 0 ? spent / (double) steps : 0.0;
    }

    lane_times measure_ram_experts() {
        lane_times                 r;
        const q4::backend_counters keep = counters_;
        int32_t                    seq  = -1;
        // placement stands still while the two sides are compared: every pass sees the same experts in VRAM, and
        // the measured text does not count as use
        struct pause {
            bool & on;
            bool   was;
            explicit pause(bool & f) : on(f), was(f) { on = true; }
            ~pause() { on = was; }
        } hold(use_paused_);
        try {
            seq = seq_new();
            std::vector<int32_t>  toks;
            std::vector<uint64_t> sums1, sumsw;
            // The host's side first: its steps are not captured, so whatever a device sets up at its first launch is
            // set up before the device side's first step is captured in a graph. That pass also pays the capture,
            // which is why each side runs twice and its best pass counts.
            const double c0 = lane_pass(seq, true, 1, toks, sums1, r.same);
            const double g0 = lane_pass(seq, false, 1, toks, sums1, r.same);
            const double c1 = lane_pass(seq, true, 1, toks, sums1, r.same);
            const double g1 = lane_pass(seq, false, 1, toks, sums1, r.same);
            r.cpu1 = std::min(c0, c1);
            r.gpu1 = std::min(g0, g1);
            r.n    = (int64_t) toks.size();
            // the steps drafting runs: a verify window of up to win_cap_ inputs, the same continuation in windows
            const int32_t w = (int32_t) std::min<int64_t>(std::min<int32_t>(win_cap_, 8), r.n);
            if (w >= 2) {
                const double cw0 = lane_pass(seq, true, w, toks, sumsw, r.same);
                const double gw0 = lane_pass(seq, false, w, toks, sumsw, r.same);
                const double cw1 = lane_pass(seq, true, w, toks, sumsw, r.same);
                const double gw1 = lane_pass(seq, false, w, toks, sumsw, r.same);
                r.cpuw = std::min(cw0, cw1);
                r.gpuw = std::min(gw0, gw1);
                r.w    = w;
            }
        } catch (const std::exception & e) {
            r.err = e.what();
        }
        set_lane(false);
        if (seq >= 0) {
            try {
                seq_free(seq);
            } catch (...) {
            }
        }
        counters_ = keep;
        if (swap_on_) {  // the measured steps' picks leave the log unread
            try {
                clear_sel_logs();
            } catch (...) {
            }
        }
        return r;
    }

    // The side of every step size from the two measured ones: a step's time is taken to grow evenly from one input
    // to w inputs on each side (a line through the two measurements), and each size takes the faster side. Without
    // a window measurement every size follows the one-input result.
    static void lane_sides(const lane_times & t, bool * on) {
        for (int T = 1; T <= 8; ++T) {
            double cpu = t.cpu1, gpu = t.gpu1;
            if (t.w >= 2) {
                const double f = (double) (T - 1) / (double) (t.w - 1);
                cpu            = t.cpu1 + (t.cpuw - t.cpu1) * f;
                gpu            = t.gpu1 + (t.gpuw - t.gpu1) * f;
            }
            on[T] = t.same && cpu < gpu;
        }
        on[0] = false;
    }

    // "00011111": the sides as text for the store, one digit a step size from 1 input to 8 (1: the host)
    static std::string lane_sides_text(const bool * on) {
        std::string s;
        for (int T = 1; T <= 8; ++T) {
            s += on[T] ? '1' : '0';
        }
        return s;
    }

    std::string lane_sides_say() const {
        int n_on = 0, first = 0, last = 0;
        for (int T = 1; T <= 8; ++T) {
            if (lane_t_[T]) {
                ++n_on;
                first = first == 0 ? T : first;
                last  = T;
            }
        }
        const std::string th = std::to_string(lane_pool_->size()) + " threads";
        if (n_on == 0) {
            return "experts held in RAM are read by the GPU";
        }
        if (n_on == 8) {
            return "experts held in RAM are computed on the CPU, " + th;
        }
        return "experts held in RAM are computed on the CPU (" + th + ") in steps of " + std::to_string(first) +
               (last > first ? " to " + std::to_string(last) : std::string()) +
               " inputs and read by the GPU in the others";
    }

    // How many of the pool's threads the host's side uses: timed here on one layer's own RAM-held experts (as many
    // as a token picks) with all of them, half, a quarter, ... and the fastest count kept (the fewer on a tie). More
    // threads are not always faster: cores that slow down under wide vector code, a second socket, hyperthreads.
    // An explicit --lane-threads is taken as it is.
    void pick_lane_threads() {
        if (opt_.lane_threads > 0 || lane_pool_->max_size() <= 1) {
            return;
        }
        const q4::hparams &            hp = m_.hp();
        std::vector<q4_lane_fitq_slot> slots;
        std::vector<float>             x, rows;
        for (uint32_t il = 0; il < plan_.n_planned && il < plan_.host.layers.size() && slots.empty(); ++il) {
            const q4w_layer & H = plan_.host.layers[il];
            const q4w_layer & D = plan_.dev.layers[il];
            const size_t      k = il < hp.n_expert_used.size() ? std::max<uint32_t>(1, hp.n_expert_used[il]) : 1;
            for (size_t e = 0; e < H.expert_tier.size() && slots.size() < k; ++e) {
                if (tiers_->tier((int) il, (int64_t) e) != q4w_tier::ram) {
                    continue;
                }
                q4_lane_fitq_slot sl;
                sl.gate_up.d     = H.gate_up_exps.fitq[e];
                sl.gate_up.base  = tiers_->expert(D.gate_up_exps.experts, (int64_t) e);
                sl.gate_up.n_in  = H.gate_up_exps.n_in;
                sl.gate_up.n_out = H.gate_up_exps.n_out;
                sl.down.d        = H.down_exps.fitq[e];
                sl.down.base     = tiers_->expert(D.down_exps.experts, (int64_t) e);
                sl.down.n_in     = H.down_exps.n_in;
                sl.down.n_out    = H.down_exps.n_out;
                slots.push_back(sl);
            }
        }
        if (slots.empty()) {
            return;
        }
        const size_t E = (size_t) slots[0].gate_up.n_in;
        x.resize(E);
        uint32_t lcg = 0x2545F491u;
        for (float & v : x) {
            lcg = lcg * 1664525u + 1013904223u;
            v   = (float) (int32_t) (lcg >> 8) * (1.0f / 8388608.0f) - 1.0f;
        }
        rows.resize(slots.size() * E);
        for (size_t i = 0; i < slots.size(); ++i) {
            slots[i].x = x.data();
            slots[i].d = rows.data() + i * E;
        }
        using clk     = std::chrono::steady_clock;
        int    best_n = lane_pool_->max_size();
        double best_s = 0.0;
        for (int n = lane_pool_->max_size(); n >= 1; n = n > 1 ? n / 2 : 0) {
            lane_pool_->set_active(n);
            double fastest = 0.0;
            for (int rep = 0; rep < 12; ++rep) {
                const auto t0 = clk::now();
                q4_lane_fitq_slots(slots.data(), (int32_t) slots.size(), lane_pool_.get());
                const double dt = std::chrono::duration<double>(clk::now() - t0).count();
                if (rep >= 2 && (fastest == 0.0 || dt < fastest)) {  // (the first two wake the threads)
                    fastest = dt;
                }
            }
            if (best_s == 0.0 || fastest <= best_s) {
                best_s = fastest;
                best_n = n;
            }
            if (n == 1) {
                break;
            }
        }
        lane_pool_->set_active(best_n);
    }

    void setup_ram_experts() {
        ram_note_.clear();
        std::string    bad;
        const ram_side want = ram_experts_env(&bad);
        if (!bad.empty()) {
            ram_note_ = "MAYA_Q4_GPU_RAM_EXPERTS=" + bad + " is not auto, cpu or gpu: taken as auto";
        }
        const std::string why = lane_unavailable();
        if (!why.empty()) {
            if (want == ram_side::cpu && tiers_ && tiers_->n_ram() > 0) {
                ram_note_ = "MAYA_Q4_GPU_RAM_EXPERTS=cpu is not possible here (" + why + "): the GPU reads the experts held in RAM";
            }
            return;
        }
        // the host's side: a pool over the cores the system reports (or --lane-threads), the signs of the RAM-held
        // experts copied out of the mapped file, one lane per device part
        lane_pool_.reset(new q4_lane_pool(opt_.lane_threads > 0 ? opt_.lane_threads : 0));
        for (uint32_t il = 0; il < plan_.n_planned && il < plan_.host.layers.size(); ++il) {
            const q4w_layer & H = plan_.host.layers[il];
            for (size_t e = 0; e < H.expert_tier.size(); ++e) {
                if (tiers_->tier((int) il, (int64_t) e) == q4w_tier::file || H.gate_up_exps.fitq == nullptr ||
                    H.down_exps.fitq == nullptr) {
                    continue;  // (an expert in VRAM today may be in RAM tomorrow: placement follows use)
                }
                for (const q4_wdesc * w : {&H.gate_up_exps, &H.down_exps}) {
                    const uint32_t * sg = w->fitq[e].in_signs;
                    if (sg != nullptr && lane_signs_.find(sg) == lane_signs_.end()) {
                        lane_signs_[sg].assign(sg, sg + ((size_t) w->n_in + 31) / 32);
                    }
                }
            }
        }
        lanes_.assign((size_t) n_dev_, q4_fwd_lane());
        const int64_t lane_k0 = m_.hp().n_expert_used.empty()
                                    ? 1
                                    : (int64_t) *std::max_element(m_.hp().n_expert_used.begin(),
                                                                  m_.hp().n_expert_used.end());
        const int64_t lane_E  = (int64_t) m_.hp().n_embd;
        for (int d = 0; d < n_dev_; ++d) {
            q4_fwd_lane & l = lanes_[(size_t) d];
            l.pool          = lane_pool_.get();
            l.signs         = &lane_signs_;
            l.t_max         = 8;  // the per-slot steps (decode, a verify window); a prompt chunk groups its slots by
                                  // expert on the device and reads each expert once
            // Pinned staging makes the lane's D2H readback and H2D upload asynchronous on CUDA and HIP as well as
            // on SYCL. The WSL2 zero-copy and split-down flags below remain SYCL-only.
            const std::string & lane_backend = parts_[(size_t) d].di.backend;
            if (lane_backend == "sycl" || lane_backend == "cuda" || lane_backend == "hip") {
                try {
                    l.sel_pin = static_cast<int32_t *>(
                        ops_->alloc(d, (size_t) (8 * lane_k0) * sizeof(int32_t), q4_mem::host_pinned));
                    l.cur_pin = static_cast<float *>(
                        ops_->alloc(d, (size_t) (8 * lane_E) * sizeof(float), q4_mem::host_pinned));
                    l.rows_pin = static_cast<float *>(
                        ops_->alloc(d, (size_t) (8 * lane_k0 * lane_E) * sizeof(float), q4_mem::host_pinned));
                } catch (...) {
                    release_lane_pins((size_t) d);
                }
            }
#if defined(__linux__)
            {
                const char * sd_env = std::getenv("MAYA_Q4_WSL2_SPLIT_DOWN");
                const bool   sd_on  = (sd_env == nullptr || std::atoi(sd_env) != 0);
                const char * lg_env = std::getenv("MAYA_Q4_WSL2_LAYER_GRAPHS");
                const bool   lg_on  = (lg_env == nullptr || std::atoi(lg_env) != 0);
                const bool   wsl_sy = (q4::os::query_memory().wsl == 2 && parts_[(size_t) d].di.backend == "sycl");
                l.wsl2_sycl_fast    = sd_on && wsl_sy && l.rows_pin != nullptr;
                l.layer_graphs_ok   = lg_on && wsl_sy && parts_[(size_t) d].graphs &&
                                      l.sel_pin != nullptr && l.cur_pin != nullptr && l.rows_pin != nullptr;
            }
#endif
            parts_[(size_t) d].f.lane = &l;
        }
        auto th = [&] { return std::to_string(lane_pool_->size()) + " threads"; };
        if (want == ram_side::gpu) {
            set_lane(false);
            ram_note_ = "experts held in RAM are read by the GPU (MAYA_Q4_GPU_RAM_EXPERTS=gpu)";
            return;
        }
        if (want == ram_side::cpu) {
            pick_lane_threads();
            set_lane(true);
            ram_note_ = "experts held in RAM are computed on the CPU, " + th() + " (MAYA_Q4_GPU_RAM_EXPERTS=cpu)";
            return;
        }
        // auto: the store's record for this PC, model, backend and engine, else a measurement. A record also
        // names what it was measured for and is stale without it: the share of the routed experts that is in RAM, in
        // sixteenths (so a start whose plan moved a few experts reuses it, and one with another context or cap that
        // moves the share measures again), whether any are left to the drive, the cores, and the largest window.
        const uint64_t    n_all     = (uint64_t) tiers_->n_vram() + tiers_->n_ram() + tiers_->n_file();
        const std::string share_key = std::to_string((uint64_t) tiers_->n_ram() * 16 / std::max<uint64_t>(n_all, 1)) +
                                      "of16" + (tiers_->n_file() > 0 ? "+drive" : "") +
                                      (tiers_->has_unpinned() ? "+unpin" : "");
        const std::string cores_key = std::to_string(lane_pool_->max_size());
        const std::string win_key   = std::to_string(std::min<int32_t>(win_cap_, 8));
        std::string gpu_key;
        for (const dev_part & pt : parts_) {
            gpu_key += (gpu_key.empty() ? "" : "+") + pt.di.name;
        }
        // The store keeps one record a model key: the RAM share, the cores and the window are part of the key here, so
        // that starts which differ in them (drafting on and off place a different share) each keep their record
        // instead of measuring again in turn.
        // A caller that names no model gets no record: the measurement is taken at every start instead of being kept
        // under a name that every model would share.
        const bool        keyed     = !opt_.cal_model.empty();
        // ... and the CPU kernels' lane (its level and extensions): a build or a setting that computes the experts with
        // other kernels measures again. Within one lane a faster kernel is found by the engine version in the record
        // (a release) and, on any build, by the re-check while the model runs (lane_note).
        const std::string model_key = opt_.cal_model + "#ram" + share_key + "c" + cores_key + "w" + win_key + "k" +
                                      q4_lane_fitq_kernels();
        const std::string mem_key   = model_key + "|" + info_.name + "|" + gpu_key;
        static std::mutex                                         mu;
        static std::map<std::string, std::pair<std::string, int>> decided;  // this process: the sides, the threads
        const auto apply = [&](const std::string & sides, int threads) {
            bool on[9] = {};
            for (int T = 1; T <= 8 && (size_t) T <= sides.size(); ++T) {
                on[T] = sides[(size_t) (T - 1)] == '1';
            }
            lane_pool_->set_active(threads);
            set_lane_steps(on);
        };
        {
            std::lock_guard<std::mutex> lk(mu);
            const auto                  it = decided.find(mem_key);
            if (keyed && it != decided.end() && !opt_.cal_remeasure) {
                apply(it->second.first, it->second.second);
                lane_go_online();
                ram_note_ = lane_sides_say() + " (as measured on this PC at this start; rechecked as the model runs)";
                return;
            }
        }
        if (keyed && !opt_.cal_file.empty() && !opt_.cal_remeasure) {
            q4::cal_record rec;
            std::string    warn;
            int64_t        threads = 0;
            if (q4::cal_get(opt_.cal_file, "ram_experts", model_key, info_.name, opt_.cal_engine, rec, &warn, gpu_key) &&
                rec.str("ram_share") == share_key && rec.str("cores") == cores_key && rec.str("window") == win_key &&
                rec.integer("threads", threads) && threads >= 1 && threads <= lane_pool_->max_size() &&
                rec.str("cpu_steps").size() == 8 &&
                rec.str("cpu_steps").find_first_not_of("01") == std::string::npos) {
                apply(rec.str("cpu_steps"), (int) threads);
                lane_go_online();
                ram_note_ = lane_sides_say() + " (measured on this PC earlier: a token in " + rec.str("cpu_ms_1", "?") +
                            " ms on the CPU and " + rec.str("gpu_ms_1", "?") +
                            " ms through the GPU; rechecked as the model runs)";
                std::lock_guard<std::mutex> lk(mu);
                decided[mem_key] = {rec.str("cpu_steps"), (int) threads};
                return;
            }
        }
        pick_lane_threads();
        const lane_times t = measure_ram_experts();
        if (!t.err.empty() || t.n <= 0 || t.gpu1 <= 0.0 || t.cpu1 <= 0.0) {
            set_lane(false);
            ram_note_ = "experts held in RAM are read by the GPU (the CPU side could not be measured" +
                        (t.err.empty() ? std::string() : ": " + t.err) + ")";
            return;
        }
        const auto ms = [](double sec) {
            char b[32];
            std::snprintf(b, sizeof(b), "%.2f", sec * 1e3);
            return std::string(b);
        };
        bool on[9] = {};
        lane_sides(t, on);
        set_lane_steps(on);
        if (!t.same) {
            ram_note_ = "experts held in RAM are read by the GPU (WARNING - the CPU side did not give this GPU's "
                        "bits on " + std::to_string(t.n) + " measured tokens, so it stays off)";
        } else {
            lane_go_online();
            ram_note_ = lane_sides_say() + " (measured on this PC once: a token in " + ms(t.cpu1) + " ms on the CPU and " +
                        ms(t.gpu1) + " ms through the GPU" +
                        (t.w >= 2 ? ", a window of " + std::to_string(t.w) + " in " + ms(t.cpuw) + " and " + ms(t.gpuw) +
                                        " ms"
                                  : std::string()) +
                        ", same bits on " + std::to_string(t.n) + " tokens)";
        }
        if (keyed) {
            std::lock_guard<std::mutex> lk(mu);
            decided[mem_key] = {lane_sides_text(on), lane_pool_->size()};
        }
        if (keyed && !opt_.cal_file.empty()) {
            q4::cal_record rec;
            rec.kind = "ram_experts";
            rec.set("model", model_key);
            rec.set("backend", info_.name);
            rec.set("engine", opt_.cal_engine);
            rec.set("ram_share", share_key);
            rec.set("cores", cores_key);
            rec.set("window", win_key);
            rec.set("threads", std::to_string(lane_pool_->size()));
            rec.set("cpu_steps", lane_sides_text(on));
            rec.set("cpu_ms_1", ms(t.cpu1));
            rec.set("gpu_ms_1", ms(t.gpu1));
            if (t.w >= 2) {
                rec.set("cpu_ms_w", ms(t.cpuw));
                rec.set("gpu_ms_w", ms(t.gpuw));
            }
            rec.set("same_bits", t.same ? "1" : "0");
            std::string warn;
            q4::cal_put(opt_.cal_file, rec, &warn, gpu_key);
        }
    }

    // ---- execution -----------------------------------------------------------------------------------------------

    void run_stage(dev_part & pt, const q4_step & st, bool do_argmax = false, bool do_win_commit = false) {
        static_assert(offsetof(q4_step, n0) == 4, "q4_step::n0 must be at byte offset 4");
        const bool host_lane = lane_step(pt, st.T);
        const bool small     = st.T <= q4_sel_log_rows;
        if (!small) {
            spare_scratch_out(pt, st.T);
        }
        small_scope scratch(pt, small);
        // The graph key includes st.slot. Forward and fused commit capture the same snapshot range.
        if (st.flags & q4_step_window) {
            pt.f.win = windows_.base(pt.win_storage, pt.sl.slot_bytes, st.slot);
        }
        auto        emit_win_commit = [&]() {
            if (!do_win_commit) {
                return;
            }
            q4a_win_commit wc{};
            wc.rec            = pt.f.rec;
            wc.argmax_in      = (st.flags & q4_step_argmax) != 0 ? reinterpret_cast<const int32_t *>(bp4_ctrl_)
                                                                 : argmax_out_dev_;
            wc.out_buf        = win_commit_dev_;
            wc.slot_dst       = slot_ptr(pt, st.slot);
            wc.win_base       = pt.f.win;
            wc.slot_bytes     = pt.sl.slot_bytes;
            wc.off_tok        = st.off_tok;
            wc.T              = st.T;
            wc.kpool          = (int32_t) m_.hp().kpool;
            wc.kraw_row_bytes = (uint32_t) kraw_row_bytes();
            wc.n_qsa          = 0;
            auto add_qsa      = [&](int32_t il) {
                if (!plan_.dev.layers[(size_t) il].qsa) {
                    return;
                }
                if (pt.sl.pool[(size_t) il] == q4_none || wc.n_qsa >= 16) {
                    return;
                }
                wc.pool_off[wc.n_qsa]  = pt.sl.pool[(size_t) il];
                wc.kraw_base[wc.n_qsa] = kraw_ptr(pt, st.slot, il);
                ++wc.n_qsa;
            };
            for (int32_t il : attn_layers_) {
                add_qsa(il);
            }
            for (int32_t il : mtp_layers_) {
                add_qsa(il);
            }
            q4_dev_window_commit(*ops_, pt.L, wc);
        };
        if (!pt.graphs || st.T > 8 || pt.f.host_sel || host_lane || (pt.f.ablate && q4::ablate_capture_on())) {
            const auto before = pt.f.segmented_steps;
            q4_dev_forward_step(pt.f, st);
            if (before == pt.f.segmented_steps) ++pt.eager_steps;
            if (do_argmax) {
                ops_->argmax_rows(pt.L, pt.f.logits, st.n_out, (int32_t) info_.n_vocab, argmax_scratch_,
                                  argmax_out_dev_);
            }
            emit_win_commit();
            return;
        }
        const uint64_t cur_fitq_gen    = ops_->fitq_scratch_generation(pt.L.dev);
        const uint64_t cur_scratch_gen = ops_->graph_scratch_generation(pt.L.dev);
        if (pt.fitq_gen != cur_fitq_gen || pt.scratch_gen != cur_scratch_gen) {
            for (const auto & g : pt.graphs_map) {
                try {
                    ops_->graph_free(g.second);
                } catch (...) {
                }
            }
            pt.graphs_map.clear();
            pt.fitq_gen    = cur_fitq_gen;
            pt.scratch_gen = cur_scratch_gen;
        }
        const uint64_t key = (uint64_t) (uint32_t) st.T | (uint64_t) (uint32_t) st.n_out << 8 |
                             (uint64_t) (uint32_t) st.flags << 16 | (uint64_t) (uint32_t) st.slot << 32 |
                             (do_win_commit ? 1ull << 61 : 0ull) |
                             ((do_argmax || pt.f.greedy_head) ? 1ull << 62 : 0ull) | (pt.f.ablate ? 1ull << 63 : 0ull);
        auto it = pt.graphs_map.find(key);
        if (it == pt.graphs_map.end()) {
            ops_->graph_begin(pt.L);
            try {
                q4_dev_forward_step(pt.f, st);
                if (do_argmax) {
                    ops_->argmax_rows(pt.L, pt.f.logits, st.n_out, (int32_t) info_.n_vocab, argmax_scratch_,
                                      argmax_out_dev_);
                }
                emit_win_commit();
            } catch (...) {
                try {
                    ops_->graph_free(ops_->graph_end(pt.L));
                } catch (...) {
                }
                throw;
            }
            it = pt.graphs_map.emplace(key, ops_->graph_end(pt.L)).first;
        }
        ops_->graph_launch(pt.L, it->second);
        ++pt.whole_steps;
    }

    void run_sharded_head_top(int32_t n_out, int32_t top_k, std::vector<q4a_top> & out_top, bool & ok_out) {
        const int64_t    E       = (int64_t) info_.n_embd;
        const size_t     cur_b   = (size_t) ((int64_t) n_out * E) * sizeof(float);
        const dev_part & head_pt = parts_[(size_t) head_dev_];
        for (int d = 0; d < n_dev_; ++d) {
            if (d != head_dev_) {
                ops_->copy_peer(d, parts_[(size_t) d].head_cur, head_dev_, head_pt.head_cur, cur_b);
            }
        }
        const int32_t row_stride = Q4A_ROW_K + 1;
        const size_t  one_cnt    = (size_t) n_out * (size_t) row_stride;
        bool          all_ok     = true;
        for (int d = 0; d < n_dev_; ++d) {
            const dev_part & pt = parts_[(size_t) d];
            q4a_mm           a{};
            a.w    = pt.head_w;
            a.x    = pt.head_cur;
            a.ldx  = (int32_t) E;
            a.y    = pt.head_logits;
            a.ldy  = pt.head_nr;
            a.T    = n_out;
            a.n_lo = 0;
            q4_launch launch = head_pt.f.L;
            launch.dev = pt.L.dev;
            ops_->select_class(launch, q4fast_head, (fast_mask_ & q4fast_head) != 0);
            launch.mode.kernels2 = head_pt.f.kernels2;
            launch.mode.verify_window = false;
            ops_->mm(launch, a);
            if (!ops_->top_rows(pt.L, pt.head_logits, n_out, pt.head_nr, top_k, pt.head_top_scratch,
                                pt.head_top_out)) {
                all_ok = false;
            }
        }
        if (!all_ok) {
            top_ok_ = false;
            ok_out  = false;
            return;
        }
        std::vector<q4a_top> shard_buf((size_t) n_dev_ * one_cnt);
        for (int d = 0; d < n_dev_; ++d) {
            const dev_part & pt = parts_[(size_t) d];
            ops_->copy(pt.L, shard_buf.data() + (size_t) d * one_cnt, pt.head_top_out, one_cnt * sizeof(q4a_top));
        }
        if (parts_[0].di.backend != "cuda" && parts_[0].di.backend != "hip") {
            for (int d = 0; d < n_dev_; ++d) {
                ops_->sync(parts_[(size_t) d].L);
            }
        }
        out_top.resize(one_cnt);
        ok_out = true;
        for (int32_t r = 0; r < n_out; ++r) {
            q4a_top * dst = out_top.data() + (size_t) r * (size_t) row_stride;
            dst[Q4A_ROW_K].v  = 0.0f;
            dst[Q4A_ROW_K].id = 0;
            std::vector<q4a_top> merged;
            merged.reserve((size_t) n_dev_ * (size_t) top_k);
            for (int d = 0; d < n_dev_; ++d) {
                const q4a_top * src = shard_buf.data() + (size_t) d * one_cnt + (size_t) r * (size_t) row_stride;
                if (src[Q4A_ROW_K].v != 0.0f) {
                    dst[Q4A_ROW_K].v = 1.0f;
                    ok_out           = false;
                }
                const int32_t r0 = parts_[(size_t) d].head_r0;
                for (int32_t k = 0; k < top_k; ++k) {
                    if (src[k].id >= 0) {
                        merged.push_back(q4a_top{src[k].v, src[k].id + r0});
                    }
                }
            }
            std::sort(merged.begin(), merged.end(), [](const q4a_top & a, const q4a_top & b) {
                return a.v > b.v || (a.v == b.v && a.id < b.id);
            });
            for (int32_t k = 0; k < top_k; ++k) {
                dst[k] = (size_t) k < merged.size() ? merged[(size_t) k] : q4a_top{-INFINITY, -1};
            }
        }
    }

    void read_sharded_head_logits(int32_t n_out, float * host_dst) {
        const int64_t V = (int64_t) info_.n_vocab;
        if (head_pin_ != nullptr && n_out <= head_pin_rows_) {
            for (int d = 0; d < n_dev_; ++d) {
                const dev_part & pt = parts_[(size_t) d];
                if (n_out == 1) {
                    ops_->copy(pt.L, head_pin_ + pt.head_r0, pt.head_logits, (size_t) pt.head_nr * sizeof(float));
                } else {
                    for (int32_t r = 0; r < n_out; ++r) {
                        ops_->copy(pt.L, head_pin_ + (int64_t) r * V + pt.head_r0,
                                   pt.head_logits + (int64_t) r * pt.head_nr, (size_t) pt.head_nr * sizeof(float));
                    }
                }
            }
            for (int d = 0; d < n_dev_; ++d) {
                ops_->sync(parts_[(size_t) d].L);
            }
            std::memcpy(host_dst, head_pin_, (size_t) ((int64_t) n_out * V) * sizeof(float));
        } else {
            for (int d = 0; d < n_dev_; ++d) {
                const dev_part & pt = parts_[(size_t) d];
                for (int32_t r = 0; r < n_out; ++r) {
                    ops_->copy(pt.L, host_dst + (int64_t) r * V + pt.head_r0,
                               pt.head_logits + (int64_t) r * pt.head_nr, (size_t) pt.head_nr * sizeof(float));
                }
            }
            if (parts_[0].di.backend != "cuda" && parts_[0].di.backend != "hip") {
                for (int d = 0; d < n_dev_; ++d) {
                    ops_->sync(parts_[(size_t) d].L);
                }
            }
        }
    }

    void run_sharded_head(int32_t n_out, float * host_dst) {
        const int64_t    E       = (int64_t) info_.n_embd;
        const size_t     cur_b   = (size_t) ((int64_t) n_out * E) * sizeof(float);
        const dev_part & head_pt = parts_[(size_t) head_dev_];
        for (int d = 0; d < n_dev_; ++d) {
            if (d != head_dev_) {
                ops_->copy_peer(d, parts_[(size_t) d].head_cur, head_dev_, head_pt.head_cur, cur_b);
            }
        }
        for (int d = 0; d < n_dev_; ++d) {
            const dev_part & pt = parts_[(size_t) d];
            q4a_mm           a{};
            a.w    = pt.head_w;
            a.x    = pt.head_cur;
            a.ldx  = (int32_t) E;
            a.y    = pt.head_logits;
            a.ldy  = pt.head_nr;
            a.T    = n_out;
            a.n_lo = split_head_ ? 11 : 0;
            q4_launch launch = head_pt.f.L;
            launch.dev = pt.L.dev;
            ops_->select_class(launch, q4fast_head, (fast_mask_ & q4fast_head) != 0);
            launch.mode.kernels2 = head_pt.f.kernels2;
            launch.mode.verify_window = false;
            ops_->mm(launch, a);
        }
        read_sharded_head_logits(n_out, host_dst);
    }

    void read_greedy_single(int32_t n_out, int32_t * out_ids) {
        const dev_part & pt    = parts_[(size_t) head_dev_];
        const size_t     bytes = 72u;
        uint64_t         stk[16];
        uint64_t * const dst = head_arg_pin_ != nullptr ? head_arg_pin_ : stk;
        ops_->copy(pt.L, dst, pt.head_arg_dev, bytes);
        ops_->sync(pt.L);
        const int32_t * const i32 = reinterpret_cast<const int32_t *>(dst);
        const int32_t         bad = i32[16];
        for (int32_t t = 0; t < n_out; ++t) {
            const uint64_t k = dst[t];
            out_ids[t]       = (bad == 0 && k != 0ull) ? (int32_t) ~(uint32_t) (k & 0xffffffffu) : -1;
        }
    }

    void run_sharded_head_greedy(int32_t n_out, int32_t * out_ids) {
        const int64_t    E       = (int64_t) info_.n_embd;
        const size_t     cur_b   = (size_t) ((int64_t) n_out * E) * sizeof(float);
        const dev_part & head_pt = parts_[(size_t) head_dev_];
        for (int d = 0; d < n_dev_; ++d) {
            if (d != head_dev_) {
                ops_->copy_peer(d, parts_[(size_t) d].head_cur, head_dev_, head_pt.head_cur, cur_b);
            }
        }
        const size_t bytes = 72u;
        for (int d = 0; d < n_dev_; ++d) {
            const dev_part & pt = parts_[(size_t) d];
            q4a_mm           a{};
            a.w    = pt.head_w;
            a.x    = pt.head_cur;
            a.ldx  = (int32_t) E;
            a.y    = pt.head_logits;
            a.ldy  = pt.head_nr;
            a.T    = n_out;
            a.n_lo = 12;
            a.y2   = pt.head_arg_dev;
            q4_launch launch = head_pt.f.L;
            launch.dev = pt.L.dev;
            ops_->select_class(launch, q4fast_head, (fast_mask_ & q4fast_head) != 0);
            launch.mode.kernels2 = head_pt.f.kernels2;
            launch.mode.verify_window = false;
            ops_->mm(launch, a);
        }
        for (int d = 0; d < n_dev_; ++d) {
            const dev_part & pt = parts_[(size_t) d];
            ops_->copy(pt.L, head_arg_pin_ + (size_t) d * 16u, pt.head_arg_dev, bytes);
        }
        for (int d = 0; d < n_dev_; ++d) {
            ops_->sync(parts_[(size_t) d].L);
        }
        bool any_bad = false;
        for (int d = 0; d < n_dev_; ++d) {
            const int32_t * const i32 = reinterpret_cast<const int32_t *>(head_arg_pin_ + (size_t) d * 16u);
            if (i32[16] != 0) {
                any_bad = true;
            }
        }
        for (int32_t t = 0; t < n_out; ++t) {
            if (any_bad) {
                out_ids[t] = -1;
                continue;
            }
            uint64_t best = 0ull;
            for (int d = 0; d < n_dev_; ++d) {
                const uint64_t kd = head_arg_pin_[(size_t) d * 16u + (size_t) t];
                if (kd == 0ull) {
                    continue;
                }
                const int32_t  rg = parts_[(size_t) d].head_r0 + (int32_t) ~(uint32_t) (kd & 0xffffffffu);
                const uint64_t kg = (kd & 0xffffffff00000000ull) | (uint64_t) (uint32_t) (~rg);
                if (kg > best) {
                    best = kg;
                }
            }
            out_ids[t] = (best != 0ull) ? (int32_t) ~(uint32_t) (best & 0xffffffffu) : -1;
        }
    }

    // Generic multi-GPU sharded lm_head greedy argmax across TP2/TP4/TP8 (works on all CUDA/HIP archs).
    void run_sharded_head_argmax(int32_t n_out, int32_t * out_ids) {
        const int64_t    E       = (int64_t) info_.n_embd;
        const size_t     cur_b   = (size_t) ((int64_t) n_out * E) * sizeof(float);
        const dev_part & head_pt = parts_[(size_t) head_dev_];
        bool can_top = (n_out <= top_cap_);
        for (int d = 0; d < n_dev_ && can_top; ++d) {
            if (parts_[(size_t) d].head_top_scratch == nullptr || parts_[(size_t) d].head_top_out == nullptr) {
                can_top = false;
            }
        }
        if (can_top) {
            for (int d = 0; d < n_dev_; ++d) {
                if (d != head_dev_) {
                    ops_->copy_peer(d, parts_[(size_t) d].head_cur, head_dev_, head_pt.head_cur, cur_b);
                }
            }
            const int32_t row_stride = Q4A_ROW_K + 1;
            const size_t  one_cnt    = (size_t) n_out * (size_t) row_stride;
            bool          all_ok     = true;
            for (int d = 0; d < n_dev_; ++d) {
                const dev_part & pt = parts_[(size_t) d];
                q4a_mm           a{};
                a.w              = pt.head_w;
                a.x              = pt.head_cur;
                a.ldx            = (int32_t) E;
                a.y              = pt.head_logits;
                a.ldy            = pt.head_nr;
                a.T              = n_out;
                a.n_lo           = 0;
                q4_launch launch = head_pt.f.L;
                launch.dev       = pt.L.dev;
                ops_->select_class(launch, q4fast_head, (fast_mask_ & q4fast_head) != 0);
                launch.mode.kernels2      = head_pt.f.kernels2;
                launch.mode.verify_window = false;
                ops_->mm(launch, a);
                if (!ops_->top_rows(pt.L, pt.head_logits, n_out, pt.head_nr, 1, pt.head_top_scratch,
                                    pt.head_top_out)) {
                    all_ok = false;
                }
            }
            if (all_ok) {
                std::vector<q4a_top> shard_buf((size_t) n_dev_ * one_cnt);
                for (int d = 0; d < n_dev_; ++d) {
                    const dev_part & pt = parts_[(size_t) d];
                    ops_->copy(pt.L, shard_buf.data() + (size_t) d * one_cnt, pt.head_top_out,
                               one_cnt * sizeof(q4a_top));
                }
                if (parts_[0].di.backend != "cuda" && parts_[0].di.backend != "hip") {
                    for (int d = 0; d < n_dev_; ++d) {
                        ops_->sync(parts_[(size_t) d].L);
                    }
                }
                for (int32_t r = 0; r < n_out; ++r) {
                    bool    bad     = false;
                    float   best_v  = -INFINITY;
                    int32_t best_id = -1;
                    for (int d = 0; d < n_dev_; ++d) {
                        const q4a_top * src =
                            shard_buf.data() + (size_t) d * one_cnt + (size_t) r * (size_t) row_stride;
                        if (src[Q4A_ROW_K].v != 0.0f) {
                            bad = true;
                            break;
                        }
                        if (src[0].id >= 0) {
                            const int32_t gid = src[0].id + parts_[(size_t) d].head_r0;
                            if (best_id < 0 || src[0].v > best_v || (src[0].v == best_v && gid < best_id)) {
                                best_v  = src[0].v;
                                best_id = gid;
                            }
                        }
                    }
                    out_ids[r] = bad ? -1 : best_id;
                }
                return;
            }
        }
        // Fallback when top_rows is unavailable or n_out > top_cap_.
        // P1-12: if can_top already ran mm on all devices, read head_logits directly without
        // overwriting head_cur via another copy_peer + mm.
        const int64_t      V = (int64_t) info_.n_vocab;
        std::vector<float> full((size_t) n_out * (size_t) V);
        if (can_top) {
            read_sharded_head_logits(n_out, full.data());
        } else {
            run_sharded_head(n_out, full.data());
        }
        for (int32_t r = 0; r < n_out; ++r) {
            const float * row = full.data() + (size_t) r * (size_t) V;
            bool          bad = false;
            int32_t       bid = 0;
            float         bv  = -INFINITY;
            for (int64_t j = 0; j < V; ++j) {
                if (!std::isfinite(row[j])) {
                    bad = true;
                    break;
                }
                if (j == 0 || row[j] > bv) {
                    bv  = row[j];
                    bid = (int32_t) j;
                }
            }
            out_ids[r] = bad ? -1 : bid;
        }
    }

    // Relocated lm_head execution on the faster GPU (lm_head_dev_ != head_dev_).
    void launch_relocated_head_mm(int32_t n_out) {
        const int64_t    E       = (int64_t) info_.n_embd;
        const size_t     cur_b   = (size_t) ((int64_t) n_out * E) * sizeof(float);
        const dev_part & head_pt = parts_[(size_t) head_dev_];
        const dev_part & dst_pt  = parts_[(size_t) lm_head_dev_];
        ops_->copy_peer(lm_head_dev_, dst_pt.head_cur, head_dev_, head_pt.head_cur, cur_b);
        q4a_mm a{};
        a.w              = dst_pt.head_w;
        a.x              = dst_pt.head_cur;
        a.ldx            = (int32_t) E;
        a.y              = dst_pt.head_logits;
        a.ldy            = dst_pt.head_nr;
        a.T              = n_out;
        a.n_lo           = 0;
        q4_launch launch = head_pt.f.L;
        launch.dev       = dst_pt.L.dev;
        ops_->select_class(launch, q4fast_head, (fast_mask_ & q4fast_head) != 0);
        launch.mode.kernels2      = head_pt.f.kernels2;
        launch.mode.verify_window = false;
        ops_->mm(launch, a);
    }

    void read_relocated_head_logits(int32_t n_out, float * host_dst) {
        const int64_t    V      = (int64_t) info_.n_vocab;
        const dev_part & dst_pt = parts_[(size_t) lm_head_dev_];
        ops_->copy(dst_pt.L, host_dst, dst_pt.head_logits, (size_t) ((int64_t) n_out * V) * sizeof(float));
        if (parts_[0].di.backend != "cuda" && parts_[0].di.backend != "hip") {
            ops_->sync(dst_pt.L);
        }
    }

    void run_relocated_head(int32_t n_out, float * host_dst) {
        launch_relocated_head_mm(n_out);
        read_relocated_head_logits(n_out, host_dst);
    }

    void run_relocated_head_argmax(int32_t n_out, int32_t * out_ids) {
        const int64_t    V      = (int64_t) info_.n_vocab;
        const dev_part & dst_pt = parts_[(size_t) lm_head_dev_];
        launch_relocated_head_mm(n_out);
        if (dst_pt.head_argmax_scratch != nullptr && dst_pt.head_argmax_out != nullptr &&
            ops_->argmax_rows(dst_pt.L, dst_pt.head_logits, n_out, (int32_t) V, dst_pt.head_argmax_scratch,
                              dst_pt.head_argmax_out)) {
            ops_->copy(dst_pt.L, out_ids, dst_pt.head_argmax_out, (size_t) n_out * sizeof(int32_t));
            return;
        }
        std::vector<float> full((size_t) n_out * (size_t) V);
        ops_->copy(dst_pt.L, full.data(), dst_pt.head_logits, full.size() * sizeof(float));
        if (parts_[0].di.backend != "cuda" && parts_[0].di.backend != "hip") {
            ops_->sync(dst_pt.L);
        }
        for (int32_t r = 0; r < n_out; ++r) {
            const float * row = full.data() + (size_t) r * (size_t) V;
            bool          bad = false;
            int32_t       bid = 0;
            float         bv  = -INFINITY;
            for (int64_t j = 0; j < V; ++j) {
                if (!std::isfinite(row[j])) {
                    bad = true;
                    break;
                }
                if (j == 0 || row[j] > bv) {
                    bv  = row[j];
                    bid = (int32_t) j;
                }
            }
            out_ids[r] = bad ? -1 : bid;
        }
    }

    void run_relocated_head_top(int32_t n_out, int32_t top_k, std::vector<q4a_top> & out_top, bool & ok_out) {
        const int64_t    V      = (int64_t) info_.n_vocab;
        const dev_part & dst_pt = parts_[(size_t) lm_head_dev_];
        launch_relocated_head_mm(n_out);
        if (dst_pt.head_top_scratch != nullptr && dst_pt.head_top_out != nullptr &&
            ops_->top_rows(dst_pt.L, dst_pt.head_logits, n_out, (int32_t) V, top_k, dst_pt.head_top_scratch,
                           dst_pt.head_top_out)) {
            out_top.resize((size_t) n_out * (Q4A_ROW_K + 1));
            ops_->copy(dst_pt.L, out_top.data(), dst_pt.head_top_out, out_top.size() * sizeof(q4a_top));
            ok_out = true;
            for (int32_t r = 0; r < n_out; ++r) {
                if (out_top[(size_t) r * (Q4A_ROW_K + 1) + Q4A_ROW_K].v != 0.0f) {
                    ok_out = false;
                }
            }
            return;
        }
        top_ok_ = false;
        ok_out  = false;
    }

    void run_step(const q4_step & st, bool do_argmax = false, bool do_win_commit = false) {
        const size_t hop_bytes = (size_t) st.T * (size_t) m_.hp().hc_dim() * sizeof(float);
        for (int d = 0; d < n_dev_; ++d) {
            if (d > 0) {
                ops_->copy_peer(d, q4_dev_forward_res(parts_[(size_t) d].f), d - 1,
                                q4_dev_forward_res(parts_[(size_t) (d - 1)].f), hop_bytes);
            }
            run_stage(parts_[(size_t) d], st, do_argmax && d == head_dev_ && st.n_out > 0,
                      do_win_commit && d == head_dev_ && st.n_out > 0);
        }
    }

    // Pipelined multi-GPU prompt segment [done, seg_end): micro-batches of at most `mb` tokens overlap across all
    // devices simultaneously using pipe_slots_ step-record and hop-receive slots. On CUDA/HIP each device is driven by
    // its own launch thread so per-stream pushbuffer backpressure on one GPU never stalls earlier GPUs from launching.
    bool run_pipelined_segment(int32_t seq, seq_t & S, const q4::seq_input & in, const q4::append_options & opt,
                               int64_t & done, int64_t seg_end, int64_t mb, std::vector<float> & rows,
                               std::vector<int32_t> & argmax_rows, bool want_argmax, q4::append_result & res) {
        // Parallel submission copies directly between device addresses. A
        // mixed split must go through the host-staged copy_peer path below.
        const std::string & be = info_.name;
#if defined(_WIN32)
        if (be == "hip") {
            const char * ep = std::getenv("MAYA_Q4_GPU_PEER");
            auto ieq = [](const char * a, const char * b) noexcept {
                for (; *a && *b; ++a, ++b) {
                    if (std::tolower(static_cast<unsigned char>(*a)) != static_cast<unsigned char>(*b)) return false;
                }
                return *a == *b;
            };
            if (!ep || (!ieq(ep, "1") && !ieq(ep, "on") && !ieq(ep, "yes") && !ieq(ep, "true"))) {
                return run_pipelined_single(seq, S, in, opt, done, seg_end, mb, rows, argmax_rows, want_argmax, res);
            }
        }
#endif
        if (be == "cuda" || be == "hip") {
            return run_pipelined_parallel(seq, S, in, opt, done, seg_end, mb, rows, argmax_rows, want_argmax, res);
        }
        return run_pipelined_single(seq, S, in, opt, done, seg_end, mb, rows, argmax_rows, want_argmax, res);
    }

    static uint64_t peer_wait_timeout_ms() noexcept {
        for (const char *name : {"MAYA_PEER_WAIT_TIMEOUT_MS", "MAYA_CHUNK_SYNC_TIMEOUT_MS"}) {
            if (const char *raw = std::getenv(name); raw != nullptr && raw[0] != '\0') {
                char *end = nullptr;
                const long long v = std::strtoll(raw, &end, 10);
                if (end != nullptr && end != raw && v > 0) {
                    return static_cast<uint64_t>(v);
                }
            }
        }
        return 120000ull;
    }

    enum class event_wait_status : uint8_t {
        confirmed_done  = 0,
        timed_out       = 1,
        error_uncertain = 2,
    };
    struct event_wait_result {
        event_wait_status status = event_wait_status::error_uncertain;
        std::string       detail;
    };

    static event_wait_result wait_event_bounded_typed(q4_dev_ops &ops, int ev, uint64_t timeout_ms) noexcept {
        using clk = std::chrono::steady_clock;
        const auto t0       = clk::now();
        const auto spin     = std::chrono::microseconds(50);
        const auto yields   = std::chrono::milliseconds(2);
        const auto deadline = std::chrono::milliseconds(timeout_ms > 0ull ? timeout_ms : 120000ull);
        for (;;) {
            bool done = false;
            try {
                done = ops.event_done(ev);
            } catch (const std::exception & e) {
                return event_wait_result{event_wait_status::error_uncertain,
                                         std::string("event_done error: ") + e.what()};
            } catch (...) {
                return event_wait_result{event_wait_status::error_uncertain, "event_done unknown error"};
            }
            if (done) {
                return event_wait_result{event_wait_status::confirmed_done, {}};
            }
            const auto dt = clk::now() - t0;
            if (dt >= deadline) {
                return event_wait_result{event_wait_status::timed_out,
                                         "multi-gpu: native peer-wait timeout (" + std::to_string(timeout_ms) +
                                             " ms) waiting for stage completion"};
            }
            if (dt < spin) {
                continue;
            }
            if (dt < yields) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(250));
            }
        }
    }

    void require_usable() const {
        if (pipeline_faulted_) {
            throw error("GPU backend: unusable after unconfirmed pipeline fault (" + pipeline_fault_reason_ + ")");
        }
    }

    void fault_pipeline_unconfirmed(int32_t seq, const std::string & why) noexcept {
        pipeline_faulted_ = true;
        if (retained_inflight_events_.empty()) {
            unconfirmed_without_event_ = true;
        }
        if (pipeline_fault_reason_.empty()) {
            pipeline_fault_reason_ = why.empty() ? "unconfirmed native pipeline completion" : why;
        }
        if (seq >= 0 && seq < n_s_) {
            seqs_[(size_t) seq].invalidated = true;
            seqs_[(size_t) seq].cells.clear();
            windows_.invalidate(seq);
        }
    }

    void free_confirmed_event(int & ev) noexcept {
        if (ev < 0) return;
        const int h = ev;
        ev          = -1;
        try {
            ops_->event_free(h);
        } catch (...) {
        }
    }

    // P1-19: ONLY free an event when ops_->event_done(h) explicitly confirms completion;
    // otherwise retain ownership in retained_inflight_events_ and return false.
    bool release_if_confirmed_else_retain(int & ev) noexcept {
        if (ev < 0) return true;
        const int h = ev;
        ev          = -1;
        bool confirmed_done = false;
        try {
            confirmed_done = ops_->event_done(h);
        } catch (...) {
            confirmed_done = false;
        }
        if (confirmed_done) {
            try {
                ops_->event_free(h);
            } catch (...) {
            }
            return true;
        }
        try {
            retained_inflight_events_.push_back(h);
        } catch (...) {
            unconfirmed_without_event_ = true;
        }
        return false;
    }

    bool run_pipelined_parallel(int32_t seq, seq_t & S, const q4::seq_input & in, const q4::append_options & opt,
                                int64_t & done, int64_t seg_end, int64_t mb, std::vector<float> & rows,
                                std::vector<int32_t> & argmax_rows, bool want_argmax, q4::append_result & res) {
        const int64_t D = (int64_t) m_.hp().hc_dim();
        const int64_t V = info_.n_vocab;
        const int     P = pipe_slots_;
        const int     N = n_dev_;
        const int     K = (int) ((seg_end - done + mb - 1) / mb);
        const uint64_t timeout_ms = peer_wait_timeout_ms();

        struct chunk_rec {
            q4_step          st{};
            int64_t          T     = 0;
            int32_t          n_out = 0;
            int              s     = 0;
            std::vector<int> ev_hop;  // ev_hop[d]: recorded on dev d-1 after hop copy -> waited on by dev d
        };
        std::vector<chunk_rec> chunks((size_t) K);
        for (int k = 0; k < K; ++k) {
            chunks[(size_t) k].ev_hop.assign((size_t) N, -1);
        }

        std::vector<int>     ev_done((size_t) P, -1);
        std::vector<int64_t> slot_T((size_t) P, 0);
        std::vector<int>     ready((size_t) N, 0);  // ready[d]: count of chunks handed off to device d
        int                  enqueued_head = 0;
        int                  total_k       = K;  // reduced if opt.progress cancels early
        bool                 stopped       = false;
        std::atomic<bool>    failed{false};
        std::atomic<bool>    unconfirmed_inflight{false};
        std::exception_ptr   first_err;
        std::string          fault_reason;
        std::mutex           mu;
        std::condition_variable cv;

        auto record_err = [&](std::exception_ptr ep, bool mark_unconfirmed = false, const std::string & why = {}) {
            std::lock_guard<std::mutex> lk(mu);
            if (!first_err) {
                first_err = ep;
            }
            if (mark_unconfirmed) {
                unconfirmed_inflight.store(true, std::memory_order_release);
            }
            if (fault_reason.empty() && !why.empty()) {
                fault_reason = why;
            }
            failed.store(true, std::memory_order_release);
            cv.notify_all();
        };

        auto retire_slot = [&](int s) -> bool {
            int ev = -1;
            {
                std::unique_lock<std::mutex> lk(mu);
                ev                  = ev_done[(size_t) s];
                ev_done[(size_t) s] = -1;
            }
            if (ev < 0) {
                return false;
            }
            const event_wait_result wr = wait_event_bounded_typed(*ops_, ev, timeout_ms);
            if (wr.status != event_wait_status::confirmed_done) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    unconfirmed_inflight.store(true, std::memory_order_release);
                    if (fault_reason.empty()) fault_reason = wr.detail;
                }
                (void) release_if_confirmed_else_retain(ev);
                throw q4::error(wr.detail.empty() ? "multi-gpu: unconfirmed stage event completion" : wr.detail);
            }
            free_confirmed_event(ev);
            const int64_t t_done = slot_T[(size_t) s];
            slot_T[(size_t) s]   = 0;
            done += t_done;
            counters_.inputs += (uint64_t) t_done;
            res.n_done = done;
            if (opt.progress && !opt.progress(done, in.n) && done < in.n) {
                return true;
            }
            return false;
        };

        // Pre-allocate logits destination on main thread if needed (written only by head_dev_ on the last chunk).
        if (opt.logits == q4::logits_mode::last && seg_end == in.n) {
            if (want_argmax) {
                argmax_rows.resize(1, -1);
            } else {
                rows.resize((size_t) V);
            }
        }

        const bool async_hop = (parts_[0].di.backend == "hip" && !parts_[0].hop_out.empty());

        // P1-16 / P1-19: install RAII signal/join/completion guard BEFORE launching the first peer
        // thread so a thread-construction throw cannot std::terminate an already-joinable worker, and
        // ANY exception or unconfirmed event completion keeps uncertain events and buffers owned,
        // faults the backend to block reuse, and invalidates the sequence.
        std::vector<std::thread> workers;
        workers.reserve((size_t) (N - 1));
        struct par_guard {
            dev_backend *              b;
            int32_t                    seq;
            std::vector<std::thread> & workers;
            std::vector<chunk_rec> &   chunks;
            std::vector<int> &         ev_done;
            std::atomic<bool> &        failed;
            std::atomic<bool> &        unconfirmed_inflight;
            std::string &              fault_reason;
            std::mutex &               mu;
            std::condition_variable &  cv;
            ~par_guard() {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    failed.store(true, std::memory_order_release);
                }
                cv.notify_all();
                for (std::thread & th : workers) {
                    if (th.joinable()) {
                        th.join();
                    }
                }
                bool any_unconfirmed = unconfirmed_inflight.load(std::memory_order_acquire);
                for (chunk_rec & ch : chunks) {
                    for (int & e : ch.ev_hop) {
                        if (!b->release_if_confirmed_else_retain(e)) {
                            any_unconfirmed = true;
                        }
                    }
                }
                for (int & e : ev_done) {
                    if (!b->release_if_confirmed_else_retain(e)) {
                        any_unconfirmed = true;
                    }
                }
                if (any_unconfirmed) {
                    b->fault_pipeline_unconfirmed(seq, fault_reason);
                } else {
                    for (dev_part & pt : b->parts_) {
                        if (!pt.rec_slots.empty()) {
                            pt.f.rec = pt.rec_slots[0];
                        }
                    }
                }
            }
        } pguard{this, seq, workers, chunks, ev_done, failed, unconfirmed_inflight, fault_reason, mu, cv};

        // Launch worker threads for stages d = 1 .. N-1; main thread drives stage 0 + step building.
        for (int d = 1; d < N; ++d) {
            workers.emplace_back([&, d]() {
                try {
                    dev_part & pt = parts_[(size_t) d];
                    for (int k = 0;; ++k) {
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            const bool got = cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
                                return failed.load(std::memory_order_acquire) || ready[(size_t) d] > k ||
                                       k >= total_k;
                            });
                            if (!got) {
                                const std::string msg = "multi-gpu: native peer-wait timeout (" +
                                                        std::to_string(timeout_ms) + " ms) on stage " +
                                                        std::to_string(d);
                                unconfirmed_inflight.store(true, std::memory_order_release);
                                if (fault_reason.empty()) fault_reason = msg;
                                throw q4::error(msg);
                            }
                            if (failed.load(std::memory_order_acquire) || k >= total_k) {
                                break;
                            }
                        }
                        chunk_rec & ch = chunks[(size_t) k];
                        const int   s  = ch.s;
                        const size_t hop_bytes = (size_t) (ch.T * D) * sizeof(float);
                        const q4_launch lc{d, q4_queue_copy};
                        if (async_hop) {
                            upload_step_record(pt, ch.st, host_rec(s), lc, pt.rec_slots[(size_t) s]);
                            const int ev_h = ch.ev_hop[(size_t) d];
                            if (ev_h >= 0) {
                                ops_->event_wait(lc, ev_h);
                                ch.ev_hop[(size_t) d] = -1;
                                ops_->event_free(ev_h);
                            }
                            ops_->copy(lc, pt.hop_in[(size_t) s], parts_[(size_t) (d - 1)].hop_out[(size_t) s],
                                       hop_bytes);
                            const int ev_in = ops_->event_record(lc);
                            ops_->event_wait(pt.L, ev_in);
                            ops_->event_free(ev_in);
                            ops_->copy(pt.L, q4_dev_forward_res(pt.f), pt.hop_in[(size_t) s], hop_bytes);
                        } else {
                            upload_step_record(pt, ch.st, host_rec(s), lc, pt.rec_slots[(size_t) s]);
                            const int ev_up = ops_->event_record(lc);

                            const int ev_h = ch.ev_hop[(size_t) d];
                            if (ev_h >= 0) {
                                ops_->event_wait(pt.L, ev_h);
                                ch.ev_hop[(size_t) d] = -1;
                                ops_->event_free(ev_h);
                            }
                            ops_->copy(pt.L, q4_dev_forward_res(pt.f), pt.hop_in[(size_t) s], hop_bytes);
                            ops_->event_wait(pt.L, ev_up);
                            ops_->event_free(ev_up);
                        }

                        pt.f.rec = pt.rec_slots[(size_t) s];
                        pipe_step_prep(pt, ch.st.T);
                        q4_dev_forward_step(pt.f, ch.st);

                        if (d + 1 < N) {
                            if (async_hop) {
                                ops_->copy(pt.L, pt.hop_out[(size_t) s], q4_dev_forward_res(pt.f), hop_bytes);
                            } else {
                                ops_->copy(pt.L, parts_[(size_t) (d + 1)].hop_in[(size_t) s],
                                           q4_dev_forward_res(pt.f), hop_bytes);
                            }
                            ch.ev_hop[(size_t) (d + 1)] = ops_->event_record(pt.L);
                            {
                                std::lock_guard<std::mutex> lk(mu);
                                ready[(size_t) (d + 1)] = k + 1;
                            }
                            cv.notify_all();
                        } else {
                            if (ch.n_out > 0) {
                                if (want_argmax && split_head_) {
                                    if (sharded_head_) {
                                        run_sharded_head_greedy(ch.n_out, argmax_rows.data());
                                    } else {
                                        read_greedy_single(ch.n_out, argmax_rows.data());
                                    }
                                } else if (want_argmax && sharded_head_) {
                                    run_sharded_head_argmax(ch.n_out, argmax_rows.data());
                                } else if (want_argmax && relocated_head_) {
                                    run_relocated_head_argmax(ch.n_out, argmax_rows.data());
                                } else if (sharded_head_) {
                                    run_sharded_head(ch.n_out, rows.data());
                                } else if (relocated_head_) {
                                    run_relocated_head(ch.n_out, rows.data());
                                } else {
                                    ops_->copy(pt.L, rows.data(), pt.f.logits, (size_t) V * sizeof(float));
                                }
                            }
                            const int ev = ops_->event_record(pt.L);
                            {
                                std::lock_guard<std::mutex> lk(mu);
                                ev_done[(size_t) s] = ev;
                                enqueued_head       = k + 1;
                            }
                            cv.notify_all();
                        }
                    }
                } catch (const std::exception & e) {
                    record_err(std::current_exception(), true, e.what());
                } catch (...) {
                    record_err(std::current_exception(), true, "unknown worker pipeline exception");
                }
            });
        }

        int64_t launched = done;
        int     k        = 0;
        try {
            while (k < K && !failed.load(std::memory_order_acquire)) {
                if (opt.cancel && opt.cancel->load(std::memory_order_relaxed)) {
                    stopped = true;
                    break;
                }
                const int s = k % P;
                if (k >= P) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        const bool got = cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
                            return failed.load(std::memory_order_acquire) || enqueued_head > k - P;
                        });
                        if (!got) {
                            const std::string msg = "multi-gpu: native peer-wait timeout (" +
                                                    std::to_string(timeout_ms) +
                                                    " ms) waiting for head stage enqueue";
                            unconfirmed_inflight.store(true, std::memory_order_release);
                            if (fault_reason.empty()) fault_reason = msg;
                            throw q4::error(msg);
                        }
                    }
                    if (failed.load(std::memory_order_acquire)) {
                        break;
                    }
                    if (retire_slot(s)) {
                        stopped = true;
                        break;
                    }
                }

                const int64_t T         = std::min<int64_t>(mb, seg_end - launched);
                const bool    last_step = (launched + T == in.n);
                const int32_t n_out     = (opt.logits == q4::logits_mode::last && last_step) ? 1 : 0;

                q4_step_input si;
                si.T = T;
                if (in.tokens != nullptr) {
                    si.tokens = in.tokens + launched;
                    si.pos    = in.pos != nullptr ? in.pos + launched : nullptr;
                } else {
                    si.embd = in.embd + launched * (int64_t) info_.n_embd;
                    si.pos  = in.pos + 4 * launched;
                }
                si.n_out = n_out;
                si.slot   = seq;
                si.flags  = opt_.repeatable ? q4_step_repeatable : 0;
                uint8_t *     rec = host_rec(s);
                const q4_step st  = builder_->build(S.cells, si, rec);

                chunk_rec & ch = chunks[(size_t) k];
                ch.st          = st;
                ch.T           = T;
                ch.n_out       = n_out;
                ch.s           = s;
                slot_T[(size_t) s] = T;

                upload_step_record(parts_[0], st, rec, parts_[0].L, parts_[0].rec_slots[(size_t) s]);
                parts_[0].f.rec = parts_[0].rec_slots[(size_t) s];
                pipe_step_prep(parts_[0], st.T);
                q4_dev_forward_step(parts_[0].f, st);

                const size_t hop_bytes = (size_t) (T * D) * sizeof(float);
                if (async_hop) {
                    ops_->copy(parts_[0].L, parts_[0].hop_out[(size_t) s], q4_dev_forward_res(parts_[0].f), hop_bytes);
                } else {
                    ops_->copy(parts_[0].L, parts_[1].hop_in[(size_t) s], q4_dev_forward_res(parts_[0].f), hop_bytes);
                }
                ch.ev_hop[1] = ops_->event_record(parts_[0].L);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    ready[1] = k + 1;
                }
                cv.notify_all();

                launched += T;
                ++k;
            }
        } catch (const std::exception & e) {
            record_err(std::current_exception(), true, e.what());
        } catch (...) {
            record_err(std::current_exception(), true, "unknown main pipeline exception");
        }

        // Tell workers how many chunks were actually launched, then wait for them to finish enqueuing.
        {
            std::lock_guard<std::mutex> lk(mu);
            total_k = k;
        }
        cv.notify_all();
        for (std::thread & th : workers) {
            if (th.joinable()) {
                th.join();
            }
        }
        if (first_err) {
            std::rethrow_exception(first_err);
        }

        // Drain remaining in-flight slots in submission order.
        const int first_live = k >= P ? (k - P) : 0;
        for (int j = first_live; j < k; ++j) {
            if (retire_slot(j % P) && !stopped) {
                stopped = true;
            }
        }
        return stopped;
    }

    bool run_pipelined_single(int32_t seq, seq_t & S, const q4::seq_input & in, const q4::append_options & opt,
                              int64_t & done, int64_t seg_end, int64_t mb, std::vector<float> & rows,
                              std::vector<int32_t> & argmax_rows, bool want_argmax, q4::append_result & res) {
        const int64_t D = (int64_t) m_.hp().hc_dim();
        const int64_t V = info_.n_vocab;
        const int     P = pipe_slots_;
        const uint64_t timeout_ms = peer_wait_timeout_ms();

        std::vector<int>     ev_done((size_t) P, -1);
        std::vector<int64_t> slot_T((size_t) P, 0);
        std::vector<int>     ev_up((size_t) n_dev_, -1);
        bool                 unconfirmed_inflight = false;
        std::string          fault_reason;

        struct pipe_guard {
            dev_backend *        b;
            int32_t              seq;
            std::vector<int> &   ev_done;
            std::vector<int> &   ev_up;
            bool &               unconfirmed_inflight;
            std::string &        fault_reason;
            ~pipe_guard() {
                bool any_unconfirmed = unconfirmed_inflight;
                for (int & e : ev_up) {
                    if (!b->release_if_confirmed_else_retain(e)) {
                        any_unconfirmed = true;
                    }
                }
                for (int & e : ev_done) {
                    if (!b->release_if_confirmed_else_retain(e)) {
                        any_unconfirmed = true;
                    }
                }
                if (any_unconfirmed) {
                    b->fault_pipeline_unconfirmed(seq, fault_reason);
                } else {
                    for (dev_part & pt : b->parts_) {
                        if (!pt.rec_slots.empty()) {
                            pt.f.rec = pt.rec_slots[0];
                        }
                    }
                }
            }
        } pguard{this, seq, ev_done, ev_up, unconfirmed_inflight, fault_reason};

        auto wait_and_release_done = [&](int s) {
            int ev = ev_done[(size_t) s];
            if (ev < 0) return;
            ev_done[(size_t) s] = -1;
            const event_wait_result wr = wait_event_bounded_typed(*ops_, ev, timeout_ms);
            if (wr.status != event_wait_status::confirmed_done) {
                unconfirmed_inflight = true;
                if (fault_reason.empty()) fault_reason = wr.detail;
                (void) release_if_confirmed_else_retain(ev);
                throw q4::error(wr.detail.empty() ? "multi-gpu: unconfirmed stage event completion" : wr.detail);
            }
            free_confirmed_event(ev);
        };

        int64_t launched = done;
        int     k        = 0;
        bool    stopped  = false;
        while (launched < seg_end) {
            if (opt.cancel && opt.cancel->load(std::memory_order_relaxed)) {
                stopped = true;
                break;
            }
            const int s = k % P;
            if (ev_done[(size_t) s] >= 0) {
                wait_and_release_done(s);
                done += slot_T[(size_t) s];
                counters_.inputs += (uint64_t) slot_T[(size_t) s];
                res.n_done         = done;
                slot_T[(size_t) s] = 0;
                if (opt.progress && !opt.progress(done, in.n) && done < in.n) {
                    stopped = true;
                    break;
                }
            }

            const int64_t T         = std::min<int64_t>(mb, seg_end - launched);
            const bool    last_step = (launched + T == in.n);
            const int32_t n_out     = (opt.logits == q4::logits_mode::last && last_step) ? 1 : 0;

            q4_step_input si;
            si.T = T;
            if (in.tokens != nullptr) {
                si.tokens = in.tokens + launched;
                si.pos    = in.pos != nullptr ? in.pos + launched : nullptr;
            } else {
                si.embd = in.embd + launched * (int64_t) info_.n_embd;
                si.pos  = in.pos + 4 * launched;
            }
            si.n_out = n_out;
            si.slot   = seq;
            si.flags  = opt_.repeatable ? q4_step_repeatable : 0;
            uint8_t *     rec = host_rec(s);
            const q4_step st  = builder_->build(S.cells, si, rec);

            upload_step_record(parts_[0], st, rec, parts_[0].L, parts_[0].rec_slots[(size_t) s]);
            for (int d = 1; d < n_dev_; ++d) {
                const q4_launch lc{d, q4_queue_copy};
                upload_step_record(parts_[(size_t) d], st, rec, lc, parts_[(size_t) d].rec_slots[(size_t) s]);
                ev_up[(size_t) d] = ops_->event_record(lc);
            }

            parts_[0].f.rec = parts_[0].rec_slots[(size_t) s];
            pipe_step_prep(parts_[0], st.T);
            q4_dev_forward_step(parts_[0].f, st);

            const size_t hop_bytes = (size_t) (T * D) * sizeof(float);
            for (int d = 1; d < n_dev_; ++d) {
                dev_part & pt = parts_[(size_t) d];
                ops_->copy_peer(d, pt.hop_in[(size_t) s], d - 1, q4_dev_forward_res(parts_[(size_t) (d - 1)].f),
                                hop_bytes);
                ops_->copy(pt.L, q4_dev_forward_res(pt.f), pt.hop_in[(size_t) s], hop_bytes);
                if (ev_up[(size_t) d] >= 0) {
                    ops_->event_wait(pt.L, ev_up[(size_t) d]);
                    ops_->event_free(ev_up[(size_t) d]);
                    ev_up[(size_t) d] = -1;
                }
                pt.f.rec = pt.rec_slots[(size_t) s];
                pipe_step_prep(pt, st.T);
                q4_dev_forward_step(pt.f, st);
            }

            if (n_out > 0) {
                if (want_argmax && split_head_) {
                    argmax_rows.resize(1, -1);
                    if (sharded_head_) {
                        run_sharded_head_greedy(n_out, argmax_rows.data());
                    } else {
                        read_greedy_single(n_out, argmax_rows.data());
                    }
                } else if (want_argmax && sharded_head_) {
                    argmax_rows.resize(1, -1);
                    run_sharded_head_argmax(n_out, argmax_rows.data());
                } else if (want_argmax && relocated_head_) {
                    argmax_rows.resize(1, -1);
                    run_relocated_head_argmax(n_out, argmax_rows.data());
                } else {
                    rows.resize((size_t) V);
                    if (sharded_head_) {
                        run_sharded_head(n_out, rows.data());
                    } else if (relocated_head_) {
                        run_relocated_head(n_out, rows.data());
                    } else {
                        ops_->copy(parts_[(size_t) head_dev_].L, rows.data(), parts_[(size_t) head_dev_].f.logits,
                                   (size_t) V * sizeof(float));
                    }
                }
            }

            ev_done[(size_t) s] = ops_->event_record(parts_[(size_t) head_dev_].L);
            slot_T[(size_t) s]  = T;
            launched += T;
            ++k;
        }

        const int first_live = k >= P ? (k - P) : 0;
        for (int j = first_live; j < k; ++j) {
            const int s = j % P;
            if (ev_done[(size_t) s] >= 0) {
                wait_and_release_done(s);
                done += slot_T[(size_t) s];
                counters_.inputs += (uint64_t) slot_T[(size_t) s];
                res.n_done         = done;
                slot_T[(size_t) s] = 0;
                if (!stopped && opt.progress && !opt.progress(done, in.n) && done < in.n) {
                    stopped = true;
                }
            }
        }
        return stopped;
    }

    bool run_mtp_step(dev_part & hp_dev, const q4_step & st, int parity, const q4a_head * pick = nullptr) {
        float * h[2] = {q4_dev_mtp_h(hp_dev.f, 0), q4_dev_mtp_h(hp_dev.f, 1)};
        const bool host_lane = lane_step(hp_dev, st.T, 1);
        small_scope scratch(hp_dev, true);  // a draft step is a short step
        if (!hp_dev.graphs || hp_dev.f.host_sel || host_lane) {
            q4_dev_mtp_step(hp_dev.f, st, h[parity], h[parity ^ 1]);
            return false;
        }
        const uint64_t cur_mtp_fitq_gen    = ops_->fitq_scratch_generation(hp_dev.L.dev);
        const uint64_t cur_mtp_scratch_gen = ops_->graph_scratch_generation(hp_dev.L.dev);
        if (mtp_fitq_gen_ != cur_mtp_fitq_gen || mtp_scratch_gen_ != cur_mtp_scratch_gen) {
            for (const auto & g : mtp_graphs_) {
                try {
                    ops_->graph_free(g.second);
                } catch (...) {
                }
            }
            mtp_graphs_.clear();
            mtp_fitq_gen_    = cur_mtp_fitq_gen;
            mtp_scratch_gen_ = cur_mtp_scratch_gen;
        }
        const bool     fuse_pick =
            pick != nullptr &&
            (hp_dev.di.backend == "cuda" || hp_dev.di.backend == "hip" || is_wsl2_sycl_);
        const uint64_t dv_tag    = (uint64_t) (uint32_t) (hp_dev.f.draft_vocab >> 7);
        const uint64_t base_key  = ((uint64_t) (uint32_t) st.slot & 0xffffull) |
                                   (((uint64_t) (uint32_t) parity & 1ull) << 16) |
                                   (((uint64_t) (uint32_t) st.flags & 0xffffull) << 24) | (dv_tag << 40) |
                                   (fuse_pick ? (1ull << 63) : 0ull);
        uint32_t p_bits = 0;
        int32_t  nv_key = 0;
        if (fuse_pick) {
            std::memcpy(&p_bits, &pick->p_min, sizeof(p_bits));
            nv_key = pick->n_vocab;
        }
        const auto key = std::make_tuple(base_key, nv_key, p_bits);
        auto it = mtp_graphs_.find(key);
        if (it == mtp_graphs_.end()) {
            ops_->graph_begin(hp_dev.L);
            try {
                q4_dev_mtp_step(hp_dev.f, st, h[parity], h[parity ^ 1]);
                if (fuse_pick) {
                    uint8_t * const slot_draft_buf = draft_buf_for(st.slot);
                    ops_->fill(hp_dev.L, slot_draft_buf, 0, sizeof(int32_t));
                    ops_->draft_pick(hp_dev.L, *pick);
                }
            } catch (...) {
                try {
                    ops_->graph_free(ops_->graph_end(hp_dev.L));
                } catch (...) {
                }
                throw;
            }
            it = mtp_graphs_.emplace(key, ops_->graph_end(hp_dev.L)).first;
        }
        ops_->graph_launch(hp_dev.L, it->second);
        return fuse_pick;
    }

    void drop_graphs() noexcept {
        for (dev_part & pt : parts_) {
            for (const auto & g : pt.graphs_map) {
                try {
                    ops_->graph_free(g.second);
                } catch (...) {
                }
            }
            pt.graphs_map.clear();
        }
        for (q4_fwd_lane & l : lanes_) {
            l.drop_graphs(ops_.get());
        }
        for (const auto & g : mtp_graphs_) {
            try {
                ops_->graph_free(g.second);
            } catch (...) {
            }
        }
        mtp_graphs_.clear();
    }

    void release_steer() noexcept {
        for (dev_part & pt : parts_) {
            if (pt.abl_dev != nullptr) {
                try {
                    ops_->release(pt.dev, pt.abl_dev, q4_mem::device);
                } catch (...) {
                }
                pt.abl_dev = nullptr;
            }
            pt.f.abl_dir = nullptr;
            pt.f.ablate  = false;
            pt.f.abl_scale.clear();
        }
        has_steer_ = false;
    }

    static uint8_t * align16(uint8_t * p) { return (uint8_t *) (((uintptr_t) p + 15) & ~(uintptr_t) 15); }

    uint8_t * host_rec(int slot) {
        return align16(rec_pin_[(size_t) slot] != nullptr ? rec_pin_[(size_t) slot] : rec_h_[(size_t) slot].data());
    }

    static uint8_t * slot_ptr(const dev_part & pt, int32_t s) {
        return pt.f.state + (uint64_t) s * pt.sl.slot_bytes;
    }
    static uint8_t * kraw_ptr(const dev_part & pt, int32_t s, int32_t il) {
        return pt.f.kraw + (uint64_t) s * pt.kraw_slot + pt.kraw_off[(size_t) il];
    }

    void check_seq(int32_t seq) const {
        require_usable();
        if (seq < 0 || seq >= n_s_ || !seqs_[(size_t) seq].used) {
            throw error("GPU backend: unknown sequence " + std::to_string(seq));
        }
        if (seqs_[(size_t) seq].invalidated) {
            throw error("GPU backend: sequence " + std::to_string(seq) + " invalidated after pipeline timeout");
        }
    }

    // The backing pages are authoritative. Invalidate only the directory
    // and frame metadata; cache payloads cannot be read until republished.
    void reset_clock(int32_t s, bool mtp_only = false) {
        if (!opt_.kv_resident) {
            return;
        }
        for (const dev_part & pt : parts_) {
            if (!pt.f.clock_base) {
                continue;
            }
            auto * slot = pt.f.clock_base + pt.kl.clock_slot_bytes * s;
            for (size_t il = mtp_only ? m_.hp().n_layer : 0; il < pt.kl.clocks.size(); ++il) {
                if (pt.kl.clock_off[il] != q4_none) {
                    ops_->fill(pt.L, slot + pt.kl.clock_off[il], 0, (size_t) pt.kl.clocks[il].payload);
                }
            }
        }
    }

    void clear(int32_t s) {
        windows_.invalidate(s);
        seqs_[(size_t) s].cells.clear();
        if (mixed_) {
            mixed_->reset(0);
        }
        seqs_[(size_t) s].recent_toks.clear();
        seqs_[(size_t) s].recent_pos  = 0;
        seqs_[(size_t) s].draft_vocab = 0;
        seqs_[(size_t) s].miss_floor  = 0;
        seqs_[(size_t) s].hit_streak  = 0;
        seqs_[(size_t) s].miss_streak = 0;
        reset_clock(s);
        pages_->truncate(s, 0);
        upload_pages(false);
        for (const dev_part & pt : parts_) {
            if (pt.kl.ring_slot_bytes) {
                ops_->fill(pt.L, ring_ptr(pt, s), 0, (size_t) pt.kl.ring_slot_bytes);
            }
            ops_->fill(pt.L, slot_ptr(pt, s), 0, (size_t) pt.sl.slot_bytes);
        }
        if (!taps_.empty()) {
            taps_[(size_t) s].clear();
        }
    }

    void upload_step_record(const dev_part & pt, const q4_step & st, const uint8_t * rec, const q4_launch & l,
                            uint8_t * dst, bool skip_ple = false) {
        const q4_step_layout & lay     = builder_->layout();
        const bool             tok_raw = (st.flags & q4_step_tok_raw) != 0 && m_.w().tok_embd != nullptr;
        const size_t           embd_bytes =
            tok_raw ? (size_t) ((uint64_t) st.T * q4::row_bytes(m_.w().tok_embd->type, lay.dims.n_embd))
                    : (size_t) st.T * (size_t) lay.dims.n_embd * sizeof(float);
        if (tok_raw && n_dev_ == 1 && st.off_out == lay.off_out && st.T > 0) {
            ops_->copy(l, dst, rec, (size_t) st.off_embd + embd_bytes);
            if (!skip_ple && lay.dims.ple) {
                ops_->copy(l, dst + st.off_ple, rec + st.off_ple,
                           (size_t) st.T * (size_t) lay.dims.n_embd * sizeof(float));
            }
            if (st.n_out > 0) {
                ops_->copy(l, dst + st.off_out, rec + st.off_out, (size_t) st.n_out * sizeof(int32_t));
            }
            if (pt.has_mtp && lay.dims.mtp && (st.flags & q4_step_mtp) != 0) {
                ops_->copy(l, dst + st.off_mtp_h, rec + st.off_mtp_h, (size_t) lay.dims.hc_dim * sizeof(float));
            }
            if (pt.has_mtp && lay.dims.mtp_embd && (st.flags & q4_step_embd) == 0 && (st.flags & q4_step_tok_rows) != 0) {
                ops_->copy(l, dst + lay.off_mtp_embd, rec + lay.off_mtp_embd,
                           (size_t) st.T * (size_t) lay.dims.n_embd * sizeof(float));
            }
            return;
        }
        if (n_dev_ == 1 && st.off_out != lay.off_out) {
            const size_t cbytes = (size_t) st.off_out + (size_t) st.n_out * sizeof(int32_t);
            ops_->copy(l, dst, rec, cbytes);
            if (pt.has_mtp && lay.dims.mtp_embd && (st.flags & q4_step_embd) == 0 && (st.flags & q4_step_tok_rows) != 0) {
                ops_->copy(l, dst + lay.off_mtp_embd, rec + lay.off_mtp_embd,
                           (size_t) st.T * (size_t) lay.dims.n_embd * sizeof(float));
            }
            return;
        }
        if (!skip_ple && (st.T <= 0 || (n_dev_ == 1 && st.T * 2 >= lay.dims.T_cap))) {
            ops_->copy(l, dst, rec, lay.bytes);
            return;
        }
        if (skip_ple && n_dev_ == 1 && lay.dims.ple && st.T * 2 >= lay.dims.T_cap) {
            ops_->copy(l, dst, rec, lay.off_ple);
            if (lay.bytes > lay.off_out) {
                ops_->copy(l, dst + lay.off_out, rec + lay.off_out, lay.bytes - lay.off_out);
            }
            return;
        }
        ops_->copy(l, dst, rec, q4_step_header_bytes);
        if (pt.dev == 0 || pt.has_attn || pt.has_ple) {
            ops_->copy(l, dst + st.off_tok, rec + st.off_tok, (size_t) st.T * sizeof(int32_t));
        }
        if (pt.has_attn) {
            ops_->copy(l, dst + st.off_pin, rec + st.off_pin, (size_t) st.T * 4 * sizeof(int32_t));
            if (lay.dims.n_rot > 0) {
                ops_->copy(l, dst + st.off_rope, rec + st.off_rope,
                           (size_t) st.T * (size_t) lay.dims.n_rot * sizeof(float));
                if (st.n_pools > st.pool0) {
                    ops_->copy(l, dst + st.off_rope_pool, rec + st.off_rope_pool,
                               (size_t) (st.n_pools - st.pool0) * (size_t) lay.dims.n_rot * sizeof(float));
                }
            }
        }
        const bool mtp_own_embd = n_dev_ > 1 && lay.dims.mtp_embd && (st.flags & q4_step_embd) == 0;
        const bool need_embd    = pt.dev == 0 || (pt.has_mtp && !mtp_own_embd);
        if (need_embd && lay.dims.embd && (st.flags & (q4_step_embd | q4_step_tok_rows)) != 0) {
            ops_->copy(l, dst + st.off_embd, rec + st.off_embd, embd_bytes);
        }
        if (pt.has_mtp && lay.dims.mtp_embd && (st.flags & q4_step_embd) == 0 && (st.flags & q4_step_tok_rows) != 0) {
            ops_->copy(l, dst + lay.off_mtp_embd, rec + lay.off_mtp_embd,
                       (size_t) st.T * (size_t) lay.dims.n_embd * sizeof(float));
        }
        if (!skip_ple && pt.has_ple && lay.dims.ple) {
            ops_->copy(l, dst + st.off_ple, rec + st.off_ple,
                       (size_t) st.T * (size_t) lay.dims.n_embd * sizeof(float));
        }
        if (pt.has_head && st.n_out > 0) {
            ops_->copy(l, dst + st.off_out, rec + st.off_out, (size_t) st.n_out * sizeof(int32_t));
        }
        if (pt.has_mtp && lay.dims.mtp && (st.flags & q4_step_mtp) != 0) {
            ops_->copy(l, dst + st.off_mtp_h, rec + st.off_mtp_h, (size_t) lay.dims.hc_dim * sizeof(float));
        }
    }

    void upload_pages_dev(dev_part & pt, bool force) {
        if (pt.f.page_tab == nullptr) {
            return;
        }
        if (!force && pages_->version() == pt.pages_ver) {
            return;
        }
        const std::vector<int32_t> & t = pages_->table();
        ops_->copy(pt.L, const_cast<int32_t *>(pt.f.page_tab), t.data(), t.size() * sizeof(int32_t));
        pt.pages_ver = pages_->version();
    }

    void upload_pages(bool force) {
        for (dev_part & pt : parts_) {
            upload_pages_dev(pt, force);
        }
    }

    const q4::model &                m_;
    q4::gpu_backend_options          opt_;
    std::unique_ptr<q4_dev_ops>      ops_;
    int                              n_dev_ = 1, head_dev_ = 0, lm_head_dev_ = 0, ple_dev_ = -1;
    int                              pipe_slots_ = 1, pipe_mb_env_ = -1;
    int32_t                          Tc_ = 1, hop_cap_ = 0, n_s_ = 1, page_cells_ = 256, max_pg_ = 1, out_cap_ = 1;
    int32_t                          win_cap_  = 0;
    q4_dev_windows                   windows_;
    uint32_t                         kv_type_   = q4::T_F16;
    uint32_t                         fast_mask_ = 0;
    int32_t                          prefill_   = -1;
    bool tok_is_normal(int32_t tok) const {
        if (tok < 0) {
            return false;
        }
        return tok_is_normal_.empty() || ((size_t) tok < tok_is_normal_.size() && tok_is_normal_[(size_t) tok] != 0);
    }

    void record_tok(seq_t & S, int32_t tok) const {
        if (!tok_is_normal(tok)) {
            return;
        }
        constexpr size_t k_win = 256;
        if (S.recent_toks.size() < k_win) {
            S.recent_toks.push_back(tok);
        } else {
            S.recent_toks[S.recent_pos] = tok;
            S.recent_pos                = (S.recent_pos + 1) % k_win;
        }
    }

    // Adaptive draft-head vocabulary prefix (zero fixed ladder): derived from V = n_vocab and the observed
    // recent normal token-id distribution of this sequence (special/control tokens excluded via model metadata),
    // quantized to 16 coarse slab-aligned steps and widened on a miss.
    int32_t choose_draft_vocab(seq_t & S, int32_t last, int32_t V) const {
        if (!mtp_head_prefix_ok_ || V <= 0) {
            return V;
        }
        constexpr int32_t k_align = 128;
        if (draft_vocab_env_ > 0) {
            const int32_t aligned = ((draft_vocab_env_ + k_align - 1) / k_align) * k_align;
            return aligned < V ? std::max(k_align, aligned) : V;
        }
        const int32_t step = (((V / 16) + k_align - 1) / k_align) * k_align;
        if (step <= 0 || 2 * step >= V) {
            return V;
        }
        auto round_step = [&](int32_t x) -> int32_t {
            if (x <= 0) {
                return step;
            }
            const int64_t r = ((int64_t) x + step - 1) / step * step;
            return r >= V ? V : (int32_t) r;
        };
        const bool norm_last = tok_is_normal(last);
        if (norm_last) {
            record_tok(S, last);
        }
        if (S.draft_vocab > 0 && S.draft_vocab < V && norm_last) {
            if (last >= S.draft_vocab) {
                ++S.miss_streak;
                if (S.miss_streak >= 2) {
                    S.miss_floor = std::max(S.miss_floor, round_step(last + 1));
                }
                S.hit_streak = 0;
            } else {
                ++S.hit_streak;
                if (S.hit_streak >= 8) {
                    S.miss_streak = 0;
                }
                if (S.miss_floor > 0 && S.hit_streak >= 16) {
                    S.miss_floor = 0;
                    S.hit_streak = 0;
                }
            }
        }
        const int32_t floor_v = std::min(V, 2 * step);
        int32_t       want    = floor_v;
        if (!S.recent_toks.empty()) {
            std::vector<int32_t> tmp = S.recent_toks;
            const size_t         idx = std::min(tmp.size() - 1, (tmp.size() * 96) / 100);
            std::nth_element(tmp.begin(), tmp.begin() + (ptrdiff_t) idx, tmp.end());
            const int32_t p96 = tmp[idx];
            want              = round_step(p96 + (step / 2));
        }
        int32_t chosen = std::max({floor_v, want, S.miss_floor});
        if (chosen > V) {
            chosen = V;
        }
        S.draft_vocab = chosen;
        return chosen;
    }

    bool                             mtp_                = false;
    bool                             sharded_head_       = false;
    bool                             split_head_         = false;
    bool                             relocated_head_     = false;
    float *                          head_pin_           = nullptr;
    uint64_t *                       head_arg_pin_       = nullptr;
    int32_t                          head_pin_rows_      = 0;
    bool                             mtp_head_prefix_ok_ = false;
    int32_t                          draft_vocab_env_    = -1;
    std::vector<uint8_t>             tok_is_normal_;
    bool                             has_steer_ = false;
    std::string                      split_note_;
    std::vector<int>                 manual_counts_;
    std::vector<dev_part>            parts_;
    uint64_t                         total_slot_bytes_ = 0;
    std::map<std::tuple<uint64_t, int32_t, uint32_t>, int> mtp_graphs_;
    uint64_t                                               mtp_fitq_gen_    = 0;
    uint64_t                                               mtp_scratch_gen_ = 0;
    uint8_t * draft_buf_for(int32_t seq) const {
        return draft_buf_ != nullptr ? draft_buf_ + (uint64_t) seq * draft_buf_stride_ : nullptr;
    }
    uint8_t * mtp_pool_save_for(int32_t seq) const {
        return mtp_pool_save_ != nullptr ? mtp_pool_save_ + (uint64_t) seq * mtp_pool_save_stride_ : nullptr;
    }
    uint8_t * draft_pin_for(int32_t seq) const {
        return draft_pin_ != nullptr ? draft_pin_ + (size_t) seq * 64u : nullptr;
    }

    uint8_t *                        draft_buf_            = nullptr;
    uint64_t                         draft_buf_stride_     = 0;
    uint8_t *                        mtp_pool_save_        = nullptr;
    uint64_t                         mtp_pool_save_stride_ = 0;
    void *                           argmax_scratch_ = nullptr;
    int32_t *                        argmax_out_dev_ = nullptr;
    uint8_t *                        bp4_ctrl_       = nullptr;
    int32_t *                        win_commit_dev_ = nullptr;
    bool                             top_on_         = true;     // MAYA_Q4_GPU_VERIFY_TOP
    bool                             top_ok_         = true;     // the device offers top_rows (false once refused)
    int32_t                          top_cap_        = 0;        // rows top_rows serves in one step
    void *                           top_scratch_    = nullptr;
    q4a_top *                        top_out_dev_    = nullptr;
    std::vector<q4a_top>             top_host_;
    q4w_plan                         plan_;
    std::unique_ptr<q4_expert_tiers> tiers_;
    std::unique_ptr<q4_kv_pages>     pages_;
    std::unique_ptr<q4::thread_pool> step_pool_;
    std::unique_ptr<q4_ple_cache>    ple_cache_;  // MAYA_Q4_PLE_CACHE_MB / gpu_backend_options::ple_cache_mb
    std::unique_ptr<q4_step_builder> builder_;
    std::vector<std::vector<uint8_t>> rec_h_;
    std::vector<uint8_t *>           rec_pin_;
    std::vector<seq_t>               seqs_;
    std::map<int32_t, rp_t>          rps_;
    int32_t                          next_rp_ = 0;
    std::vector<int32_t>             tap_ids_;
    std::unique_ptr<q4::mixed_history> mixed_;
    std::vector<std::vector<std::vector<float>>> taps_;
    std::vector<int32_t>             attn_layers_;
    std::vector<int32_t>             gdn_layers_;
    std::vector<int32_t>             mtp_layers_;
    q4::backend_info                 info_;
    q4::backend_counters             counters_;
    // RAM-held FITQ experts on the host (setup_ram_experts)
    std::unique_ptr<q4_lane_pool>    lane_pool_;
    std::vector<q4_fwd_lane>         lanes_;       // one per device part (sized once: the parts keep pointers)
    std::unordered_map<const uint32_t *, std::vector<uint32_t>> lane_signs_;
    // experts placed by use (use_step)
    bool                             swap_on_ = false, use_paused_ = false;
    bool                             lend_on_ = false;           // spare VRAM is lent to experts (expert_lend_wanted)
    uint64_t                         kv_lend_ver_ = ~(uint64_t) 0;  // the page table's version the lent pages follow
    double                           chunk_s_ = 0.0;             // the last prompt chunk's seconds
    std::string                      chunk_note_;
    uint64_t                         profile_at_  = 0;           // the counted steps at the last profile write
    bool                             lend_check_  = false;       // MAYA_Q4_GPU_EXPERT_LEND_CHECK
    uint64_t                         lend_checks_ = 0;
    std::string                      use_note_;
    std::vector<int32_t>             sel_host_, chunk_host_;
    uint64_t                         use_steps_ = 0, use_win_[2] = {0, 0};  // steps; the window's picks: VRAM, other
    struct lane_live {
        double   mean = 0.0;    // a step's seconds on the side in use, a running mean
        double   look_s = 0.0;  // the seconds of the look at the other side so far
        uint32_t n = 0;
        int32_t  look = 0;      // steps of the look still to run
    };
    static constexpr int32_t         k_lane_look = 16;   // steps of a look; a look every 16 times that many steps
    lane_live                        live_[2][9];
    bool                             lane_side_[2][9] = {};  // [kind][T]: the side in use (true: the host)
    bool                             lane_online_ = false;
    bool                             lane_t_[9] = {};    // [T]: steps of T inputs (1 .. 8) leave them to the host
    bool                             lane_any_  = false;
    bool                             is_wsl2_sycl_ = false;
    int32_t *                        sel_pin_      = nullptr;
    uint8_t *                        draft_pin_    = nullptr;
    bool                             pipeline_faulted_ = false;
    bool                             unconfirmed_without_event_ = false;
    std::string                      pipeline_fault_reason_;
    std::vector<int>                 retained_inflight_events_;
    std::string                      ram_note_;    // what was decided, for the start line
#if defined(_WIN32)
    q4_win_hip_d0_keepalive          win_d0_ka_;
#endif
};

}  // namespace

namespace q4 {

std::unique_ptr<backend> make_dev_backend(const model & m, const gpu_backend_options & opt,
                                          std::unique_ptr<q4_dev_ops> ops) {
    return std::unique_ptr<backend>(new dev_backend(m, opt, std::move(ops)));
}

}  // namespace q4
