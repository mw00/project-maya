// Project Maya - nemochonk
// Cross-vendor multi-GPU remote helper IPC over POSIX shared memory (/dev/shm).
// Allows any two maya-nemochonk builds (e.g. CUDA lead + AMD HIP helper, AMD HIP lead + NVIDIA CUDA helper,
// CUDA/HIP + Intel SYCL helper, or two processes of the same backend) to share MoE experts across GPUs of
// different vendors on a single Linux host with zero cross-vendor driver coupling.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace nc {

static constexpr uint32_t kNcRhMagic     = 0x4E435248u;  // "NCRH"
static constexpr uint32_t kNcRhVersion   = 3u;
static constexpr uint32_t kNcRhSlots     = 2u;
static constexpr uint32_t kNcRhJobSlots  = 64u;
static constexpr uint32_t kNcRhMaxT      = 65536u;
static constexpr uint32_t kNcRhMaxLayers = 4096u;
static constexpr uint32_t kNcRhMaxExps   = 65536u;
static constexpr uint32_t kNcRhMaxDim    = 65536u;

static constexpr uint32_t kNcRhFlagPrefill     = 1u;  // Input flag: prefill (T > 8)
static constexpr uint32_t kNcRhFlagZeroOut     = 2u;  // Output flag set by Helper: zero remote hits
static constexpr uint32_t kNcRhFlagPromote     = 4u;  // Input flag: promote swap command
static constexpr uint32_t kNcRhValidInputFlags = kNcRhFlagPrefill | kNcRhFlagPromote;

static constexpr uint32_t kNcRhProfFlagValid    = 1u;  // Lead published validated NCEPROF1 hits matching expert_order
static constexpr uint32_t kNcRhProfFlagDisabled = 2u;  // Lead disabled profiling (MAYA_NC_PROFILE off or repeatable)

enum NcRhMode : uint32_t {
    NC_RH_MODE_COLD = 0u,  // Helper loads experts that did not fit in Lead VRAM (complementary VRAM extension)
    NC_RH_MODE_HOT  = 1u,  // Helper loads hottest experts from top of profile (fast discrete helper + UMA lead)
};

struct NcRhConfig {
    uint32_t n_layer = 0u;
    uint32_t n_exp   = 0u;
    uint32_t L       = 0u;
    uint32_t k       = 0u;
    uint32_t max_T   = 0u;
    uint32_t has_mtp = 0u;
    uint32_t mode    = 0u;

    uint32_t total_layers() const { return n_layer + (has_mtp ? 1u : 0u); }
};

struct NcRhJob {
    int32_t  layer_idx;  // 0..n_layer-1 for trunk, n_layer for MTP (-1 for promote)
    int32_t  T;          // active token count (1..max_T), or swap count for promote
    uint32_t flags;      // kNcRhFlagPrefill / kNcRhFlagZeroOut / kNcRhFlagPromote
    uint32_t data_slot;  // 0..kNcRhSlots-1 index into slot_lat/ids/wts/out
};

static inline bool nc_rh_mul_overflow_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a == 0ull || b == 0ull) {
        out = 0ull;
        return false;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return true;
    }
    out = a * b;
    return false;
}

static inline bool nc_rh_add_overflow_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return true;
    }
    out = a + b;
    return false;
}

static inline bool nc_rh_align_page_checked(uint64_t n, uint64_t & out) {
    if (n > std::numeric_limits<uint64_t>::max() - 4095ull) {
        return false;
    }
    out = (n + 4095ull) & ~uint64_t(4095ull);
    return true;
}

static inline uint32_t nc_rh_max_promote_swaps(uint32_t max_T, uint32_t k) {
    uint64_t slots = 0ull;
    if (nc_rh_mul_overflow_u64((uint64_t) max_T, (uint64_t) k, slots)) {
        return 0u;
    }
    const uint64_t swaps = slots / 3ull;
    if (swaps > (uint64_t) std::numeric_limits<int32_t>::max()) {
        return (uint32_t) std::numeric_limits<int32_t>::max();
    }
    return (uint32_t) swaps;
}

static inline bool nc_rh_is_valid_shm_name(const std::string & name) {
    if (name.size() < 2u || name[0] != '/') {
        return false;
    }
    if (name == "/." || name == "/..") {
        return false;
    }
    for (size_t i = 1u; i < name.size(); ++i) {
        if (name[i] == '/' || name[i] == '\0') {
            return false;
        }
    }
    return true;
}

static inline bool nc_rh_validate_config(const NcRhConfig & cfg, std::string & err) {
    if (cfg.n_layer == 0u || cfg.n_layer > kNcRhMaxLayers) {
        err = "rhelper: invalid n_layer";
        return false;
    }
    if (cfg.n_exp == 0u || cfg.n_exp > kNcRhMaxExps) {
        err = "rhelper: invalid n_exp";
        return false;
    }
    if (cfg.L == 0u || cfg.L > kNcRhMaxDim) {
        err = "rhelper: invalid latent dimension L";
        return false;
    }
    if (cfg.k == 0u || cfg.k > cfg.n_exp) {
        err = "rhelper: invalid top-k";
        return false;
    }
    if (cfg.max_T == 0u || cfg.max_T > kNcRhMaxT) {
        err = "rhelper: invalid max_T";
        return false;
    }
    if (cfg.has_mtp > 1u || cfg.mode > (uint32_t) NC_RH_MODE_HOT) {
        err = "rhelper: invalid header mode/has_mtp";
        return false;
    }
    uint64_t pairs = 0ull, lats = 0ull;
    if (nc_rh_mul_overflow_u64((uint64_t) cfg.max_T, (uint64_t) cfg.k, pairs) ||
        pairs > (uint64_t) std::numeric_limits<int32_t>::max() ||
        nc_rh_mul_overflow_u64((uint64_t) cfg.max_T, (uint64_t) cfg.L, lats) ||
        lats > (uint64_t) std::numeric_limits<int32_t>::max()) {
        err = "rhelper: slot dimensions overflow int32";
        return false;
    }
    return true;
}

static inline bool nc_rh_validate_job(const NcRhConfig & cfg, const NcRhJob & job,
                                      uint64_t expected_seq, uint64_t observed_job_seq,
                                      std::string & err) {
    if (expected_seq == 0ull || observed_job_seq < expected_seq) {
        err = "rhelper: job sequence not ready";
        return false;
    }
    // Data buffers are 2-slot alternating while descriptors live in a 64-entry ring;
    // require the exact expected generation so skipped sequences (e.g. 1 -> 3 onto the
    // same alternating data slot) cannot pass with overwritten input buffers.
    if (observed_job_seq != expected_seq) {
        err = "rhelper: job sequence skipped generation (expected " +
              std::to_string(expected_seq) + ", observed " + std::to_string(observed_job_seq) + ")";
        return false;
    }
    if (job.data_slot >= kNcRhSlots) {
        err = "rhelper: invalid data_slot " + std::to_string(job.data_slot);
        return false;
    }
    if ((job.flags & ~kNcRhValidInputFlags) != 0u) {
        err = "rhelper: unknown job flags 0x" + std::to_string(job.flags);
        return false;
    }
    if ((job.flags & kNcRhFlagPromote) != 0u) {
        if ((job.flags & kNcRhFlagPrefill) != 0u) {
            err = "rhelper: conflicting promote and prefill flags";
            return false;
        }
        if (job.layer_idx != -1) {
            err = "rhelper: promote command has invalid layer_idx";
            return false;
        }
        const uint32_t max_swaps = nc_rh_max_promote_swaps(cfg.max_T, cfg.k);
        if (job.T <= 0 || (uint32_t) job.T > max_swaps) {
            err = "rhelper: promote swap count " + std::to_string(job.T) +
                  " out of range [1, " + std::to_string(max_swaps) + "]";
            return false;
        }
        return true;
    }
    if (job.T <= 0 || (uint32_t) job.T > cfg.max_T) {
        err = "rhelper: batch size T=" + std::to_string(job.T) +
              " out of range [1, " + std::to_string(cfg.max_T) + "]";
        return false;
    }
    const uint32_t total_layers = cfg.total_layers();
    if (job.layer_idx < 0 || (uint32_t) job.layer_idx >= total_layers) {
        err = "rhelper: layer_idx " + std::to_string(job.layer_idx) +
              " out of range [0, " + std::to_string(total_layers) + ")";
        return false;
    }
    uint64_t n_pairs = 0ull, n_lat = 0ull;
    if (nc_rh_mul_overflow_u64((uint64_t) job.T, (uint64_t) cfg.k, n_pairs) ||
        n_pairs > (uint64_t) cfg.max_T * (uint64_t) cfg.k ||
        n_pairs > (uint64_t) std::numeric_limits<int32_t>::max() ||
        nc_rh_mul_overflow_u64((uint64_t) job.T, (uint64_t) cfg.L, n_lat) ||
        n_lat > (uint64_t) cfg.max_T * (uint64_t) cfg.L ||
        n_lat > (uint64_t) std::numeric_limits<int32_t>::max()) {
        err = "rhelper: job tensor dimensions overflow negotiated slot bounds";
        return false;
    }
    return true;
}

static inline bool nc_rh_validate_router_ids(const int32_t * ids, int32_t T, uint32_t k, uint32_t n_exp,
                                             std::string & err) {
    if (!ids || T <= 0 || k == 0u || n_exp == 0u) {
        err = "rhelper: invalid router id buffer or dimensions";
        return false;
    }
    uint64_t n_pairs = 0ull;
    if (nc_rh_mul_overflow_u64((uint64_t) T, (uint64_t) k, n_pairs) ||
        n_pairs > (uint64_t) std::numeric_limits<int32_t>::max()) {
        err = "rhelper: router id count overflow";
        return false;
    }
    for (uint64_t p = 0ull; p < n_pairs; ++p) {
        const int32_t eid = ids[p];
        if (eid < 0 || (uint32_t) eid >= n_exp) {
            err = "rhelper: router expert id " + std::to_string(eid) +
                  " out of range [0, " + std::to_string(n_exp) + ")";
            return false;
        }
    }
    return true;
}

static inline bool nc_rh_validate_promote_swaps(const NcRhConfig & cfg, const int32_t * swaps, int32_t n_swaps,
                                                std::string & err) {
    const uint32_t max_swaps = nc_rh_max_promote_swaps(cfg.max_T, cfg.k);
    if (!swaps || n_swaps <= 0 || (uint32_t) n_swaps > max_swaps) {
        err = "rhelper: invalid promote swap count";
        return false;
    }
    const uint32_t total_layers = cfg.total_layers();
    for (int32_t s = 0; s < n_swaps; ++s) {
        const int32_t lil   = swaps[(size_t) s * 3u + 0u];
        const int32_t in_e  = swaps[(size_t) s * 3u + 1u];
        const int32_t out_e = swaps[(size_t) s * 3u + 2u];
        if (lil < 0 || (uint32_t) lil >= total_layers ||
            in_e < 0 || (uint32_t) in_e >= cfg.n_exp ||
            out_e < 0 || (uint32_t) out_e >= cfg.n_exp ||
            in_e == out_e) {
            err = "rhelper: malformed promote swap entry at index " + std::to_string(s);
            return false;
        }
    }
    return true;
}

static inline bool nc_rh_validate_pass(const NcRhConfig & cfg, int32_t pass_T, uint32_t pass_n_layers,
                                       const int32_t * pass_layers, uint64_t base_j, uint64_t expected_next_seq,
                                       uint32_t verify_window, std::string & err) {
    if (pass_T <= 0 || (uint32_t) pass_T > cfg.max_T || (uint32_t) pass_T > verify_window) {
        err = "rhelper: pass_T " + std::to_string(pass_T) + " out of range";
        return false;
    }
    if (pass_n_layers == 0u || pass_n_layers > kNcRhJobSlots || !pass_layers) {
        err = "rhelper: pass_n_layers " + std::to_string(pass_n_layers) + " out of range";
        return false;
    }
    if (base_j == 0ull || base_j != expected_next_seq) {
        err = "rhelper: pass graph_job_base mismatch (" + std::to_string(base_j) +
              " != " + std::to_string(expected_next_seq) + ")";
        return false;
    }
    uint64_t end_seq = 0ull;
    if (nc_rh_add_overflow_u64(base_j, (uint64_t) pass_n_layers, end_seq)) {
        err = "rhelper: pass sequence overflow";
        return false;
    }
    const uint32_t total_layers = cfg.total_layers();
    for (uint32_t m = 0u; m < pass_n_layers; ++m) {
        const int32_t lil = pass_layers[m];
        if (lil < 0 || (uint32_t) lil >= total_layers) {
            err = "rhelper: pass layer " + std::to_string(lil) +
                  " at slot " + std::to_string(m) + " out of range";
            return false;
        }
    }
    return true;
}

static inline bool nc_rh_pass_fallback_must_wait_job(bool ran_pass, uint64_t observed_job_seq, uint64_t next_seq) {
    return !ran_pass && (observed_job_seq < next_seq);
}

enum NcRhPassStepStatus : uint32_t {
    NC_RH_STEP_WAIT     = 0u,  // job_seq < target; keep waiting
    NC_RH_STEP_OK       = 1u,  // job_seq == target and not cancelled/dead
    NC_RH_STEP_CANCEL   = 2u,  // quit/dead set -> stop accepting queued work cleanly
    NC_RH_STEP_PROTOCOL = 3u,  // skipped generation (job_seq > target) or overflow -> mark dead
};

static inline bool nc_rh_should_accept_work(uint32_t quit_flag, uint32_t dead_flag) {
    return quit_flag == 0u && dead_flag == 0u;
}

enum NcRhHostLoopAction : uint32_t {
    NC_RH_HOST_CONTINUE = 0u,  // quit == 0 && dead == 0: may accept work
    NC_RH_HOST_QUIT     = 1u,  // quit != 0 && dead == 0: normal clean shutdown
    NC_RH_HOST_FAIL     = 2u,  // dead != 0: failure exit (distinct from normal quit)
};

static inline NcRhHostLoopAction nc_rh_host_loop_action(uint32_t quit_flag, uint32_t dead_flag) {
    if (dead_flag != 0u) {
        return NC_RH_HOST_FAIL;
    }
    if (quit_flag != 0u) {
        return NC_RH_HOST_QUIT;
    }
    return NC_RH_HOST_CONTINUE;
}

enum NcRhPriorPassStatus : uint32_t {
    NC_RH_PRIOR_READY  = 0u,  // prior in-flight GPU work acknowledged (done_seq == prior_end_seq) and healthy
    NC_RH_PRIOR_WAIT   = 1u,  // prior GPU work still running (stream not ready, done_seq < prior_end_seq)
    NC_RH_PRIOR_QUIT   = 2u,  // normal quit observed (dead == 0)
    NC_RH_PRIOR_FAILED = 3u,  // dead != 0, stream error, unexpected forward done_seq, or stream finished without ack
};

static inline NcRhPriorPassStatus nc_rh_check_prior_pass(uint64_t prior_end_seq,
                                                         uint64_t observed_done_seq,
                                                         uint32_t quit_flag,
                                                         uint32_t dead_flag,
                                                         bool stream_done,
                                                         bool stream_error) {
    if (stream_error || dead_flag != 0u) {
        return NC_RH_PRIOR_FAILED;
    }
    if (prior_end_seq == 0ull) {
        return (quit_flag != 0u) ? NC_RH_PRIOR_QUIT : NC_RH_PRIOR_READY;
    }
    if (observed_done_seq > prior_end_seq) {
        return NC_RH_PRIOR_FAILED;
    }
    if (observed_done_seq == prior_end_seq) {
        return (quit_flag != 0u) ? NC_RH_PRIOR_QUIT : NC_RH_PRIOR_READY;
    }
    if (quit_flag != 0u) {
        return NC_RH_PRIOR_QUIT;
    }
    if (stream_done) {
        return NC_RH_PRIOR_FAILED;
    }
    return NC_RH_PRIOR_WAIT;
}

enum NcRhLeadAckStatus : uint32_t {
    NC_RH_ACK_WAIT  = 0u,  // dead == 0 && done_seq < expected_seq: keep waiting
    NC_RH_ACK_OK    = 1u,  // dead == 0 && done_seq == expected_seq: valid completion
    NC_RH_ACK_ERROR = 2u,  // dead != 0 || done_seq > expected_seq: helper failed or unexpected forward completion
};

static inline NcRhLeadAckStatus nc_rh_check_lead_ack(uint64_t observed_done_seq,
                                                     uint64_t expected_seq,
                                                     uint32_t dead_flag) {
    if (dead_flag != 0u) {
        return NC_RH_ACK_ERROR;
    }
    if (observed_done_seq < expected_seq) {
        return NC_RH_ACK_WAIT;
    }
    if (observed_done_seq != expected_seq) {
        return NC_RH_ACK_ERROR;
    }
    return NC_RH_ACK_OK;
}

enum NcRhPackChannel : uint32_t {
    NC_RH_PACK_SHARED  = 0u,  // Healthy remote pass: wait on shared rh_.hdr->pack_seq32
    NC_RH_PACK_PRIVATE = 1u,  // Cancelled/failover pass: wait on Lead-private h_moe_pack_flag_
};

static inline NcRhPackChannel nc_rh_select_pack_channel(bool cancelled) {
    return cancelled ? NC_RH_PACK_PRIVATE : NC_RH_PACK_SHARED;
}

// Exact 32-bit generation match on the active publication channel.
// Immune to half-range false positives from an inactive/dormant flag and safe across 32-bit wrap
// because each layer's GPU pack is serialized behind the host's done_flag release.
static inline bool nc_rh_pack_generation_ready(uint32_t observed_flag, uint32_t expected_seq) {
    return observed_flag == expected_seq;
}

// Wrap-safe 32-bit sequence-range allocation across two monotonic 64-bit sequence sources.
static inline uint32_t nc_rh_alloc_pack_seq_range(uint64_t & moe_pack_seq, uint64_t & rh_seq,
                                                  uint32_t count, bool use_rhelper) {
    if (use_rhelper && count > 0u && rh_seq > moe_pack_seq) {
        moe_pack_seq = rh_seq;
    }
    const uint32_t base_seq = (uint32_t) (moe_pack_seq + 1ull);
    if (count > 0u) {
        moe_pack_seq += (uint64_t) count;
        if (use_rhelper && moe_pack_seq > rh_seq) {
            rh_seq = moe_pack_seq;
        }
    }
    return base_seq;
}

static inline NcRhPassStepStatus nc_rh_check_pass_step(uint64_t captured_base, uint32_t m_off,
                                                       uint64_t observed_job_seq,
                                                       uint32_t quit_flag, uint32_t dead_flag,
                                                       uint64_t & out_target) {
    if (!nc_rh_should_accept_work(quit_flag, dead_flag)) {
        out_target = 0ull;
        return NC_RH_STEP_CANCEL;
    }
    if (nc_rh_add_overflow_u64(captured_base, (uint64_t) m_off, out_target)) {
        out_target = 0ull;
        return NC_RH_STEP_PROTOCOL;
    }
    if (observed_job_seq < out_target) {
        return NC_RH_STEP_WAIT;
    }
    if (observed_job_seq != out_target) {
        return NC_RH_STEP_PROTOCOL;
    }
    return NC_RH_STEP_OK;
}

static inline uint64_t nc_rh_mul_div_u64(uint64_t a, uint64_t b, uint64_t c) {
    if (c == 0ull || a == 0ull || b == 0ull) {
        return 0ull;
    }
    if (a <= std::numeric_limits<uint64_t>::max() / b) {
        return (a * b) / c;
    }
    const uint64_t q = a / c;
    const uint64_t r = a % c;
    uint64_t qb = 0ull;
    if (!nc_rh_mul_overflow_u64(q, b, qb)) {
        uint64_t rb_div = 0ull;
        if (r <= std::numeric_limits<uint64_t>::max() / b) {
            rb_div = (r * b) / c;
        } else {
            rb_div = static_cast<uint64_t>((static_cast<long double>(r) * static_cast<long double>(b)) /
                                           static_cast<long double>(c));
        }
        uint64_t res = 0ull;
        if (!nc_rh_add_overflow_u64(qb, rb_div, res)) {
            return res;
        }
    }
    const long double prod = (static_cast<long double>(a) * static_cast<long double>(b)) /
                             static_cast<long double>(c);
    if (prod >= static_cast<long double>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(prod);
}

static inline std::string nc_trim_ascii_lower(const char * raw) {
    if (!raw) {
        return {};
    }
    const char * b = raw;
    while (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n') {
        ++b;
    }
    const char * e = b + std::strlen(b);
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) {
        --e;
    }
    std::string out;
    out.reserve((size_t) (e - b));
    for (const char * p = b; p < e; ++p) {
        const unsigned char c = (unsigned char) *p;
        out.push_back((c >= 'A' && c <= 'Z') ? (char) (c - 'A' + 'a') : (char) c);
    }
    return out;
}

// Consistent MAYA_NC_PROFILE disable check shared by Lead and Helper.
static inline bool nc_profile_env_disabled(const char * env_val) {
    const std::string low = nc_trim_ascii_lower(env_val);
    return low == "0" || low == "off" || low == "false" || low == "none";
}

// Returns true when MAYA_NC_PROFILE specifies an explicit custom file path (not empty, disabled, or "auto").
static inline bool nc_profile_env_is_custom_path(const char * env_val, std::string & out_path) {
    out_path.clear();
    if (!env_val || !*env_val || nc_profile_env_disabled(env_val)) {
        return false;
    }
    const char * b = env_val;
    while (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n') {
        ++b;
    }
    const char * e = b + std::strlen(b);
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) {
        --e;
    }
    if (e <= b) {
        return false;
    }
    const std::string trimmed(b, (size_t) (e - b));
    if (nc_trim_ascii_lower(trimmed.c_str()) == "auto") {
        return false;
    }
    out_path = trimmed;
    return true;
}

// Resolve MAYA_NC_PROFILE path identically for Lead and Helper.
static inline std::string nc_resolve_profile_path(const char * env_val, const std::string & model_first_file) {
    if (env_val && *env_val) {
        if (nc_profile_env_disabled(env_val)) {
            return {};
        }
        std::string custom;
        if (nc_profile_env_is_custom_path(env_val, custom)) {
            return custom;
        }
    }
    if (!model_first_file.empty()) {
        return model_first_file + ".nc_eprof";
    }
    return {};
}

// Resolve MAYA_NC_PROFILE path for a run. In repeatable mode, automatic adjacent .nc_eprof files are
// ignored so placement stays deterministic across starts; only an explicitly selected custom path is
// loaded (and treated as immutable by callers).
static inline std::string nc_resolve_profile_path_for_run(const char * env_val,
                                                          const std::string & model_first_file,
                                                          bool repeatable) {
    if (repeatable) {
        std::string custom;
        if (nc_profile_env_is_custom_path(env_val, custom)) {
            return custom;
        }
        return {};
    }
    return nc_resolve_profile_path(env_val, model_first_file);
}

// Write a complete file to a unique sibling temporary file, flush and close with checked status, then
// atomically replace dest_path without deleting the previous destination first. Leaves any existing
// destination untouched on failure.
static inline bool nc_write_file_atomic(const std::string & dest_path, const void * data, size_t nbytes) {
    if (dest_path.empty() || (nbytes > 0u && data == nullptr)) {
        return false;
    }
    static std::atomic<uint64_t> s_tmp_seq{0ull};
    const uint64_t stamp = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
#if defined(_WIN32)
    const unsigned long pid = (unsigned long) GetCurrentProcessId();
    std::string tmp;
    HANDLE h = INVALID_HANDLE_VALUE;
    for (int attempt = 0; attempt < 32; ++attempt) {
        const uint64_t seq = s_tmp_seq.fetch_add(1ull, std::memory_order_relaxed);
        tmp = dest_path + ".tmp." + std::to_string(pid) + "." + std::to_string(stamp) + "." + std::to_string(seq);
        h = CreateFileA(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            break;
        }
        if (GetLastError() != ERROR_FILE_EXISTS) {
            return false;
        }
    }
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t left = nbytes;
    bool ok = true;
    while (left > 0u) {
        const DWORD chunk = (left > 0x40000000u) ? 0x40000000u : (DWORD) left;
        DWORD written = 0u;
        if (!WriteFile(h, p, chunk, &written, nullptr) || written == 0u) {
            ok = false;
            break;
        }
        p += written;
        left -= (size_t) written;
    }
    if (ok && !FlushFileBuffers(h)) {
        ok = false;
    }
    if (!CloseHandle(h)) {
        ok = false;
    }
    if (!ok) {
        DeleteFileA(tmp.c_str());
        return false;
    }
    if (!MoveFileExA(tmp.c_str(), dest_path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileA(tmp.c_str());
        return false;
    }
    return true;
#else
    const unsigned long pid = (unsigned long) ::getpid();
    std::string tmp;
    int fd = -1;
    int open_flags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_CLOEXEC
    open_flags |= O_CLOEXEC;
#endif
    for (int attempt = 0; attempt < 32; ++attempt) {
        const uint64_t seq = s_tmp_seq.fetch_add(1ull, std::memory_order_relaxed);
        tmp = dest_path + ".tmp." + std::to_string(pid) + "." + std::to_string(stamp) + "." + std::to_string(seq);
        fd = ::open(tmp.c_str(), open_flags, 0644);
        if (fd >= 0) {
            break;
        }
        if (errno != EEXIST) {
            return false;
        }
    }
    if (fd < 0) {
        return false;
    }
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t left = nbytes;
    bool ok = true;
    while (left > 0u) {
        const ssize_t w = ::write(fd, p, left);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            ok = false;
            break;
        }
        if (w == 0) {
            ok = false;
            break;
        }
        p += (size_t) w;
        left -= (size_t) w;
    }
    if (ok && ::fsync(fd) != 0 && errno != EINVAL && errno != EROFS
#ifdef ENOTSUP
        && errno != ENOTSUP
#endif
    ) {
        ok = false;
    }
    if (::close(fd) != 0) {
        ok = false;
    }
    if (!ok) {
        (void) ::unlink(tmp.c_str());
        return false;
    }
    if (::rename(tmp.c_str(), dest_path.c_str()) != 0) {
        (void) ::unlink(tmp.c_str());
        return false;
    }
    return true;
#endif
}

// Per-device integrated UMA usage without double-counting directly mapped file weights.
static inline uint64_t nc_calc_uma_used_bytes(uint64_t dev_local_alloc_bytes,
                                              bool uma_direct,
                                              uint64_t uma_reg_pool_bytes) noexcept {
    if (!uma_direct || uma_reg_pool_bytes == 0ull) {
        return dev_local_alloc_bytes;
    }
    const uint64_t mx = std::numeric_limits<uint64_t>::max();
    return (uma_reg_pool_bytes > mx - dev_local_alloc_bytes) ? mx : (dev_local_alloc_bytes + uma_reg_pool_bytes);
}

// Choose SYCL (batch_max, wave_pair_cap) strictly inside the backend memory fit check.
static inline bool nc_choose_sycl_batch_and_wave(int checked_bm, int env_bm, int64_t embd,
                                                 const std::function<bool(int bm, int wave)> & fits,
                                                 int & out_bm, int & out_wave) {
    const int kMinBm = 16;
    const int kMaxBm = 2048;
    const int def_cap = (embd >= 2048) ? kMaxBm : std::max(kMinBm, checked_bm);
    const int target_bm = (env_bm >= kMinBm && env_bm <= kMaxBm) ? env_bm : def_cap;
    const int bm_cands[] = {2048, 1024, 512, 256, 128, 64, 32, 16};
    const int wave_cands[] = {2048, 1024, 512, 256, 128, 64, 32, 16};
    auto try_bm = [&](int bm) -> bool {
        if (bm < kMinBm || bm > kMaxBm) { return false; }
        for (int wc : wave_cands) {
            if (wc < bm) { continue; }
            if (fits(bm, wc)) {
                out_bm = bm;
                out_wave = wc;
                return true;
            }
        }
        return false;
    };
    if (env_bm >= kMinBm && env_bm <= kMaxBm) {
        if (try_bm(env_bm)) { return true; }
    }
    for (int bm : bm_cands) {
        if (bm > target_bm) { continue; }
        if (try_bm(bm)) { return true; }
    }
    out_bm = kMinBm;
    out_wave = kMinBm;
    return false;
}

// Load and validate an NCEPROF1 expert profile snapshot (including optional MTP row).
static inline bool nc_load_nceprof1(const std::string & path, uint32_t n_layer, uint32_t n_exp,
                                    std::vector<std::vector<uint64_t>> & out_hits) {
    out_hits.clear();
    if (path.empty() || n_layer == 0u || n_exp == 0u) {
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    char magic[8] = {};
    uint32_t nl = 0u, ne = 0u, hm = 0u;
    if (!f.read(magic, 8) || std::memcmp(magic, "NCEPROF1", 8) != 0 ||
        !f.read(reinterpret_cast<char *>(&nl), 4) ||
        !f.read(reinterpret_cast<char *>(&ne), 4) ||
        !f.read(reinterpret_cast<char *>(&hm), 4) ||
        nl != n_layer || ne != n_exp || hm > 1u) {
        return false;
    }
    const size_t total_layers = (size_t) nl + (size_t) hm;
    std::vector<std::vector<uint64_t>> hits(total_layers, std::vector<uint64_t>(ne, 0ull));
    for (size_t il = 0; il < total_layers; ++il) {
        if (!f.read(reinterpret_cast<char *>(hits[il].data()),
                    (std::streamsize) ((size_t) ne * sizeof(uint64_t)))) {
            return false;
        }
    }
    out_hits = std::move(hits);
    return true;
}

static inline bool nc_rh_profile_snapshots_equal(const uint64_t * shm_hits, uint32_t shm_layers, uint32_t n_exp,
                                                 const std::vector<std::vector<uint64_t>> & file_hits) {
    if (!shm_hits || shm_layers == 0u || n_exp == 0u || file_hits.size() != (size_t) shm_layers) {
        return false;
    }
    for (uint32_t il = 0u; il < shm_layers; ++il) {
        if (file_hits[il].size() != (size_t) n_exp) {
            return false;
        }
        const uint64_t * row = shm_hits + (size_t) il * (size_t) n_exp;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            if (row[e] != file_hits[il][e]) {
                return false;
            }
        }
    }
    return true;
}

// Validate that a profile snapshot is non-empty and agrees with Lead's published expert_order / elig_order.
static inline bool nc_rh_validate_profile_snapshot(uint32_t total_layers, uint32_t n_layer, uint32_t n_exp,
                                                   const std::vector<uint32_t> & elig_cnt,
                                                   const std::vector<uint64_t> & pair_bytes_l,
                                                   const std::vector<std::vector<uint32_t>> & elig_order,
                                                   const uint64_t * prof_hits, uint32_t prof_layers,
                                                   const uint16_t * expert_order) {
    if (!prof_hits || n_layer == 0u || n_exp == 0u || total_layers == 0u ||
        total_layers > n_layer + 1u || prof_layers < n_layer || prof_layers > n_layer + 1u) {
        return false;
    }
    if (elig_cnt.size() < total_layers || pair_bytes_l.size() < total_layers || elig_order.size() < total_layers) {
        return false;
    }
    bool any_nonzero = false;
    std::vector<uint8_t> seen;
    if (expert_order) {
        seen.resize(n_exp, 0u);
    }
    for (uint32_t il = 0u; il < total_layers; ++il) {
        if (elig_cnt[il] > elig_order[il].size()) {
            return false;
        }
        if (elig_cnt[il] == 0u || pair_bytes_l[il] == 0ull) {
            continue;
        }
        if (il < prof_layers) {
            const uint64_t * row = prof_hits + (size_t) il * (size_t) n_exp;
            uint64_t lsum = 0ull;
            for (uint32_t e = 0u; e < n_exp; ++e) {
                if (row[e] > 0ull) {
                    any_nonzero = true;
                }
                lsum += (row[e] > std::numeric_limits<uint64_t>::max() - lsum)
                            ? (std::numeric_limits<uint64_t>::max() - lsum)
                            : row[e];
            }
            if (expert_order) {
                std::fill(seen.begin(), seen.end(), 0u);
                const uint16_t * ord = expert_order + (size_t) il * (size_t) n_exp;
                uint32_t prev = 0u;
                for (uint32_t j = 0u; j < n_exp; ++j) {
                    const uint32_t cur = (uint32_t) ord[j];
                    if (cur >= n_exp || seen[cur] != 0u) {
                        return false;
                    }
                    seen[cur] = 1u;
                    if (j > 0u) {
                        if (lsum > 0ull) {
                            if (row[prev] < row[cur] || (row[prev] == row[cur] && prev >= cur)) {
                                return false;
                            }
                        } else if (prev >= cur) {
                            return false;
                        }
                    }
                    prev = cur;
                }
            }
            uint32_t prev = 0u;
            for (uint32_t j = 0u; j < elig_cnt[il]; ++j) {
                const uint32_t cur = elig_order[il][j];
                if (cur >= n_exp) {
                    return false;
                }
                if (j > 0u) {
                    if (lsum > 0ull) {
                        if (row[prev] < row[cur] || (row[prev] == row[cur] && prev >= cur)) {
                            return false;
                        }
                    } else if (prev >= cur) {
                        return false;
                    }
                }
                prev = cur;
            }
        }
    }
    return any_nonzero;
}

// Helper VRAM expert slot allocation:
// - When profiling is enabled and validated: scales the per-layer floor proportionally to available bytes
//   across all eligible layers (preventing early layers from starving later/hotter layers), then ranks
//   remaining candidate slots globally by expected hits per byte (with 2x weight on the MTP layer).
// - When profiling is disabled, unusable, or disagrees: preserves exact proportional allocation.
static inline bool nc_rh_plan_helper_allocation(uint32_t total_layers, uint32_t n_layer, uint32_t n_exp,
                                                uint64_t exp_net_budget,
                                                const std::vector<uint32_t> & elig_cnt,
                                                const std::vector<uint64_t> & pair_bytes_l,
                                                const std::vector<std::vector<uint32_t>> & elig_order,
                                                bool use_profile,
                                                const uint64_t * prof_hits, uint32_t prof_layers,
                                                const uint16_t * expert_order,
                                                std::vector<uint32_t> & take_q) {
    take_q.assign(total_layers, 0u);
    if (total_layers == 0u || exp_net_budget == 0ull ||
        elig_cnt.size() < total_layers || pair_bytes_l.size() < total_layers || elig_order.size() < total_layers) {
        return false;
    }
    uint64_t total_elig_bytes = 0ull;
    for (uint32_t il = 0u; il < total_layers; ++il) {
        if (elig_cnt[il] == 0u || pair_bytes_l[il] == 0ull) {
            continue;
        }
        uint64_t need = 0ull;
        if (nc_rh_mul_overflow_u64((uint64_t) elig_cnt[il], pair_bytes_l[il], need) ||
            nc_rh_add_overflow_u64(total_elig_bytes, need, total_elig_bytes)) {
            return false;
        }
    }
    if (total_elig_bytes == 0ull) {
        return false;
    }
    if (exp_net_budget >= total_elig_bytes) {
        for (uint32_t il = 0u; il < total_layers; ++il) {
            if (elig_cnt[il] > 0u && pair_bytes_l[il] > 0ull) {
                take_q[il] = elig_cnt[il];
            }
        }
        return false;
    }

    if (use_profile &&
        nc_rh_validate_profile_snapshot(total_layers, n_layer, n_exp, elig_cnt, pair_bytes_l,
                                        elig_order, prof_hits, prof_layers, expert_order)) {
        constexpr uint32_t kFloorSlotsCap = 64u;
        uint64_t min_one_slot_bytes = 0ull;
        uint64_t total_floor_bytes  = 0ull;
        std::vector<uint32_t> floor_cap(total_layers, 0u);
        bool floor_overflow = false;
        for (uint32_t il = 0u; il < total_layers; ++il) {
            if (elig_cnt[il] == 0u || pair_bytes_l[il] == 0ull) {
                continue;
            }
            floor_cap[il] = std::min<uint32_t>(elig_cnt[il], kFloorSlotsCap);
            uint64_t fneed = 0ull;
            if (nc_rh_add_overflow_u64(min_one_slot_bytes, pair_bytes_l[il], min_one_slot_bytes) ||
                nc_rh_mul_overflow_u64((uint64_t) floor_cap[il], pair_bytes_l[il], fneed) ||
                nc_rh_add_overflow_u64(total_floor_bytes, fneed, total_floor_bytes)) {
                floor_overflow = true;
                break;
            }
        }

        uint64_t used_q = 0ull;
        // Stage 1: Scaled initial floor across all eligible layers (at most 50% of budget and <= 64 slots/layer).
        // Ensures every eligible layer gets a local swap victim when >= 1 slot per layer fits, without allowing
        // early layers to consume the entire budget and starve later/hotter layers.
        if (!floor_overflow && min_one_slot_bytes > 0ull && min_one_slot_bytes <= exp_net_budget) {
            for (uint32_t il = 0u; il < total_layers; ++il) {
                if (floor_cap[il] > 0u) {
                    take_q[il] = 1u;
                    used_q += pair_bytes_l[il];
                }
            }
            const uint64_t floor_budget = std::min<uint64_t>(total_floor_bytes, exp_net_budget / 2ull);
            if (floor_budget > used_q) {
                const uint64_t extra_budget = floor_budget - used_q;
                uint64_t extra_need_total = 0ull;
                for (uint32_t il = 0u; il < total_layers; ++il) {
                    if (floor_cap[il] > 1u) {
                        extra_need_total += (uint64_t) (floor_cap[il] - 1u) * pair_bytes_l[il];
                    }
                }
                if (extra_need_total > 0ull) {
                    for (uint32_t il = 0u; il < total_layers; ++il) {
                        if (floor_cap[il] <= 1u || pair_bytes_l[il] == 0ull) {
                            continue;
                        }
                        const uint64_t layer_extra_need = (uint64_t) (floor_cap[il] - 1u) * pair_bytes_l[il];
                        const uint64_t share_b = nc_rh_mul_div_u64(extra_budget, layer_extra_need, extra_need_total);
                        uint32_t add = (uint32_t) std::min<uint64_t>((uint64_t) (floor_cap[il] - 1u),
                                                                     share_b / pair_bytes_l[il]);
                        if (add > 0u) {
                            const uint64_t max_add = (exp_net_budget - used_q) / pair_bytes_l[il];
                            if ((uint64_t) add > max_add) {
                                add = (uint32_t) max_add;
                            }
                            take_q[il] += add;
                            used_q += (uint64_t) add * pair_bytes_l[il];
                        }
                    }
                }
            }
        }

        // Stage 2: Rank all remaining slots globally by expected hits per byte (with 2x priority on MTP layer).
        struct SlotScore {
            double   score;
            uint64_t pair_bytes;
            uint32_t rank;
            uint32_t il;
        };
        std::vector<SlotScore> cand;
        cand.reserve((size_t) total_layers * (size_t) n_exp);
        for (uint32_t il = 0u; il < total_layers; ++il) {
            if (elig_cnt[il] <= take_q[il] || pair_bytes_l[il] == 0ull) {
                continue;
            }
            double lsum = 0.0;
            const uint64_t * row = (il < prof_layers) ? (prof_hits + (size_t) il * (size_t) n_exp) : nullptr;
            if (row) {
                for (uint32_t e = 0u; e < n_exp; ++e) {
                    lsum += (double) row[e];
                }
            }
            const double w_layer = (il == n_layer) ? 2.0 : 1.0;
            const double inv_b   = 1.0 / (double) pair_bytes_l[il];
            for (uint32_t j = take_q[il]; j < elig_cnt[il]; ++j) {
                const uint32_t e = elig_order[il][j];
                const double expected_hit = (row && lsum > 0.0)
                    ? (w_layer * (double) row[e] / lsum)
                    : (w_layer * 1e-6 / (double) (j + 1u));
                cand.push_back({ expected_hit * inv_b, pair_bytes_l[il], j, il });
            }
        }
        std::sort(cand.begin(), cand.end(), [](const SlotScore & a, const SlotScore & b) {
            if (a.score != b.score) {
                return a.score > b.score;
            }
            if (a.pair_bytes != b.pair_bytes) {
                return a.pair_bytes < b.pair_bytes;
            }
            if (a.rank != b.rank) {
                return a.rank < b.rank;
            }
            return a.il < b.il;
        });
        for (const auto & sc : cand) {
            if (take_q[sc.il] < elig_cnt[sc.il] && used_q + pair_bytes_l[sc.il] <= exp_net_budget) {
                ++take_q[sc.il];
                used_q += pair_bytes_l[sc.il];
            }
        }
        return true;
    }

    // Proportional fallback (profiling disabled, unusable, or snapshots disagreed).
    uint64_t used_q = 0ull;
    for (uint32_t il = 0u; il < total_layers; ++il) {
        if (elig_cnt[il] == 0u || pair_bytes_l[il] == 0ull) {
            continue;
        }
        const uint64_t layer_need = (uint64_t) elig_cnt[il] * pair_bytes_l[il];
        const uint64_t share_b    = nc_rh_mul_div_u64(exp_net_budget, layer_need, total_elig_bytes);
        const uint32_t q          = (uint32_t) std::min<uint64_t>(elig_cnt[il], share_b / pair_bytes_l[il]);
        take_q[il] = q;
        used_q += (uint64_t) q * pair_bytes_l[il];
    }
    for (uint32_t il = 0u; il < total_layers; ++il) {
        if (elig_cnt[il] == 0u || pair_bytes_l[il] == 0ull) {
            continue;
        }
        if (take_q[il] < elig_cnt[il] && used_q + pair_bytes_l[il] <= exp_net_budget) {
            ++take_q[il];
            used_q += pair_bytes_l[il];
        }
    }
    return false;
}

struct alignas(64) NcRhHdr {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layer;     // trunk layers (total masks cover n_layer + has_mtp)
    uint32_t n_exp;       // routed experts per MoE layer
    uint32_t L;           // latent dimension
    uint32_t k;           // top-k experts per token
    uint32_t max_T;       // max batch size supported per job
    uint32_t has_mtp;     // 1 if MTP layer is included at index n_layer
    uint32_t mode;        // NcRhMode
    uint32_t pad0;

    std::atomic<uint32_t> bits_ready;    // Lead published lead_vram_mask
    std::atomic<uint32_t> helper_ready;  // Helper loaded VRAM experts & published helper_mask
    std::atomic<uint32_t> lead_ready;    // Lead finished setup & entered serving
    std::atomic<uint32_t> quit;          // Lead shutting down cleanly
    std::atomic<uint32_t> dead;          // Helper failed / exited unexpectedly
    uint32_t pad1;

    alignas(64) std::atomic<uint64_t> job_seq;    // Incremented by Lead after writing job + input buffers
    alignas(64) std::atomic<uint64_t> done_seq;   // Written by Helper after writing output buffer
    alignas(64) std::atomic<uint64_t> graph_job_base; // Base job_seq for full-graph multi-layer dispatch
    alignas(64) std::atomic<uint64_t> pass_seq;   // Incremented by Lead once per full-pass graph launch
    uint32_t                          pass_T;
    uint32_t                          pass_n_layers;
    int32_t                           pass_layers[kNcRhJobSlots];
    alignas(64) std::atomic<uint32_t> pack_seq32; // Written by Lead GPU pack kernel (mapped zero-copy D2H)
    std::atomic<uint32_t>             gpu_timeout; // Set by Lead GPU wait kernel if Helper timed out / died

    uint64_t helper_vram_bytes;
    uint64_t helper_vram_total;
    uint64_t helper_vram_free;
    uint64_t helper_ws_bytes;
    uint64_t helper_trunk_vram_bytes;
    uint64_t helper_mtp_vram_bytes;
    uint64_t helper_trunk_slots;
    uint64_t helper_exps_held;
    uint64_t helper_pcie_exps;
    uint32_t helper_integrated;
    uint32_t pad2;
    uint32_t profile_layers;  // 0 if no validated NCEPROF1 snapshot published; else n_layer or n_layer + 1
    uint32_t profile_flags;   // kNcRhProfFlagValid / kNcRhProfFlagDisabled
    char     helper_pci[32];
    char     helper_desc[128];
};

static inline void nc_rh_cpu_relax() {
#if defined(_MSC_VER)
    std::this_thread::yield();
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

struct NcRhRegion {
    std::string name;
    bool        is_creator = false;
    bool        unlinked   = false;
    bool        pinned_gpu = false;
    uint8_t *   base       = nullptr;
    size_t      bytes      = 0;
    NcRhConfig  cfg        = {};

    NcRhHdr * hdr            = nullptr;
    NcRhJob * jobs           = nullptr;
    uint8_t * lead_vram_mask = nullptr;  // [(n_layer + 1) * n_exp]
    uint8_t * helper_mask    = nullptr;  // [(n_layer + 1) * n_exp]
    uint16_t * expert_order  = nullptr;  // [(n_layer + 1) * n_exp] hot-to-cold expert order from Lead
    uint64_t * profile_hits  = nullptr;  // [(n_layer + 1) * n_exp] validated NCEPROF1 snapshot from Lead

    float *   slot_lat[kNcRhSlots] = {};
    int32_t * slot_ids[kNcRhSlots] = {};
    float *   slot_wts[kNcRhSlots] = {};
    float *   slot_out[kNcRhSlots] = {};

    // Optional GPU-mapped device pointers (via cudaHostRegisterMapped + cudaHostGetDevicePointer)
    uint8_t *           dev_base        = nullptr;
    volatile uint32_t * dev_pack_seq32  = nullptr;
    volatile uint32_t * dev_quit        = nullptr;
    volatile uint32_t * dev_dead        = nullptr;
    volatile uint32_t * dev_gpu_timeout = nullptr;
    volatile uint64_t * dev_job_seq        = nullptr;
    volatile uint64_t * dev_done_seq       = nullptr;
    volatile uint64_t * dev_graph_job_base = nullptr;
    float *             dev_slot_lat[kNcRhSlots] = {};
    int32_t *           dev_slot_ids[kNcRhSlots] = {};
    float *             dev_slot_wts[kNcRhSlots] = {};
    float *             dev_slot_out[kNcRhSlots] = {};

    size_t off_lat[kNcRhSlots] = {};
    size_t off_ids[kNcRhSlots] = {};
    size_t off_wts[kNcRhSlots] = {};
    size_t off_out[kNcRhSlots] = {};

    static size_t align_page(size_t n) { return (n + 4095u) & ~size_t(4095u); }

    static bool compute_layout_checked(uint32_t n_layer, uint32_t n_exp, uint32_t L, uint32_t k, uint32_t max_T,
                                       size_t & o_jobs, size_t & o_lmask, size_t & o_hmask, size_t & o_ord,
                                       size_t & o_prof,
                                       size_t o_lat[kNcRhSlots], size_t o_ids[kNcRhSlots],
                                       size_t o_wts[kNcRhSlots], size_t o_out[kNcRhSlots],
                                       size_t & out_total) {
        uint64_t off = 0ull, step = 0ull;
        if (!nc_rh_align_page_checked((uint64_t) sizeof(NcRhHdr), off)) { return false; }
        o_jobs = (size_t) off;
        if (!nc_rh_align_page_checked((uint64_t) sizeof(NcRhJob) * (uint64_t) kNcRhJobSlots, step) ||
            nc_rh_add_overflow_u64(off, step, off)) { return false; }
        uint64_t mask_b = 0ull, ord_b = 0ull, prof_b = 0ull;
        if (nc_rh_mul_overflow_u64((uint64_t) n_layer + 1ull, (uint64_t) n_exp, mask_b) ||
            nc_rh_mul_overflow_u64(mask_b, (uint64_t) sizeof(uint16_t), ord_b) ||
            nc_rh_mul_overflow_u64(mask_b, (uint64_t) sizeof(uint64_t), prof_b)) { return false; }
        o_lmask = (size_t) off;
        if (!nc_rh_align_page_checked(mask_b, step) || nc_rh_add_overflow_u64(off, step, off)) { return false; }
        o_hmask = (size_t) off;
        if (!nc_rh_align_page_checked(mask_b, step) || nc_rh_add_overflow_u64(off, step, off)) { return false; }
        o_ord = (size_t) off;
        if (!nc_rh_align_page_checked(ord_b, step) || nc_rh_add_overflow_u64(off, step, off)) { return false; }
        o_prof = (size_t) off;
        if (!nc_rh_align_page_checked(prof_b, step) || nc_rh_add_overflow_u64(off, step, off)) { return false; }
        uint64_t lat_elems = 0ull, kw_elems = 0ull, lat_b = 0ull, kw_b = 0ull;
        if (nc_rh_mul_overflow_u64((uint64_t) max_T, (uint64_t) L, lat_elems) ||
            nc_rh_mul_overflow_u64(lat_elems, (uint64_t) sizeof(float), lat_b) ||
            nc_rh_mul_overflow_u64((uint64_t) max_T, (uint64_t) k, kw_elems) ||
            nc_rh_mul_overflow_u64(kw_elems, (uint64_t) sizeof(float), kw_b)) { return false; }
        uint64_t lat_p = 0ull, kw_p = 0ull;
        if (!nc_rh_align_page_checked(lat_b, lat_p) || !nc_rh_align_page_checked(kw_b, kw_p)) { return false; }
        for (uint32_t s = 0; s < kNcRhSlots; ++s) {
            o_lat[s] = (size_t) off; if (nc_rh_add_overflow_u64(off, lat_p, off)) { return false; }
            o_ids[s] = (size_t) off; if (nc_rh_add_overflow_u64(off, kw_p, off))  { return false; }
            o_wts[s] = (size_t) off; if (nc_rh_add_overflow_u64(off, kw_p, off))  { return false; }
            o_out[s] = (size_t) off; if (nc_rh_add_overflow_u64(off, lat_p, off)) { return false; }
        }
        if (off > (uint64_t) std::numeric_limits<size_t>::max()) { return false; }
        out_total = (size_t) off;
        return true;
    }

    static size_t compute_layout(uint32_t n_layer, uint32_t n_exp, uint32_t L, uint32_t k, uint32_t max_T,
                                 size_t & o_jobs, size_t & o_lmask, size_t & o_hmask, size_t & o_ord,
                                 size_t & o_prof,
                                 size_t o_lat[kNcRhSlots], size_t o_ids[kNcRhSlots],
                                 size_t o_wts[kNcRhSlots], size_t o_out[kNcRhSlots]) {
        size_t total = 0;
        if (!compute_layout_checked(n_layer, n_exp, L, k, max_T, o_jobs, o_lmask, o_hmask, o_ord, o_prof,
                                    o_lat, o_ids, o_wts, o_out, total)) {
            return 0;
        }
        return total;
    }

    static std::string normalize_shm_name(const std::string & raw) {
        if (raw.empty()) { return {}; }
        return (raw[0] == '/') ? raw : ("/" + raw);
    }

    void bind_ptrs(uint32_t n_layer, uint32_t n_exp, uint32_t L, uint32_t k, uint32_t max_T) {
        size_t o_jobs = 0, o_lmask = 0, o_hmask = 0, o_ord = 0, o_prof = 0;
        bytes = compute_layout(n_layer, n_exp, L, k, max_T, o_jobs, o_lmask, o_hmask, o_ord, o_prof,
                               off_lat, off_ids, off_wts, off_out);
        hdr            = reinterpret_cast<NcRhHdr *>(base);
        jobs           = reinterpret_cast<NcRhJob *>(base + o_jobs);
        lead_vram_mask = base + o_lmask;
        helper_mask    = base + o_hmask;
        expert_order   = reinterpret_cast<uint16_t *>(base + o_ord);
        profile_hits   = reinterpret_cast<uint64_t *>(base + o_prof);
        for (uint32_t s = 0; s < kNcRhSlots; ++s) {
            slot_lat[s] = reinterpret_cast<float *>(base + off_lat[s]);
            slot_ids[s] = reinterpret_cast<int32_t *>(base + off_ids[s]);
            slot_wts[s] = reinterpret_cast<float *>(base + off_wts[s]);
            slot_out[s] = reinterpret_cast<float *>(base + off_out[s]);
        }
    }

    void bind_dev_ptrs(uint8_t * dbase) {
        dev_base = dbase;
        if (!dbase) {
            dev_pack_seq32  = nullptr;
            dev_quit        = nullptr;
            dev_dead        = nullptr;
            dev_gpu_timeout = nullptr;
            dev_job_seq        = nullptr;
            dev_done_seq       = nullptr;
            dev_graph_job_base = nullptr;
            for (uint32_t s = 0; s < kNcRhSlots; ++s) {
                dev_slot_lat[s] = nullptr;
                dev_slot_ids[s] = nullptr;
                dev_slot_wts[s] = nullptr;
                dev_slot_out[s] = nullptr;
            }
            return;
        }
        dev_pack_seq32  = reinterpret_cast<volatile uint32_t *>(dbase + offsetof(NcRhHdr, pack_seq32));
        dev_quit        = reinterpret_cast<volatile uint32_t *>(dbase + offsetof(NcRhHdr, quit));
        dev_dead        = reinterpret_cast<volatile uint32_t *>(dbase + offsetof(NcRhHdr, dead));
        dev_gpu_timeout = reinterpret_cast<volatile uint32_t *>(dbase + offsetof(NcRhHdr, gpu_timeout));
        dev_job_seq        = reinterpret_cast<volatile uint64_t *>(dbase + offsetof(NcRhHdr, job_seq));
        dev_done_seq       = reinterpret_cast<volatile uint64_t *>(dbase + offsetof(NcRhHdr, done_seq));
        dev_graph_job_base = reinterpret_cast<volatile uint64_t *>(dbase + offsetof(NcRhHdr, graph_job_base));
        for (uint32_t s = 0; s < kNcRhSlots; ++s) {
            dev_slot_lat[s] = reinterpret_cast<float *>(dbase + off_lat[s]);
            dev_slot_ids[s] = reinterpret_cast<int32_t *>(dbase + off_ids[s]);
            dev_slot_wts[s] = reinterpret_cast<float *>(dbase + off_wts[s]);
            dev_slot_out[s] = reinterpret_cast<float *>(dbase + off_out[s]);
        }
    }

    bool open_lead(const std::string & shm_name, uint32_t n_layer, uint32_t n_exp, uint32_t L, uint32_t k,
                   uint32_t max_T, bool has_mtp, uint32_t mode, std::string & err) {
#if defined(_WIN32)
        (void) shm_name; (void) n_layer; (void) n_exp; (void) L; (void) k; (void) max_T; (void) has_mtp; (void) mode;
        err = "cross-vendor remote helper (--rhelper) is currently Linux-only";
        return false;
#else
        name = normalize_shm_name(shm_name);
        if (!nc_rh_is_valid_shm_name(name)) { err = "rhelper: invalid shared memory name"; return false; }
        NcRhConfig want_cfg{};
        want_cfg.n_layer = n_layer;
        want_cfg.n_exp   = n_exp;
        want_cfg.L       = L;
        want_cfg.k       = k;
        want_cfg.max_T   = max_T;
        want_cfg.has_mtp = has_mtp ? 1u : 0u;
        want_cfg.mode    = mode;
        if (!nc_rh_validate_config(want_cfg, err)) {
            return false;
        }
        size_t o_jobs = 0, o_lmask = 0, o_hmask = 0, o_ord = 0, o_prof = 0;
        size_t total_b = 0;
        if (!compute_layout_checked(n_layer, n_exp, L, k, max_T, o_jobs, o_lmask, o_hmask, o_ord, o_prof,
                                    off_lat, off_ids, off_wts, off_out, total_b) ||
            total_b == 0u || (uint64_t) total_b > (uint64_t) std::numeric_limits<off_t>::max()) {
            err = "rhelper: shared memory layout overflow";
            return false;
        }
        bytes = total_b;
        // Never unlink an existing SHM object unconditionally: reject colliding manual names cleanly.
        const int fd = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0) {
            const int e = errno;
            if (e == EEXIST) {
                err = "rhelper: shared memory " + name + " already exists (refusing to overwrite colliding name)";
            } else {
                err = "rhelper: shm_open(" + name + ") failed: errno " + std::to_string(e);
            }
            return false;
        }
        if (::fchmod(fd, 0600) != 0) {
            const int e = errno;
            ::close(fd);
            ::shm_unlink(name.c_str());
            err = "rhelper: fchmod(0600) failed: errno " + std::to_string(e);
            return false;
        }
        if (::ftruncate(fd, (off_t) bytes) != 0) {
            const int e = errno;
            ::close(fd);
            ::shm_unlink(name.c_str());
            err = "rhelper: ftruncate(" + std::to_string(bytes >> 20) + " MiB) failed: errno " + std::to_string(e);
            return false;
        }
        void * p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            const int e = errno;
            ::shm_unlink(name.c_str());
            err = "rhelper: mmap failed: errno " + std::to_string(e);
            return false;
        }
        base       = reinterpret_cast<uint8_t *>(p);
        is_creator = true;
        unlinked   = false;
        cfg        = want_cfg;
        std::memset(base, 0, off_lat[0]);
        bind_ptrs(n_layer, n_exp, L, k, max_T);
        hdr->version = kNcRhVersion;
        hdr->n_layer = n_layer;
        hdr->n_exp   = n_exp;
        hdr->L       = L;
        hdr->k       = k;
        hdr->max_T   = max_T;
        hdr->has_mtp = has_mtp ? 1u : 0u;
        hdr->mode    = mode;
        hdr->bits_ready.store(0u, std::memory_order_relaxed);
        hdr->helper_ready.store(0u, std::memory_order_relaxed);
        hdr->lead_ready.store(0u, std::memory_order_relaxed);
        hdr->quit.store(0u, std::memory_order_relaxed);
        hdr->dead.store(0u, std::memory_order_relaxed);
        hdr->job_seq.store(0ull, std::memory_order_relaxed);
        hdr->done_seq.store(0ull, std::memory_order_relaxed);
        hdr->graph_job_base.store(0ull, std::memory_order_relaxed);
        hdr->pass_seq.store(0ull, std::memory_order_relaxed);
        hdr->pack_seq32.store(0u, std::memory_order_relaxed);
        hdr->gpu_timeout.store(0u, std::memory_order_relaxed);
        hdr->helper_vram_total = 0ull;
        hdr->helper_vram_free = 0ull;
        hdr->helper_ws_bytes = 0ull;
        hdr->helper_trunk_vram_bytes = 0ull;
        hdr->helper_mtp_vram_bytes = 0ull;
        hdr->helper_trunk_slots = 0ull;
        hdr->helper_pcie_exps = 0ull;
        hdr->helper_integrated = 0u;
        hdr->profile_layers = 0u;
        hdr->profile_flags = 0u;
        hdr->helper_pci[0] = '\0';
        std::atomic_thread_fence(std::memory_order_release);
        hdr->magic = kNcRhMagic;
        return true;
#endif
    }

    bool open_helper(const std::string & shm_name, uint32_t exp_n_layer, uint32_t exp_n_exp,
                     uint32_t exp_L, uint32_t exp_k, int timeout_s, std::string & err) {
#if defined(_WIN32)
        (void) shm_name; (void) exp_n_layer; (void) exp_n_exp; (void) exp_L; (void) exp_k; (void) timeout_s;
        err = "cross-vendor remote helper (--rhelper-serve) is currently Linux-only";
        return false;
#else
        name = normalize_shm_name(shm_name);
        if (!nc_rh_is_valid_shm_name(name)) { err = "rhelper-serve: invalid shared memory name"; return false; }
        size_t o_jobs = 0, o_lmask = 0, o_hmask = 0, o_ord = 0, o_prof = 0;
        size_t max_allowed_sz = 0;
        size_t tmp_lat[kNcRhSlots] = {}, tmp_ids[kNcRhSlots] = {}, tmp_wts[kNcRhSlots] = {}, tmp_out[kNcRhSlots] = {};
        if (!compute_layout_checked(exp_n_layer, exp_n_exp, exp_L, exp_k, kNcRhMaxT,
                                    o_jobs, o_lmask, o_hmask, o_ord, o_prof,
                                    tmp_lat, tmp_ids, tmp_wts, tmp_out, max_allowed_sz) ||
            max_allowed_sz == 0u) {
            err = "rhelper-serve: expected model dimensions overflow layout bounds";
            return false;
        }
        const size_t hdr_page = align_page(sizeof(NcRhHdr));
        const auto t0 = std::chrono::steady_clock::now();
        int fd = -1;
        while ((fd = ::shm_open(name.c_str(), O_RDWR, 0600)) < 0) {
            if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count() >= timeout_s) {
                err = "rhelper-serve: timed out waiting for lead shared memory " + name;
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        struct stat st{};
        while (::fstat(fd, &st) != 0 || st.st_size < (off_t) hdr_page) {
            if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count() >= timeout_s) {
                ::close(fd);
                err = "rhelper-serve: timed out waiting for lead to size " + name;
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!S_ISREG(st.st_mode) || st.st_uid != ::getuid()) {
            ::close(fd);
            err = "rhelper-serve: shared memory " + name + " is not a regular file owned by current user";
            return false;
        }
        if ((st.st_mode & (S_IRWXG | S_IRWXO)) != 0) {
            ::close(fd);
            err = "rhelper-serve: shared memory " + name + " has unsafe group/other permission bits";
            return false;
        }
        if ((uint64_t) st.st_size > (uint64_t) max_allowed_sz) {
            ::close(fd);
            err = "rhelper-serve: shared memory " + name + " size exceeds maximum layout bound";
            return false;
        }
        // Map only the header page first (no MAP_POPULATE of an unvalidated file size) to read and verify dimensions.
        void * hp = ::mmap(nullptr, hdr_page, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (hp == MAP_FAILED) {
            const int e = errno;
            ::close(fd);
            err = "rhelper-serve: header mmap failed: errno " + std::to_string(e);
            return false;
        }
        const NcRhHdr * hptr = reinterpret_cast<const NcRhHdr *>(hp);
        while (*(const volatile uint32_t *) &hptr->magic != kNcRhMagic) {
            if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count() >= timeout_s) {
                ::munmap(hp, hdr_page);
                ::close(fd);
                err = "rhelper-serve: timed out waiting for lead magic";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        // Snapshot negotiated header dimensions locally before unmapping the header page.
        const uint32_t snap_ver     = hptr->version;
        NcRhConfig snap{};
        snap.n_layer = hptr->n_layer;
        snap.n_exp   = hptr->n_exp;
        snap.L       = hptr->L;
        snap.k       = hptr->k;
        snap.max_T   = hptr->max_T;
        snap.has_mtp = hptr->has_mtp;
        snap.mode    = hptr->mode;
        ::munmap(hp, hdr_page);

        std::string cfg_err;
        if (snap_ver != kNcRhVersion || snap.n_layer != exp_n_layer || snap.n_exp != exp_n_exp ||
            snap.L != exp_L || snap.k != exp_k || !nc_rh_validate_config(snap, cfg_err)) {
            ::close(fd);
            err = "rhelper-serve: model mismatch with lead process" + (cfg_err.empty() ? "" : (" (" + cfg_err + ")"));
            return false;
        }
        size_t need = 0;
        if (!compute_layout_checked(snap.n_layer, snap.n_exp, snap.L, snap.k, snap.max_T,
                                    o_jobs, o_lmask, o_hmask, o_ord, o_prof,
                                    off_lat, off_ids, off_wts, off_out, need) || need == 0u) {
            ::close(fd);
            err = "rhelper-serve: negotiated layout overflow";
            return false;
        }
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::getuid() ||
            (st.st_mode & (S_IRWXG | S_IRWXO)) != 0) {
            ::close(fd);
            err = "rhelper-serve: shared memory stat/permission re-check failed";
            return false;
        }
        if (st.st_size < 0 || (uint64_t) st.st_size != (uint64_t) need) {
            ::close(fd);
            err = "rhelper-serve: shared memory size mismatch (got " + std::to_string((long long) st.st_size) +
                  ", expected " + std::to_string(need) + ")";
            return false;
        }
        void * p = ::mmap(nullptr, need, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            err = "rhelper-serve: mmap failed: errno " + std::to_string(errno);
            return false;
        }
        base       = reinterpret_cast<uint8_t *>(p);
        bytes      = need;
        is_creator = false;
        cfg        = snap;
        bind_ptrs(snap.n_layer, snap.n_exp, snap.L, snap.k, snap.max_T);
        return true;
#endif
    }

    bool unlink_shm(std::string * err = nullptr) {
#if !defined(_WIN32)
        if (!is_creator || unlinked || name.empty()) {
            return true;
        }
        if (::shm_unlink(name.c_str()) == 0 || errno == ENOENT) {
            unlinked = true;
            return true;
        }
        if (err) {
            *err = "rhelper: shm_unlink(" + name + ") failed: errno " + std::to_string(errno);
        }
        return false;
#else
        (void) err;
        return true;
#endif
    }

    void close() {
#if !defined(_WIN32)
        if (base) {
            ::munmap(base, bytes);
            base = nullptr;
        }
        (void) unlink_shm();
#endif
        hdr = nullptr;
        jobs = nullptr;
        lead_vram_mask = nullptr;
        helper_mask = nullptr;
        expert_order = nullptr;
        profile_hits = nullptr;
        bytes = 0;
        cfg = {};
        is_creator = false;
        unlinked = false;
        pinned_gpu = false;
        bind_dev_ptrs(nullptr);
    }
};

}  // namespace nc
