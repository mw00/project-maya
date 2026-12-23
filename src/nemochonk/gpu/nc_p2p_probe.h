// Project Maya - nemochonk
//
// Bounded P2P probe state machine and safe fault-handling orchestration (#1852).
// Pure C++17 (no CUDA/HIP headers) so both production GPU backends and deterministic
// mocked fault-injection unit tests (nc_test_p2p_probe) execute the exact same logic.
//
// Key safety invariants:
//   1. Separate recoverable completed failures (data/flag mismatch, untouched sentinel,
//      all-zero readback, pathological >50 ms/64 KiB latency, pre-launch non-sticky
//      rejections with verified clean contexts, forced MAYA_NC_P2P_PROBE=fail) from
//      unsafe GPU states (bounded-wait timeout with work potentially still in flight,
//      or sticky/poisoned GPU context errors).
//   2. Zero unbounded waits (never cudaStreamSynchronize / cudaDeviceSynchronize) in
//      any probe or probe-cleanup path. Every wait uses bounded stream_query polling.
//   3. On UnsafeTimeout or UnsafePoisoned: NEVER call dev_free, vmm_release,
//      disable_peer, stream_destroy, or fall back to host-AR / host-staged on the
//      suspect context. Fail startup fast with actionable bypass guidance.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace nc::p2p_probe {

enum class Mode {
    Active     = 1,
    Disabled   = 0,
    ForceFail  = -2,
    SimTimeout = -3,
    SimPoison  = -4,
};

inline Mode parse_mode(const char * v) {
    if (!v || !*v) { return Mode::Active; }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0) {
        return Mode::Disabled;
    }
    if (std::strcmp(v, "fail") == 0) { return Mode::ForceFail; }
    if (std::strcmp(v, "sim_timeout") == 0) { return Mode::SimTimeout; }
    if (std::strcmp(v, "sim_poison") == 0) { return Mode::SimPoison; }
    return Mode::Active;
}

enum class CallStatus {
    Ok,               // Succeeded (or stream idle/complete on stream_query)
    NotReady,         // Stream still busy (returned by stream_query only)
    RecoverableError, // Known non-sticky synchronous rejection before GPU work is in flight
    PoisonedError,    // Sticky / fatal / async execution / unknown GPU error
};

struct CallResult {
    CallStatus  status = CallStatus::Ok;
    std::string detail;

    static CallResult ok() { return CallResult{CallStatus::Ok, {}}; }
    static CallResult not_ready() { return CallResult{CallStatus::NotReady, {}}; }
    static CallResult recoverable(std::string d) { return CallResult{CallStatus::RecoverableError, std::move(d)}; }
    static CallResult poisoned(std::string d) { return CallResult{CallStatus::PoisonedError, std::move(d)}; }
};

enum class Status {
    Ok,
    RecoverableFallback,
    UnsafeTimeout,
    UnsafePoisoned,
};

inline bool is_unsafe(Status s) {
    return s == Status::UnsafeTimeout || s == Status::UnsafePoisoned;
}

struct Outcome {
    Status      status = Status::Ok;
    int         src_rt = -1;
    int         dst_rt = -1;
    std::string why;
};

struct Config {
    size_t bytes            = 65536u;
    double timeout_s        = 2.0;
    double sim_timeout_s    = 0.05;
    double latency_limit_ms = 50.0;
    Mode   mode             = Mode::Active;
};

inline uint32_t probe_word(uint32_t seed, uint32_t idx) {
    return seed ^ (idx * 2654435761u + 0x9e3779b9u);
}

inline std::string classify_mismatch(const std::vector<uint32_t> & back, uint32_t sentinel_word,
                                     size_t wrong, size_t total) {
    bool all_zero = true;
    bool all_sent = true;
    for (uint32_t w : back) {
        if (w != 0u) { all_zero = false; }
        if (w != sentinel_word) { all_sent = false; }
    }
    if (all_sent) { return "destination untouched (peer writes dropped)"; }
    if (all_zero) { return "read back all zeros"; }
    return "readback mismatch (" + std::to_string(wrong) + "/" + std::to_string(total) + " words)";
}

inline std::string format_unsafe_error(const char * scope, const Outcome & r, const char * bypass_env) {
    std::string s = std::string("nemochonk: ") + scope + " failed unsafely";
    if (r.src_rt >= 0 && r.dst_rt >= 0) {
        s += " (GPU " + std::to_string(r.src_rt) + "->GPU " + std::to_string(r.dst_rt) + ")";
    } else if (r.src_rt >= 0) {
        s += " (GPU " + std::to_string(r.src_rt) + ")";
    }
    s += ": " + r.why;
    if (r.status == Status::UnsafeTimeout) {
        s += " [GPU work may still be in flight; skipping unsafe cleanup/fallback on suspect context]";
    } else {
        s += " [GPU context may be poisoned; skipping unsafe cleanup/fallback]";
    }
    s += "; restart with ";
    s += bypass_env;
    s += "=0 to bypass P2P cleanly";
    return s;
}

template <typename Ops>
inline Status wait_bounded(Ops & ops, int dev_rt, typename Ops::Stream st, double timeout_s,
                           double & elapsed_ms, std::string & why, const char * op_label) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const CallResult qr = ops.stream_query(dev_rt, st);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        elapsed_ms = sec * 1000.0;
        if (qr.status == CallStatus::Ok) { return Status::Ok; }
        if (qr.status != CallStatus::NotReady) {
            why = std::string(op_label) + " async stream error (" +
                  (qr.detail.empty() ? std::string("unknown error") : qr.detail) + ")";
            return Status::UnsafePoisoned;
        }
        if (sec >= timeout_s) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "%s timed out (>%.2fs)", op_label, timeout_s);
            why = buf;
            return Status::UnsafeTimeout;
        }
        if (sec < 0.001) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

// Simulated bounded timeout poll (used ONLY by MAYA_NC_P2P_PROBE=sim_timeout):
// Exercises the exact polling/deadline loop without launching any stuck work on real GPU hardware.
inline Status wait_simulated_timeout(double sim_timeout_s, std::string & why, const char * op_label) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (sec >= sim_timeout_s) {
            why = std::string(op_label) + " simulated timeout (MAYA_NC_P2P_PROBE=sim_timeout)";
            return Status::UnsafeTimeout;
        }
        if (sec < 0.001) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

// Non-blocking verification that streams are idle and unpoisoned before treating a synchronous
// RecoverableError as RecoverableFallback. Never performs an unbounded wait.
template <typename Ops>
inline Status verify_streams_clean(Ops & ops,
                                   const std::vector<std::pair<int, typename Ops::Stream>> & streams,
                                   std::string & why) {
    for (const auto & ds : streams) {
        const CallResult qr = ops.stream_query(ds.first, ds.second);
        if (qr.status == CallStatus::Ok) { continue; }
        if (qr.status == CallStatus::NotReady) {
            why += " (stream still busy on GPU " + std::to_string(ds.first) + ")";
            return Status::UnsafeTimeout;
        }
        why += " (context poisoned on GPU " + std::to_string(ds.first) +
               (qr.detail.empty() ? std::string(")") : (": " + qr.detail + ")"));
        return Status::UnsafePoisoned;
    }
    return Status::RecoverableFallback;
}

// Classify a synchronous API failure on a stream. If `drain_stream_first` is true (a prior async
// op was already queued on `busy_dev`/`busy_st`), drain it with a bounded wait first so we never
// free buffers that the prior valid op is still using.
template <typename Ops>
inline Status classify_sync_failure(Ops & ops, const CallResult & r, const char * step_label,
                                    const std::vector<std::pair<int, typename Ops::Stream>> & streams_to_check,
                                    bool drain_stream_first, int busy_dev, typename Ops::Stream busy_st,
                                    double timeout_s, std::string & why) {
    why = std::string(step_label) + " error (" +
          (r.detail.empty() ? std::string("unknown error") : r.detail) + ")";
    if (r.status == CallStatus::PoisonedError) {
        return Status::UnsafePoisoned;
    }
    if (r.status == CallStatus::NotReady) {
        return Status::UnsafeTimeout;
    }
    if (drain_stream_first) {
        double drain_ms = 0.0;
        std::string drain_why;
        const Status ds = wait_bounded(ops, busy_dev, busy_st, timeout_s, drain_ms, drain_why, step_label);
        if (ds != Status::Ok) {
            why += "; drain failed: " + drain_why;
            return ds;
        }
    }
    return verify_streams_clean(ops, streams_to_check, why);
}

// Verify direct SM peer writes from src_rt -> dst_rt into dst_data (16-byte aligned) + dst_flag.
// Non-spinning; zero unbounded waits; separates recoverable completed mismatches from unsafe timeout/poison.
template <typename Ops>
inline Outcome probe_peer_sm_write(Ops & ops,
                                   int src_rt, typename Ops::Stream src_st,
                                   int dst_rt, typename Ops::Stream dst_st,
                                   void * dst_data, uint32_t * dst_flag, size_t n_bytes,
                                   uint32_t pair_tag, bool use_wt_flag, const Config & cfg) {
    Outcome out;
    out.src_rt = src_rt;
    out.dst_rt = dst_rt;
    const size_t bytes = (n_bytes & ~size_t(15u));
    const size_t n_words = bytes / sizeof(uint32_t);
    const int n_vec4 = (int) (bytes / 16u);
    if (n_vec4 <= 0 || !dst_data || !dst_flag) {
        out.status = Status::RecoverableFallback;
        out.why = "invalid probe buffer";
        return out;
    }

    const std::vector<std::pair<int, typename Ops::Stream>> both_streams = {{src_rt, src_st}, {dst_rt, dst_st}};
    // Heap-owned host DMA scratch: freed on clean completion/recoverable fallback, intentionally
    // retained (released) on UnsafeTimeout/UnsafePoisoned so an in-flight D2H DMA can never write
    // into freed heap or popped stack frames during exception unwinding.
    struct HostScratch {
        std::vector<uint32_t> back;
        uint32_t              h_flag = 0u;
    };
    auto hs = std::make_unique<HostScratch>();
    hs->back.assign(n_words, 0u);
    auto finish = [&](Status s) -> Outcome {
        out.status = s;
        if (is_unsafe(s)) { (void) hs.release(); }
        return out;
    };
    double pass_ms[3] = {0.0, 0.0, 0.0};

    // Pass 0 warms up lazy module loading; passes 1-2 verify repeatability & catch pathological stalls.
    for (int pass = 0; pass < 3; ++pass) {
        const uint8_t sent_b = (pass & 1) ? 0x5Au : 0xA5u;
        const uint32_t sent_w = (pass & 1) ? 0x5A5A5A5Au : 0xA5A5A5A5u;
        const uint32_t seed = 0x13579BDFu ^ (pair_tag * 0x01010101u) ^ ((uint32_t) pass * 0x2468ACE1u);
        const uint32_t fval = 0x50325000u | ((pair_tag & 0xFFu) << 4) | (uint32_t) (pass + 1);

        // 1. Initialize destination sentinel + flag=0 and wait bounded.
        CallResult r = ops.memset_async(dst_rt, dst_st, dst_data, sent_b, bytes);
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "destination data init", both_streams,
                                                false, dst_rt, dst_st, cfg.timeout_s, out.why));
        }
        r = ops.memset_async(dst_rt, dst_st, dst_flag, 0u, sizeof(uint32_t));
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "destination flag init", both_streams,
                                                true, dst_rt, dst_st, cfg.timeout_s, out.why));
        }
        double init_ms = 0.0;
        Status ws = wait_bounded(ops, dst_rt, dst_st, cfg.timeout_s, init_ms, out.why, "destination init");
        if (ws != Status::Ok) { return finish(ws); }

        // 2. Peer SM write (or safe simulated unsafe fault if requested).
        if (cfg.mode == Mode::SimTimeout) {
            return finish(wait_simulated_timeout(cfg.sim_timeout_s, out.why, "peer write kernel"));
        }
        if (cfg.mode == Mode::SimPoison) {
            out.why = "peer write kernel simulated sticky error (MAYA_NC_P2P_PROBE=sim_poison)";
            return finish(Status::UnsafePoisoned);
        }
        r = ops.launch_write(src_rt, src_st, dst_data, dst_flag, seed, n_vec4, fval, use_wt_flag);
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "peer write kernel launch", both_streams,
                                                false, src_rt, src_st, cfg.timeout_s, out.why));
        }
        ws = wait_bounded(ops, src_rt, src_st, cfg.timeout_s, pass_ms[pass], out.why, "peer write kernel");
        if (ws != Status::Ok) { return finish(ws); }

        // 3. Read back data + flag from destination and wait bounded.
        hs->h_flag = 0u;
        r = ops.memcpy_d2h_async(dst_rt, dst_st, hs->back.data(), dst_data, bytes);
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "peer write D2H data readback", both_streams,
                                                false, dst_rt, dst_st, cfg.timeout_s, out.why));
        }
        r = ops.memcpy_d2h_async(dst_rt, dst_st, &hs->h_flag, dst_flag, sizeof(uint32_t));
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "peer write D2H flag readback", both_streams,
                                                true, dst_rt, dst_st, cfg.timeout_s, out.why));
        }
        double rb_ms = 0.0;
        ws = wait_bounded(ops, dst_rt, dst_st, cfg.timeout_s, rb_ms, out.why, "peer write readback");
        if (ws != Status::Ok) { return finish(ws); }

        // 4. All GPU work completed cleanly — any mismatch from here is safely RecoverableFallback.
        if (cfg.mode == Mode::ForceFail) {
            out.why = "forced by MAYA_NC_P2P_PROBE=fail";
            return finish(Status::RecoverableFallback);
        }
        if (hs->h_flag != fval) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "peer flag store did not arrive (got 0x%08x, expected 0x%08x)",
                          hs->h_flag, fval);
            out.why = buf;
            return finish(Status::RecoverableFallback);
        }
        size_t wrong = 0u;
        for (size_t k = 0; k < n_words; ++k) {
            if (hs->back[k] != probe_word(seed, (uint32_t) k)) { ++wrong; }
        }
        if (wrong != 0u) {
            out.why = classify_mismatch(hs->back, sent_w, wrong, n_words);
            return finish(Status::RecoverableFallback);
        }
    }
    if (pass_ms[1] > cfg.latency_limit_ms && pass_ms[2] > cfg.latency_limit_ms) {
        out.why = "pathological peer write latency (" + std::to_string((int) pass_ms[1]) + " ms / " +
                  std::to_string((int) pass_ms[2]) + " ms for " + std::to_string(bytes >> 10) + " KiB)";
        return finish(Status::RecoverableFallback);
    }
    return finish(Status::Ok);
}

// Verify direct SM peer reads by reader_rt <- owner_rt (used by non-push tp_ar_rs_kernel).
// 3 passes (pass 0 warmup, passes 1-2 repeatability & latency), zero unbounded waits.
template <typename Ops>
inline Outcome probe_peer_sm_read(Ops & ops,
                                  int reader_rt, typename Ops::Stream reader_st,
                                  int owner_rt, typename Ops::Stream owner_st,
                                  void * owner_data, uint32_t * owner_flag,
                                  void * local_data, uint32_t * local_flag,
                                  size_t n_bytes, uint32_t pair_tag, const Config & cfg) {
    Outcome out;
    out.src_rt = reader_rt;
    out.dst_rt = owner_rt;
    const size_t bytes = (n_bytes & ~size_t(15u));
    const size_t n_words = bytes / sizeof(uint32_t);
    if (n_words == 0u || !owner_data || !owner_flag || !local_data || !local_flag) {
        out.status = Status::RecoverableFallback;
        out.why = "invalid read probe buffer";
        return out;
    }

    const std::vector<std::pair<int, typename Ops::Stream>> both_streams = {{reader_rt, reader_st}, {owner_rt, owner_st}};
    struct HostScratch {
        std::vector<uint32_t> pat;
        std::vector<uint32_t> back;
        uint32_t              h_fval = 0u;
        uint32_t              h_flag = 0u;
    };
    auto hs = std::make_unique<HostScratch>();
    hs->pat.assign(n_words, 0u);
    hs->back.assign(n_words, 0u);
    auto finish = [&](Status s) -> Outcome {
        out.status = s;
        if (is_unsafe(s)) { (void) hs.release(); }
        return out;
    };
    double pass_ms[3] = {0.0, 0.0, 0.0};

    for (int pass = 0; pass < 3; ++pass) {
        const uint8_t sent_b = (pass & 1) ? 0x5Au : 0xA5u;
        const uint32_t sent_w = (pass & 1) ? 0x5A5A5A5Au : 0xA5A5A5A5u;
        const uint32_t seed = 0x24681357u ^ (pair_tag * 0x01010101u) ^ ((uint32_t) pass * 0x3579BDF1u);
        const uint32_t fval = 0x52440000u | ((pair_tag & 0xFFFu) << 4) | (uint32_t) (pass + 1);
        hs->h_fval = fval;
        for (size_t k = 0; k < n_words; ++k) { hs->pat[k] = probe_word(seed, (uint32_t) k); }

        // 1. Populate owner buffer + flag and wait bounded.
        CallResult r = ops.memcpy_h2d_async(owner_rt, owner_st, owner_data, hs->pat.data(), bytes);
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "owner H2D data init", both_streams,
                                                false, owner_rt, owner_st, cfg.timeout_s, out.why));
        }
        r = ops.memcpy_h2d_async(owner_rt, owner_st, owner_flag, &hs->h_fval, sizeof(uint32_t));
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "owner H2D flag init", both_streams,
                                                true, owner_rt, owner_st, cfg.timeout_s, out.why));
        }
        double init_ms = 0.0;
        Status ws = wait_bounded(ops, owner_rt, owner_st, cfg.timeout_s, init_ms, out.why, "owner init");
        if (ws != Status::Ok) { return finish(ws); }

        // 2. Initialize reader sentinel + flag=0 and wait bounded.
        r = ops.memset_async(reader_rt, reader_st, local_data, sent_b, bytes);
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "reader sentinel init", both_streams,
                                                false, reader_rt, reader_st, cfg.timeout_s, out.why));
        }
        r = ops.memset_async(reader_rt, reader_st, local_flag, 0u, sizeof(uint32_t));
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "reader flag init", both_streams,
                                                true, reader_rt, reader_st, cfg.timeout_s, out.why));
        }
        ws = wait_bounded(ops, reader_rt, reader_st, cfg.timeout_s, init_ms, out.why, "reader init");
        if (ws != Status::Ok) { return finish(ws); }

        // 3. Peer SM read (or safe simulated unsafe fault if requested).
        if (cfg.mode == Mode::SimTimeout) {
            return finish(wait_simulated_timeout(cfg.sim_timeout_s, out.why, "peer read kernel"));
        }
        if (cfg.mode == Mode::SimPoison) {
            out.why = "peer read kernel simulated sticky error (MAYA_NC_P2P_PROBE=sim_poison)";
            return finish(Status::UnsafePoisoned);
        }
        r = ops.launch_read(reader_rt, reader_st, owner_data, owner_flag, local_data, local_flag, (int) n_words);
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "peer read kernel launch", both_streams,
                                                false, reader_rt, reader_st, cfg.timeout_s, out.why));
        }
        ws = wait_bounded(ops, reader_rt, reader_st, cfg.timeout_s, pass_ms[pass], out.why, "peer read kernel");
        if (ws != Status::Ok) { return finish(ws); }

        // 4. Read back local buffer + flag from reader and wait bounded.
        hs->h_flag = 0u;
        r = ops.memcpy_d2h_async(reader_rt, reader_st, hs->back.data(), local_data, bytes);
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "peer read D2H data readback", both_streams,
                                                false, reader_rt, reader_st, cfg.timeout_s, out.why));
        }
        r = ops.memcpy_d2h_async(reader_rt, reader_st, &hs->h_flag, local_flag, sizeof(uint32_t));
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "peer read D2H flag readback", both_streams,
                                                true, reader_rt, reader_st, cfg.timeout_s, out.why));
        }
        double rb_ms = 0.0;
        ws = wait_bounded(ops, reader_rt, reader_st, cfg.timeout_s, rb_ms, out.why, "peer read readback");
        if (ws != Status::Ok) { return finish(ws); }

        // 5. All GPU work completed cleanly — mismatches are RecoverableFallback.
        if (cfg.mode == Mode::ForceFail) {
            out.why = "forced by MAYA_NC_P2P_PROBE=fail";
            return finish(Status::RecoverableFallback);
        }
        if (hs->h_flag != fval) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "peer flag read mismatch (got 0x%08x, expected 0x%08x)",
                          hs->h_flag, fval);
            out.why = buf;
            return finish(Status::RecoverableFallback);
        }
        size_t wrong = 0u;
        for (size_t k = 0; k < n_words; ++k) {
            if (hs->back[k] != hs->pat[k]) { ++wrong; }
        }
        if (wrong != 0u) {
            out.why = "peer read: " + classify_mismatch(hs->back, sent_w, wrong, n_words);
            return finish(Status::RecoverableFallback);
        }
    }
    if (pass_ms[1] > cfg.latency_limit_ms && pass_ms[2] > cfg.latency_limit_ms) {
        out.why = "pathological peer read latency (" + std::to_string((int) pass_ms[1]) + " ms / " +
                  std::to_string((int) pass_ms[2]) + " ms for " + std::to_string(bytes >> 10) + " KiB)";
        return finish(Status::RecoverableFallback);
    }
    return finish(Status::Ok);
}

// Verify cudaMemcpyPeerAsync integrity and catch pathological stalls; zero unbounded waits.
template <typename Ops>
inline Outcome probe_peer_memcpy(Ops & ops,
                                 int src_rt, typename Ops::Stream src_st, void * src_buf,
                                 int dst_rt, typename Ops::Stream dst_st, void * dst_buf,
                                 size_t n_bytes, uint32_t pair_tag, const Config & cfg) {
    Outcome out;
    out.src_rt = src_rt;
    out.dst_rt = dst_rt;
    const size_t bytes = (n_bytes & ~size_t(3u));
    const size_t n_words = bytes / sizeof(uint32_t);
    if (n_words == 0u || !src_buf || !dst_buf) {
        out.status = Status::RecoverableFallback;
        out.why = "invalid memcpy probe buffer";
        return out;
    }

    const std::vector<std::pair<int, typename Ops::Stream>> both_streams = {{src_rt, src_st}, {dst_rt, dst_st}};
    struct HostScratch {
        std::vector<uint32_t> pat;
        std::vector<uint32_t> back;
    };
    auto hs = std::make_unique<HostScratch>();
    hs->pat.assign(n_words, 0u);
    hs->back.assign(n_words, 0u);
    auto finish = [&](Status s) -> Outcome {
        out.status = s;
        if (is_unsafe(s)) { (void) hs.release(); }
        return out;
    };
    double pass_ms[3] = {0.0, 0.0, 0.0};

    for (int pass = 0; pass < 3; ++pass) {
        const uint8_t sent_b = (pass & 1) ? 0x5Au : 0xA5u;
        const uint32_t sent_w = (pass & 1) ? 0x5A5A5A5Au : 0xA5A5A5A5u;
        const uint32_t seed = 0xA1B2C3D4u ^ (pair_tag * 0x01010101u) ^ ((uint32_t) pass * 0x11223344u);
        for (size_t k = 0; k < n_words; ++k) { hs->pat[k] = probe_word(seed, (uint32_t) k); }

        // 1. Source H2D init + bounded wait.
        CallResult r = ops.memcpy_h2d_async(src_rt, src_st, src_buf, hs->pat.data(), bytes);
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "source H2D init", both_streams,
                                                false, src_rt, src_st, cfg.timeout_s, out.why));
        }
        double init_ms = 0.0;
        Status ws = wait_bounded(ops, src_rt, src_st, cfg.timeout_s, init_ms, out.why, "source H2D init");
        if (ws != Status::Ok) { return finish(ws); }

        // 2. Destination sentinel init + bounded wait.
        r = ops.memset_async(dst_rt, dst_st, dst_buf, sent_b, bytes);
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "destination sentinel init", both_streams,
                                                false, dst_rt, dst_st, cfg.timeout_s, out.why));
        }
        ws = wait_bounded(ops, dst_rt, dst_st, cfg.timeout_s, init_ms, out.why, "destination init");
        if (ws != Status::Ok) { return finish(ws); }

        // 3. Peer memcpy (or safe simulated unsafe fault if requested).
        if (cfg.mode == Mode::SimTimeout) {
            return finish(wait_simulated_timeout(cfg.sim_timeout_s, out.why, "cudaMemcpyPeerAsync"));
        }
        if (cfg.mode == Mode::SimPoison) {
            out.why = "cudaMemcpyPeerAsync simulated sticky error (MAYA_NC_P2P_PROBE=sim_poison)";
            return finish(Status::UnsafePoisoned);
        }
        r = ops.memcpy_peer_async(dst_rt, dst_buf, src_rt, src_buf, bytes, src_st);
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "cudaMemcpyPeerAsync", both_streams,
                                                false, src_rt, src_st, cfg.timeout_s, out.why));
        }
        ws = wait_bounded(ops, src_rt, src_st, cfg.timeout_s, pass_ms[pass], out.why, "cudaMemcpyPeerAsync");
        if (ws != Status::Ok) { return finish(ws); }

        // 4. Destination D2H readback + bounded wait.
        r = ops.memcpy_d2h_async(dst_rt, dst_st, hs->back.data(), dst_buf, bytes);
        if (r.status != CallStatus::Ok) {
            return finish(classify_sync_failure(ops, r, "peer memcpy D2H readback", both_streams,
                                                false, dst_rt, dst_st, cfg.timeout_s, out.why));
        }
        double rb_ms = 0.0;
        ws = wait_bounded(ops, dst_rt, dst_st, cfg.timeout_s, rb_ms, out.why, "peer memcpy readback");
        if (ws != Status::Ok) { return finish(ws); }

        // 5. Completed cleanly — mismatches are RecoverableFallback.
        if (cfg.mode == Mode::ForceFail) {
            out.why = "forced by MAYA_NC_P2P_PROBE=fail";
            return finish(Status::RecoverableFallback);
        }
        size_t wrong = 0u;
        for (size_t k = 0; k < n_words; ++k) {
            if (hs->back[k] != hs->pat[k]) { ++wrong; }
        }
        if (wrong != 0u) {
            out.why = classify_mismatch(hs->back, sent_w, wrong, n_words);
            return finish(Status::RecoverableFallback);
        }
    }
    if (pass_ms[1] > cfg.latency_limit_ms && pass_ms[2] > cfg.latency_limit_ms) {
        out.why = "pathological peer copy latency (" + std::to_string((int) pass_ms[1]) + " ms / " +
                  std::to_string((int) pass_ms[2]) + " ms for " + std::to_string(bytes >> 10) + " KiB)";
        return finish(Status::RecoverableFallback);
    }
    return finish(Status::Ok);
}

// End-to-end pipeline P2P probe orchestrator.
// Owns dedicated probe streams, scratch allocations, and safe-only cleanup/peer-disable.
template <typename Ops>
inline Outcome run_pipeline_probe(Ops & ops,
                                  const std::vector<int> & dev_rts,
                                  const std::vector<std::pair<int, int>> & hops,
                                  const std::vector<std::pair<int, int>> & newly_enabled,
                                  const Config & cfg) {
    using Stream = typename Ops::Stream;
    const size_t n_dev = dev_rts.size();
    std::vector<bool> needed(n_dev, false);
    for (const auto & h : hops) {
        if (h.first >= 0 && (size_t) h.first < n_dev) { needed[(size_t) h.first] = true; }
        if (h.second >= 0 && (size_t) h.second < n_dev) { needed[(size_t) h.second] = true; }
    }

    std::vector<Stream> pstreams(n_dev, Stream{});
    std::vector<bool>   has_stream(n_dev, false);
    std::vector<void *> pbuf(n_dev, nullptr);

    auto active_streams = [&]() {
        std::vector<std::pair<int, Stream>> v;
        for (size_t di = 0; di < n_dev; ++di) {
            if (has_stream[di]) { v.emplace_back(dev_rts[di], pstreams[di]); }
        }
        return v;
    };
    auto safe_cleanup = [&](bool disable_peers) {
        for (size_t di = 0; di < n_dev; ++di) {
            if (pbuf[di] != nullptr) {
                ops.dev_free(dev_rts[di], pbuf[di]);
                pbuf[di] = nullptr;
            }
        }
        for (size_t di = 0; di < n_dev; ++di) {
            if (has_stream[di]) {
                ops.stream_destroy(dev_rts[di], pstreams[di]);
                has_stream[di] = false;
            }
        }
        if (disable_peers) {
            for (const auto & p : newly_enabled) {
                ops.disable_peer(p.first, p.second);
            }
        }
    };

    for (size_t di = 0; di < n_dev; ++di) {
        if (!needed[di]) { continue; }
        CallResult r = ops.stream_create(dev_rts[di], pstreams[di]);
        if (r.status != CallStatus::Ok) {
            Outcome out;
            out.src_rt = dev_rts[di];
            out.status = classify_sync_failure(ops, r, "probe stream create", active_streams(),
                                               false, dev_rts[di], Stream{}, cfg.timeout_s, out.why);
            if (!is_unsafe(out.status)) { safe_cleanup(/*disable_peers=*/true); }
            return out;
        }
        has_stream[di] = true;
    }

    for (size_t di = 0; di < n_dev; ++di) {
        if (!needed[di]) { continue; }
        CallResult r = ops.dev_malloc(dev_rts[di], pbuf[di], cfg.bytes);
        if (r.status != CallStatus::Ok) {
            Outcome out;
            out.src_rt = dev_rts[di];
            out.status = classify_sync_failure(ops, r, "pipeline probe buffer alloc", active_streams(),
                                               false, dev_rts[di], pstreams[di], cfg.timeout_s, out.why);
            if (!is_unsafe(out.status)) { safe_cleanup(/*disable_peers=*/true); }
            return out;
        }
    }

    for (const auto & h : hops) {
        const size_t s_di = (size_t) h.first;
        const size_t d_di = (size_t) h.second;
        const uint32_t tag = (uint32_t) ((h.first * 16 + h.second) & 0xFF);
        Outcome r = probe_peer_memcpy(ops,
                                      dev_rts[s_di], pstreams[s_di], pbuf[s_di],
                                      dev_rts[d_di], pstreams[d_di], pbuf[d_di],
                                      cfg.bytes, tag, cfg);
        if (r.status != Status::Ok) {
            if (!is_unsafe(r.status)) { safe_cleanup(/*disable_peers=*/true); }
            return r;
        }
    }

    safe_cleanup(/*disable_peers=*/false);
    return Outcome{Status::Ok, -1, -1, {}};
}

// End-to-end TP classic P2P probe orchestrator (push mesh or non-push star).
template <typename Ops>
inline Outcome run_tp_classic_probe(Ops & ops,
                                    const std::vector<int> & dev_rts,
                                    bool mesh_push,
                                    const std::vector<std::pair<int, int>> & newly_enabled,
                                    const Config & cfg) {
    using Stream = typename Ops::Stream;
    const size_t tp_n = dev_rts.size();
    const size_t data_bytes = (cfg.bytes & ~size_t(15u));
    const size_t alloc_bytes = data_bytes + 256u;

    std::vector<Stream>    pstreams(tp_n, Stream{});
    std::vector<bool>      has_stream(tp_n, false);
    std::vector<uint8_t *> pbuf(tp_n, nullptr);

    auto active_streams = [&]() {
        std::vector<std::pair<int, Stream>> v;
        for (size_t di = 0; di < tp_n; ++di) {
            if (has_stream[di]) { v.emplace_back(dev_rts[di], pstreams[di]); }
        }
        return v;
    };
    auto safe_cleanup = [&](bool disable_peers) {
        for (size_t di = 0; di < tp_n; ++di) {
            if (pbuf[di] != nullptr) {
                ops.dev_free(dev_rts[di], pbuf[di]);
                pbuf[di] = nullptr;
            }
        }
        for (size_t di = 0; di < tp_n; ++di) {
            if (has_stream[di]) {
                ops.stream_destroy(dev_rts[di], pstreams[di]);
                has_stream[di] = false;
            }
        }
        if (disable_peers) {
            for (const auto & p : newly_enabled) {
                ops.disable_peer(p.first, p.second);
            }
        }
    };

    for (size_t di = 0; di < tp_n; ++di) {
        CallResult r = ops.stream_create(dev_rts[di], pstreams[di]);
        if (r.status != CallStatus::Ok) {
            Outcome out;
            out.src_rt = dev_rts[di];
            out.status = classify_sync_failure(ops, r, "TP probe stream create", active_streams(),
                                               false, dev_rts[di], Stream{}, cfg.timeout_s, out.why);
            if (!is_unsafe(out.status)) { safe_cleanup(/*disable_peers=*/true); }
            return out;
        }
        has_stream[di] = true;
    }

    for (size_t di = 0; di < tp_n; ++di) {
        void * raw = nullptr;
        CallResult r = ops.dev_malloc(dev_rts[di], raw, alloc_bytes);
        if (r.status != CallStatus::Ok) {
            Outcome out;
            out.src_rt = dev_rts[di];
            out.status = classify_sync_failure(ops, r, "TP probe buffer alloc", active_streams(),
                                               false, dev_rts[di], pstreams[di], cfg.timeout_s, out.why);
            if (!is_unsafe(out.status)) { safe_cleanup(/*disable_peers=*/true); }
            return out;
        }
        pbuf[di] = reinterpret_cast<uint8_t *>(raw);
    }

    if (mesh_push) {
        for (size_t i = 0; i < tp_n; ++i) {
            for (size_t j = 0; j < tp_n; ++j) {
                if (i == j) { continue; }
                const uint32_t tag = (uint32_t) ((i * 16u + j) & 0xFFu);
                uint32_t * flag_j = reinterpret_cast<uint32_t *>(pbuf[j] + data_bytes);
                Outcome r = probe_peer_sm_write(ops,
                                                dev_rts[i], pstreams[i],
                                                dev_rts[j], pstreams[j],
                                                pbuf[j], flag_j, data_bytes,
                                                tag, /*use_wt_flag=*/true, cfg);
                if (r.status != Status::Ok) {
                    if (!is_unsafe(r.status)) { safe_cleanup(/*disable_peers=*/true); }
                    return r;
                }
            }
        }
    } else {
        uint32_t * flag_0 = reinterpret_cast<uint32_t *>(pbuf[0] + data_bytes);
        for (size_t i = 1; i < tp_n; ++i) {
            const uint32_t tag = (uint32_t) ((i * 16u) & 0xFFu);
            Outcome wr = probe_peer_sm_write(ops,
                                             dev_rts[i], pstreams[i],
                                             dev_rts[0], pstreams[0],
                                             pbuf[0], flag_0, data_bytes,
                                             tag, /*use_wt_flag=*/false, cfg);
            if (wr.status != Status::Ok) {
                if (!is_unsafe(wr.status)) { safe_cleanup(/*disable_peers=*/true); }
                return wr;
            }
            uint32_t * flag_i = reinterpret_cast<uint32_t *>(pbuf[i] + data_bytes);
            Outcome rd = probe_peer_sm_read(ops,
                                            dev_rts[i], pstreams[i],
                                            dev_rts[0], pstreams[0],
                                            pbuf[0], flag_0, pbuf[i], flag_i,
                                            data_bytes, tag, cfg);
            if (rd.status != Status::Ok) {
                if (!is_unsafe(rd.status)) { safe_cleanup(/*disable_peers=*/true); }
                return rd;
            }
        }
    }

    safe_cleanup(/*disable_peers=*/false);
    return Outcome{Status::Ok, -1, -1, {}};
}

// End-to-end TP VMM P2P probe orchestrator.
// Probes the staged VMM buffers directly, re-zeroes touched slices with bounded waits on Ok,
// releases VMM + read scratch ONLY on RecoverableFallback, and skips ALL frees/unmaps/destroys on Unsafe*.
template <typename Ops, typename ReleaseVmmFn>
inline Outcome run_tp_vmm_probe(Ops & ops,
                                const std::vector<int> & dev_rts,
                                bool mesh_push,
                                const std::vector<void *> & vmm_data,
                                const std::vector<uint32_t *> & vmm_flags,
                                size_t probe_bytes,
                                const Config & cfg,
                                ReleaseVmmFn && release_vmm_all) {
    using Stream = typename Ops::Stream;
    const size_t tp_n = dev_rts.size();
    const size_t pb = (probe_bytes & ~size_t(15u));

    std::vector<Stream>    pstreams(tp_n, Stream{});
    std::vector<bool>      has_stream(tp_n, false);
    std::vector<uint8_t *> tmp_buf(tp_n, nullptr);

    auto active_streams = [&]() {
        std::vector<std::pair<int, Stream>> v;
        for (size_t di = 0; di < tp_n; ++di) {
            if (has_stream[di]) { v.emplace_back(dev_rts[di], pstreams[di]); }
        }
        return v;
    };
    auto safe_cleanup = [&](bool release_vmm) {
        for (size_t di = 0; di < tp_n; ++di) {
            if (tmp_buf[di] != nullptr) {
                ops.dev_free(dev_rts[di], tmp_buf[di]);
                tmp_buf[di] = nullptr;
            }
        }
        for (size_t di = 0; di < tp_n; ++di) {
            if (has_stream[di]) {
                ops.stream_destroy(dev_rts[di], pstreams[di]);
                has_stream[di] = false;
            }
        }
        if (release_vmm) {
            release_vmm_all();
        }
    };

    if (pb < 16u || (mesh_push && (vmm_data.size() < tp_n || vmm_flags.size() < tp_n)) ||
        (!mesh_push && (vmm_data.empty() || vmm_flags.empty()))) {
        safe_cleanup(/*release_vmm=*/true);
        return Outcome{Status::RecoverableFallback, -1, -1, "invalid VMM probe buffer"};
    }

    for (size_t di = 0; di < tp_n; ++di) {
        CallResult r = ops.stream_create(dev_rts[di], pstreams[di]);
        if (r.status != CallStatus::Ok) {
            Outcome out;
            out.src_rt = dev_rts[di];
            out.status = classify_sync_failure(ops, r, "VMM probe stream create", active_streams(),
                                               false, dev_rts[di], Stream{}, cfg.timeout_s, out.why);
            if (!is_unsafe(out.status)) { safe_cleanup(/*release_vmm=*/true); }
            return out;
        }
        has_stream[di] = true;
    }

    if (!mesh_push) {
        for (size_t i = 1; i < tp_n; ++i) {
            void * raw = nullptr;
            CallResult r = ops.dev_malloc(dev_rts[i], raw, pb + 256u);
            if (r.status != CallStatus::Ok) {
                Outcome out;
                out.src_rt = dev_rts[i];
                out.status = classify_sync_failure(ops, r, "VMM peer read scratch alloc", active_streams(),
                                                   false, dev_rts[i], pstreams[i], cfg.timeout_s, out.why);
                if (!is_unsafe(out.status)) { safe_cleanup(/*release_vmm=*/true); }
                return out;
            }
            tmp_buf[i] = reinterpret_cast<uint8_t *>(raw);
        }
    }

    if (mesh_push) {
        for (size_t i = 0; i < tp_n; ++i) {
            for (size_t j = 0; j < tp_n; ++j) {
                if (i == j) { continue; }
                const uint32_t tag = (uint32_t) ((i * 16u + j) & 0xFFu);
                Outcome r = probe_peer_sm_write(ops,
                                                dev_rts[i], pstreams[i],
                                                dev_rts[j], pstreams[j],
                                                vmm_data[j], vmm_flags[j], pb,
                                                tag, /*use_wt_flag=*/true, cfg);
                if (r.status != Status::Ok) {
                    if (!is_unsafe(r.status)) { safe_cleanup(/*release_vmm=*/true); }
                    return r;
                }
            }
        }
        // Re-zero probed VMM slices with bounded waits (no unbounded sync).
        for (size_t di = 0; di < tp_n; ++di) {
            CallResult r = ops.memset_async(dev_rts[di], pstreams[di], vmm_data[di], 0u, pb);
            if (r.status != CallStatus::Ok) {
                Outcome out;
                out.src_rt = dev_rts[di];
                out.status = classify_sync_failure(ops, r, "VMM post-probe data zero", active_streams(),
                                                   false, dev_rts[di], pstreams[di], cfg.timeout_s, out.why);
                if (!is_unsafe(out.status)) { safe_cleanup(/*release_vmm=*/true); }
                return out;
            }
            r = ops.memset_async(dev_rts[di], pstreams[di], vmm_flags[di], 0u, sizeof(uint32_t));
            if (r.status != CallStatus::Ok) {
                Outcome out;
                out.src_rt = dev_rts[di];
                out.status = classify_sync_failure(ops, r, "VMM post-probe flag zero", active_streams(),
                                                   true, dev_rts[di], pstreams[di], cfg.timeout_s, out.why);
                if (!is_unsafe(out.status)) { safe_cleanup(/*release_vmm=*/true); }
                return out;
            }
            double z_ms = 0.0;
            std::string z_why;
            Status ws = wait_bounded(ops, dev_rts[di], pstreams[di], cfg.timeout_s, z_ms, z_why, "VMM post-probe zero");
            if (ws != Status::Ok) {
                return Outcome{ws, dev_rts[di], -1, z_why};
            }
        }
    } else {
        for (size_t i = 1; i < tp_n; ++i) {
            const uint32_t tag = (uint32_t) ((i * 16u) & 0xFFu);
            Outcome wr = probe_peer_sm_write(ops,
                                             dev_rts[i], pstreams[i],
                                             dev_rts[0], pstreams[0],
                                             vmm_data[0], vmm_flags[0], pb,
                                             tag, /*use_wt_flag=*/false, cfg);
            if (wr.status != Status::Ok) {
                if (!is_unsafe(wr.status)) { safe_cleanup(/*release_vmm=*/true); }
                return wr;
            }
            uint32_t * tmp_flag_i = reinterpret_cast<uint32_t *>(tmp_buf[i] + pb);
            Outcome rd = probe_peer_sm_read(ops,
                                            dev_rts[i], pstreams[i],
                                            dev_rts[0], pstreams[0],
                                            vmm_data[0], vmm_flags[0], tmp_buf[i], tmp_flag_i,
                                            pb, tag, cfg);
            if (rd.status != Status::Ok) {
                if (!is_unsafe(rd.status)) { safe_cleanup(/*release_vmm=*/true); }
                return rd;
            }
        }
        // Re-zero probed VMM slice on GPU 0 with bounded wait.
        CallResult r = ops.memset_async(dev_rts[0], pstreams[0], vmm_data[0], 0u, pb);
        if (r.status != CallStatus::Ok) {
            Outcome out;
            out.src_rt = dev_rts[0];
            out.status = classify_sync_failure(ops, r, "VMM post-probe data zero", active_streams(),
                                               false, dev_rts[0], pstreams[0], cfg.timeout_s, out.why);
            if (!is_unsafe(out.status)) { safe_cleanup(/*release_vmm=*/true); }
            return out;
        }
        r = ops.memset_async(dev_rts[0], pstreams[0], vmm_flags[0], 0u, sizeof(uint32_t));
        if (r.status != CallStatus::Ok) {
            Outcome out;
            out.src_rt = dev_rts[0];
            out.status = classify_sync_failure(ops, r, "VMM post-probe flag zero", active_streams(),
                                               true, dev_rts[0], pstreams[0], cfg.timeout_s, out.why);
            if (!is_unsafe(out.status)) { safe_cleanup(/*release_vmm=*/true); }
            return out;
        }
        double z_ms = 0.0;
        std::string z_why;
        Status ws = wait_bounded(ops, dev_rts[0], pstreams[0], cfg.timeout_s, z_ms, z_why, "VMM post-probe zero");
        if (ws != Status::Ok) {
            return Outcome{ws, dev_rts[0], -1, z_why};
        }
    }

    safe_cleanup(/*release_vmm=*/false);
    return Outcome{Status::Ok, -1, -1, {}};
}

}  // namespace nc::p2p_probe
