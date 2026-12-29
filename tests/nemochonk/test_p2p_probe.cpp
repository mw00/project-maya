// Project Maya - nemochonk
//
// Deterministic mocked fault-injection tests for nc_p2p_probe.h (#1852 timeout & poison safety).
// Exercises the exact production probe state machine across Pipeline, TP Classic (push & non-push),
// and TP VMM (push & non-push) under working P2P, recoverable completed mismatches, pathological
// latency, realistic in-flight timeouts, sticky/poisoned CUDA errors, and non-sticky sync errors.
// Never touches real GPU hardware.
#include "nc_p2p_probe.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace nc::p2p_probe;

namespace {

int g_pass = 0;
int g_fail = 0;

void fail_now(const char * file, int line, const std::string & msg) {
    std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, msg.c_str());
    ++g_fail;
    std::exit(1);
}

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) { fail_now(__FILE__, __LINE__, std::string("check failed: ") + #cond); } \
    } while (0)

enum class FaultKind {
    None,
    DropPeerWrite,       // peer write kernel completes cleanly but writes nothing (sentinel stays)
    ZeroPeerWrite,       // peer write kernel completes cleanly but writes zeros
    CorruptPeerWrite,    // peer write kernel corrupts 17 words
    DropPeerFlag,        // peer write writes data cleanly, drops flag write
    CorruptPeerRead,     // peer read reads corrupted words
    DropPeerReadFlag,    // peer read gets wrong flag
    DropPeerMemcpy,      // peer memcpy leaves destination sentinel untouched
    ZeroPeerMemcpy,      // peer memcpy zeroes destination
    CorruptPeerMemcpy,   // peer memcpy corrupts 11 words
    SlowPeerOp,          // peer op completes cleanly after delay_ms (tests latency rejection)
    HangPeerOp,          // peer op stays NotReady forever (in-flight timeout!)
    HangInitOp,          // init memset/H2D stays NotReady forever
    HangReadbackOp,      // D2H readback stays NotReady forever
    HangVmmZeroOp,       // VMM post-probe zero stays NotReady forever
    AsyncPoisonPeerOp,   // stream_query returns sticky illegal address after peer op
    AsyncPoisonInitOp,   // stream_query returns sticky error on init wait
    AsyncPoisonReadback, // stream_query returns sticky error on readback wait
    AsyncPoisonVmmZero,  // stream_query returns sticky error on VMM re-zero wait
    SyncPoisonMalloc,    // dev_malloc returns sticky error on target dev
    SyncRecovMalloc,     // dev_malloc returns recoverable OOM on target dev
    SyncRecovMallocPoisonCtx, // dev_malloc returns RecoverableError while context is actually poisoned
    SyncPoisonStreamCreate,
    SyncRecovStreamCreate,
    SyncRecovPeerMemcpy,
    SyncPoisonPeerMemcpy,
    SyncPoisonLaunchWrite,
    SyncRecovLaunchWrite,
    SyncRecovFlagMemsetClean, // second memset_async fails RecoverableError after first succeeded (clean drain)
    SyncRecovFlagMemsetHang,  // second memset_async fails RecoverableError while first memset hangs!
};

struct FaultSpec {
    FaultKind kind       = FaultKind::None;
    int       target_dev = -1; // -1 = any
    int       trigger_at = 1;  // 1-based peer-op invocation count (or step count)
    double    delay_ms   = 0.0;
};

struct FakeGpuEnv {
    using Stream = int;

    struct PendingOp {
        std::vector<void *>                        refs;
        std::function<void()>                      commit;
        bool                                       stuck_forever = false;
        bool                                       async_poison  = false;
        std::chrono::steady_clock::time_point      ready_at{};
    };

    struct StreamState {
        int                    dev       = -1;
        bool                   destroyed = false;
        std::vector<PendingOp> pending;
    };

    struct BufState {
        int                  dev            = -1;
        size_t               bytes          = 0;
        std::vector<uint8_t> storage;
        int                  in_flight_refs = 0;
        bool                 freed          = false;
        bool                 is_vmm         = false;
    };

    std::map<int, bool>                   dev_poisoned;
    std::map<int, StreamState>            streams;
    std::map<void *, BufState>            bufs;
    std::set<std::pair<int, int>>         enabled_peers;
    int                                   next_stream_id = 1;

    // Telemetry counters
    int malloc_calls         = 0;
    int free_calls           = 0;
    int stream_create_calls  = 0;
    int stream_destroy_calls = 0;
    int disable_peer_calls   = 0;
    int vmm_release_calls    = 0;
    int peer_op_count        = 0;
    int init_op_count        = 0;
    int readback_op_count    = 0;
    int memset_count         = 0;
    int vmm_zero_count       = 0;
    bool in_vmm_zero_phase   = false;

    FaultSpec fault;

    // Lookup base buffer for any pointer inside [base, base + bytes).
    BufState * find_buf(const void * ptr) {
        if (!ptr) { return nullptr; }
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        for (auto & kv : bufs) {
            const uintptr_t b = reinterpret_cast<uintptr_t>(kv.first);
            if (p >= b && p < b + kv.second.bytes) {
                return &kv.second;
            }
        }
        return nullptr;
    }

    void * add_vmm_buf(int dev, size_t bytes) {
        BufState bs;
        bs.dev = dev;
        bs.bytes = bytes;
        bs.storage.assign(bytes, 0u);
        bs.is_vmm = true;
        void * key = nullptr;
        // Allocate stable address via heap vector inside map
        uint8_t * raw = new uint8_t[bytes]();
        key = raw;
        bs.storage.clear(); // storage lives at raw
        bufs.emplace(key, std::move(bs));
        return key;
    }

    void release_vmm_bufs() {
        ++vmm_release_calls;
        for (auto & kv : bufs) {
            if (!kv.second.is_vmm || kv.second.freed) { continue; }
            if (kv.second.in_flight_refs > 0) {
                fail_now(__FILE__, __LINE__,
                         "SAFETY VIOLATION: vmm_release/cuMemUnmap called while GPU work is still in flight!");
            }
            if (dev_poisoned[kv.second.dev]) {
                fail_now(__FILE__, __LINE__,
                         "SAFETY VIOLATION: vmm_release called on poisoned GPU context!");
            }
            delete[] reinterpret_cast<uint8_t *>(kv.first);
            kv.second.freed = true;
        }
    }

    bool any_in_flight_on(int dev) const {
        for (const auto & kv : streams) {
            if (kv.second.dev == dev && !kv.second.pending.empty()) { return true; }
        }
        return false;
    }

    int live_non_vmm_bufs() const {
        int n = 0;
        for (const auto & kv : bufs) {
            if (!kv.second.is_vmm && !kv.second.freed) { ++n; }
        }
        return n;
    }

    int live_vmm_bufs() const {
        int n = 0;
        for (const auto & kv : bufs) {
            if (kv.second.is_vmm && !kv.second.freed) { ++n; }
        }
        return n;
    }

    int live_streams() const {
        int n = 0;
        for (const auto & kv : streams) {
            if (!kv.second.destroyed) { ++n; }
        }
        return n;
    }

    ~FakeGpuEnv() {
        // Test process teardown: free backing host memory (outside production code).
        for (auto & kv : bufs) {
            if (!kv.second.freed) {
                delete[] reinterpret_cast<uint8_t *>(kv.first);
                kv.second.freed = true;
            }
        }
    }

    // ---- ProbeOps implementation (ZERO blocking sync methods!) ----

    CallResult stream_create(int rt_dev, Stream & out) {
        ++stream_create_calls;
        if (dev_poisoned[rt_dev]) { return CallResult::poisoned("context already poisoned"); }
        if (fault.kind == FaultKind::SyncPoisonStreamCreate &&
            (fault.target_dev < 0 || fault.target_dev == rt_dev)) {
            dev_poisoned[rt_dev] = true;
            return CallResult::poisoned("device uninitialized");
        }
        if (fault.kind == FaultKind::SyncRecovStreamCreate &&
            (fault.target_dev < 0 || fault.target_dev == rt_dev)) {
            return CallResult::recoverable("out of memory");
        }
        out = next_stream_id++;
        StreamState ss;
        ss.dev = rt_dev;
        streams.emplace(out, std::move(ss));
        return CallResult::ok();
    }

    void stream_destroy(int rt_dev, Stream st) {
        ++stream_destroy_calls;
        auto it = streams.find(st);
        CHECK(it != streams.end());
        CHECK(it->second.dev == rt_dev);
        CHECK(!it->second.destroyed);
        if (!it->second.pending.empty()) {
            fail_now(__FILE__, __LINE__,
                     "SAFETY VIOLATION: stream_destroy called while GPU work is still in flight!");
        }
        if (dev_poisoned[rt_dev]) {
            fail_now(__FILE__, __LINE__,
                     "SAFETY VIOLATION: stream_destroy called on poisoned GPU context!");
        }
        it->second.destroyed = true;
    }

    CallResult stream_query(int rt_dev, Stream st) {
        if (dev_poisoned[rt_dev]) {
            return CallResult::poisoned("an illegal memory access was encountered");
        }
        auto it = streams.find(st);
        CHECK(it != streams.end());
        CHECK(it->second.dev == rt_dev);
        CHECK(!it->second.destroyed);
        auto & pend = it->second.pending;
        const auto now = std::chrono::steady_clock::now();
        while (!pend.empty()) {
            PendingOp & op = pend.front();
            if (op.async_poison) {
                dev_poisoned[rt_dev] = true;
                return CallResult::poisoned("an illegal memory access was encountered");
            }
            if (op.stuck_forever) {
                return CallResult::not_ready();
            }
            if (now < op.ready_at) {
                return CallResult::not_ready();
            }
            if (op.commit) { op.commit(); }
            for (void * base : op.refs) {
                auto bit = bufs.find(base);
                if (bit != bufs.end()) {
                    CHECK(bit->second.in_flight_refs > 0);
                    --bit->second.in_flight_refs;
                }
            }
            pend.erase(pend.begin());
        }
        return CallResult::ok();
    }

    CallResult dev_malloc(int rt_dev, void *& ptr, size_t bytes) {
        ++malloc_calls;
        ptr = nullptr;
        if (dev_poisoned[rt_dev]) { return CallResult::poisoned("an illegal memory access was encountered"); }
        if (fault.kind == FaultKind::SyncPoisonMalloc &&
            (fault.target_dev < 0 || fault.target_dev == rt_dev)) {
            dev_poisoned[rt_dev] = true;
            return CallResult::poisoned("an illegal memory access was encountered");
        }
        if (fault.kind == FaultKind::SyncRecovMalloc &&
            (fault.target_dev < 0 || fault.target_dev == rt_dev)) {
            return CallResult::recoverable("out of memory");
        }
        if (fault.kind == FaultKind::SyncRecovMallocPoisonCtx &&
            (fault.target_dev < 0 || fault.target_dev == rt_dev)) {
            dev_poisoned[rt_dev] = true;
            return CallResult::recoverable("out of memory");
        }
        uint8_t * raw = new uint8_t[bytes]();
        BufState bs;
        bs.dev = rt_dev;
        bs.bytes = bytes;
        bs.is_vmm = false;
        bufs.emplace(raw, std::move(bs));
        ptr = raw;
        return CallResult::ok();
    }

    void dev_free(int rt_dev, void * ptr) {
        ++free_calls;
        auto it = bufs.find(ptr);
        CHECK(it != bufs.end());
        CHECK(it->second.dev == rt_dev);
        CHECK(!it->second.is_vmm);
        CHECK(!it->second.freed);
        if (it->second.in_flight_refs > 0) {
            fail_now(__FILE__, __LINE__,
                     "SAFETY VIOLATION: dev_free called while GPU work is still in flight on this buffer!");
        }
        if (dev_poisoned[rt_dev]) {
            fail_now(__FILE__, __LINE__,
                     "SAFETY VIOLATION: dev_free called on poisoned GPU context!");
        }
        delete[] reinterpret_cast<uint8_t *>(ptr);
        it->second.freed = true;
    }

    void enqueue_op(int rt_dev, Stream st, PendingOp op) {
        auto it = streams.find(st);
        CHECK(it != streams.end());
        CHECK(it->second.dev == rt_dev);
        for (void * base : op.refs) {
            auto bit = bufs.find(base);
            CHECK(bit != bufs.end());
            CHECK(!bit->second.freed);
            ++bit->second.in_flight_refs;
        }
        it->second.pending.push_back(std::move(op));
    }

    void * base_of(const void * ptr) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        for (const auto & kv : bufs) {
            const uintptr_t b = reinterpret_cast<uintptr_t>(kv.first);
            if (p >= b && p < b + kv.second.bytes) { return kv.first; }
        }
        fail_now(__FILE__, __LINE__, "pointer not in any allocated fake GPU buffer");
        return nullptr;
    }

    CallResult memset_async(int rt_dev, Stream st, void * dst, uint8_t val, size_t bytes) {
        if (dev_poisoned[rt_dev]) { return CallResult::poisoned("context poisoned"); }
        ++memset_count;
        // Detect VMM post-probe re-zero phase: val==0 and bytes>=16 on a VMM buffer after peer ops passed.
        BufState * bs = find_buf(dst);
        CHECK(bs != nullptr && !bs->freed);
        const bool is_vmm_zero = bs->is_vmm && val == 0u && bytes >= 16u && peer_op_count > 0;
        if (is_vmm_zero) { ++vmm_zero_count; }

        if ((fault.kind == FaultKind::SyncRecovFlagMemsetClean || fault.kind == FaultKind::SyncRecovFlagMemsetHang) &&
            bytes == sizeof(uint32_t) && memset_count == 2) {
            return CallResult::recoverable("invalid value");
        }

        PendingOp op;
        op.refs.push_back(base_of(dst));
        op.commit = [dst, val, bytes]() { std::memset(dst, val, bytes); };
        if (fault.kind == FaultKind::SyncRecovFlagMemsetHang && bytes >= 16u && memset_count == 1) {
            op.stuck_forever = true;
        } else if (is_vmm_zero && fault.kind == FaultKind::HangVmmZeroOp) {
            op.stuck_forever = true;
        } else if (is_vmm_zero && fault.kind == FaultKind::AsyncPoisonVmmZero) {
            op.async_poison = true;
        } else if (!is_vmm_zero) {
            ++init_op_count;
            if (fault.kind == FaultKind::HangInitOp && init_op_count == fault.trigger_at) {
                op.stuck_forever = true;
            } else if (fault.kind == FaultKind::AsyncPoisonInitOp && init_op_count == fault.trigger_at) {
                op.async_poison = true;
            }
        }
        enqueue_op(rt_dev, st, std::move(op));
        return CallResult::ok();
    }

    CallResult memcpy_h2d_async(int rt_dev, Stream st, void * dst, const void * src, size_t bytes) {
        if (dev_poisoned[rt_dev]) { return CallResult::poisoned("context poisoned"); }
        ++init_op_count;
        std::vector<uint8_t> copy(bytes);
        std::memcpy(copy.data(), src, bytes);
        PendingOp op;
        op.refs.push_back(base_of(dst));
        op.commit = [dst, copy = std::move(copy)]() { std::memcpy(dst, copy.data(), copy.size()); };
        if (fault.kind == FaultKind::HangInitOp && init_op_count == fault.trigger_at) {
            op.stuck_forever = true;
        } else if (fault.kind == FaultKind::AsyncPoisonInitOp && init_op_count == fault.trigger_at) {
            op.async_poison = true;
        }
        enqueue_op(rt_dev, st, std::move(op));
        return CallResult::ok();
    }

    CallResult memcpy_d2h_async(int rt_dev, Stream st, void * dst, const void * src, size_t bytes) {
        if (dev_poisoned[rt_dev]) { return CallResult::poisoned("context poisoned"); }
        ++readback_op_count;
        PendingOp op;
        op.refs.push_back(base_of(src));
        op.commit = [dst, src, bytes]() { std::memcpy(dst, src, bytes); };
        if (fault.kind == FaultKind::HangReadbackOp && readback_op_count == fault.trigger_at) {
            op.stuck_forever = true;
        } else if (fault.kind == FaultKind::AsyncPoisonReadback && readback_op_count == fault.trigger_at) {
            op.async_poison = true;
        }
        enqueue_op(rt_dev, st, std::move(op));
        return CallResult::ok();
    }

    CallResult memcpy_peer_async(int dst_rt, void * dst, int src_rt, const void * src,
                                 size_t bytes, Stream src_st) {
        if (dev_poisoned[src_rt] || dev_poisoned[dst_rt]) {
            return CallResult::poisoned("context poisoned");
        }
        ++peer_op_count;
        if (fault.kind == FaultKind::SyncRecovPeerMemcpy && peer_op_count == fault.trigger_at) {
            return CallResult::recoverable("operation not supported");
        }
        if (fault.kind == FaultKind::SyncPoisonPeerMemcpy && peer_op_count == fault.trigger_at) {
            dev_poisoned[src_rt] = true;
            return CallResult::poisoned("an illegal memory access was encountered");
        }
        PendingOp op;
        op.refs.push_back(base_of(src));
        op.refs.push_back(base_of(dst));
        const bool fire = (peer_op_count == fault.trigger_at) ||
                          (fault.kind == FaultKind::SlowPeerOp && peer_op_count >= fault.trigger_at);
        if (fire && fault.kind == FaultKind::HangPeerOp) {
            op.stuck_forever = true;
        } else if (fire && fault.kind == FaultKind::AsyncPoisonPeerOp) {
            op.async_poison = true;
        } else {
            if (fire && fault.kind == FaultKind::SlowPeerOp && fault.delay_ms > 0.0) {
                op.ready_at = std::chrono::steady_clock::now() +
                              std::chrono::microseconds((int64_t) (fault.delay_ms * 1000.0));
            }
            const FaultKind fk = fire ? fault.kind : FaultKind::None;
            op.commit = [dst, src, bytes, fk]() {
                if (fk == FaultKind::DropPeerMemcpy) { return; } // leave sentinel untouched
                if (fk == FaultKind::ZeroPeerMemcpy) {
                    std::memset(dst, 0, bytes);
                    return;
                }
                std::memcpy(dst, src, bytes);
                if (fk == FaultKind::CorruptPeerMemcpy) {
                    uint32_t * w = reinterpret_cast<uint32_t *>(dst);
                    const size_t nw = bytes / sizeof(uint32_t);
                    for (size_t k = 0; k < 11u && k < nw; ++k) { w[k * 7u % nw] ^= 0xDEADBEEFu; }
                }
            };
        }
        enqueue_op(src_rt, src_st, std::move(op));
        return CallResult::ok();
    }

    CallResult launch_write(int src_rt, Stream src_st, void * remote_dst, uint32_t * remote_flag,
                            uint32_t seed, int n_vec4, uint32_t flag_val, bool use_wt_flag) {
        (void) use_wt_flag;
        if (dev_poisoned[src_rt]) { return CallResult::poisoned("context poisoned"); }
        ++peer_op_count;
        if (fault.kind == FaultKind::SyncPoisonLaunchWrite && peer_op_count == fault.trigger_at) {
            dev_poisoned[src_rt] = true;
            return CallResult::poisoned("unspecified launch failure");
        }
        if (fault.kind == FaultKind::SyncRecovLaunchWrite && peer_op_count == fault.trigger_at) {
            return CallResult::recoverable("invalid configuration argument");
        }
        PendingOp op;
        op.refs.push_back(base_of(remote_dst));
        void * fbase = base_of(remote_flag);
        if (fbase != op.refs.front()) { op.refs.push_back(fbase); }

        const bool fire = (peer_op_count == fault.trigger_at) ||
                          (fault.kind == FaultKind::SlowPeerOp && peer_op_count >= fault.trigger_at);
        if (fire && fault.kind == FaultKind::HangPeerOp) {
            op.stuck_forever = true;
        } else if (fire && fault.kind == FaultKind::AsyncPoisonPeerOp) {
            op.async_poison = true;
        } else {
            if (fire && fault.kind == FaultKind::SlowPeerOp && fault.delay_ms > 0.0) {
                op.ready_at = std::chrono::steady_clock::now() +
                              std::chrono::microseconds((int64_t) (fault.delay_ms * 1000.0));
            }
            const FaultKind fk = fire ? fault.kind : FaultKind::None;
            op.commit = [remote_dst, remote_flag, seed, n_vec4, flag_val, fk]() {
                uint32_t * dst_w = reinterpret_cast<uint32_t *>(remote_dst);
                const size_t nw = (size_t) n_vec4 * 4u;
                if (fk == FaultKind::DropPeerWrite) {
                    return; // sentinel & flag untouched
                }
                if (fk == FaultKind::ZeroPeerWrite) {
                    std::memset(remote_dst, 0, nw * sizeof(uint32_t));
                    *remote_flag = flag_val;
                    return;
                }
                for (size_t k = 0; k < nw; ++k) { dst_w[k] = probe_word(seed, (uint32_t) k); }
                if (fk == FaultKind::CorruptPeerWrite) {
                    for (size_t k = 0; k < 17u && k < nw; ++k) { dst_w[k * 5u % nw] ^= 0x12345678u; }
                }
                if (fk != FaultKind::DropPeerFlag) {
                    *remote_flag = flag_val;
                }
            };
        }
        enqueue_op(src_rt, src_st, std::move(op));
        return CallResult::ok();
    }

    CallResult launch_read(int reader_rt, Stream reader_st,
                           const void * remote_src, const uint32_t * remote_flag,
                           void * local_dst, uint32_t * local_flag, int n_words) {
        if (dev_poisoned[reader_rt]) { return CallResult::poisoned("context poisoned"); }
        ++peer_op_count;
        PendingOp op;
        auto add_ref = [&](const void * p) {
            void * b = base_of(p);
            for (void * x : op.refs) { if (x == b) { return; } }
            op.refs.push_back(b);
        };
        add_ref(remote_src);
        add_ref(remote_flag);
        add_ref(local_dst);
        add_ref(local_flag);

        const bool fire = (peer_op_count == fault.trigger_at) ||
                          (fault.kind == FaultKind::SlowPeerOp && peer_op_count >= fault.trigger_at);
        if (fire && fault.kind == FaultKind::HangPeerOp) {
            op.stuck_forever = true;
        } else if (fire && fault.kind == FaultKind::AsyncPoisonPeerOp) {
            op.async_poison = true;
        } else {
            if (fire && fault.kind == FaultKind::SlowPeerOp && fault.delay_ms > 0.0) {
                op.ready_at = std::chrono::steady_clock::now() +
                              std::chrono::microseconds((int64_t) (fault.delay_ms * 1000.0));
            }
            const FaultKind fk = fire ? fault.kind : FaultKind::None;
            op.commit = [remote_src, remote_flag, local_dst, local_flag, n_words, fk]() {
                const uint32_t * src_w = reinterpret_cast<const uint32_t *>(remote_src);
                uint32_t * dst_w = reinterpret_cast<uint32_t *>(local_dst);
                for (int k = 0; k < n_words; ++k) { dst_w[k] = src_w[k]; }
                if (fk == FaultKind::CorruptPeerRead) {
                    for (int k = 0; k < 13 && k < n_words; ++k) { dst_w[(k * 3) % n_words] ^= 0xCAFEBABEu; }
                }
                *local_flag = (fk == FaultKind::DropPeerReadFlag) ? 0u : *remote_flag;
            };
        }
        enqueue_op(reader_rt, reader_st, std::move(op));
        return CallResult::ok();
    }

    void disable_peer(int src_rt, int dst_rt) {
        ++disable_peer_calls;
        if (any_in_flight_on(src_rt) || any_in_flight_on(dst_rt)) {
            fail_now(__FILE__, __LINE__,
                     "SAFETY VIOLATION: disable_peer called while GPU work is still in flight!");
        }
        if (dev_poisoned[src_rt] || dev_poisoned[dst_rt]) {
            fail_now(__FILE__, __LINE__,
                     "SAFETY VIOLATION: disable_peer called on poisoned GPU context!");
        }
        enabled_peers.erase({src_rt, dst_rt});
    }
};

Config fast_cfg(Mode m = Mode::Active) {
    Config c;
    c.bytes            = 4096u; // fast in CPU mock while exercising full word/vec4 loops
    c.timeout_s        = 0.02;  // 20 ms bounded timeout so timeout tests are realistic & fast
    c.sim_timeout_s    = 0.015;
    c.latency_limit_ms = 5.0;
    c.mode             = m;
    return c;
}

// =========================================================================
// 1. Happy paths: Pipeline, TP Classic (push & non-push), TP VMM (push & non-push)
// =========================================================================
void test_happy_paths() {
    // 1a. Pipeline 3-GPU multi-hop
    {
        FakeGpuEnv env;
        const std::vector<int> rts = {0, 1, 2};
        const std::vector<std::pair<int, int>> hops = {{0, 1}, {1, 2}, {2, 0}};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 2}, {2, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_pipeline_probe(env, rts, hops, newly, fast_cfg());
        CHECK(r.status == Status::Ok);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 0);
        CHECK(env.enabled_peers.size() == 3u);
        CHECK(env.peer_op_count == 9); // 3 hops * 3 passes
    }
    // 1b. TP Classic Push 3-GPU
    {
        FakeGpuEnv env;
        const std::vector<int> rts = {0, 1, 2};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {0, 2}, {1, 0}, {1, 2}, {2, 0}, {2, 1}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, /*mesh_push=*/true, newly, fast_cfg());
        CHECK(r.status == Status::Ok);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 0);
        CHECK(env.peer_op_count == 18); // 6 directed pairs * 3 passes
    }
    // 1c. TP Classic Non-Push 3-GPU (write + read, 3 passes each)
    {
        FakeGpuEnv env;
        const std::vector<int> rts = {0, 1, 2};
        const std::vector<std::pair<int, int>> newly = {{1, 0}, {2, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, /*mesh_push=*/false, newly, fast_cfg());
        CHECK(r.status == Status::Ok);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 0);
        CHECK(env.peer_op_count == 12); // 2 ranks * (3 writes + 3 reads)
    }
    // 1d. TP VMM Push 2-GPU (re-zeroes VMM buffers after probe)
    {
        FakeGpuEnv env;
        const std::vector<int> rts = {0, 1};
        const size_t pb = 4096u;
        void * d0 = env.add_vmm_buf(0, pb);
        void * f0 = env.add_vmm_buf(0, 64u);
        void * d1 = env.add_vmm_buf(1, pb);
        void * f1 = env.add_vmm_buf(1, 64u);
        Outcome r = run_tp_vmm_probe(env, rts, /*mesh_push=*/true, {d0, d1},
                                     {reinterpret_cast<uint32_t *>(f0), reinterpret_cast<uint32_t *>(f1)},
                                     pb, fast_cfg(), [&]() { env.release_vmm_bufs(); });
        CHECK(r.status == Status::Ok);
        CHECK(env.live_streams() == 0);
        CHECK(env.vmm_release_calls == 0);
        CHECK(env.live_vmm_bufs() == 4);
        // Verify touched slices were re-zeroed!
        for (size_t k = 0; k < pb; ++k) {
            CHECK(reinterpret_cast<const uint8_t *>(d0)[k] == 0u);
            CHECK(reinterpret_cast<const uint8_t *>(d1)[k] == 0u);
        }
        CHECK(*reinterpret_cast<const uint32_t *>(f0) == 0u);
        CHECK(*reinterpret_cast<const uint32_t *>(f1) == 0u);
    }
    // 1e. TP VMM Non-Push 3-GPU (write + read scratch freed, VMM re-zeroed & kept)
    {
        FakeGpuEnv env;
        const std::vector<int> rts = {0, 1, 2};
        const size_t pb = 4096u;
        void * d0 = env.add_vmm_buf(0, pb);
        void * f0 = env.add_vmm_buf(0, 64u);
        Outcome r = run_tp_vmm_probe(env, rts, /*mesh_push=*/false, {d0},
                                     {reinterpret_cast<uint32_t *>(f0)},
                                     pb, fast_cfg(), [&]() { env.release_vmm_bufs(); });
        CHECK(r.status == Status::Ok);
        CHECK(env.live_non_vmm_bufs() == 0); // read scratch freed
        CHECK(env.live_streams() == 0);
        CHECK(env.vmm_release_calls == 0);
        CHECK(env.live_vmm_bufs() == 2);
        for (size_t k = 0; k < pb; ++k) {
            CHECK(reinterpret_cast<const uint8_t *>(d0)[k] == 0u);
        }
        CHECK(*reinterpret_cast<const uint32_t *>(f0) == 0u);
    }
    ++g_pass;
}

// =========================================================================
// 2. Recoverable completed data mismatches & ForceFail
// =========================================================================
void test_recoverable_mismatches() {
    // 2a. Pipeline: dropped, zeroed, corrupted, forced
    for (FaultKind fk : {FaultKind::DropPeerMemcpy, FaultKind::ZeroPeerMemcpy, FaultKind::CorruptPeerMemcpy}) {
        FakeGpuEnv env;
        env.fault = {fk, -1, 2, 0.0}; // fail on pass 1
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> hops = {{0, 1}, {1, 0}};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_pipeline_probe(env, rts, hops, newly, fast_cfg());
        CHECK(r.status == Status::RecoverableFallback);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 2);
        CHECK(env.enabled_peers.empty());
    }
    // 2b. TP Classic Push: dropped, zeroed, corrupted, flag drop, ForceFail
    for (FaultKind fk : {FaultKind::DropPeerWrite, FaultKind::ZeroPeerWrite,
                         FaultKind::CorruptPeerWrite, FaultKind::DropPeerFlag}) {
        FakeGpuEnv env;
        env.fault = {fk, -1, 4, 0.0}; // fail on second pair (1->0) pass 0
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, true, newly, fast_cfg());
        CHECK(r.status == Status::RecoverableFallback);
        CHECK(r.src_rt == 1 && r.dst_rt == 0);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 2);
        CHECK(env.enabled_peers.empty());
    }
    {
        FakeGpuEnv env;
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, true, newly, fast_cfg(Mode::ForceFail));
        CHECK(r.status == Status::RecoverableFallback);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 2);
    }
    // 2c. TP Classic Non-Push: read corruption & read flag mismatch
    for (FaultKind fk : {FaultKind::CorruptPeerRead, FaultKind::DropPeerReadFlag}) {
        FakeGpuEnv env;
        env.fault = {fk, -1, 4, 0.0}; // after 3 write passes, 1st read pass fails
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{1, 0}};
        env.enabled_peers.insert({1, 0});
        Outcome r = run_tp_classic_probe(env, rts, false, newly, fast_cfg());
        CHECK(r.status == Status::RecoverableFallback);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 1);
    }
    // 2d. TP VMM Push & Non-Push: recoverable mismatch releases VMM cleanly!
    for (bool push : {true, false}) {
        FakeGpuEnv env;
        env.fault = {push ? FaultKind::DropPeerWrite : FaultKind::CorruptPeerRead, -1, push ? 1 : 4, 0.0};
        const std::vector<int> rts = {0, 1};
        const size_t pb = 4096u;
        std::vector<void *> vd;
        std::vector<uint32_t *> vf;
        if (push) {
            vd = {env.add_vmm_buf(0, pb), env.add_vmm_buf(1, pb)};
            vf = {reinterpret_cast<uint32_t *>(env.add_vmm_buf(0, 64u)),
                  reinterpret_cast<uint32_t *>(env.add_vmm_buf(1, 64u))};
        } else {
            vd = {env.add_vmm_buf(0, pb)};
            vf = {reinterpret_cast<uint32_t *>(env.add_vmm_buf(0, 64u))};
        }
        Outcome r = run_tp_vmm_probe(env, rts, push, vd, vf, pb, fast_cfg(), [&]() { env.release_vmm_bufs(); });
        CHECK(r.status == Status::RecoverableFallback);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.vmm_release_calls == 1);
        CHECK(env.live_vmm_bufs() == 0);
    }
    ++g_pass;
}

// =========================================================================
// 3. Recoverable pathological latency (>latency_limit_ms on passes 1 & 2)
// =========================================================================
void test_recoverable_latency() {
    // Pipeline slow copy (simulates #1852 100 ms/hop cudaMemcpyPeerAsync)
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::SlowPeerOp, -1, 2, 10.0}; // passes 1 & 2 take 10 ms > 5 ms limit
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> hops = {{0, 1}, {1, 0}};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_pipeline_probe(env, rts, hops, newly, fast_cfg());
        CHECK(r.status == Status::RecoverableFallback);
        CHECK(r.why.find("pathological") != std::string::npos);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 2);
    }
    // TP Classic Non-Push slow read (catches slow peer reads too!)
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::SlowPeerOp, -1, 5, 10.0}; // write passes 1-3 fast, read passes 1-2 slow
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{1, 0}};
        env.enabled_peers.insert({1, 0});
        Outcome r = run_tp_classic_probe(env, rts, false, newly, fast_cfg());
        CHECK(r.status == Status::RecoverableFallback);
        CHECK(r.why.find("pathological peer read latency") != std::string::npos);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 1);
    }
    ++g_pass;
}

// =========================================================================
// 4. REALISTIC IN-FLIGHT TIMEOUTS (the exact 88367cc2 hazard!)
//    Verifies NO dev_free, NO vmm_release, NO disable_peer, NO stream_destroy!
// =========================================================================
void test_realistic_timeouts() {
    // 4a. Pipeline: hang on hop 0 pass 0, AND hang on hop 1 pass 1 (after hop 0 succeeded!)
    for (int trig : {1, 5}) {
        FakeGpuEnv env;
        env.fault = {FaultKind::HangPeerOp, -1, trig, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> hops = {{0, 1}, {1, 0}};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        const auto t0 = std::chrono::steady_clock::now();
        Outcome r = run_pipeline_probe(env, rts, hops, newly, fast_cfg());
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(r.status == Status::UnsafeTimeout);
        CHECK(ms >= 18.0 && ms < 500.0);
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
        CHECK(env.live_non_vmm_bufs() == 2); // intentionally NOT freed while op in flight!
        CHECK(env.live_streams() == 2);
        CHECK(env.enabled_peers.size() == 2u);
    }
    // 4b. TP Classic Push: hang on pair 0->1 AND on pair 1->0 (after 0->1 passed!)
    for (int trig : {1, 4}) {
        FakeGpuEnv env;
        env.fault = {FaultKind::HangPeerOp, -1, trig, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, true, newly, fast_cfg());
        CHECK(r.status == Status::UnsafeTimeout);
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
    }
    // 4c. TP Classic Non-Push: hang on write AND hang on read (after write passed!)
    for (int trig : {1, 4}) {
        FakeGpuEnv env;
        env.fault = {FaultKind::HangPeerOp, -1, trig, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{1, 0}};
        env.enabled_peers.insert({1, 0});
        Outcome r = run_tp_classic_probe(env, rts, false, newly, fast_cfg());
        CHECK(r.status == Status::UnsafeTimeout);
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
    }
    // 4d. TP VMM Push: hang on peer write -> ZERO vmm_release (no cuMemUnmap!) & ZERO stream_destroy!
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::HangPeerOp, -1, 2, 0.0};
        const std::vector<int> rts = {0, 1};
        const size_t pb = 4096u;
        void * d0 = env.add_vmm_buf(0, pb);
        void * f0 = env.add_vmm_buf(0, 64u);
        void * d1 = env.add_vmm_buf(1, pb);
        void * f1 = env.add_vmm_buf(1, 64u);
        Outcome r = run_tp_vmm_probe(env, rts, true, {d0, d1},
                                     {reinterpret_cast<uint32_t *>(f0), reinterpret_cast<uint32_t *>(f1)},
                                     pb, fast_cfg(), [&]() { env.release_vmm_bufs(); });
        CHECK(r.status == Status::UnsafeTimeout);
        CHECK(env.free_calls == 0);
        CHECK(env.vmm_release_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.live_vmm_bufs() == 4);
    }
    // 4e. TP VMM Non-Push: hang on peer read -> ZERO dev_free(tmp_i) AND ZERO vmm_release!
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::HangPeerOp, -1, 4, 0.0}; // write passes 1-3 succeed, read hangs!
        const std::vector<int> rts = {0, 1};
        const size_t pb = 4096u;
        void * d0 = env.add_vmm_buf(0, pb);
        void * f0 = env.add_vmm_buf(0, 64u);
        Outcome r = run_tp_vmm_probe(env, rts, false, {d0}, {reinterpret_cast<uint32_t *>(f0)},
                                     pb, fast_cfg(), [&]() { env.release_vmm_bufs(); });
        CHECK(r.status == Status::UnsafeTimeout);
        CHECK(env.free_calls == 0); // specifically catches 88367cc2's unconditional cudaFree(tmp_i)!
        CHECK(env.vmm_release_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
    }
    // 4f. Hang during init wait, D2H readback wait, and VMM post-probe zero wait (previously UNBOUNDED cudaStreamSynchronize!)
    for (FaultKind fk : {FaultKind::HangInitOp, FaultKind::HangReadbackOp}) {
        FakeGpuEnv env;
        env.fault = {fk, -1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, true, newly, fast_cfg());
        CHECK(r.status == Status::UnsafeTimeout);
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
        // Verify delayed DMA completion after timeout writes only into still-live heap scratch (no stack/freed-heap UAF).
        for (auto & skv : env.streams) {
            for (auto & op : skv.second.pending) {
                if (op.commit) { op.commit(); }
            }
        }
    }
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::HangVmmZeroOp, -1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const size_t pb = 4096u;
        void * d0 = env.add_vmm_buf(0, pb);
        void * f0 = env.add_vmm_buf(0, 64u);
        void * d1 = env.add_vmm_buf(1, pb);
        void * f1 = env.add_vmm_buf(1, 64u);
        Outcome r = run_tp_vmm_probe(env, rts, true, {d0, d1},
                                     {reinterpret_cast<uint32_t *>(f0), reinterpret_cast<uint32_t *>(f1)},
                                     pb, fast_cfg(), [&]() { env.release_vmm_bufs(); });
        CHECK(r.status == Status::UnsafeTimeout);
        CHECK(env.vmm_release_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
    }
    // 4g. Pipeline H2D init & D2H readback hang: delayed DMA completion after return touches only retained heap scratch!
    for (FaultKind fk : {FaultKind::HangInitOp, FaultKind::HangReadbackOp}) {
        FakeGpuEnv env;
        env.fault = {fk, -1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> hops = {{0, 1}};
        const std::vector<std::pair<int, int>> newly = {{0, 1}};
        env.enabled_peers.insert({0, 1});
        Outcome r = run_pipeline_probe(env, rts, hops, newly, fast_cfg());
        CHECK(r.status == Status::UnsafeTimeout);
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
        for (auto & skv : env.streams) {
            for (auto & op : skv.second.pending) {
                if (op.commit) { op.commit(); }
            }
        }
    }
    ++g_pass;
}

// =========================================================================
// 5. Poisoned / sticky CUDA errors (async & sync) -> UnsafePoisoned, ZERO cleanup
// =========================================================================
void test_poisoned_errors() {
    // 5a. Async poison on peer op, init, readback (Pipeline & TP Classic)
    for (FaultKind fk : {FaultKind::AsyncPoisonPeerOp, FaultKind::AsyncPoisonInitOp, FaultKind::AsyncPoisonReadback}) {
        FakeGpuEnv env;
        env.fault = {fk, -1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> hops = {{0, 1}, {1, 0}};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_pipeline_probe(env, rts, hops, newly, fast_cfg());
        CHECK(r.status == Status::UnsafePoisoned);
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
    }
    // 5b. Async poison on TP VMM peer write & peer read & VMM post-probe zero
    for (bool push : {true, false}) {
        FakeGpuEnv env;
        env.fault = {FaultKind::AsyncPoisonPeerOp, -1, push ? 1 : 4, 0.0};
        const std::vector<int> rts = {0, 1};
        const size_t pb = 4096u;
        std::vector<void *> vd = push ? std::vector<void *>{env.add_vmm_buf(0, pb), env.add_vmm_buf(1, pb)}
                                      : std::vector<void *>{env.add_vmm_buf(0, pb)};
        std::vector<uint32_t *> vf = push
            ? std::vector<uint32_t *>{reinterpret_cast<uint32_t *>(env.add_vmm_buf(0, 64u)),
                                      reinterpret_cast<uint32_t *>(env.add_vmm_buf(1, 64u))}
            : std::vector<uint32_t *>{reinterpret_cast<uint32_t *>(env.add_vmm_buf(0, 64u))};
        Outcome r = run_tp_vmm_probe(env, rts, push, vd, vf, pb, fast_cfg(), [&]() { env.release_vmm_bufs(); });
        CHECK(r.status == Status::UnsafePoisoned);
        CHECK(env.free_calls == 0);
        CHECK(env.vmm_release_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
    }
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::AsyncPoisonVmmZero, -1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const size_t pb = 4096u;
        void * d0 = env.add_vmm_buf(0, pb);
        void * f0 = env.add_vmm_buf(0, 64u);
        Outcome r = run_tp_vmm_probe(env, rts, false, {d0}, {reinterpret_cast<uint32_t *>(f0)},
                                     pb, fast_cfg(), [&]() { env.release_vmm_bufs(); });
        CHECK(r.status == Status::UnsafePoisoned);
        CHECK(env.free_calls == 0);
        CHECK(env.vmm_release_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
    }
    // 5c. Sync poison on stream_create, malloc, memcpy_peer, launch_write
    for (FaultKind fk : {FaultKind::SyncPoisonStreamCreate, FaultKind::SyncPoisonMalloc,
                         FaultKind::SyncPoisonLaunchWrite}) {
        FakeGpuEnv env;
        env.fault = {fk, 1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, true, newly, fast_cfg());
        CHECK(r.status == Status::UnsafePoisoned);
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
    }
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::SyncPoisonPeerMemcpy, -1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> hops = {{0, 1}};
        const std::vector<std::pair<int, int>> newly = {{0, 1}};
        env.enabled_peers.insert({0, 1});
        Outcome r = run_pipeline_probe(env, rts, hops, newly, fast_cfg());
        CHECK(r.status == Status::UnsafePoisoned);
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
    }
    ++g_pass;
}

// =========================================================================
// 6. Non-sticky sync RecoverableError: clean vs poisoned vs prior-op-drain
// =========================================================================
void test_sync_recoverable_and_drain() {
    // 6a. OOM on GPU 1 malloc with clean contexts -> RecoverableFallback, GPU 0 freed, peers disabled
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::SyncRecovMalloc, 1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, true, newly, fast_cfg());
        CHECK(r.status == Status::RecoverableFallback);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 2);
    }
    // 6b. OOM on GPU 1 malloc BUT non-blocking stream_query finds GPU 1 context poisoned -> UnsafePoisoned!
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::SyncRecovMallocPoisonCtx, 1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, true, newly, fast_cfg());
        CHECK(r.status == Status::UnsafePoisoned);
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
    }
    // 6c. Non-sticky sync rejection on cudaMemcpyPeerAsync & launch_write with clean contexts -> RecoverableFallback
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::SyncRecovPeerMemcpy, -1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> hops = {{0, 1}};
        const std::vector<std::pair<int, int>> newly = {{0, 1}};
        env.enabled_peers.insert({0, 1});
        Outcome r = run_pipeline_probe(env, rts, hops, newly, fast_cfg());
        CHECK(r.status == Status::RecoverableFallback);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 1);
    }
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::SyncRecovLaunchWrite, -1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, true, newly, fast_cfg());
        CHECK(r.status == Status::RecoverableFallback);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 2);
    }
    // 6d. Second memset_async fails RecoverableError AFTER first memset_async queued:
    //     Clean drain -> RecoverableFallback with zero UAF; Hung first memset -> UnsafeTimeout with zero UAF!
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::SyncRecovFlagMemsetClean, -1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, true, newly, fast_cfg());
        CHECK(r.status == Status::RecoverableFallback);
        CHECK(env.live_non_vmm_bufs() == 0);
        CHECK(env.live_streams() == 0);
        CHECK(env.disable_peer_calls == 2);
    }
    {
        FakeGpuEnv env;
        env.fault = {FaultKind::SyncRecovFlagMemsetHang, -1, 1, 0.0};
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, true, newly, fast_cfg());
        CHECK(r.status == Status::UnsafeTimeout);
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
    }
    ++g_pass;
}

// =========================================================================
// 7. Mode parsing, SimTimeout/SimPoison safe runtime hooks, and diagnostics
// =========================================================================
void test_modes_and_sim_hooks() {
    CHECK(parse_mode(nullptr) == Mode::Active);
    CHECK(parse_mode("") == Mode::Active);
    CHECK(parse_mode("1") == Mode::Active);
    CHECK(parse_mode("0") == Mode::Disabled);
    CHECK(parse_mode("off") == Mode::Disabled);
    CHECK(parse_mode("false") == Mode::Disabled);
    CHECK(parse_mode("fail") == Mode::ForceFail);
    CHECK(parse_mode("sim_timeout") == Mode::SimTimeout);
    CHECK(parse_mode("sim_poison") == Mode::SimPoison);

    // SimTimeout never launches a peer op on hardware, exercises bounded wait, skips cleanup!
    {
        FakeGpuEnv env;
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> newly = {{0, 1}, {1, 0}};
        for (auto p : newly) { env.enabled_peers.insert(p); }
        Outcome r = run_tp_classic_probe(env, rts, true, newly, fast_cfg(Mode::SimTimeout));
        CHECK(r.status == Status::UnsafeTimeout);
        CHECK(env.peer_op_count == 0); // zero real peer kernel launched!
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
        const std::string msg = format_unsafe_error("TP peer probe", r, "MAYA_NC_AR_P2P");
        CHECK(msg.find("MAYA_NC_AR_P2P=0") != std::string::npos);
        CHECK(msg.find("still be in flight") != std::string::npos);
    }
    // SimPoison on Pipeline & VMM
    {
        FakeGpuEnv env;
        const std::vector<int> rts = {0, 1};
        const std::vector<std::pair<int, int>> hops = {{0, 1}};
        const std::vector<std::pair<int, int>> newly = {{0, 1}};
        env.enabled_peers.insert({0, 1});
        Outcome r = run_pipeline_probe(env, rts, hops, newly, fast_cfg(Mode::SimPoison));
        CHECK(r.status == Status::UnsafePoisoned);
        CHECK(env.peer_op_count == 0);
        CHECK(env.free_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
        CHECK(env.disable_peer_calls == 0);
        const std::string msg = format_unsafe_error("pipeline P2P probe", r, "MAYA_NC_PIPE_P2P");
        CHECK(msg.find("MAYA_NC_PIPE_P2P=0") != std::string::npos);
        CHECK(msg.find("poisoned") != std::string::npos);
    }
    {
        FakeGpuEnv env;
        const std::vector<int> rts = {0, 1};
        const size_t pb = 4096u;
        void * d0 = env.add_vmm_buf(0, pb);
        void * f0 = env.add_vmm_buf(0, 64u);
        void * d1 = env.add_vmm_buf(1, pb);
        void * f1 = env.add_vmm_buf(1, 64u);
        Outcome r = run_tp_vmm_probe(env, rts, true, {d0, d1},
                                     {reinterpret_cast<uint32_t *>(f0), reinterpret_cast<uint32_t *>(f1)},
                                     pb, fast_cfg(Mode::SimTimeout), [&]() { env.release_vmm_bufs(); });
        CHECK(r.status == Status::UnsafeTimeout);
        CHECK(env.peer_op_count == 0);
        CHECK(env.vmm_release_calls == 0);
        CHECK(env.stream_destroy_calls == 0);
    }
    ++g_pass;
}

}  // namespace

int main() {
    test_happy_paths();
    test_recoverable_mismatches();
    test_recoverable_latency();
    test_realistic_timeouts();
    test_poisoned_errors();
    test_sync_recoverable_and_drain();
    test_modes_and_sim_hooks();
    std::printf("nc_test_p2p_probe: ALL %d TEST GROUPS PASSED (0 failures)\n", g_pass);
    return g_fail == 0 ? 0 : 1;
}
