// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// Phase 5B State Transaction & Parallel Drafting Regression Suite:
//   - B1 / D3: Resident prefix hash chain clear/truncate/rewind on live cpu_model
//     multi-slot PrefixBlockPool, full steering direction digest, mixed-suffix
//     private sealing, and ScopedPrefixPinBatch exception-safe pin accounting.
//   - B4 / F1: Immutable ping-pong (A, B) pointers across recoverable StepGraph
//     capture/instantiate retry + 64-bit source restriction key hash (no 31/32
//     collision with with_argmax or modulo folding).
//   - B6 / D4: 1-row pre-window snapshot + owner/pos/gen/init check on live
//     cpu_model (T=1 keep=0 from pos0==0 and pos0>0), PreWindowSnapshotMeta
//     guard, and MtpProvisionalWindowState zero-keep + hole rejection.
//   - D1 (#1692): Fail-closed parallel auto default, --require-mtp fail-closed
//     gate, external DFlash2 route ownership without native calibration, auto
//     window cap, serial vs grouped verify distinction, matched parallel calib.
//   - D2: Physical slot IDs 0..1023 (no 1u<<32 UB), full preflight & mid-batch
//     rollback/cleanup, cold cpu_model forward (allow_prefix_attach=false),
//     keep=0 read-only fork (convo + serve_session), single terminal DONE latch.
//   - D5: AdaptiveVocabStateTx, ScopedDraftCleanupGuard, PerSlotDraftLayout
//     (5248/5376/64/48/256), DeviceWindowRangeCheck.
//   - D6: plan_contiguous_tap_slice gap refill vs suspend-to-zero.

#include "include/maya/mod.hpp"
#include "include/maya/model_recipe.h"
#include "q4_backend.h"
#include "q4_convo.h"
#include "q4_dev.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_ik2.h"
#include "q4_fake_backend.h"
#include "q4_serve.h"
#include "src/exec/cpu_model.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/exec/parallel_batch.h"
#include "src/exec/runtime_policy.h"
#include "src/exec/state_codec.h"
#include "src/exec/state_tx_guards.h"
#include "src/exec/step_graph.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "src/mem/prefix_block_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

extern "C" const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_glm53_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_ds4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_hy4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_nemochonk_entry(uint32_t);

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

// Thread-local allocation failure hook used exclusively on the calling test thread
// to prove zero heap allocations inside noexcept rollback (Finding 40) and inject
// deterministic host bad_alloc failures (Findings 02, 16, 29, 32, 39).
namespace {
thread_local bool g_forbid_new_on_thread = false;
thread_local int  g_forbidden_new_hits   = 0;
thread_local int  g_fail_new_after       = -1;
thread_local int  g_fail_new_hits        = 0;
thread_local std::size_t        g_last_failed_new_bytes = 0u;
thread_local std::atomic<bool> *g_cancel_on_new_target  = nullptr;
thread_local int                g_cancel_on_new_after   = -1;

struct ScopedFailNewAfter {
    int prev = -1;
    explicit ScopedFailNewAfter(int n) noexcept : prev(g_fail_new_after) {
        g_last_failed_new_bytes = 0u;
        g_fail_new_hits         = 0;
        g_fail_new_after        = n;
    }
    ~ScopedFailNewAfter() noexcept { g_fail_new_after = prev; }
};

struct ScopedCancelOnNewAfter {
    std::atomic<bool> *prev_target = nullptr;
    int                prev_after  = -1;
    ScopedCancelOnNewAfter(std::atomic<bool> *t, int n) noexcept
        : prev_target(g_cancel_on_new_target), prev_after(g_cancel_on_new_after) {
        g_cancel_on_new_target = t;
        g_cancel_on_new_after  = n;
    }
    ~ScopedCancelOnNewAfter() noexcept {
        g_cancel_on_new_target = prev_target;
        g_cancel_on_new_after  = prev_after;
    }
};

struct ScopedCpuPhaseObserver {
    std::function<void(const char *, uint32_t)> fn;
    static void trampoline(const char *phase, uint32_t layer, void *ctx) {
        auto *self = static_cast<ScopedCpuPhaseObserver *>(ctx);
        if (self && self->fn) self->fn(phase, layer);
    }
    explicit ScopedCpuPhaseObserver(std::function<void(const char *, uint32_t)> cb) : fn(std::move(cb)) {
        maya::e2e::cpu_model::set_thread_step_phase_observer(&trampoline, this);
    }
    ~ScopedCpuPhaseObserver() noexcept {
        maya::e2e::cpu_model::set_thread_step_phase_observer(nullptr, nullptr);
    }
};

struct ScopedEnvVar {
    std::string name;
    bool        had_prev = false;
    std::string prev_val;
    static void set_raw(const char *k, const char *v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v != nullptr) setenv(k, v, 1);
        else unsetenv(k);
#endif
    }
    ScopedEnvVar(const char *k, const char *v) : name(k) {
        if (const char *old = std::getenv(k)) {
            had_prev = true;
            prev_val = old;
        }
        set_raw(name.c_str(), v);
    }
    ~ScopedEnvVar() {
        set_raw(name.c_str(), had_prev ? prev_val.c_str() : nullptr);
    }
};
}  // namespace

#ifndef Q4_RUNNER
#if defined(__GNUC__) || defined(__clang__)
#define Q4_TEST_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define Q4_TEST_NOINLINE __declspec(noinline)
#else
#define Q4_TEST_NOINLINE
#endif

Q4_TEST_NOINLINE void *operator new(std::size_t n) {
    if (g_forbid_new_on_thread) {
        ++g_forbidden_new_hits;
        throw std::bad_alloc();
    }
    if (g_cancel_on_new_after >= 0) {
        if (g_cancel_on_new_after == 0) {
            if (g_cancel_on_new_target != nullptr) {
                g_cancel_on_new_target->store(true, std::memory_order_release);
            }
            g_cancel_on_new_after = -1;
        } else {
            --g_cancel_on_new_after;
        }
    }
    if (g_fail_new_after >= 0) {
        if (g_fail_new_after == 0) {
            g_fail_new_after        = -1;
            ++g_fail_new_hits;
            g_last_failed_new_bytes = n;
            throw std::bad_alloc();
        }
        --g_fail_new_after;
    }
    void *p = std::malloc(n == 0u ? 1u : n);
    if (!p) throw std::bad_alloc();
    return p;
}

Q4_TEST_NOINLINE void *operator new[](std::size_t n) { return ::operator new(n); }
Q4_TEST_NOINLINE void operator delete(void *p) noexcept { std::free(p); }
Q4_TEST_NOINLINE void operator delete[](void *p) noexcept { std::free(p); }
Q4_TEST_NOINLINE void operator delete(void *p, std::size_t) noexcept { std::free(p); }
Q4_TEST_NOINLINE void operator delete[](void *p, std::size_t) noexcept { std::free(p); }
#endif

namespace {

// Thread-safe InterruptibleStreamBuf test pipe (Finding 12: pure default-mode serve_session).
class InterruptiblePipeIn final : public maya::exec::InterruptibleStreamBuf {
public:
    void write(const std::string &s) {
        std::lock_guard<std::mutex> lk(mu_);
        buf_ += s;
        waiting_for_more_ = false;
        cv_.notify_all();
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }
    bool wait_drained(int timeout_ms = 2000) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                            [&]() { return (buf_.empty() && waiting_for_more_) || closed_ || woken_; });
    }
    void interrupt_read() noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        woken_ = true;
        cv_.notify_all();
    }
    int sync() override {
        sync_calls.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    std::atomic<int> sync_calls{0};

protected:
    int_type underflow() override {
        std::unique_lock<std::mutex> lk(mu_);
        if (buf_.empty() && !closed_ && !woken_) {
            waiting_for_more_ = true;
            cv_.notify_all();
        }
        cv_.wait(lk, [&]() { return !buf_.empty() || closed_ || woken_; });
        waiting_for_more_ = false;
        if (woken_ || buf_.empty()) return traits_type::eof();
        cur_.clear();
        cur_.swap(buf_);
        setg(cur_.data(), cur_.data(), cur_.data() + cur_.size());
        return traits_type::to_int_type(*gptr());
    }

private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::string             buf_;
    std::string             cur_;
    bool                    waiting_for_more_ = false;
    bool                    closed_ = false;
    bool                    woken_  = false;
};

int g_passed = 0;

void require(bool cond, const std::string &msg) {
    if (!cond) {
        throw std::runtime_error("p5b_state_tx_parallel FAIL: " + msg);
    }
    ++g_passed;
}

bool vec_bit_equal(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x50354201ull;
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

// -----------------------------------------------------------------------------
// Minimal synthetic recipe GGUF fixture for live cpu_model tests
// -----------------------------------------------------------------------------

struct MiniTensor {
    std::string          name;
    std::vector<int64_t> ne;
    std::vector<uint8_t> bytes;
    uint32_t             type = q4::T_F32;
};

MiniTensor make_f32_tensor(const std::string &name, const std::vector<int64_t> &ne) {
    MiniTensor t;
    t.name = name;
    t.ne   = ne;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : name) h = (h ^ c) * 1099511628211ull;
    const bool is_norm = name.find("norm") != std::string::npos;
    const double scale = (ne.size() >= 2 && ne[0] > 0) ? (0.30 / std::sqrt(static_cast<double>(ne[0]))) : 0.05;
    for (int64_t i = 0; i < n; ++i) {
        uint64_t x = h ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 17u);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        const double u = static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
        const float v = is_norm ? static_cast<float>(1.0 + 0.02 * u) : static_cast<float>(scale * u);
        std::memcpy(t.bytes.data() + static_cast<size_t>(i) * 4u, &v, 4u);
    }
    return t;
}

class MiniKv {
public:
    std::vector<uint8_t> buf;
    uint64_t count = 0;
    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); }
    void put_str(const std::string &s) { put_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4u); put_u32(v); ++count; }
    void f32(const std::string &k, float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4u);
        put_str(k); put_u32(6u); put_u32(u); ++count;
    }
    void bool_val(const std::string &k, bool v) {
        put_str(k); put_u32(7u); buf.push_back(v ? 1u : 0u); ++count;
    }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8u); put_str(v); ++count; }
    void u64_arr(const std::string &k, const std::vector<uint64_t> &vals) {
        put_str(k); put_u32(9u); put_u32(10u); put_u64(vals.size());
        for (uint64_t v : vals) put_u64(v);
        ++count;
    }
    void bool_arr(const std::string &k, const std::vector<uint8_t> &vals) {
        put_str(k); put_u32(9u); put_u32(7u); put_u64(vals.size());
        for (uint8_t v : vals) buf.push_back(v ? 1u : 0u);
        ++count;
    }
    void u32_arr(const std::string &k, const std::vector<uint32_t> &vals) {
        put_str(k); put_u32(9u); put_u32(4u); put_u64(vals.size());
        for (uint32_t v : vals) put_u32(v);
        ++count;
    }
    void i32_arr(const std::string &k, const std::vector<int32_t> &vals) {
        put_str(k); put_u32(9u); put_u32(5u); put_u64(vals.size());
        for (int32_t v : vals) put_u32(static_cast<uint32_t>(v));
        ++count;
    }
    void f32_arr(const std::string &k, const std::vector<float> &vals) {
        put_str(k); put_u32(9u); put_u32(6u); put_u64(vals.size());
        for (float v : vals) {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4u);
            put_u32(u);
        }
        ++count;
    }
    void i64_arr(const std::string &k, const std::vector<int64_t> &vals) {
        put_str(k); put_u32(9u); put_u32(11u); put_u64(vals.size());
        for (int64_t v : vals) put_u64(static_cast<uint64_t>(v));
        ++count;
    }
};

void write_mini_gguf(const std::string &path, MiniKv kv, const std::vector<MiniTensor> &tensors) {
    constexpr uint64_t kAlign = 32;
    kv.u32("general.alignment", static_cast<uint32_t>(kAlign));
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); };
    auto push_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); };
    push_u32(0x46554747u);
    push_u32(3u);
    push_u64(tensors.size());
    push_u64(kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());
    uint64_t offset = 0;
    for (const auto &t : tensors) {
        push_u64(t.name.size());
        out.insert(out.end(), t.name.begin(), t.name.end());
        push_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(static_cast<uint64_t>(d));
        push_u32(t.type);
        push_u64(offset);
        offset += (t.bytes.size() + kAlign - 1) / kAlign * kAlign;
    }
    while (out.size() % kAlign) out.push_back(0u);
    for (const auto &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % kAlign) out.push_back(0u);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "open mini gguf for write");
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

constexpr uint32_t kE = 64, kH = 2, kKVH = 1, kROT = 8, kWin = 8, kNE = 4, kNEU = 2, kNFF = 32, kVocab = 64;

void write_mini_recipe_gguf(const std::string &path) {
    const maya::recipe::layer_recipe lrec[4] = {
        {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
        {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
        {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
        {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
    };
    maya::recipe::model_config_view v{};
    v.n_layer = 4; v.n_embd = kE; v.n_head = kH; v.n_kv_head = kKVH; v.head_dim = kE / kH;
    v.n_expert = kNE; v.n_expert_used = kNEU; v.n_ff = kNFF; v.n_shared = kNFF / 2u;
    v.hc_mult = 4; v.n_rot = kROT; v.n_vocab = kVocab; v.window = kWin;
    v.capabilities = maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel;
    v.layers = lrec;

    MiniKv kv;
    kv.str("general.architecture", "nemochonk");
    kv.str("general.name", "tiny-p5b-fixture");
    kv.str("maya.meta_prefix", "nemochonk");
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str("tokenizer.chat_template", "{{ prompt }}");
    kv.u32("nemochonk.vocab_size", kVocab);
    kv.u32("nemochonk.block_count", 4u);
    kv.u32("nemochonk.context_length", 256u);
    kv.u32("nemochonk.embedding_length", kE);
    kv.u32("nemochonk.attention.head_count", kH);
    kv.u32("nemochonk.attention.head_count_kv", kKVH);
    kv.u32("nemochonk.attention.key_length", kE / kH);
    kv.u32("nemochonk.expert_count", kNE);
    kv.u32("nemochonk.expert_used_count", kNEU);
    kv.u32("nemochonk.feed_forward_length", kNFF);
    kv.u32("nemochonk.expert_shared_feed_forward_length", kNFF / 2u);
    kv.u32("nemochonk.hyper_connection.count", 4u);
    kv.u32("nemochonk.rope.dimension_count", kROT);
    kv.u32("nemochonk.attention.sliding_window", kWin);
    kv.str("nemochonk.kv_format", maya::recipe::kv_format_name(lrec[0].kv_format));
    kv.bool_arr("maya.layer_is_recurrent", {1u, 0u, 1u, 0u});
    kv.bool_arr("maya.layer_is_side", {0u, 0u, 0u, 0u});

    std::vector<MiniTensor> tensors;
    for (uint32_t il = 0; il < 4u; ++il) {
        maya::recipe::role_binding list[48];
        const uint32_t n = maya::recipe::collect_layer_bindings(v, il, list, 48);
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<int64_t> dims;
            for (uint32_t d = 0; d < list[i].rank; ++d) dims.push_back(list[i].dims[d]);
            tensors.push_back(make_f32_tensor(list[i].name, dims));
        }
    }
    maya::recipe::role_binding globals[3];
    const uint32_t g = maya::recipe::collect_global_bindings(v, globals, 3);
    for (uint32_t i = 0; i < g; ++i) {
        std::vector<int64_t> dims;
        for (uint32_t d = 0; d < globals[i].rank; ++d) dims.push_back(globals[i].dims[d]);
        tensors.push_back(make_f32_tensor(globals[i].name, dims));
    }
    write_mini_gguf(path, std::move(kv), tensors);
}

void write_mini_ring_gguf_n(const std::string &path, const char *arch, const char *prefix,
                            const maya::recipe::layer_recipe *lrec, uint32_t n_layers,
                            uint32_t caps, uint32_t hc_mult) {
    maya::recipe::model_config_view v{};
    v.n_layer = n_layers; v.n_embd = kE; v.n_head = kH; v.n_kv_head = kKVH; v.head_dim = kE / kH;
    v.n_expert = kNE; v.n_expert_used = kNEU; v.n_ff = kNFF; v.n_shared = kNFF / 2u;
    v.hc_mult = hc_mult; v.n_rot = kROT; v.n_vocab = kVocab; v.window = kWin;
    v.capabilities = caps;
    v.layers = lrec;

    const std::string p = std::string(prefix) + ".";
    MiniKv kv;
    kv.str("general.architecture", arch);
    kv.str("general.name", std::string("tiny-p5b-ring-") + arch);
    kv.str("maya.meta_prefix", prefix);
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.str("tokenizer.chat_template", "{{ prompt }}");
    kv.u32(p + "vocab_size", kVocab);
    kv.u32(p + "block_count", n_layers);
    kv.u32(p + "context_length", 256u);
    kv.u32(p + "embedding_length", kE);
    kv.u32(p + "attention.head_count", kH);
    kv.u32(p + "attention.head_count_kv", kKVH);
    kv.u32(p + "attention.key_length", kE / kH);
    kv.u32(p + "expert_count", kNE);
    kv.u32(p + "expert_used_count", kNEU);
    kv.u32(p + "feed_forward_length", kNFF);
    kv.u32(p + "expert_shared_feed_forward_length", kNFF / 2u);
    kv.u32(p + "hyper_connection.count", hc_mult);
    kv.u32(p + "rope.dimension_count", kROT);
    kv.u32(p + "attention.sliding_window", kWin);
    kv.str(p + "kv_format", maya::recipe::kv_format_name(lrec[0].kv_format));
    std::vector<uint8_t> recr, side;
    for (uint32_t i = 0; i < n_layers; ++i) {
        recr.push_back(lrec[i].mixer == maya::recipe::mixer_kda ? 1u : 0u);
        side.push_back((lrec[i].flags & (maya::recipe::flag_ple | maya::recipe::flag_engram)) != 0 ? 1u : 0u);
    }
    kv.bool_arr("maya.layer_is_recurrent", recr);
    kv.bool_arr("maya.layer_is_side", side);

    std::vector<MiniTensor> tensors;
    for (uint32_t il = 0; il < n_layers; ++il) {
        maya::recipe::role_binding list[48];
        const uint32_t n = maya::recipe::collect_layer_bindings(v, il, list, 48);
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<int64_t> dims;
            for (uint32_t d = 0; d < list[i].rank; ++d) dims.push_back(list[i].dims[d]);
            tensors.push_back(make_f32_tensor(list[i].name, dims));
        }
    }
    maya::recipe::role_binding globals[3];
    const uint32_t g = maya::recipe::collect_global_bindings(v, globals, 3);
    for (uint32_t i = 0; i < g; ++i) {
        std::vector<int64_t> dims;
        for (uint32_t d = 0; d < globals[i].rank; ++d) dims.push_back(globals[i].dims[d]);
        tensors.push_back(make_f32_tensor(globals[i].name, dims));
    }
    write_mini_gguf(path, std::move(kv), tensors);
}

void write_mini_ring_gguf(const std::string &path, const char *arch, const char *prefix,
                          const maya::recipe::layer_recipe lrec[4], uint32_t caps, uint32_t hc_mult) {
    write_mini_ring_gguf_n(path, arch, prefix, lrec, 4u, caps, hc_mult);
}

void write_mini_ik2_gguf_ex(const std::string &path, uint32_t KVH, uint32_t n_layers = 4u) {
    const uint32_t n_logical = n_layers, n_phys = n_layers;
    const uint32_t E = 64u, H = 4u, HD = 32u, Q = H * HD, KV = KVH * HD, NE = 4u, NEU = 2u, FF = 32u, V = 64u;
    const uint32_t win = 6u, rel_len = 4u, rel_ext = 6u, taps = 4u;

    MiniKv kv;
    kv.str("general.architecture", "inkling2");
    kv.str("general.name", "tiny-p5b-ik2");
    kv.u32("inkling2.block_count", n_logical);
    kv.u32("inkling2.context_length", 256u);
    kv.u32("inkling2.embedding_length", E);
    kv.u32_arr("inkling2.attention.head_count", std::vector<uint32_t>(n_logical, H));
    kv.u32_arr("inkling2.attention.head_count_kv", std::vector<uint32_t>(n_logical, KVH));
    kv.u32("inkling2.attention.key_length", HD);
    kv.u32("inkling2.attention.value_length", HD);
    kv.u32("inkling2.attention.sliding_window", win);
    std::vector<uint8_t> swa_pat(n_logical, 1u);
    if (n_logical >= 4u) swa_pat[n_logical - 1u] = 0u;
    kv.bool_arr("inkling2.attention.sliding_window_pattern", swa_pat);
    kv.f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.f32("inkling2.attention.qk_clip", 22.6274166f);
    kv.f32("inkling2.attention.relative_clip", 8.0f);
    kv.u32("inkling2.attention.relative_extent", rel_ext);
    kv.u32("inkling2.attention.relative_length", rel_len);
    kv.u32("inkling2.attn_res.block_size", n_logical >= 4u ? 4u : 1u);
    kv.u32("inkling2.shortconv.l_cache", taps);
    kv.u32("inkling2.expert_count", NE);
    kv.u32("inkling2.expert_used_count", NEU);
    kv.u32("inkling2.feed_forward_length", FF);
    kv.u32("inkling2.expert_feed_forward_length", FF);
    kv.f32("inkling2.expert_weights_scale", 8.0f);
    kv.f32("inkling2.activation.situ_beta", 4.0f);
    kv.f32("inkling2.activation.situ_linear_beta", 25.0f);
    kv.f32("inkling2.final_logit_softcapping", 30.0f);
    kv.u32("inkling2.vocab_size", V);
    kv.str("inkling2.kv_format", "f16");

    std::vector<MiniTensor> ts;
    ts.push_back(make_f32_tensor("token_embd.weight", {E, V}));
    ts.push_back(make_f32_tensor("token_embd_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output.weight", {E, V}));
    ts.push_back(make_f32_tensor("output_res_query.weight", {E}));
    for (uint32_t b = 0; b < n_phys; ++b) {
        const std::string bp = "blk." + std::to_string(b) + ".";
        const bool is_full = (n_phys >= 4u && b == n_phys - 1u);
        if (!is_full) {
            ts.push_back(make_f32_tensor(bp + "attn_norm.weight", {E}));
            if (b > 0u) ts.push_back(make_f32_tensor(bp + "attn_res_query.weight", {E}));
        } else {
            ts.push_back(make_f32_tensor(bp + "attn_q_inp_norm.weight", {E}));
            ts.push_back(make_f32_tensor(bp + "attn_k_inp_norm.weight", {E}));
            ts.push_back(make_f32_tensor(bp + "attn_v_inp_norm.weight", {E}));
            ts.push_back(make_f32_tensor(bp + "attn_k_conv_proj.weight", {E, KVH * taps}));
            ts.push_back(make_f32_tensor(bp + "attn_v_conv_proj.weight", {E, KVH * taps}));
            ts.push_back(make_f32_tensor(bp + "attn_res_query.weight", {E, 3}));
        }
        ts.push_back(make_f32_tensor(bp + "ffn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(bp + "attn_q.weight", {E, Q}));
        ts.push_back(make_f32_tensor(bp + "attn_k.weight", {E, KV}));
        ts.push_back(make_f32_tensor(bp + "attn_v.weight", {E, KV}));
        ts.push_back(make_f32_tensor(bp + "attn_output.weight", {Q, E}));
        ts.push_back(make_f32_tensor(bp + "attn_gate.weight", {E, Q}));
        ts.push_back(make_f32_tensor(bp + "attn_k_conv.weight", {taps, KV}));
        ts.push_back(make_f32_tensor(bp + "attn_v_conv.weight", {taps, KV}));
        ts.push_back(make_f32_tensor(bp + "attn_post_conv.weight", {taps, E}));
        ts.push_back(make_f32_tensor(bp + "ffn_post_conv.weight", {taps, E}));
        ts.push_back(make_f32_tensor(bp + "attn_q_clip.weight", {HD, H}));
        ts.push_back(make_f32_tensor(bp + "attn_rel.weight", {E, H * rel_len}));
        ts.push_back(make_f32_tensor(bp + "attn_rel_bias.weight", {rel_len, rel_ext}));
        ts.push_back(make_f32_tensor(bp + "attn_rel_clip.weight", {rel_len, H}));
        ts.push_back(make_f32_tensor(bp + "attn_sink_proj.weight", {E, H}));
        ts.push_back(make_f32_tensor(bp + "ffn_res_query.weight", {E}));
        ts.push_back(make_f32_tensor(bp + "ffn_gate_inp.weight", {E, NE}));
        ts.push_back(make_f32_tensor(bp + "exp_probs_b.bias", {NE}));
        ts.push_back(make_f32_tensor(bp + "ffn_gate_up_exps.weight", {E, 2 * FF, NE}));
        ts.push_back(make_f32_tensor(bp + "ffn_down_exps.weight", {FF, E, NE}));
    }
    write_mini_gguf(path, std::move(kv), ts);
}

void write_mini_ik2_gguf(const std::string &path) {
    write_mini_ik2_gguf_ex(path, /*KVH=*/2u);
}

void write_mini_ds4_gguf(const std::string &path) {
    const uint32_t NL = 6u, E = 64u, H = 4u, HD = 32u, QR = 32u, OL = 16u, OG = 2u, WIN = 4u, ROT = 16u;
    const uint32_t IH = 4u, ID = 32u, TOPK = 4u, CBLK = 2u, CSRC = 4u, CTOPK = 2u;
    const uint32_t NE = 4u, NEU = 2u, FF = 32u, HC = 4u, V = 64u;
    const uint32_t EG_NGRAM = 4u, EG_HEADS = 2u, EG_HD = 32u, EG_COLS = (EG_NGRAM - 1u) * EG_HEADS, EG_ROWS = 64u;

    MiniKv kv;
    kv.str("general.architecture", "deepseek41");
    kv.str("general.name", "tiny-p5b-ds4");
    kv.u32("deepseek41.block_count", NL);
    kv.u32("deepseek41.context_length", 256u);
    kv.u32("deepseek41.embedding_length", E);
    kv.u32("deepseek41.attention.head_count", H);
    kv.u32("deepseek41.attention.head_count_kv", 1u);
    kv.u32("deepseek41.attention.key_length", HD);
    kv.u32("deepseek41.attention.q_lora_rank", QR);
    kv.u32("deepseek41.attention.output_lora_rank", OL);
    kv.u32("deepseek41.attention.output_group_count", OG);
    kv.u32("deepseek41.attention.sliding_window", WIN);
    kv.f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    kv.u32_arr("deepseek41.attention.compress_ratios", {0u, 0u, 2u, 2u, 1u, 1u});
    kv.u32_arr("deepseek41.attention.kv_source_layers", {2u, 4u});
    kv.u32("deepseek41.attention.indexer.head_count", IH);
    kv.u32("deepseek41.attention.indexer.key_length", ID);
    kv.u32("deepseek41.attention.indexer.top_k", TOPK);
    kv.u32_arr("deepseek41.attention.indexer.source_layers", {2u, 4u, 5u});
    kv.u32("deepseek41.attention.indexer.candidate_source_layer", CSRC);
    kv.u32("deepseek41.attention.indexer.candidate_top_k_blocks", CTOPK);
    kv.u32("deepseek41.attention.indexer.candidate_block_size", CBLK);
    kv.u32("deepseek41.rope.dimension_count", ROT);
    kv.f32("deepseek41.rope.freq_base", 10000.0f);
    kv.str("deepseek41.rope.scaling.type", "yarn");
    kv.f32("deepseek41.rope.scaling.factor", 16.0f);
    kv.u32("deepseek41.rope.scaling.original_context_length", 65536u);
    kv.f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0f);
    kv.f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0f);
    kv.u32("deepseek41.expert_count", NE);
    kv.u32("deepseek41.expert_used_count", NEU);
    kv.u32("deepseek41.expert_feed_forward_length", FF);
    kv.f32("deepseek41.expert_weights_scale", 1.5f);
    kv.f32_arr("deepseek41.swiglu_clamp_exp", std::vector<float>(NL, 10.0f));
    kv.u32("deepseek41.hyper_connection.count", HC);
    kv.u32("deepseek41.hyper_connection.sinkhorn_iterations", 20u);
    kv.f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    kv.u32_arr("deepseek41.engram.layers", {1u});
    kv.u32("deepseek41.engram.max_ngram_size", EG_NGRAM);
    kv.u32("deepseek41.engram.head_count", EG_HEADS);
    kv.u32("deepseek41.engram.head_dim", EG_HD);
    kv.u32("deepseek41.engram.pad_token_id", 2u);
    std::vector<int32_t> tok_map(V);
    for (uint32_t i = 0; i < V; ++i) tok_map[i] = static_cast<int32_t>(i);
    kv.i32_arr("deepseek41.engram.token_map", tok_map);
    kv.i64_arr("deepseek41.engram.multipliers", {1315423911ll, 2654435761ll, 2246822519ll, 3266489917ll});
    kv.i64_arr("deepseek41.engram.primes", {17ll, 19ll, 17ll, 19ll, 17ll, 19ll});
    kv.i64_arr("deepseek41.engram.offsets", {0ll, 19ll, 38ll, 57ll, 76ll, 95ll});
    kv.u32("deepseek41.vocab_size", V);

    std::vector<MiniTensor> ts;
    const int64_t HC_OUT = static_cast<int64_t>(HC * HC + 2u * HC);
    ts.push_back(make_f32_tensor("token_embd.weight", {E, V}));
    ts.push_back(make_f32_tensor("output_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output.weight", {E, V}));
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {static_cast<int64_t>(HC * E), HC_OUT}));
        ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {HC_OUT}));
        ts.push_back(make_f32_tensor(p + "hc_attn_scale.weight", {3}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {static_cast<int64_t>(HC * E), HC_OUT}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {HC_OUT}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_scale.weight", {3}));
        ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QR}));
        ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
        ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, static_cast<int64_t>(H * HD)}));
        ts.push_back(make_f32_tensor(p + "attn_kv.weight", {E, HD}));
        ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {HD}));
        ts.push_back(make_f32_tensor(p + "attn_sinks.weight", {H}));
        ts.push_back(make_f32_tensor(p + "attn_output_a.weight",
                                     {static_cast<int64_t>((H / OG) * HD), static_cast<int64_t>(OG * OL)}));
        ts.push_back(make_f32_tensor(p + "attn_output_b.weight", {static_cast<int64_t>(OG * OL), E}));
        if (il == 2u || il == 4u) {
            ts.push_back(make_f32_tensor(p + "attn_compressor_norm.weight", {HD}));
            ts.push_back(make_f32_tensor(p + "attn_compressor_kv.weight", {E, HD}));
            if (il == 2u) ts.push_back(make_f32_tensor(p + "attn_compressor_gate.weight", {E, HD}));
            ts.push_back(make_f32_tensor(p + "indexer.k_norm.weight", {ID}));
            ts.push_back(make_f32_tensor(p + "indexer.attn_k.weight", {HD, ID}));
        }
        if (il == 2u || il == 4u || il == 5u) {
            ts.push_back(make_f32_tensor(p + "indexer.proj.weight", {E, IH}));
            ts.push_back(make_f32_tensor(p + "indexer.attn_q_b.weight", {QR, static_cast<int64_t>(IH * ID)}));
        }
        if (il == 1u) {
            ts.push_back(make_f32_tensor(p + "engram_kv.weight",
                                         {static_cast<int64_t>(EG_COLS * EG_HD), static_cast<int64_t>((HC + 1u) * E)}));
            ts.push_back(make_f32_tensor(p + "engram_gate.weight", {E, HC}));
            ts.push_back(make_f32_tensor(p + "engram_embd.weight", {EG_HD, EG_ROWS}));
        }
        ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, NE}));
        ts.push_back(make_f32_tensor(p + "exp_probs_b.bias", {NE}));
        ts.push_back(make_f32_tensor(p + "exp_probs_b_vl.bias", {NE}));
        ts.push_back(make_f32_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}));
        ts.push_back(make_f32_tensor(p + "ffn_up_exps.weight", {E, FF, NE}));
        ts.push_back(make_f32_tensor(p + "ffn_down_exps.weight", {FF, E, NE}));
        ts.push_back(make_f32_tensor(p + "ffn_gate_shexp.weight", {E, FF}));
        ts.push_back(make_f32_tensor(p + "ffn_up_shexp.weight", {E, FF}));
        ts.push_back(make_f32_tensor(p + "ffn_down_shexp.weight", {FF, E}));
    }
    write_mini_gguf(path, std::move(kv), ts);
}

void write_mini_nc_real_gguf_ex(const std::string &path, const std::string &pat) {
    const uint32_t NL = static_cast<uint32_t>(pat.size());
    const uint32_t E = 64, FF = 128, H = 4, KVH = 1, HD = 32, Q_DIM = H * HD, KV_DIM = KVH * HD;
    const uint32_t G_NH = 4, G_QKD = 16, G_VD = 16, G_HH = 2, G_CK = 4;
    const uint32_t G_QK = G_NH * G_QKD, G_V = G_NH * G_VD;
    const uint32_t D_IH = 4, D_ID = 32, WR = 2, V = 64;
    MiniKv kv;
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", NL);
    kv.u32("nemochonk.context_length", 512u);
    kv.u32("nemochonk.embedding_length", E);
    kv.u32("nemochonk.feed_forward_length", FF);
    kv.u32("nemochonk.attention.head_count", H);
    kv.u32("nemochonk.attention.head_count_kv", KVH);
    kv.u32("nemochonk.attention.key_length", HD);
    kv.u32("nemochonk.attention.value_length", HD);
    kv.f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("nemochonk.vocab_size", V);
    kv.str("nemochonk.nope", "nope");
    kv.str("nemochonk.hybrid_layer_pattern", pat);
    kv.str("nemochonk.params_json",
           "{\"gdp\":{\"n_qk_heads\":4,\"n_v_heads\":4,\"qk_head_dim\":16,\"v_head_dim\":16,"
           "\"num_householder\":2,\"conv_kernel_size\":4},"
           "\"dsa\":{\"n_heads\":4,\"head_dim\":32,\"topk\":4,\"fp8_kv_cache\":false},"
           "\"wide_residual\":{\"num_residuals\":2},\"mtp\":{\"depth\":0,\"n_layers\":0}}");
    std::vector<MiniTensor> ts;
    ts.push_back(make_f32_tensor("tok_embeddings.weight", {E, V}));
    ts.push_back(make_f32_tensor("norm.weight", {E}));
    ts.push_back(make_f32_tensor("output.weight", {E, V}));
    ts.push_back(make_f32_tensor("wide_residual_readout.read_logit", {WR}));
    auto add_conn = [&](const std::string &cp) {
        ts.push_back(make_f32_tensor(cp + ".reader.read_logit", {WR}));
        ts.push_back(make_f32_tensor(cp + ".writer.discount.retention_logit", {WR}));
        ts.push_back(make_f32_tensor(cp + ".writer.write_logit", {WR}));
    };
    for (uint32_t il = 0u; il < NL; ++il) {
        const std::string p = "layers." + std::to_string(il) + ".";
        ts.push_back(make_f32_tensor(p + "attention_norm.weight", {E}));
        add_conn(p + "attention_connection");
        if (pat[il] == 'M') {
            ts.push_back(make_f32_tensor(p + "attention.wq.weight", {E, G_QK}));
            ts.push_back(make_f32_tensor(p + "attention.wk.weight", {E, G_HH * G_QK}));
            ts.push_back(make_f32_tensor(p + "attention.wv.weight", {E, G_HH * G_V}));
            ts.push_back(make_f32_tensor(p + "attention.q_conv1d.weight", {G_CK, G_QK}));
            ts.push_back(make_f32_tensor(p + "attention.k_conv1d.weight", {G_CK, G_HH * G_QK}));
            ts.push_back(make_f32_tensor(p + "attention.v_conv1d.weight", {G_CK, G_HH * G_V}));
            ts.push_back(make_f32_tensor(p + "attention.w_decay.weight", {E, G_NH}));
            ts.push_back(make_f32_tensor(p + "attention.w_beta.weight", {E, G_HH * G_NH}));
            ts.push_back(make_f32_tensor(p + "attention.decay.A_log", {G_NH}));
            ts.push_back(make_f32_tensor(p + "attention.decay.dt_bias", {G_NH}));
            ts.push_back(make_f32_tensor(p + "attention.wo_gate.weight", {E, G_V}));
            ts.push_back(make_f32_tensor(p + "attention.o_norm.weight", {G_V}));
            ts.push_back(make_f32_tensor(p + "attention.wo.weight", {G_V, E}));
        } else {
            ts.push_back(make_f32_tensor(p + "attention.wq.weight", {E, Q_DIM}));
            ts.push_back(make_f32_tensor(p + "attention.wk.weight", {E, KV_DIM}));
            ts.push_back(make_f32_tensor(p + "attention.wv.weight", {E, KV_DIM}));
            ts.push_back(make_f32_tensor(p + "attention.wo.weight", {Q_DIM, E}));
            ts.push_back(make_f32_tensor(p + "attention.indexer.q_input_norm.weight", {E}));
            ts.push_back(make_f32_tensor(p + "attention.indexer.q_input_norm.bias", {E}));
            ts.push_back(make_f32_tensor(p + "attention.indexer.k_norm.weight", {D_ID}));
            ts.push_back(make_f32_tensor(p + "attention.indexer.k_norm.bias", {D_ID}));
            ts.push_back(make_f32_tensor(p + "attention.indexer.wq_b.weight", {E, D_IH * D_ID}));
            ts.push_back(make_f32_tensor(p + "attention.indexer.wk.weight", {E, D_ID}));
            ts.push_back(make_f32_tensor(p + "attention.indexer.weights_proj.weight", {E, D_IH}));
        }
    }
    write_mini_gguf(path, std::move(kv), ts);
}

void write_mini_nc_real_gguf(const std::string &path) {
    write_mini_nc_real_gguf_ex(path, "M*");
}

void write_mini_glm53_real_gguf(const std::string &path) {
    const uint32_t NL = 2, LEAD = 2, E = 64, H = 4, KDA_D = 32, DI = H * KDA_D, CK = 4;
    const uint32_t QL = 32, KVR = 64, MK = 32, MV = 32, IH = 4, ID = 32, KPOOL = 2, TOPK = 4;
    const uint32_t NE = 4, NEU = 2, FF_DENSE = 96, FF = 64, HC = 4, V = 64;
    MiniKv kv;
    kv.str("general.architecture", "glm5-next");
    kv.u32("glm5-next.block_count", NL);
    kv.u32("glm5-next.context_length", 512u);
    kv.u32("glm5-next.embedding_length", E);
    kv.u32("glm5-next.feed_forward_length", FF_DENSE);
    kv.u32("glm5-next.leading_dense_block_count", LEAD);
    kv.u32("glm5-next.attention.head_count", H);
    kv.u32_arr("glm5-next.attention.head_count_kv", {0u, 1u});
    kv.u32("glm5-next.attention.key_length_mla", MK);
    kv.u32("glm5-next.attention.value_length_mla", MV);
    kv.u32("glm5-next.attention.q_lora_rank", QL);
    kv.u32("glm5-next.attention.kv_lora_rank", KVR);
    kv.f32("glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("glm5-next.attention.indexer.head_count", IH);
    kv.u32("glm5-next.attention.indexer.key_length", ID);
    kv.u32("glm5-next.attention.indexer.kpool", KPOOL);
    kv.u32("glm5-next.attention.indexer.top_k", TOPK);
    kv.bool_val("glm5-next.attention.indexer.select_tail", true);
    kv.u32("glm5-next.kda.head_dim", KDA_D);
    kv.f32("glm5-next.kda.gate_lower_bound", -5.0f);
    kv.u32("glm5-next.ssm.conv_kernel", CK);
    kv.u32("glm5-next.hyper_connection.count", HC);
    kv.f32("glm5-next.hyper_connection.epsilon", 1e-6f);
    kv.u32("glm5-next.hyper_connection.sinkhorn_iterations", 4u);
    kv.u32("glm5-next.expert_count", NE);
    kv.u32("glm5-next.expert_used_count", NEU);
    kv.u32("glm5-next.expert_feed_forward_length", FF);
    kv.u32("glm5-next.expert_shared_feed_forward_length", FF);
    kv.f32("glm5-next.expert_weights_scale", 2.5f);
    kv.bool_val("glm5-next.expert_weights_norm", true);
    kv.f32_arr("glm5-next.swiglu_clamp_exp", {10.0f, 10.0f});
    kv.f32_arr("glm5-next.swiglu_clamp_shexp", {10.0f, 10.0f});
    kv.u32("glm5-next.nextn_predict_layers", 0u);
    kv.u32("glm5-next.rope.dimension_count", 0u);
    kv.u32("glm5-next.vocab_size", V);

    auto make_const_f32 = [](const std::string &name, std::vector<int64_t> ne, float val) {
        MiniTensor t;
        t.name = name;
        t.ne = std::move(ne);
        int64_t n = 1;
        for (int64_t d : t.ne) n *= d;
        t.bytes.resize(static_cast<size_t>(n) * 4u);
        for (int64_t i = 0; i < n; ++i) std::memcpy(t.bytes.data() + i * 4, &val, 4u);
        return t;
    };
    std::vector<MiniTensor> ts;
    ts.push_back(make_f32_tensor("token_embd.weight", {E, V}));
    ts.push_back(make_f32_tensor("output_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output.weight", {E, V}));
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {E * HC, HC * HC + 2 * HC}));
        ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {HC * HC + 2 * HC}));
        ts.push_back(make_const_f32(p + "hc_attn_scale.weight", {3}, 0.25f));
        ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {E * HC, HC * HC + 2 * HC}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {HC * HC + 2 * HC}));
        ts.push_back(make_const_f32(p + "hc_ffn_scale.weight", {3}, 0.25f));
        if (il == 0u) {
            ts.push_back(make_f32_tensor(p + "attn_q.weight", {E, DI}));
            ts.push_back(make_f32_tensor(p + "attn_k.weight", {E, DI}));
            ts.push_back(make_f32_tensor(p + "attn_v.weight", {E, DI}));
            ts.push_back(make_f32_tensor(p + "attn_output.weight", {DI, E}));
            ts.push_back(make_f32_tensor(p + "ssm_conv1d_q.weight", {CK, 1, DI}));
            ts.push_back(make_f32_tensor(p + "ssm_conv1d_k.weight", {CK, 1, DI}));
            ts.push_back(make_f32_tensor(p + "ssm_conv1d_v.weight", {CK, 1, DI}));
            ts.push_back(make_f32_tensor(p + "ssm_f_a.weight", {E, KDA_D}));
            ts.push_back(make_f32_tensor(p + "ssm_f_b.weight", {KDA_D, DI}));
            ts.push_back(make_f32_tensor(p + "ssm_beta.weight", {E, H}));
            ts.push_back(make_const_f32(p + "ssm_a", {H}, -0.6f));
            ts.push_back(make_f32_tensor(p + "ssm_dt.bias", {DI}));
            ts.push_back(make_f32_tensor(p + "ssm_g_a.weight", {E, KDA_D}));
            ts.push_back(make_f32_tensor(p + "ssm_g_b.weight", {KDA_D, DI}));
            ts.push_back(make_f32_tensor(p + "ssm_norm.weight", {KDA_D}));
        } else {
            ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QL}));
            ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QL}));
            ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QL, H * MK}));
            ts.push_back(make_f32_tensor(p + "attn_kv_a_mqa.weight", {E, KVR}));
            ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KVR}));
            ts.push_back(make_f32_tensor(p + "attn_k_b.weight", {MK, KVR, H}));
            ts.push_back(make_f32_tensor(p + "attn_v_b.weight", {KVR, MV, H}));
            ts.push_back(make_f32_tensor(p + "attn_output.weight", {H * MV, E}));
            ts.push_back(make_f32_tensor(p + "indexer.k_norm.weight", {ID}));
            ts.push_back(make_f32_tensor(p + "indexer.k_norm.bias", {ID}));
            ts.push_back(make_f32_tensor(p + "indexer.proj.weight", {E, IH}));
            ts.push_back(make_f32_tensor(p + "indexer.attn_k.weight", {E, ID}));
            ts.push_back(make_f32_tensor(p + "indexer.attn_q_b.weight", {QL, IH * ID}));
            ts.push_back(make_f32_tensor(p + "indexer_compressor_gate.weight", {E, ID}));
            ts.push_back(make_f32_tensor(p + "indexer_compressor_ape.weight", {ID, KPOOL}));
        }
        ts.push_back(make_f32_tensor(p + "ffn_gate.weight", {E, FF_DENSE}));
        ts.push_back(make_f32_tensor(p + "ffn_up.weight", {E, FF_DENSE}));
        ts.push_back(make_f32_tensor(p + "ffn_down.weight", {FF_DENSE, E}));
    }
    write_mini_gguf(path, std::move(kv), ts);
}

void write_mini_hy4_real_gguf(const std::string &path) {
    const uint32_t NL = 2, E = 64, V = 64, NFF = 128, NE = 4, NEU = 2, FFE = 64, NLAT = 32;
    const uint32_t QR = 32, KL = 32, KM = 24, VM = 16, R = 8, NOPE = KM - R, KR = KL + R;
    const uint32_t IH = 4, ID = 16, KP = 2, TOPK = 4, N_SWA = 4, HC = 4;
    const uint32_t EG_NGRAM = 3, EG_HEADS = 2, EG_COLS = 4, EG_DIM = 16, EG_ROWS = 128;
    const std::vector<uint32_t> heads = {4u, 4u};
    const std::vector<uint8_t> swa = {0u, 1u};
    const std::vector<uint8_t> ix = {1u, 0u};

    MiniKv kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.block_count", NL);
    kv.u32("hy_v4_flash.context_length", 512u);
    kv.u32("hy_v4_flash.embedding_length", E);
    kv.u32("hy_v4_flash.vocab_size", V);
    kv.u32("hy_v4_flash.feed_forward_length", NFF);
    kv.u32("hy_v4_flash.leading_dense_block_count", NL);
    kv.u32("hy_v4_flash.expert_count", NE);
    kv.u32("hy_v4_flash.expert_used_count", NEU);
    kv.u32("hy_v4_flash.expert_feed_forward_length", FFE);
    kv.u32("hy_v4_flash.expert_shared_count", 1u);
    kv.u32("hy_v4_flash.expert_latent_length", NLAT);
    kv.f32("hy_v4_flash.expert_weights_scale", 3.998f);
    kv.bool_val("hy_v4_flash.expert_weights_norm", true);
    kv.u32("hy_v4_flash.expert_gating_func", 2u);
    kv.f32_arr("hy_v4_flash.swiglu_clamp_exp", {10.0f, 10.0f});
    kv.f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("hy_v4_flash.attention.q_lora_rank", QR);
    kv.u32("hy_v4_flash.attention.kv_lora_rank", KL);
    kv.u32("hy_v4_flash.attention.key_length_mla", KM);
    kv.u32("hy_v4_flash.attention.value_length_mla", VM);
    kv.u32("hy_v4_flash.rope.dimension_count", R);
    kv.f32("hy_v4_flash.rope.freq_base", 10000000.0f);
    kv.f32("hy_v4_flash.rope.freq_base_swa", 10000.0f);
    kv.u32("hy_v4_flash.attention.sliding_window", N_SWA);
    kv.u32_arr("hy_v4_flash.attention.head_count", heads);
    kv.u32("hy_v4_flash.attention.head_count_kv", 1u);
    kv.bool_arr("hy_v4_flash.attention.sliding_window_pattern", swa);
    kv.bool_arr("hy_v4_flash.attention.indexer.types", ix);
    kv.u32("hy_v4_flash.attention.indexer.head_count", IH);
    kv.u32("hy_v4_flash.attention.indexer.key_length", ID);
    kv.u32("hy_v4_flash.attention.indexer.top_k", TOPK);
    kv.u32("hy_v4_flash.attention.indexer.kpool", KP);
    kv.bool_val("hy_v4_flash.attention.indexer.kpool_select_tail", true);
    kv.u32("hy_v4_flash.hyper_connection.count", HC);
    kv.f32("hy_v4_flash.hyper_connection.epsilon", 1e-6f);
    kv.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);
    kv.i32_arr("hy_v4_flash.ple.layers", {1});
    kv.u32("hy_v4_flash.ple.ngram_size", EG_NGRAM);
    kv.u32("hy_v4_flash.ple.heads_per_ngram", EG_HEADS);
    kv.u32("hy_v4_flash.embedding_length_per_layer_input", EG_DIM);
    kv.u64_arr("hy_v4_flash.ple.layer_multipliers", {1315423911ull, 2654435761ull, 2246822519ull});
    kv.u64_arr("hy_v4_flash.ple.head_vocab_sizes", {29ull, 31ull, 29ull, 31ull});
    kv.u64_arr("hy_v4_flash.ple.head_offsets", {0ull, 32ull, 64ull, 96ull});
    std::vector<int32_t> tm(V);
    for (uint32_t i = 0; i < V; ++i) tm[i] = (i == 0u) ? -1 : static_cast<int32_t>(i);
    kv.i32_arr("hy_v4_flash.engram.token_map", tm);
    kv.u32("hy_v4_flash.engram.pad_token_id", 1u);

    std::vector<MiniTensor> ts;
    ts.push_back(make_f32_tensor("token_embd.weight", {E, V}));
    ts.push_back(make_f32_tensor("output.weight", {E, V}));
    ts.push_back(make_f32_tensor("output_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output_hc_fn.weight", {HC * E, HC}));
    ts.push_back(make_f32_tensor("output_hc_base.weight", {HC}));
    ts.push_back(make_f32_tensor("output_hc_scale.weight", {1}));
    {
        MiniTensor pt;
        pt.name = "per_layer_token_embd.weight";
        pt.ne   = {EG_DIM, EG_ROWS};
        pt.type = q4::T_F8_E4M3;
        pt.bytes.assign(static_cast<size_t>(EG_DIM) * EG_ROWS, 0x38u);  // ~1.0 in E4M3
        ts.push_back(std::move(pt));
    }
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t Hl = heads[il];
        ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {HC * E, 2 * HC}));
        ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {2 * HC}));
        ts.push_back(make_f32_tensor(p + "hc_attn_scale.weight", {2}));
        ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "post_attention_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {HC * E, 2 * HC}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {2 * HC}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_scale.weight", {2}));
        ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QR}));
        ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
        ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, Hl * KM}));
        ts.push_back(make_f32_tensor(p + "attn_kv_a_mqa.weight", {E, KR}));
        ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KL}));
        ts.push_back(make_f32_tensor(p + "attn_k_b.weight", {NOPE, KL, Hl}));
        ts.push_back(make_f32_tensor(p + "attn_v_b.weight", {KL, VM, Hl}));
        ts.push_back(make_f32_tensor(p + "attn_gate.weight", {E, Hl * VM}));
        ts.push_back(make_f32_tensor(p + "attn_sinks.weight", {Hl}));
        ts.push_back(make_f32_tensor(p + "attn_output.weight", {Hl * VM, E}));
        if (ix[il]) {
            ts.push_back(make_f32_tensor(p + "indexer.attn_k.weight", {E, ID}));
            ts.push_back(make_f32_tensor(p + "indexer.k_norm.weight", {ID}));
            ts.push_back(make_f32_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}));
            ts.push_back(make_f32_tensor(p + "indexer.proj.weight", {E, IH}));
            ts.push_back(make_f32_tensor(p + "indexer_compressor_value.weight", {ID, ID}));
            ts.push_back(make_f32_tensor(p + "indexer_compressor_gate.weight", {ID, ID}));
            ts.push_back(make_f32_tensor(p + "indexer_compressor_ape.weight", {ID, KP}));
            ts.push_back(make_f32_tensor(p + "indexer_compressor_norm.weight", {ID}));
        }
        if (il == 1u) {
            ts.push_back(make_f32_tensor(p + "engram_kv.weight", {EG_COLS * EG_DIM, (HC + 1) * E}));
            ts.push_back(make_f32_tensor(p + "engram_kv_b.weight", {E, HC + 1}));
            ts.push_back(make_f32_tensor(p + "engram_gate.weight", {E, HC}));
            ts.push_back(make_f32_tensor(p + "engram_lookup_norm.weight", {EG_DIM, EG_COLS}));
            ts.push_back(make_f32_tensor(p + "engram_hc_scale.weight", {E, HC}));
            ts.push_back(make_f32_tensor(p + "engram_pre_gamma.weight", {E}));
        }
        ts.push_back(make_f32_tensor(p + "ffn_gate.weight", {E, NFF}));
        ts.push_back(make_f32_tensor(p + "ffn_up.weight", {E, NFF}));
        ts.push_back(make_f32_tensor(p + "ffn_down.weight", {NFF, E}));
    }
    write_mini_gguf(path, std::move(kv), ts);
}

// Finding 52: 3-layer Hy4 GGUF with 2 contiguous local Engram modules (layers 1 and 2):
// module 0 (layer 1) maps rows in [0..127] and module 1 (layer 2) maps rows in [128..255]
// out of EG_ROWS=256. Paired with a sidecar engram-scales.bf16 truncated to 256 bytes (128
// BF16 entries) after preload, stage 0 succeeds while stage 1 fails with a short read inside
// the async worker thread while the consumer processes stage 0!
void write_mini_hy4_2eg_failing_second_gguf(const std::string &path) {
    const uint32_t NL = 3, E = 64, V = 64, NFF = 128, NE = 4, NEU = 2, FFE = 64, NLAT = 32;
    const uint32_t QR = 32, KL = 32, KM = 24, VM = 16, R = 8, NOPE = KM - R, KR = KL + R;
    const uint32_t IH = 4, ID = 16, KP = 2, TOPK = 4, N_SWA = 4, HC = 4;
    const uint32_t EG_NGRAM = 3, EG_HEADS = 2, EG_COLS = 4, EG_DIM = 16, EG_ROWS = 256;
    const std::vector<uint32_t> heads = {4u, 4u, 4u};
    const std::vector<uint8_t> swa = {0u, 1u, 0u};
    const std::vector<uint8_t> ix = {1u, 0u, 0u};

    MiniKv kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.block_count", NL);
    kv.u32("hy_v4_flash.context_length", 512u);
    kv.u32("hy_v4_flash.embedding_length", E);
    kv.u32("hy_v4_flash.vocab_size", V);
    kv.u32("hy_v4_flash.feed_forward_length", NFF);
    kv.u32("hy_v4_flash.leading_dense_block_count", NL);
    kv.u32("hy_v4_flash.expert_count", NE);
    kv.u32("hy_v4_flash.expert_used_count", NEU);
    kv.u32("hy_v4_flash.expert_feed_forward_length", FFE);
    kv.u32("hy_v4_flash.expert_shared_count", 1u);
    kv.u32("hy_v4_flash.expert_latent_length", NLAT);
    kv.f32("hy_v4_flash.expert_weights_scale", 3.998f);
    kv.bool_val("hy_v4_flash.expert_weights_norm", true);
    kv.u32("hy_v4_flash.expert_gating_func", 2u);
    kv.f32_arr("hy_v4_flash.swiglu_clamp_exp", {10.0f, 10.0f, 10.0f});
    kv.f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("hy_v4_flash.attention.q_lora_rank", QR);
    kv.u32("hy_v4_flash.attention.kv_lora_rank", KL);
    kv.u32("hy_v4_flash.attention.key_length_mla", KM);
    kv.u32("hy_v4_flash.attention.value_length_mla", VM);
    kv.u32("hy_v4_flash.rope.dimension_count", R);
    kv.f32("hy_v4_flash.rope.freq_base", 10000000.0f);
    kv.f32("hy_v4_flash.rope.freq_base_swa", 10000.0f);
    kv.u32("hy_v4_flash.attention.sliding_window", N_SWA);
    kv.u32_arr("hy_v4_flash.attention.head_count", heads);
    kv.u32("hy_v4_flash.attention.head_count_kv", 1u);
    kv.bool_arr("hy_v4_flash.attention.sliding_window_pattern", swa);
    kv.bool_arr("hy_v4_flash.attention.indexer.types", ix);
    kv.u32("hy_v4_flash.attention.indexer.head_count", IH);
    kv.u32("hy_v4_flash.attention.indexer.key_length", ID);
    kv.u32("hy_v4_flash.attention.indexer.top_k", TOPK);
    kv.u32("hy_v4_flash.attention.indexer.kpool", KP);
    kv.bool_val("hy_v4_flash.attention.indexer.kpool_select_tail", true);
    kv.u32("hy_v4_flash.hyper_connection.count", HC);
    kv.f32("hy_v4_flash.hyper_connection.epsilon", 1e-6f);
    kv.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);
    kv.i32_arr("hy_v4_flash.ple.layers", {1, 2});
    kv.u32("hy_v4_flash.ple.ngram_size", EG_NGRAM);
    kv.u32("hy_v4_flash.ple.heads_per_ngram", EG_HEADS);
    kv.u32("hy_v4_flash.embedding_length_per_layer_input", EG_DIM);
    kv.u64_arr("hy_v4_flash.ple.layer_multipliers",
               {1315423911ull, 2654435761ull, 2246822519ull,
                1315423911ull, 2654435761ull, 2246822519ull});
    kv.u64_arr("hy_v4_flash.ple.head_vocab_sizes",
               {29ull, 31ull, 29ull, 31ull, 29ull, 31ull, 29ull, 31ull});
    kv.u64_arr("hy_v4_flash.ple.head_offsets",
               {0ull, 32ull, 64ull, 96ull, 128ull, 160ull, 192ull, 224ull});
    std::vector<int32_t> tm(V);
    for (uint32_t i = 0; i < V; ++i) tm[i] = (i == 0u) ? -1 : static_cast<int32_t>(i);
    kv.i32_arr("hy_v4_flash.engram.token_map", tm);
    kv.u32("hy_v4_flash.engram.pad_token_id", 1u);

    std::vector<MiniTensor> ts;
    ts.push_back(make_f32_tensor("token_embd.weight", {E, V}));
    ts.push_back(make_f32_tensor("output.weight", {E, V}));
    ts.push_back(make_f32_tensor("output_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output_hc_fn.weight", {HC * E, HC}));
    ts.push_back(make_f32_tensor("output_hc_base.weight", {HC}));
    ts.push_back(make_f32_tensor("output_hc_scale.weight", {1}));
    {
        MiniTensor pt;
        pt.name = "per_layer_token_embd.weight";
        pt.ne   = {EG_DIM, EG_ROWS};
        pt.type = q4::T_F8_E4M3;
        pt.bytes.assign(static_cast<size_t>(EG_DIM) * EG_ROWS, 0x38u);
        ts.push_back(std::move(pt));
    }
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t Hl = heads[il];
        ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {HC * E, 2 * HC}));
        ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {2 * HC}));
        ts.push_back(make_f32_tensor(p + "hc_attn_scale.weight", {2}));
        ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "post_attention_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {HC * E, 2 * HC}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {2 * HC}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_scale.weight", {2}));
        ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QR}));
        ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
        ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, Hl * KM}));
        ts.push_back(make_f32_tensor(p + "attn_kv_a_mqa.weight", {E, KR}));
        ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KL}));
        ts.push_back(make_f32_tensor(p + "attn_k_b.weight", {NOPE, KL, Hl}));
        ts.push_back(make_f32_tensor(p + "attn_v_b.weight", {KL, VM, Hl}));
        ts.push_back(make_f32_tensor(p + "attn_gate.weight", {E, Hl * VM}));
        ts.push_back(make_f32_tensor(p + "attn_sinks.weight", {Hl}));
        ts.push_back(make_f32_tensor(p + "attn_output.weight", {Hl * VM, E}));
        if (ix[il]) {
            ts.push_back(make_f32_tensor(p + "indexer.attn_k.weight", {E, ID}));
            ts.push_back(make_f32_tensor(p + "indexer.k_norm.weight", {ID}));
            ts.push_back(make_f32_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}));
            ts.push_back(make_f32_tensor(p + "indexer.proj.weight", {E, IH}));
            ts.push_back(make_f32_tensor(p + "indexer_compressor_value.weight", {ID, ID}));
            ts.push_back(make_f32_tensor(p + "indexer_compressor_gate.weight", {ID, ID}));
            ts.push_back(make_f32_tensor(p + "indexer_compressor_ape.weight", {ID, KP}));
            ts.push_back(make_f32_tensor(p + "indexer_compressor_norm.weight", {ID}));
        }
        if (il == 1u || il == 2u) {
            ts.push_back(make_f32_tensor(p + "engram_kv.weight", {EG_COLS * EG_DIM, (HC + 1) * E}));
            ts.push_back(make_f32_tensor(p + "engram_kv_b.weight", {E, HC + 1}));
            ts.push_back(make_f32_tensor(p + "engram_gate.weight", {E, HC}));
            ts.push_back(make_f32_tensor(p + "engram_lookup_norm.weight", {EG_DIM, EG_COLS}));
            ts.push_back(make_f32_tensor(p + "engram_hc_scale.weight", {E, HC}));
            ts.push_back(make_f32_tensor(p + "engram_pre_gamma.weight", {E}));
        }
        ts.push_back(make_f32_tensor(p + "ffn_gate.weight", {E, NFF}));
        ts.push_back(make_f32_tensor(p + "ffn_up.weight", {E, NFF}));
        ts.push_back(make_f32_tensor(p + "ffn_down.weight", {NFF, E}));
    }
    write_mini_gguf(path, std::move(kv), ts);
}

// Test-only local recipe fixtures for ring-backed GQA+SWA+MSA and MLA cpu_model state tests.
struct TestQ38RingFixture {
    static constexpr const char *version    = "1.0";
    static constexpr const char *build_info = "unit-test-fixture";
    static constexpr const char *kMetaKeys[] = {
        "general.architecture", "tokenizer.ggml.pre", "qwen38.block_count", "qwen38.context_length",
        "qwen38.embedding_length", "qwen38.expert_count", "qwen38.kv_format", "qwen38.attention.head_count",
        "qwen38.attention.head_count_kv", "qwen38.attention.key_length", "qwen38.expert_used_count",
        "qwen38.feed_forward_length", "qwen38.expert_shared_feed_forward_length",
        "qwen38.hyper_connection.count", "qwen38.rope.dimension_count",
        "qwen38.attention.sliding_window", "qwen38.vocab_size",
    };
    static constexpr maya::recipe::layer_recipe kLayers[] = {
        {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
        {maya::recipe::mixer_gqa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_ple)},
        {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
         static_cast<uint8_t>(maya::recipe::flag_moe)},
        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
         static_cast<uint8_t>(maya::recipe::flag_moe)},
    };
    static constexpr maya::recipe::model_config_view kView = {
        4, 256, 4, 2, 64, 32, 4, 128, 64, 0, 32, 4096, 128,
        maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
        kLayers, kMetaKeys, 7
    };
    static int probe(const maya_file_view &v, maya_probe_result &out) {
        out.score = (v.architecture && std::strcmp(v.architecture, "qwen38") == 0) ? 10 : 0;
        return 0;
    }
    TestQ38RingFixture(const maya_core_v1 *, const maya_model_files *files) {
        cfg_.load(files, kView, kLayers, 4, "qwen38");
    }
    int geometry(maya_geometry *g) const { return maya::recipe::geometry_of(cfg_.view, g); }
    int bind(maya_binder *b) const { return maya::recipe::bind_tensors(cfg_.view, b); }
    int state(maya_state_layout *s) const { return maya::recipe::state_of(cfg_.view, s); }
    int forward(maya_step *s, const maya_ops_v1 &ops) const { return maya::recipe::forward_graph(cfg_.view, s, ops); }
    maya::recipe::model_config_state cfg_;
};

struct TestLingRingFixture {
    static constexpr const char *version    = "1.0";
    static constexpr const char *build_info = "unit-test-fixture";
    static constexpr const char *kMetaKeys[] = {
        "general.architecture", "tokenizer.ggml.pre", "ling.block_count", "ling.context_length",
        "ling.embedding_length", "ling.expert_count", "ling.kv_format", "ling.attention.head_count",
        "ling.attention.head_count_kv", "ling.attention.key_length", "ling.expert_used_count",
        "ling.feed_forward_length", "ling.expert_shared_feed_forward_length",
        "ling.hyper_connection.count", "ling.rope.dimension_count",
        "ling.attention.sliding_window", "ling.vocab_size",
    };
    static constexpr maya::recipe::layer_recipe kLayers[] = {
        {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
         static_cast<uint8_t>(maya::recipe::flag_moe)},
        {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
         static_cast<uint8_t>(maya::recipe::flag_moe)},
        {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
         static_cast<uint8_t>(maya::recipe::flag_moe)},
        {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
         static_cast<uint8_t>(maya::recipe::flag_moe)},
    };
    static constexpr maya::recipe::model_config_view kView = {
        4, 256, 4, 2, 64, 16, 2, 128, 64, 0, 32, 4096, 128,
        maya::recipe::cap_vision | maya::recipe::cap_parallel,
        kLayers, kMetaKeys, 7
    };
    static int probe(const maya_file_view &v, maya_probe_result &out) {
        out.score = (v.architecture && std::strcmp(v.architecture, "ling3_2") == 0) ? 10 : 0;
        return 0;
    }
    TestLingRingFixture(const maya_core_v1 *, const maya_model_files *files) {
        cfg_.load(files, kView, kLayers, 4, "ling");
    }
    int geometry(maya_geometry *g) const { return maya::recipe::geometry_of(cfg_.view, g); }
    int bind(maya_binder *b) const { return maya::recipe::bind_tensors(cfg_.view, b); }
    int state(maya_state_layout *s) const { return maya::recipe::state_of(cfg_.view, s); }
    int forward(maya_step *s, const maya_ops_v1 &ops) const { return maya::recipe::forward_graph(cfg_.view, s, ops); }
    maya::recipe::model_config_state cfg_;
};

const maya_module_v1 *q4_test_state_tx_qwen38_entry(uint32_t major) {
    if (major != MAYA_MODULE_ABI_MAJOR) return nullptr;
    static const auto table = ::maya::mod::detail::describe<TestQ38RingFixture>("qwen38");
    return &table;
}

const maya_module_v1 *q4_test_state_tx_ling_entry(uint32_t major) {
    if (major != MAYA_MODULE_ABI_MAJOR) return nullptr;
    static const auto table = ::maya::mod::detail::describe<TestLingRingFixture>("ling");
    return &table;
}

const maya::loader::Registry &shared_test_fixture_registry() {
    static const maya::loader::Registry reg = []() {
        maya::loader::Registry r;
        r.builtin(
            R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
            q4_test_fixture_ik2_entry);
        r.builtin(
            R"({"schema":1,"id":"glm53","display_name":"GLM-5.3 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next"]})",
            q4_test_fixture_glm53_entry);
        r.builtin(
            R"({"schema":1,"id":"ds4","display_name":"DS4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["deepseek4","deepseek41"]})",
            q4_test_fixture_ds4_entry);
        r.builtin(
            R"({"schema":1,"id":"hy4","display_name":"Hy4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["hy4_flash","hy_v4_flash","hy4"]})",
            q4_test_fixture_hy4_entry);
        r.builtin(
            R"({"schema":1,"id":"nemochonk","display_name":"NemoChonk Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["nemochonk"]})",
            q4_test_fixture_nemochonk_entry);
        r.builtin(
            R"({"schema":1,"id":"qwen38","display_name":"GQA SWA Ring Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["qwen38"]})",
            q4_test_state_tx_qwen38_entry);
        r.builtin(
            R"({"schema":1,"id":"ling","display_name":"MLA Ring Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["ling3_2"]})",
            q4_test_state_tx_ling_entry);
        return r;
    }();
    return reg;
}

struct MiniModelFixture {
    maya::loader::Registry                             registry;
    std::unique_ptr<maya::loader::gguf_source>         src;
    std::unique_ptr<maya::loader::model_files_storage> files;
    maya::loader::Module                               mod;
    std::shared_ptr<maya_arch>                         inst;
    maya::loader::geometry_values                      geom{};
    std::unique_ptr<maya::loader::role_binder>         binder;

    explicit MiniModelFixture(const std::string &path) {
        registry.builtin(
            R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
            q4_test_fixture_ik2_entry);
        registry.builtin(
            R"({"schema":1,"id":"glm53","display_name":"GLM-5.3 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next"]})",
            q4_test_fixture_glm53_entry);
        registry.builtin(
            R"({"schema":1,"id":"ds4","display_name":"DS4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["deepseek4","deepseek41"]})",
            q4_test_fixture_ds4_entry);
        registry.builtin(
            R"({"schema":1,"id":"hy4","display_name":"Hy4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["hy4_flash","hy_v4_flash","hy4"]})",
            q4_test_fixture_hy4_entry);
        registry.builtin(
            R"({"schema":1,"id":"nemochonk","display_name":"NemoChonk Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["nemochonk"]})",
            q4_test_fixture_nemochonk_entry);
        registry.builtin(
            R"({"schema":1,"id":"qwen38","display_name":"GQA SWA Ring Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["qwen38"]})",
            q4_test_state_tx_qwen38_entry);
        registry.builtin(
            R"({"schema":1,"id":"ling","display_name":"MLA Ring Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["ling3_2"]})",
            q4_test_state_tx_ling_entry);
        src = maya::loader::gguf_source::open(path);
        files = maya::loader::make_model_files(*src);
        maya_file_view view{};
        view.struct_size = sizeof(view);
        view.format = "gguf";
        view.architecture = src->architecture().c_str();
        mod = registry.select(view);
        require(mod != nullptr, "selected builtin recipe module");
        inst = maya::loader::create(mod, nullptr, &files->files);
        geom = maya::loader::read_geometry(*src);
        binder = std::make_unique<maya::loader::role_binder>(*src, files->files.n_layer);
        require(binder->bind(mod, inst.get(), geom) == 0, "bound recipe module roles");
    }

    maya::e2e::cpu_model make_model() const {
        return maya::e2e::cpu_model(mod, inst.get(), *src, *binder, files->files.n_layer, geom);
    }

    maya::e2e::gpu_model make_gpu_model(q4_dev_ops &ops, bool repeatable = true) const {
        return maya::e2e::gpu_model(mod, inst.get(), *src, *binder, files->files.n_layer, geom, ops, 0, repeatable);
    }
};

// Structured Q4RS / Q4RF StateReader walkers (Finding 21: zero raw byte-pattern tag scanning).
void skip_cpu_fixed_body_reader(maya::exec::StateReader &r, uint32_t &nl_out) {
    const uint32_t n_hh = r.u32();
    for (uint32_t i = 0; i < n_hh; ++i) (void) r.u32();
    const uint32_t n_dc = r.u32();
    for (uint32_t i = 0; i < n_dc; ++i) (void) r.i32();
    nl_out = r.u32();
    for (uint32_t i = 0; i < nl_out; ++i) {
        size_t sn = 0;
        (void) r.u8(); (void) r.slice(sn);  // kda
        (void) r.u8(); (void) r.slice(sn); (void) r.slice(sn);  // gdn
        (void) r.u8(); for (int k = 0; k < 4; ++k) (void) r.slice(sn);  // ik2
        (void) r.u8(); for (int k = 0; k < 4; ++k) (void) r.slice(sn);  // nc
        (void) r.u8(); for (int k = 0; k < 4; ++k) (void) r.slice(sn);  // glm53
        (void) r.slice(sn);  // ds4_win
    }
    const uint32_t ns = r.u32();
    for (uint32_t i = 0; i < ns; ++i) {
        size_t sn = 0;
        (void) r.slice(sn);
        (void) r.slice(sn);
    }
}

size_t locate_tag_in_q4rs(const std::vector<uint8_t> &src, uint32_t want_tag) {
    maya::exec::StateReader r(src.data(), src.size());
    (void) r.u32(); (void) r.u32(); (void) r.str();
    for (int k = 0; k < 8; ++k) (void) r.u32();
    (void) r.u64();
    uint32_t fnl = 0u;
    skip_cpu_fixed_body_reader(r, fnl);
    const uint32_t kv_nl = r.u32();
    for (uint32_t il = 0; il < kv_nl; ++il) {
        for (int k = 0; k < 11; ++k) { size_t sn = 0; (void) r.slice(sn); }
    }
    const uint32_t kv_ns = r.u32();
    for (uint32_t si = 0; si < kv_ns; ++si) {
        size_t sn = 0;
        (void) r.slice(sn);
        (void) r.slice(sn);
    }
    while (!r.eof()) {
        const size_t tag_off = r.offset();
        const uint32_t tag = r.u32();
        if (tag == want_tag) return tag_off;
        if (tag == maya::exec::kFullMetaTag) {
            const uint32_t nh = r.u32();
            for (uint32_t i = 0; i < nh; ++i) (void) r.u64();
            const uint32_t nt = r.u32();
            for (uint32_t i = 0; i < nt; ++i) { size_t sn = 0; (void) r.slice(sn); }
        } else if (tag == maya::exec::kRingMetaTag) {
            const uint32_t rnl = r.u32();
            for (uint32_t il = 0; il < rnl; ++il) {
                if (!r.u8()) continue;
                (void) r.u32(); (void) r.u32(); (void) r.u32();
                const uint32_t nt = r.u32();
                for (uint32_t t = 0; t < nt; ++t) {
                    if (r.u8()) { size_t s1 = 0, s2 = 0; (void) r.slice(s1); (void) r.slice(s2); }
                }
            }
        } else {
            return std::string::npos;
        }
    }
    return std::string::npos;
}

size_t locate_q4f2_in_q4rf(const std::vector<uint8_t> &src) {
    maya::exec::StateReader r(src.data(), src.size());
    (void) r.u32(); (void) r.u32(); (void) r.str();
    for (int k = 0; k < 8; ++k) (void) r.u32();
    (void) r.u64();
    uint32_t fnl = 0u;
    skip_cpu_fixed_body_reader(r, fnl);
    while (!r.eof()) {
        const size_t tag_off = r.offset();
        const uint32_t tag = r.u32();
        if (tag == maya::exec::kFixedSizesV2Tag) return tag_off;
        if (tag == maya::exec::kFixedMetaTag) {
            (void) r.u64();
            const uint32_t nl = r.u32();
            for (uint32_t i = 0; i < nl; ++i) { size_t sn = 0; (void) r.slice(sn); }
        } else if (tag == maya::exec::kFixedSizesTag) {
            const uint32_t nl = r.u32();
            for (uint32_t i = 0; i < nl; ++i) {
                for (int k = 0; k < 11; ++k) (void) r.u64();
            }
            const uint32_t ns = r.u32();
            for (uint32_t i = 0; i < ns; ++i) { (void) r.u64(); (void) r.u64(); }
        } else {
            return std::string::npos;
        }
    }
    return std::string::npos;
}

std::pair<size_t, size_t> read_cpu_layer1_kv_bytes(const std::vector<uint8_t> &src) {
    maya::exec::StateReader r(src.data(), src.size());
    (void) r.u32(); (void) r.u32(); (void) r.str();
    for (int k = 0; k < 8; ++k) (void) r.u32();
    (void) r.u64();
    uint32_t fnl = 0u;
    skip_cpu_fixed_body_reader(r, fnl);
    const uint32_t kv_nl = r.u32();
    if (kv_nl < 2u) return {0u, 0u};
    for (int k = 0; k < 11; ++k) { size_t sn = 0; (void) r.slice(sn); }
    size_t kb = 0u, vb = 0u;
    (void) r.slice(kb);
    (void) r.slice(vb);
    return {kb, vb};
}

std::pair<size_t, size_t> read_cpu_ds4_src0_bytes(const std::vector<uint8_t> &src) {
    maya::exec::StateReader r(src.data(), src.size());
    (void) r.u32(); (void) r.u32(); (void) r.str();
    for (int k = 0; k < 8; ++k) (void) r.u32();
    (void) r.u64();
    uint32_t fnl = 0u;
    skip_cpu_fixed_body_reader(r, fnl);
    const uint32_t kv_nl = r.u32();
    for (uint32_t il = 0; il < kv_nl; ++il) {
        for (int k = 0; k < 11; ++k) { size_t sn = 0; (void) r.slice(sn); }
    }
    const uint32_t kv_ns = r.u32();
    if (kv_ns == 0u) return {0u, 0u};
    size_t ckv_b = 0u, ik_b = 0u;
    (void) r.slice(ckv_b);
    (void) r.slice(ik_b);
    return {ckv_b, ik_b};
}

void write_mini_hy4_mtp_gguf(const std::string &path) {
    const uint32_t E = 64, NE = 4, FFE = 64, NLAT = 32;
    const uint32_t QR = 32, KL = 32, KM = 24, VM = 16, R = 8, NOPE = KM - R, KR = KL + R, H = 4;
    MiniKv kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.embedding_length", E);
    std::vector<MiniTensor> ts;
    const std::string p = "blk.2.";
    ts.push_back(make_f32_tensor(p + "nextn.enorm.weight", {E}));
    ts.push_back(make_f32_tensor(p + "nextn.hnorm.weight", {E}));
    ts.push_back(make_f32_tensor(p + "nextn.eh_proj.weight", {2u * E, E}));
    ts.push_back(make_f32_tensor(p + "nextn.shared_head_norm.weight", {E}));
    ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
    ts.push_back(make_f32_tensor(p + "post_attention_norm.weight", {E}));
    ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
    ts.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {E}));
    ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QR}));
    ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
    ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, H * KM}));
    ts.push_back(make_f32_tensor(p + "attn_kv_a_mqa.weight", {E, KR}));
    ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KL}));
    ts.push_back(make_f32_tensor(p + "attn_gate.weight", {E, H * VM}));
    ts.push_back(make_f32_tensor(p + "attn_k_b.weight", {NOPE, KL, H}));
    ts.push_back(make_f32_tensor(p + "attn_v_b.weight", {KL, VM, H}));
    ts.push_back(make_f32_tensor(p + "attn_output.weight", {H * VM, E}));
    ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {E, NE}));
    ts.push_back(make_f32_tensor(p + "ffn_routed_down.weight", {E, NLAT}));
    ts.push_back(make_f32_tensor(p + "ffn_routed_up.weight", {NLAT, E}));
    ts.push_back(make_f32_tensor(p + "ffn_gate_exps.weight", {NLAT, FFE, NE}));
    ts.push_back(make_f32_tensor(p + "ffn_up_exps.weight", {NLAT, FFE, NE}));
    ts.push_back(make_f32_tensor(p + "ffn_down_exps.weight", {FFE, NLAT, NE}));
    write_mini_gguf(path, std::move(kv), ts);
}

// -----------------------------------------------------------------------------
// B1 / D3: Resident prefix hash chain, steering identity, pin batch, live cpu_model
// -----------------------------------------------------------------------------

void test_b1_d3_prefix_chain_and_cpu_model(const std::string &gguf_path) {
    // 1. Direct state_tx_guards tests: clear / truncate / rewind.
    {
        std::vector<maya::kv::Hash128> resident = {{1, 2}, {3, 4}, {5, 6}};
        maya::exec::truncate_resident_prefix_chain_for_write(resident, 10u, 4u);  // row 10 -> block 2
        require(resident.size() == 2u, "B1 truncate_resident_prefix_chain_for_write kept 2 blocks");
        maya::exec::truncate_resident_prefix_chain_for_write(resident, 2u, 4u);   // row 2 -> block 0
        require(resident.empty(), "B1 truncate_resident_prefix_chain_for_write cleared on row < B");

        std::vector<maya::kv::Hash128> slot_c = {{1, 1}, {2, 2}, {3, 3}};
        std::vector<maya::kv::Hash128> res_c  = {{1, 1}, {2, 2}, {3, 3}};
        uint32_t shared_toks = 12u;
        const uint32_t kept_blk = maya::exec::trim_prefix_chain_for_rewind(slot_c, res_c, shared_toks, 5u, 4u);
        require(kept_blk == 1u && slot_c.size() == 1u && res_c.size() == 1u && shared_toks == 4u,
                "B1 trim_prefix_chain_for_rewind trimmed both chains and shared_prefix_tokens");
        maya::exec::clear_resident_prefix_chain(res_c);
        require(res_c.empty(), "B1 clear_resident_prefix_chain emptied resident chain");
    }

    // 2. Full steering identity digest differentiates direction tables with identical scales.
    {
        std::vector<float> sc = {0.5f, 0.5f};
        std::vector<float> dir_a = {1.0f, 0.0f, 0.0f, 1.0f};
        std::vector<float> dir_b = {0.0f, 1.0f, 1.0f, 0.0f};
        const uint64_t h_a = maya::exec::compute_steering_identity_digest(true, false, 2u, sc, dir_a);
        const uint64_t h_b = maya::exec::compute_steering_identity_digest(true, false, 2u, sc, dir_b);
        const uint64_t h_add = maya::exec::compute_steering_identity_digest(true, true, 2u, sc, dir_a);
        const uint64_t h_off = maya::exec::compute_steering_identity_digest(false, false, 2u, sc, dir_a);
        require(h_a != h_b, "D3 steering digest must differentiate direction tables with equal scales");
        require(h_a != h_add, "D3 steering digest must differentiate add vs project mode");
        require(h_off == 0u && h_a != 0u, "D3 inactive steering digest is zero");
    }

    // 3. Mixed-steering suffix stays private (never seals under mismatched identity).
    {
        std::string seal_key;
        bool mixed = false;
        maya::exec::track_seal_identity_before_write(0u, "key_A", seal_key, mixed);
        require(seal_key == "key_A" && !mixed, "D3 initial seal key recorded cleanly");
        maya::exec::track_seal_identity_before_write(4u, "key_B", seal_key, mixed);
        require(seal_key == "key_A" && mixed, "D3 steering flip marks slot mixed-private");
        // Rewinding back to shared prefix clears mixed flag; rewinding to 0 clears seal_key too.
        maya::exec::update_seal_identity_on_rewind(4u, 4u, seal_key, mixed);
        require(!mixed && seal_key == "key_A", "D3 rewind to shared prefix clears mixed flag");
        maya::exec::update_seal_identity_on_rewind(0u, 0u, seal_key, mixed);
        require(!mixed && seal_key.empty(), "D3 rewind to 0 clears seal_key");
    }

    // 4. ScopedPrefixPinBatch releases all acquired pins on normal exit AND exception unwind after acquisition.
    {
        maya::kv::PrefixBlockPoolConfig cfg{};
        cfg.block_tokens = 4u;
        cfg.hot_bytes_cap = 1ull << 20;
        maya::kv::PrefixBlockPool pool(cfg);
        const maya::kv::Hash128 h1{11, 22};
        const maya::kv::Hash128 h2{33, 44};
        const maya::kv::Hash128 h_missing{99, 100};
        const uint8_t payload[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        pool.insert_block(h1, payload, sizeof(payload), 0u, /*pin=*/false);
        pool.insert_block(h2, payload, sizeof(payload), 1u, /*pin=*/false);
        {
            maya::exec::ScopedPrefixPinBatch batch(&pool, 3u);
            require(batch.acquire(0u, 0u, h1), "D3 pin batch acquired block 1");
            require(batch.acquire(0u, 1u, h2), "D3 pin batch acquired block 2");
            require(!batch.acquire(1u, 0u, h_missing), "D3 missing block fails cleanly");
            require(pool.stats().pinned_blocks == 2u, "D3 pool tracks 2 active pins while batch alive");
        }
        require(pool.stats().pinned_blocks == 0u, "D3 ScopedPrefixPinBatch released all pins on scope exit");

        // Adversarial Finding 07/21: distinct exception type so require() throws cannot be swallowed,
        // verify exact reached point and per-stream/pool refcounts on unwind.
        struct InjectedPoolFault {};
        bool caught = false;
        int reached = 0;
        try {
            maya::exec::ScopedPrefixPinBatch batch(&pool, 2u);
            require(batch.acquire(0u, 0u, h1), "D3 pin batch acquired block 1 before throw");
            require(batch.acquire(0u, 1u, h2), "D3 pin batch acquired block 2 before throw");
            require(pool.stats().pinned_blocks == 2u, "D3 2 pins active before throw");
            reached = 1;
            throw InjectedPoolFault{};
        } catch (const InjectedPoolFault &) {
            caught = true;
        }
        require(caught && reached == 1 && pool.stats().pinned_blocks == 0u,
                "D3/F21 ScopedPrefixPinBatch releases all acquired pins on distinct exception unwind");
        require(pool.has_block(h1) && pool.has_block(h2),
                "D3/F21 both streams remain cleanly resident with zero pins after unwind");

        // Finding 07 #2: Real PrefixBlockPool::insert_block(..., pin=true) throwing internally during
        // enforce_hot_budget() (unwritable cold spill path) MUST NOT leak an untracked pin!
        {
            maya::kv::PrefixBlockPoolConfig spill_cfg{};
            spill_cfg.block_tokens = 4u;
            spill_cfg.hot_bytes_cap = 12u;  // holds 1 block of 8B; inserting 2nd triggers eviction + cold spill!
            spill_cfg.cold_spill_dir = "/dev/null/impossible_maya_r3_cold_spill_dir";
            spill_cfg.storage_probe = [](const std::string &) {
                return maya::kv::StorageProbeResult{maya::kv::StorageKind::non_rotational, "mock_nvme", "test"};
            };
            maya::kv::PrefixBlockPool spill_pool(spill_cfg);
            const maya::kv::Hash128 hs1{101, 202};
            const maya::kv::Hash128 hs2{303, 404};
            spill_pool.insert_block(hs1, payload, sizeof(payload), 0u, /*pin=*/false);
            bool spill_threw = false;
            try {
                spill_pool.insert_block(hs2, payload, sizeof(payload), 1u, /*pin=*/true);
            } catch (const std::exception &) {
                spill_threw = true;
            }
            require(spill_threw && spill_pool.stats().pinned_blocks == 0u && !spill_pool.has_block(hs2),
                    "F07 PrefixBlockPool::insert_block(pin=true) rolls back pin on eviction/spill throw");
        }

        // Finding 28 (P0): Self-eviction on undersized hot budget with pin=false + non-null out AND null out!
        {
            maya::kv::PrefixBlockPoolConfig tiny_cfg{};
            tiny_cfg.block_tokens   = 4u;
            tiny_cfg.hot_bytes_cap  = 4u;  // strictly smaller than 8-byte payload!
            tiny_cfg.warm_bytes_cap = 0u;
            maya::kv::PrefixBlockPool tiny_pool(tiny_cfg);
            const maya::kv::Hash128 hu1{701u, 702u};
            const maya::kv::Hash128 hu2{703u, 704u};
            maya::kv::PrefixBlockView v_out{};
            const bool ok1 = tiny_pool.insert_block(hu1, payload, sizeof(payload), 0u, /*pin=*/false, &v_out);
            require(ok1 && v_out.bytes() != nullptr && v_out.size() == sizeof(payload) &&
                        std::memcmp(v_out.bytes(), payload, sizeof(payload)) == 0 &&
                        !tiny_pool.has_block(hu1) && tiny_pool.stats().hot_blocks == 0u &&
                        tiny_pool.stats().unique_bytes_hot == 0u && tiny_pool.stats().pinned_blocks == 0u,
                    "F28 undersized hot budget pin=false + out!=nullptr stages owning view safely across self-eviction");
            const bool ok2 = tiny_pool.insert_block(hu2, payload, sizeof(payload), 0u, /*pin=*/false, nullptr);
            require(ok2 && !tiny_pool.has_block(hu2) && tiny_pool.stats().hot_blocks == 0u &&
                        tiny_pool.stats().unique_bytes_hot == 0u && tiny_pool.stats().pinned_blocks == 0u,
                    "F28 undersized hot budget pin=false + out==nullptr self-evicts cleanly");

            // Undersized hot budget WITH warm tier: demotes to warm and returns valid owning view.
            maya::kv::PrefixBlockPoolConfig warm_cfg{};
            warm_cfg.block_tokens   = 4u;
            warm_cfg.hot_bytes_cap  = 4u;
            warm_cfg.warm_bytes_cap = 16u;
            maya::kv::PrefixBlockPool warm_pool(warm_cfg);
            maya::kv::PrefixBlockView v_warm{};
            const bool okw = warm_pool.insert_block(hu1, payload, sizeof(payload), 0u, /*pin=*/false, &v_warm);
            require(okw && v_warm.bytes() != nullptr && v_warm.size() == sizeof(payload) &&
                        std::memcmp(v_warm.bytes(), payload, sizeof(payload)) == 0 &&
                        warm_pool.has_block(hu1) && warm_pool.stats().hot_blocks == 0u &&
                        warm_pool.stats().warm_blocks == 1u && warm_pool.stats().unique_bytes_warm == sizeof(payload) &&
                        warm_pool.stats().pinned_blocks == 0u,
                    "F28 undersized hot budget with warm tier demotes safely with valid view and exact counters");
        }

        // Finding 07.1, 07.2, 07.3: Atomic release over-cap, warm-tier spill rollback, and cold-read failure LRU safety!
        {
            // 07.1: Over-cap atomic release with unwritable cold dir MUST succeed without throwing or leaking pins!
            maya::kv::PrefixBlockPoolConfig rel_cfg{};
            rel_cfg.block_tokens   = 4u;
            rel_cfg.hot_bytes_cap  = 8u;
            rel_cfg.warm_bytes_cap = 0u;
            rel_cfg.cold_spill_dir = "/dev/null/impossible_maya_r4_rel_cold";
            rel_cfg.storage_probe  = [](const std::string &) {
                return maya::kv::StorageProbeResult{maya::kv::StorageKind::non_rotational, "mock_nvme", "test"};
            };
            maya::kv::PrefixBlockPool rel_pool(rel_cfg);
            const maya::kv::Hash128 hr1{801u, 802u};
            const maya::kv::Hash128 hr2{803u, 804u};
            rel_pool.insert_block(hr1, payload, sizeof(payload), 0u, /*pin=*/true);
            rel_pool.insert_block(hr2, payload, sizeof(payload), 1u, /*pin=*/true);  // over-cap (16B > 8B) while both pinned
            require(rel_pool.stats().pinned_blocks == 2u, "F07.1 both blocks pinned over-cap");
            require(rel_pool.release_block(hr1) && rel_pool.stats().pinned_blocks == 1u,
                    "F07.1 over-cap release_block is atomic non-throwing ownership transfer");
            maya::kv::PrefixBlockView v_reacq{};
            require(rel_pool.acquire_block(hr1, v_reacq) && rel_pool.stats().pinned_blocks == 2u,
                    "F07.1 another owner cleanly reacquires released block");
            require(rel_pool.release_block(hr1) && rel_pool.release_block(hr2) && rel_pool.stats().pinned_blocks == 0u,
                    "F07.1 final releases leave exact zero pins");

            // 07.2: Warm-tier spill failure during insert_block MUST roll back actual tier (no double hot debit)!
            maya::kv::PrefixBlockPoolConfig wt_cfg{};
            wt_cfg.block_tokens   = 4u;
            wt_cfg.hot_bytes_cap  = 8u;
            wt_cfg.warm_bytes_cap = 8u;
            wt_cfg.cold_spill_dir = "/dev/null/impossible_maya_r4_warm_spill";
            wt_cfg.storage_probe  = [](const std::string &) {
                return maya::kv::StorageProbeResult{maya::kv::StorageKind::non_rotational, "mock_nvme", "test"};
            };
            maya::kv::PrefixBlockPool wt_pool(wt_cfg);
            const maya::kv::Hash128 hw1{811u, 812u};
            const maya::kv::Hash128 hw2{813u, 814u};
            const maya::kv::Hash128 hw3{815u, 816u};
            wt_pool.insert_block(hw1, payload, sizeof(payload), 0u, /*pin=*/false);  // hot
            wt_pool.insert_block(hw2, payload, sizeof(payload), 1u, /*pin=*/false);  // hw1 -> warm, hw2 -> hot
            require(wt_pool.stats().hot_blocks == 1u && wt_pool.stats().warm_blocks == 1u &&
                        wt_pool.stats().unique_bytes_hot == 8u && wt_pool.stats().unique_bytes_warm == 8u,
                    "F07.2 initial hot+warm state exact");
            bool wt_threw = false;
            try {
                wt_pool.insert_block(hw3, payload, sizeof(payload), 2u, /*pin=*/false);
            } catch (const std::exception &) {
                wt_threw = true;
            }
            const auto wts = wt_pool.stats();
            require(wt_threw && !wt_pool.has_block(hw3) && wt_pool.has_block(hw1) && wt_pool.has_block(hw2) &&
                        wts.hot_blocks == 1u && wts.warm_blocks == 1u &&
                        wts.unique_bytes_hot == 8u && wts.unique_bytes_warm == 8u && wts.pinned_blocks == 0u,
                    "F07.2 failed warm-tier spill rolls back exact tier accounting without double hot debit");

            // 07.3: Cold read failure during promote_to_hot MUST leave cold entry on cold LRU (evictable)!
            ScopedTempDir cold_tmp("maya_p5b_cold_r4");
            maya::kv::PrefixBlockPoolConfig cr_cfg{};
            cr_cfg.block_tokens   = 4u;
            cr_cfg.hot_bytes_cap  = 8u;
            cr_cfg.warm_bytes_cap = 0u;
            cr_cfg.cold_spill_dir = cold_tmp.dir.string();
            cr_cfg.storage_probe  = [](const std::string &) {
                return maya::kv::StorageProbeResult{maya::kv::StorageKind::non_rotational, "mock_nvme", "test"};
            };
            maya::kv::PrefixBlockPool cr_pool(cr_cfg);
            const maya::kv::Hash128 hc1{821u, 822u};
            const maya::kv::Hash128 hc2{823u, 824u};
            cr_pool.insert_block(hc1, payload, sizeof(payload), 0u, /*pin=*/false);
            cr_pool.insert_block(hc2, payload, sizeof(payload), 1u, /*pin=*/false);  // spills hc1 to cold
            require(cr_pool.stats().cold_blocks == 1u, "F07.3 hc1 spilled to cold tier");
            // Truncate cold bucket file to force cold read error on promote_to_hot!
            for (const auto &ent : std::filesystem::directory_iterator(cold_tmp.dir)) {
                if (ent.is_regular_file()) {
                    std::filesystem::resize_file(ent.path(), 0u);
                }
            }
            bool cold_read_threw = false;
            maya::kv::PrefixBlockView v_cold{};
            try {
                (void) cr_pool.acquire_block(hc1, v_cold);
            } catch (const std::exception &) {
                cold_read_threw = true;
            }
            require(cold_read_threw && cr_pool.stats().cold_blocks == 1u && cr_pool.stats().pinned_blocks == 0u,
                    "F07.3 failed cold read keeps entry unpinned and intact in cold tier");
            const size_t hot_before_cold = cr_pool.stats().unique_bytes_hot;
            const size_t evicted_cold = cr_pool.evict_lru_unpinned(1024u, /*allow_demote=*/false);
            const size_t hot_after_cold = cr_pool.stats().unique_bytes_hot;
            require(evicted_cold == (hot_before_cold - hot_after_cold) && evicted_cold == 8u &&
                        !cr_pool.has_block(hc1) && cr_pool.stats().cold_blocks == 0u,
                    "F07.3/F35 cold entry stays evictable after failed read and evict_lru_unpinned returns exact Hot delta only");

            // 35. Dedicated PrefixBlockPool::evict_lru_unpinned Hot-only, Warm-only, Cold-only, and Mixed delta checks!
            {
                // 35a. Hot-only: target=8 with 2x8B hot blocks -> frees 8B Hot, returns exactly 8.
                maya::kv::PrefixBlockPoolConfig hcfg{};
                hcfg.block_tokens = 4u;
                hcfg.hot_bytes_cap = 32u;
                hcfg.warm_bytes_cap = 0u;
                maya::kv::PrefixBlockPool hpool(hcfg);
                hpool.insert_block({901u, 1u}, payload, sizeof(payload), 0u, false);
                hpool.insert_block({902u, 1u}, payload, sizeof(payload), 1u, false);
                const size_t hb0 = hpool.stats().unique_bytes_hot;
                const size_t hret = hpool.evict_lru_unpinned(8u, /*allow_demote=*/false);
                const size_t ha0 = hpool.stats().unique_bytes_hot;
                require(hret == 8u && hret == (hb0 - ha0) && hpool.stats().hot_blocks == 1u,
                        "F35 Hot-only eviction returns exact Hot byte delta (8B)");

                // 35b. Warm-only (0B Hot, 8B Warm): evict_lru_unpinned MUST return 0 (exact Hot delta),
                //      while purging the unpinned Warm entry when allow_demote=false.
                maya::kv::PrefixBlockPoolConfig wcfg{};
                wcfg.block_tokens = 4u;
                wcfg.hot_bytes_cap = 8u;
                wcfg.warm_bytes_cap = 16u;
                maya::kv::PrefixBlockPool wpool(wcfg);
                wpool.insert_block({911u, 1u}, payload, sizeof(payload), 0u, false);
                wpool.insert_block({912u, 1u}, payload, sizeof(payload), 1u, false);  // demotes 911 -> Warm
                const size_t hot_ev = wpool.evict_lru_unpinned(8u, /*allow_demote=*/false);
                require(hot_ev == 8u && wpool.stats().hot_blocks == 0u && wpool.stats().warm_blocks == 1u,
                        "F35 drained Hot leaving Warm-only pool");
                const size_t wb0 = wpool.stats().unique_bytes_hot;
                const size_t wret = wpool.evict_lru_unpinned(64u, /*allow_demote=*/false);
                const size_t wa0 = wpool.stats().unique_bytes_hot;
                require(wb0 == 0u && wa0 == 0u && wret == 0u && wpool.stats().warm_blocks == 0u,
                        "F35 Warm-only eviction returns 0 Hot bytes freed while purging Warm entry");

                // 35c. Cold-only (0B Hot, 0B Warm, 8B Cold): MUST return 0 Hot bytes freed while purging Cold!
                ScopedTempDir c35_tmp("maya_p5b_f35_cold");
                maya::kv::PrefixBlockPoolConfig ccfg{};
                ccfg.block_tokens = 4u;
                ccfg.hot_bytes_cap = 8u;
                ccfg.warm_bytes_cap = 0u;
                ccfg.cold_spill_dir = c35_tmp.dir.string();
                ccfg.storage_probe = [](const std::string &) {
                    return maya::kv::StorageProbeResult{maya::kv::StorageKind::non_rotational, "mock_nvme", "test"};
                };
                maya::kv::PrefixBlockPool cpool(ccfg);
                cpool.insert_block({921u, 1u}, payload, sizeof(payload), 0u, false);
                cpool.insert_block({922u, 1u}, payload, sizeof(payload), 1u, false);  // spills 921 -> Cold
                const size_t c_hot_ev = cpool.evict_lru_unpinned(8u, /*allow_demote=*/false);
                require(c_hot_ev == 8u && cpool.stats().hot_blocks == 0u && cpool.stats().cold_blocks == 1u,
                        "F35 drained Hot leaving Cold-only pool");
                const size_t cb0 = cpool.stats().unique_bytes_hot;
                const size_t cret = cpool.evict_lru_unpinned(64u, /*allow_demote=*/false);
                const size_t ca0 = cpool.stats().unique_bytes_hot;
                require(cb0 == 0u && ca0 == 0u && cret == 0u && cpool.stats().cold_blocks == 0u,
                        "F35 Cold-only eviction returns 0 Hot bytes freed while purging Cold disk entry");

                // 35d. Mixed (Hot=8B + Warm=8B + Cold=8B): target=1024 returns ONLY Hot delta (8B), NOT 24B!
                ScopedTempDir m35_tmp("maya_p5b_f35_mixed");
                maya::kv::PrefixBlockPoolConfig mcfg{};
                mcfg.block_tokens = 4u;
                mcfg.hot_bytes_cap = 8u;
                mcfg.warm_bytes_cap = 8u;
                mcfg.cold_spill_dir = m35_tmp.dir.string();
                mcfg.storage_probe = [](const std::string &) {
                    return maya::kv::StorageProbeResult{maya::kv::StorageKind::non_rotational, "mock_nvme", "test"};
                };
                maya::kv::PrefixBlockPool mpool(mcfg);
                mpool.insert_block({931u, 1u}, payload, sizeof(payload), 0u, false);  // -> Cold
                mpool.insert_block({932u, 1u}, payload, sizeof(payload), 1u, false);  // -> Warm
                mpool.insert_block({933u, 1u}, payload, sizeof(payload), 2u, false);  // -> Hot
                require(mpool.stats().hot_blocks == 1u && mpool.stats().warm_blocks == 1u &&
                            mpool.stats().cold_blocks == 1u,
                        "F35 mixed pool holds 1 Hot + 1 Warm + 1 Cold block");
                const size_t mb0 = mpool.stats().unique_bytes_hot;
                const size_t mret = mpool.evict_lru_unpinned(1024u, /*allow_demote=*/false);
                const size_t ma0 = mpool.stats().unique_bytes_hot;
                require(mret == 8u && mret == (mb0 - ma0) &&
                            mpool.stats().hot_blocks == 0u && mpool.stats().warm_blocks == 0u &&
                            mpool.stats().cold_blocks == 0u,
                        "F35 mixed eviction returns exact Hot delta (8B) and never adds Warm/Cold bytes");
            }
        }

        // Finding 07 & 21: REAL DS4 cpu_model prefix-sharing attach, rewind, eviction pressure, and
        // per-stream reacquisition (replaces hand-built local vector)!
        {
            ScopedTempDir ds4_tmp("maya_p5b_ds4_r4");
            const std::string ds4_path = ds4_tmp.file("mini_ds4.gguf");
            write_mini_ds4_gguf(ds4_path);
            MiniModelFixture fx_ds4(ds4_path);

            const std::vector<uint32_t> ds4_p8 = {3u, 5u, 7u, 9u, 11u, 13u, 15u, 17u};
            const std::vector<uint32_t> ds4_p9 = {3u, 5u, 7u, 9u, 11u, 13u, 15u, 17u, 19u};
            const std::vector<uint32_t> ds4_alt4 = {21u, 23u, 25u, 27u};
            const std::vector<uint32_t> ds4_p8_alt = {3u, 5u, 7u, 9u, 21u, 23u, 25u, 27u};
            const uint32_t ds4_probe = 31u;

            // Solo DS4 reference for pos=4 + alt4 + probe.
            maya::e2e::cpu_model ds4_ref = fx_ds4.make_model();
            (void) ds4_ref.forward(ds4_p8_alt.data(), static_cast<uint32_t>(ds4_p8_alt.size()));
            const std::vector<float> ds4_ref_lg = ds4_ref.forward(&ds4_probe, 1u);

            // Real shared-prefix DS4 cpu_model with tight hot budget so unpinned block-1 streams evict!
            maya::e2e::cpu_model ds4_m = fx_ds4.make_model();
            maya::kv::PrefixBlockPoolConfig ds4_pcfg{};
            ds4_pcfg.block_tokens = 4u;
            ds4_pcfg.hot_bytes_cap = 2048u;  // small enough to force real eviction once slot 2 seals!
            ds4_m.set_prefix_pool_config(ds4_pcfg);
            ds4_m.set_prefix_sharing(true, /*block_tokens=*/4u);

            // Slot 0 primes 2 blocks (8 tokens) and parks to seal BOTH layer + DS4 source streams!
            ds4_m.select_slot(0u);
            (void) ds4_m.forward(ds4_p8.data(), 4u);
            std::vector<uint8_t> ds4_fx4;
            ds4_m.save_fixed_state(ds4_fx4);
            (void) ds4_m.forward(ds4_p8.data() + 4u, 4u);
            ds4_m.select_slot(1u);  // parks slot 0 (seals block 0 and block 1 across all layers + 2 DS4 srcs)
            const uint64_t ds4_blocks_after_prime = ds4_m.prefix_pool_stats().hot_blocks;
            require(ds4_blocks_after_prime >= 16u,
                    "F07/F21 real DS4 cpu_model sealed 2 blocks across all 6 layers + 2 compressed KV sources");

            // Slot 1 attaches BOTH blocks (8 tokens from 9-token prompt) via real attach_shared_prefix()!
            const uint32_t attached = ds4_m.attach_shared_prefix(ds4_p9.data(), static_cast<uint32_t>(ds4_p9.size()));
            require(attached == 8u && ds4_m.position() == 8u,
                    "F07/F21 real DS4 attach_shared_prefix attached all 8 tokens across layers and DS4 sources");

            // Free slot 0 so ONLY slot 1 pins block 0 and block 1; then rewind slot 1 from 8 -> 4!
            ds4_m.free_slot(0u);
            const uint64_t pins_at_8 = ds4_m.prefix_pool_stats().pinned_blocks;
            ds4_m.restore_fixed_state(ds4_fx4.data(), ds4_fx4.size());
            const uint64_t pins_at_4 = ds4_m.prefix_pool_stats().pinned_blocks;
            require(ds4_m.position() == 4u && pins_at_4 > 0u && pins_at_4 * 2u == pins_at_8,
                    "F07/F21 real DS4 rewind 8->4 released exact block-1 layer+source pins while retaining block-0 pins");

            // Slot 2 runs an unrelated 8-token prompt (applying real eviction pressure over hot_bytes_cap) then parks;
            // switch back to slot 1 -> MUST reacquire every block-0 layer AND DS4 source stream cleanly!
            ds4_m.select_slot(2u);
            const std::vector<uint32_t> ds4_other = {41u, 42u, 43u, 44u, 45u, 46u, 47u, 48u};
            (void) ds4_m.forward(ds4_other.data(), static_cast<uint32_t>(ds4_other.size()));
            ds4_m.select_slot(1u);
            require(ds4_m.prefix_pool_stats().evictions > 0u,
                    "F07/F21 real DS4 eviction pressure actually evicted unpinned block-1 streams");
            (void) ds4_m.forward(ds4_alt4.data(), static_cast<uint32_t>(ds4_alt4.size()));
            const std::vector<float> ds4_got_lg = ds4_m.forward(&ds4_probe, 1u);
            require(vec_bit_equal(ds4_got_lg, ds4_ref_lg),
                    "F07/F21 real DS4 attach+rewind+switch+continue matches solo DS4 reference bit-for-bit");
            ds4_m.free_slot(2u);
            ds4_m.free_slot(1u);
            require(ds4_m.prefix_pool_stats().pinned_blocks == 0u,
                    "F07/F21 real DS4 zero leaked pins after freeing all slots");
        }
    }

    // 5. Live cpu_model multi-slot B1 repro with PRE-PARKED empty slot B (Finding 01/21):
    //    Pre-create and park empty slot B BEFORE A seals; A seals block [0..4) + writes suffix [4..6).
    //    Switch to pre-parked empty slot B -> write DIFFERENT short prompt (< block_tokens=4) into rows [0..2).
    //    Switch back to slot A -> MUST reload A's prefix cleanly. Logits must equal solo ref bit-for-bit.
    {
        MiniModelFixture fx(gguf_path);

        const std::vector<uint32_t> prompt_a = {3, 7, 11, 15, 19, 23};
        const std::vector<uint32_t> prompt_b = {41, 43};  // shorter than B=4!
        const uint32_t next_a = 29u;

        // Private solo reference for A.
        maya::e2e::cpu_model ref = fx.make_model();
        (void) ref.forward(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()));
        const std::vector<float> ref_logits = ref.forward(&next_a, 1u);

        // Shared-prefix multi-slot run with PRE-PARKED empty slot B.
        maya::e2e::cpu_model shared = fx.make_model();
        shared.set_prefix_sharing(true, /*block_tokens=*/4u);
        shared.select_slot(1u);  // pre-create and park empty slot B FIRST!
        shared.select_slot(0u);
        (void) shared.forward(prompt_a.data(), 4u);
        std::vector<uint8_t> snap_pos4;
        shared.save_fixed_state(snap_pos4);
        const std::vector<float> tap_pos4 = shared.last_tap(0u);
        require(!tap_pos4.empty(), "D6/F20 cpu_model records last_tap at pos 4");
        (void) shared.forward(prompt_a.data() + 4u, 2u);
        const std::vector<float> tap_pos6 = shared.last_tap(0u);
        require(!vec_bit_equal(tap_pos4, tap_pos6), "D6/F20 last_tap changes between pos 4 and pos 6");
        // Park A (seals block [0..4)) and switch to pre-parked empty slot B.
        shared.select_slot(1u);
        require(shared.position() == 0u, "B1 pre-parked empty slot B starts at pos 0");
        (void) shared.forward(prompt_b.data(), static_cast<uint32_t>(prompt_b.size()));
        // Switch back to A and decode next_a.
        shared.select_slot(0u);
        require(shared.position() == prompt_a.size(), "B1 slot A position preserved");
        const std::vector<float> got_logits = shared.forward(&next_a, 1u);
        require(vec_bit_equal(ref_logits, got_logits),
                "B1 slot A logits after pre-parked empty-slot short overwrite match solo ref bit-for-bit");

        // Finding 20: restore_fixed_state restores last_tap cleanly to pos 4 (not stale pos 6/7)!
        const std::vector<uint32_t> alt_tail = {51, 53};
        maya::e2e::cpu_model ref_rew = fx.make_model();
        const std::vector<uint32_t> rew_seq = {3, 7, 11, 15, 51, 53};
        const std::vector<float> ref_rew_logits = ref_rew.forward(rew_seq.data(), static_cast<uint32_t>(rew_seq.size()));

        shared.select_slot(0u);
        shared.restore_fixed_state(snap_pos4.data(), snap_pos4.size());
        require(vec_bit_equal(shared.last_tap(0u), tap_pos4),
                "F20 cpu_model restore_fixed_state restores accepted last_tap bit-for-bit");
        const std::vector<float> got_rew_logits = shared.forward(alt_tail.data(), static_cast<uint32_t>(alt_tail.size()));
        require(vec_bit_equal(ref_rew_logits, got_rew_logits),
                "B1 restore_fixed_state rewind + overwrite logits match solo reference bit-for-bit");

        // Finding 20: unrelated load_state replaces last_tap cleanly (no stale tap from previous owner).
        shared.select_slot(1u);
        const std::vector<float> tap_b = shared.last_tap(0u);
        std::vector<uint8_t> state_b;
        shared.save_state(state_b);
        shared.select_slot(0u);
        shared.load_state(state_b.data(), state_b.size());
        require(vec_bit_equal(shared.last_tap(0u), tap_b),
                "F20 cpu_model load_state replaces last_tap with loaded owner's tap");

        shared.free_slot(1u);
        shared.free_slot(0u);
        require(shared.prefix_pool_stats().pinned_blocks == 0u,
                "B1/D3 all prefix pool pins released after freeing slots");
    }

    // 6. Adversarial Findings 01, 09, 10, 11, 21: CPU batch workers with differently steered slots
    //    (non-collinear directions proving different solo logits, forced lane reassignment before
    //    reversed order, main slot preservation on success, and allow_prefix_seal=false no-seal check).
    {
        MiniModelFixture fx(gguf_path);
        auto make_steer_table = [&](int variant) {
            q4::steer_table st{};
            st.kind = q4::steer_kind::ablation;
            st.n_embd = static_cast<int32_t>(kE);
            st.add = false;
            st.scale.assign(4u, 0.75f);  // identical non-zero scale across non-collinear tables
            st.dir.assign(4u * kE, 0.0f);
            for (uint32_t l = 0; l < 4u; ++l) {
                for (uint32_t j = 0; j < kE; ++j) {
                    float w = 0.0f;
                    if (variant == 0) {
                        w = ((j + l) % 2u == 0u) ? 1.0f : -0.5f;
                    } else {
                        // Genuinely non-collinear direction (NOT negated -dir!) so ablation projection differs.
                        static const float pat[4] = {0.25f, 1.0f, -0.75f, 0.5f};
                        w = pat[(j + 3u * l) & 3u];
                    }
                    st.dir[l * kE + j] = w;
                }
            }
            return st;
        };
        const q4::steer_table steer_a = make_steer_table(0);
        const q4::steer_table steer_b = make_steer_table(1);  // same scale 0.75, non-collinear direction!
        const std::vector<uint32_t> same_prefix = {3, 7, 11, 15, 19, 23};
        const uint32_t dec_tok = 31u;
        const uint32_t dec_tok2 = 37u;
        const uint32_t dec_tok3 = 41u;

        // Independent solo references: unsteered vs steered (dir A) vs steered (non-collinear dir B).
        maya::e2e::cpu_model ref_off = fx.make_model();
        ref_off.set_steer(steer_a);
        ref_off.set_ablate_active(false);
        (void) ref_off.forward(same_prefix.data(), static_cast<uint32_t>(same_prefix.size()));
        const std::vector<float> ref_off_lg1 = ref_off.forward(&dec_tok, 1u);
        const std::vector<float> ref_off_lg2 = ref_off.forward(&dec_tok2, 1u);
        const std::vector<float> ref_off_lg3 = ref_off.forward(&dec_tok3, 1u);

        maya::e2e::cpu_model ref_on = fx.make_model();
        ref_on.set_steer(steer_a);
        ref_on.set_ablate_active(true);
        (void) ref_on.forward(same_prefix.data(), static_cast<uint32_t>(same_prefix.size()));
        const std::vector<float> ref_on_lg1 = ref_on.forward(&dec_tok, 1u);
        const std::vector<float> ref_on_lg2 = ref_on.forward(&dec_tok2, 1u);
        const std::vector<float> ref_on_lg3 = ref_on.forward(&dec_tok3, 1u);
        require(!vec_bit_equal(ref_off_lg1, ref_on_lg1),
                "F01 sanity: steered vs unsteered solo logits differ");

        maya::e2e::cpu_model ref_b = fx.make_model();
        ref_b.set_steer(steer_b);
        ref_b.set_ablate_active(true);
        const std::vector<float> ref_b_lg = ref_b.forward(same_prefix.data(), static_cast<uint32_t>(same_prefix.size()));
        const std::vector<float> ref_b_lg1 = ref_b.forward(&dec_tok, 1u);
        require(!vec_bit_equal(ref_on_lg1, ref_b_lg1),
                "F21 non-collinear directions steer_a vs steer_b produce different solo logits");

        // Shared-prefix multi-slot model: seal identical first block under BOTH ablate=false (slot 0)
        // and ablate=true (slot 1), leave main object UNSTEERED on slot 2, then run decode_batch in BOTH orders!
        maya::e2e::cpu_model m = fx.make_model();
        m.set_prefix_sharing(true, /*block_tokens=*/4u);
        m.set_steer(steer_a);
        m.select_slot(0u);
        m.set_ablate_active(false);
        (void) m.forward(same_prefix.data(), static_cast<uint32_t>(same_prefix.size()));
        m.select_slot(1u);
        m.set_ablate_active(true);
        (void) m.forward(same_prefix.data(), static_cast<uint32_t>(same_prefix.size()));
        // Park slot 1 and leave main object UNSTEERED on empty slot 2 so BOTH slots 0 and 1 are parked!
        m.select_slot(2u);
        m.set_ablate_active(false);

        // Order 1: {slot 1 steered, slot 0 unsteered} (steered slot binds to worker while main is unsteered!).
        const auto br1 = m.decode_batch({
            {1u, dec_tok, /*active=*/true, /*ablate=*/true, /*want_logits=*/true},
            {0u, dec_tok, /*active=*/true, /*ablate=*/false, /*want_logits=*/true},
        });
        require(m.active_slot() == 2u, "F09 cpu_model decode_batch preserves main active_slot() on success");
        require(vec_bit_equal(br1.logits[0], ref_on_lg1),
                "F01 decode_batch order 1: parked steered worker reloads steered prefix bit-for-bit");
        require(vec_bit_equal(br1.logits[1], ref_off_lg1),
                "F01 decode_batch order 1: parked unsteered worker reloads unsteered prefix bit-for-bit");

        // Force lane eviction/reassignment BEFORE reversed order by explicitly flushing both slots into main!
        m.select_slot(0u);
        m.select_slot(1u);
        m.select_slot(2u);
        m.set_ablate_active(false);

        // Order 2: reversed order {slot 0 unsteered, slot 1 steered} after forced lane reassignment!
        const auto br2 = m.decode_batch({
            {0u, dec_tok2, /*active=*/true, /*ablate=*/false, /*want_logits=*/true},
            {1u, dec_tok2, /*active=*/true, /*ablate=*/true, /*want_logits=*/true},
        });
        require(m.active_slot() == 2u, "F09 cpu_model decode_batch preserves main active_slot() after reassignment");
        require(vec_bit_equal(br2.logits[0], ref_off_lg2),
                "F01/F21 decode_batch order 2 after lane reassignment: unsteered matches solo ref bit-for-bit");
        require(vec_bit_equal(br2.logits[1], ref_on_lg2),
                "F01/F21 decode_batch order 2 after lane reassignment: steered matches solo ref bit-for-bit");

        // Flush lanes back into main slots and verify NEXT solo logits on BOTH slots match solo ref bit-for-bit!
        m.select_slot(0u);
        m.set_ablate_active(false);
        const std::vector<float> post_flush_off = m.forward(&dec_tok3, 1u);
        require(vec_bit_equal(post_flush_off, ref_off_lg3),
                "F21 post-flush solo logits on unsteered slot 0 match solo ref bit-for-bit");
        m.select_slot(1u);
        m.set_ablate_active(true);
        const std::vector<float> post_flush_on = m.forward(&dec_tok3, 1u);
        require(vec_bit_equal(post_flush_on, ref_on_lg3),
                "F21 post-flush solo logits on steered slot 1 match solo ref bit-for-bit");

        // Equal scales, non-collinear directions (steer_a vs steer_b): shared prefix MUST NOT cross-contaminate!
        m.select_slot(3u);
        m.set_steer(steer_b);
        m.set_ablate_active(true);
        const uint64_t reused_before_b = m.prefix_tokens_reused();
        const std::vector<float> got_b_lg = m.forward(same_prefix.data(), static_cast<uint32_t>(same_prefix.size()));
        require(m.prefix_tokens_reused() == reused_before_b,
                "F01/D3 equal-scale non-collinear table does NOT reuse steer_a prefix block");
        require(vec_bit_equal(got_b_lg, ref_b_lg),
                "F01/D3 equal-scale non-collinear forward matches solo ref bit-for-bit");

        // Finding 11: allow_prefix_seal=false prevents temporary request from sealing blocks into PrefixBlockPool!
        {
            maya::e2e::cpu_model no_seal = fx.make_model();
            no_seal.set_prefix_sharing(true, /*block_tokens=*/4u);
            const uint32_t fresh_blk[4] = {21u, 22u, 23u, 24u};
            (void) no_seal.forward(fresh_blk, 4u, /*allow_prefix_attach=*/true, /*allow_prefix_seal=*/false);
            no_seal.select_slot(1u);  // park slot 0
            require(no_seal.prefix_pool_stats().hot_blocks == 0u && no_seal.prefix_pool_stats().pinned_blocks == 0u,
                    "F11 cpu_model forward(allow_prefix_seal=false) seals zero prefix blocks");
            no_seal.free_slot(1u);
            no_seal.free_slot(0u);
        }

        // Finding 10: forward_embd pre-write steering check keeps mixed-steering suffix private.
        maya::e2e::cpu_model emb_m = fx.make_model();
        emb_m.set_prefix_sharing(true, /*block_tokens=*/4u);
        emb_m.set_steer(steer_a);
        emb_m.select_slot(0u);
        emb_m.set_ablate_active(false);
        (void) emb_m.forward(same_prefix.data(), 4u);  // seals block 0 unsteered
        emb_m.set_ablate_active(true);  // flip steering BEFORE embedding write!
        std::vector<float> dummy_emb(kE, 0.05f);
        (void) emb_m.forward_embd(dummy_emb.data(), 1u);
        // Extend to 8 tokens so a second block would seal if mixed-private flag hadn't fired!
        const uint32_t pad3[3] = {1u, 2u, 3u};
        const uint64_t blocks_before_park = emb_m.prefix_pool_stats().hot_blocks;
        (void) emb_m.forward(pad3, 3u);
        emb_m.select_slot(1u);
        require(emb_m.prefix_pool_stats().hot_blocks == blocks_before_park,
                "F10 forward_embd after steering flip marks slot mixed-private so later blocks stay private");

        // Finding 31 + 24-ordering: Post-2-owner-batch BEFORE-flush observations when main active_slot
        // IS one of the two batched owners (last_tap, shared_prefix_tokens, active_slot_count),
        // AND invalid copy_slot / verify_batch_mtp IDs rejected before flushing lanes!
        {
            maya::e2e::cpu_model obs = fx.make_model();
            obs.set_prefix_sharing(true, /*block_tokens=*/4u);
            obs.select_slot(0u);
            (void) obs.forward(same_prefix.data(), static_cast<uint32_t>(same_prefix.size()));
            obs.select_slot(1u);
            (void) obs.forward(same_prefix.data(), static_cast<uint32_t>(same_prefix.size()));
            // Return main active_slot to 0 so main active_slot IS included in the 2-owner batch!
            obs.select_slot(0u);
            (void) obs.decode_batch({
                {0u, dec_tok, /*active=*/true, /*ablate=*/false, /*want_logits=*/true},
                {1u, dec_tok, /*active=*/true, /*ablate=*/false, /*want_logits=*/true},
            });
            // Observe BEFORE any flushing accessor (including direct batch_lane_flush_count(), Finding 24/31)!
            const uint64_t flushes_before = obs.batch_lane_flush_count();
            const std::vector<float> pre_flush_tap = obs.last_tap(0u);
            const uint32_t pre_flush_shared = obs.shared_prefix_tokens();
            const uint32_t pre_flush_cnt = obs.active_slot_count();
            // Reject invalid slot IDs cleanly BEFORE flushing lanes (direct flush counter delta == 0!).
            bool bad_copy = false;
            try { obs.copy_slot(0u, 1024u); } catch (const std::out_of_range &) { bad_copy = true; }
            bool bad_self_oob = false;
            try { obs.copy_slot(1024u, 1024u); } catch (const std::out_of_range &) { bad_self_oob = true; }
            bool bad_verify = false;
            try {
                (void) obs.verify_batch_mtp({{UINT32_MAX, {1u}, true, false, false, false, nullptr}}, false);
            } catch (const std::out_of_range &) {
                bad_verify = true;
            }
            const uint64_t flushes_after_oob = obs.batch_lane_flush_count();
            require(bad_copy && bad_self_oob && bad_verify && flushes_after_oob == flushes_before,
                    "F24/F31 invalid copy_slot and verify_batch_mtp IDs rejected with ZERO batch lane flushes");
            // Now force flush via position() and compare BEFORE vs AFTER observations!
            const uint32_t pos_after = obs.position();
            const uint64_t flushes_after_pos = obs.batch_lane_flush_count();
            const std::vector<float> post_flush_tap = obs.last_tap(0u);
            const uint32_t post_flush_shared = obs.shared_prefix_tokens();
            const uint32_t post_flush_cnt = obs.active_slot_count();
            require(pos_after == static_cast<uint32_t>(same_prefix.size()) + 1u &&
                        flushes_after_pos == flushes_before + 1u &&
                        !pre_flush_tap.empty() && vec_bit_equal(pre_flush_tap, post_flush_tap) &&
                        pre_flush_shared == post_flush_shared && pre_flush_shared == 4u &&
                        pre_flush_cnt == 2u && post_flush_cnt == 2u,
                    "F31 pre-flush last_tap, shared_prefix_tokens, active_slot_count, and direct flush counter verified");
            obs.free_slot(1u);
            obs.free_slot(0u);
        }

        m.free_slot(3u);
        m.free_slot(2u);
        m.free_slot(1u);
        m.free_slot(0u);
        emb_m.free_slot(1u);
        emb_m.free_slot(0u);
        require(m.prefix_pool_stats().pinned_blocks == 0u && emb_m.prefix_pool_stats().pinned_blocks == 0u,
                "F01/F10 zero leaked prefix pool pins after cleanup");
    }
}

// -----------------------------------------------------------------------------
// B4 / F1: Immutable ping-pong pointers across StepGraph recoverable retry + 64-bit hash
// -----------------------------------------------------------------------------

class RetryMockDevOps final : public q4_dev_ops {
public:
    enum class FailKind { None, RecoverableEnd, RecoverableInstantiate, UnrecoverableLaunch };
    FailKind fail_kind = FailKind::None;
    bool fail_once = true;
    int begin_calls = 0;
    int end_calls = 0;
    int launch_calls = 0;
    int free_calls = 0;
    int last_ended_id = -1;
    std::vector<int> launched_ids;
    std::vector<int> freed_ids;
    std::function<void()> on_before_fail_end;

    int n_devices() const override { return 1; }
    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index     = dev;
        di.backend   = "mock";
        di.name      = "RetryMockGPU";
        di.arch      = "mock";
        di.mem_total = 16ull << 30;
        di.mem_free  = 14ull << 30;
        di.max_alloc = 4ull << 30;
        di.graphs    = true;
        return di;
    }
    void *alloc(int, size_t bytes, q4_mem) override { return std::calloc(1, bytes ? bytes : 1); }
    void release(int, void *p, q4_mem) override { std::free(p); }
    void copy(const q4_launch &, void *dst, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }
    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (n > 0) std::memset(dst, byte, n);
    }
    int event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override {
        require(!in_cap_, "no nested graph_begin");
        ++begin_calls;
        in_cap_ = true;
    }
    int graph_end(const q4_launch &) override {
        require(in_cap_, "graph_end requires graph_begin");
        ++end_calls;
        in_cap_ = false;
        if (fail_kind == FailKind::RecoverableEnd || fail_kind == FailKind::RecoverableInstantiate) {
            if (on_before_fail_end) on_before_fail_end();
            const FailKind k = fail_kind;
            if (fail_once) fail_kind = FailKind::None;
            if (k == FailKind::RecoverableEnd) {
                throw q4::error("q4g_ctx: StreamEndCapture: stream capture invalidated");
            }
            throw q4::error("q4g_ctx: graph_instantiate: out of memory");
        }
        last_ended_id = ++next_id_;
        return last_ended_id;
    }
    void graph_launch(const q4_launch &, int id) override {
        ++launch_calls;
        launched_ids.push_back(id);
        if (fail_kind == FailKind::UnrecoverableLaunch) {
            throw q4::error("q4g_ctx: GraphLaunch: illegal memory access");
        }
    }
    void graph_free(int id) override {
        ++free_calls;
        freed_ids.push_back(id);
    }

    void mm(const q4_launch &, const q4a_mm &) override {}
    void quant_q8(const q4_launch &, const q4a_mm &) override {}
    void norm(const q4_launch &, const q4a_norm &) override {}
    void rope(const q4_launch &, const q4a_rope &) override {}
    void elem(const q4_launch &, const q4a_elem &) override {}
    void steer(const q4_launch &, const q4a_steer &) override {}
    void hc_up_mix(const q4_launch &, const q4a_hc &) override {}
    void hc_combine(const q4_launch &, const q4a_hc &) override {}
    void router(const q4_launch &, const q4a_router &) override {}
    void moe_count(const q4_launch &, const q4a_moe &) override {}
    void moe_scan(const q4_launch &, const q4a_moe &) override {}
    void moe_fill(const q4_launch &, const q4a_moe &) override {}
    void moe_up(const q4_launch &, const q4a_moe &) override {}
    void moe_down(const q4_launch &, const q4a_moe &) override {}
    void attn_prep(const q4_launch &, const q4a_attn_prep &) override {}
    void qsa_pool(const q4_launch &, const q4a_qsa &) override {}
    void qsa_score(const q4_launch &, const q4a_qsa &) override {}
    void qsa_topk(const q4_launch &, const q4a_qsa &) override {}
    void attn(const q4_launch &, const q4a_attn &) override {}
    void attn_merge(const q4_launch &, const q4a_attn &) override {}
    void gdn_conv(const q4_launch &, const q4a_gdn &) override {}
    void gdn_prep(const q4_launch &, const q4a_gdn &) override {}
    void gdn_scan(const q4_launch &, const q4a_gdn &) override {}
    void gdn_wy(const q4_launch &, const q4a_gdn &) override {}
    void gdn_out(const q4_launch &, const q4a_gdn &) override {}
    void ple_gate(const q4_launch &, const q4a_ple &) override {}
    void ple_conv(const q4_launch &, const q4a_ple &) override {}
    void embed(const q4_launch &, const q4a_head &) override {}
    void mtp_in(const q4_launch &, const q4a_head &) override {}
    void draft_pick(const q4_launch &, const q4a_head &) override {}
    void decode_rows(const q4_launch &, const q4a_mm &) override {}
    void selftest(const q4_launch &, const q4a_selftest &) override {}
    void norm_rope_ext(const q4_launch &, const maya_norm_rope_desc &) override {}
    void epilogue_ext(const q4_launch &, const maya_epilogue_desc &) override {}
    void kda_ext(const q4_launch &, const maya_kda_desc &) override {}
    void mla_ext(const q4_launch &, const maya_mla_desc &) override {}
    void msa_ext(const q4_launch &, const maya_msa_desc &) override {}
    void swa_ext(const q4_launch &, const maya_swa_desc &) override {}
    void hc_stream_ext(const q4_launch &, const maya_hc_stream_desc &) override {}
    void kv_step_ext(const q4_launch &, const maya_kv_step_desc &) override {}
    void ik2_ext(const q4_launch &, const q4a_ik2 &) override {}
    void nc_ext(const q4_launch &, const q4a_nc &) override {}
    void glm53_ext(const q4_launch &, const q4a_glm53 &) override {}
    void ds4_ext(const q4_launch &, const q4a_ds4 &) override {}
    void hy4_ext(const q4_launch &, const q4a_hy4 &) override {}

private:
    bool in_cap_ = false;
    int next_id_ = 0;
};

void test_b4_f1_ping_pong_and_restriction_hash() {
    // 1. Recoverable graph_end and graph_instantiate failures: emitter runs twice
    //    (failed capture + eager retry); BOTH invocations MUST see exact (A, B),
    //    never swapped (B, A), even when B is poisoned before retry!
    for (int mode = 0; mode < 2; ++mode) {
        RetryMockDevOps ops;
        ops.fail_kind = (mode == 0) ? RetryMockDevOps::FailKind::RecoverableEnd
                                    : RetryMockDevOps::FailKind::RecoverableInstantiate;
        maya::exec::StepGraph sg;
        sg.init(ops, 0, 16u, /*enabled=*/true);

        float buf_a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float buf_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float *cur = buf_a;
        float *alt = buf_b;

        ops.on_before_fail_end = [&]() {
            // Poison buf_b right before capture fails; if retry reversed A/B it would read -999!
            for (float &v : buf_b) v = -999.0f;
        };

        int emit_calls = 0;
        const q4_launch launch{0, q4_queue_compute, {}};
        const maya::exec::StepGraphKey key{64u, 0u, 0u, 1u};
        maya::exec::run_ping_pong_segment(
            cur, alt, /*use_segment=*/true,
            [&](auto &&emit_fn) { sg.run_segment(launch, 7u, key, emit_fn); },
            [&](float *in_h, float *out_h) {
                ++emit_calls;
                require(in_h == buf_a && out_h == buf_b,
                        "B4 capture and eager retry must both read immutable A and write B");
                for (int i = 0; i < 4; ++i) out_h[i] = in_h[i] * 10.0f;
            });

        require(emit_calls == 2, "B4 emitter executed once for failed capture and once for eager retry");
        require(cur == buf_b && alt == buf_a, "B4 host pointers swapped exactly once after eager retry succeeded");
        require(cur[0] == 10.0f && cur[3] == 40.0f, "B4 output buffer holds clean eager retry result from A");
    }

    // 2. StepGraph::run_segment_ping_pong on unrecoverable launch error must NOT swap host pointers.
    {
        RetryMockDevOps ops;
        ops.fail_kind = RetryMockDevOps::FailKind::UnrecoverableLaunch;
        maya::exec::StepGraph sg;
        sg.init(ops, 0, 16u, /*enabled=*/true);
        float buf_a[2] = {5.0f, 6.0f};
        float buf_b[2] = {0.0f, 0.0f};
        float *cur = buf_a;
        float *alt = buf_b;
        bool threw = false;
        try {
            sg.run_segment_ping_pong(
                q4_launch{0, q4_queue_compute, {}}, 9u, maya::exec::StepGraphKey{64u, 0u, 0u, 1u}, cur, alt,
                [](float *in_h, float *out_h) { out_h[0] = in_h[0]; out_h[1] = in_h[1]; });
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw, "B4 unrecoverable launch error rethrows");
        require(cur == buf_a && alt == buf_b, "B4 unrecoverable error leaves host pointers unswapped");
    }

    // 3. 64-bit source restriction vector hash (F1): no bit-31 with_argmax collision, no mod-32 folding.
    {
        std::vector<uint8_t> none(40u, 0u);
        std::vector<uint8_t> s0(40u, 0u);   s0[0] = 1u;
        std::vector<uint8_t> s31(40u, 0u);  s31[31] = 1u;
        std::vector<uint8_t> s32(40u, 0u);  s32[32] = 1u;
        std::vector<uint8_t> s39(40u, 0u);  s39[39] = 1u;

        const uint64_t h_none_f = maya::exec::hash_source_restriction_vector(none, 0ull);
        const uint64_t h_none_t = maya::exec::hash_source_restriction_vector(none, 1ull);
        const uint64_t h_s31_f  = maya::exec::hash_source_restriction_vector(s31, 0ull);
        const uint64_t h_s31_t  = maya::exec::hash_source_restriction_vector(s31, 1ull);
        const uint64_t h_s0_f   = maya::exec::hash_source_restriction_vector(s0, 0ull);
        const uint64_t h_s32_f  = maya::exec::hash_source_restriction_vector(s32, 0ull);
        const uint64_t h_s39_f  = maya::exec::hash_source_restriction_vector(s39, 0ull);

        require(h_none_t != h_s31_f, "F1 source 31 must not collide with with_argmax");
        require(h_s31_f != h_s31_t, "F1 with_argmax must distinguish source 31 graphs");
        require(h_s0_f != h_s32_f, "F1 source 32 must not fold onto source 0");
        require(h_s39_f != h_none_f && h_s39_f != h_s32_f, "F1 high source index >31 is distinct");
    }

    // 4. Finding 15: SourceCaptureDescriptor exact equality behind hash (covers per-source cap, mode, generations).
    {
        maya::exec::SourceCaptureDescriptor d1{};
        d1.with_argmax = true;
        d1.all_logits = false;
        d1.hc_mult = 4u;
        d1.cand_blk = 64u;
        d1.cand_topk = 32u;
        d1.expert_residency_gen = 11u;
        d1.scratch_gen = 2u;
        d1.slot_storage_gen = 7u;
        d1.owner_lifetime = 1u;
        d1.restricted = {0u, 1u};
        d1.source_kv_caps = {64u, 128u};
        d1.source_store_ptrs = {0x1000ull, 0x2000ull};
        auto d2 = d1;
        require(d1 == d2 && d1.hash64() == d2.hash64(), "F15 identical SourceCaptureDescriptors compare equal");
        d2.source_kv_caps[0] = 96u;  // same max capacity (128), different per-source capacity!
        require(d1 != d2, "F15 SourceCaptureDescriptor rejects differing per-source capacity");
        d2 = d1;
        d2.slot_storage_gen = 8u;
        require(d1 != d2, "F15 SourceCaptureDescriptor rejects differing slot storage generation");
        d2 = d1;
        d2.scratch_gen = 3u;
        require(d1 != d2, "F15 SourceCaptureDescriptor rejects differing scratch generation");
        // Finding 15: Mode booleans (with_argmax, all_logits) are strictly part of exact equality.
        d2 = d1;
        d2.with_argmax = false;
        require(d1 != d2 && d1.hash64() != d2.hash64(), "F15 SourceCaptureDescriptor distinguishes with_argmax");
        d2 = d1;
        d2.all_logits = true;
        require(d1 != d2 && d1.hash64() != d2.hash64(), "F15 SourceCaptureDescriptor distinguishes all_logits");
    }

    // 5. Findings 16 & 21: StepGraph warm hit, key transition, EXACT invalidated handle identity,
    //    zero publication/launch of invalidated handle, exact single recapture, and subsequent reuse!
    {
        RetryMockDevOps ops;
        maya::exec::StepGraph sg;
        sg.init(ops, 0, 16u, /*enabled=*/true);
        const q4_launch launch{0, q4_queue_compute, {}};
        const maya::exec::StepGraphKey k1{64u, 0u, 0u, 1u};
        const maya::exec::StepGraphKey k2{128u, 0u, 0u, 1u};

        sg.run_segment(launch, 3u, k1, []() {});
        const int id_k1 = ops.last_ended_id;
        sg.run_segment(launch, 3u, k1, []() {});  // warm hit
        sg.run_segment(launch, 3u, k2, []() {});  // key change -> recapture + free old
        const int id_k2 = ops.last_ended_id;
        require(ops.begin_calls == 2 && ops.launch_calls == 3 && ops.free_calls == 1 &&
                    ops.freed_ids == std::vector<int>({id_k1}) &&
                    ops.launched_ids == std::vector<int>({id_k1, id_k1, id_k2}),
                "F16/F21 StepGraph warm hit and key-change exact handle reuse verified");

        // Adversarial capture-time invalidation: emit_fn invalidates the StepGraph mid-capture!
        // Assert exact invalidated handle ID is freed, NEVER launched, NEVER published!
        const uint64_t caps_before_inv = sg.stats().captures;
        sg.run_segment(launch, 5u, k2, [&]() { sg.invalidate(); });
        const int invalidated_id = ops.last_ended_id;
        require(invalidated_id > id_k2, "F16/F21 capture-time invalidation produced a distinct local handle");
        require(std::count(ops.freed_ids.begin(), ops.freed_ids.end(), invalidated_id) == 1,
                "F16/F21 exact invalidated handle ID was freed exactly once");
        require(std::find(ops.launched_ids.begin(), ops.launched_ids.end(), invalidated_id) == ops.launched_ids.end(),
                "F16/F21 invalidated handle ID was NEVER launched");
        require(!sg.has_segment(5u, k2),
                "F16/F21 invalidated handle was NEVER published into StepGraph");

        // Verify exact single recapture + subsequent warm reuse!
        const uint64_t caps_after_inv = sg.stats().captures;
        require(caps_after_inv == caps_before_inv,
                "F16/F21 discarded invalidated handle did not increment published capture count");
        sg.run_segment(launch, 5u, k2, []() {});
        const int fresh_id = ops.last_ended_id;
        require(fresh_id != invalidated_id && sg.stats().captures == caps_after_inv + 1u &&
                    sg.has_segment(5u, k2) && ops.launched_ids.back() == fresh_id,
                "F16/F21 StepGraph performs exact single recapture after capture-time invalidation");
        const int launches_before_reuse = ops.launch_calls;
        sg.run_segment(launch, 5u, k2, []() {});  // warm reuse
        require(sg.stats().captures == caps_after_inv + 1u &&
                    ops.launch_calls == launches_before_reuse + 1 &&
                    ops.launched_ids.back() == fresh_id,
                "F16/F21 StepGraph reuses exact recaptured handle on subsequent call");
    }

    // 6. Finding 08: BatchSlotMapping copy preserves mixed low/high physical slot metadata across boundaries.
    {
        const std::vector<maya::exec::BatchDecodeItem> mixed = {
            {0u, 1u, true, false, false},
            {31u, 2u, true, false, false},
            {32u, 3u, true, false, false},
            {63u, 4u, true, false, false},
            {64u, 5u, true, false, false},
            {1023u, 6u, true, false, false},
        };
        const auto v = maya::exec::validate_batch_decode_items(mixed, 64u, "test");
        maya::exec::BatchSlotMapping src{};
        src.active_mask       = v.active_mask;
        src.active_count      = static_cast<uint32_t>(v.physical_slots.size());
        src.uses_dense_mask   = v.uses_dense_mask;
        src.active_slots_hash = v.slots_hash;
        src.physical_slots    = v.physical_slots;
        maya::exec::BatchDecodeResult dst{};
        maya::exec::copy_batch_slot_mapping(dst, src);
        require(dst.uses_dense_mask && dst.active_count == 6u && dst.active_mask == 0x3fu &&
                    dst.physical_slots == std::vector<uint32_t>({0u, 31u, 32u, 63u, 64u, 1023u}) &&
                    dst.active_slots_hash == v.slots_hash,
                "F08 copy_batch_slot_mapping preserves full physical slot mapping across boundaries");
    }
}

// -----------------------------------------------------------------------------
// B6 / D4: 1-row pre-window snapshot + owner/pos/gen/init check + MTP tx
// -----------------------------------------------------------------------------

void test_b6_d4_pre_window_and_mtp_tx(const std::string &gguf_path) {
    // 1. PreWindowSnapshotMeta validation across first-ever T=1, T=4, commits, stale owner/pos/gen, init flag.
    {
        maya::exec::PreWindowSnapshotMeta m{};
        require(!m.matches(1u, 0u, 1u), "B6 unarmed meta rejects restore");

        // First-ever T=1 window when state was uninitialized (init=false).
        m.arm(/*owner=*/10u, /*pos0=*/0u, /*win_gen=*/1u, /*rows=*/1u, /*init=*/false, /*pver=*/5u);
        require(m.matches(10u, 0u, 1u), "B6 matches exact owner/pos0/gen for T=1");
        require(m.matches_full(10u, 5u, 0u, 1u, 1u, 1u), "F02/F13 matches_full verifies owner/pver/pos0/end/gen/len");
        require(!m.matches_full(10u, 6u, 0u, 1u, 1u, 1u), "F02/F13 matches_full rejects stale prefix version");
        require(!m.matches_full(10u, 5u, 0u, 2u, 1u, 1u), "F02/F13 matches_full rejects mismatched current end");
        require(!m.matches_full(10u, 5u, 0u, 1u, 1u, 2u), "F02/F13 matches_full rejects mismatched window length");
        require(m.init_flag == false, "B6 captures pre-window init=false");
        require(!m.matches(11u, 0u, 1u), "B6 rejects stale owner lifetime");
        require(!m.matches(10u, 1u, 1u), "B6 rejects mismatched pos0");
        require(!m.matches(10u, 0u, 2u), "B6 rejects stale window generation");
        m.clear();
        require(!m.valid, "B6 clear invalidates snapshot meta");

        // Later T=4 window after init became true, then intervening commit, then T=1 again.
        m.arm(10u, 12u, 2u, 4u, true, 5u);
        require(m.matches_full(10u, 5u, 12u, 16u, 2u, 4u) && m.init_flag, "B6 matches T=4 with init=true");
        m.arm(10u, 16u, 3u, 1u, true, 5u);
        require(!m.matches(10u, 12u, 2u), "B6 old generation invalidated by new arm");
        require(m.matches_full(10u, 5u, 16u, 17u, 3u, 1u), "B6 subsequent T=1 window matches new gen/pos0");
    }

    // 2. MtpProvisionalWindowState zero-keep restore (both empty and populated) + discontinuous history guard.
    {
        bool has_h = false;
        uint32_t mtp_pos = 0u;
        uint64_t owner = 0u, pver = 0u;
        maya::exec::MtpProvisionalWindowState tx{};
        tx.save(has_h, mtp_pos, owner, pver);
        // Simulate speculative overwrite during window.
        has_h = true; mtp_pos = 5u; owner = 99u; pver = 7u;
        tx.restore_on_zero_keep(has_h, mtp_pos, owner, pver);
        require(!has_h && mtp_pos == 0u && owner == 0u && pver == 0u,
                "D4 zero-keep restores initially empty MTP state");

        // Populated pre-window state.
        has_h = true; mtp_pos = 12u; owner = 42u; pver = 3u;
        tx.save(has_h, mtp_pos, owner, pver);
        has_h = false; mtp_pos = 0u; owner = 0u; pver = 0u;
        tx.restore_on_zero_keep(has_h, mtp_pos, owner, pver);
        require(has_h && mtp_pos == 12u && owner == 42u && pver == 3u,
                "D4 zero-keep restores populated pre-window MTP state");

        // Discontinuous history hole & open-window rejection (Finding 14).
        require(maya::exec::mtp_fresh_history_allowed(0u, false), "D4 fresh MTP history allowed only at pos0==0");
        require(!maya::exec::mtp_fresh_history_allowed(1u, false), "D4 fresh MTP history forbidden at pos0>0 without prev_h");
        require(maya::exec::mtp_fresh_history_allowed(1u, true), "D4 continuing MTP history allowed at pos0>0 with prev_h");
        require(!maya::exec::mtp_can_extend_history(false, 0u, 0u, 0u, 42u, 0u, 3u),
                "F14 mtp_can_extend_history is false at pos0==0 (handled by mtp_fresh_history_allowed)");
        require(!maya::exec::mtp_can_extend_history(false, 4u, 0u, 0u, 42u, 0u, 3u),
                "F14 cannot extend MTP history at pos0>0 without prev_h");
        require(!maya::exec::mtp_can_extend_history(true, 4u, 2u, 42u, 42u, 3u, 3u),
                "F14 rejects extending MTP history across missing position gap");
        require(!maya::exec::mtp_can_extend_history(true, 4u, 3u, 41u, 42u, 3u, 3u),
                "F14 rejects extending MTP history across owner mismatch");
        require(!maya::exec::mtp_can_extend_history(true, 4u, 3u, 42u, 42u, 2u, 3u),
                "F14 rejects extending MTP history across prefix version mismatch");
        require(maya::exec::mtp_can_extend_history(true, 4u, 3u, 42u, 42u, 3u, 3u),
                "F14 allows exact contiguous MTP history extension");
        require(maya::exec::mtp_draft_history_ready(true, 13u, 12u, 42u, 42u, 3u, 3u, false),
                "D4 contiguous matching owner/prefixver history is ready");
        require(!maya::exec::mtp_draft_history_ready(true, 13u, 12u, 42u, 42u, 3u, 3u, true),
                "F14 rejects drafting during open verification window");
        require(!maya::exec::mtp_draft_history_ready(true, 13u, 10u, 42u, 42u, 3u, 3u),
                "D4 discontinuous mtp_pos gap rejected");
        require(!maya::exec::mtp_draft_history_ready(true, 13u, 12u, 41u, 42u, 3u, 3u),
                "D4 wrong slot owner lifetime rejected");
        require(!maya::exec::mtp_draft_history_ready(true, 13u, 12u, 42u, 42u, 2u, 3u),
                "D4 stale prefix version rejected");
    }

    // 3. Live cpu_model B6 & Finding 02:
    //    - T=1 keep=0 from pos0==0 and pos0>0
    //    - 4-row window followed by 1-row window
    //    - Unarmed window_keep(position) refused unconditionally
    //    - Load-over-window retires pending window (never installs A's recurrent state on B!)
    //    - Foreign same-length fixed-only restore rejected while valid copy/load same-prefix fixed restore succeeds
    //    - CPU load_state clears stale seal key and mixed-steering flag
    {
        MiniModelFixture fx(gguf_path);

        // Case A: first-ever T=1 record_window at pos0 == 0, keep == 0 -> then run real prompt.
        const std::vector<uint32_t> real_prompt = {5, 9, 13, 17};
        maya::e2e::cpu_model ref0 = fx.make_model();
        const std::vector<float> ref0_lg = ref0.forward(real_prompt.data(), static_cast<uint32_t>(real_prompt.size()));

        maya::e2e::cpu_model m0 = fx.make_model();
        const uint32_t spec_tok = 61u;
        std::vector<float> tmp_lg;
        m0.forward_all(&spec_tok, 1u, /*record_window=*/true, &tmp_lg, nullptr);
        m0.window_keep(0u);
        require(m0.position() == 0u, "B6 cpu_model T=1 keep=0 at pos0=0 restored position 0");
        const std::vector<float> got0_lg = m0.forward(real_prompt.data(), static_cast<uint32_t>(real_prompt.size()));
        require(vec_bit_equal(ref0_lg, got0_lg), "B6 cpu_model T=1 keep=0 at pos0=0 matches clean run bit-for-bit");

        // Unarmed window_keep(position) MUST throw!
        bool threw_unarmed = false;
        try {
            m0.window_keep(m0.position());
        } catch (const std::exception &) {
            threw_unarmed = true;
        }
        require(threw_unarmed, "F02 unarmed window_keep(position) throws");

        // Case B: T=1 record_window at pos0 > 0, keep == 0 -> then 4-row window partial keep -> then 1-row keep=0!
        const uint32_t next_tok = 27u;
        const std::vector<float> ref1_lg = ref0.forward(&next_tok, 1u);

        m0.forward_all(&spec_tok, 1u, /*record_window=*/true, &tmp_lg, nullptr);
        require(m0.position() == real_prompt.size() + 1u, "B6 window advanced position by 1");
        m0.window_keep(static_cast<uint32_t>(real_prompt.size()));
        require(m0.position() == real_prompt.size(), "B6 cpu_model T=1 keep=0 at pos0>0 restored pos0");
        const std::vector<float> got1_lg = m0.forward(&next_tok, 1u);
        require(vec_bit_equal(ref1_lg, got1_lg),
                "B6 cpu_model T=1 keep=0 at pos0>0 matches unmutated reference bit-for-bit");

        // 4-row window -> keep 2 -> then 1-row window -> keep 0 -> compare against clean solo reference!
        const uint32_t win4[4] = {12u, 14u, 16u, 18u};
        const uint32_t follow_tok = 22u;
        (void) ref0.forward(win4, 2u);
        const std::vector<float> ref_after_4_and_1 = ref0.forward(&follow_tok, 1u);

        m0.forward_all(win4, 4u, /*record_window=*/true, &tmp_lg, nullptr);
        m0.window_keep(static_cast<uint32_t>(real_prompt.size() + 3u));  // pos0 (5) + 2 kept = 7
        m0.forward_all(&spec_tok, 1u, /*record_window=*/true, &tmp_lg, nullptr);
        m0.window_keep(static_cast<uint32_t>(real_prompt.size() + 3u));  // keep 0 on 1-row window
        const std::vector<float> got_after_4_and_1 = m0.forward(&follow_tok, 1u);
        require(vec_bit_equal(ref_after_4_and_1, got_after_4_and_1),
                "F02/B6 4-row partial keep followed by 1-row keep=0 matches solo ref bit-for-bit");

        // Case C (Adversarial Finding 02): Load-over-window MUST retire pending verification window!
        const std::vector<uint32_t> prompt_b = {41, 43, 47, 53, 59};  // length p+1 = 5
        maya::e2e::cpu_model mb = fx.make_model();
        (void) mb.forward(prompt_b.data(), static_cast<uint32_t>(prompt_b.size()));
        std::vector<uint8_t> state_b;
        mb.save_state(state_b);
        const uint32_t probe_b = 7u;
        const std::vector<float> ref_b_next = mb.forward(&probe_b, 1u);

        maya::e2e::cpu_model ma = fx.make_model();
        (void) ma.forward(real_prompt.data(), 4u);  // pos = 4
        ma.forward_all(&spec_tok, 1u, /*record_window=*/true, &tmp_lg, nullptr);  // open window [4..5)
        ma.load_state(state_b.data(), state_b.size());  // unrelated load of length 5 over open window!
        bool threw_stale_win = false;
        try {
            ma.window_keep(4u);  // MUST FAIL (window retired by load_state)!
        } catch (const std::exception &) {
            threw_stale_win = true;
        }
        require(threw_stale_win, "F02 load-over-window retires pending verification window");
        const std::vector<float> got_b_next = ma.forward(&probe_b, 1u);
        require(vec_bit_equal(ref_b_next, got_b_next),
                "F02 loaded state B remains uncorrupted after refused stale window_keep");

        // Case D (Adversarial Finding 02): Foreign same-length fixed-only restore MUST be rejected,
        // while valid same-prefix copy_slot/load_state fixed-only restore MUST succeed!
        maya::e2e::cpu_model mf = fx.make_model();
        mf.select_slot(0u);
        (void) mf.forward(real_prompt.data(), 4u);
        std::vector<uint8_t> fixed_a4;
        mf.save_fixed_state(fixed_a4);
        (void) mf.forward(&next_tok, 1u);  // pos 5

        // Copy slot 0 -> slot 2 (same prefix on different physical slot!) -> fixed restore MUST succeed!
        mf.copy_slot(0u, 2u);
        mf.select_slot(2u);
        mf.restore_fixed_state(fixed_a4.data(), fixed_a4.size());
        require(mf.position() == 4u, "F02 valid same-prefix fixed restore across copy_slot succeeds");
        const std::vector<float> got_copied_next = mf.forward(&next_tok, 1u);
        require(vec_bit_equal(ref1_lg, got_copied_next),
                "F02 same-prefix fixed restore across copy_slot matches solo ref bit-for-bit");

        // Foreign same-length prompt B on slot 1 -> restoring fixed_a4 MUST THROW!
        mf.select_slot(1u);
        (void) mf.forward(prompt_b.data(), 5u);
        bool threw_foreign_fixed = false;
        try {
            mf.restore_fixed_state(fixed_a4.data(), fixed_a4.size());
        } catch (const std::exception &) {
            threw_foreign_fixed = true;
        }
        require(threw_foreign_fixed, "F02 foreign same-length fixed-only restore rejected");

        // Case E (Adversarial Finding 02): CPU load_state clears stale seal key and mixed-history flag!
        maya::e2e::cpu_model mc = fx.make_model();
        mc.set_prefix_sharing(true, /*block_tokens=*/4u);
        q4::steer_table st{};
        st.kind = q4::steer_kind::ablation;
        st.n_embd = static_cast<int32_t>(kE);
        st.scale.assign(4u, 0.5f);
        st.dir.assign(4u * kE, 0.25f);
        mc.set_steer(st);
        mc.select_slot(0u);
        mc.set_ablate_active(false);
        (void) mc.forward(real_prompt.data(), 4u);
        mc.set_ablate_active(true);
        (void) mc.forward(&next_tok, 1u);  // slot 0 is now mixed-steering private!
        mc.set_ablate_active(false);
        // Save a clean empty state (pos 0) and load it over the mixed-steering slot.
        // Without the Finding 02 fix, load_state leaves active_prefix_mixed_private_=true and stale seal key,
        // preventing the next 4 clean tokens from sealing into PrefixBlockPool!
        maya::e2e::cpu_model m_empty = fx.make_model();
        std::vector<uint8_t> state_empty;
        m_empty.save_state(state_empty);
        mc.load_state(state_empty.data(), state_empty.size());
        const uint64_t hot_before = mc.prefix_pool_stats().hot_blocks;
        const uint32_t clean4[4] = {11u, 13u, 15u, 17u};
        (void) mc.forward(clean4, 4u);  // reaches block boundary 4 -> MUST seal under clean unsteered key!
        mc.select_slot(1u);
        require(mc.prefix_pool_stats().hot_blocks > hot_before,
                "F02 cpu_model load_state clears stale seal key and mixed-history flag");

        // Case F (Adversarial Finding 02): Legacy Q4RS image lacking Q4SM MUST NOT synthesize
        // identical lineage hashes across independent models; positive fixed-only restore MUST fail!
        {
            std::vector<uint8_t> full_a;
            maya::e2e::cpu_model src_a = fx.make_model();
            (void) src_a.forward(real_prompt.data(), 4u);
            src_a.save_state(full_a);
            std::vector<uint8_t> full_b;
            maya::e2e::cpu_model src_b = fx.make_model();
            (void) src_b.forward(prompt_b.data(), 4u);
            src_b.save_state(full_b);

            auto strip_q4sm = [](std::vector<uint8_t> &blob) {
                // Finding 21: Structured Q4RS traversal locating Q4SM without byte-pattern scanning.
                const size_t found = locate_tag_in_q4rs(blob, maya::exec::kFullMetaTag);
                require(found != std::string::npos, "F02 Q4SM tag found in full state blob");
                blob.resize(found);
            };
            strip_q4sm(full_a);
            strip_q4sm(full_b);

            maya::e2e::cpu_model leg1 = fx.make_model();
            maya::e2e::cpu_model leg2 = fx.make_model();
            leg1.load_state(full_a.data(), full_a.size());
            leg2.load_state(full_b.data(), full_b.size());

            std::vector<uint8_t> fx_leg1;
            leg1.save_fixed_state(fx_leg1);
            bool cross_refused = false;
            try {
                leg2.restore_fixed_state(fx_leg1.data(), fx_leg1.size());
            } catch (const std::exception &) {
                cross_refused = true;
            }
            require(cross_refused,
                    "F02 portable fixed-only restore refused between independent Q4SM-less legacy loads");

            // Finding 02A: Recorded forward (record_window=true) MUST be refused upfront on a
            // Q4SM-less legacy load BEFORE mutating state!
            const std::vector<float> ref_a_after_leg = src_a.forward(&next_tok, 1u);
            bool rec_refused = false;
            try {
                std::vector<float> rec_lg;
                leg1.forward_all(&spec_tok, 1u, /*record_window=*/true, &rec_lg, nullptr);
            } catch (const std::exception &) {
                rec_refused = true;
            }
            require(rec_refused && leg1.position() == 4u,
                    "F02A recorded forward_all(record_window=true) refused upfront on Q4SM-less legacy load");
            const std::vector<float> leg1_after_refusal = leg1.forward(&next_tok, 1u);
            require(vec_bit_equal(ref_a_after_leg, leg1_after_refusal),
                    "F02A refused recorded forward left legacy owner unmutated (bit-exact next logits)");

            // Even after advancing leg1 further, positive fixed restore over unknown legacy lineage is refused!
            bool self_refused = false;
            try {
                leg1.restore_fixed_state(fx_leg1.data(), fx_leg1.size());
            } catch (const std::exception &) {
                self_refused = true;
            }
            require(self_refused,
                    "F02 positive fixed-only restore refused over unknown legacy lineage after advance");
        }

        // Case G (Adversarial Finding 25): Live cpu_model with enable_kv_ring(...) across ALL THREE
        // ring-backed attention paths (GQA + SWA + MSA coexistence on qwen38, and MLA on ling3_2),
        // plus non-ring MSA coexistence on nemochonk:
        //   1. Assert kv_stats().resident_count > 0 so real kv_store rings are proven live!
        //   2. Equal-length full replacement (fill A to p=6, load unrelated B at p=6 -> matches B bit-for-bit)
        //   3. Shorter rewind (restore_fixed_state from p=6 back to p=4 -> matches clean ring ref bit-for-bit)
        //   4. Multi-slot decode_batch worker handoff on ring-enabled cpu_model matches solo ring refs bit-for-bit!
        {
            const std::vector<uint32_t> ring_a = {3, 5, 7, 9, 11, 13};
            const std::vector<uint32_t> ring_b = {21, 23, 25, 27, 29, 31};
            const std::vector<uint32_t> alt2 = {51u, 53u};
            const std::vector<uint32_t> rew_full = {3, 5, 7, 9, 51, 53};
            const uint32_t probe = 47u;

            auto run_ring_suite = [&](const MiniModelFixture &rfx, bool expect_ring_layers, const char *label) {
                maya::e2e::cpu_model rb = rfx.make_model();
                rb.enable_kv_ring(16u, /*spill_enabled=*/false);
                (void) rb.forward(ring_b.data(), static_cast<uint32_t>(ring_b.size()));
                if (expect_ring_layers) {
                    require(rb.kv_stats().resident_count > 0u,
                            std::string("F25 ") + label + " live kv_store ring populated");
                }
                std::vector<uint8_t> state_rb;
                rb.save_state(state_rb);
                const std::vector<float> ref_rb_next = rb.forward(&probe, 1u);

                maya::e2e::cpu_model ra = rfx.make_model();
                ra.enable_kv_ring(16u, /*spill_enabled=*/false);
                (void) ra.forward(ring_a.data(), 4u);
                std::vector<uint8_t> fx_ra4;
                ra.save_fixed_state(fx_ra4);
                (void) ra.forward(ring_a.data() + 4u, 2u);

                // Shorter rewind on ring-enabled model (p=6 -> p=4 -> append alt2)!
                maya::e2e::cpu_model ref_rew = rfx.make_model();
                ref_rew.enable_kv_ring(16u, /*spill_enabled=*/false);
                const std::vector<float> ref_rew_lg =
                    ref_rew.forward(rew_full.data(), static_cast<uint32_t>(rew_full.size()));

                ra.restore_fixed_state(fx_ra4.data(), fx_ra4.size());
                require(ra.position() == 4u,
                        std::string("F25 ") + label + " restore_fixed_state rewinds cleanly to pos 4");
                const std::vector<float> got_rew_lg = ra.forward(alt2.data(), static_cast<uint32_t>(alt2.size()));
                require(vec_bit_equal(ref_rew_lg, got_rew_lg),
                        std::string("F25 ") + label + " shorter rewind + append matches clean ring ref bit-for-bit");

                // Equal-length full replacement (pos 6 of A replaced by pos 6 of B)!
                ra.load_state(state_rb.data(), state_rb.size());
                require(ra.position() == 6u,
                        std::string("F25 ") + label + " equal-length load_state sets pos 6");
                const std::vector<float> got_rb_next = ra.forward(&probe, 1u);
                require(vec_bit_equal(ref_rb_next, got_rb_next),
                        std::string("F25 ") + label + " equal-length load_state replaces ring rows (matches B bit-for-bit)");

                // Ring-enabled decode_batch worker handoff (B=2) matches solo ring refs bit-for-bit!
                maya::e2e::cpu_model rpar = rfx.make_model();
                rpar.enable_kv_ring(16u, /*spill_enabled=*/false);
                rpar.select_slot(0u);
                (void) rpar.forward(ring_a.data(), 4u);
                rpar.select_slot(1u);
                (void) rpar.forward(ring_b.data(), 4u);

                maya::e2e::cpu_model rref0 = rfx.make_model();
                rref0.enable_kv_ring(16u, /*spill_enabled=*/false);
                (void) rref0.forward(ring_a.data(), 4u);
                const std::vector<float> rref0_lg = rref0.forward(&probe, 1u);

                maya::e2e::cpu_model rref1 = rfx.make_model();
                rref1.enable_kv_ring(16u, /*spill_enabled=*/false);
                (void) rref1.forward(ring_b.data(), 4u);
                const std::vector<float> rref1_lg = rref1.forward(&probe, 1u);

                const auto rbres = rpar.decode_batch({
                    {0u, probe, true, false, true},
                    {1u, probe, true, false, true},
                });
                require(vec_bit_equal(rbres.logits[0], rref0_lg) && vec_bit_equal(rbres.logits[1], rref1_lg),
                        std::string("F25 ") + label + " decode_batch worker handoff matches solo ring refs bit-for-bit");
            };

            // 1. MSA+KDA coexistence check on existing nemochonk fixture.
            run_ring_suite(fx, /*expect_ring_layers=*/false, "msa-coexist");

            // 2. Real GQA + SWA + MSA ring fixture (qwen38 recipe).
            ScopedTempDir ring_tmp("maya_p5b_ring");
            const std::string gqa_swa_path = ring_tmp.file("mini_qwen38.gguf");
            const maya::recipe::layer_recipe q38_layers[4] = {
                {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                 static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
                {maya::recipe::mixer_gqa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                 static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_ple)},
                {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                 static_cast<uint8_t>(maya::recipe::flag_moe)},
                {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                 static_cast<uint8_t>(maya::recipe::flag_moe)},
            };
            write_mini_ring_gguf(gqa_swa_path, "qwen38", "qwen38", q38_layers,
                                 maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel, 0u);
            MiniModelFixture fx_gqa_swa(gqa_swa_path);
            run_ring_suite(fx_gqa_swa, /*expect_ring_layers=*/true, "gqa+swa");

            // 3. Real MLA ring fixture (ling3_2 recipe).
            const std::string mla_path = ring_tmp.file("mini_ling.gguf");
            const maya::recipe::layer_recipe ling_layers[4] = {
                {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
                 static_cast<uint8_t>(maya::recipe::flag_moe)},
                {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
                 static_cast<uint8_t>(maya::recipe::flag_moe)},
                {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
                 static_cast<uint8_t>(maya::recipe::flag_moe)},
                {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
                 static_cast<uint8_t>(maya::recipe::flag_moe)},
            };
            write_mini_ring_gguf(mla_path, "ling3_2", "ling", ling_layers,
                                 maya::recipe::cap_vision | maya::recipe::cap_parallel, 0u);
            MiniModelFixture fx_mla(mla_path);
            run_ring_suite(fx_mla, /*expect_ring_layers=*/true, "mla");

            // 4. Finding 25: Real ring wraparound past capacity + unbounded & bounded spill +
            //    unavailable-row rejection (NEVER fabricating all-zero rows!) + non-default
            //    formats (F16, Q8) + native vector-only ik2 reload + Finding 31 kv_resident_bytes!
            {
                const std::vector<uint32_t> wrap10 = {3, 5, 7, 9, 11, 13, 15, 17, 19, 21};

                // 4a. Real GQA+SWA ring wraparound WITH spill (ring_cells=3, 10 tokens > kWin=8 -> evictions>0 && spill_writes>0):
                //     save/reload into both small (3+spill) and large (32) rings matches clean ref bit-for-bit!
                maya::e2e::cpu_model gqa_spill = fx_gqa_swa.make_model();
                gqa_spill.enable_kv_ring(3u, /*spill_enabled=*/true, /*spill_limit_bytes=*/0u, MAYA_KV_F32);
                (void) gqa_spill.forward(wrap10.data(), 3u);
                std::vector<uint8_t> fx_pos3;
                gqa_spill.save_fixed_state(fx_pos3);
                (void) gqa_spill.forward(wrap10.data() + 3u, 7u);
                require(gqa_spill.kv_stats().evictions > 0u && gqa_spill.kv_stats().spill_writes > 0u,
                        "F25 GQA+SWA ring wraparound with spill exercised both eviction and spill");
                std::vector<uint8_t> gqa_spill_blob;
                gqa_spill.save_state(gqa_spill_blob);
                const std::vector<float> gqa_spill_ref = gqa_spill.forward(&probe, 1u);

                maya::e2e::cpu_model gqa_spill_dst = fx_gqa_swa.make_model();
                gqa_spill_dst.enable_kv_ring(3u, /*spill_enabled=*/true, /*spill_limit_bytes=*/0u, MAYA_KV_F32);
                gqa_spill_dst.load_state(gqa_spill_blob.data(), gqa_spill_blob.size());
                const std::vector<float> gqa_spill_got = gqa_spill_dst.forward(&probe, 1u);
                require(vec_bit_equal(gqa_spill_ref, gqa_spill_got),
                        "F25 GQA+SWA wrapped+spilled ring reload (ring_cells=3) matches clean ref bit-for-bit");

                maya::e2e::cpu_model gqa_big_dst = fx_gqa_swa.make_model();
                gqa_big_dst.enable_kv_ring(32u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                gqa_big_dst.load_state(gqa_spill_blob.data(), gqa_spill_blob.size());
                const std::vector<float> gqa_big_got = gqa_big_dst.forward(&probe, 1u);
                require(vec_bit_equal(gqa_spill_ref, gqa_big_got),
                        "F25 GQA+SWA wrapped+spilled ring reload into larger ring (ring_cells=32) matches clean ref bit-for-bit");

                // 4b. Bounded spill dropping oldest row (ring_cells=3, spill_limit_bytes=256) and
                //     unspilled wraparound past capacity MUST refuse instead of fabricating all-zero rows!
                {
                    maya::e2e::cpu_model gqa_nospill = fx_gqa_swa.make_model();
                    gqa_nospill.enable_kv_ring(3u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                    bool nospill_refused = false;
                    try {
                        (void) gqa_nospill.forward(wrap10.data(), 5u);
                    } catch (const std::exception &) {
                        nospill_refused = true;
                    }
                    require(nospill_refused,
                            "F25 unspilled GQA ring wraparound past capacity refuses evicted row instead of fabricating zeros");

                    maya::e2e::cpu_model gqa_tight = fx_gqa_swa.make_model();
                    gqa_tight.enable_kv_ring(3u, /*spill_enabled=*/true, /*spill_limit_bytes=*/256u, MAYA_KV_F32);
                    bool tight_refused = false;
                    try {
                        (void) gqa_tight.forward(wrap10.data(), 6u);
                    } catch (const std::exception &) {
                        tight_refused = true;
                    }
                    require(tight_refused,
                            "F25 bounded-spill dropped GQA row refused instead of fabricating all-zero row");
                }

                // 4b-bis. Real Q4RM blob with evicted row 0:
                //   - On SWA layer (layer 3, kWin=8, pos=10 -> row 0 outside active [3..10) window):
                //     loads cleanly into ring_cells=32 without fabricating zeros, next logits match bit-for-bit,
                //     AND restore_fixed_state(pos=3) rewinding into evicted row 0 is REFUSED without mutating owner!
                //   - On GQA layer (layer 1, win=0, pos=10 -> row 0 REQUIRED):
                //     load_state into ring_cells=32 is REFUSED before mutating owner!
                {
                    auto drop_q4rm_row0 = [](const std::vector<uint8_t> &src, uint32_t target_layer) {
                        // Finding 21: Structured Q4RS traversal locating Q4RM without byte-pattern scanning.
                        const size_t pos = locate_tag_in_q4rs(src, maya::exec::kRingMetaTag);
                        require(pos != std::string::npos, "F25 Q4RM tag found in ring state blob");
                        std::vector<uint8_t> out(src.begin(), src.begin() + static_cast<ptrdiff_t>(pos + 4u));
                        maya::exec::StateReader r(src.data() + pos + 4u, src.size() - (pos + 4u));
                        maya::exec::StateWriter w(out);
                        const uint32_t rnl = r.u32();
                        w.u32(rnl);
                        for (uint32_t il = 0; il < rnl; ++il) {
                            const uint8_t present = r.u8();
                            w.u8(present);
                            if (!present) continue;
                            const uint32_t fmt = r.u32();
                            const uint32_t win = r.u32();
                            const uint32_t pad = r.u32();
                            const uint32_t n_tok = r.u32();
                            w.u32(fmt); w.u32(win); w.u32(pad); w.u32(n_tok);
                            for (uint32_t t = 0; t < n_tok; ++t) {
                                const uint8_t av = r.u8();
                                const uint8_t *kp = nullptr, *vp = nullptr;
                                size_t kb = 0u, vb = 0u;
                                if (av) {
                                    kp = r.slice(kb);
                                    vp = r.slice(vb);
                                }
                                if (il == target_layer && t == 0u) {
                                    w.u8(0u);  // mark row 0 evicted/unavailable
                                } else {
                                    w.u8(av);
                                    if (av) {
                                        w.bytes(kp, kb);
                                        w.bytes(vp, vb);
                                    }
                                }
                            }
                        }
                        return out;
                    };

                    // Layer 3 (SWA) row 0 unavailable at pos=10: loads cleanly into ring_cells=32, matches ref,
                    // and refuses restore_fixed_state(pos=3) without mutating owner!
                    const std::vector<uint8_t> swa_evict_blob = drop_q4rm_row0(gqa_spill_blob, 3u);
                    maya::e2e::cpu_model sw_big = fx_gqa_swa.make_model();
                    sw_big.enable_kv_ring(32u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                    sw_big.load_state(swa_evict_blob.data(), swa_evict_blob.size());
                    bool sw_rew_refused = false;
                    try {
                        sw_big.restore_fixed_state(fx_pos3.data(), fx_pos3.size());
                    } catch (const std::exception &) {
                        sw_rew_refused = true;
                    }
                    require(sw_rew_refused && sw_big.position() == 10u,
                            "F25 restore_fixed_state refuses rewind into evicted SWA row without mutating owner");
                    const std::vector<float> sw_next_big = sw_big.forward(&probe, 1u);
                    require(vec_bit_equal(gqa_spill_ref, sw_next_big),
                            "F25 SWA ring with out-of-window evicted row reloads cleanly and matches ref bit-for-bit");

                    // Layer 1 (GQA) row 0 unavailable at pos=10: load_state into ring_cells=32 MUST THROW!
                    const std::vector<uint8_t> gqa_evict_blob = drop_q4rm_row0(gqa_spill_blob, 1u);
                    maya::e2e::cpu_model gqa_chk = fx_gqa_swa.make_model();
                    gqa_chk.enable_kv_ring(32u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                    (void) gqa_chk.forward(ring_b.data(), 4u);
                    bool gqa_load_refused = false;
                    try {
                        gqa_chk.load_state(gqa_evict_blob.data(), gqa_evict_blob.size());
                    } catch (const std::exception &) {
                        gqa_load_refused = true;
                    }
                    require(gqa_load_refused && gqa_chk.position() == 4u,
                            "F25 load_state rejects GQA ring image with unavailable row instead of fabricating zeros");
                }

                // 4c. Non-default ring formats (MAYA_KV_F16 and MAYA_KV_Q8):
                //     - Exact same-format save/reload matches clean ring ref bit-for-bit;
                //     - Cross-format (F16 blob -> F32 model) refused BEFORE mutating destination;
                //     - Finding 31: kv_resident_bytes() strictly includes resident ring payloads!
                for (maya_kv_format fmt : {MAYA_KV_F16, MAYA_KV_Q8}) {
                    maya::e2e::cpu_model rf = fx_gqa_swa.make_model();
                    rf.enable_kv_ring(16u, /*spill_enabled=*/false, 0u, fmt);
                    (void) rf.forward(ring_a.data(), static_cast<uint32_t>(ring_a.size()));
                    const size_t res_bytes = rf.kv_resident_bytes();
                    require(res_bytes > 0u && rf.kv_stats().resident_count > 0u,
                            "F25/F31 non-default ring format populates kv_resident_bytes > 0");
                    std::vector<uint8_t> fmt_blob;
                    rf.save_state(fmt_blob);
                    const std::vector<float> fmt_ref = rf.forward(&probe, 1u);

                    maya::e2e::cpu_model rf_dst = fx_gqa_swa.make_model();
                    rf_dst.enable_kv_ring(16u, /*spill_enabled=*/false, 0u, fmt);
                    rf_dst.load_state(fmt_blob.data(), fmt_blob.size());
                    const std::vector<float> fmt_got = rf_dst.forward(&probe, 1u);
                    require(vec_bit_equal(fmt_ref, fmt_got),
                            "F25 non-default ring format (F16/Q8) save/reload matches clean ref bit-for-bit");

                    // Cross-format load into F32 ring model MUST fail cleanly without mutating live owner!
                    maya::e2e::cpu_model f32_dst = fx_gqa_swa.make_model();
                    f32_dst.enable_kv_ring(16u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                    (void) f32_dst.forward(ring_b.data(), 4u);
                    bool xfmt_threw = false;
                    try {
                        f32_dst.load_state(fmt_blob.data(), fmt_blob.size());
                    } catch (const std::exception &) {
                        xfmt_threw = true;
                    }
                    require(xfmt_threw && f32_dst.position() == 4u,
                            "F25 cross-format ring load rejected cleanly without mutating owner");
                }
                // Verify exact encoded byte total across F32, F16, and Q8 ring formats (Finding 31)!
                // On fx_gqa_swa at pos=6: L1 (GQA ring, w=64), L2 (MSA vectors: K=64+V=64+KI=32 f32), L3 (SWA ring, w=32).
                {
                    const uint64_t msa_vec_bytes = 6ull * (64ull + 64ull + 32ull) * sizeof(float);
                    for (maya_kv_format rfmt : {MAYA_KV_F32, MAYA_KV_F16, MAYA_KV_Q8}) {
                        maya::e2e::cpu_model mf = fx_gqa_swa.make_model();
                        mf.enable_kv_ring(16u, false, 0u, rfmt);
                        (void) mf.forward(ring_a.data(), 6u);
                        const uint64_t exp_ring =
                            6ull * 2ull * static_cast<uint64_t>(maya_kv_row_bytes(rfmt, 64u)) +
                            6ull * 2ull * static_cast<uint64_t>(maya_kv_row_bytes(rfmt, 32u));
                        require(mf.kv_resident_bytes() == msa_vec_bytes + exp_ring,
                                "F31 kv_resident_bytes equals exact resident_rows * encoded token_bytes + vector caches");
                    }
                }

                // Finding 43: Vector-only generic KDA+MSA model with enable_kv_ring(..., F16 / Q8)
                // MUST reload its own saved image cleanly and match solo continuation logits bit-for-bit!
                for (maya_kv_format vfmt : {MAYA_KV_F16, MAYA_KV_Q8}) {
                    maya::e2e::cpu_model vs = fx.make_model();
                    vs.enable_kv_ring(16u, false, 0u, vfmt);
                    (void) vs.forward(ring_a.data(), 6u);
                    std::vector<uint8_t> vblob;
                    vs.save_state(vblob);
                    const std::vector<float> vref = vs.forward(&probe, 1u);

                    maya::e2e::cpu_model vd = fx.make_model();
                    vd.enable_kv_ring(16u, false, 0u, vfmt);
                    vd.load_state(vblob.data(), vblob.size());
                    const std::vector<float> vgot = vd.forward(&probe, 1u);
                    require(vd.position() == 7u && vec_bit_equal(vref, vgot),
                            "F43 vector-only KDA+MSA model reloads its own F16/Q8 image bit-for-bit");
                }

                // 4d. Real native inkling2 (ik2_real_):
                //     (i) Non-ring native ik2_real_ keeps kv_store resident_count == 0 and save/reload
                //         matches clean solo ik2 bit-for-bit.
                //     (ii) Ring-enabled native ik2_real_ (T8 H4 R6/R5-P0-01) routes through native kv_store
                //          (resident_count > 0) and fails closed on save_state/load_state.
                const std::string ik2_path = ring_tmp.file("mini_ik2_native.gguf");
                write_mini_ik2_gguf(ik2_path);
                MiniModelFixture fx_ik2(ik2_path);
                maya::e2e::cpu_model ik_src = fx_ik2.make_model();
                (void) ik_src.forward(ring_a.data(), static_cast<uint32_t>(ring_a.size()));
                require(ik_src.kv_stats().resident_count == 0u,
                        "F25 native-vector ik2_real_ keeps kv_store resident_count == 0");
                std::vector<uint8_t> ik_blob;
                ik_src.save_state(ik_blob);
                const std::vector<float> ik_ref = ik_src.forward(&probe, 1u);

                maya::e2e::cpu_model ik_dst = fx_ik2.make_model();
                ik_dst.load_state(ik_blob.data(), ik_blob.size());
                require(ik_dst.kv_stats().resident_count == 0u,
                        "F25 native-vector ik2_real_ load_state preserves native vectors instead of fabricating ring");
                const std::vector<float> ik_got = ik_dst.forward(&probe, 1u);
                require(vec_bit_equal(ik_ref, ik_got),
                        "F25 native-vector ik2_real_ save/reload matches solo ref bit-for-bit");

                maya::e2e::cpu_model ik_ring = fx_ik2.make_model();
                ik_ring.enable_kv_ring(16u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                (void) ik_ring.forward(ring_a.data(), static_cast<uint32_t>(ring_a.size()));
                require(ik_ring.kv_stats().resident_count > 0u,
                        "T8 H4 native ik2_real_ with enable_kv_ring populates kv_store");
                bool ring_save_threw = false, ring_load_threw = false;
                try {
                    std::vector<uint8_t> tmp_b;
                    ik_ring.save_state(tmp_b);
                } catch (const std::exception &) {
                    ring_save_threw = true;
                }
                try {
                    ik_ring.load_state(ik_blob.data(), ik_blob.size());
                } catch (const std::exception &) {
                    ring_load_threw = true;
                }
                require(ring_save_threw && ring_load_threw,
                        "T8 R6/R5-P0-01 native ik2_real_ with KV ring fails closed on save_state and load_state");

                // 4e. Finding 25 & 02: Malformed Q4RM records (narrow pad=1 on width E>1, false window=1
                //     on full-attention GQA hiding missing row 0, omitted required GQA layer, mislabelled
                //     MSA ring record, narrow legacy vector conversion, and UINT32_MAX position wrap)
                //     MUST ALL be rejected BEFORE replacing a populated owner WITH an open verify window!
                {
                    // Finding 21: Structured Q4RS record walker locating Q4RM without raw byte scanning!
                    auto skip_cpu_fixed_body_q4rs = [](maya::exec::StateReader &r, uint32_t &nl_out) {
                        const uint32_t n_hh = r.u32();
                        for (uint32_t i = 0; i < n_hh; ++i) (void) r.u32();
                        const uint32_t n_dc = r.u32();
                        for (uint32_t i = 0; i < n_dc; ++i) (void) r.i32();
                        nl_out = r.u32();
                        for (uint32_t i = 0; i < nl_out; ++i) {
                            size_t sn = 0;
                            (void) r.u8(); (void) r.slice(sn);  // kda
                            (void) r.u8(); (void) r.slice(sn); (void) r.slice(sn);  // gdn
                            (void) r.u8(); for (int k = 0; k < 4; ++k) (void) r.slice(sn);  // ik2
                            (void) r.u8(); for (int k = 0; k < 4; ++k) (void) r.slice(sn);  // nc
                            (void) r.u8(); for (int k = 0; k < 4; ++k) (void) r.slice(sn);  // glm53
                            (void) r.slice(sn);  // ds4_win
                        }
                        const uint32_t ns = r.u32();
                        for (uint32_t i = 0; i < ns; ++i) {
                            size_t sn = 0;
                            (void) r.slice(sn);
                            (void) r.slice(sn);
                        }
                    };
                    auto locate_q4rm = [&](const std::vector<uint8_t> &src) -> size_t {
                        maya::exec::StateReader r(src.data(), src.size());
                        (void) r.u32(); (void) r.u32(); (void) r.str();
                        for (int k = 0; k < 8; ++k) (void) r.u32();
                        (void) r.u64();
                        uint32_t fnl = 0u;
                        skip_cpu_fixed_body_q4rs(r, fnl);
                        const uint32_t kv_nl = r.u32();
                        for (uint32_t il = 0; il < kv_nl; ++il) {
                            for (int k = 0; k < 11; ++k) { size_t sn = 0; (void) r.slice(sn); }
                        }
                        const uint32_t kv_ns = r.u32();
                        for (uint32_t si = 0; si < kv_ns; ++si) {
                            size_t sn = 0;
                            (void) r.slice(sn);
                            (void) r.slice(sn);
                        }
                        while (!r.eof()) {
                            const size_t tag_off = r.offset();
                            const uint32_t tag = r.u32();
                            if (tag == maya::exec::kRingMetaTag) return tag_off;
                            if (tag == maya::exec::kFullMetaTag) {
                                const uint32_t nh = r.u32();
                                for (uint32_t i = 0; i < nh; ++i) (void) r.u64();
                                const uint32_t nt = r.u32();
                                for (uint32_t i = 0; i < nt; ++i) { size_t sn = 0; (void) r.slice(sn); }
                            } else {
                                return std::string::npos;
                            }
                        }
                        return std::string::npos;
                    };
                    auto rewrite_q4rm = [&](const std::vector<uint8_t> &src, int mode) -> std::vector<uint8_t> {
                        const size_t pos = locate_q4rm(src);
                        require(pos != std::string::npos, "F25 locate Q4RM for rewrite");
                        std::vector<uint8_t> out(src.begin(), src.begin() + static_cast<ptrdiff_t>(pos + 4u));
                        maya::exec::StateReader r(src.data() + pos + 4u, src.size() - (pos + 4u));
                        maya::exec::StateWriter w(out);
                        const uint32_t rnl = r.u32();
                        w.u32(rnl);
                        for (uint32_t il = 0; il < rnl; ++il) {
                            const uint8_t present = r.u8();
                            if (mode == 2 && il == 1u) {
                                // Omit required GQA layer 1 (present = 0).
                                w.u8(0u);
                                if (present) {
                                    (void)r.u32(); (void)r.u32(); (void)r.u32();
                                    const uint32_t nt = r.u32();
                                    for (uint32_t t = 0; t < nt; ++t) {
                                        if (r.u8()) { size_t n1 = 0, n2 = 0; (void)r.slice(n1); (void)r.slice(n2); }
                                    }
                                }
                                continue;
                            }
                            if (mode == 3 && il == 2u) {
                                // Mislabel MSA layer 2 as a present ring record!
                                w.u8(1u);
                                w.u32(static_cast<uint32_t>(MAYA_KV_F32));
                                w.u32(0u);
                                w.u32(kE);
                                w.u32(10u);
                                const std::vector<float> dummy(kE, 0.0f);
                                for (uint32_t t = 0; t < 10u; ++t) {
                                    w.u8(1u);
                                    w.bytes(dummy.data(), dummy.size() * sizeof(float));
                                    w.bytes(dummy.data(), dummy.size() * sizeof(float));
                                }
                                if (present) {
                                    (void)r.u32(); (void)r.u32(); (void)r.u32();
                                    const uint32_t nt = r.u32();
                                    for (uint32_t t = 0; t < nt; ++t) {
                                        if (r.u8()) { size_t n1 = 0, n2 = 0; (void)r.slice(n1); (void)r.slice(n2); }
                                    }
                                }
                                continue;
                            }
                            w.u8(present);
                            if (!present) continue;
                            const uint32_t fmt = r.u32();
                            const uint32_t win = r.u32();
                            const uint32_t pad = r.u32();
                            const uint32_t n_tok = r.u32();
                            if (mode == 0 && il == 1u) {
                                // Narrow pad=1 on GQA layer 1 (width E > 1) with 1 float per side!
                                w.u32(fmt); w.u32(win); w.u32(1u); w.u32(n_tok);
                                const float one_f = 0.0f;
                                for (uint32_t t = 0; t < n_tok; ++t) {
                                    const uint8_t av = r.u8();
                                    if (av) { size_t n1 = 0, n2 = 0; (void)r.slice(n1); (void)r.slice(n2); }
                                    w.u8(av);
                                    if (av) {
                                        w.bytes(&one_f, sizeof(float));
                                        w.bytes(&one_f, sizeof(float));
                                    }
                                }
                            } else if (mode == 1 && il == 1u) {
                                // Finding 21/25: Window-only tamper on full-attention GQA layer 1
                                // leaving row 0 AND every other row completely intact!
                                w.u32(fmt); w.u32(1u); w.u32(pad); w.u32(n_tok);
                                for (uint32_t t = 0; t < n_tok; ++t) {
                                    const uint8_t av = r.u8();
                                    const uint8_t *kp = nullptr, *vp = nullptr;
                                    size_t kb = 0, vb = 0;
                                    if (av) { kp = r.slice(kb); vp = r.slice(vb); }
                                    w.u8(av);
                                    if (av) { w.bytes(kp, kb); w.bytes(vp, vb); }
                                }
                            } else {
                                w.u32(fmt); w.u32(win); w.u32(pad); w.u32(n_tok);
                                for (uint32_t t = 0; t < n_tok; ++t) {
                                    const uint8_t av = r.u8();
                                    w.u8(av);
                                    if (av) {
                                        size_t kb = 0, vb = 0;
                                        const uint8_t *kp = r.slice(kb);
                                        const uint8_t *vp = r.slice(vb);
                                        w.bytes(kp, kb);
                                        w.bytes(vp, vb);
                                    }
                                }
                            }
                        }
                        return out;
                    };

                    const std::vector<uint8_t> bad_pad1    = rewrite_q4rm(gqa_spill_blob, 0);
                    const std::vector<uint8_t> bad_win1    = rewrite_q4rm(gqa_spill_blob, 1);
                    const std::vector<uint8_t> bad_missing = rewrite_q4rm(gqa_spill_blob, 2);
                    const std::vector<uint8_t> bad_msa     = rewrite_q4rm(gqa_spill_blob, 3);
                    // Legacy vector-only blob stripped of Q4RM (missing vectors at pos=10):
                    const size_t q4rm_off = locate_q4rm(gqa_spill_blob);
                    require(q4rm_off != std::string::npos, "F25 locate Q4RM for strip");
                    const std::vector<uint8_t> bad_legacy_missing(
                        gqa_spill_blob.begin(), gqa_spill_blob.begin() + static_cast<ptrdiff_t>(q4rm_off));
                    // Finding 21/25: Exact structured record parser for Q4RS (no byte scanning!)
                    // locating exact layer 1 K and V vector slices and rewriting them to narrow width=1!
                    auto skip_cpu_fixed_body = [](maya::exec::StateReader &r, uint32_t &nl_out) {
                        const uint32_t n_hh = r.u32();
                        for (uint32_t i = 0; i < n_hh; ++i) (void) r.u32();
                        const uint32_t n_dc = r.u32();
                        for (uint32_t i = 0; i < n_dc; ++i) (void) r.i32();
                        nl_out = r.u32();
                        for (uint32_t i = 0; i < nl_out; ++i) {
                            size_t sn = 0;
                            (void) r.u8(); (void) r.slice(sn);  // kda
                            (void) r.u8(); (void) r.slice(sn); (void) r.slice(sn);  // gdn
                            (void) r.u8(); for (int k = 0; k < 4; ++k) (void) r.slice(sn);  // ik2
                            (void) r.u8(); for (int k = 0; k < 4; ++k) (void) r.slice(sn);  // nc
                            (void) r.u8(); for (int k = 0; k < 4; ++k) (void) r.slice(sn);  // glm53
                            (void) r.slice(sn);  // ds4_win
                        }
                        const uint32_t ns = r.u32();
                        for (uint32_t i = 0; i < ns; ++i) {
                            size_t sn = 0;
                            (void) r.slice(sn);
                            (void) r.slice(sn);
                        }
                    };
                    std::vector<uint8_t> bad_legacy_narrow;
                    {
                        maya::e2e::cpu_model vec_m = fx_gqa_swa.make_model();
                        (void) vec_m.forward(ring_a.data(), 4u);
                        std::vector<uint8_t> vec_blob;
                        vec_m.save_state(vec_blob);
                        maya::exec::StateReader pr(vec_blob.data(), vec_blob.size());
                        (void) pr.u32(); (void) pr.u32(); (void) pr.str();
                        for (int k = 0; k < 8; ++k) (void) pr.u32();
                        (void) pr.u64();
                        uint32_t fixed_nl = 0u;
                        skip_cpu_fixed_body(pr, fixed_nl);
                        const uint32_t kv_nl = pr.u32();
                        require(fixed_nl == 4u && kv_nl == 4u, "F21/F25 structured parser walked Q4RS to KV table");
                        // Skip layer 0 (11 slices); record exact byte offset of layer 1 K and V!
                        for (int k = 0; k < 11; ++k) { size_t sn = 0; (void) pr.slice(sn); }
                        const size_t l1_start = pr.offset();
                        size_t l1_kb = 0u, l1_vb = 0u;
                        (void) pr.slice(l1_kb);
                        (void) pr.slice(l1_vb);
                        const size_t l1_after_kv = pr.offset();
                        require(l1_kb == 4u * kE * sizeof(float) && l1_vb == 4u * kE * sizeof(float),
                                "F21/F25 structured parser verified exact layer 1 K and V vector slice offsets");
                        bad_legacy_narrow.insert(bad_legacy_narrow.end(), vec_blob.begin(),
                                                 vec_blob.begin() + static_cast<ptrdiff_t>(l1_start));
                        maya::exec::StateWriter nw(bad_legacy_narrow);
                        const float narrow_zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        nw.bytes(narrow_zeros, sizeof(narrow_zeros));
                        nw.bytes(narrow_zeros, sizeof(narrow_zeros));
                        bad_legacy_narrow.insert(bad_legacy_narrow.end(),
                                                 vec_blob.begin() + static_cast<ptrdiff_t>(l1_after_kv), vec_blob.end());
                    }
                    // Finding 02/21: Exact ceiling boundary tests on BOTH sides of (INT32_MAX - 16):
                    //   - (INT32_MAX - 15) MUST be rejected with exact bound-specific diagnostic
                    //     "position exceeds safe bounds".
                    //   - (INT32_MAX - 16) MUST pass the ceiling check (and fail later on body/layout,
                    //     NOT "position exceeds safe bounds").
                    const auto patch_q4rs_pos = [](const std::vector<uint8_t> &src, uint32_t new_pos) {
                        std::vector<uint8_t> out = src;
                        maya::exec::StateReader hr(src.data(), src.size());
                        (void) hr.u32(); (void) hr.u32();
                        const std::string ms = hr.str();
                        const size_t pos_off = 4u + 4u + 4u + ms.size() + 7u * 4u;
                        std::memcpy(out.data() + pos_off, &new_pos, 4u);
                        return out;
                    };
                    const uint32_t kSafeCeiling = static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) - 16u;
                    const std::vector<uint8_t> bad_pos_bound = patch_q4rs_pos(gqa_spill_blob, kSafeCeiling + 1u);
                    const std::vector<uint8_t> at_pos_ceiling = patch_q4rs_pos(gqa_spill_blob, kSafeCeiling);

                    // Reference for a fresh populated ring owner after keep=0 -> pos=4 + probe:
                    maya::e2e::cpu_model live_ref = fx_gqa_swa.make_model();
                    live_ref.enable_kv_ring(32u, false, 0u, MAYA_KV_F32);
                    (void) live_ref.forward(ring_b.data(), 4u);
                    const std::vector<float> live_ref_lg = live_ref.forward(&probe, 1u);

                    // Finding 21: Give EACH malformed image its OWN fresh populated owner with an open
                    // verify window [4..6), verify rejection AND exact survival of keep=0 + next logits!
                    const std::tuple<const char *, const std::vector<uint8_t> *, const char *> bad_cases[] = {
                        {"F25 narrow pad=1 Q4RM rejected", &bad_pad1, ""},
                        {"F25 window-only tamper (intact row 0) Q4RM rejected", &bad_win1, ""},
                        {"F25 omitted required GQA layer Q4RM rejected", &bad_missing, ""},
                        {"F25 mislabelled MSA Q4RM record rejected", &bad_msa, ""},
                        {"F25 legacy missing vector conversion rejected", &bad_legacy_missing, ""},
                        {"F25 legacy narrow vector conversion rejected", &bad_legacy_narrow, ""},
                        {"F02/F21 position == INT32_MAX-15 bound-specific rejection on CPU load_state",
                         &bad_pos_bound, "state codec: position exceeds supported bounds"},
                    };
                    const uint32_t wtoks[2] = {25u, 27u};
                    for (const auto &bc : bad_cases) {
                        maya::e2e::cpu_model fresh_m = fx_gqa_swa.make_model();
                        fresh_m.enable_kv_ring(32u, false, 0u, MAYA_KV_F32);
                        (void) fresh_m.forward(ring_b.data(), 4u);
                        std::vector<float> wlg;
                        fresh_m.forward_all(wtoks, 2u, /*record_window=*/true, &wlg, nullptr);
                        std::string err_txt;
                        bool threw_bad = false;
                        try {
                            fresh_m.load_state(std::get<1>(bc)->data(), std::get<1>(bc)->size());
                        } catch (const std::exception &e) {
                            threw_bad = true;
                            err_txt   = e.what();
                        }
                        const char *want_substr = std::get<2>(bc);
                        const bool substr_ok = (!want_substr[0]) || (err_txt.find(want_substr) != std::string::npos);
                        fresh_m.window_keep(4u);
                        const std::vector<float> survived_lg = fresh_m.forward(&probe, 1u);
                        require(threw_bad && substr_ok && fresh_m.position() == 5u &&
                                    vec_bit_equal(live_ref_lg, survived_lg),
                                std::get<0>(bc));
                    }
                    // Exact ceiling (INT32_MAX - 16) passes the ceiling check (does NOT report "position exceeds safe bounds"):
                    {
                        maya::e2e::cpu_model ceil_m = fx_gqa_swa.make_model();
                        ceil_m.enable_kv_ring(32u, false, 0u, MAYA_KV_F32);
                        (void) ceil_m.forward(ring_b.data(), 4u);
                        std::string ceil_err;
                        try { ceil_m.load_state(at_pos_ceiling.data(), at_pos_ceiling.size()); }
                        catch (const std::exception &e) { ceil_err = e.what(); }
                        require(!ceil_err.empty() &&
                                    ceil_err.find("state codec: position exceeds supported bounds") == std::string::npos &&
                                    ceil_m.position() == 4u,
                                "F02/F21 position == INT32_MAX-16 passes ceiling gate and fails later on body/layout");
                    }

                    // Finding 02/21: Centralized CPU fixed-body validation on BOTH restore_fixed_state AND load_state!
                    //   (a) Positive generic KDA image with kda_init=false AND retained payload (inconsistent payload).
                    //   (a2) Positive generic KDA image with kda_init=false AND empty 0-byte payload (C:3379-3380!).
                    //   (b) Positive native IK2 image with short ik2_k_hist refused on BOTH paths.
                    {
                        maya::e2e::cpu_model kda_src = fx_gqa_swa.make_model();
                        (void) kda_src.forward(ring_a.data(), 4u);
                        std::vector<uint8_t> kda_fx, kda_full;
                        kda_src.save_fixed_state(kda_fx);
                        kda_src.save_state(kda_full);
                        auto flip_l0_kda_init_false = [](const std::vector<uint8_t> &blob, bool clear_payload) {
                            maya::exec::StateReader r(blob.data(), blob.size());
                            (void) r.u32(); (void) r.u32(); (void) r.str();
                            for (int k = 0; k < 8; ++k) (void) r.u32();
                            (void) r.u64();
                            const uint32_t n_hh = r.u32();
                            for (uint32_t i = 0; i < n_hh; ++i) (void) r.u32();
                            const uint32_t n_dc = r.u32();
                            for (uint32_t i = 0; i < n_dc; ++i) (void) r.i32();
                            (void) r.u32();  // nl
                            const size_t flag_off = r.offset();
                            if (!clear_payload) {
                                std::vector<uint8_t> out = blob;
                                out[flag_off] = 0u;  // layer 0 kda_init = false (retaining payload)
                                return out;
                            }
                            (void) r.u8();  // old kda_init
                            size_t old_len = 0u;
                            (void) r.slice(old_len);
                            const size_t after_slice = r.offset();
                            std::vector<uint8_t> out(blob.begin(), blob.begin() + static_cast<ptrdiff_t>(flag_off));
                            maya::exec::StateWriter w(out);
                            w.u8(0u);
                            w.bytes(nullptr, 0u);  // clean empty KDA payload hitting missing-required-state check!
                            out.insert(out.end(), blob.begin() + static_cast<ptrdiff_t>(after_slice), blob.end());
                            return out;
                        };
                        const std::vector<uint8_t> bad_kda_fx        = flip_l0_kda_init_false(kda_fx, false);
                        const std::vector<uint8_t> bad_kda_full      = flip_l0_kda_init_false(kda_full, false);
                        const std::vector<uint8_t> bad_kda_empty_fx  = flip_l0_kda_init_false(kda_fx, true);
                        const std::vector<uint8_t> bad_kda_empty_ful = flip_l0_kda_init_false(kda_full, true);
                        maya::e2e::cpu_model kda_dst1 = fx_gqa_swa.make_model();
                        (void) kda_dst1.forward(ring_a.data(), 4u);
                        bool fx_rej = false, full_rej = false;
                        try { kda_dst1.restore_fixed_state(bad_kda_fx.data(), bad_kda_fx.size()); }
                        catch (const std::exception &) { fx_rej = true; }
                        maya::e2e::cpu_model kda_dst2 = fx_gqa_swa.make_model();
                        (void) kda_dst2.forward(ring_b.data(), 2u);
                        try { kda_dst2.load_state(bad_kda_full.data(), bad_kda_full.size()); }
                        catch (const std::exception &) { full_rej = true; }
                        require(fx_rej && full_rej && kda_dst1.position() == 4u && kda_dst2.position() == 2u,
                                "F02 positive generic KDA image with kda_init=false rejected on both restore_fixed_state and load_state");

                        maya::e2e::cpu_model kda_dst3 = fx_gqa_swa.make_model();
                        (void) kda_dst3.forward(ring_a.data(), 4u);
                        std::string empty_fx_err, empty_full_err;
                        try { kda_dst3.restore_fixed_state(bad_kda_empty_fx.data(), bad_kda_empty_fx.size()); }
                        catch (const std::exception &e) { empty_fx_err = e.what(); }
                        maya::e2e::cpu_model kda_dst4 = fx_gqa_swa.make_model();
                        (void) kda_dst4.forward(ring_b.data(), 2u);
                        try { kda_dst4.load_state(bad_kda_empty_ful.data(), bad_kda_empty_ful.size()); }
                        catch (const std::exception &e) { empty_full_err = e.what(); }
                        require(empty_fx_err.find("missing required KDA") != std::string::npos &&
                                    empty_full_err.find("missing required KDA") != std::string::npos &&
                                    kda_dst3.position() == 4u && kda_dst4.position() == 2u,
                                "F21 clean kda_init=false with empty payload hits missing-required-KDA check on both paths");

                        // IK2 short k_hist (1 float instead of exact conv_depth*KV floats) refused on BOTH paths!
                        maya::e2e::cpu_model ik_fsrc = fx_ik2.make_model();
                        (void) ik_fsrc.forward(ring_a.data(), 4u);
                        std::vector<uint8_t> ik_fx, ik_full;
                        ik_fsrc.save_fixed_state(ik_fx);
                        ik_fsrc.save_state(ik_full);
                        auto shrink_ik2_l0_khist = [](const std::vector<uint8_t> &blob) {
                            maya::exec::StateReader r(blob.data(), blob.size());
                            (void) r.u32(); (void) r.u32(); (void) r.str();
                            for (int k = 0; k < 8; ++k) (void) r.u32();
                            (void) r.u64();
                            const uint32_t n_hh = r.u32();
                            for (uint32_t i = 0; i < n_hh; ++i) (void) r.u32();
                            const uint32_t n_dc = r.u32();
                            for (uint32_t i = 0; i < n_dc; ++i) (void) r.i32();
                            (void) r.u32();  // nl
                            size_t sn = 0;
                            (void) r.u8(); (void) r.slice(sn);  // kda
                            (void) r.u8(); (void) r.slice(sn); (void) r.slice(sn);  // gdn
                            (void) r.u8();  // ik2_hist_init
                            const size_t kh_off = r.offset();
                            size_t kh_b = 0;
                            (void) r.slice(kh_b);
                            const size_t kh_end = r.offset();
                            require(kh_b > sizeof(float), "F02 located non-trivial ik2_k_hist slice");
                            std::vector<uint8_t> out(blob.begin(), blob.begin() + static_cast<ptrdiff_t>(kh_off));
                            maya::exec::StateWriter w(out);
                            const float one = 0.0f;
                            w.bytes(&one, sizeof(one));
                            out.insert(out.end(), blob.begin() + static_cast<ptrdiff_t>(kh_end), blob.end());
                            return out;
                        };
                        const std::vector<uint8_t> bad_ik_fx   = shrink_ik2_l0_khist(ik_fx);
                        const std::vector<uint8_t> bad_ik_full = shrink_ik2_l0_khist(ik_full);
                        maya::e2e::cpu_model ik_d1 = fx_ik2.make_model();
                        (void) ik_d1.forward(ring_a.data(), 4u);
                        bool ik_fx_rej = false, ik_full_rej = false;
                        try { ik_d1.restore_fixed_state(bad_ik_fx.data(), bad_ik_fx.size()); }
                        catch (const std::exception &) { ik_fx_rej = true; }
                        maya::e2e::cpu_model ik_d2 = fx_ik2.make_model();
                        (void) ik_d2.forward(ring_b.data(), 2u);
                        try { ik_d2.load_state(bad_ik_full.data(), bad_ik_full.size()); }
                        catch (const std::exception &) { ik_full_rej = true; }
                        require(ik_fx_rej && ik_full_rej && ik_d1.position() == 4u && ik_d2.position() == 2u,
                                "F02 positive IK2 image with short ik2_k_hist rejected on both restore_fixed_state and load_state");
                    }
                }

                // 4f. Finding 32: Cross-layout Q4FZ fixed snapshots (F32 ring <-> vector) at BOTH equal
                //     position (pos=4) AND earlier position (pos=2) MUST be rejected cleanly so a valid F32
                //     ring fixed snapshot can NEVER shrink a vector destination's K/V prefix to zero!
                {
                    const std::vector<uint32_t> p4 = {3u, 5u, 7u, 9u};
                    const std::vector<uint32_t> p2_more = {11u, 13u};

                    maya::e2e::cpu_model ring_src = fx_gqa_swa.make_model();
                    ring_src.enable_kv_ring(16u, false, 0u, MAYA_KV_F32);
                    (void) ring_src.forward(p4.data(), 2u);
                    std::vector<uint8_t> ring_fx_pos2;
                    ring_src.save_fixed_state(ring_fx_pos2);
                    (void) ring_src.forward(p4.data() + 2u, 2u);
                    std::vector<uint8_t> ring_fx_pos4;
                    ring_src.save_fixed_state(ring_fx_pos4);

                    maya::e2e::cpu_model vec_src = fx_gqa_swa.make_model();
                    (void) vec_src.forward(p4.data(), 2u);
                    std::vector<uint8_t> vec_fx_pos2;
                    vec_src.save_fixed_state(vec_fx_pos2);
                    (void) vec_src.forward(p4.data() + 2u, 2u);
                    std::vector<uint8_t> vec_fx_pos4;
                    vec_src.save_fixed_state(vec_fx_pos4);

                    // Clean untouched references at pos=4:
                    maya::e2e::cpu_model vec_ref = fx_gqa_swa.make_model();
                    (void) vec_ref.forward(p4.data(), 4u);
                    const std::vector<float> vec_ref_lg = vec_ref.forward(&probe, 1u);

                    maya::e2e::cpu_model ring_ref = fx_gqa_swa.make_model();
                    ring_ref.enable_kv_ring(16u, false, 0u, MAYA_KV_F32);
                    (void) ring_ref.forward(p4.data(), 4u);
                    const std::vector<float> ring_ref_lg = ring_ref.forward(&probe, 1u);

                    // Direction 1: Ring F32 fixed snapshot -> Vector destination at equal (pos=4) and earlier (pos=2)!
                    maya::e2e::cpu_model vec_dst = fx_gqa_swa.make_model();
                    (void) vec_dst.forward(p4.data(), 4u);
                    bool rej_r2v_eq = false;
                    try { vec_dst.restore_fixed_state(ring_fx_pos4.data(), ring_fx_pos4.size()); }
                    catch (const std::exception &) { rej_r2v_eq = true; }
                    bool rej_r2v_earl = false;
                    try { vec_dst.restore_fixed_state(ring_fx_pos2.data(), ring_fx_pos2.size()); }
                    catch (const std::exception &) { rej_r2v_earl = true; }
                    require(rej_r2v_eq && rej_r2v_earl && vec_dst.position() == 4u,
                            "F32 ring->vector fixed restore rejected at equal and earlier positions");
                    const std::vector<float> vec_after = vec_dst.forward(&probe, 1u);
                    require(vec_bit_equal(vec_ref_lg, vec_after),
                            "F32 vector destination prefix intact and bit-exact after rejected ring fixed restores");

                    // Direction 2: Vector fixed snapshot -> Ring F32 destination at equal (pos=4) and earlier (pos=2)!
                    maya::e2e::cpu_model ring_dst = fx_gqa_swa.make_model();
                    ring_dst.enable_kv_ring(16u, false, 0u, MAYA_KV_F32);
                    (void) ring_dst.forward(p4.data(), 4u);
                    bool rej_v2r_eq = false;
                    try { ring_dst.restore_fixed_state(vec_fx_pos4.data(), vec_fx_pos4.size()); }
                    catch (const std::exception &) { rej_v2r_eq = true; }
                    bool rej_v2r_earl = false;
                    try { ring_dst.restore_fixed_state(vec_fx_pos2.data(), vec_fx_pos2.size()); }
                    catch (const std::exception &) { rej_v2r_earl = true; }
                    require(rej_v2r_eq && rej_v2r_earl && ring_dst.position() == 4u,
                            "F32 vector->ring fixed restore rejected at equal and earlier positions");
                    const std::vector<float> ring_after = ring_dst.forward(&probe, 1u);
                    require(vec_bit_equal(ring_ref_lg, ring_after),
                            "F32 ring destination prefix intact and bit-exact after rejected vector fixed restores");

                    // Tampered zero vector length AND isolated mode-field flip in Q4F2 at pos=4 MUST be rejected!
                    std::vector<uint8_t> tampered_vec_fx = vec_fx_pos4;
                    const size_t f2_pos = locate_q4f2_in_q4rf(tampered_vec_fx);
                    require(f2_pos != std::string::npos, "F32/F36 locate Q4F2 block in vector fixed snapshot");
                    // Isolated mode-field check: flip ONLY storage_mode (0 -> 1) on otherwise 100% valid vector data!
                    {
                        std::vector<uint8_t> mode_flipped = vec_fx_pos4;
                        mode_flipped[f2_pos + 4u] = 1u;
                        maya::e2e::cpu_model m_iso = fx_gqa_swa.make_model();
                        (void) m_iso.forward(p4.data(), 4u);
                        bool iso_rej = false;
                        try { m_iso.restore_fixed_state(mode_flipped.data(), mode_flipped.size()); }
                        catch (const std::exception &) { iso_rej = true; }
                        require(iso_rej && m_iso.position() == 4u &&
                                    vec_bit_equal(vec_ref_lg, m_iso.forward(&probe, 1u)),
                                "F32/F36 isolated Q4F2 mode-field flip rejected on otherwise valid vector data");
                    }
                    // After Q4F2(4) + storage_mode(1) + n_layer(4), each layer stores 11 u64 sizes (88 bytes);
                    // layer 0 is KDA and layer 1 is GQA, so zero layer 1 k_cache size (first u64 of layer 1)!
                    const size_t l1_k_off = f2_pos + 4u + 1u + 4u + 11u * 8u;
                    uint64_t orig_l1_k = 0u;
                    std::memcpy(&orig_l1_k, tampered_vec_fx.data() + l1_k_off, 8u);
                    const uint64_t zero_u64 = 0u;
                    std::memcpy(tampered_vec_fx.data() + l1_k_off, &zero_u64, 8u);
                    maya::e2e::cpu_model vec_tamp = fx_gqa_swa.make_model();
                    (void) vec_tamp.forward(p4.data(), 4u);
                    bool rej_tamp_zero = false;
                    try { vec_tamp.restore_fixed_state(tampered_vec_fx.data(), tampered_vec_fx.size()); }
                    catch (const std::exception &) { rej_tamp_zero = true; }
                    require(orig_l1_k > 0u && rej_tamp_zero && vec_tamp.position() == 4u &&
                                vec_bit_equal(vec_ref_lg, vec_tamp.forward(&probe, 1u)),
                            "F32 tampered zero vector size in Q4F2 rejected without erasing destination prefix");

                    // Finding 36: Parent-layout legacy Q4FZ (NO leading mode byte!) for 4-layer AND 1-layer,
                    // plus no-table legacy fixed image and both Q4F2 modes!
                    {
                        auto convert_q4f2_to_legacy_q4fz = [](const std::vector<uint8_t> &v2_blob) {
                            const size_t pos = locate_q4f2_in_q4rf(v2_blob);
                            require(pos != std::string::npos, "F36 located Q4F2 to build parent Q4FZ fixture");
                            std::vector<uint8_t> leg;
                            leg.insert(leg.end(), v2_blob.begin(), v2_blob.begin() + static_cast<ptrdiff_t>(pos));
                            leg.push_back('Q'); leg.push_back('4'); leg.push_back('F'); leg.push_back('Z');
                            // Skip the 1-byte v2 storage_mode so u32 nl directly follows Q4FZ (exact parent layout)!
                            leg.insert(leg.end(), v2_blob.begin() + static_cast<ptrdiff_t>(pos + 5u), v2_blob.end());
                            return leg;
                        };
                        auto strip_sizes_table = [](const std::vector<uint8_t> &v2_blob) {
                            const size_t pos = locate_q4f2_in_q4rf(v2_blob);
                            require(pos != std::string::npos, "F36 located Q4F2 to build no-table fixture");
                            return std::vector<uint8_t>(v2_blob.begin(), v2_blob.begin() + static_cast<ptrdiff_t>(pos));
                        };

                        // 4-layer parent Q4FZ (first byte of nl is 4 -> crashed R5 mode parser!) + no-table image!
                        const std::vector<uint8_t> leg4_vec_fx  = convert_q4f2_to_legacy_q4fz(vec_fx_pos2);
                        const std::vector<uint8_t> leg4_ring_fx = convert_q4f2_to_legacy_q4fz(ring_fx_pos2);
                        const std::vector<uint8_t> no_tbl_fx    = strip_sizes_table(vec_fx_pos2);

                        maya::e2e::cpu_model ref_cont = fx_gqa_swa.make_model();
                        (void) ref_cont.forward(p4.data(), 2u);
                        const std::vector<float> ref_cont_lg = ref_cont.forward(&probe, 1u);

                        maya::e2e::cpu_model dst_leg4 = fx_gqa_swa.make_model();
                        (void) dst_leg4.forward(p4.data(), 4u);
                        dst_leg4.restore_fixed_state(leg4_vec_fx.data(), leg4_vec_fx.size());
                        require(dst_leg4.position() == 2u && vec_bit_equal(ref_cont_lg, dst_leg4.forward(&probe, 1u)),
                                "F36 4-layer parent Q4FZ reloads cleanly and matches continuation ref bit-for-bit");

                        // 4-layer parent Q4FZ from ring -> vector destination MUST produce explicit legacy-layout refusal!
                        maya::e2e::cpu_model dst_leg4_bad = fx_gqa_swa.make_model();
                        (void) dst_leg4_bad.forward(p4.data(), 4u);
                        bool leg4_incompat_rej = false;
                        try { dst_leg4_bad.restore_fixed_state(leg4_ring_fx.data(), leg4_ring_fx.size()); }
                        catch (const std::exception &) { leg4_incompat_rej = true; }
                        require(leg4_incompat_rej && dst_leg4_bad.position() == 4u &&
                                    vec_bit_equal(vec_ref_lg, dst_leg4_bad.forward(&probe, 1u)),
                                "F36 incompatible 4-layer parent Q4FZ refused cleanly without mutating live owner");

                        // No-table image reloads cleanly!
                        maya::e2e::cpu_model dst_notbl = fx_gqa_swa.make_model();
                        (void) dst_notbl.forward(p4.data(), 4u);
                        dst_notbl.restore_fixed_state(no_tbl_fx.data(), no_tbl_fx.size());
                        require(dst_notbl.position() == 2u && vec_bit_equal(ref_cont_lg, dst_notbl.forward(&probe, 1u)),
                                "F36 no-table legacy fixed image reloads cleanly and matches continuation ref bit-for-bit");

                        // 1-layer parent Q4FZ (first byte of nl is 1 -> shifted fields in R5!)!
                        const std::string one_layer_path = ring_tmp.file("mini_ik2_1l.gguf");
                        write_mini_ik2_gguf_ex(one_layer_path, /*KVH=*/2u, /*n_layers=*/1u);
                        MiniModelFixture fx_1l(one_layer_path);
                        maya::e2e::cpu_model m1_src = fx_1l.make_model();
                        (void) m1_src.forward(p4.data(), 2u);
                        std::vector<uint8_t> m1_v2_fx;
                        m1_src.save_fixed_state(m1_v2_fx);
                        const std::vector<float> m1_ref_lg = m1_src.forward(&probe, 1u);
                        const std::vector<uint8_t> leg1_fx = convert_q4f2_to_legacy_q4fz(m1_v2_fx);
                        maya::e2e::cpu_model m1_dst = fx_1l.make_model();
                        (void) m1_dst.forward(p4.data(), 4u);
                        m1_dst.restore_fixed_state(leg1_fx.data(), leg1_fx.size());
                        require(m1_dst.position() == 2u && vec_bit_equal(m1_ref_lg, m1_dst.forward(&probe, 1u)),
                                "F36 1-layer parent Q4FZ (nl byte == 1) reloads cleanly without field shift");

                        // Both Q4F2 modes (ring->ring and vector->vector) round-trip cleanly!
                        maya::e2e::cpu_model dst_r2r = fx_gqa_swa.make_model();
                        dst_r2r.enable_kv_ring(16u, false, 0u, MAYA_KV_F32);
                        (void) dst_r2r.forward(p4.data(), 4u);
                        dst_r2r.restore_fixed_state(ring_fx_pos4.data(), ring_fx_pos4.size());
                        require(dst_r2r.position() == 4u && vec_bit_equal(ring_ref_lg, dst_r2r.forward(&probe, 1u)),
                                "F36 Q4F2 ring mode round-trips cleanly bit-for-bit");
                    }

                    // Finding 32: Positive short (1-float) native IK2 & DS4 source lengths rejected on BOTH
                    // restore_fixed_state AND native load_state (plus DS4 pos=1 before first completed group == 0)!
                    {
                        // (a) IK2 positive short (1 float) k_cache size in Q4F2 AND native load_state!
                        maya::e2e::cpu_model ik_m = fx_ik2.make_model();
                        (void) ik_m.forward(p4.data(), 4u);
                        std::vector<uint8_t> ik_fx4, ik_full4;
                        ik_m.save_fixed_state(ik_fx4);
                        ik_m.save_state(ik_full4);

                        std::vector<uint8_t> bad_ik_q4f2 = ik_fx4;
                        const size_t p2 = locate_q4f2_in_q4rf(bad_ik_q4f2);
                        require(p2 != std::string::npos, "F32 located Q4F2 in IK2 fixed snapshot");
                        const uint64_t one_u64 = 1u;
                        std::memcpy(bad_ik_q4f2.data() + p2 + 4u + 1u + 4u, &one_u64, 8u);  // layer 0 k_cache=1!
                        bool ik_short_fx_rej = false;
                        try { ik_m.restore_fixed_state(bad_ik_q4f2.data(), bad_ik_q4f2.size()); }
                        catch (const std::exception &) { ik_short_fx_rej = true; }
                        require(ik_short_fx_rej && ik_m.position() == 4u,
                                "F32 IK2 restore_fixed_state rejects positive short k_cache length=1");

                        // Shrink layer 0 k_cache to 1 float in native IK2 load_state!
                        maya::exec::StateReader ir(ik_full4.data(), ik_full4.size());
                        (void) ir.u32(); (void) ir.u32(); (void) ir.str();
                        for (int k = 0; k < 8; ++k) (void) ir.u32();
                        (void) ir.u64();
                        const uint32_t nh = ir.u32(); for (uint32_t i = 0; i < nh; ++i) (void) ir.u32();
                        const uint32_t nd = ir.u32(); for (uint32_t i = 0; i < nd; ++i) (void) ir.i32();
                        const uint32_t fnl = ir.u32();
                        for (uint32_t i = 0; i < fnl; ++i) {
                            size_t sn = 0;
                            (void) ir.u8(); (void) ir.slice(sn);  // kda
                            (void) ir.u8(); (void) ir.slice(sn); (void) ir.slice(sn);  // gdn
                            (void) ir.u8(); for (int k = 0; k < 4; ++k) (void) ir.slice(sn);  // ik2
                            (void) ir.u8(); for (int k = 0; k < 4; ++k) (void) ir.slice(sn);  // nc
                            (void) ir.u8(); for (int k = 0; k < 4; ++k) (void) ir.slice(sn);  // glm53
                            (void) ir.slice(sn);  // ds4_win
                        }
                        const uint32_t fns = ir.u32();
                        for (uint32_t i = 0; i < fns; ++i) { size_t s1 = 0, s2 = 0; (void) ir.slice(s1); (void) ir.slice(s2); }
                        (void) ir.u32();  // kv nl
                        const size_t k0_off = ir.offset();
                        size_t k0_b = 0;
                        (void) ir.slice(k0_b);
                        const size_t k0_end = ir.offset();
                        require(k0_b > sizeof(float), "F32 located IK2 layer 0 k_cache in Q4RS");
                        std::vector<uint8_t> bad_ik_full(ik_full4.begin(), ik_full4.begin() + static_cast<ptrdiff_t>(k0_off));
                        maya::exec::StateWriter iw(bad_ik_full);
                        const float one_f = 0.0f;
                        iw.bytes(&one_f, sizeof(one_f));
                        bad_ik_full.insert(bad_ik_full.end(), ik_full4.begin() + static_cast<ptrdiff_t>(k0_end), ik_full4.end());
                        maya::e2e::cpu_model ik_ld = fx_ik2.make_model();
                        (void) ik_ld.forward(ring_b.data(), 2u);
                        bool ik_short_full_rej = false;
                        try { ik_ld.load_state(bad_ik_full.data(), bad_ik_full.size()); }
                        catch (const std::exception &) { ik_short_full_rej = true; }
                        require(ik_short_full_rej && ik_ld.position() == 2u,
                                "F32 IK2 native load_state rejects positive short k_cache length=1 without mutating owner");

                        // (b) DS4 source vectors: short positive length=1 at pos=4 (2 completed ratio-2 groups)
                        //     AND non-empty length=1 at pos=1 (0 completed ratio-2 groups) rejected on BOTH paths!
                        const std::string ds4_32_path = ring_tmp.file("mini_ds4_f32.gguf");
                        write_mini_ds4_gguf(ds4_32_path);
                        MiniModelFixture fx_ds4_32(ds4_32_path);
                        maya::e2e::cpu_model ds_m = fx_ds4_32.make_model();
                        (void) ds_m.forward(p4.data(), 1u);
                        std::vector<uint8_t> ds_fx1;
                        ds_m.save_fixed_state(ds_fx1);
                        (void) ds_m.forward(p4.data() + 1u, 3u);
                        std::vector<uint8_t> ds_fx4;
                        ds_m.save_fixed_state(ds_fx4);

                        auto patch_ds4_src0_ckv_q4f2 = [](const std::vector<uint8_t> &fx_blob, uint64_t new_sz) {
                            std::vector<uint8_t> out = fx_blob;
                            const size_t pos = locate_q4f2_in_q4rf(out);
                            require(pos != std::string::npos, "F32 located DS4 Q4F2");
                            // Q4F2(4) + mode(1) + nl(4) + nl*11*8 + ns(4) -> src0 ckv_size is first u64!
                            uint32_t nl = 0u;
                            std::memcpy(&nl, out.data() + pos + 5u, 4u);
                            const size_t src0_off = pos + 5u + 4u + static_cast<size_t>(nl) * 11u * 8u + 4u;
                            std::memcpy(out.data() + src0_off, &new_sz, 8u);
                            return out;
                        };
                        const std::vector<uint8_t> bad_ds_short4 = patch_ds4_src0_ckv_q4f2(ds_fx4, 1u);
                        const std::vector<uint8_t> bad_ds_non0_1 = patch_ds4_src0_ckv_q4f2(ds_fx1, 1u);
                        // Finding 21: Use SEPARATE fresh destinations for each malformed DS4 source case!
                        maya::e2e::cpu_model ds_d1 = fx_ds4_32.make_model();
                        (void) ds_d1.forward(p4.data(), 4u);
                        maya::e2e::cpu_model ds_d2 = fx_ds4_32.make_model();
                        (void) ds_d2.forward(p4.data(), 4u);
                        bool ds_rej4 = false, ds_rej1 = false;
                        try { ds_d1.restore_fixed_state(bad_ds_short4.data(), bad_ds_short4.size()); }
                        catch (const std::exception &) { ds_rej4 = true; }
                        try { ds_d2.restore_fixed_state(bad_ds_non0_1.data(), bad_ds_non0_1.size()); }
                        catch (const std::exception &) { ds_rej1 = true; }
                        require(ds_rej4 && ds_rej1 && ds_d1.position() == 4u && ds_d2.position() == 4u,
                                "F32 DS4 restore_fixed_state rejects short source length=1 at pos=4 AND non-zero source at pos=1 on separate owners");

                        // Finding 21: Short full DS4 source/indexer vector in load_state rejected cleanly!
                        {
                            std::vector<uint8_t> ds_full4;
                            ds_m.save_state(ds_full4);
                            maya::exec::StateReader dr(ds_full4.data(), ds_full4.size());
                            (void) dr.u32(); (void) dr.u32(); (void) dr.str();
                            for (int k = 0; k < 8; ++k) (void) dr.u32();
                            (void) dr.u64();
                            const uint32_t n_hh = dr.u32();
                            for (uint32_t i = 0; i < n_hh; ++i) (void) dr.u32();
                            const uint32_t n_dc = dr.u32();
                            for (uint32_t i = 0; i < n_dc; ++i) (void) dr.i32();
                            const uint32_t fnl = dr.u32();
                            for (uint32_t i = 0; i < fnl; ++i) {
                                size_t sn = 0;
                                (void) dr.u8(); (void) dr.slice(sn);
                                (void) dr.u8(); (void) dr.slice(sn); (void) dr.slice(sn);
                                (void) dr.u8(); for (int k = 0; k < 4; ++k) (void) dr.slice(sn);
                                (void) dr.u8(); for (int k = 0; k < 4; ++k) (void) dr.slice(sn);
                                (void) dr.u8(); for (int k = 0; k < 4; ++k) (void) dr.slice(sn);
                                (void) dr.slice(sn);
                            }
                            const uint32_t fns = dr.u32();
                            for (uint32_t i = 0; i < fns; ++i) {
                                size_t sn = 0; (void) dr.slice(sn); (void) dr.slice(sn);
                            }
                            const uint32_t kv_nl = dr.u32();
                            for (uint32_t il = 0; il < kv_nl; ++il) {
                                for (int k = 0; k < 11; ++k) { size_t sn = 0; (void) dr.slice(sn); }
                            }
                            const uint32_t kv_ns = dr.u32();
                            require(kv_ns > 0u, "F21 DS4 full state has source vectors");
                            const size_t src0_ckv_off = dr.offset();
                            size_t ckv_b = 0u;
                            (void) dr.slice(ckv_b);
                            const size_t src0_ckv_end = dr.offset();
                            const size_t src0_ik_off  = src0_ckv_end;
                            size_t ik_b = 0u;
                            (void) dr.slice(ik_b);
                            const size_t src0_ik_end = dr.offset();
                            const float one_f = 0.0f;
                            std::vector<uint8_t> bad_full_ckv(ds_full4.begin(),
                                                              ds_full4.begin() + static_cast<ptrdiff_t>(src0_ckv_off));
                            {
                                maya::exec::StateWriter w(bad_full_ckv);
                                w.bytes(&one_f, sizeof(one_f));
                            }
                            bad_full_ckv.insert(bad_full_ckv.end(),
                                                ds_full4.begin() + static_cast<ptrdiff_t>(src0_ckv_end), ds_full4.end());
                            std::vector<uint8_t> bad_full_ik(ds_full4.begin(),
                                                             ds_full4.begin() + static_cast<ptrdiff_t>(src0_ik_off));
                            {
                                maya::exec::StateWriter w(bad_full_ik);
                                w.bytes(&one_f, sizeof(one_f));
                            }
                            bad_full_ik.insert(bad_full_ik.end(),
                                               ds_full4.begin() + static_cast<ptrdiff_t>(src0_ik_end), ds_full4.end());
                            maya::e2e::cpu_model ds_f1 = fx_ds4_32.make_model();
                            maya::e2e::cpu_model ds_f2 = fx_ds4_32.make_model();
                            (void) ds_f1.forward(p4.data(), 2u);
                            (void) ds_f2.forward(p4.data(), 2u);
                            bool rej_fckv = false, rej_fik = false;
                            try { ds_f1.load_state(bad_full_ckv.data(), bad_full_ckv.size()); }
                            catch (const std::exception &) { rej_fckv = true; }
                            try { ds_f2.load_state(bad_full_ik.data(), bad_full_ik.size()); }
                            catch (const std::exception &) { rej_fik = true; }
                            require(rej_fckv && rej_fik && ds_f1.position() == 2u && ds_f2.position() == 2u,
                                    "F21 DS4 load_state rejects short full source ckv and indexer vectors");
                        }

                        // Finding 32 (P0): Same-position (target_pos == old_pos == 1) late allocation failure
                        // on live CPU nc_real_ followed by TABLE-FREE restore_fixed_state, byte-for-byte
                        // save_state comparison, AND bit-exact next-token logits comparison!
                        {
                            const std::string nc_32_path = ring_tmp.file("mini_nc_f32_p0.gguf");
                            write_mini_nc_real_gguf(nc_32_path);
                            MiniModelFixture fx_nc32(nc_32_path);

                            maya::e2e::cpu_model nc_clean = fx_nc32.make_model();
                            const uint32_t t0 = 3u, t1 = 5u, t_probe = 7u;
                            (void) nc_clean.forward(&t0, 1u);
                            std::vector<uint8_t> clean_full_p1, clean_fx_p1;
                            nc_clean.save_state(clean_full_p1);
                            nc_clean.save_fixed_state(clean_fx_p1);
                            const std::vector<float> ref_next_lg = nc_clean.forward(&t_probe, 1u);

                            // Strip trailing Q4F2 table from clean_fx_p1 -> pure table-free Q4RF!
                            std::vector<uint8_t> notable_fx_p1 = clean_fx_p1;
                            {
                                const size_t q4f2_off = locate_q4f2_in_q4rf(notable_fx_p1);
                                require(q4f2_off != std::string::npos, "F32 located Q4F2 to build table-free snapshot");
                                notable_fx_p1.resize(q4f2_off);
                            }

                            // Verify table-free fixed restore on clean nc_real_ from BOTH pos=2 -> pos=1
                            // AND equal pos=1 -> pos=1 matches clean_full_p1 and ref_next_lg bit-for-bit.
                            {
                                maya::e2e::cpu_model nc_tf = fx_nc32.make_model();
                                nc_tf.load_state(clean_full_p1.data(), clean_full_p1.size());
                                (void) nc_tf.forward(&t1, 1u);
                                nc_tf.restore_fixed_state(notable_fx_p1.data(), notable_fx_p1.size());
                                nc_tf.restore_fixed_state(notable_fx_p1.data(), notable_fx_p1.size());
                                std::vector<uint8_t> restored_full;
                                nc_tf.save_state(restored_full);
                                const std::vector<float> got_next_lg = nc_tf.forward(&t_probe, 1u);
                                const auto clean_l1_kv = read_cpu_layer1_kv_bytes(clean_full_p1);
                                const auto rest_l1_kv  = read_cpu_layer1_kv_bytes(restored_full);
                                require(clean_l1_kv.first > 0u && clean_l1_kv.second > 0u &&
                                            rest_l1_kv == clean_l1_kv &&
                                            restored_full == clean_full_p1 &&
                                            vec_bit_equal(ref_next_lg, got_next_lg),
                                        "F32 P0 table-free restore from pos=2 and equal pos=1 restores exact KV bytes and next logits");
                            }

                            // Findings 32, 54 & 21: Explicit stage/write phase markers on live CPU nc_real_
                            // proving (a) post-staging/pre-write OOM stays clean and unpoisoned,
                            // (b) post-GDP-write OOM quarantines, and (c) post-KV-write OOM quarantines
                            // (refusing saves/restore/forward) and recovers bit-exact via load_state.
                            auto run_nc_phase_oom = [&](const char *arm_phase, bool expect_poison) -> bool {
                                maya::e2e::cpu_model probe_m = fx_nc32.make_model();
                                probe_m.load_state(clean_full_p1.data(), clean_full_p1.size());
                                bool saw_phase = false;
                                bool oom_threw = false;
                                {
                                    ScopedCpuPhaseObserver obs([&](const char *ph, uint32_t) {
                                        if (!saw_phase && std::strcmp(ph, arm_phase) == 0) {
                                            saw_phase        = true;
                                            g_fail_new_hits  = 0;
                                            g_fail_new_after = 0;
                                        }
                                    });
                                    try {
                                        (void) probe_m.forward(&t1, 1u);
                                    } catch (const std::bad_alloc &) {
                                        oom_threw = true;
                                    }
                                    g_fail_new_after = -1;
                                }
                                if (!saw_phase || !oom_threw || g_fail_new_hits != 1) return false;
                                if (!expect_poison) {
                                    if (probe_m.slot_poisoned() || probe_m.position() != 1u) return false;
                                    std::vector<uint8_t> chk_full;
                                    probe_m.save_state(chk_full);
                                    const std::vector<float> chk_lg = probe_m.forward(&t_probe, 1u);
                                    return chk_full == clean_full_p1 && vec_bit_equal(ref_next_lg, chk_lg);
                                }
                                if (!probe_m.slot_poisoned() || probe_m.position() != 1u) return false;
                                bool sv_ref = false, fx_ref = false, rf_ref = false, fw_ref = false;
                                try { std::vector<uint8_t> d; probe_m.save_state(d); } catch (const std::exception &) { sv_ref = true; }
                                try { std::vector<uint8_t> d; probe_m.save_fixed_state(d); } catch (const std::exception &) { fx_ref = true; }
                                try { probe_m.restore_fixed_state(notable_fx_p1.data(), notable_fx_p1.size()); } catch (const std::exception &) { rf_ref = true; }
                                try { (void) probe_m.forward(&t_probe, 1u); } catch (const std::exception &) { fw_ref = true; }
                                probe_m.load_state(clean_full_p1.data(), clean_full_p1.size());
                                std::vector<uint8_t> rec_full;
                                probe_m.save_state(rec_full);
                                const std::vector<float> rec_lg = probe_m.forward(&t_probe, 1u);
                                return sv_ref && fx_ref && rf_ref && fw_ref && !probe_m.slot_poisoned() &&
                                       rec_full == clean_full_p1 && vec_bit_equal(ref_next_lg, rec_lg);
                            };
                            const bool nc_post_stage_clean = run_nc_phase_oom("nc_post_stage", false);
                            const bool nc_post_gdp_quar    = run_nc_phase_oom("nc_post_gdp_write", true);
                            const bool nc_post_kv_quar     = run_nc_phase_oom("nc_post_kv_write", true);
                            require(nc_post_stage_clean && nc_post_gdp_quar && nc_post_kv_quar,
                                    "F32/F54/F21 live CPU nc_real_ explicit stage/GDP/KV phase markers prove pre-write OOM stays clean and post-write OOM quarantines with full load_state recovery");
                        }

                        // Finding 32/21/54: Table-free DS4 restore to pos=1 (0 completed compressed groups)
                        // from pos=4 (2 completed groups) and equal pos=1, plus explicit stage/write phase
                        // markers proving post-staging/pre-write OOM stays clean while post-win-ring and
                        // post-compressed-group OOM quarantine and recover cleanly via load_state!
                        {
                            std::vector<uint8_t> ds_notable_p1 = ds_fx1;
                            const size_t q4f2_off = locate_q4f2_in_q4rf(ds_notable_p1);
                            require(q4f2_off != std::string::npos, "F32 located DS4 Q4F2 for table-free strip");
                            ds_notable_p1.resize(q4f2_off);

                            maya::e2e::cpu_model ds_ref1 = fx_ds4_32.make_model();
                            (void) ds_ref1.forward(p4.data(), 1u);
                            std::vector<uint8_t> ds_ref_full1;
                            ds_ref1.save_state(ds_ref_full1);
                            const auto ds_clean_src0 = read_cpu_ds4_src0_bytes(ds_ref_full1);
                            const std::vector<float> ds_ref_lg1 = ds_ref1.forward(&probe, 1u);

                            maya::e2e::cpu_model ds_rew = fx_ds4_32.make_model();
                            (void) ds_rew.forward(p4.data(), 4u);
                            ds_rew.restore_fixed_state(ds_notable_p1.data(), ds_notable_p1.size());
                            ds_rew.restore_fixed_state(ds_notable_p1.data(), ds_notable_p1.size());
                            std::vector<uint8_t> ds_got_full1;
                            ds_rew.save_state(ds_got_full1);
                            const std::vector<float> ds_got_lg1 = ds_rew.forward(&probe, 1u);
                            require(ds_clean_src0.first == 0u && ds_clean_src0.second == 0u &&
                                        ds_got_full1 == ds_ref_full1 && vec_bit_equal(ds_ref_lg1, ds_got_lg1),
                                    "F32 table-free DS4 restore to pos=1 (0 completed groups) trims sources to empty and matches solo ref");

                            auto run_ds4_phase_oom = [&](const char *arm_phase, bool expect_poison) -> bool {
                                maya::e2e::cpu_model ds_probe = fx_ds4_32.make_model();
                                ds_probe.load_state(ds_ref_full1.data(), ds_ref_full1.size());
                                bool saw_phase = false;
                                bool ds_oom    = false;
                                {
                                    ScopedCpuPhaseObserver obs([&](const char *ph, uint32_t) {
                                        if (!saw_phase && std::strcmp(ph, arm_phase) == 0) {
                                            saw_phase        = true;
                                            g_fail_new_hits  = 0;
                                            g_fail_new_after = 0;
                                        }
                                    });
                                    try {
                                        (void) ds_probe.forward(&p4[1], 1u);
                                    } catch (const std::bad_alloc &) {
                                        ds_oom = true;
                                    }
                                    g_fail_new_after = -1;
                                }
                                if (!saw_phase || !ds_oom || g_fail_new_hits != 1) return false;
                                if (!expect_poison) {
                                    if (ds_probe.slot_poisoned() || ds_probe.position() != 1u) return false;
                                    std::vector<uint8_t> ds_chk_full;
                                    ds_probe.save_state(ds_chk_full);
                                    const std::vector<float> ds_chk_lg = ds_probe.forward(&probe, 1u);
                                    return ds_chk_full == ds_ref_full1 && vec_bit_equal(ds_ref_lg1, ds_chk_lg);
                                }
                                if (!ds_probe.slot_poisoned() || ds_probe.position() != 1u) return false;
                                bool sv_ref = false, fx_ref = false, rf_ref = false, fw_ref = false;
                                try { std::vector<uint8_t> d; ds_probe.save_state(d); } catch (const std::exception &) { sv_ref = true; }
                                try { std::vector<uint8_t> d; ds_probe.save_fixed_state(d); } catch (const std::exception &) { fx_ref = true; }
                                try { ds_probe.restore_fixed_state(ds_notable_p1.data(), ds_notable_p1.size()); } catch (const std::exception &) { rf_ref = true; }
                                try { (void) ds_probe.forward(&probe, 1u); } catch (const std::exception &) { fw_ref = true; }
                                ds_probe.load_state(ds_ref_full1.data(), ds_ref_full1.size());
                                std::vector<uint8_t> ds_rec_full;
                                ds_probe.save_state(ds_rec_full);
                                const std::vector<float> ds_rec_lg = ds_probe.forward(&probe, 1u);
                                return sv_ref && fx_ref && rf_ref && fw_ref && !ds_probe.slot_poisoned() &&
                                       ds_rec_full == ds_ref_full1 && vec_bit_equal(ds_ref_lg1, ds_rec_lg);
                            };
                            const bool ds_post_stage_clean = run_ds4_phase_oom("ds4_post_stage", false);
                            const bool ds_post_win_quar    = run_ds4_phase_oom("ds4_post_win_write", true);
                            const bool ds_post_comp_quar   = run_ds4_phase_oom("ds4_post_comp_write", true);
                            require(ds_post_stage_clean && ds_post_win_quar && ds_post_comp_quar,
                                    "F32/F21/F54 live CPU ds4_real_ explicit stage/win-ring/comp-group phase markers prove exact quarantine boundaries and load_state recovery");
                        }

                        // Finding 32/21: Omitted pooled vector (slice 10, hy4_pooled_cache) rejected on BOTH
                        // restore_fixed_state (Q4F2) AND full load_state (Q4RS) on live CPU hy4_real_!
                        {
                            const std::string hy4_cpu_path = ring_tmp.file("mini_hy4_f32_pool.gguf");
                            write_mini_hy4_real_gguf(hy4_cpu_path);
                            MiniModelFixture fx_hy4_cpu(hy4_cpu_path);
                            maya::e2e::cpu_model hy_src = fx_hy4_cpu.make_model();
                            (void) hy_src.forward(p4.data(), 4u);  // pos=4, kpool=2 -> 2 completed pools (32 floats) on layer 0!
                            std::vector<uint8_t> hy_fx4, hy_full4;
                            hy_src.save_fixed_state(hy_fx4);
                            hy_src.save_state(hy_full4);

                            // Zero out slice 10 (hy4_pooled_cache) in Q4F2:
                            std::vector<uint8_t> bad_hy_fx = hy_fx4;
                            const size_t hp2 = locate_q4f2_in_q4rf(bad_hy_fx);
                            require(hp2 != std::string::npos, "F32/F21 located Q4F2 in Hy4 fixed snapshot");
                            const size_t l0_pool_off = hp2 + 4u + 1u + 4u + 10u * 8u;
                            uint64_t orig_pool_sz = 0u;
                            std::memcpy(&orig_pool_sz, bad_hy_fx.data() + l0_pool_off, 8u);
                            const uint64_t z64 = 0u;
                            std::memcpy(bad_hy_fx.data() + l0_pool_off, &z64, 8u);

                            // Zero out slice 10 (hy4_pooled_cache) in full Q4RS:
                            maya::exec::StateReader hr(hy_full4.data(), hy_full4.size());
                            (void) hr.u32(); (void) hr.u32(); (void) hr.str();
                            for (int k = 0; k < 8; ++k) (void) hr.u32();
                            (void) hr.u64();
                            const uint32_t nh = hr.u32(); for (uint32_t i = 0; i < nh; ++i) (void) hr.u32();
                            const uint32_t nd = hr.u32(); for (uint32_t i = 0; i < nd; ++i) (void) hr.i32();
                            const uint32_t fnl = hr.u32();
                            for (uint32_t i = 0; i < fnl; ++i) {
                                size_t sn = 0;
                                (void) hr.u8(); (void) hr.slice(sn);
                                (void) hr.u8(); (void) hr.slice(sn); (void) hr.slice(sn);
                                (void) hr.u8(); for (int k = 0; k < 4; ++k) (void) hr.slice(sn);
                                (void) hr.u8(); for (int k = 0; k < 4; ++k) (void) hr.slice(sn);
                                (void) hr.u8(); for (int k = 0; k < 4; ++k) (void) hr.slice(sn);
                                (void) hr.slice(sn);
                            }
                            const uint32_t fns = hr.u32();
                            for (uint32_t i = 0; i < fns; ++i) { size_t sn = 0; (void) hr.slice(sn); (void) hr.slice(sn); }
                            (void) hr.u32();  // kv_nl
                            for (int k = 0; k < 10; ++k) { size_t sn = 0; (void) hr.slice(sn); }
                            const size_t pool_slice_off = hr.offset();
                            size_t pool_slice_b = 0u;
                            (void) hr.slice(pool_slice_b);
                            const size_t pool_slice_end = hr.offset();
                            std::vector<uint8_t> bad_hy_full(hy_full4.begin(),
                                                             hy_full4.begin() + static_cast<ptrdiff_t>(pool_slice_off));
                            {
                                maya::exec::StateWriter hw(bad_hy_full);
                                hw.bytes(nullptr, 0u);  // omitted pooled vector!
                            }
                            bad_hy_full.insert(bad_hy_full.end(),
                                               hy_full4.begin() + static_cast<ptrdiff_t>(pool_slice_end), hy_full4.end());

                            maya::e2e::cpu_model hy_d1 = fx_hy4_cpu.make_model();
                            (void) hy_d1.forward(p4.data(), 4u);
                            maya::e2e::cpu_model hy_d2 = fx_hy4_cpu.make_model();
                            (void) hy_d2.forward(p4.data(), 2u);
                            bool rej_pool_fx = false, rej_pool_full = false;
                            try { hy_d1.restore_fixed_state(bad_hy_fx.data(), bad_hy_fx.size()); }
                            catch (const std::exception &) { rej_pool_fx = true; }
                            try { hy_d2.load_state(bad_hy_full.data(), bad_hy_full.size()); }
                            catch (const std::exception &) { rej_pool_full = true; }
                            require(orig_pool_sz == 32u && pool_slice_b == 32u * sizeof(float) &&
                                        rej_pool_fx && rej_pool_full && hy_d1.position() == 4u && hy_d2.position() == 2u,
                                    "F32/F21 omitted Hy4 pooled vector (slice 10) rejected on BOTH restore_fixed_state and load_state");
                        }
                    }
                }

                // 4g. Finding 09: Ring eviction-horizon recording refusal (plus within-horizon positive control)!
                //     On ring-backed fx_gqa_swa with ring_cells=9, spill=false filled to pos=8:
                //     - Recording 1 token (final_pos=9 <= 9) SUCCEEDS and window_keep(8) restores cleanly.
                //     - Recording 2 tokens (final_pos=10 > 9) would evict rows needed by keep=0;
                //       both forward_all(record_window=true) and verify_batch_mtp MUST refuse upfront BEFORE advancing!
                //     - Subsequent 1-token forward (pos=8 -> 9 <= 9) succeeds and matches solo ref bit-for-bit!
                {
                    const std::vector<uint32_t> p8 = {3u, 5u, 7u, 9u, 11u, 13u, 15u, 17u};
                    maya::e2e::cpu_model sw_ref = fx_gqa_swa.make_model();
                    sw_ref.enable_kv_ring(9u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                    (void) sw_ref.forward(p8.data(), 8u);
                    const std::vector<float> sw_ref_lg = sw_ref.forward(&probe, 1u);

                    maya::e2e::cpu_model sw_m = fx_gqa_swa.make_model();
                    sw_m.enable_kv_ring(9u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                    (void) sw_m.forward(p8.data(), 8u);
                    // Positive control: within horizon (8 + 1 == 9 <= ring_cells), record + keep=0 succeeds!
                    {
                        std::vector<float> ok_lg;
                        const uint32_t ok_one[1] = {19u};
                        sw_m.forward_all(ok_one, 1u, /*record_window=*/true, &ok_lg, nullptr);
                        sw_m.window_keep(8u);
                        require(sw_m.position() == 8u,
                                "F09 within-horizon ring recording + keep=0 rewinds cleanly to pos=8");
                    }
                    const uint32_t two_t[2] = {21u, 23u};
                    bool fwd_all_refused = false;
                    try {
                        std::vector<float> lg_tmp;
                        sw_m.forward_all(two_t, 2u, /*record_window=*/true, &lg_tmp, nullptr);
                    } catch (const std::exception &) {
                        fwd_all_refused = true;
                    }
                    require(fwd_all_refused && sw_m.position() == 8u,
                            "F09 forward_all refuses recording across ring eviction horizon before advancing");

                    bool vbm_refused = false;
                    try {
                        maya::exec::BatchMtpVerifyItem vi{0u, {21u, 23u}, true, false, true, true, nullptr};
                        (void) sw_m.verify_batch_mtp({vi}, /*auto_rewind=*/false);
                    } catch (const std::exception &) {
                        vbm_refused = true;
                    }
                    require(vbm_refused && sw_m.position() == 8u,
                            "F09 verify_batch_mtp refuses recording across ring eviction horizon before mutating");
                    const std::vector<float> sw_after_refusal = sw_m.forward(&probe, 1u);
                    require(vec_bit_equal(sw_ref_lg, sw_after_refusal),
                            "F09 ring owner matches solo ref bit-for-bit after eviction-horizon recording refusal");

                    // Finding 09/21/47: Mixed SWA+MLA ring fixture (ik2 recipe with layers 0,1,3 SWA and
                    // layer 2 full-context MLA; max_layers_=2 still executes step.end = n_layer in generic
                    // dispatch!) filled to capacity (ring_cells=8, pos=8): recording across eviction horizon
                    // MUST refuse with STRICTLY 0 new writes & 0 new evictions, and next-token logits after
                    // refusal MUST match a clean reference bit-for-bit!
                    const std::string swa_only_path = ring_tmp.file("mini_swa_only.gguf");
                    const maya::recipe::layer_recipe ik2_rec[4] = {
                        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
                         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
                        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
                         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias | maya::recipe::flag_l2_clip)},
                        {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
                         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
                        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
                         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)},
                    };
                    write_mini_ring_gguf(swa_only_path, "inkling2", "ik2", ik2_rec,
                                         maya::recipe::cap_vision | maya::recipe::cap_parallel, 0u);
                    MiniModelFixture fx_swa_only(swa_only_path);
                    maya::e2e::cpu_model swa_only = fx_swa_only.make_model();
                    swa_only.set_max_layers(2u);  // Mixed SWA+MLA fixture: generic dispatch still runs layer 2 MLA!
                    swa_only.enable_kv_ring(8u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                    (void) swa_only.forward(p8.data(), 8u);
                    std::vector<uint8_t> swa_clean_p8;
                    swa_only.save_state(swa_clean_p8);
                    const uint64_t fwd_before_swa = swa_only.forwarded_tokens();
                    const auto st_before_swa      = swa_only.kv_stats();
                    bool swa_only_refused = false;
                    try {
                        std::vector<float> lg_tmp;
                        swa_only.forward_all(two_t, 2u, /*record_window=*/true, &lg_tmp, nullptr);
                    } catch (const std::exception &) {
                        swa_only_refused = true;
                    }
                    const auto st_after_swa = swa_only.kv_stats();
                    require(swa_only_refused && swa_only.position() == 8u &&
                                swa_only.forwarded_tokens() == fwd_before_swa &&
                                st_after_swa.evictions == st_before_swa.evictions &&
                                st_after_swa.resident_count == st_before_swa.resident_count,
                            "F09/F21 mixed SWA+MLA ring refuses 2-token eviction-horizon record with ZERO writes or evictions");

                    // Finding 47 (P1): 1-token control (pos=8, 8 cells, window 8, max_layers_=2, mixed SWA+MLA
                    // where layer 2 is MLA executed by generic dispatch step.end = n_layer)!
                    // MUST refuse recording 1 token (8 + 1 = 9 > 8) BEFORE ANY write, AND next-token logits
                    // from the post-refusal state MUST match a clean reference bit-for-bit!
                    {
                        const uint32_t one_t[1] = {21u};
                        const uint64_t fwd_before_f47 = swa_only.forwarded_tokens();
                        const auto st_before_f47      = swa_only.kv_stats();
                        bool f47_refused = false;
                        try {
                            std::vector<float> lg_tmp;
                            swa_only.forward_all(one_t, 1u, /*record_window=*/true, &lg_tmp, nullptr);
                        } catch (const std::exception &) {
                            f47_refused = true;
                        }
                        const auto st_after_f47 = swa_only.kv_stats();
                        std::vector<uint8_t> swa_after_f47;
                        swa_only.save_state(swa_after_f47);

                        maya::e2e::cpu_model f47_ref = fx_swa_only.make_model();
                        f47_ref.set_max_layers(2u);
                        f47_ref.enable_kv_ring(16u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                        (void) f47_ref.forward(p8.data(), 8u);
                        const std::vector<float> f47_ref_next = f47_ref.forward(&probe, 1u);

                        maya::e2e::cpu_model f47_cont = fx_swa_only.make_model();
                        f47_cont.set_max_layers(2u);
                        f47_cont.enable_kv_ring(16u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                        f47_cont.load_state(swa_after_f47.data(), swa_after_f47.size());
                        const std::vector<float> f47_got_next = f47_cont.forward(&probe, 1u);

                        require(f47_refused && swa_only.position() == 8u &&
                                    swa_only.forwarded_tokens() == fwd_before_f47 &&
                                    st_after_f47.evictions == st_before_f47.evictions &&
                                    st_after_f47.resident_count == st_before_f47.resident_count &&
                                    swa_after_f47 == swa_clean_p8 &&
                                    vec_bit_equal(f47_ref_next, f47_got_next),
                                "F47 1-token control refuses before any write and preserves exact state and bit-exact next logits");
                    }

                    // Bounded spill on SWA-only ring (ring_cells=4, spill_limit_bytes=256) refuses once spill drops rows!
                    maya::e2e::cpu_model swa_bspill = fx_swa_only.make_model();
                    swa_bspill.set_max_layers(2u);
                    swa_bspill.enable_kv_ring(4u, /*spill_enabled=*/true, /*spill_limit_bytes=*/256u, MAYA_KV_F32);
                    (void) swa_bspill.forward(p8.data(), 4u);
                    bool swa_bspill_refused = false;
                    try {
                        const uint32_t four_t[4] = {21u, 23u, 25u, 27u};
                        std::vector<float> lg_tmp;
                        swa_bspill.forward_all(four_t, 4u, /*record_window=*/true, &lg_tmp, nullptr);
                    } catch (const std::exception &) {
                        swa_bspill_refused = true;
                    }
                    require(swa_bspill_refused && swa_bspill.position() == 4u,
                            "F09/F21 bounded-spill SWA-only ring refuses recording across spill capacity drop");
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// D1 (#1692): Parallel drafting policy, fail-closed auto default, --require-mtp
// -----------------------------------------------------------------------------

void test_d1_parallel_draft_policy() {
    using namespace maya::policy;

    // 1. Convenience predicates delegate strictly to resolve_parallel_draft_policy (Finding 06).
    {
        ParallelDraftPolicyInput in{};
        in.drafting_mode = "auto";
        in.serve = true;
        in.has_trained_head = true;
        in.verify_window_cap = 8;
        in.per_slot_ownership = true;
        in.safe_rollback = true;
        in.supports_grouped_verify = true;

        in.parallel = 2;
        in.parallel_auto_proven = false;
        require(!parallel_auto_mtp_allowed(in), "D1 parallel=2 auto disallowed by default");
        require(!per_slot_verify_enabled(in), "D1 parallel=2 auto per-slot verify off by default");
        require(!grouped_verify_enabled(in), "D1 parallel=2 auto grouped verify off by default");

        in.parallel = 1;
        require(parallel_auto_mtp_allowed(in), "D1 solo auto allowed when safe_rollback=true");

        // Finding 06: serve=false solo auto MUST agree cleanly between helper and resolver!
        {
            auto non_serve = in;
            non_serve.serve = false;
            non_serve.parallel = 1;
            const auto d_ns1 = resolve_parallel_draft_policy(non_serve);
            require(d_ns1.ok && d_ns1.use_mtp && parallel_auto_mtp_allowed(non_serve),
                    "F06 serve=false solo auto agrees between resolve_parallel_draft_policy and parallel_auto_mtp_allowed");

            non_serve.parallel = 2;
            non_serve.parallel_auto_proven = false;
            const auto d_ns2 = resolve_parallel_draft_policy(non_serve);
            require(d_ns2.ok && !d_ns2.use_mtp && !parallel_auto_mtp_allowed(non_serve),
                    "F06 serve=false parallel=2 auto agrees (both false)");
        }

        in.parallel = 4;
        in.parallel_auto_proven = true;
        in.calibration_matched = true;
        in.calibration_off = false;
        require(parallel_auto_mtp_allowed(in), "D1 proven parallel=4 auto with matched calib allowed");
        require(per_slot_verify_enabled(in), "D1 proven parallel=4 auto enables per-slot verify");
        require(grouped_verify_enabled(in), "D1 proven parallel=4 auto with explicit grouping enables grouped verify");

        in.drafting_mode = "mtp";
        in.parallel_auto_proven = false;
        in.supports_grouped_verify = false;
        in.n_devices = 4u;  // must NOT act as grouping proxy!
        in.is_cpu_backend = true;  // must NOT act as grouping proxy!
        require(per_slot_verify_enabled(in) && !grouped_verify_enabled(in),
                "F06 explicit supports_grouped_verify replaces CPU/device-count proxy");
    }

    // 2. resolve_parallel_draft_policy: fail-closed parallel > 1 auto -> plain fallback.
    {
        ParallelDraftPolicyInput in{};
        in.drafting_mode = "auto";
        in.serve = true;
        in.parallel = 2;
        in.has_trained_head = true;
        in.verify_window_cap = 8;
        in.per_slot_ownership = true;
        in.safe_rollback = true;
        const auto d = resolve_parallel_draft_policy(in);
        require(d.ok && !d.use_mtp && d.source == DraftSourceKind::None,
                "D1 parallel auto without proof fails closed to plain");
        require(!d.reason.empty(), "D1 fail-closed parallel auto records explicit reason");
    }

    // 3. Solo auto succeeds with auto window 4 bounded by verify_window_cap; single-slot rollback safety enforced!
    {
        ParallelDraftPolicyInput in{};
        in.drafting_mode = "auto";
        in.serve = true;
        in.parallel = 1;
        in.has_trained_head = true;
        in.verify_window_cap = 8;
        in.safe_rollback = true;
        const auto d = resolve_parallel_draft_policy(in);
        require(d.ok && d.use_mtp && d.effective_window == 4, "D1 solo auto uses window 4 when cap>=4");

        in.verify_window_cap = 3;
        const auto d_cap = resolve_parallel_draft_policy(in);
        require(d_cap.ok && d_cap.use_mtp && d_cap.effective_window == 3,
                "D1 auto window bounded by verify_window_cap");

        // Finding 06: single-slot --require-mtp and explicit mtp/on MUST NOT bypass safe_rollback!
        in.verify_window_cap = 8;
        in.safe_rollback = false;
        in.require_mtp = true;
        const auto d_req_unsafe = resolve_parallel_draft_policy(in);
        require(!d_req_unsafe.ok && !d_req_unsafe.use_mtp,
                "F06 single-slot --require-mtp fails closed without safe_rollback");

        in.require_mtp = false;
        in.drafting_mode = "mtp";
        const auto d_exp_unsafe = resolve_parallel_draft_policy(in);
        require(d_exp_unsafe.ok && !d_exp_unsafe.use_mtp && d_exp_unsafe.source == DraftSourceKind::None &&
                    d_exp_unsafe.effective_window == 0 && !d_exp_unsafe.reason.empty(),
                "F06 single-slot explicit mtp falls back to plain without safe_rollback");

        in.drafting_mode = "on";
        const auto d_on_unsafe = resolve_parallel_draft_policy(in);
        require(d_on_unsafe.ok && !d_on_unsafe.use_mtp && d_on_unsafe.source == DraftSourceKind::None &&
                    d_on_unsafe.effective_window == 0 && !d_on_unsafe.reason.empty(),
                "F06 single-slot explicit on falls back to plain without safe_rollback");

        // Finding 06: lookup-only and mtp+lookup fallback require safe_rollback!
        in.drafting_mode = "lookup";
        const auto d_lk_unsafe = resolve_parallel_draft_policy(in);
        require(d_lk_unsafe.ok && !d_lk_unsafe.use_lookup && d_lk_unsafe.source == DraftSourceKind::None &&
                    d_lk_unsafe.effective_window == 0 && !d_lk_unsafe.reason.empty(),
                "F06 lookup-only falls back to plain without safe_rollback");

        in.drafting_mode = "mtp+lookup";
        const auto d_ml_unsafe = resolve_parallel_draft_policy(in);
        require(d_ml_unsafe.ok && !d_ml_unsafe.use_mtp && !d_ml_unsafe.use_lookup &&
                    d_ml_unsafe.source == DraftSourceKind::None && d_ml_unsafe.effective_window == 0 &&
                    !d_ml_unsafe.reason.empty(),
                "F06 mtp+lookup falls back to plain without safe_rollback");
    }

    // 4. --require-mtp fails closed on off, dflash2, lookup, missing head, unusable layout, cap < 2.
    {
        ParallelDraftPolicyInput base{};
        base.serve = true;
        base.parallel = 2;
        base.require_mtp = true;
        base.has_trained_head = true;
        base.verify_window_cap = 8;
        base.per_slot_ownership = true;
        base.safe_rollback = true;
        base.supports_grouped_verify = true;

        for (const char *bad_mode : {"off", "lookup"}) {
            auto in = base;
            in.drafting_mode = bad_mode;
            const auto d = resolve_parallel_draft_policy(in);
            require(!d.ok && !d.use_mtp, "D1 --require-mtp fails closed on off/lookup");
        }
        {
            auto in = base;
            in.drafting_mode = "auto";
            in.dflash2 = true;
            const auto d = resolve_parallel_draft_policy(in);
            require(!d.ok && !d.use_mtp, "D1 --require-mtp fails closed on external dflash2");
        }
        {
            auto in = base;
            in.drafting_mode = "auto";
            in.has_trained_head = false;
            const auto d = resolve_parallel_draft_policy(in);
            require(!d.ok, "D1 --require-mtp fails closed without trained MTP head");
        }
        {
            auto in = base;
            in.drafting_mode = "mtp";
            in.per_slot_ownership = false;
            const auto d = resolve_parallel_draft_policy(in);
            require(!d.ok, "D1 --require-mtp fails closed without per-slot ownership");
        }
        {
            auto in = base;
            in.drafting_mode = "mtp";
            in.verify_window_cap = 1;
            const auto d = resolve_parallel_draft_policy(in);
            require(!d.ok, "D1 --require-mtp fails closed when verify_window_cap < 2");
        }
        // Calibration flip CANNOT override --require-mtp!
        {
            auto in = base;
            in.drafting_mode = "auto";
            in.calibration_matched = true;
            in.calibration_off = true;
            in.supports_grouped_verify = true;
            const auto d = resolve_parallel_draft_policy(in);
            require(d.ok && d.use_mtp && d.per_slot_verify && d.grouped_verify && !d.run_calibration,
                    "D1 --require-mtp cannot be overridden by off calibration and preserves grouped verify");
        }
        // Serial per-slot vs grouped verify distinction via explicit supports_grouped_verify.
        {
            auto in = base;
            in.drafting_mode = "mtp";
            in.supports_grouped_verify = false;
            const auto d = resolve_parallel_draft_policy(in);
            require(d.ok && d.use_mtp && d.per_slot_verify && !d.grouped_verify,
                    "D1 serial per-slot verify is distinct from grouped verify");
        }
    }

    // 5. External DFlash2 route ownership + Finding 06 window/rollback/off/ownership gates.
    {
        ParallelDraftPolicyInput in{};
        in.drafting_mode = "auto";
        in.serve = true;
        in.parallel = 1;
        in.dflash2 = true;
        in.verify_window_cap = 8;
        in.safe_rollback = true;
        const auto d_solo = resolve_parallel_draft_policy(in);
        require(d_solo.ok && d_solo.use_dflash2 && d_solo.effective_window >= 2 && !d_solo.run_calibration,
                "D1 external DFlash2 owns route without native calibration");

        // Finding 06: external selection MUST NEVER succeed with effective window 0 or !safe_rollback or off!
        {
            auto bad = in;
            bad.verify_window_cap = 1;
            const auto d0 = resolve_parallel_draft_policy(bad);
            require(!d0.ok && !d0.use_dflash2, "F06 external DFlash2 fails closed when effective window < 2");
        }
        {
            auto bad = in;
            bad.safe_rollback = false;
            const auto d0 = resolve_parallel_draft_policy(bad);
            require(!d0.ok && !d0.use_dflash2, "F06 external DFlash2 fails closed without safe_rollback");
        }
        {
            auto bad = in;
            bad.drafting_mode = "off";
            const auto d0 = resolve_parallel_draft_policy(bad);
            require(!d0.ok && !d0.use_dflash2, "F06 external DFlash2 fails closed when drafting=off");
        }
        {
            auto bad = in;
            bad.parallel = 2;
            bad.supports_parallel_taps = true;
            bad.per_slot_ownership = false;
            const auto d0 = resolve_parallel_draft_policy(bad);
            require(!d0.ok && !d0.use_dflash2, "F06 external DFlash2 requires per-slot ownership for parallel>1");
        }

        in.parallel = 2;
        in.per_slot_ownership = true;
        in.supports_parallel_taps = false;
        const auto d_par = resolve_parallel_draft_policy(in);
        require(!d_par.ok && !d_par.use_dflash2 && !d_par.run_calibration,
                "D1 external DFlash2 rejects unsupported parallel taps before calibration");
    }

    // 6. Proven parallel auto requires matched non-off parallel calibration.
    {
        ParallelDraftPolicyInput in{};
        in.drafting_mode = "auto";
        in.serve = true;
        in.parallel = 4;
        in.has_trained_head = true;
        in.verify_window_cap = 8;
        in.per_slot_ownership = true;
        in.safe_rollback = true;
        in.parallel_auto_proven = true;
        in.calibration_matched = false;
        const auto d_missing = resolve_parallel_draft_policy(in);
        require(d_missing.ok && !d_missing.use_mtp, "D1 proven parallel auto requires matched parallel calibration");

        in.calibration_matched = true;
        in.calibration_off = true;
        const auto d_off = resolve_parallel_draft_policy(in);
        require(d_off.ok && !d_off.use_mtp, "D1 off parallel calibration keeps parallel auto disabled");

        in.calibration_off = false;
        const auto d_ok = resolve_parallel_draft_policy(in);
        require(d_ok.ok && d_ok.use_mtp && d_ok.effective_window == 4,
                "D1 proven parallel auto with matched non-off calibration enables MTP");
    }
}

// -----------------------------------------------------------------------------
// D2: Physical slots 0..1023, preflight & rollback, cold cpu_model, keep=0, single DONE
// -----------------------------------------------------------------------------

void test_d2_parallel_batch_and_cold_cpu(const std::string &gguf_path) {
    // 1. validate_batch_decode_items: slots 0, 31, 32, 1023, dense vs legacy mask, dup/range rejection.
    {
        std::vector<maya::exec::BatchDecodeItem> low_items = {
            {0u, 3u, true, false, true},
            {31u, 5u, true, false, false},
            {999u, 9999u, false, false, false},  // inactive hole ignored
        };
        const auto v_low = maya::exec::validate_batch_decode_items(low_items, 64u, "test");
        require(!v_low.uses_dense_mask && v_low.active_mask == ((1u << 0u) | (1u << 31u)),
                "D2 slots < 32 keep legacy physical bitmask");
        require(v_low.physical_slots.size() == 2u && v_low.physical_slots[1] == 31u,
                "D2 physical_slots records active physical IDs");

        std::vector<maya::exec::BatchDecodeItem> high_items = {
            {32u, 3u, true, false, true},
            {1023u, 5u, true, false, true},
        };
        const auto v_high = maya::exec::validate_batch_decode_items(high_items, 64u, "test");
        require(v_high.uses_dense_mask && v_high.active_mask == 0x3u,
                "D2 slots >= 32 use dense per-batch mask without 1u<<32 UB");
        require(v_high.physical_slots[0] == 32u && v_high.physical_slots[1] == 1023u,
                "D2 physical_slots preserves slot 32 and slot 1023");

        std::vector<maya::exec::BatchDecodeItem> high_other = {
            {33u, 3u, true, false, true},
            {1023u, 5u, true, false, true},
        };
        const auto v_other = maya::exec::validate_batch_decode_items(high_other, 64u, "test");
        require(v_high.slots_hash != v_other.slots_hash,
                "D2 dense batches with different physical slot IDs have distinct slots_hash");

        // Duplicate physical slot >= 32 rejected!
        bool threw = false;
        try {
            std::vector<maya::exec::BatchDecodeItem> dup = {
                {40u, 1u, true, false, false},
                {40u, 2u, true, false, false},
            };
            (void) maya::exec::validate_batch_decode_items(dup, 64u, "test");
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw, "D2 duplicate physical slot >= 32 rejected");

        // Slot >= 1024 rejected!
        threw = false;
        try {
            std::vector<maya::exec::BatchDecodeItem> oob = {{1024u, 1u, true, false, false}};
            (void) maya::exec::validate_batch_decode_items(oob, 64u, "test");
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw, "D2 slot >= 1024 rejected");
    }

    // 2. run_verify_batch_mtp: full preflight before mutation + mid-batch failure rollback & RAII restore!
    {
        uint32_t cur_slot = 5u;
        bool cur_ablate = true;
        std::map<uint32_t, uint32_t> pos = {{32u, 10u}, {33u, 20u}, {34u, 30u}};
        std::vector<uint32_t> rewound_slots;
        std::vector<uint32_t> invalidated_slots;
        int forward_calls = 0;

        maya::exec::VerifyBatchCallbacks cb{};
        const uint64_t mock_owner_tok = maya::exec::allocate_owner_lifetime_token();
        auto retire_mock_tok = maya::exec::make_scope_exit([&]() noexcept {
            maya::exec::retire_local_unusable_owner_token(mock_owner_tok);
        });
        cb.owner_token     = mock_owner_tok;
        cb.get_active_slot = [&]() { return cur_slot; };
        cb.get_ablate = [&]() { return cur_ablate; };
        cb.select_slot = [&](uint32_t s) { cur_slot = s; };
        cb.set_ablate = [&](bool a) { cur_ablate = a; };
        cb.get_position = [&]() { return pos[cur_slot]; };
        cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
            ++forward_calls;
            if (cur_slot == 33u) {
                throw std::runtime_error("injected mid-batch failure on slot 33");
            }
            pos[cur_slot] += c;
            if (l) l->assign(static_cast<size_t>(c) * 16u, 0.0f);
            if (a) a->assign(c, 1);
        };
        cb.window_keep = [&](uint32_t kp) {
            pos[cur_slot] = kp;
            rewound_slots.push_back(cur_slot);
        };
        cb.invalidate_slot = [&](uint32_t s) { invalidated_slots.push_back(s); };

        // 2a. Invalid 2nd item (bad token) must fail preflight with ZERO forward_all calls!
        bool threw = false;
        try {
            std::vector<maya::exec::BatchMtpVerifyItem> bad = {
                {32u, {1u, 2u}, true, false, true, false},
                {33u, {1u, 99u}, true, false, true, false},
            };
            (void) maya::exec::run_verify_batch_mtp(bad, 16u, false, "test", cb);
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw && forward_calls == 0 && pos[32u] == 10u && cur_slot == 5u && cur_ablate,
                "D2 verify_batch_mtp preflight rejects bad 2nd item before mutating 1st slot");

        // 2b. Mid-batch throw on slot 33 AFTER slot 33 has ALREADY advanced pos (post-write throw, Finding 09)
        //     must recover BOTH slot 32 AND slot 33, leave slot 34 intact, and restore cur_slot/cur_ablate!
        rewound_slots.clear();
        invalidated_slots.clear();
        cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
            ++forward_calls;
            pos[cur_slot] += c;  // mutate BEFORE throwing on slot 33!
            if (cur_slot == 33u) {
                throw std::runtime_error("injected post-write mid-batch failure on slot 33");
            }
            if (l) l->assign(static_cast<size_t>(c) * 16u, 0.0f);
            if (a) a->assign(c, 1);
        };
        threw = false;
        try {
            std::vector<maya::exec::BatchMtpVerifyItem> items = {
                {32u, {1u, 2u}, true, false, true, false},
                {33u, {1u, 2u}, true, false, true, false},
                {34u, {1u, 2u}, true, false, true, false},
            };
            (void) maya::exec::run_verify_batch_mtp(items, 16u, /*auto_rewind=*/false, "test", cb);
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw, "D2 post-write mid-batch failure rethrows");
        require(pos[32u] == 10u && pos[33u] == 20u,
                "F09 post-write throw recovers BOTH earlier slot 32 AND failing slot 33 to pos0");
        require(pos[34u] == 30u, "D2 mid-batch failure leaves untouched later slot 34 intact");
        require(cur_slot == 5u && cur_ablate, "D2 RAII guard restores prior active slot and steering");

        // 2c. Finding 09: auto_rewind=true mid-batch failure recovers auto-closed slot 32 via restore_pre_image,
        //     and when restore_pre_image is absent or fails, quarantines via invalidate_slot!
        {
            std::map<uint32_t, uint32_t> pre_img;
            rewound_slots.clear();
            invalidated_slots.clear();
            cb.save_pre_image = [&](uint32_t s, std::vector<uint8_t> &img) -> bool {
                pre_img[s] = pos[s];
                img = {1u};
                return true;
            };
            cb.restore_pre_image = [&](uint32_t s, const std::vector<uint8_t> &) {
                pos[s] = pre_img[s];
            };
            threw = false;
            try {
                std::vector<maya::exec::BatchMtpVerifyItem> items = {
                    {32u, {1u, 2u}, true, false, true, false},
                    {33u, {1u, 2u}, true, false, true, false},
                };
                (void) maya::exec::run_verify_batch_mtp(items, 16u, /*auto_rewind=*/true, "test", cb);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw && pos[32u] == 10u && pos[33u] == 20u,
                    "F09 auto_rewind=true mid-batch failure restores closed slot 32 via pre-image");

            // Now remove restore_pre_image and make window_keep throw on slot 33 -> MUST quarantine both!
            cb.save_pre_image = nullptr;
            cb.restore_pre_image = nullptr;
            cb.window_keep = [&](uint32_t kp) {
                if (cur_slot == 33u) throw std::runtime_error("restore failure");
                pos[cur_slot] = kp;
            };
            invalidated_slots.clear();
            threw = false;
            try {
                std::vector<maya::exec::BatchMtpVerifyItem> items = {
                    {32u, {1u, 2u}, true, false, true, false},
                    {33u, {1u, 2u}, true, false, true, false},
                };
                (void) maya::exec::run_verify_batch_mtp(items, 16u, /*auto_rewind=*/true, "test", cb);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw &&
                        std::find(invalidated_slots.begin(), invalidated_slots.end(), 32u) != invalidated_slots.end() &&
                        std::find(invalidated_slots.begin(), invalidated_slots.end(), 33u) != invalidated_slots.end(),
                    "F09 failed/unavailable rollback quarantines affected owners via invalidate_slot");
            pos[32u] = 10u; pos[33u] = 20u;
            maya::exec::clear_local_unusable_owner_token(mock_owner_tok, -1);
            cb.window_keep = [&](uint32_t kp) { pos[cur_slot] = kp; };
        }

        // 2d. Finding 08: active-empty verify item rejected before mutation!
        {
            const int calls_before = forward_calls;
            threw = false;
            try {
                std::vector<maya::exec::BatchMtpVerifyItem> bad_empty = {
                    {32u, {}, true, false, true, false},
                };
                (void) maya::exec::run_verify_batch_mtp(bad_empty, 16u, false, "test", cb);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw && forward_calls == calls_before,
                    "F08 active empty verify item rejected before mutation");
        }

        // 2e. Finding 05: finalize_verify_slot_result & callback shape validation reject empty/short/negative outputs!
        {
            maya::exec::BatchMtpVerifyItem it{32u, {1u}, true, false, true, false};
            maya::exec::BatchMtpVerifySlotResult sr{};
            // Empty argmax AND empty logits -> MUST throw (never read argmax[0])!
            threw = false;
            try {
                maya::exec::finalize_verify_slot_result(it, 16u, sr);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "F05 empty argmax+logits rejected safely without argmax[0] UB");

            // Short logits -> MUST throw!
            sr.logits = {0.1f, 0.2f};
            sr.argmax.clear();
            threw = false;
            try {
                maya::exec::finalize_verify_slot_result(it, 16u, sr);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "F05 short logits vector rejected safely");

            // Negative argmax token -> MUST throw!
            sr.logits.clear();
            sr.argmax = {-1};
            threw = false;
            try {
                maya::exec::finalize_verify_slot_result(it, 16u, sr);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "F05 negative argmax token rejected safely");

            // Malformed callback output during run_verify_batch_mtp recovers mutated owner!
            cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
                pos[cur_slot] += c;
                if (l) l->clear();
                if (a) a->clear();
            };
            threw = false;
            try {
                std::vector<maya::exec::BatchMtpVerifyItem> items = {
                    {32u, {1u}, true, false, true, false},
                };
                (void) maya::exec::run_verify_batch_mtp(items, 16u, false, "test", cb);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw && pos[32u] == 10u,
                    "F05 malformed callback result in run_verify_batch_mtp throws and recovers owner");
        }

        // 2f. Finding 09: restore_selection_independently still restores steering when slot restore throws!
        {
            bool steer_restored = false;
            std::exception_ptr err;
            maya::exec::restore_selection_independently(
                []() { throw std::runtime_error("slot restore failed"); },
                [&]() { steer_restored = true; },
                &err);
            require(steer_restored && err != nullptr,
                    "F09 restore_selection_independently restores steering even when slot restore fails");
        }

        // 2g. Finding 09: throwing final select_slot(prev_slot) rolls back ALL earlier slots!
        {
            pos[32u] = 10u; pos[33u] = 20u; cur_slot = 5u; cur_ablate = true;
            bool throw_final_select = true;
            cb.select_slot = [&](uint32_t s) {
                if (throw_final_select && s == 5u && pos[32u] > 10u && pos[33u] > 20u) {
                    throw_final_select = false;
                    throw std::runtime_error("injected final select_slot(prev) failure");
                }
                cur_slot = s;
            };
            cb.select_slot_recovery = [&](uint32_t s) { cur_slot = s; };
            cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
                pos[cur_slot] += c;
                if (l) l->assign(static_cast<size_t>(c) * 16u, 0.0f);
                if (a) a->assign(c, 1);
            };
            cb.window_keep = [&](uint32_t kp) { pos[cur_slot] = kp; };
            threw = false;
            try {
                std::vector<maya::exec::BatchMtpVerifyItem> items = {
                    {32u, {1u, 2u}, true, false, true, false},
                    {33u, {1u, 2u}, true, false, true, false},
                };
                (void) maya::exec::run_verify_batch_mtp(items, 16u, /*auto_rewind=*/false, "test", cb);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw && pos[32u] == 10u && pos[33u] == 20u,
                    "F09 throwing final select_slot(prev) rolls back ALL earlier touched slots");

            // 2h. Finding 09: middle of 3 slots poisons active owner so ordinary select_slot fails,
            //     recovery uses select_slot_recovery so sibling slot 32 STILL rolls back cleanly!
            pos[32u] = 10u; pos[33u] = 20u; pos[34u] = 30u; cur_slot = 5u;
            bool slot33_poisoned = false;
            invalidated_slots.clear();
            cb.select_slot = [&](uint32_t s) {
                if (slot33_poisoned && cur_slot == 33u && s != 33u) {
                    throw std::runtime_error("ordinary select_slot refused on poisoned slot 33");
                }
                cur_slot = s;
            };
            cb.select_slot_recovery = [&](uint32_t s) { cur_slot = s; };
            cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
                pos[cur_slot] += c;
                if (cur_slot == 33u) {
                    slot33_poisoned = true;
                    throw std::runtime_error("mid-slot 33 failure");
                }
                if (l) l->assign(static_cast<size_t>(c) * 16u, 0.0f);
                if (a) a->assign(c, 1);
            };
            cb.window_keep = [&](uint32_t kp) {
                if (cur_slot == 33u) throw std::runtime_error("slot 33 recovery failed");
                pos[cur_slot] = kp;
            };
            cb.invalidate_slot = [&](uint32_t s) { invalidated_slots.push_back(s); };
            threw = false;
            try {
                std::vector<maya::exec::BatchMtpVerifyItem> items = {
                    {32u, {1u, 2u}, true, false, true, false},
                    {33u, {1u, 2u}, true, false, true, false},
                    {34u, {1u, 2u}, true, false, true, false},
                };
                (void) maya::exec::run_verify_batch_mtp(items, 16u, /*auto_rewind=*/false, "test", cb);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw && pos[32u] == 10u && pos[34u] == 30u &&
                        std::find(invalidated_slots.begin(), invalidated_slots.end(), 33u) != invalidated_slots.end(),
                    "F09 poisoned middle slot recovery still recovers sibling slot 32 via select_slot_recovery");

            // 2i. Finding 08: per-request cancellation flipped during slot 1 cancels before slot 2 and rolls back slot 1!
            maya::exec::clear_local_unusable_owner_token(mock_owner_tok, -1);
            pos[32u] = 10u; pos[33u] = 20u; cur_slot = 5u; slot33_poisoned = false;
            std::atomic<bool> cancel2{false};
            int fwd_cnt = 0;
            cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
                ++fwd_cnt;
                pos[cur_slot] += c;
                if (cur_slot == 32u) cancel2.store(true, std::memory_order_relaxed);
                if (l) l->assign(static_cast<size_t>(c) * 16u, 0.0f);
                if (a) a->assign(c, 1);
            };
            cb.window_keep = [&](uint32_t kp) { pos[cur_slot] = kp; };
            bool caught_cancel = false;
            try {
                maya::exec::BatchMtpVerifyItem i1{32u, {1u, 2u}, true, false, true, false, nullptr};
                maya::exec::BatchMtpVerifyItem i2{33u, {1u, 2u}, true, false, true, false, &cancel2};
                (void) maya::exec::run_verify_batch_mtp({i1, i2}, 16u, /*auto_rewind=*/false, "test", cb);
            } catch (const q4::request_cancelled &) {
                caught_cancel = true;
            }
            require(caught_cancel && fwd_cnt == 1 && pos[32u] == 10u && pos[33u] == 20u,
                    "F08 late cancellation on 2nd verify item stops before 2nd slot and rolls back 1st");

            // 2i-bis. Finding 08: Outer cancellation binding MUST be preserved and restored across
            //         run_verify_batch_mtp on BOTH normal completion AND mid-batch cancellation/error!
            {
                std::atomic<bool> outer_cancel{false};
                std::atomic<bool> inner_cancel{false};
                const std::atomic<bool> *cur_cancel = &outer_cancel;
                cb.get_cancel_flag = [&]() -> const std::atomic<bool> * { return cur_cancel; };
                cb.set_cancel_flag = [&](const std::atomic<bool> *f) { cur_cancel = f; };
                pos[32u] = 10u; pos[33u] = 20u; cur_slot = 5u;
                cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
                    pos[cur_slot] += c;
                    if (l) l->assign(static_cast<size_t>(c) * 16u, 0.0f);
                    if (a) a->assign(c, 1);
                };
                maya::exec::BatchMtpVerifyItem ok1{32u, {1u}, true, false, true, false, &inner_cancel};
                (void) maya::exec::run_verify_batch_mtp({ok1}, 16u, false, "test", cb);
                require(cur_cancel == &outer_cancel,
                        "F08 run_verify_batch_mtp restores outer cancellation binding on normal completion");

                // Finding 08 & 21: Trigger inner_cancel INSIDE forward_all AFTER the binding is installed
                // (not pre-set before entry!) and verify both outer-binding restoration AND RolledBack proof!
                bool saw_inner_installed = false;
                cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *, std::vector<int32_t> *) {
                    saw_inner_installed = (cur_cancel == &inner_cancel);
                    pos[cur_slot] += c;
                    inner_cancel.store(true, std::memory_order_relaxed);
                    throw q4::request_cancelled();
                };
                bool cancel_threw = false;
                bool saw_rolled_back = false;
                try {
                    (void) maya::exec::run_verify_batch_mtp({ok1}, 16u, false, "test", cb);
                } catch (const maya::exec::BatchCancelledException &bce) {
                    cancel_threw = true;
                    saw_rolled_back = (bce.outcome_for_slot(32u) == maya::exec::BatchCancelSlotOutcome::RolledBack);
                }
                require(cancel_threw && saw_inner_installed && saw_rolled_back &&
                            cur_cancel == &outer_cancel && pos[32u] == 11u,
                        "F08 mid-forward cancellation sees inner binding installed, restores outer binding, and certifies RolledBack");

                // Finding 08/21: Cancellation fired by callback 0 MUST stop IMMEDIATELY BEFORE callback 1 runs,
                // emitting BatchCancelledException with ALL active slots Untouched and ZERO forwards!
                {
                    std::atomic<bool> mid_preflight_cancel{false};
                    int pf_fwd_calls = 0;
                    int pf_cb_calls  = 0;
                    cb.preflight_slot = [&](uint32_t slot, uint32_t) {
                        ++pf_cb_calls;
                        if (slot == 32u) mid_preflight_cancel.store(true, std::memory_order_relaxed);
                    };
                    cb.forward_all = [&](const uint32_t *, uint32_t, bool, std::vector<float> *, std::vector<int32_t> *) {
                        ++pf_fwd_calls;
                    };
                    bool caught_pf_bce = false;
                    bool all_untouched = false;
                    try {
                        maya::exec::BatchMtpVerifyItem p1{32u, {1u}, true, false, true, false, &mid_preflight_cancel};
                        maya::exec::BatchMtpVerifyItem p2{33u, {1u}, true, false, true, false, nullptr};
                        (void) maya::exec::run_verify_batch_mtp({p1, p2}, 16u, false, "test", cb);
                    } catch (const maya::exec::BatchCancelledException &bce) {
                        caught_pf_bce = true;
                        all_untouched = (bce.outcome_for_slot(32u) == maya::exec::BatchCancelSlotOutcome::Untouched &&
                                         bce.outcome_for_slot(33u) == maya::exec::BatchCancelSlotOutcome::Untouched &&
                                         bce.final_selection_restored());
                    }
                    cb.preflight_slot = nullptr;
                    require(caught_pf_bce && all_untouched && pf_cb_calls == 1 && pf_fwd_calls == 0,
                            "F08 cancellation in preflight callback 0 stops before callback 1 with Untouched BCE and 0 forwards");
                }

                // Finding 08: In-progress select_slot/save_pre_image throwing cancellation MUST NOT be mislabelled Untouched!
                {
                    pos[32u] = 10u; pos[33u] = 20u; cur_slot = 5u;
                    auto saved_sel = cb.select_slot;
                    cb.select_slot = [&](uint32_t s) {
                        cur_slot = s;
                        if (s == 32u) throw q4::request_cancelled();
                    };
                    bool caught_sel_bce = false;
                    bool not_untouched  = false;
                    try {
                        maya::exec::BatchMtpVerifyItem s1{32u, {1u}, true, false, true, false, nullptr};
                        (void) maya::exec::run_verify_batch_mtp({s1}, 16u, false, "test", cb);
                    } catch (const maya::exec::BatchCancelledException &bce) {
                        caught_sel_bce = true;
                        not_untouched  = (bce.outcome_for_slot(32u) != maya::exec::BatchCancelSlotOutcome::Untouched);
                    }
                    cb.select_slot = saved_sel;
                    maya::exec::clear_local_unusable_owner_token(mock_owner_tok, -1);
                    require(caught_sel_bce && not_untouched,
                            "F08 in-progress select_slot cancellation is not falsely certified Untouched");
                }

                // Finding 40: Zero heap allocation inside noexcept rollback!
                // Arm g_forbid_new_on_thread INSIDE forward_all right after slot 32 advances and before
                // throwing prebuilt request_cancelled -> proves rollback_advanced performs ZERO operator new calls!
                {
                    pos[32u] = 10u; pos[33u] = 20u; pos[34u] = 30u; cur_slot = 5u;
                    cur_cancel = &outer_cancel;
                    inner_cancel.store(false, std::memory_order_relaxed);
                    const q4::request_cancelled prebuilt_cancel;
                    bool rb_saw_forbid = false;
                    cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
                        if (cur_slot == 32u) {
                            pos[32u] += c;
                            if (l) l->assign(static_cast<size_t>(c) * 16u, 0.0f);
                            if (a) a->assign(c, 1);
                            return;
                        }
                        g_forbidden_new_hits   = 0;
                        g_forbid_new_on_thread = true;
                        throw prebuilt_cancel;
                    };
                    cb.window_keep = [&](uint32_t kp) {
                        if (g_forbid_new_on_thread) rb_saw_forbid = true;
                        pos[cur_slot] = kp;
                    };
                    cb.select_slot_recovery = [&](uint32_t s) {
                        if (s == 5u) g_forbid_new_on_thread = false;  // after rollback_advanced() finishes
                        cur_slot = s;
                    };
                    bool zero_alloc_caught = false;
                    bool zero_alloc_rb     = false;
                    try {
                        maya::exec::BatchMtpVerifyItem z1{32u, {1u, 2u}, true, false, true, false, nullptr};
                        maya::exec::BatchMtpVerifyItem z2{33u, {1u, 2u}, true, false, true, false, &inner_cancel};
                        maya::exec::BatchMtpVerifyItem z3{34u, {1u, 2u}, true, false, true, false, nullptr};
                        (void) maya::exec::run_verify_batch_mtp({z1, z2, z3}, 16u, false, "test", cb);
                    } catch (const maya::exec::BatchCancelledException &bce) {
                        g_forbid_new_on_thread = false;
                        zero_alloc_caught = true;
                        zero_alloc_rb = (bce.outcome_for_slot(32u) == maya::exec::BatchCancelSlotOutcome::RolledBack &&
                                         bce.outcome_for_slot(33u) == maya::exec::BatchCancelSlotOutcome::RolledBack &&
                                         bce.outcome_for_slot(34u) == maya::exec::BatchCancelSlotOutcome::Untouched);
                    } catch (...) {
                        g_forbid_new_on_thread = false;
                        throw;
                    }
                    cb.select_slot_recovery = nullptr;
                    g_forbid_new_on_thread  = false;
                    require(zero_alloc_caught && zero_alloc_rb && rb_saw_forbid && g_forbidden_new_hits == 0 &&
                                cur_slot == 5u && cur_cancel == &outer_cancel && pos[32u] == 10u && pos[33u] == 20u && pos[34u] == 30u,
                            "F40 noexcept rollback updates preallocated report in place with ZERO heap allocations");

                    // Also force std::bad_alloc after first forward -> rollback runs with ZERO allocations & propagates bad_alloc!
                    pos[32u] = 10u; pos[33u] = 20u; cur_slot = 5u;
                    cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
                        if (cur_slot == 32u) {
                            pos[32u] += c;
                            if (l) l->assign(static_cast<size_t>(c) * 16u, 0.0f);
                            if (a) a->assign(c, 1);
                            return;
                        }
                        g_forbidden_new_hits   = 0;
                        g_forbid_new_on_thread = true;
                        throw std::bad_alloc();
                    };
                    bool caught_oom = false;
                    try {
                        maya::exec::BatchMtpVerifyItem z1{32u, {1u, 2u}, true, false, true, false, nullptr};
                        maya::exec::BatchMtpVerifyItem z2{33u, {1u, 2u}, true, false, true, false, nullptr};
                        (void) maya::exec::run_verify_batch_mtp({z1, z2}, 16u, false, "test", cb);
                    } catch (const std::bad_alloc &) {
                        g_forbid_new_on_thread = false;
                        caught_oom = true;
                    } catch (...) {
                        g_forbid_new_on_thread = false;
                        throw;
                    }
                    g_forbid_new_on_thread = false;
                    require(caught_oom && g_forbidden_new_hits == 0 &&
                                cur_slot == 5u && cur_cancel == &outer_cancel && pos[32u] == 10u,
                            "F40 forced bad_alloc after first forward rolls back with ZERO allocations and restores binding");
                }

                // Finding 09/40/45/46: Direct run_verify_batch_mtp requires an independently reliable owner record
                // BEFORE mutation (closing sole throwing invalidate_slot / quarantine_slot fallback hole!),
                // checks ALL THREE bindings (selection, ablation, cancellation setter), preserves BOTH
                // std::exception_ptr causes across BatchRecoveryException, executes unresolved rollback with
                // ZERO heap allocations, and fails closed without eviction when >64 distinct owners overflow!
                {
                    maya::exec::VerifyBatchCallbacks no_fb = cb;
                    no_fb.invalidate_slot = nullptr;
                    no_fb.quarantine_slot = nullptr;
                    no_fb.unusable_bitmap = nullptr;
                    no_fb.unusable_slots  = nullptr;
                    no_fb.owner_token     = 0u;
                    no_fb.owner_key       = nullptr;
                    bool missing_fb_refused = false;
                    try {
                        (void) maya::exec::run_verify_batch_mtp({{32u, {1u}, true, false, true, false, nullptr}},
                                                                16u, false, "test", no_fb);
                    } catch (const maya::exec::BatchGroupUnsupportedException &) {
                        missing_fb_refused = true;
                    }
                    require(missing_fb_refused,
                            "F09/F45 run_verify_batch_mtp refuses call lacking owner record with BatchGroupUnsupportedException");

                    // Finding 09: Sole invalidate_slot OR sole quarantine_slot (throwing fallback, NO owner record!)
                    // MUST be refused BEFORE entering forward_all!
                    {
                        int sole_fwds = 0;
                        maya::exec::VerifyBatchCallbacks sole_inv = no_fb;
                        sole_inv.invalidate_slot = [](uint32_t) { throw std::runtime_error("sole inv failed"); };
                        sole_inv.forward_all = [&](const uint32_t *, uint32_t, bool, std::vector<float> *, std::vector<int32_t> *) {
                            ++sole_fwds;
                        };
                        bool rej_sole_inv = false;
                        try {
                            (void) maya::exec::run_verify_batch_mtp({{32u, {1u}, true, false, true, false, nullptr}},
                                                                    16u, false, "test", sole_inv);
                        } catch (const maya::exec::BatchGroupUnsupportedException &) {
                            rej_sole_inv = true;
                        }
                        maya::exec::VerifyBatchCallbacks sole_quar = no_fb;
                        sole_quar.quarantine_slot = [](uint32_t) { throw std::runtime_error("sole quar failed"); };
                        sole_quar.forward_all = sole_inv.forward_all;
                        bool rej_sole_quar = false;
                        try {
                            (void) maya::exec::run_verify_batch_mtp({{32u, {1u}, true, false, true, false, nullptr}},
                                                                    16u, false, "test", sole_quar);
                        } catch (const maya::exec::BatchGroupUnsupportedException &) {
                            rej_sole_quar = true;
                        }
                        require(rej_sole_inv && rej_sole_quar && sole_fwds == 0,
                                "F09 sole invalidate_slot and sole quarantine_slot without owner record refused before mutation");
                    }

                    // Finding 09: Failed set_cancel_flag restore on BOTH normal completion AND recovery unwind!
                    {
                        pos[32u] = 10u; cur_slot = 5u; cur_cancel = &outer_cancel;
                        const uint64_t cf_tok = maya::exec::allocate_owner_lifetime_token();
                        auto cf_retire = maya::exec::make_scope_exit([&]() noexcept {
                            maya::exec::retire_local_unusable_owner_token(cf_tok);
                        });
                        maya::exec::VerifyBatchCallbacks cf_cb = cb;
                        cf_cb.owner_token = cf_tok;
                        cf_cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
                            pos[cur_slot] += c;
                            if (l) l->assign(static_cast<size_t>(c) * 16u, 0.0f);
                            if (a) a->assign(c, 1);
                        };
                        cf_cb.window_keep = [&](uint32_t kp) { pos[cur_slot] = kp; };
                        bool throw_cancel_restore = true;
                        cf_cb.set_cancel_flag = [&](const std::atomic<bool> *f) {
                            if (throw_cancel_restore && f == &outer_cancel) {
                                throw std::runtime_error("injected set_cancel_flag restore fault");
                            }
                            cur_cancel = f;
                        };
                        bool caught_cf_normal = false;
                        try {
                            (void) maya::exec::run_verify_batch_mtp({{32u, {1u}, true, false, true, false, &inner_cancel}},
                                                                    16u, false, "test", cf_cb);
                        } catch (const maya::exec::BatchRecoveryException &bre) {
                            caught_cf_normal = (!bre.final_selection_restored() &&
                                                bre.primary_cause() != nullptr && bre.recovery_cause() != nullptr);
                        }
                        require(caught_cf_normal && pos[32u] == 10u,
                                "F09 failed set_cancel_flag restore on normal exit rolls back and throws BatchRecoveryException with both causes");
                        maya::exec::clear_local_unusable_owner_token(cf_tok, -1);

                        // Recovery unwind with failing set_cancel_flag on cancellation sets final_selection_restored()==false!
                        cur_cancel = &outer_cancel;
                        cur_slot   = 5u;
                        cf_cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *, std::vector<int32_t> *) {
                            pos[cur_slot] += c;
                            throw q4::request_cancelled();
                        };
                        bool caught_cf_cancel = false;
                        try {
                            (void) maya::exec::run_verify_batch_mtp({{32u, {1u}, true, false, true, false, &inner_cancel}},
                                                                    16u, false, "test", cf_cb);
                        } catch (const maya::exec::BatchCancelledException &bce) {
                            caught_cf_cancel = (!bce.final_selection_restored() && bce.recovery_cause() != nullptr);
                        }
                        require(caught_cf_cancel && pos[32u] == 10u,
                                "F09 failed set_cancel_flag restore on cancel sets final_selection_restored=false and keeps recovery_cause");
                    }

                    // Finding 09 & 40: Unresolved rollback branch performs ZERO heap allocations ALL THE WAY
                    // THROUGH the caller's catch (including legacy unusable_slots set mirroring, error formatting,
                    // and throwing/catching BatchRecoveryException!) AND retains BOTH primary_cause() and recovery_cause()!
                    {
                        maya::exec::UnusableSlotBitmap bmp{};
                        const uint64_t unres_tok = maya::exec::allocate_owner_lifetime_token();
                        auto unres_retire = maya::exec::make_scope_exit([&]() noexcept {
                            maya::exec::retire_local_unusable_owner_token(unres_tok);
                        });
                        std::unordered_set<uint32_t> unusable_set;
                        const std::runtime_error prebuilt_primary("primary compute fault");
                        const std::runtime_error prebuilt_keep("keep failed");
                        const std::runtime_error prebuilt_inv("inv failed");
                        const std::runtime_error prebuilt_quar("quar failed");
                        bool saw_forbid_in_unres = false;
                        maya::exec::VerifyBatchCallbacks unres_cb = cb;
                        unres_cb.owner_token     = unres_tok;
                        unres_cb.unusable_bitmap = &bmp;
                        unres_cb.unusable_slots  = &unusable_set;
                        unres_cb.window_keep     = [&](uint32_t) {
                            if (g_forbid_new_on_thread) saw_forbid_in_unres = true;
                            throw prebuilt_keep;
                        };
                        unres_cb.invalidate_slot = [&](uint32_t) { throw prebuilt_inv; };
                        unres_cb.quarantine_slot = [&](uint32_t) { throw prebuilt_quar; };
                        unres_cb.select_slot_recovery = [&](uint32_t s) { cur_slot = s; };
                        unres_cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *, std::vector<int32_t> *) {
                            pos[cur_slot] += c;
                            g_forbidden_new_hits   = 0;
                            g_forbid_new_on_thread = true;
                            throw prebuilt_primary;
                        };
                        bool caught_bre = false;
                        bool bre_msg_ok = false;
                        bool bre_unres = false;
                        bool bre_has_primary = false;
                        bool bre_has_recovery = false;
                        int hits_inside_catch = -1;
                        try {
                            (void) maya::exec::run_verify_batch_mtp({{32u, {1u}, true, false, true, false, nullptr}},
                                                                    16u, false, "test", unres_cb);
                        } catch (const maya::exec::BatchRecoveryException &bre) {
                            // Keep g_forbid_new_on_thread armed ALL THE WAY into caller's catch!
                            hits_inside_catch = g_forbidden_new_hits;
                            caught_bre       = true;
                            const char *w    = bre.what();
                            bre_msg_ok       = (w != nullptr &&
                                                std::strstr(w, "primary compute fault") != nullptr &&
                                                std::strstr(w, "unresolved") != nullptr);
                            bre_unres        = bre.any_unresolved();
                            bre_has_primary  = (bre.primary_cause() != nullptr);
                            bre_has_recovery = (bre.recovery_cause() != nullptr);
                            g_forbid_new_on_thread = false;
                        } catch (...) {
                            g_forbid_new_on_thread = false;
                            throw;
                        }
                        g_forbid_new_on_thread = false;
                        require(caught_bre && bre_unres && bre_has_primary && bre_has_recovery &&
                                    saw_forbid_in_unres && hits_inside_catch == 0 && g_forbidden_new_hits == 0 &&
                                    bre_msg_ok && bmp.test(32u) &&
                                    maya::exec::is_local_unusable_owner_token(unres_tok, 32) &&
                                    unusable_set.count(32u) == 1u,
                                "F09/F40 unresolved rollback executes with ZERO heap allocations through caller catch (including set mirroring and formatting)");

                        // Finding 40: Pinned owner reservation survives a sibling's zero-position reset()
                        // mid-unwind under 64-owner table saturation + OOM!
                        {
                            std::vector<uint64_t> fill_toks;
                            fill_toks.reserve(63u);
                            for (int i = 0; i < 63; ++i) {
                                const uint64_t ft = maya::exec::allocate_owner_lifetime_token();
                                maya::exec::mark_local_unusable_owner_token(ft, 0);
                                fill_toks.push_back(ft);
                            }
                            const uint64_t pin_tok       = maya::exec::allocate_owner_lifetime_token();
                            const uint64_t competing_tok = maya::exec::allocate_owner_lifetime_token();
                            auto cleanup_pin = maya::exec::make_scope_exit([&]() noexcept {
                                g_forbid_new_on_thread = false;
                                maya::exec::retire_local_unusable_owner_token(competing_tok);
                                maya::exec::retire_local_unusable_owner_token(pin_tok);
                                for (uint64_t ft : fill_toks) maya::exec::retire_local_unusable_owner_token(ft);
                            });

                            pos[32u] = 10u; pos[33u] = 0u; cur_slot = 5u;
                            maya::exec::VerifyBatchCallbacks pin_cb = cb;
                            pin_cb.owner_token     = pin_tok;
                            pin_cb.unusable_bitmap = nullptr;
                            pin_cb.unusable_slots  = nullptr;
                            pin_cb.invalidate_slot = [&](uint32_t) { throw prebuilt_inv; };
                            pin_cb.quarantine_slot = [&](uint32_t) { throw prebuilt_quar; };
                            pin_cb.select_slot_recovery = [&](uint32_t s) { cur_slot = s; };
                            pin_cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
                                pos[cur_slot] += c;
                                if (cur_slot == 32u) {
                                    if (l) l->assign(static_cast<size_t>(c) * 16u, 0.0f);
                                    if (a) a->assign(c, 1);
                                    return;
                                }
                                // Slot 33 starts at pos=0 -> unwind rolls back slot 33 FIRST (calling clear at pos=0!),
                                // THEN a competing 65th owner attempts to claim any freed inline cell under active OOM
                                // before slot 32 fails rollback under strict zero-alloc + active OOM!
                                g_forbidden_new_hits   = 0;
                                g_forbid_new_on_thread = true;
                                g_fail_new_after       = 0;
                                throw prebuilt_primary;
                            };
                            bool competing_reserved_inline = true;
                            pin_cb.window_keep = [&](uint32_t kp) {
                                if (cur_slot == 33u && kp == 0u) {
                                    pos[33u] = 0u;
                                    maya::exec::clear_local_unusable_owner_token(pin_tok, 33);
                                    // Finding 21/40: Competing owner tries to steal any freed inline cell
                                    // under active OOM! Pause g_forbid_new_on_thread only for the competing
                                    // probe so g_forbidden_new_hits strictly measures pin_tok's own unwind.
                                    g_forbid_new_on_thread = false;
                                    competing_reserved_inline =
                                        maya::exec::ensure_local_unusable_owner_token_reserved(competing_tok);
                                    g_forbid_new_on_thread = true;
                                    return;
                                }
                                throw prebuilt_keep;
                            };
                            bool pin_caught_bre = false;
                            int pin_hits_in_catch = -1;
                            try {
                                maya::exec::BatchMtpVerifyItem p1{32u, {1u}, true, false, true, false, nullptr};
                                maya::exec::BatchMtpVerifyItem p2{33u, {1u}, true, false, true, false, nullptr};
                                (void) maya::exec::run_verify_batch_mtp({p1, p2}, 16u, false, "test", pin_cb);
                            } catch (const maya::exec::BatchRecoveryException &bre) {
                                pin_hits_in_catch = g_forbidden_new_hits;
                                pin_caught_bre = bre.any_unresolved();
                                g_fail_new_after       = -1;
                                g_forbid_new_on_thread = false;
                            } catch (...) {
                                g_fail_new_after       = -1;
                                g_forbid_new_on_thread = false;
                                throw;
                            }
                            g_fail_new_after       = -1;
                            g_forbid_new_on_thread = false;
                            require(pin_caught_bre && !competing_reserved_inline && pin_hits_in_catch == 0 &&
                                        maya::exec::is_local_unusable_owner_token(pin_tok, 32) &&
                                        !maya::exec::is_local_unusable_owner_token(competing_tok, 0),
                                    "F40/F21 pinned owner cell resists competing owner theft after sibling reset under 64-owner saturation + OOM");

                            // Finding 40: Between-slot cancellation inside run_verify_batch_mtp runs with
                            // ZERO heap allocations (uses prewarmed cancel_base instead of fresh request_cancelled)!
                            std::atomic<bool> mid_c{false};
                            pos[32u] = 10u; pos[33u] = 10u; cur_slot = 5u;
                            maya::exec::clear_local_unusable_owner_token(pin_tok, -1);
                            pin_cb.window_keep = [&](uint32_t kp) { pos[cur_slot] = kp; };
                            pin_cb.get_position = [&]() -> uint32_t {
                                const uint32_t p = pos[cur_slot];
                                if (cur_slot == 32u && p == 11u && mid_c.load(std::memory_order_relaxed) &&
                                    !g_forbid_new_on_thread) {
                                    g_forbidden_new_hits   = 0;
                                    g_forbid_new_on_thread = true;
                                }
                                return p;
                            };
                            pin_cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
                                pos[cur_slot] += c;
                                if (l) l->assign(static_cast<size_t>(c) * 16u, 0.0f);
                                if (a) a->assign(c, 1);
                                if (cur_slot == 32u) {
                                    mid_c.store(true, std::memory_order_relaxed);
                                }
                            };
                            bool mid_cancel_ok = false;
                            int mid_cancel_hits = -1;
                            try {
                                maya::exec::BatchMtpVerifyItem m1{32u, {1u}, true, false, true, false, nullptr};
                                maya::exec::BatchMtpVerifyItem m2{33u, {1u}, true, false, true, false, &mid_c};
                                (void) maya::exec::run_verify_batch_mtp({m1, m2}, 16u, false, "test", pin_cb);
                            } catch (const maya::exec::BatchCancelledException &bce) {
                                mid_cancel_hits = g_forbidden_new_hits;
                                mid_cancel_ok   = bce.final_selection_restored() &&
                                                  bce.outcome_for_slot(32u) == maya::exec::BatchCancelSlotOutcome::RolledBack &&
                                                  bce.outcome_for_slot(33u) == maya::exec::BatchCancelSlotOutcome::Untouched;
                                g_forbid_new_on_thread = false;
                            } catch (...) {
                                g_forbid_new_on_thread = false;
                                throw;
                            }
                            g_forbid_new_on_thread = false;
                            require(mid_cancel_ok && mid_cancel_hits == 0,
                                    "F40 between-slot cancellation uses prewarmed representation with 0 heap allocations");

                            // Finding 46: Set-only adapter retires address-keyed shadow marks cleanly so
                            // clearing the caller's std::unordered_set restores usability on the next dispatch!
                            std::unordered_set<uint32_t> set_only_unusable;
                            maya::exec::VerifyBatchCallbacks so_cb = cb;
                            so_cb.owner_token     = 0u;
                            so_cb.owner_key       = nullptr;
                            so_cb.unusable_bitmap = nullptr;
                            so_cb.unusable_slots  = &set_only_unusable;
                            so_cb.invalidate_slot = [&](uint32_t) { throw prebuilt_inv; };
                            so_cb.quarantine_slot = [&](uint32_t) { throw prebuilt_quar; };
                            so_cb.window_keep     = [&](uint32_t) { throw prebuilt_keep; };
                            so_cb.select_slot_recovery = [&](uint32_t s) { cur_slot = s; };
                            so_cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *, std::vector<int32_t> *) {
                                pos[cur_slot] += c;
                                throw prebuilt_primary;
                            };
                            bool so_failed = false;
                            try {
                                (void) maya::exec::run_verify_batch_mtp({{32u, {1u}, true, false, true, false, nullptr}},
                                                                        16u, false, "test", so_cb);
                            } catch (const maya::exec::BatchRecoveryException &) {
                                so_failed = true;
                            }
                            const bool so_marked_in_set = (set_only_unusable.count(32u) == 1u);
                            set_only_unusable.clear();
                            so_cb.window_keep = [&](uint32_t kp) { pos[cur_slot] = kp; };
                            so_cb.forward_all = [&](const uint32_t *, uint32_t c, bool, std::vector<float> *l, std::vector<int32_t> *a) {
                                pos[cur_slot] += c;
                                if (l) l->assign(static_cast<size_t>(c) * 16u, 0.25f);
                                if (a) a->assign(c, 2);
                            };
                            pos[32u] = 0u;
                            const auto so_res = maya::exec::run_verify_batch_mtp(
                                {{32u, {1u}, true, false, true, false, nullptr}}, 16u, false, "test", so_cb);
                            require(so_failed && so_marked_in_set && so_res.slots.size() == 1u &&
                                        so_res.slots[0].committed_pos == 1u,
                                    "F46 set-only adapter retires shadow marks cleanly so clearing set restores usability");
                        }

                        // Subsequent call on unusable slot 32 MUST be refused BEFORE entering forward_all!
                        int calls_while_unusable = 0;
                        unres_cb.select_slot_recovery = nullptr;
                        unres_cb.forward_all = [&](const uint32_t *, uint32_t, bool, std::vector<float> *, std::vector<int32_t> *) {
                            ++calls_while_unusable;
                        };
                        bool blocked_unusable = false;
                        try {
                            (void) maya::exec::run_verify_batch_mtp({{32u, {1u}, true, false, true, false, nullptr}},
                                                                    16u, false, "test", unres_cb);
                        } catch (const std::exception &) {
                            blocked_unusable = true;
                        }
                        require(blocked_unusable && calls_while_unusable == 0,
                                "F09 unusable slot remains refused before mutation until explicitly reset");
                    }

                    // Finding 09 & 40: LocalUnusableOwnerTable saturation beyond 64 distinct owner tokens under
                    // OOM (g_forbid_new_on_thread=true) NEVER evicts any live owner, performs 0 allocs across all
                    // 64 inline owners, and latches overflow_fail_closed on the 65th!
                    {
                        maya::exec::LocalUnusableOwnerTable local_tbl;
                        std::vector<uint64_t> sat_toks;
                        sat_toks.reserve(70u);
                        for (int i = 0; i < 70; ++i) sat_toks.push_back(maya::exec::allocate_owner_lifetime_token());
                        auto cleanup_sat = maya::exec::make_scope_exit([&]() noexcept {
                            g_forbid_new_on_thread = false;
                        });
                        g_forbidden_new_hits   = 0;
                        g_forbid_new_on_thread = true;
                        for (int i = 0; i < 64; ++i) {
                            local_tbl.mark(sat_toks[static_cast<size_t>(i)], nullptr, i);
                        }
                        const int hits_for_64_inline = g_forbidden_new_hits;
                        // 65th distinct unreserved owner under strict OOM -> dynamic growth throws bad_alloc,
                        // caught internally without evicting 0..63, latching fail-closed overflow!
                        local_tbl.mark(sat_toks[64], nullptr, 5);
                        const int hits_before_queries = g_forbidden_new_hits;
                        const bool ovf_latched   = local_tbl.overflow_fail_closed();
                        const bool ovf_blocked   = local_tbl.is_unusable(sat_toks[64], nullptr, 5);
                        const bool extra_blocked = local_tbl.is_unusable(sat_toks[65], nullptr, 9);
                        const int hits_after_queries = g_forbidden_new_hits;
                        g_forbid_new_on_thread = false;
                        require(hits_for_64_inline == 0 && hits_after_queries == hits_before_queries &&
                                    ovf_latched && ovf_blocked && extra_blocked,
                                "F09/F40 64 inline owners allocate 0 bytes and 65th under OOM latches fail-closed");
                        // Retiring the overflowed owner clears overflow state cleanly; verify ALL 64 live owners
                        // are STILL physically present (0 evictions!) while uninvolved sat_toks[65] is clear!
                        local_tbl.retire_owner(sat_toks[64], nullptr);
                        bool all_64_preserved = true;
                        for (int i = 0; i < 64; ++i) {
                            if (!local_tbl.is_unusable(sat_toks[static_cast<size_t>(i)], nullptr, i)) {
                                all_64_preserved = false;
                            }
                        }
                        require(all_64_preserved && !local_tbl.overflow_fail_closed() &&
                                    !local_tbl.is_unusable(sat_toks[65], nullptr, 9),
                                "F09/F40 retiring overflow owner proves all 64 live records survived with 0 evictions");
                    }

                    // Finding 46: Stable owner lifetime token reset, free/reallocate, and reused-address reconstruction!
                    {
                        struct MockOwner {
                            uint64_t token = maya::exec::allocate_owner_lifetime_token();
                            ~MockOwner() { maya::exec::retire_local_unusable_owner_token(token); }
                        };
                        alignas(MockOwner) unsigned char storage[sizeof(MockOwner)];
                        MockOwner *o1 = new (storage) MockOwner();
                        const uint64_t tok1 = o1->token;
                        maya::exec::mark_local_unusable_owner_token(tok1, 7);
                        require(maya::exec::is_local_unusable_owner_token(tok1, 7),
                                "F46 active owner token records unusable slot");
                        maya::exec::clear_local_unusable_owner_token(tok1, 7);
                        require(!maya::exec::is_local_unusable_owner_token(tok1, 7),
                                "F46 explicit reset clears unusable slot on owner token");
                        maya::exec::mark_local_unusable_owner_token(tok1, 7);
                        o1->~MockOwner();  // retires tok1
                        // Reconstruct new owner at the EXACT SAME memory address!
                        MockOwner *o2 = new (storage) MockOwner();
                        const uint64_t tok2 = o2->token;
                        const bool fresh_not_inherited =
                            (tok2 != tok1 && !maya::exec::is_local_unusable_owner_token(tok2, 7));
                        o2->~MockOwner();
                        require(fresh_not_inherited,
                                "F46 reused-address owner reconstruction gets fresh token and never inherits retired marks");
                    }
                }
                cb.get_cancel_flag = nullptr;
                cb.set_cancel_flag = nullptr;
            }
        }

        // 2j. Finding 27: BatchThreadPool waits for all worker lanes even when caller lane 0 throws,
        //     and propagates worker throws cleanly without terminating or hanging!
        {
            maya::exec::BatchThreadPool pool(4u);
            std::atomic<int> workers_done{0};
            bool caller_threw = false;
            try {
                pool.run(4u, [&](size_t lane) {
                    if (lane == 0u) {
                        throw std::runtime_error("caller lane 0 throw");
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    workers_done.fetch_add(1, std::memory_order_relaxed);
                });
            } catch (const std::runtime_error &) {
                caller_threw = true;
            }
            require(caller_threw && workers_done.load() == 3,
                    "F27 BatchThreadPool waits for all worker lanes when caller lane 0 throws");

            std::atomic<int> ok_lanes{0};
            bool worker_threw = false;
            try {
                pool.run(4u, [&](size_t lane) {
                    if (lane == 2u) throw std::runtime_error("worker lane 2 throw");
                    ok_lanes.fetch_add(1, std::memory_order_relaxed);
                });
            } catch (const std::runtime_error &) {
                worker_threw = true;
            }
            require(worker_threw && ok_lanes.load() == 3,
                    "F27 BatchThreadPool propagates worker lane throw cleanly");
        }
    }

    // 3. dispatch_plugin_step_batch & dispatch_plugin_append_batch preflight (Findings 05, 08, 09, 10).
    {
        std::vector<int32_t> owned = {0, 1, 2, 3, 4, 5, 6, 7, 8, 32};
        std::map<int32_t, int64_t> lens;
        for (int32_t s : owned) lens[s] = (s == 8 ? 16 : 0);
        q4::backend_info binfo{};
        binfo.n_vocab = 64u;
        binfo.n_ctx   = 16;
        binfo.verify_window = 8;
        binfo.embd_input = true;
        int decode_calls = 0;
        int verify_calls = 0;
        uint64_t inputs_counter = 0u;
        std::vector<int32_t> inv_seqs;
        bool fail_chunk2 = false;

        maya::exec::PluginBatchOps pops{};
        const uint64_t plugin_owner_tok = maya::exec::allocate_owner_lifetime_token();
        auto retire_plugin_tok = maya::exec::make_scope_exit([&]() noexcept {
            maya::exec::retire_local_unusable_owner_token(plugin_owner_tok);
        });
        pops.owner_token = plugin_owner_tok;
        pops.info = &binfo;
        pops.require_seq = [&](int32_t s) {
            if (std::find(owned.begin(), owned.end(), s) == owned.end()) {
                throw q4::error("unowned sequence");
            }
        };
        pops.get_seq_len = [&](int32_t s) -> int64_t { return lens[s]; };
        pops.add_seq_len = [&](int32_t s, int64_t d) { lens[s] += d; };
        pops.invalidate_seq = [&](int32_t s) { inv_seqs.push_back(s); };
        pops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &items) {
            ++decode_calls;
            if (fail_chunk2 && decode_calls == 2) {
                throw std::runtime_error("injected chunk-2 decode failure");
            }
            maya::exec::BatchDecodeResult r{};
            r.logits.assign(items.size(), std::vector<float>(binfo.n_vocab, 1.0f));
            return r;
        };
        pops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &, bool) {
            ++verify_calls;
            return maya::exec::BatchMtpVerifyResult{};
        };

        // 3a. Cross-chunk duplicate in 9-entry step_batch rejected BEFORE chunk 0 executes!
        std::vector<q4::step_input> step_dup(9);
        std::vector<std::vector<float>> step_logits(9);
        for (size_t i = 0; i < 8; ++i) {
            step_dup[i].seq = static_cast<int32_t>(i);
            step_dup[i].token = 1;
            step_dup[i].logits_out = &step_logits[i];
        }
        step_dup[8].seq = 0;  // duplicate of entry 0 across chunk boundary!
        step_dup[8].token = 2;
        step_dup[8].logits_out = &step_logits[8];
        bool threw = false;
        try {
            maya::exec::dispatch_plugin_step_batch(step_dup, pops, inputs_counter);
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw && decode_calls == 0 && inputs_counter == 0u,
                "D2 step_batch rejects cross-chunk duplicate before running chunk 0");

        // 3b. Finding 09: chunk-2 failure in 9-entry step_batch publishes ZERO logits/lengths/counters
        //     and invalidates all touched sequences!
        lens[8] = 0;  // make slot 8 valid
        step_dup[8].seq = 8;
        fail_chunk2 = true;
        threw = false;
        try {
            maya::exec::dispatch_plugin_step_batch(step_dup, pops, inputs_counter);
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw && decode_calls == 2 && inputs_counter == 0u && step_logits[0].empty() &&
                    lens[0] == 0 && inv_seqs.size() == 9u,
                "F09 chunk-2 throw in step_batch publishes no partial results and invalidates touched sequences");
        fail_chunk2 = false;
        inv_seqs.clear();
        lens[8] = 16;

        // 3c. Finding 10: step_batch rejects unsupported cvec when has_steer=true!
        pops.has_steer = true;
        std::vector<q4::step_input> step_cvec(1);
        step_cvec[0].seq = 0;
        step_cvec[0].token = 1;
        step_cvec[0].cvec = true;
        step_cvec[0].logits_out = &step_logits[0];
        threw = false;
        try {
            maya::exec::dispatch_plugin_step_batch(step_cvec, pops, inputs_counter);
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw, "F10 step_batch rejects unsupported cvec when steer table is active");
        pops.has_steer = false;

        // 3d. Finding 05: INT64_MAX overflow on non-empty sequence in append_batch MUST throw without UB!
        lens[0] = 4;
        std::vector<q4::append_entry> app_ovf(1);
        int32_t tok0 = 1;
        app_ovf[0].seq = 0;
        app_ovf[0].in.n = INT64_MAX;
        app_ovf[0].in.tokens = &tok0;
        app_ovf[0].opt.logits = q4::logits_mode::none;
        threw = false;
        try {
            (void) maya::exec::dispatch_plugin_append_batch(app_ovf, pops, inputs_counter);
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw && verify_calls == 0, "F05 append_batch rejects INT64_MAX length without signed overflow");
        lens[0] = 0;

        // 3e. Finding 08: valid 1st entry + invalid 2nd shape (neither tokens nor embd) MUST throw before serial fallback!
        std::vector<q4::append_entry> app_shape(2);
        app_shape[0].seq = 0; app_shape[0].in.n = 1; app_shape[0].in.tokens = &tok0;
        app_shape[0].opt.logits = q4::logits_mode::none;
        app_shape[1].seq = 1; app_shape[1].in.n = 2; app_shape[1].in.tokens = nullptr; app_shape[1].in.embd = nullptr;
        app_shape[1].opt.logits = q4::logits_mode::none;
        threw = false;
        try {
            (void) maya::exec::dispatch_plugin_append_batch(app_shape, pops, inputs_counter);
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw && verify_calls == 0,
                "F08 append_batch rejects invalid 2nd entry shape before mutating or falling back to serial");

        // 3f. Finding 08: cancelled 2nd entry rejected in preflight before mutating 1st entry!
        std::atomic<bool> cancel_flag{true};
        app_shape[1].in.n = 1;
        app_shape[1].in.tokens = &tok0;
        app_shape[1].opt.cancel = &cancel_flag;
        bool caught_cancel = false;
        try {
            (void) maya::exec::dispatch_plugin_append_batch(app_shape, pops, inputs_counter);
        } catch (const q4::request_cancelled &) {
            caught_cancel = true;
        }
        require(caught_cancel && verify_calls == 0,
                "F08 append_batch preflights cancellation on 2nd entry before mutating 1st");

        // 3g. append_batch with 9 entries (exceeds 8) and bad 9th entry context overflow
        //     must fail preflight BEFORE mutating entries 0..7 or returning false!
        decode_calls = 0;
        verify_calls = 0;
        std::vector<q4::append_entry> app_bad(9);
        std::vector<int32_t> tok_buf(9, 3);
        for (size_t i = 0; i < 9; ++i) {
            app_bad[i].seq = static_cast<int32_t>(i);
            app_bad[i].in.n = 1;
            app_bad[i].in.tokens = &tok_buf[i];
            app_bad[i].opt.logits = q4::logits_mode::none;
        }
        threw = false;
        try {
            (void) maya::exec::dispatch_plugin_append_batch(app_bad, pops, inputs_counter);
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw && decode_calls == 0 && verify_calls == 0 && inputs_counter == 0u,
                "D2 append_batch preflights context overflow on 9th entry before any mutation");

        // 3h. Finding 08: chunk cap < entry.in.n forces serial fallback (returns false without verify_batch!),
        //     and embedding + verify_window=true is refused before any mutation!
        {
            std::vector<int32_t> two_toks = {3, 4};
            std::vector<float> lc0, lc1;
            std::vector<q4::append_entry> app_chunk(2);
            for (int k = 0; k < 2; ++k) {
                app_chunk[k].seq = k;
                app_chunk[k].in.n = 2;
                app_chunk[k].in.tokens = two_toks.data();
                app_chunk[k].opt.chunk = 1;  // smaller than n=2!
                app_chunk[k].opt.logits = q4::logits_mode::last;
                app_chunk[k].opt.logits_out = (k == 0 ? &lc0 : &lc1);
            }
            const bool handled_chunk = maya::exec::dispatch_plugin_append_batch(app_chunk, pops, inputs_counter);
            require(!handled_chunk && verify_calls == 0,
                    "F08 append_batch with positive chunk < n forces serial fallback to preserve chunk cap");

            float dummy_emb[8] = {};
            int32_t emb_pos = 0;
            std::vector<q4::append_entry> app_emb_vw(1);
            app_emb_vw[0].seq = 0;
            app_emb_vw[0].in.n = 1;
            app_emb_vw[0].in.embd = dummy_emb;
            app_emb_vw[0].in.pos = &emb_pos;
            app_emb_vw[0].opt.verify_window = true;
            threw = false;
            try {
                (void) maya::exec::dispatch_plugin_append_batch(app_emb_vw, pops, inputs_counter);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw && verify_calls == 0,
                    "F08 append_batch refuses verify_window=true with embedding input before mutation");
        }

        // 3i. Finding 09: throwing add_seq_len on 2nd entry in step_batch AND append_batch leaves caller
        //     logits_out unmodified, inputs_counter unchanged, rolls back lengths, and invalidates both!
        {
            lens[0] = 0; lens[1] = 0; inv_seqs.clear(); inputs_counter = 0u;
            int add_calls = 0;
            pops.add_seq_len = [&](int32_t s, int64_t d) {
                if (d > 0 && ++add_calls == 2) throw std::runtime_error("injected add_seq_len failure");
                lens[s] += d;
            };
            std::vector<float> l0, l1;
            std::vector<q4::step_input> s2(2);
            s2[0].seq = 0; s2[0].token = 1; s2[0].logits_out = &l0;
            s2[1].seq = 1; s2[1].token = 2; s2[1].logits_out = &l1;
            threw = false;
            try {
                maya::exec::dispatch_plugin_step_batch(s2, pops, inputs_counter);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw && l0.empty() && l1.empty() && inputs_counter == 0u &&
                        lens[0] == 0 && lens[1] == 0 && inv_seqs.size() == 2u,
                    "F09 step_batch staged publication rolls back lengths and leaves logits untouched on add_seq_len throw");

            // Same for append_batch!
            add_calls = 0; inv_seqs.clear();
            pops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &items, bool) {
                maya::exec::BatchMtpVerifyResult vr{};
                vr.slots.resize(items.size());
                for (size_t i = 0; i < items.size(); ++i) {
                    vr.slots[i].slot = items[i].slot;
                    vr.slots[i].active = true;
                    vr.slots[i].committed_pos =
                        static_cast<uint32_t>(lens[static_cast<int32_t>(items[i].slot)] +
                                              static_cast<int64_t>(items[i].tokens.size()));
                    vr.slots[i].logits.assign(items[i].tokens.size() * binfo.n_vocab, 2.0f);
                }
                return vr;
            };
            std::vector<q4::append_entry> a2(2);
            a2[0].seq = 0; a2[0].in.n = 1; a2[0].in.tokens = &tok0; a2[0].opt.logits = q4::logits_mode::last; a2[0].opt.logits_out = &l0;
            a2[1].seq = 1; a2[1].in.n = 1; a2[1].in.tokens = &tok0; a2[1].opt.logits = q4::logits_mode::last; a2[1].opt.logits_out = &l1;
            threw = false;
            try {
                (void) maya::exec::dispatch_plugin_append_batch(a2, pops, inputs_counter);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw && l0.empty() && l1.empty() && inputs_counter == 0u &&
                        lens[0] == 0 && lens[1] == 0 && inv_seqs.size() == 2u,
                    "F09 append_batch staged publication rolls back lengths and leaves logits untouched on add_seq_len throw");

            // Finding 08: Full-shaped logits with SHORT physical committed_pos (pre_len, not pre_len + n)
            // MUST be rejected before publishing bookkeeping lengths or logits!
            {
                lens[0] = 3; lens[1] = 4; inv_seqs.clear(); inputs_counter = 0u;
                l0.clear(); l1.clear();
                pops.add_seq_len = [&](int32_t s, int64_t d) { lens[s] += d; };
                auto good_vb = pops.verify_batch;
                pops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &items, bool) {
                    maya::exec::BatchMtpVerifyResult vr{};
                    vr.slots.resize(items.size());
                    for (size_t i = 0; i < items.size(); ++i) {
                        vr.slots[i].slot = items[i].slot;
                        vr.slots[i].active = true;
                        // Full-shaped logits, but short physical position (missing accepted_advance)!
                        vr.slots[i].committed_pos = static_cast<uint32_t>(lens[static_cast<int32_t>(items[i].slot)]);
                        vr.slots[i].logits.assign(items[i].tokens.size() * binfo.n_vocab, 2.0f);
                    }
                    return vr;
                };
                bool short_pos_threw = false;
                try {
                    (void) maya::exec::dispatch_plugin_append_batch(a2, pops, inputs_counter);
                } catch (const std::exception &) {
                    short_pos_threw = true;
                }
                pops.verify_batch = good_vb;
                require(short_pos_threw && l0.empty() && l1.empty() && inputs_counter == 0u &&
                            lens[0] == 3 && lens[1] == 4 && inv_seqs.size() == 2u,
                        "F08 append_batch rejects full-shaped logits when committed_pos disagrees with pre_len + accepted_advance");
            }

            // Finding 45 & 50: Exact unequipped staged callback set (no invalidate/quarantine/unusable/owner_token/owner_key,
            // matching unowned module_backend.cpp:1769-1810) with TWO eligible entries declines grouped execution
            // cleanly for BOTH multi-GPU staged (gpus=2) AND single-GPU staged (calling unequipped run_verify_batch_mtp),
            // completing 2 serial appends cleanly with 0 throws and 0 unusable marks!
            {
                lens[0] = 0; lens[1] = 0; inputs_counter = 0u;
                int staged_vb_calls = 0;
                q4::backend_info staged_info = binfo;
                staged_info.gpus = 2;
                maya::exec::PluginBatchOps staged_ops{};
                staged_ops.info         = &staged_info;
                staged_ops.require_seq  = pops.require_seq;
                staged_ops.get_seq_len  = pops.get_seq_len;
                staged_ops.add_seq_len  = pops.add_seq_len;
                staged_ops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &, bool) {
                    ++staged_vb_calls;
                    return maya::exec::BatchMtpVerifyResult{};
                };
                const bool handled1 = maya::exec::dispatch_plugin_append_batch(a2, staged_ops, inputs_counter);
                const bool handled2 = maya::exec::dispatch_plugin_append_batch(a2, staged_ops, inputs_counter);
                require(!handled1 && !handled2 && staged_vb_calls == 0 && inputs_counter == 0u &&
                            lens[0] == 0 && lens[1] == 0 &&
                            !maya::exec::is_local_unusable_owner(&inputs_counter, 0),
                        "F45/F50 unequipped multi-GPU staged callback set declines grouped execution cleanly (returns false, 0 throws, 0 unusable marks) across repeated requests");

                // Single-GPU unequipped staged verifier calling run_verify_batch_mtp without owner record:
                // declines via BatchGroupUnsupportedException -> returns false -> executes 2 serial appends!
                int staged1_fwds = 0;
                q4::backend_info staged1_info = binfo;
                staged1_info.gpus = 1;
                maya::exec::PluginBatchOps staged1_ops = staged_ops;
                staged1_ops.info = &staged1_info;
                staged1_ops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &items, bool ar) {
                    maya::exec::VerifyBatchCallbacks scb{};
                    uint32_t s_cur = 0u;
                    bool s_abl = false;
                    scb.get_active_slot = [&]() { return s_cur; };
                    scb.get_ablate      = [&]() { return s_abl; };
                    scb.select_slot     = [&](uint32_t s) { s_cur = s; };
                    scb.set_ablate      = [&](bool b) { s_abl = b; };
                    scb.get_position    = [&]() { return static_cast<uint32_t>(lens[static_cast<int32_t>(s_cur)]); };
                    scb.forward_all     = [&](const uint32_t *, uint32_t, bool, std::vector<float> *, std::vector<int32_t> *) {
                        ++staged1_fwds;
                    };
                    scb.window_keep     = [&](uint32_t) {};
                    return maya::exec::run_verify_batch_mtp(items, static_cast<uint32_t>(binfo.n_vocab), ar,
                                                            "module_backend(stages)::verify_batch_mtp", scb);
                };
                const bool handled_s1 = maya::exec::dispatch_plugin_append_batch(a2, staged1_ops, inputs_counter);
                int serial_appends = 0;
                if (!handled_s1) {
                    for (const auto &ent : a2) {
                        lens[ent.seq] += ent.in.n;
                        ++serial_appends;
                    }
                }
                require(!handled_s1 && staged1_fwds == 0 && serial_appends == 2 && lens[0] == 1 && lens[1] == 1,
                        "F45/F50 unequipped staged run_verify_batch_mtp declines before mutation and completes 2 serial appends");
                lens[0] = 0; lens[1] = 0;
            }

            // Finding 09 & 46: Sole throwing invalidate_seq / quarantine_seq without persistent owner record
            // MUST be refused BEFORE mutation on BOTH dispatch_plugin_step_batch AND dispatch_plugin_append_batch,
            // and multi-chunk / multi-GPU unequipped step_batch MUST be refused before chunk 0!
            {
                lens[0] = 0; lens[1] = 0; inputs_counter = 0u;
                int sole_dec = 0, sole_ver = 0;
                maya::exec::PluginBatchOps sole_ops{};
                sole_ops.info         = &binfo;
                sole_ops.require_seq  = pops.require_seq;
                sole_ops.get_seq_len  = pops.get_seq_len;
                sole_ops.add_seq_len  = pops.add_seq_len;
                sole_ops.invalidate_seq = [](int32_t) { throw std::runtime_error("sole outer inv fail"); };
                sole_ops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &) {
                    ++sole_dec;
                    return maya::exec::BatchDecodeResult{};
                };
                sole_ops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &, bool) {
                    ++sole_ver;
                    return maya::exec::BatchMtpVerifyResult{};
                };
                bool step_sole_inv_rej1 = false, step_sole_inv_rej2 = false;
                try { maya::exec::dispatch_plugin_step_batch(s2, sole_ops, inputs_counter); }
                catch (const maya::exec::BatchGroupUnsupportedException &) { step_sole_inv_rej1 = true; }
                try { maya::exec::dispatch_plugin_step_batch(s2, sole_ops, inputs_counter); }
                catch (const maya::exec::BatchGroupUnsupportedException &) { step_sole_inv_rej2 = true; }
                const bool app_sole_inv_ok = maya::exec::dispatch_plugin_append_batch(a2, sole_ops, inputs_counter);

                sole_ops.invalidate_seq = nullptr;
                sole_ops.quarantine_seq = [](int32_t) { throw std::runtime_error("sole outer quar fail"); };
                bool step_sole_q_rej = false;
                try { maya::exec::dispatch_plugin_step_batch(s2, sole_ops, inputs_counter); }
                catch (const maya::exec::BatchGroupUnsupportedException &) { step_sole_q_rej = true; }
                const bool app_sole_q_ok = maya::exec::dispatch_plugin_append_batch(a2, sole_ops, inputs_counter);
                require(step_sole_inv_rej1 && step_sole_inv_rej2 && step_sole_q_rej &&
                            !app_sole_inv_ok && !app_sole_q_ok && sole_dec == 0 && sole_ver == 0,
                        "F09 sole invalidate_seq/quarantine_seq without persistent owner record refused before mutation on BOTH step and append");

                // Unequipped multi-GPU (gpus=2) and multi-chunk (>8) step_batch refused before chunk 0!
                q4::backend_info mgpu_info = binfo;
                mgpu_info.gpus = 2;
                maya::exec::PluginBatchOps unowned_step{};
                unowned_step.info         = &mgpu_info;
                unowned_step.require_seq  = pops.require_seq;
                unowned_step.get_seq_len  = pops.get_seq_len;
                unowned_step.add_seq_len  = pops.add_seq_len;
                unowned_step.decode_batch = sole_ops.decode_batch;
                bool mgpu_step_rej = false;
                try { maya::exec::dispatch_plugin_step_batch(s2, unowned_step, inputs_counter); }
                catch (const maya::exec::BatchGroupUnsupportedException &) { mgpu_step_rej = true; }

                lens[8] = 0;
                unowned_step.info = &binfo;  // gpus=0, 9 entries (> 8 chunk boundary)
                std::vector<q4::step_input> s9(9);
                std::vector<std::vector<float>> s9_lg(9);
                for (size_t i = 0; i < 9u; ++i) {
                    s9[i].seq = static_cast<int32_t>(i);
                    s9[i].token = 1;
                    s9[i].logits_out = &s9_lg[i];
                }
                bool mchunk_step_rej = false;
                try { maya::exec::dispatch_plugin_step_batch(s9, unowned_step, inputs_counter); }
                catch (const maya::exec::BatchGroupUnsupportedException &) { mchunk_step_rej = true; }
                lens[8] = 16;
                require(mgpu_step_rej && mchunk_step_rej && sole_dec == 0,
                        "F46 unequipped multi-GPU and multi-chunk step_batch refused before chunk 0 mutation");
            }

            // Finding 09 & 40: Nested BatchRecoveryException with final_selection_restored=false through
            // dispatch_plugin_step_batch AND outer Unresolved merge onto RolledBack in dispatch_plugin_append_batch,
            // BOTH running with ZERO heap allocations through the caller's catch!
            {
                lens[0] = 0; lens[1] = 0; inputs_counter = 0u;
                const uint64_t nest_tok = maya::exec::allocate_owner_lifetime_token();
                auto retire_nest = maya::exec::make_scope_exit([&]() noexcept {
                    g_forbid_new_on_thread = false;
                    maya::exec::retire_local_unusable_owner_token(nest_tok);
                });
                const std::exception_ptr p_cause = std::make_exception_ptr(std::runtime_error("inner primary err"));
                const std::exception_ptr r_cause = std::make_exception_ptr(std::runtime_error("inner recovery err"));
                const std::runtime_error outer_inv_err("outer inv fail on slot 0");

                maya::exec::PluginBatchOps nest_ops = pops;
                nest_ops.owner_token     = nest_tok;
                nest_ops.quarantine_seq  = nullptr;
                nest_ops.invalidate_seq  = [&](int32_t s) {
                    if (s == 0) throw outer_inv_err;
                };
                const auto &rb_nest = maya::exec::BatchRecoveryException::ensure_zero_alloc_base();
                nest_ops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &) -> maya::exec::BatchDecodeResult {
                    std::vector<maya::exec::BatchCancelSlotReport> inner_reps = {
                        {0u, 0u, maya::exec::BatchCancelSlotOutcome::RolledBack},
                        {1u, 0u, maya::exec::BatchCancelSlotOutcome::Unresolved},
                    };
                    g_forbidden_new_hits   = 0;
                    g_forbid_new_on_thread = true;
                    throw maya::exec::BatchRecoveryException(rb_nest, "inner step bre", std::move(inner_reps),
                                                             /*final_selection_ok=*/false, p_cause, r_cause);
                };
                bool step_nest_ok = false;
                int step_nest_hits = -1;
                try {
                    maya::exec::dispatch_plugin_step_batch(s2, nest_ops, inputs_counter);
                } catch (const maya::exec::BatchRecoveryException &bre) {
                    step_nest_hits = g_forbidden_new_hits;
                    const char *w = bre.what();
                    step_nest_ok = (!bre.final_selection_restored() &&
                                    bre.primary_cause() == p_cause &&
                                    bre.recovery_cause() == r_cause &&
                                    bre.outcome_for_slot(0u) == maya::exec::BatchCancelSlotOutcome::Unresolved &&
                                    bre.outcome_for_slot(1u) == maya::exec::BatchCancelSlotOutcome::Unresolved &&
                                    w != nullptr && std::strstr(w, "outer inv fail on slot 0") != nullptr);
                    g_forbid_new_on_thread = false;
                } catch (...) {
                    g_forbid_new_on_thread = false;
                    throw;
                }
                g_forbid_new_on_thread = false;
                require(step_nest_ok && step_nest_hits == 0 &&
                            maya::exec::is_local_unusable_owner_token(nest_tok, 0) &&
                            maya::exec::is_local_unusable_owner_token(nest_tok, 1),
                        "F09/F40 dispatch_plugin_step_batch preserves nested BatchRecoveryException causes, final_selection_restored=false, and merged outcomes with 0 allocs");

                maya::exec::clear_local_unusable_owner_token(nest_tok, -1);
                nest_ops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &, bool) -> maya::exec::BatchMtpVerifyResult {
                    std::vector<maya::exec::BatchCancelSlotReport> inner_reps = {
                        {0u, 0u, maya::exec::BatchCancelSlotOutcome::RolledBack},
                        {1u, 0u, maya::exec::BatchCancelSlotOutcome::Unresolved},
                    };
                    g_forbidden_new_hits   = 0;
                    g_forbid_new_on_thread = true;
                    throw maya::exec::BatchRecoveryException(rb_nest, "inner append bre", std::move(inner_reps),
                                                             /*final_selection_ok=*/true, p_cause, r_cause);
                };
                bool app_merge_ok = false;
                int app_merge_hits = -1;
                try {
                    (void) maya::exec::dispatch_plugin_append_batch(a2, nest_ops, inputs_counter);
                } catch (const maya::exec::BatchRecoveryException &bre) {
                    app_merge_hits = g_forbidden_new_hits;
                    const char *w = bre.what();
                    app_merge_ok = (bre.final_selection_restored() &&
                                    bre.primary_cause() == p_cause &&
                                    bre.recovery_cause() == r_cause &&
                                    bre.outcome_for_slot(0u) == maya::exec::BatchCancelSlotOutcome::Unresolved &&
                                    bre.outcome_for_slot(1u) == maya::exec::BatchCancelSlotOutcome::Unresolved &&
                                    w != nullptr && std::strstr(w, "outer inv fail on slot 0") != nullptr);
                    g_forbid_new_on_thread = false;
                } catch (...) {
                    g_forbid_new_on_thread = false;
                    throw;
                }
                g_forbid_new_on_thread = false;
                require(app_merge_ok && app_merge_hits == 0 &&
                            maya::exec::is_local_unusable_owner_token(nest_tok, 0) &&
                            maya::exec::is_local_unusable_owner_token(nest_tok, 1),
                        "F09/F40 dispatch_plugin_append_batch merges later outer Unresolved onto RolledBack slot with 0 allocs");

                // Finding 09 & 40:
                // (a) Structured BatchCancelledException preserved verbatim through dispatch_plugin_step_batch!
                // (b) Plain q4::request_cancelled escaping step_batch AND append_batch marks touched owners
                //     unusable so the next dispatch rejects them before mutation!
                // (c) Outer error conversion (step_batch & append_batch) executes with 0 heap allocations!
                // (d) Last-row append_batch performs ZERO post-verifier heap allocations!
                {
                    maya::exec::clear_local_unusable_owner_token(nest_tok, -1);
                    lens[0] = 0; lens[1] = 0; inputs_counter = 0u;
                    maya::exec::PluginBatchOps c_ops = pops;
                    c_ops.owner_token    = nest_tok;
                    c_ops.invalidate_seq = nullptr;
                    c_ops.quarantine_seq = nullptr;
                    c_ops.decode_batch   = [&](const std::vector<maya::exec::BatchDecodeItem> &) -> maya::exec::BatchDecodeResult {
                        std::vector<maya::exec::BatchCancelSlotReport> reps = {
                            {0u, 0u, maya::exec::BatchCancelSlotOutcome::RolledBack},
                            {1u, 0u, maya::exec::BatchCancelSlotOutcome::Untouched},
                        };
                        throw maya::exec::BatchCancelledException(std::move(reps), /*final_selection_ok=*/true);
                    };
                    bool step_bce_ok = false;
                    try { maya::exec::dispatch_plugin_step_batch(s2, c_ops, inputs_counter); }
                    catch (const maya::exec::BatchCancelledException &bce) {
                        step_bce_ok = bce.final_selection_restored() &&
                                      bce.outcome_for_slot(0u) == maya::exec::BatchCancelSlotOutcome::RolledBack &&
                                      bce.outcome_for_slot(1u) == maya::exec::BatchCancelSlotOutcome::Untouched;
                    }
                    require(step_bce_ok && !maya::exec::is_local_unusable_owner_token(nest_tok, 0),
                            "F09 dispatch_plugin_step_batch preserves structured BatchCancelledException verbatim");

                    const q4::request_cancelled prebuilt_rc;
                    int plain_dec_calls = 0, plain_ver_calls = 0;
                    c_ops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &) -> maya::exec::BatchDecodeResult {
                        ++plain_dec_calls;
                        throw prebuilt_rc;
                    };
                    bool step_rc_caught = false, step_rc_next_blocked = false;
                    try { maya::exec::dispatch_plugin_step_batch(s2, c_ops, inputs_counter); }
                    catch (const q4::request_cancelled &) { step_rc_caught = true; }
                    try { maya::exec::dispatch_plugin_step_batch(s2, c_ops, inputs_counter); }
                    catch (const q4::error &) { step_rc_next_blocked = true; }
                    require(step_rc_caught && step_rc_next_blocked && plain_dec_calls == 1 &&
                                maya::exec::is_local_unusable_owner_token(nest_tok, 0) &&
                                maya::exec::is_local_unusable_owner_token(nest_tok, 1),
                            "F09 plain request_cancelled in step_batch marks touched owners unusable before rethrowing");

                    maya::exec::clear_local_unusable_owner_token(nest_tok, -1);
                    c_ops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &, bool) -> maya::exec::BatchMtpVerifyResult {
                        ++plain_ver_calls;
                        throw prebuilt_rc;
                    };
                    bool app_rc_caught = false, app_rc_next_blocked = false;
                    try { (void) maya::exec::dispatch_plugin_append_batch(a2, c_ops, inputs_counter); }
                    catch (const q4::request_cancelled &) { app_rc_caught = true; }
                    try { (void) maya::exec::dispatch_plugin_append_batch(a2, c_ops, inputs_counter); }
                    catch (const q4::error &) { app_rc_next_blocked = true; }
                    require(app_rc_caught && app_rc_next_blocked && plain_ver_calls == 1 &&
                                maya::exec::is_local_unusable_owner_token(nest_tok, 0) &&
                                maya::exec::is_local_unusable_owner_token(nest_tok, 1),
                            "F09 plain request_cancelled in append_batch marks touched owners unusable before rethrowing");

                    // Finding 40: Outer error conversions (ordinary invalidate_seq succeeds -> FixedMessageError)
                    // perform ZERO heap allocations on BOTH step_batch and append_batch!
                    maya::exec::clear_local_unusable_owner_token(nest_tok, -1);
                    const std::runtime_error prebuilt_outer_err("prebuilt outer fail");
                    c_ops.invalidate_seq = [](int32_t) {};
                    c_ops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &) -> maya::exec::BatchDecodeResult {
                        g_forbidden_new_hits   = 0;
                        g_forbid_new_on_thread = true;
                        throw prebuilt_outer_err;
                    };
                    int step_conv_hits = -1, app_conv_hits = -1;
                    bool step_conv_ok = false, app_conv_ok = false;
                    try { maya::exec::dispatch_plugin_step_batch(s2, c_ops, inputs_counter); }
                    catch (const q4::error &e) {
                        step_conv_hits = g_forbidden_new_hits;
                        step_conv_ok   = (e.what() && std::strstr(e.what(), "prebuilt outer fail") != nullptr);
                        g_forbid_new_on_thread = false;
                    } catch (...) { g_forbid_new_on_thread = false; throw; }
                    c_ops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &, bool) -> maya::exec::BatchMtpVerifyResult {
                        g_forbidden_new_hits   = 0;
                        g_forbid_new_on_thread = true;
                        throw prebuilt_outer_err;
                    };
                    try { (void) maya::exec::dispatch_plugin_append_batch(a2, c_ops, inputs_counter); }
                    catch (const q4::error &e) {
                        app_conv_hits = g_forbidden_new_hits;
                        app_conv_ok   = (e.what() && std::strstr(e.what(), "prebuilt outer fail") != nullptr);
                        g_forbid_new_on_thread = false;
                    } catch (...) { g_forbid_new_on_thread = false; throw; }
                    require(step_conv_ok && app_conv_ok && step_conv_hits == 0 && app_conv_hits == 0,
                            "F40 outer error conversions on step_batch and append_batch perform 0 heap allocations");

                    // Finding 46: Last-row append_batch performs ZERO post-verifier heap allocations!
                    lens[0] = 0; lens[1] = 0; inputs_counter = 0u;
                    const int32_t lt0[2] = {1, 2};
                    const int32_t lt1[2] = {3, 4};
                    std::vector<float> lout0, lout1;
                    std::vector<q4::append_entry> a2_last(2);
                    a2_last[0].seq = 0; a2_last[0].in.n = 2; a2_last[0].in.tokens = lt0;
                    a2_last[0].opt.logits = q4::logits_mode::last; a2_last[0].opt.logits_out = &lout0;
                    a2_last[1].seq = 1; a2_last[1].in.n = 2; a2_last[1].in.tokens = lt1;
                    a2_last[1].opt.logits = q4::logits_mode::last; a2_last[1].opt.logits_out = &lout1;
                    maya::exec::BatchMtpVerifyResult prebuilt_vres{};
                    prebuilt_vres.slots.resize(2);
                    prebuilt_vres.slots[0].active = true; prebuilt_vres.slots[0].slot = 0u;
                    prebuilt_vres.slots[0].committed_pos = 2u;
                    prebuilt_vres.slots[0].logits.assign(2u * binfo.n_vocab, 0.5f);
                    prebuilt_vres.slots[0].logits[binfo.n_vocab] = 7.25f;
                    prebuilt_vres.slots[1].active = true; prebuilt_vres.slots[1].slot = 1u;
                    prebuilt_vres.slots[1].committed_pos = 2u;
                    prebuilt_vres.slots[1].logits.assign(2u * binfo.n_vocab, 0.25f);
                    prebuilt_vres.slots[1].logits[binfo.n_vocab] = 9.5f;
                    c_ops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &, bool) {
                        maya::exec::BatchMtpVerifyResult out = std::move(prebuilt_vres);
                        g_forbidden_new_hits   = 0;
                        g_forbid_new_on_thread = true;
                        return out;
                    };
                    bool last_handled = false;
                    int last_post_hits = -1;
                    try {
                        last_handled   = maya::exec::dispatch_plugin_append_batch(a2_last, c_ops, inputs_counter);
                        last_post_hits = g_forbidden_new_hits;
                        g_forbid_new_on_thread = false;
                    } catch (...) { g_forbid_new_on_thread = false; throw; }
                    require(last_handled && last_post_hits == 0 &&
                                lout0.size() == binfo.n_vocab && lout0[0] == 7.25f &&
                                lout1.size() == binfo.n_vocab && lout1[0] == 9.5f &&
                                lens[0] == 2 && lens[1] == 2,
                            "F46 last-row append_batch performs ZERO post-verifier heap allocations");
                }
            }

            // 3j. Finding 09: Mutating-then-throwing add_seq_len restores exact pre-call absolute lengths
            //     (BOTH with set_seq_len AND fallback get_seq_len delta), and throwing invalidate_seq
            //     triggers quarantine_seq and surfaces unresolved-owner diagnostic!
            for (int use_setter = 0; use_setter < 2; ++use_setter) {
                lens[0] = 5; lens[1] = 7; inv_seqs.clear(); inputs_counter = 0u;
                std::vector<int32_t> quarantined;
                pops.set_seq_len = use_setter ? std::function<void(int32_t, int64_t)>([&](int32_t s, int64_t v) { lens[s] = v; })
                                              : std::function<void(int32_t, int64_t)>();
                pops.quarantine_seq = [&](int32_t s) { quarantined.push_back(s); };
                int mut_calls = 0;
                pops.add_seq_len = [&](int32_t s, int64_t d) {
                    lens[s] += d;  // MUTATE BEFORE THROWING!
                    if (d > 0 && ++mut_calls == 2) throw std::runtime_error("mutated-before-throw add_seq_len");
                };
                threw = false;
                try {
                    maya::exec::dispatch_plugin_step_batch(s2, pops, inputs_counter);
                } catch (const std::exception &) {
                    threw = true;
                }
                require(threw && lens[0] == 5 && lens[1] == 7 && inputs_counter == 0u,
                        "F09 step_batch restores exact absolute lengths after mutating-then-throwing add_seq_len");

                mut_calls = 0; inv_seqs.clear();
                threw = false;
                try {
                    (void) maya::exec::dispatch_plugin_append_batch(a2, pops, inputs_counter);
                } catch (const std::exception &) {
                    threw = true;
                }
                require(threw && lens[0] == 5 && lens[1] == 7 && inputs_counter == 0u,
                        "F09 append_batch restores exact absolute lengths after mutating-then-throwing add_seq_len");

                // Throwing invalidate_seq during unwind -> MUST invoke quarantine_seq and surface error!
                mut_calls = 0; quarantined.clear();
                pops.invalidate_seq = [&](int32_t) { throw std::runtime_error("injected invalidate_seq failure"); };
                std::string inv_err;
                try {
                    maya::exec::dispatch_plugin_step_batch(s2, pops, inputs_counter);
                } catch (const std::exception &e) {
                    inv_err = e.what();
                }
                require(!inv_err.empty() && inv_err.find("invalidation") != std::string::npos &&
                            inv_err.find("quarantined") != std::string::npos && quarantined.size() == 2u,
                        "F09 failed invalidate_seq with working quarantine_seq invokes quarantine_seq and reports quarantined");
                pops.invalidate_seq = [&](int32_t s) { inv_seqs.push_back(s); };
            }
            // Finding 09 & 21: Null quarantine_seq, throwing quarantine_seq, and non-standard throw 42
            // MUST NEVER falsely claim "quarantined" and MUST surface explicit unresolved-owner state!
            {
                lens[0] = 5; lens[1] = 7; inputs_counter = 0u;
                pops.add_seq_len = [&](int32_t s, int64_t d) { lens[s] += d; };
                pops.set_seq_len = nullptr;
                pops.invalidate_seq = [&](int32_t) { throw std::runtime_error("inv fail"); };
                auto saved_decode = pops.decode_batch;
                auto saved_verify = pops.verify_batch;

                // (a) Null quarantine_seq on step_batch:
                pops.quarantine_seq = nullptr;
                pops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &) -> maya::exec::BatchDecodeResult {
                    throw std::runtime_error("decode fail");
                };
                std::string null_q_err;
                try {
                    maya::exec::dispatch_plugin_step_batch(s2, pops, inputs_counter);
                } catch (const std::exception &e) {
                    null_q_err = e.what();
                }
                require(null_q_err.find("unresolved") != std::string::npos &&
                            null_q_err.find("quarantined") == std::string::npos &&
                            !maya::exec::is_local_unusable_owner(&inputs_counter, 0),
                        "F09/F46 step_batch with null quarantine_seq reports unresolved, never claims quarantined, and never keys on &inputs_counter");
                maya::exec::clear_local_unusable_owner_token(plugin_owner_tok, -1);

                // (b) Throwing quarantine_seq on append_batch preserves BOTH exception_ptrs via BatchRecoveryException!
                pops.quarantine_seq = [&](int32_t) { throw std::runtime_error("quarantine threw"); };
                pops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &, bool) -> maya::exec::BatchMtpVerifyResult {
                    throw std::runtime_error("verify fail");
                };
                std::string throw_q_err;
                bool app_bre_causes = false;
                try {
                    (void) maya::exec::dispatch_plugin_append_batch(a2, pops, inputs_counter);
                } catch (const maya::exec::BatchRecoveryException &bre) {
                    throw_q_err = bre.what();
                    app_bre_causes = (bre.any_unresolved() && bre.primary_cause() != nullptr &&
                                      bre.recovery_cause() != nullptr);
                }
                require(app_bre_causes &&
                            throw_q_err.find("unresolved") != std::string::npos &&
                            throw_q_err.find("quarantined") == std::string::npos,
                        "F09 append_batch with throwing quarantine_seq throws BatchRecoveryException preserving both causes without claiming quarantined");
                maya::exec::clear_local_unusable_owner_token(plugin_owner_tok, -1);

                // (c) Non-standard exception (`throw 42`) with unavailable quarantine_seq MUST still preserve primary_cause!
                pops.quarantine_seq = nullptr;
                pops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &) -> maya::exec::BatchDecodeResult {
                    throw 42;
                };
                std::string nonstd_err;
                bool nonstd_rethrow_42 = false;
                try {
                    maya::exec::dispatch_plugin_step_batch(s2, pops, inputs_counter);
                } catch (const maya::exec::BatchRecoveryException &bre) {
                    nonstd_err = bre.what();
                    if (bre.primary_cause()) {
                        try { std::rethrow_exception(bre.primary_cause()); }
                        catch (int v) { nonstd_rethrow_42 = (v == 42); }
                        catch (...) {}
                    }
                }
                require(nonstd_rethrow_42 &&
                            nonstd_err.find("unresolved") != std::string::npos &&
                            nonstd_err.find("quarantined") == std::string::npos,
                        "F09 non-standard exception (throw 42) in step_batch surfaces BatchRecoveryException preserving original int cause");

                // Finding 09: Unresolved seqs in dispatch_plugin_* stay locally unusable until explicitly cleared!
                {
                    int blocked_decode = 0;
                    pops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &it) {
                        ++blocked_decode;
                        maya::exec::BatchDecodeResult r{};
                        r.logits.assign(it.size(), std::vector<float>(binfo.n_vocab, 1.0f));
                        return r;
                    };
                    bool blocked_after_unres = false;
                    try {
                        maya::exec::dispatch_plugin_step_batch(s2, pops, inputs_counter);
                    } catch (const std::exception &) {
                        blocked_after_unres = true;
                    }
                    require(blocked_after_unres && blocked_decode == 0,
                            "F09 dispatch_plugin_step_batch keeps unresolved sequences unusable until reset");
                    maya::exec::clear_local_unusable_owner_token(plugin_owner_tok, -1);
                }

                pops.decode_batch = saved_decode;
                pops.verify_batch = saved_verify;
                pops.invalidate_seq = [&](int32_t s) { inv_seqs.push_back(s); };
            }
            pops.set_seq_len = nullptr;
            pops.quarantine_seq = nullptr;
            pops.add_seq_len = [&](int32_t s, int64_t d) { lens[s] += d; };
        }
    }

    // 4. Live cpu_model: high physical slot IDs (32, 40, 64) + cold forward + disjoint verify_batch_mtp!
    {
        MiniModelFixture fx(gguf_path);

        maya::e2e::cpu_model m = fx.make_model();
        m.set_prefix_sharing(true, /*block_tokens=*/4u);
        const std::vector<uint32_t> prompt = {2, 4, 6, 8, 10, 12, 14, 16, 18};  // 2 full blocks (8) + 1 suffix

        // Prime 2 blocks on slot 0.
        m.select_slot(0u);
        const std::vector<float> lg_prime = m.forward(prompt.data(), static_cast<uint32_t>(prompt.size()), true);
        // Park slot 0 to seal blocks + checkpoint.
        m.select_slot(32u);
        const uint64_t reused_before = m.prefix_tokens_reused();
        const uint64_t fwd_before = m.forwarded_tokens();

        // Cold forward on slot 32 (allow_prefix_attach = false): MUST NOT attach shared prefix!
        const std::vector<float> lg_cold = m.forward(prompt.data(), static_cast<uint32_t>(prompt.size()), false);
        require(m.prefix_tokens_reused() == reused_before,
                "D2 cold cpu_model forward(allow_prefix_attach=false) attaches 0 shared prefix rows");
        require(m.forwarded_tokens() == fwd_before + prompt.size(),
                "D2 cold cpu_model forward actually forwards every prompt token");
        require(vec_bit_equal(lg_prime, lg_cold), "D2 cold forward matches primed logits bit-for-bit");

        // Warm forward on slot 40 (allow_prefix_attach = true): MUST attach shared prefix!
        m.select_slot(40u);
        const uint64_t fwd_before_warm = m.forwarded_tokens();
        const std::vector<float> lg_warm = m.forward(prompt.data(), static_cast<uint32_t>(prompt.size()), true);
        require(m.prefix_tokens_reused() == reused_before + 8u,
                "D2 warm cpu_model forward(allow_prefix_attach=true) reuses 8 shared prefix tokens");
        require(m.forwarded_tokens() == fwd_before_warm + 1u,
                "D2 warm cpu_model forward only runs the 1-token suffix");
        require(vec_bit_equal(lg_prime, lg_warm), "D2 warm forward matches primed logits bit-for-bit");

        // Disjoint prompt on slot 64!
        const std::vector<uint32_t> prompt_d = {31, 33, 35, 37, 39};
        maya::e2e::cpu_model ref_d = fx.make_model();
        (void) ref_d.forward(prompt_d.data(), static_cast<uint32_t>(prompt_d.size()));
        const uint32_t d_tok = 45u;
        const std::vector<float> ref_d_lg = ref_d.forward(&d_tok, 1u);

        m.select_slot(64u);
        (void) m.forward(prompt_d.data(), static_cast<uint32_t>(prompt_d.size()), true);

        // Live cpu_model::decode_batch across DISJOINT physical slots 32, 40, and 64 (>= 32)!
        const std::vector<maya::exec::BatchDecodeItem> bitems = {
            {32u, 21u, true, false, true},
            {40u, 21u, true, false, true},
            {64u, d_tok, true, false, true},
        };
        const auto bres = m.decode_batch(bitems);
        require(bres.uses_dense_mask && bres.active_count == 3u, "D2 cpu_model decode_batch supports slots 32/40/64");
        require(vec_bit_equal(bres.logits[0], bres.logits[1]),
                "D2 cpu_model decode_batch slots 32 and 40 agree bit-for-bit");
        require(vec_bit_equal(bres.logits[2], ref_d_lg),
                "F08/D2 cpu_model decode_batch disjoint slot 64 matches solo ref bit-for-bit");

        // Finding 50: Real production CPU make_module_backend 2-slot grouped append_batch
        // (through unowned module_backend.cpp:make_batch_ops()) executes grouped verification
        // and matches a clean serial reference bit-for-bit!
        {
            maya::exec::module_backend_options mopt{};
            mopt.model_path    = gguf_path;
            mopt.backend_name  = "cpu";
            mopt.n_seq_max     = 2;
            mopt.repeatable    = true;
            mopt.test_registry = &shared_test_fixture_registry();
            auto prod_be = maya::exec::make_module_backend(mopt);
            auto ref_be  = maya::exec::make_module_backend(mopt);
            require(prod_be->grouped_verify() && prod_be->info().gpus == 0,
                    "F50 production CPU module_backend advertises grouped_verify with gpus==0");
            const int32_t ps0 = prod_be->seq_new();
            const int32_t ps1 = prod_be->seq_new();
            const int32_t rs0 = ref_be->seq_new();
            const int32_t rs1 = ref_be->seq_new();
            const std::vector<int32_t> t_s0 = {2, 4};
            const std::vector<int32_t> t_s1 = {6, 8};
            std::vector<float> p_lg0, p_lg1, r_lg0, r_lg1;
            std::vector<q4::append_entry> bent(2);
            bent[0].seq = ps0; bent[0].in.n = 2; bent[0].in.tokens = t_s0.data();
            bent[0].opt.logits = q4::logits_mode::all; bent[0].opt.logits_out = &p_lg0;
            bent[0].opt.verify_window = true;
            bent[1].seq = ps1; bent[1].in.n = 2; bent[1].in.tokens = t_s1.data();
            bent[1].opt.logits = q4::logits_mode::all; bent[1].opt.logits_out = &p_lg1;
            bent[1].opt.verify_window = true;
            prod_be->append_batch(bent);

            q4::append_options rao0{}, rao1{};
            rao0.logits = q4::logits_mode::all; rao0.logits_out = &r_lg0; rao0.verify_window = true;
            rao1.logits = q4::logits_mode::all; rao1.logits_out = &r_lg1; rao1.verify_window = true;
            (void) ref_be->append(rs0, {2, t_s0.data(), nullptr, nullptr}, rao0);
            (void) ref_be->append(rs1, {2, t_s1.data(), nullptr, nullptr}, rao1);
            require(prod_be->seq_len(ps0) == 2 && prod_be->seq_len(ps1) == 2 &&
                        prod_be->counters().inputs == 4 &&
                        vec_bit_equal(p_lg0, r_lg0) && vec_bit_equal(p_lg1, r_lg1),
                    "F50 production CPU module_backend append_batch executes grouped verification bit-exact vs serial");
            prod_be->window_keep(ps0, 1);
            prod_be->window_keep(ps1, 0);
            require(prod_be->seq_len(ps0) == 1 && prod_be->seq_len(ps1) == 0,
                    "F50 production CPU module_backend window_keep works cleanly after grouped append_batch");

            // Finding 51 & 46: Real production CPU module_backend 9-slot step_batch (> 8 chunk boundary)
            // completes all 9 slots bit-exact vs serial through ops.owner_token!
            maya::exec::module_backend_options mopt9 = mopt;
            mopt9.n_seq_max = 9;
            auto prod_be9 = maya::exec::make_module_backend(mopt9);
            auto ref_be9  = maya::exec::make_module_backend(mopt9);
            std::vector<int32_t> p9_seqs(9), r9_seqs(9);
            std::vector<std::vector<float>> p9_lg(9), r9_lg(9);
            std::vector<q4::step_input> s9_in(9);
            for (int i = 0; i < 9; ++i) {
                p9_seqs[i] = prod_be9->seq_new();
                r9_seqs[i] = ref_be9->seq_new();
                s9_in[i].seq        = p9_seqs[i];
                s9_in[i].token      = 2 + i;
                s9_in[i].logits_out = &p9_lg[i];
                int32_t tok = 2 + i;
                q4::append_options rao{};
                rao.logits = q4::logits_mode::last; rao.logits_out = &r9_lg[i];
                (void) ref_be9->append(r9_seqs[i], {1, &tok, nullptr, nullptr}, rao);
            }
            prod_be9->step_batch(s9_in);
            bool all9_match = (prod_be9->counters().inputs == 9u);
            for (int i = 0; i < 9 && all9_match; ++i) {
                if (prod_be9->seq_len(p9_seqs[i]) != 1 || !vec_bit_equal(p9_lg[i], r9_lg[i])) all9_match = false;
            }
            require(all9_match,
                    "F51/F46 production CPU module_backend 9-slot step_batch executes cleanly bit-exact vs serial");
        }

        // Finding 08: direct 9-row recorded CPU forward_all exceeds kMaxWinSnap (8) and MUST throw before mutation!
        {
            const uint32_t nine_toks[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
            m.select_slot(64u);
            const uint32_t pos_before = m.position();
            bool threw_9 = false;
            try {
                std::vector<float> dummy_lg;
                m.forward_all(nine_toks, 9u, /*record_window=*/true, &dummy_lg, nullptr);
            } catch (const std::exception &) {
                threw_9 = true;
            }
            require(threw_9 && m.position() == pos_before,
                    "F08 direct CPU forward_all(record_window=true) rejects >8 rows before mutating slot");
        }

        // Finding 24: Slot domain bounds (1023 accepted, 1024 and UINT32_MAX rejected leaving old owner usable)!
        {
            maya::e2e::cpu_model sm = fx.make_model();
            sm.select_slot(0u);
            (void) sm.forward(prompt_d.data(), static_cast<uint32_t>(prompt_d.size()));
            sm.select_slot(1023u);
            require(sm.active_slot() == 1023u, "F24 highest legal slot 1023 accepted");
            sm.select_slot(0u);
            bool threw_1024 = false;
            try { sm.select_slot(1024u); } catch (const std::out_of_range &) { threw_1024 = true; }
            bool threw_max = false;
            try { sm.select_slot(UINT32_MAX); } catch (const std::out_of_range &) { threw_max = true; }
            require(threw_1024 && threw_max && sm.active_slot() == 0u,
                    "F24 slots 1024 and UINT32_MAX rejected without wrap or corrupting active owner");
            const std::vector<float> after_oob = sm.forward(&d_tok, 1u);
            require(vec_bit_equal(after_oob, ref_d_lg),
                    "F24 active owner remains intact and bit-exact after rejected UINT32_MAX slot selection");
        }

        // Finding 09: Single-active-item cpu_model::decode_batch rollback AND real same-position dirty
        // cache recovery (layers 0..2 append row 4, layer 3 produces NaN while position stays 4!) on
        // BOTH vector-backed (nemochonk) AND ring-backed (qwen38 GQA+SWA) cpu_model!
        {
            q4::steer_table nan_l3{};
            nan_l3.kind = q4::steer_kind::ablation;
            nan_l3.n_embd = static_cast<int32_t>(kE);
            nan_l3.scale = {0.0f, 0.0f, 0.0f, std::numeric_limits<float>::quiet_NaN()};
            nan_l3.dir.assign(4u * kE, 0.25f);

            const std::vector<uint32_t> p4 = {5u, 7u, 9u, 11u};
            const uint32_t probe_dirty = 19u;

            // Vector-backed same-position dirty recovery on single-active-item decode_batch (slot 1 while main is slot 0).
            {
                maya::e2e::cpu_model ref_clean = fx.make_model();
                (void) ref_clean.forward(p4.data(), 4u);
                const std::vector<float> ref_lg = ref_clean.forward(&probe_dirty, 1u);

                maya::e2e::cpu_model dm = fx.make_model();
                dm.set_steer(nan_l3);
                dm.select_slot(0u);
                (void) dm.forward(p4.data(), 2u);
                dm.select_slot(1u);
                dm.set_ablate_active(false);
                (void) dm.forward(p4.data(), 4u);
                dm.select_slot(0u);  // main is slot 0; single active item targets slot 1!
                bool dirty_threw = false;
                try {
                    (void) dm.decode_batch({{1u, probe_dirty, /*active=*/true, /*ablate=*/true, /*want_logits=*/true}});
                } catch (const std::exception &) {
                    dirty_threw = true;
                }
                require(dirty_threw && dm.active_slot() == 0u,
                        "F09 single-active-item decode_batch throws on layer-3 NaN and restores main active_slot");
                dm.select_slot(1u);
                dm.set_ablate_active(false);
                require(dm.position() == 4u,
                        "F09 same-position dirty cache rollback keeps slot 1 at pos=4");
                const std::vector<float> recovered_lg = dm.forward(&probe_dirty, 1u);
                require(vec_bit_equal(ref_lg, recovered_lg),
                        "F09 vector-backed same-position dirty cache trimmed cleanly (bit-exact next forward)");

                // Finding 09 & 21: Real single-item CPU decode_batch FINAL reselection failure!
                // Slot 1 actually advances from pos=4 -> pos=5, THEN restoring prev_slot=0 throws!
                // Single-item decode_batch MUST catch that final reselection failure and roll slot 1 back to pos=4!
                maya::e2e::cpu_model fm = fx.make_model();
                fm.select_slot(0u);
                (void) fm.forward(p4.data(), 2u);
                fm.select_slot(1u);
                (void) fm.forward(p4.data(), 4u);
                fm.select_slot(0u);
                bool arm_final_sel_fail = false;
                bool fired_final_sel_fail = false;
                fm.set_slot_reload_hook([&](uint32_t target_slot, bool recovery_mode) {
                    if (!recovery_mode && target_slot == 1u) {
                        arm_final_sel_fail = true;  // item 1 entered
                    } else if (!recovery_mode && target_slot == 0u && arm_final_sel_fail && !fired_final_sel_fail) {
                        fired_final_sel_fail = true;
                        throw std::runtime_error("injected final prev_slot reselection failure");
                    }
                });
                bool final_sel_threw = false;
                try {
                    (void) fm.decode_batch({{1u, probe_dirty, /*active=*/true, /*ablate=*/false, /*want_logits=*/true}});
                } catch (const std::exception &) {
                    final_sel_threw = true;
                }
                fm.set_slot_reload_hook(nullptr);
                require(final_sel_threw && fired_final_sel_fail && fm.active_slot() == 0u,
                        "F09 real single-item CPU decode_batch final reselection failure triggers rollback and restores slot 0");
                fm.select_slot(1u);
                require(fm.position() == 4u && vec_bit_equal(ref_lg, fm.forward(&probe_dirty, 1u)),
                        "F09 real single-item CPU decode_batch rolled slot 1 back from pos=5 to pos=4 (bit-exact next forward)");

                // Finding 09 & 21: Real CPU copy_slot first reselection failure (recovers cleanly)
                // AND second recovery failure (quarantines active + prev and preserves BOTH causes)!
                {
                    maya::e2e::cpu_model cm = fx.make_model();
                    cm.select_slot(0u);
                    (void) cm.forward(p4.data(), 4u);
                    cm.select_slot(2u);
                    (void) cm.forward(p4.data(), 2u);
                    // Case 1: Fail ordinary final select_slot(2) in copy_slot(0, 1) -> recovery mode restores slot 2!
                    bool armed_copy = false, fired_copy_1 = false;
                    cm.set_slot_reload_hook([&](uint32_t target, bool recovery_mode) {
                        if (!recovery_mode && target == 1u) {
                            armed_copy = true;
                        } else if (!recovery_mode && target == 2u && armed_copy && !fired_copy_1) {
                            fired_copy_1 = true;
                            throw std::runtime_error("copy_slot ordinary final reselect fail");
                        }
                    });
                    bool copy1_threw = false;
                    try { cm.copy_slot(0u, 1u); } catch (const std::exception &) { copy1_threw = true; }
                    cm.set_slot_reload_hook(nullptr);
                    require(copy1_threw && fired_copy_1 && cm.active_slot() == 2u && cm.position() == 2u,
                            "F09/F21 CPU copy_slot recovers active slot to prev on ordinary final reselect failure");

                    // Case 2: Fail BOTH ordinary final select_slot(2) AND recovery select_slot_for_recovery(2)!
                    armed_copy = false;
                    bool fired_ord = false, fired_rec = false;
                    cm.set_slot_reload_hook([&](uint32_t target, bool recovery_mode) {
                        if (!recovery_mode && target == 1u) {
                            armed_copy = true;
                        } else if (armed_copy && target == 2u) {
                            if (!recovery_mode) {
                                fired_ord = true;
                                throw std::runtime_error("primary copy_slot reselect fault");
                            }
                            fired_rec = true;
                            throw std::runtime_error("second recovery reselect fault");
                        }
                    });
                    std::string copy2_err;
                    try { cm.copy_slot(0u, 1u); } catch (const std::exception &e) { copy2_err = e.what(); }
                    cm.set_slot_reload_hook(nullptr);
                    bool quarantined_blocked = false;
                    try { (void) cm.forward(&probe_dirty, 1u); } catch (const std::exception &) { quarantined_blocked = true; }
                    require(fired_ord && fired_rec && quarantined_blocked &&
                                copy2_err.find("primary copy_slot reselect fault") != std::string::npos &&
                                copy2_err.find("second recovery reselect fault") != std::string::npos,
                            "F09/F21 CPU copy_slot second recovery failure quarantines owner and preserves BOTH causes");
                }
            }

            // Ring-backed same-position dirty recovery on single-active-item decode_batch!
            {
                ScopedTempDir dirty_tmp("maya_p5b_dirty_ring");
                const std::string ring_path = dirty_tmp.file("mini_q38_dirty.gguf");
                const maya::recipe::layer_recipe q38_d[4] = {
                    {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                     static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
                    {maya::recipe::mixer_gqa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                     static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_ple)},
                    {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                     static_cast<uint8_t>(maya::recipe::flag_moe)},
                    {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                     static_cast<uint8_t>(maya::recipe::flag_moe)},
                };
                write_mini_ring_gguf(ring_path, "qwen38", "qwen38", q38_d,
                                     maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel, 0u);
                MiniModelFixture fx_dr(ring_path);

                maya::e2e::cpu_model rref = fx_dr.make_model();
                rref.enable_kv_ring(16u, false, 0u, MAYA_KV_F32);
                (void) rref.forward(p4.data(), 4u);
                const std::vector<float> rref_lg = rref.forward(&probe_dirty, 1u);

                maya::e2e::cpu_model rdm = fx_dr.make_model();
                rdm.enable_kv_ring(16u, false, 0u, MAYA_KV_F32);
                rdm.set_steer(nan_l3);
                rdm.select_slot(0u);
                rdm.set_ablate_active(false);
                (void) rdm.forward(p4.data(), 4u);
                bool rdirty_threw = false;
                try {
                    (void) rdm.decode_batch({{0u, probe_dirty, /*active=*/true, /*ablate=*/true, /*want_logits=*/true}});
                } catch (const std::exception &) {
                    rdirty_threw = true;
                }
                require(rdirty_threw && rdm.position() == 4u,
                        "F09 ring-backed single-active-item decode_batch throws on layer-3 NaN at pos=4");
                rdm.set_ablate_active(false);
                const std::vector<float> rrec_lg = rdm.forward(&probe_dirty, 1u);
                require(vec_bit_equal(rref_lg, rrec_lg),
                        "F09 ring-backed same-position dirty kv_store rows rewound cleanly (bit-exact next forward)");
            }
        }

        // Finding 09 (P1): Outer recovery reconciliation across BOTH BatchRecoveryException AND
        // BatchCancelledException on BOTH dispatch_plugin_step_batch and dispatch_plugin_append_batch!
        // Every touched owner is reconciled against one complete report AND saved_len:
        // Invalidated, absent, contradictory, and position-mismatched outcomes MUST block the next
        // direct plugin operation until cleanup clears the mark, while genuine RolledBack(pos==saved)
        // or Untouched siblings remain usable and original causes + final_selection_restored survive.
        {
            const uint64_t tok_f09 = maya::exec::allocate_owner_lifetime_token();
            auto retire_f09 = maya::exec::make_scope_exit([&]() noexcept {
                maya::exec::retire_local_unusable_owner_token(tok_f09);
            });
            q4::backend_info bi_f09{};
            bi_f09.n_ctx         = 64;
            bi_f09.n_vocab       = 64;
            bi_f09.n_seq_max     = 4;
            bi_f09.verify_window = 4;
            int64_t f09_lens[4]  = {7, 5, 3, 2};
            uint64_t f09_inputs  = 0u;
            const auto &cbase    = maya::exec::BatchCancelledException::ensure_zero_alloc_base();
            const auto &rbase    = maya::exec::BatchRecoveryException::ensure_zero_alloc_base();

            auto make_f09_ops = [&]() {
                maya::exec::PluginBatchOps ops{};
                ops.info        = &bi_f09;
                ops.owner_token = tok_f09;
                ops.require_seq = [&](int32_t s) {
                    if (s < 0 || s >= 4) throw q4::error("bad seq");
                    if (maya::exec::is_local_unusable_owner_token(tok_f09, s)) {
                        throw q4::error("sequence is unusable until cleanup");
                    }
                };
                ops.get_seq_len = [&](int32_t s) { return f09_lens[s]; };
                ops.add_seq_len = [&](int32_t s, int64_t d) { f09_lens[s] += d; };
                return ops;
            };
            auto direct_op_blocked = [&](int32_t s) -> bool {
                auto ops = make_f09_ops();
                ops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &it) {
                    maya::exec::BatchDecodeResult r{};
                    r.logits.assign(it.size(), std::vector<float>(64u, 0.25f));
                    return r;
                };
                std::vector<float> lg;
                q4::step_input si{s, 1, &lg, false, false};
                try {
                    maya::exec::dispatch_plugin_step_batch({si}, ops, f09_inputs);
                    return false;
                } catch (const q4::error &) {
                    return true;
                }
            };
            auto clear_all_f09 = [&]() {
                f09_lens[0] = 7; f09_lens[1] = 5; f09_lens[2] = 3; f09_lens[3] = 2;
                for (int32_t s = 0; s < 4; ++s) {
                    maya::exec::clear_local_unusable_owner_token(tok_f09, s);
                }
            };

            const int32_t t_a[2] = {1, 2};
            const int32_t t_b[2] = {3, 4};
            auto run_append_case = [&](std::function<void()> thrower) {
                auto ops = make_f09_ops();
                ops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &, bool)
                    -> maya::exec::BatchMtpVerifyResult {
                    thrower();
                    return {};
                };
                std::vector<float> lg0, lg1;
                std::vector<q4::append_entry> ents(2);
                ents[0].seq = 0; ents[0].in = {2, t_a, nullptr, nullptr};
                ents[0].opt.logits = q4::logits_mode::all; ents[0].opt.logits_out = &lg0;
                ents[0].opt.verify_window = true;
                ents[1].seq = 1; ents[1].in = {2, t_b, nullptr, nullptr};
                ents[1].opt.logits = q4::logits_mode::all; ents[1].opt.logits_out = &lg1;
                ents[1].opt.verify_window = true;
                (void) maya::exec::dispatch_plugin_append_batch(ents, ops, f09_inputs);
            };
            auto run_step_case = [&](std::function<void()> thrower) {
                auto ops = make_f09_ops();
                ops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &)
                    -> maya::exec::BatchDecodeResult {
                    thrower();
                    return {};
                };
                std::vector<float> lg0, lg1;
                std::vector<q4::step_input> sin(2);
                sin[0] = {0, 1, &lg0, false, false};
                sin[1] = {1, 2, &lg1, false, false};
                maya::exec::dispatch_plugin_step_batch(sin, ops, f09_inputs);
            };

            // (a) Invalidated slot 0 + valid RolledBack(pos==saved 5) slot 1 on BatchCancelledException (append & step):
            clear_all_f09();
            bool app_inv_bce = false, stp_inv_bce = false;
            try {
                run_append_case([&]() {
                    throw maya::exec::BatchCancelledException(
                        cbase,
                        {{0u, 7u, maya::exec::BatchCancelSlotOutcome::Invalidated},
                         {1u, 5u, maya::exec::BatchCancelSlotOutcome::RolledBack}},
                        true);
                });
            } catch (const maya::exec::BatchCancelledException &e) {
                app_inv_bce = e.final_selection_restored();
            }
            const bool a_blk0 = direct_op_blocked(0);
            const bool a_ok1  = !direct_op_blocked(1);
            clear_all_f09();
            try {
                run_step_case([&]() {
                    throw maya::exec::BatchCancelledException(
                        cbase,
                        {{0u, 7u, maya::exec::BatchCancelSlotOutcome::Invalidated},
                         {1u, 5u, maya::exec::BatchCancelSlotOutcome::Untouched}},
                        true);
                });
            } catch (const maya::exec::BatchCancelledException &e) {
                stp_inv_bce = e.final_selection_restored();
            }
            const bool s_blk0 = direct_op_blocked(0);
            const bool s_ok1  = !direct_op_blocked(1);
            require(app_inv_bce && a_blk0 && a_ok1 && stp_inv_bce && s_blk0 && s_ok1,
                    "F09 Invalidated owner blocked on next direct plugin op for BOTH append_batch and step_batch cancel while proved sibling stays usable");

            // (b) Position-mismatched RolledBack (pos_before=6 != saved_len=7) on BatchCancelledException (append & step):
            clear_all_f09();
            try {
                run_append_case([&]() {
                    throw maya::exec::BatchCancelledException(
                        cbase,
                        {{0u, 6u, maya::exec::BatchCancelSlotOutcome::RolledBack},
                         {1u, 5u, maya::exec::BatchCancelSlotOutcome::RolledBack}},
                        true);
                });
            } catch (const maya::exec::BatchCancelledException &) {}
            const bool pm_app_blk0 = direct_op_blocked(0);
            const bool pm_app_ok1  = !direct_op_blocked(1);
            clear_all_f09();
            try {
                run_step_case([&]() {
                    throw maya::exec::BatchCancelledException(
                        cbase,
                        {{0u, 6u, maya::exec::BatchCancelSlotOutcome::RolledBack},
                         {1u, 5u, maya::exec::BatchCancelSlotOutcome::RolledBack}},
                        true);
                });
            } catch (const maya::exec::BatchCancelledException &) {}
            const bool pm_stp_blk0 = direct_op_blocked(0);
            const bool pm_stp_ok1  = !direct_op_blocked(1);
            require(pm_app_blk0 && pm_app_ok1 && pm_stp_blk0 && pm_stp_ok1,
                    "F09 position-mismatched RolledBack (6 != 7) blocked on next direct plugin op in BOTH append and step cancel handlers");

            // (c) Absent owner (touched {0,1}, report only lists slot 0) + Contradictory duplicate report
            //     on BOTH BatchRecoveryException AND BatchCancelledException, preserving original causes + final_selection_restored!
            clear_all_f09();
            bool bre_causes_ok = false;
            try {
                run_append_case([&]() {
                    auto p_ep = std::make_exception_ptr(std::runtime_error("orig-primary-cause"));
                    auto r_ep = std::make_exception_ptr(std::runtime_error("orig-recovery-cause"));
                    std::vector<maya::exec::BatchCancelSlotReport> reps = {
                        {0u, 7u, maya::exec::BatchCancelSlotOutcome::RolledBack},
                    };  // slot 1 intentionally absent!
                    throw maya::exec::BatchRecoveryException(rbase, "bre-absent", std::move(reps), true, p_ep, r_ep);
                });
            } catch (const maya::exec::BatchRecoveryException &bre) {
                std::string pw, rw;
                try { if (bre.primary_cause()) std::rethrow_exception(bre.primary_cause()); }
                catch (const std::exception &e) { pw = e.what(); }
                try { if (bre.recovery_cause()) std::rethrow_exception(bre.recovery_cause()); }
                catch (const std::exception &e) { rw = e.what(); }
                bre_causes_ok = bre.final_selection_restored() &&
                                pw == "orig-primary-cause" && rw == "orig-recovery-cause";
            }
            const bool abs_ok0  = !direct_op_blocked(0);
            const bool abs_blk1 = direct_op_blocked(1);

            // Contradictory duplicate records for slot 0 (RolledBack + Invalidated) on BatchRecoveryException (step_batch):
            clear_all_f09();
            bool bre_contra_ok = false;
            try {
                run_step_case([&]() {
                    auto p_ep = std::make_exception_ptr(std::runtime_error("step-primary"));
                    std::vector<maya::exec::BatchCancelSlotReport> reps = {
                        {0u, 7u, maya::exec::BatchCancelSlotOutcome::RolledBack},
                        {0u, 7u, maya::exec::BatchCancelSlotOutcome::Invalidated},
                        {1u, 5u, maya::exec::BatchCancelSlotOutcome::RolledBack},
                    };
                    throw maya::exec::BatchRecoveryException(rbase, "bre-contra", std::move(reps), true, p_ep, nullptr);
                });
            } catch (const maya::exec::BatchRecoveryException &bre) {
                bre_contra_ok = (bre.outcome_for_slot(0u) == maya::exec::BatchCancelSlotOutcome::Unresolved) &&
                                bre.final_selection_restored() && (bre.primary_cause() != nullptr);
            }
            const bool con_blk0 = direct_op_blocked(0);
            const bool con_ok1  = !direct_op_blocked(1);
            // Cleanup clears unusable mark and restores direct plugin op:
            maya::exec::clear_local_unusable_owner_token(tok_f09, 0);
            const bool post_clean_ok0 = !direct_op_blocked(0);
            require(bre_causes_ok && abs_ok0 && abs_blk1 && bre_contra_ok && con_blk0 && con_ok1 && post_clean_ok0,
                    "F09 BatchRecoveryException blocks absent and contradictory owners until cleanup while preserving primary/recovery causes and binding status");
        }
    }
}

void test_d2_keep0_and_single_terminal_event(const std::string &tmp_keep_file) {
    using q4test::fake_backend;
    using q4test::pipe_out;

    // 1. Finding 11: q4::convo keep=0 read-only fork (#1619) tested with BOTH spare sequence (n_seq_max=4)
    //    AND full sequence budget (n_seq_max=1 suspended-live fallback):
    //    - preserves BOTH parked owner A AND pinned displaced live owner C;
    //    - changed steering on keep=0 NEVER evicts kept owner A or destroys live C;
    //    - ZERO extra restore points materialized;
    //    - follow-up continuation of ephemeral B NEVER reuses B's suffix;
    //    - saved file contains BOTH real owners (C and A) and ZERO ephemeral B;
    //    - cv.drop() during ephemeral fork disposes ONLY the fork!
    for (int seq_cap : {4, 1}) {
        q4test::fake_options fo{};
        fo.n_vocab = 64u;
        fo.n_seq_max = seq_cap;
        fake_backend be(fo);

        q4::convo_options co{};
        co.points_max = 8;
        co.keep_max = 1;  // tight cap: any extra park would evict owner A!
        co.keep_min = 4;
        co.file = tmp_keep_file + "_" + std::to_string(seq_cap);
        co.key = "p5b-keep0-test";

        std::vector<std::string> logs;
        q4::convo cv(be, co, [&](const std::string &s) { logs.push_back(s); });

        const std::vector<int32_t> shared_root = {10, 11, 12, 13, 14, 15, 16, 17};
        auto prompt_a = shared_root;
        prompt_a.insert(prompt_a.end(), {20, 21, 22, 23});
        auto prompt_b = shared_root;
        prompt_b.insert(prompt_b.end(), {30, 31, 32});
        auto prompt_c = std::vector<int32_t>{40, 41, 42, 43, 44, 45};

        auto run_prompt = [&](const std::vector<int32_t> &ids, bool keep_slot,
                              const q4::convo_marks &mk = {}) -> std::pair<int64_t, std::vector<int64_t>> {
            std::vector<int64_t> snap_at;
            const int64_t reused = cv.prepare(ids, mk, snap_at, /*cold=*/false, {}, keep_slot);
            q4::append_options ao{};
            std::vector<float> lg;
            ao.logits = q4::logits_mode::last;
            ao.logits_out = &lg;
            ao.snap_at = snap_at;
            q4::seq_input in{};
            in.n = static_cast<int64_t>(ids.size()) - reused;
            in.tokens = ids.data() + reused;
            const auto ar = be.append(cv.seq(), in, ao);
            cv.read(ids, reused, ar.n_done, ar.snaps);
            return {reused, snap_at};
        };

        // Run A (with shared root restore mark), then run disjoint C and PIN live C via cv.keep()!
        q4::convo_marks mk_shared{};
        mk_shared.shared = static_cast<int64_t>(shared_root.size());
        (void) run_prompt(prompt_a, /*keep_slot=*/true, mk_shared);
        (void) run_prompt(prompt_c, /*keep_slot=*/true);
        cv.keep();  // pin live owner C!
        require(cv.kept() == 1u, "D2 owner A parked into kept slot");
        const uint64_t kept_bytes_before = cv.kept_bytes();
        const size_t rps_before = be.restore_points_held();

        // 1a. Steering change with keep_slot=false MUST NOT park/evict A or drop pinned C!
        const auto steer_alt = q4::make_steering_binding(0x1234ull, 0.5f, false, false, 0x5678ull, 0.8f, true);
        cv.set_steering_binding(steer_alt, /*keep_slot=*/false);
        require(cv.kept() == 1u && cv.kept_bytes() == kept_bytes_before,
                "F11 keep=0 steering change does NOT evict kept owner A");
        const auto [reused_steered_b, snaps_steered_b] = run_prompt(prompt_b, /*keep_slot=*/false);
        require(reused_steered_b == 0 && snaps_steered_b.empty(),
                "F11 steered keep=0 does not hit unsteered prefix and plans 0 points");
        cv.drop();  // simulated error during keep=0 must dispose ONLY the fork!
        require(cv.kept() == 1u && cv.kept_bytes() == kept_bytes_before &&
                    be.restore_points_held() == rps_before,
                "F11 drop() during keep=0 preserves parked A, live C, and exact RP count");

        // 1b. Matching-steering read-only fork B (keep=0) sharing prefix of kept owner A!
        cv.set_steering_binding(q4::steering_binding{}, /*keep_slot=*/false);
        const auto [reused_b, snaps_b] = run_prompt(prompt_b, /*keep_slot=*/false);
        require(reused_b == static_cast<int64_t>(shared_root.size()),
                "D2 keep=0 fork reuses shared prefix from parked owner A");
        require(snaps_b.empty(), "D2 keep=0 fork plans 0 restore points");
        require(cv.kept() == 1u && cv.kept_bytes() == kept_bytes_before,
                "D2 keep=0 fork does NOT erase or evict parked owner A");
        require(be.restore_points_held() <= rps_before,
                "F11 keep=0 fork materializes ZERO extra restore points");

        // 1c. Saving while ephemeral fork is active writes BOTH real owners (C + A), ZERO ephemeral B!
        cv.save();
        {
            fake_backend be2(fo);
            q4::convo cv2(be2, co, [&](const std::string &) {});
            cv2.load();
            require(cv2.kept() == 2u, "F11 save() preserves BOTH real live owner C and parked owner A (not B)");
            std::vector<int64_t> snaps_chk;
            auto prompt_b_chk = prompt_b;
            prompt_b_chk.push_back(39);
            const int64_t hit_b = cv2.prepare(prompt_b_chk, {}, snaps_chk, false, {}, false);
            require(hit_b == static_cast<int64_t>(shared_root.size()),
                    "F11 saved file does NOT contain ephemeral B suffix");
            cv2.end_ephemeral();
        }

        // 1d. Attempted continuation of ephemeral B (WITHOUT manual end_ephemeral!) MUST NOT reuse B's suffix!
        auto prompt_b_cont = prompt_b;
        prompt_b_cont.push_back(33);
        const auto [reused_b_cont, snaps_bc] = run_prompt(prompt_b_cont, /*keep_slot=*/false);
        require(reused_b_cont == static_cast<int64_t>(shared_root.size()),
                "F11 subsequent turn NEVER reuses or exposes prior ephemeral keep=0 fork B");
        require(snaps_bc.empty(), "F11 second keep=0 fork plans 0 restore points");
        cv.end_ephemeral();

        // 1e. Displaced pinned live owner C MUST still be 100% intact and hit all of prompt_c!
        auto prompt_c2 = prompt_c;
        prompt_c2.push_back(46);
        prompt_c2.push_back(47);
        const auto [reused_c2, snaps_c2] = run_prompt(prompt_c2, /*keep_slot=*/true);
        require(reused_c2 == static_cast<int64_t>(prompt_c.size()),
                "F11 displaced pinned live owner C survives keep=0 fork intact");
        require(!snaps_c2.empty(), "D2 normal keep=1 turn plans restore points again");

        // 1f. Parked owner A MUST STILL resume cleanly at 100% of prompt_a!
        auto prompt_a2 = prompt_a;
        prompt_a2.push_back(24);
        prompt_a2.push_back(25);
        const auto [reused_a2, snaps_a2] = run_prompt(prompt_a2, /*keep_slot=*/true);
        require(reused_a2 == static_cast<int64_t>(prompt_a.size()),
                "D2 owner A resumes cleanly after keep=0 fork");
        require(!snaps_a2.empty(), "D2 owner A normal keep=1 turn plans restore points");
    }

    // 1g. Finding 11: when n_seq_max=1, live is non-empty, and state_io=false, keep=0 rejects BEFORE mutation!
    {
        q4test::fake_options fo{};
        fo.n_vocab = 64u;
        fo.n_seq_max = 1;
        fake_backend be(fo);
        be.io = false;
        q4::convo_options co{};
        co.keep_max = 1;
        q4::convo cv(be, co, [](const std::string &) {});
        std::vector<int64_t> snaps;
        const std::vector<int32_t> p1 = {1, 2, 3, 4};
        (void) cv.prepare(p1, {}, snaps, false, {}, true);
        q4::seq_input in{4, p1.data(), nullptr, nullptr};
        q4::append_options ao{};
        auto ar = be.append(cv.seq(), in, ao);
        cv.read(p1, 0, ar.n_done, ar.snaps);
        bool threw = false;
        try {
            (void) cv.prepare({5, 6, 7}, {}, snaps, false, {}, false);
        } catch (const std::exception &) {
            threw = true;
        }
        require(threw && cv.live() == p1,
                "F11 keep=0 rejects cleanly before mutating live owner when no spare seq or state_io");
    }

    // 1h. Adversarial Finding 11 through LIVE q4::serve_session (BOTH n_seq_max=1 AND n_seq_max=4):
    //     - double-cleanup via non-finite prompt AND non-finite decode on keep=0 preserves pinned live owner;
    //     - throwing initial be.counters() on keep=0 preserves pinned live owner;
    //     - refusal when n_seq_max=1 && !io preserves pinned live owner;
    //     - failing seq_read on suspended-live restore RETAINS backup for save()/recovery AND surfaces ERR+DONE cancel!
    for (int seq_cap : {4, 1}) {
        struct FaultyKeep0Backend final : public q4::backend {
            fake_backend inner;
            mutable int fail_counters_on = -1;
            mutable int counter_calls = 0;
            bool fail_seq_read = false;
            int seq_read_calls = 0;
            explicit FaultyKeep0Backend(const q4test::fake_options &o) : inner(o) {}
            const q4::backend_info &info() const override { return inner.info(); }
            q4::backend_memory memory() const override { return inner.memory(); }
            q4::backend_counters counters() const override {
                ++counter_calls;
                if (fail_counters_on > 0 && counter_calls == fail_counters_on) {
                    throw q4::error("injected counters fault before keep=0 prep");
                }
                return inner.counters();
            }
            int32_t seq_new() override { return inner.seq_new(); }
            void seq_free(int32_t s) override { inner.seq_free(s); }
            void seq_clear(int32_t s) override { inner.seq_clear(s); }
            void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
            int64_t seq_len(int32_t s) const override { return inner.seq_len(s); }
            q4::append_result append(int32_t s, const q4::seq_input &i, const q4::append_options &o) override {
                return inner.append(s, i, o);
            }
            q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
            void rp_free(int32_t id) override { inner.rp_free(id); }
            void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
            bool state_io() const override { return inner.state_io(); }
            void seq_write(int32_t s, std::vector<uint8_t> &o) const override { inner.seq_write(s, o); }
            void seq_read(int32_t s, const uint8_t *d, size_t n) override {
                ++seq_read_calls;
                if (fail_seq_read) throw q4::error("injected seq_read fault on suspended restore");
                inner.seq_read(s, d, n);
            }
            void rp_write(int32_t id, std::vector<uint8_t> &o) const override { inner.rp_write(id, o); }
            q4::restore_point rp_read(const uint8_t *d, size_t n) override { return inner.rp_read(d, n); }
        };

        q4test::fake_options fo{};
        fo.n_vocab = 64u;
        fo.n_seq_max = seq_cap;
        FaultyKeep0Backend fbe(fo);

        q4::serve_options so{};
        so.parallel = 1;
        so.keep_max = 1;
        so.keep_min = 2;
        so.end_ids = {};

        // Run pinned live owner C (len 4: 40,41,42,43), then trigger:
        //   req 2: keep=0 with non-finite prompt (nan_at = 3) -> double cleanup path!
        //   req 3: keep=0 with non-finite decode (nan_at = 4) -> double cleanup path!
        //   req 4: keep=0 with throwing initial counters()!
        //   req 5/6 (seq_cap==1): !io refusal + failed suspended-live seq_read!
        //   req 7: continuation of pinned owner C (40,41,42,43,44) -> MUST hit all 4 pinned prompt tokens!
        InterruptiblePipeIn pin;
        q4test::pipe_out pout;
        std::istream in(&pin);
        std::ostream out(&pout);
        std::ostringstream log;
        q4::serve_session sess(fbe, so, in, out, log);
        int rc = -1;
        std::thread th([&]() { rc = sess.run(); });
        auto th_guard = maya::exec::make_scope_exit([&]() noexcept {
            pin.close();
            if (th.joinable()) th.join();
        });
        q4test::pipe_out::line ln;
        while (pout.next(ln)) {
            if (ln.text.rfind("READY ", 0) == 0) break;
        }
        auto wait_done = [&](bool &saw_err, std::string &done_line) {
            saw_err = false;
            done_line.clear();
            while (pout.next(ln)) {
                if (ln.text.rfind("ERR ", 0) == 0) saw_err = true;
                if (ln.text.rfind("DONE ", 0) == 0) { done_line = ln.text; break; }
            }
        };

        // Establish pinned live owner C.
        pin.write("GEN 1 keep=1 40,41,42,43\n");
        bool e1 = false; std::string d1;
        wait_done(e1, d1);
        require(!e1 && !d1.empty(), "F11 server pinned owner C established");
        const size_t rps_after_c = fbe.inner.restore_points_held();

        // Trigger non-finite prompt on keep=0 (prompt len 3 -> nan_at=3 hits prompt logits!).
        fbe.inner.nan_at = 3;
        pin.write("GEN 2 keep=0 10,11,12\n");
        bool e2 = false; std::string d2;
        wait_done(e2, d2);
        require(e2 && d2.find("cancel") != std::string::npos,
                "F11 keep=0 non-finite prompt emits ERR + DONE cancel");

        // Trigger non-finite decode on keep=0 (prompt len 3 + 1 decode = 4 -> nan_at=4 hits decode logits!).
        fbe.inner.nan_at = 4;
        pin.write("GEN 2 keep=0 10,11,12\n");
        bool e3 = false; std::string d3;
        wait_done(e3, d3);
        require(e3 && d3.find("cancel") != std::string::npos,
                "F11 keep=0 non-finite decode emits ERR + DONE cancel");
        fbe.inner.nan_at = -1;

        // Trigger throwing initial counters() on keep=0 before prepare()!
        fbe.fail_counters_on = fbe.counter_calls + 1;
        pin.write("GEN 1 keep=0 15,16,17\n");
        bool e4 = false; std::string d4;
        wait_done(e4, d4);
        require(e4 && d4.find("cancel") != std::string::npos,
                "F11 keep=0 pre-prepare counters() throw emits ERR + DONE cancel");
        fbe.fail_counters_on = -1;

        // When seq_cap==1, also test failed suspended-live seq_read on this session!
        if (seq_cap == 1) {
            // Fail seq_read during suspended-live restore: MUST emit ERR + DONE cancel BEFORE reporting success!
            fbe.fail_seq_read = true;
            pin.write("GEN 1 keep=0 15,16,17\n");
            bool e6 = false; std::string d6;
            wait_done(e6, d6);
            require(e6 && d6.find("cancel") != std::string::npos,
                    "F11 failed suspended-live restore surfaces ERR + DONE cancel (never reports success!)");
            fbe.fail_seq_read = false;
        }

        // Verify pinned live owner C STILL survives with exact RPs and full prefix reuse!
        const int64_t comp_before_c2 = fbe.inner.computed;
        pin.write("GEN 1 keep=1 40,41,42,43,44\n");
        bool e7 = false; std::string d7;
        wait_done(e7, d7);
        require(!e7 && !d7.empty(), "F11 continuation of pinned owner C succeeds after all keep=0 faults");
        const int64_t comp_delta = fbe.inner.computed - comp_before_c2;
        require(comp_delta <= 2 && fbe.inner.restore_points_held() >= rps_after_c,
                "F11 pinned live owner C survived double-drop, pre-prep throw, and failed restore with full prefix reuse");

        pin.write("QUIT\n");
        pin.close();
        th.join();
        th_guard.dismiss();
        require(rc == 0, "F11 server session exited cleanly");

        // Dedicated seq_cap==1 && !io server session: keep=0 MUST be refused before mutating pinned live owner C!
        if (seq_cap == 1) {
            FaultyKeep0Backend noio_be(fo);
            noio_be.inner.io = false;
            InterruptiblePipeIn npin;
            q4test::pipe_out npout;
            std::istream nin(&npin);
            std::ostream nout(&npout);
            std::ostringstream nlog;
            q4::serve_session nsess(noio_be, so, nin, nout, nlog);
            int nrc = -1;
            std::thread nth([&]() { nrc = nsess.run(); });
            auto nth_guard = maya::exec::make_scope_exit([&]() noexcept {
                npin.close();
                if (nth.joinable()) nth.join();
            });
            q4test::pipe_out::line nln;
            while (npout.next(nln)) {
                if (nln.text.rfind("READY ", 0) == 0) break;
            }
            auto nwait = [&](bool &saw_err, std::string &done_line) {
                saw_err = false;
                done_line.clear();
                while (npout.next(nln)) {
                    if (nln.text.rfind("ERR ", 0) == 0) saw_err = true;
                    if (nln.text.rfind("DONE ", 0) == 0) { done_line = nln.text; break; }
                }
            };
            npin.write("GEN 1 keep=1 40,41,42,43\n");
            bool ne1 = false; std::string nd1;
            nwait(ne1, nd1);
            require(!ne1 && !nd1.empty(), "F11 !io session established pinned live owner C");
            const size_t nrps = noio_be.inner.restore_points_held();

            npin.write("GEN 1 keep=0 15,16,17\n");
            bool ne2 = false; std::string nd2;
            nwait(ne2, nd2);
            require(ne2 && nd2.find("cancel") != std::string::npos,
                    "F11 keep=0 refusal with n_seq_max=1 && !io emits ERR + DONE cancel");

            const int64_t ncomp_before = noio_be.inner.computed;
            npin.write("GEN 1 keep=1 40,41,42,43,44\n");
            bool ne3 = false; std::string nd3;
            nwait(ne3, nd3);
            require(!ne3 && (noio_be.inner.computed - ncomp_before) <= 2 &&
                        noio_be.inner.restore_points_held() >= nrps,
                    "F11 pinned live owner C survived !io keep=0 refusal with full prefix reuse");
            npin.write("QUIT\n");
            npin.close();
            nth.join();
            nth_guard.dismiss();
            require(nrc == 0, "F11 !io server session exited cleanly");
        }

        // Direct q4::convo test for seq_cap==1: verify suspended backup is RETAINED on failed seq_read
        // (persisted by save() AND recoverable on retry once fault clears!).
        if (seq_cap == 1) {
            FaultyKeep0Backend rbe(fo);
            q4::convo_options co{};
            co.points_max = 8;
            co.keep_max = 1;
            co.keep_min = 2;
            co.file = tmp_keep_file + "_retained_susp.bin";
            co.key = "p5b-retained-susp";
            q4::convo cv(rbe, co, [](const std::string &) {});
            const std::vector<int32_t> p_live = {40, 41, 42, 43, 44};
            std::vector<int64_t> snaps;
            (void) cv.prepare(p_live, {}, snaps, false, {}, true);
            q4::seq_input in_c{static_cast<int64_t>(p_live.size()), p_live.data(), nullptr, nullptr};
            q4::append_options ao{};
            ao.snap_at = snaps;
            auto ar = rbe.append(cv.seq(), in_c, ao);
            cv.read(p_live, 0, ar.n_done, ar.snaps);
            cv.keep();

            const std::vector<int32_t> p_eph = {10, 11, 12};
            (void) cv.prepare(p_eph, {}, snaps, false, {}, false);
            rbe.fail_seq_read = true;
            bool restore_threw = false;
            try {
                cv.end_ephemeral();
            } catch (const std::exception &) {
                restore_threw = true;
            }
            require(restore_threw, "F11 end_ephemeral propagates seq_read failure");
            // Backup MUST still be retained for save()!
            cv.save();
            {
                fake_backend check_be(fo);
                q4::convo check_cv(check_be, co, [](const std::string &) {});
                check_cv.load();
                require(check_cv.kept() == 1u,
                        "F11 failed suspended-live restore RETAINS backup in save() file");
            }
            // Clear fault and retry end_ephemeral() -> owner C recovers with 100% prefix reuse!
            rbe.fail_seq_read = false;
            cv.end_ephemeral();
            auto p_live2 = p_live;
            p_live2.push_back(45);
            const int64_t hit = cv.prepare(p_live2, {}, snaps, false, {}, true);
            require(hit == static_cast<int64_t>(p_live.size()),
                    "F11 clearing fault allows retained suspended-live owner to recover with 100% prefix reuse");
        }
    }

    // 1i. Finding 29 & 21: Spare-free failure at capacity n_seq_max=4 (both retryable pre-free throw
    //     and ambiguous post-free throw) + rp_read partial failure on 2nd RP during suspended-live restore
    //     + brand-new q4::convo instance verification of exact reloaded bytes/pin/steering/RPs!
    {
        struct SpareFreeFaultBackend final : public q4::backend {
            fake_backend inner;
            enum class FreeMode { Normal, ThrowBeforeFree, FreeThenThrow } free_mode = FreeMode::Normal;
            int fail_rp_read_on = -1;
            int rp_read_calls = 0;
            int seq_free_calls = 0;
            int seq_free_errors = 0;
            explicit SpareFreeFaultBackend(const q4test::fake_options &o) : inner(o) {}
            const q4::backend_info &info() const override { return inner.info(); }
            q4::backend_memory memory() const override { return inner.memory(); }
            q4::backend_counters counters() const override { return inner.counters(); }
            int32_t seq_new() override { return inner.seq_new(); }
            void seq_free(int32_t s) override {
                ++seq_free_calls;
                if (free_mode == FreeMode::ThrowBeforeFree) {
                    ++seq_free_errors;
                    throw q4::error("injected pre-free seq_free failure");
                }
                if (free_mode == FreeMode::FreeThenThrow) {
                    inner.seq_free(s);
                    ++seq_free_errors;
                    throw q4::error("injected ambiguous post-free seq_free failure");
                }
                inner.seq_free(s);
            }
            void seq_clear(int32_t s) override { inner.seq_clear(s); }
            void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
            int64_t seq_len(int32_t s) const override { return inner.seq_len(s); }
            q4::append_result append(int32_t s, const q4::seq_input &i, const q4::append_options &o) override {
                return inner.append(s, i, o);
            }
            q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
            void rp_free(int32_t id) override { inner.rp_free(id); }
            void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
            bool state_io() const override { return inner.state_io(); }
            void seq_write(int32_t s, std::vector<uint8_t> &o) const override { inner.seq_write(s, o); }
            void seq_read(int32_t s, const uint8_t *d, size_t n) override { inner.seq_read(s, d, n); }
            void rp_write(int32_t id, std::vector<uint8_t> &o) const override { inner.rp_write(id, o); }
            q4::restore_point rp_read(const uint8_t *d, size_t n) override {
                ++rp_read_calls;
                if (fail_rp_read_on > 0 && rp_read_calls == fail_rp_read_on) {
                    throw q4::error("injected partial rp_read fault on 2nd restore point");
                }
                return inner.rp_read(d, n);
            }
        };

        // 1i-a. Retryable ThrowBeforeFree at n_seq_max=4: retains pending release, surfaces error,
        //       recovers full sequence pool capacity once fault clears!
        {
            q4test::fake_options fo{};
            fo.n_vocab = 64u;
            fo.n_seq_max = 4;
            SpareFreeFaultBackend sbe(fo);
            q4::convo_options co{};
            co.points_max = 8;
            co.keep_max = 2;
            co.keep_min = 2;
            q4::convo cv(sbe, co, [](const std::string &) {});

            std::vector<int64_t> snaps;
            const std::vector<int32_t> live_p = {10, 11, 12, 13};
            (void) cv.prepare(live_p, {}, snaps, false, {}, true);
            q4::seq_input in_l{static_cast<int64_t>(live_p.size()), live_p.data(), nullptr, nullptr};
            auto ar_l = sbe.append(cv.seq(), in_l, {});
            cv.read(live_p, 0, ar_l.n_done, ar_l.snaps);

            const std::vector<int32_t> eph_p = {20, 21, 22};
            (void) cv.prepare(eph_p, {}, snaps, false, {}, false);
            sbe.free_mode = SpareFreeFaultBackend::FreeMode::ThrowBeforeFree;
            bool threw_free = false;
            try {
                cv.end_ephemeral();
            } catch (const std::exception &) {
                threw_free = true;
            }
            require(threw_free, "F29 end_ephemeral propagates retryable spare seq_free failure");
            // While fault persists, retrying end_ephemeral MUST still fail (pending release retained!).
            bool still_threw = false;
            try {
                cv.end_ephemeral();
            } catch (const std::exception &) {
                still_threw = true;
            }
            require(still_threw, "F29 pending spare release remains armed until confirmed disposed");
            // Clear fault -> retry succeeds and recovers full capacity (all 3 remaining sequences allocatable!).
            sbe.free_mode = SpareFreeFaultBackend::FreeMode::Normal;
            cv.end_ephemeral();
            std::vector<int32_t> extras;
            for (int i = 0; i < 3; ++i) extras.push_back(sbe.seq_new());
            for (int32_t id : extras) sbe.seq_free(id);
            require(extras.size() == 3u, "F29 retrying pending spare free restores full n_seq_max=4 capacity");
        }

        // 1i-b. Ambiguous FreeThenThrow at n_seq_max=4: surfaces error, does NOT double-free a recycled ID!
        {
            q4test::fake_options fo{};
            fo.n_vocab = 64u;
            fo.n_seq_max = 4;
            SpareFreeFaultBackend sbe(fo);
            q4::convo_options co{};
            co.points_max = 8;
            co.keep_max = 2;
            co.keep_min = 2;
            q4::convo cv(sbe, co, [](const std::string &) {});

            std::vector<int64_t> snaps;
            const std::vector<int32_t> live_p = {10, 11, 12, 13};
            (void) cv.prepare(live_p, {}, snaps, false, {}, true);
            q4::seq_input in_l{static_cast<int64_t>(live_p.size()), live_p.data(), nullptr, nullptr};
            auto ar_l = sbe.append(cv.seq(), in_l, {});
            cv.read(live_p, 0, ar_l.n_done, ar_l.snaps);

            (void) cv.prepare({20, 21, 22}, {}, snaps, false, {}, false);
            sbe.free_mode = SpareFreeFaultBackend::FreeMode::FreeThenThrow;
            bool threw_ambig = false;
            try {
                cv.end_ephemeral();
            } catch (const std::exception &) {
                threw_ambig = true;
            }
            require(threw_ambig, "F29 ambiguous post-free seq_free throw surfaces error");
            // Recycle the freed sequence ID externally; subsequent end_ephemeral / prepare / seq MUST refuse
            // silent success AND MUST NOT double-free the recycled external owner!
            sbe.free_mode = SpareFreeFaultBackend::FreeMode::Normal;
            const int32_t recycled = sbe.seq_new();
            const int frees_before = sbe.seq_free_calls;
            bool end_refused = false;
            try { cv.end_ephemeral(); } catch (const std::exception &) { end_refused = true; }
            bool prep_refused = false;
            try { (void) cv.prepare({30, 31}, {}, snaps, false, {}, true); } catch (const std::exception &) { prep_refused = true; }
            require(end_refused && prep_refused && sbe.seq_free_calls == frees_before && sbe.seq_len(recycled) == 0,
                    "F29 ambiguous disposal retains unresolved obligation, blocks unsafe reuse, and never double-frees recycled ID");
            sbe.seq_free(recycled);
        }

        // 1i-b2. Finding 29 & 21: Two-fault sequence (ThrowBeforeFree + transient seq_len probe throw)!
        //        MUST NOT discard eph_pending_free_seq on probe exception; blocks silent success and unsafe reuse
        //        after faults clear without blindly double-freeing a potentially recycled integer ID!
        {
            struct TwoFaultSpareBackend final : public q4::backend {
                q4test::fake_backend inner;
                bool fail_seq_free = false;
                bool fail_seq_len  = false;
                int  seq_free_calls = 0;
                explicit TwoFaultSpareBackend(const q4test::fake_options &o) : inner(o) {}
                const q4::backend_info &info() const override { return inner.info(); }
                q4::backend_memory memory() const override { return inner.memory(); }
                q4::backend_counters counters() const override { return inner.counters(); }
                int32_t seq_new() override { return inner.seq_new(); }
                void seq_free(int32_t s) override {
                    ++seq_free_calls;
                    if (fail_seq_free) throw q4::error("two-fault pre-free seq_free error");
                    inner.seq_free(s);
                }
                void seq_clear(int32_t s) override { inner.seq_clear(s); }
                void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
                int64_t seq_len(int32_t s) const override {
                    if (fail_seq_len) throw q4::error("two-fault transient seq_len probe error");
                    return inner.seq_len(s);
                }
                q4::append_result append(int32_t s, const q4::seq_input &i, const q4::append_options &o) override {
                    return inner.append(s, i, o);
                }
                q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
                void rp_free(int32_t id) override { inner.rp_free(id); }
                void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
                bool state_io() const override { return inner.state_io(); }
                void seq_write(int32_t s, std::vector<uint8_t> &o) const override { inner.seq_write(s, o); }
                void seq_read(int32_t s, const uint8_t *d, size_t n) override { inner.seq_read(s, d, n); }
                void rp_write(int32_t id, std::vector<uint8_t> &o) const override { inner.rp_write(id, o); }
                q4::restore_point rp_read(const uint8_t *d, size_t n) override { return inner.rp_read(d, n); }
            };
            q4test::fake_options fo{};
            fo.n_vocab = 64u;
            fo.n_seq_max = 4;
            TwoFaultSpareBackend tfe(fo);
            q4::convo_options co{};
            co.points_max = 8;
            co.keep_max = 2;
            co.keep_min = 2;
            q4::convo cv(tfe, co, [](const std::string &) {});

            std::vector<int64_t> snaps;
            const std::vector<int32_t> live_p = {10, 11, 12, 13};
            (void) cv.prepare(live_p, {}, snaps, false, {}, true);
            q4::seq_input in_l{static_cast<int64_t>(live_p.size()), live_p.data(), nullptr, nullptr};
            auto ar_l = tfe.append(cv.seq(), in_l, {});
            cv.read(live_p, 0, ar_l.n_done, ar_l.snaps);

            (void) cv.prepare({20, 21, 22}, {}, snaps, false, {}, false);
            tfe.fail_seq_free = true;
            tfe.fail_seq_len  = true;
            bool threw_two = false;
            try { cv.end_ephemeral(); } catch (const std::exception &) { threw_two = true; }
            require(threw_two, "F29 two-fault (pre-free throw + seq_len throw) propagates disposal failure");

            // Clear BOTH faults: obligation MUST remain unresolved (refusing silent success or unsafe reuse)!
            tfe.fail_seq_free = false;
            tfe.fail_seq_len  = false;
            const int frees_after_fault = tfe.seq_free_calls;
            bool end_still_refused = false;
            try { cv.end_ephemeral(); } catch (const std::exception &) { end_still_refused = true; }
            bool prep_still_refused = false;
            try { (void) cv.prepare({40, 41}, {}, snaps, false, {}, true); } catch (const std::exception &) { prep_still_refused = true; }
            bool seq_still_refused = false;
            try { (void) cv.seq(); } catch (const std::exception &) { seq_still_refused = true; }
            require(end_still_refused && prep_still_refused && seq_still_refused &&
                        tfe.seq_free_calls == frees_after_fault,
                    "F29 two-fault retains unresolved obligation, blocks silent success & unsafe reuse without blind seq_free");
        }

        // 1i-c. Live serve_session at n_seq_max=4: spare seq_free failure emits ERR + DONE cancel BEFORE success!
        {
            q4test::fake_options fo{};
            fo.n_vocab = 64u;
            fo.n_seq_max = 4;
            SpareFreeFaultBackend sbe(fo);
            q4::serve_options so{};
            so.parallel = 1;
            so.keep_max = 1;
            so.keep_min = 2;
            so.end_ids = {};

            InterruptiblePipeIn spin;
            q4test::pipe_out spout;
            std::istream sin(&spin);
            std::ostream sout(&spout);
            std::ostringstream slog;
            q4::serve_session ssess(sbe, so, sin, sout, slog);
            int src = -1;
            std::thread sth([&]() { src = ssess.run(); });
            auto sth_guard = maya::exec::make_scope_exit([&]() noexcept {
                spin.close();
                if (sth.joinable()) sth.join();
            });
            q4test::pipe_out::line sln;
            while (spout.next(sln)) {
                if (sln.text.rfind("READY ", 0) == 0) break;
            }
            auto wait_s = [&](bool &saw_err, std::string &done_ln) {
                saw_err = false; done_ln.clear();
                while (spout.next(sln)) {
                    if (sln.text.rfind("ERR ", 0) == 0) saw_err = true;
                    if (sln.text.rfind("DONE ", 0) == 0) { done_ln = sln.text; break; }
                }
            };
            spin.write("GEN 1 keep=1 40,41,42,43\n");
            bool e1 = false; std::string d1;
            wait_s(e1, d1);
            require(!e1 && !d1.empty(), "F29 server live owner established");

            sbe.free_mode = SpareFreeFaultBackend::FreeMode::ThrowBeforeFree;
            spin.write("GEN 1 keep=0 10,11,12\n");
            bool e2 = false; std::string d2;
            wait_s(e2, d2);
            require(e2 && d2.find("cancel") != std::string::npos,
                    "F29 spare seq_free failure in serve_session surfaces ERR + DONE cancel before success");

            sbe.free_mode = SpareFreeFaultBackend::FreeMode::Normal;
            spin.write("GEN 1 keep=1 40,41,42,43,44\n");
            bool e3 = false; std::string d3;
            wait_s(e3, d3);
            require(!e3 && d3.find("cancel") == std::string::npos,
                    "F29 subsequent request recovers cleanly once spare free fault clears");

            spin.write("QUIT\n");
            spin.close();
            sth.join();
            sth_guard.dismiss();
            require(src == 0, "F29 server session exited cleanly");
        }

        // 1i-d. Finding 11 & 21: rp_read partial failure on 2nd RP during suspended-live restore
        //       frees 1st restored RP (ZERO leaked RPs), retains suspended backup, and saving + loading
        //       into a brand-new q4::convo instance reproduces exact bytes, pin, steering, and RPs!
        {
            q4test::fake_options fo{};
            fo.n_vocab = 64u;
            fo.n_seq_max = 1;
            SpareFreeFaultBackend rpbe(fo);
            q4::convo_options co{};
            co.points_max = 8;
            co.keep_max = 1;
            co.keep_min = 2;
            co.file = tmp_keep_file + "_brand_new_reload.bin";
            co.key = "p5b-brand-new-reload";

            const auto steer_live = q4::make_steering_binding(0xBEEFull, 0.75f, true, false, 0xCAFEull, 0.5f, true);
            const std::vector<int32_t> p_live = {30, 31, 32, 33, 34, 35, 36, 37};
            std::vector<uint8_t> orig_seq_bytes;
            size_t orig_rp_count = 0u;
            {
                q4::convo cv(rpbe, co, [](const std::string &) {});
                cv.set_steering_binding(steer_live, /*keep_slot=*/true);
                std::vector<int64_t> snaps;
                q4::convo_marks mk{};
                mk.shared = 4;
                mk.tail = 6;
                (void) cv.prepare(p_live, mk, snaps, false, {}, true);
                q4::seq_input in_l{static_cast<int64_t>(p_live.size()), p_live.data(), nullptr, nullptr};
                q4::append_options ao{};
                ao.snap_at = snaps;
                auto ar = rpbe.append(cv.seq(), in_l, ao);
                cv.read(p_live, 0, ar.n_done, ar.snaps);
                cv.keep();  // pinned!
                orig_rp_count = rpbe.inner.restore_points_held();
                require(orig_rp_count >= 2u, "F11/F21 live owner has >= 2 restore points before keep=0 suspend");
                rpbe.seq_write(cv.seq(), orig_seq_bytes);

                // Suspend live owner via keep=0 ephemeral fork.
                (void) cv.prepare({5, 6, 7}, {}, snaps, false, {}, false);
                const size_t rps_while_suspended = rpbe.inner.restore_points_held();
                require(rps_while_suspended == 0u, "F11/F21 suspended-live detached original RPs cleanly");

                // Fail rp_read on the 2nd RP during end_ephemeral(): 1st restored RP MUST be freed!
                rpbe.rp_read_calls = 0;
                rpbe.fail_rp_read_on = 2;
                bool rp_threw = false;
                try {
                    cv.end_ephemeral();
                } catch (const std::exception &) {
                    rp_threw = true;
                }
                require(rp_threw && rpbe.inner.restore_points_held() == 0u,
                        "F11/F21 rp_read partial failure on 2nd RP frees 1st restored RP (0 leaked RPs)");

                // Save while backup is still retained, then load into a BRAND-NEW backend & convo instance!
                rpbe.fail_rp_read_on = -1;
                cv.save();
            }

            // Brand-new backend + brand-new q4::convo instance verifying exact bytes, pin, steering, and RPs!
            fake_backend new_be(fo);
            q4::convo new_cv(new_be, co, [](const std::string &) {});
            new_cv.load();
            require(new_cv.kept() == 1u, "F11/F21 brand-new convo reloaded kept owner from suspended backup");

            // Wrong steering MUST miss prefix (0 reuse); matching steering MUST hit 100% of p_live!
            std::vector<int64_t> snaps_chk;
            new_cv.set_steering_binding(q4::steering_binding{}, /*keep_slot=*/false);
            const int64_t wrong_hit = new_cv.prepare(p_live, {}, snaps_chk, false, {}, false);
            require(wrong_hit == 0, "F11/F21 brand-new convo preserves steering binding (wrong steering misses)");
            new_cv.end_ephemeral();

            new_cv.set_steering_binding(steer_live, /*keep_slot=*/true);
            auto p_live_ext = p_live;
            p_live_ext.push_back(38);
            p_live_ext.push_back(39);
            const int64_t match_hit = new_cv.prepare(p_live_ext, {}, snaps_chk, false, {}, true);
            require(match_hit == static_cast<int64_t>(p_live.size()),
                    "F11/F21 brand-new convo restores exact steering + 100% prefix hit on matching turn");
            std::vector<uint8_t> reloaded_seq_bytes;
            new_be.seq_write(new_cv.seq(), reloaded_seq_bytes);
            require(reloaded_seq_bytes == orig_seq_bytes,
                    "F11/F21 brand-new convo reloaded exact sequence state bytes bit-for-bit");
            require(new_be.restore_points_held() == orig_rp_count,
                    "F11/F21 brand-new convo reloaded exact restore point count");
            // Prove the reloaded restore points at pos=6 and pos=4 are genuinely usable!
            const std::vector<int32_t> p_rew6 = {30, 31, 32, 33, 34, 35, 61};
            const int64_t hit_rp6 = new_cv.prepare(p_rew6, {}, snaps_chk, false, {}, false);
            require(hit_rp6 == 6,
                    "F11/F21 brand-new convo reloaded restore point at pos=6 works on rewind fork");
            new_cv.end_ephemeral();
        }

        // 1i-e. Finding 29: Borrowed-live restore failure + seq_clear failure + seq_free failure
        //       (pre-free retry restores capacity on 1-seq backend; post-free ambiguous preserves
        //       externally recycled ID across drop and ~convo()) AND direct drop() live cleanup!
        {
            struct BorrowedRestoreFaultBackend final : public q4::backend {
                q4test::fake_backend inner;
                bool fail_seq_read   = false;
                bool fail_seq_clear  = false;
                bool fail_pre_free   = false;
                bool fail_post_free  = false;
                int  seq_free_calls  = 0;
                int  seq_clear_calls = 0;
                explicit BorrowedRestoreFaultBackend(const q4test::fake_options &o) : inner(o) {}
                const q4::backend_info &info() const override { return inner.info(); }
                q4::backend_memory memory() const override { return inner.memory(); }
                q4::backend_counters counters() const override { return inner.counters(); }
                int32_t seq_new() override { return inner.seq_new(); }
                void seq_free(int32_t s) override {
                    ++seq_free_calls;
                    if (fail_pre_free) throw q4::error("injected pre-free seq_free failure");
                    if (fail_post_free) {
                        inner.seq_free(s);
                        throw q4::error("injected post-free ambiguous seq_free failure");
                    }
                    inner.seq_free(s);
                }
                void seq_clear(int32_t s) override {
                    ++seq_clear_calls;
                    if (fail_seq_clear) throw q4::error("injected seq_clear failure");
                    inner.seq_clear(s);
                }
                void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
                int64_t seq_len(int32_t s) const override { return inner.seq_len(s); }
                q4::append_result append(int32_t s, const q4::seq_input &i, const q4::append_options &o) override {
                    return inner.append(s, i, o);
                }
                q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
                void rp_free(int32_t id) override { inner.rp_free(id); }
                void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
                bool state_io() const override { return inner.state_io(); }
                void seq_write(int32_t s, std::vector<uint8_t> &o) const override { inner.seq_write(s, o); }
                void seq_read(int32_t s, const uint8_t *d, size_t n) override {
                    if (fail_seq_read) throw q4::error("injected restore seq_read failure");
                    inner.seq_read(s, d, n);
                }
                void rp_write(int32_t id, std::vector<uint8_t> &o) const override { inner.rp_write(id, o); }
                q4::restore_point rp_read(const uint8_t *d, size_t n) override { return inner.rp_read(d, n); }
            };

            q4test::fake_options fo1{};
            fo1.n_vocab = 64u;
            fo1.n_seq_max = 1;
            q4::convo_options co1{};
            co1.points_max = 8;
            co1.keep_max = 1;
            co1.keep_min = 2;

            // (a) Borrowed-live restore failure + seq_clear failure + pre-free seq_free failure on 1-seq backend:
            //     preserves BOTH primary seq_read error and cleanup error, retains pending ID, and
            //     clearing faults + retrying end_ephemeral() frees it and restores full 1-seq capacity!
            {
                BorrowedRestoreFaultBackend bbe(fo1);
                q4::convo cv(bbe, co1, [](const std::string &) {});
                std::vector<int64_t> snaps;
                const std::vector<int32_t> p_live = {10, 11, 12, 13};
                (void) cv.prepare(p_live, {}, snaps, false, {}, true);
                q4::seq_input in_l{static_cast<int64_t>(p_live.size()), p_live.data(), nullptr, nullptr};
                auto ar = bbe.append(cv.seq(), in_l, {});
                cv.read(p_live, 0, ar.n_done, ar.snaps);
                // Suspend live owner onto 1-seq borrowed fork:
                (void) cv.prepare({20, 21, 22}, {}, snaps, false, {}, false);
                // First seq_clear in end_ephemeral succeeds; then restore_suspended_live fails seq_read,
                // then its catch block fails BOTH seq_clear AND pre-free seq_free!
                bbe.fail_seq_read = true;
                bbe.fail_pre_free = true;
                // Arm fail_seq_clear only for the 2nd seq_clear call (inside restore_suspended_live catch)!
                // Wait: end_ephemeral calls seq_clear once (succeeds), then restore_suspended_live fails seq_read
                // and calls seq_clear! So wrap via fail_seq_clear? Even cleaner: end_ephemeral's first
                // seq_clear succeeds when fail_seq_clear=false; or trigger restore_suspended_live directly
                // after a first failed restore_suspended_live!
                bool first_restore_threw = false;
                try { cv.end_ephemeral(); } catch (const std::exception &) { first_restore_threw = true; }
                require(first_restore_threw, "F29 first borrowed-live restore_suspended_live fails seq_read");
                // Now eph_active==false, eph_suspended_live is STILL retained, and seq>=0!
                // Retry end_ephemeral with BOTH seq_read AND seq_clear AND pre-free seq_free failing!
                bbe.fail_seq_clear = true;
                std::string combined_err;
                try { cv.end_ephemeral(); } catch (const std::exception &e) { combined_err = e.what(); }
                require(combined_err.find("injected restore seq_read failure") != std::string::npos &&
                            combined_err.find("injected pre-free seq_free failure") != std::string::npos,
                        "F29 borrowed-live restore catch preserves BOTH original error AND cleanup error");
                // Clear all faults -> retry end_ephemeral() MUST free the retained seq, allocate replacement on 1-seq backend,
                // and restore live owner cleanly!
                bbe.fail_seq_read  = false;
                bbe.fail_seq_clear = false;
                bbe.fail_pre_free  = false;
                cv.end_ephemeral();
                require(cv.live() == p_live && bbe.seq_len(cv.seq()) == static_cast<int64_t>(p_live.size()),
                        "F29 retrying retained borrowed-live seq restores 1-seq pool capacity and live owner");
            }

            // (b) Borrowed-live restore failure + seq_clear failure + post-free AMBIGUOUS seq_free failure:
            //     externally recycled ID MUST survive end_ephemeral(), drop(), AND ~convo()!
            {
                BorrowedRestoreFaultBackend abe(fo1);
                int32_t recycled_id = -1;
                int frees_after_ambig = 0;
                {
                    q4::convo cv(abe, co1, [](const std::string &) {});
                    std::vector<int64_t> snaps;
                    const std::vector<int32_t> p_live = {10, 11, 12, 13};
                    (void) cv.prepare(p_live, {}, snaps, false, {}, true);
                    q4::seq_input in_l{static_cast<int64_t>(p_live.size()), p_live.data(), nullptr, nullptr};
                    auto ar = abe.append(cv.seq(), in_l, {});
                    cv.read(p_live, 0, ar.n_done, ar.snaps);
                    (void) cv.prepare({20, 21, 22}, {}, snaps, false, {}, false);
                    abe.fail_seq_read = true;
                    try { cv.end_ephemeral(); } catch (const std::exception &) {}
                    abe.fail_seq_clear = true;
                    abe.fail_post_free = true;
                    bool ambig_threw = false;
                    try { cv.end_ephemeral(); } catch (const std::exception &) { ambig_threw = true; }
                    require(ambig_threw, "F29 borrowed-live post-free ambiguous failure propagates");
                    abe.fail_seq_read  = false;
                    abe.fail_seq_clear = false;
                    abe.fail_post_free = false;
                    recycled_id = abe.seq_new();
                    frees_after_ambig = abe.seq_free_calls;
                    bool drop_refused = false;
                    try { cv.drop(); } catch (const std::exception &) { drop_refused = true; }
                    require(drop_refused && abe.seq_free_calls == frees_after_ambig && abe.seq_len(recycled_id) == 0,
                            "F29 drop() never frees ambiguous recycled ID and reports unresolved cleanup");
                }
                // ~convo() ran on scope exit -> recycled_id MUST STILL be alive with 0 extra seq_free calls!
                require(abe.seq_free_calls == frees_after_ambig && abe.seq_len(recycled_id) == 0,
                        "F29 ~convo() never double-frees ambiguous recycled ID from borrowed-live cleanup");
                abe.seq_free(recycled_id);
            }

            // (c) Direct drop() failed live cleanup: pre-free retry recovers 1-seq capacity;
            //     post-free ambiguous preserves externally recycled ID across ~convo()!
            {
                BorrowedRestoreFaultBackend dbe(fo1);
                q4::convo cv(dbe, co1, [](const std::string &) {});
                std::vector<int64_t> snaps;
                (void) cv.prepare({1, 2, 3}, {}, snaps, false, {}, true);
                dbe.fail_seq_clear = true;
                dbe.fail_pre_free  = true;
                bool drop_threw = false;
                try { cv.drop(); } catch (const std::exception &) { drop_threw = true; }
                require(drop_threw, "F29 drop() propagates live seq_clear+seq_free failure and retains seq");
                dbe.fail_seq_clear = false;
                dbe.fail_pre_free  = false;
                cv.drop();  // flushes retained pending free cleanly!
                const int32_t s_ok = dbe.seq_new();
                dbe.seq_free(s_ok);
                require(s_ok >= 0, "F29 retrying drop() releases retained live seq and restores 1-seq capacity");
            }
            {
                BorrowedRestoreFaultBackend dabe(fo1);
                int32_t recycled = -1;
                int frees_after = 0;
                {
                    q4::convo cv(dabe, co1, [](const std::string &) {});
                    std::vector<int64_t> snaps;
                    (void) cv.prepare({1, 2, 3}, {}, snaps, false, {}, true);
                    dabe.fail_seq_clear = true;
                    dabe.fail_post_free = true;
                    bool drop_ambig_threw = false;
                    try { cv.drop(); } catch (const std::exception &) { drop_ambig_threw = true; }
                    require(drop_ambig_threw, "F29 drop() post-free ambiguous cleanup propagates");
                    dabe.fail_seq_clear = false;
                    dabe.fail_post_free = false;
                    recycled = dabe.seq_new();
                    frees_after = dabe.seq_free_calls;
                }
                require(dabe.seq_free_calls == frees_after && dabe.seq_len(recycled) == 0,
                        "F29 drop() ambiguous cleanup preserves externally recycled ID across ~convo()");
                dabe.seq_free(recycled);
            }

            // Finding 29 (P1): Simultaneous pending obligations with throwing logger on 2nd entry,
            // empty-message runtime_error(""), failed pending_releases growth (std::bad_alloc),
            // concurrent errors in drop(), non-standard throw 42 in restore_suspended_live(),
            // and recycled ID survival before destruction!
            {
                struct MultiPendingFaultBackend final : public q4::backend {
                    q4test::fake_backend inner;
                    bool fail_empty_msg_free = false;
                    bool fail_second_free_ambig = false;
                    bool throw_nonstd_on_read = false;
                    bool fail_live_clear = false;
                    bool fail_live_free = false;
                    bool arm_oom_on_live_clear = false;
                    std::string custom_free_err;
                    std::string custom_live_free_err;
                    int  free_calls = 0;
                    int  read_calls = 0;
                    std::vector<int32_t> freed_ids;
                    explicit MultiPendingFaultBackend(const q4test::fake_options &o) : inner(o) {}
                    const q4::backend_info &info() const override { return inner.info(); }
                    q4::backend_memory memory() const override { return inner.memory(); }
                    q4::backend_counters counters() const override { return inner.counters(); }
                    int32_t seq_new() override { return inner.seq_new(); }
                    void seq_free(int32_t s) override {
                        ++free_calls;
                        if (fail_empty_msg_free) {
                            fail_empty_msg_free = false;
                            if (!custom_free_err.empty()) {
                                const std::string m = custom_free_err;
                                custom_free_err.clear();
                                throw q4::error(m);
                            }
                            throw std::runtime_error("");
                        }
                        if (fail_second_free_ambig && free_calls == 2) {
                            inner.seq_free(s);
                            freed_ids.push_back(s);
                            throw q4::error("second pending free threw after releasing");
                        }
                        if (fail_live_free) {
                            fail_live_free = false;
                            if (!custom_live_free_err.empty()) {
                                const std::string m = custom_live_free_err;
                                custom_live_free_err.clear();
                                throw q4::error(m);
                            }
                            throw q4::error("live seq_free failed");
                        }
                        inner.seq_free(s);
                        freed_ids.push_back(s);
                    }
                    void seq_clear(int32_t s) override {
                        if (fail_live_clear) {
                            fail_live_clear = false;
                            static const q4::error prebuilt_clr("live seq_clear failed");
                            if (arm_oom_on_live_clear) {
                                arm_oom_on_live_clear = false;
                                g_fail_new_after = 0;
                            }
                            throw prebuilt_clr;
                        }
                        inner.seq_clear(s);
                    }
                    void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
                    int64_t seq_len(int32_t s) const override { return inner.seq_len(s); }
                    q4::append_result append(int32_t s, const q4::seq_input &i, const q4::append_options &o) override {
                        return inner.append(s, i, o);
                    }
                    q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
                    void rp_free(int32_t id) override { inner.rp_free(id); }
                    void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
                    bool state_io() const override { return inner.state_io(); }
                    void seq_write(int32_t s, std::vector<uint8_t> &o) const override { inner.seq_write(s, o); }
                    void seq_read(int32_t s, const uint8_t *d, size_t n) override {
                        ++read_calls;
                        if (throw_nonstd_on_read) {
                            throw_nonstd_on_read = false;
                            throw 42;
                        }
                        inner.seq_read(s, d, n);
                    }
                    void rp_write(int32_t id, std::vector<uint8_t> &o) const override { inner.rp_write(id, o); }
                    q4::restore_point rp_read(const uint8_t *d, size_t n) override { return inner.rp_read(d, n); }
                };

                // (a) Empty-message std::runtime_error("") in seq_free MUST still fail & retain obligation!
                {
                    q4test::fake_options fo2 = fo1;
                    fo2.n_seq_max = 4;
                    MultiPendingFaultBackend ebe(fo2);
                    q4::convo cv(ebe, co1, [](const std::string &) {});
                    std::vector<int64_t> snaps;
                    (void) cv.prepare({1, 2, 3}, {}, snaps, false, {}, true);
                    ebe.fail_live_clear     = true;
                    ebe.fail_empty_msg_free = true;
                    bool empty_err_threw = false;
                    try { cv.drop(); }
                    catch (const std::exception &e) {
                        empty_err_threw = (std::string(e.what()).find("seq_free failed") != std::string::npos);
                    }
                    require(empty_err_threw, "F29 empty-message runtime_error(\"\") in seq_free still fails and surfaces message");
                    cv.drop();  // clean retry releases the retained seq!
                }

                // (b) Throwing logger on 2nd pending entry + recycled ID survival before destruction!
                {
                    q4test::fake_options fo2 = fo1;
                    fo2.n_seq_max = 4;
                    MultiPendingFaultBackend mbe(fo2);
                    int log_calls = 0;
                    bool throw_logger = false;
                    int32_t recycled_ambig = -1;
                    int frees_before_dtor = 0;
                    {
                        q4::convo cv(mbe, co1, [&](const std::string &) {
                            ++log_calls;
                            if (throw_logger) throw std::runtime_error("injected logger throw");
                        });
                        std::vector<int64_t> snaps;
                        const std::vector<int32_t> p_l = {1, 2, 3};
                        (void) cv.prepare(p_l, {}, snaps, false, {}, true);
                        q4::seq_input in_l{static_cast<int64_t>(p_l.size()), p_l.data(), nullptr, nullptr};
                        auto ar = mbe.append(cv.seq(), in_l, {});
                        cv.read(p_l, 0, ar.n_done, ar.snaps);
                        // Open spare ephemeral fork on n_seq_max=4, then fail end_ephemeral() seq_free to queue entry 0!
                        (void) cv.prepare({9, 8}, {}, snaps, false, {}, false);
                        mbe.fail_empty_msg_free = true;
                        bool p1_threw = false;
                        try { cv.end_ephemeral(); }
                        catch (const std::exception &) { p1_threw = true; }
                        require(p1_threw, "F29 end_ephemeral recorded first pending ephemeral release");
                        // Queue a 2nd pending release (live seq fails seq_clear + seq_free) so BOTH sit in
                        // pending_releases, then flush via drop() where entry 0 frees cleanly and entry 1
                        // fails post-free ambiguously while logger throws!
                        mbe.fail_live_clear = true;
                        mbe.fail_live_free  = true;
                        mbe.fail_empty_msg_free = true;  // keep entry 0 pending during this drop too!
                        try { cv.drop(); } catch (const std::exception &) {}
                        // Now pending_releases has BOTH entry 0 and entry 1! Flush via drop() with throwing logger:
                        mbe.free_calls = 0;
                        mbe.freed_ids.clear();
                        mbe.fail_second_free_ambig = true;
                        throw_logger = true;
                        bool drop2_threw = false;
                        std::string drop2_err;
                        try { cv.drop(); }
                        catch (const std::exception &e) {
                            drop2_threw = true;
                            drop2_err = e.what();
                        }
                        throw_logger = false;
                        mbe.fail_second_free_ambig = false;
                        require(drop2_threw && mbe.freed_ids.size() == 2u &&
                                    drop2_err.find("second pending free threw after releasing") != std::string::npos &&
                                    drop2_err.find("injected logger throw") == std::string::npos,
                                "F29 throwing logger on 2nd pending entry preserves original release diagnostic and marks entries in place");
                        recycled_ambig = mbe.seq_new();
                        frees_before_dtor = mbe.free_calls;
                    }
                    require(mbe.free_calls == frees_before_dtor && mbe.seq_len(recycled_ambig) == 0,
                            "F29 ~convo() never re-frees 1st completed entry nor ambiguous recycled 2nd ID after logger throw");
                    mbe.seq_free(recycled_ambig);
                }

                // (c) Failed pending_releases growth (std::bad_alloc) on a POPULATED slot MUST keep live
                //     handle owned and flagged for cleanup: a different prompt MUST NOT reuse the stale
                //     backend prefix, refuses while seq_clear fails, and clears backend to len==0 once healthy!
                {
                    q4test::fake_options fo2 = fo1;
                    fo2.n_seq_max = 1;
                    MultiPendingFaultBackend gbe(fo2);
                    {
                        q4::convo cv(gbe, co1, [](const std::string &) {});
                        std::vector<int64_t> snaps;
                        const std::vector<int32_t> p_pop = {10, 11, 12, 13};
                        (void) cv.prepare(p_pop, {}, snaps, false, {}, true);
                        q4::seq_input in_p{static_cast<int64_t>(p_pop.size()), p_pop.data(), nullptr, nullptr};
                        auto ar_p = gbe.append(cv.seq(), in_p, {});
                        cv.read(p_pop, 0, ar_p.n_done, ar_p.snaps);
                        const int32_t dirty_seq = cv.seq();
                        require(gbe.seq_len(dirty_seq) == 4, "F29 populated slot has backend len==4 before failed drop");

                        gbe.fail_live_clear       = true;
                        gbe.arm_oom_on_live_clear = true;
                        bool growth_threw = false;
                        try {
                            ScopedFailNewAfter restore_guard(-1);
                            cv.drop();
                        } catch (const std::bad_alloc &) {
                            growth_threw = true;
                        } catch (const std::exception &) {
                            growth_threw = true;
                        }
                        require(growth_threw && gbe.seq_len(dirty_seq) == 4,
                                "F29 pending_releases reserve OOM propagates failure without dropping populated live handle");

                        // Directly attempt a different prompt while seq_clear is STILL failing -> MUST refuse!
                        const std::vector<int32_t> p_other = {20, 21, 22};
                        gbe.fail_live_clear = true;
                        gbe.fail_live_free  = true;
                        bool prep_while_dirty_refused = false;
                        try { (void) cv.prepare(p_other, {}, snaps, false, {}, true); }
                        catch (const std::exception &) { prep_while_dirty_refused = true; }
                        require(prep_while_dirty_refused,
                                "F29 different prompt refused while retained populated handle cannot be cleared");

                        // Once transient fault clears, different prompt clears backend to len==0 BEFORE appending!
                        gbe.fail_live_clear = false;
                        gbe.fail_live_free  = false;
                        const int64_t reused_other = cv.prepare(p_other, {}, snaps, false, {}, true);
                        const int64_t len_after_prepare = gbe.seq_len(cv.seq());
                        q4::seq_input in_o{static_cast<int64_t>(p_other.size()), p_other.data(), nullptr, nullptr};
                        auto ar_o = gbe.append(cv.seq(), in_o, {});
                        cv.read(p_other, 0, ar_o.n_done, ar_o.snaps);
                        require(reused_other == 0 && len_after_prepare == 0 && gbe.seq_len(cv.seq()) == 3,
                                "F29 different prompt after failed drop clears populated handle to len==0 and never appends behind stale prefix");
                        cv.drop();
                    }
                    const int32_t s_re = gbe.seq_new();
                    gbe.seq_free(s_re);
                    require(s_re >= 0, "F29 failed pending_releases growth retains live handle so cleanup restores 1-seq capacity");
                }

                // (d) Concurrent errors in drop() (two DISTINCT non-overlapping error markers preserved!)
                //     AND non-standard throw 42 in restore_suspended_live() caught cleanly!
                {
                    q4test::fake_options fo2 = fo1;
                    fo2.n_seq_max = 2;
                    MultiPendingFaultBackend cbe(fo2);
                    q4::convo cv(cbe, co1, [](const std::string &) {});
                    std::vector<int64_t> snaps;
                    const std::vector<int32_t> p_l = {1, 2, 3};
                    (void) cv.prepare(p_l, {}, snaps, false, {}, true);
                    q4::seq_input in_l{static_cast<int64_t>(p_l.size()), p_l.data(), nullptr, nullptr};
                    auto ar = cbe.append(cv.seq(), in_l, {});
                    cv.read(p_l, 0, ar.n_done, ar.snaps);
                    (void) cv.prepare({9, 8}, {}, snaps, false, {}, false);
                    cbe.fail_empty_msg_free = true;
                    try { cv.end_ephemeral(); } catch (const std::exception &) {}
                    cbe.custom_free_err      = "pending_drop_err_marker";
                    cbe.fail_empty_msg_free  = true;
                    cbe.fail_live_clear      = true;
                    cbe.custom_live_free_err = "live_drop_err_marker";
                    cbe.fail_live_free       = true;
                    std::string both_err;
                    try { cv.drop(); }
                    catch (const std::exception &e) { both_err = e.what(); }
                    require(both_err.find("live_drop_err_marker") != std::string::npos &&
                                both_err.find("pending_drop_err_marker") != std::string::npos,
                            "F29 drop() preserves BOTH distinct non-overlapping live and pending error markers");
                    cv.drop();

                    // (d2) Finding 29 (P1): Kept-file loader: final record seq_read succeeds then seq_clear throws!
                    //      Handle MUST remain flagged dirty so an unrelated prompt with no matching prefix
                    //      refuses reuse while cleanup fails and clears to len==0 once seq_clear recovers!
                    {
                        const std::string kfile = tmp_keep_file + ".f29_dirty";
                        auto rm_kfile = maya::exec::make_scope_exit([&]() noexcept {
                            std::error_code ec;
                            std::filesystem::remove(kfile, ec);
                        });
                        q4test::fake_options fok = fo1;
                        fok.n_seq_max = 1;
                        q4::convo_options cok = co1;
                        cok.file     = kfile;
                        cok.key      = "f29_dirty_key";
                        cok.keep_max = 2;
                        cok.keep_min = 2;
                        {
                            fake_backend save_be(fok);
                            q4::convo save_cv(save_be, cok, [](const std::string &) {});
                            std::vector<int64_t> sn;
                            const std::vector<int32_t> p_saved = {4, 5, 6, 7};
                            (void) save_cv.prepare(p_saved, {}, sn, false, {}, true);
                            q4::seq_input si{static_cast<int64_t>(p_saved.size()), p_saved.data(), nullptr, nullptr};
                            auto ar_s = save_be.append(save_cv.seq(), si, {});
                            save_cv.read(p_saved, 0, ar_s.n_done, ar_s.snaps);
                            save_cv.save();
                        }
                        MultiPendingFaultBackend load_be(fok);
                        load_be.fail_live_clear = true;  // one-shot: seq_read succeeds on final record, seq_clear throws!
                        q4::convo load_cv(load_be, cok, [](const std::string &) {});
                        load_cv.load();
                        // Backend seq 0 still holds loaded state (len==4) while convo::live is empty!
                        // (Query seq 0 directly on load_be without calling load_cv.seq(), which invokes get_seq()!)
                        const int64_t dirty_len_after_load = load_be.seq_len(0);
                        // Re-arm one-shot fail_live_clear + fail_live_free: BOTH seq() and prepare() MUST
                        // attempt cleanup (and fail!) instead of silently reusing the dirty handle as empty!
                        load_be.fail_live_clear = true;
                        load_be.fail_live_free  = true;
                        const std::vector<int32_t> p_unrel = {30, 31, 32};
                        std::vector<int64_t> sn_u;
                        bool dirty_unrel_refused = false;
                        try { (void) load_cv.prepare(p_unrel, {}, sn_u, false, {}, true); }
                        catch (const std::exception &) { dirty_unrel_refused = true; }
                        load_be.fail_live_clear = false;
                        load_be.fail_live_free  = false;
                        const int64_t r_unrel = load_cv.prepare(p_unrel, {}, sn_u, false, {}, true);
                        const int64_t len_before_unrel_app = load_be.seq_len(load_cv.seq());
                        q4::seq_input si_u{static_cast<int64_t>(p_unrel.size()), p_unrel.data(), nullptr, nullptr};
                        auto ar_u = load_be.append(load_cv.seq(), si_u, {});
                        load_cv.read(p_unrel, 0, ar_u.n_done, ar_u.snaps);
                        require(dirty_len_after_load == 4 && dirty_unrel_refused &&
                                    r_unrel == 0 && len_before_unrel_app == 0 &&
                                    load_be.seq_len(load_cv.seq()) == 3,
                                "F29 kept-file loader marks handle dirty before seq_read so failed final seq_clear never allows reuse as empty");
                    }

                    // Non-standard throw 42 during restore_suspended_live (seq_cap==1)!
                    q4test::fake_options fo1_ns = fo1;
                    fo1_ns.n_seq_max = 1;
                    MultiPendingFaultBackend nbe(fo1_ns);
                    {
                        q4::convo cv_ns(nbe, co1, [](const std::string &) {});
                        (void) cv_ns.prepare(p_l, {}, snaps, false, {}, true);
                        auto ar_ns = nbe.append(cv_ns.seq(), in_l, {});
                        cv_ns.read(p_l, 0, ar_ns.n_done, ar_ns.snaps);
                        (void) cv_ns.prepare({9, 8}, {}, snaps, false, {}, false);
                        nbe.throw_nonstd_on_read = true;
                        bool caught_42 = false;
                        try { cv_ns.end_ephemeral(); }
                        catch (int v) { caught_42 = (v == 42); }
                        require(caught_42, "F29 non-standard throw 42 in restore_suspended_live caught cleanly without leak");
                        cv_ns.drop();
                    }
                    const int32_t s_ns = nbe.seq_new();
                    nbe.seq_free(s_ns);
                    require(s_ns >= 0, "F29 backend retains full 1-seq capacity after non-standard throw 42 recovery");
                }

                // (d3) Finding 53 (P1, Round 9 regression): Marked live plugin handle whose clear/free fails
                //      during transient device error MUST retry and recover cleanly once device recovers,
                //      while a consumed handle whose numeric ID has been reused is NEVER double-freed!
                {
                    ScopedTempDir f53_tmp("maya_p5b_f53_live_marked");
                    const std::string f53_gguf = f53_tmp.file("mini_f53.gguf");
                    write_mini_recipe_gguf(f53_gguf);
                    maya::exec::module_backend_options mopt53{};
                    mopt53.model_path    = f53_gguf;
                    mopt53.backend_name  = "cpu";
                    mopt53.n_ctx         = 32;
                    mopt53.n_seq_max     = 2;
                    mopt53.test_registry = &shared_test_fixture_registry();
                    auto real_be53 = maya::exec::make_module_backend(mopt53);
                    require(real_be53 != nullptr, "F53 created real CPU module_backend");

                    // Scenario A & B fault wrapper over real production module_backend (n_seq_max=2):
                    struct MarkedLiveBackend final : public q4::backend {
                        q4::backend &inner;
                        std::unordered_set<int32_t> marked_unusable;
                        bool fail_clear      = false;
                        bool fail_free       = false;
                        bool free_then_throw = false;
                        int  free_attempts   = 0;
                        int  double_free_cnt = 0;
                        explicit MarkedLiveBackend(q4::backend &b) : inner(b) {}
                        const q4::backend_info &info() const override { return inner.info(); }
                        q4::backend_memory memory() const override { return inner.memory(); }
                        q4::backend_counters counters() const override { return inner.counters(); }
                        int32_t seq_new() override {
                            const int32_t s = inner.seq_new();
                            marked_unusable.erase(s);
                            return s;
                        }
                        void seq_free(int32_t s) override {
                            ++free_attempts;
                            if (fail_free) throw q4::error("transient device error on seq_free");
                            if (inner.seq_lifetime_id(s) == 0u) {
                                ++double_free_cnt;
                                throw q4::error("double free on dead seq");
                            }
                            inner.seq_free(s);
                            marked_unusable.erase(s);
                            if (free_then_throw) {
                                free_then_throw = false;
                                throw q4::error("post-free teardown error");
                            }
                        }
                        void seq_clear(int32_t s) override {
                            if (fail_clear) throw q4::error("transient device error on seq_clear");
                            inner.seq_clear(s);
                            marked_unusable.erase(s);
                        }
                        void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
                        int64_t seq_len(int32_t s) const override {
                            if (marked_unusable.count(s) > 0u) {
                                throw q4::error("sequence is unusable until seq_clear or seq_free");
                            }
                            return inner.seq_len(s);
                        }
                        uint64_t seq_lifetime_id(int32_t s) const noexcept override { return inner.seq_lifetime_id(s); }
                        q4::seq_release_status seq_free_checked(int32_t s, uint64_t expected_lifetime = 0u,
                                                                std::string *err_out = nullptr) noexcept override {
                            if (err_out) err_out->clear();
                            const uint64_t cur = inner.seq_lifetime_id(s);
                            if (cur == 0u) return q4::seq_release_status::freed;
                            if (expected_lifetime != 0u && cur != expected_lifetime) {
                                return q4::seq_release_status::freed;
                            }
                            const uint64_t pre_gen = cur;
                            try {
                                seq_free(s);
                                return q4::seq_release_status::freed;
                            } catch (const std::exception &e) {
                                if (err_out) *err_out = e.what();
                            }
                            const uint64_t post = inner.seq_lifetime_id(s);
                            return (post != 0u && post == pre_gen) ? q4::seq_release_status::retained_live
                                                                   : q4::seq_release_status::freed_with_error;
                        }
                        q4::append_result append(int32_t s, const q4::seq_input &in, const q4::append_options &o) override {
                            if (marked_unusable.count(s) > 0u) throw q4::error("sequence is unusable");
                            return inner.append(s, in, o);
                        }
                        q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
                        void rp_free(int32_t id) override { inner.rp_free(id); }
                        void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
                        bool state_io() const override { return inner.state_io(); }
                        void seq_write(int32_t s, std::vector<uint8_t> &o) const override { inner.seq_write(s, o); }
                        void seq_read(int32_t s, const uint8_t *d, size_t n) override { inner.seq_read(s, d, n); }
                        void rp_write(int32_t id, std::vector<uint8_t> &o) const override { inner.rp_write(id, o); }
                        q4::restore_point rp_read(const uint8_t *d, size_t n) override { return inner.rp_read(d, n); }
                    };

                    // Also verify real_be53's own seq_lifetime_id + seq_free_checked directly!
                    {
                        const int32_t raw_s = real_be53->seq_new();
                        const uint64_t raw_g1 = real_be53->seq_lifetime_id(raw_s);
                        real_be53->seq_free(raw_s);
                        const uint64_t raw_g_dead = real_be53->seq_lifetime_id(raw_s);
                        const int32_t raw_s2 = real_be53->seq_new();
                        const uint64_t raw_g2 = real_be53->seq_lifetime_id(raw_s2);
                        // Reused numeric ID with stale lifetime raw_g1 MUST NOT free raw_s2!
                        const auto stale_st = real_be53->seq_free_checked(raw_s2, raw_g1);
                        const uint64_t still_g2 = real_be53->seq_lifetime_id(raw_s2);
                        const auto exact_st = real_be53->seq_free_checked(raw_s2, raw_g2);
                        require(raw_s == raw_s2 && raw_g1 != 0u && raw_g_dead == 0u &&
                                    raw_g2 != raw_g1 && stale_st == q4::seq_release_status::freed &&
                                    still_g2 == raw_g2 && exact_st == q4::seq_release_status::freed &&
                                    real_be53->seq_lifetime_id(raw_s2) == 0u,
                                "F53 real module_backend tracks monotonic seq_lifetime_id and refuses double-free of reused numeric ID");
                    }

                    // Scenario A: Marked live handle -> transient clear/free failure -> recovery once device clears!
                    MarkedLiveBackend mbe(*real_be53);
                    q4::convo_options co53 = co1;
                    co53.keep_max = 0;
                    q4::convo cv53(mbe, co53, [](const std::string &) {});
                    const std::vector<int32_t> p53 = {2, 4, 6};
                    std::vector<int64_t> sn53;
                    (void) cv53.prepare(p53, {}, sn53, false, {}, true);
                    const int32_t live_id53 = cv53.seq();
                    const uint64_t live_gen53 = mbe.seq_lifetime_id(live_id53);
                    std::vector<float> lg53;
                    q4::append_options ao53{};
                    ao53.logits = q4::logits_mode::last;
                    ao53.logits_out = &lg53;
                    q4::seq_input si53{static_cast<int64_t>(p53.size()), p53.data(), nullptr, nullptr};
                    auto ar53 = mbe.append(live_id53, si53, ao53);
                    cv53.read(p53, 0, ar53.n_done, ar53.snaps);
                    // Mark live_id53 unusable (so ordinary seq_len throws!) and arm transient clear+free failure:
                    mbe.marked_unusable.insert(live_id53);
                    bool seq_len_blocked = false;
                    try { (void) mbe.seq_len(live_id53); } catch (const q4::error &) { seq_len_blocked = true; }
                    mbe.fail_clear = true;
                    mbe.fail_free  = true;
                    bool drop_failed_transient = false;
                    try { cv53.drop(); } catch (const q4::error &) { drop_failed_transient = true; }
                    // While device error persists, prepare() MUST retry and still refuse!
                    bool still_refused = false;
                    try { (void) cv53.prepare(p53, {}, sn53, false, {}, true); }
                    catch (const q4::error &) { still_refused = true; }
                    // Device recovers! Next prepare() MUST retry seq_free_checked(live_id53, live_gen53),
                    // free the marked handle cleanly, allocate a fresh sequence, and complete!
                    mbe.fail_clear = false;
                    mbe.fail_free  = false;
                    const int64_t r53_ok = cv53.prepare(p53, {}, sn53, false, {}, true);
                    const int32_t new_id53 = cv53.seq();
                    const uint64_t new_gen53 = mbe.seq_lifetime_id(new_id53);
                    auto ar53_ok = mbe.append(new_id53, si53, ao53);
                    cv53.read(p53, 0, ar53_ok.n_done, ar53_ok.snaps);
                    require(seq_len_blocked && drop_failed_transient && still_refused &&
                                r53_ok == 0 && new_gen53 != live_gen53 && new_gen53 != 0u &&
                                mbe.seq_len(new_id53) == 3 && mbe.double_free_cnt == 0,
                            "F53 marked live handle with failed clear/free is retried via lifecycle-only check and recovers cleanly once device recovers");

                    // Scenario B: Consumed handle (post-free throw) whose numeric ID is reused by conversation C2
                    // is NEVER double-freed by C1's retry or destructor!
                    mbe.marked_unusable.insert(new_id53);
                    mbe.fail_clear      = true;
                    mbe.free_then_throw = true;
                    bool post_free_drop_threw = false;
                    try { cv53.drop(); } catch (const q4::error &) { post_free_drop_threw = true; }
                    mbe.fail_clear = false;
                    // C2 allocates and receives the REUSED numeric ID!
                    q4::convo cv53_b(mbe, co53, [](const std::string &) {});
                    const std::vector<int32_t> p53_b = {5, 7, 9};
                    (void) cv53_b.prepare(p53_b, {}, sn53, false, {}, true);
                    const int32_t reused_id = cv53_b.seq();
                    const uint64_t reused_gen = mbe.seq_lifetime_id(reused_id);
                    q4::seq_input si53_b{static_cast<int64_t>(p53_b.size()), p53_b.data(), nullptr, nullptr};
                    auto ar53_b = mbe.append(reused_id, si53_b, ao53);
                    cv53_b.read(p53_b, 0, ar53_b.n_done, ar53_b.snaps);
                    // Now C1 drops / prepares again (should allocate slot 1, NEVER touching C2's reused slot 0!):
                    cv53.drop();
                    const int64_t r53_c1 = cv53.prepare(p53, {}, sn53, false, {}, true);
                    const int32_t c1_new_id = cv53.seq();
                    require(post_free_drop_threw && reused_id == new_id53 && reused_gen != new_gen53 &&
                                r53_c1 == 0 && c1_new_id != reused_id &&
                                mbe.seq_lifetime_id(reused_id) == reused_gen &&
                                mbe.seq_len(reused_id) == 3 && mbe.double_free_cnt == 0,
                            "F53 consumed handle with post-free throw whose numeric ID is reused by another owner is NEVER double-freed");
                }
            }
        }
    }

    // 2. SingleTerminalEventLatch unit check.
    {
        maya::exec::SingleTerminalEventLatch latch{};
        require(!latch.emitted(), "D2 latch starts unarmed");
        require(latch.try_claim(), "D2 first claim succeeds");
        require(latch.emitted(), "D2 latch reports emitted");
        require(!latch.try_claim(), "D2 second claim suppressed");
        latch.reset();
        require(!latch.emitted() && latch.try_claim(), "D2 reset allows next request");
    }

    // 3. Live q4::serve_session (parallel=2) with THROWING log stream + immediate rid reuse + grouped verify!
    {
        struct ThrowingBuf final : std::streambuf {
            int_type overflow(int_type) override { throw std::runtime_error("injected log stream failure"); }
            std::streamsize xsputn(const char *, std::streamsize) override {
                throw std::runtime_error("injected log stream failure");
            }
            int sync() override { throw std::runtime_error("injected log sync failure"); }
        };

        q4test::fake_options fo{};
        fo.n_vocab = 64u;
        fo.n_seq_max = 4;
        fo.mtp = true;
        fo.verify_window = 4;
        fo.per_slot_verify = true;
        fake_backend be(fo);
        be.on_step = [&](int32_t seq, int64_t len, int64_t) {
            if (seq == 1 && len >= 6) {
                throw q4::error("injected backend fault during decode");
            }
        };

        q4::serve_options so{};
        so.parallel = 2;
        so.keep_max = 2;
        so.keep_min = 2;
        so.end_ids = {1};
        so.draft.mtp = true;
        so.draft.window = 4;

        // Includes immediate rid=10 reuse after keep=0 completes!
        std::istringstream in(
            "GEN 2 rid=10 keep=0 10,11,12,13\n"
            "GEN 2 rid=11 keep=2 10,11,12\n"
            "GEN 4 rid=12 20,21,22,23,24,25\n"
            "GEN 4 rid=13 30,31,32,33,34,35\n"
            "QUIT\n");
        std::ostringstream out;
        ThrowingBuf throw_log_buf;
        std::ostream throw_log(&throw_log_buf);
        throw_log.exceptions(std::ios::badbit | std::ios::failbit);

        q4::serve_session sess(be, so, in, out, throw_log);
        const int rc = sess.run();
        require(rc == 0, "F12 parallel serve_session survives throwing log stream cleanly");

        std::map<int, int> done_counts;
        std::map<int, int> err_counts;
        std::istringstream lines(out.str());
        std::string line;
        while (std::getline(lines, line)) {
            std::istringstream ls(line);
            std::string kw;
            int rid = -1;
            ls >> kw;
            if (kw == "DONE" && (ls >> rid)) {
                ++done_counts[rid];
            } else if (kw == "ERR" && (ls >> rid)) {
                ++err_counts[rid];
            }
        }
        for (int rid : {10, 11, 12, 13}) {
            require(done_counts[rid] == 1,
                    "F12 rid=" + std::to_string(rid) + " emitted exactly 1 DONE under throwing logger (got " +
                        std::to_string(done_counts[rid]) + ")");
        }
        require(err_counts[10] == 0, "D2 keep=0 accepted without error");
        require(err_counts[11] == 1, "D2 invalid keep=2 refused with ERR + single DONE");
        require(err_counts[12] + err_counts[13] >= 1,
                "D2 injected mid-generation backend fault emitted ERR + single DONE");

        // 3b. Finding 12 & 21: Simultaneous parallel=2 grouped windows MUST assert be.grouped_windows > 0,
        //     STOP cancels ONLY the targeted member while peer finishes cleanly, and cancelled rid reuses immediately!
        {
            q4test::fake_options gfo{};
            gfo.n_vocab = 64u;
            gfo.n_seq_max = 4;
            gfo.mtp = true;
            gfo.verify_window = 4;
            gfo.per_slot_verify = true;
            fake_backend gbe(gfo);

            std::mutex mtx;
            std::condition_variable cv_gate;
            bool held_prompt = false;
            bool release_prompt = false;
            bool saw_grouped = false;
            bool release_verify = false;
            gbe.on_step = [&](int32_t, int64_t len, int64_t) {
                std::unique_lock<std::mutex> lk(mtx);
                if (len == 0 && !held_prompt) {
                    held_prompt = true;
                    cv_gate.notify_all();
                    cv_gate.wait_for(lk, std::chrono::seconds(2), [&]() { return release_prompt; });
                } else if (gbe.grouped_windows >= 1 && !saw_grouped) {
                    saw_grouped = true;
                    cv_gate.notify_all();
                    cv_gate.wait_for(lk, std::chrono::seconds(2), [&]() { return release_verify; });
                }
            };

            q4::serve_options gso{};
            gso.parallel = 2;
            gso.keep_max = 2;
            gso.keep_min = 2;
            gso.end_ids = {};
            gso.draft.mtp = true;
            gso.draft.window = 4;

            InterruptiblePipeIn gpin;
            q4test::pipe_out gpout;
            std::istream gin(&gpin);
            std::ostream gout(&gpout);
            std::ostringstream glog;

            q4::serve_session gsess(gbe, gso, gin, gout, glog);
            int grc = -1;
            std::thread gth([&]() { grc = gsess.run(); });
            auto gth_guard = maya::exec::make_scope_exit([&]() noexcept {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    release_prompt = true;
                    release_verify = true;
                    cv_gate.notify_all();
                }
                gpin.close();
                if (gth.joinable()) gth.join();
            });
            q4test::pipe_out::line gln;
            while (gpout.next(gln)) {
                if (gln.text.rfind("READY ", 0) == 0) break;
            }
            // Hold rid=101 on prompt so rid=102 joins the queue before rid=101 decodes, forcing grouped verify!
            gpin.write("GEN 16 rid=101 10,11,12,13\n");
            {
                std::unique_lock<std::mutex> lk(mtx);
                require(cv_gate.wait_for(lk, std::chrono::seconds(2), [&]() { return held_prompt; }),
                        "F12/F21 barrier reached held_prompt cleanly without timeout");
            }
            gpin.write("GEN 16 rid=102 20,21,22,23\n");
            // Finding 12: Send duplicate live rid=101 (matching the request we will STOP below!)
            // MUST be refused with ERR 101 WITHOUT overwriting live rid=101's cancellation atomic!
            gpin.write("GEN 4 rid=101 50,51,52\n");
            require(gpin.wait_drained(), "F12/F21 reader drained rid=102 and duplicate rid=101");
            {
                std::lock_guard<std::mutex> lk(mtx);
                release_prompt = true;
                cv_gate.notify_all();
            }
            {
                std::unique_lock<std::mutex> lk(mtx);
                require(cv_gate.wait_for(lk, std::chrono::seconds(2), [&]() { return saw_grouped; }),
                        "F12/F21 barrier reached saw_grouped cleanly without timeout");
            }
            // Cancel original rid=101 (the SAME rid that received a duplicate refusal!) while rid=102 continues!
            gpin.write("STOP 101\n");
            require(gpin.wait_drained(), "F12/F21 reader drained STOP 101");
            {
                std::lock_guard<std::mutex> lk(mtx);
                release_verify = true;
                cv_gate.notify_all();
            }
            std::string done101, done102;
            int count101 = 0, count102 = 0, dup_err101 = 0, tok102 = 0;
            std::vector<int32_t> toks102;
            while ((count101 == 0 || count102 == 0) && gpout.next(gln)) {
                if (gln.text.rfind("DONE 101 ", 0) == 0) { ++count101; done101 = gln.text; }
                if (gln.text.rfind("DONE 102 ", 0) == 0) { ++count102; done102 = gln.text; }
                if (gln.text.rfind("ERR 101 ", 0) == 0 && gln.text.find("already running") != std::string::npos) {
                    ++dup_err101;
                }
                if (gln.text.rfind("T 102 ", 0) == 0) {
                    ++tok102;
                    toks102.push_back(std::stoi(gln.text.substr(6)));
                }
            }
            const std::vector<int32_t> expected_102 = q4test::fake_greedy({20, 21, 22, 23}, 64, 16, {});
            require(gbe.grouped_windows > 0,
                    "F12/F21 simultaneous parallel=2 grouped verify actually incremented grouped_windows");
            require(dup_err101 == 1,
                    "F12 duplicate live rid=101 refused with ERR 101 without overwriting live rid=101 cancel token");
            require(count101 == 1 && done101.find("cancel") != std::string::npos,
                    "F12/F21 targeted STOP 101 still cancelled original rid=101 after duplicate rid=101 refusal");
            require(count102 == 1 && done102.find("cancel") == std::string::npos && tok102 == 16 &&
                        toks102 == expected_102,
                    "F08/F12/F21 peer rid=102 completed all 16 exact tokens matching solo ref without invalidation");

            // Immediately reuse cancelled rid=101 with distinct prompt, wait for completion, then QUIT
            // and inspect the FULL flushed transcript via gpout.all()!
            gbe.on_step = nullptr;
            gpin.write("GEN 3 rid=101 14,15,16\n");
            while (gpout.next(gln)) {
                if (gln.text.rfind("DONE 101 ", 0) == 0) break;
            }
            gpin.write("QUIT\n");
            gpin.close();
            gth.join();
            gth_guard.dismiss();
            int total_done101 = 0, total_done102 = 0, reuse101_toks = 0, total_dup_err101 = 0;
            bool saw_first_done101 = false;
            std::string reuse101_line;
            for (const auto &tl : gpout.all()) {
                if (tl.text.rfind("DONE 101 ", 0) == 0) {
                    ++total_done101;
                    if (!saw_first_done101) {
                        saw_first_done101 = true;
                    } else {
                        reuse101_line = tl.text;
                    }
                } else if (tl.text.rfind("DONE 102 ", 0) == 0) {
                    ++total_done102;
                } else if (saw_first_done101 && tl.text.rfind("T 101 ", 0) == 0) {
                    ++reuse101_toks;
                } else if (tl.text.rfind("ERR 101 ", 0) == 0 && tl.text.find("already running") != std::string::npos) {
                    ++total_dup_err101;
                }
            }
            require(grc == 0 && gpout.unflushed().empty() &&
                        total_done101 == 2 && total_done102 == 1 && total_dup_err101 == 1 &&
                        reuse101_toks == 3 && !reuse101_line.empty() &&
                        reuse101_line.find("cancel") == std::string::npos,
                    "F12/F21 full transcript verified: reused rid=101 emitted 3 tokens + clean DONE, exact 2 DONE 101 & 1 DONE 102");
        }

        // 3c. Finding 08 & 21: Real cancellable grouped backend ACTUALLY entering V:3623!
        //     Exercises ALL FOUR grouped-cancellation recovery paths and checks survivor's actual output
        //     tokens, physical seq_len, and subsequent reuse against solo reference:
        //       (1) Certified rollback (BatchCancelledException with RolledBack) -> clean retry, bit-exact tokens & reuse!
        //       (2) Serial plain request_cancelled AFTER A physically advances -> finishes directly WITHOUT re-append!
        //       (3) Interrupted retry (short return ar.n_done < in.n on cancel) -> clean DONE cancel, ZERO ERR shape error!
        //       (4) Failed rollback (BatchCancelledException with Invalidated) -> survivor fails cleanly via ERR + DONE cancel!
        {
            enum class GroupedCancelMode {
                CertifiedRollback,
                RealPluginRoute,
                SerialAdvanceThenCancel,
                ShortReturnOnRetry,
                ShortRetryNoStopFlag,
                ShortRetryFullLogits,
                RolledBackFinalSelectionFailed,
                MismatchedPosBefore,
                NormalShortInitialReturn,
                FailedRollback,
            };
            struct GroupedCancelBackend final : public q4::backend {
                q4test::fake_backend inner;
                GroupedCancelMode    mode = GroupedCancelMode::CertifiedRollback;
                std::mutex           mtx;
                std::condition_variable cv;
                bool                 held_prompt     = false;
                bool                 release_prompt  = false;
                bool                 entered_grouped = false;
                bool                 release_grouped = false;
                int                  grouped_calls   = 0;
                int                  cancel_thrown   = 0;
                int                  retry_appends   = 0;
                int                  clear_calls_after_cancel = 0;
                bool                 fire_cancel_once = true;
                bool                 short_retry_arm  = false;
                int32_t              survivor_seq     = -1;
                int32_t              cancelled_seq    = -1;
                int64_t              retry_check_len  = -1;
                int                  retry_at_pre_len = 0;
                int                  real_plugin_vbatch_entered = 0;
                uint64_t             plugin_inputs    = 0u;
                std::atomic<bool>   *survivor_cancel_ptr = nullptr;

                explicit GroupedCancelBackend(const q4test::fake_options &o) : inner(o) {}
                const q4::backend_info &info() const override { return inner.info(); }
                q4::backend_memory memory() const override { return inner.memory(); }
                q4::backend_counters counters() const override { return inner.counters(); }
                int32_t seq_new() override { return inner.seq_new(); }
                void seq_free(int32_t s) override { inner.seq_free(s); }
                void seq_clear(int32_t s) override {
                    if (cancel_thrown > 0 && s == survivor_seq) ++clear_calls_after_cancel;
                    inner.seq_clear(s);
                }
                void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
                int64_t seq_len(int32_t s) const override { return inner.seq_len(s); }
                bool grouped_verify() const override { return true; }
                q4::append_result append(int32_t s, const q4::seq_input &i, const q4::append_options &o) override {
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        if (inner.seq_len(s) == 0 && !held_prompt) {
                            held_prompt = true;
                            cv.notify_all();
                            cv.wait_for(lk, std::chrono::seconds(2), [&]() { return release_prompt; });
                        }
                    }
                    if (s == survivor_seq && cancel_thrown > 0) {
                        ++retry_appends;
                        if (inner.seq_len(s) == retry_check_len) {
                            ++retry_at_pre_len;
                        }
                        if (mode == GroupedCancelMode::ShortReturnOnRetry && short_retry_arm) {
                            short_retry_arm = false;
                            if (o.cancel) const_cast<std::atomic<bool> *>(o.cancel)->store(true, std::memory_order_relaxed);
                            q4::append_result short_r{};
                            short_r.n_done = (i.n > 1) ? 1 : 0;  // short return WITH stop flag
                            return short_r;
                        }
                        if (mode == GroupedCancelMode::ShortRetryNoStopFlag && short_retry_arm) {
                            short_retry_arm = false;
                            // Finding 08: Return short WITHOUT setting o.cancel!
                            q4::append_result short_r{};
                            short_r.n_done = (i.n > 1) ? 1 : 0;
                            return short_r;
                        }
                        if (mode == GroupedCancelMode::ShortRetryFullLogits && short_retry_arm) {
                            short_retry_arm = false;
                            // Finding 08/21: Decoupled returned-count check! Physically advance inner AND fill
                            // full-shaped logits_out, ONLY returning ar.n_done < i.n!
                            q4::append_result full_r = inner.append(s, i, o);
                            full_r.n_done = (i.n > 1) ? (i.n - 1) : 0;
                            return full_r;
                        }
                    }
                    return inner.append(s, i, o);
                }
                void append_batch(const std::vector<q4::append_entry> &entries) override {
                    ++grouped_calls;
                    if (fire_cancel_once && entries.size() >= 2u) {
                        {
                            std::unique_lock<std::mutex> lk(mtx);
                            entered_grouped = true;
                            cv.notify_all();
                            cv.wait_for(lk, std::chrono::seconds(2), [&]() { return release_grouped; });
                        }
                        bool any_cancelled = false;
                        for (int wait_i = 0; wait_i < 400 && !any_cancelled; ++wait_i) {
                            for (const auto &e : entries) {
                                if (e.opt.cancel && e.opt.cancel->load(std::memory_order_relaxed)) {
                                    any_cancelled = true;
                                    break;
                                }
                            }
                            if (!any_cancelled) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        }
                        if (any_cancelled) {
                            fire_cancel_once = false;
                            ++cancel_thrown;
                            size_t surv_idx = 0u, canc_idx = 1u;
                            for (size_t i = 0; i < entries.size(); ++i) {
                                if (entries[i].opt.cancel && entries[i].opt.cancel->load(std::memory_order_relaxed)) {
                                    canc_idx = i;
                                } else {
                                    surv_idx = i;
                                }
                            }
                            survivor_seq  = entries[surv_idx].seq;
                            cancelled_seq = entries[canc_idx].seq;
                            const int64_t surv_pre = inner.seq_len(survivor_seq);
                            retry_check_len = surv_pre;

                            if (mode == GroupedCancelMode::RealPluginRoute) {
                                // Finding 08/21: Drive the REAL dispatch_plugin_append_batch -> run_verify_batch_mtp
                                // -> BatchCancelledException -> q4_serve route! Order survivor FIRST so survivor
                                // physically advances and rolls back inside run_verify_batch_mtp!
                                std::vector<q4::append_entry> ordered = {entries[surv_idx], entries[canc_idx]};
                                std::atomic<bool> *cptr = const_cast<std::atomic<bool> *>(ordered[1].opt.cancel);
                                if (cptr) cptr->store(false, std::memory_order_relaxed);
                                uint32_t cur_slot = 0u;
                                bool cur_ablate = false;
                                const std::atomic<bool> *cur_cancel = nullptr;
                                const uint64_t rp_tok = maya::exec::allocate_owner_lifetime_token();
                                auto rp_retire = maya::exec::make_scope_exit([&]() noexcept {
                                    maya::exec::retire_local_unusable_owner_token(rp_tok);
                                });
                                maya::exec::PluginBatchOps pops{};
                                pops.owner_token = rp_tok;
                                pops.info = &inner.info();
                                pops.require_seq = [&](int32_t s) { (void) inner.seq_len(s); };
                                pops.get_seq_len = [&](int32_t s) { return inner.seq_len(s); };
                                pops.add_seq_len = [&](int32_t, int64_t) {};
                                pops.invalidate_seq = [&](int32_t s) { inner.seq_clear(s); };
                                pops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &vitems,
                                                        bool auto_rew) {
                                    maya::exec::VerifyBatchCallbacks vcb{};
                                    vcb.owner_token     = rp_tok;
                                    vcb.get_active_slot = [&]() { return cur_slot; };
                                    vcb.get_ablate      = [&]() { return cur_ablate; };
                                    vcb.select_slot     = [&](uint32_t s) { cur_slot = s; };
                                    vcb.set_ablate      = [&](bool a) { cur_ablate = a; };
                                    vcb.get_position    = [&]() { return static_cast<uint32_t>(inner.seq_len(static_cast<int32_t>(cur_slot))); };
                                    vcb.get_cancel_flag = [&]() { return cur_cancel; };
                                    vcb.set_cancel_flag = [&](const std::atomic<bool> *c) { cur_cancel = c; };
                                    vcb.invalidate_slot = [&](uint32_t s) { inner.seq_clear(static_cast<int32_t>(s)); };
                                    vcb.window_keep     = [&](uint32_t kp) { inner.window_keep(static_cast<int32_t>(cur_slot), static_cast<int64_t>(kp)); };
                                    vcb.forward_all     = [&](const uint32_t *toks, uint32_t cnt, bool vw,
                                                              std::vector<float> *l_out, std::vector<int32_t> *a_out) {
                                        if (cur_cancel && cur_cancel->load(std::memory_order_relaxed)) {
                                            throw q4::request_cancelled();
                                        }
                                        std::vector<int32_t> itoks(cnt);
                                        for (uint32_t k = 0; k < cnt; ++k) itoks[k] = static_cast<int32_t>(toks[k]);
                                        q4::seq_input si{static_cast<int64_t>(cnt), itoks.data(), nullptr, nullptr};
                                        q4::append_options ao{};
                                        ao.logits = q4::logits_mode::all;
                                        ao.logits_out = l_out;
                                        ao.verify_window = vw;
                                        ao.cancel = cur_cancel;
                                        (void) inner.append(static_cast<int32_t>(cur_slot), si, ao);
                                        if (a_out && l_out) {
                                            const uint32_t V = inner.info().n_vocab;
                                            a_out->resize(cnt);
                                            for (uint32_t k = 0; k < cnt; ++k) {
                                                (*a_out)[k] = static_cast<int32_t>(
                                                    maya::exec::greedy_argmax_row(l_out->data() + static_cast<size_t>(k) * V, V));
                                            }
                                        }
                                    };
                                    // Clear cancelling entry's flag BEFORE dispatch_plugin_append_batch so preflight
                                    // enters verify_batch -> run_verify_batch_mtp, slot 0 physically advances, and
                                    // slot 1 cancels mid-batch inside run_verify_batch_mtp!
                                    ++real_plugin_vbatch_entered;
                                    auto orig_fwd = vcb.forward_all;
                                    vcb.forward_all = [&, orig_fwd, cptr](const uint32_t *toks, uint32_t cnt, bool vw,
                                                                          std::vector<float> *l_out, std::vector<int32_t> *a_out) {
                                        orig_fwd(toks, cnt, vw, l_out, a_out);
                                        if (cur_slot == vitems[0].slot && cptr) {
                                            cptr->store(true, std::memory_order_relaxed);
                                        }
                                    };
                                    return maya::exec::run_verify_batch_mtp(vitems, inner.info().n_vocab, auto_rew,
                                                                            "real_plugin_route", vcb);
                                };
                                (void) maya::exec::dispatch_plugin_append_batch(ordered, pops, plugin_inputs);
                                return;
                            } else if (mode == GroupedCancelMode::CertifiedRollback ||
                                       mode == GroupedCancelMode::ShortReturnOnRetry ||
                                       mode == GroupedCancelMode::ShortRetryNoStopFlag ||
                                       mode == GroupedCancelMode::ShortRetryFullLogits ||
                                       mode == GroupedCancelMode::RolledBackFinalSelectionFailed) {
                                (void) inner.append(entries[surv_idx].seq, entries[surv_idx].in, entries[surv_idx].opt);
                                inner.window_keep(survivor_seq, surv_pre);
                                if (entries[surv_idx].opt.logits_out) entries[surv_idx].opt.logits_out->clear();
                                if (mode == GroupedCancelMode::ShortReturnOnRetry ||
                                    mode == GroupedCancelMode::ShortRetryNoStopFlag ||
                                    mode == GroupedCancelMode::ShortRetryFullLogits) {
                                    short_retry_arm = true;
                                }
                                std::vector<maya::exec::BatchCancelSlotReport> reps;
                                reps.push_back({static_cast<uint32_t>(survivor_seq), static_cast<uint32_t>(surv_pre),
                                                maya::exec::BatchCancelSlotOutcome::RolledBack});
                                reps.push_back({static_cast<uint32_t>(cancelled_seq), 0u,
                                                maya::exec::BatchCancelSlotOutcome::Untouched});
                                const bool sel_ok = (mode != GroupedCancelMode::RolledBackFinalSelectionFailed);
                                throw maya::exec::BatchCancelledException(std::move(reps), sel_ok);
                            } else if (mode == GroupedCancelMode::MismatchedPosBefore) {
                                // Finding 08: Report claims RolledBack with wrong pos_before (surv_pre + 1 != surv_pre)!
                                (void) inner.append(entries[surv_idx].seq, entries[surv_idx].in, entries[surv_idx].opt);
                                inner.window_keep(survivor_seq, surv_pre);
                                std::vector<maya::exec::BatchCancelSlotReport> reps;
                                reps.push_back({static_cast<uint32_t>(survivor_seq), static_cast<uint32_t>(surv_pre + 1),
                                                maya::exec::BatchCancelSlotOutcome::RolledBack});
                                reps.push_back({static_cast<uint32_t>(cancelled_seq), 0u,
                                                maya::exec::BatchCancelSlotOutcome::Untouched});
                                throw maya::exec::BatchCancelledException(std::move(reps));
                            } else if (mode == GroupedCancelMode::NormalShortInitialReturn) {
                                // Finding 08: Normal return WITHOUT throwing, leaving survivor with short length & empty logits!
                                return;
                            } else if (mode == GroupedCancelMode::SerialAdvanceThenCancel) {
                                (void) inner.append(entries[surv_idx].seq, entries[surv_idx].in, entries[surv_idx].opt);
                                throw q4::request_cancelled();
                            } else {
                                (void) inner.append(entries[surv_idx].seq, entries[surv_idx].in, entries[surv_idx].opt);
                                inner.seq_clear(survivor_seq);  // physically invalidate survivor
                                std::vector<maya::exec::BatchCancelSlotReport> reps;
                                reps.push_back({static_cast<uint32_t>(survivor_seq), static_cast<uint32_t>(surv_pre),
                                                maya::exec::BatchCancelSlotOutcome::Invalidated});
                                reps.push_back({static_cast<uint32_t>(cancelled_seq), 0u,
                                                maya::exec::BatchCancelSlotOutcome::Untouched});
                                throw maya::exec::BatchCancelledException(std::move(reps));
                            }
                        }
                    }
                    inner.append_batch(entries);
                }
                q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
                void rp_free(int32_t id) override { inner.rp_free(id); }
                void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
                int32_t draft(int32_t s, int32_t l, int32_t n, float p, std::vector<int32_t> &o) override {
                    return inner.draft(s, l, n, p, o);
                }
                void window_keep(int32_t s, int64_t l) override { inner.window_keep(s, l); }
                bool state_io() const override { return inner.state_io(); }
                void seq_write(int32_t s, std::vector<uint8_t> &o) const override { inner.seq_write(s, o); }
                void seq_read(int32_t s, const uint8_t *d, size_t n) override { inner.seq_read(s, d, n); }
                void rp_write(int32_t id, std::vector<uint8_t> &o) const override { inner.rp_write(id, o); }
                q4::restore_point rp_read(const uint8_t *d, size_t n) override { return inner.rp_read(d, n); }
            };

            const std::vector<int32_t> surv_prompt = {20, 21, 22, 23};
            const std::vector<int32_t> solo_toks12 = q4test::fake_greedy(surv_prompt, 64, 12, {});
            std::vector<int32_t> reuse_prompt = surv_prompt;
            reuse_prompt.insert(reuse_prompt.end(), solo_toks12.begin(), solo_toks12.end());
            const std::vector<int32_t> solo_reuse4 = q4test::fake_greedy(reuse_prompt, 64, 4, {});
            // Compute exact solo MTP physical seq_len reference on the same fake_backend config (while session is alive).
            int64_t expected_solo_len = -1;
            {
                q4test::fake_options sfo{};
                sfo.n_vocab = 64u;
                sfo.n_seq_max = 4;
                sfo.mtp = true;
                sfo.verify_window = 4;
                sfo.per_slot_verify = true;
                q4test::fake_backend sbe(sfo);
                q4::serve_options sso{};
                sso.parallel = 1;
                sso.keep_max = 1;
                sso.keep_min = 1;
                sso.end_ids = {};
                sso.draft.mtp = true;
                sso.draft.window = 4;
                InterruptiblePipeIn spin;
                q4test::pipe_out spout;
                std::istream sin(&spin);
                std::ostream sout(&spout);
                std::ostringstream slog;
                q4::serve_session ss_solo(sbe, sso, sin, sout, slog);
                std::thread sth([&]() { (void) ss_solo.run(); });
                auto sth_g = maya::exec::make_scope_exit([&]() noexcept {
                    spin.close();
                    if (sth.joinable()) sth.join();
                });
                q4test::pipe_out::line sln;
                while (spout.next(sln)) {
                    if (sln.text.rfind("READY ", 0) == 0) break;
                }
                spin.write("GEN 12 rid=1 20,21,22,23\n");
                while (spout.next(sln)) {
                    if (sln.text.rfind("DONE 1 ", 0) == 0) break;
                }
                expected_solo_len = sbe.seq_len(0);
                spin.write("QUIT\n");
                spin.close();
                sth.join();
                sth_g.dismiss();
            }

            auto run_gc_case = [&](GroupedCancelMode mode) {
                q4test::fake_options cfo{};
                cfo.n_vocab = 64u;
                cfo.n_seq_max = 4;
                cfo.mtp = true;
                cfo.verify_window = 4;
                cfo.per_slot_verify = true;
                GroupedCancelBackend cbe(cfo);
                cbe.mode = mode;

                q4::serve_options cso{};
                cso.parallel = 2;
                cso.keep_max = 2;
                cso.keep_min = 2;
                cso.end_ids = {};
                cso.draft.mtp = true;
                cso.draft.window = 4;

                InterruptiblePipeIn cpin;
                q4test::pipe_out cpout;
                std::istream cin_s(&cpin);
                std::ostream cout_s(&cpout);
                std::ostringstream clog;
                q4::serve_session csess(cbe, cso, cin_s, cout_s, clog);
                int crc = -1;
                std::thread cth([&]() { crc = csess.run(); });
                auto cth_guard = maya::exec::make_scope_exit([&]() noexcept {
                    {
                        std::lock_guard<std::mutex> lk(cbe.mtx);
                        cbe.release_prompt = true;
                        cbe.release_grouped = true;
                        cbe.cv.notify_all();
                    }
                    cpin.close();
                    if (cth.joinable()) cth.join();
                });
                q4test::pipe_out::line cln;
                while (cpout.next(cln)) {
                    if (cln.text.rfind("READY ", 0) == 0) break;
                }
                cpin.write("GEN 12 rid=201 20,21,22,23\n");  // survivor (slot 0)
                {
                    std::unique_lock<std::mutex> lk(cbe.mtx);
                    require(cbe.cv.wait_for(lk, std::chrono::seconds(2), [&]() { return cbe.held_prompt; }),
                            "F08 grouped-cancel held_prompt barrier");
                }
                cpin.write("GEN 12 rid=202 10,11,12,13\n");  // cancelled sibling (slot 1)
                require(cpin.wait_drained(), "F08 grouped-cancel drained rid=202");
                {
                    std::lock_guard<std::mutex> lk(cbe.mtx);
                    cbe.release_prompt = true;
                    cbe.cv.notify_all();
                }
                {
                    std::unique_lock<std::mutex> lk(cbe.mtx);
                    require(cbe.cv.wait_for(lk, std::chrono::seconds(2), [&]() { return cbe.entered_grouped; }),
                            "F08 grouped-cancel entered V:3623 append_batch barrier");
                }
                cpin.write("STOP 202\n");
                require(cpin.wait_drained(), "F08 grouped-cancel drained STOP 202");
                {
                    std::lock_guard<std::mutex> lk(cbe.mtx);
                    cbe.release_grouped = true;
                    cbe.cv.notify_all();
                }

                std::string d201, d202;
                std::vector<int32_t> t201;
                int err201 = 0;
                while ((d201.empty() || d202.empty()) && cpout.next(cln)) {
                    if (cln.text.rfind("T 201 ", 0) == 0) t201.push_back(std::stoi(cln.text.substr(6)));
                    if (cln.text.rfind("ERR 201 ", 0) == 0) ++err201;
                    if (cln.text.rfind("DONE 201 ", 0) == 0) d201 = cln.text;
                    if (cln.text.rfind("DONE 202 ", 0) == 0) d202 = cln.text;
                }
                require(cbe.cancel_thrown == 1 && !d202.empty() && d202.find("cancel") != std::string::npos,
                        "F08 V:3623 cancellation triggered and cancelled rid=202 cleanly");

                if (mode == GroupedCancelMode::CertifiedRollback) {
                    // Finding 40/21(c): Prove q4_serve's catch(BatchCancelledException&) AND
                    // settlement perform ZERO heap allocations under continuous OOM, checking
                    // final allocation counts (not just first seq_len), complete ERR lists, and
                    // exact terminal reasons across BOTH:
                    //   (A) Both 301 & 302 cancelled -> continuous OOM through BOTH DONE emissions;
                    //   (B) 301 cancelled & 302 survives -> continuous OOM through 301 settlement up
                    //       to 302's survivor retry entry, then 302 finishes cleanly with reason="length"!
                    auto extract_done_reason = [](const std::string &done_line) -> std::string {
                        std::istringstream iss(done_line);
                        std::string tok;
                        // Multi-slot DONE format:
                        // DONE <rid> <n_gen> <n_prompt> <prompt_ms> <decode_ms> <finish> ...
                        // (field index 6 is finish reason).
                        int idx = 0;
                        while (iss >> tok) {
                            if (idx == 6) return tok;
                            ++idx;
                        }
                        return {};
                    };
                    q4test::fake_options cfo_oom = cfo;
                    struct OomCatchServeBackend final : public q4::backend {
                        fake_backend inner;
                        bool disarm_on_retry_append = false;
                        std::mutex mtx;
                        std::condition_variable cv;
                        bool held_prompt = false, release_prompt = false;
                        bool entered_grouped = false, release_grouped = false;
                        bool armed_oom = false;
                        int entry_forbidden_hits = -1;
                        int retry_entry_forbidden_hits = -1;
                        OomCatchServeBackend(const q4test::fake_options &fo, bool disarm_retry)
                            : inner(fo), disarm_on_retry_append(disarm_retry) {}
                        const q4::backend_info &info() const override { return inner.info(); }
                        q4::backend_memory memory() const override { return inner.memory(); }
                        q4::backend_counters counters() const override { return inner.counters(); }
                        int32_t seq_new() override { return inner.seq_new(); }
                        void seq_free(int32_t s) override { inner.seq_free(s); }
                        void seq_clear(int32_t s) override { inner.seq_clear(s); }
                        void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
                        int64_t seq_len(int32_t s) const override {
                            auto *self = const_cast<OomCatchServeBackend *>(this);
                            if (self->armed_oom && self->entry_forbidden_hits < 0) {
                                self->entry_forbidden_hits = g_forbidden_new_hits;
                            }
                            return inner.seq_len(s);
                        }
                        bool grouped_verify() const override { return true; }
                        q4::append_result append(int32_t s, const q4::seq_input &in, const q4::append_options &o) override {
                            if (in.n >= 4) {
                                std::unique_lock<std::mutex> lk(mtx);
                                if (!held_prompt) {
                                    held_prompt = true;
                                    cv.notify_all();
                                    cv.wait(lk, [&]() { return release_prompt; });
                                }
                            }
                            if (armed_oom && disarm_on_retry_append && retry_entry_forbidden_hits < 0) {
                                retry_entry_forbidden_hits = g_forbidden_new_hits;
                                g_forbid_new_on_thread     = false;
                            }
                            return inner.append(s, in, o);
                        }
                        void append_batch(const std::vector<q4::append_entry> &entries) override {
                            if (entries.size() == 2u) {
                                std::unique_lock<std::mutex> lk(mtx);
                                if (!entered_grouped) {
                                    entered_grouped = true;
                                    cv.notify_all();
                                    cv.wait(lk, [&]() { return release_grouped; });
                                    const auto &cb = maya::exec::BatchCancelledException::ensure_zero_alloc_base();
                                    std::vector<maya::exec::BatchCancelSlotReport> reps;
                                    reps.reserve(2u);
                                    for (const auto &e : entries) {
                                        reps.push_back({static_cast<uint32_t>(e.seq), 0u,
                                                        maya::exec::BatchCancelSlotOutcome::Untouched});
                                    }
                                    armed_oom              = true;
                                    g_forbidden_new_hits   = 0;
                                    g_forbid_new_on_thread = true;
                                    throw maya::exec::BatchCancelledException(cb, std::move(reps), true);
                                }
                            }
                            inner.append_batch(entries);
                        }
                        q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
                        void rp_free(int32_t id) override { inner.rp_free(id); }
                        void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
                        int32_t draft(int32_t s, int32_t l, int32_t n, float p, std::vector<int32_t> &o) override {
                            return inner.draft(s, l, n, p, o);
                        }
                        void window_keep(int32_t s, int64_t l) override { inner.window_keep(s, l); }
                        bool state_io() const override { return inner.state_io(); }
                        void seq_write(int32_t s, std::vector<uint8_t> &o) const override { inner.seq_write(s, o); }
                        void seq_read(int32_t s, const uint8_t *d, size_t n) override { inner.seq_read(s, d, n); }
                        void rp_write(int32_t id, std::vector<uint8_t> &o) const override { inner.rp_write(id, o); }
                        q4::restore_point rp_read(const uint8_t *d, size_t n) override { return inner.rp_read(d, n); }
                    };
                    struct FixedNoAllocOutBuf final : public std::streambuf {
                        std::mutex mtx;
                        std::condition_variable cv;
                        char buf[32768]{};
                        size_t len = 0u;
                        bool eof = false;
                        int done_301_hits = -1;
                        int done_302_hits = -1;
                        bool disarm_after_both_done = false;
                        std::streamsize xsputn(const char *s, std::streamsize n) override {
                            std::lock_guard<std::mutex> lk(mtx);
                            const size_t avail = sizeof(buf) - len;
                            const size_t take  = std::min<size_t>(avail, static_cast<size_t>(n > 0 ? n : 0));
                            if (take > 0u) {
                                std::memcpy(buf + len, s, take);
                                len += take;
                            }
                            const std::string_view sv(buf, len);
                            if (done_301_hits < 0 && sv.find("DONE 301 ") != std::string_view::npos &&
                                sv.find('\n', sv.find("DONE 301 ")) != std::string_view::npos) {
                                done_301_hits = g_forbidden_new_hits;
                            }
                            if (done_302_hits < 0 && sv.find("DONE 302 ") != std::string_view::npos &&
                                sv.find('\n', sv.find("DONE 302 ")) != std::string_view::npos) {
                                done_302_hits = g_forbidden_new_hits;
                            }
                            if (disarm_after_both_done && done_301_hits >= 0 && done_302_hits >= 0) {
                                g_forbid_new_on_thread = false;
                            }
                            cv.notify_all();
                            return n;
                        }
                        int_type overflow(int_type ch) override {
                            if (ch != traits_type::eof()) {
                                const char c = static_cast<char>(ch);
                                (void) xsputn(&c, 1);
                            }
                            return ch;
                        }
                        int sync() override {
                            std::lock_guard<std::mutex> lk(mtx);
                            cv.notify_all();
                            return 0;
                        }
                        void mark_eof() {
                            std::lock_guard<std::mutex> lk(mtx);
                            eof = true;
                            cv.notify_all();
                        }
                        std::string snapshot() {
                            std::lock_guard<std::mutex> lk(mtx);
                            return std::string(buf, len);
                        }
                        bool wait_contains(const char *sub, int ms = 3000) {
                            std::unique_lock<std::mutex> lk(mtx);
                            return cv.wait_for(lk, std::chrono::milliseconds(ms), [&]() {
                                if (eof) return true;
                                return std::string_view(buf, len).find(sub) != std::string_view::npos;
                            });
                        }
                    };
                    // (A) Both 301 and 302 halted: continuous OOM through BOTH full settlements + DONE lines!
                    {
                        OomCatchServeBackend obe(cfo_oom, /*disarm_retry=*/false);
                        InterruptiblePipeIn opin;
                        FixedNoAllocOutBuf opout;
                        opout.disarm_after_both_done = true;
                        std::istream oin(&opin);
                        std::ostream oout(&opout);
                        std::ostringstream olog;
                        q4::serve_session osess(obe, cso, oin, oout, olog);
                        int orc = -1;
                        int final_thread_hits = -1;
                        std::thread oth([&]() {
                            orc = osess.run();
                            final_thread_hits      = g_forbidden_new_hits;
                            g_forbid_new_on_thread = false;
                            opout.mark_eof();
                        });
                        auto oth_g = maya::exec::make_scope_exit([&]() noexcept {
                            {
                                std::lock_guard<std::mutex> lk(obe.mtx);
                                obe.release_prompt = true; obe.release_grouped = true; obe.cv.notify_all();
                            }
                            opin.close();
                            if (oth.joinable()) oth.join();
                        });
                        (void) opout.wait_contains("READY ");
                        opin.write("GEN 6 rid=301 20,21,22,23\n");
                        {
                            std::unique_lock<std::mutex> lk(obe.mtx);
                            obe.cv.wait_for(lk, std::chrono::seconds(2), [&]() { return obe.held_prompt; });
                        }
                        opin.write("GEN 6 rid=302 10,11,12,13\n");
                        (void) opin.wait_drained();
                        {
                            std::lock_guard<std::mutex> lk(obe.mtx);
                            obe.release_prompt = true; obe.cv.notify_all();
                        }
                        {
                            std::unique_lock<std::mutex> lk(obe.mtx);
                            obe.cv.wait_for(lk, std::chrono::seconds(2), [&]() { return obe.entered_grouped; });
                        }
                        opin.write("STOP 301\nSTOP 302\n");
                        (void) opin.wait_drained();
                        {
                            std::lock_guard<std::mutex> lk(obe.mtx);
                            obe.release_grouped = true; obe.cv.notify_all();
                        }
                        (void) opout.wait_contains("DONE 301 ");
                        (void) opout.wait_contains("DONE 302 ");
                        opin.write("QUIT\n");
                        opin.close();
                        oth.join();
                        oth_g.dismiss();
                        std::string od301, od302;
                        int od301_cnt = 0, od302_cnt = 0;
                        std::vector<std::string> err_lines;
                        {
                            std::istringstream iss(opout.snapshot());
                            std::string line;
                            while (std::getline(iss, line)) {
                                if (line.rfind("ERR ", 0) == 0) err_lines.push_back(line);
                                if (line.rfind("DONE 301 ", 0) == 0) { od301 = line; ++od301_cnt; }
                                if (line.rfind("DONE 302 ", 0) == 0) { od302 = line; ++od302_cnt; }
                            }
                        }
                        require(orc == 0 && obe.entry_forbidden_hits == 0 &&
                                    opout.done_301_hits == 1 && opout.done_302_hits == 2 &&
                                    final_thread_hits == opout.done_302_hits && err_lines.empty() &&
                                    od301_cnt == 1 && extract_done_reason(od301) == "cancel" &&
                                    od302_cnt == 1 && extract_done_reason(od302) == "cancel",
                                "F40/F21(c) q4_serve continuous OOM through both cancelled settlements has 0 catch allocs, triggers 1 clean fallback per slot_end, 0 ERR lines, and exact cancel reasons");
                    }
                    // (B) 301 halted & 302 survives: continuous OOM through handle_batch_cancelled + 301
                    //     settlement up to 302's retry append (0 forbidden allocs), then 302 completes with exact "length"!
                    {
                        OomCatchServeBackend obe(cfo_oom, /*disarm_retry=*/true);
                        InterruptiblePipeIn opin;
                        FixedNoAllocOutBuf opout;
                        std::istream oin(&opin);
                        std::ostream oout(&opout);
                        std::ostringstream olog;
                        q4::serve_session osess(obe, cso, oin, oout, olog);
                        int orc = -1;
                        int final_thread_hits = -1;
                        std::thread oth([&]() {
                            orc = osess.run();
                            final_thread_hits      = g_forbidden_new_hits;
                            g_forbid_new_on_thread = false;
                            opout.mark_eof();
                        });
                        auto oth_g = maya::exec::make_scope_exit([&]() noexcept {
                            {
                                std::lock_guard<std::mutex> lk(obe.mtx);
                                obe.release_prompt = true; obe.release_grouped = true; obe.cv.notify_all();
                            }
                            opin.close();
                            if (oth.joinable()) oth.join();
                        });
                        (void) opout.wait_contains("READY ");
                        opin.write("GEN 6 rid=301 20,21,22,23\n");
                        {
                            std::unique_lock<std::mutex> lk(obe.mtx);
                            obe.cv.wait_for(lk, std::chrono::seconds(2), [&]() { return obe.held_prompt; });
                        }
                        opin.write("GEN 6 rid=302 10,11,12,13\n");
                        (void) opin.wait_drained();
                        {
                            std::lock_guard<std::mutex> lk(obe.mtx);
                            obe.release_prompt = true; obe.cv.notify_all();
                        }
                        {
                            std::unique_lock<std::mutex> lk(obe.mtx);
                            obe.cv.wait_for(lk, std::chrono::seconds(2), [&]() { return obe.entered_grouped; });
                        }
                        opin.write("STOP 301\n");
                        (void) opin.wait_drained();
                        {
                            std::lock_guard<std::mutex> lk(obe.mtx);
                            obe.release_grouped = true; obe.cv.notify_all();
                        }
                        (void) opout.wait_contains("DONE 301 ");
                        (void) opout.wait_contains("DONE 302 ");
                        opin.write("QUIT\n");
                        opin.close();
                        oth.join();
                        oth_g.dismiss();
                        std::string od301, od302;
                        int od301_cnt = 0, od302_cnt = 0;
                        std::vector<std::string> err_lines;
                        {
                            std::istringstream iss(opout.snapshot());
                            std::string line;
                            while (std::getline(iss, line)) {
                                if (line.rfind("ERR ", 0) == 0) err_lines.push_back(line);
                                if (line.rfind("DONE 301 ", 0) == 0) { od301 = line; ++od301_cnt; }
                                if (line.rfind("DONE 302 ", 0) == 0) { od302 = line; ++od302_cnt; }
                            }
                        }
                        require(orc == 0 && obe.entry_forbidden_hits == 0 &&
                                    opout.done_301_hits == 1 &&
                                    obe.retry_entry_forbidden_hits == opout.done_301_hits &&
                                    final_thread_hits == obe.retry_entry_forbidden_hits && err_lines.empty() &&
                                    od301_cnt == 1 && extract_done_reason(od301) == "cancel" &&
                                    od302_cnt == 1 && extract_done_reason(od302) == "length",
                                "F40/F21(c) q4_serve continuous OOM settles cancelled 301 via 1 clean fallback with 0 allocs outside slot_end and lets survivor 302 complete with exact length reason and 0 ERR lines");
                    }

                    // Finding 09 (P1): Server retry MUST refuse Invalidated, absent, contradictory, and
                    // position-mismatched RolledBack outcomes in q4_serve (never retrying them!), while
                    // still retrying a genuine RolledBack(pos_before == pre_len) sibling!
                    for (int bad_kind = 0; bad_kind < 4; ++bad_kind) {
                        struct F09ServeBadReportBackend final : public q4::backend {
                            fake_backend inner;
                            int kind = 0;
                            std::mutex mtx;
                            std::condition_variable cv;
                            bool held_prompt = false, release_prompt = false;
                            bool entered_grouped = false, release_grouped = false;
                            int  retried_bad_slot = 0;
                            int  retried_good_slot = 0;
                            int32_t bad_seq = -1;
                            int32_t good_seq = -1;
                            int64_t good_pre_len = -1;
                            F09ServeBadReportBackend(const q4test::fake_options &fo, int k) : inner(fo), kind(k) {}
                            const q4::backend_info &info() const override { return inner.info(); }
                            q4::backend_memory memory() const override { return inner.memory(); }
                            q4::backend_counters counters() const override { return inner.counters(); }
                            int32_t seq_new() override { return inner.seq_new(); }
                            void seq_free(int32_t s) override { inner.seq_free(s); }
                            void seq_clear(int32_t s) override { inner.seq_clear(s); }
                            void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
                            int64_t seq_len(int32_t s) const override { return inner.seq_len(s); }
                            bool grouped_verify() const override { return true; }
                            q4::append_result append(int32_t s, const q4::seq_input &in, const q4::append_options &o) override {
                                if (in.n >= 4) {
                                    std::unique_lock<std::mutex> lk(mtx);
                                    if (!held_prompt) {
                                        held_prompt = true;
                                        cv.notify_all();
                                        cv.wait(lk, [&]() { return release_prompt; });
                                    }
                                }
                                if (entered_grouped && in.n >= 1) {
                                    if (s == bad_seq) ++retried_bad_slot;
                                    if (s == good_seq && inner.seq_len(s) == good_pre_len) ++retried_good_slot;
                                }
                                return inner.append(s, in, o);
                            }
                            void append_batch(const std::vector<q4::append_entry> &entries) override {
                                if (entries.size() == 2u) {
                                    std::unique_lock<std::mutex> lk(mtx);
                                    if (!entered_grouped) {
                                        entered_grouped = true;
                                        bad_seq  = entries[0].seq;
                                        good_seq = entries[1].seq;
                                        good_pre_len = inner.seq_len(good_seq);
                                        cv.notify_all();
                                        cv.wait(lk, [&]() { return release_grouped; });
                                        const uint32_t b_len = static_cast<uint32_t>(inner.seq_len(bad_seq));
                                        const uint32_t g_len = static_cast<uint32_t>(inner.seq_len(good_seq));
                                        const auto &cb = maya::exec::BatchCancelledException::ensure_zero_alloc_base();
                                        std::vector<maya::exec::BatchCancelSlotReport> reps;
                                        if (kind == 0) {
                                            // Invalidated bad_seq
                                            reps.push_back({static_cast<uint32_t>(bad_seq), b_len,
                                                            maya::exec::BatchCancelSlotOutcome::Invalidated});
                                            reps.push_back({static_cast<uint32_t>(good_seq), g_len,
                                                            maya::exec::BatchCancelSlotOutcome::RolledBack});
                                        } else if (kind == 1) {
                                            // Absent bad_seq
                                            reps.push_back({static_cast<uint32_t>(good_seq), g_len,
                                                            maya::exec::BatchCancelSlotOutcome::RolledBack});
                                        } else if (kind == 2) {
                                            // Contradictory duplicate reports for bad_seq
                                            reps.push_back({static_cast<uint32_t>(bad_seq), b_len,
                                                            maya::exec::BatchCancelSlotOutcome::RolledBack});
                                            reps.push_back({static_cast<uint32_t>(bad_seq), b_len,
                                                            maya::exec::BatchCancelSlotOutcome::Invalidated});
                                            reps.push_back({static_cast<uint32_t>(good_seq), g_len,
                                                            maya::exec::BatchCancelSlotOutcome::RolledBack});
                                        } else {
                                            // Position-mismatched RolledBack for bad_seq (b_len - 1 != b_len)
                                            reps.push_back({static_cast<uint32_t>(bad_seq),
                                                            b_len > 0u ? (b_len - 1u) : 1u,
                                                            maya::exec::BatchCancelSlotOutcome::RolledBack});
                                            reps.push_back({static_cast<uint32_t>(good_seq), g_len,
                                                            maya::exec::BatchCancelSlotOutcome::RolledBack});
                                        }
                                        throw maya::exec::BatchCancelledException(cb, std::move(reps), true);
                                    }
                                }
                                inner.append_batch(entries);
                            }
                            q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
                            void rp_free(int32_t id) override { inner.rp_free(id); }
                            void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
                            int32_t draft(int32_t s, int32_t l, int32_t n, float p, std::vector<int32_t> &o) override {
                                return inner.draft(s, l, n, p, o);
                            }
                            void window_keep(int32_t s, int64_t l) override { inner.window_keep(s, l); }
                            bool state_io() const override { return inner.state_io(); }
                            void seq_write(int32_t s, std::vector<uint8_t> &o) const override { inner.seq_write(s, o); }
                            void seq_read(int32_t s, const uint8_t *d, size_t n) override { inner.seq_read(s, d, n); }
                            void rp_write(int32_t id, std::vector<uint8_t> &o) const override { inner.rp_write(id, o); }
                            q4::restore_point rp_read(const uint8_t *d, size_t n) override { return inner.rp_read(d, n); }
                        };
                        F09ServeBadReportBackend sbe(cfo, bad_kind);
                        InterruptiblePipeIn spin;
                        q4test::pipe_out spout;
                        std::istream sin(&spin);
                        std::ostream sout(&spout);
                        std::ostringstream slog;
                        q4::serve_session ssess(sbe, cso, sin, sout, slog);
                        int src = -1;
                        std::thread sth([&]() { src = ssess.run(); });
                        auto sth_g = maya::exec::make_scope_exit([&]() noexcept {
                            {
                                std::lock_guard<std::mutex> lk(sbe.mtx);
                                sbe.release_prompt = true; sbe.release_grouped = true; sbe.cv.notify_all();
                            }
                            spin.close();
                            if (sth.joinable()) sth.join();
                        });
                        q4test::pipe_out::line sln;
                        while (spout.next(sln)) { if (sln.text.rfind("READY ", 0) == 0) break; }
                        spin.write("GEN 6 rid=401 20,21,22,23\n");
                        {
                            std::unique_lock<std::mutex> lk(sbe.mtx);
                            sbe.cv.wait_for(lk, std::chrono::seconds(2), [&]() { return sbe.held_prompt; });
                        }
                        spin.write("GEN 6 rid=402 10,11,12,13\n");
                        (void) spin.wait_drained();
                        {
                            std::lock_guard<std::mutex> lk(sbe.mtx);
                            sbe.release_prompt = true; sbe.cv.notify_all();
                        }
                        {
                            std::unique_lock<std::mutex> lk(sbe.mtx);
                            sbe.cv.wait_for(lk, std::chrono::seconds(2), [&]() { return sbe.entered_grouped; });
                        }
                        // Note: neither rid=401 nor rid=402 is stopped by client, so q4_serve attempts
                        // survivor retry for BOTH; bad_seq (401) MUST NOT be retried and MUST emit ERR+DONE cancel,
                        // while good_seq (402) MUST retry and succeed!
                        {
                            std::lock_guard<std::mutex> lk(sbe.mtx);
                            sbe.release_grouped = true; sbe.cv.notify_all();
                        }
                        int d401_cnt = 0, d402_cnt = 0;
                        std::vector<std::string> err401_list, err402_list, other_errs;
                        std::string d401, d402;
                        auto rec_serve_line = [&](const std::string &txt) {
                            if (txt.rfind("ERR 401 ", 0) == 0) err401_list.push_back(txt);
                            else if (txt.rfind("ERR 402 ", 0) == 0) err402_list.push_back(txt);
                            else if (txt.rfind("ERR ", 0) == 0) other_errs.push_back(txt);
                            if (txt.rfind("DONE 401 ", 0) == 0) { d401 = txt; ++d401_cnt; }
                            if (txt.rfind("DONE 402 ", 0) == 0) { d402 = txt; ++d402_cnt; }
                        };
                        while ((d401_cnt == 0 || d402_cnt == 0) && spout.next(sln)) {
                            rec_serve_line(sln.text);
                        }
                        spin.write("QUIT\n");
                        spin.close();
                        sth.join();
                        sth_g.dismiss();
                        while (spout.next(sln)) {
                            rec_serve_line(sln.text);
                        }
                        require(src == 0 && sbe.retried_bad_slot == 0 && sbe.retried_good_slot == 1 &&
                                    err401_list.size() == 1u &&
                                    err401_list[0].find("grouped verify cancelled without confirmed rollback") != std::string::npos &&
                                    err402_list.empty() && other_errs.empty() &&
                                    d401_cnt == 1 && extract_done_reason(d401) == "cancel" &&
                                    d402_cnt == 1 && extract_done_reason(d402) == "length",
                                "F09/F21(c) q4_serve refuses retry on Invalidated/absent/contradictory/pos-mismatched owner with exact ERR and terminal reasons");
                    }
                }

                if (mode == GroupedCancelMode::CertifiedRollback ||
                    mode == GroupedCancelMode::RealPluginRoute ||
                    mode == GroupedCancelMode::SerialAdvanceThenCancel) {
                    const int64_t phys_len = cbe.seq_len(cbe.survivor_seq);
                    require(err201 == 0 && d201.find("cancel") == std::string::npos &&
                                t201 == solo_toks12 && expected_solo_len > 0 && phys_len == expected_solo_len,
                            "F08 survivor tokens and physical seq_len match solo ref bit-for-bit");
                    if (mode == GroupedCancelMode::SerialAdvanceThenCancel) {
                        require(cbe.retry_at_pre_len == 0,
                                "F08 serial-advanced survivor finished directly WITHOUT duplicate re-append");
                    } else {
                        require(cbe.retry_at_pre_len == 1 &&
                                    (mode != GroupedCancelMode::RealPluginRoute || cbe.real_plugin_vbatch_entered == 1),
                                "F08 certified rolled-back survivor retried exactly once");
                    }
                    // Subsequent turn reuse on survivor's prompt+output MUST reuse prefix (avoiding full re-prefill)
                    // and match solo ref bit-for-bit!
                    const int64_t inputs_before_reuse = cbe.counters().inputs;
                    std::string reuse_cmd = "GEN 4 rid=203 ";
                    for (size_t i = 0; i < reuse_prompt.size(); ++i) {
                        if (i) reuse_cmd.push_back(',');
                        reuse_cmd += std::to_string(reuse_prompt[i]);
                    }
                    reuse_cmd.push_back('\n');
                    cpin.write(reuse_cmd);
                    std::vector<int32_t> t203;
                    std::string d203;
                    while (d203.empty() && cpout.next(cln)) {
                        if (cln.text.rfind("T 203 ", 0) == 0) t203.push_back(std::stoi(cln.text.substr(6)));
                        if (cln.text.rfind("DONE 203 ", 0) == 0) d203 = cln.text;
                    }
                    const int64_t reuse_inputs_delta = cbe.counters().inputs - inputs_before_reuse;
                    require(t203 == solo_reuse4 && d203.find("cancel") == std::string::npos &&
                                reuse_inputs_delta < static_cast<int64_t>(reuse_prompt.size()),
                            "F08/F21 subsequent turn reuse on surviving sequence proves prefix reuse and matches solo ref");
                } else if (mode == GroupedCancelMode::ShortReturnOnRetry) {
                    require(err201 == 0 && d201.find("cancel") != std::string::npos,
                            "F08 short-returning cancelled retry settles cleanly as DONE cancel with zero shape ERR");
                } else if (mode == GroupedCancelMode::ShortRetryNoStopFlag ||
                           mode == GroupedCancelMode::ShortRetryFullLogits) {
                    require(err201 == 1 && d201.find("cancel") != std::string::npos &&
                                cbe.retry_appends == 1 && cbe.clear_calls_after_cancel >= 1,
                            "F08 short retry WITHOUT stop flag (including full-shaped logits) rejected cleanly with ERR + DONE cancel");
                } else if (mode == GroupedCancelMode::RolledBackFinalSelectionFailed) {
                    require(err201 == 1 && d201.find("cancel") != std::string::npos &&
                                cbe.retry_appends == 0 && cbe.clear_calls_after_cancel >= 1,
                            "F08 rolled-back survivor with final_selection_restored=false refuses retry, drops dirty state, and emits ERR + DONE cancel");
                } else if (mode == GroupedCancelMode::MismatchedPosBefore) {
                    require(err201 == 1 && d201.find("cancel") != std::string::npos && cbe.retry_appends == 0,
                            "F08 mismatched pos_before on RolledBack report refuses retry and emits ERR + DONE cancel");
                } else if (mode == GroupedCancelMode::NormalShortInitialReturn) {
                    require(err201 == 1 && d201.find("cancel") != std::string::npos &&
                                cbe.retry_appends == 0 && cbe.clear_calls_after_cancel >= 1,
                            "F08 normal short initial serial fallback caught by unified completion check with ERR + DONE cancel");
                } else {
                    require(err201 == 1 && d201.find("cancel") != std::string::npos &&
                                cbe.retry_appends == 0 && cbe.clear_calls_after_cancel >= 1,
                            "F08 failed-rollback survivor does NOT retry and fails cleanly with ERR + DONE cancel and cleanup");
                }
                cpin.write("QUIT\n");
                cpin.close();
                cth.join();
                cth_guard.dismiss();
                require(crc == 0, "F08 grouped-cancel session exited cleanly");
            };

            run_gc_case(GroupedCancelMode::CertifiedRollback);
            run_gc_case(GroupedCancelMode::RealPluginRoute);
            run_gc_case(GroupedCancelMode::SerialAdvanceThenCancel);
            run_gc_case(GroupedCancelMode::ShortReturnOnRetry);
            run_gc_case(GroupedCancelMode::ShortRetryNoStopFlag);
            run_gc_case(GroupedCancelMode::ShortRetryFullLogits);
            run_gc_case(GroupedCancelMode::RolledBackFinalSelectionFailed);
            run_gc_case(GroupedCancelMode::MismatchedPosBefore);
            run_gc_case(GroupedCancelMode::NormalShortInitialReturn);
            run_gc_case(GroupedCancelMode::FailedRollback);
        }
    }

    // 4. Finding 12: immediate rid reuse + throwing be.counters() + broken output channel -> session failure (rc==1)!
    {
        // 4a. Immediate rid reuse (rid=7 runs twice back-to-back after completion) + STOP cancellation!
        q4test::fake_options fo{};
        fo.n_vocab = 64u;
        fo.n_seq_max = 4;
        fake_backend be(fo);
        q4::serve_options so{};
        so.parallel = 2;
        so.end_ids = {1};

        InterruptiblePipeIn pin;
        q4test::pipe_out pout;
        std::istream in(&pin);
        std::ostream out(&pout);
        std::ostringstream log;

        q4::serve_session sess(be, so, in, out, log);
        int rc = -1;
        std::thread th([&]() { rc = sess.run(); });
        auto th_guard = maya::exec::make_scope_exit([&]() noexcept {
            pin.close();
            if (th.joinable()) th.join();
        });
        q4test::pipe_out::line ln;
        while (pout.next(ln)) {
            if (ln.text.rfind("READY ", 0) == 0) break;
        }
        pin.write("GEN 2 rid=7 10,11,12\n");
        int dones_7 = 0;
        while (pout.next(ln)) {
            if (ln.text.rfind("DONE 7 ", 0) == 0) { ++dones_7; break; }
        }
        // Immediately reuse rid=7!
        pin.write("GEN 2 rid=7 14,15,16\n");
        while (pout.next(ln)) {
            if (ln.text.rfind("DONE 7 ", 0) == 0) { ++dones_7; break; }
        }
        pin.write("QUIT\n");
        pin.close();
        th.join();
        th_guard.dismiss();
        require(rc == 0 && dones_7 == 2, "F12 immediate rid reuse retires and completes both requests cleanly");

        // 4b. Throwing be.counters() during admission/completion emits ERR+DONE and retires rid cleanly!
        struct BadCountersBackend final : public q4::backend {
            fake_backend inner;
            mutable int calls = 0;
            explicit BadCountersBackend(const q4test::fake_options &o) : inner(o) {}
            const q4::backend_info &info() const override { return inner.info(); }
            q4::backend_memory memory() const override { return inner.memory(); }
            q4::backend_counters counters() const override {
                if (++calls == 1) throw q4::error("injected counters fault on admission");
                return inner.counters();
            }
            int32_t seq_new() override { return inner.seq_new(); }
            void seq_free(int32_t s) override { inner.seq_free(s); }
            void seq_clear(int32_t s) override { inner.seq_clear(s); }
            void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
            int64_t seq_len(int32_t s) const override { return inner.seq_len(s); }
            q4::append_result append(int32_t s, const q4::seq_input &i, const q4::append_options &o) override {
                return inner.append(s, i, o);
            }
            q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
            void rp_free(int32_t id) override { inner.rp_free(id); }
            void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
        };
        BadCountersBackend bad_be(fo);
        std::istringstream in_c("GEN 2 rid=21 10,11,12\nGEN 2 rid=22 10,11,12\nQUIT\n");
        std::ostringstream out_c, log_c;
        q4::serve_session sess_c(bad_be, so, in_c, out_c, log_c);
        const int rc_c = sess_c.run();
        require(rc_c == 0, "F12 serve_session survives throwing be.counters() on admission");
        const std::string oc = out_c.str();
        require(oc.find("ERR 21 ") != std::string::npos && oc.find("DONE 21 ") != std::string::npos &&
                    oc.find("DONE 22 ") != std::string::npos,
                "F12 throwing be.counters() emits ERR+DONE for rid=21 and continues to serve rid=22");

        // 4c. Finding 12/21: throwing be.grouped_verify() capability query ACTUALLY entered via concurrent barrier
        //     (proving grouped_verify_calls > 0), with exact terminal counts for rid=51 and rid=52!
        {
            struct BadGroupedVerifyBackend final : public q4::backend {
                fake_backend inner;
                std::mutex mtx;
                std::condition_variable cv;
                bool held_first = false;
                bool release_first = false;
                std::atomic<int> grouped_verify_calls{0};
                explicit BadGroupedVerifyBackend(const q4test::fake_options &o) : inner(o) {}
                const q4::backend_info &info() const override { return inner.info(); }
                q4::backend_memory memory() const override { return inner.memory(); }
                q4::backend_counters counters() const override { return inner.counters(); }
                int32_t seq_new() override { return inner.seq_new(); }
                void seq_free(int32_t s) override { inner.seq_free(s); }
                void seq_clear(int32_t s) override { inner.seq_clear(s); }
                void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
                int64_t seq_len(int32_t s) const override { return inner.seq_len(s); }
                q4::append_result append(int32_t s, const q4::seq_input &i, const q4::append_options &o) override {
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        if (inner.seq_len(s) == 0 && !held_first) {
                            held_first = true;
                            cv.notify_all();
                            cv.wait_for(lk, std::chrono::seconds(2), [&]() { return release_first; });
                        }
                    }
                    return inner.append(s, i, o);
                }
                q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
                void rp_free(int32_t id) override { inner.rp_free(id); }
                void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
                bool grouped_verify() const override {
                    const_cast<std::atomic<int> &>(grouped_verify_calls).fetch_add(1, std::memory_order_relaxed);
                    throw q4::error("injected grouped_verify() fault");
                }
                int32_t draft(int32_t s, int32_t l, int32_t n, float p, std::vector<int32_t> &o) override {
                    return inner.draft(s, l, n, p, o);
                }
                void window_keep(int32_t s, int64_t l) override { inner.window_keep(s, l); }
            };
            q4test::fake_options bfo = fo;
            bfo.mtp = true;
            bfo.verify_window = 4;
            bfo.per_slot_verify = true;
            BadGroupedVerifyBackend bgv_be(bfo);
            q4::serve_options bso = so;
            bso.draft.mtp = true;
            bso.draft.window = 4;
            InterruptiblePipeIn bpin;
            std::istream in_gv(&bpin);
            std::ostringstream out_gv, log_gv;
            q4::serve_session sess_gv(bgv_be, bso, in_gv, out_gv, log_gv);
            int rc_gv = -1;
            std::thread bth([&]() { rc_gv = sess_gv.run(); });
            auto bth_guard = maya::exec::make_scope_exit([&]() noexcept {
                {
                    std::lock_guard<std::mutex> lk(bgv_be.mtx);
                    bgv_be.release_first = true;
                    bgv_be.cv.notify_all();
                }
                bpin.close();
                if (bth.joinable()) bth.join();
            });
            bpin.write("GEN 4 rid=51 10,11,12\n");
            {
                std::unique_lock<std::mutex> lk(bgv_be.mtx);
                require(bgv_be.cv.wait_for(lk, std::chrono::seconds(2), [&]() { return bgv_be.held_first; }),
                        "F12/F21 BadGroupedVerifyBackend held rid=51 barrier");
            }
            bpin.write("GEN 4 rid=52 20,21,22\n");
            require(bpin.wait_drained(), "F12/F21 BadGroupedVerifyBackend drained rid=52");
            {
                std::lock_guard<std::mutex> lk(bgv_be.mtx);
                bgv_be.release_first = true;
                bgv_be.cv.notify_all();
            }
            // Wait briefly for both to reach grouped_verify() then send QUIT!
            for (int i = 0; i < 400 && bgv_be.grouped_verify_calls.load(std::memory_order_relaxed) == 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            bpin.write("QUIT\n");
            bpin.close();
            bth.join();
            bth_guard.dismiss();
            const std::string ogv = out_gv.str();
            int done51 = 0, done52 = 0, err51 = 0, err52 = 0;
            std::istringstream ls(ogv);
            std::string ln;
            while (std::getline(ls, ln)) {
                if (ln.rfind("DONE 51 ", 0) == 0) ++done51;
                if (ln.rfind("DONE 52 ", 0) == 0) ++done52;
                if (ln.rfind("ERR 51 ", 0) == 0) ++err51;
                if (ln.rfind("ERR 52 ", 0) == 0) ++err52;
            }
            require(rc_gv == 0 && bgv_be.grouped_verify_calls.load() > 0 &&
                        done51 == 1 && done52 == 1 && err51 == 1 && err52 == 1,
                    "F12/F21 throwing be.grouped_verify() verified entered with exact single ERR+DONE per owner");
        }

        // 4d. Finding 12: Broken output channel while input stays OPEN!
        //     Part 1: Explicit InterruptibleStreamBuf (interrupt_read wakes underflow without closing input)
        //             plus non-cooperating streambuf strict-mode refusal and wake/Windows unit checks;
        //     Part 2 (POSIX): Real OS pipe() redirected onto STDIN_FILENO AND real non-stdin FIFO
        //             std::ifstream with write-end kept OPEN until AFTER sess.run() returns rc==1!
        {
            struct FailingAfterReadyBuf final : std::streambuf {
                std::atomic<bool> *broke_flag = nullptr;
                int flushes = 0;
                int_type overflow(int_type c) override {
                    if (flushes >= 1) {
                        if (broke_flag) broke_flag->store(true, std::memory_order_release);
                        throw std::runtime_error("broken stdout pipe");
                    }
                    return traits_type::not_eof(c);
                }
                std::streamsize xsputn(const char *, std::streamsize n) override {
                    if (flushes >= 1) {
                        if (broke_flag) broke_flag->store(true, std::memory_order_release);
                        throw std::runtime_error("broken stdout pipe");
                    }
                    return n;
                }
                int sync() override {
                    if (++flushes >= 2) {
                        if (broke_flag) broke_flag->store(true, std::memory_order_release);
                        throw std::runtime_error("broken stdout pipe on flush");
                    }
                    return 0;
                }
            };

            // Part 1: Explicit InterruptibleStreamBuf stays OPEN until AFTER sess.run() returns rc==1!
            //         Verifies ZERO concurrent pubsync() calls and explicit interrupt_read() wake!
            {
                std::atomic<bool> out_broke{false};
                std::atomic<bool> sess_done{false};
                int rc_b = -1;
                FailingAfterReadyBuf fail_out_buf;
                fail_out_buf.broke_flag = &out_broke;
                std::ostream fail_out(&fail_out_buf);
                fail_out.exceptions(std::ios::badbit | std::ios::failbit);
                InterruptiblePipeIn ipin;
                std::istream bin(&ipin);
                std::ostringstream log_b;
                q4::serve_session sess_b(be, so, bin, fail_out, log_b);
                std::thread sth([&]() {
                    rc_b = sess_b.run();
                    sess_done.store(true, std::memory_order_release);
                });
                auto sth_guard = maya::exec::make_scope_exit([&]() noexcept {
                    ipin.close();
                    if (sth.joinable()) sth.join();
                });
                ipin.write("GEN 2 rid=31 10,11,12\n");
                for (int i = 0; i < 600 && !sess_done.load(std::memory_order_acquire); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                const bool finished_while_open = sess_done.load(std::memory_order_acquire);
                require(finished_while_open,
                        "F12 broken output exits and joins reader via InterruptibleStreamBuf while input stays OPEN");
                sth.join();
                sth_guard.dismiss();
                ipin.close();
                require(rc_b == 1 && out_broke.load() && ipin.sync_calls.load() == 0,
                        "F12 InterruptibleStreamBuf returns rc==1 with ZERO concurrent pubsync() calls");
            }

            // Part 1b: Default-mode fail-closed refusal of open uncooperative custom std::streambuf
            //          (NO env var, NO QUIT preloaded, writer open -> returns rc==1 BEFORE spawning rd!),
            //          plus FiniteStreamBuf default-mode acceptance and null-rdbuf refusal!
            {
                struct NonCooperatingBuf final : std::streambuf {
                    std::atomic<int> sync_calls{0};
                    std::atomic<int> underflow_calls{0};
                    std::mutex m;
                    std::condition_variable cv;
                    std::string buf;
                    std::string cur;
                    bool closed = false;
                    void close() {
                        std::lock_guard<std::mutex> lk(m);
                        closed = true;
                        cv.notify_all();
                    }
                    int sync() override {
                        sync_calls.fetch_add(1, std::memory_order_relaxed);
                        return 0;
                    }
                    int_type underflow() override {
                        underflow_calls.fetch_add(1, std::memory_order_relaxed);
                        std::unique_lock<std::mutex> lk(m);
                        cv.wait(lk, [&]() { return !buf.empty() || closed; });
                        if (buf.empty()) return traits_type::eof();
                        cur.clear();
                        cur.swap(buf);
                        setg(cur.data(), cur.data(), cur.data() + cur.size());
                        return traits_type::to_int_type(*gptr());
                    }
                };
                // Null streambuf refused cleanly BEFORE spawning rd!
                {
                    std::istream null_in(nullptr);
                    std::ostringstream ok_out, ok_log;
                    q4::serve_session s_null(be, so, null_in, ok_out, ok_log);
                    require(s_null.run() == 1, "F12 null-rdbuf istream rejected cleanly before spawning reader");
                }
                // Finding 12: Default-mode open non-cooperating custom streambuf (NO QUIT, writer stays OPEN!)
                // MUST be refused BEFORE spawning rd (never enters blocking uninterruptible getline)!
                {
                    NonCooperatingBuf default_ncb;
                    std::istream din(&default_ncb);
                    std::ostringstream dout, dlog;
                    q4::serve_session dsess(be, so, din, dout, dlog);
                    const int drc = dsess.run();
                    require(drc == 1 && default_ncb.underflow_calls.load() == 0 && default_ncb.sync_calls.load() == 0,
                            "F12 default-mode refuses open uncooperative custom streambuf before spawning reader");
                }
                // Finding 12 & 48: Explicit FiniteStreamBuf adapter is final, non-copyable/non-movable,
                // guards seekoff against signed addition overflow BEFORE adding, and works cleanly in default mode!
                {
                    static_assert(std::is_final_v<maya::exec::FiniteStreamBuf>, "F48 FiniteStreamBuf must be final");
                    static_assert(!std::is_copy_constructible_v<maya::exec::FiniteStreamBuf>, "F48 FiniteStreamBuf non-copyable");
                    static_assert(!std::is_copy_assignable_v<maya::exec::FiniteStreamBuf>, "F48 FiniteStreamBuf non-copy-assignable");
                    static_assert(!std::is_move_constructible_v<maya::exec::FiniteStreamBuf>, "F48 FiniteStreamBuf non-movable");
                    static_assert(!std::is_move_assignable_v<maya::exec::FiniteStreamBuf>, "F48 FiniteStreamBuf non-move-assignable");
                    static_assert(std::is_final_v<maya::exec::DescriptorStreamBuf>, "F48 DescriptorStreamBuf must be final");
                    static_assert(!std::is_copy_constructible_v<maya::exec::DescriptorStreamBuf>, "F48 DescriptorStreamBuf non-copyable");
                    static_assert(!std::is_move_constructible_v<maya::exec::DescriptorStreamBuf>, "F48 DescriptorStreamBuf non-movable");

                    maya::exec::FiniteStreamBuf fsb("GEN 2 rid=61 10,11,12\nQUIT\n");
                    const auto bad_max = fsb.pubseekoff(std::numeric_limits<std::streamoff>::max(),
                                                        std::ios_base::end, std::ios_base::in);
                    const auto bad_min = fsb.pubseekoff(std::numeric_limits<std::streamoff>::min(),
                                                        std::ios_base::beg, std::ios_base::in);
                    const auto bad_cur = fsb.pubseekoff(std::numeric_limits<std::streamoff>::max(),
                                                        std::ios_base::cur, std::ios_base::in);
                    const auto ok_pos  = fsb.pubseekoff(0, std::ios_base::cur, std::ios_base::in);
                    require(bad_max == std::streampos(-1) && bad_min == std::streampos(-1) &&
                                bad_cur == std::streampos(-1) && ok_pos == std::streampos(0),
                            "F48 FiniteStreamBuf::seekoff guards extreme signed overflow without UB and preserves cursor");

                    std::istream fin(&fsb);
                    std::ostringstream fout, flog;
                    q4::serve_session fsess(be, so, fin, fout, flog);
                    const int frc = fsess.run();
                    require(frc == 0 && fout.str().find("DONE 61 ") != std::string::npos,
                            "F12 FiniteStreamBuf runs cleanly in default mode");
                }

                // Finding 12: Exact runtime type check rejects blocking DERIVED std::stringbuf and
                // blocking DERIVED std::filebuf BEFORE spawning reader, AND strict env var parsing
                // rejects "false", "true", "2", "0" for Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF!
                {
                    struct BlockingDerivedStringBuf final : std::stringbuf {
                        std::atomic<int> underflow_calls{0};
                        int_type underflow() override {
                            underflow_calls.fetch_add(1, std::memory_order_relaxed);
                            return traits_type::eof();
                        }
                    };
                    struct BlockingDerivedFileBuf final : std::filebuf {
                        std::atomic<int> underflow_calls{0};
                        int_type underflow() override {
                            underflow_calls.fetch_add(1, std::memory_order_relaxed);
                            return traits_type::eof();
                        }
                    };
                    BlockingDerivedStringBuf bdsb;
                    std::istream dsin(&bdsb);
                    std::ostringstream dsout, dslog;
                    q4::serve_session dssess(be, so, dsin, dsout, dslog);
                    const int dsrc = dssess.run();
                    require(dsrc == 1 && bdsb.underflow_calls.load() == 0,
                            "F12 blocking derived std::stringbuf rejected by exact runtime type before spawning reader");

                    BlockingDerivedFileBuf bdfb;
                    std::istream dfin(&bdfb);
                    std::ostringstream dfout, dflog;
                    q4::serve_session dfsess(be, so, dfin, dfout, dflog);
                    const int dfrc = dfsess.run();
                    require(dfrc == 1 && bdfb.underflow_calls.load() == 0,
                            "F12 blocking derived std::filebuf rejected by exact runtime type before spawning reader");

#if !defined(_WIN32)
                    const char *old_env = std::getenv("Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF");
                    const bool had_old  = (old_env != nullptr);
                    const std::string old_val = had_old ? std::string(old_env) : std::string();
                    auto restore_env = maya::exec::make_scope_exit([&]() noexcept {
                        if (had_old) ::setenv("Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF", old_val.c_str(), 1);
                        else ::unsetenv("Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF");
                    });
                    bool all_strict_rejected = true;
                    for (const char *bad_v : {"false", "true", "2", "0", ""}) {
                        ::setenv("Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF", bad_v, 1);
                        NonCooperatingBuf ncb_env;
                        std::istream ein(&ncb_env);
                        std::ostringstream eout, elog;
                        q4::serve_session esess(be, so, ein, eout, elog);
                        if (esess.run() != 1 || ncb_env.underflow_calls.load() != 0) {
                            all_strict_rejected = false;
                        }
                    }
                    require(all_strict_rejected,
                            "F12 Q4_SERVE_ALLOW_LEGACY_CUSTOM_BUF accepts ONLY \"1\" (rejects false/true/2/0/empty)");
#endif
                }
                // Wake-write EINTR retry & Windows stdin transport classifier unit checks (Finding 12):
                {
                    int attempts = 0;
                    const auto w1 = maya::exec::write_wake_byte_with_retry(
                        [&](int &err) -> int64_t {
                            if (++attempts < 3) { err = 4; return -1; }  // EINTR twice, then 1 byte written
                            err = 0; return 1;
                        },
                        4, 11, 11);
                    const auto w2 = maya::exec::write_wake_byte_with_retry(
                        [](int &err) -> int64_t { err = 11; return -1; }, 4, 11, 11);
                    const auto w3 = maya::exec::write_wake_byte_with_retry(
                        [](int &err) -> int64_t { err = 9; return -1; }, 4, 11, 11);
                    require(w1 == maya::exec::WakeWriteStatus::Written && attempts == 3 &&
                                w2 == maya::exec::WakeWriteStatus::WouldBlock &&
                                w3 == maya::exec::WakeWriteStatus::Failed,
                            "F12 write_wake_byte_with_retry handles EINTR retries, EAGAIN, and fatal errors");
                    require(maya::exec::classify_win_stdin_mode(true, 0x0003u, false) == maya::exec::WinStdinTransportMode::Pipe &&
                                maya::exec::classify_win_stdin_mode(true, 0x0001u, false) == maya::exec::WinStdinTransportMode::Disk &&
                                maya::exec::classify_win_stdin_mode(true, 0x0002u, true) == maya::exec::WinStdinTransportMode::Console &&
                                maya::exec::classify_win_stdin_mode(true, 0x0002u, false) == maya::exec::WinStdinTransportMode::Unsupported &&
                                maya::exec::classify_win_stdin_mode(true, 0x0000u, false) == maya::exec::WinStdinTransportMode::Unsupported &&
                                maya::exec::classify_win_stdin_mode(false, 0x0003u, false) == maya::exec::WinStdinTransportMode::Unsupported,
                            "F12 classify_win_stdin_mode classifies Pipe, Disk, Console, and rejects Unsupported");
                }
            }

#if !defined(_WIN32)
            // Part 2a (Finding 12): Installing a custom blocking streambuf (blocking showmanyc())
            // onto std::cin.rdbuf(...) MUST be rejected by the same admission rule BEFORE spawning
            // the reader thread or invoking in_avail()/showmanyc()!
            {
                struct BlockingShowmanycBuf final : std::streambuf {
                    std::atomic<int> showmanyc_calls{0};
                    std::atomic<int> underflow_calls{0};
                    std::streamsize showmanyc() override {
                        showmanyc_calls.fetch_add(1, std::memory_order_relaxed);
                        return 0;
                    }
                    int_type underflow() override {
                        underflow_calls.fetch_add(1, std::memory_order_relaxed);
                        return traits_type::eof();
                    }
                };
                BlockingShowmanycBuf replaced_cin_buf;
                std::streambuf *orig_cin_buf = std::cin.rdbuf(&replaced_cin_buf);
                auto restore_cin_buf = maya::exec::make_scope_exit([&]() noexcept {
                    std::cin.rdbuf(orig_cin_buf);
                    std::cin.clear();
                });
                std::atomic<bool> out_broke_rep{false};
                FailingAfterReadyBuf fail_out_rep;
                fail_out_rep.broke_flag = &out_broke_rep;
                std::ostream fout_rep(&fail_out_rep);
                fout_rep.exceptions(std::ios::badbit | std::ios::failbit);
                std::ostringstream log_rep;
                q4::serve_session sess_rep(be, so, std::cin, fout_rep, log_rep);
                const int rc_rep = sess_rep.run();
                require(rc_rep == 1 && !out_broke_rep.load() &&
                            replaced_cin_buf.showmanyc_calls.load() == 0 &&
                            replaced_cin_buf.underflow_calls.load() == 0,
                        "F12 replaced std::cin.rdbuf with blocking showmanyc() rejected cleanly before spawning reader");
            }

            // Part 2: Real OS pipe() redirected onto STDIN_FILENO with write-end kept OPEN!
            {
                int pfd[2] = {-1, -1};
                require(::pipe(pfd) == 0, "F12 POSIX pipe created");
                const int saved_stdin = ::dup(STDIN_FILENO);
                require(saved_stdin >= 0 && ::dup2(pfd[0], STDIN_FILENO) >= 0,
                        "F12 redirected STDIN_FILENO to live POSIX pipe");
                ::close(pfd[0]);
                pfd[0] = -1;
                auto restore_stdin = maya::exec::make_scope_exit([&]() noexcept {
                    if (pfd[1] >= 0) ::close(pfd[1]);
                    if (saved_stdin >= 0) {
                        (void)::dup2(saved_stdin, STDIN_FILENO);
                        ::close(saved_stdin);
                    }
                    std::cin.clear();
                });

                std::atomic<bool> out_broke{false};
                std::atomic<bool> sess_done{false};
                int rc_pipe = -1;
                FailingAfterReadyBuf fail_out_buf;
                fail_out_buf.broke_flag = &out_broke;
                std::ostream fail_out(&fail_out_buf);
                fail_out.exceptions(std::ios::badbit | std::ios::failbit);
                std::ostringstream log_p;
                std::cin.clear();
                q4::serve_session sess_p(be, so, std::cin, fail_out, log_p);
                std::thread sth([&]() {
                    rc_pipe = sess_p.run();
                    sess_done.store(true, std::memory_order_release);
                });
                auto sth_guard = maya::exec::make_scope_exit([&]() noexcept {
                    if (pfd[1] >= 0) {
                        ::close(pfd[1]);
                        pfd[1] = -1;
                    }
                    if (sth.joinable()) sth.join();
                });
                const char cmd[] = "GEN 2 rid=32 10,11,12\n";
                require(::write(pfd[1], cmd, sizeof(cmd) - 1u) == static_cast<ssize_t>(sizeof(cmd) - 1u),
                        "F12 wrote GEN command to live POSIX stdin pipe");
                // Keep pfd[1] OPEN! sess.run() MUST wake poll() via self-pipe, join rd, and return rc==1!
                for (int i = 0; i < 600 && !sess_done.load(std::memory_order_acquire); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                const bool finished_pipe_open = sess_done.load(std::memory_order_acquire);
                require(finished_pipe_open,
                        "F12 broken output exits and joins reader while OS STDIN pipe write-end stays OPEN");
                sth.join();
                sth_guard.dismiss();
                require(rc_pipe == 1 && out_broke.load(),
                        "F12 broken output on open OS STDIN pipe returned rc==1");
            }

            // Part 3 (Findings 12 & 41):
            //   (a) Plain file via DescriptorStreamBuf AND seekable std::ifstream.
            //   (b) Partially consumed DescriptorStreamBuf (prefetched bytes neither dropped nor double-read!).
            //   (c) Bounded initial in_avail() drain with early QUIT before >1 KiB trailing commands.
            //   (d) Non-seekable std::ifstream on POSIX FIFO refused cleanly BEFORE spawning rd (zero UB downcast!).
            //   (e) Open POSIX FIFO via explicit DescriptorStreamBuf with writer kept OPEN (and keeper closed BEFORE join on timeout!).
            {
                ScopedTempDir fd_tmp("maya_p5b_fd41");
                // (a) Plain file via seekable std::ifstream and DescriptorStreamBuf:
                const std::string plain_path = fd_tmp.file("plain.txt");
                {
                    std::ofstream pf(plain_path);
                    pf << "GEN 2 rid=62 10,11,12\nQUIT\n";
                }
                {
                    std::ifstream pfin(plain_path);
                    std::ostringstream pfout, pflog;
                    q4::serve_session pfsess(be, so, pfin, pfout, pflog);
                    require(pfsess.run() == 0 && pfout.str().find("DONE 62 ") != std::string::npos,
                            "F41 seekable plain-file std::ifstream runs cleanly");
                }
                {
                    const int ffd = ::open(plain_path.c_str(), O_RDONLY);
                    require(ffd >= 0, "F41 opened plain file fd");
                    maya::exec::DescriptorStreamBuf dsb(ffd, /*close_on_destruct=*/true);
                    std::istream din(&dsb);
                    std::ostringstream dout, dlog;
                    q4::serve_session dsess(be, so, din, dout, dlog);
                    require(dsess.run() == 0 && dout.str().find("DONE 62 ") != std::string::npos,
                            "F41 plain-file DescriptorStreamBuf runs cleanly");
                }

                // (b) Partially consumed DescriptorStreamBuf: read 1st header line BEFORE serve_session
                //     so 2nd+3rd lines sit prefetched in dsb's buffer -> GEN rid=63 runs EXACTLY ONCE!
                const std::string partial_path = fd_tmp.file("partial.txt");
                {
                    std::ofstream pf(partial_path);
                    pf << "HEADER_LINE\nGEN 2 rid=63 10,11,12\nQUIT\n";
                }
                {
                    const int pfd2 = ::open(partial_path.c_str(), O_RDONLY);
                    require(pfd2 >= 0, "F41 opened partial-read file fd");
                    maya::exec::DescriptorStreamBuf dsb(pfd2, /*close_on_destruct=*/true);
                    std::istream din(&dsb);
                    std::string hdr_line;
                    require(static_cast<bool>(std::getline(din, hdr_line)) && hdr_line == "HEADER_LINE" &&
                                dsb.in_avail() > 0,
                            "F41 prefetched subsequent lines into DescriptorStreamBuf");
                    std::ostringstream dout, dlog;
                    q4::serve_session dsess(be, so, din, dout, dlog);
                    const int prc = dsess.run();
                    const std::string out_s = dout.str();
                    size_t done63_cnt = 0u, pos = 0u;
                    while ((pos = out_s.find("DONE 63 ", pos)) != std::string::npos) {
                        ++done63_cnt;
                        pos += 8u;
                    }
                    require(prc == 0 && done63_cnt == 1u,
                            "F41 partially consumed DescriptorStreamBuf neither drops nor double-reads prefetched bytes");
                }

                // (c) Bounded initial in_avail() drain: QUIT\n followed by >1024 bytes of trailing GEN lines
                //     already prefetched -> reader stops immediately at QUIT and never executes rid=64!
                const std::string drain_path = fd_tmp.file("bounded_drain.txt");
                {
                    std::ofstream pf(drain_path);
                    pf << "PRE\nQUIT\n";
                    for (int k = 0; k < 60; ++k) pf << "GEN 2 rid=64 10,11,12\n";
                }
                {
                    const int dfd = ::open(drain_path.c_str(), O_RDONLY);
                    require(dfd >= 0, "F12 opened bounded-drain file fd");
                    maya::exec::DescriptorStreamBuf dsb(dfd, /*close_on_destruct=*/true);
                    std::istream din(&dsb);
                    std::string pre;
                    require(static_cast<bool>(std::getline(din, pre)) && pre == "PRE" && dsb.in_avail() > 512,
                            "F12 prefetched >512 bytes after QUIT into DescriptorStreamBuf");
                    std::ostringstream dout, dlog;
                    q4::serve_session dsess(be, so, din, dout, dlog);
                    const int drc = dsess.run();
                    require(drc == 0 && dout.str().find("DONE 64 ") == std::string::npos &&
                                dsb.in_avail() > 512,
                            "F12/F21 bounded initial in_avail drain stops at QUIT leaving >512 unconsumed tail bytes in buffer");
                }

                // (d) Non-seekable std::ifstream on POSIX FIFO refused BEFORE spawning rd (zero UB downcast)!
                const std::string fifo_path = fd_tmp.file("serve_in.fifo");
                require(::mkfifo(fifo_path.c_str(), 0600) == 0, "F12/F41 non-stdin POSIX FIFO created");
                int keep_fd = ::open(fifo_path.c_str(), O_RDWR | O_NONBLOCK);
                require(keep_fd >= 0, "F12/F41 opened FIFO keeper fd");
                auto close_keep = maya::exec::make_scope_exit([&]() noexcept {
                    if (keep_fd >= 0) {
                        ::close(keep_fd);
                        keep_fd = -1;
                    }
                });
                {
                    std::ifstream fifo_if(fifo_path);
                    require(fifo_if.is_open(), "F41 opened std::ifstream on non-seekable POSIX FIFO");
                    std::atomic<bool> out_broke_if{false};
                    FailingAfterReadyBuf fail_out_if;
                    fail_out_if.broke_flag = &out_broke_if;
                    std::ostream fout_if(&fail_out_if);
                    fout_if.exceptions(std::ios::badbit | std::ios::failbit);
                    std::ostringstream flog_if;
                    q4::serve_session sess_if(be, so, fifo_if, fout_if, flog_if);
                    const int rc_if = sess_if.run();
                    require(rc_if == 1 && !out_broke_if.load(),
                            "F41 non-seekable std::ifstream on POSIX FIFO refused cleanly BEFORE spawning reader");
                }

                // (e) Open POSIX FIFO via explicit DescriptorStreamBuf with writer kept OPEN!
                //     Closing keeper fd BEFORE joining sth on timeout prevents test hang!
                {
                    const int rfd = ::open(fifo_path.c_str(), O_RDONLY | O_NONBLOCK);
                    require(rfd >= 0, "F41 opened POSIX FIFO read fd for DescriptorStreamBuf");
                    const int fl = ::fcntl(rfd, F_GETFL);
                    if (fl >= 0) (void)::fcntl(rfd, F_SETFL, fl & ~O_NONBLOCK);
                    maya::exec::DescriptorStreamBuf fifo_dsb(rfd, /*close_on_destruct=*/true);
                    std::istream fifo_in(&fifo_dsb);

                    std::atomic<bool> out_broke{false};
                    std::atomic<bool> sess_done{false};
                    int rc_fifo = -1;
                    FailingAfterReadyBuf fail_out_buf;
                    fail_out_buf.broke_flag = &out_broke;
                    std::ostream fail_out(&fail_out_buf);
                    fail_out.exceptions(std::ios::badbit | std::ios::failbit);
                    std::ostringstream log_f;
                    q4::serve_session sess_f(be, so, fifo_in, fail_out, log_f);
                    std::thread sth([&]() {
                        rc_fifo = sess_f.run();
                        sess_done.store(true, std::memory_order_release);
                    });
                    // Finding 21: Always close keeper fd BEFORE joining sth if timeout/failure occurs!
                    auto sth_guard = maya::exec::make_scope_exit([&]() noexcept {
                        if (keep_fd >= 0) {
                            ::close(keep_fd);
                            keep_fd = -1;
                        }
                        if (sth.joinable()) sth.join();
                    });
                    const char fcmd[] = "GEN 2 rid=33 10,11,12\n";
                    require(::write(keep_fd, fcmd, sizeof(fcmd) - 1u) == static_cast<ssize_t>(sizeof(fcmd) - 1u),
                            "F12/F41 wrote GEN command to live POSIX FIFO");
                    for (int i = 0; i < 600 && !sess_done.load(std::memory_order_acquire); ++i) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                    const bool done_while_open = sess_done.load(std::memory_order_acquire);
                    if (!done_while_open && keep_fd >= 0) {
                        ::close(keep_fd);
                        keep_fd = -1;
                    }
                    sth.join();
                    sth_guard.dismiss();
                    require(done_while_open && rc_fifo == 1 && out_broke.load(),
                            "F12/F41 broken output exits and joins reader via DescriptorStreamBuf while FIFO writer stays OPEN");
                }

                // (f) Finding 12 (P1) & 21 (P2): Pointer-checked std::filebuf stdin admission with
                //     INDEPENDENT OS pipe input for every session run!
                //     Compare pre_sync_sb vs post_sync_sb explicitly rather than assuming sync_with_stdio
                //     always swaps pointers, and reject foreign std::filebuf (and derived filebuf subclass)
                //     wrapping a FIFO or distinct descriptor by default even when a trusted pointer is registered!
                {
                    struct DerivedFileBuf final : public std::filebuf {};
                    auto run_cin_on_fresh_pipe = [&](const char *cmd, std::string &out_str) -> int {
                        int pp[2] = {-1, -1};
                        if (::pipe(pp) != 0) return -2;
                        const int saved_in = ::dup(STDIN_FILENO);
                        if (saved_in < 0 || ::dup2(pp[0], STDIN_FILENO) < 0) {
                            ::close(pp[0]); ::close(pp[1]);
                            if (saved_in >= 0) ::close(saved_in);
                            return -3;
                        }
                        ::close(pp[0]); pp[0] = -1;
                        auto restore_fd = maya::exec::make_scope_exit([&]() noexcept {
                            if (pp[1] >= 0) ::close(pp[1]);
                            (void)::dup2(saved_in, STDIN_FILENO);
                            ::close(saved_in);
                            std::cin.clear();
                        });
                        const size_t n = std::strlen(cmd);
                        if (::write(pp[1], cmd, n) != static_cast<ssize_t>(n)) return -4;
                        ::close(pp[1]); pp[1] = -1;
                        std::ostringstream out_s, log_s;
                        q4::serve_session sess(be, so, std::cin, out_s, log_s);
                        const int rc = sess.run();
                        out_str = out_s.str();
                        return rc;
                    };

                    std::filebuf foreign_fb;
                    foreign_fb.open(fifo_path.c_str(), std::ios::in | std::ios::binary);
                    require(foreign_fb.is_open(), "F12 opened foreign std::filebuf on POSIX FIFO");
                    DerivedFileBuf derived_fb;
                    derived_fb.open(fifo_path.c_str(), std::ios::in | std::ios::binary);
                    require(derived_fb.is_open(), "F12 opened derived foreign std::filebuf subclass on POSIX FIFO");

                    std::streambuf *pre_sync_sb = std::cin.rdbuf();
                    std::streambuf *restore_sb  = pre_sync_sb;
                    auto restore_f12_cin = maya::exec::make_scope_exit([&]() noexcept {
                        std::cin.rdbuf(restore_sb);
                        std::cin.clear();
                        q4::register_trusted_std_cin_rdbuf(nullptr);
                    });

                    // Foreign std::filebuf AND derived subclass on std::cin rejected by default!
                    std::cin.rdbuf(&foreign_fb);
                    std::string out_for1;
                    const int rc_foreign = run_cin_on_fresh_pipe("QUIT\n", out_for1);
                    std::cin.rdbuf(&derived_fb);
                    std::string out_der1;
                    const int rc_derived = run_cin_on_fresh_pipe("QUIT\n", out_der1);
                    std::cin.rdbuf(pre_sync_sb);
                    std::cin.clear();
                    require(rc_foreign == 1 && rc_derived == 1,
                            "F12 foreign std::filebuf and derived subclass installed on std::cin.rdbuf() rejected by default");

                    // Now exercise real sync_with_stdio(false) with explicit pointer comparison and
                    // independent OS pipes per run:
                    std::ios::sync_with_stdio(false);
                    std::streambuf *post_sync_sb = std::cin.rdbuf();
                    restore_sb = post_sync_sb;
                    const bool ptr_changed = (post_sync_sb != pre_sync_sb);
                    q4::register_trusted_std_cin_rdbuf(nullptr);
                    std::string out_unreg, out_reg, out_for2;
                    const int rc_unreg = run_cin_on_fresh_pipe("QUIT\n", out_unreg);
                    q4::register_trusted_std_cin_rdbuf(post_sync_sb);
                    const int rc_reg = run_cin_on_fresh_pipe("QUIT\n", out_reg);
                    // Foreign std::filebuf on std::cin STILL rejected even with trusted pointer registered
                    // and independent pipe input!
                    std::cin.rdbuf(&foreign_fb);
                    const int rc_for2 = run_cin_on_fresh_pipe("QUIT\n", out_for2);
                    const bool unreg_ok = ptr_changed ? (rc_unreg == 1) : (rc_unreg == 0);
                    require(post_sync_sb != nullptr && unreg_ok && rc_reg == 0 && rc_for2 == 1 &&
                                out_reg.find("READY ") != std::string::npos,
                            "F12/F21 pointer-checked std::filebuf stdin rejects unregistered swapped/foreign buffers and admits exact registered pointer with independent inputs");
                }
            }
#endif
        }

        // 4e. Finding 30 & 21: Barrier-proven shared failing step_batch (both rid=71 and rid=72
        //     guaranteed inside the SAME failing step_batch call with in.size()==2!) throwing
        //     empty-message std::runtime_error(""), asserting PER-OWNER terminal outcomes separately!
        {
            struct EmptyStepErrBackend final : public q4::backend {
                fake_backend inner;
                std::mutex mtx;
                std::condition_variable cv;
                bool held_prompt = false;
                bool release_prompt = false;
                bool fail_next_shared_step_batch = true;
                int step_batch_calls = 0;
                size_t failed_batch_size = 0u;
                std::vector<int32_t> failed_batch_seqs;
                explicit EmptyStepErrBackend(const q4test::fake_options &o) : inner(o) {}
                const q4::backend_info &info() const override { return inner.info(); }
                q4::backend_memory memory() const override { return inner.memory(); }
                q4::backend_counters counters() const override { return inner.counters(); }
                int32_t seq_new() override { return inner.seq_new(); }
                void seq_free(int32_t s) override { inner.seq_free(s); }
                void seq_clear(int32_t s) override { inner.seq_clear(s); }
                void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
                int64_t seq_len(int32_t s) const override { return inner.seq_len(s); }
                q4::append_result append(int32_t s, const q4::seq_input &i, const q4::append_options &o) override {
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        if (inner.seq_len(s) == 0 && !held_prompt) {
                            held_prompt = true;
                            cv.notify_all();
                            cv.wait_for(lk, std::chrono::seconds(2), [&]() { return release_prompt; });
                        }
                    }
                    return inner.append(s, i, o);
                }
                void step_batch(const std::vector<q4::step_input> &in) override {
                    ++step_batch_calls;
                    if (fail_next_shared_step_batch && in.size() == 2u) {
                        fail_next_shared_step_batch = false;
                        failed_batch_size = in.size();
                        failed_batch_seqs.clear();
                        for (const auto &si : in) failed_batch_seqs.push_back(si.seq);
                        throw std::runtime_error("");  // EMPTY what()!
                    }
                    inner.step_batch(in);
                }
                q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
                void rp_free(int32_t id) override { inner.rp_free(id); }
                void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
            };

            EmptyStepErrBackend ebe(fo);
            q4::serve_options eso{};
            eso.parallel = 2;
            eso.end_ids = {};
            InterruptiblePipeIn epin;
            q4test::pipe_out epout;
            std::istream ein(&epin);
            std::ostream eout(&epout);
            std::ostringstream elog;
            q4::serve_session esess(ebe, eso, ein, eout, elog);
            int erc = -1;
            std::thread eth([&]() { erc = esess.run(); });
            auto eth_guard = maya::exec::make_scope_exit([&]() noexcept {
                {
                    std::lock_guard<std::mutex> lk(ebe.mtx);
                    ebe.release_prompt = true;
                    ebe.cv.notify_all();
                }
                epin.close();
                if (eth.joinable()) eth.join();
            });
            q4test::pipe_out::line eln;
            while (epout.next(eln)) {
                if (eln.text.rfind("READY ", 0) == 0) break;
            }
            // Hold rid=71 at prompt barrier until rid=72 is drained so BOTH share the SAME step_batch(size==2)!
            epin.write("GEN 3 rid=71 10,11,12\n");
            {
                std::unique_lock<std::mutex> lk(ebe.mtx);
                require(ebe.cv.wait_for(lk, std::chrono::seconds(2), [&]() { return ebe.held_prompt; }),
                        "F30 barrier held rid=71 prompt so rid=72 joins same step_batch");
            }
            epin.write("GEN 3 rid=72 20,21,22\n");
            require(epin.wait_drained(), "F30 reader drained rid=72 before releasing barrier");
            {
                std::lock_guard<std::mutex> lk(ebe.mtx);
                ebe.release_prompt = true;
                ebe.cv.notify_all();
            }
            int done71 = 0, done72 = 0;
            while ((done71 == 0 || done72 == 0) && epout.next(eln)) {
                if (eln.text.rfind("DONE 71 ", 0) == 0) ++done71;
                if (eln.text.rfind("DONE 72 ", 0) == 0) ++done72;
            }
            epin.write("GEN 2 rid=73 30,31,32\n");
            while (epout.next(eln)) {
                if (eln.text.rfind("DONE 73 ", 0) == 0) break;
            }
            epin.write("QUIT\n");
            epin.close();
            eth.join();
            eth_guard.dismiss();

            int err_71 = 0, err_72 = 0, cancel_71 = 0, cancel_72 = 0, tok_71 = 0, tok_72 = 0, tok_73 = 0, done_73 = 0;
            int all_done_71 = 0, all_done_72 = 0, all_done_73 = 0;
            int all_err_71  = 0, all_err_72  = 0, all_err_73  = 0;
            for (const auto &tl : epout.all()) {
                const std::string &el = tl.text;
                if (el.rfind("DONE 71 ", 0) == 0) ++all_done_71;
                if (el.rfind("DONE 72 ", 0) == 0) ++all_done_72;
                if (el.rfind("DONE 73 ", 0) == 0) ++all_done_73;
                if (el.rfind("ERR 71 ", 0) == 0) ++all_err_71;
                if (el.rfind("ERR 72 ", 0) == 0) ++all_err_72;
                if (el.rfind("ERR 73 ", 0) == 0) ++all_err_73;
                if (el.rfind("ERR 71 ", 0) == 0 && el.find("the batched step failed") != std::string::npos) ++err_71;
                if (el.rfind("ERR 72 ", 0) == 0 && el.find("the batched step failed") != std::string::npos) ++err_72;
                if (el.rfind("DONE 71 ", 0) == 0 && el.find("cancel") != std::string::npos) ++cancel_71;
                if (el.rfind("DONE 72 ", 0) == 0 && el.find("cancel") != std::string::npos) ++cancel_72;
                if (el.rfind("T 71 ", 0) == 0) ++tok_71;
                if (el.rfind("T 72 ", 0) == 0) ++tok_72;
                if (el.rfind("T 73 ", 0) == 0) ++tok_73;
                if (el.rfind("DONE 73 ", 0) == 0 && el.find("cancel") == std::string::npos) ++done_73;
            }
            require(erc == 0 && ebe.failed_batch_size == 2u &&
                        ebe.failed_batch_seqs.size() == 2u &&
                        ebe.failed_batch_seqs[0] != ebe.failed_batch_seqs[1] &&
                        all_done_71 == 1 && all_done_72 == 1 && all_done_73 == 1 &&
                        all_err_71 == 1 && all_err_72 == 1 && all_err_73 == 0 &&
                        err_71 == 1 && cancel_71 == 1 && tok_71 >= 1 && tok_71 < 3 &&
                        err_72 == 1 && cancel_72 == 1 && tok_72 >= 1 && tok_72 < 3 &&
                        done_73 == 1 && tok_73 == 2,
                    "F30 barrier-proven 2-owner failing step_batch emits exact per-ID terminal counts for rid=71, 72, and 73");
        }

        // 4f. Finding 51 (P0) & 21: 2-GPU 1-slot AND 9-slot simultaneous parallel step_batch through
        //     q4_serve with real grouped vs serial invocation counters and deterministic pipe barriers!
        //     Verifies pre-mutation BatchGroupUnsupportedException declines trigger clean per-slot
        //     serial fallback with ZERO ERR lines, exact bit-identical tokens vs solo fake_greedy ref,
        //     and exactly one terminal DONE event per conversation!
        {
            struct StepFallbackServeBackend final : public q4::backend {
                fake_backend inner;
                q4::backend_info custom_info;
                bool decline_in_backend = true;  // true: let BatchGroupUnsupportedException reach q4_serve; false: catch in backend
                bool hold_first_prompt  = false;
                std::mutex mtx;
                std::condition_variable cv;
                bool held_prompt        = false;
                bool release_prompt     = false;
                int grouped_decode_calls = 0;
                int step_batch_declines  = 0;
                int serial_append_calls  = 0;
                size_t max_step_batch_size = 0u;
                uint64_t plugin_inputs   = 0u;

                StepFallbackServeBackend(const q4test::fake_options &fo, int fake_gpus)
                    : inner(fo), custom_info(inner.info()) {
                    custom_info.gpus = fake_gpus;
                }
                const q4::backend_info &info() const override { return custom_info; }
                q4::backend_memory memory() const override { return inner.memory(); }
                q4::backend_counters counters() const override { return inner.counters(); }
                int32_t seq_new() override { return inner.seq_new(); }
                void seq_free(int32_t s) override { inner.seq_free(s); }
                void seq_clear(int32_t s) override { inner.seq_clear(s); }
                void seq_copy(int32_t a, int32_t b) override { inner.seq_copy(a, b); }
                int64_t seq_len(int32_t s) const override { return inner.seq_len(s); }
                q4::append_result append(int32_t s, const q4::seq_input &in, const q4::append_options &o) override {
                    if (hold_first_prompt && in.n >= 3) {
                        std::unique_lock<std::mutex> lk(mtx);
                        if (!held_prompt) {
                            held_prompt = true;
                            cv.notify_all();
                            cv.wait(lk, [&]() { return release_prompt; });
                        }
                    }
                    if (in.n == 1) ++serial_append_calls;
                    return inner.append(s, in, o);
                }
                void step_batch(const std::vector<q4::step_input> &in) override {
                    if (in.size() > max_step_batch_size) max_step_batch_size = in.size();
                    maya::exec::PluginBatchOps ops{};
                    ops.info         = &custom_info;
                    ops.require_seq  = [&](int32_t s) { (void) inner.seq_len(s); };
                    ops.get_seq_len  = [&](int32_t s) { return inner.seq_len(s); };
                    ops.add_seq_len  = [&](int32_t, int64_t) {};
                    ops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &) {
                        ++grouped_decode_calls;
                        return maya::exec::BatchDecodeResult{};
                    };
                    try {
                        maya::exec::dispatch_plugin_step_batch(in, ops, plugin_inputs);
                    } catch (const maya::exec::BatchGroupUnsupportedException &) {
                        ++step_batch_declines;
                        if (decline_in_backend) throw;  // exercise q4_serve's catch + serial fallback!
                        q4::backend::step_batch(in);    // exercise backend's own serial fallback!
                    }
                }
                q4::restore_point rp_take(int32_t s) override { return inner.rp_take(s); }
                void rp_free(int32_t id) override { inner.rp_free(id); }
                void seq_restore(int32_t s, int32_t id) override { inner.seq_restore(s, id); }
                int32_t draft(int32_t s, int32_t l, int32_t n, float p, std::vector<int32_t> &o) override {
                    return inner.draft(s, l, n, p, o);
                }
                void window_keep(int32_t s, int64_t l) override { inner.window_keep(s, l); }
                bool state_io() const override { return inner.state_io(); }
                void seq_write(int32_t s, std::vector<uint8_t> &o) const override { inner.seq_write(s, o); }
                void seq_read(int32_t s, const uint8_t *d, size_t n) override { inner.seq_read(s, d, n); }
                void rp_write(int32_t id, std::vector<uint8_t> &o) const override { inner.rp_write(id, o); }
                q4::restore_point rp_read(const uint8_t *d, size_t n) override { return inner.rp_read(d, n); }
            };

            // (f1) 2-GPU 1-slot active conversation through q4_serve (both q4_serve fallback and backend fallback):
            const std::vector<int32_t> ref_1slot = q4test::fake_greedy({3, 4, 5}, 64u, 4u);
            for (int mode = 0; mode < 2; ++mode) {
                q4test::fake_options fo2{};
                fo2.n_vocab = 64u; fo2.n_seq_max = 2;
                StepFallbackServeBackend fbe(fo2, /*fake_gpus=*/2);
                fbe.decline_in_backend = (mode == 0);
                q4::serve_options fso{};
                fso.parallel = 2; fso.end_ids = {};
                InterruptiblePipeIn fpin;
                q4test::pipe_out fpout;
                std::istream fin(&fpin);
                std::ostream fout(&fpout);
                std::ostringstream flog;
                q4::serve_session fsess(fbe, fso, fin, fout, flog);
                int frc = -1;
                std::thread fth([&]() { frc = fsess.run(); });
                auto fth_g = maya::exec::make_scope_exit([&]() noexcept {
                    fpin.close();
                    if (fth.joinable()) fth.join();
                });
                q4test::pipe_out::line fln;
                while (fpout.next(fln)) {
                    if (fln.text.rfind("READY ", 0) == 0) break;
                }
                fpin.write("GEN 4 rid=501 3,4,5\n");
                std::vector<int32_t> got_toks;
                int done_cnt = 0, cancel_done_cnt = 0, err_cnt = 0;
                auto observe_f1_line = [&](const std::string &txt) {
                    if (txt.rfind("T 501 ", 0) == 0) got_toks.push_back(std::stoi(txt.substr(6)));
                    if (txt.rfind("DONE 501 ", 0) == 0) {
                        ++done_cnt;
                        if (txt.find("cancel") != std::string::npos) ++cancel_done_cnt;
                    }
                    if (txt.rfind("ERR ", 0) == 0) ++err_cnt;
                };
                while (done_cnt == 0 && fpout.next(fln)) {
                    observe_f1_line(fln.text);
                }
                fpin.write("QUIT\n");
                fpin.close();
                if (fth.joinable()) fth.join();
                // Finding 21: Drain ALL remaining output after shutdown to exclude duplicate or late errors!
                while (fpout.next(fln)) {
                    observe_f1_line(fln.text);
                }
                require(frc == 0 && err_cnt == 0 && done_cnt == 1 && cancel_done_cnt == 0 &&
                            got_toks == ref_1slot &&
                            fbe.grouped_decode_calls == 0 && fbe.step_batch_declines == 3 &&
                            fbe.serial_append_calls == 3,
                        "F51/F21 P0 2-GPU 1-slot step_batch declines pre-mutation and completes serially through q4_serve with drained EOF");
            }

            // (f2) 9-slot simultaneous conversations (> 8 chunk limit) through q4_serve:
            //      Hold slot 0 mid-prompt until all 9 GEN lines drain so step_batch runs with all 9 slots at once!
            std::vector<std::vector<int32_t>> ref_9(9);
            for (int i = 0; i < 9; ++i) {
                ref_9[i] = q4test::fake_greedy({2 + i, 12 + i, 22 + i}, 64u, 3u);
            }
            for (int mode = 0; mode < 2; ++mode) {
                q4test::fake_options fo9{};
                fo9.n_vocab = 64u; fo9.n_seq_max = 9;
                StepFallbackServeBackend fbe9(fo9, /*fake_gpus=*/0);
                fbe9.decline_in_backend = (mode == 0);
                fbe9.hold_first_prompt  = true;
                q4::serve_options fso9{};
                fso9.parallel = 9; fso9.end_ids = {};
                InterruptiblePipeIn fpin9;
                q4test::pipe_out fpout9;
                std::istream fin9(&fpin9);
                std::ostream fout9(&fpout9);
                std::ostringstream flog9;
                q4::serve_session fsess9(fbe9, fso9, fin9, fout9, flog9);
                int frc9 = -1;
                std::thread fth9([&]() { frc9 = fsess9.run(); });
                auto fth9_g = maya::exec::make_scope_exit([&]() noexcept {
                    {
                        std::lock_guard<std::mutex> lk(fbe9.mtx);
                        fbe9.release_prompt = true;
                        fbe9.cv.notify_all();
                    }
                    fpin9.close();
                    if (fth9.joinable()) fth9.join();
                });
                q4test::pipe_out::line fln9;
                while (fpout9.next(fln9)) {
                    if (fln9.text.rfind("READY ", 0) == 0) break;
                }
                fpin9.write("GEN 3 rid=601 2,12,22\n");
                {
                    std::unique_lock<std::mutex> lk(fbe9.mtx);
                    require(fbe9.cv.wait_for(lk, std::chrono::seconds(2), [&]() { return fbe9.held_prompt; }),
                            "F51 9-slot barrier entered prompt on slot 0");
                }
                for (int i = 1; i < 9; ++i) {
                    const std::string pcsv =
                        std::to_string(2 + i) + "," + std::to_string(12 + i) + "," + std::to_string(22 + i);
                    fpin9.write("GEN 3 rid=" + std::to_string(601 + i) + " " + pcsv + "\n");
                }
                require(fpin9.wait_drained(), "F51 9-slot barrier drained all 9 GEN lines before releasing slot 0");
                {
                    std::lock_guard<std::mutex> lk(fbe9.mtx);
                    fbe9.release_prompt = true;
                    fbe9.cv.notify_all();
                }
                std::vector<std::vector<int32_t>> got_9(9);
                std::vector<int> done_9(9, 0);
                int total_done9 = 0, cancel_done9 = 0, err_9 = 0;
                auto observe_f2_line = [&](const std::string &txt) {
                    if (txt.rfind("ERR ", 0) == 0) ++err_9;
                    for (int i = 0; i < 9; ++i) {
                        const std::string tp = "T " + std::to_string(601 + i) + " ";
                        const std::string dp = "DONE " + std::to_string(601 + i) + " ";
                        if (txt.rfind(tp, 0) == 0) got_9[i].push_back(std::stoi(txt.substr(tp.size())));
                        if (txt.rfind(dp, 0) == 0) {
                            ++done_9[i];
                            ++total_done9;
                            if (txt.find("cancel") != std::string::npos) ++cancel_done9;
                        }
                    }
                };
                while (total_done9 < 9 && fpout9.next(fln9)) {
                    observe_f2_line(fln9.text);
                }
                fpin9.write("QUIT\n");
                fpin9.close();
                if (fth9.joinable()) fth9.join();
                // Finding 21: Drain ALL remaining output after shutdown to exclude duplicate or late errors!
                while (fpout9.next(fln9)) {
                    observe_f2_line(fln9.text);
                }
                bool all9_serve_ok = (frc9 == 0 && err_9 == 0 && cancel_done9 == 0 && total_done9 == 9 &&
                                      fbe9.grouped_decode_calls == 0 &&
                                      fbe9.max_step_batch_size == 9u &&
                                      fbe9.step_batch_declines >= 2 && fbe9.serial_append_calls == 18);
                for (int i = 0; i < 9 && all9_serve_ok; ++i) {
                    if (done_9[i] != 1 || got_9[i] != ref_9[i]) all9_serve_ok = false;
                }
                require(all9_serve_ok,
                        "F51/F21 P0 9-slot simultaneous step_batch declines pre-mutation and completes all 9 requests serially through q4_serve with drained EOF");
            }
        }
    }
}

// -----------------------------------------------------------------------------
// D5 & D6: Adaptive vocab tx, cleanup guard, per-slot layout, window range, tap slice
// -----------------------------------------------------------------------------

void test_d5_d6_guards_layout_and_tap_slice() {
    // 1. D5 AdaptiveVocabStateTx: side-effect-free validation + equal accepted prefixes with
    //    different rejected high IDs yield identical ring/cursor/vocab/floor/streaks!
    {
        maya::exec::AdaptiveVocabStateTx a(16u, 4096u, 1024u, 65536u);
        maya::exec::AdaptiveVocabStateTx b(16u, 4096u, 1024u, 65536u);

        // Validation is strictly side-effect free (even on out-of-shortlist high token IDs).
        require(a.validate_token_readonly(10u), "D5 in-shortlist token validates true");
        require(!a.validate_token_readonly(50000u), "D5 out-of-shortlist high token validates false");
        require(a.state().active_vocab == 4096u && a.state().hit_streak == 0u &&
                    a.state().miss_streak == 0u && a.state().committed_pos == 0u,
                "D5 readonly validation produces zero state side effects");

        // Snapshot before speculative window; rejected tail tokens (50000 vs 5) are NOT committed,
        // or if rolled back via restore(snap) then committing accepted slice yields identical state!
        const auto snap_a = a.snapshot();
        const auto snap_b = b.snapshot();
        const uint32_t prop_a[4] = {10u, 20u, 30u, 50000u};
        const uint32_t prop_b[4] = {10u, 20u, 30u, 5u};
        for (uint32_t t : prop_a) (void) a.validate_token_readonly(t);
        for (uint32_t t : prop_b) (void) b.validate_token_readonly(t);
        a.restore(snap_a);
        b.restore(snap_b);
        a.commit_accepted_slice(prop_a, 2u);
        b.commit_accepted_slice(prop_b, 2u);
        require(a.state().active_vocab == b.state().active_vocab &&
                    a.state().floor_vocab == b.state().floor_vocab &&
                    a.state().hit_streak == b.state().hit_streak &&
                    a.state().miss_streak == b.state().miss_streak &&
                    a.state().cursor == b.state().cursor &&
                    a.state().recent_ring == b.state().recent_ring &&
                    a.state().committed_pos == b.state().committed_pos,
                "D5 equal accepted prefixes with different rejected high IDs yield identical state");

        // Escalation only triggers when an accepted token misses the active shortlist.
        const uint32_t high_acc[1] = {9000u};
        a.commit_accepted_slice(high_acc, 1u);
        require(a.state().active_vocab > b.state().active_vocab,
                "D5 active vocab expands only from committed accepted token");
    }

    // 2. D5 ScopedDraftCleanupGuard: independent cleanup on error + poison on restore failure.
    {
        std::vector<int> steps_run;
        bool poisoned = false;
        {
            maya::exec::ScopedDraftCleanupGuard g;
            g.mark_reserved();
            g.mark_backup_saved();
            g.set_restore_step([&]() {
                steps_run.push_back(1);
                throw std::runtime_error("injected restore failure");
            });
            g.set_clear_outputs_step([&]() { steps_run.push_back(2); });
            g.set_release_pages_step([&]() { steps_run.push_back(3); });
            g.set_poison_slot_step([&]() { poisoned = true; });
            // Unwind without commit_success().
        }
        require(steps_run == std::vector<int>({1, 2, 3}),
                "D5 cleanup guard runs restore, clear_outputs, and release_pages independently");
        require(poisoned, "D5 restore failure marks slot poisoned without skipping release_pages");

        // Error before backup_saved must skip restore but still clear outputs and release pages!
        steps_run.clear();
        poisoned = false;
        {
            maya::exec::ScopedDraftCleanupGuard g;
            g.mark_reserved();
            g.set_restore_step([&]() { steps_run.push_back(1); });
            g.set_clear_outputs_step([&]() { steps_run.push_back(2); });
            g.set_release_pages_step([&]() { steps_run.push_back(3); });
            g.set_poison_slot_step([&]() { poisoned = true; });
        }
        require(steps_run == std::vector<int>({2, 3}) && !poisoned,
                "D5 error before backup_saved skips restore while still clearing and releasing");

        // Clean commit_success() suppresses all cleanup callbacks.
        steps_run.clear();
        {
            maya::exec::ScopedDraftCleanupGuard g;
            g.mark_reserved();
            g.mark_backup_saved();
            g.set_restore_step([&]() { steps_run.push_back(1); });
            g.set_release_pages_step([&]() { steps_run.push_back(3); });
            g.commit_success();
        }
        require(steps_run.empty(), "D5 commit_success suppresses cleanup callbacks");
    }

    // 3. D5 PerSlotDraftLayout: exact checked arithmetic (5248/5376/0/16/32/128/64/48/256) + overflow rejection.
    {
        using L = maya::exec::PerSlotDraftLayout;
        require(L::kRawPickBytes == 5248ull && L::kAlignedPickStride == 5376ull &&
                    L::kStopOffset == 0ull && L::kTokensOffset == 16ull &&
                    L::kProbsOffset == 32ull && L::kScratchOffset == 128ull &&
                    L::kHostPinStride == 64ull && L::kHostPinPayload == 48ull &&
                    L::kPoolAlign == 256ull,
                "D5 PerSlotDraftLayout exact constants verified");

        uint64_t pick_tot = 0, pin_tot = 0, pool_tot = 0, win_tot = 0, off = 0;
        require(L::total_pick_bytes(4u, pick_tot) && pick_tot == 4ull * 5376ull, "D5 total_pick_bytes");
        require(L::total_host_pin_bytes(4u, pin_tot) && pin_tot == 4ull * 64ull, "D5 total_host_pin_bytes");
        require(L::total_pool_save_bytes(4u, 300ull, pool_tot) && pool_tot == 4ull * 512ull,
                "D5 total_pool_save_bytes 256B aligned");
        require(L::total_window_bytes(4, 2u, 1024ull, win_tot) && win_tot == 3ull * 2ull * 1024ull,
                "D5 total_window_bytes");
        require(L::slot_pick_offset(3u, 4u, off) && off == 3ull * 5376ull, "D5 slot_pick_offset");
        require(!L::slot_pick_offset(4u, 4u, off), "D5 out-of-range slot_pick_offset rejected");
        require(!L::slot_pin_offset(4u, 4u, off), "D5 out-of-range slot_pin_offset rejected");
        require(!L::checked_mul(UINT64_MAX, 2ull, off), "D5 checked_mul rejects uint64 overflow");
        require(!L::align_up_checked(UINT64_MAX - 10ull, 256ull, off), "D5 align_up_checked rejects overflow");
    }

    // 4. D5 DeviceWindowRangeCheck: start < keep <= end, stale/duplicate/wrong-slot rejected.
    {
        maya::exec::DeviceWindowRangeCheck win{};
        win.arm(/*slot=*/3u, /*start=*/10u, /*end=*/14u);
        bool full = false;
        uint32_t ridx = 0u;
        require(!win.validate_keep(3u, 14u, 10u, full, ridx), "D5 rejects keep == start (0 rows)");
        require(!win.validate_keep(3u, 14u, 15u, full, ridx), "D5 rejects keep > end");
        require(!win.validate_keep(4u, 14u, 12u, full, ridx), "D5 rejects wrong slot");
        require(!win.validate_keep(3u, 13u, 12u, full, ridx), "D5 rejects stale cur_end");
        require(win.validate_keep(3u, 14u, 12u, full, ridx) && !full && ridx == 1u,
                "D5 partial keep sets restore_index = keep - start - 1");
        require(win.validate_keep(3u, 14u, 14u, full, ridx) && full,
                "D5 full accept sets is_full_accept = true");
        win.clear();
        require(!win.validate_keep(3u, 14u, 12u, full, ridx), "D5 cleared window rejects duplicate keep");
    }

    // 5. D6 & Finding 19: plan_contiguous_tap_slice + producer identity/range/overflow + tap_context_ready_for_draft.
    {
        // Contiguous advance.
        const auto p1 = maya::exec::plan_contiguous_tap_slice(/*cur_synced=*/10u, /*pos_start=*/10u, /*count=*/4u,
                                                              /*can_refill_gap=*/true, /*producer_available_end=*/14u,
                                                              /*producer_identity_ok=*/true);
        require(p1.action == maya::exec::TapWatermarkAction::AdvanceDirect &&
                    p1.copy_begin == 10u && p1.copy_count == 4u && p1.new_synced == 14u,
                "D6 contiguous tap slice advances normally");

        // Gap with producer able to refill [10 .. 16).
        const auto p2 = maya::exec::plan_contiguous_tap_slice(/*cur_synced=*/10u, /*pos_start=*/14u, /*count=*/2u,
                                                              /*can_refill_gap=*/true, /*producer_available_end=*/16u,
                                                              /*producer_identity_ok=*/true);
        require(p2.action == maya::exec::TapWatermarkAction::RefillGap &&
                    p2.copy_begin == 10u && p2.copy_count == 6u && p2.new_synced == 16u,
                "D6 refillable gap copies full contiguous [cur_synced .. end)");

        // Gap without producer coverage -> suspend cleanly to 0 without advertising end!
        const auto p3 = maya::exec::plan_contiguous_tap_slice(/*cur_synced=*/10u, /*pos_start=*/14u, /*count=*/2u,
                                                              /*can_refill_gap=*/false);
        require(p3.action == maya::exec::TapWatermarkAction::Suspend &&
                    p3.copy_count == 0u && p3.new_synced == 0u,
                "D6 unrefillable gap suspends to 0 instead of leaving uninitialized hole");

        // Finding 19: wrong producer identity, insufficient committed range, or uint32 overflow -> Suspend!
        const auto p_wrong_id = maya::exec::plan_contiguous_tap_slice(10u, 10u, 4u, true, 14u, false);
        require(p_wrong_id.action == maya::exec::TapWatermarkAction::Suspend,
                "F19 wrong producer identity suspends taps cleanly");
        const auto p_short = maya::exec::plan_contiguous_tap_slice(10u, 10u, 4u, true, 13u, true);
        require(p_short.action == maya::exec::TapWatermarkAction::Suspend,
                "F19 producer available end below slice end suspends taps cleanly");
        const auto p_ovf = maya::exec::plan_contiguous_tap_slice(10u, UINT32_MAX - 1u, 4u, true, UINT32_MAX, true);
        require(p_ovf.action == maya::exec::TapWatermarkAction::Suspend,
                "F19 uint32 endpoint overflow suspends taps cleanly");

        // Finding 19: tap_context_ready_for_draft blocks proposals when suspended or shortened!
        const std::vector<uint32_t> wm_full = {16u, 16u};
        const std::vector<uint32_t> wm_short = {16u, 12u};
        const std::vector<uint32_t> wm_empty;
        require(maya::exec::tap_context_ready_for_draft(false, 16u, wm_full, 2u),
                "F19 complete unsuspended taps allow drafting");
        require(!maya::exec::tap_context_ready_for_draft(true, 16u, wm_full, 2u),
                "F19 suspended taps disable proposals");
        require(!maya::exec::tap_context_ready_for_draft(false, 16u, wm_short, 2u),
                "F19 shortened tap context disables proposals instead of drafting on partial context");
        require(!maya::exec::tap_context_ready_for_draft(false, 1u, wm_empty, 2u),
                "F19 empty tap context disables proposals");

        // Finding 19: PendingLayerTapTracker tracks contiguous [start, end) intervals (rejecting gaps),
        // carries logical (start, logical_count, digest) separately from padded execution buckets,
        // requires matching consumer identity on every pending read, and clears cleanly on failed begin!
        {
            maya::exec::PendingLayerTapTracker pt{};
            const uint64_t step_dig_a = 0x1111222233334444ull;
            const uint64_t step_dig_b = 0x5555666677778888ull;
            require(pt.arm(/*start=*/10u, /*logical_n=*/2u, /*exec_n=*/2u, /*lifetime=*/7u, /*pver=*/3u,
                           step_dig_a, /*n_layers=*/4u),
                    "F19 arm contiguous pending tracker");

            // Missing first row: begin at p=10 with 2 rows and write ONLY [11, 12) -> REJECTED!
            require(!pt.mark_layer_written_range(1u, /*write_start=*/11u, /*write_count=*/1u),
                    "F19 gap write skipping first row p=10 is rejected");
            const uint32_t lim_gap = pt.available_end_for_layer(1u, 10u, 7u, 3u, 10u, 2u, true, step_dig_a);
            require(lim_gap == 10u, "F19 rejected gap write leaves available_end at committed pos=10");

            // Contiguous write [10, 11) then [11, 12) -> layer 1 advances to 12, layer 2 stays at 10!
            require(pt.mark_layer_written_range(1u, 10u, 1u) && pt.mark_layer_written_range(1u, 11u, 1u),
                    "F19 contiguous two-piece write [10,11)+[11,12) accepted");
            const uint32_t lim_l1 = pt.available_end_for_layer(1u, 10u, 7u, 3u, 10u, 2u, true, step_dig_a);
            const uint32_t lim_l2 = pt.available_end_for_layer(2u, 10u, 7u, 3u, 10u, 2u, true, step_dig_a);
            require(lim_l1 == 12u && lim_l2 == 10u,
                    "F19 contiguous write advances written layer 1 while keeping unwritten layer 2 at committed pos");

            // Missing consumer identity (has_consumer_identity == false) OR changed count (1 != 2) -> REFUSED!
            require(pt.available_end_for_layer(1u, 10u, 7u, 3u, 10u, 2u, /*has_consumer_identity=*/false, step_dig_a) == 10u,
                    "F19 missing consumer binding refuses pending rows even on written layer");
            require(pt.available_end_for_layer(1u, 10u, 7u, 3u, 10u, /*req_count=*/1u, true, step_dig_a) == 10u,
                    "F19 changed requested count refuses pending rows");
            require(pt.available_end_for_layer(1u, 10u, 7u, 3u, 10u, 2u, true, step_dig_b) == 10u,
                    "F19 mismatched pending step token digest refuses pending rows");

            // Bucketed verify: 3 logical tokens executed in 4 padded rows!
            pt.clear();
            require(pt.arm(/*start=*/10u, /*logical_n=*/3u, /*exec_n=*/4u, 7u, 3u, step_dig_a, 4u),
                    "F19 arm 3-logical-in-4-execution bucket");
            require(pt.mark_layer_written_range(1u, 10u, 4u),
                    "F19 4-row bucketed execution write accepted");
            require(pt.available_end_for_layer(1u, 10u, 7u, 3u, 10u, /*req_count=*/3u, true, step_dig_a) == 13u &&
                        pt.available_end_for_layer(1u, 10u, 7u, 3u, 10u, /*req_count=*/4u, true, step_dig_a) == 10u,
                    "F19 3-in-4 bucket matches 3-token consumer digest, exposes exact pos+3 (never padded row 4), and rejects req_count=4");

            // Failed begin -> clear -> clean retry succeeds!
            pt.clear();
            require(pt.available_end_for_layer(1u, 10u, 7u, 3u, 10u, 3u, true, step_dig_a) == 10u,
                    "F19 failed begin clears pending tap tracker cleanly");
            require(pt.arm(10u, 2u, 2u, 7u, 4u, step_dig_b, 4u) && pt.mark_layer_written_range(1u, 10u, 2u) &&
                        pt.available_end_for_layer(1u, 10u, 7u, 4u, 10u, 2u, true, step_dig_b) == 12u,
                    "F19 clean retry after cleared failed begin advances normally");
            // Finding 19: Verified device-position tap credit rejects unverified or mismatched use_d_pos!
            require(!pt.mark_layer_written_range_verified(2u, 10u, 2u, /*use_device_pos=*/true,
                                                          /*device_pos_verified=*/false, 10u) &&
                        !pt.mark_layer_written_range_verified(2u, 10u, 2u, /*use_device_pos=*/true,
                                                              /*device_pos_verified=*/true, /*verified_device_pos=*/11u),
                    "F19 mark_layer_written_range_verified refuses pending tap credit when use_d_pos is unverified or mismatched");
            require(pt.available_end_for_layer(2u, 10u, 7u, 4u, 10u, 2u, true, step_dig_b) == 10u,
                    "F19 refused unverified/mismatched use_d_pos leaves layer 2 at committed pos=10");
            require(pt.mark_layer_written_range_verified(2u, 10u, 2u, /*use_device_pos=*/true,
                                                         /*device_pos_verified=*/true, 10u) &&
                        pt.available_end_for_layer(2u, 10u, 7u, 4u, 10u, 2u, true, step_dig_b) == 12u,
                    "F19 verified use_d_pos matching tracked start credits pending tap cleanly");
        }
    }
}

// -----------------------------------------------------------------------------
// R6 Live GPU + TP State-Machine Controls (Findings 02, 16, 37, 38, 39, 42)
// -----------------------------------------------------------------------------

class FaultyGpuDevOps final : public q4_dev_ops {
public:
    struct AllocMeta {
        size_t bytes = 0u;
        q4_mem kind  = q4_mem::device;
    };
    struct PendingPosCopy {
        void          *dst   = nullptr;
        const int32_t *src   = nullptr;
        int            ev    = -1;
        int            polls = 0;
    };
    struct PendingRawCopy {
        void                *dst   = nullptr;
        const uint8_t       *src   = nullptr;
        size_t               bytes = 0u;
        int                  ev    = -1;
        int                  polls = 0;
        std::vector<uint8_t> expected_bytes;
    };

    ~FaultyGpuDevOps() override {
        for (void *p : deferred_free_list_) {
            std::free(p);
        }
        deferred_free_list_.clear();
    }

    int live_allocs          = 0;
    int total_allocs         = 0;
    int total_releases       = 0;
    int total_graph_frees    = 0;
    int total_graph_launches = 0;
    int total_fills          = 0;
    int total_syncs          = 0;
    int compute_syncs        = 0;
    int copy_syncs           = 0;
    int total_ds4_ext        = 0;
    int total_event_records  = 0;
    int fail_alloc_after     = -1;  // when >= 0, fail next alloc once total_allocs reaches this
    int fail_copy_after      = -1;  // when >= 0, fail next copy once copy_calls reaches this
    int fail_release_at      = -1;  // when >= 0, throw once when total_releases == this
    int fail_fill_at         = -1;  // when >= 0, throw once when total_fills == this
    int fail_sync_at         = -1;  // when >= 0, throw once when total_syncs == this
    int fail_ds4_ext_at      = -1;  // when >= 0, throw once when total_ds4_ext == this
    int fail_event_record_at = -1;  // when >= 0, throw once when total_event_records == this
    bool release_throw_after_free  = false;  // Finding 39: mimic SYCL post-free throwing release
    bool retain_freed_for_uaf_check = false; // keep freed ptrs unrecycled until dtor to catch UAF cleanly
    bool omit_release_err_out       = false; // Finding 39: leave *err_out null on failing release_checked
    bool use_default_release_checked = false; // Finding 39: route release_checked through q4_dev_ops base default
    bool force_unknown_release      = false; // Finding 39: report unknown status directly on fail_release_at
    std::unordered_map<void *, q4_release_status> fail_release_for_ptr;
    std::unordered_map<void *, int>               release_attempts_by_ptr;
    bool throw_after_delayed_pos_reg = false; // Finding 19: enqueue delayed pos copy THEN throw
    bool fail_next_event_record     = false; // Finding 21(d): fail the exact next event_record call
    bool fail_next_sync             = false; // Finding 21(d): fail the exact next sync call
    bool delayed_copy_queue_raw        = false; // Finding 19: defer q4_queue_copy raw DMA independently of compute
    bool throw_after_copy_queue_enqueue = false; // Finding 19: throw right after enqueueing copy-queue raw DMA
    bool fail_next_copy_event_record   = false; // Finding 19: fail next event_record on q4_queue_copy
    bool fail_next_copy_sync           = false; // Finding 19: fail next sync on q4_queue_copy
    int  copy_queue_drained_count      = 0;
    int  copy_queue_corruption_hits    = 0;
    std::vector<PendingRawCopy> pending_copy_q_raw;
    bool allow_zero_event_handle       = false; // Finding 19: issue valid SYCL-style handle 0 first
    bool delay_compute_event_zero      = false; // Finding 19: return false on first event_done(0) poll
    bool issued_zero_event             = false;
    int  zero_event_polls              = 0;
    std::unordered_map<int, int> event_done_calls;
    std::unordered_map<int, int> event_free_calls;
    std::unordered_set<int>      live_events;
    int release_throw_count  = 0;
    int fill_throw_count     = 0;
    int sync_throw_count     = 0;
    int event_record_throw_count = 0;
    int double_free_hits     = 0;
    int uaf_hits             = 0;
    bool fail_copy_once      = false;
    bool integrated_dev      = false;
    bool forbid_host_new_on_alloc_fail = false;  // Finding 39: arm g_forbid_new_on_thread right when alloc fails!
    int delay_hy4_first_calls = 0;  // Finding 52: slow initial hy4_ext calls so async worker races stage 1
    int delay_hy4_us          = 0;
    bool delayed_pos_copy     = false;  // Finding 19: defer 4-byte H2D copies until event_done/sync
    bool simulate_ds4_dataflow = false; // Finding 02: propagate token-dependent values through DS4 ops
    int delayed_pos_fenced_waits = 0;
    std::vector<PendingPosCopy> pending_pos_copies;
    std::vector<int32_t> delayed_pos_written_vals;
    std::vector<std::pair<int32_t, float>> hy4_kv_writes;
    float *last_hy4_kv_state  = nullptr;
    int32_t last_hy4_kv_stride = 0;
    std::function<void(void *, const void *, size_t)> on_copy_hook;
    std::function<void(const q4a_hy4 &)> on_hy4_ext_hook;
    std::function<void(const q4_launch &, const q4a_hy4 &)> on_hy4_launch_hook;
    int copy_calls           = 0;
    int allocs_ge_32k        = 0;
    size_t max_copy_bytes_seen = 0u;
    std::vector<std::pair<void *, size_t>> copy_log;
    std::vector<std::pair<const void *, size_t>> copy_src_log;
    std::vector<void *> dev_alloc_order;
    mutable std::mutex ops_mu_;
    std::vector<std::string> events;
    std::unordered_map<void *, AllocMeta> live_map;
    std::unordered_set<const void *> freed_ptrs;
    std::vector<void *> deferred_free_list_;

    int n_devices() const override { return 2; }
    q4_dev_info info(int dev) const override {
        q4_dev_info di{};
        di.index     = dev;
        di.backend   = "mock";
        di.name      = "FaultyMockGPU";
        di.arch      = "mock";
        di.mem_total = 16ull << 30;
        di.mem_free  = 14ull << 30;
        di.max_alloc = 4ull << 30;
        di.integrated = integrated_dev;
        di.graphs    = true;
        return di;
    }
    void *alloc(int, size_t bytes, q4_mem kind) override {
        std::lock_guard<std::mutex> lk(ops_mu_);
        if (fail_alloc_after >= 0 && total_allocs >= fail_alloc_after) {
            static const q4::error prebuilt_oom("injected GPU alloc OOM");
            if (forbid_host_new_on_alloc_fail) {
                g_forbidden_new_hits   = 0;
                g_forbid_new_on_thread = true;
            }
            throw prebuilt_oom;
        }
        void *p = std::calloc(1, bytes ? bytes : 1u);
        if (!p) throw std::bad_alloc();
        const int saved_fail = g_fail_new_after;
        const bool saved_forbid = g_forbid_new_on_thread;
        g_fail_new_after       = -1;
        g_forbid_new_on_thread = false;
        auto restore_oom = maya::exec::make_scope_exit([&]() noexcept {
            g_fail_new_after       = saved_fail;
            g_forbid_new_on_thread = saved_forbid;
        });
        ++total_allocs;
        if (bytes >= 32768u) ++allocs_ge_32k;
        ++live_allocs;
        freed_ptrs.erase(p);
        live_map[p] = AllocMeta{bytes, kind};
        if (kind == q4_mem::device) dev_alloc_order.push_back(p);
        if (!saved_forbid && saved_fail < 0) {
            try { events.push_back("alloc"); } catch (...) {}
        }
        return p;
    }
    q4_release_status release_impl(int, void *p, q4_mem,
                                   std::exception_ptr *err_out = nullptr) noexcept {
        if (err_out) *err_out = nullptr;
        if (!p) return q4_release_status::freed;
        const int saved_fail = g_fail_new_after;
        const bool saved_forbid = g_forbid_new_on_thread;
        g_fail_new_after       = -1;
        g_forbid_new_on_thread = false;
        auto restore_oom = maya::exec::make_scope_exit([&]() noexcept {
            g_fail_new_after       = saved_fail;
            g_forbid_new_on_thread = saved_forbid;
        });
        std::lock_guard<std::mutex> lk(ops_mu_);
        ++release_attempts_by_ptr[p];
        auto ptr_it = fail_release_for_ptr.find(p);
        if (ptr_it != fail_release_for_ptr.end()) {
            const q4_release_status forced_st = ptr_it->second;
            fail_release_for_ptr.erase(ptr_it);
            ++release_throw_count;
            if (forced_st == q4_release_status::freed || forced_st == q4_release_status::freed_with_error) {
                auto it = live_map.find(p);
                if (it != live_map.end()) {
                    live_map.erase(it);
                    --live_allocs;
                    if (retain_freed_for_uaf_check) {
                        try { freed_ptrs.insert(p); deferred_free_list_.push_back(p); } catch (...) {}
                    } else {
                        std::free(p);
                    }
                } else {
                    ++double_free_hits;
                }
                ++total_releases;
            }
            if (forced_st != q4_release_status::freed && err_out && !omit_release_err_out) {
                try { *err_out = std::make_exception_ptr(q4::error("injected per-handle GPU release failure")); }
                catch (...) {}
            }
            return forced_st;
        }
        if (fail_release_at >= 0 && total_releases == fail_release_at) {
            fail_release_at = -1;
            ++release_throw_count;
            if (release_throw_after_free) {
                auto it = live_map.find(p);
                if (it != live_map.end()) {
                    live_map.erase(it);
                    --live_allocs;
                    if (retain_freed_for_uaf_check) {
                        try { freed_ptrs.insert(p); deferred_free_list_.push_back(p); } catch (...) {}
                    } else {
                        std::free(p);
                    }
                } else {
                    ++double_free_hits;
                }
                ++total_releases;
                if (!saved_forbid && saved_fail < 0) {
                    try { events.push_back("release_throw_post_free"); } catch (...) {}
                }
                if (err_out && !omit_release_err_out) {
                    try { *err_out = std::make_exception_ptr(q4::error("injected post-free GPU release failure")); }
                    catch (...) {}
                }
                return force_unknown_release ? q4_release_status::unknown : q4_release_status::freed_with_error;
            }
            if (!saved_forbid && saved_fail < 0) {
                try { events.push_back("release_throw_pre_free"); } catch (...) {}
            }
            if (err_out && !omit_release_err_out) {
                try { *err_out = std::make_exception_ptr(q4::error("injected pre-free GPU release failure")); }
                catch (...) {}
            }
            return force_unknown_release ? q4_release_status::unknown : q4_release_status::retained;
        }
        auto it = live_map.find(p);
        if (it != live_map.end()) {
            live_map.erase(it);
            --live_allocs;
            if (retain_freed_for_uaf_check) {
                try { freed_ptrs.insert(p); deferred_free_list_.push_back(p); } catch (...) {}
            } else {
                std::free(p);
            }
        } else {
            ++double_free_hits;
        }
        ++total_releases;
        if (!saved_forbid && saved_fail < 0) {
            try { events.push_back("release"); } catch (...) {}
        }
        return q4_release_status::freed;
    }
    q4_release_outcome release_checked(int dev, void *p, q4_mem kind,
                                       std::string *err_out = nullptr) noexcept override {
        if (err_out) err_out->clear();
        if (use_default_release_checked) {
            return q4_dev_ops::release_checked(dev, p, kind, err_out);
        }
        std::exception_ptr eptr;
        const q4_release_status st = release_impl(dev, p, kind, err_out ? &eptr : nullptr);
        if (eptr && err_out) {
            try {
                std::rethrow_exception(eptr);
            } catch (const std::exception &ex) {
                try { *err_out = ex.what(); } catch (...) {}
            } catch (...) {
                try { *err_out = "injected GPU release failure"; } catch (...) {}
            }
        }
        return q4_release_outcome::from_status(st);
    }
    void release(int dev, void *p, q4_mem kind) override {
        std::exception_ptr err;
        const q4_release_status st = release_impl(dev, p, kind, &err);
        if (st != q4_release_status::freed) {
            if (err) std::rethrow_exception(err);
            throw q4::error("injected GPU release failure");
        }
    }
    void copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
        std::function<void(void *, const void *, size_t)> hook;
        bool deferred = false;
        bool post_reg_throw = false;
        bool post_copyq_throw = false;
        bool should_fail_copy = false;
        {
            std::lock_guard<std::mutex> lk(ops_mu_);
            if (retain_freed_for_uaf_check &&
                ((dst != nullptr && freed_ptrs.count(dst) != 0u) ||
                 (src != nullptr && freed_ptrs.count(src) != 0u))) {
                ++uaf_hits;
            }
            ++copy_calls;
            hook = on_copy_hook;
            if (fail_copy_after >= 0 && copy_calls >= fail_copy_after) {
                if (fail_copy_once) {
                    fail_copy_after = -1;
                    fail_copy_once  = false;
                }
                should_fail_copy = true;
            } else {
                if (n > max_copy_bytes_seen) max_copy_bytes_seen = n;
                if (!g_forbid_new_on_thread && g_fail_new_after < 0) {
                    copy_log.push_back({dst, n});
                    copy_src_log.push_back({src, n});
                }
                if (delayed_copy_queue_raw && l.queue == q4_queue_copy && n > 0u && dst != nullptr && src != nullptr) {
                    const uint8_t *sb = static_cast<const uint8_t *>(src);
                    PendingRawCopy prc{};
                    prc.dst   = dst;
                    prc.src   = sb;
                    prc.bytes = n;
                    prc.ev    = -1;
                    prc.polls = 0;
                    prc.expected_bytes.assign(sb, sb + n);
                    pending_copy_q_raw.push_back(std::move(prc));
                    deferred = true;
                    if (throw_after_copy_queue_enqueue) {
                        throw_after_copy_queue_enqueue = false;
                        post_copyq_throw               = true;
                    }
                } else if (delayed_pos_copy && n == sizeof(int32_t) && dst != nullptr && src != nullptr) {
                    pending_pos_copies.push_back(PendingPosCopy{dst, static_cast<const int32_t *>(src), -1, 0});
                    deferred = true;
                    if (throw_after_delayed_pos_reg) {
                        throw_after_delayed_pos_reg = false;
                        post_reg_throw = true;
                    }
                }
            }
        }
        if (hook) hook(dst, src, n);
        if (should_fail_copy) {
            throw q4::error("injected GPU copy failure");
        }
        if (post_copyq_throw) {
            throw q4::error("injected post-enqueue copy-queue DMA error");
        }
        if (post_reg_throw) {
            throw q4::error("injected post-enqueue async copy error");
        }
        if (!deferred && n > 0u && dst && src) std::memcpy(dst, src, n);
    }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0u && dst && src) std::memcpy(dst, src, n);
    }
    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        {
            std::lock_guard<std::mutex> lk(ops_mu_);
            if (retain_freed_for_uaf_check && dst != nullptr && freed_ptrs.count(dst) != 0u) {
                ++uaf_hits;
            }
            if (fail_fill_at >= 0 && total_fills == fail_fill_at) {
                fail_fill_at = -1;
                ++fill_throw_count;
                throw q4::error("injected GPU fill failure");
            }
            ++total_fills;
        }
        if (n > 0u && dst) std::memset(dst, byte, n);
    }
    int event_record(const q4_launch &l) override {
        std::lock_guard<std::mutex> lk(ops_mu_);
        if (l.queue == q4_queue_copy && fail_next_copy_event_record) {
            fail_next_copy_event_record = false;
            ++event_record_throw_count;
            throw q4::error("injected GPU copy-queue event_record failure");
        }
        if (fail_next_event_record || (fail_event_record_at >= 0 && total_event_records == fail_event_record_at)) {
            fail_next_event_record = false;
            fail_event_record_at   = -1;
            ++event_record_throw_count;
            throw q4::error("injected GPU event_record failure");
        }
        ++total_event_records;
        int ev = 0;
        if (allow_zero_event_handle && !issued_zero_event) {
            ev                = 0;
            issued_zero_event = true;
        } else {
            ev = ++next_ev_id_;
        }
        if (!g_forbid_new_on_thread && g_fail_new_after < 0) {
            live_events.insert(ev);
        }
        if (l.queue == q4_queue_copy) {
            for (auto &pc : pending_copy_q_raw) {
                if (pc.ev < 0) pc.ev = ev;
            }
        } else {
            for (auto &pc : pending_pos_copies) {
                if (pc.ev < 0) pc.ev = ev;
            }
        }
        return ev;
    }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int ev) override {
        std::lock_guard<std::mutex> lk(ops_mu_);
        if (!g_forbid_new_on_thread && g_fail_new_after < 0) {
            ++event_done_calls[ev];
        }
        if (delay_compute_event_zero && ev == 0 && zero_event_polls == 0) {
            ++zero_event_polls;
            return false;
        }
        bool matched_raw = false;
        for (auto &pc : pending_copy_q_raw) {
            if (pc.ev != ev) continue;
            matched_raw = true;
            if (pc.polls == 0) {
                ++pc.polls;
                return false;
            }
        }
        if (matched_raw) {
            auto it = pending_copy_q_raw.begin();
            while (it != pending_copy_q_raw.end()) {
                if (it->ev == ev) {
                    if (std::memcmp(it->src, it->expected_bytes.data(), it->bytes) != 0) {
                        ++copy_queue_corruption_hits;
                    }
                    std::memcpy(it->dst, it->src, it->bytes);
                    ++copy_queue_drained_count;
                    it = pending_copy_q_raw.erase(it);
                } else {
                    ++it;
                }
            }
        }
        bool matched = false;
        for (auto &pc : pending_pos_copies) {
            if (pc.ev != ev) continue;
            matched = true;
            if (pc.polls == 0) {
                ++pc.polls;
                ++delayed_pos_fenced_waits;
                return false;
            }
        }
        if (matched) {
            auto it = pending_pos_copies.begin();
            while (it != pending_pos_copies.end()) {
                if (it->ev == ev) {
                    const int32_t v = *it->src;
                    std::memcpy(it->dst, &v, sizeof(v));
                    delayed_pos_written_vals.push_back(v);
                    it = pending_pos_copies.erase(it);
                } else {
                    ++it;
                }
            }
        }
        return true;
    }
    void event_free(int ev) override {
        std::lock_guard<std::mutex> lk(ops_mu_);
        if (!g_forbid_new_on_thread && g_fail_new_after < 0) {
            ++event_free_calls[ev];
            live_events.erase(ev);
        }
    }
    void sync(const q4_launch &l) override {
        std::lock_guard<std::mutex> lk(ops_mu_);
        if (l.queue == q4_queue_copy && fail_next_copy_sync) {
            fail_next_copy_sync = false;
            ++sync_throw_count;
            throw q4::error("injected GPU copy-queue sync failure");
        }
        if (fail_next_sync || (fail_sync_at >= 0 && total_syncs == fail_sync_at)) {
            fail_next_sync = false;
            fail_sync_at   = -1;
            ++sync_throw_count;
            throw q4::error("injected GPU sync failure");
        }
        if (l.queue == q4_queue_copy) {
            for (const auto &pc : pending_copy_q_raw) {
                if (std::memcmp(pc.src, pc.expected_bytes.data(), pc.bytes) != 0) {
                    ++copy_queue_corruption_hits;
                }
                std::memcpy(pc.dst, pc.src, pc.bytes);
                ++copy_queue_drained_count;
            }
            pending_copy_q_raw.clear();
            ++copy_syncs;
        } else {
            for (const auto &pc : pending_pos_copies) {
                const int32_t v = *pc.src;
                std::memcpy(pc.dst, &v, sizeof(v));
                delayed_pos_written_vals.push_back(v);
            }
            pending_pos_copies.clear();
            ++compute_syncs;
        }
        ++total_syncs;
        if (!g_forbid_new_on_thread) events.push_back("sync");
    }
    void graph_begin(const q4_launch &) override {}
    int graph_end(const q4_launch &) override {
        std::lock_guard<std::mutex> lk(ops_mu_);
        return ++next_gid_;
    }
    void graph_launch(const q4_launch &, int) override {
        std::lock_guard<std::mutex> lk(ops_mu_);
        ++total_graph_launches;
    }
    void graph_free(int) override {
        std::lock_guard<std::mutex> lk(ops_mu_);
        ++total_graph_frees;
        if (!g_forbid_new_on_thread && g_fail_new_after < 0) events.push_back("graph_free");
    }

    // Helper: stamp sentinel byte into every live device allocation matching any size in `target_sizes`.
    std::vector<std::pair<void *, size_t>> stamp_device_bufs_of_sizes(
        const std::vector<size_t> &target_sizes, uint8_t sentinel) {
        std::vector<std::pair<void *, size_t>> stamped;
        for (const auto &kv : live_map) {
            if (kv.second.kind != q4_mem::device) continue;
            if (std::find(target_sizes.begin(), target_sizes.end(), kv.second.bytes) != target_sizes.end()) {
                std::memset(kv.first, sentinel, kv.second.bytes);
                stamped.push_back({kv.first, kv.second.bytes});
            }
        }
        return stamped;
    }
    static bool all_bufs_zeroed(const std::vector<std::pair<void *, size_t>> &bufs) {
        for (const auto &b : bufs) {
            const uint8_t *p = static_cast<const uint8_t *>(b.first);
            for (size_t i = 0; i < b.second; ++i) {
                if (p[i] != 0u) return false;
            }
        }
        return !bufs.empty();
    }
    bool any_live_device_buf_contains(uint8_t byte) const {
        for (const auto &kv : live_map) {
            if (kv.second.kind != q4_mem::device) continue;
            const uint8_t *p = static_cast<const uint8_t *>(kv.first);
            for (size_t i = 0; i < kv.second.bytes; ++i) {
                if (p[i] == byte) return true;
            }
        }
        return false;
    }

    void mm(const q4_launch &, const q4a_mm &a) override {
        if (!simulate_ds4_dataflow || a.x == nullptr || a.y == nullptr || a.w.n_out <= 0 || a.w.n_in <= 0 || a.T <= 0) {
            return;
        }
        const int32_t ld_x = a.ldx > 0 ? a.ldx : a.w.n_in;
        const int32_t ld_y = a.ldy > 0 ? a.ldy : a.w.n_out;
        for (int32_t r = 0; r < a.T; ++r) {
            const float *xr = a.x + static_cast<size_t>(r) * ld_x;
            float       *yr = a.y + static_cast<size_t>(r) * ld_y;
            for (int32_t o = 0; o < a.w.n_out; ++o) {
                const float v0 = xr[o % a.w.n_in];
                const float v1 = xr[(o + 7) % a.w.n_in];
                yr[o] = v0 * (1.0f + 0.01f * static_cast<float>(o)) + 0.25f * v1;
            }
        }
    }
    void quant_q8(const q4_launch &, const q4a_mm &) override {}
    void norm(const q4_launch &, const q4a_norm &) override {}
    void rope(const q4_launch &, const q4a_rope &) override {}
    void elem(const q4_launch &, const q4a_elem &) override {}
    void steer(const q4_launch &, const q4a_steer &) override {}
    void hc_up_mix(const q4_launch &, const q4a_hc &) override {}
    void hc_combine(const q4_launch &, const q4a_hc &) override {}
    void router(const q4_launch &, const q4a_router &) override {}
    void moe_count(const q4_launch &, const q4a_moe &) override {}
    void moe_scan(const q4_launch &, const q4a_moe &) override {}
    void moe_fill(const q4_launch &, const q4a_moe &) override {}
    void moe_up(const q4_launch &, const q4a_moe &) override {}
    void moe_down(const q4_launch &, const q4a_moe &) override {}
    void attn_prep(const q4_launch &, const q4a_attn_prep &) override {}
    void qsa_pool(const q4_launch &, const q4a_qsa &) override {}
    void qsa_score(const q4_launch &, const q4a_qsa &) override {}
    void qsa_topk(const q4_launch &, const q4a_qsa &) override {}
    void attn(const q4_launch &, const q4a_attn &) override {}
    void attn_merge(const q4_launch &, const q4a_attn &) override {}
    void gdn_conv(const q4_launch &, const q4a_gdn &) override {}
    void gdn_prep(const q4_launch &, const q4a_gdn &) override {}
    void gdn_scan(const q4_launch &, const q4a_gdn &) override {}
    void gdn_wy(const q4_launch &, const q4a_gdn &) override {}
    void gdn_out(const q4_launch &, const q4a_gdn &) override {}
    void ple_gate(const q4_launch &, const q4a_ple &) override {}
    void ple_conv(const q4_launch &, const q4a_ple &) override {}
    void embed(const q4_launch &, const q4a_head &) override {}
    void mtp_in(const q4_launch &, const q4a_head &) override {}
    void draft_pick(const q4_launch &, const q4a_head &) override {}
    void decode_rows(const q4_launch &, const q4a_mm &a) override {
        if (!simulate_ds4_dataflow || a.w.data == nullptr || a.y == nullptr ||
            a.w.n_out <= 0 || a.w.n_in <= 0 || a.w.row_bytes == 0u) {
            return;
        }
        const int32_t ld_y = a.ldy > 0 ? a.ldy : a.w.n_in;
        for (int32_t r = 0; r < a.w.n_out; ++r) {
            const uint8_t *src_row = a.w.data + static_cast<size_t>(r) * a.w.row_bytes;
            float         *dst_row = a.y + static_cast<size_t>(r) * ld_y;
            if (a.w.type == 0u && a.w.row_bytes >= static_cast<size_t>(a.w.n_in) * sizeof(float)) {
                std::memcpy(dst_row, src_row, static_cast<size_t>(a.w.n_in) * sizeof(float));
            } else {
                for (int32_t c = 0; c < a.w.n_in; ++c) {
                    dst_row[c] = (static_cast<float>(src_row[static_cast<size_t>(c) % a.w.row_bytes]) - 128.0f) * 0.01f;
                }
            }
        }
    }
    void selftest(const q4_launch &, const q4a_selftest &) override {}
    void norm_rope_ext(const q4_launch &, const maya_norm_rope_desc &) override {}
    void epilogue_ext(const q4_launch &, const maya_epilogue_desc &) override {}
    void kda_ext(const q4_launch &, const maya_kda_desc &) override {}
    void mla_ext(const q4_launch &, const maya_mla_desc &) override {}
    void msa_ext(const q4_launch &, const maya_msa_desc &) override {}
    void swa_ext(const q4_launch &, const maya_swa_desc &) override {}
    void hc_stream_ext(const q4_launch &, const maya_hc_stream_desc &) override {}
    void kv_step_ext(const q4_launch &, const maya_kv_step_desc &) override {}
    void ik2_ext(const q4_launch &, const q4a_ik2 &a) override {
        if (!simulate_ds4_dataflow || a.op != q4_ik2_embed_norm || !a.out || !a.w_d.data || a.E <= 0 || a.T <= 0) {
            return;
        }
        const int32_t tok = (a.d_tok != nullptr) ? *a.d_tok : a.pos0;
        if (tok >= 0 && tok < a.w_d.n_out) {
            const uint8_t *row = a.w_d.data + static_cast<size_t>(tok) * static_cast<size_t>(a.w_d.row_bytes);
            std::memcpy(a.out, row, static_cast<size_t>(a.E) * sizeof(float));
        }
    }
    void nc_ext(const q4_launch &, const q4a_nc &) override {}
    void glm53_ext(const q4_launch &, const q4a_glm53 &) override {}
    void ds4_ext(const q4_launch &, const q4a_ds4 &a) override {
        bool sim = false;
        {
            std::lock_guard<std::mutex> lk(ops_mu_);
            if (fail_ds4_ext_at >= 0 && total_ds4_ext == fail_ds4_ext_at) {
                fail_ds4_ext_at = -1;
                throw q4::error("injected GPU ds4_ext failure");
            }
            ++total_ds4_ext;
            sim = simulate_ds4_dataflow;
        }
        if (!sim || a.T <= 0) return;
        if (a.op == q4_ds4_moe_down && a.out && a.w_g.n_out > 0) {
            const size_t n = static_cast<size_t>(a.T) * static_cast<size_t>(a.w_g.n_out);
            if (a.x2) {
                std::memcpy(a.out, a.x2, n * sizeof(float));
            } else {
                std::memset(a.out, 0, n * sizeof(float));
            }
            return;
        }
        if (a.E <= 0) return;
        const int32_t hc = a.HC > 0 ? a.HC : 1;
        if (a.op == q4_ds4_hc_init && a.x && a.out) {
            for (int32_t t = 0; t < a.T; ++t) {
                for (int32_t s = 0; s < hc; ++s) {
                    std::memcpy(a.out + (static_cast<size_t>(t) * hc + s) * a.E,
                                a.x + static_cast<size_t>(t) * a.E, static_cast<size_t>(a.E) * sizeof(float));
                }
            }
        } else if (a.op == q4_ds4_hc_pre_norm && a.x && a.out) {
            for (int32_t t = 0; t < a.T; ++t) {
                std::memcpy(a.out + static_cast<size_t>(t) * a.E,
                            a.x + static_cast<size_t>(t) * hc * a.E, static_cast<size_t>(a.E) * sizeof(float));
            }
        } else if (a.op == q4_ds4_swiglu_clamp && a.x && a.x2 && a.out) {
            const size_t n = static_cast<size_t>(a.T) * static_cast<size_t>(a.E);
            for (size_t i = 0; i < n; ++i) {
                a.out[i] = 0.5f * a.x[i] + 0.25f * a.x2[i];
            }
        } else if (a.op == q4_ds4_hc_post && a.x2 && a.out) {
            const size_t n = static_cast<size_t>(a.T) * hc * a.E;
            for (size_t i = 0; i < n; ++i) {
                const float add = a.x ? (0.125f * a.x[i % (static_cast<size_t>(a.T) * a.E)]) : 0.0f;
                a.out[i] = a.x2[i] + add;
            }
        } else if (a.op == q4_ds4_engram_decode && a.mode == 0 && a.x && a.out) {
            for (int32_t r = 0; r < a.T; ++r) {
                const float m = a.x[r];
                float *row = a.out + static_cast<size_t>(r) * a.E;
                for (int32_t c = 0; c < a.E; ++c) row[c] *= m;
            }
        } else if (a.op == q4_ds4_engram_gate && a.x && a.out) {
            for (int32_t t = 0; t < a.T; ++t) {
                const float *xr = a.x + static_cast<size_t>(t) * a.E;
                for (int32_t s = 0; s < hc; ++s) {
                    float *dst = a.out + (static_cast<size_t>(t) * hc + s) * a.E;
                    for (int32_t c = 0; c < a.E; ++c) dst[c] += 0.125f * xr[c];
                }
            }
        }
    }
    void hy4_ext(const q4_launch &l, const q4a_hy4 &a) override {
        int sleep_us = 0;
        std::function<void(const q4a_hy4 &)> hook;
        std::function<void(const q4_launch &, const q4a_hy4 &)> lhook;
        {
            std::lock_guard<std::mutex> lk(ops_mu_);
            if (delay_hy4_first_calls > 0 && delay_hy4_us > 0) {
                --delay_hy4_first_calls;
                sleep_us = delay_hy4_us;
            }
            // Finding 19: For q4_hy4_kv_store on the compute queue, execute any queued delayed
            // copy targeting a.d_pos in queue order and stamp the actual written KV row so tests
            // can read back both the device KV row and its recorded position directly!
            if (a.op == q4_hy4_kv_store && a.state != nullptr && (a.KL + a.ROT) > 0) {
                if (a.d_pos != nullptr) {
                    auto it = pending_pos_copies.begin();
                    while (it != pending_pos_copies.end()) {
                        if (it->dst == static_cast<const void *>(a.d_pos)) {
                            const int32_t v = *it->src;
                            std::memcpy(it->dst, &v, sizeof(v));
                            delayed_pos_written_vals.push_back(v);
                            it = pending_pos_copies.erase(it);
                        } else {
                            ++it;
                        }
                    }
                }
                const int32_t eff_pos = (a.d_pos != nullptr) ? *a.d_pos : a.pos0;
                const int32_t stride  = a.KL + a.ROT;
                if (eff_pos >= 0 && eff_pos < a.kv_cap) {
                    const float marker = static_cast<float>(eff_pos + 1000);
                    a.state[static_cast<size_t>(eff_pos) * static_cast<size_t>(stride)] = marker;
                    last_hy4_kv_state  = a.state;
                    last_hy4_kv_stride = stride;
                    if (!g_forbid_new_on_thread) {
                        hy4_kv_writes.push_back({eff_pos, marker});
                    }
                }
            }
            hook  = on_hy4_ext_hook;
            lhook = on_hy4_launch_hook;
        }
        if (hook) hook(a);
        if (lhook) lhook(l, a);
        if (sleep_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
        }
    }

private:
    int next_gid_   = 0;
    int next_ev_id_ = 1;
};

void test_r6_gpu_and_state_machines() {
    // 1. Finding 16: CommIdentityTrackState declines graph reuse without immutable lifetime token
    //    (closing zero-replay same-address reuse) AND keeps barrier_acct_tainted sticky across
    //    generation/capacity changes when immutable lifetime cannot be established!
    {
        maya::exec::CommIdentityTrackState st{};
        maya::exec::CommIdentitySample s{};
        s.comm_gen   = 1u;
        s.max_floats = 4096u;
        s.devices    = {0, 1};
        s.has_immutable_token = false;
        uint64_t next_uid = 0u;

        require(!maya::exec::comm_identity_can_reuse_graph(s),
                "F16 graph reuse declined when immutable communicator lifetime token is absent");
        const uint64_t uid1 = maya::exec::comm_identity_observe(st, s, next_uid);
        // Same address, identical fields, zero counted replays -> MUST mint a fresh UID!
        const uint64_t uid2 = maya::exec::comm_identity_observe(st, s, next_uid);
        require(uid1 != 0u && uid2 != uid1,
                "F16 zero-replay same-address recreation without immutable token mints fresh UID");

        // Taint barrier accounting on failed capture; changing comm_gen and max_floats MUST NOT clear taint!
        maya::exec::comm_identity_retire(st, s.counters, /*taint_barrier_acct=*/true);
        require(st.barrier_acct_tainted, "F16 retire with taint marks barrier_acct_tainted");
        s.comm_gen   = 2u;
        s.max_floats = 16384u;
        (void) maya::exec::comm_identity_observe(st, s, next_uid);
        require(st.barrier_acct_tainted,
                "F16 barrier_acct_tainted stays sticky across comm_gen/max_floats changes without immutable token");

        // Only a genuinely new immutable owner token clears taint and enables graph reuse!
        s.has_immutable_token = true;
        s.immutable_token     = 0xA1B2C3D4ull;
        const uint64_t uid3 = maya::exec::comm_identity_observe(st, s, next_uid);
        const uint64_t uid4 = maya::exec::comm_identity_observe(st, s, next_uid);
        require(maya::exec::comm_identity_can_reuse_graph(s) && !st.barrier_acct_tainted && uid3 == uid4,
                "F16 verified immutable lifetime token enables stable graph reuse and clears taint");

        // Finding 16: CommIdentityRegistryCore OOM during registration & retirement returns 0u
        // and conservatively taints barrier accounting (never returning an untainted UID on OOM)!
        {
            maya::exec::CommIdentityRegistryCore reg;
            const void *k1 = reinterpret_cast<const void *>(static_cast<uintptr_t>(0x1001u));
            const void *k2 = reinterpret_cast<const void *>(static_cast<uintptr_t>(0x2002u));
            uint64_t oom_uid = 999u;
            {
                ScopedFailNewAfter fna(0);
                oom_uid = reg.observe_key(k1, s);
            }
            require(oom_uid == 0u && reg.is_barrier_tainted(k1) && reg.is_barrier_tainted(k2),
                    "F16 CommIdentityRegistryCore OOM during observe_key returns 0u and taints barrier accounting");

            maya::exec::CommIdentityRegistryCore reg2;
            const uint64_t ok_uid = reg2.observe_key(k1, s);
            require(ok_uid != 0u && !reg2.is_barrier_tainted(k1),
                    "F16 fresh CommIdentityRegistryCore registers verified immutable token cleanly");
            {
                ScopedFailNewAfter fna(0);
                reg2.retire_key(k2, s.counters, /*taint_barrier_acct=*/false);
            }
            require(reg2.is_barrier_tainted(k2) && reg2.is_barrier_tainted(k1),
                    "F16 CommIdentityRegistryCore OOM during retire_key conservatively taints barrier accounting");
        }
    }

    // 2. Finding 42: Token-scaled graph replay reduction element count (1-row, padded multi-row, overflow)!
    {
        require(maya::exec::compute_graph_replay_reduction_floats(1u, 4096ull) == 4096ull &&
                    maya::exec::compute_graph_replay_reduction_floats(4u, 4096ull) == 16384ull &&
                    maya::exec::compute_graph_replay_reduction_floats(4u, UINT64_MAX) == 0ull,
                "F42 compute_graph_replay_reduction_floats scales by actual exec_tokens and guards overflow");
    }

    // 3. Finding 38: LIVE gpu_model DS4 set_kv_format validates every public enumerator at config time,
    //    preserves prior format on failure, and produces recoverable error (NEVER std::terminate)!
    {
        ScopedTempDir g_tmp("maya_p5b_gpu_r6");
        const std::string ds4_path = g_tmp.file("mini_ds4_gpu.gguf");
        write_mini_ds4_gguf(ds4_path);
        MiniModelFixture fx_ds4(ds4_path);
        FaultyGpuDevOps dev_ops;
        auto gm = fx_ds4.make_gpu_model(dev_ops, /*repeatable=*/true);

        // Every supported DS4 format succeeds on set_kv_format AND kv_per_input_bytes()!
        for (maya_kv_format good_fmt : {MAYA_KV_F32, MAYA_KV_F16, MAYA_KV_Q8, MAYA_KV_FP8, MAYA_KV_MLA_FP4}) {
            gm.set_kv_format(good_fmt);
            require(gm.kv_format() == good_fmt && gm.kv_per_input_bytes() > 0u,
                    "F38 DS4 gpu_model accepts supported KV format and computes kv_per_input_bytes cleanly");
        }
        // Set known good format MAYA_KV_F16, then test EVERY unsupported enumerator!
        gm.set_kv_format(MAYA_KV_F16);
        for (maya_kv_format bad_fmt : {MAYA_KV_FP4, MAYA_KV_MLA_FP8, MAYA_KV_FP4_HADAMARD, static_cast<maya_kv_format>(99)}) {
            bool threw_bad = false;
            try {
                gm.set_kv_format(bad_fmt);
            } catch (const std::exception &) {
                threw_bad = true;
            }
            require(threw_bad && gm.kv_format() == MAYA_KV_F16 && gm.kv_per_input_bytes() > 0u,
                    "F38 DS4 gpu_model rejects unsupported KV format with recoverable error and keeps prior format");
        }

        // 4. Findings 37 & 02: LIVE gpu_model IK2 aligned (KVH=2 -> 768 B) AND unaligned (KVH=1 -> 384 B logical
        //    vs 512 B 256B-rounded alloc!) round-trips, legacy 512B-padded decode, and cold pos=0 clear!
        {
            require(maya::exec::legacy_aligned_fixed_bytes(384u) == 512u &&
                        maya::exec::legacy_aligned_fixed_bytes(768u) == 768u &&
                        maya::exec::fixed_slice_matches_logical_or_legacy(384u, 384u) &&
                        maya::exec::fixed_slice_matches_logical_or_legacy(512u, 384u) &&
                        !maya::exec::fixed_slice_matches_logical_or_legacy(400u, 384u),
                    "F37 fixed_slice_matches_logical_or_legacy accepts exact 384B and legacy 512B, rejects 400B");

            for (uint32_t kvh : {2u, 1u}) {
                const std::string ik_path = g_tmp.file(kvh == 1u ? "mini_ik2_unaligned.gguf" : "mini_ik2_aligned.gguf");
                write_mini_ik2_gguf_ex(ik_path, kvh);
                MiniModelFixture fx_ik(ik_path);
                FaultyGpuDevOps ik_ops;
                auto ik_gm = fx_ik.make_gpu_model(ik_ops, /*repeatable=*/true);
                const uint32_t toks[2] = {3u, 5u};
                (void) ik_gm.forward(toks, 2u);
                std::vector<uint8_t> fx_blob, full_blob;
                ik_gm.save_fixed_state(fx_blob);
                ik_gm.save_state(full_blob);

                // Parse Q4RF fixed body and verify emitted ik2_k_hist length equals exact logical size
                // (384 B for KVH=1, 768 B for KVH=2 - NEVER 512 B padded alloc size!).
                const size_t exp_kh = static_cast<size_t>(3u * kvh * 32u * sizeof(float));
                maya::exec::StateReader rr(fx_blob.data(), fx_blob.size());
                (void) rr.u32(); (void) rr.u32(); (void) rr.str();
                for (int k = 0; k < 8; ++k) (void) rr.u32();
                (void) rr.u64();
                (void) rr.u32(); (void) rr.u32();  // hy4_hist=0, ds4_ctoks=0
                const uint32_t nl = rr.u32();
                require(nl == 4u, "F37 GPU fixed body has 4 layers");
                (void) rr.u8(); { size_t sn = 0; (void) rr.slice(sn); }  // kda
                const uint8_t ik_init = rr.u8();
                const size_t kh_off = rr.offset();
                size_t got_kh = 0u;
                (void) rr.slice(got_kh);
                const size_t kh_end = rr.offset();
                require(ik_init == 1u && got_kh == exp_kh,
                        "F37 GPU write_fixed_body emits exact logical bytes (384B unaligned / 768B aligned, never 512B)");

                // Same-model round-trip for BOTH Q4RF restore_fixed_state AND Q4RS load_state!
                ik_gm.restore_fixed_state(fx_blob.data(), fx_blob.size());
                ik_gm.load_state(full_blob.data(), full_blob.size());
                require(ik_gm.position() == 2u, "F37 GPU aligned/unaligned Q4RF and Q4RS round-trip cleanly");

                // Unaligned KVH=1 legacy 512-byte padded record MUST be accepted cleanly (consuming full
                // 512B framing and uploading ONLY the 384B logical prefix, NEVER the 128B 0xEE padding tail!)
                // on BOTH Q4RF restore_fixed_state AND Q4RS load_state, while 400B is rejected!
                if (kvh == 1u) {
                    std::vector<uint8_t> padded(512u, 0xEEu);
                    std::fill(padded.begin(), padded.begin() + 384, static_cast<uint8_t>(0x22u));

                    std::vector<uint8_t> legacy_512(fx_blob.begin(), fx_blob.begin() + static_cast<ptrdiff_t>(kh_off));
                    {
                        maya::exec::StateWriter lw(legacy_512);
                        lw.bytes(padded.data(), padded.size());
                    }
                    legacy_512.insert(legacy_512.end(), fx_blob.begin() + static_cast<ptrdiff_t>(kh_end), fx_blob.end());
                    ik_ops.copy_log.clear();
                    ik_gm.restore_fixed_state(legacy_512.data(), legacy_512.size());
                    auto check_384_prefix_only = [&]() -> bool {
                        bool found_384 = false;
                        for (const auto &rec : ik_ops.copy_log) {
                            if (rec.second == 512u) return false;
                            if (rec.second == 384u && rec.first != nullptr) {
                                auto it = ik_ops.live_map.find(rec.first);
                                if (it == ik_ops.live_map.end() || it->second.bytes < 512u) continue;
                                const uint8_t *p = static_cast<const uint8_t *>(rec.first);
                                bool prefix_22 = true;
                                for (size_t i = 0; i < 384u; ++i) {
                                    if (p[i] != 0x22u) { prefix_22 = false; break; }
                                }
                                if (!prefix_22) continue;
                                for (size_t i = 384u; i < it->second.bytes; ++i) {
                                    if (p[i] == 0xEEu) return false;
                                }
                                found_384 = true;
                            }
                        }
                        return found_384;
                    };
                    require(ik_gm.position() == 2u && check_384_prefix_only(),
                            "F37/F21 GPU restore_fixed_state accepts legacy 512B record, uploads ONLY 384B logical prefix (zero 0xEE tail)");

                    // Also verify padded legacy 512B full Q4RS load_state!
                    maya::exec::StateReader fr(full_blob.data(), full_blob.size());
                    (void) fr.u32(); (void) fr.u32(); (void) fr.str();
                    for (int k = 0; k < 8; ++k) (void) fr.u32();
                    (void) fr.u64();
                    (void) fr.u32(); (void) fr.u32(); (void) fr.u32();
                    (void) fr.u8(); { size_t sn = 0; (void) fr.slice(sn); }
                    (void) fr.u8();
                    const size_t fkh_off = fr.offset();
                    { size_t sn = 0; (void) fr.slice(sn); }
                    const size_t fkh_end = fr.offset();
                    std::vector<uint8_t> legacy_full_512(full_blob.begin(),
                                                         full_blob.begin() + static_cast<ptrdiff_t>(fkh_off));
                    {
                        maya::exec::StateWriter lfw(legacy_full_512);
                        lfw.bytes(padded.data(), padded.size());
                    }
                    legacy_full_512.insert(legacy_full_512.end(),
                                           full_blob.begin() + static_cast<ptrdiff_t>(fkh_end), full_blob.end());
                    ik_ops.copy_log.clear();
                    ik_gm.load_state(legacy_full_512.data(), legacy_full_512.size());
                    require(ik_gm.position() == 2u && check_384_prefix_only(),
                            "F37/F21 GPU load_state accepts legacy 512B padded full image and uploads ONLY 384B logical prefix");

                    std::vector<uint8_t> bad_400(fx_blob.begin(), fx_blob.begin() + static_cast<ptrdiff_t>(kh_off));
                    maya::exec::StateWriter bw(bad_400);
                    std::vector<uint8_t> wrong(400u, 0x33u);
                    bw.bytes(wrong.data(), wrong.size());
                    bad_400.insert(bad_400.end(), fx_blob.begin() + static_cast<ptrdiff_t>(kh_end), fx_blob.end());
                    bool rej_400 = false;
                    try { ik_gm.restore_fixed_state(bad_400.data(), bad_400.size()); }
                    catch (const std::exception &) { rej_400 = true; }
                    require(rej_400, "F37 GPU restore_fixed_state rejects invalid 400B fixed slice");

                    // Finding 02: Loading a cold (pos=0, init=false) Q4RF over a used GPU owner issues explicit zero fills!
                    auto cold_gm = fx_ik.make_gpu_model(ik_ops, /*repeatable=*/true);
                    std::vector<uint8_t> cold_fx;
                    cold_gm.save_fixed_state(cold_fx);
                    const int fills_before = ik_ops.total_fills;
                    ik_gm.restore_fixed_state(cold_fx.data(), cold_fx.size());
                    require(ik_gm.position() == 0u && ik_ops.total_fills > fills_before,
                            "F02 loading cold pos=0 fixed image over used GPU owner explicitly clears reused buffers");
                }
            }
        }

        // 5. Finding 39: LIVE gpu_model generic load_state growth with copy failure & late alloc failure!
        //    Proves ZERO leaked allocations (exact live_allocs + device_bytes_allocated balance!),
        //    live owner stays intact on failure, AND graphs are retired BEFORE releasing old buffers!
        {
            const std::string gqa_path = g_tmp.file("mini_gqa_f39.gguf");
            const maya::recipe::layer_recipe gqa4[4] = {
                {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                 static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
                {maya::recipe::mixer_gqa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                 static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_ple)},
                {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                 static_cast<uint8_t>(maya::recipe::flag_moe)},
                {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                 static_cast<uint8_t>(maya::recipe::flag_moe)},
            };
            write_mini_ring_gguf(gqa_path, "qwen38", "qwen38", gqa4,
                                 maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel, 0u);
            MiniModelFixture fx_gqa(gqa_path);

            // Build a pos=70 saved state blob (> default initial cache_cap=64!) to trigger real growth on load_state!
            FaultyGpuDevOps src_ops;
            auto src_gm = fx_gqa.make_gpu_model(src_ops, /*repeatable=*/true);
            std::vector<uint32_t> p70(70u, 3u);
            (void) src_gm.forward(p70.data(), static_cast<uint32_t>(p70.size()));
            std::vector<uint8_t> blob_p70;
            src_gm.save_state(blob_p70);

            // Populate destination owner at pos=2 (initial cache_cap=64), then inject faults during load_state(p70)!
            FaultyGpuDevOps dst_ops;
            auto dst_gm = fx_gqa.make_gpu_model(dst_ops, /*repeatable=*/true);
            const uint32_t p2[2] = {5u, 7u};
            (void) dst_gm.forward(p2, 2u);
            std::vector<uint8_t> orig_saved_p2;
            dst_gm.save_state(orig_saved_p2);
            const int      live_before  = dst_ops.live_allocs;
            const uint64_t bytes_before = dst_gm.stats().device_bytes_allocated;
            const uint64_t live_st_bef  = dst_gm.stats().live_device_allocs;

            // (a) Copy failure during staged replacement allocation: ZERO leaked allocs, original buffer contents preserved!
            dst_ops.fail_copy_after = dst_ops.copy_calls + 1;
            bool copy_threw = false;
            try { dst_gm.load_state(blob_p70.data(), blob_p70.size()); }
            catch (const std::exception &) { copy_threw = true; }
            dst_ops.fail_copy_after = -1;
            std::vector<uint8_t> after_copy_fail_p2;
            dst_gm.save_state(after_copy_fail_p2);
            require(copy_threw && dst_gm.position() == 2u &&
                        after_copy_fail_p2 == orig_saved_p2 &&
                        dst_ops.live_allocs == live_before &&
                        dst_gm.stats().live_device_allocs == live_st_bef &&
                        dst_gm.stats().device_bytes_allocated == bytes_before,
                    "F39 GPU copy failure during load_state growth leaks ZERO allocations and preserves original buffer contents");

            // (b) Late allocation failure on a later layer (after 5 staged allocs succeed!): ZERO leaked allocs & intact contents!
            dst_ops.fail_alloc_after = dst_ops.total_allocs + 5;
            bool alloc_threw = false;
            try { dst_gm.load_state(blob_p70.data(), blob_p70.size()); }
            catch (const std::exception &) { alloc_threw = true; }
            dst_ops.fail_alloc_after = -1;
            std::vector<uint8_t> after_alloc_fail_p2;
            dst_gm.save_state(after_alloc_fail_p2);
            require(alloc_threw && dst_gm.position() == 2u &&
                        after_alloc_fail_p2 == orig_saved_p2 &&
                        dst_ops.live_allocs == live_before &&
                        dst_gm.stats().live_device_allocs == live_st_bef &&
                        dst_gm.stats().device_bytes_allocated == bytes_before,
                    "F39 GPU late allocation failure during load_state growth rolls back all staged allocs and preserves contents");

            // (c) Retry without faults succeeds cleanly!
            dst_gm.load_state(blob_p70.data(), blob_p70.size());
            require(dst_gm.position() == 70u && dst_ops.live_allocs == live_before,
                    "F39 GPU retry after failed growth succeeds cleanly with balanced live allocation count");

            // (d) Finding 39/21: Verify retirement-before-release ordering across ALL THREE paths:
            //     (d1) Generic GQA/SWA staged load_state growth: staged allocs -> retire sync -> old buffer release!
            //     (d2) Native StepGraph + batch_step_graph_ (nc_real_, repeatable=false): graph_free < old buffer release!
            //     (d3) Native IK2 step graph (repeatable=false): graph_free < old buffer release!
            {
                FaultyGpuDevOps gen_src_ops;
                auto gen_src_gm = fx_gqa.make_gpu_model(gen_src_ops, /*repeatable=*/false);
                (void) gen_src_gm.forward(p70.data(), static_cast<uint32_t>(p70.size()));
                std::vector<uint8_t> blob_p70_nr;
                gen_src_gm.save_state(blob_p70_nr);
                FaultyGpuDevOps gen_ord_ops;
                auto gen_ord_gm = fx_gqa.make_gpu_model(gen_ord_ops, /*repeatable=*/false);
                const uint32_t gt1 = 3u;
                (void) gen_ord_gm.forward(&gt1, 1u);
                gen_ord_ops.events.clear();
                gen_ord_gm.load_state(blob_p70_nr.data(), blob_p70_nr.size());
                size_t first_gen_alloc = std::string::npos, gen_sync_before_rel = std::string::npos,
                       first_gen_rel = std::string::npos;
                for (size_t ei = 0; ei < gen_ord_ops.events.size(); ++ei) {
                    if (first_gen_alloc == std::string::npos && gen_ord_ops.events[ei] == "alloc") first_gen_alloc = ei;
                    if (first_gen_rel == std::string::npos && gen_ord_ops.events[ei] == "release") first_gen_rel = ei;
                    if (first_gen_rel == std::string::npos && first_gen_alloc != std::string::npos &&
                        gen_ord_ops.events[ei] == "sync") {
                        gen_sync_before_rel = ei;
                    }
                }
                require(first_gen_alloc != std::string::npos && gen_sync_before_rel != std::string::npos &&
                            first_gen_rel != std::string::npos && first_gen_alloc < gen_sync_before_rel &&
                            gen_sync_before_rel < first_gen_rel,
                        "F39/F21 generic GQA/SWA staged load_state proves staged allocs -> retire sync -> old buffer release");

                const std::string nc_ord_path = g_tmp.file("mini_nc_graph_order.gguf");
                write_mini_nc_real_gguf(nc_ord_path);
                MiniModelFixture fx_nco(nc_ord_path);
                FaultyGpuDevOps nco_src_ops;
                auto nco_src = fx_nco.make_gpu_model(nco_src_ops, /*repeatable=*/false);
                std::vector<uint32_t> ncp260(260u, 3u);
                (void) nco_src.forward(ncp260.data(), static_cast<uint32_t>(ncp260.size()));
                std::vector<uint8_t> nc_ord_blob_260;
                nco_src.save_state(nc_ord_blob_260);
                FaultyGpuDevOps nco_ops;
                nco_ops.integrated_dev = true;
                auto nco_gm = fx_nco.make_gpu_model(nco_ops, /*repeatable=*/false);
                (void) nco_gm.forward(&gt1, 1u);  // captures generic StepGraph at cap=256!
                nco_ops.events.clear();
                nco_gm.load_state(nc_ord_blob_260.data(), nc_ord_blob_260.size());
                size_t nc_gf = std::string::npos, nc_rel = std::string::npos;
                for (size_t ei = 0; ei < nco_ops.events.size(); ++ei) {
                    if (nc_gf == std::string::npos && nco_ops.events[ei] == "graph_free") nc_gf = ei;
                    if (nc_rel == std::string::npos && nco_ops.events[ei] == "release") nc_rel = ei;
                }
                require(nc_gf != std::string::npos && nc_rel != std::string::npos && nc_gf < nc_rel,
                        "F39/F21 StepGraph FaultyGpuDevOps event log proves graph_free strictly precedes old buffer release");

                const std::string ik_ord_path = g_tmp.file("mini_ik2_graph_order.gguf");
                write_mini_ik2_gguf_ex(ik_ord_path, 2u);
                MiniModelFixture fx_iko(ik_ord_path);
                FaultyGpuDevOps ord_ops;
                auto ord_gm = fx_iko.make_gpu_model(ord_ops, /*repeatable=*/false);
                const uint32_t t1 = 3u;
                (void) ord_gm.forward(&t1, 1u);  // captures ik2_graph_logits_ at initial cap!
                // Now build a pos=260 state blob (> initial cap=256) to force native KV growth!
                FaultyGpuDevOps ord_src_ops;
                auto ord_src = fx_iko.make_gpu_model(ord_src_ops, /*repeatable=*/false);
                std::vector<uint32_t> p260(260u, 3u);
                (void) ord_src.forward(p260.data(), static_cast<uint32_t>(p260.size()));
                std::vector<uint8_t> ik_blob_260;
                ord_src.save_state(ik_blob_260);
                ord_ops.events.clear();
                ord_gm.load_state(ik_blob_260.data(), ik_blob_260.size());
                size_t first_gf = std::string::npos, first_rel = std::string::npos;
                for (size_t ei = 0; ei < ord_ops.events.size(); ++ei) {
                    if (first_gf == std::string::npos && ord_ops.events[ei] == "graph_free") first_gf = ei;
                    if (first_rel == std::string::npos && ord_ops.events[ei] == "release") first_rel = ei;
                }
                require(first_gf != std::string::npos && first_rel != std::string::npos && first_gf < first_rel,
                        "F39/F21 FaultyGpuDevOps event log proves graph_free strictly precedes old buffer release");
            }

            // (e) Finding 02 (P0): DS4 direct split-step (begin -> early finish OOM vs post-device finish OOM),
            //     DS4 forward_embd cancellation between prep and execution, and post-commit prefix-block seal OOM!
            {
                // (e1) DS4 genuine head-only / empty stage (lo == hi == 1): begin -> OOM in
                //      ds4_tp_finish_step preserves exact save_state/save_fixed_state bytes and
                //      allows clean begin -> finish retry (0 required layers on head-only role)!
                {
                    FaultyGpuDevOps ho_ops;
                    auto ho_gm = fx_ds4.make_gpu_model(ho_ops, /*repeatable=*/true);
                    ho_gm.set_stage_roles(6u, 6u, /*is_first=*/false, /*is_last=*/true, /*holds_head=*/true);
                    const uint32_t dinit_ho[2] = {3u, 5u};
                    const uint32_t dnext_ho = 7u;
                    (void) ho_gm.forward(dinit_ho, 2u);
                    std::vector<uint8_t> ho_orig_full, ho_orig_fx;
                    ho_gm.save_state(ho_orig_full);
                    ho_gm.save_fixed_state(ho_orig_fx);
                    ho_gm.ds4_tp_begin_step(&dnext_ho, 1u);
                    bool ho_fin_oom_threw = false;
                    try {
                        ScopedFailNewAfter fna(0);
                        ho_gm.ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &dnext_ho);
                    } catch (const std::exception &) {
                        ho_fin_oom_threw = true;
                    }
                    std::vector<uint8_t> ho_after_pre_full, ho_after_pre_fx;
                    ho_gm.save_state(ho_after_pre_full);
                    ho_gm.save_fixed_state(ho_after_pre_fx);
                    ho_gm.ds4_tp_begin_step(&dnext_ho, 1u);
                    ho_gm.ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &dnext_ho);
                    std::vector<uint8_t> ho_after_retry;
                    ho_gm.save_state(ho_after_retry);
                    require(ho_fin_oom_threw &&
                                ho_after_pre_full == ho_orig_full &&
                                ho_after_pre_fx == ho_orig_fx &&
                                ho_gm.position() == 3u && !ho_after_retry.empty(),
                            "F02 P0 DS4 genuine empty/head-only role permits begin->finish, preserves saves on pre-commit OOM, and retries cleanly");
                }

                // (e2) DS4 non-empty stage: direct begin -> full layer body -> finish OOM:
                //      owner MUST be persistently poisoned (refusing save_state, save_fixed_state, forward) until reset()!
                FaultyGpuDevOps ds4_ops;
                auto ds4_gm = fx_ds4.make_gpu_model(ds4_ops, /*repeatable=*/true);
                const uint32_t dinit[2] = {3u, 5u};
                const uint32_t dnext = 7u;
                (void) ds4_gm.forward(dinit, 2u);
                const uint32_t dnext2 = 9u;
                ds4_gm.ds4_tp_begin_step(&dnext2, 1u);
                ds4_gm.ds4_tp_run_single_stage(1u, 2u);
                bool ds4_post_dev_oom = false;
                try {
                    ScopedFailNewAfter fna(0);
                    ds4_gm.ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &dnext2);
                } catch (const std::exception &) {
                    ds4_post_dev_oom = true;
                }
                bool ds4_save_ref = false, ds4_fx_ref = false, ds4_fwd_ref = false;
                try { std::vector<uint8_t> tmp; ds4_gm.save_state(tmp); } catch (const std::exception &) { ds4_save_ref = true; }
                try { std::vector<uint8_t> tmp; ds4_gm.save_fixed_state(tmp); } catch (const std::exception &) { ds4_fx_ref = true; }
                try { (void) ds4_gm.forward(&dnext2, 1u); } catch (const std::exception &) { ds4_fwd_ref = true; }
                ds4_gm.reset();
                const std::vector<float> ds4_post_reset = ds4_gm.forward(dinit, 2u);
                require(ds4_post_dev_oom && ds4_save_ref && ds4_fx_ref && ds4_fwd_ref &&
                            ds4_gm.position() == 2u && !ds4_post_reset.empty(),
                        "F02 P0 DS4 post-device finish OOM poisons owner (refusing saves and forward) until reset()");

                // (e2b) Finding 02(b) (P0): DS4 pending-step binding, finish-without-pending refusal,
                //       ordinary forward/argmax/all_logits/embd/save refusal while pending, skipped/partial/
                //       out-of-order layer refusal on non-empty stage, and exact token/digest validation!
                {
                    bool fin_no_begin = false;
                    try {
                        ds4_gm.ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &dnext2);
                    } catch (const std::exception &) {
                        fin_no_begin = true;
                    }
                    const uint32_t d_good = 9u;
                    const uint32_t d_wrong = 11u;
                    ds4_gm.ds4_tp_begin_step(&d_good, 1u);
                    bool p_fwd = false, p_arg = false, p_all = false, p_emb = false;
                    bool p_sv = false, p_fx = false, p_dup_begin = false;
                    bool p_skip_all = false, p_ooo_ffn = false, p_ooo_post = false;
                    bool p_part_attn = false, p_part_ffn = false;
                    bool p_bad_cnt = false, p_bad_tok = false;
                    std::vector<float> dummy_emb(64u, 0.1f);
                    try { (void) ds4_gm.forward(&d_good, 1u); } catch (const std::exception &) { p_fwd = true; }
                    try { (void) ds4_gm.forward_argmax(d_good); } catch (const std::exception &) { p_arg = true; }
                    try {
                        std::vector<float> lg;
                        ds4_gm.forward_all(&d_good, 1u, false, &lg, nullptr);
                    } catch (const std::exception &) { p_all = true; }
                    try { (void) ds4_gm.forward_embd(dummy_emb.data(), 1u); } catch (const std::exception &) { p_emb = true; }
                    try { std::vector<uint8_t> s; ds4_gm.save_state(s); } catch (const std::exception &) { p_sv = true; }
                    try { std::vector<uint8_t> s; ds4_gm.save_fixed_state(s); } catch (const std::exception &) { p_fx = true; }
                    try { ds4_gm.ds4_tp_begin_step(&d_good, 1u); } catch (const std::exception &) { p_dup_begin = true; }
                    // Skipped ALL layers & out-of-order sub-phases MUST be refused without advancing position!
                    try {
                        ds4_gm.ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &d_good);
                    } catch (const std::exception &) { p_skip_all = true; }
                    try { (void) ds4_gm.ds4_tp_layer_ffn(0u, 1u, true); } catch (const std::exception &) { p_ooo_ffn = true; }
                    try { ds4_gm.ds4_tp_layer_post_ffn(0u, 1u); } catch (const std::exception &) { p_ooo_post = true; }
                    // Partial layer (attn only -> refused; attn+ffn without post_ffn -> refused)!
                    (void) ds4_gm.ds4_tp_layer_attn(0u, 1u, 2u);
                    try {
                        ds4_gm.ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &d_good);
                    } catch (const std::exception &) { p_part_attn = true; }
                    (void) ds4_gm.ds4_tp_layer_ffn(0u, 1u, true);
                    try {
                        ds4_gm.ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &d_good);
                    } catch (const std::exception &) { p_part_ffn = true; }
                    // Complete layer 0 post_ffn: layers 1..5 are STILL missing, so finish MUST still refuse!
                    ds4_gm.ds4_tp_layer_post_ffn(0u, 1u);
                    bool p_skip_tail_layers = false;
                    try {
                        ds4_gm.ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &d_good);
                    } catch (const std::exception &) { p_skip_tail_layers = true; }
                    // Complete remaining stage layers [1, 6): now all required stage layers [0, 6) are complete!
                    for (uint32_t il = 1u; il < 6u; ++il) {
                        (void) ds4_gm.ds4_tp_layer_attn(il, 1u, 2u);
                        (void) ds4_gm.ds4_tp_layer_ffn(il, 1u, true);
                        ds4_gm.ds4_tp_layer_post_ffn(il, 1u);
                    }
                    // Mismatched count (2 != 1) and mismatched same-length token (11 != 9) rejected without clearing pending!
                    const uint32_t two_toks[2] = {d_good, d_wrong};
                    try {
                        ds4_gm.ds4_tp_finish_step(2u, false, false, false, false, nullptr, nullptr, nullptr, false, two_toks);
                    } catch (const std::exception &) { p_bad_cnt = true; }
                    try {
                        ds4_gm.ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &d_wrong);
                    } catch (const std::exception &) { p_bad_tok = true; }
                    bool still_pending_fwd_ref = false;
                    try { (void) ds4_gm.forward(&d_good, 1u); } catch (const std::exception &) { still_pending_fwd_ref = true; }
                    // Matching finish (explicit token) commits cleanly after full layer completion!
                    ds4_gm.ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &d_good);
                    // Subsequent begin + full single-stage body + finish with nullptr also commits cleanly!
                    ds4_gm.ds4_tp_begin_step(&d_wrong, 1u);
                    ds4_gm.ds4_tp_run_single_stage(1u, 3u);
                    ds4_gm.ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, nullptr);
                    std::vector<uint8_t> ok_sv4;
                    ds4_gm.save_state(ok_sv4);
                    require(fin_no_begin && p_fwd && p_arg && p_all && p_emb && p_sv && p_fx &&
                                p_dup_begin && p_skip_all && p_ooo_ffn && p_ooo_post &&
                                p_part_attn && p_part_ffn && p_skip_tail_layers &&
                                p_bad_cnt && p_bad_tok && still_pending_fwd_ref &&
                                ds4_gm.position() == 4u && !ok_sv4.empty(),
                            "F02(b) P0 DS4 split-step refuses skipped/partial/out-of-order layers and mismatched tokens, committing only after full stage completion");

                    // (e2c) Finding 02 (P0): Direct single-stage DS4 rank body exception after device mutation
                    //       arms active_slot_poisoned_ refusing forward/argmax/all_logits/saves/begin until reset()!
                    ds4_gm.ds4_tp_begin_step(&d_good, 1u);
                    ds4_ops.fail_ds4_ext_at = ds4_ops.total_ds4_ext + 2;
                    bool ss_threw = false;
                    try {
                        ds4_gm.ds4_tp_run_single_stage(1u, 4u);
                    } catch (const std::exception &) {
                        ss_threw = true;
                    }
                    bool ss_fwd = false, ss_arg = false, ss_all = false, ss_sv = false, ss_fx = false, ss_beg = false;
                    try { (void) ds4_gm.forward(&d_good, 1u); } catch (const std::exception &) { ss_fwd = true; }
                    try { (void) ds4_gm.forward_argmax(d_good); } catch (const std::exception &) { ss_arg = true; }
                    try {
                        std::vector<float> lg;
                        ds4_gm.forward_all(&d_good, 1u, false, &lg, nullptr);
                    } catch (const std::exception &) { ss_all = true; }
                    try { std::vector<uint8_t> s; ds4_gm.save_state(s); } catch (const std::exception &) { ss_sv = true; }
                    try { std::vector<uint8_t> s; ds4_gm.save_fixed_state(s); } catch (const std::exception &) { ss_fx = true; }
                    try { ds4_gm.ds4_tp_begin_step(&d_good, 1u); } catch (const std::exception &) { ss_beg = true; }
                    ds4_gm.reset();
                    (void) ds4_gm.forward(dinit, 2u);
                    require(ss_threw && ss_fwd && ss_arg && ss_all && ss_sv && ss_fx && ss_beg &&
                                ds4_gm.position() == 2u,
                            "F02 P0 direct ds4_tp_run_single_stage failure poisons slot across forward/argmax/all/saves/begin until reset()");

                    // (e2d) Finding 02(a) (P0): DS4 A -> B -> A conflicting slot entry vs uninterrupted A!
                    //       With live token-dependent dataflow enabled, attempting select_slot(B), copy_slot,
                    //       or decode_batch while A's split step is pending MUST throw before touching shared
                    //       DS4 working buffers; completing A matches uninterrupted A bit-for-bit across
                    //       logits, save_state, save_fixed_state, position, and subsequent continuation!
                    {
                        const uint32_t tok_a = 9u, tok_b = 15u, tok_cont = 13u;
                        FaultyGpuDevOps ref_a_ops, aba_ops;
                        ref_a_ops.simulate_ds4_dataflow = true;
                        aba_ops.simulate_ds4_dataflow   = true;
                        auto ref_a = fx_ds4.make_gpu_model(ref_a_ops, /*repeatable=*/true);
                        auto aba_m = fx_ds4.make_gpu_model(aba_ops, /*repeatable=*/true);

                        // Uninterrupted A reference:
                        (void) ref_a.forward(dinit, 2u);
                        std::vector<float> ref_lg_a;
                        ref_a.ds4_tp_begin_step(&tok_a, 1u);
                        ref_a.ds4_tp_run_single_stage(1u, 2u);
                        ref_a.ds4_tp_finish_step(1u, /*emit_head=*/true, false, false, /*want_logits=*/true,
                                                 nullptr, &ref_lg_a, nullptr, false, &tok_a);
                        std::vector<uint8_t> ref_sv_full, ref_sv_fx;
                        ref_a.save_state(ref_sv_full);
                        ref_a.save_fixed_state(ref_sv_fx);
                        const std::vector<float> ref_cont_lg = ref_a.forward(&tok_cont, 1u);

                        // Interleaved A -> (refused B) -> finish A -> B runs -> A continues:
                        aba_m.select_slot(0u);
                        (void) aba_m.forward(dinit, 2u);
                        aba_m.ds4_tp_begin_step(&tok_a, 1u);
                        bool b_sel_refused = false, b_copy_refused = false, b_dec_refused = false;
                        try { aba_m.select_slot(1u); } catch (const std::exception &) { b_sel_refused = true; }
                        try { aba_m.copy_slot(0u, 1u); } catch (const std::exception &) { b_copy_refused = true; }
                        try {
                            (void) aba_m.decode_batch({{1u, tok_b, true, false, true}});
                        } catch (const std::exception &) { b_dec_refused = true; }
                        const uint32_t still_a_slot = aba_m.active_slot();
                        std::vector<float> got_lg_a;
                        aba_m.ds4_tp_run_single_stage(1u, 2u);
                        aba_m.ds4_tp_finish_step(1u, /*emit_head=*/true, false, false, /*want_logits=*/true,
                                                 nullptr, &got_lg_a, nullptr, false, &tok_a);
                        std::vector<uint8_t> got_sv_full, got_sv_fx;
                        aba_m.save_state(got_sv_full);
                        aba_m.save_fixed_state(got_sv_fx);
                        // After A finishes, B can switch in and run its own step cleanly (distinct logits):
                        aba_m.select_slot(1u);
                        (void) aba_m.forward(dinit, 2u);
                        std::vector<float> got_lg_b;
                        aba_m.ds4_tp_begin_step(&tok_b, 1u);
                        aba_m.ds4_tp_run_single_stage(1u, 2u);
                        aba_m.ds4_tp_finish_step(1u, /*emit_head=*/true, false, false, /*want_logits=*/true,
                                                 nullptr, &got_lg_b, nullptr, false, &tok_b);
                        // Return to A and verify continuation matches uninterrupted A bit-for-bit!
                        aba_m.select_slot(0u);
                        const std::vector<float> got_cont_lg = aba_m.forward(&tok_cont, 1u);
                        require(b_sel_refused && b_copy_refused && b_dec_refused && still_a_slot == 0u &&
                                    !ref_lg_a.empty() && vec_bit_equal(got_lg_a, ref_lg_a) &&
                                    !vec_bit_equal(got_lg_b, ref_lg_a) &&
                                    got_sv_full == ref_sv_full && got_sv_fx == ref_sv_fx &&
                                    aba_m.position() == 4u && vec_bit_equal(got_cont_lg, ref_cont_lg),
                                "F02(a) P0 DS4 refuses cross-slot entry during pending split step and matches uninterrupted A bit-for-bit across logits, saves, and continuation");
                    }

                    // (e2e) Finding 02 (P0 Round 11): Bind DS4 saved pre-window (generation, owner,
                    //       base, steering, exact token vector) to the pending split step and guard
                    //       direct run_stage_t1 / run_stage_prefill_slice against pending split re-entry!
                    {
                        const uint32_t ab_toks[2] = {11u, 13u};
                        const uint32_t cd_toks[2] = {7u, 9u};
                        const uint32_t cont_tok   = 15u;

                        // (i) Valid partial keep + next output vs clean continuation (both direct
                        //     ds4_tp_restore_pre_window_only AND window_keep):
                        FaultyGpuDevOps rw_ops, sp_ops, sp_dir_ops;
                        rw_ops.simulate_ds4_dataflow     = true;
                        sp_ops.simulate_ds4_dataflow     = true;
                        sp_dir_ops.simulate_ds4_dataflow = true;
                        auto rw_m     = fx_ds4.make_gpu_model(rw_ops, /*repeatable=*/true);
                        auto sp_m     = fx_ds4.make_gpu_model(sp_ops, /*repeatable=*/true);
                        auto sp_dir_m = fx_ds4.make_gpu_model(sp_dir_ops, /*repeatable=*/true);
                        (void) rw_m.forward(dinit, 2u);
                        (void) rw_m.forward(&cd_toks[0], 1u);
                        std::vector<uint8_t> ref_k3_full, ref_k3_fx;
                        rw_m.save_state(ref_k3_full);
                        rw_m.save_fixed_state(ref_k3_fx);
                        const std::vector<float> ref_k3_next = rw_m.forward(&cont_tok, 1u);

                        // Also build distinct-token clean reference (with ab_toks[0]) to prove
                        // partial keep actually replayed cd_toks[0], NOT ab_toks[0]!
                        FaultyGpuDevOps ab_ref_ops;
                        ab_ref_ops.simulate_ds4_dataflow = true;
                        auto ab_ref_m = fx_ds4.make_gpu_model(ab_ref_ops, /*repeatable=*/true);
                        (void) ab_ref_m.forward(dinit, 2u);
                        (void) ab_ref_m.forward(&ab_toks[0], 1u);
                        const std::vector<float> ab_k3_next = ab_ref_m.forward(&cont_tok, 1u);

                        (void) sp_m.forward(dinit, 2u);
                        sp_m.ds4_tp_save_pre_window(cd_toks, 2u);
                        sp_m.ds4_tp_begin_step(cd_toks, 2u);
                        sp_m.ds4_tp_run_single_stage(2u, 2u);
                        std::vector<float> sp_all_lg;
                        sp_m.ds4_tp_finish_step(2u, /*emit_head=*/true, /*all_logits=*/true, false, true,
                                                nullptr, &sp_all_lg, nullptr, /*record_window=*/true, cd_toks);
                        const bool can_keep_valid = sp_m.ds4_tp_can_restore_pre_window(3u);
                        sp_m.window_keep(3u);
                        std::vector<uint8_t> got_k3_full, got_k3_fx;
                        sp_m.save_state(got_k3_full);
                        sp_m.save_fixed_state(got_k3_fx);
                        const std::vector<float> got_k3_next = sp_m.forward(&cont_tok, 1u);

                        (void) sp_dir_m.forward(dinit, 2u);
                        sp_dir_m.ds4_tp_save_pre_window(cd_toks, 2u);
                        sp_dir_m.ds4_tp_begin_step(cd_toks, 2u);
                        sp_dir_m.ds4_tp_run_single_stage(2u, 2u);
                        sp_dir_m.ds4_tp_finish_step(2u, /*emit_head=*/false, false, false, false,
                                                    nullptr, nullptr, nullptr, /*record_window=*/true, cd_toks);
                        std::vector<uint32_t> replay_toks;
                        sp_dir_m.ds4_tp_restore_pre_window_only(3u, &replay_toks);
                        const uint32_t pos_after_restore = sp_dir_m.position();
                        (void) sp_dir_m.forward(replay_toks.data(), static_cast<uint32_t>(replay_toks.size()));
                        const std::vector<float> got_dir_next = sp_dir_m.forward(&cont_tok, 1u);
                        require(can_keep_valid && sp_m.position() == 4u &&
                                    got_k3_full == ref_k3_full && got_k3_fx == ref_k3_fx &&
                                    vec_bit_equal(got_k3_next, ref_k3_next) &&
                                    !vec_bit_equal(ref_k3_next, ab_k3_next) &&
                                    pos_after_restore == 2u && replay_toks.size() == 1u &&
                                    replay_toks[0] == cd_toks[0] &&
                                    vec_bit_equal(got_dir_next, ref_k3_next),
                                "F02 P0 DS4 bound pre-window partial keep (window_keep & restore_pre_window_only) replays exact committed token and matches clean continuation bit-for-bit");

                        // (ii) Equal-length distinct token vectors (save A,B then begin/finish C,D with
                        //      record_window=true) MUST refuse before publication!
                        FaultyGpuDevOps mm_ops;
                        mm_ops.simulate_ds4_dataflow = true;
                        auto mm_m = fx_ds4.make_gpu_model(mm_ops, /*repeatable=*/true);
                        (void) mm_m.forward(dinit, 2u);
                        mm_m.ds4_tp_save_pre_window(ab_toks, 2u);
                        mm_m.ds4_tp_begin_step(cd_toks, 2u);
                        // Also verify mid-step ds4_tp_save_pre_window is refused while pending!
                        bool mid_save_refused = false;
                        try { mm_m.ds4_tp_save_pre_window(cd_toks, 2u); }
                        catch (const std::exception &) { mid_save_refused = true; }
                        mm_m.ds4_tp_run_single_stage(2u, 2u);
                        bool mismatch_rec_refused = false;
                        try {
                            mm_m.ds4_tp_finish_step(2u, false, false, false, false,
                                                    nullptr, nullptr, nullptr, /*record_window=*/true, cd_toks);
                        } catch (const std::exception &) {
                            mismatch_rec_refused = true;
                        }
                        const bool pos_unchanged_mm = (mm_m.position() == 2u);
                        const bool can_restore_mm   = mm_m.ds4_tp_can_restore_pre_window(3u);
                        bool wk_refused_mm = false;
                        try { mm_m.window_keep(3u); } catch (const std::exception &) { wk_refused_mm = true; }
                        mm_m.reset();

                        // (iii) Absent pre-window recording refusal AND steering change refusal:
                        (void) mm_m.forward(dinit, 2u);
                        mm_m.ds4_tp_begin_step(cd_toks, 2u);
                        mm_m.ds4_tp_run_single_stage(2u, 2u);
                        bool absent_rec_refused = false;
                        try {
                            mm_m.ds4_tp_finish_step(2u, false, false, false, false,
                                                    nullptr, nullptr, nullptr, /*record_window=*/true, cd_toks);
                        } catch (const std::exception &) {
                            absent_rec_refused = true;
                        }
                        const bool pos_unchanged_abs = (mm_m.position() == 2u);
                        mm_m.reset();
                        // Steering change between save_pre_window and finish_step(record_window=true):
                        q4::steer_table st_f02{};
                        st_f02.kind   = q4::steer_kind::ablation;
                        st_f02.n_embd = 64;
                        st_f02.dir.assign(6u * 64u, 0.125f);
                        st_f02.scale.assign(6u, 0.5f);
                        mm_m.set_steer(st_f02);
                        mm_m.set_ablate_active(false);
                        (void) mm_m.forward(dinit, 2u);
                        mm_m.ds4_tp_save_pre_window(cd_toks, 2u);
                        mm_m.ds4_tp_begin_step(cd_toks, 2u);
                        mm_m.ds4_tp_run_single_stage(2u, 2u);
                        mm_m.set_ablate_active(true);
                        bool steer_change_refused = false;
                        try {
                            mm_m.ds4_tp_finish_step(2u, false, false, false, false,
                                                    nullptr, nullptr, nullptr, /*record_window=*/true, cd_toks);
                        } catch (const std::exception &) {
                            steer_change_refused = true;
                        }
                        const bool pos_unchanged_st = (mm_m.position() == 2u);
                        mm_m.set_ablate_active(false);
                        mm_m.reset();

                        // (iv) Direct run_stage_t1 & run_stage_prefill_slice re-entry refusal during
                        //      a pending DS4 split step (completing the step still matches ref bit-for-bit!):
                        FaultyGpuDevOps re_ops;
                        re_ops.simulate_ds4_dataflow = true;
                        auto re_m = fx_ds4.make_gpu_model(re_ops, /*repeatable=*/true);
                        (void) re_m.forward(dinit, 2u);
                        re_m.ds4_tp_begin_step(&cd_toks[0], 1u);
                        bool t1_refused = false, slice_refused = false, prefill_refused = false, wk_pend_refused = false;
                        std::vector<float> tmp_lg;
                        try {
                            re_m.run_stage_t1(cont_tok, false, true, nullptr, &tmp_lg);
                        } catch (const std::exception &) {
                            t1_refused = true;
                        }
                        try {
                            re_m.run_stage_prefill_slice(&cont_tok, 1u, 0u, 1u, 0u, false, nullptr);
                        } catch (const std::exception &) {
                            slice_refused = true;
                        }
                        try {
                            re_m.run_stage_prefill(&cont_tok, 1u, nullptr);
                        } catch (const std::exception &) {
                            prefill_refused = true;
                        }
                        try {
                            re_m.window_keep(2u);
                        } catch (const std::exception &) {
                            wk_pend_refused = true;
                        }
                        const bool pos_after_reentry_ref = (re_m.position() == 2u);
                        re_m.ds4_tp_run_single_stage(1u, 2u);
                        std::vector<float> re_lg;
                        re_m.ds4_tp_finish_step(1u, /*emit_head=*/true, false, false, true,
                                                nullptr, &re_lg, nullptr, false, &cd_toks[0]);
                        const std::vector<float> re_next_lg = re_m.forward(&cont_tok, 1u);
                        require(mid_save_refused && mismatch_rec_refused && pos_unchanged_mm &&
                                    !can_restore_mm && wk_refused_mm &&
                                    absent_rec_refused && pos_unchanged_abs &&
                                    steer_change_refused && pos_unchanged_st &&
                                    t1_refused && slice_refused && prefill_refused && wk_pend_refused &&
                                    pos_after_reentry_ref && re_m.position() == 4u &&
                                    vec_bit_equal(re_next_lg, ref_k3_next),
                                "F02 P0 DS4 refuses equal-length distinct token pre-window, absent/steering-changed pre-window, and direct run_stage_t1/run_stage_prefill_slice re-entry");

                        // (v) Finding 02 (P0 Round 12): (a) save_pre_window(A,B) -> ordinary forward(C,D)
                        //     MUST keep the uncommitted proposal ineligible before and after forward(C,D),
                        //     refuse BOTH window_keep(3) and ds4_tp_restore_pre_window_only(3), leave C,D
                        //     continuation unchanged bit-for-bit, while ordinary forward_all(..., true) still commits!
                        FaultyGpuDevOps cd_ref_ops, prop_ops, ord_win_ops;
                        cd_ref_ops.simulate_ds4_dataflow  = true;
                        prop_ops.simulate_ds4_dataflow    = true;
                        ord_win_ops.simulate_ds4_dataflow = true;
                        auto cd_ref_m  = fx_ds4.make_gpu_model(cd_ref_ops, /*repeatable=*/true);
                        auto prop_m    = fx_ds4.make_gpu_model(prop_ops, /*repeatable=*/true);
                        auto ord_win_m = fx_ds4.make_gpu_model(ord_win_ops, /*repeatable=*/true);
                        (void) cd_ref_m.forward(dinit, 2u);
                        (void) cd_ref_m.forward(cd_toks, 2u);
                        std::vector<uint8_t> cd_ref_full, cd_ref_fx;
                        cd_ref_m.save_state(cd_ref_full);
                        cd_ref_m.save_fixed_state(cd_ref_fx);
                        const std::vector<float> cd_ref_next = cd_ref_m.forward(&cont_tok, 1u);

                        (void) prop_m.forward(dinit, 2u);
                        prop_m.ds4_tp_save_pre_window(ab_toks, 2u);
                        const bool can_before_fwd = prop_m.ds4_tp_can_restore_pre_window(2u);
                        (void) prop_m.forward(cd_toks, 2u);
                        const bool can_after_fwd = prop_m.ds4_tp_can_restore_pre_window(3u);
                        bool wk3_refused = false, dir3_refused = false;
                        try { prop_m.window_keep(3u); } catch (const std::exception &) { wk3_refused = true; }
                        std::vector<uint32_t> bogus_replay;
                        try { prop_m.ds4_tp_restore_pre_window_only(3u, &bogus_replay); }
                        catch (const std::exception &) { dir3_refused = true; }
                        const uint32_t pos_still_4 = prop_m.position();
                        std::vector<uint8_t> prop_full, prop_fx;
                        prop_m.save_state(prop_full);
                        prop_m.save_fixed_state(prop_fx);
                        const std::vector<float> prop_next = prop_m.forward(&cont_tok, 1u);

                        // Ordinary recorded DS4 window (forward_all(..., verify_window=true)) still commits cleanly:
                        (void) ord_win_m.forward(dinit, 2u);
                        std::vector<float> ord_all_lg;
                        ord_win_m.forward_all(cd_toks, 2u, /*verify_window=*/true, &ord_all_lg, nullptr);
                        const bool ord_can_keep = ord_win_m.ds4_tp_can_restore_pre_window(3u);
                        ord_win_m.window_keep(3u);
                        const std::vector<float> ord_next = ord_win_m.forward(&cont_tok, 1u);

                        // (b) Stale public transfer helper writes during a pending split step MUST be refused
                        //     with 0 copies emitted while completing the step matches clean reference bit-for-bit!
                        FaultyGpuDevOps xfer_ops;
                        xfer_ops.simulate_ds4_dataflow = true;
                        auto xfer_m = fx_ds4.make_gpu_model(xfer_ops, /*repeatable=*/true);
                        (void) xfer_m.forward(dinit, 2u);
                        // Pre-populate transfer slots BEFORE begin_step with distinct stale non-zero floats!
                        void *st_x = xfer_m.stage_xfer_ptr(0u, 1u);
                        void *pr_x = xfer_m.ds4_pre_xfer_ptr(0u, 1u);
                        const size_t st_rb = xfer_m.stage_stream_row_bytes();
                        const size_t pr_rb = xfer_m.ds4_pre_row_bytes();
                        {
                            std::vector<float> stale_st(st_rb / sizeof(float), 99.0f);
                            std::vector<float> stale_pr(pr_rb / sizeof(float), 77.0f);
                            std::memcpy(st_x, stale_st.data(), stale_st.size() * sizeof(float));
                            std::memcpy(pr_x, stale_pr.data(), stale_pr.size() * sizeof(float));
                        }
                        xfer_m.ds4_tp_begin_step(&cd_toks[0], 1u);
                        const int copies_before_stale = xfer_ops.copy_calls;
                        bool xfer_st_ref = false, xfer_ds4_ref = false, xfer_ptr_ref = false,
                             xfer_pre_ptr_ref = false, pub_head_ref = false;
                        try { xfer_m.copy_stage_xfer_to_stream(0u, 1u); } catch (const std::exception &) { xfer_st_ref = true; }
                        try { xfer_m.copy_ds4_xfer_to_live(0u, 1u, false, false); } catch (const std::exception &) { xfer_ds4_ref = true; }
                        try { (void) xfer_m.stage_xfer_ptr(0u, 1u); } catch (const std::exception &) { xfer_ptr_ref = true; }
                        try { (void) xfer_m.ds4_pre_xfer_ptr(0u, 1u); } catch (const std::exception &) { xfer_pre_ptr_ref = true; }
                        try {
                            std::vector<float> hlg;
                            xfer_m.run_stage_head(1u, false, true, nullptr, &hlg);
                        } catch (const std::exception &) { pub_head_ref = true; }
                        const bool zero_stale_copies = (xfer_ops.copy_calls == copies_before_stale);
                        xfer_m.ds4_tp_run_single_stage(1u, 2u);
                        std::vector<float> xfer_step_lg;
                        xfer_m.ds4_tp_finish_step(1u, /*emit_head=*/true, false, false, true,
                                                  nullptr, &xfer_step_lg, nullptr, false, &cd_toks[0]);
                        const std::vector<float> xfer_next_lg = xfer_m.forward(&cont_tok, 1u);

                        require(!can_before_fwd && !can_after_fwd && wk3_refused && dir3_refused &&
                                    pos_still_4 == 4u && prop_full == cd_ref_full && prop_fx == cd_ref_fx &&
                                    vec_bit_equal(prop_next, cd_ref_next) &&
                                    !vec_bit_equal(cd_ref_next, ab_k3_next) &&
                                    ord_can_keep && vec_bit_equal(ord_next, ref_k3_next) &&
                                    xfer_st_ref && xfer_ds4_ref && xfer_ptr_ref && xfer_pre_ptr_ref &&
                                    pub_head_ref && zero_stale_copies &&
                                    vec_bit_equal(xfer_next_lg, ref_k3_next),
                                "F02 P0 DS4 uncommitted proposal stays ineligible across ordinary forward(C,D), ordinary recorded window commits, and stale public transfer writes during pending split step are refused");
                    }
                }

                // (e3) Finding 02/21: DS4 forward_embd TRUE preparation-to-run cancellation interval!
                //      cancel_emb starts FALSE at forward_embd entry, flips TRUE inside prepare_stage_step_embd
                //      via on_copy_hook (during stage_ds4_engram), and cancels cleanly in run_stage_prefill_embd
                //      with zero leaked sentinels and byte-exact saves; plus explicit split prepare->cancel->run check.
                std::vector<uint8_t> emb_orig_full, emb_orig_fx;
                ds4_gm.save_state(emb_orig_full);
                ds4_gm.save_fixed_state(emb_orig_fx);
                std::vector<float> emb_row(64u, 0.25f);
                std::atomic<bool> cancel_emb{false};
                bool prep_hook_fired = false;
                ds4_ops.on_copy_hook = [&](void *, const void *, size_t) {
                    if (!prep_hook_fired) {
                        prep_hook_fired = true;
                        cancel_emb.store(true, std::memory_order_release);
                    }
                };
                ds4_gm.set_cancel_flag(&cancel_emb);
                bool emb_cancelled = false;
                try {
                    (void) ds4_gm.forward_embd(emb_row.data(), 1u);
                } catch (const q4::request_cancelled &) {
                    emb_cancelled = true;
                }
                ds4_ops.on_copy_hook = nullptr;
                ds4_gm.set_cancel_flag(nullptr);
                std::vector<uint8_t> emb_after_full, emb_after_fx;
                ds4_gm.save_state(emb_after_full);
                ds4_gm.save_fixed_state(emb_after_fx);

                // Direct split prepare_stage_step_embd (cancel=false) -> flip cancel=true -> run_stage_prefill_embd!
                cancel_emb.store(false, std::memory_order_release);
                ds4_gm.set_cancel_flag(&cancel_emb);
                ds4_gm.prepare_stage_step_embd(1u);
                cancel_emb.store(true, std::memory_order_release);
                bool split_emb_cancelled = false;
                try {
                    std::vector<float> emb_lg;
                    ds4_gm.run_stage_prefill_embd(emb_row.data(), 1u, &emb_lg);
                } catch (const q4::request_cancelled &) {
                    split_emb_cancelled = true;
                }
                ds4_gm.set_cancel_flag(nullptr);
                std::vector<uint8_t> split_after_full, split_after_fx;
                ds4_gm.save_state(split_after_full);
                ds4_gm.save_fixed_state(split_after_fx);
                require(prep_hook_fired && emb_cancelled && split_emb_cancelled && ds4_gm.position() == 2u &&
                            emb_after_full == emb_orig_full && emb_after_fx == emb_orig_fx &&
                            split_after_full == emb_orig_full && split_after_fx == emb_orig_fx,
                        "F02/F21 P0 DS4 forward_embd preparation-to-run cancellation leaks zero sentinels and preserves exact save bytes");

                // (e4) Post-commit prefix-block seal OOM at block boundary 4 on ordinary forward():
                //      sealing is recoverable cache bookkeeping, so forward() NEVER throws after committing position!
                //      Pre-warm each p_gm to pos=3 so preload is complete before arming OOM on the 4th token;
                //      verify we actually hit OOM inside seal_completed_prefix_blocks (pos==4, hot_blocks==0, no throw)
                //      and that the committed owner remains clean, saveable, and usable for the next forward!
                const uint32_t ps3[3] = {3u, 5u, 7u};
                const uint32_t ps4_tok = 9u;
                bool saw_seal_oom_no_throw = false;
                bool saw_seal_succeeded    = false;
                bool post_commit_threw     = false;
                for (int fi = 0; fi < 160; ++fi) {
                    FaultyGpuDevOps p_ops;
                    p_ops.copy_log.reserve(4096u);
                    p_ops.copy_src_log.reserve(4096u);
                    p_ops.events.reserve(4096u);
                    auto p_gm = fx_ds4.make_gpu_model(p_ops, /*repeatable=*/true);
                    p_gm.set_prefix_sharing(true, /*block_tokens=*/4u);
                    for (uint32_t ti = 0u; ti < 3u; ++ti) (void) p_gm.forward(&ps3[ti], 1u);
                    bool threw_here = false;
                    try {
                        ScopedFailNewAfter fna(fi);
                        (void) p_gm.forward(&ps4_tok, 1u);
                    } catch (const std::exception &) {
                        threw_here = true;
                    }
                    if (threw_here && p_gm.position() != 3u) {
                        post_commit_threw = true;
                        break;
                    }
                    if (!threw_here && p_gm.position() == 4u) {
                        const uint64_t hot_after = p_gm.prefix_pool_stats().hot_blocks;
                        std::vector<uint8_t> sv4, fx4;
                        p_gm.save_state(sv4);
                        p_gm.save_fixed_state(fx4);
                        const std::vector<float> next_lg = p_gm.forward(&dnext, 1u);
                        if (!sv4.empty() && !fx4.empty() && !next_lg.empty()) {
                            if (hot_after == 0u) {
                                saw_seal_oom_no_throw = true;
                            } else {
                                saw_seal_succeeded = true;
                                break;
                            }
                        }
                    }
                }
                require(!post_commit_threw && saw_seal_oom_no_throw && saw_seal_succeeded,
                        "F02 P0 post-commit prefix-block seal OOM never throws out of committed forward() and leaves owner clean and saveable");

                // (e5) Finding 02 (P0): Prefix sealing device sync failure, device-backed KV slice read
                //      failure, AND multi-chunk boundary failure (chunk 1 failing after chunk 0 advanced pos)
                //      ALL surface exceptions and quarantine active_slot_poisoned_ until reset()!
                {
                    FaultyGpuDevOps ref_nos_ops, ref_yes_ops;
                    auto gm_nos = fx_ds4.make_gpu_model(ref_nos_ops, /*repeatable=*/true);
                    auto gm_yes = fx_ds4.make_gpu_model(ref_yes_ops, /*repeatable=*/true);
                    gm_yes.set_prefix_sharing(true, /*block_tokens=*/4u);
                    for (uint32_t ti = 0u; ti < 3u; ++ti) {
                        (void) gm_nos.forward(&ps3[ti], 1u);
                        (void) gm_yes.forward(&ps3[ti], 1u);
                    }
                    const int s_bef = ref_nos_ops.total_syncs;
                    const int c_bef = ref_nos_ops.copy_calls;
                    (void) gm_nos.forward(&ps4_tok, 1u);
                    const int fwd_syncs  = ref_nos_ops.total_syncs - s_bef;
                    const int fwd_copies = ref_nos_ops.copy_calls - c_bef;
                    const int y_cbef = ref_yes_ops.copy_calls;
                    (void) gm_yes.forward(&ps4_tok, 1u);
                    const int seal_total_copies = ref_yes_ops.copy_calls - y_cbef;
                    require(seal_total_copies > fwd_copies, "F02 measured DS4 prefix sealing device copy count");

                    // (i) Device sync failure inside seal_completed_prefix_blocks:
                    FaultyGpuDevOps sync_ops;
                    auto gm_sync = fx_ds4.make_gpu_model(sync_ops, /*repeatable=*/true);
                    gm_sync.set_prefix_sharing(true, 4u);
                    for (uint32_t ti = 0u; ti < 3u; ++ti) (void) gm_sync.forward(&ps3[ti], 1u);
                    sync_ops.fail_sync_at = sync_ops.total_syncs + fwd_syncs;
                    bool sync_seal_threw = false;
                    try { (void) gm_sync.forward(&ps4_tok, 1u); } catch (const std::exception &) { sync_seal_threw = true; }
                    bool sync_fwd_ref = false, sync_sv_ref = false;
                    try { (void) gm_sync.forward(&dnext, 1u); } catch (const std::exception &) { sync_fwd_ref = true; }
                    try { std::vector<uint8_t> d; gm_sync.save_state(d); } catch (const std::exception &) { sync_sv_ref = true; }
                    gm_sync.reset();
                    const std::vector<float> sync_ok = gm_sync.forward(dinit, 2u);
                    require(sync_seal_threw && sync_ops.sync_throw_count == 1 &&
                                sync_fwd_ref && sync_sv_ref && !sync_ok.empty(),
                            "F02 P0 prefix sealing device sync failure throws and quarantines slot until reset()");

                    // (ii) Device-backed slice read failure inside encode_gpu_ds4_src_kv_slice:
                    FaultyGpuDevOps rd_ops;
                    auto gm_rd = fx_ds4.make_gpu_model(rd_ops, /*repeatable=*/true);
                    gm_rd.set_prefix_sharing(true, 4u);
                    for (uint32_t ti = 0u; ti < 3u; ++ti) (void) gm_rd.forward(&ps3[ti], 1u);
                    rd_ops.fail_copy_once  = true;
                    rd_ops.fail_copy_after = rd_ops.copy_calls + fwd_copies + 1;
                    bool rd_seal_threw = false;
                    try { (void) gm_rd.forward(&ps4_tok, 1u); } catch (const std::exception &) { rd_seal_threw = true; }
                    bool rd_fwd_ref = false, rd_sv_ref = false;
                    try { (void) gm_rd.forward(&dnext, 1u); } catch (const std::exception &) { rd_fwd_ref = true; }
                    try { std::vector<uint8_t> d; gm_rd.save_state(d); } catch (const std::exception &) { rd_sv_ref = true; }
                    gm_rd.reset();
                    const std::vector<float> rd_ok = gm_rd.forward(dinit, 2u);
                    require(rd_seal_threw && rd_fwd_ref && rd_sv_ref && !rd_ok.empty(),
                            "F02 P0 prefix sealing device-backed KV read failure throws and quarantines slot until reset()");

                    // (iii) Multi-chunk boundary failure (pos=3, B=4, submit 2 tokens -> chunk 0 advances 3->4,
                    //       chunk 1 fails on first copy -> partial_chunk_guard quarantines slot until reset()):
                    FaultyGpuDevOps mc_ops;
                    auto gm_mc = fx_ds4.make_gpu_model(mc_ops, /*repeatable=*/true);
                    gm_mc.set_prefix_sharing(true, 4u);
                    for (uint32_t ti = 0u; ti < 3u; ++ti) (void) gm_mc.forward(&ps3[ti], 1u);
                    const uint32_t two_cross[2] = {ps4_tok, 11u};
                    mc_ops.fail_copy_once  = true;
                    mc_ops.fail_copy_after = mc_ops.copy_calls + seal_total_copies + 1;
                    bool mc_threw = false;
                    try { (void) gm_mc.forward(two_cross, 2u); } catch (const std::exception &) { mc_threw = true; }
                    bool mc_fwd_ref = false, mc_arg_ref = false, mc_sv_ref = false;
                    try { (void) gm_mc.forward(&dnext, 1u); } catch (const std::exception &) { mc_fwd_ref = true; }
                    try { (void) gm_mc.forward_argmax(dnext); } catch (const std::exception &) { mc_arg_ref = true; }
                    try { std::vector<uint8_t> d; gm_mc.save_state(d); } catch (const std::exception &) { mc_sv_ref = true; }
                    gm_mc.reset();
                    const std::vector<float> mc_ok = gm_mc.forward(dinit, 2u);
                    require(mc_threw && mc_fwd_ref && mc_arg_ref && mc_sv_ref && !mc_ok.empty(),
                            "F02 P0 multi-chunk prefix-boundary forward failing in chunk 1 quarantines slot until reset()");

                    // (iv) Finding 02(c) (P0): Forced throw (OOM in key/reserve) AND forced cancel right
                    //      after automatic prefix hit inside forward() MUST quarantine the advance on
                    //      direct gpu_model (refusing both save modes and subsequent forward until reset())
                    //      AND through real module_backend::append (so backend seq_len NEVER disagrees with
                    //      model position, recovering bit-exact reference output after seq_clear)!
                    {
                        const uint32_t pre6[6] = {3u, 5u, 7u, 9u, 11u, 13u};
                        // Reference clean output for pre6 on fresh DS4 gpu_model (4+2 steps matching block_tokens=4):
                        FaultyGpuDevOps ref6_ops;
                        ref6_ops.simulate_ds4_dataflow = true;
                        auto gm_ref6 = fx_ds4.make_gpu_model(ref6_ops, /*repeatable=*/true);
                        gm_ref6.set_prefix_sharing(true, 4u);
                        const std::vector<float> ref6_lg = gm_ref6.forward(pre6, 6u);
                        std::vector<uint8_t> ref6_full, ref6_fx;
                        gm_ref6.save_state(ref6_full);
                        gm_ref6.save_fixed_state(ref6_fx);

                        // (iv-a) Direct gpu_model: forced cancellation immediately after automatic prefix hit!
                        FaultyGpuDevOps ac_ops;
                        ac_ops.simulate_ds4_dataflow = true;
                        auto gm_ac = fx_ds4.make_gpu_model(ac_ops, /*repeatable=*/true);
                        gm_ac.set_prefix_sharing(true, 4u);
                        gm_ac.select_slot(0u);
                        (void) gm_ac.forward(pre6, 4u);  // seals block 0 [0..4)
                        gm_ac.select_slot(1u);           // fresh slot at pos=0
                        std::atomic<bool> cancel_post_attach{false};
                        bool attach_hook_flipped = false;
                        ac_ops.on_copy_hook = [&](void *, const void *, size_t) {
                            if (!attach_hook_flipped) {
                                attach_hook_flipped = true;
                                cancel_post_attach.store(true, std::memory_order_release);
                            }
                        };
                        gm_ac.set_cancel_flag(&cancel_post_attach);
                        bool ac_cancelled = false;
                        try {
                            (void) gm_ac.forward(pre6, 6u, /*allow_prefix_attach=*/true);
                        } catch (const q4::request_cancelled &) {
                            ac_cancelled = true;
                        }
                        ac_ops.on_copy_hook = nullptr;
                        gm_ac.set_cancel_flag(nullptr);
                        const bool ac_hit_prefix = (gm_ac.position() == 4u && gm_ac.shared_prefix_tokens() == 4u);
                        const bool ac_poisoned   = gm_ac.slot_poisoned();
                        bool ac_sv_ref = false, ac_fx_ref = false, ac_fwd_ref = false;
                        try { std::vector<uint8_t> d; gm_ac.save_state(d); } catch (const std::exception &) { ac_sv_ref = true; }
                        try { std::vector<uint8_t> d; gm_ac.save_fixed_state(d); } catch (const std::exception &) { ac_fx_ref = true; }
                        try { (void) gm_ac.forward(pre6, 1u); } catch (const std::exception &) { ac_fwd_ref = true; }
                        gm_ac.reset();
                        const std::vector<float> ac_after_lg = gm_ac.forward(pre6, 6u, /*allow_prefix_attach=*/true);
                        std::vector<uint8_t> ac_after_full, ac_after_fx;
                        gm_ac.save_state(ac_after_full);
                        gm_ac.save_fixed_state(ac_after_fx);

                        // (iv-b) Direct gpu_model: forced OOM immediately after automatic prefix hit
                        //        (before suffix chunk 0 starts)!
                        FaultyGpuDevOps ao_ops;
                        ao_ops.simulate_ds4_dataflow = true;
                        auto gm_ao = fx_ds4.make_gpu_model(ao_ops, /*repeatable=*/true);
                        gm_ao.set_prefix_sharing(true, 4u);
                        gm_ao.select_slot(0u);
                        (void) gm_ao.forward(pre6, 4u);
                        bool ao_caught_post_attach = false;
                        bool ao_sv_ref = false, ao_fx_ref = false, ao_fwd_ref = false;
                        for (int alloc_lim = 0; alloc_lim < 400 && !ao_caught_post_attach; ++alloc_lim) {
                            gm_ao.select_slot(1u);
                            gm_ao.reset();
                            bool threw = false;
                            try {
                                ScopedFailNewAfter fna(alloc_lim);
                                (void) gm_ao.forward(pre6, 6u, /*allow_prefix_attach=*/true);
                            } catch (const std::exception &) {
                                threw = true;
                            }
                            if (threw && gm_ao.position() == 4u && gm_ao.shared_prefix_tokens() == 4u) {
                                ao_caught_post_attach = gm_ao.slot_poisoned();
                                try { std::vector<uint8_t> d; gm_ao.save_state(d); } catch (const std::exception &) { ao_sv_ref = true; }
                                try { std::vector<uint8_t> d; gm_ao.save_fixed_state(d); } catch (const std::exception &) { ao_fx_ref = true; }
                                try { (void) gm_ao.forward(pre6, 1u); } catch (const std::exception &) { ao_fwd_ref = true; }
                                gm_ao.reset();
                            } else if (gm_ao.slot_poisoned()) {
                                gm_ao.reset();
                            }
                        }
                        const std::vector<float> ao_after_lg = gm_ao.forward(pre6, 6u, /*allow_prefix_attach=*/true);
                        require(attach_hook_flipped && ac_cancelled && ac_hit_prefix && ac_poisoned &&
                                    ac_sv_ref && ac_fx_ref && ac_fwd_ref &&
                                    vec_bit_equal(ac_after_lg, ref6_lg) &&
                                    ac_after_full == ref6_full && ac_after_fx == ref6_fx &&
                                    ao_caught_post_attach && ao_sv_ref && ao_fx_ref && ao_fwd_ref &&
                                    vec_bit_equal(ao_after_lg, ref6_lg),
                                "F02(c) P0 forced cancel and OOM right after automatic prefix hit quarantine unpublished advance across both save modes and match clean ref after reset");

                        // (iv-c) Finding 02(c) & 21(a): Real production module_backend (prefix_sharing=true,
                        //        block_tokens=4): observe ACTUAL prefix-attach hit marker (prefix_reused=+4
                        //        in capture_stat()) and exercise BOTH forced OOM AND forced cancellation
                        //        (ao.cancel) right after automatic prefix hit inside append(), proving
                        //        be.seq_len/seq_write/append refuse until seq_clear and recover bit-exact output!
                        auto parse_prefix_reused = [](const std::string &cs) -> uint64_t {
                            const std::string key = "prefix_reused=";
                            const size_t pos = cs.find(key);
                            if (pos == std::string::npos) return 0u;
                            return std::strtoull(cs.c_str() + pos + key.size(), nullptr, 10);
                        };
                        const std::string mb_gguf = g_tmp.file("mini_f02c_mb.gguf");
                        write_mini_recipe_gguf(mb_gguf);
                        maya::exec::module_backend_options mb_opt{};
                        mb_opt.model_path          = mb_gguf;
                        mb_opt.backend_name        = "cpu";
                        mb_opt.n_ctx               = 32;
                        mb_opt.n_seq_max           = 2;
                        mb_opt.prefix_sharing      = true;
                        mb_opt.prefix_block_tokens = 4u;
                        mb_opt.test_registry       = &shared_test_fixture_registry();
                        auto mb_be = maya::exec::make_module_backend(mb_opt);
                        const int32_t mb_t6[6] = {3, 5, 7, 9, 11, 13};
                        const int32_t s_ref = mb_be->seq_new();
                        std::vector<float> mb_ref_lg;
                        {
                            q4::append_options ao{};
                            ao.logits = q4::logits_mode::last;
                            ao.logits_out = &mb_ref_lg;
                            q4::seq_input si{6, mb_t6, nullptr, nullptr};
                            (void) mb_be->append(s_ref, si, ao);  // seals block 0 [0..4)
                        }
                        const int32_t s_hit = mb_be->seq_new();
                        // (1) OOM right after OBSERVED +4 prefix-attach hit:
                        bool mb_hit_post_attach_oom = false;
                        bool mb_oom_len_ref = false, mb_oom_wr_ref = false, mb_oom_app_ref = false;
                        int  mb_post_attach_alloc_idx = -1;
                        for (int alloc_lim = 0; alloc_lim < 400 && !mb_hit_post_attach_oom; ++alloc_lim) {
                            mb_be->seq_clear(s_hit);
                            const uint64_t reused_bef = parse_prefix_reused(mb_be->capture_stat());
                            std::vector<float> lg_try;
                            q4::append_options ao{};
                            ao.logits = q4::logits_mode::last;
                            ao.logits_out = &lg_try;
                            ao.allow_prefix_attach = true;
                            q4::seq_input si{6, mb_t6, nullptr, nullptr};
                            bool threw = false;
                            try {
                                ScopedFailNewAfter fna(alloc_lim);
                                (void) mb_be->append(s_hit, si, ao);
                            } catch (const std::exception &) {
                                threw = true;
                            }
                            const uint64_t reused_aft = parse_prefix_reused(mb_be->capture_stat());
                            if (threw && g_fail_new_hits == 1 && g_last_failed_new_bytes > 0u &&
                                reused_aft == reused_bef + 4u) {
                                mb_hit_post_attach_oom   = true;
                                mb_post_attach_alloc_idx = alloc_lim;
                                try { (void) mb_be->seq_len(s_hit); } catch (const q4::error &) { mb_oom_len_ref = true; }
                                try { std::vector<uint8_t> sw; mb_be->seq_write(s_hit, sw); }
                                catch (const q4::error &) { mb_oom_wr_ref = true; }
                                try { (void) mb_be->append(s_hit, si, ao); }
                                catch (const q4::error &) { mb_oom_app_ref = true; }
                            }
                        }
                        mb_be->seq_clear(s_hit);
                        // (2) Cancellation (ao.cancel) right after OBSERVED +4 prefix-attach hit:
                        bool mb_hit_post_attach_cancel = false;
                        bool mb_can_len_ref = false, mb_can_wr_ref = false, mb_can_app_ref = false;
                        if (mb_post_attach_alloc_idx >= 0) {
                            const uint64_t reused_bef = parse_prefix_reused(mb_be->capture_stat());
                            std::atomic<bool> mb_cancel{false};
                            std::vector<float> lg_try;
                            q4::append_options ao{};
                            ao.logits              = q4::logits_mode::last;
                            ao.logits_out          = &lg_try;
                            ao.allow_prefix_attach = true;
                            ao.cancel              = &mb_cancel;
                            q4::seq_input si{6, mb_t6, nullptr, nullptr};
                            q4::append_result can_res{};
                            {
                                ScopedCancelOnNewAfter cna(&mb_cancel, mb_post_attach_alloc_idx);
                                can_res = mb_be->append(s_hit, si, ao);
                            }
                            const uint64_t reused_aft = parse_prefix_reused(mb_be->capture_stat());
                            mb_hit_post_attach_cancel =
                                (mb_cancel.load(std::memory_order_acquire) && can_res.n_done == 0 &&
                                 reused_aft == reused_bef + 4u);
                            try { (void) mb_be->seq_len(s_hit); } catch (const q4::error &) { mb_can_len_ref = true; }
                            try { std::vector<uint8_t> sw; mb_be->seq_write(s_hit, sw); }
                            catch (const q4::error &) { mb_can_wr_ref = true; }
                            try { (void) mb_be->append(s_hit, si, ao); }
                            catch (const q4::error &) { mb_can_app_ref = true; }
                        }
                        mb_be->seq_clear(s_hit);
                        const int64_t len_after_clear = mb_be->seq_len(s_hit);
                        std::vector<float> mb_rec_lg;
                        const uint64_t reused_rec_bef = parse_prefix_reused(mb_be->capture_stat());
                        {
                            q4::append_options ao{};
                            ao.logits = q4::logits_mode::last;
                            ao.logits_out = &mb_rec_lg;
                            ao.allow_prefix_attach = true;
                            q4::seq_input si{6, mb_t6, nullptr, nullptr};
                            (void) mb_be->append(s_hit, si, ao);
                        }
                        const uint64_t reused_rec_aft = parse_prefix_reused(mb_be->capture_stat());
                        std::vector<uint8_t> mb_rec_sv;
                        mb_be->seq_write(s_hit, mb_rec_sv);
                        const q4::restore_point mb_rec_rp = mb_be->rp_take(s_hit);
                        mb_be->rp_free(mb_rec_rp.id);
                        require(mb_hit_post_attach_oom && mb_oom_len_ref && mb_oom_wr_ref && mb_oom_app_ref &&
                                    mb_hit_post_attach_cancel && mb_can_len_ref && mb_can_wr_ref && mb_can_app_ref &&
                                    len_after_clear == 0 && mb_be->seq_len(s_hit) == 6 &&
                                    reused_rec_aft == reused_rec_bef + 4u &&
                                    vec_bit_equal(mb_rec_lg, mb_ref_lg) &&
                                    !mb_rec_sv.empty() && mb_rec_rp.pos == 6,
                                "F02(c)/F21(a) P0 production module_backend observes +4 prefix_reused hit for BOTH OOM and cancel, refuses seq_len/seq_write/append, and recovers bit-exact output");
                    }
                }
            }
        }

        // 6. Findings 02 (P0), 16 (P1), 39 (P1): Live host gpu_model NC (nc_real_) + GLM53 (glm53_real_) controls:
        //    (a) Per-buffer 0xA5 dirty sentinels on EVERY NC and GLM53 fixed buffer zeroed on BOTH
        //        restore_fixed_state AND load_state of a cold (pos=0, init=false) image!
        //    (b) Finding 02 (P0): Late reserve failure & window-vector alloc failure during forward / forward_all
        //        on a used GPU owner either leave owner untouched OR persistently poisoned until reset()!
        //    (c) Finding 39: Native GpuStore preservation copy failure leaks ZERO allocs (ScopedNativeStoreGrowOps),
        //        AND partial multi-store native growth failure under persistent host OOM (g_forbid_new_on_thread=true)
        //        executes 0-alloc catch and marks owner persistently unusable!
        //    (d) Finding 16: Direct NC and GLM53 whole-graph capture/has/launch refuse unverified communicators!
        {
            const std::string nc_path    = g_tmp.file("mini_nc_r7_gpu.gguf");
            const std::string glm53_path = g_tmp.file("mini_glm53_r7_gpu.gguf");
            write_mini_nc_real_gguf(nc_path);
            write_mini_glm53_real_gguf(glm53_path);
            MiniModelFixture fx_nc(nc_path);
            MiniModelFixture fx_glm(glm53_path);

            // (a1) NC cold-over-used per-buffer dirty sentinel verification (d_nc_{q,k,v}_ring + d_nc_gdp_state):
            //      Locate the EXACT 4 fixed-state device buffers via save_fixed_state() copy_src_log
            //      (zero size-collision with weights or separate cold model allocations!).
            {
                FaultyGpuDevOps nc_cold_ops;
                auto nc_cold = fx_nc.make_gpu_model(nc_cold_ops, /*repeatable=*/true);
                std::vector<uint8_t> nc_cold_fx, nc_cold_full;
                nc_cold.save_fixed_state(nc_cold_fx);
                nc_cold.save_state(nc_cold_full);

                FaultyGpuDevOps nc_ops;
                auto nc_used = fx_nc.make_gpu_model(nc_ops, /*repeatable=*/true);
                const uint32_t t2[2] = {3u, 5u};
                (void) nc_used.forward(t2, 2u);
                auto locate_and_stamp_exact_fixed_bufs = [&](FaultyGpuDevOps &ops, maya::e2e::gpu_model &gm) {
                    ops.copy_src_log.clear();
                    std::vector<uint8_t> warm_fx;
                    gm.save_fixed_state(warm_fx);
                    std::vector<std::pair<void *, size_t>> bufs;
                    for (const auto &entry : ops.copy_src_log) {
                        void *p = const_cast<void *>(entry.first);
                        auto it = ops.live_map.find(p);
                        if (it != ops.live_map.end() && it->second.kind == q4_mem::device && entry.second > 0u) {
                            std::memset(p, 0xA5, it->second.bytes);
                            bufs.push_back({p, it->second.bytes});
                        }
                    }
                    return bufs;
                };
                auto stamped_fx = locate_and_stamp_exact_fixed_bufs(nc_ops, nc_used);
                require(stamped_fx.size() == 4u, "F02 located exact 4 NC fixed-state device buffers (q/k/v rings + gdp_state)");
                nc_used.restore_fixed_state(nc_cold_fx.data(), nc_cold_fx.size());
                require(nc_used.position() == 0u && FaultyGpuDevOps::all_bufs_zeroed(stamped_fx),
                        "F02 NC cold restore_fixed_state zeroes EVERY per-buffer 0xA5 sentinel (q/k/v rings + gdp_state)");

                (void) nc_used.forward(t2, 2u);
                auto stamped_full = locate_and_stamp_exact_fixed_bufs(nc_ops, nc_used);
                require(stamped_full.size() == 4u, "F02 re-located exact 4 NC fixed-state device buffers before cold load_state");
                nc_used.load_state(nc_cold_full.data(), nc_cold_full.size());
                require(nc_used.position() == 0u && FaultyGpuDevOps::all_bufs_zeroed(stamped_full),
                        "F02 NC cold load_state zeroes EVERY per-buffer 0xA5 sentinel (q/k/v rings + gdp_state)");
            }

            // (a2) GLM53 cold-over-used per-buffer dirty sentinel verification (d_glm53_{q,k,v}_ring + d_glm53_kda_s):
            {
                FaultyGpuDevOps glm_cold_ops;
                auto glm_cold = fx_glm.make_gpu_model(glm_cold_ops, /*repeatable=*/true);
                std::vector<uint8_t> glm_cold_fx, glm_cold_full;
                glm_cold.save_fixed_state(glm_cold_fx);
                glm_cold.save_state(glm_cold_full);

                FaultyGpuDevOps glm_ops;
                auto glm_used = fx_glm.make_gpu_model(glm_ops, /*repeatable=*/true);
                const uint32_t t2[2] = {3u, 5u};
                (void) glm_used.forward(t2, 2u);
                auto locate_and_stamp_exact_fixed_bufs = [&](FaultyGpuDevOps &ops, maya::e2e::gpu_model &gm) {
                    ops.copy_src_log.clear();
                    std::vector<uint8_t> warm_fx;
                    gm.save_fixed_state(warm_fx);
                    std::vector<std::pair<void *, size_t>> bufs;
                    for (const auto &entry : ops.copy_src_log) {
                        void *p = const_cast<void *>(entry.first);
                        auto it = ops.live_map.find(p);
                        if (it != ops.live_map.end() && it->second.kind == q4_mem::device && entry.second > 0u) {
                            std::memset(p, 0xA5, it->second.bytes);
                            bufs.push_back({p, it->second.bytes});
                        }
                    }
                    return bufs;
                };
                auto stamped_fx = locate_and_stamp_exact_fixed_bufs(glm_ops, glm_used);
                require(stamped_fx.size() == 4u, "F02 located exact 4 GLM53 fixed-state device buffers (q/k/v rings + kda_s)");
                glm_used.restore_fixed_state(glm_cold_fx.data(), glm_cold_fx.size());
                require(glm_used.position() == 0u && FaultyGpuDevOps::all_bufs_zeroed(stamped_fx),
                        "F02 GLM53 cold restore_fixed_state zeroes EVERY per-buffer 0xA5 sentinel (q/k/v rings + kda_s)");

                (void) glm_used.forward(t2, 2u);
                auto stamped_full = locate_and_stamp_exact_fixed_bufs(glm_ops, glm_used);
                require(stamped_full.size() == 4u, "F02 re-located exact 4 GLM53 fixed-state device buffers before cold load_state");
                glm_used.load_state(glm_cold_full.data(), glm_cold_full.size());
                require(glm_used.position() == 0u && FaultyGpuDevOps::all_bufs_zeroed(stamped_full),
                        "F02 GLM53 cold load_state zeroes EVERY per-buffer 0xA5 sentinel (q/k/v rings + kda_s)");
            }

            // (b) Finding 02 (P0): Late reserve failure, window-vector allocation failure, AND
            //     post-mutation persistent owner poisoning on live host gpu_model!
            //     (b1) Sweep host OOM points across forward_all(..., record_window=true) on a used NC owner:
            //          EVERY failure MUST leave owner cleanly untouched at pos=2 (saveable & bit-exact next
            //          logits) OR persistently poisoned (refusing forward AND save_state until reset()).
            //     (b2) Force a true post-mutation failure after token 1 advances position on live IK2
            //          forward_all(record_window=false): verify persistent active_slot_poisoned_ refuses
            //          repeated forward(), save_state(), AND save_fixed_state() until reset()!
            {
                FaultyGpuDevOps ref_ops;
                auto ref_gm = fx_nc.make_gpu_model(ref_ops, /*repeatable=*/true);
                const uint32_t init2[2] = {3u, 5u};
                const uint32_t next2[2] = {7u, 9u};
                (void) ref_gm.forward(init2, 2u);
                std::vector<uint8_t> init_blob;
                ref_gm.save_state(init_blob);
                const std::vector<float> ref_after2 = ref_gm.forward(&next2[0], 1u);

                bool hit_clean_pre_oom = false;
                bool all_swept_valid   = true;
                for (int fi = 0; fi < 16; ++fi) {
                    FaultyGpuDevOps oom_ops;
                    auto gm_oom = fx_nc.make_gpu_model(oom_ops, /*repeatable=*/true);
                    gm_oom.load_state(init_blob.data(), init_blob.size());
                    bool threw = false;
                    try {
                        ScopedFailNewAfter fna(fi);
                        std::vector<float> lg;
                        gm_oom.forward_all(next2, 2u, /*record_window=*/true, &lg, nullptr);
                    } catch (const std::exception &) {
                        threw = true;
                    }
                    if (!threw) break;
                    bool next_refused = false;
                    std::vector<float> probe_lg;
                    try {
                        probe_lg = gm_oom.forward(&next2[0], 1u);
                    } catch (const std::exception &) {
                        next_refused = true;
                    }
                    if (next_refused) {
                        bool save_refused = false;
                        try {
                            std::vector<uint8_t> dummy;
                            gm_oom.save_state(dummy);
                        } catch (const std::exception &) {
                            save_refused = true;
                        }
                        gm_oom.reset();
                        const std::vector<float> after_reset = gm_oom.forward(init2, 2u);
                        if (!(save_refused && gm_oom.position() == 2u && !after_reset.empty())) {
                            all_swept_valid = false;
                        }
                    } else {
                        std::vector<uint8_t> check_save;
                        gm_oom.save_state(check_save);
                        if (!(gm_oom.position() == 3u && vec_bit_equal(ref_after2, probe_lg) && !check_save.empty())) {
                            all_swept_valid = false;
                        }
                        hit_clean_pre_oom = true;
                    }
                }
                // Verify clean pre-mutation OOM leaves saved full image byte-for-byte identical BEFORE advancing!
                {
                    FaultyGpuDevOps eq_ops;
                    auto gm_eq = fx_nc.make_gpu_model(eq_ops, /*repeatable=*/true);
                    gm_eq.load_state(init_blob.data(), init_blob.size());
                    bool pre_threw = false;
                    try {
                        ScopedFailNewAfter fna(0);
                        std::vector<float> lg;
                        gm_eq.forward_all(next2, 2u, /*record_window=*/true, &lg, nullptr);
                    } catch (const std::exception &) {
                        pre_threw = true;
                    }
                    std::vector<uint8_t> eq_after;
                    gm_eq.save_state(eq_after);
                    require(pre_threw && eq_after == init_blob,
                            "F02/F21 pre-mutation OOM preserves full saved image byte-for-byte before advancing");
                }
                require(hit_clean_pre_oom && all_swept_valid,
                        "F02 P0 pre-mutation reserve/window OOM sweep leaves used GPU owner cleanly untouched and saveable");

                // (b2) Post-mutation failure after token 1 advances position in forward_all_ik2_real(record_window=false)
                //      MUST mark active_slot_poisoned_ persistently (NOT reset by begin_fault_run() on next forward)!
                const std::string ik2_p_path = g_tmp.file("mini_ik2_r7_poison.gguf");
                write_mini_ik2_gguf_ex(ik2_p_path, /*KVH=*/2u, /*n_layers=*/2u);
                MiniModelFixture fx_ik2_p(ik2_p_path);
                FaultyGpuDevOps ik_p_ops;
                auto ik_p = fx_ik2_p.make_gpu_model(ik_p_ops, /*repeatable=*/true);
                (void) ik_p.forward(init2, 2u);
                const int copies_at_2 = ik_p_ops.copy_calls;
                // Measure exact copy calls for 1 single IK2 token step:
                FaultyGpuDevOps ik_m_ops;
                auto ik_m = fx_ik2_p.make_gpu_model(ik_m_ops, /*repeatable=*/true);
                (void) ik_m.forward(init2, 2u);
                const int c_before_one = ik_m_ops.copy_calls;
                (void) ik_m.forward(&next2[0], 1u);
                const int copies_per_tok = ik_m_ops.copy_calls - c_before_one;
                require(copies_per_tok > 0, "F02 measured IK2 per-token copy count");

                // Inject failure strictly inside token 2 (after token 1 has mutated position 2 -> 3!):
                ik_p_ops.fail_copy_after = copies_at_2 + copies_per_tok + 1;
                bool post_mut_threw = false;
                try {
                    std::vector<float> lg2;
                    ik_p.forward_all(next2, 2u, /*record_window=*/false, &lg2, nullptr);
                } catch (const std::exception &) {
                    post_mut_threw = true;
                }
                ik_p_ops.fail_copy_after = -1;
                // Repeated forward() calls, save_state(), AND save_fixed_state() MUST ALL stay refused!
                bool fwd1_refused = false, fwd2_refused = false, save_refused = false, fx_refused = false;
                try { (void) ik_p.forward(&next2[0], 1u); } catch (const std::exception &) { fwd1_refused = true; }
                try { (void) ik_p.forward(&next2[0], 1u); } catch (const std::exception &) { fwd2_refused = true; }
                try { std::vector<uint8_t> d; ik_p.save_state(d); } catch (const std::exception &) { save_refused = true; }
                try { std::vector<uint8_t> d; ik_p.save_fixed_state(d); } catch (const std::exception &) { fx_refused = true; }
                ik_p.reset();
                const std::vector<float> ik_after_reset = ik_p.forward(init2, 2u);
                require(post_mut_threw && fwd1_refused && fwd2_refused && save_refused && fx_refused &&
                            ik_p.position() == 2u && !ik_after_reset.empty(),
                        "F02 P0 post-mutation GPU failure sets persistent active_slot_poisoned_ refusing forward/save until reset()");
            }

            // (c) Finding 39 (P1): Live native GpuStore preservation-copy failure (0 leaked allocs via
            //     ScopedNativeStoreGrowOps!) AND partial multi-store native growth failure under
            //     persistent host OOM (0-alloc catch -> poisons owner cleanly)!
            {
                FaultyGpuDevOps ns_src_ops;
                auto ns_src = fx_nc.make_gpu_model(ns_src_ops, /*repeatable=*/true);
                std::vector<uint32_t> p260(260u, 3u);
                (void) ns_src.forward(p260.data(), static_cast<uint32_t>(p260.size()));
                std::vector<uint8_t> nc_blob_260;
                ns_src.save_state(nc_blob_260);

                // (c1) Preservation copy failure during first native GpuStore growth (nc_k_store 256 -> 512):
                //      Use integrated_dev=true so initial cap is 256 (not 2048), proving nc_k_store ACTUALLY
                //      allocates a new 512-row buffer and ScopedNativeStoreGrowOps frees it on copy failure!
                FaultyGpuDevOps ns_dst_ops;
                ns_dst_ops.integrated_dev = true;
                auto ns_dst = fx_nc.make_gpu_model(ns_dst_ops, /*repeatable=*/true);
                const uint32_t p2[2] = {5u, 7u};
                (void) ns_dst.forward(p2, 2u);
                const int live_before_copy     = ns_dst_ops.live_allocs;
                const int allocs_before_copy   = ns_dst_ops.total_allocs;
                const int releases_before_copy = ns_dst_ops.total_releases;
                ns_dst_ops.fail_copy_after     = ns_dst_ops.copy_calls + 1;
                bool native_copy_threw = false;
                try { ns_dst.load_state(nc_blob_260.data(), nc_blob_260.size()); }
                catch (const std::exception &) { native_copy_threw = true; }
                ns_dst_ops.fail_copy_after = -1;
                require(native_copy_threw &&
                            ns_dst_ops.total_allocs == allocs_before_copy + 1 &&
                            ns_dst_ops.total_releases == releases_before_copy + 1 &&
                            ns_dst_ops.live_allocs == live_before_copy,
                        "F39 native GpuStore preservation-copy failure leaks ZERO allocations via ScopedNativeStoreGrowOps");

                // (c2a) Single-layer intra-group transactional grow_kv_group rollback (nc_k_store staged
                //       256->512, nc_v_store alloc fails!) under persistent host OOM (g_forbid_new_on_thread=true):
                //       rollback runs with ZERO host allocations, leaks ZERO buffers, and keeps owner usable!
                {
                    FaultyGpuDevOps ns_tx_ops;
                    ns_tx_ops.integrated_dev = true;
                    auto ns_tx = fx_nc.make_gpu_model(ns_tx_ops, /*repeatable=*/true);
                    (void) ns_tx.forward(p2, 2u);
                    const int live_before_tx   = ns_tx_ops.live_allocs;
                    const int allocs_before_tx = ns_tx_ops.total_allocs;
                    ns_tx_ops.fail_alloc_after = allocs_before_tx + 1;  // allow nc_k_store stage, fail nc_v_store!
                    ns_tx_ops.forbid_host_new_on_alloc_fail = true;
                    bool tx_threw = false;
                    try {
                        ns_tx.load_state(nc_blob_260.data(), nc_blob_260.size());
                    } catch (const std::exception &) {
                        g_forbid_new_on_thread = false;
                        tx_threw = true;
                    } catch (...) {
                        g_forbid_new_on_thread = false;
                        throw;
                    }
                    g_forbid_new_on_thread = false;
                    const int allocs_after_tx = ns_tx_ops.total_allocs;
                    const int live_after_tx   = ns_tx_ops.live_allocs;
                    const int forbid_after_tx = g_forbidden_new_hits;
                    ns_tx_ops.fail_alloc_after = -1;
                    ns_tx_ops.forbid_host_new_on_alloc_fail = false;
                    const auto post_tx_lg = ns_tx.forward(p2, 1u);
                    require(tx_threw &&
                                allocs_after_tx == allocs_before_tx + 1 &&
                                live_after_tx == live_before_tx &&
                                forbid_after_tx == 0 && !post_tx_lg.empty(),
                            "F39 intra-group grow_kv_group rollback executes with ZERO host allocations and keeps owner usable"
                            " (threw=" + std::to_string(tx_threw) +
                            " allocs=" + std::to_string(allocs_after_tx - allocs_before_tx) +
                            " live_d=" + std::to_string(live_after_tx - live_before_tx) +
                            " forbid=" + std::to_string(forbid_after_tx) + ")");
                }

                // (c2b) Multi-layer partial native growth failure (layer 1 commits its 3-store group
                //       256->512, layer 2 alloc fails!) under persistent host OOM (g_forbid_new_on_thread=true):
                //       catch runs with ZERO host allocations and marks owner persistently unusable!
                {
                    const std::string nc2_path = g_tmp.file("mini_nc_f39_2attn.gguf");
                    write_mini_nc_real_gguf_ex(nc2_path, "M**");
                    MiniModelFixture fx_nc2(nc2_path);
                    FaultyGpuDevOps ns2_src_ops;
                    auto ns2_src = fx_nc2.make_gpu_model(ns2_src_ops, /*repeatable=*/true);
                    (void) ns2_src.forward(p260.data(), static_cast<uint32_t>(p260.size()));
                    std::vector<uint8_t> nc2_blob_260;
                    ns2_src.save_state(nc2_blob_260);

                    FaultyGpuDevOps ns_oom_ops;
                    ns_oom_ops.integrated_dev = true;
                    auto ns_oom = fx_nc2.make_gpu_model(ns_oom_ops, /*repeatable=*/true);
                    (void) ns_oom.forward(p2, 2u);
                    const int allocs_before_partial = ns_oom_ops.total_allocs;
                    // Allow layer 1's 3-store group (k, v, ki) to commit, then fail layer 2's first store!
                    ns_oom_ops.fail_alloc_after = allocs_before_partial + 3;
                    ns_oom_ops.forbid_host_new_on_alloc_fail = true;
                    bool partial_native_threw = false;
                    try {
                        ns_oom.load_state(nc2_blob_260.data(), nc2_blob_260.size());
                    } catch (const std::exception &) {
                        g_forbid_new_on_thread = false;
                        partial_native_threw = true;
                    } catch (...) {
                        g_forbid_new_on_thread = false;
                        throw;
                    }
                    g_forbid_new_on_thread = false;
                    ns_oom_ops.fail_alloc_after = -1;
                    ns_oom_ops.forbid_host_new_on_alloc_fail = false;
                    bool poisoned_after_partial = false;
                    try { (void) ns_oom.forward(p2, 1u); }
                    catch (const std::exception &) { poisoned_after_partial = true; }
                    require(partial_native_threw &&
                                ns_oom_ops.total_allocs == allocs_before_partial + 3 &&
                                g_forbidden_new_hits == 0 && poisoned_after_partial,
                            "F39 partial native growth catch executes with ZERO host allocations and poisons owner");
                }

                // (c3) Finding 39 (P1): Unambiguous release ownership across GpuStore (nc_k_store) AND
                //      QuantIndexStore (glm53_ik_store with indexer_quant=true) under BOTH:
                //      - post-free throwing release(old) (matching SYCL q4s_ctx.cpp:845-871): store already
                //        owns valid replacement np, so reset() and teardown produce ZERO UAF, ZERO double-free,
                //        and live_allocs == 0 after teardown;
                //      - pre-free throwing release(old): store owns valid np, reset() and teardown produce
                //        ZERO UAF and ZERO double-free (leaving only the single unfreed old pointer);
                //      - preservation-copy failure + throwing rollback release(np): primary copy error surfaces,
                //        slot is poisoned until reset(), ZERO UAF and ZERO double-free through teardown.
                for (bool post_free : {true, false}) {
                    const uint64_t glob_bef = maya::e2e::gpu_model::global_live_allocs();
                    FaultyGpuDevOps rel_ops;
                    rel_ops.integrated_dev            = true;
                    rel_ops.retain_freed_for_uaf_check = true;
                    rel_ops.release_throw_after_free  = post_free;
                    bool rel_threw = false, fwd_ref = false, sv_ref = false, ok_post_reset = false;
                    int live_bef = 0, live_after_fail = 0, live_after_reset = 0;
                    uint64_t st_live_bef = 0u, st_live_fail = 0u, st_live_reset = 0u;
                    uint64_t bytes_after_fail = 0u, bytes_after_reset = 0u;
                    {
                        auto rel_nc = fx_nc.make_gpu_model(rel_ops, /*repeatable=*/true);
                        (void) rel_nc.forward(p2, 2u);
                        live_bef    = rel_ops.live_allocs;
                        st_live_bef = rel_nc.stats().live_device_allocs;
                        rel_ops.fail_release_at = rel_ops.total_releases;
                        try { rel_nc.load_state(nc_blob_260.data(), nc_blob_260.size()); }
                        catch (const std::exception &) { rel_threw = true; }
                        live_after_fail  = rel_ops.live_allocs;
                        st_live_fail     = rel_nc.stats().live_device_allocs;
                        bytes_after_fail = rel_nc.stats().device_bytes_allocated;
                        try { (void) rel_nc.forward(p2, 1u); } catch (const std::exception &) { fwd_ref = true; }
                        try { std::vector<uint8_t> d; rel_nc.save_state(d); } catch (const std::exception &) { sv_ref = true; }
                        rel_nc.reset();
                        live_after_reset  = rel_ops.live_allocs;
                        st_live_reset     = rel_nc.stats().live_device_allocs;
                        bytes_after_reset = rel_nc.stats().device_bytes_allocated;
                        ok_post_reset     = !rel_nc.forward(p2, 2u).empty();
                    }
                    const int exp_fail_live = post_free ? live_bef : (live_bef + 1);
                    const uint64_t exp_st_fail = post_free ? st_live_bef : (st_live_bef + 1u);
                    const bool bytes_settled = post_free ? (bytes_after_reset == bytes_after_fail)
                                                         : (bytes_after_reset < bytes_after_fail);
                    require(rel_threw && rel_ops.release_throw_count == 1 &&
                                live_after_fail == exp_fail_live && st_live_fail == exp_st_fail &&
                                live_after_reset == live_bef && st_live_reset == st_live_bef && bytes_settled &&
                                rel_ops.live_allocs == 0 &&
                                maya::e2e::gpu_model::global_live_allocs() == glob_bef &&
                                rel_ops.uaf_hits == 0 && rel_ops.double_free_hits == 0 &&
                                fwd_ref && sv_ref && ok_post_reset,
                            "F39 GpuStore pre/post-free throwing release(old) drains survivors in reset()/dtor and settles all alloc/byte counters ONCE (0 live after dtor)");
                }
                {
                    // Direct destructor drain WITHOUT calling reset() on pre-free throwing release(old)
                    // AND pre-grow survivor record-allocation failure (ScopedFailNewAfter(0) before ops.alloc)!
                    const uint64_t glob_bef = maya::e2e::gpu_model::global_live_allocs();
                    FaultyGpuDevOps dtor_pre_ops;
                    dtor_pre_ops.integrated_dev             = true;
                    dtor_pre_ops.retain_freed_for_uaf_check = true;
                    dtor_pre_ops.release_throw_after_free   = false;
                    bool dtor_pre_threw = false;
                    {
                        auto dnc = fx_nc.make_gpu_model(dtor_pre_ops, /*repeatable=*/true);
                        (void) dnc.forward(p2, 2u);
                        dtor_pre_ops.fail_release_at = dtor_pre_ops.total_releases;
                        try { dnc.load_state(nc_blob_260.data(), nc_blob_260.size()); }
                        catch (const std::exception &) { dtor_pre_threw = true; }
                        // Intentionally destroy WITHOUT reset() -> ~gpu_model() MUST drain survivor to 0 live!
                    }
                    // Finding 39 & 21(b): Use IDENTICAL milestones (both first reaching st.nc_k_store
                    // ops.alloc >=2 AND full load_state success) on Cold vs Pre-warmed models (warming
                    // failed_release_records_ via slot 1 then freeing slot 1 so live_device_allocs == 0
                    // on BOTH!), and directly observe std::bad_alloc (g_fail_new_hits == 1) on the
                    // exact failed_release_records_.reserve(...) size (multiple of sizeof(FailedReleaseRecord)=24B)
                    // right before st.nc_k_store's ops.alloc!
                    int k_cold_kv   = -1;
                    int k_warm_kv   = -1;
                    int k_cold_full = -1;
                    int k_warm_full = -1;
                    size_t cold_reserve_fail_bytes = 0u;
                    bool cold_reserve_bad_alloc    = false;
                    bool rec_oom_all_clean         = true;
                    constexpr size_t kFailedRelRecBytes = sizeof(void *) + sizeof(uint64_t) + sizeof(uint64_t);  // 24B
                    for (int lim = 0; lim < 128 && (k_cold_kv < 0 || k_cold_full < 0); ++lim) {
                        FaultyGpuDevOps rec_oom_ops;
                        rec_oom_ops.integrated_dev             = true;
                        rec_oom_ops.retain_freed_for_uaf_check = true;
                        {
                            auto rnc = fx_nc.make_gpu_model(rec_oom_ops, /*repeatable=*/true);
                            bool threw = false;
                            bool threw_ba = false;
                            try {
                                ScopedFailNewAfter fna(lim);
                                rnc.load_state(nc_blob_260.data(), nc_blob_260.size());
                            } catch (const std::bad_alloc &) {
                                threw    = true;
                                threw_ba = true;
                            } catch (const std::exception &) {
                                threw = true;
                            }
                            if (k_cold_kv < 0) {
                                if (rec_oom_ops.allocs_ge_32k <= 1) {
                                    if (!threw) {
                                        rec_oom_all_clean = false;
                                    } else {
                                        cold_reserve_fail_bytes = g_last_failed_new_bytes;
                                        cold_reserve_bad_alloc  = (threw_ba && g_fail_new_hits == 1);
                                    }
                                } else {
                                    k_cold_kv = lim;
                                }
                            }
                            if (k_cold_full < 0 && !threw && rec_oom_ops.allocs_ge_32k >= 4) {
                                k_cold_full = lim;
                            }
                        }
                        if (rec_oom_ops.live_allocs != 0 || rec_oom_ops.uaf_hits != 0 ||
                            rec_oom_ops.double_free_hits != 0) {
                            rec_oom_all_clean = false;
                        }
                    }
                    for (int lim = 0; lim < 128 && (k_warm_kv < 0 || k_warm_full < 0); ++lim) {
                        FaultyGpuDevOps warm_ops;
                        warm_ops.integrated_dev             = true;
                        warm_ops.retain_freed_for_uaf_check = true;
                        {
                            auto wnc = fx_nc.make_gpu_model(warm_ops, /*repeatable=*/true);
                            wnc.select_slot(1u);
                            wnc.load_state(nc_blob_260.data(), nc_blob_260.size());
                            wnc.select_slot(0u);
                            wnc.free_slot(1u);
                            const int kv_before = warm_ops.allocs_ge_32k;
                            bool threw = false;
                            try {
                                ScopedFailNewAfter fna(lim);
                                wnc.load_state(nc_blob_260.data(), nc_blob_260.size());
                            } catch (const std::exception &) {
                                threw = true;
                            }
                            if (k_warm_kv < 0 && (warm_ops.allocs_ge_32k - kv_before) >= 2) {
                                k_warm_kv = lim;
                            }
                            if (k_warm_full < 0 && !threw && (warm_ops.allocs_ge_32k - kv_before) >= 4) {
                                k_warm_full = lim;
                            }
                        }
                    }
                    require(dtor_pre_threw && dtor_pre_ops.live_allocs == 0 &&
                                dtor_pre_ops.uaf_hits == 0 && dtor_pre_ops.double_free_hits == 0 &&
                                k_cold_kv >= 2 && k_warm_kv >= 1 && k_warm_kv < k_cold_kv &&
                                k_cold_full >= k_cold_kv && k_warm_full >= k_warm_kv &&
                                k_warm_full < k_cold_full &&
                                cold_reserve_bad_alloc && cold_reserve_fail_bytes >= 2u * kFailedRelRecBytes &&
                                (cold_reserve_fail_bytes % kFailedRelRecBytes) == 0u &&
                                rec_oom_all_clean &&
                                maya::e2e::gpu_model::global_live_allocs() == glob_bef,
                            "F39/F21(b) ~gpu_model() drains pre-free survivor to 0 live and identical-milestone cold vs warm reserve check directly observes failing FailedReleaseRecord reserve before ops.alloc");
                }
                for (bool post_free : {true, false}) {
                    // Preservation-copy failure + pre/post-free throwing rollback release(np) on native GpuStore:
                    const uint64_t glob_bef = maya::e2e::gpu_model::global_live_allocs();
                    FaultyGpuDevOps rb_ops;
                    rb_ops.integrated_dev            = true;
                    rb_ops.retain_freed_for_uaf_check = true;
                    rb_ops.release_throw_after_free  = post_free;
                    std::string rb_err;
                    bool fwd_ref = false, ok_post_reset = false;
                    int live_bef = 0, live_after_fail = 0, live_after_reset = 0;
                    uint64_t bytes_bef = 0u, bytes_after_reset = 0u;
                    {
                        auto rb_nc = fx_nc.make_gpu_model(rb_ops, /*repeatable=*/true);
                        (void) rb_nc.forward(p2, 2u);
                        live_bef  = rb_ops.live_allocs;
                        bytes_bef = rb_nc.stats().device_bytes_allocated;
                        rb_ops.fail_copy_after = rb_ops.copy_calls + 1;
                        rb_ops.fail_release_at = rb_ops.total_releases;
                        try { rb_nc.load_state(nc_blob_260.data(), nc_blob_260.size()); }
                        catch (const std::exception &e) { rb_err = e.what(); }
                        rb_ops.fail_copy_after = -1;
                        live_after_fail = rb_ops.live_allocs;
                        try { (void) rb_nc.forward(p2, 1u); } catch (const std::exception &) { fwd_ref = true; }
                        rb_nc.reset();
                        live_after_reset  = rb_ops.live_allocs;
                        bytes_after_reset = rb_nc.stats().device_bytes_allocated;
                        ok_post_reset     = !rb_nc.forward(p2, 2u).empty();
                    }
                    const int exp_fail_live = post_free ? live_bef : (live_bef + 1);
                    require(rb_err.find("copy failure") != std::string::npos &&
                                rb_ops.release_throw_count == 1 &&
                                live_after_fail == exp_fail_live &&
                                live_after_reset == live_bef && bytes_after_reset == bytes_bef &&
                                rb_ops.uaf_hits == 0 && rb_ops.double_free_hits == 0 &&
                                rb_ops.live_allocs == 0 &&
                                maya::e2e::gpu_model::global_live_allocs() == glob_bef &&
                                fwd_ref && ok_post_reset,
                            "F39 GpuStore copy failure + pre/post-free throwing rollback release(np) preserves primary error, drains survivor, settles bytes, and yields 0 live after dtor");
                }
                {
                    FaultyGpuDevOps gsrc_ops;
                    auto gsrc = fx_glm.make_gpu_model(gsrc_ops, /*repeatable=*/true);
                    gsrc.set_indexer_quant(true);
                    (void) gsrc.forward(p260.data(), static_cast<uint32_t>(p260.size()));
                    std::vector<uint8_t> glm_blob_260;
                    gsrc.save_state(glm_blob_260);

                    for (bool post_free : {true, false}) {
                        const uint64_t glob_bef = maya::e2e::gpu_model::global_live_allocs();
                        FaultyGpuDevOps grel_ops;
                        grel_ops.integrated_dev            = true;
                        grel_ops.retain_freed_for_uaf_check = true;
                        grel_ops.release_throw_after_free  = post_free;
                        bool qrel_threw = false, qfwd_ref = false, qsv_ref = false, qok_reset = false;
                        int live_bef = 0, live_after_fail = 0, live_after_reset = 0;
                        uint64_t st_live_bef = 0u, st_live_fail = 0u, st_live_reset = 0u;
                        {
                            auto grel = fx_glm.make_gpu_model(grel_ops, /*repeatable=*/true);
                            grel.set_indexer_quant(true);
                            (void) grel.forward(p2, 2u);
                            live_bef    = grel_ops.live_allocs;
                            st_live_bef = grel.stats().live_device_allocs;
                            // glm53_kv_store releases once first (+0), then glm53_ik_store (QuantIndexStore) releases (+1)!
                            grel_ops.fail_release_at = grel_ops.total_releases + 1;
                            try { grel.load_state(glm_blob_260.data(), glm_blob_260.size()); }
                            catch (const std::exception &) { qrel_threw = true; }
                            live_after_fail = grel_ops.live_allocs;
                            st_live_fail    = grel.stats().live_device_allocs;
                            try { (void) grel.forward(p2, 1u); } catch (const std::exception &) { qfwd_ref = true; }
                            try { std::vector<uint8_t> d; grel.save_state(d); } catch (const std::exception &) { qsv_ref = true; }
                            grel.reset();
                            live_after_reset = grel_ops.live_allocs;
                            st_live_reset    = grel.stats().live_device_allocs;
                            qok_reset        = !grel.forward(p2, 2u).empty();
                        }
                        const int exp_fail_live    = post_free ? live_bef : (live_bef + 1);
                        const uint64_t exp_st_fail = post_free ? st_live_bef : (st_live_bef + 1u);
                        require(qrel_threw && grel_ops.release_throw_count == 1 &&
                                    live_after_fail == exp_fail_live && st_live_fail == exp_st_fail &&
                                    live_after_reset == live_bef && st_live_reset == st_live_bef &&
                                    grel_ops.live_allocs == 0 &&
                                    maya::e2e::gpu_model::global_live_allocs() == glob_bef &&
                                    grel_ops.uaf_hits == 0 && grel_ops.double_free_hits == 0 &&
                                    qfwd_ref && qsv_ref && qok_reset,
                                "F39 QuantIndexStore pre/post-free throwing release(old) drains survivors in reset()/dtor and settles all alloc counters ONCE (0 live after dtor)");
                    }

                    // Finding 39 (P1): BOTH QuantIndexStore rollback outcomes (preservation-copy
                    // failure + pre/post-free throwing rollback release(np)), checking live buffers,
                    // device bytes baseline, unresolved accounting, and global count after dtor!
                    for (bool post_free : {true, false}) {
                        const uint64_t glob_bef = maya::e2e::gpu_model::global_live_allocs();
                        FaultyGpuDevOps qrb_ops;
                        qrb_ops.integrated_dev             = true;
                        qrb_ops.retain_freed_for_uaf_check = true;
                        qrb_ops.release_throw_after_free   = post_free;
                        std::string qrb_err;
                        bool qfwd_ref = false, qok_reset = false;
                        int live_bef = 0, live_after_fail = 0, live_after_reset = 0;
                        uint64_t st_live_bef = 0u, st_live_fail = 0u, st_live_reset = 0u;
                        uint64_t bytes_bef = 0u, bytes_after_fail = 0u, bytes_after_reset = 0u;
                        uint64_t unres_fail = 0u, unres_reset = 0u;
                        {
                            auto qrb = fx_glm.make_gpu_model(qrb_ops, /*repeatable=*/true);
                            qrb.set_indexer_quant(true);
                            (void) qrb.forward(p2, 2u);
                            live_bef    = qrb_ops.live_allocs;
                            st_live_bef = qrb.stats().live_device_allocs;
                            bytes_bef   = qrb.stats().device_bytes_allocated;
                            // Copy #1 preserves glm53_kv_store (succeeds and releases old kv_store at release +0);
                            // Copy #2 preserves glm53_ik_store (QuantIndexStore -> fails!), triggering
                            // rollback release(np) at release +1!
                            qrb_ops.fail_copy_after = qrb_ops.copy_calls + 2;
                            qrb_ops.fail_release_at = qrb_ops.total_releases + 1;
                            try { qrb.load_state(glm_blob_260.data(), glm_blob_260.size()); }
                            catch (const std::exception &e) { qrb_err = e.what(); }
                            qrb_ops.fail_copy_after = -1;
                            live_after_fail  = qrb_ops.live_allocs;
                            st_live_fail     = qrb.stats().live_device_allocs;
                            bytes_after_fail = qrb.stats().device_bytes_allocated;
                            unres_fail       = qrb.stats().unresolved_release_allocs;
                            try { (void) qrb.forward(p2, 1u); } catch (const std::exception &) { qfwd_ref = true; }
                            qrb.reset();
                            live_after_reset  = qrb_ops.live_allocs;
                            st_live_reset     = qrb.stats().live_device_allocs;
                            bytes_after_reset = qrb.stats().device_bytes_allocated;
                            unres_reset       = qrb.stats().unresolved_release_allocs;
                            qok_reset         = !qrb.forward(p2, 2u).empty();
                        }
                        const int exp_fail_live    = post_free ? live_bef : (live_bef + 1);
                        const uint64_t exp_st_fail = post_free ? st_live_bef : (st_live_bef + 1u);
                        const uint64_t exp_unres   = post_free ? 0u : 1u;
                        const bool bytes_ok = post_free ? (bytes_after_reset == bytes_after_fail)
                                                        : (bytes_after_reset < bytes_after_fail);
                        require(qrb_err.find("copy failure") != std::string::npos &&
                                    qrb_ops.release_throw_count == 1 &&
                                    live_after_fail == exp_fail_live && st_live_fail == exp_st_fail &&
                                    unres_fail == exp_unres && unres_reset == 0u &&
                                    live_after_reset == live_bef && st_live_reset == st_live_bef &&
                                    bytes_ok && bytes_after_reset >= bytes_bef &&
                                    qrb_ops.live_allocs == 0 &&
                                    maya::e2e::gpu_model::global_live_allocs() == glob_bef &&
                                    qrb_ops.uaf_hits == 0 && qrb_ops.double_free_hits == 0 &&
                                    qfwd_ref && qok_reset,
                                "F39 QuantIndexStore copy failure + pre/post-free throwing rollback release(np) preserves primary error, drains survivor, settles bytes, and yields 0 live after dtor");
                    }

                    // Finding 39 (P1): reset() MUST fail on unresolved retained/unknown records
                    // INDEPENDENTLY of whether err_out was populated (omit_release_err_out = true),
                    // AND default q4_dev_ops::release_checked throw path (returning unknown) MUST
                    // preserve unresolved accounting & pointers without double-free or silent drift!
                    {
                        const uint64_t glob_bef = maya::e2e::gpu_model::global_live_allocs();
                        FaultyGpuDevOps noerr_ops;
                        noerr_ops.integrated_dev             = true;
                        noerr_ops.retain_freed_for_uaf_check = true;
                        noerr_ops.release_throw_after_free   = false;
                        noerr_ops.omit_release_err_out       = true;
                        bool grow_threw = false, reset1_threw = false, poisoned_after_r1 = false;
                        uint64_t unres_a1 = 0u, unres_b1 = 0u, unres_a2 = 0u, unres_b2 = 0u;
                        {
                            auto nnc = fx_nc.make_gpu_model(noerr_ops, /*repeatable=*/true);
                            (void) nnc.forward(p2, 2u);
                            noerr_ops.fail_release_at = noerr_ops.total_releases;
                            try { nnc.load_state(nc_blob_260.data(), nc_blob_260.size()); }
                            catch (const std::exception &) { grow_threw = true; }
                            // Retry during reset() STILL returns retained with err_out == nullptr!
                            noerr_ops.fail_release_at = noerr_ops.total_releases;
                            try { nnc.reset(); }
                            catch (const std::exception &) { reset1_threw = true; }
                            poisoned_after_r1 = nnc.slot_poisoned();
                            unres_a1          = nnc.stats().unresolved_release_allocs;
                            unres_b1          = nnc.stats().unresolved_release_bytes;
                            // Disarm failure -> second reset() drains cleanly and clears unresolved counts!
                            noerr_ops.omit_release_err_out = false;
                            nnc.reset();
                            unres_a2 = nnc.stats().unresolved_release_allocs;
                            unres_b2 = nnc.stats().unresolved_release_bytes;
                        }
                        require(grow_threw && reset1_threw && poisoned_after_r1 &&
                                    unres_a1 == 1u && unres_b1 > 0u &&
                                    unres_a2 == 0u && unres_b2 == 0u &&
                                    noerr_ops.live_allocs == 0 &&
                                    noerr_ops.uaf_hits == 0 && noerr_ops.double_free_hits == 0 &&
                                    maya::e2e::gpu_model::global_live_allocs() == glob_bef,
                                "F39 reset() fails on unresolved retained record even when err_out is null and drains cleanly once device recovers");

                        // Default q4_dev_ops::release_checked throw path (both pre-free and post-free
                        // throwing release() -> returns unknown): verify unresolved record & byte charge
                        // are preserved explicitly across repeated reset() (never cleared/retried/double-freed)!
                        for (bool post_free : {false, true}) {
                            const uint64_t glob_u_bef = maya::e2e::gpu_model::global_live_allocs();
                            FaultyGpuDevOps def_ops;
                            def_ops.integrated_dev              = true;
                            def_ops.retain_freed_for_uaf_check  = true;
                            def_ops.release_throw_after_free    = post_free;
                            def_ops.use_default_release_checked = true;
                            bool def_grow_threw = false, def_r1_threw = false, def_r2_threw = false;
                            uint64_t unres_after_fail = 0u, unres_bytes_fail = 0u;
                            uint64_t unres_after_r2 = 0u, unres_bytes_r2 = 0u;
                            int rel_throws_after_r2 = 0;
                            {
                                auto dnc = fx_nc.make_gpu_model(def_ops, /*repeatable=*/true);
                                (void) dnc.forward(p2, 2u);
                                def_ops.fail_release_at = def_ops.total_releases;
                                try { dnc.load_state(nc_blob_260.data(), nc_blob_260.size()); }
                                catch (const std::exception &) { def_grow_threw = true; }
                                unres_after_fail = dnc.stats().unresolved_release_allocs;
                                unres_bytes_fail = dnc.stats().unresolved_release_bytes;
                                try { dnc.reset(); } catch (const std::exception &) { def_r1_threw = true; }
                                try { dnc.reset(); } catch (const std::exception &) { def_r2_threw = true; }
                                unres_after_r2      = dnc.stats().unresolved_release_allocs;
                                unres_bytes_r2      = dnc.stats().unresolved_release_bytes;
                                rel_throws_after_r2 = def_ops.release_throw_count;
                            }
                            const int exp_dtor_live = post_free ? 0 : 1;
                            // global_live_allocs() intentionally keeps +1 for the unresolved unknown
                            // allocation rather than silently decrementing without consumption proof!
                            require(def_grow_threw && def_r1_threw && def_r2_threw &&
                                        unres_after_fail == 1u && unres_bytes_fail > 0u &&
                                        unres_after_r2 == 1u && unres_bytes_r2 == unres_bytes_fail &&
                                        rel_throws_after_r2 == 1 &&
                                        def_ops.double_free_hits == 0 && def_ops.uaf_hits == 0 &&
                                        def_ops.live_allocs == exp_dtor_live &&
                                        maya::e2e::gpu_model::global_live_allocs() == glob_u_bef + 1u,
                                    "F39 default q4_dev_ops::release_checked throw path preserves unknown record & byte accounting across reset()/dtor with 0 double-free");
                        }

                        // Retained -> unknown transition during reset() with err_out == nullptr:
                        {
                            const uint64_t glob_t_bef = maya::e2e::gpu_model::global_live_allocs();
                            FaultyGpuDevOps tr_ops;
                            tr_ops.integrated_dev             = true;
                            tr_ops.retain_freed_for_uaf_check = true;
                            tr_ops.release_throw_after_free   = false;
                            bool g_threw = false, r1_threw = false, r2_threw = false;
                            uint64_t ua1 = 0u, ub1 = 0u, ua2 = 0u, ub2 = 0u;
                            int rt_after_r2 = 0;
                            {
                                auto tnc = fx_nc.make_gpu_model(tr_ops, /*repeatable=*/true);
                                (void) tnc.forward(p2, 2u);
                                tr_ops.fail_release_at = tr_ops.total_releases;
                                try { tnc.load_state(nc_blob_260.data(), nc_blob_260.size()); }
                                catch (const std::exception &) { g_threw = true; }
                                // On first reset() drain retry, return unknown with err_out == nullptr:
                                tr_ops.omit_release_err_out  = true;
                                tr_ops.force_unknown_release = true;
                                tr_ops.fail_release_at       = tr_ops.total_releases;
                                try { tnc.reset(); } catch (const std::exception &) { r1_threw = true; }
                                ua1 = tnc.stats().unresolved_release_allocs;
                                ub1 = tnc.stats().unresolved_release_bytes;
                                // Second reset() MUST still fail without calling release_checked again!
                                tr_ops.force_unknown_release = false;
                                tr_ops.omit_release_err_out  = false;
                                try { tnc.reset(); } catch (const std::exception &) { r2_threw = true; }
                                ua2         = tnc.stats().unresolved_release_allocs;
                                ub2         = tnc.stats().unresolved_release_bytes;
                                rt_after_r2 = tr_ops.release_throw_count;
                            }
                            require(g_threw && r1_threw && r2_threw &&
                                        ua1 == 1u && ub1 > 0u && ua2 == 1u && ub2 == ub1 &&
                                        rt_after_r2 == 2 && tr_ops.double_free_hits == 0 &&
                                        tr_ops.live_allocs == 1 &&
                                        maya::e2e::gpu_model::global_live_allocs() == glob_t_bef + 1u,
                                    "F39 drain retained->unknown transition with null err_out preserves pointer & bytes and never double-frees");
                        }
                    }

                    // Direct bare GpuStore & QuantIndexStore release controls (Findings 39 & 21):
                    // (1) ensure_capacity post-free throw detaches old before release(old);
                    // (2) direct bare release() with counting on_free hook under ALL FOUR outcomes
                    //     (freed, freed_with_error, retained, unknown) injected directly on release()!
                    FaultyGpuDevOps u_ops;
                    u_ops.retain_freed_for_uaf_check = true;
                    u_ops.release_throw_after_free   = true;
                    q4_launch ul{};
                    ul.dev = 0;
                    maya::kv::GpuStore gs;
                    gs.configure(MAYA_KV_F16, 32u, 16u);
                    (void) gs.ensure_capacity(u_ops, 0, ul, 16u, 0u);
                    void *gs_old = gs.raw_ptr();
                    u_ops.fail_release_at = u_ops.total_releases;
                    bool gs_threw = false;
                    try { (void) gs.ensure_capacity(u_ops, 0, ul, 32u, 8u); }
                    catch (const std::exception &) { gs_threw = true; }
                    void *gs_new = gs.raw_ptr();
                    gs.clear(u_ops, ul);
                    gs.release(u_ops, 0);

                    maya::kv::QuantIndexStore qs;
                    qs.configure(32u, true, 16u);
                    (void) qs.ensure_capacity(u_ops, 0, ul, 16u, 0u);
                    void *qs_old = qs.raw_ptr();
                    u_ops.fail_release_at = u_ops.total_releases;
                    bool qs_threw = false;
                    try { (void) qs.ensure_capacity(u_ops, 0, ul, 32u, 8u); }
                    catch (const std::exception &) { qs_threw = true; }
                    void *qs_new = qs.raw_ptr();
                    qs.clear(u_ops, ul);
                    qs.release(u_ops, 0);

                    auto check_bare_store_release_outcomes = [&]() -> bool {
                        const q4_release_status outcomes[4] = {
                            q4_release_status::freed,
                            q4_release_status::freed_with_error,
                            q4_release_status::retained,
                            q4_release_status::unknown,
                        };
                        for (q4_release_status st_inj : outcomes) {
                            const bool consumed = (st_inj == q4_release_status::freed ||
                                                   st_inj == q4_release_status::freed_with_error);
                            FaultyGpuDevOps b_ops;
                            b_ops.retain_freed_for_uaf_check = true;
                            maya::kv::GpuStore bgs;
                            bgs.configure(MAYA_KV_F16, 32u, 16u);
                            (void) bgs.ensure_capacity(b_ops, 0, ul, 16u, 0u);
                            void *gp = bgs.raw_ptr();
                            if (st_inj != q4_release_status::freed) b_ops.fail_release_for_ptr[gp] = st_inj;
                            int g_free_hits = 0;
                            bgs.release(b_ops, 0, [&]() noexcept { ++g_free_hits; });
                            const bool g_ok = (bgs.raw_ptr() == nullptr &&
                                               g_free_hits == (consumed ? 1 : 0) &&
                                               b_ops.live_allocs == (consumed ? 0 : 1) &&
                                               b_ops.release_attempts_by_ptr[gp] == 1);
                            if (!consumed) b_ops.release(0, gp, q4_mem::device);

                            maya::kv::QuantIndexStore bqs;
                            bqs.configure(32u, true, 16u);
                            (void) bqs.ensure_capacity(b_ops, 0, ul, 16u, 0u);
                            void *qp = bqs.raw_ptr();
                            if (st_inj != q4_release_status::freed) b_ops.fail_release_for_ptr[qp] = st_inj;
                            int q_free_hits = 0;
                            bqs.release(b_ops, 0, [&]() noexcept { ++q_free_hits; });
                            const bool q_ok = (bqs.raw_ptr() == nullptr &&
                                               q_free_hits == (consumed ? 1 : 0) &&
                                               b_ops.live_allocs == (consumed ? 0 : 1) &&
                                               b_ops.release_attempts_by_ptr[qp] == 1);
                            if (!consumed) b_ops.release(0, qp, q4_mem::device);
                            if (!g_ok || !q_ok || b_ops.live_allocs != 0 ||
                                b_ops.double_free_hits != 0 || b_ops.uaf_hits != 0) {
                                return false;
                            }
                        }
                        return true;
                    };
                    require(gs_threw && gs_new != nullptr && gs_new != gs_old &&
                                qs_threw && qs_new != nullptr && qs_new != qs_old &&
                                u_ops.uaf_hits == 0 && u_ops.double_free_hits == 0 && u_ops.live_allocs == 0 &&
                                check_bare_store_release_outcomes(),
                            "F39/F21 direct GpuStore & QuantIndexStore detach old before release and bare release() honors counting on_free across all 4 release statuses");

                    // Finding 39 (P1 Round 12):
                    // (1) Zero initial spare records & more failures than initial spare capacity:
                    //     fresh model with NO native grow allocates transfer slot and grows it 6 times,
                    //     failing 5 old releases as retained and 1 as unknown -> ZERO dropped records,
                    //     exact live/unresolved counts & bytes before/after reset(), exact 1 attempt for unknown!
                    {
                        const uint64_t glob_x_bef = maya::e2e::gpu_model::global_live_allocs();
                        FaultyGpuDevOps x_ops;
                        x_ops.integrated_dev             = true;
                        x_ops.retain_freed_for_uaf_check = true;
                        bool x_ok = false;
                        void *unk_ptr = nullptr;
                        {
                            auto xm = fx_nc.make_gpu_model(x_ops, /*repeatable=*/true);
                            const uint32_t counts[7] = {1u, 16u, 64u, 256u, 1024u, 4096u, 16384u};
                            void *cur_p = xm.stage_xfer_ptr(0u, counts[0]);
                            uint64_t sum_ret_bytes = 0u;
                            uint64_t unk_bytes     = 0u;
                            for (int gi = 0; gi < 6; ++gi) {
                                const uint64_t old_b = x_ops.live_map[cur_p].bytes;
                                if (gi < 5) {
                                    x_ops.fail_release_for_ptr[cur_p] = q4_release_status::retained;
                                    sum_ret_bytes += old_b;
                                } else {
                                    x_ops.fail_release_for_ptr[cur_p] = q4_release_status::unknown;
                                    unk_ptr   = cur_p;
                                    unk_bytes = old_b;
                                }
                                cur_p = xm.stage_xfer_ptr(0u, counts[gi + 1]);
                            }
                            const uint64_t cur_bytes = x_ops.live_map[cur_p].bytes;
                            const auto st_bef = xm.stats();
                            bool r1_threw = false, r2_threw = false;
                            try { xm.reset(); } catch (const std::exception &) { r1_threw = true; }
                            const auto st_aft1 = xm.stats();
                            try { xm.reset(); } catch (const std::exception &) { r2_threw = true; }
                            const auto st_aft2 = xm.stats();
                            x_ok = (st_bef.unresolved_release_allocs == 6u &&
                                    st_bef.unresolved_release_bytes == sum_ret_bytes + unk_bytes &&
                                    st_bef.live_device_allocs == 7u &&
                                    st_bef.device_bytes_allocated == sum_ret_bytes + unk_bytes + cur_bytes &&
                                    r1_threw && r2_threw &&
                                    st_aft1.unresolved_release_allocs == 1u &&
                                    st_aft1.unresolved_release_bytes == unk_bytes &&
                                    st_aft1.live_device_allocs == 2u &&
                                    st_aft1.device_bytes_allocated == unk_bytes + cur_bytes &&
                                    st_aft2.unresolved_release_allocs == 1u &&
                                    st_aft2.unresolved_release_bytes == unk_bytes &&
                                    x_ops.release_attempts_by_ptr[unk_ptr] == 1 &&
                                    x_ops.double_free_hits == 0 && x_ops.uaf_hits == 0);
                        }
                        require(x_ok && x_ops.live_allocs == 1 &&
                                    x_ops.release_attempts_by_ptr[unk_ptr] == 1 &&
                                    maya::e2e::gpu_model::global_live_allocs() == glob_x_bef + 1u,
                                "F39 P1 fresh model transfer-slot growths never drop records past initial spare capacity and settle bytes/attempts exactly");
                    }

                    // (2) Parked slot teardown (free_slot(1)) with BOTH GpuStore (retained) AND
                    //     QuantIndexStore (unknown) on GLM53 -> exact handoff to failed_release_records_!
                    {
                        const uint64_t glob_p_bef = maya::e2e::gpu_model::global_live_allocs();
                        FaultyGpuDevOps p_ops;
                        p_ops.integrated_dev             = true;
                        p_ops.retain_freed_for_uaf_check = true;
                        bool p_ok = false;
                        void *s1_ik_ptr = nullptr;
                        {
                            auto pm = fx_glm.make_gpu_model(p_ops, /*repeatable=*/true);
                            pm.set_indexer_quant(true);
                            (void) pm.forward(p2, 2u);
                            const uint64_t s0_live  = pm.stats().live_device_allocs;
                            const uint64_t s0_bytes = pm.stats().device_bytes_allocated;
                            const size_t ord_bef_s1 = p_ops.dev_alloc_order.size();
                            pm.select_slot(1u);
                            (void) pm.forward(p2, 2u);
                            // Bind slot 1's EXACT GpuStore (glm53_kv_store: 256*64*4 = 65536B) and
                            // QuantIndexStore (glm53_ik_store: 256*idx_i8_row_bytes(32) = 9216B) via
                            // save_state() copy_src_log (never colliding with StepGraph's 65536B scratch!).
                            p_ops.copy_src_log.clear();
                            std::vector<uint8_t> s1_probe_blob;
                            pm.save_state(s1_probe_blob);
                            std::unordered_set<void *> s1_new_allocs;
                            for (size_t i = ord_bef_s1; i < p_ops.dev_alloc_order.size(); ++i) {
                                s1_new_allocs.insert(p_ops.dev_alloc_order[i]);
                            }
                            void *s1_kv_ptr = nullptr;
                            uint64_t s1_kv_bytes = 0u, s1_ik_bytes = 0u;
                            const size_t ik_store_bytes = 256u * maya::kv::idx_i8_row_bytes(32u);
                            for (const auto &entry : p_ops.copy_src_log) {
                                void *ap = const_cast<void *>(entry.first);
                                if (s1_new_allocs.count(ap) == 0u) continue;
                                auto it = p_ops.live_map.find(ap);
                                if (it == p_ops.live_map.end()) continue;
                                if (s1_kv_ptr == nullptr && it->second.bytes == 256u * 64u * sizeof(float) &&
                                    entry.second == 2u * 64u * sizeof(float)) {
                                    s1_kv_ptr   = ap;
                                    s1_kv_bytes = it->second.bytes;
                                } else if (s1_ik_ptr == nullptr && it->second.bytes == ik_store_bytes &&
                                           entry.second == 2u * maya::kv::idx_i8_row_bytes(32u)) {
                                    s1_ik_ptr   = ap;
                                    s1_ik_bytes = it->second.bytes;
                                }
                            }
                            pm.select_slot(0u);
                            if (s1_kv_ptr != nullptr && s1_ik_ptr != nullptr) {
                                p_ops.fail_release_for_ptr[s1_kv_ptr] = q4_release_status::retained;
                                p_ops.fail_release_for_ptr[s1_ik_ptr] = q4_release_status::unknown;
                                pm.free_slot(1u);
                                const auto st_bef = pm.stats();
                                bool r1_threw = false, r2_threw = false;
                                try { pm.reset(); } catch (const std::exception &) { r1_threw = true; }
                                const auto st_aft1 = pm.stats();
                                try { pm.reset(); } catch (const std::exception &) { r2_threw = true; }
                                const auto st_aft2 = pm.stats();
                                p_ok = (st_bef.unresolved_release_allocs == 2u &&
                                        st_bef.unresolved_release_bytes == s1_kv_bytes + s1_ik_bytes &&
                                        st_bef.live_device_allocs == s0_live + 2u &&
                                        st_bef.device_bytes_allocated == s0_bytes + s1_kv_bytes + s1_ik_bytes &&
                                        r1_threw && r2_threw &&
                                        st_aft1.unresolved_release_allocs == 1u &&
                                        st_aft1.unresolved_release_bytes == s1_ik_bytes &&
                                        st_aft1.live_device_allocs == s0_live + 1u &&
                                        st_aft1.device_bytes_allocated == s0_bytes + s1_ik_bytes &&
                                        st_aft2.unresolved_release_allocs == 1u &&
                                        st_aft2.unresolved_release_bytes == s1_ik_bytes &&
                                        p_ops.release_attempts_by_ptr[s1_kv_ptr] == 2 &&
                                        p_ops.release_attempts_by_ptr[s1_ik_ptr] == 1 &&
                                        p_ops.double_free_hits == 0 && p_ops.uaf_hits == 0);
                            }
                        }
                        require(p_ok && p_ops.live_allocs == 1 &&
                                    p_ops.release_attempts_by_ptr[s1_ik_ptr] == 1 &&
                                    maya::e2e::gpu_model::global_live_allocs() == glob_p_bef + 1u,
                                "F39 P1 parked slot free_slot(1) routes BOTH GpuStore (retained) and QuantIndexStore (unknown) release failures into failed_release_records_ with exact bytes and retry counts");
                    }

                    // (2b) Parked slot teardown (free_slot(1)) with StepGraph device buffers
                    //      (d_argmax_scratch_ retained, d_step_state_/d_argmax_out_ unknown) ->
                    //      exact handoff to failed_release_records_, exact bytes/retry counts, and
                    //      allocation-free ~gpu_model() settlement!
                    {
                        const uint64_t glob_sg_bef = maya::e2e::gpu_model::global_live_allocs();
                        FaultyGpuDevOps sg_ops;
                        sg_ops.integrated_dev             = true;
                        sg_ops.retain_freed_for_uaf_check = true;
                        bool sg_ok = false;
                        int sg_dtor_forbid_hits = -1;
                        void *s1_sg_scr_ptr = nullptr;
                        void *s1_sg_out_ptr = nullptr;
                        {
                            auto gm = fx_glm.make_gpu_model(sg_ops, /*repeatable=*/true);
                            gm.set_indexer_quant(true);
                            (void) gm.forward(p2, 2u);
                            const uint64_t s0_live  = gm.stats().live_device_allocs;
                            const uint64_t s0_bytes = gm.stats().device_bytes_allocated;
                            const size_t ord_bef_s1 = sg_ops.dev_alloc_order.size();
                            gm.select_slot(1u);
                            (void) gm.forward(p2, 2u);
                            sg_ops.copy_src_log.clear();
                            std::vector<uint8_t> s1_probe_blob;
                            gm.save_state(s1_probe_blob);
                            std::unordered_set<void *> kv_like_ptrs;
                            for (const auto &entry : sg_ops.copy_src_log) {
                                kv_like_ptrs.insert(const_cast<void *>(entry.first));
                            }
                            uint64_t s1_sg_scr_bytes = 0u, s1_sg_out_bytes = 0u;
                            for (size_t i = ord_bef_s1; i < sg_ops.dev_alloc_order.size(); ++i) {
                                void *ap = sg_ops.dev_alloc_order[i];
                                if (kv_like_ptrs.count(ap) != 0u) continue;
                                auto it = sg_ops.live_map.find(ap);
                                if (it == sg_ops.live_map.end() || it->second.kind != q4_mem::device) continue;
                                if (s1_sg_scr_ptr == nullptr && it->second.bytes == 65536u) {
                                    s1_sg_scr_ptr   = ap;
                                    s1_sg_scr_bytes = it->second.bytes;
                                } else if (s1_sg_out_ptr == nullptr && it->second.bytes == 256u) {
                                    s1_sg_out_ptr   = ap;
                                    s1_sg_out_bytes = it->second.bytes;
                                }
                            }
                            gm.select_slot(0u);
                            if (s1_sg_scr_ptr != nullptr && s1_sg_out_ptr != nullptr) {
                                sg_ops.fail_release_for_ptr[s1_sg_scr_ptr] = q4_release_status::retained;
                                sg_ops.fail_release_for_ptr[s1_sg_out_ptr] = q4_release_status::unknown;
                                gm.free_slot(1u);
                                const auto st_bef = gm.stats();
                                bool r1_threw = false, r2_threw = false;
                                try { gm.reset(); } catch (const std::exception &) { r1_threw = true; }
                                const auto st_aft = gm.stats();
                                try { gm.reset(); } catch (const std::exception &) { r2_threw = true; }
                                const auto st_aft2 = gm.stats();
                                sg_ok = (st_bef.unresolved_release_allocs == 2u &&
                                         st_bef.unresolved_release_bytes == s1_sg_scr_bytes + s1_sg_out_bytes &&
                                         st_bef.live_device_allocs == s0_live + 2u &&
                                         st_bef.device_bytes_allocated == s0_bytes + s1_sg_scr_bytes + s1_sg_out_bytes &&
                                         r1_threw && r2_threw &&
                                         st_aft.unresolved_release_allocs == 1u &&
                                         st_aft.unresolved_release_bytes == s1_sg_out_bytes &&
                                         st_aft.live_device_allocs == s0_live + 1u &&
                                         st_aft.device_bytes_allocated == s0_bytes + s1_sg_out_bytes &&
                                         st_aft2.unresolved_release_allocs == 1u &&
                                         st_aft2.unresolved_release_bytes == s1_sg_out_bytes &&
                                         sg_ops.release_attempts_by_ptr[s1_sg_scr_ptr] == 2 &&
                                         sg_ops.release_attempts_by_ptr[s1_sg_out_ptr] == 1 &&
                                         sg_ops.double_free_hits == 0 && sg_ops.uaf_hits == 0);
                            }
                            g_forbidden_new_hits   = 0;
                            g_forbid_new_on_thread = true;
                        }
                        g_forbid_new_on_thread = false;
                        sg_dtor_forbid_hits = g_forbidden_new_hits;
                        require(sg_ok && sg_dtor_forbid_hits == 0 &&
                                    sg_ops.live_allocs == 1 &&
                                    sg_ops.release_attempts_by_ptr[s1_sg_out_ptr] == 1 &&
                                    maya::e2e::gpu_model::global_live_allocs() == glob_sg_bef + 1u,
                                "F39 P1 parked slot free_slot(1) routes StepGraph retained and unknown device releases into failed_release_records_ with exact bytes and retry counts");
                    }

                    // (3) Retained staged device buffer rollback against known live byte baseline
                    //     (proves ZERO double-subtraction on staged rollback + drain!):
                    {
                        const std::string gqa_rb_path = g_tmp.file("mini_gqa_f39_rb.gguf");
                        const maya::recipe::layer_recipe gqa4[4] = {
                            {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                             static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
                            {maya::recipe::mixer_gqa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                             static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_ple)},
                            {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                             static_cast<uint8_t>(maya::recipe::flag_moe)},
                            {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
                             static_cast<uint8_t>(maya::recipe::flag_moe)},
                        };
                        write_mini_ring_gguf(gqa_rb_path, "qwen38", "qwen38", gqa4,
                                             maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel, 0u);
                        MiniModelFixture fx_gqa_rb(gqa_rb_path);
                        FaultyGpuDevOps ssrc_ops;
                        auto ssrc = fx_gqa_rb.make_gpu_model(ssrc_ops, /*repeatable=*/true);
                        std::vector<uint32_t> p70_rb(70u, 3u);
                        (void) ssrc.forward(p70_rb.data(), static_cast<uint32_t>(p70_rb.size()));
                        std::vector<uint8_t> blob_p70_rb;
                        ssrc.save_state(blob_p70_rb);

                        const uint64_t glob_s_bef = maya::e2e::gpu_model::global_live_allocs();
                        FaultyGpuDevOps s_ops;
                        s_ops.retain_freed_for_uaf_check = true;
                        bool s_ok = false;
                        {
                            auto sm = fx_gqa_rb.make_gpu_model(s_ops, /*repeatable=*/true);
                            (void) sm.forward(p2, 2u);
                            const uint64_t live_base  = sm.stats().live_device_allocs;
                            const uint64_t bytes_base = sm.stats().device_bytes_allocated;
                            const size_t ord_bef      = s_ops.dev_alloc_order.size();
                            s_ops.fail_copy_after = s_ops.copy_calls + 1;
                            s_ops.fail_release_at = s_ops.total_releases;
                            s_ops.release_throw_after_free = false;  // retained!
                            bool ld_threw = false;
                            try { sm.load_state(blob_p70_rb.data(), blob_p70_rb.size()); }
                            catch (const std::exception &) { ld_threw = true; }
                            s_ops.fail_copy_after = -1;
                            const uint64_t staged_bytes =
                                (s_ops.dev_alloc_order.size() > ord_bef)
                                    ? s_ops.live_map[s_ops.dev_alloc_order[ord_bef]].bytes
                                    : 0u;
                            const auto st_fail = sm.stats();
                            sm.reset();
                            const auto st_rst = sm.stats();
                            s_ok = (ld_threw && staged_bytes > 0u &&
                                    st_fail.live_device_allocs == live_base + 1u &&
                                    st_fail.device_bytes_allocated == bytes_base + staged_bytes &&
                                    st_fail.unresolved_release_allocs == 1u &&
                                    st_fail.unresolved_release_bytes == staged_bytes &&
                                    st_rst.live_device_allocs == live_base &&
                                    st_rst.device_bytes_allocated == bytes_base &&
                                    st_rst.unresolved_release_allocs == 0u &&
                                    st_rst.unresolved_release_bytes == 0u &&
                                    s_ops.double_free_hits == 0 && s_ops.uaf_hits == 0);
                        }
                        require(s_ok && s_ops.live_allocs == 0 &&
                                    maya::e2e::gpu_model::global_live_allocs() == glob_s_bef,
                                "F39 P1 retained staged device buffer rollback settles byte charge exactly once across reset() with zero double-subtraction");
                    }

                    // (4) Finding T1 (P1 Round 12): ~gpu_model() (release_all() noexcept) draining
                    //     a retained survivor whose retry returns freed_with_error with null err_out
                    //     while heap allocation failure is armed MUST perform ZERO heap allocations,
                    //     settle cleanly, and destroy without terminating; reset() MUST still throw!
                    {
                        const uint64_t glob_t1_bef = maya::e2e::gpu_model::global_live_allocs();
                        FaultyGpuDevOps t1_dtor_ops;
                        t1_dtor_ops.integrated_dev             = true;
                        t1_dtor_ops.retain_freed_for_uaf_check = true;
                        bool dtor_grow_threw = false;
                        int  dtor_forbid_hits = -1;
                        {
                            {
                                auto gm_t1 = fx_nc.make_gpu_model(t1_dtor_ops, /*repeatable=*/true);
                                (void) gm_t1.forward(p2, 2u);
                                t1_dtor_ops.release_throw_after_free = false;
                                t1_dtor_ops.fail_release_at          = t1_dtor_ops.total_releases;
                                try { gm_t1.load_state(nc_blob_260.data(), nc_blob_260.size()); }
                                catch (const std::exception &) { dtor_grow_threw = true; }
                                // Identify the single retained survivor and arm its retry during ~gpu_model()
                                // to return freed_with_error with omit_release_err_out=true!
                                void *surv_ptr = nullptr;
                                for (const auto &kv : t1_dtor_ops.release_attempts_by_ptr) {
                                    if (t1_dtor_ops.live_map.count(kv.first) != 0u) surv_ptr = kv.first;
                                }
                                if (surv_ptr != nullptr) {
                                    t1_dtor_ops.omit_release_err_out           = true;
                                    t1_dtor_ops.fail_release_for_ptr[surv_ptr] = q4_release_status::freed_with_error;
                                }
                                g_forbidden_new_hits   = 0;
                                g_forbid_new_on_thread = true;
                            }  // ~gpu_model() -> release_all() noexcept -> drain_retained_releases(false)
                            g_forbid_new_on_thread = false;
                            dtor_forbid_hits = g_forbidden_new_hits;
                        }
                        // Separate reset() check confirming reset() STILL throws q4::error on the same condition!
                        FaultyGpuDevOps t1_rst_ops;
                        t1_rst_ops.integrated_dev             = true;
                        t1_rst_ops.retain_freed_for_uaf_check = true;
                        bool rst_grow_threw = false, rst_drain_threw = false, rst_settled_ok = false;
                        {
                            auto gm_r = fx_nc.make_gpu_model(t1_rst_ops, /*repeatable=*/true);
                            (void) gm_r.forward(p2, 2u);
                            const uint64_t live_bef  = gm_r.stats().live_device_allocs;
                            const uint64_t bytes_bef = gm_r.stats().device_bytes_allocated;
                            t1_rst_ops.release_throw_after_free = false;
                            t1_rst_ops.fail_release_at          = t1_rst_ops.total_releases;
                            try { gm_r.load_state(nc_blob_260.data(), nc_blob_260.size()); }
                            catch (const std::exception &) { rst_grow_threw = true; }
                            void *surv_ptr = nullptr;
                            for (const auto &kv : t1_rst_ops.release_attempts_by_ptr) {
                                if (t1_rst_ops.live_map.count(kv.first) != 0u) surv_ptr = kv.first;
                            }
                            if (surv_ptr != nullptr) {
                                t1_rst_ops.omit_release_err_out          = true;
                                t1_rst_ops.fail_release_for_ptr[surv_ptr] = q4_release_status::freed_with_error;
                            }
                            try { gm_r.reset(); }
                            catch (const q4::error &) { rst_drain_threw = true; }
                            const auto st_after_err = gm_r.stats();
                            rst_settled_ok = (gm_r.slot_poisoned() &&
                                              st_after_err.unresolved_release_allocs == 0u &&
                                              st_after_err.unresolved_release_bytes == 0u &&
                                              st_after_err.live_device_allocs == live_bef &&
                                              st_after_err.device_bytes_allocated > bytes_bef);
                            gm_r.reset();  // clean second reset unpoisons cleanly
                        }
                        require(dtor_grow_threw && dtor_forbid_hits == 0 &&
                                    t1_dtor_ops.live_allocs == 0 &&
                                    t1_dtor_ops.double_free_hits == 0 && t1_dtor_ops.uaf_hits == 0 &&
                                    rst_grow_threw && rst_drain_threw && rst_settled_ok &&
                                    t1_rst_ops.live_allocs == 0 &&
                                    maya::e2e::gpu_model::global_live_allocs() == glob_t1_bef,
                                "T1 P1 ~gpu_model() drains retained->freed_with_error(null err_out) with zero heap allocs and normal destruction while reset() still throws");
                    }
                }
            }

            // (d) Finding 16 (P1): Direct NC and GLM53 whole-graph capture/has/launch MUST refuse
            //     when communicator lacks immutable lifetime token!
            //     Plus Finding 02/21: Direct nc_tp_finish_step, nc_tp_read_whole_graph_result, and
            //     glm53_tp_finish_step fault injection (OOM / invalid token) MUST arm finish_poison
            //     before key construction/reservation and quarantine owner until reset()!
            {
                FaultyGpuDevOps tp_ops;
                maya::exec::MultiGpuAllReduce comm(tp_ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/false, 4096u);
                maya::e2e::gpu_model::tp_rank_config tcfg{};
                tcfg.tp_rank   = 0u;
                tcfg.tp_degree = 2u;

                auto nc_tp = fx_nc.make_gpu_model(tp_ops, /*repeatable=*/false);
                nc_tp.configure_tp(tcfg);
                nc_tp.nc_tp_prepare_whole_step(1u);
                const auto nc_key = nc_tp.nc_tp_graph_key(0u, false, true, 1u);
                const std::vector<uint32_t> active_layers = {0u, 1u};
                uint32_t nc_ar = 0u;
                const bool nc_cap_ok = nc_tp.nc_tp_capture_whole_graph(3u, 0u, true, false, nc_key, active_layers, comm, &nc_ar);
                bool nc_launch_threw = false;
                try { nc_tp.nc_tp_launch_whole_graph(3u, true, false); }
                catch (const std::exception &) { nc_launch_threw = true; }
                require(!nc_cap_ok && !nc_tp.nc_tp_has_whole_graph(nc_key) && nc_launch_threw,
                        "F16 NC direct whole-graph capture/has/launch refuse unverified communicator without immutable token");

                // Finding 02/21: Direct nc_tp_read_whole_graph_result invalid token + OOM quarantine!
                {
                    bool wg_bad_tok_threw = false;
                    try {
                        nc_tp.nc_tp_read_whole_graph_result(9999u, false, false, nullptr, nullptr, nullptr);
                    } catch (const std::exception &) { wg_bad_tok_threw = true; }
                    bool wg_fwd_ref = false, wg_sv_ref = false;
                    const uint32_t t1 = 3u;
                    try { (void) nc_tp.forward(&t1, 1u); } catch (const std::exception &) { wg_fwd_ref = true; }
                    try { std::vector<uint8_t> s; nc_tp.save_state(s); } catch (const std::exception &) { wg_sv_ref = true; }
                    nc_tp.reset();
                    bool wg_oom_threw = false;
                    try {
                        ScopedFailNewAfter fna(0);
                        nc_tp.nc_tp_read_whole_graph_result(3u, false, false, nullptr, nullptr, nullptr);
                    } catch (const std::exception &) { wg_oom_threw = true; }
                    bool wg_oom_fwd_ref = false;
                    try { (void) nc_tp.forward(&t1, 1u); } catch (const std::exception &) { wg_oom_fwd_ref = true; }
                    nc_tp.reset();

                    // Direct nc_tp_finish_step OOM hitting prefix_model_key / reserve_history_commit!
                    bool ncf_oom_threw = false;
                    try {
                        ScopedFailNewAfter fna(0);
                        nc_tp.nc_tp_finish_step(0u, false, 1u, false, false, false, false, &t1, false, 0u, nc_key,
                                                nullptr, nullptr, nullptr, nullptr, nullptr);
                    } catch (const std::exception &) { ncf_oom_threw = true; }
                    bool ncf_fwd_ref = false, ncf_sv_ref = false;
                    try { (void) nc_tp.forward(&t1, 1u); } catch (const std::exception &) { ncf_fwd_ref = true; }
                    try { std::vector<uint8_t> s; nc_tp.save_state(s); } catch (const std::exception &) { ncf_sv_ref = true; }
                    nc_tp.reset();
                    const std::vector<float> nc_after_reset = nc_tp.forward(&t1, 1u);
                    require(wg_bad_tok_threw && wg_fwd_ref && wg_sv_ref &&
                                wg_oom_threw && wg_oom_fwd_ref &&
                                ncf_oom_threw && ncf_fwd_ref && ncf_sv_ref && !nc_after_reset.empty(),
                            "F02/F21 direct nc_tp_read_whole_graph_result & nc_tp_finish_step fault injection quarantines owner until reset()");
                }

                auto glm_tp = fx_glm.make_gpu_model(tp_ops, /*repeatable=*/false);
                glm_tp.configure_tp(tcfg);
                const uint32_t gt1 = 3u;
                glm_tp.glm53_tp_prepare_step(&gt1, 1u, false, false);
                const auto glm_key = glm_tp.glm53_tp_graph_key(1u);
                uint32_t glm_ar = 0u;
                const bool glm_cap_ok = glm_tp.glm53_tp_capture_whole_graph(&gt1, 1u, 0u, false, false, true, 0u, glm_key, comm, &glm_ar);
                bool glm_launch_threw = false;
                try { glm_tp.glm53_tp_launch_whole_graph(&gt1, 1u, 0u, 0u); }
                catch (const std::exception &) { glm_launch_threw = true; }
                require(!glm_cap_ok && !glm_tp.glm53_tp_has_whole_graph(0u, glm_key) && glm_launch_threw,
                        "F16 GLM53 direct whole-graph capture/has/launch refuse unverified communicator without immutable token");

                // Finding 02/21: Direct glm53_tp_finish_step OOM hitting prefix_model_key / reserve_history_commit!
                {
                    bool g53_oom_threw = false;
                    try {
                        ScopedFailNewAfter fna(0);
                        glm_tp.glm53_tp_finish_step(&gt1, 1u, 0u, false, false, false, false, nullptr, nullptr, nullptr);
                    } catch (const std::exception &) { g53_oom_threw = true; }
                    bool g53_fwd_ref = false, g53_sv_ref = false;
                    try { (void) glm_tp.forward(&gt1, 1u); } catch (const std::exception &) { g53_fwd_ref = true; }
                    try { std::vector<uint8_t> s; glm_tp.save_state(s); } catch (const std::exception &) { g53_sv_ref = true; }
                    glm_tp.reset();
                    const std::vector<float> g53_after_reset = glm_tp.forward(&gt1, 1u);
                    require(g53_oom_threw && g53_fwd_ref && g53_sv_ref && !g53_after_reset.empty(),
                            "F02/F21 direct glm53_tp_finish_step OOM quarantines owner until reset()");
                }
            }
        }

        // 7. Findings 44 (P0), 19 (P1), 09 (P1): Live host gpu_model Hy4 direct 3-in-4 finish,
        //    mismatched finish count/tokens + subsequent Engram lookup, separately prepared helper,
        //    mismatched use_d_pos refusal, real failed begin without manual clear(), and GPU slot selection!
        {
            const std::string hy4_path = g_tmp.file("mini_hy4_r7_gpu.gguf");
            write_mini_hy4_real_gguf(hy4_path);
            MiniModelFixture fx_hy4(hy4_path);
            FaultyGpuDevOps hy_ops;
            maya::exec::MultiGpuAllReduce hy_comm(hy_ops, {0, 1}, 0, /*repeatable=*/false, 4096u);
            maya::e2e::gpu_model::tp_rank_config tcfg{};
            tcfg.tp_rank   = 0u;
            tcfg.tp_degree = 2u;

            auto hy_gm = fx_hy4.make_gpu_model(hy_ops, /*repeatable=*/true);
            hy_gm.configure_tp(tcfg);

            // (a) Finding 19: Real failed begin (out-of-range token) leaves NO stale pending state
            //     without calling any manual clear(), so clean retry succeeds!
            {
                const uint32_t bad_toks[2] = {3u, 9999u};
                bool bad_begin_threw = false;
                try { hy_gm.hy4_tp_begin_step(bad_toks, 2u, nullptr, 2u); }
                catch (const std::exception &) { bad_begin_threw = true; }
                bool fin_without_begin_threw = false;
                try {
                    hy_gm.hy4_tp_finish_step(2u, false, false, false, false, nullptr, nullptr, nullptr, false, bad_toks);
                } catch (const std::exception &) {
                    fin_without_begin_threw = true;
                }
                require(bad_begin_threw && fin_without_begin_threw && hy_gm.position() == 0u,
                        "F19/F44 failed hy4_tp_begin_step clears pending state cleanly without manual clear()");
            }

            // (b) Finding 44 (P0) & 19 (P1): Direct 3-in-4 padded begin -> A->B->A slot switch stale
            //     device-position word check -> mismatched finish count (4) AND mismatched token identity
            //     rejected cleanly without advancing pos -> matching finish(3) succeeds -> subsequent
            //     1-row begin + Engram lookup + save_state succeeds!
            {
                const uint32_t toks4[4]     = {3u, 5u, 7u, 1u};  // 3 logical tokens + 1 pad
                const uint32_t wrong_t3[3]  = {3u, 5u, 9u};
                hy_gm.hy4_tp_begin_step(toks4, /*count=*/4u, nullptr, /*logical_count=*/3u);

                // Finding 19: Mismatched staged device position (pos+1 = 1 != 0) MUST be refused on
                // BOTH hy4_tp_emit_trunk_device_sync(use_d_pos=true) AND hy4_tp_replay_trunk_graph
                // with exact staged-position diagnostic (checked BEFORE empty-graph refusal!).
                hy_gm.hy4_tp_stage_pos(1u);
                std::string dpos_err, replay_err;
                try {
                    hy_gm.hy4_tp_emit_trunk_device_sync(4u, /*pos0=*/0u, /*rank=*/0u, hy_comm, /*use_d_pos=*/true);
                } catch (const std::exception &e) {
                    dpos_err = e.what();
                }
                try {
                    hy_gm.hy4_tp_replay_trunk_graph(4u, false, /*pos0=*/0u);
                } catch (const std::exception &e) {
                    replay_err = e.what();
                }
                require(dpos_err.find("staged device position does not match") != std::string::npos &&
                            replay_err.find("staged device position does not match") != std::string::npos,
                        "F19 mismatched hy4_tp_stage_pos refused with exact staged-position diagnostic on BOTH device_sync and replay");

                // Finding 19 (P1): Alternating A -> B -> A slot switch overwrites the shared device-position
                // word buffer with slot B's position (1); switching back to slot A MUST invalidate the
                // stale device word on BOTH device_sync(use_d_pos=true) and replay_trunk_graph, and
                // re-staging pos=0 on slot A restores BOTH past the staged-position gate!
                {
                    FaultyGpuDevOps aba_ops;
                    maya::exec::MultiGpuAllReduce aba_comm(aba_ops, {0, 1}, 0, /*repeatable=*/false, 4096u);
                    auto hy_aba = fx_hy4.make_gpu_model(aba_ops, /*repeatable=*/false);
                    hy_aba.configure_tp(tcfg);
                    hy_aba.select_slot(0u);
                    hy_aba.hy4_tp_begin_step(toks4, 4u, nullptr, 3u);
                    aba_ops.copy_log.clear();
                    hy_aba.hy4_tp_stage_pos(0u);
                    const int32_t *d_pos_word = nullptr;
                    for (const auto &cl : aba_ops.copy_log) {
                        if (cl.second == sizeof(int32_t) && cl.first != nullptr) {
                            d_pos_word = static_cast<const int32_t *>(cl.first);
                        }
                    }
                    const int32_t word_after_a = d_pos_word ? *d_pos_word : -1;

                    // Switch A -> B, advance B to pos=1, stage pos=1 on B (overwriting shared d_hy4_tp_pos_!)
                    hy_aba.select_slot(1u);
                    const uint32_t b_t0 = 3u;
                    (void) hy_aba.forward(&b_t0, 1u);
                    hy_aba.hy4_tp_begin_step(&b_t0, 1u, nullptr, 1u);
                    hy_aba.hy4_tp_stage_pos(1u);
                    const int32_t word_after_b = d_pos_word ? *d_pos_word : -1;
                    hy_aba.hy4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &b_t0);

                    // Switch B -> A: shared device word still holds 1 (B's position!), NOT 0!
                    hy_aba.select_slot(0u);
                    const int32_t word_back_on_a = d_pos_word ? *d_pos_word : -1;
                    std::string aba_sync_err, aba_rep_err;
                    try {
                        hy_aba.hy4_tp_emit_trunk_device_sync(4u, 0u, 0u, aba_comm, /*use_d_pos=*/true);
                    } catch (const std::exception &e) {
                        aba_sync_err = e.what();
                    }
                    try {
                        hy_aba.hy4_tp_replay_trunk_graph(4u, false, 0u);
                    } catch (const std::exception &e) {
                        aba_rep_err = e.what();
                    }
                    require(d_pos_word != nullptr && word_after_a == 0 && word_after_b == 1 && word_back_on_a == 1 &&
                                aba_sync_err.find("staged device position does not match") != std::string::npos &&
                                aba_rep_err.find("staged device position does not match") != std::string::npos,
                            "F19 A->B->A slot switch invalidates overwritten shared device-position word on BOTH device_sync and replay");

                    // Re-staging pos=0 on A updates device word back to 0 and PASSES staged-position gate on BOTH!
                    hy_aba.hy4_tp_stage_pos(0u);
                    const int32_t word_restaged = *d_pos_word;
                    std::string post_rep_err, post_sync_err;
                    try {
                        hy_aba.hy4_tp_replay_trunk_graph(4u, false, 0u);
                    } catch (const std::exception &e) {
                        post_rep_err = e.what();
                    }
                    try {
                        hy_aba.hy4_tp_emit_trunk_device_sync(4u, 0u, 0u, aba_comm, /*use_d_pos=*/true);
                    } catch (const std::exception &e) {
                        post_sync_err = e.what();
                    }
                    hy_aba.hy4_tp_finish_step(3u, false, false, false, false, nullptr, nullptr, nullptr, false, toks4);
                    require(word_restaged == 0 &&
                                post_rep_err.find("empty or unverified") != std::string::npos &&
                                post_rep_err.find("staged device position") == std::string::npos &&
                                post_sync_err.find("AllReduce failed") != std::string::npos &&
                                post_sync_err.find("staged device position") == std::string::npos &&
                                hy_aba.position() == 3u,
                            "F19 re-staging pos=0 on slot A restores device word and passes staged-position gate cleanly");
                }

                // Real layer_attn with matching staged position 0 succeeds!
                hy_gm.hy4_tp_stage_pos(0u);
                (void) hy_gm.hy4_tp_layer_attn(0u, 4u, 0u);

                // Save while step is pending finish MUST be refused!
                bool save_while_pending_threw = false;
                try {
                    std::vector<uint8_t> tmp_sv;
                    hy_gm.save_state(tmp_sv);
                } catch (const std::exception &) {
                    save_while_pending_threw = true;
                }
                // Mismatched finish count (4 != logical_count 3) MUST be refused cleanly without advancing pos!
                bool bad_cnt_threw = false;
                try {
                    hy_gm.hy4_tp_finish_step(/*count=*/4u, false, false, false, false, nullptr, nullptr, nullptr, false, toks4);
                } catch (const std::exception &) {
                    bad_cnt_threw = true;
                }
                // Mismatched finish token identity (wrong_t3) MUST be refused cleanly without advancing pos!
                bool bad_tok_threw = false;
                try {
                    hy_gm.hy4_tp_finish_step(/*count=*/3u, false, false, false, false, nullptr, nullptr, nullptr, false, wrong_t3);
                } catch (const std::exception &) {
                    bad_tok_threw = true;
                }
                require(save_while_pending_threw && bad_cnt_threw && bad_tok_threw && hy_gm.position() == 0u,
                        "F44 P0 3-in-4 Hy4 rejects save-while-pending, finish count=4, and wrong tokens without advancing position");

                // Matching 3-in-4 finish succeeds (pos == 3 == hy4_token_hist_.size())!
                hy_gm.hy4_tp_finish_step(/*count=*/3u, false, false, false, false, nullptr, nullptr, nullptr, false, toks4);
                std::vector<uint8_t> hy_sv3;
                hy_gm.save_state(hy_sv3);
                require(hy_gm.position() == 3u && !hy_sv3.empty(),
                        "F44 P0 matching 3-in-4 Hy4 finish advances position to 3 and yields valid saveable state");

                // Subsequent 1-row begin (runs real Engram n-gram lookup over hy4_token_hist_!) + finish succeeds!
                const uint32_t t_next = 11u;
                hy_gm.hy4_tp_begin_step(&t_next, 1u, nullptr, 1u);
                const auto eg_info = hy_gm.hy4_tp_engram_bufs(1u);
                hy_gm.hy4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr, false, &t_next);
                std::vector<uint8_t> hy_sv4;
                hy_gm.save_state(hy_sv4);
                require(hy_gm.position() == 4u && eg_info.d_rows != nullptr && eg_info.rows_b > 0u && !hy_sv4.empty(),
                        "F44 P0 subsequent 1-row Hy4 begin + Engram lookup + finish succeeds cleanly (pos==4 == hist size)");
            }

            // (c) Finding 44 (P0): Separately prepared TP helper (prepare_stage_step(..., bind_tp_finish=true)
            //     -> hy4_tp_finish_step) strictly validates logical count & tokens!
            {
                auto hy_helper = fx_hy4.make_gpu_model(hy_ops, /*repeatable=*/true);
                const uint32_t htoks[3] = {4u, 6u, 8u};
                hy_helper.prepare_stage_step(htoks, 3u, /*bind_tp_finish=*/true);
                bool helper_bad_cnt = false;
                try {
                    hy_helper.hy4_tp_finish_step(4u, false, false, false, false, nullptr, nullptr, nullptr);
                } catch (const std::exception &) {
                    helper_bad_cnt = true;
                }
                hy_helper.hy4_tp_finish_step(3u, false, false, false, false, nullptr, nullptr, nullptr, false, htoks);
                std::vector<uint8_t> h_sv;
                hy_helper.save_state(h_sv);
                require(helper_bad_cnt && hy_helper.position() == 3u && !h_sv.empty(),
                        "F44 P0 separately prepared Hy4 TP helper rejects mismatched finish count and commits matching finish");
            }

            // (c2) Finding 49 (P0): Ordinary non-TP Hy4 2-stage layer splitting (prefill -> BOTH saves ->
            //      decode -> second single-token step -> ping-pong split prefill -> run_stage_prefill_all)
            //      succeeds cleanly without refusing saves or resetting the stage group!
            {
                FaultyGpuDevOps ms_ops;
                auto st0 = fx_hy4.make_gpu_model(ms_ops, /*repeatable=*/true);
                auto st1 = fx_hy4.make_gpu_model(ms_ops, /*repeatable=*/true);
                st0.set_layer_range(0u, 1u, /*is_first=*/true, /*is_last=*/false);
                st1.set_layer_range(1u, 2u, /*is_first=*/false, /*is_last=*/true);
                const std::vector<maya::e2e::gpu_model *> stages = {&st0, &st1};
                const std::vector<int> sdevs = {0, 0};

                const uint32_t pre2[2] = {3u, 5u};
                const uint32_t dec1 = 7u, dec2 = 9u;
                const uint32_t pp4[4] = {11u, 13u, 15u, 17u};
                std::vector<float> lg_pre, lg_d1, lg_d2, lg_pp;

                maya::e2e::run_multistage_step(ms_ops, stages, sdevs, pre2, 2u, false, true, nullptr, &lg_pre);
                std::vector<uint8_t> s0_full, s0_fx, s1_full, s1_fx;
                st0.save_state(s0_full); st0.save_fixed_state(s0_fx);
                st1.save_state(s1_full); st1.save_fixed_state(s1_fx);
                require(st0.position() == 2u && st1.position() == 2u &&
                            !s0_full.empty() && !s0_fx.empty() && !s1_full.empty() && !s1_fx.empty(),
                        "F49 P0 ordinary Hy4 layer-split prefill commits cleanly and allows BOTH save_state and save_fixed_state");

                maya::e2e::run_multistage_step(ms_ops, stages, sdevs, &dec1, 1u, false, true, nullptr, &lg_d1);
                maya::e2e::run_multistage_step(ms_ops, stages, sdevs, &dec2, 1u, false, true, nullptr, &lg_d2);
                s0_full.clear(); s0_fx.clear(); s1_full.clear(); s1_fx.clear();
                st0.save_state(s0_full); st0.save_fixed_state(s0_fx);
                st1.save_state(s1_full); st1.save_fixed_state(s1_fx);
                require(st0.position() == 4u && st1.position() == 4u &&
                            !s0_full.empty() && !s0_fx.empty() && !s1_full.empty() && !s1_fx.empty(),
                        "F49 P0 ordinary Hy4 layer-split consecutive single-token decode steps succeed without group reset and remain saveable");

                maya::e2e::multi_stage_exec_options pp_opt{};
                pp_opt.ping_pong_min_tokens = 2u;
                maya::e2e::multi_stage_exec_stats pp_st{};
                maya::e2e::run_multistage_step(ms_ops, stages, sdevs, pp4, 4u, false, true, nullptr, &lg_pp, pp_opt, &pp_st);
                st0.prepare_stage_step(pre2, 2u);
                st1.prepare_stage_step(pre2, 2u);
                st0.run_stage_prefill_all(pre2, 2u, false, nullptr, nullptr);
                std::vector<float> all_lg;
                st1.run_stage_prefill_all(pre2, 2u, false, &all_lg, nullptr);
                s0_full.clear(); s1_full.clear();
                st0.save_state(s0_full); st1.save_state(s1_full);
                require(pp_st.used_ping_pong && st0.position() == 10u && st1.position() == 10u &&
                            !s0_full.empty() && !s1_full.empty() && !all_lg.empty(),
                        "F49 P0 ordinary Hy4 ping-pong split prefill and run_stage_prefill_all complete cleanly and remain saveable");
            }

            // (c3) Finding 39 (P1): External Hy4 MTP ensure_capacity preservation-copy failure leaks ZERO allocs!
            {
                const std::string hy4_mtp_path = g_tmp.file("mini_hy4_mtp_f39.gguf");
                write_mini_hy4_mtp_gguf(hy4_mtp_path);
                FaultyGpuDevOps mtp_ops;
                mtp_ops.integrated_dev = true;
                auto hy_mtp = fx_hy4.make_gpu_model(mtp_ops, /*repeatable=*/true);
                hy_mtp.attach_mtp(hy4_mtp_path);
                require(hy_mtp.has_mtp(), "F39 attached mini Hy4 MTP drafter cleanly");
                // Fill to pos=250 (nc_mtp_k_store_ cap=256, nc_mtp_pos_=249 > 0), then grow past 256
                // while failing the preservation copy inside hy4_mtp_ensure_kv_cap!
                std::vector<uint32_t> p250(250u, 3u);
                (void) hy_mtp.forward(p250.data(), static_cast<uint32_t>(p250.size()));
                // Finding 39 & 21(b): Enforce SEPARATE MTP vs Trunk store identities, EXACT
                // preserved byte widths verified at copy-injection time, AND exact device byte baseline!
                // In fx_hy4 (KR=40 F32=160B, IVG=32 F32=128B, pooled=16 F32=64B, KP=2):
                //   Phase 1 (240 -> 250): need_seq=250 <= 256 (Trunk stays at 256), while MTP
                //     asks for need_seq+8=258 > 256 -> ONLY nc_mtp_k_store_ grows (256->512),
                //     preserving exact nc_mtp_pos_=239 rows = 239 * 160 = 38240 bytes!
                //   Phase 2 (250 -> 270): MTP stays at 512, while Trunk grows 4 distinct stores:
                //     L0 kv (250*160=40000B), L0 ivg (250*128=32000B), L0 pooled (125*64=8000B),
                //     and L1 kv (250*160=40000B)!
                std::vector<uint32_t> p240(240u, 3u);
                const uint32_t p10[10] = {3u, 5u, 7u, 9u, 11u, 13u, 15u, 17u, 19u, 21u};
                const uint32_t p20[20] = {3u, 5u, 7u, 9u, 11u, 13u, 15u, 17u, 19u, 21u,
                                          3u, 5u, 7u, 9u, 11u, 13u, 15u, 17u, 19u, 21u};
                constexpr size_t kMtpPreserveBytes      = 239u * 40u * sizeof(float);  // 38240
                constexpr size_t kTrunkKvPreserveBytes  = 250u * 40u * sizeof(float);  // 40000
                constexpr size_t kTrunkIvgPreserveBytes = 250u * 32u * sizeof(float);  // 32000
                constexpr size_t kTrunkPoolPreserveBytes = 125u * 16u * sizeof(float); // 8000
                struct PreserveSite {
                    int         copy_ordinal_delta = 0;
                    size_t      expected_bytes     = 0u;
                    const void *src_ptr            = nullptr;
                    size_t      src_alloc_ordinal  = SIZE_MAX;
                    size_t      src_alloc_bytes    = 0u;
                };
                std::vector<PreserveSite> mtp_sites;
                std::vector<PreserveSite> trunk_sites;
                {
                    FaultyGpuDevOps map_ops;
                    map_ops.integrated_dev = true;
                    auto gm_map = fx_hy4.make_gpu_model(map_ops, /*repeatable=*/true);
                    gm_map.attach_mtp(hy4_mtp_path);
                    (void) gm_map.forward(p240.data(), static_cast<uint32_t>(p240.size()));
                    std::unordered_map<const void *, size_t> ptr_to_ord;
                    for (size_t oi = 0u; oi < map_ops.dev_alloc_order.size(); ++oi) {
                        ptr_to_ord[map_ops.dev_alloc_order[oi]] = oi;
                    }
                    std::unordered_set<const void *> pre240_dev_ptrs;
                    for (const auto &kv : map_ops.live_map) {
                        if (kv.second.kind == q4_mem::device) pre240_dev_ptrs.insert(kv.first);
                    }
                    map_ops.copy_src_log.clear();
                    (void) gm_map.forward(p10, 10u);  // Phase 1: MTP-only grow!
                    for (size_t idx = 0u; idx < map_ops.copy_src_log.size(); ++idx) {
                        const void *sp = map_ops.copy_src_log[idx].first;
                        const size_t nb = map_ops.copy_src_log[idx].second;
                        if (pre240_dev_ptrs.count(sp) != 0u && nb == kMtpPreserveBytes && ptr_to_ord.count(sp) != 0u) {
                            void *msp = const_cast<void *>(sp);
                            mtp_sites.push_back({static_cast<int>(idx) + 1, nb, sp, ptr_to_ord[sp],
                                                 map_ops.live_map.count(msp) ? map_ops.live_map[msp].bytes : 0u});
                        }
                    }
                    for (size_t oi = 0u; oi < map_ops.dev_alloc_order.size(); ++oi) {
                        ptr_to_ord[map_ops.dev_alloc_order[oi]] = oi;
                    }
                    std::unordered_set<const void *> pre250_dev_ptrs;
                    std::unordered_map<const void *, size_t> pre250_bytes;
                    for (const auto &kv : map_ops.live_map) {
                        if (kv.second.kind == q4_mem::device) {
                            pre250_dev_ptrs.insert(kv.first);
                            pre250_bytes[kv.first] = kv.second.bytes;
                        }
                    }
                    map_ops.copy_src_log.clear();
                    (void) gm_map.forward(p20, 20u);  // Phase 2: Trunk-only grow!
                    for (size_t idx = 0u; idx < map_ops.copy_src_log.size(); ++idx) {
                        const void *sp = map_ops.copy_src_log[idx].first;
                        const size_t nb = map_ops.copy_src_log[idx].second;
                        if (pre250_dev_ptrs.count(sp) != 0u && ptr_to_ord.count(sp) != 0u &&
                            (nb == kTrunkKvPreserveBytes || nb == kTrunkIvgPreserveBytes ||
                             nb == kTrunkPoolPreserveBytes)) {
                            trunk_sites.push_back({static_cast<int>(idx) + 1, nb, sp, ptr_to_ord[sp], pre250_bytes[sp]});
                        }
                    }
                }
                // Verify separate identities: 1 MTP site (38240B) + 4 distinct Trunk sites
                // ({40000, 32000, 8000, 40000}), all with distinct source pointers AND distinct alloc ordinals!
                std::unordered_set<const void *> distinct_trunk_ptrs;
                std::unordered_set<size_t> distinct_trunk_ords;
                bool trunk_disjoint_from_mtp = true;
                int trunk_kv_cnt = 0, trunk_ivg_cnt = 0, trunk_pool_cnt = 0;
                for (const auto &ts : trunk_sites) {
                    distinct_trunk_ptrs.insert(ts.src_ptr);
                    distinct_trunk_ords.insert(ts.src_alloc_ordinal);
                    if (ts.expected_bytes == kTrunkKvPreserveBytes) ++trunk_kv_cnt;
                    if (ts.expected_bytes == kTrunkIvgPreserveBytes) ++trunk_ivg_cnt;
                    if (ts.expected_bytes == kTrunkPoolPreserveBytes) ++trunk_pool_cnt;
                    for (const auto &ms : mtp_sites) {
                        if (ts.src_ptr == ms.src_ptr || ts.src_alloc_ordinal == ms.src_alloc_ordinal) {
                            trunk_disjoint_from_mtp = false;
                        }
                    }
                }
                const uint64_t glob_mtp_bef = maya::e2e::gpu_model::global_live_allocs();
                bool mtp_copy_fail_clean = true;
                int  mtp_fails_verified  = 0;
                int  trunk_fails_verified = 0;
                auto run_preserve_injection = [&](const PreserveSite &site, bool is_mtp_phase,
                                                  uint64_t expected_prior_grew_bytes) {
                    FaultyGpuDevOps probe_ops;
                    probe_ops.integrated_dev             = true;
                    probe_ops.retain_freed_for_uaf_check = true;
                    {
                        auto gm_p = fx_hy4.make_gpu_model(probe_ops, /*repeatable=*/true);
                        gm_p.attach_mtp(hy4_mtp_path);
                        (void) gm_p.forward(p240.data(), static_cast<uint32_t>(p240.size()));
                        if (!is_mtp_phase) {
                            (void) gm_p.forward(p10, 10u);
                        }
                        // Finding 21(b): Bind expected_src_ptr to the EXACT intended store allocation
                        // ordinal in this injected instance (preventing any swap of equal-width L0/L1 KV)!
                        const void *expected_src_ptr =
                            (site.src_alloc_ordinal < probe_ops.dev_alloc_order.size())
                                ? probe_ops.dev_alloc_order[site.src_alloc_ordinal]
                                : nullptr;
                        const bool expected_src_live =
                            (expected_src_ptr != nullptr &&
                             probe_ops.live_map.count(const_cast<void *>(expected_src_ptr)) != 0u &&
                             (site.src_alloc_bytes == 0u ||
                              probe_ops.live_map[const_cast<void *>(expected_src_ptr)].bytes == site.src_alloc_bytes));
                        const int live_bef        = probe_ops.live_allocs;
                        const uint64_t st_bef     = gm_p.stats().live_device_allocs;
                        const uint64_t bytes_bef  = gm_p.stats().device_bytes_allocated;
                        const int target_call_num = probe_ops.copy_calls + site.copy_ordinal_delta;
                        bool exact_width_and_src_ok = false;
                        probe_ops.on_copy_hook = [&](void *, const void *src, size_t n) {
                            if (probe_ops.copy_calls == target_call_num) {
                                exact_width_and_src_ok =
                                    (expected_src_live && src == expected_src_ptr && n == site.expected_bytes);
                            }
                        };
                        probe_ops.fail_copy_after = target_call_num;
                        bool threw = false;
                        try {
                            if (is_mtp_phase) (void) gm_p.forward(p10, 10u);
                            else (void) gm_p.forward(p20, 20u);
                        } catch (const std::exception &) {
                            threw = true;
                        }
                        probe_ops.fail_copy_after = -1;
                        probe_ops.on_copy_hook    = nullptr;
                        if (!threw || !exact_width_and_src_ok ||
                            probe_ops.live_allocs != live_bef ||
                            gm_p.stats().live_device_allocs != st_bef ||
                            gm_p.stats().device_bytes_allocated != bytes_bef + expected_prior_grew_bytes ||
                            gm_p.stats().unresolved_release_allocs != 0u) {
                            mtp_copy_fail_clean = false;
                        } else {
                            if (is_mtp_phase) ++mtp_fails_verified;
                            else ++trunk_fails_verified;
                        }
                        gm_p.reset();
                    }
                    if (probe_ops.live_allocs != 0 || probe_ops.uaf_hits != 0 || probe_ops.double_free_hits != 0) {
                        mtp_copy_fail_clean = false;
                    }
                };
                for (const auto &ms : mtp_sites) run_preserve_injection(ms, /*is_mtp_phase=*/true, 0u);
                // With transactional per-layer grow_kv_group (W5_N5), layer 0 stages {kv, ivg, pool}
                // atomically before committing any of them, and only commits all 3 (+81920B) prior to layer 1:
                //   site 0 (L0 kv 256->512):   +0 prior
                //   site 1 (L0 ivg 256->512):  +0 prior (staged L0 kv rolled back atomically)
                //   site 2 (L0 pool 128->256): +0 prior (staged L0 kv + ivg rolled back atomically)
                //   site 3 (L1 kv 256->512):   +40960 + 32768 + 8192 = +81920B from committed L0 group
                constexpr uint64_t kTrunkPriorDeltas[4] = {0u, 0u, 0u, 81920u};
                for (size_t ti = 0u; ti < trunk_sites.size(); ++ti) {
                    const uint64_t prior_delta = (ti < 4u) ? kTrunkPriorDeltas[ti] : 0u;
                    run_preserve_injection(trunk_sites[ti], /*is_mtp_phase=*/false, prior_delta);
                }
                require(mtp_sites.size() == 1u && trunk_sites.size() == 4u &&
                            distinct_trunk_ptrs.size() == 4u && distinct_trunk_ords.size() == 4u &&
                            trunk_disjoint_from_mtp &&
                            trunk_kv_cnt == 2 && trunk_ivg_cnt == 1 && trunk_pool_cnt == 1 &&
                            mtp_fails_verified == 1 && trunk_fails_verified == 4 &&
                            mtp_copy_fail_clean &&
                            maya::e2e::gpu_model::global_live_allocs() == glob_mtp_bef,
                        "F39/F21(b) Hy4 binds each injected copy source to the exact store ordinal (MTP 38240B vs 4 Trunk 40000/32000/8000/40000B) with exact byte baseline and 0 live after dtor");
            }

            // (c4) Finding 19 (P1) & 21 (P2):
            //      (i) Delayed-copy pinned device-position 4-cell ring wrap + direct device KV row
            //          readback used by emission and its recorded position!
            //      (ii) Dual event_record + fallback sync failure with delayed transfer retains an
            //          explicit unfenced cell state across slots, refusing direct staging and emission
            //          until a successful drain (reset() sync) drains the original uncorrupted value!
            {
                FaultyGpuDevOps pin_ops;
                maya::exec::MultiGpuAllReduce pin_comm(pin_ops, {0, 1}, 0, /*repeatable=*/false, 4096u);
                auto hy_pin = fx_hy4.make_gpu_model(pin_ops, /*repeatable=*/false);
                hy_pin.configure_tp(tcfg);
                pin_ops.delayed_pos_copy = true;
                for (uint32_t p = 10u; p <= 14u; ++p) {
                    hy_pin.hy4_tp_stage_pos(p);
                }
                hy_pin.reset();  // flushes remaining in-flight copies via sync()
                const std::vector<int32_t> exp_vals = {10, 11, 12, 13, 14};

                // Direct emission KV row readback & recorded position check with delayed transfer:
                const uint32_t t_em[1] = {3u};
                hy_pin.hy4_tp_begin_step(t_em, 1u, nullptr, 1u);
                pin_ops.hy4_kv_writes.clear();
                hy_pin.hy4_tp_stage_pos(2u);
                try {
                    hy_pin.hy4_tp_emit_trunk_device_sync(1u, /*pos0=*/2u, /*rank=*/0u, pin_comm, /*use_d_pos=*/true);
                } catch (const std::exception &) {
                    // AllReduce throws on mock after layer 0 q4_hy4_kv_store emitted row 2!
                }
                const bool em_row_ok =
                    !pin_ops.hy4_kv_writes.empty() &&
                    pin_ops.hy4_kv_writes[0].first == 2 &&
                    pin_ops.hy4_kv_writes[0].second == 1002.0f &&
                    pin_ops.last_hy4_kv_state != nullptr &&
                    pin_ops.last_hy4_kv_stride > 0 &&
                    pin_ops.last_hy4_kv_state[2u * static_cast<size_t>(pin_ops.last_hy4_kv_stride)] == 1002.0f;
                hy_pin.reset();
                require(pin_ops.delayed_pos_fenced_waits >= 1 &&
                            pin_ops.delayed_pos_written_vals.size() >= 6u &&
                            std::equal(exp_vals.begin(), exp_vals.end(), pin_ops.delayed_pos_written_vals.begin()) &&
                            em_row_ok,
                        "F19/F21 delayed-copy pinned pos wrap fences reuse and direct emission writes/reads back exact device KV row and recorded position");

                // Dual event_record + fallback sync failure with delayed transfer:
                pin_ops.delayed_pos_written_vals.clear();
                pin_ops.fail_event_record_at = pin_ops.total_event_records;
                pin_ops.fail_sync_at         = pin_ops.total_syncs;
                bool dual_fail_threw = false;
                try {
                    hy_pin.hy4_tp_stage_pos(7u);
                } catch (const std::exception &) {
                    dual_fail_threw = true;
                }
                // 5 direct staging attempts (wrapping ring!) MUST ALL refuse without overwriting cell!
                int unfenced_stage_refusals = 0;
                for (uint32_t k = 20u; k < 25u; ++k) {
                    try {
                        hy_pin.hy4_tp_stage_pos(k);
                    } catch (const std::exception &e) {
                        if (std::string(e.what()).find("unfenced") != std::string::npos) {
                            ++unfenced_stage_refusals;
                        }
                    }
                }
                // Direct emission (use_d_pos=true AND use_d_pos=false) and replay MUST refuse while unfenced!
                bool em_dpos_ref = false, em_nodpos_ref = false, rep_ref = false;
                try {
                    hy_pin.hy4_tp_emit_trunk_device_sync(1u, 7u, 0u, pin_comm, /*use_d_pos=*/true);
                } catch (const std::exception &e) {
                    em_dpos_ref = (std::string(e.what()).find("unfenced") != std::string::npos);
                }
                try {
                    hy_pin.hy4_tp_emit_trunk_device_sync(1u, 7u, 0u, pin_comm, /*use_d_pos=*/false);
                } catch (const std::exception &e) {
                    em_nodpos_ref = (std::string(e.what()).find("unfenced") != std::string::npos);
                }
                try {
                    hy_pin.hy4_tp_replay_trunk_graph(1u, false, 7u);
                } catch (const std::exception &e) {
                    rep_ref = (std::string(e.what()).find("unfenced") != std::string::npos);
                }
                // A failed reset() sync MUST keep the cell unfenced and still refuse staging!
                pin_ops.fail_sync_at = pin_ops.total_syncs;
                bool failed_reset_threw = false, still_unfenced_ref = false;
                try { hy_pin.reset(); } catch (const std::exception &) { failed_reset_threw = true; }
                try {
                    hy_pin.hy4_tp_stage_pos(30u);
                } catch (const std::exception &e) {
                    still_unfenced_ref = (std::string(e.what()).find("unfenced") != std::string::npos);
                }
                // Clean reset() drains the original delayed copy (value 7, NOT overwritten by 20..30!),
                // clears unfenced latch, and restores staging + emission with verified device KV row readback!
                hy_pin.reset();
                const bool drained_orig_7 =
                    (pin_ops.delayed_pos_written_vals.size() == 1u && pin_ops.delayed_pos_written_vals[0] == 7);
                hy_pin.hy4_tp_begin_step(t_em, 1u, nullptr, 1u);
                pin_ops.hy4_kv_writes.clear();
                hy_pin.hy4_tp_stage_pos(3u);
                try {
                    hy_pin.hy4_tp_emit_trunk_device_sync(1u, /*pos0=*/3u, /*rank=*/0u, pin_comm, /*use_d_pos=*/true);
                } catch (const std::exception &) {
                }
                const bool post_drain_em_ok =
                    !pin_ops.hy4_kv_writes.empty() &&
                    pin_ops.hy4_kv_writes[0].first == 3 &&
                    pin_ops.hy4_kv_writes[0].second == 1003.0f &&
                    pin_ops.last_hy4_kv_state[3u * static_cast<size_t>(pin_ops.last_hy4_kv_stride)] == 1003.0f;
                hy_pin.reset();
                require(dual_fail_threw && pin_ops.event_record_throw_count == 1 &&
                            unfenced_stage_refusals == 5 &&
                            em_dpos_ref && em_nodpos_ref && rep_ref &&
                            failed_reset_threw && still_unfenced_ref &&
                            drained_orig_7 && post_drain_em_ok,
                        "F19 P1 dual event_record+sync failure retains unfenced cell refusing staging/emission until clean reset() drains original value 7 and restores emission row readback");

                // Finding 19 (P1 Round 11): Inject a throw AFTER delayed source registration
                // (simulating SYCL enqueue-then-async-error) + failed fallback drain!
                // Verify 5 subsequent staging calls, emission, replay, and failed reset ALL refuse
                // without overwriting cell, and clean reset() drains UNCORRUPTED original value 17!
                // Also verify single-fail case (fallback sync succeeds) drains 19 cleanly!
                pin_ops.delayed_pos_written_vals.clear();
                pin_ops.throw_after_delayed_pos_reg = true;
                pin_ops.fail_sync_at                = pin_ops.total_syncs;
                bool post_reg_dual_threw = false;
                try {
                    hy_pin.hy4_tp_stage_pos(17u);
                } catch (const std::exception &e) {
                    post_reg_dual_threw = (std::string(e.what()).find("post-enqueue") != std::string::npos);
                }
                int post_reg_refusals = 0;
                for (uint32_t k = 40u; k < 45u; ++k) {
                    try { hy_pin.hy4_tp_stage_pos(k); }
                    catch (const std::exception &e) {
                        if (std::string(e.what()).find("unfenced") != std::string::npos) ++post_reg_refusals;
                    }
                }
                bool pr_em_ref = false, pr_rep_ref = false, pr_rst_fail = false, pr_still_ref = false;
                try { hy_pin.hy4_tp_emit_trunk_device_sync(1u, 17u, 0u, pin_comm, true); }
                catch (const std::exception &e) { pr_em_ref = (std::string(e.what()).find("unfenced") != std::string::npos); }
                try { hy_pin.hy4_tp_replay_trunk_graph(1u, false, 17u); }
                catch (const std::exception &e) { pr_rep_ref = (std::string(e.what()).find("unfenced") != std::string::npos); }
                pin_ops.fail_sync_at = pin_ops.total_syncs;
                try { hy_pin.reset(); } catch (const std::exception &) { pr_rst_fail = true; }
                try { hy_pin.hy4_tp_stage_pos(49u); }
                catch (const std::exception &e) { pr_still_ref = (std::string(e.what()).find("unfenced") != std::string::npos); }
                hy_pin.reset();
                const bool drained_orig_17 =
                    (pin_ops.delayed_pos_written_vals.size() == 1u && pin_ops.delayed_pos_written_vals[0] == 17);
                // Single-failure case: throw after delayed source registration, fallback sync SUCCEEDS -> drains 19!
                pin_ops.delayed_pos_written_vals.clear();
                pin_ops.throw_after_delayed_pos_reg = true;
                bool post_reg_single_threw = false;
                try { hy_pin.hy4_tp_stage_pos(19u); }
                catch (const std::exception &e) {
                    post_reg_single_threw = (std::string(e.what()).find("post-enqueue") != std::string::npos);
                }
                const bool drained_orig_19 =
                    (pin_ops.delayed_pos_written_vals.size() == 1u && pin_ops.delayed_pos_written_vals[0] == 19);
                hy_pin.hy4_tp_stage_pos(4u);  // immediate next staging succeeds without needing reset!
                hy_pin.reset();
                const bool recovered_after_19 =
                    (pin_ops.delayed_pos_written_vals.size() == 2u && pin_ops.delayed_pos_written_vals[1] == 4);
                require(post_reg_dual_threw && post_reg_refusals == 5 &&
                            pr_em_ref && pr_rep_ref && pr_rst_fail && pr_still_ref &&
                            drained_orig_17 && post_reg_single_threw &&
                            drained_orig_19 && recovered_after_19,
                        "F19 P1 hy4_tp_stage_pos protects pinned cell BEFORE copy submission across post-enqueue throw + failed drain (draining uncorrupted 17) and single-fail drain (19)");
            }

            // (c5) Finding 52 (P1) + Finding 19 (P1) + Finding 21(d) (P2):
            //      Observe stage 0, stage 1, final event_record, fallback drain, explicit unfenced
            //      refusal, and pinned source reuse SEPARATELY on async Engram staging, AND test
            //      synchronous stage_hy4_engram scale gather failure AFTER row transfer starts
            //      (both mapped-table repeatable=false and stager repeatable=true routes)!
            {
                ScopedTempDir eg_tmp("maya_p5b_hy4_2eg_f52");
                const std::string hy4_2eg_path = eg_tmp.file("mini_hy4_2eg_f52.gguf");
                const std::string hy4_2eg_sc   = eg_tmp.file("mini_hy4_2eg_f52-engram-scales.bf16");
                write_mini_hy4_2eg_failing_second_gguf(hy4_2eg_path);
                auto write_512b_scales = [&]() {
                    std::vector<uint16_t> ones(256u, 0x3F80u);
                    std::ofstream ofs(hy4_2eg_sc, std::ios::binary | std::ios::trunc);
                    ofs.write(reinterpret_cast<const char *>(ones.data()),
                              static_cast<std::streamsize>(ones.size() * sizeof(uint16_t)));
                    return ofs.good();
                };
                require(write_512b_scales(), "F52 wrote initial 512B engram-scales.bf16 sidecar");
                MiniModelFixture fx_2eg(hy4_2eg_path);
                FaultyGpuDevOps eg_ops;
                // Exact 2-token per-module widths for fx_2eg (EG_COLS=4, EG_DIM=16, count=2):
                //   rows = 2 * 4 * 16 = 128B, scales = 2 * 4 * 4 = 32B, valid = 2 * 4 = 8B.
                constexpr size_t kEgModRowsB   = 2u * 4u * 16u;
                constexpr size_t kEgModScalesB = 2u * 4u * sizeof(float);
                constexpr size_t kEgModValidB  = 2u * sizeof(float);
                bool async_stage_obs_ok = false;
                bool event_edge_fallback_synced = false;
                bool event_dual_unfenced_exact  = false;
                bool event_dual_src_reused      = false;
                bool all_trunc_iters_ok         = true;
                {
                    auto gm_2eg = fx_2eg.make_gpu_model(eg_ops, /*repeatable=*/true);
                    const uint32_t t2[2] = {3u, 5u};
                    // Warm preload with 1 token so hy4_eg_scale_reader_ opens the 512B sidecar, save
                    // a valid pos=1 state image (used to unpoison slot while testing h_hy4_eg_unfenced_), then reset!
                    (void) gm_2eg.forward(&t2[0], 1u);
                    std::vector<uint8_t> eg_clean_sv1;
                    gm_2eg.save_state(eg_clean_sv1);
                    gm_2eg.reset();

                    // (i) Finding 21(d): Observe stage 0 vs stage 1 copies directly by exact dst/src/width
                    //     and trigger fail_next_event_record IMMEDIATELY on stage 1's valid copy (NOT guessed ordinal!):
                    void *st0_rows_dst = nullptr, *st0_sc_dst = nullptr, *st0_val_dst = nullptr;
                    const void *st0_val_src = nullptr, *st1_val_src = nullptr;
                    const void *st0_sc_src  = nullptr, *st1_sc_src  = nullptr;
                    int st0_seen = 0, st1_seen = 0;
                    auto arm_stage_observer = [&](bool fail_ev_on_st1, bool fail_sync_also) {
                        st0_rows_dst = st0_sc_dst = st0_val_dst = nullptr;
                        st0_val_src  = st1_val_src = nullptr;
                        st0_sc_src   = st1_sc_src  = nullptr;
                        st0_seen     = 0;
                        st1_seen     = 0;
                        eg_ops.on_copy_hook = [&, fail_ev_on_st1, fail_sync_also](void *dst, const void *src, size_t n) {
                            if (n == kEgModRowsB) {
                                if (st0_rows_dst == nullptr) { st0_rows_dst = dst; ++st0_seen; }
                                else if (static_cast<uint8_t *>(dst) == static_cast<uint8_t *>(st0_rows_dst) + kEgModRowsB) { ++st1_seen; }
                            } else if (n == kEgModScalesB) {
                                if (st0_sc_dst == nullptr) { st0_sc_dst = dst; st0_sc_src = src; ++st0_seen; }
                                else if (static_cast<uint8_t *>(dst) == static_cast<uint8_t *>(st0_sc_dst) + kEgModScalesB) {
                                    st1_sc_src = src;
                                    ++st1_seen;
                                }
                            } else if (n == kEgModValidB) {
                                if (st0_val_dst == nullptr) {
                                    st0_val_dst = dst;
                                    st0_val_src = src;
                                    ++st0_seen;
                                } else if (static_cast<uint8_t *>(dst) == static_cast<uint8_t *>(st0_val_dst) + kEgModValidB) {
                                    st1_val_src = src;
                                    ++st1_seen;
                                    if (fail_ev_on_st1) eg_ops.fail_next_event_record = true;
                                    if (fail_sync_also) eg_ops.fail_next_sync = true;
                                }
                            }
                        };
                    };
                    // Clean observation baseline: both stages 0 and 1 emit rows+scales+valid (3 each)!
                    arm_stage_observer(false, false);
                    (void) gm_2eg.forward(t2, 2u);
                    eg_ops.on_copy_hook = nullptr;
                    const void *clean_st0_val_src = st0_val_src;
                    const void *clean_st1_val_src = st1_val_src;
                    const void *clean_st0_sc_src  = st0_sc_src;
                    async_stage_obs_ok = (st0_seen == 3 && st1_seen == 3 &&
                                          clean_st0_val_src != nullptr && clean_st0_sc_src != nullptr &&
                                          static_cast<const uint8_t *>(clean_st1_val_src) ==
                                              static_cast<const uint8_t *>(clean_st0_val_src) + kEgModValidB);
                    gm_2eg.reset();

                    // Single failure on exact final record_pinned_ev(h_hy4_eg_ev_) right after stage 1 valid copy:
                    arm_stage_observer(/*fail_ev_on_st1=*/true, /*fail_sync_also=*/false);
                    const int comp_bef_ev   = eg_ops.compute_syncs;
                    const int copy_bef_ev   = eg_ops.copy_syncs;
                    const int ev_throws_bef = eg_ops.event_record_throw_count;
                    bool ev_threw = false;
                    try { (void) gm_2eg.forward(t2, 2u); } catch (const std::exception &) { ev_threw = true; }
                    eg_ops.on_copy_hook = nullptr;
                    event_edge_fallback_synced =
                        (st0_seen == 3 && st1_seen == 3 && ev_threw &&
                         eg_ops.event_record_throw_count == ev_throws_bef + 1 &&
                         eg_ops.compute_syncs == comp_bef_ev + 1 &&
                         eg_ops.copy_syncs == copy_bef_ev + 1);
                    gm_2eg.reset();

                    // Dual failure (exact final event_record throws + fallback sync throws):
                    // Load clean_sv1 (unpoisons slot WITHOUT draining h_hy4_eg_unfenced_) so we prove
                    // the next forward SPECIFICALLY hits the h_hy4_eg_unfenced_ latch with 0 source copies,
                    // then clean reset() drains and subsequent forward reuses the EXACT same pinned source!
                    arm_stage_observer(/*fail_ev_on_st1=*/true, /*fail_sync_also=*/true);
                    const int sync_throws_bef = eg_ops.sync_throw_count;
                    bool dual_ev_threw = false;
                    try { (void) gm_2eg.forward(t2, 2u); } catch (const std::exception &) { dual_ev_threw = true; }
                    eg_ops.on_copy_hook = nullptr;
                    const bool dual_both_threw = (st0_seen == 3 && st1_seen == 3 && dual_ev_threw &&
                                                  eg_ops.sync_throw_count == sync_throws_bef + 1);
                    gm_2eg.load_state(eg_clean_sv1.data(), eg_clean_sv1.size());
                    const int copies_bef_ref = eg_ops.copy_calls;
                    bool unfenced_msg_ok = false;
                    try { (void) gm_2eg.forward(t2, 2u); }
                    catch (const std::exception &e) {
                        unfenced_msg_ok = (std::string(e.what()).find("unfenced") != std::string::npos);
                    }
                    const bool zero_copies_while_unfenced = (eg_ops.copy_calls == copies_bef_ref);
                    event_dual_unfenced_exact = (dual_both_threw && unfenced_msg_ok && zero_copies_while_unfenced);
                    gm_2eg.reset();
                    arm_stage_observer(false, false);
                    const std::vector<float> reused_lg = gm_2eg.forward(t2, 2u);
                    eg_ops.on_copy_hook = nullptr;
                    event_dual_src_reused = (!reused_lg.empty() && st0_seen == 3 && st1_seen == 3 &&
                                             st0_val_src == clean_st0_val_src && st1_val_src == clean_st1_val_src);
                    gm_2eg.reset();

                    // (ii) Truncate sidecar to 256 bytes so stage 0 [0..127] submits all 3 transfers,
                    //      stage 1 [128..255] fails before submission, and EACH iteration drains BOTH
                    //      compute and copy queues (compute_syncs == +1, copy_syncs == +1)!
                    std::filesystem::resize_file(hy4_2eg_sc, 256u);
                    for (int iter = 0; iter < 4; ++iter) {
                        eg_ops.delay_hy4_first_calls = 4;
                        eg_ops.delay_hy4_us          = 1000;
                        arm_stage_observer(false, false);
                        const int comp_bef = eg_ops.compute_syncs;
                        const int copy_bef = eg_ops.copy_syncs;
                        std::string err_msg;
                        try { (void) gm_2eg.forward(t2, 2u); }
                        catch (const std::exception &e) { err_msg = e.what(); }
                        eg_ops.on_copy_hook = nullptr;
                        const int iter_comp_delta = eg_ops.compute_syncs - comp_bef;
                        const int iter_copy_delta = eg_ops.copy_syncs - copy_bef;
                        bool fwd_ref = false;
                        try { (void) gm_2eg.forward(t2, 1u); } catch (const std::exception &) { fwd_ref = true; }
                        gm_2eg.reset();
                        if (err_msg.find("short read") == std::string::npos || !fwd_ref ||
                            st0_seen != 3 || st1_seen != 0 ||
                            iter_comp_delta != 1 || iter_copy_delta != 1 ||
                            st0_val_src != clean_st0_val_src || st0_sc_src != clean_st0_sc_src) {
                            all_trunc_iters_ok = false;
                        }
                    }
                }
                require(async_stage_obs_ok && event_edge_fallback_synced &&
                            event_dual_unfenced_exact && event_dual_src_reused &&
                            all_trunc_iters_ok &&
                            eg_ops.live_allocs == 0 && eg_ops.double_free_hits == 0,
                        "F52/F19/F21(d) 2-module Hy4 async Engram observes stage0/stage1/final-event/per-iter-drain/unfenced-refusal/source-reuse separately with 0 leaks");

                // (iii) Finding 19 (P1 Round 11): Synchronous stage_hy4_engram scale gather failure
                //       AFTER the row transfer starts, across BOTH mapped-table (repeatable=false)
                //       AND stager (repeatable=true) routes, for BOTH drain-succeeds and drain-fails!
                for (bool use_repeatable : {false, true}) {
                    require(write_512b_scales(), "F19 restored 512B engram-scales.bf16 for sync stage_hy4_engram test");
                    FaultyGpuDevOps seg_ops;
                    bool sync_row_started_drain_ok = false;
                    bool sync_dual_unfenced_ok     = false;
                    bool sync_recovered_ok         = false;
                    {
                        auto gm_seg = fx_2eg.make_gpu_model(seg_ops, /*repeatable=*/use_repeatable);
                        const uint32_t t1 = 3u;
                        (void) gm_seg.forward(&t1, 1u);
                        std::vector<uint8_t> sv1;
                        gm_seg.save_state(sv1);
                        gm_seg.reset();
                        // Exact synchronous 1-token row transfer width for 2 contiguous modules:
                        // 2 modules * 1 token * 4 cols * 16B = 128B!
                        constexpr size_t kSyncTotRowsB = 2u * 1u * 4u * 16u;
                        // Truncate sidecar to 256B so stage_hy4_engram submits row transfer (128B) FIRST,
                        // and THEN hy4_eg_scale_reader_->gather throws "short read"!
                        std::filesystem::resize_file(hy4_2eg_sc, 256u);

                        // Subcase A: Drain succeeds (row transfer started, gather threw, fallback sync ran!):
                        bool row_xfer_seen = false;
                        seg_ops.on_copy_hook = [&](void *, const void *, size_t n) {
                            if (n == kSyncTotRowsB) row_xfer_seen = true;
                        };
                        const int comp_bef_a = seg_ops.compute_syncs;
                        const int copy_bef_a = seg_ops.copy_syncs;
                        std::string err_a;
                        try { (void) gm_seg.forward(&t1, 1u); }
                        catch (const std::exception &e) { err_a = e.what(); }
                        seg_ops.on_copy_hook = nullptr;
                        sync_row_started_drain_ok =
                            (row_xfer_seen && err_a.find("short read") != std::string::npos &&
                             seg_ops.compute_syncs == comp_bef_a + 1 &&
                             seg_ops.copy_syncs == copy_bef_a + 1);

                        // Subcase B: Copy-queue drain fails (even if compute sync succeeds!) ->
                        // latches h_hy4_eg_unfenced_ + poisons slot!
                        row_xfer_seen = false;
                        seg_ops.on_copy_hook = [&](void *, const void *, size_t n) {
                            if (n == kSyncTotRowsB) {
                                row_xfer_seen                = true;
                                seg_ops.fail_next_copy_sync  = true;
                            }
                        };
                        const int sync_throws_b = seg_ops.sync_throw_count;
                        std::string err_b;
                        try { (void) gm_seg.forward(&t1, 1u); }
                        catch (const std::exception &e) { err_b = e.what(); }
                        seg_ops.on_copy_hook = nullptr;
                        // Restore intact 512B sidecar and unpoison slot via load_state -> next forward
                        // MUST STILL refuse specifically on h_hy4_eg_unfenced_ with 0 copies!
                        (void) write_512b_scales();
                        gm_seg.load_state(sv1.data(), sv1.size());
                        const int copies_bef_ref = seg_ops.copy_calls;
                        bool unfenced_ref_ok = false;
                        try { (void) gm_seg.forward(&t1, 1u); }
                        catch (const std::exception &e) {
                            unfenced_ref_ok = (std::string(e.what()).find("unfenced") != std::string::npos);
                        }
                        sync_dual_unfenced_ok =
                            (row_xfer_seen && err_b.find("short read") != std::string::npos &&
                             seg_ops.sync_throw_count == sync_throws_b + 1 &&
                             unfenced_ref_ok && seg_ops.copy_calls == copies_bef_ref);
                        // Clean reset() drains both compute and copy queues and restores synchronous staging cleanly!
                        gm_seg.reset();
                        sync_recovered_ok = !gm_seg.forward(&t1, 1u).empty();
                    }
                    require(sync_row_started_drain_ok && sync_dual_unfenced_ok && sync_recovered_ok &&
                                seg_ops.live_allocs == 0 && seg_ops.double_free_hits == 0,
                            "F19 P1 sync stage_hy4_engram scale gather failure drains BOTH compute and copy queues or latches unfenced until clean reset()");
                }

                // (iv) Finding 19 (P1 Round 12): Independent compute vs copy queue raw Engram DMA
                //      recovery for BOTH Hy4 (stage_hy4_engram repeatable=true) AND DS4 (stage_ds4_engram),
                //      covering BOTH post-enqueue copy throw AND copy-queue event_record throw, forcing
                //      2-slot ring wrap and reset (including failed copy-sync reset) with 0 corruption!
                auto run_copy_queue_raw_recovery = [&](const MiniModelFixture &fx, const char *label) {
                    const uint32_t toks[4] = {3u, 5u, 7u, 9u};
                    for (int mode = 0; mode < 2; ++mode) {
                        // mode 0: throw_after_copy_queue_enqueue; mode 1: fail_next_copy_event_record
                        FaultyGpuDevOps cq_ops;
                        cq_ops.delayed_copy_queue_raw = true;
                        bool single_ok = false, dual_ok = false;
                        {
                            auto gm_cq = fx.make_gpu_model(cq_ops, /*repeatable=*/true);
                            (void) gm_cq.forward(&toks[0], 1u);
                            std::vector<uint8_t> sv1;
                            gm_cq.save_state(sv1);
                            gm_cq.reset();

                            // Single fault (copy queue sync succeeds in fence guard -> drains uncorrupted raw DMA,
                            // 3 subsequent calls wrap the 2-slot stager cleanly with 0 corruption):
                            const int copy_syncs_bef = cq_ops.copy_syncs;
                            const int drained_bef    = cq_ops.copy_queue_drained_count;
                            if (mode == 0) cq_ops.throw_after_copy_queue_enqueue = true;
                            else cq_ops.fail_next_copy_event_record = true;
                            bool single_threw = false;
                            try { (void) gm_cq.forward(&toks[1], 1u); }
                            catch (const std::exception &) { single_threw = true; }
                            const bool single_drained =
                                (cq_ops.copy_syncs == copy_syncs_bef + 1 &&
                                 cq_ops.copy_queue_drained_count > drained_bef &&
                                 cq_ops.pending_copy_q_raw.empty() &&
                                 cq_ops.copy_queue_corruption_hits == 0);
                            gm_cq.reset();
                            for (int w = 0; w < 3; ++w) {
                                (void) gm_cq.forward(&toks[w % 4], 1u);
                            }
                            gm_cq.reset();
                            single_ok = (single_threw && single_drained && cq_ops.copy_queue_corruption_hits == 0);

                            // Dual fault (copy sync ALSO fails even while compute sync succeeds!):
                            // MUST keep h_*_eg_unfenced_ latched across load_state(sv1) and failed copy-sync
                            // reset(), refusing 3 wrap attempts without overwriting pinned host memory, then
                            // clean reset() drains uncorrupted raw DMA and restores 3 wrapping forwards!
                            if (mode == 0) cq_ops.throw_after_copy_queue_enqueue = true;
                            else cq_ops.fail_next_copy_event_record = true;
                            cq_ops.fail_next_copy_sync = true;
                            bool dual_threw = false;
                            try { (void) gm_cq.forward(&toks[2], 1u); }
                            catch (const std::exception &) { dual_threw = true; }
                            const bool still_pending_after_dual = !cq_ops.pending_copy_q_raw.empty();
                            gm_cq.load_state(sv1.data(), sv1.size());
                            int wrap_refusals = 0;
                            for (int w = 0; w < 3; ++w) {
                                try { (void) gm_cq.forward(&toks[w % 4], 1u); }
                                catch (const std::exception &e) {
                                    if (std::string(e.what()).find("unfenced") != std::string::npos) ++wrap_refusals;
                                }
                            }
                            // Reset with copy sync still failing MUST throw and keep latch!
                            cq_ops.fail_next_copy_sync = true;
                            bool bad_reset_threw = false, post_bad_reset_ref = false;
                            try { gm_cq.reset(); } catch (const std::exception &) { bad_reset_threw = true; }
                            try { (void) gm_cq.forward(&toks[0], 1u); }
                            catch (const std::exception &e) {
                                post_bad_reset_ref = (std::string(e.what()).find("unfenced") != std::string::npos ||
                                                      std::string(e.what()).find("quarantined") != std::string::npos);
                            }
                            // Clean reset() drains copy queue with 0 corruption and restores 3 wrapping forwards!
                            const int drained_pre_clean = cq_ops.copy_queue_drained_count;
                            gm_cq.reset();
                            const bool clean_drained =
                                (cq_ops.copy_queue_drained_count > drained_pre_clean &&
                                 cq_ops.pending_copy_q_raw.empty() &&
                                 cq_ops.copy_queue_corruption_hits == 0);
                            for (int w = 0; w < 3; ++w) {
                                (void) gm_cq.forward(&toks[w % 4], 1u);
                            }
                            gm_cq.reset();
                            dual_ok = (dual_threw && still_pending_after_dual && wrap_refusals == 3 &&
                                       bad_reset_threw && post_bad_reset_ref && clean_drained &&
                                       cq_ops.copy_queue_corruption_hits == 0);
                        }
                        require(single_ok && dual_ok && cq_ops.live_allocs == 0 &&
                                    cq_ops.double_free_hits == 0 && cq_ops.copy_queue_corruption_hits == 0,
                                std::string("F19 P1 ") + label +
                                    (mode == 0 ? " copy-queue post-enqueue throw" : " copy-queue event_record throw") +
                                    " drains copy queue cleanly across wrap/reset with 0 corruption");
                    }
                };
                run_copy_queue_raw_recovery(fx_hy4, "Hy4");
                run_copy_queue_raw_recovery(fx_ds4, "DS4");

                // (v) Finding 19 (P1 Round 12): Valid SYCL-style event handle 0 MUST be waited on
                //     (including polling when event_done(0) returns false first) and freed cleanly!
                {
                    FaultyGpuDevOps ev0_ops;
                    ev0_ops.allow_zero_event_handle  = true;
                    ev0_ops.delay_compute_event_zero = true;
                    {
                        auto gm_ev0 = fx_hy4.make_gpu_model(ev0_ops, /*repeatable=*/false);
                        const uint32_t t0 = 3u, t1 = 5u;
                        (void) gm_ev0.forward(&t0, 1u);  // records event handle 0 into h_hy4_eg_ev_ (or h_emb_ev_)
                        (void) gm_ev0.forward(&t1, 1u);  // wait_pinned_ev MUST wait on handle 0 and free it!
                    }
                    require(ev0_ops.issued_zero_event &&
                                ev0_ops.zero_event_polls == 1 &&
                                ev0_ops.event_done_calls[0] >= 2 &&
                                ev0_ops.event_free_calls[0] == 1 &&
                                ev0_ops.live_events.empty() &&
                                ev0_ops.live_allocs == 0,
                            "F19 P1 valid event handle 0 is waited on to completion and freed cleanly (zero leak)");
                }
            }

            // (c5b) Finding 40 (P1): Real gpu_model (Hy4 layer check_cancel at gpu_model.cpp:25476)
            //       AND real cpu_model (cpu_model.cpp:1068) cancellation inside verify_batch_mtp
            //       with g_forbid_new_on_thread armed BEFORE check_cancel() and kept active ALL THE WAY
            //       through model cancel -> forward_all -> run_verify_batch_mtp recovery ->
            //       BatchCancelledException catch!
            {
                // (1) GPU Hy4 real layer check_cancel() under continuous active OOM:
                //     Case A: slot 0 at pos=2 (rolled back via zero-alloc hy4 window_keep), slot 1 at pos=0
                //     (rolled back via zero-alloc reset) -> LITERALLY 0 allocations from layer check_cancel()
                //     all the way through verify_batch_mtp recovery and BatchCancelledException catch!
                //     Case B: slot 0 at pos=2, slot 1 at pos=2 (restore_pre_image hits OOM -> cleanly falls
                //     back to zero-alloc invalidate_slot) -> BatchCancelledException STILL survives intact!
                FaultyGpuDevOps c40_ops;
                auto gm_c40 = fx_hy4.make_gpu_model(c40_ops, /*repeatable=*/true);
                const uint32_t init_t[2] = {3u, 5u};
                gm_c40.select_slot(0u);
                (void) gm_c40.forward(init_t, 2u);
                gm_c40.select_slot(1u);  // initialized at pos=0 for zero-alloc Case A
                gm_c40.select_slot(0u);

                std::atomic<bool> cancel_s1{false};
                int hy4_calls_seen = 0;
                int s0_calls = 0;
                // Measure how many hy4_ext calls slot 0 takes for 2 tokens:
                {
                    FaultyGpuDevOps cnt_ops;
                    auto gm_cnt = fx_hy4.make_gpu_model(cnt_ops, /*repeatable=*/true);
                    (void) gm_cnt.forward(init_t, 2u);
                    cnt_ops.on_hy4_ext_hook = [&](const q4a_hy4 &) { ++s0_calls; };
                    std::vector<float> dlg;
                    gm_cnt.forward_all(init_t, 2u, true, &dlg, nullptr);
                }
                bool oom_armed_in_layer_a = false;
                c40_ops.on_hy4_ext_hook = [&](const q4a_hy4 &) {
                    ++hy4_calls_seen;
                    // Right as slot 1 enters its first op (before layer 0's check_cancel()), flip cancel_s1
                    // AND arm g_forbid_new_on_thread continuously through recovery & catch!
                    if (!oom_armed_in_layer_a && s0_calls > 0 && hy4_calls_seen == s0_calls + 1) {
                        oom_armed_in_layer_a   = true;
                        cancel_s1.store(true, std::memory_order_release);
                        g_forbidden_new_hits   = 0;
                        g_forbid_new_on_thread = true;
                    }
                };
                bool gpu_caught_bce_a = false;
                int  gpu_oom_hits_a   = -1;
                bool gpu_s0_rb_a      = false;
                bool gpu_s1_rb_a      = false;
                try {
                    maya::exec::BatchMtpVerifyItem i0{0u, {7u, 9u}, true, false, true, true, nullptr};
                    maya::exec::BatchMtpVerifyItem i1{1u, {11u, 13u}, true, false, true, true, &cancel_s1};
                    (void) gm_c40.verify_batch_mtp({i0, i1}, /*auto_rewind=*/false);
                } catch (const maya::exec::BatchCancelledException &bce) {
                    gpu_oom_hits_a         = g_forbidden_new_hits;
                    g_forbid_new_on_thread = false;
                    gpu_caught_bce_a       = bce.final_selection_restored();
                    uint32_t p0 = 0u, p1 = 99u;
                    gpu_s0_rb_a = (bce.outcome_for_slot(0u, &p0) == maya::exec::BatchCancelSlotOutcome::RolledBack &&
                                   p0 == 2u);
                    gpu_s1_rb_a = (bce.outcome_for_slot(1u, &p1) == maya::exec::BatchCancelSlotOutcome::RolledBack &&
                                   p1 == 0u);
                } catch (...) {
                    g_forbid_new_on_thread = false;
                }
                c40_ops.on_hy4_ext_hook = nullptr;
                g_forbid_new_on_thread  = false;

                // Case B: advance slot 1 to pos=2 so restore_pre_image hits OOM and falls back cleanly
                // to zero-alloc invalidate_slot while BatchCancelledException & slot 0 rollback survive!
                gm_c40.select_slot(1u);
                (void) gm_c40.forward(init_t, 2u);
                gm_c40.select_slot(0u);
                cancel_s1.store(false, std::memory_order_release);
                hy4_calls_seen = 0;
                bool oom_armed_in_layer_b = false;
                c40_ops.on_hy4_ext_hook = [&](const q4a_hy4 &) {
                    ++hy4_calls_seen;
                    if (!oom_armed_in_layer_b && s0_calls > 0 && hy4_calls_seen == s0_calls + 1) {
                        oom_armed_in_layer_b   = true;
                        cancel_s1.store(true, std::memory_order_release);
                        g_forbidden_new_hits   = 0;
                        g_forbid_new_on_thread = true;
                    }
                };
                bool gpu_caught_bce_b = false;
                bool gpu_s0_rb_b      = false;
                bool gpu_s1_inv_b     = false;
                try {
                    maya::exec::BatchMtpVerifyItem i0{0u, {7u, 9u}, true, false, true, true, nullptr};
                    maya::exec::BatchMtpVerifyItem i1{1u, {11u, 13u}, true, false, true, true, &cancel_s1};
                    (void) gm_c40.verify_batch_mtp({i0, i1}, /*auto_rewind=*/false);
                } catch (const maya::exec::BatchCancelledException &bce) {
                    g_forbid_new_on_thread = false;
                    gpu_caught_bce_b       = bce.final_selection_restored();
                    uint32_t p0 = 0u;
                    gpu_s0_rb_b  = (bce.outcome_for_slot(0u, &p0) == maya::exec::BatchCancelSlotOutcome::RolledBack &&
                                    p0 == 2u);
                    gpu_s1_inv_b = (bce.outcome_for_slot(1u) == maya::exec::BatchCancelSlotOutcome::Invalidated);
                } catch (...) {
                    g_forbid_new_on_thread = false;
                }
                c40_ops.on_hy4_ext_hook = nullptr;
                g_forbid_new_on_thread  = false;
                require(oom_armed_in_layer_a && gpu_caught_bce_a && gpu_oom_hits_a == 0 &&
                            gpu_s0_rb_a && gpu_s1_rb_a &&
                            oom_armed_in_layer_b && gpu_caught_bce_b && gpu_s0_rb_b && gpu_s1_inv_b &&
                            gm_c40.active_slot() == 0u && gm_c40.position() == 2u,
                        "F40 P1 real Hy4 gpu_model layer check_cancel() throws prepared zero-alloc cancellation through verify_batch_mtp recovery under active OOM");

                // (2) CPU real cpu_model check_cancel() (cpu_model.cpp:1068 & forward_all) under active OOM:
                const std::string c40_cpu_gguf = g_tmp.file("mini_f40_cpu.gguf");
                write_mini_recipe_gguf(c40_cpu_gguf);
                MiniModelFixture fx_c40_cpu(c40_cpu_gguf);
                auto cm_c40 = fx_c40_cpu.make_model();
                // Warm both slots & prepared_cancel_exc_, then reset to pos=0 so rollback uses zero-alloc reset()!
                cm_c40.select_slot(0u);
                (void) cm_c40.forward(init_t, 2u);
                cm_c40.reset();
                cm_c40.select_slot(1u);
                (void) cm_c40.forward(init_t, 2u);
                cm_c40.reset();
                cm_c40.select_slot(0u);
                std::atomic<bool> cpu_cancel_s1{false};
                bool cpu_oom_armed = false;
                cm_c40.set_slot_reload_hook([&](uint32_t target, bool rec) {
                    if (!rec && target == 1u && !cpu_oom_armed) {
                        cpu_oom_armed = true;
                        cpu_cancel_s1.store(true, std::memory_order_release);
                        g_forbidden_new_hits   = 0;
                        g_forbid_new_on_thread = true;
                    }
                });
                bool cpu_caught_bce = false;
                int  cpu_oom_hits   = -1;
                bool cpu_s0_rb      = false;
                try {
                    maya::exec::BatchMtpVerifyItem i0{0u, {7u, 9u}, true, false, true, true, nullptr};
                    maya::exec::BatchMtpVerifyItem i1{1u, {11u, 13u}, true, false, true, true, &cpu_cancel_s1};
                    (void) cm_c40.verify_batch_mtp({i0, i1}, /*auto_rewind=*/false);
                } catch (const maya::exec::BatchCancelledException &bce) {
                    cpu_oom_hits           = g_forbidden_new_hits;
                    g_forbid_new_on_thread = false;
                    cpu_caught_bce         = bce.final_selection_restored();
                    uint32_t p0 = 99u;
                    cpu_s0_rb = (bce.outcome_for_slot(0u, &p0) == maya::exec::BatchCancelSlotOutcome::RolledBack &&
                                 p0 == 0u);
                } catch (...) {
                    g_forbid_new_on_thread = false;
                }
                cm_c40.set_slot_reload_hook(nullptr);
                g_forbid_new_on_thread = false;
                // Also verify direct cpu_model::forward() check_cancel() throws with 0 allocs under OOM:
                cm_c40.set_cancel_flag(&cpu_cancel_s1);
                bool cpu_direct_cancelled = false;
                int  cpu_direct_oom_hits  = -1;
                g_forbidden_new_hits   = 0;
                g_forbid_new_on_thread = true;
                try {
                    (void) cm_c40.forward(init_t, 1u);
                } catch (const q4::request_cancelled &) {
                    cpu_direct_oom_hits    = g_forbidden_new_hits;
                    g_forbid_new_on_thread = false;
                    cpu_direct_cancelled   = true;
                } catch (...) {
                    g_forbid_new_on_thread = false;
                }
                cm_c40.set_cancel_flag(nullptr);
                g_forbid_new_on_thread = false;
                require(cpu_oom_armed && cpu_caught_bce && cpu_oom_hits == 0 &&
                            cpu_s0_rb && cm_c40.position() == 0u &&
                            cpu_direct_cancelled && cpu_direct_oom_hits == 0,
                        "F40 P1 real cpu_model check_cancel() throws prepared zero-alloc cancellation through verify_batch_mtp recovery under active OOM");
            }

            // (c5c) Finding 54 (P0): Real CPU DS4 & Hy4 cancellation/OOM right after history
            //       staging (before layer 0), deterministic DS4 {valid, OOR}, mid-layer quarantine
            //       regardless of unchanged position, and production make_module_backend CPU append
            //       cancellation - retrying with a distinct token and comparing BOTH saved images
            //       and next logits against clean references!
            {
                auto run_cpu_f54_controls = [&](const MiniModelFixture &fx, const char *label, bool check_ds4_oor) {
                    const uint32_t init2[2] = {3u, 5u};
                    const uint32_t tok_a    = 11u;
                    const uint32_t tok_b    = 17u;
                    const uint32_t tok_c    = 23u;

                    // Clean reference: init2 -> tok_b -> tok_c (never saw tok_a!)
                    auto ref_m = fx.make_model();
                    (void) ref_m.forward(init2, 2u);
                    std::vector<uint8_t> ref_p2_full, ref_p2_fx;
                    ref_m.save_state(ref_p2_full);
                    ref_m.save_fixed_state(ref_p2_fx);
                    const std::vector<float> ref_lg_b = ref_m.forward(&tok_b, 1u);
                    std::vector<uint8_t> ref_p3_full, ref_p3_fx;
                    ref_m.save_state(ref_p3_full);
                    ref_m.save_fixed_state(ref_p3_fx);
                    const std::vector<float> ref_lg_c = ref_m.forward(&tok_c, 1u);

                    // Distinct-token reference (init2 -> tok_a) to confirm tok_a != tok_b output!
                    auto alt_m = fx.make_model();
                    (void) alt_m.forward(init2, 2u);
                    const std::vector<float> alt_lg_a = alt_m.forward(&tok_a, 1u);

                    // (1) Explicit stage/write phase markers (Findings 54 & 21):
                    //     Arm cancellation RIGHT ON post-staging phase (strictly AFTER history staging,
                    //     BEFORE layer 0 persistent writes) AND separately RIGHT ON post-persistent-write
                    //     phase (strictly AFTER layer 0 mutated persistent state, at unchanged position)!
                    const char *stage_phase = check_ds4_oor ? "ds4_post_stage" : "hy4_post_stage";
                    const char *write_phase = check_ds4_oor ? "ds4_post_win_write" : "hy4_post_kv_write";
                    bool saw_pre_l0_cancel = false;
                    bool pre_l0_saves_exact = false;
                    bool pre_l0_retry_exact = false;
                    {
                        auto cm = fx.make_model();
                        (void) cm.forward(init2, 2u);
                        std::atomic<bool> cf{false};
                        cm.set_cancel_flag(&cf);
                        bool hit_stage = false, cancelled = false;
                        {
                            ScopedCpuPhaseObserver obs([&](const char *ph, uint32_t) {
                                if (!hit_stage && std::strcmp(ph, stage_phase) == 0) {
                                    hit_stage = true;
                                    cf.store(true, std::memory_order_release);
                                }
                            });
                            try { (void) cm.forward(&tok_a, 1u); }
                            catch (const q4::request_cancelled &) { cancelled = true; }
                        }
                        cm.set_cancel_flag(nullptr);
                        if (hit_stage && cancelled && !cm.slot_poisoned() && cm.position() == 2u) {
                            saw_pre_l0_cancel = true;
                            std::vector<uint8_t> sv2_full, sv2_fx;
                            cm.save_state(sv2_full);
                            cm.save_fixed_state(sv2_fx);
                            auto rt_m = fx.make_model();
                            rt_m.load_state(sv2_full.data(), sv2_full.size());
                            rt_m.restore_fixed_state(sv2_fx.data(), sv2_fx.size());
                            pre_l0_saves_exact = (sv2_full == ref_p2_full && sv2_fx == ref_p2_fx);
                            const std::vector<float> got_lg_b = cm.forward(&tok_b, 1u);
                            std::vector<uint8_t> sv3_full, sv3_fx;
                            cm.save_state(sv3_full);
                            cm.save_fixed_state(sv3_fx);
                            const std::vector<float> got_lg_c = cm.forward(&tok_c, 1u);
                            pre_l0_retry_exact =
                                (cm.position() == 4u &&
                                 sv3_full == ref_p3_full && sv3_fx == ref_p3_fx &&
                                 vec_bit_equal(got_lg_b, ref_lg_b) &&
                                 vec_bit_equal(got_lg_c, ref_lg_c) &&
                                 !vec_bit_equal(ref_lg_b, alt_lg_a));
                        }
                    }

                    bool saw_mid_layer_poison = false;
                    {
                        auto cm = fx.make_model();
                        (void) cm.forward(init2, 2u);
                        std::atomic<bool> cf{false};
                        cm.set_cancel_flag(&cf);
                        bool hit_write = false, cancelled = false;
                        {
                            ScopedCpuPhaseObserver obs([&](const char *ph, uint32_t) {
                                if (!hit_write && std::strcmp(ph, write_phase) == 0) {
                                    hit_write = true;
                                    cf.store(true, std::memory_order_release);
                                }
                            });
                            try { (void) cm.forward(&tok_a, 1u); }
                            catch (const q4::request_cancelled &) { cancelled = true; }
                        }
                        cm.set_cancel_flag(nullptr);
                        if (hit_write && cancelled && cm.slot_poisoned() && cm.position() == 2u) {
                            bool sv_ref = false, fx_ref = false, fwd_ref = false;
                            try { std::vector<uint8_t> d; cm.save_state(d); } catch (const std::exception &) { sv_ref = true; }
                            try { std::vector<uint8_t> d; cm.save_fixed_state(d); } catch (const std::exception &) { fx_ref = true; }
                            try { (void) cm.forward(&tok_b, 1u); } catch (const std::exception &) { fwd_ref = true; }
                            saw_mid_layer_poison = (sv_ref && fx_ref && fwd_ref);
                        }
                    }

                    // (2) Real CPU OOM armed RIGHT ON post-staging phase (strictly AFTER history
                    //     staging, BEFORE layer 0 persistent writes!):
                    bool saw_pre_l0_oom = false;
                    bool oom_retry_exact = false;
                    {
                        auto cm = fx.make_model();
                        (void) cm.forward(init2, 2u);
                        bool hit_stage = false, threw = false;
                        {
                            ScopedCpuPhaseObserver obs([&](const char *ph, uint32_t) {
                                if (!hit_stage && std::strcmp(ph, stage_phase) == 0) {
                                    hit_stage        = true;
                                    g_fail_new_hits  = 0;
                                    g_fail_new_after = 0;
                                }
                            });
                            try { (void) cm.forward(&tok_a, 1u); }
                            catch (const std::bad_alloc &) { threw = true; }
                            g_fail_new_after = -1;
                        }
                        if (hit_stage && threw && g_fail_new_hits == 1 &&
                            cm.position() == 2u && !cm.slot_poisoned()) {
                            saw_pre_l0_oom = true;
                            std::vector<uint8_t> sv2_full, sv2_fx;
                            cm.save_state(sv2_full);
                            cm.save_fixed_state(sv2_fx);
                            const std::vector<float> got_lg_b = cm.forward(&tok_b, 1u);
                            std::vector<uint8_t> sv3_full, sv3_fx;
                            cm.save_state(sv3_full);
                            cm.save_fixed_state(sv3_fx);
                            const std::vector<float> got_lg_c = cm.forward(&tok_c, 1u);
                            oom_retry_exact =
                                (sv2_full == ref_p2_full && sv2_fx == ref_p2_fx &&
                                 sv3_full == ref_p3_full && sv3_fx == ref_p3_fx &&
                                 vec_bit_equal(got_lg_b, ref_lg_b) &&
                                 vec_bit_equal(got_lg_c, ref_lg_c));
                        }
                    }

                    // (3) Deterministic DS4 {valid_tok, out_of_range_tok} rejects cleanly with zero leak:
                    bool oor_ok = true;
                    if (check_ds4_oor) {
                        auto cm = fx.make_model();
                        (void) cm.forward(init2, 2u);
                        const uint32_t bad_pair[2] = {tok_a, 999999u};
                        bool oor_threw = false;
                        try { (void) cm.forward(bad_pair, 2u); }
                        catch (const std::exception &) { oor_threw = true; }
                        std::vector<uint8_t> sv2_full, sv2_fx;
                        cm.save_state(sv2_full);
                        cm.save_fixed_state(sv2_fx);
                        const std::vector<float> got_lg_b = cm.forward(&tok_b, 1u);
                        std::vector<uint8_t> sv3_full, sv3_fx;
                        cm.save_state(sv3_full);
                        cm.save_fixed_state(sv3_fx);
                        oor_ok = (oor_threw && !cm.slot_poisoned() && cm.position() == 3u &&
                                  sv2_full == ref_p2_full && sv2_fx == ref_p2_fx &&
                                  sv3_full == ref_p3_full && sv3_fx == ref_p3_fx &&
                                  vec_bit_equal(got_lg_b, ref_lg_b));
                    }

                    require(saw_pre_l0_cancel && pre_l0_saves_exact && pre_l0_retry_exact &&
                                saw_mid_layer_poison && saw_pre_l0_oom && oom_retry_exact && oor_ok,
                            std::string("F54 P0 CPU ") + label +
                                " stages/rolls back history on pre-layer-0 cancel/OOM/OOR, quarantines mid-layer cancel regardless of position, and matches clean ref on retry");
                };
                run_cpu_f54_controls(fx_ds4, "ds4", /*check_ds4_oor=*/true);
                run_cpu_f54_controls(fx_hy4, "hy4", /*check_ds4_oor=*/false);

                // (4) Real production module_backend CPU append (prefix_sharing=false) on Hy4:
                //     pre-layer-0 cancellation leaves slot clean & retry with distinct token matches
                //     clean reference seq_write/rp_take/logits; mid-layer cancellation quarantines
                //     sequence even at unchanged position (refusing seq_len until seq_clear)!
                {
                    maya::exec::module_backend_options mb_hy_opt{};
                    mb_hy_opt.model_path     = hy4_path;
                    mb_hy_opt.backend_name   = "cpu";
                    mb_hy_opt.n_ctx          = 32;
                    mb_hy_opt.n_seq_max      = 2;
                    mb_hy_opt.prefix_sharing = false;
                    mb_hy_opt.test_registry  = &shared_test_fixture_registry();
                    auto mb_hy = maya::exec::make_module_backend(mb_hy_opt);
                    const int32_t i2[2] = {3, 5};
                    const int32_t ta = 11, tb = 17, tc = 23;
                    const int32_t s_clean = mb_hy->seq_new();
                    std::vector<float> ref_mb_b, ref_mb_c;
                    {
                        q4::append_options ao{};
                        ao.logits = q4::logits_mode::last;
                        ao.logits_out = &ref_mb_b;
                        (void) mb_hy->append(s_clean, q4::seq_input{2, i2, nullptr, nullptr}, ao);
                        (void) mb_hy->append(s_clean, q4::seq_input{1, &tb, nullptr, nullptr}, ao);
                    }
                    std::vector<uint8_t> ref_mb_sv, ref_mb_rp_bytes;
                    mb_hy->seq_write(s_clean, ref_mb_sv);
                    const auto ref_mb_rp = mb_hy->rp_take(s_clean);
                    mb_hy->rp_write(ref_mb_rp.id, ref_mb_rp_bytes);
                    mb_hy->rp_free(ref_mb_rp.id);
                    {
                        q4::append_options ao{};
                        ao.logits = q4::logits_mode::last;
                        ao.logits_out = &ref_mb_c;
                        (void) mb_hy->append(s_clean, q4::seq_input{1, &tc, nullptr, nullptr}, ao);
                    }

                    const int32_t s_test = mb_hy->seq_new();
                    // Finding 21: Use explicit phase markers inside forward_hy4_real (hy4_post_stage
                    // and hy4_post_kv_write) so cancellation is proven strictly AFTER model entry and
                    // history staging (never before module_backend.cpp:1620-1626)!
                    bool mb_pre_l0_ok = false, mb_mid_poison_ok = false;
                    {
                        mb_hy->seq_clear(s_test);
                        {
                            std::vector<float> warm_lg;
                            q4::append_options ao{};
                            ao.logits = q4::logits_mode::last;
                            ao.logits_out = &warm_lg;
                            (void) mb_hy->append(s_test, q4::seq_input{2, i2, nullptr, nullptr}, ao);
                        }
                        std::atomic<bool> cf{false};
                        std::vector<float> can_lg;
                        q4::append_options ao{};
                        ao.logits = q4::logits_mode::last;
                        ao.logits_out = &can_lg;
                        ao.cancel = &cf;
                        bool hit_stage = false;
                        q4::append_result ar{};
                        {
                            ScopedCpuPhaseObserver obs([&](const char *ph, uint32_t) {
                                if (!hit_stage && std::strcmp(ph, "hy4_post_stage") == 0) {
                                    hit_stage = true;
                                    cf.store(true, std::memory_order_release);
                                }
                            });
                            ar = mb_hy->append(s_test, q4::seq_input{1, &ta, nullptr, nullptr}, ao);
                        }
                        if (hit_stage && cf.load(std::memory_order_acquire) && ar.n_done == 0 &&
                            mb_hy->seq_len(s_test) == 2) {
                            std::vector<float> got_b, got_c;
                            q4::append_options ao2{};
                            ao2.logits = q4::logits_mode::last;
                            ao2.logits_out = &got_b;
                            (void) mb_hy->append(s_test, q4::seq_input{1, &tb, nullptr, nullptr}, ao2);
                            std::vector<uint8_t> got_sv, got_rp_bytes;
                            mb_hy->seq_write(s_test, got_sv);
                            const auto got_rp = mb_hy->rp_take(s_test);
                            mb_hy->rp_write(got_rp.id, got_rp_bytes);
                            mb_hy->rp_free(got_rp.id);
                            ao2.logits_out = &got_c;
                            (void) mb_hy->append(s_test, q4::seq_input{1, &tc, nullptr, nullptr}, ao2);
                            mb_pre_l0_ok = (got_sv == ref_mb_sv && got_rp_bytes == ref_mb_rp_bytes &&
                                            vec_bit_equal(got_b, ref_mb_b) && vec_bit_equal(got_c, ref_mb_c));
                        }
                    }
                    {
                        mb_hy->seq_clear(s_test);
                        {
                            std::vector<float> warm_lg;
                            q4::append_options ao{};
                            ao.logits = q4::logits_mode::last;
                            ao.logits_out = &warm_lg;
                            (void) mb_hy->append(s_test, q4::seq_input{2, i2, nullptr, nullptr}, ao);
                        }
                        std::atomic<bool> cf{false};
                        std::vector<float> can_lg;
                        q4::append_options ao{};
                        ao.logits = q4::logits_mode::last;
                        ao.logits_out = &can_lg;
                        ao.cancel = &cf;
                        bool hit_write = false;
                        q4::append_result ar{};
                        {
                            ScopedCpuPhaseObserver obs([&](const char *ph, uint32_t) {
                                if (!hit_write && std::strcmp(ph, "hy4_post_kv_write") == 0) {
                                    hit_write = true;
                                    cf.store(true, std::memory_order_release);
                                }
                            });
                            ar = mb_hy->append(s_test, q4::seq_input{1, &ta, nullptr, nullptr}, ao);
                        }
                        bool len_refused = false;
                        try { (void) mb_hy->seq_len(s_test); } catch (const q4::error &) { len_refused = true; }
                        if (hit_write && cf.load(std::memory_order_acquire) && ar.n_done == 0 && len_refused) {
                            mb_hy->seq_clear(s_test);
                            mb_mid_poison_ok = (mb_hy->seq_len(s_test) == 0);
                        }
                    }
                    require(mb_pre_l0_ok && mb_mid_poison_ok,
                            "F54/F21 P0 production module_backend CPU append proves post-stage clean retry and post-KV-write quarantine until seq_clear");
                }

                // (5) Finding 54 (P1 Round 12): Direct unrecorded cpu_model::forward_all multi-row
                //     recovery on BOTH generic recipe and real Hy4 models:
                //     (a) Bad 2nd token ID {valid, V} is rejected upfront BEFORE row 0 mutates state;
                //     (b) Cancellation at the 2nd row (after row 0 committed) quarantines the slot so
                //         save_state/save_fixed_state/restore_fixed_state/forward/forward_all ALL refuse
                //         until reset() / load_state()!
                {
                    const std::string gen_f54_path = g_tmp.file("mini_gen_f54_direct.gguf");
                    write_mini_recipe_gguf(gen_f54_path);
                    MiniModelFixture fx_gen54(gen_f54_path);
                    auto check_direct_unrec_forward_all = [&](const MiniModelFixture &fx) -> bool {
                        const uint32_t t_init = 3u, t_probe = 7u;
                        auto ref_m = fx.make_model();
                        (void) ref_m.forward(&t_init, 1u);
                        std::vector<uint8_t> ref_full, ref_fx;
                        ref_m.save_state(ref_full);
                        ref_m.save_fixed_state(ref_fx);
                        const std::vector<float> ref_next = ref_m.forward(&t_probe, 1u);

                        // (a) Bad 2nd token ID equal to vocab size:
                        auto cm_bad = fx.make_model();
                        (void) cm_bad.forward(&t_init, 1u);
                        const uint32_t bad_pair[2] = {5u, cm_bad.n_vocab()};
                        bool bad_threw = false;
                        std::vector<float> bad_lg;
                        std::vector<int32_t> bad_am;
                        try {
                            cm_bad.forward_all(bad_pair, 2u, /*verify_window=*/false, &bad_lg, &bad_am);
                        } catch (const std::exception &) {
                            bad_threw = true;
                        }
                        std::vector<uint8_t> after_bad_full, after_bad_fx;
                        cm_bad.save_state(after_bad_full);
                        cm_bad.save_fixed_state(after_bad_fx);
                        const std::vector<float> after_bad_next = cm_bad.forward(&t_probe, 1u);
                        const bool bad_ok = (bad_threw && !cm_bad.slot_poisoned() &&
                                             cm_bad.position() == 2u &&
                                             after_bad_full == ref_full && after_bad_fx == ref_fx &&
                                             vec_bit_equal(after_bad_next, ref_next));

                        // (b) Cancellation at row 1 (after row 0 committed):
                        auto cm_can = fx.make_model();
                        (void) cm_can.forward(&t_init, 1u);
                        const uint32_t good_pair[2] = {5u, 9u};
                        std::atomic<bool> cf{false};
                        cm_can.set_cancel_flag(&cf);
                        bool hit_row0 = false, can_threw = false;
                        {
                            ScopedCpuPhaseObserver obs([&](const char *ph, uint32_t row_idx) {
                                if (!hit_row0 && row_idx == 0u && std::strcmp(ph, "forward_all_row_done") == 0) {
                                    hit_row0 = true;
                                    cf.store(true, std::memory_order_release);
                                }
                            });
                            try {
                                cm_can.forward_all(good_pair, 2u, /*verify_window=*/false, &bad_lg, &bad_am);
                            } catch (const q4::request_cancelled &) {
                                can_threw = true;
                            }
                        }
                        cm_can.set_cancel_flag(nullptr);
                        bool sv_ref = false, fx_ref = false, rf_ref = false, fw_ref = false, fa_ref = false;
                        try { std::vector<uint8_t> d; cm_can.save_state(d); } catch (const std::exception &) { sv_ref = true; }
                        try { std::vector<uint8_t> d; cm_can.save_fixed_state(d); } catch (const std::exception &) { fx_ref = true; }
                        try { cm_can.restore_fixed_state(ref_fx.data(), ref_fx.size()); } catch (const std::exception &) { rf_ref = true; }
                        try { (void) cm_can.forward(&t_probe, 1u); } catch (const std::exception &) { fw_ref = true; }
                        try { cm_can.forward_all(&t_probe, 1u, false, nullptr, nullptr); } catch (const std::exception &) { fa_ref = true; }
                        cm_can.load_state(ref_full.data(), ref_full.size());
                        const std::vector<float> rec_next = cm_can.forward(&t_probe, 1u);
                        return bad_ok && hit_row0 && can_threw && cm_can.position() == 2u &&
                               sv_ref && fx_ref && rf_ref && fw_ref && fa_ref &&
                               !cm_can.slot_poisoned() && vec_bit_equal(rec_next, ref_next);
                    };
                    require(check_direct_unrec_forward_all(fx_gen54) &&
                                check_direct_unrec_forward_all(fx_hy4),
                            "F54 P1 direct unrecorded cpu_model::forward_all validates all IDs upfront and quarantines on row-2 cancellation until cleared/reset");
                }

                // (6) Finding H1 (P0 Round 12): Atomic CPU Hy4 external BF16 Engram scale lookup!
                //     Inject std::bad_alloc during path construction on a cold model with known small
                //     non-unit external BF16 scales (0x3800 ~ 3.05e-5, positive eg_eps=1e-5f so scale
                //     1.0 vs true scale strongly diverges), then verify retried row AND next logits
                //     match a fresh model bit-for-bit after BOTH automatic rollback (forward_all
                //     verify_window=true) AND explicit reset(), across explicit long HY4_ENGRAM_SCALES
                //     path (>48 chars, > SSO) AND sibling auto-discovery!
                {
                    ScopedTempDir h1_tmp("maya_p5b_hy4_h1_atomic_scale_probe_long_directory_name");
                    const std::string h1_gguf = h1_tmp.file("mini_hy4_h1_external_scale_test_model.gguf");
                    const std::string h1_sc   = h1_tmp.file("mini_hy4_h1_external_scale_test_model-engram-scales.bf16");
                    write_mini_hy4_2eg_failing_second_gguf(h1_gguf);
                    {
                        // BF16 0x3800 = 2^-15 ~ 3.0518e-5; with E4M3 1.0 and eg_eps = 1e-5f,
                        // scale=1.0 vs scale=2^-15 produces strongly diverging Engram rows & logits!
                        std::vector<uint16_t> small_sc(256u, 0x3800u);
                        std::ofstream ofs(h1_sc, std::ios::binary | std::ios::trunc);
                        ofs.write(reinterpret_cast<const char *>(small_sc.data()),
                                  static_cast<std::streamsize>(small_sc.size() * sizeof(uint16_t)));
                        require(ofs.good() && h1_sc.size() > 48u, "H1 wrote long-path non-unit BF16 scale sidecar");
                    }
                    MiniModelFixture fx_h1(h1_gguf);
                    const uint32_t t0 = 3u, t1 = 5u;

                    // Reference with scales DISABLED (scale = 1.0) vs fresh model with scales ENABLED:
                    std::vector<float> unit_lg0, unit_lg1;
                    {
                        ScopedEnvVar env_off("HY4_ENGRAM_SCALES", "0");
                        auto m_unit = fx_h1.make_model();
                        unit_lg0 = m_unit.forward(&t0, 1u);
                        unit_lg1 = m_unit.forward(&t1, 1u);
                    }

                    auto run_h1_mode = [&](const char *env_val) -> bool {
                        ScopedEnvVar env_sc("HY4_ENGRAM_SCALES", env_val);
                        auto fresh = fx_h1.make_model();
                        const std::vector<float> ref_lg0 = fresh.forward(&t0, 1u);
                        const std::vector<float> ref_lg1 = fresh.forward(&t1, 1u);
                        // Confirm scale 1.0 vs true BF16 scale clearly diverges!
                        if (vec_bit_equal(ref_lg0, unit_lg0) || vec_bit_equal(ref_lg1, unit_lg1)) return false;

                        // (a) Automatic rollback via recorded forward_all from pos=0:
                        auto cm_auto = fx_h1.make_model();
                        bool hit_probe_a = false, oom_a = false;
                        std::vector<float> fail_lg;
                        {
                            ScopedCpuPhaseObserver obs([&](const char *ph, uint32_t) {
                                if (!hit_probe_a && std::strcmp(ph, "hy4_pre_scale_probe") == 0) {
                                    hit_probe_a      = true;
                                    g_fail_new_hits  = 0;
                                    g_fail_new_after = 0;
                                }
                            });
                            try {
                                cm_auto.forward_all(&t0, 1u, /*verify_window=*/true, &fail_lg, nullptr);
                            } catch (const std::bad_alloc &) {
                                oom_a = true;
                            }
                            g_fail_new_after = -1;
                        }
                        const std::vector<float> auto_lg0 = cm_auto.forward(&t0, 1u);
                        const std::vector<float> auto_lg1 = cm_auto.forward(&t1, 1u);

                        // (b) Explicit reset() after cold forward OOM during path construction:
                        auto cm_rst = fx_h1.make_model();
                        bool hit_probe_b = false, oom_b = false;
                        {
                            ScopedCpuPhaseObserver obs([&](const char *ph, uint32_t) {
                                if (!hit_probe_b && std::strcmp(ph, "hy4_pre_scale_probe") == 0) {
                                    hit_probe_b      = true;
                                    g_fail_new_hits  = 0;
                                    g_fail_new_after = 0;
                                }
                            });
                            try { (void) cm_rst.forward(&t0, 1u); }
                            catch (const std::bad_alloc &) { oom_b = true; }
                            g_fail_new_after = -1;
                        }
                        cm_rst.reset();
                        const std::vector<float> rst_lg0 = cm_rst.forward(&t0, 1u);
                        const std::vector<float> rst_lg1 = cm_rst.forward(&t1, 1u);

                        return hit_probe_a && oom_a && hit_probe_b && oom_b &&
                               vec_bit_equal(auto_lg0, ref_lg0) && vec_bit_equal(auto_lg1, ref_lg1) &&
                               vec_bit_equal(rst_lg0, ref_lg0) && vec_bit_equal(rst_lg1, ref_lg1);
                    };
                    require(run_h1_mode(h1_sc.c_str()) && run_h1_mode(nullptr),
                            "H1 P0 cold CPU Hy4 external BF16 scale probe OOM stays retryable and matches fresh model across both automatic rollback and explicit reset");
                }
            }

            // (c6) Finding 09 (P1): GPU reset() failed fill AND failed final sync MUST keep
            //      active_slot_poisoned_ = true across forward/argmax/all/saves/verify_batch_mtp
            //      until a subsequent clean reset() succeeds!
            {
                FaultyGpuDevOps rst_ops;
                auto gm_rst = fx_hy4.make_gpu_model(rst_ops, /*repeatable=*/true);
                const uint32_t t2[2] = {3u, 5u};
                (void) gm_rst.forward(t2, 2u);

                // (i) Failed fill during reset() on a previously clean owner:
                rst_ops.fail_fill_at = rst_ops.total_fills;
                bool fill_rst_threw = false;
                try { gm_rst.reset(); } catch (const std::exception &) { fill_rst_threw = true; }
                bool f1 = false, a1 = false, al1 = false, s1 = false, fx1 = false, vb1 = false;
                try { (void) gm_rst.forward(t2, 1u); } catch (const std::exception &) { f1 = true; }
                try { (void) gm_rst.forward_argmax(3u); } catch (const std::exception &) { a1 = true; }
                try {
                    std::vector<float> lg;
                    gm_rst.forward_all(t2, 1u, false, &lg, nullptr);
                } catch (const std::exception &) { al1 = true; }
                try { std::vector<uint8_t> d; gm_rst.save_state(d); } catch (const std::exception &) { s1 = true; }
                try { std::vector<uint8_t> d; gm_rst.save_fixed_state(d); } catch (const std::exception &) { fx1 = true; }
                try {
                    maya::exec::BatchMtpVerifyItem it{0u, {3u}, true, false, true, false, nullptr};
                    (void) gm_rst.verify_batch_mtp({it}, false);
                } catch (const std::exception &) { vb1 = true; }

                // (ii) Failed final dev_ops_->sync(launch_) during reset() on that poisoned owner:
                rst_ops.fail_sync_at = rst_ops.total_syncs;
                bool sync_rst_threw = false;
                try { gm_rst.reset(); } catch (const std::exception &) { sync_rst_threw = true; }
                bool f2 = false, a2 = false, al2 = false, s2 = false, fx2 = false, vb2 = false;
                try { (void) gm_rst.forward(t2, 1u); } catch (const std::exception &) { f2 = true; }
                try { (void) gm_rst.forward_argmax(3u); } catch (const std::exception &) { a2 = true; }
                try {
                    std::vector<float> lg;
                    gm_rst.forward_all(t2, 1u, false, &lg, nullptr);
                } catch (const std::exception &) { al2 = true; }
                try { std::vector<uint8_t> d; gm_rst.save_state(d); } catch (const std::exception &) { s2 = true; }
                try { std::vector<uint8_t> d; gm_rst.save_fixed_state(d); } catch (const std::exception &) { fx2 = true; }
                try {
                    maya::exec::BatchMtpVerifyItem it{0u, {3u}, true, false, true, false, nullptr};
                    (void) gm_rst.verify_batch_mtp({it}, false);
                } catch (const std::exception &) { vb2 = true; }

                // Clean reset clears quarantine and restores full usability!
                gm_rst.reset();
                const std::vector<float> rst_ok = gm_rst.forward(t2, 2u);
                require(fill_rst_threw && rst_ops.fill_throw_count == 1 &&
                            f1 && a1 && al1 && s1 && fx1 && vb1 &&
                            sync_rst_threw && rst_ops.sync_throw_count == 1 &&
                            f2 && a2 && al2 && s2 && fx2 && vb2 &&
                            gm_rst.position() == 2u && !rst_ok.empty(),
                        "F09 GPU reset() failed fill and failed final sync keep slot quarantined across all operations until clean reset()");
            }

            // (d) Finding 09/21 & 50:
            //     (d1) Live GPU verify_batch_mtp rejects out-of-range slot 1024 leaving active slot 0 intact;
            //     (d2) Live GPU verify_batch_mtp with VALID slot ID 1 (< 1024) fails AFTER switching 0 -> 1
            //          and restores active slot back to 0 cleanly;
            //     (d3) Single-GPU gpu_model::verify_batch_mtp through exact unowned make_batch_ops() shape
            //          (gpus=1, all 6 outer recovery fields null/0) executes GROUPED verification cleanly!
            {
                FaultyGpuDevOps sel_ops;
                auto hy_sel = fx_hy4.make_gpu_model(sel_ops, /*repeatable=*/true);
                const uint32_t t1 = 3u;
                const uint32_t t2[2] = {5u, 7u};
                hy_sel.select_slot(0u);
                (void) hy_sel.forward(&t1, 1u);
                hy_sel.select_slot(1u);
                (void) hy_sel.forward(t2, 2u);
                hy_sel.select_slot(0u);

                bool bad_gpu_slot = false;
                try {
                    maya::exec::BatchMtpVerifyItem bad_it{1024u, {5u}, true, false, true, false, nullptr};
                    (void) hy_sel.verify_batch_mtp({bad_it}, false);
                } catch (const std::exception &) {
                    bad_gpu_slot = true;
                }
                require(bad_gpu_slot && hy_sel.position() == 1u && hy_sel.active_slot() == 0u,
                        "F09/F21 live GPU verify_batch_mtp rejects out-of-range slot selection leaving active owner intact");

                // Valid slot IDs 1 and 2 (< 1024): fail AFTER select_slot switches 0 -> 1 -> 2!
                // Slot 1 completes its forward_all (advancing 2 -> 4), then slot 2 fails copy mid-forward:
                // verify_batch_mtp MUST roll back slot 1 to pos=2, quarantine poisoned slot 2, AND
                // recover active slot back to 0 (pos=1) cleanly!
                hy_sel.select_slot(2u);
                (void) hy_sel.forward(&t1, 1u);
                hy_sel.select_slot(0u);
                const int copies_before_2slot = sel_ops.copy_calls;
                // Measure single-slot verify copy count on slot 1 via a clean probe on slot 3:
                hy_sel.select_slot(3u);
                (void) hy_sel.forward(t2, 2u);
                const int c_m0 = sel_ops.copy_calls;
                {
                    maya::exec::BatchMtpVerifyItem m_it{3u, {9u, 11u}, true, false, true, true, nullptr};
                    (void) hy_sel.verify_batch_mtp({m_it}, /*auto_rewind=*/false);
                }
                const int copies_per_verify = sel_ops.copy_calls - c_m0;
                hy_sel.free_slot(3u);
                hy_sel.select_slot(0u);
                (void) copies_before_2slot;
                // Arm copy fault strictly inside slot 2 (after slot 1 completes and switches 1 -> 2)!
                sel_ops.fail_copy_once  = true;
                sel_ops.fail_copy_after = sel_ops.copy_calls + copies_per_verify + 1;
                bool valid_slot_threw = false;
                try {
                    maya::exec::BatchMtpVerifyItem v1{1u, {9u, 11u}, true, false, true, true, nullptr};
                    maya::exec::BatchMtpVerifyItem v2{2u, {9u, 11u}, true, false, true, true, nullptr};
                    (void) hy_sel.verify_batch_mtp({v1, v2}, false);
                } catch (const std::exception &) {
                    valid_slot_threw = true;
                }
                sel_ops.fail_copy_after = -1;
                const uint32_t active_after_rec = hy_sel.active_slot();
                const uint32_t pos0_after_rec   = hy_sel.position();
                hy_sel.select_slot(1u);
                const uint32_t pos1_after_rec   = hy_sel.position();
                hy_sel.select_slot(0u);
                hy_sel.select_slot(2u);
                bool slot2_quarantined = false;
                try { (void) hy_sel.forward(&t1, 1u); } catch (const std::exception &) { slot2_quarantined = true; }
                hy_sel.reset();
                hy_sel.select_slot(0u);
                hy_sel.free_slot(2u);
                require(valid_slot_threw && active_after_rec == 0u && pos0_after_rec == 1u &&
                            pos1_after_rec == 2u && slot2_quarantined,
                        "F09/F21 live GPU verify_batch_mtp with valid slots 1,2 (<1024) rolls back slot 1, quarantines slot 2, and restores active slot 0");

                // Finding 46/50/51: Single-GPU gpu_model::verify_batch_mtp through exact R9 make_batch_ops()
                // shape (with persistent owner_token!) executes GROUPED verification cleanly, while unequipped
                // PluginBatchOps without owner_token cleanly declines pre-mutation on BOTH step_batch and
                // append_batch, and equipped outer ops calling unequipped run_verify_batch_mtp also declines!
                q4::backend_info gpu1_info{};
                gpu1_info.n_vocab       = 64u;
                gpu1_info.n_ctx         = 512;
                gpu1_info.verify_window = static_cast<int32_t>(hy_sel.verify_window_max());
                gpu1_info.gpus          = 1;
                std::map<int32_t, int64_t> g1_lens = {{0, 1}, {1, 2}};
                uint64_t g1_inputs = 0u;
                const uint64_t g1_tok = maya::exec::allocate_owner_lifetime_token();
                auto g1_tok_guard = maya::exec::make_scope_exit([&]() noexcept {
                    maya::exec::retire_local_unusable_owner_token(g1_tok);
                });
                maya::exec::PluginBatchOps g1_ops{};
                g1_ops.info        = &gpu1_info;
                g1_ops.owner_token = g1_tok;
                g1_ops.require_seq = [&](int32_t s) { if (s != 0 && s != 1) throw q4::error("bad seq"); };
                g1_ops.get_seq_len = [&](int32_t s) { return g1_lens[s]; };
                g1_ops.add_seq_len = [&](int32_t s, int64_t d) { g1_lens[s] += d; };
                g1_ops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &items, bool ar) {
                    return hy_sel.verify_batch_mtp(items, ar);
                };
                const uint64_t v_before = hy_sel.stats().batch_mtp_verifies;
                const int32_t g1_t0[2] = {13, 15};
                const int32_t g1_t1[2] = {17, 19};
                std::vector<float> g1_lg0, g1_lg1;
                std::vector<q4::append_entry> g1_ent(2);
                g1_ent[0].seq = 0; g1_ent[0].in.n = 2; g1_ent[0].in.tokens = g1_t0;
                g1_ent[0].opt.logits = q4::logits_mode::all; g1_ent[0].opt.logits_out = &g1_lg0;
                g1_ent[0].opt.verify_window = true;
                g1_ent[1].seq = 1; g1_ent[1].in.n = 2; g1_ent[1].in.tokens = g1_t1;
                g1_ent[1].opt.logits = q4::logits_mode::all; g1_ent[1].opt.logits_out = &g1_lg1;
                g1_ent[1].opt.verify_window = true;
                const bool g1_grouped = maya::exec::dispatch_plugin_append_batch(g1_ent, g1_ops, g1_inputs);
                require(g1_grouped && hy_sel.stats().batch_mtp_verifies == v_before + 1u &&
                            g1_lens[0] == 3 && g1_lens[1] == 4 && g1_inputs == 4u &&
                            g1_lg0.size() == 2u * 64u && g1_lg1.size() == 2u * 64u,
                        "F46/F50 single-GPU make_batch_ops() shape with owner_token executes grouped verify_batch_mtp cleanly");

                // Unequipped PluginBatchOps (owner_token == 0, no mark_owner_unusable) cleanly declines pre-mutation!
                maya::exec::PluginBatchOps un_ops = g1_ops;
                un_ops.owner_token = 0u;
                int un_vb_calls = 0;
                un_ops.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &, bool) {
                    ++un_vb_calls;
                    return maya::exec::BatchMtpVerifyResult{};
                };
                un_ops.decode_batch = [&](const std::vector<maya::exec::BatchDecodeItem> &) {
                    ++un_vb_calls;
                    return maya::exec::BatchDecodeResult{};
                };
                const bool un_app_res = maya::exec::dispatch_plugin_append_batch(g1_ent, un_ops, g1_inputs);
                bool un_step_unsup = false;
                try {
                    std::vector<q4::step_input> un_se(2);
                    std::vector<float> un_lg0, un_lg1;
                    un_se[0].seq = 0; un_se[0].token = g1_t0[0]; un_se[0].logits_out = &un_lg0;
                    un_se[1].seq = 1; un_se[1].token = g1_t1[0]; un_se[1].logits_out = &un_lg1;
                    maya::exec::dispatch_plugin_step_batch(un_se, un_ops, g1_inputs);
                } catch (const maya::exec::BatchGroupUnsupportedException &) {
                    un_step_unsup = true;
                }
                // Equipped outer ops calling unequipped run_verify_batch_mtp (cb.owner_token == 0) declines cleanly!
                maya::exec::PluginBatchOps eq_un_inner = g1_ops;
                eq_un_inner.verify_batch = [&](const std::vector<maya::exec::BatchMtpVerifyItem> &items, bool ar) {
                    maya::exec::VerifyBatchCallbacks cb{};
                    cb.get_active_slot = []() -> uint32_t { return 0u; };
                    cb.get_position    = []() -> uint32_t { return 0u; };
                    cb.select_slot     = [](uint32_t) {};
                    cb.get_ablate      = []() -> bool { return false; };
                    cb.set_ablate      = [](bool) {};
                    cb.forward_all     = [](const uint32_t *, uint32_t, bool, std::vector<float> *, std::vector<int32_t> *) {};
                    cb.window_keep     = [](uint32_t) {};
                    return maya::exec::run_verify_batch_mtp(items, 64u, ar, "test", cb);
                };
                const bool inner_un_res = maya::exec::dispatch_plugin_append_batch(g1_ent, eq_un_inner, g1_inputs);
                require(!un_app_res && un_step_unsup && un_vb_calls == 0 && !inner_un_res,
                        "F46/F51 unequipped PluginBatchOps and unequipped run_verify_batch_mtp decline cleanly pre-mutation");
            }
        }
    }
}

void test_p6_hf2_f1_f2_verify_window_regressions() {
    ScopedTempDir td("maya_p6_hf2_f1_f2");
    const std::string nc_path    = td.file("mini_nc_f1.gguf");
    const std::string glm53_path = td.file("mini_glm53_f1.gguf");
    const std::string hy4_path   = td.file("mini_hy4_f2.gguf");
    write_mini_nc_real_gguf(nc_path);
    write_mini_glm53_real_gguf(glm53_path);
    write_mini_hy4_real_gguf(hy4_path);

    // F1(a): NemoChonk GDP graphed verify-window replay must re-arm pre-window and per-step
    // metadata so window_keep() succeeds after StepGraph capture AND subsequent replays!
    {
        MiniModelFixture fx_nc(nc_path);
        FaultyGpuDevOps ops;
        auto gm = fx_nc.make_gpu_model(ops, /*repeatable=*/false);
        const uint32_t prompt[2] = {1u, 2u};
        (void) gm.forward(prompt, 2u);
        std::vector<float> lg;
        for (uint32_t round = 0u; round < 5u; ++round) {
            const uint32_t pos0 = gm.position();
            const uint32_t win[2] = {static_cast<uint32_t>((round + 3u) & 31u),
                                     static_cast<uint32_t>((round + 7u) & 31u)};
            gm.forward_all(win, 2u, /*record_window=*/true, &lg, nullptr);
            const uint32_t keep_pos = (round == 4u) ? pos0 : (pos0 + 1u);
            gm.window_keep(keep_pos);
            require(gm.position() == keep_pos,
                    "P6-HF2 F1(nc): graphed verify-window replay + window_keep succeeds");
        }
        require(ops.total_graph_launches >= 3,
                "P6-HF2 F1(nc): verify StepGraph captured and replayed across multiple rounds");
    }

    // F1(b): GLM-5.3 KDA graphed verify-window replay must re-arm KDA pre-window and per-step
    // metadata so window_keep() succeeds across capture, replay, keep=1, and keep=0!
    {
        MiniModelFixture fx_glm(glm53_path);
        FaultyGpuDevOps ops;
        auto gm = fx_glm.make_gpu_model(ops, /*repeatable=*/false);
        const uint32_t prompt[2] = {1u, 2u};
        (void) gm.forward(prompt, 2u);
        std::vector<float> lg;
        for (uint32_t round = 0u; round < 5u; ++round) {
            const uint32_t pos0 = gm.position();
            const uint32_t win[2] = {static_cast<uint32_t>((round + 4u) & 31u),
                                     static_cast<uint32_t>((round + 9u) & 31u)};
            gm.forward_all(win, 2u, /*record_window=*/true, &lg, nullptr);
            const uint32_t keep_pos = (round == 4u) ? pos0 : (pos0 + 1u);
            gm.window_keep(keep_pos);
            require(gm.position() == keep_pos,
                    "P6-HF2 F1(glm53): graphed verify-window replay + window_keep succeeds");
        }
        require(ops.total_graph_launches >= 3,
                "P6-HF2 F1(glm53): verify StepGraph captured and replayed across multiple rounds");
    }

    // F2: Hy4 16-token verify window MUST set launch.mode.verify_window == 1 on all
    // q4_hy4_head_mm and q4_hy4_mla_attn launches (suppressing FP16 WMMA prefill paths
    // so T=16 verify matches T=1 decode) and rewind cleanly on window_keep().
    {
        MiniModelFixture fx_hy4(hy4_path);
        FaultyGpuDevOps ops;
        int head_mm_t16_seen = 0;
        int mla_t16_seen     = 0;
        int missing_vw_flag  = 0;
        ops.on_hy4_launch_hook = [&](const q4_launch &l, const q4a_hy4 &a) {
            if (a.T == 16 && (a.op == q4_hy4_head_mm || a.op == q4_hy4_mla_attn)) {
                if (a.op == q4_hy4_head_mm) ++head_mm_t16_seen;
                if (a.op == q4_hy4_mla_attn) ++mla_t16_seen;
                if (l.mode.verify_window == 0) ++missing_vw_flag;
            }
        };
        auto gm = fx_hy4.make_gpu_model(ops, /*repeatable=*/false);
        const uint32_t prompt[4] = {1u, 2u, 3u, 4u};
        (void) gm.forward(prompt, 4u);
        const uint32_t pos0 = gm.position();
        uint32_t win16[16];
        for (uint32_t i = 0u; i < 16u; ++i) win16[i] = (i + 5u) & 31u;
        std::vector<float> lg;
        gm.forward_all(win16, 16u, /*record_window=*/true, &lg, nullptr);
        gm.window_keep(pos0 + 4u);
        require(head_mm_t16_seen > 0 && mla_t16_seen > 0 && missing_vw_flag == 0 && gm.position() == pos0 + 4u,
                "P6-HF2 F2(hy4): T=16 verify window sets verify_window=1 on head_mm/mla_attn and rewinds cleanly");
    }
}

void test_f40_first_use_oom_before_warmup() {
    // Finding 40 (P1): Exercise FIRST construction of BatchCancelledException and
    // BatchRecoveryException bases BEFORE any other test warms them, proving OOM on first
    // use throws std::bad_alloc cleanly (never calling std::terminate()), followed by clean
    // initialization and ZERO-allocation copies under g_forbid_new_on_thread!
    bool cancel_first_oom   = false;
    bool recovery_first_oom = false;
    try {
        ScopedFailNewAfter fna(0);
        (void) maya::exec::BatchCancelledException::ensure_zero_alloc_base();
    } catch (const std::bad_alloc &) {
        cancel_first_oom = true;
    }
    try {
        ScopedFailNewAfter fna(0);
        (void) maya::exec::BatchRecoveryException::ensure_zero_alloc_base();
    } catch (const std::bad_alloc &) {
        recovery_first_oom = true;
    }
    const auto &cbase = maya::exec::BatchCancelledException::ensure_zero_alloc_base();
    const auto &rbase = maya::exec::BatchRecoveryException::ensure_zero_alloc_base();
    std::vector<maya::exec::BatchCancelSlotReport> reps;
    reps.reserve(2u);
    reps.push_back({0u, 1u, maya::exec::BatchCancelSlotOutcome::RolledBack});
    g_forbidden_new_hits   = 0;
    g_forbid_new_on_thread = true;
    q4::request_cancelled copy_c(cbase);
    maya::exec::BatchCancelledException bce(cbase, std::move(reps), true);
    std::vector<maya::exec::BatchCancelSlotReport> reps2;
    maya::exec::BatchRecoveryException bre(rbase, "oom-free", std::move(reps2), true);
    const int hits = g_forbidden_new_hits;
    g_forbid_new_on_thread = false;
    require(cancel_first_oom && recovery_first_oom && hits == 0 &&
                copy_c.what()[0] != '\0' && bce.what()[0] != '\0' && bre.what()[0] != '\0',
            "F40 first-use OOM on cancellation/recovery bases throws bad_alloc cleanly and warmed copies perform 0 allocs");
}

}  // namespace

int main() {
    try {
        // Must run FIRST in process before any test warms static exception bases!
        test_f40_first_use_oom_before_warmup();

        ScopedTempDir tmp("maya_p5b_state_tx");
        const std::string gguf_path = tmp.file("mini_recipe.gguf");
        const std::string keep_file = tmp.file("keep_slots.bin");
        write_mini_recipe_gguf(gguf_path);

        test_b1_d3_prefix_chain_and_cpu_model(gguf_path);
        test_b4_f1_ping_pong_and_restriction_hash();
        test_b6_d4_pre_window_and_mtp_tx(gguf_path);
        test_d1_parallel_draft_policy();
        test_d2_parallel_batch_and_cold_cpu(gguf_path);
        test_d2_keep0_and_single_terminal_event(keep_file);
        test_d5_d6_guards_layout_and_tap_slice();
        test_r6_gpu_and_state_machines();
        test_p6_hf2_f1_f2_verify_window_regressions();

        std::printf("PASS q4_p5b_state_tx_parallel_test (%d checks)\n", g_passed);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
