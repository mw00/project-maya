// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Exercise the real TP constructor and reduction with host buffers only.
#include "src/exec/multi_gpu_tp.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {
using T = maya::exec::TpAllReduceTransport;
using maya::exec::MultiGpuAllReduce;
constexpr T automatic = T::Auto, direct = T::P2pBf16Direct, copy = T::P2pBf16Copy;
constexpr T host = T::HostBf16, exact = T::ExactFp64;
int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

struct environment {
    const char *key;
    bool present;
    std::string original;

    explicit environment(const char *name) : key(name), present(std::getenv(key) != nullptr),
        original(present ? std::getenv(key) : "") {}
    ~environment() { set(present ? original.c_str() : nullptr); }
    void set(const char *value) const {
#ifdef _WIN32
        CHECK(_putenv_s(key, value ? value : "") == 0);
#else
        CHECK((value ? setenv(key, value, 1) : unsetenv(key)) == 0);
#endif
    }
};

// Record the requested wire mode before declining native communication. Exact
// host sums must bypass communicator creation altogether.
struct host_ops final : q4_dev_ops {
    int probes = 0, wire = -1;
    bool tp_comm_create(const int32_t *, size_t, size_t, uint8_t mode, bool, int32_t *, uint8_t *, bool *) override {
        ++probes;
        wire = mode;
        return false;
    }
    void copy(const q4_launch &, void *dst, const void *src, size_t n) override { std::memcpy(dst, src, n); }
    int n_devices() const override { return 3; }
    q4_dev_info info(int) const override { return {}; }
    // The FP64 path allocates two staging banks. Copies here complete synchronously.
    void *alloc(int, size_t bytes, q4_mem kind) override {
        if (kind != q4_mem::host_pinned) std::abort();
        return std::malloc(bytes);
    }
    void release(int, void *ptr, q4_mem kind) override {
        CHECK(kind == q4_mem::host_pinned);
        std::free(ptr);
    }
    void copy_peer(int, void *, int, const void *, size_t) override { std::abort(); }
    void fill(const q4_launch &, void *, int, size_t) override { std::abort(); }
    int next_event = 0;
    int event_record(const q4_launch &) override { return ++next_event; }
    void event_wait(const q4_launch &, int) override { std::abort(); }
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override { std::abort(); }
    int graph_end(const q4_launch &) override { std::abort(); }
    void graph_launch(const q4_launch &, int) override { std::abort(); }
    void graph_free(int) override { std::abort(); }
#define UNEXPECTED_KERNEL(name, type) void name(const q4_launch &, const q4a_##type &) override { std::abort(); }
    UNEXPECTED_KERNEL(mm, mm)
    UNEXPECTED_KERNEL(quant_q8, mm)
    UNEXPECTED_KERNEL(norm, norm)
    UNEXPECTED_KERNEL(rope, rope)
    UNEXPECTED_KERNEL(elem, elem)
    UNEXPECTED_KERNEL(steer, steer)
    UNEXPECTED_KERNEL(hc_up_mix, hc)
    UNEXPECTED_KERNEL(hc_combine, hc)
    UNEXPECTED_KERNEL(router, router)
    UNEXPECTED_KERNEL(moe_count, moe)
    UNEXPECTED_KERNEL(moe_scan, moe)
    UNEXPECTED_KERNEL(moe_fill, moe)
    UNEXPECTED_KERNEL(moe_up, moe)
    UNEXPECTED_KERNEL(moe_down, moe)
    UNEXPECTED_KERNEL(attn_prep, attn_prep)
    UNEXPECTED_KERNEL(qsa_pool, qsa)
    UNEXPECTED_KERNEL(qsa_score, qsa)
    UNEXPECTED_KERNEL(qsa_topk, qsa)
    UNEXPECTED_KERNEL(attn, attn)
    UNEXPECTED_KERNEL(attn_merge, attn)
    UNEXPECTED_KERNEL(gdn_conv, gdn)
    UNEXPECTED_KERNEL(gdn_prep, gdn)
    UNEXPECTED_KERNEL(gdn_scan, gdn)
    UNEXPECTED_KERNEL(gdn_wy, gdn)
    UNEXPECTED_KERNEL(gdn_out, gdn)
    UNEXPECTED_KERNEL(ple_gate, ple)
    UNEXPECTED_KERNEL(ple_conv, ple)
    UNEXPECTED_KERNEL(embed, head)
    UNEXPECTED_KERNEL(mtp_in, head)
    UNEXPECTED_KERNEL(draft_pick, head)
    UNEXPECTED_KERNEL(decode_rows, mm)
    UNEXPECTED_KERNEL(selftest, selftest)
#undef UNEXPECTED_KERNEL
};

void check_sum(MultiGpuAllReduce &ar, bool fp64) {
    // The first column loses a bit on BF16 input, the second in FP32 accumulation.
    float x[] = {257, 16777216}, y[] = {-256, 1}, z[] = {0, -16777216};
    ar.all_reduce_sum({x, y, z}, 2, true);
    const float expected = fp64 ? 1.0f : 0.0f;
    for (const float *rank : {x, y, z}) CHECK(rank[0] == expected && rank[1] == expected);
}
}  // namespace

int main() {
    const struct { const char *value; bool disabled; } peers[] = {
        {nullptr, false}, {"", false}, {"0", true}, {"off", true}, {"1", false},
        {"on", false}, {"OFF", false}, {"no", false}, {"false", false},
    };
    // Auto resolution with peer available / disabled. The last five rows
    // distinguish an explicit host precision from an ordinary host fallback.
    const struct { const char *value; T enabled, disabled; } modes[] = {
        {nullptr, automatic, host}, {"", automatic, host}, {"unknown", automatic, host}, {"auto", automatic, host},
        {"direct", direct, host}, {"p2p-bf16-direct", direct, host}, {"p2p_direct", direct, host},
        {"copy", copy, host}, {"p2p-bf16-copy", copy, host}, {"p2p_copy", copy, host},
        {"host", host, host}, {"host-bf16", host, host}, {"host_bf16", host, host},
        {"fp64", exact, exact}, {"host-fp64", exact, exact}, {"repeatable", exact, exact},
        {"exact", exact, exact}, {"exact-fp64", exact, exact},
    };
    environment peer("MAYA_Q4_GPU_PEER"), mode("MAYA_TP_ALLREDUCE_MODE");
    int cases = 0, mismatches = 0;
    for (const auto &p : peers) {
        peer.set(p.value);
        for (const auto &m : modes) {
            mode.set(m.value);
            CHECK(maya::exec::parse_tp_allreduce_transport(m.value ? m.value : "") == m.enabled);
            const struct { T requested, expected; } requests[] = {
                {automatic, p.disabled ? m.disabled : m.enabled},
                {direct, p.disabled ? host : direct}, {copy, p.disabled ? host : copy},
                {host, host}, {exact, exact},
            };
            for (const auto &r : requests) {
                for (bool repeatable : {false, true}) {
                    const int before = failures;
                    const T expected = repeatable ? exact : r.expected;
                    host_ops ops;
                    MultiGpuAllReduce ar(ops, {0, 1, 2}, 0, repeatable, 2, r.requested);
                    CHECK(ops.wire == (expected == exact ? -1 : static_cast<int>(expected)));
                    CHECK(ar.effective_transport() == (expected == exact ? exact : host));
                    check_sum(ar, expected == exact);
                    CHECK(ops.probes == (expected == exact ? 0 : 1));
                    ++cases;
                    if (failures != before) {
                        ++mismatches;
                        std::fprintf(stderr, "request=%s peer=%s mode=%s repeatable=%d expected=%s wire=%d\n",
                                     tp_allreduce_transport_name(r.requested), p.value ? p.value : "unset",
                                     m.value ? m.value : "unset", repeatable, tp_allreduce_transport_name(expected), ops.wire);
                    }
                }
            }
        }
    }
    std::printf("tp_allreduce_policy: %d cases, %d mismatches\n", cases, mismatches);
    return failures ? 1 : 0;
}
