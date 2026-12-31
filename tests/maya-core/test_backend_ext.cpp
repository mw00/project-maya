// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/core_blocks.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_dev_hcfast.h"
#include "q4_dev_mm_multi.h"
#include "gpu/q4a_attn.h"
#include "gpu/q4a_head.h"
#include "gpu/q4a_ple.h"
#include "gpu/q4a_selftest.h"
#include "src/backend/client.h"
#include "src/backend/provider.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(std::string("backend extension test failed: ") + what);
}

template<class F>
void refuses(F action) {
    try {
        action();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected backend extension refusal");
}

struct TestDev : q4_dev_ops {
    int n_devices() const override { return 1; }
    q4_dev_info info(int dev) const override {
        if (dev != 0) throw q4::error("bad test device");
        q4_dev_info d{};
        d.name = "host";
        d.backend = "emu";
        d.arch = "emu32";
        d.mem_total = d.mem_free = d.max_alloc = 1ull << 30;
        return d;
    }
    void * alloc(int, size_t n, q4_mem) override { return std::calloc(1, n); }
    void release(int, void * p, q4_mem) override { std::free(p); }
    void copy(const q4_launch &, void * dst, const void * src, size_t n) override { std::memmove(dst, src, n); }
    void copy_peer(int, void * dst, int, const void * src, size_t n) override { std::memmove(dst, src, n); }
    void fill(const q4_launch &, void * dst, int b, size_t n) override { std::memset(dst, b, n); }
    int event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override {}
    int graph_end(const q4_launch &) override { return 1; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}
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
};

struct FastDev : TestDev {
    int norm_calls = 0;
    int swa_calls = 0;
    void norm_rope_ext(const q4_launch &, const maya_norm_rope_desc & a) override {
        ++norm_calls;
        if (maya_core_ref_norm_rope(&a) != 0) throw q4::error("fast norm refused");
    }
    void swa_ext(const q4_launch &, const maya_swa_desc & a) override {
        ++swa_calls;
        if (maya_core_ref_swa(&a) != 0) throw q4::error("fast swa refused");
    }
};

FastDev *last_fast = nullptr;

std::vector<q4_dev_info> probe_basic() { return {TestDev().info(0)}; }
q4_dev_ops * open_basic(const std::vector<int> &, bool) { return new TestDev(); }
std::vector<q4_dev_info> probe_fast() { return {FastDev().info(0)}; }
q4_dev_ops * open_fast(const std::vector<int> &, bool) {
    last_fast = new FastDev();
    return last_fast;
}

maya_norm_rope_desc norm_desc(std::vector<float> & x, std::vector<float> & out) {
    maya_norm_rope_desc d{};
    d.struct_size = sizeof d;
    d.layer = 0;
    d.rows = 1;
    d.cols = static_cast<uint32_t>(x.size());
    d.norm_kind = MAYA_NORM_RMS;
    d.eps = 1e-6f;
    d.x = x.data();
    d.out = out.data();
    return d;
}

void table_checks() {
    auto basic = maya::backend::describe<TestDev, probe_basic, open_basic>();
    q4::validate_backend(&basic);
    require(!basic.norm_rope_ext && !basic.epilogue_ext && !basic.kda_ext && !basic.mla_ext && !basic.msa_ext &&
                !basic.swa_ext && !basic.hc_stream_ext && !basic.kv_step_ext,
            "basic device leaves extension entries null");
    require(basic.struct_size == sizeof(maya_backend_ops_v1), "table keeps full size");

    auto fast = maya::backend::describe<FastDev, probe_fast, open_fast>();
    q4::validate_backend(&fast);
    require(fast.norm_rope_ext && fast.swa_ext, "override populates nullable entry");
    require(!fast.epilogue_ext && !fast.kda_ext && !fast.mla_ext && !fast.msa_ext && !fast.hc_stream_ext &&
                !fast.kv_step_ext,
            "other entries stay null");

    // Base device run through the direct virtual canonical fallback.
    TestDev dev;
    std::vector<float> x = {1.0f, 2.0f, -1.0f, 0.5f}, out(4);
    auto nd = norm_desc(x, out);
    q4_launch l{};
    dev.norm_rope_ext(l, nd);
    require(maya_core_ref_norm_rope(&nd) == 0, "reference norm");
    // Recompute independently: RMSNorm of x.
    double sq = 0;
    for (float v : x) sq += static_cast<double>(v) * v;
    const double inv = 1.0 / std::sqrt(sq / 4 + 1e-6);
    for (size_t i = 0; i < x.size(); ++i) require(std::fabs(out[i] - x[i] * inv) < 1e-5f, "fallback norm value");
    auto bad = norm_desc(x, out);
    bad.eps = 0.0f;
    refuses([&] { dev.norm_rope_ext(l, bad); });

    // Client with a pack table whose extension entries are null: canonical CPU fallback.
    auto client = q4::open_backend(&basic, {});
    require(client->fast_entries(0) == "none", "no fast entries");
    out.assign(4, 0.0f);
    nd = norm_desc(x, out);
    client->norm_rope_ext(l, nd);
    for (size_t i = 0; i < x.size(); ++i) require(std::fabs(out[i] - x[i] * inv) < 1e-5f, "client fallback norm");
    std::vector<float> a = {2.0f}, ao(1, 0.0f);
    maya_epilogue_desc ed{};
    ed.struct_size = sizeof ed;
    ed.layer = 0;
    ed.rows = 1;
    ed.cols = 1;
    ed.variant = MAYA_EPI_SCALE;
    ed.scale = 3.0f;
    ed.a = a.data();
    ed.out = ao.data();
    client->epilogue_ext(l, ed);
    require(ao[0] == 6.0f, "client fallback epilogue");
    std::vector<float> ks(1, 1.0f);
    maya_kv_step_desc kd{};
    kd.struct_size = sizeof kd;
    kd.layer = 0;
    kd.op = 2;
    kd.values = 1;
    kd.src = ks.data();
    kd.dst = ao.data();
    refuses([&] { client->kv_step_ext(l, kd); });

    // Client with a pack providing norm_rope and swa: calls reach the pack.
    auto fast_client = q4::open_backend(&fast, {});
    const std::string names = fast_client->fast_entries(0);
    require(names.find("norm_rope_ext") != std::string::npos && names.find("swa_ext") != std::string::npos,
            "provided fast entries listed");
    require(names.find("epilogue_ext") == std::string::npos, "absent fast entries not listed");
    out.assign(4, 0.0f);
    nd = norm_desc(x, out);
    fast_client->norm_rope_ext(l, nd);
    require(last_fast && last_fast->norm_calls == 1, "pack fast path called");
    require(std::fabs(out[0] - x[0] * inv) < 1e-5f, "pack fast path result");
    // An unprovided family falls back for the same client.
    ao[0] = 0.0f;
    fast_client->epilogue_ext(l, ed);
    require(ao[0] == 6.0f, "mixed client fallback");

    std::vector<float> sqv = {1.0f}, sv(1), sout(1);
    maya_swa_desc sw{};
    sw.struct_size = sizeof sw;
    sw.layer = 0;
    sw.tokens = 1;
    sw.n_head = 1;
    sw.n_kv_head = 1;
    sw.head_dim = 1;
    sw.window = 1;
    sw.causal = 1;
    sw.scale = 1.0f;
    sw.q = sqv.data();
    sw.k = sqv.data();
    sw.v = sv.data();
    sw.out = sout.data();
    fast_client->swa_ext(l, sw);
    require(last_fast->swa_calls == 1 && sout[0] == sv[0], "pack swa called");
    fast_client.reset();
    require(last_fast != nullptr, "fast device kept");
}
}  // namespace

int main() {
    try {
        table_checks();
        std::cout << "Backend extension checks passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
