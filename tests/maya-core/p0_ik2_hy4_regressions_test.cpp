// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
//
// Focused regression tests for real-weight blockers P0-1, P0-2, and P0-3:
//   1. P0-1: ExpertWorkerPool::parallel_for tight-loop concurrency stress (verifies
//      no stack BatchState use-after-free when active_workers reaches 0).
//   2. P0-2: q4::serve_loop native speculative dispatch via backend::has_native_spec()
//      when bi.mtp == false and opt.draft.mtp == true (verifies prop > 0, acc > 0).
//   3. P0-3a: gguf_model_file::open() automatic discovery of sibling
//      *-engram-NNNNN-of-MMMMM.gguf shards without symlinks.
//   4. P0-3b: DFly2Loader::load() deriving omitted key_length_mla, value_length_mla,
//      and logit_correction_intermediate_size from tensor shapes.
//   5. P0-3c: hy_v4_flash auto-discovery and application of sibling
//      *-engram-scales.bf16 (matching explicit HY4_ENGRAM_SCALES=<path> and differing
//      from HY4_ENGRAM_SCALES=0 when row scales interact with eg_eps).

#include "q4_backend.h"
#include "q4_fake_backend.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_serve.h"
#include "src/draft/external_drafter.h"
#include "src/exec/cpu_model.h"
#include "src/exec/expert_pool.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_p0_ik2_hy4_regressions FAIL: " + msg);
}

uint64_t fnv1a(const std::string &s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

double unit_of(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x517cc1b727220a95ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

struct TensorDef {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t type = q4::T_F32) {
    TensorDef t;
    t.name = name;
    t.ne = ne;
    t.type = type;
    const uint64_t seed = fnv1a(name);
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    std::vector<float> vals(static_cast<size_t>(n));
    const double in = static_cast<double>(ne[0] > 0 ? ne[0] : 1);
    const bool is_norm = name.find("norm") != std::string::npos;
    for (int64_t i = 0; i < n; ++i) {
        const double u = unit_of(seed, static_cast<size_t>(i));
        if (is_norm) {
            vals[static_cast<size_t>(i)] = static_cast<float>(1.0 + 0.03 * u);
        } else if (ne.size() == 1) {
            vals[static_cast<size_t>(i)] = static_cast<float>(0.08 * u);
        } else {
            vals[static_cast<size_t>(i)] = static_cast<float>(0.35 / std::sqrt(in) * u);
        }
    }
    if (type == q4::T_F32) {
        t.bytes.resize(static_cast<size_t>(n) * 4u);
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    } else {
        const q4::type_info *ti = q4::get_type_info(type);
        require(ti != nullptr && ti->block > 0, "valid quant type");
        const int64_t row_w = ne[0];
        require(row_w % ti->block == 0, "row aligned to quant block");
        const int64_t nrows = n / row_w;
        const size_t rb = static_cast<size_t>((row_w / ti->block) * ti->bytes);
        t.bytes.resize(static_cast<size_t>(nrows) * rb);
        for (int64_t r = 0; r < nrows; ++r) {
            q4::quantize_row(type, vals.data() + static_cast<size_t>(r * row_w),
                             t.bytes.data() + static_cast<size_t>(r) * rb, row_w);
        }
    }
    return t;
}

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t count = 0;

    void put_u16(uint16_t v) {
        bytes.push_back(static_cast<uint8_t>(v & 0xffu));
        bytes.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
    }
    void put_u32(uint32_t v) {
        for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_u64(uint64_t v) {
        for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    }
    void put_str(const std::string &s) {
        put_u64(s.size());
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
    void u16(const std::string &k, uint16_t v) { put_str(k); put_u32(2u); put_u16(v); ++count; }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4u); put_u32(v); ++count; }
    void i32(const std::string &k, int32_t v) { put_str(k); put_u32(5u); put_u32(static_cast<uint32_t>(v)); ++count; }
    void f32(const std::string &k, float v) {
        put_str(k);
        put_u32(6u);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        put_u32(u);
        ++count;
    }
    void bool_val(const std::string &k, bool v) { put_str(k); put_u32(7u); bytes.push_back(v ? 1u : 0u); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8u); put_str(v); ++count; }
    void u32_array(const std::string &k, const std::vector<uint32_t> &vals) {
        put_str(k); put_u32(9u); put_u32(4u); put_u64(vals.size());
        for (uint32_t v : vals) put_u32(v);
        ++count;
    }
    void i32_array(const std::string &k, const std::vector<int32_t> &vals) {
        put_str(k); put_u32(9u); put_u32(5u); put_u64(vals.size());
        for (int32_t v : vals) put_u32(static_cast<uint32_t>(v));
        ++count;
    }
    void u64_array(const std::string &k, const std::vector<uint64_t> &vals) {
        put_str(k); put_u32(9u); put_u32(10u); put_u64(vals.size());
        for (uint64_t v : vals) put_u64(v);
        ++count;
    }
    void f32_array(const std::string &k, const std::vector<float> &vals) {
        put_str(k); put_u32(9u); put_u32(6u); put_u64(vals.size());
        for (float v : vals) {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            put_u32(u);
        }
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &vals) {
        put_str(k); put_u32(9u); put_u32(7u); put_u64(vals.size());
        for (uint8_t v : vals) bytes.push_back(v ? 1u : 0u);
        ++count;
    }
};

void write_gguf(const std::string &path, const KvWriter &kv, const std::vector<TensorDef> &tensors) {
    std::vector<uint8_t> buf;
    auto push_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); };
    auto push_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) buf.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu)); };
    auto push_str = [&](const std::string &s) { push_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); };
    const char magic[4] = {'G', 'G', 'U', 'F'};
    buf.insert(buf.end(), magic, magic + 4);
    push_u32(3u);
    push_u64(tensors.size());
    push_u64(kv.count);
    buf.insert(buf.end(), kv.bytes.begin(), kv.bytes.end());
    uint64_t offset = 0;
    for (const auto &t : tensors) {
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(static_cast<uint64_t>(d));
        push_u32(t.type);
        push_u64(offset);
        offset = (offset + t.bytes.size() + 31ull) & ~31ull;
    }
    while ((buf.size() & 31u) != 0) buf.push_back(0);
    for (const auto &t : tensors) {
        buf.insert(buf.end(), t.bytes.begin(), t.bytes.end());
        while ((buf.size() & 31u) != 0) buf.push_back(0);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "open gguf for write: " + path);
    f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    require(static_cast<bool>(f), "write gguf: " + path);
}

// 1. P0-1: Tight concurrency stress test on ExpertWorkerPool::parallel_for().
void test_expert_worker_pool_stress() {
    maya::exec::ExpertWorkerPool pool(8);
    constexpr size_t kIters = 1500;
    constexpr size_t kElems = 64;
    std::vector<uint64_t> accum(kElems, 0);
    for (size_t it = 0; it < kIters; ++it) {
        std::atomic<uint64_t> sum{0};
        pool.parallel_for(
            kElems,
            [&](size_t lo, size_t hi) {
                uint64_t local = 0;
                for (size_t i = lo; i < hi; ++i) {
                    accum[i] += 1u;
                    local += (i + 1u);
                }
                sum.fetch_add(local, std::memory_order_relaxed);
            },
            /*min_chunk=*/4u);
        require(sum.load(std::memory_order_relaxed) == (kElems * (kElems + 1u)) / 2u,
                "ExpertWorkerPool parallel_for sum mismatch");
    }
    for (size_t i = 0; i < kElems; ++i) {
        require(accum[i] == kIters, "ExpertWorkerPool missed work element");
    }
    std::cout << "  PASS [P0-1] ExpertWorkerPool 8-thread stress (" << kIters << " tight batches)\n";
}

// 2. P0-2: q4_serve native speculative path (has_native_spec() == true, bi.mtp == false).
class FakeNativeSpecBackend final : public q4::backend {
public:
    FakeNativeSpecBackend() {
        info_.n_vocab = 64;
        info_.n_embd = 32;
        info_.n_ctx = 256;
        info_.n_seq_max = 4;
        info_.n_threads = 1;
        info_.mtp = false;  // Native DSpark does not set bi.mtp
    }
    const q4::backend_info &info() const override { return info_; }
    q4::backend_memory memory() const override { return {1024, 64, 4096}; }
    q4::backend_counters counters() const override { return {}; }
    int32_t seq_new() override {
        const int32_t id = next_seq_++;
        lens_.push_back(0);
        return id;
    }
    void seq_free(int32_t) override {}
    void seq_clear(int32_t seq) override { lens_[static_cast<size_t>(seq)] = 0; }
    void seq_copy(int32_t src, int32_t dst) override {
        lens_[static_cast<size_t>(dst)] = lens_[static_cast<size_t>(src)];
    }
    int64_t seq_len(int32_t seq) const override { return lens_[static_cast<size_t>(seq)]; }
    q4::append_result append(int32_t seq, const q4::seq_input &in, const q4::append_options &opt) override {
        lens_[static_cast<size_t>(seq)] += in.n;
        q4::append_result r{};
        r.n_done = in.n;
        if (opt.logits_out) {
            opt.logits_out->assign(info_.n_vocab, -10.0f);
            if (info_.n_vocab > 7) (*opt.logits_out)[7] = 10.0f;
        }
        return r;
    }
    q4::restore_point rp_take(int32_t seq) override {
        const int32_t id = next_rp_++;
        rp_lens_.push_back(lens_[static_cast<size_t>(seq)]);
        return {id, 64};
    }
    void rp_free(int32_t) override {}
    void seq_restore(int32_t seq, int32_t rp) override {
        lens_[static_cast<size_t>(seq)] = rp_lens_[static_cast<size_t>(rp)];
    }
    bool has_native_spec() const override { return true; }
    bool run_native_spec_greedy(int32_t seq, int32_t first_tok, int64_t max_new, const uint8_t *,
                                std::vector<int32_t> &out, std::string &stats_line) override {
        native_spec_calls_++;
        out.clear();
        for (int64_t i = 0; i < max_new; ++i) {
            out.push_back(static_cast<int32_t>((first_tok + i) % 60));
        }
        lens_[static_cast<size_t>(seq)] += std::max<int64_t>(0, max_new - 1);
        stats_line = "DP kept=5 offered=6 ds_kept=5 ds_offered=6 lk_kept=0 lk_offered=0 rounds=0";
        return true;
    }
    int native_spec_calls() const { return native_spec_calls_; }

private:
    q4::backend_info info_{};
    int32_t next_seq_ = 0;
    int32_t next_rp_ = 0;
    std::vector<int64_t> lens_;
    std::vector<int64_t> rp_lens_;
    int native_spec_calls_ = 0;
};

void test_serve_native_spec_dispatch() {
    FakeNativeSpecBackend be;
    require(be.has_native_spec(), "FakeNativeSpecBackend::has_native_spec() must be true");
    require(!be.info().mtp, "FakeNativeSpecBackend::info().mtp must be false");

    q4::serve_options so{};
    so.n_ctx = 256;
    so.spec = "dspark";
    so.draft.mtp = true;
    so.draft.lookup = false;
    so.draft.window = 8;

    q4test::pipe_in pin;
    q4test::pipe_out pout;
    std::istream in(&pin);
    std::ostream out(&pout);
    std::ostringstream log;
    int rc = -1;
    std::thread srv([&] {
        q4::serve_session sess(be, so, in, out, log);
        rc = sess.run();
    });

    q4test::pipe_out::line ln;
    bool got_ready = false;
    while (pout.next(ln, 5.0)) {
        if (ln.text.rfind("READY ", 0) == 0) { got_ready = true; break; }
    }
    require(got_ready, "serve_session did not emit READY");

    pin.write("GEN 8 temperature=0 1,2,3,4\n");
    std::string text;
    bool got_done = false;
    while (pout.next(ln, 5.0)) {
        text += ln.text + "\n";
        if (ln.text.rfind("DONE ", 0) == 0) { got_done = true; break; }
    }
    pin.write("QUIT\n");
    pin.close();
    srv.join();
    require(got_done, "serve_session did not emit DONE");
    require(rc == 0, "serve_session::run() returned non-zero");

    require(be.native_spec_calls() == 1,
            "q4_serve must invoke run_native_spec_greedy when has_native_spec() is true; out=" + text +
                " log=" + log.str());
    require(text.find("DP kept=5 offered=6") != std::string::npos,
            "q4_serve output missing native DSpark DP stats: " + text);
    require(text.find("DONE 8 ") != std::string::npos, "q4_serve did not emit 8 tokens: " + text);
    std::cout << "  PASS [P0-2] q4_serve native DSpark dispatch (has_native_spec=1, bi.mtp=0, DP kept=5 offered=6)\n";
}

// 3. P0-3a: gguf_model_file::open() sibling *-engram-NNNNN-of-MMMMM.gguf auto-discovery.
void test_engram_sibling_shard_discovery(const std::filesystem::path &tmp) {
    const auto dir = tmp / "hy4_shards";
    std::filesystem::create_directories(dir);
    const auto p1 = dir / "Hy4.1-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf";
    const auto p2 = dir / "Hy4.1-Flash-engram-00002-of-00002.gguf";

    KvWriter kv1;
    kv1.str("general.architecture", "hy_v4_flash");
    kv1.u16("split.no", 0);
    kv1.u16("split.count", 2);
    kv1.i32("split.tensors.count", 2);
    write_gguf(p1.string(), kv1, {make_tensor("token_embd.weight", {32, 16}, q4::T_F32)});

    KvWriter kv2;
    kv2.u16("split.no", 1);
    kv2.u16("split.count", 2);
    write_gguf(p2.string(), kv2, {make_tensor("per_layer_token_embd.weight", {32, 8}, q4::T_F32)});

    auto gf = q4::gguf_model_file::open(p1.string());
    require(gf->n_parts() == 2u, "expected 2 shards discovered automatically");
    require(gf->part_path(1u).find("Hy4.1-Flash-engram-00002-of-00002.gguf") != std::string::npos,
            "unexpected discovered part 2 path: " + gf->part_path(1u));
    require(gf->tensor("token_embd.weight") != nullptr, "missing part-1 tensor");
    require(gf->tensor("per_layer_token_embd.weight") != nullptr, "missing part-2 engram tensor");
    std::cout << "  PASS [P0-3a] sibling *-engram-00002-of-00002.gguf auto-discovery (0 symlinks)\n";
}

// 4. P0-3b: DFly2Loader::load() deriving omitted key_length_mla / value_length_mla / lc_intermediate.
void test_dfly2_omitted_mla_metadata(const std::filesystem::path &tmp) {
    const auto path = tmp / "Hy4.1-Flash-drafter-omitted.dfly2";
    constexpr uint32_t NL = 1, E = 32, F = 64, H = 4, QL = 16, KL = 16, KM = 24, VM = 20, R = 8, LCI = 48, V = 32;

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash_dfly");
    kv.str("general.type", "drafter");
    kv.str("general.name", "Hy4.1-Flash-DFly2-Test");
    kv.u32("hy_v4_flash_dfly.block_count", NL);
    kv.u32("hy_v4_flash_dfly.embedding_length", E);
    kv.u32("hy_v4_flash_dfly.feed_forward_length", F);
    kv.u32("hy_v4_flash_dfly.attention.head_count", H);
    kv.u32("hy_v4_flash_dfly.attention.q_lora_rank", QL);
    kv.u32("hy_v4_flash_dfly.attention.kv_lora_rank", KL);
    // Deliberately OMIT key_length_mla, value_length_mla, and logit_correction_intermediate_size!
    kv.f32("hy_v4_flash_dfly.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("hy_v4_flash_dfly.num_speculative_tokens", 5);
    kv.str("hy_v4_flash_dfly.mtp_fusion", "fuse012");
    kv.bool_val("hy_v4_flash_dfly.logit_correction", true);
    kv.u32("hy_v4_flash_dfly.logit_correction_rank", R);
    kv.u32("hy_v4_flash_dfly.logit_correction_num_slots", 5);
    kv.bool_val("hy_v4_flash_dfly.confidence_head", true);
    kv.bool_val("hy_v4_flash_dfly.confidence_head_with_lc", true);
    kv.i32_array("hy_v4_flash_dfly.target_kv_layers", {0});

    std::vector<TensorDef> ts;
    const std::string p = "model.dfly_layers.0.";
    const std::string a = p + "self_attn.";
    ts.push_back(make_tensor(p + "input_layernorm.weight", {E}));
    ts.push_back(make_tensor(p + "post_attention_layernorm.weight", {E}));
    ts.push_back(make_tensor(a + "post_proj_norm.weight", {E}));
    ts.push_back(make_tensor(a + "q_a_layernorm.weight", {QL}));
    ts.push_back(make_tensor(a + "kv_a_layernorm.weight", {KL}));
    ts.push_back(make_tensor(a + "learnable_sink_param", {H}));
    ts.push_back(make_tensor(a + "q_a_proj.weight", {E, QL}));
    ts.push_back(make_tensor(a + "q_b_proj.weight", {QL, H * KM}));
    ts.push_back(make_tensor(a + "kv_a_proj_with_mqa.weight", {E, KL + 8}));
    ts.push_back(make_tensor(a + "kv_b_proj.weight", {KL, H * (KM + VM)}));
    ts.push_back(make_tensor(a + "linear_gate.weight", {E, H * VM}));
    ts.push_back(make_tensor(a + "o_proj.weight", {H * VM, E}));
    ts.push_back(make_tensor(p + "mlp.gate_proj.weight", {E, F}));
    ts.push_back(make_tensor(p + "mlp.up_proj.weight", {E, F}));
    ts.push_back(make_tensor(p + "mlp.down_proj.weight", {F, E}));

    const std::string top = "model.dfly_layers.";
    ts.push_back(make_tensor(top + "final_norm.weight", {E}));
    ts.push_back(make_tensor(top + "mtp_fusion.eh_proj.weight", {2 * E, E}));
    ts.push_back(make_tensor(top + "mtp_fusion.enorm.weight", {E}));
    ts.push_back(make_tensor(top + "mtp_fusion.hnorm.weight", {E}));
    ts.push_back(make_tensor(top + "mtp_fusion.gate", {E}));
    ts.push_back(make_tensor(top + "mtp_fusion.gate1", {E}));
    ts.push_back(make_tensor(top + "mtp_fusion.gate2", {E}));
    ts.push_back(make_tensor(top + "logit_correction.hidden_norm.weight", {E}));
    ts.push_back(make_tensor(top + "logit_correction.embed_norm.weight", {E}));
    ts.push_back(make_tensor(top + "logit_correction.gate_proj.weight", {2 * E, LCI}));
    ts.push_back(make_tensor(top + "logit_correction.up_proj.weight", {2 * E, LCI}));
    ts.push_back(make_tensor(top + "logit_correction.down_proj.weight", {LCI, R}));
    ts.push_back(make_tensor(top + "logit_correction.out_proj.weight", {R, V}));
    ts.push_back(make_tensor(top + "logit_correction.slot_scale", {5}));
    ts.push_back(make_tensor(top + "confidence_head.proj.weight", {E + R, 1}));
    ts.push_back(make_tensor(top + "confidence_head.proj.bias", {1}));

    write_gguf(path.string(), kv, ts);

    auto loader = maya::draft::DFly2Loader::load(path.string());
    require(loader->spec().key_length_mla == KM, "derived key_length_mla mismatch");
    require(loader->spec().value_length_mla == VM, "derived value_length_mla mismatch");
    require(loader->spec().logit_correction_intermediate == LCI, "derived logit_correction_intermediate mismatch");
    require(loader->spec().n_vocab == V, "derived n_vocab mismatch");
    std::cout << "  PASS [P0-3b] DFly2Loader derived omitted key_length_mla=" << KM
              << " value_length_mla=" << VM << " lc_intermediate=" << LCI << "\n";
}

// 5. P0-3c: hy_v4_flash auto-discovery and application of sibling *-engram-scales.bf16.
void test_hy4_engram_scales_loading(const std::filesystem::path &tmp) {
    const auto dir = tmp / "hy4_scales";
    std::filesystem::create_directories(dir);
    const auto model_p = dir / "Hy4.1-Flash-Mini-00001-of-00002.gguf";
    const auto eg_p    = dir / "Hy4.1-Flash-engram-00002-of-00002.gguf";
    const auto sc_p    = dir / "Hy4.1-Flash-engram-scales.bf16";

    constexpr uint32_t NL = 2, E = 32, V = 32, NFF = 32, NE = 4, NEU = 2, FFE = 32, NLAT = 32;
    constexpr uint32_t QR = 32, KL = 32, KM = 32, VM = 32, R = 8, NOPE = KM - R, KR = KL + R;
    constexpr uint32_t IH = 2, ID = 16, TOPK = 4, KP = 2, HC = 4;
    constexpr uint32_t EG_NGRAM = 3, EG_HEADS = 2, EG_COLS = (EG_NGRAM - 1) * EG_HEADS, EG_DIM = 32, EG_ROWS = 128;

    KvWriter kv1;
    kv1.str("general.architecture", "hy_v4_flash");
    kv1.u16("split.no", 0);
    kv1.u16("split.count", 2);
    kv1.u32("hy_v4_flash.block_count", NL);
    kv1.u32("hy_v4_flash.context_length", 256);
    kv1.u32("hy_v4_flash.embedding_length", E);
    kv1.u32("hy_v4_flash.vocab_size", V);
    kv1.u32("hy_v4_flash.feed_forward_length", NFF);
    kv1.u32("hy_v4_flash.leading_dense_block_count", 1);
    kv1.u32("hy_v4_flash.expert_count", NE);
    kv1.u32("hy_v4_flash.expert_used_count", NEU);
    kv1.u32("hy_v4_flash.expert_feed_forward_length", FFE);
    kv1.u32("hy_v4_flash.expert_shared_count", 1);
    kv1.u32("hy_v4_flash.expert_latent_length", NLAT);
    kv1.f32("hy_v4_flash.expert_weights_scale", 1.0f);
    kv1.bool_val("hy_v4_flash.expert_weights_norm", true);
    kv1.u32("hy_v4_flash.expert_gating_func", 2);
    kv1.f32_array("hy_v4_flash.swiglu_clamp_exp", {10.0f, 10.0f});
    kv1.f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    kv1.u32("hy_v4_flash.attention.q_lora_rank", QR);
    kv1.u32("hy_v4_flash.attention.kv_lora_rank", KL);
    kv1.u32("hy_v4_flash.attention.key_length_mla", KM);
    kv1.u32("hy_v4_flash.attention.value_length_mla", VM);
    kv1.u32("hy_v4_flash.rope.dimension_count", R);
    kv1.f32("hy_v4_flash.rope.freq_base", 10000000.0f);
    kv1.f32("hy_v4_flash.rope.freq_base_swa", 10000.0f);
    kv1.u32_array("hy_v4_flash.attention.head_count", {2, 2});
    kv1.u32("hy_v4_flash.attention.head_count_kv", 1);
    kv1.bool_array("hy_v4_flash.attention.sliding_window_pattern", {0, 0});
    kv1.bool_array("hy_v4_flash.attention.indexer.types", {1, 1});
    kv1.u32("hy_v4_flash.attention.indexer.head_count", IH);
    kv1.u32("hy_v4_flash.attention.indexer.key_length", ID);
    kv1.u32("hy_v4_flash.attention.indexer.top_k", TOPK);
    kv1.u32("hy_v4_flash.attention.indexer.kpool", KP);
    kv1.bool_val("hy_v4_flash.attention.indexer.kpool_select_tail", true);
    kv1.u32("hy_v4_flash.hyper_connection.count", HC);
    kv1.f32("hy_v4_flash.hyper_connection.epsilon", 1e-6f);
    kv1.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);
    kv1.f32("hy_v4_flash.engram_eps", 0.05f);  // Large eps so row scales visibly change RMSNorm output!
    kv1.i32_array("hy_v4_flash.ple.layers", {1});
    kv1.u32("hy_v4_flash.ple.ngram_size", EG_NGRAM);
    kv1.u32("hy_v4_flash.ple.heads_per_ngram", EG_HEADS);
    kv1.u32("hy_v4_flash.embedding_length_per_layer_input", EG_DIM);
    kv1.u64_array("hy_v4_flash.ple.layer_multipliers", {1315423911ull, 2654435761ull, 2246822519ull});
    kv1.u64_array("hy_v4_flash.ple.head_vocab_sizes", {29ull, 31ull, 29ull, 31ull});
    kv1.u64_array("hy_v4_flash.ple.head_offsets", {0ull, 32ull, 64ull, 96ull});
    std::vector<int32_t> tm(V);
    for (uint32_t i = 0; i < V; ++i) tm[i] = static_cast<int32_t>(i);
    kv1.i32_array("hy_v4_flash.engram.token_map", tm);
    kv1.u32("hy_v4_flash.engram.pad_token_id", 0);

    std::vector<TensorDef> ts1;
    ts1.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_F32));
    ts1.push_back(make_tensor("output.weight", {E, V}, q4::T_F32));
    ts1.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts1.push_back(make_tensor("output_hc_fn.weight", {HC * E, HC}, q4::T_F32));
    ts1.push_back(make_tensor("output_hc_base.weight", {HC}, q4::T_F32));
    ts1.push_back(make_tensor("output_hc_scale.weight", {1}, q4::T_F32));
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t Hl = 2;
        ts1.push_back(make_tensor(p + "hc_attn_fn.weight", {HC * E, 2 * HC}, q4::T_F32));
        ts1.push_back(make_tensor(p + "hc_attn_base.weight", {2 * HC}, q4::T_F32));
        ts1.push_back(make_tensor(p + "hc_attn_scale.weight", {2}, q4::T_F32));
        ts1.push_back(make_tensor(p + "attn_norm.weight", {E}, q4::T_F32));
        ts1.push_back(make_tensor(p + "post_attention_norm.weight", {E}, q4::T_F32));
        ts1.push_back(make_tensor(p + "hc_ffn_fn.weight", {HC * E, 2 * HC}, q4::T_F32));
        ts1.push_back(make_tensor(p + "hc_ffn_base.weight", {2 * HC}, q4::T_F32));
        ts1.push_back(make_tensor(p + "hc_ffn_scale.weight", {2}, q4::T_F32));
        ts1.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        ts1.push_back(make_tensor(p + "post_ffw_norm.weight", {E}, q4::T_F32));
        ts1.push_back(make_tensor(p + "attn_q_a.weight", {E, QR}, q4::T_F32));
        ts1.push_back(make_tensor(p + "attn_q_a_norm.weight", {QR}, q4::T_F32));
        ts1.push_back(make_tensor(p + "attn_q_b.weight", {QR, Hl * KM}, q4::T_F32));
        ts1.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {E, KR}, q4::T_F32));
        ts1.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KL}, q4::T_F32));
        ts1.push_back(make_tensor(p + "attn_k_b.weight", {NOPE, KL, Hl}, q4::T_F32));
        ts1.push_back(make_tensor(p + "attn_v_b.weight", {KL, VM, Hl}, q4::T_F32));
        ts1.push_back(make_tensor(p + "attn_gate.weight", {E, Hl * VM}, q4::T_F32));
        ts1.push_back(make_tensor(p + "attn_sinks.weight", {Hl}, q4::T_F32));
        ts1.push_back(make_tensor(p + "attn_output.weight", {Hl * VM, E}, q4::T_F32));
        ts1.push_back(make_tensor(p + "indexer.attn_k.weight", {E, ID}, q4::T_F32));
        ts1.push_back(make_tensor(p + "indexer.k_norm.weight", {ID}, q4::T_F32));
        ts1.push_back(make_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}, q4::T_F32));
        ts1.push_back(make_tensor(p + "indexer.proj.weight", {E, IH}, q4::T_F32));
        ts1.push_back(make_tensor(p + "indexer_compressor_value.weight", {ID, ID}, q4::T_F32));
        ts1.push_back(make_tensor(p + "indexer_compressor_gate.weight", {ID, ID}, q4::T_F32));
        ts1.push_back(make_tensor(p + "indexer_compressor_ape.weight", {ID, KP}, q4::T_F32));
        ts1.push_back(make_tensor(p + "indexer_compressor_norm.weight", {ID}, q4::T_F32));
        if (il == 1) {
            ts1.push_back(make_tensor(p + "engram_kv.weight", {EG_COLS * EG_DIM, (HC + 1) * E}, q4::T_F32));
            ts1.push_back(make_tensor(p + "engram_kv_b.weight", {E, HC + 1}, q4::T_F32));
            ts1.push_back(make_tensor(p + "engram_gate.weight", {E, HC}, q4::T_F32));
            ts1.push_back(make_tensor(p + "engram_lookup_norm.weight", {EG_DIM, EG_COLS}, q4::T_F32));
            ts1.push_back(make_tensor(p + "engram_hc_scale.weight", {E, HC}, q4::T_F32));
            ts1.push_back(make_tensor(p + "engram_pre_gamma.weight", {E}, q4::T_F32));
        }
        if (il == 0) {
            ts1.push_back(make_tensor(p + "ffn_gate.weight", {E, NFF}, q4::T_F32));
            ts1.push_back(make_tensor(p + "ffn_up.weight", {E, NFF}, q4::T_F32));
            ts1.push_back(make_tensor(p + "ffn_down.weight", {NFF, E}, q4::T_F32));
        } else {
            ts1.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
            ts1.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
            ts1.push_back(make_tensor(p + "ffn_routed_down.weight", {E, NLAT}, q4::T_F32));
            ts1.push_back(make_tensor(p + "ffn_routed_up.weight", {NLAT, E}, q4::T_F32));
            ts1.push_back(make_tensor(p + "ffn_gate_exps.weight", {NLAT, FFE, NE}, q4::T_F32));
            ts1.push_back(make_tensor(p + "ffn_up_exps.weight", {NLAT, FFE, NE}, q4::T_F32));
            ts1.push_back(make_tensor(p + "ffn_down_exps.weight", {FFE, NLAT, NE}, q4::T_F32));
            ts1.push_back(make_tensor(p + "ffn_gate_shexp.weight", {E, FFE}, q4::T_F32));
            ts1.push_back(make_tensor(p + "ffn_up_shexp.weight", {E, FFE}, q4::T_F32));
            ts1.push_back(make_tensor(p + "ffn_down_shexp.weight", {FFE, E}, q4::T_F32));
        }
    }
    kv1.i32("split.tensors.count", static_cast<int32_t>(ts1.size() + 1u));
    write_gguf(model_p.string(), kv1, ts1);

    KvWriter kv2;
    kv2.u16("split.no", 1);
    kv2.u16("split.count", 2);
    TensorDef pt;
    pt.name = "per_layer_token_embd.weight";
    pt.ne = {EG_DIM, EG_ROWS};
    pt.type = q4::T_F8_E4M3;
    pt.bytes.resize(static_cast<size_t>(EG_DIM) * EG_ROWS);
    for (size_t i = 0; i < pt.bytes.size(); ++i) {
        pt.bytes[i] = q4::fp32_to_e4m3(static_cast<float>(0.8 * unit_of(0x4547ull, i)));
    }
    write_gguf(eg_p.string(), kv2, {pt});

    // Write sibling BF16 row scales with small non-uniform scales (0.01..0.05) so eg_eps=0.05 visibly changes output.
    {
        std::vector<uint16_t> bf(EG_ROWS);
        for (uint32_t r = 0; r < EG_ROWS; ++r) {
            const float sc = 0.01f + 0.04f * static_cast<float>((r % 7u)) / 6.0f;
            bf[r] = f32_to_bf16(sc);
        }
        std::ofstream sf(sc_p.string(), std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(sf), "write engram scales bf16");
        sf.write(reinterpret_cast<const char *>(bf.data()), static_cast<std::streamsize>(bf.size() * 2u));
    }

    maya::loader::Paths paths{};
    auto reg = maya::loader::builtin_registry(paths);
    auto src = maya::loader::gguf_source::open(model_p.string());
    auto files = maya::loader::make_model_files(*src);
    maya_file_view view{};
    view.struct_size = sizeof view;
    view.format = "gguf";
    view.architecture = src->architecture().c_str();
    const auto &mod = reg.select(view);
    auto inst = maya::loader::create(mod, nullptr, &files->files);
    auto geom = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, files->files.n_layer);
    require(binder.bind(mod, inst.get(), geom) == 0, "bind hy4 module: " + binder.error());

    auto run_with_env = [&](const char *val) -> std::vector<float> {
#if defined(_WIN32)
        _putenv_s("HY4_ENGRAM_SCALES", val ? val : "");
#else
        if (val) setenv("HY4_ENGRAM_SCALES", val, 1);
        else unsetenv("HY4_ENGRAM_SCALES");
#endif
        maya::e2e::cpu_model cm(mod, inst.get(), *src, binder, files->files.n_layer, geom);
        const uint32_t toks[3] = {1, 2, 3};
        return cm.forward(toks, 3);
    };

    const auto log_auto = run_with_env(nullptr);
    const auto log_expl = run_with_env(sc_p.string().c_str());
    const auto log_off  = run_with_env("0");
#if !defined(_WIN32)
    unsetenv("HY4_ENGRAM_SCALES");
#endif

    float diff_auto_expl = 0.0f;
    float diff_auto_off  = 0.0f;
    for (size_t i = 0; i < log_auto.size(); ++i) {
        diff_auto_expl = std::max(diff_auto_expl, std::fabs(log_auto[i] - log_expl[i]));
        diff_auto_off  = std::max(diff_auto_off, std::fabs(log_auto[i] - log_off[i]));
    }
    require(diff_auto_expl == 0.0f, "auto-discovered scales must match explicit HY4_ENGRAM_SCALES=<path>");
    require(diff_auto_off > 1e-4f, "engram scales must measurably affect logits vs HY4_ENGRAM_SCALES=0");
    std::cout << "  PASS [P0-3c] hy4 sibling *-engram-scales.bf16 auto-load (diff_auto_expl=0, diff_vs_off="
              << diff_auto_off << ")\n";
}

}  // namespace

int main() {
    const auto tmp = std::filesystem::temp_directory_path() / "maya_p0_ik2_hy4_regressions";
    try {
        std::filesystem::remove_all(tmp);
        std::filesystem::create_directories(tmp);
        std::cout << "q4_test_p0_ik2_hy4_regressions:\n";
        test_expert_worker_pool_stress();
        test_serve_native_spec_dispatch();
        test_engram_sibling_shard_discovery(tmp);
        test_dfly2_omitted_mla_metadata(tmp);
        test_hy4_engram_scales_loading(tmp);
        std::filesystem::remove_all(tmp);
        std::cout << "q4_test_p0_ik2_hy4_regressions: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        std::error_code ec;
        std::filesystem::remove_all(tmp, ec);
        return 1;
    }
}
