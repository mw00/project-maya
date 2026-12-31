// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Live GPU (CUDA & HIP) regression test for Phase 6 Hotfix 3:
//   1. Direct GPU ops->moe_down (q4k_moevf_down_q4_0_fast_body & q4k_moevf_body) at T=1 vs
//      T=9, 12, 16 with Expert 0 VRAM-resident and masked -1 slots carrying poisoned stale
//      activations (verifies zero clamping to Expert 0 and exact T=1 vs T=9..16 parity).
//   2. Full synthetic Hy4.1 T_Q4_0 gpu_model with partial VRAM residency (Expert 0 in VRAM,
//      remaining routed experts on CpuRamExpertLane via MAYA_Q4_GPU_EXPERTS_VRAM=35),
//      comparing T=1 sequential decode vs T=12 and T=16 verify windows (forward_all with
//      verify_window=true) for exact greedy argmax and logit parity.

#include "gpu/q4a_moe.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_model.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("P6-HF3 GPU FAIL: " + msg);
}

void set_env_var(const char *name, const char *val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string name;
    bool        had_prev = false;
    std::string prev;
    ScopedEnv(const char *n, const char *val) : name(n) {
        if (const char *old = std::getenv(n)) {
            had_prev = true;
            prev     = old;
        }
        set_env_var(n, val);
    }
    ~ScopedEnv() {
        if (had_prev) set_env_var(name.c_str(), prev.c_str());
        else set_env_var(name.c_str(), nullptr);
    }
};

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

double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

uint32_t argmax_row(const float *p, size_t n) {
    uint32_t best = 0u;
    float mx = p[0];
    for (size_t i = 1; i < n; ++i) {
        if (p[i] > mx) {
            mx   = p[i];
            best = static_cast<uint32_t>(i);
        }
    }
    return best;
}

// Test G1: Direct GPU ops->moe_down masked -1 slot parity (q4k_moevf_down_q4_0_fast_body & q4k_moevf_body).
void test_gpu_moevf_masked_slot_parity(const maya_backend_ops_v1 *ops_tbl, int dev) {
    q4::gpu_backend_options gopt{};
    gopt.devices    = {dev};
    gopt.repeatable = false;
    auto ops = q4::open_backend(ops_tbl, gopt);

    constexpr int32_t kNE = 8, kK = 8, kIn = 256, kOut = 256;
    const size_t rb  = q4::row_bytes(q4::T_Q4_0, kIn);
    const size_t est = static_cast<size_t>(kOut) * rb;
    std::vector<uint8_t> h_w(static_cast<size_t>(kNE) * est);
    for (int32_t e = 0; e < kNE; ++e) {
        for (int32_t r = 0; r < kOut; ++r) {
            std::vector<float> row(static_cast<size_t>(kIn));
            for (int32_t c = 0; c < kIn; ++c) {
                row[static_cast<size_t>(c)] =
                    static_cast<float>(0.45 * unit_of(0x5060u + static_cast<uint64_t>(e * 997 + r), static_cast<size_t>(c)));
            }
            q4::quantize_row(q4::T_Q4_0, row.data(),
                             h_w.data() + static_cast<size_t>(e) * est + static_cast<size_t>(r) * rb, kIn);
        }
    }

    q4_launch l{};
    l.dev = 0;
    void *d_w = ops->alloc(0, h_w.size(), q4_mem::device);
    ops->copy(l, d_w, h_w.data(), h_w.size());
    ops->reserve_fast(0, 8u << 20);

    q4_wdesc wd{};
    wd.data          = static_cast<const uint8_t *>(d_w);
    wd.type          = q4::T_Q4_0;
    wd.n_in          = kIn;
    wd.n_out         = kOut;
    wd.row_bytes     = rb;
    wd.expert_stride = est;
    wd.scale         = 1.0f;

    const int32_t test_ts[] = {9, 12, 16};
    for (int32_t T : test_ts) {
        std::vector<int32_t> h_sel(static_cast<size_t>(T * kK));
        std::vector<float>   h_wts(static_cast<size_t>(T * kK));
        std::vector<float>   h_act(static_cast<size_t>(T * kK * kIn));
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t j = 0; j < kK; ++j) {
                const bool masked = ((t + j) % 2) != 0;
                h_sel[static_cast<size_t>(t * kK + j)] = masked ? -1 : ((t + j) % kNE);
                h_wts[static_cast<size_t>(t * kK + j)] = 0.2f * static_cast<float>((j % 4) + 1);
                for (int32_t c = 0; c < kIn; ++c) {
                    // Poison masked slots with huge stale values; any clamp to Expert 0 explodes error by >1000!
                    h_act[static_cast<size_t>((t * kK + j) * kIn + c)] =
                        masked ? 1234.5f
                               : static_cast<float>(0.35 * unit_of(0x7000u + static_cast<uint64_t>(t * 31 + j), static_cast<size_t>(c)));
                }
            }
        }

        void *d_act  = ops->alloc(0, h_act.size() * sizeof(float), q4_mem::device);
        void *d_sel  = ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device);
        void *d_wts  = ops->alloc(0, h_wts.size() * sizeof(float), q4_mem::device);
        void *d_lane = ops->alloc(0, static_cast<size_t>(T * kK * kOut) * sizeof(float), q4_mem::device);
        void *d_sh   = ops->alloc(0, static_cast<size_t>(T * kOut) * sizeof(float), q4_mem::device);
        void *d_out1 = ops->alloc(0, static_cast<size_t>(kOut) * sizeof(float), q4_mem::device);
        void *d_outb = ops->alloc(0, static_cast<size_t>(T * kOut) * sizeof(float), q4_mem::device);

        ops->copy(l, d_act, h_act.data(), h_act.size() * sizeof(float));
        ops->copy(l, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));
        ops->copy(l, d_wts, h_wts.data(), h_wts.size() * sizeof(float));
        ops->fill(l, d_lane, 0, static_cast<size_t>(T * kK * kOut) * sizeof(float));
        ops->fill(l, d_sh, 0, static_cast<size_t>(T * kOut) * sizeof(float));

        q4_launch l_fast = l;
        l_fast.mode.fast          = 1;
        l_fast.mode.any_fast      = 1;
        l_fast.mode.verify_window = 1;
        l_fast.mode.fast_cls      = q4fast_experts;

        std::vector<float> y_seq(static_cast<size_t>(T * kOut), 0.0f);
        for (int32_t t = 0; t < T; ++t) {
            q4a_moe ma{};
            ma.gate = wd; ma.up = wd; ma.down = wd; ma.T = 1;
            ma.cur = static_cast<const float *>(d_sh); ma.ldx = kOut;
            ma.sel = static_cast<const int32_t *>(d_sel) + t * kK; ma.lsel = kK; ma.k0 = kK; ma.k_il = kK;
            ma.wts = static_cast<const float *>(d_wts) + t * kK; ma.lwt = kK;
            ma.act = static_cast<float *>(d_act) + t * kK * kIn; ma.lda = kIn;
            ma.lane = static_cast<float *>(d_lane); ma.ldlane = kOut;
            ma.sh = static_cast<const float *>(d_sh); ma.ldh = kOut;
            ma.out = static_cast<float *>(d_out1); ma.ldo = kOut;
            ma.n_ff = kIn; ma.n_embd = kOut; ma.n_expert = kNE;
            ops->moe_down(l_fast, ma);
            ops->copy(l, y_seq.data() + static_cast<size_t>(t * kOut), d_out1, static_cast<size_t>(kOut) * sizeof(float));
        }

        q4a_moe mab{};
        mab.gate = wd; mab.up = wd; mab.down = wd; mab.T = T;
        mab.cur = static_cast<const float *>(d_sh); mab.ldx = kOut;
        mab.sel = static_cast<const int32_t *>(d_sel); mab.lsel = kK; mab.k0 = kK; mab.k_il = kK;
        mab.wts = static_cast<const float *>(d_wts); mab.lwt = kK;
        mab.act = static_cast<float *>(d_act); mab.lda = kIn;
        mab.lane = static_cast<float *>(d_lane); mab.ldlane = kOut;
        mab.sh = static_cast<const float *>(d_sh); mab.ldh = kOut;
        mab.out = static_cast<float *>(d_outb); mab.ldo = kOut;
        mab.n_ff = kIn; mab.n_embd = kOut; mab.n_expert = kNE;
        ops->moe_down(l_fast, mab);
        std::vector<float> y_batch(static_cast<size_t>(T * kOut), 0.0f);
        ops->copy(l, y_batch.data(), d_outb, y_batch.size() * sizeof(float));

        q4_launch l_canon = l;
        ops->moe_down(l_canon, mab);
        std::vector<float> y_canon(static_cast<size_t>(T * kOut), 0.0f);
        ops->copy(l, y_canon.data(), d_outb, y_canon.size() * sizeof(float));
        ops->sync(l);

        const float d_sb    = max_abs_diff(y_seq.data(), y_batch.data(), y_seq.size());
        const float d_canon = max_abs_diff(y_canon.data(), y_batch.data(), y_canon.size());
        const double cos_c  = cosine_sim(y_canon.data(), y_batch.data(), y_canon.size());
        std::printf("  PASS  dev=%d Q4_0 moe_down masked -1 (T=1 vs T=%d): seq_vs_batch=%.6g, fast_vs_canon=%.6g, cos=%.6f\n",
                    dev, T, d_sb, d_canon, cos_c);
        require(d_sb == 0.0f, "GPU Q4_0 moe_down T=1 vs T=" + std::to_string(T) + " mismatch: " + std::to_string(d_sb));
        require(cos_c > 0.999 && d_canon < 0.5f,
                "GPU Q4_0 moe_down fast masked -1 diverged from canonical (Expert 0 leak?): max_abs=" + std::to_string(d_canon));

        ops->release(0, d_outb, q4_mem::device);
        ops->release(0, d_out1, q4_mem::device);
        ops->release(0, d_sh, q4_mem::device);
        ops->release(0, d_lane, q4_mem::device);
        ops->release(0, d_wts, q4_mem::device);
        ops->release(0, d_sel, q4_mem::device);
        ops->release(0, d_act, q4_mem::device);
    }
    ops->release(0, d_w, q4_mem::device);
}

// Synthetic Hy4.1 T_Q4_0 GGUF builder for Test G2.
struct TensorDef {
    std::string          name;
    std::vector<int64_t> ne;
    uint32_t             type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t type = q4::T_F32) {
    TensorDef t;
    t.name = name;
    t.ne   = ne;
    t.type = type;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    const uint64_t seed = fnv1a(name);
    const double s = (ne.size() == 1) ? 0.08 : (0.30 / std::sqrt(static_cast<double>(ne[0])));
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        float v = static_cast<float>(s * unit_of(seed, static_cast<size_t>(i)));
        if (ne.size() == 1 && name.find("norm") != std::string::npos) {
            v = static_cast<float>(1.0 + 0.04 * unit_of(seed, static_cast<size_t>(i)));
        }
        vals[static_cast<size_t>(i)] = v;
    }
    const int64_t n_in  = ne[0];
    const int64_t nrows = n / n_in;
    const size_t rb     = q4::row_bytes(type, n_in);
    t.bytes.resize(static_cast<size_t>(nrows) * rb);
    for (int64_t r = 0; r < nrows; ++r) {
        q4::quantize_row(type, vals.data() + static_cast<size_t>(r * n_in),
                         t.bytes.data() + static_cast<size_t>(r) * rb, n_in);
    }
    return t;
}

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t count = 0;
    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_f32(float v) { uint32_t bits; std::memcpy(&bits, &v, 4); put_u32(bits); }
    void put_str(const std::string &s) { put_u64(s.size()); bytes.insert(bytes.end(), s.begin(), s.end()); }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void bool_val(const std::string &k, bool v) { put_str(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count; }
    void bool_array(const std::string &k, const std::vector<uint8_t> &vals) {
        put_str(k); put_u32(9); put_u32(7); put_u64(vals.size());
        for (uint8_t v : vals) bytes.push_back(v ? 1 : 0);
        ++count;
    }
    void u32_array(const std::string &k, const std::vector<uint32_t> &vals) {
        put_str(k); put_u32(9); put_u32(4); put_u64(vals.size());
        for (uint32_t v : vals) put_u32(v);
        ++count;
    }
    void i32_array(const std::string &k, const std::vector<int32_t> &vals) {
        put_str(k); put_u32(9); put_u32(5); put_u64(vals.size());
        for (int32_t v : vals) put_u32(static_cast<uint32_t>(v));
        ++count;
    }
    void u64_array(const std::string &k, const std::vector<uint64_t> &vals) {
        put_str(k); put_u32(9); put_u32(10); put_u64(vals.size());
        for (uint64_t v : vals) put_u64(v);
        ++count;
    }
    void f32_array(const std::string &k, const std::vector<float> &vals) {
        put_str(k); put_u32(9); put_u32(6); put_u64(vals.size());
        for (float v : vals) put_f32(v);
        ++count;
    }
};

void write_gguf(const std::string &path, KvWriter kv, const std::vector<TensorDef> &tensors) {
    constexpr uint64_t kAlign = 32;
    kv.u32("general.alignment", static_cast<uint32_t>(kAlign));
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    auto put_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    put_u32(0x46554747u); put_u32(3); put_u64(tensors.size()); put_u64(kv.count);
    out.insert(out.end(), kv.bytes.begin(), kv.bytes.end());
    uint64_t offset = 0;
    for (const TensorDef &t : tensors) {
        put_u64(t.name.size()); out.insert(out.end(), t.name.begin(), t.name.end());
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) put_u64(static_cast<uint64_t>(d));
        put_u32(t.type); put_u64(offset);
        offset += (t.bytes.size() + kAlign - 1) / kAlign * kAlign;
    }
    while (out.size() % kAlign) out.push_back(0);
    for (const TensorDef &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % kAlign) out.push_back(0);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

constexpr uint32_t kHyNL = 4, kHyE = 64, kHyV = 64;

void build_tiny_hy4_q4_0_gguf(const std::string &path) {
    const uint32_t NFF = 128, NE = 8, NEU = 4, FFE = 64, NLAT = 64, SFF = 64;
    const uint32_t QR = 32, KL = 32, KM = 24, VM = 16, R = 8, NOPE = KM - R, KR = KL + R;
    const uint32_t IH = 4, ID = 16, KP = 2, TOPK = 4, N_SWA = 4, HC = 4;
    const uint32_t EG_NGRAM = 3, EG_HEADS = 2, EG_COLS = 4, EG_DIM = 16, EG_ROWS = 128;
    const std::vector<uint32_t> heads = {4, 4, 8, 8};
    const std::vector<uint8_t> swa = {0, 0, 1, 1};
    const std::vector<uint8_t> ix = {1, 1, 0, 0};

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.block_count", kHyNL);
    kv.u32("hy_v4_flash.context_length", 1024);
    kv.u32("hy_v4_flash.embedding_length", kHyE);
    kv.u32("hy_v4_flash.vocab_size", kHyV);
    kv.u32("hy_v4_flash.feed_forward_length", NFF);
    kv.u32("hy_v4_flash.leading_dense_block_count", 1);
    kv.u32("hy_v4_flash.expert_count", NE);
    kv.u32("hy_v4_flash.expert_used_count", NEU);
    kv.u32("hy_v4_flash.expert_feed_forward_length", FFE);
    kv.u32("hy_v4_flash.expert_shared_count", 1);
    kv.u32("hy_v4_flash.expert_latent_length", NLAT);
    kv.f32("hy_v4_flash.expert_weights_scale", 3.998f);
    kv.bool_val("hy_v4_flash.expert_weights_norm", true);
    kv.u32("hy_v4_flash.expert_gating_func", 2);
    kv.f32_array("hy_v4_flash.swiglu_clamp_exp", {10.0f, 10.0f, 10.0f, 10.0f});
    kv.f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("hy_v4_flash.attention.q_lora_rank", QR);
    kv.u32("hy_v4_flash.attention.kv_lora_rank", KL);
    kv.u32("hy_v4_flash.attention.key_length_mla", KM);
    kv.u32("hy_v4_flash.attention.value_length_mla", VM);
    kv.u32("hy_v4_flash.rope.dimension_count", R);
    kv.f32("hy_v4_flash.rope.freq_base", 10000000.0f);
    kv.f32("hy_v4_flash.rope.freq_base_swa", 10000.0f);
    kv.u32("hy_v4_flash.attention.sliding_window", N_SWA);
    kv.u32_array("hy_v4_flash.attention.head_count", heads);
    kv.u32("hy_v4_flash.attention.head_count_kv", 1);
    kv.bool_array("hy_v4_flash.attention.sliding_window_pattern", swa);
    kv.bool_array("hy_v4_flash.attention.indexer.types", ix);
    kv.u32("hy_v4_flash.attention.indexer.head_count", IH);
    kv.u32("hy_v4_flash.attention.indexer.key_length", ID);
    kv.u32("hy_v4_flash.attention.indexer.top_k", TOPK);
    kv.u32("hy_v4_flash.attention.indexer.kpool", KP);
    kv.bool_val("hy_v4_flash.attention.indexer.kpool_select_tail", true);
    kv.u32("hy_v4_flash.hyper_connection.count", HC);
    kv.f32("hy_v4_flash.hyper_connection.epsilon", 1e-6f);
    kv.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);
    kv.i32_array("hy_v4_flash.ple.layers", {1});
    kv.u32("hy_v4_flash.ple.ngram_size", EG_NGRAM);
    kv.u32("hy_v4_flash.ple.heads_per_ngram", EG_HEADS);
    kv.u32("hy_v4_flash.embedding_length_per_layer_input", EG_DIM);
    kv.u64_array("hy_v4_flash.ple.layer_multipliers", {1315423911ull, 2654435761ull, 2246822519ull});
    kv.u64_array("hy_v4_flash.ple.head_vocab_sizes", {29ull, 31ull, 29ull, 31ull});
    kv.u64_array("hy_v4_flash.ple.head_offsets", {0ull, 32ull, 64ull, 96ull});
    std::vector<int32_t> tm(kHyV);
    for (uint32_t i = 0; i < kHyV; ++i) tm[i] = (i == 0) ? -1 : static_cast<int32_t>(i);
    kv.i32_array("hy_v4_flash.engram.token_map", tm);
    kv.u32("hy_v4_flash.engram.pad_token_id", 1);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {kHyE, kHyV}, q4::T_Q8_0));
    ts.push_back(make_tensor("output.weight", {kHyE, kHyV}, q4::T_Q8_0));
    ts.push_back(make_tensor("output_norm.weight", {kHyE}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_fn.weight", {HC * kHyE, HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_base.weight", {HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_scale.weight", {1}, q4::T_F32));
    {
        TensorDef pt;
        pt.name = "per_layer_token_embd.weight";
        pt.ne   = {EG_DIM, EG_ROWS};
        pt.type = q4::T_F8_E4M3;
        pt.bytes.resize(static_cast<size_t>(EG_DIM) * EG_ROWS);
        for (size_t i = 0; i < pt.bytes.size(); ++i) {
            pt.bytes[i] = q4::fp32_to_e4m3(static_cast<float>(0.6 * unit_of(0x485934ull, i)));
        }
        ts.push_back(std::move(pt));
    }
    for (uint32_t il = 0; il < kHyNL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t Hl    = heads[il];
        ts.push_back(make_tensor(p + "hc_attn_fn.weight", {HC * kHyE, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_norm.weight", {kHyE}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_attention_norm.weight", {kHyE}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_fn.weight", {HC * kHyE, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {kHyE}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_ffw_norm.weight", {kHyE}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_a.weight", {kHyE, QR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {QR}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_b.weight", {QR, Hl * KM}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {kHyE, KR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KL}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_k_b.weight", {NOPE, KL, Hl}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attn_v_b.weight", {KL, VM, Hl}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_gate.weight", {kHyE, Hl * VM}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_sinks.weight", {Hl}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_output.weight", {Hl * VM, kHyE}, q4::T_Q8_0));
        if (ix[il]) {
            ts.push_back(make_tensor(p + "indexer.attn_k.weight", {kHyE, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.k_norm.weight", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.proj.weight", {kHyE, IH}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_value.weight", {ID, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_gate.weight", {ID, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_ape.weight", {ID, KP}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_norm.weight", {ID}, q4::T_F32));
        }
        if (il == 1) {
            ts.push_back(make_tensor(p + "engram_kv.weight", {EG_COLS * EG_DIM, (HC + 1) * kHyE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "engram_kv_b.weight", {kHyE, HC + 1}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_gate.weight", {kHyE, HC}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_lookup_norm.weight", {EG_DIM, EG_COLS}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_hc_scale.weight", {kHyE, HC}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_pre_gamma.weight", {kHyE}, q4::T_F32));
        }
        if (il == 0) {
            ts.push_back(make_tensor(p + "ffn_gate.weight", {kHyE, NFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up.weight", {kHyE, NFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down.weight", {NFF, kHyE}, q4::T_Q8_0));
        } else {
            // Use T_Q4_0 for routed experts (matching live Hy4.1-flash-INT4.gguf!).
            ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {kHyE, NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_routed_down.weight", {kHyE, NLAT}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_routed_up.weight", {NLAT, kHyE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_gate_exps.weight", {NLAT, FFE, NE}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_up_exps.weight", {NLAT, FFE, NE}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FFE, NLAT, NE}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {kHyE, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {kHyE, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {SFF, kHyE}, q4::T_Q8_0));
        }
    }
    write_gguf(path, std::move(kv), ts);
}

// Test G2: Full synthetic Hy4.1 T_Q4_0 gpu_model T=1 sequential vs T=12 & T=16 verify windows
// with partial VRAM residency (Expert 0 in VRAM, remaining routed experts in CpuRamExpertLane).
void test_gpu_hy4_t1_vs_t9_16_verify_parity(const maya_backend_ops_v1 *ops_tbl, int dev, bool is_integrated) {
    // Force ~35% of experts into VRAM and ~65% into CpuRamExpertLane so both VRAM Expert 0 and
    // CPU RAM T_Q4_0 experts execute concurrently during verify windows!
    ScopedEnv e_vram_pct("MAYA_Q4_GPU_EXPERTS_VRAM", "35");
    ScopedEnv e_cpu_lane("MAYA_Q4_CPU_RAM_LANE", "1");

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() /
        ("maya_p6_hf3_hy4_gpu_" + std::to_string(reinterpret_cast<uintptr_t>(&ops_tbl)));
    std::filesystem::create_directories(tmp_dir);
    const std::string gguf_path = (tmp_dir / "tiny_hy4_q4_0.gguf").string();
    build_tiny_hy4_q4_0_gguf(gguf_path);

    auto src = maya::loader::gguf_source::open(gguf_path);
    const auto reg = maya::loader::builtin_registry({});
    maya_file_view view{};
    view.struct_size  = sizeof(view);
    view.format       = "gguf";
    view.architecture = src->architecture().c_str();
    const auto mod = reg.select(view);
    auto mfiles = maya::loader::make_model_files(*src);
    auto inst   = maya::loader::create(mod, nullptr, &mfiles->files);
    auto geom   = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, mfiles->files.n_layer);
    require(binder.bind(mod, inst.get(), geom) == 0, "Hy4 binder.bind failed: " + binder.error());

    const uint32_t prompt[4]  = {3u, 7u, 11u, 19u};
    const uint32_t verify[16] = {2u, 5u, 8u, 13u, 21u, 34u, 9u, 14u, 27u, 31u, 42u, 17u, 6u, 23u, 39u, 48u};

    auto make_model = [&]() {
        auto gm = std::make_unique<maya::e2e::gpu_model>(
            mod, inst.get(), *src, binder, kHyNL, geom, ops_tbl, dev, /*repeatable=*/false);
        gm->set_kv_format(MAYA_KV_F16);
        gm->set_cpu_ram_lane(true, 4);
        gm->set_graph_capture(false);
        return gm;
    };

    // Baseline: T=1 sequential decode across all 16 verify tokens.
    std::vector<std::vector<float>> seq_logits(16);
    {
        auto gm = make_model();
        (void) gm->forward(prompt, 4u);
        const auto ep = gm->trunk_expert_stats();
        if (is_integrated) {
            require(ep.vram_experts > 0u,
                    "Hy4 integrated GPU setup must have resident experts (vram=" +
                        std::to_string(ep.vram_experts) + ")");
        } else {
            require(ep.vram_experts > 0u && ep.ram_experts > 0u,
                    "Hy4 partial VRAM setup must have both VRAM and CPU RAM experts (vram=" +
                        std::to_string(ep.vram_experts) + ", ram=" + std::to_string(ep.ram_experts) + ")");
        }
        for (uint32_t i = 0; i < 16u; ++i) {
            seq_logits[i] = gm->forward(&verify[i], 1u);
        }
    }

    // Verify windows at T=12 and T=16 (both > 8, covering T=9..16 verify-window path!).
    for (uint32_t Tw : {12u, 16u}) {
        auto gm = make_model();
        (void) gm->forward(prompt, 4u);
        std::vector<float> win_logits;
        std::vector<int32_t> win_argmax;
        gm->forward_all(verify, Tw, /*verify_window=*/true, &win_logits, &win_argmax);
        require(win_logits.size() == static_cast<size_t>(Tw) * kHyV,
                "Hy4 forward_all returned unexpected logits size");

        uint32_t exact_toks = 0u;
        double min_cos = 1.0;
        float worst_abs = 0.0f;
        for (uint32_t i = 0; i < Tw; ++i) {
            const float *got = win_logits.data() + static_cast<size_t>(i) * kHyV;
            const float *ref = seq_logits[i].data();
            const uint32_t g_tok = argmax_row(got, kHyV);
            const uint32_t r_tok = argmax_row(ref, kHyV);
            if (g_tok == r_tok) ++exact_toks;
            const double c = cosine_sim(ref, got, kHyV);
            const float  d = max_abs_diff(ref, got, kHyV);
            if (c < min_cos) min_cos = c;
            if (d > worst_abs) worst_abs = d;
        }
        std::printf("  PASS  dev=%d Hy4 T_Q4_0 T=1 vs T=%u verify-window parity (mixed VRAM+CPU RAM): exact=%u/%u min_cos=%.6f max_abs=%.6g\n",
                    dev, Tw, exact_toks, Tw, min_cos, worst_abs);
        require(exact_toks == Tw,
                "Hy4 T=1 vs T=" + std::to_string(Tw) + " greedy token mismatch: " +
                    std::to_string(exact_toks) + "/" + std::to_string(Tw));
        require(min_cos >= 0.9999 && worst_abs < 5e-2f,
                "Hy4 T=1 vs T=" + std::to_string(Tw) + " logit divergence: min_cos=" +
                    std::to_string(min_cos) + " max_abs=" + std::to_string(worst_abs));
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *ops = maya_gpu_ops_v1();
        if (!ops) {
            std::printf("SKIP: no CUDA/HIP backend available\n");
            return 77;
        }
        const auto devs = q4::probe_backend(ops);
        if (devs.empty()) {
            std::printf("SKIP: no CUDA/HIP devices visible\n");
            return 77;
        }
        int target_dev = 0;
        for (size_t i = 0; i < devs.size(); ++i) {
            if (!devs[i].integrated) {
                target_dev = static_cast<int>(i);
                break;
            }
        }
        std::printf("=== Phase 6 Hotfix 3 Live GPU Parity Tests (dev=%d: %s%s) ===\n",
                    target_dev, devs[static_cast<size_t>(target_dev)].name.c_str(),
                    devs[static_cast<size_t>(target_dev)].integrated ? ", integrated" : "");
        test_gpu_moevf_masked_slot_parity(ops, target_dev);
        test_gpu_hy4_t1_vs_t9_16_verify_parity(ops, target_dev, devs[static_cast<size_t>(target_dev)].integrated);
        std::printf("ALL P6-HF3 GPU TESTS PASSED!\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "P6-HF3 GPU test error: %s\n", e.what());
        return 1;
    }
}
