// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// Regression test for GitHub issue #2522:
// Unsloth DeepSeek-V4.1-Flash-1214 UD-Q8_K_XL / UD-Q4_K_XL shared PLE/Engram
// binding (deepseek41.ple.* + per_layer_token_embd.weight), 264-byte packed
// MXFP8 row layout (type 43), and loud failure on unbound/incomplete Engram
// tensors or metadata.

#include "../../models/ds4/src/tensor_map.h"
#include "include/maya/side_table.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/cpu_model.h"
#include "src/exec/inspect.h"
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
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string & what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        throw std::runtime_error("test_v205_2522_ds4_ple_engram failed: " + what);
    }
}

uint64_t fnv1a(const std::string & s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

double unit_of(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0xb7e151628aed2a6bull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

struct TensorDef {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_f32_tensor(const std::string & name, const std::vector<int64_t> & ne) {
    TensorDef t;
    t.name = name;
    t.ne = ne;
    t.type = q4::T_F32;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    const uint64_t seed = fnv1a(name);
    const double s = ne.size() == 1 ? 0.08 : 0.25 / std::sqrt(static_cast<double>(ne[0]));
    t.bytes.resize(static_cast<size_t>(n) * 4u);
    for (int64_t i = 0; i < n; ++i) {
        float v = static_cast<float>(s * unit_of(seed, static_cast<size_t>(i)));
        if (ne.size() == 1 && name.find("norm") != std::string::npos) {
            v = static_cast<float>(1.0 + 0.04 * unit_of(seed, static_cast<size_t>(i)));
        }
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        for (int b = 0; b < 4; ++b) {
            t.bytes[static_cast<size_t>(i) * 4u + static_cast<size_t>(b)] =
                static_cast<uint8_t>((bits >> (8 * b)) & 0xffu);
        }
    }
    return t;
}

// Reference MXFP8 row decoder matching Unsloth UD-Q8_K_XL packed 33 B / 32-value block layout:
// byte 0 = E8M0 exponent scale, bytes 1..32 = 32 E4M3 codes.
void decode_mxfp8_row_ref(const uint8_t * src, float * dst, uint32_t values) {
    const uint32_t nb = values / 32u;
    for (uint32_t bi = 0; bi < nb; ++bi) {
        const uint8_t * blk = src + static_cast<size_t>(bi) * 33u;
        const uint8_t sb = blk[0];
        float sc = 0.0f;
        if (sb == 0xffu) sc = 0.0f;
        else if (sb == 0u) sc = 5.877471754111438e-39f;
        else {
            const uint32_t u = static_cast<uint32_t>(sb) << 23;
            std::memcpy(&sc, &u, 4);
        }
        for (uint32_t j = 0; j < 32u; ++j) {
            const uint8_t b = blk[1u + j];
            const float sign = (b & 0x80u) ? -1.0f : 1.0f;
            const int exp = (b >> 3) & 0x0f;
            const int mant = b & 0x07;
            float v = 0.0f;
            if (exp == 0) v = static_cast<float>(mant) * 0.001953125f;
            else if (exp == 15 && mant == 7) v = 0.0f;
            else v = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
            dst[static_cast<size_t>(bi) * 32u + j] = sign * v * sc;
        }
    }
}

void encode_mxfp8_table(uint32_t head_dim, uint32_t n_rows, uint64_t seed, std::vector<uint8_t> & out_bytes) {
    const uint32_t nb = head_dim / 32u;
    const size_t row_b = static_cast<size_t>(nb) * 33u;
    out_bytes.resize(static_cast<size_t>(n_rows) * row_b);
    for (uint32_t r = 0; r < n_rows; ++r) {
        uint8_t * row = out_bytes.data() + static_cast<size_t>(r) * row_b;
        for (uint32_t bi = 0; bi < nb; ++bi) {
            uint8_t * blk = row + static_cast<size_t>(bi) * 33u;
            // Distinct finite E8M0 scale exponents in [123..130] (2^-4 .. 2^3).
            blk[0] = static_cast<uint8_t>(123u + ((r * 7u + bi * 3u + static_cast<uint32_t>(seed)) & 7u));
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t h = static_cast<uint32_t>((r * 131u + bi * 37u + j * 17u + seed) & 0xffu);
                const uint8_t sign = (h & 1u) ? 0x80u : 0x00u;
                const uint8_t exp = static_cast<uint8_t>(1u + ((h >> 1) % 10u));  // normal E4M3 exponents 1..10
                const uint8_t mant = static_cast<uint8_t>((h >> 5) & 0x07u);
                blk[1u + j] = static_cast<uint8_t>(sign | (exp << 3) | mant);
            }
        }
    }
}

void encode_q8_0_table(uint32_t head_dim, uint32_t n_rows, uint64_t seed, std::vector<uint8_t> & out_bytes) {
    const size_t row_b = static_cast<size_t>(maya::side::row_bytes(maya::side::row_q8_0, head_dim));
    out_bytes.resize(static_cast<size_t>(n_rows) * row_b);
    std::vector<float> tmp(head_dim);
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t d = 0; d < head_dim; ++d) {
            tmp[d] = static_cast<float>(0.45 * unit_of(seed ^ (static_cast<uint64_t>(r) * 0x9e3779b9ull), d));
        }
        maya::side::encode_row(maya::side::row_q8_0, head_dim, tmp.data(), 1.0f,
                               out_bytes.data() + static_cast<size_t>(r) * row_b);
    }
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
    void put_f32(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        put_u32(bits);
    }
    void put_str(const std::string & s) {
        put_u64(s.size());
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
    void u16(const std::string & k, uint16_t v) { put_str(k); put_u32(2); put_u16(v); ++count; }
    void u32(const std::string & k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void u64(const std::string & k, uint64_t v) { put_str(k); put_u32(10); put_u64(v); ++count; }
    void f32(const std::string & k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void str(const std::string & k, const std::string & v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void u32_array(const std::string & k, const std::vector<uint32_t> & vals) {
        put_str(k); put_u32(9); put_u32(4); put_u64(vals.size());
        for (uint32_t v : vals) put_u32(v);
        ++count;
    }
    void i32_array(const std::string & k, const std::vector<int32_t> & vals) {
        put_str(k); put_u32(9); put_u32(5); put_u64(vals.size());
        for (int32_t v : vals) put_u32(static_cast<uint32_t>(v));
        ++count;
    }
    void i64_array(const std::string & k, const std::vector<int64_t> & vals) {
        put_str(k); put_u32(9); put_u32(11); put_u64(vals.size());
        for (int64_t v : vals) put_u64(static_cast<uint64_t>(v));
        ++count;
    }
    void f32_array(const std::string & k, const std::vector<float> & vals) {
        put_str(k); put_u32(9); put_u32(6); put_u64(vals.size());
        for (float v : vals) put_f32(v);
        ++count;
    }
};

std::vector<uint8_t> make_gguf(const KvWriter & kv, const std::vector<TensorDef> & tensors, uint64_t align = 32) {
    KvWriter k = kv;
    k.u32("general.alignment", static_cast<uint32_t>(align));
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) {
        for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    auto put_u64 = [&](uint64_t v) {
        for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xffu));
    };
    put_u32(0x46554747u);
    put_u32(3);
    put_u64(tensors.size());
    put_u64(k.count);
    out.insert(out.end(), k.bytes.begin(), k.bytes.end());
    uint64_t offset = 0;
    for (const TensorDef & t : tensors) {
        put_u64(t.name.size());
        out.insert(out.end(), t.name.begin(), t.name.end());
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) put_u64(static_cast<uint64_t>(d));
        put_u32(t.type);
        put_u64(offset);
        offset += (t.bytes.size() + align - 1u) / align * align;
    }
    while (out.size() % align) out.push_back(0);
    for (const TensorDef & t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % align) out.push_back(0);
    }
    return out;
}

void write_file(const std::string & path, const std::vector<uint8_t> & bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f) throw std::runtime_error("short write " + path);
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x2522u;
        path = std::filesystem::temp_directory_path() / ("maya_v205_2522_" + std::to_string(salt));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string file(const std::string & name) const { return (path / name).string(); }
};

struct Ds4FixtureParams {
    static constexpr uint32_t NL = 16;  // Matches real DS4 Engram layers [1, 14]!
    static constexpr uint32_t E = 32;
    static constexpr uint32_t H = 2;
    static constexpr uint32_t HD = 16;
    static constexpr uint32_t QR = 16;
    static constexpr uint32_t ROT = 4;
    static constexpr uint32_t WIN = 16;
    static constexpr uint32_t IH = 2;
    static constexpr uint32_t ID = 8;
    static constexpr uint32_t NE = 4;
    static constexpr uint32_t NEU = 2;
    static constexpr uint32_t FF = 16;
    static constexpr uint32_t HC = 4;
    static constexpr uint32_t V = 32;
    static constexpr uint32_t EG_NGRAM = 4;
    static constexpr uint32_t EG_HEADS = 8;
    static constexpr uint32_t EG_COLS = (EG_NGRAM - 1u) * EG_HEADS;  // 24
    static constexpr uint32_t EG_DIM = 256;
    static constexpr uint32_t EG_PAD = 2;

    enum class Layout {
        SharedPleGlobalOffsets,
        SharedPlePerLayerOffsets,
        LayerLocalEngram,
    };

    Layout layout = Layout::SharedPleGlobalOffsets;
    uint32_t embd_type = q4::T_F8_E4M3;  // 43 (packed MXFP8, 264 B/row) or 8 (Q8_0, 272 B/row)
    bool multi_shard = true;
    // Negative test knobs:
    bool omit_layer_list = false;
    bool partial_layer_list = false;
    bool omit_layer14_gate = false;
    bool truncate_head_offsets = false;
    bool truncate_mxfp8_payload = false;
    bool overflow_head_offsets = false;
};

struct BuiltDs4Fixture {
    std::string shard1_path;
    uint32_t part0_rows = 0;
    uint32_t part1_rows = 0;
    uint32_t total_rows = 0;
    size_t total_tensors = 0;
    std::vector<uint8_t> table_raw;  // concatenated raw rows across both partitions
};

BuiltDs4Fixture build_ds4_fixture(const TempDir & dir, const std::string & stem, const Ds4FixtureParams & opt) {
    using P = Ds4FixtureParams;
    BuiltDs4Fixture out{};

    // Build 24 distinct primes per layer (48 total across layers 1 and 14),
    // deriving exact partition sizes with zero hardcoded totals.
    std::vector<int64_t> primes(2u * P::EG_COLS);
    std::vector<int64_t> global_offs(2u * P::EG_COLS);
    std::vector<int64_t> per_layer_offs(2u * P::EG_COLS);
    const int64_t base_primes[8] = {17, 19, 23, 29, 31, 37, 41, 43};
    int64_t cur0 = 0;
    for (uint32_t c = 0; c < P::EG_COLS; ++c) {
        const int64_t pr = base_primes[c % 8u] + static_cast<int64_t>(c / 8u) * 2;
        primes[c] = pr;
        global_offs[c] = cur0;
        per_layer_offs[c] = cur0;
        cur0 += pr;
    }
    int64_t cur1 = 0;
    for (uint32_t c = 0; c < P::EG_COLS; ++c) {
        const int64_t pr = base_primes[(c + 3u) % 8u] + static_cast<int64_t>(c / 8u) * 2 + 4;
        primes[P::EG_COLS + c] = pr;
        global_offs[P::EG_COLS + c] = cur0 + cur1;
        per_layer_offs[P::EG_COLS + c] = cur1;
        cur1 += pr;
    }
    out.part0_rows = static_cast<uint32_t>(cur0);
    out.part1_rows = static_cast<uint32_t>(cur1);
    out.total_rows = out.part0_rows + out.part1_rows;

    const std::vector<int64_t> multipliers = {
        1315423911ll, 2654435761ll, 2246822519ll, 3266489917ll,
        1597334677ll, 2869860233ll, 1928374651ll, 3541234567ll,
    };
    std::vector<int32_t> token_map(P::V);
    for (uint32_t i = 0; i < P::V; ++i) {
        token_map[i] = (i == 0u) ? -1 : static_cast<int32_t>(i);  // token 0 is special/unmapped (-1)
    }

    // Encode deterministic raw Engram table bytes (identical data across shared and layer-local fixtures).
    if (opt.embd_type == q4::T_F8_E4M3) {
        encode_mxfp8_table(P::EG_DIM, out.total_rows, 0x252208ull, out.table_raw);
    } else if (opt.embd_type == q4::T_Q8_0) {
        encode_q8_0_table(P::EG_DIM, out.total_rows, 0x252204ull, out.table_raw);
    } else {
        throw std::runtime_error("unsupported test embd_type");
    }

    const size_t row_b = (opt.embd_type == q4::T_F8_E4M3)
                             ? static_cast<size_t>((P::EG_DIM / 32u) * 33u)
                             : static_cast<size_t>(q4::row_bytes(opt.embd_type, P::EG_DIM));

    KvWriter kv;
    kv.str("general.architecture", "deepseek41");
    kv.str("general.name", stem);
    kv.u32("deepseek41.block_count", P::NL);
    kv.u32("deepseek41.context_length", 512);
    kv.u32("deepseek41.embedding_length", P::E);
    kv.u32("deepseek41.attention.head_count", P::H);
    kv.u32("deepseek41.attention.head_count_kv", 1);
    kv.u32("deepseek41.attention.key_length", P::HD);
    kv.u32("deepseek41.attention.q_lora_rank", P::QR);
    kv.u32("deepseek41.attention.qk_head_dim", P::HD);
    kv.u32("deepseek41.attention.output_lora_rank", 0);
    kv.u32("deepseek41.attention.output_group_count", 1);
    kv.u32("deepseek41.attention.sliding_window", P::WIN);
    kv.f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    kv.u32_array("deepseek41.attention.compress_ratios", std::vector<uint32_t>(P::NL, 0u));
    kv.u32_array("deepseek41.attention.kv_source_layers", {2u, 8u, 14u});
    kv.u32("deepseek41.attention.indexer.head_count", P::IH);
    kv.u32("deepseek41.attention.indexer.key_length", P::ID);
    kv.u32("deepseek41.attention.indexer.top_k", 8);
    kv.u32_array("deepseek41.attention.indexer.source_layers", {2u, 8u, 14u});
    kv.u32("deepseek41.rope.dimension_count", P::ROT);
    kv.f32("deepseek41.rope.freq_base", 10000.0f);
    kv.f32("deepseek41.rope.scaling.factor", 1.0f);
    kv.u32("deepseek41.expert_count", P::NE);
    kv.u32("deepseek41.expert_used_count", P::NEU);
    kv.u32("deepseek41.expert_feed_forward_length", P::FF);
    kv.f32("deepseek41.expert_weights_scale", 1.5f);
    kv.f32_array("deepseek41.swiglu_clamp_exp", std::vector<float>(P::NL, 10.0f));
    kv.u32("deepseek41.hyper_connection.count", P::HC);
    kv.u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    kv.f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    kv.u32("deepseek41.vocab_size", P::V);

    kv.i32_array("deepseek41.engram.token_map", token_map);
    kv.u32("deepseek41.engram.pad_token_id", P::EG_PAD);

    if (opt.layout == P::Layout::LayerLocalEngram) {
        if (!opt.omit_layer_list) {
            kv.u32_array("deepseek41.engram.layers", opt.partial_layer_list ? std::vector<uint32_t>{1u}
                                                                            : std::vector<uint32_t>{1u, 14u});
        }
        kv.u32("deepseek41.engram.max_ngram_size", P::EG_NGRAM);
        kv.u32("deepseek41.engram.head_count", P::EG_HEADS);
        kv.u32("deepseek41.engram.head_dim", P::EG_DIM);
        kv.i64_array("deepseek41.engram.multipliers", multipliers);
        kv.i64_array("deepseek41.engram.primes", primes);
        kv.i64_array("deepseek41.engram.offsets", per_layer_offs);
    } else {
        // Unsloth deepseek41.ple.* representation (NO deepseek41.engram.layers!).
        if (!opt.omit_layer_list) {
            kv.u32_array("deepseek41.ple.layers", opt.partial_layer_list ? std::vector<uint32_t>{1u}
                                                                         : std::vector<uint32_t>{1u, 14u});
        }
        kv.u32("deepseek41.ple.ngram_size", P::EG_NGRAM);
        kv.u32("deepseek41.ple.heads_per_ngram", P::EG_HEADS);
        kv.i64_array("deepseek41.ple.layer_multipliers", multipliers);
        kv.i64_array("deepseek41.ple.head_vocab_sizes", primes);
        std::vector<int64_t> offs =
            (opt.layout == P::Layout::SharedPleGlobalOffsets) ? global_offs : per_layer_offs;
        if (opt.truncate_head_offsets) offs.resize(P::EG_COLS);
        if (opt.overflow_head_offsets) offs.back() += 100;
        kv.i64_array("deepseek41.ple.head_offsets", offs);
    }

    std::vector<TensorDef> shard1_ts;
    std::vector<TensorDef> shard2_ts;
    const int64_t HC_OUT = static_cast<int64_t>(P::HC * P::HC + 2u * P::HC);
    shard1_ts.push_back(make_f32_tensor("token_embd.weight", {P::E, P::V}));
    shard1_ts.push_back(make_f32_tensor("output_norm.weight", {P::E}));
    shard1_ts.push_back(make_f32_tensor("output.weight", {P::E, P::V}));

    for (uint32_t il = 0; il < P::NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        shard1_ts.push_back(make_f32_tensor(p + "attn_norm.weight", {P::E}));
        shard1_ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {P::E}));
        shard1_ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {static_cast<int64_t>(P::HC * P::E), HC_OUT}));
        shard1_ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {HC_OUT}));
        shard1_ts.push_back(make_f32_tensor(p + "hc_attn_scale.weight", {3}));
        shard1_ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {static_cast<int64_t>(P::HC * P::E), HC_OUT}));
        shard1_ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {HC_OUT}));
        shard1_ts.push_back(make_f32_tensor(p + "hc_ffn_scale.weight", {3}));

        shard1_ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {P::E, P::QR}));
        shard1_ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {P::QR}));
        shard1_ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {P::QR, static_cast<int64_t>(P::H * P::HD)}));
        shard1_ts.push_back(make_f32_tensor(p + "attn_kv.weight", {P::E, P::HD}));
        shard1_ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {P::HD}));
        shard1_ts.push_back(make_f32_tensor(p + "attn_sinks.weight", {P::H}));
        shard1_ts.push_back(make_f32_tensor(p + "attn_output.weight", {static_cast<int64_t>(P::H * P::HD), P::E}));

        if (il == 2u || il == 8u || il == 14u) {
            shard1_ts.push_back(make_f32_tensor(p + "attn_compressor_norm.weight", {P::HD}));
            shard1_ts.push_back(make_f32_tensor(p + "attn_compressor_kv.weight", {P::E, P::HD}));
            shard1_ts.push_back(make_f32_tensor(p + "indexer.k_norm.weight", {P::ID}));
            shard1_ts.push_back(make_f32_tensor(p + "indexer.attn_k.weight", {P::HD, P::ID}));
            shard1_ts.push_back(make_f32_tensor(p + "indexer.proj.weight", {P::E, P::IH}));
            shard1_ts.push_back(make_f32_tensor(p + "indexer.attn_q_b.weight",
                                                {P::QR, static_cast<int64_t>(P::IH * P::ID)}));
        }

        if (il == 1u || il == 14u) {
            shard1_ts.push_back(make_f32_tensor(
                p + "engram_kv.weight",
                {static_cast<int64_t>(P::EG_COLS * P::EG_DIM), static_cast<int64_t>((P::HC + 1u) * P::E)}));
            if (!(opt.omit_layer14_gate && il == 14u)) {
                shard1_ts.push_back(make_f32_tensor(p + "engram_gate.weight", {P::E, P::HC}));
            }
        }

        shard1_ts.push_back(make_f32_tensor(p + "ffn_gate_inp.weight", {P::E, P::NE}));
        shard1_ts.push_back(make_f32_tensor(p + "exp_probs_b.bias", {P::NE}));
        shard1_ts.push_back(make_f32_tensor(p + "ffn_gate_exps.weight", {P::E, P::FF, P::NE}));
        shard1_ts.push_back(make_f32_tensor(p + "ffn_up_exps.weight", {P::E, P::FF, P::NE}));
        shard1_ts.push_back(make_f32_tensor(p + "ffn_down_exps.weight", {P::FF, P::E, P::NE}));
        shard1_ts.push_back(make_f32_tensor(p + "ffn_gate_shexp.weight", {P::E, P::FF}));
        shard1_ts.push_back(make_f32_tensor(p + "ffn_up_shexp.weight", {P::E, P::FF}));
        shard1_ts.push_back(make_f32_tensor(p + "ffn_down_shexp.weight", {P::FF, P::E}));
    }

    if (opt.layout == P::Layout::LayerLocalEngram) {
        TensorDef e1;
        e1.name = "blk.1.engram_embd.weight";
        e1.ne = {P::EG_DIM, static_cast<int64_t>(out.part0_rows)};
        e1.type = opt.embd_type;
        e1.bytes.assign(out.table_raw.begin(), out.table_raw.begin() + static_cast<std::ptrdiff_t>(out.part0_rows * row_b));

        TensorDef e14;
        e14.name = "blk.14.engram_embd.weight";
        e14.ne = {P::EG_DIM, static_cast<int64_t>(out.part1_rows)};
        e14.type = opt.embd_type;
        e14.bytes.assign(out.table_raw.begin() + static_cast<std::ptrdiff_t>(out.part0_rows * row_b),
                         out.table_raw.end());
        shard2_ts.push_back(std::move(e1));
        shard2_ts.push_back(std::move(e14));
    } else {
        TensorDef shared;
        shared.name = "per_layer_token_embd.weight";
        shared.ne = {P::EG_DIM, static_cast<int64_t>(out.total_rows)};
        shared.type = opt.embd_type;
        if (opt.truncate_mxfp8_payload) {
            // Write only scalar 256 B/row (short by 8 B/row) to simulate truncated MXFP8 shard!
            shared.bytes.assign(out.table_raw.begin(),
                                out.table_raw.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(P::EG_DIM) * out.total_rows));
        } else {
            shared.bytes = out.table_raw;
        }
        shard2_ts.push_back(std::move(shared));
    }

    out.total_tensors = shard1_ts.size() + shard2_ts.size();
    if (opt.multi_shard) {
        kv.u16("split.no", 0);
        kv.u16("split.count", 2);
        kv.u64("split.tensors.count", static_cast<uint64_t>(out.total_tensors));

        KvWriter kv2;
        kv2.u16("split.no", 1);
        kv2.u16("split.count", 2);
        kv2.u64("split.tensors.count", static_cast<uint64_t>(out.total_tensors));

        out.shard1_path = dir.file(stem + "-00001-of-00002.gguf");
        const std::string shard2_path = dir.file(stem + "-00002-of-00002.gguf");
        write_file(out.shard1_path, make_gguf(kv, shard1_ts));
        write_file(shard2_path, make_gguf(kv2, shard2_ts));
    } else {
        for (auto & t : shard2_ts) shard1_ts.push_back(std::move(t));
        out.shard1_path = dir.file(stem + ".gguf");
        write_file(out.shard1_path, make_gguf(kv, shard1_ts));
    }
    return out;
}

std::vector<float> run_cpu_sequence(const std::string & path, const std::vector<uint32_t> & prefill,
                                    uint32_t decode_tok, maya::ds4::real_config * cfg_out = nullptr) {
    auto src = maya::loader::gguf_source::open(path);
    auto files = maya::loader::make_model_files(*src);
    const auto cfg = maya::ds4::parse_real_metadata(src->view());
    if (cfg_out) *cfg_out = cfg;

    maya::loader::Paths paths{};
    auto reg = maya::loader::builtin_registry(paths);
    maya_file_view fv{sizeof fv, "gguf", "deepseek41", nullptr, nullptr};
    auto mod = reg.select(fv);
    auto inst = maya::loader::create(mod, nullptr, &files->files);
    const auto geom = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, files->files.n_layer);
    require(binder.bind(mod, inst.get(), geom) == 0, "binder.bind failed: " + binder.error());

    // Verify 100% tensor mapping (0 unmapped).
    const auto bound_names = binder.bound_tensor_names();
    std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
    size_t unmapped = 0;
    for (const auto & t : src->file().tensors()) {
        if (bound_set.find(t.name) == bound_set.end()) {
            ++unmapped;
            std::fprintf(stderr, "Unmapped tensor: %s\n", t.name.c_str());
        }
    }
    require(unmapped == 0, "expected 0 unmapped tensors in " + path);

    maya::e2e::cpu_model model(mod, inst.get(), *src, binder, files->files.n_layer, geom);
    auto logits0 = model.forward(prefill.data(), static_cast<uint32_t>(prefill.size()));
    auto logits1 = model.forward(&decode_tok, 1u);
    require(logits0.size() == Ds4FixtureParams::V && logits1.size() == Ds4FixtureParams::V, "logits size");
    logits0.insert(logits0.end(), logits1.begin(), logits1.end());
    return logits0;
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size(), "vector size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite logit");
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

void verify_bounded_table_reads(const std::string & path, const BuiltDs4Fixture & fx, bool is_mxfp8) {
    auto src = maya::loader::gguf_source::open(path);
    const q4::gguf_tensor * t = src->file().tensor("per_layer_token_embd.weight");
    require(t != nullptr, "per_layer_token_embd.weight present");

    const uint32_t head_dim = Ds4FixtureParams::EG_DIM;
    const uint64_t expected_rb = is_mxfp8 ? 264ull : 272ull;
    const uint64_t expected_nbytes = expected_rb * static_cast<uint64_t>(fx.total_rows);
    require(t->nbytes == expected_nbytes, "tensor nbytes matches physical row stride");
    require(maya::loader::gguf_source::is_packed_mxfp8_tensor(*t) == is_mxfp8, "is_packed_mxfp8_tensor match");
    require(maya::loader::gguf_source::effective_tensor_row_bytes(*t) == expected_rb, "effective_tensor_row_bytes match");

    maya::side::table_desc desc{};
    desc.struct_size = sizeof desc;
    desc.kind = 2;
    desc.type = is_mxfp8 ? maya::side::row_mxfp8 : maya::side::row_q8_0;
    desc.rows = fx.total_rows;
    desc.values = head_dim;
    desc.encoded = static_cast<uint32_t>(expected_rb);
    desc.scale = 1.0f;
    desc.flags = 0u;

    const std::vector<uint32_t> probe_rows = {
        0u,
        1u,
        fx.part0_rows - 1u,
        fx.part0_rows,
        fx.total_rows - 2u,
        fx.total_rows - 1u,
    };

    // 1. Bounded memory_source Reader using t->nbytes.
    maya::side::Reader mem_reader(desc, maya::side::memory_source(t->data, t->nbytes), 0u);
    std::vector<float> mem_dec(probe_rows.size() * head_dim, 0.0f);
    mem_reader.gather(probe_rows.data(), probe_rows.size(), mem_dec.data(), true);

    // 2. Bounded file_source_at Reader over shard 2 at t->file_offset.
    require(t->part < src->file().n_parts(), "valid tensor shard part index");
    std::string ferr;
    auto file_reader = maya::side::open_file_at(src->file().part_path(t->part).c_str(), t->file_offset, desc, 0u, false,
                                                &ferr);
    require(file_reader != nullptr, "open_file_at succeeded: " + ferr);
    std::vector<float> file_dec(probe_rows.size() * head_dim, 0.0f);
    file_reader->gather(probe_rows.data(), probe_rows.size(), file_dec.data(), true);

    // 3. Compare every probed row against exact reference decoder (0 rejected reads).
    std::vector<float> ref(head_dim, 0.0f);
    for (size_t i = 0; i < probe_rows.size(); ++i) {
        const uint32_t r = probe_rows[i];
        const uint8_t * raw_row = fx.table_raw.data() + static_cast<size_t>(r) * static_cast<size_t>(expected_rb);
        if (is_mxfp8) {
            decode_mxfp8_row_ref(raw_row, ref.data(), head_dim);
        } else {
            maya::side::decode_row(maya::side::row_q8_0, head_dim, raw_row, 1.0f, ref.data());
        }
        const float * got_mem = mem_dec.data() + i * head_dim;
        const float * got_file = file_dec.data() + i * head_dim;
        for (uint32_t d = 0; d < head_dim; ++d) {
            require(got_mem[d] == ref[d], "memory_source decode mismatch on row " + std::to_string(r));
            require(got_file[d] == ref[d], "file_source_at decode mismatch on row " + std::to_string(r));
        }
    }
}

void verify_inspect_ok(const std::string & path, size_t expected_tensors) {
    const auto ir = maya::exec::inspect_model(path);
    require(ir.module.matched && ir.module.id == "ds4", "inspect matched ds4: " + ir.module.error);
    require(ir.tensor_map.ok, "inspect tensor_map.ok: " + ir.tensor_map.error);
    require(ir.tensor_map.total_tensors == expected_tensors, "inspect total_tensors");
    require(ir.tensor_map.unmapped_tensors == 0,
            "inspect unmapped_tensors == 0 (got " + std::to_string(ir.tensor_map.unmapped_tensors) + ")");
    require(ir.tensor_map.bound_unique_tensors == expected_tensors, "inspect bound_unique_tensors");
}

void verify_loud_failure(const std::string & label, const std::string & path, bool expect_open_failure = false) {
    // 1. inspect_model must fail loudly (either throw or return tensor_map.ok == false).
    bool inspect_failed = false;
    try {
        const auto ir = maya::exec::inspect_model(path);
        inspect_failed = !ir.tensor_map.ok || !ir.module.matched;
    } catch (const std::exception &) {
        inspect_failed = true;
    }
    require(inspect_failed, label + ": inspect_model must fail loudly");

    // 2. gguf_source::open + parse_real_metadata + bind + cpu_model must throw.
    bool loader_failed = false;
    try {
        auto src = maya::loader::gguf_source::open(path);
        if (expect_open_failure) {
            require(false, label + ": expected gguf_source::open to fail loudly");
        }
        (void) maya::ds4::parse_real_metadata(src->view());
    } catch (const std::exception &) {
        loader_failed = true;
    }
    require(loader_failed, label + ": loader/parse_real_metadata must throw loudly");
}

void test_genuine_scalar_f8_e4m3_preserved(const TempDir & dir) {
    // Ensure a genuine 1 B/elem F8_E4M3 table on a non-DS4 architecture (e.g. Hy4.1-Flash)
    // is NEVER misclassified as 33 B/32 packed MXFP8.
    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.block_count", 1);
    kv.u32("hy_v4_flash.embedding_length", 64);
    kv.u32("hy_v4_flash.attention.head_count", 2);

    TensorDef ple;
    ple.name = "per_layer_token_embd.weight";
    ple.ne = {256, 32};
    ple.type = q4::T_F8_E4M3;
    ple.bytes.assign(256u * 32u, 0x38u);  // genuine 1 B/elem: 8192 bytes

    const std::string path = dir.file("hy4_scalar_f8.gguf");
    write_file(path, make_gguf(kv, {ple}));

    auto src = maya::loader::gguf_source::open(path);
    const q4::gguf_tensor * t = src->file().tensor("per_layer_token_embd.weight");
    require(t != nullptr, "hy4 scalar F8 tensor present");
    require(t->nbytes == 256ull * 32ull, "hy4 scalar F8 nbytes preserved (8192 B)");
    require(!maya::loader::gguf_source::is_packed_mxfp8_tensor(*t), "hy4 scalar F8 not flagged as packed MXFP8");
    require(maya::loader::gguf_source::effective_tensor_row_bytes(*t) == 256ull, "hy4 scalar F8 row_bytes == 256");
}

}  // namespace

int main() {
    try {
        TempDir dir;
        const std::vector<uint32_t> prefill_toks = {0u, 3u, 7u, 11u, 19u};
        const uint32_t decode_tok = 25u;

        // 1. UD-Q8_K_XL (type 43 packed MXFP8, 264 B/row): shared global offsets vs per-layer offsets vs layer-local.
        Ds4FixtureParams p_local_q8{};
        p_local_q8.layout = Ds4FixtureParams::Layout::LayerLocalEngram;
        p_local_q8.embd_type = q4::T_F8_E4M3;
        const auto fx_local_q8 = build_ds4_fixture(dir, "ds4_local_q8", p_local_q8);
        verify_inspect_ok(fx_local_q8.shard1_path, fx_local_q8.total_tensors);
        const auto logits_local_q8 = run_cpu_sequence(fx_local_q8.shard1_path, prefill_toks, decode_tok);

        Ds4FixtureParams p_global_q8{};
        p_global_q8.layout = Ds4FixtureParams::Layout::SharedPleGlobalOffsets;
        p_global_q8.embd_type = q4::T_F8_E4M3;
        const auto fx_global_q8 = build_ds4_fixture(dir, "ds4_unsloth_ud_q8_global", p_global_q8);
        verify_inspect_ok(fx_global_q8.shard1_path, fx_global_q8.total_tensors);
        verify_bounded_table_reads(fx_global_q8.shard1_path, fx_global_q8, /*is_mxfp8=*/true);
        maya::ds4::real_config cfg_global_q8{};
        const auto logits_global_q8 = run_cpu_sequence(fx_global_q8.shard1_path, prefill_toks, decode_tok, &cfg_global_q8);
        require(cfg_global_q8.engram_layers == std::vector<uint32_t>({1u, 14u}), "global q8 engram layers");
        require(cfg_global_q8.engram_shared_table && cfg_global_q8.engram_offsets_global, "global q8 shared flags");
        require(cfg_global_q8.engram_embd_rows == std::vector<int64_t>({fx_global_q8.part0_rows, fx_global_q8.part1_rows}),
                "global q8 derived partition row counts");
        require(cfg_global_q8.engram_base_offsets == std::vector<int64_t>({0, 0}), "global q8 base offsets");
        const float diff_global_q8 = max_abs_diff(logits_global_q8, logits_local_q8);
        require(diff_global_q8 == 0.0f, "UD-Q8_K_XL global PLE parity diff=" + std::to_string(diff_global_q8));

        Ds4FixtureParams p_perlayer_q8{};
        p_perlayer_q8.layout = Ds4FixtureParams::Layout::SharedPlePerLayerOffsets;
        p_perlayer_q8.embd_type = q4::T_F8_E4M3;
        const auto fx_perlayer_q8 = build_ds4_fixture(dir, "ds4_unsloth_ud_q8_perlayer", p_perlayer_q8);
        verify_inspect_ok(fx_perlayer_q8.shard1_path, fx_perlayer_q8.total_tensors);
        verify_bounded_table_reads(fx_perlayer_q8.shard1_path, fx_perlayer_q8, /*is_mxfp8=*/true);
        maya::ds4::real_config cfg_perlayer_q8{};
        const auto logits_perlayer_q8 =
            run_cpu_sequence(fx_perlayer_q8.shard1_path, prefill_toks, decode_tok, &cfg_perlayer_q8);
        require(cfg_perlayer_q8.engram_shared_table && !cfg_perlayer_q8.engram_offsets_global,
                "per-layer q8 shared flags");
        require(cfg_perlayer_q8.engram_base_offsets == std::vector<int64_t>({0, fx_perlayer_q8.part0_rows}),
                "per-layer q8 base offsets");
        const float diff_perlayer_q8 = max_abs_diff(logits_perlayer_q8, logits_local_q8);
        require(diff_perlayer_q8 == 0.0f, "UD-Q8_K_XL per-layer PLE parity diff=" + std::to_string(diff_perlayer_q8));

        // 2. UD-Q4_K_XL (Q8_0 type 8, 272 B/row): shared global & per-layer offsets vs layer-local.
        Ds4FixtureParams p_local_q4{};
        p_local_q4.layout = Ds4FixtureParams::Layout::LayerLocalEngram;
        p_local_q4.embd_type = q4::T_Q8_0;
        const auto fx_local_q4 = build_ds4_fixture(dir, "ds4_local_q4", p_local_q4);
        verify_inspect_ok(fx_local_q4.shard1_path, fx_local_q4.total_tensors);
        const auto logits_local_q4 = run_cpu_sequence(fx_local_q4.shard1_path, prefill_toks, decode_tok);

        Ds4FixtureParams p_global_q4{};
        p_global_q4.layout = Ds4FixtureParams::Layout::SharedPleGlobalOffsets;
        p_global_q4.embd_type = q4::T_Q8_0;
        const auto fx_global_q4 = build_ds4_fixture(dir, "ds4_unsloth_ud_q4_global", p_global_q4);
        verify_inspect_ok(fx_global_q4.shard1_path, fx_global_q4.total_tensors);
        verify_bounded_table_reads(fx_global_q4.shard1_path, fx_global_q4, /*is_mxfp8=*/false);
        const auto logits_global_q4 = run_cpu_sequence(fx_global_q4.shard1_path, prefill_toks, decode_tok);
        const float diff_global_q4 = max_abs_diff(logits_global_q4, logits_local_q4);
        require(diff_global_q4 == 0.0f, "UD-Q4_K_XL global PLE parity diff=" + std::to_string(diff_global_q4));

        // 3. Genuine 1 B/elem F8_E4M3 table on Hy4.1-Flash must remain untouched.
        test_genuine_scalar_f8_e4m3_preserved(dir);

        // 4. Negative tests: loud failure on unbound/incomplete Engram tensors or metadata.
        {
            Ds4FixtureParams bad = p_global_q8;
            bad.omit_layer_list = true;
            const auto fx = build_ds4_fixture(dir, "ds4_bad_no_layers", bad);
            verify_loud_failure("missing engram.layers and ple.layers", fx.shard1_path);
        }
        {
            Ds4FixtureParams bad = p_global_q8;
            bad.partial_layer_list = true;
            const auto fx = build_ds4_fixture(dir, "ds4_bad_partial_layers", bad);
            verify_loud_failure("partial ple.layers missing blk.14", fx.shard1_path);
        }
        {
            Ds4FixtureParams bad = p_global_q8;
            bad.omit_layer14_gate = true;
            const auto fx = build_ds4_fixture(dir, "ds4_bad_no_gate14", bad);
            verify_loud_failure("missing blk.14.engram_gate.weight", fx.shard1_path);
        }
        {
            Ds4FixtureParams bad = p_global_q8;
            bad.truncate_head_offsets = true;
            const auto fx = build_ds4_fixture(dir, "ds4_bad_trunc_offsets", bad);
            verify_loud_failure("truncated ple.head_offsets", fx.shard1_path);
        }
        {
            Ds4FixtureParams bad = p_global_q8;
            bad.overflow_head_offsets = true;
            const auto fx = build_ds4_fixture(dir, "ds4_bad_oob_offsets", bad);
            verify_loud_failure("out-of-bounds ple.head_offsets", fx.shard1_path);
        }
        {
            Ds4FixtureParams bad = p_global_q8;
            bad.truncate_mxfp8_payload = true;
            const auto fx = build_ds4_fixture(dir, "ds4_bad_trunc_mxfp8", bad);
            verify_loud_failure("truncated 264-byte MXFP8 shard", fx.shard1_path, /*expect_open_failure=*/true);
        }

        std::puts("PASS: test_v205_2522_ds4_ple_engram (UD-Q8_K_XL 264B MXFP8 global+per-layer, UD-Q4_K_XL 272B Q8_0, scalar F8 preserved, 6 loud-failure negative cases)");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
}
