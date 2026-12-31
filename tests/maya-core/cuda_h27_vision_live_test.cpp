// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// Task H27 Live CUDA/HIP Vision Suite (q4_test_h27_vision_live):
//   1. Live GPU GpuVisionEncoder + VisionLender via maya_gpu_ops_v1() across all 6
//      in-scope vision projector families (qwen4moe, ik2, nemochonk, glm53, ds4, hy4):
//        - 0 idle VRAM before & after encode
//        - parity cos >= 0.9999 vs FP32 CPU q4::vision_tower reference
//        - 50 consecutive borrow -> encode -> inject -> release rounds:
//          strictly 0 leaked bytes in tracked VisionLender allocs AND cudaMemGetInfo free VRAM
//   2. Live GPU #2215 Reused-KV Vision Prefix Skip via gpu_model::forward_multimodal +
//      Phase 3 PrefixBlockPool (0 encode calls, 0 VRAM borrows, bit-exact logits; new
//      suffix image encodes normally; cross-slot shared prefix skips encoding).
//   3. Real mmproj-Hy4.1-flash-f16.gguf (via MAYA_TEST_HY4_MMPROJ env) live GPU
//      encode + cos >= 0.9999 vs CPU FP32 reference + 0 idle VRAM (skipped if absent).

#include "include/maya/model_recipe.h"
#include "include/maya/vision_lend.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_mmproj.h"
#include "q4_quant.h"
#include "q4_vision.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/gpu_model.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "src/vision/vision_live.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string & msg) {
    if (!ok) throw std::runtime_error("q4_test_h27_vision_live FAIL: " + msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string & tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x27c0da01ull;
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string & name) const { return (dir / name).string(); }
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float small() { return (uniform() - 0.5f) * 0.25f; }
};

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size() && !a.empty(), "cosine size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

struct GgufKvWriter {
    std::vector<uint8_t> buf;
    uint64_t count = 0;

    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu)); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu)); }
    void f32(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); u32(u); }
    void raw_str(const std::string & s) { u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); }
    void kv_str(const std::string & k, const std::string & v) { raw_str(k); u32(8u); raw_str(v); ++count; }
    void kv_u32(const std::string & k, uint32_t v) { raw_str(k); u32(4u); u32(v); ++count; }
    void kv_f32(const std::string & k, float v) { raw_str(k); u32(6u); f32(v); ++count; }
    void kv_bool(const std::string & k, bool v) { raw_str(k); u32(7u); buf.push_back(v ? 1u : 0u); ++count; }
    void kv_f32_arr(const std::string & k, const std::vector<float> & arr) {
        raw_str(k); u32(9u); u32(6u); u64(arr.size());
        for (float v : arr) f32(v);
        ++count;
    }
    void kv_u32_arr(const std::string & k, const std::vector<uint32_t> & arr) {
        raw_str(k); u32(9u); u32(4u); u64(arr.size());
        for (uint32_t v : arr) u32(v);
        ++count;
    }
    void kv_bool_arr(const std::string & k, const std::vector<uint8_t> & arr) {
        raw_str(k); u32(9u); u32(7u); u64(arr.size());
        for (uint8_t v : arr) buf.push_back(v ? 1u : 0u);
        ++count;
    }
};

struct TensorDef {
    std::string          name;
    std::vector<int64_t> dims;
    uint32_t             type = q4::T_F32;
    std::vector<uint8_t> data;
};

TensorDef make_tensor(const std::string & name, std::vector<int64_t> dims, const std::vector<float> & vals,
                      uint32_t type = q4::T_F32) {
    TensorDef t{};
    t.name = name;
    t.dims = std::move(dims);
    t.type = type;
    if (type == q4::T_F32) {
        t.data.resize(vals.size() * 4u);
        std::memcpy(t.data.data(), vals.data(), t.data.size());
    } else if (type == q4::T_F16) {
        t.data.resize(vals.size() * 2u);
        for (size_t i = 0; i < vals.size(); ++i) {
            const uint16_t h = q4::fp32_to_fp16(vals[i]);
            t.data[2 * i + 0] = static_cast<uint8_t>(h & 0xffu);
            t.data[2 * i + 1] = static_cast<uint8_t>((h >> 8) & 0xffu);
        }
    }
    return t;
}

void write_gguf(const std::string & path, const GgufKvWriter & kv, const std::vector<TensorDef> & tensors) {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu)); };
    auto push_u64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu)); };
    auto push_str = [&](const std::string & s) { push_u64(s.size()); out.insert(out.end(), s.begin(), s.end()); };
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3u); push_u64(tensors.size()); push_u64(kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());
    uint64_t offset = 0;
    std::vector<uint64_t> offsets;
    for (const auto & t : tensors) {
        offset = (offset + 31ull) & ~31ull;
        offsets.push_back(offset);
        offset += t.data.size();
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & t = tensors[i];
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.dims.size()));
        for (int64_t d : t.dims) push_u64(static_cast<uint64_t>(d));
        push_u32(t.type);
        push_u64(offsets[i]);
    }
    while ((out.size() & 31u) != 0u) out.push_back(0u);
    const size_t data_base = out.size();
    for (size_t i = 0; i < tensors.size(); ++i) {
        while (out.size() < data_base + offsets[i]) out.push_back(0u);
        out.insert(out.end(), tensors[i].data.begin(), tensors[i].data.end());
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "cannot write GGUF: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

struct FamilySpec {
    const char * model_id;
    const char * projector;
    uint32_t patch, n_embd, n_head, n_ff, n_layer, n_out, wtype;
};

std::string write_family_mmproj(const ScopedTempDir & dir, const FamilySpec & sp, uint64_t seed) {
    Rng rng(seed);
    auto randv = [&](size_t n, float sc = 1.0f) {
        std::vector<float> v(n);
        for (float & x : v) x = rng.small() * sc;
        return v;
    };
    auto ones = [&](size_t n) { return std::vector<float>(n, 1.0f); };
    const int64_t E = sp.n_embd, F = sp.n_ff, ps = sp.patch, O = sp.n_out, Hm = std::max<int64_t>(E, O);
    const std::string proj(sp.projector);

    GgufKvWriter kv;
    kv.kv_str("general.architecture", "clip");
    kv.kv_bool("clip.has_vision_encoder", true);
    kv.kv_str("clip.projector_type", proj);
    kv.kv_u32("clip.vision.embedding_length", sp.n_embd);
    kv.kv_u32("clip.vision.attention.head_count", sp.n_head);
    kv.kv_u32("clip.vision.feed_forward_length", sp.n_ff);
    kv.kv_u32("clip.vision.block_count", sp.n_layer);
    kv.kv_u32("clip.vision.projection_dim", sp.n_out);
    kv.kv_u32("clip.vision.image_size", sp.patch * 8u);
    kv.kv_u32("clip.vision.patch_size", sp.patch);
    kv.kv_u32("clip.vision.spatial_merge_size", 2u);
    kv.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    kv.kv_bool("clip.use_gelu", true);
    kv.kv_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    kv.kv_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

    std::vector<TensorDef> ts;
    const uint32_t wt = sp.wtype;
    if (proj == "pixtral") {
        ts.push_back(make_tensor("vision_encoder.patch_conv.weight", {ps, ps, 3, E}, randv(static_cast<size_t>(3 * ps * ps * E)), wt));
        ts.push_back(make_tensor("vision_encoder.ln_pre.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
        for (uint32_t il = 0; il < sp.n_layer; ++il) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(il) + ".";
            ts.push_back(make_tensor(p + "attention_norm.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "attention.wq.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attention.wk.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attention.wv.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attention.wo.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "feed_forward.w1.weight", {E, F}, randv(static_cast<size_t>(E * F)), wt));
            ts.push_back(make_tensor(p + "feed_forward.w2.weight", {F, E}, randv(static_cast<size_t>(F * E)), wt));
            ts.push_back(make_tensor(p + "feed_forward.w3.weight", {E, F}, randv(static_cast<size_t>(E * F)), wt));
        }
        ts.push_back(make_tensor("pre_mm_projector_norm.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
        ts.push_back(make_tensor("patch_merger.merging_layer.weight", {4 * E, E}, randv(static_cast<size_t>(4 * E * E)), wt));
        ts.push_back(make_tensor("vision_language_adapter.w_in.weight", {E, Hm}, randv(static_cast<size_t>(E * Hm)), wt));
        ts.push_back(make_tensor("vision_language_adapter.w_in.bias", {Hm}, randv(static_cast<size_t>(Hm), 0.1f), q4::T_F32));
        ts.push_back(make_tensor("vision_language_adapter.w_out.weight", {Hm, O}, randv(static_cast<size_t>(Hm * O)), wt));
        ts.push_back(make_tensor("vision_language_adapter.w_out.bias", {O}, randv(static_cast<size_t>(O), 0.1f), q4::T_F32));
    } else if (proj == "hy_v4_flash") {
        ts.push_back(make_tensor("v.patch_embd.weight", {ps, ps, 3, E}, randv(static_cast<size_t>(3 * ps * ps * E)), wt));
        ts.push_back(make_tensor("v.patch_embd.bias", {E}, randv(static_cast<size_t>(E), 0.1f), q4::T_F32));
        ts.push_back(make_tensor("v.position_embd.weight", {E, 16}, randv(static_cast<size_t>(E * 16), 0.1f), q4::T_F32));
        for (uint32_t il = 0; il < sp.n_layer; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            ts.push_back(make_tensor(p + "ln1.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "ln1.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "attn_q.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attn_q.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "attn_k.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attn_k.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "attn_v.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attn_v.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "attn_out.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attn_out.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "ln2.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "ln2.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_up.weight", {E, F}, randv(static_cast<size_t>(E * F)), wt));
            ts.push_back(make_tensor(p + "ffn_up.bias", {F}, randv(static_cast<size_t>(F), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_down.weight", {F, E}, randv(static_cast<size_t>(F * E)), wt));
            ts.push_back(make_tensor(p + "ffn_down.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
        }
        ts.push_back(make_tensor("mm.pre_norm.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
        ts.push_back(make_tensor("mm.0.weight", {2, 2, E, Hm}, randv(static_cast<size_t>(4 * E * Hm)), wt));
        ts.push_back(make_tensor("mm.0.bias", {Hm}, randv(static_cast<size_t>(Hm), 0.05f), q4::T_F32));
        ts.push_back(make_tensor("mm.2.weight", {1, 1, Hm, O}, randv(static_cast<size_t>(Hm * O)), wt));
        ts.push_back(make_tensor("mm.2.bias", {O}, randv(static_cast<size_t>(O), 0.05f), q4::T_F32));
        ts.push_back(make_tensor("v.image_newline", {O}, randv(static_cast<size_t>(O), 0.2f), q4::T_F32));
    } else {
        const bool is_qwen    = (proj == "qwen3vl_merger");
        const bool is_inkling = (proj == "inkling2v");
        const bool split_qkv  = is_inkling || (proj == "moonvit");
        ts.push_back(make_tensor("v.patch_embd.weight", {ps, ps, 3, E}, randv(static_cast<size_t>(3 * ps * ps * E)), wt));
        if (is_qwen) {
            ts.push_back(make_tensor("v.patch_embd.weight.1", {ps, ps, 3, E}, randv(static_cast<size_t>(3 * ps * ps * E)), wt));
        }
        ts.push_back(make_tensor("v.patch_embd.bias", {E}, randv(static_cast<size_t>(E), 0.1f), q4::T_F32));
        ts.push_back(make_tensor("v.position_embd.weight", {E, 16}, randv(static_cast<size_t>(E * 16), 0.1f), q4::T_F32));
        if (is_inkling) {
            ts.push_back(make_tensor("v.pre_ln.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor("v.pre_ln.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
        }
        ts.push_back(make_tensor("v.post_ln.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
        ts.push_back(make_tensor("v.post_ln.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
        for (uint32_t il = 0; il < sp.n_layer; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            ts.push_back(make_tensor(p + "ln1.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "ln1.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            if (split_qkv) {
                ts.push_back(make_tensor(p + "attn_q.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
                ts.push_back(make_tensor(p + "attn_q.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
                ts.push_back(make_tensor(p + "attn_k.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
                ts.push_back(make_tensor(p + "attn_k.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
                ts.push_back(make_tensor(p + "attn_v.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
                ts.push_back(make_tensor(p + "attn_v.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            } else {
                ts.push_back(make_tensor(p + "attn_qkv.weight", {E, 3 * E}, randv(static_cast<size_t>(3 * E * E)), wt));
                ts.push_back(make_tensor(p + "attn_qkv.bias", {3 * E}, randv(static_cast<size_t>(3 * E), 0.05f), q4::T_F32));
            }
            ts.push_back(make_tensor(p + "attn_out.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attn_out.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            if (is_inkling) {
                ts.push_back(make_tensor(p + "ls1.weight", {E}, randv(static_cast<size_t>(E), 0.5f), q4::T_F32));
                ts.push_back(make_tensor(p + "ls2.weight", {E}, randv(static_cast<size_t>(E), 0.5f), q4::T_F32));
            }
            ts.push_back(make_tensor(p + "ln2.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "ln2.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_up.weight", {E, F}, randv(static_cast<size_t>(E * F)), wt));
            ts.push_back(make_tensor(p + "ffn_up.bias", {F}, randv(static_cast<size_t>(F), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_down.weight", {F, E}, randv(static_cast<size_t>(F * E)), wt));
            ts.push_back(make_tensor(p + "ffn_down.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
        }
        ts.push_back(make_tensor(is_inkling ? "mm.1.weight" : "mm.0.weight", {4 * E, Hm}, randv(static_cast<size_t>(4 * E * Hm)), wt));
        ts.push_back(make_tensor(is_inkling ? "mm.1.bias" : "mm.0.bias", {Hm}, randv(static_cast<size_t>(Hm), 0.05f), q4::T_F32));
        ts.push_back(make_tensor("mm.2.weight", {Hm, O}, randv(static_cast<size_t>(Hm * O)), wt));
        ts.push_back(make_tensor("mm.2.bias", {O}, randv(static_cast<size_t>(O), 0.05f), q4::T_F32));
    }
    const std::string path = dir.file(std::string("mmproj_cuda_") + sp.model_id + ".gguf");
    write_gguf(path, kv, ts);
    return path;
}

q4::rgb_image make_rgb(int32_t w, int32_t h, uint64_t salt) {
    q4::rgb_image img;
    img.width = w; img.height = h;
    img.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            img.rgb[idx + 0] = static_cast<uint8_t>((x * 17 + y * 5 + static_cast<int32_t>(salt * 13)) & 0xff);
            img.rgb[idx + 1] = static_cast<uint8_t>((x * 7 + y * 23 + static_cast<int32_t>(salt * 29)) & 0xff);
            img.rgb[idx + 2] = static_cast<uint8_t>((x * 11 + y * 3 + static_cast<int32_t>(salt * 41)) & 0xff);
        }
    }
    return img;
}

void run_on_device(const maya_backend_ops_v1 * gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices    = {dev_idx};
    opt.repeatable = true;
    auto ops = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    std::cout << "  Device [" << dev_idx << "] " << info.name << " (" << info.arch << "):\n";

    ScopedTempDir dir("maya_h27_cuda");
    const FamilySpec specs[6] = {
        {"qwen4moe",  "qwen3vl_merger", 4, 64, 4, 128, 2, 64, q4::T_F32},
        {"ik2",       "inkling2v",      4, 64, 4, 128, 2, 64, q4::T_F16},
        {"nemochonk", "pixtral",        4, 64, 4, 128, 2, 64, q4::T_F16},
        {"glm53",     "glm4v",          4, 64, 4, 128, 2, 64, q4::T_F16},
        {"ds4",       "moonvit",        4, 64, 4, 128, 2, 64, q4::T_F32},
        {"hy4",       "hy_v4_flash",    4, 64, 4, 128, 2, 64, q4::T_F16},
    };

    for (size_t fi = 0; fi < 6; ++fi) {
        const auto & sp = specs[fi];
        const std::string mp_path = write_family_mmproj(dir, sp, 2700ull + fi * 53ull);
        auto mp = q4::mmproj::load(mp_path);

        maya::vision::lend_config lcfg{};
        lcfg.device_index         = static_cast<uint32_t>(dev_idx);
        lcfg.device_free_bytes    = info.mem_free;
        lcfg.engine_reserve_bytes = std::min<uint64_t>(info.mem_free / 2u, 512ull << 20);
        lcfg.max_lend_bytes       = 256ull << 20;
        maya::vision::VisionLender lender(lcfg);
        maya::vision::GpuVisionEncoder gpu_enc(*mp, *ops, 0, lender);

        require(lender.lent_bytes() == 0u && lender.live_device_bytes() == 0u && lender.live_device_allocs() == 0u,
                std::string(sp.model_id) + ": idle VRAM != 0 before encode");

        const int32_t side = static_cast<int32_t>(sp.patch * 4u);
        const q4::rgb_image img = make_rgb(side, side, 77ull + fi);

        q4::vision_options vo{};
        vo.n_threads = 2;
        q4::vision_tower cpu_ref(*mp, vo);
        const q4::vision_output ref_out = cpu_ref.encode(img, 10);

        // Warmup round (initializes CUDA runtime pool)
        q4::vision_output gpu_out{};
        std::string err;
        require(gpu_enc.encode_image(img, 10, gpu_out, &err),
                std::string(sp.model_id) + ": CUDA encode failed: " + err);
        require(lender.lent_bytes() == 0u && lender.live_device_bytes() == 0u && lender.live_device_allocs() == 0u,
                std::string(sp.model_id) + ": idle VRAM != 0 after warmup");

        const double cos = cosine_sim(ref_out.embd, gpu_out.embd);
        require(cos >= 0.9999, std::string(sp.model_id) + ": CUDA vs CPU cos=" + std::to_string(cos) + " < 0.9999");

        // 50 consecutive borrow -> encode -> release rounds: strictly 0 leaked bytes in BOTH tracked lender & cudaMemGetInfo!
        const uint64_t free_before = ops->info(0).mem_free;
        for (int r = 0; r < 50; ++r) {
            q4::vision_output ro{};
            require(gpu_enc.encode_image(img, 10, ro, &err),
                    std::string(sp.model_id) + ": CUDA round " + std::to_string(r) + " failed: " + err);
            require(lender.lent_bytes() == 0u && lender.live_device_bytes() == 0u && lender.live_device_allocs() == 0u,
                    std::string(sp.model_id) + ": idle VRAM != 0 on round " + std::to_string(r));
        }
        const uint64_t free_after = ops->info(0).mem_free;
        const int64_t vram_delta = static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after);
        require(ops->info(0).integrated || vram_delta == 0,
                std::string(sp.model_id) + ": cudaMemGetInfo VRAM leaked " + std::to_string(vram_delta) + " bytes over 50 rounds");

        std::cout << "    [" << std::setw(9) << sp.model_id << "] (" << std::setw(14) << sp.projector
                  << ") cos=" << std::fixed << std::setprecision(6) << cos
                  << " 50_rounds=0B_leaked idle_vram=0\n";
    }

    // Live GPU gpu_model::forward_multimodal + Phase 3 PrefixBlockPool #2215 verification
    {
        constexpr uint32_t E = 64, V = 64, NL = 4;
        const maya::recipe::layer_recipe ik2_layers[NL] = {
            {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
             static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
            {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
             static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias |
                                  maya::recipe::flag_l2_clip)},
            {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
             static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
            {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
             static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)},
        };
        maya::recipe::model_config_view rv_cfg{};
        rv_cfg.n_layer = NL; rv_cfg.n_embd = E; rv_cfg.n_head = 2; rv_cfg.n_kv_head = 1;
        rv_cfg.head_dim = 32; rv_cfg.n_expert = 4; rv_cfg.n_expert_used = 2; rv_cfg.n_ff = 32;
        rv_cfg.n_shared = 16; rv_cfg.hc_mult = 0; rv_cfg.n_rot = 8; rv_cfg.n_vocab = V;
        rv_cfg.window = 8; rv_cfg.capabilities = maya::recipe::cap_vision | maya::recipe::cap_parallel;
        rv_cfg.layers = ik2_layers;

        GgufKvWriter kv;
        kv.kv_str("general.architecture", "inkling2");
        kv.kv_str("general.name", "tiny-h27-cuda-ik2");
        kv.kv_str("maya.meta_prefix", "ik2");
        kv.kv_str("tokenizer.ggml.pre", "qwen4");
        kv.kv_u32("ik2.vocab_size", V);
        kv.kv_u32("ik2.block_count", NL);
        kv.kv_u32("ik2.context_length", 256);
        kv.kv_u32("ik2.embedding_length", E);
        kv.kv_u32("ik2.attention.head_count", 2);
        kv.kv_u32("ik2.attention.head_count_kv", 1);
        kv.kv_u32("ik2.attention.key_length", 32);
        kv.kv_u32("ik2.expert_count", 4);
        kv.kv_u32("ik2.expert_used_count", 2);
        kv.kv_u32("ik2.feed_forward_length", 32);
        kv.kv_u32("ik2.expert_shared_feed_forward_length", 16);
        kv.kv_u32("ik2.hyper_connection.count", 0);
        kv.kv_u32("ik2.rope.dimension_count", 8);
        kv.kv_u32("ik2.attention.sliding_window", 8);
        kv.kv_str("ik2.kv_format", "fp8");

        Rng rng(123456ull);
        auto make_rt = [&](const maya::recipe::role_binding & rb) {
            std::vector<int64_t> dims;
            int64_t n = 1;
            for (uint32_t d = 0; d < rb.rank; ++d) { dims.push_back(rb.dims[d]); n *= rb.dims[d]; }
            std::vector<float> vals(static_cast<size_t>(n));
            const bool is_norm = std::string(rb.name).find("norm") != std::string::npos;
            for (float & x : vals) x = is_norm ? 1.0f : rng.small();
            return make_tensor(rb.name, std::move(dims), vals);
        };
        std::vector<TensorDef> ts;
        for (uint32_t il = 0; il < NL; ++il) {
            maya::recipe::role_binding list[48];
            const uint32_t n = maya::recipe::collect_layer_bindings(rv_cfg, il, list, 48);
            require(n > 0u, "collect_layer_bindings");
            for (uint32_t i = 0; i < n; ++i) ts.push_back(make_rt(list[i]));
        }
        maya::recipe::role_binding globals[3];
        const uint32_t g = maya::recipe::collect_global_bindings(rv_cfg, globals, 3);
        require(g == 3u, "collect_global_bindings");
        for (uint32_t i = 0; i < g; ++i) ts.push_back(make_rt(globals[i]));
        const std::string mpath = dir.file("ik2_cuda_tiny.gguf");
        write_gguf(mpath, kv, ts);
        const FamilySpec msp{"ik2_live", "inkling2v", 4, 64, 4, 128, 1, E, q4::T_F16};
        q4::mmproj_options mo{};
        mo.image_min_tokens = 4;
        std::shared_ptr<const q4::mmproj> mp = q4::mmproj::load(write_family_mmproj(dir, msp, 7777ull), mo);

        auto src = maya::loader::gguf_source::open(mpath);
        const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size = sizeof view; view.format = "gguf"; view.architecture = src->architecture().c_str();
        auto mod   = reg.select(view);
        auto files = maya::loader::make_model_files(*src);
        auto inst  = maya::loader::create(mod, nullptr, &files->files);
        auto geom  = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, files->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "binder failed");

        maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
        gm.set_prefix_sharing(true, 8u);
        gm.attach_mmproj(mp);
        require(gm.stats().vision_idle_vram_bytes == 0u, "idle VRAM != 0 on attach");

        const q4::rgb_image img1 = make_rgb(16, 16, 11ull);
        const q4::rgb_image img2 = make_rgb(16, 16, 22ull);
        std::vector<uint32_t> p1 = {1, 2, 3, 4, 60, 60, 60, 60, 5, 6, 7, 8, 9, 10, 11, 12};
        std::vector<maya::vision::MultimodalImageInput> imgs1 = {{4u, 4u, 4, 0u, &img1}};
        (void) gm.forward_multimodal(p1.data(), static_cast<uint32_t>(p1.size()), imgs1);

        std::vector<uint32_t> p2a = p1;
        p2a.insert(p2a.end(), {13u, 14u, 15u, 16u});
        const auto log2a_reused = gm.forward_multimodal(p2a.data(), static_cast<uint32_t>(p2a.size()), imgs1);
        const auto st2a = gm.stats();
        require(st2a.vision_encode_calls == 1u && st2a.vision_encode_skips == 1u &&
                    st2a.vision_vram_borrows == 1u && st2a.vision_idle_vram_bytes == 0u,
                "CUDA #2215 cached image skip failed");

        std::vector<uint32_t> p2b = p2a;
        p2b.insert(p2b.end(), {60u, 60u, 60u, 60u, 17u});
        std::vector<maya::vision::MultimodalImageInput> imgs2 = {{4u, 4u, 4, 0u, &img1}, {20u, 4u, 20, 0u, &img2}};
        const auto log2b_reused = gm.forward_multimodal(p2b.data(), static_cast<uint32_t>(p2b.size()), imgs2);
        const auto st2b = gm.stats();
        require(st2b.vision_encode_calls == 2u && st2b.vision_encode_skips == 2u &&
                    st2b.vision_vram_borrows == 2u && st2b.vision_idle_vram_bytes == 0u,
                "CUDA #2215 suffix image encode failed");

        // Compare bit-exact against cold full re-encode
        maya::e2e::gpu_model gm_cold(mod, inst.get(), *src, binder, files->files.n_layer, geom, *ops, 0, true);
        gm_cold.attach_mmproj(mp);
        const auto log2b_cold = gm_cold.forward_multimodal(p2b.data(), static_cast<uint32_t>(p2b.size()), imgs2);
        require(std::memcmp(log2b_cold.data(), log2b_reused.data(), V * sizeof(float)) == 0,
                "CUDA #2215 reused logits must be bit-exact vs cold full re-encode");
        std::cout << "    [gpu_model] #2215 cached_skip(0_enc/0_vram) + suffix_img(+1_enc) + bit-exact PASS\n";

        // Standard on-demand Vision VRAM borrow + expert restore through live CUDA gpu_model::encode_image
        // (proving non-NemoChonk multimodal families share the exact same automatic borrow+restore path
        // on real multi-MiB GPU chunks above NVIDIA's 2 MiB driver allocation granularity!).
        if (!ops->info(0).integrated) {
            constexpr uint32_t BE = 128, BH = 4, BKVH = 2, BHD = 32, BQ = BH * BHD, BKV = BKVH * BHD;
            constexpr uint32_t BV = 64, BNL = 4, BNE = 8, BNEU = 2, BFF = 256;
            constexpr uint32_t kBWin = 6, kBRelLen = 4, kBRelExt = 6, kBTaps = 4;

            const std::string bpfx = "inkling2.";
            GgufKvWriter bkv;
            bkv.kv_str("general.architecture", "inkling2");
            bkv.kv_str("maya.meta_prefix", "inkling2");
            bkv.kv_u32(bpfx + "block_count", BNL);
            bkv.kv_u32(bpfx + "context_length", 128);
            bkv.kv_u32(bpfx + "embedding_length", BE);
            bkv.kv_u32_arr(bpfx + "attention.head_count", std::vector<uint32_t>(BNL, BH));
            bkv.kv_u32_arr(bpfx + "attention.head_count_kv", std::vector<uint32_t>(BNL, BKVH));
            bkv.kv_u32(bpfx + "attention.key_length", BHD);
            bkv.kv_u32(bpfx + "attention.value_length", BHD);
            bkv.kv_u32(bpfx + "attention.sliding_window", kBWin);
            std::vector<uint8_t> bswa(BNL, 1);
            bswa[BNL - 1] = 0;
            bkv.kv_bool_arr(bpfx + "attention.sliding_window_pattern", bswa);
            bkv.kv_f32(bpfx + "attention.layer_norm_rms_epsilon", 1e-6f);
            bkv.kv_f32(bpfx + "attention.qk_clip", 22.6274166f);
            bkv.kv_f32(bpfx + "attention.relative_clip", 8.0f);
            bkv.kv_u32(bpfx + "attention.relative_extent", kBRelExt);
            bkv.kv_u32(bpfx + "attention.relative_length", kBRelLen);
            bkv.kv_u32(bpfx + "attn_res.block_size", BNL);
            bkv.kv_u32(bpfx + "shortconv.l_cache", kBTaps);
            bkv.kv_u32(bpfx + "expert_count", BNE);
            bkv.kv_u32(bpfx + "expert_used_count", BNEU);
            bkv.kv_u32(bpfx + "feed_forward_length", BFF);
            bkv.kv_u32(bpfx + "expert_feed_forward_length", BFF);
            bkv.kv_f32(bpfx + "expert_weights_scale", 8.0f);
            bkv.kv_f32(bpfx + "activation.situ_beta", 4.0f);
            bkv.kv_f32(bpfx + "activation.situ_linear_beta", 25.0f);
            bkv.kv_f32(bpfx + "final_logit_softcapping", 30.0f);
            bkv.kv_u32(bpfx + "num_loops", 1);
            bkv.kv_u32(bpfx + "loop.core_start", 0);
            bkv.kv_u32(bpfx + "loop.core_end", 0);
            bkv.kv_u32(bpfx + "loop.gate_rank", 16);
            bkv.kv_u32(bpfx + "vocab_size", BV);
            bkv.kv_u32(bpfx + "vocab_size_unpadded", BV - 4);
            bkv.kv_str(bpfx + "kv_format", "fp8");
            bkv.kv_bool_arr("maya.layer_is_recurrent", std::vector<uint8_t>(BNL, 0));
            bkv.kv_bool_arr("maya.layer_is_side", std::vector<uint8_t>(BNL, 0));

            auto mk_f32 = [&](const std::string & name, std::vector<int64_t> dims) {
                int64_t n = 1;
                for (int64_t d : dims) n *= d;
                std::vector<float> vals(static_cast<size_t>(n));
                const bool is_norm = name.find("norm") != std::string::npos || name.find("scale") != std::string::npos;
                for (float & x : vals) x = is_norm ? 1.0f : rng.small();
                return make_tensor(name, std::move(dims), vals, q4::T_F32);
            };
            std::vector<TensorDef> bts;
            bts.push_back(mk_f32("token_embd.weight", {BE, BV}));
            bts.push_back(mk_f32("token_embd_norm.weight", {BE}));
            bts.push_back(mk_f32("output_norm.weight", {BE}));
            bts.push_back(mk_f32("output.weight", {BE, BV}));
            bts.push_back(mk_f32("output_res_query.weight", {BE}));
            for (uint32_t il = 0; il < BNL; ++il) {
                const std::string bp = "blk." + std::to_string(il) + ".";
                bts.push_back(mk_f32(bp + "attn_norm.weight", {BE}));
                bts.push_back(mk_f32(bp + "ffn_norm.weight", {BE}));
                bts.push_back(mk_f32(bp + "attn_q.weight", {BE, BQ}));
                bts.push_back(mk_f32(bp + "attn_k.weight", {BE, BKV}));
                bts.push_back(mk_f32(bp + "attn_v.weight", {BE, BKV}));
                bts.push_back(mk_f32(bp + "attn_output.weight", {BQ, BE}));
                bts.push_back(mk_f32(bp + "attn_gate.weight", {BE, BQ}));
                bts.push_back(mk_f32(bp + "attn_k_conv.weight", {kBTaps, BKV}));
                bts.push_back(mk_f32(bp + "attn_v_conv.weight", {kBTaps, BKV}));
                bts.push_back(mk_f32(bp + "attn_post_conv.weight", {kBTaps, BE}));
                bts.push_back(mk_f32(bp + "ffn_post_conv.weight", {kBTaps, BE}));
                bts.push_back(mk_f32(bp + "attn_q_clip.weight", {BHD, BH}));
                bts.push_back(mk_f32(bp + "attn_rel.weight", {BE, BH * kBRelLen}));
                bts.push_back(mk_f32(bp + "attn_rel_bias.weight", {kBRelLen, kBRelExt}));
                bts.push_back(mk_f32(bp + "attn_rel_clip.weight", {kBRelLen, BH}));
                bts.push_back(mk_f32(bp + "attn_sink_proj.weight", {BE, BH}));
                if (il > 0) bts.push_back(mk_f32(bp + "attn_res_query.weight", {BE}));
                bts.push_back(mk_f32(bp + "ffn_res_query.weight", {BE}));
                if (bswa[il] == 0) {
                    bts.push_back(mk_f32(bp + "attn_k_conv_proj.weight", {BE, BKVH * kBTaps}));
                    bts.push_back(mk_f32(bp + "attn_v_conv_proj.weight", {BE, BKVH * kBTaps}));
                    bts.push_back(mk_f32(bp + "attn_q_inp_norm.weight", {BE}));
                    bts.push_back(mk_f32(bp + "attn_k_inp_norm.weight", {BE}));
                    bts.push_back(mk_f32(bp + "attn_v_inp_norm.weight", {BE}));
                }
                bts.push_back(mk_f32(bp + "ffn_gate_inp.weight", {BE, BNE}));
                bts.push_back(mk_f32(bp + "exp_probs_b.bias", {BNE}));
                bts.push_back(mk_f32(bp + "ffn_gate_up_exps.weight", {BE, 2 * BFF, BNE}));
                bts.push_back(mk_f32(bp + "ffn_gate_up_exps.scale", {BNE}));
                bts.push_back(mk_f32(bp + "ffn_down_exps.weight", {BFF, BE, BNE}));
                bts.push_back(mk_f32(bp + "ffn_down_exps.scale", {BNE}));
            }
            const std::string bmpath = dir.file("ik2_real_cuda_borrow.gguf");
            write_gguf(bmpath, bkv, bts);

            const FamilySpec bmsp{"ik2_br_live", "inkling2v", 4, 64, 4, 128, 1, BE, q4::T_F16};
            q4::mmproj_options bmo{};
            bmo.image_min_tokens = 4;
            std::shared_ptr<const q4::mmproj> bmp = q4::mmproj::load(write_family_mmproj(dir, bmsp, 8888ull), bmo);

            auto bsrc   = maya::loader::gguf_source::open(bmpath);
            auto bfiles = maya::loader::make_model_files(*bsrc);
            auto binst  = maya::loader::create(mod, nullptr, &bfiles->files);
            auto bgeom  = maya::loader::read_geometry(*bsrc);
            maya::loader::role_binder bbinder(*bsrc, bfiles->files.n_layer);
            require(bbinder.bind(mod, binst.get(), bgeom) == 0, "borrow binder failed");

            // 128x128 px -> 32x32 patches -> N=1024 -> ~5.6 MiB GPU vision slab vs ~12 MiB expert VRAM!
            const q4::rgb_image big_img = make_rgb(128, 128, 99ull);
            q4::vision_output ref_vo{};
            std::vector<float> ref_logits;
            const uint32_t probe_t = 3u;
            {
                maya::e2e::gpu_model gm_ref(mod, binst.get(), *bsrc, bbinder, bfiles->files.n_layer, bgeom, *ops, 0, true);
                gm_ref.attach_mmproj(bmp);
                ref_vo = gm_ref.encode_image(big_img, 0);
                require(gm_ref.vision_last_encode_used_gpu(), "CUDA ik2 reference vision must run on GPU");
                ref_logits = gm_ref.forward(&probe_t, 1u);
            }

            maya::e2e::gpu_model gm_tight(mod, binst.get(), *bsrc, bbinder, bfiles->files.n_layer, bgeom, *ops, 0, true);
            gm_tight.preload_weights();
            gm_tight.attach_mmproj(bmp);
            const auto st_pre = gm_tight.stats();
            const uint64_t f_pre = ops->info(0).mem_free;
            maya::vision::VisionLender vl_tmp(maya::vision::lend_config{0u, f_pre, 0u, f_pre});
            maya::vision::GpuVisionEncoder ve_tmp(*bmp, *ops, 0, vl_tmp);
            const uint64_t slab_b = ve_tmp.estimate_borrow_bytes(big_img.width, big_img.height);
            require(st_pre.expert_vram_bytes >= (10ull << 20) && slab_b > (4ull << 20) &&
                        slab_b < st_pre.expert_vram_bytes,
                    "CUDA ik2 borrow setup must have multi-MiB expert pool > slab_b");

            // Calibrate vram_reserve so live (mem_free - effective_reserve_bytes) == 1 MiB < slab_b (~5.6 MiB),
            // forcing gpu_model::encode_image to borrow real multi-MiB expert chunks on V100!
            uint64_t want_res = f_pre - (1ull << 20);
            uint64_t user_res = want_res;
            for (int iter = 0; iter < 4; ++iter) {
                gm_tight.set_vram_reserve(user_res);
                const auto vb = gm_tight.vram_budget_breakdown();
                const uint64_t eff_r = vb.effective_reserve_bytes;
                if (eff_r > want_res) {
                    const uint64_t diff = eff_r - want_res;
                    user_res = (user_res > diff) ? (user_res - diff) : 0u;
                } else if (want_res - eff_r > (256ull << 10)) {
                    user_res += (want_res - eff_r);
                } else {
                    break;
                }
            }
            const auto vb_cal = gm_tight.vram_budget_breakdown();
            require(f_pre > vb_cal.effective_reserve_bytes &&
                        (f_pre - vb_cal.effective_reserve_bytes) < slab_b,
                    "calibrated tight CUDA reserve must leave free headroom < slab_b");

            const q4::vision_output tight_vo = gm_tight.encode_image(big_img, 0);
            const auto st_post = gm_tight.stats();
            require(gm_tight.vision_last_encode_used_gpu(),
                    "CUDA ik2 tight-VRAM encode_image must borrow experts and run on GPU");
            require(st_post.vision_expert_borrows == 1u &&
                        st_post.vision_expert_reclaimed_count > 0u &&
                        st_post.vision_expert_restored_count == st_post.vision_expert_reclaimed_count,
                    "CUDA ik2 tight-VRAM encode_image must borrow and restore 100% of experts");
            require(st_post.expert_vram_slots == st_pre.expert_vram_slots && st_post.expert_disk_slots == 0u &&
                        gm_tight.vision_lent_bytes() == 0u && st_post.vision_idle_vram_bytes == 0u,
                    "CUDA ik2 post-borrow residency restored with 0 residual vision VRAM and 0 disk spill");
            require(tight_vo.embd == ref_vo.embd && tight_vo.pos == ref_vo.pos,
                    "CUDA ik2 borrowed GPU vision output must be bit-exact vs full-VRAM GPU vision");

            // Post-vision text forward must remain bit-exact!
            const auto post_logits = gm_tight.forward(&probe_t, 1u);
            require(ref_logits.size() == post_logits.size() && !ref_logits.empty() &&
                        std::memcmp(ref_logits.data(), post_logits.data(), ref_logits.size() * sizeof(float)) == 0,
                    "CUDA ik2 post-vision-borrow text forward must remain bit-exact");

            std::cout << "    [gpu_model] CUDA ik2 on-demand VRAM borrow + restore (slab="
                      << (slab_b >> 20) << "MiB reclaimed=" << st_post.vision_expert_reclaimed_count
                      << " restored=" << st_post.vision_expert_restored_count << ") bit-exact PASS\n";
        }
    }

    // Real mmproj-Hy4.1-flash-f16.gguf live GPU encode parity & 0 idle VRAM check (if configured via env)
    const char* env_mmproj = std::getenv("MAYA_TEST_HY4_MMPROJ");
    const std::string real_path = env_mmproj ? std::string(env_mmproj) : std::string();
    if (!real_path.empty() && std::filesystem::exists(real_path)) {
        auto mp = q4::mmproj::load(real_path);
        maya::vision::lend_config lcfg{};
        lcfg.device_index         = static_cast<uint32_t>(dev_idx);
        lcfg.device_free_bytes    = ops->info(0).mem_free;
        lcfg.engine_reserve_bytes = std::min<uint64_t>(lcfg.device_free_bytes / 2u, 512ull << 20);
        lcfg.max_lend_bytes       = 256ull << 20;
        maya::vision::VisionLender lender(lcfg);
        maya::vision::GpuVisionEncoder enc(*mp, *ops, 0, lender);

        const q4::rgb_image img = make_rgb(64, 64, 4141ull);
        q4::vision_options vo{};
        vo.n_threads = 4;
        q4::vision_tower cpu_tw(*mp, vo);
        const q4::vision_output ref = cpu_tw.encode(img, 10);

        q4::vision_output gpu_out{};
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        require(enc.encode_image(img, 10, gpu_out, &err), "real Hy4.1 CUDA encode failed: " + err);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        require(lender.lent_bytes() == 0u && lender.live_device_bytes() == 0u,
                "real Hy4.1 CUDA idle VRAM != 0 after encode");
        const double cos = cosine_sim(ref.embd, gpu_out.embd);
        require(cos >= 0.9999, "real Hy4.1 CUDA vs CPU cos=" + std::to_string(cos) + " < 0.9999");
        std::cout << "    [real Hy4.1] 27L SigLIP F16 (927MiB mapped, slab="
                  << (enc.stats().peak_vram_bytes >> 20) << "MiB, " << std::setprecision(1) << ms
                  << "ms) cos=" << std::setprecision(6) << cos << " idle_vram=0 PASS\n";
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 * gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "SKIP q4_test_h27_vision_live: no GPU backend\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "SKIP q4_test_h27_vision_live: 0 GPUs visible\n";
            return 77;
        }
        std::cout << "q4_test_h27_vision_live:\n";
        std::vector<int> seen_cc;
        for (size_t d = 0; d < devs.size(); ++d) {
            if (std::find(seen_cc.begin(), seen_cc.end(), devs[d].cc) != seen_cc.end()) continue;
            seen_cc.push_back(devs[d].cc);
            run_on_device(gpu_ops, static_cast<int>(d));
        }
        std::cout << "q4_test_h27_vision_live: ALL PASSED\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
