#pragma once
// engine/src/glimmer/glimmer_model.hpp - GGUF model & metadata loader for Muse-Glimmer 1.5 (+ DFlash-2)

#include "glimmer_tiles70.hpp"
#include "glimmer_v70.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::glimmer {

struct GlimmerConfig {
    int n_layers = 52;
    int n_embd = 6656;
    int n_ff = 19968;
    int n_head = 32;
    int n_kv = 2;
    int head_dim = 128;
    int vocab_size = 202048;
    int sliding_window = 2048;
    float rms_eps = 1e-5f;
    float rope_base = 500000.0f;
    float logit_softcap = 20.0f;
    float logit_scale = 1.0f;
    int bos_id = 200000;
    int eos_id = 200001;
    int eot_id = 200008;
    std::vector<uint8_t> sw_pattern; // 1 = sliding_attention (RoPE), 0 = full_attention (NoPE)
};

struct DFlashConfig {
    bool enabled = false;
    int n_layers = 5;
    int n_embd = 6656;
    int n_ff = 19968;
    int n_head = 32;
    int n_kv = 8;
    int head_dim = 128;
    int sliding_window = 2048;
    int block_size = 16;
    int conv_kernel = 2;
    int conv_groups = 16;
    int selector_rank = 256;
    int selector_topk = 16;
    int mask_id = 201818;
    float rms_eps = 1e-5f;
    float rope_base = 500000.0f;
    std::vector<int> target_layers; // 1-based layer indices in GGUF (e.g. {2,14,26,38,50})
};

struct GpuMatrix {
    void* d_ptr = nullptr;
    int ggml_type = 0;
    int n_in = 0;
    int n_out = 0;
    size_t bytes = 0;
    int device = 0;
    bool packed = false;   // in 16-row tiles: Q4_K (glimmer_v70.hpp), or the format `tiles` (glimmer_tiles70.hpp)
    tiles70::Kind tiles = tiles70::kNone;
    bool packed_q4k() const { return packed && tiles == tiles70::kNone; }
};

struct GpuVec {
    float* d_ptr = nullptr;
    int len = 0;
    int device = 0;
};

struct GlimmerLayerWeights {
    int device = 0;
    GpuVec attn_norm, post_attn_norm, ffn_norm, post_ffw_norm;
    GpuVec q_norm, k_norm;
    GpuMatrix wq, wk, wv, wgate, wo;
    GpuMatrix wffn_gate, wffn_up, wffn_down;
};

struct DFlashLayerWeights {
    GpuVec attn_norm, ffn_norm, q_norm, k_norm;
    GpuMatrix wq, wk, wv, wo;
    GpuMatrix wffn_gate, wffn_up, wffn_down;
    GpuVec attn_conv_base, ffn_conv_base;   // F32 [n_embd * 4]
    GpuMatrix attn_conv_proj, ffn_conv_proj; // [n_embd, 1664]
};

struct HostEmbedding {
    std::vector<uint8_t> data;
    int ggml_type = 0;
    int n_embd = 0;
    int vocab_size = 0;
    size_t row_bytes = 0;
};

inline void cuda_check(cudaError_t err, const char* what, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " (line " + std::to_string(line) + "): " +
                                 cudaGetErrorString(err));
    }
}
#define GLIMMER_CUDA_CHECK(expr) ::strata::glimmer::cuda_check((expr), #expr, __LINE__)

inline size_t row_byte_size(uint32_t ggml_type, int64_t cols) {
    int elems = 0, bpb = 0;
    if (!strata::block_geometry(ggml_type, elems, bpb) || elems <= 0 || (cols % elems) != 0) {
        throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(ggml_type) +
                                 " for cols=" + std::to_string(cols));
    }
    return static_cast<size_t>(cols / elems) * static_cast<size_t>(bpb);
}

inline void read_gguf_tensor_bytes(const strata::GgufModel& gm, const std::string& name,
                                   std::vector<uint8_t>& out, const strata::TensorInfo** out_ti = nullptr) {
    size_t shard_idx = 0;
    const strata::TensorInfo* ti = gm.find(name, &shard_idx);
    if (!ti) throw std::runtime_error("Missing GGUF tensor: " + name);
    if (!gm.in_bounds(*ti, shard_idx)) {
        throw std::runtime_error("Out-of-bounds GGUF tensor: " + name);
    }
    const uint64_t bytes = strata::tensor_payload_bytes(*ti);
    out.resize(bytes);
    const auto& shard = gm.shard(shard_idx);
    std::ifstream f(shard.path(), std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open GGUF shard: " + shard.path());
    f.seekg(static_cast<std::streamoff>(shard.data_start() + ti->offset), std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("Failed to read GGUF tensor payload: " + name);
    }
    if (out_ti) *out_ti = ti;
}

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float v = static_cast<float>(mant) * (1.0f / (1 << 24));
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline void convert_to_f32(uint32_t ggml_type, const uint8_t* src, float* dst, int64_t count) {
    if (ggml_type == 0) { // F32
        std::memcpy(dst, src, static_cast<size_t>(count) * 4);
        return;
    }
    if (ggml_type == 1) { // F16
        const auto* h = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < count; ++i) dst[i] = fp16_bits_to_f32(h[i]);
        return;
    }
    if (ggml_type == 30) { // BF16
        const auto* b = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < count; ++i) {
            uint32_t u = static_cast<uint32_t>(b[i]) << 16;
            std::memcpy(&dst[i], &u, 4);
        }
        return;
    }
    auto qt = static_cast<strata::quant::Type>(ggml_type);
    if (!strata::quant::dequant_row(qt, src, dst, count)) {
        throw std::runtime_error("Cannot dequantize tensor type " + std::to_string(ggml_type));
    }
}

class GlimmerModelData {
public:
    GlimmerConfig cfg;
    DFlashConfig df_cfg;
    HostEmbedding tok_embd;
    std::vector<GlimmerLayerWeights> layers;
    GpuVec output_norm;
    GpuMatrix output_weight;

    // Optional DFlash-2 drafter weights (resident on last device)
    int draft_device = 0;
    GpuMatrix df_fc;
    GpuVec df_hidden_norm;
    GpuVec df_output_norm;
    GpuMatrix df_sel_hidden, df_sel_pred, df_sel_succ;
    std::vector<DFlashLayerWeights> df_layers;

    int num_gpus = 1;
    int split_layer = 52; // layers [0..split_layer) on GPU 0, [split_layer..n_layers) on GPU 1
    size_t vram_bytes[2] = {0, 0};
    int packed_mats = 0, tile_mats = 0;   // Q4_K matrices and matrices of other formats held in 16-row tiles
    size_t draft_bytes[2] = {0, 0};   // (of vram_bytes: the DFlash drafter's weights)

    ~GlimmerModelData() { free_all(); }

    void free_all() {
        for (void* p : allocs_dev0_) { cudaSetDevice(0); cudaFree(p); }
        for (void* p : allocs_dev1_) { cudaSetDevice(1); cudaFree(p); }
        allocs_dev0_.clear();
        allocs_dev1_.clear();
    }

    void* gpu_alloc_upload(int dev, const void* host_ptr, size_t bytes) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        void* d = nullptr;
        GLIMMER_CUDA_CHECK(cudaMalloc(&d, bytes));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d, host_ptr, bytes, cudaMemcpyHostToDevice));
        (dev == 0 ? allocs_dev0_ : allocs_dev1_).push_back(d);
        vram_bytes[dev] += bytes;
        return d;
    }

    GpuVec load_vec(const strata::GgufModel& gm, const std::string& name, int dev) {
        std::vector<uint8_t> raw;
        const strata::TensorInfo* ti = nullptr;
        read_gguf_tensor_bytes(gm, name, raw, &ti);
        int64_t count = 1;
        for (uint64_t d : ti->shape) count *= static_cast<int64_t>(d);
        std::vector<float> f32(static_cast<size_t>(count));
        convert_to_f32(ti->type, raw.data(), f32.data(), count);
        GpuVec v;
        v.len = static_cast<int>(count);
        v.device = dev;
        v.d_ptr = static_cast<float*>(gpu_alloc_upload(dev, f32.data(), f32.size() * sizeof(float)));
        return v;
    }

    // GPUs without bf16 tensor cores (Volta, Turing) run bf16 cuBLAS GEMMs on a slow CUDA-core kernel: matrices that
    // only go through project() are converted to f16 at load when every value fits f16 (f16_ok).
    static bool bf16_to_f16_inplace(std::vector<uint8_t>& raw) {
        const size_t n = raw.size() / 2;
        auto* p = reinterpret_cast<uint16_t*>(raw.data());
        std::vector<uint16_t> out(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t bits = static_cast<uint32_t>(p[i]) << 16;
            float f;
            std::memcpy(&f, &bits, 4);
            if (!(std::fabs(f) <= 65504.0f)) return false;
            const __half h = __float2half(f);
            std::memcpy(&out[i], &h, 2);
        }
        std::memcpy(raw.data(), out.data(), n * 2);
        return true;
    }

    GpuMatrix load_mat(const strata::GgufModel& gm, const std::string& name, int dev,
                       int expected_in = 0, int expected_out = 0, bool f16_ok = false) {
        std::vector<uint8_t> raw;
        const strata::TensorInfo* ti = nullptr;
        read_gguf_tensor_bytes(gm, name, raw, &ti);
        if (ti->shape.size() < 2) throw std::runtime_error("Expected 2D matrix: " + name);
        int n_in = static_cast<int>(ti->shape[0]);
        int n_out = static_cast<int>(ti->shape[1]);
        if ((expected_in && n_in != expected_in) || (expected_out && n_out != expected_out)) {
            throw std::runtime_error("Unexpected shape for " + name + ": [" +
                                     std::to_string(n_in) + ", " + std::to_string(n_out) + "]");
        }
        GpuMatrix m;
        m.ggml_type = static_cast<int>(ti->type);
        if (f16_ok && m.ggml_type == 30) {
            int major = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            if (major < 8 && bf16_to_f16_inplace(raw)) m.ggml_type = 1;
        }
        m.n_in = n_in;
        m.n_out = n_out;
        m.bytes = raw.size();
        m.device = dev;
        if (v70::pack_supported(dev, m.ggml_type, n_in, n_out)) {
            std::vector<uint8_t> tiles(raw.size());
            if (v70::pack_q4k(raw.data(), tiles.data(), n_in, n_out)) {
                raw.swap(tiles);
                m.packed = true;
                ++packed_mats;
            } else {
                std::fprintf(stderr, "[glimmer] %s: a block scale is out of range for the tile kernels, GGUF layout kept\n", name.c_str());
            }
        } else if (const auto kind = tiles70::kind_of(dev, m.ggml_type, n_in, n_out); kind != tiles70::kNone) {
            std::vector<uint8_t> tiles(tiles70::packed_bytes(kind, n_in, n_out));
            if (!tiles70::pack(kind, m.ggml_type, raw.data(), tiles.data(), n_in, n_out))
                throw std::runtime_error(name + ": a block scale is out of range for the Volta tile kernels");
            raw.swap(tiles);
            m.bytes = raw.size();
            m.packed = true;
            m.tiles = kind;
            ++tile_mats;
        }
        m.d_ptr = gpu_alloc_upload(dev, raw.data(), raw.size());
        return m;
    }

    void load(const std::string& target_gguf, const std::string& draft_gguf, int gpus) {
        if (gpus != 1 && gpus != 2) throw std::runtime_error("Supported --gpus: 1 or 2");
        num_gpus = gpus;

        auto gm = strata::GgufModel::open(target_gguf);
        const auto& meta = gm.meta();
        const auto* arch = meta.get("general.architecture");
        if (!arch || arch->s != "muse-glimmer") {
            throw std::runtime_error("Expected GGUF general.architecture='muse-glimmer'");
        }

        auto get_num = [&](const std::string& key, double def) -> double {
            if (const auto* v = meta.get(key)) {
                if (v->type == strata::MetaType::ARRAY && !v->items.empty()) return v->items[0].num();
                if (v->is_num()) return v->num();
            }
            return def;
        };

        cfg.n_layers       = static_cast<int>(get_num("muse-glimmer.block_count", 52));
        cfg.n_embd         = static_cast<int>(get_num("muse-glimmer.embedding_length", 6656));
        cfg.n_ff           = static_cast<int>(get_num("muse-glimmer.feed_forward_length", 19968));
        cfg.n_head         = static_cast<int>(get_num("muse-glimmer.attention.head_count", 32));
        cfg.n_kv           = static_cast<int>(get_num("muse-glimmer.attention.head_count_kv", 2));
        cfg.head_dim       = static_cast<int>(get_num("muse-glimmer.attention.key_length", 128));
        cfg.sliding_window = static_cast<int>(get_num("muse-glimmer.attention.sliding_window", 2048));
        cfg.rms_eps        = static_cast<float>(get_num("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5));
        cfg.rope_base      = static_cast<float>(get_num("muse-glimmer.rope.freq_base", 500000.0));
        cfg.logit_softcap  = static_cast<float>(get_num("muse-glimmer.final_logit_softcapping", 20.0));
        cfg.logit_scale    = static_cast<float>(get_num("muse-glimmer.logit_scale", 1.0));
        cfg.bos_id         = static_cast<int>(get_num("tokenizer.ggml.bos_token_id", 200000));
        cfg.eos_id         = static_cast<int>(get_num("tokenizer.ggml.eos_token_id", 200001));
        cfg.eot_id         = static_cast<int>(get_num("tokenizer.ggml.eot_token_id", 200008));

        cfg.sw_pattern.resize(cfg.n_layers, 1);
        if (const auto* pat = meta.get("muse-glimmer.attention.sliding_window_pattern")) {
            if (pat->type == strata::MetaType::ARRAY && static_cast<int>(pat->items.size()) == cfg.n_layers) {
                for (int i = 0; i < cfg.n_layers; ++i) cfg.sw_pattern[i] = (pat->items[i].u != 0) ? 1 : 0;
            }
        } else {
            for (int i = 0; i < cfg.n_layers; ++i) cfg.sw_pattern[i] = (i % 4 != 3) ? 1 : 0;
        }

        // Load token_embd into host RAM (saves ~740 MiB VRAM on 16 GiB GPUs)
        {
            const strata::TensorInfo* ti = nullptr;
            read_gguf_tensor_bytes(gm, "token_embd.weight", tok_embd.data, &ti);
            tok_embd.ggml_type = static_cast<int>(ti->type);
            tok_embd.n_embd = static_cast<int>(ti->shape[0]);
            tok_embd.vocab_size = static_cast<int>(ti->shape[1]);
            tok_embd.row_bytes = row_byte_size(ti->type, tok_embd.n_embd);
            cfg.vocab_size = tok_embd.vocab_size;
        }

        split_layer = (num_gpus == 1) ? cfg.n_layers : (cfg.n_layers / 2);
        const int tail_dev = (num_gpus == 1) ? 0 : 1;

        layers.resize(cfg.n_layers);
        const int q_dim = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        for (int l = 0; l < cfg.n_layers; ++l) {
            int dev = (l < split_layer) ? 0 : 1;
            auto& lw = layers[l];
            lw.device = dev;
            const std::string p = "blk." + std::to_string(l) + ".";
            lw.attn_norm      = load_vec(gm, p + "attn_norm.weight", dev);
            lw.post_attn_norm = load_vec(gm, p + "post_attention_norm.weight", dev);
            lw.ffn_norm       = load_vec(gm, p + "ffn_norm.weight", dev);
            lw.post_ffw_norm  = load_vec(gm, p + "post_ffw_norm.weight", dev);
            lw.q_norm         = load_vec(gm, p + "attn_q_norm.weight", dev);
            lw.k_norm         = load_vec(gm, p + "attn_k_norm.weight", dev);
            lw.wq             = load_mat(gm, p + "attn_q.weight", dev, cfg.n_embd, q_dim);
            lw.wk             = load_mat(gm, p + "attn_k.weight", dev, cfg.n_embd, kv_dim);
            lw.wv             = load_mat(gm, p + "attn_v.weight", dev, cfg.n_embd, kv_dim);
            lw.wgate          = load_mat(gm, p + "attn_gate.weight", dev, cfg.n_embd, q_dim);
            lw.wo             = load_mat(gm, p + "attn_output.weight", dev, q_dim, cfg.n_embd);
            lw.wffn_gate      = load_mat(gm, p + "ffn_gate.weight", dev, cfg.n_embd, cfg.n_ff);
            lw.wffn_up        = load_mat(gm, p + "ffn_up.weight", dev, cfg.n_embd, cfg.n_ff);
            lw.wffn_down      = load_mat(gm, p + "ffn_down.weight", dev, cfg.n_ff, cfg.n_embd);
        }

        output_norm = load_vec(gm, "output_norm.weight", tail_dev);
        output_weight = load_mat(gm, gm.find("output.weight") ? "output.weight" : "token_embd.weight",
                                 tail_dev, cfg.n_embd, cfg.vocab_size);

        if (!draft_gguf.empty()) {
            load_draft(draft_gguf, tail_dev);
        }
        if (packed_mats) std::fprintf(stderr, "[glimmer] Volta: %d Q4_K matrices in 16-row tiles\n", packed_mats);
        if (tile_mats) std::fprintf(stderr, "[glimmer] Volta: %d matrices of other formats in 16-row tiles\n", tile_mats);
    }

    void load_draft(const std::string& path, int dev) {
        auto dm = strata::GgufModel::open(path);
        const auto& meta = dm.meta();
        const auto* arch = meta.get("general.architecture");
        if (!arch || arch->s != "dflash") {
            throw std::runtime_error("Expected draft GGUF general.architecture='dflash'");
        }
        auto get_num = [&](const std::string& key, double def) -> double {
            if (const auto* v = meta.get(key)) {
                if (v->type == strata::MetaType::ARRAY && !v->items.empty()) return v->items[0].num();
                if (v->is_num()) return v->num();
            }
            return def;
        };

        df_cfg.enabled        = true;
        df_cfg.n_layers       = static_cast<int>(get_num("dflash.block_count", 5));
        df_cfg.n_embd         = static_cast<int>(get_num("dflash.embedding_length", cfg.n_embd));
        df_cfg.n_ff           = static_cast<int>(get_num("dflash.feed_forward_length", cfg.n_ff));
        df_cfg.n_head         = static_cast<int>(get_num("dflash.attention.head_count", 32));
        df_cfg.n_kv           = static_cast<int>(get_num("dflash.attention.head_count_kv", 8));
        df_cfg.head_dim       = static_cast<int>(get_num("dflash.attention.key_length", 128));
        df_cfg.sliding_window = static_cast<int>(get_num("dflash.attention.sliding_window", 2048));
        df_cfg.block_size     = static_cast<int>(get_num("dflash.block_size", 16));
        df_cfg.conv_kernel    = static_cast<int>(get_num("dflash.conv_kernel_size", 2));
        df_cfg.conv_groups    = static_cast<int>(get_num("dflash.conv_group_size", 16));
        df_cfg.selector_rank  = static_cast<int>(get_num("dflash.selector_rank", 256));
        df_cfg.selector_topk  = static_cast<int>(get_num("dflash.selector_top_k", 16));
        df_cfg.mask_id        = static_cast<int>(get_num("tokenizer.ggml.mask_token_id", 201818));
        df_cfg.rms_eps        = static_cast<float>(get_num("dflash.attention.layer_norm_rms_epsilon", 1e-5));
        df_cfg.rope_base      = static_cast<float>(get_num("dflash.rope.freq_base", 500000.0));

        df_cfg.target_layers.clear();
        if (const auto* tl = meta.get("dflash.target_layers")) {
            if (tl->type == strata::MetaType::ARRAY) {
                for (const auto& item : tl->items) df_cfg.target_layers.push_back(static_cast<int>(item.num()));
            }
        }
        if (df_cfg.target_layers.empty()) df_cfg.target_layers = {2, 14, 26, 38, 50};

        draft_device = dev;
        const size_t draft_bytes0 = vram_bytes[dev];
        const int n_taps = static_cast<int>(df_cfg.target_layers.size());
        df_fc          = load_mat(dm, "fc.weight", dev, n_taps * df_cfg.n_embd, df_cfg.n_embd);
        df_hidden_norm = load_vec(dm, "enc.output_norm.weight", dev);
        df_output_norm = load_vec(dm, "output_norm.weight", dev);
        df_sel_hidden  = load_mat(dm, "selector_hidden.weight", dev, df_cfg.n_embd, df_cfg.selector_rank, true);
        df_sel_pred    = load_mat(dm, "selector_predecessor.weight", dev, df_cfg.selector_rank, cfg.vocab_size);
        df_sel_succ    = load_mat(dm, "selector_successor.weight", dev, df_cfg.selector_rank, cfg.vocab_size);

        const int dq_dim = df_cfg.n_head * df_cfg.head_dim;
        const int dkv_dim = df_cfg.n_kv * df_cfg.head_dim;
        df_layers.resize(df_cfg.n_layers);
        for (int l = 0; l < df_cfg.n_layers; ++l) {
            auto& dl = df_layers[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            dl.attn_norm      = load_vec(dm, p + "attn_norm.weight", dev);
            dl.ffn_norm       = load_vec(dm, p + "ffn_norm.weight", dev);
            dl.q_norm         = load_vec(dm, p + "attn_q_norm.weight", dev);
            dl.k_norm         = load_vec(dm, p + "attn_k_norm.weight", dev);
            dl.wq             = load_mat(dm, p + "attn_q.weight", dev, df_cfg.n_embd, dq_dim);
            dl.wk             = load_mat(dm, p + "attn_k.weight", dev, df_cfg.n_embd, dkv_dim);
            dl.wv             = load_mat(dm, p + "attn_v.weight", dev, df_cfg.n_embd, dkv_dim);
            dl.wo             = load_mat(dm, p + "attn_output.weight", dev, dq_dim, df_cfg.n_embd);
            dl.wffn_gate      = load_mat(dm, p + "ffn_gate.weight", dev, df_cfg.n_embd, df_cfg.n_ff);
            dl.wffn_up        = load_mat(dm, p + "ffn_up.weight", dev, df_cfg.n_embd, df_cfg.n_ff);
            dl.wffn_down      = load_mat(dm, p + "ffn_down.weight", dev, df_cfg.n_ff, df_cfg.n_embd);
            dl.attn_conv_base = load_vec(dm, p + "attn_conv_base", dev);
            dl.attn_conv_proj = load_mat(dm, p + "attn_conv_proj.weight", dev, df_cfg.n_embd, 1664, true);
            dl.ffn_conv_base  = load_vec(dm, p + "ffn_conv_base", dev);
            dl.ffn_conv_proj  = load_mat(dm, p + "ffn_conv_proj.weight", dev, df_cfg.n_embd, 1664, true);
        }
        draft_bytes[dev] = vram_bytes[dev] - draft_bytes0;
    }

    void dequant_embeddings_to_f32(const int32_t* ids, int count, float* dst_host, bool rms_norm = true) const {
        for (int t = 0; t < count; ++t) {
            int id = ids[t];
            if (id < 0 || id >= tok_embd.vocab_size) id = 0;
            const uint8_t* row = tok_embd.data.data() + static_cast<size_t>(id) * tok_embd.row_bytes;
            float* out = dst_host + static_cast<size_t>(t) * tok_embd.n_embd;
            convert_to_f32(static_cast<uint32_t>(tok_embd.ggml_type), row, out, tok_embd.n_embd);
            if (rms_norm) {
                double sum = 0.0;
                for (int i = 0; i < tok_embd.n_embd; ++i) sum += static_cast<double>(out[i]) * out[i];
                const float inv = 1.0f / std::sqrt(static_cast<float>(sum / tok_embd.n_embd) + cfg.rms_eps);
                for (int i = 0; i < tok_embd.n_embd; ++i) out[i] *= inv;
            }
        }
    }

private:
    std::vector<void*> allocs_dev0_;
    std::vector<void*> allocs_dev1_;
};

} // namespace strata::glimmer
