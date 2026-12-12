// src/core/glm_model.cpp - the glm5-next runner.  See glm_model.hpp for the contract.
//
// Everything below is the parity test's PROVEN arithmetic (glm_layer_parity) promoted into a
// persistent-state runner, plus the small glue kernels the test did on the host:
//
//   gemv_bias   one thread per (out, token), an optional bias and an alpha (the indexer weights'
//               1/sqrt(key_dim * heads) prescale rides here)
//   rms/layer   one block per token for the reduction, then the weighted write
//   l2_heads    the GDN l2 norm, per (head, token) - q and k only, v is NOT normalized
//   sigmoid     in place, for beta
//   axpy/add    the MoE accumulate and the moe+shared sum
//   mean        the head's plain mean over the hc streams
//   q_absorb    q_h through wk_b into the latent space, one thread per (c, h, t)
//
// The streaming shape: ONE TOKEN AT A TIME through every layer, state carried in the state arena.
// The DSA caches are append-only (latent column per token; a pool's key when its last member
// lands), so a batched call is literally the same per-token steps as single-token calls - which
// is what glm_model_test's batched-vs-streamed equivalence pins.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "glm_fast_state.hpp"
#include "maya/core/glm_dsa_split.hpp"   // glm-dsa B6.1 / B6.2
#include "maya/core/glm_dsa_spec.hpp"   // glm-dsa B11.2
#include "maya/core/glm_pool_classes.hpp"   // glm-dsa B3.7
#include "maya/core/glm_cpu_affinity.hpp"   // glm-dsa B15.5

#include "maya/kernels/glm_dsa.hpp"
#include "maya/kernels/glm_fast.hpp"
#include "maya/kernels/glm_ffn.hpp"
#include "maya/kernels/glm_hc.hpp"
#include "maya/kernels/glm_kda.hpp"
#include "maya/kernels/router_sigmoid.hpp"
#include "maya/kernels/native_mmvq.hpp"
#include "maya/kernels/iq_kernels.hpp"
#include "maya/kernels/glm_v100.hpp"

#include "maya/core/glm_split_devices.hpp"
#include "maya/core/glm_tp_auto.hpp"
#include "maya/platform/env_switch.hpp"

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <tuple>
#include <thread>
#include <map>
#include <atomic>
#include <functional>
#include <sstream>
#include <memory>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <sys/stat.h>
#include <cstdlib>
#include <cstring>
#include <numeric>

#include "maya/kernels/glmd_mmq_pad.hpp"   // glm-dsa B15.2: mmq_pad_enable

// the GGUF shards a pack serves from, in order: native_experts.txt's header names shard 1 (they sit NEXT TO the pack;
// the siblings follow its -NNNNN-of-MMMMM pattern)
static bool pack_shard_names(const std::string& pack_dir, std::vector<std::string>& shard_names, std::string& err) {
    shard_names.clear();
    std::ifstream ne(pack_dir + "/native_experts.txt");
    if (!ne) {
        err = "pack: cannot open " + pack_dir + "/native_experts.txt";
        return false;
    }
    std::string line;
    while (std::getline(ne, line)) {
        if (line.rfind("#", 0) == 0 && line.find("absolute offsets in ") != std::string::npos) {
            const std::string key = "absolute offsets in ";
            const size_t a = line.find(key) + key.size();
            const size_t b = line.find(',', a);
            shard_names.push_back(line.substr(a, b == std::string::npos ? line.size() : b - a));
        }
    }
    if (shard_names.empty()) {
        err = "pack: native_experts.txt names no source shards";
        return false;
    }
    // the header names only shard 1; the siblings follow the -NNNNN-of-MMMMM pattern
    const std::string first = shard_names[0];
    const size_t of = first.find("-of-");
    if (of != std::string::npos) {
        const size_t sdash = first.rfind("-", of - 1);   // the dash that starts this shard's number
        const std::string stem = first.substr(0, sdash);
        const int total = std::atoi(first.c_str() + of + 4);
        shard_names.clear();
        for (int i = 1; i <= total; ++i) {
            char buf[512];
            std::snprintf(buf, sizeof(buf), "%s-%05d-of-%05d.gguf", stem.c_str(), i, total);
            shard_names.push_back(buf);
        }
    }
    return true;
}

// tools/exl3_pack.py's exl3.txt (an EXL3 pack; absent for a GGUF pack): the safetensors files, the EXL3 matrices
// (index rows of kind x) and every routed expert's nine pieces.  false + empty err: no such file.  Each matrix's and
// part's bitrate is K bits a weight, written "3", or "3.5" for exllamav3 1.6's half-integer K (1.5 / 2.5 / 3.5, mul1);
// carried as k2 = 2 K (maya::kernels::exl3::Mat::k2).  An engine from before half-integer K refuses such a line.
namespace {
struct Exl3Table {
    std::vector<std::string> files;
    struct Mat {
        int file = 0;
        uint64_t tr = 0, suh = 0, svh = 0;
        int k = 0, n = 0, k2 = 0, cb = 2;
        uint64_t tr_bytes() const { return (uint64_t) k * n * k2 / 16; }
        uint64_t vram() const {   // as load_pack uploads it: each piece 256-aligned
            const auto up = [](uint64_t b) { return (b + 255u) & ~(uint64_t) 255u; };
            return up(tr_bytes()) + up(2 * (uint64_t) k) + up(2 * (uint64_t) n);
        }
    };
    std::map<std::string, Mat> mats;
    struct Layer {
        int cb = -1, k2[3] = {0, 0, 0}, k[3] = {0, 0, 0}, n[3] = {0, 0, 0};
        std::vector<int> file;        // [9 e + 3 r + j]
        std::vector<uint64_t> off;
        uint64_t part(int r) const {
            return (uint64_t) k[r] * n[r] * k2[r] / 16 + 2 * (uint64_t) k[r] + 2 * (uint64_t) n[r];
        }
        uint64_t blob() const { return 2 * part(0) + part(2); }
    };
    std::map<int, Layer> layers;
};

// an exl3.txt bitrate field as k2 = 2 K: "1".."8", or a half "1.5".."7.5" (the kernels take 1.5 / 2.5 / 3.5) - read
// by hand, so no locale's decimal point gets in the way
bool exl3_k2_field(const std::string& tok, int& k2) {
    if (tok.empty() || tok[0] < '1' || tok[0] > '8') return false;
    const int K = tok[0] - '0';
    if (tok.size() == 1) {
        k2 = 2 * K;
        return true;
    }
    if (tok.size() == 3 && tok[1] == '.' && tok[2] == '5' && K < 8) {
        k2 = 2 * K + 1;
        return true;
    }
    return false;
}
std::string exl3_k_name(int k2) { return (k2 & 1) ? std::to_string(k2 / 2) + ".5" : std::to_string(k2 / 2); }
}  // namespace

static bool exl3_table(const std::string& pack_dir, Exl3Table& t, std::string& err, int n_expert = 0) {
    err.clear();
    std::ifstream f(pack_dir + "/exl3.txt");
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string what;
        ss >> what;
        if (what == "file") {
            int i = -1;
            std::string nm;
            if (!(ss >> i >> nm) || i != (int) t.files.size()) {
                err = "exl3.txt: bad file line: " + line;
                return false;
            }
            t.files.push_back(nm);
        } else if (what == "mat") {
            std::string nm, kt;
            Exl3Table::Mat m;
            if (!(ss >> nm >> m.file >> m.tr >> m.suh >> m.svh >> m.k >> m.n >> kt >> m.cb) || m.file < 0 ||
                m.file >= (int) t.files.size() || !exl3_k2_field(kt, m.k2)) {
                err = "exl3.txt: bad mat line: " + line;
                return false;
            }
            if (!maya::kernels::exl3::k2_supported(m.k2, m.cb)) {
                err = "exl3.txt: " + nm + ": K " + kt + " with codebook " + std::to_string(m.cb) +
                      " - the kernels take K 1..8 with any codebook and 1.5 / 2.5 / 3.5 with mul1 (2)";
                return false;
            }
            t.mats[nm] = m;
        } else if (what == "layer") {
            int il = -1;
            Exl3Table::Layer L;
            uint64_t gu = 0, dn = 0;
            std::string kt[3];
            if (!(ss >> il >> L.cb >> kt[0] >> kt[1] >> kt[2] >> L.k[0] >> L.n[0] >> L.k[2] >> L.n[2] >> gu >> dn) ||
                !exl3_k2_field(kt[0], L.k2[0]) || !exl3_k2_field(kt[1], L.k2[1]) || !exl3_k2_field(kt[2], L.k2[2])) {
                err = "exl3.txt: bad layer line: " + line;
                return false;
            }
            if (L.k2[0] != L.k2[1]) {   // the blob's layout (an expert's up after its gate, down after both) needs them alike
                err = "exl3.txt: layer " + std::to_string(il) + ": gate K " + kt[0] + " and up K " + kt[1] + " differ";
                return false;
            }
            for (int r = 0; r < 3; ++r)
                if (!maya::kernels::exl3::k2_supported(L.k2[r], L.cb)) {
                    err = "exl3.txt: layer " + std::to_string(il) + " " + (r == 0 ? "gate" : r == 1 ? "up" : "down") +
                          ": K " + kt[r] + " with codebook " + std::to_string(L.cb) +
                          " - the kernels take K 1..8 with any codebook and 1.5 / 2.5 / 3.5 with mul1 (2)";
                    return false;
                }
            L.k[1] = L.k[0];
            L.n[1] = L.n[0];
            if (L.part(0) != gu || L.part(2) != dn) {
                err = "exl3.txt: layer " + std::to_string(il) + "'s part sizes disagree with its shapes";
                return false;
            }
            if (n_expert > 0) {
                L.file.assign((size_t) n_expert * 9, -1);
                L.off.assign((size_t) n_expert * 9, 0);
            }
            t.layers[il] = std::move(L);
        } else if (what == "e") {
            if (n_expert <= 0) continue;   // the sizing passes need the layers only
            int il = -1, e = -1;
            ss >> il >> e;
            auto it = t.layers.find(il);
            if (it == t.layers.end() || e < 0 || e >= n_expert) {
                err = "exl3.txt: expert line for an unknown layer / expert: " + line;
                return false;
            }
            for (int j = 0; j < 9; ++j) {
                int fi = -1;
                uint64_t off = 0;
                if (!(ss >> fi >> off) || fi < 0 || fi >= (int) t.files.size()) {
                    err = "exl3.txt: bad expert line: " + line;
                    return false;
                }
                it->second.file[(size_t) e * 9 + (size_t) j] = fi;
                it->second.off[(size_t) e * 9 + (size_t) j] = off;
            }
        }
    }
    for (const auto& kv : t.layers)
        for (size_t i = 0; i < kv.second.file.size(); ++i)
            if (kv.second.file[i] < 0) {
                err = "exl3.txt: layer " + std::to_string(kv.first) + " lacks expert " + std::to_string(i / 9);
                return false;
            }
    return true;
}

// a dense row's VRAM bytes as load_pack uploads it (0: not uploaded), and how: the fast path keeps the pack's big BF16
// rows (kind 4) BF16 and the natively served rows (kind 0) quantized, dequantizes the rest to F32, and leaves
// token_embd on the host (the embedding row is dequantized there from the shard mapping)
static uint64_t pack_row_vram(const std::string& name, const std::string& kind, const maya::TensorInfo* t, bool fast,
                              std::string* how = nullptr, bool keep_bf16 = false) {
    if (fast && name == "token_embd.weight") return 0;
    if ((fast || keep_bf16) && kind == "4" && t->elements() >= 65536) {   // glm-dsa B3.5: keep_bf16 (glm-dsa slow)
        if (how) *how = " bf16";
        return ((uint64_t) t->elements() * 2 + 255u) & ~(uint64_t) 255u;
    }
    if (kind != "0" || name == "attn_k_b.weight" || name == "attn_v_b.weight") {
        if (how) *how = " f32";
        return ((uint64_t) t->elements() * 4 + 255u) & ~(uint64_t) 255u;
    }
    if (how) *how = " q" + std::to_string((int) t->type);
    return (maya::kernels::native_mmvq_weight_bytes(t->type, (int) t->shape[0], (int) (t->elements() / t->shape[0])) + 255u) &   // glm-dsa B10.7: every row of a 3-D tensor
           ~(uint64_t) 255u;
}

// the NextN draft block's dense tensors (blk.<n_layers>.*) as load_mtp keeps them: natively served, BF16, F32
static const char* const kMtpRaw[] = {"attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight",
                                      "attn_output.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                                      "ffn_down_shexp.weight", "nextn.eh_proj.weight"};
static const char* const kMtpB16[] = {"indexer.attn_k.weight", "indexer_compressor_gate.weight",
                                      "indexer.attn_q_b.weight", "indexer.proj.weight", "ffn_gate_inp.weight",
                                      "attn_k_b.weight", "attn_v_b.weight"};
static const char* const kMtpF32[] = {"attn_norm.weight", "ffn_norm.weight", "attn_q_a_norm.weight",
                                      "attn_kv_a_norm.weight", "indexer.k_norm.weight", "indexer.k_norm.bias",
                                      "indexer_compressor_ape.weight", "exp_probs_b.bias", "nextn.enorm.weight",
                                      "nextn.hnorm.weight", "nextn.shared_head_norm.weight"};

// ... and the VRAM they take
static bool mtp_dense_vram(const std::function<const maya::TensorInfo*(const std::string&)>& find, int il,
                           uint64_t& bytes, std::string& err,
                           maya::core::GlmArch arch = maya::core::GlmArch::Glm5Next) {
    const std::string P = "blk." + std::to_string(il) + ".";
    bytes = 0;
    std::vector<std::string> kRaw(std::begin(kMtpRaw), std::end(kMtpRaw)), kB16(std::begin(kMtpB16), std::end(kMtpB16)),
        kF32(std::begin(kMtpF32), std::end(kMtpF32));
    maya::core::glm_mtp_lists(arch, kRaw, kB16, kF32);   // glm-dsa B1.8: glm-dsa's own lists
    for (const auto& n : kRaw) {
        const maya::TensorInfo* t = find(P + n);
        if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
        bytes += (maya::kernels::native_mmvq_weight_bytes(t->type, (int) t->shape[0], (int) t->shape[1]) + 255u) &
                 ~(uint64_t) 255u;
    }
    for (const auto& n : kB16) {
        const maya::TensorInfo* t = find(P + n);
        if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
        bytes += ((uint64_t) t->elements() * 2 + 255u) & ~(uint64_t) 255u;
    }
    for (const auto& n : kF32) {
        const maya::TensorInfo* t = find(P + n);
        if (t == nullptr)
            if (const char* fb = maya::core::glm_mtp_fallback(arch, n)) t = find(fb);   // glm-dsa B1.8
        if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
        bytes += ((uint64_t) t->elements() * 4 + 255u) & ~(uint64_t) 255u;
    }
    return true;
}

namespace maya::core {
namespace {

constexpr int GM_THREADS = 256;

/// gemv_bias_kernel is warp-per-output (one warp per row): the grid must cover `out` WARPS.
constexpr int gm_blocks(int64_t out) { return (int) ((out * 32 + GM_THREADS - 1) / GM_THREADS); }

/* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
/* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
#define GM_CHECK(call, err)                                                    \
    do {                                                                       \
        if ((call) != 0) {                                                     \
            (err) = std::string("cuda: ") + #call + ": " +                     \
                    maya::gpuport::error_name(0);                           \
            return false;                                                      \
        }                                                                      \
    } while (0)

__dpct_inline__ void gemv_bias_kernel(const float *__restrict__ w,
                                      const float *__restrict__ x,
                                      const float *__restrict__ bias,
                                      float alpha, float *__restrict__ y,
                                      int out, int in, int T) {
    // One WARP per output row (per column), coalesced over k.  The first version put one thread on a
    // whole row: a serial `in`-element dot with a stride-`in` access pattern, ~3 G-MAC/s - measured
    // as 89 ms/token of the GLM decode (the F32-preserved rows: router, KDA gates, indexer).
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int wid = (item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                     item_ct1.get_local_id(2)) >>
                    5;
    const int lane = item_ct1.get_local_id(2) & 31;
    if (wid >= out * T) return;
    const int t = wid % T;
    const int e = wid / T;
    const float* wr = w + (size_t) e * in;
    const float* xr = x + (size_t) in * t;
    float acc = 0.0f;
#pragma unroll
    for (int k = lane; k < in; k += 32) acc += wr[k] * xr[k];
#pragma unroll
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    for (int o = 16; o > 0; o >>= 1) acc +=
        dpct::experimental::permute_sub_group_by_xor(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            acc, o);
    if (lane == 0) y[e + (size_t) out * t] = alpha * acc + (bias ? bias[e] : 0.0f);
}

__dpct_inline__ void rms_norm_kernel(const float *__restrict__ x,
                                     const float *__restrict__ w,
                                     float *__restrict__ y, int dim, int T,
                                     float eps) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    if (t >= T) return;
    auto &acc =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[GM_THREADS]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2);
    float local = 0.0f;
#pragma unroll
    for (int e = tid; e < dim; e += item_ct1.get_local_range(2)) local +=
        x[e + (size_t)dim * t] * x[e + (size_t)dim * t];
    acc[tid] = local;
    item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
    for (int span = item_ct1.get_local_range(2) / 2; span > 0; span >>= 1) {
        if (tid < span) acc[tid] += acc[tid + span];
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
    const float inv = sycl::rsqrt(acc[0] / (float)dim + eps);
#pragma unroll
    for (int e = tid; e < dim; e += item_ct1.get_local_range(2))
        y[e + (size_t) dim * t] = x[e + (size_t) dim * t] * inv * (w ? w[e] : 1.0f);
}

__dpct_inline__ void layer_norm_kernel(const float *__restrict__ x,
                                       const float *__restrict__ w,
                                       const float *__restrict__ b,
                                       float *__restrict__ y, int dim, int T,
                                       float eps) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    if (t >= T) return;
    auto &acc = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[2 * GM_THREADS]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    float* s_acc = acc;
    float* s_sq = acc + GM_THREADS;
    const int tid = item_ct1.get_local_id(2);
    float local = 0.0f, sq = 0.0f;
    for (int e = tid; e < dim; e += item_ct1.get_local_range(2)) {
        const float v = x[e + (size_t) dim * t];
        local += v;
        sq += v * v;
    }
    s_acc[tid] = local;
    s_sq[tid] = sq;
    item_ct1.barrier(sycl::access::fence_space::local_space);
#pragma unroll
    for (int span = item_ct1.get_local_range(2) / 2; span > 0; span >>= 1) {
        if (tid < span) {
            s_acc[tid] += s_acc[tid + span];
            s_sq[tid] += s_sq[tid + span];
        }
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
    const float mu = s_acc[0] / (float) dim;
    const float inv = sycl::rsqrt(s_sq[0] / (float)dim - mu * mu + eps);
#pragma unroll
    for (int e = tid; e < dim; e += item_ct1.get_local_range(2))
        y[e + (size_t) dim * t] = (x[e + (size_t) dim * t] - mu) * inv * w[e] + b[e];
}

__dpct_inline__ void l2_heads_kernel(const float *__restrict__ x,
                                     float *__restrict__ y, int dk, int n_head,
                                     int T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    if (idx >= n_head * T) return;
    const int h = idx % n_head;
    const int t = idx / n_head;
    const float* xt = x + ((size_t) t * n_head + h) * dk;
    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < dk; ++e) ss += xt[e] * xt[e];
    const float inv = sycl::rsqrt(ss + 1e-6f);
    float* yt = y + ((size_t) t * n_head + h) * dk;
#pragma unroll
    for (int e = 0; e < dk; ++e) yt[e] = xt[e] * inv;
}

__dpct_inline__ void sigmoid_kernel(float *__restrict__ x, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;
    x[i] = 1.0f / (1.0f + sycl::native::exp(-x[i]));
}

__dpct_inline__ void axpy_kernel(float *__restrict__ acc, float alpha,
                                 const float *__restrict__ v, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;
    acc[i] += alpha * v[i];
}

__dpct_inline__ void add_kernel(const float *__restrict__ a,
                                const float *__restrict__ b,
                                float *__restrict__ y, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;
    y[i] = a[i] + b[i];
}

__dpct_inline__ void mean_streams_kernel(const float *__restrict__ R,
                                         float *__restrict__ y, int n_embd,
                                         int hc, int T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    if (idx >= n_embd * T) return;
    const int t = idx / n_embd;
    const int e = idx % n_embd;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < hc; ++s) acc +=
        R[e + (size_t)n_embd * s + (size_t)n_embd * hc * t];
    y[e + (size_t) n_embd * t] = acc / (float) hc;
}

__dpct_inline__ void q_absorb_kernel(const float *__restrict__ wk_b,
                                     const float *__restrict__ q,
                                     float *__restrict__ y, int qk_nope,
                                     int kv_lora, int n_head, int T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    if (idx >= kv_lora * n_head * T) return;
    const int t = idx / (kv_lora * n_head);
    const int h = (idx / kv_lora) % n_head;
    const int c = idx % kv_lora;
    const float* w = wk_b + (size_t) qk_nope * kv_lora * h;           // (e, c) at e + qk_nope*c
    const float* qh = q + (size_t) qk_nope * h + (size_t) qk_nope * n_head * t;
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < qk_nope; ++e) acc +=
        w[(size_t)e + (size_t)qk_nope * c] * qh[e];
    y[c + (size_t) kv_lora * h + (size_t) kv_lora * n_head * t] = acc;
}

int blocks(int n) { return (n + GM_THREADS - 1) / GM_THREADS; }

__dpct_inline__ void bias_apply_kernel(float *__restrict__ y,
                                       const float *__restrict__ bias,
                                       float alpha, int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (i >= n) return;
    y[i] = alpha * y[i] + (bias ? bias[i] : 0.0f);
}

float *q8_scratch(size_t bytes) try {
    // PER DEVICE: the layer split runs two instances on two devices, and a single shared buffer
    // made the second device's kernels write into the first device's allocation (an out-of-bounds
    // illegal access that compute-sanitizer pinned to quantize_q8_1_kernel)
    static float* buf[64] = {};
    static size_t have[64] = {};
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) return nullptr;
    if (have[dev] < bytes) {
        if (buf[dev]) sycl::free((void *) buf[dev], dpct::get_in_order_queue());
        if (DPCT_CHECK_ERROR(buf[dev] = (float *)sycl::malloc_device(
                                 bytes, dpct::get_in_order_queue())) !=
            0) return nullptr;
        have[dev] = bytes;
    }
    return buf[dev];
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

dpct::err0 gm_gemv(const maya::core::WSlot &w, const float *x,
                   const float *bias, float alpha, float *y, int out, int in) {
    if (w.type == 0) {
        // warp-per-row: `out` warps of work, not `out` threads
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            dpct::get_in_order_queue()
                .parallel_for<dpct_kernel_name<class gemv_bias_kernel_ca8ed0>>(
                    sycl::nd_range<3>(sycl::range(1, 1, gm_blocks(out)) *
                                          sycl::range(1, 1, GM_THREADS),
                                      sycl::range(1, 1, GM_THREADS)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            gemv_bias_kernel(w.f32, x, bias, alpha, y, out, in,
                                             1);
                        });
        }
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        return 0;
    }
    if (in % 32) return 9;
    float* scratch = q8_scratch((size_t)(in / 32) * 64);
    if (!scratch) return 2;
    maya::kernels::quantize_q8_1_rows(x, 1, in, scratch, 0);
    maya::kernels::native_mmvq(w.type, w.q, scratch, y, in, out, 1,
                               &dpct::get_in_order_queue());
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        dpct::get_in_order_queue()
            .parallel_for<dpct_kernel_name<class bias_apply_kernel_d3f344>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks(out)) *
                                      sycl::range(1, 1, GM_THREADS),
                                  sycl::range(1, 1, GM_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    bias_apply_kernel(y, bias, alpha, out);
                });
    }
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    return 0;
}

// dequantize one quantized row tensor to F32 using ggml's trait table
static bool pack_dequant_tensor(const maya::TensorInfo& t, const uint8_t* src, std::vector<float>& dst,
                                std::string& err) {
    const ggml_type ty = (ggml_type) t.type;
    const ggml_type_traits* tt = ggml_get_type_traits(ty);
    if (tt == nullptr || tt->to_float == nullptr) {
        err = "pack: no dequantizer for tensor type " + std::to_string(t.type) + " (" + t.name + ")";
        return false;
    }
    // ONE call for the whole tensor: a GGUF tensor's data is contiguous and to_float dequantizes
    // a run of k elements.  (A per-block loop striding by a full tensor ROW per block was the
    // first attempt - every block past the first read from the wrong offset, which showed up as
    // "token 0 works, token 1 is zeros".)
    dst.resize((size_t) t.elements());
    tt->to_float(src, dst.data(), (int64_t) t.elements());
    return true;
}

}  // namespace

// ================================ geometry ================================

bool Glm5Geometry::from_gguf(const maya::GgufFile& g, Glm5Geometry& out, std::string& err) {
    if (const int r = glm_arch_route(g, out, err); r != 0) return r > 0;   // glm-dsa B1.2: glm-dsa, refusals
    // two spellings in the wild: llama.cpp's canonical "glm5-next" and unsloth's "glm5next" -
    // the KV PREFIX follows the file's own arch string, so it is detected once here
    const std::string p = g.get("glm5next.block_count") ? "glm5next." : "glm5-next.";
    const auto num = [&](const std::string& key, double def, bool& ok) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == maya::MetaType::ARRAY) {
            if (v->items.empty() || !v->items[0].is_num()) return def;
            return v->items[0].num();
        }
        if (!v->is_num()) return def;
        (void) ok;
        return v->num();
    };
    const auto arr_i = [&](const std::string& key, std::vector<int>& dst, int n_layers) {
        const auto* v = g.get(p + key);
        if (v && v->type == maya::MetaType::ARRAY && v->items.size() >= (size_t) n_layers)
            // the per-layer arrays count ALL blocks (the NextN layer included); the trunk uses
            // the first n_layers entries
#pragma unroll
            for (int i = 0; i < n_layers; ++i)
                dst[(size_t)i] = (int)v->items[(size_t)i].u;
        else if (v && v->is_num())
            std::fill(dst.begin(), dst.end(), (int) v->u);
    };
    bool ok = true;
    out.n_embd = (int) num("embedding_length", out.n_embd, ok);
    const int block_count = (int) num("block_count", out.n_layers, ok);
    // the trunk vs the NextN/MTP block: some converters (antirez's) emit an explicit
    // trunk_block_count; others (llama.cpp's, unsloth's) count the MTP layer INSIDE block_count
    // (46 with nextn_predict_layers 1).  Prefer the explicit key, derive otherwise.
    const int trunk_explicit = (int) num("trunk_block_count", 0, ok);
    const int nextn = (int) num("nextn_predict_layers", 0, ok);
    out.nextn = nextn;
    out.n_layers = trunk_explicit > 0 ? trunk_explicit : block_count - nextn;
    out.n_head = (int) num("attention.head_count", out.n_head, ok);
    out.q_lora = (int) num("attention.q_lora_rank", out.q_lora, ok);
    out.kv_lora = (int) num("attention.kv_lora_rank", out.kv_lora, ok);
    out.qk_nope = (int) num("attention.key_length_mla", out.qk_nope, ok);
    out.v_head = (int) num("attention.value_length_mla", out.v_head, ok);
    out.kda_head_dim = (int) num("kda.head_dim", out.kda_head_dim, ok);
    out.d_conv = (int) num("ssm.conv_kernel", out.d_conv, ok);
    out.kda_lb = (float) num("kda.gate_lower_bound", out.kda_lb, ok);
    out.idx_heads = (int) num("attention.indexer.head_count", out.idx_heads, ok);
    out.idx_key = (int) num("attention.indexer.key_length", out.idx_key, ok);
    out.idx_top_k = (int) num("attention.indexer.top_k", out.idx_top_k, ok);
    out.idx_kpool = (int) num("attention.indexer.kpool", out.idx_kpool, ok);
    out.idx_select_tail = (int) num("attention.indexer.kpool_select_tail", out.idx_select_tail, ok);
    out.hc = (int) num("hyper_connection.count", out.hc, ok);
    out.sinkhorn_iters = (int) num("hyper_connection.sinkhorn_iterations", out.sinkhorn_iters, ok);
    out.hc_eps = (float) num("hyper_connection.epsilon", out.hc_eps, ok);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", out.norm_eps, ok);
    out.n_expert = (int) num("expert_count", out.n_expert, ok);
    out.n_exp_used = (int) num("expert_used_count", out.n_exp_used, ok);
    out.n_ff_exp = (int) num("expert_feed_forward_length", out.n_ff_exp, ok);
    out.n_shared = (int) num("expert_shared_count", out.n_shared, ok);
    out.n_ff_dense = (int) num("feed_forward_length", out.n_ff_dense, ok);
    out.dense_lead = (int) num("leading_dense_block_count", out.dense_lead, ok);
    out.w_scale = (float) num("expert_weights_scale", 1.0, ok);
    out.norm_w = (int) num("expert_weights_norm", 1, ok);
    out.swiglu_exp = (float) num("swiglu_clamp_exp", out.swiglu_exp, ok);
    out.swiglu_shexp = (float) num("swiglu_clamp_shexp", out.swiglu_shexp, ok);
    if (const auto* v = g.get(p + "vocab_size")) out.n_vocab = (int) v->u;

    // the layer-type array: 0 marks a KDA (recurrent) layer
    out.n_head_kv.assign((size_t) out.n_layers, 0);
    arr_i("attention.head_count_kv", out.n_head_kv, out.n_layers);

    // the per-layer indexer type (glm5-next.cpp L46-47: optional array, absent means every layer
    // is full; a non-full DSA layer carries no indexer tensors and reuses the previous full
    // layer's selection).  The released GLM-5.3-Flash config is "full" for all 45 layers and this
    // runner implements the full indexer only - a shared-indexer model must be refused, not
    // silently mis-served.  (The llama.cpp loader also asserts these two invariants.)
    out.indexer_full.assign((size_t) out.n_layers, 1);
    arr_i("attention.indexer.types", out.indexer_full, out.n_layers);
    for (int il = 0; il < out.n_layers; ++il) {
        if (!out.is_recr(il) && !out.indexer_full[(size_t) il]) {
            err = "glm5_model: layer " + std::to_string(il) +
                  " uses a shared (non-full) k-pool indexer; this runner implements the full "
                  "indexer only (the released GLM-5.3-Flash is full on every layer)";
            return false;
        }
    }
    if (out.idx_kpool <= 1 || out.idx_top_k % out.idx_kpool != 0) {
        err = "glm5_model: the k-pool indexer requires kpool > 1 and top_k % kpool == 0";
        return false;
    }
    if (!out.idx_select_tail) {
        err = "glm5_model: kpool_select_tail=false is not exercised by any fixture; refuse until "
              "that path is tested (the released config selects the tail)";
        return false;
    }
    // the MLA cache row width follows attention.key_length (the FULL head dim); this runner's
    // latent cache holds exactly kv_lora floats per cell, so a disagreeing key_length means the
    // GGUF's metadata contract is off (deepseek2 convention: key_length = kv_lora + rope)
    if (const auto* v = g.get(p + "attention.key_length")) {
        const double key_length = v->is_num() ? v->num() : (v->items.empty() ? -1 : v->items[0].num());
        if (key_length != (double) out.kv_lora) {
            err = "glm5_model: attention.key_length " + std::to_string(key_length) +
                  " != kv_lora_rank " + std::to_string(out.kv_lora) +
                  " (nope-only MLA holds the bare latent; a rope tail is not supported)";
            return false;
        }
    }
    if (out.qk_nope != out.v_head) {
        err = "glm5_model: this runner assumes the released nope-MLA (qk_nope == v_head)";
        return false;
    }
    if (out.hc != 4) {
        err = "glm5_model: hc != 4 is not supported (the mHC kernels pin 4 streams)";
        return false;
    }
    return true;
}

// ================================ the model ================================

Glm5Model::~Glm5Model() {
    ckpt_join();
    tp_destroy();   // tensor parallel: the other members and the host side first (glm_tp.cu)
    split_rows_crew_destroy();   // the crews' workers hold every part's address: joined before the tail parts are freed
    rows_crew_destroy();
    if (split_next_) split_next_.reset();   // the tail half first (its service thread, its device)
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_); // every free below belongs to this half's device
    if (abl_r_ != nullptr) sycl::free(
        abl_r_, dpct::get_in_order_queue()); // (--ablate: this part's copy of
                                             // the direction)
    mtp_carry_forget();   // glm-dsa B15.3: this part's NextN carrier rows
    if (!seq_.empty()) {   // MAYA_GLM_SEQS: sequence 0 goes back to the members (freed below), the others here
        seq_bind(0);
        for (size_t s = 0; s < seq_.size(); ++s) {
            SeqCtx& c = seq_[s];
            if (s > 0) {
                if (c.state) sycl::free((void *) c.state, dpct::get_in_order_queue());
                snap_buf_free(c.snap, c.snap_host);
                snap_buf_free(c.snap_pool, c.snap_host);
                if (c.kda_bak)
                    sycl::free((void *) c.kda_bak, dpct::get_in_order_queue());
                kv_stream_free(c.kv);   // (sequence 0's is kv_, freed below)
            }
            if (c.hop_h) sycl::free((void *) c.hop_h, dpct::get_in_order_queue());
            if (c.emb_h) sycl::free((void *) c.emb_h, dpct::get_in_order_queue());
            if (c.tok_h) sycl::free((void *) c.tok_h, dpct::get_in_order_queue());
            if (c.ev_hop) dpct::destroy_event(c.ev_hop);
            if (c.ev_done) dpct::destroy_event(c.ev_done);
        }
        seq_.clear();
    }
    rows_destroy();
    mtpw_destroy();
    fast_destroy();
    pen_free();
    if (!stage_workers_.empty()) {
        // stop the staging pool: without this the workers block in stage_cv_ forever and the
        // process hangs at exit (their std::thread destructors must see joined threads)
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_quit_ = true;
        }
        stage_cv_.notify_all();
        for (auto& w : stage_workers_) w.join();
        stage_workers_.clear();
    }
    if (stream_hop_) {
        maya::gpuport::destroy_queue(stream_hop_);
        dpct::destroy_event((dpct::event_ptr)ev_a_pipe_);
        dpct::destroy_event((dpct::event_ptr)ev_h_pipe_);
    }
    for (void* ev : ev_h2d_)
        if (ev) dpct::destroy_event((dpct::event_ptr)ev);
    if (hop_side_) sycl::free((void *) hop_side_, dpct::get_in_order_queue());
    if (timing_ && t_tokens_ > 0) {
        const double n = (double) t_tokens_;
        std::fprintf(stderr,
                     "glm timing: %lld tokens | dense %.1f ms/tok | expert tail %.1f ms/tok (pool host %.1f) "
                     "| rest %.1f ms/tok | pool hits %llu misses %llu\n",
                     (long long) t_tokens_, t_dense_ / n, t_tail_ / n, t_pool_host_ / n, t_rest_ / n,
                     (unsigned long long) pool_hits_, (unsigned long long) pool_misses_);
    }
    for (void* ev : {tev_a_, tev_b_, tev_c_, tev_d_})
        if (ev) dpct::destroy_event((dpct::event_ptr)ev);
    if (!bias_tab_.empty()) {   // on the tail's device (freed above with its half; the device itself is still there)
        /* DPCT1093: The "bias_dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(bias_dev_);
        for (float* t : bias_tab_)
            if (t) sycl::free((void *) t, dpct::get_in_order_queue());
        bias_tab_.clear();
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
    }
    if (d_tok_) sycl::free((void *) d_tok_, dpct::get_in_order_queue());
    // the head split's own (the helper's rows live in w_arena_)
    if (hh_s_) dpct::get_current_device().destroy_queue(hh_s_);
    if (hh_xq_) sycl::free((void *) hh_xq_, dpct::get_in_order_queue());
    hh_xq_ = nullptr;
    for (dpct::event_ptr &e : hh_ev_)
        if (e) DPCT_CHECK_ERROR(dpct::destroy_event(e)), e = nullptr;
    for (dpct::event_ptr &e : ht_ev_)
        if (e) DPCT_CHECK_ERROR(dpct::destroy_event(e)), e = nullptr;
    if (slot_bounce_)(void)
        DPCT_CHECK_ERROR(sycl::free((void *) slot_bounce_, dpct::get_in_order_queue()));
    slot_bounce_ = nullptr;
    if (ht_x_h_) sycl::free((void *) ht_x_h_, dpct::get_in_order_queue());
    if (ht_xq_h_) sycl::free((void *) ht_xq_h_, dpct::get_in_order_queue());
    if (ht_lg_h_) sycl::free((void *) ht_lg_h_, dpct::get_in_order_queue());
    if (ht_pair_h_) sycl::free((void *) ht_pair_h_, dpct::get_in_order_queue());
    if (ht_pair_d_) sycl::free((void *) ht_pair_d_, dpct::get_in_order_queue());
    hh_s_ = &dpct::get_in_order_queue();
    ht_xq_h_ = nullptr;
    ht_x_h_ = ht_lg_h_ = nullptr;
    ht_pair_h_ = ht_pair_d_ = nullptr;
    head_helper_ = nullptr;
    if (w_arena_) sycl::free((void *) w_arena_, dpct::get_in_order_queue());
    if (mtp_arena_) sycl::free((void *) mtp_arena_, dpct::get_in_order_queue());
    kv_stream_free(kv_);
    if (state_) sycl::free((void *) state_, dpct::get_in_order_queue());
    if (sc_) sycl::free((void *) sc_, dpct::get_in_order_queue());
    if (d_pos_) sycl::free((void *) d_pos_, dpct::get_in_order_queue());
    if (pool_) sycl::free((void *) pool_, dpct::get_in_order_queue());
    if (dev_xq_) sycl::free((void *) dev_xq_, dpct::get_in_order_queue());
    if (dev_scratch_) sycl::free((void *) dev_scratch_, dpct::get_in_order_queue());
    if (dev_hit_out_) sycl::free((void *) dev_hit_out_, dpct::get_in_order_queue());
    if (bounce_) sycl::free((void *) bounce_, dpct::get_in_order_queue());
    if (plan_host_) sycl::free((void *) plan_host_, dpct::get_in_order_queue());
}

bool Glm5Model::load(const std::string& gguf_path, int64_t max_ctx, std::string& err) {
    maya::GgufFile gguf(gguf_path);
    if (!Glm5Geometry::from_gguf(gguf, g_, err)) return false;
    if (!glm_geometry_check(g_, [&](const std::string& n) { return gguf.find(n); }, 0, 0, err) ||
        !glm_forward_available(g_, err)) return false;   // glm-dsa B1.4: tensor shapes; glm-dsa forward gate
    max_ctx_ = max_ctx;
    dev_ = 0;
    l0_ = 0;
    l1_ = g_.n_layers;

    // every tensor must be F32: quantized weights are the pack-integration step, not this runner's
    // (the NextN/MTP tensors are skipped entirely - they would waste ~2.5 GB of arena)
    auto is_nextn = [&](const std::string& name) {
        if (name.rfind("blk.", 0) != 0) return false;
        const std::string il = name.substr(4, name.find('.', 4) - 4);
        return std::all_of(il.begin(), il.end(), ::isdigit) && std::stoi(il) >= g_.n_layers;
    };
    uint64_t bytes = 0;
    for (const auto& t : gguf.tensors()) {
        if (is_nextn(t.name)) continue;
        if (t.type != 0) {
            err = "glm5_model: tensor " + t.name + " is not F32 - quantized glm5-next GGUFs need the packer "
                  "(docs/GLM5-FLASH.md Phase 3)";
            return false;
        }
        bytes += ((uint64_t) t.elements() * sizeof(float) + 255u) & ~(uint64_t) 255u;
    }
    GM_CHECK(DPCT_CHECK_ERROR(w_arena_ = (float *)sycl::malloc_device(
                                  bytes, dpct::get_in_order_queue())),
             err);
    uint64_t at = 0;
    for (const auto& t : gguf.tensors()) {
        if (is_nextn(t.name)) continue;
        const uint64_t n = (uint64_t) t.elements() * sizeof(float);
        /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
        GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                     (uint8_t *)w_arena_ + at, gguf.tensor_data(t), n).wait()),
                 err);
        w_[t.name] = (const float*) ((uint8_t*) w_arena_ + at);
        ws_map_[t.name] = maya::core::WSlot{(const float*) ((uint8_t*) w_arena_ + at), 0, nullptr, 0, 0};
        at += (n + 255u) & ~(uint64_t) 255u;
    }

    // ---- the state arena (glm-dsa B4.1: the layout descriptor; the reference path keeps every position's indexer
    //      key / gate, F32 latents)
    const int64_t max_pools = max_ctx / g_.idx_kpool;
    if (!state_carve(max_ctx, GlmStateMode::SlowF32, (int) max_ctx, -1, err)) return false;
    GM_CHECK(DPCT_CHECK_ERROR(state_ = (float *)sycl::malloc_device(
                                  state_bytes_, dpct::get_in_order_queue())),
             err);

    // ---- the scratch arena (one token's activations; every region reused per token)
    const int64_t ff_max = std::max<long long>({g_.n_ff_dense, (int64_t) g_.n_ff_exp * g_.n_shared});
    int64_t s = 0;
    auto take = [&](int64_t n) {
        const int64_t at2 = s;
        s += n;
        return at2;
    };
    sc_mixed = take(g_.n_embd);
    sc_emb = take(g_.n_embd);
    sc_x = take(g_.n_embd);
    sc_pre = take(g_.hc);
    sc_post = take(g_.hc);
    sc_comb = take((int64_t) g_.hc * g_.hc);
    sc_inv = take(1);
    sc_proj = take(g_.d_inner());
    sc_conv[0] = take(g_.d_inner());
    sc_conv[1] = take(g_.d_inner());
    sc_conv[2] = take(g_.d_inner());
    sc_g = take(g_.d_inner());
    sc_g1 = take(g_.d_inner());
    sc_beta = take(g_.n_head);
    sc_tmp = take(std::max<long long>({g_.kda_head_dim, g_.q_lora, g_.idx_key, (int64_t) g_.n_expert}));
    sc_scan = take(g_.d_inner());
    sc_g2 = take(g_.d_inner());
    sc_gated = take(g_.d_inner());
    sc_qr = take(g_.q_lora);
    sc_kv = take(g_.kv_lora);
    sc_q = take((int64_t) g_.n_head * g_.qk_nope);
    sc_qabs = take((int64_t) g_.kv_lora * g_.n_head);
    sc_iq = take((int64_t) g_.idx_heads * g_.idx_key);
    sc_iw = take(g_.idx_heads);
    sc_score = take(max_pools);
    sc_cells = take(g_.n_sel_max());
    sc_attn = take((int64_t) g_.v_head * g_.n_head);
    sc_gate = take(ff_max);
    sc_up = take(ff_max);
    sc_h = take(ff_max);
    sc_dn = take(g_.n_embd);
    sc_moe = take(g_.n_embd);
    sc_sh = take(g_.n_embd);
    sc_ffn = take(g_.n_embd);
    sc_mixer = take(g_.n_embd);
    sc_head = take(g_.n_embd);
    sc_logits = take(g_.n_vocab);
    sc_ids = take(g_.n_exp_used);   // int32
    sc_rw = take(g_.n_exp_used);
    sc_bytes_ = (uint64_t) s * sizeof(float);
    GM_CHECK(DPCT_CHECK_ERROR(sc_ = (float *)sycl::malloc_device(
                                  sc_bytes_, dpct::get_in_order_queue())),
             err);
    GM_CHECK(DPCT_CHECK_ERROR(d_pos_ = sycl::malloc_device<int>(
                                  1, dpct::get_in_order_queue())),
             err);
    if (g_.arch == GlmArch::GlmDsa && !dsa_ref_setup(err)) return false;   // glm-dsa B3.5: the glm-dsa reference state
    loaded_ = true;
    reset();
    return true;
}

void Glm5Model::reset() try {
    if (!loaded_) return;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    // The state zeroed on the stream that reads it next, and waited for: the fast path's streams are non-blocking, so
    // nothing orders a legacy-stream memset before them. Windows' HIP runtime submits queued work only when the host
    // waits on it - the next conversation's prompt read the previous one's state, and the memset landed in the middle
    // of it (#133: a conversation taken back from a slot answered the other one's question, then looped).
    if (fast_ != nullptr) {
        fast_->cs->memset(state_, 0, state_bytes_);
        kv_stream_reset_maps();   // (the zeroed slots hold no block now - on the same stream)
        if (fast_->md.route_err_d != nullptr)
            fast_->cs->memset(fast_->md.route_err_d, 0, sizeof(int));
        if (DPCT_CHECK_ERROR(fast_->cs->wait()) == 0 && fast_->route_error_h)
            *fast_->route_error_h = 0;   // a failed route belongs to the previous request
    } else {
        dpct::get_in_order_queue().memset(state_, 0, state_bytes_).wait();
        dpct::get_in_order_queue().wait();
    }
    pos_ = 0;
    mtp_hx_pos_ = -1;   // (head_x holds no position of the new sequence)
    mtp_carry_reset();   // glm-dsa: a sequence starting at pos 0 drafts from a zero carrier
    dflash_reset();   // a new sequence: the drafter's cached positions belong to the old one
    for (auto& m : tp_peers_) m->reset();   // tensor parallel: every member's share of the state (glm_tp.cu)
    if (split_next_) {
        split_next_->reset();
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---- KV streaming (maya/kernels/glm_kv_stream.hpp)
// OWNER-DECISIONS 36: `--kv-streaming on` (the setup's, no window of the user's: MAYA_GLM_KV_AUTO=1) streams a
// glm-dsa model's caches only when the whole cache does not fit; load_pack_place decides at the start from the
// split planner's measured budget (glm_dsa_kv_auto / glm_search_bounds) and sets this for the load: 1 = keep every
// cell in VRAM.  Flash never sets it.
static int s_kv_auto_resident = 0;

int64_t Glm5Model::kv_resident_cells(int kpool, int64_t max_ctx) {
    if (s_kv_auto_resident != 0) return 0;
    const char* v = getenv("MAYA_GLM_KV_RESIDENT");
    const long long want = v != nullptr ? std::atoll(v) : 0;
    if (want <= 0 || kpool <= 0) return 0;
    // MAYA_GLM_KV_RESIDENT_TEST_MIN=<n>: a lower floor, for tests that make a short context evict (L1-6; the resolve
    // still needs kKvResolveBlock pages and room for a whole selection)
    const char* tm = getenv("MAYA_GLM_KV_RESIDENT_TEST_MIN");
    const int64_t floor = tm != nullptr && std::atoll(tm) > 0 ? std::atoll(tm) : maya::kernels::glmf::kKvResidentMin;
    int64_t cells = std::max<int64_t>(want, floor);
    cells = (cells + kpool - 1) / kpool * kpool;
    return cells < max_ctx ? cells : 0;   // a context of N positions or fewer is not streamed
}

int64_t Glm5Model::kv_resident() const {
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get())   // (a part without DSA layers streams none)
        if (m->kv_ != nullptr) return m->kv_->slots * m->kv_->page;
    return 0;
}

// This part's DSA layers (the NextN block's too) keep a sequence's latent cache in one pinned, device-mapped host
// allocation - the authoritative copy, written by both dsa_preps - and `cells` positions of it in VRAM: the state arena's
// latent runs are the VRAM slots, and every layer gets a residency map (one device allocation for all of them), nothing
// resident.  ctx: that sequence's context.  Under WSL the driver pins only about 1 GB in all, which the start reports as
// an error.  Null with err empty: no DSA layer on this part.
Glm5Model::KvStream* Glm5Model::kv_stream_make(int64_t cells, int64_t ctx, std::string& err) {
    namespace k = maya::kernels;
    const std::vector<int> ls = dsa_layers();
    if (ls.empty()) return nullptr;
    auto* K = new KvStream();
    K->page = g_.idx_kpool;
    K->row_bytes = lat_q8_ ? k::glmf::lat8_rec_bytes(g_.kv_lora) : g_.kv_lora * 2;
    K->slots = cells / K->page;
    K->n_blocks = (ctx + K->page - 1) / K->page;
    const auto fail = [&](const std::string& e) {
        err = e;
        kv_stream_free(K);
        return nullptr;
    };
    if (K->slots < k::glmf::kKvResolveBlock || (int64_t) K->page * K->row_bytes % 16 != 0)
        return fail("KV streaming: " + std::to_string(K->slots) + " pages of " + std::to_string(K->page * K->row_bytes) +
                    " bytes a layer - the resolve needs at least " + std::to_string(k::glmf::kKvResolveBlock) +
                    " pages of whole 16-byte runs");
    // L1-6 glm-dsa: k_pe kept apart (FP16 rows) gets its own host copy after the latent's, one map for both
    if (g_.arch == GlmArch::GlmDsa && lay_.kpe_pp > 0) K->kpe_row_bytes = g_.qk_rope * 2;
    if ((int64_t) K->page * K->kpe_row_bytes % 16 != 0) return fail("KV streaming: k_pe rows are not whole 16-byte runs");
    const uint64_t lat_bytes = (uint64_t) K->n_blocks * K->page * K->row_bytes;
    const uint64_t layer_bytes = lat_bytes + (uint64_t) K->n_blocks * K->page * K->kpe_row_bytes;
    K->host_bytes = layer_bytes * ls.size();
    uint8_t* d = nullptr;
    /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
    /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
    if (DPCT_CHECK_ERROR(K->host_arena = (uint8_t *)sycl::malloc_host(
                             K->host_bytes, dpct::get_in_order_queue())) != 0 ||
        DPCT_CHECK_ERROR(*(void **)&d = (uint8_t *)K->host_arena) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        char b[320];
        std::snprintf(b, sizeof b, "KV streaming: cannot pin %.2f GB of RAM for the latent cache - lower the context, or "
                      "turn it off (--kv-streaming off in the config's args; under WSL the driver pins only about 1 GB in "
                      "all)", (double) K->host_bytes / 1e9);
        return fail(b);
    }
    const auto a16 = [](uint64_t n) { return (n + 15) & ~(uint64_t) 15; };
    const uint64_t per = a16((uint64_t) K->n_blocks * 4) + 5 * a16((uint64_t) K->slots * 4) + a16(k::kKvCtlInts * 4);
    if (DPCT_CHECK_ERROR(K->map_arena = (void *)sycl::malloc_device(
                             per * ls.size(), dpct::get_in_order_queue())) !=
        0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        K->map_arena = nullptr;
        return fail("KV streaming: the residency maps did not allocate");
    }
    K->host.assign((size_t) g_.n_layers + 1, nullptr);
    if (K->kpe_row_bytes > 0) K->kpe_host.assign((size_t) g_.n_layers + 1, nullptr);
    K->map.assign((size_t) g_.n_layers + 1, k::KvStreamMap{});
    for (size_t i = 0; i < ls.size(); ++i) {
        const size_t il = (size_t) ls[i];
        K->host[il] = d + i * layer_bytes;
        if (K->kpe_row_bytes > 0) K->kpe_host[il] = d + i * layer_bytes + lat_bytes;
        uint8_t* at = (uint8_t*) K->map_arena + i * per;
        const auto take = [&](uint64_t n) {
            int32_t* r = (int32_t*) at;
            at += a16(n * 4);
            return r;
        };
        k::KvStreamMap& m = K->map[il];
        m.page_table = take((uint64_t) K->n_blocks);
        m.slot_block = take((uint64_t) K->slots);
        m.slot_stamp = take((uint64_t) K->slots);
        m.slot_ref = take((uint64_t) K->slots);
        m.miss_block = take((uint64_t) K->slots);
        m.miss_slot = take((uint64_t) K->slots);
        m.ctl = take(k::kKvCtlInts);
        m.n_blocks = K->n_blocks;
        m.n_slots = K->slots;
        k::kv_stream_reset(m, nullptr);
    }
    if (DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw()) !=
        0) return fail("KV streaming: the residency maps did not reset");
    std::fprintf(stderr, "glm pack: CUDA%d KV streaming: %lld of %lld positions of each of %zu DSA layers in VRAM (%.2f "
                         "GB), the latent cache in %.2f GB of pinned RAM\n", dev_, (long long) cells, (long long) ctx,
                 ls.size(), (double) cells * (K->row_bytes + K->kpe_row_bytes) * ls.size() / 1e9,
                 (double) K->host_bytes / 1e9);
    return K;
}

void Glm5Model::kv_stream_free(KvStream* K) {
    if (K == nullptr) return;
    if (K->host_arena) sycl::free((void *) K->host_arena, dpct::get_in_order_queue());
    if (K->map_arena) sycl::free((void *) K->map_arena, dpct::get_in_order_queue());
    delete K;
}

// the first sequence's stream (the only one without MAYA_GLM_SEQS); the prompt path's staging copy is sized for it,
// the longest context of them all
bool Glm5Model::kv_stream_setup(int64_t cells, std::string& err) {
    kv_ = kv_stream_make(cells, max_ctx_, err);
    if (kv_ != nullptr) kv_stage_bytes_ = (uint64_t) kv_->n_blocks * kv_->page * (kv_->row_bytes + kv_->kpe_row_bytes);
    return kv_ != nullptr || err.empty();
}

// Every block evicted (the slots' contents are stale or zeroed); the host copies are not cleared - no reader names a
// position before this sequence has written it.  On the compute stream, after anything still queued there.
void Glm5Model::kv_stream_reset_maps() {
    if (kv_ == nullptr) return;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    for (const auto& m : kv_->map)
        if (m.page_table != nullptr) maya::kernels::kv_stream_reset(m, fast_ != nullptr ? (void*) fast_->cs : nullptr);
}

Glm5Model::KvStreamStats Glm5Model::kv_stream_stats() const {
    KvStreamStats r;
    int cur = 0;
    cur = dpct::get_current_device_id();
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        std::vector<const KvStream*> ks = {m->kv_};   // the bound sequence's, and every other's (MAYA_GLM_SEQS)
        for (const SeqCtx& c : m->seq_) ks.push_back(c.kv);
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        if (m->fast_ != nullptr) m->fast_->cs->wait();
        for (const KvStream* K : ks) {
            if (K == nullptr) continue;
            for (const auto& mp : K->map) {
                if (mp.page_table == nullptr) continue;
                const maya::kernels::KvStreamCounters c = maya::kernels::kv_stream_counters(mp);
                r.lookups += c.lookups;
                r.misses += c.misses;
                r.overflow = r.overflow || c.overflow;
            }
            r.host_gb += (double) K->host_bytes / 1e9;
            r.block_bytes = K->page * (K->row_bytes + K->kpe_row_bytes);   // (L1-6: + k_pe on glm-dsa)
        }
    }
    /* DPCT1093: The "cur" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(cur);
    return r;
}

bool Glm5Model::forward(const std::vector<int32_t> &tokens,
                        std::vector<float> &logits_out, std::string &err) try {
    if (!loaded_) {
        err = "glm5_model: not loaded";
        return false;
    }
    if (pos_ + (int64_t) tokens.size() > max_ctx_) {
        err = "glm5_model: the sequence exceeds max_ctx";
        return false;
    }
    if (fast_ != nullptr) return forward_fast(tokens, logits_out, err);
    // more than one token at a time + a split = the teacher-forced pipeline (MAYA_GLM_PIPE=0
    // forces the serial per-token path, for A/B and as a fallback)
    if (split_next_ && !split_next_->split_next_ && tokens.size() > 1 && getenv("MAYA_GLM_PIPE") == nullptr) {
        return forward_pipeline(tokens, logits_out, err);
    }
    for (int32_t t : tokens)
        if (!step(t, err)) return false;
    // the logits live on the LAST half's device (with a split, reading them from device 0 would
    // need peer access, which is closed on this driver)
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    /* DPCT1093: The "tail->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(tail->dev_);
    logits_out.resize((size_t) g_.n_vocab);
    GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                  .memcpy(logits_out.data(),
                                          tail->sc_ + tail->sc_logits,
                                          (size_t)g_.n_vocab * sizeof(float))
                                  .wait()),
             err);
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

const float *
Glm5Model::logit_bias_table(int slot,
                            const std::vector<std::pair<int32_t, float>> &bias,
                            std::string &err) try {
    if (bias.empty()) return nullptr;
    if (slot < 0 || slot >= seq_count()) {
        err = "logit_bias: no conversation slot " + std::to_string(slot);
        return nullptr;
    }
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    const size_t n = (size_t) g_.n_vocab;
    std::vector<float> host(n, 0.0f);
    for (const auto& [id, b] : bias) {
        if (id < 0 || (size_t) id >= n) {
            err = "logit_bias: token " + std::to_string(id) + " is outside the vocabulary";
            return nullptr;
        }
        host[(size_t) id] = b;
    }
    /* DPCT1093: The "tail->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(tail->dev_);
    if (bias_tab_.empty()) {
        bias_tab_.assign((size_t) seq_count(), nullptr);
        bias_dev_ = tail->dev_;
    }
    float*& tab = bias_tab_[(size_t) slot];
    dpct::err0 e = tab == nullptr
                       ? DPCT_CHECK_ERROR(tab = sycl::malloc_device<float>(
                                              n, dpct::get_in_order_queue()))
                       : 0;
    // synchronous: the table is written before any of this request's samples read it, and no earlier request's
    // sample still reads it (a slot runs one request at a time, and its last sample was synchronised)
    if (e == 0) e =
        DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                             .memcpy(tab, host.data(), n * sizeof(float))
                             .wait());
    // a copy from pageable memory can return before its DMA lands, and the sampler runs on non-blocking streams
    // that do not wait for the default stream: wait for it here
    if (e == 0) e = DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw());
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (e != 0) {
        /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
        /* DPCT1001: The statement could not be removed. */
        err = std::string("logit_bias: the table did not upload: ") +
              maya::gpuport::error_name(e);
        return nullptr;
    }
    return tab;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

int Glm5Model::sample_token(maya::kernels::SamplerParams &sp,
                            std::string &err) try {
    // the fast path already ran the greedy argmax on the device at the end of the forward (an unbiased one)
    if (fast_ != nullptr && sp.greedy && sp.logit_bias == nullptr && sp.penalty_last_n <= 0 && last_tok_ >= 0)
        return last_tok_;
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    if (tail->d_tok_ == nullptr) {
        err = "glm5_model: no sampler buffer";
        return -1;
    }
    if (tail->fast_ != nullptr) {
        const int tok = tail->fast_sample(sp, err);
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        return tok;
    }
    /* DPCT1093: The "tail->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(tail->dev_);
    tail->pick_tokens(tail->sc_ + tail->sc_logits, 1, sp, nullptr, 0,
                      tail->d_tok_, &dpct::get_in_order_queue());
    int tok = -1;
    if (DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                             .memcpy(&tok, tail->d_tok_, sizeof(int))
                             .wait()) != 0) {
        /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        err = std::string("glm5_model: sampler copy: ") +
              maya::gpuport::error_name(0);
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        return -1;
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return tok;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// PENALTIES (#273): see the header.  The rows are built on the host from the request's history and copied on the
// pick's own stream right before it, from a ring of pinned rows: before a row is written again, the pick that read it
// is waited for (its event) - 64 picks back, so in practice never.
bool Glm5Model::pen_alloc(int w, std::string &err) try {
    for (dpct::event_ptr &ev : pen_ev_)
        if (ev != nullptr)
            ev->wait_and_throw(); // (every pick that reads the old rows done)
    int cur = 0;
    cur = dpct::get_current_device_id();
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    pen_free();
    const size_t bytes = (size_t) kPenRows * (size_t) w * sizeof(int32_t);
    /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
    bool ok = DPCT_CHECK_ERROR(pen_h_ = (int32_t *)sycl::malloc_host(
                                   bytes, dpct::get_in_order_queue())) == 0 &&
              DPCT_CHECK_ERROR(pen_d_ = (int32_t *)sycl::malloc_device(
                                   bytes, dpct::get_in_order_queue())) == 0;
    for (dpct::event_ptr &ev : pen_ev_)
        ok = ok && DPCT_CHECK_ERROR(ev = new sycl::event()) == 0;
    if (!ok) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        pen_free();
        err = "the penalty rows did not allocate";
    } else {
        pen_w_ = w;
        pen_next_ = 0;
    }
    /* DPCT1093: The "cur" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(cur);
    return ok;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void Glm5Model::pen_free() {   // (on this part's device)
    if (pen_h_ != nullptr) sycl::free((void *) pen_h_, dpct::get_in_order_queue());
    if (pen_d_ != nullptr) sycl::free((void *) pen_d_, dpct::get_in_order_queue());
    for (dpct::event_ptr &ev : pen_ev_) {
        if (ev != nullptr) dpct::destroy_event(ev);
        ev = nullptr;
    }
    pen_h_ = nullptr;
    pen_d_ = nullptr;
    pen_w_ = 0;
}

void Glm5Model::dump_logits(const float *logits, int T, dpct::queue_ptr s) {
    // MAYA_GLM_DUMP_LOGITS=<file> (a test, off unless set): every logit row a token is picked from (sampled picks and the greedy argmax sites), in call order - int32
    // n_vocab, int32 0, then the rows as float32 (harness/glm/oracle.sh hashes them: GLM's logit-level check, the
    // counterpart of maya-ds4's --dump-logits).  The rows are read back before the pick: slow, a test's.
    {
        const int V = (int) g_.n_vocab;
        static std::FILE* const dump = [] {
            const char* f = std::getenv("MAYA_GLM_DUMP_LOGITS");
            std::FILE* x = f != nullptr && f[0] != '\0' ? std::fopen(f, "wb") : nullptr;
            if (f != nullptr && x == nullptr) std::fprintf(stderr, "glm: MAYA_GLM_DUMP_LOGITS=%s: cannot write it\n", f);
            return x;
        }();
        if (dump != nullptr && T > 0) {
            static std::mutex mu;
            static bool head = false;
            std::lock_guard<std::mutex> lk(mu);
            std::vector<float> rows((size_t) T * (size_t) V);
            if (DPCT_CHECK_ERROR(s->wait()) == 0 &&
                DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                     .memcpy(rows.data(), logits,
                                             rows.size() * sizeof(float))
                                     .wait()) == 0) {
                if (!head) {
                    const int32_t h[2] = {V, 0};
                    std::fwrite(h, sizeof h, 1, dump);
                    head = true;
                }
                std::fwrite(rows.data(), sizeof(float), rows.size(), dump);
                std::fflush(dump);
            } else {
                /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
                (void)0;
                std::fprintf(stderr, "glm: MAYA_GLM_DUMP_LOGITS: a row could not be read back\n");
            }
        }
    }
}

void Glm5Model::pick_tokens(const float *logits, int T,
                            const maya::kernels::SamplerParams &sp,
                            const int32_t *win, int n0, int *out,
                            dpct::queue_ptr s) {
    const int V = (int) g_.n_vocab;
    dump_logits(logits, T, s);
    if (sp.penalty_last_n <= 0) {   // no penalties: the call every site made before, nothing else
        maya::kernels::sample_tokens(logits, T, V, nullptr, 0, sp, out, s);
        return;
    }
    const std::vector<int32_t>* H = sp.host_history;
    const int h = std::min(sp.penalty_last_n, kPenCap);
    std::string why;
    std::unique_lock<std::mutex> lk(pen_mu_);
    if (H == nullptr || H->empty()) why = "no history was handed over";
    else if (T < 1 || T > kPenRows || n0 < 0 || n0 + T > kWinMax || (win == nullptr && n0 + T > 1))
        why = "rows that are not a window's";
    else if (h > pen_w_) pen_alloc(std::max(h, 256), why);
    if (!why.empty()) {   // (a bug, not a request's doing: said, and the pick made without them rather than none)
        lk.unlock();
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "glm penalties: %s - picks without the penalties (said once)\n", why.c_str());
        maya::kernels::SamplerParams q = sp;
        q.penalty_last_n = 0;
        maya::kernels::sample_tokens(logits, T, V, nullptr, 0, q, out, s);
        return;
    }
    // a window's first token is the history's last (what the state was fed last): a caller that lets them part would
    // count the wrong tokens
    if (win != nullptr && win[0] != H->back()) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "glm penalties: a window starts with %d, the history ends with %d (said once)\n",
                         (int) win[0], (int) H->back());
    }
    int r = pen_next_;
    if (r + T > kPenRows) r = 0;
    pen_next_ = r + T;
    for (int i = r; i < r + T; ++i) pen_ev_[i]->wait_and_throw();
    // row t: the last h of (H, win[1 .. n0 + t]), -1 in the unused front slots (rows contiguous at stride h)
    int32_t* host = pen_h_ + (size_t) r * (size_t) pen_w_;
    const int64_t nH = (int64_t) H->size();
    for (int t = 0; t < T; ++t) {
        int32_t* row = host + (size_t) t * (size_t) h;
        const int64_t avail = nH + n0 + t;
        const int take = (int) std::min<int64_t>(h, avail);
        std::fill(row, row + (h - take), -1);
        for (int j = 0; j < take; ++j) {
            const int64_t i = avail - take + j;
            row[h - take + j] = i < nH ? (*H)[(size_t) i] : win[1 + (i - nH)];
        }
    }
    int32_t* dev = pen_d_ + (size_t) r * (size_t) pen_w_;
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    s->memcpy(dev, host, (size_t)T * (size_t)h * sizeof(int32_t));
    maya::kernels::SamplerParams q = sp;
    q.penalty_last_n = h;
    maya::kernels::sample_tokens(logits, T, V, dev, h, q, out, s);
    for (int i = r; i < r + T; ++i) dpct::sync_barrier(pen_ev_[i], s);
}

// the last part's side of the head split: the helper and the pinned rows a pick crosses with
bool Glm5Model::head_split_link(Glm5Model *helper, std::string &err) try {
    if (helper == nullptr || !helper->head_half_ ||
        helper->hh_s_ == &dpct::get_in_order_queue()) return true;
    namespace x3 = maya::kernels::exl3;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    const size_t E = (size_t) g_.n_embd, nc = (size_t) (g_.n_vocab - helper->head_c0_);
    // the slots' q8_1 activations too: a NATIVE half's rows take them (mv's rule - a quantized type's job without
    // its q8_1 is refused; EXL3's rows take the floats alone, this split's original shape)
    const size_t xq_b = E / 32 * 36;
    /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
    if (DPCT_CHECK_ERROR(ht_x_h_ = sycl::malloc_host<float>(
                             kPipeSlots * E, dpct::get_in_order_queue())) !=
            0 ||
        /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        DPCT_CHECK_ERROR(ht_xq_h_ = (uint8_t *)sycl::malloc_host(
                             kPipeSlots * xq_b, dpct::get_in_order_queue())) !=
            0 ||
        /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        DPCT_CHECK_ERROR(ht_lg_h_ = sycl::malloc_host<float>(
                             kPipeSlots * nc, dpct::get_in_order_queue())) !=
            0 ||
        /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        DPCT_CHECK_ERROR(ht_pair_h_ = sycl::malloc_host<int>(
                             kPipeSlots * 2, dpct::get_in_order_queue())) !=
            0 ||
        DPCT_CHECK_ERROR(ht_pair_d_ = sycl::malloc_device<int>(
                             kPipeSlots * 4, dpct::get_in_order_queue())) !=
            0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        err = "glm split: the head split's rows did not allocate";
        return false;
    }
    /* DPCT1093: The "helper->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(helper->dev_);
    const bool staged =
        DPCT_CHECK_ERROR(helper->hh_xq_ = (uint8_t *)sycl::malloc_device(
                             kPipeSlots * xq_b, dpct::get_in_order_queue())) ==
        0;
    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    for (int i = 0; i < kPipeSlots; ++i) ht_ev_[i] = new sycl::event();
    if (!staged) return true;   // (the helper up but unstaged: every pick takes the whole-head fallback)
    if (!exl3_) {
        // a native head: the halves are ranges of the same raw block-rows - this part's own [0, c0) a view of its
        // whole head (no copy), the helper's [c0, V) its uploaded half (MAYA_GLM_HEAD_SPLIT_CHECK compares the
        // joined pick with the whole row's at every pick)
        const WSlot& ow = ws_map_.at("output.weight");
        const auto ih = helper->ws_map_.find("output.weight.hi");
        if (ih == helper->ws_map_.end()) {
            std::fprintf(stderr, "glm split: no head split - CUDA%d loaded no head half\n", helper->dev_);
            return true;
        }
        const maya::core::WSlot lo{nullptr, ow.type, ow.q, ow.n_in, helper->head_c0_};
        ws_map_["output.weight.lo"] = lo;
        head_helper_ = helper;
        head_c0_ = helper->head_c0_;
        std::fprintf(stderr, "glm split: the head's rows [0, %d) on CUDA%d, [%d, %d) on CUDA%d at once (a pipelined "
                             "window's pick)\n", head_c0_, dev_, head_c0_, (int) g_.n_vocab, helper->dev_);
        return true;
    }
    // the halves' logits are the whole row's bit for bit only while mv takes each in one piece of the inputs, as it
    // takes the whole matrix (every column's sum then the same): checked on both devices, else no split
    const auto it = exl3_mats_.find("output.weight");
    const auto ih = helper->exl3_mats_.find("output.weight.hi");
    if (it == exl3_mats_.end() || ih == helper->exl3_mats_.end()) return true;
    const x3::Mat lo = x3::view(it->second, 0, helper->head_c0_);
    /* DPCT1093: The "helper->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(helper->dev_);
    const int s_hi = x3::mv_splits(ih->second);
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    const int s_full = x3::mv_splits(it->second), s_lo = x3::mv_splits(lo);
    if (s_hi != 1 || s_full != 1 || s_lo != 1) {
        std::fprintf(stderr, "glm split: no head split (the head's GEMV in %d / %d / %d pieces)\n", s_full, s_lo, s_hi);
        return true;
    }
    const x3::Mat& slot = exl3_mats_["output.weight.lo"] = lo;
    ws_map_["output.weight.lo"] = maya::core::WSlot{nullptr, x3::kTypeEXL3, &slot, lo.k, lo.n};
    head_helper_ = helper;
    head_c0_ = helper->head_c0_;
    std::fprintf(stderr, "glm split: the head's columns [0, %d) on CUDA%d, [%d, %d) on CUDA%d at once (a pipelined "
                         "window's pick)\n", head_c0_, dev_, head_c0_, (int) g_.n_vocab, helper->dev_);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::load_pack_split(const std::string& pack_dir, int64_t max_ctx, const std::vector<int>& bounds,
                                const std::vector<int>& devs, std::string& err) {
    const int n = (int) devs.size();
    if (n < 2 || n > kMaxParts || (int) bounds.size() != n - 1) {
        err = "glm split: " + std::to_string(n) + " devices need " + std::to_string(std::max(0, n - 1)) +
              " boundaries (2.." + std::to_string(kMaxParts) + " devices)";
        return false;
    }
    std::string where;
    // the head split's helper (head_half_): of the parts between the first and the last, the one of the fewest
    // layers, the later on a tie (nearer the last part).  An explicit MAYA_GLM_HEAD_SPLIT asks for it with or without
    // the DFlash drafter - the native packs' own opt-in, whose helper pays its expert pool for the head's half either
    // way; the DEFAULT-ON EXL3 split still needs the drafter (without the pipelined window the copy would only cost
    // the helper its expert slots)
    int helper = -1;
    {
        const char* hs = getenv("MAYA_GLM_HEAD_SPLIT");
        const bool want = hs != nullptr ? std::atoi(hs) != 0 : !dflash_path_.empty();
        if (n >= 3 && want)
            for (int i = 1; i + 1 < n; ++i) {
                const int cnt = bounds[(size_t) i] - bounds[(size_t) i - 1];
                if (helper < 0 || cnt <= bounds[(size_t) helper] - bounds[(size_t) helper - 1]) helper = i;
            }
        // (an explicit ask that cannot be honored says so - the boot log then proves which arm ran)
        if (helper < 0 && hs != nullptr && std::atoi(hs) != 0)
            std::fprintf(stderr, "glm split: no head split - MAYA_GLM_HEAD_SPLIT set, but %d part%s leaves no helper "
                                 "between the first and the last\n", n, n == 1 ? "" : "s");
    }
    // MAYA_GLM_PARALLEL_LOAD=0: sequential. Parts stay unlinked until loaded (load_pack's reset() walks split_next_)
    const char* pl = getenv("MAYA_GLM_PARALLEL_LOAD");
    if (pl == nullptr || std::atoi(pl) != 0) {
        std::vector<std::unique_ptr<Glm5Model>> owned((size_t) n);
        std::vector<Glm5Model*> parts((size_t) n, this);
        for (int i = 1; i < n; ++i) owned[(size_t) i].reset(new Glm5Model()), parts[(size_t) i] = owned[(size_t) i].get();
        SplitLoad sl(n);
        std::vector<std::string> errs((size_t) n);
        std::vector<char> ok((size_t) n, 0);
        std::vector<std::thread> th;
        for (int i = 0; i < n; ++i) {
            const int l0 = i == 0 ? 0 : bounds[(size_t) i - 1], l1 = i + 1 < n ? bounds[(size_t) i] : 0;
            Glm5Model* p = parts[(size_t) i];
            p->n_parts_ = n;
            p->part_ = i;
            p->split_devs_ = devs;
            p->split_load_ = &sl;
            p->defer_lane_ = true;
            p->dflash_path_ = dflash_path_;   // the drafter: the part with the head loads it, every part sizes for it
            p->profile_path_ = profile_path_;   // every part reads the same profile
            p->head_half_ = i == helper;
            th.emplace_back([&, i, l0, l1, p] {
                ok[(size_t) i] = p->load_pack(pack_dir, max_ctx, errs[(size_t) i], devs[(size_t) i], l0, l1);
                sl.pass(i);       // (a part that stopped early, or never reached those turns, lets the others on)
                sl.pass_pin(i);
                sl.pass_warm(i);   // glm-dsa B8.1 (warm): the warm-up's turn too (MAYA_GLM_WARM_SEQ)
            });
        }
        for (auto& t : th) t.join();
        for (int i = 0; i < n; ++i) {
            parts[(size_t) i]->split_load_ = nullptr;
            parts[(size_t) i]->defer_lane_ = false;
        }
        for (int i = 0; i < n; ++i)
            if (!ok[(size_t) i]) {
                err = errs[(size_t) i];
                return false;
            }
        for (int i = n - 1; i >= 1; --i) parts[(size_t) i - 1]->split_next_ = std::move(owned[(size_t) i]);
        if (helper > 0 && parts[(size_t) helper]->head_half_ && !parts[(size_t) n - 1]->head_split_link(parts[(size_t) helper], err)) {
            split_next_.reset();
            return false;
        }
        for (int i = 0; i < n; ++i) {
            if (!parts[(size_t) i]->fast_setup_finish(err)) {
                split_next_.reset();
                return false;
            }
            const int l0 = i == 0 ? 0 : bounds[(size_t) i - 1], l1 = i + 1 < n ? bounds[(size_t) i] : 0;
            where += (i ? ", [" : "[") + std::to_string(l0) + ", " + std::to_string(i + 1 < n ? l1 : g_.n_layers) +
                     ") on CUDA" + std::to_string(devs[(size_t) i]);
        }
        ram_left_check();
    } else {
    Glm5Model* prev = nullptr;
    Glm5Model* m = this;
    for (int i = 0; i < n; ++i) {
        const int l0 = i == 0 ? 0 : bounds[(size_t) i - 1], l1 = i + 1 < n ? bounds[(size_t) i] : 0;
        if (prev != nullptr) {
            prev->split_next_.reset(new Glm5Model());
            m = prev->split_next_.get();
        }
        m->n_parts_ = n;
        m->part_ = i;
        m->split_devs_ = devs;
        m->dflash_path_ = dflash_path_;
        m->profile_path_ = profile_path_;   // every part reads the same profile
        m->head_half_ = i == helper;
        if (!m->load_pack(pack_dir, max_ctx, err, devs[(size_t) i], l0, l1)) {
            if (prev != nullptr) prev->split_next_.reset();
            return false;
        }
        where += (i ? ", [" : "[") + std::to_string(l0) + ", " + std::to_string(i + 1 < n ? l1 : g_.n_layers) +
                 ") on CUDA" + std::to_string(devs[(size_t) i]);
        prev = m;
    }
    if (helper > 0) {
        Glm5Model* h = this;
        for (int i = 0; i < helper; ++i) h = h->split_next_.get();
        if (h->head_half_ && !prev->head_split_link(h, err)) {
            split_next_.reset();
            return false;
        }
    }
    }
    // the chunks are the smallest part's (as Strata's split): the others keep their pinned staging to that, and a
    // later card that holds the first one's chunk down is named (upstream #448: a small card in a split caps every
    // stage's chunk - prompts read slower than on the first card alone)
    int tmin = 0;
    for (Glm5Model* p = this; p != nullptr; p = p->split_next_.get())
        if (p->prefill_chunk() > 0) tmin = tmin == 0 ? p->prefill_chunk() : std::min(tmin, p->prefill_chunk());
    if (tmin > 0) {
        const int alone = prefill_chunk();
        for (Glm5Model* p = split_next_.get(); p != nullptr; p = p->split_next_.get())
            if (alone > tmin && p->prefill_chunk() == tmin) {
                dpct::device_info prop{};
                if (DPCT_CHECK_ERROR(
                        dpct::get_device(p->dev_).get_device_info(prop)) != 0) {
                    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                    prop.get_name()[0] = 0;
                }
                std::fprintf(stderr,
                             "glm prefill: WARNING: prompt chunk %d tokens, "
                             "not %d: CUDA%d (%s) can lend only "
                             "that much of its expert pool - prompts read "
                             "slower than on CUDA%d alone\n",
                             tmin, alone, p->dev_, prop.get_name(), dev_);
            }
        for (Glm5Model* p = this; p != nullptr; p = p->split_next_.get()) p->prefill_cap(tmin, "the split's smallest");
    }
    // MAYA_GLM_HELPER_CHECK: each part's expert helper against its own GPU, once every part's helper is open
    for (Glm5Model* p = this; p != nullptr; p = p->split_next_.get())
        if (!p->fast_helper_check(err)) {
            split_next_.reset();
            return false;
        }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    std::fprintf(stderr, "glm split: layers %s (one 64 KB host hop per boundary per token)\n", where.c_str());
    return true;
}

// "auto" across more than two devices: each later part starts where the layers before it - weighed by their
// experts' bytes (native_experts.txt) plus an even share of the dense weights - reach the devices before it's share
// of the free VRAM, so each device's expert pool holds about the same fraction of its own layers' experts
static std::vector<int> glm_auto_bounds(const std::string &pack_dir,
                                        int n_layers,
                                        const std::vector<int> &devs,
                                        const Glm5Geometry *geo = nullptr) try {
    std::vector<double> cost((size_t) n_layers, 0.2e9);   // ~8.6 GB of dense weights over 45 layers
    if (geo != nullptr) glm_dense_layer_cost(*geo, pack_dir, cost);   // glm-dsa B1.9: glm-dsa from index.txt
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        double n_expert = 0;
        while (std::getline(ne, line)) {
            if (line.rfind("#", 0) == 0) {
                const size_t k = line.find("n_expert ");
                if (k != std::string::npos) n_expert = std::atof(line.c_str() + k + 9);
                continue;
            }
            std::istringstream ss(line);
            long long layer = -1, gu = 0, dt = 0, off = 0, blob = 0;
            if (ss >> layer >> gu >> dt >> off >> blob && layer >= 0 && layer < n_layers)
                cost[(size_t) layer] += (double) blob * n_expert;
        }
        Exl3Table xt;   // an EXL3 pack keeps its experts in exl3.txt
        std::string xe;
        if (exl3_table(pack_dir, xt, xe))
            for (const auto& kv : xt.layers)
                if (kv.first >= 0 && kv.first < n_layers) cost[(size_t) kv.first] += (double) kv.second.blob() * n_expert;
    }
    int cur = 0;
    cur = dpct::get_current_device_id();
    std::vector<double> cap;
    for (int d : devs) {
        size_t fr = 0, tot = 0;
        /* DPCT1093: The "d" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(d);
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        if (DPCT_CHECK_ERROR(
                dpct::get_current_device().get_memory_info(fr, tot)) != 0) 0;
        cap.push_back(std::max(1.0e9, (double) fr - 2.0e9));   // less what a part needs besides its layers' weights
    }
    /* DPCT1093: The "cur" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(cur);
    const int n = (int) devs.size();
    std::vector<double> cum((size_t) n_layers + 1, 0.0);
    for (int l = 0; l < n_layers; ++l) cum[(size_t) l + 1] = cum[(size_t) l] + cost[(size_t) l];
    const double cap_sum = std::accumulate(cap.begin(), cap.end(), 0.0);
    std::vector<int> bounds;
    double cap_before = 0;
    for (int i = 0; i + 1 < n; ++i) {
        cap_before += cap[(size_t) i];
        const double target = cum[(size_t) n_layers] * cap_before / cap_sum;
        const int lo = bounds.empty() ? 1 : bounds.back() + 1, hi = n_layers - (n - 1 - i);
        int best = lo;
        for (int l = lo; l <= hi; ++l)
            if (std::fabs(cum[(size_t) l] - target) < std::fabs(cum[(size_t) best] - target)) best = l;
        bounds.push_back(best);
    }
    return bounds;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// the host's RAM read speed with every CPU reading at once (bytes/s), each thread's slice first touched by that
// thread: what the CPU lanes compute the experts VRAM does not hold from - the split search's price of a miss
static double host_read_bps(bool dsa) {
    const int T = dsa ? glmaff::mask_cpus() : (int) std::max(1u, std::thread::hardware_concurrency());   // glm-dsa B15.5 (numactl, taskset)
    const size_t words = ((size_t) 512 << 20) / sizeof(uint64_t);
    std::unique_ptr<uint64_t[]> buf(new (std::nothrow) uint64_t[words]);
    if (!buf) return 0.0;
    constexpr int kReps = 4;   // the first pass touches the pages, the rest are timed
    std::atomic<int> phase{0}, arrived{0};
    std::atomic<uint64_t> sink{0};
    std::vector<std::thread> th;
    for (int i = 0; i < T; ++i)
        th.emplace_back([&, i] {
            const size_t a = words * (size_t) i / (size_t) T, b = words * (size_t) (i + 1) / (size_t) T;
            for (int ph = 1; ph <= kReps; ++ph) {
                while (phase.load(std::memory_order_acquire) < ph) std::this_thread::yield();
                uint64_t sum = 0;
                if (ph == 1)
#pragma unroll
                    for (size_t j = a; j < b; ++j) buf[j] = j;
                else
#pragma unroll
                    for (size_t j = a; j < b; ++j) sum += buf[j];
                sink.fetch_add(sum, std::memory_order_relaxed);
                arrived.fetch_add(1, std::memory_order_acq_rel);
            }
        });
    double best = 0.0;
    for (int ph = 1; ph <= kReps; ++ph) {
        arrived.store(0);
        const auto t0 = std::chrono::steady_clock::now();
        phase.store(ph, std::memory_order_release);
        while (arrived.load(std::memory_order_acquire) < T) std::this_thread::yield();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (ph > 1 && sec > 0) best = std::max(best, (double) (words * sizeof(uint64_t)) / sec);
    }
    for (auto& t : th) t.join();
    return sink.load() == 1 ? best + 1.0 : best;   // (the sum keeps the reads)
}

// ---------------------------------------------------------------- --layer-split auto: Strata's split search
// Every placement of the layers on the GPUs is priced by the decode time it predicts, and the cheapest one that can
// start is taken - Strata's `--layer-split auto` (src/program/generate.cpp), with this engine's own measured terms
// where Strata's are fits to its model:
//   - a part's room for experts: its free VRAM less its layers' dense weights and state at the context (index.txt and
//     the GGUF directory, as load_pack sizes them), the head and the draft block on the last part, its scratch, and
//     the reserve fast_setup keeps (pool_budget: --vram-reserve-mib, or --expert-cache N on the first GPU); the pool
//     gives every layer the same number of slots;
//   - the experts those slots hold: each layer's most routed, their share of its routes read off the usage file's
//     counts (MAYA_GLM_USAGE, opt-in; the pack's expert_counts.txt without it; Strata's coverage curve 1 - (1 - f)^3,
//     an EXL3 pack's ^1.4, MAYA_SPLIT_COVER_B, without either - that is what Strata has to assume, its profile
//     carries only a ranking);
//   - a layer's time on its card: the bytes it reads (its dense weights and its VRAM experts' share of the routed
//     ones) over the card's memory bandwidth - Strata scales a fitted per-layer time by SMs x clock; and each miss:
//     the expert's bytes over the parts' share of the host's RAM read speed, measured here - the CPU lane computes
//     the experts VRAM does not hold (Strata prices a fitted miss over the PCIe link);
//   - a token: the parts' times added (Strata), the slowest part breaking a tie - except the pipelined decode of a
//     two-part split with the draft block, where the GPUs work on consecutive tokens: there a token costs the slower
//     part (the draft on the last one), and the sum breaks the tie;
//   - the startability gate (upstream #1094): every part keeps its pool's floor and can lend a 512-token prompt chunk.
// Two to four GPUs try every placement (memoised per part and range, as Strata's four-way search); more keep the
// proportional split (glm_auto_bounds) - except a DFlash drafter's pipelined window, whose slowest part paces every
// draft: there a DP over the layers for each cap on the slowest part.  MAYA_GLM_SPLIT_LOG=1 prints every
// placement's prediction.
// only: price only these bounds (devs.size() - 1 of them; one device allowed) and return them; startable: whether
// the placement returned leaves every part its pool's floor and a 512-token prompt chunk (glm-dsa KV auto, decision 36)
static std::vector<int> glm_search_bounds(const std::string& pack_dir, int64_t max_ctx, const std::vector<int>& devs,
                                          const std::vector<int>* only = nullptr, bool* startable = nullptr) {
    if (startable != nullptr) *startable = false;
    std::string err;
    std::vector<std::string> names;
    if (!pack_shard_names(pack_dir, names, err)) return {};
    std::vector<std::unique_ptr<maya::GgufFile>> gfs;
    Glm5Geometry g;
    try {
        for (const auto& nm : names) gfs.emplace_back(new maya::GgufFile(pack_dir + "/../" + nm));
        if (!Glm5Geometry::from_gguf(*gfs[0], g, err)) return {};
    } catch (const std::exception& e) {
        std::fprintf(stderr, "glm split auto: %s - the split by free VRAM instead\n", e.what());
        return {};
    }
    const int L = g.n_layers, n = (int) devs.size();
    if ((only == nullptr && n < 2) || n < 1 || L < n) return {};
    const bool fast = getenv("MAYA_GLM_SLOW") == nullptr;
    const auto find = [&](const std::string& nm) -> const maya::TensorInfo* {
        for (const auto& gf : gfs)
            if (const maya::TensorInfo* t = gf->find(nm)) return t;
        return nullptr;
    };
    const auto tensor_bytes = [](const maya::TensorInfo* t) {
        return (double) ggml_row_size((ggml_type) t->type, t->shape[0]) * (double) (t->elements() / t->shape[0]);
    };
    Exl3Table xtab;   // an EXL3 pack: its matrices (index kind x) and experts
    {
        std::string xe;
        exl3_table(pack_dir, xtab, xe);
    }
    // the dense weights: per layer, the rows every part loads, the head's (the last part) and token_embd (the first,
    // off the fast path)
    std::vector<double> dense((size_t) L + 1, 0.0);
    double common = 0, head = 0, embd = 0;
    {
        std::ifstream ix(pack_dir + "/index.txt");
        std::string line;
        while (std::getline(ix, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string nm, served, kind;
            ss >> nm >> served >> kind;
            const maya::TensorInfo* t = find(nm);
            const auto xm = xtab.mats.find(nm);
            if (t == nullptr && (kind != "x" || xm == xtab.mats.end())) continue;
            const double b = kind == "x" ? (double) xm->second.vram()
                                         : (double) pack_row_vram(nm, kind, t, fast, nullptr, g.arch == maya::core::GlmArch::GlmDsa);
            if (nm.rfind("blk.", 0) == 0) {
                const int il = std::atoi(nm.c_str() + 4);
                if (il >= 0 && il < L) dense[(size_t) il] += b;
            } else if (nm == "output.weight" || nm == "output_norm.weight") {
                head += b;
            } else if (nm == "token_embd.weight") {
                embd += b;
            } else {
                common += b;
            }
        }
    }
    // the state at the context, as load_pack lays it out
    const double max_pools = (double) (max_ctx / g.idx_kpool);
    // (KV streaming: VRAM slots for kv_cells positions; the prompt path borrows a staging copy of one layer's cache)
    const int64_t kv_cells = fast ? Glm5Model::kv_resident_cells(g.idx_kpool, max_ctx) : 0;
    const double lat_rows = (double) (kv_cells > 0 ? kv_cells : max_ctx);
    const double lat = fast ? (double) g.kv_lora * lat_rows / 2 : (double) g.kv_lora * lat_rows;
    const size_t kv_stage = kv_cells <= 0 ? 0
                            : g.arch == GlmArch::GlmDsa ? (size_t) (2 * g.kv_lora + 2 * g.qk_rope) * (size_t) max_ctx   // L1-6
                                                        : (size_t) g.kv_lora * 2 * (size_t) max_ctx;
    const double dsa_state = 4.0 * (lat + 2.0 * g.idx_key * (double) max_ctx + (double) g.idx_key * max_pools);
    const double kda_state = 4.0 * ((double) g.d_inner() * g.kda_head_dim + 3.0 * g.d_inner() * (g.d_conv - 1));
    // a layer's state bytes.  glm-dsa B4.1 / B6.1: from the layout descriptor load_pack carves with (latent + k_pe on
    // every layer, the index keys on the full-indexer layers only, the NextN block at index n_layers; no pools, no
    // ring); Flash keeps Maya's terms above
    std::vector<double> dsa_bytes;
    if (g.arch == GlmArch::GlmDsa) {
        const bool q8 = fast && g.kv_lora % 32 == 0 && getenv("MAYA_GLM_KV_INT8") != nullptr &&
                        std::atoi(getenv("MAYA_GLM_KV_INT8")) != 0;
        GlmStateLayout Ls;
        std::string why;
        if (glm_state_carve(g, 0, g.n_layers, g.nextn > 0 ? g.n_layers : -1, max_ctx,
                            q8 ? GlmStateMode::Int8 : fast ? GlmStateMode::Fp16 : GlmStateMode::SlowF32, 0, Ls, why,
                            (int64_t) lat_rows)) {
            dsa_bytes.assign((size_t) g.n_layers + 1, 0.0);
            for (int il = 0; il <= g.n_layers; ++il)
                if (Ls.holds(il))
                    dsa_bytes[(size_t) il] = 4.0 * (lat_rows * (double) (Ls.lat_pp + Ls.kpe_pp) +
                                                    (double) max_ctx * (Ls.has_index_cache(il) ? Ls.ik_pp : 0));
        } else {
            std::fprintf(stderr, "glm split: %s (Flash's state terms used)\n", why.c_str());
        }
    }
    const auto state_of = [&](int l) {
        if (!dsa_bytes.empty() && l >= 0 && l < (int) dsa_bytes.size()) return dsa_bytes[(size_t) l];
        return g.is_recr(l) ? kda_state : dsa_state;
    };
    // a DFlash drafter (MAYA_GLM_DFLASH): its file and ring on the last part; every part keeps the verify window's
    // buffers - per KDA layer its state backup and the window's inputs, and ~32 MB of rows and logits
    double dflash = 0, win_kda = 0, win_fixed = 0;
    if (const char* df = getenv("MAYA_GLM_DFLASH"); df != nullptr && df[0] != '\0') {
        std::error_code ec;
        const auto fsz = std::filesystem::file_size(df, ec);
        dflash = (ec ? 0.0 : (double) fsz) + (double) (96u << 20);
        win_kda = kda_state + 4.0 * Glm5Model::kWinMax * (3.0 * g.d_inner() + 2.0 * g.kda_head_dim + g.n_head);
        win_fixed = (double) (32u << 20);
    }
    // the experts: a layer's blob and its VRAM slot's stride (native_experts.txt)
    std::vector<double> blob((size_t) L + 1, 0.0), stride((size_t) L + 1, 0.0);
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        while (std::getline(ne, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            long long il = -1, gu = 0, dt = 0, off = 0, b = 0;
            if (!(ss >> il >> gu >> dt >> off >> b) || il < 0 || il >= L) continue;
            blob[(size_t) il] = (double) b;
            stride[(size_t) il] = (double) glmfast::expert_stride((size_t) b, (int) gu, (int) dt);
        }
        for (const auto& kv : xtab.layers)
            if (kv.first >= 0 && kv.first < L) {
                blob[(size_t) kv.first] = (double) kv.second.blob();
                stride[(size_t) kv.first] = (double) glmfast::expert_stride(
                    (size_t) kv.second.blob(), maya::kernels::exl3::kTypeEXL3, maya::kernels::exl3::kTypeEXL3);
            }
    }
    // the NextN draft block: the last part of a two-part split carries it (load_pack), from the model's GGUF or
    // MAYA_GLM_MTP_GGUF's; the pipelined decode drafts with it once a token
    bool mtp = false;
    double mtp_dense = 0;
    std::unique_ptr<maya::GgufFile> extra;
    if (fast && glm_split_prices_mtp(g, n) && !maya::platform::env_switch("MAYA_GLM_NO_MTP")) {   // glm-dsa B6.2: n >= 2
        const std::string P = "blk." + std::to_string(L) + ".";
        const char* mg = getenv("MAYA_GLM_MTP_GGUF");
        if (find(P + "nextn.eh_proj.weight") == nullptr && mg != nullptr && mg[0] != '\0') try {
                extra.reset(new maya::GgufFile(mg));
            } catch (const std::exception&) {
                extra.reset();
            }
        const auto findm = [&](const std::string& nm) -> const maya::TensorInfo* {
            if (const maya::TensorInfo* t = find(nm)) return t;
            return extra ? extra->find(nm) : nullptr;
        };
        uint64_t b = 0;
        std::string e2;
        const maya::TensorInfo* tg = findm(P + "ffn_gate_exps.weight");
        const maya::TensorInfo* tu = findm(P + "ffn_up_exps.weight");
        const maya::TensorInfo* td = findm(P + "ffn_down_exps.weight");
        if ((g.nextn > 0 || extra) && findm(P + "nextn.eh_proj.weight") != nullptr && tg && tu && td &&
            mtp_dense_vram(findm, L, b, e2, g.arch)) {
            blob[(size_t) L] = (tensor_bytes(tg) + tensor_bytes(tu) + tensor_bytes(td)) / g.n_expert;
            stride[(size_t) L] = (double) glmfast::expert_stride((size_t) blob[(size_t) L], (int) tg->type, (int) td->type);
            mtp_dense = (double) b;
            mtp = true;
        } else if (g.nextn > 0 && xtab.mats.count(P + "nextn.eh_proj.weight") && xtab.layers.count(L)) {
            // an EXL3 pack: the block's matrices and experts from exl3.txt, its floats from the GGUF (as load_mtp)
            double d = 0;
            for (const char* nm : kMtpRaw)
                if (const auto it = xtab.mats.find(P + nm); it != xtab.mats.end()) d += (double) it->second.vram();
            for (const char* nm : kMtpB16) {
                if (const auto it = xtab.mats.find(P + nm); it != xtab.mats.end()) d += (double) it->second.vram();
                else if (const maya::TensorInfo* t = find(P + nm)) d += (double) t->elements() * 2;
            }
            for (const char* nm : kMtpF32)
                if (const maya::TensorInfo* t = find(P + nm)) d += (double) t->elements() * 4;
            blob[(size_t) L] = (double) xtab.layers.at(L).blob();
            stride[(size_t) L] = (double) glmfast::expert_stride((size_t) xtab.layers.at(L).blob(),
                                                                 maya::kernels::exl3::kTypeEXL3,
                                                                 maya::kernels::exl3::kTypeEXL3);
            mtp_dense = d;
            mtp = true;
        }
    }
    const bool pipelined = n == 2 && mtp && !maya::platform::env_switch("MAYA_GLM_NO_SPEC");
    // a DFlash drafter's pipelined window (dflash_pipelined): the anchor crosses every part, and each draft kept behind
    // it costs about the slowest part, so a round of a kept drafts costs sum + a * slowest for a + 1 tokens (a ~1.5 at
    // the pipelined window's default cut); the batched one crosses the parts in turn (the parts added)
    const bool df_pipe = dflash > 0 && dflash_pipelined(n, !g.mhc());
    constexpr double kDfKept = 1.5;
    // ... and there each layer also costs a fixed time a token beyond its reads (launches, the CPU lane's answer, the
    // hops): Maya-L over 9 GPUs measured ~0.78 ms a layer on a 5060 Ti and ~0.59 on the 3090 (2.1x its bandwidth),
    // ~0.4 ms of it fixed - priced by reads alone the 3090 took 10 layers and paced every draft (5.9 ms a kept draft;
    // 8 layers: 4.9 ms, 57.1 / 58.9 -> 61.6 / 63.1 tok/s).  MAYA_GLM_SPLIT_LAYER_MS overrides it
    bool all_v100 = !devs.empty() && (g.arch != GlmArch::GlmDsa || getenv("MAYA_GLM_SPLIT_CARDS") == nullptr);
    for (int d : devs) all_v100 = all_v100 && maya::kernels::glm_v100::is_sm70_device(d);
    const double layer_fixed = !df_pipe ? 0.0
                               : getenv("MAYA_GLM_SPLIT_LAYER_MS") ? std::atof(getenv("MAYA_GLM_SPLIT_LAYER_MS"))
                               : all_v100                          ? 0.0
                                                                   : 0.4;
    // each layer's routes per expert: the usage file (opt-in), else the pack's routing profile
    std::vector<std::vector<double>> cnt((size_t) L + 1);
    {
        const std::string up = glmfast::usage_file();
        std::ifstream uf(up);
        std::string line;
        while (!up.empty() && std::getline(uf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int il = -1;
            ss >> il;
            if (il < 0 || il > L) continue;
            std::string kv;
            cnt[(size_t) il].assign((size_t) g.n_expert, 0.0);
            while (ss >> kv) {
                const size_t c = kv.find(':');
                const int e = c == std::string::npos ? -1 : std::atoi(kv.c_str());
                if (e >= 0 && e < g.n_expert) cnt[(size_t) il][(size_t) e] = std::atof(kv.c_str() + c + 1);
            }
        }
        std::ifstream cf(pack_dir + "/expert_counts.txt");
        while (std::getline(cf, line)) {
            std::istringstream ss(line);
            int il = -1;
            ss >> il;
            if (il < 0 || il > L || !cnt[(size_t) il].empty()) continue;
            double c = 0;
            while (ss >> c) cnt[(size_t) il].push_back(c);
        }
    }
    // cover[l][s]: the share of layer l's routes its s most routed experts take
    std::vector<std::vector<double>> cover((size_t) L + 1);
    for (int l = 0; l <= L; ++l) {
        std::vector<double> c = cnt[(size_t) l];
        const double tot = std::accumulate(c.begin(), c.end(), 0.0);
        if (tot <= 0) continue;
        std::sort(c.rbegin(), c.rend());
        cover[(size_t) l].assign(c.size() + 1, 0.0);
        for (size_t i = 0; i < c.size(); ++i) cover[(size_t) l][i + 1] = cover[(size_t) l][i] + c[i] / tot;
    }
    // (an EXL3 pack: 1.4 - its experts are bigger, a card holds fewer of a layer's, and there the routes are flatter
    // than the curve at 3: EXL3-4.05bpw over 9 GPUs held 80% of a 5060 Ti layer's experts and hit VRAM on 89-96% of
    // its routes, the curve's 1.4, not 99%.  At 3 the DFlash split kept the 3090 to 7 layers with 8 GB of it idle,
    // the misses on the CPU lane: 63.8 / 32.6 / 64.4 tok/s; at 1.4 9 layers, 79.8 / 40.4 / 81.9)
    const double cover_b = getenv("MAYA_SPLIT_COVER_B") ? std::atof(getenv("MAYA_SPLIT_COVER_B"))
                           : !xtab.layers.empty()         ? 1.4
                                                          : 3.0;
    const auto held_share = [&](int l, int64_t s) -> double {
        s = std::clamp<int64_t>(s, 0, g.n_expert);
        const auto& cv = cover[(size_t) l];
        if (!cv.empty()) return cv[(size_t) std::min<int64_t>(s, (int64_t) cv.size() - 1)];
        return 1.0 - dpct::pow(1.0 - (double)s / g.n_expert, cover_b);
    };
    // the cards: free VRAM, memory bandwidth (the bus: 2 x memory clock x width); the host's RAM read speed
    struct Card {
        int dev;
        double free, total, bw;
        std::string name;
    };
    std::vector<Card> cards;
    // glm-dsa: MAYA_GLM_SPLIT_CARDS="<free GiB>:<GB/s>[:<name>],..." (one per device) stands in for the cards - the
    // split plan checked without GPUs (tests/glm_dsa/glm_dsa_loader_test.cpp, glm_split_search); Flash never reads it
    if (const char* sim = g.arch == GlmArch::GlmDsa ? getenv("MAYA_GLM_SPLIT_CARDS") : nullptr;
        sim != nullptr && sim[0] != '\0') {
        std::istringstream ss(sim);
        std::string item;
        while (std::getline(ss, item, ',') && cards.size() < devs.size()) {
            Card c{devs[cards.size()], 0, 0, 0, "simulated"};
            const size_t a = item.find(':'), b = a == std::string::npos ? a : item.find(':', a + 1);
            c.free = c.total = std::atof(item.c_str()) * 1073741824.0;
            c.bw = a == std::string::npos ? 0.0 : std::atof(item.c_str() + a + 1) * 1e9;
            if (b != std::string::npos) c.name = item.substr(b + 1);
            cards.push_back(c);
        }
        if (cards.size() != devs.size()) {
            std::fprintf(stderr, "glm split auto: MAYA_GLM_SPLIT_CARDS names %zu cards for %zu devices - ignored\n",
                         cards.size(), devs.size());
            return {};
        }
    } else {
    int cur = 0;
    cur = dpct::get_current_device_id();
    for (int d : devs) {
        Card c{d, 0, 0, 0, ""};
        size_t fr = 0, tot = 0;
        /* DPCT1093: The "d" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(d);
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        if (DPCT_CHECK_ERROR(
                dpct::get_current_device().get_memory_info(fr, tot)) != 0) 0;
        int khz = 0, bits = 0;
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        dpct::device_info prop{};
        if (DPCT_CHECK_ERROR(dpct::get_device(d).get_device_info(prop)) == 0)
            c.name = prop.get_name();
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        c.free = (double)fr;
        c.total = (double) tot;
        c.bw = 2.0 * (double) khz * 1e3 * (double) bits / 8.0;
        cards.push_back(c);
    }
    /* DPCT1093: The "cur" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(cur);
    }   // (the simulated cards)
    for (auto& c : cards)
        if (c.bw <= 0) c.bw = 1e11;   // (no reading: every card the same, and the misses decide)
    const double host_bps = host_read_bps(g.arch == GlmArch::GlmDsa);
    // each part's lane, all at once - except under a DFlash pipelined window (3+ GPUs): there ONE pool serves every
    // part's misses as they come (fast_setup), at about half the host's all-core read speed (Maya-L over 9 GPUs: 0.14-
    // 0.27 ms an 8.7 MB expert, 32-62 GB/s of 77; the host's / 9 priced a miss at ~1 ms and kept the 5060 Tis to the
    // layers their pools held whole, the 3090 to 9-10)
    const double miss_bps =
        df_pipe ? std::max(1e9, (host_bps > 0 ? host_bps : 2e10) / 2.0)
                : glm_split_miss_bps(g, host_bps, n, glm_cpu_pool_count(glm_split_pool_ids(g, devs)), pipelined);   // glm-dsa B6.2: the lane pools
    double max_stride = 0;
    for (double st : stride) max_stride = std::max(max_stride, st);
    const double fixed = (double) gf::win_scratch_slots() * max_stride + (double) (256u << 20);   // the scratch slots and the activations
    constexpr int kSparesHere = gf::kSpares;   // slots that hold no resident expert (glm-dsa B1.9)
    const int64_t keep = g.n_exp_used + kSparesHere + 2;
    const auto moe_layer = [&](int l) { return l >= g.dense_lead && blob[(size_t) l] > 0; };
    struct Eval {
        double ms = 0, routes = 0, hits = 0;
        int64_t per = 0;
        bool ok = false;
    };
    // part i running layers [lb, le), memoised (a part's fill and time depend on its own range and card only)
    std::map<std::tuple<int, int, int>, Eval> memo;
    const auto stage = [&](int i, int lb, int le) -> Eval {
        const auto key = std::make_tuple(i, lb, le);
        if (const auto it = memo.find(key); it != memo.end()) return it->second;
        const bool last = i == n - 1;
        const Card& c = cards[(size_t) i];
        double used = common + fixed + 4.0 * 2 * g.hc * g.n_embd + (i == 0 ? embd : 0.0) + win_fixed;
        double bsum = 0, ssum = 0, smax = 0;
        bool kda = false, dsa = false, dense_ffn = false, moe = false;
#pragma unroll
        for (int l = lb; l < le; ++l) {
            used += dense[(size_t) l] + state_of(l) + (g.is_recr(l) ? win_kda : 0.0);
            (g.is_recr(l) ? kda : dsa) = true;
            if (moe_layer(l)) {
                bsum += blob[(size_t) l];
                ssum += stride[(size_t) l];
                smax = std::max(smax, stride[(size_t) l]);
                moe = true;
            } else {
                dense_ffn = true;
            }
        }
        if (last) {
            used += head + dflash;
            if (mtp) {
                used += mtp_dense + state_of(L);
                bsum += blob[(size_t) L];
                ssum += stride[(size_t) L];
                smax = std::max(smax, stride[(size_t) L]);
                dsa = true;
            }
        }
        const double room =
            c.free > used ? (double) Glm5Model::pool_budget((size_t) (c.free - used), (size_t) c.total, i,
                                                            (size_t) ((double) keep * ssum), (size_t) smax).avail
                          : 0.0;
        Eval ev;
        ev.per = bsum > 0 ? std::min<int64_t>(g.n_expert, (int64_t) (room / bsum)) : 0;
        while (ev.per > 0 && (double) ev.per * ssum > room) --ev.per;
        // startable: the pool's floor, and a 512-token prompt chunk lent at --prefill auto's cap
        ev.ok = ssum == 0 || ev.per >= keep;
        if (ev.ok && ssum > 0) {
            const double need = (double) glm_prefill_lend_bytes(g, 512, kda, dsa, dense_ffn, moe, last && mtp, max_ctx,
                                                                (size_t) smax, dsa ? kv_stage : 0);
            const int64_t k = (int64_t) std::ceil(need / ssum);
            ev.ok = k + keep <= ev.per && k * 100 <= 90 * ev.per;
        }
        // a token on this part: each layer's reads over the card's bandwidth, its misses over the lane's share
        const int64_t held = std::max<int64_t>(0, ev.per - kSparesHere);
        const auto layer_ms = [&](int l, double dense_b) {
            double gpu = dense_b, cpu = 0;
            if (l == L || moe_layer(l)) {
                const double h = g.n_exp_used * held_share(l, held);
                gpu += h * blob[(size_t) l];
                cpu = (g.n_exp_used - h) * blob[(size_t) l];
                ev.hits += h;
                ev.routes += g.n_exp_used;
            }
            return 1e3 * (gpu / c.bw + cpu / miss_bps) + layer_fixed;
        };
#pragma unroll
        for (int l = lb; l < le; ++l) ev.ms += layer_ms(l, dense[(size_t)l]);
        if (last) {
            ev.ms += 1e3 * head / c.bw;
            if (pipelined || (mtp && n >= 3 && !maya::platform::env_switch("MAYA_GLM_NO_SPEC")))   // glm-dsa B6.2: 3+ parts
                ev.ms += layer_ms(L, mtp_dense);   // the draft, once a token
        }
        memo[key] = ev;
        return ev;
    };
    // a placement: {objective, tie-break, startable}; parts' times in `ms`
    const auto price = [&](const std::vector<int>& b, std::vector<Eval>& ev, double& obj, double& tie) -> bool {
        ev.clear();
        double sum = 0, slow = 0;
        bool ok = true;
        double spill = 0.0;
        for (int i = 0; i < n; ++i) {
            const int lb = i == 0 ? 0 : b[(size_t) i - 1], le = i + 1 < n ? b[(size_t) i] : L;
            ev.push_back(stage(i, lb, le));
            sum += ev.back().ms;
            slow = std::max(slow, ev.back().ms);
            ok = ok && ev.back().ok;
            if (ev.back().routes > 0 && ev.back().per < g.n_expert)
                spill += (double) (le - lb) * (double) (g.n_expert - ev.back().per);
        }
        obj = pipelined ? slow : df_pipe ? (sum + kDfKept * slow) / (1.0 + kDfKept) : sum;
        if (all_v100 && df_pipe) obj += 0.05 * spill;
        tie = pipelined ? sum : slow;
        return ok;
    };
    static const bool split_log = getenv("MAYA_GLM_SPLIT_LOG") != nullptr;
    std::vector<int> best, best_any, b((size_t) n - 1);
    double best_obj = 1e30, best_tie = 1e30, any_obj = 1e30, any_tie = 1e30;
    const double eps = 1e-6;
    std::vector<Eval> ev;
    if (only != nullptr) {
        if ((int) only->size() != n - 1) return {};
        double o = 0, t = 0;
        const bool ok = price(*only, ev, o, t);
        if (startable != nullptr) *startable = ok;
        return *only;
    }
    const auto consider = [&]() {
        if (!glm_split_bounds_full(g, b)) return;   // glm-dsa B6.1: glm-dsa parts start on full-indexer layers
        double obj = 0, tie = 0;
        const bool ok = price(b, ev, obj, tie);
        if (split_log) {
            std::string s;
            for (int k : b) s += (s.empty() ? "" : ",") + std::to_string(k);
            std::fprintf(stderr, "glm split auto: %s -> %.2f ms%s\n", s.c_str(), obj, ok ? "" : " (cannot start)");
        }
        const auto better = [&](double o, double t, double bo, double bt) {
            return o < bo - eps || (o <= bo + eps && t < bt - eps);
        };
        if (better(obj, tie, any_obj, any_tie)) { best_any = b; any_obj = obj; any_tie = tie; }
        if (ok && better(obj, tie, best_obj, best_tie)) { best = b; best_obj = obj; best_tie = tie; }
    };
    if (n == 2) {
        for (int k = 1; k < L; ++k) { b = {k}; consider(); }
    } else if (n == 3) {
        for (int k1 = 1; k1 + 1 < L; ++k1)
            for (int k2 = k1 + 1; k2 < L; ++k2) { b = {k1, k2}; consider(); }
    } else if (n == 4) {
        for (int k1 = 1; k1 + 2 < L; ++k1)
            for (int k2 = k1 + 1; k2 + 1 < L; ++k2)
                for (int k3 = k2 + 1; k3 < L; ++k3) { b = {k1, k2, k3}; consider(); }
    } else if (df_pipe) {
        // more parts, a DFlash pipelined window: too many placements to try, so for each cap on the slowest part a DP
        // over the layers finds the least sum whose parts all fit under it (part i on [lb, le), every part a layer
        // at least); the caps are the part times seen (up to 400 of them, spread over their range)
        std::vector<double> caps;
        for (int i = 0; i < n; ++i)
            for (int lb = i == 0 ? 0 : i; lb + (n - i) <= L && (i > 0 || lb == 0); ++lb)
                for (int le = lb + 1; le + (n - 1 - i) <= L; ++le) {
                    if (i == n - 1 && le != L) continue;
                    const Eval e = stage(i, lb, le);
                    if (e.ok) caps.push_back(e.ms);
                }
        std::sort(caps.begin(), caps.end());
        caps.erase(std::unique(caps.begin(), caps.end()), caps.end());
        const size_t nq = std::min<size_t>(caps.size(), 400);
        const double inf = 1e30;
        const size_t W = (size_t) L + 1;
        std::vector<double> f((size_t) (n + 1) * W);
        std::vector<int> from((size_t) (n + 1) * W, 0);
        for (size_t q = 0; q < nq; ++q) {
            const double cap = caps[nq < 2 ? 0 : q * (caps.size() - 1) / (nq - 1)];
            std::fill(f.begin(), f.end(), inf);
            f[0] = 0;   // f[i W + l]: the first i parts over layers [0, l)
            for (int i = 0; i < n; ++i)
                for (int lb = i; lb + (n - i) <= L; ++lb) {
                    const double base = f[(size_t) i * W + lb];
                    if (base >= inf) continue;
                    for (int le = lb + 1; le + (n - 1 - i) <= L; ++le) {
                        if (i == n - 1 && le != L) continue;
                        const Eval e = stage(i, lb, le);
                        if (!e.ok || e.ms > cap) continue;
                        double& t = f[(size_t) (i + 1) * W + le];
                        if (base + e.ms < t) {
                            t = base + e.ms;
                            from[(size_t) (i + 1) * W + le] = lb;
                        }
                    }
                }
            if (f[(size_t) n * W + L] >= inf) continue;
            for (int i = n, l = L; i > 1; --i) {
                l = from[(size_t) i * W + l];
                b[(size_t) i - 2] = l;
            }
            consider();
        }
    } else {
        return {};
    }
    for (const auto& c : cards)
        std::fprintf(stderr, "glm split auto: CUDA%d (%s) memory %.0f GB/s, %.2f GB free\n", c.dev, c.name.c_str(),
                     c.bw / 1e9, c.free / 1073741824.0);
    std::fprintf(stderr, "glm split auto: the host reads RAM at %.0f GB/s (a part's CPU lane: %.0f); the routes from %s; "
                         "%s\n", host_bps / 1e9, miss_bps / 1e9,
                 cover[(size_t) g.dense_lead].empty() ? "the default coverage curve (no usage counts)" : "the usage counts",
                 pipelined ? "the pipelined decode: a token costs the slower part"
                 : df_pipe ? "the DFlash pipelined window: a round of a kept drafts costs the parts added + a x the slowest"
                           : "a token costs the parts added");
    if (startable != nullptr) *startable = !best.empty();
    if (best.empty()) {
        if (best_any.empty()) return {};
        std::fprintf(stderr, "glm split auto: WARNING no placement leaves every part its pool's floor and a 512-token "
                             "prompt chunk - the fastest one anyway (a smaller --max-context leaves more room)\n");
        best = best_any;
    }
    double obj = 0, tie = 0;
    price(best, ev, obj, tie);
    std::string where, parts;
    double hits = 0, routes = 0;
    for (int i = 0; i < n; ++i) {
        const int lb = i == 0 ? 0 : best[(size_t) i - 1], le = i + 1 < n ? best[(size_t) i] : L;
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s[%d, %d) on CUDA%d", i ? ", " : "", lb, le, cards[(size_t) i].dev);
        where += buf;
        std::snprintf(buf, sizeof buf, "%sCUDA%d %.1f ms, %lld slots a layer", i ? " | " : "", cards[(size_t) i].dev,
                      ev[(size_t) i].ms, (long long) ev[(size_t) i].per);
        parts += buf;
        hits += ev[(size_t) i].hits;
        routes += ev[(size_t) i].routes;
    }
    std::fprintf(stderr, "glm split auto: layers %s - a token %.1f ms predicted (%s), %.0f%% of the routed experts in "
                         "VRAM\n", where.c_str(), obj, parts.c_str(), routes > 0 ? 100.0 * hits / routes : 0.0);
    if (g.arch == GlmArch::GlmDsa && mtp && n >= 3 && !maya::platform::env_switch("MAYA_GLM_NO_SPEC")) { std::vector<glmspec::PartCost> pc; const std::vector<int> pools = glm_split_pool_ids(g, devs); for (int i = 0; i < n; ++i) pc.push_back({cards[(size_t) i].dev, ev[(size_t) i].ms, ev[(size_t) i].ms * glmspec::lane_share(ev[(size_t) i].hits, ev[(size_t) i].routes, cards[(size_t) i].bw, miss_bps), pools[(size_t) i]}); glmspec::spec_record_prices(pc); }   // glm-dsa B11.2
    return best;
}

// decision 36: glm-dsa, `--kv-streaming on` without a window of the user's, one conversation, a context above the
// window (--parallel's sequences, the reference path and the expert helper stream as before)
static bool glm_dsa_kv_auto(const Glm5Geometry& g, int64_t max_ctx) {
    s_kv_auto_resident = 0;
    if (g.arch != GlmArch::GlmDsa || !maya::platform::env_switch("MAYA_GLM_KV_AUTO")) return false;
    if (getenv("MAYA_GLM_SLOW") != nullptr || getenv("MAYA_GLM_EXPERT_HELPER") != nullptr) return false;
    if (const char* sq = getenv("MAYA_GLM_SEQS"); sq != nullptr && std::atoi(sq) > 1) return false;
    return Glm5Model::kv_resident_cells(g.idx_kpool, max_ctx) > 0;
}

static void glm_dsa_kv_say(bool fits, int64_t max_ctx) {
    std::fprintf(stderr, "glm-dsa KV: the whole cache at %lld positions %s - %s\n", (long long) max_ctx,
                 fits ? "fits in the measured VRAM beside every part's expert pool floor and a prompt chunk"
                      : "does not fit in the measured VRAM beside the expert pools",
                 fits ? "kept resident (no streaming)" : "streamed (--kv-streaming on)");
}

// decision 36 for given devices and bounds (one device: no bounds): resident when that placement can start with it
static void glm_dsa_kv_fixed(const std::string& pack_dir, int64_t max_ctx, const std::vector<int>& devs,
                             const std::vector<int>& bounds) {
    s_kv_auto_resident = 1;
    bool fits = false;
    glm_search_bounds(pack_dir, max_ctx, devs, &bounds, &fits);
    s_kv_auto_resident = fits ? 1 : 0;
    glm_dsa_kv_say(fits, max_ctx);
}

std::vector<int> glm_split_search(const std::string& pack_dir, int64_t max_ctx, const std::vector<int>& devs) {
    return glm_search_bounds(pack_dir, max_ctx, devs);
}

// MAYA_GLM_DFLASH=<a DFlash2 GGUF drafted for this model> (the driver's --dflash): the decode drafts blocks with it
// (decode_dflash).  It sits on the device of the part with the head and replaces the NextN block's drafting, so the
// NextN block is not loaded (MAYA_GLM_NO_MTP) and the split search prices the drafter instead.
bool Glm5Model::load_pack_env(const std::string& pack_dir, int64_t max_ctx, std::string& err,
                              const std::string& layer_split) {
    if (const char* df = getenv("MAYA_GLM_DFLASH"); df != nullptr && df[0] != '\0') {
        dflash_path_ = df;
        if (!maya::platform::env_switch("MAYA_GLM_NO_MTP")) {   // (unset, or 0 / off: it is set to 1)
#if defined(_WIN32)
            _putenv_s("MAYA_GLM_NO_MTP", "1");
#else
            setenv("MAYA_GLM_NO_MTP", "1", 1);
#endif
        }
        std::fprintf(stderr, "glm dflash: MTP off - the NextN draft block is not loaded, DFlash drafts instead\n");
    }
    if (!load_pack_place(pack_dir, max_ctx, err, layer_split)) return false;
    return dflash_bind(err);
}

bool Glm5Model::load_pack_place(const std::string& pack_dir, int64_t max_ctx, std::string& err,
                                const std::string& layer_split) {
    // the layer split is the DEFAULT on multi-GPU hosts (measured at steady state, 640-token GEN on
    // real text: 182 vs 840 MB/tok device bytes, decode 195 vs 506 ms/tok, hit 87-90 vs 64.4% - the
    // pools are per-part, so 2x capacity halves the demand reads).  MAYA_GLM_SPLIT=0 forces one
    // device; =<layer>[,<layer>..] pins the boundaries; MAYA_GLM_DEV1 picks the second device of a
    // two-part split (default 1), MAYA_GLM_DEVS the devices of any split.
    if (!glm_pack_geometry(pack_dir, g_, err)) return false;   // glm-dsa B1.5: bounds checked against this pack
    // MAYA_GLM_TP=N (explicit >=2 forces TP=N; 0/1 disables; unset auto-selects TP on 3+ Volta sm_70 when drafting is off)
    {
        GlmAutoTpInput tin;
        tin.env_tp = getenv("MAYA_GLM_TP");
        tin.env_split = getenv("MAYA_GLM_SPLIT");
        tin.layer_split = layer_split.empty() ? nullptr : layer_split.c_str();
        const char* h = getenv("MAYA_GLM_EXPERT_HELPER");
        tin.has_helper = h != nullptr && h[0] != '\0';
        const char* df = getenv("MAYA_GLM_DFLASH");
        tin.has_dflash = df != nullptr && df[0] != '\0';
        tin.no_mtp = maya::platform::env_switch("MAYA_GLM_NO_MTP");
        tin.no_spec = maya::platform::env_switch("MAYA_GLM_NO_SPEC");
        const char* mg = getenv("MAYA_GLM_MTP_GGUF");
        // glm_pack_geometry does not always scan the GGUF shards for blk.<n_layers> (nextn): when neither
        // NO_MTP nor NO_SPEC is set, assume MTP is present unless the full GGUF geometry confirms nextn == 0.
        bool has_mtp = g_.nextn > 0 || (mg != nullptr && mg[0] != '\0');
        if (!has_mtp && !tin.no_mtp && !tin.no_spec && !tin.has_dflash) {
            Glm5Geometry gfull;
            std::string perr;
            has_mtp = !glm_pack_geometry_full(pack_dir, gfull, perr) || gfull.nextn > 0;
        }
        tin.model_has_mtp = has_mtp;
        tin.v100_compiled = maya::kernels::glm_v100::compiled();
        tin.model_tp_eligible = g_.arch != GlmArch::GlmDsa && g_.mhc() && g_.n_shared == 1 &&
                                !std::ifstream(pack_dir + "/exl3.txt").good();
        std::vector<int> cand;
        if (const char* dv = getenv("MAYA_GLM_DEVS"); dv != nullptr && dv[0] != '\0') {
            std::stringstream ss(dv);
            std::string t;
            while (std::getline(ss, t, ','))
                if (!t.empty()) cand.push_back(std::atoi(t.c_str()));
        } else {
            int nd = 0;
            if (DPCT_CHECK_ERROR(nd = dpct::device_count()) != 0) nd = 0;
            /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
            (void)0;
            for (int d = 0; d < nd; ++d) cand.push_back(d);
        }
        for (int d : cand) {
            GlmAutoTpDev ad;
            ad.dev = d;
            dpct::device_info prop{};
            if (DPCT_CHECK_ERROR(dpct::get_device(d).get_device_info(prop)) ==
                0) {
                /* DPCT1005: The SYCL device version is different from CUDA Compute Compatibility. You may need to rewrite this code. */
                ad.major = prop.get_major_version();
                /* DPCT1005: The SYCL device version is different from CUDA Compute Compatibility. You may need to rewrite this code. */
                ad.minor = prop.get_minor_version();
                ad.total_bytes = (uint64_t)prop.get_global_mem_size();
                ad.name = prop.get_name();
            } else {
                /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
                (void)0;
            }
            tin.devs.push_back(std::move(ad));
        }
        tin.p2p_ok = true;
        tin.plan_fits = true;
        GlmAutoTpDecision dec = glm_auto_tp_select(tin);
        if (dec.use_tp && !dec.forced) {
            tin.p2p_ok = false;
            tin.plan_fits = false;
            (void) tp_plan_fits(pack_dir, max_ctx, dec.devs, tin.p2p_ok, tin.plan_fits);
            dec = glm_auto_tp_select(tin);
        }
        if (dec.use_tp) {
            if (!dec.forced)
                std::fprintf(stderr, "glm tp: auto-selected TP=%d on Volta sm_70 (drafting off; set MAYA_GLM_TP=1 to disable)\n",
                             (int) dec.devs.size());
            return load_pack_tp(pack_dir, max_ctx, dec.devs, err);
        }
    }
    const bool kv_auto = glm_dsa_kv_auto(g_, max_ctx);       // decision 36 (glm-dsa only; Flash: false)
    const char* sp = getenv("MAYA_GLM_SPLIT");
    const std::string spec = sp != nullptr ? std::string(sp) : layer_split;
    // MAYA_GLM_EXPERT_HELPER=<device>: the expert helper - alone beside one trunk GPU (no split: dense, state and
    // MTP stay on device 0), or beside a layer split, which then leaves the helper's device out and gives each part
    // its own share of the helper over its own layers (fast_helper_setup): two cards and a Ryzen AI Max APU
    int helper = -1;
    if (const char* h = getenv("MAYA_GLM_EXPERT_HELPER"); h != nullptr && h[0] != '\0') {
        // =link: the helper is a program of its own (glm_helper_link.hpp), beside one trunk GPU
        if (maya::core::hlink::wanted()) {
            if (spec.empty() || spec == "0") return load_pack(pack_dir, max_ctx, err);
            // The SYCL port: beside a layer split as well. Each part opens a link of its own over its own RAM tier
            // and starts a helper program (fast_helper_setup; the program's GPU: remote_experts.cpp, its rules
            // file). maya's own build stops here - one trunk GPU only
        } else if (std::strspn(h, "0123456789") != std::strlen(h)) {
            err = "GLM expert helper: give a helper device index";
            return false;
        } else {
            helper = std::atoi(h);
            double free_gib = 0;
#if defined(MAYA_USE_HIP)
            if (!RemoteExperts::preflight(helper, free_gib, err, true)) return false;
#else
            if (!RemoteExperts::preflight(helper, free_gib, err)) return false;
#endif
            if (spec.empty() || spec == "0") return load_pack(pack_dir, max_ctx, err);
        }
    }
    /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
    const auto ints = [](const std::string &s, std::vector<int> &out) {
        out.clear();
        std::stringstream ss(s);
        std::string t;
        while (std::getline(ss, t, ','))
            if (t.empty() || t.find_first_not_of("0123456789 ") != std::string::npos) return false;
            else out.push_back(std::atoi(t.c_str()));
        return !out.empty();
    };
    if (spec == "0" || (sp != nullptr && spec != "auto" && spec.find(',') == std::string::npos && std::atoi(sp) == 0)) {
        if (kv_auto) glm_dsa_kv_fixed(pack_dir, max_ctx, {0}, {});
        return load_pack(pack_dir, max_ctx, err);
    }
    int n_dev = 0;
    if (DPCT_CHECK_ERROR(n_dev = dpct::device_count()) != 0) n_dev = 0;
    /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
    std::vector<int> bounds, devs, named;
    const char* dv = getenv("MAYA_GLM_DEVS");
    if (dv != nullptr && !ints(dv, named)) {
        err = std::string("MAYA_GLM_DEVS: not a device list: ") + dv;
        return false;
    }
    if (!spec.empty() && spec != "auto") {
        if (!ints(spec, bounds)) {
            err = "glm split: not a layer list (K or K1,K2,..): " + spec;
            return false;
        }
        if (!glm_split_bounds_ok(g_, bounds, err)) return false;   // glm-dsa B1.5 (before the devices; Flash: true)
        if (!glm_split_devices(dv != nullptr ? &named : nullptr, n_dev, helper, (int) bounds.size() + 1, (int) kMaxParts,
                               devs, err)) return false;
        if (kv_auto) glm_dsa_kv_fixed(pack_dir, max_ctx, devs, bounds);
    } else {
        if (!glm_split_devices(dv != nullptr ? &named : nullptr, n_dev, helper, 0, (int) kMaxParts, devs, err)) return false;
        if (devs.size() < 2) {
            if (kv_auto) glm_dsa_kv_fixed(pack_dir, max_ctx, {devs.empty() ? 0 : devs[0]}, {});
            return load_pack(pack_dir, max_ctx, err, devs.empty() ? 0 : devs[0]);
        }
#if defined(MAYA_USE_HIP)
        // Heterogeneous HIP Lead (fast discrete GPU) + Integrated Expert Helper (large unified APU):
        // auto-selected on --layer-split auto when one GPU is discrete and the peer is a larger-memory APU.
        if (helper < 0 && devs.size() == 2 && g_.mhc() && !std::ifstream(pack_dir + "/exl3.txt").good()) {
            const char* hsh = getenv("MAYA_GLM_HIP_SPLIT_HELPER");
            const bool allow = hsh == nullptr || std::atoi(hsh) != 0;
            if (allow) {
                int cur = 0;
                cudaGetDevice(&cur);
                struct DevCap {
                    int dev = -1, integrated = 0;
                    double total = 0, free = 0, bw = 0;
                    std::string name;
                } dc[2];
                for (int i = 0; i < 2; ++i) {
                    dc[i].dev = devs[(size_t) i];
                    cudaSetDevice(dc[i].dev);
                    size_t fr = 0, tot = 0;
                    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) (void)0;
                    int integ = 0, khz = 0, bits = 0;
                    if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dc[i].dev) != cudaSuccess) integ = 0;
                    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dc[i].dev) != cudaSuccess) khz = 0;
                    if (cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, dc[i].dev) != cudaSuccess) bits = 0;
                    cudaDeviceProp prop{};
                    if (cudaGetDeviceProperties(&prop, dc[i].dev) == cudaSuccess) dc[i].name = prop.name;
                    (void)0;
                    dc[i].integrated = integ;
                    dc[i].total = (double) tot;
                    dc[i].free = (double) fr;
                    dc[i].bw = 2.0 * (double) khz * 1e3 * (double) bits / 8.0;
                }
                cudaSetDevice(cur);
                int li = -1, pi = -1;
                if (dc[0].integrated == 0 && dc[1].integrated != 0) { li = 0; pi = 1; }
                else if (dc[1].integrated == 0 && dc[0].integrated != 0) { li = 1; pi = 0; }
                if (li >= 0 && pi >= 0 &&
                    dc[pi].total > dc[li].total * 1.5 &&
                    dc[li].free >= 12.0 * 1073741824.0 &&
                    (dc[li].bw <= 0.0 || dc[pi].bw <= 0.0 || dc[li].bw > dc[pi].bw * 1.4)) {
                    double hfree = 0.0;
                    if (RemoteExperts::preflight(dc[pi].dev, hfree, err, true)) {
                        auto_helper_dev_ = dc[pi].dev;
                        std::fprintf(stderr,
                                     "glm hip split: auto-selected lead CUDA%d (%s, %.1f GiB) + integrated expert "
                                     "helper CUDA%d (%s, %.1f GiB) (MAYA_GLM_HIP_SPLIT_HELPER=0 to disable)\n",
                                     dc[li].dev, dc[li].name.c_str(), dc[li].total / 1073741824.0,
                                     dc[pi].dev, dc[pi].name.c_str(), dc[pi].total / 1073741824.0);
                        return load_pack(pack_dir, max_ctx, err, dc[li].dev);
                    }
                    err.clear();
                }
            }
        }
#endif
        if (devs.size() == 2 && getenv("MAYA_GLM_DEVS") == nullptr)
            if (const char* d1 = getenv("MAYA_GLM_DEV1")) devs[1] = std::atoi(d1);
        // --layer-split auto: Strata's split search over two to four GPUs (and over more for a DFlash drafter's
        // pipelined window); more (or a pack it cannot read) share the layers by free VRAM - two GPUs at the midpoint, plus two layers for the head half when the tail also runs
        // the NextN draft block (2x V100, split 22 / 23 / 24 / 25 / 26 -> 36.3 / 36.7 / 40.0 / 37.3 / 39.4 tok/s)
        const char* dfl = getenv("MAYA_GLM_DFLASH");
        if (devs.size() <= 4 || (dfl != nullptr && dfl[0] != '\0' && dflash_pipelined((int) devs.size()))) {
            if (kv_auto) {   // decision 36: the search with every cache resident first; streamed when nothing starts
                s_kv_auto_resident = 1;
                bool fits = false;
                bounds = glm_search_bounds(pack_dir, max_ctx, devs, nullptr, &fits);
                if (!fits) {
                    s_kv_auto_resident = 0;
                    bounds.clear();
                }
                glm_dsa_kv_say(fits, max_ctx);
            }
            if (bounds.empty()) bounds = glm_search_bounds(pack_dir, max_ctx, devs);
        }
        if (bounds.empty() && devs.size() == 2)
            bounds = {g_.n_layers / 2 +
                      (!maya::platform::env_switch("MAYA_GLM_NO_MTP") &&
                               !maya::platform::env_switch("MAYA_GLM_NO_SPEC") ? 2 : 0)};
        if (bounds.empty()) bounds = glm_auto_bounds(pack_dir, g_.n_layers, devs, &g_);
        bounds = glm_snap_bounds(g_, bounds);   // glm-dsa B6.1: glm-dsa default bounds on full-indexer layers
    }
    if (devs.size() == 2 && getenv("MAYA_GLM_DEVS") == nullptr && !spec.empty() && spec != "auto")
        if (const char* d1 = getenv("MAYA_GLM_DEV1")) devs[1] = std::atoi(d1);
    if (!glm_split_bounds_ok(g_, bounds, err)) return false;   // glm-dsa B1.5: glm-dsa full-indexer boundaries
    bool ok = devs.size() == bounds.size() + 1;
    for (size_t i = 0; ok && i < bounds.size(); ++i)
        ok = bounds[i] >= 1 && bounds[i] < g_.n_layers && (i == 0 || bounds[i] > bounds[i - 1]);
    for (size_t i = 0; ok && i < devs.size(); ++i) {
        ok = devs[i] >= 0 && devs[i] < n_dev && devs[i] != helper;   // (MAYA_GLM_DEV1 may not name the helper either)
        for (size_t j = 0; ok && j < i; ++j) ok = devs[i] != devs[j];
    }
    if (!ok) {
        err = "glm split: " + std::to_string(bounds.size()) + " boundaries (rising, 1.." +
              std::to_string(g_.n_layers - 1) + ") need " + std::to_string(bounds.size() + 1) +
              " distinct devices of the " + std::to_string(n_dev) + " visible";
        return false;
    }
    return load_pack_split(pack_dir, max_ctx, bounds, devs, err);
}

// GLM_CB_DIR seam dump: when set, writes <dir>/<name>-<layer>.f32 for the named seams (the same
// nodes llama.cpp's cb_eval dumps) so the python diff can bisect the first divergent component.
// The MoE dumps (glm_moe_*, glm_exp*) name their own seams - see NEXT-STEPS.md for the diff recipe.
static void cb_dump(const std::string& name, const void* dev, int64_t n) {
    static const char* dir = getenv("GLM_CB_DIR");
    if (!dir || !dir[0] || !dev) return;
    static std::vector<float> buf;
    buf.resize((size_t) n);
    dpct::get_in_order_queue()
        .memcpy(buf.data(), dev, (size_t)n * sizeof(float))
        .wait();
    std::FILE* f = std::fopen((std::string(dir) + "/" + name + ".f32").c_str(), "wb");
    if (f) { std::fwrite(buf.data(), 4, (size_t) n, f); std::fclose(f); }
}

// same, for values that already live on the host (the CPU expert path)
static void cb_dump_h(const std::string& name, const void* host, int64_t n) {
    static const char* dir = getenv("GLM_CB_DIR");
    if (!dir || !dir[0] || !host) return;
    std::FILE* f = std::fopen((std::string(dir) + "/" + name + ".f32").c_str(), "wb");
    if (f) { std::fwrite(host, 4, (size_t) n, f); std::fclose(f); }
}

// MAYA_GLM_TIMING=1: record a phase event and surface a failure AT THE SITE (the error would
// otherwise latch and be blamed on whatever ran next)
static bool tev_rec(void *ev, const char *what) try {
    /* DPCT1024: The original code returned the error code that was further consumed by the program logic. This original code was replaced with 0. You may need to rewrite the program logic consuming the error code. */
    if (DPCT_CHECK_ERROR(dpct::sync_barrier((dpct::event_ptr)ev,
                                            &dpct::get_in_order_queue())) ==
        0) return true;
    /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    std::fprintf(stderr, "glm timing: record %s failed: %s\n", what,
                 maya::gpuport::error_name(0));
    return false;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::step_issue(int32_t token, int64_t &p, std::string &err) try {
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    const Glm5Geometry& g = g_;
    p = pos_++;
    if (l0_ == 0) {
        // ---- the embedding row -> the hc stream copies (only the first half embeds)
        float* const S = state_;
        float* const A = sc_;
        float* R = S;   // the residual stack lives at the state arena's head
        float* emb = A + sc_emb;
        if (pack_) {
            // the pack keeps token_embd QUANTIZED (2.2 GB of F32 the expert pool gets instead): the
            // one row this token needs is dequantized from the host mapping with ggml's own traits
            static std::vector<float> emb_host;
            emb_host.resize((size_t) g.n_embd);
            const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
            if (tt == nullptr || tt->to_float == nullptr) {
                err = "pack: no dequantizer for the quantized token_embd";
                return false;
            }
            tt->to_float(pack_emb_src_ + (size_t) token * ggml_row_size((ggml_type) pack_emb_type_, g.n_embd),
                         emb_host.data(), g.n_embd);
            if (getenv("MAYA_GLM_EMB_PROBE") && token < 3) {
                const size_t rb = ggml_row_size((ggml_type) pack_emb_type_, g.n_embd);
                const uint8_t* rp = pack_emb_src_ + (size_t) token * rb;
                std::fprintf(stderr, "emb probe: token %d type %d row_bytes %zu src+0: %02x %02x %02x %02x "
                                     "vals %.6f %.6f %.6f %.6f\n",
                             token, pack_emb_type_, rb, rp[0], rp[1], rp[2], rp[3], emb_host[0], emb_host[1],
                             emb_host[2], emb_host[3]);
            }
            /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
            GM_CHECK(
                DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                    emb, emb_host.data(), (size_t)g.n_embd * sizeof(float)).wait()),
                err);
        } else {
            GM_CHECK(
                DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                    emb, w_.at("token_embd.weight") + (int64_t)g.n_embd * token,
                    (size_t)g.n_embd * sizeof(float)).wait()),
                err);
        }
        for (int s = 0; s < g.hc; ++s)
            GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                         R + (int64_t)g.n_embd * s, emb,
                         (size_t)g.n_embd * sizeof(float)).wait()),
                     err);
    }
    return step_layers(p, err);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::step(int32_t token, std::string &err) try {
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    const Glm5Geometry& g = g_;
    int64_t p = 0;
    if (!step_issue(token, p, err)) return false;
    // hand the residual across the devices: one 64 KB host hop per boundary (peer access is closed on
    // this driver, and a single boundary copy per token does not need it)
    const size_t hop_floats = (size_t) g.hc * (size_t) g.n_embd;
    Glm5Model* prev = this;
    for (Glm5Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) {
        hop_.resize(hop_floats);
        /* DPCT1093: The "prev->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(prev->dev_);
        GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                      .memcpy(hop_.data(), prev->state_,
                                              hop_floats * sizeof(float))
                                      .wait()),
                 err);
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
        GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                     m->state_, hop_.data(), hop_floats * sizeof(float)).wait()),
                 err);
        if (!m->step_layers(p, err)) return false;
        prev = m;
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::forward_pipeline(const std::vector<int32_t> &tokens,
                                 std::vector<float> &logits_out,
                                 std::string &err) try {
    const Glm5Geometry& g = g_;
    const size_t n = tokens.size();
    if (stream_hop_ == nullptr) {
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        dpct::queue_ptr s = &dpct::get_in_order_queue();
        dpct::event_ptr ea = nullptr, eh = nullptr;
        /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
        if (DPCT_CHECK_ERROR(
                s = dpct::get_current_device().create_queue(true)) != 0 ||
            DPCT_CHECK_ERROR(ea = new sycl::event()) != 0 ||
            DPCT_CHECK_ERROR(eh = new sycl::event()) != 0) {
            err = "glm5_model: the pipeline stream/events did not create";
            return false;
        }
        stream_hop_ = s;
        ev_a_pipe_ = ea;
        ev_h_pipe_ = eh;
    }
    const size_t hop_floats = (size_t) g.hc * (size_t) g.n_embd;
    // double-buffered host hops: the H2D into device 1 is ASYNC (a blocking one made the host wait
    // for the whole previous B-half every token and the pipeline degraded to serial), so slot t&1
    // is not reused until device 1 has finished reading it (a cross-device event wait)
    hop_.resize(hop_floats * 2);
    if (ev_h2d_[0] == nullptr) {
        /* DPCT1093: The "split_next_->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(split_next_->dev_);
        for (int i = 0; i < 2; ++i)
            if (DPCT_CHECK_ERROR(ev_h2d_[i] = new sycl::event()) != 0) {
                err = "glm5_model: pipeline H2D events did not create";
                return false;
            }
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
    }
    // the end-copy side buffer: the hop's D2H must not read state_ while A(t+1) (queued right behind
    // the event) overwrites it - so A(t)'s residual is copied to side[t&1] ON DEV0'S OWN STREAM
    // before the event, and the D2H reads the side buffer; double-buffered so A(t+1)'s end-copy (the
    // other slot) cannot race A(t)'s D2H either
    if (hop_side_ == nullptr) {
        if (DPCT_CHECK_ERROR(hop_side_ = (void *)sycl::malloc_device(
                                 hop_floats * 2 * sizeof(float),
                                 dpct::get_in_order_queue())) != 0) {
            err = "glm5_model: the pipeline side buffer did not allocate";
            return false;
        }
    }
    float* side = (float*) hop_side_;
    // A(0) first; then per token: end-copy this token's residual, mark it complete, QUEUE THE NEXT
    // TOKEN'S FIRST HALF BEHIND THAT MARK, and only then wait for this token's residual - so device 0
    // computes token t+1 while device 1 computes token t (and the host's pool work overlaps both)
    int64_t p_cur = 0, p_next = 0;
    if (!step_issue(tokens[0], p_cur, err)) return false;
    for (size_t t = 0; t < n; ++t) {
        const size_t slot = t & 1;
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        GM_CHECK(
            DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                side + slot * hop_floats, state_, hop_floats * sizeof(float)).wait()),
            err);
        /* DPCT1024: The original code returned the error code that was further consumed by the program logic. This original code was replaced with 0. You may need to rewrite the program logic consuming the error code. */
        if (DPCT_CHECK_ERROR(dpct::sync_barrier((dpct::event_ptr)ev_a_pipe_,
                                                &dpct::get_in_order_queue())) !=
            0) {
            err = "glm5_model: pipeline event record failed";
            return false;
        }
        if (t + 1 < n && !step_issue(tokens[t + 1], p_next, err)) return false;
        if (t >= 2) maya::gpuport::stream_wait_event(maya::gpuport::q_of(stream_hop_), (dpct::event_ptr)ev_h2d_[slot]);
        maya::gpuport::stream_wait_event(maya::gpuport::q_of(stream_hop_), (dpct::event_ptr)ev_a_pipe_);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        maya::gpuport::q_of(stream_hop_)->memcpy(hop_.data() + slot * hop_floats,
                                              side + slot * hop_floats,
                                              hop_floats * sizeof(float));
        dpct::sync_barrier((dpct::event_ptr)ev_h_pipe_,
                           maya::gpuport::q_of(stream_hop_));
        GM_CHECK(
            DPCT_CHECK_ERROR(((dpct::event_ptr)ev_h_pipe_)->wait_and_throw()),
            err);
        /* DPCT1093: The "split_next_->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(split_next_->dev_);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                     split_next_->state_, hop_.data() + slot * hop_floats,
                     hop_floats * sizeof(float)).wait()),
                 err);
        /* DPCT1024: The original code returned the error code that was further consumed by the program logic. This original code was replaced with 0. You may need to rewrite the program logic consuming the error code. */
        GM_CHECK(
            DPCT_CHECK_ERROR(dpct::sync_barrier((dpct::event_ptr)ev_h2d_[slot],
                                                &dpct::get_in_order_queue())),
            err);
        if (!split_next_->step_layers(p_cur, err)) return false;
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        p_cur = p_next;
    }
    /* DPCT1093: The "split_next_->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(split_next_->dev_);
    logits_out.resize((size_t) g_.n_vocab);
    GM_CHECK(
        DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                             .memcpy(logits_out.data(),
                                     split_next_->sc_ + split_next_->sc_logits,
                                     (size_t)g_.n_vocab * sizeof(float))
                             .wait()),
        err);
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::step_layers(int64_t p, std::string &err) try {
    if (g_.arch == GlmArch::GlmDsa) return step_layers_dsa(p, err);   // glm-dsa B3.5: src/core/glm_dsa_ref.cu
    const Glm5Geometry& g = g_;
    float* const S = state_;
    float* const A = sc_;
    float* R = S;   // the residual stack lives at the state arena's head
    maya::kernels::GlmHcShapes hcs;
    hcs.n_embd = g.n_embd;
    hcs.hc = g.hc;
    hcs.sinkhorn_iters = g.sinkhorn_iters;
    maya::kernels::GlmHcWorkspace hcws;
    maya::kernels::glm_hc_workspace_init(hcs, A + sc_inv, hcws);
    const float prescale = 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads));

    for (int il = l0_; il < l1_; ++il) {
        if (timing_ && !tev_rec(tev_a_, "a")) timing_ = false;
        const std::string L = std::to_string(il);
        const auto W = [&](const char* suffix) { return w_.at("blk." + L + "." + suffix); };
        const auto ws_ = [&](const std::string& suffix) -> WSlot& { return ws_map_.at("blk." + L + "." + suffix); };

        // ---- hc read + norm
        maya::kernels::glm_hc_pre(R, W("hc_attn_fn.weight"), W("hc_attn_scale.weight"),
                                    W("hc_attn_base.weight"), g.norm_eps, g.hc_eps, hcs, hcws, A + sc_mixed,
                                    A + sc_pre, A + sc_post, A + sc_comb, nullptr);
        cb_dump("hc_pre-" + L, A + sc_pre, g.hc);
        cb_dump("hc_comb-" + L, A + sc_comb, g.hc * g.hc);
        cb_dump("hc_post-" + L, A + sc_post, g.hc);
        cb_dump("hc_attn_pre-" + L, A + sc_mixed, g.n_embd);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                const float *A_sc_mixed_ct0 = A + sc_mixed;
                auto A_sc_x_ct2 = A + sc_x;
                auto g_n_embd_ct3 = g.n_embd;
                auto g_norm_eps_ct5 = g.norm_eps;

                const auto W_ct0 = W("attn_norm.weight");
                cgh.parallel_for<
                    dpct_kernel_name<class rms_norm_kernel_1ead9d>>(
                    sycl::nd_range<3>(sycl::range(1, 1, GM_THREADS),
                                      sycl::range(1, 1, GM_THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        rms_norm_kernel(A_sc_mixed_ct0, W_ct0,
                                        A_sc_x_ct2, g_n_embd_ct3, 1,
                                        g_norm_eps_ct5);
                    });
            });
        }
        cb_dump("attn_norm-" + L, A + sc_x, g.n_embd);

        if (g.is_recr(il)) {
            // ---- the KDA mixer
            const char* streams[] = {"q", "k", "v"};
            for (int si = 0; si < 3; ++si) {
                const std::string attn = std::string("attn_") + streams[si] + ".weight";
                const std::string conv = std::string("ssm_conv1d_") + streams[si] + ".weight";
                GM_CHECK(gm_gemv(ws_(attn), A + sc_x, nullptr, 1.0f,
                                 A + sc_proj, g.d_inner(), g.n_embd), err);
                maya::kernels::glm_kda_conv(A + sc_proj, W(conv.c_str()),
                                              S + kda_conv_[(size_t) il] + (int64_t) si * g.d_inner() * (g.d_conv - 1),
                                              g.d_inner(), g.d_conv, 1, A + sc_conv[si], nullptr);
            }
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                    const float *A_sc_conv_ct0 = A + sc_conv[0];
                    auto A_sc_conv_ct1 = A + sc_conv[0];
                    auto g_kda_head_dim_ct2 = g.kda_head_dim;
                    auto g_n_head_ct3 = g.n_head;

                    cgh.parallel_for<
                        dpct_kernel_name<class l2_heads_kernel_c94109>>(
                        sycl::nd_range<3>(sycl::range(1, 1, blocks(g.n_head)) *
                                              sycl::range(1, 1, GM_THREADS),
                                          sycl::range(1, 1, GM_THREADS)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            l2_heads_kernel(A_sc_conv_ct0, A_sc_conv_ct1,
                                            g_kda_head_dim_ct2, g_n_head_ct3,
                                            1);
                        });
                });
            }
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                    const float *A_sc_conv_ct0 = A + sc_conv[1];
                    auto A_sc_conv_ct1 = A + sc_conv[1];
                    auto g_kda_head_dim_ct2 = g.kda_head_dim;
                    auto g_n_head_ct3 = g.n_head;

                    cgh.parallel_for<
                        dpct_kernel_name<class l2_heads_kernel_8e9e95>>(
                        sycl::nd_range<3>(sycl::range(1, 1, blocks(g.n_head)) *
                                              sycl::range(1, 1, GM_THREADS),
                                          sycl::range(1, 1, GM_THREADS)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            l2_heads_kernel(A_sc_conv_ct0, A_sc_conv_ct1,
                                            g_kda_head_dim_ct2, g_n_head_ct3,
                                            1);
                        });
                });
            }
            GM_CHECK(gm_gemv(ws_("ssm_f_a.weight"), A + sc_x, nullptr, 1.0f,
                                                                     A + sc_tmp, g.kda_head_dim, g.n_embd), err);
            GM_CHECK(gm_gemv(ws_("ssm_f_b.weight"), A + sc_tmp, nullptr, 1.0f,
                                                                 A + sc_g, g.d_inner(), g.kda_head_dim), err);
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                    auto A_sc_g_ct0 = A + sc_g;
                    auto g_d_inner_ct3 = g.d_inner();

                    const auto W_ct1 = W("ssm_dt.bias");
                    cgh.parallel_for<
                        dpct_kernel_name<class axpy_kernel_d74802>>(
                        sycl::nd_range<3>(
                            sycl::range(1, 1, blocks(g.d_inner())) *
                                sycl::range(1, 1, GM_THREADS),
                            sycl::range(1, 1, GM_THREADS)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            axpy_kernel(A_sc_g_ct0, 1.0f, W_ct1,
                                        g_d_inner_ct3);
                        });
                });
            }
            maya::kernels::glm_kda_gate(A + sc_g, W("ssm_a"), g.kda_lb, g.kda_head_dim, g.n_head, 1,
                                          A + sc_g1, nullptr);
            GM_CHECK(gm_gemv(ws_("ssm_beta.weight"), A + sc_x, nullptr, 1.0f,
                                                               A + sc_beta, g.n_head, g.n_embd), err);
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                    auto A_sc_beta_ct0 = A + sc_beta;
                    auto g_n_head_ct1 = g.n_head;

                    cgh.parallel_for<
                        dpct_kernel_name<class sigmoid_kernel_215ede>>(
                        sycl::nd_range<3>(sycl::range(1, 1, blocks(g.n_head)) *
                                              sycl::range(1, 1, GM_THREADS),
                                          sycl::range(1, 1, GM_THREADS)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            sigmoid_kernel(A_sc_beta_ct0, g_n_head_ct1);
                        });
                });
            }
            maya::kernels::glm_kda_recurrence(A + sc_conv[0], A + sc_conv[1], A + sc_conv[2], A + sc_g1,
                                                A + sc_beta, S + kda_S_[(size_t) il], g.n_head, g.kda_head_dim, 1,
                                                A + sc_scan, nullptr);
            GM_CHECK(gm_gemv(ws_("ssm_g_a.weight"), A + sc_x, nullptr, 1.0f,
                                                                     A + sc_tmp, g.kda_head_dim, g.n_embd), err);
            GM_CHECK(gm_gemv(ws_("ssm_g_b.weight"), A + sc_tmp, nullptr, 1.0f,
                                                                 A + sc_g2, g.d_inner(), g.kda_head_dim), err);
            maya::kernels::glm_kda_out_gate(A + sc_scan, W("ssm_norm.weight"), A + sc_g2, g.kda_head_dim,
                                              g.n_head, 1, g.norm_eps, A + sc_gated, nullptr);
            GM_CHECK(gm_gemv(ws_("attn_output.weight"), A + sc_gated, nullptr, 1.0f,
                                                               A + sc_mixer, g.n_embd, g.d_inner()), err);
        } else {
            // ---- the DSA mixer
            GM_CHECK(gm_gemv(ws_("attn_q_a.weight"), A + sc_x, nullptr, 1.0f,
                                                               A + sc_qr, g.q_lora, g.n_embd), err);
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                    const float *A_sc_qr_ct0 = A + sc_qr;
                    auto A_sc_qr_ct2 = A + sc_qr;
                    auto g_q_lora_ct3 = g.q_lora;
                    auto g_norm_eps_ct5 = g.norm_eps;

                    const auto W_ct2 = W("attn_q_a_norm.weight");
                    cgh.parallel_for<
                        dpct_kernel_name<class rms_norm_kernel_b013b2>>(
                        sycl::nd_range<3>(sycl::range(1, 1, GM_THREADS),
                                          sycl::range(1, 1, GM_THREADS)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            rms_norm_kernel(
                                A_sc_qr_ct0, W_ct2,
                                A_sc_qr_ct2, g_q_lora_ct3, 1, g_norm_eps_ct5);
                        });
                });
            }
            GM_CHECK(gm_gemv(ws_("attn_kv_a_mqa.weight"), A + sc_x, nullptr, 1.0f,
                                                                A + sc_kv, g.kv_lora, g.n_embd), err);
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                    const float *A_sc_kv_ct0 = A + sc_kv;
                    auto A_sc_kv_ct2 = A + sc_kv;
                    auto g_kv_lora_ct3 = g.kv_lora;
                    auto g_norm_eps_ct5 = g.norm_eps;

                    const auto W_ct3 = W("attn_kv_a_norm.weight");
                    cgh.parallel_for<
                        dpct_kernel_name<class rms_norm_kernel_2b3333>>(
                        sycl::nd_range<3>(sycl::range(1, 1, GM_THREADS),
                                          sycl::range(1, 1, GM_THREADS)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            rms_norm_kernel(
                                A_sc_kv_ct0, W_ct3,
                                A_sc_kv_ct2, g_kv_lora_ct3, 1, g_norm_eps_ct5);
                        });
                });
            }
            float* lat = S + dsa_lat_[(size_t) il];
            GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                         lat + (int64_t)g.kv_lora * p, A + sc_kv,
                         (size_t)g.kv_lora * sizeof(float)).wait()),
                     err);

            GM_CHECK(gm_gemv(ws_("attn_q_b.weight"), A + sc_qr, nullptr, 1.0f, A + sc_q, g.n_head * g.qk_nope, g.q_lora), err);
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                    const float *A_sc_q_ct1 = A + sc_q;
                    auto A_sc_qabs_ct2 = A + sc_qabs;
                    auto g_qk_nope_ct3 = g.qk_nope;
                    auto g_kv_lora_ct4 = g.kv_lora;
                    auto g_n_head_ct5 = g.n_head;

                    const auto W_ct4 = W("attn_k_b.weight");
                    cgh.parallel_for<
                        dpct_kernel_name<class q_absorb_kernel_8ac143>>(
                        sycl::nd_range<3>(
                            sycl::range(1, 1,
                                        blocks((int64_t)g.kv_lora * g.n_head)) *
                                sycl::range(1, 1, GM_THREADS),
                            sycl::range(1, 1, GM_THREADS)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            q_absorb_kernel(W_ct4, A_sc_q_ct1,
                                            A_sc_qabs_ct2, g_qk_nope_ct3,
                                            g_kv_lora_ct4, g_n_head_ct5, 1);
                        });
                });
            }

            // the indexer: per-token key/gate into their buffers; a pool's key when it completes
            GM_CHECK(gm_gemv(ws_("indexer.attn_k.weight"), A + sc_x, nullptr,
                                                                1.0f, A + sc_tmp, g.idx_key, g.n_embd), err);
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                    const float *A_sc_tmp_ct0 = A + sc_tmp;
                    auto A_sc_tmp_ct3 = A + sc_tmp;
                    auto g_idx_key_ct4 = g.idx_key;
                    auto g_norm_eps_ct6 = g.norm_eps;

                    const auto W_ct5 = W("indexer.k_norm.weight");
                    const auto W_ct6 = W("indexer.k_norm.bias");
                    cgh.parallel_for<
                        dpct_kernel_name<class layer_norm_kernel_eddc51>>(
                        sycl::nd_range<3>(sycl::range(1, 1, GM_THREADS),
                                          sycl::range(1, 1, GM_THREADS)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            layer_norm_kernel(
                                A_sc_tmp_ct0, W_ct5,
                                W_ct6, A_sc_tmp_ct3,
                                g_idx_key_ct4, 1, g_norm_eps_ct6);
                        });
                });
            }
            GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                         S + dsa_ik_[(size_t)il] + (int64_t)g.idx_key * p,
                         A + sc_tmp, (size_t)g.idx_key * sizeof(float)).wait()),
                     err);
            GM_CHECK(gm_gemv(ws_("indexer_compressor_gate.weight"), A + sc_x, nullptr,
                                                                1.0f, A + sc_tmp, g.idx_key, g.n_embd), err);
            GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                         S + dsa_ig_[(size_t)il] + (int64_t)g.idx_key * p,
                         A + sc_tmp, (size_t)g.idx_key * sizeof(float)).wait()),
                     err);
            const int64_t pool_done = (p + 1) / g.idx_kpool;   // pools whose last member is <= p
            if ((p + 1) % g.idx_kpool == 0) {
                const int64_t pi = pool_done - 1;
                maya::kernels::glm_dsa_pool(S + dsa_ik_[(size_t) il] + (int64_t) g.idx_key * pi * g.idx_kpool,
                                              S + dsa_ig_[(size_t) il] + (int64_t) g.idx_key * pi * g.idx_kpool,
                                              W("indexer_compressor_ape.weight"), g.idx_key, g.idx_kpool, 1,
                                              S + dsa_pool_[(size_t) il] + (int64_t) g.idx_key * pi, nullptr);
            }
            GM_CHECK(gm_gemv(ws_("indexer.attn_q_b.weight"), A + sc_qr, nullptr, 1.0f, A + sc_iq, g.idx_heads * g.idx_key,
                g.q_lora), err);
            GM_CHECK(gm_gemv(ws_("indexer.proj.weight"), A + sc_x, nullptr,
                                                                  prescale, A + sc_iw, g.idx_heads, g.n_embd), err);
            // the incomplete tail (select_tail) makes the CURRENT token visible before the first
            // pool completes - the oracle attends from t = 0 through the tail cells, so the
            // selection runs whenever pools exist OR the tail is on; only tail-off with no pools
            // has nothing to attend to
            if (pool_done > 0 || g.idx_select_tail) {
                if (pool_done > 0)
                    maya::kernels::glm_dsa_score(A + sc_iq, S + dsa_pool_[(size_t) il], A + sc_iw, g.idx_key,
                                                   g.idx_heads, 1, (int) pool_done, A + sc_score, nullptr);
                const int top_pools = (int) std::min<int64_t>(g.top_pools_max(), pool_done);
                const int n_sel = g.idx_kpool * top_pools + (g.idx_select_tail ? g.idx_kpool - 1 : 0);
                const int p32 = (int) p;
                GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                              .memcpy(d_pos_, &p32, sizeof(int))
                                              .wait()),
                         err);
                maya::kernels::glm_dsa_select(A + sc_score, (int) pool_done, g.idx_kpool, top_pools,
                                                g.idx_select_tail, 1, n_sel, d_pos_, (int*) (A + sc_cells),
                                                nullptr);
                maya::kernels::glm_mla_attention(A + sc_qabs, lat, (const int*) (A + sc_cells),
                                                   W("attn_v_b.weight"), g.kv_lora, g.n_head, g.v_head,
                                                   g.qk_nope, 1, n_sel, A + sc_attn, nullptr);
            } else {
                GM_CHECK(
                    DPCT_CHECK_ERROR(
                        dpct::get_in_order_queue()
                            .memset(A + sc_attn, 0,
                                    (size_t)g.v_head * g.n_head * sizeof(float))
                            .wait()),
                    err);
            }
            GM_CHECK(gm_gemv(ws_("attn_output.weight"), A + sc_attn, nullptr, 1.0f,
                             A + sc_mixer, g.n_embd, (int64_t) g.n_head * g.v_head), err);
        }

        // ---- hc write (ping-pong), then the FFN half
        ablate(A + sc_mixer, 1,
               &dpct::get_in_order_queue()); // (--ablate: the mixer's write
                                             // loses the direction)
        maya::kernels::glm_hc_post(A + sc_mixer, R, A + sc_post, A + sc_comb, hcs, S + g.hc * g.n_embd, nullptr);
        R = S + g.hc * g.n_embd;
        cb_dump("hc_attn_post-" + L, R, g.hc * g.n_embd);
        maya::kernels::glm_hc_pre(R, W("hc_ffn_fn.weight"), W("hc_ffn_scale.weight"), W("hc_ffn_base.weight"),
                                    g.norm_eps, g.hc_eps, hcs, hcws, A + sc_mixed, A + sc_pre, A + sc_post,
                                    A + sc_comb, nullptr);
        cb_dump("hc_ffn_pre-" + L, A + sc_mixed, g.n_embd);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                const float *A_sc_mixed_ct0 = A + sc_mixed;
                auto A_sc_x_ct2 = A + sc_x;
                auto g_n_embd_ct3 = g.n_embd;
                auto g_norm_eps_ct5 = g.norm_eps;

                const auto W_ct7 = W("ffn_norm.weight");
                cgh.parallel_for<
                    dpct_kernel_name<class rms_norm_kernel_ff84ec>>(
                    sycl::nd_range<3>(sycl::range(1, 1, GM_THREADS),
                                      sycl::range(1, 1, GM_THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        rms_norm_kernel(A_sc_mixed_ct0, W_ct7,
                                        A_sc_x_ct2, g_n_embd_ct3, 1,
                                        g_norm_eps_ct5);
                    });
            });
        }
        cb_dump("ffn_norm-" + L, A + sc_x, g.n_embd);

        if (il < g.dense_lead) {
            GM_CHECK(gm_gemv(ws_("ffn_gate.weight"), A + sc_x, nullptr, 1.0f,
                                                                   A + sc_gate, g.n_ff_dense, g.n_embd), err);
            GM_CHECK(gm_gemv(ws_("ffn_up.weight"), A + sc_x, nullptr, 1.0f,
                                                                   A + sc_up, g.n_ff_dense, g.n_embd), err);
            maya::kernels::glm_swiglu_clamp(A + sc_gate, A + sc_up, g.swiglu_shexp, g.n_ff_dense, A + sc_h,
                                              nullptr);
            GM_CHECK(gm_gemv(ws_("ffn_down.weight"), A + sc_h, nullptr, 1.0f,
                                                               A + sc_ffn, g.n_embd, g.n_ff_dense), err);
        } else {
            GM_CHECK(gm_gemv(ws_("ffn_gate_inp.weight"), A + sc_x, nullptr, 1.0f,
                                                                 A + sc_tmp, g.n_expert, g.n_embd), err);
            cb_dump("glm_moe_logits-" + L, A + sc_tmp, g.n_expert);
            maya::kernels::router_sigmoid(A + sc_tmp, W("exp_probs_b.bias"), 1, g.n_expert, g.n_exp_used,
                                            g.w_scale, g.norm_w != 0, (int*) (A + sc_ids), A + sc_rw, nullptr);
            cb_dump("glm_moe_topk-" + L, A + sc_ids, g.n_exp_used);
            cb_dump("glm_moe_rw-" + L, A + sc_rw, g.n_exp_used);
            std::vector<int> ids((size_t) g.n_exp_used);
            std::vector<float> rw((size_t) g.n_exp_used);
            if (timing_ && !tev_rec(tev_b_, "b")) timing_ = false;   // dense/mixer/router done; the tail
            tail_rec_ = timing_;                                     // includes the D2H sync + the pool
            GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                          .memcpy(ids.data(), A + sc_ids,
                                                  ids.size() * sizeof(int))
                                          .wait()),
                     err);
            GM_CHECK(DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                          .memcpy(rw.data(), A + sc_rw,
                                                  rw.size() * sizeof(float))
                                          .wait()),
                     err);
            GM_CHECK(
                DPCT_CHECK_ERROR(
                    dpct::get_in_order_queue()
                        .memset(A + sc_moe, 0, (size_t)g.n_embd * sizeof(float))
                        .wait()),
                err);
            const int64_t slab = (int64_t) g.n_embd * g.n_ff_exp;
            if (pack_) {
                // the routed experts ride the native path (quantized blobs, per-token);
                // docs/GLM5-FLASH.md §9 - device pool with LRU (M2b), CPU native fallback
                if (dev_experts_) {
                    if (!pack_moe_tail_device(err, ids, rw, A, il)) return false;
                } else {
                    GM_CHECK(pack_moe_tail(err, ids, rw, A, il), err);
                }
            } else {
                for (int i = 0; i < g.n_exp_used; ++i) {
                    const int e = ids[(size_t) i];
                    {
                        auto exp_props =
                            sycl::ext::oneapi::experimental::properties{
                                sycl::ext::oneapi::experimental::use_root_sync};

                        dpct::get_in_order_queue().submit(
                            [&](sycl::handler &cgh) {
                                auto W_slab_e_ct0 =
                                    W("ffn_gate_exps.weight") + slab * e;
                                const float *A_sc_x_ct1 = A + sc_x;
                                auto A_sc_gate_ct4 = A + sc_gate;
                                auto g_n_ff_exp_ct5 = g.n_ff_exp;
                                auto g_n_embd_ct6 = g.n_embd;

                                cgh.parallel_for<dpct_kernel_name<
                                    class gemv_bias_kernel_a4a11e>>(
                                    sycl::nd_range<3>(
                                        sycl::range(1, 1,
                                                    gm_blocks(g.n_ff_exp)) *
                                            sycl::range(1, 1, GM_THREADS),
                                        sycl::range(1, 1, GM_THREADS)),
                                    exp_props,
                                    [=](sycl::nd_item<3> item_ct1)
                                        [[sycl::reqd_sub_group_size(32)]] {
                                            gemv_bias_kernel(
                                                W_slab_e_ct0, A_sc_x_ct1,
                                                nullptr, 1.0f, A_sc_gate_ct4,
                                                g_n_ff_exp_ct5, g_n_embd_ct6,
                                                1);
                                        });
                            });
                    }
                    {
                        auto exp_props =
                            sycl::ext::oneapi::experimental::properties{
                                sycl::ext::oneapi::experimental::use_root_sync};

                        dpct::get_in_order_queue().submit(
                            [&](sycl::handler &cgh) {
                                auto W_slab_e_ct0 =
                                    W("ffn_up_exps.weight") + slab * e;
                                const float *A_sc_x_ct1 = A + sc_x;
                                auto A_sc_up_ct4 = A + sc_up;
                                auto g_n_ff_exp_ct5 = g.n_ff_exp;
                                auto g_n_embd_ct6 = g.n_embd;

                                cgh.parallel_for<dpct_kernel_name<
                                    class gemv_bias_kernel_e343b2>>(
                                    sycl::nd_range<3>(
                                        sycl::range(1, 1,
                                                    gm_blocks(g.n_ff_exp)) *
                                            sycl::range(1, 1, GM_THREADS),
                                        sycl::range(1, 1, GM_THREADS)),
                                    exp_props,
                                    [=](sycl::nd_item<3> item_ct1)
                                        [[sycl::reqd_sub_group_size(32)]] {
                                            gemv_bias_kernel(
                                                W_slab_e_ct0, A_sc_x_ct1,
                                                nullptr, 1.0f, A_sc_up_ct4,
                                                g_n_ff_exp_ct5, g_n_embd_ct6,
                                                1);
                                        });
                            });
                    }
                    maya::kernels::glm_swiglu_clamp(A + sc_gate, A + sc_up, g.swiglu_exp, g.n_ff_exp, A + sc_h,
                                                      nullptr);
                    {
                        auto exp_props =
                            sycl::ext::oneapi::experimental::properties{
                                sycl::ext::oneapi::experimental::use_root_sync};

                        dpct::get_in_order_queue().submit(
                            [&](sycl::handler &cgh) {
                                auto W_slab_e_ct0 =
                                    W("ffn_down_exps.weight") + slab * e;
                                const float *A_sc_h_ct1 = A + sc_h;
                                auto A_sc_dn_ct4 = A + sc_dn;
                                auto g_n_embd_ct5 = g.n_embd;
                                auto g_n_ff_exp_ct6 = g.n_ff_exp;

                                cgh.parallel_for<dpct_kernel_name<
                                    class gemv_bias_kernel_3d7cb5>>(
                                    sycl::nd_range<3>(
                                        sycl::range(1, 1, gm_blocks(g.n_embd)) *
                                            sycl::range(1, 1, GM_THREADS),
                                        sycl::range(1, 1, GM_THREADS)),
                                    exp_props,
                                    [=](sycl::nd_item<3> item_ct1)
                                        [[sycl::reqd_sub_group_size(32)]] {
                                            gemv_bias_kernel(
                                                W_slab_e_ct0, A_sc_h_ct1,
                                                nullptr, 1.0f, A_sc_dn_ct4,
                                                g_n_embd_ct5, g_n_ff_exp_ct6,
                                                1);
                                        });
                            });
                    }
                    {
                        auto exp_props =
                            sycl::ext::oneapi::experimental::properties{
                                sycl::ext::oneapi::experimental::use_root_sync};

                        dpct::get_in_order_queue().submit(
                            [&](sycl::handler &cgh) {
                                auto A_sc_moe_ct0 = A + sc_moe;
                                auto rw_size_t_i_ct1 = rw[(size_t)i];
                                const float *A_sc_dn_ct2 = A + sc_dn;
                                auto g_n_embd_ct3 = g.n_embd;

                                cgh.parallel_for<
                                    dpct_kernel_name<class axpy_kernel_b8288b>>(
                                    sycl::nd_range<3>(
                                        sycl::range(1, 1, blocks(g.n_embd)) *
                                            sycl::range(1, 1, GM_THREADS),
                                        sycl::range(1, 1, GM_THREADS)),
                                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                                        axpy_kernel(A_sc_moe_ct0,
                                                    rw_size_t_i_ct1,
                                                    A_sc_dn_ct2, g_n_embd_ct3);
                                    });
                            });
                    }
                }
            }
            if (timing_ && !tev_rec(tev_c_, "c")) timing_ = false;   // the expert tail is done
            GM_CHECK(gm_gemv(ws_("ffn_gate_shexp.weight"), A + sc_x, nullptr, 1.0f, A + sc_gate, g.n_ff_exp * g.n_shared,
                g.n_embd), err);
            GM_CHECK(gm_gemv(ws_("ffn_up_shexp.weight"), A + sc_x, nullptr, 1.0f, A + sc_up, g.n_ff_exp * g.n_shared, g.n_embd), err);
            maya::kernels::glm_swiglu_clamp(A + sc_gate, A + sc_up, g.swiglu_shexp, g.n_ff_exp * g.n_shared,
                                              A + sc_h, nullptr);
            GM_CHECK(gm_gemv(ws_("ffn_down_shexp.weight"), A + sc_h, nullptr,
                                                               1.0f, A + sc_sh, g.n_embd,
                                                               (int64_t) g.n_ff_exp * g.n_shared), err);
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                    const float *A_sc_moe_ct0 = A + sc_moe;
                    const float *A_sc_sh_ct1 = A + sc_sh;
                    auto A_sc_ffn_ct2 = A + sc_ffn;
                    auto g_n_embd_ct3 = g.n_embd;

                    cgh.parallel_for<dpct_kernel_name<class add_kernel_822fe3>>(
                        sycl::nd_range<3>(sycl::range(1, 1, blocks(g.n_embd)) *
                                              sycl::range(1, 1, GM_THREADS),
                                          sycl::range(1, 1, GM_THREADS)),
                        exp_props, [=](sycl::nd_item<3> item_ct1) {
                            add_kernel(A_sc_moe_ct0, A_sc_sh_ct1, A_sc_ffn_ct2,
                                       g_n_embd_ct3);
                        });
                });
            }
            cb_dump("ffn_moe_weighted-" + L, A + sc_moe, g.n_embd);
            cb_dump("ffn_shexp-" + L, A + sc_sh, g.n_embd);
        }
        cb_dump("ffn_out-" + L, A + sc_ffn, g.n_embd);

        ablate(A + sc_ffn, 1,
               &dpct::get_in_order_queue()); // (... and the FFN's)
        maya::kernels::glm_hc_post(A + sc_ffn, R, A + sc_post, A + sc_comb, hcs, S, nullptr);
        R = S;
        cb_dump("l_out-" + L, R, g.hc * g.n_embd);
        if (timing_) {
            if (!tev_rec(tev_d_, "d")) timing_ = false;
            ((dpct::event_ptr)tev_d_)->wait_and_throw();
            bool el_ok = true;
            const auto el = [&](void* p, void* q, double& acc) {
                float m2 = 0.0f;
                if (DPCT_CHECK_ERROR(m2 = (((dpct::event_ptr)q)
                                               ->get_profiling_info<
                                                   sycl::info::event_profiling::
                                                       command_end>() -
                                           ((dpct::event_ptr)p)
                                               ->get_profiling_info<
                                                   sycl::info::event_profiling::
                                                       command_start>()) /
                                          1000000.0f) == 0) acc += m2;
                else el_ok = false;
            };
            if (tail_rec_) {   // an MoE layer: b and c were recorded this layer
                el(tev_a_, tev_b_, t_dense_);
                el(tev_b_, tev_c_, t_tail_);
                el(tev_c_, tev_d_, t_rest_);
            } else {   // a dense lead layer: no tail to separate (b/c were never recorded here)
                el(tev_a_, tev_d_, t_dense_);
            }
            tail_rec_ = false;
            if (!el_ok) {
                /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
                /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
                std::fprintf(stderr, "glm timing: elapsed failed: %s\n",
                             maya::gpuport::error_name(0));
                timing_ = false;   // never let a broken measurement disturb the engine
            }
        }
    }

    if (timing_) ++t_tokens_;
    if (l1_ == g.n_layers) {
        // ---- the head: mean over streams, norm, logits (the LAST half owns it)
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                auto A_sc_head_ct1 = A + sc_head;
                auto g_n_embd_ct2 = g.n_embd;
                auto g_hc_ct3 = g.hc;

                cgh.parallel_for<
                    dpct_kernel_name<class mean_streams_kernel_87a22d>>(
                    sycl::nd_range<3>(sycl::range(1, 1, blocks(g.n_embd)) *
                                          sycl::range(1, 1, GM_THREADS),
                                      sycl::range(1, 1, GM_THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        mean_streams_kernel(R, A_sc_head_ct1, g_n_embd_ct2,
                                            g_hc_ct3, 1);
                    });
            });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
                const float *A_sc_head_ct0 = A + sc_head;
                auto w__at_ct1 = w_.at("output_norm.weight");
                auto A_sc_head_ct2 = A + sc_head;
                auto g_n_embd_ct3 = g.n_embd;
                auto g_norm_eps_ct5 = g.norm_eps;

                cgh.parallel_for<
                    dpct_kernel_name<class rms_norm_kernel_268fbb>>(
                    sycl::nd_range<3>(sycl::range(1, 1, GM_THREADS),
                                      sycl::range(1, 1, GM_THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        rms_norm_kernel(A_sc_head_ct0, w__at_ct1, A_sc_head_ct2,
                                        g_n_embd_ct3, 1, g_norm_eps_ct5);
                    });
            });
        }
        GM_CHECK(gm_gemv(ws_map_.at("output.weight"), A + sc_head, nullptr, 1.0f,
                                     A + sc_logits, g.n_vocab, g.n_embd), err);
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}  // namespace maya::core

// ================================ the pack (docs/GLM5-FLASH.md §9) ================================

// the routed half of one MoE layer, on the CPU: x (device) -> host, the selected experts'
// quantized blobs dotted by native_expert, weighted sum uploaded into A + sc_moe
dpct::err0 maya::core::Glm5Model::pack_moe_tail(std::string &err,
                                                const std::vector<int> &ids,
                                                const std::vector<float> &rw,
                                                float *A, int layer) try {
    const auto& g = g_;
    const auto& nl = pack_layers_[(size_t) layer];
    if (nl.layer < 0) {
        err = "pack: layer " + std::to_string(layer) + " has no routed experts";
        return 999;
    }

    { dpct::err0 e_ =
          DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                               .memcpy(host_x_.data(), A + sc_x,
                                       (size_t)g.n_embd * sizeof(float))
                               .wait());
      if (e_ != 0) {
          err = std::string("pack: ") + maya::gpuport::error_name(e_);
          return 999;
      } }

    const void* act[1] = {host_act_.data()};
    float* ff1[1] = {host_ff_.data()};
    float* dn1[1] = {host_dn_.data()};
    const void* hq[1] = {host_hq_.data()};
    std::memset(host_moe_.data(), 0, (size_t) g.n_embd * sizeof(float));
    for (size_t i = 0; i < ids.size(); ++i) {
        const int e = ids[i];
        const Shard& gs = pack_shards_[(size_t) nl.gate_shard];
        const Shard& us = pack_shards_[(size_t) nl.up_shard];
        const Shard& ds = pack_shards_[(size_t) nl.down_shard];
        const uint8_t* gb = gs.base + nl.gate_off + (uint64_t) e * nl.fmt.gu_row * (uint64_t) g.n_ff_exp;
        const uint8_t* ub = us.base + nl.up_off + (uint64_t) e * nl.fmt.gu_row * (uint64_t) g.n_ff_exp;
        const uint8_t* db = ds.base + nl.down_off + (uint64_t) e * nl.fmt.d_row * (uint64_t) g.n_embd;
        maya::kernels::cpu::native_quant_act(nl.fmt, host_x_.data(), host_act_.data());
        maya::kernels::cpu::native_gu_rows_split(nl.fmt, gb, ub, act, 1, ff1, 0, (int) g.n_ff_exp, g.swiglu_exp);
        cb_dump_h("glm_exp" + std::to_string(e) + "-h-" + std::to_string(layer), host_ff_.data(), g.n_ff_exp);
        maya::kernels::cpu::native_quant_h(nl.fmt, host_ff_.data(), host_hq_.data());
        maya::kernels::cpu::native_down_rows_split(nl.fmt, db, hq, 1, dn1, 0, (int) g.n_embd);
        cb_dump_h("glm_exp" + std::to_string(e) + "-dn-" + std::to_string(layer), host_dn_.data(), g.n_embd);
        const float w = rw[i];
        for (int j = 0; j < g.n_embd; ++j) host_moe_[(size_t) j] += w * host_dn_[(size_t) j];
    }
    /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
    { dpct::err0 e_ = DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
          A + sc_moe, host_moe_.data(), (size_t)g.n_embd * sizeof(float)).wait());
      if (e_ != 0) {
          err = std::string("pack: ") + maya::gpuport::error_name(e_);
          return 999;
      } }
    return 0;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---- M2b: the device expert pool -----------------------------------------------

void maya::core::Glm5Model::stage_worker() {
    for (;;) {
        StageJob job;
        {
            std::unique_lock<std::mutex> lk(stage_mu_);
            stage_cv_.wait(lk, [&] { return stage_quit_ || !stage_q_.empty(); });
            if (stage_q_.empty()) return;   // quit with nothing left
            job = stage_q_.back();
            stage_q_.pop_back();
        }
        uint8_t* dst = job.buf;
        for (int i = 0; i < 3; ++i) {
            if (job.len[i]) std::memcpy(dst, job.src[i], (size_t) job.len[i]);
            dst += job.len[i];
        }
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            if (--stage_pending_ == 0) stage_done_cv_.notify_all();
        }
    }
}

void maya::core::Glm5Model::stage_join() {
    std::unique_lock<std::mutex> lk(stage_mu_);
    stage_done_cv_.wait(lk, [&] { return stage_pending_ == 0; });
}

int32_t maya::core::Glm5Model::pool_evict(int cls) {
    // LFU with aging, not plain LRU: the routing traces show a heavy hitter set that recency
    // churns.  The least-used slot goes first, recency breaks ties; every 4096 evictions all
    // counts halve, so the pool tracks a phase change instead of fossilising the warmup.
    // A class evicts only within its own id range (its slots are size-homogeneous).
    const int64_t lo = class_base_[cls], hi = lo + class_slots_[cls];
    int32_t best = (int32_t) lo;
    uint32_t best_count = UINT32_MAX;
    uint64_t best_tick = ~0ull;
    for (int64_t s2 = lo; s2 < hi; ++s2) {
        const uint32_t c = pool_count_[(size_t) s2];
        if (c < best_count || (c == best_count && pool_tick_[(size_t) s2] < best_tick)) {
            best_count = c;
            best_tick = pool_tick_[(size_t) s2];
            best = (int32_t) s2;
        }
    }
    if (++pool_evictions_ % 4096 == 0)
        for (auto& c : pool_count_) c >>= 1;
    const int64_t key = pool_key_of_[(size_t) best];
    if (key >= 0) pool_slot_of_[(size_t) key] = -1;
    pool_key_of_[(size_t) best] = -1;
    return best;
}

void maya::core::Glm5Model::pool_ensure(int layer, const int* ids, int k) {
    const auto& nl = pack_layers_[(size_t) layer];
    const uint64_t gu_bytes = (uint64_t) nl.fmt.gu_row * (uint64_t) g_.n_ff_exp;   // one role
    const uint64_t dn_bytes = (uint64_t) nl.fmt.d_row * (uint64_t) g_.n_embd;
    const Shard& gs = pack_shards_[(size_t) nl.gate_shard];
    const Shard& us = pack_shards_[(size_t) nl.up_shard];
    const Shard& ds = pack_shards_[(size_t) nl.down_shard];
    static const bool stats = getenv("MAYA_GLM_POOL_STATS") != nullptr;
    if (bounce_)   // the staging ring is reused every layer: drain queued miss copies first
        dpct::get_in_order_queue().wait();
    // MAYA_GLM_TRACE=<file>: append "layer expert" per routed expert (the routing distribution
    // study - what a static/staged tier could hold)
    static std::FILE* trace = nullptr;
    static bool trace_init = false;
    if (!trace_init) {
        trace_init = true;
        if (const char* tp = getenv("MAYA_GLM_TRACE")) trace = std::fopen(tp, "w");
    }
    if (trace)
        for (int i = 0; i < k; ++i) std::fprintf(trace, "%d %d\n", layer, ids[i]);
    const int cls = layer_class_[(size_t) layer];
    const size_t cls_stride = class_stride_[cls];
    uint8_t* cls_arena = pool_ + class_off_[cls];
    for (int i = 0; i < k; ++i) {
        const int64_t key = (int64_t) layer * g_.n_expert + ids[i];
        int32_t slot = pool_slot_of_[(size_t) key];
        if (slot < 0) {
            slot = pool_evict(cls);
            pool_slot_of_[(size_t) key] = slot;
            pool_key_of_[(size_t) slot] = key;
            pool_count_[(size_t) slot] = 1;
            uint8_t* dst = cls_arena + (size_t) (slot - class_base_[cls]) * cls_stride;
            if (stage_on_) {
                // stage on a worker in parallel (the NVMe read is the cost; the main thread would
                // serialize it); the DMA is issued after stage_join() at the end of pool_ensure
                StageJob j;
                j.src[0] = gs.base + nl.gate_off + (uint64_t) ids[i] * gu_bytes;
                j.len[0] = gu_bytes;
                j.src[1] = us.base + nl.up_off + (uint64_t) ids[i] * gu_bytes;
                j.len[1] = gu_bytes;
                j.src[2] = ds.base + nl.down_off + (uint64_t) ids[i] * dn_bytes;
                j.len[2] = dn_bytes;
                j.buf = stage_bufs_[(size_t) i];
                {
                    std::lock_guard<std::mutex> lk(stage_mu_);
                    stage_q_.push_back(j);
                    ++stage_pending_;
                    stage_cv_.notify_one();
                }
                staged_dst_[i] = dst;
                staged_len_[i] = 2 * gu_bytes + dn_bytes;
            } else if (bounce_) {
                // pinned staging (MAYA_GLM_BOUNCE=1): CPU into the ring, then one stream-ordered
                // device copy per miss.  Left of the default path after two driver wedges on this
                // host; the ring drains via the sync at the head of every pool_ensure.
                uint8_t* b = bounce_ + (size_t) (bounce_i_++ % 24) * slot_bytes_;
                std::memcpy(b, gs.base + nl.gate_off + (uint64_t) ids[i] * gu_bytes, gu_bytes);
                std::memcpy(b + gu_bytes, us.base + nl.up_off + (uint64_t) ids[i] * gu_bytes, gu_bytes);
                std::memcpy(b + 2 * gu_bytes, ds.base + nl.down_off + (uint64_t) ids[i] * dn_bytes, dn_bytes);
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                dpct::get_in_order_queue().memcpy(
                    dst, b,
                    2 * gu_bytes +
                        dn_bytes).wait(); // glm-dsa B3.7: the blob, not slot_bytes_ (a
                                   // smaller class slot overflowed)
            } else {
                // the verified phase-1 default: three stream-ordered copies out of the mmap'd
                // shards (the roles share a shard but an expert's gate/up rows are not adjacent)
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                dpct::get_in_order_queue().memcpy(
                    dst, gs.base + nl.gate_off + (uint64_t)ids[i] * gu_bytes,
                    gu_bytes).wait();
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                dpct::get_in_order_queue().memcpy(
                    dst + gu_bytes,
                    us.base + nl.up_off + (uint64_t)ids[i] * gu_bytes,
                    gu_bytes).wait();
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                dpct::get_in_order_queue().memcpy(
                    dst + 2 * gu_bytes,
                    ds.base + nl.down_off + (uint64_t)ids[i] * dn_bytes,
                    dn_bytes).wait();
            }
            ++pool_misses_;
        } else {
            ++pool_hits_;
            if (pool_count_[(size_t) slot] < (1u << 20)) ++pool_count_[(size_t) slot];
        }
        pool_tick_[(size_t) slot] = ++pool_clock_;
        plan_host_->ptr[i] = (unsigned long long) (cls_arena + (size_t) (slot - class_base_[cls]) * cls_stride);
        plan_host_->start[i] = i;
        plan_host_->dst[i] = i;
        plan_host_->tok[i] = 0;
    }
    plan_host_->start[k] = k;
    plan_host_->n_groups[0] = k;
    if (stage_on_) {
        // the workers have staged this layer's misses; now one pinned DMA per miss (stream-ordered,
        // so the grouped kernel below reads complete slots)
        stage_join();
        for (int i = 0; i < k; ++i)
            if (staged_len_[(size_t) i]) {
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                dpct::get_in_order_queue().memcpy(
                    staged_dst_[(size_t)i], stage_bufs_[(size_t)i],
                    (size_t)staged_len_[(size_t)i]).wait();
                staged_len_[(size_t) i] = 0;
            }
    }
    if (stats && (pool_hits_ + pool_misses_) % 420 == 0) {
        std::fprintf(stderr, "pool: hits %llu misses %llu (%.1f%%)\n", (unsigned long long) pool_hits_,
                     (unsigned long long) pool_misses_,
                     100.0 * (double) pool_hits_ / (double) (pool_hits_ + pool_misses_));
    }
}

bool maya::core::Glm5Model::pack_moe_tail_device(std::string& err, const std::vector<int>& ids,
                                                   const std::vector<float>& rw, float* A, int layer) {
    const auto& g = g_;
    const auto& nl = pack_layers_[(size_t) layer];
    const auto tp0 = std::chrono::steady_clock::now();
    pool_ensure(layer, ids.data(), (int) ids.size());
    if (timing_)
        t_pool_host_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
#ifndef _WIN32
    // prefetch the router's NEXT-BEST experts: ranks 8..8+R are what the next token likely routes,
    // so posix_fadvise(WILLNEED) streams their shard pages into the OS cache during this token -
    // fire-and-forget, no buffers, and the demand read of token t+1 then faults from RAM instead
    // of the NVMe (MAYA_GLM_PREFETCH=0 disables, MAYA_GLM_PREFETCH_RANKS=N bounds it)
    {
        // MAYA_GLM_PREFETCH=1 opts IN: measured ~6% SLOWER on Mercury (the demand stream already
        // saturates the 2.2 GB/s drive; extra readahead steals from it), kept for machines with a
        // faster SSD where the idle bandwidth exists
        static const bool pf_on = getenv("MAYA_GLM_PREFETCH") != nullptr &&
                                  std::atoi(getenv("MAYA_GLM_PREFETCH")) != 0;
        static const int pf_ranks = getenv("MAYA_GLM_PREFETCH_RANKS") != nullptr
                                        ? std::atoi(getenv("MAYA_GLM_PREFETCH_RANKS"))
                                        : 3;
        if (pf_on && pf_ranks > 0 && !host_probs_b_.empty() && (int) host_probs_b_.size() >= (layer + 1) * g.n_expert) {
            static std::vector<float> lg_host;
            static std::vector<int> order;
            lg_host.resize((size_t) g.n_expert);
            order.resize((size_t) g.n_expert);
            dpct::get_in_order_queue()
                .memcpy(lg_host.data(), A + sc_tmp,
                        (size_t)g.n_expert * sizeof(float))
                .wait();
            for (int e2 = 0; e2 < (int) g.n_expert; ++e2) order[(size_t) e2] = e2;
            const float* bias = host_probs_b_.data() + (size_t) layer * g.n_expert;
            const int top = std::min((int) g.n_expert, (int) g.n_exp_used + pf_ranks);
            std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](int a2, int b2) {
                const float va =
                    1.0f / (1.0f + sycl::exp(-lg_host[(size_t)a2])) + bias[a2];
                const float vb =
                    1.0f / (1.0f + sycl::exp(-lg_host[(size_t)b2])) + bias[b2];
                return va > vb;
            });
            const uint64_t gu_b = (uint64_t) nl.fmt.gu_row * (uint64_t) g.n_ff_exp;
            const uint64_t dn_b = (uint64_t) nl.fmt.d_row * (uint64_t) g.n_embd;
            const Shard& s1 = pack_shards_[(size_t) nl.gate_shard];
            const Shard& s2 = pack_shards_[(size_t) nl.up_shard];
            const Shard& s3 = pack_shards_[(size_t) nl.down_shard];
            for (int r2 = (int) g.n_exp_used; r2 < top; ++r2) {
                const int e2 = order[(size_t) r2];
                if (pool_slot_of_[(size_t) ((int64_t) layer * g.n_expert + e2)] >= 0) continue;  // resident
                if (s1.fd >= 0)
                    posix_fadvise(s1.fd, (off_t) (nl.gate_off + (uint64_t) e2 * gu_b), (off_t) gu_b,
                                  POSIX_FADV_WILLNEED);
                if (s2.fd >= 0)
                    posix_fadvise(s2.fd, (off_t) (nl.up_off + (uint64_t) e2 * gu_b), (off_t) gu_b,
                                  POSIX_FADV_WILLNEED);
                if (s3.fd >= 0)
                    posix_fadvise(s3.fd, (off_t) (nl.down_off + (uint64_t) e2 * dn_b), (off_t) dn_b,
                                  POSIX_FADV_WILLNEED);
            }
        }
    }
#endif
    maya::kernels::quantize_q8_1_rows(A + sc_x, 1, g.n_embd, dev_xq_, nullptr);
    const maya::kernels::NativeExpertLayout L = maya::kernels::native_expert_layout(
        nl.fmt.gu_type, nl.fmt.d_type, g.n_embd, g.n_ff_exp);
    if (!maya::kernels::native_expert_grouped(L, (const unsigned long long*) (plan_dev_ + offsetof(DevPlan, ptr)),
                                                (const int32_t*) (plan_dev_ + offsetof(DevPlan, start)),
                                                (const int32_t*) (plan_dev_ + offsetof(DevPlan, n_groups)),
                                                (const int32_t*) (plan_dev_ + offsetof(DevPlan, dst)),
                                                (const int32_t*) (plan_dev_ + offsetof(DevPlan, tok)),
                                                (int64_t) ids.size(), (int64_t) ids.size(), dev_xq_, dev_scratch_,
                                                dev_hit_out_, nullptr, g.swiglu_exp)) {   // glm-dsa B3.5: no std::exit
        err = "pack: layer " + std::to_string(layer) + ": no device expert kernel for gate/up type " +
              std::to_string(nl.fmt.gu_type) + ", down type " + std::to_string(nl.fmt.d_type) +
              " (MAYA_GLM_CPU_EXPERTS=1 runs the experts on the CPU)";
        return false;
    }
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
    /* DPCT1001: The statement could not be removed. */
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    { dpct::err0 e_ = 0; if (e_ != 0) {
        err = std::string("pack: ") + maya::gpuport::error_name(e_);
        return false;
    } }
    GM_CHECK(DPCT_CHECK_ERROR(
                 dpct::get_in_order_queue()
                     .memset(A + sc_moe, 0, (size_t)g.n_embd * sizeof(float))
                     .wait()),
             err);
    for (int i = 0; i < (int) ids.size(); ++i)
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        dpct::get_in_order_queue().submit([&](sycl::handler &cgh) {
            auto A_sc_moe_ct0 = A + sc_moe;
            auto rw_size_t_i_ct1 = rw[(size_t)i];
            const float *dev_hit_out__size_t_i_g_n_embd_ct2 =
                dev_hit_out_ + (size_t)i * g.n_embd;
            auto g_n_embd_ct3 = g.n_embd;

            cgh.parallel_for<
                dpct_kernel_name<class maya_core_axpy_kernel_280821>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks(g.n_embd)) *
                                      sycl::range(1, 1, GM_THREADS),
                                  sycl::range(1, 1, GM_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    maya::core::axpy_kernel(A_sc_moe_ct0, rw_size_t_i_ct1,
                                            dev_hit_out__size_t_i_g_n_embd_ct2,
                                            g_n_embd_ct3);
                });
        });
    }
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
    /* DPCT1001: The statement could not be removed. */
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    { dpct::err0 e_ = 0; if (e_ != 0) {
        err = std::string("pack: ") + maya::gpuport::error_name(e_);
        return false;
    } }
    return true;
}

// ================================ the pack (docs/GLM5-FLASH.md §9) ================================

static bool pack_shard_mmap(const std::string& path, maya::core::Glm5Model::Shard& s, uint64_t data_start,
                            std::string& err) {
#ifdef _WIN32
    // the same as below with Windows' calls: a read-only view of the whole shard, and a second, unbuffered handle
    // (FILE_FLAG_NO_BUFFERING, Windows' O_DIRECT) for the fast path's expert reads.  That one is OVERLAPPED: Windows
    // runs the reads of a synchronous handle one at a time, and the fast path reads from many threads at once
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "pack: open failed for " + path;
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz)) {
        CloseHandle(h);
        err = "pack: the size of " + path + " is unknown";
        return false;
    }
    s.size = (uint64_t) sz.QuadPart;
    HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    void* v = m ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (m) CloseHandle(m);   // the view keeps the mapping
    CloseHandle(h);
    if (v == nullptr) {
        err = "pack: mapping failed for " + path;
        return false;
    }
    s.base = (uint8_t*) v;
    s.path = path;
    s.data_start = data_start;
    HANDLE hd = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    s.h_direct = hd == INVALID_HANDLE_VALUE ? nullptr : (void*) hd;
    return true;
#else
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "pack: open failed for " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        err = "pack: fstat failed for " + path;
        return false;
    }
    s.size = (uint64_t) st.st_size;
    void* m = mmap(nullptr, s.size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
        close(fd);
        err = "pack: mmap failed for " + path;
        return false;
    }
    s.base = (uint8_t*) m;
    s.path = path;
    s.data_start = data_start;
    s.fd = fd;   // kept open: the prefetch fadvises its ranges (the mapping itself does not need it)
    // the fast path reads experts with O_DIRECT (no page cache: on a host whose RAM is mostly the pinned
    // expert tier, buffered reads pushed the system into swap); absent where the filesystem refuses it
    s.fd_direct = open(path.c_str(), O_RDONLY | O_DIRECT);
    return true;
#endif
}

// Windows: while a file has a mapped view, every unbuffered read of it takes NTFS's cache-coherency path - the
// decode's expert reads ran 3x as long (an expert in 24 parallel reads: 5.4 ms with the shards mapped, 1.8 ms
// without; RTX 5090 Laptop, Intel RST RAID 0 of two NVMe drives, Maya-S24).  Once the load is done the fast path
// reads the shards through h_direct only, and token_embd through pack_emb_src_: the table moves to the heap
// (~0.7 GB for GLM-5.3-Flash's Q8_0 rows) and the views go.  Kept when a shard has no unbuffered handle (its reads
// fall back to the view) or with MAYA_GLM_KEEP_MAP=1.
void maya::core::Glm5Model::pack_release_views() {
#ifdef _WIN32
    const char* km = getenv("MAYA_GLM_KEEP_MAP");
    if (km != nullptr && std::atoi(km) != 0) return;
    for (const Shard& s : pack_shards_)
        if (s.base != nullptr && s.h_direct == nullptr) return;
    for (const Shard& s : pack_shards_)
        if (pack_emb_src_ != nullptr && pack_emb_src_ >= s.base && pack_emb_src_ < s.base + s.size) {
            const size_t bytes = (size_t) g_.n_vocab * ggml_row_size((ggml_type) pack_emb_type_, g_.n_embd);
            pack_emb_copy_.assign(pack_emb_src_, pack_emb_src_ + bytes);
            pack_emb_src_ = pack_emb_copy_.data();
            break;
        }
    for (Shard& s : pack_shards_)
        if (s.base != nullptr) {
            UnmapViewOfFile(s.base);
            s.base = nullptr;
        }
#else
    // Linux (#1182): the load's reads left every page of the shards mapped, and they stay charged to the process's
    // memory cgroup for the engine's life (13 GiB for the full GLM-5.3).  The fast path reads experts with pread
    // (fd_direct, else fd), so the mappings go as on Windows; token_embd moves to the heap first.
    const char* km = getenv("MAYA_GLM_KEEP_MAP");
    if (km != nullptr && std::atoi(km) != 0) return;
    for (const Shard& s : pack_shards_)
        if (s.base != nullptr && s.fd < 0) return;
    for (const Shard& s : pack_shards_)
        if (s.base != nullptr && pack_emb_src_ != nullptr && pack_emb_src_ >= s.base && pack_emb_src_ < s.base + s.size) {
            const size_t bytes = (size_t) g_.n_vocab * ggml_row_size((ggml_type) pack_emb_type_, g_.n_embd);
            pack_emb_copy_.assign(pack_emb_src_, pack_emb_src_ + bytes);
            pack_emb_src_ = pack_emb_copy_.data();
            break;
        }
    for (Shard& s : pack_shards_)
        if (s.base != nullptr) {
            munmap((void*) s.base, (size_t) s.size);
            s.base = nullptr;
        }
#endif
}

bool maya::core::Glm5Model::load_pack(const std::string &pack_dir,
                                      int64_t max_ctx, std::string &err,
                                      int dev, int l0, int l1) try {
    dev_ = dev;
    pack_dir_ = pack_dir;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    (void) maya::kernels::glm_v100::is_sm70_device(dev_);
    // 1. the shard names come from native_experts.txt's header; the shards sit NEXT TO the pack
    std::vector<std::string> shard_names;
    if (!pack_shard_names(pack_dir, shard_names, err)) return false;
    const std::string dir2 = pack_dir + "/..";   // the shards live beside the pack directory
    maya::GgufFile gguf(dir2 + "/" + shard_names[0]);
    if (!Glm5Geometry::from_gguf(gguf, g_, err)) return false;
    max_ctx_ = max_ctx;
    l0_ = l0;
    l1_ = l1 > 0 ? l1 : g_.n_layers;
    if (l0_ < 0 || l1_ > g_.n_layers || l1_ <= l0_) {
        err = "pack: bad layer range [" + std::to_string(l0_) + ", " + std::to_string(l1_) + ")";
        return false;
    }
    // the layer split: this instance carries only ITS layers' rows (token_embd lives on the first
    // half, the head's tensors on the last); every per-layer array stays indexed by the ABSOLUTE
    // layer id, so all offsets and kernels are unchanged
    const auto row_in_range = [&](const std::string& n) {
        if (n.rfind("blk.", 0) == 0) {
            const int il = std::atoi(n.c_str() + 4);
            return il >= l0_ && il < l1_;
        }
        if (n == "token_embd.weight") return l0_ == 0;
        if (n == "output.weight" || n == "output_norm.weight") return l1_ == g_.n_layers && tp_cut(n).mode != 3;
        return true;
    };

    // 2. mmap the shards AND keep their GGUF directories alive: unsloth's shard 1 carries only
    //    metadata - the tensor directories live in shards 2/3, so lookups must scan them all
    std::vector<std::unique_ptr<maya::GgufFile>> gfs;
    for (const auto& n : shard_names) {
        gfs.emplace_back(new maya::GgufFile(dir2 + "/" + n));
        Shard s;
        if (!pack_shard_mmap(dir2 + "/" + n, s, gfs.back()->data_start(), err)) return false;
        pack_shards_.push_back(s);
    }
    const auto find_tensor = [&](const std::string& name) -> const maya::TensorInfo* {
        for (const auto& gf : gfs) {
            const maya::TensorInfo* t = gf->find(name);
            if (t) return t;
        }
        return nullptr;
    };
    const auto find_shard_of = [&](const std::string& name) -> int {
#pragma unroll
        for (size_t i = 0; i < gfs.size(); ++i)
            if (gfs[i]->find(name)) return (int) i;
        return -1;
    };
    const auto shard_by_name = [&](const std::string& n) -> int {
#pragma unroll
        for (size_t i = 0; i < shard_names.size(); ++i)
            if (shard_names[i] == n) return (int) i;
        return -1;
    };
    if (!glm_geometry_check(g_, find_tensor, l0_, l1_, err)) return false;   // glm-dsa B1.4: shapes before use
    glmd::mmq_pad_enable(g_.arch == GlmArch::GlmDsa);   // glm-dsa B15.2: the MMQ tail pad (off: Maya's buffers)

    // 3. native_experts.txt: per MoE layer, the expert types and blob offsets
    pack_layers_.assign((size_t) g_.n_layers, NativeLayer{});
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        while (std::getline(ne, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int layer = -1, gu = -1, dty = -1;
            uint64_t off = 0, blob = 0, go = 0, uo = 0, dof = 0;
            ss >> layer >> gu >> dty >> off >> blob >> go >> uo >> dof;
            std::vector<std::string> names;
            std::string w;
            while (ss >> w) names.push_back(w);
            if (layer < 0 || layer >= g_.n_layers) continue;
            NativeLayer nl;
            nl.layer = layer;
            if (!maya::kernels::cpu::native_fmt(gu, dty, g_.n_embd, g_.n_ff_exp, nl.fmt, err)) return false;
            nl.gate_off = go;
            nl.up_off = uo;
            nl.down_off = dof;
            if (names.empty()) {   // v3: a row without a shard lies in shard 1 (the --gguf file)
                nl.gate_shard = nl.up_shard = nl.down_shard = 0;
            } else if (names.size() == 1) {
                const int si = shard_by_name(names[0]);
                if (si < 0) {
                    err = "pack: unknown shard " + names[0];
                    return false;
                }
                nl.gate_shard = nl.up_shard = nl.down_shard = si;
            } else if (names.size() == 3) {   // v4 straddle row
                nl.gate_shard = names[0].empty() ? 0 : shard_by_name(names[0]);
                nl.up_shard = names[1].empty() ? 0 : shard_by_name(names[1]);
                nl.down_shard = names[2].empty() ? 0 : shard_by_name(names[2]);
                if (nl.gate_shard < 0 || nl.up_shard < 0 || nl.down_shard < 0) {
                    err = "pack: unknown shard name in native_experts row " + std::to_string(layer);
                    return false;
                }
            } else {
                err = "pack: native_experts row " + std::to_string(layer) + " has " +
                      std::to_string(names.size()) + " shard fields";
                return false;
            }
            // fail-closed: every row offset must match the shard directories exactly.  (The
            // v4 packer once computed down_off with the gate role's data_start; the 7616-byte
            // drift dequanted layer 25's experts into NaN - silent at load, fatal at run.)
            const char* role_tn[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
            const int role_sh[3] = {nl.gate_shard, nl.up_shard, nl.down_shard};
            const uint64_t role_of[3] = {nl.gate_off, nl.up_off, nl.down_off};
            const int role_ty[3] = {gu, gu, dty};   // gate and up share one type; down is its own
            for (int ri = 0; ri < 3; ++ri) {
                const std::string rn = "blk." + std::to_string(layer) + "." + role_tn[ri];
                const maya::TensorInfo* ti = gfs[(size_t) role_sh[ri]]->find(rn);
                if (ti == nullptr || (int) ti->type != role_ty[ri] ||
                    (uint64_t) gfs[(size_t) role_sh[ri]]->data_start() + ti->offset != role_of[ri]) {
                    err = "pack: native_experts row " + std::to_string(layer) +
                          " disagrees with the shard directory (" + rn + "; row " +
                          std::to_string(role_of[ri]) + " type " + std::to_string(role_ty[ri]) + " vs " +
                          (ti ? "dir " + std::to_string((uint64_t) gfs[(size_t) role_sh[ri]]->data_start() +
                                                          ti->offset) + " type " + std::to_string((int) ti->type)
                              : "NOT FOUND") + ")";
                    return false;
                }
            }
            pack_layers_[(size_t) layer] = std::move(nl);
        }
    }

    if (!glm_forward_available(g_, err)) return false;   // glm-dsa: glm-dsa stops here until its forward exists
    // 3b. an EXL3 pack (tools/exl3_pack.py's exl3.txt): the model's safetensors join the shards after the GGUF; each
    //     routed expert is nine pieces in them (gate, up, down x trellis, suh, svh), assembled into the usual
    //     [gate | up | down] blob as it is read; the matrices are index rows of kind x, uploaded below
    namespace x3 = maya::kernels::exl3;
    Exl3Table xt;
    {
        std::string xe;
        if (exl3_table(pack_dir, xt, xe, g_.n_expert)) {
            if (!glm_exl3_ok(g_.arch, err)) return false;   // glm-dsa W10: EXL3 serves GLM-5.3-Flash only
            exl3_ = true;
            exl3_shard0_ = (int) pack_shards_.size();
            for (const auto& fn : xt.files) {
                Shard s;
                if (!pack_shard_mmap(dir2 + "/" + fn, s, 0, err)) return false;
                pack_shards_.push_back(s);
            }
            for (auto& kv : xt.layers) {
                const int il = kv.first;
                const Exl3Table::Layer& X = kv.second;
                if (il < 0 || il >= g_.n_layers) continue;
                if (X.k[0] != g_.n_embd || X.n[0] != g_.n_ff_exp || X.k[2] != g_.n_ff_exp || X.n[2] != g_.n_embd) {
                    err = "pack: exl3.txt layer " + std::to_string(il) + "'s expert shapes disagree with the geometry";
                    return false;
                }
                NativeLayer nl;
                nl.layer = il;
                nl.fmt.gu_type = nl.fmt.d_type = x3::kTypeEXL3;
                nl.x_cb = X.cb;
                for (int r = 0; r < 3; ++r) {
                    nl.x_k2[r] = X.k2[r];
                    nl.x_k[r] = X.k[r];
                    nl.x_n[r] = X.n[r];
                }
                nl.x_off = X.off;
                nl.x_shard.resize(X.file.size());
                for (size_t i = 0; i < X.file.size(); ++i) {
                    nl.x_shard[i] = exl3_shard0_ + X.file[i];
                    const int r = (int) (i % 9) / 3, j = (int) (i % 3);
                    if (X.off[i] + nl.x_piece(r, j) > pack_shards_[(size_t) nl.x_shard[i]].size) {
                        err = "pack: exl3.txt layer " + std::to_string(il) + " expert " + std::to_string(i / 9) +
                              " lies past the end of " + xt.files[(size_t) X.file[i]];
                        return false;
                    }
                }
                pack_layers_[(size_t) il] = std::move(nl);
            }
            std::fprintf(stderr, "glm pack: CUDA%d EXL3: %zu safetensors, %zu matrices, %zu expert layers\n", dev_,
                         xt.files.size(), xt.mats.size(), xt.layers.size());
        } else if (!xe.empty()) {
            err = "pack: " + xe;
            return false;
        }
    }

    // 4. the dense tensors: dequantize everything into the F32 device arena.  F32 rows come
    //    straight out of dense.bin; every other kind (BF16 rows and the natively-served
    //    quantized rows) is resolved through the GGUF shards and dequantized by ggml's traits.
    struct Row {
        std::string name, kind;
        uint64_t offset = 0, bytes = 0;
    };
    std::vector<Row> rows;
    {
        std::ifstream ix(pack_dir + "/index.txt");
        std::string line;
        while (std::getline(ix, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            Row r;
            std::string f;
            ss >> r.name >> f >> r.kind >> r.offset >> r.bytes;   // name served kind offset bytes ...
            row_kind_[r.name] = r.kind;
            rows.push_back(r);
        }
    }
    // dequant-at-load ONLY for the small tensors; everything the device MMVQ serves stays
    // quantized in VRAM (glm5-next's dense side is ~30B params - 129.8 GiB in F32, never fits)
    // token_embd stays QUANTIZED too (Q4_K, 0.36 GB instead of 2.54 GB F32): step() dequantizes
    // the one row it needs per token from the host mapping (pack_emb_*), and the 2.2 GB go to
    // the expert pool instead
    const auto dequant_at_load = [&](const std::string& name) {
        return row_kind_[name] != "0" || name == "attn_k_b.weight" || name == "attn_v_b.weight";
    };
    // the fast path keeps the pack's BIG BF16 rows as BF16 on the device (dense.bin stores them BF16,
    // so this is lossless; F32 expansion doubled their bytes and their read time) and does not upload
    // token_embd at all (the embedding row is dequantized on the host from the shard mapping)
    fast_mode_ = getenv("MAYA_GLM_SLOW") == nullptr;
    if (exl3_ && !fast_mode_) {
        err = "pack: an EXL3 model runs on the fast path only (unset MAYA_GLM_SLOW)";
        return false;
    }
    const auto keep16 = [&](const Row& r, const maya::TensorInfo* t) {
        return (fast_mode_ || g_.arch == GlmArch::GlmDsa) && r.kind == "4" && t->elements() >= 65536;   // glm-dsa B3.5
    };
    const auto skip_upload = [&](const Row& r) { return fast_mode_ && r.name == "token_embd.weight"; };
    // tensor parallel (glm_tp.cu): a tensor's shape on this member - its rows are its last dimension (a 1-D tensor is
    // one row), and the cut keeps rows [a0, a1) or columns [a0, a1) of every row
    const auto tp_shape = [&](const std::string& name, const maya::TensorInfo* t, maya::TensorInfo& out) -> TpCut {
        const TpCut c = tp_cut(name);
        out = *t;
        if (c.mode == 1 || c.mode == 2) {
            const uint64_t rows = t->shape.size() >= 2 ? t->shape.back() : 1, ne0 = t->elements() / rows;
            out.shape = {c.mode == 2 ? (uint64_t) (c.a1 - c.a0) : ne0, c.mode == 1 ? (uint64_t) (c.a1 - c.a0) : rows};
        }
        return c;
    };
    // ... and the copy of that share: src holds the whole tensor (rows of ne0 elements in blocks of bw elements of bb
    // bytes), dst gets the member's rows, or every row's columns, back to back
    const auto tp_copy = [](const TpCut& c, const uint8_t* src, const maya::TensorInfo* t, int64_t bw, size_t bb,
                            uint8_t* dst) {
        const uint64_t rows = t->shape.size() >= 2 ? t->shape.back() : 1, ne0 = t->elements() / rows;
        const size_t row_b = (size_t) (ne0 / (uint64_t) bw) * bb;
        if (c.mode == 1) {
            std::memcpy(dst, src + (size_t) c.a0 * row_b, (size_t) (c.a1 - c.a0) * row_b);
            return;
        }
        const size_t o = (size_t) (c.a0 / bw) * bb, n = (size_t) ((c.a1 - c.a0) / bw) * bb;
#pragma unroll
        for (uint64_t r = 0; r < rows; ++r)
            std::memcpy(dst + r * n, src + r * row_b + o, n);
    };
    uint64_t bytes = 0;
    std::map<std::string, uint64_t> by_kind;   // MAYA_GLM_TIMING: the dense weights' VRAM by kind and storage
    const auto kind_of = [](const std::string& n) -> std::string {
        if (n == "output.weight") return "output head";
        if (n.find("_shexp") != std::string::npos) return "shared experts";
        if (n.find("ffn_gate_inp") != std::string::npos) return "routers";
        if (n.find("attn_k_b") != std::string::npos || n.find("attn_v_b") != std::string::npos) return "mla k_b/v_b";
        if (n.find("attn_q_a") != std::string::npos || n.find("attn_q_b") != std::string::npos ||
            n.find("attn_kv_a") != std::string::npos) return "mla q/kv";
        if (n.find("indexer") != std::string::npos || n.find("idx") != std::string::npos) return "dsa indexer";
        if (n.find("attn_q.") != std::string::npos || n.find("attn_k.") != std::string::npos ||
            n.find("attn_v.") != std::string::npos) return "kda q/k/v";
        if (n.find("attn_output") != std::string::npos) return "attn output";
        if (n.find("ssm_") != std::string::npos) return "kda small";
        if (n.find("hc_") != std::string::npos) return "mhc";
        if (n.find("ffn_") != std::string::npos) return "dense ffn";
        if (n.find("norm") != std::string::npos) return "norms";
        return "other";
    };
    for (const auto& r : rows) {
        if (!row_in_range(r.name)) continue;   // the other half's rows live on the other device
        if (r.kind == "x") {   // an EXL3 matrix (exl3.txt)
            const auto xm = xt.mats.find(r.name);
            if (xm == xt.mats.end()) {
                err = "pack: EXL3 row " + r.name + " is not in exl3.txt";
                return false;
            }
            bytes += xm->second.vram();
            by_kind[kind_of(r.name.substr(r.name.find('.', 4) + 1)) + " exl3"] += xm->second.vram();
            continue;
        }
        const maya::TensorInfo* t = find_tensor(r.name);
        if (!t) {
            err = "pack: tensor " + r.name + " is in index.txt but in no shard";
            return false;
        }
        if (skip_upload(r)) continue;
        std::string how;
        maya::TensorInfo tcut;   // tensor parallel: this member's share of it (the whole tensor otherwise)
        (void) tp_shape(r.name, t, tcut);
        const uint64_t b = pack_row_vram(r.name, r.kind, &tcut, fast_mode_, &how, g_.arch == GlmArch::GlmDsa);
        bytes += b;
        by_kind[kind_of(r.name.substr(r.name.find('.', 4) + 1)) + how] += b;
    }
    if (getenv("MAYA_GLM_TIMING") != nullptr) {
        std::vector<std::pair<uint64_t, std::string>> v;
        for (auto& kv : by_kind) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        std::string s;
        for (auto& e : v) s += " | " + e.second + " " + std::to_string((int) (e.first >> 20)) + " MB";
        std::fprintf(stderr, "glm pack: CUDA%d dense weights %.2f GB:%s\n", dev_, (double) bytes / 1073741824.0, s.c_str());
    }
    // the head split's helper: its copy of the head's columns [head_c0_, n_vocab), then the rows its picks use
    const auto al = [](uint64_t b) { return (b + 255u) & ~(uint64_t) 255u; };
    if (head_half_ && !exl3_) {
        // a native pack's head split (opt-in: MAYA_GLM_HEAD_SPLIT set, where EXL3's is on by default): the head must
        // be a raw MMVQ-served quant (its vocab rows are whole, unmodified GGUF block-rows, so the helper takes rows
        // [c0, V) straight out of the shard); a dequantized or cut head: no split, the last part's pick reads the
        // whole head, as before.  An explicit ask that cannot be honored says so - the boot log then proves which arm
        const char* hs_env = getenv("MAYA_GLM_HEAD_SPLIT");
        const maya::TensorInfo* hm = find_tensor("output.weight");
        maya::TensorInfo htc;
        TpCut hcut{};
        if (hm != nullptr) hcut = tp_shape("output.weight", hm, htc), hm = &htc;
        if (hs_env == nullptr || std::atoi(hs_env) == 0 || hm == nullptr || dequant_at_load("output.weight") ||
            hcut.mode != 0 || !maya::kernels::native_mmvq_supported((int) hm->type) || hm->shape.size() != 2 ||
            hm->shape[0] != (uint64_t) g_.n_embd || hm->shape[1] < 256) {
            if (hs_env != nullptr && std::atoi(hs_env) != 0) {
                std::string why = "absent from the shards";
                if (hm != nullptr) {
                    why = dequant_at_load("output.weight") ? "dequantized at load"
                          : hcut.mode != 0             ? "cut by tensor parallel"
                          : !maya::kernels::native_mmvq_supported((int) hm->type) ? "not an MMVQ-served quant"
                          : hm->shape.size() != 2 || hm->shape[0] != (uint64_t) g_.n_embd || hm->shape[1] < 256
                              ? "not the canonical raw 4096-wide head"
                              : "?";
                    why += " (type " + std::to_string((int) hm->type) + ")";
                }
                std::fprintf(stderr, "glm split: no head split - MAYA_GLM_HEAD_SPLIT set, the head is %s\n",
                             why.c_str());
            }
            head_half_ = false;
        } else {
            head_c0_ = (int) (hm->shape[1] / 2 / 128 * 128);
            const uint64_t nc = (uint64_t) hm->shape[1] - head_c0_;
            const uint64_t row_b =
                maya::kernels::native_mmvq_weight_bytes((int) hm->type, (int) hm->shape[0], 1);
            bytes += al(row_b * nc) + al((uint64_t) kPipeSlots * g_.n_embd * 4) + al((uint64_t) kPipeSlots * nc * 4) +
                     al(kPipeSlots * 8) +
                     // a draft's head rows (GlmDflash::split_head)
                     al((uint64_t) kWinMax * g_.n_embd * 4) + al((uint64_t) kWinMax * nc * 4) + al(kHdCandBytes) +
                     al(4);
        }
    }
    // (EXL3 without its head in the table: no split; the native block above took care of its own bail)
    if (head_half_ && exl3_ && xt.mats.count("output.weight") == 0) head_half_ = false;
    if (head_half_ && exl3_) {
        const Exl3Table::Mat& hm = xt.mats.at("output.weight");
        head_c0_ = hm.n / 2 / 128 * 128;
        const uint64_t nc = (uint64_t) (hm.n - head_c0_);
        bytes += al((uint64_t) hm.k * nc * hm.k2 / 16) + al(2 * (uint64_t) hm.k) + al(2 * nc) +
                 al((uint64_t) kPipeSlots * g_.n_embd * 4) + al((uint64_t) kPipeSlots * nc * 4) + al(kPipeSlots * 8) +
                 // a draft's head rows (GlmDflash::split_head)
                 al((uint64_t) kWinMax * g_.n_embd * 4) + al((uint64_t) kWinMax * nc * 4) + al(kHdCandBytes) + al(4);
    }
    {
        dpct::err0 e_ =
            DPCT_CHECK_ERROR(w_arena_ = (float *)sycl::malloc_device(
                                 bytes, dpct::get_in_order_queue()));
        /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
        if (e_ != 0) {
            // (#1169: say plainly that this GPU's memory is what ran out - the model's dense weights, which always go to
            // VRAM - and by how much, not only the CUDA error)
            /* DPCT1001: The statement could not be removed. */
            w_arena_ = nullptr;
            /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
            (void)0;
            size_t fr = 0, tot = 0;
            /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
            const bool have =
                DPCT_CHECK_ERROR(
                    dpct::get_current_device().get_memory_info(fr, tot)) == 0;
            char b[320];
            if (e_ == 2 && have)
                std::snprintf(b, sizeof b, "pack: out of memory: CUDA%d cannot hold this model's dense weights (%.2f GB "
                              "needed, %.2f GB of its %.2f GB free) - they always go to the GPU, so this model needs a "
                              "GPU with more memory free, or more GPUs", dev_, (double) bytes / 1073741824.0,
                              (double) fr / 1073741824.0, (double) tot / 1073741824.0);
            else
                /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
                std::snprintf(
                    b, sizeof b,
                    "pack: %s (CUDA%d, the model's dense weights: %.2f GB)",
                    maya::gpuport::error_name(e_), dev_,
                    (double)bytes / 1073741824.0);
            err = b;
            return false;
        }
    }
    w_arena_bytes_ = bytes;
    std::ifstream dense(pack_dir + "/dense.bin", std::ios::binary);
    if (!dense) {
        err = "pack: cannot open dense.bin";
        return false;
    }
    uint64_t at = 0;
    std::vector<float> host;
    std::vector<uint8_t> raw;
    for (const auto& r : rows) {
        if (!row_in_range(r.name)) continue;   // the other half's rows live on the other device
        if (r.kind == "x") {
            // the trellis, suh and svh straight from the safetensors mapping, each 256-aligned in the arena
            const Exl3Table::Mat& m = xt.mats.at(r.name);
            const Shard& sh = pack_shards_[(size_t) (exl3_shard0_ + m.file)];
            const uint64_t nb[3] = {m.tr_bytes(), 2 * (uint64_t) m.k, 2 * (uint64_t) m.n};
            const uint64_t src[3] = {m.tr, m.suh, m.svh};
            uint8_t* dst[3] = {nullptr, nullptr, nullptr};
            for (int j = 0; j < 3; ++j) {
                if (src[j] + nb[j] > sh.size) {
                    err = "pack: EXL3 " + r.name + " lies past the end of " + xt.files[(size_t) m.file];
                    return false;
                }
                dst[j] = (uint8_t*) w_arena_ + at;
                /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
                /* DPCT1001: The statement could not be removed. */
                /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
                { dpct::err0 e_ = DPCT_CHECK_ERROR(
                      dpct::get_in_order_queue()
                          .memcpy(dst[j], sh.base + src[j], (size_t)nb[j])
                          .wait());
                  if (e_ != 0) {
                      err = std::string("pack: ") +
                            maya::gpuport::error_name(e_);
                      return false;
                  } }
                at += (nb[j] + 255u) & ~(uint64_t) 255u;
            }
            x3::Mat M;
            M.trellis = (const uint32_t*) dst[0];
            M.suh = (const uint16_t*) dst[1];
            M.svh = (const uint16_t*) dst[2];
            M.k = m.k;
            M.n = m.n;
            M.k2 = m.k2;
            M.cb = m.cb;
            if (!x3::supported(M)) {
                err = "pack: EXL3 " + r.name + " (k " + std::to_string(m.k) + " n " + std::to_string(m.n) + " K " +
                      exl3_k_name(m.k2) + " cb " + std::to_string(m.cb) + ") is not covered by the kernels";
                return false;
            }
            const x3::Mat& slot = exl3_mats_[r.name] = M;
            ws_map_[r.name] = maya::core::WSlot{nullptr, x3::kTypeEXL3, &slot, m.k, m.n};
            // the fused KDA projection: q, k and v are its column thirds (tools/exl3_pack.py keeps llama.cpp's order)
            const std::string fused = "attn_qkv.weight";
            if (r.name.size() > fused.size() && r.name.compare(r.name.size() - fused.size(), fused.size(), fused) == 0) {
                const std::string P = r.name.substr(0, r.name.size() - fused.size());
                const int third = m.n / 3;
                const char* part[3] = {"attn_q.weight", "attn_k.weight", "attn_v.weight"};
                for (int i = 0; i < 3; ++i) {
                    const x3::Mat& v = exl3_mats_[P + part[i]] = x3::view(M, i * third, third);
                    ws_map_[P + part[i]] = maya::core::WSlot{nullptr, x3::kTypeEXL3, &v, m.k, third};
                }
            }
            continue;
        }
        const maya::TensorInfo* t = find_tensor(r.name);
        if (skip_upload(r)) {
            const int si = find_shard_of(r.name);
            const maya::TensorInfo* ti = si >= 0 ? gfs[(size_t) si]->find(r.name) : nullptr;
            if (ti == nullptr) {
                err = "pack: token_embd not found in any shard";
                return false;
            }
            pack_emb_src_ = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            pack_emb_type_ = (int) ti->type;
            continue;
        }
        if (keep16(r, t)) {
            if (r.bytes != (uint64_t) t->elements() * 2) {
                err = "pack: BF16 row " + r.name + " has " + std::to_string(r.bytes) + " bytes";
                return false;
            }
            raw.resize((size_t) r.bytes);
            dense.seekg((long long) r.offset);
            dense.read((char*) raw.data(), (long long) r.bytes);
            if (!dense) {
                err = "pack: short read on dense.bin for " + r.name;
                return false;
            }
            maya::TensorInfo tc;
            if (const TpCut c = tp_shape(r.name, t, tc); c.mode == 1 || c.mode == 2) {   // tensor parallel: the share
                std::vector<uint8_t> cut((size_t) tc.elements() * 2);
                tp_copy(c, raw.data(), t, 1, 2, cut.data());
                raw.swap(cut);
            }
            /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
            /* DPCT1001: The statement could not be removed. */
            /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
            { dpct::err0 e_ = DPCT_CHECK_ERROR(
                  dpct::get_in_order_queue()
                      .memcpy((uint8_t *)w_arena_ + at, raw.data(), raw.size())
                      .wait());
              if (e_ != 0) {
                  err =
                      std::string("pack: ") + maya::gpuport::error_name(e_);
                  return false;
              } }
            w16_[r.name] = (const uint16_t*) ((uint8_t*) w_arena_ + at);
            at += ((uint64_t) raw.size() + 255u) & ~(uint64_t) 255u;
            continue;
        }
        if (!dequant_at_load(r.name)) {
            // quantized rows: upload the raw GGUF bytes and serve them by device MMVQ
            const int si = find_shard_of(r.name);
            if (si < 0) {
                err = "pack: native tensor " + r.name + " not found in any shard";
                return false;
            }
            const maya::TensorInfo* ti0 = gfs[(size_t) si]->find(r.name);
            maya::TensorInfo tcq;   // tensor parallel: this member's share (the whole tensor otherwise)
            const TpCut cq = tp_shape(r.name, ti0, tcq);
            const maya::TensorInfo* ti = &tcq;
            const size_t nbytes = maya::kernels::native_mmvq_weight_bytes(ti->type, (int) ti->shape[0],
                                                                            (int) (ti->elements() / ti->shape[0]));   // glm-dsa B10.7: 3-D native rows
            const uint8_t* src = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            const uint8_t* const whole = src;   // (token_embd's rows: the shard mapping, never a share)
            std::vector<uint8_t> share;
            if (cq.mode == 1 || cq.mode == 2) {
                const ggml_type qt = (ggml_type) ti->type;
                share.assign(nbytes, 0);
                tp_copy(cq, src, ti0, ggml_blck_size(qt), ggml_type_size(qt), share.data());
                src = share.data();
            }
            /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
            /* DPCT1001: The statement could not be removed. */
            /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
            { dpct::err0 e_ = DPCT_CHECK_ERROR(
                  dpct::get_in_order_queue()
                      .memcpy((uint8_t *)w_arena_ + at, src, nbytes)
                      .wait());
              if (e_ != 0) {
                  err =
                      std::string("pack: ") + maya::gpuport::error_name(e_);
                  return false;
              } }
            ws_map_[r.name] = maya::core::WSlot{nullptr, (int) ti->type, (const void*) ((uint8_t*) w_arena_ + at),
                                    (int64_t) ti->shape[0], (int64_t) ti->shape[1]};
            if (r.name == "token_embd.weight") {
                pack_emb_src_ = whole;
                pack_emb_type_ = (int) ti->type;
            }
            at += (nbytes + 255u) & ~(uint64_t) 255u;
            continue;
        }
        const uint64_t n_f32 = (uint64_t) t->elements();
        host.resize((size_t) n_f32);
        if (r.kind == "0") {
            // natively served but dequantized at load (the embedding and the 3-D absorbed
            // projections, which the runner indexes by row)
            const int si = find_shard_of(r.name);
            if (si < 0) {
                err = "pack: native tensor " + r.name + " not found in any shard";
                return false;
            }
            const maya::TensorInfo* ti = gfs[(size_t) si]->find(r.name);
            if (!ti) {
                err = "pack: tensor " + r.name + " missing from shard " + std::to_string(si);
                return false;
            }
            if (ti->elements() != t->elements()) {
                err = "pack: element count mismatch for " + r.name + " (dir " +
                      std::to_string(t->elements()) + " vs shard " + std::to_string(ti->elements()) + ")";
                return false;
            }
            if (!pack_dequant_tensor(*ti, pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() +
                                               ti->offset, host, err)) {
                return false;
            }
        } else if (r.kind == "4") {
            // BF16 rows in dense.bin: expand in place (bf16 bits << 16 = f32 bits)
            raw.resize((size_t) r.bytes);
            dense.seekg((long long) r.offset);
            dense.read((char*) raw.data(), (long long) r.bytes);
            if (!dense) {
                err = "pack: short read on dense.bin for " + r.name;
                return false;
            }
            const uint16_t* src = (const uint16_t*) raw.data();
            uint32_t* dst = (uint32_t*) host.data();
            for (size_t i = 0; i < (size_t) n_f32; ++i) dst[i] = (uint32_t) src[i] << 16;
        } else if (r.kind == "2") {
            dense.seekg((long long) r.offset);
            dense.read((char*) host.data(), (long long) r.bytes);
            if (!dense) {
                err = "pack: short read on dense.bin for " + r.name;
                return false;
            }
        } else {
            err = "pack: unsupported dense kind '" + r.kind + "' for " + r.name;
            return false;
        }
        uint64_t n_up = n_f32;   // tensor parallel: this member's share of the floats
        {
            maya::TensorInfo tc;
            if (const TpCut c = tp_shape(r.name, t, tc); c.mode == 1 || c.mode == 2) {
                std::vector<float> cut((size_t) tc.elements());
                tp_copy(c, (const uint8_t*) host.data(), t, 1, 4, (uint8_t*) cut.data());
                host.swap(cut);
                n_up = (uint64_t) host.size();
            }
        }
        /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
        { dpct::err0 e_ = DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
              (uint8_t *)w_arena_ + at, host.data(), (size_t)n_up * 4).wait());
          if (e_ != 0) {
              err = std::string("pack: ") + maya::gpuport::error_name(e_);
              return false;
          } }
        w_[r.name] = (const float*) ((uint8_t*) w_arena_ + at);
        ws_map_[r.name] = maya::core::WSlot{(const float*) ((uint8_t*) w_arena_ + at), 0, nullptr, 0, 0};
        at += (n_up * 4 + 255u) & ~(uint64_t) 255u;
    }
    if (head_half_ && exl3_) {
        // the helper's half of the head: per 16-row slice the tiles of columns [c0, n) (a 2-D copy out of the
        // safetensors mapping), the input scales whole, the output scales from c0; then its rows
        const Exl3Table::Mat& m = xt.mats.at("output.weight");
        const int c0 = head_c0_, nc = m.n - c0;
        const Shard& sh = pack_shards_[(size_t) (exl3_shard0_ + m.file)];
        const size_t tile_b = (size_t) 16 * m.k2, slice_b = (size_t) (m.n / 16) * tile_b, run_b = (size_t) (nc / 16) * tile_b;
        if (m.tr + slice_b * (m.k / 16) > sh.size || m.svh + 2 * (uint64_t) m.n > sh.size) {
            err = "pack: the head lies past the end of its file";
            return false;
        }
        uint8_t* base = (uint8_t*) w_arena_;
        uint8_t* tr = base + at;
        if (DPCT_CHECK_ERROR(dpct::dpct_memcpy(
                tr, run_b, sh.base + m.tr + (size_t)(c0 / 16) * tile_b, slice_b,
                run_b, (size_t)(m.k / 16), dpct::host_to_device)) != 0) {
            /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
            /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
            err = std::string("pack: the head's half: ") +
                  maya::gpuport::error_name(0);
            return false;
        }
        at += al(run_b * (m.k / 16));
        uint8_t* suh = base + at;
        dpct::get_in_order_queue()
            .memcpy(suh, sh.base + m.suh, 2 * (size_t)m.k)
            .wait();
        at += al(2 * (uint64_t) m.k);
        uint8_t* svh = base + at;
        dpct::get_in_order_queue()
            .memcpy(svh, sh.base + m.svh + 2 * (size_t)c0, 2 * (size_t)nc)
            .wait();
        at += al(2 * (uint64_t) nc);
        hh_x_ = (float*) (base + at);
        at += al((uint64_t) kPipeSlots * g_.n_embd * 4);
        hh_lg_ = (float*) (base + at);
        at += al((uint64_t) kPipeSlots * nc * 4);
        hh_pair_ = (int*) (base + at);
        at += al(kPipeSlots * 8);
        hd_x_ = (float*) (base + at);
        at += al((uint64_t) kWinMax * g_.n_embd * 4);
        hd_lg_ = (float*) (base + at);
        at += al((uint64_t) kWinMax * nc * 4);
        hd_cand_ = base + at;
        at += al(kHdCandBytes);
        hh_skip_d_ = (int*) (base + at);
        at += al(4);
        dpct::get_in_order_queue().memset(hh_skip_d_, 0, 4).wait();
        x3::Mat M;
        M.trellis = (const uint32_t*) tr;
        M.suh = (const uint16_t*) suh;
        M.svh = (const uint16_t*) svh;
        M.k = m.k;
        M.n = nc;
        M.k2 = m.k2;
        M.cb = m.cb;
        const x3::Mat& slot = exl3_mats_["output.weight.hi"] = M;
        ws_map_["output.weight.hi"] = maya::core::WSlot{nullptr, x3::kTypeEXL3, &slot, m.k, nc};
        int lo = 0, hi = 0;
        /* DPCT1026: The call to cudaDeviceGetStreamPriorityRange was removed because SYCL currently does not support get queue priority range. */
        /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
        if (DPCT_CHECK_ERROR(
                hh_s_ = dpct::get_current_device().create_queue(true)) != 0 ||
            /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
            DPCT_CHECK_ERROR(
                hd_s_ = dpct::get_current_device().create_queue(true)) != 0) {
            err = "pack: the head split's stream";
            return false;
        }
        for (int i = 0; i < kPipeSlots; ++i) hh_ev_[i] = new sycl::event();
        std::fprintf(stderr, "glm pack: CUDA%d holds the head's columns [%d, %d) (%.0f MB): a pipelined window's pick "
                             "reads both halves at once\n", dev_, c0, m.n, (double) (run_b * (m.k / 16)) / 1048576.0);
    }
    if (head_half_ && !exl3_) {
        // the helper's half of a native head: the GGUF's whole block-rows [c0, V) straight from the shard (the vocab
        // rows are unmodified row-major blocks), then its pick rows - the EXL3 half's own set, above
        const maya::TensorInfo* hm = find_tensor("output.weight");
        const int c0 = head_c0_, nc = (int) hm->shape[1] - c0;
        const int si = find_shard_of("output.weight");
        const size_t row_b = maya::kernels::native_mmvq_weight_bytes((int) hm->type, (int) hm->shape[0], 1);
        const uint8_t* src =
            pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + hm->offset + (size_t) c0 * row_b;
        uint8_t* base = (uint8_t*) w_arena_;
        uint8_t* hi = base + at;
        /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                hi, src, (size_t)nc * row_b).wait()) != 0) {
            /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
            /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
            err = std::string("pack: the head's half: ") +
                  maya::gpuport::error_name(0);
            return false;
        }
        at += al((uint64_t) nc * row_b);
        hh_x_ = (float*) (base + at);
        at += al((uint64_t) kPipeSlots * g_.n_embd * 4);
        hh_lg_ = (float*) (base + at);
        at += al((uint64_t) kPipeSlots * nc * 4);
        hh_pair_ = (int*) (base + at);
        at += al(kPipeSlots * 8);
        hd_x_ = (float*) (base + at);
        at += al((uint64_t) kWinMax * g_.n_embd * 4);
        hd_lg_ = (float*) (base + at);
        at += al((uint64_t) kWinMax * nc * 4);
        hd_cand_ = base + at;
        at += al(kHdCandBytes);
        hh_skip_d_ = (int*) (base + at);
        at += al(4);
        dpct::get_in_order_queue().memset(hh_skip_d_, 0, 4).wait();
        ws_map_["output.weight.hi"] = maya::core::WSlot{nullptr, (int) hm->type, hi, (int64_t) hm->shape[0], nc};
        int lo = 0, hi_p = 0;
        /* DPCT1026: The call to cudaDeviceGetStreamPriorityRange was removed because SYCL currently does not support get queue priority range. */
        /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
        if (DPCT_CHECK_ERROR(
                hh_s_ = dpct::get_current_device().create_queue(true)) != 0 ||
            /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
            DPCT_CHECK_ERROR(
                hd_s_ = dpct::get_current_device().create_queue(true)) != 0) {
            err = "pack: the head split's stream";
            return false;
        }
        for (int i = 0; i < kPipeSlots; ++i) hh_ev_[i] = new sycl::event();
        std::fprintf(stderr, "glm pack: CUDA%d holds the head's rows [%d, %d) (%.0f MB): a pipelined window's pick "
                             "reads both halves at once\n", dev_, c0, (int) hm->shape[1],
                     (double) ((uint64_t) nc * row_b) / 1048576.0);
    }

    // 4b. the NextN (MTP) block on the LAST half of the fast path: its own weights from the shards (the pack never
    //     carried blk.<n_layers>.*), its experts through the tiers like any MoE layer
    // (tensor parallel: from here on this member's geometry has its own heads - the KDA and MLA mixers' state,
    // buffers and kernels; the FFN widths are per layer, FastState::Layer::ff / ffd - and no draft block yet)
    if (tp_on()) g_.n_head = tp_.h1 - tp_.h0;
    lt_ = l1_;
    // (only the tail of a split uses it - the pipelined speculative decode; one device would carry its weights and
    // expert slots for nothing until a batched verify exists; MAYA_GLM_MTP=1 loads it anyway)
    // MAYA_GLM_MTP_GGUF=<a GGUF holding blk.<n_layers>.* of the same model>: the draft block from that file - for a
    // quant published without one (the block reads the trunk's hidden state and the embedding, so any quant's block
    // fits), or a more precise block than the model's own: load_mtp looks there first.
    bool mtp_extra = false;
    const char* mtp_gguf = getenv("MAYA_GLM_MTP_GGUF");
    if (fast_mode_ && l1_ == g_.n_layers && mtp_gguf != nullptr && mtp_gguf[0] != '\0') {
        const bool own = find_tensor("blk." + std::to_string(g_.n_layers) + ".nextn.eh_proj.weight") != nullptr;
        auto extra = std::make_unique<maya::GgufFile>(mtp_gguf);
        if (extra->find("blk." + std::to_string(g_.n_layers) + ".nextn.eh_proj.weight") == nullptr) {
            err = std::string("MAYA_GLM_MTP_GGUF: ") + mtp_gguf + " has no blk." + std::to_string(g_.n_layers) +
                  " draft block";
            return false;
        }
        Shard s;
        if (!pack_shard_mmap(mtp_gguf, s, extra->data_start(), err)) return false;
        mtp_src_ = (int) gfs.size();
        gfs.push_back(std::move(extra));   // after the model's own shards: only the draft block is looked up in it
        pack_shards_.push_back(s);
        mtp_extra = true;
        std::fprintf(stderr, "glm mtp: CUDA%d the draft block from %s%s\n", dev_, mtp_gguf,
                     own ? " (instead of the model's own)" : "");
    }
    // (the pipelined speculative decode is a two-part one: a longer split leaves the block unloaded; one GPU loads it
    // for the one-GPU MTP decode - glm_mtp.cu: by default on the Strix / Gorgon Halo APUs)
    // (glm-dsa too since L1-4: its NextN cache rows and the verify window run glm-dsa's own caches)
    const bool mtp_one = l0_ == 0 && mtp_decode_wanted(dev_, n_parts_, g_.arch == GlmArch::GlmDsa, auto_helper_dev_ >= 0);
#if defined(MAYA_USE_HIP)
    // HIP lead+helper split: keep identical NextN + expert-pool slot layout when drafting is off so
    // --draft off and --draft on produce bit-identical answers on every prompt.
    const bool hip_split_match_slots = auto_helper_dev_ >= 0 && n_parts_ == 1 && l0_ == 0 && !dflash_on_ &&
                                       seq_count() == 1 && g_.arch != GlmArch::GlmDsa;
#else
    constexpr bool hip_split_match_slots = false;
#endif
    if (fast_mode_ && l1_ == g_.n_layers && (g_.nextn > 0 || mtp_extra) && !tp_on() &&
        ((!maya::platform::env_switch("MAYA_GLM_NO_MTP") &&
          (l0_ > 0 || getenv("MAYA_GLM_MTP") != nullptr || mtp_one)) ||
         hip_split_match_slots)) {   // any split: the speculative decode, 2+ parts
        if (!load_mtp(gfs, err)) return false;
        if (mtp_il_ >= 0) lt_ = l1_ + 1;
        // the draft head's vocabulary (the one-GPU MTP decode, decode_spec, decode_spec_pipe, MAYA_GLM_MULTI_MTP)
        if (mtp_il_ >= 0) mtp_vocab_scan(gfs);
    }

    // 5. the router bias, host-side: the prefetch ranks the next-best experts per layer, and the
    //    ranking needs sigmoid(logits) + this per-layer bias (device-side it stays as it was)
    host_probs_b_.assign((size_t) g_.n_layers * g_.n_expert, 0.0f);
    for (int il = l0_; il < l1_; ++il) {
        const auto it = w_.find("blk." + std::to_string(il) + ".exp_probs_b.bias");
        if (it != w_.end())
            dpct::get_in_order_queue()
                .memcpy(host_probs_b_.data() + (size_t)il * g_.n_expert,
                        it->second, (size_t)g_.n_expert * sizeof(float))
                .wait();
    }

    // 6. the state and scratch arenas (identical to load()), then the CPU MoE buffers
    const int64_t max_pools = max_ctx / g_.idx_kpool;
    // the fast path keeps the DSA latent cache in FP16 (half the bytes: at 128k context ~0.8 GB more for experts on
    // each card, and the prompt attention reads half as much); the reference path (MAYA_GLM_SLOW) keeps F32
    lat_q8_ = fast_mode_ && g_.kv_lora % 32 == 0 && getenv("MAYA_GLM_KV_INT8") != nullptr &&
              std::atoi(getenv("MAYA_GLM_KV_INT8")) != 0;
    // KV streaming (--kv-resident N): the latent cache lives in pinned RAM and the state holds N positions of VRAM slots
    // a layer (kv_stream_setup, below)
    const int64_t kv_cells = fast_mode_ ? kv_resident_cells(g_.idx_kpool, max_ctx) : 0;
    const int64_t lat_rows = kv_cells > 0 ? kv_cells : max_ctx;
    // (INT8: lat8_rec_bytes per position, a multiple of 16 bytes at kv_lora 512)
    const int64_t lat_floats = lat_q8_      ? (int64_t) maya::kernels::glmf::lat8_rec_bytes(g_.kv_lora) / 4 * lat_rows
                               : fast_mode_ ? (int64_t) g_.kv_lora * lat_rows / 2
                                            : (int64_t) g_.kv_lora * lat_rows;
    if (lat_q8_) std::fprintf(stderr, "glm pack: CUDA%d latent cache INT8 (%d bytes a position and layer)\n", dev_,
                              maya::kernels::glmf::lat8_rec_bytes(g_.kv_lora));
    // (one entry past the trunk: the NextN block's DSA caches, when this half carries it, placed first)
    // the indexer key / gate caches: a ring on the fast path (the prompt path's largest sub-batch + 64 positions; see
    // ik_ring_), the whole context on the reference path (whose kernels index them by position).  glm-dsa B4.1: the
    // layout descriptor carves it (glm-dsa: latent + k_pe, index keys on the full layers, no ring or pools).
    if (!state_carve(max_ctx, lat_q8_ ? GlmStateMode::Int8 : fast_mode_ ? GlmStateMode::Fp16 : GlmStateMode::SlowF32,
                     fast_mode_ ? glm_state_fast_ik_ring(max_ctx) : (int) max_ctx, mtp_il_, err, lat_rows))
        return false;
    if (lay_.glm_dsa()) std::fprintf(stderr, "glm pack: CUDA%d %s\n", dev_, lay_.describe().c_str());
    /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
    /* DPCT1001: The statement could not be removed. */
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    { dpct::err0 e_ =
          DPCT_CHECK_ERROR(state_ = (float *)sycl::malloc_device(
                               state_bytes_, dpct::get_in_order_queue()));
      if (e_ != 0) {
          err = std::string("pack: ") + maya::gpuport::error_name(e_);
          return false;
      } }
    if (kv_cells > 0 && !kv_stream_setup(kv_cells, err)) return false;
    if (fast_mode_ && !seq_alloc_arenas(err)) return false;   // MAYA_GLM_SEQS: before the expert pool takes the rest

    const int64_t ff_max = std::max<long long>({g_.n_ff_dense, (int64_t) g_.n_ff_exp * g_.n_shared});
    int64_t s = 0;
    auto take = [&](int64_t n) {
        const int64_t at2 = s;
        s += n;
        return at2;
    };
    sc_mixed = take(g_.n_embd);
    sc_emb = take(g_.n_embd);
    sc_x = take(g_.n_embd);
    sc_pre = take(g_.hc);
    sc_post = take(g_.hc);
    sc_comb = take((int64_t) g_.hc * g_.hc);
    sc_inv = take(1);
    sc_proj = take(g_.d_inner());
    sc_conv[0] = take(g_.d_inner());
    sc_conv[1] = take(g_.d_inner());
    sc_conv[2] = take(g_.d_inner());
    sc_g = take(g_.d_inner());
    sc_g1 = take(g_.d_inner());
    sc_beta = take(g_.n_head);
    sc_tmp = take(std::max<long long>({g_.kda_head_dim, g_.q_lora, g_.idx_key, (int64_t) g_.n_expert}));
    sc_scan = take(g_.d_inner());
    sc_g2 = take(g_.d_inner());
    sc_gated = take(g_.d_inner());
    sc_qr = take(g_.q_lora);
    sc_kv = take(g_.kv_lora);
    sc_q = take((int64_t) g_.n_head * g_.qk_nope);
    sc_qabs = take((int64_t) g_.kv_lora * g_.n_head);
    sc_iq = take((int64_t) g_.idx_heads * g_.idx_key);
    sc_iw = take(g_.idx_heads);
    sc_score = take(max_pools);
    sc_cells = take(g_.n_sel_max());
    sc_attn = take((int64_t) g_.v_head * g_.n_head);
    sc_gate = take(ff_max);
    sc_up = take(ff_max);
    sc_h = take(ff_max);
    sc_dn = take(g_.n_embd);
    sc_moe = take(g_.n_embd);
    sc_sh = take(g_.n_embd);
    sc_ffn = take(g_.n_embd);
    sc_mixer = take(g_.n_embd);
    sc_head = take(g_.n_embd);
    sc_logits = take(g_.n_vocab);
    sc_ids = take(g_.n_exp_used);
    sc_rw = take(g_.n_exp_used);
    sc_bytes_ = (uint64_t) s * sizeof(float);
    /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
    /* DPCT1001: The statement could not be removed. */
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    { dpct::err0 e_ =
          DPCT_CHECK_ERROR(sc_ = (float *)sycl::malloc_device(
                               sc_bytes_, dpct::get_in_order_queue()));
      if (e_ != 0) {
          err = std::string("pack: ") + maya::gpuport::error_name(e_);
          return false;
      } }
    /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
    /* DPCT1001: The statement could not be removed. */
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    { dpct::err0 e_ = DPCT_CHECK_ERROR(
          d_pos_ = sycl::malloc_device<int>(1, dpct::get_in_order_queue()));
      if (e_ != 0) {
          err = std::string("pack: ") + maya::gpuport::error_name(e_);
          return false;
      } }

    // MAYA_GLM_TIMING=1: the phase events (step() records them; ~10 us/token)
    if (getenv("MAYA_GLM_TIMING")) {
        dpct::event_ptr a = nullptr, b = nullptr, c = nullptr, d = nullptr;
        if (DPCT_CHECK_ERROR(a = new sycl::event()) == 0 &&
            DPCT_CHECK_ERROR(b = new sycl::event()) == 0 &&
            DPCT_CHECK_ERROR(c = new sycl::event()) == 0 &&
            DPCT_CHECK_ERROR(d = new sycl::event()) == 0) {
            tev_a_ = a; tev_b_ = b; tev_c_ = c; tev_d_ = d;
            timing_ = true;
        }
    }

    if (!fast_mode_ && g_.arch == GlmArch::GlmDsa && !dsa_ref_setup(err)) return false;   // glm-dsa B3.5, before the pool
    // 6. the device expert pool (M2b): uniform slots sized for the largest per-layer blob, filled
    //    on miss straight from the mmap'd shards, LRU residency.  The grouped kernels read a
    //    host-mapped plan (UVA), so a token needs no plan copies.  MAYA_GLM_CPU_EXPERTS forces
    //    the CPU native path (fallback + A/B).
    dev_experts_ = !fast_mode_ && getenv("MAYA_GLM_CPU_EXPERTS") == nullptr && g_.n_exp_used <= 8;
    if (dev_experts_) {
        size_t gu_row_max = 0, d_row_max = 0;
        for (const auto& nl : pack_layers_) {
            if (nl.layer < 0) continue;
            gu_row_max = std::max(gu_row_max, nl.fmt.gu_row);
            d_row_max = std::max(d_row_max, nl.fmt.d_row);
        }
        slot_bytes_ = 2 * gu_row_max * (size_t) g_.n_ff_exp + d_row_max * (size_t) g_.n_embd;
        // SIZE CLASSES: one class per distinct (gu_row, d_row).  Uniform slots at the largest blob
        // pad ~20% of the arena (8.78 MB max vs 7.03 MB average on this pack); per-class sub-arenas
        // sized by layer-count-weighted demand recover it (~+25% slots).
        std::map<std::pair<size_t, size_t>, int> class_ids;
        layer_class_.assign((size_t) g_.n_layers, -1);
        std::vector<size_t> c_stride, c_weight;
        std::vector<int> c_layers;
        for (const auto& nl : pack_layers_) {
            if (nl.layer < 0) continue;
            const auto key = std::make_pair(nl.fmt.gu_row, nl.fmt.d_row);
            auto it = class_ids.find(key);
            if (it == class_ids.end()) {
                it = class_ids.emplace(key, (int) c_stride.size()).first;
                c_stride.push_back(2 * nl.fmt.gu_row * (size_t) g_.n_ff_exp + nl.fmt.d_row * (size_t) g_.n_embd);
                c_weight.push_back(0);
                c_layers.push_back(0);
            }
            layer_class_[(size_t) nl.layer] = it->second;
            c_weight[(size_t) it->second] += 1;
            c_layers[(size_t) it->second] += 1;
        }
        glm_pool_merge_classes(layer_class_, c_stride, c_weight, c_layers, glm_pool_class_cap(getenv("MAYA_GLM_POOL_CLASSES")));   // glm-dsa B3.7
        pool_nclasses_ = (int) c_stride.size();
        for (auto* v : {&class_off_, &class_stride_}) v->assign((size_t) pool_nclasses_, 0);   // glm-dsa B3.7
        for (auto* v : {&class_base_, &class_slots_}) v->assign((size_t) pool_nclasses_, 0);
        double weight_sum = 0;   // the byte demand: layers x stride, summed over the classes
        for (size_t c = 0; c < c_weight.size(); ++c) weight_sum += (double) c_weight[c] * (double) c_stride[c];
        size_t free_b = 0, total_b = 0;
        /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        dpct::get_current_device().get_memory_info(free_b, total_b);
        const size_t reserve = (size_t) 1536 << 20;   // context growth + the driver's share
        const size_t pool_avail = free_b > reserve ? free_b - reserve : 0;
        // MAYA_GLM_POOL_SLOTS0=n caps the pool at n largest-class-equivalent slots (debug/tuning)
        size_t pool_bytes_cap = pool_avail;
        if (const char* ps = getenv("MAYA_GLM_POOL_SLOTS0"))
            pool_bytes_cap = std::min<size_t>(pool_avail, (size_t) std::atoi(ps) * slot_bytes_);
        // every class first gets one route's worth of slots (n_exp_used): a token's experts for a layer must all be
        // resident at once, and a rare class (one layer of a different recipe - GLM-5.3 UD-Q2_K_XL's layer 8) given
        // fewer evicted its own route's experts before the kernel read them.  The rest is proportional to demand.
        size_t floor_b = 0;
        for (int c = 0; c < pool_nclasses_; ++c) floor_b += (size_t) g_.n_exp_used * c_stride[(size_t) c];
        const size_t share_b = pool_bytes_cap > floor_b ? pool_bytes_cap - floor_b : 0;
        size_t off = 0;
        int64_t base = 0;
        int64_t slots_total = 0;
        bool every_class = true;
        for (int c = 0; c < pool_nclasses_; ++c) {
            class_stride_[c] = c_stride[(size_t) c];
            const size_t bytes_c = c_weight[(size_t) c] ? (size_t) g_.n_exp_used * c_stride[(size_t) c] +
                                                (size_t) ((double) share_b *
                                                ((double) c_weight[(size_t) c] * (double) c_stride[(size_t) c]) /
                                                weight_sum) : 0;
            class_slots_[c] = std::min<int64_t>((int64_t) (bytes_c / class_stride_[c]),
                                                (int64_t) c_layers[(size_t) c] * g_.n_expert);
            class_off_[c] = off;
            class_base_[c] = base;
            off += (size_t) class_slots_[c] * class_stride_[c];
            base += class_slots_[c];
            slots_total += class_slots_[c];
            every_class = every_class && (c_weight[(size_t) c] == 0 || class_slots_[c] >= g_.n_exp_used);
        }
        pool_bytes_ = off;
        dev_experts_ = every_class && floor_b <= pool_bytes_cap && slots_total >= g_.n_exp_used;
    }
    if (dev_experts_) {
        dpct::err0 e_ =
            DPCT_CHECK_ERROR(pool_ = (uint8_t *)sycl::malloc_device(
                                 pool_bytes_, dpct::get_in_order_queue()));
        /* DPCT1001: The statement could not be removed. */
        /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
        if (e_ != 0) { pool_ = nullptr; pool_bytes_ = 0; dev_experts_ = false; }
    }
    if (dev_experts_) {
        pool_slot_of_.assign((size_t) g_.n_layers * g_.n_expert, -1);
        pool_key_of_.assign((size_t) std::accumulate(class_slots_.begin(), class_slots_.end(), (int64_t) 0), -1);
        pool_tick_.assign(pool_key_of_.size(), 0);
        pool_count_.assign(pool_key_of_.size(), 0);
        /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        if (DPCT_CHECK_ERROR(plan_host_ = sycl::malloc_host<DevPlan>(
                                 1, dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(*(void **)&plan_dev_ = (uint8_t *)plan_host_) !=
                0 ||
            DPCT_CHECK_ERROR(dev_xq_ = (uint8_t *)sycl::malloc_device(
                                 (size_t)g_.n_embd / 32 * 36,
                                 dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(dev_scratch_ = (void *)sycl::malloc_device(
                                 maya::kernels::native_expert_scratch_bytes(
                                     g_.n_exp_used, g_.n_ff_exp),
                                 dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(dev_hit_out_ = sycl::malloc_device<float>(
                                 (size_t)g_.n_exp_used * (size_t)g_.n_embd,
                                 dpct::get_in_order_queue())) != 0) {
            err = "pack: the device expert pool could not allocate its scratch";
            return false;
        }
        // pinned staging ring (MAYA_GLM_BOUNCE=1): a pageable-src H2D copy whose destination
        // lives on a PEER device deadlocked the driver here (D-state in os_acquire_mutex) - and
        // pinned staging is faster than the driver's pageable bounce even for local slots.  24
        // slots drain every layer.
        constexpr int kBounceSlots = 24;
        if (getenv("MAYA_GLM_BOUNCE") &&
            /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
            DPCT_CHECK_ERROR(bounce_ = (uint8_t *)sycl::malloc_host(
                                 (size_t)kBounceSlots * slot_bytes_,
                                 dpct::get_in_order_queue())) != 0) {
            err = "pack: the device expert pool could not allocate its pinned staging ring";
            return false;
        }
        // the staging pool: one pinned buffer + one worker per possible miss (n_exp_used <= 8)
        stage_on_ = getenv("MAYA_GLM_NO_STAGE") == nullptr;
        if (stage_on_) {
            stage_bufs_.assign((size_t) g_.n_exp_used, nullptr);
            for (auto& b : stage_bufs_) {
                /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
                if (DPCT_CHECK_ERROR(
                        b = (unsigned char *)sycl::malloc_host(
                            slot_bytes_, dpct::get_in_order_queue())) != 0) {
                    stage_on_ = false;
                    break;
                }
            }
        }
        if (stage_on_) {
            for (size_t i = 0; i < stage_bufs_.size(); ++i)
                stage_workers_.emplace_back([this] { stage_worker(); });
        }
    }
    // the sampler's output buffer lives on THIS half's device (sample_token switches devices for it)
    if (DPCT_CHECK_ERROR(d_tok_ = sycl::malloc_device<int>(
                             1, dpct::get_in_order_queue())) != 0) {
        err = "pack: sampler buffer";
        return false;
    }

    host_x_.resize((size_t) g_.n_embd);
    host_moe_.resize((size_t) g_.n_embd);
    host_ff_.resize((size_t) g_.n_ff_exp);
    host_dn_.resize((size_t) g_.n_embd);
    host_act_.resize(maya::kernels::cpu::kNativeActBytes);
    host_hq_.resize(maya::kernels::cpu::kNativeHBytes);
    pack_ = true;
    loaded_ = true;
    if (fast_mode_) pack_release_views();   // before fast_setup: its RAM tier sees the embedding's heap copy
    // a DFlash drafter on the part with the head: its weights and ring before the expert pool is sized
    if (!dflash_path_.empty() && !glm_dflash_ok(g_.arch, err)) return false;   // glm-dsa W10: a Flash drafter
    dflash_on_ = fast_mode_ && !dflash_path_.empty();
    if (!dflash_path_.empty() && l1_ == g_.n_layers) {
        if (!fast_mode_)
            std::fprintf(stderr, "glm dflash: the draft needs the fast path (MAYA_GLM_SLOW is set) - drafting off\n");
        else if (!dflash_load(dflash_path_, dev_, err))
            return false;
    }
    if (fast_mode_ && !fast_setup(err)) return false;
    reset();
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---------------------------------------------------------------- the NextN (MTP) block
// blk.<n_layers>.* is the draft block a speculative decode proposes the token after next with: a DSA + MoE layer
// without hyper-connections, read through eh_proj from [enorm(embedding of the next token), hnorm(final hidden
// state)].  The pack never carried it, so its tensors come straight from the shards: the quantized projections stay
// quantized, the small rows the trunk's kernels expect as BF16 (indexer, router, absorbed k/v) are widened at load,
// and its routed experts join the expert tiers as one more MoE layer (pack_layers_[n_layers]).
bool maya::core::Glm5Model::load_mtp(
    const std::vector<std::unique_ptr<maya::GgufFile>> &gfs,
    std::string &err) try {
    const int il = g_.n_layers;
    const std::string P = "blk." + std::to_string(il) + ".";
    const auto find = [&](const std::string& n, int& si) -> const maya::TensorInfo* {
        if (mtp_src_ >= 0 && n.compare(0, P.size(), P) == 0)   // the block from MAYA_GLM_MTP_GGUF wins
            if (const maya::TensorInfo* t = gfs[(size_t) mtp_src_]->find(n)) {
                si = mtp_src_;
                return t;
            }
#pragma unroll
        for (size_t i = 0; i < gfs.size(); ++i)
            if (const maya::TensorInfo* t = gfs[i]->find(n)) {
                si = (int) i;
                return t;
            }
        si = -1;
        return nullptr;
    };
    int si = -1;
    // an EXL3 pack: the block's quantized projections and routed experts are in exl3.txt (its floats in the GGUF)
    Exl3Table xt;
    if (exl3_) {
        std::string xe;
        if (!exl3_table(pack_dir_, xt, xe, g_.n_expert)) {
            err = "mtp: " + (xe.empty() ? std::string("exl3.txt is gone") : xe);
            return false;
        }
        if (xt.mats.count(P + "nextn.eh_proj.weight") == 0) return true;   // packed without the draft block
    } else if (find(P + "nextn.eh_proj.weight", si) == nullptr) {
        return true;   // a GGUF without the draft block
    }
    const auto x3 = [&](const std::string& n) { return exl3_ && xt.mats.count(n) != 0; };
    std::vector<std::string> raw_names(std::begin(kMtpRaw), std::end(kMtpRaw)),
        b16_names(std::begin(kMtpB16), std::end(kMtpB16)), f32_names(std::begin(kMtpF32), std::end(kMtpF32));
    glm_mtp_lists(g_.arch, raw_names, b16_names, f32_names);   // glm-dsa B1.8: glm-dsa's own lists
    uint64_t bytes = 0;
    if (exl3_) {
        for (const auto& n : raw_names) {
            if (!x3(P + n)) { err = "mtp: " + P + n + " is not in exl3.txt"; return false; }
            bytes += xt.mats.at(P + n).vram();
        }
        for (const auto& n : b16_names) {
            if (x3(P + n)) { bytes += xt.mats.at(P + n).vram(); continue; }
            const maya::TensorInfo* t = find(P + n, si);
            if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
            bytes += ((uint64_t) t->elements() * 2 + 255u) & ~(uint64_t) 255u;
        }
        for (const auto& n : f32_names) {
            const maya::TensorInfo* t = find(P + n, si);
            if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
            bytes += ((uint64_t) t->elements() * 4 + 255u) & ~(uint64_t) 255u;
        }
    } else if (!mtp_dense_vram([&](const std::string& n) { return find(n, si); }, il, bytes, err, g_.arch)) {
        return false;
    }
    if (DPCT_CHECK_ERROR(mtp_arena_ = (void *)sycl::malloc_device(
                             bytes, dpct::get_in_order_queue())) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        err = "mtp: the draft block's weights (" + std::to_string(bytes >> 20) +
              " MB) did not allocate";
        return false;
    }
    mtp_arena_bytes_ = bytes;
    uint64_t at = 0;
    uint8_t* base = (uint8_t*) mtp_arena_;
    std::vector<float> host;
    const auto src_of = [&](const maya::TensorInfo* t, int s) {
        return pack_shards_[(size_t) s].base + gfs[(size_t) s]->data_start() + t->offset;
    };
    const auto to_host = [&](const maya::TensorInfo* t, int s) -> bool {
        if (t->type == 0) {   // F32
            host.resize((size_t) t->elements());
            std::memcpy(host.data(), src_of(t, s), (size_t) t->elements() * 4);
            return true;
        }
        return pack_dequant_tensor(*t, src_of(t, s), host, err);
    };
    // an EXL3 matrix: its trellis, suh and svh from the safetensors, each 256-aligned (as load_pack's)
    /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
    const auto up_x3 = [&](const std::string &n) -> bool {
        const Exl3Table::Mat& m = xt.mats.at(n);
        const Shard& sh = pack_shards_[(size_t) (exl3_shard0_ + m.file)];
        const uint64_t nb[3] = {m.tr_bytes(), 2 * (uint64_t) m.k, 2 * (uint64_t) m.n};
        const uint64_t src[3] = {m.tr, m.suh, m.svh};
        uint8_t* dst[3] = {nullptr, nullptr, nullptr};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (src[j] + nb[j] > sh.size) { err = "mtp: EXL3 " + n + " lies past the end of its file"; return false; }
            dst[j] = base + at;
            /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
            if (DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                    dst[j], sh.base + src[j], (size_t)nb[j]).wait()) != 0) {
                err = "mtp: upload";
                return false;
            }
            at += (nb[j] + 255u) & ~(uint64_t) 255u;
        }
        maya::kernels::exl3::Mat M;
        M.trellis = (const uint32_t*) dst[0];
        M.suh = (const uint16_t*) dst[1];
        M.svh = (const uint16_t*) dst[2];
        M.k = m.k;
        M.n = m.n;
        M.k2 = m.k2;
        M.cb = m.cb;
        if (!maya::kernels::exl3::supported(M)) { err = "mtp: EXL3 " + n + " is not covered by the kernels"; return false; }
        const maya::kernels::exl3::Mat& slot = exl3_mats_[n] = M;
        ws_map_[n] = maya::core::WSlot{nullptr, maya::kernels::exl3::kTypeEXL3, &slot, m.k, m.n};
        return true;
    };
    for (const auto& n : raw_names) {
        if (exl3_) {
            if (!up_x3(P + n)) return false;
            continue;
        }
        const maya::TensorInfo* t = find(P + n, si);
        const size_t nb = maya::kernels::native_mmvq_weight_bytes(t->type, (int) t->shape[0], (int) t->shape[1]);
        /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                base + at, src_of(t, si), nb).wait()) != 0) {
            err = "mtp: upload"; return false;
        }
        ws_map_[P + n] = maya::core::WSlot{nullptr, (int) t->type, (const void*) (base + at), (int64_t) t->shape[0],
                                             (int64_t) t->shape[1]};
        at += (nb + 255u) & ~(uint64_t) 255u;
    }
    std::vector<uint16_t> b16;
    for (const auto& n : b16_names) {
        if (x3(P + n)) {   // (an EXL3 pack quantizes the indexer's q_b: the fast path reads it from ws_map_)
            if (!up_x3(P + n)) return false;
            continue;
        }
        const maya::TensorInfo* t = find(P + n, si);
        if (!to_host(t, si)) return false;
        b16.resize(host.size());
        for (size_t i = 0; i < host.size(); ++i) {   // round to nearest even
            uint32_t u;
            std::memcpy(&u, &host[i], 4);
            u += 0x7fffu + ((u >> 16) & 1u);
            b16[i] = (uint16_t) (u >> 16);
        }
        /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                base + at, b16.data(), b16.size() * 2).wait()) != 0) {
            err = "mtp: upload"; return false;
        }
        w16_[P + n] = (const uint16_t*) (base + at);
        at += ((uint64_t) b16.size() * 2 + 255u) & ~(uint64_t) 255u;
    }
    for (const auto& n : f32_names) {
        const maya::TensorInfo* t = find(P + n, si);
        if (t == nullptr)
            if (const char* fb = glm_mtp_fallback(g_.arch, n)) t = find(fb, si);   // glm-dsa B1.8: shared_head_norm
        if (!to_host(t, si)) return false;
        /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                base + at, host.data(), host.size() * 4).wait()) != 0) {
            err = "mtp: upload"; return false;
        }
        w_[P + n] = (const float*) (base + at);
        ws_map_[P + n] = maya::core::WSlot{(const float*) (base + at), 0, nullptr, 0, 0};
        at += ((uint64_t) host.size() * 4 + 255u) & ~(uint64_t) 255u;
    }
    // the routed experts: gate/up/down by absolute offset, like native_experts.txt rows
    NativeLayer nl;
    nl.layer = il;
    if (exl3_) {   // EXL3: nine pieces an expert, as load_pack's layers
        const auto xl = xt.layers.find(il);
        if (xl == xt.layers.end()) {
            err = "mtp: exl3.txt has no experts for blk." + std::to_string(il);
            return false;
        }
        const Exl3Table::Layer& X = xl->second;
        if (X.k[0] != g_.n_embd || X.n[0] != g_.n_ff_exp || X.k[2] != g_.n_ff_exp || X.n[2] != g_.n_embd) {
            err = "mtp: the draft block's expert shapes disagree with the geometry";
            return false;
        }
        nl.fmt.gu_type = nl.fmt.d_type = maya::kernels::exl3::kTypeEXL3;
        nl.x_cb = X.cb;
        for (int r = 0; r < 3; ++r) {
            nl.x_k2[r] = X.k2[r];
            nl.x_k[r] = X.k[r];
            nl.x_n[r] = X.n[r];
        }
        nl.x_off = X.off;
        nl.x_shard.resize(X.file.size());
        for (size_t i = 0; i < X.file.size(); ++i) {
            nl.x_shard[i] = exl3_shard0_ + X.file[i];
            if (X.off[i] + nl.x_piece((int) (i % 9) / 3, (int) (i % 3)) > pack_shards_[(size_t) nl.x_shard[i]].size) {
                err = "mtp: an expert of the draft block lies past the end of its file";
                return false;
            }
        }
        if (pack_layers_.size() < (size_t) il + 1) pack_layers_.resize((size_t) il + 1);
        pack_layers_[(size_t) il] = std::move(nl);
        if (pack_emb_src_ == nullptr) {
            int se = -1;
            const maya::TensorInfo* te = find("token_embd.weight", se);
            if (te == nullptr) { err = "mtp: token_embd not found"; return false; }
            pack_emb_src_ = src_of(te, se);
            pack_emb_type_ = (int) te->type;
        }
        mtp_il_ = il;
        std::fprintf(stderr, "glm mtp: CUDA%d the NextN block (blk.%d) loaded: %.0f MB dense, EXL3 experts K %s/%s/%s\n",
                     dev_, il, (double) bytes / 1048576.0, exl3_k_name(X.k2[0]).c_str(), exl3_k_name(X.k2[1]).c_str(),
                     exl3_k_name(X.k2[2]).c_str());
        return true;
    }
    int sg = -1, su = -1, sd = -1;
    const maya::TensorInfo* tg = find(P + "ffn_gate_exps.weight", sg);
    const maya::TensorInfo* tu = find(P + "ffn_up_exps.weight", su);
    const maya::TensorInfo* td = find(P + "ffn_down_exps.weight", sd);
    if (tg == nullptr || tu == nullptr || td == nullptr || tg->type != tu->type) {
        err = "mtp: the draft block's routed experts are missing or mixed";
        return false;
    }
    if (!maya::kernels::cpu::native_fmt((int) tg->type, (int) td->type, g_.n_embd, g_.n_ff_exp, nl.fmt, err)) return false;
    nl.gate_shard = sg;
    nl.up_shard = su;
    nl.down_shard = sd;
    nl.gate_off = gfs[(size_t) sg]->data_start() + tg->offset;
    nl.up_off = gfs[(size_t) su]->data_start() + tu->offset;
    nl.down_off = gfs[(size_t) sd]->data_start() + td->offset;
    if (pack_layers_.size() < (size_t) il + 1) pack_layers_.resize((size_t) il + 1);
    pack_layers_[(size_t) il] = nl;
    // the draft block embeds the next token: the embedding rows come from the shard mapping on this half too
    if (pack_emb_src_ == nullptr) {
        int se = -1;
        const maya::TensorInfo* te = find("token_embd.weight", se);
        if (te == nullptr) { err = "mtp: token_embd not found"; return false; }
        pack_emb_src_ = src_of(te, se);
        pack_emb_type_ = (int) te->type;
    }
    mtp_il_ = il;
    std::fprintf(stderr, "glm mtp: CUDA%d the NextN block (blk.%d) loaded: %.0f MB dense, experts %s/%s\n", dev_, il,
                 (double) bytes / 1048576.0, ggml_type_name((ggml_type) tg->type), ggml_type_name((ggml_type) td->type));
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
