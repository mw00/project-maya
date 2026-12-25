// src/hy4/hy4_model.cu - maya-hy4's model (hy4_model.hpp): loading, placement over the GPUs, and the forward.
//
// A layer, for a window of T tokens (the GGUF's hy_v4_flash graph, AngelSlim's hy-v4-flash.cpp):
//   [Engram, layers 1 11 21 31]  x[s] += sigmoid-gated rms(value) gamma (gate[s] + hc_scale[s]) from 16 n-gram rows
//   cur, post = hc_pre(x);  xa = rms(cur) w
//   qr = rms(xa Wq_a) w;  q = qr Wq_b [H][nope | rope];  kv = xa Wkv_a [kv_lora | rope] -> the cache (normed | rotated)
//   q_nope through k_b into the latent space, q_pe rotated;  the keys: the last n_swa positions (sliding-window layers)
//   or the indexer's picks (top_k / kpool - 1 pooled groups by score, then the token's own group up to itself)
//   o = softmax(q.k / sqrt(k_mla), sink) . latent;  o through v_b;  * sigmoid(xa Wgate);  Wo;  rms w
//   x = hc_post(x, that, post)
//   cur, post = hc_pre(x);  xf = rms(cur) w;  layer 0: the dense SwiGLU;  else the router (sigmoid, + bias, top 16,
//   renormalised, * scale), the routed experts in the latent space (xf Wdown_r, experts, Wup_r), + the shared expert
//   x = hc_post(x, rms(that) w, post)
// and logits = rms(hc_head(x)) w . Wout.
#include "hy4_model.hpp"
#include "hy4_tp_stage_slots.hpp"
#include "hy4_stage_reuse.hpp"
#include "hy4_tp_pstream.hpp"
#include "hy4_tp_hot.hpp"
#include "hy4_load_threads.hpp"

#if defined(MAYA_HY4_RDNA_FUSED)
#include "maya/prefill/moe_fused_rdna4.hpp"
#endif
#include "hy4_kernels.cuh"
#include "hy4_engram_io.hpp"
#include "hy4_lane.hpp"
#include "hy4_lend.hpp"
#include "hy4_tp.hpp"
#include "hy4_tp_ffn0.hpp"
#include "hy4_pack.hpp"
#include "hy4_plan.hpp"
#include "hy4_kv_quant.hpp"   // KvFmt / kv_row_bytes / fmt_name: the cache row format framework
#include "hy4_pstream.hpp"
#include "hy4_ring.hpp"
#include "hy4_snap.hpp"
#include "hy4_spill.hpp"
#include "../ds4/ds4_iq.cuh"
#include "../ds4/ds4_lt.hpp"
#include "../ds4/ds4_pcie.hpp"
#include "../core/vram_late.hpp"
#include "../core/ablate_capture.hpp"
#include "mm3_ablate.hpp"
#include "maya/platform/memory.hpp"   // (--pin-experts/--pin-engram: lock_resident, the engines' own resident lock)   // (#1026: the reserve held for the whole run)

#include <atomic>
#include <functional>
#include <limits>
#include <cublas_v2.h>
#if defined(__linux__)
#include <unistd.h>
#include <sys/mman.h>
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <array>
#include <fstream>
#include <filesystem>
#include <map>
#include <numeric>
#include <mutex>
#include <thread>
#include <type_traits>

namespace hy4 {

namespace iq = maya::ds4::gguf::iq;
namespace lt = maya::ds4::lt;
namespace pcie = maya::ds4::pcie;
namespace kv = kv_quant;   // the cache row format's enum and row-width helpers

extern "C" void quantize_row_q4_K_ref(const float* x, void* y, int64_t k);   // (ggml-quants: ggml's own Q4_K rounding)
// (ggml-quants' row decoders: a token's embedding row in the K types - the host reads one row a token)
extern "C" void dequantize_row_q4_K(const void* x, float* y, int64_t k);
extern "C" void dequantize_row_q5_K(const void* x, float* y, int64_t k);
extern "C" void dequantize_row_q6_K(const void* x, float* y, int64_t k);

namespace {

constexpr int kF32 = 0, kF16 = 1, kBF16 = 30, kF8 = 43;
constexpr int W = k::kMaxWin;

int type_id(const std::string& s) {
    static const std::pair<const char*, int> names[] = {
        {"F32", 0},      {"F16", 1},     {"Q4_0", 2},     {"Q8_0", 8},     {"Q2_K", 10},  {"Q3_K", 11},
        {"Q4_K", 12},    {"Q5_K", 13},   {"Q6_K", 14},    {"IQ2_XXS", 16}, {"IQ2_XS", 17}, {"IQ3_XXS", 18},
        {"IQ1_S", 19},   {"IQ4_NL", 20}, {"IQ3_S", 21},   {"IQ2_S", 22},   {"IQ4_XS", 23}, {"IQ1_M", 29},
        {"BF16", 30},    {"F8_E4M3", 43}};
    for (const auto& [n, i] : names)
        if (s == n) return i;
    return -1;
}
size_t row_bytes(int type, int64_t k) {
    if (type == kF32) return (size_t) k * 4;
    if (type == kF16 || type == kBF16) return (size_t) k * 2;
    if (type == kF8) return (size_t) k;
    if (!iq::mv_supported(type) || k % iq::block_values(type)) return 0;
    return iq::row_bytes(type, k);
}
double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {   // subnormal
            int ee = -1;
            uint32_t mm = m;
            do {
                ++ee;
                mm <<= 1;
            } while (!(mm & 0x400));
            f = s | ((uint32_t) (127 - 15 - ee) << 23) | ((mm & 0x3ff) << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}
// A token's embedding row (k values) from the file's bytes: Q8_0 as it always was read (d * q, block by block), the K
// types by ggml's own decoders, F32 / BF16 / F16 as they are.  false: a type the host does not decode
// Whether the IOMMU translates a GPU's DMA (Linux: its PCI device's IOMMU group of type DMA / DMA-FQ - not identity, the
// passthrough, and no group at all with the IOMMU off).  NVIDIA does not support peer copies on bare metal there: #1100's
// peer writes faulted (DMAR "PTE Write access is not set").  A group whose type cannot be read counts as translated.
bool iommu_translates(int dev) {
#if defined(__linux__)
    char bus[64] = {0};
    if (cudaDeviceGetPCIBusId(bus, (int) sizeof bus, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    std::string b(bus);
    for (char& c : b) c = (char) std::tolower((unsigned char) c);
    const size_t c1 = b.find(':');   // (sysfs: a 4-digit domain - "0000:02:00.0"; the driver may give 8)
    if (c1 != std::string::npos && c1 > 4) b = b.substr(c1 - 4);
    const std::string d = "/sys/bus/pci/devices/" + b;
    if (access((d + "/iommu_group").c_str(), F_OK) != 0) return false;
    std::ifstream f(d + "/iommu_group/type");
    std::string t;
    if (!(f >> t)) return true;
    return t == "DMA" || t == "DMA-FQ";
#else
    (void) dev;
    return false;
#endif
}
bool tok_type_ok(int type) { return type == 8 || type == 12 || type == 13 || type == 14 || type == 0 || type == 30 || type == 1; }
void tok_row(int type, const uint8_t* row, int k, float* dst) {
    if (type == 8) {
        for (int b = 0; b < k / 32; ++b) {
            uint16_t dh;
            std::memcpy(&dh, row + (size_t) b * 34, 2);
            const float d = half_to_float(dh);
            const int8_t* qv = (const int8_t*) (row + (size_t) b * 34 + 2);
            for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * (float) qv[i];
        }
    } else if (type == 12) {
        dequantize_row_q4_K(row, dst, k);
    } else if (type == 13) {
        dequantize_row_q5_K(row, dst, k);
    } else if (type == 14) {
        dequantize_row_q6_K(row, dst, k);
    } else if (type == 0) {
        std::memcpy(dst, row, (size_t) k * 4);
    } else if (type == 30) {
        for (int i = 0; i < k; ++i) {
            uint16_t h;
            std::memcpy(&h, row + (size_t) i * 2, 2);
            const uint32_t u = (uint32_t) h << 16;
            std::memcpy(&dst[i], &u, 4);
        }
    } else {
        for (int i = 0; i < k; ++i) {
            uint16_t h;
            std::memcpy(&h, row + (size_t) i * 2, 2);
            dst[i] = half_to_float(h);
        }
    }
}

// (the process's locked bytes (Linux /proc/self/status VmLck): what the pins hold, reported with them)
static double vmlck_gib() {
#if defined(__linux__)
    std::ifstream f("/proc/self/status");
    for (std::string line; std::getline(f, line);)
        if (line.rfind("VmLck:", 0) == 0) return std::atof(line.c_str() + 6) / 1048576.0;
#endif
    return 0.0;
}
// (--pin-experts / --pin-engram: the engines' own resident lock, maya::platform::lock_resident - Linux mlock, Windows
//  the working-set minimum + VirtualLock - a gigabyte at a time with progress (as ds4's Engram RAM mode prints), so the
//  CPU lane's and the Engram table's reads never fault the pages out again.  HY4_PIN_REQUIRE=1: a range that stays
//  pageable fails the start (ds4's ram-only rule) instead of being reported.)
static size_t pin_range_chunked(const char* what, void* p, size_t n, std::string& why) {
    const bool require = [] {
        const char* e = std::getenv("HY4_PIN_REQUIRE");
        return e && *e && std::atoi(e) != 0;
    }();
    const size_t pg = 4096, chunk = 1ull << 30;
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) (pg - 1);
    const uintptr_t b = ((uintptr_t) p + n + pg - 1) & ~(uintptr_t) (pg - 1);
    const size_t total = b > a ? (size_t) (b - a) : 0;
    size_t done = 0;
    for (size_t off = 0; off < total; off += chunk) {
        const size_t m = std::min(chunk, total - off);
        const maya::platform::LockResult r = maya::platform::lock_resident((uint8_t*) a + off, m);
        if (!r.ok) {
            why = std::string(what) + ": " + r.note + " (at " + std::to_string((unsigned long long) (off >> 20)) +
                  " MiB of " + std::to_string((unsigned long long) (total >> 20)) + ")";
            std::fprintf(stderr, "maya-hy4: %s\n", why.c_str());
            if (require) return done;
            break;
        }
        done += m;
        if ((off / chunk) % 8 == 0)
            std::fprintf(stderr, "maya-hy4: %s: %.1f / %.1f GB in RAM\n", what, (double) done / 1e9,
                         (double) total / 1e9);
    }
    return done;
}


// BF16 values as F32 (exact: a BF16 is an F32's upper half)
void bf16_to_f32(const uint16_t* src, size_t n, float* dst) {
    for (size_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, (const uint8_t*) src + i * 2, 2);
        const uint32_t u = (uint32_t) h << 16;
        std::memcpy(dst + i, &u, 4);
    }
}
// ggml's quantize_row_q8_0_ref over rows of k BF16 values (k % 32 == 0), on `threads` threads: the MTP block's BF16
// matrices and experts as the GEMVs and the experts' kernels read them (Q8_0: 34 bytes a 32 values)
// (fsrc: the rows as F32 instead - the same rounding)
void bf16_to_q8_0(const uint16_t* src, size_t rows, int k, uint8_t* dst, int threads = 16, const float* fsrc = nullptr) {
    auto work = [&](size_t r0, size_t r1) {
        float v[32];
        for (size_t r = r0; r < r1; ++r)
            for (int b = 0; b < k / 32; ++b) {
                const size_t at = r * (size_t) k + (size_t) b * 32;
                float am = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    if (fsrc) {
                        v[i] = fsrc[at + (size_t) i];
                    } else {
                        const uint32_t u = (uint32_t) src[at + (size_t) i] << 16;
                        std::memcpy(&v[i], &u, 4);
                    }
                    am = std::max(am, std::fabs(v[i]));
                }
                const float d = am / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                uint8_t* o = dst + (r * (size_t) (k / 32) + (size_t) b) * 34;
                // F32 -> F16 (round to nearest even), as ggml's GGML_FP32_TO_FP16
                uint32_t f;
                std::memcpy(&f, &d, 4);
                const uint32_t sign = (f >> 16) & 0x8000u;
                int32_t e = (int32_t) ((f >> 23) & 0xff) - 127 + 15;
                uint32_t m = f & 0x7fffffu;
                uint16_t h;
                if (e <= 0) {   // (a subnormal F16, or zero)
                    if (e < -10) {
                        h = (uint16_t) sign;
                    } else {
                        m |= 0x800000u;
                        const int sh = 14 - e;
                        uint32_t hm = m >> sh;
                        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
                        if (rem > half || (rem == half && (hm & 1))) ++hm;
                        h = (uint16_t) (sign | hm);
                    }
                } else if (e >= 31) {
                    h = (uint16_t) (sign | 0x7c00u);
                } else {
                    uint32_t hm = m >> 13;
                    const uint32_t rem = m & 0x1fffu;
                    uint32_t he = (uint32_t) e;
                    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) {
                        if (++hm == 0x400u) {
                            hm = 0;
                            ++he;
                        }
                    }
                    h = (uint16_t) (sign | (he << 10) | hm);
                }
                std::memcpy(o, &h, 2);
                for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) (int8_t) std::lround(v[i] * id);
            }
    };
    std::vector<std::thread> th;
    const size_t per = (rows + (size_t) threads - 1) / (size_t) threads;
    for (int t = 0; t < threads; ++t) {
        const size_t r0 = (size_t) t * per, r1 = std::min(rows, r0 + per);
        if (r0 < r1) th.emplace_back(work, r0, r1);
    }
    for (auto& x : th) x.join();
}
// ggml's quantize_row_q4_K_ref over rows of k BF16 values (k % 256 == 0): the MTP block's routed experts in the type
// the model's own are.  HY4_MTP_Q4K=1 (off by default: the rounding is slow - 512 experts some 10 to 18 s more of a
// start): a draft step reads half the experts' bytes; the answers do not move - a draft the model does not agree
// with is not kept - and the drafts kept stayed as many where measured
void bf16_to_q4_k(const uint16_t* src, size_t rows, int k, uint8_t* dst, size_t rb, int threads) {
    std::vector<std::thread> th;
    for (int t = 0; t < threads; ++t)
        th.emplace_back([&, t] {
            std::vector<float> x((size_t) k);
            for (size_t r = (size_t) t; r < rows; r += (size_t) threads) {
                for (int i = 0; i < k; ++i) {
                    const uint32_t u = (uint32_t) src[r * (size_t) k + (size_t) i] << 16;
                    std::memcpy(&x[(size_t) i], &u, 4);
                }
                quantize_row_q4_K_ref(x.data(), dst + r * rb, k);
            }
        });
    for (auto& x : th) x.join();
}
bool mtp_q4k_on() {
    static const bool on = [] {
        const char* e = std::getenv("HY4_MTP_Q4K");
        return e && std::atoi(e) != 0;
    }();
    return on;
}
// (load_layer on the MTP block's thread: its BF16 matrices rounded to Q8_0 by mat())
thread_local bool t_round_bf16 = false;
thread_local int t_mtp_q8 = 0;
thread_local int t_mtp_kept = 0;
thread_local bool t_mtp_q4k = false;
// (HY4_PP: the pipeline stage the calling thread runs - 1 on pp_worker's thread alone, 0 on every other)
thread_local int t_pp_stage = 0;
// What each GPU's memory holds, by part - the web app's map of the GPUs (the VRAM lines, Model::vram_lines; the server's
// serve/gpu_map.py): every allocation on a thread is charged to its part now, which VPart sets for a scope - the dense
// weights (the default), the KV caches, the routed experts, the drafter (the MTP block, the drafts' head, DFly2), the
// buffers a prompt chunk and a token window work in (scratch's arena)
enum VramPart { kVWeights = 0, kVKv, kVPool, kVDrafter, kVPrompt, kVParts };
thread_local int t_vpart = kVWeights;
thread_local bool t_tp_cap = false;
thread_local int t_tp_cap_npool = 0;
thread_local bool t_tp_cap_ix_all = false;
thread_local const unsigned* t_tp_vbase = nullptr;
struct VPart {
    int prev;
    explicit VPart(int p) : prev(t_vpart) { t_vpart = p; }
    ~VPart() { t_vpart = prev; }
};

}  // namespace

#define CK(x)                                                                              \
    do {                                                                                   \
        const cudaError_t e_ = (x);                                                        \
        if (e_ != cudaSuccess) {                                                           \
            err = std::string(#x) + ": " + cudaGetErrorString(e_);                         \
            return false;                                                                  \
        }                                                                                  \
    } while (0)

/// A matrix on the device: rows of k inputs (ld bytes apart), n outputs; batch matrices of n rows each (3D weights)
struct Mat {
    const uint8_t* w = nullptr;
    int type = -1, k = 0, n = 0, batch = 1;
    size_t ld = 0;
    bool f32_src = false;   // (BF16 holding an F32 tensor's values - every one of them BF16's: see mat_narrow)
    explicit operator bool() const { return w != nullptr; }
};

struct Layer {
    int il = 0, gpu = -1, H = 0;
    bool swa = false, ix = false, dense = false;
    int eg = -1;                 // its Engram module (-1: none)
    float base = 1e4f;
    float *attn_norm = nullptr, *ffn_norm = nullptr, *post_attn = nullptr, *post_ffn = nullptr;
    float *q_a_norm = nullptr, *kv_a_norm = nullptr, *sinks = nullptr;
    Mat q_a, q_b, kv_a, k_b, v_b, wo, gate;
    float *hca_fn = nullptr, *hca_base = nullptr, *hca_scale = nullptr;
    float *hcf_fn = nullptr, *hcf_base = nullptr, *hcf_scale = nullptr;
    Mat ix_q_b, ix_k, ix_val, ix_gate, ix_proj;
    float *ix_k_norm = nullptr, *ix_ape = nullptr, *ix_pnorm = nullptr;
    Mat eg_kv;
    float *eg_kv_b = nullptr, *eg_gate = nullptr, *eg_lookup = nullptr, *eg_gamma = nullptr, *eg_hcs = nullptr;
    Mat ffn_gate, ffn_up, ffn_down;
    Mat router, rdown, rup, sh_gate, sh_up, sh_down;
    float* router_b = nullptr;
    uint8_t* experts = nullptr;  // the VRAM experts, a blob a slot
    size_t blob = 0, tr[3] = {0, 0, 0};
    int tg = 0, td = 0;
    int n_res = 0;               // (the plan) experts in VRAM; the others on the CPU lane
    std::vector<int> slot_of;    // each expert's slot (-1: the CPU lane's), and on the device
    int* slot_d = nullptr;
    // (HY4_LEND: experts lent a record of the idle prompt arena between prompts - slot n_res + k is lend table entry k:
    //  its blob's address in lend_h (the host's) and lend_d (the kernels', null: lending off), its expert lend_e[k]
    //  (-1: free); n_expert - n_res entries)
    unsigned long long* lend_d = nullptr;
    std::vector<unsigned long long> lend_h;
    std::vector<int> lend_e;
    int n_lend = 0;
    CpuExperts cex;              // the CPU lane's view of the layer's experts (the file's tensors)
    // the GPU fetch (Impl::Fetch): its experts' blobs in pinned RAM as the layer's GPU addresses them, each VRAM slot's
    // expert, the experts' scores (and the start's slots and scores, put back after a trial)
    bool fx_on = false;
    unsigned long long* fx_hptr = nullptr;
    uint8_t* fx_mem = nullptr;   // (its RAM copy: n_expert blobs)
    const uint8_t* fx_file[3] = {nullptr, nullptr, nullptr};   // (the lane's view of the file before it read the copy)
    size_t fx_step0 = 0;
    int* fx_owner = nullptr;
    int* fx_own = nullptr;       // host-backed helper: [n_exp] each expert's owner unit (-1: not owned here)
    float* fx_score = nullptr;
    std::vector<int> fx_slot0;
    std::vector<float> fx_score0;
    int ffe = 0;                 // an expert's width here (a tensor-parallel member's slice: its share of n_ff_exp)
    int tpm = -1;                // the tensor-parallel member whose slice this is (-1: the whole layer)
    std::vector<char> lane_e;    // (tensor parallel, member 0's: the experts no member holds, the CPU lane's; else empty)
    std::vector<char> stream_e;  // (... any member's: the ones of them it sends to its own GPU for a prompt chunk)
    // (HY4_PSTREAM: the experts outside VRAM in pinned RAM - ps_mem, ps_m blobs, expert ps_ex[slot], slot ps_of[e] (-1:
    //  in VRAM); a prompt's passes: ps_np of ps_pass experts, each pass's expert -> slot map on the GPU)
    uint8_t* ps_mem = nullptr;
    size_t ps_bytes = 0;
    int ps_m = 0, ps_pass = 0, ps_np = 0;
    std::vector<int> ps_of, ps_ex;
    std::vector<int*> ps_map;
    std::vector<const uint8_t*> ps_ptr;   // (each expert's pinned blob, null: in VRAM - the CPU lane's too)
    bool hs_peer = false;        // (helper split: cold experts on the peer GPU, not the CPU lane)
    bool partial() const {
        return !dense && !mtp && !hs_peer && (tpm < 0 ? n_res < (int) slot_of.size() : !lane_e.empty());
    }
    // expert e is the CPU lane's here (a member's slot -1 alone is another member's expert)
    bool on_lane(int e) const { return tpm < 0 ? slot_of[(size_t) e] < 0 : !lane_e.empty() && lane_e[(size_t) e] != 0; }
    int n_lane() const {
        if (tpm < 0) return (int) slot_of.size() - n_res;
        int n = 0;
        for (char c : lane_e) n += c != 0;
        return n;
    }
    // the MTP block (il == n_layer): its input norms and projection, and its output's norm (no hyper-connections)
    bool mtp = false;
    // a DFly2 draft layer: no indexer and no cache of its own - kv is its trunk layer's, the keys the drafter's lists
    bool ext = false;
    float *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;
    Mat eh_proj;
    uint16_t* kv = nullptr;      // the latent cache: rows of kv_lora + rope F16
    int ring = 0;                // its rows (0: a row a position)
    // KV streaming (an indexed layer, Options::kv_resident): kv a ring of res rows with a tag a slot, every position's
    // row in the host's rows as well; hi: one past the last position ever stored (hi <= res: the ring has not wrapped,
    // slot p is position p - read as without streaming)
    int res = 0;
    int* tag = nullptr;
    uint16_t* hrows = nullptr;
    int64_t hi = 0;
    bool wrapped() const { return res > 0 && hi > res; }
    k::KvHost hs() const { return res > 0 ? k::KvHost{tag, hrows, hidx, htag, hidx ? hres : 0} : k::KvHost{}; }
    // KV spill (Options::kv_spill): hidx / htag on this GPU (k::KvHost's), the newest tier's slots (hres); the slots
    // this layer's reads fill from the drive [fbase, fbase + fpos.size()), the position each holds (fpos), the next one
    // round (fcur), the read's stamp (gen); kv_need's lists (host memory, mapped: fgen, miss, hset, hdrop) and count
    int* hidx = nullptr;
    int* htag = nullptr;
    int hres = 0, fbase = 0, fcur = 0, gen = 0, region = -1;
    std::vector<int> fpos;
    int *fgen = nullptr, *miss = nullptr, *hset = nullptr, *hdrop = nullptr, *hcount = nullptr, *mcount = nullptr;
    float* pooled = nullptr;     // the indexer's pooled keys [max_ctx / kpool][ix_dim]
    float* ivg = nullptr;        // ... and each position's value | gate [ring][2 ix_dim]
    size_t bytes = 0;            // (the plan: its VRAM)
    // HY4_KV_GROW (Impl::grow_set): the latent cache and the VRAM experts in one allocation, the cache first - its
    // rows past the positions in use lend the room of grow_k more expert slots, just below `experts` (slots 0 ..
    // grow_k - 1 of the layer's, the others numbered after them)
    uint8_t* grow_buf = nullptr;
    int grow_k = 0;
};

struct Gpu {
    int dev = 0;
    int sH = 64, sFF = 0;       // (its scratch's most heads and widest FFN: a tensor-parallel member's share; 0: n_ff)
    double bw = 0;              // its memory's measured GB/s (a copy within it)
    double comp = 0;            // its measured compute throughput (T-ops/s under concurrent load)
    cudaStream_t s = nullptr;
    cudaEvent_t ev = nullptr;   // (the CPU lane's: its inputs copied)
    // (the layer split's hand-offs through host memory - where a peer copy is not safe, hand_off: the two pinned halves
    //  this GPU's incoming pieces pass through, each half's event of its last copy in on this GPU, and as a source the
    //  event of its last piece out)
    float* ho_buf[2] = {nullptr, nullptr};
    size_t ho_b = 0;
    cudaEvent_t ho_in[2] = {nullptr, nullptr}, ho_out = nullptr;
    std::vector<void*> allocs;
    size_t used = 0;
    size_t vbytes[kVParts] = {};   // (alloc's bytes by part: VramPart)
    // scratch()'s buffers: one allocation, carved in order (idle between forwards - the vision tower's room for a
    // picture is lent from its start: vis_encode)
    uint8_t* arena = nullptr;
    size_t arena_b = 0;
    // (carve(): cT the rows the buffers are carved for now - Tc as loaded, W in HY4_LEND's decode carve; full_b the
    //  load's carve's bytes; D_W the decode carve's (HY4_LEND); stage_b the staging slots' bytes where scratch()
    //  carved them, 0: not in the arena)
    size_t cT = 0, full_b = 0, D_W = 0, stage_b = 0;
#if defined(MAYA_HY4_RDNA_FUSED)
    void* rdna_tiles_p = nullptr;
    size_t rdna_tiles_n = 0;
#endif
    // a window's activations
    float *x = nullptr, *cur = nullptr, *post = nullptr, *xa = nullptr, *qa = nullptr, *qr = nullptr, *q = nullptr;
    float *qcat = nullptr, *kvr = nullptr, *o = nullptr, *ob = nullptr, *g = nullptr, *y = nullptr, *xf = nullptr;
    float *gu = nullptr, *hd = nullptr, *rl = nullptr, *rw = nullptr, *lat = nullptr, *latout = nullptr;
    int* ids = nullptr;
    int8_t* xq = nullptr;
    float* xd = nullptr;
    // the routed experts
    int8_t *x2q = nullptr, *ehq = nullptr;
    float *x2d = nullptr, *eh = nullptr, *ehd = nullptr, *part = nullptr;
    unsigned long long *grp_ptr = nullptr, *plan = nullptr;
    int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
    // attention
    float* ws = nullptr;
    int *pos = nullptr, *lo = nullptr, *nk = nullptr, *keys = nullptr, *knk = nullptr;
    // the indexer
    float *iq = nullptr, *ik = nullptr, *ivt = nullptr, *wt = nullptr, *score = nullptr;
    // Engram
    uint8_t* eg_rows = nullptr;
    float *eg_valid = nullptr, *eg_r = nullptr, *eg_kvo = nullptr;
    float* eg_sc = nullptr;   // (the rows' scales [T][cols]: only with a scales file)
    // the head
    float *hcur = nullptr, *logits = nullptr;
    float* route = nullptr;     // (tensor parallel: member 0's and the helpers' routing rows [lat | ids | weights])
    float* route2 = nullptr;    // (... a staggered chunk's second half's)
    int half = 0;               // (a staggered chunk: this view's half, 0 / 1)
    int row0 = 0;               // (... its rows' start: where its partials and its sums sit in the host's buffers)
    uint16_t *h16 = nullptr, *p16 = nullptr;   // (a prompt chunk's F16 partial out, its F16 sum in: [Tc][E])
    cudaStream_t s3 = nullptr;                 // (a staggered half's sums read back here, beside the other's work)
    cudaEvent_t evh0 = nullptr, evh1 = nullptr, evh = nullptr;   // (... each half's read-back done; a view's own)
    float *sc16 = nullptr, *psc16 = nullptr;   // (... their rows' factors)
    bool defer = false;         // (... its sums published only - read back by its own later step)
    // (a token window's indexer - its query, its pooled keys' scores, the picks - on a stream of its own beside the
    //  attention's query: evf the two chains' common input ready, evj the picks made; its GEMVs' int8 rows apart)
    cudaStream_t s4 = nullptr;
    cudaEvent_t evf = nullptr, evj = nullptr, evf2 = nullptr;
    // (an Engram layer's lookup rows and their GEMV on the side stream, behind the layer before's FFN partial -
    //  Impl::eg_early: evg that partial out, eve the GEMV done, eg_armed the layer evg was recorded for)
    cudaEvent_t evg = nullptr, eve = nullptr;
    int eg_armed = -1;
    bool hc_part_ready = false;
    unsigned* vbase = nullptr;   // (device [2]: {v0, xv} for CUDA-graphed TP windows)
    cudaEvent_t ev_join2 = nullptr, ev_join5 = nullptr;
    bool s2_forked = false, s5_forked = false;
    std::map<uint64_t, cudaGraphExec_t> tp_graphs;
    float* abl_r = nullptr;   // (--ablate) unit direction [n_embd] on this GPU (null when no direction is loaded)
    // (a tensor-parallel member's prefetches - Impl::pf_queue: their stream, the event each waits for, their sink)
    cudaStream_t s5 = nullptr;
    cudaEvent_t evp = nullptr;
    unsigned* pf_sink = nullptr;
    size_t pf_cap = 0;   // (the bytes its cache was measured to hold - pf_probe; 0: no prefetch on this GPU)
    int pf_early_il = -1;   // (the layer whose FFN has queued the next layer's attention matrices already)
    int pf_blocks = 0;   // (the prefetch kernel's blocks: one a multiprocessor)
    bool ixf = false, atf = false;   // (this GPU's forks: the indexer's, the window layers' - fork_wanted)
    int8_t* xq4 = nullptr;
    float* xd4 = nullptr;
    cudaStream_t s2 = nullptr;  // (... a member's side stream: the routing copied out beside its experts)
    cudaEvent_t ev2 = nullptr;
    unsigned* cnt2 = nullptr;   // (... that copy's publish tally)
    // the prompt path (a chunk of more than kMaxWin tokens): F16 activations and weight bands for cuBLAS, the experts'
    // sorted rows
    cublasHandle_t blas = nullptr;
    uint16_t *xh16 = nullptr, *wband = nullptr, *sh16 = nullptr;
    // (mm_multi's prompt GEMMs over one x: the F16 rows gemm made last in xh16 - kept only within one mm_multi call)
    bool x16_multi = false;
    const float* x16_made = nullptr;
    size_t x16_ld = 0;
    int x16_T = 0, x16_k = 0;
    // (HY4_LAT16: a prompt chunk's latent rows in F16, made once a layer for the experts' gate / up sets - lat16_cur
    //  this layer's while its sets run, else nullptr)
    uint16_t* lat16 = nullptr;
    const uint16_t* lat16_cur = nullptr;
    size_t wband_n = 0;   // (values)
    // (HY4_ATTN_SUB: a layer's dense matrices decoded to F16 once for its sub-chunks - Impl::wc_get)
    uint16_t* wcache = nullptr;
    int *bounds = nullptr, *stok = nullptr, *srow = nullptr;
    uint32_t* pf_tiles = nullptr;
    std::vector<uint32_t> h_pf_tiles;
    float* sy = nullptr;
    float* cpo = nullptr;   // (the CPU lane's sums, [Tc][n_lat])
    uint8_t* stage = nullptr;   // (a prompt's streamed experts: kStage slots of the largest blob)
    double h2d_gbs = 10.0;      // (... the copies to it, GB/s: measured at the load)
    int heads_one = -1;         // (a token window's head-by-head GEMVs in one launch: 1, 8 heads a launch: 0, -1 not
                                //  timed yet - mm_heads)
    int* pmap = nullptr;        // (... each expert's slot in them, -1: not this pass's)
    // (experts_streamed's two halves in flight: the second half's map, the copies' own stream, each half's copy done
    //  and sets done - made at its first use)
    int* pmap2 = nullptr;
    cudaStream_t cs = nullptr;
    cudaEvent_t ev_in[2] = {nullptr, nullptr}, ev_used[2] = {nullptr, nullptr};
    // (the GPU fetch: its scratch and staging slots, the copies' stream and its two events - the resolve done, the
    //  copies done)
    k::FetchScratch fxs, fxa[2];   // (fxa: the look-ahead's copies - a later layer's guessed misses; a pair by the
                                   //  layer's parity: one is listed while the other's copies may still run)
    float* fx_rl = nullptr;      // (... its router's logits on this layer's input, its picks and weights)
    int* fx_ids = nullptr;
    float* fx_rw = nullptr;
    cudaStream_t fxst = nullptr;
    cudaEvent_t fx_ev0 = nullptr, fx_ev1 = nullptr, fx_ev2 = nullptr;
    // (tensor parallel with the CPU lane: the member's own pinned routing, bounce and map; its thread streams its share)
    int* hs_ids = nullptr;
    uint8_t* hs_stage = nullptr;
    int* hs_pmap = nullptr;
    // (HY4_TP_PSTREAM_ASYNC=1: dedicated DMA stream & routing/completion events, created lazily on first prompt pass)
    cudaStream_t ps_s = nullptr;
    cudaEvent_t ps_ev_route = nullptr, ps_ev_done = nullptr;
    bool ps_pending = false;
    // ... and its attention as GEMMs: the scores, the probabilities (F16), a ring's keys in order, the picks' mask
    float *sS = nullptr, *dmask = nullptr;
    uint16_t *sP = nullptr, *kbuf = nullptr;
    size_t sS_n = 0;   // (sS's and sP's values)
    uint16_t* kpick = nullptr;   // (KV streaming) a sub-batch's picked rows side by side [kSub][top_k + kpool]
    int* plo = nullptr;          // ... and where each token's start there [kSub]
    // (several tokens: each picked position's row once - kv_pick_union's slot [max_ctx], count, list and keys)
    int *pslot = nullptr, *pcount = nullptr, *plist = nullptr, *pkeys = nullptr;

    template <typename T>
    bool alloc(T*& p, size_t n, std::string& err) {
        void* v = nullptr;
        const size_t b = std::max<size_t>(n * sizeof(T), 256);
        const cudaError_t e = cudaMalloc(&v, b);
        if (e != cudaSuccess) {
            err = "GPU " + std::to_string(dev) + ": cudaMalloc " + std::to_string(b >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
        allocs.push_back(v);
        used += b;
        vbytes[t_vpart] += b;
        p = (T*) v;
        return true;
    }
};

struct Model::Impl {
    Options o;
    Pack pk;
    Geo g;
    std::vector<Layer> L;
    std::vector<Gpu> G;
    int head_gpu = 0;
    // Heterogeneous Lead + Expert-Helper parallel split (HY4_SPLIT_HELPER):
    // Fast GPU (hs_lead) holds all dense weights + head + drafter + KV (or F16 KV streaming ring) + hot experts;
    // Large-VRAM GPU (hs_peer) holds cold experts (all 20,992 when hs_peer_all=true so hot swaps need zero peer copy).
    bool hs_on = false;
    int hs_lead = -1, hs_peer = -1;
    bool hs_peer_all = false;
    bool hs_host = false;                 // helper split: host pinned expert pool + GPU fetch for cold experts
    int hs_peer_slots = 0;                // helper split host mode: peer VRAM expert slots per MoE layer
    int hs_stage_slots = 0;               // helper split host mode: prompt stage capacity (HY4_HS_STAGE_STATIC/SLOTS)
    bool hs_static_ok = false;            // current prompt chunk's static host list fits the stage (per chunk)
    unsigned long long *hs_meta_src_h = nullptr, *hs_meta_dst_h = nullptr;   // pinned host metadata [n_layer][n_expert]
    int* hs_meta_map_h = nullptr;
    unsigned* hs_meta_nf_h = nullptr;
    unsigned long long *hs_meta_src_d = nullptr, *hs_meta_dst_d = nullptr;   // device metadata [n_layer][n_expert]
    int* hs_meta_map_d = nullptr;
    unsigned* hs_meta_nf_d = nullptr;
    cudaEvent_t hs_stage_fetch_ev = nullptr, hs_stage_done = nullptr;        // helper prompt stage events (static path)
    std::vector<Layer> HSL;              // [g.n_layer], expert-only layers on G[hs_peer]
    float* hs_req_tok = nullptr;         // mapped pinned [g.n_layer * W * (n_lat + 32)] (decode + HY4_HOT routes)
    float* hs_req_p = nullptr;           // mapped pinned [Tc * (n_lat + 32)] (prompt chunk request)
    float* hs_y = nullptr;               // mapped pinned [Tc * n_lat] (peer partial latout)
    unsigned* hs_freq = nullptr;         // mapped pinned [kLine] (lead -> peer sequence)
    unsigned* hs_fack = nullptr;         // mapped pinned [kLine] (peer -> lead sequence)
    unsigned hs_seq = 0, hs_win_v0 = 0;
    std::atomic<bool> hs_abort{false};
    std::unique_ptr<Crew> hs_crew;
    std::string hs_err;
    uint8_t* hs_swap = nullptr;          // pinned [32 * hs_blob] for hot_rebalance swaps
    size_t hs_blob = 0;
    // GPU-event profiler for helper split (HY4_HS_PROF=1, zero mid-layer syncs): [0] T==1, [1] 1<T<=W
    bool hs_prof = std::getenv("HY4_HS_PROF") != nullptr && std::atoi(std::getenv("HY4_HS_PROF")) != 0;
    cudaEvent_t hs_ev[44][6] = {};       // Lead events: 0=layer0, 1=attn1, 2=pub1, 3=hot1, 4=wait1, 5=ffn1
    cudaEvent_t hs_ev_end = nullptr;     // Lead head_tail end
    cudaEvent_t hs_pev[44][3] = {};      // Peer events: 0=wait0, 1=pull1, 2=pub1
    double hs_pt[2][9] = {};             // 0=attn, 1=rdown+pub, 2=sh+hot, 3=wait, 4=rup+post, 5=head, 6=peer_exp, 7=wall, 8=queue
    long hs_pn[2] = {0, 0};
    // Lead + Peer HIP/CUDA Graph capture for helper-split token windows (T <= W, HY4_HS_GRAPH=0 disables).
    bool hs_graph_on = [] {
        const char* e = std::getenv("HY4_HS_GRAPH");
#if defined(MAYA_USE_HIP)
        return e == nullptr || std::atoi(e) != 0;
#else
        return e != nullptr && std::atoi(e) != 0;
#endif
    }();
    bool hs_pp_on = [] {
        const char* e = std::getenv("HY4_HS_PINGPONG");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool hs_capturing = false;
    int hs_cap_npool = 0;
    struct HsGraphKey {
        int T = 0, want = 0, p_bkt = 0;
        bool abl = false;
        bool operator<(const HsGraphKey& o) const {
            if (T != o.T) return T < o.T;
            if (want != o.want) return want < o.want;
            if (p_bkt != o.p_bkt) return p_bkt < o.p_bkt;
            return abl < o.abl;
        }
    };
    std::map<HsGraphKey, cudaGraphExec_t> hs_lead_graphs;
    std::map<int, cudaGraphExec_t> hs_peer_graphs;
    void hs_graphs_clear() {
        for (auto& [k, e] : hs_lead_graphs)
            if (e) cudaGraphExecDestroy(e);
        hs_lead_graphs.clear();
        for (auto& [k, e] : hs_peer_graphs)
            if (e) cudaGraphExecDestroy(e);
        hs_peer_graphs.clear();
    }
    // the layer split's hand-offs from G[a] to G[b]: xfer[a * G.size() + b] (peer_setup) - kXPeer a peer copy (peer
    // access on, a test copy arrived right), kXDriver the same call without peer access (the driver's own route, its
    // test copy right), kXHost through pinned host memory (hand_off)
    static constexpr uint8_t kXPeer = 0, kXDriver = 1, kXHost = 2;
    std::vector<uint8_t> xfer;
    int n_bad_drafts = 0;   // (drafts stopped at a step with no top token: its logits not finite - #1084)
    Mat out;
    float *out_norm = nullptr, *hh_fn = nullptr, *hh_base = nullptr, *hh_scale = nullptr;
    // the trunk's final state of each position (ring rows of E: the MTP block's input a position later), and the MTP
    // block (Options::mtp) with its buffers on the head GPU
    float* hring = nullptr;
    Layer M;
    Mat out_draft;   // (the output head rounded to Q8_0 for the drafts' top token: half the bytes a draft step reads)
    float *mtp_in = nullptr, *mtp_cur = nullptr, *mtp_hin = nullptr, *mtp_out = nullptr, *mtp_top = nullptr;
    float* h_emb = nullptr;              // pinned [Tc][E]: the MTP block's embeddings
    // tensor parallel: a prompt chunk's MTP pass on its own scratch and stream of the head's GPU (hm), queued by its own
    // thread, beside the next chunk's layers: ev_hin its inputs ready, ev_mtp the pass done, ev_emb its embeddings
    // copied (HY4_MTP_SYNC=1: in line, as before)
    Gpu hm;
    bool mtp_async = false;
    bool mtp_own = false;                // (the plan's: that scratch is counted on the head's GPU - tensor_split)
    std::vector<double> free0;           // each GPU's free VRAM as the plan first read it (a plan run again: the same)
    // (#1026) the reserve held for the whole run: what each GPU's start and requests allocate after the plan, read from
    // the pack's vram-late.txt by the plan and kept free beside the reserve (src/core/vram_late.hpp; HY4_LATE_FILE /
    // HY4_LATE_MB or MAYA_VRAM_LATE_*); an integrated GPU (its free figure is the RAM's) is not measured
    maya::vramlate::Tracker late;
    std::vector<int> late_devs;
    std::string room_out;                // (--room-report's measurement: Model::room_report)
    std::atomic<bool> emb_pending{false};   // (a queued pass's copy of h_emb maybe still in flight)
    cudaEvent_t ev_hin = nullptr, ev_mtp = nullptr, ev_emb = nullptr;
    std::unique_ptr<Crew> mtp_crew;
    std::string mtp_err;
    std::vector<int> mtp_ids;
    bool mtp_pending = false;   // (a pass queued since the last settle - a wait for nothing costs a draft round ~1 ms)
    void mtp_settle() {   // (the queued pass enqueued, and the head's stream after it)
        if (!mtp_async || !mtp_pending) return;
        mtp_pending = false;
        mtp_crew->wait();
        cudaSetDevice(G[(size_t) head_gpu].dev);
        cudaStreamWaitEvent(G[(size_t) head_gpu].s, ev_mtp, 0);
    }
    // The DFly2 drafter (Options::dfly2; the pack's dfly_* lines and model.dfly_layers.* tensors), on the head's GPU:
    // n dense layers, layer i reading trunk layer tgt[i]'s latent cache and the picks that layer's indexer made for the
    // last accepted position; the fusion of the trunk's last state into the query block's first row, the final norm
    // and the hidden correction before the head.  One pass proposes up to W - 1 tokens.
    struct Dfly {
        bool on = false;
        bool fuse012 = false, lc = false, sample_from_anchor = false, own_lm_head = false, conf_head = false,
             conf_with_lc = false, tp_shadow = false;
        int n = 0, H = 0, mask = -1, n_def = 5, ff = 0, ldk = 0, lc_rank = 0, lc_slots = 0;
        std::vector<int> tgt;
        std::vector<Layer> L;
        float *enorm = nullptr, *hnorm = nullptr, *fgate = nullptr, *fgate1 = nullptr, *fgate2 = nullptr,
              *fin_norm = nullptr, *c_hnorm = nullptr, *c_enorm = nullptr, *conf_w = nullptr, *conf_b = nullptr;
        Mat eh_proj, c_gate, c_up, c_down, c_out, lm_head;
        std::vector<float> slot_scale;
        // the block's rows [W][E] (x), its first row's embedding (e0), a 2 E input row (in), a row (t), the normed
        // states [W][E] (h), the correction's gate | up (cg) and product (ch), logit correction's low-rank vector and
        // delta, the FFN's own scratch (gu, hd), top1 + confidence head's 3 floats (top)
        float *x = nullptr, *e0 = nullptr, *in = nullptr, *t = nullptr, *h = nullptr, *cg = nullptr, *cg_h = nullptr,
              *ch = nullptr, *lc_low = nullptr, *lc_delta = nullptr, *gu = nullptr, *hd = nullptr, *top = nullptr;
        float* ws = nullptr;                    // (the attention's partial sums, when the GPU's own is too small)
        float* h_emb = nullptr;                 // pinned [W][E]
        // tensor parallel shadow KV & picks staging (member 0 -> pinned host -> head_gpu)
        uint8_t* h_kv = nullptr;                // pinned [n][Tc][kv_rb()]
        int *h_snap = nullptr, *h_snap_nk = nullptr;   // pinned [n][W][maxk], [n][W]
        cudaEvent_t ev_tp = nullptr, ev_h2d = nullptr;
        cudaStream_t s_h2d = nullptr;
        bool h2d_pending = false;
        int tp_snap_nr = 0;
        // GPU-resident embedding table (optional, when head_gpu has free VRAM) + CUDA graph state for zero-sync drafting
        uint8_t* tok_d = nullptr;
        int *ctl = nullptr, *h_ctl = nullptr, *d_ids = nullptr, *h_ids = nullptr, *am_idx = nullptr;
        float *hl_tmp = nullptr, *d_conf = nullptr, *h_conf = nullptr, *am_val = nullptr;
        cudaGraphExec_t graphs[W + 1] = {};
        bool graph_seen[W + 1] = {};
        bool graph_fail[W + 1] = {};
        // each trunk layer's picks of its last window's rows [n][W][maxk] and their counts [n][W] (device), the
        // window's first position and rows (a prompt chunk: its last row alone); the query block's lists (device)
        int *snap = nullptr, *snap_nk = nullptr, *keys = nullptr, *nk = nullptr;
        uint16_t* pick = nullptr;                   // (tiered) the drafter's picked rows gathered from ring + host
        int* dplo = nullptr;                        // ... and where each token's rows start there [W]
        int64_t snap_p0 = -1;
        int snap_T = 0;
        const int *cur_keys = nullptr, *cur_nk = nullptr;   // (the layer in flight: attn_core's external keys)
        size_t vram = 0;
        long long rounds = 0;
        int slot(int il) const {
            for (int i = 0; i < n; ++i)
                if (tgt[(size_t) i] == il) return i;
            return -1;
        }
    } df;
    const char* dfly_dump = std::getenv("HY4_DFLY_DUMP");   // (tests: one draft round's inputs and states, dfly_draft)
    // the CPU lane (the plan put some experts there): its threads, and the pinned rows the FFNs hand it
    std::unique_ptr<Lane> lane;
    std::thread placer;               // (place_experts in the background: the CPU lane's experts over the NUMA nodes)
    std::atomic<bool> placer_stop{false};
    // (the CPU lane's most routed experts re-coded at 4 bits in spare RAM, by q4x_builder from the routing counts)
    std::thread q4x_builder;
    std::mutex cnt_mu;   // (prof_cnt: the engine's thread counts, q4x_builder copies)
    std::atomic<int64_t> q4x_made{0}, q4x_bytes{0};
    // (HY4_PP: the host's buffers and scalars of a layer's FFN on the prompt path - a set a pipeline stage, sh[0]
    //  every thread's but stage 1's (pp_worker: sh[1]), shost() the calling thread's.  Without HY4_PP only sh[0] is
    //  allocated or used: the buffers as before)
    struct StageHost {
        int* h_ids = nullptr;
        float *h_w = nullptr, *h_lat = nullptr, *h_cpu = nullptr;
        int* d_ids = nullptr;
        float *d_w = nullptr, *d_lat = nullptr, *d_cpu = nullptr;
        bool mapped = false;
        uint8_t* h_stage = nullptr;    // (pinned: a pass of streamed experts, kStage blobs)
        int* h_pmap = nullptr;
        int* h_pmap2 = nullptr;        // (HY4_STREAM_PIPE: experts_streamed's second half's map)
        std::vector<CpuEntry> lane_entries;
        int route_side = -1;           // (a prompt chunk's layer timed for the route's rates: 0 lane, 1 stream; route_add)
        double route_amount = 0;       // (... its lane entries / its streamed MB)
        int eg_slot = 0;               // (HY4_PP: the Engram set engram() reads - 1: pp.eg2's, an odd chunk's)
        Stats st;                      // (stage 1's counts, into the engine's at the forward's end)
    } sh[2];
    StageHost& shost() { return sh[t_pp_stage]; }
    Stats& sst() { return t_pp_stage ? sh[1].st : st; }   // (HY4_PP: the counts the calling thread adds to)
    const double ev_poll_s = (double) lane_waits().ev_poll_us * 1e-6;   // (0: asleep on the event at once)
    // (HY4_PP: a pipelined forward in flight - both stages' threads call into the CPU lane: pp_lane_mu serialises
    //  lane->parallel_for and cpu_experts, which upstream otherwise calls from the one engine thread)
    std::atomic<bool> pp_live{false};
    std::mutex pp_lane_mu;
    // the expert profile: uint32 [n_layer][n_expert] routings - read (Options::profile: the most routed stay in VRAM),
    // counted where the routes reach the host (the CPU lane's layers, every layer with Options::profile_out) and
    // written back (with the read ones) by save_profile
    std::vector<uint32_t> prof_in, prof_cnt;
    // HY4_HOT (on by default; HY4_HOT=0 off): in a layer whose routed experts a GPU holds only some of, the ones in
    // VRAM follow what the answers route to.  Each expert's score is its picks by the answers' kept tokens (the token
    // path's; a prompt's routing predicts an answer's poorly), older picks fading over `horizon` tokens.  The experts
    // move only between requests (idle()): an answer - its prompt and its decode - runs on one placement, and the
    // lowest scored experts in VRAM then give their slots to higher scored CPU-lane ones (by more than ratio x +
    // margin picks: a copy costs more than a few lane runs; at most `max_swaps`, by default all such).  A drafted
    // token's routes count once it is kept (a token window's rows wait in `pend` until the next forward's start or
    // the answer's end - Model::answered - says which were kept), so the placement does not depend on the drafts:
    // drafting on or off, the same answers.  A start places each layer's highest scored experts in VRAM by the scores
    // of `file` (else Options::profile's most routed, else the first ones).  The file is frozen: written only by a
    // start that found none (it learns from its answers, written with the profile after each) or that is asked to
    // learn (HY4_HOT_LEARN=1; maya --speed-calibration removes the file) - so every start of a PC begins as the one
    // before and the same requests give the same tokens.  Which experts the GPU computes moves the sums' rounding, so
    // the text differs from without it (measured: no further from the full model).  Off where it has nothing to move
    // (no layer with experts both in VRAM and on the CPU lane); tensor parallel: asked for only (HY4_HOT=1: its start
    // placement)
    struct Hot {
        bool on = false, quiet = false, log = false, loaded = false;
        bool asked = false;            // (HY4_HOT=1 set)
        bool learn = false;            // the file written (none was read, or HY4_HOT_LEARN=1)
        bool seeded = false;           // (the scores are HY4_HOT_SEED's: this PC has no file of its own)
        bool want = false;             // (on, but held off for the GPU fetch's trial: Model::load's lane turn has it)
        bool rec = false;              // (this forward is a token window: its rows' routes go to pend)
        int max_swaps = 1 << 30;
        double horizon = 1024.0, margin = 2.0, ratio = 1.25;
        std::string file;
        std::vector<float> score;      // [n_layer][n_expert]
        std::vector<uint32_t> win;     // [n_layer][n_expert] kept tokens' picks since the last fold
        std::vector<int> pend;         // [n_layer][W][n_used] the last token window's routes, counted once kept
        std::vector<char> pend_on;     // [n_layer] (the window's rows of that layer are in pend)
        int64_t pend_pos = 0;          // (the window's first position)
        int pend_T = 0;                // (... and its rows)
        int64_t win_tokens = 0, win_picks = 0, win_hits = 0;
        int64_t swaps = 0, picks = 0, hits = 0, rounds = 0;
        double swap_s = 0;
    } hot;
    std::atomic<bool> placing{false};   // (the placer thread places the CPU lane's experts' pages meanwhile)
    size_t stage_blob = 0;              // (h_stage's blob size)
    double copy_gbs = 15.0;       // ... the copies into the bounce, GB/s (measured, EMA)
    int* h_who = nullptr;         // (pinned: the GPU fetch's entries of the CPU lane, a token window's)
    // tensor parallel (Options::tp > 1, hy4_tp.hpp): the members (indexes into G), each one's layer slices; the pinned
    // mapped buffers - each member's partial [Tc][E] and its counter (kLine words apart), the host's sum and counter,
    // member 0's final state for a head GPU of its own and its counter - and each member's publish tally (device)
    static constexpr int kLine = 16;
    int tp = 0;
    std::vector<int> mem;
    std::vector<std::vector<Layer>> TL;
    float *tp_part = nullptr, *tp_sum = nullptr, *tp_xo = nullptr;
    unsigned *tp_fout = nullptr, *tp_fin = nullptr, *tp_fx = nullptr;
    int tp_hand_m = -1;
    // Direct GPU-to-GPU P2P Reduce-Scatter + All-Gather for small decode windows (auto-detected via cudaDeviceCanAccessPeer)
    bool tp_p2p_on = false;
    int tp_p2p_attn_max_t = 3;
    int tp_p2p_ffn_max_t = 3;
    k::P2PArgs tp_p2p{};
    bool p2p_sync(int T, bool is_ffn) const {
        const int lim = is_ffn ? tp_p2p_ffn_max_t : tp_p2p_attn_max_t;
        return tp_p2p_on && T >= 1 && T <= lim && !staggered(T);
    }
    bool tp_route_q8() const {
        static const bool on = !(std::getenv("HY4_TP_ROUTE_Q8") && std::atoi(std::getenv("HY4_TP_ROUTE_Q8")) == 0);
        return on && (g.n_lat & 127) == 0 && (g.n_used & 3) == 0;
    }
    unsigned *tp_vbase = nullptr, *tp_eg_flag = nullptr;
    const bool tp_graph_on = !(std::getenv("HY4_TP_GRAPH") && std::atoi(std::getenv("HY4_TP_GRAPH")) == 0);
    // the output head over the members and the head's GPU (the plan's choice: head_tp): member j the vocabulary's rows
    // [j head_rows, (j + 1) head_rows), the head's GPU the rest (its share its memory's speed against a member's); each
    // its own hc_head / output_norm of the window's last rows, its rows' logits straight into the caller's buffer, then
    // its counter (tp_fhead, kLine words apart) - the same logits as the one GPU's (a row's sum is its own)
    bool head_tp = false;
    int head_rows = 0;
    // (with head_tp: each part of a wanted row - the members' rows, then the head GPU's - its top value and index,
    //  [part][W][2] in page-locked mapped memory that row_top writes; tops_n: the rows the last forward left there)
    float* h_top = nullptr;
    float* h_samp = nullptr;
    float* h_topk = nullptr;
    int tops_n = 0;
    int samps_n = 0;
    int topk_n = 0;
    int last_topk = 0;
    const Model::SampleSpec* cur_samp = nullptr;
    // a wanted row's top token from its parts' (in the vocabulary's order: of equal values the lower index); -1: a part
    // had a NaN or nothing above -inf - the caller's own walk over the row
    int row_top(int r) const {
        if (r < 0 || r >= tops_n || h_top == nullptr) return -1;
        const int nparts = head_tp ? (tp + 1) : 1;
        float best = 0.0f;
        int bi = -1;
        for (int p = 0; p < nparts; ++p) {
            const float* q = h_top + ((size_t) p * W + (size_t) r) * 2;
            int id;
            std::memcpy(&id, q, 4);
            if (id < 0) return -1;
            if (bi < 0 || q[1] > best) best = q[1], bi = id;
        }
        return bi;
    }
    Model::SampleRow row_sample(int r, float temperature, int draft_id) const {
        Model::SampleRow out;
        if (r < 0 || r >= samps_n || h_samp == nullptr || !(temperature > 0.0f)) return out;
        const int nparts = head_tp ? (tp + 1) : 1;
        double mx = -INFINITY, dlog = -INFINITY;
        float g1 = -INFINITY, g2 = -INFINITY;
        int id1 = -1, id2 = -1;
        auto push = [&](float v, int id) {
            if (id < 0 || id == id1 || id == id2) return;
            if (id1 < 0 || v > g1 || (v == g1 && id < id1)) {
                g2 = g1;
                id2 = id1;
                g1 = v;
                id1 = id;
            } else if (id2 < 0 || v > g2 || (v == g2 && id < id2)) {
                g2 = v;
                id2 = id;
            }
        };
        for (int p = 0; p < nparts; ++p) {
            const float* q = h_samp + ((size_t) p * W + (size_t) r) * 8;
            int aid = -1, pi1 = -1, pi2 = -1;
            std::memcpy(&aid, q + 7, 4);
            if (aid < 0) return out;
            if ((double) q[0] > mx) mx = (double) q[0];
            if ((double) q[2] > dlog) dlog = (double) q[2];
            std::memcpy(&pi1, q + 4, 4);
            std::memcpy(&pi2, q + 6, 4);
            push(q[3], pi1);
            push(q[5], pi2);
        }
        if (id1 < 0 || !std::isfinite(mx)) return out;
        const double inv_t = 1.0 / (double) temperature;
        double z = 0.0;
        for (int p = 0; p < nparts; ++p) {
            const float* q = h_samp + ((size_t) p * W + (size_t) r) * 8;
            if (std::isfinite(q[0]) && q[1] > 0.0f) z += (double) q[1] * std::exp(((double) q[0] - mx) * inv_t);
        }
        if (!(z > 0.0) || !std::isfinite(z)) return out;
        out.p_draft = (draft_id >= 0 && std::isfinite(dlog)) ? std::exp((dlog - mx) * inv_t) / z : 0.0;
        out.draw_all = id1;
        out.draw_skip = (draft_id >= 0 && id1 == draft_id) ? (id2 >= 0 ? id2 : id1) : id1;
        out.ok = true;
        return out;
    }
    float last_samp_temp = 0.0f;
    k::DraftIds last_samp_drafts{};
    bool row_topk(int r, std::vector<std::pair<int, float>>& out) const {
        out.clear();
        if (r < 0 || r >= topk_n || h_topk == nullptr || last_topk <= 0) return false;
        const int nparts = head_tp ? (tp + 1) : 1;
        out.reserve((size_t) nparts * (size_t) last_topk);
        for (int p = 0; p < nparts; ++p) {
            const float* q = h_topk + ((size_t) p * W + (size_t) r) * 130;
            int cnt = -1;
            std::memcpy(&cnt, q, 4);
            if (cnt < 0) return false;
            if (cnt > 64) cnt = 64;
            for (int i = 0; i < cnt; ++i) {
                int id = -1;
                std::memcpy(&id, q + 2 * (i + 1), 4);
                out.push_back({id, q[2 * (i + 1) + 1]});
            }
        }
        return !out.empty();
    }
    struct HeadPart {
        Mat w;
        float *norm = nullptr, *fn = nullptr, *base = nullptr, *scale = nullptr;
    };
    std::vector<HeadPart> head_m;
    unsigned* tp_fhead = nullptr;
    // ... and the drafts' head (its Q4_K copy) the same way (draft_tp): a draft step's state goes to the host (tp_dh,
    // counter tp_fdh), every member takes its rows' top value and sum from there (tp_dr [member][16], counters tp_fdr),
    // the head's GPU its own rows', and the host makes the token and its probability of them.  The members are idle
    // while the MTP block drafts, and the head is the larger part of a draft step's bytes.
    bool draft_tp = false;
    std::vector<Mat> draft_m;
    Mat out_draft_own;
    float *tp_dh = nullptr, *tp_dr = nullptr;
    unsigned *tp_fdh = nullptr, *tp_fdr = nullptr, *dh_cnt = nullptr;
    std::vector<float*> d_res;
    unsigned tp_dseq = 0;
    // a prompt chunk's sums by blocks of rows (kBlk at most): each part's block b's counter (tp_bout, [part][kBlk]),
    // the host's (tp_bin, [kBlk]) - a block summed as soon as every part's has come, read back as soon as it is summed
    static constexpr int kBlk = 16;
    static constexpr int kSumThreads = 16;   // (the host's sums: threads at most)
    unsigned *tp_bout = nullptr, *tp_bin = nullptr;
    // ... in F16 (half the bytes over PCIe and through the host's memory): each part's rows [part][Tc][E] and their
    // factors [part][Tc], the sum's and its factors (HY4_TP_F32: the F32 sums)
    uint16_t *tp_part16 = nullptr, *tp_sum16 = nullptr;
    float *tp_pscale = nullptr, *tp_sscale = nullptr;
    const bool f16_sums = std::getenv("HY4_TP_F32") == nullptr;
    // 16-bit BF16 wire for T <= W TP all-reduces (halves PCIe + host sum traffic; HY4_TP_W_F32=1 disables)
    const bool w_bf16_env = std::getenv("HY4_TP_F32") == nullptr &&
                            !(std::getenv("HY4_TP_W_F32") && std::atoi(std::getenv("HY4_TP_W_F32")) != 0);
    bool use_w_bf16() const { return w_bf16_env && sum_stream && sum_all && model_sum; }
    int blk_rows() const { return std::max(64, (Tc + kBlk - 1) / kBlk); }
    const bool blocked = std::getenv("HY4_TP_ONE_BLOCK") == nullptr;   // (HY4_TP_ONE_BLOCK: a chunk's sum in one piece)
    std::vector<unsigned*> tp_cnt;
    unsigned tp_seq = 0, tp_xseq = 0;
    bool tp_broken = false;
    std::atomic<bool> tp_abort{false};
    std::unique_ptr<Crew> crew;
    std::unique_ptr<Summer> summer;
    bool head_member() const { return tp > 1 && head_gpu == mem[0]; }
    // the expert helpers (the GPUs outside the members - the main one among them): w units of every MoE layer's expert
    // slices each (its memory's speed against a member's), their layers [unit][layer]; the units over all (members 1
    // each): U.  Member 0 hands them each MoE layer's routing (tp_route, its counter tp_froute): their latent sums join
    // the FFN's (only its latent part)
    struct Helper {
        int gi = 0, w = 0, unit0 = 0;
        std::vector<std::vector<Layer>> L;
        unsigned* cnt = nullptr;
        std::map<int, cudaGraphExec_t> graphs;
    };
    std::vector<Helper> hel;
    int U = 0;
    // A layer's routed experts unsplit (tp_unsplit[layer]), expert e unit tp_own[layer n_expert + e]'s alone: where the
    // slices would leave a tenth or more of zero blocks (experts of 6 blocks over 4 units: 2 blocks a slice held for
    // 1.5 used, a third more VRAM and work; over 5 units: two thirds).  HY4_TP_EXPERTS=slices|unsplit: one way.
    std::vector<char> tp_unsplit;
    std::vector<int> tp_own;
    // Exact heterogeneous block partition of routed experts (tp_ex_bv > 0): member m owns tp_ex_bm_m[m] blocks
    // starting at tp_ex_mb0[m], each helper h owns tp_ex_bh[h] blocks starting at tp_ex_b0[h], summing exactly to
    // n_ff_exp / bv (zero padding, zero binomial load imbalance, compute+bandwidth-balanced across arbitrary GPU mixes).
    int tp_ex_bv = 0, tp_ex_bm = 0;
    std::vector<int> tp_ex_mb0, tp_ex_bm_m, tp_ex_b0, tp_ex_bh;
    // ... and where the members do not hold every expert: tp_cap[member] of each layer's experts each (the plan's, by
    // its VRAM), the most routed first; the others no member's (tp_own below 0): member 0's CPU lane computes them for
    // a token, and a prompt chunk's go over PCIe as on the layer split, a share of them to each member's GPU
    std::vector<int> tp_cap;
    const std::vector<Layer>& lane_layers() const { return tp > 1 ? TL[0] : L; }
    std::vector<Layer>& lane_layers() { return tp > 1 ? TL[0] : L; }
    // (a member's staging slots as its last pass left them: the layer whose experts they hold and how many, -1 where
    //  the layer took several passes; a chunk's second half finds the first half's experts there)
    int stg_il[16], stg_np[16];
    bool stage_reuse_reported = false;   // (member 0 only)
    bool tp_ps_on = false;               // (HY4_TP_PSTREAM=1: TP pinned RAM pool ready)
    bool tp_ps_async = false;            // (HY4_TP_PSTREAM_ASYNC=1: overlap TP pinned DMA with resident experts)
    bool tp_ps_reported = false;         // (member 0 only)
    bool tp_hot_on = [] { const char* v = std::getenv("HY4_TP_HOT"); return v && std::strcmp(v, "1") == 0; }();
    int tp_own_most() const { return (g.n_expert + U - 1) / U; }   // (the experts a unit holds at most)
    bool unsplit_experts(int il) const { return (size_t) il < tp_unsplit.size() && tp_unsplit[(size_t) il] != 0; }
    // the blocks a unit's slice of layer il's experts holds, and the blocks an expert is (0: not a routed layer)
    int slice_blocks(int il, int& B) const {
        const Tensor* td = pk.get("blk." + std::to_string(il) + ".ffn_down_exps.weight");
        const int bv = td ? std::max(iq::block_values(type_id(td->type)), 64) : 0;
        B = bv > 0 ? g.n_ff_exp / bv : 0;
        return B > 0 && U > 0 ? (U >= B ? 1 : (B + U - 1) / U) : 0;
    }
    void pick_unsplit_experts() {
        const char* e = std::getenv("HY4_TP_EXPERTS");
        tp_unsplit.assign((size_t) g.n_layer, 0);
        for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
            if (tp_ex_bv > 0) {
                tp_unsplit[(size_t) il] = 0;
                continue;
            }
            int B = 0;
            const int c = slice_blocks(il, B);
            if (c == 0) continue;
            const bool pad = U < B && c * U * 10 >= B * 11;
            tp_unsplit[(size_t) il] = e && !std::strcmp(e, "unsplit") ? 1 : e && !std::strcmp(e, "slices") ? 0 : pad;
        }
    }
    // a unit's share of layer il's routed experts' bytes, w units side by side
    double expert_share(int il, int w) const {
        if (unsplit_experts(il)) return (double) std::min(g.n_expert, w * tp_own_most()) / g.n_expert;
        if (tp_ex_bv > 0 && w == 1) return (double) tp_ex_bm / (double) (g.n_ff_exp / tp_ex_bv);
        int B = 0;
        const int c = slice_blocks(il, B);
        return c == 0 || U >= B ? (double) w / std::max(1, U) : std::min(1.0, (double) w * c / B);
    }
    // the unsplit experts' units: each layer's experts dealt round the units from the most routed down (the profile's
    // counts; none: by index), so every unit holds as many and as much of the routing as the next
    void deal_unsplit_experts() {
        tp_own.assign((size_t) g.n_layer * g.n_expert, 0);
        std::vector<int> order((size_t) g.n_expert);
        int n = 0, first = -1;
        for (int il = 0; il < g.n_layer; ++il) {
            if (!unsplit_experts(il)) continue;
            for (int e = 0; e < g.n_expert; ++e) order[(size_t) e] = e;
            if (hot.loaded && (size_t) (il + 1) * g.n_expert <= hot.score.size()) {   // (HY4_HOT's file)
                const float* c = hot.score.data() + (size_t) il * g.n_expert;
                std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return c[x] > c[y]; });
            } else if ((size_t) (il + 1) * g.n_expert <= prof_in.size()) {
                const uint32_t* c = prof_in.data() + (size_t) il * g.n_expert;
                std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return c[x] > c[y]; });
            }
            if (tp_cap.empty()) {
                for (int r = 0; r < g.n_expert; ++r) tp_own[(size_t) il * g.n_expert + (size_t) order[(size_t) r]] = r % U;
            } else {   // (round the members that still have room; none: no member's)
                std::vector<int> left = tp_cap;
                int m = 0, open = 0, none = 0;
                for (int c : left) open += c > 0;
                for (int r = 0; r < g.n_expert; ++r) {
                    int u = -1;
                    for (int t = 0; t < tp && open > 0 && u < 0; ++t, m = (m + 1) % tp)
                        if (left[(size_t) m] > 0) u = m;
                    if (u >= 0) {
                        if (--left[(size_t) u] == 0) --open;
                        m = (u + 1) % tp;
                    }
                    // (no member's: -1 - the member that sends it to its GPU for a prompt chunk, in turn)
                    tp_own[(size_t) il * g.n_expert + (size_t) order[(size_t) r]] = u >= 0 ? u : -1 - (none++ % tp);
                }
            }
            if (first < 0) first = il;
            ++n;
        }
        if (n == 0) return;
        int B = 0;
        const int c = slice_blocks(first, B);
        char buf[320], why[160] = "";
        if (!tp_cap.empty())
            std::snprintf(why, sizeof why, " (as many of a layer's on each as its VRAM takes, the most routed first)");
        else if (U < B && c * U > B)
            std::snprintf(why, sizeof why, " (slices would hold %d of an expert's %d blocks each: %.0f%% "
                          "more VRAM and work)", c, B, 100.0 * c * U / B - 100.0);
        std::snprintf(buf, sizeof buf, "INFO tensor parallel: %d layers' routed experts unsplit, each on one of the %d "
                      "GPUs%s", n, U, why);
        info.push_back(buf);
    }
    float* tp_route = nullptr;
    unsigned* tp_froute = nullptr;
    float* tp_route2 = nullptr;      // (a staggered chunk's second half's routing, and its counter)
    unsigned* tp_froute2 = nullptr;
    const uint8_t* tok_embd = nullptr;   // (host: the file's rows, decoded a token at a time - tok_row)
    int tok_type = -1;
    size_t tok_ld = 0;
    const uint8_t* eg_table = nullptr;   // (host: the Engram table's F8 or BF16 rows)
    size_t eg_bytes = 0;
    size_t eg_elem_bytes() const {
        const Tensor* tt = pk.get("per_layer_token_embd.weight");
        return tt && tt->type == "BF16" ? 2 : 1;
    }
    std::thread eg_populator;            // (its pages mapped in the background)
    int ring = 0;
    int Tc = W;                          // a forward's chunk at most (the prompt path's; W: the token path's alone)
    int64_t end = 0;
    // the MTP block's cache rows made from the trunk's states: positions [0, mtp_done) (a token window leaves its rows to
    // the next draft's first step, which makes them together with its own: one MTP forward a round, not two)
    int64_t mtp_done = 0;
    std::vector<int> tokens;             // the sequence so far (Engram's n-gram history)
    // the lowest position the sliding-window rings (and hring) may still hold: a rewind moves `end` back, but the
    // slots of the positions below the old end - ring were overwritten when the sequence was read (#1091)
    int64_t ring_lo = 0;
    // restore points (Options::snap_every, hy4_snap.hpp): slot i keeps the point (i + 1) * snap_every - each
    // sliding-window layer's rows of the n_swa positions before it, then the head's state a position before (the MTP
    // block's first input) - in pinned host memory (snap_host[i], snap_bytes; kept once allocated)
    std::vector<SnapPoint> snaps;
    std::vector<uint8_t*> snap_host;
    size_t snap_bytes = 0;
    bool snap_setup(std::string& err) {
        if (o.snap_every <= 0) return true;
        if (o.snap_every % g.ix_kpool || o.snap_every < g.n_swa || g.ix_kpool > g.n_swa) {
            err = "--snap-every " + std::to_string(o.snap_every) + ": a multiple of " + std::to_string(g.ix_kpool) +
                  ", at least " + std::to_string(g.n_swa);
            return false;
        }
        // (rows a restore point does not hold: tensor parallel's rings, the DFly2 drafter's caches, the indexed layers'
        //  rows when they are streamed - a start with one of these keeps none, and says so)
        const char* why = tp > 1 ? "tensor parallel" : o.dfly2 ? "the DFly2 drafter" : nullptr;
        for (const Layer& l : L)
            if (!why && l.res > 0) why = "KV streaming";
        if (why) {
            info.push_back(std::string("INFO restore points: off with ") + why + " (--snap-every keeps none there)");
            return true;
        }
        size_t b = sizeof(float) * (size_t) g.n_embd;
        for (const Layer& l : L)
            if (l.ring > 0) b += (size_t) g.n_swa * kv_rb();
        snap_bytes = b;
        snaps.assign((size_t) (o.max_ctx / o.snap_every), SnapPoint{});
        snap_host.assign(snaps.size(), nullptr);
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "INFO restore points: every %d positions, %.1f MB each in pinned host memory (%.2f GB at the full "
                      "context)",
                      o.snap_every, (double) snap_bytes / 1e6, (double) snap_bytes * (double) snaps.size() / 1e9);
        info.push_back(buf);
        return true;
    }
    // rows [a, a + n) of a ring of `ring` rows of rb bytes to (out) or from the host (n <= ring: two runs at most)
    bool snap_copy(uint8_t* dev, size_t rb, int64_t a, int n, uint8_t* host, cudaStream_t s, bool out,
                   std::string& err) {
        for (int d = 0; d < n;) {
            const int64_t r0 = (a + d) % ring;
            const int run = (int) std::min<int64_t>(n - d, ring - r0);
            if (out)
                CK(cudaMemcpyAsync(host + (size_t) d * rb, dev + (size_t) r0 * rb, (size_t) run * rb,
                                   cudaMemcpyDeviceToHost, s));
            else
                CK(cudaMemcpyAsync(dev + (size_t) r0 * rb, host + (size_t) d * rb, (size_t) run * rb,
                                   cudaMemcpyHostToDevice, s));
            d += run;
        }
        return true;
    }
    // before a window at q (the positions before it are the sequence's): the points the rings still hold, each copy
    // queued on its layer's stream ahead of the window that may write over the rows
    bool snap_take(int64_t q, std::string& err) {
        if (snaps.empty()) return true;
        const int n = g.n_swa, step = o.snap_every;
        int dev0 = 0;
        CK(cudaGetDevice(&dev0));
        for (int64_t s = snap_first(q, ring_lo, ring, n, step); s <= q; s += step) {
            const size_t i = (size_t) (s / step - 1);
            if (i >= snaps.size()) break;
            if (snaps[i].at == s) continue;   // (held: this sequence's - another's was dropped)
            uint8_t*& host = snap_host[i];
            if (!host && cudaHostAlloc((void**) &host, snap_bytes, cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                host = nullptr;
                break;   // (no pinned memory left: no more points, the rest as without them)
            }
            size_t off = 0;
            for (Layer& l : L) {
                if (l.ring <= 0) continue;
                Gpu& gp = G[(size_t) l.gpu];
                CK(cudaSetDevice(gp.dev));
                if (!snap_copy((uint8_t*) l.kv, kv_rb(), s - n, n, host + off, gp.s, true, err)) return false;
                off += (size_t) n * kv_rb();
            }
            Gpu& hg = G[(size_t) head_gpu];
            CK(cudaSetDevice(hg.dev));
            if (!snap_copy((uint8_t*) hring, sizeof(float) * (size_t) g.n_embd, s - 1, 1, host + off, hg.s, true, err))
                return false;
            snaps[i] = SnapPoint{s, snap_hash(tokens.data(), s)};
        }
        CK(cudaSetDevice(dev0));
        return true;
    }
    // the latest point at or before upto whose sequence is ids' start, put back in the rings (every stream idle first)
    // and the sequence cut there: its position.  0: none, or a CUDA error (err) - the caller reads from 0, which
    // writes the rings over
    int64_t snap_restore(const int* ids, int64_t upto, std::string& err) {
        const int64_t i = snap_pick(snaps, ids, upto, end);
        if (i < 0) return 0;
        const int n = g.n_swa;
        const int64_t s = snaps[(size_t) i].at;
        uint8_t* host = snap_host[(size_t) i];
        int dev0 = 0;
        CK(cudaGetDevice(&dev0));
        mtp_settle();
        for (Gpu& gp : G) {
            CK(cudaSetDevice(gp.dev));
            CK(cudaStreamSynchronize(gp.s));
        }
        size_t off = 0;
        for (Layer& l : L) {
            if (l.ring <= 0) continue;
            Gpu& gp = G[(size_t) l.gpu];
            CK(cudaSetDevice(gp.dev));
            if (!snap_copy((uint8_t*) l.kv, kv_rb(), s - n, n, host + off, gp.s, false, err)) return 0;
            off += (size_t) n * kv_rb();
        }
        Gpu& hg = G[(size_t) head_gpu];
        CK(cudaSetDevice(hg.dev));
        if (!snap_copy((uint8_t*) hring, sizeof(float) * (size_t) g.n_embd, s - 1, 1, host + off, hg.s, false, err))
            return 0;
        for (Gpu& gp : G) {
            CK(cudaSetDevice(gp.dev));
            CK(cudaStreamSynchronize(gp.s));
        }
        CK(cudaSetDevice(dev0));
        snap_drop(snaps, s);
        tokens.resize((size_t) s);
        end = s;
        ring_lo = snap_ring_lo(s, n);
        mtp_done = s;   // (hring holds the row before the point only: the MTP block's rows below it are left as they
                        //  are, as a rewind leaves the states written over before it)
        mtp_apos = -1;  // (no MTP anchor across a restore)
        return s;
    }
    std::unique_ptr<Vision> vis;         // the vision tower (Options::vision)
    VisionGeo vgeo;
    double vis_room = 0;                 // its room for the largest picture this start reads
    // That room is LENT, never resident: a picture is read before its prompt, when the head GPU's scratch (scratch():
    // one allocation) is idle - the tower works in its start and the bytes it used are zeroed after (vis_encode).  So
    // nothing is kept free for pictures and the plan places the experts as a start without pictures does.  Only where
    // a scratch is smaller than a picture's room (a small --chunk) is it made longer by what is missing (vis_keep:
    // tens of MB on an 8 GB card at its smallest context, not the room).  HY4_VISION_LEND=0: nothing lent - the whole
    // room kept free between pictures and allocated for each, as before.
    bool vis_lend_on = true;
    double vis_lend = 0;                 // (the plan's: the head GPU's scratch at least this large)
    double vis_keep = 0;                 // (the plan's: bytes of the main GPU a picture's room costs - 0 where lent)
    bool vis_lent = false;               // (the load's: the head GPU's scratch holds the largest picture's room)
    long long vis_lent_n = 0, vis_own_n = 0;   // (pictures read in the scratch / in an allocation of their own)
    int vis_tok = -1, vis_tok_map = -1;  // (the image token's n-gram map entry before the tower took it)
    std::vector<Model::Image> imgs;      // the request's pictures (their positions' rows)
    // the embeddings of positions p0 .. p0 + T - 1 that are a picture's image tokens: its rows (dst [T][E])
    void image_rows(int64_t p0, int T, float* dst) const {
        const int E = g.n_embd;
        for (const Model::Image& im : imgs) {
            const int64_t n = (int64_t) (im.rows.size() / (size_t) E);
            const int64_t a = std::max(p0, im.start), b = std::min(p0 + T, im.start + n);
            if (a < b)
                std::memcpy(dst + (size_t) (a - p0) * E, im.rows.data() + (size_t) (a - im.start) * E,
                            sizeof(float) * (size_t) (b - a) * E);
        }
    }
    Stats st;

    // Refusal ablation (--ablate FILE): unit direction [n_embd], scale, per-conversation on/off state.
    std::vector<float> abl_dir;
    float abl_scale = 0.0f;
    std::vector<uint8_t> abl_on;
    bool abl_suppress = false;   // true during warmup / calibration so capture and projection stay quiet
    bool ablate_loaded() const { return !abl_on.empty(); }
    bool ablating() const {
        if (abl_suppress || abl_on.empty()) return false;
        const int sq = cur_ >= 0 && cur_ < (int) abl_on.size() ? cur_ : 0;
        return abl_on[(size_t) sq] != 0;
    }
    // Applies post-norm + optional refusal ablation (or MAYA_ABLATE_CAPTURE read-out) + hc_post.
    // When !ablating(), executes the exact original fused hc_post_norm_part / hc_post_norm path (zero overhead, bit-exact).
    void hc_post_write(Gpu& gp, float* x, float* y, int T, const float* post, const float* post_w, int tpm,
                       const float* next_fn = nullptr, float* dump_out = nullptr, bool allow_part = false) {
        const int E = g.n_embd;
        cudaStream_t s = gp.s;
        if (!ablating()) {
            if (allow_part && next_fn != nullptr && !dump && !inject && T <= W) {
                gp.hc_part_ready = k::hc_post_norm_part(x, T, g.hc, E, y, post, post_w, g.eps, next_fn, hc_el(), s);
            } else {
                k::hc_post_norm(x, T, g.hc, E, y, post, post_w, g.eps, s, dump_out);
                gp.hc_part_ready = false;
            }
            return;
        }
        k::rmsnorm(y, (size_t) E, T, E, post_w, g.eps, y, (size_t) E, s);
        if (maya::ablcap::on()) {
            if (tpm <= 0) maya::ablcap::put(y, T, E, s);
        } else {
            k::project_out(y, gp.abl_r, abl_scale, E, T, s);
        }
        if (dump_out != nullptr)
            cudaMemcpyAsync(dump_out, y, sizeof(float) * (size_t) T * (size_t) E, cudaMemcpyDeviceToDevice, s);
        k::hc_post(x, T, g.hc, E, y, post, s);
        gp.hc_part_ready = false;
    }

    // ---- PR2 multi-conversation (opt-in, --parallel N; N=1 keeps the original engine byte-for-byte) ----
    // Per-slot session state: the live Impl fields below are single bare fields; seq_bind() swaps a slot's
    // set into them.  Process-wide scratch (Gpu arenas/streams, hot.win/score, df.x/e0/.../top) is shared.
    int n_seq_ = 1;                      // Model::n_seq()
    size_t cache_copies() const { return n_seq_ > 1 ? (size_t) n_seq_ : 1; }   // (PR2) cache sets to plan for; N=1 -> 1
    int cur_ = 0;                        // the bound slot
    struct SessionCache {
        uint16_t* kv = nullptr;          // latent cache (a row a position, or the SWA layer's ring)
        float* pooled = nullptr;         // indexer pooled keys
        float* ivg = nullptr;            // indexer value|gate ring
        int* tag = nullptr;              // (tiered) VRAM ring slot -> position tags
        uint16_t* hrows = nullptr;       // (tiered) rows in pinned host
        int64_t hi = 0;                  // (tiered) one past the highest position stored
    };
    struct SessionState {
        std::vector<SessionCache> caches;   // parallel to cache_layers_
        float* hring = nullptr;             // the trunk's final-state ring (MTP/draft input)
        int64_t end = 0, ring_lo = 0, mtp_done = 0, mtp_apos = -1;
        int mtp_atok = -1;
        std::vector<int> tokens;            // Engram n-gram history
        std::vector<SnapPoint> snaps;
        std::vector<uint8_t*> snap_host;
        size_t snap_bytes = 0;
        std::vector<Model::Image> imgs;
        Stats st;
        int* snap = nullptr;                // DFly2: last trunk forward's picked keys
        int* snap_nk = nullptr;
        int64_t snap_p0 = -1;               // ... and its position cursor
        int snap_T = 0;
        bool hot_rec = false;               // HY4_HOT: last token window, not yet settled
        std::vector<int> hot_pend;
        std::vector<char> hot_pend_on;
        int64_t hot_pend_pos = 0;
        int hot_pend_T = 0;
    };
    std::vector<SessionState> sessions_;
    std::vector<Layer*> cache_layers_;      // the layers whose kv/pooled/ivg/tag/hrows/hi follow the bound slot
    std::vector<uint16_t*> slot_host_;      // per-slot pinned KV host rows (freed in ~Impl)
    // A DFly2 draft layer borrows its trunk layer's latent cache; after a swap its kv/tag/... must name the bound slot's.
    void ext_rebind() {
        if (!df.on || df.tp_shadow) return;
        for (int i = 0; i < df.n && (size_t) i < df.L.size() && (size_t) i < df.tgt.size(); ++i) {
            Layer& l = df.L[(size_t) i];
            if (!l.ext) continue;
            const int tgt = df.tgt[(size_t) i];
            if (tgt >= 0 && tgt < g.n_layer) {
                const Layer& t = tp > 1 ? TL[0][(size_t) tgt] : L[(size_t) tgt];
                l.kv = t.kv; l.ring = t.ring; l.res = t.res;
                l.tag = t.tag; l.hrows = t.hrows; l.hi = t.hi;
            }
        }
    }
#define HY4_SESSION_FIELDS_PLAIN(X)   \
    X(hring,      hring)              \
    X(end,        end)                \
    X(ring_lo,    ring_lo)            \
    X(mtp_done,   mtp_done)           \
    X(mtp_apos,   mtp_apos)           \
    X(mtp_atok,   mtp_atok)           \
    X(tokens,     tokens)             \
    X(snaps,      snaps)              \
    X(snap_host,  snap_host)          \
    X(snap_bytes, snap_bytes)         \
    X(imgs,       imgs)               \
    X(st,         st)
#define HY4_SESSION_FIELDS_DF(X)      \
    X(snap,       df.snap)            \
    X(snap_nk,    df.snap_nk)         \
    X(snap_p0,    df.snap_p0)         \
    X(snap_T,     df.snap_T)
#define HY4_SESSION_FIELDS_HOT(X)     \
    X(hot_rec,    hot.rec)            \
    X(hot_pend,   hot.pend)           \
    X(hot_pend_on,hot.pend_on)        \
    X(hot_pend_pos,hot.pend_pos)      \
    X(hot_pend_T, hot.pend_T)
    void save_state(SessionState& S) {
        S.caches.resize(cache_layers_.size());
        for (size_t k = 0; k < cache_layers_.size(); ++k) {
            const Layer& l = *cache_layers_[k];
            S.caches[k] = SessionCache{l.kv, l.pooled, l.ivg, l.tag, l.hrows, l.hi};
        }
#define X(s, l) S.s = l;
        HY4_SESSION_FIELDS_PLAIN(X)
        HY4_SESSION_FIELDS_DF(X)
        HY4_SESSION_FIELDS_HOT(X)
#undef X
    }
    void apply_state(const SessionState& S) {
        for (size_t k = 0; k < cache_layers_.size() && k < S.caches.size(); ++k) {
            Layer& l = *cache_layers_[k];
            l.kv = S.caches[k].kv; l.pooled = S.caches[k].pooled; l.ivg = S.caches[k].ivg;
            l.tag = S.caches[k].tag; l.hrows = S.caches[k].hrows; l.hi = S.caches[k].hi;
        }
#define X(s, l) l = S.s;
        HY4_SESSION_FIELDS_PLAIN(X)
        HY4_SESSION_FIELDS_DF(X)
        HY4_SESSION_FIELDS_HOT(X)
#undef X
        ext_rebind();
    }
    // Allocate one more full set of caches per extra slot, after the load's ordinary allocation.  N=1 is a no-op.
    bool session_alloc(std::string& err) {
        if (n_seq_ <= 1) return true;
        cache_layers_.clear();
        auto add = [&](Layer& l) { if (l.kv != nullptr || l.pooled != nullptr || l.ivg != nullptr) cache_layers_.push_back(&l); };
        for (Layer& l : L) add(l);
        for (auto& ml : TL) for (Layer& l : ml) add(l);
        for (auto& hl : hel) for (auto& ml : hl.L) for (Layer& l : ml) add(l);
        add(M); if (df.on && df.tp_shadow) for (Layer& l : df.L) add(l);
        sessions_.assign((size_t) n_seq_, SessionState{});
        save_state(sessions_[0]);
        const size_t pooled_b = ((size_t) (o.max_ctx / g.ix_kpool) + 1) * (size_t) g.ix_dim * pool_b();
        const size_t ivg_b = (size_t) ring * 2 * (size_t) g.ix_dim * pool_b();
        const size_t hring_b = (size_t) ring * (size_t) g.n_embd;
        for (int s = 1; s < n_seq_; ++s) {
            SessionState& S = sessions_[(size_t) s];
            S.hot_pend = sessions_[0].hot_pend;
            S.hot_pend_on = sessions_[0].hot_pend_on;
            S.hot_pend_pos = sessions_[0].hot_pend_pos;
            S.hot_pend_T = sessions_[0].hot_pend_T;
            S.caches.resize(cache_layers_.size());
            for (size_t k = 0; k < cache_layers_.size(); ++k) {
                const Layer& src = *cache_layers_[k];
                Gpu& gp = G[(size_t) src.gpu];
                CK(cudaSetDevice(gp.dev));   // (Gpu::alloc is a bare cudaMalloc on the current device)
                SessionCache& c = S.caches[k];
                const size_t kv_b = src.res > 0 ? (size_t) src.res * kv_rb()
                                  : (src.ring > 0 ? (size_t) src.ring * kv_rb() : (size_t) o.max_ctx * kv_rb());
                if ((src.kv && !gp.alloc(c.kv, kv_b / 2, err)) ||
                    (src.pooled && !gp.alloc(c.pooled, pooled_b / 4, err)) ||
                    (src.ivg && !gp.alloc(c.ivg, ivg_b / 4, err))) {
                    err = "--parallel " + std::to_string(n_seq_) + ": no VRAM for conversation " + std::to_string(s) + "'s caches: " + err;
                    return false;
                }
                if (c.kv) CK(cudaMemcpy(c.kv, src.kv, kv_b, cudaMemcpyDeviceToDevice));
                if (c.pooled) CK(cudaMemcpy(c.pooled, src.pooled, pooled_b, cudaMemcpyDeviceToDevice));
                if (c.ivg) CK(cudaMemcpy(c.ivg, src.ivg, ivg_b, cudaMemcpyDeviceToDevice));
                if (src.res > 0) {   // (tiered) own ring tags + pinned host rows; spill stays off in multi
                    if (src.tag && !gp.alloc(c.tag, (size_t) src.res, err)) {
                        err = "--parallel " + std::to_string(n_seq_) + ": no VRAM for conversation " + std::to_string(s) + "'s KV tags: " + err;
                        return false;
                    }
                    if (c.tag) CK(cudaMemset(c.tag, 0xff, sizeof(int) * (size_t) src.res));
                    const size_t hb = (spill() ? (size_t) sp_res + (size_t) sp_m * sp_f : (size_t) o.max_ctx) * kv_rb();
                    uint16_t* h = nullptr;
                    if (cudaHostAlloc((void**) &h, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                        cudaGetLastError();
                        err = "--parallel " + std::to_string(n_seq_) + ": no pinned host memory for conversation " + std::to_string(s) + "'s KV rows";
                        return false;
                    }
                    c.hrows = h; slot_host_.push_back(h); c.hi = 0;
                }
            }
            {
                Gpu& hg = G[(size_t) head_gpu];
                CK(cudaSetDevice(hg.dev));
                if (!hg.alloc(S.hring, hring_b, err)) {
                    err = "--parallel " + std::to_string(n_seq_) + ": no VRAM for conversation " + std::to_string(s) + "'s state ring: " + err;
                    return false;
                }
                CK(cudaMemcpy(S.hring, hring, hring_b * sizeof(float), cudaMemcpyDeviceToDevice));   // (PR2) hring_b is float elements, not bytes
            }
            if (df.on) {
                Gpu& hg = G[(size_t) head_gpu];
                CK(cudaSetDevice(hg.dev));
                const size_t snb = (size_t) df.n * (size_t) W * ((size_t) g.ix_top_k + g.ix_kpool);
                const size_t snkb = (size_t) df.n * (size_t) W;
                if (!hg.alloc(S.snap, snb, err) || !hg.alloc(S.snap_nk, snkb, err)) {
                    err = "--parallel " + std::to_string(n_seq_) + ": no VRAM for conversation " + std::to_string(s) + "'s DFly2 snapshot: " + err;
                    return false;
                }
                CK(cudaMemset(S.snap, 0, snb * sizeof(int)));
                CK(cudaMemset(S.snap_nk, 0, snkb * sizeof(int)));
            }
        }
        apply_state(sessions_[0]);
        return true;
    }
    bool session_finish(std::string& err) {
        if (n_seq_ <= 1) return true;
        (void) err;
        const Stats st0 = st;
        for (SessionState& S : sessions_) {
            S.end = 0; S.ring_lo = 0; S.mtp_done = 0; S.mtp_apos = -1; S.mtp_atok = -1;
            S.tokens.clear(); S.snaps.clear(); S.snap_host.clear(); S.snap_bytes = 0; S.imgs.clear(); S.st = st0;
            S.snap_p0 = -1; S.snap_T = 0;
            S.hot_rec = false; S.hot_pend_pos = 0; S.hot_pend_T = 0;
            // (hot.pend / hot.pend_on are fixed-size buffers (hot_init: n_layer*W*n_used / n_layer): keep the size and
            //  clear the values - clear() leaves hot_count()/hot_settle() indexing empty vectors)
            std::fill(S.hot_pend.begin(), S.hot_pend.end(), 0);
            std::fill(S.hot_pend_on.begin(), S.hot_pend_on.end(), char(0));
            for (SessionCache& c : S.caches) c.hi = 0;
        }
        cur_ = 0;
        apply_state(sessions_[0]);
        return true;
    }
    std::vector<std::string> info;
    // the web app's map of the GPUs (serve/gpu_map.py): a VRAM line a GPU - its total and free memory now, the bytes of
    // each part (Gpu::vbytes; the MTP pass's own scratch, hm, the drafter's), the routed experts' slots it holds (a
    // tensor-parallel member or a helper: the experts it holds slices of), its layers [first, end) and its group's size
    std::vector<std::string> vram_lines() const {
        std::vector<std::string> out;
        auto held = [&](const Layer& l) -> long long {
            if (l.dense || l.mtp) return 0;
            if (l.slot_of.empty()) return l.experts != nullptr ? g.n_expert : 0;
            long long n = 0;
            for (int x : l.slot_of) n += x >= 0;
            return n;
        };
        int cur = -1;
        (void) cudaGetDevice(&cur);
        for (size_t i = 0; i < G.size(); ++i) {
            const Gpu& gp = G[i];
            const bool member = tp > 1 && std::find(mem.begin(), mem.end(), (int) i) != mem.end();
            long long slots = 0;
            int a = -1, z = -1;
            auto take = [&](const Layer& l) {
                if (l.mtp || l.il < 0 || l.il >= g.n_layer) return;
                slots += held(l);
                if (a < 0 || l.il < a) a = l.il;
                z = std::max(z, l.il + 1);
            };
            if (tp > 1) {
                for (size_t m = 0; m < mem.size() && m < TL.size(); ++m)
                    if (mem[m] == (int) i)
                        for (const Layer& l : TL[m]) take(l);
                for (const Helper& h : hel)
                    if (h.gi == (int) i)
                        for (const auto& hl : h.L)
                            for (const Layer& l : hl) take(l);
            } else {
                for (const Layer& l : L)
                    if (l.gpu == (int) i) take(l);
                if (hs_on && (int) i == hs_peer)
                    for (const Layer& l : HSL)
                        if (l.experts && l.gpu == (int) i) take(l);
            }
            const size_t hm_b = (int) i == head_gpu && hm.dev == gp.dev ? hm.used : 0;
            if (gp.used == 0 && hm_b == 0) continue;
            size_t fr = 0, tot = 0;
            if (cudaSetDevice(gp.dev) != cudaSuccess || cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            char pci[32] = "-";
            if (cudaDeviceGetPCIBusId(pci, sizeof pci, gp.dev) != cudaSuccess) {
                (void) cudaGetLastError();
                std::snprintf(pci, sizeof pci, "-");
            }
            char b[512];
            std::snprintf(b, sizeof b,
                          "VRAM dev=%d pci=%s total=%zu free=%zu weights=%zu kv=%zu kv_ram=0 act=0 drafter=%zu window=0 "
                          "pool=%zu helper=0 tail=0 borrow=0 vision=0 vision_own=0 prompt=%zu tp=0 tp_n=%d slots=%lld "
                          "ctx=%lld layers=%d-%d",
                          gp.dev, pci, tot, fr, gp.vbytes[kVWeights], gp.vbytes[kVKv], gp.vbytes[kVDrafter] + hm_b,
                          gp.vbytes[kVPool], gp.vbytes[kVPrompt], member ? tp : 1, slots, (long long) o.max_ctx, a, z);
            out.push_back(b);
        }
        if (cur >= 0) (void) cudaSetDevice(cur);
        return out;
    }
    // host staging
    float* h_x = nullptr;                // pinned [Tc][hc][E]
    uint8_t* h_eg = nullptr;             // pinned [modules][Tc][cols][dim]
    float* h_valid = nullptr;            // pinned [Tc]
    // The Engram norms' eps.  The reference graph's norms have none set and take the machine epsilon of the type they run
    // in: FP32's 1.1920929e-07 (AngelSlim's runtime, the default here), BF16's 0.0078125 when the release runs in BF16
    // (hy4.txt's engram_eps, or HY4_ENGRAM_EPS)
    float eg_eps = 1.1920929e-07f;
    // The table's row scales (optional): a table of per-row scaled codes, e4m3(x / s) with s = max|row| / 448, has its
    // BF16 s a row in a file beside it (hy4.txt's engram_scales); the rows' values are then the release's own.  Read
    // from the disk a looked-up row at a time, as the table
    const uint8_t* eg_scale = nullptr;
    size_t eg_scale_bytes = 0;
    std::string eg_scale_path;
    EngramIo eg_io;
    struct EgMiss {
        uint64_t row;
        uint8_t* dst;
        float* scale_dst;
    };
    float* h_egs = nullptr;              // pinned [modules][Tc][cols]
    std::FILE* eg_dump = nullptr;        // (HY4_EG_DUMP=<file>, tests: every looked-up row - see engram_row)
    std::mutex eg_dump_mu;
    int* h_pos = nullptr;                // pinned [3][Tc]: pos, lo, nk

    ~Impl() {
        lend_stop();   // (HY4_LEND: its copiers, before the streams, h_stage and HY4_PSTREAM's copies go)
        if (ps.on) {
            const char* v = std::getenv("HY4_PSTREAM_VERIFY");
            if (v && std::atoi(v) != 0) ps_verify();
        }
        pp_release();   // (HY4_PP: thread B stopped, its buffers back)
        if (hs_crew) {
            hs_abort.store(true, std::memory_order_relaxed);
            if (hs_freq) *(volatile unsigned*) hs_freq = hs_seq + 0x40000000u;
            hs_crew->wait();
        }
        hs_crew.reset();
        hs_graphs_clear();
        if (mtp_crew) mtp_crew->wait();
        mtp_crew.reset();
        if (hm.s) {
            cudaSetDevice(hm.dev);
            cudaStreamSynchronize(hm.s);
            for (void* p : hm.allocs) cudaFree(p);
            if (hm.blas) cublasDestroy(hm.blas);
            cudaStreamDestroy(hm.s);
            for (cudaEvent_t e : {ev_hin, ev_mtp, ev_emb})
                if (e) cudaEventDestroy(e);
        }
        placer_stop.store(true);
        if (placer.joinable()) placer.join();
        if (q4x_builder.joinable()) {
            q4x_builder.join();
            const LaneCount& lc = lane_count();
            std::fprintf(stderr, "maya-hy4: CPU lane: %lld experts re-coded at 4 bits (%.1f GB); %lld of %lld expert runs "
                         "on them (%.1f%%)\n", (long long) q4x_made.load(), (double) q4x_bytes.load() / 1e9,
                         lc.q4x.load(), lc.entries.load(),
                         100.0 * (double) lc.q4x.load() / std::max(1.0, (double) lc.entries.load()));
        }
        if (eg_populator.joinable()) eg_populator.join();
        fetch_report();
        eg_io_report();
        for (auto& gp : G) {
            cudaSetDevice(gp.dev);
            if (gp.s) cudaStreamSynchronize(gp.s);
            if (gp.fxst) cudaStreamSynchronize(gp.fxst);
            if (gp.ps_s) cudaStreamSynchronize(gp.ps_s);
        }
        for (size_t i = 0; i < fx.mem.size(); ++i) {
            if (fx.pinned[i]) cudaHostUnregister(fx.mem[i]);
            ram_free(fx.mem[i], fx.bytes[i]);
        }
        ps_release();
        for (auto& gp : G) {
            cudaSetDevice(gp.dev);
            if (gp.fx_ev0) cudaEventDestroy(gp.fx_ev0);
            if (gp.fx_ev1) cudaEventDestroy(gp.fx_ev1);
            if (gp.fx_ev2) cudaEventDestroy(gp.fx_ev2);
            if (gp.fxst) cudaStreamDestroy(gp.fxst);
            if (gp.ps_ev_route) cudaEventDestroy(gp.ps_ev_route);
            if (gp.ps_ev_done) cudaEventDestroy(gp.ps_ev_done);
            if (gp.ps_s) cudaStreamDestroy(gp.ps_s);
            for (void* p : gp.allocs) cudaFree(p);
#if defined(MAYA_HY4_RDNA_FUSED)
            if (gp.rdna_tiles_p) cudaFree(gp.rdna_tiles_p);
#endif
            if (gp.blas) cublasDestroy(gp.blas);
            if (gp.ev) cudaEventDestroy(gp.ev);
            if (gp.evf) cudaEventDestroy(gp.evf);
            if (gp.evj) cudaEventDestroy(gp.evj);
            if (gp.evf2) cudaEventDestroy(gp.evf2);
            if (gp.evg) cudaEventDestroy(gp.evg);
            if (gp.eve) cudaEventDestroy(gp.eve);
            if (gp.s4) cudaStreamDestroy(gp.s4);
            if (gp.evp) cudaEventDestroy(gp.evp);
            if (gp.s5) cudaStreamDestroy(gp.s5);
            if (gp.ev2) cudaEventDestroy(gp.ev2);
            if (gp.s2) cudaStreamDestroy(gp.s2);
            if (gp.ev_join2) cudaEventDestroy(gp.ev_join2);
            if (gp.ev_join5) cudaEventDestroy(gp.ev_join5);
            for (auto& [k_, ex_] : gp.tp_graphs)
                if (ex_) cudaGraphExecDestroy(ex_);
            gp.tp_graphs.clear();
            if (gp.evh0) cudaEventDestroy(gp.evh0);
            if (gp.evh1) cudaEventDestroy(gp.evh1);
            if (gp.s3) cudaStreamDestroy(gp.s3);
            for (int h = 0; h < 2; ++h) {
                if (gp.ho_in[h]) cudaEventDestroy(gp.ho_in[h]);
                if (gp.ho_buf[h]) cudaFreeHost(gp.ho_buf[h]);
            }
            if (gp.ho_out) cudaEventDestroy(gp.ho_out);
            if (gp.s) cudaStreamDestroy(gp.s);
        }
        if (h_x) cudaFreeHost(h_x);
        if (h_eg) cudaFreeHost(h_eg);
        if (h_top) cudaFreeHost(h_top);
        if (h_samp) cudaFreeHost(h_samp);
        if (h_topk) cudaFreeHost(h_topk);
        if (h_valid) cudaFreeHost(h_valid);
        if (h_egs) cudaFreeHost(h_egs);
        if (eg_dump) std::fclose(eg_dump);
        if (h_pos) cudaFreeHost(h_pos);
        if (h_emb) cudaFreeHost(h_emb);
        if (df.h_emb) cudaFreeHost(df.h_emb);
        if (df.h_kv) cudaFreeHost(df.h_kv);
        if (df.h_snap) cudaFreeHost(df.h_snap);
        if (df.h_snap_nk) cudaFreeHost(df.h_snap_nk);
        if (df.ev_tp) cudaEventDestroy(df.ev_tp);
        if (df.ev_h2d) cudaEventDestroy(df.ev_h2d);
        if (df.s_h2d) cudaStreamDestroy(df.s_h2d);
        if (df.h_ctl) cudaFreeHost(df.h_ctl);
        if (df.h_ids) cudaFreeHost(df.h_ids);
        if (df.h_conf) cudaFreeHost(df.h_conf);
        for (int i = 0; i <= W; ++i)
            if (df.graphs[i]) cudaGraphExecDestroy(df.graphs[i]);
        if (sh[0].h_ids) cudaFreeHost(sh[0].h_ids);
        if (h_who) cudaFreeHost(h_who);
        if (sh[0].h_w) cudaFreeHost(sh[0].h_w);
        if (sh[0].h_lat) cudaFreeHost(sh[0].h_lat);
        if (sh[0].h_cpu) cudaFreeHost(sh[0].h_cpu);
        if (sh[0].h_stage) cudaFreeHost(sh[0].h_stage);
        if (sh[0].h_pmap) cudaFreeHost(sh[0].h_pmap);
        if (sh[0].h_pmap2) cudaFreeHost(sh[0].h_pmap2);
        for (uint16_t* p : kv_host)
            if (p) cudaFreeHost(p);
        for (uint16_t* p : slot_host_)   // (PR2) per-slot pinned KV rows
            if (p) cudaFreeHost(p);
        for (int* p : sp_host)
            if (p) cudaFreeHost(p);
        for (uint8_t* p : snap_host)
            if (p) cudaFreeHost(p);
        for (Gpu& gp : G)
            for (void* p : {(void*) gp.hs_ids, (void*) gp.hs_stage, (void*) gp.hs_pmap})
                if (p) cudaFreeHost(p);
        if (hs_prof && (hs_pn[0] > 0 || hs_pn[1] > 0)) {
            for (int b = 0; b < 2; ++b) {
                if (hs_pn[b] == 0) continue;
                const double inv = 1.0 / (double) hs_pn[b];
                std::fprintf(stderr,
                             "HS_PROF %s (n=%ld): wall=%.2fms | queue=%.2fms | attn=%.2fms rdown+pub=%.2fms "
                             "sh+hot=%.2fms wait_halo=%.2fms rup+post=%.2fms head=%.2fms | peer_exp=%.2fms\n",
                             b == 0 ? "T==1" : "T>1 ", hs_pn[b], hs_pt[b][7] * inv, hs_pt[b][8] * inv,
                             hs_pt[b][0] * inv, hs_pt[b][1] * inv, hs_pt[b][2] * inv, hs_pt[b][3] * inv,
                             hs_pt[b][4] * inv, hs_pt[b][5] * inv, hs_pt[b][6] * inv);
            }
        }
        if (hs_prof && hs_on) {
            cudaSetDevice(G[(size_t) hs_lead].dev);
            for (int i = 0; i < 44; ++i)
                for (int k = 0; k < 6; ++k)
                    if (hs_ev[i][k]) cudaEventDestroy(hs_ev[i][k]);
            if (hs_ev_end) cudaEventDestroy(hs_ev_end);
            cudaSetDevice(G[(size_t) hs_peer].dev);
            for (int i = 0; i < 44; ++i)
                for (int k = 0; k < 3; ++k)
                    if (hs_pev[i][k]) cudaEventDestroy(hs_pev[i][k]);
        }
        if (hs_on && hs_peer >= 0 && (hs_stage_fetch_ev || hs_stage_done)) {
            cudaSetDevice(G[(size_t) hs_peer].dev);
            if (hs_stage_fetch_ev) cudaEventDestroy(hs_stage_fetch_ev);
            if (hs_stage_done) cudaEventDestroy(hs_stage_done);
        }
        for (void* p : {(void*) hs_req_tok, (void*) hs_req_p, (void*) hs_y, (void*) hs_freq, (void*) hs_fack,
                        (void*) hs_swap, (void*) hs_meta_src_h, (void*) hs_meta_dst_h, (void*) hs_meta_map_h,
                        (void*) hs_meta_nf_h})
            if (p) cudaFreeHost(p);
        crew.reset();
        summer.reset();
        for (Helper& h : hel) {
            cudaSetDevice(G[(size_t) h.gi].dev);
            for (auto& [k_, ex_] : h.graphs)
                if (ex_) cudaGraphExecDestroy(ex_);
            h.graphs.clear();
        }
        for (void* p : {(void*) tp_part, (void*) tp_sum, (void*) tp_xo, (void*) tp_fout, (void*) tp_fin, (void*) tp_fx,
                        (void*) tp_route, (void*) tp_froute, (void*) tp_bout, (void*) tp_bin, (void*) tp_route2,
                        (void*) tp_froute2, (void*) tp_part16, (void*) tp_sum16, (void*) tp_pscale, (void*) tp_sscale,
                        (void*) tp_ixw, (void*) tp_ixf, (void*) tp_vbase, (void*) tp_eg_flag})
            if (p) cudaFreeHost(p);
    }

    // ------------------------------------------------------------ loading
    const Tensor* need(const std::string& n, std::string& err) {
        const Tensor* t = pk.get(n);
        if (!t) err = "the pack has no " + n;
        return t;
    }
    bool upload(Gpu& gp, const Tensor& t, void*& dst, std::string& err) {
        if (!gp.alloc((uint8_t*&) dst, t.bytes, err)) return false;
        CK(cudaMemcpy(dst, pk.data(t), t.bytes, cudaMemcpyHostToDevice));
        return true;
    }
    bool f32(Gpu& gp, const std::string& n, float*& p, std::string& err, int64_t want = -1) {
        const Tensor* t = need(n, err);
        if (!t) return false;
        if (t->type != "F32") {
            err = n + ": " + t->type + ", F32 expected";
            return false;
        }
        if (want >= 0 && (int64_t) (t->bytes / 4) != want) {
            err = n + ": " + std::to_string(t->bytes / 4) + " values, " + std::to_string(want) + " expected";
            return false;
        }
        void* v = nullptr;
        if (!upload(gp, *t, v, err)) return false;
        p = (float*) v;
        return true;
    }
    // an F32 tensor of rows x cols values uploaded by column - [cols][rows]: the hyper-connections' weights by element
    // (hc_pre / hc_head's fn_by_element; hc_el: whether the rows allow it - a multiple of 4)
    bool f32_by_col(Gpu& gp, const std::string& n, float*& p, std::string& err, int rows, int cols) {
        const Tensor* t = need(n, err);
        if (!t) return false;
        if (t->type != "F32" || t->bytes != (size_t) rows * (size_t) cols * 4) {
            err = n + ": not F32 of " + std::to_string((int64_t) rows * cols) + " values";
            return false;
        }
        std::vector<float> h((size_t) rows * (size_t) cols);
        const uint8_t* src = pk.data(*t);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                std::memcpy(&h[(size_t) c * rows + r], src + ((size_t) r * cols + c) * 4, 4);
        if (!gp.alloc(p, h.size(), err)) return false;
        CK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        return true;
    }
    bool hc_el() const { return g.hc % 4 == 0 && !std::getenv("HY4_HC_ROWS"); }
    bool hc_fn(Gpu& gp, const std::string& n, float*& p, std::string& err, int rows) {
        return hc_el() ? f32_by_col(gp, n, p, err, rows, g.hc * g.n_embd)
                       : f32(gp, n, p, err, (int64_t) rows * g.hc * g.n_embd);
    }
    bool mat(Gpu& gp, const std::string& n, Mat& m, std::string& err, int k = -1, int nout = -1, int batch = 1) {
        const Tensor* t = need(n, err);
        if (!t) return false;
        m.type = type_id(t->type);
        m.k = (int) t->n(0);
        m.n = (int) t->n(1);
        m.batch = (int) t->n(2);
        m.ld = row_bytes(m.type, m.k);
        if (m.type == kBF16 && t_round_bf16 && m.k % 32 == 0 && m.ld * (size_t) m.n * (size_t) m.batch == t->bytes) {
            const size_t rows = (size_t) m.n * m.batch;
            std::vector<uint8_t> q(rows * (size_t) (m.k / 32) * 34);
            bf16_to_q8_0((const uint16_t*) pk.data(*t), rows, m.k, q.data(), load_nt(16));
            m.type = 8;
            m.ld = row_bytes(8, m.k);
            uint8_t* d = nullptr;
            if (!gp.alloc(d, q.size(), err)) return false;
            CK(cudaMemcpy(d, q.data(), q.size(), cudaMemcpyHostToDevice));
            m.w = d;
            if ((k >= 0 && m.k != k) || (nout >= 0 && m.n != nout) || m.batch != batch) {
                err = n + ": not the shape the MTP block's geometry gives";
                return false;
            }
            ++t_mtp_q8;
            return true;
        }
        if (m.ld == 0 || (k >= 0 && m.k != k) || (nout >= 0 && m.n != nout) || m.batch != batch ||
            m.ld * (size_t) m.n * (size_t) m.batch != t->bytes) {
            err = n + ": " + t->type + " [" + std::to_string(m.k) + ", " + std::to_string(m.n) + ", " +
                  std::to_string(m.batch) + "], expected [" + std::to_string(k) + ", " + std::to_string(nout) + ", " +
                  std::to_string(batch) + "] in a type maya-hy4 reads";
            return false;
        }
        if (t_round_bf16 && m.type != kBF16 && m.type != kF32 && m.type != kF16) ++t_mtp_kept;
        void* v = nullptr;
        if (!upload(gp, *t, v, err)) return false;
        m.w = (const uint8_t*) v;
        return true;
    }

    // Whether an F32 tensor's values are all BF16's (their low 16 bits zero: a checkpoint's BF16 weights written as F32)
    // - looked at once a tensor (HY4_NARROW=0: never)
    std::mutex narrow_mu;
    std::map<std::string, bool> narrow_ok;
    bool narrowable(const std::string& n) {
        static const bool off = [] { const char* e = std::getenv("HY4_NARROW"); return e && std::atoi(e) == 0; }();
        if (off) return false;
        {
            std::lock_guard<std::mutex> lk(narrow_mu);
            const auto it = narrow_ok.find(n);
            if (it != narrow_ok.end()) return it->second;
        }
        const Tensor* t = pk.get(n);
        bool ok = t && t->type == "F32" && t->bytes % 4 == 0 && t->bytes > 0;
        if (ok) {
            const uint8_t* src = pk.data(*t);
            const size_t nv = t->bytes / 4;
            for (size_t i = 0; i < nv && ok; ++i) {
                uint32_t v;
                std::memcpy(&v, src + i * 4, 4);
                ok = (v & 0xffffu) == 0;
            }
        }
        std::lock_guard<std::mutex> lk(narrow_mu);
        narrow_ok[n] = ok;
        return ok;
    }
    // ... such a matrix kept as BF16: half the bytes a GEMV reads, the same values - the token path's GEMV sums the
    // same products in the same order (gemv4_kernel's two forms), a prompt chunk's GEMM takes them back as F32 (gemm)
    bool mat_narrow(Gpu& gp, const std::string& n, Mat& m, std::string& err, int k, int nout) {
        const Tensor* t = need(n, err);
        if (!t) return false;
        if (t->n(0) != k || t->n(1) != nout || t->n(2) != 1 || t->bytes != (size_t) k * (size_t) nout * 4 || !narrowable(n))
            return mat(gp, n, m, err, k, nout);
        const size_t nv = (size_t) k * (size_t) nout;
        std::vector<uint16_t> h(nv);
        const uint8_t* src = pk.data(*t);
        for (size_t i = 0; i < nv; ++i) std::memcpy(&h[i], src + i * 4 + 2, 2);   // (the high half: its BF16)
        uint16_t* d = nullptr;
        if (!gp.alloc(d, nv, err)) return false;
        CK(cudaMemcpy(d, h.data(), nv * 2, cudaMemcpyHostToDevice));
        m.w = (const uint8_t*) d;
        m.type = kBF16;
        m.k = k;
        m.n = nout;
        m.batch = 1;
        m.ld = (size_t) k * 2;
        m.f32_src = true;
        return true;
    }

    // A tensor-parallel member's part of a matrix: rows [r0, r1) of each batch matrix in [b0, b1), and of those rows the
    // columns [c0, c1) (whole blocks of its type) - the whole matrix when the part is all of it
    bool mat_part(Gpu& gp, const std::string& n, Mat& m, std::string& err, int k, int nout, int batch, int r0, int r1,
                  int c0, int c1, int b0, int b1) {
        if (r0 == 0 && r1 == nout && c0 == 0 && c1 == k && b0 == 0 && b1 == batch) return mat(gp, n, m, err, k, nout, batch);
        const Tensor* t = need(n, err);
        if (!t) return false;
        const int type = type_id(t->type);
        const size_t ld = row_bytes(type, k);
        if (ld == 0 || t->n(0) != k || t->n(1) != nout || t->n(2) != batch || ld * (size_t) nout * batch != t->bytes) {
            err = n + ": " + t->type + " [" + std::to_string(t->n(0)) + ", " + std::to_string(t->n(1)) + ", " +
                  std::to_string(t->n(2)) + "], expected [" + std::to_string(k) + ", " + std::to_string(nout) + ", " +
                  std::to_string(batch) + "] in a type maya-hy4 reads";
            return false;
        }
        const size_t o0 = row_bytes(type, c0), w = row_bytes(type, c1 - c0);
        if ((c0 > 0 && o0 == 0) || w == 0) {
            err = n + ": its columns " + std::to_string(c0) + " .. " + std::to_string(c1) + " are not whole " + t->type +
                  " blocks (another --tp)";
            return false;
        }
        const size_t rows = (size_t) (r1 - r0) * (size_t) (b1 - b0);
        std::vector<uint8_t> h(rows * w);
        const uint8_t* src = pk.data(*t);
        for (int b = b0; b < b1; ++b)
            for (int r = r0; r < r1; ++r)
                std::memcpy(h.data() + ((size_t) (b - b0) * (r1 - r0) + (size_t) (r - r0)) * w,
                            src + ((size_t) b * nout + (size_t) r) * ld + o0, w);
        m.k = c1 - c0;
        m.n = r1 - r0;
        m.batch = b1 - b0;
        uint8_t* d = nullptr;
        if (!gp.alloc(d, h.size(), err)) return false;
        CK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
        m.w = d;
        m.type = type;
        m.ld = w;
        return true;
    }
    // ... of an F32 vector: values [i0, i1) of its `want`
    bool f32_part(Gpu& gp, const std::string& n, float*& p, std::string& err, int64_t want, int64_t i0, int64_t i1) {
        if (i0 == 0 && i1 == want) return f32(gp, n, p, err, want);
        const Tensor* t = need(n, err);
        if (!t) return false;
        if (t->type != "F32" || (int64_t) (t->bytes / 4) != want) {
            err = n + ": not F32 of " + std::to_string(want) + " values";
            return false;
        }
        if (!gp.alloc(p, (size_t) (i1 - i0), err)) return false;
        CK(cudaMemcpy(p, (const float*) pk.data(*t) + i0, sizeof(float) * (size_t) (i1 - i0), cudaMemcpyHostToDevice));
        return true;
    }
    // a member's share [f0, f1) of an FFN width ff whose down matrix is of type td: whole blocks, as even as they go
    static void width_part(int ff, int td, int m, int N, int& f0, int& f1) {
        const int bv = (td == kF32 || td == kBF16 || td == kF16) ? 32 : iq::block_values(td), nb = ff / bv;
        f0 = (int) ((int64_t) nb * m / N) * bv;
        f1 = (int) ((int64_t) nb * (m + 1) / N) * bv;
    }

    // The latent cache's row format (Options::kv / KvFmt), and its bytes a position.  F16 and Q8 keep the exact
    // formulas they had; nvfp4 / rq4 use kv_quant::kv_row_bytes (400B each at 512 + 64).
    kv::KvFmt kv_fmt = kv::KvFmt::F16;
    size_t kv_rb() const {
        return kv_fmt == kv::KvFmt::F16 ? (size_t) g.kv_row() * 2 : kv::kv_row_bytes(kv_fmt, g.kv_lora, g.rope);
    }
    bool kv_8bit() const { return kv_fmt == kv::KvFmt::Q8; }   // legacy q8 flag (F16 / Q8 unchanged)
    static kv::KvFmt kv_fmt_of(int kv_opt) {
        return kv_opt == 1 ? kv::KvFmt::Q8 : kv_opt == 2 ? kv::KvFmt::NVFP4
             : kv_opt == 3 ? kv::KvFmt::RQ4 : kv::KvFmt::F16;
    }
    // KV streaming: the indexed layers' rows in VRAM (0: every position's - off, or a context no larger), and what an
    // indexed layer's rows take there (rb bytes a row; a ring's tags with it)
    int kv_res() const {
        const int64_t r = std::max<int64_t>(o.kv_resident, Tc);
        return o.kv_resident > 0 && o.max_ctx > r ? (int) r : 0;
    }
    size_t ix_rows_bytes(size_t rb) const {
        const int r = kv_res();
        return r > 0 ? (size_t) r * (rb + 4) + (sp_res > 0 ? ((size_t) o.max_ctx + (size_t) sp_res) * 4 : 0)
                     : (size_t) o.max_ctx * rb;
    }
    size_t ix_rows_bytes() const { return ix_rows_bytes(kv_rb()); }
    // ... and the picked rows' buffer of a sub-batch (scratch)
    size_t pick_bytes() const {
        return kv_res() > 0 ? (size_t) kSub * (g.ix_top_k + g.ix_kpool) * (kv_rb() + 8) + (size_t) o.max_ctx * 4 + 1024 : 0;
    }
    std::vector<uint16_t*> kv_host;   // the host's rows, a layer (shared by its tensor-parallel members)
    bool kv_said = false;
    std::mutex kv_load_mu;            // guards kv_host / kv_said / spill setup and info pushes during parallel layer load
    // KV spill: the file; the newest positions' rows in RAM (sp_res a layer, 0: off), each layer copy's slots for a
    // read's rows from the drive (sp_f), the copies a layer (sp_m: its tensor-parallel members), the regions (an
    // indexed layer each: sp_nreg) - a region's first copy (its rows on the file: [0, sp_done)), the copies made so far
    SpillFile sp_file;
    int64_t sp_res = 0;
    int sp_f = 0, sp_m = 1, sp_nreg = 0;
    std::vector<int64_t> sp_done;
    std::vector<Layer*> sp_lay;
    std::vector<int> sp_reg, sp_cnt;
    std::vector<int*> sp_host;
    std::mutex sp_mu;
    std::unique_ptr<Crew> sp_io;
    std::string sp_err;
    double sp_mbs = 0, sp_read_s = 0;
    long long sp_rows = 0, sp_reads = 0;
    bool spill() const { return sp_res > 0; }
    // (a region's rows in blocks of 64 positions, the regions' blocks side by side: a pool's rows in one read, the file
    //  growing from its start)
    uint64_t sp_off(int region, int64_t p) const {
        return ((((uint64_t) p / 64) * (uint64_t) sp_nreg + (uint64_t) region) * 64 + (uint64_t) p % 64) * kv_rb();
    }
    int sp_nix() const {
        int nix = 1;
        for (int il = 0; il < g.n_layer; ++il) nix += g.swa[(size_t) il] ? 0 : 1;
        return nix;
    }
    // the largest read's rows from the drive a layer copy holds at once (HY4_KV_SPILL_SLOTS)
    int sp_slots() const {
        int f = std::max<int>(32768, (int) deq_rows() + 1024);
        if (const char* e = std::getenv("HY4_KV_SPILL_SLOTS")) f = std::max(4096, std::atoi(e));
        return (int) std::min<int64_t>(f, o.max_ctx);
    }
    // KV spill for this plan where `left` bytes of RAM are free for rows: the newest tier as large as they hold beside
    // every copy's slots (members: the copies), at least 4 chunks and 64K positions, below the context; false: not
    // possible
    bool sp_plan(double left, int members) {
        const int F = sp_slots(), nix = sp_nix();
        const double rb = (double) kv_rb();
        int64_t m = (int64_t) ((left - (double) nix * members * F * rb) / ((double) nix * rb));
        if (const char* e = std::getenv("HY4_KV_SPILL_RES")) m = std::atoll(e);
        m = m / 64 * 64;
        if (m < std::max<int64_t>(65536, 4 * (int64_t) Tc) || m >= o.max_ctx) return false;
        sp_res = m;
        sp_f = F;
        sp_m = std::max(1, members);
        sp_nreg = nix;
        return true;
    }
    // --kv-spill on (asked for by name, with KV streaming): the newest tier as large as the RAM holds - or
    // HY4_KV_SPILL_RES positions - before the first layer's rows
    bool sp_tried = false;
    bool kv_spill_on_plan(std::string& err) {
        std::lock_guard<std::mutex> lk(kv_load_mu);
        if (sp_tried || o.kv_spill != 1 || spill()) return true;
        sp_tried = true;
        double left = 0;
        kv_ram_holds(0.0, left);
        if (!sp_plan(std::min(left, 1e15), std::max(1, tp))) {
            info.push_back("NOTE --kv-spill on: not taken (the RAM holds this context's rows, or too few positions "
                           "would stay in RAM - HY4_KV_SPILL_RES sets them)");
        }
        (void) err;
        return true;
    }
    // the drive the file goes on: --kv-spill-dir, else the pack's directory
    std::string sp_dir() const {
        if (!o.kv_spill_dir.empty()) return o.kv_spill_dir;
        const size_t k = o.pack.find_last_of("/\\");
        return k == std::string::npos ? std::string(".") : o.pack.substr(0, k);
    }
    // a layer copy's spill state (after its host rows): hidx / htag on its GPU, its slots, its lists
    bool spill_layer(Layer& l, Gpu& gp, int hi, std::string& err) {
        int r = -1, idx = 0, F = 0;
        int64_t hres = 0;
        {
            std::lock_guard<std::mutex> lk(kv_load_mu);
            if (sp_reg.empty()) {
                sp_reg.assign((size_t) g.n_layer + 2, -1);
                sp_lay.assign((size_t) sp_nreg, nullptr);
                sp_cnt.assign((size_t) sp_nreg, 0);
                sp_done.assign((size_t) sp_nreg, 0);
            }
            int& reg = sp_reg[(size_t) hi];
            if (reg < 0) {
                int n = 0;
                for (int x : sp_reg) n += x >= 0;
                if (n >= sp_nreg) {
                    err = "KV spill: more indexed layers than planned";
                    return false;
                }
                reg = n;
                sp_lay[(size_t) reg] = &l;
            }
            r = reg;
            idx = sp_cnt[(size_t) r]++;
            if (idx >= sp_m) {
                err = "KV spill: more copies of a layer than planned";
                return false;
            }
            F = sp_f;
            hres = sp_res;
        }
        l.region = r;
        l.hres = (int) hres;
        l.fbase = (int) hres + idx * F;
        l.fcur = 0;
        l.gen = 0;
        l.fpos.assign((size_t) F, -1);
        if (!gp.alloc(l.hidx, (size_t) o.max_ctx, err) || !gp.alloc(l.htag, (size_t) hres, err) ||
            !gp.alloc(l.mcount, 1, err))
            return false;
        CK(cudaMemset(l.hidx, 0xff, sizeof(int) * (size_t) o.max_ctx));
        CK(cudaMemset(l.htag, 0xff, sizeof(int) * (size_t) hres));
        int* hb = nullptr;
        const size_t nb = sizeof(int) * ((size_t) F * 6 + 64);
        if (cudaHostAlloc((void**) &hb, nb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            err = "KV spill: no pinned memory for a layer's lists";
            return false;
        }
        std::memset(hb, 0, nb);
        l.fgen = hb;
        l.miss = hb + F;
        l.hset = hb + 2 * (size_t) F;
        l.hdrop = hb + 4 * (size_t) F;
        l.hcount = hb + 6 * (size_t) F;
        {
            std::lock_guard<std::mutex> lk(kv_load_mu);
            sp_host.push_back(hb);
            if (!sp_file.is_open()) {
                if (!sp_file.open(sp_dir(), err)) {
                    err += " (--kv-spill-dir: a directory on an SSD with room for the rows)";
                    return false;
                }
                sp_io = std::make_unique<Crew>(std::max(4, std::min(16, (int) std::thread::hardware_concurrency() / 2)));
                sp_mbs = sp_file.measure((size_t) 256 << 20, 4096, 2048);
                double floor_mbs = 10.0;   // (an NVMe reads ~50 MB/s at one 4 KB read at a time, a SATA SSD ~30, a hard disk ~0.5)
                if (const char* e = std::getenv("HY4_KV_SPILL_MIN_MBS")) floor_mbs = std::max(0.0, std::atof(e));
                char sb[480];
                std::snprintf(sb, sizeof sb, "INFO KV spill: the indexed layers' rows of the newest %lld positions in RAM "
                              "(%.2f GB), the others in %s (up to %.1f GB; the drive reads %.0f MB/s in 4 KB pieces), read "
                              "for the positions a token picks only", (long long) hres,
                              (double) sp_nreg * ((double) hres + (double) sp_m * F) * kv_rb() / 1e9, sp_file.path().c_str(),
                              (double) sp_nreg * o.max_ctx * kv_rb() / 1e9, sp_mbs);
                info.push_back(sb);
                if (o.kv_spill < 0 && sp_mbs > 0 && sp_mbs < floor_mbs) {
                    char eb[400];
                    std::snprintf(eb, sizeof eb, "KV spill: the drive at %s reads %.0f MB/s in 4 KB pieces (below %.0f: a "
                                  "hard disk?) - this context would be very slow; a smaller --max-context, or --kv-spill-dir "
                                  "on an SSD", sp_dir().c_str(), sp_mbs, floor_mbs);
                    err = eb;
                    return false;
                }
            }
        }
        return true;
    }
    // KV spill, before a read of layer l's rows: the positions it takes that are on the drive only, read into this
    // copy's slots (round them, past the ones this read takes), hidx set on the GPU - the read then finds every row in
    // the VRAM ring or host memory.  Positions as k::kv_need's.  (Nothing while no position has left the RAM.)
    bool spill_need(Layer& l, Gpu& gp, const int* keys, int ldk, const int* nk, int T, const int* list, int kpool,
                    int kend, int k0, int n) {
        if (!l.hidx || l.hi <= l.hres) return true;
        const auto t0 = std::chrono::steady_clock::now();
        cudaStream_t s = gp.s;
        const int F = (int) l.fpos.size();
        if (++l.gen == 0) ++l.gen;
        cudaMemsetAsync(l.mcount, 0, sizeof(int), s);
        k::kv_need(keys, ldk, nk, T, list, kpool, kend, k0, n, l.res, l.hs(), l.fgen, l.gen, l.miss, l.mcount, F, s);
        cudaMemcpyAsync(l.hcount, l.mcount, sizeof(int), cudaMemcpyDeviceToHost, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) {
            if (sp_err.empty()) sp_err = "KV spill: the GPU's list of rows failed";
            return false;
        }
        const int nm = *l.hcount;
        if (nm <= 0) return true;
        auto fail = [&](const char* why) {
            if (sp_err.empty()) {
                char eb[300];
                std::snprintf(eb, sizeof eb, "KV spill: %s (layer %d: %d rows from the drive, %d slots - "
                              "HY4_KV_SPILL_SLOTS more)", why, l.il, nm, F);
                sp_err = eb;
            }
            return false;
        };
        if (nm > F) return fail("a read takes more rows from the drive than its slots hold");
        std::sort(l.miss, l.miss + nm);
        int nd = 0;
        for (int i = 0; i < nm; ++i) {
            int tries = 0;
            while (l.fgen[l.fcur] == l.gen) {
                l.fcur = (l.fcur + 1) % F;
                if (++tries > F) return fail("every slot is taken by this read");
            }
            const int sl = l.fcur;
            l.fcur = (l.fcur + 1) % F;
            if (l.fpos[(size_t) sl] >= 0) {
                l.hdrop[2 * nd] = l.fpos[(size_t) sl];
                l.hdrop[2 * nd + 1] = l.fbase + sl;
                ++nd;
            }
            l.fpos[(size_t) sl] = l.miss[i];
            l.fgen[sl] = l.gen;
            l.hset[2 * i] = l.miss[i];
            l.hset[2 * i + 1] = l.fbase + sl;
        }
        // (runs: consecutive positions of one block of 64 in consecutive slots - one read each)
        std::vector<std::pair<int, int>> runs;
        for (int i = 0; i < nm;) {
            int j = i + 1;
            while (j < nm && l.hset[2 * j] == l.hset[2 * j - 2] + 1 && l.hset[2 * j + 1] == l.hset[2 * j - 1] + 1 &&
                   l.hset[2 * j] % 64 != 0)
                ++j;
            runs.push_back({i, j - i});
            i = j;
        }
        const size_t rb = kv_rb();
        uint8_t* base = (uint8_t*) l.hrows;
        std::atomic<bool> bad{false};
        {
            std::lock_guard<std::mutex> lk(sp_mu);
            const int nt = sp_io->size();
            sp_io->start([&](int t) {
                for (size_t r = (size_t) t; r < runs.size(); r += (size_t) nt) {
                    const int i = runs[r].first, k = runs[r].second;
                    if (!sp_file.read(base + (size_t) l.hset[2 * i + 1] * rb, (size_t) k * rb,
                                      sp_off(l.region, l.hset[2 * i])))
                        bad = true;
                }
            });
            sp_io->wait();
            sp_rows += nm;
            ++sp_reads;
            sp_read_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        if (bad) return fail("a read from the drive failed");
        k::kv_hidx(l.hset, nm, l.hdrop, nd, l.hidx, s);
        return true;
    }
    // KV spill, before a forward from position p0: every region's rows stored since the last time onto the file (from
    // the newest tier, which a forward of at most a chunk does not wrap past them); a forward from before them (a
    // rewind) moves the mark back - its positions are written again
    bool spill_flush(int64_t p0, int64_t end, std::string& err) {
        if (!spill() || sp_lay.empty()) return true;
        mtp_settle();
        for (Gpu& gp : G) {
            CK(cudaSetDevice(gp.dev));
            CK(cudaDeviceSynchronize());
        }
        const size_t rb = kv_rb();
        for (size_t r = 0; r < sp_lay.size(); ++r) {
            const Layer* l = sp_lay[r];
            if (!l) continue;
            const int64_t b = std::min<int64_t>(l->hi, end);
            int64_t a = std::max<int64_t>(sp_done[r], b - sp_res);
            const uint8_t* base = (const uint8_t*) l->hrows;
            while (a < b) {
                const int64_t slot = a % sp_res;
                const int64_t k = std::min<int64_t>({b - a, 64 - a % 64, sp_res - slot});
                if (!sp_file.write(base + (size_t) slot * rb, (size_t) k * rb, sp_off((int) r, a))) {
                    err = "KV spill: a write to " + sp_file.path() + " failed (the drive full?)";
                    return false;
                }
                a += k;
            }
            sp_done[r] = std::max<int64_t>(sp_done[r], b);
            if (p0 < sp_done[r]) sp_done[r] = p0;
        }
        return true;
    }
    // (--kv-streaming auto: the ring asked for, and whether this plan took streaming - o.kv_resident is then its ring)
    int64_t kv_auto_n = 0;
    bool kv_auto_set = false;
    void kv_auto_reset() {
        if (kv_auto_set) o.kv_resident = 0;
        kv_auto_set = false;
        sp_res = 0;
        sp_tried = false;
    }
    // the host's rows of every indexed layer (and the MTP block's) at this context, with the rows' current format
    double kv_host_bytes() const {
        int nix = 1;
        for (int il = 0; il < g.n_layer; ++il) nix += g.swa[(size_t) il] ? 0 : 1;
        return (double) nix * (double) o.max_ctx * (double) kv_rb() * (double) cache_copies();   // (PR2) one pinned row set per conversation
    }
    // (--kv-streaming auto) whether the RAM holds `host` bytes of rows beside the system's headroom (the larger of
    // 8 GB and a tenth of the RAM; HY4_RAM_HEADROOM_GB sets it) - left: what it has for them
    static bool kv_ram_holds(double host, double& left) {
        const uint64_t avail = ram_available(), ram = ram_total();
        double head = std::max(8.0 * 1073741824.0, 0.1 * (double) ram);
        if (const char* h = std::getenv("HY4_RAM_HEADROOM_GB")) head = std::max(0.0, std::atof(h)) * 1073741824.0;
        left = avail == 0 ? 1e30 : std::max(0.0, (double) avail - head);
        return avail == 0 || left >= host;
    }
    // (--kv-streaming auto: streaming for more routed experts in VRAM too - opt-in, HY4_KV_MORE=1: on one V100 with
    //  Maya-XS at 128K it read a 16K prompt 2% faster but a 48K one 1.1% slower, decode equal; off until it is chosen
    //  per PC by a measurement)
    static bool kv_more_on() {
        const char* e = std::getenv("HY4_KV_MORE");
        return e && *e && std::atoi(e) != 0;
    }
    // (the indexer's pooled keys and its value | gate ring: 2B a value with Q8 rows, else 4B)
    size_t pool_b() const { return kv_8bit() ? 2 : 4; }
    // (every compressed row format's kernels take a latent of 512 + 64 values)
    bool kv_fmt_rows() const { return g.kv_lora == 512 && g.rope == 64; }
    // every layer's caches at this context, in GB, in the given row format (the plan's INFO line)
    double cache_gb(kv::KvFmt fmt) const {
        const double rb = fmt == kv::KvFmt::F16 ? (double) g.kv_row() * 2
                                                : (double) kv::kv_row_bytes(fmt, g.kv_lora, g.rope),
                     pb = (fmt == kv::KvFmt::Q8) ? 2 : 4;
        double b = 0;
        for (int il = 0; il < g.n_layer; ++il)
            b += g.swa[(size_t) il] ? ring * rb
                                    : (double) ix_rows_bytes((size_t) rb) + (double) (o.max_ctx / g.ix_kpool + 1) * g.ix_dim * pb +
                                          (double) ring * 2 * g.ix_dim * pb;
        return b / 1e9;
    }
    // a layer's VRAM without its routed experts (its dense matrices and caches), and an expert's (its blob)
    size_t dense_bytes(int il) const {
        size_t b = 0;
        const std::string pre = "blk." + std::to_string(il) + ".";
        for (const auto& [n, t] : pk.t)
            if (n.compare(0, pre.size(), pre) == 0 && n.find("_exps.") == std::string::npos) b += t.bytes + 256;
        if (g.swa[(size_t) il]) b += (size_t) ring * kv_rb() * cache_copies();
        else
            b += cache_copies() * (ix_rows_bytes() + (size_t) (o.max_ctx / g.ix_kpool + 1) * g.ix_dim * pool_b() +
                 (size_t) ring * 2 * g.ix_dim * pool_b());
        return b;
    }
    size_t expert_bytes(int il) const {
        size_t b = 0;
        const std::string pre = "blk." + std::to_string(il) + ".";
        for (const auto& [n, t] : pk.t)
            if (n.compare(0, pre.size(), pre) == 0 && n.find("_exps.") != std::string::npos) b += t.bytes;
        return g.n_expert ? b / (size_t) g.n_expert + 768 : 0;
    }
    size_t layer_bytes(int il) const {
        size_t b = 0;
        const std::string pre = "blk." + std::to_string(il) + ".";
        for (const auto& [n, t] : pk.t)
            if (n.compare(0, pre.size(), pre) == 0) b += t.bytes + 256;
        // caches
        if (g.swa[(size_t) il]) b += (size_t) ring * kv_rb() * cache_copies();
        else
            b += cache_copies() * (ix_rows_bytes() + (size_t) (o.max_ctx / g.ix_kpool + 1) * g.ix_dim * pool_b() +
                 (size_t) ring * 2 * g.ix_dim * pool_b());
        return b;
    }
    // the buffers a GPU allocates for a forward (scratch()): the chunk's activations (Tc rows), the token path's int8
    // inputs and experts (W rows), the attention / indexer sub-batches' (kSub rows) and the GEMMs' weight band
    static constexpr int kSub = 64;
    // A prompt chunk's attention (and Engram, and the dense FFN of the lead layer) in sub-chunks of ta() rows, its
    // routed experts over the whole chunk (HY4_ATTN_SUB=N; 0: the chunk's): the attention's buffers - ~0.9 MB a row,
    // the heads' queries and outputs in the latent space - sized for the sub-chunk, the FFN's (~0.3 MB a row) for the
    // chunk, so a larger chunk fits the same VRAM, and the experts get several times the rows a call: an expert's
    // weights decoded and streamed once a chunk, its GEMMs over more rows (the busy ones on cuBLAS, HY4_FAT_ROWS).
    // The rows' sums are the same kernels' in the same order: only the experts' sets see more rows at once.
    int attn_sub = 0;
    int attn_sub_env = -1;
    int ta() const { return attn_sub > 0 && attn_sub < Tc ? attn_sub : Tc; }
    // --chunk auto: the chunks tried above kChunkBase, largest first (hy4_plan.hpp's chunk_pick)
    static constexpr int kChunkBase = 1024;
    static constexpr int kChunks[2] = {4096, 2048};
    static constexpr int kStage = 128;   // (a prompt's streamed experts a pass)
    static constexpr int kPs = 96;       // (HY4_PSTREAM: experts a pass, at most - its second buffer's slots)
    char ps_route[160] = {0};           // (its INFO line about the route)
    bool ps_want = [] { const char* v = std::getenv("HY4_PSTREAM"); return v && std::atoi(v) != 0; }();   // (off; =1: on)
    int tp_stage_cap() const {
        static const int cap = hy4::parse_tp_stage_slots(std::getenv("HY4_TP_STAGE_SLOTS"), kStage);
        return cap;
    }
    int stage_slots() const {
        if (hs_on && hs_host && hs_stage_slots > 0) return hs_stage_slots;
        return hy4::tp_stage_slots_for_group(G.size(), tp_stage_cap(), kStage, ps_want ? kPs : 0);
    }
    // tensor parallel with the CPU lane: a prompt chunk of this many rows or more has every member send its share of
    // the experts no member holds to its own GPU (kShareThreads copy a member's pass into its bounce); a shorter one
    // is member 0's alone, the CPU lane or its GPU as on the layer split
    static constexpr int kTpStream = 256;
    static constexpr int kShareThreads = 8;
    // The indexed layers' keys a dense (tensor-core) prompt sub-batch spans at most: beyond, the gathering kernel.
    // Both read the indexer's same picks (the dense one masks every other key out), so the limit moves no pick - only
    // which kernel sums a token's attention.  The dense path's time grows with the span, the gathering kernel's does
    // not: on V100s (one, and three in tensor parallel) they cross at 23-24 thousand positions.  kDenseBase: what every
    // start's plan holds (the limit before v1.1.68); kDense: the spans tried above it, largest first, taken where the
    // GPUs have tensor cores and the plan keeps what it comes to at kDenseBase (hy4_plan.hpp's dense_pick) - the
    // buffers cost ~75 MB a GPU per 8192 positions more.  HY4_DENSE_MAX=N: that span alone tried (8192: as before).
    static constexpr int kDenseBase = 8192;
    static constexpr int kDense[2] = {24576, 16384};
    static constexpr int kDenseTop = 65536;   // (HY4_DENSE_MAX's most)
    int dense_max = kDenseBase;
    // The indexer's scores on the prompt path.  A token scores every pooled key before it, so the scoring grows with
    // the prompt's length without a bound (the picks themselves stay top_k): past ix_gemm_from positions a sub-batch's
    // heads . keys products are GEMMs over slabs of the pools (ix_gemm 16: F16 on the tensor cores, 32: F32) and a
    // small kernel sums the heads - the same picks but where two scores at the threshold are a rounding apart.  Up to
    // ix_gemm_from (kDenseBase: the prompts that read as before) and on the token path, ix_score's own kernel.
    // No buffer of its own: the queries in xh16, an F32 cache's pooled keys in wband, the products in sS.
    // HY4_IX_GEMM=0 / 16 / 32: that one (default: 16 where every GPU has tensor cores, not on AMD);
    // HY4_IX_GEMM_FROM=N: from N positions on.
    int ix_gemm = 0;
    int ix_gemm_from = kDenseBase;
    // The indexed layers' attention past the dense span, on the prompt path: a sub-batch's tokens pick top_k keys
    // each, and neighbours pick much the same pools - so the pools any of them picks (ix_union) are gathered once and
    // the dense path's two GEMMs run over those rows alone, each token's own picks kept by the mask (attn_sparse).
    // Taken where the rows fit the dense path's buffers (dense_max keys: no buffer of its own), else the gathering
    // kernel as before.  On where the dense span is tried (tensor cores, not AMD); HY4_SPARSE=0 / 1 sets it.
    bool sparse_attn = false;
    int sparse_sub = kSub;   // (HY4_SPARSE_SUB: the tokens a gathered piece)
    // (inside the dense span, past kDenseBase: the gathered rows taken where they are under this share of the span's -
    //  the GEMMs' time goes with the rows; HY4_SPARSE_FRAC, percent; 0: the span's own dense path there)
    int sparse_frac = 75;
    const bool sparse_stat = std::getenv("HY4_SPARSE_STAT") != nullptr;
    std::atomic<long long> sp_st[4] = {};   // (sub-batches taken, their rows, not taken, the most rows)
    // HY4_LAT16=1: a prompt chunk's latent rows rounded to F16 once a layer for the routed experts' gate / up sets
    // (their tensor-core tiles then load 8 values at once instead of rounding the F32 rows themselves - the same
    // bits), a Tc x n_lat F16 buffer more a GPU.  Not with tensor parallel.  Off by default
    const bool lat16_on = [] {
        const char* e = std::getenv("HY4_LAT16");
#if defined(MAYA_USE_HIP)
        return e == nullptr || std::atoi(e) != 0;   // AMD: enables native RDNA3 WMMA expert prefill & FP16 helper wire
#else
        return e != nullptr && std::atoi(e) != 0;
#endif
    }();
    const bool ix_check = std::getenv("HY4_IX_CHECK") != nullptr;
    std::atomic<long long> ix_chk[4] = {};   // (tokens, tokens with another pick, picks, other picks)
    // Tensor parallel, the prompt path: every member scored and picked every token of a chunk for its own heads - the
    // same work N times.  With ix_split member m scores and picks its share of the chunk's sub-batches alone, the
    // picks go round as 16-bit pool numbers through the host's memory (tp_ixw [Tc][ixw_ld], member j's flag in
    // tp_ixf), each member unpacks the others' (ix_unpack: ix_select's own form) - the same picks, the scoring's time
    // a member's share.  Past ix_split_from positions, where a pool's number fits 16 bits.  On but on AMD;
    // HY4_IX_SPLIT=0 / 1, HY4_IX_SPLIT_FROM=N.
    bool ix_split = false;
    int ix_split_from = kDenseBase;
    uint16_t* tp_ixw = nullptr;
    unsigned* tp_ixf = nullptr;
    int ixw_ld = 0;
    // the prompt path's F16 rows of the cache a layer's dense sub-batches read (kbuf): a window's and a chunk's, or an
    // indexed layer's up to dense_max (an 8-bit cache dequantized there; F16's read in place but where a ring wraps)
    size_t deq_rows() const { return dense_kbuf_rows((size_t) g.n_swa, (size_t) ta(), (size_t) dense_max, kSub); }
    static constexpr size_t kBand = 32u << 20;   // (values: a dense matrix decoded to F16 this much at a time)
    // HY4_ATTN_SUB: a layer's attention matrices (Hy4-flash: ~70 M values a layer) decoded to F16 once for all its
    // sub-chunks - the sub-chunks of a chunk run a layer at a time, so each sub-chunk's GEMMs would decode them again
    // (a V100, a 16K prompt in sub-chunks of 1024: 0.9 s of f16_rows).  HY4_WCACHE=0: decoded a GEMM at a time
    // (values; HY4_WCACHE_M=N: N Mi values - a 64-head layer's matrices come to ~137 Mi, past the default's 80 the
    //  last of them decoded again for every sub-chunk)
    static size_t wcache_n() {
        static const size_t n = std::getenv("HY4_WCACHE_M") ? (size_t) std::max(16, std::atoi(std::getenv("HY4_WCACHE_M"))) << 20
                                                            : (size_t) 80u << 20;
        return n;
    }
    bool wc_on = false;
    size_t wc_used = 0;
    std::vector<std::pair<const uint8_t*, size_t>> wc_map;   // (a matrix's bytes -> its F16 rows' offset)
    void wc_reset(bool on) {
        static const bool off = std::getenv("HY4_WCACHE") && std::getenv("HY4_WCACHE")[0] == '0';
        wc_on = on && !off;
        wc_used = 0;
        wc_map.clear();
    }
    // matrix w (rows of k values, n of them) as F16 rows in the cache - decoded at its first use while the cache is on;
    // nullptr: off, or no room (the caller decodes it as before)
    const uint16_t* wc_get(Gpu& gp, int type, const uint8_t* w, size_t ld, int k, int n) {
        if (!wc_on || gp.wcache == nullptr) return nullptr;
        for (const auto& [p, off] : wc_map)
            if (p == w) return gp.wcache + off;
        const size_t need = (size_t) k * n;
        if (wc_used + need > wcache_n()) return nullptr;
        (void) ld;
        if (!iq::f16_rows(type, w, k, n, gp.wcache + wc_used, k, gp.s)) return nullptr;
        wc_map.push_back({w, wc_used});
        wc_used += (need + 127) / 128 * 128;
        return gp.wcache + wc_map.back().second;
    }
    // (H, ff: the most heads and the widest dense / shared FFN a layer gives the GPU - a tensor-parallel member's share)
    size_t scratch_floats(size_t& f16, size_t& ints, size_t H = 64, size_t ff = 0) const {
        if (ff == 0) ff = (size_t) g.n_ff;
        const size_t E = g.n_embd, hc = g.hc, maxk = (size_t) g.ix_top_k + g.ix_kpool, T = (size_t) Tc;
        const size_t A = (size_t) ta();   // (the attention's rows: HY4_ATTN_SUB's sub-chunk)
        const size_t lat = g.n_lat, ffe = g.n_ff_exp, npool = (size_t) (o.max_ctx / g.ix_kpool + 1);
        const size_t egc = (size_t) std::max(1, pk.eg.cols()) * std::max(1, pk.eg.head_dim);
        size_t f = T * hc * E + 2 * T * E + 4 * A * E + T * hc + 2 * A * g.q_lora + A * H * g.k_mla + A * H * g.kv_row() +
                   A * g.kv_row() + A * H * g.kv_lora + 2 * A * H * g.v_mla + std::max(3 * A * ff, 3 * T * ffe) +
                   T * g.n_expert + T * 16 + 2 * T * lat;
        f += W * lat * 2 / 32 + 16 * W * ffe + 16 * W * ffe / 32 + 16 * W * lat;               // (the token path)
        f += k::attn_ws_floats(kSub, (int) H, g.kv_lora, (int) maxk) + kSub * npool;           // (the sub-batches)
        f += A * (g.ix_heads * g.ix_dim + 3 * g.ix_dim + g.ix_heads) + A + A * egc + A * (hc + 1) * E + T * E;
        f += 16 * T * lat + W * E + (size_t) W * g.n_vocab;                                     // (the sets' y, head)
        f += W * E / 32;                                                                        // (the side stream's)
        const size_t qk = std::max({H * (size_t) g.v_mla, ff, H * (size_t) g.kv_lora, (size_t) g.q_lora, egc, E});
        f16 = std::max(A * qk, T * std::max({E, lat, ffe})) + kBand + 16 * T * ffe + (lat16_on ? T * lat : 0) +
              (A < T ? wcache_n() : 0);
        ints = T * 16 + 3 * T + A * maxk + A + 2 * 16 * T + 1024 + (16 * T / 32 + 1024) + 4 * 16 * W + W * qk / 4 +
               2 * W * lat / 4 + 16 * W * ffe / 4 + A * egc / 4 + W * E / 4;
        return f;
    }
    size_t scratch_bytes(size_t H = 64, size_t ff = 0) const {
        size_t f16 = 0, ints = 0;
        const size_t f = scratch_floats(f16, ints, H, ff);
        const size_t att = dense_att_values(kSub, H, (size_t) g.n_swa, (size_t) dense_max);
        return f * 4 + f16 * 2 + ints * 4 + att * 6 + (size_t) kSub * dense_max * 4 + deq_rows() * g.kv_row() * 2 +
               pick_bytes() + (96u << 20);
    }

    int main_gi = 0;
    int load_nt(int cap) const {
        return hy4::load_threads(o.cpu_threads, (int) std::thread::hardware_concurrency(), cap);
    }
    // The drafts' copy of the output head in Q4_K (ggml's own rounding, the BF16 rows a thread a share): a quarter of the
    // BF16 head's bytes for the drafts' top token - the drafts are checked by the model's own head, so only how often
    // they hold depends on it (HY4_DRAFT_HEAD=q8: Q8_0, half the bytes)
    bool draft_head_q4k(Gpu& hg, std::string& err) {
        VPart vpart(kVDrafter);
        const Tensor* t = need("output.weight", err);
        if (!t) return false;
        const int k = g.n_embd;
        const size_t rows = (size_t) t->n(1), rb = iq::row_bytes(iq::kQ4_K, k);
        if (k % 256 || rb == 0) {
            err = "the drafts' head: rows of " + std::to_string(k) + " are not whole Q4_K blocks";
            return false;
        }
        std::vector<uint8_t> q(rows * rb);
        const uint16_t* src = (const uint16_t*) pk.data(*t);
        const int nt = load_nt(32);
        std::vector<std::thread> th;
        for (int w = 0; w < nt; ++w)
            th.emplace_back([&, w] {
                std::vector<float> x((size_t) k);
                for (size_t r = (size_t) w; r < rows; r += (size_t) nt) {
                    for (int i = 0; i < k; ++i) {
                        const uint32_t b = (uint32_t) src[r * (size_t) k + (size_t) i] << 16;
                        std::memcpy(&x[(size_t) i], &b, 4);
                    }
                    quantize_row_q4_K_ref(x.data(), q.data() + r * rb, k);
                }
            });
        for (auto& x : th) x.join();
        uint8_t* d = nullptr;
        if (!hg.alloc(d, q.size(), err)) return false;
        CK(cudaMemcpy(d, q.data(), q.size(), cudaMemcpyHostToDevice));
        out_draft.w = d;
        out_draft.type = iq::kQ4_K;
        out_draft.k = k;
        out_draft.n = (int) rows;
        out_draft.batch = 1;
        out_draft.ld = rb;
        const char* e = std::getenv("HY4_TP_DRAFT_HEAD");
        if (head_tp && tp > 1 && !(e && std::atoi(e) == 0)) {   // (its rows over the members, as the output head's)
            draft_m.assign((size_t) tp, Mat());
            d_res.assign((size_t) tp, nullptr);
            for (int j = 0; j < tp; ++j) {
                Gpu& gp = G[(size_t) mem[(size_t) j]];
                CK(cudaSetDevice(gp.dev));
                uint8_t* dm = nullptr;
                if (!gp.alloc(dm, (size_t) head_rows * rb, err) || !gp.alloc(d_res[(size_t) j], 4, err)) return false;
                CK(cudaMemcpy(dm, q.data() + (size_t) j * head_rows * rb, (size_t) head_rows * rb, cudaMemcpyHostToDevice));
                Mat& m = draft_m[(size_t) j];
                m = out_draft;
                m.w = dm;
                m.n = head_rows;
            }
            CK(cudaSetDevice(hg.dev));
            out_draft_own = out_draft;
            out_draft_own.w = out_draft.w + (size_t) tp * head_rows * rb;
            out_draft_own.n = (int) rows - tp * head_rows;
            const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
            if (!hg.alloc(dh_cnt, 1, err)) return false;
            CK(cudaMemset(dh_cnt, 0, sizeof(unsigned)));
            CK(cudaHostAlloc(&tp_dh, sizeof(float) * (size_t) k, fl));
            CK(cudaHostAlloc(&tp_dr, sizeof(float) * 16 * (size_t) tp, fl));
            CK(cudaHostAlloc(&tp_fdh, sizeof(unsigned) * kLine, fl));
            CK(cudaHostAlloc(&tp_fdr, sizeof(unsigned) * kLine * (size_t) tp, fl));
            std::memset(tp_fdh, 0, sizeof(unsigned) * kLine);
            std::memset(tp_fdr, 0, sizeof(unsigned) * kLine * (size_t) tp);
            std::memset(tp_dr, 0, sizeof(float) * 16 * (size_t) tp);
            draft_tp = true;
            info.push_back("INFO tensor parallel: the drafts' head (its Q4_K copy) over the members and the head's GPU too");
        }
        return true;
    }
    // the current GPU's memory bandwidth: a copy of 256 MB within it, timed (GB/s; 0 and err: it failed)
    double measure_bw(std::string& err) {
        const size_t b = 256u << 20;
        void *a = nullptr, *c = nullptr;
        if (cudaMalloc(&a, b) != cudaSuccess || cudaMalloc(&c, b) != cudaSuccess) {
            cudaGetLastError();
            if (a) cudaFree(a);
            return 1.0;   // (no room for the probe: every GPU alike then)
        }
        double best = 0;
        for (int r = 0; r < 3; ++r) {
            const double t0 = now_s();
            if (cudaMemcpy(c, a, b, cudaMemcpyDeviceToDevice) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                err = "a copy within the GPU failed";
                cudaFree(a);
                cudaFree(c);
                return 0;
            }
            best = std::max(best, 2.0 * b / 1e9 / std::max(1e-9, now_s() - t0));
        }
        cudaFree(a);
        cudaFree(c);
        return best;
    }
    // the DFly2 drafter's VRAM on the head's GPU (a pack that has it, while the plan counts it - df_room, load's
    // choice: with drafting on and off alike; else 0): hy4_plan.hpp's dfly_bytes over the pack's tensors
    bool df_room = false;
    double dfly_plan_bytes(bool shadow_kv = false) const {
        if (!df_room || pk.num("dfly_layers") < 1) return 0;
        const char* bf_env = std::getenv("HY4_DFLY_BF16");
        const bool keep_bf16 = bf_env && std::atoi(bf_env) != 0;
        double file = 0;
        const std::string pre = "model.dfly_layers.";
        for (const auto& [n, t] : pk.t)
            if (n.compare(0, pre.size(), pre) == 0)
                file += (!keep_bf16 && t.type == "BF16" ? 0.56 : 1.0) * (double) t.bytes + 256;
        const bool own_head = pk.num("dfly_own_lm_head") > 0;
        const Tensor* ot = pk.get("output.weight");
        const double head = !own_head && ot && ot->type == "BF16"
                                ? (double) g.n_vocab * (double) iq::row_bytes(iq::kQ4_K, g.n_embd)
                                : 0;
        // (PR2) each extra conversation owns a DFly2 pick snapshot (df.snap/snap_nk); dfly_bytes() counts one.
        const double snaps = (double) (cache_copies() - 1) * (double) pk.num("dfly_layers") * (double) W *
                             (double) (g.ix_top_k + g.ix_kpool + 1) * 4;
        // (PR4) streamed KV gathers the drafter's picked rows into df.pick [W * (maxk + W)] on head_gpu.
        const double pick_b = kv_res() > 0 ? (double) W * (double) (g.ix_top_k + g.ix_kpool + W) * (double) kv_rb() : 0.0;
        const double sh_kv = shadow_kv ? (double) pk.num("dfly_layers") * (double) o.max_ctx * (double) kv_rb() * (double) cache_copies() : 0;
        return dfly_bytes(file, head, (long long) pk.num("dfly_layers"), W, g.ix_top_k + g.ix_kpool, g.n_embd,
                          (long long) pk.num("dfly_ff")) + snaps + pick_b + sh_kv;
    }
    // the MTP block's VRAM on the head's GPU (a pack that has the block, while the plan counts it - mtp_room, load's
    // choice: with drafting on and off alike, as the DFly2 drafter's; else 0): its matrices rounded to Q8_0 and a
    // prompt chunk of its rows (hy4_plan.hpp's mtp_rows_bytes).  Under tensor parallel its pass's own scratch and the
    // drafts' head rows are counted with it (mtp_counted)
    bool mtp_room = false;
    bool mtp_counted() const { return mtp_room && g.n_mtp > 0; }
    double mtp_plan_bytes() const {
        if (!mtp_counted()) return 0;
        // (its tensors already quantized in the file load as they are - mat() rounds BF16 ones only: their whole size,
        //  hy4_plan.hpp's mtp_block_bytes, #1295)
        double kept = 0;
        const std::string pre = "blk." + std::to_string(g.n_layer) + ".";
        for (const auto& [n, t] : pk.t)
            if (n.compare(0, pre.size(), pre) == 0 && t.type != "BF16" && t.type != "F32" && t.type != "F16")
                kept += (double) t.bytes + 256;
        const double mtp_rb = ta() < Tc ? ((double) ta() * 4.0 + (double) Tc) * (double) g.n_embd * 4.0
                                        : mtp_rows_bytes(Tc, g.n_embd);
        return mtp_block_bytes((double) layer_bytes(g.n_layer), kept, mtp_q4k_saved()) + mtp_rb;
    }
    // HY4_MTP_Q4K: the MTP block's BF16 routed experts are rounded to Q4_K at load instead of Q8_0 (load_layer's
    // `q4`), so the plan's room for them is the difference between the two smaller; without it the experts the plan
    // left on the CPU lane would have fit in the ~1.8 GB the rounding frees
    double mtp_q4k_saved() const {
        if (!mtp_q4k_on() || g.n_mtp <= 0 || g.n_expert <= 0) return 0;
        const int lat = g.n_lat, ff = g.n_ff_exp;
        if (lat % 256 || ff % 256) return 0;
        const std::string p = "blk." + std::to_string(g.n_layer) + ".";
        for (const char* n : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}) {
            const Tensor* t = pk.get(p + n);
            if (!t || t->type != "BF16") return 0;
        }
        auto al = [](size_t b) { return (b + 255) / 256 * 256; };
        auto blob = [&](int type) {
            const size_t gb = iq::row_bytes(type, lat) * (size_t) ff, db = iq::row_bytes(type, ff) * (size_t) lat;
            return (double) al(2 * al(gb) + db);
        };
        return std::max(0.0, (blob(8) - blob(iq::kQ4_K)) * (double) g.n_expert);
    }
    // the drafters' room on the head's GPU: one drafter at a time (--mtp or --dfly2), so the larger of the two the plan
    // counts - with either of them on, or none, the plan is the same
    double draft_plan_bytes(bool shadow_kv = false) const {
        return std::max(mtp_plan_bytes(), dfly_plan_bytes(shadow_kv));
    }
    bool plan(std::string& err) {
        int ndev = 0;
        CK(cudaGetDeviceCount(&ndev));
        std::vector<int> devs = o.gpus;
        if (devs.empty())
            for (int i = 0; i < ndev; ++i) devs.push_back(i);
        for (int d : devs)
            if (d < 0 || d >= ndev) {
                err = "--gpus " + std::to_string(d) + ": " + std::to_string(ndev) + " GPUs visible";
                return false;
            }
        // (the GPUs' streams, their free VRAM and their memory's speed: read once - --chunk auto plans several chunks
        //  against the same readings)
        if (G.empty()) {
            G.resize(devs.size());
            free0.assign(devs.size(), 0.0);
            for (size_t i = 0; i < devs.size(); ++i) {
                G[i].dev = devs[i];
                CK(cudaSetDevice(devs[i]));
                CK(cudaStreamCreateWithFlags(&G[i].s, cudaStreamNonBlocking));
                CK(cudaEventCreateWithFlags(&G[i].ev, cudaEventDisableTiming | cudaEventBlockingSync));
                size_t fr = 0, tot = 0;
                CK(cudaMemGetInfo(&fr, &tot));
#if !defined(_WIN32)
                // a unified-memory GPU (an APU: Strix Halo / Gorgon Halo): its memory is the system's RAM, so what the
                // model may take is what the RAM has (MemAvailable: the model's own file cache counts as available - the
                // kernel drops it as the weights are copied in, the file is never held twice) less a headroom for the
                // system and the other programs, max(8 GiB, a tenth of the RAM) - HY4_RAM_HEADROOM_GB: another one
                int integrated = 0;
                if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, devs[i]) != cudaSuccess) {
                    cudaGetLastError();
                    integrated = 0;
                }
                if (integrated != 0) {
                    const uint64_t avail = ram_available(), ram = ram_total();
                    double head = std::max(8.0 * 1073741824.0, 0.1 * (double) ram);
                    if (const char* h = std::getenv("HY4_RAM_HEADROOM_GB")) head = std::max(0.0, std::atof(h)) * 1073741824.0;
                    if (avail > 0) {
                        // (the GPU's own share - an APU's BIOS carve-out - is not RAM the system counts: on top)
                        cudaDeviceProp pr{};
                        double own = 0.0;
                        if (cudaGetDeviceProperties(&pr, devs[i]) == cudaSuccess)
                            own = (double) gpu_own_free(pr.pciDomainID, pr.pciBusID, pr.pciDeviceID);
                        else
                            cudaGetLastError();
                        const double room = std::max(0.0, (double) avail - head) + own;
                        char ub[256];
                        std::snprintf(ub, sizeof ub, "INFO GPU%zu shares the system's memory: %.1f GB of it available, %.1f GB "
                                      "kept free for the system, %.1f GB for the model", i, (double) avail / 1e9, head / 1e9,
                                      std::min(room, (double) fr) / 1e9);
                        info.push_back(ub);
                        if (room < (double) fr) fr = (size_t) room;
                    }
                }
#endif
#if defined(_WIN32) && defined(MAYA_USE_HIP)
                // AMD under Windows (experimental), an APU's GPU (Strix Halo / Gorgon Halo): HIP counts its carve-out
                // plus shared system memory, and what fills into the shared part pages under Windows (GLM's #206,
                // maya-ds4's Maya-S at 2.45 tok/s on a 160 GB Strix Halo) - so the model keeps within the DEDICATED
                // memory DXGI reports, as GLM's engine and maya-ds4 do; and within Windows' commit (RAM + page file),
                // which every allocation on the APU's GPU is charged to, less max(8 GiB, a tenth of the RAM) for the
                // system and the other programs (HY4_RAM_HEADROOM_GB: another one).  HY4_APU_DEDICATED_GB=<n>: n GB
                // dedicated (a test: a smaller carve-out), =0: HIP's figure
                {
                    int integrated = 0;
                    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, devs[i]) != cudaSuccess) {
                        cudaGetLastError();
                        integrated = 0;
                    }
                    if (integrated != 0) {
                        double ded = 0.0;
                        if (const char* v = std::getenv("HY4_APU_DEDICATED_GB")) {
                            ded = std::max(0.0, std::atof(v)) * 1073741824.0;
                        } else {
                            cudaDeviceProp pr{};
                            if (cudaGetDeviceProperties(&pr, devs[i]) == cudaSuccess)
                                ded = (double) gpu_dedicated(pr.luid);
                            else
                                cudaGetLastError();
                        }
                        double room = (double) fr;
                        if (ded > 0.0 && ded < (double) tot) room = std::max(0.0, ded - (double) (tot - fr));
                        const double ram = (double) ram_total(), commit = (double) commit_available();
                        double head = std::max(8.0 * 1073741824.0, 0.1 * ram);
                        if (const char* h = std::getenv("HY4_RAM_HEADROOM_GB")) head = std::max(0.0, std::atof(h)) * 1073741824.0;
                        if (commit > 0.0) room = std::min(room, std::max(0.0, commit - head));
                        char ub[320];
                        std::snprintf(ub, sizeof ub, "INFO GPU%zu shares the system's memory (Windows): %.1f GB dedicated to "
                                      "it (HIP counts %.1f GB with shared memory), %.1f GB more may be committed, %.1f GB "
                                      "kept free for the system, %.1f GB for the model", i, ded / 1e9, (double) tot / 1e9,
                                      commit / 1e9, head / 1e9, std::min(room, (double) fr) / 1e9);
                        info.push_back(ub);
                        if (room < (double) fr) fr = (size_t) room;
                    }
                }
#endif
                free0[i] = (double) fr;
                G[i].bw = measure_bw(err);
                if (G[i].bw <= 0) return false;
            }
            // Concurrent compute-throughput probe across all GPUs (captures real boost/thermal/architecture ratios)
            if (devs.size() > 1) {
                std::vector<std::thread> pth;
                pth.reserve(devs.size());
                for (size_t i = 0; i < devs.size(); ++i)
                    pth.emplace_back([this, i] {
                        if (cudaSetDevice(G[i].dev) == cudaSuccess) G[i].comp = k::probe_compute();
                        else { (void) cudaGetLastError(); G[i].comp = 1.0; }
                    });
                for (auto& pt : pth) pt.join();
            } else if (!devs.empty()) {
                G[0].comp = 1.0;
            }
        }
        kv_auto_reset();
        attn_sub = (attn_sub_env >= 0 && o.tp <= 1) ? attn_sub_env : 0;
        std::vector<double> free_b(devs.size());
        if (late.gpus.size() != devs.size()) {
            late.init("hy4", o.pack, "MAYA_HY4_LATE_FILE", "MAYA_HY4_LATE_MB", devs.size());
            late_devs = devs;
            const std::string key = "hy4 late|" + draft_key(o);
            for (size_t i = 0; i < devs.size(); ++i) {
                int integrated = 0;
                if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, devs[i]) != cudaSuccess) cudaGetLastError();
                if (integrated == 0)
                    (void) late.read(i, key + "|gpu " + std::to_string(i), (size_t) std::max(0.0, o.reserve_of(i) * 1e9),
                                     maya::vramlate::asked(o.reserve_given, (size_t) std::max(0.0, o.reserve_of(i) * 1e9)),
                                     devs[i]);
            }
        }
        for (size_t i = 0; i < devs.size(); ++i) free_b[i] = free0[i] - o.reserve_of(i) * 1e9 - (double) scratch_bytes() -
                                                       (double) late.gpus[i].g.late;
        for (size_t i = 0; i < devs.size(); ++i) late.set_room(i, (size_t) std::max(0.0, free_b[i]));
        // the main GPU: the head's, the drafts', the window's coordination - the fastest memory (then the most VRAM)
        if (o.main_gpu >= (int) devs.size()) {
            err = "--main-gpu " + std::to_string(o.main_gpu) + ": " + std::to_string(devs.size()) + " GPUs given";
            return false;
        }
        main_gi = o.main_gpu;
        if (main_gi < 0) {
            main_gi = 0;
            for (size_t i = 1; i < devs.size(); ++i)
                if (G[i].bw > G[(size_t) main_gi].bw * 1.15 ||
                    (G[i].bw > G[(size_t) main_gi].bw / 1.15 && free_b[i] > free_b[(size_t) main_gi] + 1e9))
                    main_gi = (int) i;
        }
        // the vision tower's room for a picture: lent by the head GPU's scratch where that holds it (the smallest a
        // GPU's scratch can be in this start: a tensor-parallel member's share over every GPU given) - nothing is kept
        // free then; else the scratch is made longer by what it lacks (vis_keep)
        vis_lend = vis_keep = 0;
        if (vis_room > 0) {
            const char* vl = std::getenv("HY4_VISION_LEND");
            vis_lend_on = !(vl && vl[0] == '0');
            if (vis_lend_on) {
                const int N = (int) std::max<size_t>(1, devs.size());
                int sH = 64, sFF = 0;
                if (N > 1) {
                    sH = sFF = 1;
                    for (int il = 0; il < g.n_layer; ++il) sH = std::max(sH, (g.heads[(size_t) il] + N - 1) / N);
                    for (int ff : {g.n_ff, g.n_ff_exp * g.n_shared}) sFF = std::max(sFF, ((ff + N - 1) / N + 255) / 256 * 256);
                }
                vis_lend = (double) arena_bytes(sH, sFF);
            }
            vis_keep = vision_keep(vis_room, vis_lend);
        }
        free_b[(size_t) main_gi] -= vis_keep;
        // tensor parallel: --tp N, or auto (-1): over the largest group of GPUs of one kind when it holds everything -
        // the layer split otherwise (an INFO line says why)
#if defined(_WIN32) && defined(MAYA_USE_HIP)
        // (AMD under Windows, experimental: tensor parallel's hand-offs - flags in mapped host memory that the GPUs and
        //  the host's summing threads spin on - have never run there; auto takes the layer split, --tp N still asks)
        if (o.tp < 0 && devs.size() > 1) {
            o.tp = 0;
            info.push_back("INFO tensor parallel not taken on AMD under Windows (experimental there, not run yet): the "
                           "layers split over the GPUs - --tp N asks for it");
        }
#endif
        if (o.tp != 0 && o.tp != 1) {
            int N = o.tp;
            if (N < 0) {
                std::map<std::string, int> kinds;
                for (int d : devs) {
                    cudaDeviceProp pi{};
                    CK(cudaGetDeviceProperties(&pi, d));
                    N = std::max(N, ++kinds[std::string(pi.name) + "/" + std::to_string(pi.major) + std::to_string(pi.minor)]);
                }
            }
            if (N >= 2) {
                auto undo = [&] {
                    tp = 0;
                    mtp_own = false;
                    head_tp = false;
                    mem.clear();
                    hel.clear();
                    tp_unsplit.clear();
                    tp_cap.clear();
                    TL.clear();
                    for (Gpu& gp : G) {
                        gp.sH = 64;
                        gp.sFF = 0;
                    }
                };
                // the MTP block's pass over a prompt chunk beside the next chunk: on a scratch of its own on the head's
                // GPU, counted here - where a member's plan does not hold it, the pass runs in line on the head's
                // scratch (said), and tensor parallel stays
                const bool want_own = mtp_counted() && !std::getenv("HY4_MTP_SYNC");
                std::vector<double> fb;
                auto split = [&](std::string& e) {
                    for (int own = want_own ? 1 : 0; own >= 0; --own) {
                        undo();
                        fb = free_b;
                        e.clear();
                        if (!tensor_split(ndev, devs, fb, e, N, own == 1)) continue;
                        if (want_own && !own && o.mtp) {   // (its room counted with drafting off too: said when on)
                            char mb[240];
                            std::snprintf(mb, sizeof mb, "INFO the MTP block's pass in line with the prompt's chunks: its "
                                          "own scratch (%.2f GB at a chunk of %d tokens) does not fit beside a member's "
                                          "plan on the head's GPU", (double) scratch_bytes() / 1e9, Tc);
                            info.push_back(mb);
                        }
                        return true;
                    }
                    return false;
                };
                // (--tp auto: where the group of N does not hold the model, one GPU fewer - the one left out holds the
                //  head, the drafts and a helper's share of the experts - before the layer split.  HY4_TP_DOWN=0: N only)
                const char* dn = std::getenv("HY4_TP_DOWN");
                const int n_min = o.tp < 0 && !(dn && std::atoi(dn) == 0) ? 2 : N, n_all = N;
                std::string terr;
                for (int n = N; n >= n_min; --n) {
                    std::string tn;
                    N = n;
                    if (split(tn)) {
                        if (!terr.empty())
                            info.push_back("INFO tensor parallel over " + std::to_string(n) + " GPUs (--tp auto): " + terr);
                        return true;
                    }
                    // (--kv auto: every member holds the whole cache - in 8-bit rows, 58% of its VRAM, when F16 does not fit)
                    if (o.kv < 0 && !kv_8bit() && kv_fmt_rows()) {
                        kv_fmt = kv::KvFmt::Q8;
                        std::string t8;
                        if (split(t8)) {
                            info.push_back("INFO the latent cache in 8-bit rows (--kv auto): with F16 rows tensor parallel "
                                           "does not hold this context (" + tn + ")");
                            if (!terr.empty())
                                info.push_back("INFO tensor parallel over " + std::to_string(n) + " GPUs (--tp auto): " + terr);
                            return true;
                        }
                        kv_fmt = kv::KvFmt::F16;
                        tn += "; in 8-bit rows: " + t8;
                    }
                    // (--kv-streaming auto: the indexed layers' rows beyond the ring in RAM - one copy there, shared by
                    //  the members - before a smaller group or the CPU lane: F16 rows, then 8-bit where --kv auto allows)
                    if (o.kv_streaming < 0 && !kv_auto_set && o.kv_resident == 0 && kv_auto_n > 0 &&
                        dfly_plan_bytes() <= 0) {
                        o.kv_resident = kv_auto_n;
                        double left = 0;
                        if (kv_res() > 0) {
                            const double pb = (double) pick_bytes();
                            for (double& f : free_b) f -= pb;
                            const kv::KvFmt was8 = kv_fmt;
                            std::string ts;
                            bool ok_s = false;
                            for (int q = 0; q < 2 && !ok_s; ++q) {
                                if (q == 1) {
                                    if (was8 == kv::KvFmt::Q8 || o.kv >= 0 || !kv_fmt_rows()) break;
                                    kv_fmt = kv::KvFmt::Q8;
                                }
                                ok_s = kv_ram_holds(kv_host_bytes(), left) && split(ts);
                            }
                            if (ok_s) {
                                kv_auto_set = true;
                                char sb[360];
                                std::snprintf(sb, sizeof sb, "INFO KV streaming (auto): tensor parallel over %d GPUs holds "
                                              "this context with the indexed layers' rows beyond the newest %d positions "
                                              "in RAM (%.2f GB, one copy for the members)%s", n, kv_res(),
                                              kv_host_bytes() / 1e9, kv_8bit() && was8 != kv::KvFmt::Q8 ? ", in 8-bit rows (--kv auto)" : "");
                                info.push_back(sb);
                                if (!terr.empty())
                                    info.push_back("INFO tensor parallel over " + std::to_string(n) + " GPUs (--tp auto): " + terr);
                                return true;
                            }
                            kv_fmt = was8;
                            for (double& f : free_b) f += pb;
                        }
                        o.kv_resident = 0;
                    }
                    terr += (terr.empty() ? "" : "; ") + tn;
                }
                N = n_all;   // (none held it: what follows weighs the whole group again)
                // The group does not hold every routed expert: each member takes as many of every layer's as its VRAM
                // holds (unsplit, the most routed first) and the others are the CPU lane's, as on the layer split: the
                // cache in 8-bit rows where --kv auto allows (more experts in VRAM), the MTP block's pass in line
                // (--tp auto takes it for a group of 3 GPUs or more; a group of 2 keeps the layer split, whose prompts
                //  read faster there, unless HY4_TP_LANE=1. HY4_TP_LANE=0: the layer split for every group. The INFO
                //  line says what the group would hold)
                {
                    const char* le = std::getenv("HY4_TP_LANE");
                    const bool lane_set = le && *le;
                    const bool lane_on = lane_set ? std::atoi(le) != 0 : N >= 3;
                    const bool asked = o.tp > 0 || lane_on;
                    const kv::KvFmt was = kv_fmt;
                    if (o.kv < 0 && kv_fmt_rows()) kv_fmt = kv::KvFmt::Q8;
                    undo();
                    fb = free_b;
                    std::string tl;
                    const bool fit_l = tensor_split(ndev, devs, fb, tl, N, false, true);
                    long long held = 0;
                    for (int c : tp_cap) held += c;
                    // (--kv-streaming auto: the indexed layers' rows beyond the ring in RAM too where the members then
                    //  hold more of every layer's experts)
                    if (fit_l && asked && held < g.n_expert && o.kv_streaming < 0 && !kv_auto_set && o.kv_resident == 0 &&
                        kv_auto_n > 0 && kv_more_on() && dfly_plan_bytes() <= 0) {
                        o.kv_resident = kv_auto_n;
                        double left = 0;
                        bool took = false;
                        if (kv_res() > 0 && kv_ram_holds(kv_host_bytes(), left)) {
                            const double pb = (double) pick_bytes();
                            undo();
                            std::vector<double> fs = free_b;
                            for (double& f : fs) f -= pb;
                            std::string ts;
                            const bool fit_s = tensor_split(ndev, devs, fs, ts, N, false, true);
                            long long held2 = 0;
                            for (int c : tp_cap) held2 += c;
                            if (fit_s && held2 > held) {
                                char sb[360];
                                std::snprintf(sb, sizeof sb, "INFO KV streaming (auto): the indexed layers' rows beyond "
                                              "the newest %d positions in RAM (%.2f GB, one copy for the members) give the "
                                              "group %lld of every layer's routed experts in VRAM instead of %lld", kv_res(),
                                              kv_host_bytes() / 1e9, held2, held);
                                info.push_back(sb);
                                took = kv_auto_set = true;
                                held = held2;
                                fb = fs;
                                tl = ts;
                                for (double& f : free_b) f -= pb;
                            }
                        }
                        if (!took) {
                            o.kv_resident = 0;
                            undo();
                            fb = free_b;
                            tl.clear();
                            tensor_split(ndev, devs, fb, tl, N, false, true);
                        }
                    }
                    const double pct = 100.0 * (double) std::min<long long>(held, g.n_expert) / g.n_expert;
                    if (fit_l && !asked) {
                        char lb[240];
                        if (lane_set)
                            std::snprintf(lb, sizeof lb, "HY4_TP_LANE=0 - the group would hold %.0f%% of the routed "
                                          "experts (HY4_TP_LANE=1 or --tp %d takes it)", pct, N);
                        else
                            std::snprintf(lb, sizeof lb, "a group of %d GPUs takes the CPU lane only with HY4_TP_LANE=1 "
                                          "or --tp %d - the group would hold %.0f%% of the routed experts", N, N, pct);
                        tl = lb;
                        undo();
                    } else if (fit_l) {
                        char lb[400];
                        std::snprintf(lb, sizeof lb, "INFO tensor parallel with the CPU lane: the group holds %.0f%% of the "
                                      "routed experts beside its own parts and caches (%s); the others are computed on the "
                                      "CPU for a token and sent to the GPUs for a prompt chunk, a share to each",
                                      pct, terr.c_str());
                        info.push_back(lb);
                        if (kv_8bit() && was != kv::KvFmt::Q8) info.push_back("INFO the latent cache in 8-bit rows (--kv auto)");
                        return true;
                    }
                    kv_fmt = was;
                    terr += "; with the CPU lane: " + tl;
                }
                if (o.tp > 0) {
                    err = terr;
                    return false;
                }
                undo();
                info.push_back("INFO tensor parallel not taken (" + terr + "): the layers split over the GPUs");
            }
        }
        const char* hse = std::getenv("HY4_SPLIT_HELPER");
        const int hs_env = hse && *hse ? std::atoi(hse) : -1;
        if (hs_env != 0 && devs.size() >= 2 && o.layer_split.empty() && o.tp <= 0 &&
            helper_split(devs, free_b, err, hs_env > 0)) {
            head_gpu = hs_lead;
            return true;
        }
        const Tensor* ot = pk.get("output.weight");
        double head_b = (ot ? (double) ot->bytes : 0) + (double) g.n_vocab * W * 4 + (64u << 20) +
                        (double) ring * g.n_embd * 4 * (double) cache_copies();   // (the states' ring)
        head_b += draft_plan_bytes();
        L.resize((size_t) g.n_layer);
        free_b[(size_t) main_gi] -= head_b;   // (the head and the MTP block on the main GPU)
        // the layers over the GPUs in order, each with `rho` of its routed experts in VRAM (the others on the CPU
        // lane): the largest rho the GPUs hold (at most --vram-experts), the GPUs filled in turn
        auto place = [&](double rho, bool apply) {
            int gi = 0;
            double left = free_b[0];
            for (int il = 0; il < g.n_layer; ++il) {
                const bool dense = il < g.n_dense_lead;
                const int n = dense ? 0 : std::min(g.n_expert, (int) std::floor(rho * g.n_expert));
                const double b = (double) dense_bytes(il) + (double) n * (double) expert_bytes(il);
                const double need = b;
                if (!o.layer_split.empty()) {
                    while (gi + 1 < (int) devs.size() && il >= o.layer_split[(size_t) gi]) {
                        ++gi;
                        left = free_b[(size_t) gi];
                    }
                    if (need > left) return false;
                } else {
                    while (need > left) {
                        if (++gi >= (int) devs.size()) return false;
                        left = free_b[(size_t) gi];
                    }
                }
                if (apply) {
                    L[(size_t) il].gpu = gi;
                    L[(size_t) il].n_res = n;
                }
                left -= b;
            }
            return true;
        };
        if (!o.layer_split.empty() && o.layer_split.size() + 1 != devs.size()) {
            err = "--layer-split: " + std::to_string(devs.size() - 1) + " first layers expected";
            return false;
        }
        const double cap = std::max(0.0, std::min(1.0, o.vram_experts));
        double rho = cap;
        if (cap < 1.0 || !place(1.0, false)) {   // (some experts on the CPU lane: room for the prompts' staging)
            double eb = 0;
            for (int il = 0; il < g.n_layer; ++il) eb = std::max(eb, (double) expert_bytes(il));
            for (double& f : free_b) f -= eb * stage_slots();
            // (one GPU: its staging slots are its scratch's end - a picture's room is lent from both)
            if (vis_lend > 0 && devs.size() == 1 && eb > 768) {
                vis_lend += (eb - 768) * stage_slots();
                const double keep = vision_keep(vis_room, vis_lend);
                free_b[(size_t) main_gi] += vis_keep - keep;
                vis_keep = keep;
            }
        }
        // what the model's own parts fit with (hy4_plan.hpp's kv_pick): as asked - else, in turn, with the cache in
        // 8-bit rows (--kv auto) and a picture's room kept, with the room of a smaller picture (F16 rows, then 8-bit:
        // as many patches as this VRAM holds, a sixteenth of the tower's largest picture at least - the server makes
        // the pictures that size), with F16 rows and no picture's room (pictures not asked for by name), with 8-bit
        // rows and no room.  Pictures go before the rows' precision.  A picture the scratch lends its room keeps
        // nothing free (keep_bytes 0): every step with one is then the step without, and pictures cost no row's
        // precision, no context and no expert its place
        const double vr = vis_room, vk = vis_keep;
        const long long vis_n = vr > 0 ? (long long) vgeo.max_pixels / ((long long) vgeo.patch * vgeo.patch) : 0;
        auto vis_bytes = [&](long long n) { return vis_room_of(n); };
        auto keep_bytes = [&](long long n) {
            return vision_keep(vis_bytes(n), vis_lend);
        };
        auto do_pick = [&]() { return kv_pick([&](kv::KvFmt fmt, double room) {
            const kv::KvFmt was = kv_fmt;
            kv_fmt = fmt;
            free_b[(size_t) main_gi] += vk - room;
            const bool fit = place(rho, false) || place(0.0, false);
            free_b[(size_t) main_gi] -= vk - room;
            kv_fmt = was;
            return fit;
        }, kv_fmt, o.kv < 0 && kv_fmt_rows(), vr > 0, o.vision_auto, vis_n,
           std::max<long long>(vis_n / 16, (long long) vgeo.min_pixels / ((long long) vgeo.patch * vgeo.patch) + 1), keep_bytes); };
        KvPick pick = do_pick();
        if (!pick.fits && o.kv_streaming < 0 && o.kv_resident == 0) {
            // --kv-streaming auto: nothing above fits - the indexed layers' rows beyond a ring in host memory (the
            // ring asked for, then a chunk's), where the RAM holds them beside its headroom
            for (const int64_t n : {kv_auto_n, (int64_t) 1}) {
                o.kv_resident = n;
                const double pb = (double) pick_bytes();
                if (kv_res() == 0) continue;
                for (double& f : free_b) f -= pb;
                const KvPick sp = do_pick();
                bool ram_ok = sp.fits;
                if (sp.fits) {
                    const kv::KvFmt was = kv_fmt;
                    kv_fmt = sp.fmt;
                    const double host = kv_host_bytes();
                    double left = 0;
                    ram_ok = kv_ram_holds(host, left);
                    // (--kv-spill auto: the RAM short of the rows - the newest positions' in RAM, the others on the
                    //  drive; VRAM: a position's slot number a layer)
                    if (!ram_ok && o.kv_spill != 0 && sp_plan(left, 1)) {
                        const double hb = (double) sp_nreg * ((double) o.max_ctx + (double) sp_res) * 4;
                        for (double& f : free_b) f -= hb;
                        if (do_pick().fits) {
                            ram_ok = true;
                            sp_tried = true;
                        } else {
                            for (double& f : free_b) f += hb;
                            sp_res = 0;
                        }
                    }
                    kv_fmt = was;
                    if (!ram_ok) {
                        char nb[320];
                        std::snprintf(nb, sizeof nb, "NOTE KV streaming not taken: the rows of a context of %lld tokens "
                                      "need %.1f GB of RAM, %.1f GB are available beside the system's headroom",
                                      (long long) o.max_ctx, host / 1e9, left / 1e9);
                        info.push_back(nb);
                    }
                }
                if (ram_ok) {
                    pick = sp;
                    kv_auto_set = true;
                    break;
                }
                for (double& f : free_b) f += pb;
                if (sp.fits) break;   // (the RAM, not the VRAM: a smaller ring does not help)
            }
            if (!kv_auto_set) o.kv_resident = 0;
        }
        if (pick.fits && pick.vision && pick.patches < vis_n) {
            // (a picture's room for fewer patches than the tower's largest: the engine says the size, the server
            //  resizes to it - `INFO vision=hy4 ... vision_max_pixels`)
            vgeo.max_pixels = (int) (pick.patches * vgeo.patch * vgeo.patch);
            vis_room = vis_bytes(pick.patches);
            vis_keep = keep_bytes(pick.patches);
            free_b[(size_t) main_gi] += vk - vis_keep;
            char sb[400];
            std::snprintf(sb, sizeof sb, "INFO pictures up to %d pixels on this GPU (the tower's largest: %lld): CUDA%d "
                          "has %.0f MB for a picture (%s) beside the model's dense parts and caches at this context, "
                          "the largest takes %.0f MB", vgeo.max_pixels, vis_n * vgeo.patch * vgeo.patch,
                          G[(size_t) main_gi].dev, vis_room / 1048576.0,
                          !vis_lend_on ? "kept free" : "lent by the prompt buffers", vr / 1048576.0);
            info.push_back(sb);
        }
        if (pick.fmt != kv_fmt) {
            const char* pn = pick.fmt == kv::KvFmt::Q8 ? "8-bit" : kv::fmt_name(pick.fmt);
            char qb[400];
            std::snprintf(qb, sizeof qb, "INFO the latent cache in %s rows (--kv auto): with F16 rows a context of %lld "
                          "tokens does not fit in the VRAM beside the model's dense parts%s (the cache: %.2f GB in %s "
                          "rows, %.2f GB in F16)", pn, (long long) o.max_ctx,
                          pick.vision && keep_bytes(pick.patches) > 0 ? " and a picture's room" : "",
                          cache_gb(pick.fmt), pn, cache_gb(kv::KvFmt::F16));
            info.push_back(qb);
            kv_fmt = pick.fmt;
        }
        if (vr > 0 && !pick.vision) {
            // (a card the model's own parts fill: no room kept for a picture - text only, said, rather than no start;
            //  --vision on asks for the tower by name and gets the error below)
            char vb[360];
            std::snprintf(vb, sizeof vb, "NOTE vision off: CUDA%d has no room for a picture (%.0f MB, %.0f MB for the "
                          "smallest it would take) beside the model's dense parts and caches at this context - text only",
                          G[(size_t) main_gi].dev, vis_room / 1048576.0, vis_bytes(std::max(1LL, vis_n / 16)) / 1048576.0);
            info.push_back(vb);
            free_b[(size_t) main_gi] += vis_keep;
            vis_keep = 0;
            vis_room = 0;
            o.vision = false;
            if (vis_tok >= 0) pk.eg.token_map[(size_t) vis_tok] = vis_tok_map;
        }
        // the largest share of every layer's routed experts the GPUs hold (at most rho; -1: not even none)
        auto most = [&](double r) {
            if (place(r, false)) return r;
            if (!place(0.0, false)) return -1.0;
            double lo = 0.0, hi = r;
            for (int it = 0; it < 30; ++it) {
                const double mid = 0.5 * (lo + hi);
                (place(mid, false) ? lo : hi) = mid;
            }
            return lo;
        };
        // --kv-streaming auto (the default): the cache fits, the routed experts do not all - the indexed layers' rows
        // beyond the ring in host memory too where that gives every layer more experts in VRAM and the RAM holds the
        // rows.  Nothing is read from the host until a conversation passes the ring; the same bits either way
        // (opt-in: HY4_KV_MORE=1 - off, only where nothing else fits, as before).  Not where the DFly2 drafter is planned: it reads
        // the trunk's rows in VRAM only, and streaming would leave it off
        if (o.kv_streaming < 0 && !kv_auto_set && o.kv_resident == 0 && kv_auto_n > 0 && kv_more_on() &&
            dfly_plan_bytes() <= 0) {
            const double ra = most(rho);
            const int na = ra < 0 ? -1 : (int) std::floor(ra * g.n_expert);
            const double rows0 = (double) ix_rows_bytes();
            o.kv_resident = kv_auto_n;
            if (ra >= 0 && ra < cap && kv_res() > 0) {
                const double pb = (double) pick_bytes();
                for (double& f : free_b) f -= pb;
                const double rs = most(rho);
                const int ns = rs < 0 ? -1 : (int) std::floor(rs * g.n_expert);
                double left = 0;
                const double host = kv_host_bytes();
                if (ns > na && kv_ram_holds(host, left)) {
                    kv_auto_set = true;
                    char sb[400];
                    std::snprintf(sb, sizeof sb, "INFO KV streaming (auto): the indexed layers' rows beyond the newest %d "
                                  "positions in RAM (%.2f GB) give every layer %d routed experts in VRAM instead of %d "
                                  "(%.2f GB of VRAM a layer's rows -> %.2f GB)", kv_res(), host / 1e9, ns, na,
                                  rows0 / 1e9, (double) ix_rows_bytes() / 1e9);
                    info.push_back(sb);
                } else {
                    for (double& f : free_b) f += pb;
                }
            }
            if (!kv_auto_set) o.kv_resident = 0;
        }
        if (!place(rho, false)) {
            double lo = 0.0, hi = rho;
            if (!place(0.0, false)) {
                // (what helps: a smaller context only above the smallest one offered - the setup's 4K, maya.py's
                //  HY4_CONTEXTS - else a smaller size of the model or more VRAM)
                constexpr long long kLeastCtx = 4096;
                err = std::string("the model's dense parts and caches do not fit in the GPUs' VRAM even with every routed "
                                  "expert on the CPU") + (o.kv < 0 && kv_fmt_rows() ? " and the latent cache in 8-bit rows" : "") +
                      ((long long) o.max_ctx > kLeastCtx
                           ? " (--max-context smaller, a smaller size of the model, or more GPUs)"
                           : " (at the smallest context, 4096 tokens: a smaller size of the model, a card with more VRAM, "
                             "or more GPUs)");
                return false;
            }
            for (int it = 0; it < 30; ++it) {
                const double mid = 0.5 * (lo + hi);
                (place(mid, false) ? lo : hi) = mid;
            }
            rho = lo;
        }
        place(rho, true);
        head_gpu = main_gi;
        return true;
    }

    // Heterogeneous Lead + Expert-Helper parallel split (HY4_SPLIT_HELPER):
    // Fast smaller-VRAM GPU (lead) holds all dense layers + head + drafter + KV (or F16 KV streaming ring) + hot
    // routed experts; slower large-VRAM GPU (peer) holds all cold routed experts (or all 20,992 when VRAM allows so
    // HY4_HOT swaps need zero copy back to peer). Both execute each MoE layer's routed experts in parallel.
    // (opt-in: HY4_HS_STAGE_STATIC=1; helper host prompt chunks keep one static host list per layer and reuse the
    //  staged weights across the two ping-pong halves; HY4_HS_STAGE_SLOTS raises the helper host stage capacity past
    //  kStage when needed, e.g. 160 for 130 host experts)
    static bool hs_stage_static_env() {
        const char* v = std::getenv("HY4_HS_STAGE_STATIC");
        return v != nullptr && *v && std::atoi(v) != 0;
    }
    static int hs_stage_slots_env() {
        const char* v = std::getenv("HY4_HS_STAGE_SLOTS");
        int n = (v && *v) ? std::atoi(v) : (hs_stage_static_env() ? 160 : kStage);
        if (n <= 0) n = hs_stage_static_env() ? 160 : kStage;
        return std::max(16, std::min(256, n));
    }

    bool helper_split(const std::vector<int>& devs, std::vector<double>& free_b, std::string& err, bool forced) {
        (void) err;
        hs_host = false;
        hs_peer_slots = 0;
        hs_stage_slots = 0;
        hs_static_ok = false;
        const int lead = main_gi;
        int peer = -1;
        for (int i = 0; i < (int) devs.size(); ++i)
            if (i != lead && (peer < 0 || free_b[(size_t) i] > free_b[(size_t) peer])) peer = i;
        if (peer < 0) return false;
        if (!forced && !(G[(size_t) lead].bw > G[(size_t) peer].bw * 1.4 &&
                         free_b[(size_t) peer] > free_b[(size_t) lead] * 1.5))
            return false;
        if (g.n_expert <= 0 || g.n_dense_lead >= g.n_layer) return false;
        double sum_eb = 0;
        for (int il = g.n_dense_lead; il < g.n_layer; ++il) sum_eb += (double) expert_bytes(il);
        if (sum_eb <= 0) return false;
        const int saved_attn_sub = attn_sub;
        double sub_credit = 0.0;
        const bool auto_sub = attn_sub == 0 && attn_sub_env < 0 && Tc > 2048 && !mtp_full && !dump && !inject;
        if (auto_sub) {
            const double old_sb = (double) scratch_bytes();
            attn_sub = 2048;
            const double new_sb = (double) scratch_bytes();
            sub_credit = std::max(0.0, old_sb - new_sb);
            free_b[(size_t) lead] += sub_credit;
            free_b[(size_t) peer] += sub_credit;
        }
        auto undo_sub = [&]() {
            if (auto_sub) {
                attn_sub = saved_attn_sub;
                free_b[(size_t) lead] -= sub_credit;
                free_b[(size_t) peer] -= sub_credit;
            }
        };
        const double all_exp_b = sum_eb * (double) g.n_expert;
        const Tensor* ot = pk.get("output.weight");
        auto eval_lead = [&](kv::KvFmt fmt_try, int64_t kv_res_try) -> double {
            const kv::KvFmt was_fmt = kv_fmt;
            const int64_t was_res = o.kv_resident;
            kv_fmt = fmt_try;
            o.kv_resident = kv_res_try;
            double head_b = (ot ? (double) ot->bytes : 0.0) + (double) g.n_vocab * W * 4 + (64u << 20) +
                            (double) ring * g.n_embd * 4 * (double) cache_copies() + draft_plan_bytes();
            double dsum = 0;
            for (int il = 0; il < g.n_layer; ++il) dsum += (double) dense_bytes(il);
            const double pb = kv_res() > 0 ? (double) pick_bytes() : 0.0;
            const double avail = free_b[(size_t) lead] - head_b - dsum - pb;
            kv_fmt = was_fmt;
            o.kv_resident = was_res;
            return avail;
        };
        const double hs_keep = 512e6;
        const double min_hot = std::min(2.0e9, sum_eb * 16.0);
        const bool can_stream = o.kv_streaming < 0 && !kv_auto_set && o.kv_resident == 0 && kv_auto_n > 0 &&
                                dfly_plan_bytes() <= 0;
        kv::KvFmt pick_fmt = kv_fmt;
        int64_t pick_res = o.kv_resident;
        double lead_avail = eval_lead(pick_fmt, pick_res);
        bool picked_stream = false;
        // Prefer F16 KV streaming over falling back to Q8 KV or leaving lead with almost no hot experts.
        if ((lead_avail < hs_keep + (can_stream ? min_hot : 0.0)) && can_stream) {
            for (const int64_t n : {kv_auto_n, (int64_t) 16384, (int64_t) 1}) {
                const kv::KvFmt was_fmt = kv_fmt;
                const int64_t was_res = o.kv_resident;
                kv_fmt = pick_fmt;
                o.kv_resident = n;
                double left = 0;
                const bool ok_r = kv_res() > 0 && kv_ram_holds(kv_host_bytes(), left);
                kv_fmt = was_fmt;
                o.kv_resident = was_res;
                if (!ok_r) continue;
                const double av = eval_lead(pick_fmt, n);
                if (av >= hs_keep) {
                    pick_res = n;
                    lead_avail = av;
                    picked_stream = true;
                    break;
                }
            }
        }
        if (lead_avail < hs_keep && o.kv < 0 && pick_fmt != kv::KvFmt::Q8 && kv_fmt_rows()) {
            const double av = eval_lead(kv::KvFmt::Q8, pick_res);
            if (av >= hs_keep) {
                pick_fmt = kv::KvFmt::Q8;
                lead_avail = av;
            } else if (can_stream) {
                for (const int64_t n : {kv_auto_n, (int64_t) 1}) {
                    const kv::KvFmt was_fmt = kv_fmt;
                    const int64_t was_res = o.kv_resident;
                    kv_fmt = kv::KvFmt::Q8;
                    o.kv_resident = n;
                    double left = 0;
                    const bool ok_r = kv_res() > 0 && kv_ram_holds(kv_host_bytes(), left);
                    kv_fmt = was_fmt;
                    o.kv_resident = was_res;
                    if (!ok_r) continue;
                    const double avs = eval_lead(kv::KvFmt::Q8, n);
                    if (avs >= hs_keep) {
                        pick_fmt = kv::KvFmt::Q8;
                        pick_res = n;
                        lead_avail = avs;
                        picked_stream = true;
                        break;
                    }
                }
            }
        }
        if (lead_avail < hs_keep) { undo_sub(); return false; }
        const double cap = std::max(0.0, std::min(1.0, o.vram_experts));
        int n_lead = std::min(g.n_expert, (int) std::floor((lead_avail - hs_keep) / sum_eb));
        n_lead = std::min(n_lead, (int) std::floor(cap * g.n_expert));
        if (const char* e = std::getenv("HY4_HS_LEAD_RES"); e && *e)
            n_lead = std::max(0, std::min(n_lead, std::atoi(e)));
        if (n_lead >= g.n_expert) { undo_sub(); return false; }   // (all experts fit on lead alone)
        const double cold_exp_b = sum_eb * (double) (g.n_expert - n_lead);
        const double peer_free = free_b[(size_t) peer];
        const bool peer_all = peer_free >= all_exp_b + hs_keep;
        if (!peer_all && peer_free < cold_exp_b + hs_keep) {
            const bool host_req = [] {
                const char* e = std::getenv("HY4_HS_HOST");
                return e && *e && std::atoi(e) != 0;
            }();
            if (!host_req || o.trial) { undo_sub(); return false; }
            // Host-backed helper split: keep the peer's cold experts in one pinned RAM copy and fetch misses into
            // per-layer VRAM slots.  The RAM check mirrors the GPU fetch's headroom rule.
            const double tot = (double) ram_total(), avail = (double) ram_available();
            const double head = std::max(4.0 * 1073741824.0, 0.1 * tot);
            double max_eb = 0.0;
            for (int il = g.n_dense_lead; il < g.n_layer; ++il)
                max_eb = std::max(max_eb, (double) expert_bytes(il));
            const int h_stage_slots = hs_stage_static_env() ? hs_stage_slots_env() : stage_slots();
            const double stage_keep = max_eb * (double) h_stage_slots;
            const double peer_avail = std::max(0.0, peer_free - hs_keep - stage_keep);
            int n_ps = (int) std::floor(peer_avail / std::max(1.0, sum_eb));
            if (n_ps == 0 && peer_free < hs_keep + stage_keep + sum_eb) {
                char hb[320];
                std::snprintf(hb, sizeof hb,
                              "INFO helper split host: off (peer GPU %d lacks room for scratch/stage and its first expert "
                              "slots: %.1f GB free beyond the plan)", G[(size_t) peer].dev, peer_free / 1e9);
                info.push_back(hb);
                undo_sub();
                return false;
            }
            n_ps = std::max(0, std::min(n_ps, g.n_expert - n_lead));
            if (all_exp_b > std::max(0.0, avail - head)) {
                char hb[320];
                std::snprintf(hb, sizeof hb,
                              "INFO helper split host: off (the experts' pinned RAM copy needs %.1f GB, %.1f GB free beyond "
                              "a %.1f GB headroom)", all_exp_b / 1e9, std::max(0.0, avail - head) / 1e9, head / 1e9);
                info.push_back(hb);
                undo_sub();
                return false;
            }
            hs_host = true;
            hs_peer_slots = n_ps;
            hs_stage_slots = h_stage_slots;
            if (hs_stage_static_env()) {
                char sb[320];
                std::snprintf(sb, sizeof sb,
                              "INFO helper split host: prompt stage static reuse on (%d slots, HY4_HS_STAGE_STATIC=1); "
                              "host experts per layer are staged once per prompt chunk for both ping-pong halves",
                              hs_stage_slots);
                info.push_back(sb);
            }
        }
        if (auto_sub && vis_lend_on) vis_lend = (double) arena_bytes();
        if (pick_fmt == kv::KvFmt::Q8 && kv_fmt != kv::KvFmt::Q8) {
            kv_fmt = kv::KvFmt::Q8;
            info.push_back("INFO the latent cache in 8-bit rows (--kv auto, helper split)");
        }
        if (picked_stream) {
            o.kv_resident = pick_res;
            kv_auto_set = true;
            char sb[320];
            std::snprintf(sb, sizeof sb,
                          "INFO KV streaming (auto, helper split): the indexed layers' rows beyond the newest %d "
                          "positions in RAM (%.2f GB) keep all dense layers on GPU %d beside %d hot experts/layer",
                          kv_res(), kv_host_bytes() / 1e9, G[(size_t) lead].dev, n_lead);
            info.push_back(sb);
        }
        hs_on = true;
        hs_lead = lead;
        hs_peer = peer;
        hs_peer_all = peer_all;
        L.assign((size_t) g.n_layer, Layer{});
        HSL.assign((size_t) g.n_layer, Layer{});
        for (int il = 0; il < g.n_layer; ++il) {
            L[(size_t) il].gpu = lead;
            L[(size_t) il].n_res = il < g.n_dense_lead ? 0 : n_lead;
            L[(size_t) il].hs_peer = il >= g.n_dense_lead;
            if (il >= g.n_dense_lead) {
                HSL[(size_t) il].il = il;
                HSL[(size_t) il].gpu = peer;
                HSL[(size_t) il].n_res = hs_host ? std::min(g.n_expert - n_lead, hs_peer_slots)
                                                 : (peer_all ? g.n_expert : (g.n_expert - n_lead));
            }
        }
        const int n_moe = g.n_layer - g.n_dense_lead;
        char hb[360];
        std::snprintf(hb, sizeof hb,
                      "INFO helper split: lead GPU %d (%.0f GB/s: all %d dense layers + %d hot experts/layer = %d slots, "
                      "%.1f%%, attn_sub=%d) || peer GPU %d (%.0f GB/s: %s cold experts in VRAM, %.1f GB)",
                      G[(size_t) lead].dev, G[(size_t) lead].bw, g.n_layer, n_lead, n_lead * n_moe,
                      100.0 * n_lead / g.n_expert, ta(), G[(size_t) peer].dev, G[(size_t) peer].bw,
                      peer_all ? "all 20992 blobs resident, masked to" : "exact",
                      (peer_all ? all_exp_b : cold_exp_b) / 1e9);
        info.push_back(hb);
        if (hs_host) {
            char hb2[360];
            std::snprintf(hb2, sizeof hb2,
                          "INFO helper split host: peer GPU %d keeps %d cold-expert VRAM slots/layer; %d experts/layer in "
                          "one pinned RAM copy, fetched on demand", G[(size_t) peer].dev, hs_peer_slots,
                          g.n_expert - n_lead - hs_peer_slots);
            info.push_back(hb2);
        }
        return true;
    }

    // Tensor parallel's plan: the last `tp` GPUs the members (of one kind: their copies of the residual must stay the
    // same bit for bit), the first other GPU the head's (the output head, the MTP block) - member 0's when there is none;
    // each member's VRAM checked against its share of every layer
    // (lane: where the members do not hold every routed expert, each holds as many of every layer's as its VRAM takes,
    //  unsplit, and the others are the CPU lane's (tp_cap); else that is the error)
    bool tensor_split(int ndev_all, const std::vector<int>& devs, std::vector<double>& free_b, std::string& err, int n_tp,
                      bool own = false, bool lane = false) {
        (void) ndev_all;
        tp_cap.clear();
        const int N = std::min<int>(n_tp, (int) devs.size());
        if (N < 2) {
            err = "--tp " + std::to_string(n_tp) + ": tensor parallel takes 2 GPUs or more (" +
                  std::to_string(devs.size()) + " given)";
            return false;
        }
        tp = N;
        // the members: N GPUs of the kind there are most of, the main GPU last among them (so it stays out - the head's
        // and the helpers' - where the others are enough; when it is a member, it is member 0)
        std::map<std::string, std::vector<int>> kinds;
        for (size_t i = 0; i < devs.size(); ++i) {
            cudaDeviceProp pi{};
            CK(cudaGetDeviceProperties(&pi, devs[i]));
            kinds[std::string(pi.name) + "/" + std::to_string(pi.major) + std::to_string(pi.minor)].push_back((int) i);
        }
        std::vector<int> cand;
        for (const auto& [k, v] : kinds)
            if (v.size() > cand.size()) cand = v;
        if ((int) cand.size() < N && !std::getenv("HY4_TP_MIXED")) {
            err = "--tp " + std::to_string(N) + ": " + std::to_string(cand.size()) + " GPUs of one kind (the members' "
                  "copies of the model's state must stay the same bit for bit: GPUs of one kind)";
            return false;
        }
        if ((int) cand.size() < N) {   // (HY4_TP_MIXED: any GPUs)
            cand.clear();
            for (size_t i = 0; i < devs.size(); ++i) cand.push_back((int) i);
        }
        std::stable_partition(cand.begin(), cand.end(), [&](int i) { return i != main_gi; });
        mem.assign(cand.begin(), cand.begin() + N);
        head_gpu = main_gi;
        if (std::find(mem.begin(), mem.end(), main_gi) != mem.end()) {
            std::stable_partition(mem.begin(), mem.end(), [&](int i) { return i == main_gi; });
        }
        cudaDeviceProp p0{};
        CK(cudaGetDeviceProperties(&p0, devs[(size_t) mem[0]]));
        for (int i : mem) {
            cudaDeviceProp pi{};
            CK(cudaGetDeviceProperties(&pi, devs[(size_t) i]));
            if ((pi.major != p0.major || pi.minor != p0.minor || std::strcmp(pi.name, p0.name) != 0) &&
                !std::getenv("HY4_TP_MIXED")) {
                err = std::string("--tp: the members are of different kinds (") + p0.name + ", " + pi.name +
                      ") - their copies of the model's state could drift apart; --gpus with GPUs of one kind as the "
                      "last " + std::to_string(N) + " (HY4_TP_MIXED=1 runs them anyway)";
                return false;
            }
        }
        // the members' scratch for their shares (the most heads a layer gives one, the widest FFN share - whole blocks of
        // 256 at most); member 0 the whole model's when it also runs the head and the MTP block
        int sH = 1, sFF = 1;
        for (int h : g.heads) sH = std::max(sH, (h + N - 1) / N);
        for (int ff : {g.n_ff, g.n_ff_exp * g.n_shared}) sFF = std::max(sFF, ((ff + N - 1) / N + 255) / 256 * 256);
        const double full_s = (double) scratch_bytes(), tp_s = (double) scratch_bytes((size_t) sH, (size_t) sFF);
        for (int i : mem)
            if (!(i == head_gpu && i == mem[0])) {
                G[(size_t) i].sH = sH;
                G[(size_t) i].sFF = sFF;
                free_b[(size_t) i] += full_s - tp_s;
            }
        // the helpers: every other GPU, its units its memory's speed against the slowest member's (HY4_TP_HELPER=0: none,
        // =k: k units each), fewer where its VRAM (beyond the head's on the main GPU) holds fewer
        const Tensor* ot0 = pk.get("output.weight");
        double head_b0 = (ot0 ? (double) ot0->bytes : 0) + (double) g.n_vocab * W * 4 + (64u << 20) +
                         (double) ring * g.n_embd * 4 * (double) cache_copies();
        head_b0 += draft_plan_bytes(head_gpu != mem[0]);
        if (own) head_b0 += (double) scratch_bytes();   // (the MTP pass's own scratch: a whole chunk's buffers)
        double exp_all = 0;   // (every routed expert's bytes)
        for (const auto& [n, t] : pk.t)
            if (n.find("_exps.") != std::string::npos && n.compare(0, 4, "blk.") == 0 &&
                std::atoi(n.c_str() + 4) < g.n_layer)
                exp_all += (double) t.bytes;
        hel.clear();
        const char* he = std::getenv("HY4_TP_HELPER");
        double bw_mem = 1e30;
        for (int i : mem) bw_mem = std::min(bw_mem, G[(size_t) i].bw);
        for (size_t i = 0; i < devs.size() && !(he && std::atoi(he) == 0); ++i) {
            if (std::find(mem.begin(), mem.end(), (int) i) != mem.end()) continue;
            Helper h;
            h.gi = (int) i;
            h.w = he ? std::atoi(he) : std::max(1, (int) std::lround(G[i].bw / std::max(1.0, bw_mem)));
            hel.push_back(h);
        }
        for (;;) {   // (the units, and each helper's VRAM for its share)
            U = N;
            for (const Helper& h : hel) U += h.w;
            bool shrunk = false;
            for (Helper& h : hel) {
                const double have = free_b[(size_t) h.gi] - (h.gi == head_gpu ? head_b0 : 0.0);
                if (h.w > 0 && exp_all * h.w / U * 1.03 > have) {
                    --h.w;
                    shrunk = true;
                }
            }
            hel.erase(std::remove_if(hel.begin(), hel.end(), [](const Helper& h) { return h.w <= 0; }), hel.end());
            if (!shrunk) break;
        }
        int u0 = N;
        for (Helper& h : hel) {
            h.unit0 = u0;
            u0 += h.w;
        }
        tp_ex_bv = 0;
        tp_ex_bm = 0;
        tp_ex_mb0.clear();
        tp_ex_bm_m.clear();
        tp_ex_b0.clear();
        tp_ex_bh.clear();
        // a member's bytes of layer il: its share of the split matrices and of the experts, the rest whole
        auto member_bytes = [&](int il, bool experts) {
            static const char* asplit[] = {"attn_q_b.weight", "attn_k_b.weight", "attn_v_b.weight",
                                           "attn_output.weight", "attn_gate.weight", "attn_sinks.weight"};
            static const char* fsplit[] = {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                                           "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
            const std::string pre = "blk." + std::to_string(il) + ".";
            const double ashare = (double) ((g.heads[(size_t) il] + N - 1) / N) / std::max(1, g.heads[(size_t) il]);
            double b = 0;
            for (const auto& [n, t] : pk.t) {
                if (n.compare(0, pre.size(), pre) != 0) continue;
                const std::string rest = n.substr(pre.size());
                const bool ex = rest.find("_exps.") != std::string::npos;
                bool asp = false, fsp = false;
                for (const char* x : asplit) asp |= rest == x;
                for (const char* x : fsplit) fsp |= rest == x;
                const bool half = rest == "ffn_gate_inp.weight" && narrowable(n);   // (kept as BF16: mat_narrow)
                b += ex ? (experts ? (double) t.bytes * expert_share(il, 1) * 1.02 + 4096 : 0.0)
                        : asp ? (double) t.bytes * ashare * 1.02 + 4096
                        : fsp ? (double) t.bytes / N * 1.02 + 4096
                              : (double) t.bytes * (half ? 0.5 : 1.0) + 256;
            }
            if (g.swa[(size_t) il]) b += (double) ring * kv_rb() * (double) cache_copies();
            else
                b += (double) cache_copies() * ((double) ix_rows_bytes() + (double) (o.max_ctx / g.ix_kpool + 1) * g.ix_dim * pool_b() +
                     (double) ring * 2 * g.ix_dim * pool_b());
            return b;
        };
        // General exact heterogeneous block slicer: for fine-grained expert quant types (block_values in 32..64, e.g.
        // Q4_0/Q8_0/IQ4_NL), find an exact integer partition sum(bm[m]) + sum(bh[h]) == n_ff_exp / bv minimizing the
        // compute+bandwidth-normalized FFN bottleneck across members and helpers (zero padding, zero load imbalance,
        // automatically shifting MoE blocks off slower/lower-clocked members onto faster helpers/members).
        {
            const char* ee0 = std::getenv("HY4_TP_EXPERTS");
            const bool allow_ex = !(ee0 && !std::strcmp(ee0, "unsplit")) && g.n_dense_lead < g.n_layer;
            const bool hetero_m = !(std::getenv("HY4_TP_EX_HETERO") && std::atoi(std::getenv("HY4_TP_EX_HETERO")) == 0);
            int bv0 = 0;
            bool uniform_bv = allow_ex;
            for (int il = g.n_dense_lead; uniform_bv && il < g.n_layer; ++il) {
                const Tensor* td = pk.get("blk." + std::to_string(il) + ".ffn_down_exps.weight");
                const int bv = td ? iq::block_values(type_id(td->type)) : 0;
                if (bv < 32 || bv > 64 || g.n_ff_exp % bv != 0) uniform_bv = false;
                else if (bv0 == 0) bv0 = bv;
                else if (bv != bv0) uniform_bv = false;
            }
            if (uniform_bv && bv0 > 0) {
                const int B = g.n_ff_exp / bv0, H = (int) hel.size();
                if (B >= N && (H > 0 || B % N == 0)) {
                    double fixed_m = 0;
                    for (int il = 0; il < g.n_layer; ++il) fixed_m += member_bytes(il, false);
                    std::vector<int> cap_m((size_t) N, 0), cap_h((size_t) H, 0);
                    double max_bw_m = 1.0, max_comp_m = 1e-9;
                    for (int m = 0; m < N; ++m) {
                        const int gi = mem[(size_t) m];
                        max_bw_m = std::max(max_bw_m, G[(size_t) gi].bw);
                        max_comp_m = std::max(max_comp_m, std::max(1e-9, G[(size_t) gi].comp));
                        const double hm = free_b[(size_t) gi] - (gi == head_gpu ? head_b0 : 0.0) - fixed_m;
                        cap_m[(size_t) m] = exp_all > 0 ? std::max(0, (int) std::floor(hm / (exp_all / B * 1.03))) : 0;
                    }
                    for (int h = 0; h < H; ++h) {
                        const int gi = hel[(size_t) h].gi;
                        const double hh = free_b[(size_t) gi] - (gi == head_gpu ? head_b0 : 0.0);
                        // Keep comfortable headroom (~1.0 GB beyond --reserve-gb) on head_gpu for drafter/vision/runtime
                        const double safe_hh = gi == head_gpu ? std::max(0.0, hh - 1.0e9) : hh;
                        cap_h[(size_t) h] = exp_all > 0 ? std::max(0, (int) std::floor(safe_hh / (exp_all / B * 1.03))) : 0;
                    }
                    // Estimate member FFN fixed-work in MoE-block equivalents purely from GGUF tensor sizes:
                    // ffn_fixed = (rdown + rup + router + shexp) vs 1 active MoE block (4*n_used/n_expert active fraction)
                    double d_ffn_eq = 0.0;
                    if (hetero_m && g.n_expert > 0 && exp_all > 0) {
                        const double active_frac = std::min(1.0, 4.0 * (double) std::max(1, g.n_used) / (double) g.n_expert);
                        const double one_blk_active = (exp_all / (double) B) * active_frac;
                        // FFN dense/router/shared portion is roughly 35% of member fixed dense bytes across MoE layers
                        if (one_blk_active > 0)
                            d_ffn_eq = std::max(1.0, std::min(8.0, 0.55 * fixed_m / one_blk_active));
                    }
                    // Greedy minimax over all N members + H helpers starting from 1 block/member
                    std::vector<int> bm_v((size_t) N, 1), bh_v((size_t) H, 0);
                    bool feas = true;
                    for (int m = 0; m < N; ++m) if (cap_m[(size_t) m] < 1) feas = false;
                    int left = B - N;
                    // Majority NUMA node of TP members (to model cross-NUMA publish latency of helpers)
                    std::map<int, int> m_nodes;
                    for (int m = 0; m < N; ++m) ++m_nodes[gpu_numa_node(G[(size_t) mem[(size_t) m]].dev)];
                    int tp_nd = -1, tp_nd_best = 0;
                    for (const auto& [nd, c] : m_nodes)
                        if (c > tp_nd_best) { tp_nd_best = c; tp_nd = nd; }
                    auto m_cost = [&](int m, int cnt) {
                        const int gi = mem[(size_t) m];
                        const double rbw = std::max(0.1, G[(size_t) gi].bw / max_bw_m);
                        const double rcp = hetero_m ? std::max(0.1, G[(size_t) gi].comp / max_comp_m) : 1.0;
                        return d_ffn_eq / rcp + (double) cnt / rbw;
                    };
                    auto h_cost = [&](int h, int cnt) {
                        const int gi = hel[(size_t) h].gi;
                        static const double h_scale =
                            std::getenv("HY4_TP_H_SCALE") ? std::atof(std::getenv("HY4_TP_H_SCALE")) : 0.85;
                        const double rbw = std::max(0.1, (G[(size_t) gi].bw / max_bw_m) * h_scale);
                        // Helper starts only after routing sender finishes router+rdown (~d_ffn_eq), plus
                        // PCIe route handoff & publish latency (+0.70 local NUMA, +1.05 cross-NUMA).
                        const int h_nd = gpu_numa_node(G[(size_t) gi].dev);
                        const double h_ovh = (tp_nd >= 0 && h_nd >= 0 && h_nd != tp_nd) ? 1.05 : 0.70;
                        return d_ffn_eq + (double) cnt / rbw + h_ovh;
                    };
                    // Cap helper blocks so a helper never becomes slower than the members' MoE phase
                    while (feas && left > 0) {
                        int best_type = -1, best_idx = -1;
                        double best_c = 1e30;
                        for (int m = 0; m < N; ++m) {
                            if (bm_v[(size_t) m] >= cap_m[(size_t) m]) continue;
                            const double c = m_cost(m, bm_v[(size_t) m] + 1);
                            if (c < best_c - 1e-6) { best_c = c; best_type = 0; best_idx = m; }
                        }
                        for (int h = 0; h < H; ++h) {
                            if (bh_v[(size_t) h] >= cap_h[(size_t) h]) continue;
                            const double c = h_cost(h, bh_v[(size_t) h] + 1);
                            if (c < best_c - 1e-6) { best_c = c; best_type = 1; best_idx = h; }
                        }
                        if (best_type < 0) { feas = false; break; }
                        if (best_type == 0) ++bm_v[(size_t) best_idx];
                        else ++bh_v[(size_t) best_idx];
                        --left;
                    }
                    if (feas && left == 0) {
                        std::vector<Helper> kept;
                        std::vector<int> kbh;
                        for (int h = 0; h < H; ++h)
                            if (bh_v[(size_t) h] > 0) {
                                kept.push_back(hel[(size_t) h]);
                                kbh.push_back(bh_v[(size_t) h]);
                            }
                        hel = std::move(kept);
                        int u1 = N;
                        for (Helper& h : hel) {
                            h.unit0 = u1;
                            u1 += h.w;
                        }
                        U = u1;
                        tp_ex_bv = bv0;
                        tp_ex_bm_m = std::move(bm_v);
                        tp_ex_mb0.resize((size_t) N);
                        int cur = 0, bmax = 0;
                        for (int m = 0; m < N; ++m) {
                            tp_ex_mb0[(size_t) m] = cur;
                            cur += tp_ex_bm_m[(size_t) m];
                            bmax = std::max(bmax, tp_ex_bm_m[(size_t) m]);
                        }
                        tp_ex_bm = bmax;
                        tp_ex_bh = std::move(kbh);
                        tp_ex_b0.resize(hel.size());
                        for (size_t h = 0; h < hel.size(); ++h) {
                            tp_ex_b0[h] = cur;
                            cur += tp_ex_bh[h];
                        }
                    }
                }
            }
        }
        pick_unsplit_experts();
        double need = 0;
        for (int il = 0; il < g.n_layer; ++il) need += member_bytes(il, true);
        const Tensor* ot = pk.get("output.weight");
        double head_b = (ot ? (double) ot->bytes : 0) + (double) g.n_vocab * W * 4 + (64u << 20) +
                        (double) ring * g.n_embd * 4 * (double) cache_copies();
        head_b += draft_plan_bytes(head_gpu != mem[0]);
        if (own) head_b += (double) scratch_bytes();
        head_tp = false;
        {   // (the head's rows over the members too, where their VRAM holds a share: HY4_TP_HEAD=0: the head's GPU alone)
            const char* e = std::getenv("HY4_TP_HEAD");
            double have = 1e30;
            for (int i : mem) have = std::min(have, free_b[(size_t) i] - (i == head_gpu ? head_b : 0.0));
            if (ot && ot->type == "BF16" && head_gpu != mem[0] && !(e && std::atoi(e) == 0) &&
                !std::getenv("HY4_DUMP") && !std::getenv("HY4_INJECT")) {
                // (the head's GPU starts ~30 us after member 0 publishes hcur, so scale its share to ~0.78x its
                //  measured bandwidth ratio vs a member so head_gpu finishes just before the members without a tail
                //  stall; HY4_TP_HEAD_UNITS overrides its share in member-units)
                const char* hu = std::getenv("HY4_TP_HEAD_UNITS");
                const double mbw = G[(size_t) mem[0]].bw, hbw = G[(size_t) head_gpu].bw;
                const double auto_hw =
                    (mbw > 0.0 && hbw > mbw * 1.25) ? std::min(2.0, std::max(1.0, (hbw / mbw) * 0.78)) : 1.0;
                const double hw = hu ? std::max(1.0, std::atof(hu)) : auto_hw;
                const int ru = (int) ((double) g.n_vocab / ((double) N + hw)) / 8 * 8;
                const double slice = (double) ru * g.n_embd * 2 + (double) W * ru * 4 +
                                     (double) g.hc * g.hc * g.n_embd * 4 + (double) (1u << 20) +
                                     (mtp_counted() ? (double) ru * iq::row_bytes(iq::kQ4_K, g.n_embd) : 0.0);
                if (ru >= 128 && need + slice <= have) {
                    head_tp = true;
                    head_rows = ru;
                    need += slice;
                }
            }
        }
        bool fits = true;
        for (int i : mem) fits = fits && need <= free_b[(size_t) i] - (i == head_gpu ? head_b : 0.0);
        const char* ee = std::getenv("HY4_TP_EXPERTS");
        if (!fits && lane && hel.empty() && !(ee && !std::strcmp(ee, "slices"))) {
            // every member's own parts, one expert of every layer, the prompts' staging slots
            double fixed = 0, one = 0, stage = 0;
            for (int il = 0; il < g.n_layer; ++il) {
                fixed += member_bytes(il, false);
                if (il < g.n_dense_lead) continue;
                one += (double) expert_bytes(il) * 1.02;
                stage = std::max(stage, (double) expert_bytes(il) * tp_stage_cap());
                tp_unsplit[(size_t) il] = 1;
            }
            std::vector<int> cap((size_t) N, 0);
            long long total = 0;
            for (int j = 0; j < N; ++j) {
                const int i = mem[(size_t) j];
                const double room = free_b[(size_t) i] - (i == head_gpu ? head_b : 0.0) - fixed - stage;
                if (room < 0) {
                    char buf[320];
                    std::snprintf(buf, sizeof buf, "--tp %d: a member's own parts and caches need %.2f GB of VRAM, GPU %d "
                                  "has %.2f GB free beyond the reserve (a smaller --max-context, or the layer split: "
                                  "--tp 0)", N, (fixed + stage) / 1e9, devs[(size_t) i], (room + fixed + stage) / 1e9);
                    err = buf;
                    return false;
                }
                cap[(size_t) j] = std::min(g.n_expert, (int) std::floor(room / std::max(1.0, one)));
                total += cap[(size_t) j];
            }
            // (--tp auto: where the members hold less than half of the experts the layer split is taken as before)
            if (total * 2 < g.n_expert && o.tp < 0) {
                char buf[320];
                std::snprintf(buf, sizeof buf, "--tp %d: the members would hold %.0f%% of the routed experts beside their "
                              "own parts and caches", N, 100.0 * (double) total / g.n_expert);
                err = buf;
                return false;
            }
            tp_cap = cap;
            fits = true;
            need = fixed + one * *std::max_element(cap.begin(), cap.end());
        }
        for (int i : mem) {
            const double have = free_b[(size_t) i] - (i == head_gpu ? head_b : 0.0);
            if (!fits && need > have) {
                char buf[320];
                std::snprintf(buf, sizeof buf, "--tp %d: a member needs %.2f GB of VRAM, GPU %d has %.2f GB free beyond "
                              "the reserve (a smaller --max-context, or the layer split: --tp 0)", N, need / 1e9,
                              devs[(size_t) i], have / 1e9);
                err = buf;
                return false;
            }
        }
        if (tp_cap.empty()) {
            double have = 1e30;
            for (int i : mem) have = std::min(have, free_b[(size_t) i] - (i == head_gpu ? head_b : 0.0));
            char buf[200];
            std::snprintf(buf, sizeof buf, "INFO tensor parallel: a member's plan %.2f GB of the %.2f GB free beyond the "
                          "reserve (the fullest member)", need / 1e9, have / 1e9);
            info.push_back(buf);
        }
        if (head_gpu != mem[0] && head_b > free_b[(size_t) head_gpu]) {
            err = "--tp: the head's GPU " + std::to_string(devs[(size_t) head_gpu]) + " has too little VRAM free";
            return false;
        }
        mtp_own = own;
        L.assign((size_t) g.n_layer, Layer());
        for (int il = 0; il < g.n_layer; ++il) {
            L[(size_t) il].il = il;
            L[(size_t) il].dense = il < g.n_dense_lead;
            L[(size_t) il].gpu = mem[0];
        }
        TL.assign((size_t) N, std::vector<Layer>((size_t) g.n_layer));
        for (int j = 0; j < N; ++j)
            for (int il = 0; il < g.n_layer; ++il) {
                TL[(size_t) j][(size_t) il].il = il;
                TL[(size_t) j][(size_t) il].gpu = mem[(size_t) j];
            }
        return true;
    }

    // the members' layers (a thread a member), their scratch, the head GPU's scratch, the pinned buffers and threads
    bool load_tp(std::string& err) {
        deal_unsplit_experts();
        std::fill(std::begin(stg_il), std::end(stg_il), -1);
        std::vector<std::string> errs((size_t) tp);
        std::vector<std::thread> th;
        head_m.assign(head_tp ? (size_t) tp : 0, HeadPart());
        for (int j = 0; j < tp; ++j)
            th.emplace_back([&, j] {
                for (Layer& l : TL[(size_t) j])
                    if (!load_layer(l, errs[(size_t) j], j, tp, U)) return;
                if (!scratch(G[(size_t) mem[(size_t) j]], errs[(size_t) j])) return;
                if (head_tp) {   // (its rows of the output head, and the head's small vectors)
                    Gpu& gp = G[(size_t) mem[(size_t) j]];
                    HeadPart& hp = head_m[(size_t) j];
                    std::string& e = errs[(size_t) j];
                    const int r0 = j * head_rows, r1 = r0 + head_rows;
                    if (!mat_part(gp, "output.weight", hp.w, e, g.n_embd, g.n_vocab, 1, r0, r1, 0, g.n_embd, 0, 1) ||
                        !f32(gp, "output_norm.weight", hp.norm, e, g.n_embd) ||
                        !hc_fn(gp, "output_hc_fn.weight", hp.fn, e, g.hc) ||
                        !f32(gp, "output_hc_base.weight", hp.base, e, g.hc) ||
                        !f32(gp, "output_hc_scale.weight", hp.scale, e, 1) ||
                        !gp.alloc(gp.logits, (size_t) W * head_rows, e))
                        return;
                }
            });
        std::vector<std::string> herr(hel.size());
        for (size_t h = 0; h < hel.size(); ++h)
            th.emplace_back([&, h] {
                Helper& hp = hel[h];
                hp.L.assign(1, std::vector<Layer>((size_t) g.n_layer));
                for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
                    Layer& l = hp.L[0][(size_t) il];
                    l.il = il;
                    l.gpu = hp.gi;
                    if (!helper_layer(l, hp.unit0, hp.w, herr[h])) return;
                }
            });
        for (auto& t : th) t.join();
        for (auto& e : herr)
            if (!e.empty()) {
                err = e;
                return false;
            }
        for (auto& e : errs)
            if (!e.empty()) {
                err = e;
                return false;
            }
        if (!head_member() && !scratch(G[(size_t) head_gpu], err)) return false;
        for (const Helper& h : hel)
            if (h.gi != head_gpu && !scratch(G[(size_t) h.gi], err)) return false;
        const size_t E = (size_t) g.n_embd, T = (size_t) Tc;
        const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
        const int H = (int) hel.size();
        // the sums' node - where most members' PCIe slots are - and the partials and the sum in its memory (the
        // host's sums read every part: local reads, the members' copies cross the link instead)
        std::map<int, int> nodes;
        for (int i : mem) ++nodes[gpu_numa_node(G[(size_t) i].dev)];
        int node = -1, best = 0;
        for (const auto& [nd, c] : nodes)
            if (c > best) {
                best = c;
                node = nd;
            }
        const bool bound = bind_memory_to(node);
        CK(cudaHostAlloc(&tp_part, sizeof(float) * (size_t) (tp + H) * tp_stride(), fl));
        CK(cudaHostAlloc(&tp_sum, sizeof(float) * tp_stride(), fl));
        if (f16_sums) {
            CK(cudaHostAlloc(&tp_part16, sizeof(uint16_t) * (size_t) (tp + H) * T * E, fl));
            CK(cudaHostAlloc(&tp_sum16, sizeof(uint16_t) * T * E, fl));
            CK(cudaHostAlloc(&tp_pscale, sizeof(float) * (size_t) (tp + H) * T, fl));
            CK(cudaHostAlloc(&tp_sscale, sizeof(float) * T, fl));
        }
        if (bound) unbind_memory();
        // Bind helper route handoff and head final-state buffers to Helper 0 / head_gpu's NUMA node to avoid UPI hops
        const int hnode = !hel.empty() ? gpu_numa_node(G[(size_t) hel[0].gi].dev)
                                       : (!head_member() ? gpu_numa_node(G[(size_t) head_gpu].dev) : node);
        const bool hbound = hnode >= 0 && bind_memory_to(hnode);
        CK(cudaHostAlloc(&tp_route, sizeof(float) * T * (size_t) (g.n_lat + 32), fl));
        CK(cudaHostAlloc(&tp_froute, sizeof(unsigned) * kLine, fl));
        std::memset(tp_froute, 0, sizeof(unsigned) * kLine);
        CK(cudaHostAlloc(&tp_route2, sizeof(float) * T * (size_t) (g.n_lat + 32), fl));
        CK(cudaHostAlloc(&tp_froute2, sizeof(unsigned) * kLine, fl));
        std::memset(tp_froute2, 0, sizeof(unsigned) * kLine);
        CK(cudaHostAlloc(&tp_xo, sizeof(float) * T * (size_t) g.hc * E, fl));
        CK(cudaHostAlloc(&tp_fx, sizeof(unsigned) * kLine, fl));
        if (hbound) unbind_memory();
        // Pick the fastest member on Helper 0's NUMA node as routing sender (eliminates UPI & straggler route handoff)
        tp_hand_m = -1;
        if (!hel.empty() && !(std::getenv("HY4_TP_HAND_ROT") && std::atoi(std::getenv("HY4_TP_HAND_ROT")) != 0)) {
            double best_s = -1.0;
            for (int m = 0; m < tp; ++m) {
                const Gpu& mg = G[(size_t) mem[(size_t) m]];
                const double sc = (gpu_numa_node(mg.dev) == hnode ? 1000.0 : 0.0) + (mg.comp > 0.0 ? mg.comp : mg.bw);
                if (sc > best_s) {
                    best_s = sc;
                    tp_hand_m = m;
                }
            }
        }
        CK(cudaHostAlloc(&tp_fout, sizeof(unsigned) * (size_t) (tp + H) * kLine, fl));
        CK(cudaHostAlloc(&tp_fin, sizeof(unsigned) * kLine, fl));
        CK(cudaHostAlloc(&tp_bout, sizeof(unsigned) * (size_t) (tp + H) * kBlk * kLine, fl));
        CK(cudaHostAlloc(&tp_bin, sizeof(unsigned) * kBlk * kLine, fl));
        std::memset(tp_bout, 0, sizeof(unsigned) * (size_t) (tp + H) * kBlk * kLine);
        std::memset(tp_bin, 0, sizeof(unsigned) * kBlk * kLine);
        CK(cudaHostAlloc(&tp_fhead, sizeof(unsigned) * kLine * (size_t) tp, fl));
        if (head_tp && !std::getenv("HY4_ROW_TOP_HOST")) {   // (HY4_ROW_TOP_HOST: every row's top found by the caller)
            CK(cudaHostAlloc(&h_top, sizeof(float) * 2 * W * (size_t) (tp + 1), fl));
            std::memset(h_top, 0, sizeof(float) * 2 * W * (size_t) (tp + 1));
            CK(cudaHostAlloc(&h_samp, sizeof(float) * 8 * W * (size_t) (tp + 1), fl));
            std::memset(h_samp, 0, sizeof(float) * 8 * W * (size_t) (tp + 1));
            CK(cudaHostAlloc(&h_topk, sizeof(float) * 130 * W * (size_t) (tp + 1), fl));
            std::memset(h_topk, 0, sizeof(float) * 130 * W * (size_t) (tp + 1));
        }
        std::memset(tp_fhead, 0, sizeof(unsigned) * kLine * (size_t) tp);
        std::memset(tp_fout, 0, sizeof(unsigned) * (size_t) (tp + H) * kLine);
        std::memset(tp_fin, 0, sizeof(unsigned) * kLine);
        std::memset(tp_fx, 0, sizeof(unsigned) * kLine);
        CK(cudaHostAlloc(&tp_vbase, sizeof(unsigned) * kLine, fl));
        std::memset(tp_vbase, 0, sizeof(unsigned) * kLine);
        CK(cudaHostAlloc(&tp_eg_flag, sizeof(unsigned) * (size_t) std::max(1, pk.eg.modules) * kLine, fl));
        std::memset(tp_eg_flag, 0, sizeof(unsigned) * (size_t) std::max(1, pk.eg.modules) * kLine);
        if (g.ix_top_k > 0 && g.ix_kpool > 0) {   // (ix_split's picks: a pool's 16-bit number each, rows of 16 bytes)
            ixw_ld = (g.ix_top_k / g.ix_kpool + 7) / 8 * 8;
            CK(cudaHostAlloc(&tp_ixw, sizeof(uint16_t) * T * (size_t) ixw_ld, fl));
            CK(cudaHostAlloc(&tp_ixf, sizeof(unsigned) * (size_t) tp * kLine, fl));
            std::memset(tp_ixf, 0, sizeof(unsigned) * (size_t) tp * kLine);
        }
        tp_cnt.assign((size_t) tp, nullptr);
        for (int j = 0; j < tp; ++j) {
            Gpu& gp = G[(size_t) mem[(size_t) j]];
            CK(cudaSetDevice(gp.dev));
            if (!gp.alloc(tp_cnt[(size_t) j], 16, err) || !gp.alloc(gp.vbase, 16, err)) return false;
            CK(cudaMemset(tp_cnt[(size_t) j], 0, 64));
            CK(cudaMemset(gp.vbase, 0, 64));
            if (H > 0) {   // (every member: the hand-off goes round them)
                if (!gp.alloc(gp.route, T * (size_t) (g.n_lat + 32), err) || !gp.alloc(gp.cnt2, 16, err) ||
                    !gp.alloc(gp.route2, T * (size_t) (g.n_lat + 32), err))
                    return false;
                CK(cudaMemset(gp.cnt2, 0, 64));
            }
            if (f16_sums && (!gp.alloc(gp.h16, T * E, err) || !gp.alloc(gp.p16, T * E, err) ||
                             !gp.alloc(gp.sc16, T, err) || !gp.alloc(gp.psc16, T, err)))
                return false;
            // (the side stream: the routing's copy out, and a prompt chunk's partials by blocks; the third: a staggered
            //  half's sums read back)
            CK(cudaStreamCreateWithFlags(&gp.s2, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&gp.ev2, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&gp.ev_join2, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&gp.ev_join5, cudaEventDisableTiming));
            CK(cudaStreamCreateWithFlags(&gp.s3, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&gp.evh0, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&gp.evh1, cudaEventDisableTiming));
        }
        for (Helper& h : hel) {
            Gpu& gp = G[(size_t) h.gi];
            CK(cudaSetDevice(gp.dev));
            if (!gp.alloc(h.cnt, 16, err) || !gp.alloc(gp.route, T * (size_t) (g.n_lat + 32), err) ||
                !gp.alloc(gp.route2, T * (size_t) (g.n_lat + 32), err))
                return false;
            if (!gp.vbase) {
                if (!gp.alloc(gp.vbase, 16, err)) return false;
                CK(cudaMemset(gp.vbase, 0, 64));
            }
            CK(cudaMemset(h.cnt, 0, 64));
            if (!gp.s2) {
                CK(cudaStreamCreateWithFlags(&gp.s2, cudaStreamNonBlocking));
                CK(cudaEventCreateWithFlags(&gp.ev2, cudaEventDisableTiming));
            }
            if (f16_sums && !gp.h16 && (!gp.alloc(gp.h16, T * E, err) || !gp.alloc(gp.p16, T * E, err) ||
                                        !gp.alloc(gp.sc16, T, err) || !gp.alloc(gp.psc16, T, err)))
                return false;
        }
        // the sums' threads on that node (a prompt chunk's sums read hundreds of MB: as many as its memory takes)
        std::vector<int> cpus = node_cpus(node);
        const int hw = (int) std::max(1u, std::thread::hardware_concurrency());
        const int helpers = std::max(0, std::min(kSumThreads - 1, (cpus.empty() ? hw : (int) cpus.size()) / 2 - 1));
        {
            const int pn = Lane::node_of_page(tp_part);
            char nb[200];
            std::snprintf(nb, sizeof nb, "INFO tensor parallel: the partials' pinned memory on NUMA node %d (%s)", pn,
                          bound ? "bound" : "not bound");
            info.push_back(nb);
        }
        summer = std::make_unique<Summer>(helpers, cpus);
        {
            // Sum fastest members first (deterministic fixed order) so host threads sum early-arriving GPUs
            // while slower GPUs finish, eliminating critical-path stalls when member 0 arrives late.
            std::vector<int> ord((size_t) tp);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                const double ca = G[(size_t) mem[(size_t) a]].comp;
                const double cb = G[(size_t) mem[(size_t) b]].comp;
                return ca > cb + 1e-9;
            });
            summer->set_order(ord);
        }
        // (tensor parallel with the CPU lane: a token window's sums on the caller's thread alone.  Its helpers spin on
        //  the members' flags through the lane member's FFN - tens of ms - on the cores the lane's workers need; on an
        //  18-core i9 with 3 RX 7900 XTX the windows took 120 ms with them, 72 alone.  A prompt chunk's sums keep the
        //  helpers.  Measured on AMD only: NVIDIA's path as before.)
#if defined(MAYA_USE_HIP)
        if (!tp_cap.empty() && std::accumulate(tp_cap.begin(), tp_cap.end(), 0LL) < (long long) g.n_expert) {
            summer->windows_solo(true);
            info.push_back("INFO tensor parallel with the CPU lane: a token window's sums on one host thread");
        }
#endif
        // (a decode round's next window starts some 10 ms after a member's thread has queued this one: watched for)
        crew = std::make_unique<Crew>(tp + H, 0.025);
        pin_cpus = cpus;
        std::string ms;
        for (int i : mem) ms += (ms.empty() ? "" : ",") + std::to_string(G[(size_t) i].dev);
        char buf[320];
        std::snprintf(buf, sizeof buf, "INFO tensor parallel: every layer over GPUs %s (each its share of the heads and "
                      "the FFNs), the head and the drafts on GPU %d; the sums on %d host threads%s", ms.c_str(),
                      G[(size_t) head_gpu].dev, helpers + 1,
                      node >= 0 ? (" (NUMA node " + std::to_string(node) + ")").c_str() : "");
        info.push_back(buf);
#if !defined(MAYA_USE_HIP)
        // Auto-detect all-to-all GPU P2P among TP members for low-latency small-window Reduce-Scatter + All-Gather
        {
            const bool p2p_want = !(std::getenv("HY4_TP_P2P") && std::atoi(std::getenv("HY4_TP_P2P")) == 0);
            const char* mt_all = std::getenv("HY4_TP_P2P_MAX_T");
            const char* mt_attn = std::getenv("HY4_TP_P2P_ATTN_MAX_T");
            const char* mt_ffn = std::getenv("HY4_TP_P2P_FFN_MAX_T");
            tp_p2p_attn_max_t = mt_attn ? std::atoi(mt_attn) : (mt_all ? std::atoi(mt_all) : 3);
            tp_p2p_ffn_max_t = mt_ffn ? std::atoi(mt_ffn) : (mt_all ? std::atoi(mt_all) : 3);
            tp_p2p_attn_max_t = std::max(0, std::min(W, tp_p2p_attn_max_t));
            tp_p2p_ffn_max_t = std::max(0, std::min(W, tp_p2p_ffn_max_t));
            const int max_t = std::max(tp_p2p_attn_max_t, tp_p2p_ffn_max_t);
            if (p2p_want && max_t >= 1 && tp >= 2 && tp <= 8 && H <= 1 && model_sum && use_w_bf16() &&
                (E % ((size_t) tp * 8)) == 0) {
                bool all_p2p = true;
                for (int a = 0; a < tp && all_p2p; ++a)
                    for (int b = 0; b < tp && all_p2p; ++b)
                        if (a != b) {
                            int can = 0;
                            if (cudaDeviceCanAccessPeer(&can, G[(size_t) mem[(size_t) a]].dev,
                                                        G[(size_t) mem[(size_t) b]].dev) != cudaSuccess || !can)
                                all_p2p = false;
                        }
                if (all_p2p) {
                    for (int a = 0; a < tp && all_p2p; ++a) {
                        CK(cudaSetDevice(G[(size_t) mem[(size_t) a]].dev));
                        for (int b = 0; b < tp && all_p2p; ++b)
                            if (a != b) {
                                const cudaError_t pe =
                                    cudaDeviceEnablePeerAccess(G[(size_t) mem[(size_t) b]].dev, 0);
                                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) all_p2p = false;
                                (void) cudaGetLastError();
                            }
                    }
                }
                if (all_p2p) {
                    tp_p2p = {};
                    tp_p2p.slot_elems = (size_t) max_t * E;
                    bool alloc_ok = true;
                    for (int j = 0; j < tp && alloc_ok; ++j) {
                        Gpu& gp = G[(size_t) mem[(size_t) j]];
                        CK(cudaSetDevice(gp.dev));
                        if (!gp.alloc(tp_p2p.rs_buf[j], 2 * tp_p2p.slot_elems, err) ||
                            !gp.alloc(tp_p2p.ag_buf[j], 2 * tp_p2p.slot_elems, err) ||
                            !gp.alloc(tp_p2p.rs_flg[j], 16, err) || !gp.alloc(tp_p2p.ag_flg[j], 16, err))
                            alloc_ok = false;
                        if (alloc_ok) {
                            CK(cudaMemset(tp_p2p.rs_flg[j], 0, 64));
                            CK(cudaMemset(tp_p2p.ag_flg[j], 0, 64));
                        }
                    }
                    if (alloc_ok) {
                        tp_p2p_on = true;
                        std::snprintf(buf, sizeof buf,
                                      "INFO tensor parallel: direct P2P RS+AG active across %d members (attn T <= %d, ffn T <= %d%s)",
                                      tp, tp_p2p_attn_max_t, tp_p2p_ffn_max_t,
                                      H > 0 ? " + pinned helper slice" : "");
                        info.push_back(buf);
                    }
                }
            }
        }
#endif
        for (size_t hi = 0; hi < hel.size(); ++hi) {
            const Helper& h = hel[hi];
            if (tp_ex_bv > 0 && hi < tp_ex_bh.size()) {
                std::string mb;
                for (size_t m = 0; m < tp_ex_bm_m.size(); ++m)
                    mb += (m ? "," : "") + std::to_string(tp_ex_bm_m[m] * tp_ex_bv);
                std::snprintf(buf, sizeof buf, "INFO tensor parallel: GPU %d computes %d/%d expert blocks (%d rows; "
                              "members [%s] rows; its memory %.0f GB/s, a member's %.0f)", G[(size_t) h.gi].dev,
                              tp_ex_bh[hi], g.n_ff_exp / tp_ex_bv, tp_ex_bh[hi] * tp_ex_bv, mb.c_str(),
                              G[(size_t) h.gi].bw, G[(size_t) mem[0]].bw);
            } else {
                std::snprintf(buf, sizeof buf, "INFO tensor parallel: GPU %d computes %d of every %d slices of the routed "
                              "experts (its memory %.0f GB/s, a member's %.0f)", G[(size_t) h.gi].dev, h.w, U,
                              G[(size_t) h.gi].bw, G[(size_t) mem[0]].bw);
            }
            info.push_back(buf);
        }
        return true;
    }
    std::vector<int> pin_cpus;
    // HY4_TP_EV: member 0's GPU time by part of each layer (events on its stream: the attention, its sum's wait, the
    // FFN, its sum's wait, the post-mixes), token windows only, printed at the end
    const bool tp_ev = std::getenv("HY4_TP_EV") != nullptr;
    std::vector<cudaEvent_t> evs;   // [layer][7]
    double ev_ms[6] = {0, 0, 0, 0, 0, 0};
    long ev_n = 0;
    std::map<int, std::pair<long, double>> ev_by_t;   // (T: windows, ms in total)
    bool ev_on = false;
    // (HY4_TP_EV=all: every member's marks - a member's phases by window size, to see which one the others wait for)
    const bool ev_all = std::getenv("HY4_TP_EV") && std::string(std::getenv("HY4_TP_EV")) == "all";
    std::vector<std::vector<cudaEvent_t>> evs_all;   // [member][layer][7]
    std::map<int, std::vector<double>> eva_ms;       // T: [member][6] ms in total
    std::map<int, long> eva_n;
    void mark(int m, Gpu& gp, int il, int k) {
        if (!ev_on) return;
        if (ev_all && m >= 0 && m < (int) evs_all.size()) cudaEventRecord(evs_all[(size_t) m][(size_t) il * 7 + k], gp.s);
        if (m != ev_m) return;
        cudaEventRecord(evs[(size_t) il * 7 + k], gp.s);
    }
    void eva_collect(int T) {
        if (!ev_on || !ev_all) return;
        auto& acc = eva_ms[T];
        if (acc.empty()) acc.assign((size_t) tp * 6, 0.0);
        for (int m = 0; m < tp; ++m) {
            cudaSetDevice(G[(size_t) mem[(size_t) m]].dev);
            cudaEventSynchronize(evs_all[(size_t) m][(size_t) (g.n_layer - 1) * 7 + 6]);
            for (int il = 0; il < g.n_layer; ++il)
                for (int k = 0; k < 6; ++k) {
                    float ms = 0;
                    if (cudaEventElapsedTime(&ms, evs_all[(size_t) m][(size_t) il * 7 + k],
                                             evs_all[(size_t) m][(size_t) il * 7 + k + 1]) != cudaSuccess) {
                        (void) cudaGetLastError();
                        ms = 0;
                    }
                    acc[(size_t) m * 6 + k] += ms;
                }
        }
        ++eva_n[T];
    }
    void eva_report() const {
        for (const auto& [T, acc] : eva_ms) {
            const long n = eva_n.at(T);
            std::fprintf(stderr, "HY4_TP_EV all members, %ld windows of %d, ms a window (attention | its sum | FFN | its "
                         "sum | the two post-mixes):\n", n, T);
            for (int m = 0; m < tp; ++m) {
                const double* a = &acc[(size_t) m * 6];
                std::fprintf(stderr, "HY4_TP_EV   member %d (GPU %d): %.2f | %.2f | %.2f | %.2f | %.2f  = %.2f\n", m,
                             G[(size_t) mem[(size_t) m]].dev, a[0] / n, a[1] / n, a[3] / n, a[4] / n, (a[2] + a[5]) / n,
                             (a[0] + a[1] + a[2] + a[3] + a[4] + a[5]) / n);
            }
        }
    }
    void ev_collect(int T) {
        if (!ev_on) return;
        cudaEventSynchronize(evs[(size_t) (g.n_layer - 1) * 7 + 6]);
        double tot = 0;
        for (int il = 0; il < g.n_layer; ++il)
            for (int k = 0; k < 6; ++k) {
                float ms = 0;
                if (cudaEventElapsedTime(&ms, evs[(size_t) il * 7 + k], evs[(size_t) il * 7 + k + 1]) != cudaSuccess) {
                    (void) cudaGetLastError();   // (a mark this path does not record: no time for it)
                    ms = 0;
                }
                ev_ms[k] += ms;
                tot += ms;
            }
        ++ev_n;
        auto& e = ev_by_t[T];
        ++e.first;
        e.second += tot;
    }
    void ev_report() const {
        if (tp_ev && stg_windows > 0)
            std::fprintf(stderr, "HY4_TP_EV member %d, %ld staggered chunks: %.1f ms each, of which %.1f ms in its sums' "
                         "read-backs (the waits and the copies)\n", ev_m, stg_windows, stg_all_ms / stg_windows,
                         stg_wait_ms / stg_windows);
        if (tp_ev && ev_all) eva_report();
        if (!tp_ev || ev_n == 0) return;
        const char* what[6] = {"attention", "its sum's wait", "post-mix", "FFN", "its sum's wait", "post-mix"};
        std::fprintf(stderr, "HY4_TP_EV member 0, %ld token windows, ms a window:", ev_n);
        for (int k = 0; k < 6; ++k) std::fprintf(stderr, " %s %.2f;", what[k], ev_ms[k] / ev_n);
        std::fprintf(stderr, "\n");
        for (const auto& [T, e] : ev_by_t)
            std::fprintf(stderr, "HY4_TP_EV   windows of %d: %ld, %.2f ms each\n", T, e.first, e.second / e.first);
    }
    // HY4_TP_PROF: the token windows' host time - waiting for the members' attention / FFN partials, the sums, the
    // whole forwards (printed at the end)
    // The prefetch.  A tensor-parallel member's token windows read a layer's dense weights into the GPU's cache while
    // its partial sum goes through the host - behind the attention's partial: the layer's router, routed down and
    // shared gate / up (and the routed up and shared down: behind the experts' gate / up in a window of 3 tokens and
    // more, whose experts would push them out of the cache again); behind the FFN's: the next layer's attention
    // matrices, in the order its kernels read them.  Those GEMVs then read the cache, where the memory was idle for the
    // sum's round trip.  Reads alone: no output moves.  Each member's cache is measured at the start (pf_probe: a
    // range read twice - the second pass faster where the cache held it), a call's matrices are cut to what it holds,
    // and a GPU whose cache holds less than 8 MB reads nothing ahead (an RTX 5060 Ti: about 24 MB of the 14 to 23 MB a
    // layer's attention matrices are a member, and the 15 of its FFN's dense ones; an RTX 3090: 6 MB).  The prefetch
    // kernel is a block a multiprocessor: its threads wait on the memory, and more of them took the room of the main
    // stream's kernels (128 blocks on 36 multiprocessors: a 4-token window a sixth slower).
    // HY4_PREFETCH unset: measured, on NVIDIA and on AMD's gfx1100 (3 x RX 7900 XTX, tp 2: a window 1.7% faster; other
    // AMD GPUs read nothing ahead unless asked for); -1: measured on any GPU; 0: off; N: bits, unmeasured (1 the FFN's
    // router, routed down, shared gate / up; 2 its routed up and shared down; 4 the next layer's q_a, kv_a, gate; 8 its
    // other attention matrices).  HY4_PF_BLOCKS: the kernel's blocks
    const int pf_mode = std::getenv("HY4_PREFETCH") ? std::atoi(std::getenv("HY4_PREFETCH")) : -1;
#if defined(MAYA_USE_HIP)
    const bool pf_amd_auto = std::getenv("HY4_PREFETCH") == nullptr;   // (unset: gfx1100 only, where it was measured)
#else
    const bool pf_amd_auto = false;
#endif
    const int pf_bits = pf_mode > 0 ? pf_mode : 15;
    const int pf_blocks_env = std::getenv("HY4_PF_BLOCKS") ? std::atoi(std::getenv("HY4_PF_BLOCKS")) : 0;
    const bool pf_attn_early = !(std::getenv("HY4_PF_ATTN_EARLY") && std::atoi(std::getenv("HY4_PF_ATTN_EARLY")) == 0);
    static size_t mat_bytes(const Mat& m) { return m.w ? m.ld * (size_t) m.n * (size_t) std::max(1, m.batch) : 0; }
    // (queued on the member's prefetch stream, started when what its main stream holds so far is done; the matrices in
    //  their order as far as the cache holds them)
    //  (after: started when that event is done instead)
    //  (first: a few small arrays of floats - the norms' and the hyper-connections' weights the kernels right behind
    //   the sum read, cold too, a memory trip of about a microsecond each kernel: a small job of its own before the
    //   matrices', a thread a line.  The matrices' kernel is left as it is: with its ranges in shared memory, picked
    //   by compares, or with more than 12 of them it reads behind the memory's speed and a window is 5% slower.
    //   HY4_PF_SMALL=0: the matrices alone, as before)
    struct PfSmall {
        const float* p;
        size_t n;
    };
    void pf_queue(Gpu& gp, std::initializer_list<const Mat*> ms, cudaEvent_t after = nullptr,
                  std::initializer_list<PfSmall> first = {}, int max_blocks = 0) {
        if (gp.s5 == nullptr || gp.pf_cap == 0) return;
        k::Prefetch j, js;
        size_t sum = 0;
        static const bool small_on = !(std::getenv("HY4_PF_SMALL") && std::atoi(std::getenv("HY4_PF_SMALL")) == 0);
        if (small_on)
            for (const PfSmall& f : first)
                if (f.p != nullptr && f.n > 0) {
                    js.add((const uint8_t*) f.p, f.n * sizeof(float), true);
                    sum += f.n * sizeof(float);
                }
        for (const Mat* m : ms) {
            if (m == nullptr || m->w == nullptr) continue;
            const size_t b = mat_bytes(*m);
            if (sum + b > gp.pf_cap) break;
            sum += b;
            j.add(m->w, b);
        }
        if (j.n == 0 && js.n == 0) return;
        if ((after == nullptr && cudaEventRecord(gp.evp, gp.s) != cudaSuccess) ||
            cudaStreamWaitEvent(gp.s5, after != nullptr ? after : gp.evp, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        gp.s5_forked = true;
        const int blks = max_blocks > 0 ? std::min(gp.pf_blocks, max_blocks) : gp.pf_blocks;
        if (js.n > 0) k::prefetch(js, gp.pf_sink, gp.s5, blks, 1);
        if (j.n > 0) k::prefetch(j, gp.pf_sink, gp.s5, blks);
    }
    void pf_ffn(const Layer& l, Gpu& gp, int T) {   // (behind member l.tpm's attention partial)
        if (gp.s5 == nullptr || gp.pf_cap == 0 || T > W || l.tpm < 0) return;
        const bool a = (pf_bits & 1) != 0, b = (pf_bits & 2) != 0 && T <= 2;
        const size_t E = (size_t) g.n_embd, hc = (size_t) g.hc;
        const std::initializer_list<PfSmall> first = {{l.post_attn, E}, {l.hcf_fn, 2 * hc * hc * E}, {l.hcf_base, 2 * hc},
                                                      {l.hcf_scale, 2}, {l.ffn_norm, E},
                                                      {l.dense ? nullptr : l.router_b, (size_t) g.n_expert}};
        if (l.dense) {
            pf_queue(gp, {a ? &l.ffn_gate : nullptr, a ? &l.ffn_up : nullptr, a ? &l.ffn_down : nullptr}, nullptr, first);
        } else {
            pf_queue(gp, {a ? &l.router : nullptr, a ? &l.rdown : nullptr, a ? &l.sh_gate : nullptr, a ? &l.sh_up : nullptr,
                          b ? &l.rup : nullptr, b ? &l.sh_down : nullptr}, nullptr, first);
        }
    }
    const Layer* next_layer(const Layer& l) const {   // (member l.tpm's layer after l; null: none)
        if (l.tpm < 0) return nullptr;
        const std::vector<Layer>& ls = TL[(size_t) l.tpm];
        if ((size_t) l.il + 1 >= ls.size()) return nullptr;
        const Layer& n = ls[(size_t) l.il + 1];
        return n.il == l.il + 1 && n.il < g.n_layer ? &n : nullptr;
    }
    void pf_attn(const Layer& l, Gpu& gp, int T) {   // (behind its FFN partial: the next layer's)
        const Layer* n = next_layer(l);
        if (n != nullptr) pf_attn_of(*n, gp, T, nullptr, &l);
    }
    // (layer n's attention matrices: behind the main stream's state now, or behind `after`)
    void pf_attn_of(const Layer& n, Gpu& gp, int T, cudaEvent_t after, const Layer* before = nullptr) {
        if (gp.s5 == nullptr || gp.pf_cap == 0 || T > W || n.tpm < 0 || (pf_bits & 12) == 0) return;
        const bool a = (pf_bits & 4) != 0, b = (pf_bits & 8) != 0;
        const size_t E = (size_t) g.n_embd, hc = (size_t) g.hc;
        const std::initializer_list<PfSmall> first = {{before ? before->post_ffn : nullptr, E}, {n.hca_fn, 2 * hc * hc * E},
                                                      {n.hca_base, 2 * hc}, {n.hca_scale, 2}, {n.attn_norm, E},
                                                      {n.q_a_norm, (size_t) g.q_lora}, {n.kv_a_norm, (size_t) g.kv_lora},
                                                      {n.sinks, (size_t) n.H}};
        const bool skip_ixqb = t_tp_cap && t_tp_cap_ix_all;
        pf_queue(gp, {a ? &n.q_a : nullptr, a ? &n.kv_a : nullptr, a ? &n.gate : nullptr, a && n.ix ? &n.ix_k : nullptr,
                      b ? &n.q_b : nullptr, (b && n.ix && !skip_ixqb) ? &n.ix_q_b : nullptr, b ? &n.k_b : nullptr,
                      b ? &n.v_b : nullptr, b ? &n.wo : nullptr}, after, first);
    }
    // An Engram layer of a tensor-parallel member's token window: its lookup rows, their norm and their GEMV (25 MB of
    // weights every member reads, and nothing of the layer's state) go on the side stream behind the layer before's FFN
    // partial - beside that sum's round trip, where they were the layer's first 60 us and more; the mix waits for them.
    // The layer's attention matrices are then read ahead behind that GEMV (its weights fill the cache until then).  The
    // same kernels on the same rows: the same bits.  HY4_EG_EARLY=0: in line, as before
    const bool eg_early_on = !(std::getenv("HY4_EG_EARLY") && std::getenv("HY4_EG_EARLY")[0] == '0');
    bool eg_early(const Layer& n, const Gpu& gp, int T) const {
        return eg_early_on && eg_wait && n.eg >= 0 && n.tpm >= 0 && n.il > 0 && T <= W && gp.s4 != nullptr &&
               gp.evg != nullptr && gp.xq4 != nullptr && n.eg_kv.k <= g.n_embd && !dump && !inject && !check_tp;
    }
    // Each member's cache, measured once at the start: ranges of a layer's routed experts (weights no window has read
    // yet) read by the prefetch kernel twice in a row - where the second pass takes under 0.6 of the first, the cache
    // held the range.  8, 16 and 24 MB, three ranges each: the largest held is the GPU's pf_cap.
    void pf_probe() {
        if (tp <= 1 || pf_mode == 0) return;
        size_t least = SIZE_MAX, most = 0;
        int on = 0, unmeasured = 0;
        for (int m = 0; m < tp; ++m) {
            Gpu& gp = G[(size_t) mem[(size_t) m]];
            if (gp.s5 == nullptr) continue;
            if (cudaSetDevice(gp.dev) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            cudaDeviceProp pi{};
            if (cudaGetDeviceProperties(&pi, gp.dev) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            gp.pf_blocks = pf_blocks_env > 0 ? pf_blocks_env : std::max(8, std::min(64, pi.multiProcessorCount));
#if defined(MAYA_USE_HIP)
            if (pf_amd_auto && std::strncmp(pi.gcnArchName, "gfx1100", 7) != 0) {
                ++unmeasured;
                continue;
            }
#endif
            if (pf_mode > 0) {   // (asked for by hand: not measured)
                gp.pf_cap = (size_t) 1 << 40;
                ++on;
                continue;
            }
            const Layer* src = nullptr;
            size_t have = 0;
            for (const Layer& l : TL[(size_t) m]) {
                size_t held = 0;
                for (int sl : l.slot_of) held += sl >= 0;
                if (l.slot_of.empty() && l.experts != nullptr) held = (size_t) g.n_expert;
                if (l.experts != nullptr && held * l.blob > have) src = &l, have = held * l.blob;
            }
            const size_t sizes[3] = {(size_t) 8 << 20, (size_t) 16 << 20, (size_t) 24 << 20};
            cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
            if (src == nullptr || have < 3 * sizes[2] + ((size_t) 2 << 20) || cudaEventCreate(&e0) != cudaSuccess ||
                cudaEventCreate(&e1) != cudaSuccess || cudaEventCreate(&e2) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            {   // (the kernel's first launch, untimed: a megabyte past the timed ranges)
                k::Prefetch j;
                j.add(src->experts + 3 * sizes[2], (size_t) 1 << 20);
                k::prefetch(j, gp.pf_sink, gp.s5, gp.pf_blocks);
                cudaStreamSynchronize(gp.s5);
            }
            size_t cap = 0;
            for (size_t S : sizes) {
                int held = 0;
                for (int r = 0; r < 3; ++r) {
                    k::Prefetch j;
                    j.add(src->experts + (size_t) r * sizes[2], S);
                    cudaEventRecord(e0, gp.s5);
                    k::prefetch(j, gp.pf_sink, gp.s5, gp.pf_blocks);
                    cudaEventRecord(e1, gp.s5);
                    k::prefetch(j, gp.pf_sink, gp.s5, gp.pf_blocks);
                    cudaEventRecord(e2, gp.s5);
                    float cold = 0.0f, hot = 0.0f;
                    if (cudaEventSynchronize(e2) != cudaSuccess || cudaEventElapsedTime(&cold, e0, e1) != cudaSuccess ||
                        cudaEventElapsedTime(&hot, e1, e2) != cudaSuccess) {
                        (void) cudaGetLastError();
                        continue;
                    }
                    held += cold > 0.0f && hot < 0.6f * cold;
                }
                if (held >= 2) cap = S;
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            cudaEventDestroy(e2);
            gp.pf_cap = cap >= sizes[0] ? cap : 0;
            if (gp.pf_cap > 0) ++on, least = std::min(least, gp.pf_cap), most = std::max(most, gp.pf_cap);
        }
        char buf[240];
        if (pf_mode > 0)
            std::snprintf(buf, sizeof buf, "INFO tensor parallel: a token window's dense weights read ahead, behind the "
                          "members' sums (HY4_PREFETCH=%d)", pf_mode);
        else if (on > 0)
            std::snprintf(buf, sizeof buf, "INFO tensor parallel: a token window's dense weights read ahead, behind the "
                          "members' sums, on %d of the %d GPUs (their caches hold %zu%s MB of a range read twice)", on, tp,
                          least >> 20, most > least ? " and more" : "");
        else if (unmeasured > 0)
            std::snprintf(buf, sizeof buf, "INFO tensor parallel: no weights read ahead (on AMD measured on gfx1100 "
                          "only; HY4_PREFETCH=-1 measures it on this GPU)");
        else
            std::snprintf(buf, sizeof buf, "INFO tensor parallel: no weights read ahead (the GPUs' caches held under 8 MB "
                          "of a range read twice)");
        info.push_back(buf);
    }
    // A token window's kernels write the next GEMV's int8 rows themselves (k::Q8Out: the hyper-connections' mix, the
    // norms, the attention's combine, the gate's product, the SwiGLU, the experts' sum - q8_rows' arithmetic on the
    // values they store), the query's rotation, its int8 rows and its copy are one launch, and the FFN's last add goes
    // out with the partial: a layer is 11 or 12 launches fewer of about 46 - the member's host thread, which queues a
    // window's launches, and the GPU's small kernels both.  The same values, the same order: the same bits
    // (HY4_LOGIT_HASH=1 prints a hash of every window's logits to compare).  HY4_Q8_FUSE=0: the launches apart, as before.
    const bool q8_fuse_on = !(std::getenv("HY4_Q8_FUSE") && std::getenv("HY4_Q8_FUSE")[0] == '0');
    bool q8f(int T) const { return q8_fuse_on && T <= W && !dump && !inject; }
    static k::Q8Out q8o(bool on, int8_t* q, float* d, int8_t* q2 = nullptr, float* d2 = nullptr) {
        k::Q8Out o;
        if (on) o.q = q, o.d = d, o.q2 = q2, o.d2 = d2;
        return o;
    }
    // A tensor-parallel member's token window, the FFN in two chains side by side: the routed down's and the shared
    // expert's GEMVs, lat's int8 rows and the shared expert to its end on the side stream, the router, its picks and
    // the experts' groups on the main one - joined before the experts.  The same kernels on the same inputs: the same
    // bits.  (With q8f: the side chain reads xf's rows from the mix's second copy.)  HY4_FFN_FORK=0: one chain, as before
    const bool ffn_fork_on = !(std::getenv("HY4_FFN_FORK") && std::getenv("HY4_FFN_FORK")[0] == '0');
    bool ffn_forks(const Layer& l, const Gpu& gp, int T) const {
        return ffn_fork_on && q8f(T) && l.tpm >= 0 && !l.dense && model_sum && gp.s4 != nullptr && gp.evf != nullptr &&
               !l.partial() && fx.mode == 0 && o.profile_out.empty() && !check_tp;
    }
    const int tp_ffn0_fast = parse_tp_ffn0_fast(std::getenv("HY4_TP_FFN0_FAST"));
    bool ffn_partial_forks(const Layer& l, const Gpu& gp, int T) const {
        return tp_ffn0_partial_fork(tp_ffn0_fast, ffn_fork_on, q8f(T), l.tpm >= 0, l.dense, model_sum, l.partial(),
                                    gp.s4 != nullptr && gp.evf != nullptr && gp.evf2 != nullptr, fx.mode == 0,
                                    o.profile_out.empty(), !check_tp);
    }
    const bool logit_hash = std::getenv("HY4_LOGIT_HASH") != nullptr;
    uint64_t lh_sum = 1469598103934665603ull;
    long lh_rows = 0;
    const bool tp_prof = std::getenv("HY4_TP_PROF") != nullptr;
    // ([0]: token windows, [1]: prompt chunks - those also by token)
    double tp_wait[2][2] = {{0, 0}, {0, 0}}, tp_sum_s[2] = {0, 0}, tp_fwd_s[2] = {0, 0}, tp_prep_s[2] = {0, 0},
           tp_post_s[2] = {0, 0}, tp_eg_s[2] = {0, 0}, win_t0 = 0, eg_last_s = 0;
    long tp_fwd[2] = {0, 0}, tp_tok[2] = {0, 0};
    // (the members' host threads: from the window's start to a thread's first launch, and its launches' time - the
    //  slowest member's and the mean)
    double tp_qlat[2] = {0, 0}, tp_qmax[2] = {0, 0}, tp_qavg[2] = {0, 0};
    // (after the last sum: the head's launches, the wait for its stream, the wait for the members' rows)
    double tp_tail[2][3] = {{0, 0, 0}, {0, 0, 0}};
    // (token windows of 4: when member 0's thread starts a layer's launches, and when the host has that layer's last
    //  sum - both from the window's start, summed over the windows)
    std::vector<double> tp_lq, tp_ls, tp_lq_now;
    long tp_ln = 0;
    void tp_report() const {
        if (!tp_prof) return;
        for (int q = 0; q < 2; ++q) {
            if (tp_fwd[q] == 0) continue;
            const double f = 1e3 / (double) tp_fwd[q];
            std::fprintf(stderr, "HY4_TP_PROF %ld %s (%ld tokens): %.2f ms each to the last sum; waits for the attention "
                         "partials %.2f ms, the FFN's %.2f ms; the sums %.3f ms; the inputs before %.2f ms (Engram %.2f); "
                         "to the end %.2f ms\n",
                         tp_fwd[q], q ? "prompt chunks" : "token windows", tp_tok[q], tp_fwd_s[q] * f, tp_wait[q][0] * f,
                         tp_wait[q][1] * f, tp_sum_s[q] * f, tp_prep_s[q] * f, tp_eg_s[q] * f, tp_post_s[q] * f);
            std::fprintf(stderr, "HY4_TP_PROF   the members' host threads: their first launch %.3f ms after the window's "
                         "start (the latest), their launches %.2f ms (the slowest member's; the mean %.2f ms)\n",
                         tp_qlat[q] * f, tp_qmax[q] * f, tp_qavg[q] * f);
            std::fprintf(stderr, "HY4_TP_PROF   after the last sum: the head's launches %.3f ms, its stream's wait %.3f ms, "
                         "the members' rows %.3f ms\n", tp_tail[q][0] * f, tp_tail[q][1] * f, tp_tail[q][2] * f);
            if (q == 0 && tp_ln > 0) {
                std::fprintf(stderr, "HY4_TP_PROF   windows of 4, layer: member 0's launches start / its last sum done (ms):");
                for (size_t il = 0; il < tp_lq.size(); il += 5)
                    std::fprintf(stderr, " %zu: %.2f / %.2f;", il, 1e3 * tp_lq[il] / tp_ln, 1e3 * tp_ls[il] / tp_ln);
                std::fprintf(stderr, "\n");
            }
        }
    }

    // (m, N: tensor-parallel member m of N's slice - its heads, its share of the dense and shared FFNs' widths, its
    //  slices of the routed experts - the rest whole; N 1: the whole layer)
    bool load_layer(Layer& l, std::string& err, int m = 0, int N = 1, int units = 0) {
        Gpu& gp = G[(size_t) l.gpu];
        CK(cudaSetDevice(gp.dev));
        const int il = l.il, E = g.n_embd, hc = g.hc;
        const std::string p = "blk." + std::to_string(il) + ".";
        l.mtp = il >= g.n_layer;
        t_round_bf16 = l.mtp;
        if (l.mtp) {
            t_mtp_q8 = 0;
            t_mtp_kept = 0;
            t_mtp_q4k = false;
        }
        VPart vpart(l.mtp ? kVDrafter : kVWeights);
        l.tpm = N > 1 ? m : -1;
        const int Hall = g.heads[(size_t) il];
        const int h0 = (int) ((int64_t) Hall * m / N);
        const int h1 = (int) ((int64_t) Hall * (m + 1) / N);
        l.H = h1 - h0;
        l.swa = g.swa[(size_t) il] != 0;
        l.ix = !l.swa && g.indexer[(size_t) il] != 0 && g.ix_top_k > 0;
        l.dense = !(il >= g.n_layer) && il < g.n_dense_lead;
        l.base = l.swa ? g.rope_base_swa : g.rope_base;
        if (!l.swa && !l.ix) {
            err = "layer " + std::to_string(il) + ": a full-attention layer without an indexer (not run by maya-hy4)";
            return false;
        }
        const int nope = g.nope();
        if (!f32(gp, p + "attn_norm.weight", l.attn_norm, err, E) || !f32(gp, p + "ffn_norm.weight", l.ffn_norm, err, E) ||
            !f32(gp, p + "post_attention_norm.weight", l.post_attn, err, E) ||
            !f32(gp, p + "post_ffw_norm.weight", l.post_ffn, err, E) ||
            !f32(gp, p + "attn_q_a_norm.weight", l.q_a_norm, err, g.q_lora) ||
            !f32(gp, p + "attn_kv_a_norm.weight", l.kv_a_norm, err, g.kv_lora) ||
            !f32_part(gp, p + "attn_sinks.weight", l.sinks, err, Hall, h0, h1))
            return false;
        const int km = g.k_mla, vm = g.v_mla;
        if (!mat(gp, p + "attn_q_a.weight", l.q_a, err, E, g.q_lora) ||
            !mat_part(gp, p + "attn_q_b.weight", l.q_b, err, g.q_lora, Hall * km, 1, h0 * km, h1 * km, 0, g.q_lora, 0, 1) ||
            !mat(gp, p + "attn_kv_a_mqa.weight", l.kv_a, err, E, g.kv_row()) ||
            !mat_part(gp, p + "attn_k_b.weight", l.k_b, err, nope, g.kv_lora, Hall, 0, g.kv_lora, 0, nope, h0, h1) ||
            !mat_part(gp, p + "attn_v_b.weight", l.v_b, err, g.kv_lora, vm, Hall, 0, vm, 0, g.kv_lora, h0, h1) ||
            !mat_part(gp, p + "attn_output.weight", l.wo, err, Hall * vm, E, 1, 0, E, h0 * vm, h1 * vm, 0, 1) ||
            !mat_part(gp, p + "attn_gate.weight", l.gate, err, E, Hall * vm, 1, h0 * vm, h1 * vm, 0, E, 0, 1))
            return false;
        for (const Mat* m : {&l.q_a, &l.q_b, &l.kv_a, &l.k_b, &l.v_b, &l.wo, &l.gate})
            if (m->type == kF16 || m->type == kF8) {
                err = p + ": an attention matrix in F16 / F8 (maya-hy4 runs F32, BF16 or ggml's block types there)";
                return false;
            }
        if (l.mtp && (!f32(gp, p + "nextn.enorm.weight", l.enorm, err, E) ||
                      !f32(gp, p + "nextn.hnorm.weight", l.hnorm, err, E) ||
                      !f32(gp, p + "nextn.shared_head_norm.weight", l.head_norm, err, E) ||
                      !mat(gp, p + "nextn.eh_proj.weight", l.eh_proj, err, 2 * E, E)))
            return false;
        if (!l.mtp && (!hc_fn(gp, p + "hc_attn_fn.weight", l.hca_fn, err, 2 * hc) ||
            !f32(gp, p + "hc_attn_base.weight", l.hca_base, err, 2 * hc) ||
            !f32(gp, p + "hc_attn_scale.weight", l.hca_scale, err, 2) ||
            !hc_fn(gp, p + "hc_ffn_fn.weight", l.hcf_fn, err, 2 * hc) ||
            !f32(gp, p + "hc_ffn_base.weight", l.hcf_base, err, 2 * hc) ||
            !f32(gp, p + "hc_ffn_scale.weight", l.hcf_scale, err, 2)))
            return false;
        if (l.ix) {
            if (!mat(gp, p + "indexer.attn_q_b.weight", l.ix_q_b, err, g.q_lora, g.ix_heads * g.ix_dim) ||
                !mat(gp, p + "indexer.attn_k.weight", l.ix_k, err, E, g.ix_dim) ||
                !mat(gp, p + "indexer_compressor_value.weight", l.ix_val, err, g.ix_dim, g.ix_dim) ||
                !mat(gp, p + "indexer_compressor_gate.weight", l.ix_gate, err, g.ix_dim, g.ix_dim) ||
                !mat(gp, p + "indexer.proj.weight", l.ix_proj, err, E, g.ix_heads) ||
                !f32(gp, p + "indexer.k_norm.weight", l.ix_k_norm, err, g.ix_dim) ||
                !f32(gp, p + "indexer_compressor_ape.weight", l.ix_ape, err, (int64_t) g.ix_dim * g.ix_kpool) ||
                !f32(gp, p + "indexer_compressor_norm.weight", l.ix_pnorm, err, g.ix_dim))
                return false;
        }
        l.eg = l.mtp ? -1 : pk.eg.module_of(il);
        if (l.eg >= 0) {
            const int cols = pk.eg.cols();
            if (!mat(gp, p + "engram_kv.weight", l.eg_kv, err, cols * pk.eg.head_dim, E * (hc + 1)) ||
                !f32(gp, p + "engram_kv_b.weight", l.eg_kv_b, err, (int64_t) E * (hc + 1)) ||
                !f32(gp, p + "engram_gate.weight", l.eg_gate, err, (int64_t) E * hc) ||
                !f32(gp, p + "engram_lookup_norm.weight", l.eg_lookup, err, (int64_t) cols * pk.eg.head_dim) ||
                !f32(gp, p + "engram_pre_gamma.weight", l.eg_gamma, err, E) ||
                !f32(gp, p + "engram_hc_scale.weight", l.eg_hcs, err, (int64_t) E * hc))
                return false;
        }
        if (l.dense) {
            const Tensor* tdn = need(p + "ffn_down.weight", err);
            if (!tdn) return false;
            int f0 = 0, f1 = g.n_ff;
            if (N > 1) width_part(g.n_ff, type_id(tdn->type), m, N, f0, f1);
            if (!mat_part(gp, p + "ffn_gate.weight", l.ffn_gate, err, E, g.n_ff, 1, f0, f1, 0, E, 0, 1) ||
                !mat_part(gp, p + "ffn_up.weight", l.ffn_up, err, E, g.n_ff, 1, f0, f1, 0, E, 0, 1) ||
                !mat_part(gp, p + "ffn_down.weight", l.ffn_down, err, g.n_ff, E, 1, 0, E, f0, f1, 0, 1))
                return false;
        } else {
            const int lat = g.n_lat, ff = g.n_ff_exp, fs = ff * g.n_shared;
            const Tensor* tsd = need(p + "ffn_down_shexp.weight", err);
            if (!tsd) return false;
            int s0 = 0, s1 = fs;
            if (N > 1) width_part(fs, type_id(tsd->type), m, N, s0, s1);
            if (!mat_narrow(gp, p + "ffn_gate_inp.weight", l.router, err, E, g.n_expert) ||
                !f32(gp, p + "exp_probs_b.bias", l.router_b, err, g.n_expert) ||
                !mat(gp, p + "ffn_routed_down.weight", l.rdown, err, E, lat) ||
                !mat(gp, p + "ffn_routed_up.weight", l.rup, err, lat, E) ||
                !mat_part(gp, p + "ffn_gate_shexp.weight", l.sh_gate, err, E, fs, 1, s0, s1, 0, E, 0, 1) ||
                !mat_part(gp, p + "ffn_up_shexp.weight", l.sh_up, err, E, fs, 1, s0, s1, 0, E, 0, 1) ||
                !mat_part(gp, p + "ffn_down_shexp.weight", l.sh_down, err, fs, E, 1, 0, E, s0, s1, 0, 1))
                return false;
            if (l.router.type != kF32 && !l.router.f32_src) {
                err = p + "ffn_gate_inp: not F32";
                return false;
            }
            const Tensor *tg = need(p + "ffn_gate_exps.weight", err), *tu = tg ? need(p + "ffn_up_exps.weight", err) : nullptr,
                         *td = tu ? need(p + "ffn_down_exps.weight", err) : nullptr;
            if (!td) return false;
            l.tg = type_id(tg->type);
            l.td = type_id(td->type);
            const bool round = t_round_bf16 && l.tg == kBF16 && l.td == kBF16 && type_id(tu->type) == kBF16;
            const bool q4 = round && mtp_q4k_on() && lat % 256 == 0 && ff % 256 == 0;
            if (round) l.tg = l.td = q4 ? iq::kQ4_K : 8;   // (the MTP block's BF16 experts, rounded below)
            if (l.mtp) {
                if (round) {
                    if (q4)
                        t_mtp_q4k = true;
                    else
                        t_mtp_q8 += 3;
                } else {
                    t_mtp_kept += 3;
                }
            }
            if (!iq::expert_supported(l.tg) || (!round && type_id(tu->type) != l.tg) || !iq::expert_supported(l.td) ||
                tg->n(0) != lat || tg->n(1) != ff || tg->n(2) != g.n_expert || td->n(0) != ff || td->n(1) != lat ||
                td->n(2) != g.n_expert) {
                err = p + ": routed experts " + tg->type + " / " + tu->type + " / " + td->type +
                      " (maya-hy4 runs ggml's expert types, gate and up of one type)";
                return false;
            }
            const size_t gb = iq::row_bytes(l.tg, lat) * (size_t) ff, db = iq::row_bytes(l.td, ff) * (size_t) lat;
            auto al = [](size_t b) { return (b + 255) / 256 * 256; };
            if (N > 1 && !l.mtp)
                return expert_slices(l, gp, err, m, units > 0 ? units : N, pk.data(*tg), pk.data(*tu), pk.data(*td)) &&
                       caches(l, gp, err);
            l.tr[0] = 0;
            l.tr[1] = al(gb);
            l.tr[2] = 2 * al(gb);
            l.blob = al(2 * al(gb) + db);
            l.ffe = ff;
            if (l.mtp || round) l.n_res = g.n_expert;   // (the MTP block's: always all in VRAM - rounded from BF16)
            l.n_res = std::max(0, std::min(l.n_res, g.n_expert));
            // the experts in VRAM: the most routed ones by the profile (Options::profile), else the first n_res
            l.slot_of.assign((size_t) g.n_expert, -1);
            std::vector<int> order((size_t) g.n_expert);
            for (int e = 0; e < g.n_expert; ++e) order[(size_t) e] = e;
            if (!l.mtp && hot.loaded && (size_t) (il + 1) * g.n_expert <= hot.score.size()) {   // (HY4_HOT's file)
                const float* c = hot.score.data() + (size_t) il * g.n_expert;
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[a] > c[b]; });
            } else if (!l.mtp && (size_t) (il + 1) * g.n_expert <= prof_in.size()) {
                const uint32_t* c = prof_in.data() + (size_t) il * g.n_expert;
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return c[a] > c[b]; });
            }
            std::vector<int> res(order.begin(), order.begin() + l.n_res);
            std::sort(res.begin(), res.end());
            for (int s2 = 0; s2 < l.n_res; ++s2) l.slot_of[(size_t) res[(size_t) s2]] = s2;
            VPart vpool(l.mtp ? kVDrafter : kVPool);
            if (grow_wanted() && N == 1 && !l.mtp && l.ix && !l.dense && l.n_res < g.n_expert) {
                // (HY4_KV_GROW: the cache's rows and the experts in one allocation - caches() takes its first part)
                const size_t kvb = (size_t) o.max_ctx * kv_rb();
                if (!gp.alloc(l.grow_buf, kvb + l.blob * (size_t) std::max(1, l.n_res), err) ||
                    !gp.alloc(l.slot_d, (size_t) g.n_expert, err))
                    return false;
                l.experts = l.grow_buf + kvb;
            } else if (!gp.alloc(l.experts, l.blob * (size_t) std::max(1, l.n_res), err) ||
                       !gp.alloc(l.slot_d, (size_t) g.n_expert, err)) {
                return false;
            }
            CK(cudaMemcpy(l.slot_d, l.slot_of.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice));
            const uint8_t *sg = pk.data(*tg), *su = pk.data(*tu), *sd = pk.data(*td);
            if (l.partial() || l.hs_peer) {   // (the CPU lane or HY4_HOT swaps read the others where they lie)
                if (!l.cex.init(l.tg, l.td, lat, ff, err)) {
                    err = p + ": the CPU lane does not take these experts: " + err;
                    return false;
                }
                l.cex.gate = sg;
                l.cex.up = su;
                l.cex.down = sd;
                l.cex.limit = g.limit[(size_t) il];
            }
            // an expert's three parts side by side in one blob (one copy a role; a pinned staging buffer a GPU would be
            // faster - the load reads the file at the page cache's pace anyway); the MTP block's BF16 ones rounded
            const size_t sgb = round ? (size_t) lat * ff * 2 : gb, sdb = round ? (size_t) ff * lat * 2 : db;
            std::vector<uint8_t> host(l.blob * 64);
            for (int s0 = 0; s0 < l.n_res; s0 += 64) {   // (slot s0 + i holds expert res[s0 + i])
                const int ne = std::min(64, l.n_res - s0);
                for (int i = 0; i < ne; ++i) {
                    uint8_t* b = host.data() + (size_t) i * l.blob;
                    const size_t e = (size_t) res[(size_t) (s0 + i)];
                    if (q4) {
                        const int nt = load_nt(64);
                        bf16_to_q4_k((const uint16_t*) (sg + e * sgb), (size_t) ff, lat, b + l.tr[0], gb / (size_t) ff, nt);
                        bf16_to_q4_k((const uint16_t*) (su + e * sgb), (size_t) ff, lat, b + l.tr[1], gb / (size_t) ff, nt);
                        bf16_to_q4_k((const uint16_t*) (sd + e * sdb), (size_t) lat, ff, b + l.tr[2], db / (size_t) lat, nt);
                        continue;
                    }
                    if (round) {
                        const int nt = load_nt(16);
                        bf16_to_q8_0((const uint16_t*) (sg + e * sgb), (size_t) ff, lat, b + l.tr[0], nt);
                        bf16_to_q8_0((const uint16_t*) (su + e * sgb), (size_t) ff, lat, b + l.tr[1], nt);
                        bf16_to_q8_0((const uint16_t*) (sd + e * sdb), (size_t) lat, ff, b + l.tr[2], nt);
                        continue;
                    }
                    std::memcpy(b + l.tr[0], sg + e * gb, gb);
                    std::memcpy(b + l.tr[1], su + e * gb, gb);
                    std::memcpy(b + l.tr[2], sd + e * db, db);
                }
                CK(cudaMemcpy(l.experts + (size_t) s0 * l.blob, host.data(), l.blob * (size_t) ne,
                              cudaMemcpyHostToDevice));
            }
        }
        return caches(l, gp, err);
    }
    bool pick_starts(Gpu& gp, int maxk, std::string& err) {
        std::vector<int> lo((size_t) kSub);
        for (int t = 0; t < kSub; ++t) lo[(size_t) t] = t * maxk;
        CK(cudaMemcpy(gp.plo, lo.data(), sizeof(int) * kSub, cudaMemcpyHostToDevice));
        CK(cudaMemset(gp.pslot, 0xff, sizeof(int) * (size_t) o.max_ctx));
        return true;
    }
    // (KV streaming) a layer's rows in host memory: pinned and mapped for every GPU, one buffer a layer
    bool kv_host_rows(Layer& l, std::string& err) {
        std::lock_guard<std::mutex> lk(kv_load_mu);
        if (kv_host.empty()) kv_host.assign((size_t) g.n_layer + 2, nullptr);
        uint16_t*& h = kv_host[(size_t) std::min(l.il, g.n_layer + 1)];
        const size_t b = (spill() ? (size_t) sp_res + (size_t) sp_m * sp_f : (size_t) o.max_ctx) * kv_rb();
        if (!h && cudaHostAlloc((void**) &h, b, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            h = nullptr;
            cudaGetLastError();
            char eb[256];
            std::snprintf(eb, sizeof eb, "KV streaming: no %.1f GB of pinned memory for layer %d's rows at a context of "
                          "%lld tokens (a smaller context, or 8-bit/4-bit rows: --kv q8|nvfp4|rq4)", b / 1e9, l.il,
                          (long long) o.max_ctx);
            err = eb;
            return false;
        }
        l.hrows = h;
        return true;
    }
    bool caches(Layer& l, Gpu& gp, std::string& err) {
        VPart vpart(l.mtp ? kVDrafter : kVKv);
        if (l.swa) {
            l.ring = ring;
            if (!gp.alloc(l.kv, (size_t) ring * kv_rb() / 2, err)) return false;
        } else if (kv_res() > 0) {
            l.ring = 0;
            l.res = kv_res();
            l.hi = 0;
            if (!gp.alloc(l.kv, (size_t) l.res * kv_rb() / 2, err) || !gp.alloc(l.tag, (size_t) l.res, err) ||
                !gp.alloc(l.pooled, (size_t) (o.max_ctx / g.ix_kpool + 1) * g.ix_dim * pool_b() / 4, err) ||
                !gp.alloc(l.ivg, (size_t) ring * 2 * g.ix_dim * pool_b() / 4, err) || !kv_spill_on_plan(err) ||
                !kv_host_rows(l, err) || (spill() && !spill_layer(l, gp, std::min(l.il, g.n_layer + 1), err)))
                return false;
            CK(cudaMemset(l.tag, 0xff, sizeof(int) * (size_t) l.res));
            CK(cudaMemset(l.pooled, 0, (size_t) (o.max_ctx / g.ix_kpool + 1) * g.ix_dim * pool_b()));
            {
                std::lock_guard<std::mutex> lk(kv_load_mu);
                if (!kv_said) {
                    kv_said = true;
                    int nix = 1;   // (the MTP block's rows with the trunk's indexed layers')
                    for (int il = 0; il < g.n_layer; ++il) nix += g.swa[(size_t) il] ? 0 : 1;
                    char sb[320];
                    std::snprintf(sb, sizeof sb, "INFO kv_streaming=on kv_resident=%d kv_host_gb=%.2f (the indexed layers' "
                                  "rows: the newest %d positions in VRAM, every position in pinned memory)", l.res,
                                  (double) nix * o.max_ctx * kv_rb() / 1e9, l.res);
                    info.push_back(sb);
                }
            }
        } else {
            l.ring = 0;
            if (l.grow_buf != nullptr) l.kv = (uint16_t*) l.grow_buf;   // (HY4_KV_GROW: load_layer's allocation)
            if ((l.grow_buf == nullptr && !gp.alloc(l.kv, (size_t) o.max_ctx * kv_rb() / 2, err)) ||
                !gp.alloc(l.pooled, (size_t) (o.max_ctx / g.ix_kpool + 1) * g.ix_dim * pool_b() / 4, err) ||
                !gp.alloc(l.ivg, (size_t) ring * 2 * g.ix_dim * pool_b() / 4, err))
                return false;
            CK(cudaMemset(l.pooled, 0, (size_t) (o.max_ctx / g.ix_kpool + 1) * g.ix_dim * pool_b()));
        }
        return true;
    }
    // Peer GPU's expert-only layer for helper split: holds cold experts (or all blobs when hs_peer_all=true).
    bool load_hs_layer(Layer& pl, const Layer* ll, std::string& err) {
        VPart vpool(kVPool);
        Gpu& gp = G[(size_t) pl.gpu];
        CK(cudaSetDevice(gp.dev));
        const int il = pl.il, lat = g.n_lat, ff = g.n_ff_exp;
        const std::string p = "blk." + std::to_string(il) + ".";
        pl.dense = false;
        pl.mtp = false;
        pl.tpm = -1;
        pl.ffe = ff;
        const Tensor *tg = need(p + "ffn_gate_exps.weight", err),
                     *tu = tg ? need(p + "ffn_up_exps.weight", err) : nullptr,
                     *td = tu ? need(p + "ffn_down_exps.weight", err) : nullptr;
        if (!td) return false;
        pl.tg = type_id(tg->type);
        pl.td = type_id(td->type);
        const size_t gb = iq::row_bytes(pl.tg, lat) * (size_t) ff, db = iq::row_bytes(pl.td, ff) * (size_t) lat;
        auto al = [](size_t b) { return (b + 255) / 256 * 256; };
        pl.tr[0] = 0;
        pl.tr[1] = al(gb);
        pl.tr[2] = 2 * al(gb);
        pl.blob = al(2 * al(gb) + db);
        std::vector<int> list;
        pl.slot_of.assign((size_t) g.n_expert, -1);
        if (hs_host) {
            std::vector<int> cold;
            for (int e = 0; e < g.n_expert; ++e)
                if (!ll || ll->slot_of[(size_t) e] < 0) cold.push_back(e);
            if (hot.loaded && (size_t) (il + 1) * g.n_expert <= hot.score.size()) {
                const float* c = hot.score.data() + (size_t) il * g.n_expert;
                std::stable_sort(cold.begin(), cold.end(), [&](int a, int b) { return c[a] > c[b]; });
            } else if ((size_t) (il + 1) * g.n_expert <= prof_in.size()) {
                const uint32_t* c = prof_in.data() + (size_t) il * g.n_expert;
                std::stable_sort(cold.begin(), cold.end(), [&](int a, int b) { return c[a] > c[b]; });
            }
            const int cap = std::min((int) cold.size(), std::max(0, hs_peer_slots));
            list.assign(cold.begin(), cold.begin() + cap);
            for (int i = 0; i < cap; ++i) pl.slot_of[(size_t) list[(size_t) i]] = i;
        } else if (hs_peer_all) {
            list.resize((size_t) g.n_expert);
            for (int e = 0; e < g.n_expert; ++e) {
                list[(size_t) e] = e;
                pl.slot_of[(size_t) e] = (ll && ll->slot_of[(size_t) e] >= 0) ? -1 : e;
            }
        } else {
            for (int e = 0; e < g.n_expert; ++e)
                if (!ll || ll->slot_of[(size_t) e] < 0) {
                    pl.slot_of[(size_t) e] = (int) list.size();
                    list.push_back(e);
                }
        }
        pl.n_res = (int) list.size();
        if (!gp.alloc(pl.experts, pl.blob * (size_t) std::max(1, pl.n_res), err) ||
            !gp.alloc(pl.slot_d, (size_t) g.n_expert, err))
            return false;
        if (ll != nullptr) CK(cudaMemcpy(pl.slot_d, pl.slot_of.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice));
        const uint8_t *sg = pk.data(*tg), *su = pk.data(*tu), *sd = pk.data(*td);
        std::vector<uint8_t> host(pl.blob * 64);
        for (int s0 = 0; s0 < pl.n_res; s0 += 64) {
            const int ne = std::min(64, pl.n_res - s0);
            for (int i = 0; i < ne; ++i) {
                uint8_t* b = host.data() + (size_t) i * pl.blob;
                const size_t e = (size_t) list[(size_t) (s0 + i)];
                std::memcpy(b + pl.tr[0], sg + e * gb, gb);
                std::memcpy(b + pl.tr[1], su + e * gb, gb);
                std::memcpy(b + pl.tr[2], sd + e * db, db);
            }
            CK(cudaMemcpy(pl.experts + (size_t) s0 * pl.blob, host.data(), pl.blob * (size_t) ne,
                          cudaMemcpyHostToDevice));
        }
        if (hs_host) {   // (host-backed helper split: the pinned copy's source is the layer's expert views)
            if (!pl.cex.init(pl.tg, pl.td, lat, ff, err)) return false;
            pl.cex.gate = sg;
            pl.cex.up = su;
            pl.cex.down = sd;
            pl.cex.limit = g.limit[(size_t) il];
        }
        return true;
    }

    // Allocate coherent mapped host mailbox & persistent worker thread for helper split.
    bool hs_setup(std::string& err) {
        const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
        const size_t tok_elems = (size_t) g.n_layer * (size_t) W * (size_t) (g.n_lat + 32);
        const size_t p_elems = (size_t) Tc * (size_t) (g.n_lat + 32);
        const size_t y_elems = (size_t) Tc * (size_t) g.n_lat;
        CK(cudaHostAlloc(&hs_req_tok, sizeof(float) * tok_elems, fl));
        CK(cudaHostAlloc(&hs_req_p, sizeof(float) * p_elems, fl));
        CK(cudaHostAlloc(&hs_y, sizeof(float) * y_elems, fl));
        CK(cudaHostAlloc(&hs_freq, sizeof(unsigned) * kLine, fl));
        CK(cudaHostAlloc(&hs_fack, sizeof(unsigned) * kLine, fl));
        std::memset(hs_freq, 0, sizeof(unsigned) * kLine);
        std::memset(hs_fack, 0, sizeof(unsigned) * kLine);
        hs_seq = 0;
        hs_blob = 0;
        for (int il = g.n_dense_lead; il < g.n_layer; ++il) hs_blob = std::max(hs_blob, L[(size_t) il].blob);
        if (hot.on && hs_blob > 0) CK(cudaMallocHost(&hs_swap, hs_blob * 32));
        hs_crew = std::make_unique<Crew>(1, 0.025);
        if (hs_host && hs_stage_static_env()) {
            const size_t ne = (size_t) g.n_expert;
            const size_t nl = (size_t) g.n_layer;
            CK(cudaHostAlloc(&hs_meta_src_h, sizeof(unsigned long long) * nl * ne, cudaHostAllocPortable));
            CK(cudaHostAlloc(&hs_meta_dst_h, sizeof(unsigned long long) * nl * ne, cudaHostAllocPortable));
            CK(cudaHostAlloc(&hs_meta_map_h, sizeof(int) * nl * ne, cudaHostAllocPortable));
            CK(cudaHostAlloc(&hs_meta_nf_h, sizeof(unsigned) * nl, cudaHostAllocPortable));
            std::memset(hs_meta_map_h, 0xff, sizeof(int) * nl * ne);
            Gpu& pg = G[(size_t) hs_peer];
            CK(cudaSetDevice(pg.dev));
            if (!pg.alloc(hs_meta_src_d, nl * ne, err) || !pg.alloc(hs_meta_dst_d, nl * ne, err) ||
                !pg.alloc(hs_meta_map_d, nl * ne, err) || !pg.alloc(hs_meta_nf_d, nl, err))
                return false;
            CK(cudaEventCreateWithFlags(&hs_stage_fetch_ev, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&hs_stage_done, cudaEventDisableTiming));
        }
        if (hs_prof && g.n_layer <= 44) {
            CK(cudaSetDevice(G[(size_t) hs_lead].dev));
            for (int i = 0; i < g.n_layer; ++i)
                for (int k = 0; k < 6; ++k) CK(cudaEventCreate(&hs_ev[i][k]));
            CK(cudaEventCreate(&hs_ev_end));
            CK(cudaSetDevice(G[(size_t) hs_peer].dev));
            for (int i = 0; i < g.n_layer; ++i)
                for (int k = 0; k < 3; ++k) CK(cudaEventCreate(&hs_pev[i][k]));
        }
        return true;
    }

    // A helper's layer: its unit's slices of the routed experts, nothing else
    bool helper_layer(Layer& l, int unit, int w, std::string& err) {
        VPart vpart(kVPool);
        Gpu& gp = G[(size_t) l.gpu];
        CK(cudaSetDevice(gp.dev));
        const std::string p = "blk." + std::to_string(l.il) + ".";
        const Tensor *tg = need(p + "ffn_gate_exps.weight", err), *tu = tg ? need(p + "ffn_up_exps.weight", err) : nullptr,
                     *td = tu ? need(p + "ffn_down_exps.weight", err) : nullptr;
        if (!td) return false;
        l.tg = type_id(tg->type);
        l.td = type_id(td->type);
        l.tpm = unit;
        if (!iq::expert_supported(l.tg) || type_id(tu->type) != l.tg || !iq::expert_supported(l.td)) {
            err = p + ": routed experts the helper's kernels do not take";
            return false;
        }
        if (model_sum && !mat(gp, p + "ffn_routed_up.weight", l.rup, err, g.n_lat, g.n_embd)) return false;
        return expert_slices(l, gp, err, unit, U, pk.data(*tg), pk.data(*tu), pk.data(*td), w);
    }
    // A tensor-parallel member's slices of the layer's routed experts: block j of expert e's width (a block of the down
    // matrix's type, its gate / up rows and down columns) is member (e B + j) % N's (B blocks an expert), so an expert's
    // blocks go round the members and a member holds c(e) of them - ceil(B / N) at most; its slice of e is those blocks
    // side by side, zero blocks after them up to ceil(B / N) (a zero row adds nothing), an expert of none of its blocks
    // left out (slot -1).  The SwiGLU is a value's own, so the slices' sums are the expert's.
    // (units [m, m + w): a helper's several units in one slice - its blocks of each expert side by side)
    // (unsplit experts, unsplit_experts(): every block of expert e is unit tp_own's, the others' slot -1 for it)
    bool expert_slices(Layer& l, Gpu& gp, std::string& err, int m, int N, const uint8_t* sg, const uint8_t* su,
                       const uint8_t* sd, int w = 1) {
        VPart vpart(kVPool);
        const int lat = g.n_lat, ff = g.n_ff_exp;
        const bool exact = tp_ex_bv > 0 && !unsplit_experts(l.il) && iq::block_values(l.td) == tp_ex_bv;
        const int bv = exact ? tp_ex_bv : std::max(iq::block_values(l.td), 64), B = ff / bv;
        const size_t rg = iq::row_bytes(l.tg, lat), gb = rg * (size_t) ff;      // (a gate / up row, an expert's)
        const size_t bd = iq::row_bytes(l.td, bv), rd = iq::row_bytes(l.td, ff), db = rd * (size_t) lat;
        auto al = [](size_t b) { return (b + 255) / 256 * 256; };
        std::vector<std::vector<int>> mine((size_t) g.n_expert);
        const int* own = unsplit_experts(l.il) ? tp_own.data() + (size_t) l.il * g.n_expert : nullptr;
        int cmax = 0;
        if (exact) {
            int b0 = 0, bn = 0;
            if (m < tp) {
                b0 = (size_t) m < tp_ex_mb0.size() ? tp_ex_mb0[(size_t) m] : m * tp_ex_bm;
                bn = (size_t) m < tp_ex_bm_m.size() ? tp_ex_bm_m[(size_t) m] : tp_ex_bm;
            } else {
                for (size_t hi = 0; hi < hel.size(); ++hi)
                    if (hel[hi].unit0 == m) {
                        b0 = tp_ex_b0[hi];
                        bn = tp_ex_bh[hi];
                        break;
                    }
            }
            for (int e = 0; e < g.n_expert; ++e) {
                mine[(size_t) e].reserve((size_t) bn);
                for (int j = 0; j < bn; ++j) mine[(size_t) e].push_back(b0 + j);
            }
            cmax = bn;
        } else {
            for (int e = 0; e < g.n_expert; ++e) {
                for (int j = 0; j < B; ++j) {
                    const int u = own ? own[e] : (int) (((int64_t) e * B + j) % N);
                    if (u >= m && u < m + w) mine[(size_t) e].push_back(j);
                }
                cmax = std::max(cmax, (int) mine[(size_t) e].size());
            }
        }
        cmax = std::max(cmax, 1);
        const size_t sgb = rg * (size_t) cmax * bv, sdb = bd * (size_t) cmax * lat;   // (a slice's gate, its down)
        l.ffe = cmax * bv;
        l.tr[0] = 0;
        l.tr[1] = al(sgb);
        l.tr[2] = 2 * al(sgb);
        l.blob = al(2 * al(sgb) + sdb);
        l.slot_of.assign((size_t) g.n_expert, -1);
        l.n_res = 0;
        for (int e = 0; e < g.n_expert; ++e)
            if (!mine[(size_t) e].empty()) l.slot_of[(size_t) e] = l.n_res++;
        if (!gp.alloc(l.experts, l.blob * (size_t) std::max(1, l.n_res), err) || !gp.alloc(l.slot_d, (size_t) g.n_expert, err))
            return false;
        CK(cudaMemcpy(l.slot_d, l.slot_of.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice));
        std::vector<uint8_t> host(l.blob * 64);
        int s0 = 0;
        std::vector<int> batch;
        auto flush = [&]() -> bool {
            if (batch.empty()) return true;
            CK(cudaMemcpy(l.experts + (size_t) s0 * l.blob, host.data(), l.blob * batch.size(), cudaMemcpyHostToDevice));
            s0 += (int) batch.size();
            batch.clear();
            return true;
        };
        for (int e = 0; e < g.n_expert; ++e) {
            if (l.slot_of[(size_t) e] < 0) continue;
            uint8_t* b = host.data() + batch.size() * l.blob;
            std::memset(b, 0, l.blob);
            const auto& js = mine[(size_t) e];
            for (size_t c = 0; c < js.size(); ++c) {
                const size_t j = (size_t) js[c];
                // gate / up: the block's bv rows; down: each of its lat rows' block j
                std::memcpy(b + l.tr[0] + c * bv * rg, sg + (size_t) e * gb + j * bv * rg, bv * rg);
                std::memcpy(b + l.tr[1] + c * bv * rg, su + (size_t) e * gb + j * bv * rg, bv * rg);
                for (int r = 0; r < lat; ++r)
                    std::memcpy(b + l.tr[2] + (size_t) r * cmax * bd + c * bd, sd + (size_t) e * db + (size_t) r * rd + j * bd,
                                bd);
            }
            batch.push_back(e);
            if (batch.size() == 64 && !flush()) return false;
        }
        if (own && m < tp && w == 1) {   // (the experts no member holds: member 0's CPU lane's, each member's share)
            bool any = false;
            for (int e = 0; e < g.n_expert; ++e) any |= own[e] < 0;
            if (any) {
                l.stream_e.assign((size_t) g.n_expert, 0);
                for (int e = 0; e < g.n_expert; ++e) l.stream_e[(size_t) e] = own[e] == -1 - m;
                if (m == 0) {
                    l.lane_e.assign((size_t) g.n_expert, 0);
                    for (int e = 0; e < g.n_expert; ++e) l.lane_e[(size_t) e] = own[e] < 0;
                }
                if (!l.cex.init(l.tg, l.td, lat, ff, err)) {
                    err = "blk." + std::to_string(l.il) + ": the CPU lane does not take these experts: " + err;
                    return false;
                }
                l.cex.gate = sg;
                l.cex.up = su;
                l.cex.down = sd;
                l.cex.limit = g.limit[(size_t) l.il];
            }
        }
        return flush();
    }

    // scratch()'s buffers carved for windows of up to T rows from the arena's start, in the order they always were:
    // assign false - the bytes alone; true - gp's pointers set.  T = Tc with the staging slots is the load's carve (the
    // same buffers at the same addresses as before); HY4_LEND carves fewer rows (the decode carve: W rows, no staging
    // slots).  The positions (pos / lo / nk) keep Tc rows a part in every carve, so every Tc-strided upload of h_pos fits
    size_t carve(Gpu& gp, size_t T, size_t stage_b, bool assign) {
        const size_t E = (size_t) g.n_embd, hc = (size_t) g.hc, H = (size_t) gp.sH, maxk = (size_t) g.ix_top_k + g.ix_kpool;
        const size_t lat = (size_t) g.n_lat, ff = (size_t) (gp.sFF ? gp.sFF : g.n_ff), ffe = (size_t) g.n_ff_exp,
                     Tp = (size_t) Tc;
        const size_t egc = (size_t) std::max(1, pk.eg.cols()) * std::max(1, pk.eg.head_dim);
        const size_t qk = std::max({H * (size_t) g.v_mla, ff, H * (size_t) g.kv_lora, (size_t) g.q_lora, egc, E});
        const size_t npool = (size_t) (o.max_ctx / g.ix_kpool + 1);
        const size_t att = dense_att_values(kSub, H, (size_t) g.n_swa, (size_t) dense_max);
        // (the attention's, the Engram's and the lead layer's dense FFN's rows: ta() in the load's carve)
        const size_t A = attn_sub > 0 && (size_t) attn_sub < T ? (size_t) attn_sub : T;
        // every buffer a whole number of 256 bytes, as cudaMalloc gave them one by one
        size_t at = 0;
        auto take = [&](auto*& p, size_t n) {
            const size_t b = (std::max<size_t>(n * sizeof(*p), 256) + 255) & ~(size_t) 255;
            if (assign) p = (std::remove_reference_t<decltype(p)>) (void*) (gp.arena + at);
            at += b;
            return true;
        };
        (void) (take(gp.x, T * hc * E) && take(gp.cur, T * E) && take(gp.post, T * hc) &&
               take(gp.xa, A * E) && take(gp.qa, A * g.q_lora) && take(gp.qr, A * g.q_lora) &&
               take(gp.q, A * H * g.k_mla) && take(gp.qcat, A * H * g.kv_row()) &&
               take(gp.kvr, A * g.kv_row()) && take(gp.o, A * H * g.kv_lora) &&
               take(gp.ob, A * H * g.v_mla) && take(gp.g, A * H * g.v_mla) &&
               take(gp.y, T * E) && take(gp.xf, T * E) && take(gp.gu, std::max(A * ff, T * ffe) * 2) &&
               take(gp.hd, std::max(A * ff, T * ffe)) && take(gp.rl, T * g.n_expert) && take(gp.rw, T * 16) &&
               take(gp.ids, T * 16) && take(gp.lat, T * lat) && take(gp.latout, T * (lat + (gp.sFF ? E : 0))) &&
               take(gp.xq, W * qk) && take(gp.xd, W * qk / 32) &&
               take(gp.xq4, W * E) && take(gp.xd4, W * E / 32) &&
               take(gp.x2q, 2 * W * lat) && take(gp.x2d, 2 * W * lat / 32) &&
               take(gp.eh, 16 * W * ffe) && take(gp.ehq, 16 * W * ffe) &&
               take(gp.ehd, 16 * W * ffe / 32) && take(gp.part, 16 * W * lat) &&
               take(gp.grp_ptr, 16 * W + 1) && take(gp.plan, 16) &&
               take(gp.grp_start, 16 * W + 2) && take(gp.grp_ent, 16 * W) &&
               take(gp.n_groups, 1) &&
               take(gp.ws, k::attn_ws_floats(kSub, (int) H, g.kv_lora, (int) maxk)) &&
               take(gp.pos, 3 * Tp) && take(gp.keys, A * maxk) && take(gp.knk, A) &&
               take(gp.iq, A * g.ix_heads * g.ix_dim) && take(gp.ik, A * g.ix_dim) &&
               take(gp.ivt, A * 2 * g.ix_dim) && take(gp.wt, A * g.ix_heads) &&
               take(gp.score, (size_t) kSub * npool) && take(gp.eg_rows, A * egc * eg_elem_bytes()) &&
               take(gp.eg_valid, A) && take(gp.eg_r, A * egc) &&
               (eg_scale == nullptr || take(gp.eg_sc, A * (size_t) std::max(1, pk.eg.cols()))) &&
               take(gp.eg_kvo, A * (hc + 1) * E) && take(gp.hcur, T * E) &&
               take(gp.xh16, std::max(A * qk, T * std::max({E, lat, ffe}))) && take(gp.wband, kBand) &&
               take(gp.sh16, 16 * T * ffe) && (A >= T || take(gp.wcache, wcache_n())) &&
               take(gp.sy, 16 * T * lat) && take(gp.cpo, T * lat) && take(gp.bounds, 1025) &&
               take(gp.pf_tiles, 16 * T / 32 + 1024) && take(gp.stok, 16 * T) &&
               take(gp.srow, 16 * T) && take(gp.sS, att) && take(gp.sP, att) &&
               take(gp.dmask, (size_t) kSub * dense_max) &&
               take(gp.kbuf, deq_rows() * g.kv_row()) &&
               (!lat16_on || take(gp.lat16, T * lat)) &&
               (stage_b == 0 || take(gp.stage, stage_b)));
        if (assign) {
            gp.sS_n = att;
            gp.lo = gp.pos + Tp;
            gp.nk = gp.pos + 2 * Tp;
            gp.cT = T;
            if (A >= T) gp.wcache = nullptr;   // (none in this carve: no sub-chunk reads it)
        }
        return at;
    }
    // (only_bytes: nothing allocated - what the buffers come to for this GPU's sH / sFF.  stage_b: the GPU's staging
    //  slots for a prompt's streamed experts, at the allocation's end - a pass's copy, idle between prompts as the rest)
    bool scratch(Gpu& gp, std::string& err, size_t* only_bytes = nullptr, size_t stage_b = 0) {
        VPart vpart(kVPrompt);
        if (!only_bytes) CK(cudaSetDevice(gp.dev));
        const size_t maxk = (size_t) g.ix_top_k + g.ix_kpool;
        const bool use_blas = !only_bytes && k::hip_blas_ok();
        if (use_blas && (cublasCreate(&gp.blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(gp.blas, gp.s) != CUBLAS_STATUS_SUCCESS)) {
            err = "GPU " + std::to_string(gp.dev) + ": cuBLAS did not start";
            return false;
        }
        // (the second stream: only for a GPU's own scratch - not for a size-only pass, arena_bytes' stand-in GPU)
        gp.ixf = !only_bytes && (hs_on ? ix_fork == 1 : fork_wanted(gp.dev, ix_fork));
        gp.atf = !only_bytes && (hs_on ? attn_fork == 1 : fork_wanted(gp.dev, attn_fork));
        if (!only_bytes && !gp.s4 && (gp.ixf || gp.atf)) {
            CK(cudaStreamCreateWithFlags(&gp.s4, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&gp.evf, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&gp.evj, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&gp.evf2, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&gp.evg, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&gp.eve, cudaEventDisableTiming));
        }
        if (!only_bytes && !gp.s5 && pf_mode != 0) {
            CK(cudaStreamCreateWithFlags(&gp.s5, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&gp.evp, cudaEventDisableTiming));
            void* sink = nullptr;
            CK(cudaMalloc(&sink, 256));
            gp.allocs.push_back(sink);
            gp.pf_sink = (unsigned*) sink;
        }
        gp.wband_n = kBand;
        // every buffer a whole number of 256 bytes, as cudaMalloc gave them one by one: the first carve sums them, the
        // second carves the one allocation in the same order
        // (the head GPU's: what its buffers lack of the largest picture's room - the plan's vis_keep - at their end)
        const size_t pad_b = !only_bytes && vis_lend_on && !G.empty() && &gp == &G[(size_t) head_gpu] ? (size_t) vis_keep : 0;
        const size_t at = carve(gp, (size_t) Tc, stage_b, false);
        if (only_bytes) {
            *only_bytes = at;
            return true;
        }
        if (!gp.alloc(gp.arena, at + pad_b, err)) return false;
        gp.arena_b = at + pad_b;
        k::hc_reserve(Tc);   // (the hyper-connections' buffers for a chunk's rows: never grown inside a forward)
        if (!abl_dir.empty()) {
            if (!gp.alloc(gp.abl_r, abl_dir.size(), err)) return false;
            CK(cudaMemcpy(gp.abl_r, abl_dir.data(), abl_dir.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        carve(gp, (size_t) Tc, stage_b, true);
        gp.full_b = at;
        gp.stage_b = stage_b;
        // (KV streaming: the picked rows' buffer, its starts and the union's slot table - their own allocations, out
        //  of the arena a picture borrows: the starts and the slot table (all -1) must outlive a picture)
        if (kv_res() > 0 && !(gp.alloc(gp.kpick, (size_t) kSub * maxk * kv_rb() / 2, err) &&
                              gp.alloc(gp.plo, (size_t) kSub, err) && gp.alloc(gp.pslot, (size_t) o.max_ctx, err) &&
                              gp.alloc(gp.pcount, 1, err) && gp.alloc(gp.plist, (size_t) kSub * maxk, err) &&
                              gp.alloc(gp.pkeys, (size_t) kSub * maxk, err) && pick_starts(gp, (int) maxk, err)))
            return false;
        return true;
    }

    // the room of the largest picture of `n` patches
    double vis_room_of(long long n) const {
        VisionGeo vg = vgeo;
        vg.max_pixels = (int) (n * vgeo.patch * vgeo.patch);
        return (double) Vision::room_for(vg);
    }

    // A picture's rows: the tower works in the head GPU's scratch, idle now (a queued MTP pass settled, the GPU's
    // stream drained) - where the picture's room fits in it; the bytes it used are zeroed after, so the next forward
    // finds the scratch the same whatever the picture was.  Else (HY4_VISION_LEND=0)
    // the encode allocates the room from the VRAM the plan kept free and frees it.
    bool vis_encode(const uint8_t* rgb, int width, int height, std::vector<float>& rows, std::string& err) {
        Gpu& hg = G[(size_t) head_gpu];
        uint8_t* room = nullptr;
        size_t cap = 0;
        if (vis_lend_on && hg.arena && vis->device() == hg.dev && vis->room_of(width, height) <= hg.arena_b) {
            mtp_settle();
            CK(cudaSetDevice(hg.dev));
            CK(cudaStreamSynchronize(hg.s));
            room = hg.arena;
            cap = hg.arena_b;
            // (HY4_LEND: the experts lent the arena out of the maps first, the records below the picture's room freed -
            //  the tower gets that room alone; the GPU stays suspended until the next forward takes the carve it needs)
            if (lend_gpu(head_gpu)) {
                cap = vis->room_of(width, height);
                if (!lend_picture(cap, err)) return false;
                CK(cudaSetDevice(hg.dev));
            }
        }
        const bool ok = vis->encode(rgb, width, height, rows, err, room, cap);
        if (vis->last_lent()) {
            ++vis_lent_n;
            CK(cudaSetDevice(hg.dev));
            CK(cudaMemsetAsync(hg.arena, 0, std::min(vis->last_bytes(), hg.arena_b), hg.s));
            CK(cudaStreamSynchronize(hg.s));
        } else if (ok) {
            ++vis_own_n;
        }
        return ok;
    }

    // scratch()'s bytes for a GPU that takes the most heads `sH` and the widest FFN `sFF` (0: the model's) of a layer
    size_t arena_bytes(int sH = 64, int sFF = 0) {
        Gpu t;
        t.sH = sH;
        t.sFF = sFF;
        size_t n = 0;
        std::string e;
        scratch(t, e, &n);
        return n;
    }

    bool load(const Options& opt, std::string& err) {
        const double t0 = now_s();
        o = opt;
        // (PR2) set the conversation count BEFORE plan(): every cache/ring byte formula scales by
        // cache_copies() = n_seq_ (N=1 -> 1), so expert placement must reserve all N cache sets here.
        n_seq_ = std::max(1, o.parallel);
        if (n_seq_ > 1) {   // (PR2) --parallel N: features that are single-conversation today are refused, not half-shared
            if (o.tp > 1) {
                err = "--parallel N: tensor parallel is not supported with multiple conversations (--tp 0)";
                return false;
            }
            if (o.tp < 0) o.tp = 0;   // (--parallel: the layers split over the GPUs; tensor parallel is not tried)
            if (o.snap_every > 0) {
                err = "--parallel N: --snap-every (restore points) is not supported with multiple conversations";
                return false;
            }
            if (o.kv_spill > 0) {
                err = "--parallel N: --kv-spill is not supported with multiple conversations";
                return false;
            }
            const char* fv = std::getenv("HY4_FETCH");
            const bool f_off = o.gpu_fetch.empty() || o.gpu_fetch == "0" || o.gpu_fetch == "off";
            if (!f_off || (fv && *fv && std::strcmp(fv, "0") != 0 && std::strcmp(fv, "off") != 0)) {
                err = "--parallel N: --gpu-fetch / HY4_FETCH is not supported with multiple conversations";
                return false;
            }
            const char* kg = std::getenv("HY4_KV_GROW");
            if (kg && *kg && std::atoi(kg) != 0) {
                err = "--parallel N: HY4_KV_GROW is not supported with multiple conversations";
                return false;
            }
        }
        if (o.trial) {   // (a drafting trial's load: nothing written)
            o.room_report = false;
            o.profile_out.clear();
        }
        if (o.mtp && o.dfly2) {
            err = "--mtp and --dfly2: one drafter at a time (the MTP block, or the DFly2 drafter)";
            return false;
        }
        if (!pk.load(o.pack, err)) return false;
        {   // (AMD: the prompt GEMMs' measured kernels - the pack's lt-picks.txt, or HY4_LT_STORE's file; empty: none kept)
            const char* ls = std::getenv("HY4_LT_STORE");
            lt::set_store(ls != nullptr ? ls : (o.pack + "/lt-picks.txt").c_str(), "HY4_LT_STORE");
        }
        g = pk.g;
        if (!o.ablate.empty()) {
            float sc = o.ablate_scale;
            std::string what;
            if (!mm3::ablate::load(o.ablate, o.ablate_layer, g.n_embd, sc, abl_dir, what, err, "maya-hy4"))
                return false;
            abl_scale = sc;
            abl_on.assign((size_t) n_seq_, o.ablate_default ? 1 : 0);
            info.push_back("INFO " + what);
        }
        if (o.max_ctx <= 0 || o.max_ctx > g.context) o.max_ctx = g.context;
        o.max_ctx = (o.max_ctx + g.ix_kpool - 1) / g.ix_kpool * g.ix_kpool;
        if (o.kv_streaming < 0) {
            kv_auto_n = o.kv_resident > 0 ? o.kv_resident : 32768;
            o.kv_resident = 0;
        } else if (o.kv_streaming == 0) {
            o.kv_resident = 0;
        } else if (o.kv_resident <= 0) {
            o.kv_resident = 32768;
        }
        // (HY4_RING_SLACK=N: a ring's positions beyond its window - tests: a small ring, rewinds past it at small sizes)
        if (const char* e = std::getenv("HY4_RING_SLACK"))
            if (*e) o.ring_slack = std::max(0, std::atoi(e));
        auto set_chunk = [&](int c) {
            kv_auto_reset();
            Tc = std::max(W, c);
            ring = (int) std::min<int64_t>(o.max_ctx, (int64_t) g.n_swa + std::max(o.ring_slack, Tc));
        };
        const bool chunk_auto = o.prefill_chunk <= 0;
        set_chunk(chunk_auto ? kChunkBase : o.prefill_chunk);
        if (o.kv < -1 || o.kv > 3) {
            err = "--kv: auto, f16, q8, nvfp4 or rq4";
            return false;
        }
        kv_fmt = kv_fmt_of(o.kv);
        if (kv_fmt != kv::KvFmt::F16 && (g.kv_lora % 32 || g.kv_lora != 512 || g.rope != 64)) {
            err = std::string("--kv ") + kv::fmt_name(kv_fmt) + ": a latent row of " + std::to_string(g.kv_lora) +
                  " + " + std::to_string(g.rope) + " values (the quantized rows take 512 + 64)";
            return false;
        }
        // the vision tower's geometry (its room is planned on the main GPU; it loads after the model)
        if (o.vision && Vision::in_pack(pk)) {
            std::string verr;
            if (Vision::geometry(pk, vgeo, verr)) {
                vis_room = (double) Vision::room_for(vgeo);
                // an image token's position has no n-gram (Engram's reference masks it, and a later token's history
                // pads it): its id maps to none
                if (pk.eg.modules > 0 && vgeo.image_token < pk.eg.vocab) {
                    vis_tok = vgeo.image_token;
                    vis_tok_map = pk.eg.token_map[(size_t) vis_tok];
                    pk.eg.token_map[(size_t) vis_tok] = -1;
                }
            } else if (!o.vision_auto) {
                err = verr;
                return false;
            } else {
                info.push_back("NOTE vision off: " + verr + " - text only");
                o.vision = false;
            }
        } else if (o.vision && !o.vision_auto) {
            err = "--vision on: the pack has no vision tower (pack the model again with its mmproj file: "
                  "tools/hy4/pack_gguf.py)";
            return false;
        } else {
            o.vision = false;
        }
        {
            // The plan, tried more than once: each try is the whole plan against the same readings of the VRAM, from
            // the state before it.
            // --chunk auto (no --chunk): the largest of kChunks whose plan keeps what the plan at kChunkBase comes to -
            // the layout, the cache's rows, the pictures (hy4_plan.hpp's chunk_pick).
            // Then the dense prompt path's span (dense_max, above): the largest of kDense whose plan keeps what the
            // plan at kDenseBase comes to with that chunk (dense_pick) - so the span costs no chunk, no picture, no
            // layout, not the output head's rows over the members, no routed expert its place in VRAM (so a card that holds a part of the experts keeps kDenseBase,
            // its decoding and its answers as they were), and never a start.
            const VisionGeo vgeo0 = vgeo;
            const double room0 = vis_room;
            const bool vision0 = o.vision;
            const size_t info0 = info.size();
            auto again = [&](int c, int d) {
                tp = 0;
                hs_on = false;
                hs_lead = hs_peer = -1;
                hs_peer_all = false;
                hs_host = false;
                hs_peer_slots = 0;
                HSL.clear();
                mtp_own = false;
                head_tp = false;
                mem.clear();
                hel.clear();
                TL.clear();
                L.clear();
                for (Gpu& gp : G) {
                    gp.sH = 64;
                    gp.sFF = 0;
                }
                kv_fmt = kv_fmt_of(o.kv);
                vgeo = vgeo0;
                vis_room = room0;
                o.vision = vision0;
                if (vision0 && vis_tok >= 0) pk.eg.token_map[(size_t) vis_tok] = -1;
                info.resize(info0);
                dense_max = d;
                set_chunk(c);
            };
            auto plan_at = [&](int ch, int d) {
                again(ch, d);
                std::string e;
                ChunkTry t;
                t.ok = plan(e);
                t.tp = hs_on ? -2 : tp;
                t.q8 = kv_8bit();
                t.fmt = kv_fmt;
                t.vision = o.vision;
                t.pixels = o.vision ? vgeo.max_pixels : 0;
                t.own = mtp_own;
                t.head = head_tp;
                t.lane = !tp_cap.empty();
                for (const Layer& l : L) t.res += l.n_res;   // (the layer split's)
                if (tp > 1) {   // (tensor parallel: all of them, or what the members' room comes to)
                    long long held = g.n_expert;
                    if (!tp_cap.empty()) {
                        held = 0;
                        for (int c : tp_cap) held += c;
                    }
                    t.res = std::min<long long>(held, g.n_expert) * (g.n_layer - g.n_dense_lead);
                }
                return t;
            };
            int c = 0;
            const char* de = std::getenv("HY4_DENSE_MAX");
            // the whole choice - the chunk, then the span - into c and the plan's state (false: its error in e)
            auto choose = [&](std::string& e) -> bool {
                c = !chunk_auto ? o.prefill_chunk
                                : chunk_pick([&](int ch) { return plan_at(ch, kDenseBase); }, kChunks, kChunkBase);
                again(c, kDenseBase);
                if (!plan(e)) return false;   // (the start as it was before the span: its own error)
                // the spans tried: kDense on GPUs with tensor cores (compute capability 7.0 and later: on the others
                // the F16 products of a longer span were not measured against the gathering kernel), or HY4_DENSE_MAX's
                std::vector<int> spans;
                bool tensor_cores = !G.empty();
                for (Gpu& gp : G) {
                    cudaDeviceProp pi{};
                    CK(cudaGetDeviceProperties(&pi, gp.dev));
                    tensor_cores = tensor_cores && pi.major >= 7;
                }
#if defined(MAYA_USE_HIP)
                tensor_cores = false;   // (AMD: measured slower past kDenseBase on a 16K prompt - the span stays)
#endif
                ix_gemm = tensor_cores ? 16 : 0;
                if (const char* ie = std::getenv("HY4_IX_GEMM")) {
                    const int m = std::atoi(ie);
                    ix_gemm = m == 16 || m == 32 ? m : 0;
                }
                if (const char* ie = std::getenv("HY4_IX_GEMM_FROM")) ix_gemm_from = std::max(0, std::atoi(ie));
                sparse_attn = tensor_cores;
                if (const char* se = std::getenv("HY4_SPARSE")) sparse_attn = std::atoi(se) != 0;
                if (const char* se = std::getenv("HY4_SPARSE_SUB")) sparse_sub = std::max(8, std::min(kSub, std::atoi(se)));
                if (const char* se = std::getenv("HY4_SPARSE_FRAC")) sparse_frac = std::max(0, std::min(100, std::atoi(se)));
#if defined(MAYA_USE_HIP)
                ix_split = false;   // (AMD: not measured there)
#else
                ix_split = true;
#endif
                if (const char* se = std::getenv("HY4_IX_SPLIT")) ix_split = std::atoi(se) != 0;
                if (const char* se = std::getenv("HY4_IX_SPLIT_FROM")) ix_split_from = std::max(0, std::atoi(se));
                if (de) {
                    const int d = std::min(kDenseTop, std::atoi(de)) / 8 * 8;
                    if (d > kDenseBase) spans.push_back(d);
                } else if (tensor_cores) {
                    spans.assign(std::begin(kDense), std::end(kDense));
                }
                if (!spans.empty()) {
                    // (HY4_DENSE_MAX names a span: taken where the plan holds it, at the price of experts too)
                    const int d = dense_pick([&](int dd) {
                        ChunkTry t = plan_at(c, dd);
                        if (de) t.res = 0;
                        return t;
                    }, spans, kDenseBase);
                    again(c, d);
                    if (!plan(e)) return false;
                }
                return true;
            };
            // The drafter this start loads - the MTP block (--mtp) or the DFly2 drafter (--dfly2): its room alone is
            // counted in the plan, and none without a drafter - so a start without drafting gives every byte to the
            // routed experts, and a pack with both drafters keeps room for the one it runs (--drafting auto / on: the
            // one this PC measured fastest, or none - hy4_main.cpp).  Within a start the plan holds with the drafts on
            // and off (a request's spec=0|1), so the two give the same answers (the drafts are checked token by token:
            // a verify window's rows are the one-token pass's bits); a start with another drafter, or none, plans
            // otherwise and may word an answer differently.  The prompt chunk an auto start takes is the one beside the
            // drafter's room (the block's 3.95 GB is more than a step of the chunk's buffers: leaving it out for a
            // chunk would take drafting from every card that holds it only beside a smaller chunk), and so is the dense
            // prompt span (dense_max): like the chunk it moves no pick, only the order of a long prompt's attention
            // sums, and leaving the drafter out for it took drafting from tensor parallel on 16 GB members at 256K
            // (24576 positions without the MTP block's room, 16384 with it: decode 92 -> 200 tok/s on short code) -
            // the start says the span it would take without.  Where counting the drafter changes more than that and
            // the experts' places - the cache's rows (F16 or 8-bit), the pictures' size, KV streaming, the GPUs'
            // layout, or whether the start fits - its room is not counted and it is not loaded: with its drafts the
            // answers would differ from without (an 8 GB card at 8K: the DFly2 drafter's 0.7 GB put the cache in 8-bit
            // rows; the MTP block's 3.95 GB did so on larger cards).  The MTP block on any layout; the DFly2 drafter on
            // one GPU (its layout), or where --dfly2 asks on more (as before)
            struct Sum {
                bool ok;
                int tp, chunk, span;
                bool q8, vision, head, own;
                long long pixels, kvres;
                kv::KvFmt fmt;
                // (not the MTP pass's own scratch under tensor parallel: a part of the block's room, it moves no
                //  part of the trunk; not the auto chunk nor the dense span: the ones beside the drafter's room - the
                //  span is said, span_free below)
                bool same(const Sum& b) const {
                    return ok == b.ok && tp == b.tp && q8 == b.q8 && fmt == b.fmt &&
                           vision == b.vision && head == b.head && pixels == b.pixels && kvres == b.kvres;
                }
            };
            auto sum = [&](bool ok) {   // (the span as far as the context reaches: beyond it no prompt reads)
                return Sum{ok, hs_on ? -2 : tp, c, (int) std::min<int64_t>(dense_max, (int64_t) o.max_ctx), kv_8bit(),
                           o.vision, head_tp, mtp_own, o.vision ? (long long) vgeo.max_pixels : 0,
                           (long long) o.kv_resident, kv_fmt};
            };
            auto why_not = [](const Sum& s1, const Sum& s0) -> std::string {
                return !s1.ok ? "the start does not fit beside it"
                       : s1.q8 != s0.q8 || s1.fmt != s0.fmt ? "beside it the latent cache would be in 8-bit rows (F16 without it)"
                       : s1.vision != s0.vision || s1.pixels != s0.pixels ? "beside it pictures would be read smaller"
                       : s1.kvres != s0.kvres ? "beside it the latent cache would stream from the RAM"
                                                                   : "beside it the GPUs would be shared otherwise";
            };
            int n_gpu = 0;
            CK(cudaGetDeviceCount(&n_gpu));
            if (!o.gpus.empty()) n_gpu = (int) o.gpus.size();
            // (decide's: the dense span the start would take without the drafter it loads, where that drafter's room
            //  shortens it within the context - said at the start; 0: the same either way)
            int span_free = 0;
            const char* span_who = "";
            // (the whole choice, the drafters' room with it: the plan's state is then the start's; false: its error in
            //  e1.  df_why / mtp_why: why that drafter is not loaded, where its room would change the start)
            auto decide = [&](std::string& e1, std::string& df_why, std::string& mtp_why) -> bool {
                e1.clear();
                df_why.clear();
                mtp_why.clear();
                span_free = 0;
                (void) n_gpu;
                const bool df_c = pk.num("dfly_layers") >= 1 && o.dfly2;
                const bool mtp_c = g.n_mtp > 0 && o.mtp;
                df_room = mtp_room = false;
                if (!df_c && !mtp_c) return choose(e1);
                std::string e0;
                const bool ok0 = choose(e0);   // (without any drafter's room: what the start comes to)
                const Sum s0 = sum(ok0);
                const int d0 = dense_max;
                auto kept = [&](const Sum& s, const char* who) {
                    if (s.span < s0.span) {
                        span_free = d0;
                        span_who = who;
                    }
                };
                if (mtp_c) {
                    mtp_room = true;
                    df_room = df_c;
                    const bool ok = choose(e1);
                    const Sum s = sum(ok);
                    if (s.same(s0)) {
                        kept(s, "the MTP block's");
                        return ok;
                    }
                    mtp_why = why_not(s, s0);
                    mtp_room = false;
                }
                if (df_c) {
                    df_room = true;
                    const bool ok = choose(e1);
                    const Sum s = sum(ok);
                    if (s.same(s0)) {
                        kept(s, "the DFly2 drafter's");
                        return ok;
                    }
                    df_why = why_not(s, s0);
                    df_room = false;
                }
                return choose(e1);   // (the plan without: chosen again, its state the start's)
            };
            // --room-report (the server asks at a first start on a PC whose cards it has no such figure for): each GPU's
            // free VRAM as read above, and how much less of it this start's choices hold with - the latent cache's
            // rows, KV streaming, the drafter's room, the pictures, the GPUs' layout, that it starts at all (not the
            // prompt chunk or span an auto start takes, nor how many routed experts sit in VRAM: those follow the room
            // left).  The same plan against smaller readings, one GPU at a time - nothing allocated, and each try is
            // undone by the next (again()): the start itself is chosen after it, as without it
            room_out.clear();
            std::string room_line;
            if (o.room_report) {
                struct Pick {
                    bool ok, q8, vision, head, own, df, mt;
                    int tp;
                    long long pixels, kvres;
                    kv::KvFmt fmt;
                    bool operator==(const Pick& b) const {
                        return ok == b.ok && q8 == b.q8 && fmt == b.fmt && vision == b.vision && head == b.head && own == b.own &&
                               df == b.df && mt == b.mt && tp == b.tp && pixels == b.pixels && kvres == b.kvres;
                    }
                    // (what the setup claims of a start: that it fits, the cache's rows, the drafters, the pictures, KV
                    //  streaming - not the GPUs' layout, which its sums do not count)
                    bool claims(const Pick& b) const {
                        return ok == b.ok && q8 == b.q8 && fmt == b.fmt && vision == b.vision && df == b.df && mt == b.mt &&
                               pixels == b.pixels && kvres == b.kvres;
                    }
                };
                auto pick = [&]() {
                    std::string e, w, wm;
                    const bool ok = decide(e, w, wm);
                    return Pick{ok, kv_8bit(), o.vision, head_tp, mtp_own, df_room, mtp_counted(), hs_on ? -2 : tp,
                                o.vision ? (long long) vgeo.max_pixels : 0, (long long) o.kv_resident, kv_fmt};
                };
                const Pick ref = pick();
                const bool streamed = kv_res() > 0;   // (the start's own: the tries below change it)
                if (ref.ok) {
                    std::string gpus, say;
                    for (size_t i = 0; i < free0.size(); ++i) {
                        const double f = free0[i];
                        double lo = 0, hi = f;   // (lo holds, hi does not: to a MiB)
                        while (hi - lo > 1048576.0) {
                            const double mid = 0.5 * (lo + hi);
                            free0[i] = f - mid;
                            (pick() == ref ? lo : hi) = mid;
                        }
                        free0[i] = f;
                        char bus[32] = "?";
                        if (cudaDeviceGetPCIBusId(bus, (int) sizeof bus, G[i].dev) != cudaSuccess) {
                            cudaGetLastError();
                            std::snprintf(bus, sizeof bus, "?");
                        }
                        char gb[160];
                        std::snprintf(gb, sizeof gb, "%s%s,%.0f,%.0f", gpus.empty() ? "" : ";", bus, f, lo);
                        gpus += gb;
                        std::snprintf(gb, sizeof gb, "%sGPU%zu (%s) %.2f GB free, %.2f GB of it spare", say.empty() ? "" : "; ",
                                      i, bus, f / 1e9, lo / 1e9);
                        say += gb;
                    }
                    // (several GPUs: also how much less free on EVERY one at once what the setup claims of the start
                    //  holds with - a layer split moves layers to a GPU with room, so each one's own figure above counts
                    //  the others' spare too; the setup sums the cards' room, so the cards together are what it is set
                    //  against, and its sums count no layout: where less room would only change tensor parallel to a
                    //  layer split, its claims still hold)
                    double joint = 0;
                    if (free0.size() > 1) {
                        double lo = 0, hi = *std::min_element(free0.begin(), free0.end());
                        const std::vector<double> f = free0;
                        while (hi - lo > 1048576.0) {
                            const double mid = 0.5 * (lo + hi);
                            for (size_t i = 0; i < free0.size(); ++i) free0[i] = f[i] - mid;
                            (pick().claims(ref) ? lo : hi) = mid;
                        }
                        free0 = f;
                        joint = lo;
                        char jb[120];
                        std::snprintf(jb, sizeof jb, "; on all %zu at once %.2f GB of each spare", free0.size(), joint / 1e9);
                        say += jb;
                    }
                    char tb[96];
                    std::snprintf(tb, sizeof tb, " room_joint=%.0f room_tp=%d", joint, ref.tp);
                    room_out = std::string("room_rows=") + kv::fmt_name(ref.fmt) + " room_drafter=" + (ref.df ? "1" : "0") +
                               " room_mtp=" + (ref.mt ? "1" : "0") + " room_streamed=" + (streamed ? "1" : "0") + " room_gpus=" + gpus +
                               (free0.size() > 1 ? tb : "");
                    room_line = "INFO VRAM room (--room-report): " + say + " - this start's choices hold with that much "
                                "less free (" + room_out + ")";
                }
            }
            std::string e1, df_why, mtp_why;
            bool ok1 = decide(e1, df_why, mtp_why);
            if (!room_line.empty()) info.push_back(room_line);
            if (!ok1) {
                if (!e1.empty()) err = e1;   // (else a CUDA call's, in err already)
                return false;
            }
            if (!df_why.empty() && o.dfly2) {
                info.push_back("INFO the DFly2 drafter is not loaded: " + df_why + ", and the answers with its drafts "
                               "would not be the same as without them - decoding without drafts");
                o.dfly2 = false;
            }
            if (!mtp_why.empty() && o.mtp) {
                info.push_back("INFO the MTP block is not loaded: " + mtp_why + ", and the answers with its drafts "
                               "would not be the same as without them - decoding without drafts");
                o.mtp = false;
            }
            if (o.trial && (opt.mtp || opt.dfly2) && !o.mtp && !o.dfly2) return true;   // (a drafting trial: nothing to time)
            char cb[320];
            if (chunk_auto) {
                std::snprintf(cb, sizeof cb, "INFO prompt chunk: %d tokens (auto: the largest of %d / %d / %d this VRAM "
                              "holds beside the model, its cache and the pictures; --chunk N sets one)", c, kChunks[0],
                              kChunks[1], kChunkBase);
                info.push_back(cb);
            }
            if (dense_max != kDenseBase || de || span_free > dense_max) {
                char why[128] = "";
                if (span_free > dense_max)
                    std::snprintf(why, sizeof why, " (beside %s room: %d without it)", span_who, span_free);
                else if (dense_max == kDenseBase)
                    std::snprintf(why, sizeof why, " (a longer span does not fit beside this start's plan)");
                std::snprintf(cb, sizeof cb, "INFO prompts: the indexed layers' attention on the tensor cores up to %d "
                              "positions%s", dense_max, why);
                info.push_back(cb);
            }
        }
        if (o.kv == 1) info.push_back("INFO the latent cache in 8-bit rows (--kv q8)");
        if (o.kv == 2) info.push_back("INFO the latent cache in nvfp4 rows (400 B) (--kv nvfp4)");
        if (o.kv == 3) info.push_back("INFO the latent cache in rq4 rows (400 B) (--kv rq4)");
        if (!o.profile.empty()) {
            std::ifstream f(o.profile, std::ios::binary);
            std::vector<uint32_t> v((size_t) g.n_layer * g.n_expert);
            if (f && f.read((char*) v.data(), (std::streamsize) (v.size() * 4))) prof_in = std::move(v);
            else info.push_back("INFO the expert profile " + o.profile + " was not read (missing, or another model's)");
        }
        hot_init();
        // the host's parts: the token embeddings and the Engram table, read in place
        const Tensor* te = need("token_embd.weight", err);
        if (!te) return false;
        tok_type = type_id(te->type);
        tok_ld = row_bytes(tok_type, g.n_embd);
        if (!tok_type_ok(tok_type) || tok_ld == 0 || te->n(0) != g.n_embd || te->n(1) < g.n_vocab ||
            tok_ld * (size_t) te->n(1) != te->bytes) {
            err = "token_embd: " + te->type + " (maya-hy4 reads Q8_0, Q4_K, Q5_K, Q6_K, F32, BF16 or F16 embeddings)";
            return false;
        }
        tok_embd = pk.data(*te);
        if (pk.eg.modules > 0) {
            const Tensor* tt = need("per_layer_token_embd.weight", err);
            if (!tt) return false;
            const size_t egeb = tt->type == "BF16" ? 2 : 1;
            if ((tt->type != "F8_E4M3" && tt->type != "BF16") || tt->n(0) != pk.eg.head_dim || tt->n(1) < pk.eg.rows ||
                tt->bytes < (size_t) pk.eg.rows * (size_t) pk.eg.head_dim * egeb) {
                err = "per_layer_token_embd: " + tt->type + " (F8_E4M3 or BF16 rows of the Engram head dim expected)";
                return false;
            }
            eg_table = pk.data(*tt);
            eg_bytes = tt->bytes;
#if !defined(_WIN32)
            // a lookup reads one 96-byte row of tens of GB: without this, each page fault reads the kernel's read-around
            // (128 KB by default) into the page cache - ~30x the pages the rows need, pushing the CPU lane's experts out
            // of the RAM (read from the disk again at their next use).  HY4_EG_RANDOM=0: the kernel's default
            if (const char* er = std::getenv("HY4_EG_RANDOM"); er == nullptr || std::atoi(er) != 0) {
                const uintptr_t a = (uintptr_t) eg_table, b = a & ~(uintptr_t) 4095;
                (void) madvise((void*) b, eg_bytes + (a - b), MADV_RANDOM);
            }
#endif
            if (pk.has("engram_eps")) eg_eps = (float) pk.num("engram_eps");
            if (const char* ee = std::getenv("HY4_ENGRAM_EPS")) eg_eps = (float) std::atof(ee);
            if (!(eg_eps > 0.0f) || eg_eps > 1.0f) {
                err = "the Engram norms' eps " + std::to_string(eg_eps) + " (engram_eps / HY4_ENGRAM_EPS)";
                return false;
            }
            const char* es = std::getenv("HY4_ENGRAM_SCALES");
            if (pk.has("engram_scales") && !(es && std::atoi(es) == 0)) {
                const std::string sp0 = pk.str("engram_scales");
                const bool sp_abs = !sp0.empty() && (sp0[0] == '/' || (sp0.size() >= 2 && sp0[1] == ':'));
                const std::string sp = sp_abs ? sp0 : pk.model_dir + "/" + sp0;
                size_t sz = 0;
                eg_scale = mm3::os::map_file(sp, sz);
                if (eg_scale == nullptr || sz < (size_t) tt->n(1) * 2) {
                    err = sp + ": not the Engram table's row scales (BF16, one a row)";
                    return false;
                }
                eg_scale_bytes = sz;
                eg_scale_path = sp;
                CK(cudaHostAlloc(&h_egs, sizeof(float) * (size_t) pk.eg.modules * Tc * pk.eg.cols(),
                                 cudaHostAllocPortable | cudaHostAllocMapped));
            }
            if (const char* ed = std::getenv("HY4_EG_DUMP")) eg_dump = std::fopen(ed, "wb");
            // its pages mapped into this process in the background (mm3::os::populate_mapped: Linux
            // MADV_POPULATE_READ, Windows PrefetchVirtualMemory, else a read a page - on every platform, #1069): a
            // window's lookups land on random pages of tens of GB, and each first touch is a page fault - faults that
            // queue on the process's memory map.  Off unless asked (HY4_EG_POPULATE=1): the table stays on the disk and
            // a looked-up row's page is read at its first use - Maya never pulls an n-gram table into RAM by itself
            // (--pin-experts / HY4_PIN_EXPERTS: the routed experts' mapped pages locked in RAM - the CPU lane reads a
            //  token's experts from them, and a page evicted under pressure is a disk read in the middle of an answer)
            if (const char* e = std::getenv("HY4_PIN_EXPERTS"); e && *e && std::atoi(e) != 0) o.pin_experts = true;
            if (o.pin_experts) {
                const double tp0 = now_s();
                size_t got = 0, want = 0, ranges = 0;
                std::string why;
                for (const auto& tn : pk.t) {
                    const Tensor& x = tn.second;
                    if (tn.first.find("_exps.weight") == std::string::npos) continue;
                    ++ranges;
                    want += x.bytes;
                    got += pin_range_chunked("pinned: the routed experts", (void*) pk.data(x), x.bytes, why);
                }
                char buf[240];
                std::snprintf(buf, sizeof buf,
                              "INFO pinned: the routed experts' pages %.1f GB of %.1f in RAM (%zu ranges, %.1f s; "
                              "VmLck %.1f GiB)%s",
                              (double) got / 1e9, (double) want / 1e9, ranges, now_s() - tp0, vmlck_gib(),
                              why.empty() ? "" : (": " + why).c_str());
                info.push_back(buf);
            }
            if (const char* e = std::getenv("HY4_PIN_ENGRAM"); e && *e && std::atoi(e) != 0) o.pin_engram = true;
            if (o.pin_engram) {
                const double tp0 = now_s();
                std::string why;
                const size_t eg_got = pin_range_chunked("pinned: the Engram table", (void*) eg_table, eg_bytes, why);
                char buf[240];
                std::snprintf(buf, sizeof buf, "INFO pinned: the Engram table %.1f GB of %.1f in RAM (%.1f s; "
                              "VmLck %.1f GiB)%s",
                              (double) eg_got / 1e9, (double) eg_bytes / 1e9, now_s() - tp0, vmlck_gib(),
                              why.empty() ? "" : (": " + why).c_str());
                info.push_back(buf);
            }
            const char* ep = std::getenv("HY4_EG_POPULATE");
            const bool eg_populate = (ep && std::atoi(ep) != 0) && !o.pin_engram;   // (pinned: mlock read it in)
            {
                const bool in_ram = o.pin_engram || eg_populate;
                const bool want_direct =
                    !in_ram && EngramIo::parse_bool_env(std::getenv("HY4_ENGRAM_ODIRECT"), false);
                const uint64_t lru_mb =
                    EngramIo::parse_lru_mb(std::getenv("HY4_ENGRAM_LRU_MB"), in_ram ? 0ULL : 64ULL);
                EngramIo::Config ecfg;
                ecfg.mmap_table = eg_table;
                ecfg.table_bytes = eg_bytes;
                ecfg.total_rows = (uint64_t) tt->n(1);
                ecfg.row_bytes = (size_t) pk.eg.head_dim * egeb;
                ecfg.table_path = pk.file_path(tt->file);
                ecfg.table_base_off = tt->off;
                ecfg.mmap_scale = eg_scale;
                ecfg.scale_bytes = eg_scale_bytes;
                ecfg.scale_path = eg_scale_path;
                ecfg.request_direct = want_direct;
                ecfg.request_direct_scales = want_direct;
                ecfg.lru_budget_bytes = lru_mb << 20;
                (void) eg_io.init(ecfg);

                const char* mode_s = eg_populate
                                         ? "the table's pages mapped in the background (HY4_EG_POPULATE)"
                                         : (o.pin_engram
                                                ? "the table pinned in RAM"
                                                : (eg_io.direct_active()
                                                       ? (eg_scale == nullptr || eg_io.scale_direct_active()
                                                              ? "O_DIRECT unbuffered disk reads (HY4_ENGRAM_ODIRECT)"
                                                              : "O_DIRECT table reads, mmap scales (HY4_ENGRAM_ODIRECT)")
                                                       : "the table read from the disk a row at a time"));
                char lru_s[96];
                if (eg_io.lru_enabled()) {
                    std::snprintf(lru_s, sizeof lru_s, "%.1f MB (%llu rows)",
                                  (double) eg_io.budget_bytes() / 1048576.0,
                                  (unsigned long long) eg_io.capacity());
                } else {
                    std::snprintf(lru_s, sizeof lru_s, "off");
                }
                char buf[320];
                std::snprintf(buf, sizeof buf, "INFO Engram: %d layers, %s; row LRU %s; norm eps %.9g; row scales %s",
                              pk.eg.modules, mode_s, lru_s, (double) eg_eps, eg_scale ? "on" : "none");
                info.push_back(buf);
            }
            if (eg_populate) {
                eg_populator = std::thread([this] {
                    lower_this_thread();   // (below the engine's own threads: Linux nice 10, Windows below normal)
                    (void) mm3::os::populate_mapped(eg_table, eg_bytes, placer_stop);
                });
            }
        }
        // every GPU's layers, a thread a GPU (tensor parallel: every member's slices)
        if (tp > 1) {
            if (!load_tp(err)) return false;
        } else {
            for (int il = 0; il < g.n_layer; ++il) L[(size_t) il].il = il;
            std::vector<std::string> errs(G.size());
            std::vector<std::thread> th;
            for (size_t gi = 0; gi < G.size(); ++gi)
                th.emplace_back([&, gi] {
                    for (auto& l : L)
                        if (l.gpu == (int) gi && !load_layer(l, errs[gi])) return;
                    if (hs_on && hs_peer_all && (int) gi == hs_peer) {
                        for (int il = g.n_dense_lead; il < g.n_layer; ++il)
                            if (!load_hs_layer(HSL[(size_t) il], nullptr, errs[gi])) return;
                    }
                });
            for (auto& t : th) t.join();
            for (auto& e : errs)
                if (!e.empty()) {
                    err = e;
                    return false;
                }
            if (hs_on) {
                CK(cudaSetDevice(G[(size_t) hs_peer].dev));
                if (hs_peer_all) {
                    for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
                        Layer& pl = HSL[(size_t) il];
                        const Layer& ll = L[(size_t) il];
                        for (int e = 0; e < g.n_expert; ++e)
                            pl.slot_of[(size_t) e] = ll.slot_of[(size_t) e] >= 0 ? -1 : e;
                        CK(cudaMemcpy(pl.slot_d, pl.slot_of.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice));
                    }
                } else {
                    for (int il = g.n_dense_lead; il < g.n_layer; ++il)
                        if (!load_hs_layer(HSL[(size_t) il], &L[(size_t) il], err)) return false;
                }
            }
            // each GPU's scratch, after its layers as before - with its staging slots (a GPU with layers whose
            // experts are not all in VRAM: kStage of the largest blob) at its end, one allocation
            size_t blob = 0;
            for (const Layer& l : L) blob = std::max(blob, l.blob);
            if (hs_on && hs_host)
                for (const Layer& l : HSL) blob = std::max(blob, l.blob);
            for (size_t gi = 0; gi < G.size(); ++gi) {
                bool used = (int) gi == head_gpu || (hs_on && (int) gi == hs_peer), part = false;
                for (auto& l : L) {
                    used |= l.gpu == (int) gi;
                    part |= l.gpu == (int) gi && l.partial();
                }
                const bool hs_stage = hs_on && hs_host && (int) gi == hs_peer;
                const bool need_stage = part || hs_stage;
                if (used && !scratch(G[gi], err, nullptr, need_stage ? blob * stage_slots() : 0)) return false;
                if (hs_stage) {
                    CK(cudaSetDevice(G[gi].dev));
                    if (!G[gi].pmap && !G[gi].alloc(G[gi].pmap, (size_t) g.n_expert, err)) return false;
                }
            }
        }
        // the head
        Gpu& hg = G[(size_t) head_gpu];
        CK(cudaSetDevice(hg.dev));
        const bool head_ok = head_tp   // (tensor parallel with the head shared: its GPU's rows - the rest of them)
                                 ? mat_part(hg, "output.weight", out, err, g.n_embd, g.n_vocab, 1, tp * head_rows, g.n_vocab,
                                            0, g.n_embd, 0, 1)
                                 : mat(hg, "output.weight", out, err, g.n_embd, g.n_vocab);
        if (head_tp) {
            char buf[240];
            std::snprintf(buf, sizeof buf, "INFO tensor parallel: the output head's rows over the members (%d each) and "
                          "GPU %d (%d)", head_rows, hg.dev, g.n_vocab - tp * head_rows);
            info.push_back(buf);
        }
        if (!head_ok || !f32(hg, "output_norm.weight", out_norm, err, g.n_embd) ||
            !hc_fn(hg, "output_hc_fn.weight", hh_fn, err, g.hc) ||
            !f32(hg, "output_hc_base.weight", hh_base, err, g.hc) || !f32(hg, "output_hc_scale.weight", hh_scale, err, 1) ||
            !hg.alloc(hg.logits, (size_t) W * g.n_vocab, err) || !hg.alloc(hring, (size_t) ring * g.n_embd, err))
            return false;
        if (!h_top && !std::getenv("HY4_ROW_TOP_HOST")) {
            const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
            CK(cudaHostAlloc(&h_top, sizeof(float) * 2 * W, fl));
            std::memset(h_top, 0, sizeof(float) * 2 * W);
            CK(cudaHostAlloc(&h_samp, sizeof(float) * 8 * W, fl));
            std::memset(h_samp, 0, sizeof(float) * 8 * W);
            CK(cudaHostAlloc(&h_topk, sizeof(float) * 130 * W, fl));
            std::memset(h_topk, 0, sizeof(float) * 130 * W);
        }
        if (o.mtp && g.n_mtp > 0) {   // (after the head: its BF16 rounding is the MTP block's alone)
            VPart vpart(kVDrafter);
            const double tm = now_s();
            M.il = g.n_layer;
            M.gpu = head_gpu;
            bool ok = load_layer(M, err);
            const int mtp_q8 = t_mtp_q8, mtp_kept = t_mtp_kept;
            const bool mtp_q4k = t_mtp_q4k;
            const char* dh = std::getenv("HY4_DRAFT_HEAD");
            if (ok && out.type == kBF16 && !(dh && std::string(dh) == "q8")) {
                ok = draft_head_q4k(hg, err);
            } else if (ok && out.type == kBF16) {
                t_round_bf16 = true;
                ok = mat(hg, "output.weight", out_draft, err, g.n_embd, g.n_vocab);
            }
            t_round_bf16 = false;
            if (!ok) return false;
            if (!out_draft && head_tp) {
                err = "the drafts' head: none of its own beside a shared output head (HY4_TP_HEAD=0)";
                return false;
            }
            if (!out_draft) out_draft = out;
            const size_t E = (size_t) g.n_embd, T = (size_t) Tc, A = (size_t) ta();
            if (!hg.alloc(mtp_in, A * 2 * E, err) || !hg.alloc(mtp_cur, A * E, err) || !hg.alloc(mtp_hin, T * E, err) ||
                !hg.alloc(mtp_out, A * E, err) || !hg.alloc(mtp_top, 4, err))
                return false;
            CK(cudaMallocHost(&h_emb, sizeof(float) * T * E));
            if (tp > 1 && mtp_own) {   // (the prompt chunks' MTP pass beside the next chunk: the plan counted its scratch)
                hm.dev = hg.dev;
                CK(cudaStreamCreateWithFlags(&hm.s, cudaStreamNonBlocking));
                std::string e2;
                if (scratch(hm, e2)) {
                    CK(cudaEventCreateWithFlags(&ev_hin, cudaEventDisableTiming));
                    CK(cudaEventCreateWithFlags(&ev_mtp, cudaEventDisableTiming));
                    CK(cudaEventCreateWithFlags(&ev_emb, cudaEventDisableTiming));
                    CK(cudaEventRecord(ev_emb, hm.s));
                    CK(cudaEventRecord(ev_mtp, hm.s));
                    mtp_crew = std::make_unique<Crew>(1);
                    mtp_async = true;
                } else {
                    info.push_back("INFO the MTP block's pass in line with the chunks (no VRAM for its own scratch: " +
                                   e2 + ")");
                    (void) cudaGetLastError();
                    // (what it did get goes back: a part of a scratch must not take the room the kernels' own
                    //  buffers are allocated from at the warm-up)
                    for (void* p : hm.allocs) cudaFree(p);
                    hm.allocs.clear();
                    hm.used = 0;
                    if (hm.blas) cublasDestroy(hm.blas);
                    hm.blas = nullptr;
                }
            }
            const Tensor* mtp_ge = pk.get("blk." + std::to_string(g.n_layer) + ".ffn_gate_exps.weight");
            info.push_back(mtp_load_info(mtp_q8, mtp_kept, mtp_q4k, mtp_ge ? mtp_ge->type.c_str() : "", now_s() - tm));
        }
        if (o.dfly2 && !dfly_load(err)) return false;
        if (g.n_mtp == 0 && !o.dfly2)   // (a set without the MTP block - the public release's layout: every token by the model itself)
            info.push_back(std::string("INFO no MTP draft block in this model's files: decoding without drafts") +
                           (o.mtp ? " (--mtp has nothing to load)" : ""));
        if (out.type != kBF16 && out.type != kF32 && !iq::mv_supported(out.type)) {
            err = "output.weight: a type maya-hy4 does not read";
            return false;
        }
        // host staging
        CK(cudaMallocHost(&h_x, sizeof(float) * Tc * g.hc * g.n_embd));
        CK(cudaHostAlloc(&h_eg, (size_t) std::max(1, pk.eg.modules) * Tc * std::max(1, pk.eg.cols()) *
                                    std::max(1, pk.eg.head_dim) * eg_elem_bytes(),
                         cudaHostAllocPortable | cudaHostAllocMapped));
        CK(cudaHostAlloc(&h_valid, sizeof(float) * Tc, cudaHostAllocPortable | cudaHostAllocMapped));
        CK(cudaMallocHost(&h_pos, sizeof(int) * 3 * Tc));
        // the routed experts in VRAM (INFO vram_slots): the layer split's per layer (n_res); tensor parallel's L holds
        // none - its members (TL) and helpers hold every expert's slices, so they are counted there
        int n_partial = 0, n_res = 0, n_all = 0;
        for (const Layer& l : lane_layers())
            if (!l.dense) {
                n_partial += l.partial();
                if (tp > 1) {
                    std::vector<const std::vector<int>*> maps;
                    for (const auto& ml : TL)
                        if ((size_t) l.il < ml.size()) maps.push_back(&ml[(size_t) l.il].slot_of);
                    for (const Helper& h : hel)
                        if (!h.L.empty() && (size_t) l.il < h.L[0].size()) maps.push_back(&h.L[0][(size_t) l.il].slot_of);
                    n_res += experts_held(g.n_expert, maps);
                } else if (hs_on && l.hs_peer) {
                    n_res += g.n_expert;
                } else {
                    n_res += l.n_res;
                }
                n_all += g.n_expert;
            }
        // HY4_HOT acts where a layer's GPU holds some of its routed experts and the CPU lane or peer GPU the others
        if (hot.on && tp <= 1) {
            bool acts = false;
            for (const Layer& l : L)
                acts = acts || (!l.ext && l.tpm < 0 && (l.partial() || l.hs_peer) && l.n_res > 0);
            if (!acts) {
                hot.on = hot.loaded = hot.learn = false;
                if (hot.asked)
                    info.push_back("INFO HY4_HOT: nothing to move here (no layer holds some of its routed experts in "
                                   "VRAM and the others on the CPU lane or peer GPU)");
            }
        }
        if (hs_on) {
            if (!hs_setup(err)) return false;
            if (hot.on) {
                const std::string kept = hot.learn ? "; learned by this start, kept in " + hot.file + " for the next ones"
                                         : hot.loaded ? std::string("; its file kept as it is (HY4_HOT_LEARN=1 or maya "
                                                                    "--speed-calibration learns it again)")
                                                      : std::string();
                char buf[320];
                std::snprintf(buf, sizeof buf, "INFO HY4_HOT: lead GPU's hot experts follow the answers' routing (placed "
                              "by %s), swapped against peer GPU between requests only",
                              hot.seeded ? "Maya's shipped scores" : hot.loaded ? hot.file.c_str() : !prof_in.empty() ?
                              "the profile" : "their order, no scores yet");
                info.push_back(buf + kept);
            }
        }
        if (n_partial == 0 && !o.profile_out.empty()) CK(cudaMallocHost(&sh[0].h_ids, sizeof(int) * Tc * 16));
        if (n_partial > 0) {
            lane = std::make_unique<Lane>(o.cpu_threads);
            const bool want_map = [&] {
                const char* e = std::getenv("HY4_LANE_MAPPED");
                if (e && *e) return std::atoi(e) != 0;
#if defined(MAYA_USE_HIP)
                return G.size() == 1;
#else
                return false;
#endif
            }();
            if (want_map && G.size() == 1) {
                CK(cudaSetDevice(G[0].dev));
                const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
                CK(cudaHostAlloc(&sh[0].h_ids, sizeof(int) * Tc * 16, fl));
                CK(cudaHostAlloc(&sh[0].h_w, sizeof(float) * Tc * 16, fl));
                CK(cudaHostAlloc(&sh[0].h_lat, sizeof(float) * Tc * g.n_lat, fl));
                CK(cudaHostAlloc(&sh[0].h_cpu, sizeof(float) * Tc * g.n_lat, fl));
                if (cudaHostGetDevicePointer(&sh[0].d_ids, sh[0].h_ids, 0) == cudaSuccess &&
                    cudaHostGetDevicePointer(&sh[0].d_w, sh[0].h_w, 0) == cudaSuccess &&
                    cudaHostGetDevicePointer(&sh[0].d_lat, sh[0].h_lat, 0) == cudaSuccess &&
                    cudaHostGetDevicePointer(&sh[0].d_cpu, sh[0].h_cpu, 0) == cudaSuccess) {
                    sh[0].mapped = true;
                } else {
                    (void) cudaGetLastError();
                    sh[0].d_ids = nullptr;
                    sh[0].d_w = sh[0].d_lat = sh[0].d_cpu = nullptr;
                }
            } else {
                CK(cudaMallocHost(&sh[0].h_ids, sizeof(int) * Tc * 16));
                CK(cudaMallocHost(&sh[0].h_w, sizeof(float) * Tc * 16));
                CK(cudaMallocHost(&sh[0].h_lat, sizeof(float) * Tc * g.n_lat));
                CK(cudaMallocHost(&sh[0].h_cpu, sizeof(float) * Tc * g.n_lat));
            }
            size_t blob = 0;
            for (const Layer& l : lane_layers()) blob = std::max(blob, l.blob);
            CK(cudaMallocHost(&sh[0].h_stage, blob * kStage));
            stage_blob = blob;
            CK(cudaMallocHost(&sh[0].h_pmap, sizeof(int) * g.n_expert));
            for (size_t gi = 0; gi < G.size(); ++gi) {   // (the staging slots where a GPU holds such layers)
                bool any = false;
                for (const Layer& l : lane_layers()) any |= l.gpu == (int) gi && l.partial();
                if (!any) continue;
                CK(cudaSetDevice(G[gi].dev));
                if ((!G[gi].stage && !G[gi].alloc(G[gi].stage, blob * stage_slots(), err)) ||
                    !G[gi].alloc(G[gi].pmap, (size_t) g.n_expert, err))
                    return false;
                // the GPU's PCIe as streaming sees it: the pinned bounce to the staging slots
                const size_t probe_slots = (size_t) (G.size() > 1 ? tp_stage_cap() : kStage);
                CK(cudaMemcpy(G[gi].stage, sh[0].h_stage, blob * probe_slots, cudaMemcpyHostToDevice));
                const double t0 = now_s();
                for (int r = 0; r < 2; ++r)
                    CK(cudaMemcpy(G[gi].stage, sh[0].h_stage, blob * probe_slots, cudaMemcpyHostToDevice));
                G[gi].h2d_gbs = 2.0 * blob * probe_slots / 1e9 / std::max(1e-6, now_s() - t0);
            }
            if (tp > 1) {   // (each member streams its share of the experts no member holds: its own slots and buffers)
                const int sc = tp_stage_cap();
                if (sc < kStage) {
                    char sb[160];
                    std::snprintf(sb, sizeof sb, "INFO HY4_TP_STAGE_SLOTS: %d slots/GPU (%.1f MiB/GPU)",
                                  sc, (double) blob * sc / (1024.0 * 1024.0));
                    info.push_back(sb);
                }
                for (int j = 0; j < tp; ++j) {
                    Gpu& gm = G[(size_t) mem[(size_t) j]];
                    CK(cudaSetDevice(gm.dev));
                    if (!gm.stage && (!gm.alloc(gm.stage, blob * (size_t) sc, err) || !gm.alloc(gm.pmap, (size_t) g.n_expert, err)))
                        return false;
                    CK(cudaMallocHost(&gm.hs_ids, sizeof(int) * Tc * 16));
                    CK(cudaMallocHost(&gm.hs_stage, blob * (size_t) sc));
                    CK(cudaMallocHost(&gm.hs_pmap, sizeof(int) * g.n_expert));
                }
            }
            if (const char* ls = std::getenv("HY4_LANE_SMALL_FAST"); ls && std::atoi(ls) != 0)
                info.push_back("INFO HY4_LANE_SMALL_FAST: adaptive small-batch CPU lane dispatch enabled");
            if (tp_ffn0_fast > 0)
                info.push_back("INFO HY4_TP_FFN0_FAST=" + std::to_string(tp_ffn0_fast) +
                               ": 0-miss CPU lane bypass + TP partial-layer FFN overlap enabled");
            char buf[240];
            std::snprintf(buf, sizeof buf, "INFO CPU lane: %d of %d routed experts in VRAM (%.0f%%), the rest on %d CPU "
                          "threads from the model's file%s", n_res, n_all, 100.0 * n_res / std::max(1, n_all),
                          lane->threads() + 1, lane->nodes() > 1 ? " (their pages spread over the NUMA nodes in the "
                                                                   "background)" : "");
            info.push_back(buf);
            // (the file: frozen - read, kept as it is - or learned by this start, written after each answer)
            const std::string kept = hot.learn ? "; learned by this start, kept in " + hot.file + " for the next ones"
                                     : hot.loaded ? std::string("; its file kept as it is (HY4_HOT_LEARN=1 or maya "
                                                                "--speed-calibration learns it again)")
                                                  : std::string();
            if (hot.on && tp > 1) {
                std::snprintf(buf, sizeof buf, "INFO HY4_HOT: tensor parallel places the experts in VRAM at the start (by "
                              "%s)%s",
                              hot.seeded ? "Maya's shipped scores" : hot.loaded ? hot.file.c_str() : !prof_in.empty() ?
                              "the profile" : "their order, no scores yet",
                              tp_hot_on ? ", swaps across TP ranks between requests (HY4_TP_HOT=1)" : ", no swaps between");
                info.push_back(buf + kept);
            } else if (hot.on) {
                std::snprintf(buf, sizeof buf, "INFO HY4_HOT: the experts in VRAM follow the answers' routing (placed by "
                              "%s), moved between requests only - an answer runs on one placement", hot.seeded ?
                              "Maya's shipped scores" : hot.loaded ? hot.file.c_str() : !prof_in.empty() ? "the profile" :
                              "their order, no scores yet");
                info.push_back(buf + kept);
            }
            // (the placer's lists of each layer's CPU-lane experts taken here, as loaded: HY4_HOT's swaps do not wait
            //  for it - they would move with its timing, and the answers with them)
            std::vector<std::pair<const Layer*, std::vector<int>>> on_cpu;
            for (const Layer& l : lane_layers()) {
                if (!l.partial()) continue;
                std::vector<int> cpu;
                for (int e = 0; e < (int) l.slot_of.size(); ++e)
                    if (l.on_lane(e)) cpu.push_back(e);
                on_cpu.emplace_back(&l, std::move(cpu));
            }
            if (lane->nodes() > 1) {
                const int nodes = lane->nodes();
                placing.store(true);
                placer = std::thread([this, nodes, on_cpu = std::move(on_cpu)] {
#if defined(__linux__)
                    (void) nice(10);
#endif
                    for (const auto& [l, cpu] : on_cpu) place_experts(l->cex, cpu, nodes, placer_stop);
                    placing.store(false);
                });
            } else {
                // one node: the lane's experts read into this process in the background when the RAM holds them
                // all (file cache included) - a decode's first touch of an expert then pays no page fault a page,
                // nor the disk after a cold start.  Asked for (HY4_LANE_WARM=1): the thread takes a
                // minute or two a 40 GB of experts on Windows and slows a decode beside it a little meanwhile
                uint64_t lane_bytes = 0;
                for (const Layer& l : lane_layers())
                    if (l.partial())
                        lane_bytes += (uint64_t) l.n_lane() * (2 * l.cex.g_stride + l.cex.d_stride);
                const char* we = std::getenv("HY4_LANE_WARM");
                const uint64_t avail = ram_available();
                if (we && std::atoi(we) != 0 && avail > 0 && (double) avail > 1.1 * (double) lane_bytes + 2e9) {
                    info.push_back("INFO CPU lane: its experts are read into memory in the background");
                    placing.store(true);
                    placer = std::thread([this, on_cpu = std::move(on_cpu)] {
#if defined(__linux__)
                        (void) nice(10);
#endif
                        for (const auto& [l, cpu] : on_cpu) warm_experts(l->cex, cpu, placer_stop);
                        placing.store(false);
                    });
                }
            }
        }
        // the GPU fetch (its copies in RAM first: the 4-bit copies take what RAM is left), then the 4-bit copies -
        // not where every expert runs on the GPU - and the prompt route; neither before auto has measured
        // (Model::load starts them then)
        //  (a drafting trial: the lane as a start finds it before its copies are made - neither, and no files)
        if ((lane || (hs_on && hs_host)) && !o.trial && !fetch_setup(err)) return false;
        if (lane && !o.trial && !ps_init(err)) return false;
        if (lane && !o.trial && fx.mode != 1 && !fetch_pending()) q4x_start();
        if (lane && !fetch_pending()) route_start();
        st.experts_vram = n_res;
        st.experts_all = n_all;
        // the layer split's hand-offs between GPUs: peer copies where they are safe and arrive right, else through host
        // memory
        if (!peer_setup(err)) return false;
        if (o.vision) {   // the vision tower: host memory (the pack's mapping), a picture's room on the main GPU
            vis = std::make_unique<Vision>();
            std::string verr;
            const int vdev = G[(size_t) head_gpu].dev;
            if (!vis->load(pk, vdev, verr)) {
                if (!o.vision_auto) {
                    err = verr;
                    return false;
                }
                info.push_back("NOTE vision off: the tower did not load on CUDA" + std::to_string(vdev) + " (" + verr +
                               ") - text only");
                vis.reset();
                cudaGetLastError();
            } else {
                // (where the room comes from: the head GPU's scratch as it was allocated, else the room kept free)
                const Gpu& vg = G[(size_t) head_gpu];
                vis_lent = vis_lend_on && vg.arena != nullptr && (double) vg.arena_b >= vis_room;
                if (!vis_lent && vis_lend_on && vg.arena != nullptr) {
                    // (the plan counted on a larger scratch than this GPU's came to: the pictures it does hold)
                    long long lo = 1, hi = (long long) vgeo.max_pixels / ((long long) vgeo.patch * vgeo.patch);
                    while (hi - lo > 64) {
                        const long long mid = lo + (hi - lo) / 2;
                        if (vis_room_of(mid) <= (double) vg.arena_b) lo = mid;
                        else hi = mid;
                    }
                    if (vis_room_of(lo) <= (double) vg.arena_b) {
                        vgeo.max_pixels = (int) (lo * vgeo.patch * vgeo.patch);
                        vis_room = vis_room_of(lo);
                        vis_lent = true;
                    }
                }
                char how[200];
                if (vis_lent && vis_keep > 0)
                    std::snprintf(how, sizeof how, "lent by the prompt buffers (%zu MB) while a picture is read: %.0f MB "
                                  "added to them for it, no other VRAM kept for pictures", vg.arena_b >> 20,
                                  vis_keep / 1048576.0);
                else if (vis_lent)
                    std::snprintf(how, sizeof how, "lent by the prompt buffers (%zu MB) while a picture is read: no VRAM "
                                  "kept for pictures", vg.arena_b >> 20);
                else
                    std::snprintf(how, sizeof how, "kept free there between pictures");
                char vb[560];
                std::snprintf(vb, sizeof vb, "INFO vision tower: %zu MB in host memory (the pack's mapping), a picture "
                              "at a time on CUDA%d (up to %.0f MB, %s), up to %d pixels "
                              "a picture (a square one: %d image tokens)", vis->host_bytes() >> 20, vdev,
                              vis_room / 1048576.0, how, vgeo.max_pixels,
                              vgeo.tokens((int) std::sqrt((double) vgeo.max_pixels) / vgeo.factor() * vgeo.factor(),
                                          (int) std::sqrt((double) vgeo.max_pixels) / vgeo.factor() * vgeo.factor()));
                info.push_back(vb);
            }
        }
#if defined(_WIN32) && defined(MAYA_USE_HIP)
        // AMD under Windows: the load's legacy-stream work (the counters' and the indexer pools' cudaMemset) finished
        // before any of the non-blocking streams' - nothing orders the two, and Windows' HIP submits queued work only
        // when the host waits (GLM's #133: a legacy-stream memset still pending at the first answer)
        for (auto& gp : G) {
            CK(cudaSetDevice(gp.dev));
            CK(cudaDeviceSynchronize());
        }
        CK(cudaSetDevice(G[(size_t) head_gpu].dev));
#endif
        for (auto& gp : G) st.vram_gb += (double) gp.used / 1e9;
        st.load_s = now_s() - t0;
        char buf[512];
        std::snprintf(buf, sizeof buf, "INFO maya-hy4: Hy4-flash, %d layers, %d experts (%d a token), context %lld, %.1f GB "
                                       "of VRAM over %zu GPUs, loaded in %.1f s",
                      g.n_layer, g.n_expert, g.n_used, (long long) o.max_ctx, st.vram_gb, G.size(), st.load_s);
        info.push_back(buf);
        if (tp > 1) return true;
        std::string split = "INFO layers by GPU:";
        for (size_t gi = 0; gi < G.size(); ++gi) {
            int a = -1, b = -1;
            for (auto& l : L)
                if (l.gpu == (int) gi) {
                    if (a < 0) a = l.il;
                    b = l.il;
                }
            if (a >= 0) split += " GPU" + std::to_string(G[gi].dev) + ":" + std::to_string(a) + "-" + std::to_string(b);
        }
        info.push_back(split);
        return true;
    }

    // ------------------------------------------------------------ the forward
    // HY4_DUMP=1: the sums of the steps the reference graph names (its eval callback's), for the comparison - rows of
    // `width` values at `off` in rows ld apart
    const bool dump = std::getenv("HY4_DUMP") != nullptr;
    void dbg(const char* name, int il, Gpu& gp, const float* p, size_t rows, size_t ld, size_t width = 0,
             size_t off = 0) {
        if (!dump) return;
        if (width == 0) width = ld;
        cudaStreamSynchronize(gp.s);
        std::vector<float> h(rows * ld);
        cudaMemcpy(h.data(), p, h.size() * 4, cudaMemcpyDeviceToHost);
        double s = 0;
        for (size_t r = 0; r < rows; ++r)
            for (size_t i = 0; i < width; ++i) s += h[r * ld + off + i];
        std::fprintf(stderr, "DUMP %-24s sum = %.6f\n", (std::string(name) + "-" + std::to_string(il)).c_str(), s);
    }
    // HY4_INJECT=<dir> (tests): the reference's own tensors (a dump's files: int32 4, int64 ne[4], F32 data) as each
    // layer's input, and its outputs measured against them - every layer's error alone
    // A file holds the whole prompt's rows (a dump in one ubatch): a window reads its own rows (cur_p0 on).
    // HY4_INJECT_FROM=<pos>: only the windows from that position are measured, the per-name sums printed at the end
    // of each forward (inject_report); one window prompts print every comparison as it is made.
    const char* inject = std::getenv("HY4_INJECT");
    // (tests: the layers' time by kind, synced at each step; the names with a leading space are parts of "ffn, experts")
    const bool prof = (lane_prof().on = std::getenv("HY4_PROF") != nullptr);
    std::map<std::string, double> prof_acc;
    // (a step inside a layer's half, synced: the names with a leading space; part0 starts the clock)
    double prof_mark = 0.0;
    void part0(Gpu& gp) {
        if (!prof) return;
        cudaStreamSynchronize(gp.s);
        prof_mark = now_s();
    }
    void part(Gpu& gp, const char* what, int T) {
        if (!prof) return;
        cudaStreamSynchronize(gp.s);
        const double t = now_s();
        prof_acc[std::string(" ") + what + (T > W ? " (prompt)" : " (token)")] += t - prof_mark;
        prof_mark = t;
    }
    // AMD: the prompt path's FP16 GEMMs on hipBLASLt, each shape's fastest kernel measured on this GPU (ds4_lt, as
    // maya-ds4's and maya-mm3's prompt GEMMs) - hipBLAS's FP16 GEMM is several times slower on a Radeon.  HY4_LT=0:
    // hipBLAS for all of them, as before.  (CUDA: ds4_lt's functions take nothing, cuBLAS as ever.)
    const bool lt_on = [] {
        const char* e = std::getenv("HY4_LT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    void prof_report() {
        double all = 0;
        for (const auto& [k2, v] : prof_acc)
            if (k2[0] != ' ') all += v;
        for (const auto& [k2, v] : prof_acc)
            std::fprintf(stderr, "PROF %-36s %8.3f s  %5.1f%%\n", k2.c_str(), v, 100.0 * v / std::max(all, 1e-9));
        const LaneProf& lp = lane_prof();
        if (lp.calls > 0)
            std::fprintf(stderr, "PROF lane calls %lld, entries %lld: grouping %.3f s, gate/up %.3f s, down %.3f s, sums %.3f s\n",
                         lp.calls, lp.entries, lp.prep_s, lp.gate_up_s, lp.down_s, lp.sum_s);
    }
    int64_t cur_p0 = 0;
    std::map<std::string, std::vector<float>> ref_cache;
    std::map<std::string, std::array<double, 3>> ref_acc;   // name -> d2, r2, max
    const std::vector<float>& ref_load(const std::string& name) {
        auto it = ref_cache.find(name);
        if (it != ref_cache.end()) return it->second;
        std::vector<float>& v = ref_cache[name];
        std::ifstream f(std::string(inject) + "/" + name + ".bin", std::ios::binary);
        if (!f) return v;
        int32_t nd;
        int64_t ne[4];
        f.read((char*) &nd, 4);
        f.read((char*) ne, 32);
        v.resize((size_t) (ne[0] * ne[1] * ne[2] * ne[3]));
        f.read((char*) v.data(), (std::streamsize) (v.size() * 4));
        return v;
    }
    // the window's rows of a file of rows of `n / T` values (null: not there, or not that shape)
    const float* ref_rows(const std::string& name, size_t n, int T) {
        const std::vector<float>& r = ref_load(name);
        const size_t row = n / (size_t) T;
        if (r.empty() || r.size() % row || (size_t) (cur_p0 + T) * row > r.size()) return nullptr;
        return r.data() + (size_t) cur_p0 * row;
    }
    void ref_cmp(const char* name, int il, Gpu& gp, const float* p, size_t n, int T = -1) {
        const std::string key = std::string(name) + (il >= 0 ? "-" + std::to_string(il) : "");
        const std::vector<float>& full = ref_load(key);
        if (full.empty()) return;
        const float* r = T > 0 ? ref_rows(key, n, T) : (full.size() == n ? full.data() : nullptr);
        if (!r) {
            std::fprintf(stderr, "CMP %s: %zu values, ours %zu\n", key.c_str(), full.size(), n);
            return;
        }
        cudaStreamSynchronize(gp.s);
        std::vector<float> h(n);
        cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost);
        if (std::getenv("HY4_SAVE")) {
            std::ofstream f(std::string(inject) + "/ours_" + key + ".bin", std::ios::binary);
            f.write((const char*) h.data(), (std::streamsize) (n * 4));
        }
        double d2 = 0, r2 = 0, mx = 0;
        for (size_t i = 0; i < n; ++i) {
            const double d = (double) h[i] - r[i];
            d2 += d * d;
            r2 += (double) r[i] * r[i];
            mx = std::max(mx, std::fabs(d));
        }
        const char* from = std::getenv("HY4_INJECT_FROM");
        if (from) {
            if (cur_p0 < std::atoll(from)) return;
            auto& a = ref_acc[key];
            a[0] += d2;
            a[1] += r2;
            a[2] = std::max(a[2], mx);
            return;
        }
        std::fprintf(stderr, "CMP %-22s rel %.2e  max %.3e\n", key.c_str(), std::sqrt(d2 / std::max(r2, 1e-30)), mx);
    }
    void inject_report() {
        for (const auto& [k, a] : ref_acc)
            std::fprintf(stderr, "CMP %-22s rel %.2e  max %.3e\n", k.c_str(), std::sqrt(a[0] / std::max(a[1], 1e-30)),
                         a[2]);
        ref_acc.clear();
    }
    // y = M x for T columns (x rows ldx apart, y rows ldy apart): GEMVs over int8 inputs up to W columns (ds4_iq's), else
    // the prompt path's GEMMs - the weights decoded to F16 a band at a time, cuBLAS with F32 sums (F32 weights: SGEMM)
    // (pre: gp.xq / gp.xd hold x's int8 rows already - the kernel that made x wrote them, k::Q8Out)
    bool mm(Gpu& gp, const Mat& M, const float* x, size_t ldx, int T, float* y, size_t ldy, float alpha = 1.0f,
            bool pre = false) {
        if (T > W) return gemm(gp, M, x, ldx, T, y, ldy, alpha);
        if (M.type == kF32) {
            k::gemv_f32w((const float*) M.w, M.ld / 4, M.k, M.n, x, ldx, T, y, ldy, alpha, gp.s);
            return true;
        }
        if (M.type == kBF16) {
            k::gemv_bf16w((const uint16_t*) M.w, M.ld / 2, M.k, M.n, x, ldx, T, y, ldy, alpha, gp.s);
            return true;
        }
        if (!pre) k::q8_rows(x, ldx, T, M.k, gp.xq, gp.xd, gp.s);
        iq::MvJob j;
        j.w = M.w;
        j.ld = M.ld;
        j.type = M.type;
        j.k = M.k;
        j.n = M.n;
        j.ncol = T;
        j.xq = gp.xq;
        j.xd = gp.xd;
        j.y = y;
        j.ycs = ldy;
        j.alpha = alpha;
        return iq::mv(&j, 1, gp.s);
    }
    // Several matrices over the same input (y_i = M_i x): on the token path its int8 rows made once and the GEMVs in one
    // launch (ds4_iq's jobs, by type); else each one's own mm
    struct Out {
        const Mat* m;
        float* y;
        size_t ldy;
    };
    bool mm_multi(Gpu& gp, std::initializer_list<Out> outs, const float* x, size_t ldx, int T, bool pre = false) {
        bool quant = T <= W;
        int k = -1;
        for (const Out& o : outs) {
            quant = quant && o.m->type != kF32 && o.m->type != kBF16 && o.m->type != kF16;
            if (k < 0) k = o.m->k;
            quant = quant && o.m->k == k;
        }
        if (!quant || outs.size() > 64) {
            // (a prompt's GEMMs over the same x: its F16 rows made once - gemm's x16_same - for every matrix of its width)
            gp.x16_multi = T > W;
            gp.x16_made = nullptr;
            for (const Out& o : outs)   // (pre: the int8 rows are the first matrix's width of x)
                if (!mm(gp, *o.m, x, ldx, T, o.y, o.ldy, 1.0f, pre && o.m->k == k)) {
                    gp.x16_multi = false;
                    return false;
                }
            gp.x16_multi = false;
            return true;
        }
        if (!pre) k::q8_rows(x, ldx, T, k, gp.xq, gp.xd, gp.s);
        std::vector<iq::MvJob> jobs;
        for (const Out& o : outs) {
            iq::MvJob j;
            j.w = o.m->w;
            j.ld = o.m->ld;
            j.type = o.m->type;
            j.k = o.m->k;
            j.n = o.m->n;
            j.ncol = T;
            j.xq = gp.xq;
            j.xd = gp.xd;
            j.y = o.y;
            j.ycs = o.ldy;
            jobs.push_back(j);
        }
        return iq::mv(jobs.data(), (int) jobs.size(), gp.s);
    }
    bool gemm(Gpu& gp, const Mat& M, const float* x, size_t ldx, int T, float* y, size_t ldy, float alpha) {
        const float beta = 0.0f;
        if (M.type == kF32) {
            if (!gp.blas)
                return k::rdna_gemm_f32_tn((const float*) M.w, (int) (M.ld / 4), M.n, M.k, x, (int) ldx, T, y,
                                           (int) ldy, alpha, beta, gp.s);
            return cublasSgemm(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, M.n, T, M.k, &alpha, (const float*) M.w,
                               (int) (M.ld / 4), x, (int) ldx, &beta, y, (int) ldy) == CUBLAS_STATUS_SUCCESS;
        }
        if (M.type == kBF16) {
            const int band = (int) std::max<size_t>(1, (gp.wband_n / 2) / (size_t) M.k);
            for (int r0 = 0; r0 < M.n; r0 += band) {
                const int nb = std::min(band, M.n - r0);
                k::bf16_to_f32((const uint16_t*) (M.w + (size_t) r0 * M.ld), (float*) gp.wband, (size_t) nb * M.k,
                               gp.s);
                if (!gp.blas) {
                    if (!k::rdna_gemm_f32_tn((const float*) gp.wband, M.k, nb, M.k, x, (int) ldx, T, y + r0, (int) ldy,
                                             alpha, beta, gp.s))
                        return false;
                    continue;
                }
                if (cublasSgemm(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, nb, T, M.k, &alpha, (const float*) gp.wband, M.k, x,
                                (int) ldx, &beta, y + r0, (int) ldy) != CUBLAS_STATUS_SUCCESS)
                    return false;
            }
            return true;
        }
        if (M.type == kF16 || !iq::mv_supported(M.type)) return false;
        if (!(gp.x16_multi && gp.x16_made == x && gp.x16_ld == ldx && gp.x16_T == T && gp.x16_k == M.k)) {
            k::to_f16(x, ldx, T, M.k, gp.xh16, (size_t) M.k, gp.s);
            gp.x16_made = gp.x16_multi ? x : nullptr;
            gp.x16_ld = ldx;
            gp.x16_T = T;
            gp.x16_k = M.k;
        }
        if (const uint16_t* wc = wc_get(gp, M.type, M.w, M.ld, M.k, M.n)) {
            if (!gp.blas)
                return k::rdna_gemm_f16_tn(wc, M.k, M.n, M.k, gp.xh16, M.k, T, y, (int) ldy, alpha, beta, gp.s);
            // (HY4_WC_LT=1: the cached rows through hipBLASLt as the band's are)
            static const bool wc_lt = std::getenv("HY4_WC_LT") && std::atoi(std::getenv("HY4_WC_LT")) != 0;
            if (wc_lt && lt_on && alpha == 1.0f && lt::gemm(gp.s, wc, M.n, M.k, gp.xh16, M.k, T, y, (int) ldy)) return true;
            return cublasGemmEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, M.n, T, M.k, &alpha, wc, CUDA_R_16F, M.k, gp.xh16,
                                CUDA_R_16F, M.k, &beta, y, CUDA_R_32F, (int) ldy, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
        }
        const int band = (int) std::max<size_t>(1, gp.wband_n / (size_t) M.k);
        for (int r0 = 0; r0 < M.n; r0 += band) {
            const int nb = std::min(band, M.n - r0);
            if (!iq::f16_rows(M.type, M.w + (size_t) r0 * M.ld, M.k, nb, gp.wband, M.k, gp.s)) return false;
            if (!gp.blas) {
                if (!k::rdna_gemm_f16_tn(gp.wband, M.k, nb, M.k, gp.xh16, M.k, T, y + r0, (int) ldy, alpha, beta,
                                         gp.s))
                    return false;
                continue;
            }
            if (lt_on && alpha == 1.0f && lt::gemm(gp.s, gp.wband, nb, M.k, gp.xh16, M.k, T, y + r0, (int) ldy)) continue;
            if (cublasGemmEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, nb, T, M.k, &alpha, gp.wband, CUDA_R_16F, M.k, gp.xh16,
                             CUDA_R_16F, M.k, &beta, y + r0, CUDA_R_32F, (int) ldy, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        return true;
    }
    // a 3D matrix head by head: y head h = M[h] x head h; x [T][H][..] (ldt, ldh), y + h ldyh, columns ldyt apart
    bool mm_heads(Gpu& gp, const Mat& M, const float* x, size_t ldt, size_t ldh, int T, int H, float* y, size_t ldyt,
                  size_t ldyh, bool pre = false) {
        if (M.type == kBF16) {
            if (T > W) {
                const float one = 1.0f, zero = 0.0f;
                const size_t per = (size_t) M.n * (size_t) M.k;
                if (per * (size_t) H <= gp.wband_n / 2) {
                    k::bf16_to_f32((const uint16_t*) M.w, (float*) gp.wband, per * (size_t) H, gp.s);
                    if (!gp.blas) {
                        for (int h = 0; h < H; ++h)
                            if (!k::rdna_gemm_f32_tn((const float*) gp.wband + (size_t) h * per, M.k, M.n, M.k,
                                                     x + (size_t) h * ldh, (int) ldt, T, y + (size_t) h * ldyh,
                                                     (int) ldyt, one, zero, gp.s))
                                return false;
                        return true;
                    }
                    return cublasSgemmStridedBatched(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, M.n, T, M.k, &one,
                                                     (const float*) gp.wband, M.k, (long long) per, x, (int) ldt,
                                                     (long long) ldh, &zero, y, (int) ldyt, (long long) ldyh,
                                                     H) == CUBLAS_STATUS_SUCCESS;
                }
                for (int h = 0; h < H; ++h) {
                    if (per > gp.wband_n / 2) return false;
                    k::bf16_to_f32((const uint16_t*) (M.w + (size_t) h * M.n * M.ld), (float*) gp.wband, per, gp.s);
                    if (!gp.blas) {
                        if (!k::rdna_gemm_f32_tn((const float*) gp.wband, M.k, M.n, M.k, x + (size_t) h * ldh,
                                                 (int) ldt, T, y + (size_t) h * ldyh, (int) ldyt, one, zero, gp.s))
                            return false;
                    } else if (cublasSgemm(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, M.n, T, M.k, &one,
                                           (const float*) gp.wband, M.k, x + (size_t) h * ldh, (int) ldt, &zero,
                                           y + (size_t) h * ldyh, (int) ldyt) != CUBLAS_STATUS_SUCCESS)
                        return false;
                }
                return true;
            }
            for (int h = 0; h < H; ++h)
                k::gemv_bf16w((const uint16_t*) (M.w + (size_t) h * M.n * M.ld), M.ld / 2, M.k, M.n,
                              x + (size_t) h * ldh, ldt, T, y + (size_t) h * ldyh, ldyt, 1.0f, gp.s);
            return true;
        }
        if (M.type == kF32) {
            if (T > W) {
                const float one = 1.0f, zero = 0.0f;
                const long long stride_a = (long long) M.n * (long long) (M.ld / 4);
                if (!gp.blas) {
                    for (int h = 0; h < H; ++h)
                        if (!k::rdna_gemm_f32_tn((const float*) (M.w + (size_t) h * M.n * M.ld), (int) (M.ld / 4), M.n,
                                                 M.k, x + (size_t) h * ldh, (int) ldt, T, y + (size_t) h * ldyh,
                                                 (int) ldyt, one, zero, gp.s))
                            return false;
                    return true;
                }
                return cublasSgemmStridedBatched(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, M.n, T, M.k, &one,
                                                 (const float*) M.w, (int) (M.ld / 4), stride_a, x, (int) ldt,
                                                 (long long) ldh, &zero, y, (int) ldyt, (long long) ldyh,
                                                 H) == CUBLAS_STATUS_SUCCESS;
            }
            for (int h = 0; h < H; ++h)
                k::gemv_f32w((const float*) (M.w + (size_t) h * M.n * M.ld), M.ld / 4, M.k, M.n, x + (size_t) h * ldh,
                             ldt, T, y + (size_t) h * ldyh, ldyt, 1.0f, gp.s);
            return true;
        }
        if (T > W) {   // (one strided batched GEMM over the heads: every head's matrix decoded to F16 at once)
            const size_t per = (size_t) M.n * M.k;
            if (per * H > gp.wband_n) return false;
            const uint16_t* wh = wc_get(gp, M.type, M.w, M.ld, M.k, M.n * H);
            if (wh == nullptr && !iq::f16_rows(M.type, M.w, M.k, M.n * H, gp.wband, M.k, gp.s)) return false;
            if (wh == nullptr) wh = gp.wband;
            k::to_f16(x, ldt, T, (int) (ldh * (H - 1) + M.k), gp.xh16, ldt, gp.s);
            const float one = 1.0f, zero = 0.0f;
            if (!gp.blas)
                return k::rdna_gemm_f16_tn(wh, M.k, M.n, M.k, gp.xh16, (int) ldt, T, y, (int) ldyt, one, zero, gp.s,
                                           H, (long long) per, (long long) ldh, (long long) ldyh);
            if (lt_on) {   // (AMD: a head a product - false at the first head: the BLAS's batched GEMM for them all)
                int h = 0;
                while (h < H && lt::gemm(gp.s, wh + (size_t) h * per, M.n, M.k, gp.xh16 + (size_t) h * ldh, (int) ldt,
                                         T, y + (size_t) h * ldyh, (int) ldyt))
                    ++h;
                if (h == H) return true;
            }
            return cublasGemmStridedBatchedEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, M.n, T, M.k, &one, wh,
                                              CUDA_R_16F, M.k, (long long) per, gp.xh16, CUDA_R_16F, (int) ldt,
                                              (long long) ldh, &zero, y, CUDA_R_32F, (int) ldyt, (long long) ldyh, H,
                                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
        }
        if (!pre) k::q8_heads(x, ldt, ldh, T, H, M.k, gp.xq, gp.xd, gp.s);
        // every head in one launch (mv_heads) or 8 heads a launch (mv's jobs): a row's sums the same either way, so
        // the faster of the two on this GPU - AMD: one launch; NVIDIA: both timed on the first one-token call (8 heads
        // a launch until then), the faster kept for the GPU.  HY4_MV_HEADS=1 / 0: one launch / 8 heads a launch
        iq::MvJob j1;
        j1.w = M.w;
        j1.ld = M.ld;
        j1.type = M.type;
        j1.k = M.k;
        j1.n = M.n;
        j1.ncol = T;
        j1.xq = gp.xq;
        j1.xd = gp.xd;
        j1.y = y;
        j1.ycs = ldyt;
        auto one = [&] {
            return iq::mv_heads(j1, H, (size_t) M.n * M.ld, (size_t) T * M.k, (size_t) T * M.k / 32, ldyh, gp.s);
        };
        std::vector<iq::MvJob> jobs((size_t) H);
        for (int h = 0; h < H; ++h) {
            iq::MvJob& j = jobs[(size_t) h];
            j.w = M.w + (size_t) h * M.n * M.ld;
            j.ld = M.ld;
            j.type = M.type;
            j.k = M.k;
            j.n = M.n;
            j.ncol = T;
            j.xq = gp.xq + (size_t) h * T * M.k;
            j.xd = gp.xd + (size_t) h * T * M.k / 32;
            j.y = y + (size_t) h * ldyh;
            j.ycs = ldyt;
        }
        auto eight = [&] {
            for (int h0 = 0; h0 < H; h0 += 64)
                if (!iq::mv(jobs.data() + h0, std::min(64, H - h0), gp.s)) return false;
            return true;
        };
#if defined(MAYA_USE_HIP)
        if (one()) return true;
        return eight();
#else
        static const int forced = [] {
            const char* e = std::getenv("HY4_MV_HEADS");
            if (!e || !e[0]) return 1;   // single-launch mv_heads is faster & cleaner inside CUDA graphs
            if (std::strcmp(e, "auto") == 0) return -1;
            return std::atoi(e) != 0 ? 1 : 0;
        }();
        if (gp.heads_one < 0 && forced >= 0) gp.heads_one = forced;
        if (gp.heads_one < 0 && T == 1) {
            if (!one()) gp.heads_one = 0;   // (a type mv_heads does not take: the jobs)
            if (gp.heads_one < 0) {   // (each form 6 times in turns, the first of each not counted; the best kept)
                cudaEvent_t e0 = nullptr, e1 = nullptr;
                float best[2] = {1e30f, 1e30f};
                bool ok = cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
                for (int r = 0; r < 12 && ok; ++r) {
                    const int f = r & 1;
                    float ms = 0.0f;
                    ok = cudaEventRecord(e0, gp.s) == cudaSuccess && (f ? one() : eight()) &&
                         cudaEventRecord(e1, gp.s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                         cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
                    if (r >= 2) best[f] = std::min(best[f], ms);
                }
                if (e0) cudaEventDestroy(e0);
                if (e1) cudaEventDestroy(e1);
                if (!ok) {   // (not timed: the jobs, as before)
                    gp.heads_one = 0;
                    return eight();
                }
                gp.heads_one = best[1] < best[0] ? 1 : 0;
                // (after the load's INFO lines: the first token's, on stderr)
                std::fprintf(stderr, "maya-hy4: GPU %d: a token's head-by-head GEMVs %s (%d heads: %.1f us in one "
                             "launch, %.1f us 8 heads a launch)\n", gp.dev, gp.heads_one ? "in one launch" :
                             "8 heads a launch", H, best[1] * 1e3, best[0] * 1e3);
                return true;   // (y as each form writes it: the same values)
            }
        }
        if (gp.heads_one == 1 && one()) return true;
        return eight();
#endif
    }

    // A prompt sub-batch's attention (tokens t0 .. t0 + ts - 1 of the chunk) on the tensor cores: S = Q K^T over every
    // key position the sub-batch may see, the softmax over each token's own (its window, or the indexer's picks:
    // `all` - every position up to it, as long as the picks are every pool), O = P V.  false: an indexed layer whose
    // keys span more than dense_max positions (the caller's gathering kernel instead).
    // (an 8-bit cache: the rows [base, hi) of a layer's call dequantized in gp.kbuf so far - each sub-batch adds the
    //  rows it needs beyond them, so a chunk's rows are dequantized once a layer)
    struct Deq {
        int64_t base = -1, hi = 0;
    };
    // (attn_flash on the prompt path: NVIDIA, HY4_ATTN_FLASH=0 off)
    static bool flash_on() {
#if defined(MAYA_USE_HIP)
        return false;
#else
        static const bool on = std::getenv("HY4_ATTN_FLASH") && std::atoi(std::getenv("HY4_ATTN_FLASH")) != 0;
        return on;
#endif
    }
    // (4-bit flash: opt-in.  HY4_ATTN_FLASH_4BIT is the flash-specific override; when it is
    //  unset, the master HY4_ATTN_4BIT_FAST enables it too (with HY4_ATTN_FLASH=1).)
    static bool flash_4bit_on() {
#if defined(MAYA_USE_HIP)
        return false;
#else
        static const bool on = [] {
            const char* f = std::getenv("HY4_ATTN_FLASH_4BIT");
            const char* a = std::getenv("HY4_ATTN_4BIT_FAST");
            const bool v = f ? (std::atoi(f) != 0) : (a && std::atoi(a) != 0);
            if (v)
                std::fprintf(stderr, "maya-hy4: 4-bit flash enabled (HY4_ATTN_FLASH_4BIT=%s HY4_ATTN_4BIT_FAST=%s)\n",
                             f ? f : "-", a ? a : "-");
            return v;
        }();
        return on;
#endif
    }
    // (attn_prompt / attn_sparse: the keys padded to a multiple of 8 - HY4_ATTN_PAD8=0: as before)
    static bool pad8() {
        static const bool on = std::getenv("HY4_ATTN_PAD8") && std::atoi(std::getenv("HY4_ATTN_PAD8")) != 0;
        return on;
    }
    bool attn_prompt(Layer& l, Gpu& gp, int t0, int ts, int64_t p0, bool all, float scale, Deq& dq) {
        const int H = l.H, KR = g.kv_row(), KL = g.kv_lora, maxk = g.ix_top_k + g.ix_kpool;
        const int64_t P0 = p0 + t0, k1 = P0 + ts;
        const int64_t k0 = l.swa ? std::max<int64_t>(0, P0 - g.n_swa + 1) : 0;
        const int nkr = (int) (k1 - k0);
        if (!l.swa && !all && nkr > dense_max) return false;
        const int window = l.swa ? g.n_swa : all ? (1 << 30) : 0;
        const uint16_t* K = nullptr;
        // (KV streaming, once the layer's ring has wrapped: the span's rows from the ring or the host, in order, each
        //  once a layer's call - as the 8-bit and 4-bit rows are dequantized)
        const bool st = l.wrapped();
        if (kv_fmt != kv::KvFmt::F16 || st) {
            if (dq.base < 0 || k0 < dq.base || k1 - dq.base > (int64_t) deq_rows()) dq.base = dq.hi = k0;
            if (k1 > dq.hi) {
                if (st) spill_need(l, gp, nullptr, 0, nullptr, 0, nullptr, 1, 0, (int) dq.hi, (int) (k1 - dq.hi));
                if (kv_fmt != kv::KvFmt::F16)
                    k::kv_deq(l.kv, st ? l.res : l.ring, KL, g.rope, (int) dq.hi, (int) (k1 - dq.hi),
                              gp.kbuf + (size_t) (dq.hi - dq.base) * KR, gp.s, nullptr, 1, 0,
                              st ? l.hs() : k::KvHost{}, (int) kv_fmt);
                else
                    k::kv_gather(l.kv, l.res, KR, (int) dq.hi, (int) (k1 - dq.hi),
                                 gp.kbuf + (size_t) (dq.hi - dq.base) * KR, gp.s, nullptr, 1, 0, l.hs());
                dq.hi = k1;
            }
            K = gp.kbuf + (size_t) (k0 - dq.base) * KR;
        } else if (l.ring > 0 && k0 % l.ring + nkr > l.ring) {   // (the window wraps round the ring: its rows in order)
            k::kv_gather(l.kv, l.ring, KR, (int) k0, nkr, gp.kbuf, gp.s);
            K = gp.kbuf;
        } else {
            K = l.kv + (size_t) (l.ring > 0 ? k0 % l.ring : k0) * KR;
        }
        // (the keys padded to a multiple of 8 where they are kbuf's rows: cuBLAS's aligned tiles, not its align1 ones -
        //  a V100's GEMMs of 575 keys ran at ~15 TFLOP/s.  The padding's rows zeroed, its columns of P zero: the same
        //  sums)
        const bool kb = K >= gp.kbuf && K < gp.kbuf + deq_rows() * KR;
        const int nk8 = kb && (size_t) (K - gp.kbuf) / KR + (size_t) (nkr + 7) / 8 * 8 <= deq_rows() && pad8()
                            ? (nkr + 7) / 8 * 8 : nkr;
        if (nk8 > nkr &&
            cudaMemsetAsync((uint16_t*) K + (size_t) nkr * KR, 0, sizeof(uint16_t) * (nk8 - nkr) * KR, gp.s) != cudaSuccess)
            return false;
        k::to_f16(gp.qcat + (size_t) t0 * H * KR, KR, ts * H, KR, gp.xh16, KR, gp.s);
        const int ldS = (nk8 + 7) / 8 * 8;
        const float one = 1.0f, zero = 0.0f;
        const int Tp = W + 1;   // (the profile's names: a prompt step)
        part(gp, "attn: the keys and queries as FP16", Tp);
        if (!gp.blas) {
            if (!k::rdna_gemm_f16_tn(K, KR, nk8, KR, gp.xh16, KR, ts * H, gp.sS, ldS, one, zero, gp.s)) return false;
        } else if (!(lt_on && lt::gemm_loose(gp.s, K, nk8, KR, gp.xh16, KR, ts * H, gp.sS, ldS)) &&
                   cublasGemmEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, nk8, ts * H, KR, &one, K, CUDA_R_16F, KR, gp.xh16,
                                CUDA_R_16F, KR, &zero, gp.sS, CUDA_R_32F, ldS, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return false;
        part(gp, "attn: scores GEMM", Tp);
        if (!l.swa && !all)
            k::dsa_mask(gp.keys + (size_t) t0 * maxk, maxk, gp.knk + t0, ts, (int) k0, nkr, gp.dmask, (size_t) dense_max,
                        gp.s);
        k::attn_softmax(gp.sS, ldS, ts, H, nk8, (int) k0, gp.pos + t0, window, gp.dmask, (size_t) dense_max, scale, l.sinks,
                        gp.sP, ldS, gp.s, nkr);
        part(gp, "attn: mask and softmax", Tp);
        const bool ok =
            !gp.blas
                ? k::rdna_gemm_f16_nn(K, KR, KL, nk8, gp.sP, ldS, ts * H, gp.o + (size_t) t0 * H * KL, KL, one, zero,
                                      gp.s)
                : (lt_on && lt::gemm_n(gp.s, K, KR, KL, nk8, gp.sP, ldS, ts * H, gp.o + (size_t) t0 * H * KL, KL, true)) ||
                      cublasGemmEx(gp.blas, CUBLAS_OP_N, CUBLAS_OP_N, KL, ts * H, nk8, &one, K, CUDA_R_16F, KR, gp.sP,
                                   CUDA_R_16F, ldS, &zero, gp.o + (size_t) t0 * H * KL, CUDA_R_32F, KL,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
        part(gp, "attn: values GEMM", Tp);
        return ok;
    }

    // A prompt sub-batch's attention over its tokens' picks past the dense span (tokens t0 .. t0 + ts - 1 of an indexed
    // layer, their keys in gp.keys): the pools any of them picks, their cache rows gathered in gp.kbuf, then
    // attn_prompt's GEMMs over those rows with each token's picks as the mask.  false: more rows than the dense
    // path's buffers hold (the caller's gathering kernel instead).  (gp.score: the pools' ranks and their list here)
    bool attn_sparse(Layer& l, Gpu& gp, int t0, int ts, int64_t p0, float scale, Deq& dq, int limit) {
        const int H = l.H, KR = g.kv_row(), KL = g.kv_lora, KP = g.ix_kpool, maxk = g.ix_top_k + KP;
        const int64_t k1 = p0 + t0 + ts;
        const int n_pool = (int) ((k1 - 1) / KP + 1);
        int *col = (int*) gp.score, *list = col + n_pool, *dn = list + n_pool;
        if ((size_t) 2 * n_pool + 1 > (size_t) kSub * (size_t) (o.max_ctx / KP + 1)) return false;
        k::ix_union(gp.keys + (size_t) t0 * maxk, maxk, gp.knk + t0, ts, KP, n_pool, col, list, dn, gp.s);
        int np = 0;
        if (cudaMemcpyAsync(&np, dn, sizeof(int), cudaMemcpyDeviceToHost, gp.s) != cudaSuccess ||
            cudaStreamSynchronize(gp.s) != cudaSuccess)
            return false;
        const int rows = np * KP, rows8 = pad8() && (size_t) (rows + 7) / 8 * 8 <= deq_rows() ? (rows + 7) / 8 * 8 : rows,
                  ldS = (rows8 + 7) / 8 * 8;
        if (sparse_stat) {
            long long m = sp_st[3].load();
            while (rows > m && !sp_st[3].compare_exchange_weak(m, rows)) {}
        }
        if (rows <= 0 || rows > limit || rows > dense_max || (size_t) rows > deq_rows() ||
            (size_t) ts * H * ldS > gp.sS_n) {
            if (sparse_stat) sp_st[2] += 1;
            return false;
        }
        if (sparse_stat) {
            sp_st[0] += 1;
            sp_st[1] += rows;
        }
        dq.base = -1;   // (kbuf's dequantized rows are gone)
        // (KV streaming: l.res the ring, a row outside it read from the host's copy - the same bits; else as before)
        spill_need(l, gp, nullptr, 0, nullptr, 0, list, KP, (int) k1, 0, np);
        if (kv_fmt != kv::KvFmt::F16) k::kv_deq(l.kv, l.res, KL, g.rope, 0, rows, gp.kbuf, gp.s, list, KP, (int) k1, l.hs(), (int) kv_fmt);
        else k::kv_gather(l.kv, l.res, KR, 0, rows, gp.kbuf, gp.s, list, KP, (int) k1, l.hs());
        if (rows8 > rows &&
            cudaMemsetAsync(gp.kbuf + (size_t) rows * KR, 0, sizeof(uint16_t) * (rows8 - rows) * KR, gp.s) != cudaSuccess)
            return false;
        k::to_f16(gp.qcat + (size_t) t0 * H * KR, KR, ts * H, KR, gp.xh16, KR, gp.s);
        const float one = 1.0f, zero = 0.0f;
        if (!gp.blas) {
            if (!k::rdna_gemm_f16_tn(gp.kbuf, KR, rows8, KR, gp.xh16, KR, ts * H, gp.sS, ldS, one, zero, gp.s))
                return false;
        } else if (cublasGemmEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows8, ts * H, KR, &one, gp.kbuf, CUDA_R_16F, KR,
                                gp.xh16, CUDA_R_16F, KR, &zero, gp.sS, CUDA_R_32F, ldS, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return false;
        k::dsa_mask_list(gp.keys + (size_t) t0 * maxk, maxk, gp.knk + t0, ts, col, KP, rows, gp.dmask, (size_t) dense_max,
                         gp.s);
        k::attn_softmax(gp.sS, ldS, ts, H, rows8, 0, gp.pos + t0, -1, gp.dmask, (size_t) dense_max, scale, l.sinks, gp.sP,
                        ldS, gp.s, rows);
        if (!gp.blas)
            return k::rdna_gemm_f16_nn(gp.kbuf, KR, KL, rows8, gp.sP, ldS, ts * H, gp.o + (size_t) t0 * H * KL, KL,
                                       one, zero, gp.s);
        return cublasGemmEx(gp.blas, CUBLAS_OP_N, CUBLAS_OP_N, KL, ts * H, rows8, &one, gp.kbuf, CUDA_R_16F, KR, gp.sP,
                            CUDA_R_16F, ldS, &zero, gp.o + (size_t) t0 * H * KL, CUDA_R_32F, KL, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    }

    // A prompt sub-batch's indexer scores (tokens t0 .. t0 + ts - 1 against the pools [0, n_pool)) as GEMMs over slabs
    // of the pools, the heads summed by ix_reduce -> gp.score as ix_score's.  pk16: the pooled keys in F16 (ix_gemm 16).
    // false: not taken here (the caller's ix_score instead)
    bool ix_score_gemm(Layer& l, Gpu& gp, int t0, int ts, int n_pool, int npool_ld, const uint16_t* pk16) {
        const int D = g.ix_dim, IH = g.ix_heads, rows = ts * IH;
        const int cap = (int) std::min<size_t>(gp.sS_n / (size_t) rows, (size_t) 1 << 30) / 8 * 8;
        if (cap < 8) return false;
        const float one = 1.0f, zero = 0.0f;
        const float* q = gp.iq + (size_t) t0 * IH * D;
        if (ix_gemm == 16) k::to_f16(q, D, rows, D, gp.xh16, D, gp.s);
        for (int g0 = 0; g0 < n_pool; g0 += cap) {
            const int n = std::min(cap, n_pool - g0), ld = (n + 7) / 8 * 8;
            const bool ok =
                !gp.blas
                    ? (ix_gemm == 16
                           ? k::rdna_gemm_f16_tn(pk16 + (size_t) g0 * D, D, n, D, gp.xh16, D, rows, gp.sS, ld, one,
                                                 zero, gp.s)
                           : k::rdna_gemm_f32_tn(l.pooled + (size_t) g0 * D, D, n, D, q, D, rows, gp.sS, ld, one,
                                                 zero, gp.s))
                    : (ix_gemm == 16
                           ? cublasGemmEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, D, &one, pk16 + (size_t) g0 * D,
                                          CUDA_R_16F, D, gp.xh16, CUDA_R_16F, D, &zero, gp.sS, CUDA_R_32F, ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS
                           : cublasSgemm(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, D, &one, l.pooled + (size_t) g0 * D,
                                         D, q, D, &zero, gp.sS, ld) == CUBLAS_STATUS_SUCCESS);
            if (!ok) return false;
            k::ix_reduce(gp.sS, (size_t) ld, gp.wt + (size_t) t0 * IH, ts, IH, gp.pos + t0, g.ix_kpool, g0, n, gp.score,
                         (size_t) npool_ld, gp.s);
        }
        return true;
    }

    // A trunk layer's attention half: the hyper-connections' pre-mix, the norm, attn_core, the post-mix
    // (tensor parallel: member tpm's partial output summed over the members - sync v - before the post-mix)
    bool attention(Layer& l, Gpu& gp, int T, int64_t p0, std::string& err, int tpm = -1, unsigned v = 0,
                   const float* next_fn = nullptr) {
        const int E = g.n_embd;
        cudaStream_t s = gp.s;
        if (inject) k::set_mix_out(gp.rl);
        // (xa's int8 rows from the mix's own launch: the stream's GEMVs', and the side stream's where the layer forks)
        const bool f8 = q8f(T), af8 = !l.ix && T <= W && gp.atf && gp.s4 != nullptr && !dump && !inject;
        const bool pr = gp.hc_part_ready && !dump && !inject;
        gp.hc_part_ready = false;
        const bool xa_pre = k::hc_pre(gp.x, T, g.hc, E, l.hca_fn, l.hca_scale, l.hca_base, g.eps, g.hc_eps, g.hc_mag, gp.xa,
                                      gp.post, s, l.attn_norm, g.eps, hc_el(),
                                      q8o(f8, gp.xq, gp.xd, af8 ? gp.xq4 : nullptr, af8 ? gp.xd4 : nullptr), pr);
        if (inject) {
            k::set_mix_out(nullptr);
            ref_cmp("hc_mixes", l.il, gp, gp.rl, (size_t) T * 2 * g.hc, T);
        }
        dbg("attn_norm", l.il, gp, gp.xa, T, E);
        if (inject) ref_cmp("attn_norm", l.il, gp, gp.xa, (size_t) T * E, T);
        if (!attn_core(l, gp, T, p0, err, tpm, v, false, xa_pre)) return false;
        if (tpm >= 0) {
            mark(tpm, gp, l.il, 1);
            all_reduce(tpm, gp, T, v, &l, 1);
            mark(tpm, gp, l.il, 2);
        }
        hc_post_write(gp, gp.x, gp.y, T, gp.post, l.post_attn, tpm, next_fn, dump || inject ? gp.cur : nullptr, true);
        if (dump || inject) {   // (the normed output where the read-outs look for it)
            cudaMemcpyAsync(gp.y, gp.cur, sizeof(float) * T * E, cudaMemcpyDeviceToDevice, s);
            dbg("attn_out", l.il, gp, gp.y, T, E);
        }
        dbg("hc_attn_out", l.il, gp, gp.x, T, (size_t) g.hc * E);
        return true;
    }
    // The attention itself (the trunk's layers and the MTP block's): xa [T][E] -> y [T][E] (before its post norm)
    // (tensor parallel: member tpm's, v its attention's sync - ix_split's exchange goes by it; cache_only: the rows its
    //  caches keep of these positions - the latent rows, the indexer's - and no more)
    // (xa_pre: gp.xq / gp.xd - and a forked layer's gp.xq4 / gp.xd4 - hold xa's int8 rows already)
    bool attn_core(Layer& l, Gpu& gp, int T, int64_t p0, std::string& err, int tpm = -1, unsigned v = 0,
                   bool cache_only = false, bool xa_pre = false) {
        const int E = g.n_embd, H = l.H, KL = g.kv_lora, R = g.rope, KR = g.kv_row(), nope = g.nope();
        cudaStream_t s = gp.s;
        part0(gp);
        if (cache_only) {
            bool ok2 = l.ix ? mm_multi(gp, {{&l.kv_a, gp.kvr, (size_t) KR}, {&l.ix_k, gp.ik, (size_t) g.ix_dim}}, gp.xa, E, T)
                            : mm(gp, l.kv_a, gp.xa, E, T, gp.kvr, (size_t) KR);
            k::kv_store(gp.kvr, T, KL, R, l.kv_a_norm, g.eps, gp.pos, l.base, l.kv, l.res > 0 ? l.res : l.ring, s, (int) kv_fmt,
                        l.hs());
            if (l.res > 0) l.hi = std::max(l.hi, p0 + T);
            if (l.ix) {
                const int D = g.ix_dim, KP = g.ix_kpool;
                k::rmsnorm(gp.ik, D, T, D, l.ix_k_norm, g.eps, gp.ik, D, s);
                ok2 = ok2 && mm_multi(gp, {{&l.ix_val, gp.ivt, (size_t) 2 * D}, {&l.ix_gate, gp.ivt + D, (size_t) 2 * D}},
                                      gp.ik, D, T);
                k::store_rows(gp.ivt, T, 2 * D, l.ivg, ring, gp.pos, s, kv_8bit());
                const int64_t last = p0 + T - 1, g0 = p0 / KP, g1 = (last + 1) / KP;
                if (g1 > g0)
                    k::ix_pool(l.ivg, ring, (int) g0, (int) (g1 - g0), KP, D, l.ix_ape, l.ix_pnorm, g.eps, R, l.base,
                               l.pooled, s, kv_8bit());
            }
            if (!ok2) err = "layer " + std::to_string(l.il) + ": a GEMV the kernels do not take";
            return ok2;
        }
        // (a token window's layer without an indexer: the query's chain - q_a, its norm, q_b, the rotation, k_b - on the
        //  stream, the cache's row and the gate - kv_a and the gate's GEMVs, kv_store - beside it on the side stream,
        //  joined before the attention.  The same GEMVs a job each: the same sums.  HY4_ATTN_FORK=0: one launch, in line)
        const bool afork = !l.ix && T <= W && gp.atf && gp.s4 != nullptr && !dump && !inject;
        bool ok = true;
        if (afork) {
            Gpu gi = gp;
            gi.s = gp.s4;
            gi.xq = gp.xq4;
            gi.xd = gp.xd4;
            CK(cudaEventRecord(gp.evf, s));
            CK(cudaStreamWaitEvent(gp.s4, gp.evf, 0));
            ok = mm_multi(gi, {{&l.kv_a, gp.kvr, (size_t) KR}, {&l.gate, gp.g, (size_t) H * g.v_mla}}, gp.xa, E, T,
                          xa_pre);
            k::kv_store(gp.kvr, T, KL, R, l.kv_a_norm, g.eps, gp.pos, l.base, l.kv, l.res > 0 ? l.res : l.ring, gp.s4,
                        (int) kv_fmt, l.hs());
            CK(cudaEventRecord(gp.evj, gp.s4));
            ok = ok && mm(gp, l.q_a, gp.xa, E, T, gp.qa, (size_t) g.q_lora, 1.0f, xa_pre);
        } else {
            ok = l.ix ? mm_multi(gp, {{&l.q_a, gp.qa, (size_t) g.q_lora}, {&l.kv_a, gp.kvr, (size_t) KR},
                                      {&l.gate, gp.g, (size_t) H * g.v_mla}, {&l.ix_k, gp.ik, (size_t) g.ix_dim}},
                                 gp.xa, E, T, xa_pre)
                      : mm_multi(gp, {{&l.q_a, gp.qa, (size_t) g.q_lora}, {&l.kv_a, gp.kvr, (size_t) KR},
                                      {&l.gate, gp.g, (size_t) H * g.v_mla}}, gp.xa, E, T, xa_pre);
        }
        // (the token path, q8f: the norm writes qr's int8 rows for q_b - and for the forked indexer's ix_q_b beside it)
        const bool f8 = q8f(T);
        const bool fork8 = l.ix && T <= W && gp.ixf && gp.s4 != nullptr && !dump && !inject;
        const bool qr_pre = k::rmsnorm(gp.qa, g.q_lora, T, g.q_lora, l.q_a_norm, g.eps, gp.qr, g.q_lora, s,
                                       q8o(f8, gp.xq, gp.xd, fork8 ? gp.xq4 : nullptr, fork8 ? gp.xd4 : nullptr));
        dbg("q_resid", l.il, gp, gp.qr, T, g.q_lora);
        if (inject) ref_cmp("q_resid", l.il, gp, gp.qr, (size_t) T * g.q_lora, T);
        // (a token window's indexer on its own stream from here - HY4_IX_FORK=0: in line.  Both chains are short kernels,
        //  each waiting for the one before it; side by side the layer waits for the longer one only.  The same kernels
        //  on the same inputs: the same picks)
        const bool fork = l.ix && T <= W && gp.ixf && gp.s4 != nullptr && !dump && !inject;
        if (fork) {
            CK(cudaEventRecord(gp.evf, s));
            CK(cudaStreamWaitEvent(gp.s4, gp.evf, 0));
        }
        ok = ok && mm(gp, l.q_b, gp.qr, g.q_lora, T, gp.q, (size_t) H * g.k_mla, 1.0f, qr_pre);
        part(gp, "attn: q_a, kv_a, gate, q_b", T);
        if (!afork)
            k::kv_store(gp.kvr, T, KL, R, l.kv_a_norm, g.eps, gp.pos, l.base, l.kv, l.res > 0 ? l.res : l.ring, s, (int) kv_fmt,
                        l.hs());
        if (df.on && df.tp_shadow && tpm == 0 && !l.ext) {
            const int dsl = df.slot(l.il);
            if (dsl >= 0) {
                const size_t rb = kv_rb();
                uint8_t* dst = df.h_kv + ((size_t) dsl * (size_t) Tc + (size_t) gp.row0) * rb;
                if (t_tp_cap && T <= W)
                    k::kv_copy_rows((const uint8_t*) l.kv, dst, gp.pos, T, rb, s);
                else
                    CK(cudaMemcpyAsync(dst, (const uint8_t*) l.kv + (size_t) p0 * rb, (size_t) T * rb,
                                       cudaMemcpyDeviceToHost, s));
            }
        }
        if (l.res > 0) l.hi = std::max(l.hi, p0 + T);
        Deq dq;
        // q: q_pe rotated in place, q_nope into the latent space through k_b, both side by side in qcat
        // (the token path, q8f: the rotation, the nope part's int8 rows for k_b and the rotated columns' copy in one
        //  launch - else the three)
        const bool kb_pre = f8 && l.k_b.k == nope && l.k_b.type != kF32 && l.k_b.type != kBF16 &&
                            k::rope_q8_copy(gp.q, T, H, g.k_mla, nope, R, gp.pos, l.base, gp.qcat, (size_t) KR, KL,
                                            q8o(true, gp.xq, gp.xd), s);
        if (!kb_pre) k::rope(gp.q, T, H, g.k_mla, (size_t) H * g.k_mla, nope, R, gp.pos, l.base, s);
        dbg("q_pe", l.il, gp, gp.q, (size_t) T * H, g.k_mla, R, nope);
        ok = ok && mm_heads(gp, l.k_b, gp.q, (size_t) H * g.k_mla, g.k_mla, T, H, gp.qcat, (size_t) H * KR, KR, kb_pre);
        if (!kb_pre) k::copy_cols(gp.q + nope, g.k_mla, gp.qcat + KL, KR, T * H, R, s);
        part(gp, "attn: kv store, rope, k_b", T);
        const float scale = 1.0f / std::sqrt((float) g.k_mla);
        // (the token path, q8f: the attention's combine writes its output's int8 rows for v_b - where one call makes
        //  the window's rows and v_b reads KL = 512 quantized values a head)
        const bool vb8 = f8 && KL == 512 && l.v_b.k == KL && l.v_b.type != kF32 && l.v_b.type != kBF16;
        bool vb_pre = false;
        bool ix_joined = true;
        if (l.ix) {
            // the indexer: its query, the window's pooling rows, the groups they complete, every token's picks
            const int D = g.ix_dim, IH = g.ix_heads, KP = g.ix_kpool;
            const int npool_ld = (int) (o.max_ctx / KP + 1), maxk = g.ix_top_k + KP;
            const int top = g.ix_top_k / KP - 1;
            // When every token in the window sees <= top pools (pos < ix_top_k), ix_select deterministically picks all
            // positions [0..pos] without reading scores; skip query-side indexer GEMVs (ix_q_b, rope(iq), ix_proj,
            // ix_score) while still updating l.ivg/l.pooled on s4 so longer context transitions seamlessly.
            const bool ix_all = !dump && !inject && !ix_check && !hs_capturing &&
                                (t_tp_cap ? t_tp_cap_ix_all : ((p0 + T - 1) / KP <= top));
            const bool ix_fast = ix_all && T <= W && !l.wrapped();
            Gpu gi = gp;   // (the indexer's view: its stream and its GEMVs' int8 scratch when forked, else gp's)
            if (fork) {
                gi.s = gp.s4;
                gi.xq = gp.xq4;
                gi.xd = gp.xd4;
            }
            const cudaStream_t si = gi.s;
            bool joined = !fork;
            ix_joined = joined;
            if (!ix_all) {
                // (forked: qr's int8 rows are the norm's second copy; ik's are its norm's own, forked or not)
                ok = ok && mm(gi, l.ix_q_b, gp.qr, g.q_lora, T, gp.iq, (size_t) IH * D, 1.0f, fork && fork8 && qr_pre);
                k::rope(gp.iq, T, IH, D, (size_t) IH * D, D - R, R, gp.pos, l.base, si);
            }
            const bool ik_pre = k::rmsnorm(gp.ik, D, T, D, l.ix_k_norm, g.eps, gp.ik, D, si, q8o(f8, gi.xq, gi.xd));
            dbg("indexer_k", l.il, gp, gp.ik, T, D);
            ok = ok && mm_multi(gi, {{&l.ix_val, gp.ivt, (size_t) 2 * D}, {&l.ix_gate, gp.ivt + D, (size_t) 2 * D}}, gp.ik,
                                D, T, ik_pre);
            dbg("indexer_gate", l.il, gp, gp.ivt, T, 2 * D, D, D);
            dbg("indexer_q", l.il, gp, gp.iq, T, (size_t) IH * D);
            k::store_rows(gp.ivt, T, 2 * D, l.ivg, ring, gp.pos, si, kv_8bit());
            // the groups whose last member is in the window: [p0 / KP, (last + 1) / KP)
            const int64_t last = p0 + T - 1, g0 = p0 / KP, g1 = (last + 1) / KP;
            if (t_tp_cap && T <= W)
                k::ix_pool_dev(l.ivg, ring, gp.pos, T, KP, D, l.ix_ape, l.ix_pnorm, g.eps, R, l.base, l.pooled, si,
                               kv_8bit());
            else if (g1 > g0)
                k::ix_pool(l.ivg, ring, (int) g0, (int) (g1 - g0), KP, D, l.ix_ape, l.ix_pnorm, g.eps, R, l.base,
                           l.pooled, si, kv_8bit());
            if (!ix_all) {
                ok = ok && mm(gi, l.ix_proj, gp.xa, E, T, gp.wt, IH, 1.0f / std::sqrt((float) D * IH));
                dbg("indexer_weights", l.il, gp, gp.wt, T, IH);
            }
            if (!kv_8bit()) dbg("indexer_pool_k", l.il, gp, l.pooled, (size_t) g1, D);
            part(gp, "attn: the indexer's projections and pools", T);
            // the prompt path's scores as GEMMs past ix_gemm_from (ix_score_gemm): the pooled keys in F16 for them -
            // an 8-bit cache's are, an F32 cache's rounded into wband once a call (the pools the chunk sees)
            const bool gemm = !ix_all && ix_gemm != 0 && T > W && p0 + T > (int64_t) ix_gemm_from &&
                              (ix_gemm == 16 || !kv_8bit()) &&
                              (kv_8bit() || ix_gemm == 32 || (size_t) (last / KP + 1) * D <= gp.wband_n);
            const uint16_t* pk16 = (const uint16_t*) l.pooled;
            if (gemm && ix_gemm == 16 && !kv_8bit()) {
                k::to_f16(l.pooled, D, (int) (last / KP), D, gp.wband, D, s);
                pk16 = gp.wband;
            }
            // a sub-batch's picks (tokens t0 .. t0 + ts - 1, each seeing more than `top` pools): scores, then the top
            auto pick = [&](int t0, int ts) {
                if (ix_fast) {
                    // Contiguous [0..pos[t]]: set knk[t] = pos[t] + 1 only; skip ix_select key writes completely.
                    k::pos_plus1(gp.pos + t0, ts, gp.knk + t0, s);
                    return;
                }
                if (ix_all) {
                    // Direct contiguous selection on main stream s (independent of s4's pool update!)
                    k::ix_select(gp.score, npool_ld, ts, gp.pos + t0, KP, top, gp.keys + (size_t) t0 * maxk, maxk,
                                 gp.knk + t0, s);
                    return;
                }
                const int n_pool = (t_tp_cap && T <= W)
                                       ? t_tp_cap_npool
                                       : ((hs_capturing && T <= W) ? hs_cap_npool : (int) ((p0 + t0 + ts - 1) / KP));
                const bool by_gemm = gemm && p0 + t0 >= (int64_t) ix_gemm_from &&
                                     ix_score_gemm(l, gp, t0, ts, n_pool, npool_ld, pk16);
                if (by_gemm && ix_check) {   // (HY4_IX_CHECK: the GEMMs' picks against ix_score's own, counted)
                    std::vector<int> a((size_t) ts * maxk), b((size_t) ts * maxk), na((size_t) ts), nb((size_t) ts);
                    auto picks = [&](std::vector<int>& kk, std::vector<int>& nn) {
                        k::ix_select(gp.score, npool_ld, ts, gp.pos + t0, KP, top, gp.keys + (size_t) t0 * maxk, maxk,
                                     gp.knk + t0, s);
                        cudaMemcpyAsync(kk.data(), gp.keys + (size_t) t0 * maxk, sizeof(int) * kk.size(),
                                        cudaMemcpyDeviceToHost, s);
                        cudaMemcpyAsync(nn.data(), gp.knk + t0, sizeof(int) * nn.size(), cudaMemcpyDeviceToHost, s);
                        cudaStreamSynchronize(s);
                    };
                    k::ix_score(gp.iq + (size_t) t0 * IH * D, gp.wt + (size_t) t0 * IH, ts, IH, D, l.pooled,
                                gp.pos + t0, KP, n_pool, gp.score, npool_ld, s, kv_8bit());
                    picks(b, nb);
                    ix_score_gemm(l, gp, t0, ts, n_pool, npool_ld, pk16);
                    picks(a, na);
                    for (int t = 0; t < ts; ++t) {
                        const int* x = a.data() + (size_t) t * maxk;
                        const int* y = b.data() + (size_t) t * maxk;
                        int i = 0, j = 0, same = 0;   // (both in position order)
                        while (i < na[(size_t) t] && j < nb[(size_t) t])
                            if (x[i] == y[j]) ++same, ++i, ++j;
                            else if (x[i] < y[j]) ++i;
                            else ++j;
                        ix_chk[0] += 1;
                        ix_chk[1] += same != nb[(size_t) t];
                        ix_chk[2] += nb[(size_t) t];
                        ix_chk[3] += nb[(size_t) t] - same;
                    }
                }
                // (AMD RDNA 3 / 4, the prompt path past ix_gemm_from: the scores on the matrix cores - HY4_IX_WMMA=0 off)
                const bool by_wmma = !by_gemm && T > W && p0 + t0 >= (int64_t) ix_gemm_from &&
                                     k::ix_score_wmma(gp.iq + (size_t) t0 * IH * D, gp.wt + (size_t) t0 * IH, ts, IH, D,
                                                      l.pooled, gp.pos + t0, KP, n_pool, gp.score, npool_ld, si, kv_8bit());
                if (!by_gemm && !by_wmma)
                    k::ix_score(gp.iq + (size_t) t0 * IH * D, gp.wt + (size_t) t0 * IH, ts, IH, D, l.pooled,
                                gp.pos + t0, KP, n_pool, gp.score, npool_ld, si, kv_8bit(), ix_check ? 0 : top);
                k::ix_select(gp.score, npool_ld, ts, gp.pos + t0, KP, top, gp.keys + (size_t) t0 * maxk, maxk,
                             gp.knk + t0, si);
            };
            // (NVIDIA, the prompt path: the sub-batches [fl_a, fl_b) waiting for one attn_flash launch - attend; a
            //  sub-batch's 64 tokens are 64 blocks, too few for the GPU)
            const bool fl_on = T > W && !l.wrapped() && H % 32 == 0 && flash_on() &&
                               ((int) kv_fmt < 2 || flash_4bit_on());
            int fl_a = 0, fl_b = 0;
            auto flush_flash = [&] {
                if (fl_b > fl_a &&
                    !k::attn_flash(gp.qcat + (size_t) fl_a * H * KR, fl_b - fl_a, H, KL, R, l.kv, 0,
                                   gp.keys + (size_t) fl_a * maxk, maxk, gp.knk + fl_a, gp.pos + fl_a, 0, scale, l.sinks,
                                   gp.o + (size_t) fl_a * H * KL, s, (int) kv_fmt)) {
                    err = "layer " + std::to_string(l.il) + ": attn_flash did not take the prompt's picks";
                    ok = false;
                }
                fl_a = fl_b = 0;
            };
            // (the matrix cores' attention, AMD: the sub-batches [wm_a, wm_b) waiting for one launch - attend)
            const bool wm_on = T > W && k::attn_wmma_on();
            int wm_a = 0, wm_b = 0;
            auto flush_wmma = [&] {
                if (wm_b > wm_a &&
                    !k::attention_wmma(gp.qcat + (size_t) wm_a * H * KR, wm_b - wm_a, H, KL, R, l.kv, 0,
                                       gp.keys + (size_t) wm_a * maxk, maxk, gp.knk + wm_a, scale, l.sinks,
                                       gp.o + (size_t) wm_a * H * KL, s, (int) kv_fmt))
                    for (int a = wm_a; a < wm_b; a += kSub)   // (not taken: the gathering kernel, a sub-batch's ws each)
                        k::attention(gp.qcat + (size_t) a * H * KR, std::min(kSub, wm_b - a), H, KL, R, l.kv, 0,
                                     gp.keys + (size_t) a * maxk, maxk, nullptr, gp.knk + a, maxk, scale, l.sinks,
                                     gp.ws, gp.o + (size_t) a * H * KL, s, (int) kv_fmt);
                wm_a = wm_b = 0;
            };
            // ... its attention over them
            auto attend = [&](int t0, int ts) {
                // (the DFly2 drafter reads this layer's picks of the last accepted position: a token window's rows, a
                //  prompt chunk's last - the keys are final here, split over the cards or not)
                const int dsl = df.on && (T <= W || t0 + ts == T) ? df.slot(l.il) : -1;
                if (dsl >= 0) {
                    if (ix_fast) {
                        if (tp <= 1 || tpm == 0) {
                            df.snap_p0 = p0;
                            df.snap_T = T;
                            df.tp_snap_nr = 0;
                        }
                    } else {
                        ok = ok && dfly_snap(dsl, gp, T, p0, err, tpm);
                    }
                }
                const int64_t span = p0 + t0 + ts;
                if (fl_on) {   // (every token over its own picks: one launch for the sub-batches in a row)
                    if (fl_b != t0) flush_flash();
                    if (fl_b == fl_a) fl_a = t0;
                    fl_b = t0 + ts;
                    return;
                }
                if (T > W && sparse_attn && sparse_frac > 0 && span > kDenseBase && span <= dense_max &&
                    attn_sparse(l, gp, t0, ts, p0, scale, dq, (int) (span * sparse_frac / 100)))
                    return;
                if (T > W && attn_prompt(l, gp, t0, ts, p0, false, scale, dq)) return;
                // (AMD RDNA 3 / 4: the picks' attention on the matrix cores - past the dense span alone, within
                //  rounding of the gathering kernel's sums; HY4_ATTN_WMMA=0: that kernel.  Consecutive sub-batches
                //  wait to go in one launch - a block a token, a sub-batch's 64 left most of the GPU idle; the
                //  picks of each stay in its own rows of gp.keys, nothing reads gp.o before flush_wmma)
                if (T > W && !sparse_attn && !l.wrapped() && wm_on) {
                    if (wm_b != t0) flush_wmma();
                    if (wm_b == wm_a) wm_a = t0;
                    wm_b = t0 + ts;
                    return;
                }
                if (T > W && sparse_attn) {
                    // (pieces of the sub-batch: fewer tokens pick fewer pools between them; a piece whose rows do
                    //  not fit is halved, the last resort the gathering kernel)
                    std::vector<std::pair<int, int>> todo;
                    for (int a = ts - (ts - 1) % sparse_sub - 1; a >= 0; a -= sparse_sub)
                        todo.push_back({t0 + a, std::min(sparse_sub, ts - a)});
                    while (!todo.empty()) {
                        const std::pair<int, int> pc = todo.back();
                        todo.pop_back();
                        if (attn_sparse(l, gp, pc.first, pc.second, p0, scale, dq, dense_max)) continue;
                        if (pc.second >= 16) {
                            const int h1 = pc.second / 2;
                            todo.push_back({pc.first + h1, pc.second - h1});
                            todo.push_back({pc.first, h1});
                            continue;
                        }
                        if (l.wrapped()) {   // (KV streaming: the piece's picked rows once each, as below)
                            spill_need(l, gp, gp.keys + (size_t) pc.first * maxk, maxk, gp.knk + pc.first, pc.second,
                                       nullptr, 1, 0, 0, 0);
                            k::kv_pick_union(l.kv, l.res, kv_rb(), gp.keys + (size_t) pc.first * maxk, maxk,
                                             gp.knk + pc.first, pc.second, gp.pslot, gp.pcount, gp.plist, gp.pkeys,
                                             gp.kpick, s, l.hs());
                            k::attention(gp.qcat + (size_t) pc.first * H * KR, pc.second, H, KL, R, gp.kpick, 0,
                                         gp.pkeys, maxk, nullptr, gp.knk + pc.first, maxk, scale, l.sinks, gp.ws,
                                         gp.o + (size_t) pc.first * H * KL, s, (int) kv_fmt);
                            continue;
                        }
                        k::attention(gp.qcat + (size_t) pc.first * H * KR, pc.second, H, KL, R, l.kv, 0,
                                     gp.keys + (size_t) pc.first * maxk, maxk, nullptr, gp.knk + pc.first, maxk, scale,
                                     l.sinks, gp.ws, gp.o + (size_t) pc.first * H * KL, s, (int) kv_fmt);
                    }
                    return;
                }
                if (l.wrapped() && ts > 1) {
                    // (KV streaming, several tokens: each picked position's row fetched once - the ring's or the
                    //  host's -, the same kernel over them through the keys' rows there, in the same order)
                    spill_need(l, gp, gp.keys + (size_t) t0 * maxk, maxk, gp.knk + t0, ts, nullptr, 1, 0, 0, 0);
                    k::kv_pick_union(l.kv, l.res, kv_rb(), gp.keys + (size_t) t0 * maxk, maxk, gp.knk + t0, ts, gp.pslot,
                                     gp.pcount, gp.plist, gp.pkeys, gp.kpick, s, l.hs());
                    {
                        const bool vo = vb8 && t0 == 0 && ts == T;
                        k::attention(gp.qcat + (size_t) t0 * H * KR, ts, H, KL, R, gp.kpick, 0, gp.pkeys, maxk, nullptr,
                                     gp.knk + t0, maxk, scale, l.sinks, gp.ws, gp.o + (size_t) t0 * H * KL, s, (int) kv_fmt,
                                     q8o(vo, gp.xq, gp.xd));
                        vb_pre = vb_pre || vo;
                    }
                    return;
                }
                if (l.wrapped()) {
                    // (one token: its picked rows side by side)
                    spill_need(l, gp, gp.keys + (size_t) t0 * maxk, maxk, gp.knk + t0, ts, nullptr, 1, 0, 0, 0);
                    k::kv_pick(l.kv, l.res, kv_rb(), gp.keys + (size_t) t0 * maxk, maxk, gp.knk + t0, ts, gp.kpick, s,
                               l.hs());
                    {
                        const bool vo = vb8 && t0 == 0 && ts == T;
                        k::attention(gp.qcat + (size_t) t0 * H * KR, ts, H, KL, R, gp.kpick, 0, nullptr, 0, gp.plo,
                                     gp.knk + t0, maxk, scale, l.sinks, gp.ws, gp.o + (size_t) t0 * H * KL, s, (int) kv_fmt,
                                     q8o(vo, gp.xq, gp.xd));
                        vb_pre = vb_pre || vo;
                    }
                    return;
                }
                {
                    const bool vo = vb8 && t0 == 0 && ts == T;
                    k::attention(gp.qcat + (size_t) t0 * H * KR, ts, H, KL, R, l.kv, 0,
                                 ix_fast ? nullptr : (gp.keys + (size_t) t0 * maxk), ix_fast ? 0 : maxk,
                                 nullptr, gp.knk + t0, maxk, scale, l.sinks, gp.ws, gp.o + (size_t) t0 * H * KL, s,
                                 (int) kv_fmt, q8o(vo, gp.xq, gp.xd));
                    vb_pre = vb_pre || vo;
                }
            };
            // (ix_split: every sub-batch past `top` pools from the first token on, and a pool's number in 16 bits)
            const bool split = tpm >= 0 && tp > 1 && ix_split && !ix_check && tp_ixw && tp_ixf && T > W &&
                               p0 >= (int64_t) (top + 1) * KP && p0 + T > (int64_t) ix_split_from &&
                               (int64_t) o.max_ctx / KP < 65536 && gp.row0 + T <= Tc && top <= ixw_ld;
            if (split) {
                // member j's sub-batches: [j nsb / tp, (j + 1) nsb / tp) - its rows' picks made here, packed into the
                // host's rows (gp.row0 on), its flag v; then every other member's unpacked once its flag says v
                const int nsb = (T + kSub - 1) / kSub;
                auto rows = [&](int j, int& a, int& b) {
                    a = std::min(T, (int) ((int64_t) j * nsb / tp) * kSub);
                    b = std::min(T, (int) ((int64_t) (j + 1) * nsb / tp) * kSub);
                };
                uint16_t* wire = tp_ixw + (size_t) gp.row0 * ixw_ld;
                int a = 0, b = 0;
                rows(tpm, a, b);
                for (int t0 = a; t0 < b; t0 += kSub) pick(t0, std::min(kSub, b - t0));
                if (b > a)
                    k::ix_pack(gp.keys + (size_t) a * maxk, maxk, b - a, gp.pos + a, KP, top, wire + (size_t) a * ixw_ld,
                               ixw_ld, s);
                k::set_flag(tp_ixf + (size_t) tpm * kLine, v, s);
                for (int j = 0; j < tp; ++j) {
                    if (j == tpm) continue;
                    rows(j, a, b);
                    k::wait_flag(tp_ixf + (size_t) j * kLine, v, s);
                    if (b > a)
                        k::ix_unpack(wire + (size_t) a * ixw_ld, ixw_ld, b - a, gp.pos + a, KP, top,
                                     gp.keys + (size_t) a * maxk, maxk, gp.knk + a, s);
                }
                part(gp, "attn: the indexer's scores and picks", T);
                for (int t0 = 0; t0 < T; t0 += kSub) attend(t0, std::min(kSub, T - t0));
                flush_flash();
                flush_wmma();
                part(gp, "attn: gathering kernel", T);
            } else {
                for (int t0 = 0; t0 < T; t0 += kSub) {   // (the scores of kSub tokens at a time)
                    const int ts = std::min(kSub, T - t0);
                    // the picks are every pool the tokens see until a token sees more than `top` of them
                    const bool all = (p0 + t0 + ts - 1) / KP <= top;
                    if (T > W && all &&
                        ((fl_on && k::attn_flash(gp.qcat + (size_t) t0 * H * KR, ts, H, KL, R, l.kv, 0, nullptr, 0,
                                                 nullptr, gp.pos + t0, 0, scale, l.sinks, gp.o + (size_t) t0 * H * KL, s,
                                                 (int) kv_fmt)) ||
                         attn_prompt(l, gp, t0, ts, p0, true, scale, dq))) {
                        // (made there too where the DFly2 drafter needs this layer's picks: see attend)
                        const int dsl = df.on && t0 + ts == T ? df.slot(l.il) : -1;
                        if (dsl >= 0) {
                            pick(t0, ts);
                            ok = ok && dfly_snap(dsl, gp, T, p0, err, tpm);
                        }
                        continue;
                    }
                    pick(t0, ts);
                    part(gp, "attn: the indexer's scores and picks", T);
                    if (!joined && !ix_all) {   // (the indexer forked - a token window: its picks made, the attention after them)
                        CK(cudaEventRecord(gp.evj, gp.s4));
                        CK(cudaStreamWaitEvent(s, gp.evj, 0));
                        joined = true;
                        ix_joined = true;
                    }
                    attend(t0, ts);
                    part(gp, "attn: gathering kernel", T);
                }
                flush_flash();
                flush_wmma();
                part(gp, "attn: gathering kernel", T);
            }
            if (sparse_stat && T > W && sparse_attn && p0 + T > dense_max)
                std::fprintf(stderr, "SPARSE layer %d to %lld: %lld sub-batches over %lld rows, %lld not taken, most %lld\n",
                             l.il, (long long) (p0 + T), sp_st[0].load(), sp_st[1].load(), sp_st[2].load(),
                             sp_st[3].load());
            if (gemm && ix_check)
                std::fprintf(stderr, "IXCHK layer %d to %lld: %lld tokens, %lld with another pick; %lld picks, %lld other\n",
                             l.il, (long long) (p0 + T), ix_chk[0].load(), ix_chk[1].load(), ix_chk[2].load(),
                             ix_chk[3].load());
        } else if (l.ext) {   // (a DFly2 draft layer: the drafter's lists over its trunk layer's cache; T <= W)
            if (afork) CK(cudaStreamWaitEvent(s, gp.evj, 0));   // (the cache's rows and the gate: before the attention)
            if (l.res > 0) {
                // (tiered: the drafter's picked rows may live in the ring or in host; gather them, then attend the
                //  staging rows with the same per-token lists - kv_pick is host-aware through l.hs())
                k::kv_pick(l.kv, l.res, kv_rb(), df.cur_keys, df.ldk, df.cur_nk, T, df.pick, s, l.hs());
                k::attention(gp.qcat, T, H, KL, R, df.pick, 0, nullptr, 0, df.dplo, df.cur_nk, df.ldk, scale, l.sinks,
                             df.ws ? df.ws : gp.ws, gp.o, s, (int) kv_fmt);
            } else {
                k::attention(gp.qcat, T, H, KL, R, l.kv, 0, df.cur_keys, df.ldk, nullptr, df.cur_nk, df.ldk, scale, l.sinks,
                             df.ws ? df.ws : gp.ws, gp.o, s, (int) kv_fmt);
            }
        } else {
            if (afork) CK(cudaStreamWaitEvent(s, gp.evj, 0));   // (the cache's rows and the gate: before the attention)
            // (NVIDIA, the prompt path: the whole chunk's window attention in one attn_flash launch)
            const bool fl = T > W && !l.wrapped() && H % 32 == 0 && flash_on() &&
                            ((int) kv_fmt < 2 || flash_4bit_on()) &&
                            k::attn_flash(gp.qcat, T, H, KL, R, l.kv, l.ring, nullptr, 0, nullptr, gp.pos, g.n_swa, scale,
                                          l.sinks, gp.o, s, (int) kv_fmt);
            if (fl) part(gp, "attn: one pass (flash)", T);
            // (AMD RDNA, HY4_ATTN_WIN_WMMA=1: the same in one attn_wmma_kernel launch over each token's window)
            const bool wf = !fl && T > W && !l.wrapped() && (int) kv_fmt < 2 &&
                            k::attention_wmma_window(gp.qcat, T, H, KL, R, l.kv, l.ring, gp.pos, g.n_swa, scale, l.sinks,
                                                     gp.o, s, (int) kv_fmt);
            if (wf) part(gp, "attn: one pass (window, matrix cores)", T);
            for (int t0 = 0; !fl && !wf && t0 < T; t0 += kSub) {
                const int ts = std::min(kSub, T - t0);
                if (T > W && attn_prompt(l, gp, t0, ts, p0, false, scale, dq)) continue;
                const bool vo = vb8 && t0 == 0 && ts == T;
                k::attention(gp.qcat + (size_t) t0 * H * KR, ts, H, KL, R, l.kv, l.ring, nullptr, 0, gp.lo + t0,
                             gp.nk + t0, g.n_swa, scale, l.sinks, gp.ws, gp.o + (size_t) t0 * H * KL, s, (int) kv_fmt,
                             q8o(vo, gp.xq, gp.xd));
                vb_pre = vb_pre || vo;
                part(gp, "attn: gathering kernel", T);
            }
        }
        part0(gp);
        ok = ok && mm_heads(gp, l.v_b, gp.o, (size_t) H * KL, KL, T, H, gp.ob, (size_t) H * g.v_mla, g.v_mla, vb_pre);
        part(gp, "attn: v_b", T);
        dbg("attn_kqv", l.il, gp, gp.ob, T, (size_t) H * g.v_mla);
        if (inject) ref_cmp("attn_kqv", l.il, gp, gp.ob, (size_t) T * H * g.v_mla, T);
        const bool wo_pre = k::sigmoid_mul(gp.ob, gp.g, (size_t) T * H * g.v_mla, s,
                                           q8o(f8 && (H * g.v_mla) % 32 == 0 && l.wo.k == H * g.v_mla, gp.xq, gp.xd));
        dbg("attn_gated", l.il, gp, gp.ob, T, (size_t) H * g.v_mla);
        ok = ok && mm(gp, l.wo, gp.ob, (size_t) H * g.v_mla, T, gp.y, E, 1.0f, wo_pre);
        if (!ix_joined) {
            CK(cudaEventRecord(gp.evj, gp.s4));
            CK(cudaStreamWaitEvent(s, gp.evj, 0));
            ix_joined = true;
        }
        part(gp, "attn: gate and output", T);
        if (!ok) err = "layer " + std::to_string(l.il) + ": a GEMV the kernels do not take";
        return ok;
    }

    // A window's routed experts on the token path (T <= W): gp.lat's int8 rows through ds4_iq's plan (one token) or
    // grouped (a few) form, each token's weighted sum -> out [T][n_lat]; slot: the GPU's expert set (its weights in
    // gp.rw zeroed for the others)
    // (out_pre: where given and the token path fuses - q8f - the sum writes out's int8 rows into gp.xq / gp.xd for the
    //  up-projection that follows, and says so)
    //  lat_made: gp.x2q / gp.x2d hold gp.lat's int8 rows already - one token's row, a window's each twice)
    bool routed_token(Layer& l, Gpu& gp, int T, const int* slot, float* out, const unsigned long long* eptr = nullptr,
                      const int* who = nullptr, bool* out_pre = nullptr, bool lat_made = false) {
        const int lat = g.n_lat, ffe = l.ffe, nu = g.n_used;
        cudaStream_t s = gp.s;
        bool ok = true;
        const bool f8 = q8f(T);
        if (!lat_made && (T == 1 || !f8)) k::q8_rows(gp.lat, lat, T, lat, gp.xq, gp.xd, s);
        iq::Args a;
        a.tr[0] = l.tr[0];
        a.tr[1] = l.tr[1];
        a.tr[2] = l.tr[2];
        a.n_embd = lat;
        a.n_ff = ffe;
        a.limit = g.limit[(size_t) l.il];
        a.h = gp.eh;
        a.part = gp.part;
        a.tg = l.tg;
        a.td = l.td;
        a.act = iq::kActSwiglu;
        int groups, ne_max;
        // (HY4_LEND: the layer's own map's slots past n_res are lent experts, their blobs where its lend table says)
        const unsigned long long* lend = slot != nullptr && slot == l.slot_d && l.n_lend > 0 ? l.lend_d : nullptr;
        if (T == 1) {
            k::plan_experts(gp.ids, nu, l.experts, l.blob, gp.plan, s, slot, gp.rw, eptr, who, lend, l.n_res);
            a.plan_ptr = gp.plan;
            a.xq = lat_made ? gp.x2q : gp.xq;
            a.xd = lat_made ? gp.x2d : gp.xd;
            groups = nu;
            ne_max = 1;
        } else {
            if (lat_made) {
            } else if (f8) k::q8_rows_dup(gp.lat, lat, T, lat, gp.x2q, gp.x2d, s);   // (q8_rows and the copy: one launch)
            else k::dup_rows_q8(gp.xq, gp.xd, T, lat, gp.x2q, gp.x2d, s);
            // (a window of more than 8 tokens: no group of more than 8 entries - the 8-entry kernels then, where the
            //  16-entry ones took a window of 10 tokens 25 ms against one of 8's 18)
            const bool capped = k::group_experts(gp.ids, T, nu, g.n_expert, l.experts, l.blob, gp.grp_ptr, gp.grp_start,
                                                 gp.grp_ent, gp.n_groups, s, slot, gp.rw, eptr, who, 8, lend, l.n_res);
            a.grp_ptr = gp.grp_ptr;
            a.grp_start = gp.grp_start;
            a.grp_ent = gp.grp_ent;
            a.n_groups = gp.n_groups;
            a.xq = gp.x2q;
            a.xd = gp.x2d;
            groups = std::min(nu * T, g.n_expert + (capped ? nu * T / 9 : 0));
            ne_max = capped ? 8 : T;
        }
        ok = ok && iq::gate_up(a, groups, ne_max, s);
        // Lightly prefetch l.rup at T>=6 (pf_blocks/4) to warm L2 without starving down_q40_shortk_kernel.
        if (gp.s5 != nullptr && l.tpm >= 0 && T >= 6 && (pf_bits & 2) != 0)
            pf_queue(gp, {&l.rup}, nullptr, {}, std::max(1, gp.pf_blocks / 4));
        // h's rows: every entry's (the plan form: nu of them; the grouped form: t 16 + j)
        const int rows = T == 1 ? nu : 16 * T;
        k::q8_rows(gp.eh, ffe, rows, ffe, gp.ehq, gp.ehd, s);
        a.hq = gp.ehq;
        a.hd = gp.ehd;
        ok = ok && iq::down(a, groups, ne_max, s);
        // (the next layer's attention matrices read ahead from here - behind the experts' last kernel, the memory's last
        //  busy one of the layer - not from behind the FFN's partial some 20 us later: the job is 22 MB on most layers,
        //  about 55 us of reading, where the sum's round trip and the mix leave some 43 before the first of them is
        //  used - it ended inside the layer's first GEMVs.  HY4_PF_ATTN_EARLY=0: behind the partial, as before)
        if (pf_attn_early && gp.s5 != nullptr && l.tpm >= 0 && l.tpm < tp && &gp == &G[(size_t) mem[(size_t) l.tpm]] &&
            T <= W) {   // (a member's layer - not a helper's slices)
            const Layer* n = next_layer(l);
            if (n != nullptr && !eg_early(*n, gp, T)) {
                pf_attn_of(*n, gp, T, nullptr, &l);
                gp.pf_early_il = l.il;
            }
        }
        const bool pre = k::moe_sum(gp.part, T, nu, lat, gp.rw, out, s, q8o(f8 && out_pre != nullptr, gp.xq, gp.xd));
        if (out_pre != nullptr) *out_pre = pre;
        return ok;
    }

    // A chunk's routed experts (more than W tokens): the entries sorted by expert, ds4_iq's sets over every expert's
    // rows (gate / up -> F16 h, down -> F32 rows), then each token's weighted sum -> latout
    // (slot: each expert's slot in wbase - null: every expert, wbase the layer's; n_slots of them; accumulate: latout +=)
    // The CPU lane's most routed experts re-coded at 4 bits a weight in the RAM left over (hy4_lane.hpp's Q4xSet: the
    // same bits as the file's IQ2_XXS rows; on a lane bound by the CPU's arithmetic about twice as fast an expert,
    // on one bound by its memory slower - twice the bytes) - where RAM is free beyond the lane's experts (counted as
    // if all were in the page cache) and a headroom of max(4 GiB, a tenth of the RAM), a quarter of the RAM at most;
    // a thread re-codes the most routed experts while the lane is idle (between answers).  Whether they pay is
    // measured on this PC (the default, HY4_Q4X=2): a probe at the start (a lane call of 16 experts on each form)
    // must time them 5 % faster, then, once copies exist and the lane's experts are warm, the next answers' one-token
    // lane calls run in turns with and without them (q4x_trial) and the faster side is kept - the copies freed when
    // without wins.  The verdict is remembered on this PC (HY4_Q4X_FILE - the server's data folder - else beside
    // --profile; a line a PC, model and lane-kernel build, hy4_lane's q4x_memo_*): a start that finds it builds the
    // copies untimed (kept) or none at all (dropped: no RAM, no re-coding thread, no probe), and changed lane kernels
    // are measured again (HY4_Q4X_MEASURE=1 - maya --speed-calibration - measures again too).  The copies give the
    // file's bits (the lane's output and the greedy ids the same with and without them, Linux and Windows builds); a
    // prompt chunk's route - streamed to the GPU or the lane, chosen by measured rates - may still move with the
    // lane's speed, as with any other load on the CPU.
    // HY4_Q4X unset or 2: measured as above (or remembered); 1: always, untimed; 0: never; HY4_Q4X_GB: the RAM they
    // take at most; HY4_Q4X_PROBE=0: the timed turns run even where the start's probe found them not faster
    std::string q4x_file, q4x_key;   // (the verdict's file and this PC's line in it: empty, not remembered)
    void q4x_start() {
        const char* qv = std::getenv("HY4_Q4X");
        const int mode = qv ? std::atoi(qv) : 2;
        if (mode != 1 && mode != 2) return;
        const bool force = mode == 1;
        double lane_b = 0, per = 0;
        int probe_l = -1;
        for (Layer& l : L) {
            if (!l.partial()) continue;
            if (!l.cex.q4x_can()) return;   // (every lane layer of the form, or none)
            per = std::max(per, (double) (2 * l.cex.q4x_gu + l.cex.q4x_d));
            lane_b += (double) (g.n_expert - l.n_res) * (double) (2 * l.cex.g_stride + l.cex.d_stride);
            if (probe_l < 0) probe_l = l.il;
        }
        if (probe_l < 0 || per <= 0) return;
        const double avail = (double) ram_available(), tot = (double) ram_total();
        const double head = std::max(4.0 * 1073741824.0, 0.1 * tot);
        double budget = avail - lane_b - head;
        if (const char* gb = std::getenv("HY4_Q4X_GB"))
            budget = std::min(budget, std::atof(gb) * 1e9);
        else
            budget = std::min(budget, 0.25 * tot);
        char buf[320];
        if (avail <= 0 || budget < 64.0 * per) {
            std::snprintf(buf, sizeof buf, "INFO CPU lane: no 4-bit copies of its experts (%.1f GB of RAM free, %.1f GB "
                          "of it for the lane's experts, %.1f GB kept free)", avail / 1e9, lane_b / 1e9, head / 1e9);
            info.push_back(buf);
            return;
        }
        // the verdict this PC measured before (not with HY4_Q4X=1, nor HY4_Q4X_MEASURE=1)
        Q4xMemo memo;
        if (!force) {
            const char* mf = std::getenv("HY4_Q4X_FILE");
            const size_t sl = o.profile.find_last_of("/\\");
            q4x_file = mf && *mf ? std::string(mf)
                       : o.profile.empty() ? std::string()
                                           : (sl == std::string::npos ? std::string(".") : o.profile.substr(0, sl)) +
                                                 "/hy4-cpu-lane.txt";
            const CpuExperts& pe = L[(size_t) probe_l].cex;
            std::snprintf(buf, sizeof buf, "Hy4 %d layers x %d experts of %zu + %zu bytes", g.n_layer, g.n_expert,
                          2 * pe.g_stride, pe.d_stride);
            q4x_key = q4x_memo_key(buf, lane->threads() + 1);
            const char* again = std::getenv("HY4_Q4X_MEASURE");
            if (!q4x_file.empty() && !(again && std::atoi(again) != 0)) memo = q4x_memo_get(q4x_file, q4x_key);
        }
        if (memo.found && !memo.kept) {
            std::snprintf(buf, sizeof buf, "INFO CPU lane: no 4-bit copies of its experts - not faster on this PC "
                          "(measured %s: an expert run %.1f us with them, %.1f us without; ", memo.date.c_str(),
                          memo.us_with, memo.us_without);
            info.push_back(buf + q4x_file + ")");
            return;
        }
        std::string line;
        if (memo.found) {
            std::snprintf(buf, sizeof buf, "INFO CPU lane: the 4-bit copies kept, as measured on this PC (%s: an expert "
                          "run %.1f us with them, %.1f us without) - ", memo.date.c_str(), memo.us_with,
                          memo.us_without);
            line = buf;
        } else {
            double ms_f = 0, ms_q = 0;
            bool probed = false;
            // (on a thread of its own: the lane pins the thread that brings it jobs, and the engine's own is not to
            //  be pinned before its first job - a thread it starts would inherit that one core)
            std::thread([&] { probed = q4x_probe(*lane, L[(size_t) probe_l].cex, g.n_expert, ms_f, ms_q); }).join();
            if (!probed) return;
            const bool faster = ms_q < 0.95 * ms_f;
            std::snprintf(buf, sizeof buf, "INFO CPU lane: a call of 16 experts %.2f ms from the file, %.2f ms as 4-bit "
                          "copies - ", ms_f, ms_q);
            line = buf;
            const char* pv = std::getenv("HY4_Q4X_PROBE");   // (0: the timed turns decide, whatever the probe says)
            if (!faster && !force) {
                if (!(pv && std::atoi(pv) == 0)) {
                    info.push_back(line + "the file's rows kept");
                    return;
                }
                line += "not faster, tried anyway (HY4_Q4X_PROBE=0): ";
            }
        }
        std::snprintf(buf, sizeof buf, "the most routed experts re-coded between answers, up to %.1f GB of RAM%s",
                      budget / 1e9, force ? " (HY4_Q4X=1)" : memo.found ? "" : ", kept if answers run faster with "
                                                                              "them (measured once on this PC)");
        info.push_back(line + buf);
        q4x_adaptive = !force && !memo.found;
        lane_count().q4x_mode.store(force || memo.found ? 1 : 0, std::memory_order_relaxed);
        q4x_budget = budget;
        q4x_spawn();
    }
    // the copies' sets (empty) and their builder (q4x_start; q4x_fresh)
    double q4x_budget = 0;
    void q4x_spawn() {
        const double budget = q4x_budget;
        for (Layer& l : L)
            if (l.partial()) l.cex.q4x = std::make_shared<Q4xSet>(g.n_expert);
        const int nodes = lane->nodes();
        q4x_builder = std::thread([this, budget, nodes] {
            lower_this_thread();
            unpin_this_thread();
            const int ne = g.n_expert;
            double used = 0;
            std::vector<std::pair<uint32_t, int>> cand;
            auto nap = [&](int ms) {
                for (int t = 0; t < ms && !placer_stop.load(std::memory_order_relaxed) && !q4x_stop.load(); t += 20)
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
            };
            // (only while the lane is idle - between answers: a thread beside the lane's, which spin on every
            //  core through a decode, holds one of them for a time slice and the whole lane call waits for it - on
            //  Jupiter that turned the copies' 20 % into a decode 20 % slower.  An expert at a time, the lane looked at
            //  between them)
            bool full = false;
            std::vector<uint32_t> snap;
            while (!full && !placer_stop.load() && !q4x_stop.load()) {
                if (!lane->idle()) {
                    nap(20);
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(cnt_mu);
                    snap = prof_cnt;
                }
                cand.clear();
                for (const Layer& l : L) {
                    if (!l.partial() || !l.cex.q4x || (size_t) (l.il + 1) * ne > snap.size()) continue;
                    for (int e = 0; e < ne; ++e) {
                        const uint32_t c = snap[(size_t) l.il * ne + e];
                        if (c >= 2 && l.slot_of[(size_t) e] < 0 &&
                            !l.cex.q4x->p[(size_t) e].load(std::memory_order_relaxed))
                            cand.push_back({c, l.il * ne + e});
                    }
                }
                std::sort(cand.begin(), cand.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
                bool cut = false;   // (a pass left for the next idle time: the lane took work, or a stop)
                for (const auto& [c, k] : cand) {
                    if (placer_stop.load() || q4x_stop.load() || !lane->idle()) {
                        cut = true;
                        break;
                    }
                    Layer& l = L[(size_t) (k / ne)];
                    const int e = k % ne;
                    const double b = (double) (2 * l.cex.q4x_gu + l.cex.q4x_d);
                    if (used + b > budget) {
                        full = true;
                        break;
                    }
                    if (!l.cex.q4x_make(e)) continue;
                    if (nodes > 1)   // (on its work's NUMA node, as place_experts puts the file's rows)
                        Lane::move_to_node(l.cex.q4x->p[(size_t) e].load(), (size_t) b, e % nodes);
                    used += b;
                    q4x_made.fetch_add(1, std::memory_order_relaxed);
                    q4x_bytes.store((int64_t) used, std::memory_order_relaxed);
                }
                if (!cut && q4x_made.load(std::memory_order_relaxed) > 0) q4x_pass.store(true);
                if (!cut) q4x_passes.fetch_add(1);
                nap(200);
            }
            q4x_over.store(true);
        });
    }
    // (Model::load's measuring: the copies kept) the copies its text was made into given back and the builder started
    // again from none - by the answers' counts between them, as at the starts after (a first start on an 8 GB card
    // with 61 GB of RAM held 10.8 GB of the text's copies, its page cache that much smaller: decode 17% slower)
    void q4x_fresh() {
        q4x_stop.store(true);
        if (q4x_builder.joinable()) q4x_builder.join();
        q4x_stop.store(false);
        q4x_over.store(false);
        q4x_pass.store(false);
        q4x_passes.store(0);
        q4x_made.store(0);
        q4x_bytes.store(0);
        q4x_spawn();   // (new sets: the old ones and their copies freed - no lane call runs now)
    }
    // the routes in h_ids (T tokens of layer il) into the profile's counts
    // (the engine's thread, after a lane call) the 4-bit copies' trial: started once copies exist and the lane's
    // background placement / warm pass is done, timed in windows of 40 tokens' one-token calls a side (over answers if
    // need be) and decided once two windows in a row agree - the same side faster, each side's expert run within 8 %
    // of the window before: the lane's experts warm.  (A report's first start timed its file rows cold - still read
    // from the disk, 4x its next start's time - and kept the copies; the next start, warm, dropped them.)  Kept when
    // an expert run is 3 % faster with them, else the builder stopped and the copies freed; the verdict remembered
    // for this PC (q4x_file).  Not settled after kQ4xWindows windows: decided for this run only, not remembered.
    static constexpr int kQ4xWindows = 8;
    bool q4x_adaptive = false, q4x_decided = false;
    std::atomic<bool> q4x_stop{false};
    std::atomic<bool> q4x_pass{false};   // (the builder went once through every expert routed twice, or the RAM is full)
    std::atomic<int> q4x_passes{0};      // (... its passes through them, each to its end)
    std::atomic<bool> q4x_over{false};   // (... it has stopped: the RAM full, or a stop)
    std::atomic<bool> q4x_hold{false};   // (Model::load's measuring: the turns wait while its counts are made into copies)
    int q4x_windows = 0;
    double q4x_prev[2] = {0, 0};          // (the window before: an expert run without / with the copies, s)
    void q4x_trial() {
        if (!q4x_adaptive || q4x_decided) return;
        LaneCount& lc = lane_count();
        const int m = lc.q4x_mode.load(std::memory_order_relaxed);
        if (m == 0) {
            // (the turns start once the builder has been through the experts the counts asked for - the side with
            //  the copies timed with them in place, not while a few exist - and no placement pass moves pages)
            if (q4x_made.load(std::memory_order_relaxed) >= 64 && q4x_pass.load(std::memory_order_relaxed) &&
                !placing.load(std::memory_order_relaxed) && !q4x_hold.load(std::memory_order_relaxed)) {
                for (int k = 0; k < 2; ++k) lc.trial_calls[k] = lc.trial_entries[k] = 0, lc.trial_s[k] = 0;
                lc.q4x_mode.store(2, std::memory_order_relaxed);
                std::fprintf(stderr, "maya-hy4: CPU lane: %lld experts re-coded at 4 bits (%.1f GB): timing the answers' "
                             "one-token lane calls with and without them (windows of %lld calls a side, until two "
                             "agree)\n", (long long) q4x_made.load(), (double) q4x_bytes.load() / 1e9,
                             40LL * g.n_layer);
            }
            return;
        }
        const long long K = 40LL * g.n_layer;
        if (m != 2 || lc.trial_calls[0] < K || lc.trial_calls[1] < K) return;
        const double r0 = lc.trial_s[0] / (double) std::max(1LL, lc.trial_entries[0]);
        const double r1 = lc.trial_s[1] / (double) std::max(1LL, lc.trial_entries[1]);
        const bool steady = q4x_windows > 0 && (r1 < 0.97 * r0) == (q4x_prev[1] < 0.97 * q4x_prev[0]) &&
                            std::fabs(r0 - q4x_prev[0]) <= 0.08 * q4x_prev[0] &&
                            std::fabs(r1 - q4x_prev[1]) <= 0.08 * q4x_prev[1];
        ++q4x_windows;
        if (!steady && q4x_windows < kQ4xWindows) {   // (the next window: these times stand for the one before)
            q4x_prev[0] = r0;
            q4x_prev[1] = r1;
            for (int k = 0; k < 2; ++k) lc.trial_calls[k] = lc.trial_entries[k] = 0, lc.trial_s[k] = 0;
            return;
        }
        q4x_decided = true;
        const double w0 = steady ? 0.5 * (r0 + q4x_prev[0]) : r0, w1 = steady ? 0.5 * (r1 + q4x_prev[1]) : r1;
        const bool keep = w1 < 0.97 * w0;
        std::string note;
        if (!steady) {
            note = "; the times did not settle: not remembered, measured again at the next start";
        } else if (q4x_file.empty()) {
            note = "; not remembered (no data folder named)";
        } else {
            Q4xMemo mm;
            mm.kept = keep;
            mm.us_with = w1 * 1e6;
            mm.us_without = w0 * 1e6;
            note = q4x_memo_put(q4x_file, q4x_key, mm) ? "; remembered for this PC in " + q4x_file
                                                       : "; not remembered (" + q4x_file + " could not be written)";
        }
        std::fprintf(stderr, "maya-hy4: CPU lane: the 4-bit copies %s - an expert run %.1f us with them, %.1f us without "
                     "(%d windows of %lld one-token calls a side, the last %d timed in; %lld experts re-coded)%s\n",
                     keep ? "kept" : "dropped", w1 * 1e6, w0 * 1e6, q4x_windows, K, steady ? 2 : 1,
                     (long long) q4x_made.load(), note.c_str());
        if (keep) {
            lc.q4x_mode.store(1, std::memory_order_relaxed);
            return;
        }
        lc.q4x_mode.store(0, std::memory_order_relaxed);
        q4x_stop.store(true);
        if (q4x_builder.joinable()) q4x_builder.join();
        for (Layer& l : L)
            if (l.cex.q4x) l.cex.q4x.reset();   // (no lane call runs now: this is its thread)
        q4x_bytes.store(0);
    }

    // A prompt chunk's experts outside VRAM (ffn_core) are streamed to the GPU or run on the CPU lane.  The two routes
    // sum a token's experts in another order, so the choice may not follow the moment's timings: a start would not
    // give the tokens of the start before.  The rule is a fixed one of two rates this PC measured once - the lane's
    // microseconds an expert-token, each GPU's streaming microseconds a MB - a layer's chunk streamed where its unique
    // experts' MB x the stream rate < its lane entries x the lane rate.  The rates are remembered (HY4_ROUTE_FILE - the
    // server's data folder - else beside --profile; a line a PC, its GPUs and driver, the model, the layout - every
    // layer's GPU and VRAM experts, the chunk, tensor parallel - the lane kernels' build, whether the lane's 4-bit
    // copies are in use and the GPU fetch's mode), so the same prompt takes the same routes start after start.  Not yet measured here (or
    // HY4_ROUTE_MEASURE=1 - maya --speed-calibration): the chunks' lane layers take the two routes in turns, each side
    // timed once the lane's experts are warm (the placer done, the 4-bit copies' verdict in), in windows of the lane
    // layers' count of calls a side, until two windows in a row agree within 8 % on each GPU's break-even (lane
    // entries an expert at which both take as long) - then the rates hold for the rest of the run and are written.
    // Not settled after kRouteWindows windows: they hold for this run only, measured again at the next start.
    // HY4_ROUTE=stream|lane pins the route (HY4_STREAM=1 / 0 the same): two builds compared token for token.
    static constexpr int kRouteWindows = 8;
    struct Route {
        int mode = 0;                    // 0 measuring (turns), 1 the rates fixed, 2 pinned stream, 3 pinned lane
        bool any = false;                // (a layer whose prompt chunks choose: a CPU lane layer, not shared out)
        std::string file, key, desc;     // (the memo's file and this PC's line: empty file, not remembered)
        double lane_us = 15.0;           // the lane's microseconds an expert-token
        std::vector<double> str_us;      // [GPU] streaming microseconds a MB (0: no such layer on it)
        std::vector<int> layers;         // [GPU] its choosing layers
        // the turns: timed calls a side (lane: entries and seconds; stream: MB and seconds a GPU), the window before
        std::vector<int64_t> turn;       // [layer] its calls so far
        int64_t c_lane = 0, wait_calls = 0;
        double s_lane = 0, n_ent = 0;
        std::vector<int64_t> c_str;
        std::vector<double> s_str, mb_str, prev_be;
        double prev_lane = 0;
        std::vector<double> prev_str;
        int windows = 0;
    } route;
    // the lane's prompt calls run on 4-bit copies (made or being made, in use: kept or forced - not on trial)
    bool q4x_in_use() const {
        if (lane_count().q4x_mode.load(std::memory_order_relaxed) != 1) return false;
        for (const Layer& l : L)
            if (l.cex.q4x) return true;
        return false;
    }
    // this PC's line for the route: the GPUs (name, VRAM, PCI slot) and driver, the model's shape, the layout
    std::string route_key(bool q4x_on) {
        std::string d = "Hy4 prompt route v1|";
        char buf[256];
        int drv = 0;
        (void) cudaDriverGetVersion(&drv);
        for (const Gpu& gp : G) {
            cudaDeviceProp pr{};
            if (cudaGetDeviceProperties(&pr, gp.dev) != cudaSuccess) continue;
            std::snprintf(buf, sizeof buf, "%s %.0f GB %02x:%02x|", pr.name, (double) pr.totalGlobalMem / 1e9,
                          (unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID);
            d += buf;
        }
        (void) cudaGetLastError();
        uint64_t h = 1469598103934665603ull;   // (FNV-1a over every layer's GPU and VRAM experts)
        auto mix = [&](int64_t v) {
            for (int b = 0; b < 8; ++b, v >>= 8) h = (h ^ (uint64_t) (v & 255)) * 1099511628211ull;
        };
        size_t blob = 0;
        int n_lane_l = 0;
        for (const Layer& l : lane_layers()) {
            mix(l.il), mix(l.gpu), mix(l.n_res), mix(l.tpm);
            if (l.partial()) ++n_lane_l, blob = std::max(blob, l.blob);
        }
        std::snprintf(buf, sizeof buf, "driver %d|%d layers x %d experts, blob %zu|layout %d lane layers, chunk %d, tp %d, "
                      "%016llx|4-bit copies %s|GPU fetch %s", drv, g.n_layer, g.n_expert, blob, n_lane_l, Tc,
                      std::max(1, tp), (unsigned long long) h, q4x_on ? "on" : "off", fetch_name(fx.mode));
        d += buf;
        return q4x_memo_key(d, lane->threads() + 1);
    }
    // the route's line in route.file for `key` (false: none, or one it cannot read)
    bool route_get(const std::string& key, double& lane_us, std::vector<double>& str_us, std::string& date) {
        std::ifstream f(route.file);
        bool found = false;
        for (std::string line; f && std::getline(f, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            std::vector<std::string> v;   // key, lane us, GPU stream us a MB (a,b,..), date
            size_t a = 0;
            for (size_t t; (t = line.find('\t', a)) != std::string::npos; a = t + 1) v.push_back(line.substr(a, t - a));
            v.push_back(line.substr(a));
            if (v.size() < 4 || v[0] != key) continue;
            std::vector<double> s;
            for (size_t p = 0; p <= v[2].size();) {
                const size_t c = std::min(v[2].find(',', p), v[2].size());
                s.push_back(std::atof(v[2].substr(p, c - p).c_str()));
                p = c + 1;
            }
            const double lu = std::atof(v[1].c_str());
            if (lu <= 0 || s.size() != G.size()) continue;
            lane_us = lu, str_us = s, date = v[3], found = true;
        }
        return found;
    }
    bool route_put() {
        if (route.file.empty()) return false;
        std::vector<std::string> keep;
        {
            std::ifstream f(route.file);
            for (std::string line; f && std::getline(f, line);) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty() || line[0] == '#' || line.substr(0, line.find('\t')) == route.key) continue;
                keep.push_back(line);
            }
        }
        const std::time_t now = std::time(nullptr);
        char day[16] = "?", num[48];
        std::tm tmv{};
#if defined(_WIN32)
        if (localtime_s(&tmv, &now) == 0) std::strftime(day, sizeof day, "%Y-%m-%d", &tmv);
#else
        if (localtime_r(&now, &tmv)) std::strftime(day, sizeof day, "%Y-%m-%d", &tmv);
#endif
        std::snprintf(num, sizeof num, "\t%.4f\t", route.lane_us);
        std::string line = route.key + num;
        for (size_t gi = 0; gi < route.str_us.size(); ++gi) {
            std::snprintf(num, sizeof num, "%s%.4f", gi ? "," : "", route.str_us[gi]);
            line += num;
        }
        keep.push_back(line + "\t" + day);
        const std::string tmp = route.file + ".new";
        {
            std::ofstream o(tmp, std::ios::trunc);
            if (!o) return false;
            o << "# maya-hy4: the prompt route's rates, measured on this PC - a line a PC, GPUs, model, layout and lane\n"
                 "# kernels (key, the CPU lane's us an expert-token, each GPU's streaming us a MB, date); delete a line,\n"
                 "# or run maya --speed-calibration, to measure again\n";
            for (const std::string& l : keep) o << l << "\n";
            if (!o.flush()) return false;
        }
        std::remove(route.file.c_str());   // (Windows: rename does not replace)
        return std::rename(tmp.c_str(), route.file.c_str()) == 0;
    }
    void route_start() {
        Route& r = route;
        r.str_us.assign(G.size(), 0.0);
        r.layers.assign(G.size(), 0);
        for (const Layer& l : lane_layers())
            if (l.partial() && l.gpu >= 0 && (size_t) l.gpu < G.size()) {
                r.any = true;
                ++r.layers[(size_t) l.gpu];
            }
        if (!r.any) return;
        r.turn.assign((size_t) g.n_layer + 2, 0);
        r.c_str.assign(G.size(), 0);
        r.s_str.assign(G.size(), 0.0);
        r.mb_str.assign(G.size(), 0.0);
        r.prev_str.assign(G.size(), 0.0);
        r.prev_be.assign(G.size(), 0.0);
        if (ps.on) {   // (HY4_PSTREAM: a chunk of min_T tokens or more is streamed, a shorter one computed on the CPU lane)
            r.mode = 3;
            std::snprintf(ps_route, sizeof ps_route, "INFO prompt route: chunks under %d tokens on the CPU lane, longer ones streamed (HY4_PSTREAM)", ps.min_T);
            info.push_back(ps_route);
            return;
        }
        const char* pin = std::getenv("HY4_ROUTE");
        const char* fs = std::getenv("HY4_STREAM");
        if ((pin && (pin[0] == 's' || pin[0] == 'l')) || (fs && (fs[0] == '1' || fs[0] == '0'))) {
            const bool s = pin && (pin[0] == 's' || pin[0] == 'l') ? pin[0] == 's' : fs[0] == '1';
            r.mode = s ? 2 : 3;
            info.push_back(std::string("INFO prompt route: pinned - a chunk's experts outside VRAM ") +
                           (s ? "streamed to the GPU" : "on the CPU lane") + " (" + (pin ? "HY4_ROUTE" : "HY4_STREAM") + ")");
            return;
        }
        // (the file: HY4_ROUTE_FILE, else beside the 4-bit copies' verdict - HY4_Q4X_FILE - else beside --profile)
        const char* rf = std::getenv("HY4_ROUTE_FILE");
        const char* qf = std::getenv("HY4_Q4X_FILE");
        const std::string by = qf && *qf ? std::string(qf) : o.profile;
        const size_t sl = by.find_last_of("/\\");
        r.file = rf && *rf ? std::string(rf)
                 : by.empty() ? std::string()
                              : (sl == std::string::npos ? std::string(".") : by.substr(0, sl)) + "/hy4-prompt-route.txt";
        if (o.trial) r.file.clear();   // (a drafting trial: the moment's timings, nothing remembered)
        const char* again = std::getenv("HY4_ROUTE_MEASURE");
        const bool q4x_open = q4x_adaptive && !q4x_decided;   // (its verdict still to come: measured with it in)
        std::string date;
        if (!r.file.empty() && !(again && std::atoi(again) != 0) && !q4x_open) {
            r.key = route_key(q4x_in_use());
            if (route_get(r.key, r.lane_us, r.str_us, date)) {
                r.mode = 1;
                std::string s = "INFO prompt route: by the rates measured on this PC (" + date + ": the CPU lane ";
                char buf[96];
                std::snprintf(buf, sizeof buf, "%.2f us an expert-token", r.lane_us);
                s += buf;
                for (size_t gi = 0; gi < G.size(); ++gi)
                    if (r.layers[gi] > 0) {
                        std::snprintf(buf, sizeof buf, ", GPU %zu streams %.0f us a MB", gi, r.str_us[gi]);
                        s += buf;
                    }
                info.push_back(s + "; " + r.file + ")");
                return;
            }
        }
        r.mode = 0;
        info.push_back(std::string("INFO prompt route: measured on this PC while prompts are read (a chunk's experts "
                                   "outside VRAM streamed to the GPU or on the CPU lane, in turns, until the times "
                                   "settle), then ") + (r.file.empty() ? "kept for this run (no data folder named)"
                                                                       : "remembered in " + r.file));
    }
    // (Model::load's measuring at a first start: the 4-bit copies' verdict in, the route looked up again by the key it
    //  has now - a line in the file for it: nothing to measure, as at the starts after)
    void route_again() {
        for (auto it = info.begin(); it != info.end();)
            it = it->rfind("INFO prompt route:", 0) == 0 ? info.erase(it) : std::next(it);
        route = Route{};
        route_start();
    }
    // measuring: this layer's side for this chunk (1 stream, 0 lane) - neighbouring layers and a layer's next chunk
    // take the other; timed: the lane's experts warm and the 4-bit copies' verdict in (a long wait: timed anyway)
    int route_turn(const Layer& l, bool& timed) {
        Route& r = route;
        const int side = (int) ((r.turn[(size_t) l.il]++ + l.il) & 1);
        const bool q4x_open = q4x_adaptive && !q4x_decided;
        timed = !placing.load(std::memory_order_relaxed) && (!q4x_open || r.wait_calls > 64LL * g.n_layer);
        if (!timed) ++r.wait_calls;
        return side;
    }
    void route_add(const Layer& l, int side, double secs, double amount) {
        if (hot.quiet) return;   // (warm-up repeats one BOS token: tiny unique experts distort stream us/MB)
        Route& r = route;
        if (side == 0) {
            r.s_lane += secs, r.n_ent += amount, ++r.c_lane;
        } else {
            r.s_str[(size_t) l.gpu] += secs, r.mb_str[(size_t) l.gpu] += amount, ++r.c_str[(size_t) l.gpu];
        }
        int n_l = 0;
        for (int c : r.layers) n_l += c;
#if defined(MAYA_USE_SYCL)
        const int min_lane = std::max(3, n_l / 10), min_str_div = 10;
#else
        const int min_lane = std::max(4, n_l / 2), min_str_div = 2;
#endif
        if (r.c_lane < min_lane || r.n_ent <= 0) return;
        for (size_t gi = 0; gi < G.size(); ++gi)
            if (r.layers[gi] > 0 && (r.c_str[gi] < std::max(2, r.layers[gi] / min_str_div) || r.mb_str[gi] <= 0)) return;
        const double lu = r.s_lane * 1e6 / r.n_ent;
        bool steady = r.windows > 0;
        std::vector<double> su(G.size(), 0.0), be(G.size(), 0.0);
        for (size_t gi = 0; gi < G.size(); ++gi) {
            if (r.layers[gi] <= 0) continue;
            su[gi] = r.s_str[gi] * 1e6 / r.mb_str[gi];
            be[gi] = su[gi] / lu;   // (lane entries a MB of unique experts at which both routes take as long)
            steady = steady && std::fabs(be[gi] - r.prev_be[gi]) <= 0.08 * r.prev_be[gi];
        }
        ++r.windows;
        if (!steady && r.windows < kRouteWindows) {   // (the next window: these times stand for the one before)
            r.prev_lane = lu, r.prev_str = su, r.prev_be = be;
            r.c_lane = 0, r.s_lane = 0, r.n_ent = 0;
            for (size_t gi = 0; gi < G.size(); ++gi) r.c_str[gi] = 0, r.s_str[gi] = 0, r.mb_str[gi] = 0;
            return;
        }
        r.lane_us = steady ? 0.5 * (lu + r.prev_lane) : lu;
        for (size_t gi = 0; gi < G.size(); ++gi) r.str_us[gi] = steady ? 0.5 * (su[gi] + r.prev_str[gi]) : su[gi];
        r.mode = 1;
        std::string note;
        if (!steady) {
            note = "; the times did not settle: kept for this run, measured again at the next start";
        } else if (r.file.empty()) {
            note = "; kept for this run (no data folder named)";
        } else {
            r.key = route_key(q4x_in_use());
            note = route_put() ? "; remembered for this PC in " + r.file
                               : "; kept for this run (" + r.file + " could not be written)";
        }
        std::string s;
        char buf[128];
        for (size_t gi = 0; gi < G.size(); ++gi)
            if (r.layers[gi] > 0) {
                std::snprintf(buf, sizeof buf, ", GPU %zu streams %.0f us a MB (break-even %.1f entries a MB)", gi,
                              r.str_us[gi], r.str_us[gi] / r.lane_us);
                s += buf;
            }
        std::fprintf(stderr, "maya-hy4: prompt route: the CPU lane %.2f us an expert-token%s (%d windows, the last %d "
                     "timed in)%s\n", r.lane_us, s.c_str(), r.windows, steady ? 2 : 1, note.c_str());
    }

    // ---- The GPU fetch (--gpu-fetch / HY4_FETCH; off by default) ----
    // A decoded token's routed experts that VRAM does not hold run on the CPU lane.  With the GPU fetch each such
    // layer keeps a copy of all its experts in RAM of its own (an expert's three matrices side by side in one blob, as
    // in VRAM), pinned and mapped for its GPU, and the GPU itself copies the ones a token routes to it over the bus and
    // computes them with the VRAM experts' own kernels - the host takes no part (k::fetch_resolve, k::fetch_copy):
    //  - gpu: every routed expert on the GPU, the layer's work queued without a wait for the host; a miss goes into the
    //    VRAM slot of the lowest scored expert the window does not pick when it scores higher (the scores: each
    //    expert's picks fading over HY4_FETCH_HORIZON tokens, started from the profile's counts), so the experts in
    //    VRAM follow the routing; else into one of the prompt's staging slots (else read where it lies)
    //  - mix K: the VRAM experts (as loaded) and each token's first K others a layer on the GPU, the rest on the CPU
    //    lane beside them, as before
    //  - lane: the CPU lane alone, as without the fetch (no copy in RAM)
    // auto: the three measured at the first start - the same short decode (a greedy one from the BOS, made and warmed
    // first) in rounds of a turn each, mix at the K the measured rates of the lane and the copies suggest, each one's
    // median turn (Model::load) - and the fastest kept, the lane unless another is 3% faster; the verdict remembered
    // for this PC, its GPUs, the model and its VRAM experts (HY4_FETCH_FILE, else beside the 4-bit copies' verdict:
    // the server's data folder's hy4-gpu-fetch.txt; else beside --profile, else the pack); HY4_FETCH_MEASURE=1
    // (HY4_Q4X_MEASURE=1 too: maya --speed-calibration) measures again.  A lane verdict gives the copies back at once
    // (fetch_release): that start goes on as the ones after it.  The copies take RAM beyond a headroom of max(4 GiB,
    // a tenth of the RAM) (HY4_FETCH_GB: at most), a layer at a time; a layer whose copy the system does not pin
    // (Windows locks about half the RAM) keeps the CPU lane.  On one NUMA node the CPU lane reads the copies too (the
    // same bytes), so the file's pages are not needed beside them.
    // gpu and mix compute experts on the GPU that the lane computed: their answers differ from the lane's in the last
    // bits (each one's own are the same from run to run, and with drafts or without).  Not with tensor parallel.
    struct Fetch {
        int want = 0;            // 0 off, 1 auto, 2 gpu, 3 mix (k), 4 lane
        int mode = 0;            // the one running: 0 the lane (or off), 1 gpu, 2 mix
        int k = 0;               // mix: each token's experts a layer on the GPU beyond the VRAM ones
        bool cache = true;       // gpu: the slots follow the routing (HY4_FETCH_CACHE=0: they stay as loaded)
        bool ahead = false;      // gpu: the next layer's misses guessed (its router on this layer's FFN input) and
                                 //  copied into its cache while this one runs (HY4_FETCH_AHEAD=1; being measured)
        float decay = 0.0f;      // the scores' fading a token
        int blocks = 0;          // fetch_copy's blocks
        int n_stage = 0;         // the staging slots a window (the prompt's: gp.stage)
        bool lane_store = false; // the CPU lane reads the copies
        bool memo = false;       // the verdict came from the file
        std::vector<uint8_t*> mem;
        std::vector<size_t> bytes;
        std::vector<char> pinned;
        std::vector<std::vector<unsigned long long>> hptr_h;   // host-backed helper: [layer][expert] pinned blob ptrs
        double gb = 0, fill_s = 0, pin_s = 0, gbs = 0;
        int layers = 0;          // layers the GPU can fetch for
        double ms[3] = {0, 0, 0};   // (measured: a token's ms on the lane, gpu, mix)
        std::string file, key;
        bool dirty = false;      // the device moved slots since the host's tables were read
        // (HY4_FETCH_PROF=1: one GPU's token windows timed - the host's queueing, the GPU's layers, the wall)
        const bool prof = std::getenv("HY4_FETCH_PROF") != nullptr;
        cudaEvent_t pe0 = nullptr, pe1 = nullptr;
        double p_host = 0, p_gpu = 0, p_wall = 0;
        long long p_tok = 0;
    } fx;
    static int fetch_parse(const std::string& v, int& k) {
        if (v.empty() || v == "0" || v == "off") return 0;
        if (v == "1" || v == "auto") return 1;
        if (v == "gpu" || v == "all") return 2;
        if (v == "lane") return 4;
        if (v.rfind("mix:", 0) == 0) {
            k = std::atoi(v.c_str() + 4);
            return k > 0 ? 3 : 4;
        }
        return -1;
    }
    static const char* fetch_name(int mode) { return mode == 1 ? "gpu" : mode == 2 ? "mix" : "lane"; }
    // auto with copies and no verdict: Model::load measures after the warm-up
    // HY4_PSTREAM (off by default, =1: on): a prompt chunk's experts outside VRAM streamed from pinned RAM copies in
    // passes, two staging buffers: a pass is copied (a stream of its own) while the pass before it runs, and the next
    // layer's first pass while this layer's last one and its attention do
    struct PStream {
        bool on = false;
        int min_T = 1024;
        cudaStream_t st = nullptr;
        // (HY4_PSTREAM_BUFS=N, 2..8, default 2: the staging slots split into N buffers - the copies run N - 1 passes
        //  ahead, through a layer's attention too, as the passes get smaller)
        static constexpr int kMaxBufs = 8;
        int nb = 2;
        cudaEvent_t dma[kMaxBufs] = {}, done[kMaxBufs] = {};
        bool done_rec[kMaxBufs] = {};
        uint8_t* buf[kMaxBufs] = {};
        std::vector<std::pair<int, int>> pass;   // (layer index, pass) in order, every pass of a chunk
        std::vector<int> first;                  // (layer index -> its first pass's place in `pass`, -1)
        size_t issued = 0, comp = 0;             // (passes copied ahead, passes run; a chunk's)
        bool chunk = false;                      // (a chunk's passes are under way)
        double gb = 0, fill_s = 0, pin_s = 0;
        long long passes = 0;
    } ps;
    bool ps_issue(std::string& err) {   // the copies a pass ahead (the second buffer free: its pass has run)
        while (ps.issued < ps.pass.size() && ps.issued < ps.comp + (size_t) ps.nb) {   // (ps_may_copy's, nb buffers)
            const auto [li, p] = ps.pass[ps.issued];
            const Layer& l = L[(size_t) li];
            const int b = (int) (ps.issued % (size_t) ps.nb), n = std::min(l.ps_pass, l.ps_m - p * l.ps_pass);
            if (ps.done_rec[b]) CK(cudaStreamWaitEvent(ps.st, ps.done[b], 0));
            CK(cudaMemcpyAsync(ps.buf[b], l.ps_mem + (size_t) p * (size_t) l.ps_pass * l.blob, (size_t) n * l.blob,
                               cudaMemcpyHostToDevice, ps.st));
            CK(cudaEventRecord(ps.dma[b], ps.st));
            ++ps.issued;
        }
        return true;
    }
    bool ps_chunk(std::string& err) {   // (a prompt chunk starts)
        CK(cudaSetDevice(G[0].dev));
        ps.issued = ps.comp = 0;
        ps.chunk = true;
        return ps_issue(err);
    }
    // layer l's experts outside VRAM: its passes in order (the VRAM experts' sum first, gp.latout holds it)
    bool ps_run(Layer& l, Gpu& gp, int T, std::string& err) {
        const int li = (int) (&l - L.data());
        const size_t k0 = (size_t) ps.first[(size_t) li];
        if (!ps.chunk || ps.comp != k0) {
            err = "HY4_PSTREAM: the passes out of order at layer " + std::to_string(l.il);
            return false;
        }
        for (int p = 0; p < l.ps_np; ++p) {
            const int n = std::min(l.ps_pass, l.ps_m - p * l.ps_pass);
            const size_t k = ps.comp;
            const int b = (int) (k % (size_t) ps.nb);
            if (!ps_issue(err)) return false;
            CK(cudaStreamWaitEvent(gp.s, ps.dma[b], 0));
            if (!experts_sets(l, gp, T, err, l.ps_map[(size_t) p], ps.buf[b], n, true)) return false;
            CK(cudaEventRecord(ps.done[b], gp.s));
            ps.done_rec[b] = true;
            ++ps.comp;
            ++ps.passes;
            if (!ps_issue(err)) return false;
        }
        if (ps.comp == ps.pass.size()) ps.chunk = false;
        return true;
    }
    void ps_fill(const Layer& l, int q, int e) {   // expert e's blob into the pinned slot q
        uint8_t* d = l.ps_mem + (size_t) q * l.blob;
        std::memcpy(d + l.tr[0], l.cex.G((size_t) e), l.cex.g_stride);
        std::memcpy(d + l.tr[1], l.cex.U((size_t) e), l.cex.g_stride);
        std::memcpy(d + l.tr[2], l.cex.D((size_t) e), l.cex.d_stride);
    }
    bool ps_upload(Layer& l, Gpu& gp, std::string& err) {   // each pass's expert -> slot map
        std::vector<int> h((size_t) g.n_expert);
        for (int p = 0; p < l.ps_np; ++p) {
            std::fill(h.begin(), h.end(), -1);
            const int n = std::min(l.ps_pass, l.ps_m - p * l.ps_pass);
            for (int i = 0; i < n; ++i) h[(size_t) l.ps_ex[(size_t) (p * l.ps_pass + i)]] = i;
            CK(cudaMemcpy(l.ps_map[(size_t) p], h.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice));
        }
        (void) gp;
        return true;
    }
    // the copies given back (and their streams and events); the layers read the file again
    void release_layer_pstream(Layer& l) {
        l.cex.blobp = nullptr;
        if (l.ps_mem) {
            if (l.gpu >= 0 && (size_t) l.gpu < G.size()) (void) cudaSetDevice(G[(size_t) l.gpu].dev);
#if defined(MAYA_USE_SYCL)
            (void) cudaFreeHost(l.ps_mem);
            (void) cudaGetLastError();
#else
            (void) cudaHostUnregister(l.ps_mem);
            (void) cudaGetLastError();
            ram_free(l.ps_mem, l.ps_bytes);
#endif
            l.ps_mem = nullptr;
        }
        l.ps_m = 0;
        l.ps_bytes = 0;
        l.ps_np = 0;
        l.ps_ptr.clear();
        l.ps_of.clear();
        l.ps_ex.clear();
    }
    void ps_release() {
        ps.on = false;
        tp_ps_on = false;
        tp_ps_async = false;
        if (!G.empty()) cudaSetDevice(G[0].dev);
        for (Layer& l : L) release_layer_pstream(l);
        for (auto& ml : TL)
            for (Layer& l : ml) release_layer_pstream(l);
        for (int b = 0; b < PStream::kMaxBufs; ++b) {
            if (ps.dma[b]) cudaEventDestroy(ps.dma[b]);
            if (ps.done[b]) cudaEventDestroy(ps.done[b]);
            ps.dma[b] = ps.done[b] = nullptr;
            ps.done_rec[b] = false;
        }
        if (ps.st) cudaStreamDestroy(ps.st);
        ps.st = nullptr;
    }
    // every pinned copy against the model's file (HY4_PSTREAM_VERIFY=1: at the engine's end): the swaps kept them right
    void ps_verify() const {
        long long n = 0, bad = 0;
        auto verify_layer = [&](const Layer& l) {
            if (!l.ps_mem || l.ps_m == 0) return;
            const CpuExperts& cx = l.cex;
            const size_t gs = cx.step ? cx.step : cx.g_stride, ds = cx.step ? cx.step : cx.d_stride;
            for (int q = 0; q < l.ps_m; ++q) {
                const size_t e = (size_t) l.ps_ex[(size_t) q];
                const uint8_t* b = l.ps_mem + (size_t) q * l.blob;
                ++n;
                if ((l.slot_of[e] >= 0 && l.slot_of[e] < l.n_res) || l.ps_of[e] != q || std::memcmp(b + l.tr[0], cx.gate + e * gs, cx.g_stride) != 0 ||
                    std::memcmp(b + l.tr[1], cx.up + e * gs, cx.g_stride) != 0 || std::memcmp(b + l.tr[2], cx.down + e * ds, cx.d_stride) != 0)
                    ++bad;
            }
        };
        for (const Layer& l : L) verify_layer(l);
        for (const auto& ml : TL)
            for (const Layer& l : ml) verify_layer(l);
        std::fprintf(stderr, "maya-hy4: HY4_PSTREAM: %lld pinned copies, %lld wrong, %lld passes run\n", n, bad, ps.passes);
    }
    bool tp_ps_init(std::string& err) {
        (void) err;
        const bool want_async = parse_tp_pstream_async(std::getenv("HY4_TP_PSTREAM_ASYNC"));
        static const bool want = [] {
            const char* v = std::getenv("HY4_TP_PSTREAM");
            return v && std::strcmp(v, "1") == 0;
        }();
        if (!want) {
            if (want_async) info.push_back("INFO HY4_TP_PSTREAM_ASYNC: off (requires HY4_TP_PSTREAM=1)");
            return true;
        }
        char buf[320];
        if (!lane || tp <= 1 || fx.want != 0 || !o.profile_out.empty()) {
            info.push_back("INFO HY4_TP_PSTREAM: off (requires TP > 1, CPU lane, no GPU fetch, no profile_out)");
            return true;
        }
        std::vector<Layer*> ls;
        double need = 0;
        for (auto& ml : TL)
            for (Layer& l : ml) {
                if (!l.dense && !l.mtp && l.tpm >= 0 && !l.stream_e.empty() && l.il < g.n_layer) {
                    int cnt = 0;
                    for (char c : l.stream_e) cnt += (c != 0);
                    if (cnt > 0 && G[(size_t) l.gpu].stage) {
                        ls.push_back(&l);
                        need += (double) cnt * (double) l.blob;
                    }
                }
            }
        if (ls.empty()) {
            info.push_back("INFO HY4_TP_PSTREAM: off (no TP streamed experts outside VRAM)");
            return true;
        }
        const double tot = (double) ram_total(), avail = (double) ram_available();
        double head = std::max(4.0 * 1073741824.0, 0.1 * tot);
        if (const char* hg = std::getenv("HY4_PSTREAM_HEAD_GB")) head = std::max(head, std::atof(hg) * 1e9);
        if (need > avail - head) {
            std::snprintf(buf, sizeof buf, "INFO HY4_TP_PSTREAM: off (copies need %.1f GB, %.1f GB free beyond %.1f GB headroom)",
                          need / 1e9, std::max(0.0, avail - head) / 1e9, head / 1e9);
            info.push_back(buf);
            return true;
        }
        double total_gb = 0, fill_s = 0;
        for (Layer* lp : ls) {
            Layer& l = *lp;
            l.ps_of.assign((size_t) g.n_expert, -1);
            l.ps_ex.clear();
            for (int e = 0; e < g.n_expert; ++e) {
                if (l.stream_e[(size_t) e] != 0) {
                    l.ps_of[(size_t) e] = (int) l.ps_ex.size();
                    l.ps_ex.push_back(e);
                }
            }
            l.ps_m = (int) l.ps_ex.size();
            l.ps_bytes = (size_t) l.ps_m * l.blob;
            const int node = gpu_numa_node(G[(size_t) l.gpu].dev);
            const bool bound = bind_memory_to(node);
            l.ps_mem = (uint8_t*) ram_alloc(l.ps_bytes);
            if (!l.ps_mem) {
                if (bound) unbind_memory();
                info.push_back("INFO HY4_TP_PSTREAM: off (no RAM for TP pinned copies)");
                ps_release();
                return true;
            }
            const double tf = now_s();
            if (bound) {
                for (int q = 0; q < l.ps_m; ++q) ps_fill(l, q, l.ps_ex[(size_t) q]);
                unbind_memory();
            } else {
                lane->parallel_for(l.ps_m, [&](int q) { ps_fill(l, q, l.ps_ex[(size_t) q]); });
            }
            fill_s += now_s() - tf;
            total_gb += (double) l.ps_bytes / 1e9;
        }
        const double tp0 = now_s();
        std::atomic<size_t> next{0};
        std::atomic<bool> ok{true};
        std::vector<std::thread> th;
        for (int w = 0; w < 8; ++w)
            th.emplace_back([&] {
                for (size_t i; (i = next.fetch_add(1)) < ls.size();) {
                    Layer* lp = ls[i];
                    (void) cudaSetDevice(G[(size_t) lp->gpu].dev);
                    if (cudaHostRegister(lp->ps_mem, lp->ps_bytes, cudaHostRegisterPortable) != cudaSuccess)
                        ok.store(false);
                }
            });
        for (auto& t : th) t.join();
        const double pin_s = now_s() - tp0;
        if (!ok.load()) {
            (void) cudaGetLastError();
            info.push_back("INFO HY4_TP_PSTREAM: off (cudaHostRegister failed)");
            ps_release();
            return true;
        }
        tp_ps_on = true;
        tp_ps_async = want_async;
        std::snprintf(buf, sizeof buf,
                      "INFO HY4_TP_PSTREAM: %zu rank-layers' experts outside VRAM (%.1f GB, NUMA-local) copied in %.1f s, pinned in %.1f s%s",
                      ls.size(), total_gb, fill_s, pin_s, tp_ps_async ? " (async DMA overlap)" : "");
        info.push_back(buf);
        return true;
    }
    bool ps_init(std::string& err) {
        if (!tp_ps_init(err)) return false;
        char buf[300];
        if (!ps_want) return true;
        if (!lane || tp > 1 || G.size() != 1 || fx.want != 0 || !o.profile_out.empty()) {
            info.push_back("INFO HY4_PSTREAM: off (one GPU, the CPU lane, no GPU fetch, no expert profile)");
            return true;
        }
        if (const char* m = std::getenv("HY4_PSTREAM_MIN_T")) ps.min_T = std::max(64, std::atoi(m));
        Gpu& gp = G[0];
        {   // (the copies in RAM, as the GPU fetch's: never at the cost of the rest)
            double need = 0;
            for (Layer& l : L)
                if (!l.dense && !l.mtp && l.partial() && l.tpm < 0 && l.gpu == 0 && l.il < g.n_layer) need += (double) l.n_lane() * (double) l.blob;
            const double tot = (double) ram_total(), avail = (double) ram_available();
            double head = std::max(4.0 * 1073741824.0, 0.1 * tot);
            if (const char* hg = std::getenv("HY4_PSTREAM_HEAD_GB")) head = std::max(head, std::atof(hg) * 1e9);
            if (need > avail - head) {
                std::snprintf(buf, sizeof buf, "INFO HY4_PSTREAM: off (the copies take %.1f GB of RAM, %.1f GB is free beyond a headroom of %.1f GB)",
                              need / 1e9, std::max(0.0, avail - head) / 1e9, head / 1e9);
                info.push_back(buf);
                return true;
            }
        }
        std::vector<Layer*> ls;
        for (Layer& l : L)
            if (!l.dense && !l.mtp && l.partial() && l.tpm < 0 && l.gpu == 0 && l.il < g.n_layer && l.n_lane() > 0) ls.push_back(&l);
        if (ls.empty() || !gp.stage) {
            info.push_back("INFO HY4_PSTREAM: off (no expert outside VRAM)");
            return true;
        }
        size_t blob = 0;
        for (Layer* l : ls) blob = std::max(blob, l->blob);
        CK(cudaSetDevice(gp.dev));
        ps.nb = std::getenv("HY4_PSTREAM_BUFS") ? std::clamp(std::atoi(std::getenv("HY4_PSTREAM_BUFS")), 2, PStream::kMaxBufs) : 2;
        // (two buffers: the first kStage slots and the kPs after them; more: the kStage + kPs slots in nb even parts)
        const int ps_cap = ps.nb == 2 ? kPs : (kStage + kPs) / ps.nb;
        for (int b = 0; b < ps.nb; ++b)
            ps.buf[b] = gp.stage + (size_t) (ps.nb == 2 ? b * kStage : b * ps_cap) * stage_blob;
        (void) blob;
        for (int b = 0; b < ps.nb; ++b) {
            CK(cudaEventCreateWithFlags(&ps.dma[b], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&ps.done[b], cudaEventDisableTiming));
        }
        CK(cudaStreamCreateWithFlags(&ps.st, cudaStreamNonBlocking));
        ps.first.assign(L.size(), -1);
        for (Layer* lp : ls) {
            Layer& l = *lp;
            l.ps_of.assign((size_t) g.n_expert, -1);
            l.ps_ex.clear();
            for (int e = 0; e < g.n_expert; ++e)
                if (l.slot_of[(size_t) e] < 0) {
                    l.ps_of[(size_t) e] = (int) l.ps_ex.size();
                    l.ps_ex.push_back(e);
                }
            l.ps_m = (int) l.ps_ex.size();
            const PsPlan pl = ps_plan(l.ps_m, ps_cap);
            l.ps_np = pl.passes;
            l.ps_pass = pl.per;
            l.ps_bytes = (size_t) l.ps_m * l.blob;
#if defined(MAYA_USE_SYCL)
            if (cudaMallocHost(&l.ps_mem, l.ps_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                l.ps_mem = nullptr;
            }
#else
            l.ps_mem = (uint8_t*) ram_alloc(l.ps_bytes);
#endif
            if (!l.ps_mem) {   // (the copies so far given back: the prompt's path as before)
                info.push_back("INFO HY4_PSTREAM: off (no RAM for the copies)");
                ps_release();
                return true;
            }
            ps.gb += (double) l.ps_bytes / 1e9;
            const double tf = now_s();
            lane->parallel_for(l.ps_m, [&](int q) { ps_fill(l, q, l.ps_ex[(size_t) q]); });
            ps.fill_s += now_s() - tf;
        }
#if !defined(MAYA_USE_SYCL)
        {   // (registered from several threads: page by page work in the driver)
            const double tp0 = now_s();
            std::atomic<size_t> next{0};
            std::atomic<bool> ok{true};
            std::vector<std::thread> th;
            for (int w = 0; w < 8; ++w)
                th.emplace_back([&] {
                    (void) cudaSetDevice(gp.dev);
                    for (size_t i; (i = next.fetch_add(1)) < ls.size();)
                        if (cudaHostRegister(ls[i]->ps_mem, ls[i]->ps_bytes, cudaHostRegisterPortable) != cudaSuccess) ok.store(false);
                });
            for (auto& t : th) t.join();
            ps.pin_s = now_s() - tp0;
            if (!ok.load()) {
                (void) cudaGetLastError();
                info.push_back("INFO HY4_PSTREAM: off (the copies could not be pinned)");
                ps_release();
                return true;
            }
        }
#endif
        for (Layer* lp : ls) {
            Layer& l = *lp;
            l.ps_map.assign((size_t) l.ps_np, nullptr);
            for (int p = 0; p < l.ps_np; ++p)
                if (!gp.alloc(l.ps_map[(size_t) p], (size_t) g.n_expert, err)) return false;
            if (!ps_upload(l, gp, err)) return false;
            const int li = (int) (&l - L.data());
            ps.first[(size_t) li] = (int) ps.pass.size();
            for (int p = 0; p < l.ps_np; ++p) ps.pass.push_back({li, p});
            l.ps_ptr.assign((size_t) g.n_expert, nullptr);
            for (int q = 0; q < l.ps_m; ++q) l.ps_ptr[(size_t) l.ps_ex[(size_t) q]] = l.ps_mem + (size_t) q * l.blob;
            l.cex.off_g = l.tr[0];   // (the CPU lane reads the copies: the model's file is not read for them again)
            l.cex.off_u = l.tr[1];
            l.cex.off_d = l.tr[2];
            l.cex.blobp = l.ps_ptr.data();
        }
        ps.on = true;
        std::snprintf(buf, sizeof buf, "INFO HY4_PSTREAM: %zu layers' experts outside VRAM (%.1f GB) copied into RAM in %.1f s, pinned in %.1f s; a prompt chunk of "
                      "%d tokens or more streams them in %zu passes, %d buffers", ls.size(), ps.gb, ps.fill_s,
                      ps.pin_s, ps.min_T, ps.pass.size(), ps.nb);
        info.push_back(buf);
        return true;
    }
    bool fetch_pending() const { return fx.want == 1 && fx.layers > 0 && !fx.memo; }
    std::string fetch_file() const {
        if (const char* f = std::getenv("HY4_FETCH_FILE")) return f;
        auto dir_of = [](const std::string& p) {
            const size_t sl = p.find_last_of("/\\");
            return sl == std::string::npos ? std::string(".") : p.substr(0, sl);
        };
        if (const char* q = std::getenv("HY4_Q4X_FILE"))
            if (*q) return dir_of(q) + "/hy4-gpu-fetch.txt";
        if (!o.profile.empty()) return dir_of(o.profile) + "/hy4-gpu-fetch.txt";
        return o.pack + "/hy4-gpu-fetch.txt";
    }
    std::string fetch_key(long long n_vram, size_t blob) const {
        std::string gpus;
        for (const Gpu& gp : G) {
            cudaDeviceProp p;
            if (cudaGetDeviceProperties(&p, gp.dev) != cudaSuccess) continue;
            char b[160];
            std::snprintf(b, sizeof b, "%s%s %.0f GB", gpus.empty() ? "" : " + ", p.name, (double) p.totalGlobalMem / 1e9);
            gpus += b;
        }
        char b[200];
        std::snprintf(b, sizeof b, "Hy4 %d layers x %d experts of %zu bytes, %lld in VRAM%s", g.n_layer, g.n_expert, blob,
                      n_vram, hot.on ? ", HY4_HOT" : "");   // (the lane timed on the placement it runs with)
        std::string k = gpus + "|" + q4x_memo_key(b, lane ? lane->threads() + 1 : 0);
        for (char& ch : k)
            if (ch == '\t' || ch == '\n' || ch == '\r') ch = ' ';
        return k;
    }
    bool fetch_setup(std::string& err) {
        const char* ev = std::getenv("HY4_FETCH");
        const std::string v = !o.gpu_fetch.empty() ? o.gpu_fetch : ev ? std::string(ev) : std::string();
        int k = 0;
        const bool hs_host_fetch = hs_on && hs_host;
        if (hs_host_fetch) {
            fx.want = 2;   // host-backed helper split always uses the GPU fetch path
            k = 0;
        } else {
            fx.want = fetch_parse(v, k);
            if (fx.want < 0) {
                err = "--gpu-fetch / HY4_FETCH " + v + ": not off, auto, gpu, lane or mix:K";
                return false;
            }
        }
        if (fx.want == 0 || fx.want == 4 || (!lane && !hs_host_fetch)) return true;
        char buf[400];
        if (tp > 1) {
            info.push_back("INFO GPU fetch: not with tensor parallel - the CPU lane as before");
            fx.want = 0;
            return true;
        }
        auto num = [](const char* key, double d) {
            const char* s = std::getenv(key);
            return s && *s ? std::atof(s) : d;
        };
        fx.k = k;
        fx.cache = num("HY4_FETCH_CACHE", 1.0) != 0.0;
        fx.ahead = num("HY4_FETCH_AHEAD", 0.0) != 0.0;
        if (hs_host_fetch) { fx.ahead = false; fx.k = 0; }
        fx.decay = (float) std::exp(-1.0 / std::max(1.0, num("HY4_FETCH_HORIZON", 256.0)));
        std::vector<Layer*> ls;
        size_t blob = 0;
        long long n_vram = 0;
        if (hs_host_fetch) {
            for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
                Layer& l = HSL[(size_t) il];
                if (l.blob == 0) continue;
                n_vram += l.n_res;
                ls.push_back(&l);
                blob = std::max(blob, l.blob);
            }
        } else
        for (Layer& l : L) {
            if (l.dense || l.mtp || l.ext) continue;
            n_vram += l.n_res;
            if (!l.partial() || l.tpm >= 0) continue;
            ls.push_back(&l);
            blob = std::max(blob, l.blob);
        }
        if (ls.empty()) {
            fx.want = 0;
            return true;
        }
        fx.file = fetch_file();
        fx.key = fetch_key(n_vram, blob);
        const char* a1 = std::getenv("HY4_FETCH_MEASURE");
        const char* a2 = std::getenv("HY4_Q4X_MEASURE");
        const bool again = (a1 && std::atoi(a1) != 0) || (a2 && std::atoi(a2) != 0);
        if (fx.want == 1 && !again) {
            const std::string m = pcie::cal_get(fx.file, fx.key);   // "mode k ms_lane ms_gpu ms_mix date"
            char md[16] = "", day[32] = "?";
            int mk = 0;
            if (!m.empty() && std::sscanf(m.c_str(), "%15s %d %lf %lf %lf %31s", md, &mk, &fx.ms[0], &fx.ms[1], &fx.ms[2],
                                          day) >= 5) {
                fx.memo = true;
                const std::string mds = md;
                fx.mode = mds == "gpu" ? 1 : mds == "mix" && mk > 0 ? 2 : 0;
                fx.k = mk;
                if (fx.mode == 0) {
                    std::snprintf(buf, sizeof buf, "INFO GPU fetch: the CPU lane - measured the fastest on this PC (%s: a "
                                  "token %.1f ms on the lane, %.1f with every expert on the GPU, %.1f mixed; %s)", day,
                                  fx.ms[0], fx.ms[1], fx.ms[2], fx.file.c_str());
                    info.push_back(buf);
                    fx.want = 0;
                    return true;
                }
            }
        }
        // the copies in RAM, a layer at a time while the RAM holds them
        const double tot = (double) ram_total(), head = std::max(4.0 * 1073741824.0, 0.1 * tot);
        double budget = (double) ram_available() - head;
        if (const char* gb = std::getenv("HY4_FETCH_GB")) budget = std::min(budget, std::atof(gb) * 1e9);
        fx.lane_store = lane && lane->nodes() == 1 && num("HY4_FETCH_LANE_FILE", 0.0) == 0.0;
        bool pin_failed = false;
        int n_copied = 0;
        auto par_for = [&](int n, const std::function<void(int)>& fn) {
            if (lane) { lane->parallel_for(n, fn); return; }
            const int nth = std::min(n, std::max(1, (int) std::thread::hardware_concurrency()));
            std::atomic<int> next{0};
            std::vector<std::thread> th;
            for (int w = 0; w < nth; ++w)
                th.emplace_back([&] { for (int i; (i = next.fetch_add(1)) < n;) fn(i); });
            for (auto& t : th) t.join();
        };
        if (hs_host_fetch) {
            fx.hptr_h.assign((size_t) g.n_layer, {});
            for (Layer* lp : ls) {
                Layer& l = *lp;
                const size_t bytes = (size_t) g.n_expert * l.blob;
                if ((double) bytes > budget || pin_failed) {
                    err = "helper split host: no pinned RAM budget for layer " + std::to_string(l.il);
                    return false;
                }
                uint8_t* mem = (uint8_t*) ram_alloc(bytes);
                if (mem == nullptr) {
                    err = "helper split host: no RAM for layer " + std::to_string(l.il) + "'s expert copy";
                    return false;
                }
                const double tf = now_s();
                const CpuExperts& cx = l.cex;
                par_for(g.n_expert * 3, [&](int it) {
                    const int e = it / 3, r = it % 3;
                    uint8_t* d = mem + (size_t) e * l.blob + l.tr[r];
                    if (r == 0) std::memcpy(d, cx.G((size_t) e), cx.g_stride);
                    else if (r == 1) std::memcpy(d, cx.U((size_t) e), cx.g_stride);
                    else std::memcpy(d, cx.D((size_t) e), cx.d_stride);
                });
                fx.fill_s += now_s() - tf;
                const double tq = now_s();
                const bool pinned =
                    cudaHostRegister(mem, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess;
                if (!pinned) { (void) cudaGetLastError(); pin_failed = true; }
                fx.pin_s += now_s() - tq;
                if (!pinned) {
                    ram_free(mem, bytes);
                    err = "helper split host: cudaHostRegister failed for layer " + std::to_string(l.il);
                    return false;
                }
                fx.mem.push_back(mem);
                fx.bytes.push_back(bytes);
                fx.pinned.push_back(1);
                fx.gb += (double) bytes / 1e9;
                budget -= (double) bytes;
                ++n_copied;
                l.fx_mem = mem;
                Gpu& gp = G[(size_t) l.gpu];
                CK(cudaSetDevice(gp.dev));
                void* dp = nullptr;
                if (cudaHostGetDevicePointer(&dp, mem, 0) != cudaSuccess || dp == nullptr) {
                    (void) cudaGetLastError();
                    err = "helper split host: device pointer for layer " + std::to_string(l.il) + " failed";
                    return false;
                }
                std::vector<unsigned long long> hp((size_t) g.n_expert);
                for (int e = 0; e < g.n_expert; ++e)
                    hp[(size_t) e] = (unsigned long long) ((uint8_t*) dp + (size_t) e * l.blob);
                fx.hptr_h[(size_t) l.il] = hp;   // host-side table for prompt / static stage staging
                if (!gp.alloc(l.fx_hptr, (size_t) g.n_expert, err) ||
                    !gp.alloc(l.fx_owner, (size_t) std::max(1, l.n_res), err) ||
                    !gp.alloc(l.fx_score, (size_t) g.n_expert, err) ||
                    !gp.alloc(l.fx_own, (size_t) g.n_expert, err))
                    return false;
                CK(cudaMemcpy(l.fx_hptr, hp.data(), sizeof(unsigned long long) * g.n_expert, cudaMemcpyHostToDevice));
                // owner mask: this helper GPU owns the cold experts the lead does not hold; -1 = not owned here
                std::vector<int> own((size_t) g.n_expert, -1);
                for (int e = 0; e < g.n_expert; ++e)
                    if (!((size_t) l.il < L.size() && L[(size_t) l.il].slot_of[(size_t) e] >= 0)) own[(size_t) e] = 0;
                CK(cudaMemcpy(l.fx_own, own.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice));
                l.fx_slot0 = l.slot_of;
                l.fx_score0.assign((size_t) g.n_expert, 0.0f);
                if (hot.loaded && (size_t) (l.il + 1) * g.n_expert <= hot.score.size()) {
                    std::copy(hot.score.begin() + (size_t) l.il * g.n_expert, hot.score.begin() + (size_t) (l.il + 1) * g.n_expert,
                              l.fx_score0.begin());
                }
                if (!fetch_put_slots(l, err)) return false;
                l.fx_on = true;
                ++fx.layers;
            }
            if (fx.layers != (int) ls.size()) {
                err = "helper split host: the GPU fetch initialised " + std::to_string(fx.layers) + " of " +
                      std::to_string(ls.size()) + " expert layers";
                return false;
            }
        } else
        for (Layer* lp : ls) {
            Layer& l = *lp;
            const size_t bytes = (size_t) g.n_expert * l.blob;
            if ((double) bytes > budget || pin_failed) break;
            uint8_t* mem = (uint8_t*) ram_alloc(bytes);
            if (mem == nullptr) break;
            const double tf = now_s();
            const CpuExperts& cx = l.cex;
            lane->parallel_for(g.n_expert * 3, [&](int it) {
                const int e = it / 3, r = it % 3;
                uint8_t* d = mem + (size_t) e * l.blob + l.tr[r];
                if (r == 0) std::memcpy(d, cx.G((size_t) e), cx.g_stride);
                else if (r == 1) std::memcpy(d, cx.U((size_t) e), cx.g_stride);
                else std::memcpy(d, cx.D((size_t) e), cx.d_stride);
            });
            fx.fill_s += now_s() - tf;
            const double tq = now_s();
            const bool pinned =
                cudaHostRegister(mem, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess;
            if (!pinned) {
                (void) cudaGetLastError();
                pin_failed = true;
            }
            fx.pin_s += now_s() - tq;
            if (!pinned && !fx.lane_store) {
                ram_free(mem, bytes);
                break;
            }
            fx.mem.push_back(mem);
            fx.bytes.push_back(bytes);
            fx.pinned.push_back(pinned ? 1 : 0);
            fx.gb += (double) bytes / 1e9;
            budget -= (double) bytes;
            ++n_copied;
            l.fx_mem = mem;
            if (fx.lane_store) {   // (the same bytes: the lane's answers unchanged)
                l.fx_file[0] = l.cex.gate;
                l.fx_file[1] = l.cex.up;
                l.fx_file[2] = l.cex.down;
                l.fx_step0 = l.cex.step;
                l.cex.gate = mem + l.tr[0];
                l.cex.up = mem + l.tr[1];
                l.cex.down = mem + l.tr[2];
                l.cex.step = l.blob;
            }
            if (!pinned) continue;
            Gpu& gp = G[(size_t) l.gpu];
            CK(cudaSetDevice(gp.dev));
            void* dp = nullptr;   // (WDDM: the device may address it elsewhere)
            if (cudaHostGetDevicePointer(&dp, mem, 0) != cudaSuccess || dp == nullptr) {
                (void) cudaGetLastError();
                continue;
            }
            std::vector<unsigned long long> hp((size_t) g.n_expert);
            for (int e = 0; e < g.n_expert; ++e) hp[(size_t) e] = (unsigned long long) ((uint8_t*) dp + (size_t) e * l.blob);
            if (!gp.alloc(l.fx_hptr, (size_t) g.n_expert, err) || !gp.alloc(l.fx_owner, (size_t) std::max(1, l.n_res), err) ||
                !gp.alloc(l.fx_score, (size_t) g.n_expert, err))
                return false;
            CK(cudaMemcpy(l.fx_hptr, hp.data(), sizeof(unsigned long long) * g.n_expert, cudaMemcpyHostToDevice));
            l.fx_slot0 = l.slot_of;
            l.fx_score0.assign((size_t) g.n_expert, 0.0f);
            if (hot.loaded && (size_t) (l.il + 1) * g.n_expert <= hot.score.size()) {
                std::copy(hot.score.begin() + (size_t) l.il * g.n_expert, hot.score.begin() + (size_t) (l.il + 1) * g.n_expert,
                          l.fx_score0.begin());
            } else if ((size_t) (l.il + 1) * g.n_expert <= prof_in.size()) {   // (as 256 tokens of history)
                const uint32_t* c = prof_in.data() + (size_t) l.il * g.n_expert;
                double sum = 0;
                for (int e = 0; e < g.n_expert; ++e) sum += c[e];
                for (int e = 0; sum > 0 && e < g.n_expert; ++e)
                    l.fx_score0[(size_t) e] = (float) (c[e] / sum * g.n_used * 256.0);
            }
            if (!fetch_put_slots(l, err)) return false;
            l.fx_on = true;
            ++fx.layers;
        }
        if (fx.layers == 0) {
            if (hs_host_fetch) {
                err = "helper split host: no expert layers copied and pinned in RAM";
                return false;
            }
            std::snprintf(buf, sizeof buf, "INFO GPU fetch: off - no layer's experts copied and pinned in RAM (%.1f GB free "
                          "beyond a headroom of %.1f GB; %s)", std::max(0.0, budget) / 1e9, head / 1e9,
                          pin_failed ? "the system pinned none" : "a layer's copy takes more");
            info.push_back(buf);
            fx.want = 0;
            return true;
        }
        for (size_t gi = 0; gi < G.size(); ++gi) {   // (each GPU's scratch; its staging slots the prompt's)
            Gpu& gp = G[gi];
            bool any = false;
            for (Layer* lp : ls) any |= lp->fx_on && lp->gpu == (int) gi;
            if (!any) continue;
            CK(cudaSetDevice(gp.dev));
            k::FetchScratch& s = gp.fxs;
            if (!gp.alloc(s.eptr, 1024, err) || !gp.alloc(s.who, (size_t) W * 16, err) || !gp.alloc(s.src, (size_t) W * 16, err) ||
                !gp.alloc(s.dst, (size_t) W * 16, err) || !gp.alloc(s.nf, 1, err) || !gp.alloc(s.stats, 16, err) ||
                !gp.alloc(gp.fxa[0].src, (size_t) W * 16, err) || !gp.alloc(gp.fxa[0].dst, (size_t) W * 16, err) ||
                !gp.alloc(gp.fxa[1].src, (size_t) W * 16, err) || !gp.alloc(gp.fxa[1].dst, (size_t) W * 16, err) ||
                !gp.alloc(gp.fxa[1].nf, 1, err) ||
                !gp.alloc(gp.fxa[0].nf, 1, err) || !gp.alloc(gp.fx_rl, (size_t) W * g.n_expert, err) ||
                !gp.alloc(gp.fx_ids, (size_t) W * 16, err) || !gp.alloc(gp.fx_rw, (size_t) W * 16, err))
                return false;
            s.stage = gp.stage;
            s.n_stage = std::min(kStage, W * 16);
            if (hs_host_fetch) s.n_stage = std::min(hs_stage_slots > 0 ? hs_stage_slots : stage_slots(), W * 16);
            fx.n_stage = s.n_stage;
            CK(cudaMemset(s.stats, 0, sizeof(unsigned long long) * 16));
            gp.fxa[0].stats = gp.fxa[1].stats = s.stats + 8;
            CK(cudaStreamCreateWithFlags(&gp.fxst, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&gp.fx_ev0, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&gp.fx_ev1, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&gp.fx_ev2, cudaEventDisableTiming));
            int sms = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, gp.dev);
            fx.blocks = std::max(fx.blocks, (int) num("HY4_FETCH_BLOCKS", 2.0 * std::max(1, sms)));
        }
        if (!h_who) CK(cudaMallocHost(&h_who, sizeof(int) * W * 16));
        if (!fetch_rate(*ls.front(), fx.gbs, err)) return false;
        if (hot.on && fetch_pending()) {   // (auto's trial: its CPU lane turn timed with HY4_HOT, as the lane runs)
            hot.want = true;
            hot.on = false;
        } else if (hot.on) {
            hot.on = false;
            info.push_back("INFO HY4_HOT: off with the GPU fetch (the fetch's own cache follows the routing)");
        }
        if (fx.want == 2) fx.mode = 1;
        if (fx.want == 3) fx.mode = 2;
        if (hs_host_fetch)
            info.push_back(std::string("INFO GPU fetch (helper host): ") + std::to_string(fx.layers) +
                           " expert layers' copies in pinned RAM (" + std::to_string((int) fx.gb) + " GB) into " +
                           std::to_string(hs_peer_slots) + " slots/layer");
        std::snprintf(buf, sizeof buf, "INFO GPU fetch: %d of %zu CPU-lane layers' experts copied into RAM (%.1f GB, %.1f s; "
                      "pinned in %.1f s%s), the GPU copies them at %.1f GB/s; %s%s", fx.layers, ls.size(), fx.gb,
                      fx.fill_s, fx.pin_s, fx.lane_store ? "; the CPU lane reads them there" : "", fx.gbs,
                      fx.want == 1 && !fx.memo ? "measured at the first token steps" : fetch_name(fx.mode),
                      fx.mode == 2 ? (" " + std::to_string(fx.k)).c_str() : "");
        info.push_back(buf);
        (void) n_copied;
        return true;
    }
    // a layer's slot tables as loaded (fx_slot0), its slots' experts and its scores to the device
    bool fetch_put_slots(Layer& l, std::string& err) {
        std::vector<int> own((size_t) std::max(1, l.n_res), -1);
        for (int e = 0; e < g.n_expert; ++e)
            if (l.fx_slot0[(size_t) e] >= 0) own[(size_t) l.fx_slot0[(size_t) e]] = e;
        l.slot_of = l.fx_slot0;
        CK(cudaMemcpy(l.slot_d, l.slot_of.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(l.fx_owner, own.data(), sizeof(int) * own.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(l.fx_score, l.fx_score0.data(), sizeof(float) * g.n_expert, cudaMemcpyHostToDevice));
        return true;
    }
    // fetch_copy's rate on this GPU: 16 experts of layer l from RAM into the staging slots (GB/s)
    bool fetch_rate(Layer& l, double& gbs, std::string& err) {
        Gpu& gp = G[(size_t) l.gpu];
        CK(cudaSetDevice(gp.dev));
        const int n = std::min(16, gp.fxs.n_stage);
        std::vector<unsigned long long> src((size_t) n), dst((size_t) n);
        CK(cudaMemcpy(src.data(), l.fx_hptr, sizeof(unsigned long long) * n, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) dst[(size_t) i] = (unsigned long long) (gp.stage + (size_t) i * l.blob);
        const unsigned nf = (unsigned) n;
        CK(cudaMemcpy(gp.fxs.src, src.data(), sizeof(unsigned long long) * n, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(gp.fxs.dst, dst.data(), sizeof(unsigned long long) * n, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(gp.fxs.nf, &nf, sizeof nf, cudaMemcpyHostToDevice));
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        for (int r = 0; r < 2; ++r) k::fetch_copy(gp.fxs, l.blob, fx.blocks, gp.s);   // (the pages mapped first)
        CK(cudaStreamSynchronize(gp.s));
        CK(cudaEventRecord(a, gp.s));
        for (int r = 0; r < 4; ++r) k::fetch_copy(gp.fxs, l.blob, fx.blocks, gp.s);
        CK(cudaEventRecord(b, gp.s));
        CK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, a, b));
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        const unsigned zero = 0;
        CK(cudaMemcpy(gp.fxs.nf, &zero, sizeof zero, cudaMemcpyHostToDevice));
        gbs = ms > 0.0f ? 4.0 * n * (double) l.blob / 1e6 / ms : 0.0;
        return true;
    }
    // a token window's picks of layer l resolved and the GPU's misses copied (on the fetch stream, beside the layer's
    // latent and shared-expert GEMVs); the expert kernels wait for gp.fx_ev1
    bool fetch_layer(Layer& l, Gpu& gp, int T, std::string& err) {
        k::FetchLayer fl;
        fl.slot = l.slot_d;
        fl.owner = l.fx_owner;
        fl.score = l.fx_score;
        fl.hptr = l.fx_hptr;
        fl.vram = l.experts;
        fl.blob = l.blob;
        fl.n_res = l.n_res;
        fl.n_exp = g.n_expert;
        if (l.fx_own) {   // host-backed helper: only this unit's owned experts are resolved here
            fl.own = l.fx_own;
            fl.unit = 0;
        }
        const bool cache = fx.mode == 1 && fx.cache;
        k::fetch_resolve(gp.ids, T, g.n_used, fl, gp.fxs, fx.mode == 1 ? -1 : fx.k, cache, fx.decay, gp.s);
        CK(cudaEventRecord(gp.fx_ev0, gp.s));
        CK(cudaStreamWaitEvent(gp.fxst, gp.fx_ev0, 0));
        k::fetch_copy(gp.fxs, l.blob, fx.blocks, gp.fxst);
        CK(cudaEventRecord(gp.fx_ev1, gp.fxst));
        if (cache) fx.dirty = true;
        return true;
    }
    // gpu's look-ahead: layer nl's router on this layer's FFN input (gp.xf) - a guess at its picks - and the guessed
    // misses its cache takes copied on the fetch stream behind this layer's own copies, so they cross the bus while
    // this layer computes; nl's own resolve then finds them in VRAM (a wrong guess costs the copy and the slot only:
    // what is computed is the same)
    bool fetch_ahead(Layer& nl, Gpu& gp, int T, std::string& err) {
        if (!mm(gp, nl.router, gp.xf, g.n_embd, T, gp.fx_rl, g.n_expert)) {
            err = "layer " + std::to_string(nl.il) + ": the look-ahead's router did not take its shapes";
            return false;
        }
        k::router(gp.fx_rl, T, g.n_expert, nl.router_b, g.n_used, g.w_norm, g.w_scale, gp.fx_ids, gp.fx_rw, gp.s);
        k::FetchLayer fl;
        fl.slot = nl.slot_d;
        fl.owner = nl.fx_owner;
        fl.score = nl.fx_score;
        fl.hptr = nl.fx_hptr;
        fl.vram = nl.experts;
        fl.blob = nl.blob;
        fl.n_res = nl.n_res;
        fl.n_exp = g.n_expert;
        k::FetchScratch& fa = gp.fxa[nl.il & 1];
        k::fetch_resolve(gp.fx_ids, T, g.n_used, fl, fa, -1, true, fx.decay, gp.s, true);
        CK(cudaEventRecord(gp.fx_ev2, gp.s));
        CK(cudaStreamWaitEvent(gp.fxst, gp.fx_ev2, 0));
        k::fetch_copy(fa, nl.blob, fx.blocks, gp.fxst);
        return true;
    }
    // the host's slot tables read back from the devices (gpu's cache moves them): before a prompt chunk
    bool fetch_sync_slots(std::string& err) {
        if (!fx.dirty) return true;
        for (Layer& l : L) {
            if (!l.fx_on) continue;
            Gpu& gp = G[(size_t) l.gpu];
            CK(cudaSetDevice(gp.dev));
            CK(cudaStreamSynchronize(gp.s));
            CK(cudaMemcpy(l.slot_of.data(), l.slot_d, sizeof(int) * g.n_expert, cudaMemcpyDeviceToHost));
        }
        // host-backed helper: the fetch layers are HSL[] (not L[]).  Read their slot tables back too, otherwise the
        // static stage's host-expert list (built from pl.slot_of) is stale after a decode moved slots.
        if (hs_host)
            for (Layer& l : HSL) {
                if (!l.fx_on) continue;
                Gpu& gp = G[(size_t) l.gpu];
                CK(cudaSetDevice(gp.dev));
                CK(cudaStreamSynchronize(gp.s));
                CK(cudaMemcpy(l.slot_of.data(), l.slot_d, sizeof(int) * g.n_expert, cudaMemcpyDeviceToHost));
            }
        fx.dirty = false;
        return true;
    }
    // the slots as loaded (after a trial of gpu): the experts that moved copied back from RAM
    bool fetch_restore(std::string& err) {
        for (Layer& l : L) {
            if (!l.fx_on) continue;
            Gpu& gp = G[(size_t) l.gpu];
            CK(cudaSetDevice(gp.dev));
            CK(cudaStreamSynchronize(gp.s));
            std::vector<int> own((size_t) std::max(1, l.n_res));
            CK(cudaMemcpy(own.data(), l.fx_owner, sizeof(int) * own.size(), cudaMemcpyDeviceToHost));
            for (int e = 0; e < g.n_expert; ++e) {
                const int s0 = l.fx_slot0[(size_t) e];
                if (s0 >= 0 && own[(size_t) s0] != e)
                    CK(cudaMemcpy(l.experts + (size_t) s0 * l.blob, l.fx_mem + (size_t) e * l.blob, l.blob,
                                  cudaMemcpyHostToDevice));
            }
            if (!fetch_put_slots(l, err)) return false;
        }
        fx.dirty = false;
        return true;
    }
    // a first start's lane verdict: the copies given back and the lane on the file's tensors again, as in every start
    // after it (the verdict found, no copies made) - the RAM theirs (the 4-bit copies, the file's cache), so the
    // same prompt route and the same tokens.  Not while a placer thread reads the lane's view (HY4_LANE_WARM)
    bool fetch_release(std::string& err) {
        if (fx.lane_store && placing.load()) return true;
        for (Gpu& gp : G) {
            CK(cudaSetDevice(gp.dev));
            if (gp.s) CK(cudaStreamSynchronize(gp.s));
            if (gp.fxst) CK(cudaStreamSynchronize(gp.fxst));
        }
        for (Layer& l : L) {
            if (!l.fx_mem) continue;
            if (fx.lane_store) {
                l.cex.gate = l.fx_file[0];
                l.cex.up = l.fx_file[1];
                l.cex.down = l.fx_file[2];
                l.cex.step = l.fx_step0;
            }
            l.fx_mem = nullptr;
            l.fx_on = false;
        }
        const double gb = fx.gb;
        for (size_t i = 0; i < fx.mem.size(); ++i) {
            if (fx.pinned[i]) cudaHostUnregister(fx.mem[i]);
            ram_free(fx.mem[i], fx.bytes[i]);
        }
        fx.mem.clear();
        fx.bytes.clear();
        fx.pinned.clear();
        fx.gb = 0;
        fx.layers = 0;
        fx.want = 0;
        fx.mode = 0;
        fx.dirty = false;
        char buf[160];
        std::snprintf(buf, sizeof buf, "INFO GPU fetch: its copies (%.1f GB) given back - the CPU lane reads the "
                      "model's file, as the starts after this one", gb);
        info.push_back(buf);
        return true;
    }
    void fetch_report() {
        if (fx.prof && fx.p_tok > 0)
            std::fprintf(stderr, "maya-hy4: HY4_FETCH_PROF: %lld window tokens - a token %.2f ms of the host queueing the "
                         "layers, %.2f ms of the GPU's layers, %.2f ms wall\n", fx.p_tok, fx.p_host * 1e3 / fx.p_tok,
                         fx.p_gpu * 1e3 / fx.p_tok, fx.p_wall * 1e3 / fx.p_tok);
        if (fx.layers == 0) return;
        unsigned long long t[16] = {0};
        for (Gpu& gp : G) {
            if (!gp.fxs.stats) continue;
            unsigned long long v[16];
            cudaSetDevice(gp.dev);
            if (cudaMemcpy(v, gp.fxs.stats, sizeof v, cudaMemcpyDeviceToHost) != cudaSuccess) continue;
            for (int i = 0; i < 16; ++i) t[i] += v[i];
        }
        if (t[0] == 0) return;
        const double n = (double) t[0];
        std::fprintf(stderr, "maya-hy4: GPU fetch (%s): %llu routed picks in its layers - %.1f%% in VRAM, %.1f%% on the "
                     "CPU lane; %llu experts copied over the bus (%llu of them into the cache), %llu read in place; the "
                     "look-ahead: %llu guessed picks, %llu copied ahead\n",
                     fetch_name(fx.mode), t[0], 100.0 * (double) t[1] / n, 100.0 * (double) t[4] / n, t[2], t[5], t[3],
                     t[8], t[10]);
    }
    void count_routes(int il, int T) {
        std::lock_guard<std::mutex> lk(cnt_mu);   // (q4x_builder copies the counts)
        if (prof_cnt.empty()) prof_cnt.assign((size_t) g.n_layer * g.n_expert, 0);
        if (il >= g.n_layer) return;
        uint32_t* c = prof_cnt.data() + (size_t) il * g.n_expert;
        for (int i = 0; i < T * g.n_used; ++i) ++c[shost().h_ids[i]];
    }

    // HY4_KV_GROW (opt-in, HY4_KV_GROW=1; one GPU, the latent cache in VRAM - no KV streaming -, no GPU fetch): an
    // indexed layer's latent cache is allocated for the whole context (--max-context), but a conversation uses its first
    // `end` positions.  The rest lends its room to more of the layer's routed experts: the cache and the VRAM experts
    // are one allocation, the cache first, and grow_k slots just below the experts' own live in the cache's tail - the
    // experts' base moved down by grow_k blobs, the slots renumbered (the experts already in VRAM keep their bytes and
    // addresses).  Between answers (idle) the room past end + kGrowRoom positions takes the layer's most routed experts
    // of the CPU lane (HY4_HOT's scores); a window that would write a row inside the lent room first gives slots back
    // (their experts to the CPU lane again - no copies, the slot tables only), so the cache holds every position as
    // before.  The experts in VRAM change between answers only, as HY4_HOT's: an answer runs on one placement.
    static constexpr int64_t kGrowRoom = 16384, kGrowStep = 8192;
    int64_t grow_cap = std::numeric_limits<int64_t>::max();   // (positions every growing layer's cache holds: none lent yet)
    int64_t grow_lent = 0, grow_back = 0, grow_moves = 0;
    int grow_said = 0;
    bool grow_wanted() const {
        const char* e = std::getenv("HY4_KV_GROW");
        return e && *e && std::atoi(e) != 0 && G.size() == 1 && tp <= 1 && kv_res() == 0 && !o.trial;
    }
    bool grow_any() const {
        for (const Layer& l : L)
            if (l.grow_buf != nullptr) return true;
        return false;
    }
    // every growing layer's cache to hold `cap` positions at least (and no more than it must: the rest lent) - slots
    // given back first where the cap rises, the most routed lane experts copied in where it falls
    bool grow_set(int64_t cap, std::string& err) {
        cap = std::min<int64_t>(std::max<int64_t>(cap, 0), o.max_ctx);
        if (fx.mode != 0) return true;   // (the GPU fetch owns the slots)
        const size_t kvb = (size_t) o.max_ctx * kv_rb();
        int64_t held = o.max_ctx;
        for (Layer& l : L) {
            if (l.grow_buf == nullptr) continue;
            Gpu& gp = G[(size_t) l.gpu];
            const int want = cap >= o.max_ctx ? 0 : (int) std::min<size_t>((kvb - (size_t) cap * kv_rb()) / l.blob,
                                                                          (size_t) (g.n_expert - (l.n_res - l.grow_k)));
            if (want < l.grow_k) {   // (the lowest slots - the cache's next rows - back to the CPU lane)
                const int d = l.grow_k - want;
                for (int e = 0; e < g.n_expert; ++e) {
                    int& sl = l.slot_of[(size_t) e];
                    if (sl >= 0) sl = sl < d ? -1 : sl - d;
                }
                l.experts += (size_t) d * l.blob;
                l.n_res -= d;
                l.grow_k = want;
                grow_back += d;
                CK(cudaMemcpyAsync(l.slot_d, l.slot_of.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice, gp.s));
            } else if (want > l.grow_k && sh[0].h_stage != nullptr) {   // (the lane's most routed ones into new lowest slots)
                const float* sc = hot.score.size() >= (size_t) (l.il + 1) * g.n_expert
                                      ? hot.score.data() + (size_t) l.il * g.n_expert : nullptr;
                std::vector<int> cand;
                for (int e = 0; e < g.n_expert; ++e)
                    if (l.slot_of[(size_t) e] < 0) cand.push_back(e);
                if (sc) std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return sc[a] > sc[b]; });
                const int a = std::min<int>(want - l.grow_k, (int) cand.size());
                if (a <= 0) continue;
                CK(cudaSetDevice(gp.dev));
                uint8_t* base = l.experts - (size_t) a * l.blob;
                for (int b0 = 0; b0 < a; b0 += kStage) {   // (the new slots' bytes first; the tables after)
                    const int nb = std::min<int>(kStage, a - b0);
                    auto gather = [&](int it) {
                        const int i = it / 3, role = it % 3;
                        const size_t e = (size_t) cand[(size_t) (b0 + i)];
                        uint8_t* dst = sh[0].h_stage + (size_t) i * stage_blob + l.tr[role];
                        const uint8_t* src = role == 0 ? l.cex.G(e) : role == 1 ? l.cex.U(e) : l.cex.D(e);
                        std::memcpy(dst, src, role == 2 ? l.cex.d_stride : l.cex.g_stride);
                    };
                    if (lane && nb >= 2) lane->parallel_for(nb * 3, gather);
                    else
                        for (int it = 0; it < nb * 3; ++it) gather(it);
                    for (int i = 0; i < nb; ++i)
                        CK(cudaMemcpyAsync(base + (size_t) (b0 + i) * l.blob, sh[0].h_stage + (size_t) i * stage_blob,
                                           l.tr[2] + l.cex.d_stride, cudaMemcpyHostToDevice, gp.s));
                    CK(cudaStreamSynchronize(gp.s));   // (the staging blobs taken before they are reused)
                }
                for (int e = 0; e < g.n_expert; ++e) {
                    int& sl = l.slot_of[(size_t) e];
                    if (sl >= 0) sl += a;
                }
                for (int i = 0; i < a; ++i) l.slot_of[(size_t) cand[(size_t) i]] = i;
                l.experts = base;
                l.n_res += a;
                l.grow_k += a;
                grow_lent += a;
                CK(cudaMemcpyAsync(l.slot_d, l.slot_of.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice, gp.s));
            }
            held = std::min<int64_t>(held, (int64_t) ((kvb - (size_t) l.grow_k * l.blob) / kv_rb()));
        }
        int lent = 0;
        for (const Layer& l : L) lent += l.grow_k;
        if (lent != grow_said)
            std::fprintf(stderr, "maya-hy4: HY4_KV_GROW: %d more routed experts in VRAM, in the latent cache's room past "
                         "%lld positions\n", lent, (long long) held);
        grow_said = lent;
        grow_cap = held;
        ++grow_moves;
        return true;
    }
    // a window writes rows p0 .. p1 - 1: the lent room given back first where they reach it
    bool grow_fit(int64_t p1, std::string& err) {
        if (p1 <= grow_cap) return true;
        return grow_set(std::min<int64_t>(o.max_ctx, (p1 + kGrowStep - 1) / kGrowStep * kGrowStep + kGrowStep), err);
    }
    // HY4_HOT (see Hot): its settings and the scores a start begins with - the file's, else the profile's counts
    // as 256 tokens of history, else none.  On unless HY4_HOT=0 (tensor parallel: HY4_HOT=1 only)
    void hot_init() {
        const char* on = std::getenv("HY4_HOT");
        const bool set = on && *on;
        hot.asked = set && std::atoi(on) != 0;
        hot.on = set ? hot.asked : tp <= 1;
        if (!hot.on) return;
        auto num = [](const char* k, double d) {
            const char* v = std::getenv(k);
            return v && *v ? std::atof(v) : d;
        };
        hot.max_swaps = (int) std::min<double>(hot.max_swaps, std::max(0.0, num("HY4_HOT_SWAPS", hot.max_swaps)));
        hot.horizon = std::max(1.0, num("HY4_HOT_HORIZON", hot.horizon));
        hot.margin = std::max(0.0, num("HY4_HOT_MARGIN", hot.margin));
        hot.log = std::getenv("HY4_HOT_LOG") != nullptr;
        const char* f = std::getenv("HY4_HOT_FILE");
        hot.file = f ? std::string(f) : o.pack + "/expert-hot.bin";
        const size_t n = (size_t) g.n_layer * g.n_expert;
        hot.score.assign(n, 0.0f);
        hot.win.assign(n, 0);
        hot.pend.assign((size_t) g.n_layer * W * g.n_used, 0);
        hot.pend_on.assign((size_t) g.n_layer, 0);
        // the scores of a file (HY4_HOT's format) for this model: false where it is none or another model's
        auto read_scores = [&](const std::string& path) {
            std::ifstream in(path, std::ios::binary);
            char magic[8];
            int32_t hd[2] = {0, 0};
            std::vector<float> v(n);
            if (in && in.read(magic, 8) && std::memcmp(magic, "HY4HOT1", 8) == 0 && in.read((char*) hd, sizeof hd) &&
                hd[0] == g.n_layer && hd[1] == g.n_expert && in.read((char*) v.data(), (std::streamsize) (n * 4))) {
                hot.score = std::move(v);
                return true;
            }
            return false;
        };
        if (!hot.file.empty()) hot.loaded = read_scores(hot.file);
        // (HY4_HOT_SEED: the scores Maya ships for this model - used where this PC has no file of its own yet, so a
        //  first start places the experts as every start after it; a file here, even an empty one - maya
        //  --speed-calibration leaves it - is this PC's own, and the seed is not read)
        const char* seed = std::getenv("HY4_HOT_SEED");
        if (!hot.loaded && seed && *seed && !hot.file.empty() && !std::ifstream(hot.file, std::ios::binary).good()) {
            hot.loaded = hot.seeded = read_scores(seed);
        }
        const char* learn = std::getenv("HY4_HOT_LEARN");
        hot.learn = !o.trial && !hot.file.empty() && (!hot.loaded || (learn && std::atoi(learn) != 0));
        if (!hot.loaded && prof_in.size() >= n)
            for (int il = 0; il < g.n_layer; ++il) {
                const uint32_t* c = prof_in.data() + (size_t) il * g.n_expert;
                double sum = 0;
                for (int e = 0; e < g.n_expert; ++e) sum += c[e];
                for (int e = 0; sum > 0 && e < g.n_expert; ++e)
                    hot.score[(size_t) il * g.n_expert + e] = (float) (c[e] / sum * g.n_used * 256.0);
            }
    }
    // a token window's routes of layer l (in h_ids) kept aside until its kept rows are known (hot_settle)
    void hot_count(const Layer& l, int T) {
        if (!hot.rec || l.mtp || l.il < 0 || l.il >= g.n_layer || T > W || T != hot.pend_T) return;
        std::copy(shost().h_ids, shost().h_ids + (size_t) T * g.n_used, hot.pend.begin() + (size_t) l.il * W * g.n_used);
        hot.pend_on[(size_t) l.il] = 1;
    }
    // the last token window's rows before position `end` kept - their routes into the window's picks - the others
    // dropped (a forward from an earlier position reads them again: drafts not kept)
    void hot_settle(int64_t end) {
        if (hot.pend_T <= 0) return;
        const int keep = (int) std::max<int64_t>(0, std::min<int64_t>(hot.pend_T, end - hot.pend_pos));
        const int nu = g.n_used;
        const std::vector<Layer>& LL = lane_layers();
        for (int il = 0; keep > 0 && il < g.n_layer; ++il) {
            if (!hot.pend_on[(size_t) il]) continue;
            uint32_t* c = hot.win.data() + (size_t) il * g.n_expert;
            const int* r = hot.pend.data() + (size_t) il * W * nu;
            const Layer* l = (size_t) il < LL.size() && LL[(size_t) il].il == il ? &LL[(size_t) il] : nullptr;
            for (int i = 0; i < keep * nu; ++i) {
                ++c[r[i]];
                hot.win_hits += l && !l->on_lane(r[i]);
            }
            hot.win_picks += keep * nu;
        }
        hot.win_tokens += keep;
        std::fill(hot.pend_on.begin(), hot.pend_on.end(), 0);
        hot.pend_T = 0;
    }
    // the kept picks folded into the scores (the old ones fading by the kept tokens), then up to max_swaps swaps of
    // a layer's lowest scored VRAM experts with its highest scored CPU-lane ones.  Between requests only (idle()):
    // the copies and the slot tables go on the layer GPU's stream, after what it has queued
    bool hot_rebalance(int max_swaps, std::string& err) {
        if (!hot.on) return true;
        const double t0 = now_s();
        const float decay = (float) std::exp(-(double) hot.win_tokens / hot.horizon);
        const int64_t wp = hot.win_picks, wh = hot.win_hits, kt = hot.win_tokens;
        hot.picks += wp;
        hot.hits += wh;
        hot.win_tokens = hot.win_picks = hot.win_hits = 0;
        struct Sw {
            float gain;
            int il, out, in;
        };
        std::vector<Sw> plan;
        size_t wanted = 0;
        std::vector<int> res, cpu;
        for (Layer& l : lane_layers()) {
            if ((!l.partial() && !l.hs_peer) || l.il >= g.n_layer) continue;
            float* sc = hot.score.data() + (size_t) l.il * g.n_expert;
            uint32_t* w = hot.win.data() + (size_t) l.il * g.n_expert;
            for (int e = 0; e < g.n_expert; ++e) {
                sc[e] = sc[e] * decay + (float) w[e];
                w[e] = 0;
            }
            if (tp > 1) continue;   // (tensor parallel: an expert's GPU is the load's - the scores place the next start)
            res.clear();
            cpu.clear();
            // (HY4_LEND: a lent expert - slot n_res + k - counts as one in VRAM, and one on its way into a record as
            //  one there: neither leaves nor takes a slot of the layer's own)
            for (int e = 0; e < g.n_expert; ++e) {
                const int sl = l.slot_of[(size_t) e];
                if (sl >= 0 && sl < l.n_res) res.push_back(e);
                else if (sl < 0 && !lend_busy_e(l.il, e)) cpu.push_back(e);
            }
            std::stable_sort(res.begin(), res.end(), [&](int a, int b) { return sc[a] < sc[b]; });
            std::stable_sort(cpu.begin(), cpu.end(), [&](int a, int b) { return sc[a] > sc[b]; });
            for (size_t i = 0; i < res.size() && i < cpu.size(); ++i) {
                if (sc[cpu[i]] <= (float) hot.ratio * sc[res[i]] + (float) hot.margin) break;
                plan.push_back({sc[cpu[i]] - sc[res[i]], l.il, res[i], cpu[i]});
            }
        }
        if (tp > 1 && tp_hot_on) {
            std::vector<hy4::TpHotSwap> tplan;
            for (int il = 0; il < g.n_layer; ++il) {
                if ((size_t) il >= TL[0].size() || !TL[0][(size_t) il].partial()) continue;
                const float* sc = hot.score.data() + (size_t) il * g.n_expert;
                std::vector<std::vector<int>> sof((size_t) tp);
                std::vector<std::vector<char>> se((size_t) tp);
                for (int m = 0; m < tp; ++m) {
                    sof[(size_t) m] = TL[(size_t) m][(size_t) il].slot_of;
                    se[(size_t) m] = TL[(size_t) m][(size_t) il].stream_e;
                }
                auto lp = hy4::plan_tp_hot_layer(il, sc, g.n_expert, sof, TL[0][(size_t) il].lane_e, se, hot.ratio, hot.margin);
                tplan.insert(tplan.end(), lp.begin(), lp.end());
            }
            wanted = tplan.size();
            std::stable_sort(tplan.begin(), tplan.end(), [](const hy4::TpHotSwap& a, const hy4::TpHotSwap& b) { return a.gain > b.gain; });
            if ((int) tplan.size() > max_swaps) tplan.resize((size_t) std::max(0, max_swaps));
            if (!tplan.empty()) {
                for (auto& gp : G) {
                    CK(cudaSetDevice(gp.dev));
                    if (gp.s) CK(cudaStreamSynchronize(gp.s));
                    if (gp.ps_s) CK(cudaStreamSynchronize(gp.ps_s));
                    gp.ps_pending = false;
                }
                std::fill(std::begin(stg_il), std::end(stg_il), -1);
                std::fill(std::begin(stg_np), std::end(stg_np), 0);
                std::vector<std::vector<char>> touched((size_t) tp, std::vector<char>((size_t) g.n_layer, 0));
                for (const hy4::TpHotSwap& sw : tplan) {
                    Layer& lm = TL[(size_t) sw.gpu_rank][(size_t) sw.il];
                    Layer& lk = TL[(size_t) sw.cpu_rank][(size_t) sw.il];
                    Layer& l0 = TL[0][(size_t) sw.il];
                    const int slot = lm.slot_of[(size_t) sw.out_e];
                    if (slot < 0) continue;
                    const size_t e_in = (size_t) sw.in_e;
                    const CpuExperts& cx = l0.cex;
                    std::memcpy(sh[0].h_stage + l0.tr[0], cx.G(e_in), cx.g_stride);
                    std::memcpy(sh[0].h_stage + l0.tr[1], cx.U(e_in), cx.g_stride);
                    std::memcpy(sh[0].h_stage + l0.tr[2], cx.D(e_in), cx.d_stride);
                    Gpu& gm_gpu = G[(size_t) mem[(size_t) sw.gpu_rank]];
                    CK(cudaSetDevice(gm_gpu.dev));
                    CK(cudaMemcpyAsync(lm.experts + (size_t) slot * lm.blob, sh[0].h_stage,
                                       l0.tr[2] + cx.d_stride, cudaMemcpyHostToDevice, gm_gpu.s));
                    CK(cudaStreamSynchronize(gm_gpu.s));
                    hy4::apply_tp_hot_layer_swap(sw.out_e, sw.in_e, lm.slot_of, l0.lane_e, lk.stream_e);
                    if (tp_ps_on && lk.ps_mem && (size_t) sw.in_e < lk.ps_of.size() && lk.ps_of[(size_t) sw.in_e] >= 0) {
                        const int q = ps_swap(lk.ps_of, lk.ps_ex, sw.out_e, sw.in_e);
                        const size_t e_out = (size_t) sw.out_e;
                        uint8_t* dst = lk.ps_mem + (size_t) q * lk.blob;
                        std::memcpy(dst + lk.tr[0], cx.G(e_out), cx.g_stride);
                        std::memcpy(dst + lk.tr[1], cx.U(e_out), cx.g_stride);
                        std::memcpy(dst + lk.tr[2], cx.D(e_out), cx.d_stride);
                    }
                    touched[(size_t) sw.gpu_rank][(size_t) sw.il] = 1;
                }
                for (int m = 0; m < tp; ++m) {
                    Gpu& gm_gpu = G[(size_t) mem[(size_t) m]];
                    CK(cudaSetDevice(gm_gpu.dev));
                    for (int il = 0; il < g.n_layer; ++il) {
                        if (!touched[(size_t) m][(size_t) il]) continue;
                        Layer& lm = TL[(size_t) m][(size_t) il];
                        CK(cudaMemcpyAsync(lm.slot_d, lm.slot_of.data(), sizeof(int) * g.n_expert,
                                           cudaMemcpyHostToDevice, gm_gpu.s));
                    }
                    CK(cudaStreamSynchronize(gm_gpu.s));
                }
            }
            const double dt = now_s() - t0;
            hot.swaps += (int64_t) tplan.size();
            hot.swap_s += dt;
            ++hot.rounds;
            if (hot.log) {
                uint64_t hp = 1469598103934665603ull, hs = hp;
                for (int m = 0; m < tp; ++m)
                    for (const Layer& l : TL[(size_t) m])
                        for (int v : l.slot_of) hp = (hp ^ (uint32_t) v) * 1099511628211ull;
                for (float f : hot.score) {
                    uint32_t u;
                    std::memcpy(&u, &f, 4);
                    hs = (hs ^ u) * 1099511628211ull;
                }
                std::fprintf(stderr, "maya-hy4: HY4_TP_HOT: kept tokens %lld, picks %lld, %.1f%% in VRAM; %zu swaps of %zu "
                             "wanted, %.1f ms; placement %016llx scores %016llx\n", (long long) kt, (long long) wp,
                             wp ? 100.0 * (double) wh / (double) wp : 0.0, tplan.size(), wanted, dt * 1e3,
                             (unsigned long long) hp, (unsigned long long) hs);
            }
            return true;
        }
        if (ps.on && ps.st && !plan.empty()) CK(cudaStreamSynchronize(ps.st));   // (HY4_PSTREAM: no copy under way)
        wanted = plan.size();
        std::stable_sort(plan.begin(), plan.end(), [](const Sw& a, const Sw& b) { return a.gain > b.gain; });
        if ((int) plan.size() > max_swaps) plan.resize((size_t) std::max(0, max_swaps));
        if (!plan.empty()) {
            mtp_settle();
            if (hs_on) {
                CK(cudaSetDevice(G[(size_t) hs_peer].dev));
                CK(cudaStreamSynchronize(G[(size_t) hs_peer].s));
            }
            for (size_t gi = 0; gi < G.size(); ++gi) {
                Gpu& gp = G[gi];
                std::vector<const Sw*> mine;
                for (const Sw& s : plan)
                    if (L[(size_t) s.il].gpu == (int) gi) mine.push_back(&s);
                if (mine.empty()) continue;
                CK(cudaSetDevice(gp.dev));
                uint8_t* sbuf = hs_on ? hs_swap : sh[0].h_stage;
                const size_t sblob = hs_on ? hs_blob : stage_blob;
                const size_t scap = hs_on ? 32 : kStage;
                for (size_t b0 = 0; b0 < mine.size(); b0 += scap) {
                    const size_t nb = std::min<size_t>(scap, mine.size() - b0);
                    auto gather = [&](int it) {
                        const size_t i = (size_t) (it / 3);
                        const int role = it % 3;
                        const Sw& s = *mine[b0 + i];
                        const Layer& l = L[(size_t) s.il];
                        uint8_t* dst = sbuf + i * sblob + l.tr[role];
                        const size_t e = (size_t) s.in;
                        const uint8_t* src = role == 0 ? l.cex.G(e) : role == 1 ? l.cex.U(e) : l.cex.D(e);
                        std::memcpy(dst, src, role == 2 ? l.cex.d_stride : l.cex.g_stride);
                    };
                    if (lane && nb >= 2) lane->parallel_for((int) (nb * 3), gather);
                    else
                        for (int it = 0; it < (int) (nb * 3); ++it) gather(it);
                    std::vector<int> touched;
                    for (size_t i = 0; i < nb; ++i) {
                        const Sw& s = *mine[b0 + i];
                        Layer& l = L[(size_t) s.il];
                        uint8_t* b = sbuf + i * sblob;
                        const size_t e = (size_t) s.in;
                        const int slot = l.slot_of[(size_t) s.out];
                        l.slot_of[(size_t) s.out] = -1;
                        l.slot_of[e] = slot;
                        if (hs_on && l.hs_peer) {
                            Layer& pl = HSL[(size_t) s.il];
                            if (hs_peer_all) {
                                pl.slot_of[(size_t) s.out] = s.out;
                                pl.slot_of[e] = -1;
                            } else {
                                const int pslot = pl.slot_of[e];
                                if (pslot >= 0) {
                                    pl.slot_of[e] = -1;
                                    pl.slot_of[(size_t) s.out] = pslot;
                                    // Copy evicted expert s.out to peer slot pslot via host
                                    std::vector<uint8_t> tmp(pl.blob);
                                    std::memcpy(tmp.data() + pl.tr[0], l.cex.G((size_t) s.out), l.cex.g_stride);
                                    std::memcpy(tmp.data() + pl.tr[1], l.cex.U((size_t) s.out), l.cex.g_stride);
                                    std::memcpy(tmp.data() + pl.tr[2], l.cex.D((size_t) s.out), l.cex.d_stride);
                                    CK(cudaSetDevice(G[(size_t) hs_peer].dev));
                                    CK(cudaMemcpy(pl.experts + (size_t) pslot * pl.blob, tmp.data(),
                                                  pl.tr[2] + l.cex.d_stride, cudaMemcpyHostToDevice));
                                    CK(cudaSetDevice(gp.dev));
                                }
                            }
                        }
                        if (ps.on && l.ps_np > 0 && l.ps_of[e] >= 0) {   // (HY4_PSTREAM: e's pinned slot takes the one leaving VRAM,
                            //  copied back before the stage's blob goes in)
                            const int q = ps_swap(l.ps_of, l.ps_ex, (int) s.out, (int) e);
                            CK(cudaMemcpyAsync(l.ps_mem + (size_t) q * l.blob, l.experts + (size_t) slot * l.blob, l.blob,
                                               cudaMemcpyDeviceToHost, gp.s));
                            l.ps_ptr[e] = nullptr;
                            l.ps_ptr[(size_t) s.out] = l.ps_mem + (size_t) q * l.blob;
                        }
                        CK(cudaMemcpyAsync(l.experts + (size_t) slot * l.blob, b, l.tr[2] + l.cex.d_stride,
                                           cudaMemcpyHostToDevice, gp.s));
                        if (std::find(touched.begin(), touched.end(), s.il) == touched.end()) touched.push_back(s.il);
                    }
                    for (int il : touched) {
                        Layer& l = L[(size_t) il];
                        if (ps.on && l.ps_np > 0 && !ps_upload(l, gp, err)) return false;
                        CK(cudaMemcpyAsync(l.slot_d, l.slot_of.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice,
                                           gp.s));
                    }
                    CK(cudaStreamSynchronize(gp.s));   // (the staging blobs taken before they are reused)
                    if (hs_on && !touched.empty()) {
                        Gpu& pg = G[(size_t) hs_peer];
                        CK(cudaSetDevice(pg.dev));
                        for (int il : touched) {
                            Layer& pl = HSL[(size_t) il];
                            CK(cudaMemcpyAsync(pl.slot_d, pl.slot_of.data(), sizeof(int) * g.n_expert,
                                               cudaMemcpyHostToDevice, pg.s));
                        }
                        CK(cudaStreamSynchronize(pg.s));
                        CK(cudaSetDevice(gp.dev));
                    }
                }
            }
        }
        const double dt = now_s() - t0;
        hot.swaps += (int64_t) plan.size();
        hot.swap_s += dt;
        ++hot.rounds;
        if (hot.log) {   // (and the placement's and the scores' hashes: what the next answer runs on)
            uint64_t hp = 1469598103934665603ull, hs = hp;
            for (const Layer& l : lane_layers())
                for (int v : l.slot_of) hp = (hp ^ (uint32_t) v) * 1099511628211ull;
            for (float f : hot.score) {
                uint32_t u;
                std::memcpy(&u, &f, 4);
                hs = (hs ^ u) * 1099511628211ull;
            }
            std::fprintf(stderr, "maya-hy4: HY4_HOT: kept tokens %lld, picks %lld, %.1f%% in VRAM; %zu swaps of %zu "
                         "wanted, %.1f ms; placement %016llx scores %016llx\n", (long long) kt, (long long) wp,
                         wp ? 100.0 * (double) wh / (double) wp : 0.0, plan.size(), wanted, dt * 1e3,
                         (unsigned long long) hp, (unsigned long long) hs);
        }
        return true;
    }
    // the scores (the kept picks folded in, unswapped) to hot.file - by a start that learns only (the file frozen
    // otherwise: the next start places as this one did)
    bool hot_save(std::string& err) const {
        if (!hot.on || !hot.learn || hot.file.empty() || hot.score.empty()) return true;
        const float decay = (float) std::exp(-(double) hot.win_tokens / hot.horizon);
        std::vector<float> v(hot.score.size());
        for (size_t i = 0; i < v.size(); ++i) v[i] = hot.score[i] * decay + (float) hot.win[i];
        const std::string tmp = hot.file + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary);
            const int32_t hd[2] = {g.n_layer, g.n_expert};
            if (!f.write("HY4HOT1", 8) || !f.write((const char*) hd, sizeof hd) ||
                !f.write((const char*) v.data(), (std::streamsize) (v.size() * 4))) {
                err = tmp + ": not written";
                return false;
            }
        }
        std::remove(hot.file.c_str());   // (Windows' rename does not replace)
        if (std::rename(tmp.c_str(), hot.file.c_str()) != 0) {
            err = hot.file + ": not replaced";
            return false;
        }
        return true;
    }
    // ------------------------------------------------------------ HY4_LEND: the idle prompt arena lent to experts
    // Between prompts a GPU's prompt arena (scratch()'s one allocation) is idle but for the token window's few buffers.
    // With HY4_LEND=1 those are carved packed at the arena's start (the decode carve, D_W bytes: carve() for W rows,
    // no staging slots) and the rest holds more of the GPU's layers' routed experts, a blob a record - record r at
    // top - (r + 1) rec_b (hy4_lend.hpp), the hottest at the highest addresses.  A lent expert takes slot n_res + k of
    // its layer (k: its entry in the layer's lend table), so the token path's kernels (group_experts / plan_experts,
    // through the table), the CPU lane and HY4_HOT see it as one in VRAM.  A forward of more than W tokens
    // (lend_enter) first takes EVERY lent expert out of the slot maps - no slot >= n_res may reach moe_sort
    // (experts_sets checks) - frees the records below the prompt carve's end (a short prompt: the coldest few), zeroes
    // that room and carves the prompt's buffers there; a prompt of up to HY4_LEND_NOSTAGE rows (512) is carved without
    // the staging slots - its experts not in VRAM on the CPU lane - unless HY4_PSTREAM streams it (lend_carve_stage).
    // After it (lend_leave): the decode carve again, the kept records back in the maps, the free ones planned for the
    // refill - the hottest experts not in VRAM (HY4_HOT's scores, else the profile's counts) - copied from the model's
    // file through pinned blobs (shares of h_stage, idle between prompts) on a copy stream of lending's own:
    // HY4_LEND_ASYNC=0 in line, before the forward returns; else HY4_LEND_THREADS copiers a GPU (2) beside the
    // decode.  Their records join the maps between requests only (lend_idle, from Model::idle - where HY4_HOT moves
    // its experts, just before it, the copiers held while it does): the rest of the refill finished in line there and
    // every record published - the device's lend table, then its slot map - so an answer runs on one placement and
    // the same requests give the same tokens.  Unset or 0: nothing made (no thread, stream, event or line).
    struct LendItem {
        int r = -1, il = -1, e = -1;   // (record r: layer il's expert e)
    };
    struct LendGpu {
        std::atomic<bool> susp{false};            // (the lent experts out of the maps: a prompt's, or a picture's)
        size_t rec_b = 0, top = 0;                // (a record's bytes; the lent room's end, an offset in the arena)
        int n_rec = 0;
        std::vector<int> rec_il, rec_k, rec_st;   // (record r's layer and table entry; 0 free, 1 filling, 2 lent)
        std::vector<int> lay;                     // (the GPU's lending layers)
        // the refill's items (each its own record), the hottest first; item i's state ist[i]: 0 queued, 1 taken by a
        // copier, 2 copied, 3 published or dropped.  q and qn changed only while the copiers are held (lend_pause)
        std::vector<LendItem> q;
        std::unique_ptr<std::atomic<uint8_t>[]> ist;
        std::atomic<size_t> grab{0}, qn{0};       // (the next item a copier takes; the items queued)
        size_t pub_lo = 0;                        // (the items below it all published or dropped)
        uint8_t* ring = nullptr;                  // (pinned: R blobs of h_stage - the in-line fill's two halves, or two
        int R = 0;                                //  a copier)
        cudaEvent_t ev[2] = {nullptr, nullptr};   // (the in-line fill's halves)
        std::vector<cudaEvent_t> tev;             // (copier t's two blobs' events: 2 t, 2 t + 1)
        std::vector<std::thread> th;
        cudaStream_t cs = nullptr;                // (the refill's copies)
        double t0 = 0;
        bool reported = true;
        size_t off(int r) const { return lend_rec_off(top, rec_b, r); }
    };
    std::vector<std::unique_ptr<LendGpu>> LG;   // (a GPU's: null where it lends nothing)
    bool lend_on = false, lend_async = true, lend_log = false;
    int lend_threads = 2, lend_nostage = 512;
    std::vector<uint8_t> lend_busy;             // [n_layer][n_expert]: on its way into a record
    std::mutex lend_mu;
    std::condition_variable lend_cv;
    bool lend_quit = false;
    int lend_active = 0;                        // (copiers at work: lend_pause waits for none)
    std::atomic<bool> lend_hold{false}, lend_fail{false};
    bool lend_threads_on = false;
    int lend_fail_rounds = 0;                   // (requests in a row whose copiers had a copy fail)
    std::string lend_bad;                       // (a refill that cannot go on: lend_off_if_bad at the caller's end)
    bool lend_live = false;                     // (the load's first fill done)
    // MAYA_HY4_LEND_FAULT=once|always (tests): the first refill copy a copier issues fails, once a process (the item
    // goes back to the queue, Model::idle copies it in line), or every refill copy after the load's first fill fails
    // (lending turns itself off).  Unset: one test of a constant
    bool lend_fault(bool copier) const {
        static const int mode = [] {
            const char* v = std::getenv("MAYA_HY4_LEND_FAULT");
            return v == nullptr ? 0 : std::strcmp(v, "once") == 0 ? 1 : std::strcmp(v, "always") == 0 ? 2 : 0;
        }();
        if (mode == 0) return false;
        if (mode == 2) return lend_live;
        static std::atomic<bool> fired{false};
        return copier && !fired.exchange(true);
    }
    bool lend_gpu(int gi) const { return lend_on && gi >= 0 && (size_t) gi < LG.size() && LG[(size_t) gi] != nullptr; }
    bool lend_busy_e(int il, int e) const {
        return !lend_busy.empty() && lend_busy[(size_t) il * (size_t) g.n_expert + (size_t) e] != 0;
    }
    // a layer that may lend: a trunk MoE layer of the layer split whose GPU holds some of its routed experts
    bool lend_layer(const Layer& l) const {
        return !l.dense && !l.mtp && !l.ext && l.tpm < 0 && l.il >= 0 && l.il < g.n_layer && l.partial() &&
               l.experts != nullptr && l.slot_d != nullptr;
    }
    // the carve a lending GPU's buffers take: T rows, with the staging slots or without (null where scratch() carved
    // them - the decode carve, and a short prompt's: ffn_core streams nothing then).  HY4_PSTREAM's buffers are
    // the staging slots: where this carve put them (null without them - lend_carve_stage keeps them for its chunks)
    void lend_carve(Gpu& gp, size_t T, bool stage) {
        carve(gp, T, stage ? gp.stage_b : 0, true);
        if (!stage && gp.stage_b) gp.stage = nullptr;
        if (ps.on && gp.stage_b && &gp == &G[0]) {
            const int ps_cap = ps.nb == 2 ? kPs : (kStage + kPs) / ps.nb;
            for (int b = 0; b < ps.nb; ++b)
                ps.buf[b] = gp.stage ? gp.stage + (size_t) (ps.nb == 2 ? b * kStage : b * ps_cap) * stage_blob : nullptr;
        }
    }
    // expert q's role (0 gate, 1 up, 2 down) from the model's file (or HY4_PSTREAM's pinned copy) into its blob b, the
    // gap after it zeroed
    void lend_role(const LendItem& q, uint8_t* b, int role) const {
        const Layer& l = L[(size_t) q.il];
        const CpuExperts& cx = l.cex;
        const size_t len = role == 2 ? cx.d_stride : cx.g_stride;
        const uint8_t* src = role == 0 ? cx.G((size_t) q.e) : role == 1 ? cx.U((size_t) q.e) : cx.D((size_t) q.e);
        std::memcpy(b + l.tr[role], src, len);
        const size_t end = l.tr[role] + len, lim = role == 2 ? l.blob : l.tr[role + 1];
        if (end < lim) std::memset(b + end, 0, lim - end);
    }
    // after the load's warm-up: whether this start lends (the INFO line's reason where not), the lending GPUs, their
    // tables, copy streams and blobs, the first fill (in line) - then the copiers
    bool lend_init(std::string& err) {
        auto env_i = [](const char* n, int d) {
            const char* v = std::getenv(n);
            return v && *v ? std::atoi(v) : d;
        };
        LendGate gt;
#if defined(MAYA_USE_SYCL)
        gt.asked = env_i("HY4_LEND", 1) != 0;
#else
        gt.asked = env_i("HY4_LEND", 0) != 0;
#endif
        if (!gt.asked) return true;   // (unset or 0: nothing made, no line)
        gt.mtp = M.mtp;
        gt.lend_mtp = env_i("HY4_LEND_MTP", 0) != 0;
        gt.dfly = df.on;
        gt.tp = tp;
        gt.helper_split = hs_on;
        gt.parallel = n_seq_;
        gt.gpu_fetch = fx.mode != 0 || fetch_pending();
        gt.kv_grow = grow_wanted() || grow_any();
        gt.chunk = Tc;
        gt.window = W;
        bool outside = false;
        for (const Layer& l : L) outside = outside || lend_layer(l);
        gt.experts_outside = outside && lane != nullptr && sh[0].h_stage != nullptr && stage_blob > 0;
        if (const char* why = lend_off_reason(gt)) {
            info.push_back(std::string("INFO lend: off (") + why + ")");
            return true;
        }
        lend_log = env_i("HY4_LEND_LOG", 0) != 0;
        lend_async = env_i("HY4_LEND_ASYNC", 1) != 0;
        lend_threads = std::max(1, env_i("HY4_LEND_THREADS", 2));
#if defined(MAYA_USE_SYCL)
        lend_nostage = std::max(0, env_i("HY4_LEND_NOSTAGE", 128));
#else
        lend_nostage = std::max(0, env_i("HY4_LEND_NOSTAGE", 512));
#endif
        const size_t NE = (size_t) g.n_expert;
        LG.clear();
        LG.resize(G.size());
        std::vector<int> gis;
        for (size_t gi = 0; gi < G.size(); ++gi) {
            Gpu& gp = G[gi];
            if (!gp.arena || gp.full_b == 0 || gp.cT != (size_t) Tc) continue;
            auto lg = std::make_unique<LendGpu>();
            size_t blob = 0;
            for (const Layer& l : L)
                if (l.gpu == (int) gi && lend_layer(l)) {
                    lg->lay.push_back(l.il);
                    blob = std::max(blob, l.blob);
                }
            if (lg->lay.empty() || blob == 0 || blob > stage_blob) continue;
            gp.D_W = carve(gp, (size_t) W, 0, false);
            lg->rec_b = (blob + 255) & ~(size_t) 255;
            lg->top = gp.arena_b & ~(size_t) 255;
            lg->n_rec = lend_n_records(gp.D_W, lg->top, lg->rec_b);
            if (lg->n_rec <= 0) continue;
            lg->rec_il.assign((size_t) lg->n_rec, -1);
            lg->rec_k.assign((size_t) lg->n_rec, -1);
            lg->rec_st.assign((size_t) lg->n_rec, 0);
            lg->ist.reset(new std::atomic<uint8_t>[(size_t) lg->n_rec]);
            for (int i = 0; i < lg->n_rec; ++i) lg->ist[(size_t) i].store(3);
            LG[gi] = std::move(lg);
            gis.push_back((int) gi);
        }
        if (gis.empty() || gis.size() > (size_t) (kStage / 2)) {
            LG.clear();
            info.push_back("INFO lend: off (no GPU with CPU-lane layers has room past its decode carve)");
            return true;
        }
        lend_busy.assign((size_t) g.n_layer * NE, 0);
        // (the pinned blobs: h_stage's shared out, an even number a GPU, 64 at most - no pinned memory of their own;
        //  h_stage is a prompt's bounce, and HY4_HOT's at Model::idle - the copiers are held for both)
        const int per = std::max(2, std::min(64, kStage / (int) gis.size()) & ~1);
        lend_threads = std::min(lend_threads, per / 2);
        for (size_t j = 0; j < gis.size(); ++j) {
            const int gi = gis[j];
            Gpu& gp = G[(size_t) gi];
            LendGpu& lg = *LG[(size_t) gi];
            CK(cudaSetDevice(gp.dev));
            lg.ring = sh[0].h_stage + j * (size_t) per * stage_blob;
            lg.R = per;
            for (int h = 0; h < 2; ++h)
                CK(cudaEventCreateWithFlags(&lg.ev[h], cudaEventDisableTiming | cudaEventBlockingSync));
            if (lend_async) {
                lg.tev.assign((size_t) 2 * lend_threads, nullptr);
                for (cudaEvent_t& e : lg.tev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync));
            }
            CK(cudaStreamCreateWithFlags(&lg.cs, cudaStreamNonBlocking));
            VPart vpart(kVPrompt);
            for (int il : lg.lay) {
                Layer& l = L[(size_t) il];
                const size_t cap = NE - (size_t) l.n_res;
                if (!gp.alloc(l.lend_d, cap, err)) return false;
                l.lend_h.assign(cap, 0ull);
                l.lend_e.assign(cap, -1);
                l.n_lend = 0;
                CK(cudaMemcpy(l.lend_d, l.lend_h.data(), sizeof(unsigned long long) * cap, cudaMemcpyHostToDevice));
            }
        }
        lend_on = true;
        if (M.mtp)
            info.push_back("INFO lend: beside the MTP block (HY4_LEND_MTP=1): its passes in chunks of the head GPU's "
                           "carve (W rows between prompts)");
        // the first fill: each GPU from the load's carve to the decode one (as after a prompt that freed every record)
        for (int gi : gis) {
            const double t0 = now_s();
            LG[(size_t) gi]->susp = true;
            if (!lend_resume(gi, true, err)) return false;
            if (!lend_bad.empty()) {   // (the first fill's copies failed: no lending in this run)
                lend_off_if_bad();
                info.push_back("INFO lend: off (" + lend_bad + ")");
                CK(cudaSetDevice(G[(size_t) head_gpu].dev));
                return true;
            }
            const LendGpu& lg = *LG[(size_t) gi];
            const Gpu& gp = G[(size_t) gi];
            int n = 0;
            for (int s2 : lg.rec_st) n += s2 == 2;
            char buf[300];
            std::snprintf(buf, sizeof buf, "INFO lend: CUDA%d lends %.2f GB (%d experts)", gp.dev,
                          (double) n * (double) lg.rec_b / 1e9, n);
            info.push_back(buf);
            if (lend_log) {
                std::snprintf(buf, sizeof buf, "INFO lend: CUDA%d: decode carve %.0f MB of the %.0f MB arena (prompt "
                              "carve %.0f MB), %d records of %.2f MB, filled in %.2f s; refill %s", gp.dev,
                              (double) gp.D_W / 1048576.0, (double) gp.arena_b / 1048576.0,
                              (double) gp.full_b / 1048576.0, lg.n_rec, (double) lg.rec_b / 1048576.0, now_s() - t0,
                              lend_async ? "by copier threads (HY4_LEND_ASYNC)" : "in line");
                info.push_back(buf);
            }
        }
        if (lend_log) {
            char buf[200];
            std::snprintf(buf, sizeof buf, "INFO lend: %d copier threads a GPU, prompts up to %d rows carved without "
                          "the staging slots", lend_async ? lend_threads : 0, lend_nostage);
            info.push_back(buf);
        }
        CK(cudaSetDevice(G[(size_t) head_gpu].dev));
        lend_live = true;
        if (lend_async) {
            lend_threads_on = true;
            for (int gi : gis)
                for (int t = 0; t < lend_threads; ++t) LG[(size_t) gi]->th.emplace_back([this, gi, t] { lend_worker(gi, t); });
        }
        return true;
    }
    // ... the copiers held (each finishes the item it has, waits for its copies and stops) / let go
    void lend_pause() {
        if (!lend_threads_on) return;
        std::unique_lock<std::mutex> lk(lend_mu);
        lend_hold.store(true);
        lend_cv.notify_all();
        lend_cv.wait(lk, [&] { return lend_active == 0; });
    }
    void lend_unpause() {
        if (!lend_threads_on) return;
        {
            std::lock_guard<std::mutex> lk(lend_mu);
            lend_hold.store(false);
        }
        lend_cv.notify_all();
    }
    struct LendHold {   // (the copiers held for a scope)
        Impl& I;
        explicit LendHold(Impl& i) : I(i) { I.lend_pause(); }
        ~LendHold() { I.lend_unpause(); }
        LendHold(const LendHold&) = delete;
        LendHold& operator=(const LendHold&) = delete;
    };
    // the next queued item of GPU gi's refill for a copier (SIZE_MAX: none)
    static size_t lend_take(LendGpu& lg) {
        size_t i = lg.grab.load();
        do {
            if (i >= lg.qn.load()) return SIZE_MAX;
        } while (!lg.grab.compare_exchange_weak(i, i + 1));
        return i;
    }
    // copier t of GPU gi: takes the next queued item, its blob from the file into one of its two pinned blobs (the
    // other's copy to the GPU in flight meanwhile), its copy to the record on the copy stream; an item counts as copied
    // when its copy's event is passed.  Between items: held (lend_pause) - its copies waited for, then asleep
    void lend_worker(int gi, int t) {
        LendGpu& lg = *LG[(size_t) gi];
        Gpu& gp = G[(size_t) gi];
        (void) cudaSetDevice(gp.dev);
        uint8_t* blob[2] = {lg.ring + (size_t) (2 * t) * stage_blob, lg.ring + (size_t) (2 * t + 1) * stage_blob};
        cudaEvent_t ev[2] = {lg.tev[(size_t) (2 * t)], lg.tev[(size_t) (2 * t + 1)]};
        size_t pend[2] = {SIZE_MAX, SIZE_MAX};
        // (an item whose copy is not known to be done goes back to the queue: lend_inline finishes it)
        auto finish = [&](int s) {
            if (pend[s] == SIZE_MAX) return true;
            const bool ok = cudaEventSynchronize(ev[s]) == cudaSuccess;
            lg.ist[pend[s]].store(ok ? 2 : 0, std::memory_order_release);
            pend[s] = SIZE_MAX;
            return ok;
        };
        std::unique_lock<std::mutex> lk(lend_mu);
        for (;;) {
            lend_cv.wait(lk, [&] {
                return lend_quit || (!lend_hold.load() && !lg.susp.load() && !lend_fail.load() && lg.grab.load() < lg.qn.load());
            });
            if (lend_quit) return;
            ++lend_active;
            lk.unlock();
            int cur = 0;
            bool ok = true;
            while (ok && !lend_hold.load()) {
                const size_t i = lend_take(lg);
                if (i == SIZE_MAX) break;
                lg.ist[i].store(1);
                const LendItem it = lg.q[i];
                if (!(ok = finish(cur))) {
                    lg.ist[i].store(0);
                    break;
                }
                for (int role = 0; role < 3; ++role) lend_role(it, blob[cur], role);
                if (lend_fault(true) ||
                    cudaMemcpyAsync(gp.arena + lg.off(it.r), blob[cur], L[(size_t) it.il].blob, cudaMemcpyHostToDevice,
                                    lg.cs) != cudaSuccess ||
                    cudaEventRecord(ev[cur], lg.cs) != cudaSuccess) {
                    lg.ist[i].store(0);
                    ok = false;
                    break;
                }
                pend[cur] = i;
                cur ^= 1;
            }
            ok = finish(cur) && ok;   // (the older one first)
            ok = finish(cur ^ 1) && ok;
            if (!ok) {   // (the copiers stop for this request; Model::idle copies the rest in line)
                static std::atomic<bool> said{false};
                const cudaError_t ce = cudaGetLastError();
                if (!lend_fail.exchange(true) && !said.exchange(true))
                    std::fprintf(stderr, "maya-hy4: HY4_LEND: CUDA%d: a refill copy failed (%s) - its item copied in "
                                 "line between requests\n", gp.dev, ce != cudaSuccess ? cudaGetErrorString(ce) : "injected");
            }
            lk.lock();
            --lend_active;
            lend_cv.notify_all();
        }
    }
    // GPU gi's items not copied yet in line (the copiers held): every item from pub_lo that is neither copied nor
    // published - a copier's failed one too - half the ring at a time, the blobs from the file on the CPU lane's threads
    // (idle then) while the half before crosses PCIe.  false: a copy failed (its items queued again)
    bool lend_inline(int gi) {
        LendGpu& lg = *LG[(size_t) gi];
        Gpu& gp = G[(size_t) gi];
        if (cudaSetDevice(gp.dev) != cudaSuccess) return false;
        // (a copier's copies that may still be in flight from the ring's blobs: done before the ring is filled again)
        if (cudaStreamSynchronize(lg.cs) != cudaSuccess) return false;
        const size_t hb = (size_t) lg.R / 2, qn = lg.qn.load();
        std::vector<size_t> todo;
        for (size_t i = lg.pub_lo; i < qn; ++i) {
            const int s2 = lg.ist[i].load();
            if (s2 == 0 || s2 == 1) todo.push_back(i);
        }
        std::vector<size_t> part[2];
        auto finish = [&](int h) {
            if (part[h].empty()) return true;
            const bool ok = cudaEventSynchronize(lg.ev[h]) == cudaSuccess;
            for (size_t i : part[h]) lg.ist[i].store(ok ? 2 : 0, std::memory_order_release);
            part[h].clear();
            return ok;
        };
        bool ok = true;
        int h = 0;
        for (size_t a = 0; a < todo.size() && ok; a += hb) {
            const size_t n = std::min(todo.size() - a, hb);
            if (!(ok = finish(h))) break;
            uint8_t* ring = lg.ring + (size_t) h * hb * stage_blob;
            for (size_t i = 0; i < n; ++i) lg.ist[todo[a + i]].store(1);
            auto copy = [&](int it) {
                lend_role(lg.q[todo[a + (size_t) (it / 3)]], ring + (size_t) (it / 3) * stage_blob, it % 3);
            };
            if (lane) lane->parallel_for((int) n * 3, copy);
            else
                for (int it = 0; it < (int) n * 3; ++it) copy(it);
            for (size_t i = 0; i < n && ok; ++i) {
                const LendItem& q = lg.q[todo[a + i]];
                ok = !lend_fault(false) && cudaMemcpyAsync(gp.arena + lg.off(q.r), ring + i * stage_blob,
                                                           L[(size_t) q.il].blob, cudaMemcpyHostToDevice,
                                                           lg.cs) == cudaSuccess;
            }
            ok = ok && cudaEventRecord(lg.ev[h], lg.cs) == cudaSuccess;
            part[h].assign(todo.begin() + (std::ptrdiff_t) a, todo.begin() + (std::ptrdiff_t) (a + n));
            if (!ok) {   // (this half's items queued again, its copies waited for: the ring is free after)
                (void) cudaStreamSynchronize(lg.cs);
                for (size_t i : part[h]) lg.ist[i].store(0);
                part[h].clear();
                break;
            }
            h ^= 1;
        }
        ok = finish(h) && ok;
        ok = finish(h ^ 1) && ok;
        if (ok) lg.grab.store(qn);
        return ok;
    }
    // the refill's new items (after the ones still queued): GPU gi's free records, the highest first, to the hottest
    // experts of its layers not in VRAM nor on their way (a layer's equal scores in turn with the other layers').
    // Heat: HY4_HOT's scores, else the profile's counts (a layer's mean 1), else none.  The copiers held
    void lend_plan(int gi) {
        LendGpu& lg = *LG[(size_t) gi];
        const size_t NE = (size_t) g.n_expert;
        std::vector<int> fr;
        for (int r = 0; r < lg.n_rec; ++r)
            if (lg.rec_st[(size_t) r] == 0) fr.push_back(r);
        if (fr.empty()) return;
        struct Cand {
            float key;
            int rank, il, e;
        };
        std::vector<Cand> c;
        for (int il : lg.lay) {
            const Layer& l = L[(size_t) il];
            const float* sc = hot.on && hot.score.size() >= (size_t) (il + 1) * NE ? hot.score.data() + (size_t) il * NE
                                                                                   : nullptr;
            double psum = 0;
            if (!sc && (size_t) (il + 1) * NE <= prof_in.size())
                for (size_t e = 0; e < NE; ++e) psum += prof_in[(size_t) il * NE + e];
            std::vector<Cand> mine;
            for (size_t e = 0; e < NE; ++e) {
                const size_t i = (size_t) il * NE + e;
                if (l.slot_of[e] >= 0 || lend_busy[i]) continue;
                const float key = sc ? sc[e] : psum > 0 ? (float) (prof_in[i] * (double) NE / psum) : 0.0f;
                mine.push_back({key, 0, il, (int) e});
            }
            std::stable_sort(mine.begin(), mine.end(), [](const Cand& x, const Cand& y) { return x.key > y.key; });
            for (size_t i = 0; i < mine.size(); ++i) mine[i].rank = (int) i;
            c.insert(c.end(), mine.begin(), mine.end());
        }
        std::stable_sort(c.begin(), c.end(), [](const Cand& x, const Cand& y) {
            if (x.key != y.key) return x.key > y.key;
            return x.rank < y.rank;
        });
        const size_t n = std::min({fr.size(), c.size(), (size_t) lg.n_rec - lg.q.size()});
        for (size_t i = 0; i < n; ++i) {
            const int r = fr[i];
            lg.ist[lg.q.size()].store(0);
            lg.q.push_back({r, c[i].il, c[i].e});
            lg.rec_st[(size_t) r] = 1;
            lg.rec_il[(size_t) r] = c[i].il;
            lg.rec_k[(size_t) r] = -1;
            lend_busy[(size_t) c[i].il * NE + (size_t) c[i].e] = 1;
        }
        lg.qn.store(lg.q.size());
    }
    // layer l's lend table, then its slot map, to the device on its GPU's stream (idle: between requests, or
    // synchronized by the caller)
    bool lend_upload(Layer& l, Gpu& gp, std::string& err) {
        CK(cudaMemcpyAsync(l.lend_d, l.lend_h.data(), sizeof(unsigned long long) * l.lend_h.size(), cudaMemcpyHostToDevice,
                           gp.s));
        CK(cudaMemcpyAsync(l.slot_d, l.slot_of.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice, gp.s));
        return true;
    }
    // every copy done since the last call: its record lent - a free table entry, the host's map (not while suspended:
    // the entry alone, back in the maps at the resume); upload: the device's tables then the slot maps of the layers
    // touched.  The copiers held
    bool lend_publish(int gi, bool upload, std::string& err) {
        LendGpu& lg = *LG[(size_t) gi];
        Gpu& gp = G[(size_t) gi];
        const size_t NE = (size_t) g.n_expert, qn = lg.qn.load();
        std::vector<int> touched;
        for (size_t qi = lg.pub_lo; qi < qn; ++qi) {
            if (lg.ist[qi].load(std::memory_order_acquire) != 2) continue;
            lg.ist[qi].store(3);
            const LendItem& it = lg.q[qi];
            Layer& l = L[(size_t) it.il];
            lend_busy[(size_t) it.il * NE + (size_t) it.e] = 0;
            if (lg.rec_st[(size_t) it.r] != 1) continue;
            lg.rec_st[(size_t) it.r] = 0;
            lg.rec_il[(size_t) it.r] = -1;
            if (l.slot_of[(size_t) it.e] >= 0) continue;   // (in VRAM by now: not twice)
            int k = -1;
            for (size_t k2 = 0; k2 < l.lend_e.size() && k < 0; ++k2)
                if (l.lend_e[k2] < 0) k = (int) k2;
            if (k < 0) continue;
            l.lend_e[(size_t) k] = it.e;
            l.lend_h[(size_t) k] = (unsigned long long) (uintptr_t) (gp.arena + lg.off(it.r));
            ++l.n_lend;
            lg.rec_il[(size_t) it.r] = it.il;
            lg.rec_k[(size_t) it.r] = k;
            lg.rec_st[(size_t) it.r] = 2;
            if (!lg.susp.load()) {
                l.slot_of[(size_t) it.e] = l.n_res + k;
                if (std::find(touched.begin(), touched.end(), it.il) == touched.end()) touched.push_back(it.il);
            }
        }
        while (lg.pub_lo < qn && lg.ist[lg.pub_lo].load() == 3) ++lg.pub_lo;
        if (upload && !touched.empty()) {
            CK(cudaSetDevice(gp.dev));
            for (int il : touched)
                if (!lend_upload(L[(size_t) il], gp, err)) return false;
            CK(cudaStreamSynchronize(gp.s));
        }
        if (lend_log && !lg.reported && qn > 0 && lg.pub_lo == qn) {
            lg.reported = true;
            const double s = now_s() - lg.t0;
            std::fprintf(stderr, "maya-hy4: HY4_LEND: CUDA%d refill published: %zu experts, %.2f s after it was planned "
                         "(%.2f GB/s)\n", gp.dev, qn, s, (double) qn * (double) lg.rec_b / 1e9 / std::max(1e-6, s));
        }
        return true;
    }
    // GPU gi's lent experts out of the slot maps (all of them: none may reach the prompt path), its records below
    // `need` freed - the refill's items there dropped, the others wait (the copied ones for their publication) -
    // [0, need) zeroed, then (T > 0) the prompt carve of T rows (stage: with the staging slots).  The copiers held; the
    // GPU synchronized first - every stream, the copy stream and HY4_PSTREAM's among them
    bool lend_suspend(int gi, size_t need, size_t T, bool stage, std::string& err) {
        LendGpu& lg = *LG[(size_t) gi];
        Gpu& gp = G[(size_t) gi];
        const size_t NE = (size_t) g.n_expert;
        const double t0 = now_s();
        CK(cudaSetDevice(gp.dev));
        CK(cudaDeviceSynchronize());
        need = std::min(need, gp.arena_b);
        int dropped = 0, evicted = 0, kept = 0;
        if (!lg.susp.load()) {
            for (int il : lg.lay) {
                Layer& l = L[(size_t) il];
                for (int e : l.lend_e)
                    if (e >= 0) l.slot_of[(size_t) e] = -1;
                CK(cudaMemcpyAsync(l.slot_d, l.slot_of.data(), sizeof(int) * NE, cudaMemcpyHostToDevice, gp.s));
            }
            lg.susp = true;
        }
        std::vector<LendItem> done, todo;
        for (size_t qi = 0, qn = lg.qn.load(); qi < qn; ++qi) {
            const int s2 = lg.ist[qi].load();
            if (s2 == 3) continue;
            const LendItem& it = lg.q[qi];
            if (lg.off(it.r) >= need && lg.rec_st[(size_t) it.r] == 1) {   // (0 or 1 - a failed copy's: queued again)
                (s2 == 2 ? done : todo).push_back(it);
                continue;
            }
            lend_busy[(size_t) it.il * NE + (size_t) it.e] = 0;
            if (lg.rec_st[(size_t) it.r] == 1) {
                lg.rec_st[(size_t) it.r] = 0;
                lg.rec_il[(size_t) it.r] = -1;
            }
            ++dropped;
        }
        const size_t n_done = done.size(), waiting = todo.size();
        lg.q = std::move(done);
        lg.q.insert(lg.q.end(), todo.begin(), todo.end());
        for (size_t qi = 0; qi < lg.q.size(); ++qi) lg.ist[qi].store(qi < n_done ? 2 : 0);
        lg.qn.store(lg.q.size());
        lg.grab.store(n_done);
        lg.pub_lo = 0;
        for (int r = 0; r < lg.n_rec; ++r) {
            if (lg.off(r) >= need) {
                kept += lg.rec_st[(size_t) r] == 2;
                continue;
            }
            if (lg.rec_st[(size_t) r] == 2) {
                Layer& l = L[(size_t) lg.rec_il[(size_t) r]];
                const int k = lg.rec_k[(size_t) r];
                l.lend_e[(size_t) k] = -1;
                l.lend_h[(size_t) k] = 0;
                --l.n_lend;
                ++evicted;
            }
            lg.rec_st[(size_t) r] = 0;
            lg.rec_il[(size_t) r] = lg.rec_k[(size_t) r] = -1;
        }
        CK(cudaMemsetAsync(gp.arena, 0, need, gp.s));   // (no stale bytes in the prompt's buffers: as vis_encode)
        if (T > 0) lend_carve(gp, T, stage);
        CK(cudaStreamSynchronize(gp.s));
        if (lend_log) {
            const std::string what = T == 0 ? std::string("a picture")
                                            : "a prompt of " + std::to_string(T) + " rows" +
                                                  (stage ? " with the staging slots" : "");
            std::fprintf(stderr, "maya-hy4: HY4_LEND: CUDA%d suspended for %s: %.0f MB of the arena (decode carve %.0f "
                         "MB); %d lent experts kept, %d evicted, %zu refills waiting (%zu copied), %d dropped, %.1f ms\n",
                         gp.dev, what.c_str(), (double) need / 1048576.0, (double) gp.D_W / 1048576.0, kept, evicted,
                         waiting + n_done, n_done, dropped, (now_s() - t0) * 1e3);
        }
        return true;
    }
    // GPU gi back to the decode carve (D_W zeroed), its kept records back in the maps (the device's tables, then the
    // slot maps), its free ones planned for the refill after the items still waiting - copied and published here
    // (fill: the load's first, or HY4_LEND_ASYNC=0) or by the copiers, published by lend_idle.  The copiers held
    bool lend_resume(int gi, bool fill, std::string& err) {
        LendGpu& lg = *LG[(size_t) gi];
        if (!lg.susp.load()) return true;
        Gpu& gp = G[(size_t) gi];
        const double t0 = now_s();
        CK(cudaSetDevice(gp.dev));
        CK(cudaDeviceSynchronize());
        CK(cudaMemsetAsync(gp.arena, 0, gp.D_W, gp.s));
        lend_carve(gp, (size_t) W, false);
        int kept = 0;
        for (int r = 0; r < lg.n_rec; ++r) {
            if (lg.rec_st[(size_t) r] != 2) continue;
            Layer& l = L[(size_t) lg.rec_il[(size_t) r]];
            const int k = lg.rec_k[(size_t) r], e = l.lend_e[(size_t) k];
            // (in VRAM another way meanwhile - HY4_HOT moved it in while the GPU was suspended: the record freed, not
            //  the expert twice)
            if (e < 0 || l.slot_of[(size_t) e] >= 0) {
                if (e >= 0) --l.n_lend;
                l.lend_e[(size_t) k] = -1;
                l.lend_h[(size_t) k] = 0;
                lg.rec_st[(size_t) r] = 0;
                lg.rec_il[(size_t) r] = lg.rec_k[(size_t) r] = -1;
                continue;
            }
            l.slot_of[(size_t) e] = l.n_res + k;
            ++kept;
        }
        lg.susp = false;
        lend_fail.store(false);
        for (int il : lg.lay)
            if (!lend_upload(L[(size_t) il], gp, err)) return false;
        CK(cudaStreamSynchronize(gp.s));
        const size_t waiting = lg.q.size() - lg.pub_lo;
        lend_plan(gi);
        const size_t n = lg.q.size() - lg.pub_lo;
        if (n > 0 && lg.reported) {
            lg.t0 = now_s();
            lg.reported = false;
        }
        if (fill || !lend_async) {
            if (!lend_inline(gi)) {
                lend_failed("a refill copy failed in line");
                return true;
            }
            if (!lend_publish(gi, true, err)) return false;
        }
        if (lend_log)
            std::fprintf(stderr, "maya-hy4: HY4_LEND: CUDA%d resumed: %d lent experts kept, %zu to refill (%zu of them "
                         "waiting since the prompt; %s), %.1f ms\n", gp.dev, kept, n, waiting,
                         fill || !lend_async ? "copied in line" : "by the copiers, published between requests",
                         (now_s() - t0) * 1e3);
        return true;
    }
    // Model::forward's start: a forward of more than W tokens - every lending GPU suspended for its prompt carve
    // (min(n, Tc) rows, the staging slots by lend_carve_stage: its bytes are the records it frees); a token's while a
    // GPU is still suspended (a picture's, a failed prompt's) - resumed first
    bool lend_enter(int n, std::string& err) {
        if (!lend_on) return true;
        bool any = false;
        for (const auto& p : LG) any = any || (p && (n > W || p->susp.load()));
        if (!any) return true;
        mtp_settle();
        LendHold hold(*this);
        bool ok = true;
        for (size_t gi = 0; gi < LG.size() && ok; ++gi) {
            if (!LG[gi]) continue;
            if (n > W) {
                Gpu& gp = G[gi];
                const size_t T = (size_t) std::min(n, Tc);
                const bool stage = lend_carve_stage((long long) T, Tc, lend_nostage, ps.on && gi == 0, ps.min_T);
                ok = lend_suspend((int) gi, carve(gp, T, stage ? gp.stage_b : 0, false), T, stage, err);
            } else {
                ok = lend_resume((int) gi, false, err);
            }
        }
        lend_off_if_bad();
        CK(cudaSetDevice(G[(size_t) head_gpu].dev));
        return ok;
    }
    // ... and its end, after a forward of more than W tokens
    bool lend_leave(std::string& err) {
        if (!lend_on) return true;
        mtp_settle();
        LendHold hold(*this);
        bool ok = true;
        for (size_t gi = 0; gi < LG.size() && ok; ++gi)
            if (LG[gi]) ok = lend_resume((int) gi, false, err);
        lend_off_if_bad();
        CK(cudaSetDevice(G[(size_t) head_gpu].dev));
        return ok;
    }
    // vis_encode: the head GPU's lent experts out of the maps and its records below the picture's room freed
    bool lend_picture(size_t room, std::string& err) {
        mtp_settle();
        LendHold hold(*this);
        return lend_suspend(head_gpu, room, 0, false, err);
    }
    // Model::idle, between requests: every lending GPU's refill finished (the copiers' remaining items in line) and
    // published - the device's tables, then the slot maps - before HY4_HOT moves its experts; the copiers stay held
    // until lend_unpause, after HY4_HOT's moves (its copies go through h_stage too)
    // (the copiers' failed items are copied here too; a copy that fails in line, or copiers that failed three requests
    //  in a row, turn lending off - lend_off_if_bad)
    bool lend_idle(std::string& err) {
        if (!lend_on) return true;
        mtp_settle();
        lend_pause();
        lend_fail_rounds = lend_fail.exchange(false) ? lend_fail_rounds + 1 : 0;   // (their items: in line below)
        if (lend_fail_rounds >= 3) lend_failed("the copiers' refill copies failed three requests in a row");
        for (size_t gi = 0; gi < LG.size() && lend_bad.empty(); ++gi) {
            if (!LG[gi] || LG[gi]->susp.load()) continue;   // (a picture's, a failed prompt's: the next forward's)
            if (!lend_inline((int) gi)) {
                lend_failed("a refill copy failed in line");
                break;
            }
            if (!lend_publish((int) gi, true, err)) return false;
        }
        lend_off_if_bad();
        CK(cudaSetDevice(G[(size_t) head_gpu].dev));
        return true;
    }
    void lend_failed(const char* why) {
        if (!lend_bad.empty()) return;
        const cudaError_t ce = cudaGetLastError();
        lend_bad = why;
        if (ce != cudaSuccess) lend_bad += std::string(": ") + cudaGetErrorString(ce);
        else if (std::getenv("MAYA_HY4_LEND_FAULT")) lend_bad += " (MAYA_HY4_LEND_FAULT)";
    }
    // a refill that cannot go on: lending off for the rest of the run, once - the copiers stopped, every lent expert
    // out of the slot maps (the device's too), the records and the refill's items freed, each lending GPU back on the
    // load's carve (Tc rows with the staging slots: its prompts as without HY4_LEND); one stderr line
    void lend_off_if_bad() {
        if (lend_bad.empty() || !lend_on) return;
        mtp_settle();
        if (lend_threads_on) {
            {
                std::lock_guard<std::mutex> lk(lend_mu);
                lend_quit = true;
                lend_hold.store(true);
            }
            lend_cv.notify_all();
            for (auto& p : LG)
                if (p)
                    for (std::thread& t : p->th)
                        if (t.joinable()) t.join();
            lend_threads_on = false;
        }
        const size_t NE = (size_t) g.n_expert;
        for (size_t gi = 0; gi < LG.size(); ++gi) {
            if (!LG[gi]) continue;
            LendGpu& lg = *LG[gi];
            Gpu& gp = G[gi];
            (void) cudaSetDevice(gp.dev);
            (void) cudaDeviceSynchronize();
            for (int il : lg.lay) {
                Layer& l = L[(size_t) il];
                for (size_t e = 0; e < NE; ++e)
                    if (l.slot_of[e] >= l.n_res) l.slot_of[e] = -1;
                std::fill(l.lend_e.begin(), l.lend_e.end(), -1);
                std::fill(l.lend_h.begin(), l.lend_h.end(), 0ull);
                l.n_lend = 0;
                (void) cudaMemcpyAsync(l.slot_d, l.slot_of.data(), sizeof(int) * NE, cudaMemcpyHostToDevice, gp.s);
                (void) cudaMemcpyAsync(l.lend_d, l.lend_h.data(), sizeof(unsigned long long) * l.lend_h.size(),
                                       cudaMemcpyHostToDevice, gp.s);
            }
            std::fill(lg.rec_st.begin(), lg.rec_st.end(), 0);
            std::fill(lg.rec_il.begin(), lg.rec_il.end(), -1);
            std::fill(lg.rec_k.begin(), lg.rec_k.end(), -1);
            lg.q.clear();
            lg.qn.store(0);
            lg.grab.store(0);
            lg.pub_lo = 0;
            lg.susp = false;
            lend_carve(gp, (size_t) Tc, true);
            (void) cudaMemsetAsync(gp.arena, 0, gp.full_b, gp.s);   // (no record's bytes left in the prompt's buffers)
            (void) cudaStreamSynchronize(gp.s);   // (the maps and the zeroes before the GPU's next kernels, as vis_encode)
        }
        std::fill(lend_busy.begin(), lend_busy.end(), 0);
        lend_on = false;
        (void) cudaGetLastError();
        (void) cudaSetDevice(G[(size_t) head_gpu].dev);
        std::fprintf(stderr, "maya-hy4: HY4_LEND: off for the rest of the run - %s; the lent experts are back on the "
                     "CPU lane\n", lend_bad.c_str());
    }
    // the copiers stopped (the engine's end: before the streams, h_stage and HY4_PSTREAM's copies go), the streams
    // and events given back
    void lend_stop() {
        if (lend_threads_on) {
            {
                std::lock_guard<std::mutex> lk(lend_mu);
                lend_quit = true;
                lend_hold.store(true);
            }
            lend_cv.notify_all();
            for (auto& p : LG)
                if (p)
                    for (std::thread& t : p->th)
                        if (t.joinable()) t.join();
            lend_threads_on = false;
        }
        for (size_t gi = 0; gi < LG.size(); ++gi) {
            if (!LG[gi]) continue;
            cudaSetDevice(G[gi].dev);
            if (LG[gi]->cs) {
                cudaStreamSynchronize(LG[gi]->cs);
                cudaStreamDestroy(LG[gi]->cs);
            }
            for (cudaEvent_t e : LG[gi]->ev)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : LG[gi]->tev)
                if (e) cudaEventDestroy(e);
        }
        LG.clear();
        lend_on = false;
    }
    bool experts_sets(Layer& l, Gpu& gp, int T, std::string& err, const int* slot, const uint8_t* wbase = nullptr,
                      int n_slots = -1, bool accumulate = false, const int* host_bounds = nullptr) {
        const int lat = g.n_lat, nu = g.n_used, ne = slot ? (n_slots >= 0 ? n_slots : l.n_res) : g.n_expert;
        cudaStream_t s = gp.s;
        // (HY4_LEND: a lent slot (n_res + k) in the layer's own map would overrun moe_sort's counts - lend_suspend takes
        //  every one out before a prompt; the host's map is the device's, uploaded at the same points)
        if (l.n_lend > 0 && slot == l.slot_d)
            for (int e = 0; e < g.n_expert; ++e)
                if (l.slot_of[(size_t) e] >= l.n_res) {
                    err = "layer " + std::to_string(l.il) + ": lent slot " + std::to_string(l.slot_of[(size_t) e]) +
                          " of expert " + std::to_string(e) + " on the prompt path (HY4_LEND: not suspended)";
                    return false;
                }
        part0(gp);
        k::moe_sort(gp.ids, T, nu, g.n_expert, gp.bounds, gp.stok, gp.srow, s, slot, nullptr, ne);
        if (ne == 0) {   // (no expert of the set here: the zeros, or nothing to add)
            if (!accumulate) k::moe_combine(gp.sy, gp.srow, gp.rw, T, nu, lat, gp.latout, s);
            return true;
        }
        std::vector<int> b((size_t) ne + 1);
        if (host_bounds != nullptr) {
            std::memcpy(b.data(), host_bounds, sizeof(int) * ((size_t) ne + 1));
        } else {
            CK(cudaMemcpyAsync(b.data(), gp.bounds, sizeof(int) * (ne + 1), cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
        }
        int max_rows = 0;
        for (int e = 0; e < ne; ++e) max_rows = std::max(max_rows, b[(size_t) e + 1] - b[(size_t) e]);
        part(gp, "experts: sort", T);
        iq::SetArgs a;
        a.wbase = wbase ? wbase : l.experts;
        a.stride = l.blob;
        a.tr[0] = l.tr[0];
        a.tr[1] = l.tr[1];
        a.tr[2] = l.tr[2];
        a.bounds = gp.bounds;
        a.row0 = 0;
        a.max_rows = max_rows;
        a.n_exp = ne;
        a.n_embd = lat;
        a.n_ff = l.ffe;
        a.limit = g.limit[(size_t) l.il];
        a.xf = gp.lat;
        a.xh = gp.lat16_cur;   // (HY4_LAT16: the same rows in F16 for the tensor-core tiles; the other kernels read xf)
        a.idx = gp.stok;
        a.ldx = lat;
        a.h = gp.sh16;
        a.ldo = l.ffe;
        a.tg = l.tg;
        a.td = l.td;
        a.act = iq::kActSwiglu;
#if defined(MAYA_HY4_RDNA_FUSED)
        // (HY4_RDNA_FUSED=1, a prompt's sets of HY4_FUSED_MIN_T tokens or more (default 256): the GLM prompt's fused int8
        //  experts on the matrix cores - the rows rounded to int8 per 32 values in gp.sy until the down writes it, H
        //  in gp.sh16's rows; answers change slightly)
        if (rdna_fused_on() && T >= rdna_fused_min_t() && ne <= 512 && maya::prefill::rdna4::shape_ok(lat, l.ffe) &&
            maya::prefill::rdna4::supported(l.tg, l.td)) {
            const int rows = b[(size_t) ne];
            void* tiles = rdna_tiles(gp, rows, ne);
            if (tiles != nullptr && rows > 0) {
                maya::prefill::rdna4::Geometry geo;
                geo.gu_type = l.tg;
                geo.d_type = l.td;
                geo.gu_row = iq::row_bytes(l.tg, lat);
                geo.d_row = iq::row_bytes(l.td, l.ffe);
                geo.gate_off = l.tr[0];
                geo.up_off = l.tr[1];
                geo.down_off = l.tr[2];
                geo.limit = a.limit;
                geo.n_embd = lat;
                geo.n_ff = l.ffe;
                geo.h_ld = (size_t) l.ffe * 2;
                maya::prefill::rdna4::quantize_rows(gp.lat, lat, gp.stok, rows, lat, gp.sy, s);
                maya::prefill::rdna4::experts_gate_up(a.wbase, a.stride, geo, ne, gp.bounds, b.data(), tiles, gp.sy, nullptr,
                                                      gp.sh16, s);
                part(gp, "experts: gate / up sets", T);
                maya::prefill::rdna4::experts_down(a.wbase, a.stride, geo, ne, gp.bounds, b.data(), tiles, gp.sh16, gp.sy, s);
                part(gp, "experts: down sets", T);
                k::moe_combine(gp.sy, gp.srow, gp.rw, T, nu, lat, gp.latout, s, accumulate);
                part(gp, "experts: combine", T);
                return true;
            }
        }
#endif
        // the busy experts (HY4_FAT_ROWS=N: of N rows or more, default 256; 0 off; NVIDIA): decoded to FP16 once
        // and multiplied by cuBLAS - the tiles run at ~27 TFLOP/s whatever an expert's rows, the library's GEMM at
        // ~48 with 512 rows (a V100, Hy4's 1536 x 1536 experts: 32 experts of 512 rows 8.4 -> 5.8 ms, the same at 256,
        // slower below).  Their rows are left out of the tiles (skip_ge); the sums in another order
        std::vector<int> fat;
#if !defined(MAYA_USE_HIP)
        if (T > W && fat_rows() > 0 && (size_t) 3 * l.ffe * lat + (size_t) max_rows * (lat + 2 * l.ffe) <= gp.wband_n) {
            int rest = 0;
            for (int e = 0; e < ne; ++e) {
                const int r = b[(size_t) e + 1] - b[(size_t) e];
                if (r >= fat_rows()) fat.push_back(e);
                else rest = std::max(rest, r);
            }
            if (!fat.empty()) {
                a.skip_ge = fat_rows();
                a.max_rows = rest;
            }
        }
#endif
#if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA
        if (a.max_rows > 0 && (l.tg == iq::kIQ2_XXS || l.tg == iq::kIQ3_XXS || l.tg == iq::kIQ4_XS) &&
            gp.pf_tiles != nullptr) {
            const int bm = a.max_rows > 64 ? 128 : (a.max_rows > 32 ? 64 : 32);
            gp.h_pf_tiles.clear();
            for (int e = 0; e < ne; ++e) {
                const int nr = b[(size_t) e + 1] - b[(size_t) e];
                if (nr <= a.skip_le || (a.skip_ge > 0 && nr >= a.skip_ge)) continue;
                const int nt = (nr + bm - 1) / bm;
                for (int ti = 0; ti < nt; ++ti) gp.h_pf_tiles.push_back(((uint32_t) e << 16) | (uint32_t) ti);
            }
            if (!gp.h_pf_tiles.empty() && gp.h_pf_tiles.size() <= (size_t) (16 * (gp.cT ? gp.cT : (size_t) Tc) / 32 + 1024)) {
                CK(cudaMemcpyAsync(gp.pf_tiles, gp.h_pf_tiles.data(), gp.h_pf_tiles.size() * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, s));
                a.tiles = gp.pf_tiles;
                a.n_tiles = (int) gp.h_pf_tiles.size();
            }
        }
#endif
        if (a.max_rows > 0 && !iq::set_gate_up(a, s)) {
            err = "layer " + std::to_string(l.il) + ": the experts' gate / up sets did not run";
            return false;
        }
        part(gp, "experts: gate / up sets", T);
        for (const int e : fat)
            if (!expert_fat(l, gp, a, e, b[(size_t) e], b[(size_t) e + 1] - b[(size_t) e], err)) return false;
        part(gp, "experts: busy ones as FP16 GEMMs", T);
        iq::SetArgs d = a;
        if (l.td != iq::kIQ2_XXS && l.td != iq::kIQ3_XXS && l.td != iq::kIQ4_XS) {
            d.tiles = nullptr;
            d.n_tiles = 0;
        }
        d.xf = nullptr;
        d.idx = nullptr;
        d.xh = gp.sh16;
        d.ldx = l.ffe;
        d.h = nullptr;
        d.y = gp.sy;
        d.ldo = lat;
        if (d.max_rows > 0 && !iq::set_down(d, s)) {
            err = "layer " + std::to_string(l.il) + ": the experts' down sets did not run";
            return false;
        }
        part(gp, "experts: down sets", T);
        k::moe_combine(gp.sy, gp.srow, gp.rw, T, nu, lat, gp.latout, s, accumulate);
        part(gp, "experts: combine", T);
        return true;
    }

#if defined(MAYA_HY4_RDNA_FUSED)
    static bool rdna_fused_on() {
        static const bool env = std::getenv("HY4_RDNA_FUSED") && std::atoi(std::getenv("HY4_RDNA_FUSED")) != 0;
        return env && maya::prefill::rdna4::available();
    }
    static int rdna_fused_min_t() {
        static const int n = std::getenv("HY4_FUSED_MIN_T") ? std::max(1, std::atoi(std::getenv("HY4_FUSED_MIN_T"))) : 256;
        return n;
    }
    // the fused experts' tile list per GPU: (rows / 64 + experts) entries of int2, grown when a set needs more
    static void* rdna_tiles(Gpu& gp, int rows, int n_exp) {
        const size_t need = ((size_t) rows / 64 + (size_t) n_exp + 8) * 2 * sizeof(int);
        if (need > gp.rdna_tiles_n) {
            if (gp.rdna_tiles_p != nullptr) {
                cudaDeviceSynchronize();
                cudaFree(gp.rdna_tiles_p);
            }
            gp.rdna_tiles_p = nullptr;
            gp.rdna_tiles_n = 0;
            if (cudaMalloc(&gp.rdna_tiles_p, need) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            gp.rdna_tiles_n = need;
        }
        return gp.rdna_tiles_p;
    }
#endif
    static int fat_rows() {
        static const int n = std::getenv("HY4_FAT_ROWS") ? std::max(0, std::atoi(std::getenv("HY4_FAT_ROWS"))) : 0;
        return n;
    }
    // one busy expert of a set (slot e: its rows r0 .. r0 + n of the sorted ones) as FP16 GEMMs in the weight band:
    // its gate, up and down decoded (f16_rows: the tiles' values), its rows gathered as F16, gate | up in one GEMM
    // (F16 out, F32 sums), the SwiGLU into a.h's rows, the down into gp.sy's
    bool expert_fat(Layer& l, Gpu& gp, const iq::SetArgs& a, int e, int r0, int n, std::string& err) {
        const int lat = a.n_embd, ff = a.n_ff;
        cudaStream_t s = gp.s;
        const uint8_t* w = a.wbase + (size_t) e * a.stride;
        uint16_t* wf = (uint16_t*) gp.wband;
        uint16_t* wd = wf + (size_t) 2 * ff * lat;
        uint16_t* xh = wd + (size_t) lat * ff;
        uint16_t* gu = xh + (size_t) n * lat;
        if (!iq::f16_rows(l.tg, w + a.tr[0], lat, ff, wf, lat, s) ||
            !iq::f16_rows(l.tg, w + a.tr[1], lat, ff, wf + (size_t) ff * lat, lat, s) ||
            !iq::f16_rows(l.td, w + a.tr[2], ff, lat, wd, ff, s)) {
            err = "layer " + std::to_string(l.il) + ": a busy expert's weights did not decode";
            return false;
        }
        k::gather_f16(a.xf, (size_t) a.ldx, a.idx + r0, n, lat, xh, s);
        const float one = 1.0f, zero = 0.0f;
        bool ok = cublasGemmEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, n, lat, &one, wf, CUDA_R_16F, lat, xh,
                               CUDA_R_16F, lat, &zero, gu, CUDA_R_16F, 2 * ff, CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
        if (ok) k::swiglu_gu16(gu, n, ff, a.limit, a.h + (size_t) r0 * a.ldo, (size_t) a.ldo, s);
        if (!ok || cublasGemmEx(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, lat, n, ff, &one, wd, CUDA_R_16F, ff,
                         a.h + (size_t) r0 * a.ldo, CUDA_R_16F, a.ldo, &zero, gp.sy + (size_t) r0 * lat, CUDA_R_32F,
                         lat, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            err = "layer " + std::to_string(l.il) + ": a busy expert's GEMMs did not run";
            return false;
        }
        return true;
    }

    // A prompt chunk's experts that are not in VRAM, streamed: the ones the chunk uses, in passes of kStage, each pass
    // copied from the model's file into the pinned bounce (the CPU lane's threads) and on to the GPU's staging slots in
    // one copy, its sets run there and added to latout
    // (share: tensor parallel with the CPU lane, this member's share of the experts no member holds, from its own copy
    //  of the routing, through its own pinned bounce on a few threads of its own: the members stream side by side)
    bool experts_streamed(Layer& l, Gpu& gp, int T, std::string& err, bool share = false, bool async_ps = false) {
        const int nu = g.n_used, ne = g.n_expert;
        cudaStream_t s = gp.s;
        StageHost& S = shost();   // (HY4_PP: the calling stage's host buffers)
        const bool own_ids = share && l.tpm > 0;   // (member 0 has the routing in h_ids: its lane's copy)
        int* ids = own_ids ? gp.hs_ids : S.h_ids;
        uint8_t* bounce = share ? gp.hs_stage : S.h_stage;
        int* pmap_h = share ? gp.hs_pmap : S.h_pmap;
        if (share && gp.ps_pending) {
            CK(cudaEventSynchronize(gp.ps_ev_done));
            gp.ps_pending = false;
        }
        if (own_ids) {
            if (async_ps) {
                CK(cudaStreamSynchronize(gp.ps_s));
            } else {
                CK(cudaMemcpyAsync(ids, gp.ids, sizeof(int) * T * nu, cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
            }
        } else {
            count_routes(l.il, T);
        }
        std::vector<char> used((size_t) ne, 0);
        for (int i = 0; i < T * nu; ++i)
            if (share ? l.stream_e[(size_t) ids[i]] != 0 : l.on_lane(ids[i])) used[(size_t) ids[i]] = 1;
        std::vector<int> u;
        for (int e = 0; e < ne; ++e)
            if (used[(size_t) e]) u.push_back(e);
        const int sc = G.size() > 1 ? tp_stage_cap() : kStage;
        int stage_base = 0, cache_member = -1;
        const size_t requested = u.size();
        if (l.tpm >= 0 && !u.empty()) {
            // Only this rank's immediately reusable copy of this layer may be extended.
            const int m = l.tpm & 15;
            const bool same_layer = share && stg_il[m] == l.il;
            bool there = same_layer;
            for (size_t i = 0; there && i < u.size(); ++i) there = pmap_h[u[i]] >= 0;
            if (there) return experts_sets(l, gp, T, err, gp.pmap, gp.stage, stg_np[m], true);
            static const bool reuse = [] {
                const char* value = std::getenv("HY4_TP_STAGE_REUSE");
                return value && std::strcmp(value, "1") == 0;
            }();
            if (reuse && same_layer && fat_rows() == 0) {
                stage_base = stage_tail(u, pmap_h, stg_np[m], sc);
            }
            const size_t total = u.size() + (size_t) stage_base;
            if (share && total <= (size_t) sc) cache_member = m;
            stg_il[m] = -1;
            stg_np[m] = 0;
        }
        const CpuExperts& cx = l.cex;
        const size_t gb = cx.g_stride, db = cx.d_stride;
        if (!share && stream_pipe() && u.size() > (size_t) sc / 2) return streamed_pipe(l, gp, T, u, err);
        for (size_t p0 = 0; p0 < u.size(); p0 += (size_t) sc) {
            const int np = (int) std::min(u.size() - p0, (size_t) sc);
            const TpPstreamAsyncPass ap =
                plan_tp_pstream_async_pass(async_ps && share && tp_ps_on && l.ps_mem != nullptr, p0, np, u.size());
            cudaStream_t copy_s = ap.use_async_stream ? gp.ps_s : s;
            if (share && tp_ps_on && l.ps_mem) {
                std::vector<PinnedCopyRun> runs;
                if (!coalesce_pinned_runs(u.data() + p0, np, l.ps_of.data(), l.ps_m, stage_base, runs)) {
                    err = "HY4_TP_PSTREAM: missing expert in pinned pool at layer " + std::to_string(l.il);
                    return false;
                }
                for (const PinnedCopyRun& r : runs) {
                    CK(cudaMemcpyAsync(gp.stage + (size_t) r.dst_slot * l.blob,
                                       l.ps_mem + (size_t) r.src_slot * l.blob,
                                       (size_t) r.count * l.blob, cudaMemcpyHostToDevice, copy_s));
                }
                if (l.tpm == 0 && !tp_ps_reported) {
                    std::fprintf(stderr, "HY4_TP_PSTREAM: %s DMA %d experts in %zu coalesced runs at layer %d\n",
                                 ap.use_async_stream ? "async" : "direct", np, runs.size(), l.il);
                    tp_ps_reported = true;
                }
            } else {
                const double tc = now_s();
                auto copy = [&](int it) {
                    const int i = it / 3, role = it % 3, e = u[p0 + (size_t) i];
                    uint8_t* dst = bounce + (size_t) i * l.blob + l.tr[role];
                    const uint8_t* src = role == 0 ? cx.G((size_t) e) : role == 1 ? cx.U((size_t) e) : cx.D((size_t) e);
                    std::memcpy(dst, src, role == 2 ? db : gb);
                };
                if (share) {   // (the lane's pool is one caller's: a member's own threads)
                    std::atomic<int> next{0};
                    std::vector<std::thread> th;
                    // (the lane's cores shared out over the members, kShareThreads at least: the copies are bound by the
                    //  RAM's speed, and 8 a member was a sixth of the lane's rate on 2 of 3 Tesla V100s of a 40-core PC)
                    const int nth = std::max(kShareThreads, (lane ? lane->threads() + 1 : 0) / std::max(1, tp));
                    for (int w = 0; w < std::min(nth, np * 3); ++w)
                        th.emplace_back([&] {
                            for (int it; (it = next.fetch_add(1)) < np * 3;) copy(it);
                        });
                    for (auto& t : th) t.join();
                } else {
                    std::unique_lock<std::mutex> lk(pp_lane_mu, std::defer_lock);
                    if (pp_live.load(std::memory_order_relaxed)) lk.lock();   // (HY4_PP: the two stages share the lane)
                    lane->parallel_for(np * 3, copy);
                }
                if (!own_ids) sst().stream_ms += (now_s() - tc) * 1e3;
                CK(cudaMemcpyAsync(gp.stage + (size_t) stage_base * l.blob, bounce,
                                   (size_t) np * l.blob, cudaMemcpyHostToDevice, s));
            }
            stage_slots_for_copy(pmap_h, ne, u.data() + p0, np, stage_base);
            CK(cudaMemcpyAsync(gp.pmap, pmap_h, sizeof(int) * ne, cudaMemcpyHostToDevice, copy_s));
            if (ap.signal_compute_wait) {
                CK(cudaEventRecord(gp.ps_ev_done, copy_s));
                k::submit(copy_s);
                CK(cudaStreamWaitEvent(s, gp.ps_ev_done, 0));
            }
            if (!experts_sets(l, gp, T, err, gp.pmap, gp.stage, stage_base + np, true)) return false;
            if (ap.sync_compute_after) {
                CK(cudaStreamSynchronize(s));   // (the bounce and the map are the next pass's)
                gp.ps_pending = false;
            } else {
                gp.ps_pending = ap.leave_pending;
            }
            if (!own_ids) sst().streamed += np;
        }
        if (cache_member >= 0) {
            stg_il[cache_member] = l.il;
            stg_np[cache_member] = stage_base + (int) u.size();
            if (stage_base != 0 && cache_member == 0 && !stage_reuse_reported) {
                std::fprintf(stderr, "HY4_TP_STAGE_REUSE: appended %zu misses of %zu routed experts at layer %d\n",
                             u.size(), requested, l.il);
                stage_reuse_reported = true;
            }
        }
        return true;
    }

    // experts_streamed in two halves of kStage / 2 slots, in flight together (HY4_STREAM_PIPE=1; off by default: one pass at a time,
    // as before): the lane's threads copy pass i + 1 from the model's file into its half of the pinned bounce while
    // pass i crosses the bus on the copies' own stream, and its sets run on the layer's stream while pass i + 1
    // crosses.  A half's bounce is filled again once its copy is done (ev_in), its staging slots once its sets are
    // (ev_used).  The same passes' sets, the same sums (each expert's rows in one pass either way: its slot is all
    // that differs).  One pass at a time a V100 streamed at ~4 GB/s, the copies, the bus and the sets one after another.
    bool stream_pipe() const {
        static const bool on = [] {
            const char* v = std::getenv("HY4_STREAM_PIPE");
#if defined(MAYA_USE_SYCL) || defined(MAYA_USE_HIP)
            if (v == nullptr || v[0] == '\0') return true;
#endif
            return v && std::atoi(v) != 0;
        }();
        return on;
    }
    bool streamed_pipe(Layer& l, Gpu& gp, int T, const std::vector<int>& u, std::string& err, bool use_lane = true) {
        const int ne = g.n_expert, half = (G.size() > 1 ? tp_stage_cap() : kStage) / 2;
        cudaStream_t s = gp.s;
        StageHost& S = shost();   // (HY4_PP: the calling stage's host buffers)
        if (gp.cs == nullptr) {
            CK(cudaStreamCreateWithFlags(&gp.cs, cudaStreamNonBlocking));
            for (int b = 0; b < 2; ++b) {
                CK(cudaEventCreateWithFlags(&gp.ev_in[b], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&gp.ev_used[b], cudaEventDisableTiming));
                CK(cudaEventRecord(gp.ev_in[b], gp.cs));
                CK(cudaEventRecord(gp.ev_used[b], s));
            }
            if (!gp.alloc(gp.pmap2, (size_t) ne, err)) return false;
        }
        if (S.h_pmap2 == nullptr) CK(cudaMallocHost(&S.h_pmap2, sizeof(int) * ne));
        const CpuExperts& cx = l.cex;
        const size_t gb = cx.g_stride, db = cx.d_stride;
        const int npass = (int) ((u.size() + half - 1) / half);
        auto fill = [&](int p) -> bool {   // (pass p's experts into its half of the bounce, on the lane's threads)
            const int b = p & 1;
            const size_t p0 = (size_t) p * half;
            const int np = (int) std::min(u.size() - p0, (size_t) half);
            uint8_t* bounce = S.h_stage + (size_t) b * half * l.blob;
            const double tc = now_s();
            {
                auto copy_one = [&](int it) {
                    const int i = it / 3, role = it % 3, e = u[p0 + (size_t) i];
                    uint8_t* dst = bounce + (size_t) i * l.blob + l.tr[role];
                    const uint8_t* src = role == 0 ? cx.G((size_t) e) : role == 1 ? cx.U((size_t) e) : cx.D((size_t) e);
                    std::memcpy(dst, src, role == 2 ? db : gb);
                };
                if (use_lane) {
                    std::unique_lock<std::mutex> lk(pp_lane_mu, std::defer_lock);
                    if (pp_live.load(std::memory_order_relaxed)) lk.lock();   // (HY4_PP: the two stages share the lane)
                    lane->parallel_for(np * 3, copy_one);
                } else {
                    for (int it = 0; it < np * 3; ++it) copy_one(it);
                }
            }
            sst().stream_ms += (now_s() - tc) * 1e3;
            CK(cudaStreamWaitEvent(gp.cs, gp.ev_used[b], 0));   // (its slots: the sets two passes back done)
            CK(cudaMemcpyAsync(gp.stage + (size_t) b * half * l.blob, bounce, (size_t) np * l.blob,
                               cudaMemcpyHostToDevice, gp.cs));
            CK(cudaEventRecord(gp.ev_in[b], gp.cs));
            return true;
        };
        CK(cudaEventSynchronize(gp.ev_in[0]));
        if (!fill(0)) return false;
        for (int p = 0; p < npass; ++p) {
            const int b = p & 1;
            const size_t p0 = (size_t) p * half;
            const int np = (int) std::min(u.size() - p0, (size_t) half);
            if (p >= 2) CK(cudaEventSynchronize(gp.ev_used[b]));
            int* ph = b ? S.h_pmap2 : S.h_pmap;
            int* pd = b ? gp.pmap2 : gp.pmap;
            for (int e = 0; e < ne; ++e) ph[e] = -1;
            for (int i = 0; i < np; ++i) ph[u[p0 + (size_t) i]] = i;
            std::vector<int> hb((size_t) np + 1, 0);
            for (int i = 0; i < T * g.n_used; ++i) {
                const int sl = ph[S.h_ids[i]];
                if (sl >= 0) ++hb[(size_t) sl + 1];
            }
            for (int i = 0; i < np; ++i) hb[(size_t) i + 1] += hb[(size_t) i];
            CK(cudaStreamWaitEvent(s, gp.ev_in[b], 0));
            CK(cudaMemcpyAsync(pd, ph, sizeof(int) * ne, cudaMemcpyHostToDevice, s));
            if (!experts_sets(l, gp, T, err, pd, gp.stage + (size_t) b * half * l.blob, np, true, hb.data())) return false;
            CK(cudaEventRecord(gp.ev_used[b], s));
            sst().streamed += np;
            if (p + 1 < npass) {
                CK(cudaEventSynchronize(gp.ev_in[b ^ 1]));   // (that half's bounce: its last copy done)
                if (!fill(p + 1)) return false;
            }
        }
        // (the bounce's halves and the host maps are the next call's: their copies done)
        CK(cudaEventSynchronize(gp.ev_in[0]));
        CK(cudaEventSynchronize(gp.ev_in[1]));
        CK(cudaStreamSynchronize(s));
        return true;
    }

    // A trunk layer's FFN half: the pre-mix, the norm, ffn_core, the post-mix
    bool ffn(Layer& l, Gpu& gp, int T, std::string& err, int tpm = -1, unsigned v = 0,
             const float* next_fn = nullptr) {
        const int E = g.n_embd;
        cudaStream_t s = gp.s;
        const bool ff8 = ffn_forks(l, gp, T) || ffn_partial_forks(l, gp, T);
        const bool pr = gp.hc_part_ready && !dump && !inject;
        gp.hc_part_ready = false;
        const bool xf_pre = k::hc_pre(gp.x, T, g.hc, E, l.hcf_fn, l.hcf_scale, l.hcf_base, g.eps, g.hc_eps, g.hc_mag, gp.xf,
                                      gp.post, s, l.ffn_norm, g.eps, hc_el(),
                                      q8o(q8f(T), gp.xq, gp.xd, ff8 ? gp.xq4 : nullptr, ff8 ? gp.xd4 : nullptr), pr);
        dbg("ffn_norm", l.il, gp, gp.xf, T, E);
        if (inject) ref_cmp("ffn_norm", l.il, gp, gp.xf, (size_t) T * E, T);
        if (!ffn_core(l, gp, T, err, v, xf_pre)) return false;   // (tensor parallel: its sum is ffn_core's)
        hc_post_write(gp, gp.x, gp.y, T, gp.post, l.post_ffn, tpm, next_fn, dump || inject ? gp.cur : nullptr, true);
        if (dump || inject) {
            cudaMemcpyAsync(gp.y, gp.cur, sizeof(float) * T * E, cudaMemcpyDeviceToDevice, s);
            dbg("ffn_out", l.il, gp, gp.y, T, E);
        }
        dbg("l_out", l.il, gp, gp.x, T, (size_t) g.hc * E);
        return true;
    }
    // The FFN itself (the dense one, or the router, the routed experts and the shared expert): xf -> y (before its
    // post norm)
    // (tensor parallel, l a member's slice: its partial summed over the members - sync v - inside: the routed experts'
    //  sum in the latent space beside the shared expert's, so ffn_routed_up projects the whole sum)
    // (xf_pre: gp.xq / gp.xd hold xf's int8 rows already)
    bool ffn_core(Layer& l, Gpu& gp, int T, std::string& err, unsigned v = 0, bool xf_pre = false) {
        StageHost& S = shost();   // (HY4_PP: the calling stage's host buffers)
        const int E = g.n_embd;
        cudaStream_t s = gp.s;
        bool ok = true;
        const bool f8 = q8f(T);
        if (l.dense) {
            const int ff = l.ffn_gate.n;   // (a member's slice: its share)
            ok = mm_multi(gp, {{&l.ffn_gate, gp.gu, (size_t) ff}, {&l.ffn_up, gp.gu + (size_t) T * ff, (size_t) ff}}, gp.xf, E,
                          T, xf_pre);
            const bool hd_pre = k::swiglu(gp.gu, gp.gu + (size_t) T * ff, ff, T, ff, gp.hd, ff, s,
                                          q8o(f8 && l.ffn_down.k == ff, gp.xq, gp.xd));
            ok = ok && mm(gp, l.ffn_down, gp.hd, ff, T, gp.y, E, 1.0f, hd_pre);
            if (ok && l.tpm >= 0) {
                mark(l.tpm, gp, l.il, 4);
                all_reduce(l.tpm, gp, gp.y, (size_t) T * E, v, true, &l, 2, T);
                mark(l.tpm, gp, l.il, 5);
            }
        } else {
            const int lat = g.n_lat, ffe = l.ffe, nu = g.n_used;
            const bool lead = l.tpm <= 0;   // (the stats and the profile: one member's count)
            const int sf0 = l.sh_gate.n;
            const bool forked = xf_pre && ffn_forks(l, gp, T);
            const bool pforked = !forked && xf_pre && ffn_partial_forks(l, gp, T);
            if (forked) {   // (the side chain, queued first: it starts when the mix is done)
                Gpu gi = gp;
                gi.s = gp.s4;
                gi.xq = gp.xq4;
                gi.xd = gp.xd4;
                CK(cudaEventRecord(gp.evf, s));
                CK(cudaStreamWaitEvent(gp.s4, gp.evf, 0));
                ok = mm_multi(gi, {{&l.rdown, gp.lat, (size_t) lat}, {&l.sh_gate, gp.gu, (size_t) sf0},
                                   {&l.sh_up, gp.gu + (size_t) T * sf0, (size_t) sf0}}, gp.xf, E, T, true);
                // (lat's int8 rows where the experts read them in this form: gp.x2q / gp.x2d - a window's twice)
                if (T == 1) k::q8_rows(gp.lat, lat, 1, lat, gp.x2q, gp.x2d, gp.s4);
                else k::q8_rows_dup(gp.lat, lat, T, lat, gp.x2q, gp.x2d, gp.s4);
                CK(cudaEventRecord(gp.evj, gp.s4));   // (gp.lat/x2q/x2d ready -> unblock route handoff + routed_token before sh_down!)
                const bool hd_pre = k::swiglu(gp.gu, gp.gu + (size_t) T * sf0, sf0, T, sf0, gp.hd, sf0, gp.s4,
                                              q8o(l.sh_down.k == sf0, gp.xq4, gp.xd4));
                ok = ok && mm(gi, l.sh_down, gp.hd, sf0, T, gp.cur, E, 1.0f, hd_pre);
                CK(cudaEventRecord(gp.evf2, gp.s4));  // (gp.cur ready before all_reduce / add)
            } else if (pforked) {
                Gpu gi = gp;
                gi.s = gp.s4;
                gi.xq = gp.xq4;
                gi.xd = gp.xd4;
                CK(cudaEventRecord(gp.evf, s));
                CK(cudaStreamWaitEvent(gp.s4, gp.evf, 0));
                ok = mm_multi(gi, {{&l.rdown, gp.lat, (size_t) lat}, {&l.sh_gate, gp.gu, (size_t) sf0},
                                   {&l.sh_up, gp.gu + (size_t) T * sf0, (size_t) sf0}}, gp.xf, E, T, true);
                CK(cudaEventRecord(gp.evj, gp.s4));   // (gp.lat is ready for D2H + routed_token)
                const bool hd_pre = k::swiglu(gp.gu, gp.gu + (size_t) T * sf0, sf0, T, sf0, gp.hd, sf0, gp.s4,
                                              q8o(f8 && l.sh_down.k == sf0, gp.xq4, gp.xd4));
                ok = ok && mm(gi, l.sh_down, gp.hd, sf0, T, gp.cur, E, 1.0f, hd_pre);
                CK(cudaEventRecord(gp.evf2, gp.s4));  // (gp.cur is ready for all_reduce / add)
            }
            ok = ok && mm(gp, l.router, gp.xf, E, T, gp.rl, g.n_expert, 1.0f, xf_pre);
            dbg("ffn_moe_logits", l.il, gp, gp.rl, T, g.n_expert);
            k::router(gp.rl, T, g.n_expert, l.router_b, nu, g.w_norm, g.w_scale, gp.ids, gp.rw, s);
            if (dump) {
                cudaStreamSynchronize(s);
                std::vector<int> hid((size_t) T * nu);
                cudaMemcpy(hid.data(), gp.ids, hid.size() * 4, cudaMemcpyDeviceToHost);
                long sum = 0;
                for (int v : hid) sum += v;
                std::fprintf(stderr, "DUMP ffn_moe_topk-%-10d sum = %ld\n", l.il, sum);
            }
            const int sf = l.sh_gate.n;
            // the experts not in VRAM (the CPU lane's): the picks, their weights and the latent input to the host
            // first; the GPU's are queued without them (their weights zeroed there), the lane's sum added after.  On
            // the token path the latent input goes first (its own GEMV) and the shared expert's after the copies, so
            // the GPU computes it while the host waits on the copies' event and the lane works
            // (the GPU fetch, a token window: the picks resolved and the GPU's misses copied first, beside the GEMVs
            //  below - gpu: no lane, no wait; mix: the lane takes the entries fetch_resolve left it)
            const bool fxl = fx.mode != 0 && l.fx_on && T <= W && l.tpm < 0;
            if (fxl && !fetch_layer(l, gp, T, err)) return false;
            if (fxl && fx.mode == 1 && fx.cache && fx.ahead && (size_t) l.il + 1 < L.size()) {
                Layer& nl = L[(size_t) l.il + 1];
                if (nl.fx_on && nl.gpu == l.gpu && !nl.dense && nl.tpm < 0 && !fetch_ahead(nl, gp, T, err)) return false;
            }
            const bool lane_on = l.partial() && !(fxl && fx.mode == 1);
            const bool hs_l = hs_on && l.hs_peer;
            const unsigned hsv = hs_l ? (hs_win_v0 + 1u + (unsigned) (l.il - g.n_dense_lead)) : 0u;
            if (!lane_on && !hs_l && lead && !o.profile_out.empty()) {   // (the profile: this layer's routes as well)
                CK(cudaMemcpyAsync(S.h_ids, gp.ids, sizeof(int) * T * nu, cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
                count_routes(l.il, T);
            }
            // (tensor parallel: fastest same-NUMA member hands helpers the routing, or round-robin when HY4_TP_HAND_ROT=1)
            const bool hand =
                l.tpm >= 0 && !hel.empty() && (tp_hand_m >= 0 ? l.tpm == tp_hand_m : l.tpm == (hand_rot ? l.il % tp : 0));
            bool hand_q8 = false;
            // (xf's int8 rows stay in gp.xq / gp.xd until the experts: the router's, the down's and the shared gate /
            //  up's GEMVs all read them - nothing between them writes those buffers)
            if (forked || pforked) CK(cudaStreamWaitEvent(s, gp.evj, 0));   // (the side chain's rows: before the routing goes out)
            else if (((lane_on || hand) && T <= W) || hs_l)
                ok = ok && mm(gp, l.rdown, gp.xf, E, T, gp.lat, lat, 1.0f, xf_pre);
            else
                ok = ok && mm_multi(gp, {{&l.rdown, gp.lat, (size_t) lat}, {&l.sh_gate, gp.gu, (size_t) sf},
                                         {&l.sh_up, gp.gu + (size_t) T * sf, (size_t) sf}}, gp.xf, E, T, xf_pre);
            if (hand) {   // (the helpers' input - the routing, the latent rows - then the shared expert's gate / up)
                float* rt = gp.half ? gp.route2 : gp.route;   // (a staggered chunk's halves: a buffer each)
                float* trt = gp.half ? tp_route2 : tp_route;
                unsigned* tfr = gp.half ? tp_froute2 : tp_froute;
                if (T <= W && tp_route_q8()) {
                    if (forked && gp.s2 && !hand_inline) {
                        CK(cudaEventRecord(gp.ev2, s));
                        k::submit(s);
                        CK(cudaStreamWaitEvent(gp.s2, gp.ev2, 0));
                        gp.s2_forked = true;
                        k::publish_route_q8(gp.x2q, gp.x2d, T > 1, gp.ids, gp.rw, T, lat, nu, trt, tfr, v, gp.s2,
                                            t_tp_vbase);
                    } else if (forked) {
                        k::publish_route_q8(gp.x2q, gp.x2d, T > 1, gp.ids, gp.rw, T, lat, nu, trt, tfr, v, s,
                                            t_tp_vbase);
                    } else {
                        k::publish_req_q8(gp.lat, gp.ids, gp.rw, T, lat, nu, trt, tfr, v, gp.x2q, gp.x2d, T > 1, s,
                                          t_tp_vbase);
                        hand_q8 = true;
                    }
                } else {
                    const bool rbf = T <= W && use_w_bf16() && (lat % 8 == 0);
                    const size_t rn = rbf ? (size_t) T * (lat / 2 + 32) : (size_t) T * (lat + 32);
                    if (rbf) k::pack3_bf16(gp.lat, (size_t) T * lat, gp.ids, (size_t) T * 16, gp.rw, (size_t) T * 16, rt, s);
                    else k::pack3(gp.lat, (size_t) T * lat, gp.ids, (size_t) T * 16, gp.rw, (size_t) T * 16, rt, s);
                    if (gp.s2 && !hand_inline) {   // (copied out on the side stream: member 0's own work goes on meanwhile)
                        CK(cudaEventRecord(gp.ev2, s));
                        k::submit(s);   // (AMD under Windows: the side stream's publish waits for this on the GPU)
                        CK(cudaStreamWaitEvent(gp.s2, gp.ev2, 0));
                        gp.s2_forked = true;
                        k::publish(rt, trt, rn, gp.cnt2, tfr, v, gp.s2, nullptr, t_tp_vbase);
                    } else {
                        k::publish(rt, trt, rn, gp.cnt2, tfr, v, s, nullptr, t_tp_vbase);
                    }
                }
                if (T <= W && !forked && !pforked)
                    ok = ok && mm_multi(gp, {{&l.sh_gate, gp.gu, (size_t) sf}, {&l.sh_up, gp.gu + (size_t) T * sf,
                                                                            (size_t) sf}}, gp.xf, E, T, xf_pre);
            }
            bool sh_early = false;   // (the shared expert's down already queued - one GPU's token windows, below)
            bool routed_early = false;
            const bool hs_q8 = hs_l && T <= W && (lat & 127) == 0 && (nu & 3) == 0;
            if (hs_l) {   // (helper split: dispatch routing + lat to peer GPU now, run shared expert in parallel)
                if (T <= W) {
                    float* req = hs_req_tok + (size_t) l.il * (size_t) W * (size_t) (lat + 32);
                    if (hs_q8)
                        k::publish_req_q8(gp.lat, gp.ids, gp.rw, T, lat, nu, req, hs_freq, hsv, gp.x2q, gp.x2d,
                                          T > 1, s);
                    else
                        k::publish_req(gp.lat, gp.ids, gp.rw, T, lat, nu, req, hs_freq, hsv, s);
                    if (hs_prof && l.il < 44) cudaEventRecord(hs_ev[l.il][2], s);
                    ok = ok && mm_multi(gp, {{&l.sh_gate, gp.gu, (size_t) sf},
                                             {&l.sh_up, gp.gu + (size_t) T * sf, (size_t) sf}},
                                        gp.xf, E, T, xf_pre);
                    const bool hd_pre = k::swiglu(gp.gu, gp.gu + (size_t) T * sf, sf, T, sf, gp.hd, sf, s,
                                                  q8o(f8 && l.sh_down.k == sf, gp.xq, gp.xd));
                    ok = ok && mm(gp, l.sh_down, gp.hd, sf, T, gp.cur, E, 1.0f, hd_pre);
                    sh_early = true;
                } else {
                    const size_t n_lat = (size_t) T * lat, n_id = (size_t) T * nu;
                    const bool wire16 = T >= 256 && gp.lat16 != nullptr && (l.tg == iq::kIQ3_XXS || l.tg == iq::kIQ4_XS);
                    if (wire16) {
                        k::to_f16(gp.lat, lat, T, lat, gp.lat16, lat, s);
                        uint16_t* dst16 = (uint16_t*) hs_req_p;
                        CK(cudaMemcpyAsync(dst16, gp.lat16, n_lat * sizeof(uint16_t), cudaMemcpyDeviceToHost, s));
                        CK(cudaMemcpyAsync(dst16 + n_lat, gp.ids, n_id * sizeof(int), cudaMemcpyDeviceToHost, s));
                        CK(cudaMemcpyAsync(dst16 + n_lat + n_id * 2, gp.rw, n_id * sizeof(float),
                                           cudaMemcpyDeviceToHost, s));
                    } else {
                        CK(cudaMemcpyAsync(hs_req_p, gp.lat, n_lat * sizeof(float), cudaMemcpyDeviceToHost, s));
                        CK(cudaMemcpyAsync(hs_req_p + n_lat, gp.ids, n_id * sizeof(int), cudaMemcpyDeviceToHost, s));
                        CK(cudaMemcpyAsync(hs_req_p + n_lat + n_id, gp.rw, n_id * sizeof(float),
                                           cudaMemcpyDeviceToHost, s));
                    }
                    k::set_flag(hs_freq, hsv, s);
                    k::submit(s);
                    ok = ok && mm_multi(gp, {{&l.sh_gate, gp.gu, (size_t) sf},
                                             {&l.sh_up, gp.gu + (size_t) T * sf, (size_t) sf}},
                                        gp.xf, E, T, false);
                    k::swiglu(gp.gu, gp.gu + (size_t) T * sf, sf, T, sf, gp.hd, sf, s);
                    ok = ok && mm(gp, l.sh_down, gp.hd, sf, T, gp.cur, E);
                    sh_early = true;
                }
            }
            const bool ps_use = ps.on && ps.chunk && T > W && T >= ps.min_T && l.ps_np > 0 && l.tpm < 0;
            if (lane_on && !ps_use) {
#if defined(MAYA_USE_SYCL)
                if (T <= W && !fxl) {
                    ::maya::sycl_compat::hy4::copy_lane_d2h(S.h_ids, gp.ids, S.h_w, gp.rw, S.h_lat, gp.lat, T * nu,
                                                            T * lat, s);
                } else
#endif
                if (T <= W && !fxl && S.mapped && !pp_live.load(std::memory_order_relaxed)) {
                    k::pack_lane_d2h(gp.ids, gp.rw, gp.lat, T * nu, T * lat, S.d_ids, S.d_w, S.d_lat, s);
                } else {
                    CK(cudaMemcpyAsync(S.h_ids, gp.ids, sizeof(int) * T * nu, cudaMemcpyDeviceToHost, s));
                    CK(cudaMemcpyAsync(S.h_w, gp.rw, sizeof(float) * T * nu, cudaMemcpyDeviceToHost, s));
                    CK(cudaMemcpyAsync(S.h_lat, gp.lat, sizeof(float) * T * lat, cudaMemcpyDeviceToHost, s));
                    if (fxl) CK(cudaMemcpyAsync(h_who, gp.fxs.who, sizeof(int) * T * nu, cudaMemcpyDeviceToHost, s));
                }
                CK(cudaEventRecord(gp.ev, s));
                if (T <= W && !forked && !pforked)
                    ok = ok && mm_multi(gp, {{&l.sh_gate, gp.gu, (size_t) sf}, {&l.sh_up, gp.gu + (size_t) T * sf,
                                                                                (size_t) sf}}, gp.xf, E, T, xf_pre);
                if (tp_ffn0_sh_early(tp_ffn0_fast, T <= W, forked, pforked, l.tpm >= 0, model_sum)) {   // (its down as well, beside the lane: off the GPU's path after the lane's
                    //  sum - the same kernels on the same rows, gp.cur added after the up-projection as before)
                    const bool hd_pre = k::swiglu(gp.gu, gp.gu + (size_t) T * sf, sf, T, sf, gp.hd, sf, s,
                                                  q8o(f8 && l.sh_down.k == sf, gp.xq, gp.xd));
                    ok = ok && mm(gp, l.sh_down, gp.hd, sf, T, gp.cur, E, 1.0f, hd_pre);
                    sh_early = true;
                }
                if (T <= W) {
                    // Queue GPU routed experts before blocking on gp.ev: stream ordering guarantees the D2H copies
                    // above finish before routed_token zeroes CPU weights in gp.rw, eliminating the host-wakeup bubble.
                    if (fxl) {
                        CK(cudaStreamWaitEvent(s, gp.fx_ev1, 0));
                        ok = ok && routed_token(l, gp, T, nullptr, gp.latout, gp.fxs.eptr,
                                                fx.mode == 2 ? gp.fxs.who : nullptr);
                    } else {
                        ok = ok && routed_token(l, gp, T, l.slot_d, gp.latout, nullptr, nullptr, nullptr, forked);
                    }
                    routed_early = true;
                }
                k::submit(s);   // (AMD under Windows: the copies and the shared expert started now, not at the wait)
                const double tw = now_s();
                // (a token's copies are there within a millisecond or two: polled that long - a thread that sleeps on
                //  the event comes back late on some hosts, and the lane's threads wait for it - then, a prompt
                //  chunk's long wait, asleep on the event.  HY4_EV_POLL_US: the polled time, 0 = asleep at once)
                for (cudaError_t q;;) {
                    if (ev_poll_s <= 0.0 || (q = cudaEventQuery(gp.ev)) == cudaErrorNotReady) {
                        if (ev_poll_s > 0.0 && now_s() - tw < ev_poll_s) {
#if defined(__x86_64__) || defined(__i386__)
                            __builtin_ia32_pause();
#elif defined(_WIN32)
                            YieldProcessor();
#endif
                            continue;
                        }
                        CK(cudaEventSynchronize(gp.ev));
                        break;
                    }
                    CK(q);
                    break;
                }
                if (prof) prof_acc[T > W ? " lane: wait for the routes (prompt)" : " lane: wait for the routes (token)"] += now_s() - tw;
            }
            const int* slot = lane_on || hs_l || l.tpm >= 0 ? l.slot_d : nullptr;
            bool streamed = false, lat_pre = false;   // (lat_pre: the experts' sum wrote latout's int8 rows)
            const bool share = l.tpm >= 0 && !l.stream_e.empty() && T >= kTpStream;
            const bool ps_async = tp_pstream_async_eligible(tp_ps_async, share, tp_ps_on, l.ps_mem != nullptr, T > W);
            if (T > W) {
                // (HY4_LAT16: the latent rows in F16 once for every set of the layer - VRAM's and the streamed passes')
                gp.lat16_cur = nullptr;
                if (gp.lat16 != nullptr && l.tpm < 0) {
                    if (!(hs_l && T >= 256 && (l.tg == iq::kIQ3_XXS || l.tg == iq::kIQ4_XS)))
                        k::to_f16(gp.lat, lat, T, lat, gp.lat16, lat, s);
                    gp.lat16_cur = gp.lat16;
                }
                if (ps_async) {
                    if (!gp.ps_s) {
                        CK(cudaStreamCreateWithFlags(&gp.ps_s, cudaStreamNonBlocking));
                        CK(cudaEventCreateWithFlags(&gp.ps_ev_route, cudaEventDisableTiming));
                        CK(cudaEventCreateWithFlags(&gp.ps_ev_done, cudaEventDisableTiming));
                    }
                    CK(cudaEventRecord(gp.ps_ev_route, s));
                    k::submit(s);
                    CK(cudaStreamWaitEvent(gp.ps_s, gp.ps_ev_route, 0));
                    if (l.tpm > 0) {
                        CK(cudaMemcpyAsync(gp.hs_ids, gp.ids, sizeof(int) * T * nu, cudaMemcpyDeviceToHost, gp.ps_s));
                        k::submit(gp.ps_s);
                    }
                }
                if (!(hs_l && l.n_res == 0)) ok = ok && experts_sets(l, gp, T, err, slot);
                if (ps_async) k::submit(s);
                if (hs_l) {
                    k::wait_flag(hs_fack, hsv, s);
                    if (l.n_res == 0) {
                        CK(cudaMemcpyAsync(gp.latout, hs_y, (size_t) T * lat * sizeof(float), cudaMemcpyHostToDevice, s));
                    } else {
                        CK(cudaMemcpyAsync(gp.cpo, hs_y, (size_t) T * lat * sizeof(float), cudaMemcpyHostToDevice, s));
                        k::add(gp.latout, gp.cpo, (size_t) T * lat, s);
                    }
                }
                // a prompt chunk's experts not in VRAM: streamed to the GPU, or the CPU lane - by the rates this PC
                // measured once (route_start: remembered, or measured now in turns), so the same prompt takes the
                // same routes from start to start (the two sum a token's experts in another order)
                if (ps_use) {   // (HY4_PSTREAM: from pinned RAM, copied ahead)
                    ok = ok && ps_run(l, gp, T, err);
                    streamed = true;
                } else if (share) {   // (tensor parallel with the CPU lane: every member its share, to its own GPU)
                    ok = ok && experts_streamed(l, gp, T, err, true, ps_async);
                    streamed = true;
                } else if (lane_on && route.any) {
                    int n_ent = 0;
                    std::vector<char> used((size_t) g.n_expert, 0);
                    for (int i = 0; i < T * nu; ++i)
                        if (l.on_lane(S.h_ids[i])) {
                            ++n_ent;
                            used[(size_t) S.h_ids[i]] = 1;
                        }
                    int n_u = 0;
                    for (char c : used) n_u += c;
                    const double mb = (double) n_u * l.blob * 1e-6;
                    bool stream = false;
                    S.route_side = -1;
                    if (route.mode == 2 || route.mode == 3) {
                        stream = route.mode == 2;
                    } else if (route.mode == 1) {
                        const size_t gi = l.gpu >= 0 && (size_t) l.gpu < route.str_us.size() ? (size_t) l.gpu : 0;
                        static const bool hyb_on = [] {
                            const char* e = std::getenv("HY4_HYBRID_PF");
                            if (e && *e) return std::atoi(e) != 0;
#if defined(MAYA_USE_HIP)
                            return true;
#else
                            return false;
#endif
                        }();
                        static const int hyb_min_t = [] {
                            const char* e = std::getenv("HY4_HYBRID_MIN_T");
                            return e && *e ? std::max(1, std::atoi(e)) : 512;
                        }();
                        if (hyb_on && T >= hyb_min_t && gp.stage != nullptr && stream_pipe() &&
                            !pp_live.load(std::memory_order_relaxed) &&
                            route.str_us[gi] > 0.0 && route.lane_us > 0.0 && n_u >= 4) {
                            std::vector<int> cnt((size_t) g.n_expert, 0);
                            for (int i = 0; i < T * nu; ++i)
                                if (l.on_lane(S.h_ids[i])) ++cnt[(size_t) S.h_ids[i]];
                            std::vector<int> u_all;
                            u_all.reserve((size_t) n_u);
                            for (int e = 0; e < g.n_expert; ++e)
                                if (cnt[(size_t) e] > 0) u_all.push_back(e);
                            std::sort(u_all.begin(), u_all.end(), [&](int a, int b) {
                                return cnt[(size_t) a] != cnt[(size_t) b] ? cnt[(size_t) a] > cnt[(size_t) b] : a < b;
                            });
                            static const double mul_env = [] {
                                const char* e = std::getenv("HY4_HYBRID_MUL");
                                return e && *e ? std::atof(e) : 0.6;
                            }();
                            const double blob_mb = (double) l.blob * 1e-6;
                            const double su = route.str_us[gi], lu = route.lane_us * mul_env;
                            const double t_single = std::min((double) n_ent * lu, mb * su);
                            int best_k = 0;
                            double best_t = (double) n_ent * lu;
                            int pref = 0;
                            for (int k = 1; k <= (int) u_all.size(); ++k) {
                                pref += cnt[(size_t) u_all[(size_t) (k - 1)]];
                                const double t_gpu = (double) k * blob_mb * su;
                                const double t_cpu = (double) (n_ent - pref) * lu;
                                const double t_max = std::max(t_gpu, t_cpu);
                                if (t_max < best_t) {
                                    best_t = t_max;
                                    best_k = k;
                                }
                            }
                            if (best_k > 0 && best_k < (int) u_all.size() && best_t < 0.92 * t_single) {
                                std::vector<int> heavy(u_all.begin(), u_all.begin() + best_k);
                                std::vector<uint8_t> is_heavy((size_t) g.n_expert, 0);
                                for (int e : heavy) is_heavy[(size_t) e] = 1;
                                S.lane_entries.clear();
                                for (int t = 0; t < T; ++t)
                                    for (int j = 0; j < nu; ++j) {
                                        const int e = S.h_ids[t * nu + j];
                                        if (l.on_lane(e) && !is_heavy[(size_t) e])
                                            S.lane_entries.push_back({t, e, S.h_w[t * nu + j]});
                                    }
                                count_routes(l.il, T);
                                if (!hyb_crew) hyb_crew = std::make_unique<Crew>(1, 0.025);
                                double cpu_ms_loc = 0.0;
                                hyb_crew->start([&, this](int) {
                                    const double tc = now_s();
                                    cpu_experts(*lane, l.cex, S.lane_entries, S.h_lat, T, S.h_cpu);
                                    cpu_ms_loc = (now_s() - tc) * 1e3;
                                });
                                ok = ok && streamed_pipe(l, gp, T, heavy, err, false);
                                hyb_crew->wait();
                                sst().cpu_ms += cpu_ms_loc;
                                sst().cpu_experts += (int64_t) S.lane_entries.size();
                                if (ok) {
                                    CK(cudaMemcpyAsync(gp.cpo, S.h_cpu, sizeof(float) * T * lat, cudaMemcpyHostToDevice, s));
                                    k::add(gp.latout, gp.cpo, (size_t) T * lat, s);
                                }
                                streamed = true;
                            } else {
                                stream = best_k == (int) u_all.size();
                            }
                        } else {
                            stream = route.str_us[gi] > 0 && mb * route.str_us[gi] < (double) n_ent * route.lane_us;
                        }
                    } else {
                        bool timed = false;
                        const int side = route_turn(l, timed);
                        stream = side == 1;
                        if (timed && n_ent > 0) S.route_side = side, S.route_amount = side ? mb : (double) n_ent;
                    }
                    // (HY4_LEND: a short prompt's carve has no staging slots - the CPU lane's, not one of the route's
                    //  timed turns)
                    if (stream && gp.stage == nullptr) stream = false, S.route_side = -1;
                    if (stream) {
                        if (S.route_side == 1) CK(cudaStreamSynchronize(s));   // (timed alone: the GPU's queue done)
                        const double ts = now_s();
                        ok = ok && experts_streamed(l, gp, T, err);
                        streamed = true;
                        if (S.route_side == 1 && ok) route_add(l, 1, now_s() - ts, S.route_amount);
                        S.route_side = -1;
                    }
                }
                gp.lat16_cur = nullptr;
            } else if (!routed_early && fxl) {   // (the GPU's misses copied first)
                CK(cudaStreamWaitEvent(s, gp.fx_ev1, 0));
                ok = ok && routed_token(l, gp, T, nullptr, gp.latout, gp.fxs.eptr, fx.mode == 2 ? gp.fxs.who : nullptr);
            } else if (!routed_early && hs_l) {
                if (l.n_res == 0) {
                    if (hs_prof && l.il < 44) cudaEventRecord(hs_ev[l.il][3], s);
                    k::wait_pull(hs_fack, hsv, gp.latout, hs_y, (size_t) T * lat, s);
                    if (hs_prof && l.il < 44) cudaEventRecord(hs_ev[l.il][4], s);
                } else {
                    ok = ok && routed_token(l, gp, T, slot, gp.latout, nullptr, nullptr, nullptr, hs_q8);
                    if (hs_prof && l.il < 44) cudaEventRecord(hs_ev[l.il][3], s);
                    lat_pre = k::wait_pull_add(hs_fack, hsv, hs_y, gp.latout, (size_t) T * lat, s,
                                               q8o(f8 && l.rup.k == lat, gp.xq, gp.xd));
                    if (hs_prof && l.il < 44) cudaEventRecord(hs_ev[l.il][4], s);
                }
            } else if (!routed_early) {
                ok = ok && routed_token(l, gp, T, slot, gp.latout, nullptr, nullptr,
                                        l.tpm >= 0 && model_sum && !lane_on ? &lat_pre : nullptr, forked || hand_q8);
            }
            if (lane_on && !streamed) {   // (the GPU's experts run meanwhile)
                k::submit(s);   // (AMD under Windows: they would sit in the queue until the next wait - after the lane's)
                count_routes(l.il, T);
                if (hot.rec) hot_count(l, T);   // (HY4_HOT: a token window of a forward)
                S.lane_entries.clear();
                for (int t = 0; t < T; ++t)
                    for (int j = 0; j < nu; ++j) {
                        const int e = S.h_ids[t * nu + j];
                        if (fxl ? h_who[t * nu + j] != 0 : l.on_lane(e))
                            S.lane_entries.push_back({t, e, S.h_w[t * nu + j]});
                    }
                if (S.lane_entries.empty() || tp_ffn0_skip_zero_miss(tp_ffn0_fast, S.lane_entries.empty())) {
                    if (T > W && S.route_side == 0) route_add(l, 0, 0.0, 0.0);
                    S.route_side = -1;
                    q4x_trial();
                } else {
                    const double tc = now_s();
                    {
                        std::unique_lock<std::mutex> lk(pp_lane_mu, std::defer_lock);
                        if (pp_live.load(std::memory_order_relaxed)) lk.lock();   // (HY4_PP: the two stages share the lane)
                        cpu_experts(*lane, l.cex, S.lane_entries, S.h_lat, T, S.h_cpu);
                    }
                    const double ms = (now_s() - tc) * 1e3;
                    sst().cpu_ms += ms;
                    if (prof) prof_acc[T > W ? " lane: the CPU's experts (prompt)" : " lane: the CPU's experts (token)"] += ms * 1e-3;
                    if (T > W && S.route_side == 0) route_add(l, 0, ms * 1e-3, S.route_amount);   // (the route's turns)
                    S.route_side = -1;
                    sst().cpu_experts += (int64_t) S.lane_entries.size();
                    q4x_trial();
#if defined(MAYA_USE_SYCL)
                    if (T <= W) {
                        k::add(gp.latout, S.h_cpu, (size_t) T * lat, s);
                    } else
#endif
                    if (T <= W && S.mapped && !pp_live.load(std::memory_order_relaxed)) {
                        k::add(gp.latout, S.d_cpu, (size_t) T * lat, s);
                    } else {
                        CK(cudaMemcpyAsync(gp.cpo, S.h_cpu, sizeof(float) * T * lat, cudaMemcpyHostToDevice, s));
                        k::add(gp.latout, gp.cpo, (size_t) T * lat, s);
                    }
                }
            }
            if (lead) sst().experts += (int64_t) T * nu;
            dbg("ffn_moe_out", l.il, gp, gp.latout, T, lat);
            if (inject) ref_cmp("ffn_moe_out", l.il, gp, gp.latout, (size_t) T * lat, T);
            if (l.tpm >= 0 && model_sum) {   // (HY4_TP_MODEL_SUM=1: each member's own up-projection, summed after)
                ok = ok && mm(gp, l.rup, gp.latout, lat, T, gp.y, E, 1.0f, lat_pre && T <= W);
                if (!forked && !pforked && !sh_early) {   // (shared expert already done on s4 or before routed)
                    const bool hd_pre = k::swiglu(gp.gu, gp.gu + (size_t) T * sf, sf, T, sf, gp.hd, sf, s,
                                                  q8o(f8 && l.sh_down.k == sf, gp.xq, gp.xd));
                    ok = ok && mm(gp, l.sh_down, gp.hd, sf, T, gp.cur, E, 1.0f, hd_pre);
                }
                if (forked || pforked) CK(cudaStreamWaitEvent(s, gp.evf2, 0));
                // (the token path, q8f: the shared expert's part goes out added to the routed one's - the sum that
                //  comes back replaces gp.y, so the add needs no launch of its own)
                const bool plus = f8 && !check_tp;
                if (!plus) k::add(gp.y, gp.cur, (size_t) T * E, s);
                mark(l.tpm, gp, l.il, 4);
                if (ok) all_reduce(l.tpm, gp, gp.y, (size_t) T * E, v, true, &l, 2, T, plus ? gp.cur : nullptr);
                mark(l.tpm, gp, l.il, 5);
                if (!ok && err.empty()) err = "layer " + std::to_string(l.il) + ": an FFN kernel did not take its shapes";
                return ok;
            }
            if (l.tpm >= 0) {   // (tensor parallel: [the experts' latent sum | the shared expert's] summed, then up)
                float* sh = gp.latout + (size_t) T * lat;
                k::swiglu(gp.gu, gp.gu + (size_t) T * sf, sf, T, sf, gp.hd, sf, s);
                ok = ok && mm(gp, l.sh_down, gp.hd, sf, T, sh, E);
                mark(l.tpm, gp, l.il, 4);
                if (ok) all_reduce(l.tpm, gp, gp.latout, (size_t) T * (lat + E), v, false);
                mark(l.tpm, gp, l.il, 5);
                ok = ok && mm(gp, l.rup, gp.latout, lat, T, gp.y, E, 1.0f, lat_pre && T <= W);
                k::add(gp.y, sh, (size_t) T * E, s);
                if (!ok && err.empty()) err = "layer " + std::to_string(l.il) + ": an FFN kernel did not take its shapes";
                return ok;
            }
            ok = ok && mm(gp, l.rup, gp.latout, lat, T, gp.y, E, 1.0f, lat_pre && T <= W);
            dbg("ffn_moe_up", l.il, gp, gp.y, T, E);
            // the shared expert
            if (!sh_early) {
                k::swiglu(gp.gu, gp.gu + (size_t) T * sf, sf, T, sf, gp.hd, sf, s);
                ok = ok && mm(gp, l.sh_down, gp.hd, sf, T, gp.cur, E);
            }
            dbg("ffn_shexp", l.il, gp, gp.cur, T, E);
            if (inject) ref_cmp("ffn_shexp", l.il, gp, gp.cur, (size_t) T * E, T);
            k::add(gp.y, gp.cur, (size_t) T * E, s);
        }
        if (!ok && err.empty()) err = "layer " + std::to_string(l.il) + ": an FFN kernel did not take its shapes";
        return ok;
    }

    void eg_io_report() {
        if (!eg_io.initialized()) return;
        const EngramIo::Stats s = eg_io.stats();
        if (s.lookups == 0) return;
        const double hit_pct = 100.0 * (double) s.hits / (double) s.lookups;
        std::fprintf(stderr,
                     "maya-hy4: Engram I/O (%s, LRU %.1f MB): %llu lookups, %.1f%% LRU hit (%llu hits, %llu misses, "
                     "%llu direct reads, %llu mmap reads, %llu evictions)\n",
                     eg_io.direct_active() ? "O_DIRECT" : "mmap",
                     (double) eg_io.budget_bytes() / 1048576.0,
                     (unsigned long long) s.lookups, hit_pct,
                     (unsigned long long) s.hits, (unsigned long long) s.misses,
                     (unsigned long long) s.direct_reads, (unsigned long long) s.mmap_reads,
                     (unsigned long long) s.evictions);
    }
    static bool eg_serial_on() {
        static const bool on = std::getenv("HY4_EG_SERIAL") != nullptr && std::atoi(std::getenv("HY4_EG_SERIAL")) != 0;
        return on;
    }
    int eg_crew_threads() const {
        const int hw = (int) std::thread::hardware_concurrency();
        const int want = eg_io.direct_active() ? 16 : 8;
        return std::max(4, std::min(want, hw > 0 ? hw : 8));
    }
    void engram_dump_token(int e, int t, int64_t p0) {
        if (eg_dump == nullptr) return;
        const Engram& eg = pk.eg;
        const int n = eg.ngram, cols = eg.cols(), hd = eg.head_dim;
        const size_t rb = (size_t) hd * eg_elem_bytes();
        const uint64_t* mult = eg.mult.data() + (size_t) e * n;
        const uint64_t* primes = eg.primes.data() + (size_t) e * cols;
        const uint64_t* offs = eg.offsets.data() + (size_t) e * cols;
        const uint8_t* dst = (eg_wslot ? pp.eg2 : h_eg) + (size_t) e * Tc * cols * rb;
        const float* const s_dst = eg_wslot ? pp.egs2 : h_egs;
        auto cid = [&](int tk) -> int64_t {
            return tk < 0 || tk >= eg.vocab ? -1 : (int64_t) eg.token_map[(size_t) tk];
        };
        const int64_t p = p0 + t;
        uint64_t toks[8];
        const int64_t c0 = cid(tokens[(size_t) p]);
        const bool dead = c0 < 0;
        toks[0] = (uint64_t) (dead ? eg.pad : c0);
        for (int sft = 1; sft < n; ++sft) {
            const int64_t c = p - sft < 0 ? -1 : cid(tokens[(size_t) (p - sft)]);
            toks[sft] = (uint64_t) (c < 0 ? eg.pad : c);
        }
        uint64_t rolling = toks[0] * mult[0];
        std::lock_guard<std::mutex> lk(eg_dump_mu);
        for (int oo = 1; oo < n; ++oo) {
            rolling ^= toks[oo] * mult[oo];
            for (int h = 0; h < eg.heads; ++h) {
                const int col = (oo - 1) * eg.heads + h;
                const uint64_t row = rolling % primes[col] + offs[col];
                const float sc = eg_scale != nullptr ? s_dst[((size_t) e * Tc + (size_t) t) * cols + col] : 1.0f;
                const int64_t rec[4] = {e, p, col, (int64_t) row};
                std::fwrite(rec, 8, 4, eg_dump);
                std::fwrite(&sc, 4, 1, eg_dump);
                std::fwrite(dst + ((size_t) t * cols + col) * rb, 1, rb, eg_dump);
            }
        }
    }
    void engram_scan_token(int e, int t, int64_t p0, std::vector<EgMiss>* misses, bool direct_inline) {
        const Engram& eg = pk.eg;
        const int n = eg.ngram, cols = eg.cols(), hd = eg.head_dim;
        const size_t rb = (size_t) hd * eg_elem_bytes();
        const uint64_t* mult = eg.mult.data() + (size_t) e * n;
        const uint64_t* primes = eg.primes.data() + (size_t) e * cols;
        const uint64_t* offs = eg.offsets.data() + (size_t) e * cols;
        // (HY4_PP: a pipelined chunk's lookups into its Engram set - eg_wslot 1: pp.eg2's, an odd chunk's where
        //  stage 1 holds Engram layers; 0 as before)
        uint8_t* dst = (eg_wslot ? pp.eg2 : h_eg) + (size_t) e * Tc * cols * rb;
        float* const v_dst = eg_wslot ? pp.valid2 : h_valid;
        float* const s_dst = eg_wslot ? pp.egs2 : h_egs;
        auto cid = [&](int tk) -> int64_t {
            return tk < 0 || tk >= eg.vocab ? -1 : (int64_t) eg.token_map[(size_t) tk];
        };
        const int64_t p = p0 + t;
        uint64_t toks[8];
        const int64_t c0 = cid(tokens[(size_t) p]);
        const bool dead = c0 < 0;
        toks[0] = (uint64_t) (dead ? eg.pad : c0);
        for (int sft = 1; sft < n; ++sft) {
            const int64_t c = p - sft < 0 ? -1 : cid(tokens[(size_t) (p - sft)]);
            toks[sft] = (uint64_t) (c < 0 ? eg.pad : c);
        }
        const bool do_willneed = !direct_inline && !eg_io.direct_active() && eg_willneed_on();
        uint64_t rolling = toks[0] * mult[0];
        for (int oo = 1; oo < n; ++oo) {
            rolling ^= toks[oo] * mult[oo];
            for (int h = 0; h < eg.heads; ++h) {
                const int col = (oo - 1) * eg.heads + h;
                const uint64_t row = rolling % primes[col] + offs[col];
                uint8_t* dst_row = dst + ((size_t) t * cols + col) * rb;
                float* sc_dst = eg_scale != nullptr ? (s_dst + ((size_t) e * Tc + (size_t) t) * cols + col) : nullptr;
                uint16_t sb = 0;
                if (eg_io.lookup_cached(row, dst_row, sc_dst ? &sb : nullptr)) {
                    if (sc_dst != nullptr) bf16_to_f32(&sb, 1, sc_dst);
                } else if (direct_inline) {
                    eg_io.read_miss(row, dst_row, sc_dst ? &sb : nullptr);
                    if (sc_dst != nullptr) bf16_to_f32(&sb, 1, sc_dst);
                } else {
                    if (do_willneed) eg_io.willneed(row);
                    if (misses != nullptr) misses->push_back({row, dst_row, sc_dst});
                }
            }
        }
        if (e == 0) v_dst[t] = dead ? 0.0f : 1.0f;
    }
    void engram_fill_misses(const std::vector<EgMiss>& misses, bool allow_parallel) {
        if (misses.empty()) return;
        auto do_one = [&](const EgMiss& m) {
            uint16_t sb = 0;
            eg_io.read_miss(m.row, m.dst, m.scale_dst ? &sb : nullptr);
            if (m.scale_dst != nullptr) bf16_to_f32(&sb, 1, m.scale_dst);
        };
        if (allow_parallel && eg_io.direct_active() && misses.size() >= 4 && !eg_serial_on()) {
            if (!eg_crew) eg_crew = std::make_unique<Crew>(eg_crew_threads());
            const int nt = eg_crew->size();
            eg_crew->start([&](int w) {
                for (size_t i = (size_t) w; i < misses.size(); i += (size_t) nt) do_one(misses[i]);
            });
            eg_crew->wait();
            return;
        }
        for (const EgMiss& m : misses) do_one(m);
    }
    // the Engram rows of the window's tokens for module e -> h_eg's part e; valid -> h_valid
    void engram_gather(int e, int T, int64_t p0) {
        std::vector<EgMiss> misses;
        misses.reserve((size_t) T * (size_t) pk.eg.cols());
        for (int t = 0; t < T; ++t) engram_scan_token(e, t, p0, &misses, false);
        engram_fill_misses(misses, true);
        if (eg_dump != nullptr) {
            for (int t = 0; t < T; ++t) engram_dump_token(e, t, p0);
        }
    }
    void engram_gather_all(int T, int64_t p0) {
        std::vector<EgMiss> misses;
        misses.reserve((size_t) pk.eg.modules * (size_t) T * (size_t) pk.eg.cols());
        for (int e = 0; e < pk.eg.modules; ++e)
            for (int t = 0; t < T; ++t) engram_scan_token(e, t, p0, &misses, false);
        engram_fill_misses(misses, !eg_serial_on());
        if (eg_dump != nullptr) {
            for (int e = 0; e < pk.eg.modules; ++e)
                for (int t = 0; t < T; ++t) engram_dump_token(e, t, p0);
        }
    }
    // A token window's Engram rows' pages asked for first, all of them (MADV_WILLNEED: the kernel starts their reads
    // side by side and returns), then looked up: a row whose page is not in the page cache was one read from the disk
    // after another - on an NVMe ~5 ms a window of 3 tokens once the table's pages had gone cold (a V100 + 62 GB box,
    // Hy4-Flash: a decode round's largest wait).  The same rows: the same bits.  HY4_EG_WILLNEED=0: as before
    static bool eg_willneed_on() {
        static const bool off = std::getenv("HY4_EG_WILLNEED") && std::getenv("HY4_EG_WILLNEED")[0] == '0';
        return !off;
    }
    std::unique_ptr<Crew> eg_crew;   // (the Engram lookups' threads)
    // A token window's Engram rows with tensor parallel: looked up on a thread of their own while the members queue
    // their layers - a row is a random page of the table, a page fault at its first touch (the table is not mapped in
    // ahead: HY4_EG_POPULATE), about a millisecond a window that would hold up every GPU - module by module, each
    // member waiting at an Engram layer for that module's rows alone (the first: layer 1's, a token's 16 rows).
    // eg_ready: (window << 8) | the modules looked up so far.  HY4_EG_ASYNC=0: before the window, in line
    const bool eg_async = !(std::getenv("HY4_EG_ASYNC") && std::atoi(std::getenv("HY4_EG_ASYNC")) == 0);
    std::unique_ptr<Crew> eg_bg;
    std::unique_ptr<Crew> hyb_crew;
    std::atomic<unsigned> eg_ready{0}, eg_win{0};
    bool eg_wait = false;

    // (r0: the rows' start in the window - a staggered half)
    bool engram(Layer& l, Gpu& gp, int T, std::string& err, int r0 = 0) {
        gp.hc_part_ready = false;
        const Engram& eg = pk.eg;
        const int cols = eg.cols(), hd = eg.head_dim, E = g.n_embd;
        cudaStream_t s = gp.s;
        if (eg_wait && !t_tp_cap) {   // (a token window's rows of this module: from the lookup thread - window_tp)
            const unsigned w = eg_win.load(std::memory_order_acquire);
            for (long spin = 0;; ++spin) {
                const unsigned v = eg_ready.load(std::memory_order_acquire);
                if ((v >> 8) == w && (int) (v & 0xffu) > l.eg) break;
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
                if ((spin & 0xffff) == 0xffff && tp_abort.load()) {
                    err = "stopped";
                    return false;
                }
            }
        }
        // (early: on the side stream, behind the layer before's FFN partial - eg_early; se: the rows' stream)
        const bool early = gp.eg_armed == l.il && r0 == 0 && eg_early(l, gp, T);
        gp.eg_armed = -1;
        Gpu ge = gp;
        if (early) {
            ge.s = gp.s4;
            ge.xq = gp.xq4;
            ge.xd = gp.xd4;
            CK(cudaStreamWaitEvent(gp.s4, gp.evg, 0));
        }
        const cudaStream_t se = ge.s;
        // (HY4_PP: the calling stage's chunk's Engram set - pp.eg2's for shost().eg_slot 1; else as before)
        const bool e2 = shost().eg_slot != 0;
        const size_t eb = eg_elem_bytes();
        const uint8_t* const r_eg = e2 ? pp.eg2 : h_eg;
        const float* const r_valid = e2 ? pp.valid2 : h_valid;
        const float* const r_egs = e2 ? pp.egs2 : h_egs;
        const float eps = eg_eps;
        if (t_tp_cap && eg_wait && tp_eg_flag && gp.vbase) {
            const unsigned* ef = tp_eg_flag + (size_t) l.eg * kLine;
            k::wait_pull_bytes(ef, 0u, gp.eg_rows, r_eg + ((size_t) l.eg * Tc + (size_t) r0) * cols * hd * eb,
                               (size_t) T * cols * hd * eb, se, gp.vbase + 1);
            k::wait_pull_bytes(ef, 0u, (uint8_t*) gp.eg_valid, (const uint8_t*) (r_valid + r0), sizeof(float) * T, se,
                               gp.vbase + 1);
            if (eg_scale != nullptr)
                k::wait_pull_bytes(ef, 0u, (uint8_t*) gp.eg_sc,
                                   (const uint8_t*) (r_egs + ((size_t) l.eg * Tc + (size_t) r0) * cols),
                                   sizeof(float) * T * cols, se, gp.vbase + 1);
        } else {
            CK(cudaMemcpyAsync(gp.eg_rows, r_eg + ((size_t) l.eg * Tc + (size_t) r0) * cols * hd * eb,
                               (size_t) T * cols * hd * eb, cudaMemcpyHostToDevice, se));
            CK(cudaMemcpyAsync(gp.eg_valid, r_valid + r0, sizeof(float) * T, cudaMemcpyHostToDevice, se));
            if (eg_scale != nullptr)
                CK(cudaMemcpyAsync(gp.eg_sc, r_egs + ((size_t) l.eg * Tc + (size_t) r0) * cols, sizeof(float) * T * cols,
                                   cudaMemcpyHostToDevice, se));
        }
        k::engram_rows(gp.eg_rows, gp.eg_valid, T, cols, hd, l.eg_lookup, eps, gp.eg_r, se, eg_scale ? gp.eg_sc : nullptr,
                       eb == 2);
        dbg("engram_rows_normed", l.il, gp, gp.eg_r, T, (size_t) cols * hd);
        if (!mm(ge, l.eg_kv, gp.eg_r, (size_t) cols * hd, T, gp.eg_kvo, (size_t) (g.hc + 1) * E)) {
            err = "engram_kv: a GEMV the kernels do not take";
            return false;
        }
        if (early) {
            CK(cudaEventRecord(gp.eve, gp.s4));
            pf_attn_of(l, gp, T, gp.eve);          // (the layer's attention matrices: read ahead behind the GEMV)
            CK(cudaStreamWaitEvent(s, gp.eve, 0));   // (the mix: after it)
        }
        dbg("engram_kv(no bias)", l.il, gp, gp.eg_kvo, T, (size_t) (g.hc + 1) * E);
        k::engram_mix(gp.x, gp.eg_kvo, l.eg_kv_b, T, g.hc, E, l.eg_gate, l.eg_gamma, l.eg_hcs, gp.eg_valid, eps, s);
        dbg("engram_out", l.il, gp, gp.x, T, (size_t) g.hc * E);
        return true;
    }

    // The MTP block over T tokens at positions p0 .. (on the head GPU, gp.pos holding them): each token's embedding
    // beside the state a position before it (mtp_hin's rows) -> eh_proj -> its attention and FFN (plain residuals) ->
    // shared_head_norm -> mtp_out; want > 0: the last `want` rows' logits in hg.logits.  Its caches take the positions.
    // (no_head: the wanted rows' states only - their logits are draft_top_tp's)
    bool mtp_forward(const int* ids, int T, int64_t p0, int want, std::string& err, const Mat* head = nullptr,
                     Gpu* on = nullptr, bool no_head = false, int emb_off = 0) {
        Gpu& hg = on ? *on : G[(size_t) head_gpu];
        const int E = g.n_embd;
        const int A = ta();
        if (T > A && want == 0 && !mtp_full && !dump && !inject) {
            for (int r0 = 0; r0 < T; r0 += A) {
                const int ts = std::min(A, T - r0);
                Gpu gs = hg;
                gs.pos = hg.pos + r0;
                float* const saved_hin = mtp_hin;
                mtp_hin = saved_hin + (size_t) r0 * E;
                const bool ok_sub = mtp_forward(ids + r0, ts, p0 + r0, 0, err, head, &gs, no_head, emb_off + r0);
                mtp_hin = saved_hin;
                if (!ok_sub) return false;
            }
            return true;
        }
        cudaStream_t s = hg.s;
        if (emb_pending) {   // (h_emb free: the queued pass's copy of it done - once, after such a pass)
            CK(cudaEventSynchronize(ev_emb));
            emb_pending = false;
        }
        float* const emb_h = h_emb + (size_t) emb_off * E;
        for (int t = 0; t < T; ++t) {   // (the embeddings, host-dequantised as the trunk's)
            if (ids[t] < 0 || ids[t] >= g.n_vocab) {
                err = "the MTP block: token id " + std::to_string(ids[t]) + " outside the vocabulary";
                return false;
            }
            const uint8_t* row = tok_embd + (size_t) ids[t] * tok_ld;
            tok_row(tok_type, row, E, emb_h + (size_t) t * E);
        }
        if (!imgs.empty()) image_rows(p0, T, emb_h);   // (a picture's image tokens: its rows, as the trunk's)
        CK(cudaMemcpyAsync(mtp_cur, emb_h, sizeof(float) * T * E, cudaMemcpyHostToDevice, s));
        if (on == &hm) {
            CK(cudaEventRecord(ev_emb, s));
            emb_pending = true;
        }
        k::rmsnorm(mtp_cur, E, T, E, M.enorm, g.eps, mtp_in, 2 * (size_t) E, s);
        k::rmsnorm(mtp_hin, E, T, E, M.hnorm, g.eps, mtp_in + E, 2 * (size_t) E, s);
        if (!mm(hg, M.eh_proj, mtp_in, 2 * (size_t) E, T, mtp_cur, E)) {
            err = "MTP eh_proj: a GEMV the kernels do not take";
            return false;
        }
        k::rmsnorm(mtp_cur, E, T, E, M.attn_norm, g.eps, hg.xa, E, s);
        // (the rows before the wanted ones are there for the block's caches - its attention's rows by position: their
        //  FFN, the experts of every such token, would be read for nothing; a pass with no row wanted - a prompt
        //  chunk's - ends at the caches.  HY4_MTP_FULL=1: every row through the whole block, as before)
        const bool trim = !mtp_full && !dump && !inject;
        if (trim && want == 0) return attn_core(M, hg, T, p0, err, -1, 0, true);
        if (!attn_core(M, hg, T, p0, err)) return false;
        k::rmsnorm(hg.y, E, T, E, M.post_attn, g.eps, hg.y, E, s);
        k::add(mtp_cur, hg.y, (size_t) T * E, s);
        const int f0 = trim && T <= W ? T - want : 0, Tf = T - f0;   // (the FFN's rows: [f0, T))
        float* cf = mtp_cur + (size_t) f0 * E;
        k::rmsnorm(cf, E, Tf, E, M.ffn_norm, g.eps, hg.xf, E, s);
        if (!ffn_core(M, hg, Tf, err)) return false;
        k::rmsnorm(hg.y, E, Tf, E, M.post_ffn, g.eps, hg.y, E, s);
        k::add(cf, hg.y, (size_t) Tf * E, s);
        k::rmsnorm(cf, E, Tf, E, M.head_norm, g.eps, mtp_out + (size_t) f0 * E, E, s);
        if (want > 0 && !no_head &&
            !mm(hg, head ? *head : out, mtp_out + (size_t) (T - want) * E, E, want, hg.logits, g.n_vocab)) {
            err = "MTP head: a GEMV the kernels do not take";
            return false;
        }
        return true;
    }

    // Up to n drafts after `tok` at position pos (the caches hold every position before it): each MTP step's top token
    // and its probability, the first from the trunk's state at pos - 1 (the ring's), the next from the step before's
    // state; stops after a draft below `floor`.  The MTP cache's rows at pos .. are rewritten by the next forward.
    // HY4_MTP_EAGER=1: every window's MTP rows at its end, as before (the drafts' first step alone)
    const bool mtp_eager = std::getenv("HY4_MTP_EAGER") != nullptr;
    // (the token path's second stream: HY4_IX_FORK / HY4_ATTN_FORK =0 off, =1 on; unset: fork_wanted's pick by the GPU)
    static int env_tri(const char* n) {
        const char* e = std::getenv(n);
        return e == nullptr || *e == 0 ? -1 : std::atoi(e) != 0 ? 1 : 0;
    }
    const int ix_fork = env_tri("HY4_IX_FORK");
    const int attn_fork = env_tri("HY4_ATTN_FORK");
    // Whether a GPU's token windows take the second stream (set: as set).  Its joins cost a few microseconds each, the
    // chains it overlaps are short kernels: measured slower on Volta (three V100s, tensor parallel, a token a window:
    // -17%), so off there; on the newer GPUs it was measured on, on.  The same sums either way.
    static bool fork_wanted(int dev, int set) {
        if (set >= 0) return set == 1;
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
#if defined(MAYA_USE_HIP) && defined(_WIN32)
        return false;   // (Windows' HIP submits queued work only at a host wait: no second stream there untested)
#elif defined(MAYA_USE_HIP)
        return true;
#else
        return p.major >= 8;
#endif
    }
    const bool mtp_full = std::getenv("HY4_MTP_FULL") != nullptr;
    // the last draft's first step: its token and position - the MTP cache's row there is the model's (the trunk's state
    // before it, that token), so a window that starts with them leaves it
    int64_t mtp_apos = -1;
    int mtp_atok = -1;
    const bool dprof = std::getenv("HY4_DRAFT_PROF") != nullptr;
    double dp_q[2] = {0, 0}, dp_all[2] = {0, 0}, dp_t0 = 0;
    long dp_n[2] = {0, 0}, dp_rows = 0;
    void draft_report() const {
        if (!dprof || dp_n[0] == 0) return;
        std::fprintf(stderr, "HY4_DRAFT_PROF first steps: %ld, %.1f rows each, %.3f ms (%.3f ms of launches); later steps: "
                     "%ld, %.3f ms each (%.3f ms of launches)\n", dp_n[0], (double) dp_rows / dp_n[0],
                     1e3 * dp_all[0] / dp_n[0], 1e3 * dp_q[0] / dp_n[0], dp_n[1], dp_n[1] ? 1e3 * dp_all[1] / dp_n[1] : 0.0,
                     dp_n[1] ? 1e3 * dp_q[1] / dp_n[1] : 0.0);
    }
    // the rows an MTP pass on the head's GPU may take: its buffers' carve - Tc as loaded; with HY4_LEND (and
    // HY4_LEND_MTP) the decode carve's W between prompts, a short prompt's own rows during it
    int mtp_rows() const {
        const size_t c = G[(size_t) head_gpu].cT;
        return c > 0 && c < (size_t) Tc ? (int) c : Tc;
    }
    // the MTP rows [mtp_done, upto) from the ring's states (a prompt chunk after token windows that left theirs)
    bool mtp_catch_up(int64_t upto, std::string& err) {
        Gpu& hg = G[(size_t) head_gpu];
        mtp_settle();
        int64_t c0 = mtp_done;
        if (c0 < upto - (int64_t) ring + 1) c0 = std::max<int64_t>(0, upto - (int64_t) ring + 1);
        c0 = std::max<int64_t>(c0, std::min<int64_t>(upto, ring_lo + 1));   // (... or written over before a rewind)
        const size_t rb = sizeof(float) * g.n_embd;
        // (HY4_PP: a pipelined forward's head - pp_hpos its chunk's positions - writes its own pinned rows, pp.cpos:
        //  stage 1 may still read h_pos's slot; else h_pos itself, kept aside, as before)
        int* const cpos = pp_hpos ? pp.cpos : h_pos;
        std::vector<int> pos_save;
        if (!pp_hpos) pos_save.assign(h_pos, h_pos + 3 * Tc);
        const int step = std::min(ta(), mtp_rows());
        for (int64_t a = c0; a < upto; a += step) {
            const int nT = (int) std::min<int64_t>(upto - a, step);
            for (int t = 0; t < nT; ++t) cpos[t] = (int) (a + t);
            CK(cudaMemcpyAsync(hg.pos, cpos, sizeof(int) * nT, cudaMemcpyHostToDevice, hg.s));
            for (int t = 0; t < nT; ) {
                const int64_t q = a + t;
                if (q == 0) {
                    CK(cudaMemsetAsync(mtp_hin, 0, rb, hg.s));
                    ++t;
                    continue;
                }
                const int64_t r0 = (q - 1) % ring;
                const int run = (int) std::min<int64_t>(nT - t, ring - r0);
                CK(cudaMemcpyAsync(mtp_hin + (size_t) t * g.n_embd, hring + (size_t) r0 * g.n_embd, rb * run,
                                   cudaMemcpyDeviceToDevice, hg.s));
                t += run;
            }
            if (!mtp_forward(tokens.data() + a, nT, a, 0, err)) return false;
            CK(cudaStreamSynchronize(hg.s));   // (h_pos is the window's again below)
        }
        if (!pp_hpos) std::copy(pos_save.begin(), pos_save.end(), h_pos);
        CK(cudaMemcpyAsync(hg.pos, pp_hpos ? pp_hpos : h_pos, sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, hg.s));
        mtp_done = upto;
        return true;
    }
    // A draft step's top token and its probability with the drafts' head over the members (draft_tp): the step's
    // state hrow (on the head's GPU) to the host, every member's rows' top value / index / sum from there, the head's
    // GPU's own rows' beside them -> r[0] the token (as bits), r[1] its probability
    bool draft_top_tp(const float* hrow, float* r, std::string& err) {
        Gpu& hg = G[(size_t) head_gpu];
        const int E = g.n_embd, N = tp;
        const unsigned v = ++tp_dseq;
        k::publish(hrow, tp_dh, (size_t) E, dh_cnt, tp_fdh, v, hg.s);
        std::vector<char> bad((size_t) crew->size(), 0);
        crew->start([&, v](int m) {
            if (m >= N) return;
            Gpu& gp = G[(size_t) mem[(size_t) m]];
            if (cudaSetDevice(gp.dev) != cudaSuccess) {
                bad[(size_t) m] = 1;
                return;
            }
            k::wait_pull(tp_fdh, v, gp.hcur, tp_dh, (size_t) E, gp.s);
            if (!mm(gp, draft_m[(size_t) m], gp.hcur, E, 1, gp.logits, (size_t) head_rows)) {
                bad[(size_t) m] = 1;
                return;
            }
            k::top1_part(gp.logits, head_rows, d_res[(size_t) m], gp.s);
            k::publish(d_res[(size_t) m], tp_dr + (size_t) m * 16, 4, tp_cnt[(size_t) m], tp_fdr + (size_t) m * kLine, v,
                       gp.s);
        });
        const int r0 = N * head_rows, nr = g.n_vocab - r0;
        // (the head on member 0's GPU: that member's rows are in the same logits buffer, queued on the same stream from
        //  its own thread in any order with these - the head's own rows go past them, at r0, so neither reads the
        //  other's: the same draft every run)
        float* own_lg = hg.logits + (head_member() ? (size_t) r0 : 0);
        bool ok = mm(hg, out_draft_own, hrow, E, 1, own_lg, (size_t) nr);
        k::top1_part(own_lg, nr, mtp_top, hg.s);
        float own[4] = {0, 0, 0, 0};
        CK(cudaMemcpyAsync(own, mtp_top, sizeof own, cudaMemcpyDeviceToHost, hg.s));
        CK(cudaStreamSynchronize(hg.s));
        crew->wait();
        for (char b : bad) ok = ok && !b;
        const double t0 = now_s();
        for (int j = 0; j < N && ok; ++j) {
            const volatile unsigned* f = tp_fdr + (size_t) j * kLine;
            for (long spin = 0; (int) (*f - v) < 0; ++spin) {
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
                if ((spin & 0xffff) == 0xffff && (k::errors() || k::wait_timeouts() || now_s() - t0 > 60.0)) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) {
            *(volatile unsigned*) tp_fdh = v;   // (a member still waiting: let go)
            err = "the drafts' head: a member's rows did not come (a kernel failed, or a GPU stalled)";
            tp_broken = true;
            return false;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        float M = own[0];
        int I, ib;
        std::memcpy(&ib, &own[1], 4);
        I = ib + r0;
        for (int j = 0; j < N; ++j) {
            const float mj = tp_dr[(size_t) j * 16];
            std::memcpy(&ib, &tp_dr[(size_t) j * 16 + 1], 4);
            const int ij = ib + j * head_rows;
            if (mj > M || (mj == M && ij < I)) {
                M = mj;
                I = ij;
            }
        }
        double S = own[0] > -INFINITY ? (double) own[2] * std::exp((double) own[0] - (double) M) : 0.0;
        for (int j = 0; j < N; ++j) {
            const float mj = tp_dr[(size_t) j * 16];
            if (mj > -INFINITY) S += (double) tp_dr[(size_t) j * 16 + 2] * std::exp((double) mj - (double) M);
        }
        std::memcpy(&r[0], &I, 4);
        r[1] = S > 0.0 ? (float) (1.0 / S) : 0.0f;
        return true;
    }
    // (base >= 0: the drafts after the first `base` are made only while every draft so far has at least `sure` - a
    //  longer window pays when the drafts in it are nearly certain, and costs when they are not)
    // A draft step's top token: none when every logit is NaN - top1's sentinel 0x7fffffff (#1084: the next step read
    // that token's embedding row far outside the table and the engine died in the warm-up).  The draft stops there;
    // said once, the rest counted.
    bool draft_id_ok(int id) {
        if (id >= 0 && id < g.n_vocab) return true;
        if (n_bad_drafts++ == 0)
            std::fprintf(stderr, "maya-hy4: WARN a draft step's logits were not finite (no top token): the draft stopped "
                                 "there (the next ones counted, not shown)\n");
        return false;
    }
    bool draft(int tok, int64_t pos, int n, float floor, std::vector<int>& d, std::vector<float>& conf,
               std::string& err, int base = -1, float sure = 0.0f) {
        d.clear();
        conf.clear();
        if (!M.mtp || n <= 0) return true;
        if (pos + n >= o.max_ctx) n = (int) std::max<int64_t>(0, o.max_ctx - pos - 1);
        Gpu& hg = G[(size_t) head_gpu];
        CK(cudaSetDevice(hg.dev));
        mtp_settle();
        if (!mtp_err.empty()) {
            err = "the MTP block's pass: " + mtp_err;
            return false;
        }
        if (dprof) dp_t0 = now_s();
        const size_t rb = sizeof(float) * g.n_embd;
        // the first step: the rows the cache lacks (the positions since mtp_done, the trunk's states before them - those
        // still in the ring) and the new token's, one MTP forward (chunks of Tc), the last row's logits the draft's
        int64_t c0 = std::min(mtp_done, pos);
        if (c0 < pos - (int64_t) ring + 1) c0 = std::max<int64_t>(0, pos - (int64_t) ring + 1);   // (older: gone)
        c0 = std::max<int64_t>(c0, std::min<int64_t>(pos, ring_lo + 1));   // (... or written over before a rewind)
        std::vector<int> rows;
        for (int64_t q = c0; q < pos; ++q) rows.push_back(tokens[(size_t) q]);
        rows.push_back(tok);
        const size_t step = (size_t) std::min(ta(), mtp_rows());
        for (size_t a = 0; a < rows.size(); a += step) {
            const int nT = (int) std::min(rows.size() - a, step);
            const int64_t q0 = c0 + (int64_t) a;
            for (int t = 0; t < nT; ++t) h_pos[t] = (int) (q0 + t);
            CK(cudaMemcpyAsync(hg.pos, h_pos, sizeof(int) * nT, cudaMemcpyHostToDevice, hg.s));
            for (int t = 0; t < nT; ) {   // (the trunk's state a position before each row: the ring's, in runs)
                const int64_t q = q0 + t;
                if (q == 0) {
                    CK(cudaMemsetAsync(mtp_hin, 0, rb, hg.s));
                    ++t;
                    continue;
                }
                const int64_t r0 = (q - 1) % ring;
                const int run = (int) std::min<int64_t>(nT - t, ring - r0);
                CK(cudaMemcpyAsync(mtp_hin + (size_t) t * g.n_embd, hring + (size_t) r0 * g.n_embd, rb * run,
                                   cudaMemcpyDeviceToDevice, hg.s));
                t += run;
            }
            const bool last = a + (size_t) nT == rows.size();
            if (!mtp_forward(rows.data() + a, nT, q0, last ? 1 : 0, err, &out_draft, nullptr, draft_tp)) return false;
        }
        mtp_done = pos + 1;
        mtp_apos = pos;
        mtp_atok = tok;
        int cur = tok;
        double tq = dprof ? now_s() : 0.0;   // (HY4_DRAFT_PROF: a step's launches, then to its token on the host)
        if (dprof) {
            dp_q[0] += tq - dp_t0;
            dp_rows += (long) rows.size();
        }
        for (int i = 0; i < n; ++i) {
            if (i > 0) {
                if (dprof) tq = now_s();
                h_pos[0] = (int) (pos + i);
                CK(cudaMemcpyAsync(hg.pos, h_pos, sizeof(int), cudaMemcpyHostToDevice, hg.s));
                if (!mtp_forward(&cur, 1, pos + i, 1, err, &out_draft, nullptr, draft_tp)) return false;
                if (dprof) dp_q[1] += now_s() - tq;
            }
            float r[2];
            if (draft_tp) {
                const int row = i == 0 ? (int) ((rows.size() - 1) % step) : 0;
                if (!draft_top_tp(mtp_out + (size_t) row * g.n_embd, r, err)) return false;
            } else {
                k::top1(hg.logits, g.n_vocab, mtp_top, hg.s);
                CK(cudaMemcpyAsync(r, mtp_top, sizeof r, cudaMemcpyDeviceToHost, hg.s));
                CK(cudaStreamSynchronize(hg.s));
            }
            if (dprof) {
                const double te = now_s();
                dp_all[i > 0 ? 1 : 0] += te - (i > 0 ? tq : dp_t0);
                ++dp_n[i > 0 ? 1 : 0];
            }
            int id;
            std::memcpy(&id, &r[0], 4);
            if (!draft_id_ok(id)) break;
            if (base >= 0 && i >= base && r[1] < sure) break;   // (a draft beyond `base`: taken only when it is sure too)
            d.push_back(id);
            conf.push_back(r[1]);
            if (r[1] < floor || i + 1 == n) break;
            if (base >= 0 && i + 1 >= base && *std::min_element(conf.begin(), conf.end()) < sure) break;
            cur = id;
            const int last_row = i == 0 ? (int) ((rows.size() - 1) % step) : 0;   // (the first step's last row)
            CK(cudaMemcpyAsync(mtp_hin, mtp_out + (size_t) last_row * g.n_embd, rb, cudaMemcpyDeviceToDevice, hg.s));
        }
        if (k::errors()) {
            err = "a kernel failed (above)";
            return false;
        }
        return true;
    }

    // ------------------------------------------------------------ the DFly2 / DFly2.1 drafter
    // A trunk layer's picks kept for the drafter (slot i; gp.keys / gp.knk hold the window's): a token window's rows, a
    // prompt chunk's last row (under TP, member 0 alone)
    bool dfly_snap(int i, Gpu& gp, int T, int64_t p0, std::string& err, int tpm = -1) {
        if (tp > 1 && tpm != 0) return true;
        const size_t maxk = (size_t) g.ix_top_k + g.ix_kpool;
        const int r0 = T <= W ? 0 : T - 1, nr = T <= W ? T : 1;
        if (df.tp_shadow) {
            int *sk = df.h_snap + (size_t) i * W * maxk, *sn = df.h_snap_nk + (size_t) i * W;
            CK(cudaMemcpyAsync(sk, gp.keys + (size_t) r0 * maxk, sizeof(int) * nr * maxk, cudaMemcpyDeviceToHost, gp.s));
            CK(cudaMemcpyAsync(sn, gp.knk + r0, sizeof(int) * nr, cudaMemcpyDeviceToHost, gp.s));
            df.tp_snap_nr = nr;
        } else {
            int *sk = df.snap + (size_t) i * W * maxk, *sn = df.snap_nk + (size_t) i * W;
            CK(cudaMemcpyAsync(sk, gp.keys + (size_t) r0 * maxk, sizeof(int) * nr * maxk, cudaMemcpyDeviceToDevice, gp.s));
            CK(cudaMemcpyAsync(sn, gp.knk + r0, sizeof(int) * nr, cudaMemcpyDeviceToDevice, gp.s));
        }
        df.snap_p0 = p0 + r0;
        df.snap_T = nr;
        return true;
    }
    bool dfly_load(std::string& err) {
        VPart vpart(kVDrafter);
        if (spill()) {   // (a spilled host tier maps positions through hidx; the ext layers do not, so off)
            info.push_back("INFO the DFly2 drafter is off with KV spill (it reads the trunk's cache rows by position, "
                           "not through the spill map): decoding without drafts");
            return true;
        }
        Gpu& hg = G[(size_t) head_gpu];
        CK(cudaSetDevice(hg.dev));
        const size_t used0 = hg.used;
        const int E = g.n_embd, KL = g.kv_lora, KR = g.kv_row(), nope = g.nope(), km = g.k_mla, vm = g.v_mla;
        const size_t maxk = (size_t) g.ix_top_k + g.ix_kpool;
        df.n = (int) pk.num("dfly_layers");
        df.H = (int) pk.num("dfly_heads");
        df.mask = (int) pk.num("dfly_mask", -1);
        df.ff = (int) pk.num("dfly_ff");
        df.tgt = pk.ints("dfly_targets");
        df.fuse012 = pk.str("dfly_fusion") == "fuse012";
        df.lc = pk.num("dfly_lc") > 0;
        df.lc_rank = (int) pk.num("dfly_lc_rank");
        df.lc_slots = (int) pk.num("dfly_lc_slots");
        df.sample_from_anchor = pk.num("dfly_sample_from_anchor") > 0;
        df.own_lm_head = pk.num("dfly_own_lm_head") > 0;
        df.conf_head = pk.num("dfly_conf_head") > 0;
        df.conf_with_lc = pk.num("dfly_conf_with_lc") > 0;
        int max_tok = df.sample_from_anchor ? W : W - 1;
        if (df.lc && df.lc_slots > 0) max_tok = std::min(max_tok, df.lc_slots);
        df.n_def = std::max(1, std::min(max_tok, (int) pk.num("dfly_tokens", 5)));
        if (df.n < 1) {
            err = "--dfly2: this pack has no DFly2 drafter (the drafter's file - a GGUF of general.type drafter - beside "
                  "the model's, then tools/hy4/pack_gguf.py again)";
            return false;
        }
        const size_t sff = (size_t) (hg.sFF ? hg.sFF : g.n_ff);
        const size_t qk = std::max({(size_t) hg.sH * vm, sff, (size_t) hg.sH * KL, (size_t) g.q_lora, (size_t) E});
        if ((int) df.tgt.size() != df.n || df.H < 1 || df.H > hg.sH || df.mask < 0 || df.mask >= g.n_vocab ||
            df.ff < 256 || df.ff % 256 || (size_t) df.ff > qk || (size_t) 2 * E > qk ||
            (df.lc && (df.lc_rank < 32 || df.lc_rank % 32))) {
            err = "--dfly2: a drafter geometry maya-hy4 does not run (the pack's dfly_* lines)";
            return false;
        }
        // (a layout the drafter does not run in yet: no drafts, said so - the model itself is unchanged)
        std::string why;
        for (int i = 0; i < df.n; ++i) {
            const int il = df.tgt[(size_t) i];
            const Layer& tl = tp > 1 ? TL[0][(size_t) il] : L[(size_t) il];
            if (il < 0 || il >= g.n_layer || !tl.ix || tl.ring != 0 || df.slot(il) != i) {
                err = "--dfly2: the drafter reads layer " + std::to_string(il) + ", which is no indexed layer of this model";
                return false;
            }
            if (tp <= 1 && why.empty() && L[(size_t) il].gpu != head_gpu)
                why = "layer " + std::to_string(il) + " on GPU " + std::to_string(G[(size_t) L[(size_t) il].gpu].dev) +
                      ", the head on GPU " + std::to_string(hg.dev);
        }
        if (!why.empty()) {
            info.push_back("INFO the DFly2 drafter runs with the layers it reads (" + pk.str("dfly_targets") +
                           ") and the head on one GPU (here: " + why + "): decoding without drafts");
            return true;
        }
        df.tp_shadow = tp > 1 && !head_member();
        const std::string top = "model.dfly_layers.";
        const char* bf_env = std::getenv("HY4_DFLY_BF16");
        const bool keep_bf16 = bf_env && std::atoi(bf_env) != 0;
        t_round_bf16 = !keep_bf16;   // (a BF16 drafter: its matrices rounded to Q8_0, as the MTP block's; HY4_DFLY_BF16=1 keeps BF16)
        struct Unround {
            ~Unround() { t_round_bf16 = false; }
        } unround;
        df.L.resize((size_t) df.n);
        for (int i = 0; i < df.n; ++i) {
            Layer& l = df.L[(size_t) i];
            const Layer& tl = tp > 1 ? TL[0][(size_t) df.tgt[(size_t) i]] : L[(size_t) df.tgt[(size_t) i]];
            const std::string p = top + std::to_string(i) + ".", a = p + "self_attn.";
            l.il = g.n_layer + 1 + i;
            l.gpu = head_gpu;
            l.H = df.H;
            l.ext = l.dense = true;
            l.base = tl.base;   // (its trunk layer's RoPE: its rows sit in that cache)
            if (df.tp_shadow) {
                if (!hg.alloc(l.kv, (size_t) o.max_ctx * kv_rb() / 2, err)) return false;
                l.ring = 0;
            } else {
                l.kv = tl.kv; l.ring = tl.ring;
                // (tiered: the ext layer reads its trunk's VRAM ring + pinned host rows.  A single conversation never
                //  enters apply_state/ext_rebind, so bind these here as well as there.)
                l.res = tl.res; l.tag = tl.tag; l.hrows = tl.hrows; l.hi = tl.hi;
            }
            if (!f32(hg, p + "input_layernorm.weight", l.attn_norm, err, E) ||
                !f32(hg, p + "post_attention_layernorm.weight", l.ffn_norm, err, E) ||
                !f32(hg, a + "post_proj_norm.weight", l.post_attn, err, E) ||
                !f32(hg, a + "q_a_layernorm.weight", l.q_a_norm, err, g.q_lora) ||
                !f32(hg, a + "kv_a_layernorm.weight", l.kv_a_norm, err, KL) ||
                !f32(hg, a + "learnable_sink_param", l.sinks, err, df.H) ||
                !mat(hg, a + "q_a_proj.weight", l.q_a, err, E, g.q_lora) ||
                !mat(hg, a + "q_b_proj.weight", l.q_b, err, g.q_lora, df.H * km) ||
                !mat(hg, a + "kv_a_proj_with_mqa.weight", l.kv_a, err, E, KR) ||
                !mat(hg, a + "linear_gate.weight", l.gate, err, E, df.H * vm) ||
                !mat(hg, a + "o_proj.weight", l.wo, err, df.H * vm, E) ||
                !mat(hg, p + "mlp.gate_proj.weight", l.ffn_gate, err, E, df.ff) ||
                !mat(hg, p + "mlp.up_proj.weight", l.ffn_up, err, E, df.ff) ||
                !mat(hg, p + "mlp.down_proj.weight", l.ffn_down, err, df.ff, E))
                return false;
            // kv_b_proj [H (nope + v)][kv_lora]: a head's value rows as they are (v_b), its key rows transposed into
            // the engine's k_b form [kv_lora][nope] (a query's nope part into the latent space) and rounded to Q8_0
            const Tensor* t = need(a + "kv_b_proj.weight", err);
            if (!t) return false;
            const int type = type_id(t->type);
            const size_t ld = row_bytes(type, KL);
            if (!tok_type_ok(type) || type == kF32 || type == kF16 || ld == 0 || t->n(0) != KL ||
                t->n(1) != (int64_t) df.H * (nope + vm) || ld * (size_t) t->n(1) != t->bytes || nope % 32) {
                err = a + "kv_b_proj.weight: " + t->type + ", not a shape or type maya-hy4 reads there";
                return false;
            }
            const uint8_t* src = pk.data(*t);
            const bool bf = type == kBF16 && !keep_bf16;
            const size_t vld = bf ? row_bytes(8, KL) : ld;
            std::vector<uint8_t> hv((size_t) df.H * vm * vld), hk((size_t) df.H * KL * row_bytes(8, nope));
            std::vector<float> kf((size_t) nope * KL), tf((size_t) df.H * KL * nope);
            const int q8_nt = load_nt(16);
            for (int h = 0; h < df.H; ++h) {
                const uint8_t* v0 = src + dfly_kvb_v_row(h, 0, nope, vm) * ld;
                if (bf) bf16_to_q8_0((const uint16_t*) v0, (size_t) vm, KL, hv.data() + (size_t) h * vm * vld, q8_nt);
                else std::memcpy(hv.data() + (size_t) h * vm * vld, v0, (size_t) vm * ld);
                for (int r = 0; r < nope; ++r) tok_row(type, src + dfly_kvb_k_row(h, r, nope, vm) * ld, KL, kf.data() + (size_t) r * KL);
                dfly_k_b(kf.data(), nope, KL, tf.data() + (size_t) h * KL * nope);
            }
            bf16_to_q8_0(nullptr, (size_t) df.H * KL, nope, hk.data(), q8_nt, tf.data());
            uint8_t *dv = nullptr, *dk = nullptr;
            if (!hg.alloc(dv, hv.size(), err) || !hg.alloc(dk, hk.size(), err)) return false;
            CK(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice));
            l.v_b.w = dv, l.v_b.type = bf ? 8 : type, l.v_b.k = KL, l.v_b.n = vm, l.v_b.batch = df.H, l.v_b.ld = vld;
            l.k_b.w = dk, l.k_b.type = 8, l.k_b.k = nope, l.k_b.n = KL, l.k_b.batch = df.H, l.k_b.ld = row_bytes(8, nope);
            for (const Mat* m : {&l.q_a, &l.q_b, &l.kv_a, &l.v_b, &l.wo, &l.gate, &l.ffn_gate, &l.ffn_up, &l.ffn_down})
                if (m->type != kBF16 && !iq::mv_supported(m->type)) {
                    err = p + ": a matrix type the drafter's kernels do not take (ggml's block types, or BF16)";
                    return false;
                }
        }
        if (!f32(hg, top + "mtp_fusion.enorm.weight", df.enorm, err, E) ||
            !f32(hg, top + "mtp_fusion.hnorm.weight", df.hnorm, err, E) ||
            !f32(hg, top + "mtp_fusion.gate", df.fgate, err, E) ||
            (df.fuse012 && (!f32(hg, top + "mtp_fusion.gate1", df.fgate1, err, E) ||
                            !f32(hg, top + "mtp_fusion.gate2", df.fgate2, err, E))) ||
            !f32(hg, top + "final_norm.weight", df.fin_norm, err, E) ||
            !mat(hg, top + "mtp_fusion.eh_proj.weight", df.eh_proj, err, 2 * E, E))
            return false;
        if (df.lc) {
            if (!f32(hg, top + "logit_correction.hidden_norm.weight", df.c_hnorm, err, E) ||
                !f32(hg, top + "logit_correction.embed_norm.weight", df.c_enorm, err, E) ||
                !mat(hg, top + "logit_correction.gate_proj.weight", df.c_gate, err, 2 * E) ||
                !mat(hg, top + "logit_correction.up_proj.weight", df.c_up, err, 2 * E, df.c_gate.n) ||
                !mat(hg, top + "logit_correction.down_proj.weight", df.c_down, err, df.c_gate.n, df.lc_rank) ||
                !mat(hg, top + "logit_correction.out_proj.weight", df.c_out, err, df.lc_rank, g.n_vocab))
                return false;
            if (df.lc_slots > 0) {
                const Tensor* st = need(top + "logit_correction.slot_scale", err);
                if (!st || st->type != "F32" || (int) (st->bytes / 4) != df.lc_slots) {
                    err = top + "logit_correction.slot_scale: F32[" + std::to_string(df.lc_slots) + "] expected";
                    return false;
                }
                df.slot_scale.resize((size_t) df.lc_slots);
                std::memcpy(df.slot_scale.data(), pk.data(*st), (size_t) df.lc_slots * sizeof(float));
            }
        } else {
            if (!f32(hg, top + "hidden_correction.hidden_norm.weight", df.c_hnorm, err, E) ||
                !f32(hg, top + "hidden_correction.embed_norm.weight", df.c_enorm, err, E) ||
                !mat(hg, top + "hidden_correction.gate_proj.weight", df.c_gate, err, 2 * E) ||
                !mat(hg, top + "hidden_correction.up_proj.weight", df.c_up, err, 2 * E, df.c_gate.n) ||
                !mat(hg, top + "hidden_correction.down_proj.weight", df.c_down, err, df.c_gate.n, E))
                return false;
        }
        const int ci = df.c_gate.n;
        auto mv_ok = [](int ty) { return ty == kBF16 || iq::mv_supported(ty); };
        if (ci % 32 || (size_t) ci > qk || !mv_ok(df.eh_proj.type) || !mv_ok(df.c_gate.type) ||
            !mv_ok(df.c_up.type) || !mv_ok(df.c_down.type) || (df.lc && !mv_ok(df.c_out.type))) {
            err = "--dfly2: the drafter's fusion / correction matrices are not ones maya-hy4 runs";
            return false;
        }
        if (df.own_lm_head) {
            if (!mat(hg, top + "lm_head.weight", df.lm_head, err, E, g.n_vocab)) return false;
            if (!mv_ok(df.lm_head.type)) {
                err = "--dfly2: lm_head.weight type is not supported";
                return false;
            }
        } else {
            // the drafts' head: as the MTP block's (the model's BF16 head rounded to Q4_K; HY4_DRAFT_HEAD=q8: Q8_0)
            const char* dh = std::getenv("HY4_DRAFT_HEAD");
            if (out.type == kBF16 && !(dh && std::string(dh) == "q8")) {
                if (!draft_head_q4k(hg, err)) return false;
            } else if (out.type == kBF16) {
                if (!mat(hg, "output.weight", out_draft, err, g.n_embd, g.n_vocab)) return false;
            }
            if (!out_draft) out_draft = out;
        }
        if (df.conf_head) {
            const int conf_in = E + (df.conf_with_lc && df.lc ? df.lc_rank : 0);
            if (!f32(hg, top + "confidence_head.proj.weight", df.conf_w, err, conf_in) ||
                !f32(hg, top + "confidence_head.proj.bias", df.conf_b, err, 1))
                return false;
        }
        df.ldk = (int) maxk + W;
        const size_t e = (size_t) E, w = (size_t) W;
        if (!hg.alloc(df.x, w * e, err) || !hg.alloc(df.e0, e, err) || !hg.alloc(df.in, 2 * e, err) ||
            !hg.alloc(df.t, e, err) || !hg.alloc(df.h, w * e, err) || !hg.alloc(df.cg, 2 * (size_t) ci, err) ||
            !hg.alloc(df.cg_h, w * 2 * (size_t) ci, err) || !hg.alloc(df.ch, (size_t) ci, err) || !hg.alloc(df.gu, w * 2 * df.ff, err) ||
            !hg.alloc(df.hd, w * df.ff, err) || !hg.alloc(df.top, 3, err) ||
            (df.lc && (!hg.alloc(df.lc_low, (size_t) df.lc_rank, err) || !hg.alloc(df.lc_delta, (size_t) g.n_vocab, err))) ||
            !hg.alloc(df.snap, (size_t) df.n * w * maxk, err) || !hg.alloc(df.snap_nk, (size_t) df.n * w, err) ||
            !hg.alloc(df.keys, (size_t) df.n * w * df.ldk, err) || !hg.alloc(df.nk, (size_t) df.n * w, err))
            return false;
        if (kv_res() > 0) {
            if (!hg.alloc(df.pick, w * (size_t) df.ldk * kv_rb() / 2, err) || !hg.alloc(df.dplo, w, err))
                return false;
            std::vector<int> lo(w);
            for (size_t i = 0; i < w; ++i) lo[i] = (int) (i * (size_t) df.ldk);
            CK(cudaMemcpy(df.dplo, lo.data(), sizeof(int) * w, cudaMemcpyHostToDevice));
        }
        if (k::attn_ws_floats(W, df.H, KL, df.ldk) > k::attn_ws_floats(kSub, hg.sH, KL, (int) maxk) &&
            !hg.alloc(df.ws, k::attn_ws_floats(W, df.H, KL, df.ldk), err))
            return false;
        CK(cudaMallocHost(&df.h_emb, sizeof(float) * w * e));
        if (df.tp_shadow) {
            CK(cudaHostAlloc(&df.h_kv, (size_t) df.n * (size_t) Tc * kv_rb(),
                             cudaHostAllocPortable | cudaHostAllocMapped));
            CK(cudaMallocHost(&df.h_snap, sizeof(int) * (size_t) df.n * w * maxk));
            CK(cudaMallocHost(&df.h_snap_nk, sizeof(int) * (size_t) df.n * w));
            CK(cudaSetDevice(G[(size_t) mem[0]].dev));
            CK(cudaEventCreateWithFlags(&df.ev_tp, cudaEventDisableTiming));
            CK(cudaSetDevice(hg.dev));
            CK(cudaStreamCreateWithFlags(&df.s_h2d, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&df.ev_h2d, cudaEventDisableTiming));
        }
        // Optional GPU-resident token_embd on head_gpu (zero-sync drafting + CUDA graph) when headroom permits
        const char* tg_env = std::getenv("HY4_DFLY_GPU_EMB");
        const bool want_tok_d = !(tg_env && std::atoi(tg_env) == 0) && (tok_type == 8 || tok_type == kBF16);
        if (want_tok_d) {
            size_t free_b = 0, tot_b = 0;
            const size_t tbytes = (size_t) g.n_vocab * tok_ld;
            if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b > tbytes + (512ull << 20)) {
                std::string terr;
                if (hg.alloc(df.tok_d, tbytes, terr) && hg.alloc(df.ctl, 4, terr) && hg.alloc(df.hl_tmp, e, terr) &&
                    hg.alloc(df.d_ids, w, terr) && hg.alloc(df.d_conf, w, terr) &&
                    hg.alloc(df.am_val, 256, terr) && hg.alloc(df.am_idx, 256, terr)) {
                    CK(cudaMemcpy(df.tok_d, tok_embd, tbytes, cudaMemcpyHostToDevice));
                    CK(cudaMallocHost(&df.h_ctl, sizeof(int) * 4));
                    CK(cudaMallocHost(&df.h_ids, sizeof(int) * w));
                    CK(cudaMallocHost(&df.h_conf, sizeof(float) * w));
                } else {
                    df.tok_d = nullptr;
                }
            }
        }
        df.vram = hg.used - used0;
        df.on = true;
        char buf[360];
        std::snprintf(buf, sizeof buf, "INFO the DFly%s drafter (drafts): %d layers over the caches of the trunk's "
                      "layers %s%s, %.2f GB on GPU %d (up to %d tokens a pass%s%s)",
                      df.lc || df.fuse012 ? "2.1" : "2", df.n, pk.str("dfly_targets").c_str(),
                      df.tp_shadow ? " (TP shadow KV)" : "", (double) df.vram / 1e9, hg.dev, max_tok,
                      keep_bf16 ? ", BF16" : "", df.tok_d ? ", GPU-emb/graph" : "");
        info.push_back(buf);
        return true;
    }
    // (tests, HY4_DFLY_DUMP=<dir>: n bytes at a device pointer - or a host one - into <dir>/<name>)
    void dfly_file(const std::string& name, const void* p, size_t n, bool device, cudaStream_t s) {
        std::vector<uint8_t> h(n);
        if (device) {
            cudaStreamSynchronize(s);
            cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost);
        } else {
            std::memcpy(h.data(), p, n);
        }
        std::FILE* f = std::fopen((std::string(dfly_dump) + "/" + name).c_str(), "wb");
        if (!f) return;
        std::fwrite(h.data(), 1, n, f);
        std::fclose(f);
    }
    // (... a trunk layer's cache rows [p0, p0 + n) as F16 [n][kv_row], an 8-bit cache's dequantized)
    void dfly_cache_file(const std::string& name, const uint16_t* kv, int64_t p0, int64_t n, Gpu& hg) {
        const size_t KR = (size_t) g.kv_row();
        std::vector<uint16_t> h((size_t) n * KR);
        cudaStreamSynchronize(hg.s);
        if (kv_fmt == kv::KvFmt::F16) {
            cudaMemcpy(h.data(), kv + (size_t) p0 * KR, h.size() * 2, cudaMemcpyDeviceToHost);
        } else {
            const int64_t cap = (int64_t) deq_rows();
            for (int64_t a = 0; a < n; a += cap) {
                const int64_t m = std::min(cap, n - a);
                k::kv_deq(kv, 0, g.kv_lora, g.rope, (int) (p0 + a), (int) m, hg.kbuf, hg.s, nullptr, 1, 0,
                          k::KvHost{}, (int) kv_fmt);
                cudaStreamSynchronize(hg.s);
                cudaMemcpy(h.data() + (size_t) a * KR, hg.kbuf, (size_t) m * KR * 2, cudaMemcpyDeviceToHost);
            }
        }
        dfly_file(name, h.data(), h.size() * 2, false, hg.s);
    }
    // Up to n drafts after `tok` at position pos (the caches hold every position before it, the picks kept are those
    // of the window that held pos - 1): one pass over the query block [tok, mask x (T - 1)] at pos .. pos + T - 1
    // (T = n when sample_from_anchor, else n + 1), then each draft from its row's state, corrected by the token before
    // it (hidden correction for DFly2, low-rank logit correction for DFly2.1); stops after a draft below `floor`.
    std::vector<int> df_pk, df_hk, df_hn;
    bool dfly_draft(int tok, int64_t pos, int n, float floor, std::vector<int>& d, std::vector<float>& conf,
                    std::string& err) {
        d.clear();
        conf.clear();
        if (!df.on || n <= 0 || pos < 1) return true;
        int nmax = df.sample_from_anchor ? W : W - 1;
        if (df.lc && df.lc_slots > 0) nmax = std::min(nmax, df.lc_slots);
        n = std::min(n, nmax);
        if (df.sample_from_anchor) {
            if (pos + n > o.max_ctx) n = (int) std::max<int64_t>(0, o.max_ctx - pos);
        } else {
            if (pos + n >= o.max_ctx) n = (int) std::max<int64_t>(0, o.max_ctx - pos - 1);
        }
        const int64_t row = pos - 1 - df.snap_p0;
        if (n <= 0 || df.snap_p0 < 0 || row < 0 || row >= df.snap_T) return true;   // (no picks of pos - 1: no drafts)
        if (tok < 0 || tok >= g.n_vocab) {
            err = "token id " + std::to_string(tok) + " outside the vocabulary";
            return false;
        }
        Gpu& hg = G[(size_t) head_gpu];
        CK(cudaSetDevice(hg.dev));
        cudaStream_t s = hg.s;
        if (df.h2d_pending && df.ev_h2d) {
            CK(cudaStreamWaitEvent(s, df.ev_h2d, 0));
            df.h2d_pending = false;
        }
        const int E = g.n_embd, T = df.sample_from_anchor ? n : n + 1, maxk = g.ix_top_k + g.ix_kpool, ci = df.c_gate.n;
        const int slot0 = df.sample_from_anchor ? 0 : 1;
        const size_t rb = sizeof(float) * (size_t) E;
        const bool dmp = dfly_dump != nullptr && df.rounds == (std::getenv("HY4_DFLY_DUMP_ROUND") ? std::atoll(std::getenv("HY4_DFLY_DUMP_ROUND")) : 0);
        ++df.rounds;
        static const bool cum_conf = !(std::getenv("HY4_DFLY_CUM_CONF") && std::atoi(std::getenv("HY4_DFLY_CUM_CONF")) == 0);
        static const bool use_graph = !(std::getenv("HY4_DFLY_GRAPH") && std::atoi(std::getenv("HY4_DFLY_GRAPH")) == 0);
        const Mat& head_m = df.own_lm_head ? df.lm_head : out_draft;
        // Fast zero-sync GPU-resident path (with lazy per-n CUDA Graph capture on NVIDIA)
        if (!dmp && df.tok_d != nullptr) {
            df.h_ctl[0] = tok;
            df.h_ctl[1] = (int) pos;
            df.h_ctl[2] = (int) row;
            df.h_ctl[3] = (int) ((pos - 1) % ring);
            CK(cudaMemcpyAsync(df.ctl, df.h_ctl, sizeof(int) * 4, cudaMemcpyHostToDevice, s));
            auto run_body = [&]() -> bool {
                static const bool dfly_prof = std::getenv("HY4_DFLY_PROF") != nullptr;
                const bool dpr = dfly_prof && !df.graphs[n] && df.rounds == 5;
                cudaEvent_t pe[6] = {};
                if (dpr) for (int k = 0; k < 6; ++k) cudaEventCreate(&pe[k]);
                if (dpr) cudaEventRecord(pe[0], s);
                k::dfly_expand_keys(df.snap, df.snap_nk, df.n, W, 0, maxk, 0, T, df.keys, df.ldk, df.nk, s, df.ctl,
                                    (dump || inject || ix_check) ? 0 : g.ix_top_k);
                k::dfly_prep_block(df.ctl, df.tok_d, tok_type, tok_ld, df.mask, E, T, g.n_vocab, hring, df.x, df.e0,
                                   df.hl_tmp, hg.pos, s);
                const bool f8_1 = q8f(1);
                const bool eh_pre = f8_1 && (E % 32 == 0) && df.eh_proj.type != kBF16 && df.eh_proj.type != kF32;
                k::rmsnorm(df.x, E, 1, E, df.enorm, g.eps, df.in, 2 * (size_t) E, s,
                           q8o(eh_pre, hg.xq, hg.xd));
                k::rmsnorm(df.hl_tmp, E, 1, E, df.hnorm, g.eps, df.in + E, 2 * (size_t) E, s,
                           q8o(eh_pre, hg.xq + E, hg.xd + E / 32));
                bool ok2 = mm(hg, df.eh_proj, df.in, 2 * (size_t) E, 1, df.t, E, 1.0f, eh_pre);
                k::addmul(df.x, df.t, df.fgate, (size_t) E, s);
                if (df.fuse012) {
                    if (T > 1) k::addmul(df.x + (size_t) E, df.t, df.fgate1, (size_t) E, s);
                    if (T > 2) k::addmul(df.x + 2 * (size_t) E, df.t, df.fgate2, (size_t) E, s);
                }
                if (dpr) cudaEventRecord(pe[1], s);
                const bool f8 = q8f(T), af8 = T <= W && hg.atf && hg.s4 != nullptr && !dump && !inject;
                std::swap(hg.gu, df.gu);
                std::swap(hg.hd, df.hd);
                for (int i = 0; ok2 && i < df.n; ++i) {
                    Layer& l = df.L[(size_t) i];
                    df.cur_keys = df.keys + (size_t) i * W * df.ldk;
                    df.cur_nk = df.nk + (size_t) i * W;
                    const bool xa_pre = k::rmsnorm(df.x, E, T, E, l.attn_norm, g.eps, hg.xa, E, s,
                                                   q8o(f8, hg.xq, hg.xd, af8 ? hg.xq4 : nullptr, af8 ? hg.xd4 : nullptr));
                    ok2 = attn_core(l, hg, T, pos, err, -1, 0, false, xa_pre);
                    k::rmsnorm(hg.y, E, T, E, l.post_attn, g.eps, hg.y, E, s);
                    k::add(df.x, hg.y, (size_t) T * E, s);
                    const bool xf_pre = k::rmsnorm(df.x, E, T, E, l.ffn_norm, g.eps, hg.xf, E, s, q8o(f8, hg.xq, hg.xd));
                    ok2 = ok2 && ffn_core(l, hg, T, err, 0, xf_pre);
                    k::add(df.x, hg.y, (size_t) T * E, s);
                }
                std::swap(hg.gu, df.gu);
                std::swap(hg.hd, df.hd);
                if (dpr) cudaEventRecord(pe[2], s);
                if (!ok2) return false;
                const bool h_pre = k::rmsnorm(df.x, E, T, E, df.fin_norm, g.eps, df.h, E, s,
                                              q8o(f8 && df.lc && slot0 == 0 && n == T && head_m.type != kBF16 &&
                                                  head_m.type != kF32, hg.xq, hg.xd));
                const bool lc_pre = f8_1 && (E % 32 == 0) && df.c_gate.type != kBF16 && df.c_gate.type != kF32 &&
                                    df.c_up.type != kBF16 && df.c_up.type != kF32;
                if (df.lc) {
                    ok2 = mm(hg, head_m, df.h + (size_t) slot0 * E, E, n, hg.logits, g.n_vocab, 1.0f, h_pre);
                    if (dpr) cudaEventRecord(pe[3], s);
                    // Split-half batched c_gate/c_up pre-pass for hrow[0..n-1] (halves c_gate+c_up DRAM reads across n LC steps!)
                    const size_t half_rb = iq::row_bytes(df.c_gate.type, E);
                    const bool split_lc = lc_pre && n > 1 && df.cg_h != nullptr &&
                                          df.c_gate.type == df.c_up.type && df.c_gate.k == 2 * E && df.c_up.k == 2 * E &&
                                          half_rb > 0 && df.c_gate.ld == 2 * half_rb && df.c_up.ld == 2 * half_rb;
                    Mat cg_lo = df.c_gate, cu_lo = df.c_up, cg_hi = df.c_gate, cu_hi = df.c_up;
                    if (split_lc) {
                        cg_lo.k = cu_lo.k = cg_hi.k = cu_hi.k = E;
                        cg_hi.w = df.c_gate.w + half_rb;
                        cu_hi.w = df.c_up.w + half_rb;
                        k::rmsnorm(df.h + (size_t) slot0 * E, E, n, E, df.c_hnorm, g.eps, df.in, E, s,
                                   q8o(true, hg.xq, hg.xd));
                        ok2 = ok2 && mm_multi(hg, {{&cg_lo, df.cg_h, 2 * (size_t) ci}, {&cu_lo, df.cg_h + ci, 2 * (size_t) ci}},
                                              df.in, E, n, true);
                    }
                    for (int i = 0; ok2 && i < n; ++i) {
                        const float* hrow = df.h + (size_t) (slot0 + i) * E;
                        if (split_lc) {
                            k::dfly_lc_enorm_q8(df.e0, df.tok_d, tok_type, tok_ld,
                                                i > 0 ? (df.d_ids + (i - 1)) : nullptr, g.n_vocab, df.c_enorm, E, g.eps,
                                                hg.xq, hg.xd, s);
                            ok2 = mm_multi(hg, {{&cg_hi, df.cg, (size_t) ci}, {&cu_hi, df.cg + ci, (size_t) ci}},
                                           df.in, E, 1, true);
                            k::add(df.cg, df.cg_h + (size_t) i * 2 * (size_t) ci, 2 * (size_t) ci, s);
                        } else if (lc_pre) {
                            k::dfly_lc_prep_q8(hrow, df.c_hnorm, df.e0, df.tok_d, tok_type, tok_ld,
                                               i > 0 ? (df.d_ids + (i - 1)) : nullptr, g.n_vocab, df.c_enorm, E, g.eps,
                                               hg.xq, hg.xd, s);
                            ok2 = mm_multi(hg, {{&df.c_gate, df.cg, (size_t) ci}, {&df.c_up, df.cg + ci, (size_t) ci}},
                                           df.in, 2 * (size_t) E, 1, true);
                        } else {
                            const float* prev = df.e0;
                            if (i > 0) {
                                k::dfly_embed_from_dev(df.tok_d, tok_type, tok_ld, df.d_ids + (i - 1), E, g.n_vocab,
                                                       df.t, s);
                                prev = df.t;
                            }
                            k::rmsnorm(hrow, E, 1, E, df.c_hnorm, g.eps, df.in, 2 * (size_t) E, s);
                            k::rmsnorm(prev, E, 1, E, df.c_enorm, g.eps, df.in + E, 2 * (size_t) E, s);
                            ok2 = mm_multi(hg, {{&df.c_gate, df.cg, (size_t) ci}, {&df.c_up, df.cg + ci, (size_t) ci}},
                                           df.in, 2 * (size_t) E, 1, false);
                        }
                        const bool ch_pre = k::swiglu(df.cg, df.cg + ci, (size_t) ci, 1, ci, df.ch, (size_t) ci, s,
                                                      q8o(f8_1 && df.c_down.type != kBF16 && df.c_down.type != kF32,
                                                          hg.xq, hg.xd));
                        const float ss = i < (int) df.slot_scale.size() ? df.slot_scale[(size_t) i] : 1.0f;
                        ok2 = ok2 && mm(hg, df.c_down, df.ch, (size_t) ci, 1, df.lc_low, (size_t) df.lc_rank, ss, ch_pre);
                        float* row_logits = hg.logits + (size_t) i * g.n_vocab;
                        if (df.conf_head && df.c_out.type == iq::kQ4_0 && df.lc_rank > 0 && df.lc_rank <= 256 &&
                            (df.lc_rank & 31) == 0) {
                            k::dfly_cout_argmax_q40(df.c_out.w, df.c_out.ld, df.lc_rank, g.n_vocab, df.lc_low,
                                                    row_logits, df.am_val, df.am_idx, df.d_ids + i, s);
                            k::dfly_conf_prob(hrow, E, df.conf_with_lc ? df.lc_low : nullptr,
                                              df.conf_with_lc ? df.lc_rank : 0, df.conf_w, df.conf_b, nullptr, s,
                                              nullptr, nullptr, df.d_conf + i);
                        } else {
                            ok2 = ok2 && mm(hg, df.c_out, df.lc_low, (size_t) df.lc_rank, 1, df.lc_delta, g.n_vocab);
                            if (df.conf_head) {
                                k::add_argmax(row_logits, df.lc_delta, g.n_vocab, df.am_val, df.am_idx, df.d_ids + i, s);
                                k::dfly_conf_prob(hrow, E, df.conf_with_lc ? df.lc_low : nullptr,
                                                  df.conf_with_lc ? df.lc_rank : 0, df.conf_w, df.conf_b, nullptr, s,
                                                  nullptr, nullptr, df.d_conf + i);
                            } else {
                                k::add(row_logits, df.lc_delta, (size_t) g.n_vocab, s);
                                k::top1(row_logits, g.n_vocab, df.top, s);
                                k::dfly_record_slot(df.top, df.d_ids + i, df.d_conf + i, s);
                            }
                        }
                    }
                    if (dpr) {
                        cudaEventRecord(pe[4], s);
                        cudaEventSynchronize(pe[4]);
                        float ms[4] = {};
                        for (int k = 0; k < 4; ++k) cudaEventElapsedTime(&ms[k], pe[k], pe[k + 1]);
                        std::fprintf(stderr, "HY4_DFLY_PROF round 5 (n=%d T=%d): prep+fuse=%.3f ms, 5layers=%.3f ms, lm_head=%.3f ms, %d_LC=%.3f ms (total=%.3f ms)\n",
                                     n, T, ms[0], ms[1], ms[2], n, ms[3], ms[0] + ms[1] + ms[2] + ms[3]);
                        for (int k = 0; k < 6; ++k) cudaEventDestroy(pe[k]);
                    }
                } else {
                    for (int i = 0; ok2 && i < n; ++i) {
                        const float* hrow = df.h + (size_t) (slot0 + i) * E;
                        const float* prev = df.e0;
                        if (i > 0) {
                            k::dfly_embed_from_dev(df.tok_d, tok_type, tok_ld, df.d_ids + (i - 1), E, g.n_vocab, df.t, s);
                            prev = df.t;
                        }
                        k::rmsnorm(hrow, E, 1, E, df.c_hnorm, g.eps, df.in, 2 * (size_t) E, s);
                        k::rmsnorm(prev, E, 1, E, df.c_enorm, g.eps, df.in + E, 2 * (size_t) E, s);
                        ok2 = mm_multi(hg, {{&df.c_gate, df.cg, (size_t) ci}, {&df.c_up, df.cg + ci, (size_t) ci}},
                                       df.in, 2 * (size_t) E, 1);
                        const bool ch_pre = k::swiglu(df.cg, df.cg + ci, (size_t) ci, 1, ci, df.ch, (size_t) ci, s,
                                                      q8o(f8_1 && df.c_down.type != kBF16 && df.c_down.type != kF32,
                                                          hg.xq, hg.xd));
                        ok2 = ok2 && mm(hg, df.c_down, df.ch, (size_t) ci, 1, df.t, E, 1.0f, ch_pre);
                        k::add(df.t, hrow, (size_t) E, s);
                        ok2 = ok2 && mm(hg, head_m, df.t, E, 1, hg.logits, g.n_vocab);
                        k::top1(hg.logits, g.n_vocab, df.top, s);
                        if (df.conf_head)
                            k::dfly_conf_prob(df.t, E, nullptr, 0, df.conf_w, df.conf_b, nullptr, s, df.top,
                                              df.d_ids + i, df.d_conf + i);
                        else
                            k::dfly_record_slot(df.top, df.d_ids + i, df.d_conf + i, s);
                    }
                }
                return ok2;
            };
            bool launched = false;
#if !defined(MAYA_USE_HIP)
            if (use_graph && !df.graph_fail[n]) {
                if (df.graphs[n]) {
                    CK(cudaGraphLaunch(df.graphs[n], s));
                    launched = true;
                } else if (df.graph_seen[n] && hg.heads_one >= 0) {
                    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        const bool okc = run_body();
                        cudaGraph_t gr = nullptr;
                        if (cudaStreamEndCapture(s, &gr) == cudaSuccess && okc && gr) {
                            cudaGraphExec_t ex = nullptr;
                            if (cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0) == cudaSuccess) {
                                df.graphs[n] = ex;
                                CK(cudaGraphLaunch(df.graphs[n], s));
                                launched = true;
                                if (std::getenv("HY4_DFLY_PROF"))
                                    std::fprintf(stderr, "HY4_DFLY_PROF: captured CUDA graph for n=%d (T=%d)\n", n, T);
                            }
                            cudaGraphDestroy(gr);
                        } else {
                            cudaError_t ce = cudaGetLastError();
                            if (std::getenv("HY4_DFLY_PROF"))
                                std::fprintf(stderr, "HY4_DFLY_PROF: graph capture failed for n=%d (okc=%d err=%s)\n",
                                             n, (int) okc, cudaGetErrorString(ce));
                            if (gr) cudaGraphDestroy(gr);
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                    if (!launched) df.graph_fail[n] = true;
                }
            }
#endif
            if (!launched) {
                if (!run_body()) {
                    if (err.empty()) err = "the DFly2 drafter: a GEMV the kernels do not take";
                    return false;
                }
                df.graph_seen[n] = true;
            }
            CK(cudaMemcpyAsync(df.h_ids, df.d_ids, sizeof(int) * (size_t) n, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(df.h_conf, df.d_conf, sizeof(float) * (size_t) n, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            float cum = 1.0f;
            for (int i = 0; i < n; ++i) {
                const int id = df.h_ids[i];
                if (!draft_id_ok(id)) break;
                float p = df.h_conf[i];
                if (df.conf_head && cum_conf) {
                    cum *= p;
                    p = cum;
                }
                d.push_back(id);
                conf.push_back(p);
                if (p < floor) break;
            }
            if (k::errors()) {
                err = "a kernel failed (above)";
                return false;
            }
            return true;
        }
        // Fallback / dump path (host embeddings or HY4_DFLY_DUMP)
        // Build each drafter layer's key lists directly on the GPU (no D2H/sync/H2D round-trip unless dumping)
        if (!dmp) {
            k::dfly_expand_keys(df.snap, df.snap_nk, df.n, W, (int) row, maxk, (int) pos, T, df.keys, df.ldk, df.nk, s,
                                nullptr, (dump || inject || ix_check) ? 0 : g.ix_top_k);
        } else {
            df_pk.resize((size_t) df.n * maxk);
            df_hk.resize((size_t) df.n * W * df.ldk);
            df_hn.resize((size_t) df.n * (W + 1));
            for (int i = 0; i < df.n; ++i) {
                CK(cudaMemcpyAsync(df_pk.data() + (size_t) i * maxk, df.snap + ((size_t) i * W + (size_t) row) * maxk,
                                   sizeof(int) * maxk, cudaMemcpyDeviceToHost, s));
                CK(cudaMemcpyAsync(df_hn.data() + (size_t) df.n * W + i, df.snap_nk + (size_t) i * W + row, sizeof(int),
                                   cudaMemcpyDeviceToHost, s));
            }
            CK(cudaStreamSynchronize(s));
            for (int i = 0; i < df.n; ++i) {
                const int np = df_hn[(size_t) df.n * W + i];
                int* hk = df_hk.data() + (size_t) i * W * df.ldk;
                if (np < 0 || np > maxk || !dfly_keys(df_pk.data() + (size_t) i * maxk, np, pos, T, hk, df.ldk, df_hn.data() + (size_t) i * W)) {
                    err = "the DFly2 drafter: a trunk layer's picks do not fit its lists";
                    return false;
                }
                CK(cudaMemcpyAsync(df.keys + (size_t) i * W * df.ldk, hk, sizeof(int) * (size_t) T * df.ldk, cudaMemcpyHostToDevice, s));
                CK(cudaMemcpyAsync(df.nk + (size_t) i * W, df_hn.data() + (size_t) i * W, sizeof(int) * T, cudaMemcpyHostToDevice, s));
            }
        }
        // the block: the token's embedding, then the mask's
        tok_row(tok_type, tok_embd + (size_t) tok * tok_ld, E, df.h_emb);
        if (T > 1) {
            tok_row(tok_type, tok_embd + (size_t) df.mask * tok_ld, E, df.h_emb + E);
            for (int t = 2; t < T; ++t) std::memcpy(df.h_emb + (size_t) t * E, df.h_emb + E, rb);
        }
        CK(cudaMemcpyAsync(df.x, df.h_emb, rb * T, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(df.e0, df.x, rb, cudaMemcpyDeviceToDevice, s));
        for (int t = 0; t < T; ++t) h_pos[t] = (int) (pos + t);
        CK(cudaMemcpyAsync(hg.pos, h_pos, sizeof(int) * T, cudaMemcpyHostToDevice, s));
        // the trunk's state at pos - 1 into the first row (and rows 1..2 under fuse012)
        const float* hl = hring + (size_t) ((pos - 1) % ring) * E;
        k::rmsnorm(df.x, E, 1, E, df.enorm, g.eps, df.in, 2 * (size_t) E, s);
        k::rmsnorm(hl, E, 1, E, df.hnorm, g.eps, df.in + E, 2 * (size_t) E, s);
        bool ok = mm(hg, df.eh_proj, df.in, 2 * (size_t) E, 1, df.t, E);
        k::addmul(df.x, df.t, df.fgate, (size_t) E, s);
        if (df.fuse012) {
            if (T > 1) k::addmul(df.x + (size_t) E, df.t, df.fgate1, (size_t) E, s);
            if (T > 2) k::addmul(df.x + 2 * (size_t) E, df.t, df.fgate2, (size_t) E, s);
        }
        if (dmp) {
            dfly_file("h_last.f32", hl, rb, true, s);
            dfly_file("emb.f32", df.h_emb, rb * std::min(T, 2), false, s);
            dfly_file("x0.f32", df.x, rb * T, true, s);
        }
        std::swap(hg.gu, df.gu);   // (the FFN's width is the drafter's own)
        std::swap(hg.hd, df.hd);
        for (int i = 0; ok && i < df.n; ++i) {
            Layer& l = df.L[(size_t) i];
            df.cur_keys = df.keys + (size_t) i * W * df.ldk;
            df.cur_nk = df.nk + (size_t) i * W;
            if (dmp) {
                const std::string si = std::to_string(i);
                dfly_file("keys_" + si + ".i32", df_hk.data() + ((size_t) i * W + (size_t) (T - 1)) * df.ldk,
                          sizeof(int) * (size_t) df_hn[(size_t) i * W + (size_t) (T - 1)], false, s);
                dfly_cache_file("cache_" + si + ".f16", l.kv, 0, pos, hg);
            }
            k::rmsnorm(df.x, E, T, E, l.attn_norm, g.eps, hg.xa, E, s);
            ok = attn_core(l, hg, T, pos, err);
            k::rmsnorm(hg.y, E, T, E, l.post_attn, g.eps, hg.y, E, s);
            k::add(df.x, hg.y, (size_t) T * E, s);
            k::rmsnorm(df.x, E, T, E, l.ffn_norm, g.eps, hg.xf, E, s);
            ok = ok && ffn_core(l, hg, T, err);
            if (dmp) dfly_file("a" + std::to_string(i) + "_ffn.f32", hg.y, rb * T, true, s);
            k::add(df.x, hg.y, (size_t) T * E, s);
            if (dmp) {
                dfly_file("x" + std::to_string(i + 1) + ".f32", df.x, rb * T, true, s);
                dfly_cache_file("qrows_" + std::to_string(i) + ".f16", l.kv, pos, T, hg);
            }
        }
        std::swap(hg.gu, df.gu);
        std::swap(hg.hd, df.hd);
        if (!ok) {
            if (err.empty()) err = "the DFly2 drafter: a GEMV the kernels do not take";
            return false;
        }
        k::rmsnorm(df.x, E, T, E, df.fin_norm, g.eps, df.h, E, s);
        if (dmp) dfly_file("h.f32", df.h, rb * T, true, s);
        if (df.lc) {
            // DFly2.1: batch base_logits for all n slots in one pass over the LM head, then sequentially add each
            // slot's low-rank logit correction using the previous drafted token's embedding.
            ok = mm(hg, head_m, df.h + (size_t) slot0 * E, E, n, hg.logits, g.n_vocab);
            if (!ok) {
                err = "the DFly2.1 drafter's head: a GEMV the kernels do not take";
                return false;
            }
            for (int i = 0; i < n; ++i) {
                const float* hrow = df.h + (size_t) (slot0 + i) * E;
                const float* prev = df.e0;
                if (i > 0) {
                    tok_row(tok_type, tok_embd + (size_t) d.back() * tok_ld, E, df.h_emb);
                    CK(cudaMemcpyAsync(df.t, df.h_emb, rb, cudaMemcpyHostToDevice, s));
                    prev = df.t;
                }
                k::rmsnorm(hrow, E, 1, E, df.c_hnorm, g.eps, df.in, 2 * (size_t) E, s);
                k::rmsnorm(prev, E, 1, E, df.c_enorm, g.eps, df.in + E, 2 * (size_t) E, s);
                ok = mm_multi(hg, {{&df.c_gate, df.cg, (size_t) ci}, {&df.c_up, df.cg + ci, (size_t) ci}}, df.in,
                              2 * (size_t) E, 1);
                k::swiglu(df.cg, df.cg + ci, (size_t) ci, 1, ci, df.ch, (size_t) ci, s);
                const float ss = i < (int) df.slot_scale.size() ? df.slot_scale[(size_t) i] : 1.0f;
                ok = ok && mm(hg, df.c_down, df.ch, (size_t) ci, 1, df.lc_low, (size_t) df.lc_rank, ss);
                ok = ok && mm(hg, df.c_out, df.lc_low, (size_t) df.lc_rank, 1, df.lc_delta, g.n_vocab);
                if (!ok) {
                    err = "the DFly2.1 drafter's logit correction: a GEMV the kernels do not take";
                    return false;
                }
                float* row_logits = hg.logits + (size_t) i * g.n_vocab;
                k::add(row_logits, df.lc_delta, (size_t) g.n_vocab, s);
                k::top1(row_logits, g.n_vocab, df.top, s);
                if (df.conf_head)
                    k::dfly_conf_prob(hrow, E, df.conf_with_lc ? df.lc_low : nullptr,
                                      df.conf_with_lc ? df.lc_rank : 0, df.conf_w, df.conf_b, df.top + 2, s);
                float r[3] = {};
                CK(cudaMemcpyAsync(r, df.top, sizeof(float) * (df.conf_head ? 3 : 2), cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
                if (dmp) {
                    dfly_file("lc_low_" + std::to_string(i) + ".f32", df.lc_low,
                              sizeof(float) * (size_t) df.lc_rank, true, s);
                    dfly_file("logits_" + std::to_string(i) + ".f32", row_logits,
                              sizeof(float) * (size_t) g.n_vocab, true, s);
                }
                int id;
                std::memcpy(&id, &r[0], 4);
                const float p = df.conf_head ? r[2] : r[1];
                if (!draft_id_ok(id)) break;
                d.push_back(id);
                conf.push_back(p);
                if (p < floor) break;
            }
        } else {
            // DFly2.0: each draft's hidden state corrected by the token before it, then the head
            for (int i = 0; i < n; ++i) {
                const float* hrow = df.h + (size_t) (slot0 + i) * E;
                const float* prev = df.e0;
                if (i > 0) {
                    tok_row(tok_type, tok_embd + (size_t) d.back() * tok_ld, E, df.h_emb);
                    CK(cudaMemcpyAsync(df.t, df.h_emb, rb, cudaMemcpyHostToDevice, s));
                    prev = df.t;
                }
                k::rmsnorm(hrow, E, 1, E, df.c_hnorm, g.eps, df.in, 2 * (size_t) E, s);
                k::rmsnorm(prev, E, 1, E, df.c_enorm, g.eps, df.in + E, 2 * (size_t) E, s);
                ok = mm_multi(hg, {{&df.c_gate, df.cg, (size_t) ci}, {&df.c_up, df.cg + ci, (size_t) ci}}, df.in,
                              2 * (size_t) E, 1);
                k::swiglu(df.cg, df.cg + ci, (size_t) ci, 1, ci, df.ch, (size_t) ci, s);
                ok = ok && mm(hg, df.c_down, df.ch, (size_t) ci, 1, df.t, E);
                k::add(df.t, hrow, (size_t) E, s);
                ok = ok && mm(hg, head_m, df.t, E, 1, hg.logits, g.n_vocab);
                if (!ok) {
                    err = "the DFly2 drafter's correction / head: a GEMV the kernels do not take";
                    return false;
                }
                k::top1(hg.logits, g.n_vocab, df.top, s);
                if (df.conf_head) k::dfly_conf_prob(df.t, E, nullptr, 0, df.conf_w, df.conf_b, df.top + 2, s);
                float r[3] = {};
                CK(cudaMemcpyAsync(r, df.top, sizeof(float) * (df.conf_head ? 3 : 2), cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
                if (dmp) dfly_file("hc_" + std::to_string(i) + ".f32", df.t, rb, true, s);
                int id;
                std::memcpy(&id, &r[0], 4);
                const float p = df.conf_head ? r[2] : r[1];
                if (!draft_id_ok(id)) break;
                d.push_back(id);
                conf.push_back(p);
                if (p < floor) break;
            }
        }
        if (dmp) {
            std::string m = "tok " + std::to_string(tok) + "\npos " + std::to_string(pos) + "\nn " + std::to_string(n) +
                            "\nT " + std::to_string(T) + "\nq8 " + std::to_string(kv_8bit() ? 1 : 0) +
                            "\nmask " + std::to_string(df.mask) +
                            "\nfuse012 " + std::to_string(df.fuse012 ? 1 : 0) +
                            "\nlc " + std::to_string(df.lc ? 1 : 0) +
                            "\nsample_from_anchor " + std::to_string(df.sample_from_anchor ? 1 : 0) +
                            "\nown_lm_head " + std::to_string(df.own_lm_head ? 1 : 0) +
                            "\nconf_head " + std::to_string(df.conf_head ? 1 : 0) + "\ndrafts";
            for (int x : d) m += " " + std::to_string(x);
            m += "\nconf";
            for (float x : conf) m += " " + std::to_string(x);
            m += "\n";
            dfly_file("meta.txt", m.data(), m.size(), false, s);
        }
        if (k::errors()) {
            err = "a kernel failed (above)";
            return false;
        }
        return true;
    }

    // An error after a GPU fault: the fault named first.  A kernel's illegal memory access is sticky - every launch and
    // cuBLAS call after it fails too, and the error that ends the step ("a GEMV the kernels do not take": cuBLAS
    // refusing) only follows from it.  Only when a launch failed in this process and a GPU is in that state (else the
    // error as it was)
    void name_fault(std::string& err) {
        static const char* kTag = "the GPU stopped";
        const std::string f = k::first_fault();
        if (f.empty() || err.rfind(kTag, 0) == 0) return;
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) cur = -1;
        cudaError_t e = cudaSuccess;
        for (const Gpu& gp : G) {
            if (cudaSetDevice(gp.dev) != cudaSuccess) continue;
            const cudaError_t d = cudaDeviceSynchronize();
            if (e == cudaSuccess) e = d;
        }
        if (cur >= 0) (void) cudaSetDevice(cur);
        if (e == cudaSuccess) return;
        err = std::string(kTag) + ": " + cudaGetErrorString(e) + " (first reported at the launch of " + f +
              "; CUDA reports a kernel's fault at a later launch - CUDA_LAUNCH_BLOCKING=1 names the kernel that faulted)"
              " - then: " + err;
    }
    // The layer split's hand-offs between GPUs (a layer's GPU to the next layer's, the last to the head's): a peer copy
    // only where the driver offers peer access, the IOMMU translates neither GPU's DMA (iommu_translates - #1100) and a
    // test copy over the very call arrives right (a PHB pair took peer copies and delivered 99.6% of the bytes wrong);
    // else through pinned host memory (hand_off), the same bytes.  HY4_HOST_STAGE=1: host memory for every hand-off;
    // HY4_PEER=1: peer copies tried (and tested) where the IOMMU translates too.  Tensor parallel hands nothing over
    // between GPUs (the host sums): no peer access there.
    bool peer_setup(std::string& err) {
        const size_t n = G.size();
        xfer.assign(n * n, kXDriver);
        if (n < 2 || tp > 1) return true;
        std::vector<char> used(n * n, 0), peer(n * n, 0);
        int cur = -1;
        for (const Layer& l : L) {
            if (l.gpu < 0) continue;
            if (cur >= 0 && l.gpu != cur) used[(size_t) cur * n + (size_t) l.gpu] = 1;
            cur = l.gpu;
        }
        if (cur >= 0 && cur != head_gpu) used[(size_t) cur * n + (size_t) head_gpu] = 1;
        const char* hs = std::getenv("HY4_HOST_STAGE");
        const char* hp = std::getenv("HY4_PEER");
        const bool force_host = hs && std::atoi(hs) != 0, force_peer = hp && std::atoi(hp) != 0;
        std::vector<char> smmu(n, 0);
        for (size_t i = 0; i < n; ++i) smmu[i] = !force_host && !force_peer && iommu_translates(G[i].dev);
        std::vector<std::string> why(n * n);   // (a hand-off through host memory: why)
        for (size_t a = 0; a < n; ++a)
            for (size_t b = 0; b < n; ++b) {
                if (!used[a * n + b]) continue;
                if (force_host) why[a * n + b] = "HY4_HOST_STAGE=1";
                else if (smmu[a] || smmu[b]) why[a * n + b] = "the IOMMU translates the GPUs' DMA";
            }
        // peer access as it always was (each GPU onto the one before it), between neighbours with a hand-off that may
        // be a peer copy
        for (size_t i = 0; i + 1 < n; ++i) {
            const size_t f = i * n + i + 1, r = (i + 1) * n + i;
            if (!(used[f] && why[f].empty()) && !(used[r] && why[r].empty())) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, G[i + 1].dev, G[i].dev) != cudaSuccess) can = 0;
            (void) cudaGetLastError();
            if (!can) continue;
            CK(cudaSetDevice(G[i + 1].dev));
            const cudaError_t pe = cudaDeviceEnablePeerAccess(G[i].dev, 0);
            (void) cudaGetLastError();
            if (pe == cudaSuccess || pe == cudaErrorPeerAccessAlreadyEnabled) peer[f] = peer[r] = 1;
        }
        // a test copy over each remaining hand-off's own call, between its own buffers (idle until the first forward)
        const size_t full = sizeof(float) * (size_t) Tc * (size_t) g.hc * (size_t) g.n_embd;
        const size_t nb = std::min<size_t>((size_t) 4 << 20, full) & ~(size_t) 3;
        std::vector<uint32_t> pat(nb / 4), back(nb / 4);
        for (size_t a = 0; a < n; ++a)
            for (size_t b = 0; b < n; ++b) {
                if (!used[a * n + b] || !why[a * n + b].empty()) continue;
                Gpu& pa = G[a];
                Gpu& pb = G[b];
                if (!pa.x || !pb.x) {
                    why[a * n + b] = "no buffers to test a copy";
                    continue;
                }
                for (size_t i = 0; i < pat.size(); ++i) pat[i] = (uint32_t) (i * 2654435761u) ^ (0x9e3779b9u + (uint32_t) (a * 64 + b));
                CK(cudaSetDevice(pa.dev));
                CK(cudaMemcpy(pa.x, pat.data(), nb, cudaMemcpyHostToDevice));
                CK(cudaSetDevice(pb.dev));
                CK(cudaMemsetAsync(pb.x, 0, nb, pb.s));
                CK(cudaStreamSynchronize(pb.s));
                const cudaError_t ce = cudaMemcpyPeerAsync(pb.x, pb.dev, pa.x, pa.dev, nb, pb.s);
                cudaError_t se = cudaSuccess;
                if (ce == cudaSuccess) {
                    const double t0 = now_s();
                    while ((se = cudaStreamQuery(pb.s)) == cudaErrorNotReady && now_s() - t0 < 20.0) std::this_thread::yield();
                    if (se == cudaErrorNotReady) {
                        err = "a test copy from GPU " + std::to_string(pa.dev) + " to GPU " + std::to_string(pb.dev) +
                              " did not finish in 20 s (peer copies hang on this PC: HY4_HOST_STAGE=1 hands over "
                              "through host memory)";
                        return false;
                    }
                }
                (void) cudaGetLastError();
                size_t wrong = pat.size();
                if (ce == cudaSuccess && se == cudaSuccess &&
                    cudaMemcpy(back.data(), pb.x, nb, cudaMemcpyDeviceToHost) == cudaSuccess) {
                    wrong = 0;
                    for (size_t i = 0; i < pat.size(); ++i) wrong += back[i] != pat[i];
                }
                (void) cudaGetLastError();
                if (wrong == 0) continue;
                char m[160];
                if (ce != cudaSuccess || se != cudaSuccess)
                    std::snprintf(m, sizeof m, "a test copy failed: %s", cudaGetErrorString(ce != cudaSuccess ? ce : se));
                else
                    std::snprintf(m, sizeof m, "a test copy arrived wrong: %zu of %zu words", wrong, pat.size());
                why[a * n + b] = m;
                if (peer[a * n + b]) {   // (peer access off between the two: neither way peer copies then)
                    const size_t lo = std::min(a, b), hi = std::max(a, b);
                    CK(cudaSetDevice(G[hi].dev));
                    (void) cudaDeviceDisablePeerAccess(G[lo].dev);
                    (void) cudaGetLastError();
                    peer[a * n + b] = peer[b * n + a] = 0;
                    if (used[b * n + a] && why[b * n + a].empty()) why[b * n + a] = "peer access dropped (the other way's test copy)";
                }
            }
        // the GPUs still sound after the tests (a fault there is sticky: say where it came from)
        for (size_t i = 0; i < n; ++i) {
            CK(cudaSetDevice(G[i].dev));
            const cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) {
                err = "GPU " + std::to_string(G[i].dev) + " after the test copies between GPUs: " + cudaGetErrorString(e) +
                      " (HY4_HOST_STAGE=1 hands over through host memory)";
                return false;
            }
        }
        const char* sm = std::getenv("HY4_STAGE_MB");
        const size_t piece = std::min(full, (size_t) std::max(1, sm ? std::atoi(sm) : 8) << 20);
        std::string say;
        for (size_t a = 0; a < n; ++a)
            for (size_t b = 0; b < n; ++b) {
                if (!used[a * n + b]) continue;
                const bool host = !why[a * n + b].empty();
                xfer[a * n + b] = host ? kXHost : peer[a * n + b] ? kXPeer : kXDriver;
                say += (say.empty() ? "" : ", ") + std::string("CUDA") + std::to_string(G[a].dev) + " -> CUDA" +
                       std::to_string(G[b].dev) + (host ? " through host memory (" + why[a * n + b] + ")" :
                                                   peer[a * n + b] ? " peer copy (tested)" : " driver copy (tested)");
                if (!host) continue;
                Gpu& pa = G[a];
                Gpu& pb = G[b];
                if (!pa.ho_out) {
                    CK(cudaSetDevice(pa.dev));
                    CK(cudaEventCreateWithFlags(&pa.ho_out, cudaEventDisableTiming));
                }
                if (!pb.ho_buf[0]) {
                    CK(cudaSetDevice(pb.dev));
                    for (int h = 0; h < 2; ++h) {
                        if (cudaHostAlloc((void**) &pb.ho_buf[h], piece, cudaHostAllocPortable) != cudaSuccess) {
                            (void) cudaGetLastError();
                            err = "the hand-offs through host memory: " + std::to_string(piece >> 20) + " MiB pinned did not come";
                            return false;
                        }
                        CK(cudaEventCreateWithFlags(&pb.ho_in[h], cudaEventDisableTiming));
                    }
                    pb.ho_b = piece;
                }
            }
        if (!say.empty()) info.push_back("INFO hand-offs between GPUs: " + say);
        return true;
    }
    // One of the layer split's hand-offs, G[a]'s rows to G[b] (b's device current after it): a's queued work waited for
    // on the host, as it always was, then a peer copy on b's stream - or through host memory (xfer kXHost) in pieces of
    // a pinned half each, a's stream copying a piece out once that half's last piece is in, b's copying it in once it is
    // out (a's next piece out beside b's copy in)
    bool hand_off(int a, int b, float* dst, const float* src, size_t bytes, std::string& err) {
        Gpu& pa = G[(size_t) a];
        Gpu& pb = G[(size_t) b];
        CK(cudaStreamSynchronize(pa.s));
        if (xfer.empty() || xfer[(size_t) a * G.size() + (size_t) b] != kXHost) {
            CK(cudaMemcpyPeerAsync(dst, pb.dev, src, pa.dev, bytes, pb.s));
            return true;
        }
        const char* s8 = (const char*) src;
        char* d8 = (char*) dst;
        size_t piece = 0;
        for (size_t off = 0; off < bytes; off += pb.ho_b, ++piece) {
            const size_t nb = std::min(pb.ho_b, bytes - off);
            const int h = (int) (piece & 1);
            CK(cudaSetDevice(pa.dev));
            CK(cudaStreamWaitEvent(pa.s, pb.ho_in[h], 0));
            CK(cudaMemcpyAsync(pb.ho_buf[h], s8 + off, nb, cudaMemcpyDeviceToHost, pa.s));
            CK(cudaEventRecord(pa.ho_out, pa.s));
            k::submit(pa.s);
            CK(cudaSetDevice(pb.dev));
            CK(cudaStreamWaitEvent(pb.s, pa.ho_out, 0));
            CK(cudaMemcpyAsync(d8 + off, pb.ho_buf[h], nb, cudaMemcpyHostToDevice, pb.s));
            CK(cudaEventRecord(pb.ho_in[h], pb.s));
        }
        CK(cudaSetDevice(pb.dev));
        return true;
    }

    // (HY4_LOGIT_HASH: every window's logits rows hashed, bit by bit, as they come - printed with the reports at the
    //  end; two builds or settings that print the same hash made the same logits for every row)
    bool window(const int* ids, int T, int64_t p0, int want, float* logits_out, std::string& err) {
        if (grow_cap < o.max_ctx && !grow_fit(p0 + T, err)) return false;   // (HY4_KV_GROW: the rows not lent)
        if (!window_run(ids, T, p0, want, logits_out, err)) return false;
        if (logit_hash && want > 0 && logits_out != nullptr) {
            const size_t n = (size_t) want * g.n_vocab;
            for (size_t i = 0; i < n; ++i) {
                uint32_t b;
                std::memcpy(&b, logits_out + i, 4);
                lh_sum = (lh_sum ^ b) * 1099511628211ull;
            }
            lh_rows += want;
        }
        return true;
    }
    void lh_report() const {
        if (logit_hash)
            std::fprintf(stderr, "HY4_LOGIT_HASH %016llx over %ld rows of logits\n", (unsigned long long) lh_sum, lh_rows);
    }
    // (HY4_PP: a window's host part before its layers - the embeddings into h_x, the Engram lookups, the positions
    //  into pos (null: h_pos; a pipelined chunk's slot of pp.pos) - window_run()'s first lines as they were, for
    //  window_run() and for pp_forward's thread A)
    bool win_begin(const int* ids, int T, int64_t p0, std::string& err, int* pos = nullptr) {
        const int E = g.n_embd;
        int* const hp = pos ? pos : h_pos;
        win_t0 = now_s();
        cur_p0 = p0;
        if (T > W && ps.on && T >= ps.min_T) {   // (HY4_PSTREAM: the first passes copied ahead)
            if (!ps_chunk(err)) return false;
        } else {
            ps.chunk = false;
        }
        if (T > W && !fetch_sync_slots(err)) return false;   // (the GPU fetch's cache moved slots: the prompt path reads the host's tables)
        hs_static_ok = false;
        if (T > W && hs_on && hs_host && hs_stage_static_env() && hs_meta_src_h != nullptr && !o.trial) {
            bool ok = true;
            const int cap = hs_stage_slots > 0 ? hs_stage_slots : stage_slots();
            for (int il = g.n_dense_lead; il < g.n_layer && ok; ++il) {
                const Layer& pl = HSL[(size_t) il];
                if (!pl.fx_on) { ok = false; break; }
                if ((size_t) il >= fx.hptr_h.size() || fx.hptr_h[(size_t) il].size() < (size_t) g.n_expert) {
                    ok = false; break;
                }
                int n = 0;
                for (int e = 0; e < g.n_expert; ++e)
                    if (L[(size_t) il].slot_of[(size_t) e] < 0 && pl.slot_of[(size_t) e] < 0) ++n;
                if (n > cap) ok = false;
            }
            hs_static_ok = ok;
        }
        // the embeddings, every stream a copy
        for (int t = 0; t < T; ++t) {
            const int id = ids[t];
            if (id < 0 || id >= g.n_vocab) {
                err = "token id " + std::to_string(id) + " outside the vocabulary";
                return false;
            }
            const uint8_t* row = tok_embd + (size_t) id * tok_ld;
            tok_row(tok_type, row, E, h_x + (size_t) t * E);   // ([T][E]: the GPUs copy each row into the hc streams)
        }
        if (!imgs.empty()) image_rows(p0, T, h_x);   // (a picture's image tokens: its rows)
        const double te = now_s();
        const int n_look = pk.eg.modules * T;
        eg_wait = (tp > 1 || (!hs_on && !pp_live.load(std::memory_order_relaxed))) && T <= W && eg_async &&
                  pk.eg.modules > 0 && pk.eg.modules < 256 && !staggered(T) && !dump && !inject && eg_dump == nullptr;
        // (a prompt chunk's rows on the lookup threads; a token window's few in line - waking the threads costs more -
        //  or, with tensor parallel, beside the members' launches: window_tp)
        if (!eg_wait && pk.eg.modules > 0) {
            if (n_look >= 8 && T > W && !eg_serial_on()) {
                if (!eg_crew) eg_crew = std::make_unique<Crew>(eg_crew_threads());
                const int nt = eg_crew->size();
                if (eg_io.direct_active()) {
                    eg_crew->start([&](int w) {
                        for (int i = w; i < n_look; i += nt) engram_scan_token(i / T, i % T, p0, nullptr, true);
                    });
                    eg_crew->wait();
                } else {
                    std::vector<std::vector<EgMiss>> w_misses((size_t) nt);
                    // Sub-batching mmap prefill when LRU is active keeps MADV_WILLNEED queue depth high (8K+ rows)
                    // while letting later tokens in the same chunk hit rows just cached by earlier sub-batches.
                    const int sub_t = eg_io.lru_enabled() ? 128 : T;
                    for (int t0 = 0; t0 < T; t0 += sub_t) {
                        const int ts = std::min(sub_t, T - t0);
                        const int n_sub = pk.eg.modules * ts;
                        for (auto& wm : w_misses) wm.clear();
                        eg_crew->start([&](int w) {
                            std::vector<EgMiss>& wm = w_misses[(size_t) w];
                            for (int i = w; i < n_sub; i += nt) engram_scan_token(i / ts, t0 + (i % ts), p0, &wm, false);
                        });
                        eg_crew->wait();
                        bool any_miss = false;
                        for (const auto& wm : w_misses) any_miss = any_miss || !wm.empty();
                        if (any_miss) {
                            eg_crew->start([&](int w) { engram_fill_misses(w_misses[(size_t) w], false); });
                            eg_crew->wait();
                        }
                    }
                }
                if (eg_dump != nullptr) {
                    for (int e = 0; e < pk.eg.modules; ++e)
                        for (int t = 0; t < T; ++t) engram_dump_token(e, t, p0);
                }
            } else {
                engram_gather_all(T, p0);
            }
            eg_last_s = now_s() - te;
            st.engram_ms += eg_last_s * 1e3;
        }
        for (int t = 0; t < T; ++t) {
            const int64_t p = p0 + t;
            hp[t] = (int) p;
            hp[Tc + t] = (int) std::max<int64_t>(0, p - g.n_swa + 1);
            hp[2 * Tc + t] = (int) (p - hp[Tc + t] + 1);
        }
        return true;
    }
    // Peer GPU worker loop for helper split: runs each MoE layer's cold routed experts in parallel with Lead.
    // Host-backed helper split prompt path: compute the peer's cold experts from VRAM slots plus passes copied from
    // the pinned RAM master copy into gp.stage.  The first pass is copied on the fetch stream while the slot experts
    // run, so the host->GPU copy overlaps their compute.  (Non-host helper keeps its exact original experts_sets call.)
    bool hs_peer_prompt_experts(Layer& pl, Gpu& gp, int T, std::string& err) {
        if (!pl.fx_on)
            return experts_sets(pl, gp, T, err, pl.slot_d, nullptr, pl.n_res, false);
        const int nu = g.n_used, ne = g.n_expert;
        CK(cudaStreamSynchronize(gp.s));
        CK(cudaMemcpy(pl.slot_of.data(), pl.slot_d, sizeof(int) * (size_t) ne, cudaMemcpyDeviceToHost));
        std::vector<int> ids((size_t) T * nu);
        CK(cudaMemcpy(ids.data(), gp.ids, sizeof(int) * ids.size(), cudaMemcpyDeviceToHost));
        std::vector<char> used((size_t) ne, 0);
        for (int i = 0; i < T * nu; ++i) {
            const int e = ids[(size_t) i];
            if (e < 0 || e >= ne) continue;
            const bool lead_hot = (size_t) pl.il < L.size() && L[(size_t) pl.il].slot_of[(size_t) e] >= 0;
            if (!lead_hot && pl.slot_of[(size_t) e] < 0) used[(size_t) e] = 1;
        }
        std::vector<int> u;
        for (int e = 0; e < ne; ++e)
            if (used[(size_t) e]) u.push_back(e);
        const int sc = std::min(stage_slots(), fx.n_stage > 0 ? fx.n_stage : kStage);
        if (!u.empty() && (sc <= 0 || (size_t) pl.il >= fx.hptr_h.size() || fx.hptr_h[(size_t) pl.il].empty())) {
            err = "helper split host: prompt fetch is not set up at layer " + std::to_string(pl.il);
            return false;
        }
        const bool prefetch_on = [] {
            const char* e = std::getenv("HY4_HS_PROMPT_PREFETCH");
            return e && *e && std::atoi(e) != 0;   // opt-in, default off
        }();
        std::vector<int> pmap((size_t) ne, -1);
        bool prefetched = false;
        size_t p0 = 0;
        int np0 = 0;
        if (prefetch_on && !u.empty() && pl.n_res > 0) {
            np0 = (int) std::min<size_t>((size_t) sc, u.size());
            std::vector<unsigned long long> srcv((size_t) np0), dstv((size_t) np0);
            for (int i = 0; i < np0; ++i) {
                srcv[(size_t) i] = fx.hptr_h[(size_t) pl.il][(size_t) u[(size_t) i]];
                dstv[(size_t) i] = (unsigned long long) (gp.stage + (size_t) i * pl.blob);
            }
            const unsigned nf = (unsigned) np0;
            CK(cudaMemcpy(gp.fxs.src, srcv.data(), sizeof(unsigned long long) * (size_t) np0, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(gp.fxs.dst, dstv.data(), sizeof(unsigned long long) * (size_t) np0, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(gp.fxs.nf, &nf, sizeof nf, cudaMemcpyHostToDevice));
            for (int i = 0; i < np0; ++i) pmap[(size_t) u[(size_t) i]] = i;
            CK(cudaMemcpy(gp.pmap, pmap.data(), sizeof(int) * (size_t) ne, cudaMemcpyHostToDevice));
            k::fetch_copy(gp.fxs, pl.blob, fx.blocks, gp.fxst);
            CK(cudaEventRecord(gp.fx_ev0, gp.fxst));
            prefetched = true;
        }
        bool have = false;
        if (pl.n_res > 0) {
            if (!experts_sets(pl, gp, T, err, pl.slot_d, nullptr, pl.n_res, false)) return false;
            have = true;
        }
        if (prefetched) {
            CK(cudaStreamWaitEvent(gp.s, gp.fx_ev0, 0));
            if (!experts_sets(pl, gp, T, err, gp.pmap, gp.stage, np0, have)) return false;
            have = true;
            CK(cudaStreamSynchronize(gp.s));
            p0 = (size_t) np0;
        }
        for (; p0 < u.size(); p0 += (size_t) sc) {
            const int np = (int) std::min<size_t>((size_t) sc, u.size() - p0);
            std::vector<unsigned long long> srcv((size_t) np), dstv((size_t) np);
            for (int i = 0; i < np; ++i) {
                srcv[(size_t) i] = fx.hptr_h[(size_t) pl.il][(size_t) u[p0 + (size_t) i]];
                dstv[(size_t) i] = (unsigned long long) (gp.stage + (size_t) i * pl.blob);
            }
            const unsigned nf = (unsigned) np;
            CK(cudaMemcpy(gp.fxs.src, srcv.data(), sizeof(unsigned long long) * (size_t) np, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(gp.fxs.dst, dstv.data(), sizeof(unsigned long long) * (size_t) np, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(gp.fxs.nf, &nf, sizeof nf, cudaMemcpyHostToDevice));
            std::fill(pmap.begin(), pmap.end(), -1);
            for (int i = 0; i < np; ++i) pmap[(size_t) u[p0 + (size_t) i]] = i;
            CK(cudaMemcpy(gp.pmap, pmap.data(), sizeof(int) * (size_t) ne, cudaMemcpyHostToDevice));
            k::fetch_copy(gp.fxs, pl.blob, fx.blocks, gp.s);
            if (!experts_sets(pl, gp, T, err, gp.pmap, gp.stage, np, have)) return false;
            have = true;
            CK(cudaStreamSynchronize(gp.s));
        }
        if (!have) {
            if (!experts_sets(pl, gp, T, err, pl.slot_d, nullptr, pl.n_res, false)) return false;
        }
        return true;
    }


    bool hs_peer_forward(int T, unsigned v0, std::string& err) {
        Gpu& gp = G[(size_t) hs_peer];
        CK(cudaSetDevice(gp.dev));
        const int lat = g.n_lat, nu = g.n_used;
        const size_t n_lat = (size_t) T * lat, n_id = (size_t) T * nu;
        for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
            if (hs_abort.load(std::memory_order_relaxed)) {
                err = "stopped";
                return false;
            }
            Layer& pl = HSL[(size_t) il];
            const unsigned v = v0 + 1u + (unsigned) (il - g.n_dense_lead);
            if (T <= W) {
                const float* req = hs_req_tok + (size_t) il * (size_t) W * (size_t) (lat + 32);
                const bool hs_q8 = (lat & 127) == 0 && (nu & 3) == 0;
                if (hs_prof && il < 44) cudaEventRecord(hs_pev[il][0], gp.s);
                if (hs_q8)
                    k::wait_pull_req_q8(hs_freq, v, req, gp.x2q, gp.x2d, T > 1, gp.ids, gp.rw, T, lat, nu, gp.s);
                else
                    k::wait_pull_req(hs_freq, v, req, gp.lat, gp.ids, gp.rw, T, lat, nu, gp.s);
                if (hs_prof && il < 44) cudaEventRecord(hs_pev[il][1], gp.s);
                if (pl.fx_on) {
                    if (!fetch_layer(pl, gp, T, err)) return false;
                    CK(cudaStreamWaitEvent(gp.s, gp.fx_ev1, 0));
                }
                if (!routed_token(pl, gp, T, pl.fx_on ? nullptr : pl.slot_d, gp.latout,
                                  pl.fx_on ? gp.fxs.eptr : nullptr, nullptr, nullptr, hs_q8)) {
                    err = "helper split peer routed_token failed at layer " + std::to_string(il);
                    return false;
                }
                k::publish_1blk(gp.latout, hs_y, n_lat, hs_fack, v, gp.s);
                if (hs_prof && il < 44) cudaEventRecord(hs_pev[il][2], gp.s);
            } else {
                k::wait_flag(hs_freq, v, gp.s);
                const bool wire16 = T >= 256 && gp.lat16 != nullptr && (pl.tg == iq::kIQ3_XXS || pl.tg == iq::kIQ4_XS);
                gp.lat16_cur = nullptr;
                if (wire16) {
                    const uint16_t* src16 = (const uint16_t*) hs_req_p;
                    CK(cudaMemcpyAsync(gp.lat16, src16, n_lat * sizeof(uint16_t), cudaMemcpyHostToDevice, gp.s));
                    CK(cudaMemcpyAsync(gp.ids, src16 + n_lat, n_id * sizeof(int), cudaMemcpyHostToDevice, gp.s));
                    CK(cudaMemcpyAsync(gp.rw, src16 + n_lat + n_id * 2, n_id * sizeof(float),
                                       cudaMemcpyHostToDevice, gp.s));
                    // Also populate gp.lat so any cold expert with <=8 rows (set_light) reads valid FP32 rows.
                    k::f16_to_f32(gp.lat16, gp.lat, n_lat, gp.s);
                    gp.lat16_cur = gp.lat16;
                } else {
                    CK(cudaMemcpyAsync(gp.lat, hs_req_p, n_lat * sizeof(float), cudaMemcpyHostToDevice, gp.s));
                    CK(cudaMemcpyAsync(gp.ids, hs_req_p + n_lat, n_id * sizeof(int), cudaMemcpyHostToDevice, gp.s));
                    CK(cudaMemcpyAsync(gp.rw, hs_req_p + n_lat + n_id, n_id * sizeof(float), cudaMemcpyHostToDevice,
                                       gp.s));
                    if (gp.lat16 != nullptr) {
                        k::to_f16(gp.lat, lat, T, lat, gp.lat16, lat, gp.s);
                        gp.lat16_cur = gp.lat16;
                    }
                }
                if (!hs_peer_prompt_experts(pl, gp, T, err)) {
                    gp.lat16_cur = nullptr;
                    return false;
                }
                gp.lat16_cur = nullptr;
                CK(cudaMemcpyAsync(hs_y, gp.latout, n_lat * sizeof(float), cudaMemcpyDeviceToHost, gp.s));
                k::set_flag(hs_fack, v, gp.s);
                k::submit(gp.s);
            }
        }
        return true;
    }

    // Peer GPU worker loop for half-chunk ping-pong prompt overlap: runs 2 halves (T0, T1) per MoE layer
    // on disjoint halves of hs_req_p and hs_y so Lead's attention for one half overlaps Peer's cold experts for the other.
    bool hs_peer_forward_pp(int T0, int T1, std::string& err) {
        Gpu& gp = G[(size_t) hs_peer];
        CK(cudaSetDevice(gp.dev));
        const int lat = g.n_lat, nu = g.n_used;
        const size_t ne = (size_t) g.n_expert;
        const bool use_static = hs_host && hs_static_ok && hs_meta_src_h != nullptr && hs_stage_static_env();
        // drain the peer streams on every exit so a later request cannot reuse stale stage metadata
        struct HsPeerDrain {
            Gpu& gp;
            bool enabled;
            ~HsPeerDrain() {
                if (!enabled) return;
                cudaSetDevice(gp.dev);
                gp.lat16_cur = nullptr;
                if (gp.fxst) cudaStreamSynchronize(gp.fxst);
                if (gp.s) cudaStreamSynchronize(gp.s);
            }
        } hs_peer_drain{gp, use_static};
        const bool prefetch_on = [] {
            const char* e = std::getenv("HY4_HS_PROMPT_PREFETCH");
            return e && *e && std::atoi(e) != 0;   // opt-in, default off
        }();
        bool stage_in_use = false;
        for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
            Layer& pl = HSL[(size_t) il];
            int hc = 0;
            const int* map_d = nullptr;
            unsigned long long *src_d = nullptr, *dst_d = nullptr;
            unsigned* nf_d = nullptr;
            if (use_static) {
                const Layer& ll = L[(size_t) il];
                const size_t off = (size_t) il * ne;
                unsigned long long* sh = hs_meta_src_h + off;
                unsigned long long* dh = hs_meta_dst_h + off;
                int* mh = hs_meta_map_h + off;
                unsigned* nfh = hs_meta_nf_h + il;
                map_d = hs_meta_map_d + off;
                src_d = hs_meta_src_d + off;
                dst_d = hs_meta_dst_d + off;
                nf_d = hs_meta_nf_d + il;
                for (size_t e = 0; e < ne; ++e) mh[e] = -1;
                int n = 0;
                for (int e = 0; e < g.n_expert; ++e) {
                    if (ll.slot_of[(size_t) e] >= 0 || pl.slot_of[(size_t) e] >= 0) continue;
                    if ((size_t) il >= fx.hptr_h.size() || fx.hptr_h[(size_t) il].size() <= (size_t) e) {
                        err = "helper split host: prompt host metadata missing at layer " + std::to_string(il);
                        return false;
                    }
                    sh[n] = fx.hptr_h[(size_t) il][(size_t) e];
                    dh[n] = (unsigned long long) (gp.stage + (size_t) n * pl.blob);
                    mh[(size_t) e] = n;
                    ++n;
                }
                *nfh = (unsigned) n;
                hc = n;
                if (hc > 0 && prefetch_on) {
                    if (stage_in_use) CK(cudaStreamWaitEvent(gp.fxst, hs_stage_done, 0));
                    CK(cudaMemcpyAsync(src_d, sh, sizeof(unsigned long long) * (size_t) hc, cudaMemcpyHostToDevice, gp.fxst));
                    CK(cudaMemcpyAsync(dst_d, dh, sizeof(unsigned long long) * (size_t) hc, cudaMemcpyHostToDevice, gp.fxst));
                    CK(cudaMemcpyAsync(nf_d, nfh, sizeof(unsigned), cudaMemcpyHostToDevice, gp.fxst));
                    CK(cudaMemcpyAsync(hs_meta_map_d + off, mh, sizeof(int) * ne, cudaMemcpyHostToDevice, gp.fxst));
                    k::FetchScratch fs = gp.fxs;
                    fs.src = src_d;
                    fs.dst = dst_d;
                    fs.nf = nf_d;
                    k::fetch_copy(fs, pl.blob, fx.blocks, gp.fxst);
                    CK(cudaEventRecord(hs_stage_fetch_ev, gp.fxst));
                }
            }
            for (int h = 0; h < 2; ++h) {
                if (hs_abort.load(std::memory_order_relaxed)) {
                    err = "stopped";
                    return false;
                }
                const int Th = h == 0 ? T0 : T1;
                const size_t r0 = (size_t) h * (size_t) T0;
                const size_t n_lat = (size_t) Th * lat, n_id = (size_t) Th * nu;
                const unsigned v = 1u + (unsigned) ((il - g.n_dense_lead) * 2 + h);
                const float* const req_h = hs_req_p + r0 * (size_t) (lat + 32);
                float* const y_h = hs_y + r0 * (size_t) lat;
                k::wait_flag(hs_freq, v, gp.s);
                const bool wire16 = Th >= 256 && gp.lat16 != nullptr && (pl.tg == iq::kIQ3_XXS || pl.tg == iq::kIQ4_XS);
                gp.lat16_cur = nullptr;
                if (wire16) {
                    const uint16_t* src16 = (const uint16_t*) req_h;
                    CK(cudaMemcpyAsync(gp.lat16, src16, n_lat * sizeof(uint16_t), cudaMemcpyHostToDevice, gp.s));
                    CK(cudaMemcpyAsync(gp.ids, src16 + n_lat, n_id * sizeof(int), cudaMemcpyHostToDevice, gp.s));
                    CK(cudaMemcpyAsync(gp.rw, src16 + n_lat + n_id * 2, n_id * sizeof(float),
                                       cudaMemcpyHostToDevice, gp.s));
                    k::f16_to_f32(gp.lat16, gp.lat, n_lat, gp.s);
                    gp.lat16_cur = gp.lat16;
                } else {
                    CK(cudaMemcpyAsync(gp.lat, req_h, n_lat * sizeof(float), cudaMemcpyHostToDevice, gp.s));
                    CK(cudaMemcpyAsync(gp.ids, req_h + n_lat, n_id * sizeof(int), cudaMemcpyHostToDevice, gp.s));
                    CK(cudaMemcpyAsync(gp.rw, req_h + n_lat + n_id, n_id * sizeof(float), cudaMemcpyHostToDevice, gp.s));
                    if (gp.lat16 != nullptr) {
                        k::to_f16(gp.lat, lat, Th, lat, gp.lat16, lat, gp.s);
                        gp.lat16_cur = gp.lat16;
                    }
                }
                if (!use_static) {
                    if (!hs_peer_prompt_experts(pl, gp, Th, err)) {
                        gp.lat16_cur = nullptr;
                        return false;
                    }
                } else {
                    bool have = false;
                    if (pl.n_res > 0) {
                        if (!experts_sets(pl, gp, Th, err, pl.slot_d, nullptr, pl.n_res, false)) {
                            gp.lat16_cur = nullptr;
                            return false;
                        }
                        have = true;
                    }
                    if (hc > 0) {
                        const size_t off = (size_t) il * ne;
                        if (h == 0 && prefetch_on) CK(cudaStreamWaitEvent(gp.s, hs_stage_fetch_ev, 0));
                        if (h == 0 && !prefetch_on) {
                            CK(cudaMemcpyAsync(src_d, hs_meta_src_h + off, sizeof(unsigned long long) * (size_t) hc,
                                               cudaMemcpyHostToDevice, gp.s));
                            CK(cudaMemcpyAsync(dst_d, hs_meta_dst_h + off, sizeof(unsigned long long) * (size_t) hc,
                                               cudaMemcpyHostToDevice, gp.s));
                            CK(cudaMemcpyAsync(nf_d, hs_meta_nf_h + il, sizeof(unsigned), cudaMemcpyHostToDevice, gp.s));
                            CK(cudaMemcpyAsync(hs_meta_map_d + off, hs_meta_map_h + off, sizeof(int) * ne,
                                               cudaMemcpyHostToDevice, gp.s));
                            k::FetchScratch fs = gp.fxs;
                            fs.src = src_d; fs.dst = dst_d; fs.nf = nf_d;
                            k::fetch_copy(fs, pl.blob, fx.blocks, gp.s);
                        }
                        if (!experts_sets(pl, gp, Th, err, map_d, gp.stage, hc, have)) {
                            gp.lat16_cur = nullptr;
                            return false;
                        }
                        have = true;
                        if (h == 1) {
                            CK(cudaEventRecord(hs_stage_done, gp.s));
                            stage_in_use = true;
                        }
                    }
                    if (!have) {
                        if (!experts_sets(pl, gp, Th, err, pl.slot_d, nullptr, pl.n_res, false)) {
                            gp.lat16_cur = nullptr;
                            return false;
                        }
                    }
                }
                gp.lat16_cur = nullptr;
                CK(cudaMemcpyAsync(y_h, gp.latout, n_lat * sizeof(float), cudaMemcpyDeviceToHost, gp.s));
                k::set_flag(hs_fack, v, gp.s);
                k::submit(gp.s);
            }
        }
        return true;
    }

    bool hs_pp_ffn_front(Layer& l, Gpu& gp, int h, int T0, int Th, unsigned v, std::string& err) {
        const int E = g.n_embd, lat = g.n_lat, sf = l.sh_gate.n, nu = g.n_used;
        const size_t r0 = (size_t) h * (size_t) T0;
        const size_t n_lat = (size_t) Th * lat, n_id = (size_t) Th * nu;
        cudaStream_t s = gp.s;
        float* const x_h = gp.x + r0 * (size_t) g.hc * E;
        float* const cur_h = gp.cur + r0 * (size_t) E;
        float* const latout_h = gp.latout + r0 * (size_t) lat;
        float* const fpost = gp.post + (size_t) (Tc / 2) * (size_t) g.hc;
        float* const req_h = hs_req_p + r0 * (size_t) (lat + 32);

        k::hc_pre(x_h, Th, g.hc, E, l.hcf_fn, l.hcf_scale, l.hcf_base, g.eps, g.hc_eps, g.hc_mag, gp.xf, fpost, s,
                  l.ffn_norm, g.eps, hc_el());
        if (!mm(gp, l.router, gp.xf, E, Th, gp.rl, g.n_expert)) {
            err = "layer " + std::to_string(l.il) + ": router GEMM failed";
            return false;
        }
        k::router(gp.rl, Th, g.n_expert, l.router_b, nu, g.w_norm, g.w_scale, gp.ids, gp.rw, s);
        if (!mm(gp, l.rdown, gp.xf, E, Th, gp.lat, lat)) {
            err = "layer " + std::to_string(l.il) + ": rdown GEMM failed";
            return false;
        }
        const bool wire16 = Th >= 256 && gp.lat16 != nullptr && (l.tg == iq::kIQ3_XXS || l.tg == iq::kIQ4_XS);
        if (wire16) {
            k::to_f16(gp.lat, lat, Th, lat, gp.lat16, lat, s);
            uint16_t* dst16 = (uint16_t*) req_h;
            CK(cudaMemcpyAsync(dst16, gp.lat16, n_lat * sizeof(uint16_t), cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(dst16 + n_lat, gp.ids, n_id * sizeof(int), cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(dst16 + n_lat + n_id * 2, gp.rw, n_id * sizeof(float), cudaMemcpyDeviceToHost, s));
        } else {
            CK(cudaMemcpyAsync(req_h, gp.lat, n_lat * sizeof(float), cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(req_h + n_lat, gp.ids, n_id * sizeof(int), cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(req_h + n_lat + n_id, gp.rw, n_id * sizeof(float), cudaMemcpyDeviceToHost, s));
        }
        k::set_flag(hs_freq, v, s);
        k::submit(s);

        if (!mm_multi(gp, {{&l.sh_gate, gp.gu, (size_t) sf}, {&l.sh_up, gp.gu + (size_t) Th * sf, (size_t) sf}},
                      gp.xf, E, Th, false)) {
            err = "layer " + std::to_string(l.il) + ": shared gate/up GEMM failed";
            return false;
        }
        k::swiglu(gp.gu, gp.gu + (size_t) Th * sf, sf, Th, sf, gp.hd, sf, s);
        if (!mm(gp, l.sh_down, gp.hd, sf, Th, cur_h, E)) {
            err = "layer " + std::to_string(l.il) + ": shared down GEMM failed";
            return false;
        }
        if (l.n_res > 0) {
            gp.lat16_cur = nullptr;
            if (gp.lat16 != nullptr) {
                if (!wire16) k::to_f16(gp.lat, lat, Th, lat, gp.lat16, lat, s);
                gp.lat16_cur = gp.lat16;
            }
            float* const saved_lo = gp.latout;
            gp.latout = latout_h;
            const bool ok_e = experts_sets(l, gp, Th, err, l.slot_d);
            gp.latout = saved_lo;
            gp.lat16_cur = nullptr;
            if (!ok_e) return false;
        }
        return true;
    }

    bool hs_pp_ffn_back(Layer& l, Gpu& gp, int h, int T0, int Th, unsigned v, std::string& err) {
        const int E = g.n_embd, lat = g.n_lat;
        const size_t r0 = (size_t) h * (size_t) T0;
        const size_t n_lat = (size_t) Th * lat;
        cudaStream_t s = gp.s;
        float* const x_h = gp.x + r0 * (size_t) g.hc * E;
        float* const cur_h = gp.cur + r0 * (size_t) E;
        float* const latout_h = gp.latout + r0 * (size_t) lat;
        float* const cpo_h = gp.cpo + r0 * (size_t) lat;
        float* const fpost = gp.post + (size_t) (Tc / 2) * (size_t) g.hc;
        const float* const y_h = hs_y + r0 * (size_t) lat;

        k::wait_flag(hs_fack, v, s);
        if (l.n_res == 0) {
            CK(cudaMemcpyAsync(latout_h, y_h, n_lat * sizeof(float), cudaMemcpyHostToDevice, s));
        } else {
            CK(cudaMemcpyAsync(cpo_h, y_h, n_lat * sizeof(float), cudaMemcpyHostToDevice, s));
            k::add(latout_h, cpo_h, n_lat, s);
        }
        if (!mm(gp, l.rup, latout_h, lat, Th, gp.y, E)) {
            err = "layer " + std::to_string(l.il) + ": rup GEMM failed";
            return false;
        }
        k::add(gp.y, cur_h, (size_t) Th * E, s);
        hc_post_write(gp, x_h, gp.y, Th, fpost, l.post_ffn, -1);
        sst().experts += (int64_t) Th * g.n_used;
        return true;
    }

    bool window_run(const int* ids, int T, int64_t p0, int want, float* logits_out, std::string& err) {
        if (!win_begin(ids, T, p0, err)) return false;
        const int E = g.n_embd, hc = g.hc;
        if (tp > 1) return window_tp(ids, T, p0, want, logits_out, err);

        struct EgJoin {
            Crew* c = nullptr;
            double* tot_ms = nullptr;
            double* last_s = nullptr;
            bool active = false;
            ~EgJoin() {
                if (active && c != nullptr) {
                    c->wait();
                    *tot_ms += *last_s * 1e3;
                }
            }
        } eg_join;
        if (eg_wait) {
            if (!eg_bg) eg_bg = std::make_unique<Crew>(1, 0.025);
            const unsigned w = (eg_win.load(std::memory_order_relaxed) + 1) & 0xffffffu;
            eg_win.store(w, std::memory_order_release);
            eg_bg->start([this, T, p0, w](int) {
                const double t0 = now_s();
                for (int e = 0; e < pk.eg.modules; ++e) {
                    engram_gather(e, T, p0);
                    eg_ready.store((w << 8) | (unsigned) (e + 1), std::memory_order_release);
                }
                eg_last_s = now_s() - t0;
            });
            eg_join = {eg_bg.get(), &st.engram_ms, &eg_last_s, true};
        }

        // Helper split: start the peer GPU worker before queuing Lead's layers; ensure clean abort on any early exit.
        bool hs_running = false;
        const bool do_hs_prof = hs_prof && hs_on && T <= W && g.n_layer <= 44;
        const bool wprof = fx.prof && T <= W && G.size() == 1;
        auto start_hs_peer = [&](bool use_graph) {
            if (!hs_on) return;
            *(volatile unsigned*) hs_freq = 0u;
            *(volatile unsigned*) hs_fack = 0u;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            hs_win_v0 = 0u;
            hs_seq = (unsigned) (g.n_layer - g.n_dense_lead);
            hs_err.clear();
            hs_abort.store(false, std::memory_order_relaxed);
            hs_crew->start([this, T, use_graph](int) {
                bool ok_p = false;
                if (use_graph && T <= W) {
                    Gpu& pgp = G[(size_t) hs_peer];
                    cudaSetDevice(pgp.dev);
                    auto it = hs_peer_graphs.find(T);
                    if (it == hs_peer_graphs.end()) {
                        cudaGraph_t gr = nullptr;
                        cudaGraphExec_t ex = nullptr;
                        if (cudaStreamBeginCapture(pgp.s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                            const bool cap_ok = hs_peer_forward(T, 0u, hs_err);
                            const cudaError_t e1 = cudaStreamEndCapture(pgp.s, &gr);
                            if (cap_ok && e1 == cudaSuccess && gr != nullptr &&
                                cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0) == cudaSuccess) {
                                hs_peer_graphs[T] = ex;
                                it = hs_peer_graphs.find(T);
                            }
                            if (gr) cudaGraphDestroy(gr);
                        }
                        (void) cudaGetLastError();
                    }
                    if (it != hs_peer_graphs.end() && it->second != nullptr) {
                        ok_p = cudaGraphLaunch(it->second, pgp.s) == cudaSuccess;
                    } else {
                        ok_p = hs_peer_forward(T, 0u, hs_err);
                    }
                } else {
                    ok_p = hs_peer_forward(T, 0u, hs_err);
                }
                if (!ok_p) {
                    *(volatile unsigned*) hs_fack = hs_seq + 0x40000000u;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                }
            });
            hs_running = true;
        };
        auto hs_stop = [&](bool ok_lead) {
            if (!hs_running) return;
            hs_running = false;
            if (!ok_lead) {
                hs_abort.store(true, std::memory_order_relaxed);
                *(volatile unsigned*) hs_freq = hs_seq + 0x40000000u;
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }
            hs_crew->wait();
        };

        // Helper split Lead + Peer HIP/CUDA Graph fast path for token windows (T <= W).
        if (hs_graph_on && hs_on && !hs_host && !maya::ablcap::on() && n_seq_ <= 1 && T <= W && want >= 0 && want <= T && !prof && !wprof && !do_hs_prof && !dump &&
            !inject && !mtp_eager && !df.on && !head_tp && G[(size_t) hs_lead].heads_one >= 0) {
            bool all_unwrapped = true;
            for (const Layer& l : L)
                if (l.wrapped()) { all_unwrapped = false; break; }
            const int64_t last_p = p0 + T - 1;
            const bool pool_bnd = ((last_p + 1) / g.ix_kpool) > (p0 / g.ix_kpool);
            if (all_unwrapped && !pool_bnd) {
                const int n_pool = (int) (last_p / g.ix_kpool);
                const int npool_ld = (int) (o.max_ctx / g.ix_kpool + 1);
                const int p_bkt = n_pool == 0 ? 0 : std::min(npool_ld, ((n_pool + 63) / 64) * 64);
                const HsGraphKey key{T, want, p_bkt, ablating()};
                Gpu& lgp = G[(size_t) hs_lead];
                CK(cudaSetDevice(lgp.dev));
                auto it = hs_lead_graphs.find(key);
                if (it == hs_lead_graphs.end()) {
                    if (hs_lead_graphs.size() >= 32) {
                        for (auto& [k2, e2] : hs_lead_graphs)
                            if (e2) cudaGraphExecDestroy(e2);
                        hs_lead_graphs.clear();
                    }
                    hs_win_v0 = 0u;
                    hs_capturing = true;
                    hs_cap_npool = p_bkt;
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t ex = nullptr;
                    bool cap_ok = cudaStreamBeginCapture(lgp.s, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                    if (cap_ok) {
                        cap_ok = cudaMemcpyAsync(lgp.pos, h_pos, sizeof(int) * T, cudaMemcpyHostToDevice, lgp.s) == cudaSuccess &&
                                 cudaMemcpyAsync(lgp.lo, h_pos + Tc, sizeof(int) * T, cudaMemcpyHostToDevice, lgp.s) == cudaSuccess &&
                                 cudaMemcpyAsync(lgp.nk, h_pos + 2 * Tc, sizeof(int) * T, cudaMemcpyHostToDevice, lgp.s) == cudaSuccess &&
                                 cudaMemcpyAsync(lgp.cur, h_x, sizeof(float) * T * E, cudaMemcpyHostToDevice, lgp.s) == cudaSuccess;
                        if (cap_ok) k::expand_streams(lgp.cur, T, hc, E, lgp.x, lgp.s);
                        lgp.hc_part_ready = false;
                        for (size_t li = 0; li < L.size(); ++li) {
                            if (!cap_ok) break;
                            Layer& l = L[li];
                            if (l.eg >= 0 && !engram(l, lgp, T, err)) cap_ok = false;
                            if (cap_ok && !attention(l, lgp, T, p0, err, -1, 0, l.hcf_fn)) cap_ok = false;
                            const float* nfn = (li + 1 < L.size() && L[li + 1].eg < 0 && L[li + 1].gpu == l.gpu)
                                                   ? L[li + 1].hca_fn
                                                   : nullptr;
                            if (cap_ok && !ffn(l, lgp, T, err, -1, 0, nfn)) cap_ok = false;
                        }
                        lgp.hc_part_ready = false;
                        if (cap_ok && !head_tail(ids, T, p0, want, logits_out, err, nullptr, true)) cap_ok = false;
                        const cudaError_t e_end = cudaStreamEndCapture(lgp.s, &gr);
                        if (!cap_ok || e_end != cudaSuccess || gr == nullptr ||
                            cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0) != cudaSuccess) {
                            std::fprintf(stderr, "maya-hy4: INFO helper split graph capture unavailable (fallback eager)\n");
                            hs_graph_on = false;
                            ex = nullptr;
                        }
                        if (gr) cudaGraphDestroy(gr);
                    } else {
                        hs_graph_on = false;
                    }
                    hs_capturing = false;
                    (void) cudaGetLastError();
                    if (ex != nullptr) {
                        hs_lead_graphs[key] = ex;
                        it = hs_lead_graphs.find(key);
                    }
                }
                if (it != hs_lead_graphs.end() && it->second != nullptr) {
                    start_hs_peer(true);
                    CK(cudaGraphLaunch(it->second, lgp.s));
                    if (want > 0)
                        CK(cudaMemcpyAsync(logits_out, lgp.logits, sizeof(float) * want * g.n_vocab,
                                           cudaMemcpyDeviceToHost, lgp.s));
                    for (Layer& l : L)
                        if (l.res > 0) l.hi = std::max(l.hi, p0 + T);
                    sst().experts += (int64_t) T * g.n_used * (g.n_layer - g.n_dense_lead);
                    CK(cudaStreamSynchronize(lgp.s));
                    hs_stop(true);
                    if (!hs_err.empty() && hs_err != "stopped") {
                        err = hs_err;
                        return false;
                    }
                    if (hot.rec || !o.profile_out.empty()) {
                        const int nu = g.n_used, lat = g.n_lat;
                        const bool hs_q8 = (lat & 127) == 0 && (nu & 3) == 0;
                        const size_t ids_off = hs_q8 ? (size_t) T * (size_t) (lat / 4 + lat / 32) : (size_t) T * (size_t) lat;
                        for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
                            const int* r_ids = (const int*) (hs_req_tok + (size_t) il * (size_t) W * (size_t) (lat + 32) + ids_off);
                            if (hot.rec && T == hot.pend_T) {
                                std::copy(r_ids, r_ids + (size_t) T * nu, hot.pend.begin() + (size_t) il * W * nu);
                                hot.pend_on[(size_t) il] = 1;
                            }
                            if (!o.profile_out.empty() && !prof_cnt.empty()) {
                                std::lock_guard<std::mutex> lk(cnt_mu);
                                uint32_t* c = prof_cnt.data() + (size_t) il * g.n_expert;
                                for (int i = 0; i < T * nu; ++i) ++c[r_ids[i]];
                            }
                        }
                    }
                    if (k::errors()) {
                        err = "a kernel failed (above)";
                        return false;
                    }
                    return true;
                }
            }
        }
        // Helper split half-chunk ping-pong prompt overlap: splits prompt chunk T into two halves (T0, T1) so
        // Lead's dense attention for one half overlaps Peer's cold routed experts for the other across all MoE layers.
        if (hs_pp_on && hs_on && !maya::ablcap::on() && T > ta() && ((T + 1) / 2) <= ta() && !prof && !wprof && !do_hs_prof &&
            !dump && !inject && g.n_dense_lead < g.n_layer) {
            const int T0 = T / 2, T1 = T - T0;
            Gpu& gp = G[(size_t) hs_lead];
            CK(cudaSetDevice(gp.dev));
            CK(cudaMemcpyAsync(gp.pos, h_pos, sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, gp.s));
            CK(cudaMemcpyAsync(gp.cur, h_x, sizeof(float) * T * E, cudaMemcpyHostToDevice, gp.s));
            k::expand_streams(gp.cur, T, hc, E, gp.x, gp.s);

            *(volatile unsigned*) hs_freq = 0u;
            *(volatile unsigned*) hs_fack = 0u;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            hs_win_v0 = 0u;
            hs_seq = (unsigned) ((g.n_layer - g.n_dense_lead) * 2);
            hs_err.clear();
            hs_abort.store(false, std::memory_order_relaxed);
            hs_crew->start([this, T0, T1](int) {
                if (!hs_peer_forward_pp(T0, T1, hs_err)) {
                    *(volatile unsigned*) hs_fack = hs_seq + 0x40000000u;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                }
            });
            hs_running = true;

            auto run_attn_half = [&](Layer& l, int h) -> bool {
                const int r0 = h * T0, Th = h == 0 ? T0 : T1;
                float* const sx = gp.x;
                int* const sp = gp.pos;
                gp.x = sx + (size_t) r0 * hc * E;
                gp.pos = sp + r0;
                bool ok_h = true;
                if (l.eg >= 0 && !engram(l, gp, Th, err, r0)) ok_h = false;
                if (ok_h && !attention(l, gp, Th, p0 + r0, err)) ok_h = false;
                gp.x = sx;
                gp.pos = sp;
                return ok_h;
            };
            // Lead dense layers (L[0 .. n_dense_lead-1]) on XTX alone
            for (int il = 0; il < g.n_dense_lead; ++il) {
                Layer& l = L[(size_t) il];
                for (int h = 0; h < 2; ++h) {
                    const int r0 = h * T0, Th = h == 0 ? T0 : T1;
                    float* const sx = gp.x;
                    int* const sp = gp.pos;
                    gp.x = sx + (size_t) r0 * hc * E;
                    gp.pos = sp + r0;
                    const bool ok_d = (l.eg < 0 || engram(l, gp, Th, err, r0)) &&
                                      attention(l, gp, Th, p0 + r0, err) && ffn(l, gp, Th, err);
                    gp.x = sx;
                    gp.pos = sp;
                    if (!ok_d) { hs_stop(false); return false; }
                }
            }
            // MoE layers (L[n_dense_lead .. n_layer-1]) with half-chunk ping-pong overlap
            const int d0 = g.n_dense_lead;
            if (!run_attn_half(L[(size_t) d0], 0) || !hs_pp_ffn_front(L[(size_t) d0], gp, 0, T0, T0, 1u, err)) {
                hs_stop(false);
                return false;
            }
            for (int il = d0; il < g.n_layer; ++il) {
                Layer& l = L[(size_t) il];
                const unsigned v0 = 1u + (unsigned) ((il - d0) * 2);
                const unsigned v1 = v0 + 1u;
                // Overlaps Lead attention(il, h=1) with Peer cold experts(il, h=0)
                if (!run_attn_half(l, 1) || !hs_pp_ffn_back(l, gp, 0, T0, T0, v0, err) ||
                    !hs_pp_ffn_front(l, gp, 1, T0, T1, v1, err)) {
                    hs_stop(false);
                    return false;
                }
                if (il + 1 < g.n_layer) {
                    // Overlaps Lead attention(il+1, h=0) with Peer cold experts(il, h=1)
                    if (!run_attn_half(L[(size_t) (il + 1)], 0)) { hs_stop(false); return false; }
                }
                if (!hs_pp_ffn_back(l, gp, 1, T0, T1, v1, err)) { hs_stop(false); return false; }
                if (il + 1 < g.n_layer) {
                    if (!hs_pp_ffn_front(L[(size_t) (il + 1)], gp, 0, T0, T0, v1 + 1u, err)) {
                        hs_stop(false);
                        return false;
                    }
                }
            }
            if (!head_tail(ids, T, p0, want, logits_out, err)) { hs_stop(false); return false; }
            CK(cudaStreamSynchronize(gp.s));
            hs_stop(true);
            if (!hs_err.empty() && hs_err != "stopped") {
                err = hs_err;
                return false;
            }
            if (k::errors()) {
                err = "a kernel failed (above)";
                return false;
            }
            return true;
        }
        start_hs_peer(false);

        // (HY4_FETCH_PROF=1, one GPU's token windows: the host's time to queue the layers, the GPU's from the first
        //  layer to the head, the wall time - reported at the end)
        const double wh0 = wprof ? now_s() : 0.0;
        if (wprof) {
            if (!fx.pe0) {
                CK(cudaEventCreate(&fx.pe0));
                CK(cudaEventCreate(&fx.pe1));
            }
            CK(cudaEventRecord(fx.pe0, G[0].s));
        }
        const double hsp_t0 = do_hs_prof ? now_s() : 0.0;
        int cur = -1;
        for (size_t li = 0; li < L.size(); ++li) {
            Layer& l = L[li];
            Gpu& gp = G[(size_t) l.gpu];
            if (l.gpu != cur) {
                gp.hc_part_ready = false;
                const bool pos_ok =
                    cudaSetDevice(gp.dev) == cudaSuccess &&
                    (T <= W ? (cudaMemcpyAsync(gp.pos, h_pos, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s) == cudaSuccess &&
                               cudaMemcpyAsync(gp.lo, h_pos + Tc, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s) == cudaSuccess &&
                               cudaMemcpyAsync(gp.nk, h_pos + 2 * Tc, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s) == cudaSuccess)
                            : cudaMemcpyAsync(gp.pos, h_pos, sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, gp.s) == cudaSuccess);
                if (!pos_ok) {
                    err = "GPU " + std::to_string(gp.dev) + ": host-to-device copy failed";
                    hs_stop(false);
                    return false;
                }
                if (cur < 0) {
                    if (cudaMemcpyAsync(gp.cur, h_x, sizeof(float) * T * E, cudaMemcpyHostToDevice, gp.s) !=
                        cudaSuccess) {
                        err = "GPU " + std::to_string(gp.dev) + ": h_x copy failed";
                        hs_stop(false);
                        return false;
                    }
                    k::expand_streams(gp.cur, T, hc, E, gp.x, gp.s);
                } else if (!hand_off(cur, l.gpu, gp.x, G[(size_t) cur].x, sizeof(float) * T * hc * E, err)) {
                    hs_stop(false);
                    return false;
                }
                cur = l.gpu;
            }
            if (do_hs_prof) cudaEventRecord(hs_ev[l.il][0], gp.s);
            const size_t nx = (size_t) T * hc * E;
            if (inject && l.il > 0) {   // (the layer's input: the reference's own)
                const float* r = ref_rows("l_out-" + std::to_string(l.il - 1), nx, T);
                if (r) {
                    cudaMemcpyAsync(gp.x, r, nx * 4, cudaMemcpyHostToDevice, gp.s);
                    cudaStreamSynchronize(gp.s);
                }
            }
            double tp = prof ? (cudaStreamSynchronize(gp.s), now_s()) : 0.0;
            auto lap = [&](const char* what) {
                if (!prof) return;
                cudaStreamSynchronize(gp.s);
                const double t = now_s();
                prof_acc[std::string(what) + (T > W ? " (prompt)" : " (token)")] += t - tp;
                tp = t;
            };
            const int A = (T > W && !maya::ablcap::on()) ? ta() : T;
            if (A < T) {   // (HY4_ATTN_SUB: the attention's rows a sub-chunk at a time - a view of the chunk's)
                wc_reset(true);   // (the layer's matrices decoded once for its sub-chunks)
                for (int r0 = 0; r0 < T; r0 += A) {
                    const int ts = std::min(A, T - r0);
                    Gpu gs = gp;
                    gs.x = gp.x + (size_t) r0 * hc * E;
                    gs.pos = gp.pos + r0;   // (its three arrays Tc apart: the sub-chunk's rows of each)
                    if (l.eg >= 0 && !engram(l, gs, ts, err, r0)) { hs_stop(false); return false; }
                    if (!attention(l, gs, ts, p0 + r0, err)) { hs_stop(false); return false; }
                    if (l.dense && !ffn(l, gs, ts, err)) { hs_stop(false); return false; }
                    gp.eg_armed = gs.eg_armed;
                    gp.pf_early_il = gs.pf_early_il;
                }
                wc_reset(false);
                lap(l.swa ? "attention, window" : "attention, indexed");
                if (!l.dense && !ffn(l, gp, T, err)) { hs_stop(false); return false; }
                lap(l.dense ? "ffn, dense" : "ffn, experts");
                continue;
            }
            if (l.eg >= 0 && !engram(l, gp, T, err)) { hs_stop(false); return false; }
            if (l.eg >= 0) lap("engram");
            if (inject && l.eg >= 0) ref_cmp("engram_out", l.il, gp, gp.x, nx, T);
            if (!attention(l, gp, T, p0, err, -1, 0, l.hcf_fn)) { hs_stop(false); return false; }
            if (do_hs_prof) cudaEventRecord(hs_ev[l.il][1], gp.s);
            lap(l.swa ? "attention, window" : "attention, indexed");
            if (inject) {
                ref_cmp("attn_out", l.il, gp, gp.y, (size_t) T * E, T);
                ref_cmp("hc_attn_out", l.il, gp, gp.x, nx, T);
                const float* r = ref_rows("hc_attn_out-" + std::to_string(l.il), nx, T);   // (the FFN alone)
                if (r) {
                    cudaMemcpyAsync(gp.x, r, nx * 4, cudaMemcpyHostToDevice, gp.s);
                    cudaStreamSynchronize(gp.s);
                }
            }
            const float* next_fn = (li + 1 < L.size() && L[li + 1].eg < 0 && L[li + 1].gpu == l.gpu)
                                       ? L[li + 1].hca_fn
                                       : nullptr;
            if (!ffn(l, gp, T, err, -1, 0, next_fn)) { hs_stop(false); return false; }
            if (do_hs_prof) cudaEventRecord(hs_ev[l.il][5], gp.s);
            lap(l.dense ? "ffn, dense" : "ffn, experts");
            if (inject) {
                ref_cmp("ffn_out", l.il, gp, gp.y, (size_t) T * E, T);
                ref_cmp("l_out", l.il, gp, gp.x, nx, T);
            }
        }
        Gpu& hg = G[(size_t) head_gpu];
        CK(cudaSetDevice(hg.dev));
        if (wprof) {
            CK(cudaEventRecord(fx.pe1, G[0].s));
            fx.p_host += now_s() - wh0;
        }
        if (cur != head_gpu) {   // (the final state and the positions: the head's GPU may hold no layer)
            CK(cudaMemcpyAsync(hg.pos, h_pos, sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, hg.s));
            if (!hand_off(cur, head_gpu, hg.x, G[(size_t) cur].x, sizeof(float) * T * hc * E, err)) {
                hs_stop(false);
                return false;
            }
        }
        if (!head_tail(ids, T, p0, want, logits_out, err)) {
            hs_stop(false);
            return false;
        }
        if (do_hs_prof) cudaEventRecord(hs_ev_end, hg.s);
        const double hsp_tq = do_hs_prof ? (now_s() - hsp_t0) * 1e3 : 0.0;
        if (T <= W && ev_poll_s > 0.0 && hg.ev != nullptr) {
            CK(cudaEventRecord(hg.ev, hg.s));
            k::submit(hg.s);
            const double tw = now_s();
            for (cudaError_t q;;) {
                if ((q = cudaEventQuery(hg.ev)) == cudaErrorNotReady) {
                    if (now_s() - tw < ev_poll_s) {
#if defined(__x86_64__) || defined(__i386__)
                        __builtin_ia32_pause();
#elif defined(_WIN32)
                        YieldProcessor();
#endif
                        continue;
                    }
                    CK(cudaEventSynchronize(hg.ev));
                    break;
                }
                CK(q);
                break;
            }
        } else {
            CK(cudaStreamSynchronize(hg.s));
        }
        hs_stop(true);
        if (do_hs_prof) {
            const int b = T == 1 ? 0 : 1;
            hs_pt[b][7] += (now_s() - hsp_t0) * 1e3;
            hs_pt[b][8] += hsp_tq;
            float ms = 0.0f;
            for (int i = 0; i < g.n_layer; ++i) {
                if (cudaEventElapsedTime(&ms, hs_ev[i][0], hs_ev[i][1]) == cudaSuccess) hs_pt[b][0] += ms;
                if (i >= g.n_dense_lead) {
                    if (cudaEventElapsedTime(&ms, hs_ev[i][1], hs_ev[i][2]) == cudaSuccess) hs_pt[b][1] += ms;
                    if (cudaEventElapsedTime(&ms, hs_ev[i][2], hs_ev[i][3]) == cudaSuccess) hs_pt[b][2] += ms;
                    if (cudaEventElapsedTime(&ms, hs_ev[i][3], hs_ev[i][4]) == cudaSuccess) hs_pt[b][3] += ms;
                    if (cudaEventElapsedTime(&ms, hs_ev[i][4], hs_ev[i][5]) == cudaSuccess) hs_pt[b][4] += ms;
                } else {
                    if (cudaEventElapsedTime(&ms, hs_ev[i][1], hs_ev[i][5]) == cudaSuccess) hs_pt[b][4] += ms;
                }
            }
            if (cudaEventElapsedTime(&ms, hs_ev[g.n_layer - 1][5], hs_ev_end) == cudaSuccess) hs_pt[b][5] += ms;
            CK(cudaSetDevice(G[(size_t) hs_peer].dev));
            CK(cudaStreamSynchronize(G[(size_t) hs_peer].s));
            for (int i = g.n_dense_lead; i < g.n_layer; ++i)
                if (cudaEventElapsedTime(&ms, hs_pev[i][1], hs_pev[i][2]) == cudaSuccess) hs_pt[b][6] += ms;
            CK(cudaSetDevice(hg.dev));
            ++hs_pn[b];
        }
        if (hs_on) {
            if (!hs_err.empty() && hs_err != "stopped") {
                err = hs_err;
                return false;
            }
            // Zero-copy HY4_HOT & --profile-out route capture directly from hs_req_tok after sync!
            if (T <= W && (hot.rec || !o.profile_out.empty())) {
                const int nu = g.n_used, lat = g.n_lat;
                const bool hs_q8 = (lat & 127) == 0 && (nu & 3) == 0;
                const size_t ids_off = hs_q8 ? (size_t) T * (size_t) (lat / 4 + lat / 32) : (size_t) T * (size_t) lat;
                for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
                    const int* r_ids = (const int*) (hs_req_tok + (size_t) il * (size_t) W * (size_t) (lat + 32) + ids_off);
                    if (hot.rec && T == hot.pend_T) {
                        std::copy(r_ids, r_ids + (size_t) T * nu, hot.pend.begin() + (size_t) il * W * nu);
                        hot.pend_on[(size_t) il] = 1;
                    }
                    if (!o.profile_out.empty() && !prof_cnt.empty()) {
                        std::lock_guard<std::mutex> lk(cnt_mu);
                        uint32_t* c = prof_cnt.data() + (size_t) il * g.n_expert;
                        for (int i = 0; i < T * nu; ++i) ++c[r_ids[i]];
                    }
                }
            }
        }
        if (wprof) {
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, fx.pe0, fx.pe1));
            fx.p_gpu += ms * 1e-3;
            fx.p_wall += now_s() - wh0;
            fx.p_tok += T;
        }
        if (k::errors()) {
            err = "a kernel failed (above)";
            return false;
        }
        const bool gpu_tk = cur_samp != nullptr && cur_samp->top_k > 0 && logits_out == nullptr && h_topk != nullptr && want > 0 && want <= W;
        const bool gpu_s = cur_samp != nullptr && cur_samp->top_k <= 0 && logits_out == nullptr && h_samp != nullptr && want > 0 && want <= W;
        topk_n = gpu_tk ? want : 0;
        samps_n = gpu_s ? want : 0;
        tops_n = !gpu_tk && !gpu_s && logits_out == nullptr && h_top != nullptr && want > 0 && want <= W ? want : 0;
        return true;
    }

    // The head, on its GPU's stream (its x the trunk's final state of the window's rows, its pos the positions): every
    // row's final state (hc_head, output_norm) - kept in the ring by position, the MTP block's input a position later -
    // then the wanted rows' logits, and the MTP block over the chunk (its own caches).  Queued, not waited for.
    // (HY4_PP: x_in - a pipelined chunk's final state in pp.hx, stage 1's copy of it; null: hg.x, as before)
    bool head_tail(const int* ids, int T, int64_t p0, int want, float* logits_out, std::string& err,
                   const float* x_in = nullptr, bool skip_d2h = false, bool hcur_ready = false) {
        const int E = g.n_embd, hc = g.hc;
        Gpu& hg = G[(size_t) head_gpu];
        bool out_pre = false;
        if (!hcur_ready) {
            k::hc_head(x_in ? x_in : hg.x, T, hc, E, hh_fn, hh_scale, hh_base, g.eps, g.hc_eps, hg.hcur, hg.s, hc_el());
            dbg("hc_head", -1, hg, hg.hcur + (size_t) (T - 1) * E, 1, E);
            out_pre = k::rmsnorm(
                hg.hcur, E, T, E, out_norm, g.eps, hg.hcur, E, hg.s,
                q8o(q8f(T) && want == T && out.type != kBF16 && out.type != kF32, hg.xq, hg.xd));
            dbg("result_norm", -1, hg, hg.hcur + (size_t) (T - 1) * E, 1, E);
        }
        k::store_rows(hg.hcur, T, E, hring, ring, hg.pos, hg.s);
        if (want > 0 && head_tp) {   // (its rows of the head: the members' beside it - member_head)
            const int r0 = tp * head_rows, nr = g.n_vocab - r0;
            if (!mm(hg, out, hg.hcur + (size_t) (T - want) * E, E, want, hg.logits, (size_t) nr, 1.0f, out_pre)) {
                err = "output head: a GEMV the kernels do not take";
                return false;
            }
            if (cur_samp != nullptr && cur_samp->top_k > 0 && logits_out == nullptr && h_topk != nullptr) {
                k::row_topk_part(hg.logits, want, nr, (size_t) nr, r0, cur_samp->top_k, h_topk + (size_t) tp * W * 130, hg.s);
            } else if (cur_samp != nullptr && logits_out == nullptr && h_samp != nullptr) {
                k::row_sample_part(hg.logits, want, nr, (size_t) nr, r0, cur_samp->temperature, cur_samp->seed,
                                   last_samp_drafts, h_samp + (size_t) tp * W * 8, hg.s);
            } else {
                if (h_top) k::row_top(hg.logits, want, nr, (size_t) nr, r0, h_top + (size_t) tp * W * 2, hg.s);
                // (the rows' parts in one copy: the host's rows n_vocab apart, the device's nr; skipped when greedy caller passes nullptr)
                if (logits_out != nullptr)
                    CK(cudaMemcpy2DAsync(logits_out + r0, sizeof(float) * g.n_vocab, hg.logits, sizeof(float) * nr,
                                         sizeof(float) * nr, (size_t) want, cudaMemcpyDeviceToHost, hg.s));
            }
        } else if (want > 0) {
            if (!mm(hg, out, hg.hcur + (size_t) (T - want) * E, E, want, hg.logits, g.n_vocab, 1.0f,
                    out_pre && want == T)) {
                err = "output head: a GEMV the kernels do not take";
                return false;
            }
            dbg("result_output", -1, hg, hg.logits, (size_t) want, g.n_vocab);
            if (dump) {
                std::vector<float> lr((size_t) g.n_vocab);
                cudaMemcpy(lr.data(), hg.logits + (size_t) (want - 1) * g.n_vocab, lr.size() * 4, cudaMemcpyDeviceToHost);
                std::fprintf(stderr, "DUMP logits[last] %.4f %.4f %.4f ... %.4f %.4f %.4f\n", lr[0], lr[1], lr[2],
                             lr[lr.size() - 3], lr[lr.size() - 2], lr[lr.size() - 1]);
            }
            if (cur_samp != nullptr && cur_samp->top_k > 0 && logits_out == nullptr && h_topk != nullptr) {
                k::row_topk_part(hg.logits, want, g.n_vocab, g.n_vocab, 0, cur_samp->top_k, h_topk, hg.s);
            } else if (cur_samp != nullptr && logits_out == nullptr && h_samp != nullptr) {
                k::row_sample_part(hg.logits, want, g.n_vocab, g.n_vocab, 0, cur_samp->temperature, cur_samp->seed,
                                   last_samp_drafts, h_samp, hg.s);
            } else if (logits_out == nullptr && h_top != nullptr) {
                k::row_top(hg.logits, want, g.n_vocab, g.n_vocab, 0, h_top, hg.s);
            } else if (!skip_d2h && logits_out != nullptr) {
                CK(cudaMemcpyAsync(logits_out, hg.logits, sizeof(float) * want * g.n_vocab, cudaMemcpyDeviceToHost, hg.s));
            }
        }
        if (M.mtp && (T > W || mtp_eager)) {
            if (p0 > mtp_done && !mtp_catch_up(p0, err)) return false;
            mtp_settle();   // (mtp_hin and hm.pos rewritten below: the queued pass first)
            // the MTP block's input rows: the state a position before each token (the first: the ring's, the rest: this
            // chunk's own rows shifted by one)
            const size_t rb = sizeof(float) * E;
            if (p0 == 0) CK(cudaMemsetAsync(mtp_hin, 0, rb, hg.s));
            else CK(cudaMemcpyAsync(mtp_hin, hring + (size_t) ((p0 - 1) % ring) * E, rb, cudaMemcpyDeviceToDevice, hg.s));
            if (T > 1) CK(cudaMemcpyAsync(mtp_hin + E, hg.hcur, rb * (T - 1), cudaMemcpyDeviceToDevice, hg.s));
            const double tm = prof ? (cudaStreamSynchronize(hg.s), now_s()) : 0.0;
            if (mtp_async && T > W) {   // (its own scratch and stream, queued by its thread: beside the next chunk)
                CK(cudaMemcpyAsync(hm.pos, hg.pos, sizeof(int) * 3 * Tc, cudaMemcpyDeviceToDevice, hg.s));
                CK(cudaEventRecord(ev_hin, hg.s));
                k::submit(hg.s);   // (AMD under Windows: the MTP pass's stream waits for this on the GPU)
                mtp_ids.assign(ids, ids + T);
                mtp_pending = true;
                mtp_crew->start([this, T, p0](int) {
                    cudaSetDevice(hm.dev);
                    cudaStreamWaitEvent(hm.s, ev_hin, 0);
                    std::string e2;
                    if (!mtp_forward(mtp_ids.data(), T, p0, 0, e2, nullptr, &hm)) mtp_err = e2;
                    cudaEventRecord(ev_mtp, hm.s);
                    k::submit(hm.s);   // (AMD under Windows: the head's stream waits for it on the GPU, no host wait)
                });
                if (p0 <= mtp_done) mtp_done = std::max(mtp_done, p0 + T);
                return true;
            }
            if (!mtp_forward(ids, T, p0, 0, err)) return false;
            if (p0 <= mtp_done) mtp_done = std::max(mtp_done, p0 + T);
            if (prof) {
                cudaStreamSynchronize(hg.s);
                prof_acc[std::string("mtp, cache") + (T > W ? " (prompt)" : " (token)")] += now_s() - tm;
            }
        }
        return true;
    }

    // ------------------------------------------------------------ HY4_PP: pipelined prompt chunks
    // (docs/HY4_PP.md) A prompt of two chunks or more on a layer split over exactly two GPUs - the first one's layers
    // a prefix of L, the head and the MTP block on it - runs as a two-stage pipeline: thread A (forward's caller)
    // queues stage 0 (GPU a's layers) of chunk k, then the head of chunk k - 1; thread B (pp_worker, made at the first
    // such forward and kept) queues stage 1 (GPU b's layers) of chunk k - 1 beside it.  Every kernel reads the inputs
    // it reads in the serial loop and each GPU's stream holds its work in the serial loop's order - only the host's
    // interleaving of the two GPUs changes - so the same bits.  HY4_PP unset, or a gate false: the serial loop.
    struct Pp {
        bool on = false, eg_two = false;
        unsigned said = 0;               // (the serial loop's reasons already noted on stderr, a bit each - pp_note)
        int g0 = -1, g1 = -1;            // (the stages' GPUs: indexes into G)
        size_t split = 0;                // (L[split]: stage 1's first layer)
        float* hx = nullptr;             // (the head GPU's copy of stage 1's final state, [Tc][hc][E])
        size_t hx_b = 0, host_b = 0;     // (its bytes; the pinned bytes PP added)
        int* pos[3] = {nullptr, nullptr, nullptr};
        int* cpos = nullptr;
        uint8_t* eg2 = nullptr;
        float *valid2 = nullptr, *egs2 = nullptr;
        std::vector<void*> pinned;       // (PP's own pinned buffers, freed with the engine)
        cudaEvent_t ev_s0[2] = {}, ev_copied[2] = {}, ev_out[2] = {}, ev_head[2] = {};
        std::vector<int> cT;
        std::vector<int64_t> cp0;
        int ready = -1, copied = -1, out = -1, headq = -1;
        long job = 0, job_done = 0;
        bool quit = false, fail = false, b_live = false;
        std::string err;
        std::mutex mu;
        std::condition_variable cv;
        std::thread th;
    } pp;
    int eg_wslot = 0;                    // (HY4_PP: the Engram set the lookups write - engram_row)
    const int* pp_hpos = nullptr;        // (HY4_PP: the head's chunk's positions - mtp_catch_up)
    // (HY4_PP) at the load's end, after the warm-up: the gates that hold for the whole run, the buffers, one INFO
    // line.  HY4_PP unset: nothing (no line), the serial loop
    bool pp_init(std::string& err) {
        const char* env = std::getenv("HY4_PP");
        if (!env || !*env) return true;
        auto off = [&](const std::string& why) {
            pp_release();
            info.push_back("INFO PP: off (" + why + ")");
            return true;
        };
        if (std::atoi(env) == 0) return off("HY4_PP=" + std::string(env));
        if (n_seq_ > 1) return off("--parallel N (one decode loop for every conversation)");
        if (tp > 1) return off("tensor parallel");
        if (Tc <= W) return off("no prompt chunks (--chunk at the token window)");
        int a = -1, b = -1;
        size_t split = 0;
        bool order = true;
        for (size_t i = 0; i < L.size(); ++i) {
            const int gi = L[i].gpu;
            if (i == 0) a = gi;
            else if (b < 0 && gi != a) b = gi, split = i;
            else if (b >= 0 && gi != b) order = false;
        }
        if (a < 0 || b < 0) return off("the layers on one GPU");
        if (!order) return off("not two layer GPUs, the first one's layers a prefix of the trunk, the rest the second's");
        if (head_gpu != a) return off("the head not on the first stage's GPU");
        if (spill()) return off("KV spill");
        if (prof || dump || inject || eg_dump) return off("HY4_PROF / HY4_DUMP / HY4_INJECT / HY4_EG_DUMP");
        if (df.on) return off("the DFly2 drafter");
        if (G.size() > 2) return off("more than two GPUs");
        if (vis) return off("a vision tower is loaded");
        // (HY4_PP: PP copies G[a].x <-> G[b].x directly with cudaMemcpyPeerAsync; the serial path routes a hand-off
        //  through host memory where peer_setup found the peer/driver copy unsafe, forced off, wrong or IOMMU-hit
        //  (xfer kXHost).  PP has no host-staged path, so it refuses unless both directions are a tested non-host
        //  transfer - a peer (kXPeer) or driver (kXDriver) copy whose test copy arrived right)
        {
            const size_t n = G.size();
            if (xfer.empty() || xfer[(size_t) a * n + (size_t) b] == kXHost ||
                xfer[(size_t) b * n + (size_t) a] == kXHost)
                return off("the GPU-to-GPU handoff uses host staging, not a tested peer/driver copy");
        }
        Gpu& ga = G[(size_t) a];
        Gpu& gb = G[(size_t) b];
        const size_t E = (size_t) g.n_embd, hc = (size_t) g.hc;
        pp.hx_b = (size_t) Tc * hc * E * sizeof(float);
        // hx: its own allocation on the head GPU, from the VRAM the plan left free (never from the decode placement),
        // keeping HY4_PP_KEEP_MB (256 MB default) free
        {
            CK(cudaSetDevice(ga.dev));
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            const char* km = std::getenv("HY4_PP_KEEP_MB");
            const size_t keep = (size_t) std::max(0, km && *km ? std::atoi(km) : 256) << 20;
            char why[200];
            if (fr < pp.hx_b + keep) {
                std::snprintf(why, sizeof why, "GPU %d: %.0f MB free, hx needs %.0f MB and %.0f MB kept free - "
                              "HY4_PP_KEEP_MB", ga.dev, fr / 1048576.0, pp.hx_b / 1048576.0, keep / 1048576.0);
                return off(why);
            }
            void* p = nullptr;
            if (cudaMalloc(&p, pp.hx_b) != cudaSuccess) {
                (void) cudaGetLastError();
                std::snprintf(why, sizeof why, "GPU %d: hx's %.0f MB not allocated", ga.dev, pp.hx_b / 1048576.0);
                return off(why);
            }
            pp.hx = (float*) p;
        }
        // the pinned buffers: 2 more position slots, the catch-up's, stage 1's FFN buffers (as stage 0's), the Engram
        // rows' second set where stage 1 holds an Engram layer
        bool part1 = false;
        for (size_t i = split; i < L.size(); ++i) {
            part1 = part1 || L[i].partial();
            pp.eg_two = pp.eg_two || L[i].eg >= 0;
        }
        bool okp = true;
        auto pin = [&](auto*& p, size_t bytes) {
            void* v = nullptr;
            if (!okp || cudaMallocHost(&v, bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                okp = false;
                return;
            }
            pp.pinned.push_back(v);
            pp.host_b += bytes;
            p = (std::remove_reference_t<decltype(p)>) v;
        };
        pp.pos[0] = h_pos;
        pin(pp.pos[1], sizeof(int) * 3 * Tc);
        pin(pp.pos[2], sizeof(int) * 3 * Tc);
        pin(pp.cpos, sizeof(int) * 3 * Tc);
        const StageHost& s0 = sh[0];
        StageHost& s1 = sh[1];
        if (s0.h_ids) pin(s1.h_ids, sizeof(int) * Tc * 16);
        if (part1) {
            if (s0.h_w) pin(s1.h_w, sizeof(float) * Tc * 16);
            if (s0.h_lat) pin(s1.h_lat, sizeof(float) * Tc * g.n_lat);
            if (s0.h_cpu) pin(s1.h_cpu, sizeof(float) * Tc * g.n_lat);
            if (s0.h_pmap) pin(s1.h_pmap, sizeof(int) * g.n_expert);
            if (s0.h_stage) pin(s1.h_stage, stage_blob * kStage);
        }
        if (pp.eg_two) {
            const size_t egb = (size_t) std::max(1, pk.eg.modules) * Tc * std::max(1, pk.eg.cols()) *
                               std::max(1, pk.eg.head_dim) * eg_elem_bytes();
            pin(pp.eg2, egb);
            pin(pp.valid2, sizeof(float) * Tc);
            if (h_egs) pin(pp.egs2, sizeof(float) * (size_t) pk.eg.modules * Tc * pk.eg.cols());
        }
        if (!okp) return off("pinned host memory for stage 1's buffers not given");
        for (int j = 0; j < 2; ++j) {
            CK(cudaSetDevice(ga.dev));
            CK(cudaEventCreateWithFlags(&pp.ev_s0[j], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&pp.ev_head[j], cudaEventDisableTiming));
            CK(cudaSetDevice(gb.dev));
            CK(cudaEventCreateWithFlags(&pp.ev_copied[j], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&pp.ev_out[j], cudaEventDisableTiming));
        }
        CK(cudaSetDevice(G[(size_t) head_gpu].dev));
        pp.g0 = a;
        pp.g1 = b;
        pp.split = split;
        pp.on = true;
        char buf[400];
        std::snprintf(buf, sizeof buf, "INFO PP: on (stage 0 = GPU %d layers %d-%d + head, stage 1 = GPU %d layers %d-%d, "
                      "hx %.0f MB own allocation, host stage-1 buffers %.0f MB)", ga.dev, L[0].il, L[split - 1].il,
                      gb.dev, L[split].il, L.back().il, pp.hx_b / 1048576.0, pp.host_b / 1048576.0);
        info.push_back(buf);
        return true;
    }
    // (HY4_PP) the buffers back (a gate failed at the load, or the engine's end) - thread B stopped first
    void pp_release() {
        pp_stop();
        pp.on = false;
        if (pp.hx) {
            cudaSetDevice(G[(size_t) head_gpu].dev);
            cudaFree(pp.hx);
        }
        pp.hx = nullptr;
        for (void* p : pp.pinned) cudaFreeHost(p);
        pp.pinned.clear();
        pp.host_b = 0;
        for (int j = 0; j < 2; ++j)
            for (cudaEvent_t* e : {&pp.ev_s0[j], &pp.ev_copied[j], &pp.ev_out[j], &pp.ev_head[j]})
                if (*e) {
                    cudaEventDestroy(*e);
                    *e = nullptr;
                }
        pp.pos[0] = pp.pos[1] = pp.pos[2] = pp.cpos = nullptr;
        pp.eg2 = nullptr;
        pp.valid2 = pp.egs2 = nullptr;
        pp.eg_two = false;
        if (sh[1].h_pmap2) cudaFreeHost(sh[1].h_pmap2);   // (HY4_STREAM_PIPE's, made at its first use)
        sh[1] = StageHost();
    }
    // (HY4_PP: the engine's end - for good: quit stays set, every wait wakes on it, no forward pipelines after.
    //  pp.th is read and written under pp.mu alone - pp_forward makes it there: moved out under the lock, joined after)
    void pp_stop() {
        std::thread th;
        {
            std::lock_guard<std::mutex> lk(pp.mu);
            pp.quit = true;
            th = std::move(pp.th);
        }
        pp.cv.notify_all();
        if (th.joinable()) th.join();
    }
    // (HY4_PP) Model::forward's chunks of n tokens, as its loop makes them: the last the last min(n, Tc) tokens, the
    // ones before it Tc each - the one before the last maybe short (n = 4097: 1 then 4096)
    static void pp_chunks(int n, int Tc, std::vector<int>& cT) {
        cT.clear();
        const int last = std::min(n, Tc), head = n - last;
        for (int done = 0; done < n;) {
            const int T = done < head ? std::min(Tc, head - done) : last;
            cT.push_back(T);
            done += T;
        }
    }
    // (HY4_PP: a reason a forward takes the serial loop - on stderr once a process; false)
    bool pp_note(int bit, const char* why) {
        if (!(pp.said & (1u << bit))) {
            pp.said |= 1u << bit;
            std::fprintf(stderr, "maya-hy4: PP: %s\n", why);
        }
        return false;
    }
    // (HY4_PP) this forward pipelined: the load's gates (pp.on) and the forward's own - two chunks or more, every one a
    // prompt chunk (more than W rows), no picture, no KV spill, and nothing a stage's timing may move: the prompt
    // route's rates known, the CPU lane's 4-bit copies settled.  (pp_check: the decision alone - -1 pipelined, -2 not
    //  (quietly), else the note's bit and *why; pp_go: the forward's, the note once)
    int pp_check(int n, const char** why) const {
        if (!pp.on || n <= Tc || !imgs.empty() || spill()) return -2;
        std::vector<int> cT;
        pp_chunks(n, Tc, cT);
        for (int T : cT)
            if (T <= W) {
                *why = "prompts with a chunk of the token window's rows or fewer (a few tokens past a chunk) in the "
                       "serial loop";
                return 0;
            }
        if (route.any && route.mode == 0) {
            *why = "prompts in the serial loop while the prompt route is measured";
            return 1;
        }
        if (q4x_builder.joinable() && !q4x_over.load()) {
            *why = "prompts in the serial loop while the 4-bit builder runs (HY4_Q4X=0 to allow PP)";
            return 2;
        }
        if (q4x_adaptive && !q4x_decided) {
            *why = "prompts in the serial loop until the 4-bit copies' trial is decided (HY4_Q4X=0 to allow PP)";
            return 3;
        }
        return -1;
    }
    bool pp_go(int n) {
        const char* why = nullptr;
        const int c = pp_check(n, &why);
        if (c >= 0) return pp_note(c, why);
        return c == -1;
    }
    bool pp_would(int n) {
        const char* why = nullptr;
        return pp_check(n, &why) == -1;
    }
    // (HY4_PP) the handshakes: wait until c reaches k (false: a side failed, or the engine stops), post c = k, a
    // side's failure
    bool pp_wait(const int& c, int k) {
        std::unique_lock<std::mutex> lk(pp.mu);
        pp.cv.wait(lk, [&] { return c >= k || pp.fail || pp.quit; });
        return !pp.fail && !pp.quit;
    }
    void pp_post(int& c, int k) {
        {
            std::lock_guard<std::mutex> lk(pp.mu);
            c = k;
        }
        pp.cv.notify_all();
    }
    void pp_failed(const std::string& e) {
        {
            std::lock_guard<std::mutex> lk(pp.mu);
            pp.fail = true;
            if (pp.err.empty()) pp.err = e;
        }
        pp.cv.notify_all();
    }
    // (HY4_PP: stage s's layers of chunk k, on its GPU's stream - window_run()'s layer loop for them, the entry hop
    //  the caller's)
    bool pp_layers(int s, int k, std::string& err) {
        const int T = pp.cT[(size_t) k];
        const int64_t p0 = pp.cp0[(size_t) k];
        Gpu& gp = G[(size_t) (s ? pp.g1 : pp.g0)];
        sh[s].eg_slot = pp.eg_two ? (k & 1) : 0;
        const size_t a = s ? pp.split : 0, b = s ? L.size() : pp.split;
        gp.hc_part_ready = false;
        for (size_t i = a; i < b; ++i) {
            Layer& l = L[i];
            if (l.eg >= 0 && !engram(l, gp, T, err)) return false;   // (its lookups done: win_begin waited for them)
            if (!attention(l, gp, T, p0, err, -1, 0, l.hcf_fn)) return false;
            const float* next_fn = (i + 1 < b && L[i + 1].eg < 0 && L[i + 1].gpu == l.gpu) ? L[i + 1].hca_fn : nullptr;
            if (!ffn(l, gp, T, err, -1, 0, next_fn)) return false;
        }
        gp.hc_part_ready = false;
        return true;
    }
    // (HY4_PP) thread B: stage 1 of each chunk - G[a].x's copy (its stream after stage 0's), the layers, the final
    // state into hx (after the head of the chunk before read it)
    bool pp_chunk1(int k, std::string& err) {
        if (!pp_wait(pp.ready, k)) return false;
        const int T = pp.cT[(size_t) k], E = g.n_embd, hc = g.hc;
        Gpu& ga = G[(size_t) pp.g0];
        Gpu& gb = G[(size_t) pp.g1];
        CK(cudaSetDevice(gb.dev));
        CK(cudaMemcpyAsync(gb.pos, pp.pos[k % 3], sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, gb.s));
        CK(cudaStreamWaitEvent(gb.s, pp.ev_s0[k & 1], 0));
        CK(cudaMemcpyPeerAsync(gb.x, gb.dev, ga.x, ga.dev, sizeof(float) * T * hc * E, gb.s));
        CK(cudaEventRecord(pp.ev_copied[k & 1], gb.s));
        pp_post(pp.copied, k);
        if (!pp_layers(1, k, err)) return false;
        CK(cudaSetDevice(gb.dev));
        if (k >= 1) {
            if (!pp_wait(pp.headq, k - 1)) return false;
            CK(cudaStreamWaitEvent(gb.s, pp.ev_head[(k - 1) & 1], 0));
        }
        CK(cudaMemcpyPeerAsync(pp.hx, ga.dev, gb.x, gb.dev, sizeof(float) * T * hc * E, gb.s));
        CK(cudaEventRecord(pp.ev_out[k & 1], gb.s));
        pp_post(pp.out, k);
        return true;
    }
    void pp_worker() {
        t_pp_stage = 1;
        unpin_this_thread();
        std::unique_lock<std::mutex> lk(pp.mu);
        for (;;) {
            pp.cv.wait(lk, [&] { return pp.quit || pp.job != pp.job_done; });
            if (pp.quit) {   // (a job still pending: cancelled - thread A's last wait ends, its forward fails)
                if (pp.job != pp.job_done) {
                    pp.fail = true;
                    if (pp.err.empty()) pp.err = "PP: stopped (the engine's end)";
                    pp.job_done = pp.job;
                }
                pp.b_live = false;
                pp.cv.notify_all();
                return;
            }
            const long job = pp.job;
            const int N = (int) pp.cT.size();
            lk.unlock();
            std::string e;
            bool ok = true;
            for (int k = 0; ok && k < N; ++k) ok = pp_chunk1(k, e);
            lk.lock();
            if (!ok) {
                pp.fail = true;
                if (pp.err.empty() && !e.empty()) pp.err = e;
            }
            pp.job_done = job;
            pp.cv.notify_all();
        }
    }
    // (HY4_PP) Model::forward's chunks pipelined: thread A's side - for chunk k its host part (win_begin), stage 0,
    // then the head of chunk k - 1; the last chunk's head after the loop, then the head's stream drained.  end and
    // st.tokens moved at the end past the chunks whose heads were seen done (ok_n)
    bool pp_forward(const int* ids, int n, int64_t pos0, int want, float* logits_out, std::string& err) {
        const int E = g.n_embd, hc = g.hc;
        (void) hc;
        std::vector<int> cT, off;
        std::vector<int64_t> cp0;
        pp_chunks(n, Tc, cT);
        for (int k = 0, done = 0; k < (int) cT.size(); done += cT[(size_t) k++]) {
            off.push_back(done);
            cp0.push_back(pos0 + done);
        }
        const int N = (int) cT.size();
        int ok_n = 0;
        const double t_pp = now_s();
        {
            // (thread B made and published in one critical section with the quit check)
            bool made = false;
            {
                std::lock_guard<std::mutex> lk(pp.mu);
                if (pp.quit) {
                    err = "PP: stopped (the engine's end)";
                    return false;
                }
                if (!pp.th.joinable()) {
                    pp.b_live = true;
                    pp.th = std::thread([this] { pp_worker(); });
                    made = true;
                }
            }
            if (made)
                std::fprintf(stderr, "maya-hy4: PP: thread B started\n");
        }
        {
            std::lock_guard<std::mutex> lk(pp.mu);
            if (pp.quit || !pp.b_live) {
                err = "PP: stopped (the engine's end)";
                return false;
            }
        }
        pp_live.store(true);
        {
            std::lock_guard<std::mutex> lk(pp.mu);
            pp.cT = cT;
            pp.cp0 = cp0;
            pp.ready = pp.copied = pp.out = pp.headq = -1;
            pp.fail = false;
            pp.err.clear();
            ++pp.job;
        }
        pp.cv.notify_all();
        Gpu& ga = G[(size_t) pp.g0];
        Gpu& hg = G[(size_t) head_gpu];
        auto stage0 = [&](int k) -> bool {
            const int T = cT[(size_t) k];
            CK(cudaSetDevice(ga.dev));
            if (k >= 1) CK(cudaEventSynchronize(pp.ev_s0[(k - 1) & 1]));
            if (k >= 2 && pp.eg_two) CK(cudaEventSynchronize(pp.ev_out[k & 1]));
            eg_wslot = pp.eg_two ? (k & 1) : 0;
            if (!win_begin(ids + off[(size_t) k], T, cp0[(size_t) k], err, pp.pos[k % 3])) return false;
            if (k >= 1) {
                if (!pp_wait(pp.copied, k - 1)) return false;
                CK(cudaSetDevice(ga.dev));
                CK(cudaStreamWaitEvent(ga.s, pp.ev_copied[(k - 1) & 1], 0));
            }
            CK(cudaMemcpyAsync(ga.pos, pp.pos[k % 3], sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, ga.s));
            CK(cudaMemcpyAsync(ga.cur, h_x, sizeof(float) * T * E, cudaMemcpyHostToDevice, ga.s));
            k::expand_streams(ga.cur, T, g.hc, E, ga.x, ga.s);
            if (!pp_layers(0, k, err)) return false;
            CK(cudaSetDevice(ga.dev));
            CK(cudaEventRecord(pp.ev_s0[k & 1], ga.s));
            pp_post(pp.ready, k);
            return true;
        };
        auto head_k = [&](int k, int w) -> bool {
            if (!pp_wait(pp.out, k)) return false;
            CK(cudaSetDevice(hg.dev));
            if (k >= 1) {
                CK(cudaEventSynchronize(pp.ev_head[(k - 1) & 1]));
                if (k::errors()) {
                    err = "a kernel failed (above)";
                    return false;
                }
                ok_n = k;
            }
            CK(cudaStreamWaitEvent(hg.s, pp.ev_out[k & 1], 0));
            int* const hp = pp.pos[k % 3];
            CK(cudaMemcpyAsync(hg.pos, hp, sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, hg.s));
            pp_hpos = hp;
            const bool okh = head_tail(ids + off[(size_t) k], cT[(size_t) k], cp0[(size_t) k], w, logits_out, err, pp.hx);
            pp_hpos = nullptr;
            if (!okh) return false;
            CK(cudaSetDevice(hg.dev));
            CK(cudaEventRecord(pp.ev_head[k & 1], hg.s));
            pp_post(pp.headq, k);
            return true;
        };
        auto run = [&]() -> bool {
            for (int k = 0; k < N; ++k) {
                if (!stage0(k)) return false;
                if (k >= 1 && !head_k(k - 1, 0)) return false;
                if (k::errors()) {
                    err = "a kernel failed (above)";
                    return false;
                }
            }
            if (!head_k(N - 1, want)) return false;
            CK(cudaSetDevice(hg.dev));
            CK(cudaStreamSynchronize(hg.s));
            if (k::errors()) {
                err = "a kernel failed (above)";
                return false;
            }
            ok_n = N;
            return true;
        };
        bool ok = run();
        if (!ok) pp_failed(err);
        {
            std::unique_lock<std::mutex> lk(pp.mu);
            pp.cv.wait(lk, [&] { return pp.job_done == pp.job || !pp.b_live; });
            if (pp.fail || pp.job_done != pp.job) ok = false;
            if (!ok && !pp.err.empty()) err = pp.err;
        }
        if (!ok) {
            for (int gi : {pp.g0, pp.g1}) {
                Gpu& gq = G[(size_t) gi];
                cudaSetDevice(gq.dev);
                cudaStreamSynchronize(gq.s);
            }
            cudaSetDevice(hg.dev);
            if (err.empty()) err = "PP: stopped";
        }
        pp_live.store(false);
        eg_wslot = 0;
        sh[0].eg_slot = 0;
        pp_hpos = nullptr;
        Stats& s1 = sh[1].st;   // (stage 1's counts into the engine's)
        st.engram_ms += s1.engram_ms;
        st.experts += s1.experts;
        st.cpu_experts += s1.cpu_experts;
        st.cpu_ms += s1.cpu_ms;
        st.streamed += s1.streamed;
        st.stream_ms += s1.stream_ms;
        s1 = Stats();
        for (int k = 0; k < ok_n; ++k) {   // (the serial loop's end and st.tokens: the chunks seen done)
            end = cp0[(size_t) k] + cT[(size_t) k];
            st.tokens += cT[(size_t) k];
        }
        // (HY4_PP: the serial path hashes a window's logits in window(), the wrapper this forward does not go
        //  through - the last chunk's `want` rows (the only chunk with want > 0, as the serial loop's last window)
        //  fed to the same HY4_LOGIT_HASH hook, the same rows in the same order, so PP0 and PP1 print the same hash
        //  and row count; the head's logits_out is host-synced by run()'s final cudaStreamSynchronize(hg.s))
        if (ok && logit_hash && want > 0 && logits_out != nullptr) {
            const size_t nh = (size_t) want * g.n_vocab;
            for (size_t i = 0; i < nh; ++i) {
                uint32_t b;
                std::memcpy(&b, logits_out + i, 4);
                lh_sum = (lh_sum ^ b) * 1099511628211ull;
            }
            lh_rows += want;
        }
        if (ok)
            std::fprintf(stderr, "maya-hy4: PP: forward n=%d chunks=%d pipelined, %.1f ms\n", n, N,
                         (now_s() - t_pp) * 1e3);
        return ok;
    }

    // ------------------------------------------------------------ tensor parallel's forward
    // member m's partial gp.y [T][E] to the host (sync v), then the members' sum back into gp.y
    void all_reduce(int m, Gpu& gp, int T, unsigned v, const Layer* pf = nullptr, int pf_kind = 0) {
        all_reduce(m, gp, gp.y, (size_t) T * g.n_embd, v, true, pf, pf_kind, T);
    }
    // ... of n floats at buf (in place)
    // (rows: n is rows of E - a prompt chunk's sum then goes by blocks of rows; pf: the layer whose sum this is, for
    //  the prefetch queued behind the partial - pf_kind 1: its FFN's matrices, 2: the next layer's attention's)
    //  plus: buf + plus is what goes out - the token path's; a chunk's blocks add it first)
    void all_reduce(int m, Gpu& gp, float* buf, size_t n, unsigned v, bool rows = true, const Layer* pf = nullptr,
                    int pf_kind = 0, int pf_T = 0, const float* plus = nullptr) {
        const size_t E = (size_t) g.n_embd;
        if (plus != nullptr && n > (size_t) W * E) {
            k::add(buf, plus, n, gp.s);
            plus = nullptr;
        }
        if (rows && blocked && gp.s2 && n > (size_t) W * E && n % E == 0) {
            publish_blocks(m, gp, buf, (int) (n / E), v);
            if (gp.defer) {   // (a staggered half: its read-back queued now on s3, waited for by its own later step)
                if (gp.s3 && !pull_main) {
                    cudaStreamWaitEvent(gp.s3, gp.ev2, 0);   // (after its partial is made - and packed)
                    Gpu q = gp;
                    q.s = gp.s3;
                    pull_blocks(q, buf, (int) (n / E), v);
                    cudaEventRecord(gp.evh, gp.s3);
                    k::submit(gp.s3);   // (AMD under Windows: waited for on the GPU only)
                }
                return;
            }
            pull_blocks(gp, buf, (int) (n / E), v);
            return;
        }
        const bool wbf = use_w_bf16() && rows && n <= (size_t) W * E && n % E == 0;
        const int cur_T = pf_T > 0 ? pf_T : (int) (n / E);
        const bool is_ffn_ar = (pf_kind == 2);
        if (wbf && p2p_sync(cur_T, is_ffn_ar)) {
            // Queue prefetch on s5 BEFORE launching the 1-block P2P kernel so s5 overlaps with P2P.
            if (pf != nullptr && pf_kind == 1) {
                pf_ffn(*pf, gp, pf_T);
            } else if (pf != nullptr && pf_kind == 2) {
                const Layer* nl = next_layer(*pf);
                if (nl != nullptr && eg_early(*nl, gp, pf_T) && cudaEventRecord(gp.evg, gp.s) == cudaSuccess) gp.eg_armed = nl->il;
                else if (gp.pf_early_il != pf->il) pf_attn(*pf, gp, pf_T);
                gp.pf_early_il = -1;
            }
            const bool has_h = pf != nullptr && pf_kind == 2 && pf->il >= g.n_dense_lead && !hel.empty();
            const uint16_t* h_part = has_h ? (const uint16_t*) (tp_part + (size_t) tp * tp_stride()) : nullptr;
            const unsigned* h_flag = has_h ? (tp_fout + (size_t) tp * kLine) : nullptr;
            k::p2p_rs_ag_bf16(m, tp, buf, n, tp_p2p, v, gp.s, plus, h_part, h_flag, t_tp_vbase);
            return;
        }
        if (wbf)
            k::publish_bf16(buf, (uint16_t*) (tp_part + (size_t) m * tp_stride()), n, tp_cnt[(size_t) m],
                            tp_fout + (size_t) m * kLine, v, gp.s, plus, t_tp_vbase);
        else
            k::publish(buf, tp_part + (size_t) m * tp_stride(), n, tp_cnt[(size_t) m], tp_fout + (size_t) m * kLine, v,
                       gp.s, plus, t_tp_vbase);
        if (pf != nullptr && pf_kind == 1) {
            pf_ffn(*pf, gp, pf_T);
        } else if (pf != nullptr && pf_kind == 2) {
            const Layer* n = next_layer(*pf);
            if (n != nullptr && eg_early(*n, gp, pf_T) && cudaEventRecord(gp.evg, gp.s) == cudaSuccess) gp.eg_armed = n->il;
            else if (gp.pf_early_il != pf->il) pf_attn(*pf, gp, pf_T);   // (an armed Engram layer's: engram() queues it behind its GEMV)
            gp.pf_early_il = -1;
        }
        if (wbf) k::wait_pull_bf16(tp_fin, v, buf, (const uint16_t*) tp_sum, n, gp.s, t_tp_vbase);
        else k::wait_pull(tp_fin, v, buf, tp_sum, n, gp.s, t_tp_vbase);
    }
    // a prompt chunk's sum read back into buf block by block, each once the host has summed it
    void pull_blocks(Gpu& gp, float* buf, int T, unsigned v) {
        const size_t E = (size_t) g.n_embd, base = (size_t) gp.row0;
        const int R = blk_rows();
        if (f16_sums && gp.p16) {   // (the F16 sum in by blocks, unpacked once)
            for (int b = 0; b * R < T; ++b) {
                const size_t r0 = (size_t) b * R, nr = (size_t) std::min(R, T - b * R);
                k::wait_flag(tp_bin + (size_t) b * kLine, v, gp.s);
                if (!skip_copy &&
                    (cudaMemcpyAsync(gp.p16 + r0 * E, tp_sum16 + (base + r0) * E, nr * E * 2, cudaMemcpyHostToDevice,
                                     gp.s) != cudaSuccess ||
                     cudaMemcpyAsync(gp.psc16 + r0, tp_sscale + base + r0, nr * 4, cudaMemcpyHostToDevice, gp.s) !=
                         cudaSuccess))
                    (void) cudaGetLastError();
            }
            k::unpack16_rows(gp.p16, gp.psc16, T, (int) E, buf, gp.s);
            return;
        }
        for (int b = 0; b * R < T; ++b) {
            const size_t r0 = (size_t) b * R, nr = (size_t) std::min(R, T - b * R);
            k::wait_flag(tp_bin + (size_t) b * kLine, v, gp.s);
            if (!skip_copy && cudaMemcpyAsync(buf + r0 * E, tp_sum + (base + r0) * E, nr * E * sizeof(float), cudaMemcpyHostToDevice,
                                gp.s) !=
                cudaSuccess)
                (void) cudaGetLastError();
        }
    }
    // part j's T rows of E at buf to the host by blocks (its side stream, once buf is made on its main one), each
    // block's counter after it
    void publish_blocks(int j, Gpu& gp, const float* buf, int T, unsigned v) {
        const size_t E = (size_t) g.n_embd, base = (size_t) gp.row0;
        const int R = blk_rows();
        if (f16_sums && gp.h16) {   // (packed to F16 on the main stream, the halves and factors out by blocks)
            k::pack16_rows(buf, T, (int) E, gp.h16, gp.sc16, gp.s);
            cudaEventRecord(gp.ev2, gp.s);
            k::submit(gp.s);   // (AMD under Windows: the side stream's flags wait for this on the GPU)
            cudaStreamWaitEvent(gp.s2, gp.ev2, 0);
            for (int b = 0; b * R < T; ++b) {
                const size_t r0 = (size_t) b * R, nr = (size_t) std::min(R, T - b * R);
                if (!skip_copy &&
                    (cudaMemcpyAsync(tp_part16 + ((size_t) j * Tc + base + r0) * E, gp.h16 + r0 * E, nr * E * 2,
                                     cudaMemcpyDeviceToHost, gp.s2) != cudaSuccess ||
                     cudaMemcpyAsync(tp_pscale + (size_t) j * Tc + base + r0, gp.sc16 + r0, nr * 4, cudaMemcpyDeviceToHost,
                                     gp.s2) != cudaSuccess))
                    (void) cudaGetLastError();
                k::set_flag(tp_bout + ((size_t) j * kBlk + b) * kLine, v, gp.s2);
            }
            return;
        }
        cudaEventRecord(gp.ev2, gp.s);
        k::submit(gp.s);
        cudaStreamWaitEvent(gp.s2, gp.ev2, 0);
        for (int b = 0; b * R < T; ++b) {
            const size_t r0 = (size_t) b * R, nr = (size_t) std::min(R, T - b * R);
            if (!skip_copy && cudaMemcpyAsync(tp_part + (size_t) j * tp_stride() + (base + r0) * E, buf + r0 * E, nr * E * sizeof(float),
                                cudaMemcpyDeviceToHost, gp.s2) != cudaSuccess)
                (void) cudaGetLastError();
            k::set_flag(tp_bout + ((size_t) j * kBlk + b) * kLine, v, gp.s2);
        }
    }
    // the FFN's partials summed in the model's space - each member's (and helper's) routed sum projected up by
    // ffn_routed_up first: a third less to send than [the latent sum | the shared expert's], the same projections
    // (HY4_TP_LATENT_SUM=1: the latent sum, projected after)
    const bool model_sum = std::getenv("HY4_TP_LATENT_SUM") == nullptr;
    const bool check_tp = std::getenv("HY4_TP_CHECK") != nullptr;
    // (debugging only - the answers are no longer the model's: HY4_TP_SKIP_SUM the host adds nothing, HY4_TP_SKIP_COPY
    //  a chunk's partials and sums are not copied, only their counters - each bounds what that part costs)
    const bool skip_sum = std::getenv("HY4_TP_SKIP_SUM") != nullptr;
    const bool skip_copy = std::getenv("HY4_TP_SKIP_COPY") != nullptr;
    const bool hand_inline = std::getenv("HY4_TP_HAND_INLINE") != nullptr;   // (a window's routing copy on its stream)
    const bool hand_rot = std::getenv("HY4_TP_HAND0") == nullptr;   // (HY4_TP_HAND0: member 0 hands every layer's)
    const int ev_m = std::getenv("HY4_TP_EV_M") ? std::atoi(std::getenv("HY4_TP_EV_M")) : 0;   // (HY4_TP_EV's member)
    // (HY4_TP_SUM_EACH: each part added as it comes - measured slower on a window of 4: the team's one sum over every
    //  part reads each once, the adds read the sum again each time)
    const bool sum_all = std::getenv("HY4_TP_SUM_EACH") == nullptr;
    // (a token window's sum: every summing thread waits for the members' parts in their order and adds each over its
    //  own values as it comes - when the last member's part comes, its addition alone is left, where the team's sum
    //  of all the parts began then.  The same additions in the same order.  HY4_TP_SUM_STREAM=0: as before)
    const bool sum_stream = !(std::getenv("HY4_TP_SUM_STREAM") && std::atoi(std::getenv("HY4_TP_SUM_STREAM")) == 0);
    size_t tp_stride() const { return (size_t) Tc * (g.n_lat + g.n_embd); }
    // ------------------------------------------------------------ a prompt chunk in two staggered halves
    // A chunk's rows split in two (A, B): each layer's attention and FFN of one half computed while the other half's
    // sum goes through the host - the members' sums hidden behind their own work.  B's attention at a layer follows A's
    // there (its keys are written), so the halves are the chunk's tokens in order.  The weights are read twice a layer -
    // a chunk's GEMMs are bound by their compute, not by the weights.  (HY4_TP_NO_STAGGER: the chunk in one piece)
    const bool stagger = std::getenv("HY4_TP_NO_STAGGER") == nullptr;
    const bool pull_main = std::getenv("HY4_TP_PULL_MAIN") != nullptr;   // (the read-backs on the main stream: before)
    bool staggered(int T) const { return stagger && blocked && model_sum && T > 4 * W && !maya::ablcap::on(); }
    static int half_rows(int T) { return T / 2; }
    // gp's buffers for the rows [r0, ...) of the chunk: every row-indexed buffer advanced by r0 rows at its largest row
    // size (so the halves' rows never meet); the scratch a step uses and finishes before the next is shared
    Gpu view(const Gpu& gp, int r0, int half) const {
        Gpu v = gp;
        v.allocs.clear();
        const size_t r = (size_t) r0, E = (size_t) g.n_embd, hc = (size_t) g.hc, H = (size_t) gp.sH;
        const size_t ff = (size_t) (gp.sFF ? gp.sFF : g.n_ff), lat = (size_t) g.n_lat;
        const size_t maxk = (size_t) g.ix_top_k + g.ix_kpool;
        const size_t egc = (size_t) std::max(1, pk.eg.cols()) * std::max(1, pk.eg.head_dim);
        v.x += r * hc * E;
        v.cur += r * E;
        v.post += r * hc;
        v.xa += r * E;
        v.qa += r * g.q_lora;
        v.qr += r * g.q_lora;
        v.q += r * H * g.k_mla;
        v.qcat += r * H * g.kv_row();
        v.kvr += r * g.kv_row();
        v.o += r * H * g.kv_lora;
        v.ob += r * H * g.v_mla;
        v.g += r * H * g.v_mla;
        v.y += r * E;
        v.xf += r * E;
        v.gu += r * ff * 2;
        v.hd += r * ff;
        v.rl += r * g.n_expert;
        v.rw += r * 16;
        v.ids += r * 16;
        v.lat += r * lat;
        v.latout += r * (lat + (gp.sFF ? E : 0));
        v.pos += r;
        v.lo += r;
        v.nk += r;
        v.keys += r * maxk;
        v.knk += r;
        v.iq += r * (size_t) g.ix_heads * g.ix_dim;
        v.ik += r * (size_t) g.ix_dim;
        v.ivt += r * 2 * (size_t) g.ix_dim;
        v.wt += r * (size_t) g.ix_heads;
        v.eg_rows += r * egc * eg_elem_bytes();
        v.eg_valid += r;
        if (v.eg_sc) v.eg_sc += r * (size_t) pk.eg.cols();
        v.eg_r += r * egc;
        v.eg_kvo += r * (hc + 1) * E;
        if (v.h16) {
            v.h16 += r * E;
            v.p16 += r * E;
            v.sc16 += r;
            v.psc16 += r;
        }
        v.evh = half ? gp.evh1 : gp.evh0;
        v.half = half;
        v.row0 = r0;
        v.defer = true;
        return v;
    }
    // a half's attention: the inputs (Engram), the pre-mix, the attention, its partial out
    bool attn_out(Layer& l, Gpu& gv, int T, int64_t p0, int r0, int m, unsigned v, std::string& err) {
        if (l.eg >= 0 && !engram(l, gv, T, err, r0)) return false;
        k::hc_pre(gv.x, T, g.hc, g.n_embd, l.hca_fn, l.hca_scale, l.hca_base, g.eps, g.hc_eps, g.hc_mag, gv.xa, gv.post,
                  gv.s, l.attn_norm, g.eps, hc_el());
        if (!attn_core(l, gv, T, p0, err, m, v)) return false;
        all_reduce(m, gv, gv.y, (size_t) T * g.n_embd, v);   // (published only: gv.defer)
        return true;
    }
    // (HY4_TP_EV with a staggered chunk: member ev_m's GPU time in its sums' read-backs - the waits for the host's sums
    //  and the copies - against the window's whole)
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> stg_ev;
    size_t stg_n = 0;
    double stg_wait_ms = 0, stg_all_ms = 0;
    long stg_windows = 0;
    void stg_pull(int m, Gpu& gv, int T, unsigned v) {
        const bool on = tp_ev && m == ev_m;
        if (on && stg_n >= stg_ev.size()) {
            stg_ev.emplace_back();
            cudaEventCreate(&stg_ev.back().first);
            cudaEventCreate(&stg_ev.back().second);
        }
        if (on) cudaEventRecord(stg_ev[stg_n].first, gv.s);
        if (gv.s3 && !pull_main) cudaStreamWaitEvent(gv.s, gv.evh, 0);   // (queued on s3 when it was published)
        else pull_blocks(gv, gv.y, T, v);
        if (on) cudaEventRecord(stg_ev[stg_n++].second, gv.s);
    }
    void attn_in(Layer& l, Gpu& gv, int T, unsigned v, int m = -1) {
        stg_pull(m, gv, T, v);
        hc_post_write(gv, gv.x, gv.y, T, gv.post, l.post_attn, m);
    }
    bool ffn_out(Layer& l, Gpu& gv, int T, unsigned v, std::string& err) {
        k::hc_pre(gv.x, T, g.hc, g.n_embd, l.hcf_fn, l.hcf_scale, l.hcf_base, g.eps, g.hc_eps, g.hc_mag, gv.xf, gv.post,
                  gv.s, l.ffn_norm, g.eps, hc_el());
        return ffn_core(l, gv, T, err, v);   // (its sum published only: gv.defer)
    }
    void ffn_in(Layer& l, Gpu& gv, int T, unsigned v, int m = -1) {
        stg_pull(m, gv, T, v);
        hc_post_write(gv, gv.x, gv.y, T, gv.post, l.post_ffn, m);
    }
    // member m's layers for a staggered chunk: syncs v0 + 4 il + {1: A's attention, 2: B's, 3: A's FFN, 4: B's}
    bool member_layers_staggered(int m, Gpu& gp, int T, int64_t p0, unsigned v0, std::string& err) {
        const int hA = half_rows(T), hB = T - hA;
        if (tp_ev && m == ev_m) {
            stg_n = 0;
            if (stg_ev.empty() || !stg_t0) {
                cudaEventCreate(&stg_t0);
                cudaEventCreate(&stg_t1);
            }
            cudaEventRecord(stg_t0, gp.s);
        }
        Gpu gA = view(gp, 0, 0), gB = view(gp, hA, 1);
        auto& Ls = TL[(size_t) m];
        auto vs = [&](int il, int q) { return v0 + 4u * (unsigned) il + (unsigned) q + 1u; };
        if (!attn_out(Ls[0], gA, hA, p0, 0, m, vs(0, 0), err) || !attn_out(Ls[0], gB, hB, p0 + hA, hA, m, vs(0, 1), err))
            return false;
        for (int il = 0; il < (int) Ls.size(); ++il) {
            if (tp_abort.load(std::memory_order_relaxed)) {
                err = "stopped";
                return false;
            }
            Layer& l = Ls[(size_t) il];
            attn_in(l, gA, hA, vs(il, 0), m);
            if (!ffn_out(l, gA, hA, vs(il, 2), err)) return false;
            attn_in(l, gB, hB, vs(il, 1), m);
            if (!ffn_out(l, gB, hB, vs(il, 3), err)) return false;
            ffn_in(l, gA, hA, vs(il, 2), m);
            if (il + 1 < (int) Ls.size() && !attn_out(Ls[(size_t) il + 1], gA, hA, p0, 0, m, vs(il + 1, 0), err))
                return false;
            ffn_in(l, gB, hB, vs(il, 3), m);
            if (il + 1 < (int) Ls.size() && !attn_out(Ls[(size_t) il + 1], gB, hB, p0 + hA, hA, m, vs(il + 1, 1), err))
                return false;
        }
        if (tp_ev && m == ev_m) cudaEventRecord(stg_t1, gp.s);
        return true;
    }
    cudaEvent_t stg_t0 = nullptr, stg_t1 = nullptr;
    void stg_collect() {   // (after the window: its read-backs' share of member ev_m's time)
        if (!tp_ev || !stg_t1 || stg_n == 0) return;
        cudaEventSynchronize(stg_t1);
        float all = 0;
        cudaEventElapsedTime(&all, stg_t0, stg_t1);
        double w = 0;
        for (size_t i = 0; i < stg_n; ++i) {
            float ms = 0;
            if (cudaEventElapsedTime(&ms, stg_ev[i].first, stg_ev[i].second) == cudaSuccess) w += ms;
            else (void) cudaGetLastError();
        }
        stg_wait_ms += w;
        stg_all_ms += all;
        ++stg_windows;
        stg_n = 0;
    }

    // member m's whole window, queued: the inputs, every layer (sync v0 + 1 .. v0 + 2 n_layer), then the final state to
    // the head's GPU (counter xv) - or, the head on member 0's GPU, the head itself
    bool member_forward(int m, const int* ids, int T, int64_t p0, int want, float* logits_out, unsigned v0,
                        unsigned xv, std::string& err, bool pre_hcur = false) {
        Gpu& gp = G[(size_t) mem[(size_t) m]];
        CK(cudaSetDevice(gp.dev));
        const size_t nx = (size_t) T * g.hc * g.n_embd;
        auto& Ls = TL[(size_t) m];
        bool launched_graph = false;
#if !defined(MAYA_USE_HIP)
        if (tp_graph_on && !maya::ablcap::on() && T <= W && !staggered(T) && !dump && !inject && !tp_prof && !tp_ev && !check_tp &&
            gp.vbase != nullptr && tp_vbase != nullptr && gp.heads_one >= 0 && o.profile_out.empty() &&
            kv_res() == 0 && g.ix_kpool > 0) {
            bool all_res = true;
            for (const Layer& l : Ls)
                if (!l.dense && l.partial()) { all_res = false; break; }
            if (all_res) {
                const bool ix_all = g.ix_top_k > 0 && g.ix_kpool > 0 && p0 + T <= (int64_t) g.ix_top_k;
                const uint64_t gkey = (uint64_t) T | (ix_all ? 0x100ull : 0ull) | (ablating() ? 0x200ull : 0ull);
                auto it = gp.tp_graphs.find(gkey);
                if (it == gp.tp_graphs.end()) {
                    const double tg0 = now_s();
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t ex = nullptr;
                    bool cap_ok = cudaStreamBeginCapture(gp.s, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                    if (cap_ok) {
                        t_tp_cap = true;
                        t_tp_cap_npool = -1;
                        t_tp_cap_ix_all = ix_all;
                        t_tp_vbase = gp.vbase;
                        gp.hc_part_ready = false;
                        gp.eg_armed = -1;
                        gp.pf_early_il = -1;
                        gp.s2_forked = false;
                        gp.s5_forked = false;
                        cap_ok =
                            cudaMemcpyAsync(gp.vbase, tp_vbase, sizeof(unsigned) * 2, cudaMemcpyHostToDevice, gp.s) ==
                                cudaSuccess &&
                            cudaMemcpyAsync(gp.pos, h_pos, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s) ==
                                cudaSuccess &&
                            cudaMemcpyAsync(gp.lo, h_pos + Tc, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s) ==
                                cudaSuccess &&
                            cudaMemcpyAsync(gp.nk, h_pos + 2 * Tc, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s) ==
                                cudaSuccess &&
                            cudaMemcpyAsync(gp.cur, h_x, sizeof(float) * T * g.n_embd, cudaMemcpyHostToDevice, gp.s) ==
                                cudaSuccess;
                        if (cap_ok) k::expand_streams(gp.cur, T, g.hc, g.n_embd, gp.x, gp.s);
                        unsigned dv = 0u;
                        for (size_t li = 0; cap_ok && li < Ls.size(); ++li) {
                            Layer& l = Ls[li];
                            if (l.eg >= 0 && !engram(l, gp, T, err)) { cap_ok = false; break; }
                            if (!attention(l, gp, T, p0, err, m, ++dv, l.hcf_fn)) { cap_ok = false; break; }
                            const float* next_fn =
                                (li + 1 < Ls.size() && Ls[li + 1].eg < 0) ? Ls[li + 1].hca_fn : nullptr;
                            if (!ffn(l, gp, T, err, m, ++dv, next_fn)) { cap_ok = false; break; }
                        }
                        gp.hc_part_ready = false;
                        gp.eg_armed = -1;
                        gp.pf_early_il = -1;
                        if (cap_ok && gp.s2_forked && gp.s2 && gp.ev_join2) {
                            cap_ok = cudaEventRecord(gp.ev_join2, gp.s2) == cudaSuccess &&
                                     cudaStreamWaitEvent(gp.s, gp.ev_join2, 0) == cudaSuccess;
                        }
                        if (cap_ok && gp.s5_forked && gp.s5 && gp.ev_join5) {
                            cap_ok = cudaEventRecord(gp.ev_join5, gp.s5) == cudaSuccess &&
                                     cudaStreamWaitEvent(gp.s, gp.ev_join5, 0) == cudaSuccess;
                        }
                        t_tp_cap = false;
                        t_tp_cap_npool = 0;
                        t_tp_cap_ix_all = false;
                        t_tp_vbase = nullptr;
                        const cudaError_t e_end = cudaStreamEndCapture(gp.s, &gr);
                        if (cap_ok && e_end == cudaSuccess && gr != nullptr &&
                            cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0) == cudaSuccess) {
                            gp.tp_graphs[gkey] = ex;
                            it = gp.tp_graphs.find(gkey);
                            if (m == 0 && std::getenv("HY4_TP_GRAPH_LOG"))
                                std::fprintf(stderr, "HY4_TP_GRAPH: captured member T=%d in %.1f ms\n", T,
                                             (now_s() - tg0) * 1e3);
                        } else {
                            const cudaError_t ce = cudaGetLastError();
                            if (m == 0 && std::getenv("HY4_TP_GRAPH_LOG"))
                                std::fprintf(stderr, "HY4_TP_GRAPH: FAILED member T=%d (cap_ok=%d end=%s last=%s)\n", T,
                                             (int) cap_ok, cudaGetErrorString(e_end), cudaGetErrorString(ce));
                            gp.tp_graphs[gkey] = nullptr;
                            it = gp.tp_graphs.find(gkey);
                        }
                        if (gr) cudaGraphDestroy(gr);
                    } else {
                        (void) cudaGetLastError();
                        gp.tp_graphs[gkey] = nullptr;
                        it = gp.tp_graphs.find(gkey);
                    }
                }
                if (it != gp.tp_graphs.end() && it->second != nullptr) {
                    CK(cudaGraphLaunch(it->second, gp.s));
                    launched_graph = true;
                    if (m == 0) {
                        st.experts += (int64_t) (g.n_layer - g.n_dense_lead) * T * g.n_used;
                        if (df.on && df.tp_shadow) {
                            df.tp_snap_nr = ix_all ? 0 : T;
                            df.snap_p0 = p0;
                            df.snap_T = T;
                        }
                    }
                }
            }
        }
#endif
        if (!launched_graph) {
            if (T <= W) {
                CK(cudaMemcpyAsync(gp.pos, h_pos, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s));
                CK(cudaMemcpyAsync(gp.lo, h_pos + Tc, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s));
                CK(cudaMemcpyAsync(gp.nk, h_pos + 2 * Tc, sizeof(int) * T, cudaMemcpyHostToDevice, gp.s));
            } else {
                CK(cudaMemcpyAsync(gp.pos, h_pos, sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, gp.s));
            }
            CK(cudaMemcpyAsync(gp.cur, h_x, sizeof(float) * T * g.n_embd, cudaMemcpyHostToDevice, gp.s));
            k::expand_streams(gp.cur, T, g.hc, g.n_embd, gp.x, gp.s);
            gp.hc_part_ready = false;
            unsigned v = v0;
            if (staggered(T) && !member_layers_staggered(m, gp, T, p0, v0, err)) return false;
            for (size_t li = 0; li < Ls.size(); ++li) {
                if (staggered(T)) break;
                if (tp_abort.load(std::memory_order_relaxed)) {
                    err = "stopped";
                    return false;
                }
                Layer& l = Ls[li];
                mark(m, gp, l.il, 0);
                if (tp_prof && m == 0 && T == 4) tp_lq_now[(size_t) l.il] = now_s();
                if (l.eg >= 0 && !engram(l, gp, T, err)) return false;
                if (!attention(l, gp, T, p0, err, m, ++v, l.hcf_fn)) return false;
                mark(m, gp, l.il, 3);
                const float* next_fn = (li + 1 < Ls.size() && Ls[li + 1].eg < 0) ? Ls[li + 1].hca_fn : nullptr;
                if (!ffn(l, gp, T, err, m, ++v, next_fn)) return false;
                mark(m, gp, l.il, 6);
            }
            gp.hc_part_ready = false;
        }
        if (m == 0 && !head_member() && !pre_hcur) k::publish(gp.x, tp_xo, nx, tp_cnt[0], tp_fx, xv, gp.s);
        // (member 0: the final state to the head's GPU before its own rows of the head - that GPU's part starts sooner)
        if (m == 0 && df.on && df.tp_shadow) CK(cudaEventRecord(df.ev_tp, gp.s));
        if (head_tp && want > 0 && !member_head(m, gp, T, want, logits_out, xv, err, m == 0 && pre_hcur)) return false;
        if (m != 0) return true;
        if (head_member()) return head_tail(ids, T, p0, want, logits_out, err);
        return true;
    }
    // member m's rows of the output head for the window's last `want` rows (head_tp): the head's mix and norm of its own
    // copy of the final state, its rows' logits into the caller's buffer, its counter
    bool member_head(int m, Gpu& gp, int T, int want, float* logits_out, unsigned xv, std::string& err,
                     bool pub_hcur = false) {
        const int E = g.n_embd, hc = g.hc, nr = head_rows, r0 = m * head_rows;
        const HeadPart& hp = head_m[(size_t) m];
        k::hc_head(gp.x + (size_t) (T - want) * hc * E, want, hc, E, hp.fn, hp.scale, hp.base, g.eps, g.hc_eps, gp.hcur,
                   gp.s, hc_el());
        const bool w_pre = k::rmsnorm(
            gp.hcur, E, want, E, hp.norm, g.eps, gp.hcur, E, gp.s,
            q8o(q8f(want) && hp.w.type != kBF16 && hp.w.type != kF32, gp.xq, gp.xd));
        if (pub_hcur) {
            // Publish hcur inline BEFORE the head GEMV so head_gpu receives it in ~7 us and runs its output head
            // completely in parallel with the members (putting publish on s2 caused it to starve behind gemv4a!).
            k::publish(gp.hcur, tp_xo, (size_t) T * E, tp_cnt[0], tp_fx, xv, gp.s);
        }
        if (!mm(gp, hp.w, gp.hcur, E, want, gp.logits, (size_t) nr, 1.0f, w_pre)) {
            err = "output head: a GEMV the kernels do not take";
            return false;
        }
        if (cur_samp != nullptr && cur_samp->top_k > 0 && logits_out == nullptr && h_topk != nullptr) {
            k::row_topk_part(gp.logits, want, nr, (size_t) nr, r0, cur_samp->top_k, h_topk + (size_t) m * W * 130, gp.s);
        } else if (cur_samp != nullptr && logits_out == nullptr && h_samp != nullptr) {
            k::row_sample_part(gp.logits, want, nr, (size_t) nr, r0, cur_samp->temperature, cur_samp->seed,
                               last_samp_drafts, h_samp + (size_t) m * W * 8, gp.s);
        } else {
            if (h_top) k::row_top(gp.logits, want, nr, (size_t) nr, r0, h_top + (size_t) m * W * 2, gp.s);
            if (logits_out != nullptr)
                CK(cudaMemcpy2DAsync(logits_out + r0, sizeof(float) * g.n_vocab, gp.logits, sizeof(float) * nr,
                                     sizeof(float) * nr, (size_t) want, cudaMemcpyDeviceToHost, gp.s));
        }
        k::set_flag(tp_fhead + (size_t) m * kLine, xv, gp.s);
        return true;
    }
    // helper h's window, queued: each MoE layer's routing from member 0 (the FFN's sync value), its units' expert slices,
    // their latent sum to its part
    bool helper_forward(int h, int T, unsigned v0, std::string& err) {
        Helper& hp = hel[(size_t) h];
        Gpu& gp = G[(size_t) hp.gi];
        CK(cudaSetDevice(gp.dev));
        const int lat = g.n_lat, N = tp;
        if (staggered(T)) {   // (each MoE layer's two halves: syncs v0 + 4 il + 3 and + 4)
            const int hA = half_rows(T);
            for (int il = g.n_dense_lead; il < g.n_layer; ++il)
                for (int q = 0; q < 2; ++q) {
                    if (tp_abort.load(std::memory_order_relaxed)) {
                        err = "stopped";
                        return false;
                    }
                    const int Th = q ? T - hA : hA;
                    Gpu gv = view(gp, q ? hA : 0, q);
                    const unsigned v = v0 + 4u * (unsigned) il + 3u + (unsigned) q;
                    const size_t nrh = (size_t) Th * 16;
                    float* rt = q ? gp.route2 : gp.route;
                    k::wait_pull(q ? tp_froute2 : tp_froute, v, rt, q ? tp_route2 : tp_route, (size_t) Th * (lat + 32), gp.s);
                    k::split3(rt, gv.lat, (size_t) Th * lat, gv.ids, nrh, gv.rw, nrh, gp.s);
                    Layer& l = hp.L[0][(size_t) il];
                    if (!experts_sets(l, gv, Th, err, l.slot_d)) return false;
                    if (!mm(gv, l.rup, gv.latout, lat, Th, gv.y, g.n_embd)) {
                        err = "the helper's ffn_routed_up did not take its shapes";
                        return false;
                    }
                    publish_blocks(N + h, gv, gv.y, Th, v);
                }
            return true;
        }
        const size_t nr = (size_t) T * 16;
        auto run_helper_layers = [&](unsigned base_v, const unsigned* vb) -> bool {
            for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
                if (vb == nullptr && tp_abort.load(std::memory_order_relaxed)) {
                    err = "stopped";
                    return false;
                }
                const unsigned v = base_v + 2u * (unsigned) il + 2u;
                Layer& l = hp.L[0][(size_t) il];
                bool lat_pre = false;
                bool rq8 = false;
                if (T <= W && tp_route_q8()) {
                    k::wait_pull_req_q8(tp_froute, v, tp_route, gp.x2q, gp.x2d, T > 1, gp.ids, gp.rw, T, lat,
                                        g.n_used, gp.s, vb);
                    rq8 = true;
                } else {
                    const bool rbf = T <= W && use_w_bf16() && (lat % 8 == 0);
                    const size_t rn = rbf ? (size_t) T * (lat / 2 + 32) : (size_t) T * (lat + 32);
                    k::wait_pull(tp_froute, v, gp.route, tp_route, rn, gp.s, vb);
                    if (rbf) k::split3_bf16(gp.route, gp.lat, (size_t) T * lat, gp.ids, nr, gp.rw, nr, gp.s);
                    else k::split3(gp.route, gp.lat, (size_t) T * lat, gp.ids, nr, gp.rw, nr, gp.s);
                }
                if (T > W) {
                    if (!experts_sets(l, gp, T, err, l.slot_d)) return false;
                } else if (!routed_token(l, gp, T, l.slot_d, gp.latout, nullptr, nullptr, model_sum ? &lat_pre : nullptr,
                                         rq8)) {
                    err = "the helper's experts did not take their shapes";
                    return false;
                }
                if (model_sum) {
                    if (!mm(gp, l.rup, gp.latout, lat, T, gp.y, g.n_embd, 1.0f, lat_pre && T <= W)) {
                        err = "the helper's ffn_routed_up did not take its shapes";
                        return false;
                    }
                    if (T > W && blocked && gp.s2) publish_blocks(N + h, gp, gp.y, T, v);
                    else if (T <= W && use_w_bf16())
                        k::publish_bf16(gp.y, (uint16_t*) (tp_part + (size_t) (N + h) * tp_stride()), (size_t) T * g.n_embd,
                                        hp.cnt, tp_fout + (size_t) (N + h) * kLine, v, gp.s, nullptr, vb);
                    else
                        k::publish(gp.y, tp_part + (size_t) (N + h) * tp_stride(), (size_t) T * g.n_embd, hp.cnt,
                                   tp_fout + (size_t) (N + h) * kLine, v, gp.s, nullptr, vb);
                } else {
                    k::publish(gp.latout, tp_part + (size_t) (N + h) * tp_stride(), (size_t) T * lat, hp.cnt,
                               tp_fout + (size_t) (N + h) * kLine, v, gp.s, nullptr, vb);
                }
            }
            return true;
        };
#if !defined(MAYA_USE_HIP)
        if (tp_graph_on && T <= W && gp.vbase != nullptr && tp_vbase != nullptr) {
            auto it = hp.graphs.find(T);
            if (it == hp.graphs.end()) {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ex = nullptr;
                bool cap_ok = cudaStreamBeginCapture(gp.s, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                if (cap_ok) {
                    cap_ok = cudaMemcpyAsync(gp.vbase, tp_vbase, sizeof(unsigned) * 2, cudaMemcpyHostToDevice, gp.s) ==
                             cudaSuccess;
                    if (cap_ok) cap_ok = run_helper_layers(0u, gp.vbase);
                    const cudaError_t e_end = cudaStreamEndCapture(gp.s, &gr);
                    if (cap_ok && e_end == cudaSuccess && gr != nullptr &&
                        cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0) == cudaSuccess) {
                        hp.graphs[T] = ex;
                        it = hp.graphs.find(T);
                    } else {
                        (void) cudaGetLastError();
                        hp.graphs[T] = nullptr;
                        it = hp.graphs.find(T);
                    }
                    if (gr) cudaGraphDestroy(gr);
                } else {
                    (void) cudaGetLastError();
                    hp.graphs[T] = nullptr;
                    it = hp.graphs.find(T);
                }
            }
            if (it != hp.graphs.end() && it->second != nullptr) {
                CK(cudaGraphLaunch(it->second, gp.s));
                return true;
            }
        }
#endif
        return run_helper_layers(v0, nullptr);
    }
    bool window_tp(const int* ids, int T, int64_t p0, int want, float* logits_out, std::string& err) {
        if (tp_broken) {
            err = "tensor parallel stopped after an error: restart the engine";
            return false;
        }
        const int E = g.n_embd, N = tp;
        const bool stg = staggered(T);
        const unsigned v0 = tp_seq, xv = ++tp_xseq, n_sync = (stg ? 4u : 2u) * (unsigned) g.n_layer;
        const int hA = half_rows(T);
        const double tp_t0 = now_s();
        tp_abort.store(false);
        if (tp_ev && evs.empty()) {
            CK(cudaSetDevice(G[(size_t) mem[(size_t) ev_m]].dev));
            evs.resize((size_t) g.n_layer * 7);
            for (auto& e : evs) CK(cudaEventCreate(&e));
            if (ev_all) {
                evs_all.resize((size_t) N);
                for (int m = 0; m < N; ++m) {
                    CK(cudaSetDevice(G[(size_t) mem[(size_t) m]].dev));
                    evs_all[(size_t) m].resize((size_t) g.n_layer * 7);
                    for (auto& e : evs_all[(size_t) m]) CK(cudaEventCreate(&e));
                }
            }
        }
        ev_on = tp_ev;
        const double fwd_t0 = now_s();
        const int pq = T > W ? 1 : 0;   // (HY4_TP_PROF's kind)
        const int H = (int) hel.size();
        if (tp_prof && tp_lq.empty()) {
            tp_lq.assign((size_t) g.n_layer, 0.0);
            tp_ls.assign((size_t) g.n_layer, 0.0);
            tp_lq_now.assign((size_t) g.n_layer, 0.0);
        }
        std::vector<double> ls_now(tp_prof ? (size_t) g.n_layer : 0, 0.0);
        std::vector<std::string> errs((size_t) (N + H));
        std::vector<double> q_in((size_t) (N + H), 0.0), q_out((size_t) (N + H), 0.0);
        if (tp_vbase) {
            tp_vbase[0] = v0;
            tp_vbase[1] = xv;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        if (eg_wait) {   // (the window's Engram rows, module by module, beside the members: engram() waits for each)
            if (!eg_bg) eg_bg = std::make_unique<Crew>(1, 0.025);
            const unsigned w = (eg_win.load(std::memory_order_relaxed) + 1) & 0xffffffu;
            eg_win.store(w, std::memory_order_release);
            eg_bg->start([this, T, p0, w, xv](int) {
                const double t0 = now_s();
                for (int e = 0; e < pk.eg.modules; ++e) {
                    engram_gather(e, T, p0);
                    if (tp_eg_flag) {
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        *(volatile unsigned*) (tp_eg_flag + (size_t) e * kLine) = xv;
                    }
                    eg_ready.store((w << 8) | (unsigned) (e + 1), std::memory_order_release);
                }
                eg_last_s = now_s() - t0;
            });
        }
        if (df.h2d_pending && df.ev_h2d) {
            CK(cudaEventSynchronize(df.ev_h2d));
            df.h2d_pending = false;
        }
        const bool pre_head =
            !head_member() && !stg && T <= W && !tp_prof && !ev_on && !mtp_eager && !dump && !inject && H > 0 &&
            hel[0].gi == head_gpu;
        const bool pre_hcur = pre_head && head_tp && want == T && out.type == kBF16;
        crew->start([&](int m) {
            if (tp_prof) q_in[(size_t) m] = now_s();
            bool ok2 = m < N ? member_forward(m, ids, T, p0, want, logits_out, v0, xv, errs[(size_t) m], pre_hcur)
                             : helper_forward(m - N, T, v0, errs[(size_t) m]);
            if (ok2 && pre_head && m == N) {
                Gpu& hg = G[(size_t) head_gpu];
                if (cudaMemcpyAsync(hg.pos, h_pos, sizeof(int) * T, cudaMemcpyHostToDevice, hg.s) != cudaSuccess) {
                    errs[(size_t) m] = "head_tail: pos copy failed";
                    ok2 = false;
                } else if (pre_hcur) {
                    k::wait_pull(tp_fx, xv, hg.hcur, tp_xo, (size_t) T * E, hg.s);
                    ok2 = head_tail(ids, T, p0, want, logits_out, errs[(size_t) m], nullptr, false, true);
                } else {
                    k::wait_pull(tp_fx, xv, hg.x, tp_xo, (size_t) T * g.hc * E, hg.s);
                    ok2 = head_tail(ids, T, p0, want, logits_out, errs[(size_t) m]);
                }
            }
            if (tp_prof) q_out[(size_t) m] = now_s();
            if (!ok2) tp_abort.store(true);
        });
        // the sums, in order: each one when every member's counter has passed it
        static thread_local bool pinned = false;
        if (!pinned) {
            pin_to(pin_cpus);
            pinned = true;
        }
        const size_t stride = tp_stride();
        bool ok = true;
        for (unsigned k2 = 1; ok && k2 <= n_sync; ++k2) {
            const unsigned v = v0 + k2;
            const double t0 = now_s();
            // (staggered: per layer A's attention, B's, A's FFN, B's - each its half's rows)
            const int il = (int) ((k2 - 1) / (stg ? 4 : 2)), q4 = (int) ((k2 - 1) % 4);
            const bool is_ffn = stg ? q4 >= 2 : (k2 % 2) == 0;
            if (!stg && p2p_sync(T, is_ffn)) continue;
            const bool moe = is_ffn && il >= g.n_dense_lead;   // (the helpers' parts in it)
            const bool lat_sum = moe && !model_sum;             // (its payload [latent | shared])
            const int Ts = stg ? ((q4 & 1) ? T - hA : hA) : T;  // (the sync's rows)
            const size_t base = stg && (q4 & 1) ? (size_t) hA : 0;
            // each part added as it comes, in member order (then the helpers' latent parts): the sums sum() makes, the
            // adding beside the waiting for the later members
            const size_t n = (size_t) T * (lat_sum ? g.n_lat + E : E), n_help = (size_t) T * (lat_sum ? g.n_lat : E);
            if (blocked && T > W && !lat_sum) {   // (a prompt chunk's: block by block as the parts come)
                const int R = blk_rows(), parts = N + (moe ? H : 0);
                double tw = 0;
                for (int b = 0; ok && b * R < Ts; ++b) {
                    for (int j = 0; j < parts && ok; ++j) {
                        const volatile unsigned* f = tp_bout + ((size_t) j * kBlk + b) * kLine;
                        for (long spin = 0; (int) (*f - v) < 0; ++spin) {
#if defined(__x86_64__)
                            __builtin_ia32_pause();
#endif
                            if ((spin & 0xffff) == 0xffff && (tp_abort.load() || k::errors() || now_s() - t0 > 60.0)) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (!ok) break;
                    std::atomic_thread_fence(std::memory_order_acquire);
                    const double ts = now_s();
                    const size_t r0 = base + (size_t) b * R, nr = (size_t) std::min(R, Ts - b * R);
                    if (skip_sum) {
                    } else if (f16_sums) {   // (members then helpers, in order: sum16 takes the parts as one list)
                        summer->sum16(tp_sum16 + r0 * E, tp_sscale + r0, tp_part16 + r0 * E, tp_pscale + r0,
                                      N + (moe ? H : 0), (size_t) Tc * E, (size_t) Tc, nr, (int) E);
                    } else {
                        summer->sum(tp_sum + r0 * E, tp_part + r0 * E, N, stride, nr * E, moe ? H : 0, nr * E);
                    }
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    *(volatile unsigned*) (tp_bin + (size_t) b * kLine) = v;
                    tw += now_s() - ts;
                }
                if (tp_prof) {
                    tp_wait[pq][is_ffn ? 1 : 0] += now_s() - t0 - tw;
                    tp_sum_s[pq] += tw;
                }
                continue;
            }
            double t1 = t0;
            if (sum_stream && sum_all && T <= W) {   // (the summing threads each wait for the parts in turn and add them)
                const bool sok = (!lat_sum && use_w_bf16())
                                     ? summer->stream_bf16((uint16_t*) tp_sum, (const uint16_t*) tp_part, N, stride * 2,
                                                           n, moe ? H : 0, n_help, tp_fout, (size_t) kLine, v,
                                                           [&] { return tp_abort.load() || k::errors() || now_s() - t0 > 60.0; },
                                                           &t1)
                                     : summer->stream(tp_sum, tp_part, N, stride, n, moe ? H : 0, n_help, tp_fout,
                                                      (size_t) kLine, v,
                                                      [&] { return tp_abort.load() || k::errors() || now_s() - t0 > 60.0; },
                                                      &t1);
                if (!sok) {
                    ok = false;
                    break;
                }
                if (t1 == 0.0) t1 = now_s();
                std::atomic_thread_fence(std::memory_order_seq_cst);
                *(volatile unsigned*) tp_fin = v;
                if (tp_prof) {
                    tp_wait[pq][is_ffn ? 1 : 0] += t1 - t0;
                    tp_sum_s[pq] += now_s() - t1;
                    if (is_ffn && !stg) ls_now[(size_t) il] = now_s();
                }
                continue;
            }
            for (int j = 0; j < N + (moe ? H : 0) && ok; ++j) {
                const volatile unsigned* f = tp_fout + (size_t) j * kLine;
                for (long spin = 0; (int) (*f - v) < 0; ++spin) {
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                    if ((spin & 0xffff) == 0xffff &&
                        (tp_abort.load() || k::errors() || now_s() - t0 > 60.0)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                std::atomic_thread_fence(std::memory_order_acquire);
                if (j == N + (moe ? H : 0) - 1) t1 = now_s();
                if (sum_all) continue;
                summer->add(tp_sum, tp_part + (size_t) j * stride, j < N ? n : n_help, j == 0);
            }
            if (!ok) break;
            if (sum_all) summer->sum(tp_sum, tp_part, N, stride, n, moe ? H : 0, n_help);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile unsigned*) tp_fin = v;
            if (tp_prof) {
                tp_wait[pq][is_ffn ? 1 : 0] += t1 - t0;
                tp_sum_s[pq] += now_s() - t1;
                if (is_ffn && !stg) ls_now[(size_t) il] = now_s();
            }
        }
        if (eg_wait) {
            eg_bg->wait();
            st.engram_ms += eg_last_s * 1e3;
        }
        if (tp_prof) {
            ++tp_fwd[pq];
            tp_tok[pq] += T;
            tp_fwd_s[pq] += now_s() - tp_t0;
            tp_prep_s[pq] += tp_t0 - win_t0;
            tp_eg_s[pq] += eg_last_s;
        }
        if (!ok) {   // (every wait let go, so the members' queues drain; the state is no longer the model's)
            *(volatile unsigned*) tp_froute = v0 + 0x40000000u;
            *(volatile unsigned*) tp_fin = v0 + 0x40000000u;
            for (int b = 0; b < kBlk; ++b) *(volatile unsigned*) (tp_bin + (size_t) b * kLine) = v0 + 0x40000000u;
            *(volatile unsigned*) tp_fx = xv + 0x40000000u;
            if (tp_eg_flag)
                for (int e = 0; e < std::max(1, pk.eg.modules); ++e)
                    *(volatile unsigned*) (tp_eg_flag + (size_t) e * kLine) = xv + 0x40000000u;
            tp_broken = true;
        }
        tp_seq = v0 + n_sync;
        const double tl0 = tp_prof ? now_s() : 0.0;
        crew->wait();
        if (ok && !head_member() && !pre_head) {
            Gpu& hg = G[(size_t) head_gpu];
            CK(cudaSetDevice(hg.dev));
            if (T <= W) CK(cudaMemcpyAsync(hg.pos, h_pos, sizeof(int) * T, cudaMemcpyHostToDevice, hg.s));
            else CK(cudaMemcpyAsync(hg.pos, h_pos, sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, hg.s));
            k::wait_pull(tp_fx, xv, hg.x, tp_xo, (size_t) T * g.hc * E, hg.s);
            if (!head_tail(ids, T, p0, want, logits_out, err)) ok = false;
        }
        if (ok && df.on && df.tp_shadow) {
            Gpu& hg = G[(size_t) head_gpu];
            CK(cudaSetDevice(hg.dev));
            cudaStream_t sh = df.s_h2d ? df.s_h2d : hg.s;
            CK(cudaStreamWaitEvent(sh, df.ev_tp, 0));
            const size_t rb = kv_rb(), maxk = (size_t) g.ix_top_k + g.ix_kpool;
            for (int i = 0; i < df.n; ++i) {
                CK(cudaMemcpyAsync((uint8_t*) df.L[(size_t) i].kv + (size_t) p0 * rb,
                                   df.h_kv + (size_t) i * (size_t) Tc * rb, (size_t) T * rb,
                                   cudaMemcpyHostToDevice, sh));
                if (df.tp_snap_nr > 0) {
                    CK(cudaMemcpyAsync(df.snap + (size_t) i * W * maxk, df.h_snap + (size_t) i * W * maxk,
                                       sizeof(int) * (size_t) df.tp_snap_nr * maxk, cudaMemcpyHostToDevice, sh));
                    CK(cudaMemcpyAsync(df.snap_nk + (size_t) i * W, df.h_snap_nk + (size_t) i * W,
                                       sizeof(int) * (size_t) df.tp_snap_nr, cudaMemcpyHostToDevice, sh));
                }
            }
            if (df.s_h2d && df.ev_h2d) {
                CK(cudaEventRecord(df.ev_h2d, sh));
                df.h2d_pending = true;
            }
            df.tp_snap_nr = 0;
        }
        const double tl1 = tp_prof ? now_s() : 0.0;
        if (ok && head_tp && want > 0) {   // (every member's rows of the logits in the caller's buffer)
            const double t0 = now_s();
            for (int j = 0; j < N && ok; ++j) {
                const volatile unsigned* f = tp_fhead + (size_t) j * kLine;
                for (long spin = 0; (int) (*f - xv) < 0; ++spin) {
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                    if ((spin & 0xffff) == 0xffff && (k::errors() || k::wait_timeouts() || now_s() - t0 > 60.0)) {
                        ok = false;
                        break;
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_acquire);
        }
        if (ok && ev_on) {
            CK(cudaSetDevice(G[(size_t) mem[(size_t) ev_m]].dev));
            if (stg) stg_collect();
            else {
                ev_collect(T);
                eva_collect(T);
            }
        }
        if (!ok || check_tp)   // (else no wait for every member: the head's covers member 0's, and the next window
            for (int i : mem) {   //  queues behind the others' few last kernels)
                CK(cudaSetDevice(G[(size_t) i].dev));
                CK(cudaStreamSynchronize(G[(size_t) i].s));
            }
        const double tl2 = tp_prof ? now_s() : 0.0;
        CK(cudaSetDevice(G[(size_t) head_gpu].dev));
        CK(cudaStreamSynchronize(G[(size_t) head_gpu].s));
        if (tp_prof) {
            tp_tail[pq][0] += tl1 - tl0;
            tp_tail[pq][2] += tl2 - tl1;
            tp_tail[pq][1] += now_s() - tl2;
        }
        for (int j = 0; j < N + H; ++j)
            if (!errs[(size_t) j].empty() && errs[(size_t) j] != "stopped") {
                err = "GPU " + std::to_string(G[(size_t) (j < N ? mem[(size_t) j] : hel[(size_t) (j - N)].gi)].dev) +
                      ": " + errs[(size_t) j];
                tp_broken = true;
                return false;
            }
        // (every part's tops/samples in: the members' before their counters, the head GPU's before its stream's end)
        const bool gpu_tk = ok && cur_samp != nullptr && cur_samp->top_k > 0 && logits_out == nullptr && h_topk != nullptr && want > 0 && want <= W;
        const bool gpu_s = ok && cur_samp != nullptr && cur_samp->top_k <= 0 && logits_out == nullptr && h_samp != nullptr && want > 0 && want <= W;
        topk_n = gpu_tk ? want : 0;
        samps_n = gpu_s ? want : 0;
        tops_n = ok && !gpu_tk && !gpu_s && h_top != nullptr && (head_tp || logits_out == nullptr) && want > 0 && want <= W ? want : 0;
        if (tp_prof) {
            tp_post_s[pq] += now_s() - tp_t0;
            double lat = 0, mx = 0, sum = 0;
            for (int j = 0; j < N; ++j) {
                lat = std::max(lat, q_in[(size_t) j] - tp_t0);
                mx = std::max(mx, q_out[(size_t) j] - q_in[(size_t) j]);
                sum += q_out[(size_t) j] - q_in[(size_t) j];
            }
            tp_qlat[pq] += lat;
            tp_qmax[pq] += mx;
            tp_qavg[pq] += sum / N;
            if (T == 4 && !stg) {
                for (int il = 0; il < g.n_layer; ++il) {
                    tp_lq[(size_t) il] += tp_lq_now[(size_t) il] - tp_t0;
                    tp_ls[(size_t) il] += ls_now[(size_t) il] - tp_t0;
                }
                ++tp_ln;
            }
        }
        if (!ok || k::errors() || (now_s() - fwd_t0 > 5.0 && k::wait_timeouts())) {
            if (err.empty()) err = "tensor parallel: a member's sums did not come (a kernel failed, or a GPU stalled)";
            tp_broken = true;
            return false;
        }
        if (check_tp) {   // (debugging: every member's copy of the state the same)
            std::vector<float> a(nx_of(T)), b(nx_of(T));
            CK(cudaSetDevice(G[(size_t) mem[0]].dev));
            CK(cudaMemcpy(a.data(), G[(size_t) mem[0]].x, a.size() * 4, cudaMemcpyDeviceToHost));
            for (int j = 1; j < N; ++j) {
                CK(cudaSetDevice(G[(size_t) mem[(size_t) j]].dev));
                CK(cudaMemcpy(b.data(), G[(size_t) mem[(size_t) j]].x, b.size() * 4, cudaMemcpyDeviceToHost));
                if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0)
                    std::fprintf(stderr, "HY4_TP_CHECK: member %d's state differs from member 0's at position %lld\n", j,
                                 (long long) p0);
            }
        }
        return true;
    }
    size_t nx_of(int T) const { return (size_t) T * g.hc * g.n_embd; }
};

Model::Model() : m(new Impl) {}
Model::~Model() {
    if (m && m->hot.on && m->hot.rounds > 0)
        std::fprintf(stderr, "maya-hy4: HY4_HOT: %lld swaps in %lld rounds, %.2f s; the generated tokens' routes of the "
                     "CPU-lane layers %.1f%% in VRAM\n", (long long) m->hot.swaps, (long long) m->hot.rounds,
                     m->hot.swap_s, m->hot.picks ? 100.0 * (double) m->hot.hits / (double) m->hot.picks : 0.0);
    if (m) m->tp_report();
    if (m) m->lh_report();
    if (m) m->ev_report();
    if (m) m->draft_report();
    if (m && m->prof) m->prof_report();
}

// The load, then a warm-up (HY4_NO_WARMUP=1: none): a prompt chunk, a token window and a draft of a fixed token, so
// the first request does not pay the GPUs' first launches of each kernel (CUDA loads a kernel's module at its first
// launch), cuBLAS's start and the buffers made at their first use; then the state as loaded - position 0, no tokens,
// the MTP cache empty, the counts as they were
bool Model::load(const Options& o, std::string& err) {
    // (HY4_ATTN_SUB: one GPU, no MTP block - its pass reads a whole chunk's rows in the attention's buffers)
    if (const char* as = std::getenv("HY4_ATTN_SUB")) {
        m->attn_sub_env = std::max(0, std::atoi(as));
        m->attn_sub = o.tp <= 1 ? m->attn_sub_env : 0;
    }
    if (!m->load(o, err)) return false;
    if (o.trial) return true;   // (a drafting trial: its own short warm-up, hy4_main.cpp)
    struct AblSuppress {
        bool& f;
        explicit AblSuppress(bool& flag) : f(flag) { f = true; }
        ~AblSuppress() { f = false; }
    } abl_guard(m->abl_suppress);
    // (PR2) --parallel N: the extra conversations' cache sets, after the load's own allocations.  N=1 is a no-op;
    // every path out of the warm-up below (HY4_NO_WARMUP, a token window too short, the ordinary end) calls this,
    // so N>1 never serves with an empty session table.
    auto pr2_slots = [&]() -> bool {
        if (m->n_seq_ <= 1) return true;
        if (m->spill()) {
            err = "--parallel N: --kv-spill is not supported with multiple conversations (spill state is shared)";
            return false;
        }
        if (!m->session_alloc(err)) return false;
        if (!m->session_finish(err)) return false;
        return true;
    };
    // the GPU fetch's auto (Impl::Fetch): the lane, gpu and mix timed on the same short decode, the fastest kept (the
    // lane unless another is 3% faster) and remembered; then the state as loaded.  First the decode's tokens: a greedy
    // one from the BOS on the lane, untimed - it pays what only a PC's first decode of them pays (the Engram rows they
    // look up read from the disk, ~10 ms a token from an NVMe; the lane's first touches) - paid before by each
    // mode's own first decode, the lane's the most (an 8 GB card: the lane 31% slower than warm, mix 17%, so mix won
    // the trial by 5% and lost the real decode by as much).  Then rounds (HY4_FETCH_ROUNDS, 3) of a turn a mode - the
    // same tokens fed from the start at the placement as loaded, HY4_FETCH_WARM (4) untimed, then its share of
    // HY4_FETCH_TOKENS (32) timed - their order turned each round (no mode always first, nor always after the same
    // one), each mode's median of its rounds kept.  The lane as it runs: where HY4_HOT is on, on its placement as
    // loaded (an answer's: HY4_HOT moves experts between requests only), its routes not counted
    auto measure = [&]() -> bool {
        Impl& x = *m;
        if (!x.fetch_pending()) return true;
        auto clk = [] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        const double t0 = clk();
        const Stats keep = x.st;
        std::vector<uint32_t> keep_cnt;   // (the trial's routes not counted: the profile and the 4-bit copies' order)
        {
            std::lock_guard<std::mutex> lk(x.cnt_mu);
            keep_cnt = x.prof_cnt;
        }
        const int V = x.g.n_vocab, bos = x.g.bos >= 0 && x.g.bos < V ? x.g.bos : 0;
        auto envi = [](const char* k, int d) {
            const char* v = std::getenv(k);
            return v && *v ? std::max(1, std::atoi(v)) : d;
        };
        const int n_warm = envi("HY4_FETCH_WARM", 4), n_time = envi("HY4_FETCH_TOKENS", 32);
        const int rounds = envi("HY4_FETCH_ROUNDS", 3), n_round = (n_time + rounds - 1) / rounds;
        const int n_seq = n_warm + n_round;
        std::vector<float> lg((size_t) V);
        std::vector<int> seq((size_t) n_seq, bos);
        auto restart = [&] {
            x.tokens.clear();
            x.end = 0;
            x.ring_lo = 0;
            x.mtp_done = 0;
        };
        x.hot.on = false;
        x.hot.quiet = true;
        x.fx.mode = 0;
        x.fx.k = 0;
        restart();
        bool ok = true;
        for (int i = 0; ok && i < n_seq; ++i) {   // (the tokens: on the lane, the placement as loaded)
            ok = forward(&seq[(size_t) i], 1, i, 1, lg.data(), err);
            if (ok && i + 1 < n_seq) seq[(size_t) i + 1] = (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
        }
        auto turn = [&](int mode, int k, double& ms) -> bool {
            x.fx.mode = mode;
            x.fx.k = k;
            restart();
            double ts = 0.0;
            for (int i = 0; i < n_seq; ++i) {
                if (i == n_warm) ts = clk();
                if (!forward(&seq[(size_t) i], 1, i, 1, lg.data(), err)) return false;
            }
            ms = (clk() - ts) * 1e3 / n_round;
            return true;
        };
        const bool hot = x.hot.want;
        double c_ms = 0.0, miss = 0.0;
        int kmix = 0;
        auto lane_turn = [&](double& ms) -> bool {
            const double cms0 = x.st.cpu_ms;
            const int64_t ce0 = x.st.cpu_experts;
            const bool okl = turn(0, 0, ms);
            if (c_ms == 0.0 && x.st.cpu_experts > ce0) {   // (the first turn's: mix's K)
                c_ms = (x.st.cpu_ms - cms0) / (double) (x.st.cpu_experts - ce0);
                miss = (double) (x.st.cpu_experts - ce0) / ((double) n_seq * std::max(1, x.fx.layers));
            }
            return okl;
        };
        // mix: each token's first K misses a layer on the GPU, K where the two lanes finish together by the rates
        size_t blob = 0;
        for (const Layer& l : x.L)
            if (l.fx_on) blob = std::max(blob, l.blob);
        const double p_ms = x.fx.gbs > 0 ? (double) blob / 1e6 / x.fx.gbs : 0.0;
        std::vector<double> tm[3];
        static const int order[3][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}};   // (the lane first once: K from its turn)
        for (int r = 0; ok && r < rounds; ++r)
            for (int j = 0; ok && j < 3; ++j) {
                const int mode = order[r % 3][j];
                double ms = 0.0;
                if (mode == 0) {
                    ok = lane_turn(ms);
                    if (ok && r == 0) {
                        kmix = c_ms > 0 && p_ms > 0 ? (int) std::lround(miss * c_ms / (c_ms + p_ms)) : 0;
                        if (kmix >= (int) std::ceil(miss)) kmix = (int) std::ceil(miss) - 1;
                    }
                } else if (mode == 1) {
                    ok = turn(1, 0, ms) && x.fetch_restore(err);
                } else {
                    if (kmix < 1) continue;
                    ok = turn(2, kmix, ms);
                }
                if (ok) tm[mode].push_back(ms);
            }
        std::string per[3];
        for (int c = 0; c < 3; ++c) {
            std::vector<double> v = tm[c];
            std::sort(v.begin(), v.end());
            const size_t n = v.size();
            x.fx.ms[c] = n == 0 ? 0.0 : n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
            for (size_t i = 0; i < tm[c].size(); ++i) {
                char b[16];
                std::snprintf(b, sizeof b, "%s%.1f", i ? " " : "", tm[c][i]);
                per[c] += b;
            }
        }
        x.hot.quiet = false;
        restart();
        x.st = keep;
        {
            std::lock_guard<std::mutex> lk(x.cnt_mu);
            x.prof_cnt = keep_cnt;
        }
        for (Gpu& gp : x.G)   // (the fetch's counts: the run's own, as in a start that found the verdict)
            if (ok && gp.fxs.stats) {
                CK(cudaSetDevice(gp.dev));
                CK(cudaMemset(gp.fxs.stats, 0, sizeof(unsigned long long) * 16));
            }
        if (!ok) {
            x.name_fault(err);
            err = "the GPU fetch's measurement: " + err;
            return false;
        }
        int best = 0;
        double bm = x.fx.ms[0];
        for (int c = 1; c <= 2; ++c)
            if (x.fx.ms[c] > 0.0 && x.fx.ms[c] < 0.97 * x.fx.ms[0] && x.fx.ms[c] < bm) {
                best = c;
                bm = x.fx.ms[c];
            }
        x.fx.mode = best;
        x.fx.k = best == 2 ? kmix : 0;
        x.fx.memo = true;
        char vals[160];
        std::snprintf(vals, sizeof vals, "%s %d %.2f %.2f %.2f ", Impl::fetch_name(best), x.fx.k, x.fx.ms[0], x.fx.ms[1],
                      x.fx.ms[2]);
        std::string day = "?";
        {
            const std::time_t now = std::time(nullptr);
            char d[16];
            if (std::strftime(d, sizeof d, "%Y-%m-%d", std::localtime(&now)) > 0) day = d;
        }
        bool kept = false;
        if (!x.fx.file.empty())
            pcie::cal_put(x.fx.file, x.fx.key, std::string(vals) + day, [&](const std::string& tmp, const std::string& f) {
                std::remove(f.c_str());   // (Windows: rename does not replace)
                kept = std::rename(tmp.c_str(), f.c_str()) == 0;
                return kept;
            });
        char buf[640];
        std::snprintf(buf, sizeof buf, "INFO GPU fetch: %s%s - measured on this PC in %.1f s (a token, the median of "
                      "%d rounds of %d: %.1f ms on the CPU lane%s [%s], %.1f with every expert on the GPU [%s], %.1f "
                      "with %d a layer on it [%s]; the lane's %.0f us an expert, %.1f a token a layer); %s %s",
                      Impl::fetch_name(best), best == 2 ? (" " + std::to_string(kmix)).c_str() : "", clk() - t0, rounds,
                      n_round, x.fx.ms[0],
                      hot ? " with HY4_HOT's placement" : "",
                      per[0].c_str(), x.fx.ms[1], per[1].c_str(), x.fx.ms[2], kmix, per[2].c_str(), c_ms * 1e3, miss,
                      kept ? "remembered in" : "not remembered:", x.fx.file.c_str());
        x.info.push_back(buf);
        if (hot) {   // (as the starts after: on with the lane, off with the fetch)
            x.hot.want = false;
            x.hot.on = best == 0;
            x.hot.quiet = false;
            if (best != 0)
                x.info.push_back("INFO HY4_HOT: off with the GPU fetch (the fetch's own cache follows the routing)");
        }
        if (best == 0 && !x.fetch_release(err)) {   // (the lane: as the starts after - no copies)
            x.name_fault(err);
            err = "the GPU fetch's copies: " + err;
            return false;
        }
        if (best != 1 && x.lane) x.q4x_start();   // (the 4-bit copies, as without the fetch)
        if (x.lane) x.route_start();             // (the prompt route: by the fetch's mode)
        return true;
    };
    // The choices a first start on a PC would otherwise measure while it answers - whether the CPU lane's 4-bit copies
    // pay (q4x_trial) and the prompt route's rates (route_add) - measured here instead, before the engine says READY,
    // with their own timing code, on real text: HY4_MEASURE_IDS, a file of token ids (the server writes this install's
    // docs in the model's tokens).  First the copies: a prompt chunk and 64 tokens one at a time give the routing
    // counts they are made by, the lane is left idle until the builder has been through them (and the placer is done),
    // then the text goes on a token at a time until the timed turns decide.  Then the route, looked up again by the
    // key it has now: not in the file, the text read on in chunks of the prompt's size (tensor parallel with the lane: of the
    // size the chunks that choose have - shorter than kTpStream) until its windows agree.  Then
    // the state as loaded (no tokens, the counts and the stats as they were, HY4_HOT's scores untouched - its routes
    // not counted, kept copies given back and made again from the answers) and both remembered as before, so the starts after find them and skip this; a first answer then
    // reads its prompt by the rates later starts use, the same tokens as theirs.  Only where the result is remembered
    // (a data folder named) and only once (no file, HY4_MEASURE=0, or not decided within HY4_MEASURE_S seconds - 300:
    // the answers measure the rest, as before)
    auto measure_pc = [&]() -> bool {
        Impl& x = *m;
        const char* on = std::getenv("HY4_MEASURE");
        const char* path = std::getenv("HY4_MEASURE_IDS");
        if (!x.lane || (on && std::atoi(on) == 0) || !path || !*path) return true;
        // (the copies' verdict to come, remembered; the route measured once it is in - or now, nothing before it)
        const bool want_q = x.q4x_adaptive && !x.q4x_decided && !x.q4x_file.empty();
        const bool q_open = x.q4x_adaptive && !x.q4x_decided;
        const bool want_r = x.route.any && x.route.mode == 0 && !x.route.file.empty() && (want_q || !q_open);
        if (!want_q && !want_r) return true;
        const int V = x.g.n_vocab;
        std::vector<int> text;
        {
            std::ifstream f(path);
            for (std::string line; f && std::getline(f, line);) {
                if (line.empty() || line[0] == '#') continue;
                const char* s = line.c_str();
                while (*s) {
                    char* e = nullptr;
                    const long v = std::strtol(s, &e, 10);
                    if (e == s) {
                        ++s;
                        continue;
                    }
                    if (v >= 0 && v < V) text.push_back((int) v);
                    s = e;
                }
            }
        }
        const int Tc = x.Tc, P = std::min(Tc, 256);
        const int64_t ctx = x.o.max_ctx - 8;
        if ((int64_t) text.size() < 2LL * std::max(Tc, 1024) || P <= hy4::k::kMaxWin || ctx < Tc + 64) {
            x.info.push_back("INFO measuring this PC: not before the first answer (" + std::string(path) + ": " +
                             std::to_string(text.size()) + " tokens, the context " + std::to_string(x.o.max_ctx) +
                             ") - the answers measure it, as before");
            return true;
        }
        auto clk = [] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        const double t0 = clk();
        const double cap_s = [] {
            const char* v = std::getenv("HY4_MEASURE_S");
            return v && *v ? std::max(10.0, std::atof(v)) : 300.0;
        }();
        int n_pl = 0;   // (the lane layers: a token's one-token lane calls)
        for (const Layer& l : x.L)
            if (l.partial()) ++n_pl;
        const long long K = 40LL * x.g.n_layer;   // (q4x_trial's window: calls a side)
        const int q_tokens =
            (int) std::min<long long>(4096, (long long) Impl::kQ4xWindows * (2 * K / std::max(1, n_pl) + 2) + 64);
        // (the route's chunks: the prompt's size - under tensor parallel with the lane, a chunk of kTpStream rows or
        //  more has every member stream its share and takes no route, so the chunks that choose are shorter: the
        //  longest of them, more of them - a window is a chunk or two)
        bool tp_share = false;
        for (const Layer& l : x.lane_layers()) tp_share |= l.partial() && l.tpm >= 0 && !l.stream_e.empty();
        const int Rc = tp_share ? std::min(Tc, Impl::kTpStream - 1) : Tc;
        const int r_chunks = (Rc < Tc ? 4 : 1) * (Impl::kRouteWindows + 2);
        std::string plan;
        if (want_q) plan = " the CPU lane's 4-bit expert copies (a decode of up to " + std::to_string(q_tokens) + " tokens)";
        if (want_r)
            plan += std::string(want_q ? ", then" : "") + " the prompt route (up to " + std::to_string(r_chunks) +
                    " chunks of " + std::to_string(Rc) + " tokens)";
        std::fprintf(stderr, "maya-hy4: measuring this PC once, before the first answer:%s - on %zu tokens of text, %.0f s "
                     "at most; remembered, the next starts skip it\n", plan.c_str(), text.size(), cap_s);
        const Stats keep = x.st;
        std::vector<uint32_t> keep_cnt;   // (the text's routes not counted: the profile as the starts after see it)
        {
            std::lock_guard<std::mutex> lk(x.cnt_mu);
            keep_cnt = x.prof_cnt;
        }
        LaneCount& lc = lane_count();
        const long long keep_ent = lc.entries.load(), keep_q4 = lc.q4x.load();
        const bool quiet = x.hot.quiet;
        x.hot.quiet = true;   // (HY4_HOT: its routes neither counted nor swapped - its scores as loaded)
        auto restart = [&] {
            x.tokens.clear();
            x.end = 0;
            x.ring_lo = 0;
            x.mtp_done = 0;
        };
        restart();
        std::vector<float> lg((size_t) V);
        size_t at = 0;   // (the text's next token)
        int64_t pos = 0;
        std::vector<int> ids;
        auto feed = [&](int n) -> bool {   // (the text's next n tokens after the last ones; from position 0 when full)
            if (pos + n > ctx) {
                restart();
                pos = 0;
            }
            ids.resize((size_t) n);
            for (int i = 0; i < n; ++i, at = (at + 1) % text.size()) ids[(size_t) i] = text[at];
            if (!forward(ids.data(), n, pos, 1, lg.data(), err)) return false;
            pos += n;
            return true;
        };
        auto nap = [&](double secs, auto&& done) {   // (the lane idle: its builder and placer at work), the seconds
            const double ts = clk(), until = std::min(t0 + cap_s, ts + secs);
            while (!done() && clk() < until) std::this_thread::sleep_for(std::chrono::milliseconds(50));
            return clk() - ts;
        };
        bool ok = true;
        std::string how;
        double q_s = 0, r_s = 0, wait_s = 0;
        if (want_q) {
            const double tq = clk();
            // the routing counts: a prompt chunk and 64 tokens one at a time; the copies made from them while the lane
            // is idle - 64 more tokens a round while the builder finds fewer than its trial needs.  The turns wait
            // meanwhile (q4x_hold); turns the warm-up's counts started - copies of the few experts its one repeated
            // token routes to - start again from these
            x.q4x_hold.store(true);
            if (lc.q4x_mode.load() == 2) {
                lc.q4x_mode.store(0);
                for (int k = 0; k < 2; ++k) lc.trial_calls[k] = lc.trial_entries[k] = 0, lc.trial_s[k] = 0;
                x.q4x_windows = 0;
            }
            ok = feed(P);
            for (int i = 0; ok && i < 64; ++i) ok = feed(1);
            auto built = [&](int p0) {   // (a whole pass of the builder after the counts: two from p0 on; or it ended)
                return x.q4x_over.load() || x.q4x_passes.load() >= p0 + 2;
            };
            bool primed = false;
            for (int round = 0; ok && !primed && round < 4 && clk() - t0 < cap_s; ++round) {
                if (round > 0)
                    for (int i = 0; ok && i < 64; ++i) ok = feed(1);
                const int p0 = x.q4x_passes.load();
                wait_s += nap(120.0, [&] { return built(p0) && !x.placing.load(); });
                primed = built(p0) && !x.placing.load() && x.q4x_made.load() >= 64 && x.q4x_pass.load();
                if (x.q4x_over.load()) break;
            }
            x.q4x_hold.store(false);
            if (ok && primed)   // (the timed turns: the text on, a token at a time, until two windows agree)
                for (int i = 0; ok && !x.q4x_decided && i < q_tokens && clk() - t0 < cap_s; ++i) ok = feed(1);
            q_s = clk() - tq;
            how = !x.q4x_decided ? " the 4-bit copies not decided (the answers go on timing them)"
                  : lc.q4x_mode.load() == 1 ? " the 4-bit copies kept (made again from the answers)"
                                            : " the 4-bit copies dropped";
            // (the route, as a start after this one finds it: by the key it has now)
            if (ok && x.q4x_decided) x.route_again();
        }
        if (ok && x.route.any && x.route.mode == 0 && !x.route.file.empty() && !(x.q4x_adaptive && !x.q4x_decided)) {
            const double tr = clk();
            if (x.placing.load()) wait_s += nap(cap_s, [&] { return !x.placing.load(); });
            restart();
            pos = 0;
            for (int c = 0; ok && x.route.mode == 0 && c < r_chunks && clk() - t0 < cap_s; ++c) ok = feed(Rc);
            r_s = clk() - tr;
            if (x.route.mode == 1) {
                const Impl::Route measured = x.route;
                x.route_again();   // (the rates as written: the starts after read the same digits)
                const bool kept = x.route.mode == 1;
                if (!kept) x.route = measured;   // (not written: this run keeps its own)
                how += std::string(how.empty() ? "" : ";") + " the prompt route's rates " +
                       (kept ? "remembered" : "kept for this run");
            } else {
                how += std::string(how.empty() ? "" : ";") + " the prompt route not settled (the prompts go on timing it)";
            }
        } else if (ok && want_r && x.route.mode == 1) {
            how += std::string(how.empty() ? "" : ";") + " the prompt route's rates were in the file already";
        }
        restart();
        x.st = keep;
        {
            std::lock_guard<std::mutex> lk(x.cnt_mu);
            x.prof_cnt = keep_cnt;
        }
        lc.entries.store(keep_ent);
        lc.q4x.store(keep_q4);
        x.hot.quiet = quiet;
        // (the copies kept: the text's given back, made again from the answers' counts as at the starts after)
        if (want_q && x.q4x_decided && lc.q4x_mode.load() == 1 && x.q4x_builder.joinable()) x.q4x_fresh();
        if (ok && x.fx.layers > 0 && x.fx.mode == 1) ok = x.fetch_restore(err);   // (the slots as loaded again)
        if (!ok) {
            x.name_fault(err);
            err = "measuring this PC: " + err;
            return false;
        }
        char buf[240];
        std::snprintf(buf, sizeof buf, "INFO measured this PC once in %.0f s, before the first answer (the copies %.0f s, "
                      "the route %.0f s; %.0f s of it waiting for the lane's builder / placer):", clk() - t0, q_s, r_s,
                      wait_s);
        x.info.push_back(buf + how);
        std::fprintf(stderr, "maya-hy4: %s%s\n", buf + 5, how.c_str());
        return true;
    };
    // (the restore points start after the warm-up and the measuring: their forwards are not a client's sequence)
    if (std::getenv("HY4_NO_WARMUP")) return measure() && m->lend_init(err) && m->snap_setup(err) && pr2_slots();
    const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const Stats keep = m->st;
    const int T = std::min<int64_t>(m->Tc, m->o.max_ctx - 8), V = m->g.n_vocab;
    if (T < 2) return pr2_slots();
    std::vector<int> ids((size_t) std::max(T, hy4::k::kMaxWin), m->g.bos >= 0 && m->g.bos < V ? m->g.bos : 0);
    std::vector<float> lg((size_t) hy4::k::kMaxWin * V);
    m->hot.quiet = true;   // (HY4_HOT: the warm-up's routes not counted)
    m->pf_probe();         // (the members' caches, before a window reads the experts the probe times)
    bool ok = forward(ids.data(), T, 0, 1, lg.data(), err) && forward(ids.data(), 4, T, 4, lg.data(), err);
    // (the other window sizes a decode takes - 1 to 3 and 5 with the drafter's drafts, up to 16 with the copy's: each
    //  size's kernels are their own instances, loaded at their first launch - a request's first window of a size waited
    //  for them, tenths of a second on nine GPUs.  HY4_WARM_WINDOWS=0: the window of 4 alone, as before)
    int wpos = T + 4;
    if (!(std::getenv("HY4_WARM_WINDOWS") && std::atoi(std::getenv("HY4_WARM_WINDOWS")) == 0))
        for (int t : {1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}) {
            if (!ok || (int64_t) wpos + t + 8 >= m->o.max_ctx || t > hy4::k::kMaxWin) break;
            ok = forward(ids.data(), t, wpos, t, lg.data(), err);
            wpos += t;
        }
    m->hot.quiet = false;
    if (ok) {   // (NaN logits: every answer wrong and a draft without a top token - #1084 - said at the start instead)
        size_t nan = 0;
        for (size_t i = 0; i < (size_t) 4 * V; ++i) nan += std::isnan(lg[i]) ? 1 : 0;
        if (nan > 0) {
            err = "the logits came out NaN (" + std::to_string(nan) + " of " + std::to_string((size_t) 4 * V) +
                  " values): wrong numbers on this PC (with several GPUs: HY4_HOST_STAGE=1 hands their activations over "
                  "through host memory)";
            ok = false;
        }
    }
    if (ok && (has_mtp() || has_dfly2())) {
        std::vector<int> d;
        std::vector<float> c;
        const int bad0 = m->n_bad_drafts;
        if (has_dfly2()) {
            const int nd = std::max(1, m->df.n_def);
            // Warm up T=1 first (probes heads_one if auto) then capture default-n CUDA graph before READY
            ok = draft(ids[0], wpos, 1, 0.0f, d, c, err) && draft(ids[0], wpos, nd, 0.0f, d, c, err) &&
                 draft(ids[0], wpos, nd, 0.0f, d, c, err);
        } else {
            ok = draft(ids[0], wpos, 3, 0.0f, d, c, err);
        }
        if (ok && m->n_bad_drafts > bad0)
            m->info.push_back("NOTE the warm-up's draft had no top token (its logits not finite): drafts stop at such a step");
    }
    if (ok && m->vis) {   // (the tower's kernels and cuBLAS's start, and its weights read once: a small grey picture)
        const int f = m->vgeo.factor() * 2;
        std::vector<uint8_t> px((size_t) f * f * 3, 128);
        std::vector<float> rows;
        ok = encode_image(px.data(), f, f, rows, err);
    }
    m->tokens.clear();
    m->end = 0;
    m->mtp_done = 0;
    m->ring_lo = 0;
    m->st = keep;
    if (ok && m->fx.layers > 0 && m->fx.mode == 1) ok = m->fetch_restore(err);   // (the slots as loaded again)
    if (!ok) {
        m->name_fault(err);
        err = "the warm-up: " + err;
        return false;
    }
    const double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    char buf[160];
    std::snprintf(buf, sizeof buf, "INFO warmed up in %.1f s (a prompt chunk, a token window, a draft%s)", t1 - t0,
                  m->vis ? ", a picture" : "");
    m->info.push_back(buf);
    // (HY4_LEND: its lending starts after the warm-up and the measuring - their forwards on the load's carve)
    if (!(measure() && measure_pc() && m->lend_init(err) && m->snap_setup(err) &&
          m->pp_init(err)))   // (HY4_PP: gates, buffers and INFO line - after the warm-up)
        return false;
    return pr2_slots();   // (PR2) --parallel N: after all allocations, each extra conversation's cache/cursor set
}

bool Model::resumable(int64_t pos) const {
    // (the rows a forward from pos reads before it: its window's, and its indexer pool's first rows - hy4_ring.hpp)
    return ring_holds(pos, m->end, m->ring_lo, m->ring, (int64_t) std::max(m->g.n_swa, m->g.ix_kpool) - 1);
}
int64_t Model::end() const { return m->end; }
// (PR2) multi-conversation binding: N=1 (the default) never touches a cache pointer or cursor.
int Model::n_seq() const { return m->n_seq_; }
void Model::sync_all() {
    if (m->n_seq_ <= 1) return;
    int dev0 = 0;
    cudaGetDevice(&dev0);
    for (Gpu& gp : m->G) { cudaSetDevice(gp.dev); cudaDeviceSynchronize(); }
    if (m->hm.s) { cudaSetDevice(m->hm.dev); cudaDeviceSynchronize(); }
    cudaSetDevice(dev0);
}
void Model::seq_bind(int s) {
    Impl& I = *m;
    if (I.n_seq_ <= 1 || s == I.cur_) return;
    if (s < 0 || s >= I.n_seq_) return;
    I.mtp_settle();   // (PR2) a queued MTP pass writes shared scratch: settle it before the live state changes
    I.save_state(I.sessions_[(size_t) I.cur_]);
    I.apply_state(I.sessions_[(size_t) s]);
    I.cur_ = s;
}
int64_t Model::restore(const int* ids, int64_t upto, std::string& err) { return m->snap_restore(ids, upto, err); }

// ---- conversations kept aside (hy4_main.cpp's MAYA_HY4_SLOT_*; DeepSeek's slot_save / slot_load, #356).  A slot, by
// position (u64 little endian but the tokens, int32): "HY4SLOT1", the identity's length and bytes, n, keep, the MTP
// cache's valid rows, the n tokens; then each layer of the trunk in order and the MTP block, a block each - its byte
// count, then (an indexed layer) its latent rows of positions [0, n), its pooled keys of the n / kpool complete groups,
// its value | gate rows of positions [n - keep, n), or (a sliding-window layer) its latent rows of [n - keep, n); the
// final-state ring's rows of [n - keep, n) (a block too); "HY4SLOT1" again.  Under tensor parallel member 0's copy is
// saved (the members' are the same: the same sums feed every one) and a load writes every member's.
namespace {
constexpr uint64_t kHy4SlotMagic = 0x31544f4c53345948ull;   // "HY4SLOT1"
}

int64_t Model::ring_rows() const { return m->ring; }

std::string Model::slot_identity_for(bool ablated) const {
    const Impl& I = *m;
    std::string id = std::string("maya-hy4-session-1 engine=") + MAYA_VERSION + " layers=" + std::to_string(I.g.n_layer) +
                     " embd=" + std::to_string(I.g.n_embd) + " kv=" + std::to_string(I.g.kv_row()) +
                     std::string(kv::fmt_name(I.kv_fmt)) +
                     (I.kv_fmt == kv::KvFmt::F16 || I.kv_fmt == kv::KvFmt::Q8 ? "" : "#" + std::to_string((int) I.kv_fmt)) +
                     " swa=" + std::to_string(I.g.n_swa) + " ix=" +
                     std::to_string(I.g.ix_dim) + "/" + std::to_string(I.g.ix_kpool) + " mtp=" + (I.M.mtp ? "1" : "0");
    std::vector<std::pair<std::string, uintmax_t>> files;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(I.pk.dir, ec))
        if (e.is_regular_file(ec)) files.emplace_back(e.path().filename().string(), e.file_size(ec));
    std::sort(files.begin(), files.end());
    for (const auto& [name, size] : files)
        if (name.find("expert-hot") == std::string::npos && name.find("vram-late") == std::string::npos &&
            name.rfind("slot", 0) != 0)   // (the files a start writes itself are not the model)
            id += " " + name + ":" + std::to_string(size);
    if (ablated && !I.abl_on.empty()) {
        uint64_t h = 14695981039346656037ull;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(I.abl_dir.data());
        for (size_t i = 0; i < I.abl_dir.size() * sizeof(float); ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
        const float sc = I.abl_scale == 0.0f ? 0.0f : I.abl_scale;
        uint32_t sb = 0;
        std::memcpy(&sb, &sc, 4);
        char tag[48];
        std::snprintf(tag, sizeof tag, " ablate=%016llx:%08x", (unsigned long long) h, (unsigned) sb);
        id += tag;
    }
    return id;
}

std::string Model::slot_identity() const { return slot_identity_for(ablating()); }
bool Model::ablate_loaded() const { return m->ablate_loaded(); }
void Model::set_ablate(bool on) {
    Impl& I = *m;
    if (I.abl_on.empty()) return;
    const int sq = I.cur_ >= 0 && I.cur_ < (int) I.abl_on.size() ? I.cur_ : 0;
    const uint8_t v = on ? 1 : 0;
    if (I.abl_on[(size_t) sq] != v) {
        I.abl_on[(size_t) sq] = v;
        snap_drop(I.snaps, 0);
    }
}
bool Model::ablating() const { return m->ablating(); }

uint64_t Model::slot_bytes(int64_t n, int64_t keep) const {
    const Impl& I = *m;
    const uint64_t kvb = I.kv_rb(), pb = I.pool_b(), D = (uint64_t) I.g.ix_dim, kp = (uint64_t) I.g.ix_kpool;
    uint64_t b = 8 * 6 + slot_identity().size() + 4 * (uint64_t) n;   // (the two magics, four sizes; the tokens)
    auto layer = [&](const Layer& l) {
        b += 8;
        if (l.swa) b += (uint64_t) keep * kvb;
        else b += (uint64_t) n * kvb + (uint64_t) n / kp * D * pb + (uint64_t) keep * 2 * D * pb;
    };
    for (int il = 0; il < I.g.n_layer; ++il) layer(I.tp > 1 ? I.TL[0][(size_t) il] : I.L[(size_t) il]);
    if (I.M.mtp) layer(I.M);
    if (I.hring) b += 8 + (uint64_t) keep * (uint64_t) I.g.n_embd * 4;
    return b;
}

uint64_t Model::slot_save(const std::vector<int>& toks, int64_t keep, std::vector<uint8_t>& out, std::string& err) {
    Impl& I = *m;
    const int64_t n = (int64_t) toks.size(), R = I.ring;
    if (n <= 0 || n > I.end) {
        err = n <= 0 ? "no conversation" : "the tokens go past the caches";
        return 0;
    }
    if ((int64_t) I.tokens.size() < n || !std::equal(toks.begin(), toks.end(), I.tokens.begin())) {
        err = "the tokens are not the caches' own";
        return 0;
    }
    // the ring rows kept: at most what the ring still holds of [n - keep, n), and at least the window a forward at n reads
    const int64_t lo = std::max(I.ring_lo, I.end - R), back = std::max(I.g.n_swa, I.g.ix_kpool) - 1;
    keep = std::min({std::max<int64_t>(keep, 0), n, R, n - std::max<int64_t>(lo, 0)});
    if (keep < std::min(n, back + 1)) {
        err = "the rings no longer hold the window before the conversation's end";
        return 0;
    }
    Impl::LendHold lend_hold(I);   // (HY4_LEND: its copiers quiet while the GPUs are read)
    I.mtp_settle();
    for (Gpu& gp : I.G) {
        cudaSetDevice(gp.dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = std::string("a GPU: ") + cudaGetErrorString(cudaGetLastError());
            return 0;
        }
    }
    const std::string id = slot_identity();
    out.assign(slot_bytes(n, keep), 0);
    size_t off = 0;
    auto put = [&](uint64_t v) {
        std::memcpy(out.data() + off, &v, 8);
        off += 8;
    };
    put(kHy4SlotMagic);
    put(id.size());
    std::memcpy(out.data() + off, id.data(), id.size());
    off += id.size();
    put((uint64_t) n);
    put((uint64_t) keep);
    put((uint64_t) std::min(I.mtp_done, n));
    std::memcpy(out.data() + off, toks.data(), 4 * (size_t) n);
    off += 4 * (size_t) n;
    bool ok = true;
    auto get_rows = [&](const void* dev, size_t rb, int64_t p0, int64_t cnt, int64_t ring) {   // (positions -> out)
        const uint8_t* d = static_cast<const uint8_t*>(dev);
        if (!ring) {
            ok = ok && cudaMemcpy(out.data() + off, d + (size_t) p0 * rb, (size_t) cnt * rb, cudaMemcpyDeviceToHost) == cudaSuccess;
        } else if (cnt > 0) {
            const int64_t s = p0 % ring, a = std::min(cnt, ring - s);
            ok = ok && cudaMemcpy(out.data() + off, d + (size_t) s * rb, (size_t) a * rb, cudaMemcpyDeviceToHost) == cudaSuccess;
            if (cnt > a)
                ok = ok && cudaMemcpy(out.data() + off + (size_t) a * rb, d, (size_t) (cnt - a) * rb,
                                      cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        off += (size_t) cnt * rb;
    };
    const size_t kvb = I.kv_rb(), pb = I.pool_b(), D = (size_t) I.g.ix_dim, kp = (size_t) I.g.ix_kpool;
    // (KV streaming: an indexed layer's rows of every position in pinned memory - the VRAM ring holds copies of the
    //  newest; KV spill: the newest tier's there, in slot p % hres where htag says so, the older ones on the drive)
    bool spill_short = false;
    auto host_rows = [&](const Layer& l) {
        uint8_t* dst = out.data() + off;
        const uint8_t* base = (const uint8_t*) l.hrows;
        off += (size_t) n * kvb;
        if (!l.hidx) {
            std::memcpy(dst, base, (size_t) n * kvb);
            return;
        }
        // (the MTP block's rows trail the trunk's: past mtp_done none is stored yet - those go as zeros, as unread as
        //  without spill)
        const int64_t H = l.hres, done = I.sp_done[(size_t) l.region], valid = l.mtp ? std::min(I.mtp_done, n) : n;
        std::vector<int> ht((size_t) H);
        if (cudaMemcpy(ht.data(), l.htag, sizeof(int) * (size_t) H, cudaMemcpyDeviceToHost) != cudaSuccess) {
            ok = false;
            return;
        }
        std::lock_guard<std::mutex> lk(I.sp_mu);
        if (valid < n) std::memset(dst + (size_t) valid * kvb, 0, (size_t) (n - valid) * kvb);
        for (int64_t p = 0; p < valid && ok;) {   // (runs within a block of 64: hres is a multiple of 64, no run wraps)
            const bool here = ht[(size_t) (p % H)] == (int) p;
            int64_t k = 1;
            while (p + k < valid && (p + k) % 64 != 0 && (ht[(size_t) ((p + k) % H)] == (int) (p + k)) == here) ++k;
            if (here) std::memcpy(dst + (size_t) p * kvb, base + (size_t) (p % H) * kvb, (size_t) k * kvb);
            else if (p + k <= done) ok = I.sp_file.read(dst + (size_t) p * kvb, (size_t) k * kvb, I.sp_off(l.region, p));
            else ok = false, spill_short = true;
            p += k;
        }
    };
    auto layer = [&](const Layer& l) {
        cudaSetDevice(I.G[(size_t) l.gpu].dev);
        const size_t at = off;
        off += 8;
        if (l.swa) {
            get_rows(l.kv, kvb, n - keep, keep, l.ring);
        } else {
            if (l.res > 0) host_rows(l);
            else get_rows(l.kv, kvb, 0, n, 0);
            get_rows(l.pooled, D * pb, 0, n / (int64_t) kp, 0);
            get_rows(l.ivg, 2 * D * pb, n - keep, keep, R);
        }
        const uint64_t b = off - at - 8;
        std::memcpy(out.data() + at, &b, 8);
    };
    for (int il = 0; il < I.g.n_layer && ok; ++il) layer(I.tp > 1 ? I.TL[0][(size_t) il] : I.L[(size_t) il]);
    if (I.M.mtp && ok) layer(I.M);
    if (I.hring && ok) {
        cudaSetDevice(I.G[(size_t) I.head_gpu].dev);
        const size_t at = off;
        off += 8;
        get_rows(I.hring, (size_t) I.g.n_embd * 4, n - keep, keep, R);
        const uint64_t b = off - at - 8;
        std::memcpy(out.data() + at, &b, 8);
    }
    if (!ok) {
        err = spill_short ? "KV spill: a row neither in RAM nor on the drive (a bug)"
                          : std::string("a copy from a GPU or the drive: ") + cudaGetErrorString(cudaGetLastError());
        out.clear();
        return 0;
    }
    put(kHy4SlotMagic);
    if (off != out.size()) {
        err = "the slot's size is not its plan's (a bug)";
        out.clear();
        return 0;
    }
    return out.size();
}

bool Model::slot_load(const uint8_t* data, size_t bytes, std::vector<int>& toks, int64_t& keep, std::string& err) {
    Impl& I = *m;
    size_t off = 0;
    auto get = [&](uint64_t& v) {
        if (off + 8 > bytes) return false;
        std::memcpy(&v, data + off, 8);
        off += 8;
        return true;
    };
    uint64_t magic = 0, idn = 0, n = 0, kp_ = 0, md = 0;
    if (!get(magic) || magic != kHy4SlotMagic || !get(idn) || idn == 0 || idn > (1u << 20) || off + idn > bytes) {
        err = "not a maya-hy4 slot";
        return false;
    }
    const std::string id(reinterpret_cast<const char*>(data + off), (size_t) idn), mine = slot_identity();
    off += (size_t) idn;
    if (id != mine) {
        err = "a slot of another engine or model";
        return false;
    }
    if (!get(n) || !get(kp_) || !get(md)) {
        err = "a slot cut short";
        return false;
    }
    const int64_t R = I.ring, back = std::max(I.g.n_swa, I.g.ix_kpool) - 1;
    if (n == 0 || (int64_t) n > I.o.max_ctx || (int64_t) kp_ > (int64_t) n || (int64_t) kp_ > R ||
        (int64_t) kp_ < std::min<int64_t>((int64_t) n, back + 1) || md > n) {
        err = "a slot this start's context or rings do not take";
        return false;
    }
    keep = (int64_t) kp_;
    if (bytes != slot_bytes((int64_t) n, keep)) {
        err = "a slot of the wrong size";
        return false;
    }
    toks.assign((size_t) n, 0);
    std::memcpy(toks.data(), data + off, 4 * (size_t) n);
    off += 4 * (size_t) n;
    Impl::LendHold lend_hold(I);   // (HY4_LEND: its copiers quiet while the caches are written)
    I.mtp_settle();
    for (Gpu& gp : I.G) {
        cudaSetDevice(gp.dev);
        cudaDeviceSynchronize();
    }
    // (from the first row written on, a failure leaves the model empty: never two conversations' rows mixed)
    bool ok = true, wrote = false;
    auto put_rows = [&](void* dev, size_t rb, int64_t p0, int64_t cnt, int64_t ring, size_t src) {
        uint8_t* d = static_cast<uint8_t*>(dev);
        wrote = true;
        if (!ring) {
            ok = ok && cudaMemcpy(d + (size_t) p0 * rb, data + src, (size_t) cnt * rb, cudaMemcpyHostToDevice) == cudaSuccess;
        } else if (cnt > 0) {
            const int64_t s = p0 % ring, a = std::min(cnt, ring - s);
            ok = ok && cudaMemcpy(d + (size_t) s * rb, data + src, (size_t) a * rb, cudaMemcpyHostToDevice) == cudaSuccess;
            if (cnt > a)
                ok = ok && cudaMemcpy(d, data + src + (size_t) a * rb, (size_t) (cnt - a) * rb,
                                      cudaMemcpyHostToDevice) == cudaSuccess;
        }
    };
    const int64_t N = (int64_t) n;
    const size_t kvb = I.kv_rb(), pb = I.pool_b(), D = (size_t) I.g.ix_dim, kp = (size_t) I.g.ix_kpool;
    // KV streaming: an indexed layer's rows of every position into pinned memory (once: its tensor-parallel members
    // share them), the newest res into the VRAM ring with their tags (every other slot's tag -1: read from the host).
    // KV spill: the newest tier's rows (hres) in their slots, htag and hidx naming them, the older ones onto the drive
    // (the region's mark there: sp_done), each copy's slots for a read from the drive empty
    std::vector<const void*> hosts_done;
    auto stream_rows = [&](Layer* l, size_t src) {
        const int64_t res = l->res, v0 = std::max<int64_t>(0, N - res);
        wrote = true;
        std::vector<int> tg((size_t) res, -1);
        for (int64_t p = v0; p < N; ++p) tg[(size_t) (p % res)] = (int) p;
        put_rows(l->kv, kvb, v0, N - v0, res, src + (size_t) v0 * kvb);
        ok = ok && cudaMemcpy(l->tag, tg.data(), sizeof(int) * (size_t) res, cudaMemcpyHostToDevice) == cudaSuccess;
        l->hi = N;
        const bool first = std::find(hosts_done.begin(), hosts_done.end(), (const void*) l->hrows) == hosts_done.end();
        if (first) hosts_done.push_back(l->hrows);
        uint8_t* base = (uint8_t*) l->hrows;
        if (!l->hidx) {
            if (first) std::memcpy(base, data + src, (size_t) N * kvb);
            return;
        }
        const int64_t H = l->hres, t0 = std::max<int64_t>(0, N - H);
        if (first) {
            for (int64_t p = t0; p < N;) {
                const int64_t s = p % H, k = std::min(N - p, H - s);
                std::memcpy(base + (size_t) s * kvb, data + src + (size_t) p * kvb, (size_t) k * kvb);
                p += k;
            }
            std::lock_guard<std::mutex> lk(I.sp_mu);
            I.sp_done[(size_t) l->region] = 0;   // (nothing of the region's file trusted while it is written)
            for (int64_t p = 0; p < t0 && ok;) {
                const int64_t k = std::min(t0 - p, 64 - p % 64);
                ok = I.sp_file.write(data + src + (size_t) p * kvb, (size_t) k * kvb, I.sp_off(l->region, p));
                p += k;
            }
            if (ok) I.sp_done[(size_t) l->region] = t0;
        }
        std::vector<int> ht((size_t) H, -1), hx((size_t) I.o.max_ctx, -1);
        for (int64_t p = t0; p < N; ++p) {
            ht[(size_t) (p % H)] = (int) p;
            hx[(size_t) p] = (int) (p % H);
        }
        ok = ok && cudaMemcpy(l->htag, ht.data(), sizeof(int) * ht.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(l->hidx, hx.data(), sizeof(int) * hx.size(), cudaMemcpyHostToDevice) == cudaSuccess;
        std::fill(l->fpos.begin(), l->fpos.end(), -1);
        l->fcur = 0;
    };
    // a block into every copy of the layer (tensor parallel: each member's)
    auto layer = [&](std::vector<Layer*> copies) {
        uint64_t b = 0;
        if (!get(b) || off + b > bytes) {
            ok = false;
            return;
        }
        for (Layer* l : copies) {
            cudaSetDevice(I.G[(size_t) l->gpu].dev);
            size_t src = off;
            if (l->swa) {
                put_rows(l->kv, kvb, N - keep, keep, l->ring, src);
            } else {
                if (l->res > 0) stream_rows(l, src);
                else put_rows(l->kv, kvb, 0, N, 0, src);
                src += (size_t) N * kvb;
                put_rows(l->pooled, D * pb, 0, N / (int64_t) kp, 0, src);
                src += (size_t) (N / (int64_t) kp) * D * pb;
                put_rows(l->ivg, 2 * D * pb, N - keep, keep, R, src);
            }
        }
        off += (size_t) b;
    };
    for (int il = 0; il < I.g.n_layer && ok; ++il) {
        std::vector<Layer*> copies;
        if (I.tp > 1) {
            for (auto& tl : I.TL) copies.push_back(&tl[(size_t) il]);
            if (I.df.on && I.df.tp_shadow) {
                const int dsl = I.df.slot(il);
                if (dsl >= 0) copies.push_back(&I.df.L[(size_t) dsl]);
            }
        } else {
            copies.push_back(&I.L[(size_t) il]);
        }
        layer(copies);
    }
    if (I.M.mtp && ok) layer({&I.M});
    if (I.hring && ok) {
        uint64_t b = 0;
        if (!get(b) || off + b > bytes) ok = false;
        else {
            cudaSetDevice(I.G[(size_t) I.head_gpu].dev);
            put_rows(I.hring, (size_t) I.g.n_embd * 4, N - keep, keep, R, off);
            off += (size_t) b;
        }
    }
    uint64_t tail = 0;
    if (ok && (!get(tail) || tail != kHy4SlotMagic || off != bytes)) ok = false;
    if (ok)
        for (Gpu& gp : I.G) {
            cudaSetDevice(gp.dev);
            ok = ok && cudaDeviceSynchronize() == cudaSuccess;
        }
    if (!ok) {
        err = "a slot that did not load whole";
        if (wrote) {   // (the caches hold part of it: nothing of either conversation is trusted)
            I.end = 0;
            I.tokens.clear();
            I.ring_lo = 0;
            I.mtp_done = 0;
            I.mtp_apos = -1;
            std::fill(I.sp_done.begin(), I.sp_done.end(), 0);   // (KV spill: the drive's rows are not this one's)
        }
        return false;
    }
    // the caches now hold the slot's conversation: as after a rewind to its end (a forward from n, or back to any
    // position whose window is kept, continues it)
    I.tokens = toks;
    I.end = N;
    I.ring_lo = N - keep;
    I.mtp_done = (int64_t) md;
    I.mtp_apos = -1;
    I.mtp_atok = -1;
    I.df.snap_p0 = -1;
    I.df.snap_T = 0;
    return true;
}

bool Model::forward(const int* ids, int n, int64_t pos0, int want, float* logits_out, std::string& err,
                    const SampleSpec* samp) {
    if (n <= 0) {
        err = "an empty forward";
        return false;
    }
    if (!resumable(pos0)) {
        err = "position " + std::to_string(pos0) + ": the sliding-window caches no longer hold the window before it";
        return false;
    }
    if (pos0 + n > m->o.max_ctx) {
        err = "the context is full (" + std::to_string(m->o.max_ctx) + " tokens)";
        return false;
    }
    want = std::max(0, std::min(want, n));
    if (want > W) {
        err = "logits of at most " + std::to_string(W) + " positions a call";
        return false;
    }
    m->tops_n = 0;
    m->samps_n = 0;
    m->topk_n = 0;
    m->last_topk = 0;
    const bool want_tk = samp != nullptr && samp->top_k > 0 && samp->top_k <= 64 && logits_out == nullptr && m->h_topk != nullptr;
    const bool want_gs = samp != nullptr && samp->top_k <= 0 && samp->temperature > 0.0f && logits_out == nullptr && m->h_samp != nullptr;
    m->cur_samp = (want_tk || want_gs) ? samp : nullptr;
    if (m->cur_samp != nullptr) {
        m->last_samp_temp = samp->temperature;
        m->last_topk = samp->top_k;
        for (int i = 0; i < W; ++i) m->last_samp_drafts.id[i] = i < samp->n_draft ? samp->drafts[i] : -1;
    }
    struct ClearSamp {
        const SampleSpec*& p;
        ~ClearSamp() { p = nullptr; }
    } clear_samp{m->cur_samp};
    // (HY4_HOT: the last token window's rows before pos0 were kept - their routes count - the others are read again
    //  or were drafts not kept; this one's rows wait until the next forward or Model::answered says which are kept.
    //  No experts move here: an answer runs on one placement)
    m->hot.rec = false;
    if (m->hot.on && !m->hot.quiet) {
        m->hot_settle(pos0);
        if (n <= W) {
            m->hot.rec = true;
            m->hot.pend_pos = pos0;
            m->hot.pend_T = n;
        }
    }
    m->ring_lo = ring_lo_at(pos0, m->ring_lo, m->end, m->ring);   // (#1091)
    snap_drop(m->snaps, pos0);   // (restore points past pos0 are another sequence's)
    m->tokens.resize((size_t) pos0);
    // (the MTP cache's rows from pos0 on are the drafts' own - but the row at pos0 when this is the token the last
    //  drafts started from, there: that one is the model's)
    const bool anchor = pos0 == m->mtp_apos && ids[0] == m->mtp_atok && m->mtp_done == pos0 + 1 && m->imgs.empty() &&
                        !std::getenv("HY4_MTP_FULL");
    if (!anchor) m->mtp_done = std::min(m->mtp_done, pos0);
    m->mtp_apos = -1;
    m->tokens.insert(m->tokens.end(), ids, ids + n);
    m->end = pos0;
    // (HY4_LEND: a prompt's carve on the lending GPUs, their lent experts out of the maps first; a token window's: the
    //  decode carve, resumed where a picture or a failed prompt left a GPU suspended)
    if (!m->lend_enter(n, err)) {
        m->name_fault(err);
        return false;
    }
    // the last chunk takes the last min(n, Tc) tokens (the wanted rows among them), the ones before it chunks of Tc
    // (HY4_EVEN_CHUNKS=1: a prompt of more than Tc tokens in its fewest chunks of even size - each one's streamed
    //  experts (HY4_PSTREAM) then covered by its own work, no short chunk paying a whole layer's copies for a few rows)
    static const bool even = std::getenv("HY4_EVEN_CHUNKS") && std::atoi(std::getenv("HY4_EVEN_CHUNKS")) != 0;
    int Tc = m->Tc;
    if (even && n > Tc) {
        const int nch = (n + Tc - 1) / Tc, per = (n + nch - 1) / nch;
        if (n - (nch - 1) * per >= std::max(1, want)) Tc = per;
    }
    const int last = n > Tc && Tc != m->Tc ? n - (n - 1) / Tc * Tc : std::min(n, Tc), head = n - last;
    int done = 0;
    if (m->pp_go(n)) {   // (HY4_PP=1 - the chunks pipelined over the two GPUs, end and st.tokens with them)
        if (!m->pp_forward(ids, n, pos0, want, logits_out, err)) {
            m->name_fault(err);
            return false;
        }
        done = n;
    }
    while (done < n) {
        const int T = done < head ? std::min(Tc, head - done) : last;
        if (m->spill() && !m->spill_flush(pos0 + done, pos0 + done, err)) return false;
        if (!m->snap_take(pos0 + done, err)) return false;   // (restore points the window may write over)
        if (!m->window(ids + done, T, pos0 + done, done + T == n ? want : 0, logits_out, err)) {
            m->name_fault(err);
            return false;
        }
        if (!m->sp_err.empty()) {
            err = m->sp_err;
            return false;
        }
        done += T;
        m->end = pos0 + done;
        m->st.tokens += T;
    }
    if (n > W && !m->lend_leave(err)) {   // (HY4_LEND: the decode carve again, the kept records back, the refill planned)
        m->name_fault(err);
        return false;
    }
    m->hot.rec = false;
    if (m->inject) m->inject_report();
    return true;
}
void Model::answered(int64_t end) {
    if (m->hot.on && !m->hot.quiet) m->hot_settle(end < 0 ? m->o.max_ctx : end);
}
void Model::idle() {
    // (PR2) N>1: hot_rebalance/grow_set are process-wide and keyed to the bound slot's cursor; a
    // rebalance mid-conversation would move experts under other live slots. Skip it for N>1.
    if (m->n_seq_ > 1) return;
    std::string err;
    // (HY4_LEND: the refill finished and published first - its records join the maps here only, as HY4_HOT's moves -
    //  and its copiers held while HY4_HOT moves experts: never an expert in two slots, nor two uploads of a slot map
    //  at once)
    std::string lerr;
    if (!m->lend_idle(lerr)) std::fprintf(stderr, "maya-hy4: HY4_LEND: %s\n", lerr.c_str());
    if (m->hot.on && !m->hot.quiet && !m->hot_rebalance(m->hot.max_swaps, err))
        std::fprintf(stderr, "maya-hy4: HY4_HOT: %s\n", err.c_str());
    m->lend_unpause();
    // (HY4_KV_GROW: the cache's room past the conversation and kGrowRoom more positions lent to experts)
    if (m->grow_any() && !m->grow_set(m->end + Impl::kGrowRoom, err))
        std::fprintf(stderr, "maya-hy4: HY4_KV_GROW: %s\n", err.c_str());
}

int Model::vocab() const { return m->g.n_vocab; }
int Model::row_top(int r) const { return m->row_top(r); }
bool Model::has_row_top() const { return m->h_top != nullptr; }
bool Model::has_row_sample() const { return m->h_samp != nullptr; }
Model::SampleRow Model::row_sample(int r) const {
    const int did = (r >= 0 && r < W) ? m->last_samp_drafts.id[r] : -1;
    return m->row_sample(r, m->last_samp_temp, did);
}
bool Model::row_topk(int r, std::vector<std::pair<int, float>>& out) const { return m->row_topk(r, out); }
int64_t Model::max_ctx() const { return m->o.max_ctx; }
int Model::chunk() const { return m->Tc; }
bool Model::pipelines(int n) const { return m->n_seq_ > 1 || maya::ablcap::on() ? false : m->pp_would(n); }   // (PR2) HY4_PP is single-conversation
int Model::tensor_parallel() const { return std::max(1, m->tp); }
bool Model::draft(int tok, int64_t pos, int n, float floor, std::vector<int>& d, std::vector<float>& c,
                  std::string& err, int base, float sure) {
    return m->df.on ? m->dfly_draft(tok, pos, n, floor, d, c, err) : m->draft(tok, pos, n, floor, d, c, err, base, sure);
}
bool Model::has_mtp() const { return m->M.mtp; }
bool Model::has_dfly2() const { return m->df.on; }
int Model::pack_drafters() const {
    return (m->g.n_mtp > 0 ? 1 : 0) | (m->pk.num("dfly_layers") >= 1 ? 2 : 0);
}
int Model::gpu_count() const { return (int) m->G.size(); }

std::string draft_file(const Options& o) {
    if (const char* f = std::getenv("HY4_DRAFT_FILE")) return f;
    auto dir_of = [](const std::string& p) {
        const size_t sl = p.find_last_of("/\\");
        return sl == std::string::npos ? std::string(".") : p.substr(0, sl);
    };
    if (const char* q = std::getenv("HY4_Q4X_FILE"))
        if (*q) return dir_of(q) + "/hy4-drafting.txt";
    if (!o.profile.empty()) return dir_of(o.profile) + "/hy4-drafting.txt";
    return std::string();
}

int gpus_of(const Options& o) {
    if (!o.gpus.empty()) return (int) o.gpus.size();
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        (void) cudaGetLastError();
        n = 0;
    }
    return n;
}

std::string draft_key(const Options& o) {
    std::string d = "Hy4 drafting v1|";
    char buf[512];
    int drv = 0, n = 0;
    (void) cudaDriverGetVersion(&drv);
    if (cudaGetDeviceCount(&n) != cudaSuccess) n = 0;
    std::vector<int> devs = o.gpus;
    if (devs.empty())
        for (int i = 0; i < n; ++i) devs.push_back(i);
    for (int dv : devs) {
        cudaDeviceProp pr{};
        if (dv < 0 || dv >= n || cudaGetDeviceProperties(&pr, dv) != cudaSuccess) continue;
        std::snprintf(buf, sizeof buf, "%s %.0f GB %02x:%02x|", pr.name, (double) pr.totalGlobalMem / 1e9,
                      (unsigned) pr.pciBusID, (unsigned) pr.pciDeviceID);
        d += buf;
    }
    (void) cudaGetLastError();
    long long tsz = -1;   // (the pack: its folder and its tensor list's size)
    if (FILE* f = std::fopen((o.pack + "/tensors.txt").c_str(), "rb")) {
        if (std::fseek(f, 0, SEEK_END) == 0) tsz = (long long) std::ftell(f);
        std::fclose(f);
    }
    std::string split;
    for (int v : o.layer_split) split += std::to_string(v) + ",";
    const char* hot = std::getenv("HY4_HOT");
    std::string res;
    if (o.reserve_gb_each.empty()) {
        std::snprintf(buf, sizeof buf, "%.2f", o.reserve_gb);
        res = buf;
    } else {
        for (double gb : o.reserve_gb_each) {
            char one[32];
            std::snprintf(one, sizeof one, "%s%.2f", res.empty() ? "" : ",", gb);
            res += one;
        }
    }
    std::snprintf(buf, sizeof buf, "driver %d|pack %s %lld|ctx %lld chunk %d experts %.3f reserve %s tp %d main %d "
                  "kv %d streaming %d resident %lld vision %d split %s fetch %s|HY4_HOT %s", drv, o.pack.c_str(), tsz,
                  (long long) o.max_ctx, o.prefill_chunk, o.vram_experts, res.c_str(), o.tp, o.main_gpu, o.kv,
                  o.kv_streaming, (long long) o.kv_resident, o.vision ? 1 : 0, split.c_str(), o.gpu_fetch.c_str(),
                  hot ? hot : "");
    d += buf;
    return q4x_memo_key(d, o.cpu_threads);
}
int Model::late_check(bool loaded) {
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) (void) cudaGetLastError();
    for (size_t i = 0; i < m->late_devs.size() && i < m->late.gpus.size(); ++i) {
        size_t fr = 0, tot = 0;
        if (cudaSetDevice(m->late_devs[i]) != cudaSuccess || cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        m->late.check(i, fr, tot, loaded, m->late_devs[i]);
    }
    cudaSetDevice(cur);
    return loaded ? m->late.short_mib : 0;
}
int Model::draft_default() const { return m->df.on ? m->df.n_def : 3; }
int Model::draft_max() const { return W - 1; }
bool Model::pin(void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return false;
    if (cudaHostRegister(p, bytes, cudaHostRegisterPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}
void Model::unpin(void* p) {
    if (p && cudaHostUnregister(p) != cudaSuccess) (void) cudaGetLastError();
}
bool Model::save_profile(std::string& err) const {
    if (!m->hot_save(err)) return false;   // (HY4_HOT's scores, with the profile)
    const std::string& path = m->o.profile_out;
    if (path.empty()) return true;
    std::vector<uint32_t> v((size_t) m->g.n_layer * m->g.n_expert, 0);
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = (i < m->prof_in.size() ? m->prof_in[i] : 0) + (i < m->prof_cnt.size() ? m->prof_cnt[i] : 0);
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary);
        if (!f.write((const char*) v.data(), (std::streamsize) (v.size() * 4))) {
            err = tmp + ": not written";
            return false;
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        err = path + ": not replaced";
        return false;
    }
    return true;
}
int Model::eos() const { return m->g.eos; }
const VisionGeo* Model::vision() const { return m->vis ? &m->vgeo : nullptr; }
const char* Model::vision_room() const { return !m->vis ? nullptr : m->vis_lent ? "chunk" : "free"; }
size_t Model::vision_room_bytes() const { return m->vis ? (size_t) m->vis_room : 0; }
void Model::vision_reads(long long& lent, long long& own) const {
    lent = m->vis_lent_n;
    own = m->vis_own_n;
}
bool Model::encode_image(const uint8_t* rgb, int width, int height, std::vector<float>& rows, std::string& err) {
    if (!m->vis) {
        err = "no vision tower loaded (--vision on, and a pack with the mmproj file)";
        return false;
    }
    if (!m->vis_encode(rgb, width, height, rows, err)) return false;
    if (rows.size() != (size_t) m->vgeo.tokens(width, height) * (size_t) m->g.n_embd) {
        err = "vision: the tower gave " + std::to_string(rows.size()) + " values for a picture's " +
              std::to_string(m->vgeo.tokens(width, height)) + " rows";
        return false;
    }
    return true;
}
void Model::set_images(std::vector<Image> images) {
    m->mtp_settle();   // (a queued MTP pass may still read the pictures' rows)
    m->imgs = std::move(images);
}
const Stats& Model::stats() const { return m->st; }
std::vector<std::string> Model::info_lines() const { return m->info; }
std::vector<std::string> Model::vram_lines() const { return m->vram_lines(); }
std::string Model::room_report() const { return m->room_out; }

}  // namespace hy4
