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
#include "hy4_free_wait.hpp"
#include "hy4_tp_pstream.hpp"
#include "hy4_tp_hot.hpp"
#include "hy4_load_threads.hpp"

#include "hy4_kernels.cuh"
#include "hy4_lane.hpp"
#include "hy4_lane_exl3.hpp"
#include "hy4_expert.hpp"
#include "hy4_tp.hpp"
#include "hy4_tp_ffn0.hpp"
#include "hy4_eg_sets.hpp"
#include "hy4_pack.hpp"
#include "hy4_inside.hpp"
#include "hy4_plan.hpp"
#include "hy4_pstream.hpp"
#include "hy4_ring.hpp"
#include "hy4_rows.hpp"
#include "hy4_read_items.hpp"
#include "hy4_rows_attn.hpp"
#include "hy4_snap.hpp"
#include "hy4_chats.hpp"
#include "hy4_chats_probe.hpp"
#include "hy4_spill.hpp"
#include "../ds4/ds4_iq.cuh"
#include "../ds4/ds4_lt.hpp"
#include "../ds4/ds4_pcie.hpp"
#include "maya/core/on_device.hpp"
// routed experts in EXL3 form on the GPU: NVIDIA only so far (AMD, Intel: the load refuses them)
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
#define HY4_EXL3_GPU 1
#include "hy4_exl3_gpu.hpp"
#else
#define HY4_EXL3_GPU 0
#endif
#include "../core/vram_late.hpp"      // (#1026: the reserve held for the whole run)
#include "maya/platform/memory.hpp"   // (--pin-experts/--pin-engram: lock_resident, the engines' own resident lock)

#include <atomic>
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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <array>
#include <deque>
#include <random>
#include <fstream>
#include <filesystem>
#include <map>
#include <numeric>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <type_traits>

namespace hy4 {

namespace iq = maya::ds4::gguf::iq;
namespace lt = maya::ds4::lt;
namespace pcie = maya::ds4::pcie;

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
        {"F32", 0},      {"F16", 1},     {"Q8_0", 8},     {"Q2_K", 10},  {"Q3_K", 11},    {"Q4_K", 12},
        {"Q5_K", 13},    {"Q6_K", 14},   {"IQ2_XXS", 16}, {"IQ2_XS", 17}, {"IQ3_XXS", 18}, {"IQ1_S", 19},
        {"IQ4_NL", 20},  {"IQ3_S", 21},  {"IQ2_S", 22},   {"IQ4_XS", 23}, {"IQ1_M", 29},   {"BF16", 30},
        {"F8_E4M3", 43}};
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
// (HY4_ROWS_TIMES: the Rows runner's mark after the router of the layer the calling thread runs, and whether ffn recorded it -
//  hy4_rows_run.inc's timing line; null: nothing recorded)
thread_local cudaEvent_t t_rows_router = nullptr;
thread_local bool t_rows_router_hit = false;
// What each GPU's memory holds, by part - the web app's map of the GPUs (the VRAM lines, Model::vram_lines; the server's
// serve/gpu_map.py): every allocation on a thread is charged to its part now, which VPart sets for a scope - the dense
// weights (the default), the KV caches, the routed experts, the drafter (the MTP block, the drafts' head, DFly2), the
// buffers a prompt chunk and a token window work in (scratch's arena)
enum VramPart { kVWeights = 0, kVKv, kVPool, kVDrafter, kVPrompt, kVParts };
thread_local int t_vpart = kVWeights;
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
    const Exl3Layer* ex3 = nullptr;   // (its experts in EXL3 form: where they lie in the files.  Else tg / td, tr)
    int tg = 0, td = 0;
    int n_res = 0;               // (the plan) experts in VRAM; the others on the CPU lane
    std::vector<int> slot_of;    // each expert's slot (-1: the CPU lane's), and on the device
    int* slot_d = nullptr;
    CpuExperts cex;              // the CPU lane's view of the layer's experts (the file's tensors)
    CpuExl3 cx3;                 // ... of the ones in EXL3 form (ex3)
    // the GPU fetch (Impl::Fetch): its experts' blobs in pinned RAM as the layer's GPU addresses them, each VRAM slot's
    // expert, the experts' scores (and the start's slots and scores, put back after a trial)
    bool fx_on = false;
    unsigned long long* fx_hptr = nullptr;
    uint8_t* fx_mem = nullptr;   // (its RAM copy: n_expert blobs)
    const uint8_t* fx_file[3] = {nullptr, nullptr, nullptr};   // (the lane's view of the file before it read the copy)
    size_t fx_step0 = 0;
    int* fx_owner = nullptr;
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
    std::vector<int> bounced;   // (HY4_STREAM_DMA_FOLLOW: how often prompts copied each expert through the pinned bounce)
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
    float* ivg = nullptr;        // ... and each position's value | gate [ivr][2 ix_dim]
    int ivr = 0;                 // its rows (the engine's ring; a later chat's: its own, hy4_chats.hpp)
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
    int* mr_tab = nullptr;   // [max_ctx + kMaxWin][3]: the rotary positions with pictures (with a vision tower)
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
    k::HcPost late;             // (HY4_HC_FUSE: the last layer half's hc_post_norm, launched with the next hc_pre)
    bool may_wait = true;       // (false: a view dropped after a layer half - nothing may be left in its `late`)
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
    // (HY4_LAT16: a prompt chunk's latent rows in F16, made once a layer for the experts' gate / up sets: in xh16 -
    //  no GEMM runs on this GPU's stream between the layer's first set and its last -, this while the sets run, else nullptr)
    uint16_t* lat16 = nullptr;   // (its own buffer, where lat16_own)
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
    int64_t at = 0;             // (the first position of the chunk whose trunk layers it runs: lane_alone)
    int heads_one = -1;         // (a token window's head-by-head GEMVs in one launch: 1, 8 heads a launch: 0, -1 not
                                //  timed yet - mm_heads)
    int* pmap = nullptr;        // (... each expert's slot in them, -1: not this pass's)
    // (experts_streamed's two halves in flight: the second half's map, the copies' own stream, each half's copy done
    //  and sets done - made at its first use)
    int* pmap2 = nullptr;
    cudaStream_t cs = nullptr;
    cudaEvent_t ev_in[2] = {nullptr, nullptr}, ev_used[2] = {nullptr, nullptr};
    // (HY4_STREAM_OVERLAP: a pass's copies on their own stream in parts, each part's event, the slots free - made at
    //  their first use)
    static constexpr int kCuts = 8;
    cudaStream_t os = nullptr;
    cudaEvent_t os_free = nullptr, os_cut[kCuts] = {};
    static constexpr int kSwapBufs = 4;
    cudaEvent_t sw_ev[kSwapBufs] = {};   // (HY4_SWAP_PIPE: each part of the bounce read by this GPU - made at the first use)
    int os_il = -1;             // (HY4_STREAM_EARLY: the layer whose streamed sets os_free was recorded after last)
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
    // ... and its attention as GEMMs: the scores, the probabilities (F16), a ring's keys in order, the picks' mask
    float *sS = nullptr, *dmask = nullptr;
    uint16_t *sP = nullptr, *kbuf = nullptr;
    size_t sS_n = 0;   // (sS's and sP's values)
    uint16_t* kpick = nullptr;   // (KV streaming) a sub-batch's picked rows side by side [kSub][top_k + kpool]
    int* plo = nullptr;          // ... and where each token's start there [kSub]
    // (several tokens: each picked position's row once - kv_pick_union's slot [max_ctx], count, list and keys)
    int *pslot = nullptr, *pcount = nullptr, *plist = nullptr, *pkeys = nullptr;

    // what s, os and cs have queued is done - every stream that copies the experts from the host (stage_pass's callers).
    // All of them waited for, whichever fails; false: one did
    bool quiet() {
        bool ok = cudaSetDevice(dev) == cudaSuccess;
        for (cudaStream_t c : {s, os, cs})
            if (c != nullptr && cudaStreamSynchronize(c) != cudaSuccess) ok = false;
        return ok;
    }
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

// the host's copy of layer l's experts and their places in its slots (and in staging blobs)
static ExpertPieces<CpuExperts> pieces(const Layer& l) {
    return l.ex3 ? expert_pieces(l.cex, l.ex3->at, l.ex3->bytes) : expert_pieces(l.cex, l.tr);
}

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
    int hring_n = 0;             // (its rows: the bound chat's)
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
    std::vector<double> free_seen;       // ... as the driver said it (Model::free_seen)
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
        int n = 0, H = 0, mask = -1, n_def = 5, ff = 0, ldk = 0;
        std::vector<int> tgt;
        std::vector<Layer> L;
        float *enorm = nullptr, *hnorm = nullptr, *fgate = nullptr, *fin_norm = nullptr, *c_hnorm = nullptr,
              *c_enorm = nullptr;
        Mat eh_proj, c_gate, c_up, c_down;
        // the block's rows [W][E] (x), its first row's embedding (e0), a 2 E input row (in), a row (t), the normed
        // states [W][E] (h), the correction's gate | up (cg) and product (ch), the FFN's own scratch (gu, hd), top1's
        float *x = nullptr, *e0 = nullptr, *in = nullptr, *t = nullptr, *h = nullptr, *cg = nullptr, *ch = nullptr,
              *gu = nullptr, *hd = nullptr, *top = nullptr;
        float* ws = nullptr;                    // (the attention's partial sums, when the GPU's own is too small)
        float* h_emb = nullptr;                 // pinned [W][E]
        // pinned [W]: the block's positions.  Not Impl::h_pos: that is slot 0 of a pipelined read's positions (pp.pos), and
        // with a prompt read between the running answers a draft step runs between the read's two copies of it
        int* h_pos = nullptr;
        // each trunk layer's picks of its last window's rows [n][W][maxk] and their counts [n][W] (device), the
        // window's first position and rows (a prompt chunk: its last row alone); the query block's lists (device)
        int *snap = nullptr, *snap_nk = nullptr, *keys = nullptr, *nk = nullptr;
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
        unsigned* h_pub = nullptr;     // (pinned, HY4_ROUTE_PUB: the last token window's routes that have arrived)
        unsigned pub_v = 0;            // (... the last ones asked for)
        uint8_t* h_stage = nullptr;    // (pinned: a pass of streamed experts, kStage blobs)
        std::vector<char> split_cpu, split_gpu;   // (HY4_ROUTE_SPLIT: a layer's lane experts on the lane / streamed)
        int* h_pmap = nullptr;
        int* h_pmap2 = nullptr;        // (HY4_STREAM_PIPE: experts_streamed's second half's map)
        std::vector<CpuEntry> lane_entries;
        int route_side = -1;           // (a prompt chunk's layer timed for the route's rates: 0 lane, 1 stream; route_add)
        double route_amount = 0;       // (... its lane entries / its streamed MB)
        int eg_slot = 0;               // (the Engram set engram() reads: hy4_eg_sets.hpp)
        int64_t eg_want = 0;           // (HY4_EG_PIPE: the chunk number whose rows engram() waits for; 0: there already)
        WindowPicks* pend = nullptr;      // (several chats: where this stage's window keeps its picks for HY4_HOT)
        Stats st;                      // (stage 1's counts, into the engine's at the forward's end)
    } sh[2];
    StageHost& shost() { return sh[t_pp_stage]; }
    Stats& sst() { return t_pp_stage ? sh[1].st : st; }   // (HY4_PP: the counts the calling thread adds to)
    const double ev_poll_s = (double) lane_waits().ev_poll_us * 1e-6;   // (0: asleep on the event at once)
    // HY4_ROUTE_PUB, a token window's hand-offs with the CPU lane: the routes written to the host's buffers by one
    // kernel that sets a flag the host polls (else three copies and an event), the lane's sum added from the host's
    // buffer itself (else copied to the GPU first)
    const bool route_pub = nv_switch("HY4_ROUTE_PUB");
    // HY4_LANE_NO_SUM (AMD, Intel: not measured, off): a token window's layer whose experts are all in VRAM goes on without the
    // lane's sum - all zeros then.  x + 0 has x's bits but for x = -0, which the sum turned into +0: the next GEMV, of
    // quantized weights, reads its input as int8 rows (q8_kernel: a block's scale from |x|, the code round(x / scale)), where
    // both are the code 0
    const bool lane_no_sum = nv_switch("HY4_LANE_NO_SUM");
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
    // move only between requests (idle()) - and, asked for, at fixed token counts of an answer (HY4_HOT_INSIDE:
    // swap_inside) -: an answer - its prompt and its decode - runs on one placement otherwise, and the
    // lowest scored experts in VRAM then give their slots to higher scored CPU-lane ones (by more than ratio x +
    // margin picks: a copy costs more than a few lane runs; at most `max_swaps`, by default all such).  A drafted
    // token's routes count once it is kept (a token window's rows wait in `pend` until the next forward's start or
    // the answer's end - Model::answered - says which were kept), so the placement does not depend on the drafts:
    // drafting on or off, the same answers.  A start places each layer's highest scored experts in VRAM by the scores
    // of `file` (else Options::profile's most routed, else the first ones).  The file is frozen: written only by a
    // start that found none (it learns from its answers, written with the profile after each) or that is asked to
    // learn (HY4_HOT_LEARN=1; maya --speed-calibration removes it) - so every start of a PC begins as the one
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
    // HY4_STREAM_DMA (on; 0: off): a prompt's streamed experts DMA'd to the staging slots from the model file's pages
    // themselves - the CPU lane's experts' page runs registered read-only for the GPUs once the placer thread has read
    // them in - instead of copied into the pinned bounce first.  The same bytes in the same slots, the same passes: the
    // same sets and sums.  An expert whose matrices are not inside one registered run (one HY4_HOT moved to the lane
    // after) goes through the bounce, as before, or is registered between two requests (HY4_STREAM_DMA_FOLLOW).  Two RTX
    // 3090s (PCIe 4.0 x16 and x4), Hy4-flash Maya-S: the bounce
    // copies were ~3 s of an 8K prompt's ~15.5 s and the x16 card's streaming ran at ~8 GB/s against 25 GB/s from pinned
    // pages
    struct DmaRuns {
        std::vector<PageRun> r;   // (registered page runs, sorted, disjoint)
        bool covers(const void* p, size_t n) const {
            const uintptr_t a = (uintptr_t) p;
            auto it = std::upper_bound(r.begin(), r.end(), std::make_pair(a, UINTPTR_MAX));
            if (it == r.begin()) return false;
            --it;
            return a >= it->first && a + n <= it->second;
        }
    };
    bool dma_want = false;               // (the placer registers the runs after its reads: the prompt route's key)
    std::mutex dma_mu;
    std::shared_ptr<const DmaRuns> dma_runs;   // (published by the placer thread; null: none yet / off)
    std::shared_ptr<const DmaRuns> dma_get() {
        std::lock_guard<std::mutex> lk(dma_mu);
        return dma_runs;
    }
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
    // the output head over the members and the head's GPU (the plan's choice: head_tp): member j the vocabulary's rows
    // [j head_rows, (j + 1) head_rows), the head's GPU the rest (its share its memory's speed against a member's); each
    // its own hc_head / output_norm of the window's last rows, its rows' logits straight into the caller's buffer, then
    // its counter (tp_fhead, kLine words apart) - the same logits as the one GPU's (a row's sum is its own)
    bool head_tp = false;
    int head_rows = 0;
    // (with head_tp: each part of a wanted row - the members' rows, then the head GPU's - its top value and index,
    //  [part][W][2] in page-locked mapped memory that row_top writes; tops_n: the rows the last forward left there)
    float* h_top = nullptr;
    int tops_n = 0;
    // a wanted row's top token from its parts' (in the vocabulary's order: of equal values the lower index); -1: a part
    // had a NaN or nothing above -inf - the caller's own walk over the row
    int row_top(int r) const {
        if (r < 0 || r >= tops_n || h_top == nullptr) return -1;
        float best = 0.0f;
        int bi = -1;
        for (int p = 0; p <= tp; ++p) {
            const float* q = h_top + ((size_t) p * W + (size_t) r) * 2;
            int id;
            std::memcpy(&id, q, 4);
            if (id < 0) return -1;
            if (bi < 0 || q[1] > best) best = q[1], bi = id;
        }
        return bi;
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
    int blk_rows() const { return std::max(64, (Tc + kBlk - 1) / kBlk); }
    const bool blocked = std::getenv("HY4_TP_ONE_BLOCK") == nullptr;   // (HY4_TP_ONE_BLOCK: a chunk's sum in one piece)
    std::vector<unsigned*> tp_cnt;
    unsigned tp_seq = 0, tp_xseq = 0;
    bool tp_broken = false;
    std::string hot_broken;   // (why a round of swaps failed half way: every forward after it is refused)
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
    };
    std::vector<Helper> hel;
    int U = 0;
    // A layer's routed experts unsplit (tp_unsplit[layer]), expert e unit tp_own[layer n_expert + e]'s alone: where the
    // slices would leave a tenth or more of zero blocks (experts of 6 blocks over 4 units: 2 blocks a slice held for
    // 1.5 used, a third more VRAM and work; over 5 units: two thirds).  HY4_TP_EXPERTS=slices|unsplit: one way.
    std::vector<char> tp_unsplit;
    std::vector<int> tp_own;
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
    bool tp_ps_reported = false;         // (member 0 only)
    bool tp_hot_on = [] { const char* v = std::getenv("HY4_TP_HOT"); return v && std::strcmp(v, "1") == 0; }();
    int tp_own_most() const { return (g.n_expert + U - 1) / U; }   // (the experts a unit holds at most)
    bool unsplit_experts(int il) const { return (size_t) il < tp_unsplit.size() && tp_unsplit[(size_t) il] != 0; }
    // the blocks a unit's slice of layer il's experts holds, and the blocks an expert is (0: not a routed layer)
    int slice_blocks(int il, int& B) const {
        const Tensor* td = pk.get("blk." + std::to_string(il) + ".ffn_down_exps.weight");
        const int bv = td ? iq::block_values(type_id(td->type)) : 0;
        B = bv > 0 ? g.n_ff_exp / bv : 0;
        return B > 0 && U > 0 ? (U >= B ? 1 : (B + U - 1) / U) : 0;
    }
    void pick_unsplit_experts() {
        const char* e = std::getenv("HY4_TP_EXPERTS");
        tp_unsplit.assign((size_t) g.n_layer, 0);
        for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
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
    const uint8_t* eg_table = nullptr;   // (host: the Engram table's F8 rows)
    size_t eg_bytes = 0;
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
    std::vector<SnapPic> snap_pic;       // (the sequence's pictures: Model::snap_pictures)
    uint64_t snap_id(int64_t s) const { return snap_pics(snap_hash(tokens.data(), s), snap_pic, s); }
    bool snap_setup(std::string& err) {
        if (o.snap_every <= 0) return true;
        if (o.snap_every % g.ix_kpool || o.snap_every < g.n_swa || g.ix_kpool > g.n_swa) {
            err = "--snap-every " + std::to_string(o.snap_every) + ": a multiple of " + std::to_string(g.ix_kpool) +
                  ", at least " + std::to_string(g.n_swa);
            return false;
        }
        // (rows a restore point does not hold: tensor parallel's rings, the indexed layers' rows when they are streamed -
        //  a start with one of these keeps none, and says so.  The DFly2 drafter keeps nothing of its own: its layers
        //  read indexed layers' caches, a row a position, and the picks of the last window, made again by the next read)
        const char* why = tp > 1 ? "tensor parallel" : nullptr;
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
#include "hy4_snap_copy.inc"
    // point i's pinned host memory, kept once allocated (nullptr: none left - no point there, the rest as without it)
    uint8_t* snap_mem(size_t i) {
        uint8_t*& host = snap_host[i];
        if (!host && cudaHostAlloc((void**) &host, snap_bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            host = nullptr;
        }
        return host;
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
            uint8_t* host = snap_mem(i);
            if (!host) break;
            if (!snap_layers(s, host, 0, L.size(), err) || !snap_state(s, host, err)) return false;
            snaps[i] = SnapPoint{s, snap_id(s)};
        }
        CK(cudaSetDevice(dev0));
        return true;
    }
    // the latest point at or before upto whose sequence is ids' start, put back in the rings (every stream idle first)
    // and the sequence cut there: its position.  0: none, or a CUDA error (err) - the caller reads from 0, which
    // writes the rings over
    int64_t snap_restore(const int* ids, int64_t upto, const std::vector<SnapPic>& pics, std::string& err) {
        const int64_t i = snap_pick(snaps, ids, upto, end, pics);
        if (i < 0) return 0;
        const int n = g.n_swa;
        const int64_t s = snaps[(size_t) i].at;
        uint8_t* host = snap_host[(size_t) i];
        int dev0 = 0;
        CK(cudaGetDevice(&dev0));
        mtp_settle();
        ahead_drop();   // (HY4_AHEAD: a token begun at the old end)
        for (Gpu& gp : G) {
            CK(cudaSetDevice(gp.dev));
            CK(cudaStreamSynchronize(gp.s));
        }
        if (!snap_back(s, host, err)) return 0;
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
        df.snap_p0 = -1;   // (nor the drafter's picks of the old end: the read from s makes its own)
        df.snap_T = 0;
        return s;
    }
    std::unique_ptr<Vision> vis;         // the vision tower (Options::vision)
    std::unique_ptr<Vision> vis2;        // ... a second one on the layer split's other GPU (HY4_VISION_BOTH)
    size_t vis2_room = 0;                // (what that GPU's scratch lends it: up to the staging slots)
    bool vis2_wait = false;              // (HY4_VISION_BOTH=auto: not used before the warm-up has timed both towers)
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
    std::vector<PicSpan> mr_pics;        // the context's pictures (Model::set_pictures), none: running positions
    bool mr_live = false;                // ... and their table is on every GPU (mr_of)
    int vis_tok = -1, vis_tok_map = -1;  // (the image token's n-gram map entry before the tower took it)
    std::vector<Model::Image> imgs;      // the request's pictures (their positions' rows)
    // the embeddings of positions p0 .. p0 + T - 1 that are a picture's image tokens: its rows (dst [T][E])
    void image_rows(int64_t p0, int T, float* dst) const {
        const int E = g.n_embd;
        for (const Model::Image& im : imgs) {
            const int64_t n = (int64_t) (im.rows->size() / (size_t) E);
            const int64_t a = std::max(p0, im.start), b = std::min(p0 + T, im.start + n);
            if (a < b)
                std::memcpy(dst + (size_t) (a - p0) * E, im.rows->data() + (size_t) (a - im.start) * E,
                            sizeof(float) * (size_t) (b - a) * E);
        }
    }
    Stats st;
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
    float* h_egs = nullptr;              // pinned [modules][Tc][cols]
    EgSet eg_sets[kEgSets];              // (the three above are set 0: hy4_eg_sets.hpp)
    std::FILE* eg_dump = nullptr;        // (HY4_EG_DUMP=<file>, tests: every looked-up row - see engram_row)
    std::mutex eg_dump_mu;
    int* h_pos = nullptr;                // pinned [3][Tc]: pos, lo, nk

    ~Impl() {
        if (ps.on) {
            const char* v = std::getenv("HY4_PSTREAM_VERIFY");
            if (v && std::atoi(v) != 0) ps_verify();
        }
        pp_release();   // (HY4_PP: thread B stopped, its buffers back)
        chats_free();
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
        for (auto& gp : G) {
            (void) gp.quiet();
            if (gp.fxst) cudaStreamSynchronize(gp.fxst);
        }
        if (auto dr = dma_get()) {   // (HY4_STREAM_DMA's pages: once no copy reads them)
            for (const auto& [a, b] : dr->r) cudaHostUnregister((void*) a);
            (void) cudaGetLastError();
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
            if (gp.os) cudaStreamDestroy(gp.os);
            if (gp.os_free) cudaEventDestroy(gp.os_free);
            for (cudaEvent_t e : gp.sw_ev)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : gp.os_cut)
                if (e) cudaEventDestroy(e);
            for (void* p : gp.allocs) cudaFree(p);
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
        if (h_valid) cudaFreeHost(h_valid);
        if (h_egs) cudaFreeHost(h_egs);
        if (eg_dump) std::fclose(eg_dump);
        if (h_pos) cudaFreeHost(h_pos);
        if (h_emb) cudaFreeHost(h_emb);
        if (df.h_emb) cudaFreeHost(df.h_emb);
        if (df.h_pos) cudaFreeHost(df.h_pos);
        if (sh[0].h_ids) cudaFreeHost(sh[0].h_ids);
        if (h_who) cudaFreeHost(h_who);
        if (sh[0].h_w) cudaFreeHost(sh[0].h_w);
        if (sh[0].h_lat) cudaFreeHost(sh[0].h_lat);
        if (sh[0].h_cpu) cudaFreeHost(sh[0].h_cpu);
        if (sh[0].h_pub) cudaFreeHost(sh[0].h_pub);
        if (sh[0].h_stage) cudaFreeHost(sh[0].h_stage);
        if (three.map) cudaFreeHost(three.map);   // (HY4_ROUTE_THREE's)
        if (three.sum) cudaFreeHost(three.sum);
        for (cudaEvent_t e : {three.clear, three.rows, three.in})
            if (e) cudaEventDestroy(e);
        if (sh[0].h_pmap) cudaFreeHost(sh[0].h_pmap);
        if (sh[0].h_pmap2) cudaFreeHost(sh[0].h_pmap2);
        for (uint16_t* p : kv_host)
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
        for (void* p : {(void*) hs_req_tok, (void*) hs_req_p, (void*) hs_y, (void*) hs_freq, (void*) hs_fack,
                        (void*) hs_swap})
            if (p) cudaFreeHost(p);
        crew.reset();
        summer.reset();
        for (void* p : {(void*) tp_part, (void*) tp_sum, (void*) tp_xo, (void*) tp_fout, (void*) tp_fin, (void*) tp_fx,
                        (void*) tp_route, (void*) tp_froute, (void*) tp_bout, (void*) tp_bin, (void*) tp_route2,
                        (void*) tp_froute2, (void*) tp_part16, (void*) tp_sum16, (void*) tp_pscale, (void*) tp_sscale,
                        (void*) tp_ixw, (void*) tp_ixf})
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
        // a BF16 matrix (not the output head, which has its own BF16 paths): the same values as F32 in VRAM - the token
        // path's GEMV sums them in the same order, and the prompt path's GEMM takes F32 weights (BF16 it does not)
        if (m.type == kBF16 && n != "output.weight") {
            const size_t nv = (size_t) m.k * (size_t) m.n * (size_t) m.batch;
            std::vector<float> f(nv);
            bf16_to_f32((const uint16_t*) pk.data(*t), nv, f.data());
            float* d = nullptr;
            if (!gp.alloc(d, nv, err)) return false;
            CK(cudaMemcpy(d, f.data(), nv * 4, cudaMemcpyHostToDevice));
            m.w = (const uint8_t*) d;
            m.type = kF32;
            m.ld = (size_t) m.k * 4;
            return true;
        }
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
        if (type == kBF16 && n != "output.weight") {   // (as mat(): a BF16 matrix's part as F32 in VRAM; the head's own)
            const size_t nv = h.size() / 2;
            std::vector<float> f(nv);
            bf16_to_f32((const uint16_t*) h.data(), nv, f.data());
            float* d = nullptr;
            if (!gp.alloc(d, nv, err)) return false;
            CK(cudaMemcpy(d, f.data(), nv * 4, cudaMemcpyHostToDevice));
            m.w = (const uint8_t*) d;
            m.type = kF32;
            m.ld = (size_t) m.k * 4;
            return true;
        }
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
        const int bv = iq::block_values(td), nb = ff / bv;
        f0 = (int) ((int64_t) nb * m / N) * bv;
        f1 = (int) ((int64_t) nb * (m + 1) / N) * bv;
    }

    // the latent cache: 8-bit rows (Options::kv: the latent int8 in blocks of 32 with F16 scales, the rotated part F16)
    // or F16, its bytes a position
    bool kv_q8 = false;
    size_t kv_rb() const { return kv_q8 ? k::kv_q8_row_bytes(g.kv_lora, g.rope) : (size_t) g.kv_row() * 2; }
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
        return (double) nix * (double) o.max_ctx * (double) kv_rb();
    }
    // (--kv-streaming auto) whether the RAM holds `host` bytes of rows beside the system's headroom (the larger of
    // 8 GB and a tenth of the RAM; HY4_RAM_HEADROOM_GB sets it) - left: what it has for them
    static bool kv_ram_holds(double host, double& left) {
        const uint64_t avail = ram_available(), ram = ram_total();
        const double head = ram_headroom((double) ram, std::getenv("HY4_RAM_HEADROOM_GB"));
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
    // (the indexer's pooled keys and its value | gate ring: F16 with 8-bit rows - the reference's own cache type -,
    //  else F32)
    size_t pool_b() const { return kv_q8 ? 2 : 4; }
    // (the 8-bit rows' kernels take a latent of 512 + 64 values)
    bool kv_q8_rows() const { return g.kv_lora == 512 && g.rope == 64; }
    // every layer's caches at this context, in GB, in 8-bit rows or F16 (the plan's INFO line)
    double cache_gb(bool q8) const {
        const double rb = q8 ? (double) k::kv_q8_row_bytes(g.kv_lora, g.rope) : (double) g.kv_row() * 2, pb = q8 ? 2 : 4;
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
            if (n.compare(0, pre.size(), pre) == 0 && n.find("_exps.") == std::string::npos)
                b += t.bytes + 256 + (il < g.n_layer && t.type == "BF16" ? t.bytes : 0);   // (BF16: F32 in VRAM, mat())
        if (g.swa[(size_t) il]) b += (size_t) ring * kv_rb();
        else
            b += ix_rows_bytes() + (size_t) (o.max_ctx / g.ix_kpool + 1) * g.ix_dim * pool_b() +
                 (size_t) ring * 2 * g.ix_dim * pool_b();
        return b + chat_layer_bytes(il);   // (several chats: the later ones' caches of this layer)
    }
    size_t expert_bytes(int il) const {
        if (const Exl3Layer* x = pk.exl3.get(il)) return x->slot();   // (one copy from the slot's start, no padding inside)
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
            if (n.compare(0, pre.size(), pre) == 0) {
                b += t.bytes + 256;
                // (a trunk layer's BF16 matrices sit in VRAM as F32 - mat(); the MTP block's are rounded to Q8_0)
                if (il < g.n_layer && t.type == "BF16" && n.find("_exps.") == std::string::npos) b += t.bytes;
            }
        // caches
        if (g.swa[(size_t) il]) b += (size_t) ring * kv_rb();
        else
            b += ix_rows_bytes() + (size_t) (o.max_ctx / g.ix_kpool + 1) * g.ix_dim * pool_b() +
                 (size_t) ring * 2 * g.ix_dim * pool_b();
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
    int stage_slots() const { return hy4::tp_stage_slots_for_group(G.size(), tp_stage_cap(), kStage, ps_want ? kPs : 0); }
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
    // HY4_LAT16: a prompt chunk's latent rows rounded to F16 once a layer for the routed experts' gate / up sets
    // (their tensor-core tiles then load 8 values at once instead of rounding the F32 rows themselves - the same
    // bits).  Not with tensor parallel.  On but with Intel (not measured, off).  NVIDIA: in the GEMMs' F16 rows (xh16: no
    // buffer of its own), not with the helper split.  AMD, and NVIDIA with HY4_LAT16=1 where a helper split may be taken: a
    // Tc x n_lat F16 buffer more a GPU (lat16), through which the helper split's rows reach the peer in F16 too
    const bool lat16_on = [] {
#if defined(MAYA_USE_HIP)
        const char* e = std::getenv("HY4_LAT16");
        return e == nullptr || std::atoi(e) != 0;   // AMD: enables native RDNA3 WMMA expert prefill & FP16 helper wire
#else
        return nv_switch("HY4_LAT16");
#endif
    }();
    bool lat16_own() const {
        if (!kNvBuild) return lat16_on;
        static const bool asked = [] {
            const char* e = std::getenv("HY4_LAT16");
            const char* h = std::getenv("HY4_SPLIT_HELPER");
            return e && std::atoi(e) != 0 && !(h && *h && std::atoi(h) == 0);
        }();
        return asked && G.size() >= 2;
    }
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
    static constexpr size_t kWCache = 80u << 20;   // (values)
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
        if (wc_used + need > kWCache) return nullptr;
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
        f16 = std::max(A * qk, T * std::max({E, lat, ffe})) + kBand + 16 * T * ffe + (lat16_own() ? T * lat : 0) +
              (A < T ? kWCache : 0);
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
    double dfly_plan_bytes() const {
        if (!df_room || pk.num("dfly_layers") < 1) return 0;
        double file = 0;
        const std::string pre = "model.dfly_layers.";
        for (const auto& [n, t] : pk.t)
            if (n.compare(0, pre.size(), pre) == 0) file += (double) t.bytes + 256;
        const Tensor* ot = pk.get("output.weight");
        const double head = ot && ot->type == "BF16" ? (double) g.n_vocab * (double) iq::row_bytes(iq::kQ4_K, g.n_embd) : 0;
        return dfly_bytes(file, head, (long long) pk.num("dfly_layers"), W, g.ix_top_k + g.ix_kpool, g.n_embd,
                          (long long) pk.num("dfly_ff"));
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
    double draft_plan_bytes() const { return std::max(mtp_plan_bytes(), dfly_plan_bytes()); }
    // HY4_DFLY_SPLIT's layout asked for by this start (df_last: kept, load's choice by dfly_split_holds)
    bool df_last = true;
    bool dfly_rule(int n_gpus) const {
        return o.dfly2 && o.main_gpu < 0 && o.layer_split.empty() && dfly_split(n_gpus) && pk.num("dfly_layers") >= 1;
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
            free_seen.clear();
            double wait_left = kFreeWaitS;   // (a trial's VRAM on its way back: over all GPUs)
            for (size_t i = 0; i < devs.size(); ++i) {
                G[i].dev = devs[i];
                CK(cudaSetDevice(devs[i]));
                CK(cudaStreamCreateWithFlags(&G[i].s, cudaStreamNonBlocking));
                CK(cudaEventCreateWithFlags(&G[i].ev, cudaEventDisableTiming | cudaEventBlockingSync));
                size_t fr = 0, tot = 0;
                const double want = i < o.free_want.size() ? o.free_want[i] : 0.0, left0 = wait_left;
                double seen = 0.0, seen0 = -1.0;
                if (!wait_free(want, wait_left, seen,
                               [&](double& b) {
                                   const bool ok = cudaMemGetInfo(&fr, &tot) == cudaSuccess;
                                   b = (double) fr;
                                   if (seen0 < 0.0) seen0 = b;
                                   return ok;
                               },
                               [](double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); })) {
                    err = "the free VRAM of GPU " + std::to_string(devs[i]) + " could not be read";
                    return false;
                }
                free_seen.push_back(seen);
                if (wait_left < left0) {
                    char wb[256];
                    std::snprintf(wb, sizeof wb, "maya-hy4: GPU %d: %.1f s waited for the drafting trial's VRAM (%.2f GB "
                                  "free, then %.2f, the trial had %.2f)\n", devs[i], left0 - wait_left, seen0 / 1e9,
                                  seen / 1e9, want / 1e9);
                    std::fputs(wb, stderr);
                }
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
                    const double head = ram_headroom((double) ram, std::getenv("HY4_RAM_HEADROOM_GB"));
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
                        const double head = ram_headroom(ram, std::getenv("HY4_RAM_HEADROOM_GB"));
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
                    (void) late.read(i, key + "|gpu " + std::to_string(i), (size_t) std::max(0.0, o.reserve_gb * 1e9),
                                     maya::vramlate::asked(o.reserve_given, (size_t) std::max(0.0, o.reserve_gb * 1e9)),
                                     devs[i]);
            }
        }
        for (size_t i = 0; i < devs.size(); ++i) free_b[i] = free0[i] - o.reserve_gb * 1e9 - (double) scratch_bytes() -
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
        if (o.tp < 0 && devs.size() > 1 && pk.exl3.any()) {   // (load_exl3 refuses them, so auto must not choose it; --tp N: its error)
            o.tp = 0;
            info.push_back("INFO tensor parallel and the helper split not taken: EXL3 experts run on whole layers only, the "
                           "layers split over the GPUs");
        }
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
                    if (o.kv < 0 && !kv_q8 && kv_q8_rows()) {
                        kv_q8 = true;
                        std::string t8;
                        if (split(t8)) {
                            info.push_back("INFO the latent cache in 8-bit rows (--kv auto): with F16 rows tensor parallel "
                                           "does not hold this context (" + tn + ")");
                            if (!terr.empty())
                                info.push_back("INFO tensor parallel over " + std::to_string(n) + " GPUs (--tp auto): " + terr);
                            return true;
                        }
                        kv_q8 = false;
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
                            const bool was8 = kv_q8;
                            std::string ts;
                            bool ok_s = false;
                            for (int q = 0; q < 2 && !ok_s; ++q) {
                                if (q == 1) {
                                    if (was8 || o.kv >= 0 || !kv_q8_rows()) break;
                                    kv_q8 = true;
                                }
                                ok_s = kv_ram_holds(kv_host_bytes(), left) && split(ts);
                            }
                            if (ok_s) {
                                kv_auto_set = true;
                                char sb[360];
                                std::snprintf(sb, sizeof sb, "INFO KV streaming (auto): tensor parallel over %d GPUs holds "
                                              "this context with the indexed layers' rows beyond the newest %d positions "
                                              "in RAM (%.2f GB, one copy for the members)%s", n, kv_res(),
                                              kv_host_bytes() / 1e9, kv_q8 && !was8 ? ", in 8-bit rows (--kv auto)" : "");
                                info.push_back(sb);
                                if (!terr.empty())
                                    info.push_back("INFO tensor parallel over " + std::to_string(n) + " GPUs (--tp auto): " + terr);
                                return true;
                            }
                            kv_q8 = was8;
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
                    const bool was = kv_q8;
                    if (o.kv < 0 && kv_q8_rows()) kv_q8 = true;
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
                        if (kv_q8 && !was) info.push_back("INFO the latent cache in 8-bit rows (--kv auto)");
                        return true;
                    }
                    kv_q8 = was;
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
        // (EXL3 experts: whole layers only, not by itself; asked for, load_exl3 says why not)
        if (hs_env != 0 && (hs_env > 0 || !pk.exl3.any()) && devs.size() >= 2 && o.layer_split.empty() && o.tp <= 0 &&
            helper_split(devs, free_b, err, hs_env > 0)) {
            head_gpu = hs_lead;
            return true;
        }
        // the DFly2 drafter on the layer split (CUDA): it runs on the head's GPU beside the trunk layers whose caches it
        // reads - the head on the last GPU the layers fill, and that GPU's layers from the drafter's first one on (an
        // earlier boundary where the GPUs before it fill sooner); --main-gpu or --layer-split by hand: as given.
        // HY4_DFLY_SPLIT=0: the head's GPU and the layers as without the drafter (it then decodes without drafts) - the
        // default on three GPUs or more and with AMD or Intel, not measured there (=1: on)
        int df_from = -1;
        {
            if (df_last && dfly_rule((int) devs.size())) {
                const std::vector<int> tg = pk.ints("dfly_targets");
                if (!tg.empty()) df_from = *std::min_element(tg.begin(), tg.end());
                const int last = (int) devs.size() - 1;
                if (df_from > 0 && main_gi != last) {   // (a picture's room kept on the head's GPU moves with it)
                    free_b[(size_t) main_gi] += vis_keep;
                    free_b[(size_t) last] -= vis_keep;
                    main_gi = last;
                }
            }
        }
        const Tensor* ot = pk.get("output.weight");
        double head_b = (ot ? (double) ot->bytes : 0) + (double) g.n_vocab * W * 4 + (64u << 20) +
                        (double) ring * g.n_embd * 4;   // (the states' ring)
        head_b += draft_plan_bytes();
        head_b += (double) chat_head_bytes();   // (several chats: the later ones' states and picks)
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
                    if (il == df_from && gi < main_gi) {   // (the drafter's layers on the head's GPU)
                        gi = main_gi;
                        left = free_b[(size_t) gi];
                    }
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
        auto do_pick = [&]() { return kv_pick([&](bool q8, double room) {
            const bool was = kv_q8;
            kv_q8 = q8;
            free_b[(size_t) main_gi] += vk - room;
            const bool fit = place(rho, false) || place(0.0, false);
            free_b[(size_t) main_gi] -= vk - room;
            kv_q8 = was;
            return fit;
        }, kv_q8, o.kv < 0 && kv_q8_rows(), vr > 0, o.vision_auto, vis_n,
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
                    const bool was = kv_q8;
                    kv_q8 = sp.q8;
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
                    kv_q8 = was;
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
        if (pick.q8 && !kv_q8) {
            char qb[360];
            std::snprintf(qb, sizeof qb, "INFO the latent cache in 8-bit rows (--kv auto): with F16 rows a context of %lld "
                          "tokens does not fit in the VRAM beside the model's dense parts%s (the cache: %.2f GB in 8-bit "
                          "rows, %.2f GB in F16)", (long long) o.max_ctx,
                          pick.vision && keep_bytes(pick.patches) > 0 ? " and a picture's room" : "",
                          cache_gb(true), cache_gb(false));
            info.push_back(qb);
            kv_q8 = true;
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
                                  "expert on the CPU") + (o.kv < 0 && kv_q8_rows() ? " and the latent cache in 8-bit rows" : "") +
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
    bool helper_split(const std::vector<int>& devs, std::vector<double>& free_b, std::string& err, bool forced) {
        (void) err;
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
        auto eval_lead = [&](bool q8_try, int64_t kv_res_try) -> double {
            const bool was_q8 = kv_q8;
            const int64_t was_res = o.kv_resident;
            kv_q8 = q8_try;
            o.kv_resident = kv_res_try;
            double head_b = (ot ? (double) ot->bytes : 0.0) + (double) g.n_vocab * W * 4 + (64u << 20) +
                            (double) ring * g.n_embd * 4 + draft_plan_bytes();
            double dsum = 0;
            for (int il = 0; il < g.n_layer; ++il) dsum += (double) dense_bytes(il);
            const double pb = kv_res() > 0 ? (double) pick_bytes() : 0.0;
            const double avail = free_b[(size_t) lead] - head_b - dsum - pb;
            kv_q8 = was_q8;
            o.kv_resident = was_res;
            return avail;
        };
        const double hs_keep = 512e6;
        const double min_hot = std::min(2.0e9, sum_eb * 16.0);
        const bool can_stream = o.kv_streaming < 0 && !kv_auto_set && o.kv_resident == 0 && kv_auto_n > 0 &&
                                dfly_plan_bytes() <= 0;
        bool pick_q8 = kv_q8;
        int64_t pick_res = o.kv_resident;
        double lead_avail = eval_lead(pick_q8, pick_res);
        bool picked_stream = false;
        // Prefer F16 KV streaming over falling back to Q8 KV or leaving lead with almost no hot experts.
        if ((lead_avail < hs_keep + (can_stream ? min_hot : 0.0)) && can_stream) {
            for (const int64_t n : {kv_auto_n, (int64_t) 16384, (int64_t) 1}) {
                const bool was_q8 = kv_q8;
                const int64_t was_res = o.kv_resident;
                kv_q8 = pick_q8;
                o.kv_resident = n;
                double left = 0;
                const bool ok_r = kv_res() > 0 && kv_ram_holds(kv_host_bytes(), left);
                kv_q8 = was_q8;
                o.kv_resident = was_res;
                if (!ok_r) continue;
                const double av = eval_lead(pick_q8, n);
                if (av >= hs_keep) {
                    pick_res = n;
                    lead_avail = av;
                    picked_stream = true;
                    break;
                }
            }
        }
        if (lead_avail < hs_keep && o.kv < 0 && !pick_q8 && kv_q8_rows()) {
            const double av = eval_lead(true, pick_res);
            if (av >= hs_keep) {
                pick_q8 = true;
                lead_avail = av;
            } else if (can_stream) {
                for (const int64_t n : {kv_auto_n, (int64_t) 1}) {
                    const bool was_q8 = kv_q8;
                    const int64_t was_res = o.kv_resident;
                    kv_q8 = true;
                    o.kv_resident = n;
                    double left = 0;
                    const bool ok_r = kv_res() > 0 && kv_ram_holds(kv_host_bytes(), left);
                    kv_q8 = was_q8;
                    o.kv_resident = was_res;
                    if (!ok_r) continue;
                    const double avs = eval_lead(true, n);
                    if (avs >= hs_keep) {
                        pick_q8 = true;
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
        const bool peer_all = free_b[(size_t) peer] >= all_exp_b + hs_keep;
        if (!peer_all && free_b[(size_t) peer] < cold_exp_b + hs_keep) { undo_sub(); return false; }
        if (auto_sub && vis_lend_on) vis_lend = (double) arena_bytes();
        if (pick_q8 && !kv_q8) {
            kv_q8 = true;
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
                HSL[(size_t) il].n_res = peer_all ? g.n_expert : (g.n_expert - n_lead);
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
        for (int il = 0; il < g.n_layer; ++il) sH = std::max(sH, (g.heads[(size_t) il] + N - 1) / N);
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
                         (double) ring * g.n_embd * 4;
        head_b0 += draft_plan_bytes();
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
        pick_unsplit_experts();
        // a member's bytes of layer il: its share of the split matrices and of the experts, the rest whole
        auto member_bytes = [&](int il, bool experts) {
            static const char* split[] = {"attn_q_b.weight", "attn_k_b.weight", "attn_v_b.weight",
                                          "attn_output.weight", "attn_gate.weight", "attn_sinks.weight",
                                          "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                                          "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
            const std::string pre = "blk." + std::to_string(il) + ".";
            double b = 0;
            for (const auto& [n, t] : pk.t) {
                if (n.compare(0, pre.size(), pre) != 0) continue;
                const std::string rest = n.substr(pre.size());
                const bool ex = rest.find("_exps.") != std::string::npos;
                bool sp = false;
                for (const char* x : split) sp |= rest == x;
                const bool half = rest == "ffn_gate_inp.weight" && narrowable(n);   // (kept as BF16: mat_narrow)
                b += ex ? (experts ? (double) t.bytes * expert_share(il, 1) * 1.02 + 4096 : 0.0)
                        : sp ? (double) t.bytes / N * 1.02 + 4096 : (double) t.bytes * (half ? 0.5 : 1.0) + 256;
            }
            if (g.swa[(size_t) il]) b += (double) ring * kv_rb();
            else
                b += (double) ix_rows_bytes() + (double) (o.max_ctx / g.ix_kpool + 1) * g.ix_dim * pool_b() +
                     (double) ring * 2 * g.ix_dim * pool_b();
            return b;
        };
        double need = 0;
        for (int il = 0; il < g.n_layer; ++il) need += member_bytes(il, true);
        const Tensor* ot = pk.get("output.weight");
        double head_b = (ot ? (double) ot->bytes : 0) + (double) g.n_vocab * W * 4 + (64u << 20) +
                        (double) ring * g.n_embd * 4;
        head_b += draft_plan_bytes();
        if (own) head_b += (double) scratch_bytes();
        head_tp = false;
        {   // (the head's rows over the members too, where their VRAM holds a share: HY4_TP_HEAD=0: the head's GPU alone)
            const char* e = std::getenv("HY4_TP_HEAD");
            double have = 1e30;
            for (int i : mem) have = std::min(have, free_b[(size_t) i] - (i == head_gpu ? head_b : 0.0));
            if (ot && ot->type == "BF16" && head_gpu != mem[0] && !(e && std::atoi(e) == 0) &&
                !std::getenv("HY4_DUMP") && !std::getenv("HY4_INJECT")) {
                // (the head's GPU: a member's share of the rows - its memory may be faster, but the final state reaches it
                //  two copies after the members have theirs, and the window ends when the last part is in.
                //  HY4_TP_HEAD_UNITS: its share in members' shares)
                const char* hu = std::getenv("HY4_TP_HEAD_UNITS");
                const int hw = hu ? std::max(1, std::atoi(hu)) : 1;
                const int ru = g.n_vocab / (N + hw) / 8 * 8;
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
        CK(cudaHostAlloc(&tp_route, sizeof(float) * T * (size_t) (g.n_lat + 32), fl));
        CK(cudaHostAlloc(&tp_froute, sizeof(unsigned) * kLine, fl));
        std::memset(tp_froute, 0, sizeof(unsigned) * kLine);
        CK(cudaHostAlloc(&tp_route2, sizeof(float) * T * (size_t) (g.n_lat + 32), fl));
        CK(cudaHostAlloc(&tp_froute2, sizeof(unsigned) * kLine, fl));
        std::memset(tp_froute2, 0, sizeof(unsigned) * kLine);
        CK(cudaHostAlloc(&tp_sum, sizeof(float) * tp_stride(), fl));
        if (f16_sums) {
            CK(cudaHostAlloc(&tp_part16, sizeof(uint16_t) * (size_t) (tp + H) * T * E, fl));
            CK(cudaHostAlloc(&tp_sum16, sizeof(uint16_t) * T * E, fl));
            CK(cudaHostAlloc(&tp_pscale, sizeof(float) * (size_t) (tp + H) * T, fl));
            CK(cudaHostAlloc(&tp_sscale, sizeof(float) * T, fl));
        }
        if (bound) unbind_memory();
        CK(cudaHostAlloc(&tp_xo, sizeof(float) * T * (size_t) g.hc * E, fl));
        CK(cudaHostAlloc(&tp_fout, sizeof(unsigned) * (size_t) (tp + H) * kLine, fl));
        CK(cudaHostAlloc(&tp_fin, sizeof(unsigned) * kLine, fl));
        CK(cudaHostAlloc(&tp_bout, sizeof(unsigned) * (size_t) (tp + H) * kBlk * kLine, fl));
        CK(cudaHostAlloc(&tp_bin, sizeof(unsigned) * kBlk * kLine, fl));
        std::memset(tp_bout, 0, sizeof(unsigned) * (size_t) (tp + H) * kBlk * kLine);
        std::memset(tp_bin, 0, sizeof(unsigned) * kBlk * kLine);
        CK(cudaHostAlloc(&tp_fx, sizeof(unsigned) * kLine, fl));
        CK(cudaHostAlloc(&tp_fhead, sizeof(unsigned) * kLine * (size_t) tp, fl));
        if (head_tp && !std::getenv("HY4_ROW_TOP_HOST")) {   // (HY4_ROW_TOP_HOST: every row's top found by the caller)
            CK(cudaHostAlloc(&h_top, sizeof(float) * 2 * W * (size_t) (tp + 1), fl));
            std::memset(h_top, 0, sizeof(float) * 2 * W * (size_t) (tp + 1));
        }
        std::memset(tp_fhead, 0, sizeof(unsigned) * kLine * (size_t) tp);
        std::memset(tp_fout, 0, sizeof(unsigned) * (size_t) (tp + H) * kLine);
        std::memset(tp_fin, 0, sizeof(unsigned) * kLine);
        std::memset(tp_fx, 0, sizeof(unsigned) * kLine);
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
            if (!gp.alloc(tp_cnt[(size_t) j], 16, err)) return false;
            CK(cudaMemset(tp_cnt[(size_t) j], 0, 64));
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
        for (const Helper& h : hel) {
            std::snprintf(buf, sizeof buf, "INFO tensor parallel: GPU %d computes %d of every %d slices of the routed "
                          "experts (its memory %.0f GB/s, a member's %.0f)", G[(size_t) h.gi].dev, h.w, U,
                          G[(size_t) h.gi].bw, G[(size_t) mem[0]].bw);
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
                  std::initializer_list<PfSmall> first = {}) {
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
        if (js.n > 0) k::prefetch(js, gp.pf_sink, gp.s5, gp.pf_blocks, 1);
        if (j.n > 0) k::prefetch(j, gp.pf_sink, gp.s5, gp.pf_blocks);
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
        pf_queue(gp, {a ? &n.q_a : nullptr, a ? &n.kv_a : nullptr, a ? &n.gate : nullptr, a && n.ix ? &n.ix_k : nullptr,
                      b ? &n.q_b : nullptr, b && n.ix ? &n.ix_q_b : nullptr, b ? &n.k_b : nullptr, b ? &n.v_b : nullptr,
                      b ? &n.wo : nullptr}, after, first);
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

    // the layer's experts that go into VRAM (res, a slot each), its slot table and the memory of the slots (l.blob, l.n_res)
    bool expert_slots(Layer& l, Gpu& gp, int N, std::vector<int>& res, std::string& err) {
        const int il = l.il;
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
        res.assign(order.begin(), order.begin() + l.n_res);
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
        return true;
    }
    // The layer's experts in EXL3 form (hy4_exl3_pack.hpp): an expert is one run of bytes in the file and lies in its slot
    // as it does there.  HY4_EXL3_CHECK=1: every slot read back and compared, 2: with one byte made wrong on the way (it has
    // to be found)
    std::atomic<long long> x3_checked{0};   // (two GPUs load at once)
    static int exl3_gemm() {   // (HY4_EXL3_GEMM: CpuExl3::gemm)
        static const int mode = [] {
            const char* v = std::getenv("HY4_EXL3_GEMM");
            int m = 0;
            if (!lane_exl3_gemm(v, m))
                std::fprintf(stderr, "maya-hy4: HY4_EXL3_GEMM=%s is not 0, 1 or 2: taken as %d, the default here\n", v, m);
            return m;
        }();
        return mode;
    }
    bool load_exl3(Layer& l, Gpu& gp, const Exl3Layer& x, std::string& err) {
        l.ex3 = &x;
        l.ffe = g.n_ff_exp;
        l.blob = x.slot();
        l.n_res = std::max(0, std::min(l.n_res, g.n_expert));
        std::vector<int> res;
        if (!expert_slots(l, gp, 1, res, err)) return false;
        if (l.partial()) {   // (the CPU lane reads the others where they lie)
            l.cx3.at = x.at.data();
            for (int r = 0; r < 3; ++r) l.cx3.suh[r] = x.suh[r], l.cx3.svh[r] = x.svh[r], l.cx3.trellis[r] = x.trellis[r];
            l.cx3.n_embd = x.n_in, l.cx3.n_ff = x.n_out, l.cx3.k2 = x.k2;
            l.cx3.limit = g.limit[(size_t) l.il];
            l.cx3.bytes = x.bytes;
            l.cx3.gemm = exl3_gemm();
            l.cx3.window = W;
            std::string why;
            if (!l.cx3.ok(why)) {
                err = "blk." + std::to_string(l.il) + ": the CPU lane does not take these experts: " + why;
                return false;
            }
        }
        static const int check = std::getenv("HY4_EXL3_CHECK") ? std::atoi(std::getenv("HY4_EXL3_CHECK")) : 0;
        constexpr int kAtOnce = 64;
        std::vector<uint8_t> host(l.blob * kAtOnce), back(check ? host.size() : 0);
        for (int s0 = 0; s0 < l.n_res; s0 += kAtOnce) {
            const int ne = std::min(kAtOnce, l.n_res - s0);
            const size_t n = l.blob * (size_t) ne;
            for (int i = 0; i < ne; ++i)
                std::memcpy(host.data() + (size_t) i * l.blob, x.at[(size_t) res[(size_t) (s0 + i)]], x.bytes);
            if (check == 2) host[n / 2] ^= 1;
            CK(cudaMemcpy(l.experts + (size_t) s0 * l.blob, host.data(), n, cudaMemcpyHostToDevice));
            if (!check) continue;
            CK(cudaMemcpy(back.data(), l.experts + (size_t) s0 * l.blob, n, cudaMemcpyDeviceToHost));
            for (int i = 0; i < ne; ++i) {   // (against the file, not against the buffer that was sent)
                const int e = res[(size_t) (s0 + i)];
                if (l.slot_of[(size_t) e] != s0 + i || std::memcmp(back.data() + (size_t) i * l.blob, x.at[(size_t) e], x.bytes) != 0) {
                    err = "HY4_EXL3_CHECK: layer " + std::to_string(l.il) + ", slot " + std::to_string(s0 + i) +
                          " does not hold expert " + std::to_string(e);
                    return false;
                }
                ++x3_checked;
            }
        }
        return true;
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
        const int Hall = g.heads[(size_t) il], h0 = (int) ((int64_t) Hall * m / N), h1 = (int) ((int64_t) Hall * (m + 1) / N);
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
            if (m->type == kF32 || m->type == kBF16 || m->type == kF16 || m->type == kF8) {
                err = p + ": an attention matrix in F32 / BF16 / F16 (maya-hy4 runs ggml's block types there)";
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
            if (const Exl3Layer* x = l.mtp ? nullptr : pk.exl3.get(il)) {
                if (N > 1 || l.hs_peer) {
                    err = p + ": EXL3 experts run on whole layers only: start without --tp (or with --tp 0) and without the helper split";
                    return false;
                }
                int major = 0, minor = 0;   // (0: not an NVIDIA GPU)
#if HY4_EXL3_GPU
                CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, gp.dev));
                CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, gp.dev));
#endif
                const std::string card = exl3_card_why_not(major, minor, std::getenv(("MAYA_GLM_EXL3_DECODE" + std::to_string(gp.dev)).c_str()),
                                                           std::getenv("MAYA_GLM_EXL3_DECODE"));
                if (!card.empty()) {
                    err = p + ": GPU " + std::to_string(gp.dev) + ": " + card;
                    return false;
                }
#if HY4_EXL3_GPU
                // (the kernels' scratch on this stream, about 10 MB: here, not in the first answer)
                if (!maya::kernels::exl3::prepare(gp.s)) {
                    err = p + ": no memory for the EXL3 kernels' scratch";
                    return false;
                }
#endif
                return load_exl3(l, gp, *x, err) && caches(l, gp, err);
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
            std::vector<int> res;
            if (!expert_slots(l, gp, N, res, err)) return false;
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
                          "%lld tokens (a smaller context, or 8-bit rows: --kv q8)", b / 1e9, l.il, (long long) o.max_ctx);
            err = eb;
            return false;
        }
        l.hrows = h;
        return true;
    }
    bool caches(Layer& l, Gpu& gp, std::string& err) {
        VPart vpart(l.mtp ? kVDrafter : kVKv);
        l.ivr = ring;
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
        if (pk.exl3.any()) {
            err = p + ": EXL3 experts do not run with the helper split";
            return false;
        }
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
        if (hs_peer_all) {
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
        const int lat = g.n_lat, ff = g.n_ff_exp, bv = iq::block_values(l.td), B = ff / bv;
        const size_t rg = iq::row_bytes(l.tg, lat), gb = rg * (size_t) ff;      // (a gate / up row, an expert's)
        const size_t bd = iq::row_bytes(l.td, bv), rd = iq::row_bytes(l.td, ff), db = rd * (size_t) lat;
        auto al = [](size_t b) { return (b + 255) / 256 * 256; };
        std::vector<std::vector<int>> mine((size_t) g.n_expert);
        const int* own = unsplit_experts(l.il) ? tp_own.data() + (size_t) l.il * g.n_expert : nullptr;
        int cmax = 0;
        for (int e = 0; e < g.n_expert; ++e) {
            for (int j = 0; j < B; ++j) {
                const int u = own ? own[e] : (int) (((int64_t) e * B + j) % N);
                if (u >= m && u < m + w) mine[(size_t) e].push_back(j);
            }
            cmax = std::max(cmax, (int) mine[(size_t) e].size());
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

    // (only_bytes: nothing allocated - what the buffers come to for this GPU's sH / sFF.  stage_b: the GPU's staging
    //  slots for a prompt's streamed experts, at the allocation's end - a pass's copy, idle between prompts as the rest)
    bool scratch(Gpu& gp, std::string& err, size_t* only_bytes = nullptr, size_t stage_b = 0) {
        VPart vpart(kVPrompt);
        if (!only_bytes) CK(cudaSetDevice(gp.dev));
        const size_t E = (size_t) g.n_embd, hc = (size_t) g.hc, H = (size_t) gp.sH, maxk = (size_t) g.ix_top_k + g.ix_kpool;
        const size_t lat = (size_t) g.n_lat, ff = (size_t) (gp.sFF ? gp.sFF : g.n_ff), ffe = (size_t) g.n_ff_exp,
                     T = (size_t) Tc;
        const size_t egc = (size_t) std::max(1, pk.eg.cols()) * std::max(1, pk.eg.head_dim);
        const size_t qk = std::max({H * (size_t) g.v_mla, ff, H * (size_t) g.kv_lora, (size_t) g.q_lora, egc, E});
        const size_t npool = (size_t) (o.max_ctx / g.ix_kpool + 1);
        const size_t att = dense_att_values(kSub, H, (size_t) g.n_swa, (size_t) dense_max);
        const size_t A = (size_t) ta();   // (the attention's, the Engram's and the lead layer's dense FFN's rows)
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
        // every buffer a whole number of 256 bytes, as cudaMalloc gave them one by one: pass 0 sums them, pass 1 carves
        // the one allocation in the same order
        size_t at = 0;
        bool carve = false;
        auto take = [&](auto*& p, size_t n) {
            const size_t b = (std::max<size_t>(n * sizeof(*p), 256) + 255) & ~(size_t) 255;
            if (carve) p = (std::remove_reference_t<decltype(p)>) (void*) (gp.arena + at);
            at += b;
            return true;
        };
        auto all = [&]() {
            return take(gp.x, T * hc * E) && take(gp.cur, T * E) && take(gp.post, T * hc) &&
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
               take(gp.pos, 3 * T) && take(gp.keys, A * maxk) && take(gp.knk, A) &&
               take(gp.iq, A * g.ix_heads * g.ix_dim) && take(gp.ik, A * g.ix_dim) &&
               take(gp.ivt, A * 2 * g.ix_dim) && take(gp.wt, A * g.ix_heads) &&
               take(gp.score, (size_t) kSub * npool) && take(gp.eg_rows, A * egc) &&
               take(gp.eg_valid, A) && take(gp.eg_r, A * egc) &&
               (eg_scale == nullptr || take(gp.eg_sc, A * (size_t) std::max(1, pk.eg.cols()))) &&
               take(gp.eg_kvo, A * (hc + 1) * E) && take(gp.hcur, T * E) &&
               take(gp.xh16, std::max(A * qk, T * std::max({E, lat, ffe}))) && take(gp.wband, kBand) &&
               take(gp.sh16, 16 * T * ffe) && (A >= T || take(gp.wcache, kWCache)) &&
               take(gp.sy, 16 * T * lat) && take(gp.cpo, T * lat) && take(gp.bounds, 1025) &&
               take(gp.pf_tiles, 16 * T / 32 + 1024) && take(gp.stok, 16 * T) &&
               take(gp.srow, 16 * T) && take(gp.sS, att) && take(gp.sP, att) &&
               take(gp.dmask, (size_t) kSub * dense_max) &&
               take(gp.kbuf, deq_rows() * g.kv_row()) &&
               (!lat16_own() || take(gp.lat16, T * lat)) &&
               (stage_b == 0 || take(gp.stage, stage_b));
        };
        // (the head GPU's: what its buffers lack of the largest picture's room - the plan's vis_keep - at their end)
        const size_t pad_b = !only_bytes && vis_lend_on && !G.empty() && &gp == &G[(size_t) head_gpu] ? (size_t) vis_keep : 0;
        all();
        if (only_bytes) {
            *only_bytes = at;
            return true;
        }
        if (!gp.alloc(gp.arena, at + pad_b, err)) return false;
        gp.arena_b = at + pad_b;
        k::hc_reserve(Tc);   // (the hyper-connections' buffers for a chunk's rows: never grown inside a forward)
        at = 0;
        carve = true;
        all();
        gp.sS_n = att;
        gp.lo = gp.pos + T;
        gp.nk = gp.pos + 2 * T;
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
        mtp_settle();
        Gpu& hg = G[(size_t) head_gpu];
        return vis_encode_on(*vis, hg, hg.arena_b, rgb, width, height, rows, vis_lent_n, vis_own_n, err);
    }
    // ... by the tower `v` in the first `most` bytes of the scratch of its GPU `gp` (`lent` / `own`: its counts)
    bool vis_encode_on(Vision& v, Gpu& gp, size_t most, const uint8_t* rgb, int width, int height, std::vector<float>& rows,
                       long long& lent, long long& own, std::string& err) {
        uint8_t* room = nullptr;
        size_t cap = 0;
        if (vis_lend_on && gp.arena && v.device() == gp.dev && v.room_of(width, height) <= most) {
            CK(cudaSetDevice(gp.dev));
            CK(cudaStreamSynchronize(gp.s));
            room = gp.arena;
            cap = most;
        }
        bool ok = false;
        try {
            ok = v.encode(rgb, width, height, rows, err, room, cap);
        } catch (const std::exception& e) {   // (no host memory for the rows, say: the tower's kernels may still run)
            err = std::string("vision: ") + e.what();
            cudaSetDevice(gp.dev);
            cudaDeviceSynchronize();   // (ended before the scratch is a forward's again)
            if (room) {
                cudaMemsetAsync(room, 0, cap, gp.s);
                cudaStreamSynchronize(gp.s);
            }
            return false;
        }
        if (v.last_lent()) {
            ++lent;
            CK(cudaSetDevice(gp.dev));
            CK(cudaMemsetAsync(gp.arena, 0, std::min(v.last_bytes(), gp.arena_b), gp.s));
            CK(cudaStreamSynchronize(gp.s));
        } else if (ok) {
            ++own;
        }
        return ok;
    }

    // HY4_VISION_BOTH: a second tower on the layer split's other GPU, for a request with several pictures to read (1: on;
    // unset or auto: NVIDIA, where the warm-up's timing says it pays, so not with HY4_NO_WARMUP; 0: none).  It
    // works in that GPU's scratch, idle then as the head's is, so it costs no VRAM.  Two GPUs of one model only: another
    // model's sums may differ in the last bits, and which pictures are read again depends on the kept ones.
    void vis_both_setup() {
        const char* set = std::getenv("HY4_VISION_BOTH");
        const VisionBoth want = vision_both(set);
        if (want == VisionBoth::off || !vis) return;
        auto off = [&](const std::string& why, bool say = false) {   // (unset: nothing said where it cannot run)
            if (say || (set && *set)) info.push_back("NOTE HY4_VISION_BOTH: off (" + why + ") - the pictures one after the other");
        };
        if (want == VisionBoth::timed && !kNvBuild) return off("auto is for NVIDIA GPUs");
        if (want == VisionBoth::timed && std::getenv("HY4_NO_WARMUP")) return off("auto is timed in the warm-up, HY4_NO_WARMUP");
        if (G.size() != 2 || tp > 1) return off("it takes a layer split over two GPUs");
        if (!vis_lent) return off("a picture's room is not lent by the prompt buffers");
        const Gpu& og = G[(size_t) (1 - head_gpu)];
        cudaDeviceProp a{}, b{};
        if (cudaGetDeviceProperties(&a, G[(size_t) head_gpu].dev) != cudaSuccess ||
            cudaGetDeviceProperties(&b, og.dev) != cudaSuccess || std::strcmp(a.name, b.name) != 0)
            return off("two different GPUs");
        // (the room ends before the staging slots at the scratch's end: the experts' background copies may use those)
        size_t room = og.arena_b;
        if (og.stage && og.arena && (uint8_t*) og.stage >= og.arena && (uint8_t*) og.stage < og.arena + og.arena_b)
            room = (size_t) ((uint8_t*) og.stage - og.arena);
        if (!og.arena || (double) room < vis_room) return off("the first GPU's prompt buffers are smaller than a picture's room");
        vis2_room = room;
        std::string e;
        vis2 = std::make_unique<Vision>();
        const bool ok = vis2->load(pk, og.dev, e);
        cudaSetDevice(G[(size_t) head_gpu].dev);
        if (!ok) {
            vis2.reset();
            cudaGetLastError();
            return off(e, true);
        }
        vis2_wait = want == VisionBoth::timed;
        if (!vis2_wait)
            info.push_back("INFO vision tower: about half of a request's pictures on CUDA" + std::to_string(og.dev) +
                           ", in its prompt buffers (HY4_VISION_BOTH)");
    }
    // Before the other GPU's scratch is lent: HY4_AHEAD's start of the next token works there - dropped, and its kernels
    // ended (set_pictures does it only after the pictures were read)
    bool vis_both_idle(Gpu& og, std::string& err) {
        mtp_settle();
        ahead_drop();
        if (!ahead_settle(err)) return false;
        CK(cudaSetDevice(og.dev));
        CK(cudaDeviceSynchronize());
        return true;
    }
    // The warm-up's part for the second tower: its kernels' start and, with HY4_VISION_BOTH=auto, one fixed picture of
    // 1024 x 768 on each GPU, two times in turns, the shorter time counts (the lane's experts may still be read into the
    // RAM: that slows both).  The timing picks the speed only: a picture's rows are the same on either GPU.
    void vis_both_warm() {
        if (!vis2) return;
        Gpu &hg = G[(size_t) head_gpu], &og = G[(size_t) (1 - head_gpu)];
        std::string why;
        std::vector<float> rows;
        long long a = 0, b = 0;   // (not among the pictures read)
        auto one = [&](int k, const std::vector<uint8_t>& px, int w, int h) {
            return k ? vis_encode_on(*vis2, og, vis2_room, px.data(), w, h, rows, a, b, why)
                     : vis_encode_on(*vis, hg, hg.arena_b, px.data(), w, h, rows, a, b, why);
        };
        const int f = vgeo.factor() * 2, w = 1024, h = 768;
        bool ok = vis_both_idle(og, why) && one(1, std::vector<uint8_t>((size_t) f * f * 3, 128), f, f), pays = true;
        double ms[2] = {1e9, 1e9};
        if (ok && vis2_wait) {
            if (vgeo.tokens(w, h) == 0) {
                why = "pictures of 1024 x 768 are over this start's limit";
                ok = false;
            }
            std::vector<uint8_t> px((size_t) w * h * 3);
            for (size_t i = 0; i < px.size(); ++i) px[i] = (uint8_t) (i * 37 + i / 3072 * 11);
            for (int i = 0; ok && i < 4; ++i) {
                const double t = now_s();
                ok = one(i & 1, px, w, h);
                ms[i & 1] = std::min(ms[i & 1], 1e3 * (now_s() - t));
            }
            pays = ok && vision_both_pays(ms[0], ms[1]);
        }
        if (ok && vis2_wait) {
            char buf[240];
            std::snprintf(buf, sizeof buf, "INFO vision tower: a picture of 1024 x 768 takes %.0f ms on CUDA%d, %.0f ms on CUDA%d: %s",
                          ms[0], hg.dev, ms[1], og.dev, pays ? "a request's pictures on both (HY4_VISION_BOTH=0: on the first only)"
                                                             : "a request's pictures on the first only (HY4_VISION_BOTH=1: on both)");
            info.push_back(buf);
        } else if (!ok) {
            info.push_back("NOTE HY4_VISION_BOTH: off (" + why + ") - the pictures one after the other");
        }
        vis2_wait = false;
        if (!ok || !pays) {
            vis2.reset();
            cudaGetLastError();
        }
        cudaSetDevice(hg.dev);
    }

    // Several pictures' rows.  With the second tower the split is fixed by the pictures' sizes and order, the same for the
    // same list: the largest first (equal ones in their order), each to the GPU with less work so far (its patches
    // squared, the attention's part) - so equal ones go in turns -, never by which GPU is free first.  An error on one
    // GPU ends both after the picture each one is at: the head's is the request's, after the second one's the head's GPU
    // reads the pictures left, in this request and the later ones.
    // (quit: looked at before each picture, the ones not begun then stay without rows)
    bool vis_encode_all(const std::vector<Model::Pixels>& px, std::vector<std::vector<float>>& rows, std::string& err,
                        const std::atomic<bool>* quit) {
        rows.assign(px.size(), {});
        auto left = [&] { return quit != nullptr && quit->load(); };
        if (!vis2 || vis2_wait || px.size() < 2) {
            for (size_t i = 0; i < px.size() && !left(); ++i)
                if (!vis_encode(px[i].rgb, px[i].width, px[i].height, rows[i], err)) return false;
            return true;
        }
        Gpu& og = G[(size_t) (1 - head_gpu)];
        if (!vis_both_idle(og, err)) return false;
        std::atomic<bool> stop{false};
        struct Side {
            size_t bad = SIZE_MAX;   // (the picture that failed)
            std::string err;
            long long lent = 0, own = 0;
        } sd[2];
        std::vector<char> side(px.size(), 0);
        {
            auto size = [&](size_t i) { return (double) px[i].width * px[i].height; };
            std::vector<size_t> by(px.size());
            for (size_t i = 0; i < by.size(); ++i) by[i] = i;
            std::stable_sort(by.begin(), by.end(), [&](size_t a, size_t b) { return size(a) > size(b); });
            double work[2] = {0, 0};
            for (size_t i : by) {
                side[i] = work[1] < work[0];
                work[(size_t) side[i]] += size(i) * size(i);
            }
        }
        auto run = [&](int k) {
            Vision& v = k ? *vis2 : *vis;
            Gpu& gp = k ? og : G[(size_t) head_gpu];
            for (size_t i = 0; i < px.size() && !stop.load() && !left(); ++i) {
                if (side[i] != k) continue;
                if (!vis_encode_on(v, gp, k ? vis2_room : gp.arena_b, px[i].rgb, px[i].width, px[i].height, rows[i], sd[k].lent,
                                   sd[k].own, sd[k].err)) {
                    sd[k].bad = i;
                    stop.store(true);
                    return;
                }
            }
        };
        {
            std::thread other;
            bool two = true;
            try {
                other = std::thread([&] {
                    unpin_this_thread();   // (this thread may be pinned - the lane's caller -, and a new one inherits that core)
                    run(1);
                });
            } catch (const std::exception&) {
                two = false;   // (no thread to be had: one GPU's pictures, then the other's)
            }
            run(0);
            if (two) other.join();
            else run(1);
        }
        for (const Side& s : sd) vis_lent_n += s.lent, vis_own_n += s.own;
        CK(cudaSetDevice(G[(size_t) head_gpu].dev));
        if (sd[0].bad != SIZE_MAX) {
            err = sd[0].err;
            return false;
        }
        if (sd[1].bad == SIZE_MAX) return true;
        // (the second tower failed: one GPU from here on, and the pictures without rows there - the same rows)
        std::fprintf(stderr, "maya-hy4: HY4_VISION_BOTH: off from here on (%s) - the pictures one after the other\n",
                     sd[1].err.c_str());
        vis2.reset();
        cudaGetLastError();
        CK(cudaSetDevice(G[(size_t) head_gpu].dev));
        rows[sd[1].bad].clear();
        for (size_t i = 0; i < px.size() && !left(); ++i)
            if (rows[i].empty() && !vis_encode(px[i].rgb, px[i].width, px[i].height, rows[i], err)) return false;
        return true;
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
        if (o.trial) {   // (a drafting trial's load: nothing written)
            o.room_report = false;
            o.profile_out.clear();
        }
        if (o.mtp && o.dfly2) {
            err = "--mtp and --dfly2: one drafter at a time (the MTP block, or the DFly2 drafter)";
            return false;
        }
        if (err = chats_refused(o.chats); !err.empty()) return false;
        if (!pk.load(o.pack, err)) return false;
        if (pk.exl3_unchecked)
            info.push_back("WARNING - this pack does not know its model files' sizes and times (no sources.json): if one was "
                           "exchanged since, the answers are wrong.  tools/hy4/pack_exl3.py makes a pack that does");
        {   // (AMD: the prompt GEMMs' measured kernels - the pack's lt-picks.txt, or HY4_LT_STORE's file; empty: none kept)
            const char* ls = std::getenv("HY4_LT_STORE");
            lt::set_store(ls != nullptr ? ls : (o.pack + "/lt-picks.txt").c_str(), "HY4_LT_STORE");
        }
        g = pk.g;
        if (o.max_ctx <= 0 || o.max_ctx > g.context) o.max_ctx = g.context;
        o.max_ctx = (o.max_ctx + g.ix_kpool - 1) / g.ix_kpool * g.ix_kpool;
        o.chats = std::max(1, o.chats);   // (a later chat's context: never above the first one's, the scratch is that one's)
        if (o.chat_ctx <= 0 || o.chat_ctx > o.max_ctx) o.chat_ctx = o.max_ctx;
        o.chat_ctx = std::min(o.max_ctx, (o.chat_ctx + g.ix_kpool - 1) / g.ix_kpool * g.ix_kpool);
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
        kv_q8 = o.kv == 1;
        if (kv_q8 && (g.kv_lora % 32 || g.kv_lora != 512 || g.rope != 64)) {
            err = "--kv q8: a latent row of " + std::to_string(g.kv_lora) + " + " + std::to_string(g.rope) +
                  " values (the 8-bit rows take 512 + 64)";
            return false;
        }
        // the vision tower's geometry (its room is planned on the main GPU; it loads after the model)
        if (o.vision && Vision::in_pack(pk)) {
            std::string verr;
            if (Vision::geometry(pk, vgeo, verr)) {
                vis_room = (double) Vision::room_for(vgeo);
                // an image token's position has no n-gram (Engram's reference masks it): its id maps to none, its own
                // entry is kept for the tokens behind the picture (eg_past)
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
                kv_q8 = o.kv == 1;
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
                t.q8 = kv_q8;
                t.vision = o.vision;
                t.pixels = o.vision ? vgeo.max_pixels : 0;
                // (as pp's own gates see a tower at the load: the head on the second stage's GPU, a picture's room lent)
                t.piped = o.vision && pp_vision() > 1 && tp <= 1 && vis_lend > 0 && !L.empty() && L.front().gpu != head_gpu &&
                          L.back().gpu == head_gpu;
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
                                : chunk_pick([&](int ch) { return plan_at(ch, kDenseBase); }, kChunks, kChunkBase,
                                             [&](const ChunkTry& ref) {
                                                 return chunk_keep(std::getenv("HY4_CHUNK_KEEP_EXPERTS"), G.size(), ref);
                                             });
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
                // (not the MTP pass's own scratch under tensor parallel: a part of the block's room, it moves no
                //  part of the trunk; not the auto chunk nor the dense span: the ones beside the drafter's room - the
                //  span is said, span_free below)
                bool same(const Sum& b) const {
                    return ok == b.ok && tp == b.tp && q8 == b.q8 &&
                           vision == b.vision && head == b.head && pixels == b.pixels && kvres == b.kvres;
                }
            };
            auto sum = [&](bool ok) {   // (the span as far as the context reaches: beyond it no prompt reads)
                return Sum{ok, hs_on ? -2 : tp, c, (int) std::min<int64_t>(dense_max, (int64_t) o.max_ctx), kv_q8,
                           o.vision, head_tp, mtp_own, o.vision ? (long long) vgeo.max_pixels : 0,
                           (long long) o.kv_resident};
            };
            auto why_not = [](const Sum& s1, const Sum& s0) -> std::string {
                return !s1.ok ? "the start does not fit beside it"
                       : s1.q8 != s0.q8 ? "beside it the latent cache would be in 8-bit rows (F16 without it)"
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
            // the start's choice.  HY4_DFLY_SPLIT: the last GPU gets the head and the drafter's layers whatever its size -
            // where it is too small for them (a 24 GB card first, an 8 GB one last), the layers as without the drafter.  A
            // plan with half of all the routed experts is kept without a look at the other
            std::string e1, df_why, mtp_why, last_line;
            auto held = [&] {
                long long n = 0;
                for (const Layer& l : L) n += l.n_res;
                return n;
            };
            auto start_choice = [&] {
                df_last = true;
                last_line.clear();
                bool ok = decide(e1, df_why, mtp_why);
                const long long n_all = (long long) g.n_expert * (g.n_layer - g.n_dense_lead), n_last = held();
                if (dfly_rule(n_gpu) && tp <= 1 && !hs_on && !dfly_split_holds(ok, n_last, true, n_all)) {
                    const bool fits = ok;
                    df_last = false;
                    ok = decide(e1, df_why, mtp_why);
                    df_last = dfly_split_holds(fits, n_last, ok, held());
                    if (df_last) ok = decide(e1, df_why, mtp_why);
                    else
                        last_line = "INFO the DFly2 drafter's layout (the head and the layers from its first one on on the last "
                                    "GPU) not taken: " + (fits ? "it holds " + std::to_string(n_last) + " routed experts in VRAM, " +
                                    std::to_string(held()) + " without it" : std::string("that GPU is too small for it")) +
                                    " - the larger GPU last in --gpus may hold it";
                }
                return ok;
            };
            bool ok1 = false;
            if (o.chats <= 1) ok1 = start_choice();
            // (several chats: as many of those asked for as the VRAM holds, on the layout they run on, with everything else
            //  this start chooses as for one chat - the cache's rows, the drafter, the span, KV streaming: a request alone
            //  is answered as without --parallel.  The plan last asked for is the start's)
            else {
                const int asked = o.chats;
                o.chats = 1;
                ok1 = start_choice();
                const Sum one = sum(ok1);
                const bool df1 = df_room;
                // (HY4_KV_GROW: no matter of how many, so said as it is where fewer would fit too)
                const std::string one_no = ok1 ? chats_plan_why_not(ok1) : std::string(), grows = grow_wanted() ? one_no : std::string();
                const ChatsFit fit = !ok1 ? ChatsFit() : !grows.empty() ? ChatsFit{1, grows} : chats_fit(asked, [&](int n) {
                    o.chats = n;
                    ok1 = start_choice();
                    const Sum s = sum(ok1);
                    const bool span = s.span == one.span;   // (Sum::same leaves it out, for a drafter's room alone)
                    const bool same = s.same(one) && span && df_room == df1;
                    const std::string no = chats_plan_why_not(ok1);
                    if (same) return ChatsPlan{no.empty(), no != one_no, no};   // (the reason of one chat's own plan: fewer change nothing)
                    std::string but = !s.same(one) ? why_not(s, one) : !span ? "long prompts would be read on a shorter dense span"
                                                                             : "the drafter would not fit";
                    if (but.rfind("beside it ", 0) == 0) but = but.substr(10);   // (why_not's words are for a drafter's room)
                    return ChatsPlan{false, true, !ok1 ? no : "with the caches of " + std::to_string(n) + " conversations " + but};
                });
                if (fit.n == 1 && o.chats != 1) {
                    o.chats = 1;
                    ok1 = start_choice();
                }
                if (fit.n == 1) chats_off = fit.why;   // (chats_why_not: said before READY)
                chats_note = chats_fit_note(asked, fit);
            }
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
                    bool operator==(const Pick& b) const {
                        return ok == b.ok && q8 == b.q8 && vision == b.vision && head == b.head && own == b.own &&
                               df == b.df && mt == b.mt && tp == b.tp && pixels == b.pixels && kvres == b.kvres;
                    }
                    // (what the setup claims of a start: that it fits, the cache's rows, the drafters, the pictures, KV
                    //  streaming - not the GPUs' layout, which its sums do not count)
                    bool claims(const Pick& b) const {
                        return ok == b.ok && q8 == b.q8 && vision == b.vision && df == b.df && mt == b.mt &&
                               pixels == b.pixels && kvres == b.kvres;
                    }
                };
                auto pick = [&]() {
                    std::string e, w, wm;
                    const bool ok = decide(e, w, wm);
                    return Pick{ok, kv_q8, o.vision, head_tp, mtp_own, df_room, mtp_counted(), hs_on ? -2 : tp,
                                o.vision ? (long long) vgeo.max_pixels : 0, (long long) o.kv_resident};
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
                    room_out = std::string("room_rows=") + (ref.q8 ? "q8" : "f16") + " room_drafter=" + (ref.df ? "1" : "0") +
                               " room_mtp=" + (ref.mt ? "1" : "0") + " room_streamed=" + (streamed ? "1" : "0") + " room_gpus=" + gpus +
                               (free0.size() > 1 ? tb : "");
                    room_line = "INFO VRAM room (--room-report): " + say + " - this start's choices hold with that much "
                                "less free (" + room_out + ")";
                }
            }
            if (o.room_report) ok1 = decide(e1, df_why, mtp_why);   // (its tries undone)
            if (!room_line.empty()) info.push_back(room_line);
            if (!last_line.empty()) info.push_back(last_line);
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
            if (tt->type != "F8_E4M3" || tt->n(0) != pk.eg.head_dim || tt->n(1) < pk.eg.rows) {
                err = "per_layer_token_embd: " + tt->type + " (F8_E4M3 rows of the Engram head dim expected)";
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
                const std::string sp = !sp0.empty() && sp0[0] == '/' ? sp0 : pk.model_dir + "/" + sp0;
                size_t sz = 0;
                eg_scale = mm3::os::map_file(sp, sz);
                if (eg_scale == nullptr || sz < (size_t) tt->n(1) * 2) {
                    err = sp + ": not the Engram table's row scales (BF16, one a row)";
                    return false;
                }
                CK(cudaMallocHost(&h_egs, sizeof(float) * (size_t) pk.eg.modules * Tc * pk.eg.cols()));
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
            if (o.pin_experts && pk.exl3.any()) {
                err = "--pin-experts / HY4_PIN_EXPERTS does not run with EXL3 experts";
                return false;
            }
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
                char buf[240];
                std::snprintf(buf, sizeof buf, "INFO Engram: %d layers, %s; norm eps %.9g; row scales %s",
                              pk.eg.modules,
                              eg_populate ? "the table's pages mapped in the background (HY4_EG_POPULATE)"
                                          : "the table read from the disk a row at a time",
                              (double) eg_eps, eg_scale ? "on" : "none");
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
            for (size_t gi = 0; gi < G.size(); ++gi) {
                bool used = (int) gi == head_gpu || (hs_on && (int) gi == hs_peer), part = false;
                for (auto& l : L) {
                    used |= l.gpu == (int) gi;
                    part |= l.gpu == (int) gi && l.partial();
                }
                if (used && !scratch(G[gi], err, nullptr, part ? blob * stage_slots() : 0)) return false;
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
        hring_n = ring;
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
        if (!chats_alloc(err)) return false;
        if (g.n_mtp == 0 && !o.dfly2)   // (a set without the MTP block - the public release's layout: every token by the model itself)
            info.push_back(std::string("INFO no MTP draft block in this model's files: decoding without drafts") +
                           (o.mtp ? " (--mtp has nothing to load)" : ""));
        if (out.type != kBF16 && out.type != kF32 && !iq::mv_supported(out.type)) {
            err = "output.weight: a type maya-hy4 does not read";
            return false;
        }
        // host staging
        CK(cudaMallocHost(&h_x, sizeof(float) * Tc * g.hc * g.n_embd));
        CK(cudaMallocHost(&h_eg, (size_t) std::max(1, pk.eg.modules) * Tc * std::max(1, pk.eg.cols()) *
                                     std::max(1, pk.eg.head_dim)));
        CK(cudaMallocHost(&h_valid, sizeof(float) * Tc));
        eg_sets[0] = EgSet{h_eg, h_valid, h_egs, Tc};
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
        if (x3_checked > 0)
            info.push_back("INFO HY4_EXL3_CHECK: " + std::to_string(x3_checked.load()) + " slots read back, 0 wrong, of " +
                           std::to_string(n_res) + " experts in VRAM");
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
            CK(cudaMallocHost(&sh[0].h_ids, sizeof(int) * Tc * 16));
            CK(cudaMallocHost(&sh[0].h_w, sizeof(float) * Tc * 16));
            CK(cudaMallocHost(&sh[0].h_lat, sizeof(float) * Tc * g.n_lat));
            CK(cudaMallocHost(&sh[0].h_cpu, sizeof(float) * Tc * g.n_lat));
            if (route_pub) {
                CK(cudaMallocHost(&sh[0].h_pub, 64));
                *sh[0].h_pub = 0;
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
                          "threads from the model's file%s%s", n_res, n_all, 100.0 * n_res / std::max(1, n_all),
                          lane->threads() + 1, lane->nodes() > 1 ? " (their pages spread over the NUMA nodes in the "
                                                                   "background)" : "",
                          lane->slots() > 1 ? " (a decode: each core its own rows of an expert)" : "");
            info.push_back(buf);
            // (the file: frozen - read, kept as it is - or learned by this start, written after each answer)
            const std::string kept = hot.learn ? "; learned by this start, kept in " + hot.file + " for the next ones"
                                     : hot.loaded ? std::string("; its file kept as it is (HY4_HOT_LEARN=1 "
                                                                "learns it again)")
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
            if (lane->nodes() > 1 && !pk.exl3.any()) {   // (EXL3 experts: every node's threads read every expert)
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
                // nor the disk after a cold start.  On by default on Linux (HY4_LANE_WARM=0: not): two RTX 3090s,
                // Hy4-flash Maya-S, 24% of the experts on the lane - without it a decode's lane experts came from the
                // disk (25-36K page faults that read it in 768 tokens), a one-expert lane call 164-197 us against
                // 98-103 us, 42-45 tok/s against 49.  Asked for elsewhere (HY4_LANE_WARM=1): the thread takes a
                // minute or two a 40 GB of experts on Windows and slows a decode beside it a little meanwhile
                if (!dma_limit_read(err)) return false;
                uint64_t lane_bytes = 0;
                for (const Layer& l : lane_layers())
                    if (l.partial())
                        lane_bytes += (uint64_t) l.n_lane() * pieces(l).sum();
                const char* we = std::getenv("HY4_LANE_WARM");
                const uint64_t avail = ram_available();
                if (pk.exl3.any() && !ram_holds_lane((double) avail, (double) lane_bytes)) {
                    char w[400];
                    std::snprintf(w, sizeof w, "WARNING - the RAM is short for this model: %.1f GB of its experts do not fit in VRAM "
                                  "and are read from RAM, %.1f GB are free, %.1f GB are needed with some room.  It runs, but reads "
                                  "from the drive while it answers, which is much slower.  A smaller K needs less",
                                  (double) lane_bytes / 1e9, (double) avail / 1e9, (1.1 * (double) lane_bytes + 2e9) / 1e9);
                    info.push_back(w);
                }
#if defined(__linux__)
                const bool warm = we == nullptr || std::atoi(we) != 0;
#else
                const bool warm = we != nullptr && std::atoi(we) != 0;
#endif
                if (warm && avail > 0 && (double) avail > 1.1 * (double) lane_bytes + 2e9) {
                    info.push_back("INFO CPU lane: its experts are read into memory in the background");
                    dma_want = nv_switch("HY4_STREAM_DMA") && tp <= 1 && dma_mb != 0;
                    if (dma_want && pk.exl3.any() && dma_mb < 0) {   // (K 3: 24 GB outside VRAM, so never without a limit)
                        dma_mb = dma_auto_mb((double) ram_total());
                        dma_want = dma_mb > 0;
                        info.push_back("INFO CPU lane: at most " + std::to_string(dma_mb) + " MB of its EXL3 experts' pages are locked in "
                                       "RAM for the GPUs' copies, 30% of the RAM (HY4_STREAM_DMA_MB=N: at most N MB, 0: none)");
                    }
                    const uint64_t dma_bytes = dma_mb < 0 ? lane_bytes : std::min(lane_bytes, dma_max());
                    // (looked at here for the prompt route's key, and again when the pages are registered)
                    const DmaRoom room = dma_room_now((double) avail, (double) dma_bytes);
                    if (dma_want && room != DmaRoom::fits) {
                        dma_want = false;
                        info.push_back(dma_no_room(room, (double) dma_bytes, (double) avail));
                    }
                    LaneLists some;   // (HY4_STREAM_DMA_MB: chosen here, the scores change once answers run)
                    if (dma_want && dma_mb > 0) some = dma_pick(on_cpu, nullptr);
                    placing.store(true);
                    placer = std::thread([this, on_cpu = std::move(on_cpu), some = std::move(some)] {
#if defined(__linux__)
                        (void) nice(10);
#endif
                        for (const auto& [l, cpu] : on_cpu) {
                            if (l->ex3) warm_experts(l->cx3, cpu, placer_stop);
                            else warm_experts(l->cex, cpu, placer_stop);
                        }
                        if (dma_want && !placer_stop.load()) dma_register(dma_mb > 0 ? some : on_cpu);
                        placing.store(false);
                    });
                }
            }
        }
        // the GPU fetch (its copies in RAM first: the 4-bit copies take what RAM is left), then the 4-bit copies -
        // not where every expert runs on the GPU - and the prompt route; neither before auto has measured
        // (Model::load starts them then)
        //  (a drafting trial: the lane as a start finds it before its copies are made - neither, and no files)
        if (lane && !o.trial && !fetch_setup(err)) return false;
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
                if (mrope_on())   // (set_pictures' table, 12 bytes a position)
                    for (auto& gp : G)
                        if (cudaSetDevice(gp.dev) != cudaSuccess || !gp.alloc(gp.mr_tab, (size_t) mr_rows() * 3, err)) return false;
                hm.mr_tab = G[(size_t) head_gpu].mr_tab;   // (the MTP pass's own scratch is on the head's GPU: that one's table)
                vis_both_setup();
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
        two_layer_ = find_two_layer();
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
        if (lp.tok_calls > 0) {
            std::fprintf(stderr, "PROF lane one-token calls %lld, entries %lld: grouping %.3f s, gate/up %.3f s, down %.3f s, "
                         "sums %.3f s\n", lp.tok_calls, lp.tok_entries, lp.tok_prep_s, lp.tok_gate_up_s, lp.tok_down_s,
                         lp.tok_sum_s);
            for (int b = 1; b <= 8; ++b)
                if (lp.tok_by_n[b] > 0)
                    std::fprintf(stderr, "PROF lane one-token calls of %d%s experts: %lld, %.1f us a call\n", b,
                                 b == 8 ? "+" : "", lp.tok_by_n[b], 1e6 * lp.tok_s_by_n[b] / (double) lp.tok_by_n[b]);
        }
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
        if (M.type == kBF16 && M.f32_src) {   // (an F32 tensor kept as BF16: its F32 values back, the same SGEMM)
            const size_t nv = (size_t) M.k * (size_t) M.n;
            if (nv * 4 > gp.wband_n * sizeof(uint16_t)) return false;
            k::bf16_to_f32((const uint16_t*) M.w, (float*) gp.wband, nv, gp.s);
            if (!gp.blas)
                return k::rdna_gemm_f32_tn((const float*) gp.wband, M.k, M.n, M.k, x, (int) ldx, T, y, (int) ldy,
                                           alpha, beta, gp.s);
            return cublasSgemm(gp.blas, CUBLAS_OP_T, CUBLAS_OP_N, M.n, T, M.k, &alpha, (const float*) gp.wband, M.k, x,
                               (int) ldx, &beta, y, (int) ldy) == CUBLAS_STATUS_SUCCESS;
        }
        if (M.type == kBF16 || M.type == kF16 || !iq::mv_supported(M.type)) return false;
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
            return e ? (std::atoi(e) != 0 ? 1 : 0) : -1;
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
    // (attn_flash on the prompt path, asked before a layer's picks are queued for it: HY4_ATTN_FLASH, the GPU, the shapes.
    //  Not in a layer whose cache can be streamed (res): once its ring wrapped only the other way can read it, and a
    //  prompt must not get other bits after a long conversation than before.  Tensor parallel: only where asked, not
    //  measured there)
    bool flash_on(const Layer& l) const { return l.res == 0 && k::attn_flash_on(l.H, g.kv_lora, g.rope, tp <= 1); }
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
        const uint16_t* K = l.kv + (size_t) (l.ring > 0 ? k0 % l.ring : k0) * KR;
        // (KV streaming, once the layer's ring has wrapped: the span's rows from the ring or the host, in order, each
        //  once a layer's call - as the 8-bit rows are dequantized)
        const bool st = l.wrapped();
        if (kv_q8 || st) {
            if (dq.base < 0 || k0 < dq.base || k1 - dq.base > (int64_t) deq_rows()) dq.base = dq.hi = k0;
            if (k1 > dq.hi) {
                if (st) spill_need(l, gp, nullptr, 0, nullptr, 0, nullptr, 1, 0, (int) dq.hi, (int) (k1 - dq.hi));
                if (kv_q8)
                    k::kv_deq(l.kv, st ? l.res : l.ring, KL, g.rope, (int) dq.hi, (int) (k1 - dq.hi),
                              gp.kbuf + (size_t) (dq.hi - dq.base) * KR, gp.s, nullptr, 1, 0,
                              st ? l.hs() : k::KvHost{});
                else
                    k::kv_gather(l.kv, l.res, KR, (int) dq.hi, (int) (k1 - dq.hi),
                                 gp.kbuf + (size_t) (dq.hi - dq.base) * KR, gp.s, nullptr, 1, 0, l.hs());
                dq.hi = k1;
            }
            K = gp.kbuf + (size_t) (k0 - dq.base) * KR;
        } else if (l.ring > 0 && k0 % l.ring + nkr > l.ring) {   // (the window wraps round the ring: its rows in order)
            k::kv_gather(l.kv, l.ring, KR, (int) k0, nkr, gp.kbuf, gp.s);
            K = gp.kbuf;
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
        if (kv_q8) k::kv_deq(l.kv, l.res, KL, g.rope, 0, rows, gp.kbuf, gp.s, list, KP, (int) k1, l.hs());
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

    // HY4_HC_FUSE: a trunk layer half's end (hc_post_norm) left to the next half's hc_pre, which launches both as one - where
    // that half is certain to be the next work on the streams: the same GPU, no Engram layer between
    bool post_waits(const Gpu& gp, int T, int tpm) const {
        return !hs_on && gp.may_wait && T <= W && tpm < 0 && !dump && !inject && !prof && k::hc_fuses(T, g.hc, g.n_embd, hc_el()) && gp.x != nullptr;
    }
    bool ffn_next(const Layer& l) const {   // (the layer after l: its attention half directly after l's FFN half)
        const Layer* n = &l + 1;
        return &l >= L.data() && n < L.data() + L.size() && n->gpu == l.gpu && n->eg < 0;
    }
    // A trunk layer's attention half: the hyper-connections' pre-mix, the norm, attn_core, the post-mix
    // (tensor parallel: member tpm's partial output summed over the members - sync v - before the post-mix)
    bool attention(Layer& l, Gpu& gp, int T, int64_t p0, std::string& err, int tpm = -1, unsigned v = 0) {
        const int E = g.n_embd;
        cudaStream_t s = gp.s;
        if (inject) k::set_mix_out(gp.rl);
        // (xa's int8 rows from the mix's own launch: the stream's GEMVs', and the side stream's where the layer forks)
        const bool f8 = q8f(T), af8 = !l.ix && T <= W && gp.atf && gp.s4 != nullptr && !dump && !inject;
        const bool xa_pre = k::hc_pre(gp.x, T, g.hc, E, l.hca_fn, l.hca_scale, l.hca_base, g.eps, g.hc_eps, g.hc_mag, gp.xa,
                                      gp.post, s, l.attn_norm, g.eps, hc_el(),
                                      q8o(f8, gp.xq, gp.xd, af8 ? gp.xq4 : nullptr, af8 ? gp.xd4 : nullptr),
                                      gp.late.y != nullptr ? &gp.late : nullptr, tpm < 0);
        gp.late = {};
        if (inject) {
            k::set_mix_out(nullptr);
            ref_cmp("hc_mixes", l.il, gp, gp.rl, (size_t) T * 2 * g.hc, T);
        }
        dbg("attn_norm", l.il, gp, gp.xa, T, E);
        if (inject) ref_cmp("attn_norm", l.il, gp, gp.xa, (size_t) T * E, T);
        // (Rows - the rows of several requests, --parallel: each request's over its own caches, hy4_rows_attn.inc)
        if (rows_attn_on(l, T) ? !attn_rows(l, gp, T, err, xa_pre) : !attn_core(l, gp, T, p0, err, tpm, v, false, xa_pre)) return false;
        if (rc.on && !rows_check_take(l, gp, T, err)) return false;   // (--rows-check only: hy4_rows_check.inc)
        if (tpm >= 0) {
            mark(tpm, gp, l.il, 1);
            all_reduce(tpm, gp, T, v, &l, 1);
            mark(tpm, gp, l.il, 2);
        }
        if (post_waits(gp, T, tpm)) gp.late = {gp.y, l.post_attn, g.eps};   // (the FFN half is next)
        else k::hc_post_norm(gp.x, T, g.hc, E, gp.y, gp.post, l.post_attn, g.eps, s, dump || inject ? gp.cur : nullptr);
        if (dump || inject) {   // (the normed output where the read-outs look for it)
            cudaMemcpyAsync(gp.y, gp.cur, sizeof(float) * T * E, cudaMemcpyDeviceToDevice, s);
            dbg("attn_out", l.il, gp, gp.y, T, E);
        }
        dbg("hc_attn_out", l.il, gp, gp.x, T, (size_t) g.hc * E);
        return true;
    }
    // the rotary positions' table with pictures in the context, else nullptr (the index itself: a text's path as it was)
    const int* mr_of(const Gpu& gp) const { return mr_live ? gp.mr_tab : nullptr; }
    int64_t mr_rows() const { return o.max_ctx + k::kMaxWin; }
    // The context's pictures for the forwards and drafts that follow.  A position depends only on the pictures before
    // it, so the rows the caches keep of a shared start hold the angles they would get again.
    bool set_pictures(std::vector<PicSpan> pics, std::string& err) {
        if (!mrope_on()) pics.clear();
        if (pics == mr_pics) return true;
        mtp_settle();   // (a queued MTP pass and HY4_AHEAD's start read the old table: the start is dropped)
        ahead_drop();
        if (!ahead_settle(err)) return false;
        mr_live = false;
        mr_pics.clear();
        if (pics.empty()) return true;
        std::vector<int> p((size_t) mr_rows() * 3);
        if (!mrope_positions(pics, mr_rows(), p.data())) {
            err = "the context's pictures are not in order of their positions";
            return false;
        }
        for (auto& gp : G) {
            CK(cudaSetDevice(gp.dev));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(gp.mr_tab, p.data(), p.size() * sizeof(int), cudaMemcpyHostToDevice));
        }
        mr_pics = std::move(pics);
        mr_live = true;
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
            k::kv_store(gp.kvr, T, KL, R, l.kv_a_norm, g.eps, gp.pos, l.base, l.kv, l.res > 0 ? l.res : l.ring, s, kv_q8,
                        l.hs(), mr_of(gp));
            if (l.res > 0) l.hi = std::max(l.hi, p0 + T);
            if (l.ix) {
                const int D = g.ix_dim, KP = g.ix_kpool;
                k::rmsnorm(gp.ik, D, T, D, l.ix_k_norm, g.eps, gp.ik, D, s);
                ok2 = ok2 && mm_multi(gp, {{&l.ix_val, gp.ivt, (size_t) 2 * D}, {&l.ix_gate, gp.ivt + D, (size_t) 2 * D}},
                                      gp.ik, D, T);
                k::store_rows(gp.ivt, T, 2 * D, l.ivg, l.ivr, gp.pos, s, kv_q8);
                const int64_t last = p0 + T - 1, g0 = p0 / KP, g1 = (last + 1) / KP;
                if (g1 > g0)
                    k::ix_pool(l.ivg, l.ivr, (int) g0, (int) (g1 - g0), KP, D, l.ix_ape, l.ix_pnorm, g.eps, R, l.base,
                               l.pooled, s, kv_q8, mr_of(gp));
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
                        kv_q8, l.hs(), mr_of(gp));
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
            k::kv_store(gp.kvr, T, KL, R, l.kv_a_norm, g.eps, gp.pos, l.base, l.kv, l.res > 0 ? l.res : l.ring, s, kv_q8,
                        l.hs(), mr_of(gp));
        if (l.res > 0) l.hi = std::max(l.hi, p0 + T);
        Deq dq;
        // q: q_pe rotated in place, q_nope into the latent space through k_b, both side by side in qcat
        // (the token path, q8f: the rotation, the nope part's int8 rows for k_b and the rotated columns' copy in one
        //  launch - else the three)
        const bool kb_pre = f8 && l.k_b.k == nope && l.k_b.type != kF32 && l.k_b.type != kBF16 &&
                            k::rope_q8_copy(gp.q, T, H, g.k_mla, nope, R, gp.pos, l.base, gp.qcat, (size_t) KR, KL,
                                            q8o(true, gp.xq, gp.xd), s, mr_of(gp));
        if (!kb_pre)
            k::rope(gp.q, T, H, g.k_mla, (size_t) H * g.k_mla, nope, R, gp.pos, l.base, s, mr_of(gp));
        dbg("q_pe", l.il, gp, gp.q, (size_t) T * H, g.k_mla, R, nope);
        ok = ok && mm_heads(gp, l.k_b, gp.q, (size_t) H * g.k_mla, g.k_mla, T, H, gp.qcat, (size_t) H * KR, KR, kb_pre);
        if (!kb_pre) k::copy_cols(gp.q + nope, g.k_mla, gp.qcat + KL, KR, T * H, R, s);
        part(gp, "attn: kv store, rope, k_b", T);
        const float scale = 1.0f / std::sqrt((float) g.k_mla);
        // (the token path, q8f: the attention's combine writes its output's int8 rows for v_b - where one call makes
        //  the window's rows and v_b reads KL = 512 quantized values a head)
        const bool vb8 = f8 && KL == 512 && l.v_b.k == KL && l.v_b.type != kF32 && l.v_b.type != kBF16;
        bool vb_pre = false;
        if (l.ix) {
            // the indexer: its query, the window's pooling rows, the groups they complete, every token's picks
            const int D = g.ix_dim, IH = g.ix_heads, KP = g.ix_kpool;
            Gpu gi = gp;   // (the indexer's view: its stream and its GEMVs' int8 scratch when forked, else gp's)
            if (fork) {
                gi.s = gp.s4;
                gi.xq = gp.xq4;
                gi.xd = gp.xd4;
            }
            const cudaStream_t si = gi.s;
            bool joined = !fork;
            // (forked: qr's int8 rows are the norm's second copy; ik's are its norm's own, forked or not)
            ok = ok && mm(gi, l.ix_q_b, gp.qr, g.q_lora, T, gp.iq, (size_t) IH * D, 1.0f, fork && fork8 && qr_pre);
            k::rope(gp.iq, T, IH, D, (size_t) IH * D, D - R, R, gp.pos, l.base, si, mr_of(gp));
            const bool ik_pre = k::rmsnorm(gp.ik, D, T, D, l.ix_k_norm, g.eps, gp.ik, D, si, q8o(f8, gi.xq, gi.xd));
            dbg("indexer_k", l.il, gp, gp.ik, T, D);
            ok = ok && mm_multi(gi, {{&l.ix_val, gp.ivt, (size_t) 2 * D}, {&l.ix_gate, gp.ivt + D, (size_t) 2 * D}}, gp.ik,
                                D, T, ik_pre);
            dbg("indexer_gate", l.il, gp, gp.ivt, T, 2 * D, D, D);
            dbg("indexer_q", l.il, gp, gp.iq, T, (size_t) IH * D);
            k::store_rows(gp.ivt, T, 2 * D, l.ivg, l.ivr, gp.pos, si, kv_q8);
            // the groups whose last member is in the window: [p0 / KP, (last + 1) / KP)
            const int64_t last = p0 + T - 1, g0 = p0 / KP, g1 = (last + 1) / KP;
            if (g1 > g0)
                k::ix_pool(l.ivg, l.ivr, (int) g0, (int) (g1 - g0), KP, D, l.ix_ape, l.ix_pnorm, g.eps, R, l.base,
                           l.pooled, si, kv_q8, mr_of(gp));
            ok = ok && mm(gi, l.ix_proj, gp.xa, E, T, gp.wt, IH, 1.0f / std::sqrt((float) D * IH));
            dbg("indexer_weights", l.il, gp, gp.wt, T, IH);
            if (!kv_q8) dbg("indexer_pool_k", l.il, gp, l.pooled, (size_t) g1, D);
            part(gp, "attn: the indexer's projections and pools", T);
            const int npool_ld = (int) (o.max_ctx / KP + 1), maxk = g.ix_top_k + KP;
            const int top = g.ix_top_k / KP - 1;
            // the prompt path's scores as GEMMs past ix_gemm_from (ix_score_gemm): the pooled keys in F16 for them -
            // an 8-bit cache's are, an F32 cache's rounded into wband once a call (the pools the chunk sees)
            const bool gemm = ix_gemm != 0 && T > W && p0 + T > (int64_t) ix_gemm_from && (ix_gemm == 16 || !kv_q8) &&
                              (kv_q8 || ix_gemm == 32 || (size_t) (last / KP + 1) * D <= gp.wband_n);
            const uint16_t* pk16 = (const uint16_t*) l.pooled;
            if (gemm && ix_gemm == 16 && !kv_q8) {
                k::to_f16(l.pooled, D, (int) (last / KP), D, gp.wband, D, s);
                pk16 = gp.wband;
            }
            // a sub-batch's picks (tokens t0 .. t0 + ts - 1, each seeing more than `top` pools): scores, then the top
            auto pick = [&](int t0, int ts) {
                const int n_pool = (hs_capturing && T <= W) ? hs_cap_npool : (int) ((p0 + t0 + ts - 1) / KP);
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
                                gp.pos + t0, KP, n_pool, gp.score, npool_ld, s, kv_q8);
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
                                                      l.pooled, gp.pos + t0, KP, n_pool, gp.score, npool_ld, si, kv_q8);
                if (!by_gemm && !by_wmma)
                    k::ix_score(gp.iq + (size_t) t0 * IH * D, gp.wt + (size_t) t0 * IH, ts, IH, D, l.pooled,
                                gp.pos + t0, KP, n_pool, gp.score, npool_ld, si, kv_q8);
                k::ix_select(gp.score, npool_ld, ts, gp.pos + t0, KP, top, gp.keys + (size_t) t0 * maxk, maxk,
                             gp.knk + t0, si);
            };
            // (NVIDIA, the prompt path: the sub-batches [fl_a, fl_b) waiting for one attn_flash launch - attend; a
            //  sub-batch's 64 tokens are 64 blocks, too few for the GPU)
            const bool fl_on = T > W && flash_on(l);
            int fl_a = 0, fl_b = 0;
            auto flush_flash = [&] {
                if (fl_b > fl_a &&
                    !k::attn_flash(gp.qcat + (size_t) fl_a * H * KR, fl_b - fl_a, H, KL, R, l.kv, 0,
                                   gp.keys + (size_t) fl_a * maxk, maxk, gp.knk + fl_a, gp.pos + fl_a, 0, scale, l.sinks,
                                   gp.o + (size_t) fl_a * H * KL, s, kv_q8)) {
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
                                       gp.o + (size_t) wm_a * H * KL, s, kv_q8))
                    for (int a = wm_a; a < wm_b; a += kSub)   // (not taken: the gathering kernel, a sub-batch's ws each)
                        k::attention(gp.qcat + (size_t) a * H * KR, std::min(kSub, wm_b - a), H, KL, R, l.kv, 0,
                                     gp.keys + (size_t) a * maxk, maxk, nullptr, gp.knk + a, maxk, scale, l.sinks,
                                     gp.ws, gp.o + (size_t) a * H * KL, s, kv_q8);
                wm_a = wm_b = 0;
            };
            // ... its attention over them
            auto attend = [&](int t0, int ts) {
                // (the DFly2 drafter reads this layer's picks of the last accepted position: a token window's rows, a
                //  prompt chunk's last - the keys are final here, split over the cards or not)
                const int dsl = df.on && (T <= W || t0 + ts == T) ? df.slot(l.il) : -1;
                if (dsl >= 0) ok = ok && dfly_snap(dsl, gp, T, p0, err);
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
                                         gp.o + (size_t) pc.first * H * KL, s, kv_q8);
                            continue;
                        }
                        k::attention(gp.qcat + (size_t) pc.first * H * KR, pc.second, H, KL, R, l.kv, 0,
                                     gp.keys + (size_t) pc.first * maxk, maxk, nullptr, gp.knk + pc.first, maxk, scale,
                                     l.sinks, gp.ws, gp.o + (size_t) pc.first * H * KL, s, kv_q8);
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
                                     gp.knk + t0, maxk, scale, l.sinks, gp.ws, gp.o + (size_t) t0 * H * KL, s, kv_q8,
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
                                     gp.knk + t0, maxk, scale, l.sinks, gp.ws, gp.o + (size_t) t0 * H * KL, s, kv_q8,
                                     q8o(vo, gp.xq, gp.xd));
                        vb_pre = vb_pre || vo;
                    }
                    return;
                }
                {
                    const bool vo = vb8 && t0 == 0 && ts == T;
                    k::attention(gp.qcat + (size_t) t0 * H * KR, ts, H, KL, R, l.kv, 0, gp.keys + (size_t) t0 * maxk, maxk,
                                 nullptr, gp.knk + t0, maxk, scale, l.sinks, gp.ws, gp.o + (size_t) t0 * H * KL, s, kv_q8,
                                 q8o(vo, gp.xq, gp.xd));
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
                                                 kv_q8)) ||
                         attn_prompt(l, gp, t0, ts, p0, true, scale, dq))) {
                        // (made there too where the DFly2 drafter needs this layer's picks: see attend)
                        const int dsl = df.on && t0 + ts == T ? df.slot(l.il) : -1;
                        if (dsl >= 0) {
                            pick(t0, ts);
                            ok = ok && dfly_snap(dsl, gp, T, p0, err);
                        }
                        continue;
                    }
                    pick(t0, ts);
                    part(gp, "attn: the indexer's scores and picks", T);
                    if (!joined) {   // (the indexer forked - a token window: its picks made, the attention after them)
                        CK(cudaEventRecord(gp.evj, gp.s4));
                        CK(cudaStreamWaitEvent(s, gp.evj, 0));
                        joined = true;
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
            k::attention(gp.qcat, T, H, KL, R, l.kv, 0, df.cur_keys, df.ldk, nullptr, df.cur_nk, df.ldk, scale, l.sinks,
                         df.ws ? df.ws : gp.ws, gp.o, s, kv_q8);
        } else {
            if (afork) CK(cudaStreamWaitEvent(s, gp.evj, 0));   // (the cache's rows and the gate: before the attention)
            // (NVIDIA, the prompt path: the whole chunk's window attention in one attn_flash launch)
            const bool fl = T > W && flash_on(l) &&
                            k::attn_flash(gp.qcat, T, H, KL, R, l.kv, l.ring, nullptr, 0, nullptr, gp.pos, g.n_swa, scale,
                                          l.sinks, gp.o, s, kv_q8);
            if (fl) part(gp, "attn: one pass (flash)", T);
            for (int t0 = 0; !fl && t0 < T; t0 += kSub) {
                const int ts = std::min(kSub, T - t0);
                if (T > W && attn_prompt(l, gp, t0, ts, p0, false, scale, dq)) continue;
                const bool vo = vb8 && t0 == 0 && ts == T;
                k::attention(gp.qcat + (size_t) t0 * H * KR, ts, H, KL, R, l.kv, l.ring, nullptr, 0, gp.lo + t0,
                             gp.nk + t0, g.n_swa, scale, l.sinks, gp.ws, gp.o + (size_t) t0 * H * KL, s, kv_q8,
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
        part(gp, "attn: gate and output", T);
        if (!ok) err = "layer " + std::to_string(l.il) + ": a GEMV the kernels do not take";
        return ok;
    }

#if HY4_EXL3_GPU
    // routed_token for a layer in EXL3 form (hy4_exl3_gpu.hpp): the grouped form for one token too, gp.lat's F32 rows
    bool routed_token_exl3(Layer& l, Gpu& gp, int T, const int* slot, float* out, bool* out_pre) {
        // (the doubled rows lie in the buffer of the GGUF form's int8 h rows, not used here)
        if ((size_t) 2 * T * g.n_lat * sizeof(float) > (size_t) 16 * W * l.ffe * sizeof(*gp.ehq)) return false;
        Exl3Window q;
        q.experts = l.experts;
        q.blob = l.blob;
        q.ids = gp.ids;
        q.slot = slot;
        q.w = gp.rw;
        q.x = gp.lat;
        q.T = T;
        q.n_used = g.n_used;
        q.n_exp = g.n_expert;
        q.limit = g.limit[(size_t) l.il];
        q.grp_ptr = gp.grp_ptr;
        q.grp_start = gp.grp_start;
        q.grp_ent = gp.grp_ent;
        q.n_groups = gp.n_groups;
        q.x2 = (float*) (void*) gp.ehq;
        q.h = gp.eh;
        q.part = gp.part;
        if (!exl3_window(*l.ex3, q, gp.s)) return false;
        const bool pre = k::moe_sum(gp.part, T, g.n_used, g.n_lat, gp.rw, out, gp.s,
                                    q8o(q8f(T) && out_pre != nullptr, gp.xq, gp.xd));
        if (out_pre != nullptr) *out_pre = pre;
        return true;
    }
#endif

    // A window's routed experts on the token path (T <= W): gp.lat's int8 rows through ds4_iq's plan (one token) or
    // grouped (a few) form, each token's weighted sum -> out [T][n_lat]; slot: the GPU's expert set (its weights in
    // gp.rw zeroed for the others)
    // (out_pre: where given and the token path fuses - q8f - the sum writes out's int8 rows into gp.xq / gp.xd for the
    //  up-projection that follows, and says so)
    //  lat_made: gp.x2q / gp.x2d hold gp.lat's int8 rows already - one token's row, a window's each twice)
    bool routed_token(Layer& l, Gpu& gp, int T, const int* slot, float* out, const unsigned long long* eptr = nullptr,
                      const int* who = nullptr, bool* out_pre = nullptr, bool lat_made = false) {
#if HY4_EXL3_GPU
        if (l.ex3) return eptr == nullptr && routed_token_exl3(l, gp, T, slot, out, out_pre);
#endif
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
        if (T == 1) {
            k::plan_experts(gp.ids, nu, l.experts, l.blob, gp.plan, s, slot, gp.rw, eptr, who);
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
                                                 gp.grp_ent, gp.n_groups, s, slot, gp.rw, eptr, who, 8);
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
        if (gp.s5 != nullptr && l.tpm >= 0 && T > 2 && (pf_bits & 2) != 0) pf_queue(gp, {&l.rup, &l.sh_down});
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
            if (l.ex3 || !l.cex.q4x_can()) return;   // (every lane layer of the form, or none)
            per = std::max(per, (double) (2 * l.cex.q4x_gu + l.cex.q4x_d));
            lane_b += (double) (g.n_expert - l.n_res) * (double) pieces(l).sum();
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
    // (calls timed while two chats shared the PC stand for nothing: the window that runs begins again)
    void q4x_trial_restart() {
        LaneCount& lc = lane_count();
        if (!q4x_adaptive || q4x_decided || lc.q4x_mode.load(std::memory_order_relaxed) != 2) return;
        for (int k = 0; k < 2; ++k) lc.trial_calls[k] = lc.trial_entries[k] = 0, lc.trial_s[k] = 0;
    }
    void q4x_trial() {
        if (!q4x_adaptive || q4x_decided) return;
        if (chats_overlapped()) return;   // (several chats: the other stage's thread may be in a lane call on the copies freed below)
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
                      "%016llx|4-bit copies %s|GPU fetch %s%s%s", drv, g.n_layer, g.n_expert, blob, n_lane_l, Tc,
                      std::max(1, tp), (unsigned long long) h, q4x_on ? "on" : "off", fetch_name(fx.mode),
                      dma_want ? "|stream DMA" : "", stream_overlap() ? "|stream overlap" : "");
        d += buf;
        if (dma_want && dma_mb > 0) d += "|stream DMA up to " + std::to_string(dma_mb) + " MB";
        if (pk.exl3.any()) d += std::string("|EXL3 lane ") + lane_exl3_kernels_id() + " gemm " + std::to_string(exl3_gemm());
        if (const std::string mix = pk.exl3.k2_mix(); !mix.empty()) d += " half bits " + mix;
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
        Route& r = route;
        if (side == 0) {
            r.s_lane += secs, r.n_ent += amount, ++r.c_lane;
        } else {
            r.s_str[(size_t) l.gpu] += secs, r.mb_str[(size_t) l.gpu] += amount, ++r.c_str[(size_t) l.gpu];
        }
        int n_l = 0;
        for (int c : r.layers) n_l += c;
        if (r.c_lane < std::max(4, n_l / 2) || r.n_ent <= 0) return;
        for (size_t gi = 0; gi < G.size(); ++gi)
            if (r.layers[gi] > 0 && (r.c_str[gi] < std::max(2, r.layers[gi] / 2) || r.mb_str[gi] <= 0)) return;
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
        cudaEvent_t dma[2] = {nullptr, nullptr}, done[2] = {nullptr, nullptr};
        bool done_rec[2] = {false, false};
        uint8_t* buf[2] = {nullptr, nullptr};
        std::vector<std::pair<int, int>> pass;   // (layer index, pass) in order, every pass of a chunk
        std::vector<int> first;                  // (layer index -> its first pass's place in `pass`, -1)
        size_t issued = 0, comp = 0;             // (passes copied ahead, passes run; a chunk's)
        bool chunk = false;                      // (a chunk's passes are under way)
        double gb = 0, fill_s = 0, pin_s = 0;
        long long passes = 0;
    } ps;
    bool ps_issue(std::string& err) {   // the copies a pass ahead (the second buffer free: its pass has run)
        while (ps.issued < ps.pass.size() && ps_may_copy(ps.issued, ps.comp)) {
            const auto [li, p] = ps.pass[ps.issued];
            const Layer& l = L[(size_t) li];
            const int b = (int) (ps.issued & 1), n = std::min(l.ps_pass, l.ps_m - p * l.ps_pass);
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
            const int b = (int) (k & 1);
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
        pieces(l).put((size_t) e, l.ps_mem + (size_t) q * l.blob);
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
            (void) cudaHostUnregister(l.ps_mem);
            (void) cudaGetLastError();
            ram_free(l.ps_mem, l.ps_bytes);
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
        if (!G.empty()) cudaSetDevice(G[0].dev);
        for (Layer& l : L) release_layer_pstream(l);
        for (auto& ml : TL)
            for (Layer& l : ml) release_layer_pstream(l);
        for (int b = 0; b < 2; ++b) {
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
                if (l.slot_of[e] >= 0 || l.ps_of[e] != q || std::memcmp(b + l.tr[0], cx.gate + e * gs, cx.g_stride) != 0 ||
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
        static const bool want = [] {
            const char* v = std::getenv("HY4_TP_PSTREAM");
            return v && std::strcmp(v, "1") == 0;
        }();
        if (!want) return true;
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
        std::snprintf(buf, sizeof buf,
                      "INFO HY4_TP_PSTREAM: %zu rank-layers' experts outside VRAM (%.1f GB, NUMA-local) copied in %.1f s, pinned in %.1f s",
                      ls.size(), total_gb, fill_s, pin_s);
        info.push_back(buf);
        return true;
    }
    bool ps_init(std::string& err) {
        if (!tp_ps_init(err)) return false;
        char buf[300];
        if (!ps_want) return true;
        if (!lane || tp > 1 || G.size() != 1 || fx.want != 0 || !o.profile_out.empty() || pk.exl3.any()) {
            info.push_back("INFO HY4_PSTREAM: off (one GPU, the CPU lane, no GPU fetch, no expert profile, no EXL3 experts)");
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
        ps.buf[0] = gp.stage;
        ps.buf[1] = gp.stage + (size_t) kStage * stage_blob;
        (void) blob;
        for (int b = 0; b < 2; ++b) {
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
            const PsPlan pl = ps_plan(l.ps_m, kPs);
            l.ps_np = pl.passes;
            l.ps_pass = pl.per;
            l.ps_bytes = (size_t) l.ps_m * l.blob;
            l.ps_mem = (uint8_t*) ram_alloc(l.ps_bytes);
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
                      "%d tokens or more streams them in %zu passes, two buffers", ls.size(), ps.gb, ps.fill_s,
                      ps.pin_s, ps.min_T, ps.pass.size());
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
        fx.want = fetch_parse(v, k);
        if (fx.want < 0) {
            err = "--gpu-fetch / HY4_FETCH " + v + ": not off, auto, gpu, lane or mix:K";
            return false;
        }
        if (fx.want != 0 && pk.exl3.any()) {
            err = "--gpu-fetch / HY4_FETCH does not run with EXL3 experts";
            return false;
        }
        if (fx.want == 0 || fx.want == 4 || !lane) return true;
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
        fx.decay = (float) std::exp(-1.0 / std::max(1.0, num("HY4_FETCH_HORIZON", 256.0)));
        std::vector<Layer*> ls;
        size_t blob = 0;
        long long n_vram = 0;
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
        fx.lane_store = lane->nodes() == 1 && num("HY4_FETCH_LANE_FILE", 0.0) == 0.0;
        bool pin_failed = false;
        int n_copied = 0;
        for (Layer* lp : ls) {
            Layer& l = *lp;
            const size_t bytes = (size_t) g.n_expert * l.blob;
            if ((double) bytes > budget || pin_failed) break;
            uint8_t* mem = (uint8_t*) ram_alloc(bytes);
            if (mem == nullptr) break;
            const double tf = now_s();
            const auto xp = pieces(l);
            lane->parallel_for(g.n_expert * 3, [&](int it) { xp.put((size_t) (it / 3), it % 3, mem + (size_t) (it / 3) * l.blob); });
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
                        pieces(l).put(e, role, sh[0].h_stage + (size_t) i * stage_blob);
                    };
                    if (lane && nb >= 2) lane->parallel_for(nb * 3, gather);
                    else
                        for (int it = 0; it < nb * 3; ++it) gather(it);
                    for (int i = 0; i < nb; ++i)
                        CK(cudaMemcpyAsync(base + (size_t) (b0 + i) * l.blob, sh[0].h_stage + (size_t) i * stage_blob,
                                           pieces(l).end(), cudaMemcpyHostToDevice, gp.s));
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
        //  first start places the experts as every start after it; a file here, even an empty one (maya
        //  --speed-calibration left one up to v1.2.11), is this PC's own, and the seed is not read)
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
        if (WindowPicks* p = shost().pend) {   // (several chats: the window's own)
            std::copy(shost().h_ids, shost().h_ids + (size_t) T * g.n_used, p->pend.begin() + (size_t) l.il * W * g.n_used);
            p->on[(size_t) l.il] = 1;
            return;
        }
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
    struct Sw {   // (a swap: expert `in` takes the slot of `out` in layer il)
        float gain;
        int il, out, in;
    };
    struct SwapTimes {
        std::vector<int> n;          // (a GPU's swaps)
        std::vector<double> gpu_s;   // (... HY4_SWAP_PIPE: from the round's start until its copies and those of the GPUs before it are in; else its copies alone)
        double gather_s = 0;
        int direct = 0;
    };
    // HY4_SWAP_PIPE (NVIDIA: on; 0: off; AMD, Intel: not measured, off): the GPUs' copies of a round of swaps side by side, an
    // expert whose file pages are registered (HY4_STREAM_DMA) copied from them, the others through the bounce in four parts,
    // one filled while the ones before are on the bus.  Off: a GPU after the other, each batch gathered, copied and waited
    // for.  The same bytes in the same slots
    static bool swap_pipe() {
        static const bool on = nv_switch("HY4_SWAP_PIPE");
        return on;
    }
    const int hot_check = std::getenv("HY4_HOT_CHECK") ? std::atoi(std::getenv("HY4_HOT_CHECK")) : 0;
    // the experts that come in copied into the slots of the ones that go, the slot tables after them; back when all are there
    bool swap_in(const std::vector<Sw>& plan, SwapTimes& tm, std::string& err) {
        const bool pipe = swap_pipe();
        const double t0 = now_s();
        const std::shared_ptr<const DmaRuns> dr = pipe ? dma_get() : nullptr;   // (held until the copies are done)
        tm.n.assign(G.size(), 0);
        tm.gpu_s.assign(G.size(), 0.0);
        std::vector<int> gpu;
        std::vector<char> direct;
        for (const Sw& s : plan) {
            const Layer& l = L[(size_t) s.il];
            bool in = dr != nullptr && hot_check != 3;   // (3: all through the bounce, where the wrong byte goes in)
            for (int role = 0; in && role < 3; ++role) in = dr->covers(pieces(l).from((size_t) s.in, role), pieces(l).bytes(role));
            gpu.push_back(l.gpu);
            direct.push_back(in ? 1 : 0);
            ++tm.n[(size_t) l.gpu];
            tm.direct += in;
        }
        const int bufs = pipe ? Gpu::kSwapBufs : 1, slots = kStage / bufs;
        std::vector<int> holds((size_t) bufs, -1);   // (the GPU that reads each part of the bounce)
        int turn = 0;
        for (const SwapBatch& b : swap_batches(gpu, direct, (int) G.size(), slots, pipe)) {
            Gpu& gp = G[(size_t) b.gpu];
            const int n = (int) b.items.size(), buf = turn % bufs;
            uint8_t* stage = sh[0].h_stage + (size_t) (buf * slots) * stage_blob;
            if (!b.direct) {
                if (pipe && holds[(size_t) buf] >= 0)   // (the part's copies before: done)
                    CK(cudaEventSynchronize(G[(size_t) holds[(size_t) buf]].sw_ev[buf]));
                const double tg = now_s();
                auto gather = [&](int it) {
                    const Sw& s = plan[(size_t) b.items[(size_t) (it / 3)]];
                    const Layer& l = L[(size_t) s.il];
                    pieces(l).put((size_t) s.in, it % 3, stage + (size_t) (it / 3) * stage_blob);
                };
                if (lane && n >= 2) lane->parallel_for(n * 3, gather);
                else
                    for (int it = 0; it < n * 3; ++it) gather(it);
                if (hot_check == 3) {   // (a wrong byte on the way, inside the up of the batch's first expert, never in a gap
                    //  between its matrices: the reading back has to find it)
                    const auto p0 = pieces(L[(size_t) plan[(size_t) b.items[0]].il]);
                    stage[p0.to(1) + p0.bytes(1) / 2] ^= 1;
                }
                tm.gather_s += now_s() - tg;
            }
            CK(cudaSetDevice(gp.dev));
            const double tc = now_s();
            for (int i = 0; i < n; ++i) {
                const Sw& s = plan[(size_t) b.items[(size_t) i]];
                Layer& l = L[(size_t) s.il];
                const size_t e = (size_t) s.in;
                const int slot = l.slot_of[(size_t) s.out];
                l.slot_of[(size_t) s.out] = -1;
                l.slot_of[e] = slot;
                uint8_t* dst = l.experts + (size_t) slot * l.blob;
                if (ps.on && l.ps_np > 0 && l.ps_of[e] >= 0) {   // (HY4_PSTREAM: e's pinned slot takes the one leaving VRAM,
                    //  copied back before the bytes of e go in)
                    const int q = ps_swap(l.ps_of, l.ps_ex, (int) s.out, (int) e);
                    CK(cudaMemcpyAsync(l.ps_mem + (size_t) q * l.blob, dst, l.blob, cudaMemcpyDeviceToHost, gp.s));
                    l.ps_ptr[e] = nullptr;
                    l.ps_ptr[(size_t) s.out] = l.ps_mem + (size_t) q * l.blob;
                }
                if (b.direct) {
                    for (int role = 0; role < 3; ++role)
                        CK(cudaMemcpyAsync(dst + pieces(l).to(role), pieces(l).from((size_t) s.in, role), pieces(l).bytes(role),
                                           cudaMemcpyHostToDevice, gp.s));
                } else {
                    CK(cudaMemcpyAsync(dst, stage + (size_t) i * stage_blob, pieces(l).end(), cudaMemcpyHostToDevice, gp.s));
                }
            }
            if (b.direct) continue;
            if (pipe) {
                cudaEvent_t& ev = gp.sw_ev[buf];
                if (ev == nullptr) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
                CK(cudaEventRecord(ev, gp.s));
                holds[(size_t) buf] = b.gpu;
                ++turn;
            } else {
                CK(cudaStreamSynchronize(gp.s));   // (the bounce is the next batch's)
                tm.gpu_s[(size_t) b.gpu] += now_s() - tc;
            }
        }
        std::set<int> touched;
        for (const Sw& s : plan) touched.insert(s.il);
        for (int il : touched) {   // (the tables behind the bytes, on the same stream)
            Layer& l = L[(size_t) il];
            Gpu& gp = G[(size_t) l.gpu];
            CK(cudaSetDevice(gp.dev));
            if (ps.on && l.ps_np > 0 && !ps_upload(l, gp, err)) return false;
            CK(cudaMemcpyAsync(l.slot_d, l.slot_of.data(), sizeof(int) * g.n_expert, cudaMemcpyHostToDevice, gp.s));
        }
        for (size_t gi = 0; gi < G.size(); ++gi) {
            if (tm.n[gi] == 0) continue;
            CK(cudaSetDevice(G[gi].dev));
            CK(cudaStreamSynchronize(G[gi].s));
            if (pipe) tm.gpu_s[gi] = now_s() - t0;
        }
        return true;
    }
    // (tests, HY4_HOT_CHECK=1: after each round the slots just filled read back from VRAM and compared with the model's file,
    //  and every slot table with the host's; 2: every slot of every layer)
    bool swap_check(const std::vector<Sw>& plan, std::string& err) {
        std::vector<uint8_t> h;
        std::vector<int> tab((size_t) g.n_expert);
        std::vector<std::pair<int, int>> look;   // (layer, expert)
        size_t tables = 0, bad = 0;
        for (const Sw& s : plan) {
            if (hot_check < 2) look.emplace_back(s.il, s.in);
            bad += L[(size_t) s.il].slot_of[(size_t) s.out] >= 0;
        }
        for (const Layer& l : L) {
            if (!l.partial() || l.il >= g.n_layer) continue;
            CK(cudaSetDevice(G[(size_t) l.gpu].dev));
            CK(cudaMemcpy(tab.data(), l.slot_d, sizeof(int) * tab.size(), cudaMemcpyDeviceToHost));
            bad += tab != l.slot_of;
            ++tables;
            std::set<int> seen;
            for (int e = 0; e < g.n_expert; ++e) {
                if (l.slot_of[(size_t) e] < 0) continue;
                bad += !seen.insert(l.slot_of[(size_t) e]).second || l.slot_of[(size_t) e] >= l.n_res;
                if (hot_check >= 2) look.emplace_back(l.il, e);
            }
        }
        for (const auto& [il, e] : look) {
            const Layer& l = L[(size_t) il];
            const int slot = l.slot_of[(size_t) e];
            if (slot < 0) {
                ++bad;
                continue;
            }
            h.assign(l.blob, 0);
            CK(cudaSetDevice(G[(size_t) l.gpu].dev));
            CK(cudaMemcpy(h.data(), l.experts + (size_t) slot * l.blob, l.blob, cudaMemcpyDeviceToHost));
            bad += !pieces(l).same((size_t) e, h.data());
        }
        std::fprintf(stderr, "maya-hy4: HY4_HOT_CHECK: %zu slots and %zu tables read back, %zu wrong\n", look.size(), tables, bad);
        if (bad == 0) return true;
        err = "HY4_HOT_CHECK: a slot does not hold its expert";
        return false;
    }
    // the kept picks folded into the scores (the old ones fading by the kept tokens), then up to max_swaps swaps of
    // a layer's lowest scored VRAM experts with its highest scored CPU-lane ones.  Between two forwards only (idle(),
    // swap_inside()): the copies and the slot tables go on the layer GPU's stream, after what it has queued
    bool hot_rebalance(int max_swaps, std::string& err) {
        bool moving = false;
        if (hot_round(max_swaps, moving, err)) return true;
        // (the helper split and tensor parallel change their tables swap by swap: stopped half way, as swap_in below)
        if (moving && hot_broken.empty()) hot_broken = err.empty() ? "a copy failed" : err;
        return false;
    }
    // (every expert's slot, every score: two ways to the same answers end alike)
    static constexpr uint64_t kFnv = 1469598103934665603ull;
    static uint64_t slots_hash(const std::vector<Layer>& ls, uint64_t h) {
        for (const Layer& l : ls)
            for (int v : l.slot_of) h = (h ^ (uint32_t) v) * 1099511628211ull;
        return h;
    }
    uint64_t scores_hash(uint64_t h) const {
        for (float f : hot.score) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            h = (h ^ u) * 1099511628211ull;
        }
        return h;
    }
    // (tests, kFaultSlot: in the last layer with a CPU lane the two experts in VRAM with the highest scores take each
    //  other's slot, the bytes stay.  A test of moves that does not find it tests nothing)
    bool hot_wrong_slot(std::string& err) {
        for (size_t i = L.size(); i-- > 0;) {
            Layer& l = L[i];
            if (!l.partial() || l.il >= g.n_layer) continue;
            const float* sc = hot.score.data() + (size_t) l.il * g.n_expert;
            int a = -1, b = -1;
            for (int e = 0; e < g.n_expert; ++e) {
                if (l.slot_of[(size_t) e] < 0) continue;
                if (a < 0 || sc[e] > sc[a]) b = a, a = e;
                else if (b < 0 || sc[e] > sc[b]) b = e;
            }
            if (b < 0) continue;
            std::swap(l.slot_of[(size_t) a], l.slot_of[(size_t) b]);
            CK(cudaSetDevice(G[(size_t) l.gpu].dev));
            CK(cudaMemcpy(l.slot_d, l.slot_of.data(), sizeof(int) * l.slot_of.size(), cudaMemcpyHostToDevice));
            return true;
        }
        err = "HY4_CHATS_BREAK=7: no layer with a CPU lane";
        return false;
    }
    bool hot_round(int max_swaps, bool& moving, std::string& err) {
        if (!hot.on) return true;
        const double t0 = now_s();
        const float decay = (float) std::exp(-(double) hot.win_tokens / hot.horizon);
        const int64_t wp = hot.win_picks, wh = hot.win_hits, kt = hot.win_tokens;
        hot.picks += wp;
        hot.hits += wh;
        hot.win_tokens = hot.win_picks = hot.win_hits = 0;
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
            for (int e = 0; e < g.n_expert; ++e) (l.slot_of[(size_t) e] >= 0 ? res : cpu).push_back(e);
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
                }
                std::fill(std::begin(stg_il), std::end(stg_il), -1);
                std::fill(std::begin(stg_np), std::end(stg_np), 0);
                std::vector<std::vector<char>> touched((size_t) tp, std::vector<char>((size_t) g.n_layer, 0));
                moving = true;
                for (const hy4::TpHotSwap& sw : tplan) {
                    Layer& lm = TL[(size_t) sw.gpu_rank][(size_t) sw.il];
                    Layer& lk = TL[(size_t) sw.cpu_rank][(size_t) sw.il];
                    Layer& l0 = TL[0][(size_t) sw.il];
                    const int slot = lm.slot_of[(size_t) sw.out_e];
                    if (slot < 0) continue;
                    const size_t e_in = (size_t) sw.in_e;
                    pieces(l0).put(e_in, sh[0].h_stage);
                    Gpu& gm_gpu = G[(size_t) mem[(size_t) sw.gpu_rank]];
                    CK(cudaSetDevice(gm_gpu.dev));
                    CK(cudaMemcpyAsync(lm.experts + (size_t) slot * lm.blob, sh[0].h_stage,
                                       pieces(l0).end(), cudaMemcpyHostToDevice, gm_gpu.s));
                    CK(cudaStreamSynchronize(gm_gpu.s));
                    hy4::apply_tp_hot_layer_swap(sw.out_e, sw.in_e, lm.slot_of, l0.lane_e, lk.stream_e);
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
                uint64_t hp = kFnv;
                for (int m = 0; m < tp; ++m) hp = slots_hash(TL[(size_t) m], hp);
                const uint64_t hs = scores_hash(kFnv);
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
        SwapTimes tm;
        if (!plan.empty()) {
            mtp_settle();
            if (!hs_on && !swap_in(plan, tm, err)) {
                // (the slot tables change before their copies: an expert's slot may hold another's bytes now, no answer can be
                //  trusted)
                hot_broken = err.empty() ? "a copy failed" : err;
                return false;
            }
            if (hs_on) {
                CK(cudaSetDevice(G[(size_t) hs_peer].dev));
                CK(cudaStreamSynchronize(G[(size_t) hs_peer].s));
                moving = true;
            }
            for (size_t gi = 0; hs_on && gi < G.size(); ++gi) {   // (the helper split: an expert that leaves goes to the peer)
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
                        const Sw& s = *mine[b0 + i];
                        pieces(L[(size_t) s.il]).put((size_t) s.in, it % 3, sbuf + i * sblob);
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
                                    const auto xp = expert_pieces(l.cex, pl.tr);   // (the host's copy, the peer's places)
                                    xp.put((size_t) s.out, tmp.data());
                                    CK(cudaSetDevice(G[(size_t) hs_peer].dev));
                                    CK(cudaMemcpy(pl.experts + (size_t) pslot * pl.blob, tmp.data(),
                                                  xp.end(), cudaMemcpyHostToDevice));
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
                        CK(cudaMemcpyAsync(l.experts + (size_t) slot * l.blob, b, pieces(l).end(),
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
            const uint64_t hp = slots_hash(lane_layers(), kFnv), hs = scores_hash(kFnv);
            std::fprintf(stderr, "maya-hy4: HY4_HOT: kept tokens %lld, picks %lld, %.1f%% in VRAM; %zu swaps of %zu "
                         "wanted, %.1f ms; placement %016llx scores %016llx\n", (long long) kt, (long long) wp,
                         wp ? 100.0 * (double) wh / (double) wp : 0.0, plan.size(), wanted, dt * 1e3,
                         (unsigned long long) hp, (unsigned long long) hs);
            if (!plan.empty() && !hs_on) {
                std::string by;
                for (size_t gi = 0; gi < tm.n.size(); ++gi) {
                    char b[80];
                    std::snprintf(b, sizeof b, "%s GPU %d %d in %.1f ms", gi ? "," : "", G[gi].dev, tm.n[gi], tm.gpu_s[gi] * 1e3);
                    by += b;
                }
                std::fprintf(stderr, "maya-hy4: HY4_HOT: copies:%s (%s), %d straight from the file's pages, %.1f ms into the bounce\n",
                             by.c_str(), swap_pipe() ? "side by side" : "one after the other", tm.direct, tm.gather_s * 1e3);
            }
        }
        if (!plan.empty() && hot_check > 0 && !swap_check(plan, err)) {
            hot_broken = err.empty() ? "the check of the copies failed" : err;
            return false;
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
    // (cuts: the slots in parts - cuts[k] .. cuts[k + 1] -, part k's sets after the event cut_ev[k] on the stream: its
    //  copies in.  Each expert's rows are summed alone, so the parts give the one set's numbers)
    bool experts_sets(Layer& l, Gpu& gp, int T, std::string& err, const int* slot, const uint8_t* wbase = nullptr,
                      int n_slots = -1, bool accumulate = false, const std::vector<int>* cuts = nullptr,
                      const cudaEvent_t* cut_ev = nullptr, const int* h_ids = nullptr, const int* h_slot = nullptr) {
        const int lat = g.n_lat, nu = g.n_used, ne = slot ? (n_slots >= 0 ? n_slots : l.n_res) : g.n_expert;
        cudaStream_t s = gp.s;
        part0(gp);
        k::moe_sort(gp.ids, T, nu, g.n_expert, gp.bounds, gp.stok, gp.srow, s, slot, nullptr, ne);
        if (ne == 0) {   // (no expert of the set here: the zeros, or nothing to add)
            if (!accumulate) k::moe_combine(gp.sy, gp.srow, gp.rw, T, nu, lat, gp.latout, s);
            return true;
        }
        std::vector<int> b((size_t) ne + 1);
        if (h_ids != nullptr && h_slot != nullptr && host_bounds()) {   // (moe_sort's counts and their scan, here)
            for (int i = 0; i < T * nu; ++i) {
                const int x = h_slot[h_ids[i]];
                if (x >= 0) ++b[(size_t) x + 1];
            }
            for (int e = 0; e < ne; ++e) b[(size_t) e + 1] += b[(size_t) e];
        } else {
            CK(cudaMemcpyAsync(b.data(), gp.bounds, sizeof(int) * (ne + 1), cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
        }
        int max_rows = 0;
        for (int e = 0; e < ne; ++e) max_rows = std::max(max_rows, b[(size_t) e + 1] - b[(size_t) e]);
        part(gp, "experts: sort", T);
        iq::SetArgs a0;
        a0.wbase = wbase ? wbase : l.experts;
        a0.stride = l.blob;
        a0.tr[0] = l.tr[0];
        a0.tr[1] = l.tr[1];
        a0.tr[2] = l.tr[2];
        a0.row0 = 0;   // (bounds, max_rows, n_exp: run's)
        a0.n_embd = lat;
        a0.n_ff = l.ffe;
        a0.limit = g.limit[(size_t) l.il];
        a0.xf = gp.lat;
        a0.xh = gp.lat16_cur;   // (HY4_LAT16: the same rows in F16 for the tensor-core tiles; the other kernels read xf)
        a0.idx = gp.stok;
        a0.ldx = lat;
        a0.h = gp.sh16;
        a0.ldo = l.ffe;
        a0.tg = l.tg;
        a0.td = l.td;
        a0.act = iq::kActSwiglu;
        auto run = [&](int e0, int e1) -> bool {   // (the slots e0 .. e1 - 1)
#if HY4_EXL3_GPU
            if (l.ex3) {
                int most = 0;
                for (int e = e0; e < e1; ++e) most = std::max(most, b[(size_t) e + 1] - b[(size_t) e]);
                if (exl3_sets(*l.ex3, a0.wbase + (size_t) e0 * a0.stride, a0.stride, e1 - e0, gp.bounds + e0, gp.stok, most,
                              a0.limit, gp.lat, gp.sh16, gp.sy, s))
                    return true;
                err = "layer " + std::to_string(l.il) + ": the EXL3 experts' sets did not run";
                return false;
            }
#endif
            iq::SetArgs a = a0;
            a.bounds = gp.bounds + e0;
            a.wbase = a0.wbase + (size_t) e0 * a0.stride;
            a.n_exp = e1 - e0;
            a.max_rows = 0;
            for (int e = e0; e < e1; ++e) a.max_rows = std::max(a.max_rows, b[(size_t) e + 1] - b[(size_t) e]);
            // the busy experts (HY4_FAT_ROWS=N: of N rows or more, default 256; 0 off; NVIDIA): decoded to FP16 once
            // and multiplied by cuBLAS - the tiles run at ~27 TFLOP/s whatever an expert's rows, the library's GEMM at
            // ~48 with 512 rows (a V100, Hy4's 1536 x 1536 experts: 32 experts of 512 rows 8.4 -> 5.8 ms, the same at 256,
            // slower below).  Their rows are left out of the tiles (skip_ge); the sums in another order
            std::vector<int> fat;
#if !defined(MAYA_USE_HIP)
            if (T > W && fat_rows() > 0 && (size_t) 3 * l.ffe * lat + (size_t) max_rows * (lat + 2 * l.ffe) <= gp.wband_n) {
                int rest = 0;
                for (int e = e0; e < e1; ++e) {
                    const int r = b[(size_t) e + 1] - b[(size_t) e];
                    if (r >= fat_rows()) fat.push_back(e - e0);
                    else rest = std::max(rest, r);
                }
                if (!fat.empty()) {
                    a.skip_ge = fat_rows();
                    a.max_rows = rest;
                }
            }
#endif
#if defined(MAYA_USE_HIP) && MAYA_HAS_WMMA
            if (a.max_rows > 0 && (l.tg == iq::kIQ3_XXS || l.tg == iq::kIQ4_XS) && gp.pf_tiles != nullptr) {
                const int bm = a.max_rows > 64 ? 128 : (a.max_rows > 32 ? 64 : 32);
                gp.h_pf_tiles.clear();
                for (int e = 0; e < a.n_exp; ++e) {   // (the slots from e0 on, as a's)
                    const int nr = b[(size_t) (e0 + e) + 1] - b[(size_t) (e0 + e)];
                    if (nr <= a.skip_le || (a.skip_ge > 0 && nr >= a.skip_ge)) continue;
                    const int nt = (nr + bm - 1) / bm;
                    for (int ti = 0; ti < nt; ++ti) gp.h_pf_tiles.push_back(((uint32_t) e << 16) | (uint32_t) ti);
                }
                if (!gp.h_pf_tiles.empty() && gp.h_pf_tiles.size() <= (size_t) (16 * Tc / 32 + 1024)) {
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
                if (!expert_fat(l, gp, a, e, b[(size_t) (e0 + e)], b[(size_t) (e0 + e) + 1] - b[(size_t) (e0 + e)], err)) return false;
            part(gp, "experts: busy ones as FP16 GEMMs", T);
            iq::SetArgs d = a;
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
            return true;
        };
        if (cuts == nullptr) {
            if (!run(0, ne)) return false;
        } else {
            for (size_t k = 0; k + 1 < cuts->size(); ++k) {
                CK(cudaStreamWaitEvent(s, cut_ev[k], 0));
                if (!run((*cuts)[k], (*cuts)[k + 1])) return false;
            }
        }
        part(gp, "experts: down sets", T);
        k::moe_combine(gp.sy, gp.srow, gp.rw, T, nu, lat, gp.latout, s, accumulate);
        part(gp, "experts: combine", T);
        return true;
    }

    // HY4_HOST_BOUNDS (on with NVIDIA; 0: off): a prompt chunk's rows an expert counted on the host from the routing it already has
    // for the CPU lane, not read back from the GPU's sort: that wait lasted until the sets queued before were done, and
    // the CPU lane's share of the layer (HY4_ROUTE_SPLIT) started after it.  The same integers: the same sets
    // (a streamed pass's map, copied out of pinned host memory, needs no wait here either: a layer's last pass leaves it
    //  as it is until the next layer's routes are in - an event later on the same stream - and the passes before it wait
    //  at their ends)
    static bool host_bounds() {
        static const bool on = nv_switch("HY4_HOST_BOUNDS");   // (AMD, Intel: not measured, off)
        return on;
    }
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

    static double dma_headroom() { return ram_headroom((double) ram_total(), std::getenv("HY4_RAM_HEADROOM_GB")); }
    static DmaRoom dma_room_now(double avail, double bytes) {
        const char* v = std::getenv("HY4_STREAM_DMA");
        return dma_room(avail, (double) ram_total(), bytes, dma_headroom(), v && std::atoi(v) != 0);
    }
    static std::string dma_no_room(DmaRoom why, double bytes, double avail) {
        char w[160], b[400];
        if (why == DmaRoom::half)
            std::snprintf(w, sizeof w, "more than half of the RAM's %.1f GB (HY4_STREAM_DMA=1: up to the headroom)",
                          (double) ram_total() / 1e9);
        else
            std::snprintf(w, sizeof w, "%.1f GB of RAM available, %.1f GB of it kept free (HY4_RAM_HEADROOM_GB)", avail / 1e9,
                          dma_headroom() / 1e9);
        std::snprintf(b, sizeof b, "INFO CPU lane: its experts' pages (%.1f GB) not registered for the GPUs' copies: %s - "
                      "copied through the pinned buffer", bytes / 1e9, w);
        return b;
    }
    // HY4_STREAM_DMA_MB=N (MB of 10^6 bytes): at most N of the CPU lane's experts' pages registered for the GPUs, 0: none.
    // Unset: all of them, of EXL3 experts at most 30% of the RAM (dma_auto_mb, set where the pages are asked for)
    using LaneLists = std::vector<std::pair<const Layer*, std::vector<int>>>;
    long long dma_mb = -1;   // (-1: unset)
    uint64_t dma_max() const { return (uint64_t) std::max(0ll, dma_mb) * 1000000; }
    bool dma_limit_read(std::string& err) {
        const char* v = std::getenv("HY4_STREAM_DMA_MB");
        if (!v || !*v) return true;
        char* end = nullptr;
        dma_mb = std::strtoll(v, &end, 10);
        if (*end == 0 && dma_mb >= 0 && dma_mb <= 1000000) return true;
        err = "HY4_STREAM_DMA_MB: a number of MB, 0 or more, not \"" + std::string(v) + "\"";
        return false;
    }
    // ... the experts of these lists that get their pages registered (dma_choose); have: the runs registered now
    LaneLists dma_pick(const LaneLists& out, const DmaRuns* have) const {
        std::vector<DmaCand> c;
        for (const auto& [l, cpu] : out) {
            const auto xp = pieces(*l);
            for (const int e : cpu) {
                DmaCand d;
                d.here = have != nullptr;
                for (int role = 0; role < 3; ++role) {
                    if (!l->ex3) d.cost += dma_cost(xp.bytes(role));
                    d.here = d.here && have->covers(xp.from((size_t) e, role), xp.bytes(role));
                }
                if (l->ex3) d.cost = dma_cost(l->ex3->bytes);   // (one run of bytes)
                const size_t k = (size_t) l->il * g.n_expert + (size_t) e;
                d.need = {(size_t) e < l->bounced.size() ? l->bounced[(size_t) e] : 0, k < hot.score.size() ? hot.score[k] : 0.0f};
                c.push_back(d);
            }
        }
        const std::vector<uint8_t> want = dma_choose(c, dma_max());
        LaneLists some;
        size_t i = 0;
        for (const auto& [l, cpu] : out) {
            std::vector<int> v;
            for (const int e : cpu)
                if (want[i++]) v.push_back(e);
            some.emplace_back(l, std::move(v));
        }
        return some;
    }
    // (HY4_STREAM_DMA) the page runs of these experts' matrices in the model's file, merged where they touch
    static std::vector<PageRun> page_runs(const std::vector<std::pair<const Layer*, std::vector<int>>>& on_cpu) {
        const uintptr_t pg = 4096;
        std::vector<PageRun> want;
        for (const auto& [l, cpu] : on_cpu) {
            const CpuExperts& cx = l->cex;
            if (l->ex3) {   // (an expert is one run, wherever it lies)
                for (const int e : cpu) {
                    const uintptr_t at = (uintptr_t) l->ex3->at[(size_t) e];
                    want.emplace_back(at & ~(pg - 1), (at + l->ex3->bytes + pg - 1) & ~(pg - 1));
                }
                continue;
            }
            if (cx.blobp || cx.step || cpu.empty()) continue;   // (the file's tensors only)
            for (int role = 0; role < 3; ++role) {
                const uint8_t* base = role == 0 ? cx.gate : role == 1 ? cx.up : cx.down;
                const size_t st = pieces(*l).bytes(role);
                if (!base || !st) continue;
                for (size_t i = 0; i < cpu.size();) {
                    size_t j = i;
                    while (j + 1 < cpu.size() && cpu[j + 1] == cpu[j] + 1) ++j;
                    const uintptr_t a = (uintptr_t) (base + (size_t) cpu[i] * st) & ~(pg - 1);
                    const uintptr_t b = ((uintptr_t) (base + (size_t) (cpu[j] + 1) * st) + pg - 1) & ~(pg - 1);
                    want.emplace_back(a, b);
                    i = j + 1;
                }
            }
        }
        return merge_runs(std::move(want));
    }
    // (HY4_STREAM_DMA, the placer thread) the CPU lane's experts' page runs - consecutive experts of a tensor in one run,
    // widened to whole pages, runs that touch merged - registered read-only for every GPU and published as they go.  Runs of
    // one tensor never share a page (an expert between them is ~600 KB); a run that will not register is left out.
    // Only where the RAM has the room for all of them (dma_room), looked at before the first run and again every
    // GB: where another program took the RAM meanwhile no more runs are registered
    void dma_register(const std::vector<std::pair<const Layer*, std::vector<int>>>& on_cpu) {
        const double t0 = now_s();
        const std::vector<PageRun> want = page_runs(on_cpu);
        if (G.empty() || want.empty()) return;
        const double all = (double) run_bytes(want);
        double gb = 0, next = 0;   // (registered so far; the next look at the RAM)
        cudaSetDevice(G[0].dev);
        std::vector<PageRun> ok;
        // (the runs registered so far are published every GB, not only once all are: a prompt sent meanwhile copies from
        //  them already.  Each time a new list of finished runs only, under dma_mu: a reader keeps the list it took)
        double shown = 0;
        auto publish = [&] {
            auto p = std::make_shared<DmaRuns>();
            p->r = ok;
            shown = gb;
            std::lock_guard<std::mutex> lk(dma_mu);
            dma_runs = std::move(p);
        };
        for (const auto& [a, b] : want) {
            if (placer_stop.load()) break;
            if (dma_mb > 0 && gb * 1e9 + (double) (b - a) > (double) dma_max()) continue;   // (never reached: dma_choose counts more)
            if (gb >= shown + 1.0) publish();
            if (gb * 1e9 >= next) {
                const double avail = (double) ram_available();
                const DmaRoom room = dma_room_now(avail, all);
                if (room != DmaRoom::fits) {
                    std::fprintf(stderr, "%s\n", dma_no_room(room, all - gb * 1e9, avail).c_str());
                    break;
                }
                next = gb * 1e9 + 1e9;
            }
            if (cudaHostRegister((void*) a, b - a, cudaHostRegisterPortable | cudaHostRegisterReadOnly) == cudaSuccess) {
                ok.emplace_back(a, b);
                gb += (double) (b - a) / 1e9;
            } else {
                (void) cudaGetLastError();
            }
        }
        if (ok.empty()) return;
        std::fprintf(stderr, "maya-hy4: CPU lane: %.1f GB of its experts' pages registered for the GPUs' copies in %.1f s "
                     "(%zu runs; HY4_STREAM_DMA=0: not)\n", gb, now_s() - t0, ok.size());
        publish();
    }
    // every stream that copies from registered pages (Gpu::quiet) has nothing left to do.  A copy is
    // only queued when its call returns, the GPU reads the pages later: pages released before that may be another
    // program's by then, and the GPU would read those without an error.  (A list nobody holds any more says nothing about
    // that)
    bool dma_quiet() {
        bool ok = true;
        for (Gpu& gp : G) ok = gp.quiet() && ok;
        return ok;
    }
    // HY4_STREAM_DMA_FOLLOW (on; 0: off): the registered runs brought to the experts that are outside VRAM now,
    // after HY4_HOT's swaps - without it one that left VRAM since the start goes through the pinned bounce for good.  From
    // idle() alone, on the engine's thread: no forward runs, none can start, and dma_quiet() waits for what a stopped one
    // left.  State against state, so a round that a request cut short is made good by the next one.  Released first, then
    // registered, never more than the start registered.  The experts that prompts copied through the bounce most come
    // first, then the ones the answers use most: a pause may be short, and a prompt streams some of them only.  A run the
    // driver does not register is left out.  An error in waiting for the copies or in releasing: no more following, what is
    // registered stays in use
    bool dma_stuck = false;
    std::set<PageRun> dma_refused;   // (runs the driver did not register: not tried again)
    uint64_t dma_limit = 0;   // (the bytes the start registered)
    static bool dma_follows() {
        static const bool on = nv_switch("HY4_STREAM_DMA_FOLLOW");   // (AMD, Intel: not measured, off)
        return on;
    }
    void dma_follow(const std::function<bool()>& waits) {
        if (!dma_follows() || !dma_want || dma_stuck || tp > 1 || !lane || G.empty()) return;
        if (placing.load() || pp_live.load()) return;   // (the start's registration goes on)
        const std::shared_ptr<const DmaRuns> have = dma_get();
        if (!have || (waits && waits())) return;
        const double t0 = now_s();
        if (dma_limit == 0) dma_limit = dma_mb > 0 ? std::min(dma_max(), run_bytes(have->r)) : run_bytes(have->r);
        std::vector<std::pair<const Layer*, std::vector<int>>> out;
        struct Tensor {
            uintptr_t at;
            size_t step;
            const Layer* l;
        };
        std::vector<Tensor> tensors;
        struct Run {   // (an EXL3 expert)
            uintptr_t at;
            size_t bytes;
            const Layer* l;
            int e;
        };
        std::vector<Run> runs_of;
        for (const Layer& l : lane_layers()) {
            const CpuExperts& cx = l.cex;
            if (!l.partial() || cx.blobp || cx.step) continue;
            std::vector<int> cpu;
            for (int e = 0; e < (int) l.slot_of.size(); ++e)
                if (l.on_lane(e)) cpu.push_back(e);
            if (l.ex3)
                for (const int e : cpu) runs_of.push_back({(uintptr_t) l.ex3->at[(size_t) e], l.ex3->bytes, &l, e});
            else for (const uint8_t* t : {cx.gate, cx.up, cx.down})
                tensors.push_back({(uintptr_t) t, t == cx.down ? cx.d_stride : cx.g_stride, &l});
            out.emplace_back(&l, std::move(cpu));
        }
        std::sort(tensors.begin(), tensors.end(), [](const Tensor& a, const Tensor& b) { return a.at < b.at; });
        std::sort(runs_of.begin(), runs_of.end(), [](const Run& a, const Run& b) { return a.at < b.at; });
        // (HY4_STREAM_DMA_MB: chosen first, then compared - a run that should give one expert back and take several would
        //  wait for room, and keep the pages of one that is in VRAM now)
        const std::vector<RunStep> steps = run_steps(have->r, page_runs(dma_mb > 0 ? dma_pick(out, have.get()) : out));
        if (steps.empty()) return;
        struct Todo {
            const RunStep* st;
            int64_t net;
            std::pair<int, float> need{0, 0.0f};   // (its experts that come: most copies through the bounce, score)
        };
        std::vector<Todo> room, gain;   // (the steps that take no more pages than they give, the others)
        // (the RAM short: what went into VRAM is released, nothing registered.  A step of more than kStep - whole tensors in
        //  one run, where nearly all experts are outside VRAM - would keep a request waiting: not done)
        const bool tight = dma_room_now((double) ram_available(), (double) dma_limit) != DmaRoom::fits;
        constexpr uint64_t kStep = 48 << 20;
        size_t n_long = 0;
        for (const RunStep& st : steps) {
            if (tight && !st.add.empty()) continue;
            if (st.release.empty() && std::all_of(st.add.begin(), st.add.end(), [&](const PageRun& r) { return dma_refused.count(r) != 0; }))
                continue;
            if (std::max(run_bytes(st.add), run_bytes(st.release)) > kStep) {
                ++n_long;
                continue;
            }
            Todo t{&st, st.net()};
            for (const PageRun& r : st.add) {
                auto need = [&](const Layer& l, size_t e) {
                    const size_t k = (size_t) l.il * g.n_expert + e;
                    t.need = std::max(t.need, std::make_pair(e < l.bounced.size() ? l.bounced[e] : 0,
                                                             k < hot.score.size() ? hot.score[k] : 0.0f));
                };
                for (auto x = std::lower_bound(runs_of.begin(), runs_of.end(), r.first, [](const Run& a, uintptr_t p) { return a.at < p; });
                     x != runs_of.end() && x->at + x->bytes <= r.second; ++x)
                    need(*x->l, (size_t) x->e);
                auto it = std::upper_bound(tensors.begin(), tensors.end(), r.first + 4095,
                                           [](uintptr_t p, const Tensor& x) { return p < x.at; });
                if (it == tensors.begin()) continue;
                const Tensor& x = *std::prev(it);
                const size_t e0 = r.first > x.at ? (r.first - x.at + 4095) / x.step : 0;
                for (size_t e = e0; e < (size_t) g.n_expert && x.at + e * x.step + 4096 < r.second; ++e) need(*x.l, e);
            }
            (t.net > 0 ? gain : room).push_back(t);
        }
        auto first = [](const Todo& a, const Todo& b) { return a.need != b.need ? a.need > b.need : a.net < b.net; };
        std::stable_sort(room.begin(), room.end(), first);
        std::stable_sort(gain.begin(), gain.end(), first);
        if (room.empty() && gain.empty()) return;
        if (!dma_quiet()) {
            dma_stuck = true;
            cudaSetDevice(G[0].dev);
            (void) cudaGetLastError();
            std::fprintf(stderr, "maya-hy4: HY4_STREAM_DMA_FOLLOW off: a GPU's copies did not end\n");
            return;
        }
        cudaSetDevice(G[0].dev);
        std::set<PageRun> reg(have->r.begin(), have->r.end());
        uint64_t total = run_bytes(have->r), moved = 0;
        size_t done = 0, n_rel = 0, n_add = 0;
        bool cut = false;
        double t_read = 0, t_rel = 0, t_add = 0, t_long = 0;
        for (size_t i = 0, j = 0; (i < room.size() || j < gain.size()) && !dma_stuck;) {
            if (waits && waits()) {
                cut = true;
                break;
            }
            const bool fits = j < gain.size() && (int64_t) total + gain[j].net <= (int64_t) dma_limit;
            if (!fits && i == room.size()) {   // (no room to be had for this one: the bounce)
                ++j;
                continue;
            }
            const Todo& t = fits && (i == room.size() || gain[j].need >= room[i].need) ? gain[j++] : room[i++];
            // (read on the lane's threads before: an expert that was in VRAM since the start may not be in memory, and
            //  the driver would read it from the disk a page at a time)
            const double a = now_s();
            for (const PageRun& r : t.st->add) {
                constexpr size_t kPart = 128 << 10;
                lane->parallel_for((int) ((r.second - r.first + kPart - 1) / kPart), [&](int part) {
                    volatile uint8_t sink = 0;
                    for (uintptr_t p = r.first + (size_t) part * kPart, e = std::min(r.second, p + kPart); p < e; p += 4096)
                        sink = sink ^ *(const uint8_t*) p;
                });
            }
            const double b = now_s();
            for (const PageRun& r : t.st->release) {
                if (cudaHostUnregister((void*) r.first) != cudaSuccess) {
                    dma_stuck = true;
                    break;
                }
                reg.erase(r);
                total -= r.second - r.first;
                ++n_rel;
            }
            const double c = now_s();
            for (const PageRun& r : t.st->add) {
                if (dma_stuck) break;
                if (dma_refused.count(r) != 0) continue;
                if (cudaHostRegister((void*) r.first, r.second - r.first,
                                     cudaHostRegisterPortable | cudaHostRegisterReadOnly) != cudaSuccess) {
                    (void) cudaGetLastError();   // (left out, as at the start: its experts go through the bounce)
                    dma_refused.insert(r);
                    continue;
                }
                reg.insert(r);
                total += r.second - r.first;
                moved += r.second - r.first;
                ++n_add;
            }
            const double d = now_s();
            t_read += b - a, t_rel += c - b, t_add += d - c, t_long = std::max(t_long, d - a);
            if (dma_stuck) break;
            ++done;
        }
        if (dma_stuck) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "maya-hy4: HY4_STREAM_DMA_FOLLOW off: the driver did not release a run of pages; the "
                                 "experts of that step, and the ones that leave VRAM from now on, go through the pinned buffer\n");
        }
        auto dr = std::make_shared<DmaRuns>();   // (always what IS registered, however the round ended)
        dr->r.assign(reg.begin(), reg.end());
        {
            std::lock_guard<std::mutex> lk(dma_mu);
            dma_runs = std::move(dr);
        }
        if (!cut)
            for (Layer& l : lane_layers()) l.bounced.clear();
        if (hot.log)
            std::fprintf(stderr, "maya-hy4: HY4_STREAM_DMA_FOLLOW: %zu of %zu steps%s%s, %zu too long, %zu runs refused; %zu runs released, %zu "
                         "registered (%.2f GB), %.2f of %.2f GB registered now; read %.1f, release %.1f, register %.1f, all "
                         "%.1f ms, the longest step %.1f ms\n", done, steps.size(), cut ? " (a request waits)" : "",
                         tight ? " (the RAM is short: released only)" : "", n_long, dma_refused.size(), n_rel, n_add, (double) moved / 1e9,
                         (double) total / 1e9, (double) dma_limit / 1e9, t_read * 1e3, t_rel * 1e3, t_add * 1e3,
                         (now_s() - t0) * 1e3, t_long * 1e3);
    }
    // (a pass's np experts u[0..np) into the staging slots dst, on stream cs: each expert whose three matrices lie in
    //  registered runs DMA'd from them, the rest copied into bounce's slots on the lane's threads (CPU ms into
    //  stream_ms) and DMA'd from there.  The caller keeps bounce until the copies are done.
    //  A caller with a stream other than the Gpu's s, os and cs: add it to Gpu::quiet, HY4_STREAM_DMA_FOLLOW releases pages)
    bool stage_pass(Layer& l, const int* u, int np, uint8_t* bounce, uint8_t* dst, cudaStream_t cs, const DmaRuns* dr,
                    std::string& err) {
        const auto xp = pieces(l);
        std::vector<int> via;   // (the slots through the bounce)
        via.reserve((size_t) np);
        int direct = 0;
        for (int i = 0; i < np; ++i) {
            const int e = u[i];
            bool in = dr != nullptr;
            for (int role = 0; in && role < 3; ++role) in = dr->covers(xp.from((size_t) e, role), xp.bytes(role));
            if (!in) {
                via.push_back(i);
                continue;
            }
            for (int role = 0; role < 3; ++role)
                CK(cudaMemcpyAsync(dst + (size_t) i * l.blob + xp.to(role), xp.from((size_t) e, role), xp.bytes(role),
                                     cudaMemcpyHostToDevice, cs));
            ++direct;
        }
        sst().streamed_dma += direct;
        if (dr != nullptr && dma_follows() && !via.empty()) {
            l.bounced.resize((size_t) g.n_expert, 0);
            for (int i : via) ++l.bounced[(size_t) u[i]];
        }
        if (via.empty()) return true;
        const double tc = now_s();
        {
            std::unique_lock<std::mutex> lk(pp_lane_mu, std::defer_lock);
            if (pp_live.load(std::memory_order_relaxed)) lk.lock();   // (HY4_PP: the two stages share the lane)
            lane->parallel_for((int) via.size() * 3, [&](int it) {
                const int i = via[(size_t) (it / 3)];
                xp.put((size_t) u[i], it % 3, bounce + (size_t) i * l.blob);
            });
        }
        sst().stream_ms += (now_s() - tc) * 1e3;
        if ((int) via.size() == np) {   // (all of it: one copy, as before)
            CK(cudaMemcpyAsync(dst, bounce, (size_t) np * l.blob, cudaMemcpyHostToDevice, cs));
            return true;
        }
        for (int i : via)
            CK(cudaMemcpyAsync(dst + (size_t) i * l.blob, bounce + (size_t) i * l.blob, l.blob, cudaMemcpyHostToDevice, cs));
        return true;
    }

    // A prompt chunk's experts that are not in VRAM, streamed: the ones the chunk uses, in passes of kStage, each pass
    // copied from the model's file into the pinned bounce (the CPU lane's threads) and on to the GPU's staging slots in
    // one copy, its sets run there and added to latout
    // (share: tensor parallel with the CPU lane, this member's share of the experts no member holds, from its own copy
    //  of the routing, through its own pinned bounce on a few threads of its own: the members stream side by side)
    // (pick: only the lane's experts it marks - HY4_ROUTE_SPLIT's GPU side; defer: the last pass not waited for - the
    //  CPU lane's side runs meanwhile, the next layer's wait for its routes comes after these copies on the stream)
    bool experts_streamed(Layer& l, Gpu& gp, int T, std::string& err, bool share = false,
                          const std::vector<char>* pick = nullptr, bool defer = false) {
        const int nu = g.n_used, ne = g.n_expert;
        cudaStream_t s = gp.s;
        StageHost& S = shost();   // (HY4_PP: the calling stage's host buffers)
        const bool own_ids = share && l.tpm > 0;   // (member 0 has the routing in h_ids: its lane's copy)
        int* ids = own_ids ? gp.hs_ids : S.h_ids;
        uint8_t* bounce = share ? gp.hs_stage : S.h_stage;
        int* pmap_h = share ? gp.hs_pmap : S.h_pmap;
        if (own_ids) {
            CK(cudaMemcpyAsync(ids, gp.ids, sizeof(int) * T * nu, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
        } else {
            count_routes(l.il, T);
        }
        std::vector<char> used((size_t) ne, 0);
        for (int i = 0; i < T * nu; ++i)
            if ((share ? l.stream_e[(size_t) ids[i]] != 0 : l.on_lane(ids[i])) && (!pick || (*pick)[(size_t) ids[i]]))
                used[(size_t) ids[i]] = 1;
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
        if (!share && stream_pipe() && u.size() > (size_t) sc / 2) return streamed_pipe(l, gp, T, u, err);
        const std::shared_ptr<const DmaRuns> dr = share ? nullptr : dma_get();
        std::vector<int> cuts;   // (HY4_STREAM_OVERLAP's parts of a pass; empty: one)
        for (size_t p0 = 0; p0 < u.size(); p0 += (size_t) sc) {
            const int np = (int) std::min(u.size() - p0, (size_t) sc);
            cuts.clear();
            if (share && tp_ps_on && l.ps_mem) {
                std::vector<PinnedCopyRun> runs;
                if (!coalesce_pinned_runs(u.data() + p0, np, l.ps_of.data(), l.ps_m, stage_base, runs)) {
                    err = "HY4_TP_PSTREAM: missing expert in pinned pool at layer " + std::to_string(l.il);
                    return false;
                }
                for (const PinnedCopyRun& r : runs) {
                    CK(cudaMemcpyAsync(gp.stage + (size_t) r.dst_slot * l.blob,
                                       l.ps_mem + (size_t) r.src_slot * l.blob,
                                       (size_t) r.count * l.blob, cudaMemcpyHostToDevice, s));
                }
                if (l.tpm == 0 && !tp_ps_reported) {
                    std::fprintf(stderr, "HY4_TP_PSTREAM: direct DMA %d experts in %zu coalesced runs at layer %d\n",
                                 np, runs.size(), l.il);
                    tp_ps_reported = true;
                }
            } else if (share) {   // (the lane's pool is one caller's: a member's own threads)
                const double tc = now_s();
                auto copy = [&](int it) {
                    const int i = it / 3, e = u[p0 + (size_t) i];
                    pieces(l).put((size_t) e, it % 3, bounce + (size_t) i * l.blob);
                };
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
                if (!own_ids) sst().stream_ms += (now_s() - tc) * 1e3;
                CK(cudaMemcpyAsync(gp.stage + (size_t) stage_base * l.blob, bounce, (size_t) np * l.blob, cudaMemcpyHostToDevice, s));
            } else if (stream_overlap() && np >= 2 * kCutMin && tp <= 1) {   // (tp: a member's view of its GPU - no streams of its own)
                // (HY4_STREAM_OVERLAP: the pass's copies in parts on the copies' stream, each part's sets once it is in -
                //  the bus and the sets overlap; the sets and sums as one pass's)
                if (gp.os == nullptr) {
                    CK(cudaStreamCreateWithFlags(&gp.os, cudaStreamNonBlocking));
                    CK(cudaEventCreateWithFlags(&gp.os_free, cudaEventDisableTiming));
                    for (cudaEvent_t& e : gp.os_cut) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                }
                // (HY4_STREAM_PARTS: 2 over a fast link, the copies straight from the file's pages - they are in about when
                //  the sets in VRAM are done, and a launch of 12 experts costs most of one of 32)
                const int nc = std::min(stream_parts() > 0 ? stream_parts()
                                        : dr && two_layer() && gp.h2d_gbs >= kFastLink ? 2 : Gpu::kCuts,
                                        np / kCutMin);
                cuts.assign(1, 0);
                for (int k = 1; k <= nc; ++k) cuts.push_back((int) ((int64_t) np * k / nc));
                // (the slots: the last streamed pass's sets done - its event, recorded right after them; without it, or
                //  at a window's first streamed layer: everything queued so far, this layer's sets in VRAM too)
                if (!(stream_early() && fx.mode == 0 && (p0 > 0 || (gp.os_il >= 0 && gp.os_il < l.il))))
                    CK(cudaEventRecord(gp.os_free, s));
                CK(cudaStreamWaitEvent(gp.os, gp.os_free, 0));
                for (int k = 0; k < nc; ++k) {
                    const int c0 = cuts[(size_t) k], c1 = cuts[(size_t) k + 1];
                    if (!stage_pass(l, u.data() + p0 + c0, c1 - c0, bounce + (size_t) c0 * l.blob,
                                    gp.stage + (size_t) c0 * l.blob, gp.os, dr.get(), err))
                        return false;
                    CK(cudaEventRecord(gp.os_cut[k], gp.os));
                }
            } else {
                if (!stage_pass(l, u.data() + p0, np, bounce, gp.stage, s, dr.get(), err)) return false;
            }
            stage_slots_for_copy(pmap_h, ne, u.data() + p0, np, stage_base);
            CK(cudaMemcpyAsync(gp.pmap, pmap_h, sizeof(int) * ne, cudaMemcpyHostToDevice, s));
            if (!experts_sets(l, gp, T, err, gp.pmap, gp.stage, stage_base + np, true, cuts.empty() ? nullptr : &cuts, gp.os_cut,
                              share ? nullptr : ids, pmap_h))
                return false;
            if (gp.os != nullptr && !share) {
                CK(cudaEventRecord(gp.os_free, s));
                gp.os_il = l.il;
            }
            if (!(defer && p0 + (size_t) sc >= u.size()))
                CK(cudaStreamSynchronize(s));   // (the bounce and the map are the next pass's)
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

    // HY4_ROUTE_THREE (on; 0: off, 1: on, 2: and each layer's split on stderr; with HY4_ROUTE_SPLIT): a prompt's last chunk on the second
    // GPU of a layer split - the only one of a prompt of one chunk -, where the first GPU has nothing left to read: it takes
    // the experts outside VRAM that the most of the chunk's tokens use (their weights over its own link, the rows and the
    // routes from the host), the second GPU's link the next ones, the CPU lane the rest, all at once (three_split: rates and
    // fixed factors, the routes - no clock).  Its sum is added to the lane's on the host and goes up with it in one copy.
    // The split does not ask whether the pages are registered (stage_pass: the bounce then), nor whether HY4_PP pipelines
    struct Three {
        int* map = nullptr;      // (pinned: each expert's slot on the first GPU)
        float* sum = nullptr;    // (pinned: its sum)
        cudaEvent_t clear = nullptr, rows = nullptr, in = nullptr;   // (its buffers free, the rows there, the sum here)
        bool on = false;         // (queued and not waited for yet)
        bool made = false, no = false;   // (all of it there; not to be had: two ways then)
    } three;
    static int route_three() {
        static const int m = nv_level("HY4_ROUTE_THREE", 1, 2);
        return m;   // (AMD, Intel: not measured, off)
    }
    // (the head on the first GPU: HY4_PP's other thread runs the head of the chunk before there, beside this chunk - then
    //  only a prompt of one chunk, pipelined or not, so that HY4_PP=0 splits the same)
    bool three_turn(const Layer& l, const Gpu& gp, int T) const {
        if (route_three() <= 0 || T <= W || tp > 1 || l.tpm >= 0 || !imgs.empty() || spill() || !two_layer()) return false;
        const int first = L[0].gpu;
        if (l.gpu == first || gp.at + T != span_b || (head_gpu == first && gp.at != span_a)) return false;
        const Gpu& gx = G[(size_t) first];
        return gx.stage != nullptr && gx.pmap != nullptr && l.blob <= stage_blob && route.str_us[(size_t) first] > 0;
    }
    // its events, its pinned memory and the first GPU's copy stream, made once.  Not to be had: said once, the prompts split
    // two ways as without it
    bool three_ready() {
        if (three.made || three.no) return three.made;
        Gpu& gx = G[(size_t) L[0].gpu];
        const maya::core::OnDevice on_first(gx.dev);
        auto event = [](cudaEvent_t& e) { return e != nullptr || cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
        bool ok = event(three.clear) && event(three.rows) && event(three.in) &&
                  cudaMallocHost(&three.map, sizeof(int) * g.n_expert) == cudaSuccess &&
                  cudaMallocHost(&three.sum, sizeof(float) * Tc * g.n_lat) == cudaSuccess;
        ok = ok && event(gx.os_free);
        for (cudaEvent_t& e : gx.os_cut) ok = ok && event(e);
        // (the stream last: experts_streamed makes these events only where there is no stream yet)
        ok = ok && (gx.os != nullptr || cudaStreamCreateWithFlags(&gx.os, cudaStreamNonBlocking) == cudaSuccess);
        three.made = ok, three.no = !ok;
        if (!ok) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "maya-hy4: HY4_ROUTE_THREE off: its buffers could not be made\n");
        }
        return ok;
    }
    // the first GPU's experts u: all of it queued, nothing waited for.  slot: the bounce's first one that the second GPU's
    // pass does not use.  The host's rows, routes and weights are read where they lie: the next layer's are copied there
    // only after this layer's sum went up, and a failed layer waits too (three_settle)
    bool three_start(Layer& l, int T, const std::vector<int>& u, int slot, std::string& err) {
        const int nu = g.n_used, ne = g.n_expert, lat = g.n_lat, np = (int) u.size();
        StageHost& S = shost();
        Gpu& gx = G[(size_t) L[0].gpu];
        const maya::core::OnDevice on_first(gx.dev);
        for (int e = 0; e < ne; ++e) three.map[e] = -1;
        for (int i = 0; i < np; ++i) three.map[u[(size_t) i]] = i;
        three.on = true;
        // (what the first GPU has queued may read these buffers.  One set of events and one sum for all layers: each layer
        //  waits for three.in before the next one comes here)
        CK(cudaEventRecord(three.clear, gx.s));
        CK(cudaStreamWaitEvent(gx.os, three.clear, 0));
        CK(cudaMemcpyAsync(gx.ids, S.h_ids, sizeof(int) * T * nu, cudaMemcpyHostToDevice, gx.os));
        CK(cudaMemcpyAsync(gx.rw, S.h_w, sizeof(float) * T * nu, cudaMemcpyHostToDevice, gx.os));
        CK(cudaMemcpyAsync(gx.pmap, three.map, sizeof(int) * ne, cudaMemcpyHostToDevice, gx.os));
        CK(cudaMemcpyAsync(gx.lat, S.h_lat, sizeof(float) * T * lat, cudaMemcpyHostToDevice, gx.os));
        CK(cudaEventRecord(three.rows, gx.os));
        const std::shared_ptr<const DmaRuns> dr = dma_get();
        std::vector<int> cuts(1, 0);   // (HY4_STREAM_PARTS' two over a fast link)
        const int nc = np >= 2 * kCutMin ? 2 : 1;
        for (int k = 1; k <= nc; ++k) cuts.push_back(np * k / nc);
        for (int k = 0; k < nc; ++k) {
            const int c0 = cuts[(size_t) k], c1 = cuts[(size_t) k + 1];
            if (!stage_pass(l, u.data() + c0, c1 - c0, S.h_stage + (size_t) (slot + c0) * l.blob, gx.stage + (size_t) c0 * l.blob,
                            gx.os, dr.get(), err))
                return false;
            CK(cudaEventRecord(gx.os_cut[k], gx.os));
        }
        CK(cudaStreamWaitEvent(gx.s, three.rows, 0));
        gx.lat16_cur = nullptr;
        if (lat16_on) {
            k::to_f16(gx.lat, lat, T, lat, gx.xh16, lat, gx.s);
            gx.lat16_cur = gx.xh16;
        }
        const bool ok = experts_sets(l, gx, T, err, gx.pmap, gx.stage, np, false, &cuts, gx.os_cut, S.h_ids, three.map);
        gx.lat16_cur = nullptr;
        if (!ok) return false;
        CK(cudaEventRecord(gx.os_free, gx.s));   // (its slots free again, as after a streamed pass of its own)
        gx.os_il = l.il;
        CK(cudaMemcpyAsync(three.sum, gx.latout, sizeof(float) * T * lat, cudaMemcpyDeviceToHost, gx.s));
        CK(cudaEventRecord(three.in, gx.s));
        sst().streamed += np;
        return true;
    }
    // the first GPU's sum waited for and added to the lane's (out), on the lane's threads
    bool three_add(int T, float* out, std::string& err) {
        CK(cudaEventSynchronize(three.in));
        three.on = false;
        const size_t lat = (size_t) g.n_lat;
        constexpr int kRows = 32;
        std::unique_lock<std::mutex> lk(pp_lane_mu, std::defer_lock);
        if (pp_live.load(std::memory_order_relaxed)) lk.lock();   // (HY4_PP: the two stages share the lane)
        lane->parallel_for((T + kRows - 1) / kRows, [&](int it) {
            const size_t a = (size_t) it * kRows * lat, b = (size_t) std::min(T, (it + 1) * kRows) * lat;
            for (size_t i = a; i < b; ++i) out[i] += three.sum[i];
        });
        return true;
    }
    // (a layer that failed in between: the first GPU still reads the host's rows and pages, the next request writes there)
    void three_settle() {
        if (!three.on) return;
        three.on = false;
        Gpu& gx = G[(size_t) L[0].gpu];
        const maya::core::OnDevice on_first(gx.dev);
        if (gx.os) (void) cudaStreamSynchronize(gx.os);
        (void) cudaStreamSynchronize(gx.s);
    }
    struct ThreeSettle {
        Impl& m;
        ~ThreeSettle() { m.three_settle(); }
    };

    // experts_streamed in two halves of kStage / 2 slots, in flight together (HY4_STREAM_PIPE=1; off by default: one pass at a time,
    // as before): the lane's threads copy pass i + 1 from the model's file into its half of the pinned bounce while
    // pass i crosses the bus on the copies' own stream, and its sets run on the layer's stream while pass i + 1
    // crosses.  A half's bounce is filled again once its copy is done (ev_in), its staging slots once its sets are
    // (ev_used).  The same passes' sets, the same sums (each expert's rows in one pass either way: its slot is all
    // that differs).  One pass at a time a V100 streamed at ~4 GB/s, the copies, the bus and the sets one after another.
    // HY4_ROUTE_SPLIT (on; 0: off): with the prompt route's measured rates, a layer's experts outside VRAM split between
    // the CPU lane - the ones the fewest of the chunk's tokens use - and the GPU's streaming, both at once, the share
    // that evens their times; off: the whole layer one side or the other, as before.  A GPU on a narrow link gains most
    // (two RTX 3090s: the x4 card's streaming took 4.4 s of an 8K prompt's 8.9 s while the CPU waited)
    bool route_split() const {
        static const bool on = nv_switch("HY4_ROUTE_SPLIT");   // (AMD, Intel: not measured, off)
        return on;
    }
    // HY4_STREAM_OVERLAP (on; 0: off; NVIDIA): a streamed pass's copies go in parts on a stream of their own, each
    // part's sets on the layer's stream once its copies are in - the bus and the GPU's sets overlap, where one pass
    // copied all, then ran all.  The same sets and sums (each expert's rows are summed alone, the combine runs once
    // over the pass): the answers do not change
    static constexpr int kCutMin = 12;   // (experts a part at least)
    // HY4_STREAM_PARTS (with HY4_STREAM_OVERLAP): the parts of a pass, 1 to 8; unset or 0: 8, and on a layer split of two
    // GPUs (one GPU: not measured) 2 over a link of kFastLink GB/s or more (measured at the load).  Each expert's rows are summed alone: the answers do not change
    static constexpr double kFastLink = 15.0;
    static int stream_parts() {
        static const int n = std::getenv("HY4_STREAM_PARTS") ? std::max(0, std::min(Gpu::kCuts, std::atoi(std::getenv("HY4_STREAM_PARTS")))) : 0;
        return n;
    }
    // HY4_STREAM_EARLY (on with NVIDIA; 0: off; with HY4_STREAM_OVERLAP): a layer's streamed copies start once the layer before has
    // used its staging slots, beside this layer's sets in VRAM, not after them.  The same sets in the same order
    bool stream_early() const {
        static const bool on = nv_switch("HY4_STREAM_EARLY");   // (AMD, Intel: not measured, off)
        return on;
    }
    bool stream_overlap() const {
        static const bool on = nv_switch("HY4_STREAM_OVERLAP");   // (AMD, Intel: not measured, off)
        return on;
    }
    bool stream_pipe() const {
        static const bool on = [] { const char* v = std::getenv("HY4_STREAM_PIPE"); return v && std::atoi(v) != 0; }();
        return on;
    }
    bool streamed_pipe(Layer& l, Gpu& gp, int T, const std::vector<int>& u, std::string& err) {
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
        const std::shared_ptr<const DmaRuns> dr = dma_get();
        const int npass = (int) ((u.size() + half - 1) / half);
        auto fill = [&](int p) -> bool {   // (pass p's experts into its half of the bounce, on the lane's threads)
            const int b = p & 1;
            const size_t p0 = (size_t) p * half;
            const int np = (int) std::min(u.size() - p0, (size_t) half);
            uint8_t* bounce = S.h_stage + (size_t) b * half * l.blob;
            CK(cudaStreamWaitEvent(gp.cs, gp.ev_used[b], 0));   // (its slots: the sets two passes back done)
            if (!stage_pass(l, u.data() + p0, np, bounce, gp.stage + (size_t) b * half * l.blob, gp.cs, dr.get(), err))
                return false;
            CK(cudaEventRecord(gp.ev_in[b], gp.cs));
            return true;
        };
        CK(cudaEventSynchronize(gp.ev_in[0]));
        if (!fill(0)) return false;
        for (int p = 0; p < npass; ++p) {
            const int b = p & 1;
            const size_t p0 = (size_t) p * half;
            const int np = (int) std::min(u.size() - p0, (size_t) half);
            if (p + 1 < npass) {
                CK(cudaEventSynchronize(gp.ev_in[b ^ 1]));   // (that half's bounce: its last copy done)
                if (!fill(p + 1)) return false;
            }
            int* ph = b ? S.h_pmap2 : S.h_pmap;
            int* pd = b ? gp.pmap2 : gp.pmap;
            for (int e = 0; e < ne; ++e) ph[e] = -1;
            for (int i = 0; i < np; ++i) ph[u[p0 + (size_t) i]] = i;
            CK(cudaStreamWaitEvent(s, gp.ev_in[b], 0));
            CK(cudaMemcpyAsync(pd, ph, sizeof(int) * ne, cudaMemcpyHostToDevice, s));
            if (!experts_sets(l, gp, T, err, pd, gp.stage + (size_t) b * half * l.blob, np, true)) return false;
            CK(cudaEventRecord(gp.ev_used[b], s));
            sst().streamed += np;
        }
        // (the bounce's halves and the host maps are the next call's: their copies done)
        CK(cudaEventSynchronize(gp.ev_in[0]));
        CK(cudaEventSynchronize(gp.ev_in[1]));
        CK(cudaStreamSynchronize(s));
        return true;
    }

    // A trunk layer's FFN half: the pre-mix, the norm, ffn_core, the post-mix
    bool ffn(Layer& l, Gpu& gp, int T, std::string& err, int tpm = -1, unsigned v = 0) {
        const int E = g.n_embd;
        cudaStream_t s = gp.s;
        const bool ff8 = ffn_forks(l, gp, T) || ffn_partial_forks(l, gp, T);
        const bool xf_pre = k::hc_pre(gp.x, T, g.hc, E, l.hcf_fn, l.hcf_scale, l.hcf_base, g.eps, g.hc_eps, g.hc_mag, gp.xf,
                                      gp.post, s, l.ffn_norm, g.eps, hc_el(),
                                      q8o(q8f(T), gp.xq, gp.xd, ff8 ? gp.xq4 : nullptr, ff8 ? gp.xd4 : nullptr),
                                      gp.late.y != nullptr ? &gp.late : nullptr, tpm < 0);
        gp.late = {};
        dbg("ffn_norm", l.il, gp, gp.xf, T, E);
        if (inject) ref_cmp("ffn_norm", l.il, gp, gp.xf, (size_t) T * E, T);
        if (!ffn_core(l, gp, T, err, v, xf_pre)) return false;   // (tensor parallel: its sum is ffn_core's)
        if (ffn_next(l) && post_waits(gp, T, tpm)) gp.late = {gp.y, l.post_ffn, g.eps};
        else k::hc_post_norm(gp.x, T, g.hc, E, gp.y, gp.post, l.post_ffn, g.eps, s, dump || inject ? gp.cur : nullptr);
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
                const bool hd_pre = k::swiglu(gp.gu, gp.gu + (size_t) T * sf0, sf0, T, sf0, gp.hd, sf0, gp.s4,
                                              q8o(l.sh_down.k == sf0, gp.xq4, gp.xd4));
                ok = ok && mm(gi, l.sh_down, gp.hd, sf0, T, gp.cur, E, 1.0f, hd_pre);
                CK(cudaEventRecord(gp.evj, gp.s4));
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
            if (t_rows_router) t_rows_router_hit = cudaEventRecord(t_rows_router, s) == cudaSuccess;   // (HY4_ROWS_TIMES)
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
            // (tensor parallel: a member hands the helpers the routing - member il % N, so the copy goes round them)
            const bool hand = l.tpm >= 0 && !hel.empty() && l.tpm == (hand_rot ? l.il % tp : 0);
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
                k::pack3(gp.lat, (size_t) T * lat, gp.ids, (size_t) T * 16, gp.rw, (size_t) T * 16, rt, s);
                if (gp.s2 && !hand_inline) {   // (copied out on the side stream: member 0's own work goes on meanwhile)
                    CK(cudaEventRecord(gp.ev2, s));
                    k::submit(s);   // (AMD under Windows: the side stream's publish waits for this on the GPU)
                    CK(cudaStreamWaitEvent(gp.s2, gp.ev2, 0));
                    k::publish(rt, trt, (size_t) T * (lat + 32), gp.cnt2, tfr, v, gp.s2);
                } else {
                    k::publish(rt, trt, (size_t) T * (lat + 32), gp.cnt2, tfr, v, s);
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
                // (HY4_ROUTE_PUB; publish3 writes 4 words at a time)
                const bool pub = S.h_pub != nullptr && T <= W && !fxl && ev_poll_s > 0.0 && T * nu % 4 == 0 && T * lat % 4 == 0;
                if (pub) {
                    k::publish3(gp.ids, (size_t) T * nu, gp.rw, (size_t) T * nu, gp.lat, (size_t) T * lat, S.h_ids, S.h_w,
                                S.h_lat, S.h_pub, ++S.pub_v, s);
                } else {
                    CK(cudaMemcpyAsync(S.h_ids, gp.ids, sizeof(int) * T * nu, cudaMemcpyDeviceToHost, s));
                    CK(cudaMemcpyAsync(S.h_w, gp.rw, sizeof(float) * T * nu, cudaMemcpyDeviceToHost, s));
                    CK(cudaMemcpyAsync(S.h_lat, gp.lat, sizeof(float) * T * lat, cudaMemcpyDeviceToHost, s));
                    if (fxl) CK(cudaMemcpyAsync(h_who, gp.fxs.who, sizeof(int) * T * nu, cudaMemcpyDeviceToHost, s));
                }
                CK(cudaEventRecord(gp.ev, s));   // (pub: for the wait past the polled time)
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
                if (T <= W && t_pp_stage == 0 && eg_lz.next < eg_lz.n) eg_pump(eg_lz.next + 1);   // (a lookup while the GPU works)
                const double tw = now_s();
                // (a token's copies are there within a millisecond or two: polled that long - a thread that sleeps on
                //  the event comes back late on some hosts, and the lane's threads wait for it - then, a prompt
                //  chunk's long wait, asleep on the event.  HY4_EV_POLL_US: the polled time, 0 = asleep at once)
                if (pub) {
                    const auto here = [&] { return *(volatile const unsigned*) S.h_pub == S.pub_v; };
                    while (!here())
                        if (now_s() - tw > ev_poll_s) {   // (late: asleep on the event, which is after the flag, or its error)
                            CK(cudaEventSynchronize(gp.ev));
                            if (here()) break;
                            err = "HY4_ROUTE_PUB: a layer's routes did not arrive";
                            return false;
                        }
                    std::atomic_thread_fence(std::memory_order_acquire);
                }
                for (cudaError_t q; !pub;) {
                    if (ev_poll_s <= 0.0 || (q = cudaEventQuery(gp.ev)) == cudaErrorNotReady) {
                        if (ev_poll_s > 0.0 && now_s() - tw < ev_poll_s) continue;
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
            ThreeSettle settle{*this};   // (HY4_ROUTE_THREE: whatever way this layer ends)
            bool mixed = false;   // (HY4_ROUTE_SPLIT: some of the lane's experts streamed, the rest on the lane)
            const bool share = l.tpm >= 0 && !l.stream_e.empty() && T >= kTpStream;
            if (T > W) {
                // (HY4_LAT16: the latent rows in F16 once for every set of the layer - VRAM's and the streamed passes')
                gp.lat16_cur = nullptr;
                if (gp.lat16 != nullptr && l.tpm < 0) {
                    if (!(hs_l && T >= 256 && (l.tg == iq::kIQ3_XXS || l.tg == iq::kIQ4_XS)))
                        k::to_f16(gp.lat, lat, T, lat, gp.lat16, lat, s);
                    gp.lat16_cur = gp.lat16;
                } else if (lat16_on && !hs_on && l.tpm < 0) {
                    k::to_f16(gp.lat, lat, T, lat, gp.xh16, lat, s);
                    gp.lat16_cur = gp.xh16;
                }
                if (!(hs_l && l.n_res == 0))
                    ok = ok && experts_sets(l, gp, T, err, slot, nullptr, -1, false, nullptr, nullptr,
                                            lane_on && !ps_use && l.tpm < 0 ? S.h_ids : nullptr, l.slot_of.data());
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
                    ok = ok && experts_streamed(l, gp, T, err, true);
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
                        stream = route.str_us[gi] > 0 && mb * route.str_us[gi] < (double) n_ent * route.lane_us;
                        if (route.str_us[gi] > 0 && route_split() && n_u > 1) {
                            // (HY4_ROUTE_SPLIT: the experts with the fewest of the chunk's tokens on the CPU lane, the
                            //  rest streamed beside it - the k that evens the two sides' times by the measured rates)
                            std::vector<int> cnt((size_t) g.n_expert, 0);
                            for (int i = 0; i < T * nu; ++i)
                                if (used[(size_t) S.h_ids[i]]) ++cnt[(size_t) S.h_ids[i]];
                            std::vector<std::pair<int, int>> by;
                            by.reserve((size_t) n_u);
                            for (int e = 0; e < g.n_expert; ++e)
                                if (used[(size_t) e]) by.emplace_back(cnt[(size_t) e], e);
                            std::sort(by.begin(), by.end());
                            const double s1 = (double) l.blob * 1e-6 * route.str_us[gi];
                            // (HY4_PP: the two stages share the lane - its rate counted at half for each.  Two RTX
                            //  3090s, an 8K prompt: 1076-1088 tok/s against 1011-1024 at the full rate, and 1067-1071
                            //  with the split on the slower link's stage alone.  Counted so on every layer split of two
                            //  GPUs - HY4_PP or not, pipelined or the serial loop's chunks -, so a prompt splits the same
                            //  either way: HY4_PP's tokens stay the serial loop's)
                            //  (HY4_LANE_FULL: the full rate where the other stage has no chunk to read - lane_alone)
                            const double lane_us = route.lane_us * (two_layer() && !lane_alone(l, gp.at, T) ? 2.0 : 1.0);
                            double cpu = 0, best = s1 * n_u;
                            int k = 0;
                            for (int i = 0; i < n_u; ++i) {
                                cpu += by[(size_t) i].first * lane_us;
                                const double t = std::max(cpu, s1 * (n_u - i - 1));
                                if (t < best) best = t, k = i + 1;
                            }
                            ThreeSplit t3;
                            if (three_turn(l, gp, T) && three_ready())   // (HY4_ROUTE_THREE)
                                t3 = three_split(by, (double) l.blob, T, sizeof(float) * (double) lat, l.n_res,
                                                 {route.lane_us, route.str_us[(size_t) L[0].gpu], route.str_us[gi]},
                                                 2 * kCutMin, tp_stage_cap());   // (HY4_STREAM_OVERLAP=0 keeps the split, and so the answers)
                            if (t3.first > 0) {
                                S.split_cpu.assign((size_t) g.n_expert, 0);
                                S.split_gpu.assign((size_t) g.n_expert, 0);
                                std::vector<int> u;
                                for (int i = 0; i < n_u; ++i) {
                                    const int e = by[(size_t) i].second;
                                    if (i < t3.lane) S.split_cpu[(size_t) e] = 1;
                                    else if (i < t3.lane + t3.own) S.split_gpu[(size_t) e] = 1;
                                    else u.push_back(e);
                                }
                                std::sort(u.begin(), u.end());
                                if (route_three() > 1)
                                    std::fprintf(stderr, "maya-hy4: HY4_ROUTE_THREE: layer %d, %d rows: experts %d first GPU, %d own "
                                                 "link, %d lane; expected ends %.1f, %.1f, %.1f ms\n", l.il, T, t3.first, t3.own,
                                                 t3.lane, t3.first_us * 1e-3, t3.own_us * 1e-3, t3.lane_us * 1e-3);
                                ok = ok && three_start(l, T, u, t3.own, err);
                                ok = ok && experts_streamed(l, gp, T, err, false, &S.split_gpu, true);
                                streamed = mixed = true;
                                stream = false;
                            } else if (k == n_u) {
                                stream = false;
                            } else if (k > 0) {
                                S.split_cpu.assign((size_t) g.n_expert, 0);
                                S.split_gpu = used;
                                for (int i = 0; i < k; ++i) {
                                    S.split_cpu[(size_t) by[(size_t) i].second] = 1;
                                    S.split_gpu[(size_t) by[(size_t) i].second] = 0;
                                }
                                ok = ok && experts_streamed(l, gp, T, err, false, &S.split_gpu, true);
                                streamed = mixed = true;
                                stream = false;
                            } else {
                                stream = true;
                            }
                        }
                    } else {
                        bool timed = false;
                        const int side = route_turn(l, timed);
                        stream = side == 1;
                        if (timed && n_ent > 0) S.route_side = side, S.route_amount = side ? mb : (double) n_ent;
                    }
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
                                        l.tpm >= 0 && model_sum && !lane_on ? &lat_pre : nullptr, forked);
            }
            if (lane_on && (!streamed || mixed)) {   // (the GPU's experts run meanwhile)
                k::submit(s);   // (AMD under Windows: they would sit in the queue until the next wait - after the lane's)
                if (!mixed) count_routes(l.il, T);   // (mixed: counted by experts_streamed)
                if (hot.rec || S.pend) hot_count(l, T);   // (HY4_HOT: a token window of a forward)
                S.lane_entries.clear();
                for (int t = 0; t < T; ++t)
                    for (int j = 0; j < nu; ++j) {
                        const int e = S.h_ids[t * nu + j];
                        if (fxl ? h_who[t * nu + j] != 0 : l.on_lane(e) && (!mixed || S.split_cpu[(size_t) e]))
                            S.lane_entries.push_back({t, e, S.h_w[t * nu + j]});
                    }
                if (!three.on && tp_ffn0_skip_zero_miss(tp_ffn0_fast, S.lane_entries.empty())) {
                    if (T > W && S.route_side == 0) route_add(l, 0, 0.0, 0.0);
                    S.route_side = -1;
                    q4x_trial();
                } else {
                    const bool none = lane_no_sum && T <= W && !three.on && S.lane_entries.empty();
                    const double tc = now_s();
                    if (!none) {
                        std::unique_lock<std::mutex> lk(pp_lane_mu, std::defer_lock);
                        if (pp_live.load(std::memory_order_relaxed)) lk.lock();   // (HY4_PP: the two stages share the lane)
                        if (l.ex3) cpu_experts(*lane, l.cx3, S.lane_entries, S.h_lat, T, S.h_cpu);
                        else cpu_experts(*lane, l.cex, S.lane_entries, S.h_lat, T, S.h_cpu);
                    }
                    const double ms = (now_s() - tc) * 1e3;
                    if (three.on && (!ok || !three_add(T, S.h_cpu, err))) return false;
                    sst().cpu_ms += ms;
                    if (prof) prof_acc[T > W ? " lane: the CPU's experts (prompt)" : " lane: the CPU's experts (token)"] += ms * 1e-3;
                    if (T > W && S.route_side == 0) route_add(l, 0, ms * 1e-3, S.route_amount);   // (the route's turns)
                    S.route_side = -1;
                    sst().cpu_experts += (int64_t) S.lane_entries.size();
                    q4x_trial();
                    if (!none && route_pub && T <= W) {
                        k::add(gp.latout, S.h_cpu, (size_t) T * lat, s);
                    } else if (!none) {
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
                if (pforked) CK(cudaStreamWaitEvent(s, gp.evf2, 0));
                // (the token path, q8f: the shared expert's part goes out added to the routed one's - the sum that
                //  comes back replaces gp.y, so the add needs no launch of its own)
                const bool plus = f8 && !check_tp;
                if (!plus) k::add(gp.y, gp.cur, (size_t) T * E, s);
                mark(l.tpm, gp, l.il, 4);
                if (ok) all_reduce(l.tpm, gp, gp.y, (size_t) T * E, v, true, &l, 2, T, plus ? gp.cur : nullptr);
                mark(l.tpm, gp, l.il, 5);
                if (!ok) err = "layer " + std::to_string(l.il) + ": an FFN kernel did not take its shapes";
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
                if (!ok) err = "layer " + std::to_string(l.il) + ": an FFN kernel did not take its shapes";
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
        if (!ok) err = "layer " + std::to_string(l.il) + ": an FFN kernel did not take its shapes";
        return ok;
    }

    // the Engram rows of the window's tokens for module e -> h_eg's part e; valid -> h_valid
    void engram_gather(int e, int T, int64_t p0) {
        for (int t = 0; t < T; ++t) engram_row(e, t, p0);
    }
    // an earlier token of an n-gram in the map (-1: the pad).  A picture's token has no n-gram of its own, but it is
    // itself in those of the two tokens behind the picture, as in the model's reference (hash_ngrams)
    int64_t eg_past(int tk) const {
        if (tk >= 0 && tk == vis_tok) return (int64_t) vis_tok_map;
        return tk < 0 || tk >= pk.eg.vocab ? -1 : (int64_t) pk.eg.token_map[(size_t) tk];
    }
    // ... a token's (t of the window at p0): its n-grams' hashed rows of the table - a random page each, so a window's
    // are looked up on several threads (eg_crew)
    void engram_row(int e, int t, int64_t p0) { engram_row(e, t, p0, eg_wslot); }
    // (win: the window's ids from p0 on, where `tokens` does not hold them yet - RowsKept)
    void engram_row(int e, int t, int64_t p0, int set, const int* win = nullptr) {
        engram_look(e, t, p0 + t, eg_sets[set], [&](int64_t q) { return win && q >= p0 ? win[q - p0] : tokens[(size_t) q]; });
    }
    // The Engram rows of Rows (hy4_rows.hpp: segments of rows of several requests, each at a place and a position), row t
    // of them into row t of set rows_eg(r.slot).  Each segment is read behind its own place's tokens: an n-gram
    // never reaches into the rows of the request in front of it.  Once a window, on stage 0's thread, before that stage
    // lets it go: the other stage looks nothing up.  Both stages' eg_slot is the set's number
    void engram_window(const Rows& r) {
        const EgSet& to = eg_sets[rows_eg(r.slot)];
        const bool ask = eg_willneed_on() && eg_table != nullptr;
        for (int pass = ask ? 0 : 1; pass < 2; ++pass)   // (every page asked for, then the rows)
            for (int i = 0; i < r.n; ++i) {
                const RowSeg& s = r.seg[i];
                const int* const ids = r.ids + s.first;
                const std::vector<int>& seq = chat_tokens(s.place);
                const auto tok_at = [&](int64_t q) { return q >= s.pos ? ids[q - s.pos] : seq[(size_t) q]; };
                for (int e = 0; e < pk.eg.modules; ++e)
                    for (int t = 0; t < s.rows; ++t)
                        if (pass == 0) engram_ask(e, s.pos + t, tok_at);
                        else engram_look(e, s.first + t, s.pos + t, to, tok_at);
            }
    }
    // module e's rows for the token at position p into row t of a set; tok_at(q): the sequence's token at q <= p
    template <typename F> void engram_look(int e, int t, int64_t p, const EgSet& to, F&& tok_at) {
        const Engram& eg = pk.eg;
        const int n = eg.ngram, cols = eg.cols(), hd = eg.head_dim;
        const uint64_t* mult = eg.mult.data() + (size_t) e * n;
        const uint64_t* primes = eg.primes.data() + (size_t) e * cols;
        const uint64_t* offs = eg.offsets.data() + (size_t) e * cols;
        uint8_t* const dst = to.row(e, t, cols, hd);
        auto cid = [&](int t) -> int64_t {
            return t < 0 || t >= eg.vocab ? -1 : (int64_t) eg.token_map[(size_t) t];
        };
        {
            uint64_t toks[8];
            const int64_t c0 = cid(tok_at(p));
            const bool dead = c0 < 0;
            toks[0] = (uint64_t) (dead ? eg.pad : c0);
            for (int sft = 1; sft < n; ++sft) {
                const int64_t c = p - sft < 0 ? -1 : eg_past(tok_at(p - sft));
                toks[sft] = (uint64_t) (c < 0 ? eg.pad : c);
            }
            uint64_t rolling = toks[0] * mult[0];
            for (int oo = 1; oo < n; ++oo) {
                rolling ^= toks[oo] * mult[oo];
                for (int h = 0; h < eg.heads; ++h) {
                    const int col = (oo - 1) * eg.heads + h;
                    const uint64_t row = rolling % primes[col] + offs[col];
                    std::memcpy(dst + (size_t) col * hd, eg_table + row * (uint64_t) hd, (size_t) hd);
                    float sc = 1.0f;
                    if (eg_scale != nullptr) {
                        uint16_t sb;
                        std::memcpy(&sb, eg_scale + row * 2, 2);
                        bf16_to_f32(&sb, 1, &sc);
                        to.scales(e, t, cols)[col] = sc;
                    }
                    if (eg_dump != nullptr) {   // (int64 module, position, column, row; float scale; the row's bytes)
                        std::lock_guard<std::mutex> lk(eg_dump_mu);
                        const int64_t rec[4] = {e, p, col, (int64_t) row};
                        std::fwrite(rec, 8, 4, eg_dump);
                        std::fwrite(&sc, 4, 1, eg_dump);
                        std::fwrite(eg_table + row * (uint64_t) hd, 1, (size_t) hd, eg_dump);
                    }
                }
            }
            if (e == 0) to.valid[t] = dead ? 0.0f : 1.0f;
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
    // (module e's rows of token t of the window at p0: their pages asked for)
    void engram_willneed_one(int e, int t, int64_t p0, const int* win = nullptr) {
        engram_ask(e, p0 + t, [&](int64_t q) { return win && q >= p0 ? win[q - p0] : tokens[(size_t) q]; });
    }
    template <typename F> void engram_ask(int e, int64_t p, F&& tok_at) {
#if !defined(_WIN32)
        const Engram& eg = pk.eg;
        const int n = eg.ngram, hd = eg.head_dim;
        auto cid = [&](int tk) -> int64_t {
            return tk < 0 || tk >= eg.vocab ? -1 : (int64_t) eg.token_map[(size_t) tk];
        };
        const uint64_t* mult = eg.mult.data() + (size_t) e * n;
        const uint64_t* primes = eg.primes.data() + (size_t) e * eg.cols();
        const uint64_t* offs = eg.offsets.data() + (size_t) e * eg.cols();
        uint64_t toks[8];
        const int64_t c0 = cid(tok_at(p));
        toks[0] = (uint64_t) (c0 < 0 ? eg.pad : c0);
        for (int sft = 1; sft < n; ++sft) {
            const int64_t c = p - sft < 0 ? -1 : eg_past(tok_at(p - sft));
            toks[sft] = (uint64_t) (c < 0 ? eg.pad : c);
        }
        uint64_t rolling = toks[0] * mult[0];
        for (int oo = 1; oo < n; ++oo) {
            rolling ^= toks[oo] * mult[oo];
            for (int h = 0; h < eg.heads; ++h) {
                const int col = (oo - 1) * eg.heads + h;
                const uint64_t row = rolling % primes[col] + offs[col];
                const uintptr_t a = (uintptr_t) (eg_table + row * (uint64_t) hd), b = a & ~(uintptr_t) 4095;
                (void) madvise((void*) b, (a - b) + (size_t) hd, MADV_WILLNEED);
            }
        }
#else
        (void) e, (void) p, (void) tok_at;
#endif
    }
    void engram_willneed(int T, int64_t p0) {
        if (!eg_willneed_on() || eg_table == nullptr) return;
        for (int e = 0; e < pk.eg.modules; ++e)
            for (int t = 0; t < T; ++t) engram_willneed_one(e, t, p0);
    }
    std::unique_ptr<Crew> eg_crew;   // (the Engram lookups' threads)
    // HY4_EG_PIPE (on with NVIDIA, 0: off): a prompt chunk's Engram rows looked up beside the GPUs' layers by a thread of their own
    // (it drives eg_crew), module by module, each Engram layer waiting for its module's rows alone - and a pipelined
    // forward's chunks one after another, each as soon as both stages have read the rows its set held (the chunk two
    // before).  Before, every GPU waited while the lookups of all modules ran in front of each chunk.  The same rows
    // into the same places: the same bits.  Not while the prompt route's rates are measured (the lookups' threads
    // would count into the CPU lane's)
    // (a read's tokens of its own, from position `first` on: the lookups' threads read them while stage 0 may take another
    //  request's window, whose chat_bind exchanges `tokens`.  ids null: `tokens`, nobody is bound meanwhile)
    struct EgOwn {
        std::shared_ptr<const std::vector<int>> ids;
        int64_t first = 0;
    };
    struct EgJob {
        int T;
        int64_t p0;
        int set;
        EgOwn own{};
    };
    // ... for the n tokens ids at pos of the request at `place`, the n-grams' tokens in front with them.  Stage 0's thread,
    // once a read: its chunks' jobs share it
    EgOwn eg_own(int place, const int* ids, int n, int64_t pos) const {
        const std::vector<int>& seq = chat_tokens(place);
        const int64_t first = std::max<int64_t>(0, pos - (pk.eg.ngram - 1));
        auto v = std::make_shared<std::vector<int>>(seq.begin() + (long) first, seq.begin() + (long) pos);
        v->insert(v->end(), ids, ids + n);
        return EgOwn{std::move(v), first};
    }
    struct EgPipe {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        int64_t ready[2] = {0, 0};   // (a set's: its chunk's number << 8 | the modules looked up)
        int64_t seq = 0, seq0 = 0;   // (chunk numbers given out so far; the running forward's first)
        bool live = false, stop = false;
        double s = 0;                // (the lookups' time)
    } egp;
    bool eg_pipe_ok(int T) const {
        static const bool on = nv_switch("HY4_EG_PIPE") && !std::getenv("HY4_EG_SERIAL");   // (AMD, Intel: not measured, off)
        return on && tp <= 1 && T > W && pk.eg.modules > 0 && pk.eg.modules < 256 && eg_table != nullptr && !dump &&
               !inject && eg_dump == nullptr && !(route.any && route.mode == 0);
    }
    // (modules [e0, e1) of a chunk on the lookup threads: their pages asked for, then each module's rows - done(e) after)
    template <typename F> void engram_chunk(const EgJob& j, int e0, int e1, F&& done) {
        const std::vector<int>& seq = j.own.ids ? *j.own.ids : tokens;
        const auto tok_at = [&seq, a = j.own.ids ? j.own.first : 0](int64_t q) { return seq[(size_t) (q - a)]; };
        if (!eg_crew) eg_crew = std::make_unique<Crew>(8);
        const int nt = eg_crew->size();
        if (eg_willneed_on()) {
            eg_crew->start([&](int w) {
                for (int i = w; i < (e1 - e0) * j.T; i += nt) engram_ask(e0 + i / j.T, j.p0 + i % j.T, tok_at);
            });
            eg_crew->wait();
        }
        for (int e = e0; e < e1; ++e) {
            eg_crew->start([&](int w) {
                for (int t = w; t < j.T; t += nt) engram_look(e, t, j.p0 + t, eg_sets[j.set], tok_at);
            });
            eg_crew->wait();
            done(e);
        }
    }
    // (the lookups of a forward's chunks begun; pipelined: HY4_PP's, set k & 1 for chunk k)
    void eg_pipe_begin(std::vector<EgJob> jobs, bool pipelined) {
        rk.p0 = -1;   // (RowsKept: its Engram rows are written over)
        eg_pipe_end();
        egp.seq0 = egp.seq + 1;
        egp.seq += (int64_t) jobs.size();
        egp.stop = false;
        egp.live = true;
        egp.s = 0;
        egp.th = std::thread([this, jobs = std::move(jobs), pipelined, q0 = egp.seq0] {
            unpin_this_thread();
            for (size_t k = 0; k < jobs.size(); ++k) {
                if (pipelined && k >= 2) {   // (the set's rows read by both stages' GPUs)
                    bool ok;
                    {
                        std::unique_lock<std::mutex> lk(pp.mu);
                        pp.cv.wait(lk, [&] {
                            return (pp.ready >= (int) k - 2 && pp.egq >= (int) k - 2) || pp.stop_at <= (int) k || pp.fail ||
                                   pp.quit;
                        });
                        ok = !pp.fail && !pp.quit;
                        if (ok && pp.stop_at <= (int) k) return;   // (Model::watch's stop: chunk k is not read, nobody waits)
                    }
                    ok = ok && cudaEventSynchronize(pp.ev_eg[k & 1]) == cudaSuccess &&
                         cudaEventSynchronize(pp.ev_s0[k & 1]) == cudaSuccess;
                    if (!ok) {
                        {
                            std::lock_guard<std::mutex> lk(egp.mu);
                            egp.stop = true;
                        }
                        egp.cv.notify_all();
                        return;
                    }
                }
                const EgJob& j = jobs[k];
                const double t0 = now_s();
                auto done = [&](int e) {
                    {
                        std::lock_guard<std::mutex> lk(egp.mu);
                        egp.ready[j.set] = ((q0 + (int64_t) k) << 8) | (int64_t) (e + 1);
                    }
                    egp.cv.notify_all();
                };
                engram_chunk(j, 0, 1, done);   // (the first module's alone: layer 1 waits for it)
                if (pk.eg.modules > 1) engram_chunk(j, 1, pk.eg.modules, done);
                egp.s += now_s() - t0;
            }
        });
    }
    // (module e's rows of chunk number q in its set; false: the forward stops)
    bool eg_pipe_wait(int set, int64_t q, int e) {
        std::unique_lock<std::mutex> lk(egp.mu);
        const int64_t want = (q << 8) | (int64_t) (e + 1);
        egp.cv.wait(lk, [&] { return egp.ready[set] >= want || egp.stop; });
        return egp.ready[set] >= want;
    }
    void eg_pipe_end() {
        if (egp.th.joinable()) egp.th.join();
        if (!egp.live) return;
        egp.live = false;
        sh[0].eg_want = sh[1].eg_want = 0;
        eg_last_s = egp.s;
        st.engram_ms += egp.s * 1e3;
    }
    // A token window's Engram rows with tensor parallel: looked up on a thread of their own while the members queue
    // their layers - a row is a random page of the table, a page fault at its first touch (the table is not mapped in
    // ahead: HY4_EG_POPULATE), about a millisecond a window that would hold up every GPU - module by module, each
    // member waiting at an Engram layer for that module's rows alone (the first: layer 1's, a token's 16 rows).
    // eg_ready: (window << 8) | the modules looked up so far.  HY4_EG_ASYNC=0: before the window, in line
    const bool eg_async = !(std::getenv("HY4_EG_ASYNC") && std::atoi(std::getenv("HY4_EG_ASYNC")) == 0);
    const bool eg_layers = nv_switch("HY4_EG_ASYNC");   // (one GPU and the layer split: EgLazy)
    std::unique_ptr<Crew> eg_bg;
    std::atomic<unsigned> eg_ready{0}, eg_win{0};
    bool eg_wait = false;
    // A token window's Engram rows on one GPU or the layer split: looked up while the host would wait for a layer's
    // routes (ffn_core), a row of a module a layer, in the modules' order - and what a layer still lacks at the layer
    // (engram).  Before the window they held up its first layer, 0.8-1.2 ms.  This thread alone, the same rows.
    // HY4_EG_ASYNC=0: before the window
    struct EgLazy {
        int T = 0, next = 0, n = 0;   // (the window's rows; the lookups done and all: module next / T, row next % T)
        int64_t p0 = 0;
        bool kept = false, layer = false;   // (HY4_ROWS_AHEAD: RowsKept says what is missing; a call of engram's own)
        int ask = 0;                        // (... the page requests made)
    } eg_lz;
    // HY4_ROWS_AHEAD (on with one or two NVIDIA GPUs, 0: off, 1: on with any number): the host rows of a
    // token window - the embeddings in h_x, the Engram rows in h_eg - by what is there already.  The DFly2 drafter's
    // picks come one at a time and the host waits for each: meanwhile it makes the rows of the pick before (rows_wait),
    // and the window that follows makes only those still missing - the token's own are there from HY4_AHEAD's start.
    // Good for the same ids at the same position after the same n-gram's tokens; every other window starts anew, and
    // whatever else writes h_x or h_eg sets p0 = -1.  The same rows in the same places: the same bits
    struct RowsKept {
        int64_t p0 = -1;          // (the first row's position; -1: nothing kept)
        int n = 0;
        int ids[W] = {};
        int before[8] = {};       // (the tokens in front: an n-gram reaches over them)
        bool emb[W] = {};
        uint64_t asked[W] = {}, done[W] = {};   // (a bit a module: its pages asked for, its rows looked up)
    } rk;
    // (the default: on with one GPU and the layer split of two, more GPUs not measured)
    const bool rows_two = nv_switch("HY4_ROWS_AHEAD"), rows_more = nv_switch("HY4_ROWS_AHEAD", false);
    bool rows_on() const {
        return (G.size() <= 2 ? rows_two : rows_more) && eg_layers && !hs_on && tp <= 1 && eg_wslot == 0 &&
               pk.eg.modules > 0 && pk.eg.modules <= 64 && pk.eg.ngram <= 8 && imgs.empty() && !dump && !inject &&
               eg_dump == nullptr;
    }
    int rows_before(int64_t p, int i) const { return p - 1 - i < 0 ? -1 : tokens[(size_t) (p - 1 - i)]; }
    // the kept rows become those of the window ids [T] at p0: the ones that fit stay
    void rows_fit(const int* ids, int T, int64_t p0) {
        bool same = rk.p0 == p0;
        for (int i = 0; same && i < pk.eg.ngram - 1; ++i) same = rk.before[i] == rows_before(p0, i);
        int t = 0;
        while (same && t < T && t < rk.n && rk.ids[t] == ids[t]) ++t;
        rk.p0 = p0;
        for (int i = 0; i < pk.eg.ngram - 1; ++i) rk.before[i] = rows_before(p0, i);
        for (rk.n = T; t < T; ++t) {
            rk.ids[t] = ids[t];
            rk.emb[t] = false;
            rk.asked[t] = rk.done[t] = 0;
        }
    }
    void rows_emb(int t) {
        if (rk.emb[t]) return;
        tok_row(tok_type, tok_embd + (size_t) rk.ids[t] * tok_ld, g.n_embd, h_x + (size_t) t * g.n_embd);
        rk.emb[t] = true;
    }
    void rows_ask(int e, int t) {
        if ((rk.asked[t] | rk.done[t]) >> e & 1) return;
        if (eg_willneed_on() && eg_table != nullptr) engram_willneed_one(e, t, rk.p0, rk.ids);
        rk.asked[t] |= (uint64_t) 1 << e;
    }
    void rows_look(int e, int t) {
        if (rk.done[t] >> e & 1) return;
        engram_row(e, t, rk.p0, 0, rk.ids);
        rk.done[t] |= (uint64_t) 1 << e;
    }
    // While the GPU of stream s computes the drafter's next pick: the rows of the picks so far (d, after tok at pos).
    // Back as soon as that pick is there - a row not made is the window's to make
    void rows_wait(int tok, int64_t pos, const std::vector<int>& d, cudaStream_t s) {
        if (!rows_on()) return;
        int ids[W];
        const int T = std::min(W, 1 + (int) d.size());
        ids[0] = tok;
        for (int t = 1; t < T; ++t) ids[t] = d[(size_t) t - 1];
        rows_fit(ids, T, pos);
        const double te = now_s();
        const auto more = [&] { return cudaStreamQuery(s) == cudaErrorNotReady; };
        bool go = true;
        for (int t = 0; go && t < T; ++t) {
            rows_emb(t);
            for (int e = 0; go && e < pk.eg.modules; ++e) rows_ask(e, t), go = more();
        }
        for (int t = 0; go && t < T; ++t)
            for (int e = 0; go && e < pk.eg.modules; ++e) rows_look(e, t), go = more();
        st.engram_ms += (now_s() - te) * 1e3;
    }
    void eg_pump(int upto) {
        if (t_pp_stage != 0 || eg_lz.next >= upto) return;   // (stage 1 of a chat's window: eg_lz is another chat's)
        const double te = now_s();
        if (eg_lz.kept) {
            // (a call from ffn_core, one more than before: one thing that is missing - the other modules' pages asked
            //  for first, then the rows; a layer's call: all of its module's and those before it)
            const int T = eg_lz.T;
            bool one = upto == eg_lz.next + 1 && !eg_lz.layer;
            for (; one && eg_lz.ask < eg_lz.n; ++eg_lz.ask) {
                const int e = eg_lz.ask / T, t = eg_lz.ask % T;
                if ((rk.asked[t] | rk.done[t]) >> e & 1) continue;
                rows_ask(e, t);
                one = false;
                upto = eg_lz.next;
            }
            for (int i = eg_lz.next; eg_lz.layer && i < upto; ++i) rows_ask(i / T, i % T);   // (side by side)
            while (one && upto < eg_lz.n && (rk.done[(upto - 1) % T] >> ((upto - 1) / T) & 1)) ++upto;
            for (; eg_lz.next < upto; ++eg_lz.next) rows_look(eg_lz.next / T, eg_lz.next % T);
        } else {
            for (; eg_lz.next < upto; ++eg_lz.next) engram_row(eg_lz.next / eg_lz.T, eg_lz.next % eg_lz.T, eg_lz.p0);
        }
        const double d = now_s() - te;
        eg_last_s += d;
        st.engram_ms += d * 1e3;
    }

    // (r0: the rows' start in the window - a staggered half)
    bool engram(Layer& l, Gpu& gp, int T, std::string& err, int r0 = 0) {
        const Engram& eg = pk.eg;
        const int cols = eg.cols(), hd = eg.head_dim, E = g.n_embd;
        cudaStream_t s = gp.s;
        if (eg_wait) {   // (a token window's rows of this module: from the lookup thread - window_tp)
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
        if (shost().eg_want > 0 && !eg_pipe_wait(shost().eg_slot, shost().eg_want, l.eg)) {   // (HY4_EG_PIPE)
            err = "stopped";
            return false;
        }
        if (T <= W && t_pp_stage == 0 && eg_lz.n > 0) {   // (its rows looked up, those not yet; stage 1's: all there)
            eg_lz.layer = true;
            eg_pump((l.eg + 1) * eg_lz.T);
            eg_lz.layer = false;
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
        // (the set the calling stage's window has its rows in: hy4_eg_sets.hpp)
        const EgSet& eh = eg_sets[shost().eg_slot];
        CK(cudaMemcpyAsync(gp.eg_rows, eh.row(l.eg, r0, cols, hd), (size_t) T * cols * hd,
                           cudaMemcpyHostToDevice, se));
        CK(cudaMemcpyAsync(gp.eg_valid, eh.valid + r0, sizeof(float) * T, cudaMemcpyHostToDevice, se));
        const float eps = eg_eps;
        if (eg_scale != nullptr)
            CK(cudaMemcpyAsync(gp.eg_sc, eh.scales(l.eg, r0, cols), sizeof(float) * T * cols,
                               cudaMemcpyHostToDevice, se));
        k::engram_rows(gp.eg_rows, gp.eg_valid, T, cols, hd, l.eg_lookup, eps, gp.eg_r, se, eg_scale ? gp.eg_sc : nullptr);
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
        const int step = ta();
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
        const size_t step = (size_t) ta();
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
            const int last_row = i == 0 ? (int) ((rows.size() - 1) % (size_t) Tc) : 0;   // (the first step's last row)
            CK(cudaMemcpyAsync(mtp_hin, mtp_out + (size_t) last_row * g.n_embd, rb, cudaMemcpyDeviceToDevice, hg.s));
        }
        if (k::errors()) {
            err = "a kernel failed (above)";
            return false;
        }
        return true;
    }

    // ------------------------------------------------------------ the DFly2 drafter
    // A trunk layer's picks kept for the drafter (slot i; gp.keys / gp.knk hold the window's): a token window's rows, a
    // prompt chunk's last row
    // (a window of several requests: the T rows from `first` on are chat's, at p0; -1: the bound one's.  The layers the
    //  drafter reads are on the head's GPU, else it is not loaded, and never in HY4_PP's first stage, else that is off: this
    //  is the thread that also binds stage 1's chats, so none is exchanged between snap_of and the writes)
    bool dfly_snap(int i, Gpu& gp, int T, int64_t p0, std::string& err, int chat = -1, int first = 0) {
        const size_t maxk = (size_t) g.ix_top_k + g.ix_kpool;
        const SnapRef to = snap_of(chat);
        int *sk = to.snap + (size_t) i * W * maxk, *sn = to.nk + (size_t) i * W;
        const int last = T <= W ? 0 : T - 1, nr = T <= W ? T : 1, r0 = first + last;
        CK(cudaMemcpyAsync(sk, gp.keys + (size_t) r0 * maxk, sizeof(int) * nr * maxk, cudaMemcpyDeviceToDevice, gp.s));
        CK(cudaMemcpyAsync(sn, gp.knk + r0, sizeof(int) * nr, cudaMemcpyDeviceToDevice, gp.s));
        to.p0 = p0 + last;
        to.T = nr;
        return true;
    }
    bool dfly_load(std::string& err) {
        VPart vpart(kVDrafter);
        if (kv_res() > 0) {   // (its layers read the trunk's cache rows in VRAM, not a streamed layer's ring or host rows)
            info.push_back("INFO the DFly2 drafter is off with KV streaming (it reads the trunk's cache rows in VRAM "
                           "only): decoding without drafts");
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
        df.n_def = std::max(1, std::min(W - 1, (int) pk.num("dfly_tokens", 5)));
        df.ff = (int) pk.num("dfly_ff");
        df.tgt = pk.ints("dfly_targets");
        if (df.n < 1) {
            err = "--dfly2: this pack has no DFly2 drafter (the drafter's file - a GGUF of general.type drafter - beside "
                  "the model's, then tools/hy4/pack_gguf.py again)";
            return false;
        }
        const size_t sff = (size_t) (hg.sFF ? hg.sFF : g.n_ff);
        const size_t qk = std::max({(size_t) hg.sH * vm, sff, (size_t) hg.sH * KL, (size_t) g.q_lora, (size_t) E});
        if ((int) df.tgt.size() != df.n || df.H < 1 || df.H > hg.sH || df.mask < 0 || df.mask >= g.n_vocab ||
            df.ff < 256 || df.ff % 256 || (size_t) df.ff > qk || (size_t) 2 * E > qk) {
            err = "--dfly2: a drafter geometry maya-hy4 does not run (the pack's dfly_* lines)";
            return false;
        }
        // (a layout the drafter does not run in yet: no drafts, said so - the model itself is unchanged)
        std::string why;
        if (tp > 1) why = "tensor parallel";
        for (int i = 0; i < df.n; ++i) {
            const int il = df.tgt[(size_t) i];
            if (il < 0 || il >= g.n_layer || !L[(size_t) il].ix || L[(size_t) il].ring != 0 || df.slot(il) != i) {
                err = "--dfly2: the drafter reads layer " + std::to_string(il) + ", which is no indexed layer of this model";
                return false;
            }
            if (why.empty() && L[(size_t) il].gpu != head_gpu)
                why = "layer " + std::to_string(il) + " on GPU " + std::to_string(G[(size_t) L[(size_t) il].gpu].dev) +
                      ", the head on GPU " + std::to_string(hg.dev);
        }
        if (!why.empty()) {
            info.push_back("INFO the DFly2 drafter runs with the layers it reads (" + pk.str("dfly_targets") +
                           ") and the head on one GPU, without tensor parallel (here: " + why +
                           "): decoding without drafts");
            return true;
        }
        const std::string top = "model.dfly_layers.";
        t_round_bf16 = true;   // (a BF16 drafter: its matrices rounded to Q8_0, as the MTP block's)
        struct Unround {
            ~Unround() { t_round_bf16 = false; }
        } unround;
        df.L.resize((size_t) df.n);
        for (int i = 0; i < df.n; ++i) {
            Layer& l = df.L[(size_t) i];
            const std::string p = top + std::to_string(i) + ".", a = p + "self_attn.";
            l.il = g.n_layer + 1 + i;
            l.gpu = head_gpu;
            l.H = df.H;
            l.ext = l.dense = true;
            l.base = L[(size_t) df.tgt[(size_t) i]].base;   // (its trunk layer's RoPE: its rows sit in that cache)
            l.kv = L[(size_t) df.tgt[(size_t) i]].kv;
            l.ring = 0;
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
            const bool bf = type == kBF16;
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
                if (!iq::mv_supported(m->type)) {
                    err = p + ": a matrix type the drafter's kernels do not take (ggml's block types, or BF16)";
                    return false;
                }
        }
        if (!f32(hg, top + "mtp_fusion.enorm.weight", df.enorm, err, E) ||
            !f32(hg, top + "mtp_fusion.hnorm.weight", df.hnorm, err, E) ||
            !f32(hg, top + "mtp_fusion.gate", df.fgate, err, E) ||
            !f32(hg, top + "final_norm.weight", df.fin_norm, err, E) ||
            !f32(hg, top + "hidden_correction.hidden_norm.weight", df.c_hnorm, err, E) ||
            !f32(hg, top + "hidden_correction.embed_norm.weight", df.c_enorm, err, E) ||
            !mat(hg, top + "mtp_fusion.eh_proj.weight", df.eh_proj, err, 2 * E, E) ||
            !mat(hg, top + "hidden_correction.gate_proj.weight", df.c_gate, err, 2 * E) ||
            !mat(hg, top + "hidden_correction.up_proj.weight", df.c_up, err, 2 * E, df.c_gate.n) ||
            !mat(hg, top + "hidden_correction.down_proj.weight", df.c_down, err, df.c_gate.n, E))
            return false;
        const int ci = df.c_gate.n;
        if (ci % 32 || (size_t) ci > qk || !iq::mv_supported(df.eh_proj.type) || !iq::mv_supported(df.c_gate.type) ||
            !iq::mv_supported(df.c_up.type) || !iq::mv_supported(df.c_down.type)) {
            err = "--dfly2: the drafter's fusion / correction matrices are not ones maya-hy4 runs";
            return false;
        }
        // the drafts' head: as the MTP block's (the model's BF16 head rounded to Q4_K; HY4_DRAFT_HEAD=q8: Q8_0)
        const char* dh = std::getenv("HY4_DRAFT_HEAD");
        if (out.type == kBF16 && !(dh && std::string(dh) == "q8")) {
            if (!draft_head_q4k(hg, err)) return false;
        } else if (out.type == kBF16) {
            if (!mat(hg, "output.weight", out_draft, err, g.n_embd, g.n_vocab)) return false;
        }
        if (!out_draft) out_draft = out;
        df.ldk = (int) maxk + W;
        const size_t e = (size_t) E, w = (size_t) W;
        if (!hg.alloc(df.x, w * e, err) || !hg.alloc(df.e0, e, err) || !hg.alloc(df.in, 2 * e, err) ||
            !hg.alloc(df.t, e, err) || !hg.alloc(df.h, w * e, err) || !hg.alloc(df.cg, 2 * (size_t) ci, err) ||
            !hg.alloc(df.ch, (size_t) ci, err) || !hg.alloc(df.gu, w * 2 * df.ff, err) ||
            !hg.alloc(df.hd, w * df.ff, err) || !hg.alloc(df.top, 2, err) ||
            !hg.alloc(df.snap, (size_t) df.n * w * maxk, err) || !hg.alloc(df.snap_nk, (size_t) df.n * w, err) ||
            !hg.alloc(df.keys, (size_t) df.n * w * df.ldk, err) || !hg.alloc(df.nk, (size_t) df.n * w, err))
            return false;
        if (k::attn_ws_floats(W, df.H, KL, df.ldk) > k::attn_ws_floats(kSub, hg.sH, KL, (int) maxk) &&
            !hg.alloc(df.ws, k::attn_ws_floats(W, df.H, KL, df.ldk), err))
            return false;
        CK(cudaMallocHost(&df.h_emb, sizeof(float) * w * e));
        CK(cudaMallocHost(&df.h_pos, sizeof(int) * w));
        df.vram = hg.used - used0;
        df.on = true;
        char buf[240];
        std::snprintf(buf, sizeof buf, "INFO the DFly2 drafter (drafts): %d layers over the caches of the trunk's layers %s, "
                      "%.2f GB on GPU %d (up to %d tokens a pass)", df.n, pk.str("dfly_targets").c_str(),
                      (double) df.vram / 1e9, hg.dev, W - 1);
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
        if (!kv_q8) {
            cudaMemcpy(h.data(), kv + (size_t) p0 * KR, h.size() * 2, cudaMemcpyDeviceToHost);
        } else {
            const int64_t cap = (int64_t) deq_rows();
            for (int64_t a = 0; a < n; a += cap) {
                const int64_t m = std::min(cap, n - a);
                k::kv_deq(kv, 0, g.kv_lora, g.rope, (int) (p0 + a), (int) m, hg.kbuf, hg.s);
                cudaStreamSynchronize(hg.s);
                cudaMemcpy(h.data() + (size_t) a * KR, hg.kbuf, (size_t) m * KR * 2, cudaMemcpyDeviceToHost);
            }
        }
        dfly_file(name, h.data(), h.size() * 2, false, hg.s);
    }
    // Up to n drafts after `tok` at position pos (the caches hold every position before it, the picks kept are those
    // of the window that held pos - 1): one pass over the query block [tok, mask x n] at pos .. pos + n, then each
    // draft from its row's state, corrected by the token before it; stops after a draft below `floor`.  The block's
    // latent rows go into the trunk layers' caches at pos .. pos + n: the trunk rewrites a position's row before it
    // reads it, so they are never read by it.
    std::vector<int> df_pk, df_hk, df_hn;
    // (HY4_AHEAD, on by default where HY4_PP's gates hold with the DFly2 drafter: the first GPU's layers of the round's
    //  token run while the second GPU drafts - that GPU waited for the drafter before.  A round whose first draft stays
    //  below the floor is the token alone: Model::forward goes on from the layer reached.  A round with drafts drops
    //  the layers run, its window's rows written again from the first layer.  The same launches on the same rows: the
    //  same tokens.  This thread alone: a layer queued at a time until the first draft is in)
    struct Ahead {
        bool live = false;       // (layers [0, next) of the token tok at pos are queued: forward may go on from them)
        bool stale = false;      // (dropped: GPU a's stream may still read the host's rows)
        int tok = 0;
        int64_t pos = 0;
        size_t next = 0;
        float* h_r = nullptr;    // (pinned: the first draft's id and probability; pp.pinned owns it)
        cudaEvent_t ev = nullptr;
        Stats st0;               // (the counts before it: a dropped start counts nothing)
    } ah;
    const bool ahead_env = nv_switch("HY4_AHEAD");   // (AMD, Intel: not measured, off)
    bool ahead_on() const {
        return ahead_env && pp.on && pp.head1 && df.on && ah.h_r != nullptr && fx.mode == 0 && grow_cap >= o.max_ctx &&
               o.profile_out.empty() && imgs.empty() && !prof && !dump && !inject && dfly_dump == nullptr;
    }
    void ahead_drop() {
        if (!ah.live) return;
        ah.live = false;
        ah.stale = true;
        const double eg_ms = st.engram_ms;
        st = ah.st0;
        if (rows_on()) st.engram_ms = eg_ms;   // (HY4_ROWS_AHEAD: its Engram rows stay, so does their time)
    }
    // (the host's rows of a dropped start - h_x, the Engram rows, sh[0] - free again)
    bool ahead_settle(std::string& err) {
        if (!ah.stale) return true;
        ah.stale = false;
        CK(cudaSetDevice(G[(size_t) pp.g0].dev));
        CK(cudaStreamSynchronize(G[(size_t) pp.g0].s));
        return true;
    }
    // the first GPU's layers of tok at pos, until ah.ev is done or they are all queued
    bool ahead_run(int tok, int64_t pos, std::string& err) {
        if (!ahead_settle(err)) return false;
        ah.st0 = st;
        fwd_begin(&tok, 1, pos);
        ah.live = true;
        ah.tok = tok;
        ah.pos = pos;
        ah.next = 0;
        if (!snap_take(pos, err) || !win_begin(&tok, 1, pos, err, pp.pos[1])) return false;
        Gpu& ga = G[(size_t) pp.g0];
        CK(cudaSetDevice(ga.dev));
        CK(cudaMemcpyAsync(ga.pos, pp.pos[1], sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, ga.s));
        CK(cudaMemcpyAsync(ga.cur, h_x, sizeof(float) * g.n_embd, cudaMemcpyHostToDevice, ga.s));
        k::expand_streams(ga.cur, 1, g.hc, g.n_embd, ga.x, ga.s);
        while (ah.next < pp.split) {
            const cudaError_t q = cudaEventQuery(ah.ev);
            if (q != cudaErrorNotReady) {
                CK(q);
                break;
            }
            Layer& l = L[ah.next];
            if (l.eg >= 0 && !engram(l, ga, 1, err)) return false;
            if (!attention(l, ga, 1, pos, err) || !ffn(l, ga, 1, err)) return false;
            ++ah.next;
        }
        return true;
    }
    // a forward's start: the routes of the window before it settled, the sequence cut at pos0 and ids after it
    void fwd_begin(const int* ids, int n, int64_t pos0) {
        for (Gpu& q : G) q.late = {};   // (HY4_HC_FUSE: a dropped start's)
        // (HY4_HOT: the last token window's rows before pos0 were kept - their routes count - the others are read again
        //  or were drafts not kept; this one's rows wait until the next forward or Model::answered says which are kept.
        //  No experts move here)
        hot.rec = false;
        if (hot.on && !hot.quiet) {
            hot_settle(pos0);
            if (n <= W) {
                hot.rec = true;
                hot.pend_pos = pos0;
                hot.pend_T = n;
            }
        }
        ring_lo = ring_lo_at(pos0, ring_lo, end, ring);   // (#1091)
        snap_drop(snaps, pos0);   // (restore points past pos0 are another sequence's)
        tokens.resize((size_t) pos0);
        // (the MTP cache's rows from pos0 on are the drafts' own - but the row at pos0 when this is the token the last
        //  drafts started from, there: that one is the model's)
        const bool anchor = pos0 == mtp_apos && ids[0] == mtp_atok && mtp_done == pos0 + 1 && imgs.empty() &&
                            !std::getenv("HY4_MTP_FULL");
        if (!anchor) mtp_done = std::min(mtp_done, pos0);
        mtp_apos = -1;
        tokens.insert(tokens.end(), ids, ids + n);
        end = pos0;
    }
    bool dfly_draft(int tok, int64_t pos, int n, float floor, std::vector<int>& d, std::vector<float>& conf,
                    std::string& err) {
        d.clear();
        conf.clear();
        if (!df.on || n <= 0 || pos < 1) return true;
        n = std::min(n, W - 1);
        // (the context of the chat whose state the drafter reads: stage 1's, whichever thread calls)
        const int64_t ctx = chat_ctx(chats.bound[1]);
        if (pos + n >= ctx) n = (int) std::max<int64_t>(0, ctx - pos - 1);
        const int64_t row = pos - 1 - df.snap_p0;
        if (n <= 0 || df.snap_p0 < 0 || row < 0 || row >= df.snap_T) return true;   // (no picks of pos - 1: no drafts)
        if (tok < 0 || tok >= g.n_vocab) {
            err = "token id " + std::to_string(tok) + " outside the vocabulary";
            return false;
        }
        Gpu& hg = G[(size_t) head_gpu];
        CK(cudaSetDevice(hg.dev));
        cudaStream_t s = hg.s;
        const int E = g.n_embd, T = n + 1, maxk = g.ix_top_k + g.ix_kpool, ci = df.c_gate.n;
        const size_t rb = sizeof(float) * (size_t) E;
        const bool dmp = dfly_dump != nullptr && df.rounds == (std::getenv("HY4_DFLY_DUMP_ROUND") ? std::atoll(std::getenv("HY4_DFLY_DUMP_ROUND")) : 0);
        ++df.rounds;
        // Build each drafter layer's key lists directly on the GPU (no D2H/sync/H2D round-trip unless dumping)
        if (!dmp) {
            k::dfly_expand_keys(df.snap, df.snap_nk, df.n, W, (int) row, maxk, (int) pos, T, df.keys, df.ldk, df.nk, s);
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
        tok_row(tok_type, tok_embd + (size_t) df.mask * tok_ld, E, df.h_emb + E);
        for (int t = 2; t < T; ++t) std::memcpy(df.h_emb + (size_t) t * E, df.h_emb + E, rb);
        CK(cudaMemcpyAsync(df.x, df.h_emb, rb * T, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(df.e0, df.x, rb, cudaMemcpyDeviceToDevice, s));
        int* const dpos = chat_break == kFaultPos ? h_pos : df.h_pos;
        for (int t = 0; t < T; ++t) dpos[t] = (int) (pos + t);
        CK(cudaMemcpyAsync(hg.pos, dpos, sizeof(int) * T, cudaMemcpyHostToDevice, s));
        // the trunk's state at pos - 1 into the first row
        const float* hl = hring + (size_t) ((pos - 1) % hring_n) * E;
        k::rmsnorm(df.x, E, 1, E, df.enorm, g.eps, df.in, 2 * (size_t) E, s);
        k::rmsnorm(hl, E, 1, E, df.hnorm, g.eps, df.in + E, 2 * (size_t) E, s);
        bool ok = mm(hg, df.eh_proj, df.in, 2 * (size_t) E, 1, df.t, E);
        k::addmul(df.x, df.t, df.fgate, (size_t) E, s);
        if (dmp) {
            dfly_file("h_last.f32", hl, rb, true, s);
            dfly_file("emb.f32", df.h_emb, rb * 2, false, s);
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
        // each draft: its row's state corrected by the token before it, then the head
        for (int i = 0; i < n; ++i) {
            const float* hrow = df.h + (size_t) (i + 1) * E;
            const float* prev = df.e0;
            if (i > 0) {
                tok_row(tok_type, tok_embd + (size_t) d.back() * tok_ld, E, df.h_emb);
                CK(cudaMemcpyAsync(df.t, df.h_emb, rb, cudaMemcpyHostToDevice, s));
                prev = df.t;
            }
            k::rmsnorm(hrow, E, 1, E, df.c_hnorm, g.eps, df.in, 2 * (size_t) E, s);
            k::rmsnorm(prev, E, 1, E, df.c_enorm, g.eps, df.in + E, 2 * (size_t) E, s);
            ok = mm_multi(hg, {{&df.c_gate, df.cg, (size_t) ci}, {&df.c_up, df.cg + ci, (size_t) ci}}, df.in, 2 * (size_t) E, 1);
            k::swiglu(df.cg, df.cg + ci, (size_t) ci, 1, ci, df.ch, (size_t) ci, s);
            ok = ok && mm(hg, df.c_down, df.ch, (size_t) ci, 1, df.t, E);
            k::add(df.t, hrow, (size_t) E, s);
            ok = ok && mm(hg, out_draft, df.t, E, 1, hg.logits, g.n_vocab);
            if (!ok) {
                err = "the DFly2 drafter's correction / head: a GEMV the kernels do not take";
                return false;
            }
            k::top1(hg.logits, g.n_vocab, df.top, s);
            float r[2];
            if (i == 0 && t_pp_stage == 0 && ahead_on()) {   // (HY4_AHEAD: the token's layers on the first GPU until this draft is in)
                CK(cudaMemcpyAsync(ah.h_r, df.top, sizeof r, cudaMemcpyDeviceToHost, s));
                CK(cudaEventRecord(ah.ev, s));
                k::submit(s);
                if (!ahead_run(tok, pos, err)) {
                    ahead_drop();
                    return false;
                }
                CK(cudaSetDevice(hg.dev));
                CK(cudaEventSynchronize(ah.ev));
                std::memcpy(r, ah.h_r, sizeof r);
                if (r[1] >= floor) ahead_drop();
            } else {
                // (HY4_ROWS_AHEAD: into pinned memory - a copy into r itself comes back only once the pick is there)
                const bool rows = t_pp_stage == 0 && ah.h_r != nullptr && rows_on();
                CK(cudaMemcpyAsync(rows ? ah.h_r : r, df.top, sizeof r, cudaMemcpyDeviceToHost, s));
                if (rows) {
                    k::submit(s);
                    rows_wait(tok, pos, d, s);
                }
                CK(cudaStreamSynchronize(s));
                if (rows) std::memcpy(r, ah.h_r, sizeof r);
            }
            if (dmp) dfly_file("hc_" + std::to_string(i) + ".f32", df.t, rb, true, s);
            int id;
            std::memcpy(&id, &r[0], 4);
            if (!draft_id_ok(id)) break;
            d.push_back(id);
            conf.push_back(r[1]);
            if (r[1] < floor) break;
        }
        if (dmp) {
            std::string m = "tok " + std::to_string(tok) + "\npos " + std::to_string(pos) + "\nn " + std::to_string(n) +
                            "\nq8 " + std::to_string(kv_q8 ? 1 : 0) + "\nmask " + std::to_string(df.mask) + "\ndrafts";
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
    // between GPUs (the host sums): no peer access there.  Several chats: host memory too, what a prompt read between
    // the running answers needs (chats_weave) - not with HY4_PEER=1, nor where no prompt is read so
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
        const char* ro = std::getenv("HY4_READ_ORDER");
        const char* la = std::getenv("HY4_LAST_ALONE");
        const bool weave = o.chats > 1 && rows_env() && chats_plan_why_not(true).empty() &&
                           !(ro && std::string(ro) == "arrival") && !(la && *la && std::atoi(la) == 0);
        std::vector<std::string> why(n * n);   // (a hand-off through host memory: why)
        for (size_t a = 0; a < n; ++a)
            for (size_t b = 0; b < n; ++b) {
                if (!used[a * n + b]) continue;
                if (force_host) why[a * n + b] = "HY4_HOST_STAGE=1";
                else if (smmu[a] || smmu[b]) why[a * n + b] = "the IOMMU translates the GPUs' DMA";
                else if (weave && !force_peer) why[a * n + b] = "several chats: a prompt is read between answers";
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
        if (weave && !say.empty() && std::find(xfer.begin(), xfer.end(), kXHost) == xfer.end())
            say += " - no prompt is read between the running answers (HY4_PEER is set)";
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
        const bool keep = T <= W && rows_on();   // (HY4_ROWS_AHEAD: the rows there already stay)
        if (!keep) rk.p0 = -1;                   // (every other window writes h_x and h_eg anew)
        if (T > W && ps.on && T >= ps.min_T) {   // (HY4_PSTREAM: the first passes copied ahead)
            if (!ps_chunk(err)) return false;
        } else {
            ps.chunk = false;
        }
        if (T > W && !fetch_sync_slots(err)) return false;   // (the GPU fetch's cache moved slots: the prompt path reads the host's tables)
        // the embeddings, every stream a copy
        for (int t = 0; t < T; ++t) {
            const int id = ids[t];
            if (id < 0 || id >= g.n_vocab) {
                err = "token id " + std::to_string(id) + " outside the vocabulary";
                return false;
            }
            if (keep) continue;
            const uint8_t* row = tok_embd + (size_t) id * tok_ld;
            tok_row(tok_type, row, E, h_x + (size_t) t * E);   // ([T][E]: the GPUs copy each row into the hc streams)
        }
        if (keep) {
            rows_fit(ids, T, p0);
            for (int t = 0; t < T; ++t) rows_emb(t);
        }
        if (!imgs.empty()) image_rows(p0, T, h_x);   // (a picture's image tokens: its rows)
        const double te = now_s();
        const int n_look = pk.eg.modules * T;
        eg_lz = EgLazy();
        eg_wait = tp > 1 && T <= W && eg_async && pk.eg.modules > 0 && pk.eg.modules < 256 && !staggered(T) && !dump &&
                  !inject && eg_dump == nullptr;
        // (a prompt chunk's rows on the lookup threads; a token window's few in line - waking the threads costs more -
        //  or, with tensor parallel, beside the members' launches: window_tp)
        if (egp.live) {
            // (HY4_EG_PIPE: a pipelined forward's lookups run already - pp_forward)
        } else if (pos == nullptr && eg_pipe_ok(T)) {   // (window_run's chunk)
            eg_pipe_begin(std::vector<EgJob>{EgJob{T, p0, eg_wslot}}, false);
            sh[0].eg_want = egp.seq0;
        } else if (!eg_wait) {
            if (n_look >= 8 && T > W && !std::getenv("HY4_EG_SERIAL")) {
                if (!eg_crew) eg_crew = std::make_unique<Crew>(8);
                const int nt = eg_crew->size();
                // (a prompt chunk's rows' pages asked for first, by every lookup thread its share - the reads side by
                //  side, not 8 at a time: a 22K prompt with the table's pages cold 695 -> 9xx tok/s on a V100 + NVMe)
                if (eg_willneed_on() && eg_table != nullptr) {
                    eg_crew->start([&](int w) {
                        for (int i = w; i < n_look; i += nt) engram_willneed_one(i / T, i % T, p0);
                    });
                    eg_crew->wait();
                }
                eg_crew->start([&](int w) {
                    for (int i = w; i < n_look; i += nt) engram_row(i / T, i % T, p0);
                });
                eg_crew->wait();
            } else {
                if (keep) {   // (the pages asked for between the layers)
                    eg_lz.kept = true;
                } else if (T <= W) {
                    engram_willneed(T, p0);
                }
                if (T <= W && tp <= 1 && eg_layers && !hs_on && !dump && !inject && eg_dump == nullptr) {
                    eg_lz.T = T;
                    eg_lz.n = n_look;
                    eg_lz.p0 = p0;
                } else {
                    for (int e = 0; e < pk.eg.modules; ++e) engram_gather(e, T, p0);
                }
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
                if (!routed_token(pl, gp, T, pl.slot_d, gp.latout, nullptr, nullptr, nullptr, hs_q8)) {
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
                if (!experts_sets(pl, gp, T, err, pl.slot_d, nullptr, pl.n_res, false)) {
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
        for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
            Layer& pl = HSL[(size_t) il];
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
                if (!experts_sets(pl, gp, Th, err, pl.slot_d, nullptr, pl.n_res, false)) {
                    gp.lat16_cur = nullptr;
                    return false;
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
        k::hc_post_norm(x_h, Th, g.hc, E, gp.y, fpost, l.post_ffn, g.eps, s);
        sst().experts += (int64_t) Th * g.n_used;
        return true;
    }

    bool window_run(const int* ids, int T, int64_t p0, int want, float* logits_out, std::string& err) {
        struct EgEnd {   // (HY4_EG_PIPE: the lookups' thread joined on every way out)
            Impl* m;
            ~EgEnd() { m->eg_pipe_end(); }
        } eg_end{this};
        const bool ahead = ah.live;   // (HY4_AHEAD: this token's first layers are queued - Model::forward checked it)
        if (ahead) {
            ah.live = false;
            for (int j = 0; j < 3; ++j) h_pos[(size_t) j * Tc] = pp.pos[1][(size_t) j * Tc];
            CK(cudaSetDevice(G[(size_t) pp.g0].dev));
        } else if (!win_begin(ids, T, p0, err)) {
            return false;
        }
        const int E = g.n_embd, hc = g.hc;
        if (tp > 1) return window_tp(ids, T, p0, want, logits_out, err);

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
        if (hs_graph_on && hs_on && T <= W && want >= 0 && want <= T && !prof && !wprof && !do_hs_prof && !dump &&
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
                const HsGraphKey key{T, want, p_bkt, mr_live};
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
                        for (Layer& l : L) {
                            if (!cap_ok) break;
                            if (l.eg >= 0 && !engram(l, lgp, T, err)) cap_ok = false;
                            if (cap_ok && !attention(l, lgp, T, p0, err)) cap_ok = false;
                            if (cap_ok && !ffn(l, lgp, T, err)) cap_ok = false;
                        }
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
        if (hs_pp_on && hs_on && T > ta() && ((T + 1) / 2) <= ta() && !prof && !wprof && !do_hs_prof &&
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
        int cur = ahead ? pp.g0 : -1;
        for (size_t li = ahead ? ah.next : 0; li < L.size(); ++li) {
            Layer& l = L[li];
            Gpu& gp = G[(size_t) l.gpu];
            if (l.gpu != cur) {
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
            gp.at = p0;
            const int A = T > W ? ta() : T;
            if (A < T) {   // (HY4_ATTN_SUB: the attention's rows a sub-chunk at a time - a view of the chunk's)
                wc_reset(true);   // (the layer's matrices decoded once for its sub-chunks)
                for (int r0 = 0; r0 < T; r0 += A) {
                    const int ts = std::min(A, T - r0);
                    Gpu gs = gp;
                    gs.may_wait = false;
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
            if (!attention(l, gp, T, p0, err)) { hs_stop(false); return false; }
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
            if (!ffn(l, gp, T, err)) { hs_stop(false); return false; }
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
        CK(cudaStreamSynchronize(hg.s));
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
        return true;
    }

    // The head, on its GPU's stream (its x the trunk's final state of the window's rows, its pos the positions): every
    // row's final state (hc_head, output_norm) - kept in the ring by position, the MTP block's input a position later -
    // then the wanted rows' logits, and the MTP block over the chunk (its own caches).  Queued, not waited for.
    // (HY4_PP: x_in - a pipelined chunk's final state in pp.hx, stage 1's copy of it; null: hg.x, as before)
    // (rows: a window of several requests - each one's states into its own ring; null: the bound chat's window, as before)
    bool head_tail(const int* ids, int T, int64_t p0, int want, float* logits_out, std::string& err,
                   const float* x_in = nullptr, bool skip_d2h = false, const Rows* rows = nullptr) {
        const int E = g.n_embd, hc = g.hc;
        Gpu& hg = G[(size_t) head_gpu];
        if (rows && M.mtp) {   // (its pass below takes the window for one sequence, and it has one cache)
            err = "several requests in one window do not run with the MTP block";
            return false;
        }
        k::hc_head(x_in ? x_in : hg.x, T, hc, E, hh_fn, hh_scale, hh_base, g.eps, g.hc_eps, hg.hcur, hg.s, hc_el());
        dbg("hc_head", -1, hg, hg.hcur + (size_t) (T - 1) * E, 1, E);
        k::rmsnorm(hg.hcur, E, T, E, out_norm, g.eps, hg.hcur, E, hg.s);
        dbg("result_norm", -1, hg, hg.hcur + (size_t) (T - 1) * E, 1, E);
        if (rows)
            for (int i = 0; i < rows->n; ++i) hring_store(hg, rows->seg[i].rows, rows->seg[i].place, rows->seg[i].first);
        else k::store_rows(hg.hcur, T, E, hring, hring_n, hg.pos, hg.s);
        if (want > 0 && head_tp) {   // (its rows of the head: the members' beside it - member_head)
            const int r0 = tp * head_rows, nr = g.n_vocab - r0;
            if (!mm(hg, out, hg.hcur + (size_t) (T - want) * E, E, want, hg.logits, (size_t) nr)) {
                err = "output head: a GEMV the kernels do not take";
                return false;
            }
            if (h_top) k::row_top(hg.logits, want, nr, (size_t) nr, r0, h_top + (size_t) tp * W * 2, hg.s);
            // (the rows' parts in one copy: the host's rows n_vocab apart, the device's nr)
            CK(cudaMemcpy2DAsync(logits_out + r0, sizeof(float) * g.n_vocab, hg.logits, sizeof(float) * nr,
                                 sizeof(float) * nr, (size_t) want, cudaMemcpyDeviceToHost, hg.s));
        } else if (want > 0) {
            if (!mm(hg, out, hg.hcur + (size_t) (T - want) * E, E, want, hg.logits, g.n_vocab)) {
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
            if (!skip_d2h)
                CK(cudaMemcpyAsync(logits_out, hg.logits, sizeof(float) * want * g.n_vocab, cudaMemcpyDeviceToHost, hg.s));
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

#include "hy4_chats_state.inc"
#include "hy4_chats_run.inc"
#include "hy4_rows_run.inc"
#include "hy4_rows_draft.inc"
#include "hy4_rows_attn.inc"
#include "hy4_rows_check.inc"
#include "hy4_chats_steps.inc"

    // ------------------------------------------------------------ HY4_PP: pipelined prompt chunks
    // (docs/HY4_PP.md) A prompt of two chunks or more on a layer split over exactly two GPUs - the first one's layers
    // a prefix of L, the head and the MTP block on it - runs as a two-stage pipeline: thread A (forward's caller)
    // queues stage 0 (GPU a's layers) of chunk k, then the head of chunk k - 1; thread B (pp_worker, made at the first
    // such forward and kept) queues stage 1 (GPU b's layers) of chunk k - 1 beside it.  Every kernel reads the inputs
    // it reads in the serial loop and each GPU's stream holds its work in the serial loop's order - only the host's
    // interleaving of the two GPUs changes - so the same bits.  HY4_PP off, or a gate false: the serial loop.
    struct Pp {
        bool on = false, eg_two = false;
        unsigned said = 0;               // (the serial loop's reasons already noted on stderr, a bit each - pp_note)
        int g0 = -1, g1 = -1;            // (the stages' GPUs: indexes into G)
        size_t split = 0;                // (L[split]: stage 1's first layer)
        float* hx = nullptr;             // (the head GPU's copy of stage 1's final state, [Tc][hc][E])
        size_t hx_b = 0, host_b = 0;     // (its bytes; the pinned bytes PP added)
        int* pos[3] = {nullptr, nullptr, nullptr};
        int* cpos = nullptr;
        std::vector<void*> pinned;       // (PP's own pinned buffers, freed with the engine)
        cudaEvent_t ev_s0[2] = {}, ev_copied[2] = {}, ev_out[2] = {}, ev_head[2] = {};
        cudaEvent_t ev_eg[2] = {};       // (stage 1's last Engram layer of a chunk has read its rows - HY4_EG_PIPE)
        // (the hand-offs through pinned host memory where the GPUs have no tested peer/driver copy: hb[0][j] stage 0's
        //  state out of GPU a on its stream cs[0] and into GPU b on b's; hb[1][j] stage 1's final state out on b's
        //  stream and into hx on a's stream cs[1] - ev_out then GPU a's)
        bool host = false;
        // (head1: the head on stage 1's GPU - the DFly2 drafter's layout, its trunk layers and the head on the last
        //  GPU: thread B runs each chunk's head after its layers, from G[b].x; no hx, no hand-off back.  The forward's
        //  ids, chunk offsets, the last chunk's want and the logits' buffer for it)
        bool head1 = false;
        // (in_runner: the chunks of a prompt read between the running requests' Rows - rd_begin: stage 0's state goes out
        //  on stage 0's own stream, right after its layers, since the Rows' stage 0 that follows writes the same buffer)
        bool in_runner = false;
        const int* ids = nullptr;
        std::vector<int> off;
        int want = 0;
        float* logits = nullptr;
        void* hb[2][2] = {};
        cudaStream_t cs[2] = {};
        cudaEvent_t ev_h1[2] = {}, ev_h2[2] = {};
        std::vector<int> cT;
        std::vector<int64_t> cp0;
        int ready = -1, copied = -1, out = -1, headq = -1, egq = -1;
        int stop_at = 0;                 // (the chunks this forward runs: all, or fewer once its caller's stop is seen)
        // (--snap-every: the restore points in each chunk and their memory, set by thread A before the chunk is posted:
        //  each stage queues its layers' rows after its part of the chunk, the head's side the state's)
        std::vector<std::vector<std::pair<int64_t, uint8_t*>>> pts;
        const std::atomic<bool>* stop = nullptr;   // (Model::watch)
        std::function<void(int)> read;
        long job = 0, job_done = 0;
        bool quit = false, fail = false, b_live = false;
        std::string err;
        std::mutex mu;
        std::condition_variable cv;
        std::thread th;
    } pp;
    int eg_wslot = 0;                    // (the Engram set the lookups write - engram_row)
    const int* pp_hpos = nullptr;        // (HY4_PP: the head's chunk's positions - mtp_catch_up)
    // (HY4_PP) at the load's end, after the warm-up: the gates that hold for the whole run, the buffers, one INFO
    // line
    // (on by default with NVIDIA where its gates hold - the same tokens, the two GPUs' layers side by side: two RTX 3090s,
    //  Hy4-flash Maya-S, an 8K prompt 617 -> 912 tok/s; HY4_PP=0: off, no line; asked for, HY4_PP=1: an INFO line
    //  either way)
    bool pp_init(std::string& err) {
        const char* env = std::getenv("HY4_PP");
        const bool asked = env && *env;
        if (asked && std::atoi(env) == 0) return true;
        if (!asked && (!kNvBuild || G.size() != 2 || tp > 1)) return true;   // (not where it cannot run, nor with AMD
                                                                            //  or Intel, not measured: no line)
        auto off = [&](const std::string& why) {
            pp_release();
            info.push_back("INFO PP: off (" + why + ")");
            return true;
        };
        if (tp > 1) return off("tensor parallel");
        if (Tc <= W) return off("no prompt chunks (--chunk at the token window)");
        if (ta() < Tc) return off("the attention in sub-chunks (HY4_ATTN_SUB)");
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
        pp.head1 = head_gpu == b;
        if (head_gpu != a && !pp.head1) return off("the head on neither stage's GPU");
        if (spill()) return off("KV spill");
        if (prof || dump || inject || eg_dump) return off("HY4_PROF / HY4_DUMP / HY4_INJECT / HY4_EG_DUMP");
        if (df.on && !pp.head1) return off("the DFly2 drafter with the head on the first stage's GPU");
        if (df.on)
            for (size_t i = 0; i < split; ++i)
                if (df.slot(L[i].il) >= 0) return off("a DFly2 drafter's trunk layer on the first stage's GPU");
        if (G.size() > 2) return off("more than two GPUs");
        // (HY4_PP_VISION: with a vision tower.  Its pictures are encoded between forwards, in the head GPU's scratch, so
        //  the stages never meet them - not where a picture's room is kept free instead or the head is on the first
        //  stage's GPU, whose hx would come out of that room.  A prompt with pictures to read: pp_check)
        if (vis && pp_vision() < 1) return off("a vision tower is loaded - HY4_PP_VISION=2 allows it");
        if (vis && !pp.head1) return off("a vision tower with the head on the first stage's GPU");
        if (vis && !vis_lent) return off("a vision tower whose pictures' room is not lent by the prompt buffers");
        // (HY4_PP: PP copies G[a].x <-> G[b].x directly with cudaMemcpyPeerAsync; the serial path routes a hand-off
        //  through host memory where peer_setup found the peer/driver copy unsafe, forced off, wrong or IOMMU-hit
        //  (xfer kXHost).  Where one direction is such a one, PP's hand-offs go through pinned host memory too: pp.host)
        {
            const size_t n = G.size();
            if (xfer.empty()) return off("no GPU-to-GPU hand-off set up");
            pp.host = xfer[(size_t) a * n + (size_t) b] == kXHost || xfer[(size_t) b * n + (size_t) a] == kXHost;
        }
        Gpu& ga = G[(size_t) a];
        Gpu& gb = G[(size_t) b];
        const size_t E = (size_t) g.n_embd, hc = (size_t) g.hc;
        pp.hx_b = (size_t) Tc * hc * E * sizeof(float);
        // hx: its own allocation on the head GPU, from the VRAM the plan left free (never from the decode placement),
        // keeping HY4_PP_KEEP_MB (256 MB default) free (head1: none - the head reads G[b].x)
        if (!pp.head1) {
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
            if (s0.h_pub) pin(s1.h_pub, 64);
            if (s1.h_pub) *s1.h_pub = s1.pub_v = 0;
            if (s0.h_pmap) pin(s1.h_pmap, sizeof(int) * g.n_expert);
            if (s0.h_stage) pin(s1.h_stage, stage_blob * kStage);
        }
        if (pp.eg_two) {
            const size_t egb = (size_t) std::max(1, pk.eg.modules) * Tc * std::max(1, pk.eg.cols()) *
                               std::max(1, pk.eg.head_dim);
            EgSet& two = eg_sets[kEgPipe];
            two.cap = Tc;
            pin(two.rows, egb);
            pin(two.valid, sizeof(float) * Tc);
            if (h_egs) pin(two.scale, sizeof(float) * (size_t) pk.eg.modules * Tc * pk.eg.cols());
        }
        if (pp.host)
            for (int d = 0; d < (pp.head1 ? 1 : 2); ++d)
                for (int j = 0; j < 2; ++j) pin(pp.hb[d][j], pp.hx_b);
        if (df.on && pp.head1) pin(ah.h_r, sizeof(float) * 2);   // (HY4_AHEAD)
        if (!okp) return off("pinned host memory for stage 1's buffers not given");
        for (int j = 0; j < 2; ++j) {
            CK(cudaSetDevice(ga.dev));
            CK(cudaEventCreateWithFlags(&pp.ev_s0[j], cudaEventDisableTiming));
            if (!pp.head1) CK(cudaEventCreateWithFlags(&pp.ev_head[j], cudaEventDisableTiming));
            const bool out_a = pp.host && !pp.head1;   // (ev_out: recorded by GPU a's copy stream, else on b's)
            if (pp.host) {
                if (out_a) CK(cudaEventCreateWithFlags(&pp.ev_out[j], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&pp.ev_h1[j], cudaEventDisableTiming));
                if (!pp.cs[j]) CK(cudaStreamCreateWithFlags(&pp.cs[j], cudaStreamNonBlocking));
            }
            CK(cudaSetDevice(gb.dev));
            CK(cudaEventCreateWithFlags(&pp.ev_copied[j], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&pp.ev_eg[j], cudaEventDisableTiming | cudaEventBlockingSync));
            if (pp.head1) CK(cudaEventCreateWithFlags(&pp.ev_head[j], cudaEventDisableTiming));
            if (pp.host && !pp.head1) CK(cudaEventCreateWithFlags(&pp.ev_h2[j], cudaEventDisableTiming));
            if (!out_a) CK(cudaEventCreateWithFlags(&pp.ev_out[j], cudaEventDisableTiming));
        }
        CK(cudaSetDevice(G[(size_t) head_gpu].dev));
        if (df.on && pp.head1) CK(cudaEventCreateWithFlags(&ah.ev, cudaEventDisableTiming));
        pp.g0 = a;
        pp.g1 = b;
        pp.split = split;
        pp.on = true;
        char buf[400];
        std::snprintf(buf, sizeof buf, "INFO PP: on (stage 0 = GPU %d layers %d-%d%s, stage 1 = GPU %d layers %d-%d%s, "
                      "hx %.0f MB own allocation, host stage-1 buffers %.0f MB%s)", ga.dev, L[0].il, L[split - 1].il,
                      pp.head1 ? "" : " + head", gb.dev, L[split].il, L.back().il, pp.head1 ? " + head" : "",
                      pp.head1 ? 0.0 : pp.hx_b / 1048576.0, pp.host_b / 1048576.0,
                      pp.host ? ", the hand-offs through pinned host memory" : "");
        info.push_back(buf);
        return true;
    }
    // (HY4_PP) the buffers back (a gate failed at the load, or the engine's end) - thread B stopped first
    void pp_release() {
        pp_stop();
        std::string e0;
        if (pp.on) (void) ahead_settle(e0);   // (a dropped start's copies out of pp.pos[1] done)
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
            for (cudaEvent_t* e : {&pp.ev_s0[j], &pp.ev_copied[j], &pp.ev_out[j], &pp.ev_head[j], &pp.ev_h1[j], &pp.ev_h2[j],
                                   &pp.ev_eg[j]})
                if (*e) {
                    cudaEventDestroy(*e);
                    *e = nullptr;
                }
        if (ah.ev) cudaEventDestroy(ah.ev);
        ah = Ahead();
        for (int j = 0; j < 2; ++j) {
            if (pp.cs[j]) cudaStreamDestroy(pp.cs[j]);
            pp.cs[j] = nullptr;
            pp.hb[0][j] = pp.hb[1][j] = nullptr;
        }
        pp.host = false;
        pp.head1 = false;
        pp.pos[0] = pp.pos[1] = pp.pos[2] = pp.cpos = nullptr;
        eg_sets[kEgPipe] = EgSet();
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
    // prompt chunk (more than W rows), no picture to read (but HY4_PP_VISION=2), no KV spill, and nothing a
    // stage's timing may move: the prompt route's rates known, the CPU lane's 4-bit copies settled.  (pp_check: the decision alone - -1 pipelined, -2 not
    //  (quietly), else the note's bit and *why; pp_go: the forward's, the note once)
    // (HY4_EVEN_CHUNKS, on by default: on a layer split of two GPUs a prompt longer than a chunk is read in chunks of
    //  one size - as many as before, ceil(n / Tc), each n / that rounded up to 128 - instead of full chunks and a
    //  short one, whose pass leaves one of HY4_PP's stages idle; the serial loop's chunks too, so HY4_PP keeps its
    //  tokens.  Two RTX 3090s, Maya-S, the DFly2 drafter: 2.5K-9K prompts 4-13% faster.  0: as before)
    // HY4_LANE_FULL: where a chunk's pass over one GPU's layers has the CPU lane for itself on that layout, by the
    // prompt's chunks alone (their positions: the same with HY4_PP=0, and for a repeat).  1: a prompt of one chunk,
    // 2: a longer one's last chunk on the second GPU too, 3 (the default): its first chunk on the first GPU too, 0: nowhere
    int64_t told_a = 0, told_b = 0;   // (Model::reading: the span the caller reads in several forwards)
    int64_t span_a = 0, span_b = 0;   // (the prompt this forward's rows are part of)
    static int lane_full() {
        static const int n = nv_level("HY4_LANE_FULL", 3, 3);   // (AMD, Intel: not measured, off)
        return n;
    }
    bool lane_alone(const Layer& l, int64_t p0, int T) const {
        const int f = lane_full();
        if (f <= 0) return false;
        const bool first = p0 == span_a, last = p0 + T == span_b;
        if (first && last) return true;
        return l.gpu == L[0].gpu ? f >= 3 && first : f >= 2 && last;
    }
    // (the layers split over exactly two GPUs, the first one's a prefix of the trunk and the rest the second's - the
    //  layout HY4_PP pipelines, whether it runs or not (HY4_PP=0 too): HY4_EVEN_CHUNKS and HY4_ROUTE_SPLIT's half lane
    //  rate hold there alone.  Set once, by the load: both of HY4_PP's threads read it)
    bool two_layer_ = false;
    bool two_layer() const { return two_layer_; }
    bool find_two_layer() const {
        int a = -1, b = -1;
        bool order = G.size() == 2 && tp <= 1 && !L.empty();
        for (size_t i = 0; order && i < L.size(); ++i) {
            const int gi = L[i].gpu;
            if (i == 0) a = gi;
            else if (b < 0 && gi != a) b = gi;
            else if (b >= 0 && gi != b) order = false;
        }
        return order && a >= 0 && b >= 0;
    }
    static bool even_chunks() {
        static const bool even = nv_switch("HY4_EVEN_CHUNKS");   // (AMD, Intel: not measured, off)
        return even;
    }
    int plan_tc(int n) const {
        if (!even_chunks() || n <= Tc || !two_layer()) return Tc;
        const int N = (n + Tc - 1) / Tc;
        return std::min(Tc, ((n + N - 1) / N + 127) / 128 * 128);
    }
    // (HY4_PP_VISION: 0 no HY4_PP with a vision tower (the default with AMD and Intel), 1: with one, prompts with
    //  pictures to read in the serial loop, 2 (the default with NVIDIA): those too.  Their rows are in host memory
    //  before the forward and win_begin copies them over the image tokens' embeddings, chunk by chunk, once stage 0 has read the chunk before)
    static int pp_vision() {
        static const int n = nv_level("HY4_PP_VISION", 2, 2);
        return n;
    }
    int pp_check(int n, const char** why) const {
        const int tc = plan_tc(n);
        if (!pp.on || n <= tc || (!imgs.empty() && pp_vision() < 2) || spill()) return -2;
        std::vector<int> cT;
        pp_chunks(n, tc, cT);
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
        gp.at = p0;
        sh[s].eg_slot = pp.eg_two ? (k & 1) : 0;
        sh[s].eg_want = egp.live ? egp.seq0 + k : 0;
        const size_t a = s ? pp.split : 0, b = s ? L.size() : pp.split;
        size_t eg_at = b;   // (stage 1's last Engram layer)
        if (s == 1 && egp.live)
            for (size_t i = a; i < b; ++i)
                if (L[i].eg >= 0) eg_at = i;
        for (size_t i = a; i < b; ++i) {
            Layer& l = L[i];
            if (l.eg >= 0 && !engram(l, gp, T, err)) return false;   // (its lookups done: win_begin or engram() waited)
            if (i == eg_at) {
                CK(cudaEventRecord(pp.ev_eg[k & 1], gp.s));
                pp_post(pp.egq, k);
            }
            if (!attention(l, gp, T, p0, err)) return false;
            if (!ffn(l, gp, T, err)) return false;
        }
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
        const size_t xb = sizeof(float) * T * hc * E;
        if (!pp.host) {
            CK(cudaStreamWaitEvent(gb.s, pp.ev_s0[k & 1], 0));
            CK(cudaMemcpyPeerAsync(gb.x, gb.dev, ga.x, ga.dev, xb, gb.s));
        } else if (pp.in_runner) {   // (rd_stage0 put it out on a's stream: into b once it is there)
            CK(cudaStreamWaitEvent(gb.s, pp.ev_h1[k & 1], 0));
            CK(cudaMemcpyAsync(gb.x, pp.hb[0][k & 1], xb, cudaMemcpyHostToDevice, gb.s));
        } else {   // (out of a on its own stream once stage 0 is done and this buffer's last copy in is, then into b)
            CK(cudaSetDevice(ga.dev));
            CK(cudaStreamWaitEvent(pp.cs[0], pp.ev_s0[k & 1], 0));
            if (k >= 2) CK(cudaStreamWaitEvent(pp.cs[0], pp.ev_copied[k & 1], 0));
            CK(cudaMemcpyAsync(pp.hb[0][k & 1], ga.x, xb, cudaMemcpyDeviceToHost, pp.cs[0]));
            CK(cudaEventRecord(pp.ev_h1[k & 1], pp.cs[0]));
            k::submit(pp.cs[0]);
            CK(cudaSetDevice(gb.dev));
            CK(cudaStreamWaitEvent(gb.s, pp.ev_h1[k & 1], 0));
            CK(cudaMemcpyAsync(gb.x, pp.hb[0][k & 1], xb, cudaMemcpyHostToDevice, gb.s));
        }
        CK(cudaEventRecord(pp.ev_copied[k & 1], gb.s));
        pp_post(pp.copied, k);
        if (!pp_layers(1, k, err)) return false;
        CK(cudaSetDevice(gb.dev));
        if (pp.head1) {   // (the head here, after the layers, on b's stream: the serial loop's order on this GPU)
            pp_hpos = pp.pos[k % 3];
            const bool last = k + 1 == (int) pp.cT.size();
            const bool okh = head_tail(pp.ids + pp.off[(size_t) k], T, pp.cp0[(size_t) k], last ? pp.want : 0,
                                       pp.logits, err);
            pp_hpos = nullptr;
            if (!okh) return false;
            CK(cudaSetDevice(gb.dev));
            CK(cudaEventRecord(pp.ev_out[k & 1], gb.s));
            CK(cudaEventRecord(pp.ev_head[k & 1], gb.s));
            pp_post(pp.out, k);
            pp_post(pp.headq, k);
            return pp_snap(k, pp.split, L.size(), true, err);
        }
        if (k >= 1) {
            if (!pp_wait(pp.headq, k - 1)) return false;
            CK(cudaStreamWaitEvent(gb.s, pp.ev_head[(k - 1) & 1], 0));
        }
        if (!pp.host) {
            CK(cudaMemcpyPeerAsync(pp.hx, ga.dev, gb.x, gb.dev, xb, gb.s));
            CK(cudaEventRecord(pp.ev_out[k & 1], gb.s));
        } else {   // (out of b once the head two chunks back has read this buffer's copy in, then into hx on a)
            if (k >= 2) CK(cudaStreamWaitEvent(gb.s, pp.ev_out[k & 1], 0));
            CK(cudaMemcpyAsync(pp.hb[1][k & 1], gb.x, xb, cudaMemcpyDeviceToHost, gb.s));
            CK(cudaEventRecord(pp.ev_h2[k & 1], gb.s));
            k::submit(gb.s);
            CK(cudaSetDevice(ga.dev));
            CK(cudaStreamWaitEvent(pp.cs[1], pp.ev_h2[k & 1], 0));
            CK(cudaMemcpyAsync(pp.hx, pp.hb[1][k & 1], xb, cudaMemcpyHostToDevice, pp.cs[1]));
            CK(cudaEventRecord(pp.ev_out[k & 1], pp.cs[1]));
            k::submit(pp.cs[1]);
            CK(cudaSetDevice(gb.dev));
        }
        pp_post(pp.out, k);
        return pp_snap(k, pp.split, L.size(), false, err);
    }
    // (HY4_PP, --snap-every) the restore points in chunk k, (cp0, cp0 + T], that the rings hold once it is read
    void pp_points(int k) {
        std::vector<std::pair<int64_t, uint8_t*>>& v = pp.pts[(size_t) k];
        if (snaps.empty()) return;
        const int64_t p0 = pp.cp0[(size_t) k], p1 = p0 + pp.cT[(size_t) k], step = o.snap_every;
        for (int64_t s = (p0 / step + 1) * step; s <= p1; s += step) {
            const size_t i = (size_t) (s / step - 1);
            if (i >= snaps.size()) break;
            if (s - g.n_swa < std::max(ring_lo, p1 - ring)) continue;
            uint8_t* host = snap_mem(i);
            if (!host) break;
            v.push_back({s, host});
        }
    }
    bool pp_snap(int k, size_t a, size_t b, bool state, std::string& err) {
        for (const auto& q : pp.pts[(size_t) k])
            if ((a < b && !snap_layers(q.first, q.second, a, b, err)) || (state && !snap_state(q.first, q.second, err)))
                return false;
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
            std::string e;
            bool ok = true;
            for (int k = 0; ok; ++k) {   // (stop_at is lowered to k only before chunk k is posted)
                pp.cv.wait(lk, [&] { return pp.ready >= k || pp.stop_at <= k || pp.fail || pp.quit; });
                if (pp.stop_at <= k) break;
                lk.unlock();
                ok = pp_chunk1(k, e);
                lk.lock();
            }
            if (!ok) {
                pp.fail = true;
                if (pp.err.empty() && !e.empty()) pp.err = e;
            }
            pp.job_done = job;
            pp.cv.notify_all();
        }
    }
    // (HY4_PP) chunk k's stage 0 of the pipelined forward that pp_forward set up (pp.ids, pp.off, pp.cT, pp.cp0): its host
    // part (win_begin), the copy in, the first GPU's layers, then posted.  pp_forward's thread A calls it for every chunk, a
    // prompt read between the running requests' Rows from the runner's stage-0 thread
    bool pp_stage0(int k, std::string& err) {
        const int T = pp.cT[(size_t) k], E = g.n_embd;
        Gpu& ga = G[(size_t) pp.g0];
        pp_points(k);
        CK(cudaSetDevice(ga.dev));
        if (k >= 1) CK(cudaEventSynchronize(pp.ev_s0[(k - 1) & 1]));
        if (k >= 2 && pp.eg_two) {   // (the Engram rows' slot k & 1: stage 1 done with chunk k - 2's - with the head
                                      //  on stage 1 this thread waits for nothing else of it, so its post first)
            if (pp.head1 && !pp_wait(pp.out, k - 2)) return false;
            CK(cudaSetDevice(ga.dev));
            CK(cudaEventSynchronize(pp.ev_out[k & 1]));
        }
        eg_wslot = pp.eg_two ? (k & 1) : 0;
        if (!win_begin(pp.ids + pp.off[(size_t) k], T, pp.cp0[(size_t) k], err, pp.pos[k % 3])) return false;
        if (k >= 1 && !pp.in_runner) {   // (in the runner rd_stage0 put chunk k - 1's ga.x out on ga.s: stream order)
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
        return pp_snap(k, 0, pp.split, false, err);
    }
    // (HY4_PP) Model::forward's chunks pipelined: thread A's side - for chunk k its host part (win_begin), stage 0,
    // then the head of chunk k - 1; the last chunk's head after the loop, then the head's stream drained.  end and
    // st.tokens moved at the end past the chunks whose heads were seen done (ok_n)
    bool pp_forward(const int* ids, int n, int64_t pos0, int want, float* logits_out, std::string& err) {
        const int hc = g.hc;
        (void) hc;
        std::vector<int> cT, off;
        std::vector<int64_t> cp0;
        pp_chunks(n, plan_tc(n), cT);
        for (int k = 0, done = 0; k < (int) cT.size(); done += cT[(size_t) k++]) {
            off.push_back(done);
            cp0.push_back(pos0 + done);
        }
        const int N = (int) cT.size();
        int ok_n = 0;
        const double t_pp = now_s();
        rk.p0 = -1;   // (RowsKept: the chunks' rows take the place of the kept ones)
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
            pp.ids = ids;
            pp.off = off;
            pp.want = want;
            pp.logits = logits_out;
            pp.ready = pp.copied = pp.out = pp.headq = pp.egq = -1;
            pp.stop_at = N;
            pp.pts.assign((size_t) N, {});
            pp.fail = false;
            pp.err.clear();
        }
        if (pp.eg_two && eg_pipe_ok(cT.back())) {   // (HY4_EG_PIPE: every chunk's lookups, beside the stages)
            std::vector<EgJob> jobs;
            for (int k = 0; k < N; ++k) jobs.push_back(EgJob{cT[(size_t) k], cp0[(size_t) k], k & 1});
            eg_pipe_begin(std::move(jobs), true);
        }
        {
            std::lock_guard<std::mutex> lk(pp.mu);
            ++pp.job;
        }
        pp.cv.notify_all();
        Gpu& ga = G[(size_t) pp.g0];
        Gpu& hg = G[(size_t) head_gpu];
        auto stage0 = [&](int k) -> bool { return pp_stage0(k, err); };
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
            return pp_snap(k, 0, 0, true, err);
        };
        int M = N, said = 0;   // (the chunks run: fewer than N once the caller's stop is seen; the chunks reported)
        auto report = [&](int c) {   // (the first c chunks done; all of them: the forward's return says so)
            if (c <= said || c >= N) return;
            said = c;
            if (pp.read) pp.read(off[(size_t) c - 1] + cT[(size_t) c - 1]);
        };
        // (before chunk k: the chunks done reported, and the caller's stop: M = k.  The waits are the ones stage0
        //  begins with - with the Engram rows' two slots and the head on stage 1 chunk k - 2's end, elsewhere that
        //  chunk's end is asked for, not waited for)
        auto between = [&](int k) -> bool {
            if (k < 1 || (pp.stop == nullptr && !pp.read)) return true;
            CK(cudaSetDevice(ga.dev));
            CK(cudaEventSynchronize(pp.ev_s0[(k - 1) & 1]));
            if (k >= 2) {
                bool queued;
                {
                    std::lock_guard<std::mutex> lk(pp.mu);
                    queued = pp.headq >= k - 2;
                }
                if (pp.eg_two && pp.head1) {
                    if (!pp_wait(pp.headq, k - 2)) return false;
                    CK(cudaEventSynchronize(pp.ev_head[(k - 2) & 1]));
                    report(k - 1);
                } else if (queued) {
                    CK(cudaSetDevice(hg.dev));
                    const cudaError_t q = cudaEventQuery(pp.ev_head[(k - 2) & 1]);
                    if (q == cudaSuccess) report(k - 1);
                    else if (q != cudaErrorNotReady) CK(q);
                    CK(cudaSetDevice(ga.dev));
                }
            }
            if (pp.stop != nullptr && pp.stop->load()) {
                {
                    std::lock_guard<std::mutex> lk(pp.mu);
                    pp.stop_at = M = k;
                }
                pp.cv.notify_all();
            }
            return true;
        };
        auto run = [&]() -> bool {
            if (pp.head1) {   // (thread B runs each chunk's head: stage 0 of every chunk here, then the last head)
                for (int k = 0; k < M; ++k) {
                    if (!between(k)) return false;
                    if (k >= M) break;
                    if (!stage0(k)) return false;
                    if (k::errors()) {
                        err = "a kernel failed (above)";
                        return false;
                    }
                }
                if (M >= 2 && pp.read) {
                    if (!pp_wait(pp.headq, M - 2)) return false;
                    CK(cudaSetDevice(hg.dev));
                    CK(cudaEventSynchronize(pp.ev_head[(M - 2) & 1]));
                    report(M - 1);
                }
                if (!pp_wait(pp.headq, M - 1)) return false;
                CK(cudaSetDevice(hg.dev));
                CK(cudaStreamSynchronize(hg.s));
                if (k::errors()) {
                    err = "a kernel failed (above)";
                    return false;
                }
                ok_n = M;
                return true;
            }
            for (int k = 0; k < M; ++k) {
                if (!between(k)) return false;
                if (k >= M) break;
                if (!stage0(k)) return false;
                if (k >= 1 && !head_k(k - 1, 0)) return false;
                if (k::errors()) {
                    err = "a kernel failed (above)";
                    return false;
                }
            }
            if (!head_k(M - 1, M == N ? want : 0)) return false;   // (it waited for the head before: M - 1 chunks done)
            report(M - 1);
            CK(cudaSetDevice(hg.dev));
            CK(cudaStreamSynchronize(hg.s));
            if (k::errors()) {
                err = "a kernel failed (above)";
                return false;
            }
            ok_n = M;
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
        eg_pipe_end();   // (HY4_EG_PIPE; a failed forward's: its waits ended by pp_failed)
        if (!ok) {
            for (int gi : {pp.g0, pp.g1}) (void) G[(size_t) gi].quiet();
            for (cudaStream_t c : pp.cs)
                if (c) cudaStreamSynchronize(c);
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
        st.streamed_dma += s1.streamed_dma;
        s1 = Stats();
        for (int k = 0; k < ok_n; ++k) {   // (the serial loop's end and st.tokens: the chunks seen done)
            end = cp0[(size_t) k] + cT[(size_t) k];
            st.tokens += cT[(size_t) k];
            if (ok)   // (the restore points in it are held now)
                for (const auto& q : pp.pts[(size_t) k])
                    snaps[(size_t) (q.first / o.snap_every - 1)] = SnapPoint{q.first, snap_id(q.first)};
        }
        if (ok && chat_hash) {   // (tests)
            std::vector<int64_t> at;
            for (int k = 0; k < ok_n; ++k)
                for (const auto& q : pp.pts[(size_t) k]) at.push_back(q.first);
            ok = snap_say(at, "read alone", err);
        }
        // (HY4_PP: the serial path hashes a window's logits in window(), the wrapper this forward does not go
        //  through - the last chunk's `want` rows (the only chunk with want > 0, as the serial loop's last window)
        //  fed to the same HY4_LOGIT_HASH hook, the same rows in the same order, so PP0 and PP1 print the same hash
        //  and row count; the head's logits_out is host-synced by run()'s final cudaStreamSynchronize(hg.s))
        if (ok && M == N && logit_hash && want > 0 && logits_out != nullptr) {
            const size_t nh = (size_t) want * g.n_vocab;
            for (size_t i = 0; i < nh; ++i) {
                uint32_t b;
                std::memcpy(&b, logits_out + i, 4);
                lh_sum = (lh_sum ^ b) * 1099511628211ull;
            }
            lh_rows += want;
        }
        if (ok && M < N)
            std::fprintf(stderr, "maya-hy4: PP: forward n=%d stopped after %d of %d chunks, %.1f ms\n", n, M, N,
                         (now_s() - t_pp) * 1e3);
        else if (ok)
            std::fprintf(stderr, "maya-hy4: PP: forward n=%d chunks=%d pipelined, %.1f ms\n", n, N,
                         (now_s() - t_pp) * 1e3);
        return ok;
    }

    // ---- --parallel N: a prompt read BETWEEN the running requests' Rows.
    // The read's chunks are items of the Rows runner's two queues (hy4_read_items.hpp: kRowSlots + the chunk): each
    // stage's thread takes chunk halves and Rows halves in the order they come, so neither GPU drains for the other.  The
    // read is cut in the chunks of the whole read (pp_chunks over all of it, as pp_forward), so its rows meet the same kernels
    // with the same T as read alone.  One read at a time.  Only on the layout the runner has (two GPUs, the head on the
    // second) with the hand-off through pinned host memory (pp.host: GeForce cards): elsewhere rd_begin says why and
    // the caller reads the prompt whole, as before.  The order of a read with the runner (rd_turn on each stage's thread):
    //   a line waits (ChatJoin::line): stage 0's thread between two items asks the serving side (ChatJoin::ask), a read to
    //   weave in: live + 1, rd_begin, chunk 0 queued  ->  each chunk's halves, what follows queued (ReadItems)  ->  stage 1's
    //   thread after the last chunk: rd_end  ->  stage 0's thread between two items: rd_settle (the read's end, tokens and
    //   restore points into its place), ChatJoin::join and rows_join (its answer joins the Rows), then live - 1.
    //   rd_run_end after the run: a read cut by a failure ended, its request told
    struct RdJob {
        ReadItems it;                    // (its chunks as runner items: runner.mu's)
        int place = -1;                  // (its request's place: its caches bound for each half)
        int N = 0;                       // (chunks)
        int done = 0;                    // (chunks through stage 1: stage 1's thread, read after the read)
        std::vector<int> ids;            // (its own copy: the Rows' binds do not reach it)
        int64_t pos0 = 0;
        double t0 = 0;
        bool on = false;                 // (rd_begin to rd_end)
        bool due = false;                // (rd_end done, rd_settle not yet: runner.mu's)
        bool ok = false;                 // (rd_end's verdict)
        bool asked = false;              // (req came from ChatJoin::ask: its join is due)
        ChatRead req;
        double held = 0;                 // (ms its last chunk's stage 1 had the first GPU: no Rows began there)
        const std::atomic<bool>* stop = nullptr;   // (its request's STOP)
        // (--snap-every: the restore points before pos0 that the read writes over, taken before its chunk 0 - stage 0's
        //  layers in rd_begin, stage 1's and the head's state in chunk 0's stage 1 - and held at rd_settle)
        std::vector<std::pair<int64_t, size_t>> pre;
    } rd;
    // a read waiting for the runner's stage-0 thread (runner.mu's)
    struct RdWant {
        bool on = false;                 // (posted, not taken)
        int place = -1;
        std::vector<int> ids;
        int64_t pos0 = 0;
        const std::atomic<bool>* stop = nullptr;
        ChatRead req;                    // (ChatJoin::ask's, for its join)
    } rdw;
    // whether stage `stage`'s thread has read work beside its queue (runner.mu held): a posted read, a read to settle
    bool rd_wake(int stage) const {
        return stage == 0 && ((rdw.on && (rd_parked() || rd_place_free(rdw.place))) || rd.due || rd_line());
    }
    // a line waits for ChatJoin::ask (runner.mu held): asked also while a read is under way, the ended answers told then
    bool rd_line() const {
        return runner.join != nullptr && runner.join->line != nullptr && runner.join->ask && rr.run != nullptr &&
               runner.join->line->load();
    }
    bool rd_parked() const { return runner.pause != nullptr && runner.pause->load(); }
    // whether rows_free_place would give `place` now (runner.mu held): no entry there in a slot or waiting to join, none
    // parked (an entry's ended is this thread's once it is not held - rows_free_place's rule)
    bool rd_place_free(int place) const {
        if (rr.run == nullptr) return true;
        const std::vector<ChatJob>& jobs = *rr.run;
        for (size_t i = 0; i < jobs.size(); ++i) {
            if ((i < rr.free.size() && rr.free[i]) || jobs[i].chat != place) continue;
            if (rows_held((int) i) || !jobs[i].ended) return false;
        }
        return true;
    }
    // whether a read of n tokens can go between the Rows: pp_check's rules but one, a read of one chunk goes too (its two
    // halves are items like a longer read's, the same layers with the same T as read alone; a follow-up turn's tail is
    // often shorter than a chunk).  Every chunk above the token window's rows, as pp_check asks
    bool rd_can(int n) const {
        if (!pp.on || !pp.head1 || !pp.host || n <= W || !imgs.empty() || spill()) return false;
        std::vector<int> cT;
        pp_chunks(n, plan_tc(n), cT);
        for (int T : cT)
            if (T <= W) return false;
        if (route.any && route.mode == 0) return false;               // (the prompt route measured)
        if (q4x_builder.joinable() && !q4x_over.load()) return false;   // (the 4-bit builder runs)
        return !(q4x_adaptive && !q4x_decided);
    }
    // the set-up, on stage 0's thread with nothing of the read's place in flight: the place's sequence moved to pos0 and
    // the ids in (Model::forward's fwd_begin for it), the restore points the read writes over (stage 0's half), the chunks
    // as pp_forward sets them up (no thread B: the runner's stage-1 thread runs pp_chunk1).  Returns the chunks, 0 with
    // err set: not here (the caller reads it whole)
    int rd_begin(int place, const int* ids, int n, int64_t pos0, int want, float* logits, const std::atomic<bool>* stop,
                 std::string& err) {
        if (!pp.on || !pp.head1 || !pp.host) {
            err = "a read between answers needs HY4_PP with the head on the second GPU and the hand-off through host memory";
            return 0;
        }
        if (!ReadItems::may_begin(rd.place, false) || n < 1) {
            err = n < 1 ? "nothing to read" : "a read runs already";
            return 0;
        }
        if (!rd_can(n)) {
            err = "a prompt of " + std::to_string(n) + " tokens is not read between the answers here";
            return 0;
        }
        chat_bind(0, place);
        if (pos0 > end || pos0 + n > chat_ctx(place) ||
            !ring_holds(pos0, end, ring_lo, ring, (int64_t) std::max(g.n_swa, g.ix_kpool) - 1)) {
            err = "no room for " + std::to_string(n) + " tokens at " + std::to_string(pos0);
            return 0;
        }
        want = std::max(0, std::min(want, std::min(n, W)));
        rd = RdJob();
        rd.place = place;
        rd.ids.assign(ids, ids + n);
        rd.pos0 = pos0;
        rd.stop = stop;
        rd.t0 = now_s();
        // (fwd_begin's part for one sequence: no HY4_HOT record - a prompt's rows are not a token window's - nor late rows)
        ring_lo = ring_lo_at(pos0, ring_lo, end, ring);
        snap_drop(snaps, pos0);
        snap_pic.clear();   // (a prompt with pictures is not read here: those of the place's last one are not its own)
        tokens.resize((size_t) pos0);
        mtp_done = std::min(mtp_done, pos0);
        mtp_apos = -1;
        tokens.insert(tokens.end(), ids, ids + n);
        end = pos0;
        if (!snaps.empty()) {   // (snap_take's points, stage 0's layers here on their streams before chunk 0's)
            const int64_t step = o.snap_every;
            for (int64_t s = snap_first(pos0, ring_lo, ring, g.n_swa, step); s <= pos0; s += step) {
                const size_t i = (size_t) (s / step - 1);
                if (i >= snaps.size()) break;
                if (snaps[i].at == s) continue;
                uint8_t* host = snap_mem(i);
                if (!host) break;
                if (!snap_layers(s, host, 0, pp.split, err)) return 0;
                rd.pre.emplace_back(s, i);
            }
        }
        // (the read's bounds, as Model::forward's after Model::reading: HY4_LANE_FULL and HY4_ROUTE_THREE split the first and
        //  the last chunk's experts by them, so without them other sums and other tokens than the same read
        //  alone.  Rows do not look at them: those rules are for chunks above the token window)
        span_a = pos0;
        span_b = pos0 + n;
        std::vector<int> cT, off;
        std::vector<int64_t> cp0;
        pp_chunks(n, plan_tc(n), cT);
        for (int k = 0, done = 0; k < (int) cT.size(); done += cT[(size_t) k++]) {
            off.push_back(done);
            cp0.push_back(pos0 + done);
        }
        rd.N = (int) cT.size();
        {
            std::lock_guard<std::mutex> lk(pp.mu);
            pp.cT = cT;
            pp.cp0 = cp0;
            pp.ids = rd.ids.data();
            pp.off = off;
            pp.want = want;
            pp.logits = logits;
            pp.ready = pp.copied = pp.out = pp.headq = pp.egq = -1;
            pp.stop_at = rd.N;
            pp.pts.assign((size_t) rd.N, {});
            pp.fail = false;
            pp.err.clear();
            pp.in_runner = true;
        }
        // (HY4_EG_PIPE: every chunk's lookups beside the stages, from the read's own tokens - eg_own's copy, shared by its
        //  chunks: the Rows' chat_bind(0, ..) exchanges `tokens` under the lookups' threads)
        if (pp.eg_two && eg_pipe_ok(cT.back())) {
            const EgOwn own = eg_own(place, ids, n, pos0);
            std::vector<EgJob> jobs;
            for (int k = 0; k < rd.N; ++k) jobs.push_back(EgJob{cT[(size_t) k], cp0[(size_t) k], k & 1, own});
            eg_pipe_begin(std::move(jobs), true);
        }
        rd.it.begin(rd.N);
        rd.on = true;
        return rd.N;
    }
    // the read's bounds still those rd_begin set (every chunk, both stages): else its experts would be split another way than
    // alone, which shows in the tokens only
    bool rd_span(std::string& err) const {
        if (span_a == rd.pos0 && span_b == rd.pos0 + (int64_t) rd.ids.size()) return true;
        err = "the read's bounds were changed under it";
        return false;
    }
    // chunk k's positions still those win_begin wrote: its host slot is read twice, by stage 0 and later by stage 1's copy to
    // the second GPU, and between the two the runner's threads work for the running answers
    bool rd_pos(int k, std::string& err) const {
        const int *p = pp.pos[k % 3], *lo = p + Tc, *nk = lo + Tc;   // (win_begin's three rows)
        const int64_t p0 = pp.cp0[(size_t) k];
        for (int t = 0; t < pp.cT[(size_t) k]; ++t)
            if (p[t] != (int) (p0 + t) || lo[t] != std::max(0, p[t] - g.n_swa + 1) || nk[t] != p[t] - lo[t] + 1) {
                err = "the positions of the read's chunk " + std::to_string(k) + " were changed under it: row " + std::to_string(t) +
                      " has " + std::to_string(p[t]) + ", not " + std::to_string(p0 + t);
                return false;
            }
        return true;
    }
    // chunk k's stage 0 (the runner's stage-0 thread): the read's place bound for it, then pp_stage0, then its state out to
    // host memory on stage 0's stream before any Rows' stage 0 can write that buffer (pp_chunk1 takes it from there)
    bool rd_stage0(int k, std::string& err) {
        if (!rd.on || k >= rd.N) {
            err = "no read chunk " + std::to_string(k);
            return false;
        }
        if (!rd_span(err)) return false;
        Gpu& ga = G[(size_t) pp.g0];
        // (the Rows' host rows h_x read by stage 0's GPU before win_begin writes it anew: rows_in_use)
        if (rr.rows_in_use >= 0) {
            CK(cudaSetDevice(ga.dev));
            CK(cudaEventSynchronize(rr.b[rr.rows_in_use].ev_read));
            rr.rows_in_use = -1;
        }
        // (at most two chunks ahead of stage 1: win_begin writes the host ring pp.pos[k % 3] on the CPU, and
        //  chunk k - 3's stage 1 copies that slot to the second GPU on its stream.  pp_forward's thread A cannot run that far
        //  ahead, the runner's stage 0 can, when stage 1 is busy with Rows: chunk k - 2's copies in done, so k - 3's are.
        //  The same wait lets ev_copied[k & 1] below be chunk k - 2's record.  ReadItems::may_run0, tested in
        //  tests/hy4_read_items_test.cpp.  A failure of the runner ends the wait: rd_abort)
        if (k >= 2) {
            if (!pp_wait(pp.copied, k - 2)) {
                err = pp.err.empty() ? "PP: stopped" : pp.err;
                return false;
            }
            CK(cudaSetDevice(G[(size_t) pp.g1].dev));
            CK(cudaEventSynchronize(pp.ev_copied[(k - 2) & 1]));
        }
        chat_bind(0, rd.place);
        ga.late = {};
        if (!pp_stage0(k, err)) return false;
        // (its state out on ga.s, in the stream order of the GPU's work: safe because the runner queues every Rows' stage 0
        //  on ga.s too - a Rows on another stream of GPU a could overwrite ga.x first)
        CK(cudaSetDevice(ga.dev));
        if (k >= 2) CK(cudaStreamWaitEvent(ga.s, pp.ev_copied[k & 1], 0));   // (its buffer's chunk k - 2 is in b)
        CK(cudaMemcpyAsync(pp.hb[0][k & 1], ga.x, sizeof(float) * pp.cT[(size_t) k] * g.hc * g.n_embd,
                           cudaMemcpyDeviceToHost, ga.s));
        CK(cudaEventRecord(pp.ev_h1[k & 1], ga.s));
        k::submit(ga.s);
        rr.wait_s0 = pp.ev_s0[k & 1];   // (the next Rows' rows_begin writes h_x once the chunk's copy in has read it)
        return true;
    }
    // chunk k's stage 1 (the runner's stage-1 thread): the place bound for it, chunk 0's restore points (stage 1's half),
    // the layers, the head (the logits on the read's last chunk)
    bool rd_stage1(int k, std::string& err) {
        if (!rd_span(err)) return false;
        Gpu& gb = G[(size_t) pp.g1];
        chat_bind(1, rd.place);
        gb.late = {};
        if (k == 0)
            for (const auto& q : rd.pre)
                if (!snap_layers(q.first, snap_host[q.second], pp.split, L.size(), err) ||
                    !snap_state(q.first, snap_host[q.second], err))
                    return false;
        if (!pp_chunk1(k, err)) return false;
        if (!rd_pos(k, err)) return false;
        rd.done = k + 1;
        return true;
    }
    // the read's end (stage 1's thread after its last queued chunk, or rd_run_end after a failure): the head's stream
    // drained, the Engram pipe ended.  ok false: the place's caches may hold part of a chunk (the caller reads its prompt
    // again, as read_prompt's lost())
    bool rd_end(bool ok, std::string& err) {
        if (!rd.on) return ok;
        Gpu& hg = G[(size_t) head_gpu];
        if (ok && (cudaSetDevice(hg.dev) != cudaSuccess || cudaStreamSynchronize(hg.s) != cudaSuccess || k::errors())) {
            err = "a kernel failed (above)";
            ok = false;
        }
        if (!ok) {
            pp_failed(err);
            for (int gi : {pp.g0, pp.g1}) (void) G[(size_t) gi].quiet();
        }
        eg_pipe_end();
        {
            std::lock_guard<std::mutex> lk(pp.mu);
            pp.in_runner = false;
        }
        // (eg_wslot and sh[0].eg_slot left as they are: a Rows may be in stage 0, and every Rows sets its own slot before
        //  its layers - chats_home puts them back to 0 when the run ends)
        pp_hpos = nullptr;
        rd.on = false;
        rd.ok = ok;
        if (ok)
            std::fprintf(stderr, "maya-hy4: PP: read n=%d chunks=%d of %d between answers, %.1f ms, first GPU held %.1f ms\n",
                         (int) rd.ids.size(), rd.done, rd.N, (now_s() - rd.t0) * 1e3, rd.held);
        return ok;
    }
    // the read's chunks into its place's sequence (stage 0's thread with nothing in stage 0, or after the run): end,
    // st.tokens, the restore points; a STOP's tokens cut at its end.  A failed read: its place cut back to pos0 (its rows
    // past it are read again).  Returns the tokens settled
    int rd_settle() {
        chat_bind(0, rd.place);
        if (!rd.ok) rd.done = 0;
        end = rd.pos0;
        for (int k = 0; k < rd.done; ++k) {
            end = pp.cp0[(size_t) k] + pp.cT[(size_t) k];
            st.tokens += pp.cT[(size_t) k];
            for (const auto& q : pp.pts[(size_t) k])
                snaps[(size_t) (q.first / o.snap_every - 1)] = SnapPoint{q.first, snap_id(q.first)};
        }
        if (rd.ok)
            for (const auto& q : rd.pre) snaps[q.second] = SnapPoint{q.first, snap_id(q.first)};
        if (rd.ok && chat_hash) {   // (tests)
            std::vector<int64_t> at;
            for (const auto& q : rd.pre) at.push_back(q.first);
            for (int k = 0; k < rd.done; ++k)
                for (const auto& q : pp.pts[(size_t) k]) at.push_back(q.first);
            std::string e;
            if (!snap_say(at, "read between answers", e)) std::fprintf(stderr, "maya-hy4: restore points: no hash: %s\n", e.c_str());
        }
        if ((int64_t) tokens.size() > end) tokens.resize((size_t) end);
        const int n = (int) (end - rd.pos0);
        rd = RdJob();
        return n;
    }
    // a failure of the runner (runner.mu held, rows_stage's fail paths): a read's waits on the pipeline's handshakes end
    void rd_abort(const std::string& e) {
        if (rd.on) pp_failed(e.empty() ? std::string("the runner stopped") : e);
    }
    // stage `stage`'s thread, runner.mu held (lk), before it takes a Rows: the read's work, if any is its turn - a waiting
    // line asked (stage 0), a read begun (stage 0), a read's end settled and its answer joined (stage 0), or the read chunk at
    // the queue's front run and what follows it queued.  True: it did one of them (the caller waits again), false: the front
    // is a Rows or nothing
    bool rd_turn(int stage, std::unique_lock<std::mutex>& lk) {
        std::string e;
        if (stage == 0 && rd.due) {   // (the read's last chunk is through stage 1: stage 0 has nothing in flight of it)
            const bool asked = rd.asked;
            const ChatRead r = rd.req;
            lk.unlock();
            const int read = rd_settle();
            ChatJob j;
            const bool add = asked && runner.join->join(r, read, true, j);
            lk.lock();
            rd.due = false;
            if (add && !rows_join(std::move(j), e) && !runner.fail) {
                runner.fail = true;
                if (runner.err.empty()) runner.err = "a request read between answers did not join them: " + e;
            }
            --runner.live;   // (the read's, after its join: an idle runner would end before it)
            runner.cv.notify_all();
            return true;
        }
        if (stage == 0 && rd_line()) {   // (the serving side takes the lines: a request to read between the Rows, or none)
            const bool can = ReadItems::may_begin(rd.place, rdw.on);   // (not rd.on and rd.due: may_begin's header says why)
            bool taken = false;
            ++runner.live;   // (ask's own: the last answer may end meanwhile, and stage 1's thread must not leave then)
            ChatRead r;
            lk.unlock();
            const bool got = runner.join->ask(r, can);
            lk.lock();
            if (got && (!can || r.ids.empty() || r.chat < 0)) {   // (not asked for: told as refused)
                lk.unlock();
                ChatJob j;
                (void) runner.join->join(r, -1, true, j);
                lk.lock();
            } else if (got) {
                rdw = RdWant();
                rdw.on = true;
                rdw.place = r.chat;
                rdw.ids = r.ids;
                rdw.pos0 = r.pos;
                rdw.stop = r.stop;
                rdw.req = std::move(r);
                taken = true;   // (ask's count is the read's now: until its join)
            }
            if (!taken) --runner.live;
            runner.cv.notify_all();
            return true;
        }
        if (stage == 0 && rdw.on && rd_parked()) {   // (the answers park: a read not begun is told as refused)
            RdWant w = std::move(rdw);
            rdw = RdWant();
            lk.unlock();
            ChatJob j;
            (void) runner.join->join(w.req, -1, true, j);
            lk.lock();
            --runner.live;
            runner.cv.notify_all();
            return true;
        }
        if (stage == 0 && rdw.on) {
            // (an answer that ended at its place - a follow-up turn - is through its last window first, then its place
            //  cleaned: rows_free_place.  Not yet: the next turn asks again, the Rows go on meanwhile)
            std::string why;
            if (!rows_free_place(rdw.place, why)) return false;
            RdWant w = rdw;
            rdw.on = false;
            lk.unlock();
            const int n = rd_begin(w.place, w.ids.data(), (int) w.ids.size(), w.pos0, 0, nullptr, w.stop, e);
            lk.lock();
            if (n > 0) {
                rd.asked = true;
                rd.req = std::move(w.req);
                runner.q[0].push_back(ReadItems::item(0));
            } else {   // (refused: nothing moved, or (rd.place set) its place cut back to pos0)
                const bool moved = rd.place >= 0;
                lk.unlock();
                if (moved) (void) rd_settle();
                ChatJob j;
                (void) runner.join->join(w.req, moved ? 0 : -1, true, j);
                std::fprintf(stderr, "maya-hy4: a prompt read between answers refused: %s\n", e.c_str());
                lk.lock();
                --runner.live;
            }
            runner.cv.notify_all();
            return true;
        }
        if (runner.q[stage].empty() || !ReadItems::is_read(runner.q[stage].front())) return false;
        const int item = runner.q[stage].front(), k = ReadItems::chunk(item);
        runner.q[stage].pop_front();
        // (the last chunk's stage 1 uses the first GPU too, as alone - three_start: stage 0's ids, weights, latents and sum,
        //  its streams.  So the Rows in stage 0 ends first, what it queued runs before three_start's on the same stream, and
        //  no other begins meanwhile.  ReadItems::may_rows0 / may_last1, tested in tests/hy4_read_items_test.cpp)
        const bool alone1 = stage == 1 && rd.it.last(k);
        double th = 0;
        if (alone1) {
            rd.it.alone1 = true;
            runner.cv.wait(lk, [&] { return runner.fail || rd.it.may_last1(); });
            if (runner.fail) return true;   // (rows_stage ends, rd_run_end tells the read)
            th = now_s();
        }
        lk.unlock();
        if (stage == 1) chats_core();
        bool ok = stage == 0 ? rd_stage0(k, e) : rd_stage1(k, e);
        if (ok && stage == 1 && !alone1 && runner.join->told)   // (its last layer may still run on the GPU)
            runner.join->told(pp.off[(size_t) k] + pp.cT[(size_t) k]);
        bool last = false;
        lk.lock();
        if (alone1) {
            rd.held = (now_s() - th) * 1e3;
            rd.it.alone1 = false;
            runner.cv.notify_all();   // (before rd_end's wait: it is the second GPU's)
        }
        if (ok && stage == 0) {
            int to1, n0;
            rd.it.after0(k, rd.stop != nullptr && rd.stop->load(), to1, n0);
            // (a STOP: HY4_EG_PIPE's thread waits for no chunk past it - rd_end joins that thread.  runner.mu, then pp.mu,
            //  as rd_abort.  tools/test_hy4_read_stop.py runs these lines)
            if (n0 < 0) pp_post(pp.stop_at, rd.it.stop_at);
            runner.q[1].push_back(to1);
            if (n0 >= 0) runner.q[0].push_back(n0);
        } else if (ok) {
            last = rd.it.after1(k);
        }
        if (last) {   // (its live stays until stage 0 has settled it and its answer joined)
            lk.unlock();
            ok = rd_end(true, e);
            lk.lock();
            rd.due = ok;
        }
        if (!ok && !runner.fail) {
            runner.fail = true;
            if (runner.err.empty()) runner.err = "a prompt read between answers: " + e;
            rd_abort(e);
        }
        runner.cv.notify_all();
        return true;
    }
    // rows_go after the run (both stage threads joined): a read cut by a failure ended and settled, its request told (no
    // job taken), a read that was asked for and never begun told as refused
    void rd_run_end() {
        std::string e;
        if (rd.on) (void) rd_end(false, e);
        if (rd.place >= 0) {
            const bool asked = rd.asked;
            const ChatRead r = rd.req;
            const int read = rd_settle();
            ChatJob j;
            if (asked) (void) runner.join->join(r, read, false, j);
        }
        rd.due = false;
        if (rdw.on) {
            rdw.on = false;
            ChatJob j;
            (void) runner.join->join(rdw.req, -1, false, j);
        }
    }

    // ------------------------------------------------------------ ONE GPU: a request's read between the Rows
    // rows_go's loop on one GPU (one slot, the caller's thread): after a Rows' accept and before the next Rows, rd1_turn -
    // the lines asked for (ChatJoin::ask, as rd_turn), a read's next chunk, or its join.  A chunk is a window of up to
    // --chunk tokens on the read's place, as the serving side's read_prompt reads it alone there (Model::reading's span
    // over the read, one Model::forward a chunk, one window each: plan_tc is --chunk on one GPU), so its caches get the
    // same bits; the read's last token is its answer's first window among the Rows (ChatJoin::join), as on two GPUs
    struct Rd1 {
        bool on = false;                 // (asked for, not joined or told)
        int place = -1;
        std::vector<int> ids;
        int64_t pos0 = 0;
        int done = 0;                    // (tokens read)
        double t0 = 0;
        const std::atomic<bool>* stop = nullptr;
        ChatRead req;
    } rd1;
    // whether a read of n tokens can go between the Rows on one GPU: rows_go's one-slot loop, the layers on one GPU (two
    // layer GPUs without HY4_PP read alone in HY4_EVEN_CHUNKS' plan, which the serving side asks of Model::chunks), every
    // chunk above the token window's rows, no picture, no spill, nothing measured or recorded while the prompt is read
    bool rd1_can(int n) const {
        if (pp.on || two_layer() || tp > 1 || n <= W || !imgs.empty() || spill() || prof || dump || inject) return false;
        if (route.any && route.mode == 0) return false;               // (the prompt route measured)
        if (q4x_builder.joinable() && !q4x_over.load()) return false;   // (the 4-bit builder runs)
        return !(q4x_adaptive && !q4x_decided);
    }
    bool rd1_busy() const { return rd1.on; }
    // the read's next chunk (its place free): Model::forward of those tokens - fwd_begin's part for one sequence (no
    // HY4_HOT record: a prompt's rows are not a token window's, as rd_begin), the restore points, the window - after the
    // state the Rows left that an alone read does not have (chats_home's: the Engram slot 0, no picks taken, lookups anew)
    bool rd1_chunk(std::string& err) {
        // (Model::forward's chunk of n tokens: plan_tc - --chunk on one GPU, called so that a later rule cannot split them)
        const int n = (int) rd1.ids.size(), T = std::min(plan_tc(n), n - rd1.done);
        const int64_t p0 = rd1.pos0 + rd1.done;
        const int* ids = rd1.ids.data() + rd1.done;
        chat_bind_all(rd1.place);
        if (rd1.done == 0 && (p0 > end || rd1.pos0 + n > chat_ctx(rd1.place) ||
                              !ring_holds(p0, end, ring_lo, ring, (int64_t) std::max(g.n_swa, g.ix_kpool) - 1))) {
            err = "no room for " + std::to_string(n) + " tokens at " + std::to_string(p0);
            return false;
        }
        eg_wslot = sh[0].eg_slot = sh[1].eg_slot = 0;
        sh[0].eg_want = sh[1].eg_want = 0;
        sh[0].pend = sh[1].pend = nullptr;
        eg_lz = EgLazy();
        hot.rec = false;
        tops_n = 0;
        span_a = rd1.pos0;   // (Model::reading's: the read's tokens, its last token not among them)
        span_b = rd1.pos0 + n;
        for (Gpu& q : G) q.late = {};
        ring_lo = ring_lo_at(p0, ring_lo, end, ring);
        snap_drop(snaps, p0);
        snap_pic.clear();    // (as rd_begin)
        tokens.resize((size_t) p0);
        mtp_done = std::min(mtp_done, p0);
        mtp_apos = -1;
        tokens.insert(tokens.end(), ids, ids + T);
        end = p0;
        if (!snap_take(p0, err)) return false;
        if (!window(ids, T, p0, 0, nullptr, err)) return false;
        if (!sp_err.empty()) {
            err = sp_err;
            return false;
        }
        rd1.done += T;
        end = p0 + T;
        st.tokens += T;
        hot.rec = false;
        return true;
    }
    // the read told (join): its answer to the Rows (rows_join) where the serving side takes it.  ok false: a failure, its
    // place cut back to where the read began (read again, as read_prompt's lost())
    bool rd1_join(bool ok, std::string& err) {
        const ChatRead r = rd1.req;
        int read = rd1.done;
        if (!ok && rd1.done > 0) {
            chat_bind_all(rd1.place);
            end = std::min(end, rd1.pos0);
            if ((int64_t) tokens.size() > end) tokens.resize((size_t) end);
            read = 0;
        }
        if (ok && rd1.done > 0)
            std::fprintf(stderr, "maya-hy4: read n=%d of %d between answers on one GPU, %.1f ms\n", rd1.done,
                         (int) rd1.ids.size(), (now_s() - rd1.t0) * 1e3);
        rd1 = Rd1();
        ChatJob j;
        const bool add = runner.join->join(r, read, ok, j);
        if (!add || !ok) return ok;
        std::lock_guard<std::mutex> lk(runner.mu);
        if (!rows_join(std::move(j), err)) {
            err = "a request read between answers did not join them: " + err;
            return false;
        }
        return true;
    }
    // rows_go's one-GPU loop between two Rows (after the accept, before rows_next): what rd_turn does on two GPUs' stage
    // 0, at most one chunk a turn.  False with err: a failure (the run ends, rd1_end tells the read)
    bool rd1_turn(std::string& err) {
        if (runner.join == nullptr) return true;
        if (runner.join->line != nullptr && runner.join->ask && runner.join->line->load()) {
            const bool can = !rd1.on;
            ChatRead r;
            const bool got = runner.join->ask(r, can);
            if (got && (!can || r.ids.empty() || r.chat < 0)) {   // (not asked for: told as refused)
                ChatJob j;
                (void) runner.join->join(r, -1, true, j);
            } else if (got) {
                rd1 = Rd1();
                rd1.on = true;
                rd1.place = r.chat;
                rd1.ids = r.ids;
                rd1.pos0 = r.pos;
                rd1.stop = r.stop;
                rd1.t0 = now_s();
                rd1.req = std::move(r);
                if (!rd1_can((int) rd1.ids.size())) {
                    rd1.on = false;
                    ChatJob j;
                    (void) runner.join->join(rd1.req, -1, true, j);
                    rd1 = Rd1();
                }
            }
        }
        if (!rd1.on) return true;
        if (rd1.done == 0 && rd_parked()) {   // (the answers park: a read not begun is told as refused)
            const ChatRead r = rd1.req;
            rd1 = Rd1();
            ChatJob j;
            (void) runner.join->join(r, -1, true, j);
            return true;
        }
        if (rd1.done == 0) {   // (an answer that ended at its place - a follow-up turn - cleaned first: rows_free_place)
            std::string why;
            std::lock_guard<std::mutex> lk(runner.mu);
            if (!rows_free_place(rd1.place, why)) return true;   // (not yet: at the next turn)
        }
        const bool stopped = rd1.stop != nullptr && rd1.stop->load();   // (what was read stays, as read_prompt's)
        if (!stopped && rd1.done < (int) rd1.ids.size()) {
            std::string e;
            if (!rd1_chunk(e)) {
                if (rd1.done == 0 && e.rfind("no room", 0) == 0) {   // (nothing moved: told as refused, read as before)
                    std::fprintf(stderr, "maya-hy4: a prompt read between answers refused: %s\n", e.c_str());
                    const ChatRead r = rd1.req;
                    rd1 = Rd1();
                    ChatJob j;
                    (void) runner.join->join(r, -1, true, j);
                    return true;
                }
                err = e;
                (void) rd1_join(false, e);
                return false;
            }
            if (rd1.done < (int) rd1.ids.size() && !(rd1.stop != nullptr && rd1.stop->load())) {
                if (runner.join->told) runner.join->told(rd1.done);
                return true;
            }
        }
        return rd1_join(true, err);
    }
    // rows_go after the one-GPU loop: a read still on (a failure ended the run) told, its place cut back
    void rd1_end() {
        if (!rd1.on) return;
        std::string e;
        (void) rd1_join(false, e);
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
        k::publish(buf, tp_part + (size_t) m * tp_stride(), n, tp_cnt[(size_t) m], tp_fout + (size_t) m * kLine, v,
                   gp.s, plus);
        if (pf != nullptr && pf_kind == 1) {
            pf_ffn(*pf, gp, pf_T);
        } else if (pf != nullptr && pf_kind == 2) {
            const Layer* n = next_layer(*pf);
            if (n != nullptr && eg_early(*n, gp, pf_T) && cudaEventRecord(gp.evg, gp.s) == cudaSuccess) gp.eg_armed = n->il;
            else if (gp.pf_early_il != pf->il) pf_attn(*pf, gp, pf_T);   // (an armed Engram layer's: engram() queues it behind its GEMV)
            gp.pf_early_il = -1;
        }
        k::wait_pull(tp_fin, v, buf, tp_sum, n, gp.s);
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
    bool staggered(int T) const { return stagger && blocked && model_sum && T > 4 * W; }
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
        v.eg_rows += r * egc;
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
        k::hc_post_norm(gv.x, T, g.hc, g.n_embd, gv.y, gv.post, l.post_attn, g.eps, gv.s);
    }
    bool ffn_out(Layer& l, Gpu& gv, int T, unsigned v, std::string& err) {
        k::hc_pre(gv.x, T, g.hc, g.n_embd, l.hcf_fn, l.hcf_scale, l.hcf_base, g.eps, g.hc_eps, g.hc_mag, gv.xf, gv.post,
                  gv.s, l.ffn_norm, g.eps, hc_el());
        return ffn_core(l, gv, T, err, v);   // (its sum published only: gv.defer)
    }
    void ffn_in(Layer& l, Gpu& gv, int T, unsigned v, int m = -1) {
        stg_pull(m, gv, T, v);
        k::hc_post_norm(gv.x, T, g.hc, g.n_embd, gv.y, gv.post, l.post_ffn, g.eps, gv.s);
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
                        unsigned xv, std::string& err) {
        Gpu& gp = G[(size_t) mem[(size_t) m]];
        CK(cudaSetDevice(gp.dev));
        const size_t nx = (size_t) T * g.hc * g.n_embd;
        CK(cudaMemcpyAsync(gp.pos, h_pos, sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, gp.s));
        CK(cudaMemcpyAsync(gp.cur, h_x, sizeof(float) * T * g.n_embd, cudaMemcpyHostToDevice, gp.s));
        k::expand_streams(gp.cur, T, g.hc, g.n_embd, gp.x, gp.s);
        unsigned v = v0;
        if (staggered(T) && !member_layers_staggered(m, gp, T, p0, v0, err)) return false;
        for (Layer& l : TL[(size_t) m]) {
            if (staggered(T)) break;
            if (tp_abort.load(std::memory_order_relaxed)) {
                err = "stopped";
                return false;
            }
            mark(m, gp, l.il, 0);
            if (tp_prof && m == 0 && T == 4) tp_lq_now[(size_t) l.il] = now_s();
            if (l.eg >= 0 && !engram(l, gp, T, err)) return false;
            if (!attention(l, gp, T, p0, err, m, ++v)) return false;
            mark(m, gp, l.il, 3);
            if (!ffn(l, gp, T, err, m, ++v)) return false;
            mark(m, gp, l.il, 6);
        }
        // (member 0: the final state to the head's GPU before its own rows of the head - that GPU's part starts sooner)
        if (m == 0 && !head_member()) k::publish(gp.x, tp_xo, nx, tp_cnt[0], tp_fx, xv, gp.s);
        if (head_tp && want > 0 && !member_head(m, gp, T, want, logits_out, xv, err)) return false;
        if (m != 0) return true;
        if (head_member()) return head_tail(ids, T, p0, want, logits_out, err);
        return true;
    }
    // member m's rows of the output head for the window's last `want` rows (head_tp): the head's mix and norm of its own
    // copy of the final state, its rows' logits into the caller's buffer, its counter
    bool member_head(int m, Gpu& gp, int T, int want, float* logits_out, unsigned xv, std::string& err) {
        const int E = g.n_embd, hc = g.hc, nr = head_rows, r0 = m * head_rows;
        const HeadPart& hp = head_m[(size_t) m];
        k::hc_head(gp.x + (size_t) (T - want) * hc * E, want, hc, E, hp.fn, hp.scale, hp.base, g.eps, g.hc_eps, gp.hcur,
                   gp.s, hc_el());
        k::rmsnorm(gp.hcur, E, want, E, hp.norm, g.eps, gp.hcur, E, gp.s);
        if (!mm(gp, hp.w, gp.hcur, E, want, gp.logits, (size_t) nr)) {
            err = "output head: a GEMV the kernels do not take";
            return false;
        }
        if (h_top) k::row_top(gp.logits, want, nr, (size_t) nr, r0, h_top + (size_t) m * W * 2, gp.s);
        CK(cudaMemcpy2DAsync(logits_out + r0, sizeof(float) * g.n_vocab, gp.logits, sizeof(float) * nr,
                             sizeof(float) * nr, (size_t) want, cudaMemcpyDeviceToHost, gp.s));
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
        for (int il = g.n_dense_lead; il < g.n_layer; ++il) {
            if (tp_abort.load(std::memory_order_relaxed)) {
                err = "stopped";
                return false;
            }
            const unsigned v = v0 + 2u * (unsigned) il + 2u;
            k::wait_pull(tp_froute, v, gp.route, tp_route, (size_t) T * (lat + 32), gp.s);
            k::split3(gp.route, gp.lat, (size_t) T * lat, gp.ids, nr, gp.rw, nr, gp.s);
            Layer& l = hp.L[0][(size_t) il];
            bool lat_pre = false;
            if (T > W) {
                if (!experts_sets(l, gp, T, err, l.slot_d)) return false;
            } else if (!routed_token(l, gp, T, l.slot_d, gp.latout, nullptr, nullptr, model_sum ? &lat_pre : nullptr)) {
                err = "the helper's experts did not take their shapes";
                return false;
            }
            if (model_sum) {
                if (!mm(gp, l.rup, gp.latout, lat, T, gp.y, g.n_embd, 1.0f, lat_pre && T <= W)) {
                    err = "the helper's ffn_routed_up did not take its shapes";
                    return false;
                }
                if (T > W && blocked && gp.s2) publish_blocks(N + h, gp, gp.y, T, v);
                else
                    k::publish(gp.y, tp_part + (size_t) (N + h) * tp_stride(), (size_t) T * g.n_embd, hp.cnt,
                               tp_fout + (size_t) (N + h) * kLine, v, gp.s);
            } else {
                k::publish(gp.latout, tp_part + (size_t) (N + h) * tp_stride(), (size_t) T * lat, hp.cnt,
                           tp_fout + (size_t) (N + h) * kLine, v, gp.s);
            }
        }
        return true;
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
        if (eg_wait) {   // (the window's Engram rows, module by module, beside the members: engram() waits for each)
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
        }
        crew->start([&](int m) {
            if (tp_prof) q_in[(size_t) m] = now_s();
            const bool ok2 = m < N ? member_forward(m, ids, T, p0, want, logits_out, v0, xv, errs[(size_t) m])
                                   : helper_forward(m - N, T, v0, errs[(size_t) m]);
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
                const bool sok = summer->stream(tp_sum, tp_part, N, stride, n, moe ? H : 0, n_help, tp_fout, (size_t) kLine, v,
                                                [&] { return tp_abort.load() || k::errors() || now_s() - t0 > 60.0; }, &t1);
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
            tp_broken = true;
        }
        tp_seq = v0 + n_sync;
        const double tl0 = tp_prof ? now_s() : 0.0;
        if (ok && !head_member()) {
            Gpu& hg = G[(size_t) head_gpu];
            CK(cudaSetDevice(hg.dev));
            CK(cudaMemcpyAsync(hg.pos, h_pos, sizeof(int) * 3 * Tc, cudaMemcpyHostToDevice, hg.s));
            k::wait_pull(tp_fx, xv, hg.x, tp_xo, (size_t) T * g.hc * E, hg.s);
            if (!head_tail(ids, T, p0, want, logits_out, err)) ok = false;
        }
        crew->wait();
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
        // (every part's tops in: the members' before their counters, the head GPU's before its stream's end)
        tops_n = ok && h_top != nullptr && head_tp && want > 0 && want <= W ? want : 0;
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
        if (!ok || k::errors() || k::wait_timeouts()) {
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
    m->chat_break = chats_test_env(o.chats_tests, std::getenv("HY4_CHATS_BREAK"));
    m->chat_hash = chats_test_env(o.chats_tests, std::getenv("HY4_CHATS_HASH")) != 0;
    // (HY4_ATTN_SUB: one GPU, no MTP block - its pass reads a whole chunk's rows in the attention's buffers)
    if (const char* as = std::getenv("HY4_ATTN_SUB")) {
        m->attn_sub_env = std::max(0, std::atoi(as));
        m->attn_sub = o.tp <= 1 ? m->attn_sub_env : 0;
    }
    if (!m->load(o, err)) return false;
    if (o.trial) return true;   // (a drafting trial: its own short warm-up, hy4_main.cpp)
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
    if (std::getenv("HY4_NO_WARMUP")) return measure() && m->snap_setup(err);
    const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const Stats keep = m->st;
    const int T = std::min<int64_t>(m->Tc, m->o.max_ctx - 8), V = m->g.n_vocab;
    if (T < 2) return true;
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
        for (int t : {1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}) {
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
    if (ok && has_mtp()) {
        std::vector<int> d;
        std::vector<float> c;
        const int bad0 = m->n_bad_drafts;
        ok = draft(ids[0], wpos, 3, 0.0f, d, c, err);
        if (ok && m->n_bad_drafts > bad0)
            m->info.push_back("NOTE the warm-up's draft had no top token (its logits not finite): drafts stop at such a step");
    }
    if (ok && m->vis) {   // (the tower's kernels and cuBLAS's start, and its weights read once: a small grey picture)
        const int f = m->vgeo.factor() * 2;
        std::vector<uint8_t> px((size_t) f * f * 3, 128);
        std::vector<std::vector<float>> rows;
        ok = encode_images({{px.data(), f, f}}, rows, err);
        if (ok) m->vis_both_warm();   // (the second tower's too - where it fails, the load goes on without it)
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
    return measure() && measure_pc() && m->snap_setup(err) &&
           m->pp_init(err) &&   // (HY4_PP: gates, buffers and INFO line - after the warm-up)
           m->chats_load(err);
}

bool Model::resumable(int64_t pos) const {
    // (the rows a forward from pos reads before it: its window's, and its indexer pool's first rows - hy4_ring.hpp)
    return ring_holds(pos, m->end, m->ring_lo, m->ring, (int64_t) std::max(m->g.n_swa, m->g.ix_kpool) - 1);
}
int64_t Model::end() const { return m->end; }
int64_t Model::restore(const int* ids, int64_t upto, const std::vector<SnapPic>& pics, std::string& err) {
    return m->snap_restore(ids, upto, pics, err);
}
int64_t Model::restorable(const int* ids, int64_t upto, const std::vector<SnapPic>& pics) const {
    const int64_t i = snap_pick(m->snaps, ids, upto, m->end, pics);
    return i < 0 ? 0 : m->snaps[(size_t) i].at;
}
void Model::snap_pictures(std::vector<SnapPic> pics) { m->snap_pic = std::move(pics); }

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
uint64_t Model::snap_copies_bytes(int64_t n) const {
    return (uint64_t) snap_keep(m->snaps, std::min(n, m->end), m->o.snap_every).size() * m->snap_bytes;
}
std::vector<SnapCopy> Model::snap_copies(int64_t n) const {
    std::vector<SnapCopy> v;
    for (size_t i : snap_keep(m->snaps, std::min(n, m->end), m->o.snap_every))
        v.push_back({m->snaps[i], std::vector<uint8_t>(m->snap_host[i], m->snap_host[i] + m->snap_bytes)});
    return v;
}
void Model::snap_put_back(const std::vector<SnapCopy>& v) {
    for (const SnapCopy& c : v) {
        const size_t i = (size_t) (c.p.at / m->o.snap_every - 1);
        uint8_t* host = i < m->snaps.size() && c.rows.size() == m->snap_bytes ? m->snap_mem(i) : nullptr;
        if (!host) continue;   // (no pinned memory left: without that point)
        std::memcpy(host, c.rows.data(), c.rows.size());
        m->snaps[i] = c.p;
    }
}
std::string Model::kv_spill_file() const { return m->sp_file.is_open() ? m->sp_file.path() : std::string(); }

std::string Model::slot_identity() const {
    const Impl& I = *m;
    std::string id = std::string("maya-hy4-session-1 engine=") + MAYA_VERSION + " layers=" + std::to_string(I.g.n_layer) +
                     " embd=" + std::to_string(I.g.n_embd) + " kv=" + std::to_string(I.g.kv_row()) +
                     (I.kv_q8 ? "q8" : "f16") + " swa=" + std::to_string(I.g.n_swa) + " ix=" +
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
    return id;
}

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
    if (n == 0 || (int64_t) n > I.ctx_bound() || (int64_t) kp_ > (int64_t) n ||
        (int64_t) kp_ < std::min<int64_t>((int64_t) n, back + 1) || md > n) {
        err = "a slot this start's context or rings do not take";
        return false;
    }
    // (its rings' rows: the last ones these rings hold - a later chat's, Options::chat_ring, are shorter)
    keep = std::min((int64_t) kp_, R);
    const size_t skip = (size_t) ((int64_t) kp_ - keep);
    if (keep < std::min<int64_t>((int64_t) n, back + 1) || bytes != slot_bytes((int64_t) n, (int64_t) kp_)) {
        err = "a slot of the wrong size";
        return false;
    }
    toks.assign((size_t) n, 0);
    std::memcpy(toks.data(), data + off, 4 * (size_t) n);
    off += 4 * (size_t) n;
    I.mtp_settle();
    I.ahead_drop();   // (HY4_AHEAD: a token begun at the old end)
    // (HY4_KV_GROW: the cache's room past the conversation before this one is lent to experts - back before a row is
    //  written there: the windows that follow may all end below it.  Ahead of the wait below: it queues the slot tables)
    if (I.grow_cap < I.o.max_ctx) {
        cudaSetDevice(I.G[0].dev);
        if (!I.grow_fit((int64_t) n, err)) return false;
    }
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
                put_rows(l->kv, kvb, N - keep, keep, l->ring, src + skip * kvb);
            } else {
                if (l->res > 0) stream_rows(l, src);
                else put_rows(l->kv, kvb, 0, N, 0, src);
                src += (size_t) N * kvb;
                put_rows(l->pooled, D * pb, 0, N / (int64_t) kp, 0, src);
                src += (size_t) (N / (int64_t) kp) * D * pb;
                put_rows(l->ivg, 2 * D * pb, N - keep, keep, R, src + skip * 2 * D * pb);
            }
        }
        off += (size_t) b;
    };
    for (int il = 0; il < I.g.n_layer && ok; ++il) {
        std::vector<Layer*> copies;
        if (I.tp > 1)
            for (auto& tl : I.TL) copies.push_back(&tl[(size_t) il]);
        else
            copies.push_back(&I.L[(size_t) il]);
        layer(copies);
        if (I.chat_break == kFaultLoad && il == I.g.n_layer / 2 && I.runner.broke++ == 0) ok = false;   // (tests: the first load stops half way)
    }
    if (I.M.mtp && ok) layer({&I.M});
    if (I.hring && ok) {
        uint64_t b = 0;
        if (!get(b) || off + b > bytes) ok = false;
        else {
            cudaSetDevice(I.G[(size_t) I.head_gpu].dev);
            put_rows(I.hring, (size_t) I.g.n_embd * 4, N - keep, keep, R, off + skip * (size_t) I.g.n_embd * 4);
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
    snap_drop(I.snaps, 0);   // (the restore points were the other conversation's)
    return true;
}

bool Model::forward(const int* ids, int n, int64_t pos0, int want, float* logits_out, std::string& err) {
    if (n <= 0) {
        err = "an empty forward";
        return false;
    }
    if (!resumable(pos0)) {
        err = "position " + std::to_string(pos0) + ": the sliding-window caches no longer hold the window before it";
        return false;
    }
    if (pos0 + n > m->ctx_bound()) {
        err = "the context is full (" + std::to_string(m->ctx_bound()) + " tokens)";
        return false;
    }
    want = std::max(0, std::min(want, n));
    if (want > W) {
        err = "logits of at most " + std::to_string(W) + " positions a call";
        return false;
    }
    if (!m->hot_broken.empty()) {
        err = "a swap of experts failed half way: start the engine again";
        return false;
    }
    m->tops_n = 0;
    const bool told = pos0 >= m->told_a && pos0 + n <= m->told_b;
    m->span_a = told ? m->told_a : pos0;
    m->span_b = told ? m->told_b : pos0 + n;
    const bool ahead = m->ah.live && n == 1 && ids[0] == m->ah.tok && pos0 == m->ah.pos;   // (HY4_AHEAD: begun by the draft)
    if (!ahead) {
        static const bool lk_log = std::getenv("HY4_LOOKUP_LOG") != nullptr;
        if (lk_log && m->ah.live && n > 1 && ids[0] == m->ah.tok && pos0 == m->ah.pos)   // (a copy's run, taken after all)
            std::fprintf(stderr, "maya-hy4: LK start ahead dropped pos %lld window %d\n", (long long) pos0, n);
        m->ahead_drop();
        if (!m->ahead_settle(err)) return false;
        m->fwd_begin(ids, n, pos0);
    }
    // the last chunk takes the last min(n, Tc) tokens (the wanted rows among them), the ones before it chunks of Tc
    const int Tc = m->plan_tc(n), last = std::min(n, Tc), head = n - last;   // (HY4_EVEN_CHUNKS: plan_tc)
    int done = 0;
    if (m->pp_go(n)) {   // (HY4_PP - the chunks pipelined over the two GPUs, end and st.tokens with them)
        if (!m->snap_take(pos0, err)) return false;   // (the restore points up to here, as the loop below)
        if (!m->pp_forward(ids, n, pos0, want, logits_out, err)) {
            m->name_fault(err);
            return false;
        }
        done = n;
        if (m->end < pos0 + n) m->tokens.resize((size_t) m->end);   // (Model::watch's stop: the chunks read alone)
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
    m->hot.rec = false;
    if (m->inject) m->inject_report();
    return true;
}
void Model::answered(int64_t end) {
    if (m->hot.on && !m->hot.quiet) m->hot_settle(end < 0 ? m->o.max_ctx : end);
}
bool Model::can_swap() const { return m->hot.on && !m->hot.quiet && m->tp <= 1 && !m->hs_on && m->hot.max_swaps > 0; }
long long Model::swaps() const { return m->hot.swaps; }
bool Model::swap_inside(int64_t end, int most, std::string& err) {
    if (!can_swap() || most <= 0) return true;
    m->ahead_drop();   // (HY4_AHEAD: a start made on the placement before - none is live between two rounds)
    if (!m->ahead_settle(err)) return false;
    m->hot_settle(end);
    if (m->hot_rebalance(std::min(most, m->hot.max_swaps), err)) return m->chat_break != kFaultSlot || m->hot_wrong_slot(err);
    err = "HY4_HOT_INSIDE: " + err;
    return false;
}
const std::string& Model::broken() const { return m->hot_broken; }
void Model::idle(const std::function<bool()>& waits) {
    std::string err;
    if (m->hot.on && !m->hot.quiet && !m->hot_rebalance(m->hot.max_swaps, err))
        std::fprintf(stderr, "maya-hy4: HY4_HOT: %s\n", err.c_str());
    if (!m->hot_broken.empty()) return;
    // (HY4_KV_GROW: the cache's room past the conversation and kGrowRoom more positions lent to experts)
    if (m->grow_any() && !m->grow_set(m->end + Impl::kGrowRoom, err))
        std::fprintf(stderr, "maya-hy4: HY4_KV_GROW: %s\n", err.c_str());
    m->dma_follow(waits);
}

bool Model::settle(double max_s) {
    const double t0 = now_s();
    while (m->placing.load() && now_s() - t0 < max_s) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    return !m->placing.load();
}

int Model::vocab() const { return m->g.n_vocab; }
int Model::row_top(int r) const { return m->row_top(r); }
int64_t Model::max_ctx() const { return m->o.max_ctx; }
int Model::chunk() const { return m->Tc; }
bool Model::chunks(int n, std::vector<int>& cT) const {
    Impl::pp_chunks(n, m->plan_tc(n), cT);
    // (two chunks of the full size - 4000 tokens: 1952 + 2048 - are forward's order too, not the caller's 2048 + 1952)
    return n > m->Tc && m->two_layer() && (Impl::even_chunks() || m->pp.on);
}
bool Model::pipelines(int n) const { return m->pp_would(n); }
void Model::reading(int64_t a, int64_t b) {
    m->told_a = a;
    m->told_b = b;
}
void Model::watch(const std::atomic<bool>* stop, std::function<void(int)> read) {
    m->pp.stop = stop;
    m->pp.read = std::move(read);
}
int Model::tensor_parallel() const { return std::max(1, m->tp); }
bool Model::draft(int tok, int64_t pos, int n, float floor, std::vector<int>& d, std::vector<float>& c,
                  std::string& err, int base, float sure) {
    return m->df.on ? m->dfly_draft(tok, pos, n, floor, d, c, err) : m->draft(tok, pos, n, floor, d, c, err, base, sure);
}
bool Model::chat_bind(int chat, std::string& err) {
    if (chat < 0 || chat >= std::max(1, m->o.chats)) {
        err = "no chat " + std::to_string(chat);
        return false;
    }
    m->ahead_drop();
    if (!m->ahead_settle(err)) return false;
    if (m->hot.on && !m->hot.quiet) m->hot_settle(m->end);
    m->rk.p0 = -1;
    m->chat_bind_all(chat);
    return true;
}
bool Model::chats_ready(std::string& err) {
    return (int) m->runner.w.size() == m->o.chats || m->chats_windows(m->o.chats, err);
}
bool Model::chats_go(std::vector<ChatJob>& jobs, ChatRun how, uint64_t seed, std::string& err, const std::atomic<bool>* pause,
                     const ChatJoin* join) {
    struct Home {
        Impl& x;
        ~Home() { x.chats_home(); }
    } home{*m};
    if (!chats_ready(err)) return false;
    m->runner.pause = pause;
    m->runner.join = join;
    const bool ok = m->chats_go(jobs, how, seed, err);
    m->runner.join = nullptr;
    if (!ok) m->name_fault(err);
    return ok;
}
int Model::rows_check(const std::vector<std::vector<int>>& win, const std::vector<int64_t>& pos, std::string& err) {
    struct Home {
        Impl& x;
        ~Home() { x.chats_home(); }
    } home{*m};
    if (!chats_ready(err)) return -1;
    return m->rows_check_run(win, pos, err);
}
int64_t Model::chat_ctx(int chat) const { return m->chat_ctx(chat); }
int64_t Model::chat_back(int chat) const {
    if (chat > 0) return m->chat_ring_rows() - m->g.n_swa;
    if (m->o.snap_every > 0) return INT64_MAX;   // (restore points: the first chat's alone)
    return (m->chats.bound[0] == 0 || m->chats.c.empty() ? m->ring : m->chats.c[0].seq.ring) - m->g.n_swa;
}
int Model::chat_bound() const { return m->chats.bound[0] == m->chats.bound[1] ? m->chats.bound[0] : -1; }
int Model::chats_room() const { return std::max(1, m->o.chats); }
bool Model::chats_reads(int n) const { return m->pp.on ? m->rd_can(n) : m->rd1_can(n); }
bool Model::chats_weave() const {   // (two GPUs: HY4_PP's stages (rd_turn), one GPU: rows_go's one-slot loop (rd1_turn))
    return m->rows_env() && m->chats_why_not().empty() &&
           (m->pp.on ? m->pp.head1 && m->pp.host : !m->two_layer() && m->tp <= 1);
}
bool Model::chats_weave_two() const { return m->pp.on && chats_weave(); }
std::string Model::chats_note() const { return m->chats_note; }
std::string Model::chats_why_not() const { return m->chats_off.empty() ? m->chats_why_not() : m->chats_off; }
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
    std::snprintf(buf, sizeof buf, "driver %d|pack %s %lld|ctx %lld chunk %d experts %.3f reserve %.2f tp %d main %d "
                  "kv %d streaming %d resident %lld vision %d split %s fetch %s|HY4_HOT %s", drv, o.pack.c_str(), tsz,
                  (long long) o.max_ctx, o.prefill_chunk, o.vram_experts, o.reserve_gb, o.tp, o.main_gpu, o.kv,
                  o.kv_streaming, (long long) o.kv_resident, o.vision ? 1 : 0, split.c_str(), o.gpu_fetch.c_str(),
                  hot ? hot : "");
    d += buf;
    if (o.chats > 1)   // (several chats: the later ones' caches - one chat's key stays as it was)
        d += "|chats " + std::to_string(o.chats) + " ctx " + std::to_string(o.chat_ctx) + " ring " + std::to_string(o.chat_ring);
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
bool Model::encode_images(const std::vector<Pixels>& px, std::vector<std::vector<float>>& rows, std::string& err,
                          const std::atomic<bool>* stop) {
    if (!m->vis) {
        err = "no vision tower loaded (--vision on, and a pack with the mmproj file)";
        return false;
    }
    if (!m->vis_encode_all(px, rows, err, stop)) return false;
    for (size_t i = 0; i < px.size(); ++i) {
        const size_t want = (size_t) m->vgeo.tokens(px[i].width, px[i].height) * (size_t) m->g.n_embd;
        if (rows[i].size() == want || (rows[i].empty() && stop != nullptr && stop->load())) continue;
        err = "vision: the tower gave " + std::to_string(rows[i].size()) + " values for a picture's " + std::to_string(want);
        return false;
    }
    return true;
}
void Model::set_images(std::vector<Image> images) {
    m->mtp_settle();   // (a queued MTP pass may still read the pictures' rows)
    m->imgs = std::move(images);
}
bool Model::set_pictures(std::vector<PicSpan> pics, std::string& err) { return m->set_pictures(std::move(pics), err); }
const Stats& Model::stats() const { return m->st; }
std::vector<std::string> Model::info_lines() const { return m->info; }
const std::vector<double>& Model::free_seen() const { return m->free_seen; }
std::vector<std::string> Model::vram_lines() const { return m->vram_lines(); }
std::string Model::room_report() const { return m->room_out; }

#include "hy4_chats_probe.inc"

}  // namespace hy4
