// src/ik2/ik2_main.cu - maya-ik2: Inkling 2 (thinkingmachines/Inkling-2-Small, 594B / ~17B active) on one or two
// GPUs, from an `inkling2` GGUF in llama.cpp PR #32187's layout (docs/INKLING2.md; unsloth/Inkling-2-Small-GGUF's
// files: NVFP4, IQ3_XXS / IQ4_XS and Q*_K experts).
//
//   * The dense weights (attention, router, head) decoded once to FP16 in VRAM (the router in F32); cuBLAS' FP16 GEMMs
//     with F32 sums.  The attention (relative bias, sinks, sliding window, L2 clips) fused: an mma.sync kernel, and a
//     wgmma one on Hopper (sm_90a); the KV cache in FP16 (IK2_KV=fp8: E4M3).
//   * The routed experts as the GGUF holds them, all in pinned host memory (~323 GiB for UD-Q4_K_XL), and a cache of
//     them in VRAM (--cache-gb, at most what the GPU has room for).  A prompt goes through layer by layer in passes of
//     up to 16384 tokens, so each pass streams every expert it misses once, the next layer's prefetched while this one
//     runs; a scan-resistant eviction keeps a pass from flushing the cache.  IK2_WARM fills the cache at load with the
//     experts tokens pick most (a profile written with IK2_POP_OUT).
//   * Decode a token at a time; with IK2_CPU=1 a missing expert is computed on the CPU (AVX-512 or AVX2) when that is sooner
//     than its copy.  Two GPUs (--gpus 2): IK2_EP=1 deals each layer's experts to both (expert parallel - each with its
//     own cache and PCIe link), else the layers are split between them.
//
//   maya-ik2 --model FIRST-SHARD.gguf --serve [--max-context 262144] [--cache-gb 60] [--gpus 1] [--threads 8]
//            [--kv-streaming auto|on|off] [--kv-resident N]
//            [--eos a,b]
//   maya-ik2 --model FIRST-SHARD.gguf --tokens 1,2,3|@FILE [--gen N] [--chunk 2048] [--dump DIR]
// --serve: Maya's engine protocol on stdin / stdout (serve/server.py's StrataEngine: INFO / READY, GEN, PP, T, DONE,
// STOP); --serve-ik2 the older @-line one.  --dump: each layer's output (blk.L.out) and the log-probabilities of every
// prompt position, F32 raw files ([T][C], [T][n_vocab]) - what tools/ik2_compare.py holds against ref/inkling2.py's
// seams.  Settings (IK2_*): docs/SETTINGS.md.
#include "ik2_cpu.hpp"
#include "ik2_draft.hpp"
#include "ik2_draft_key.hpp"
#include "ik2_kernels.cuh"
#include "ik2_lane.hpp"
#include "ik2_off.cuh"
#include "ik2_tier.hpp"
#ifdef IK2_EXL3
#include "ik2_exl3.hpp"   // (EXL3 experts: maya-ik2's own copy of the EXL3 kernels)
#endif
#include "mm3_link.cuh"   // (two GPUs: the copies between them, peer only where tested)
#include "maya/artifact/gguf_reader.hpp"
#include "maya/spec/suffix_drafter.hpp"
#include "../ds4/ds4_watchdog.hpp"   // (--serve's heartbeat rule, maya-ds4's)
#include "../core/ablate_capture.hpp"   // (MAYA_ABLATE_CAPTURE: tools/ablate_fit.py's read-out)
#include "../mm3/mm3_ablate.hpp"   // (--ablate's direction file: the control vector's loader)
#ifdef MAYA_USE_HIP
#include "ds4_lt.hpp"   // (AMD: the prompt's FP16 GEMMs on hipBLASLt, the kernel a shape measured and kept)
#endif
#include "maya/kernels/cpu/pool.hpp"
// the commit and the release this binary was built from (cmake/build_id.cmake, at every build): --drafting auto's key
#if __has_include("maya_build_id.h")
#include "maya_build_id.h"
#endif
#ifndef MAYA_BUILD_ID
#define MAYA_BUILD_ID "unknown"
#endif
#ifndef MAYA_RELEASE
#define MAYA_RELEASE "?"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#ifndef MAYA_USE_HIP
#include <dxgi1_4.h>   // (the process's pinning budget: win_pin_budget)
#include "maya/core/win_pin_plan.hpp"   // (the margin kept under it, #1378)
#endif
#include <io.h>
#include <process.h>
#define O_RDONLY (_O_RDONLY | _O_BINARY)
#define open _open
#define close _close
typedef SSIZE_T ssize_t;
#define off_t int64_t
static inline ssize_t pread(int fd, void* buf, size_t count, int64_t offset) {
    if (_lseeki64(fd, offset, SEEK_SET) == -1) return -1;
    return _read(fd, buf, (unsigned int)count);
}
#define posix_fadvise(fd, off, len, adv) ((void)0)
#define MADV_WILLNEED 0
static inline int madvise(void*, size_t, int) { return 0; }
static inline int munmap(void*, size_t) { return 0; }
#ifndef SIGUSR1
#define SIGUSR1 30
#endif
#else
#include <sys/mman.h>
#include <unistd.h>
#include <sys/wait.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <condition_variable>
#include <deque>
#include <list>
#include <mutex>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <csignal>
#include <iostream>
#include <random>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

namespace k = ik2::k;
// A fatal error ends the engine at once: stdout and stderr are flushed, then out WITHOUT std::exit - its flush of every
// stdio stream takes stdin's lock, which the --serve reader thread holds while it waits for input, and its static
// destructors may wait on the GPU while our threads still use it (#1136).
[[noreturn]] inline void fatal_exit() {
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(1);
}


#define CU(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "maya-ik2: %s: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            fatal_exit();                                                                                   \
        }                                                                                                  \
    } while (0)
#define CB(x)                                                                                              \
    do {                                                                                                   \
        cublasStatus_t e_ = (x);                                                                           \
        if (e_ != CUBLAS_STATUS_SUCCESS) {                                                                 \
            std::fprintf(stderr, "maya-ik2: %s: cuBLAS status %d (line %d)\n", #x, (int) e_, __LINE__);    \
            fatal_exit();                                                                                   \
        }                                                                                                  \
    } while (0)

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "maya-ik2: %s\n", m.c_str());
    fatal_exit();
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- the files

struct Shards {
    std::vector<std::unique_ptr<maya::GgufFile>> files;
    std::vector<std::string> paths;
    std::map<std::string, std::pair<int, const maya::TensorInfo*>> by_name;

    explicit Shards(const std::string& first) {
        std::vector<std::string> ps{first};
        const size_t at = first.find("-00001-of-");
        if (at != std::string::npos) {
            const int n = std::atoi(first.c_str() + at + 10);
            for (int i = 2; i <= n; ++i) {
                char num[16];
                std::snprintf(num, sizeof num, "%05d", i);
                std::string p = first;
                p.replace(at + 1, 5, num);
                ps.push_back(p);
            }
        }
        for (const auto& p : ps) {
            files.emplace_back(new maya::GgufFile(p));
            paths.push_back(p);
            for (const auto& t : files.back()->tensors()) by_name[t.name] = {(int) files.size() - 1, &t};
        }
    }
    const maya::TensorInfo* info(const std::string& n) const {
        auto it = by_name.find(n);
        return it == by_name.end() ? nullptr : it->second.second;
    }
    const uint8_t* data(const std::string& n) const {
        auto it = by_name.find(n);
        if (it == by_name.end()) die("no tensor " + n);
        return files[it->second.first]->tensor_data(*it->second.second);
    }
    uint64_t file_offset(const std::string& n) const {
        auto it = by_name.find(n);
        return files[it->second.first]->data_start() + it->second.second->offset;
    }
    int file_of(const std::string& n) const { return by_name.at(n).first; }
    double num(const std::string& key) const {
        const auto* v = files[0]->get(key);
        if (!v) die("no key " + key);
        return v->num();
    }
    const maya::MetaValue* get(const std::string& key) const { return files[0]->get(key); }
};

size_t tensor_bytes(const maya::TensorInfo& t) {
    // (the blocks decoded here first: strata's block_geometry names NVFP4 but has no geometry for it)
    if (k::block_values((int) t.type)) return (size_t) (t.elements() / k::block_values((int) t.type)) * k::block_bytes((int) t.type);
    if (t.type == 24) return (size_t) t.elements();   // (I8: an EXL3 pack's expert bytes)
    int e = 0, b = 0;
    if (!maya::block_geometry(t.type, e, b)) die(std::string("type ") + t.type_name() + " of " + t.name);
    return (size_t) (t.elements() / e) * b;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t hb) {   // (exact: every F16 value is an F32 one)
    const uint32_t sgn = (uint32_t) (hb & 0x8000) << 16, ex = (hb >> 10) & 0x1f, mn = hb & 0x3ff;
    uint32_t u;
    if (ex == 0 && mn == 0) u = sgn;
    else if (ex == 0) {   // (a subnormal: normalized)
        int e = -1;
        uint32_t m2 = mn;
        do { m2 <<= 1, ++e; } while (!(m2 & 0x400));
        u = sgn | ((uint32_t) (127 - 15 - e) << 23) | ((m2 & 0x3ff) << 13);
    } else if (ex == 31) u = sgn | 0x7f800000u | (mn << 13);
    else u = sgn | ((ex + 112) << 23) | (mn << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// the embedding's row of a token: GGUF blocks, or (an EXL3 pack) the release's BF16 as it is, or F16 (a quantized
// table - turboderp's sc quants - as exllamav3 decodes it)
constexpr int kGgBF16 = 30, kGgF16e = 1;
inline size_t embd_row_bytes(int type, int C) {
    return type == kGgBF16 || type == kGgF16e ? (size_t) C * 2
                                              : (size_t) C / k::block_values(type) * k::block_bytes(type);
}
inline void embd_decode(int type, const uint8_t* p, int C, float* out) {
    if (type == kGgBF16) {
        for (int i = 0; i < C; ++i) out[i] = bf16_to_f32((uint16_t) (p[2 * i] | (p[2 * i + 1] << 8)));
        return;
    }
    if (type == kGgF16e) {
        for (int i = 0; i < C; ++i) out[i] = f16_to_f32((uint16_t) (p[2 * i] | (p[2 * i + 1] << 8)));
        return;
    }
    k::decode_host(type, p, C, out);
}

// ---- the model

struct Config {
    int n_layer, C, H, KV, D, E, K, F, window, d_rel, extent, extent_swa, block, n_vocab, n_rows;
    // A looped model (Inkling-2-Mini): the layers core0 .. core1 - 1 (whole blocks) run n_pass times a token, so a
    // token is n_visit layer visits (n_layer without a loop).  rank: the rank of the loop's message gates.
    int n_visit = 0, n_pass = 1, core0 = 0, core1 = 0, rank = 0;
    float eps, route_scale, qk_clip, rel_clip, alpha, n_floor, gate_cap, up_cap, logit_cap;
    std::vector<bool> sliding;   // by layer
    // an EXL3 pack (tools/ik2/pack_exl3.py: inkling2.exl3): the routed experts as EXL3 blocks (ty kEXL3), each layer's
    // gate / up and down at one bitrate each (k2: twice the bits a weight) and one codebook; the dense matrices F16
    bool exl3 = false;
    int exl3_cb = 2;
    std::vector<int> exl3_k2_gu, exl3_k2_dn;
};
// the experts' type of an EXL3 pack (ik2::exl3's kTypeEXL3: no GGUF block type has this id)
constexpr int kEXL3 = 200;

// a dense matrix as the GGUF holds it, in VRAM: its blocks [N][K]
struct Mat {
    // (IK2_DENSE=q8 with Q8_0 blocks and K a multiple of 128: the blocks taken apart - the int8 values [N][K] and the
    //  blocks' FP16 scales [N][K / 32] - which a warp reads 128 values an instruction; raw is then null)
    int8_t* q8 = nullptr;
    uint16_t* q8d = nullptr;
    uint8_t* raw = nullptr;     // IK2_DENSE=q8: the blocks, one token's products straight over them
    uint16_t* f16 = nullptr;    // else (the default): an FP16 copy, every product a cuBLAS GEMM - measured faster on an
    int type = 0, N = 0, K = 0; // RTX PRO 6000 (16 against 21 ms a token), for 4 GiB more VRAM
    // A fused projection whose parts are of different block types (a file with a type a tensor): the parts, each a
    // matrix of its own kept as its blocks, in row order - q8, raw and f16 are then null and the rows [seg_r0,
    // seg_r0 + N) of the parts are this matrix's (for_segs).
    const Mat* seg = nullptr;
    int nseg = 0, seg_r0 = 0;
#ifdef IK2_EXL3
    // (an EXL3 pack, format 2: the matrix as row segments - each an EXL3 matrix (ik2::exl3, its rows the matrix's
    //  outputs) or FP16 rows (f16, n rows of K); the products go segment by segment, mv1 / mv1c / exact_rows / matmul)
    struct X3Seg {
        int r0 = 0, n = 0;
        ik2::exl3::Mat m;
        const uint16_t* f16 = nullptr;
    };
    std::vector<X3Seg> x3;
#endif
};
// the parts of the rows [r0, r0 + n) of a matrix kept in parts: f(the part's rows, their first row less r0)
template <class F>
void for_segs(const Mat& m, int r0, int n, F&& f) {
    const int a = m.seg_r0 + r0, b = a + n;
    for (int i = 0, s0 = 0; i < m.nseg; s0 += m.seg[i].N, ++i) {
        const int lo = std::max(a, s0), hi = std::min(b, s0 + m.seg[i].N);
        if (lo >= hi) continue;
        Mat part = m.seg[i];
        part.N = hi - lo;
        const int skip = lo - s0;
        if (part.q8) part.q8 += (size_t) skip * part.K, part.q8d += (size_t) skip * (part.K >> 5);
        else part.raw += (size_t) skip * (part.K / k::block_values(part.type)) * k::block_bytes(part.type);
        f(part, lo - a);
    }
}

struct Layer {
    int dev = 0;   // the GPU it runs on (--gpus: the layers in equal runs)
    bool sliding;
    // FP16 [out][in] (fused projections on !g_dense_q8, or when quant types match on g_dense_q8)
    Mat wq, wk, wv, wr, wgate, wo;
    Mat wqkvrg, wqrg, wk_dyn, wv_dyn;
    uint16_t *sink16 = nullptr;                    // F16 [H][C] (used in g_dense_q8; fused in !g_dense_q8)
    uint16_t *router16 = nullptr;                  // F16 [E][C]
    float *probs_b;                                // F32 [E]
    float *attn_norm, *q_in_norm, *k_in_norm, *v_in_norm, *ffn_norm;
    float *q_clip, *r_clip, *rel_proj;             // [H][D], [H][d_rel], [extent][d_rel]
    float *res_score, *ffn_res_score;              // [nq][C], [C]
    int n_res_q;
    float *sc_k, *sc_v, *sc_attn, *sc_mlp;         // [C'][4]
    uint16_t *sc_k_dyn16 = nullptr, *sc_v_dyn16 = nullptr;   // F16 [KV * 4][C] (used in g_dense_q8; fused in !g_dense_q8)
    // the experts: types, bytes an expert, host blocks, scales (host)
    int ty[3];
    int k2[3] = {0, 0, 0};   // (ty kEXL3) each role's bitrate, twice its bits a weight
#ifdef IK2_EXL3
    ik2::exl3::ExpertLayout x3;   // (ty kEXL3) the parts of a slot: gate's, up's and down's suh | svh | trellis
#endif
    size_t eb[3];            // bytes of a role's part of an expert
    size_t stride[3];        // bytes between two experts' parts in host[r] (eb, or 2 eb in a fused gate_up, or slot_bytes)
    const uint8_t* host[3];
    bool host_contig = false;
    size_t slot_bytes = 0;
    // the offload path's tier, pinned after its plan: nopin[e] 1 - expert e is held in VRAM only, its place in host[]
    // never read (no RAM); copied in from where the files are mapped instead, fh[r] + e * fstride[r]. Empty: all pinned
    std::vector<uint8_t> nopin;
    std::vector<uint8_t> hotpin;   // (IK2_HOT: [e] 1 - its RAM copy pinned on its own, after the load; copy_in splits it)
    // (the load's pinning in pieces: [e] 1 - its bytes cross the edge of a pinned piece, so copy_in splits it too)
    std::vector<uint8_t> pin_edge;
    const uint8_t* fh[3] = {nullptr, nullptr, nullptr};
    size_t fstride[3] = {0, 0, 0};
    std::vector<float> scale[3];                   // empty: 1
    // a looped core's layer: its later passes' message gates by module (0 q's, 1 k's, 2 v's, 3 the MoE's) -
    // down [rank][2 C], forget and gain [rank][C] - and the four messages' queries [4][C] in that order (F32)
    float *lp_down[4] = {}, *lp_forget[4] = {}, *lp_gain[4] = {}, *lp_query = nullptr;
    // the resident token path (every expert in VRAM): where each expert's blocks are, and the experts' scales, on the
    // device ([E] each; a scale's null: 1)
    const uint8_t** tab_blob = nullptr;
    // (the split, every GPU fetching a share of the misses - g_pfetch: the token path's table, where the experts the
    //  other GPUs fetch are marked held elsewhere too; tab_blob keeps where they are held, for windows and prompts)
    const uint8_t** tab_tok = nullptr;
    float* tab_sc[3] = {};
    std::vector<const uint8_t*> tab_h;             // (tab_blob on the host: a short prompt's groups)
    // the state: of the visit being run (bind_visit)
    uint16_t *kc = nullptr, *vc = nullptr;         // FP16 [kv_cap][KV * D] (IK2_KV=f16)
    uint8_t *kc8 = nullptr, *vc8 = nullptr;        // FP8 E4M3 [kv_cap][KV * D] (IK2_KV=fp8)
    int kv_cap = 0;
    bool kv_host = false;                          // (KV streaming) kc8 / vc8 (kc / vc) are pinned host RAM
    float *h_k, *h_v, *h_attn, *h_mlp;             // conv histories [3][C']
    float *rec_old[4] = {}, *rec_x[4] = {};        // (speculative) the convs' histories and inputs of a verify window
};

// A layer visit and its own state.  Without a loop a visit is a layer; a looped core's layer is visited once a pass,
// each time with that visit's K / V cache and conv histories (the weights, and the experts in the cache, are the
// layer's).  bind_visit() points the layer's state at a visit's before it runs.
struct Visit {
    int l = 0;        // the layer
    int pass = 0;     // the core's pass (0: its first, or a layer outside the core)
    uint16_t *kc = nullptr, *vc = nullptr;
    uint8_t *kc8 = nullptr, *vc8 = nullptr;
    int kv_cap = 0;
    bool kv_host = false;
    float *h_k = nullptr, *h_v = nullptr, *h_attn = nullptr, *h_mlp = nullptr;
    float *rec_old[4] = {}, *rec_x[4] = {};
};

struct Model {
    Config c;
    std::vector<Layer> L;
    std::vector<Visit> V;   // the visits of a token, in order
    Mat out_w;            // [n_rows][C]
    float *out_norm, *out_res_score, *embd_norm;
    float* lp_query_all = nullptr;   // a looped core's message queries, layer by layer ([n_core][4][C]: Layer::lp_query's)
    const uint8_t* embd;  // host Q8_0 [n_rows][C]
    int embd_type;
};

inline Layer& bind_visit(Model& M, int v) {
    const Visit& Vi = M.V[v];
    Layer& Ly = M.L[Vi.l];
    Ly.kc = Vi.kc, Ly.vc = Vi.vc, Ly.kc8 = Vi.kc8, Ly.vc8 = Vi.vc8, Ly.kv_cap = Vi.kv_cap, Ly.kv_host = Vi.kv_host;
    Ly.h_k = Vi.h_k, Ly.h_v = Vi.h_v, Ly.h_attn = Vi.h_attn, Ly.h_mlp = Vi.h_mlp;
    for (int i = 0; i < 4; ++i) Ly.rec_old[i] = Vi.rec_old[i], Ly.rec_x[i] = Vi.rec_x[i];
    return Ly;
}

// ---- the device helpers

cublasHandle_t g_blas;
cudaStream_t g_s;
cudaStream_t g_cs;          // the experts' copies of the token path, beside the compute stream
cudaEvent_t g_ev;
bool g_overlap = true;      // IK2_OVERLAP=0: the copies on the compute stream, before the experts
// The CPU lane (IK2_CPU=1: on): a missing NVFP4 expert computed in host memory on hy4::Lane while the others' blocks
// are copied; its own blocks follow on the copy stream without being waited for ("lazy"), so it is in VRAM next time.
std::unique_ptr<ik2::cpu::Lane> g_cpu;
double g_t_cpu = 0.5e-3, g_t_up = 0.36e-3;   // seconds an expert: the lane's (measured as it runs), the link's
uint64_t g_n_cpu = 0, g_n_wait = 0;
bool g_cpu_lazy = true;   // IK2_CPU_LAZY=0: a CPU-computed expert is not copied in afterwards (the link carries less)
constexpr int kRing = 256;
cudaEvent_t g_ring[kRing];                   // a lazy batch's end on the copy stream, by sequence number
uint64_t g_seq_next = 1, g_seq_done = 0;
void lazy_poll() {
    while (g_seq_done + 1 < g_seq_next && cudaEventQuery(g_ring[(g_seq_done + 1) % kRing]) == cudaSuccess) ++g_seq_done;
}

// IK2_PROF=1: the stream waited for at each phase's end, its time added to the phase (slower, but where it goes)
bool g_prof = false;
bool g_mv = true;   // IK2_MV=0: a few tokens' experts through the FP16 GEMMs too
// How often each expert is picked by a token (prefill and decode), [n_layer * E]: IK2_POP_OUT=FILE writes it at
// the end (int32 n_layer, int32 E, then uint64 counts); IK2_WARM=FILE fills the expert cache with the most picked
// experts at load, so the first requests do not start from an empty cache.
std::vector<uint64_t> g_pop;
int g_pop_E = 0;
void pop_count(int l, const int* top, int S) {
    if (g_pop.empty()) return;
    for (int i = 0; i < S; ++i) ++g_pop[(size_t) l * g_pop_E + top[i]];
}
void pop_dump() {
    const char* f = getenv("IK2_POP_OUT");
    if (!f || g_pop.empty()) return;
    FILE* o = std::fopen(f, "wb");
    if (!o) return;
    const int32_t hdr[2] = {(int32_t) (g_pop.size() / g_pop_E), (int32_t) g_pop_E};
    std::fwrite(hdr, 4, 2, o);
    std::fwrite(g_pop.data(), 8, g_pop.size(), o);
    std::fclose(o);
}
int g_pop_E_ep = 0;
// IK2_EP=1 with --gpus 2: expert parallel. Every layer's attention and dense weights (and the KV cache) on GPU 0;
// expert e of every layer belongs to GPU e & 1, each GPU with its own cache over all layers and its own PCIe link.
// In decode a layer's picks go to their GPUs at once, both links copying the misses side by side.
bool g_ep = false;
cudaEvent_t g_ep_x, g_ep_cp[2], g_ep_done;
// IK2_TP=1 with --gpus 2: the experts tensor-parallel instead. GPU d holds half of every expert: rows [d F/2, ..) of
// gate and up and rows [d C/2, ..) of down, so every miss is half on each link. A layer: each GPU its half of h
// (gate/up/SwiGLU), the halves swapped (P2P), each GPU its half of the output rows (down), concatenated on GPU 0.
// Attention, dense weights and the KV cache on GPU 0 as with IK2_EP.
bool g_tp = false;
cudaEvent_t g_tp_h[2];
int g_tp_F = 0, g_tp_C = 0;
inline bool dual() { return g_ep || g_tp; }
// which GPU an expert belongs to, [n_layer * E]: IK2_EP_SPLIT = GPU 1's share of the picks (0.5; GPU 0 also holds the
// attention, the dense weights and the KV cache). With IK2_WARM's profile each layer's experts are dealt by how often
// they are picked, so the two GPUs' shares come out as asked; without it by a hash of the expert.
std::vector<uint8_t> g_ep_own;
inline int ep_owner(int l, int e) { return g_ep_own[(size_t) l * g_pop_E_ep + e]; }
bool g_flash_tu = false;   // (the fused prompt attention on Turing: FP16 KV only)
bool g_flash = true;   // IK2_FLASH=0: the prefill's attention (FP16 KV) through the logits in memory and cuBLAS, not fused
int g_n_sm = 0;
bool g_pa70 = false;   // Volta: a prompt chunk's attention on a full layer on mma.m8n8k4 (IK2_PA70=0: cuBLAS)
// (from this many keys on - a chunk ending there or deeper; below it cuBLAS as before, the answers of v1.1.73;
//  IK2_PA70_MIN: tests and the owner's choice)
int g_pa70_min = 65536;
bool g_group = true;   // IK2_GROUP=0: 2 .. 8 tokens' experts a slot at a time, their attention a head at a time
bool g_group_exp = true, g_group_attn = true;   // (IK2_GROUP=1: the experts grouped only, 2: the attention only)
FILE* g_trace = nullptr;   // IK2_TRACE=FILE: each layer's picks, records of int32 (layer, T, K, T x K experts)
struct Prof {
    double attn = 0, route = 0, upload = 0, experts = 0, rest = 0, attn_swa = 0;
    double p0[3] = {};    // a layer's norm+residual pieces on a looped visit: attn_res, loop gates, the three norms (full layers)
    double p0s[4] = {};   // the same on sliding layers; [3]: a plain visit's fused attn_res_rms
    double p1w = 0;   // GPU 0 waiting for GPU 1's experts after its own are done (IK2_PF_GPU1)
    double ex[6] = {};   // the prompt's experts: gather, decode gate/up, gemm gate/up, swiglu+decode down, gemm down, scatter
    double ph[2][5] = {};   // attention layer's phases [sliding]: norm/residual, projections+convs, prep_qkv, core, gate+o-proj
    double t = 0;
    void start() {
        if (g_prof) cudaStreamSynchronize(g_s), t = now();
    }
    void lap(double& acc) {
        if (!g_prof) return;
        cudaStreamSynchronize(g_s);
        const double n = now();
        acc += n - t;
        t = n;
    }
} g_pf;

// (IK2_VRAM_TRACE=1: every device allocation of 1 MiB or more with its source line, as the load makes them)
template <class T>
T* dalloc(size_t n, int line = __builtin_LINE()) {
    static const int trace = getenv("IK2_VRAM_TRACE") ? std::atoi(getenv("IK2_VRAM_TRACE")) : 0;
    T* p = nullptr;
#ifdef MAYA_USE_SYCL   // (Intel: an allocation above the most the GPU gives in one is named as that, not as a full card)
    if (n * sizeof(T) > maya::sycl_compat::max_alloc() && cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
        char m[200];
        std::snprintf(m, sizeof m, "one allocation of %.2f GiB (line %d) is more than this GPU gives in one (%.2f GiB)",
                      n * sizeof(T) / 1073741824.0, line, maya::sycl_compat::max_alloc() / 1073741824.0);
        die(m);
    }
    if (!p)
#endif
    CU(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    if (trace && (trace >= 2 || n * sizeof(T) >= ((size_t) 1 << 20))) {
        size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
        std::printf("vram trace: line %d, %.3f MiB (the card's free then %.1f MiB)\n", line, n * sizeof(T) / 1048576.0,
                    f / 1048576.0);
    }
    return p;
}

// Y [T][N] (ldy) = X [T][K] FP16 . W [N][K]^T FP16, F32 sums
void gemm16(const uint16_t* W, int N, int Kd, const uint16_t* X, int T, float* Y, int ldy, float beta = 0.0f) {
#ifdef MAYA_USE_HIP
    // (AMD: hipBLASLt's kernel for the shape measured once on this GPU and kept in the store - hipBLAS's own pick for
    //  these FP16 shapes on gfx11 is its generic kernel, ~5x slower; fewer than kMinRows rows: hipBLAS)
    if (beta == 0.0f && maya::ds4::lt::gemm(g_s, W, N, Kd, X, Kd, T, Y, ldy)) return;
#endif
    const float one = 1.0f;
    CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, Kd, &one, W, CUDA_R_16F, Kd, X, CUDA_R_16F, Kd, &beta, Y,
                    CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

uint8_t* g_stage = nullptr;   // a raw tensor on its way to its FP16 decode
size_t g_stage_bytes = 0;

bool g_dense_q8 = false;
#ifdef MAYA_USE_SYCL
// (Intel: an error of the device's runtime that nothing caught is said in words before the process ends)
static const bool g_said_on_terminate = (std::set_terminate([] {
    try {
        if (const std::exception_ptr e = std::current_exception()) std::rethrow_exception(e);
        std::fprintf(stderr, "maya-ik2: stopped without an error to name\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maya-ik2: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "maya-ik2: an error of an unknown kind\n");
    }
    std::fflush(nullptr);
    std::_Exit(3);
}), true);
#endif
// The KV cache in FP16 (IK2_KV=fp8: E4M3, half the bytes).  Against ref/inkling2.py over 48 tokens FP16 kept every
// top-1 token (KL mean 8.5e-4) and FP8 changed 5 (KL 8.3e-3): Inkling's router is full of near-ties, so FP8's 1.5% in
// layer 0's attention output already moves 7 of 48 tokens' experts.  The full layers' cache is 32 KB a token in FP16.
bool g_kv_fp8 = false;
// KV streaming (--kv-streaming auto|on|off, --kv-resident N): the full-attention visits' K / V (the context's whole
// length each) of all but N of them in pinned host RAM, mapped for the GPU.  Every attention over a full visit reads
// all its positions: a token copies them into a VRAM ring as it goes (below), a short verify window reads them over
// the bus in place, and a prompt's chunk copies a host visit's rows into one VRAM staging pair first (one read a
// chunk, not one a few queries).  The same kernels on the same bytes: the answers are those of the cache in VRAM.  auto: only where the
// cache would not fit in VRAM beside the model (a 24 GB card past ~352K, the trained 1M), else off - as before.
int g_kv_stream = -1;        // -1 auto, 0 off, 1 on
int g_kv_resident = -1;      // full visits whose K / V stay in VRAM (-1: as many as fit)
std::vector<char> g_kv_host; // [visit] 1: its K / V in host RAM (set by the plan)
uint8_t *g_kv_stage_k = nullptr, *g_kv_stage_v = nullptr;   // a host visit's rows for a prompt chunk (VRAM)
// The staging pair is the "swing" visit's VRAM: a full visit kept in VRAM for tokens that, while a prompt runs, has
// its rows in RAM like the streamed ones (copied there first) and lends its VRAM to the staging - one more visit in
// VRAM for the tokens, no pair kept aside.  A token's attention over a streamed visit: its rows copied by DMA (the
// copy stream, faster than the GPU's reads over the bus) into a ring of kKvRing slots, a few of the kernel's blocks a
// slot, the copies ahead of the kernels (their partials the whole launch's: the same answers).
int g_kv_swing = -1;                       // the swing visit (-1: none)
bool g_kv_swing_host = false;              // its rows in RAM now (a prompt's), its VRAM the staging pair
void *g_swing_dk = nullptr, *g_swing_dv = nullptr, *g_swing_hk = nullptr, *g_swing_hv = nullptr;
constexpr int kKvRing = 2;
uint8_t *g_ring_k[kKvRing] = {}, *g_ring_v[kKvRing] = {};
size_t g_ring_rows = 0;                    // a slot's rows
int g_ring_tgt = 16384;                    // rows a slot aims at (a few blocks a slot at short positions)
cudaStream_t g_kv_cs = nullptr;
cudaEvent_t g_ring_ready[kKvRing] = {}, g_ring_done[kKvRing] = {};
bool g_kv_streaming = false;               // any visit streamed (the token and block paths without their graphs)
int g_depth = 0;            // IK2_DEPTH=N (CLI tests): the prompt placed at position N, the cache before it zeros
// the RAM the system has free now (bytes; 0 unknown)
size_t host_ram_avail() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (size_t) ms.ullAvailPhys : 0;
#else
    FILE* mi = std::fopen("/proc/meminfo", "r");
    if (!mi) return 0;
    char line[256];
    unsigned long long av_kb = 0;
    while (std::fgets(line, sizeof line, mi)) std::sscanf(line, "MemAvailable: %llu kB", &av_kb);
    std::fclose(mi);
    return (size_t) av_kb * 1024;
#endif
}
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
// Windows with an NVIDIA card: the process's WDDM system-memory budget and what it uses of it now, which counts every
// pinned byte - the figures the GLM engine's pinning limit reads (#1366).  The adapter is CUDA's, found by its LUID.
// dxgi.dll is loaded from the system's folder here, not linked.  False: not read.
static bool win_pin_budget(uint64_t& budget, uint64_t& usage) {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const HMODULE dx = LoadLibraryExA("dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dx) return false;
    typedef HRESULT(WINAPI * MakeFactory)(REFIID, void**);
    const MakeFactory make = (MakeFactory) (void*) GetProcAddress(dx, "CreateDXGIFactory1");
    IDXGIFactory1* factory = nullptr;
    if (!make || FAILED(make(IID_PPV_ARGS(&factory))) || !factory) return false;
    bool found = false;
    for (UINT i = 0; !found; ++i) {
        IDXGIAdapter1* adapter = nullptr;
        if (FAILED(factory->EnumAdapters1(i, &adapter)) || !adapter) break;
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && std::memcmp(&desc.AdapterLuid, prop.luid, sizeof prop.luid) == 0) {
            IDXGIAdapter3* a3 = nullptr;
            if (SUCCEEDED(adapter->QueryInterface(IID_PPV_ARGS(&a3))) && a3) {
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info)))
                    budget = info.Budget, usage = info.CurrentUsage, found = true;
                a3->Release();
            }
        }
        adapter->Release();
    }
    factory->Release();
    return found;
}
// The recent experts by themselves on Windows (never run on a Windows PC of ours): they leave `need` bytes of experts
// in RAM, all pinned for the GPU - more than without them.  True only where that provably fits: under the pinning
// budget left (the #1366 rule: no pin is tried to find out, a refused one can leave the card unusable) and in the RAM
// and commit free now, each with kWinKeepRoom beside it.  Nothing read: false.  why: the reason, for the one line.
constexpr uint64_t kWinKeepRoom = (uint64_t) 1536 << 20;
static bool win_keep_fits(size_t need, std::string& why) {
    char m[240];
    uint64_t budget = 0, usage = 0;
    if (!win_pin_budget(budget, usage) || budget == 0) {
        why = "Windows' pinning budget for the engine could not be read";
        return false;
    }
    const uint64_t left = budget > usage ? budget - usage : 0;
    if (left < (uint64_t) need + kWinKeepRoom) {
        std::snprintf(m, sizeof m, "they would leave %.1f GiB of experts to pin in RAM and Windows' pinning budget has "
                      "%.1f GiB left", need / 1073741824.0, left / 1073741824.0);
        why = m;
        return false;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) {
        why = "the free RAM could not be read";
        return false;
    }
    const uint64_t fr = std::min<uint64_t>(ms.ullAvailPhys, ms.ullAvailPageFile);
    if (fr < (uint64_t) need + kWinKeepRoom) {
        std::snprintf(m, sizeof m, "they would leave %.1f GiB of experts in RAM and %.1f GiB is free now",
                      need / 1073741824.0, fr / 1073741824.0);
        why = m;
        return false;
    }
    return true;
}
#endif
// What the system still lets this process pin for the GPU, where that is known: Windows with an NVIDIA card (read as
// above; no pin is tried to find it - #1378: after a pin Windows refused the card refused every allocation of the
// load).  IK2_PIN_BUDGET_GB=N: N GiB as if read, on any system (tests).  False: not known - Linux, AMD, no reading.
static bool pin_budget_left(uint64_t& left) {
    if (const char* e = getenv("IK2_PIN_BUDGET_GB"); e && *e) {
        left = (uint64_t) (std::max(0.0, std::atof(e)) * 1073741824.0);
        return true;
    }
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
    uint64_t wb = 0, wu = 0;
    if (win_pin_budget(wb, wu) && wb != 0) {
        left = wb > wu ? wb - wu : 0;
        return true;
    }
#endif
    return false;
}
// (the part of that budget the experts leave alone: what the load pins after them - IK2_PIN_ROOM_MB, 1024)
static size_t pin_budget_room() {
    const char* e = getenv("IK2_PIN_ROOM_MB");
    return (size_t) (std::max(0.0, e && *e ? std::atof(e) : 1024.0) * 1048576.0);
}
// Q8_0 blocks (2 bytes of FP16 scale, 32 int8 values) taken apart into m.q8 / m.q8d on the device; false if the
// matrix cannot be kept so (another type, or K not a multiple of 128)
bool upload_planar(Mat& m, const std::vector<const uint8_t*>& parts, const std::vector<size_t>& part_values) {
    if (m.type != k::kQ8_0 || m.K % 128) return false;
    size_t n = 0;
    for (size_t v : part_values) n += v;
    std::vector<int8_t> q(n);
    std::vector<uint16_t> d(n / 32);
    size_t b = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const uint8_t* p = parts[i];
        for (size_t j = 0; j < part_values[i] / 32; ++j, ++b, p += 34) {
            std::memcpy(&d[b], p, 2);
            std::memcpy(&q[b * 32], p + 2, 32);
        }
    }
    // (the scales after the values in one allocation, on a 64-byte boundary: one rounding to the driver's granule a
    //  matrix instead of two)
    const size_t d_off = (n + 63) / 64 * 64;
    m.q8 = dalloc<int8_t>(d_off + n / 32 * 2);
    m.q8d = (uint16_t*) (m.q8 + d_off);
    CU(cudaMemcpy(m.q8, q.data(), n, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(m.q8d, d.data(), n / 32 * 2, cudaMemcpyHostToDevice));
    return true;
}

constexpr int kGgF16 = 1;   // (the GGUF's F16: an EXL3 pack's dense matrices - kept as FP16, products by mv_f16 / GEMMs)
std::vector<float> host_f32(const Shards& S, const std::string& n, size_t expect);
uint16_t* dev_f16(const std::vector<float>& v);
#ifdef IK2_EXL3
bool g_exl3_dense = false;   // (an EXL3 pack, format 2: its attention linears and head as <name>.exl3 blobs)
std::string x3_name(const std::string& n) {   // <name>.weight -> <name>.exl3
    const std::string w = ".weight";
    const bool tail = n.size() > w.size() && n.compare(n.size() - w.size(), w.size(), w) == 0;
    return (tail ? n.substr(0, n.size() - w.size()) : n) + ".exl3";
}
bool x3_has(const Shards& S, const std::string& n) { return g_exl3_dense && S.info(x3_name(n)) != nullptr; }
int x3_rows(const Shards& S, const std::string& n) {   // the blob's outputs (n)
    const std::string xn = x3_name(n);
    const auto* t = S.info(xn);
    if (!t || t->elements() < 256) die(xn + ": not an EXL3 blob (format 2)");
    int32_t h[10];
    std::memcpy(h, S.data(xn), 40);
    if (h[0] != 0x334C5845 || h[1] != 2 || h[3] <= 0) die(xn + ": not an EXL3 blob (format 2)");
    return h[3];
}
// <name>.exl3 (the pack's blob: a 256-byte header, then suh | svh | trellis) to the device, as m's segment from row r0
void x3_push(const Shards& S, const std::string& n, int r0, int Kd, Mat& m) {
    const std::string xn = x3_name(n);
    const auto* t = S.info(xn);
    if (!t || t->elements() < 256) die(xn + ": not an EXL3 blob (format 2)");
    const uint8_t* p = S.data(xn);
    int32_t h[10];
    int64_t total = 0;
    std::memcpy(h, p, 40);
    std::memcpy(&total, p + 40, 8);
    if (h[0] != 0x334C5845 || h[1] != 2) die(xn + ": not an EXL3 blob (format 2)");
    if (h[2] != Kd) die(xn + ": " + std::to_string(h[2]) + " inputs, expected " + std::to_string(Kd));
    if ((uint64_t) total != t->elements()) die(xn + ": its size");
    {   // (the header's parts inside the blob, after its 256 bytes: a damaged pack is refused, never read past)
        const int64_t k = h[2], nn = h[3];
        const auto inside = [&](int64_t off, int64_t bytes) { return off >= 256 && bytes > 0 && off + bytes <= total; };
        if (k <= 0 || nn <= 0 || h[4] <= 0 || h[4] > 16 || !inside(h[6], 2 * k) || !inside(h[7], 2 * nn) || (h[8] & 3) ||
            !inside(h[8], (int64_t) ik2::exl3::trellis_bytes_k2(k, nn, h[4])))
            die(xn + ": a damaged EXL3 blob (its parts' offsets)");
    }
    uint8_t* d = dalloc<uint8_t>((size_t) total);
    CU(cudaMemcpy(d, p, (size_t) total, cudaMemcpyHostToDevice));
    Mat::X3Seg sg;
    sg.r0 = r0, sg.n = h[3];
    sg.m.suh = (const uint16_t*) (d + h[6]), sg.m.svh = (const uint16_t*) (d + h[7]);
    sg.m.trellis = (const uint32_t*) (d + h[8]);
    sg.m.k = h[2], sg.m.n = h[3], sg.m.k2 = h[4], sg.m.cb = h[5];
    if (!ik2::exl3::supported(sg.m)) die(xn + ": an EXL3 matrix the kernels do not take");
    m.x3.push_back(sg);
}
#endif
Mat load_mat(const Shards& S, const std::string& n, int N, int Kd) {
#ifdef IK2_EXL3
    if (x3_has(S, n)) {
        Mat m;
        m.K = Kd;
        x3_push(S, n, 0, Kd, m);
        m.N = m.x3[0].n;
        if (m.N < N) die(n + ": its EXL3 blob has " + std::to_string(m.N) + " rows");
        return m;
    }
#endif
    const auto* t = S.info(n);
    if (!t) die("no tensor " + n);
    if (t->elements() != (uint64_t) N * Kd) die(n + ": " + std::to_string(t->elements()) + " values");
    if ((int) t->type == kGgF16) {
        Mat m;
        m.type = kGgF16, m.N = N, m.K = Kd;
        m.f16 = dalloc<uint16_t>((size_t) N * Kd);
        CU(cudaMemcpy(m.f16, S.data(n), (size_t) N * Kd * 2, cudaMemcpyHostToDevice));
        return m;
    }
    if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
        die(n + ": type " + t->type_name() + " not read here");
    Mat m;
    m.type = (int) t->type, m.N = N, m.K = Kd;
    const size_t nb = tensor_bytes(*t);
    if (g_dense_q8) {
        if (upload_planar(m, {S.data(n)}, {(size_t) N * Kd})) return m;
        m.raw = dalloc<uint8_t>(nb);
        CU(cudaMemcpy(m.raw, S.data(n), nb, cudaMemcpyHostToDevice));
        return m;
    }
    if (nb > g_stage_bytes) {
        if (g_stage) cudaFree(g_stage);
        g_stage = dalloc<uint8_t>(g_stage_bytes = nb);
    }
    CU(cudaMemcpy(g_stage, S.data(n), nb, cudaMemcpyHostToDevice));
    m.f16 = dalloc<uint16_t>((size_t) N * Kd);
    k::decode_f16(m.type, g_stage, (size_t) N * Kd, m.f16, g_s);
    CU(cudaStreamSynchronize(g_s));
    return m;
}

struct SegPack {
    float* dst[6];
    int off[7];
    int n;
};
// (float4 a thread when every width is a multiple of 4 - the segments' lookup unrolled, so the parameters stay in
// the constant bank instead of being copied to local memory for a dynamic index)
__global__ void unpack_segments4_kernel(const float4* __restrict__ src, int T, SegPack p) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const int stride4 = p.off[p.n] >> 2;
    if (c4 >= stride4 || t >= T) return;
    const float4 v = src[(size_t) t * stride4 + c4];
    const int col = c4 << 2;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < p.n && col >= p.off[s] && col < p.off[s + 1]) {
            const int w = p.off[s + 1] - p.off[s];
            *(float4*) (p.dst[s] + (size_t) t * w + (col - p.off[s])) = v;
        }
    }
}
__global__ void unpack_segments_kernel(const float* __restrict__ src, int T, SegPack p) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int stride = p.off[p.n];
    if (col >= stride || t >= T) return;
    const float v = src[(size_t) t * stride + col];
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < p.n && col >= p.off[s] && col < p.off[s + 1]) {
            const int w = p.off[s + 1] - p.off[s];
            p.dst[s][(size_t) t * w + (col - p.off[s])] = v;
        }
    }
}
void unpack_segments(const float* src, int T, const std::initializer_list<std::pair<float*, int>>& segs, cudaStream_t s) {
    SegPack p{};
    p.n = (int) segs.size();
    int off = 0, idx = 0;
    bool vec = ((uintptr_t) src & 15) == 0;
    p.off[0] = 0;
    for (const auto& sg : segs) {
        p.dst[idx] = sg.first;
        vec = vec && (sg.second & 3) == 0 && ((uintptr_t) sg.first & 15) == 0;
        off += sg.second;
        p.off[++idx] = off;
    }
    if (vec) {
        const dim3 grid((unsigned) ((off / 4 + 255) / 256), (unsigned) T);
        MAYA_LAUNCH(grid, 256, s, unpack_segments4_kernel)((const float4*) src, T, p);
    } else {
        const dim3 grid((unsigned) ((off + 255) / 256), (unsigned) T);
        MAYA_LAUNCH(grid, 256, s, unpack_segments_kernel)(src, T, p);
    }
}

struct MatPart {
    std::string name;
    int N = 0;
    std::vector<float> f32;
};
#ifdef IK2_EXL3
// a fused matrix whose parts are EXL3 blobs (the others F16 rows): false when no part is
bool x3_fused(const Shards& S, const std::vector<MatPart>& parts, int Kd, Mat& out) {
    bool any = false;
    for (const auto& pt : parts) any = any || (pt.f32.empty() && x3_has(S, pt.name));
    if (!any) return false;
    out = Mat{};
    out.K = Kd;
    int row = 0;
    for (const auto& pt : parts) {
        if (pt.f32.empty() && x3_has(S, pt.name)) {
            x3_push(S, pt.name, row, Kd, out);
            if (out.x3.back().n != pt.N) die(pt.name + ": its EXL3 blob has " + std::to_string(out.x3.back().n) + " rows");
        } else {
            Mat::X3Seg sg;
            sg.r0 = row, sg.n = pt.N;
            sg.f16 = dev_f16(pt.f32.empty() ? host_f32(S, pt.name, (size_t) pt.N * Kd) : pt.f32);
            out.x3.push_back(sg);
        }
        row += pt.N;
    }
    out.N = row;
    return true;
}
#endif

void ensure_stage(size_t nb) {
    if (nb > g_stage_bytes) {
        if (g_stage) cudaFree(g_stage);
        g_stage = dalloc<uint8_t>(g_stage_bytes = nb);
    }
}

Mat load_fused_f16(const Shards& S, const std::vector<MatPart>& parts, int Kd) {
#ifdef IK2_EXL3
    {
        Mat x;
        if (x3_fused(S, parts, Kd, x)) return x;
    }
#endif
    int N_tot = 0;
    for (const auto& pt : parts) N_tot += pt.N;
    Mat m;
    m.N = N_tot;
    m.K = Kd;
    m.f16 = dalloc<uint16_t>((size_t) N_tot * Kd);
    int row = 0;
    for (const auto& pt : parts) {
        if (pt.f32.empty() && !S.info(pt.name)) die("no tensor " + pt.name);
        if (pt.f32.empty() && (int) S.info(pt.name)->type == kGgF16) {
            if (S.info(pt.name)->elements() != (uint64_t) pt.N * Kd) die(pt.name + ": shape");
            CU(cudaMemcpy(m.f16 + (size_t) row * Kd, S.data(pt.name), (size_t) pt.N * Kd * 2, cudaMemcpyHostToDevice));
        } else if (pt.f32.empty()) {
            const auto* t = S.info(pt.name);
            if (!t) die("no tensor " + pt.name);
            if (t->elements() != (uint64_t) pt.N * Kd) die(pt.name + ": " + std::to_string(t->elements()) + " values");
            if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
                die(pt.name + ": type " + t->type_name() + " not read here");
            const size_t nb = tensor_bytes(*t);
            ensure_stage(nb);
            CU(cudaMemcpy(g_stage, S.data(pt.name), nb, cudaMemcpyHostToDevice));
            k::decode_f16((int) t->type, g_stage, (size_t) pt.N * Kd, m.f16 + (size_t) row * Kd, g_s);
        } else {
            const size_t nb = pt.f32.size() * 4;
            ensure_stage(nb);
            CU(cudaMemcpy(g_stage, pt.f32.data(), nb, cudaMemcpyHostToDevice));
            k::to_f16((const float*) g_stage, pt.f32.size(), m.f16 + (size_t) row * Kd, g_s);
        }
        row += pt.N;
    }
    CU(cudaStreamSynchronize(g_s));
    return m;
}

bool try_load_fused_raw(const Shards& S, const std::vector<MatPart>& parts, int Kd, Mat& out) {
    int ty = -1, N_tot = 0;
    size_t nb_tot = 0;
#ifdef IK2_EXL3
    if (x3_fused(S, parts, Kd, out)) return true;
#endif
    {   // (an EXL3 pack: every part F16 - one FP16 matrix, as load_fused_f16 makes it)
        bool all16 = true;
        for (const auto& pt : parts) all16 = all16 && pt.f32.empty() && S.info(pt.name) && (int) S.info(pt.name)->type == kGgF16;
        if (all16) {
            out = load_fused_f16(S, parts, Kd);
            out.type = kGgF16;
            return true;
        }
    }
    for (const auto& pt : parts) {
        if (!pt.f32.empty()) return false;
        const auto* t = S.info(pt.name);
        if (!t) die("no tensor " + pt.name);
        if (t->elements() != (uint64_t) pt.N * Kd) die(pt.name + ": " + std::to_string(t->elements()) + " values");
        if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
            die(pt.name + ": type " + t->type_name() + " not read here");
        if (ty == -1) ty = (int) t->type;
        else if (ty != (int) t->type) ty = -2;   // (-2: the parts' types differ)
        N_tot += pt.N;
        nb_tot += tensor_bytes(*t);
    }
    if (ty == -2) {   // (the parts' types differ: each part its own blocks, the matrix their list)
        Mat* segs = new Mat[parts.size()];
        for (size_t i = 0; i < parts.size(); ++i) segs[i] = load_mat(S, parts[i].name, parts[i].N, Kd);
        out = Mat{};
        out.type = -1, out.N = N_tot, out.K = Kd;
        out.seg = segs, out.nseg = (int) parts.size();
        return true;
    }
    out = Mat{};
    out.type = ty;
    out.N = N_tot;
    out.K = Kd;
    {
        std::vector<const uint8_t*> ps;
        std::vector<size_t> vs;
        for (const auto& pt : parts) ps.push_back(S.data(pt.name)), vs.push_back((size_t) pt.N * Kd);
        if (upload_planar(out, ps, vs)) return true;
    }
    out.raw = dalloc<uint8_t>(nb_tot);
    size_t off = 0;
    for (const auto& pt : parts) {
        const size_t nb = tensor_bytes(*S.info(pt.name));
        CU(cudaMemcpy(out.raw + off, S.data(pt.name), nb, cudaMemcpyHostToDevice));
        off += nb;
    }
    return true;
}

#ifdef IK2_EXL3
// a segmented matrix (an EXL3 pack's) over T activations (x + t x_ld, y + t ldy; T <= 16 a call): its EXL3 segments
// in one ik2::exl3::mv call (weights read once for all T, each column the bits of its own one-token job), its FP16
// segments mv_f16 a token at a time - a window's rows the one-token path's to the bit (the same calls, the same jobs)
void x3_mv(const Mat& m, const float* x, size_t x_ld, int T, float* y, size_t ldy) {
    for (int t0 = 0; t0 < T; t0 += ik2::exl3::kMaxMvCols) {
        const int nt = std::min(T - t0, ik2::exl3::kMaxMvCols);
        ik2::exl3::MvJob jobs[ik2::exl3::kMaxMvJobs];
        int nj = 0;
        for (const auto& sg : m.x3) {
            if (sg.f16) {
                for (int t = t0; t < t0 + nt; ++t) k::mv_f16(sg.f16, sg.n, m.K, x + t * x_ld, y + t * ldy + sg.r0, g_s);
                continue;
            }
            ik2::exl3::MvJob& j = jobs[nj++];
            j = ik2::exl3::MvJob{};
            j.m = &sg.m, j.xf = x + t0 * x_ld, j.y = y + t0 * ldy + sg.r0, j.ncol = nt, j.xf_cs = x_ld, j.y_cs = ldy;
            if (nj == ik2::exl3::kMaxMvJobs) {
                if (!ik2::exl3::mv(jobs, nj, g_s)) die("exl3 mv: a product failed");
                nj = 0;
            }
        }
        if (nj && !ik2::exl3::mv(jobs, nj, g_s)) die("exl3 mv: a product failed");
    }
}
// IK2_EXL3_MV_BENCH=1: the dense EXL3 products a layer visit makes (a sliding layer's q k v r gate and output, a
// global layer's q r gate, k, v), and the head - x3_mv for 1 and 8 activations, each the fastest of 7 rounds of 20
void x3_mv_bench(const std::vector<std::pair<const char*, const Mat*>>& mats) {
    size_t mk = 0, mn = 0;
    for (const auto& p : mats) mk = std::max(mk, (size_t) p.second->K), mn = std::max(mn, (size_t) p.second->N);
    std::vector<float> hx(8 * mk);
    uint32_t r = 7u;
    for (float& v : hx) r = r * 1664525u + 1013904223u, v = ((int) (r >> 9) % 2001 - 1000) / 1000.0f;
    float* x = dalloc<float>(8 * mk);
    float* y = dalloc<float>(8 * mn);
    CU(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    for (const auto& p : mats) {
        const Mat& m = *p.second;
        if (m.x3.empty()) continue;
        float best[2] = {1e30f, 1e30f};
        for (int round = 0; round < 7; ++round)
            for (int ti = 0; ti < 2; ++ti) {
                const int T = ti ? 8 : 1;
                x3_mv(m, x, mk, T, y, mn);
                CU(cudaEventRecord(e0, g_s));
                for (int it = 0; it < 20; ++it) x3_mv(m, x, mk, T, y, mn);
                CU(cudaEventRecord(e1, g_s));
                CU(cudaEventSynchronize(e1));
                float ms = 0;
                CU(cudaEventElapsedTime(&ms, e0, e1));
                best[ti] = std::min(best[ti], ms * 1000.0f / 20);
            }
        std::printf("mv bench %-14s %6d x %5d (%zu segments): 1 activation %7.1f us, 8 activations %7.1f us\n", p.first,
                    m.N, m.K, m.x3.size(), best[0], best[1]);
    }
    std::fflush(stdout);
}
#endif
// one token's product over a dense matrix kept as the GGUF's blocks, or planar
void mv1(const Mat& m, const float* x, float* y) {
    if (m.nseg) {
        for_segs(m, 0, m.N, [&](const Mat& part, int r) { mv1(part, x, y + r); });
        return;
    }
#ifdef IK2_EXL3
    if (!m.x3.empty()) {
        x3_mv(m, x, 0, 1, y, 0);
        return;
    }
#endif
    if (m.f16) k::mv_f16(m.f16, m.N, m.K, x, y, g_s);   // (an EXL3 pack's dense matrices)
    else if (m.q8) k::mv_q8p(m.q8, m.q8d, m.N, m.K, x, y, g_s);
    else k::mv_blocks(m.type, m.raw, m.N, m.K, x, y, g_s);
}
// ... with up to two short convs on its rows: the planar Q8 product has them as its epilogue (a launch less each;
// those rows of y are then not written), any other matrix gets the product and then the convs
void mv1c(const Mat& m, const float* x, float* y, const k::MvConv& c0, const k::MvConv& c1 = k::MvConv{}) {
    if (m.nseg) {   // (a conv's rows are a part's: it rides that part's product)
        for_segs(m, 0, m.N, [&](const Mat& part, int r) {
            k::MvConv cv[2] = {c0, c1};
            for (k::MvConv& v : cv) {
                if (v.n && v.r0 >= r && v.r0 + v.n <= r + part.N) v.r0 -= r;
                else if (v.n && v.r0 < r + part.N && v.r0 + v.n > r) die("a short conv's rows across two parts of a matrix");
                else v = k::MvConv{};
            }
            mv1c(part, x, y + r, cv[0], cv[1]);
        });
        return;
    }
    if (m.q8) {
        k::mv_q8p_conv(m.q8, m.q8d, m.N, m.K, x, y, c0, c1, g_s);
        return;
    }
#ifdef IK2_EXL3
    if (!m.x3.empty()) x3_mv(m, x, 0, 1, y, 0);
    else
#endif
    if (m.f16) k::mv_f16(m.f16, m.N, m.K, x, y, g_s);
    else k::mv_blocks(m.type, m.raw, m.N, m.K, x, y, g_s);
    for (const k::MvConv* cv : {&c0, &c1})
        if (cv->n) k::conv4_res(y + cv->r0, cv->hist, cv->w, cv->dyn, cv->heads, 1, cv->n, cv->res, cv->y, g_s);
}

uint16_t* g_w16 = nullptr;   // a matrix's FP16 decode for the prompt path's GEMMs (the largest of a layer's)
size_t g_w16_n = 0;          // values it holds
// Y [T][N] = X [T][K] . W^T: one token straight over the blocks (x32), more through an FP16 decode and a GEMM (x16).
// A matrix larger than the decode buffer (the head: its few rows of logits) goes a token at a time over its blocks.
void matmul(const Mat& m, const float* x32, const uint16_t* x16, int T, float* Y, int ldy) {
    if (m.nseg) {
        for_segs(m, 0, m.N, [&](const Mat& part, int r) { matmul(part, x32, x16, T, Y + r, ldy); });
        return;
    }
#ifdef IK2_EXL3
    if (!m.x3.empty()) {   // (a segmented matrix: a few tokens - or the head - through x3_mv, more by FP16 decodes)
        if (T <= 4 || !g_w16 || (size_t) m.N * m.K > g_w16_n) {
            x3_mv(m, x32, m.K, T, Y, ldy);
            return;
        }
        for (const auto& sg : m.x3) {
            const uint16_t* w = sg.f16;
            if (!w) {
                ik2::exl3::reconstruct_rows(sg.m, g_w16, false, g_s);
                w = g_w16;
            }
            gemm16(w, sg.n, m.K, x16, T, Y + sg.r0, ldy);
        }
        return;
    }
#endif
    if (m.f16) {
        gemm16(m.f16, m.N, m.K, x16, T, Y, ldy);
        return;
    }
    if (m.K <= 8192 && (T == 1 || (size_t) m.N * m.K > g_w16_n)) {
        for (int t = 0; t < T; ++t) mv1(m, x32 + (size_t) t * m.K, Y + (size_t) t * ldy);
        return;
    }
    if (m.q8) k::decode_q8p_f16(m.q8, m.q8d, (size_t) m.N * m.K, g_w16, g_s);
    else k::decode_f16(m.type, m.raw, (size_t) m.N * m.K, g_w16, g_s);
    gemm16(g_w16, m.N, m.K, x16, T, Y, ldy);
}

#ifdef IK2_EXL3
// matmul of a segmented EXL3 matrix (FP16 decodes and a GEMM a segment, as matmul's) with each segment's rows written
// straight to its own buffer - dst: the buffers and their widths in the segments' order, one a segment - instead of
// the fused rows unpack_segments takes apart afterwards: the same GEMMs (shapes, inputs), the same bits.  False: not
// such a matrix or call (the caller then takes matmul + unpack_segments).
bool matmul_x3_split(const Mat& m, const uint16_t* x16, int T, const std::initializer_list<std::pair<float*, int>>& dst) {
    if (m.nseg || m.x3.empty() || T <= 4 || !g_w16 || (size_t) m.N * m.K > g_w16_n || m.x3.size() != dst.size())
        return false;
    int r = 0;
    auto it = dst.begin();
    for (const auto& sg : m.x3) {
        if (sg.r0 != r || sg.n != it->second) return false;
        r += sg.n, ++it;
    }
    it = dst.begin();
    for (const auto& sg : m.x3) {
        const uint16_t* w = sg.f16;
        if (!w) {
            ik2::exl3::reconstruct_rows(sg.m, g_w16, false, g_s);
            w = g_w16;
        }
        gemm16(w, sg.n, m.K, x16, T, it->first, it->second);
        ++it;
    }
    return true;
}
#endif

std::vector<float> host_f32(const Shards& S, const std::string& n, size_t expect) {
    const auto* t = S.info(n);
    if (!t) die("no tensor " + n);
    if (t->elements() != expect) die(n + ": " + std::to_string(t->elements()) + " values, expected " + std::to_string(expect));
    std::vector<float> v(expect);
    const uint8_t* p = S.data(n);
    if (t->type == 0) {
        std::memcpy(v.data(), p, expect * 4);
    } else if (t->type == 30) {
        for (size_t i = 0; i < expect; ++i) v[i] = bf16_to_f32((uint16_t) (p[2 * i] | (p[2 * i + 1] << 8)));
    } else if (t->type == 1) {   // (F16: an EXL3 pack's)
        for (size_t i = 0; i < expect; ++i) {
            const uint16_t hb = (uint16_t) (p[2 * i] | (p[2 * i + 1] << 8));
            const uint32_t sgn = (uint32_t) (hb & 0x8000) << 16, ex = (hb >> 10) & 0x1f, mn = hb & 0x3ff;
            uint32_t u;
            if (ex == 0 && mn == 0) u = sgn;
            else if (ex == 0) {   // (a subnormal: normalized)
                int e = -1;
                uint32_t m2 = mn;
                do { m2 <<= 1, ++e; } while (!(m2 & 0x400));
                u = sgn | ((uint32_t) (127 - 15 - e) << 23) | ((m2 & 0x3ff) << 13);
            } else if (ex == 31) u = sgn | 0x7f800000u | (mn << 13);
            else u = sgn | ((ex + 112) << 23) | (mn << 13);
            std::memcpy(&v[i], &u, 4);
        }
    } else if (k::block_values((int) t->type)) {
        k::decode_host((int) t->type, p, expect, v.data());
    } else {
        die(n + ": type " + t->type_name());
    }
    return v;
}
float* dev_f32(const std::vector<float>& v) {
    float* p = dalloc<float>(v.size());
    CU(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
}
uint16_t* dev_f16(const std::vector<float>& v) {
    const size_t nb = v.size() * 4;
    ensure_stage(nb);
    CU(cudaMemcpy(g_stage, v.data(), nb, cudaMemcpyHostToDevice));
    uint16_t* p = dalloc<uint16_t>(v.size());
    k::to_f16((const float*) g_stage, v.size(), p, g_s);
    CU(cudaStreamSynchronize(g_s));
    return p;
}
float* load_f32(const Shards& S, const std::string& n, size_t expect) { return dev_f32(host_f32(S, n, expect)); }
uint16_t* load_f16(const Shards& S, const std::string& n, size_t expect) { return dev_f16(host_f32(S, n, expect)); }

// ---- loading the experts into pinned host memory: pread from the files, several at once

struct Pinned {
    struct Block {
        void* ptr = nullptr;
        size_t bytes = 0;
        bool mapped = false;
        bool registered = false;
    };
    std::vector<Block> blocks;
    std::vector<std::pair<void*, size_t>> runs;   // (the offload path's pinned runs inside blocks not registered whole)
    std::vector<void*> own;   // (Windows, pinned in pieces: an expert across two pieces' edge, pinned as a copy of its own)
    ~Pinned() {
        for (const auto& r : runs) cudaHostUnregister(r.first);
        for (void* p : own) cudaFreeHost(p);
        for (const auto& b : blocks) {
            if (b.mapped) {
                if (b.registered) cudaHostUnregister(b.ptr);
#ifdef _WIN32
                VirtualFree(b.ptr, 0, MEM_RELEASE);   // (the offload path's reserved blocks)
#else
                ::munmap(b.ptr, b.bytes);
#endif
            } else if (b.ptr) {
                cudaFreeHost(b.ptr);
            }
        }
    }
};

void read_into_strided(const std::string& path, uint64_t off, int n_exp, size_t exp_bytes, size_t dst_stride,
                       uint8_t* dst) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open " + path);
    const size_t chunk = 64ull << 20;
    for (int e = 0; e < n_exp; ++e) {
        size_t done = 0;
        uint8_t* ep = dst + (size_t) e * dst_stride;
        const uint64_t eoff = off + (uint64_t) e * exp_bytes;
        while (done < exp_bytes) {
            const ssize_t r = ::pread(fd, ep + done, std::min(chunk, exp_bytes - done), (off_t) (eoff + done));
            if (r <= 0) die("read failed: " + path);
            done += (size_t) r;
        }
    }
    posix_fadvise(fd, (off_t) off, (off_t) ((uint64_t) n_exp * exp_bytes), POSIX_FADV_DONTNEED);
    ::close(fd);
}

#ifndef _WIN32
// can anonymous mappings be pinned (cudaHostRegister)?  A 2 MiB probe
bool host_register_works() {
    const size_t probe_bytes = 2ULL << 20;
    void* mp = ::mmap(nullptr, probe_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mp == MAP_FAILED) return false;
    *((volatile uint8_t*) mp) = 0;
    bool ok = cudaHostRegister(mp, probe_bytes, cudaHostRegisterPortable) == cudaSuccess;
    if (ok) CU(cudaHostUnregister(mp));
    else cudaGetLastError();
    ::munmap(mp, probe_bytes);
    return ok;
}
#endif

// ---- the expert cache in VRAM: per-size-class pools, O(1) S3-FIFO with ghost history

// GPU d's half of role r (0 gate, 1 up, 2 down) of an expert: offset in the role's part, bytes (IK2_TP)
inline void tp_part(const Layer& Ly, int d, int r, size_t& off, size_t& bytes) {
    const size_t rows = r < 2 ? (size_t) g_tp_F : (size_t) g_tp_C, rb = Ly.eb[r] / rows, half = rows / 2;
    off = (size_t) d * half * rb, bytes = half * rb;
}
inline size_t tp_bytes(const Layer& Ly, int d) {
    size_t o, b, t = 0;
    for (int r = 0; r < 3; ++r) tp_part(Ly, d, r, o, b), t += b;
    return t;
}
inline uintptr_t hot_page() {   // (the host's page: IK2_HOT's own pinned copies are whole pages)
#ifdef _WIN32
    return 4096;
#else
    static const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    return pg;
#endif
}
struct ExpertCache {
    static constexpr uint8_t kMaxFreq = 7;
    struct Pool {
        size_t slot_bytes = 0;
        int n_slots = 0, prob_cap = 0, n_layers = 0;
        int n_active = 0;               // slots in use as cache; [n_active, n_slots) lent out (lend)
        uint8_t* data = nullptr;        // the slots [0, first) - all of them where the pool is one allocation
        // (a pool larger than the GPU gives in one allocation - an Arc A-series card on native Linux, 4 GiB: its
        //  slots [first + i * per, + per) in more[i], every piece whole slots; the pieces after the first are full,
        //  so the slots a lend takes from the end lie in one)
        int first = 0, per = 0;
        std::vector<uint8_t*> more;
        uint8_t* at(int s) const {
            if (s < first) return data + (size_t) s * slot_bytes;
            const int r = s - first;
            return more[(size_t) (r / per)] + (size_t) (r % per) * slot_bytes;
        }
        // the slots from the end that lie in one allocation with the last active one (all of them: one allocation)
        int lend_room() const { return more.empty() || n_active <= first ? n_active : (n_active - first - 1) % per + 1; }
        std::vector<int> owner;         // slot -> expert idx (l * E + e), -1 if free
        std::vector<uint64_t> used;     // slot -> last tick
        std::vector<uint64_t> sseq;     // slot -> lazy batch seq (0: none)
        std::vector<uint8_t> qid;       // 0=free, 1=prob, 2=main
        std::vector<uint8_t> freq;      // saturating access counter [0..kMaxFreq]
        std::vector<int> prev, next;
        int prob_head = -1, prob_tail = -1, prob_sz = 0;
        int main_head = -1, main_tail = -1, main_sz = 0;
        int free_head = -1;
        uint64_t ghost_seq = 1;
    };

    int n_layers = 0, E = 0;
    std::vector<Pool> pools;
    std::vector<int> layer_pool;       // layer l -> pool index (-1 if on another GPU)
    std::vector<int> loc;              // l * E + e -> slot in pools[layer_pool[l]], or -1
    std::vector<uint64_t> ghost_at;    // l * E + e -> ghost_seq when evicted in decode (0: none)
    int last_handle = -1;
    bool scan = false;   // a long prefill's pass (evict_scan; IK2_SCAN=0: off)
    // the offload path's tier (set before init): the pools are only what the profile is worth a byte - no minimum
    // of a layer's experts (prompts take their misses through the staging ring, run_prefill_moe), none merged
    bool tier_only = false;
    bool cache_min = false;   // (tier_only's pools planned with the cache path's least all the same - #1378)
    int tp = -1;         // IK2_TP: this GPU's half of every expert (its index), not whole experts
    uint64_t tick = 0, hits = 0, misses = 0, bytes_up = 0;
    double t_up = 0;

    static void push_back(Pool& P, int q, int s) {
        P.qid[s] = (uint8_t) q;
        P.prev[s] = -1;
        P.next[s] = -1;
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        if (tl < 0) hd = tl = s;
        else P.next[tl] = s, P.prev[s] = tl, tl = s;
        ++sz;
    }
    static int pop_front(Pool& P, int q) {
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        const int s = hd;
        if (s < 0) return -1;
        hd = P.next[s];
        if (hd >= 0) P.prev[hd] = -1;
        else tl = -1;
        P.prev[s] = P.next[s] = -1;
        P.qid[s] = 0;
        --sz;
        return s;
    }
    static int evict_from_prob(Pool& P, uint64_t t, bool& saw_busy_lazy) {
        const int n = P.prob_sz;
        for (int i = 0; i < n; ++i) {
            const int s = pop_front(P, 1);
            if (P.used[s] >= t) {
                push_back(P, 1, s);
                continue;
            }
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) {
                    saw_busy_lazy = true;
                    push_back(P, 1, s);
                    continue;
                }
            }
            if (P.freq[s] > 0) {
                P.freq[s] = std::min<uint8_t>(P.freq[s] - 1, 1);
                push_back(P, 2, s);
                continue;
            }
            return s;
        }
        return -1;
    }
    static int evict_from_main(Pool& P, uint64_t t, bool& saw_busy_lazy) {
        int pinned_run = 0;
        while (P.main_sz > 0 && pinned_run < P.main_sz) {
            const int s = pop_front(P, 2);
            if (P.used[s] >= t) {
                ++pinned_run;
                push_back(P, 2, s);
                continue;
            }
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) {
                    saw_busy_lazy = true;
                    ++pinned_run;
                    push_back(P, 2, s);
                    continue;
                }
            }
            pinned_run = 0;
            if (P.freq[s] > 0) {
                --P.freq[s];
                push_back(P, 2, s);
                continue;
            }
            return s;
        }
        return -1;
    }
    // A pass that streams nearly every expert of every layer in order (a long prefill), once the cache is full:
    // the victim is the most recently taken probation slot that is free to go (in practice an expert of the layer
    // just computed), not the oldest. Under the usual order such a pass, larger than the cache, evicts the experts of
    // the layers it is about to reach, and the next pass finds none of them (32k after other prompts: 9% hits);
    // like this, the streamed experts take turns in a few slots and the rest of the cache stays for the next pass.
    static int evict_scan(Pool& P, uint64_t t) {
        for (int s = P.prob_tail; s >= 0; s = P.prev[s]) {
            if (P.used[s] >= t) continue;
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) continue;
            }
            unlink(P, s);
            return s;
        }
        return -1;
    }
    static int alloc_slot(Pool& P, uint64_t t, bool scan = false) {
        if (P.free_head >= 0) {
            const int s = P.free_head;
            P.free_head = P.next[s];
            P.next[s] = P.prev[s] = -1;
            return s;
        }
        if (scan) {
            const int s = evict_scan(P, t);
            if (s >= 0) return s;
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool saw_busy_lazy = false;
            int s = -1;
            if (P.prob_sz > P.prob_cap || P.main_sz == 0) {
                s = evict_from_prob(P, t, saw_busy_lazy);
                if (s < 0) s = evict_from_main(P, t, saw_busy_lazy);
            } else {
                s = evict_from_main(P, t, saw_busy_lazy);
                if (s < 0) {
                    const int prev_main = P.main_sz;
                    s = evict_from_prob(P, t, saw_busy_lazy);
                    if (s < 0 && P.main_sz > prev_main) s = evict_from_main(P, t, saw_busy_lazy);
                }
            }
            if (s >= 0) return s;
            if (attempt == 0 && saw_busy_lazy) {
                CU(cudaStreamSynchronize(g_cs));
                g_seq_done = g_seq_next - 1;
                continue;
            }
            break;
        }
        die("expert cache: no slot free");
    }

    // order (the offload path's tier, given): the experts' keys in the order the pools take them (ik2_tier.hpp's
    // layer_order) instead of by picks a byte; alloc false: the pools only sized (what v1.1.82's tier would hold)
    void init(const std::vector<Layer>& L, int dev, int n_layers_in, int E_in, size_t budget,
              const std::vector<double>* value = nullptr, const std::vector<int>* order = nullptr,
              bool alloc = true) {
        n_layers = n_layers_in;
        E = E_in;
        layer_pool.assign(n_layers, -1);
        loc.assign((size_t) n_layers * E, -1);
        ghost_at.assign((size_t) n_layers * E, 0);
        struct Group {
            size_t sb;
            std::vector<int> layers;
        };
        std::map<size_t, std::vector<int>> by_sb;
        for (int l = 0; l < n_layers; ++l) {
            if (dev >= 0 && L[l].dev != dev) continue;   // (dev -1: every layer, an expert-parallel GPU)
            const size_t eb = tp >= 0 ? tp_bytes(L[l], tp) : L[l].eb[0] + L[l].eb[1] + L[l].eb[2];
            const size_t sb = (eb + 255) / 256 * 256;
            by_sb[sb].push_back(l);
        }
        std::vector<Group> grps;
        for (auto& kv : by_sb) grps.push_back({kv.first, std::move(kv.second)});
        auto min_req_bytes = [&]() {
            size_t s = 0;
            for (const auto& g : grps) s += (size_t) std::min(E, (int) g.layers.size() * E) * g.sb;
            return s;
        };
        const bool no_min = tier_only && !cache_min;   // (the offload path's tier: no least a pool)
        while (grps.size() > 1 && ((!no_min && min_req_bytes() > budget) || grps.size() > 4)) {
            size_t best_waste = SIZE_MAX;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < grps.size(); ++i) {
                const size_t w = grps[i].layers.size() * (grps[i + 1].sb - grps[i].sb);
                if (w < best_waste) best_waste = w, best_i = i;
            }
            grps[best_i + 1].layers.insert(grps[best_i + 1].layers.end(), grps[best_i].layers.begin(),
                                           grps[best_i].layers.end());
            grps.erase(grps.begin() + (ptrdiff_t) best_i);
        }
        const size_t hard_min = no_min ? 0 : min_req_bytes();
        if (hard_min > budget)
            die("--cache-gb too small: need at least " + std::to_string((hard_min + (1 << 20) - 1) >> 20) + " MiB");
        size_t soft_min = 0;
        for (const auto& g : grps) soft_min += (size_t) std::min(E + 16, (int) g.layers.size() * E) * g.sb;
        const int min_base = no_min ? 0 : soft_min <= budget ? E + 16 : E;

        pools.resize(grps.size());
        std::vector<int> pmin(grps.size()), pmax(grps.size());
        for (size_t p = 0; p < grps.size(); ++p) {
            pools[p].slot_bytes = grps[p].sb;
            pools[p].n_layers = (int) grps[p].layers.size();
            for (int l : grps[p].layers) layer_pool[l] = (int) p;
            pmax[p] = pools[p].n_layers * E;
            pmin[p] = std::min(min_base, pmax[p]);
        }
#ifdef MAYA_USE_SYCL
        // (Intel, opt-in: IK2_TIER_POOL_MIN "a:b" - the least tier slots of each slot size, the smallest size first.
        //  The tier's order is whole layers by their visits a byte, so Mini's 4 layers of experts twice the others'
        //  get no slot and live on the staging alone.  "0:32" on a 12 GB card - a token's picks of those layers, for
        //  60 of the small slots: decode +2% after a short prompt, +1% after 2 K, the same after 8 K tokens, the
        //  same tokens, but the prompt 0.3% slower at 2 K and 8 K, so it is no default; 64 the same, 128 worse.)
        if (const char* pe = getenv("IK2_TIER_POOL_MIN"))
            for (size_t p = 0; p < grps.size() && pe && *pe; ++p) {
                pmin[p] = std::clamp(std::atoi(pe), 0, pmax[p]);
                pe = std::strchr(pe, ':');
                if (pe) ++pe;
            }
#endif
        auto used_for = [&](double spl) {
            size_t u = 0;
            for (size_t p = 0; p < pools.size(); ++p) {
                const int ns = std::clamp((int) std::floor(pools[p].n_layers * spl), pmin[p], pmax[p]);
                u += (size_t) ns * pools[p].slot_bytes;
            }
            return u;
        };
        double lo = 0.0, hi = (double) E;
        for (int it = 0; it < 60; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (used_for(mid) <= budget) lo = mid;
            else hi = mid;
        }
        size_t used = 0;
        for (size_t p = 0; p < pools.size(); ++p) {
            pools[p].n_slots = std::clamp((int) std::floor(pools[p].n_layers * lo), pmin[p], pmax[p]);
            used += (size_t) pools[p].n_slots * pools[p].slot_bytes;
        }
        if (value && value->size() == (size_t) n_layers * E && order && order->size() == (size_t) n_layers * E) {
            std::vector<size_t> psb(pools.size());
            std::vector<int> ns;
            for (size_t p = 0; p < pools.size(); ++p) psb[p] = pools[p].slot_bytes;
            const size_t left = ik2::tier::size_pools(*order, layer_pool, E, psb, pmin, pmax, budget, ns);
            for (size_t p = 0; p < pools.size(); ++p) pools[p].n_slots = ns[p];
            used = budget - left;
        } else if (value && value->size() == (size_t) n_layers * E) {
            // (the offload path's tier: the pools sized by what their experts are worth a byte - a profile's picks
            //  over the slot's bytes, the most first - each pool at least its minimum, the prompt path's)
            std::vector<std::pair<double, int>> ord;   // (picks a byte, pool)
            std::vector<std::vector<double>> by_pool(pools.size());
            for (int l = 0; l < n_layers; ++l)
                if (layer_pool[l] >= 0)
                    for (int e = 0; e < E; ++e) by_pool[layer_pool[l]].push_back((*value)[(size_t) l * E + e]);
            size_t left = budget;
            for (size_t p = 0; p < pools.size(); ++p) {
                std::sort(by_pool[p].begin(), by_pool[p].end(), std::greater<double>());
                pools[p].n_slots = pmin[p];
                left -= std::min(left, (size_t) pmin[p] * pools[p].slot_bytes);
                for (size_t i = (size_t) pmin[p]; i < by_pool[p].size(); ++i)
                    ord.push_back({by_pool[p][i] / (double) pools[p].slot_bytes, (int) p});
            }
            std::stable_sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& o : ord) {
                Pool& P = pools[(size_t) o.second];
                if (P.n_slots < pmax[(size_t) o.second] && P.slot_bytes <= left) ++P.n_slots, left -= P.slot_bytes;
            }
            used = budget - left;
        }
        size_t rem = budget - used;
        bool grew = true;
        while (grew) {
            grew = false;
            for (size_t p = 0; p < pools.size(); ++p) {
                if (pools[p].n_slots < pmax[p] && pools[p].slot_bytes <= rem) {
                    ++pools[p].n_slots;
                    rem -= pools[p].slot_bytes;
                    grew = true;
                }
            }
        }
        for (size_t p = 0; p < pools.size(); ++p) {
            Pool& P = pools[p];
            P.prob_cap = std::max(1, P.n_slots / 5);
            P.n_active = P.n_slots;
            if (!alloc) continue;
            P.first = P.n_slots;
#ifdef MAYA_USE_SYCL
            // (Intel: a pool the driver refuses in one allocation, larger than the most it gives in one - an Arc
            //  A-series card on native Linux gives 4 GiB, a 16 GB card's first pool is ~8 GiB - in pieces of whole
            //  slots below that; a slot's address is its piece's, the kernels read the same bytes)
            const size_t pb = (size_t) P.n_slots * P.slot_bytes, cap = maya::sycl_compat::max_alloc();
            uint8_t* whole = nullptr;
            if (pb <= cap || cudaMalloc(&whole, pb) == cudaSuccess) {
                P.data = whole ? whole : dalloc<uint8_t>(pb);
            } else {
                P.per = (int) (cap / P.slot_bytes);
                if (P.per < 1) die("an expert's slot is larger than this GPU's largest allocation");
                P.first = P.n_slots % P.per;
                for (int s = P.first; s < P.n_slots; s += P.per) P.more.push_back(dalloc<uint8_t>((size_t) P.per * P.slot_bytes));
                if (P.first) P.data = dalloc<uint8_t>((size_t) P.first * P.slot_bytes);
                std::printf("VRAM tier: pool %zu (%.2f GiB) in %zu allocations of at most %.2f GiB (the most this GPU "
                            "gives in one)\n", p, pb / 1073741824.0, P.more.size() + (P.first ? 1 : 0),
                            (double) P.per * P.slot_bytes / 1073741824.0);
            }
#else
            P.data = dalloc<uint8_t>((size_t) P.n_slots * P.slot_bytes);
#endif
            P.owner.assign(P.n_slots, -1);
            P.used.assign(P.n_slots, 0);
            P.sseq.assign(P.n_slots, 0);
            P.qid.assign(P.n_slots, 0);
            P.freq.assign(P.n_slots, 0);
            P.prev.assign(P.n_slots, -1);
            P.next.assign(P.n_slots, -1);
            for (int s = 0; s < P.n_slots - 1; ++s) P.next[s] = s + 1;
            P.free_head = P.n_slots > 0 ? 0 : -1;
            P.n_active = P.n_slots;
        }
    }
    int total_slots() const {
        int s = 0;
        for (const auto& P : pools) s += P.n_slots;
        return s;
    }
    size_t total_bytes() const {
        size_t b = 0;
        for (const auto& P : pools) b += (size_t) P.n_slots * P.slot_bytes;
        return b;
    }
    uint64_t& slot_sseq(int handle) { return pools[handle >> 20].sseq[handle & 0xfffff]; }
    // the slot of expert e of layer l, its blocks copied in if missing; pinned for this tick (not evicted in it)
    // st: the stream the copy is queued on; *missed (given): whether it was copied in now
    // copy false: the slot is taken but its blocks are the caller's to copy in (copy_in)
    uint8_t* get(const Layer& Ly, int l, int e, uint64_t t, cudaStream_t st = nullptr, bool* missed = nullptr,
                 bool copy = true, bool is_prefill = false) {
        if (!st) st = g_s;
        if (missed) *missed = false;
        const int idx = l * E + e;
        const int p = layer_pool[l];
        Pool& P = pools[p];
        if (loc[idx] >= 0) {
            const int s = loc[idx];
            ++hits;
            P.used[s] = t;
            if (P.freq[s] < kMaxFreq) ++P.freq[s];
            last_handle = (p << 20) | s;
            return P.at(s);
        }
        ++misses;
        if (missed) *missed = true;
        const int best = alloc_slot(P, t, scan);
        if (P.owner[best] >= 0) {
            const int old_idx = P.owner[best];
            loc[old_idx] = -1;
            if (!is_prefill) ghost_at[old_idx] = P.ghost_seq;
        }
        if (!is_prefill) ++P.ghost_seq;
        const bool is_ghost = !is_prefill && ghost_at[idx] != 0 && (P.ghost_seq - ghost_at[idx]) <= (uint64_t) P.n_slots;
        P.owner[best] = idx;
        P.used[best] = t;
        P.sseq[best] = 0;
        P.freq[best] = is_ghost ? 1 : 0;
        push_back(P, is_ghost ? 2 : 1, best);
        loc[idx] = best;
        last_handle = (p << 20) | best;
        uint8_t* dst = P.at(best);
        if (copy) copy_in(Ly, e, dst, st);
        return dst;
    }
    static void unlink(Pool& P, int s) {
        const int q = P.qid[s];
        if (!q) return;
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        if (P.prev[s] >= 0) P.next[P.prev[s]] = P.next[s];
        else hd = P.next[s];
        if (P.next[s] >= 0) P.prev[P.next[s]] = P.prev[s];
        else tl = P.prev[s];
        P.prev[s] = P.next[s] = -1;
        P.qid[s] = 0;
        --sz;
    }
    static void rebuild_free(Pool& P) {
        P.free_head = -1;
        for (int s = P.n_active - 1; s >= 0; --s)
            if (P.owner[s] < 0 && P.qid[s] == 0) P.next[s] = P.free_head, P.prev[s] = -1, P.free_head = s;
    }
    // Lends the last k cache slots of pool p as one block of scratch (the experts in them are dropped), for a long
    // prefill whose passes stream the experts anyway; give_back() makes them cache slots again. Nothing may be in
    // flight on those slots (the caller synchronizes first).
    uint8_t* lend(int p, int k) {
        Pool& P = pools[p];
        if (k <= 0 || k > P.lend_room()) return nullptr;   // (one block: within one allocation of the pool)
        const int s0 = P.n_active - k;
        for (int s = s0; s < P.n_active; ++s) {
            unlink(P, s);
            if (P.owner[s] >= 0) loc[P.owner[s]] = -1, P.owner[s] = -1;
            P.used[s] = 0, P.sseq[s] = 0, P.freq[s] = 0;
        }
        P.n_active = s0;
        rebuild_free(P);
        return P.at(s0);
    }
    void give_back(int p) {
        Pool& P = pools[p];
        P.n_active = P.n_slots;
        rebuild_free(P);
    }
    bool has(int l, int e) const { return loc[l * E + e] >= 0; }
    void copy_in(const Layer& Ly, int e, uint8_t* dst, cudaStream_t st) {
        if (!Ly.nopin.empty() && Ly.nopin[e]) {   // (not in host memory: from the files' mapping, in the slot's order)
            size_t off = 0;
            for (int r = 0; r < 3; ++r) {
                CU(cudaMemcpyAsync(dst + off, Ly.fh[r] + (size_t) e * Ly.fstride[r], Ly.eb[r], cudaMemcpyHostToDevice, st));
                off += Ly.eb[r], bytes_up += Ly.eb[r];
            }
            return;
        }
        if (tp >= 0) {   // (gate's half, up's half, down's half, packed)
            size_t off = 0;
            for (int r = 0; r < 3; ++r) {
                size_t o, b;
                tp_part(Ly, tp, r, o, b);
                CU(cudaMemcpyAsync(dst + off, Ly.host[r] + (size_t) e * Ly.stride[r] + o, b, cudaMemcpyHostToDevice, st));
                off += b, bytes_up += b;
            }
            return;
        }
        if (Ly.host_contig && ((!Ly.hotpin.empty() && Ly.hotpin[e]) || (!Ly.pin_edge.empty() && Ly.pin_edge[e]))) {
            // (IK2_HOT's copy, or one across a pinned piece's edge: split at its end pages, each
            const uint8_t* s0 = Ly.host[0] + (size_t) e * Ly.slot_bytes;  //  maybe a neighbour's pinned run's)
            const uintptr_t pm = hot_page() - 1;
            const uint8_t *s1 = s0 + Ly.slot_bytes, *a = (const uint8_t*) (((uintptr_t) s0 + pm) & ~pm),
                          *b = (const uint8_t*) ((uintptr_t) s1 & ~pm);
            if (a > b) a = b = s1;
            if (a > s0) CU(cudaMemcpyAsync(dst, s0, (size_t) (a - s0), cudaMemcpyHostToDevice, st));
            if (b > a) CU(cudaMemcpyAsync(dst + (a - s0), a, (size_t) (b - a), cudaMemcpyHostToDevice, st));
            if (s1 > b) CU(cudaMemcpyAsync(dst + (b - s0), b, (size_t) (s1 - b), cudaMemcpyHostToDevice, st));
            bytes_up += Ly.slot_bytes;
            return;
        }
        if (Ly.host_contig) {
            CU(cudaMemcpyAsync(dst, Ly.host[0] + (size_t) e * Ly.slot_bytes, Ly.slot_bytes, cudaMemcpyHostToDevice, st));
            bytes_up += Ly.slot_bytes;
            return;
        }
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            CU(cudaMemcpyAsync(dst + off, Ly.host[r] + (size_t) e * Ly.stride[r], Ly.eb[r], cudaMemcpyHostToDevice, st));
            off += Ly.eb[r];
            bytes_up += Ly.eb[r];
        }
    }
};

// ---- the forward

struct Work {
    static constexpr int kPackRing = 4;
    static constexpr int kMissBatch = 24;
    int Tm, ctx, nk_max, T_sup = 0;
    size_t blk_ld = 0, lg_cap = 0;
    float *h, *res, *r, *a, *tmp, *xq, *xk, *xv, *q, *kk, *vv, *rr, *gate, *sink, *dyn, *kconv, *vconv, *o, *lg;
    float *qkv;         // fused projection staging (aliases gu32)
    float *blocks;      // [n_blk][blk_ld][C]
    uint16_t *x16, *xk16, *xv16, *xq16_sup = nullptr;
    uint16_t *kv_k16 = nullptr, *kv_v16 = nullptr;
    int kv_tmp_cap = 0;
    int* pos;
    float* rlog;
    int* route_d;       // contiguous [S] top (int) followed by [S] weights (float)
    // the experts
    uint16_t *ex16, *w16, *h16;
    float *gu32, *y32, *sg, *su, *wt;
    const uint8_t** x3plan = nullptr;   // (an EXL3 pack: a window's / prompt's picks' slots, [S])
    float* x3part = nullptr;            // (... win_experts' h, [S][F])
    unsigned long long* x3grp = nullptr;   // (... its groups: blobs [64], starts [65], entries [64], count - exl3_groups)
    int* x3bnd = nullptr;                  // (... a prompt's experts' row starts [E + 1], for the set kernels)
    unsigned long long* x3eptr = nullptr;  // (... a visit's experts' slots [E], the grouped set kernels')
    unsigned long long* x3eptr_h[2] = {nullptr, nullptr};
    int* x3bnd_h[2] = {nullptr, nullptr};  // (pinned, by layer parity)
    int *gidx, *inv;
    const uint8_t** blob;
    int* tok;
    uint8_t *pack_h[kPackRing] = {}, *pack_d[kPackRing] = {};   // ring-buffered token path tables
    uint16_t* tp_h = nullptr;   // IK2_TP: the whole h, [S][F] FP16 (each GPU fills its half, then the other's)
    uint8_t* tp_pk = nullptr;   // (the decode's tables of this layer on the device: canonical blobs at +1536)
    float *y_h[kPackRing] = {};                                 // ring-buffered CPU lane outputs [64][C]
    int pack_slot = 0;
    float *x_h = nullptr;                                       // CPU lane inputs [8][C], pinned
    float *emb_h = nullptr;                                     // pinned host staging
    int *pos_h = nullptr, *route_h = nullptr;
    int *gidx_h[2] = {}, *inv_h[2] = {};
    float *sg_h[2] = {}, *su_h[2] = {}, *wt_h[2] = {};
    int *argmax_d = nullptr, *argmax_h = nullptr;
    std::vector<cudaEvent_t> miss_ev;
    // prefill: the next layer's experts copied in while this one runs (prefetch_layer)
    // the prefetches in flight, a ring by layer: their batches' events, expert -> its batch
    // (-1: not prefetched), the layer each slot is for
    static constexpr int kPfRing = 4;
    std::vector<cudaEvent_t> pf_evs[kPfRing];
    std::vector<int> pf_bs[kPfRing];
    int pf_layers[kPfRing] = {-1, -1, -1, -1};
    std::vector<int> miss_pos;   // expert -> its index among this layer's misses (-1: not one)
    std::vector<uint32_t> use;   // [layer * E + e] how many tokens each expert ran in prefills so far
    std::vector<uint64_t> use_tot;   // [layer] their sum
    float* wtr = nullptr;        // [S] the routing weight of each expert-sorted row
    float* wtr_h[2] = {nullptr, nullptr};
    // prefill attention: the relative bias of up to kRelbRows queries x heads, [rows * H][extent] (IK2_RELB=0: off)
    static constexpr int kRelbRows = 512;
    float* relb = nullptr;
    int relb_ext = 0;
    uint16_t* lg16 = nullptr;   // the prefill attention's probabilities (FP16, lg_cap of them; aliases gu32)
    size_t gu32_bytes = 0;   // (gu32's size: a lent scratch only replaces it when it needs more)
    int T_host = 0;          // tokens the pinned host staging (pos_h, route_h, gidx_h, ..) holds
    std::vector<int> cnt, start, fill, hit_exps, miss_exps;
    std::vector<uint8_t*> slot_ptrs;
    std::vector<uint32_t> seen_stamp, gi_stamp;
    std::vector<char> seen_late;
    std::vector<int> gi_idx;
    uint32_t stamp = 0;
    float* logits;
    // A looped core's passes ([Tm][C] each): the stream the core was first given; the bank of the pass before (the
    // blocks it added after its first, then its final stream); a layer's four messages (q's, k's, v's, the MoE's);
    // its three attention inputs before the messages.
    float *lp_pre = nullptr, *lp_bank = nullptr, *lp_msg = nullptr, *lp_in = nullptr;
    float* lp_msg_all = nullptr;   // a token's messages of a pass, every core layer's ([n_core][4][C]): one launch a pass
    float* lp_g = nullptr;   // the message gates' scratch [3][Tm][2 rank + 2]
    float *lp_a = nullptr, *lp_f = nullptr;   // ... of a chunk's: [3][Tm][rank] and [2][Tm][C]
    float* logits_h = nullptr;   // the resident token path's logits, pinned [n_vocab]
    int *cand_d = nullptr, *cand_h = nullptr, *cand_part = nullptr;   // ... its candidates (k::cand_topk's out), scratch
    // a short prompt's experts by groups, every expert in VRAM (forward): the tables, pinned and on the device -
    // [rg_groups] pointers | n [rg_groups] | tok, row [rg_groups][kGroupMax] | sg, su, wt, id [rg_slots]
    uint8_t *rg_h = nullptr, *rg_d = nullptr;
    int rg_slots = 0, rg_groups = 0;
    size_t rg_bytes = 0;
};

// --serve: SIGUSR1 asks the request running to stop (its client went away) at its next token or prompt chunk
volatile std::sig_atomic_t g_cancel = 0;
bool g_apu = false;   // (AMD: an APU whose memory is the RAM - Strix / Gorgon Halo; set at the plan, AMD only)
// IK2_VRAM_GB on an AMD APU (tests): its memory is the RAM, so a ballast would take the RAM the offload path pins -
// instead every free figure the engine reads is capped: the emulated card less what the engine took since the start
size_t g_emu_cap = 0, g_emu_free0 = 0;
cudaError_t mem_info(size_t* fr, size_t* tot) {
    const cudaError_t e = cudaMemGetInfo(fr, tot);
    if (e == cudaSuccess && g_emu_cap) {
        const size_t used = g_emu_free0 > *fr ? g_emu_free0 - *fr : 0;
        *fr = std::min(*fr, g_emu_cap > used ? g_emu_cap - used : (size_t) 0);
        *tot = g_emu_cap;
    }
    return e;
}
// IK2_MEM_LOG (Intel, tests): the VRAM left free at a step of the load
void mem_log(const char* what) {
#ifdef MAYA_USE_SYCL
    size_t f = 0, t = 0;
    if (getenv("IK2_MEM_LOG") && mem_info(&f, &t) == cudaSuccess)
        std::printf("mem: %s: %.3f GiB free\n", what, f / 1073741824.0);
#else
    (void) what;
#endif
}
// IK2_STATS=1: per request, how many tokens the prefill's experts each ran ([0] 1, [1] 2, [2] 3-7, [3] 8+)
uint64_t g_cnt_hist[4] = {0, 0, 0, 0};
// IK2_STATS: a request's experts by where they came from: used and already cached / used and prefetched for this
// pass / used and copied after the routing / prefetched and not used
uint64_t g_src_hist[4] = {0, 0, 0, 0};
extern "C" void on_usr1(int) { g_cancel = 1; }

// Speculative decoding: g_taps [8][g_taps_ld][C] gets the drafter's taps of every position a forward call runs (the
// stream at the start of layers 5, 11, .., 41, the final normed hidden); with g_rec each short conv's history and
// inputs are kept, so that a verify window's rejected part can be taken back (rollback()).
float* g_taps = nullptr;
int g_taps_ld = 0, g_final_tap = 7;   // (the final normed hidden: tap 7, a looped model's 3)
bool g_rec = false;

// The drafter on another GPU (IK2_DRAFT_GPU=N, the two-GPU split): the drafter's 1.45 GiB (weights, context rows) then
// do not come out of GPU 0's expert tier, and its prompt work (a projection of every prompt position's taps into its
// context caches) runs on the idle GPU while GPU 0 reads the next chunk.  Its own stream and cuBLAS handle; the taps
// of the committed positions, the anchor's hidden and the target's Q8 output head are copied over (the runtime's
// peer copies: direct over NVLink, else staged through the host).  The wrappers below are the drafter's whole
// interface for the callers: with no remote drafter they are the plain calls.
struct DraftRemote {
    int dev = -1;                      // the drafter's GPU (-1: the current GPU, as before)
    int C = 0;                         // the target's width
    int ntap = 8;                      // the taps the target keeps: g_final_tap + 1 (4 for the looped model)
    cudaStream_t s = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t ev_src = nullptr;      // on GPU 0: the taps / the anchor are ready (recorded on g_s)
    cudaEvent_t ev_cp = nullptr;       // on dev: the copies have read GPU 0's taps (GPU 0's stream waits for it)
    float* taps = nullptr;             // [ntap][ld][C] F32, the committed rows
    int ld = 0;
    float* anchor = nullptr;           // [C] F32
    int8_t* q8 = nullptr;              // the target's output head, planar Q8_0 (propose reads it)
    uint16_t* q8d = nullptr;
    float* host = nullptr;             // pinned: the taps on their way (GPU 0 to host to dev)
    float* host_anchor = nullptr;      // pinned: the anchor's hidden on its way
    bool cp_valid = false;             // ev_cp has been recorded (a wait on one that has not is left out)
};
DraftRemote g_drem;
bool pf1_peer();   // (defined with the prompt experts on GPU 1: the first call decides, once the two-GPU split is up)
// (makes `d` the runtime's current device, and puts the one it replaced back - the raw runtime calls leave use_dev()'s
//  g_cur alone, so the device that was current is the one to return to)
struct DevScope {
    int prev = -1;
    bool sw = false;
    explicit DevScope(int d) {
        CU(cudaGetDevice(&prev));
        if (prev != d) {
            CU(cudaSetDevice(d));
            sw = true;
        }
    }
    ~DevScope() {
        if (sw) cudaSetDevice(prev);
    }
};
// (the target's taps, rows r0 .. r0 + m - 1 of every tap, to the drafter's GPU: through pinned host memory - GPU 0's stream
//  copies them down behind the forward that wrote them, the drafter's stream waits for that and copies them up.  The
//  runtime's peer copy is not used: between two GPUs without peer access it faults in the driver, and the engine's own
//  hand-offs in this mode bounce through the host as well.  Before the copy down, g_s waits for the drafter to have read
//  the rows of the call before - the pinned and the remote buffers are then free)
void drafter_copy_taps(const float* taps, int ld, int r0, int m) {
    DraftRemote& R = g_drem;
    if (R.ld < ld) die("the remote drafter's tap buffer is smaller than the target's");
    const size_t bytes = (size_t) m * R.C * sizeof(float);
    if (R.cp_valid) CU(cudaStreamWaitEvent(g_s, R.ev_cp, 0));
    if (pf1_peer()) {   // (NVLink: the copies driven by GPU 0's stream - the source's: see pf1_run; the drafter's stream then waits for them)
        for (int t = 0; t < R.ntap; ++t) {
            const size_t off = ((size_t) t * ld + r0) * R.C;
            CU(cudaMemcpyPeerAsync(R.taps + off, R.dev, taps + off, 0, bytes, g_s));
        }
        CU(cudaEventRecord(R.ev_src, g_s));
        DevScope on(R.dev);
        CU(cudaStreamWaitEvent(R.s, R.ev_src, 0));
        return;
    }
    for (int t = 0; t < R.ntap; ++t) {
        const size_t off = ((size_t) t * ld + r0) * R.C;
        CU(cudaMemcpyAsync(R.host + off, taps + off, bytes, cudaMemcpyDeviceToHost, g_s));
    }
    CU(cudaEventRecord(R.ev_src, g_s));
    DevScope on(R.dev);
    CU(cudaStreamWaitEvent(R.s, R.ev_src, 0));
    for (int t = 0; t < R.ntap; ++t) {
        const size_t off = ((size_t) t * ld + r0) * R.C;
        CU(cudaMemcpyAsync(R.taps + off, R.host + off, bytes, cudaMemcpyHostToDevice, R.s));
    }
}
void drafter_write_context(ik2::draft::Drafter* d, const float* taps, int ld, int r0, int m, int pos0) {
    if (g_drem.dev < 0) return ik2::draft::write_context(d, taps, ld, r0, m, pos0);
    drafter_copy_taps(taps, ld, r0, m);
    DevScope on(g_drem.dev);
    ik2::draft::write_context(d, g_drem.taps, ld, r0, m, pos0);
    CU(cudaEventRecord(g_drem.ev_cp, g_drem.s));
    g_drem.cp_valid = true;   // (the rows are read: the next copy may overwrite them)
}
void drafter_set_f_rnn(ik2::draft::Drafter* d, const float* taps, int ld, int row) {
    if (g_drem.dev < 0) return ik2::draft::set_f_rnn(d, taps, ld, row);
    DevScope on(g_drem.dev);   // (the row is among the ones the paired write_context copied: the remote copy is read)
    ik2::draft::set_f_rnn(d, g_drem.taps, ld, row);
    CU(cudaEventRecord(g_drem.ev_cp, g_drem.s));
    g_drem.cp_valid = true;
}
// the drafter whose draft vocabulary takes the context's tokens (set_vocab_dyn), or null; note_ctx: tokens of the
// context (a prompt's, a step's anchor - the model's own pick; the drafts it took were in the vocabulary already)
ik2::draft::Drafter* g_dr_note = nullptr;
void note_ctx(const int* tok, int n) {
    if (!g_dr_note || n <= 0) return;
    if (g_drem.dev < 0) return ik2::draft::note_tokens(g_dr_note, tok, n);
    DevScope on(g_drem.dev);
    ik2::draft::note_tokens(g_dr_note, tok, n);
}
void drafter_propose(ik2::draft::Drafter* d, int anchor, const float* anchor_h, int P, const uint16_t* lm_f16, int n_rows,
                     int n_vocab, int* out, int proposals = ik2::draft::kBlock - 1, const ik2::draft::Noise* noise = nullptr,
                     float* conf = nullptr) {
    note_ctx(&anchor, 1);
    if (g_drem.dev < 0)
        return ik2::draft::propose(d, anchor, anchor_h, P, lm_f16, n_rows, n_vocab, out, proposals, noise, conf);
    if (conf)
        for (int j = 0; j < proposals; ++j) conf[j] = -1.0f;   // (a drafter on another GPU: none)
    if (pf1_peer()) {
        if (g_drem.cp_valid) CU(cudaStreamWaitEvent(g_s, g_drem.ev_cp, 0));   // (the drafter has finished with the anchor before)
        CU(cudaMemcpyPeerAsync(g_drem.anchor, g_drem.dev, anchor_h, 0, (size_t) g_drem.C * sizeof(float), g_s));
        CU(cudaEventRecord(g_drem.ev_src, g_s));
        DevScope on(g_drem.dev);
        CU(cudaStreamWaitEvent(g_drem.s, g_drem.ev_src, 0));
        ik2::draft::propose(d, anchor, g_drem.anchor, P, nullptr, n_rows, n_vocab, out, proposals, noise);
        CU(cudaEventRecord(g_drem.ev_cp, g_drem.s));
        g_drem.cp_valid = true;
        return;
    }
    CU(cudaMemcpyAsync(g_drem.host_anchor, anchor_h, (size_t) g_drem.C * sizeof(float), cudaMemcpyDeviceToHost, g_s));
    CU(cudaEventRecord(g_drem.ev_src, g_s));
    DevScope on(g_drem.dev);
    CU(cudaStreamWaitEvent(g_drem.s, g_drem.ev_src, 0));
    CU(cudaMemcpyAsync(g_drem.anchor, g_drem.host_anchor, (size_t) g_drem.C * sizeof(float), cudaMemcpyHostToDevice, g_drem.s));
    ik2::draft::propose(d, anchor, g_drem.anchor, P, nullptr, n_rows, n_vocab, out, proposals, noise);
}
// the drafter's tap a visit's stream (at its start) is, or -1
inline int draft_tap(const Config& c, int l, int vis) {
    if (c.n_pass == 1) return (l % 6 == 5 && l < c.n_layer - 1) ? l / 6 : -1;
    return vis == 5 ? 0 : vis == 23 ? 1 : vis == 41 ? 2 : -1;
}
void conv_rec(Layer& Ly, int which, const float* x, const float* hist, int T, int Cc) {
    if (!g_rec) return;
    CU(cudaMemcpyAsync(Ly.rec_old[which], hist, (size_t) 3 * Cc * 4, cudaMemcpyDeviceToDevice, g_s));
    CU(cudaMemcpyAsync(Ly.rec_x[which], x, (size_t) T * Cc * 4, cudaMemcpyDeviceToDevice, g_s));
}

// ---- refusal ablation (--ablate FILE, docs/SETTINGS.md "Refusal ablation per request"): a unit direction r [C]
// projected out of every residual write of every layer VISIT - the attention's (the short conv's output, before it
// joins the stream or starts a block) and the MoE's - y <- y - scale * r (r . y), so a looped core's three passes each
// project their own writes.  Per conversation (GEN ablate=0|1; a --parallel slot each): a conversation that does not
// ask runs the launches it always did.  The drafter only proposes, the main layers check every draft.
int g_slot_cur = 0;   // (--parallel: the conversation bound to the visits)
int g_cur = -1;       // (the GPU in use: use_dev)
namespace abl {
constexpr int kSlots = 16;
bool loaded = false;                 // a direction is loaded (INFO ablate=1)
bool on[kSlots] = {};                // per conversation slot: its forwards project it out
bool dflt = true;                    // --ablate-default (the server starts the engine with off)
float scale = 1.0f;
std::vector<float> dir;
std::vector<float*> dev;             // a copy on each GPU
std::string what;
std::string path;                    // --ablate FILE (empty: none)
int layer = 0;                       // --ablate-layer N (0: the file's only direction)
float want_scale = 0.0f;             // --ablate-scale F (0: the file's)
inline bool cur() { return loaded && on[g_slot_cur]; }
inline bool row(int slot) { return loaded && slot >= 0 && slot < kSlots && on[slot]; }
}  // namespace abl
inline const float* abl_r() { return abl::dev.empty() ? nullptr : abl::dev[(size_t) std::max(0, g_cur)]; }
// y [T][C] is a residual write (the conv's output, res not added): project it (or, in a fitting run, read it out and
// add res alone - the plain model's answer), then add res (null: none).  In place.
void abl_write(float* y, const float* res, int T, int C, bool ablating = true) {
    if (!ablating) {
        if (res != nullptr) k::project_res(y, abl_r(), 0.0f, res, T, C, g_s);
        return;
    }
    if (maya::ablcap::on()) {
        maya::ablcap::put(y, T, C, g_s);
        k::project_res(y, abl_r(), 0.0f, res, T, C, g_s);
        return;
    }
    k::project_res(y, abl_r(), abl::scale, res, T, C, g_s);
}
// the short conv with its residual (res null: none) into out [T][C]; ablating: the conv alone, projected, then the
// residual added (the fused kernel's sum split in two where the write must be seen)
void conv_write(const float* x, float* hist, const float* w, int T, int C, const float* res, float* out) {
    if (!abl::cur()) {
        k::conv4_res(x, hist, w, nullptr, 0, T, C, res, out, g_s);
        return;
    }
    k::conv4_res(x, hist, w, nullptr, 0, T, C, nullptr, out, g_s);
    abl_write(out, res, T, C);
}
// one token's MoE write: the combine and the conv after it (W.y32 -> W.h, the stream W.r added), `ablating` as above
void combine_write(const Work& W, const Layer& Ly, int K, int C, bool ablating) {
    k::moe_combine_conv(W.y32, W.inv, W.wt, K, C, Ly.h_mlp, Ly.sc_mlp, ablating ? nullptr : W.r, W.h, g_s);
    if (ablating) abl_write(W.h, W.r, 1, C);
}

#ifdef IK2_EXL3
// An EXL3 pack's routed experts of one token: plan[i] the slot (VRAM) of pick i (route_token's W.blob, the offload's
// staging for its misses), x the MoE's input (F32 [C]) -> each pick's down rows, unweighted, at y + i C (the rows
// combine_write / moe_combine_f32 weigh and add up, as experts_down writes them).  ik2_exl3's kernels, part mode: gate
// and up through Inkling 2's softcapped SwiGLU into their own scratch, then down.
void exl3_experts(const Layer& Ly, const Config& c, const uint8_t* const* plan, const float* x, float* y, cudaStream_t s) {
    ik2::exl3::MoeArgs a;
    a.plan_ptr = (const unsigned long long*) plan;
    a.lay = Ly.x3;
    a.k = c.K, a.n_embd = c.C, a.n_ff = c.F;
    a.gcap = c.gate_cap, a.ucap = c.up_cap;
    a.part = y;
    ik2::exl3::moe_gate_up(a, x, nullptr, s);
    ik2::exl3::moe_down(a, nullptr, nullptr, nullptr, s);
}
// role r (0 gate, 1 up, 2 down) of the expert whose slot is at sl: a k x n EXL3 matrix (y = x W, W [k][n])
ik2::exl3::Mat exl3_mat(const Layer& Ly, const uint8_t* sl, int r, int k, int n) {
    ik2::exl3::Mat m;
    m.suh = (const uint16_t*) (sl + Ly.x3.suh[r]);
    m.svh = (const uint16_t*) (sl + Ly.x3.svh[r]);
    m.trellis = (const uint32_t*) (sl + Ly.x3.trellis[r]);
    m.k = k, m.n = n, m.k2 = Ly.x3.k2[r], m.cb = Ly.x3.cb;
    return m;
}
// (a window's or a prompt's tokens through the one-token kernels: token t's picks' slots from the layer's table)
__global__ void exl3_plan_kernel(const int* top, int n, const uint8_t* const* tab, const uint8_t** plan) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) plan[i] = tab[top[i]];
}
// a window's groups (group_route's: blob / n / row [g][kGroupMax], groups past the last n = 0) as win_experts takes
// them: gptr [G], gstart [G + 1], gent (the entries t K + k), *ng = G - one warp, S <= 64: lane l the groups l and
// l + 32, their starts a warp scan of the counts (one thread walking them took ~12 us a visit).  A group whose blob is
// null or k::kHeldElsewhere (the split: another GPU's, its rows taken from there) is left out, the others kept in order.
// (top / tab / plan given: exl3_plan_kernel's plan[i] = tab[top[i]] for the S entries too - one launch for both)
__global__ void exl3_groups_kernel(const uint8_t* const* blob, const int* n, const int* row, int S, int gmax,
                                   unsigned long long* gptr, int* gstart, int* gent, int* ng, const int* top = nullptr,
                                   const uint8_t* const* tab = nullptr, const uint8_t** plan = nullptr) {
    const int lane = threadIdx.x;
    if (blockIdx.x != 0 || lane >= 32) return;
    if (plan != nullptr)
        for (int i = lane; i < S; i += 32) plan[i] = tab[top[i]];
    const int g0 = lane, g1 = lane + 32;
    const int m0 = g0 < S ? n[g0] : 0, m1 = g1 < S ? n[g1] : 0;
    // G: the first group without entries (or S)
    const unsigned e0 = __ballot_sync(0xffffffffu, g0 < S && m0 <= 0), e1 = __ballot_sync(0xffffffffu, g1 < S && m1 <= 0);
    const int G = e0 ? __ffs(e0) - 1 : e1 ? 32 + __ffs(e1) - 1 : S;
    const bool v0 = g0 < G && (uintptr_t) blob[g0] > k::kHeldElsewhere, v1 = g1 < G && (uintptr_t) blob[g1] > k::kHeldElsewhere;
    const unsigned b0 = __ballot_sync(0xffffffffu, v0), b1 = __ballot_sync(0xffffffffu, v1);
    const unsigned below = (1u << lane) - 1u;
    const int i0 = __popc(b0 & below), i1 = __popc(b0) + __popc(b1 & below);   // (the kept groups' places)
    const int c0 = v0 ? m0 : 0, c1 = v1 ? m1 : 0;
    int s0 = c0, s1 = c1;   // inclusive scans
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t0 = __shfl_up_sync(0xffffffffu, s0, o), t1 = __shfl_up_sync(0xffffffffu, s1, o);
        if (lane >= o) s0 += t0, s1 += t1;
    }
    const int tot0 = __shfl_sync(0xffffffffu, s0, 31);
    const int at0 = s0 - c0, at1 = tot0 + s1 - c1;
    if (v0) {
        gptr[i0] = (unsigned long long) blob[g0], gstart[i0] = at0;
        for (int j = 0; j < c0; ++j) gent[at0 + j] = row[g0 * gmax + j];
    }
    if (v1) {
        gptr[i1] = (unsigned long long) blob[g1], gstart[i1] = at1;
        for (int j = 0; j < c1; ++j) gent[at1 + j] = row[g1 * gmax + j];
    }
    const int total = tot0 + __shfl_sync(0xffffffffu, s1, 31);
    if (lane == 0) {
        const int kept = __popc(b0) + __popc(b1);
        gstart[kept] = total, *ng = kept;
    }
}
// FP16 rows [nblk * 32 values] as planar Q8_0 (q [..] int8, d [nblk] FP16 scales): llama.cpp's quantize_row_q8_0 per
// 32 values (an EXL3 head's decode for the drafter, read as a GGUF's Q8_0 head is) - one warp a block
__global__ void f16_to_q8p_kernel(const uint16_t* __restrict__ x, size_t nblk, int8_t* __restrict__ q,
                                  uint16_t* __restrict__ d) {
    const size_t b = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (b >= nblk) return;
    const float v = __half2float(__ushort_as_half(x[b * 32 + lane]));
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float dd = a / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
    q[b * 32 + lane] = (int8_t) roundf(v * id);
    if (lane == 0) d[b] = __half_as_ushort(__float2half(dd));
}
#endif
int8_t* g_x3_hq8 = nullptr;     // (an EXL3 head with drafting: its decode as planar Q8_0, the drafter's head)
uint16_t* g_x3_hq8d = nullptr;

// The pictures of the request running (GENI): the image encoder's rows (maya-vision's SVE1 records, [n][C] F32), each
// in place of one image token of the prompt - the model reads them as they are, without the embedding's norm.
struct Pictures {
    std::vector<float> rows;
    std::vector<int> row_at;   // a prompt position's row (-1: a token)
    int n = 0;
    void clear() { rows.clear(), row_at.clear(), n = 0; }
    int at(int pos) const { return n && pos < (int) row_at.size() ? row_at[pos] : -1; }
};
Pictures g_img;
// the rows of `path` for the image tokens of ids in order; sig[i]: a hash of position i's row (0: a token), the
// kept state's key beside the ids.  -> an error's text, or empty
std::string load_pictures(const std::string& path, const std::vector<int>& ids, int image_token, int C, Pictures& P,
                          std::vector<uint64_t>& sig) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot read the pictures' file";
    for (;;) {
        int32_t h[5];
        if (std::fread(h, 4, 5, f) != 5) break;
        if (h[0] != 0x31455653 || h[1] <= 0 || h[4] != C) {
            std::fclose(f);
            return "the pictures' file is not the image encoder's for this model";
        }
        const size_t at = P.rows.size(), n = (size_t) h[1] * C;
        P.rows.resize(at + n);
        if (std::fread(P.rows.data() + at, 4, n, f) != n) {
            std::fclose(f);
            return "the pictures' file is cut short";
        }
    }
    std::fclose(f);
    const int n_rows = (int) (P.rows.size() / C);
    P.row_at.assign(ids.size(), -1);
    int k = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != image_token) continue;
        if (k >= n_rows) return "the prompt has more image tokens than its pictures have rows";
        P.row_at[i] = k;
        uint64_t hsh = 1469598103934665603ull;   // FNV-1a over the row's bytes
        const uint8_t* b = (const uint8_t*) (P.rows.data() + (size_t) k * C);
        for (size_t j = 0; j < (size_t) C * 4; ++j) hsh = (hsh ^ b[j]) * 1099511628211ull;
        sig[i] = hsh | 1;
        ++k;
    }
    if (k != n_rows) return "the prompt's image tokens and its pictures' rows do not match";
    P.n = n_rows;
    return "";
}
// the pictures' rows of positions pos0 .. pos0 + T - 1 over their tokens' embeddings in h [T][C]
void place_pictures(float* h, int T, int pos0, int C, cudaStream_t s) {
    if (!g_img.n) return;
    for (int t = 0; t < T;) {
        const int r = g_img.at(pos0 + t);
        if (r < 0) {
            ++t;
            continue;
        }
        int n = 1;
        while (t + n < T && g_img.at(pos0 + t + n) == r + n) ++n;
        CU(cudaMemcpyAsync(h + (size_t) t * C, g_img.rows.data() + (size_t) r * C, (size_t) n * C * 4,
                           cudaMemcpyHostToDevice, s));
        t += n;
    }
}

// a GPU's own: its streams and cuBLAS handle, work buffers and expert cache; use_dev() makes it the current one (the
// globals g_s, g_cs, g_ev, g_blas the kernels and copies go to)
struct DevCtx {
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ev = nullptr;
    cublasHandle_t blas = nullptr;
    Work W{};
    ExpertCache EC;
};
std::vector<DevCtx> g_dev;
Work& dev_work(int d) { return g_dev[d].W; }
ExpertCache& dev_cache(int d) { return g_dev[d].EC; }
void use_dev(int d) {
    if (d == g_cur) return;
    if (g_stage) cudaFree(g_stage), g_stage = nullptr, g_stage_bytes = 0;   // (the previous device's)
    CU(cudaSetDevice(d));
    g_cur = d;
    g_s = g_dev[d].s, g_cs = g_dev[d].cs, g_ev = g_dev[d].ev, g_blas = g_dev[d].blas;
}

// (kCand: sampling's candidates - the resident token path finds the largest logits on the device, g_cand; any other
// path gives the logits as kLogits does and leaves g_cand.n at -1)
enum class OutMode { kNone, kArgmax, kLogits, kCand };
constexpr int kCandK = 1000, kCandCap = 4096;   // the largest logits sampling looks at; the candidates a token keeps
struct Cand {
    int n = -1;                    // candidates of the last kCand token (-1: its logits were given instead)
    const int* idx = nullptr;      // [n] token ids, in no order
    const float* val = nullptr;    // [n] their logits
} g_cand;

__global__ void gather_f16_16_kernel(const uint16_t* __restrict__ x16, const int* __restrict__ idx, int n, int C,
                                     uint16_t* __restrict__ y16) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const uint4* src = (const uint4*) (x16 + (size_t) idx[row] * C);
    uint4* dst = (uint4*) (y16 + (size_t) row * C);
    const int n4 = C >> 3;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = src[i];
}

// out[idx[row]] += wr[row] * y[row] over rows (one expert's tokens: each token at most once, so no two rows collide)
// moe_rows_combine for the sorted rows [r0, r1) alone (y: their rows, row r at y + (r - r0) C): each token's picks in
// that range added onto out in row order - from 0 for the first range (first), else onto what the ranges before left -
// so the ranges one after another give moe_rows_combine's sums bit for bit
__global__ void rows_combine_range_kernel(const float* __restrict__ y, int r0, int r1, const int* __restrict__ inv,
                                          const float* __restrict__ wtr, int K, int C, float* __restrict__ out, bool first) {
    const int t = blockIdx.x;
    int r[16];
    const int kk = K < 16 ? K : 16;
    for (int k = 0; k < kk; ++k) {   // (insertion sort of a token's few rows)
        int v = inv[(size_t) t * K + k], j = k;
        while (j > 0 && r[j - 1] > v) r[j] = r[j - 1], --j;
        r[j] = v;
    }
    int k0 = 0, k1 = 0;
    while (k0 < kk && r[k0] < r0) ++k0;
    k1 = k0;
    while (k1 < kk && r[k1] < r1) ++k1;
    if (k1 == k0 && !first) return;
    for (int c4 = threadIdx.x; c4 < C / 4; c4 += blockDim.x) {
        float4 a = first ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : ((const float4*) (out + (size_t) t * C))[c4];
        for (int k = k0; k < k1; ++k) {
            const float w = wtr[r[k]];
            const float4 v = ((const float4*) (y + (size_t) (r[k] - r0) * C))[c4];
            a.x = fmaf(w, v.x, a.x), a.y = fmaf(w, v.y, a.y), a.z = fmaf(w, v.z, a.z), a.w = fmaf(w, v.w, a.w);
        }
        ((float4*) (out + (size_t) t * C))[c4] = a;
    }
}
__global__ void scatter_add_rows_kernel(const float* __restrict__ y, const int* __restrict__ idx,
                                        const float* __restrict__ wr, int C, float* __restrict__ out, int ld) {
    const int row = blockIdx.x;
    const float w = wr[row];
    const float4* src = (const float4*) (y + (size_t) row * C);
    float4* dst = (float4*) (out + (size_t) idx[row] * ld);
    for (int i = threadIdx.x; i < (C >> 2); i += blockDim.x) {
        const float4 a = src[i];
        float4 b = dst[i];
        b.x += w * a.x, b.y += w * a.y, b.z += w * a.z, b.w += w * a.w;
        dst[i] = b;
    }
}

// Y [T] rows (ldy) = rows [r0, r0 + n) of a dense matrix over X: a fused projection's part that takes its own input
inline bool mat_x3(const Mat& m) {   // (an EXL3 pack's segmented matrix)
#ifdef IK2_EXL3
    return !m.x3.empty();
#else
    (void) m;
    return false;
#endif
}
Mat mat_rows(const Mat& m, int r0, int n) {   // the rows [r0, r0 + n) of a matrix
#ifdef IK2_EXL3
    if (!m.x3.empty()) {   // (whole segments only: the callers cut at the fused parts' boundaries)
        Mat p;
        p.K = m.K, p.N = n, p.type = m.type;
        for (const auto& sg : m.x3) {
            if (sg.r0 >= r0 && sg.r0 + sg.n <= r0 + n) {
                Mat::X3Seg s2 = sg;
                s2.r0 -= r0;
                p.x3.push_back(s2);
            } else if (sg.r0 < r0 + n && sg.r0 + sg.n > r0) {
                die("mat_rows: rows across an EXL3 matrix");
            }
        }
        return p;
    }
#endif
    Mat p = m;
    p.N = n;
    if (m.nseg) p.seg_r0 = m.seg_r0 + r0;
    else if (m.f16) p.f16 = m.f16 + (size_t) r0 * m.K;
    else if (m.q8) p.q8 = m.q8 + (size_t) r0 * m.K, p.q8d = m.q8d + (size_t) r0 * (m.K >> 5);
    else p.raw = m.raw + (size_t) r0 * (m.K / k::block_values(m.type)) * k::block_bytes(m.type);
    return p;
}
void matmul_rows(const Mat& m, int r0, int n, const float* x32, const uint16_t* x16, int T, float* Y, int ldy) {
    matmul(mat_rows(m, r0, n), x32, x16, T, Y, ldy);
}

// A looped layer's message gates over a chunk of tokens.  A gate is two matrix products - g = D [rms(x); rms(m)],
// then F g and G g - and k::loop_gates' kernels take them a token at a time: over a prefill chunk that was a quarter
// of the prefill.  Here the products go through cuBLAS and the kernels are what is left around them.
constexpr int kLoopGemmMin = 32;   // tokens from which the products are cuBLAS's
void loop_gates_chunk(Work& W, const k::LoopGate* gt, int n, int T, int C, int R, float eps) {
    if (T < kLoopGemmMin) {
        k::loop_gates(gt, n, T, C, R, eps, W.lp_g, g_s);
        return;
    }
    const float one = 1.0f, zero = 0.0f;
    float *a1 = W.lp_a, *a2 = a1 + (size_t) T * R, *g = a2 + (size_t) T * R;
    float *f = W.lp_f, *gn = f + (size_t) T * C;
    for (int j = 0; j < n; ++j) {
        // a1 [T][R] = x D_x^T, a2 = m D_m^T (D [R][2 C]: its rows' halves)
        CB(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &one, gt[j].D, 2 * C, gt[j].x, C, &zero, a1, R));
        CB(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &one, gt[j].D + C, 2 * C, gt[j].m, C, &zero, a2, R));
        k::loop_gate_mix(gt[j].x, gt[j].m, a1, a2, T, C, R, eps, g, g_s);
        // f [T][C] = g F, gn = g G (F, G [R][C])
        CB(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, C, T, R, &one, gt[j].F, C, g, R, &zero, f, C));
        CB(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, C, T, R, &one, gt[j].G, C, g, R, &zero, gn, C));
        k::loop_gate_blend(gt[j].x, gt[j].m, f, gn, (size_t) T * C, gt[j].y, g_s);
    }
}

// (KV streaming) the swing visit's rows [0, pos) to RAM - a prompt follows, its VRAM then the staging pair - or back
// to VRAM for the tokens (the same bytes either way)
void kv_swing(Model& M, bool to_host, int pos) {
    if (g_kv_swing < 0 || g_kv_swing_host == to_host) return;
    Visit& Vi = M.V[g_kv_swing];
    const size_t b = (size_t) std::max(0, pos) * M.c.KV * M.c.D * (g_kv_fp8 ? 1 : 2);
    void *k = to_host ? g_swing_hk : g_swing_dk, *v = to_host ? g_swing_hv : g_swing_dv;
    if (b) {
        CU(cudaMemcpyAsync(k, to_host ? g_swing_dk : g_swing_hk, b, cudaMemcpyDefault, g_s));
        CU(cudaMemcpyAsync(v, to_host ? g_swing_dv : g_swing_hv, b, cudaMemcpyDefault, g_s));
    }
    if (g_kv_fp8) Vi.kc8 = (uint8_t*) k, Vi.vc8 = (uint8_t*) v;
    else Vi.kc = (uint16_t*) k, Vi.vc = (uint16_t*) v;
    Vi.kv_host = to_host;
    g_kv_stage_k = to_host ? (uint8_t*) g_swing_dk : nullptr;
    g_kv_stage_v = to_host ? (uint8_t*) g_swing_dv : nullptr;
    g_kv_swing_host = to_host;
}

// One layer's attention + post-attention conv + residual into r_out ([T][C]).
// h_in ([T][C]) is unmodified and acts as the residual input; when l % c.block == 0, it is saved to blk(nb).
// msg: a looped core's later pass - the layer's messages [4][T][C] (q's, k's, v's, the MoE's), which gate its q, k and
// v inputs before their norms (so a sliding layer too projects each from its own input).
void run_layer_attn(const Model& M, Layer& Ly, int l, int T, int pos0, const float* h_in, const int* pos_p, int nb,
                    size_t blk_off, float* r_out, Work& W, const float* msg = nullptr) {
    const Config& c = M.c;
    const int C = c.C;
    const size_t TC = (size_t) T * C;
    auto blk = [&](int i) { return W.blocks + ((size_t) i * W.blk_ld + blk_off) * C; };

    const bool need_x32 = g_dense_q8 && T == 1;
    const uint16_t* xk16 = W.x16;
    const uint16_t* xv16 = W.x16;
    const float *in_q = h_in, *in_k = h_in, *in_v = h_in;
    if (msg) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = h_in;
        g_pf.lap(g_pf.ph[Ly.sliding][0]);
        k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, W.lp_in, g_s);
        g_pf.lap(Ly.sliding ? g_pf.p0s[0] : g_pf.p0[0]);
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        float* y32[3] = {W.xq, W.xk, W.xv};
        k::LoopGate gt[3];
        for (int j = 0; j < 3; ++j)
            gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * TC, msg + (size_t) j * TC, Ly.lp_down[j],
                     Ly.lp_forget[j], Ly.lp_gain[j], y32[j]};
        loop_gates_chunk(W, gt, 3, T, C, c.rank, 1e-6f);
        g_pf.lap(Ly.sliding ? g_pf.p0s[1] : g_pf.p0[1]);
        for (int j = 0; j < 3; ++j)
            k::rms_f16(y32[j], nw[j], T, C, c.eps, y16[j], need_x32 ? y32[j] : nullptr, g_s);
        g_pf.lap(Ly.sliding ? g_pf.p0s[2] : g_pf.p0[2]);
        in_q = W.xq, in_k = W.xk, in_v = W.xv;
        xk16 = W.xk16, xv16 = W.xv16;
    } else if (l > 0) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = h_in;
        k::RmsOuts outs{};
        if (Ly.sliding) {
            outs.w[0] = Ly.attn_norm;
            outs.y16[0] = W.x16;
            outs.y32[0] = need_x32 ? W.xq : nullptr;
            g_pf.lap(g_pf.ph[Ly.sliding][0]);
            k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            g_pf.lap(g_pf.p0s[3]);
            in_q = in_k = in_v = W.xq;
        } else {
            outs.w[0] = Ly.q_in_norm, outs.w[1] = Ly.k_in_norm, outs.w[2] = Ly.v_in_norm;
            outs.y16[0] = W.x16, outs.y16[1] = W.xk16, outs.y16[2] = W.xv16;
            if (need_x32) outs.y32[0] = W.xq, outs.y32[1] = W.xk, outs.y32[2] = W.xv;
            k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            in_q = W.xq, in_k = W.xk, in_v = W.xv;
            xk16 = W.xk16, xv16 = W.xv16;
        }
    } else if (Ly.sliding) {
        k::rms_f16(in_q, Ly.attn_norm, T, C, c.eps, W.x16, need_x32 ? W.xq : nullptr, g_s);
        in_q = in_k = in_v = W.xq;
    } else {
        k::rms_f16(in_q, Ly.q_in_norm, T, C, c.eps, W.x16, need_x32 ? W.xq : nullptr, g_s);
        k::rms_f16(in_k, Ly.k_in_norm, T, C, c.eps, W.xk16, need_x32 ? W.xk : nullptr, g_s);
        k::rms_f16(in_v, Ly.v_in_norm, T, C, c.eps, W.xv16, need_x32 ? W.xv : nullptr, g_s);
        in_q = W.xq, in_k = W.xk, in_v = W.xv;
        xk16 = W.xk16, xv16 = W.xv16;
    }
    g_pf.lap(g_pf.ph[Ly.sliding][0]);
    const int HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel;
    float *q_p = W.q, *k_p = W.kk, *v_p = W.vv, *r_p = W.rr, *gate_p = W.gate, *sink_p = W.sink;
    float *kd_p = W.dyn, *vd_p = W.dyn;
    bool split_done = false;   // (matmul_x3_split wrote the segments into their buffers)
    if (Ly.sliding) {
        if (Ly.wqkvrg.N > 0) {
            if (msg) {   // the fused rows by the input they take: q | k | v | r, gate (and the sink)
                const int N = Ly.wqkvrg.N;
                matmul_rows(Ly.wqkvrg, 0, HD, in_q, W.x16, T, W.qkv, N);
                matmul_rows(Ly.wqkvrg, HD, KD, in_k, xk16, T, W.qkv + HD, N);
                matmul_rows(Ly.wqkvrg, HD + KD, KD, in_v, xv16, T, W.qkv + HD + KD, N);
                matmul_rows(Ly.wqkvrg, HD + 2 * KD, N - HD - 2 * KD, in_q, W.x16, T, W.qkv + HD + 2 * KD, N);
            } else {
#ifdef IK2_EXL3   // (an EXL3 pack's segments straight into their buffers: no unpack below)
                if (T > 1 && (!g_dense_q8 ? matmul_x3_split(Ly.wqkvrg, W.x16, T, {{W.q, HD}, {W.kk, KD}, {W.vv, KD},
                                                                                {W.rr, HR}, {W.gate, HD}, {W.sink, c.H}})
                                         : matmul_x3_split(Ly.wqkvrg, W.x16, T, {{W.q, HD}, {W.kk, KD}, {W.vv, KD},
                                                                                {W.rr, HR}, {W.gate, HD}})))
                    split_done = true;
                else
#endif
                matmul(Ly.wqkvrg, in_q, W.x16, T, W.qkv, Ly.wqkvrg.N);
            }
            const bool has_sink = !g_dense_q8;
            if (T == 1) {
                q_p = W.qkv;
                k_p = q_p + HD;
                v_p = k_p + KD;
                r_p = v_p + KD;
                gate_p = r_p + HR;
                if (has_sink) sink_p = gate_p + HD;
            } else if (!split_done) {
                if (has_sink)
                    unpack_segments(W.qkv, T,
                                    {{W.q, HD}, {W.kk, KD}, {W.vv, KD}, {W.rr, HR}, {W.gate, HD}, {W.sink, c.H}}, g_s);
                else
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.kk, KD}, {W.vv, KD}, {W.rr, HR}, {W.gate, HD}}, g_s);
            }
            if (!has_sink) gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        } else {
            matmul(Ly.wq, in_q, W.x16, T, q_p, HD);
            matmul(Ly.wk, in_k, xk16, T, k_p, KD);
            matmul(Ly.wv, in_v, xv16, T, v_p, KD);
            matmul(Ly.wr, in_q, W.x16, T, r_p, HR);
            matmul(Ly.wgate, in_q, W.x16, T, gate_p, HD);
            gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        }
        conv_rec(Ly, 0, k_p, Ly.h_k, T, KD);
        conv_rec(Ly, 1, v_p, Ly.h_v, T, KD);
        k::conv4(k_p, Ly.h_k, Ly.sc_k, nullptr, 0, T, KD, W.kconv, g_s);
        k::conv4(v_p, Ly.h_v, Ly.sc_v, nullptr, 0, T, KD, W.vconv, g_s);
    } else {
        if (Ly.wqrg.N > 0) {
#ifdef IK2_EXL3   // (an EXL3 pack's segments straight into their buffers: no unpack below)
            if (T > 1 && (!g_dense_q8 ? matmul_x3_split(Ly.wqrg, W.x16, T, {{W.q, HD}, {W.rr, HR}, {W.gate, HD}, {W.sink, c.H}})
                                      : matmul_x3_split(Ly.wqrg, W.x16, T, {{W.q, HD}, {W.rr, HR}, {W.gate, HD}})))
                split_done = true;
            else
#endif
            matmul(Ly.wqrg, in_q, W.x16, T, W.qkv, Ly.wqrg.N);
            const bool has_sink = !g_dense_q8;
            if (T == 1) {
                q_p = W.qkv;
                r_p = q_p + HD;
                gate_p = r_p + HR;
                if (has_sink) sink_p = gate_p + HD;
            } else if (!split_done) {
                if (has_sink)
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.rr, HR}, {W.gate, HD}, {W.sink, c.H}}, g_s);
                else
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.rr, HR}, {W.gate, HD}}, g_s);
            }
            if (!has_sink) gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        } else {
            matmul(Ly.wq, in_q, W.x16, T, q_p, HD);
            matmul(Ly.wr, in_q, W.x16, T, r_p, HR);
            matmul(Ly.wgate, in_q, W.x16, T, gate_p, HD);
            gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        }
        if (!g_dense_q8) {
            const int off_k = T == 1 ? Ly.wqrg.N : 0;
            const int off_v = T == 1 ? Ly.wqrg.N + Ly.wk_dyn.N : 0;
            matmul(Ly.wk_dyn, in_k, xk16, T, W.qkv + off_k, Ly.wk_dyn.N);
            if (T == 1) {
                k_p = W.qkv + off_k;
                kd_p = k_p + KD;
            } else {
                unpack_segments(W.qkv + off_k, T, {{W.kk, KD}, {W.dyn, c.KV * 4}}, g_s);
            }
            conv_rec(Ly, 0, k_p, Ly.h_k, T, KD);
            k::conv4(k_p, Ly.h_k, Ly.sc_k, kd_p, c.KV, T, KD, W.kconv, g_s);

            matmul(Ly.wv_dyn, in_v, xv16, T, W.qkv + off_v, Ly.wv_dyn.N);
            if (T == 1) {
                v_p = W.qkv + off_v;
                vd_p = v_p + KD;
            } else {
                unpack_segments(W.qkv + off_v, T, {{W.vv, KD}, {W.dyn, c.KV * 4}}, g_s);
            }
            conv_rec(Ly, 1, v_p, Ly.h_v, T, KD);
            k::conv4(v_p, Ly.h_v, Ly.sc_v, vd_p, c.KV, T, KD, W.vconv, g_s);
        } else {
            matmul(Ly.wk, in_k, xk16, T, k_p, KD);
            gemm16(Ly.sc_k_dyn16, c.KV * 4, C, xk16, T, kd_p, c.KV * 4);
            conv_rec(Ly, 0, k_p, Ly.h_k, T, KD);
            k::conv4(k_p, Ly.h_k, Ly.sc_k, kd_p, c.KV, T, KD, W.kconv, g_s);

            matmul(Ly.wv, in_v, xv16, T, v_p, KD);
            gemm16(Ly.sc_v_dyn16, c.KV * 4, C, xv16, T, vd_p, c.KV * 4);
            conv_rec(Ly, 1, v_p, Ly.h_v, T, KD);
            k::conv4(v_p, Ly.h_v, Ly.sc_v, vd_p, c.KV, T, KD, W.vconv, g_s);
        }
    }
    g_pf.lap(g_pf.ph[Ly.sliding][1]);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f;
    const float v_scale = 32.0f;
    const float k_inv = 1.0f / k_scale, v_inv = 1.0f / v_scale;
    if (g_kv_fp8) {
        k::prep_qkv_r_fp8(q_p, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, Ly.r_clip, T, c.H, c.KV, c.D, c.d_rel,
                          c.qk_clip, c.rel_clip, c.eps, Ly.sliding ? nullptr : pos_p, c.alpha, c.n_floor, pos0,
                          Ly.kv_cap, k_scale, v_scale, g_s);
    } else {
        k::prep_qkv_r_f16(q_p, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, Ly.r_clip, T, c.H, c.KV, c.D, c.d_rel,
                          c.qk_clip, c.rel_clip, c.eps, Ly.sliding ? nullptr : pos_p, c.alpha, c.n_floor, pos0,
                          Ly.kv_cap, g_s);
    }

    g_pf.lap(g_pf.ph[Ly.sliding][2]);
    const int extent = Ly.sliding ? c.extent_swa : c.extent;
    const int window = Ly.sliding ? c.window : (1 << 30);
    const int k0 = Ly.sliding ? std::max(0, pos0 - c.window + 1) : 0;
    const int nk = pos0 + T - k0;
    const float one = 1.0f, zero = 0.0f;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const int attn_kv_cap = Ly.sliding ? Ly.kv_cap : 0;
    // (KV streaming: a prompt chunk's attention over a host visit reads every row many times - its rows so far, this
    //  chunk's included, go to the VRAM staging pair first, the kernels then read those; a token or a short window
    //  reads the host rows once, in place)
    uint16_t *kc_h = Ly.kc, *vc_h = Ly.vc;
    uint8_t *kc8_h = Ly.kc8, *vc8_h = Ly.vc8;
    const bool staged = Ly.kv_host && !Ly.sliding && T > 1 && !(T <= 8 && g_group && g_group_attn);
    if (staged) {
        if (!g_kv_stage_k) die("KV streaming: a prompt chunk without its staging pair");
        const size_t b = (size_t) (pos0 + T) * KD * (g_kv_fp8 ? 1 : 2);
        CU(cudaMemcpyAsync(g_kv_stage_k, g_kv_fp8 ? (void*) Ly.kc8 : (void*) Ly.kc, b, cudaMemcpyDefault, g_s));
        CU(cudaMemcpyAsync(g_kv_stage_v, g_kv_fp8 ? (void*) Ly.vc8 : (void*) Ly.vc, b, cudaMemcpyDefault, g_s));
        if (g_kv_fp8) Ly.kc8 = g_kv_stage_k, Ly.vc8 = g_kv_stage_v;
        else Ly.kc = (uint16_t*) g_kv_stage_k, Ly.vc = (uint16_t*) g_kv_stage_v;
    }
    if (T == 1) {
        if (g_kv_fp8) {
            k::attn_decode_fp8(q_p, r_p, sink_p, Ly.kc8, Ly.vc8, attn_kv_cap, c.H, c.KV, c.D, k0, nk, pos0,
                               qk_scale * k_inv, v_inv, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s);
        } else {
            k::attn_decode_f16(q_p, r_p, sink_p, Ly.kc, Ly.vc, attn_kv_cap, c.H, c.KV, c.D, k0, nk, pos0, qk_scale,
                               Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s);
        }
    } else if (T <= 8 && g_group && g_group_attn) {
        if (g_kv_fp8) {
            k::attn_multi_fp8(q_p, r_p, sink_p, Ly.kc8, Ly.vc8, attn_kv_cap, T, c.H, c.KV, k0, nk, pos0,
                              qk_scale * k_inv, v_inv, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s);
        } else {
            k::attn_multi_f16(q_p, r_p, sink_p, Ly.kc, Ly.vc, attn_kv_cap, T, c.H, c.KV, k0, nk, pos0, qk_scale,
                              Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s);
        }
    } else {
        k::to_f16(q_p, (size_t) T * HD, W.x16, g_s);
        uint16_t* lg16 = W.lg16;
        const int GQA = c.H / c.KV;
        // softmax rows (with the relative bias and the sink) -> lg16: the bias as one small GEMM (K = d_rel) first
        auto attn_probs = [&](int Tq, int nk_s, int ts, int k0_s) {
            if (W.relb && extent <= W.relb_ext) {
                const float one_f = 1.0f, zero_f = 0.0f;
                CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, extent, Tq * c.H, c.d_rel, &one_f, Ly.rel_proj,
                                CUDA_R_32F, c.d_rel, r_p + (size_t) ts * HR, CUDA_R_32F, c.d_rel, &zero_f, W.relb,
                                CUDA_R_32F, extent, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
                k::attn_probs_bias_f16(W.lg, lg16, c.H, Tq, nk_s, pos0 + ts, k0_s, qk_scale, W.relb, extent, window,
                                       sink_p + (size_t) ts * c.H, g_s);
            } else {
                k::attn_probs_f16(W.lg, lg16, c.H, Tq, nk_s, pos0 + ts, k0_s, qk_scale, r_p + (size_t) ts * HR,
                                  c.d_rel, Ly.rel_proj, extent, window, sink_p + (size_t) ts * c.H, g_s);
            }
        };
        bool pa70 = g_pa70 && !Ly.sliding && c.D == 128 && pos0 + T >= g_pa70_min;
        if (pa70) {   // (Volta, a full layer: the cached rows streamed through the tensor cores, no logits in memory)
            if (!g_n_sm) CU(cudaDeviceGetAttribute(&g_n_sm, cudaDevAttrMultiProcessorCount, Ly.dev));
            const int Tq_max = std::max(1, (int) std::min<size_t>(T, W.lg_cap / ((size_t) c.H * (c.D + 2))));
            for (int ts = 0; ts < T && pa70; ts += Tq_max) {
                const int Tq = std::min(Tq_max, T - ts);
                pa70 = g_kv_fp8
                    ? k::attn_prompt_v70_fp8(W.x16 + (size_t) ts * HD, HD, Ly.kc8, Ly.vc8, c.H, c.KV, Tq, pos0 + ts,
                                             qk_scale * k_inv, v_inv, r_p + (size_t) ts * HR, HR, Ly.rel_proj, c.d_rel,
                                             extent, sink_p + (size_t) ts * c.H, W.o + (size_t) ts * HD, HD, W.lg,
                                             W.lg_cap, g_n_sm, g_s)
                    : k::attn_prompt_v70_f16(W.x16 + (size_t) ts * HD, HD, Ly.kc, Ly.vc, c.H, c.KV, Tq, pos0 + ts,
                                             qk_scale, r_p + (size_t) ts * HR, HR, Ly.rel_proj, c.d_rel, extent,
                                             sink_p + (size_t) ts * c.H, W.o + (size_t) ts * HD, HD, W.lg, W.lg_cap,
                                             g_n_sm, g_s);
                if (!pa70 && ts > 0) die("attn_prompt_v70: refused a chunk after taking the first");
            }
        }
        if (pa70) {
        } else
        if (g_flash && !(g_flash_tu && g_kv_fp8) && c.D == 128 && W.relb && extent <= W.relb_ext) {
            if (!g_n_sm) CU(cudaDeviceGetAttribute(&g_n_sm, cudaDevAttrMultiProcessorCount, Ly.dev));
            for (int ts = 0; ts < T; ts += Work::kRelbRows) {
                const int Tq = std::min(Work::kRelbRows, T - ts);
                const float one_f = 1.0f, zero_f = 0.0f;
                CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, extent, Tq * c.H, c.d_rel, &one_f, Ly.rel_proj,
                                CUDA_R_32F, c.d_rel, r_p + (size_t) ts * HR, CUDA_R_32F, c.d_rel, &zero_f, W.relb,
                                CUDA_R_32F, extent, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
                const int k_lo = Ly.sliding ? std::max(0, pos0 + ts - c.window + 1) : 0;
                const int ns = k::attn_flash_splits(Tq, c.H, pos0 + ts + Tq - k_lo, g_n_sm);
                if (g_kv_fp8)
                    k::attn_flash_fp8(W.x16 + (size_t) ts * HD, HD, Ly.kc8, Ly.vc8, attn_kv_cap, c.H, c.KV, c.D, Tq,
                                      pos0 + ts, qk_scale * k_inv, v_inv, W.relb, extent, window,
                                      sink_p + (size_t) ts * c.H, W.o + (size_t) ts * HD, HD, W.lg, W.lg_cap, ns, g_s);
                else
                    k::attn_flash_f16(W.x16 + (size_t) ts * HD, HD, Ly.kc, Ly.vc, attn_kv_cap, c.H, c.KV, c.D, Tq,
                                      pos0 + ts, qk_scale, W.relb, extent, window, sink_p + (size_t) ts * c.H,
                                      W.o + (size_t) ts * HD, HD, W.lg, W.lg_cap, ns, g_s);
            }
        } else
        for (int ts = 0; ts < T;) {
            const int k0_s = Ly.sliding ? std::max(0, pos0 + ts - c.window + 1) : 0;
            const int nk_ub = pos0 + T - k0_s;
            int Tq = std::max(1, std::min(T - ts, (int) (W.lg_cap / ((size_t) c.H * nk_ub))));
            if (W.relb) Tq = std::min(Tq, Work::kRelbRows);
            const int nk_s = pos0 + ts + Tq - k0_s;
            const long long qn = (long long) Tq * nk_s;
            if (g_kv_fp8) {
                if (!W.kv_k16) {   // (never at the load's choice of path; kept so that this path cannot read nothing)
                    W.kv_k16 = dalloc<uint16_t>((size_t) W.kv_tmp_cap * KD);
                    W.kv_v16 = dalloc<uint16_t>((size_t) W.kv_tmp_cap * KD);
                }
                for (int k_off = 0; k_off < nk_s; k_off += W.kv_tmp_cap) {
                    const int nk_c = std::min(W.kv_tmp_cap, nk_s - k_off);
                    k::unpack_kv_fp8_to_f16(Ly.kc8, Ly.vc8, attn_kv_cap, k0_s + k_off, nk_c, KD, k_inv, v_inv, W.kv_k16,
                                            W.kv_v16, g_s);
                    for (int g = 0; g < c.KV; ++g) {
                        const uint16_t* Kp = W.kv_k16 + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_T, CUBLAS_OP_N, nk_c, Tq, c.D, &one, Kp, CUDA_R_16F, KD, 0,
                            W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                            W.lg + (size_t) g * GQA * qn + k_off, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
                    }
                }
                attn_probs(Tq, nk_s, ts, k0_s);
                for (int k_off = 0; k_off < nk_s; k_off += W.kv_tmp_cap) {
                    const int nk_c = std::min(W.kv_tmp_cap, nk_s - k_off);
                    if (nk_s > W.kv_tmp_cap) {
                        k::unpack_kv_fp8_to_f16(Ly.kc8, Ly.vc8, attn_kv_cap, k0_s + k_off, nk_c, KD, k_inv, v_inv,
                                                W.kv_k16, W.kv_v16, g_s);
                    }
                    const float beta = k_off == 0 ? zero : one;
                    for (int g = 0; g < c.KV; ++g) {
                        const uint16_t* Vp = W.kv_v16 + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, nk_c, &one, Vp, CUDA_R_16F, KD, 0,
                            lg16 + (size_t) g * GQA * qn + k_off, CUDA_R_16F, nk_s, qn, &beta,
                            W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    }
                }
            } else {
                const int start = attn_kv_cap > 0 ? (k0_s % attn_kv_cap) : k0_s;
                const int n1 = attn_kv_cap > 0 ? std::min(nk_s, attn_kv_cap - start) : nk_s;
                const int n2 = nk_s - n1;
                for (int g = 0; g < c.KV; ++g) {
                    const uint16_t* Kp1 = Ly.kc + (size_t) start * KD + (size_t) g * c.D;
                    CB(cublasGemmStridedBatchedEx(
                        g_blas, CUBLAS_OP_T, CUBLAS_OP_N, n1, Tq, c.D, &one, Kp1, CUDA_R_16F, KD, 0,
                        W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                        W.lg + (size_t) g * GQA * qn, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT));
                    if (n2 > 0) {
                        const uint16_t* Kp2 = Ly.kc + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_T, CUBLAS_OP_N, n2, Tq, c.D, &one, Kp2, CUDA_R_16F, KD, 0,
                            W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                            W.lg + (size_t) g * GQA * qn + n1, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
                    }
                }
                attn_probs(Tq, nk_s, ts, k0_s);
                for (int g = 0; g < c.KV; ++g) {
                    const uint16_t* Vp1 = Ly.vc + (size_t) start * KD + (size_t) g * c.D;
                    CB(cublasGemmStridedBatchedEx(
                        g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, n1, &one, Vp1, CUDA_R_16F, KD, 0,
                        lg16 + (size_t) g * GQA * qn, CUDA_R_16F, nk_s, qn, &zero,
                        W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    if (n2 > 0) {
                        const uint16_t* Vp2 = Ly.vc + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, n2, &one, Vp2, CUDA_R_16F, KD, 0,
                            lg16 + (size_t) g * GQA * qn + n1, CUDA_R_16F, nk_s, qn, &one,
                            W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    }
                }
            }
            ts += Tq;
        }
    }
    if (staged) Ly.kc = kc_h, Ly.vc = vc_h, Ly.kc8 = kc8_h, Ly.vc8 = vc8_h;
    g_pf.lap(g_pf.ph[Ly.sliding][3]);
    k::gate_mul_f16(W.o, gate_p, (size_t) T * HD, W.x16, g_dense_q8 && T == 1, g_s);
    matmul(Ly.wo, W.o, W.x16, T, W.tmp, C);
    g_pf.lap(g_pf.ph[Ly.sliding][4]);
    conv_rec(Ly, 2, W.tmp, Ly.h_attn, T, C);
    if (l % c.block == 0) {
        CU(cudaMemcpyAsync(blk(nb), h_in, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        conv_write(W.tmp, Ly.h_attn, Ly.sc_attn, T, C, nullptr, r_out);
    } else {
        conv_write(W.tmp, Ly.h_attn, Ly.sc_attn, T, C, h_in, r_out);
    }
}

// ---- the offload token path (ik2_off.cuh): the resident path's launches where the experts do not all fit - a tier
// of them in VRAM (the expert cache's slots: Ly.tab_blob, null where an expert is not there) and the rest copied by
// the GPU from pinned host memory into staging slots after the router, the same expert kernels on the same bytes
bool g_off = false;        // set at load
bool g_off_want = false;   // the layout chosen (the fit, IK2_OFF)
struct OffState {
    std::vector<const uint8_t*> host;   // [n_layer] the layer's pinned experts as the device sees them
    // (Windows, only the experts the tier does not hold pinned: host[l] is the layer's row of htab_d - each expert's
    //  device address, its run's - and the fetch's stride 0 says so; null for the tier's experts)
    bool tab = false;
    std::vector<const uint8_t*> htab_h;  // [n_layer * E]
    const uint8_t** htab_d = nullptr;
    std::vector<int> pool;              // [n_layer] its staging pool (the cache's pool of its slot size)
    std::vector<k::OffStage> stage;     // a pool a slot size
    // (prompts: the staging slots as a ring - an event a slot for its copy, one for the expert that read it)
    std::vector<std::vector<cudaEvent_t>> ring_free, ring_full;
    std::vector<int> ring_hand;
    // (the recent experts, IK2_RECENT: a pool's slots from ring_n on are kept - the last tokens' fetched experts stay
    //  there for the next tokens, and a prompt reads them in place as it reads the tier's, its ring then the slots
    //  before ring_n alone.  ring_n: a pool's whole staging where nothing is kept.  keep_tag / keep_loc: the host's
    //  copy of the kept slots' tags, read from the device when a prompt pass begins - an expert key's kept slot, -1)
    std::vector<int> ring_n;
    bool keep = false;
    bool keep_dirty = true;   // (tokens ran since the host read the kept slots' tags)
    std::vector<std::vector<int>> keep_tag;
    std::vector<int> keep_loc;
    // (a prompt pass keeps its own misses there too: a miss of a layer a token visits more often than the layer of a
    //  kept expert takes that expert's slot instead of a ring slot - the copy it needed anyway - and the pass's later
    //  visits of the layer read it in place.  vis: a layer's visits a token; keep_low: a pool's kept slots, the
    //  fewest visits first, as the pass's start found them; keep_low_at: the next of them)
    std::vector<int> vis;
    std::vector<std::vector<int>> keep_low;
    std::vector<int> keep_low_at;
    k::OffFetch* fl = nullptr;
    // (drafting on the offload path: a verify window's staging - a pool a slot size of kOffWin slots, its own so
    //  that the tokens' and the prompts' ring stay as they are - and its copies' lists)
    std::vector<k::OffStage> wstage;
    k::OffFetch* flw = nullptr;
    k::OffCount* cnt = nullptr;         // (device)
    uint32_t* heat = nullptr;           // [n_layer * E] (device): picks since load
    int blocks = 0;                     // off_fetch_copy's grid
    uint64_t tick = ~0ull;              // the cache's tick the tables were made at (a prompt moves experts)
    // the lane-parity mode (IK2_LANE): the CPU lane's mailboxes (mapped host memory) and the split's figures
    std::vector<int> fmt;               // [n_layer] 0 NVFP4, 1 Q8_0
    k::LaneCost* cost = nullptr;        // (device)
    k::LaneCost cost_h{};               // (pinned host: what was last sent)
    k::LaneState* ls = nullptr;         // (device)
    int* cls = nullptr;                 // (device) [K]
    float* hx = nullptr;                // (device) [K][F] the exact lane's h
    k::LaneJob* job_d = nullptr;        // (the GPU's view of the mailboxes)
    k::LaneDone* done_d = nullptr;
    void *job_h = nullptr, *done_h = nullptr;
    std::unique_ptr<ik2::lane::Server> lane;
};
OffState g_offs;
bool g_lane = false;   // IK2_LANE: the offload path's lane-parity mode (set at load)
// The VRAM tier's order (ik2_tier.hpp, set at load; IK2_TIER_ORDER=layers / picks: tests): each expert key's place
// in the whole-layer order where the tier was filled that way, empty for picks a byte (v1.1.82's order) - the KV
// lending and GPU 1's share then take the same order.  g_tier_h_picks: the share of the profile's picks v1.1.82's
// tier holds (the decode mode's estimate, whatever the order; -1: not worked out)
std::vector<int> g_tier_rank;
double g_tier_h_picks = -1;
// The bus-fetch mode's misses as the decode mode's estimate counts them: the share of the picks outside v1.1.82's tier
// that a token really fetches once the recent experts and the lent rows hold their part (1: none of them).  Measured
// by this PC's own bus-fetch runs and kept beside the calibration (its file + ".keep", a line a calibration key);
// before a PC has one, kKeepPrior - so a PC whose CPU lane is only a little faster by the old figures decodes in the
// bus-fetch mode once, measures, and the next start decides by its own figure.  IK2_KEEP_EST=0: the estimate as it was.
float g_keep_f = 1.0f;
std::string g_keep_key;
float g_keep_wrote = -1.0f;
constexpr float kKeepPrior = 0.66f;   // (measured: Mini at 10 GiB, one V100)
// Drafting on the offload path (a long context on a card that then keeps a tier of the experts): the verify window
// takes the token path's mode A arithmetic - the resident kernels over the tier's or staging's bytes - so it runs
// where mode A decodes (not lane parity, whose sums are ik2_exact.h's), with the whole cache in VRAM, on one GPU.
bool g_off_measure = false;        // the plan: --drafting auto there, not measured yet - plain decoding in its own mode
                                   // (lane parity where it is the default) against drafting in mode A, once
bool g_off_draft = false;          // the plan: drafting on the offload path (then mode A)
constexpr int kOffWin = 64;        // a window's picks at most (8 tokens of 8)
int g_draft_kv8 = -1;              // the plan's choice of the drafter's context rows there (1 FP8, 0 FP16; -1: the load's)

// A layer-major prefill pass of many tokens uses nearly every expert of a layer, so the ones not in VRAM can be
// copied in before the layer's routing is known: while the previous layer's experts and this layer's attention run.
// The copy stream then has no idle gap between layers. Slots are taken at the current tick, which keeps the previous
// layer's slots (still being computed) from being evicted; only done when the pool holds both layers with room.
void prefetch_layer(Model& M, int l, Work& W, ExpertCache& EC, int T, const Work* Wpop = nullptr, int own = -1, int ahead = 1) {
    const int pr = ((l % Work::kPfRing) + Work::kPfRing) % Work::kPfRing;
    W.pf_layers[pr] = -1;
    if (g_off || (getenv("IK2_PREFETCH") && !std::atoi(getenv("IK2_PREFETCH")))) return;   // (offload: the ring)
    if (!g_overlap || g_prof || l >= M.c.n_layer || (!dual() && M.L[l].dev != g_cur)) return;
    const Work& U = Wpop ? *Wpop : W;   // (whose picks so far: under EP, GPU 0's)
    const int E = M.c.E, pi = EC.layer_pool[l];
    if (pi < 0 || EC.pools[pi].n_active < (ahead + 1) * E + 64) return;
    Layer& Ly = M.L[l];
    const uint64_t t = EC.tick + (uint64_t) ahead;   // (the tick its layer will run in: kept till then)
    W.pf_bs[pr].assign(E, -1);
    // Only the experts this pass will likely use: P(used) = 1 - (1 - p_e)^(T K) from the prefills so far (p_e the
    // expert's share of the layer's tokens); with little history yet, all of them (IK2_PF_P: the threshold)
    const bool known = !U.use_tot.empty() && U.use_tot[l] >= (uint64_t) 16 * E;
    // (0.999, not 0.5: a request's tokens are alike, so the independent-picks estimate is far too high - at 0.5 a
    // fifth of the prefetched experts went unused; 500 / 800 new tokens 4.2 / 4.3 -> 3.5 / 3.6 s, 21.8k unchanged)
    const double thr = getenv("IK2_PF_P") ? std::atof(getenv("IK2_PF_P")) : 0.999;
    const double picks = (double) T * M.c.K;
    int n = 0;
    for (int e = 0; e < E; ++e) {
        if (EC.has(l, e) || (own >= 0 && ep_owner(l, e) != own)) continue;
        if (known) {
            const double pe = (U.use[(size_t) l * E + e] + 0.5) / (U.use_tot[l] + 0.5 * E);
            if (1.0 - std::pow(1.0 - pe, picks) < thr) continue;
        }
        uint8_t* dst = EC.get(Ly, l, e, t, g_cs, nullptr, false, true);
        EC.copy_in(Ly, e, dst, g_cs);
        W.pf_bs[pr][e] = n / Work::kMissBatch;
        if (++n % Work::kMissBatch == 0) CU(cudaEventRecord(W.pf_evs[pr][n / Work::kMissBatch - 1], g_cs));
    }
    if (n % Work::kMissBatch) CU(cudaEventRecord(W.pf_evs[pr][n / Work::kMissBatch], g_cs));
    W.pf_layers[pr] = l;
}

#ifdef MAYA_USE_HIP
// AMD, one GPU: the grouped prompt experts' buffers (k::experts_rdna_*) - the rows' inputs, hidden and outputs, the
// tiles and the experts' pointers (their host copies by layer parity, as Work's gidx_h); grown to the largest chunk
struct RdnaMoe {
    size_t rows = 0;
    int E = 0;
    uint16_t* x16 = nullptr;
    uint16_t* h16 = nullptr;
    float* y32 = nullptr;
    int* tiles = nullptr;
    const uint8_t** eptr = nullptr;
    int* tiles_h[2] = {};
    const uint8_t** eptr_h[2] = {};
};
RdnaMoe& rdna_moe(int S, int E, int C, int F) {
    static RdnaMoe R;
    if ((size_t) S > R.rows || E > R.E) {
        CU(cudaDeviceSynchronize());   // (only when a larger chunk comes: the old buffers may still be read)
        if (R.rows) {
            CU(cudaFree(R.x16));
            CU(cudaFree(R.h16));
            CU(cudaFree(R.y32));
            CU(cudaFree(R.tiles));
            CU(cudaFree((void*) R.eptr));
            for (int i = 0; i < 2; ++i) {
                CU(cudaFreeHost(R.tiles_h[i]));
                CU(cudaFreeHost((void*) R.eptr_h[i]));
            }
        }
        R.rows = std::max<size_t>(R.rows, (size_t) S), R.E = std::max(R.E, E);
        const size_t nt = R.rows / 32 + (size_t) R.E + 1;   // (tiles: up to 32 rows of one expert each)
        R.x16 = dalloc<uint16_t>(R.rows * C), R.h16 = dalloc<uint16_t>(R.rows * F), R.y32 = dalloc<float>(R.rows * C);
        R.tiles = dalloc<int>(nt * 4);
        CU(cudaMalloc((void**) &R.eptr, (size_t) R.E * sizeof(void*)));
        for (int i = 0; i < 2; ++i) {
            CU(cudaHostAlloc((void**) &R.tiles_h[i], nt * 16, cudaHostAllocDefault));
            CU(cudaHostAlloc((void**) &R.eptr_h[i], (size_t) R.E * sizeof(void*), cudaHostAllocDefault));
        }
    }
    return R;
}
#endif

#ifdef MAYA_USE_SYCL
// Intel GPUs, a prompt whose experts each take a few rows (a short prompt on the offload path): one launch for the
// experts of a staging group instead of a decode and a product an expert - on an Arc a launch has a floor of its own
// (about 0.1 - 0.2 ms), and a 286-token prompt paid it 11,000 times.  A TILE is one expert's weights and up to RJ of
// its rows; a work-group is 256 rows of the weights of one tile; a thread owns one row of the weights, builds its
// NVFP4 numbers from their codes (the FP16 values decode_f16 stores: a code's weight times the block's scale is
// exact in FP16) and adds every row's terms one by one in the order of the inner index - the sums of the product
// the expert had alone, bit for bit.  IK2_XE_TILES=0: an expert at a time as before (the default on
// the oneMKL path); IK2_XE_TILES_AVG: the most rows an expert of the layer may have on average (48).
struct XeTile {
    const uint8_t* w;   // the expert's staged or resident bytes
    int row0, n;        // its rows [row0, row0 + n) of the layer's grouped rows
};
__device__ __forceinline__ float xe_tile_scale(uint32_t x) {   // (an NVFP4 block's scale byte, as ue4m3)
    const uint32_t e = (x >> 3) & 0xFu, m = x & 7u;
    const float norm_f = __builtin_bit_cast(float, ((e + 119u) << 23) | (m << 20));
    const float v = e == 0u ? (float) m * 0x1.0p-10f : norm_f;
    return x == 0x7Fu ? 0.0f : v;
}
__device__ __forceinline__ float xe_tile_code(uint32_t c) {   // (a code's weight: 0 1 2 3 4 6 8 12, bit 3 the sign)
    const uint32_t m = c & 7u;
    const uint32_t b = m == 0u ? 0u : m == 1u ? 0x3F800000u : 0x3F800000u + (m << 22);
    return __builtin_bit_cast(float, b | ((c & 8u) << 28));
}
// y [row][i] (ldy) = row i of a tile's weights (NR rows of KD NVFP4 numbers at w + w_off) . x [row][KD] (FP16)
template <int RJ>
__global__ void xe_tile_prod_kernel(const XeTile* __restrict__ tiles, size_t w_off, int NR, int KD,
                                    const uint16_t* __restrict__ x, float* __restrict__ y, int ldy) {
    const XeTile t = tiles[blockIdx.y];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NR) return;
    const uint8_t* wr = t.w + w_off + (size_t) i * (size_t) (KD / 64) * 36;
    const uint16_t* xr[RJ];
    for (int j = 0; j < RJ; ++j) xr[j] = x + (size_t) (t.row0 + (j < t.n ? j : t.n - 1)) * KD;
    float acc[RJ];
    for (int j = 0; j < RJ; ++j) acc[j] = 0.0f;
    for (int sb = 0; sb < KD / 16; ++sb) {
        const uint8_t* b = wr + (size_t) (sb >> 2) * 36;
        const int sub = sb & 3;
        uint32_t sc;
        uint64_t q;
        __builtin_memcpy(&sc, b, 4);
        __builtin_memcpy(&q, b + 4 + sub * 8, 8);
        const float d = xe_tile_scale((sc >> (8 * sub)) & 0xFFu);
        float w[16];
        for (int v = 0; v < 8; ++v) {
            w[v] = xe_tile_code((uint32_t) (q >> (8 * v)) & 15u) * d;
            w[8 + v] = xe_tile_code((uint32_t) (q >> (8 * v + 4)) & 15u) * d;
        }
        for (int k4 = 0; k4 < 4; ++k4) {
            float xv[RJ][4];
            for (int j = 0; j < RJ; ++j) {
                uint64_t u;
                __builtin_memcpy(&u, xr[j] + sb * 16 + k4 * 4, 8);
                for (int tt = 0; tt < 4; ++tt)
                    xv[j][tt] = (float) __builtin_bit_cast(_Float16, (uint16_t) (u >> (16 * tt)));
            }
            for (int tt = 0; tt < 4; ++tt)
                for (int j = 0; j < RJ; ++j) acc[j] += w[k4 * 4 + tt] * xv[j][tt];
        }
    }
    for (int j = 0; j < RJ; ++j)
        if (j < t.n) y[(size_t) (t.row0 + j) * ldy + i] = acc[j];
}
// out [T][C] = a token's picks' wtr[row] y[row] added one by one in row order (= expert order) from zero, a multiply
// and an add each: scatter_add_rows_kernel's sums an expert after another, bit for bit
__global__ void xe_rows_combine_kernel(const float* __restrict__ y, const int* __restrict__ inv,
                                       const float* __restrict__ wtr, int K, int C, float* __restrict__ out) {
    const int t = blockIdx.x;
    int r[16];
    const int kk = K < 16 ? K : 16;
    for (int k = 0; k < kk; ++k) {
        int v = inv[(size_t) t * K + k], j = k;
        while (j > 0 && r[j - 1] > v) r[j] = r[j - 1], --j;
        r[j] = v;
    }
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float a = 0.0f;
        for (int k = 0; k < kk; ++k) a += wtr[r[k]] * y[(size_t) r[k] * C + i];
        out[(size_t) t * C + i] = a;
    }
}
struct XeMoe {
    size_t cap = 0;
    XeTile* dev = nullptr;
    std::vector<XeTile> host[2];   // (by layer parity, as Work's gidx_h: read by a copy issued earlier)
};
XeMoe& xe_moe(size_t n) {
    static XeMoe R;
    if (n > R.cap) {
        CU(cudaDeviceSynchronize());
        if (R.dev) CU(cudaFree(R.dev));
        R.cap = n;
        CU(cudaMalloc((void**) &R.dev, n * sizeof(XeTile)));
        R.host[0].resize(n), R.host[1].resize(n);
    }
    return R;
}
#endif

// (two GPUs, IK2_PF_GPU1=1: a prompt's experts that GPU 0 lacks run on GPU 1 from its VRAM instead of streaming through
//  host memory - defined with the two-GPU code below)
bool pf1_pick(int l, const Config& c, const std::vector<int>& cnt, const ExpertCache& EC, int T, std::vector<char>& skip);
void pf1_run(const Model& M, int l, int T, const uint16_t* xq16, const Work& W, const std::vector<char>& skip, const int* gidx,
             const float* sg, const float* su, const float* wtr);
void pf1_add(Work& W, int T, int C);
// (the split, a pass of forward_prefill_sup: every GPU its share of a layer's experts, the rows summed on GPU 0 in
//  index order as one GPU sums them - defined with the split's code below, "prompts on every GPU")
bool g_pfx_pass = false;            // forward_prefill_sup's layers
std::vector<int8_t> g_pfx_own;      // [E] the layer's experts: 0 GPU 0, p + 1 the split's GPU p
bool pfx_plan(const Model& M, int l, int T, const std::vector<int>& cnt, const ExpertCache& EC, const Work& W);
void pfx_begin(const Model& M, int l, int T, const uint16_t* xq16, const int* gidx, const float* sg, const float* su);
void pfx_exp(const Model& M, const Layer& Ly, int l, int e, int cnt_e, int st_e);
void pfx_take(Work& X, int e, int cnt_e, int st_e, int C);
void pfx_end();

void run_prefill_moe(const Model& M, Layer& Ly, int l, int T, const uint16_t* xq16, const int* top, const float* w,
                     const float* r_in, float* h_out, Work& W, ExpertCache& EC, double& t_exp, const float* x32 = nullptr) {
    const Config& c = M.c;
    const int C = c.C, F = c.F, S = T * c.K;
    const double te0 = now();
    if (g_seq_done + 1 < g_seq_next) {
        CU(cudaStreamSynchronize(g_cs));
        g_seq_done = g_seq_next - 1;
    }
    std::fill(W.cnt.begin(), W.cnt.end(), 0);
    for (int i = 0; i < S; ++i) ++W.cnt[top[i]];
    if (W.use.empty()) W.use.assign((size_t) c.n_layer * c.E, 0), W.use_tot.assign(c.n_layer, 0);
    const int prl = l % Work::kPfRing;
    const bool pf_here = W.pf_layers[prl] == l && (int) W.pf_bs[prl].size() == c.E;
    for (int e = 0; e < c.E; ++e) {
        W.use[(size_t) l * c.E + e] += W.cnt[e];
        const int k = W.cnt[e];
        if (k) ++g_cnt_hist[k == 1 ? 0 : k == 2 ? 1 : k < 8 ? 2 : 3];
        const bool pfd = pf_here && W.pf_bs[prl][e] >= 0;
        if (k) ++g_src_hist[pfd ? 1 : EC.has(l, e) ? 0 : 2];
        else if (pfd) ++g_src_hist[3];
    }
    W.use_tot[l] += S;
    W.start[0] = 0;
    for (int e = 0; e < c.E; ++e) W.start[e + 1] = W.start[e] + W.cnt[e];
    for (int e = 0; e < c.E; ++e) W.fill[e] = W.start[e];

    const int ps = l & 1;
    int* gidx = W.gidx_h[ps];
    int* inv = W.inv_h[ps];
    float* sg = W.sg_h[ps];
    float* su = W.su_h[ps];
    float* wt = W.wt_h[ps];
    float* wtr = W.wtr_h[ps];
    for (int i = 0; i < S; ++i) {
        const int e = top[i], row = W.fill[e]++;
        gidx[row] = i / c.K;
        inv[i] = row;
        sg[row] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
        su[row] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
        wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
        wtr[row] = wt[i];
    }

    std::vector<char> p1skip;
    const bool p1 = g_off && !g_ep && !g_tp && pf1_pick(l, c, W.cnt, EC, T, p1skip);
    if (p1) pf1_run(M, l, T, xq16, W, p1skip, gidx, sg, su, wtr);
    const bool px = !p1 && g_off && !g_ep && !g_tp && Ly.ty[0] != kEXL3 && pfx_plan(M, l, T, W.cnt, EC, W);
    if (px) pfx_begin(M, l, T, xq16, gidx, sg, su);

    // the experts on a GPU: d -1 all of them (one GPU), else the ones it owns (IK2_EP), into X.tmp
    auto exec = [&](int d, Work& X, ExpertCache& XC, const uint16_t* xin) {
        const uint64_t tick = g_off ? XC.tick : ++XC.tick;   // (the offload path: the tier is not touched)
        const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
        X.hit_exps.clear();
        X.miss_exps.clear();
        const double tu = now();
        if (g_off) {   // (the offload path: a hit read in place in the tier, the misses through the staging ring below)
            const auto& P = XC.pools[XC.layer_pool[l]];
            for (int e = 0; e < c.E; ++e) {
                X.slot_ptrs[e] = nullptr;
                if (!W.cnt[e]) continue;
                const int s = XC.loc[(size_t) l * c.E + e];
                if ((p1 && p1skip[e]) || (px && g_pfx_own[e] > 0)) continue;   // (GPU 1's / another GPU's)
                const int ks = s < 0 && g_offs.keep ? g_offs.keep_loc[(size_t) l * c.E + e] : -1;
                if (s >= 0) X.slot_ptrs[e] = P.at(s), X.hit_exps.push_back(e);
                else if (ks >= 0) {   // (a kept staging slot: read in place, as the tier's)
                    const auto& sk = g_offs.stage[g_offs.pool[l]];
                    X.slot_ptrs[e] = sk.data + (size_t) ks * sk.sb, X.hit_exps.push_back(e);
                } else X.miss_exps.push_back(e);
            }
            XC.hits += X.hit_exps.size(), XC.misses += X.miss_exps.size();
        } else {
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e] || (d >= 0 && ep_owner(l, e) != d)) {
                    X.slot_ptrs[e] = nullptr;
                    continue;
                }
                if (XC.has(l, e)) {
                    X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
                    X.hit_exps.push_back(e);
                } else {
                    X.slot_ptrs[e] = nullptr;
                    X.miss_exps.push_back(e);
                }
            }
            for (int e : X.miss_exps) X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
        }

        const int n_miss = (int) X.miss_exps.size();
        const int n_batches = g_off ? 0 : (n_miss + Work::kMissBatch - 1) / Work::kMissBatch;
        for (int b = 0; b < n_batches; ++b) {
            const int b0 = b * Work::kMissBatch, b1 = std::min(n_miss, b0 + Work::kMissBatch);
            for (int m = b0; m < b1; ++m) {
                const int e = X.miss_exps[m];
                XC.copy_in(Ly, e, X.slot_ptrs[e], cst);
            }
            if (cst != g_s) CU(cudaEventRecord(X.miss_ev[b], cst));
        }
        XC.t_up += now() - tu;
        g_pf.lap(g_pf.upload);

        CU(cudaMemcpyAsync(X.gidx, gidx, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.inv, inv, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.sg, sg, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.su, su, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.wtr, wtr, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
#ifdef IK2_EXL3
        // (an EXL3 pack: an expert of up to IK2_EXL3_SET_ROWS rows (default 64) through the tensor-core set kernels -
        //  its trellis decoded from the blob as the tiles go, the input rows (F32) rotated as the decode kernels rotate
        //  theirs - instead of reconstructing all of it to FP16 for a GEMM; its bounds the routing's starts)
        static const int x3_set_rows = getenv("IK2_EXL3_SET_ROWS") ? std::atoi(getenv("IK2_EXL3_SET_ROWS")) : 64;
        const bool x3_set = Ly.ty[0] == kEXL3 && x32 && x3_set_rows > 0 && X.x3bnd && Ly.scale[0].empty() &&
                            Ly.scale[1].empty() && Ly.x3.k2[0] == Ly.x3.k2[1] && ik2::exl3::mma_supported();
        if (x3_set) {
            std::memcpy(X.x3bnd_h[ps], W.start.data(), (size_t) (c.E + 1) * 4);
            CU(cudaMemcpyAsync(X.x3bnd, X.x3bnd_h[ps], (size_t) (c.E + 1) * 4, cudaMemcpyHostToDevice, g_s));
        }
#endif

        // an expert's gate / up ([n][2 F] F32 from n FP16 rows of C) and down ([n][C] from n rows of F)
        auto gate_up = [&](int e, const uint16_t* x16, int n, float* gu) {
            const uint8_t* sl = X.slot_ptrs[e];
#ifdef IK2_EXL3
            if (Ly.ty[0] == kEXL3) {   // (an EXL3 pack: gate's and up's rows decoded - the Hadamards with them - to FP16)
                ik2::exl3::reconstruct_rows(exl3_mat(Ly, sl, 0, C, F), X.w16, false, g_s);
                ik2::exl3::reconstruct_rows(exl3_mat(Ly, sl, 1, C, F), X.w16 + (size_t) F * C, false, g_s);
                gemm16(X.w16, 2 * F, C, x16, n, gu, 2 * F);
                return;
            }
#endif
            if (Ly.ty[0] == Ly.ty[1]) {
                k::decode_f16(Ly.ty[0], sl, (size_t) 2 * F * C, X.w16, g_s);
            } else {
                k::decode_f16(Ly.ty[0], sl, (size_t) F * C, X.w16, g_s);
                k::decode_f16(Ly.ty[1], sl + Ly.eb[0], (size_t) F * C, X.w16 + (size_t) F * C, g_s);
            }
            gemm16(X.w16, 2 * F, C, x16, n, gu, 2 * F);
        };
        auto down = [&](int e, const uint16_t* h16, int n, float* y) {
#ifdef IK2_EXL3
            if (Ly.ty[2] == kEXL3) ik2::exl3::reconstruct_rows(exl3_mat(Ly, X.slot_ptrs[e], 2, F, C), X.w16, false, g_s);
            else
#endif
            k::decode_f16(Ly.ty[2], X.slot_ptrs[e] + Ly.eb[0] + Ly.eb[1], (size_t) C * F, X.w16, g_s);
            gemm16(X.w16, C, F, h16, n, y, C);
        };
#ifdef IK2_EXL3
        // (an EXL3 pack, every pick's expert in VRAM, one GPU: all of a visit's experts in one gate / up and one down
        //  launch of the set kernels - each expert's rows a group, its trellis decoded as the tiles go, 64 or 128 rows a
        //  block - into rows in lg (the attention's scratch, free until the next visit), then each token's picks summed
        //  in expert order (moe_rows_combine: run_exp's order).  IK2_EXL3_GROUP=0: an expert at a time, as before.)
        static const bool x3_group = !(getenv("IK2_EXL3_GROUP") && !std::atoi(getenv("IK2_EXL3_GROUP")));
        const size_t x3_row_b = (size_t) (F + 2 * C) * 2;   // (a row's h16 and y32 in lg)
        // (and the rows rotated once into gu32 - free while the experts run: gate / up's two rotations of a row)
        const int x3_cap = (int) std::min<size_t>({(size_t) S, (X.lg_cap * 4 > 512 ? X.lg_cap * 4 - 512 : 0) / x3_row_b,
                                                    X.gu32_bytes / ((size_t) 4 * C)});
        if (x3_group && x3_set && d < 0 && !g_off && n_miss == 0 && X.x3eptr && x3_cap >= 256 &&
            (S + x3_cap - 1) / x3_cap <= 16) {
            if (X.pf_layers[l % Work::kPfRing] == l) {   // (the prefetches these experts are in, waited for)
                int b = -1;
                for (int e = 0; e < c.E; ++e)
                    if (W.cnt[e]) b = std::max(b, X.pf_bs[l % Work::kPfRing][e]);
                if (b >= 0) CU(cudaStreamWaitEvent(g_s, X.pf_evs[l % Work::kPfRing][b], 0));
            }
            for (int e = 0; e < c.E; ++e) X.x3eptr_h[ps][e] = (unsigned long long) X.slot_ptrs[e];
            CU(cudaMemcpyAsync(X.x3eptr, X.x3eptr_h[ps], (size_t) c.E * 8, cudaMemcpyHostToDevice, g_s));
            uint16_t* h16r = (uint16_t*) X.lg;                                         // [rows][F]
            float* y32r = (float*) (((uintptr_t) (h16r + (size_t) x3_cap * F) + 255) & ~(uintptr_t) 255);   // [rows][C]
            // (the sorted rows in ranges of at most x3_cap - a long chunk's do not fit lg at once: each range's experts
            //  clipped to it, its rows combined onto the ranges' before in row order - the same sums)
            const int n_rng = (S + x3_cap - 1) / x3_cap;
            for (int g = 0; g < n_rng; ++g) {
                const int R0 = g * x3_cap, R1 = std::min(S, R0 + x3_cap);
                int* bh = X.x3bnd_h[ps] + (size_t) (c.E + 1) * (g + 1);
                int max_rows = 0;
                for (int e = 0; e <= c.E; ++e) bh[e] = std::min(std::max(W.start[e], R0), R1);
                for (int e = 0; e < c.E; ++e) max_rows = std::max(max_rows, bh[e + 1] - bh[e]);
                int* bd = X.x3bnd + (size_t) (c.E + 1) * (g + 1);
                CU(cudaMemcpyAsync(bd, bh, (size_t) (c.E + 1) * 4, cudaMemcpyHostToDevice, g_s));
                ik2::exl3::SetArgs sa;
                sa.eptr = X.x3eptr, sa.lay = Ly.x3, sa.n_exp = c.E, sa.bounds = bd, sa.row0 = R0, sa.max_rows = max_rows;
                sa.n_embd = C, sa.n_ff = F, sa.gcap = c.gate_cap, sa.ucap = c.up_cap;
                sa.rot = X.gu32, sa.rows_total = R1 - R0;
                ik2::exl3::set_gate_up(sa, x32, C, X.gidx + R0, h16r, F, g_s);
                g_pf.lap(g_pf.ex[2]);
                ik2::exl3::set_down(sa, h16r, F, y32r, C, g_s);
                g_pf.lap(g_pf.ex[4]);
                rows_combine_range_kernel<<<T, 256, 0, g_s>>>(y32r, R0, R1, X.inv, X.wtr, c.K, C, X.tmp, g == 0);
                g_pf.lap(g_pf.ex[5]);
            }
            X.pf_layers[l % Work::kPfRing] = -1;
            return;
        }
#endif
        // IK2_BATCH_PREFILL=1 (one GPU, every pick's expert in VRAM, a chunk of 64 tokens or more, the scratch big
        // enough): the chunk's picks gathered once, grouped by expert; each expert's gate / up and down over its rows;
        // one SwiGLU over all of them; then each token's picks summed in expert order (moe_rows_combine: the order
        // run_exp adds them in, the same bits) - a gather, a SwiGLU and an add a chunk instead of one each an expert.
        // The rows live in lg (the attention's scratch, free until the next visit) and gu32.
        // (alesha-pro/maya-inkling-mini; AMD: its matrix-core path below)
#ifndef MAYA_USE_HIP
        static const bool batch_prefill = getenv("IK2_BATCH_PREFILL") && std::atoi(getenv("IK2_BATCH_PREFILL"));
        if (batch_prefill && d < 0 && !g_off && n_miss == 0 && T >= 64 && c.K <= 16 && C % 4 == 0 &&
            (size_t) S * (2 * std::max(C, F) + 4 * C) <= X.lg_cap * 4 && (size_t) S * 2 * F * 4 <= X.gu32_bytes) {
            if (X.pf_layers[l % Work::kPfRing] == l) {   // (the prefetches these experts are in, waited for)
                int b = -1;
                for (int e = 0; e < c.E; ++e)
                    if (W.cnt[e]) b = std::max(b, X.pf_bs[l % Work::kPfRing][e]);
                if (b >= 0) CU(cudaStreamWaitEvent(g_s, X.pf_evs[l % Work::kPfRing][b], 0));
            }
            uint16_t* rows16 = (uint16_t*) X.lg;                                      // [S][max(C, F)]: x, then h
            float* rows32 = (float*) (rows16 + (size_t) S * std::max(C, F));          // [S][C]: down's
            MAYA_LAUNCH(S, 256, g_s, gather_f16_16_kernel)(xin, X.gidx, S, C, rows16);
            for (int e : X.hit_exps)
                gate_up(e, rows16 + (size_t) W.start[e] * C, W.cnt[e], X.gu32 + (size_t) W.start[e] * 2 * F);
            k::swiglu_cap_f32(X.gu32, S, F, X.sg, X.su, c.gate_cap, c.up_cap, rows16, g_s);
            for (int e : X.hit_exps)
                down(e, rows16 + (size_t) W.start[e] * F, W.cnt[e], rows32 + (size_t) W.start[e] * C);
            k::moe_rows_combine(rows32, X.inv, X.wtr, T, c.K, C, X.tmp, g_s);
            X.pf_layers[l % Work::kPfRing] = -1;
            return;
        }
#endif
        CU(cudaMemsetAsync(X.tmp, 0, (size_t) T * C * 4, g_s));

        // Each expert: its tokens gathered, gate/up, SwiGLU, down, then added into tmp with their weights. The experts run
        // in index order whatever is cached (each waiting for its copies), so the sums' order and the result do not
        // depend on the cache. Only [T][C] of scratch: no [T * K][C] copies of the inputs or the outputs.
        auto run_exp = [&](int e) {
            const int cnt_e = W.cnt[e], st_e = W.start[e];
            if (g_prof) g_pf.lap(g_pf.experts);   // (the wait for the copy before it)
#ifdef IK2_EXL3
            if (x3_set && cnt_e <= x3_set_rows) {
                ik2::exl3::SetArgs sa;
                sa.wbase = X.slot_ptrs[e], sa.stride = Ly.slot_bytes, sa.lay = Ly.x3, sa.n_exp = 1;
                sa.bounds = X.x3bnd + e, sa.row0 = st_e, sa.max_rows = cnt_e;
                sa.n_embd = C, sa.n_ff = F, sa.gcap = c.gate_cap, sa.ucap = c.up_cap;
                ik2::exl3::set_gate_up(sa, x32, C, X.gidx + st_e, X.h16, F, g_s);
                g_pf.lap(g_pf.ex[2]);
                ik2::exl3::set_down(sa, X.h16, F, X.y32, C, g_s);
                g_pf.lap(g_pf.ex[4]);
                scatter_add_rows_kernel<<<cnt_e, 256, 0, g_s>>>(X.y32, X.gidx + st_e, X.wtr + st_e, C, X.tmp, C);
                g_pf.lap(g_pf.ex[5]);
                return;
            }
#endif
            MAYA_LAUNCH(cnt_e, 256, g_s, gather_f16_16_kernel)(xin, X.gidx + st_e, cnt_e, C, X.ex16);
            g_pf.lap(g_pf.ex[0]);
            gate_up(e, X.ex16, cnt_e, X.gu32);
            g_pf.lap(g_pf.ex[2]);
            k::swiglu_cap_f32(X.gu32, cnt_e, F, X.sg + st_e, X.su + st_e, c.gate_cap, c.up_cap, X.h16, g_s);
            down(e, X.h16, cnt_e, X.y32);
            g_pf.lap(g_pf.ex[4]);
            MAYA_LAUNCH(cnt_e, 256, g_s, scatter_add_rows_kernel)(X.y32, X.gidx + st_e, X.wtr + st_e, C, X.tmp, C);
            g_pf.lap(g_pf.ex[5]);
        };
        if (g_off) {
            // The offload path: the misses copied into the staging ring of their slot size (the decode's staging
            // slots), up to a ring ahead of the experts that read them - a slot copied again only once the expert
            // before it there has run (its event); index order kept, so the sums do not depend on the tier.
            const int pi = g_offs.pool[l];
            const auto& st = g_offs.stage[pi];
            const int ring_n = g_offs.ring_n[pi];   // (the slots from there on: the kept experts, not the ring's)
            auto& rf = g_offs.ring_free[pi];
            auto& rc = g_offs.ring_full[pi];
            int issued = 0, ring_out = 0;   // (ring_out: the ring's slots copied to, their experts not run yet)
            bool kept_new = false;
            X.miss_pos.assign(c.E, -1);
            // (the recent experts: the next miss into a kept slot whose expert's layer a token visits less often than
            //  this one - not this layer's then, and every read of it queued before now is waited for)
            auto issue_keep = [&]() {
                if (!g_offs.keep || g_offs.keep_low_at[pi] >= (int) g_offs.keep_low[pi].size()) return false;
                const int i = g_offs.keep_low[pi][(size_t) g_offs.keep_low_at[pi]];
                const int old = g_offs.keep_tag[pi][(size_t) i];
                if ((old >= 0 ? g_offs.vis[(size_t) (old / c.E)] : 0) >= g_offs.vis[(size_t) l]) return false;
                ++g_offs.keep_low_at[pi];
                const int e = X.miss_exps[issued++];
                const int r = ring_n + i;
                uint8_t* dst = st.data + (size_t) r * st.sb;
                if (cst != g_s) {
                    CU(cudaEventRecord(rf[r], g_s));
                    CU(cudaStreamWaitEvent(cst, rf[r], 0));
                }
                XC.copy_in(Ly, e, dst, cst);
                if (cst != g_s) CU(cudaEventRecord(rc[r], cst));
                if (old >= 0) g_offs.keep_loc[(size_t) old] = -1;
                g_offs.keep_tag[pi][(size_t) i] = l * c.E + e, g_offs.keep_loc[(size_t) l * c.E + e] = r;
                X.slot_ptrs[e] = dst;
                X.miss_pos[e] = r;
                return kept_new = true;
            };
            auto issue_ring = [&]() {
                const int e = X.miss_exps[issued++];
                const int r = g_offs.ring_hand[pi];
                g_offs.ring_hand[pi] = (r + 1) % ring_n;
                uint8_t* dst = st.data + (size_t) r * st.sb;
                if (cst != g_s) CU(cudaStreamWaitEvent(cst, rf[r], 0));
                XC.copy_in(Ly, e, dst, cst);
                if (cst != g_s) CU(cudaEventRecord(rc[r], cst));
                X.slot_ptrs[e] = dst;
                X.miss_pos[e] = r;
            };
            auto issue = [&]() {   // (false: the ring is full and no kept slot is this miss's)
                if (issue_keep()) return true;
                if (ring_out >= ring_n) return false;
                issue_ring(), ++ring_out;
                return true;
            };
#ifdef IK2_EXL3
            // (an EXL3 pack on the offload path: as the AMD matrix-core path below - the used experts in batches of up
            //  to half the ring's misses, the next batch's copies in flight while one runs - each batch one grouped
            //  gate / up and down of the set kernels over its rows (consecutive experts: one row range, its rows
            //  rotated once), every row at its place in lg, then one combine in expert order: the rows and the sums
            //  of every expert in VRAM, whichever experts the tier holds)
            static const bool x3_group_off = !(getenv("IK2_EXL3_GROUP") && !std::atoi(getenv("IK2_EXL3_GROUP")));
            if (x3_group_off && x3_set && d < 0 && !p1 && !px && ring_n >= 2 && X.x3eptr && S > 0 &&
                (size_t) S * (F + 2 * C) * 2 + 512 <= X.lg_cap * 4 && (size_t) S * 4 * C <= X.gu32_bytes) {
                uint16_t* h16r = (uint16_t*) X.lg;                                         // [S][F]
                float* y32r = (float*) (((uintptr_t) (h16r + (size_t) S * F) + 255) & ~(uintptr_t) 255);   // [S][C]
                const int half = std::max(1, ring_n / 2);
                std::vector<int> b_end, used;
                for (int e = 0, m = 0; e < c.E; ++e) {
                    if (!W.cnt[e]) continue;
                    if (!X.slot_ptrs[e] && m == half) b_end.push_back((int) used.size()), m = 0;
                    used.push_back(e);
                    if (!X.slot_ptrs[e]) ++m;
                }
                b_end.push_back((int) used.size());
                auto issue_batch = [&](int b) {
                    for (int i = b ? b_end[b - 1] : 0; i < b_end[b]; ++i)
                        if (!X.slot_ptrs[used[i]]) {
                            while (X.miss_exps[issued] != used[i]) ++issued;   // (index order: the next miss)
                            issue_ring();
                        }
                };
                issue_batch(0);
                for (size_t b = 0; b < b_end.size(); ++b) {
                    if (b + 1 < b_end.size()) issue_batch((int) b + 1);
                    const int i0 = b ? b_end[b - 1] : 0, i1 = b_end[b];
                    if (i1 == i0) continue;
                    unsigned long long* eh = X.x3eptr_h[ps] + (size_t) c.E * (b + 1);
                    int* bh = X.x3bnd_h[ps] + (size_t) (c.E + 1) * (b + 1);
                    const int R0 = W.start[used[i0]], R1 = W.start[used[i1 - 1] + 1];
                    int max_rows = 0;
                    for (int i = i0; i < i1; ++i) {
                        const int e = used[i];
                        const int r = X.miss_pos[e];
                        if (r >= 0 && cst != g_s) CU(cudaStreamWaitEvent(g_s, rc[r], 0));
                        max_rows = std::max(max_rows, W.cnt[e]);
                    }
                    for (int e = 0; e < c.E; ++e) eh[e] = (unsigned long long) X.slot_ptrs[e];
                    for (int e = 0; e <= c.E; ++e) bh[e] = std::min(std::max(W.start[e], R0), R1);
                    int* bd = X.x3bnd + (size_t) (c.E + 1) * (b + 1);
                    CU(cudaMemcpyAsync(X.x3eptr, eh, (size_t) c.E * 8, cudaMemcpyHostToDevice, g_s));
                    CU(cudaMemcpyAsync(bd, bh, (size_t) (c.E + 1) * 4, cudaMemcpyHostToDevice, g_s));
                    ik2::exl3::SetArgs sa;
                    sa.eptr = X.x3eptr, sa.lay = Ly.x3, sa.n_exp = c.E, sa.bounds = bd, sa.row0 = R0, sa.max_rows = max_rows;
                    sa.n_embd = C, sa.n_ff = F, sa.gcap = c.gate_cap, sa.ucap = c.up_cap;
                    sa.rot = X.gu32, sa.rows_total = R1 - R0;
                    ik2::exl3::set_gate_up(sa, x32, C, X.gidx + R0, h16r + (size_t) R0 * F, F, g_s);
                    ik2::exl3::set_down(sa, h16r + (size_t) R0 * F, F, y32r + (size_t) R0 * C, C, g_s);
                    if (cst != g_s)
                        for (int i = i0; i < i1; ++i)
                            if (X.miss_pos[used[i]] >= 0) CU(cudaEventRecord(rf[X.miss_pos[used[i]]], g_s));
                }
                k::moe_rows_combine(y32r, X.inv, X.wtr, T, c.K, C, X.tmp, g_s);
                if (n_miss) CU(cudaMemsetAsync(st.tag, 0xff, (size_t) ring_n * 4, g_s));   // (no decode copy left there)
                X.pf_layers[l % Work::kPfRing] = -1;
                return;
            }
#endif
#ifdef MAYA_USE_HIP
            if (d < 0 && ring_n >= 2 && k::experts_rdna_available(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, F)) {
                // (AMD matrix cores, as the resident path's prompt: the layer's experts in batches of up to half the
                //  ring's misses - the next batch's copies in flight while one runs - each tile one expert's rows, so
                //  the same sums as with every expert in VRAM; one combine at the end in expert order)
                RdnaMoe& R = rdna_moe(S, c.E, C, F);
                int* th = R.tiles_h[ps];
                const int half = std::max(1, ring_n / 2);
                int n32 = 0, n64 = 0;
                for (int e = 0; e < c.E; ++e) n32 += (W.cnt[e] + 31) / 32, n64 += (W.cnt[e] + 63) / 64;
                const int tr = k::experts_rdna_tile_rows(n32, n64);
                std::vector<int> b_end;   // (batch b: the used experts [b_end[b-1], b_end[b]) of `used`)
                std::vector<int> used;
                for (int e = 0, m = 0; e < c.E; ++e) {
                    if (!W.cnt[e]) continue;
                    if (!X.slot_ptrs[e] && m == half) b_end.push_back((int) used.size()), m = 0;
                    used.push_back(e);
                    if (!X.slot_ptrs[e]) ++m;
                }
                b_end.push_back((int) used.size());
                auto issue_batch = [&](int b) {
                    for (int i = b ? b_end[b - 1] : 0; i < b_end[b]; ++i)
                        if (!X.slot_ptrs[used[i]]) {
                            while (X.miss_exps[issued] != used[i]) ++issued;   // (index order: the next miss)
                            issue_ring();
                        }
                };
                MAYA_LAUNCH(S, 256, g_s, gather_f16_16_kernel)(xin, X.gidx, S, C, R.x16);
                issue_batch(0);
                int nt = 0;
                for (size_t b = 0; b < b_end.size(); ++b) {
                    if (b + 1 < b_end.size()) issue_batch((int) b + 1);
                    const int i0 = b ? b_end[b - 1] : 0, nt0 = nt;
                    int e_lo = c.E, e_hi = -1;
                    for (int i = i0; i < b_end[b]; ++i) {
                        const int e = used[i];
                        const int r = X.miss_pos[e];
                        if (r >= 0 && cst != g_s) CU(cudaStreamWaitEvent(g_s, rc[r], 0));
                        R.eptr_h[ps][e] = X.slot_ptrs[e];
                        e_lo = std::min(e_lo, e), e_hi = std::max(e_hi, e);
                        for (int m0 = 0; m0 < W.cnt[e]; m0 += tr, ++nt)
                            th[4 * nt] = e, th[4 * nt + 1] = W.start[e] + m0, th[4 * nt + 2] = std::min(tr, W.cnt[e] - m0),
                            th[4 * nt + 3] = 0;
                    }
                    if (nt == nt0) continue;
                    CU(cudaMemcpyAsync(R.tiles + (size_t) 4 * nt0, th + (size_t) 4 * nt0, (size_t) (nt - nt0) * 16,
                                       cudaMemcpyHostToDevice, g_s));
                    CU(cudaMemcpyAsync(R.eptr + e_lo, R.eptr_h[ps] + e_lo, (size_t) (e_hi - e_lo + 1) * sizeof(void*),
                                       cudaMemcpyHostToDevice, g_s));
                    k::experts_rdna_gu(R.eptr, R.tiles + (size_t) 4 * nt0, nt - nt0, Ly.ty[0], Ly.eb[0], R.x16, C, F,
                                       X.sg, X.su, c.gate_cap, c.up_cap, R.h16, g_s);
                    k::experts_rdna_down(R.eptr, R.tiles + (size_t) 4 * nt0, nt - nt0, Ly.ty[2], Ly.eb[0] + Ly.eb[1],
                                         R.h16, C, F, R.y32, g_s);
                    if (cst != g_s)
                        for (int i = i0; i < b_end[b]; ++i)
                            if (X.miss_pos[used[i]] >= 0) CU(cudaEventRecord(rf[X.miss_pos[used[i]]], g_s));
                }
                k::moe_rows_combine(R.y32, X.inv, X.wtr, T, c.K, C, X.tmp, g_s);
                if (n_miss) CU(cudaMemsetAsync(st.tag, 0xff, (size_t) ring_n * 4, g_s));   // (no decode copy left there)
                X.pf_layers[l % Work::kPfRing] = -1;
                return;
            }
#endif
#ifdef MAYA_USE_SYCL
            {
                // (on the oneMKL path the matrix engines take these products faster: off there unless asked for)
                static const int xe_tiles = getenv("IK2_XE_TILES") ? std::atoi(getenv("IK2_XE_TILES"))
                                            : maya::sycl_compat::gemm_forms() != 8;
                static const int xe_avg = getenv("IK2_XE_TILES_AVG") ? std::atoi(getenv("IK2_XE_TILES_AVG")) : 48;
                int n_used = 0;
                for (int e = 0; e < c.E; ++e) n_used += W.cnt[e] > 0;
                if (xe_tiles && d < 0 && !p1 && !px && ring_n >= 2 && n_used && S <= n_used * xe_avg &&
                    Ly.ty[0] == k::kNVFP4 && Ly.ty[1] == k::kNVFP4 && Ly.ty[2] == k::kNVFP4 && C % 64 == 0 &&
                    F % 64 == 0 && c.K <= 16 && (size_t) S * (6 * (size_t) C + 2 * (size_t) F) <= X.lg_cap * 4 &&
                    (size_t) S * 2 * F * 4 <= X.gu32_bytes) {
                    // (a group = the used experts up to half the ring's misses, the next group's copies in flight
                    //  while one runs; the rows live in lg - the attention's scratch, free until the next visit)
                    uint16_t* x16 = (uint16_t*) X.lg;                 // [S][C]
                    uint16_t* h16 = x16 + (size_t) S * C;             // [S][F]
                    float* y32 = (float*) (h16 + (size_t) S * F);     // [S][C]
                    XeMoe& R = xe_moe((size_t) S + c.E);
                    XeTile* th = R.host[ps].data();
                    const int half = std::max(1, ring_n / 2);
                    std::vector<int> b_end, used;
                    for (int e = 0, m = 0; e < c.E; ++e) {
                        if (!W.cnt[e]) continue;
                        if (!X.slot_ptrs[e] && m == half) b_end.push_back((int) used.size()), m = 0;
                        used.push_back(e);
                        if (!X.slot_ptrs[e]) ++m;
                    }
                    b_end.push_back((int) used.size());
                    auto issue_batch = [&](int b) {
                        for (int i = b ? b_end[b - 1] : 0; i < b_end[b]; ++i)
                            if (!X.slot_ptrs[used[i]]) {
                                while (X.miss_exps[issued] != used[i]) ++issued;   // (index order: the next miss)
                                issue_ring();
                            }
                    };
                    MAYA_LAUNCH(S, 256, g_s, gather_f16_16_kernel)(xin, X.gidx, S, C, x16);
                    issue_batch(0);
                    XC.t_up += now() - tu;
                    int nt = 0;
                    for (size_t b = 0; b < b_end.size(); ++b) {
                        if (b + 1 < b_end.size()) issue_batch((int) b + 1);
                        const int i0 = b ? b_end[b - 1] : 0, i1 = b_end[b], nt0 = nt;
                        if (i0 == i1) continue;
                        int seg[4];
                        for (int cl = 0; cl < 3; ++cl) {   // (tiles of up to 4, 8 and 16 rows: a launch each)
                            seg[cl] = nt;
                            for (int i = i0; i < i1; ++i) {
                                const int e = used[i];
                                for (int m0 = 0; m0 < W.cnt[e]; m0 += 16) {
                                    const int n = std::min(16, W.cnt[e] - m0);
                                    if ((n <= 4 ? 0 : n <= 8 ? 1 : 2) != cl) continue;
                                    th[nt].w = X.slot_ptrs[e], th[nt].row0 = W.start[e] + m0, th[nt].n = n, ++nt;
                                }
                            }
                        }
                        seg[3] = nt;
                        for (int i = i0; i < i1; ++i) {
                            const int r = X.miss_pos[used[i]];
                            if (r >= 0 && cst != g_s) CU(cudaStreamWaitEvent(g_s, rc[r], 0));
                        }
                        CU(cudaMemcpyAsync(R.dev + nt0, th + nt0, (size_t) (nt - nt0) * sizeof(XeTile),
                                           cudaMemcpyHostToDevice, g_s));
                        const int r_lo = W.start[used[i0]], r_n = W.start[used[i1 - 1]] + W.cnt[used[i1 - 1]] - r_lo;
                        auto prod = [&](size_t w_off, int NR, int KD, const uint16_t* xs, float* ys) {
                            const int gx = (NR + 255) / 256;
                            if (seg[1] > seg[0])
                                MAYA_LAUNCH(dim3(gx, seg[1] - seg[0]), 256, g_s, xe_tile_prod_kernel<4>)(
                                    R.dev + seg[0], w_off, NR, KD, xs, ys, NR);
                            if (seg[2] > seg[1])
                                MAYA_LAUNCH(dim3(gx, seg[2] - seg[1]), 256, g_s, xe_tile_prod_kernel<8>)(
                                    R.dev + seg[1], w_off, NR, KD, xs, ys, NR);
                            if (seg[3] > seg[2])
                                MAYA_LAUNCH(dim3(gx, seg[3] - seg[2]), 256, g_s, xe_tile_prod_kernel<16>)(
                                    R.dev + seg[2], w_off, NR, KD, xs, ys, NR);
                        };
                        prod(0, 2 * F, C, x16, X.gu32);
                        k::swiglu_cap_f32(X.gu32 + (size_t) r_lo * 2 * F, r_n, F, X.sg + r_lo, X.su + r_lo, c.gate_cap,
                                          c.up_cap, h16 + (size_t) r_lo * F, g_s);
                        prod(Ly.eb[0] + Ly.eb[1], C, F, h16, y32);
                        if (cst != g_s)
                            for (int i = i0; i < i1; ++i)
                                if (X.miss_pos[used[i]] >= 0) CU(cudaEventRecord(rf[X.miss_pos[used[i]]], g_s));
                    }
                    MAYA_LAUNCH(T, 256, g_s, xe_rows_combine_kernel)(y32, X.inv, X.wtr, c.K, C, X.tmp);
                    if (n_miss) CU(cudaMemsetAsync(st.tag, 0xff, (size_t) ring_n * 4, g_s));   // (no decode copy left there)
                    return;
                }
            }
#endif
            while (issued < n_miss && issue()) {}
            XC.t_up += now() - tu;
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e] || (p1 && p1skip[e])) continue;
                if (px && g_pfx_own[e] > 0) {   // (another GPU ran it: its rows in and added here, in index order)
                    pfx_exp(M, Ly, l, e, W.cnt[e], W.start[e]);
                    pfx_take(X, e, W.cnt[e], W.start[e], C);
                    continue;
                }
                const int r = X.miss_pos[e];
                if (r >= 0 && cst != g_s) CU(cudaStreamWaitEvent(g_s, rc[r], 0));
                run_exp(e);
                if (r >= 0) {
                    if (cst != g_s) CU(cudaEventRecord(rf[r], g_s));
                    if (r < ring_n) --ring_out;
                    while (issued < n_miss && issue()) {}
                }
            }
            if (n_miss) CU(cudaMemsetAsync(st.tag, 0xff, (size_t) ring_n * 4, g_s));   // (no decode copy left there)
            if (kept_new)   // (the kept slots' new experts: their tags, for the tokens' plans)
                CU(cudaMemcpyAsync(st.tag + ring_n, g_offs.keep_tag[pi].data(), g_offs.keep_tag[pi].size() * 4,
                                   cudaMemcpyHostToDevice, g_s));
            return;
        }
        const bool pf = X.pf_layers[l % Work::kPfRing] == l;
#ifdef MAYA_USE_HIP
        if (d < 0 && k::experts_rdna_available(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, F)) {
            // (AMD matrix cores: all the layer's experts in one launch each for gate / up and down, then each token's
            //  picks summed in expert order - so every copy and prefetch they read is waited for first)
            if (pf) {
                int b = -1;
                for (int e = 0; e < c.E; ++e)
                    if (W.cnt[e]) b = std::max(b, X.pf_bs[l % Work::kPfRing][e]);
                if (b >= 0) CU(cudaStreamWaitEvent(g_s, X.pf_evs[l % Work::kPfRing][b], 0));
            }
            if (n_miss > 0 && cst != g_s) CU(cudaStreamWaitEvent(g_s, X.miss_ev[n_batches - 1], 0));
            RdnaMoe& R = rdna_moe(S, c.E, C, F);
            int* th = R.tiles_h[ps];
            int nt = 0;
            int n32 = 0, n64 = 0;
            for (int e = 0; e < c.E; ++e) n32 += (W.cnt[e] + 31) / 32, n64 += (W.cnt[e] + 63) / 64;
            const int tr = k::experts_rdna_tile_rows(n32, n64);
            for (int e = 0; e < c.E; ++e) {
                R.eptr_h[ps][e] = W.cnt[e] ? X.slot_ptrs[e] : nullptr;
                for (int m0 = 0; m0 < W.cnt[e]; m0 += tr, ++nt)
                    th[4 * nt] = e, th[4 * nt + 1] = W.start[e] + m0, th[4 * nt + 2] = std::min(tr, W.cnt[e] - m0),
                    th[4 * nt + 3] = 0;
            }
            CU(cudaMemcpyAsync(R.tiles, th, (size_t) nt * 16, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(R.eptr, R.eptr_h[ps], (size_t) c.E * sizeof(void*), cudaMemcpyHostToDevice, g_s));
            MAYA_LAUNCH(S, 256, g_s, gather_f16_16_kernel)(xin, X.gidx, S, C, R.x16);
            k::experts_rdna_gu(R.eptr, R.tiles, nt, Ly.ty[0], Ly.eb[0], R.x16, C, F, X.sg, X.su, c.gate_cap,
                               c.up_cap, R.h16, g_s);
            k::experts_rdna_down(R.eptr, R.tiles, nt, Ly.ty[2], Ly.eb[0] + Ly.eb[1], R.h16, C, F, R.y32, g_s);
            k::moe_rows_combine(R.y32, X.inv, X.wtr, T, c.K, C, X.tmp, g_s);
            X.pf_layers[l % Work::kPfRing] = -1;
            return;
        }
#endif
        X.miss_pos.assign(c.E, -1);
        for (int m = 0; m < n_miss; ++m) X.miss_pos[X.miss_exps[m]] = m;
        int pf_waited = -1, miss_waited = -1;
        for (int e = 0; e < c.E; ++e) {
            if (!W.cnt[e] || (d >= 0 && ep_owner(l, e) != d)) continue;
            if (pf && X.pf_bs[l % Work::kPfRing][e] >= 0 && X.pf_bs[l % Work::kPfRing][e] > pf_waited)
                CU(cudaStreamWaitEvent(g_s, X.pf_evs[l % Work::kPfRing][pf_waited = X.pf_bs[l % Work::kPfRing][e]], 0));
            if (X.miss_pos[e] >= 0 && cst != g_s && X.miss_pos[e] / Work::kMissBatch > miss_waited)
                CU(cudaStreamWaitEvent(g_s, X.miss_ev[miss_waited = X.miss_pos[e] / Work::kMissBatch], 0));
            run_exp(e);
        }
        X.pf_layers[l % Work::kPfRing] = -1;
    };
    if (g_ep) {   // GPU 1's experts on GPU 1 (the input over, its sums back), GPU 0's meanwhile
        CU(cudaEventRecord(g_ep_x, g_s));
        use_dev(1);
        Work& X1 = dev_work(1);
        CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
        CU(cudaMemcpyPeerAsync(X1.xq16_sup, 1, xq16, 0, (size_t) T * C * 2, g_s));
        exec(1, X1, dev_cache(1), X1.xq16_sup);
        CU(cudaEventRecord(g_ep_done, g_s));
        use_dev(0);
        exec(0, W, EC, xq16);
        CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
        CU(cudaMemcpyPeerAsync(W.y32, 0, X1.tmp, 1, (size_t) T * C * 4, g_s));
        k::add(W.tmp, W.y32, (size_t) T * C, W.tmp, g_s);
    } else if (g_tp) {
        // tensor-parallel experts: (1) each GPU its half of every expert's h into tp_h (GPU 1 with the input copied
        // over), (2) the halves swapped, (3) each GPU its half of the output rows, GPU 1's columns copied to GPU 0
        const int Fd = F / 2, Cd = C / 2;
        auto tp_gu = [&](int d, Work& X, ExpertCache& XC, const uint16_t* xin) {
            const uint64_t tick = ++XC.tick;
            const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
            X.hit_exps.clear();
            X.miss_exps.clear();
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) {
                    X.slot_ptrs[e] = nullptr;
                    continue;
                }
                if (XC.has(l, e)) {
                    X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
                    X.hit_exps.push_back(e);
                } else {
                    X.slot_ptrs[e] = nullptr;
                    X.miss_exps.push_back(e);
                }
            }
            for (int e : X.miss_exps) X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
            const int n_miss = (int) X.miss_exps.size();
            const int n_batches = (n_miss + Work::kMissBatch - 1) / Work::kMissBatch;
            for (int b = 0; b < n_batches; ++b) {
                const int b0 = b * Work::kMissBatch, b1 = std::min(n_miss, b0 + Work::kMissBatch);
                for (int m = b0; m < b1; ++m) XC.copy_in(Ly, X.miss_exps[m], X.slot_ptrs[X.miss_exps[m]], cst);
                if (cst != g_s) CU(cudaEventRecord(X.miss_ev[b], cst));
            }
            CU(cudaMemcpyAsync(X.gidx, gidx, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.sg, sg, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.su, su, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.wtr, wtr, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            size_t o0, b0g, o1, b1u;
            tp_part(Ly, d, 0, o0, b0g);
            tp_part(Ly, d, 1, o1, b1u);
            const bool pf = X.pf_layers[l % Work::kPfRing] == l;
            X.miss_pos.assign(c.E, -1);
            for (int m = 0; m < n_miss; ++m) X.miss_pos[X.miss_exps[m]] = m;
            int pf_waited = -1, miss_waited = -1;
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) continue;
                if (pf && X.pf_bs[l % Work::kPfRing][e] >= 0 && X.pf_bs[l % Work::kPfRing][e] > pf_waited)
                    CU(cudaStreamWaitEvent(g_s, X.pf_evs[l % Work::kPfRing][pf_waited = X.pf_bs[l % Work::kPfRing][e]], 0));
                if (X.miss_pos[e] >= 0 && cst != g_s && X.miss_pos[e] / Work::kMissBatch > miss_waited)
                    CU(cudaStreamWaitEvent(g_s, X.miss_ev[miss_waited = X.miss_pos[e] / Work::kMissBatch], 0));
                const int cnt_e = W.cnt[e], st_e = W.start[e];
                const uint8_t* sl = X.slot_ptrs[e];
                MAYA_LAUNCH(cnt_e, 256, g_s, gather_f16_16_kernel)(xin, X.gidx + st_e, cnt_e, C, X.ex16);
                if (Ly.ty[0] == Ly.ty[1]) {
                    k::decode_f16(Ly.ty[0], sl, (size_t) 2 * Fd * C, X.w16, g_s);
                } else {
                    k::decode_f16(Ly.ty[0], sl, (size_t) Fd * C, X.w16, g_s);
                    k::decode_f16(Ly.ty[1], sl + b0g, (size_t) Fd * C, X.w16 + (size_t) Fd * C, g_s);
                }
                gemm16(X.w16, 2 * Fd, C, X.ex16, cnt_e, X.gu32, 2 * Fd);
                k::swiglu_cap_f32(X.gu32, cnt_e, Fd, X.sg + st_e, X.su + st_e, c.gate_cap, c.up_cap, X.h16, g_s);
                CU(cudaMemcpy2DAsync(X.tp_h + (size_t) st_e * F + (size_t) d * Fd, (size_t) F * 2, X.h16, (size_t) Fd * 2,
                                     (size_t) Fd * 2, cnt_e, cudaMemcpyDeviceToDevice, g_s));
            }
            X.pf_layers[l % Work::kPfRing] = -1;
            CU(cudaEventRecord(g_tp_h[d], g_s));
        };
        auto tp_dn = [&](int d, Work& X, const Work& O) {
            // the other GPU's half of h in, then this GPU's rows of down for every expert
            CU(cudaStreamWaitEvent(g_s, g_tp_h[1 - d], 0));
            CU(cudaMemcpy2DAsync(X.tp_h + (size_t) (1 - d) * Fd, (size_t) F * 2, O.tp_h + (size_t) (1 - d) * Fd,
                                 (size_t) F * 2, (size_t) Fd * 2, S, cudaMemcpyDefault, g_s));
            CU(cudaMemsetAsync(X.tmp, 0, (size_t) T * C * 4, g_s));
            size_t o, b0g, b1u;
            tp_part(Ly, d, 0, o, b0g);
            tp_part(Ly, d, 1, o, b1u);
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) continue;
                const int cnt_e = W.cnt[e], st_e = W.start[e];
                k::decode_f16(Ly.ty[2], X.slot_ptrs[e] + b0g + b1u, (size_t) Cd * F, X.w16, g_s);
                gemm16(X.w16, Cd, F, X.tp_h + (size_t) st_e * F, cnt_e, X.y32, Cd);
                MAYA_LAUNCH(cnt_e, 256, g_s, scatter_add_rows_kernel)(X.y32, X.gidx + st_e, X.wtr + st_e, Cd,
                                                               X.tmp + (size_t) d * Cd, C);
            }
        };
        Work& X1 = dev_work(1);
        CU(cudaEventRecord(g_ep_x, g_s));
        use_dev(1);
        CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
        CU(cudaMemcpyPeerAsync(X1.xq16_sup, 1, xq16, 0, (size_t) T * C * 2, g_s));
        tp_gu(1, X1, dev_cache(1), X1.xq16_sup);
        use_dev(0);
        tp_gu(0, W, EC, xq16);
        use_dev(1);
        tp_dn(1, X1, W);
        CU(cudaEventRecord(g_ep_done, g_s));
        use_dev(0);
        tp_dn(0, W, X1);
        CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
        CU(cudaMemcpy2DAsync(W.tmp + Cd, (size_t) C * 4, X1.tmp + Cd, (size_t) C * 4, (size_t) Cd * 4, T,
                             cudaMemcpyDefault, g_s));
    } else {
        exec(-1, W, EC, xq16);
        if (px) pfx_end();
        if (p1) {
            if (g_prof) g_pf.lap(g_pf.experts);
            pf1_add(W, T, C);
            g_pf.lap(g_pf.p1w);
        }
    }
    g_pf.lap(g_pf.experts);
    t_exp += now() - te0;
    conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
    conv_write(W.tmp, Ly.h_mlp, Ly.sc_mlp, T, C, r_in, h_out);
}

void run_head(const Model& M, int T, bool all_logits, OutMode out_mode, int nb, const float* h_in, Work& W,
              std::vector<float>& logits_out, std::vector<int>* argmax_out) {
    const Config& c = M.c;
    const int C = c.C;
    const size_t TC = (size_t) T * C;
    g_pf.start();
    if (out_mode != OutMode::kNone || g_taps) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + (size_t) i * W.blk_ld * C;
        st.st[nb] = h_in;
        if (out_mode != OutMode::kNone && (all_logits || T == 1)) {
            k::RmsOuts outs{};
            outs.w[0] = M.out_norm;
            outs.y16[0] = W.x16;
            outs.y32[0] = (g_taps || g_dense_q8) ? W.xq : nullptr;
            k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            if (g_taps)
                CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        } else {
            k::attn_res(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, W.tmp, g_s);
            k::rms(W.tmp, M.out_norm, T, C, c.eps, W.xq, g_s);
            if (g_taps)
                CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TC * 4, cudaMemcpyDeviceToDevice, g_s));
            if (out_mode != OutMode::kNone) k::to_f16(W.xq + (size_t) (T - 1) * C, (size_t) C, W.x16, g_s);
        }
        if (out_mode != OutMode::kNone) {
            const int t0 = all_logits ? 0 : T - 1, nt = T - t0;
            if (out_mode == OutMode::kArgmax) {
                argmax_out->resize(nt);
                for (int i = 0; i < nt; i += 16) {
                    const int n = std::min(16, nt - i);
                    matmul(M.out_w, W.xq + (size_t) (t0 + i) * C, W.x16 + (size_t) i * C, n, W.logits, c.n_rows);
                    if (n == 1) k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d + i, g_s);
                    else k::argmax_rows(W.logits, c.n_rows, n, c.n_vocab, W.argmax_d + i, g_s);
                }
                CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) nt * 4, cudaMemcpyDeviceToHost, g_s));
                CU(cudaStreamSynchronize(g_s));
                for (int i = 0; i < nt; ++i) (*argmax_out)[i] = W.argmax_h[i];
            } else {
                for (int i = 0; i < nt; i += 16) {   // (W.logits holds 16 rows)
                    const int n = std::min(16, nt - i);
                    matmul(M.out_w, W.xq + (size_t) (t0 + i) * C, W.x16 + (size_t) i * C, n, W.logits, c.n_rows);
                    k::softcap(W.logits, (size_t) n * c.n_rows, c.logit_cap, g_s);
                    const size_t at = logits_out.size();
                    logits_out.resize(at + (size_t) n * c.n_vocab);
                    CU(cudaMemcpy2DAsync(logits_out.data() + at, (size_t) c.n_vocab * 4, W.logits,
                                         (size_t) c.n_rows * 4, (size_t) c.n_vocab * 4, n, cudaMemcpyDeviceToHost,
                                         g_s));
                }
                CU(cudaStreamSynchronize(g_s));
            }
        }
    }
    g_pf.lap(g_pf.rest);
}

// ---- the resident token path
// When the cache holds every expert of the model (Inkling-2-Mini on a 24 GB card) none is ever missing or evicted, so
// an expert's blocks are found on the device (Layer::tab_blob) and a token needs nothing from the host between its
// embedding and its logits: no routing round trip a layer, no table upload.  The position is read on the device too
// (W.pos), so a token's launches do not change from one token to the next and are replayed as one CUDA graph.  The
// dense weights are the GGUF's blocks (IK2_DENSE=q8, the default when the experts fit), one product a launch.
uint16_t* g_draft_head16 = nullptr;   // (the drafter's FP16 copy of a head kept as blocks other than Q8_0; else null)
bool g_fast = false;        // set at load: every expert resident, one GPU, the dense weights as blocks (IK2_FAST=0: no)
bool g_fast_want = false;
bool g_graph = true;        // IK2_GRAPH=0: the resident path's launches one by one
bool g_block = true;        // IK2_BLOCK=0: a verify window through forward() instead of the block path
int g_attn_mma = 1;         // a token's attention on the tensor cores (IK2_ATTN_MMA=0: the scalar kernels; 2: the
                            // layers without a window only)
int g_mma_split = 1;        // its blocks a K / V head (k::attn_decode_mma_blocks: the device filled once)
struct FastGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};
FastGraph g_fgraph[4];      // by OutMode
bool g_graph_full = false;  // the card has no device memory left for one more graph: no new ones, the launches go one by one
// G's capture has ended: its graph instantiated.  False when the card has no device memory left for it (a graph's
// executable holds device memory, and --parallel records one a set of conversations): then G stays empty, no graph is
// recorded after it, and the caller launches its kernels itself - the same kernels, one by one
bool graph_exec(FastGraph& G) {
    size_t fr = 0, tot = 0;
    const bool low = cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr < ((size_t) 256 << 20);
    if (!low) {
        const cudaError_t e = cudaGraphInstantiate(&G.exec, G.graph, 0);
        if (e == cudaSuccess) return true;
        if (e != cudaErrorMemoryAllocation) CU(e);
        (void) cudaGetLastError();
    }
    cudaGraphDestroy(G.graph);
    G.graph = nullptr, G.exec = nullptr;
    if (!g_graph_full)
        std::fprintf(stderr, "maya-ik2: no device memory left for more CUDA graphs: the other steps run one by one\n");
    g_graph_full = true;
    return false;
}
int g_fgraph_slot = 0;   // (--parallel: the conversation bound to the visits (g_slot_cur above), the one g_fgraph holds)
bool g_fgraph_abl = false, g_bgraph_abl = false;   // (--ablate: the projection the graphs were recorded with)

#ifdef IK2_EXL3
// an EXL3 layer's experts as the exact kernels read them
k::OffX3 off_x3(const Layer& Ly) {
    k::OffX3 o{};
    for (int r = 0; r < 3; ++r)
        o.suh[r] = Ly.x3.suh[r], o.svh[r] = Ly.x3.svh[r], o.tr[r] = Ly.x3.trellis[r], o.k2[r] = Ly.x3.k2[r];
    return o;
}
#endif
// the exact kernels of a layer's experts (ik2_exact.h's - an EXL3 pack's: ik2_exact_x3.h's), slots of cls 0
void off_gu_x(const Layer& Ly, const Config& c, const uint8_t* const* blob, const int* cls, int K, const float* x,
              const float* sg, const float* su, float* h, cudaStream_t s) {
#ifdef IK2_EXL3
    if (Ly.ty[0] == kEXL3) return k::off_gate_up_x3(blob, cls, K, off_x3(Ly), x, c.C, c.F, sg, su, c.gate_cap, c.up_cap, h, s);
#endif
    k::off_gate_up_x(blob, cls, K, Ly.ty[0], Ly.eb[0], x, c.C, c.F, sg, su, c.gate_cap, c.up_cap, h, s);
}
void off_dn_x(const Layer& Ly, const Config& c, const uint8_t* const* blob, const int* cls, int K, const float* h,
              float* y, cudaStream_t s) {
#ifdef IK2_EXL3
    if (Ly.ty[0] == kEXL3) return k::off_down_x3(blob, cls, K, off_x3(Ly), h, c.C, c.F, y, s);
#endif
    k::off_down_x(blob, cls, K, Ly.ty[2], Ly.eb[0] + Ly.eb[1], h, c.C, c.F, y, s);
}
// ---- two GPUs (--gpus 2, the split): GPU 0 runs the offload path (the dense weights, the K / V cache, every prompt,
// its tier of the experts, the misses fetched from host memory); GPU 1 holds the next experts by the profile's picks a
// byte and runs a token's picks of them.  A token's MoE: x and the router's logits go over, GPU 1 routes them with its
// own table (the same kernel and inputs: the same picks in the same slots), runs the ones it holds with the token
// path's kernels and sends its rows back; GPU 0's table marks those experts k::kHeldElsewhere, so its kernels leave
// their rows for two_take_rows to fill in before moe_combine_conv.  Every row is the token path's own, summed in the
// same order: the answers do not depend on which GPU holds an expert (on two GPUs of one kind, one GPU's answers).
// A prompt runs on GPU 0 alone (the offload path's streamed experts, index order), so it does not either.
// --gpus N (three or more): GPUs 1 .. N-1 each a TwoGpu of its own (g_peer, device order), each holding a further share
// of the experts - the next by the profile's picks, as many as its free memory holds - and running a token's picks of
// them as GPU 1 does; GPU 0's table marks all of them kHeldElsewhere and takes each GPU's rows by its mark (k::HeldBy,
// g_hold_d: which GPU holds an expert).  The same rows in the same order: the answers of one GPU and of two.
struct TwoGpu {
    bool want = false, on = false;
    int dev = 1;
    cudaStream_t s = nullptr;
    cudaEvent_t ev_x = nullptr;        // (GPU 0's stream: x and the logits ready)
    cudaEvent_t ev_y = nullptr;        // (GPU 1's stream: its rows ready)
    std::vector<uint8_t> own;          // [n_layer * E]: 1 - GPU 1 holds the expert
    std::vector<const uint8_t**> tab;  // per layer, on GPU 1: its experts' blocks, null for the others
    std::vector<float*> sc[3], bias;   // per layer, on GPU 1: the experts' scales, the router's bias
    float *xq = nullptr, *rlog = nullptr, *sg = nullptr, *su = nullptr, *wt = nullptr, *y32 = nullptr, *gu32 = nullptr;
    int *route_d = nullptr, *tok = nullptr, *inv = nullptr;
    const uint8_t** blob = nullptr;
    uint16_t* h16 = nullptr;
    float* y_in = nullptr;             // (on GPU 0: GPU 1's rows)
    // (a verify window's share, on GPU 1: its tokens' x and limbs, the picks, group_route's arrays)
    float* wx = nullptr;
    uint16_t* wlimbs = nullptr;
    int *wroute = nullptr, *wn = nullptr, *wtok = nullptr, *wrow = nullptr;
    const uint8_t** wblob = nullptr;
    // (IK2_PEER_DIRECT_SIGNAL=1: the hand-off through host memory both map - a ring of k::MailLayout slots and the visits'
    //  numbers in its words; two_send_mail.  CUDA, NVIDIA sm_70 and newer.)
    bool mail = false;
    unsigned char* mail_h = nullptr;   // the ring: pinned host memory
    unsigned char* mail_d0 = nullptr;  // its bytes as GPU 0 addresses them
    unsigned char* mail_d1 = nullptr;  // ... as GPU 1 does
    float* rcv = nullptr;              // on GPU 1: a visit's x and logits, copied in from the slot
    k::MailLayout ml;
    unsigned long long visits = 0;    // the visits handed over; their numbers are the low 32 bits (T.n)
    unsigned n = 0;                    // the last visit's number: a slot's words are compared with it
    cudaEvent_t ev_mail = nullptr;     // GPU 0's stream, after a visit's message: GPU 1's stream waits it
    gpulink::Links link;
    int n_exp = 0;
    size_t bytes = 0;
    // (g_pfetch: its share of the misses, fetched over its own link from the pinned experts - ftab: the token path's
    //  table, tab's blocks plus kFetchHere for the experts it fetches; its staging a slot size, as GPU 0's)
    std::vector<const uint8_t**> ftab;
    std::vector<k::OffStage> stage;
    k::OffFetch* fl = nullptr;
    k::OffCount* cnt = nullptr;
    int n_fetch_own = 0;
    // (lane parity on the split, IK2_LANE set: its picks in ik2_exact.h's sums too - the exact kernels' h and classes)
    float* hx = nullptr;
    int* cls = nullptr;
    // (an EXL3 pack: a window's h [S][F] and its groups as win_experts takes them - exl3_groups_kernel's)
    float* x3h = nullptr;
    unsigned long long* x3grp = nullptr;
    // (the look-ahead, g_ahead: its stream for the next visit's likely misses, the predicted picks GPU 0 sends - two,
    //  a visit's parity each - its copies' list, events after its own fetch and after the look-ahead's copies)
    cudaStream_t as = nullptr;
    int* atop[2] = {nullptr, nullptr};
    k::OffFetch* afl = nullptr;
    cudaEvent_t ev_af = nullptr, ev_ad = nullptr;
    bool apend = false;
};
// (a peer's table: an expert it fetches into its staging when a token picks it - off_peer_plan's mark)
const uint8_t* const kFetchHere = (const uint8_t*) (uintptr_t) 2;
constexpr int kMaxPeers = 7;   // (--gpus 8 at most: a mark is a byte, the peers' rows one take each)
TwoGpu g_peer[kMaxPeers];      // the split's GPUs after GPU 0, those holding experts first (g_n_peer of them)
TwoGpu& g_two = g_peer[0];     // (the split: g_two.want / .on; GPU 1's own fields where there is one other GPU)
int g_peer_want = 1;           // --gpus N: N - 1 GPUs beside GPU 0
int g_n_peer = 0;              // the ones that hold experts (two_setup)
std::vector<uint8_t> g_held;   // [n_layer * E]: 1 + the index in g_peer of the GPU that holds the expert, 0 none
uint8_t* g_hold_d = nullptr;   // GPU 0: g_held, with two or more peers only (k::HeldBy; null: GPU 1's as ever)
constexpr int kTwoWin = 8;   // a verify window's tokens at most (kBlockMax)
// The split's misses on every GPU's link (IK2_SPLIT_FETCH, on by default where it applies): each expert in host memory
// only is fetched, when a token picks it, by one GPU of the split - GPU 0 or a peer, over that GPU's own PCIe link - and
// run there with the same kernels on the same bytes, so its row is the one GPU 0 would make (GPUs of one kind: mode A's
// answers, wherever an expert is fetched).  g_fby [n_layer * E]: 1 + the peer that fetches it, 0 GPU 0 (or held);
// g_fhold_d (GPU 0, 2+ peers): g_held with the fetched ones added, the token path's takes.  Windows and prompts keep
// g_held (a verify window fetches its misses on GPU 0, a prompt streams them there).
bool g_pfetch = false;
std::vector<uint8_t> g_fby;
// The split's misses in parts (IK2_PART, on by default where it applies: mode A, every GPU fetching, the experts'
// kernels the plain ones - not the NVFP4 tensor cores' - and every layer's rows dividing evenly).  An expert in host
// memory only is fetched by EVERY GPU of the split when a token picks it, each its part of the rows over its own link
// (GPU d of nf: the gate and up rows of h [d F/nf, (d+1) F/nf), the down rows of y [d C/nf, (d+1) C/nf)), so one miss
// takes every link at once (a third of its wait on 3 GPUs).  Each GPU's gate_up on its part's rows gives its part of
// h (the same kernel, a row's sum the whole expert's); the parts go to every GPU (h [K][F] each), each GPU's down rows
// on the whole h give its part of y, GPU 0 takes the parts into the pick's row: every value the one GPU 0 would make
// (GPUs of one kind), mode A's answers.  g_fby: kPartBy for those experts; g_fhold_d: kPartBy, the part rows' take.
constexpr uint8_t kPartBy = 0xFE;
// (a verify window's misses in parts too - IK2_PART_WIN, on with IK2_PART: the same rows of every pick, a window's
//  picks at most kOffWin; its part groups' copies in kPartWinFl lists)
constexpr int kPartRows = kOffWin > k::kOffMaxK ? kOffWin : k::kOffMaxK;
constexpr int kPartWinFl = (kOffWin + k::kOffMaxK - 1) / k::kOffMaxK;
struct PartGpu {   // a GPU's side of it (GPU 0's in g_mpart.g0, a peer's in g_mpart.peer[p])
    const uint8_t** pblob = nullptr;   // [kOffMaxK] the part picks' slots (null: not a part pick)
    const uint8_t** pwblob = nullptr;  // [kOffWin] a window's part groups' slots (null: not a part group)
    uint16_t* hpart = nullptr;         // [kPartRows][F / nf] its part of h
    uint16_t* hfull = nullptr;         // [kPartRows][F] every part
    float* ypart = nullptr;            // [kPartRows][C / nf] its part of y
    k::OffFetch* fl = nullptr;
    k::OffFetch* flw = nullptr;        // [kPartWinFl] a window's
    k::OffCount* cnt = nullptr;
    cudaStream_t cs = nullptr;         // (its copies, beside the whole experts' kernels)
    cudaEvent_t ev_pl = nullptr, ev_cp = nullptr, ev_h = nullptr;
    // (its part slots: the staging's bytes in slots a part's size - 1 / nf of an expert, nf times as many - their own
    //  tags; on GPU 0 the plans' guard frees them once a prompt's ring wrote those bytes: k::kPartGuard)
    std::vector<k::OffStage> st;
};
struct PartState {
    bool on = false;
    bool win = false;                  // (IK2_PART_WIN: a verify window's misses in parts too)
    int nf = 0, Fd = 0, Cd = 0;
    std::vector<int> wcap;             // [pool] a window's part groups at most (every GPU's part slots, kOffWin)
    int blocks = 0;                    // the part copies' grid (IK2_PART_BLOCKS): beside the experts' kernels
    PartGpu g0;
    PartGpu peer[kMaxPeers];
    // a layer's part d: its ranges, and the part slot's gate | up | down offsets
    struct Lay {
        std::vector<k::OffPart> part;   // [nf]
        size_t eb0 = 0, off_down = 0, bytes = 0;
    };
    std::vector<Lay> lay;              // [n_layer]
};
PartState g_mpart;
// Lane parity on the split (with --gpus 2 or more): every GPU's rows in ik2_exact.h's sums (the exact kernels, also for
// the experts the other GPUs hold), GPU 0's share of the misses fetched or on the CPU lane as on one GPU - the answers
// of one GPU's lane parity, wherever an expert runs.  IK2_LANE unset (auto): the engine's choice, as on one GPU - lane
// parity where the split's estimate (split_lane_us: the PC's own calibration, then the fetch and lane times measured
// with every link copying) says it is the faster; =1 / fetch / cpu: by hand; =0: mode A.  (AMD: never.)
bool split_lane_asked() {
#ifdef MAYA_USE_HIP
    return false;
#else
    const char* le = getenv("IK2_LANE");
    return le && *le && std::string(le) != "0";
#endif
}
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
// (Windows with an NVIDIA card, #1320: the split was made before the experts left in RAM were pinned - the load's
//  IK2_SPLIT_EARLY block.  Mode A then, as with split_unpin_plan's layout: the split's GPUs were set up before the
//  decode mode was chosen)
bool g_split_early = false;
#endif
bool split_lane_ok() {   // (the split may decode in lane parity: asked, or left to the engine's choice)
#ifdef MAYA_USE_HIP
    return false;
#else
#ifdef _WIN32
    if (g_split_early) return false;
#endif
    const char* le = getenv("IK2_LANE");
    return !(le && *le && std::string(le) == "0");
#endif
}
bool g_split_lane_auto = false;   // (the split's mode left to split_lane_us' estimates: IK2_LANE unset)
// A token's expected expert time on the split (us, its layers' visits summed), mode A or lane parity: in each layer
// the share of the profile's picks each GPU holds (own [n_layer][nf]: GPU 0's tier, then each peer's) and the rest in
// host memory (ram [n_layer]); the misses K x ram dealt evenly over the GPUs that fetch (fetch [nf]: an expert's copy
// time, <= 0: that GPU fetches none), in lane parity part of them on the CPU lane first (lat + n x cpu, the count that
// ends soonest); a GPU's experts after its copies, the resident kernels taken as twice as fast as the exact ones (gpu:
// an expert's exact time) - lane_estimate's model, a layer at a time, the slowest GPU's end.
// (Inkling 2 Small on 2x V100, 256K context: the estimate's lane parity measured 11.8 tok/s on --bench against mode
//  A's parts 9.6, though mode A ran faster at an 8K context and its IQ kernels are ~4x the exact ones - a measured
//  mode-A kernel figure here picked A there, so it is not used)
double split_lane_us(bool lane, const std::vector<double>& own, const std::vector<double>& ram,
                     const std::vector<int>& visits, int K, const std::vector<double>& fetch, double cpu, double lat,
                     double gpu) {
    const int nf = (int) fetch.size(), nl = (int) ram.size();
    int n_fetch = 0;
    for (double f : fetch) n_fetch += f > 0;
    double tot = 0;
    for (int l = 0; l < nl; ++l) {
        const double nm = K * ram[l];
        double best = 1e30;
        for (int n = 0; n <= (lane ? (int) std::ceil(nm) : 0); ++n) {
            const double nc = std::min<double>(n, nm), m = n_fetch ? (nm - nc) / n_fetch : 0.0;
            double t = nc > 0 ? lat + nc * cpu : 0.0;
            for (int f = 0; f < nf; ++f) {
                const double mf = fetch[f] > 0 ? m : 0.0;
                t = std::max(t, mf * fetch[f] + (K * own[(size_t) l * nf + f] + mf) * (lane ? gpu : 0.5 * gpu));
            }
            best = std::min(best, t);
        }
        tot += visits[l] * best;
    }
    return tot;
}
// (split_lane_us' shares, a layer's picks by the profile: GPU 0's tier (tier [n_layer * E]), each peer's (where [i]:
//  1 + the peer, 0 none - g_held), the rest in host memory; nf = 1 + g_n_peer)
void split_shares(const Model& M, const std::vector<char>& tier, const std::vector<double>& value,
                  const std::vector<uint8_t>& where, std::vector<double>& own, std::vector<double>& ram, int nf) {
    const Config& c = M.c;
    own.assign((size_t) c.n_layer * nf, 0.0), ram.assign(c.n_layer, 0.0);
    for (int l = 0; l < c.n_layer; ++l) {
        double tot = 0;
        for (int e = 0; e < c.E; ++e) {
            const size_t i = (size_t) l * c.E + e;
            const double v = value.empty() ? 1.0 : value[i] + 1.0;
            tot += v;
            if (tier[i]) own[(size_t) l * nf] += v;
            else if (where[i] && where[i] < nf) own[(size_t) l * nf + where[i]] += v;
            else ram[l] += v;
        }
        for (int f = 0; f < nf; ++f) own[(size_t) l * nf + f] /= tot;
        ram[l] /= tot;
    }
}
void split_shares(const Model& M, const std::vector<char>& tier, const std::vector<double>& value,
                  std::vector<double>& own, std::vector<double>& ram) {
    split_shares(M, tier, value, g_held, own, ram, 1 + g_n_peer);
}
size_t two_room(int cls0, bool whole_gib, size_t* free_out);
// The split's tier order before the tier is planned (a looped model, IK2_LANE unset, the PC's calibration kept): each
// order's split worked out by bytes - GPU 0's budget, then each other GPU's room, in that order (lane parity's whole
// layers, or mode A's picks a byte), the rest in host memory - and split_lane_us of each with the calibration's
// figures (mode A: GPU 0 fetching alone or every GPU, IK2_SPLIT_FETCH's rule; lane parity: GPU 0 and its lane); the
// lane's order where it is the faster.
bool split_order_lane(const Model& M, size_t budget, const k::LaneCost& cal, const std::vector<double>& value) {
    const Config& c = M.c;
    const int nE = c.n_layer * c.E;
    if (value.size() != (size_t) nE) return false;
    std::vector<size_t> room{budget};
    CU(cudaSetDevice(0));
    const int cls0 = k::arch_class();
    bool one_kind = true;
    for (int d = 1; d <= std::min(g_peer_want, kMaxPeers); ++d) {
        CU(cudaSetDevice(d));
        one_kind = one_kind && k::arch_class() == cls0;
        room.push_back(two_room(cls0, false, nullptr));
    }
    CU(cudaSetDevice(0));
    const int nf = (int) room.size();
    std::vector<int> visits(c.n_layer, 0);
    for (const auto& Vi : M.V) ++visits[Vi.l];
    std::vector<size_t> sb(c.n_layer);
    for (int l = 0; l < c.n_layer; ++l) sb[l] = M.L[l].slot_bytes;
    const char* pf = getenv("IK2_SPLIT_FETCH");
    const bool all_fetch = one_kind && !(pf && *pf && !std::atoi(pf));
    std::vector<double> fe(nf, all_fetch ? cal.fetch[0] : 0.0), fe0(nf, 0.0);   // (lane parity: GPU 0 fetches alone)
    fe[0] = fe0[0] = cal.fetch[0];
    double t[2];
    for (int lane = 0; lane < 2; ++lane) {
        std::vector<int> order;
        if (lane) order = ik2::tier::layer_order(visits, sb, value, c.E);
        else {
            order.resize(nE);
            for (int i = 0; i < nE; ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return (value[a] + 1.0) / (double) sb[a / c.E] > (value[b] + 1.0) / (double) sb[b / c.E];
            });
        }
        std::vector<char> tier(nE, 0);
        std::vector<uint8_t> where(nE, 0);
        int f = 0;
        size_t used = 0;
        for (int i : order) {
            while (f < nf && used + sb[i / c.E] > room[f]) ++f, used = 0;
            if (f == nf) break;
            used += sb[i / c.E];
            if (f == 0) tier[i] = 1;
            else where[i] = (uint8_t) f;
        }
        std::vector<double> own, ram;
        split_shares(M, tier, value, where, own, ram, nf);
        t[lane] = split_lane_us(lane == 1, own, ram, visits, c.K, lane ? fe0 : fe, cal.cpu[0], cal.lat, cal.gpu[0]);
    }
    std::printf("tier order (the split): %s (a token's experts ~%.1f ms in lane parity with whole layers, ~%.1f ms in "
                "mode A by picks a byte; the PC's calibration)\n", t[1] < 0.95 * t[0] ? "whole layers" : "picks a byte",
                t[1] / 1000.0, t[0] / 1000.0);
    return t[1] < 0.95 * t[0];
}
uint8_t* g_fhold_d = nullptr;

// The look-ahead (IK2_AHEAD=n, n the predicted picks, 0 off): at a token's visit, the next visit's router on this
// visit's MoE input (its own weights and bias, k::route's top n) says which experts that visit will likely pick; each
// GPU that fetches some of them (GPU 0, or a peer of the split for its share) copies them into its staging on a side
// stream after its own copies of this visit, under the next visit's number (k::off_ahead_plan), and that visit's plan
// finds them there by tag.  The same bytes and kernels wherever an expert sits: the answers do not change, only when
// a copy happens.  Mode A only (lane parity keeps its own plan); a peer only with peer copies both ways.
struct Ahead {
    bool on = false;
    int n = 0;                    // the predicted picks a visit
    cudaStream_t s = nullptr;     // GPU 0's side stream
    cudaEvent_t ev_x = nullptr, ev_top = nullptr, ev_f = nullptr, ev_d = nullptr;
    float* rlog = nullptr;        // the next visit's router logits on this visit's input
    int* top = nullptr;           // [16] the predicted picks
    float* w = nullptr;           // [16] (k::route's weights: unused)
    k::OffFetch* fl = nullptr;
    bool pend = false;            // GPU 0: a look-ahead for this visit is on its way (the plan waits ev_d)
    int nl = -1, par = 0;         // this visit's: the next visit's layer (-1: none), the visit's parity (atop)
#ifdef MAYA_USE_SYCL
    // (Intel: the look-ahead's copies issued by the host on a queue of their own - the card's copy engine runs them
    //  beside the kernels, where a copy kernel on a second queue waits its turn behind them: B580, 128 MiB beside a
    //  kernel 9.7 ms against 13.1.  The plan's list sits in memory the host reads; the host takes it once the plan
    //  has run (ev_p), at the next visit, with that visit's attention and router already queued.)
    bool host = false;
    cudaStream_t cq = nullptr;    // the copies' queue
    cudaEvent_t ev_p = nullptr;   // the look-ahead's plan done
    size_t sb = 0;                // its slot size
#endif
};
Ahead g_ahead;
#ifdef MAYA_USE_SYCL
// the look-ahead's copies of the visit before (its plan's list), on the copies' queue; ev_d: all of them done
void ahead_host_copies() {
    CU(cudaEventSynchronize(g_ahead.ev_p));
    const k::OffFetch& fl = *g_ahead.fl;
    for (int j = 0; j < fl.n; ++j)
        CU(cudaMemcpyAsync(fl.dst[j], fl.src[j], g_ahead.sb, cudaMemcpyHostToDevice, g_ahead.cq));
    CU(cudaEventRecord(g_ahead.ev_d, g_ahead.cq));
}
// Intel, a token's misses copied by the host (the default on Windows, one GPU, mode A; IK2_HFETCH=0: the copy kernel as
// before).  The card's copy engine takes a host copy beside the kernels, where a copy kernel waits its turn, so after
// a visit's plan its picks are split in two lists (k::off_fetch_split), the experts in VRAM already run at once, the
// host reads the plan's list, issues the copies on a queue of their own and the fetched experts run when these are
// in.  An expert's rows are its own (W.h16 / W.y32 by pick) and the experts' kernels skip a null pick, so every row
// is the row the one launch gave and the sums after are the same: the same tokens.
// The look-ahead with it (IK2_AHEAD=n, 4 when not set, 0 off): a second queue's kernels only run when the main queue
// stands still, so the predictor and its plan go on the main queue, the host takes the look-ahead's list with the
// visit's own and issues its copies behind them; the next visit's plan waits for them (g_ahead.ev_d) as before.
struct HFetch {
    bool on = false;
    bool ahead = false;                              // the look-ahead in line (hfetch_setup)
    cudaStream_t cq = nullptr;                       // the copies' queue
    cudaEvent_t ev_p = nullptr, ev_c = nullptr;      // the plan's lists written; a visit's copies in
    k::OffFetch* hl = nullptr;                       // the plan's list in host memory
    const uint8_t** held = nullptr;                  // [K] the picks in VRAM already
    const uint8_t** got = nullptr;                   // [K] the fetched picks
};
HFetch g_hf;
bool hfetch_want() {
    const char* e = getenv("IK2_HFETCH");
#ifdef _WIN32
    const bool on = !(e && !std::atoi(e));
#else   // (Linux through WSL2: the host's wait a visit costs more there than the copies save - B580, decode -11%,
        //  the same tokens: IK2_HFETCH=1 for it, off when not set)
    const bool on = e && std::atoi(e);
#endif
    return on && g_off && !g_lane && !g_mpart.on && !g_two.want && !g_two.on && !g_offs.stage.empty();
}
void hfetch_experts(const Config& c, const Layer& Ly, const Work& W, const uint8_t* const* blob) {
    k::experts_gate_up_swiglu(blob, W.tok, c.K, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq, c.C, c.F, W.sg, W.su, c.gate_cap,
                              c.up_cap, W.h16, g_s);
    k::experts_down(blob, c.K, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, c.C, c.F, W.y32, g_s);
}
// a visit after its plan (sb_ahead: the look-ahead's plan for the next visit is queued too, its slot size)
void hfetch_visit(const Config& c, const Layer& Ly, const Work& W, size_t sb_ahead) {
    k::off_fetch_split(W.blob, c.K, g_offs.fl, g_hf.held, g_hf.got, g_hf.hl, g_s);
    CU(cudaEventRecord(g_hf.ev_p, g_s));
    hfetch_experts(c, Ly, W, g_hf.held);
    CU(cudaEventSynchronize(g_hf.ev_p));
    const int n = g_hf.hl->n;
    for (int j = 0; j < n; ++j)
        CU(cudaMemcpyAsync(g_hf.hl->dst[j], g_hf.hl->src[j], Ly.slot_bytes, cudaMemcpyHostToDevice, g_hf.cq));
    if (n > 0) {
        CU(cudaEventRecord(g_hf.ev_c, g_hf.cq));
        CU(cudaStreamWaitEvent(g_s, g_hf.ev_c, 0));
        hfetch_experts(c, Ly, W, g_hf.got);
    }
    const int n_ahead = sb_ahead ? g_ahead.fl->n : 0;
    for (int j = 0; j < n_ahead; ++j)
        CU(cudaMemcpyAsync(g_ahead.fl->dst[j], g_ahead.fl->src[j], sb_ahead, cudaMemcpyHostToDevice, g_hf.cq));
    if (n_ahead > 0) {
        CU(cudaEventRecord(g_ahead.ev_d, g_hf.cq));
        g_ahead.pend = true;
    }
}
#endif
// (the slots a look-ahead may mark in a pool: 2 cap + K <= st.n keeps both plans' clocks a free slot)
int ahead_cap(const k::OffStage& st, int K) { return std::min({g_ahead.n, k::kOffMaxK, std::max(0, (st.n - K) / 2)}); }

// (which of peer p's rows a take fills: top - GPU 0's picks of layer l; every kHeldElsewhere row with one peer;
//  tok: the token path's take - with g_pfetch the rows of the experts p fetches too)
k::HeldBy held_by(const Config& c, int l, const int* top, int p, bool tok = false) {
    const uint8_t* h = tok && g_fhold_d ? g_fhold_d : g_hold_d;
    if (!h) return {};
    return k::HeldBy{top, h + (size_t) l * c.E, p + 1};
}

// a peer's share of a token's misses (g_pfetch, on its stream after route_token): found in its staging or fetched
void peer_fetch(const Model& M, int l, TwoGpu& T, const uint8_t** blob, const int* top) {
    if (!g_pfetch || T.stage.empty()) return;
    const Layer& Ly = M.L[l];
    if (T.apend) {   // (the look-ahead's copies for it)
        CU(cudaStreamWaitEvent(T.s, T.ev_ad, 0));
        T.apend = false;
    }
    k::off_peer_plan(blob, top, M.c.K, l * M.c.E, g_offs.host[l], Ly.slot_bytes, T.stage[g_offs.pool[l]], T.fl, T.cnt,
                     kFetchHere, T.s);
    k::off_fetch_copy(T.fl, Ly.slot_bytes, g_offs.blocks, T.s);
    const int nl = g_ahead.nl;   // (the look-ahead: its share of the next visit's likely misses, after its own copies)
    if (!g_ahead.on || nl < 0 || !T.as) return;
    const Layer& Ln = M.L[nl];
    const k::OffStage& sn = T.stage[g_offs.pool[nl]];
    const int cap = ahead_cap(sn, M.c.K);
    if (cap <= 0) return;
    CU(cudaEventRecord(T.ev_af, T.s));
    CU(cudaStreamWaitEvent(T.as, T.ev_af, 0));
    CU(cudaStreamWaitEvent(T.as, g_ahead.ev_top, 0));
    k::off_ahead_plan(T.ftab[nl], kFetchHere, T.atop[g_ahead.par], g_ahead.n, nl * M.c.E, g_offs.host[nl],
                      Ln.slot_bytes, sn, T.afl, T.cnt, cap, T.as);
    k::off_fetch_copy(T.afl, Ln.slot_bytes, g_offs.blocks, T.as);
    CU(cudaEventRecord(T.ev_ad, T.as));
    T.apend = true;
}

// IK2_PART, a visit on GPU d of the split (0: GPU 0, p + 1: peer p; stream s, its current device), after route_token:
// (1) the part picks' slots, their parts' copies on G.cs, the whole experts on s beside them, then its part of h once
// the copies are in (G.ev_h); (2) once every GPU's (1) is queued: every part of h in, its down rows of the part picks.
void part_one(const Model& M, int l, int d, PartGpu& G, cudaStream_t s, const uint8_t** blob, const int* top,
              const int* tok, const float* x, const float* sg, const float* su, uint16_t* h16, float* y32,
              const k::OffStage& st) {
    const Config& c = M.c;
    const Layer& Ly = M.L[l];
    const PartState::Lay& P = g_mpart.lay[l];
    k::off_part_plan(blob, top, c.K, c.n_layer * c.E + l * c.E, g_offs.host[l], g_offs.tab ? 0 : Ly.slot_bytes, st, G.fl,
                     G.cnt, kFetchHere, G.pblob, P.bytes, s, d ? nullptr : g_offs.stage[g_offs.pool[l]].tag);
    CU(cudaEventRecord(G.ev_pl, s));
    CU(cudaStreamWaitEvent(G.cs, G.ev_pl, 0));
    k::off_fetch_copy_part(G.fl, P.part[d], g_mpart.blocks, G.cs);
    CU(cudaEventRecord(G.ev_cp, G.cs));
    k::experts_gate_up_swiglu(blob, tok, c.K, Ly.ty[0], Ly.ty[1], Ly.eb[0], x, c.C, c.F, sg, su, c.gate_cap, c.up_cap,
                              h16, s);
    k::experts_down(blob, c.K, Ly.ty[2], Ly.eb[0] + Ly.eb[1], h16, c.C, c.F, y32, s);
    CU(cudaStreamWaitEvent(s, G.ev_cp, 0));
    k::experts_gate_up_swiglu(G.pblob, tok, c.K, Ly.ty[0], Ly.ty[1], P.eb0, x, c.C, g_mpart.Fd, sg, su, c.gate_cap,
                              c.up_cap, G.hpart, s);
    CU(cudaEventRecord(G.ev_h, s));
}
// IK2_PART with the look-ahead (IK2_AHEAD=n): after this visit's part copies on G.cs, the next visit's likely picks'
// parts (pred: the router of that visit on this visit's input) found or copied there under that visit's number - the
// next plan waits ev (after this plan), the next copies queue behind these on G.cs, so its gate_up's wait covers them.
void part_ahead(const Model& M, int d, PartGpu& G, const uint8_t* const* tab_n, const int* pred,
                const std::vector<k::OffStage>& stage, k::OffFetch* fl, cudaEvent_t ev, bool& pend, bool have) {
    const int nl = g_ahead.nl;
    if (!g_ahead.on || nl < 0 || !have || !tab_n) return;
    const Config& c = M.c;
    const Layer& Ln = M.L[nl];
    const k::OffStage& sn = stage[g_offs.pool[nl]];
    const int cap = ahead_cap(sn, c.K);
    if (cap <= 0) return;
    CU(cudaStreamWaitEvent(G.cs, g_ahead.ev_top, 0));
    k::off_ahead_plan(tab_n, kFetchHere, pred, g_ahead.n, c.n_layer * c.E + nl * c.E, g_offs.host[nl],
                      g_offs.tab ? 0 : Ln.slot_bytes, sn, fl, G.cnt, cap, G.cs);
    CU(cudaEventRecord(ev, G.cs));
    pend = true;
    k::off_fetch_copy_part(fl, g_mpart.lay[nl].part[d], g_mpart.blocks, G.cs);
}
void part_two(const Model& M, int l, int d, PartGpu& G, cudaStream_t s) {
    const Config& c = M.c;
    const Layer& Ly = M.L[l];
    const int Fd = g_mpart.Fd;
    k::OffPtrs src{};
    for (int j = 0; j < g_mpart.nf; ++j) {
        const PartGpu& O = j ? g_mpart.peer[j - 1] : g_mpart.g0;
        if (j != d) CU(cudaStreamWaitEvent(s, O.ev_h, 0));
        src.p[j] = O.hpart;
    }
    k::part_gather_h(src, g_mpart.nf, c.K, Fd, c.F, G.hfull, s);   // (the parts read where they are: peer access)
    k::experts_down(G.pblob, c.K, Ly.ty[2], g_mpart.lay[l].off_down, G.hfull, g_mpart.Cd, c.F, G.ypart, s);
}

// GPU 1's share of a token's MoE (after GPU 0's router GEMV on g_s): x and the logits over, routed and run there
void two_send(const Model& M, int l, Work& W, bool exp_tc, TwoGpu& T) {
    const Config& c = M.c;
    const Layer& Ly = M.L[l];
    const int C = c.C;
    std::string err;
    CU(cudaEventRecord(T.ev_x, g_s));
    CU(cudaSetDevice(T.dev));
    CU(cudaStreamWaitEvent(T.s, T.ev_x, 0));
    if (T.link.all_peer) {   // (tested peer copies both ways: plain device copies, ones a CUDA graph holds)
        CU(cudaMemcpyAsync(T.xq, W.xq, (size_t) C * 4, cudaMemcpyDeviceToDevice, T.s));
        CU(cudaMemcpyAsync(T.rlog, W.rlog, (size_t) c.E * 4, cudaMemcpyDeviceToDevice, T.s));
    } else if (!T.link.copy(0, g_s, W.xq, 1, T.s, T.xq, (size_t) C * 4, T.s, err) ||
               !T.link.copy(0, g_s, W.rlog, 1, T.s, T.rlog, (size_t) c.E * 4, T.s, err)) {
        die(err);
    }
    int* rtop = T.route_d;
    float* rw = (float*) (T.route_d + c.K);
    k::route_token(T.rlog, T.bias[l], c.E, c.K, c.route_scale, T.ftab.empty() ? T.tab[l] : T.ftab[l], T.sc[0][l],
                   T.sc[1][l], T.sc[2][l], rtop, rw, T.blob, T.tok, T.inv, T.sg, T.su, T.wt, T.s, T.xq, C,
                   exp_tc ? (uint16_t*) T.gu32 : nullptr);
    if (g_mpart.on) {   // (its parts of the misses and its whole experts; the rest in two_send_part once GPU 0's are queued)
        const int p = (int) (&T - g_peer);
        PartGpu& G = g_mpart.peer[p];
        if (T.apend) {   // (the look-ahead's plan for this visit done before this one's)
            CU(cudaStreamWaitEvent(T.s, T.ev_ad, 0));
            T.apend = false;
        }
        part_one(M, l, p + 1, G, T.s, T.blob, rtop, T.tok, T.xq, T.sg, T.su, T.h16, T.y32, G.st[g_offs.pool[l]]);
        part_ahead(M, p + 1, G, T.ftab.empty() ? nullptr : T.ftab[std::max(0, g_ahead.nl)], T.atop[g_ahead.par],
                   G.st, T.afl, T.ev_ad, T.apend, T.as != nullptr);
        CU(cudaSetDevice(0));
        return;
    }
    peer_fetch(M, l, T, T.blob, rtop);
    if (g_lane) {   // (lane parity on the split: every row in ik2_exact.h's sums, wherever its expert runs)
        off_gu_x(Ly, c, T.blob, T.cls, c.K, T.xq, T.sg, T.su, T.hx, T.s);
        off_dn_x(Ly, c, T.blob, T.cls, c.K, T.hx, T.y32, T.s);
#ifdef IK2_EXL3
    } else if (Ly.ty[0] == kEXL3) {   // (an EXL3 pack: GPU 0's token kernels - the picks it does not hold skipped)
        exl3_experts(Ly, c, T.blob, T.xq, T.y32, T.s);
#endif
    } else if (exp_tc) {
        k::experts_gate_up_swiglu_mma(T.blob, c.K, Ly.eb[0], (const uint16_t*) T.gu32, C, c.F, T.sg, T.su, c.gate_cap,
                                      c.up_cap, T.h16, T.s);
        k::experts_down_mma(T.blob, c.K, Ly.eb[0] + Ly.eb[1], T.h16, C, c.F, T.y32, T.s);
    } else {
        k::experts_gate_up_swiglu(T.blob, T.tok, c.K, Ly.ty[0], Ly.ty[1], Ly.eb[0], T.xq, C, c.F, T.sg, T.su, c.gate_cap,
                                  c.up_cap, T.h16, T.s);
        k::experts_down(T.blob, c.K, Ly.ty[2], Ly.eb[0] + Ly.eb[1], T.h16, C, c.F, T.y32, T.s);
    }
    CU(cudaEventRecord(T.ev_y, T.s));
#if defined(_WIN32)
    if (!g_graph) (void) cudaStreamQuery(T.s);   // (Windows + AMD start queued work only at a host wait)
#endif
    CU(cudaSetDevice(0));
}
// IK2_PART: peer p's second step (every part of h in, its down rows of the part picks), then its rows ready (ev_y)
void two_send_part(const Model& M, int l, int p) {
    TwoGpu& T = g_peer[p];
    CU(cudaSetDevice(T.dev));
    part_two(M, l, p + 1, g_mpart.peer[p], T.s);
    CU(cudaEventRecord(T.ev_y, T.s));
#if defined(_WIN32)
    if (!g_graph) (void) cudaStreamQuery(T.s);
#endif
    CU(cudaSetDevice(0));
}
// GPU 1's rows in place of the picks it ran (on g_s, after GPU 0's own experts): over, then taken
void two_take(const Model& M, Work& W, int l, int p) {
    const Config& c = M.c;
    TwoGpu& T = g_peer[p];
    std::string err;
    CU(cudaStreamWaitEvent(g_s, T.ev_y, 0));
    if (T.link.all_peer) CU(cudaMemcpyAsync(T.y_in, T.y32, (size_t) c.K * c.C * 4, cudaMemcpyDeviceToDevice, g_s));
    else if (!T.link.copy(1, T.s, T.y32, 0, g_s, T.y_in, (size_t) c.K * c.C * 4, g_s, err)) die(err);
    CU(cudaSetDevice(0));
    k::two_take_rows(W.blob, T.y_in, c.K, c.C, W.y32, g_s, held_by(c, l, W.route_d, p, true));
}

#if !defined(MAYA_GPU_PORTABLE)
// (IK2_PEER_DIRECT_SIGNAL=1: the same visit, its hand-off through host memory both map, without a copy - k::mail_send,
// mail_recv, mail_publish, two_take_rows_mail.  GPU 0 writes x and the logits into the ring's slot; GPU 1's stream,
// woken by an event once they are, copies the bytes in, routes and runs its picks as above and writes their rows into
// the slot; GPU 0 takes the rows only where it has a pick of GPU 1's - a visit without one (most: GPU 1 holds the
// experts the profile picks rarely) waits for nothing at all.)
void two_send_mail(const Model& M, int l, Work& W, bool exp_tc, TwoGpu& T) {
    const Config& c = M.c;
    const Layer& Ly = M.L[l];
    const int C = c.C;
    int* rtop = T.route_d;
    float* rw = (float*) (T.route_d + c.K);
    // (the numbers are the visits' low 32 bits, so they wrap: the visit that used the slot last is then visits - kMailSlots
    //  as well - 0 only on the first turn)
    const unsigned long long v = ++T.visits;
    const unsigned n = T.n = (unsigned) v;
    const size_t off = (n % k::kMailSlots) * T.ml.slot;
    unsigned char* d0 = T.mail_d0 + off;
    unsigned char* d1 = T.mail_d1 + off;
    k::mail_send(W.xq, W.rlog, C, c.E, (float*) (d0 + T.ml.x), (const unsigned*) (d0 + T.ml.freed),
                 n, v > (unsigned long long) k::kMailSlots ? (unsigned) (v - k::kMailSlots) : 0u,
                 (unsigned*) (T.mail_d0 + T.ml.err), g_s);
    CU(cudaEventRecord(T.ev_mail, g_s));   // (GPU 1's stream after the message: woken by the event, not polling for it)
    CU(cudaSetDevice(T.dev));
    CU(cudaStreamWaitEvent(T.s, T.ev_mail, 0));
    float* const xq = T.rcv;
    float* const rlog = T.rcv + C;
    k::mail_recv((const float*) (d1 + T.ml.x), C, c.E, xq, rlog, (unsigned*) (d1 + T.ml.freed), n, T.s);
    k::route_token(rlog, T.bias[l], c.E, c.K, c.route_scale, T.ftab.empty() ? T.tab[l] : T.ftab[l], T.sc[0][l], T.sc[1][l],
                   T.sc[2][l], rtop, rw, T.blob, T.tok, T.inv, T.sg, T.su, T.wt, T.s, xq, C,
                   exp_tc ? (uint16_t*) T.gu32 : nullptr);
    peer_fetch(M, l, T, T.blob, rtop);
    if (g_lane) {
        off_gu_x(Ly, c, T.blob, T.cls, c.K, xq, T.sg, T.su, T.hx, T.s);
        off_dn_x(Ly, c, T.blob, T.cls, c.K, T.hx, T.y32, T.s);
#ifdef IK2_EXL3
    } else if (Ly.ty[0] == kEXL3) {
        exl3_experts(Ly, c, T.blob, xq, T.y32, T.s);
#endif
    } else if (exp_tc) {
        k::experts_gate_up_swiglu_mma(T.blob, c.K, Ly.eb[0], (const uint16_t*) T.gu32, C, c.F, T.sg, T.su, c.gate_cap, c.up_cap,
                                      T.h16, T.s);
        k::experts_down_mma(T.blob, c.K, Ly.eb[0] + Ly.eb[1], T.h16, C, c.F, T.y32, T.s);
    } else {
        k::experts_gate_up_swiglu(T.blob, T.tok, c.K, Ly.ty[0], Ly.ty[1], Ly.eb[0], xq, C, c.F, T.sg, T.su, c.gate_cap, c.up_cap,
                                  T.h16, T.s);
        k::experts_down(T.blob, c.K, Ly.ty[2], Ly.eb[0] + Ly.eb[1], T.h16, C, c.F, T.y32, T.s);
    }
    k::mail_publish(T.blob, T.y32, c.K, C, (float*) (d1 + T.ml.rows), (unsigned*) (d1 + T.ml.rows_word), n, T.s);
#if defined(_WIN32)
    (void) cudaStreamQuery(T.s);
#endif
    CU(cudaSetDevice(0));
}
void two_take_mail(const Model& M, Work& W, int l, int p) {
    const Config& c = M.c;
    TwoGpu& T = g_peer[p];
    unsigned char* d0 = T.mail_d0 + (T.n % k::kMailSlots) * T.ml.slot;
    k::two_take_rows_mail(W.blob, (const float*) (d0 + T.ml.rows), (const unsigned*) (d0 + T.ml.rows_word), T.n, c.K, c.C, W.y32,
                          (unsigned*) (T.mail_d0 + T.ml.err), g_s, held_by(c, l, W.route_d, p, true));
}
#endif
// (IK2_PEER_DIRECT_SIGNAL=1: a hand-off's wait that ran out of time is seen once the token's work is done - never an answer from
// rows that are not there)
void two_mail_check() {
#if !defined(MAYA_GPU_PORTABLE)
    for (int p = 0; p < g_n_peer; ++p) {
        const TwoGpu& T = g_peer[p];
        if (!T.mail) continue;
        const unsigned n = *reinterpret_cast<volatile unsigned*>(T.mail_h + T.ml.err);
        if (n)
            die("two GPUs, the hand-off through host memory (IK2_PEER_DIRECT_SIGNAL=1): visit " + std::to_string(n) +
                " waited more than " + std::to_string(k::kMailWaitNs / 1000000) + " ms for GPU " + std::to_string(T.dev) +
                " - its work stopped or failed; the answers would not be its rows");
    }
#endif
}
// ---- IK2_PF_GPU1=1 (two GPUs): the experts a prompt chunk needs that GPU 0's tier lacks run on GPU 1, which holds
// them: the chunk's input over (through pinned host memory - no peer access between these cards), each expert's tokens
// gathered, run with the same kernels as GPU 0's prompt path, summed into one [T][C] buffer, which comes back and is
// added to GPU 0's.  GPU 0 meanwhile runs the experts of its tier.  (The sums' order differs from the one GPU's:
// the rows of the experts are added in two parts.)
struct Pf1 {
    int cap = 0, C = 0, F = 0, K = 0;
    cudaStream_t s = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t ev_in = nullptr, ev_done = nullptr;
    uint16_t *x16 = nullptr, *ex16 = nullptr, *w16 = nullptr, *h16 = nullptr;
    float *gu32 = nullptr, *y32 = nullptr, *tmp = nullptr, *sg = nullptr, *su = nullptr, *wtr = nullptr;
    int* gidx = nullptr;
    uint16_t* hx = nullptr;   // pinned
    float* hy = nullptr;      // pinned
    float* y0 = nullptr;      // GPU 0's: GPU 1's sums on their way back (peer copies, g_two.link.all_peer)
    std::vector<std::vector<const uint8_t*>> tab;   // per layer: GPU 1's blocks (host copy)
    uint64_t n_run = 0, n_exps = 0;
} g_pf1;

// (GPU 0 <-> GPU 1 directly when the engine's link test passed peer copies between them (NVLink); IK2_PF_HOST=1: through the host)
bool pf1_peer() {
    static const bool on = [] {
        std::string why;
        bool v = false;
        const bool host = getenv("IK2_PF_HOST") && std::atoi(getenv("IK2_PF_HOST"));
        if (!g_two.on || host) why = host ? "IK2_PF_HOST=1" : "no two-GPU split";
        else if (g_two.link.all_peer) v = true, why = "the engine's link test passed";
        else if (getenv("IK2_PF_PEER") && std::atoi(getenv("IK2_PF_PEER"))) {
            // (the engine's own test drives its copies from the destination's stream, which is the one direction NVLink gets wrong on
            //  RTX 2080 Ti pairs: here access is enabled and copies driven by the SOURCE's stream are checked both ways, sizes
            //  from 64 KB to 6 MB, before anything relies on them)
            const int d1 = g_two.dev;
            int ab = 0, ba = 0;
            cudaDeviceCanAccessPeer(&ab, 0, d1), cudaDeviceCanAccessPeer(&ba, d1, 0);
            if (!ab || !ba) why = "no peer access between the GPUs";
            else {
                DevScope g0(0);
                cudaDeviceEnablePeerAccess(d1, 0), (void) cudaGetLastError();
                { DevScope g1(d1); cudaDeviceEnablePeerAccess(0, 0), (void) cudaGetLastError(); }
                size_t wrong = 0;
                const size_t sizes[] = {65536, 262144, 589824, 2097152, 6291456};
                for (int dir = 0; dir < 2 && why.empty(); ++dir) {
                    const int src = dir ? d1 : 0, dst = dir ? 0 : d1;
                    for (size_t nb : sizes) {
                        std::vector<uint32_t> pat(nb / 4), back(nb / 4);
                        for (size_t k = 0; k < pat.size(); ++k) pat[k] = (uint32_t) (k * 2654435761u) ^ (uint32_t) (dir + 1);
                        void *bs = nullptr, *bd = nullptr;
                        cudaStream_t st = nullptr;
                        { DevScope a(src); cudaMalloc(&bs, nb); cudaStreamCreate(&st); cudaMemcpy(bs, pat.data(), nb, cudaMemcpyHostToDevice); }
                        { DevScope a(dst); cudaMalloc(&bd, nb); cudaMemset(bd, 0, nb); cudaDeviceSynchronize(); }
                        { DevScope a(src); cudaMemcpyPeerAsync(bd, dst, bs, src, nb, st); cudaStreamSynchronize(st); }
                        { DevScope a(dst); cudaMemcpy(back.data(), bd, nb, cudaMemcpyDeviceToHost); }
                        for (size_t k = 0; k < pat.size(); ++k) wrong += back[k] != pat[k];
                        { DevScope a(src); cudaFree(bs); cudaStreamDestroy(st); }
                        { DevScope a(dst); cudaFree(bd); }
                    }
                }
                (void) cudaGetLastError();
                if (wrong) why = std::to_string(wrong) + " words wrong in the source-driven check copies";
                else v = true, why = "IK2_PF_PEER=1: source-driven peer copies checked both ways";
            }
        } else why = "the engine's link test: " + g_two.link.say + " (IK2_PF_PEER=1 tries source-driven copies)";
        std::fprintf(stderr, "NOTE GPU 1 prompt experts / remote drafter: hand-offs %s - %s\n", v ? "PEER (direct, NVLink)" : "through host memory",
                     why.c_str());
        return v;
    }();
    return on;
}

bool pf1_pick(int l, const Config& c, const std::vector<int>& cnt, const ExpertCache& EC, int T, std::vector<char>& skip) {
    static const bool en = getenv("IK2_PF_GPU1") && std::atoi(getenv("IK2_PF_GPU1"));
    if (!en || !g_two.on || T < 32) return false;
    skip.assign(c.E, 0);
    int n = 0;
    for (int e = 0; e < c.E; ++e)
        if (cnt[e] && EC.loc[(size_t) l * c.E + e] < 0 && g_two.own[(size_t) l * c.E + e]) skip[e] = 1, ++n;
    return n > 0;
}

void pf1_run(const Model& M, int l, int T, const uint16_t* xq16, const Work& W, const std::vector<char>& skip, const int* gidx,
             const float* sg, const float* su, const float* wtr) {
    const Config& c = M.c;
    const Layer& Ly = M.L[l];
    Pf1& P = g_pf1;
    const int C = c.C, F = c.F, S = T * c.K;
    if (T > P.cap) {   // (grow: nothing of the old buffers is in flight - the chunks before it are done)
        if (P.s) CU(cudaStreamSynchronize(P.s));
        DevScope on(g_two.dev);
        for (void* q : {(void*) P.x16, (void*) P.ex16, (void*) P.w16, (void*) P.h16, (void*) P.gu32, (void*) P.y32,
                        (void*) P.tmp, (void*) P.sg, (void*) P.su, (void*) P.wtr, (void*) P.gidx})
            if (q) CU(cudaFree(q));
        if (P.y0) {
            DevScope g0(0);
            CU(cudaFree(P.y0));
            P.y0 = nullptr;
        }
        if (!P.s) {
            CU(cudaStreamCreate(&P.s));
            CB(cublasCreate(&P.blas));
            CB(cublasSetStream(P.blas, P.s));
            CB(cublasSetMathMode(P.blas, CUBLAS_DEFAULT_MATH));
            CU(cudaEventCreateWithFlags(&P.ev_done, cudaEventDisableTiming));
            P.tab.assign(c.n_layer, {});
        }
        P.cap = std::max(T, 2048), P.C = C, P.F = F, P.K = c.K;
        const size_t rows = (size_t) P.cap * c.K;
        P.x16 = dalloc<uint16_t>((size_t) P.cap * C), P.ex16 = dalloc<uint16_t>((size_t) P.cap * C);
        P.w16 = dalloc<uint16_t>((size_t) 2 * F * C), P.h16 = dalloc<uint16_t>((size_t) P.cap * F);
        P.gu32 = dalloc<float>((size_t) P.cap * 2 * F), P.y32 = dalloc<float>((size_t) P.cap * C);
        P.tmp = dalloc<float>((size_t) P.cap * C);
        if (pf1_peer()) {
            DevScope g0(0);
            P.y0 = dalloc<float>((size_t) P.cap * C);
        }
        P.sg = dalloc<float>(rows), P.su = dalloc<float>(rows), P.wtr = dalloc<float>(rows), P.gidx = dalloc<int>(rows);
        if (P.hx) {
            CU(cudaFreeHost(P.hx));
            CU(cudaFreeHost(P.hy));
        }
        CU(cudaHostAlloc((void**) &P.hx, (size_t) P.cap * C * 2, cudaHostAllocPortable));
        CU(cudaHostAlloc((void**) &P.hy, (size_t) P.cap * C * 4, cudaHostAllocPortable));
    }
    if (!P.ev_in) CU(cudaEventCreateWithFlags(&P.ev_in, cudaEventDisableTiming));   // (GPU 0's)
    if (P.tab[l].empty()) {
        P.tab[l].assign(c.E, nullptr);
        CU(cudaMemcpy(P.tab[l].data(), g_two.tab[l], (size_t) c.E * sizeof(void*), cudaMemcpyDeviceToHost));
    }
    // (peer copies are driven by the SOURCE GPU's stream: on 2x RTX 2080 Ti with NVLink a peer copy on the destination's stream
    //  arrives partly wrong between ~256 KB and ~3 MB - measured, tools in the session notes; g_s is GPU 0's, and GPU 1's stream
    //  has finished with P.x16 for the layer before: pf1_add made g_s wait for its event)
    const bool peer = pf1_peer();
    if (peer) CU(cudaMemcpyPeerAsync(P.x16, g_two.dev, xq16, 0, (size_t) T * C * 2, g_s));
    else CU(cudaMemcpyAsync(P.hx, xq16, (size_t) T * C * 2, cudaMemcpyDeviceToHost, g_s));
    CU(cudaEventRecord(P.ev_in, g_s));
    DevScope on(g_two.dev);
    CU(cudaStreamWaitEvent(P.s, P.ev_in, 0));
    if (!peer) CU(cudaMemcpyAsync(P.x16, P.hx, (size_t) T * C * 2, cudaMemcpyHostToDevice, P.s));
    CU(cudaMemcpyAsync(P.gidx, gidx, (size_t) S * 4, cudaMemcpyHostToDevice, P.s));
    CU(cudaMemcpyAsync(P.sg, sg, (size_t) S * 4, cudaMemcpyHostToDevice, P.s));
    CU(cudaMemcpyAsync(P.su, su, (size_t) S * 4, cudaMemcpyHostToDevice, P.s));
    CU(cudaMemcpyAsync(P.wtr, wtr, (size_t) S * 4, cudaMemcpyHostToDevice, P.s));
    CU(cudaMemsetAsync(P.tmp, 0, (size_t) T * C * 4, P.s));
    const float one = 1.0f, zero = 0.0f;
    auto gemm = [&](const uint16_t* Wt, int N, int Kd, const uint16_t* X, int rows, float* Y) {
        CB(cublasGemmEx(P.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, rows, Kd, &one, Wt, CUDA_R_16F, Kd, X, CUDA_R_16F, Kd, &zero, Y,
                        CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };
    for (int e = 0; e < c.E; ++e) {
        if (!skip[e]) continue;
        const int cnt_e = W.cnt[e], st_e = W.start[e];
        const uint8_t* sl = P.tab[l][e];
        MAYA_LAUNCH(cnt_e, 256, P.s, gather_f16_16_kernel)(P.x16, P.gidx + st_e, cnt_e, C, P.ex16);
#ifdef IK2_EXL3
        if (Ly.ty[0] == kEXL3) {   // (an EXL3 pack: gate's and up's rows decoded to FP16, as GPU 0's prompt path past 64 rows)
            ik2::exl3::reconstruct_rows(exl3_mat(Ly, sl, 0, C, F), P.w16, false, P.s);
            ik2::exl3::reconstruct_rows(exl3_mat(Ly, sl, 1, C, F), P.w16 + (size_t) F * C, false, P.s);
        } else
#endif
        if (Ly.ty[0] == Ly.ty[1]) {
            k::decode_f16(Ly.ty[0], sl, (size_t) 2 * F * C, P.w16, P.s);
        } else {
            k::decode_f16(Ly.ty[0], sl, (size_t) F * C, P.w16, P.s);
            k::decode_f16(Ly.ty[1], sl + Ly.eb[0], (size_t) F * C, P.w16 + (size_t) F * C, P.s);
        }
        gemm(P.w16, 2 * F, C, P.ex16, cnt_e, P.gu32);
        k::swiglu_cap_f32(P.gu32, cnt_e, F, P.sg + st_e, P.su + st_e, c.gate_cap, c.up_cap, P.h16, P.s);
#ifdef IK2_EXL3
        if (Ly.ty[2] == kEXL3) ik2::exl3::reconstruct_rows(exl3_mat(Ly, sl, 2, F, C), P.w16, false, P.s);
        else
#endif
        k::decode_f16(Ly.ty[2], sl + Ly.eb[0] + Ly.eb[1], (size_t) C * F, P.w16, P.s);
        gemm(P.w16, C, F, P.h16, cnt_e, P.y32);
        MAYA_LAUNCH(cnt_e, 256, P.s, scatter_add_rows_kernel)(P.y32, P.gidx + st_e, P.wtr + st_e, C, P.tmp, C);
        ++P.n_exps;
    }
    ++P.n_run;
    if (peer) CU(cudaMemcpyPeerAsync(P.y0, 0, P.tmp, g_two.dev, (size_t) T * C * 4, P.s));
    else CU(cudaMemcpyAsync(P.hy, P.tmp, (size_t) T * C * 4, cudaMemcpyDeviceToHost, P.s));
    CU(cudaEventRecord(P.ev_done, P.s));
}
// (on GPU 0's stream, after its own experts: GPU 1's sums in, added)
void pf1_add(Work& W, int T, int C) {
    Pf1& P = g_pf1;
    CU(cudaStreamWaitEvent(g_s, P.ev_done, 0));
    if (pf1_peer()) {
        k::add(W.tmp, P.y0, (size_t) T * C, W.tmp, g_s);   // (GPU 1's sums already on GPU 0)
        return;
    }
    CU(cudaMemcpyAsync(W.y32, P.hy, (size_t) T * C * 4, cudaMemcpyHostToDevice, g_s));
    k::add(W.tmp, W.y32, (size_t) T * C, W.tmp, g_s);
}

// ---- prompts on every GPU of the split (default where it applies; IK2_PFX=0: GPU 0 alone as before).  A pass of
// forward_prefill_sup gives each GPU its share of a layer's experts: GPU 0 its tier's, GPU p the ones it holds, and
// each one in host memory to the GPU that would be done soonest with it (by each link's speed with every GPU copying
// at once and an expert's time, both measured at load) - so the experts outside GPU 0's tier no longer all stream
// through GPU 0's link.  The others run GPU 0's kernels on the same bytes (GPUs of one kind only) and send each pick's
// row (before its weight) back through host memory; GPU 0 adds every expert's rows in index order, its own and the
// others' alike, as one GPU adds them - the same bits whichever GPU ran an expert, so the same answers as GPU 0 alone.
// A byte ring one stream fills, each region given back by an event the stream that read it records
struct EvRing {
    uint8_t* base = nullptr;
    size_t cap = 0, head = 0;
    struct Ent {
        size_t a, b;
        cudaEvent_t ev;
    };
    std::deque<Ent> live;
    std::vector<cudaEvent_t> spare;
    // (a pass's layer starts with every earlier read done: the route's wait on GPU 0's stream came after them)
    void reset() {
        head = 0;
        while (!live.empty()) spare.push_back(live.front().ev), live.pop_front();
    }
    void pop(cudaStream_t fill) {
        CU(cudaStreamWaitEvent(fill, live.front().ev, 0));
        spare.push_back(live.front().ev);
        live.pop_front();
    }
    // n bytes (n <= cap); `fill`, the stream that writes them, first waits for the reads of what was there
    uint8_t* take(size_t n, cudaStream_t fill) {
        n = (n + 255) / 256 * 256;
        if (head + n > cap) {   // (from the start again: the regions left at the end are the oldest)
            while (!live.empty() && live.front().a >= head) pop(fill);
            head = 0;
        }
        while (!live.empty() && live.front().a < head + n && head < live.front().b) pop(fill);
        cudaEvent_t ev = nullptr;
        if (!spare.empty()) ev = spare.back(), spare.pop_back();
        else CU(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        live.push_back({head, head + n, ev});
        uint8_t* p = base + head;
        head += n;
        return p;
    }
    void done(cudaStream_t reader) { CU(cudaEventRecord(live.back().ev, reader)); }
};
struct PfxPeer {
    int dev = -1;
    uint8_t* mem = nullptr;
    cudaStream_t s = nullptr, cs = nullptr, ds = nullptr;   // its experts; its copies in; its rows out
    cublasHandle_t blas = nullptr;
    uint16_t *x16 = nullptr, *ex16 = nullptr, *w16 = nullptr, *h16 = nullptr;
    float *gu32 = nullptr, *sg = nullptr, *su = nullptr;
    int* gidx = nullptr;
    uint8_t* stage = nullptr;   // n_stage slots of sb: the experts it fetches from host memory
    int n_stage = 0, hand = 0, fq_next = 0;
    size_t sb = 0;
    std::vector<cudaEvent_t> st_free, st_full, ev_c, ev_rows;   // [n_stage]; [E]: an expert's rows made / in host memory
    EvRing yr;                                                  // its rows on their way out
    std::vector<std::vector<const uint8_t*>> tab;               // per layer: the blocks it holds (the split's table)
    std::vector<int> fq, slot;                                  // the layer's experts it fetches; [E] their slots
    double bw = 0;                                              // bytes/s from host memory, every GPU copying
    uint64_t n_exp = 0, n_fetch = 0;
    cudaEvent_t ta = nullptr, tb = nullptr;                     // (IK2_PFX_LOG: its layer's work, start / end)
    bool timed = false;
    double busy = 0;
};
struct Pfx {
    bool want = false, on = false;
    int cap = 0;                       // tokens a pass at most (the scratch's)
    PfxPeer dq[kMaxPeers + 1];         // by device
    PfxPeer* by[kMaxPeers] = {};       // by g_peer index: null - its share stays with GPU 0
    ExpertCache* ec = nullptr;         // (GPU 0's: copy_in from host memory)
    cudaStream_t rx = nullptr;         // GPU 0: x out, the others' rows in
    cudaEvent_t ev_s = nullptr, ev_x = nullptr;
    std::vector<cudaEvent_t> ev_r;     // [E] an expert's rows on GPU 0
    EvRing rr;                         // on GPU 0 (the attention's scratch, free while the experts run)
    uint16_t* hx = nullptr;            // pinned [cap][C]: the pass's x
    float* hy = nullptr;               // pinned [cap K][C]: the rows, each expert's at its first pick's place
    double bw0 = 0, ca = 0, cb = 0;    // GPU 0's link; an expert: ca + cb a row (seconds)
    uint64_t n_exp0 = 0, n_fetch0 = 0, rx_bytes = 0, layers = 0;
    bool log = false, timed = false;   // (IK2_PFX_LOG=1: GPU 0's experts timed a layer, each other GPU's work)
    cudaEvent_t ta = nullptr, tb = nullptr;
    double moe0 = 0, t_pass = 0;
} g_pfx;

// (IK2_PFX_LOG) the last layer's times, once its events are done
void pfx_times() {
    Pfx& X = g_pfx;
    float ms = 0;
    if (X.timed) {
        CU(cudaEventSynchronize(X.tb));
        CU(cudaEventElapsedTime(&ms, X.ta, X.tb));
        X.moe0 += ms * 1e-3, X.timed = false;
    }
    for (int p = 0; p < g_n_peer; ++p) {
        PfxPeer* Q = X.by[p];
        if (!Q || !Q->timed) continue;
        DevScope on(Q->dev);
        CU(cudaEventSynchronize(Q->tb));
        CU(cudaEventElapsedTime(&ms, Q->ta, Q->tb));
        Q->busy += ms * 1e-3, Q->timed = false;
    }
}
// (after GPU 0's experts of a layer were queued)
void pfx_end() {
    Pfx& X = g_pfx;
    if (!X.log) return;
    CU(cudaEventRecord(X.tb, g_s));
    X.timed = true;
    for (int p = 0; p < g_n_peer; ++p) {
        PfxPeer* Q = X.by[p];
        if (!Q || !Q->timed) continue;
        DevScope on(Q->dev);
        CU(cudaEventRecord(Q->tb, Q->ds));
    }
}

void pfx_gemm(PfxPeer& Q, const uint16_t* Wt, int N, int Kd, const uint16_t* Xm, int T, float* Y, int ldy) {
    const float one = 1.0f, zero = 0.0f;   // (gemm16's call, on Q's handle: the same kernel on a GPU of the same kind)
    CB(cublasGemmEx(Q.blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, Kd, &one, Wt, CUDA_R_16F, Kd, Xm, CUDA_R_16F, Kd, &zero, Y,
                    CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

// at load, before the split takes the other GPUs' room: each one's prompt scratch (a pass of cap tokens)
void pfx_reserve(const Model& M, int cap) {
#ifdef MAYA_GPU_PORTABLE
    (void) M, (void) cap;   // (AMD: one GPU - the split is not offered there)
#else
    const char* v = getenv("IK2_PFX");
    if ((v && !std::atoi(v)) || cap <= 0 || M.c.n_pass != 1 || g_ep || g_tp || !g_off || !g_two.want) return;
    if (getenv("IK2_PF_GPU1") && std::atoi(getenv("IK2_PF_GPU1"))) return;   // (that way instead)
    const Config& c = M.c;
    const size_t C = c.C, F = c.F, T = (size_t) cap, S = T * c.K;
    size_t sb = 0;
    for (const Layer& Ly : M.L) sb = std::max(sb, (size_t) Ly.slot_bytes);
    const int n_stage = getenv("IK2_PFX_STAGE") ? std::max(2, std::atoi(getenv("IK2_PFX_STAGE"))) : 4;
    size_t off = 0;
    auto take = [&](size_t b) {
        const size_t o = off;
        off += (b + 255) / 256 * 256;
        return o;
    };
    const size_t o_x = take(T * C * 2), o_ex = take(T * C * 2), o_w = take(2 * F * C * 2),
                 o_h = take(std::max<size_t>(64, T) * F * 2), o_gu = take(T * 2 * F * 4), o_gi = take(S * 4),
                 o_sg = take(S * 4), o_su = take(S * 4), o_st = take((size_t) n_stage * sb), o_y = take(T * C * 4);
    cudaDeviceProp p0{};
    CU(cudaGetDeviceProperties(&p0, 0));
    for (int d = 1; d <= g_peer_want && d <= kMaxPeers; ++d) {
        cudaDeviceProp p{};
        CU(cudaGetDeviceProperties(&p, d));
        if (std::strcmp(p.name, p0.name) || p.multiProcessorCount != p0.multiProcessorCount || p.major != p0.major ||
            p.minor != p0.minor) {
            std::printf("prompts: GPU %d (%s) is another kind than GPU 0 - its share of a prompt's experts stays with GPU 0\n",
                        d, p.name);
            continue;
        }
        DevScope on(d);
        PfxPeer& Q = g_pfx.dq[d];
        if (cudaMalloc(&Q.mem, off) != cudaSuccess) {
            (void) cudaGetLastError();
            Q.mem = nullptr;
            std::printf("prompts: GPU %d has no room for a prompt pass's scratch (%.2f GiB) - its share stays with GPU 0\n",
                        d, off / 1073741824.0);
            continue;
        }
        Q.dev = d;
        Q.x16 = (uint16_t*) (Q.mem + o_x), Q.ex16 = (uint16_t*) (Q.mem + o_ex), Q.w16 = (uint16_t*) (Q.mem + o_w);
        Q.h16 = (uint16_t*) (Q.mem + o_h), Q.gu32 = (float*) (Q.mem + o_gu), Q.gidx = (int*) (Q.mem + o_gi);
        Q.sg = (float*) (Q.mem + o_sg), Q.su = (float*) (Q.mem + o_su), Q.stage = Q.mem + o_st;
        Q.n_stage = n_stage, Q.sb = sb;
        Q.yr.base = Q.mem + o_y, Q.yr.cap = T * C * 4;
        for (cudaStream_t* st : {&Q.s, &Q.cs, &Q.ds}) CU(cudaStreamCreateWithFlags(st, cudaStreamNonBlocking));
        CB(cublasCreate(&Q.blas));
        CB(cublasSetStream(Q.blas, Q.s));
        CB(cublasSetMathMode(Q.blas, CUBLAS_DEFAULT_MATH));
        auto evs = [](std::vector<cudaEvent_t>& v, size_t n) {
            v.resize(n);
            for (auto& e : v) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        };
        evs(Q.st_free, n_stage), evs(Q.st_full, n_stage), evs(Q.ev_c, c.E), evs(Q.ev_rows, c.E);
        g_pfx.want = true;
    }
    g_pfx.cap = cap;
#endif
}

// after the split: which GPUs take a share, each link's speed and an expert's time measured
void pfx_init(Model& M, ExpertCache& EC) {
    Pfx& X = g_pfx;
    if (!X.want) return;
    const Config& c = M.c;
    const int E = c.E;
    int n = 0;
    for (int p = 0; p < kMaxPeers; ++p) X.by[p] = nullptr;
    for (int p = 0; g_two.on && p < g_n_peer; ++p) {
        const int d = g_peer[p].dev;
        if (d < 1 || d > kMaxPeers || !X.dq[d].mem) continue;
        PfxPeer& Q = X.dq[d];
        X.by[p] = &Q;
        DevScope on(d);
        Q.tab.assign(c.n_layer, std::vector<const uint8_t*>(E, nullptr));
        for (int l = 0; l < c.n_layer; ++l)
            CU(cudaMemcpy(Q.tab[l].data(), g_peer[p].tab[l], (size_t) E * sizeof(void*), cudaMemcpyDeviceToHost));
        Q.slot.assign(E, -1);
        ++n;
    }
    for (int d = 1; d <= kMaxPeers; ++d) {   // (a GPU the split left out: its scratch back)
        bool used = false;
        for (int p = 0; p < kMaxPeers; ++p) used = used || X.by[p] == &X.dq[d];
        if (X.dq[d].mem && !used) {
            DevScope on(d);
            CU(cudaFree(X.dq[d].mem));
            X.dq[d].mem = nullptr;
        }
    }
    if (!n) return;
    Work& W0 = g_dev[0].W;
    X.ec = &EC;
    CU(cudaStreamCreateWithFlags(&X.rx, cudaStreamNonBlocking));
    CU(cudaEventCreateWithFlags(&X.ev_s, cudaEventDisableTiming));
    CU(cudaEventCreateWithFlags(&X.ev_x, cudaEventDisableTiming));
    X.ev_r.resize(E);
    for (auto& e : X.ev_r) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CU(cudaHostAlloc((void**) &X.hx, (size_t) X.cap * c.C * 2, cudaHostAllocPortable));
    CU(cudaHostAlloc((void**) &X.hy, (size_t) X.cap * c.K * c.C * 4, cudaHostAllocPortable));
    // each link: the same experts copied from host memory by every GPU at once (best of three), into GPU 0's
    // attention scratch and the others' row rings - nothing in them yet
    const int l = c.n_layer - 1;
    const Layer& Ly = M.L[l];
    const size_t sb = Ly.slot_bytes;
    size_t room = W0.lg_cap * 4;
    for (int p = 0; p < g_n_peer; ++p)
        if (X.by[p]) room = std::min(room, X.by[p]->yr.cap);
    const int nx = (int) std::max<size_t>(1, std::min<size_t>(8, room / sb));
    const int ng = 1 + g_n_peer;
    std::vector<cudaEvent_t> t0(ng), t1(ng);
    std::vector<double> best(ng, 1e30);
    auto dev_of = [&](int g) { return g ? X.by[g - 1]->dev : 0; };
    for (int g = 0; g < ng; ++g) {
        if (g && !X.by[g - 1]) continue;
        DevScope on(dev_of(g));
        CU(cudaEventCreate(&t0[g]));
        CU(cudaEventCreate(&t1[g]));
    }
    const uint64_t b0 = EC.bytes_up;
    for (int rep = 0; rep < 3; ++rep) {
        for (int g = 0; g < ng; ++g) {
            if (g && !X.by[g - 1]) continue;
            DevScope on(dev_of(g));
            cudaStream_t st = g ? X.by[g - 1]->cs : X.rx;
            uint8_t* dst = g ? X.by[g - 1]->yr.base : (uint8_t*) W0.lg;
            CU(cudaEventRecord(t0[g], st));
            for (int j = 0; j < nx; ++j) EC.copy_in(Ly, j % E, dst + (size_t) j * sb, st);
            CU(cudaEventRecord(t1[g], st));
        }
        for (int g = 0; g < ng; ++g) {
            if (g && !X.by[g - 1]) continue;
            CU(cudaEventSynchronize(t1[g]));
            float ms = 0;
            CU(cudaEventElapsedTime(&ms, t0[g], t1[g]));
            best[g] = std::min(best[g], (double) ms * 1e-3);
        }
    }
    EC.bytes_up = b0;
    X.bw0 = nx * (double) sb / best[0];
    for (int p = 0; p < g_n_peer; ++p)
        if (X.by[p]) X.by[p]->bw = nx * (double) sb / best[p + 1];
    // an expert's time on GPU 0 (gemm16's kernels, the copied bytes): 32 and 512 rows, best of three
    {
        const int C = c.C, F = c.F;
        auto run = [&](int rows) {
            const uint8_t* sl = (const uint8_t*) W0.lg;
            if (Ly.ty[0] == Ly.ty[1]) {
                k::decode_f16(Ly.ty[0], sl, (size_t) 2 * F * C, W0.w16, g_s);
            } else {
                k::decode_f16(Ly.ty[0], sl, (size_t) F * C, W0.w16, g_s);
                k::decode_f16(Ly.ty[1], sl + Ly.eb[0], (size_t) F * C, W0.w16 + (size_t) F * C, g_s);
            }
            gemm16(W0.w16, 2 * F, C, W0.ex16, rows, W0.gu32, 2 * F);
            k::swiglu_cap_f32(W0.gu32, rows, F, W0.sg, W0.su, c.gate_cap, c.up_cap, W0.h16, g_s);
            k::decode_f16(Ly.ty[2], sl + Ly.eb[0] + Ly.eb[1], (size_t) C * F, W0.w16, g_s);
            gemm16(W0.w16, C, F, W0.h16, rows, W0.y32, C);
        };
        CU(cudaMemsetAsync(W0.ex16, 0, (size_t) 512 * C * 2, g_s));
        CU(cudaMemsetAsync(W0.sg, 0, (size_t) 512 * 4, g_s));
        CU(cudaMemsetAsync(W0.su, 0, (size_t) 512 * 4, g_s));
        double tr[2] = {1e30, 1e30};
        const int rows[2] = {32, std::min(512, X.cap)};
        for (int rep = 0; rep < 3; ++rep)
            for (int i = 0; i < 2; ++i) {
                CU(cudaEventRecord(t0[0], g_s));
                run(rows[i]);
                CU(cudaEventRecord(t1[0], g_s));
                CU(cudaEventSynchronize(t1[0]));
                float ms = 0;
                CU(cudaEventElapsedTime(&ms, t0[0], t1[0]));
                tr[i] = std::min(tr[i], (double) ms * 1e-3);
            }
        X.cb = std::max(0.0, (tr[1] - tr[0]) / (rows[1] - rows[0]));
        X.ca = std::max(1e-6, tr[0] - rows[0] * X.cb);
    }
    for (int g = 0; g < ng; ++g) {
        if (g && !X.by[g - 1]) continue;
        DevScope on(dev_of(g));
        CU(cudaEventDestroy(t0[g]));
        CU(cudaEventDestroy(t1[g]));
    }
    X.on = true;
    X.log = getenv("IK2_PFX_LOG") && std::atoi(getenv("IK2_PFX_LOG"));
    for (int g = 0; X.log && g < ng; ++g) {
        if (g && !X.by[g - 1]) continue;
        DevScope on(dev_of(g));
        CU(cudaEventCreate(g ? &X.by[g - 1]->ta : &X.ta));
        CU(cudaEventCreate(g ? &X.by[g - 1]->tb : &X.tb));
    }
    char buf[64];
    std::snprintf(buf, sizeof buf, "GPU 0 %.1f", X.bw0 / 1e9);
    std::string links = buf;
    for (int p = 0; p < g_n_peer; ++p)
        if (X.by[p]) std::snprintf(buf, sizeof buf, ", GPU %d %.1f", X.by[p]->dev, X.by[p]->bw / 1e9), links += buf;
    std::printf("prompts: every GPU of the split runs its share of a pass's experts (%d beside GPU 0; host memory to "
                "each, all at once: %s GB/s; an expert %.2f ms + %.1f us a row); the rows summed on GPU 0 as one GPU "
                "sums them (IK2_PFX=0: GPU 0 alone)\n", n, links.c_str(), X.ca * 1e3, X.cb * 1e6);
    std::fflush(stdout);
}

// a layer of a pass: which GPU runs which expert (g_pfx_own); false - GPU 0 all of them
bool pfx_plan(const Model& M, int l, int T, const std::vector<int>& cnt, const ExpertCache& EC, const Work& W) {
    Pfx& X = g_pfx;
    if (!X.on || !g_pfx_pass || T <= kTwoWin || T > X.cap || g_held.empty()) return false;
    const Config& c = M.c;
    const int E = c.E, N = g_n_peer;
    const double rowb = (double) c.C * 4, sb = (double) M.L[l].slot_bytes;
    const size_t rx_cap = W.lg_cap * 4;
    double lk[kMaxPeers + 1] = {}, cp[kMaxPeers + 1] = {};   // each GPU's link and expert time for the layer
    auto bw = [&](int g) { return g ? X.by[g - 1]->bw : X.bw0; };
    g_pfx_own.assign(E, 0);
    std::vector<int> ram;
    for (int p = 0; p < N; ++p)
        if (X.by[p]) lk[p + 1] = (double) T * c.C * 2 / X.by[p]->bw;   // (the pass's x)
    for (int e = 0; e < E; ++e) {
        if (!cnt[e]) continue;
        const size_t i = (size_t) l * E + e;
        const double t = X.ca + X.cb * cnt[e];
        const int h = g_held[i];
        const bool fits = (size_t) cnt[e] * c.C * 4 <= rx_cap;
        if (EC.loc[i] >= 0) cp[0] += t;
        else if (h && X.by[h - 1] && fits) g_pfx_own[e] = (int8_t) h, cp[h] += t, lk[0] += cnt[e] * rowb / X.bw0;
        else if (fits) ram.push_back(e);
        else cp[0] += t, lk[0] += sb / X.bw0;
    }
    // the ones in host memory, the most picked first: each where the layer would end soonest (then where that GPU
    // itself would be done soonest)
    std::stable_sort(ram.begin(), ram.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
    for (int e : ram) {
        const double t = X.ca + X.cb * cnt[e], back = cnt[e] * rowb / X.bw0;
        int best = 0;
        double bv = 1e300, bo = 1e300;
        for (int g = 0; g <= N; ++g) {
            if (g && !X.by[g - 1]) continue;
            double v = 0, own = 0;
            for (int h = 0; h <= N; ++h) {
                if (h && !X.by[h - 1]) continue;
                double L = lk[h], P = cp[h];
                if (h == g) L += sb / bw(g), P += t;
                if (h == 0 && g > 0) L += back;
                v = std::max(v, std::max(L, P));
                if (h == g) own = std::max(L, P);
            }
            if (v < bv * (1 - 1e-9) || (v <= bv * (1 + 1e-9) && own < bo)) bv = v, bo = own, best = g;
        }
        lk[best] += sb / bw(best), cp[best] += t;
        if (best) lk[0] += back, g_pfx_own[e] = (int8_t) best;
    }
    bool any = false;
    for (int e = 0; e < E; ++e) {
        if (!cnt[e]) continue;
        if (g_pfx_own[e]) any = true;
        else ++X.n_exp0, X.n_fetch0 += EC.loc[(size_t) l * E + e] < 0;
    }
    return any;
}

// (current device: Q's) the next expert Q fetches, into its next staging slot once the expert before there is decoded
void pfx_fetch(const Layer& Ly, PfxPeer& Q) {
    const int e = Q.fq[Q.fq_next++];
    const int r = Q.hand;
    Q.hand = (r + 1) % Q.n_stage;
    CU(cudaStreamWaitEvent(Q.cs, Q.st_free[r], 0));
    g_pfx.ec->copy_in(Ly, e, Q.stage + (size_t) r * Q.sb, Q.cs);
    CU(cudaEventRecord(Q.st_full[r], Q.cs));
    Q.slot[e] = r;
    ++Q.n_fetch;
}

// the layer's x to host memory and on to each GPU with a share, with the picks' arrays; their first fetches
void pfx_begin(const Model& M, int l, int T, const uint16_t* xq16, const int* gidx, const float* sg, const float* su) {
    Pfx& X = g_pfx;
    const Config& c = M.c;
    const int C = c.C, E = c.E, S = T * c.K;
    const Layer& Ly = M.L[l];
    const Work& W0 = g_dev[0].W;
    X.rr.reset();
    X.rr.base = (uint8_t*) W0.lg, X.rr.cap = W0.lg_cap * 4;
    if (X.log) {
        pfx_times();
        CU(cudaEventRecord(X.ta, g_s));
    }
    CU(cudaEventRecord(X.ev_s, g_s));
    CU(cudaStreamWaitEvent(X.rx, X.ev_s, 0));
    CU(cudaMemcpyAsync(X.hx, xq16, (size_t) T * C * 2, cudaMemcpyDeviceToHost, X.rx));
    CU(cudaEventRecord(X.ev_x, X.rx));
    ++X.layers;
    for (int p = 0; p < g_n_peer; ++p) {
        PfxPeer* Q = X.by[p];
        if (!Q) continue;
        Q->fq.clear();
        Q->fq_next = 0;
        bool has = false;
        for (int e = 0; e < E; ++e)
            if (g_pfx_own[e] == p + 1) {
                has = true;
                if (g_held[(size_t) l * E + e] != p + 1) Q->fq.push_back(e);
            }
        if (!has) continue;
        DevScope on(Q->dev);
        Q->yr.reset();
        CU(cudaStreamWaitEvent(Q->s, X.ev_x, 0));
        if (X.log) {
            CU(cudaEventRecord(Q->ta, Q->s));
            Q->timed = true;
        }
        CU(cudaMemcpyAsync(Q->x16, X.hx, (size_t) T * C * 2, cudaMemcpyHostToDevice, Q->s));
        CU(cudaMemcpyAsync(Q->gidx, gidx, (size_t) S * 4, cudaMemcpyHostToDevice, Q->s));
        CU(cudaMemcpyAsync(Q->sg, sg, (size_t) S * 4, cudaMemcpyHostToDevice, Q->s));
        CU(cudaMemcpyAsync(Q->su, su, (size_t) S * 4, cudaMemcpyHostToDevice, Q->s));
        while (Q->fq_next < (int) Q->fq.size() && Q->fq_next < Q->n_stage) pfx_fetch(Ly, *Q);
    }
}

// expert e on its GPU: run_exp's kernels up to the down GEMM, the rows out to host memory at the expert's place
void pfx_exp(const Model& M, const Layer& Ly, int l, int e, int cnt_e, int st_e) {
    Pfx& X = g_pfx;
    const Config& c = M.c;
    const int C = c.C, F = c.F, p = g_pfx_own[e] - 1;
    PfxPeer& Q = *X.by[p];
    DevScope on(Q.dev);
    const bool held = g_held[(size_t) l * c.E + e] == p + 1;
    const int r = held ? -1 : Q.slot[e];
    const uint8_t* sl = held ? Q.tab[l][e] : Q.stage + (size_t) r * Q.sb;
    if (r >= 0) CU(cudaStreamWaitEvent(Q.s, Q.st_full[r], 0));
    MAYA_LAUNCH(cnt_e, 256, Q.s, gather_f16_16_kernel)(Q.x16, Q.gidx + st_e, cnt_e, C, Q.ex16);
    if (Ly.ty[0] == Ly.ty[1]) {
        k::decode_f16(Ly.ty[0], sl, (size_t) 2 * F * C, Q.w16, Q.s);
    } else {
        k::decode_f16(Ly.ty[0], sl, (size_t) F * C, Q.w16, Q.s);
        k::decode_f16(Ly.ty[1], sl + Ly.eb[0], (size_t) F * C, Q.w16 + (size_t) F * C, Q.s);
    }
    pfx_gemm(Q, Q.w16, 2 * F, C, Q.ex16, cnt_e, Q.gu32, 2 * F);
    k::swiglu_cap_f32(Q.gu32, cnt_e, F, Q.sg + st_e, Q.su + st_e, c.gate_cap, c.up_cap, Q.h16, Q.s);
    k::decode_f16(Ly.ty[2], sl + Ly.eb[0] + Ly.eb[1], (size_t) C * F, Q.w16, Q.s);
    if (r >= 0) {
        CU(cudaEventRecord(Q.st_free[r], Q.s));
        if (Q.fq_next < (int) Q.fq.size()) pfx_fetch(Ly, Q);
    }
    float* y = (float*) Q.yr.take((size_t) cnt_e * C * 4, Q.s);
    pfx_gemm(Q, Q.w16, C, F, Q.h16, cnt_e, y, C);
    CU(cudaEventRecord(Q.ev_c[e], Q.s));
    CU(cudaStreamWaitEvent(Q.ds, Q.ev_c[e], 0));
    CU(cudaMemcpyAsync(X.hy + (size_t) st_e * C, y, (size_t) cnt_e * C * 4, cudaMemcpyDeviceToHost, Q.ds));
    Q.yr.done(Q.ds);
    CU(cudaEventRecord(Q.ev_rows[e], Q.ds));
    ++Q.n_exp;
}

// (GPU 0, in index order) expert e's rows in from host memory and added with their weights - run_exp's last step
void pfx_take(Work& X, int e, int cnt_e, int st_e, int C) {
    Pfx& P = g_pfx;
    const PfxPeer& Q = *P.by[g_pfx_own[e] - 1];
    const size_t nb = (size_t) cnt_e * C * 4;
    float* dst = (float*) P.rr.take(nb, P.rx);
    CU(cudaStreamWaitEvent(P.rx, Q.ev_rows[e], 0));
    CU(cudaMemcpyAsync(dst, P.hy + (size_t) st_e * C, nb, cudaMemcpyHostToDevice, P.rx));
    CU(cudaEventRecord(P.ev_r[e], P.rx));
    CU(cudaStreamWaitEvent(g_s, P.ev_r[e], 0));
    MAYA_LAUNCH(cnt_e, 256, g_s, scatter_add_rows_kernel)(dst, X.gidx + st_e, X.wtr + st_e, C, X.tmp, C);
    P.rr.done(g_s);
    P.rx_bytes += nb;
}
// (IK2_PFX_LOG=1: after each pass) who ran what
void pfx_log() {
    Pfx& X = g_pfx;
    char b[128];
    pfx_times();
    std::snprintf(b, sizeof b, "GPU 0 %llu experts (%llu fetched, its experts' part of the layers %.2f s)",
                  (unsigned long long) X.n_exp0, (unsigned long long) X.n_fetch0, X.moe0);
    X.moe0 = 0;
    std::string s = b;
    X.n_exp0 = X.n_fetch0 = 0;
    for (int p = 0; p < g_n_peer; ++p) {
        PfxPeer* Q = X.by[p];
        if (!Q) continue;
        std::snprintf(b, sizeof b, ", GPU %d %llu (%llu fetched, busy %.2f s)", Q->dev, (unsigned long long) Q->n_exp,
                      (unsigned long long) Q->n_fetch, Q->busy);
        s += b;
        Q->n_exp = Q->n_fetch = 0, Q->busy = 0;
    }
    std::fprintf(stderr, "NOTE prompts on every GPU: %llu layers; %s; rows back to GPU 0 %.2f GiB\n",
                 (unsigned long long) X.layers, s.c_str(), X.rx_bytes / 1073741824.0);
    X.layers = X.rx_bytes = 0;
}

// one token's launches: its embedding row in W.emb_h and its position in W.pos_h[0] (pinned host; copied first)
void fast_token_launches(Model& M, Work& W, OutMode out_mode) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel;
    const size_t Cb = (size_t) C * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    // the attention's key splits: fixed, so that the launches are the same at every position
    const int P_sl = std::min(128, std::max(1, (c.window + 63) / 64)), P_full = 128;
    CU(cudaMemcpyAsync(W.tmp, W.emb_h, Cb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, 1, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, W.pos_h, 4, cudaMemcpyHostToDevice, g_s));
    // (KV streaming: the streamed visits' rows this token reads, a slot of the ring a few of the kernel's blocks -
    //  the first copies start now, under the layers before; a slot's next copy once its kernel is done.  Launched as
    //  they go: never inside a recorded graph)
    struct RingPart { int vis, b0, b1, lo, hi; };
    std::vector<RingPart> parts;
    size_t next_copy = 0, cur_part = 0;
    const int qpos = W.pos_h[0];
    const size_t row_b = (size_t) KD * (g_kv_fp8 ? 1 : 2);
    auto host_rows = [&](const Visit& Vi, bool v) {
        return v ? (g_kv_fp8 ? Vi.vc8 : (uint8_t*) Vi.vc) : (g_kv_fp8 ? Vi.kc8 : (uint8_t*) Vi.kc);
    };
    auto issue_copy = [&]() {
        const RingPart& p = parts[next_copy];
        const int s = (int) (next_copy % kKvRing);
        CU(cudaStreamWaitEvent(g_kv_cs, g_ring_done[s], 0));
        const int n = std::min(p.hi, qpos) - p.lo;   // (the token's own row: after its prep, on g_s)
        if (n > 0) {
            CU(cudaMemcpyAsync(g_ring_k[s], host_rows(M.V[p.vis], false) + (size_t) p.lo * row_b, (size_t) n * row_b,
                               cudaMemcpyDefault, g_kv_cs));
            CU(cudaMemcpyAsync(g_ring_v[s], host_rows(M.V[p.vis], true) + (size_t) p.lo * row_b, (size_t) n * row_b,
                               cudaMemcpyDefault, g_kv_cs));
        }
        CU(cudaEventRecord(g_ring_ready[s], g_kv_cs));
        ++next_copy;
    };
    if (g_kv_streaming && g_ring_k[0] && g_attn_mma != 0) {
        const int ns = g_mma_split;
        int lo, hi;
        k::attn_decode_mma_keys(qpos, ns, 0, 1, lo, hi);
        const int brows = std::max(1, hi - lo);
        const int G = (int) std::min<size_t>(std::max(1, g_ring_tgt / brows), g_ring_rows / brows);
        if (G >= 1)
            for (int vis = 0; vis < c.n_visit; ++vis) {
                if (!M.V[vis].kv_host || c.sliding[M.V[vis].l]) continue;
                for (int b0 = 0; b0 < ns; b0 += G) {
                    const int b1 = std::min(ns, b0 + G);
                    k::attn_decode_mma_keys(qpos, ns, b0, b1, lo, hi);
                    if (hi <= lo) break;
                    parts.push_back({vis, b0, b1, lo, hi});
                }
            }
        while (next_copy < parts.size() && next_copy < (size_t) kKvRing) issue_copy();
    }
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis);
        // a looped core's passes (as forward()'s)
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * C, blk(i), Cb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * C, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, Cb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                // the pass's messages, every core layer's at once: the bank stays as it is until the pass ends, and a
                // layer's launch of its own was 7 us on one SM (a job a block: the same sums, 24 launches less a token)
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * C;
                k::attn_res_jobs(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), C, 1e-6f, W.lp_msg_all, g_s);
            }
        }
        if (M.V[vis].pass > 0) msg = W.lp_msg_all + (size_t) (l - c.core0) * 4 * C;   // (q, k | v, MoE)
        if (g_taps) {   // (the drafter's taps of the token: row 0)
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
        }
        // the attention's inputs, normed, in F32: W.xq, W.xk, W.xv (sep: q, k and v each have their own)
        float* x3[3] = {W.xq, W.xk, W.xv};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, 1, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * C, msg + (size_t) j * C, Ly.lp_down[j],
                             Ly.lp_forget[j], Ly.lp_gain[j], x3[j]};
                k::loop_gates(gt, 3, 1, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms_multi(k::RmsJobs{{x3[0], x3[1], x3[2]}, {nw[0], nw[1], nw[2]}, {x3[0], x3[1], x3[2]}}, 3, C, c.eps,
                             g_s);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y16[j] = y16[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, 1, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms(W.h, nw[j], 1, C, c.eps, x3[j], g_s);
            }
        }
        // the projections, straight over the blocks
        float *q_p, *k_p, *v_p, *r_p, *gate_p, *kd_p = nullptr, *vd_p = nullptr;
        // (k's and v's short convs ride their products' launches - mv1c - and the sinks the clips' launch below)
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;   // q | k | v | r | gate
            q_p = W.qkv, k_p = q_p + HD, v_p = k_p + KD, r_p = v_p + KD, gate_p = r_p + HR;
            if (!sep) {
                mv1c(m, W.xq, W.qkv, k::MvConv{HD, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv},
                     k::MvConv{HD + KD, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv});
            } else if (m.q8) {   // (q, k and v each with its input: k's and v's rows take theirs, one launch)
                k::mv_q8p_conv(m.q8, m.q8d, m.N, m.K, W.xq, W.qkv,
                               k::MvConv{HD, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv},
                               k::MvConv{HD + KD, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv}, g_s,
                               k::MvAlt{W.xk, HD, KD}, k::MvAlt{W.xv, HD + KD, KD});
            } else {
                mv1(mat_rows(m, 0, HD), W.xq, W.qkv);
                mv1c(mat_rows(m, HD, KD), W.xk, k_p, k::MvConv{0, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv});
                mv1c(mat_rows(m, HD + KD, KD), W.xv, v_p,
                     k::MvConv{0, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv});
                mv1(mat_rows(m, HD + 2 * KD, m.N - HD - 2 * KD), W.xq, W.qkv + HD + 2 * KD);
            }
        } else {
            const Mat& m = Ly.wqrg;     // q | r | gate
            mv1(m, W.xq, W.qkv);
            q_p = W.qkv, r_p = q_p + HD, gate_p = r_p + HR;
            k_p = W.kk, v_p = W.vv, kd_p = W.dyn, vd_p = W.dyn + (size_t) c.KV * 4;
            k::mv_f16(Ly.sc_k_dyn16, c.KV * 4, C, W.xk, kd_p, g_s);
            k::mv_f16(Ly.sc_v_dyn16, c.KV * 4, C, W.xv, vd_p, g_s);
            mv1c(Ly.wk, W.xk, k_p, k::MvConv{0, KD, Ly.h_k, Ly.sc_k, kd_p, c.KV, nullptr, W.kconv});
            mv1c(Ly.wv, W.xv, v_p, k::MvConv{0, KD, Ly.h_v, Ly.sc_v, vd_p, c.KV, nullptr, W.vconv});
        }
        // the clips, the token's K and V into the cache at its position, the attention
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int P = Ly.sliding ? P_sl : P_full;
        // the attention on the tensor cores, from an FP16 copy of q (IK2_ATTN_MMA=0: the scalar kernels - a layer
        // without a window, its keys the whole context, is bound by their arithmetic)
        const bool mma = g_attn_mma == 1 || (g_attn_mma == 2 && !Ly.sliding);
        const int ring = Ly.sliding ? Ly.kv_cap : 0;
        const int ns = Ly.sliding ? std::min(g_mma_split, std::max(1, (c.window + 63) / 64)) : g_mma_split;
        uint16_t* q16 = mma ? W.x16 : nullptr;
        // (a streamed visit: the kernel's blocks slot by slot from the ring, then their combine - the same partials)
        const bool rung = mma && cur_part < parts.size() && parts[cur_part].vis == vis;
        auto ring_parts = [&](auto&& part_launch) {
            for (; cur_part < parts.size() && parts[cur_part].vis == vis; ++cur_part) {
                const RingPart& p = parts[cur_part];
                const int s = (int) (cur_part % kKvRing);
                CU(cudaStreamWaitEvent(g_s, g_ring_ready[s], 0));
                if (p.hi > qpos) {   // (the token's row, its prep's)
                    const size_t o = (size_t) qpos * row_b, d = (size_t) (qpos - p.lo) * row_b;
                    CU(cudaMemcpyAsync(g_ring_k[s] + d, host_rows(M.V[vis], false) + o, row_b, cudaMemcpyDefault, g_s));
                    CU(cudaMemcpyAsync(g_ring_v[s] + d, host_rows(M.V[vis], true) + o, row_b, cudaMemcpyDefault, g_s));
                }
                part_launch(g_ring_k[s] - (size_t) p.lo * row_b, g_ring_v[s] - (size_t) p.lo * row_b, p.b0, p.b1 - p.b0);
                CU(cudaEventRecord(g_ring_done[s], g_s));
                if (next_copy < parts.size()) issue_copy();
            }
        };
        if (g_kv_fp8) {
            k::prep_qkv_r_fp8_at(q_p, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, Ly.r_clip, c.H, c.KV, c.D, c.d_rel,
                                 c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap,
                                 k_scale, v_scale, q16, g_s, Ly.sink16, W.xq, C, W.sink);
            if (rung) {
                ring_parts([&](uint8_t* kr, uint8_t* vr, int b0, int nbk) {
                    k::attn_decode_mma_fp8(q16, r_p, W.sink, kr, vr, ring, c.H, c.KV, W.pos, 0, ns, qk_scale / k_scale,
                                           1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p,
                                           W.x16, g_s, b0, nbk, 1);
                });
                k::attn_decode_mma_fp8(q16, r_p, W.sink, Ly.kc8, Ly.vc8, ring, c.H, c.KV, W.pos, 0, ns,
                                       qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg,
                                       W.o, gate_p, W.x16, g_s, 0, 0, 2);
            } else if (mma)
                k::attn_decode_mma_fp8(q16, r_p, W.sink, Ly.kc8, Ly.vc8, ring, c.H, c.KV, W.pos, 0, ns,
                                       qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg,
                                       W.o, gate_p, W.x16, g_s);
            else
                k::attn_decode_fp8_at(q_p, r_p, W.sink, Ly.kc8, Ly.vc8, Ly.sliding ? Ly.kv_cap : 0, c.H, c.KV, W.pos, P,
                                      qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg,
                                      W.o, g_s);
        } else {
            k::prep_qkv_r_f16_at(q_p, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, Ly.r_clip, c.H, c.KV, c.D, c.d_rel,
                                 c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap, q16,
                                 g_s, Ly.sink16, W.xq, C, W.sink);
            if (rung) {
                ring_parts([&](uint8_t* kr, uint8_t* vr, int b0, int nbk) {
                    k::attn_decode_mma_f16(q16, r_p, W.sink, (uint16_t*) kr, (uint16_t*) vr, ring, c.H, c.KV, W.pos, 0,
                                           ns, qk_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p,
                                           W.x16, g_s, b0, nbk, 1);
                });
                k::attn_decode_mma_f16(q16, r_p, W.sink, Ly.kc, Ly.vc, ring, c.H, c.KV, W.pos, 0, ns, qk_scale,
                                       Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, W.x16, g_s, 0, 0, 2);
            } else if (mma)
                k::attn_decode_mma_f16(q16, r_p, W.sink, Ly.kc, Ly.vc, ring, c.H, c.KV, W.pos, 0, ns, qk_scale,
                                       Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, W.x16, g_s);
            else
                k::attn_decode_f16_at(q_p, r_p, W.sink, Ly.kc, Ly.vc, Ly.sliding ? Ly.kv_cap : 0, c.H, c.KV, W.pos, P,
                                      qk_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s);
        }
        if (!mma) k::gate_mul_f16(W.o, gate_p, (size_t) HD, W.x16, true, g_s);   // (the tensor cores' merge has it)
        // the output projection with its short conv (and the stream added, but where a block starts: there the
        // stream joins the blocks and starts again)
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
        const bool ab = abl::cur();   // (--ablate: the conv's output alone, projected, then the stream added)
        mv1c(Ly.wo, W.o, W.tmp, k::MvConv{0, C, Ly.h_attn, Ly.sc_attn, nullptr, 0, first || ab ? nullptr : W.h, W.r});
        if (ab) abl_write(W.r, first ? nullptr : W.h, 1, C);
        if (first) ++nb;
        // the MoE: its input, the router and the picks' tables on the device, the experts
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, 1, C, 1e-6f, W.xq, g_s);
                k::loop_gate(W.xq, msg + (size_t) 3 * C, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], 1, C, c.rank,
                             1e-6f, W.lp_g, W.xq, g_s);
                k::rms(W.xq, Ly.ffn_norm, 1, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        g_ahead.nl = -1;
        if (g_ahead.on && vis + 1 < c.n_visit) {   // (the look-ahead: the next visit's router on this input, a side stream)
            const Layer& Ln = M.L[M.V[vis + 1].l];
            g_ahead.nl = M.V[vis + 1].l, g_ahead.par = vis & 1;
            CU(cudaEventRecord(g_ahead.ev_x, g_s));
            CU(cudaStreamWaitEvent(g_ahead.s, g_ahead.ev_x, 0));
            k::mv_f16(Ln.router16, c.E, C, W.xq, g_ahead.rlog, g_ahead.s);
            k::route(g_ahead.rlog, Ln.probs_b, 1, c.E, g_ahead.n, c.route_scale, g_ahead.top, g_ahead.w, g_ahead.s);
            for (int p = 0; p < g_n_peer; ++p)   // (each peer's copy: a visit's parity each, so none is overwritten early)
                if (g_peer[p].as)
                    CU(cudaMemcpyAsync(g_peer[p].atop[g_ahead.par], g_ahead.top, (size_t) g_ahead.n * 4,
                                       cudaMemcpyDeviceToDevice, g_ahead.s));
            CU(cudaEventRecord(g_ahead.ev_top, g_ahead.s));
        }
        k::mv_f16(Ly.router16, c.E, C, W.xq, W.rlog, g_s);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + c.K);
        // (NVFP4 experts go through the tensor cores, their input as two FP16 limbs the router's launch writes)
#ifdef MAYA_GPU_PORTABLE   // (AMD: the scalar kernels read the blocks faster than the mma's layouts on the shuffles)
        static const int exp_mma = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 0;
#else
        static const int exp_mma = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 1;
#endif
        const bool exp_tc = exp_mma && !g_lane && k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F);
        if (g_two.on)   // (two GPUs: GPU 1's picks there, beside GPU 0's - through the ring when IK2_PEER_DIRECT_SIGNAL=1)
            for (int p = 0; p < g_n_peer; ++p) {   // (more: each further GPU's picks there too)
#if !defined(MAYA_GPU_PORTABLE)   // (the ring is NVIDIA's: g_two.mail stays false in a HIP build)
                if (g_peer[p].mail) two_send_mail(M, l, W, exp_tc, g_peer[p]);
                else
#endif
                two_send(M, l, W, exp_tc, g_peer[p]);
            }
        k::route_token(W.rlog, Ly.probs_b, c.E, c.K, c.route_scale, Ly.tab_tok ? Ly.tab_tok : Ly.tab_blob, Ly.tab_sc[0],
                       Ly.tab_sc[1], Ly.tab_sc[2], rtop, rw, W.blob, W.tok, W.inv, W.sg, W.su, W.wt, g_s, W.xq, C,
                       exp_tc ? (uint16_t*) W.gu32 : nullptr);
#ifdef MAYA_USE_SYCL
        bool xp_done = false;   // (IK2_HFETCH: the visit's experts queued with its copies)
#endif
        if (g_off) {   // (the offload path: the picks the tier does not hold copied into staging, their slots filled)
            const auto& st = g_offs.stage[g_offs.pool[l]];
            if (g_lane) {   // (lane parity: every expert in ik2_exact.h's sums, the CPU lane beside the fetch)
                k::off_lane_plan(W.blob, rtop, c.K, l * c.E, g_offs.host[l], g_offs.tab ? 0 : Ly.slot_bytes, st, g_offs.fl, g_offs.cnt,
                                 g_offs.heat, g_offs.cost, g_offs.fmt[l], W.xq, C, W.sg, W.su, l, g_offs.job_d,
                                 g_offs.ls, g_offs.cls, g_s, g_two.on);
                k::off_fetch_copy(g_offs.fl, Ly.slot_bytes, g_offs.blocks, g_s);
                off_gu_x(Ly, c, W.blob, g_offs.cls, c.K, W.xq, W.sg, W.su, g_offs.hx, g_s);
                off_dn_x(Ly, c, W.blob, g_offs.cls, c.K, g_offs.hx, W.y32, g_s);
                k::off_lane_wait(g_offs.ls, g_offs.done_d, C, W.y32, g_s);
                if (g_two.on)   // (lane parity on the split: the other GPUs' rows, their exact sums)
                    for (int p = 0; p < g_n_peer; ++p) {
#if !defined(MAYA_GPU_PORTABLE)
                        if (g_peer[p].mail) two_take_mail(M, W, l, p);
                        else
#endif
                        two_take(M, W, l, p);
                    }
                combine_write(W, Ly, c.K, C, abl::cur());
                continue;
            }
            if (g_mpart.on) {   // (IK2_PART: the misses in parts on every GPU - part_one / part_two, the rows taken)
                const int Cd = g_mpart.Cd;
                k::off_fetch_plan(W.blob, rtop, c.K, l * c.E, g_offs.host[l], g_offs.tab ? 0 : Ly.slot_bytes, st,
                                  g_offs.fl, g_offs.cnt, g_offs.heat, g_s);   // (the heat and the counts: no copy here)
                if (g_ahead.pend) {   // (the look-ahead's plan for this visit done before this one's)
                    CU(cudaStreamWaitEvent(g_s, g_ahead.ev_d, 0));
                    g_ahead.pend = false;
                }
                part_one(M, l, 0, g_mpart.g0, g_s, W.blob, rtop, W.tok, W.xq, W.sg, W.su, W.h16, W.y32,
                         g_mpart.g0.st[g_offs.pool[l]]);
                part_ahead(M, 0, g_mpart.g0, g_ahead.nl >= 0 ? M.L[g_ahead.nl].tab_tok : nullptr, g_ahead.top,
                           g_mpart.g0.st, g_ahead.fl, g_ahead.ev_d, g_ahead.pend, true);
                for (int p = 0; p < g_n_peer; ++p) two_send_part(M, l, p);
                part_two(M, l, 0, g_mpart.g0, g_s);
                k::OffPtrs src{}, whole{};   // (every other GPU's rows in one take, read where they are)
                src.p[0] = g_mpart.g0.ypart;
                for (int p = 0; p < g_n_peer; ++p) {
                    CU(cudaStreamWaitEvent(g_s, g_peer[p].ev_y, 0));
                    src.p[p + 1] = g_mpart.peer[p].ypart, whole.p[p] = g_peer[p].y32;
                }
                k::part_take_y(src, whole, g_mpart.nf, c.K, Cd, C, W.blob, rtop, g_fhold_d + (size_t) l * c.E, kPartBy,
                               W.y32, g_s);
                if (g_ahead.pend) {   // (its plan's reads of the predicted picks (and the predictor's of W.xq) done)
                    CU(cudaStreamWaitEvent(g_s, g_ahead.ev_d, 0));
                    g_ahead.pend = false;
                }
                combine_write(W, Ly, c.K, C, abl::cur());
                continue;
            }
            if (g_ahead.pend) {
#ifdef MAYA_USE_SYCL
                if (g_ahead.host && !g_hf.ahead) ahead_host_copies();
#endif
                CU(cudaStreamWaitEvent(g_s, g_ahead.ev_d, 0));
                g_ahead.pend = false;
            }
            k::off_fetch_plan(W.blob, rtop, c.K, l * c.E, g_offs.host[l], g_offs.tab ? 0 : Ly.slot_bytes, st, g_offs.fl, g_offs.cnt,
                              g_offs.heat, g_s);
#ifdef MAYA_USE_SYCL
            if (g_hf.on) {
                size_t sb_ahead = 0;
                if (g_hf.ahead && g_ahead.nl >= 0) {   // (the look-ahead's plan in line: one list more for the host)
                    const Layer& Ln = M.L[g_ahead.nl];
                    const k::OffStage& sn = g_offs.stage[g_offs.pool[g_ahead.nl]];
                    const int cap = ahead_cap(sn, c.K);
                    if (cap > 0) {
                        k::off_ahead_plan(Ln.tab_tok ? Ln.tab_tok : Ln.tab_blob, nullptr, g_ahead.top, g_ahead.n,
                                          g_ahead.nl * c.E, g_offs.host[g_ahead.nl], g_offs.tab ? 0 : Ln.slot_bytes, sn,
                                          g_ahead.fl, g_offs.cnt, cap, g_s);
                        sb_ahead = Ln.slot_bytes;
                    }
                    g_ahead.nl = -1;
                }
                hfetch_visit(c, Ly, W, sb_ahead);
                xp_done = true;
            } else
#endif
            k::off_fetch_copy(g_offs.fl, Ly.slot_bytes, g_offs.blocks, g_s);
            if (g_ahead.nl >= 0) {   // (the look-ahead: GPU 0's share of the next visit's likely misses, after its copies)
                const int nl = g_ahead.nl;
                const Layer& Ln = M.L[nl];
                const k::OffStage& sn = g_offs.stage[g_offs.pool[nl]];
                const int cap = ahead_cap(sn, c.K);
                if (cap > 0) {
                    CU(cudaEventRecord(g_ahead.ev_f, g_s));
                    CU(cudaStreamWaitEvent(g_ahead.s, g_ahead.ev_f, 0));
                    k::off_ahead_plan(Ln.tab_tok ? Ln.tab_tok : Ln.tab_blob, nullptr, g_ahead.top, g_ahead.n, nl * c.E,
                                      g_offs.host[nl], g_offs.tab ? 0 : Ln.slot_bytes, sn, g_ahead.fl, g_offs.cnt, cap,
                                      g_ahead.s);
#ifdef MAYA_USE_SYCL
                    if (g_ahead.host) {
                        CU(cudaEventRecord(g_ahead.ev_p, g_ahead.s));
                        g_ahead.sb = Ln.slot_bytes;
                    } else {
#endif
                    k::off_fetch_copy(g_ahead.fl, Ln.slot_bytes, g_offs.blocks, g_ahead.s);
                    CU(cudaEventRecord(g_ahead.ev_d, g_ahead.s));
#ifdef MAYA_USE_SYCL
                    }
#endif
                    g_ahead.pend = true;
                }
            }
        }
#ifdef MAYA_USE_SYCL
        if (xp_done) {
        } else
#endif
#ifdef IK2_EXL3
        if (Ly.ty[0] == kEXL3) exl3_experts(Ly, c, W.blob, W.xq, W.y32, g_s);
        else
#endif
        if (exp_tc) {
            k::experts_gate_up_swiglu_mma(W.blob, c.K, Ly.eb[0], (const uint16_t*) W.gu32, C, c.F, W.sg, W.su,
                                          c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_down_mma(W.blob, c.K, Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
        } else {
            k::experts_gate_up_swiglu(W.blob, W.tok, c.K, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq, C, c.F, W.sg, W.su,
                                      c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_down(W.blob, c.K, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
        }
        if (g_two.on)
            for (int p = 0; p < g_n_peer; ++p) {
#if !defined(MAYA_GPU_PORTABLE)
                if (g_peer[p].mail) two_take_mail(M, W, l, p);
                else
#endif
                two_take(M, W, l, p);
            }
        if (g_ahead.nl >= 0) CU(cudaStreamWaitEvent(g_s, g_ahead.ev_top, 0));   // (its reads of W.xq done)
        combine_write(W, Ly, c.K, C, abl::cur());
    }
    if (out_mode == OutMode::kNone) return;
    {   // the head
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
        if (g_taps)
            CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, Cb, cudaMemcpyDeviceToDevice, g_s));
        mv1(M.out_w, W.xq, W.logits);
        if (out_mode == OutMode::kArgmax) {
            k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, 4, cudaMemcpyDeviceToHost, g_s));
        } else if (out_mode == OutMode::kCand) {   // (the softcap keeps the logits within +- logit_cap)
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            k::cand_topk(W.logits, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap, W.cand_part, W.cand_d, g_s);
            CU(cudaMemcpyAsync(W.cand_h, W.cand_d, (size_t) (2 + 2 * kCandCap) * 4, cudaMemcpyDeviceToHost, g_s));
        } else {
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            CU(cudaMemcpyAsync(W.logits_h, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

// KV lending (the offload path with the whole cache in VRAM): the part of the full visits' K / V that no position
// has reached yet holds extra experts - the most picked a byte first, at the top of the cache - and gives them back
// as the context grows (at a request's start, a prompt chunk's or a token's, never inside one: the token path's
// tables then say null and the expert is fetched again).  An expert is the same bytes wherever it sits and the
// kernels are the same, so the answers are those of the layout without lending.  IK2_LEND=0: off.
struct LendSlot {
    int key = 0, buf = 0;   // l * E + e; the buffer it sits in
    size_t lo = 0;          // its first byte in the buffer
    int pos_lo = 0;         // the first position whose K / V row it covers
    int state = 0;          // 0 placed (not copied yet), 1 its copy in flight, 2 landed (in the tables)
};
struct LendState {
    bool on = false;
    std::vector<uint8_t*> buf;           // the full visits' K and V
    size_t buf_bytes = 0, row_bytes = 0; // (each buffer: kv_cap rows of row_bytes)
    std::vector<size_t> top;             // [buf] the lowest byte lent (buf_bytes: none)
    std::vector<LendSlot> slots;
    std::vector<const uint8_t*> ptr;     // [n_layer * E] the lent copy (landed) or null
    std::vector<char> placed;            // [n_layer * E] a slot of its own (any state)
    std::vector<double> value;           // [n_layer * E] the profile's picks (empty: the decode's heat)
    int floor = 1 << 30;                 // the lowest position a lent expert covers
    int want = -1;                       // a request's prompt end: lend at its first token (lend_ask)
    cudaStream_t st = nullptr;
    cudaEvent_t ready = nullptr, from = nullptr;
    bool pending = false;                // a batch's copies in flight on st (the tables take it once it landed)
    uint64_t n_lent = 0, n_back = 0;
    double t_lend = 0;
};
LendState g_lend;
int kLendRoom = 8192;   // positions kept free above a request's prompt and the latest token (IK2_LEND_ROOM: tests)
constexpr int kLendGuard = 1024;  // a token or chunk this near a lent expert gives it back first
constexpr int kLendBatch = 64;    // experts a batch (~0.3 GB; one in flight, the next started at a token's start)
// Work-buffer lending (the offload path, one GPU): the prompt's work buffers are sized for a chunk of --chunk
// tokens and a token uses their first rows only, so between prompts the rows past the first kWlKeep of each hold
// extra experts - the next most picked after the tier's and the K / V rows' - and give them back before a prompt
// chunk runs (the tables say null first, in stream order; the experts come back at the next answer's first tokens,
// a batch at a time).  The same bytes and kernels wherever an expert sits: the answers are those without it.
// IK2_WLEND=0: off.  IK2_WLEND_CHECK=1 (tests): every lent expert compared with its bytes in RAM when it is given
// back and at the end.
struct WorkLendRegion {
    uint8_t* p = nullptr;
    size_t bytes = 0, keep = 0, top = 0;   // (top: the lowest byte lent)
    const char* name = "";
    bool own = false;   // (the headroom's block: no prompt buffer - its experts stay through prompts)
};
struct WorkLendSlot {
    int key = 0, reg = 0;   // l * E + e; its region
    size_t lo = 0;
    int state = 0;          // as LendSlot's
};
struct WorkLend {
    bool on = false, filled = false, pending = false, check = false;
    std::vector<WorkLendRegion> reg;
    std::vector<WorkLendSlot> slots;
    std::vector<const uint8_t*> ptr;   // [n_layer * E] the lent copy (landed) or null
    std::vector<char> placed;          // [n_layer * E]
    cudaStream_t st = nullptr;
    cudaEvent_t ready = nullptr, from = nullptr;
    size_t room = 0;
    uint64_t n_lent = 0, n_back = 0, n_bad = 0, n_checked = 0;
    double t_host = 0;
    // (IK2_HEADROOM_MB=N, a setting: the card's free memory above N MiB holds experts too - a block of its own, read
    //  again at every request, prompt chunk and 64th token, freed when other programs leave less than half of N free
    //  and taken again after kHrQuiet requests with the room back)
    bool hr_on = false;
    size_t hr_floor = 0;
    int hr_reg = -1, hr_quiet = 0, hr_tok = 0;
    uint64_t hr_grows = 0, hr_drops = 0;
};
WorkLend g_wl;
constexpr int kHrQuiet = 3;
constexpr int kWlBatch = 16;   // experts a batch where the tokens' fetches share the bus (a prompt waits for the one in flight)
constexpr int kWlKeep = 128;   // rows of a work buffer a token or window may use (windows: 8 tokens at most)

void off_tables(Model& M) {
    ExpertCache& EC = g_dev[0].EC;
    if (g_offs.tick == EC.tick) return;
    const Config& c = M.c;
    static std::vector<const uint8_t*> tab;
    tab.resize((size_t) c.n_layer * c.E);
    for (int l = 0; l < c.n_layer; ++l) {
        const auto& P = EC.pools[EC.layer_pool[l]];
        for (int e = 0; e < c.E; ++e) {
            const int s = EC.loc[(size_t) l * c.E + e];
            tab[(size_t) l * c.E + e] = s >= 0 && s < P.n_active ? P.at(s)
                                        : g_two.on && g_held[(size_t) l * c.E + e] ? (const uint8_t*) k::kHeldElsewhere
                                                                                      : nullptr;
            if (!tab[(size_t) l * c.E + e] && g_lend.on)   // (never on two GPUs: lend_init)
                tab[(size_t) l * c.E + e] = g_lend.ptr[(size_t) l * c.E + e];
            if (!tab[(size_t) l * c.E + e] && g_wl.on) tab[(size_t) l * c.E + e] = g_wl.ptr[(size_t) l * c.E + e];
        }
    }
    for (int l = 0; l < c.n_layer; ++l)   // (on the compute stream: after whatever still reads them)
        CU(cudaMemcpyAsync(M.L[l].tab_blob, tab.data() + (size_t) l * c.E, (size_t) c.E * sizeof(void*),
                           cudaMemcpyHostToDevice, g_s));
    static std::vector<const uint8_t*> tok;
    if (g_pfetch) {   // (the token path's: the experts the other GPUs fetch marked as theirs too)
        tok = tab;
        for (size_t i = 0; i < tok.size(); ++i)
            if (!tok[i] && g_fby[i]) tok[i] = g_fby[i] == kPartBy ? kFetchHere : (const uint8_t*) k::kHeldElsewhere;
        for (int l = 0; l < c.n_layer; ++l)
            CU(cudaMemcpyAsync(M.L[l].tab_tok, tok.data() + (size_t) l * c.E, (size_t) c.E * sizeof(void*),
                               cudaMemcpyHostToDevice, g_s));
    }
    CU(cudaStreamSynchronize(g_s));   // (tab is the source until then)
    g_offs.tick = EC.tick;
}

// Two GPUs, at load (GPU 0's offload tier planned, the rest of the experts pinned): GPU 1 takes the most picked a byte
// (the profile's picks; value) of the experts GPU 0's tier does not hold, as many as its memory holds; then its
// tables, scales, router bias and token buffers, the link between the two GPUs (mm3_link.cuh) and GPU 0's tables
// with GPU 1's experts marked.  False: GPU 1 holds none (GPU 0 alone then).
// (--gpus N: GPUs 1 .. N-1 in turn, each taking the next of the same order as its memory holds - GPU 1's share is the
// two-GPU split's; a GPU that holds none is left out; g_hold_d says which GPU holds which expert)
bool two_setup_one(Model& M, ExpertCache& EC, const std::vector<int>& cand, const std::vector<double>& value, int p,
                   int cls0, bool whole_gib, double& v_got, size_t reserve);
size_t two_room(int cls0, bool whole_gib, size_t* free_out);
void pfetch_setup(Model& M, const std::vector<char>& tier, const std::vector<double>& value);
}  // namespace (split_pin_rest: defined with the IK2_HOT code, outside it)
void split_pin_rest(Model& M, ExpertCache& EC);
namespace {
bool two_setup(Model& M, ExpertCache& EC, const std::vector<double>& value) {
    const Config& c = M.c;
    const int E = c.E, nE = c.n_layer * c.E;
    CU(cudaSetDevice(0));
    const int cls0 = k::arch_class();
    std::vector<char> tier(nE, 0);
    for (int l = 0; l < c.n_layer; ++l) {
        const auto& P = EC.pools[EC.layer_pool[l]];
        for (int e = 0; e < E; ++e) {
            const int s = EC.loc[(size_t) l * E + e];
            tier[(size_t) l * E + e] = s >= 0 && s < P.n_active;
        }
    }
    std::vector<int> cand;
    for (int i = 0; i < nE; ++i)
        if (!tier[i]) cand.push_back(i);
    auto val = [&](int i) { return value.empty() ? 1.0 : value[(size_t) i] + 1.0; };
    if (g_tier_rank.size() == (size_t) nE)   // (the tier's whole-layer order: GPU 1 takes the next in it)
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return g_tier_rank[a] < g_tier_rank[b]; });
    else
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) {
            return val(a) / (double) M.L[a / E].slot_bytes > val(b) / (double) M.L[b / E].slot_bytes;
        });
    if (cand.empty()) {
        std::printf("two GPUs: GPU 0's tier holds every expert - GPU 0 alone\n");
        return false;
    }
    g_held.assign(nE, 0);
    g_n_peer = 0;
    double v_all = 0, v_got = 0;
    for (int i = 0; i < nE; ++i) v_all += val(i);
    // (3+ GPUs with one of another kind than GPU 0: every card's room in whole GiB - a room that drifts by a few MB
    //  between starts moves where the next card's share starts, and so which experts the other kind computes)
    bool mixed = false;
    for (int d = 1; g_peer_want > 1 && d <= g_peer_want; ++d) {
        CU(cudaSetDevice(d));
        mixed = mixed || k::arch_class() != cls0;
    }
    CU(cudaSetDevice(0));
    // (the misses on every GPU's link - g_pfetch: GPUs of one kind, the pinned experts at the same address on every
    //  GPU (not Windows' table), IK2_SPLIT_FETCH=0: GPU 0 fetches them all, as before; only where the split leaves
    //  experts in host memory - each peer's staging then comes out of its room)
    size_t reserve = 0;
    {
        const char* pf = getenv("IK2_SPLIT_FETCH");
        bool want = !(pf && *pf && !std::atoi(pf)) && !g_offs.tab && !g_offs.stage.empty();
        for (int d = 1; want && d <= g_peer_want; ++d) {
            CU(cudaSetDevice(d));
            want = k::arch_class() == cls0;
        }
        CU(cudaSetDevice(0));
        if (want) {
            size_t st_b = 0, need = 0, rooms = 0;
            for (const auto& st : g_offs.stage) st_b += (size_t) st.n * st.sb;
            for (int i : cand) need += M.L[i / E].slot_bytes;
            for (int d = 1; d <= std::min(g_peer_want, kMaxPeers); ++d) {
                CU(cudaSetDevice(d));
                rooms += two_room(cls0, mixed, nullptr);
            }
            CU(cudaSetDevice(0));
            if (need > rooms) reserve = st_b;   // (else every expert finds a GPU: nothing to fetch)
        }
    }
    for (int d = 1; d <= g_peer_want; ++d) {
        if (g_n_peer == kMaxPeers) break;
        TwoGpu& T = g_peer[g_n_peer];
        T.dev = d;
        if (two_setup_one(M, EC, cand, value, g_n_peer, cls0, mixed, v_got, reserve)) ++g_n_peer;
        else if (d == 1)
            break;   // (GPU 1 is the one IK2_PF_GPU1 / IK2_DRAFT_GPU and their link use: the cards after it left out too)
    }
    CU(cudaSetDevice(0));
    if (g_n_peer == 0) {
        if (g_peer_want > 1)
            std::printf("the split: GPU 1 holds no experts - GPU 0 alone (the config's gpu list picks the cards)\n");
        return false;
    }
    if (g_n_peer > 1) {   // (which GPU holds which expert, for the takes: k::HeldBy)
        g_hold_d = dalloc<uint8_t>((size_t) nE);
        CU(cudaMemcpy(g_hold_d, g_held.data(), (size_t) nE, cudaMemcpyHostToDevice));
    }
    for (int p = 0; p < g_n_peer; ++p) g_peer[p].on = true;
    split_pin_rest(M, EC);   // (split_unpin_plan's experts no GPU took: pinned before anything reads them)
    if (reserve) pfetch_setup(M, tier, value);
    g_offs.tick = ~0ull;   // (GPU 0's tables again: the other GPUs' experts marked)
    off_tables(M);
    if (g_n_peer > 1) {
        size_t b = 0;
        int n = 0;
        for (int p = 0; p < g_n_peer; ++p) b += g_peer[p].bytes, n += g_peer[p].n_exp;
        std::printf("the split: %d GPUs - GPU 0 and %d beside it hold %d experts (%.1f GiB, %.0f%% of the profile's picks); "
                    "a token's experts on all of them, %s\n", 1 + g_n_peer, g_n_peer, n,
                    b / 1073741824.0, 100.0 * v_got / v_all,
                    g_pfx.want ? "a prompt's on all of them too" : "every prompt on GPU 0");
        std::fflush(stdout);
    }
    return true;
}
// the current GPU's room for the split's experts: what is free less a quarter of a GiB (IK2_ROOM1_MB) and its token
// buffers; GPUs of two kinds compute a row each their own way, so the split must not move between starts there: whole
// GiB.  (free: what mem_info said)
size_t two_room(int cls0, bool whole_gib, size_t* free_out) {
    size_t fr = 0, tot = 0;
    CU(mem_info(&fr, &tot));
    const size_t keep = (size_t) (getenv("IK2_ROOM1_MB") ? std::atof(getenv("IK2_ROOM1_MB")) : 256.0) * 1048576.0 +
                        ((size_t) 8 << 20);
    size_t room = fr > keep ? fr - keep : 0;
    if (cls0 != k::arch_class() || whole_gib) room &= ~(((size_t) 1 << 30) - 1);
    if (free_out) *free_out = fr;
    return room;
}
// The split's share kept out of RAM (Linux, a model without looped layers - Inkling 2 Small - whose prompts run each
// GPU's experts on that GPU, pfx_plan; a short prompt's or an outsize expert's bytes from where the files are mapped,
// copy_in).  Before the experts GPU 0's tier does not hold are read and pinned, the ones the other GPUs will take are
// marked as the tier's are (nopin: no copy in host memory, copied to their GPU from the files' mapping), so the RAM
// holds only the experts no GPU holds: 2 x 16 GB with 125 GB of RAM runs Small instead of filling the RAM before GPU 1
// is used.  IK2_SPLIT_PIN=1: every one pinned (as before); =0: marked always; unset: only where the RAM does not hold
// them all with 2 GiB beside them (a PC that runs today runs as before).  A marked expert the split does not take
// after all is read and pinned after it (split_pin_rest).  The number marked (g_split_unpin).
int g_split_unpin = 0;
int split_unpin_plan(Model& M, const std::vector<double>& value) {
#if defined(_WIN32) || defined(MAYA_GPU_PORTABLE)
    (void) M, (void) value;
    return 0;
#else
    const Config& c = M.c;
    const char* sp = getenv("IK2_SPLIT_PIN");
    const char* pv = getenv("IK2_PFX");
    if (!g_two.want || c.n_pass != 1 || g_ep || g_tp || (sp && *sp && std::atoi(sp)) || (pv && *pv && !std::atoi(pv)) ||
        (getenv("IK2_PF_GPU1") && std::atoi(getenv("IK2_PF_GPU1"))))
        return 0;
    const int E = c.E, nE = c.n_layer * E;
    auto unheld = [&](int i) { return !M.L[(size_t) i / E].nopin[(size_t) (i % E)]; };
    size_t all = 0;
    std::vector<int> cand;
    for (int i = 0; i < nE; ++i)
        if (unheld(i)) all += M.L[(size_t) i / E].slot_bytes, cand.push_back(i);
    const size_t av = host_ram_avail();
    if (!(sp && *sp) && (!av || all + ((size_t) 2 << 30) <= av)) return 0;
    auto val = [&](int i) { return value.empty() ? 1.0 : value[(size_t) i] + 1.0; };
    if (g_tier_rank.size() == (size_t) nE)   // (two_setup's order: the next in the tier's, else picks a byte)
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return g_tier_rank[a] < g_tier_rank[b]; });
    else
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) {
            return val(a) / (double) M.L[a / E].slot_bytes > val(b) / (double) M.L[b / E].slot_bytes;
        });
    CU(cudaSetDevice(0));
    const int cls0 = k::arch_class();
    int n = 0;
    size_t b = 0;
    for (int d = 1; d <= std::min(g_peer_want, kMaxPeers); ++d) {   // (each GPU's free room now: the split's own
        CU(cudaSetDevice(d));                                         //  later is a little less - the rest pinned then)
        const size_t room = two_room(cls0, false, nullptr);
        size_t used = 0;
        for (int i : cand) {
            Layer& Ly = M.L[(size_t) i / E];
            if (Ly.nopin[(size_t) (i % E)] || used + Ly.slot_bytes > room) continue;
            used += Ly.slot_bytes, Ly.nopin[(size_t) (i % E)] = 1, ++n;
        }
        b += used;
    }
    CU(cudaSetDevice(0));
    if (n)
        std::printf("the split: %d experts (%.1f GiB) for the other GPUs kept out of RAM - copied to them from the "
                    "files (the RAM holds %.1f GiB of experts: %.1f GiB free, IK2_SPLIT_PIN=1 pins every one)\n", n,
                    b / 1073741824.0, (all - b) / 1073741824.0, av / 1073741824.0);
    std::fflush(stdout);
    return n;
#endif
}
bool two_setup_one(Model& M, ExpertCache& EC, const std::vector<int>& cand, const std::vector<double>& value, int p,
                   int cls0, bool whole_gib, double& v_got, size_t reserve) {
    const Config& c = M.c;
    TwoGpu& T = g_peer[p];
    const int C = c.C, K = c.K, E = c.E, nE = c.n_layer * c.E;
    auto val = [&](int i) { return value.empty() ? 1.0 : value[(size_t) i] + 1.0; };
    CU(cudaSetDevice(T.dev));
    const int cls1 = k::arch_class();
    cudaDeviceProp p1{};
    CU(cudaGetDeviceProperties(&p1, T.dev));
    size_t fr = 0;
    size_t room = two_room(cls0, whole_gib, &fr);
    room = room > reserve ? room - reserve : 0;   // (g_pfetch: its staging, allocated after its experts)
    T.own.assign(nE, 0);
    T.n_exp = 0;
    std::vector<int> per(c.n_layer, 0);
    size_t used = 0;
    double v_own = 0, v_all = 0;
    for (int i = 0; i < nE; ++i) v_all += val(i);
    // (split_unpin_plan's experts - not in host memory - first, then the order; without them one pass, as before)
    for (int pass = g_split_unpin ? 0 : 1; pass < 2; ++pass)
        for (int i : cand) {
            if (g_held[i] || T.own[i]) continue;   // (an earlier GPU's, or taken in the first pass)
            if (pass == 0 && !M.L[i / E].nopin[(size_t) (i % E)]) continue;
            const size_t sb = M.L[i / E].slot_bytes;
            if (used + sb > room) continue;   // (a smaller slot may still fit)
            used += sb, T.own[i] = 1, ++per[i / E], v_own += val(i), ++T.n_exp;
        }
    T.bytes = used;
    if (T.n_exp == 0) {
        if (p == 0 && g_peer_want == 1)
            std::printf("two GPUs: GPU 1 (%s) has no room for experts (%.1f GiB free) - GPU 0 alone\n", p1.name,
                        fr / 1073741824.0);
        else
            std::printf("the split: GPU %d (%s) has no room for experts (%.1f GiB free) - left out\n", T.dev, p1.name,
                        fr / 1073741824.0);
        CU(cudaSetDevice(0));
        return false;
    }
    for (int i = 0; i < nE; ++i)
        if (T.own[i]) g_held[i] = (uint8_t) (p + 1);
    v_got += v_own;
    CU(cudaStreamCreate(&T.s));
    CU(cudaEventCreateWithFlags(&T.ev_y, cudaEventDisableTiming));
    const double t0 = now();
    const uint64_t b0 = EC.bytes_up;
    T.tab.assign(c.n_layer, nullptr), T.bias.assign(c.n_layer, nullptr);
    for (auto& v : T.sc) v.assign(c.n_layer, nullptr);
    std::vector<float> hb(E);
    for (int l = 0; l < c.n_layer; ++l) {
        Layer& Ly = M.L[l];
        std::vector<const uint8_t*> tab(E, nullptr);
        uint8_t* blk = per[l] ? dalloc<uint8_t>((size_t) per[l] * Ly.slot_bytes) : nullptr;
        int j = 0;
        for (int e = 0; e < E; ++e) {
            if (!T.own[(size_t) l * E + e]) continue;
            uint8_t* dst = blk + (size_t) j++ * Ly.slot_bytes;
            EC.copy_in(Ly, e, dst, T.s);
            tab[e] = dst;
        }
        T.tab[l] = dalloc<const uint8_t*>(E);
        CU(cudaMemcpy(T.tab[l], tab.data(), (size_t) E * sizeof(void*), cudaMemcpyHostToDevice));
        for (int r = 0; r < 3; ++r)
            if (!Ly.scale[r].empty()) T.sc[r][l] = dev_f32(Ly.scale[r]);
        CU(cudaMemcpy(hb.data(), Ly.probs_b, (size_t) E * 4, cudaMemcpyDeviceToHost));
        T.bias[l] = dev_f32(hb);
    }
    CU(cudaStreamSynchronize(T.s));
    EC.bytes_up = b0;
    const int S = std::max(64, K);
    T.xq = dalloc<float>(C), T.rlog = dalloc<float>(E), T.route_d = dalloc<int>(2 * S);
    T.tok = dalloc<int>(S), T.inv = dalloc<int>(S), T.sg = dalloc<float>(S), T.su = dalloc<float>(S);
    T.wt = dalloc<float>(S), T.blob = dalloc<const uint8_t*>(S), T.gu32 = dalloc<float>((size_t) 2 * C);
    T.h16 = dalloc<uint16_t>((size_t) S * c.F), T.y32 = dalloc<float>((size_t) S * C);
    T.wx = dalloc<float>((size_t) kTwoWin * C), T.wlimbs = dalloc<uint16_t>((size_t) kTwoWin * 2 * C);
    T.wroute = dalloc<int>(2 * S), T.wn = dalloc<int>(S), T.wblob = dalloc<const uint8_t*>(S);
    T.wtok = dalloc<int>((size_t) S * k::kGroupMax), T.wrow = dalloc<int>((size_t) S * k::kGroupMax);
    if (g_lane) {   // (lane parity on the split: the exact kernels' h, every slot of class 0 - the GPU's own)
        T.hx = dalloc<float>((size_t) K * c.F), T.cls = dalloc<int>(K);
        CU(cudaMemset(T.cls, 0, (size_t) K * sizeof(int)));
    }
#ifdef IK2_EXL3
    if (c.exl3) {   // (an EXL3 pack: the window's h and groups; the kernels' scratch for its stream, before any graph)
        T.x3h = dalloc<float>((size_t) S * c.F);
        T.x3grp = dalloc<unsigned long long>(64 + (65 + 64 + 2) / 2 + 1);
        if (!ik2::exl3::prepare(T.s)) die("EXL3 kernels: GPU " + std::to_string(T.dev) + "'s scratch could not be allocated");
    }
#endif
    CU(cudaSetDevice(0));
    T.y_in = dalloc<float>((size_t) S * C);
    CU(cudaEventCreateWithFlags(&T.ev_x, cudaEventDisableTiming));
    const char* hs = getenv("IK2_HOST_STAGE");
    const char* hp = getenv("IK2_PEER");
    std::string err;
    const size_t yb = (size_t) K * C * 4;
    if (!T.link.setup({0, T.dev}, {0, 1, 1, 0}, {(void*) T.y_in, (void*) T.y32}, (size_t) S * C * 4, {g_dev[0].s, T.s},
                      hs && std::atoi(hs), hp && std::atoi(hp), yb, yb, "IK2_HOST_STAGE", err))
        die(err);
    CU(cudaSetDevice(0));
#ifndef MAYA_GPU_PORTABLE
    // (IK2_PEER_DIRECT_SIGNAL=1: the ring in host memory both cards map, its words at 0 - two_send_mail)
    if (const char* m = getenv("IK2_PEER_DIRECT_SIGNAL"); m && std::atoi(m)) {
        T.ml = k::mail_layout(C, c.E, K, kTwoWin);
        if (cudaHostAlloc((void**) &T.mail_h, T.ml.ring + 128, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            die("IK2_PEER_DIRECT_SIGNAL=1: the ring's host memory (" + std::to_string(T.ml.ring >> 10) + " KiB, pinned and mapped) did not come");
        }
        std::memset(T.mail_h, 0, T.ml.ring + 128);
        CU(cudaSetDevice(0));
        CU(cudaHostGetDevicePointer((void**) &T.mail_d0, T.mail_h, 0));
        CU(cudaEventCreateWithFlags(&T.ev_mail, cudaEventDisableTiming));
        CU(cudaSetDevice(T.dev));
        CU(cudaHostGetDevicePointer((void**) &T.mail_d1, T.mail_h, 0));
        T.rcv = dalloc<float>((size_t) kTwoWin * C + std::max(c.E, 2 * kTwoWin * K));
        T.mail = true;
        CU(cudaSetDevice(0));   // (the caller left GPU 0 current: back there)
    }
#endif
    std::printf("%s: GPU %d (%s) holds %d experts (%.1f GiB, %.0f%% of the profile's picks), copied in %.1f s; "
                "%s; GPUs of %s\nINFO hand-offs between GPUs: %s\n", g_peer_want == 1 ? "two GPUs" : "the split", T.dev,
                p1.name, T.n_exp, used / 1073741824.0, 100.0 * v_own / v_all, now() - t0,
                g_peer_want == 1 ? (g_pfx.want ? "a token's and a prompt's experts on both GPUs"
                                               : "a token's experts on both GPUs, every prompt on GPU 0")
                                 : (g_pfx.want ? "a token's and a prompt's experts on every GPU"
                                               : "a token's experts on every GPU, every prompt on GPU 0"),
                cls0 == cls1 ? "one kind (one GPU's answers)" : "two kinds (each GPU's own kernels; the split kept "
                                                                "in whole GiB, so it repeats from start to start)",
                (T.mail ? "through host memory both map (IK2_PEER_DIRECT_SIGNAL=1: a ring of " + std::to_string(k::kMailSlots) +
                                                                " slots)"
                                          : T.link.say).c_str());
    std::fflush(stdout);
    return true;
}

// g_pfetch (two_setup, the peers' experts placed): each peer's staging and lists, every GPU's fetch time measured
// with all of them copying at once (the bus, host memory and the sockets between as this PC has them), and each
// layer's experts in host memory dealt out by it - the most picked first, each to the GPU that would be done
// soonest with it - so a token's misses of a layer take about as long on every link.  Where an expert is fetched
// changes no row (the same kernels on the same bytes), so the measured times move only the speed.
// IK2_PART (g_mpart): whether the split fetches its misses in parts, and if so its ranges, buffers, streams; g_fby
// kPartBy for every expert in host memory.  Off (false): IK2_PART=0, lane parity, the hand-off through host memory
// (IK2_PEER_DIRECT_SIGNAL=1), the tensor cores' experts (NVFP4), rows that do not divide evenly or ranges off 16 bytes.
bool part_setup(const Model& M, const std::vector<char>& tier, const std::vector<double>& us) {
    const Config& c = M.c;
    const char* pe = getenv("IK2_PART");
    const int nf = 1 + g_n_peer, E = c.E;
    if ((pe && std::atoi(pe) == 0) || g_lane || nf < 2 || nf > 1 + kMaxPeers || c.F % nf || c.C % nf || c.K > k::kOffMaxK ||
        c.exl3)   // (an EXL3 pack: its experts' kernels take whole matrices - the misses fetched whole)
        return false;
    for (int p = 0; p < g_n_peer; ++p)   // (the parts' hand-offs: plain peer copies)
        if (g_peer[p].mail || g_peer[p].stage.empty() || !g_peer[p].link.all_peer) return false;
#ifdef MAYA_GPU_PORTABLE
    const int exp_mma = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 0;
#else
    const int exp_mma = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 1;
#endif
    std::vector<int> devs{0};   // (every pair of the split's GPUs: h's parts go peer to peer between all of them)
    for (int p = 0; p < g_n_peer; ++p) devs.push_back(g_peer[p].dev);
    for (int a : devs)
        for (int b : devs) {
            if (a == b) continue;
            int ok = 0;
            if (cudaDeviceCanAccessPeer(&ok, a, b) != cudaSuccess || !ok) {
                (void) cudaGetLastError();
                CU(cudaSetDevice(0));
                return false;
            }
            CU(cudaSetDevice(a));
            const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
                CU(cudaSetDevice(0));
                return false;
            }
            (void) cudaGetLastError();
        }
    CU(cudaSetDevice(0));
    const int Fd = c.F / nf, Cd = c.C / nf;
    std::vector<PartState::Lay> lay(c.n_layer);
    for (int l = 0; l < c.n_layer; ++l) {
        const Layer& Ly = M.L[l];
        if (exp_mma && k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], c.C, c.F)) return false;
        if (Ly.eb[0] % c.F || Ly.eb[1] % c.F || Ly.eb[2] % c.C) return false;
        const size_t rbg = Ly.eb[0] / c.F, rbu = Ly.eb[1] / c.F, rbd = Ly.eb[2] / c.C;
        const size_t len[3] = {Fd * rbg, Fd * rbu, Cd * rbd};
        PartState::Lay& L = lay[l];
        L.eb0 = len[0], L.off_down = len[0] + len[1], L.bytes = len[0] + len[1] + len[2];
        for (int d = 0; d < nf; ++d) {
            k::OffPart P{};
            const size_t so[3] = {d * len[0], Ly.eb[0] + d * len[1], Ly.eb[0] + Ly.eb[1] + d * len[2]};
            const size_t doff[3] = {0, len[0], len[0] + len[1]};
            for (int r = 0; r < 3; ++r) {
                if (so[r] % 16 || len[r] % 16) return false;
                P.so[r] = so[r], P.doff[r] = doff[r], P.n16[r] = len[r] / 16;
            }
            L.part.push_back(P);
        }
    }
    g_mpart.on = true, g_mpart.nf = nf, g_mpart.Fd = Fd, g_mpart.Cd = Cd, g_mpart.lay = std::move(lay);
    {   // (a link's bytes need few reads in flight, and the grid runs beside the experts' kernels: a tenth of the
        //  SMs - Small on 3x V100: 8 blocks 19.4 tok/s, 16 19.2, 40 19.0, 160 (the whole fetch's 2 a SM) 19.1)
        const char* pb = getenv("IK2_PART_BLOCKS");
        int sms = 0;
        CU(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        g_mpart.blocks = pb && std::atoi(pb) > 0 ? std::atoi(pb) : std::max(4, sms / 10);
    }
    auto make = [&](PartGpu& G, int dev) {
        CU(cudaSetDevice(dev));
        G.pblob = dalloc<const uint8_t*>(k::kOffMaxK);
        G.pwblob = dalloc<const uint8_t*>(kOffWin);
        G.hpart = dalloc<uint16_t>((size_t) kPartRows * Fd);
        G.hfull = dalloc<uint16_t>((size_t) kPartRows * c.F);
        G.ypart = dalloc<float>((size_t) kPartRows * Cd);
        CU(cudaMemset(G.hfull, 0, (size_t) kPartRows * c.F * 2));
        G.fl = dalloc<k::OffFetch>(1);
        G.flw = dalloc<k::OffFetch>(kPartWinFl);
        G.cnt = dalloc<k::OffCount>(1);
        CU(cudaMemset(G.fl, 0, sizeof(k::OffFetch)));
        CU(cudaMemset(G.flw, 0, sizeof(k::OffFetch) * kPartWinFl));
        CU(cudaMemset(G.pwblob, 0, sizeof(void*) * kOffWin));
        CU(cudaMemset(G.cnt, 0, sizeof(k::OffCount)));
        CU(cudaStreamCreateWithFlags(&G.cs, cudaStreamNonBlocking));
        for (cudaEvent_t* ev : {&G.ev_pl, &G.ev_cp, &G.ev_h}) CU(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
    };
    // (each GPU's part slots over its staging's bytes - GPU 0's are the prompts' ring too: the plans' guard)
    auto pools = [&](PartGpu& G, const std::vector<k::OffStage>& base, int dev) {
        CU(cudaSetDevice(dev));
        for (size_t q = 0; q < base.size(); ++q) {
            size_t pb = 0;
            for (int l = 0; l < c.n_layer; ++l)
                if (g_offs.pool[l] == (int) q) pb = std::max(pb, g_mpart.lay[l].bytes);
            pb = (pb + 255) / 256 * 256;
            k::OffStage s = base[q];
            if (pb && pb < s.sb) s.n = (int) ((size_t) s.n * s.sb / pb), s.sb = pb;
            s.tag = dalloc<int>(s.n), s.used = dalloc<uint32_t>(s.n), s.hand = dalloc<int>(1);
            CU(cudaMemset(s.tag, 0xff, (size_t) s.n * 4));
            CU(cudaMemset(s.used, 0, (size_t) s.n * 4));
            CU(cudaMemset(s.hand, 0, 4));
            G.st.push_back(s);
        }
    };
    make(g_mpart.g0, 0);
    pools(g_mpart.g0, g_offs.stage, 0);
    for (int p = 0; p < g_n_peer; ++p) {
        make(g_mpart.peer[p], g_peer[p].dev);
        pools(g_mpart.peer[p], g_peer[p].stage, g_peer[p].dev);
    }
    CU(cudaSetDevice(0));
    {   // (a verify window's misses in parts too, IK2_PART_WIN=0: whole on GPU 0 as before - its part groups at most
        //  every GPU's part slots of the pool, the rest of a window's misses whole on GPU 0)
        const char* pw = getenv("IK2_PART_WIN");
        g_mpart.win = !(pw && *pw && std::atoi(pw) == 0);
        g_mpart.wcap.assign(g_mpart.g0.st.size(), kOffWin);
        for (size_t q = 0; q < g_mpart.g0.st.size(); ++q) {
            g_mpart.wcap[q] = std::min(g_mpart.wcap[q], g_mpart.g0.st[q].n);
            for (int p = 0; p < g_n_peer; ++p)
                g_mpart.wcap[q] = std::min(g_mpart.wcap[q], q < g_mpart.peer[p].st.size() ? g_mpart.peer[p].st[q].n : 0);
        }
    }
    int n_ram = 0;
    for (int l = 0; l < c.n_layer; ++l)
        for (int e = 0; e < E; ++e) {
            const size_t i = (size_t) l * E + e;
            if (!tier[i] && !g_held[i]) g_fby[i] = kPartBy, ++n_ram;
        }
    double us_max = 0;
    for (double u : us) us_max = std::max(us_max, u);
    std::printf("the split: the experts in host memory (%d) fetched in parts by every GPU over its own link at once "
                "(IK2_PART=0: whole, each by one GPU) - a miss ~%.0f us (a whole expert %.0f us over one link)\n", n_ram,
                us_max / nf, us_max);
    std::fflush(stdout);
    return true;
}

void pfetch_setup(Model& M, const std::vector<char>& tier, const std::vector<double>& value) {
    const Config& c = M.c;
    const int E = c.E, K = c.K, nE = c.n_layer * E, nf = 1 + g_n_peer;
    auto val = [&](int i) { return value.empty() ? 1.0 : value[(size_t) i] + 1.0; };
    int lm = -1, nm = 0;   // (the layer with the most experts in host memory: the timing's)
    for (int l = 0; l < c.n_layer; ++l) {
        int n = 0;
        for (int e = 0; e < E; ++e) n += !tier[(size_t) l * E + e] && !g_held[(size_t) l * E + e];
        if (n > nm) nm = n, lm = l;
    }
    if (lm < 0) return;
    for (int p = 0; p < g_n_peer; ++p) {
        TwoGpu& T = g_peer[p];
        CU(cudaSetDevice(T.dev));
        for (const auto& s0 : g_offs.stage) {
            k::OffStage st;
            st.sb = s0.sb, st.n = s0.n;
            st.data = dalloc<uint8_t>((size_t) st.n * st.sb);
            st.tag = dalloc<int>(st.n), st.used = dalloc<uint32_t>(st.n), st.hand = dalloc<int>(1);
            CU(cudaMemset(st.tag, 0xff, (size_t) st.n * 4));
            CU(cudaMemset(st.used, 0, (size_t) st.n * 4));
            CU(cudaMemset(st.hand, 0, 4));
            T.stage.push_back(st);
        }
        T.fl = dalloc<k::OffFetch>(1);
        T.cnt = dalloc<k::OffCount>(1);
        CU(cudaMemset(T.cnt, 0, sizeof(k::OffCount)));
    }
    // the timing: GPU f copies n experts of layer lm (others than the other GPUs') into its staging, all at once
    const Layer& Lm = M.L[lm];
    const int pool = g_offs.pool[lm];
    std::vector<int> ex;
    for (int e = 0; e < E; ++e)
        if (!tier[(size_t) lm * E + e] && !g_held[(size_t) lm * E + e]) ex.push_back(e);
    const int n = std::max(1, std::min({K, g_offs.stage[pool].n, (int) ex.size() / nf}));
    auto dev_of = [&](int f) { return f ? g_peer[f - 1].dev : 0; };
    auto st_of = [&](int f) -> cudaStream_t { return f ? g_peer[f - 1].s : g_s; };
    std::vector<cudaEvent_t> e0(nf), e1(nf);
    std::vector<double> us(nf, 1e30);
    for (int f = 0; f < nf; ++f) {
        CU(cudaSetDevice(dev_of(f)));
        CU(cudaEventCreate(&e0[f]));
        CU(cudaEventCreate(&e1[f]));
        k::OffFetch hf{};
        hf.n = n;
        const k::OffStage& st = f ? g_peer[f - 1].stage[pool] : g_offs.stage[pool];
        for (int j = 0; j < n; ++j) {
            hf.src[j] = g_offs.host[lm] + (size_t) ex[((size_t) f * n + j) % ex.size()] * Lm.slot_bytes;
            hf.dst[j] = st.data + (size_t) j * st.sb;
        }
        CU(cudaMemcpy(f ? g_peer[f - 1].fl : g_offs.fl, &hf, sizeof hf, cudaMemcpyHostToDevice));
    }
    // (lane parity: the CPU lane timed on 4 of the layer's experts while the GPUs copy - the RAM's bandwidth shared
    //  with every link, as in decode: Small on 3 V100 measured 365 us an expert alone, ~1700 us beside the links)
    std::vector<float> xr(c.C);
    for (int i = 0; i < c.C; ++i) xr[i] = std::sin(0.37f * i) * 0.8f;
    int lex[4];
    for (int j = 0; j < 4; ++j) lex[j] = ex[(size_t) (nf * n + j) % ex.size()];
    double us_cpu = 1e30;
    constexpr int kCopies = 3;   // (copies a round, back to back: long enough for the lane's timing to sit inside)
    for (int rep = 0; rep < 4; ++rep) {
        for (int f = 0; f < nf; ++f) {
            CU(cudaSetDevice(dev_of(f)));
            CU(cudaEventRecord(e0[f], st_of(f)));
            for (int r = 0; r < kCopies; ++r)
                k::off_fetch_copy(f ? g_peer[f - 1].fl : g_offs.fl, Lm.slot_bytes, g_offs.blocks, st_of(f));
            CU(cudaEventRecord(e1[f], st_of(f)));
        }
        // (the lane timed on a thread of its own: the lane pins a thread that brings it jobs to the core it leaves
        //  free, and the main thread pinned there shared that core with the lane's feeder - both slow, the lane twice)
        if (g_lane && rep) {
            double t = 1e30;
            std::thread th([&] { t = g_offs.lane->time_experts(lm, lex, 4, xr.data(), 1); });
            th.join();
            us_cpu = std::min(us_cpu, t);
        }
        for (int f = 0; f < nf; ++f) {
            CU(cudaSetDevice(dev_of(f)));
            CU(cudaEventSynchronize(e1[f]));
            float ms = 0;
            CU(cudaEventElapsedTime(&ms, e0[f], e1[f]));
            if (rep) us[f] = std::min(us[f], 1000.0 * ms / (n * kCopies));   // (the first round warms the path)
        }
    }
    for (int f = 0; f < nf; ++f) {
        CU(cudaSetDevice(dev_of(f)));
        CU(cudaEventDestroy(e0[f]));
        CU(cudaEventDestroy(e1[f]));
    }
    CU(cudaSetDevice(0));
    if (g_lane && g_split_lane_auto) {   // (IK2_LANE unset: the split's mode from these timings - every link copying)
        std::vector<double> own, ram;
        split_shares(M, tier, value, own, ram);
        std::vector<int> visits(c.n_layer, 0);
        for (const auto& Vi : M.V) ++visits[Vi.l];
        const k::LaneCost& cs = g_offs.cost_h;
        std::vector<double> us0(us.size(), 0.0);   // (lane parity: GPU 0 and its CPU lane take every miss, below)
        us0[0] = us[0];
        const double t_a = split_lane_us(false, own, ram, visits, K, us, us_cpu, cs.lat, cs.gpu[0]);
        const double t_l = split_lane_us(true, own, ram, visits, K, us0, us_cpu, cs.lat, cs.gpu[0]);
        const bool lane = t_l < 0.95 * t_a;
        std::printf("decode mode (the split): %s (a token's experts ~%.1f ms with the lane, ~%.1f ms without; the CPU "
                    "lane %.0f us an expert beside the links)\n", lane ? "lane parity" : "A (the lane is not faster here)",
                    t_l / 1000.0, t_a / 1000.0, us_cpu);
        if (!lane) g_lane = false, g_offs.lane.reset();
        g_split_lane_auto = false;   // (decided)
    }
    // (lane parity on the split: the experts in host memory fetched by GPU 0 and its CPU lane alone, as with
    //  IK2_SPLIT_FETCH=0 - a peer's copy holds up the layer while GPU 0's lane has room (Mini, 2 x V100 at 8 / 12 GB:
    //  1.8x / 1.3x the decode of every GPU fetching); IK2_SPLIT_FETCH=1: every GPU fetches with the lane too)
    const char* sf = getenv("IK2_SPLIT_FETCH");
    if (g_lane && !(sf && std::atoi(sf) == 1)) {
        for (int p = 0; p < g_n_peer; ++p) {
            TwoGpu& T = g_peer[p];
            CU(cudaSetDevice(T.dev));
            for (auto& st : T.stage) cudaFree(st.data), cudaFree(st.tag), cudaFree(st.used), cudaFree(st.hand);
            T.stage.clear();
            cudaFree(T.fl), cudaFree(T.cnt);
            T.fl = nullptr, T.cnt = nullptr;
        }
        CU(cudaSetDevice(0));
        std::printf("the split: lane parity - the experts in host memory fetched by GPU 0 and its CPU lane "
                    "(IK2_SPLIT_FETCH=1: by every GPU)\n");
        std::fflush(stdout);
        return;
    }
    const double us_bus0 = us[0];
    // a GPU's time for m misses a visit: m copies; GPU 0 with the CPU lane (lane parity): the lane's round trip and
    // its share beside the copies, the two sides ending together (off_lane_plan's split, m taken as a mean)
    const double lat = g_lane ? g_offs.cost_h.lat : 0.0;
    auto t_of = [&](int f, double m) {
        if (f || !g_lane || us_cpu >= 1e29 || m * us[0] <= lat) return m * us[f];
        const double nc = std::min(m, (m * us[0] - lat) / (us_cpu + us[0]));
        return std::max(lat + nc * us_cpu, (m - nc) * us[0]);
    };
    // each layer's experts in host memory dealt out, the most picked first (the profile's picks: value), each to the
    // GPU whose expected misses a visit (K x the expert's share of the layer's picks) would then take the least time
    g_fby.assign(nE, 0);
    std::vector<int> nown(nf, 0);
    std::vector<double> vown(nf, 0);
    for (int l = 0; l < c.n_layer; ++l) {
        std::vector<int> v;
        for (int e = 0; e < E; ++e)
            if (!tier[(size_t) l * E + e] && !g_held[(size_t) l * E + e]) v.push_back(l * E + e);
        std::stable_sort(v.begin(), v.end(), [&](int a, int b) { return val(a) > val(b); });
        double tot = 0;
        for (int e = 0; e < E; ++e) tot += val(l * E + e);
        std::vector<double> load(nf, 0.0);
        for (int i : v) {
            const double q = K * val(i) / tot;
            int best = 0;
            for (int f = 1; f < nf; ++f)
                if (t_of(f, load[f] + q) < t_of(best, load[best] + q)) best = f;
            load[best] += q;
            g_fby[(size_t) i] = (uint8_t) best;
            ++nown[best], vown[best] += val(i);
        }
    }
    const bool part = part_setup(M, tier, us);   // (IK2_PART: every expert in host memory fetched in parts by every GPU)
    // the peers' token tables: their own blocks, kFetchHere for the experts they fetch
    for (int p = 0; p < g_n_peer; ++p) {
        TwoGpu& T = g_peer[p];
        T.n_fetch_own = nown[p + 1];
        CU(cudaSetDevice(T.dev));
        T.ftab.assign(c.n_layer, nullptr);
        std::vector<const uint8_t*> tab(E);
        for (int l = 0; l < c.n_layer; ++l) {
            CU(cudaMemcpy(tab.data(), T.tab[l], (size_t) E * sizeof(void*), cudaMemcpyDeviceToHost));
            for (int e = 0; e < E; ++e)
                if (g_fby[(size_t) l * E + e] == p + 1 || g_fby[(size_t) l * E + e] == kPartBy) tab[e] = kFetchHere;
            T.ftab[l] = dalloc<const uint8_t*>(E);
            CU(cudaMemcpy(T.ftab[l], tab.data(), (size_t) E * sizeof(void*), cudaMemcpyHostToDevice));
        }
    }
    CU(cudaSetDevice(0));
    for (auto& Ly : M.L) Ly.tab_tok = dalloc<const uint8_t*>(E);
    if (g_n_peer > 1 || part) {   // (the token path's takes: who runs each expert's row - held, fetched, in parts)
        std::vector<uint8_t> h(g_held);
        for (int i = 0; i < nE; ++i)
            if (!h[(size_t) i]) h[(size_t) i] = g_fby[(size_t) i];
        g_fhold_d = dalloc<uint8_t>((size_t) nE);
        CU(cudaMemcpy(g_fhold_d, h.data(), (size_t) nE, cudaMemcpyHostToDevice));
    }
    g_pfetch = true;
    if (part) return;
    double v_ram = 0;
    for (double v : vown) v_ram += v;
    std::string say;
    for (int f = 0; f < nf; ++f) {
        char b[160];
        std::snprintf(b, sizeof b, "%sGPU %d %d experts (%.0f%% of their picks, %.0f us an expert%s)", f ? ", " : "",
                      dev_of(f), nown[f], v_ram > 0 ? 100.0 * vown[f] / v_ram : 0.0, f ? us[f] : us_bus0,
                      f || !g_lane ? "" : ", the CPU lane beside it");
        say += b;
    }
    if (g_lane && us_cpu < 1e29) {
        char b[96];
        std::snprintf(b, sizeof b, "; the CPU lane %.0f us an expert beside them", us_cpu);
        say += b;
    }
    std::printf("the split: the experts in host memory fetched by every GPU over its own link (IK2_SPLIT_FETCH=0: GPU 0 "
                "alone) - %s; the fetch times measured with all GPUs copying at once\n", say.c_str());
    std::fflush(stdout);
}

// the look-ahead's streams, events and buffers (at load, after the split): GPU 0's, and each peer's that fetches
void ahead_setup(const Model& M) {
    const char* e = getenv("IK2_AHEAD");
#ifdef MAYA_USE_SYCL
    if (!e && hfetch_want()) e = "4";   // (with the host's copies: measured, B580 - 2 and 4 the same, 8 slower)
#endif
    const int n = e ? std::atoi(e) : 0;
    if (!g_off || g_lane || n <= 0 || g_offs.stage.empty()) return;
    // (IK2_PART: the same predictor, each GPU's parts copied on its part stream after its own - part_ahead)
    g_ahead.n = std::min(n, 16);
    CU(cudaStreamCreateWithFlags(&g_ahead.s, cudaStreamNonBlocking));
    for (cudaEvent_t* ev : {&g_ahead.ev_x, &g_ahead.ev_top, &g_ahead.ev_f, &g_ahead.ev_d})
        CU(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
    g_ahead.rlog = dalloc<float>((size_t) M.c.E);
    g_ahead.top = dalloc<int>(16);
    g_ahead.w = dalloc<float>(16);
#ifdef MAYA_USE_SYCL
    {   // (IK2_AHEAD_HOST=0: the copies by a kernel on the side stream, as on the other GPUs)
        const char* he = getenv("IK2_AHEAD_HOST");
        g_ahead.host = !(he && !std::atoi(he)) && !g_mpart.on;
    }
    if (g_ahead.host) {
        CU(cudaHostAlloc(&g_ahead.fl, sizeof(k::OffFetch), cudaHostAllocDefault));
        g_ahead.fl->n = 0;
        CU(cudaStreamCreateWithFlags(&g_ahead.cq, cudaStreamNonBlocking));
        CU(cudaEventCreateWithFlags(&g_ahead.ev_p, cudaEventDisableTiming));
    } else
#endif
    g_ahead.fl = dalloc<k::OffFetch>(1);
    int n_peer = 0;
    for (int p = 0; g_pfetch && p < g_n_peer; ++p) {
        TwoGpu& T = g_peer[p];
        if (T.stage.empty() || T.mail || !T.link.all_peer) continue;
        CU(cudaSetDevice(T.dev));
        CU(cudaStreamCreateWithFlags(&T.as, cudaStreamNonBlocking));
        CU(cudaEventCreateWithFlags(&T.ev_af, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&T.ev_ad, cudaEventDisableTiming));
        T.atop[0] = dalloc<int>(16), T.atop[1] = dalloc<int>(16);
        T.afl = dalloc<k::OffFetch>(1);
        ++n_peer;
    }
    CU(cudaSetDevice(0));
    g_ahead.on = true;
    std::printf("look-ahead: the next visit's %d likely picks copied ahead on GPU 0%s (up to %d slots a pool)\n",
                g_ahead.n, n_peer ? (" and " + std::to_string(n_peer) + " other GPUs").c_str() : "",
                ahead_cap(g_offs.stage[0], M.c.K));
    std::fflush(stdout);
}
#ifdef MAYA_USE_SYCL
// the host's copies of a token's misses (at load, after the split and the look-ahead's setup)
void hfetch_setup(const Model& M) {
    if (!hfetch_want()) return;
    CU(cudaStreamCreateWithFlags(&g_hf.cq, cudaStreamNonBlocking));
    CU(cudaEventCreateWithFlags(&g_hf.ev_p, cudaEventDisableTiming));
    CU(cudaEventCreateWithFlags(&g_hf.ev_c, cudaEventDisableTiming));
    CU(cudaHostAlloc(&g_hf.hl, sizeof(k::OffFetch), cudaHostAllocDefault));
    g_hf.hl->n = 0;
    g_hf.held = dalloc<const uint8_t*>(k::kOffMaxK);
    g_hf.got = dalloc<const uint8_t*>(k::kOffMaxK);
    g_hf.on = true;
    g_hf.ahead = g_ahead.on && g_ahead.host;
    if (g_hf.ahead) g_ahead.s = g_s;   // (the predictor on the main queue)
    std::printf("a token's misses: copied by the host beside the experts in VRAM%s (IK2_HFETCH=0: by a kernel)\n",
                g_hf.ahead ? ", the look-ahead's with them" : "");
    std::fflush(stdout);
}
#endif

// (at load, after the tier: the buffers that can lend - every full visit's K and V in VRAM, no KV streaming)
void lend_init(Model& M) {
    const Config& c = M.c;
    if (getenv("IK2_LEND") && !std::atoi(getenv("IK2_LEND"))) return;
    if (getenv("IK2_LEND_ROOM")) kLendRoom = std::max(kLendGuard + 8, std::atoi(getenv("IK2_LEND_ROOM")));
    if (!g_off || g_kv_swing >= 0) return;
    // (--parallel never meets it: its slots need every expert resident, no offload; multi-GPU lends GPU 0's own
    //  uncached misses into GPU 0's unused KV rows, skipping IK2_PART in lend_grow)
    // (two GPUs or more: only when asked, IK2_LEND=1 - the default there stays as it was)
    if (g_two.want && !(getenv("IK2_LEND") && std::atoi(getenv("IK2_LEND")) > 0)) return;
    const size_t KD = (size_t) c.KV * c.D;
    for (const auto& Vi : M.V) {
        if (Vi.kv_host) return;
        if (M.L[Vi.l].sliding) continue;
        uint8_t* k = g_kv_fp8 ? Vi.kc8 : (uint8_t*) Vi.kc;
        uint8_t* v = g_kv_fp8 ? Vi.vc8 : (uint8_t*) Vi.vc;
        g_lend.buf.push_back(k), g_lend.buf.push_back(v);
        g_lend.row_bytes = KD * (g_kv_fp8 ? 1 : 2);
        g_lend.buf_bytes = (size_t) Vi.kv_cap * g_lend.row_bytes;
    }
    if (g_lend.buf.empty()) return;
    g_lend.top.assign(g_lend.buf.size(), g_lend.buf_bytes & ~(size_t) 255);
    g_lend.ptr.assign((size_t) c.n_layer * c.E, nullptr);
    g_lend.placed.assign((size_t) c.n_layer * c.E, 0);
    CU(cudaStreamCreateWithFlags(&g_lend.st, cudaStreamNonBlocking));
    CU(cudaEventCreateWithFlags(&g_lend.ready, cudaEventDisableTiming));
    CU(cudaEventCreateWithFlags(&g_lend.from, cudaEventDisableTiming));
    g_lend.on = true;
    std::printf("kv lending: %zu buffers of %.2f GiB lend their unused rows to experts (given back as the context "
                "grows)\n", g_lend.buf.size(), g_lend.buf_bytes / 1073741824.0);
}

// the next batch of placed experts copied in (beside the tokens: one batch in flight, so the bus stays theirs too)
void lend_issue(Model& M) {
    if (!g_lend.on || g_lend.pending) return;
    const Config& c = M.c;
    ExpertCache& EC = g_dev[0].EC;
    int n = 0;
    for (auto& sl : g_lend.slots) {
        if (sl.state != 0) continue;
        const uint64_t bu = EC.bytes_up;   // (the upload figures: the cache's own copies only)
        EC.copy_in(M.L[sl.key / c.E], sl.key % c.E, g_lend.buf[sl.buf] + sl.lo, g_lend.st);
        EC.bytes_up = bu;
        sl.state = 1;
        if (++n == kLendBatch) break;
    }
    if (!n) return;
    CU(cudaEventRecord(g_lend.ready, g_lend.st));
    g_lend.pending = true;
    g_lend.n_lent += n;
}

// a batch landed: the tables take it (a token's, a window's or a chunk's start)
void lend_land(Model& M, bool wait) {
    if (!g_lend.pending) return;
    if (wait) CU(cudaEventSynchronize(g_lend.ready));
    else if (cudaEventQuery(g_lend.ready) != cudaSuccess) return;
    for (auto& sl : g_lend.slots)
        if (sl.state == 1) sl.state = 2, g_lend.ptr[sl.key] = g_lend.buf[sl.buf] + sl.lo;
    g_lend.pending = false;
    g_offs.tick = ~0ull;
    off_tables(M);
}

// every lent expert below position p given back: the tables first (stream order: after whatever read them), then
// its bytes zeroed (the rows as they were) before a position is written there
void lend_back(Model& M, int p) {
    if (g_lend.floor >= p) return;
    lend_land(M, true);
    const Config& c = M.c;
    std::vector<LendSlot> keep, drop;
    for (const auto& sl : g_lend.slots) (sl.pos_lo < p ? drop : keep).push_back(sl);
    bool landed = false;
    for (const auto& sl : drop) {
        g_lend.placed[sl.key] = 0;
        if (sl.state == 2) g_lend.ptr[sl.key] = nullptr, landed = true;
    }
    if (landed) g_offs.tick = ~0ull, off_tables(M);
    for (const auto& sl : drop)
        if (sl.state == 2)
            CU(cudaMemsetAsync(g_lend.buf[sl.buf] + sl.lo, 0,
                               std::min(M.L[sl.key / c.E].slot_bytes, g_lend.buf_bytes - sl.lo), g_s));
    std::fill(g_lend.top.begin(), g_lend.top.end(), g_lend.buf_bytes & ~(size_t) 255);
    g_lend.floor = 1 << 30;
    for (const auto& sl : keep) {
        g_lend.top[sl.buf] = std::min(g_lend.top[sl.buf], sl.lo);
        g_lend.floor = std::min(g_lend.floor, sl.pos_lo);
    }
    g_lend.slots.swap(keep);
    for (const auto& sl : drop) g_lend.n_back += sl.state == 2;
    if (getenv("IK2_LEND_LOG"))
        std::printf("kv lending: %zu experts given back below position %d (%zu left, from %d up)\n", drop.size(), p,
                    g_lend.slots.size(), g_lend.floor);
}

// a request's first token (its prompt to end): the rows from end + kLendRoom up that no position has reached take
// the experts outside the tier, the most picked a byte first - placed now, copied a batch at a time from here on
// (after the prompt, so its time stays as it was)
void lend_grow(Model& M, int end) {
    if (!g_lend.on || g_mpart.on) return;
    const Config& c = M.c;
    const int64_t target = (int64_t) end + kLendRoom;
    lend_back(M, (int) std::min<int64_t>(target, 1 << 30));
    const size_t lo_min = (size_t) target * g_lend.row_bytes;
    if (lo_min >= g_lend.buf_bytes) return;
    // (worth it only for a GiB or more of new room - a request that grows the context a little lends nothing)
    size_t room = 0;
    for (size_t t : g_lend.top) room += t > lo_min ? t - lo_min : 0;
    if (room < ((size_t) 1 << 30) && !g_lend.slots.empty()) return;
    ExpertCache& EC = g_dev[0].EC;
    std::vector<double> val((size_t) c.n_layer * c.E, 0.0);
    if (!g_lend.value.empty()) val = g_lend.value;
    else {
        std::vector<uint32_t> heat(val.size());
        CU(cudaMemcpy(heat.data(), g_offs.heat, heat.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < val.size(); ++i) val[i] = heat[i];
    }
    std::vector<int> cand;
    for (int key = 0; key < c.n_layer * c.E; ++key)
#ifdef MAYA_USE_SYCL
        if (!(g_wl.on && g_wl.placed[key]))   // (in a work buffer's rows already)
#endif
        if (EC.loc[key] < 0 && !g_lend.placed[key] && !(g_offs.keep && g_offs.keep_loc[(size_t) key] >= 0)
            && !(g_two.on && g_held[(size_t) key]) && !(g_pfetch && g_fby[(size_t) key]))
            cand.push_back(key);   // (not kept, peer-held, or peer-fetched experts)
    if (g_tier_rank.size() == (size_t) c.n_layer * c.E)   // (the tier's whole-layer order: the next in it first)
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return g_tier_rank[a] < g_tier_rank[b]; });
    else
        std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) {
            return val[a] / M.L[a / c.E].slot_bytes > val[b] / M.L[b / c.E].slot_bytes;
        });
    const double t0 = now();
    int n = 0;
    for (int key : cand) {
        const size_t sb = M.L[key / c.E].slot_bytes;
        int best = -1;
        size_t best_lo = 0;
        for (size_t b = 0; b < g_lend.buf.size(); ++b) {
            if (g_lend.top[b] < sb) continue;
            const size_t lo = (g_lend.top[b] - sb) & ~(size_t) 255;
            if (lo >= lo_min && (best < 0 || lo > best_lo)) best = (int) b, best_lo = lo;
        }
        if (best < 0) break;
        LendSlot sl;
        sl.key = key, sl.buf = best, sl.lo = best_lo, sl.pos_lo = (int) (best_lo / g_lend.row_bytes);
        g_lend.top[best] = best_lo;
        g_lend.floor = std::min(g_lend.floor, sl.pos_lo);
        g_lend.placed[key] = 1;
        g_lend.slots.push_back(sl);
        ++n;
    }
    if (!n) return;
    lend_land(M, true);
    CU(cudaEventRecord(g_lend.from, g_s));   // (the rows' last writers - an earlier request's tokens - done first)
    CU(cudaStreamWaitEvent(g_lend.st, g_lend.from, 0));
    lend_issue(M);
    g_lend.t_lend += now() - t0;
    if (getenv("IK2_LEND_LOG"))
        std::printf("kv lending: %d experts placed (%zu in all, from position %d up)\n", n, g_lend.slots.size(),
                    g_lend.floor);
}

// The recent experts (IK2_RECENT), a prompt pass's start on GPU 0: the kept staging slots' tags as the tokens left
// them, read once - the pass then reads those experts in place (run_prefill_moe).  Nothing writes a kept slot while
// a pass runs: the tokens' plans alone do.
void off_keep_sync(int E) {
    if (!g_offs.keep || !g_offs.keep_dirty) return;   // (no token since the last pass: the host's copy is right)
    g_offs.keep_dirty = false;
    for (size_t pi = 0; pi < g_offs.stage.size(); ++pi) {
        const auto& st = g_offs.stage[pi];
        auto& kt = g_offs.keep_tag[pi];
        if (kt.empty()) continue;
        const int r0 = g_offs.ring_n[pi];
        for (int t : kt)
            if (t >= 0) g_offs.keep_loc[(size_t) t] = -1;
        CU(cudaMemcpyAsync(kt.data(), st.tag + r0, kt.size() * 4, cudaMemcpyDeviceToHost, g_s));
        CU(cudaStreamSynchronize(g_s));
        for (size_t i = 0; i < kt.size(); ++i)
            if (kt[i] >= 0 && kt[i] < (int) g_offs.keep_loc.size() && (int) (kt[i] / E) < (int) g_offs.pool.size() &&
                g_offs.pool[(size_t) (kt[i] / E)] == (int) pi)
                g_offs.keep_loc[(size_t) kt[i]] = r0 + (int) i;
            else
                kt[i] = -1;
        auto& lo = g_offs.keep_low[pi];
        lo.resize(kt.size());
        for (size_t i = 0; i < kt.size(); ++i) lo[i] = (int) i;
        auto val = [&](int i) { return kt[(size_t) i] >= 0 ? g_offs.vis[(size_t) (kt[(size_t) i] / E)] : 0; };
        std::stable_sort(lo.begin(), lo.end(), [&](int a, int b) { return val(a) < val(b); });
        g_offs.keep_low_at[pi] = 0;
    }
}

// a token's, a window's or a chunk's start (positions up to end written): lent experts that near given back first;
// a batch that landed taken into the tables, the next one started
inline void lend_check(Model& M, int end, bool token = false) {
    if (token) g_offs.keep_dirty = true;   // (a token's or a window's plans move the kept slots)
    if (!g_lend.on) return;
    if (token && g_lend.want >= 0) {
        const int w = std::max(g_lend.want, end);
        g_lend.want = -1;
        lend_grow(M, w);
    }
    if (end + kLendGuard > g_lend.floor) lend_back(M, end + kLendRoom);
    if (g_lend.pending) lend_land(M, false);
    if (!g_lend.pending) lend_issue(M);
}

extern int g_par;   // (--parallel: defined with its step)
// (at load, after lend_init: the regions - each buffer's bytes past the rows a token or a window of tokens uses)
void wl_init(Model& M) {
    const Config& c = M.c;
    // (IK2_WLEND=1: on wherever it can run, =0: off.  One GPU, one conversation, no KV streaming, no drafting on this
    //  path: their rows are not a token's first ones alone)
    const char* we = getenv("IK2_WLEND");
    const char* hm = getenv("IK2_HEADROOM_MB");
    const bool hr = hm && *hm && std::atof(hm) >= 0;
    if (we && *we && !std::atoi(we) && !hr) return;
    if (!g_off || g_two.want || dual() || g_kv_streaming || g_par > 1 || g_off_draft || g_off_measure) return;
    bool lend = we && std::atoi(we) > 0;
#if defined(MAYA_USE_SYCL)
    if (!(we && *we)) lend = true;   // (Intel: on by itself, both decode modes)
#elif !defined(MAYA_USE_HIP)
    // (NVIDIA, Linux and Windows, the bus-fetch decode mode: on by itself - measured on Linux +8 to +10% decode
    //  there, the prompts as they were; lane parity measured within its noise, so there and on AMD by IK2_WLEND=1.
    //  Windows: compiled, never run on a PC of ours - it pins and allocates nothing of its own, the lent experts
    //  are copied from the RAM the offload path pinned already)
    if (!(we && *we) && !g_lane) lend = true;
#endif
    const Work& W = g_dev[0].W;
    const size_t C = c.C, row = C * 4, Tm = W.Tm, Tb = W.blk_ld, R = kWlKeep;
    if (Tm <= 2 * R) return;
    size_t sb_min = ~(size_t) 0;
    for (const Layer& Ly : M.L) sb_min = std::min(sb_min, Ly.slot_bytes);
    auto add = [&](const char* name, void* p, size_t bytes, size_t keep) {
        if (!lend || !p || bytes < keep + sb_min + 512) return;
        WorkLendRegion r;
        r.p = (uint8_t*) p, r.bytes = bytes, r.keep = keep, r.name = name;
        r.top = bytes;
        g_wl.reg.push_back(r);
        g_wl.room += bytes - keep;
    };
    add("h", W.h, Tb * row, R * row), add("r", W.r, Tb * row, R * row), add("tmp", W.tmp, Tb * row, R * row);
    add("res", W.res, Tm * row, R * row), add("a", W.a, Tm * row, R * row), add("xq", W.xq, Tm * row, R * row);
    add("xk", W.xk, Tm * row, R * row), add("xv", W.xv, Tm * row, R * row), add("lp_pre", W.lp_pre, Tm * row, R * row);
    add("y32", W.y32, std::max<size_t>(64, Tb) * row, R * row);
    const size_t n_blk = (size_t) (c.n_layer / c.block + 1);
    for (size_t b = 0; b < n_blk; ++b) add("blocks", W.blocks + b * Tb * C, Tb * row, R * row);   // ([n_blk][blk_ld][C])
    if (c.n_pass > 1) {   // (their parts follow one another by the rows a forward has: a token's are the first)
        const size_t nb = (size_t) ((c.core1 - c.core0) / c.block);
        add("lp_bank", W.lp_bank, nb * Tm * row, nb * R * row);
        add("lp_msg", W.lp_msg, 4 * Tm * row, 4 * R * row);
        add("lp_in", W.lp_in, 3 * Tm * row, 3 * R * row);
        add("lp_f", W.lp_f, 2 * Tm * row, 2 * R * row);
    }
    // (the attention's scores: a token's over the whole context, the first term of lg_cap)
    add("lg", W.lg, W.lg_cap * 4, ((size_t) 8 * c.H * (size_t) W.ctx + (size_t) 8 * c.H * 128 * 130) * 4);
    add("gu32", W.gu32, W.gu32_bytes, std::max<size_t>(W.gu32_bytes / Tm * R, (size_t) 16 << 20));
    if (g_wl.reg.empty() && !hr) return;
    if (hr) g_wl.hr_on = true, g_wl.hr_floor = (size_t) (std::atof(hm) * 1048576.0), g_wl.hr_quiet = kHrQuiet;
    g_wl.ptr.assign((size_t) c.n_layer * c.E, nullptr);
    g_wl.placed.assign((size_t) c.n_layer * c.E, 0);
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
    // (Windows, never run on a PC of ours: its stream or an event refused - no lending this run, in one line, and
    //  the load goes on as without it)
    if (cudaStreamCreateWithFlags(&g_wl.st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_wl.ready, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g_wl.from, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        if (g_wl.ready) cudaEventDestroy(g_wl.ready);
        if (g_wl.st) cudaStreamDestroy(g_wl.st);
        g_wl = WorkLend{};
        std::printf("work lending: off for this run - the card refused its copy stream; the load goes on without it\n");
        return;
    }
#else
    CU(cudaStreamCreateWithFlags(&g_wl.st, cudaStreamNonBlocking));
    CU(cudaEventCreateWithFlags(&g_wl.ready, cudaEventDisableTiming));
    CU(cudaEventCreateWithFlags(&g_wl.from, cudaEventDisableTiming));
#endif
    g_wl.check = getenv("IK2_WLEND_CHECK") && std::atoi(getenv("IK2_WLEND_CHECK"));
    g_wl.on = true;
    if (!g_wl.reg.empty())
        std::printf("work lending: %zu runs of the prompt's work buffers (%.2f GiB) hold experts between prompts "
                    "(IK2_WLEND=0: off)\n", g_wl.reg.size(), g_wl.room / 1073741824.0);
    if (hr)
        std::printf("headroom: IK2_HEADROOM_MB=%s - the card's free memory above %.0f MiB holds experts too, given back "
                    "when other programs need it\n", hm, g_wl.hr_floor / 1048576.0);
}

void wl_issue(Model& M) {
    if (g_wl.pending) return;
    const Config& c = M.c;
    ExpertCache& EC = g_dev[0].EC;
    int n = 0;
    for (auto& sl : g_wl.slots) {
        if (sl.state != 0) continue;
        const uint64_t bu = EC.bytes_up;
        EC.copy_in(M.L[sl.key / c.E], sl.key % c.E, g_wl.reg[sl.reg].p + sl.lo, g_wl.st);
        EC.bytes_up = bu;
        sl.state = 1;
        if (++n == (g_lane ? kLendBatch : kWlBatch)) break;   // (lane parity: the bus is idle beside the tokens)
    }
    if (!n) return;
    CU(cudaEventRecord(g_wl.ready, g_wl.st));
    g_wl.pending = true;
    g_wl.n_lent += n;
}

void wl_land(Model& M, bool wait) {
    if (!g_wl.pending) return;
    if (wait) CU(cudaEventSynchronize(g_wl.ready));
    else if (cudaEventQuery(g_wl.ready) != cudaSuccess) return;
    for (auto& sl : g_wl.slots)
        if (sl.state == 1) sl.state = 2, g_wl.ptr[sl.key] = g_wl.reg[sl.reg].p + sl.lo;
    g_wl.pending = false;
    g_offs.tick = ~0ull;
    off_tables(M);
}

// (tests: every landed expert against its bytes in RAM)
void wl_verify(Model& M) {
    const Config& c = M.c;
    CU(cudaStreamSynchronize(g_s));
    std::vector<uint8_t> a, b;
    for (const auto& sl : g_wl.slots) {
        if (sl.state != 2) continue;
        const Layer& Ly = M.L[sl.key / c.E];
        const int e = sl.key % c.E;
        a.resize(Ly.slot_bytes), b.resize(Ly.slot_bytes);
        CU(cudaMemcpy(a.data(), g_wl.reg[sl.reg].p + sl.lo, Ly.slot_bytes, cudaMemcpyDeviceToHost));
        if (Ly.host_contig) std::memcpy(b.data(), Ly.host[0] + (size_t) e * Ly.slot_bytes, Ly.slot_bytes);
        else {
            size_t off = 0;
            for (int r = 0; r < 3; ++r) std::memcpy(b.data() + off, Ly.host[r] + (size_t) e * Ly.stride[r], Ly.eb[r]), off += Ly.eb[r];
        }
        ++g_wl.n_checked;
        if (std::memcmp(a.data(), b.data(), Ly.slot_bytes)) {
            ++g_wl.n_bad;
            std::printf("work lending: CHECK FAILED - layer %d expert %d in %s at byte %zu\n", sl.key / c.E, e,
                        g_wl.reg[sl.reg].name, sl.lo);
        }
    }
}

// The headroom (IK2_HEADROOM_MB): the free memory read; the block freed under pressure, taken (again) at a request's
// first token when the room is there
void hr_check(Model& M, bool first) {
    if (!g_wl.hr_on) return;
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    const bool have = g_wl.hr_reg >= 0 && g_wl.reg[(size_t) g_wl.hr_reg].p;
    size_t sb_max = 0;
    for (const Layer& Ly : M.L) sb_max = std::max(sb_max, Ly.slot_bytes);
    if (have) {
        if (fr >= g_wl.hr_floor / 2) return;
        WorkLendRegion& R = g_wl.reg[(size_t) g_wl.hr_reg];
        wl_land(M, true);
        std::vector<WorkLendSlot> stay;
        for (const auto& sl : g_wl.slots) {
            if (sl.reg != g_wl.hr_reg) {
                stay.push_back(sl);
                continue;
            }
            g_wl.ptr[sl.key] = nullptr, g_wl.placed[sl.key] = 0, g_wl.n_back += sl.state == 2;
        }
        g_wl.slots.swap(stay);
        g_offs.tick = ~0ull;
        off_tables(M);   // (the tables first, the stream idle: then the block is nobody's)
        std::fprintf(stderr, "headroom: %.0f MiB free on the card - %.2f GiB given back\n", fr / 1048576.0, R.bytes / 1073741824.0);
        std::fflush(stderr);
        CU(cudaFree(R.p));
        R.p = nullptr, R.bytes = R.top = 0;
        g_wl.hr_quiet = 0, ++g_wl.hr_drops;
        return;
    }
    if (!first) return;
    if (fr < g_wl.hr_floor + 8 * sb_max) {
        g_wl.hr_quiet = 0;
        return;
    }
    if (++g_wl.hr_quiet < kHrQuiet) return;
    size_t bytes = (fr - g_wl.hr_floor) & ~(((size_t) 2 << 20) - 1);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        p = nullptr;
#ifdef MAYA_USE_SYCL   // (Intel: more than the GPU gives in one allocation - then as much as it gives in one)
        const size_t cap = maya::sycl_compat::max_alloc() & ~(((size_t) 2 << 20) - 1);
        if (bytes > cap && cap >= 8 * sb_max && cudaMalloc(&p, cap) == cudaSuccess) bytes = cap;
        else p = nullptr;
#endif
        if (!p) {
            g_wl.hr_quiet = 0;
            return;
        }
    }
    WorkLendRegion r;
    r.p = (uint8_t*) p, r.bytes = bytes, r.keep = 0, r.top = bytes, r.name = "headroom", r.own = true;
    if (g_wl.hr_reg < 0) g_wl.hr_reg = (int) g_wl.reg.size(), g_wl.reg.push_back(r);
    else g_wl.reg[(size_t) g_wl.hr_reg] = r;
    ++g_wl.hr_grows;
    std::fprintf(stderr, "headroom: %.2f GiB of the card's free memory taken for experts (%.0f MiB left free)\n",
                bytes / 1073741824.0, (fr - bytes) / 1048576.0);
    std::fflush(stderr);
}

// a prompt chunk's start: every lent expert given back - the tables first, in stream order, then the rows are the chunk's
void wl_back(Model& M) {
    if (!g_wl.on) return;
    g_wl.filled = false;
    hr_check(M, false);
    if (g_wl.slots.empty()) return;
    const double t0 = now();
    wl_land(M, true);
    if (g_wl.check) {
        wl_verify(M);
        std::fprintf(stderr, "work lending: %zu experts given back before a prompt chunk; check: %llu compared, %llu differ\n",
                     g_wl.slots.size(), (unsigned long long) g_wl.n_checked, (unsigned long long) g_wl.n_bad);
    }
    std::vector<WorkLendSlot> stay;
    for (const auto& sl : g_wl.slots) {
        if (g_wl.reg[sl.reg].own) {
            stay.push_back(sl);
            continue;
        }
        g_wl.ptr[sl.key] = nullptr, g_wl.placed[sl.key] = 0, g_wl.n_back += sl.state == 2;
    }
    const bool any = stay.size() != g_wl.slots.size();
    g_wl.slots.swap(stay);
    for (auto& r : g_wl.reg)
        if (!r.own) r.top = r.bytes;
    if (any) g_offs.tick = ~0ull, off_tables(M);
    g_wl.t_host += now() - t0;
}

// a token's or a window's start: after a prompt the regions take the most picked experts outside the tier and the
// K / V rows (placed at once, copied a batch at a time beside the tokens); a batch that landed goes into the tables
inline void wl_token(Model& M) {
    if (!g_wl.on) return;
    if (g_wl.pending) wl_land(M, false);
    if (g_wl.hr_on && !g_wl.filled) hr_check(M, true), g_wl.hr_tok = 0;
    else if (g_wl.hr_on && ++g_wl.hr_tok >= 64) hr_check(M, false), g_wl.hr_tok = 0;
    if (!g_wl.filled) {
        g_wl.filled = true;
        const double t0 = now();
        const Config& c = M.c;
        ExpertCache& EC = g_dev[0].EC;
        const size_t nE = (size_t) c.n_layer * c.E;
        std::vector<int> cand;
        for (int key = 0; key < (int) nE; ++key)
            if (EC.loc[key] < 0 && !g_wl.placed[key] && !(g_lend.placed.size() == nE && g_lend.placed[key]) &&
                !(g_offs.keep && g_offs.keep_loc[(size_t) key] >= 0))   // (a kept staging slot has it)
                cand.push_back(key);
        if (g_tier_rank.size() == nE)
            std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return g_tier_rank[a] < g_tier_rank[b]; });
        else if (g_lend.value.size() == nE)
            std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) {
                return g_lend.value[a] / M.L[a / c.E].slot_bytes > g_lend.value[b] / M.L[b / c.E].slot_bytes;
            });
        int n = 0;
        for (int key : cand) {
            const size_t sb = M.L[key / c.E].slot_bytes;
            int best = -1;
            size_t best_lo = 0;
            for (size_t ri = 0; ri < g_wl.reg.size() && best < 0; ++ri) {   // (the headroom's block first)
                const size_t r = g_wl.hr_reg < 0 ? ri : ri == 0 ? (size_t) g_wl.hr_reg : ri - (ri <= (size_t) g_wl.hr_reg);
                const WorkLendRegion& R = g_wl.reg[r];
                if (R.top < sb) continue;
                const uintptr_t at = ((uintptr_t) R.p + R.top - sb) & ~(uintptr_t) 255;   // (as the cache's slots)
                if (at >= (uintptr_t) R.p + R.keep) best = (int) r, best_lo = (size_t) (at - (uintptr_t) R.p);
            }
            if (best < 0) continue;   // (a smaller slot size may still fit)
            WorkLendSlot sl;
            sl.key = key, sl.reg = best, sl.lo = best_lo;
            g_wl.reg[best].top = best_lo;
            g_wl.placed[key] = 1;
            g_wl.slots.push_back(sl);
            ++n;
        }
        if (n) {
            CU(cudaEventRecord(g_wl.from, g_s));   // (the rows' last writers - the prompt's kernels - done first)
            CU(cudaStreamWaitEvent(g_wl.st, g_wl.from, 0));
        }
        g_wl.t_host += now() - t0;
    }
    if (!g_wl.pending) wl_issue(M);
}

// The lane-parity mode (IK2_LANE=1, =fetch / =cpu: every miss to one side - tests): the CPU lane started and the
// split's figures measured here (an expert on the lane, over the bus, on the GPU).  False: the layers' experts are
// not in formats the exact lane has (NVFP4 / Q8_0, or IQ2_XXS / IQ2_XS / IQ1_S / IQ1_M - Inkling 2 Small's - with
// rows of whole 256-value blocks; gate and up of one type) - the offload path goes on without it.
// (whether the exact lane has every layer's expert formats - lane_init's own test, also asked before the tier's plan)
bool lane_fmt_ok(const Config& c, int t) {
    const bool iq = t == k::kIQ2_XXS || t == k::kIQ2_XS || t == k::kIQ1_S || t == k::kIQ1_M;
#ifdef IK2_EXL3   // (an EXL3 pack's mul1 experts: ik2_exact_x3.h's sums, outputs in transform blocks of 128)
    if (t == kEXL3) return c.exl3_cb == 2 && c.C % 128 == 0 && c.F % 128 == 0;
#endif
    return t == k::kNVFP4 || t == k::kQ8_0 || (iq && c.C % 256 == 0 && c.F % 256 == 0);
}
bool lane_formats(const Model& M) {
    const Config& c = M.c;
    if (c.F % 32 || c.C % 64 || c.K > k::kOffMaxK) return false;
    for (int l = 0; l < c.n_layer; ++l) {
        const Layer& Ly = M.L[l];
        if (!lane_fmt_ok(c, Ly.ty[0]) || Ly.ty[1] != Ly.ty[0] || !lane_fmt_ok(c, Ly.ty[2])) return false;
#ifdef IK2_EXL3
        if (Ly.ty[0] == kEXL3)
            for (int r = 0; r < 3; ++r)
                if (Ly.x3.cb != 2 || Ly.x3.k2[r] < 2 || Ly.x3.k2[r] > 16) return false;
#endif
    }
    return true;
}
// The layers' classes in the split's figures (LaneCost's 0 / 1): NVFP4 / Q8_0 by the gate's type (Mini's, as
// before); the IQ types by the down's - 0 the most common down type (Small: IQ1_S), 1 the others
std::vector<int> lane_classes(const Model& M) {
    const Config& c = M.c;
    std::vector<int> cls(c.n_layer, 0), n_down(64, 0);
    for (int l = 0; l < c.n_layer; ++l)
        if (M.L[l].ty[2] >= 0 && M.L[l].ty[2] < 64) ++n_down[M.L[l].ty[2]];
    const int top = (int) (std::max_element(n_down.begin(), n_down.end()) - n_down.begin());
    for (int l = 0; l < c.n_layer; ++l) {
        const Layer& Ly = M.L[l];
        cls[l] = Ly.ty[0] == k::kNVFP4 || Ly.ty[0] == kEXL3 ? 0 : Ly.ty[0] == k::kQ8_0 ? 1 : Ly.ty[2] == top ? 0 : 1;
    }
    return cls;
}

// The per-PC calibration's file (IK2_CALIB: its file, default ~/.maya/ik2-offload-calib.txt; "0" or empty: none)
// and this GPU's, CPU's and lane's key in it; lane_calib_read: the key's last line (false: none kept yet)
std::string lane_calib_path() {
    const char* ce = getenv("IK2_CALIB");
    std::string cal_path = ce && *ce ? ce : "";
    if (cal_path.empty()) {
        const char* home = getenv("HOME") ? getenv("HOME") : getenv("USERPROFILE");
        if (home) cal_path = std::string(home) + "/.maya/ik2-offload-calib.txt";
    }
    return cal_path;
}
bool keep_read(const std::string& key, float& f) {
    std::ifstream in(lane_calib_path() + ".keep");
    std::string k, line;
    bool ok = false;
    while (std::getline(in, line)) {
        const size_t tab = line.rfind('\t');
        if (tab == std::string::npos || line.compare(0, tab, key)) continue;
        const float v = (float) std::atof(line.c_str() + tab + 1);
        if (v > 0.0f && v <= 2.0f) f = v, ok = true;
    }
    return ok;
}
void keep_write(const std::string& key, float f) {
    const std::string path = lane_calib_path() + ".keep";
    std::vector<std::string> keepl;
    {
        std::ifstream in(path);
        std::string line;
        while (std::getline(in, line)) {
            const size_t tab = line.rfind('\t');
            if (tab != std::string::npos && line.compare(0, tab, key)) keepl.push_back(line);
        }
    }
    std::ofstream out(path, std::ios::trunc);
    for (const auto& l : keepl) out << l << "\n";
    out << key << "\t" << f << "\n";
}
bool lane_iq(int t) { return t == k::kIQ2_XXS || t == k::kIQ2_XS || t == k::kIQ1_S || t == k::kIQ1_M; }
// the lane's NUMA placement (ik2::lane::place): every model whose experts the lane has rows for (IK2_LANE_NUMA=0:
// none).  It runs only where the PC has two or more nodes with CPUs; NVFP4's rows are bound by the RAM there once
// the experts sit on one node (Mini at 10 / 8 GiB on two sockets: a lane job ~1.4x faster with the placement).
bool lane_numa_wanted(const Model& M) {
    if (const char* e = getenv("IK2_LANE_NUMA"); e && *e) return std::atoi(e) != 0;
    return lane_formats(M);
}
// IK2_LANE_ROWS=avx2 / scalar (tests): the lane's rows in a form below the CPU's best - the same bits, the speed of
// a CPU without the better one (its own calibration: the form is in the key)
void lane_rows_pick() {
    static bool done = false;
    if (done) return;
    done = true;
    if (const char* e = getenv("IK2_LANE_ROWS"); e && *e && !ik2::lane::rows_force(e))
        std::printf("NOTE IK2_LANE_ROWS=%s not taken: this CPU does not have that form\n", e);
}
std::string lane_calib_key(const Model& M, int threads) {
    lane_rows_pick();
    const Config& c = M.c;
    cudaDeviceProp p{};
    CU(cudaGetDeviceProperties(&p, 0));
    size_t fr = 0, tot = 0;
    CU(mem_info(&fr, &tot));
    char kb[256];
    std::snprintf(kb, sizeof kb, "%s|%zu MiB|%u logical|%zu physical|%s|lane %d|C %d F %d", p.name, tot >> 20,
                  std::thread::hardware_concurrency(), maya::kernels::cpu::physical_cores(false).size(),
                  ik2::lane::rows_form(), threads, c.C, c.F);
    std::string key = kb;
    // (the IQ rows' second form, and the experts' rows over the NUMA nodes: a calibration of their own - NVFP4 /
    //  Q8_0 models without the placement keep their key)
    bool iq = false;
    for (int l = 0; l < c.n_layer; ++l) iq = iq || lane_iq(M.L[l].ty[0]) || lane_iq(M.L[l].ty[2]);
    if (iq) key += "|iqrows2";
    if (lane_numa_wanted(M) && ik2::lane::numa_parts() > 1) key += "|numa" + std::to_string(ik2::lane::numa_parts());
    for (char& ch : key) ch = ch == ' ' ? '_' : ch;
    return key;
}
bool lane_calib_read(const std::string& cal_path, const std::string& key, k::LaneCost& cal, int& cal_thr) {
    bool have = false;
    if (!cal_path.empty() && cal_path != "0")
        if (std::ifstream in(cal_path); in)
            for (std::string ln; std::getline(in, ln);) {
                std::istringstream is(ln);
                std::string kk;
                k::LaneCost t{};
                int th = 0;
                if ((is >> kk >> th >> t.cpu[0] >> t.cpu[1] >> t.fetch[0] >> t.fetch[1] >> t.gpu[0] >> t.gpu[1] >> t.lat) &&
                    kk == key && th > 0)
                    cal = t, cal_thr = th, have = true;   // (the last line of the key wins)
            }
    return have;
}

// The lane timed for the calibration, on a thread of its own: the lane pins the thread that brings it jobs to the
// core its workers leave free, for good.  Timed from the main thread, that one stayed on that core beside the lane's
// feeder for the whole run - a PC's first start (no calibration kept yet) then decoded at ~0.6x of every later one.
double lane_time_experts(int l, const int* ex, int n, const float* x, int reps) {
    double t = 0.0;
    std::thread th([&] { t = g_offs.lane->time_experts(l, ex, n, x, reps); });
    th.join();
    return t;
}
// ---- the lane's size chosen in real decode (IK2_LANE_TUNE=0: the load's timing alone, as before).
// The load's timing (single calls on an idle lane) cannot rank the sizes: what a size is worth shows only while the
// GPU, its driver's threads and the thread that waits for it share the CPUs with the lane.  So a lane of the engine's
// own size is made at its largest - every logical CPU of the process but one, left to the waiting thread - with the
// workers past the size in use asleep, and a trial measures the candidate sizes on the answers' own tokens.  The
// tokens are computed as always: a lane's size changes who computes a row, never the row.
//
// The trial.  A token's time is the time between two decoded tokens' starts with nothing between them: a prompt
// read, a new request or a window of drafted tokens ends the run of measured tokens, and the first tokens after one
// (and the first after a change of size) are not measured.  A size is tried kLtTok tokens at a time (a block: the
// mean of its tokens, a token counted at 3x the block's median at most); a round tries every size once, in turns up
// and down, so a drift meets every size alike; the sizes are compared by their differences round by round.  A size
// kLtFar behind in the first rounds (best block against best block, from the second round), or behind the best by
// more than kLtCap with 2.5 standard errors and more to spare, leaves the trial (its tokens are slow ones); the
// first round also stops climbing at a size kLtCut times slower than a smaller one in two blocks running, in a
// round no other program worked in (a many-core PC's sizes past its cores).  The first trial starts kLtWarm decoded tokens into the process: its first are slow.  The trial ends when every size left is either as good as
// the best within kLtTol for sure or measured to kLtRes, or after kLtMaxR rounds; it runs over as many answers as
// that takes - the sizes still in it are within a few percent of each other, so it costs next to nothing by then.
// Kept: the SMALLEST size not behind the best by more than twice its own measured noise (kLtTol at least, kLtCap
// at most) - sizes that cannot be told apart leave the most CPUs to other programs; and every logical CPU but one,
// the size that falls first when anything else runs, only when it beats every other size by kLtTop and the noise.  Written beside the calibration under the key +
// "|size|h<the share of the experts in host memory>" with the rounds and the noise it rests on; later starts read
// it back and skip the trial.
//
// A look again: every kLtCheck decoded tokens (twice as far apart each time it agrees) the size kept is tried
// against its two neighbours the same way; it changes, and the kept line with it, only when another size beats it
// by more than the noise and kLtCap.
//
// Other programs.  Their CPU use is read every quarter second (the system's CPU time less this process's) and
// averaged over a window: a trial waits - one line says so - while they use kLtBusy CPUs or more over 2 s, goes on
// (a line again) once they are under kLtQuiet over 3 s, and a round they took a CPU of is measured again; the
// rounds before stay.  Outside a trial the lane gives back the CPUs they need beyond the free ones (by the last
// half second: at once), half of its size at most and never under a thread a core but one, and takes them again
// when 1.5 s were quiet.  A process kept to
// part of the CPUs (taskset, a container, an affinity mask) counts its share of the others' work: where they run
// is not known.  A PC that is never quiet for kLtWaitMax decoded tokens is measured as it is.
constexpr int kLtTok = 6, kLtAfterBreak = 2, kLtWarm = 32, kLtMinR = 4, kLtMaxR = 40, kLtCheckR = 16;
constexpr double kLtCut = 1.4, kLtFar = 1.08, kLtCap = 0.015, kLtTol = 0.0075, kLtRes = 0.004, kLtTop = 0.02;
constexpr double kLtBusy = 1.25, kLtQuiet = 0.75, kLtRound = 1.0;
constexpr long long kLtCheck = 2000, kLtCheckWeak = 300;
constexpr int kLtWaitMax = 1500;
struct LaneTune {
    bool on = false;
    int pick = 0, maxn = 0, active = 0, logi = 0, phys = 0, load_pick = 0;   // (sizes: lane threads)
    std::vector<int> ladder;                // the sizes a trial may try on this PC, ascending
    std::vector<int> cand;                  // a trial's sizes still in it, ascending (empty: no trial)
    std::vector<std::vector<double>> val;   // each one's block value by round, seconds a token
    std::vector<std::pair<int, double>> out;   // the sizes that left: size, seconds a token
    std::vector<double> rv, smp;            // this round's values; this block's token times
    int pos = -1, settle = 0, tokens = 0, max_rounds = 0, dirty = 0, waited = 0;
    bool beside = false;                    // (a PC that is never quiet: the trial run beside the other programs)
    bool check = false, waiting = false, said = false, twice = false;
    double r_all = 0, r_self = 0, r_at = 0;   // the round's start: the CPU times
    double t_last = 0;                      // the last decoded token's start (0: none to measure from)
    unsigned long long e_last = 0;
    long long n_dec = 0, next_check = 0, check0 = kLtCheck, gap = kLtCheck;   // (decoded tokens; the looks again)
    std::string path, key;
    double s_all = 0, s_self = 0, s_at = 0, share = 1.0;   // the other programs' CPUs: the last look
    double ring_w[16] = {}, ring_o[16] = {};
    int ring_n = 0, ring_i = 0;
    bool known = false, reduced = false;
    FILE* log = nullptr;                    // IK2_LANE_TUNE_LOG=file: every token's size, ms, lane experts, state
};
LaneTune g_lt;
bool g_lane_wait = [] {   // IK2_LANE_WAIT=0: the driver's own wait at a token's end in lane parity too
    const char* e = getenv("IK2_LANE_WAIT");
    return !(e && !std::atoi(e));
}();
void lane_tune_size(int n) {
    n = std::max(1, std::min(n, g_lt.maxn));
    if (n != g_lt.active) g_offs.lane->set_active(n), g_lt.active = n;
}
// (a run of measured tokens ends here: a prompt read, a new request, a drafted window)
void lane_tune_break() { g_lt.t_last = 0; }
// (the CPU time used on this process's CPUs: all programs' and its own - exact under an affinity mask where the
//  system tells each CPU's, else the whole PC's with the others' part scaled by the process's share of the CPUs)
bool lane_tune_cpu(double& all_us, double& self_us) {
    bool exact = false;
    return ik2::lane::cpu_times_own(all_us, self_us, exact);
}
// the other programs' CPUs over the last `sec` seconds (-1: not known, or not looked at for that long yet)
double lane_tune_others(double sec) {
    const LaneTune& T = g_lt;
    double w = 0, ow = 0;
    for (int k = 0; k < T.ring_n && w < sec; ++k) {
        const int i = (T.ring_i - 1 - k + 32) % 16;
        w += T.ring_w[i], ow += T.ring_o[i] * T.ring_w[i];
    }
    return w >= 0.75 * sec && w > 0 ? ow / w : -1.0;
}
void lane_tune_begin(bool check) {
    LaneTune& T = g_lt;
    T.cand.clear();
    if (check) {   // (the size kept and the ladder's sizes on either side of it)
        const auto it = std::lower_bound(T.ladder.begin(), T.ladder.end(), T.pick);
        if (it != T.ladder.begin()) T.cand.push_back(*(it - 1));
        T.cand.push_back(T.pick);
        const auto up = it != T.ladder.end() && *it == T.pick ? it + 1 : it;
        if (up != T.ladder.end()) T.cand.push_back(*up);
    } else {
        T.cand = T.ladder;
    }
    if (T.cand.size() < 2) T.cand.clear();
    T.val.assign(T.cand.size(), {}), T.out.clear(), T.rv.clear(), T.smp.clear();
    T.pos = -1, T.tokens = 0, T.dirty = 0, T.waited = 0, T.check = check, T.waiting = T.said = T.beside = false;
    T.max_rounds = check ? kLtCheckR : kLtMaxR;
}
void lane_tune_setup(const std::string& cal_path, const std::string& key, int host_pct) {
    g_lt = LaneTune{};
    if (const char* e = getenv("IK2_LANE_TUNE"); e && !std::atoi(e)) return;
    const int logi = ik2::lane::logical_cpus(), phys = (int) maya::kernels::cpu::physical_cores(false).size();
    const int cur = g_offs.lane->threads();
    const int maxn = std::max(cur, logi - 1);
    if (maxn < 2) return;
    LaneTune& T = g_lt;
    T.path = cal_path, T.key = key + "|size|h" + std::to_string(host_pct);
    k::LaneCost d{};
    int kept = 0;
    const bool have = lane_calib_read(cal_path, T.key, d, kept);
    if (maxn != cur) g_offs.lane->set_threads(maxn - 1);
    T.on = true, T.maxn = maxn, T.active = maxn, T.load_pick = cur, T.pick = have ? std::min(kept, maxn) : cur;
    if (const char* e = getenv("IK2_LANE_TUNE"); e && std::atoll(e) > 1) T.check0 = T.gap = std::atoll(e);
    lane_tune_size(T.pick);
    for (int n : {cur, phys - 1, phys, (phys + logi) / 2, logi - 2, logi - 1})
        if (n >= 1 && n <= maxn && std::find(T.ladder.begin(), T.ladder.end(), n) == T.ladder.end()) T.ladder.push_back(n);
    std::sort(T.ladder.begin(), T.ladder.end());
    bool exact = false;
    T.known = ik2::lane::cpu_times_own(T.s_all, T.s_self, exact);
    T.s_at = now();
    T.logi = logi, T.phys = phys;
    T.share = exact ? 1.0 : std::min(1.0, (double) logi / std::max(1u, std::thread::hardware_concurrency()));
    if (!have) lane_tune_begin(false);
    else T.next_check = d.fetch[0] >= kLtMinR ? T.check0 : std::min(T.check0, kLtCheckWeak);   // (a line without its rounds: looked at soon)
    if (const char* e = getenv("IK2_LANE_TUNE_LOG"); e && *e) T.log = std::fopen(e, "a");
}
// a size's mean over the rounds, and its difference to size b round by round: the mean and its standard error
double lane_tune_mean(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / (double) v.size();
}
void lane_tune_diff(int j, int b, double& md, double& se) {
    const LaneTune& T = g_lt;
    const auto &a = T.val[(size_t) j], &c = T.val[(size_t) b];
    const size_t R = std::min(a.size(), c.size());
    md = se = 0;
    if (R == 0 || j == b) return;
    for (size_t r = 0; r < R; ++r) md += a[r] - c[r];
    md /= (double) R;
    double ss = 0;
    for (size_t r = 0; r < R; ++r) ss += (a[r] - c[r] - md) * (a[r] - c[r] - md);
    se = R > 1 ? std::sqrt(ss / (double) (R - 1) / (double) R) : 1e30;
}
void lane_tune_drop(int j, double v) {   // (v: its seconds a token; < 0: never tried)
    LaneTune& T = g_lt;
    T.out.push_back({T.cand[(size_t) j], v});
    T.cand.erase(T.cand.begin() + j), T.val.erase(T.val.begin() + j);
    if (T.rv.size() > (size_t) j) T.rv.erase(T.rv.begin() + j);
}
void lane_tune_done() {
    LaneTune& T = g_lt;
    const int n = (int) T.cand.size(), R = (int) T.val[0].size();
    std::vector<double> m(n), md(n), se(n);
    int best = 0, inc = -1;
    for (int j = 0; j < n; ++j) {
        m[j] = lane_tune_mean(T.val[(size_t) j]);
        if (m[j] < m[best]) best = j;
        if (T.cand[(size_t) j] == T.pick) inc = j;
    }
    auto smallest = [&] {   // (the smallest size within its own noise of the best)
        int j = 0;
        while (j < n && j != best && md[j] > std::min(kLtCap, std::max(kLtTol, 2.0 * se[j] / m[best])) * m[best]) ++j;
        if (j >= n) j = best;
        if (n > 1 && T.cand[(size_t) j] >= T.logi - 1) {   // every logical CPU but one (so the best): only when it is
            int second = -1;                               // the best beyond doubt - else the best of the others
            for (int q = 0; q < n; ++q)
                if (q != j && (second < 0 || m[q] < m[second])) second = q;
            if (md[second] <= kLtTop * m[best] + 2.0 * std::min(se[second], m[best])) j = second;
        }
        return j;
    };
    for (int j = 0; j < n; ++j) lane_tune_diff(j, best, md[j], se[j]);
    int take;
    if (!T.check || inc < 0) take = smallest();
    else take = inc != best && md[inc] > std::max(2.0 * se[inc], kLtCap * m[best]) ? smallest() : inc;
    double noise = 0;
    for (int j = 0; j < n; ++j) noise = std::max(noise, se[j] < 1e29 ? se[j] / m[best] : 0.0);
    std::vector<std::pair<int, std::string>> all;
    char b[64];
    for (int j = 0; j < n; ++j) std::snprintf(b, sizeof b, "%d: %.2f", T.cand[(size_t) j], 1e3 * m[j]), all.push_back({T.cand[(size_t) j], b});
    for (const auto& o : T.out) {
        if (o.second < 0) std::snprintf(b, sizeof b, "%d: not tried", o.first);
        else std::snprintf(b, sizeof b, "%d: %.1f (left)", o.first, 1e3 * o.second);
        all.push_back({o.first, b});
    }
    std::sort(all.begin(), all.end());
    std::string txt;
    for (const auto& a : all) txt += (txt.empty() ? "" : ", ") + a.second;
    const int was = T.pick, now_pick = T.cand[(size_t) take];
    if (!T.check)
        std::fprintf(stderr, "lane size: %d threads kept (the load's timing said %d) after %d rounds on %d of the answers' "
                             "own tokens, noise %.1f%% - ms a token by size: %s\n", now_pick, T.load_pick, R, T.tokens,
                     100 * noise, txt.c_str());
    else
        std::fprintf(stderr, "lane size: looked again after %lld tokens - %d threads %s (%d rounds, noise %.1f%%; ms a "
                             "token by size: %s)\n", T.n_dec, now_pick, now_pick == was ? "stay" : "kept from now on", R,
                     100 * noise, txt.c_str());
    if ((!T.check || now_pick != was) && !T.path.empty() && T.path != "0")
        if (std::ofstream out(T.path, std::ios::app); out)
            out << T.key << ' ' << now_pick << ' ' << 1e3 * m[take] << ' ' << 1e3 * m[best] << ' ' << R << ' '
                << 100 * noise << " 0 0 0\n";
    T.gap = T.check && now_pick == was ? std::min(T.gap * 2, 16 * T.check0) : T.check0;
    T.next_check = T.n_dec + T.gap;
    T.pick = now_pick;
    T.cand.clear(), T.pos = -1;
    lane_tune_size(T.pick);
}
// a round kept: the sizes that leave, and whether the trial is over
void lane_tune_round() {
    LaneTune& T = g_lt;
    for (size_t j = 0; j < T.cand.size(); ++j) T.val[j].push_back(T.rv[j]);
    const int R = (int) T.val[0].size();
    for (bool again = true; again && T.cand.size() > 1;) {
        again = false;
        const int n = (int) T.cand.size();
        std::vector<double> m(n);
        int best = 0;
        for (int j = 0; j < n; ++j)
            if ((m[j] = lane_tune_mean(T.val[(size_t) j])) < m[best]) best = j;
        for (int j = n - 1; j >= 0 && !again; --j) {
            // (a look again: the size kept leaves on evidence only)
            if (j == best || (T.check && R < kLtMinR && T.cand[(size_t) j] == T.pick)) continue;
            double md, se;
            lane_tune_diff(j, best, md, se);
            // (the first rounds: by each size's best block, so one slow block drops none; never after one round)
            const auto low = [&](int q) { return *std::min_element(T.val[(size_t) q].begin(), T.val[(size_t) q].end()); };
            // (looked at every round: the fewer the rounds, the more standard errors asked for)
            if (R < kLtMinR ? R > 1 && low(j) > kLtFar * low(best) : md - (2.5 + 6.0 / R) * se > kLtCap * m[best])
                lane_tune_drop(j, m[j]), again = true;
        }
    }
    bool over = T.cand.size() == 1 || R >= T.max_rounds;
    if (!over && R >= kLtMinR) {
        const int n = (int) T.cand.size();
        int best = 0;
        for (int j = 1; j < n; ++j)
            if (lane_tune_mean(T.val[(size_t) j]) < lane_tune_mean(T.val[(size_t) best])) best = j;
        const double mb = lane_tune_mean(T.val[(size_t) best]);
        over = true;
        for (int j = 0; j < n && over; ++j) {
            double md, se;
            lane_tune_diff(j, best, md, se);
            over = j == best || se <= kLtRes * mb || md + 2.0 * se <= kLtTol * mb;
        }
    }
    if (over) lane_tune_done();
}
void lane_tune_round_begin(double t) {
    LaneTune& T = g_lt;
    const int R = (int) T.val[0].size(), n = (int) T.cand.size(), first = T.cand[(size_t) (R % 2 ? n - 1 : 0)];
    T.pos = 0, T.settle = first != T.active, T.twice = false, T.smp.clear(), T.rv.assign(T.cand.size(), 0.0);
    T.r_at = t;
    if (T.known) lane_tune_cpu(T.r_all, T.r_self);
    lane_tune_size(first);
}
// (other programs used kLtRound CPUs or more since the round's start)
bool lane_tune_round_dirty(double t) {
    const LaneTune& T = g_lt;
    double a = 0, s = 0;
    return !T.beside && T.known && lane_tune_cpu(a, s) && t > T.r_at &&
           T.share * std::max(0.0, (a - T.r_all) - (s - T.r_self)) / ((t - T.r_at) * 1e6) >= kLtRound;
}
// at each token's start (decode: a token of an answer - the others end a run of measured tokens)
void lane_tune_token(bool decode) {
    LaneTune& T = g_lt;
    const double t = now(), dt = decode && T.t_last > 0 ? t - T.t_last : -1.0;
    T.t_last = decode ? t : 0.0;
    bool sampled = false;
    if (T.known && t - T.s_at >= 0.25) {   // the other programs' CPUs since the last look
        double a = 0, s = 0;
        if (lane_tune_cpu(a, s)) {
            const double w = t - T.s_at;
            if (w > 5.0) T.ring_n = 0;   // (not looked at for long: says nothing of now)
            else {
                T.ring_w[T.ring_i] = w;
                T.ring_o[T.ring_i] = T.share * std::max(0.0, (a - T.s_all) - (s - T.s_self)) / (w * 1e6);
                T.ring_i = (T.ring_i + 1) % 16, T.ring_n = std::min(16, T.ring_n + 1);
            }
            T.s_all = a, T.s_self = s, T.s_at = t, sampled = true;
        }
    }
    if (decode) ++T.n_dec;
    if (T.log) {
        const unsigned long long e = g_offs.lane->experts();
        if (dt > 0)
            std::fprintf(T.log, "%d %.3f %llu %d %d\n", T.active, 1e3 * dt, e - T.e_last, T.cand.empty() ? 0 : T.pos < 0 ? 1 : 2,
                         T.settle);
        T.e_last = e;
    }
    if (T.cand.empty() || T.pos < 0) {   // no size on trial: the size kept, less the CPUs other programs take
        if (sampled || T.active != T.pick) {
            // (free: the logical CPUs past the lane and the waiting thread - the others' first)
            const double o = std::max(lane_tune_others(0.5), lane_tune_others(1.5));
            const int need = o >= 1.0 ? (int) (o - (T.logi - T.pick - 1) + 0.5) : 0;
            // (never under a thread a core but one: a lane that gave whole cores away to low-priority work lost more
            //  than it left - measured; the second threads of the cores are what it gives back)
            lane_tune_size(std::max(std::max((T.pick + 1) / 2, std::min(T.pick, T.phys - 1)), T.pick - std::max(0, need)));
            if ((T.active < T.pick) != T.reduced) {
                T.reduced = T.active < T.pick;
                if (T.reduced)
                    std::fprintf(stderr, "lane size: %d of %d threads while other programs use %.1f CPUs\n", T.active, T.pick, o);
                else
                    std::fprintf(stderr, "lane size: %d threads again\n", T.pick);
            }
        }
    }
    if (!decode) return;
    if (T.cand.empty()) {
        if (T.next_check > 0 && T.n_dec >= T.next_check) lane_tune_begin(true), T.next_check = T.n_dec + T.gap;
        if (T.cand.empty()) return;
    }
    const double o2 = lane_tune_others(2.0), o3 = lane_tune_others(3.0);
    if (!T.beside && !T.waiting && (o2 >= kLtBusy || T.dirty >= 3)) {   // a busy PC: the trial waits (its rounds so far stay)
        T.waiting = true, T.pos = -1, T.dirty = 0;
        lane_tune_size(T.pick);
        std::fprintf(stderr, "lane size: the trial of the lane's size waits - other programs use %.1f CPUs; it goes on "
                             "when they stop\n", std::max(0.0, o2));
    }
    if (T.waiting) {
        if (o3 >= 0 && o3 < kLtQuiet) {
            std::fprintf(stderr, "lane size: the PC is quiet again - the trial goes on\n");
        } else if (++T.waited >= kLtWaitMax && !T.check) {   // (never quiet: this PC's usual state - measured in it)
            T.beside = true;
            std::fprintf(stderr, "lane size: other programs keep using %.1f CPUs - the trial runs beside them\n",
                         std::max(0.0, o2));
        } else {
            return;
        }
        T.waiting = false;
    }
    if (T.pos < 0) {   // a round's start (the first: once the other programs' CPUs are known)
        if (dt < 0 || (T.known && o2 < 0) || T.n_dec < kLtWarm) return;   // (a start's first tokens are slow ones)
        if (!T.said && !T.check) {
            std::string s;
            for (int n : T.cand) s += (s.empty() ? "" : ", ") + std::to_string(n);
            std::fprintf(stderr, "lane size: trying %s threads on the answers' own tokens (the same answers; once for "
                                 "this PC and layout)\n", s.c_str());
        }
        T.said = true;
        lane_tune_round_begin(t);
        return;
    }
    if (dt < 0) {   // (the run of tokens was cut: the next ones settle)
        T.settle = std::max(T.settle, kLtAfterBreak);
        return;
    }
    if (T.settle > 0) {
        --T.settle;
        return;
    }
    T.smp.push_back(dt), ++T.tokens;
    if ((int) T.smp.size() < kLtTok) return;
    // a block's end: its value, the next size's turn
    const int R = (int) T.val[0].size();
    int n = (int) T.cand.size();
    const int j = R % 2 ? n - 1 - T.pos : T.pos;
    std::vector<double> srt = T.smp;
    std::sort(srt.begin(), srt.end());
    const double cap = 3.0 * 0.5 * (srt[(size_t) kLtTok / 2 - 1] + srt[(size_t) kLtTok / 2]);
    double v = 0;
    for (double x : T.smp) v += std::min(x, cap);
    T.rv[(size_t) j] = v / kLtTok;
    T.smp.clear();
    if (R == 0 && !T.check && j > 0) {   // (the first round climbs: no further than a size far slower than a smaller one)
        const double low = *std::min_element(T.rv.begin(), T.rv.begin() + j);
        if (T.rv[(size_t) j] > kLtCut * low && !T.twice) {   // (one slow block proves nothing: this size once more)
            T.twice = true;
            return;
        }
        if (T.rv[(size_t) j] > kLtCut * low) {
            if (lane_tune_round_dirty(t)) {   // (other programs worked in this round: no proof - the round again)
                ++T.dirty, T.pos = -1;
                if (T.dirty < 3) lane_tune_round_begin(t);
                else lane_tune_size(T.pick);
                return;
            }
            for (int q = n - 1; q >= j; --q) lane_tune_drop(q, q > j ? -1.0 : T.rv[(size_t) q]);
            n = j;
        }
        T.twice = false;
    }
    if (++T.pos < n) {
        T.settle = 1;
        lane_tune_size(T.cand[(size_t) (R % 2 ? n - 1 - T.pos : T.pos)]);
        return;
    }
    T.pos = -1;
    if (lane_tune_round_dirty(t)) ++T.dirty;   // (other programs took a CPU of this round: measured again)
    else T.dirty = 0, lane_tune_round();
    if (!T.cand.empty() && T.dirty < 3) lane_tune_round_begin(t);
    else lane_tune_size(T.pick);
}

#ifdef IK2_EXL3
// IK2_X3_CHECK=1: a few EXL3 experts in host memory through the GPU's exact kernels and the CPU lane's form, every
// output bit compared (h and y) - the lane-parity mode's promise, on this PC's own forms
void x3_lane_check(const Model& M) {
    const Config& c = M.c;
    const int C = c.C, F = c.F, n = 4;
    std::vector<float> x(C);
    for (int i = 0; i < C; ++i) x[i] = std::sin(0.37f * i + 0.1f) * 0.8f + 0.05f * std::cos(1.3f * i);
    float *xd = dalloc<float>(C), *hd = dalloc<float>((size_t) n * F), *yd = dalloc<float>((size_t) n * C);
    float* sgd = dalloc<float>(n);
    int* clsd = dalloc<int>(n);
    const uint8_t** tb = dalloc<const uint8_t*>(n);
    const std::vector<float> ones(n, 1.0f);
    CU(cudaMemcpy(xd, x.data(), (size_t) C * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(sgd, ones.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
    CU(cudaMemset(clsd, 0, (size_t) n * 4));
    size_t bad = 0, all = 0;
    double maxd = 0;
    for (int l : {0, c.n_layer / 2, c.n_layer - 1}) {
        const Layer& Ly = M.L[l];
        std::vector<int> ex;
        for (int e = 0; e < c.E && (int) ex.size() < n; e += 37 % c.E)
            if (Ly.nopin.empty() || !Ly.nopin[(size_t) e]) ex.push_back(e);
        for (int e = 0; e < c.E && (int) ex.size() < n; ++e)
            if ((Ly.nopin.empty() || !Ly.nopin[(size_t) e]) && std::find(ex.begin(), ex.end(), e) == ex.end()) ex.push_back(e);
        const int m = (int) ex.size();
        if (!m) continue;
        uint8_t* dev = dalloc<uint8_t>((size_t) m * Ly.slot_bytes);
        std::vector<const uint8_t*> slots(m);
        for (int i = 0; i < m; ++i) {
            CU(cudaMemcpy(dev + (size_t) i * Ly.slot_bytes, Ly.host[0] + (size_t) ex[i] * Ly.slot_bytes, Ly.slot_bytes,
                          cudaMemcpyHostToDevice));
            slots[i] = dev + (size_t) i * Ly.slot_bytes;
        }
        CU(cudaMemcpy(tb, slots.data(), (size_t) m * sizeof(void*), cudaMemcpyHostToDevice));
        off_gu_x(Ly, c, tb, clsd, m, xd, sgd, sgd, hd, g_s);
        off_dn_x(Ly, c, tb, clsd, m, hd, yd, g_s);
        std::vector<float> hg((size_t) m * F), yg((size_t) m * C), hc((size_t) m * F), yc((size_t) m * C);
        CU(cudaStreamSynchronize(g_s));
        CU(cudaMemcpy(hg.data(), hd, hg.size() * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(yg.data(), yd, yg.size() * 4, cudaMemcpyDeviceToHost));
        ik2::lane::LayerW lw{};
        lw.x3 = true;
        for (int r = 0; r < 3; ++r)
            lw.x3_suh[r] = Ly.x3.suh[r], lw.x3_svh[r] = Ly.x3.svh[r], lw.x3_tr[r] = Ly.x3.trellis[r], lw.x3_k2[r] = Ly.x3.k2[r];
        for (int i = 0; i < m; ++i)
            ik2::lane::x3_expert(lw, Ly.host[0] + (size_t) ex[i] * Ly.slot_bytes, x.data(), C, F, c.gate_cap, c.up_cap,
                                 hc.data() + (size_t) i * F, yc.data() + (size_t) i * C);
        for (size_t i = 0; i < hg.size(); ++i) bad += std::memcmp(&hg[i], &hc[i], 4) != 0, maxd = std::max(maxd, (double) std::fabs(hg[i] - hc[i]));
        for (size_t i = 0; i < yg.size(); ++i) bad += std::memcmp(&yg[i], &yc[i], 4) != 0, maxd = std::max(maxd, (double) std::fabs(yg[i] - yc[i]));
        all += hg.size() + yg.size();
        std::printf("IK2_X3_CHECK layer %d: %d experts, h[0..2] %.6f %.6f %.6f, y[0..2] %.6f %.6f %.6f (CPU %.6f %.6f %.6f)\n",
                    l, m, hg[0], hg[1], hg[2], yg[0], yg[1], yg[2], yc[0], yc[1], yc[2]);
        CU(cudaFree(dev));
    }
    std::printf("IK2_X3_CHECK: %zu of %zu values differ between the GPU's exact kernels and the CPU lane (%s rows%s), max |d| %.3g\n",
                bad, all, ik2::lane::rows_form(), ik2::lane::x3_fast(M.L[0].x3.k2[0]) ? "" : ", the scalar EXL3 form", maxd);
    for (void* q : {(void*) xd, (void*) hd, (void*) yd, (void*) sgd, (void*) clsd, (void*) tb}) CU(cudaFree(q));
}
#endif
bool lane_init(Model& M, const std::string& want, int threads) {
    const Config& c = M.c;
    const int C = c.C, F = c.F, K = c.K;
    if (!lane_formats(M)) return false;
    lane_rows_pick();
    g_offs.fmt = lane_classes(M);
    std::vector<ik2::lane::LayerW> lw(c.n_layer);
    for (int l = 0; l < c.n_layer; ++l) {
        const Layer& Ly = M.L[l];
        lw[l] = {Ly.host[0], Ly.slot_bytes, Ly.eb[0], Ly.eb[0] + Ly.eb[1], Ly.ty[0], Ly.ty[2], g_offs.fmt[l]};
#ifdef IK2_EXL3
        if (Ly.ty[0] == kEXL3) {   // (ik2_exact_x3.h's sums on the lane)
            lw[l].x3 = true;
            for (int r = 0; r < 3; ++r)
                lw[l].x3_suh[r] = Ly.x3.suh[r], lw[l].x3_svh[r] = Ly.x3.svh[r], lw[l].x3_tr[r] = Ly.x3.trellis[r],
                lw[l].x3_k2[r] = Ly.x3.k2[r];
        }
#endif
    }
    g_offs.cost = dalloc<k::LaneCost>(1);
    g_offs.ls = dalloc<k::LaneState>(1);
    g_offs.cls = dalloc<int>(k::kOffMaxK);
    g_offs.hx = dalloc<float>((size_t) k::kOffMaxK * F);
    CU(cudaMemsetAsync(g_offs.ls, 0, sizeof(k::LaneState), g_s));
    const size_t jb = k::kLaneJobX + (size_t) C * 4, db = k::kLaneDoneY + (size_t) k::kOffMaxK * C * 4;
#ifdef MAYA_USE_HIP   // (AMD: the GPU and the lane spin on these words - fine-grained memory, never in the GPU's L2)
    const unsigned door = cudaHostAllocMapped | cudaHostAllocPortable | hipHostMallocCoherent;
#else
    const unsigned door = cudaHostAllocMapped | cudaHostAllocPortable;
#endif
    CU(cudaHostAlloc(&g_offs.job_h, jb, door));
    CU(cudaHostAlloc(&g_offs.done_h, db, door));
    std::memset(g_offs.job_h, 0, jb);
    std::memset(g_offs.done_h, 0, db);
    CU(cudaHostGetDevicePointer((void**) &g_offs.job_d, g_offs.job_h, 0));
    CU(cudaHostGetDevicePointer((void**) &g_offs.done_d, g_offs.done_h, 0));
    g_offs.lane = std::make_unique<ik2::lane::Server>(threads, C, F, c.gate_cap, c.up_cap, lw, g_offs.job_h, g_offs.done_h);
#ifdef IK2_EXL3
    if (const char* xc = getenv("IK2_X3_CHECK"); xc && std::atoi(xc) && M.L[0].ty[0] == kEXL3) x3_lane_check(M);
#endif
    std::vector<float> xr(C);
    for (int i = 0; i < C; ++i) xr[i] = std::sin(0.37f * i) * 0.8f;
    // (the timings' experts: the i-th of a layer's in host memory - the tier's are not there when only the rest is
    //  pinned; n_host: how many)
    auto n_host = [&](int l) {
        const auto& np = M.L[l].nopin;
        return np.empty() ? c.E : (int) std::count(np.begin(), np.end(), (uint8_t) 0);
    };
    auto host_ex = [&](int l, int i) {
        const auto& np = M.L[l].nopin;
        if (np.empty()) return i % c.E;
        int k = i % std::max(1, n_host(l));
        for (int e = 0; e < c.E; ++e)
            if (!np[e] && k-- == 0) return e;
        return 0;
    };
    // The per-PC calibration (IK2_CALIB: its file, default ~/.maya/ik2-offload-calib.txt; 0: measured every start,
    // not kept): the lane's size and the split's figures measured once for this GPU, CPU and layer formats, kept
    // under that key and read back on the next start (the decode re-times the lane as it goes either way).
    const std::string cal_path = lane_calib_path(), key = lane_calib_key(M, threads);
    k::LaneCost cal{};
    int cal_thr = 0;
    const bool have = lane_calib_read(cal_path, key, cal, cal_thr);
    if (have) g_offs.lane->set_threads(cal_thr - 1);
    if (threads < 0 && !have) {   // the lane's size: counts below the CPU's cores timed on experts read from memory, the
                         // fastest kept (a smaller one within 5%) - a lane as wide as the CPU loses on a busy PC
        const int phys = (int) maya::kernels::cpu::physical_cores(false).size();
        std::vector<int> cand;
        // (and the logical CPUs but two where there are more: on a small desktop CPU the second thread a core still
        //  adds - Uranus' 6 cores: 29 GB/s on 6 threads, 44 on 12)
        //  - the CPUs this process may run on: under an affinity mask the whole PC's count made a lane far wider than
        //  its CPUs a candidate, and now and then the idle timing kept it)
        const int logi = ik2::lane::logical_cpus();
        for (int n : {phys / 4, phys / 2, (3 * phys) / 4, phys - 2, logi > phys + 2 ? logi - 2 : 0})
            if (n >= 1 && (cand.empty() || n > cand.back())) cand.push_back(n);
        std::vector<int> l4;   // (the timing's layers: one format - the most common one, NVFP4 in Mini's file)
        for (int l = 0; l < c.n_layer; ++l)
            if (g_offs.fmt[l] == g_offs.fmt[c.n_layer / 2] && n_host(l) >= 24) l4.push_back(l);
        if (l4.empty()) l4.push_back(c.n_layer / 2);
        int best_n = -1, call = 0;
        double best_us = 1e30;
        for (int n : cand) {
            g_offs.lane->set_threads(n - 1);
            std::vector<double> t;
            for (int r = 0; r < 3; ++r, ++call) {   // (8 experts a call, none of them read before: cold, as in decode)
                int ex[8];
                const int l = l4[(size_t) (call * 5) % l4.size()];
                for (int i = 0; i < 8; ++i) ex[i] = host_ex(l, call * 8 + i);
                t.push_back(lane_time_experts(l, ex, 8, xr.data(), 1));
            }
            std::sort(t.begin(), t.end());
            if (t[1] < best_us * 0.95) best_us = t[1], best_n = n;
        }
        g_offs.lane->set_threads(best_n - 1);
    }
    // the split's figures: the fastest of a few runs each (an idle start: the decode re-times the lane as it goes)
    k::LaneCost cs = have ? cal : k::LaneCost{};
    if (!have) cs.lat = 30.0f;
    int lay[2] = {-1, -1};
    for (int l = 0; l < c.n_layer; ++l)
        if (lay[g_offs.fmt[l]] < 0 || n_host(l) > n_host(lay[g_offs.fmt[l]])) lay[g_offs.fmt[l]] = l;
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    const uint8_t** tb = dalloc<const uint8_t*>(k::kOffMaxK);
    float* sgd = dalloc<float>(k::kOffMaxK);
    float* xd = dalloc<float>(C);
    float* yd = dalloc<float>((size_t) k::kOffMaxK * C);
    {
        std::vector<float> ones(k::kOffMaxK, 1.0f);
        CU(cudaMemcpyAsync(sgd, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(xd, xr.data(), (size_t) C * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemsetAsync(g_offs.cls, 0, k::kOffMaxK * 4, g_s));
        CU(cudaStreamSynchronize(g_s));
    }
    for (int f = 0; f < 2 && !have; ++f) {
        const int l = lay[f];
        if (l < 0) continue;
        const Layer& Ly = M.L[l];
        int ex[8];
        for (int i = 0; i < 8; ++i) ex[i] = host_ex(l, i * 37 + 5);
        cs.cpu[f] = (float) lane_time_experts(l, ex, 4, xr.data(), 3);
        // the bus: 8 experts into staging, the copy kernel the decode uses
        const auto& st = g_offs.stage[g_offs.pool[l]];
        k::OffFetch fh{};
        fh.n = std::min(8, st.n);
        std::vector<const uint8_t*> slots(fh.n);
        for (int i = 0; i < fh.n; ++i) {
            fh.src[i] = g_offs.tab ? g_offs.htab_h[(size_t) l * c.E + ex[i]] : g_offs.host[l] + (size_t) ex[i] * Ly.slot_bytes;
            fh.dst[i] = st.data + (size_t) i * st.sb;
            slots[i] = fh.dst[i];
        }
        CU(cudaMemcpyAsync(g_offs.fl, &fh, sizeof fh, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(tb, slots.data(), slots.size() * sizeof(void*), cudaMemcpyHostToDevice, g_s));
        float best_f = 1e30f, best_g = 1e30f;
        for (int r = 0; r < 3; ++r) {
            float ms = 0;
            CU(cudaEventRecord(e0, g_s));
            k::off_fetch_copy(g_offs.fl, Ly.slot_bytes, g_offs.blocks, g_s);
            CU(cudaEventRecord(e1, g_s));
            CU(cudaEventSynchronize(e1));
            CU(cudaEventElapsedTime(&ms, e0, e1));
            best_f = std::min(best_f, ms * 1e3f / fh.n);
            CU(cudaEventRecord(e0, g_s));
            off_gu_x(Ly, c, tb, g_offs.cls, fh.n, xd, sgd, sgd, g_offs.hx, g_s);
            off_dn_x(Ly, c, tb, g_offs.cls, fh.n, g_offs.hx, yd, g_s);
            CU(cudaEventRecord(e1, g_s));
            CU(cudaEventSynchronize(e1));
            CU(cudaEventElapsedTime(&ms, e0, e1));
            best_g = std::min(best_g, ms * 1e3f / fh.n);
        }
        cs.fetch[f] = best_f, cs.gpu[f] = best_g;
        CU(cudaMemsetAsync(st.tag, 0xff, (size_t) st.n * 4, g_s));   // (the slots used: free again)
    }
    for (int f = 0; f < 2; ++f)   // (a format with no layer: the other's figures)
        if (lay[f] < 0) cs.cpu[f] = cs.cpu[1 - f], cs.fetch[f] = cs.fetch[1 - f], cs.gpu[f] = cs.gpu[1 - f];
    if (!have && !cal_path.empty() && cal_path != "0") {   // (kept for the next start)
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(cal_path).parent_path(), ec);
        if (std::ofstream out(cal_path, std::ios::app); out)
            out << key << ' ' << g_offs.lane->threads() << ' ' << cs.cpu[0] << ' ' << cs.cpu[1] << ' ' << cs.fetch[0]
                << ' ' << cs.fetch[1] << ' ' << cs.gpu[0] << ' ' << cs.gpu[1] << ' ' << cs.lat << '\n';
    }
    cs.force = want == "fetch" ? 1 : want == "cpu" ? 2 : 0;
    g_offs.cost_h = cs;
    CU(cudaMemcpyAsync(g_offs.cost, &g_offs.cost_h, sizeof cs, cudaMemcpyHostToDevice, g_s));
    CU(cudaStreamSynchronize(g_s));
    cudaFree(tb), cudaFree(sgd), cudaFree(xd), cudaFree(yd);
    cudaEventDestroy(e0), cudaEventDestroy(e1);
    if (threads < 0) {   // (the engine's own size: tried in decode unless a start before this one kept one)
        long long nh = 0;
        for (int l = 0; l < c.n_layer; ++l) nh += n_host(l);
        lane_tune_setup(cal_path, key, (int) (100 * nh / std::max(1LL, (long long) c.n_layer * c.E)));
    } else {
        g_lt = LaneTune{};
    }
    std::printf("lane parity: the CPU lane on %d threads (%s rows); an expert %.0f / %.0f us on the CPU, %.0f / %.0f us "
                "over the bus, %.0f / %.0f us on the GPU (%s)%s\n",
                g_offs.lane->active(), ik2::lane::rows_form(), cs.cpu[0], cs.cpu[1], cs.fetch[0], cs.fetch[1],
                cs.gpu[0], cs.gpu[1],
                M.L[0].ty[0] == k::kNVFP4 || M.L[0].ty[0] == k::kQ8_0 ? "NVFP4 / Q8_0" : "the main down type / others",
                cs.force == 1 ? "; every miss fetched (IK2_LANE=fetch)"
                                      : cs.force == 2 ? "; every miss on the CPU (IK2_LANE=cpu)" : "");
    return true;
}

// one token through the resident path: its logits appended to logits_out (kLogits) or its argmax (kArgmax)
void fast_token(Model& M, int tok, int pos, OutMode out_mode, std::vector<float>& logits_out,
                std::vector<int>* argmax_out) {
    const Config& c = M.c;
    Work& W = dev_work(0);
    lend_check(M, pos + 1, true);
    wl_token(M);
    if (g_off) off_tables(M);
    if (g_lane) {   // (the lane re-timed as it runs: its figure sent when it moved by more than a tenth - a busy PC)
        if (g_lt.on) lane_tune_token(out_mode != OutMode::kNone);
        bool moved = false;
        for (int f = 0; f < 2; ++f) {
            const double us = g_offs.lane->us_expert(f);
            if (us > 0 && std::fabs(us - g_offs.cost_h.cpu[f]) > 0.1 * g_offs.cost_h.cpu[f])
                g_offs.cost_h.cpu[f] = (float) us, moved = true;
        }
        if (moved) CU(cudaMemcpyAsync(g_offs.cost, &g_offs.cost_h, sizeof(k::LaneCost), cudaMemcpyHostToDevice, g_s));
    }
    const size_t rb = embd_row_bytes(M.embd_type, c.C);
    embd_decode(M.embd_type, M.embd + (size_t) tok * rb, c.C, W.emb_h);
    W.pos_h[0] = pos;
    kv_swing(M, false, pos);
    if (g_graph && (g_fgraph_slot != g_slot_cur || g_fgraph_abl != abl::cur())) {   // (--parallel: the graphs hold a
        for (auto& G : g_fgraph)                                  //  conversation's state pointers; --ablate: its launches)
            if (G.exec) cudaGraphExecDestroy(G.exec), cudaGraphDestroy(G.graph), G.exec = nullptr, G.graph = nullptr;
        g_fgraph_slot = g_slot_cur, g_fgraph_abl = abl::cur();
    }
    if (!g_graph || g_kv_streaming) {   // (streamed visits: the copies follow the position - launched as they go)
        fast_token_launches(M, W, out_mode);
    } else {
        FastGraph& G = g_fgraph[(int) out_mode];
        if (!G.exec && !g_graph_full) {   // the first token of this kind: its launches recorded
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeThreadLocal));
            fast_token_launches(M, W, out_mode);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            graph_exec(G);
        }
        if (G.exec) CU(cudaGraphLaunch(G.exec, g_s));
        else fast_token_launches(M, W, out_mode);
    }
#if !defined(MAYA_GPU_PORTABLE)
    if (g_lane && g_lane_wait) {
        // (lane parity: the token's end waited for in pauses between looks at the stream - the driver's own wait
        //  spins without them, and the lane's thread on the same core's other logical CPU lost about a quarter of
        //  its speed to it for the whole token)
        bool waited = false;
        for (;;) {
            const cudaError_t e = cudaStreamQuery(g_s);
            if (e == cudaSuccess) break;
            if (e != cudaErrorNotReady) CU(e);
            waited = true;
            ik2::lane::relax();
        }
        if (waited) (void) cudaGetLastError();   // (not ready is no error to keep)
    }
#endif
    CU(cudaStreamSynchronize(g_s));
    two_mail_check();
    if (out_mode == OutMode::kArgmax) {
        argmax_out->assign(1, W.argmax_h[0]);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), W.logits_h, W.logits_h + c.n_vocab);
    } else if (out_mode == OutMode::kCand) {
        if (W.cand_h[0] <= kCandCap) {
            g_cand.n = W.cand_h[0], g_cand.idx = W.cand_h + 2, g_cand.val = (const float*) (W.cand_h + 2 + kCandCap);
        } else {   // (more than the buffer holds - logits flat past belief: the logits themselves, this once)
            CU(cudaMemcpy(W.logits_h, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost));
            logits_out.insert(logits_out.end(), W.logits_h, W.logits_h + c.n_vocab);
            g_cand.n = -1;
        }
    }
}


// ---- the block path: the T tokens (2 .. 8) of a speculative step's verify window through the resident path in one
// go - fast_token_launches for several tokens: every position read from the device, the experts grouped on the
// device (an expert's blocks read once for the tokens that picked it), the attention a key's rows read once for the
// window's queries, the convs' histories and inputs kept for a rollback - and its launches replayed as one CUDA graph
// a window size.  The dense products are the tensor cores' (q8_tile, the prompt path's arithmetic).
constexpr int kBlockMax = 8;
struct BlockBufs {
    bool ready = false;
    float* emb_h = nullptr;      // pinned [kBlockMax][C]: the window's embedding rows
    int* pos_h = nullptr;        // pinned [kBlockMax]: its positions
    float* logits_h = nullptr;   // pinned [kBlockMax][n_vocab] (kLogits)
    const uint8_t** blob = nullptr;   // group_route's arrays, device
    int *n = nullptr, *tok = nullptr, *row = nullptr, *inv = nullptr;
    float *sg = nullptr, *su = nullptr, *wt = nullptr;
    float* lp_msg = nullptr;     // a pass's messages, [n_core][4][kBlockMax][C]
    k::ConvRec* recs = nullptr;  // every visit's four convs (rollback_block)
    int n_recs = 0;
    int *cand_d = nullptr, *cand_h = nullptr;   // kCand: each row's k::cand_topk out, [kBlockMax][2 + 2 kCandCap]
};
BlockBufs g_blk;
FastGraph g_bgraph[kBlockMax + 1][4];   // by window size and OutMode

// A verify window's experts through the one-token kernels, a pick at a time (IK2_WIN_PICKS, on where it applies:
// NVIDIA, IQ2_XXS / IQ2_XS gate and up, an IQ down - Inkling 2 Small): those kernels' rows are the window kernels' to
// the bit (tests: test_window_exact), and on the IQ formats they run ~2x the window's row dots (those are bound by
// the arithmetic, not by the weights a group reads once).  Each GPU's two sets of pick arrays (its whole groups, its
// part groups) from block_init - a window's graph cannot allocate.
struct WinPicks {
    const uint8_t** pb[2] = {nullptr, nullptr};
    int* pt[2] = {nullptr, nullptr};
};
WinPicks g_wpk[kMaxPeers + 1];   // [0] GPU 0, [p + 1] peer p
bool win_by_picks(const Layer& Ly) {
#if defined(MAYA_GPU_PORTABLE)
    (void) Ly;
    return false;
#else
    static const bool on = !(getenv("IK2_WIN_PICKS") && !std::atoi(getenv("IK2_WIN_PICKS")));
    auto iq2 = [](int t) { return t == k::kIQ2_XXS || t == k::kIQ2_XS; };
    return on && Ly.ty[0] == Ly.ty[1] && iq2(Ly.ty[0]) && (iq2(Ly.ty[2]) || Ly.ty[2] == k::kIQ1_S || Ly.ty[2] == k::kIQ1_M);
#endif
}
// a window's groups' experts (blob / n / tok / row [S][GM], x [T][C]): h [S][F] and y [S][Cy] (Cy rows of down at
// off_down; F rows of gate | up at blob, up at eb0) - on device d's pick arrays set (set 0 whole, 1 parts)
void win_experts(const Layer& Ly, const Config& c, int d, int set, const uint8_t** blob, const int* n, const int* tok,
                 const int* row, int S, size_t eb0, int F, const float* x, const float* sg, const float* su,
                 uint16_t* h16, size_t off_down, const uint16_t* hin, int Cy, float* y32, cudaStream_t s, bool gu,
                 bool down) {
    if (win_by_picks(Ly) && g_wpk[d].pb[set]) {
        const uint8_t** pb = g_wpk[d].pb[set];
        int* pt = g_wpk[d].pt[set];
        if (gu) {
            k::group_picks(blob, n, tok, row, k::kGroupMax, S, pb, pt, s);
            k::experts_gate_up_swiglu(pb, pt, S, Ly.ty[0], Ly.ty[1], eb0, x, c.C, F, sg, su, c.gate_cap, c.up_cap, h16, s);
        }
        if (down) {
            if (!gu) k::group_picks(blob, n, tok, row, k::kGroupMax, S, pb, pt, s);
            k::experts_down(pb, S, Ly.ty[2], off_down, hin, Cy, c.F, y32, s);
        }
        return;
    }
    if (gu)
        k::experts_gate_up_swiglu_mem(blob, n, tok, row, S, Ly.ty[0], Ly.ty[1], eb0, x, c.C, F, sg, su, c.gate_cap,
                                      c.up_cap, h16, s);
    if (down) k::experts_down_mem(blob, n, row, S, Ly.ty[2], off_down, hin, Cy, c.F, y32, s);
}

void block_init(Model& M) {
    if (g_blk.ready) return;
    const Config& c = M.c;
    const int C = c.C, KD = c.KV * c.D, S = kBlockMax * c.K;
    CU(cudaHostAlloc(&g_blk.emb_h, (size_t) kBlockMax * C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.pos_h, (size_t) kBlockMax * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.logits_h, (size_t) kBlockMax * c.n_vocab * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.cand_h, (size_t) kBlockMax * (2 + 2 * kCandCap) * 4, cudaHostAllocPortable));
    g_blk.cand_d = dalloc<int>((size_t) kBlockMax * (2 + 2 * kCandCap));
    g_blk.blob = dalloc<const uint8_t*>(S);
    g_blk.n = dalloc<int>(S), g_blk.inv = dalloc<int>(S);
    g_blk.tok = dalloc<int>((size_t) S * k::kGroupMax), g_blk.row = dalloc<int>((size_t) S * k::kGroupMax);
    g_blk.sg = dalloc<float>(S), g_blk.su = dalloc<float>(S), g_blk.wt = dalloc<float>(S);
    if (c.n_pass > 1) g_blk.lp_msg = dalloc<float>((size_t) (c.core1 - c.core0) * 4 * kBlockMax * C);
    std::vector<k::ConvRec> recs;
    for (auto& Vi : M.V) {
        float* hist[4] = {Vi.h_k, Vi.h_v, Vi.h_attn, Vi.h_mlp};
        const int cc[4] = {KD, KD, C, C};
        for (int i = 0; i < 4; ++i) {
            if (!Vi.rec_old[i] || !Vi.rec_x[i]) die("the block path: the convs' records are not allocated");
            recs.push_back({Vi.rec_old[i], Vi.rec_x[i], hist[i], cc[i]});
        }
    }
    g_blk.n_recs = (int) recs.size();
    g_blk.recs = dalloc<k::ConvRec>(recs.size());
    CU(cudaMemcpy(g_blk.recs, recs.data(), recs.size() * sizeof(k::ConvRec), cudaMemcpyHostToDevice));
    bool picks = false;   // (win_experts' pick arrays: where a layer's experts take the one-token kernels)
    for (const Layer& Ly : M.L) picks = picks || win_by_picks(Ly);
    for (int d = 0; picks && d <= (g_two.on ? g_n_peer : 0); ++d) {
        CU(cudaSetDevice(d ? g_peer[d - 1].dev : 0));
        for (int i = 0; i < 2; ++i) g_wpk[d].pb[i] = dalloc<const uint8_t*>(S), g_wpk[d].pt[i] = dalloc<int>(S);
    }
    CU(cudaSetDevice(0));
    g_blk.ready = true;
}

// rows [r0, r0 + n) of a planar Q8_0 matrix times x16 [T][K] (FP16): y [T][ldy] (the tensor cores, q8_tile)
void tile_rows(const Mat& m, int r0, int n, const uint16_t* x16, int T, float* y, int ldy) {
    if (m.nseg) {
        for_segs(m, r0, n, [&](const Mat& part, int r) { tile_rows(part, 0, part.N, x16, T, y + r, ldy); });
        return;
    }
    if (!m.q8) die("the block path: a dense matrix that is not planar Q8_0");
    k::q8_tile(m.q8 + (size_t) r0 * m.K, m.q8d + (size_t) r0 * (m.K >> 5), n, m.K, x16, T, y, ldy, g_s);
}
// The exact window (g_block_exact, the default; IK2_BLOCK_EXACT=0: the tensor cores' tiles and the window's own
// attention - a few 1e-5 off the one-token path, so that drafting changes greedy answers): every token's values the
// one-token path's to the bit - its products with mv1's sums (the weights read once), its attention through the
// token's own kernels, its experts' rows with the token kernels' sums (an expert read once for its tokens).
bool g_block_exact = true;
// (IK2_BLOCK_FUSE=0: the window's small kernels a launch each - k's and v's convs and the looped inputs' three norms
//  share launches otherwise: 96 launches of ~3.5 us less a window)
const bool g_blk_fuse = !(getenv("IK2_BLOCK_FUSE") && !std::atoi(getenv("IK2_BLOCK_FUSE")));
// rows [r0, r0 + n) of a dense matrix times x [T][K] (F32, rows x_ld apart): y [T][ldy], each token's mv1's
void exact_rows(const Mat& m, int r0, int n, const float* x, int x_ld, int T, float* y, int ldy) {
    if (m.nseg) {
        for_segs(m, r0, n, [&](const Mat& part, int r) { exact_rows(part, 0, part.N, x, x_ld, T, y + r, ldy); });
        return;
    }
    if (m.q8) {
        k::mv_q8p_cols(m.q8 + (size_t) r0 * m.K, m.q8d + (size_t) r0 * (m.K >> 5), n, m.K, x, x_ld, T, y, ldy, g_s);
        return;
    }
#ifdef IK2_EXL3
    if (!m.x3.empty()) {   // (segmented: x3_mv over the window's tokens - the one-token path's bits)
        const Mat part = mat_rows(m, r0, n);
        x3_mv(part, x, (size_t) x_ld, T, y, (size_t) ldy);
        return;
    }
#endif
    if (m.f16) {   // (FP16: mv1 a token at a time - the one-token path's bits)
        const Mat part = mat_rows(m, r0, n);
        for (int t = 0; t < T; ++t) mv1(part, x + (size_t) t * x_ld, y + (size_t) t * ldy);
        return;
    }
    const Mat part = mat_rows(m, r0, n);   // (not planar Q8_0: mv1's row dots for each token, its blocks read once;
                                           //  IK2_BLOCK_ROWS=0: mv1 a token at a time)
    static const bool rows = !(getenv("IK2_BLOCK_ROWS") && !std::atoi(getenv("IK2_BLOCK_ROWS")));
    if (rows && T > 1) {
        k::mv_blocks_rows(part.type, part.raw, part.N, part.K, x, x_ld, T, y, ldy, g_s);
        return;
    }
    for (int t = 0; t < T; ++t) mv1(part, x + (size_t) t * x_ld, y + (size_t) t * ldy);
}

// Several exact_rows products of a window's tokens - their own inputs - in as few launches as their EXL3 segments
// allow (ik2::exl3::mv's jobs; each product's group: its jobs' input split the one a call of its own gives, so the
// same bits).  A sliding layer's q, k, v and r | gate with their three inputs were four launches (their ramp and
// tail each); a product that is not EXL3, or a segmented one, goes through exact_rows.
struct RowsJob {
    const Mat* m;
    int r0, n;
    const float* x;
    int x_ld;
    float* y;
    int ldy;
};
void exact_rows_multi(const RowsJob* rj, int nr, int T) {
#ifdef IK2_EXL3
    static const bool on = !(getenv("IK2_MV_MULTI") && !std::atoi(getenv("IK2_MV_MULTI")));
    ik2::exl3::MvJob jobs[ik2::exl3::kMaxMvJobs];
    std::vector<Mat> parts;   // (the jobs' matrices: alive until their call)
    parts.reserve((size_t) nr);
    int nj = 0;
    auto flush = [&] {
        if (nj && !ik2::exl3::mv(jobs, nj, g_s)) die("exl3 mv: a product failed");
        nj = 0;
    };
    for (int i = 0; i < nr; ++i) {
        const RowsJob& r = rj[i];
        if (!on || r.m->nseg || r.m->q8 || r.m->x3.empty() || T > ik2::exl3::kMaxMvCols) {
            exact_rows(*r.m, r.r0, r.n, r.x, r.x_ld, T, r.y, r.ldy);
            continue;
        }
        parts.push_back(mat_rows(*r.m, r.r0, r.n));
        const Mat& part = parts.back();
        int ne = 0;
        for (const auto& sg : part.x3) ne += !sg.f16;
        if (ne > ik2::exl3::kMaxMvJobs) {   // (x3_mv's own calls then)
            x3_mv(part, r.x, (size_t) r.x_ld, T, r.y, (size_t) r.ldy);
            continue;
        }
        if (nj + ne > ik2::exl3::kMaxMvJobs) flush();
        for (const auto& sg : part.x3) {
            if (sg.f16) {
                for (int t = 0; t < T; ++t)
                    k::mv_f16(sg.f16, sg.n, part.K, r.x + (size_t) t * r.x_ld, r.y + (size_t) t * r.ldy + sg.r0, g_s);
                continue;
            }
            ik2::exl3::MvJob& j = jobs[nj++];
            j = ik2::exl3::MvJob{};
            j.m = &sg.m, j.xf = r.x, j.y = r.y + sg.r0, j.ncol = T, j.xf_cs = (size_t) r.x_ld, j.y_cs = (size_t) r.ldy;
            j.group = i + 1;
        }
    }
    flush();
#else
    for (int i = 0; i < nr; ++i) exact_rows(*rj[i].m, rj[i].r0, rj[i].n, rj[i].x, rj[i].x_ld, T, rj[i].y, rj[i].ldy);
#endif
}

// Two GPUs, a verify window: GPU 1's share of its MoE as two_send / two_take do a token's - the window's x and its
// picks (GPU 0's route_rows) over, grouped there against GPU 1's table (a group it does not hold: a null block, left
// alone), run with the window's kernels GPU 0 uses, its rows back in place of the groups GPU 0's table marks
// k::kHeldElsewhere.  Every member's row is the window kernels' - the token path's to the bit - wherever its expert
// sits: drafting on two GPUs gives plain decoding's answers there.
static_assert(kTwoWin == kBlockMax, "the two-GPU window's buffers");
static void two_run_win_experts(const Layer& Ly, const Config& c, TwoGpu& G, int T, int S, bool tc) {
#ifdef IK2_EXL3
    if (Ly.ty[0] == kEXL3) {   // (an EXL3 pack: GPU 0's window kernels over the groups this GPU holds)
        unsigned long long* gptr = G.x3grp;
        int* gstart = (int*) (G.x3grp + 64);
        int* gent = gstart + 65;
        int* ng = gent + 64;
        exl3_groups_kernel<<<1, 32, 0, G.s>>>(G.wblob, G.wn, G.wrow, S, k::kGroupMax, gptr, gstart, gent, ng);
        ik2::exl3::WinArgs a;
        a.grp_ptr = gptr, a.grp_start = gstart, a.grp_ent = gent, a.n_groups = ng;
        a.x = G.wx, a.x_stride = c.C;
        a.h = G.x3h, a.part = G.y32;
        a.lay = Ly.x3;
        a.T = T, a.k = c.K, a.ept = c.K, a.n_embd = c.C, a.n_ff = c.F;
        a.gcap = c.gate_cap, a.ucap = c.up_cap;
        if (!ik2::exl3::win_experts(a, G.s)) die("EXL3 experts: a window the kernels do not take (GPU " + std::to_string(G.dev) + ")");
        return;
    }
#endif
    if (!tc && win_by_picks(Ly)) {   // (the one-token kernels a pick at a time: the same rows)
        win_experts(Ly, c, (int) (&G - g_peer) + 1, 0, G.wblob, G.wn, G.wtok, G.wrow, S, Ly.eb[0], c.F, G.wx, G.sg, G.su,
                    G.h16, Ly.eb[0] + Ly.eb[1], G.h16, c.C, G.y32, G.s, true, true);
        return;
    }
    if (tc) {
        k::f16_limbs_rows(G.wx, T, c.C, G.wlimbs, G.s);
        k::experts_block_gu(G.wblob, G.wn, G.wtok, G.wrow, S, T, Ly.eb[0], c.C, c.F, G.wlimbs, G.sg, G.su, c.gate_cap,
                            c.up_cap, G.h16, G.s);
        k::experts_block_down(G.wblob, G.wn, G.wrow, S, Ly.eb[0] + Ly.eb[1], c.C, c.F, G.h16, G.y32, G.s);
    } else {
        k::experts_gate_up_swiglu_mem(G.wblob, G.wn, G.wtok, G.wrow, S, Ly.ty[0], Ly.ty[1], Ly.eb[0], G.wx, c.C, c.F,
                                      G.sg, G.su, c.gate_cap, c.up_cap, G.h16, G.s);
        k::experts_down_mem(G.wblob, G.wn, G.wrow, S, Ly.ty[2], Ly.eb[0] + Ly.eb[1], G.h16, c.C, c.F, G.y32, G.s);
    }
}
void two_send_win(const Model& M, int l, Work& W, int T, bool tc, TwoGpu& G) {
    const Config& c = M.c;
    const Layer& Ly = M.L[l];
    const int C = c.C, S = T * c.K;
    std::string err;
    CU(cudaEventRecord(G.ev_x, g_s));
    CU(cudaSetDevice(G.dev));
    CU(cudaStreamWaitEvent(G.s, G.ev_x, 0));
    if (G.link.all_peer) {
        CU(cudaMemcpyAsync(G.wx, W.xq, (size_t) T * C * 4, cudaMemcpyDeviceToDevice, G.s));
        CU(cudaMemcpyAsync(G.wroute, W.route_d, (size_t) 2 * S * 4, cudaMemcpyDeviceToDevice, G.s));
    } else if (!G.link.copy(0, g_s, W.xq, 1, G.s, G.wx, (size_t) T * C * 4, G.s, err) ||
               !G.link.copy(0, g_s, W.route_d, 1, G.s, G.wroute, (size_t) 2 * S * 4, G.s, err)) {
        die(err);
    }
    k::group_route(G.wroute, (const float*) (G.wroute + S), S, c.K, G.tab[l], G.sc[0][l], G.sc[1][l], G.sc[2][l], G.wblob,
                   G.wn, G.wtok, G.wrow, G.sg, G.su, G.wt, G.inv, G.s);
    two_run_win_experts(Ly, c, G, T, S, tc);
    CU(cudaEventRecord(G.ev_y, G.s));
#if defined(_WIN32)
    if (!g_graph) (void) cudaStreamQuery(G.s);   // (Windows + AMD start queued work only at a host wait)
#endif
    CU(cudaSetDevice(0));
}
void two_take_win(const Model& M, Work& W, int T, int l, int p) {
    const Config& c = M.c;
    TwoGpu& G = g_peer[p];
    const int S = T * c.K;
    std::string err;
    CU(cudaStreamWaitEvent(g_s, G.ev_y, 0));
    if (G.link.all_peer) CU(cudaMemcpyAsync(G.y_in, G.y32, (size_t) S * c.C * 4, cudaMemcpyDeviceToDevice, g_s));
    else if (!G.link.copy(1, G.s, G.y32, 0, g_s, G.y_in, (size_t) S * c.C * 4, g_s, err)) die(err);
    CU(cudaSetDevice(0));
    k::two_take_rows_g(g_blk.blob, g_blk.n, g_blk.row, G.y_in, S, c.C, W.y32, g_s, held_by(c, l, W.route_d, p));
}

// IK2_PART_WIN (with IK2_PART; not with the look-ahead): a verify window's misses in parts on every GPU as a token's -
// each group of an expert in host memory copied once for the window, a part of its rows by every GPU over its own
// link, each GPU's gate_up of its part's rows for every member, the parts of h to every GPU, each its down rows, GPU 0
// takes the parts into each member's row.  The window's kernels on the same bytes, a row's sum the whole expert's:
// the rows the token path makes (drafting on = drafting off).
inline bool part_win() { return g_mpart.on && g_mpart.win && !g_ahead.on; }
// a GPU's first step (d: 0 GPU 0, p + 1 peer p; s its stream, the device current): its part groups planned (blob:
// its group_route's against its token table - kFetchHere marks the experts in parts), their copies on G.cs
void part_win_plan(const Model& M, int l, int d, PartGpu& G, cudaStream_t s, const uint8_t** blob, const int* n,
                   const int* row, const int* top, int S) {
    const Config& c = M.c;
    const Layer& Ly = M.L[l];
    const PartState::Lay& P = g_mpart.lay[l];
    const int q = g_offs.pool[l];
    k::off_part_plan_win(blob, n, row, k::kGroupMax, top, S, c.n_layer * c.E + l * c.E, g_offs.host[l],
                         g_offs.tab ? 0 : Ly.slot_bytes, G.st[q], G.flw, kPartWinFl, G.cnt, kFetchHere, G.pwblob,
                         P.bytes, g_mpart.wcap[q], d ? nullptr : g_offs.stage[q].tag, s);
    CU(cudaEventRecord(G.ev_pl, s));
    CU(cudaStreamWaitEvent(G.cs, G.ev_pl, 0));
    k::off_fetch_copy_part(G.flw, P.part[d], g_mpart.blocks, G.cs, kPartWinFl);
    CU(cudaEventRecord(G.ev_cp, G.cs));
}
// ... its part of h for every member of its part groups, once the copies are in (ev_h)
void part_win_gu(const Model& M, int l, int d, PartGpu& G, cudaStream_t s, const int* n, const int* tok, const int* row,
                 int S, const float* x, const float* sg, const float* su) {
    const Config& c = M.c;
    const Layer& Ly = M.L[l];
    CU(cudaStreamWaitEvent(s, G.ev_cp, 0));
    win_experts(Ly, c, d, 1, G.pwblob, n, tok, row, S, g_mpart.lay[l].eb0, g_mpart.Fd, x, sg, su, G.hpart, 0, nullptr,
                0, nullptr, s, true, false);
    CU(cudaEventRecord(G.ev_h, s));
}
// ... its second step: every GPU's part of h in, its down rows of the part groups' members
void part_win_down(const Model& M, int l, int d, PartGpu& G, cudaStream_t s, const int* n, const int* row, int S) {
    const Config& c = M.c;
    const Layer& Ly = M.L[l];
    k::OffPtrs src{};
    for (int j = 0; j < g_mpart.nf; ++j) {
        const PartGpu& O = j ? g_mpart.peer[j - 1] : g_mpart.g0;
        if (j != d) CU(cudaStreamWaitEvent(s, O.ev_h, 0));
        src.p[j] = O.hpart;
    }
    k::part_gather_h_win(src, g_mpart.nf, S, g_mpart.Fd, c.F, G.pwblob, n, row, k::kGroupMax, G.hfull, s);
    win_experts(Ly, c, d, 1, G.pwblob, n, nullptr, row, S, 0, 0, nullptr, nullptr, nullptr, nullptr,
                g_mpart.lay[l].off_down, G.hfull, g_mpart.Cd, G.ypart, s, false, true);
}
// peer p's share of the window: x and the picks over (peer copies: part_setup's condition), grouped against its token
// table, its part groups planned and copied, its own experts' groups whole, then its part of h
void two_send_win_part(const Model& M, int l, Work& W, int T, int p) {
    const Config& c = M.c;
    const Layer& Ly = M.L[l];
    TwoGpu& G = g_peer[p];
    const int C = c.C, S = T * c.K;
    CU(cudaEventRecord(G.ev_x, g_s));
    CU(cudaSetDevice(G.dev));
    CU(cudaStreamWaitEvent(G.s, G.ev_x, 0));
    CU(cudaMemcpyAsync(G.wx, W.xq, (size_t) T * C * 4, cudaMemcpyDeviceToDevice, G.s));
    CU(cudaMemcpyAsync(G.wroute, W.route_d, (size_t) 2 * S * 4, cudaMemcpyDeviceToDevice, G.s));
    k::group_route(G.wroute, (const float*) (G.wroute + S), S, c.K, G.ftab[l], G.sc[0][l], G.sc[1][l], G.sc[2][l],
                   G.wblob, G.wn, G.wtok, G.wrow, G.sg, G.su, G.wt, G.inv, G.s);
    PartGpu& P = g_mpart.peer[p];
    part_win_plan(M, l, p + 1, P, G.s, G.wblob, G.wn, G.wrow, G.wroute, S);
    two_run_win_experts(Ly, c, G, T, S, false);
    part_win_gu(M, l, p + 1, P, G.s, G.wn, G.wtok, G.wrow, S, G.wx, G.sg, G.su);
#if defined(_WIN32)
    if (!g_graph) (void) cudaStreamQuery(G.s);
#endif
    CU(cudaSetDevice(0));
}
void two_send_win_part2(const Model& M, int l, int T, int p) {
    TwoGpu& G = g_peer[p];
    CU(cudaSetDevice(G.dev));
    part_win_down(M, l, p + 1, g_mpart.peer[p], G.s, G.wn, G.wrow, T * M.c.K);
    CU(cudaEventRecord(G.ev_y, G.s));
#if defined(_WIN32)
    if (!g_graph) (void) cudaStreamQuery(G.s);
#endif
    CU(cudaSetDevice(0));
}
#if !defined(MAYA_GPU_PORTABLE)
void two_send_win_mail(const Model& M, int l, Work& W, int T, bool tc, TwoGpu& G) {
    const Config& c = M.c;
    const Layer& Ly = M.L[l];
    const int C = c.C, S = T * c.K;
    const unsigned long long v = ++G.visits;
    const unsigned n = G.n = (unsigned) v;
    const size_t off = (n % k::kMailSlots) * G.ml.slot;
    unsigned char* d0 = G.mail_d0 + off;
    unsigned char* d1 = G.mail_d1 + off;
    k::mail_send(W.xq, (const float*) W.route_d, T * C, 2 * S, (float*) (d0 + G.ml.x),
                 (const unsigned*) (d0 + G.ml.freed), n,
                 v > (unsigned long long) k::kMailSlots ? (unsigned) (v - k::kMailSlots) : 0u,
                 (unsigned*) (G.mail_d0 + G.ml.err), g_s);
    CU(cudaEventRecord(G.ev_mail, g_s));
    CU(cudaSetDevice(G.dev));
    CU(cudaStreamWaitEvent(G.s, G.ev_mail, 0));
    k::mail_recv((const float*) (d1 + G.ml.x), T * C, 2 * S, G.wx, (float*) G.wroute,
                 (unsigned*) (d1 + G.ml.freed), n, G.s);
    k::group_route(G.wroute, (const float*) (G.wroute + S), S, c.K, G.tab[l], G.sc[0][l], G.sc[1][l], G.sc[2][l], G.wblob,
                   G.wn, G.wtok, G.wrow, G.sg, G.su, G.wt, G.inv, G.s);
    two_run_win_experts(Ly, c, G, T, S, tc);
    k::mail_publish_g(G.wblob, G.wn, G.wrow, G.y32, S, C, (float*) (d1 + G.ml.rows),
                      (unsigned*) (d1 + G.ml.rows_word), n, G.s);
#if defined(_WIN32)
    (void) cudaStreamQuery(G.s);
#endif
    CU(cudaSetDevice(0));
}
void two_take_win_mail(const Model& M, Work& W, int T, int l, int p) {
    const Config& c = M.c;
    TwoGpu& G = g_peer[p];
    const int S = T * c.K;
    unsigned char* d0 = G.mail_d0 + (G.n % k::kMailSlots) * G.ml.slot;
    k::two_take_rows_mail_g(g_blk.blob, g_blk.n, g_blk.row, (const float*) (d0 + G.ml.rows),
                            (const unsigned*) (d0 + G.ml.rows_word), G.n, S, c.C, W.y32,
                            (unsigned*) (G.mail_d0 + G.ml.err), g_s, held_by(c, l, W.route_d, p));
}
#endif

// (IK2_WIN_PROF=1, a measurement: a window's parts timed apart by its width, each waited for)
static const bool g_wprof = getenv("IK2_WIN_PROF") && std::atoi(getenv("IK2_WIN_PROF"));
static double g_wp[9][6], g_wp_t0;
static long g_wp_n[9], g_wp_all;
static inline void wp_lap(int T, int i) {
    if (!g_wprof || T > 8) return;
    CU(cudaStreamSynchronize(g_s));
    const double t = now();
    if (i >= 0) g_wp[T][i] += t - g_wp_t0;
    g_wp_t0 = t;
}
void fast_block_launches(Model& M, Work& W, int T, OutMode out_mode) {
    const Config& c = M.c;
    wp_lap(T, -1);
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel, S = T * c.K;
    const size_t TC = (size_t) T * C, TCb = TC * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    CU(cudaMemcpyAsync(W.tmp, g_blk.emb_h, TCb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, T, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, g_blk.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis);
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, blk(i), TCb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, TCb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * TC;
                k::attn_res_jobs_block(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), T, C, 1e-6f,
                                       g_blk.lp_msg, g_s);
            }
        }
        if (M.V[vis].pass > 0) msg = g_blk.lp_msg + (size_t) (l - c.core0) * 4 * TC;   // [4][T][C]: q, k, v, MoE
        if (g_taps) {
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
        }
        float* x3[3] = {W.xq, W.xk, W.xv};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * TC, msg + (size_t) j * TC, Ly.lp_down[j],
                             Ly.lp_forget[j], Ly.lp_gain[j], x3[j]};
                k::loop_gates(gt, 3, T, C, c.rank, 1e-6f, W.lp_g, g_s);
                if (g_blk_fuse) k::rms_f16_jobs(x3, nw, y16, x3, 3, T, C, c.eps, g_s);   // (one launch, not three)
                else for (int j = 0; j < 3; ++j) k::rms_f16(x3[j], nw[j], T, C, c.eps, y16[j], x3[j], g_s);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y16[j] = y16[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms_f16(W.h, nw[j], T, C, c.eps, y16[j], x3[j], g_s);
            }
        }
        // the projections (the tensor cores), the k and v short convs (their histories and inputs recorded)
        float *q_p, *r_p, *gate_p;
        int q_ld, r_ld, gate_ld;
        const bool ex = g_block_exact;
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;   // q | k | v | r | gate
            const int N = m.N;
            if (ex && !sep) {
                exact_rows(m, 0, N, W.xq, C, T, W.qkv, N);
            } else if (ex && m.q8 && k::mv_q8p_cols_alts(m.K, T, k::MvAlt{W.xk, HD, KD}, k::MvAlt{W.xv, HD + KD, KD})) {
                // (q, k and v each with its input, as mv_q8p_conv's alternative inputs: one launch, not four)
                k::mv_q8p_cols(m.q8, m.q8d, N, m.K, W.xq, C, T, W.qkv, N, g_s, k::MvAlt{W.xk, HD, KD},
                               k::MvAlt{W.xv, HD + KD, KD});
            } else if (ex) {
                const RowsJob rj[4] = {{&m, 0, HD, W.xq, C, W.qkv, N}, {&m, HD, KD, W.xk, C, W.qkv + HD, N},
                                       {&m, HD + KD, KD, W.xv, C, W.qkv + HD + KD, N},
                                       {&m, HD + 2 * KD, N - HD - 2 * KD, W.xq, C, W.qkv + HD + 2 * KD, N}};
                exact_rows_multi(rj, 4, T);
            } else if (!sep) {
                tile_rows(m, 0, N, W.x16, T, W.qkv, N);
            } else {
                tile_rows(m, 0, HD, W.x16, T, W.qkv, N);
                tile_rows(m, HD, KD, W.xk16, T, W.qkv + HD, N);
                tile_rows(m, HD + KD, KD, W.xv16, T, W.qkv + HD + KD, N);
                tile_rows(m, HD + 2 * KD, N - HD - 2 * KD, W.x16, T, W.qkv + HD + 2 * KD, N);
            }
            q_p = W.qkv, r_p = W.qkv + HD + 2 * KD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            if (g_blk_fuse) {   // (k's and v's convs: one launch)
                k::conv_block2(W.qkv + HD, Ly.h_k, Ly.sc_k, nullptr, W.kconv, Ly.rec_old[0], Ly.rec_x[0],
                               W.qkv + HD + KD, Ly.h_v, Ly.sc_v, nullptr, W.vconv, Ly.rec_old[1], Ly.rec_x[1], N, 0, 0, T,
                               KD, KD, g_s);
            } else {
                k::conv_block(W.qkv + HD, N, Ly.h_k, Ly.sc_k, nullptr, 0, 0, T, KD, nullptr, 0, W.kconv, KD,
                              Ly.rec_old[0], Ly.rec_x[0], g_s);
                k::conv_block(W.qkv + HD + KD, N, Ly.h_v, Ly.sc_v, nullptr, 0, 0, T, KD, nullptr, 0, W.vconv, KD,
                              Ly.rec_old[1], Ly.rec_x[1], g_s);
            }
        } else {
            const Mat& m = Ly.wqrg;     // q | r | gate
            const int N = m.N;
            if (!ex) tile_rows(m, 0, N, W.x16, T, W.qkv, N);
            q_p = W.qkv, r_p = W.qkv + HD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            const int DL = c.KV * 4;
            float *kd = W.dyn, *vd = W.dyn + (size_t) T * DL;
            k::mv_f16_rows(Ly.sc_k_dyn16, DL, C, W.xk, C, T, kd, DL, g_s);
            k::mv_f16_rows(Ly.sc_v_dyn16, DL, C, W.xv, C, T, vd, DL, g_s);
            if (ex) {   // (q | r | gate, k and v, each its input: exact_rows_multi)
                const RowsJob rj[3] = {{&m, 0, N, W.xq, C, W.qkv, N}, {&Ly.wk, 0, KD, W.xk, C, W.kk, KD},
                                       {&Ly.wv, 0, KD, W.xv, C, W.vv, KD}};
                exact_rows_multi(rj, 3, T);
            } else {
                tile_rows(Ly.wk, 0, KD, W.xk16, T, W.kk, KD);
                tile_rows(Ly.wv, 0, KD, W.xv16, T, W.vv, KD);
            }
            if (g_blk_fuse) {
                k::conv_block2(W.kk, Ly.h_k, Ly.sc_k, kd, W.kconv, Ly.rec_old[0], Ly.rec_x[0], W.vv, Ly.h_v, Ly.sc_v, vd,
                               W.vconv, Ly.rec_old[1], Ly.rec_x[1], KD, DL, c.KV, T, KD, KD, g_s);
            } else {
                k::conv_block(W.kk, KD, Ly.h_k, Ly.sc_k, kd, DL, c.KV, T, KD, nullptr, 0, W.kconv, KD, Ly.rec_old[0],
                              Ly.rec_x[0], g_s);
                k::conv_block(W.vv, KD, Ly.h_v, Ly.sc_v, vd, DL, c.KV, T, KD, nullptr, 0, W.vconv, KD, Ly.rec_old[1],
                              Ly.rec_x[1], g_s);
            }
        }
        wp_lap(T, 0);
        // the clips, the window's K and V into the cache at its positions, the attention of its queries
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int ring = Ly.sliding ? Ly.kv_cap : 0;
        const int ns = Ly.sliding ? std::min(g_mma_split, std::max(1, (c.window + 63) / 64)) : g_mma_split;
        uint16_t* q16 = W.x16;
        if (ex) {   // (each token through fast_token_launches' own clips and attention, its position from W.pos + t)
            const bool mma = g_attn_mma == 1 || (g_attn_mma == 2 && !Ly.sliding);
            const int P = Ly.sliding ? std::min(128, std::max(1, (c.window + 63) / 64)) : 128;
            // (the tensor cores' kernels: every token's clips in one launch, then its attention's blocks and its
            //  combine as one launch each - a grid z a token, each block the one-token launch's, the tokens' K and V
            //  all in the cache first (a token's kernel reads no key past its own).  240 launches of 3 .. 5 us a
            //  window of 5 were 3.1 ms.  IK2_ATTN_TOKS=0: a token at a time)
            static const bool toks_on = !(getenv("IK2_ATTN_TOKS") && !std::atoi(getenv("IK2_ATTN_TOKS")));
            bool toks = false;
            if (mma && toks_on && k::arch_class() != 70 && (size_t) T * k::attn_decode_mma_scratch(c.H, ns) <= W.lg_cap) {
                if (g_kv_fp8) {
                    k::prep_qkv_r_fp8_block(q_p, q_ld, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, r_ld, Ly.r_clip,
                                            T, c.H, c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding,
                                            c.alpha, c.n_floor, Ly.kv_cap, k_scale, v_scale, W.x16, g_s, Ly.sink16, W.xq,
                                            C, W.sink);
                    toks = k::attn_decode_mma_toks_fp8(W.x16, HD, r_p, r_ld, W.sink, Ly.kc8, Ly.vc8, ring, c.H, c.KV,
                                                       W.pos, T, ns, qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj,
                                                       c.d_rel, extent, window, W.lg, W.o, gate_p, gate_ld, W.x16, g_s);
                } else {
                    k::prep_qkv_r_f16_block(q_p, q_ld, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, r_ld, Ly.r_clip, T,
                                            c.H, c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding,
                                            c.alpha, c.n_floor, Ly.kv_cap, W.x16, g_s, Ly.sink16, W.xq, C, W.sink);
                    toks = k::attn_decode_mma_toks_f16(W.x16, HD, r_p, r_ld, W.sink, Ly.kc, Ly.vc, ring, c.H, c.KV, W.pos,
                                                       T, ns, qk_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o,
                                                       gate_p, gate_ld, W.x16, g_s);
                }
                if (!toks) die("the block path: the tokens' attention was not launched");
            }
            for (int t = 0; t < T && !toks; ++t) {
                float *qt = q_p + (size_t) t * q_ld, *rt = r_p + (size_t) t * r_ld, *ot = W.o + (size_t) t * HD;
                const float* gt = gate_p + (size_t) t * gate_ld;
                const int* pt = W.pos + t;
                uint16_t* q16t = mma ? W.x16 + (size_t) t * HD : nullptr;
                float* sk = W.sink + (size_t) t * c.H;
                if (g_kv_fp8) {
                    k::prep_qkv_r_fp8_at(qt, Ly.q_clip, W.kconv + (size_t) t * KD, Ly.kc8, W.vconv + (size_t) t * KD,
                                         Ly.vc8, rt, Ly.r_clip, c.H, c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps,
                                         pt, !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap, k_scale, v_scale, q16t, g_s,
                                         Ly.sink16, W.xq + (size_t) t * C, C, sk);
                    if (mma)
                        k::attn_decode_mma_fp8(q16t, rt, sk, Ly.kc8, Ly.vc8, ring, c.H, c.KV, pt, 0, ns,
                                               qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window,
                                               W.lg, ot, gt, W.x16 + (size_t) t * HD, g_s);
                    else
                        k::attn_decode_fp8_at(qt, rt, sk, Ly.kc8, Ly.vc8, Ly.sliding ? Ly.kv_cap : 0, c.H, c.KV, pt, P,
                                              qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window,
                                              W.lg, ot, g_s);
                } else {
                    k::prep_qkv_r_f16_at(qt, Ly.q_clip, W.kconv + (size_t) t * KD, Ly.kc, W.vconv + (size_t) t * KD,
                                         Ly.vc, rt, Ly.r_clip, c.H, c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, pt,
                                         !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap, q16t, g_s, Ly.sink16,
                                         W.xq + (size_t) t * C, C, sk);
                    if (mma)
                        k::attn_decode_mma_f16(q16t, rt, sk, Ly.kc, Ly.vc, ring, c.H, c.KV, pt, 0, ns, qk_scale,
                                               Ly.rel_proj, c.d_rel, extent, window, W.lg, ot, gt,
                                               W.x16 + (size_t) t * HD, g_s);
                    else
                        k::attn_decode_f16_at(qt, rt, sk, Ly.kc, Ly.vc, Ly.sliding ? Ly.kv_cap : 0, c.H, c.KV, pt, P,
                                              qk_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, ot, g_s);
                }
                if (!mma) k::gate_mul_f16(ot, gt, (size_t) HD, W.x16 + (size_t) t * HD, true, g_s);
            }
        } else if (g_kv_fp8) {
            k::prep_qkv_r_fp8_block(q_p, q_ld, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, r_ld, Ly.r_clip, T, c.H,
                                    c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha,
                                    c.n_floor, Ly.kv_cap, k_scale, v_scale, q16, g_s, Ly.sink16, W.xq, C, W.sink);
            k::attn_block_fp8(q16, r_p, r_ld, W.sink, Ly.kc8, Ly.vc8, ring, c.H, c.KV, W.pos, T, ns, qk_scale / k_scale,
                              1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, gate_ld, W.x16,
                              g_s);
        } else {
            k::prep_qkv_r_f16_block(q_p, q_ld, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, r_ld, Ly.r_clip, T, c.H,
                                    c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha,
                                    c.n_floor, Ly.kv_cap, q16, g_s, Ly.sink16, W.xq, C, W.sink);
            k::attn_block_f16(q16, r_p, r_ld, W.sink, Ly.kc, Ly.vc, ring, c.H, c.KV, W.pos, T, ns, qk_scale,
                              Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, gate_ld, W.x16, g_s);
        }
        wp_lap(T, 1);
        // the output projection and its short conv (the stream added, but where a block starts)
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
        if (ex) exact_rows(Ly.wo, 0, C, W.o, HD, T, W.tmp, C);
        else tile_rows(Ly.wo, 0, C, W.x16, T, W.tmp, C);
        bool ab = abl::cur();   // (--ablate: as the token path's - the conv alone, projected, the stream added)
        k::conv_block(W.tmp, C, Ly.h_attn, Ly.sc_attn, nullptr, 0, 0, T, C, first || ab ? nullptr : W.h, C, W.r, C,
                      Ly.rec_old[2], Ly.rec_x[2], g_s);
        if (ab) abl_write(W.r, first ? nullptr : W.h, T, C);
        if (first) ++nb;
        wp_lap(T, 2);
        // the MoE: its input, the router, the picks grouped by expert on the device, the experts
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq, msg + (size_t) 3 * TC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq};
                k::loop_gates(&gt, 1, T, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms(W.xq, Ly.ffn_norm, T, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        k::mv_f16_rows(Ly.router16, c.E, C, W.xq, C, T, W.rlog, c.E, g_s);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route_rows(W.rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        // (IK2_PART_WIN: grouped against the token table - kFetchHere for the experts in parts - and those planned in
        //  parts on every GPU, their copies beside the rest; a window's part groups past the slots: whole below)
        const bool wpart = g_two.on && part_win();
        k::group_route(rtop, rw, S, c.K, wpart ? Ly.tab_tok : Ly.tab_blob, Ly.tab_sc[0], Ly.tab_sc[1], Ly.tab_sc[2],
                       g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, g_blk.sg, g_blk.su, g_blk.wt, g_blk.inv, g_s);
        if (wpart) part_win_plan(M, l, 0, g_mpart.g0, g_s, g_blk.blob, g_blk.n, g_blk.row, rtop, S);
        if (g_off) {   // (the offload path: the groups the tier does not hold copied into the window's staging)
            const int n_fl = (S + k::kOffMaxK - 1) / k::kOffMaxK;
            k::off_fetch_plan_win(g_blk.blob, g_blk.n, g_blk.row, k::kGroupMax, rtop, S, l * c.E, g_offs.host[l],
                                  g_offs.tab ? 0 : Ly.slot_bytes, g_offs.wstage[g_offs.pool[l]], g_offs.flw, n_fl,
                                  g_offs.cnt, g_offs.heat, g_s);
            for (int j = 0; j < n_fl; ++j) k::off_fetch_copy(g_offs.flw + j, Ly.slot_bytes, g_offs.blocks, g_s);
        }
        wp_lap(T, 3);
        // (exact: the token path's choice - NVFP4 on the tensor cores unless IK2_EXPERT_MMA=0, else the row dots)
#ifdef MAYA_GPU_PORTABLE   // (AMD: the token path's default is the row dots - so is the window's)
        static const int exp_mma = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 0;
#else
        static const int exp_mma = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 1;
#endif
        // (two GPUs: GPU 1's groups there with the same kernels, beside GPU 0's - the exact window only: spec_path)
        if (g_two.on) {
            const bool use_tc = exp_mma && k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F);
            for (int p = 0; p < g_n_peer; ++p) {
                if (wpart) {
                    two_send_win_part(M, l, W, T, p);
                    continue;
                }
#if !defined(MAYA_GPU_PORTABLE)
                if (g_peer[p].mail) two_send_win_mail(M, l, W, T, use_tc, g_peer[p]);
                else
#endif
                two_send_win(M, l, W, T, use_tc, g_peer[p]);
            }
        }
#ifdef IK2_EXL3
        if (Ly.ty[0] == kEXL3) {   // (an EXL3 pack: win_experts - each expert the window picked read once for all its
                                   //  tokens, every token's rows the one-token kernels' to the bit; the picks' down rows
                                   //  at their slots t K + k, where the combine reads them: group_route's inv is the slot)
            // (the offload path: off_fetch_plan_win above put the staging slots of the groups the tier does not hold
            //  in g_blk.blob, which the groups kernel reads - the window kernels take the groups' blobs alone, the
            //  plan only for a combine this engine does not ask for)
            static const bool per_tok = getenv("IK2_EXL3_WIN") && atoi(getenv("IK2_EXL3_WIN")) == 0;
            if (per_tok) {   // (IK2_EXL3_WIN=0, a check: each token through moe_gate_up / moe_down)
                exl3_plan_kernel<<<(unsigned) ((S + 127) / 128), 128, 0, g_s>>>(rtop, S, Ly.tab_blob, W.x3plan);
                for (int t = 0; t < T; ++t)
                    exl3_experts(Ly, c, W.x3plan + (size_t) t * c.K, W.xq + (size_t) t * C, W.y32 + (size_t) t * c.K * C, g_s);
            } else {
                unsigned long long* gptr = W.x3grp;
                int* gstart = (int*) (W.x3grp + 64);
                int* gent = gstart + 65;
                int* ng = gent + 64;
                exl3_groups_kernel<<<1, 32, 0, g_s>>>(g_blk.blob, g_blk.n, g_blk.row, S, k::kGroupMax, gptr, gstart, gent, ng,
                                                      rtop, Ly.tab_blob, W.x3plan);   // (and the plan)
                ik2::exl3::WinArgs a;
                a.grp_ptr = gptr, a.grp_start = gstart, a.grp_ent = gent, a.n_groups = ng;
                a.plan_ptr = (const unsigned long long*) W.x3plan;
                a.x = W.xq, a.x_stride = C;
                a.h = W.x3part, a.part = W.y32;
                a.lay = Ly.x3;
                a.T = T, a.k = c.K, a.ept = c.K, a.n_embd = C, a.n_ff = c.F;
                a.gcap = c.gate_cap, a.ucap = c.up_cap;
                if (!ik2::exl3::win_experts(a, g_s)) die("EXL3 experts: a window the kernels do not take");
            }
        } else
#endif
        if (ex && !(exp_mma && k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F))) {
            // (the window kernels' rows - by the one-token kernels a pick at a time where those apply: win_experts)
            win_experts(Ly, c, 0, 0, g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, Ly.eb[0], c.F, W.xq, g_blk.sg,
                        g_blk.su, W.h16, Ly.eb[0] + Ly.eb[1], W.h16, C, W.y32, g_s, true, true);
        } else if (k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F)) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, T, C, limbs, g_s);
            k::experts_block_gu(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, T, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else if (Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0 && Ly.ty[2] == k::kQ8_0 && C % 32 == 0 && c.F % 32 == 0) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, T, C, limbs, g_s);
            k::experts_block_gu_q8(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, T, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                   g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down_q8(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else {
            k::experts_gate_up_swiglu_g(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq,
                                        C, c.F, g_blk.sg, g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_down_g(g_blk.blob, g_blk.n, g_blk.row, S, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32,
                              g_s);
        }
        if (wpart) {   // (GPU 0's part of h, every GPU's down rows, then every other GPU's rows in one take)
            part_win_gu(M, l, 0, g_mpart.g0, g_s, g_blk.n, g_blk.tok, g_blk.row, S, W.xq, g_blk.sg, g_blk.su);
            for (int p = 0; p < g_n_peer; ++p) two_send_win_part2(M, l, T, p);
            part_win_down(M, l, 0, g_mpart.g0, g_s, g_blk.n, g_blk.row, S);
            k::OffPtrs src{}, whole{};
            src.p[0] = g_mpart.g0.ypart;
            for (int p = 0; p < g_n_peer; ++p) {
                CU(cudaStreamWaitEvent(g_s, g_peer[p].ev_y, 0));
                src.p[p + 1] = g_mpart.peer[p].ypart, whole.p[p] = g_peer[p].y32;
            }
            k::part_take_win(src, whole, g_mpart.nf, S, g_mpart.Cd, C, g_blk.blob, g_blk.n, g_blk.row, k::kGroupMax, rtop,
                             g_fhold_d + (size_t) l * c.E, kPartBy, W.y32, g_s);
        } else if (g_two.on)
            for (int p = 0; p < g_n_peer; ++p) {
#if !defined(MAYA_GPU_PORTABLE)
                if (g_peer[p].mail) two_take_win_mail(M, W, T, l, p);
                else
#endif
                two_take_win(M, W, T, l, p);
            }
        // (the experts' combine and the conv after it stay two launches: as one - a thread a channel, walking the
        //  tokens' picks - it took 9.4 us where the two take 7)
        k::moe_combine_f32(W.y32, g_blk.inv, g_blk.wt, T, c.K, C, W.tmp, false, g_s);
        wp_lap(T, 4);
        ab = abl::cur();   // (the MoE write, as the attention write above)
        k::conv_block(W.tmp, C, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, 0, T, C, ab ? nullptr : W.r, C, W.h, C, Ly.rec_old[3],
                      Ly.rec_x[3], g_s);
        if (ab) abl_write(W.h, W.r, T, C);
    }
    if (out_mode == OutMode::kNone) return;
    {   // the head: every token's logits
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
        if (g_taps)
            CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TCb, cudaMemcpyDeviceToDevice, g_s));
        if (g_block_exact) exact_rows(M.out_w, 0, c.n_rows, W.xq, C, T, W.logits, c.n_rows);
        else tile_rows(M.out_w, 0, c.n_rows, W.x16, T, W.logits, c.n_rows);
        if (out_mode == OutMode::kArgmax) {
            k::argmax_rows(W.logits, c.n_rows, T, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) T * 4, cudaMemcpyDeviceToHost, g_s));
        } else if (out_mode == OutMode::kCand) {   // (each row's candidates, as the token path's)
            const size_t cs = 2 + 2 * (size_t) kCandCap;
            k::softcap(W.logits, (size_t) T * c.n_rows, c.logit_cap, g_s);
            for (int t = 0; t < T; ++t)
                k::cand_topk(W.logits + (size_t) t * c.n_rows, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap,
                             W.cand_part, g_blk.cand_d + t * cs, g_s);
            CU(cudaMemcpyAsync(g_blk.cand_h, g_blk.cand_d, (size_t) T * cs * 4, cudaMemcpyDeviceToHost, g_s));
        } else {
            k::softcap(W.logits, (size_t) T * c.n_rows, c.logit_cap, g_s);
            for (int t = 0; t < T; ++t)
                CU(cudaMemcpyAsync(g_blk.logits_h + (size_t) t * c.n_vocab, W.logits + (size_t) t * c.n_rows,
                                   (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

// The window tok [T] at positions pos0 .. pos0 + T - 1 through the block path: argmax_out [T] (kArgmax) or logits_out
// [T][n_vocab] appended (kLogits).  The convs' records then hold the window (block_rollback takes it back).
void fast_block(Model& M, const int* tok, int T, int pos0, OutMode out_mode, std::vector<float>& logits_out,
                std::vector<int>* argmax_out) {
    const Config& c = M.c;
    if (T < 1 || T > kBlockMax) die("fast_block: a window of 1 .. 8 tokens");
    lane_tune_break();
    lend_check(M, pos0 + T, true);
    wl_token(M);
    if (g_off) off_tables(M);
    if (!g_blk.ready) block_init(M);
    Work& W = dev_work(0);
    const size_t rb = embd_row_bytes(M.embd_type, c.C);
    for (int t = 0; t < T; ++t) {
        embd_decode(M.embd_type, M.embd + (size_t) tok[t] * rb, c.C, g_blk.emb_h + (size_t) t * c.C);
        g_blk.pos_h[t] = pos0 + t;
    }
    if (!g_graph || g_kv_streaming || g_wprof) {   // (the swing visit's rows move between RAM and VRAM: no recorded
                                                   //  pointers; IK2_WIN_PROF waits inside the launches)
        fast_block_launches(M, W, T, out_mode);
    } else {
        if (g_bgraph_abl != abl::cur()) {   // (--ablate: the windows' graphs hold the launches of one setting)
            for (auto& row : g_bgraph)
                for (auto& G : row)
                    if (G.exec) cudaGraphExecDestroy(G.exec), cudaGraphDestroy(G.graph), G.exec = nullptr, G.graph = nullptr;
            g_bgraph_abl = abl::cur();
        }
        FastGraph& G = g_bgraph[T][(int) out_mode];
        if (!G.exec && !g_graph_full) {
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeThreadLocal));
            fast_block_launches(M, W, T, out_mode);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            graph_exec(G);
        }
        if (G.exec) CU(cudaGraphLaunch(G.exec, g_s));
        else fast_block_launches(M, W, T, out_mode);
    }
    CU(cudaStreamSynchronize(g_s));
    if (g_wprof && T <= 8) {
        wp_lap(T, 5);
        ++g_wp_n[T];
        if (++g_wp_all % 25 == 0)
            for (int b = 1; b <= 8; ++b)
                if (g_wp_n[b])
                    std::fprintf(stderr, "window profile, width %d (%ld), ms: q/k/v products+convs %.1f, attention %.1f, "
                                 "o product %.1f, router %.1f, experts %.1f, head+rest %.1f\n", b, g_wp_n[b],
                                 g_wp[b][0] / g_wp_n[b] * 1e3, g_wp[b][1] / g_wp_n[b] * 1e3, g_wp[b][2] / g_wp_n[b] * 1e3,
                                 g_wp[b][3] / g_wp_n[b] * 1e3, g_wp[b][4] / g_wp_n[b] * 1e3, g_wp[b][5] / g_wp_n[b] * 1e3);
    }
    two_mail_check();
    if (out_mode == OutMode::kArgmax) {
        argmax_out->assign(W.argmax_h, W.argmax_h + T);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), g_blk.logits_h, g_blk.logits_h + (size_t) T * c.n_vocab);
    }
}
// row t's candidates of the last kCand window (logit, token); false: more than kept (the row's logits then)
bool block_cands(const Model& M, int t, std::vector<std::pair<float, int>>& cd) {
    const int* r = g_blk.cand_h + (size_t) t * (2 + 2 * kCandCap);
    if (r[0] > kCandCap) return false;
    const int* idx = r + 2;
    const float* val = (const float*) (r + 2 + kCandCap);
    cd.resize(r[0]);
    for (int i = 0; i < r[0]; ++i) cd[i] = {val[i], idx[i]};
    return true;
}
// every conv's history as after the first n tokens of the last window (fast_block's records)
void block_rollback(int n) {
    k::rollback_block(g_blk.recs, g_blk.n_recs, n, g_s);
}


// ---- --parallel N (the resident path): N conversations, each its own state - a slot: its visits' KV (a full layer's
// positions [0, ctx / N) of the one buffer, at s ctx / N; a sliding layer its own ring) and short convs' histories.
// bind_slot points the visits at a slot, so that the prompt path, the snapshots and the resets run on it unchanged.
// A step takes every writing conversation's token at once (par_launches): the dense products read once for all of
// them (mv_q8p_cols: each row mv_q8p's sums), each row's convs, KV, attention and experts through the one-token
// path's own kernels with its slot's state - every row's values the one-token path's (the same answers as alone).
constexpr int kParMax = 8;
struct SlotVisit {
    uint8_t *kc8 = nullptr, *vc8 = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;
    float *h_k = nullptr, *h_v = nullptr, *h_attn = nullptr, *h_mlp = nullptr;
};
std::vector<std::vector<SlotVisit>> g_slots;   // [slot][visit]; slot 0: the visits' own buffers
int g_par = 1;                                 // --parallel
size_t g_dense_bytes = 0, g_exp_bytes = 0;     // (the VRAM line's weights and STAT's experts, as the plan counted them)
// the VRAM line's parts a device (d < n_gpu), as the load measured them: its free memory before and after each step
struct VramParts { size_t weights = 0, act = 0, prompt = 0, window = 0; bool measured = false; };
VramParts g_vparts[16];
size_t free_on(int d) {
    DevScope on(d);
    size_t f = 0, t = 0;
    CU(mem_info(&f, &t));
    return f;
}

// --serve's watchdog (#29, #539 as maya-ds4's): a request has hung when its heartbeat - a prompt pass, a token, a step -
// has not moved for IK2_WATCHDOG_S seconds (600; 0: off) while it runs; the engine then ends (exit 3) with a line
// naming the stage it was in, and the server starts a fresh one for the next request.  Never the request's length.
std::atomic<uint64_t> g_beat{0};
std::atomic<const char*> g_wd_stage{"waiting"};
std::atomic<bool> g_wd_busy{false};
inline void beat(const char* stage) {
    g_wd_stage.store(stage, std::memory_order_relaxed);
    g_beat.fetch_add(1, std::memory_order_relaxed);
}
void watchdog_start() {
    const char* v = getenv("IK2_WATCHDOG_S");
    const int limit = v && *v ? std::atoi(v) : 600;
    if (limit <= 0) return;
    std::thread([limit] {
        maya::ds4::StallRule rule;
        rule.limit_s = limit;
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (!rule.stalled(g_wd_busy.load(), g_beat.load(), t)) continue;
            std::printf("END maya-ik2: no progress for %d s in %s - stopping the engine so the server starts it again "
                        "(issue #29; IK2_WATCHDOG_S)\n", limit, g_wd_stage.load());
            std::fflush(stdout);
            std::fprintf(stderr, "maya-ik2 serve: no progress for %d s during a request, stuck in %s - stopping the "
                                 "engine so the server starts it again (issue #29, #539; IK2_WATCHDOG_S)\n",
                         limit, g_wd_stage.load());
            std::fflush(stderr);
            std::_Exit(3);
        }
    }).detach();
}

void bind_slot(Model& M, int s) {
    if (s == g_slot_cur || g_slots.empty()) return;
    for (size_t v = 0; v < M.V.size(); ++v) {
        Visit& Vi = M.V[v];
        const SlotVisit& x = g_slots[s][v];
        Vi.kc8 = x.kc8, Vi.vc8 = x.vc8, Vi.kc = x.kc, Vi.vc = x.vc;
        Vi.h_k = x.h_k, Vi.h_v = x.h_v, Vi.h_attn = x.h_attn, Vi.h_mlp = x.h_mlp;
    }
    g_slot_cur = s;
}
// a slot's parts: each at a 256-byte boundary of the slot's one allocation
constexpr size_t slot_align(size_t b) { return (b + 255) & ~(size_t) 255; }

// one extra slot's bytes as slots_init allocates them: its sliding layers' rings (a K and a V each) and every visit's
// short-conv histories, in ONE allocation - not 50 or so small ones, each rounded up by the allocator (a 3090 at 256K:
// ~340 MB a conversation as separate allocations, 255 MB in one)
size_t slot_bytes(const Model& M) {
    const Config& c = M.c;
    const size_t KD = (size_t) c.KV * c.D, eb = g_kv_fp8 ? 1 : 2;
    size_t b = 0;
    for (const Visit& Vi : M.V) {
        if (M.L[Vi.l].sliding) b += 2 * slot_align((size_t) Vi.kv_cap * KD * eb);
        b += 2 * slot_align(3 * KD * 4) + 2 * slot_align(3 * (size_t) c.C * 4);
    }
    return b;
}

// the slots: n of them, ctx_s positions each (slot 0 the visits' buffers as loaded) -> extra bytes on the device.
// --parallel runs on one GPU (the resident path): each extra slot is one allocation there, zeroed.
size_t slots_init(Model& M, int n, int ctx, int ctx_s) {
    const Config& c = M.c;
    const size_t KD = (size_t) c.KV * c.D, eb = g_kv_fp8 ? 1 : 2, per = slot_bytes(M);
    g_slots.assign(n, std::vector<SlotVisit>(M.V.size()));
    for (size_t v = 0; v < M.V.size(); ++v) {
        Visit& Vi = M.V[v];
        g_slots[0][v] = {Vi.kc8, Vi.vc8, Vi.kc, Vi.vc, Vi.h_k, Vi.h_v, Vi.h_attn, Vi.h_mlp};
    }
    use_dev(0);
    for (int s = 1; s < n; ++s) {
        uint8_t* base = dalloc<uint8_t>(per);
        CU(cudaMemset(base, 0, per));
        size_t o = 0;
        auto take = [&](size_t b) { uint8_t* p = base + o; o += slot_align(b); return p; };
        for (size_t v = 0; v < M.V.size(); ++v) {
            Visit& Vi = M.V[v];
            SlotVisit& x = g_slots[s][v];
            if (M.L[Vi.l].sliding) {   // (a sliding layer reads its ring modulo kv_cap: a ring a slot)
                const size_t rb = (size_t) Vi.kv_cap * KD * eb;
                if (g_kv_fp8) x.kc8 = take(rb), x.vc8 = take(rb);
                else x.kc = (uint16_t*) take(rb), x.vc = (uint16_t*) take(rb);
            } else {                   // (a full layer: positions [s ctx_s, (s + 1) ctx_s) of the one buffer)
                const size_t off = (size_t) s * ctx_s * KD;
                if (g_kv_fp8) x.kc8 = Vi.kc8 + off, x.vc8 = Vi.vc8 + off;
                else x.kc = Vi.kc + off, x.vc = Vi.vc + off;
            }
            x.h_k = (float*) take(3 * KD * 4), x.h_v = (float*) take(3 * KD * 4);
            x.h_attn = (float*) take(3 * (size_t) c.C * 4), x.h_mlp = (float*) take(3 * (size_t) c.C * 4);
        }
        if (o != per) die("slots_init: a slot's parts do not add up to slot_bytes");
    }
    (void) ctx;
    return (size_t) (n - 1) * per;
}

struct ParBufs {
    bool ready = false;
    float* emb_h = nullptr;   // pinned [kParMax][C]
    int* pos_h = nullptr;     // pinned [kParMax]
    int *cand_d = nullptr, *cand_h = nullptr;   // each row's k::cand_topk out, [kParMax][2 + 2 kCandCap]
    float* lp_msg = nullptr;  // a pass's messages, [n_core][4][kParMax][C]
};
ParBufs g_parb;
std::map<int, FastGraph> g_pgraph;   // by the rows' slots (a bit each) and whether candidates are wanted

void par_init(Model& M) {
    const Config& c = M.c;
    CU(cudaHostAlloc(&g_parb.emb_h, (size_t) kParMax * c.C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_parb.pos_h, (size_t) kParMax * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_parb.cand_h, (size_t) kParMax * (2 + 2 * kCandCap) * 4, cudaHostAllocPortable));
    g_parb.cand_d = dalloc<int>((size_t) kParMax * (2 + 2 * kCandCap));
    if (c.n_pass > 1) g_parb.lp_msg = dalloc<float>((size_t) (c.core1 - c.core0) * 4 * kParMax * c.C);
    g_parb.ready = true;
}

// T rows (slots sl[t], tokens' embeddings in g_parb.emb_h, positions in g_parb.pos_h): argmax per row into W.argmax_h,
// and with cand each row's candidates (as the token path's kCand) into g_parb.cand_h
void par_launches(Model& M, Work& W, int T, const int* sl, bool cand) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D;
    const size_t TC = (size_t) T * C, TCb = TC * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    CU(cudaMemcpyAsync(W.tmp, g_parb.emb_h, TCb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, T, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, g_parb.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
#ifdef MAYA_GPU_PORTABLE
    static const int exp_mma = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 0;
#else
    static const int exp_mma = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 1;
#endif
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis);
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, blk(i), TCb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, TCb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * TC;
                k::attn_res_jobs_block(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), T, C, 1e-6f,
                                       g_parb.lp_msg, g_s);
            }
        }
        if (M.V[vis].pass > 0) msg = g_parb.lp_msg + (size_t) (l - c.core0) * 4 * TC;   // [4][T][C]: q, k, v, MoE
        float* x3[3] = {W.xq, W.xk, W.xv};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * TC, msg + (size_t) j * TC, Ly.lp_down[j],
                             Ly.lp_forget[j], Ly.lp_gain[j], x3[j]};
                k::loop_gates(gt, 3, T, C, c.rank, 1e-6f, W.lp_g, g_s);
                for (int j = 0; j < 3; ++j) k::rms_f16(x3[j], nw[j], T, C, c.eps, y16[j], x3[j], g_s);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y16[j] = y16[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms_f16(W.h, nw[j], T, C, c.eps, y16[j], x3[j], g_s);
            }
        }
        // the projections (each row's mv_q8p sums), then each row's k and v short convs on its slot's histories
        float *q_p, *r_p, *gate_p;
        int q_ld;
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;   // q | k | v | r | gate
            const int N = m.N;
            if (!sep) {
                exact_rows(m, 0, N, W.xq, C, T, W.qkv, N);
            } else {
                const RowsJob rj[4] = {{&m, 0, HD, W.xq, C, W.qkv, N}, {&m, HD, KD, W.xk, C, W.qkv + HD, N},
                                       {&m, HD + KD, KD, W.xv, C, W.qkv + HD + KD, N},
                                       {&m, HD + 2 * KD, N - HD - 2 * KD, W.xq, C, W.qkv + HD + 2 * KD, N}};
                exact_rows_multi(rj, 4, T);
            }
            q_p = W.qkv, r_p = W.qkv + HD + 2 * KD, gate_p = r_p + (size_t) c.H * c.d_rel;
            q_ld = N;
            for (int t = 0; t < T; ++t) {
                const SlotVisit& S = g_slots[sl[t]][vis];
                k::conv_block(W.qkv + (size_t) t * N + HD, N, S.h_k, Ly.sc_k, nullptr, 0, 0, 1, KD, nullptr, 0,
                              W.kconv + (size_t) t * KD, KD, nullptr, nullptr, g_s);
                k::conv_block(W.qkv + (size_t) t * N + HD + KD, N, S.h_v, Ly.sc_v, nullptr, 0, 0, 1, KD, nullptr, 0,
                              W.vconv + (size_t) t * KD, KD, nullptr, nullptr, g_s);
            }
        } else {
            const Mat& m = Ly.wqrg;     // q | r | gate
            const int N = m.N;
            q_p = W.qkv, r_p = W.qkv + HD, gate_p = r_p + (size_t) c.H * c.d_rel;
            q_ld = N;
            const int DL = c.KV * 4;
            float *kd = W.dyn, *vd = W.dyn + (size_t) T * DL;
            k::mv_f16_rows(Ly.sc_k_dyn16, DL, C, W.xk, C, T, kd, DL, g_s);
            k::mv_f16_rows(Ly.sc_v_dyn16, DL, C, W.xv, C, T, vd, DL, g_s);
            {
                const RowsJob rj[3] = {{&m, 0, N, W.xq, C, W.qkv, N}, {&Ly.wk, 0, KD, W.xk, C, W.kk, KD},
                                       {&Ly.wv, 0, KD, W.xv, C, W.vv, KD}};
                exact_rows_multi(rj, 3, T);
            }
            for (int t = 0; t < T; ++t) {
                const SlotVisit& S = g_slots[sl[t]][vis];
                k::conv_block(W.kk + (size_t) t * KD, KD, S.h_k, Ly.sc_k, kd + (size_t) t * DL, DL, c.KV, 1, KD, nullptr,
                              0, W.kconv + (size_t) t * KD, KD, nullptr, nullptr, g_s);
                k::conv_block(W.vv + (size_t) t * KD, KD, S.h_v, Ly.sc_v, vd + (size_t) t * DL, DL, c.KV, 1, KD, nullptr,
                              0, W.vconv + (size_t) t * KD, KD, nullptr, nullptr, g_s);
            }
        }
        // each row: its K and V into its slot's cache at its position, its attention (the one-token path's kernels)
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int ring = Ly.sliding ? Ly.kv_cap : 0;
        const int ns = Ly.sliding ? std::min(g_mma_split, std::max(1, (c.window + 63) / 64)) : g_mma_split;
        const bool mma = g_attn_mma == 1 || (g_attn_mma == 2 && !Ly.sliding);
        const int P = Ly.sliding ? std::min(128, std::max(1, (c.window + 63) / 64)) : 128;
        for (int t = 0; t < T; ++t) {
            const SlotVisit& S = g_slots[sl[t]][vis];
            float *qt = q_p + (size_t) t * q_ld, *rt = r_p + (size_t) t * q_ld, *ot = W.o + (size_t) t * HD;
            const float* gt = gate_p + (size_t) t * q_ld;
            const int* pt = W.pos + t;
            uint16_t* q16t = mma ? W.x16 + (size_t) t * HD : nullptr;
            float* sk = W.sink + (size_t) t * c.H;
            if (g_kv_fp8) {
                k::prep_qkv_r_fp8_at(qt, Ly.q_clip, W.kconv + (size_t) t * KD, S.kc8, W.vconv + (size_t) t * KD, S.vc8, rt,
                                     Ly.r_clip, c.H, c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, pt, !Ly.sliding,
                                     c.alpha, c.n_floor, Ly.kv_cap, k_scale, v_scale, q16t, g_s, Ly.sink16,
                                     W.xq + (size_t) t * C, C, sk);
                if (mma)
                    k::attn_decode_mma_fp8(q16t, rt, sk, S.kc8, S.vc8, ring, c.H, c.KV, pt, 0, ns, qk_scale / k_scale,
                                           1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, ot, gt,
                                           W.x16 + (size_t) t * HD, g_s);
                else
                    k::attn_decode_fp8_at(qt, rt, sk, S.kc8, S.vc8, ring, c.H, c.KV, pt, P, qk_scale / k_scale,
                                          1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, ot, g_s);
            } else {
                k::prep_qkv_r_f16_at(qt, Ly.q_clip, W.kconv + (size_t) t * KD, S.kc, W.vconv + (size_t) t * KD, S.vc, rt,
                                     Ly.r_clip, c.H, c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, pt, !Ly.sliding,
                                     c.alpha, c.n_floor, Ly.kv_cap, q16t, g_s, Ly.sink16, W.xq + (size_t) t * C, C, sk);
                if (mma)
                    k::attn_decode_mma_f16(q16t, rt, sk, S.kc, S.vc, ring, c.H, c.KV, pt, 0, ns, qk_scale, Ly.rel_proj,
                                           c.d_rel, extent, window, W.lg, ot, gt, W.x16 + (size_t) t * HD, g_s);
                else
                    k::attn_decode_f16_at(qt, rt, sk, S.kc, S.vc, ring, c.H, c.KV, pt, P, qk_scale, Ly.rel_proj, c.d_rel,
                                          extent, window, W.lg, ot, g_s);
            }
            if (!mma) k::gate_mul_f16(ot, gt, (size_t) HD, W.x16 + (size_t) t * HD, true, g_s);
        }
        // the output projection, each row's conv (the stream added, but where a block starts)
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
        exact_rows(Ly.wo, 0, C, W.o, HD, T, W.tmp, C);
        for (int t = 0; t < T; ++t) {
            const bool ab = abl::row(sl[t]);   // (--ablate: this row's conversation asks)
            k::conv_block(W.tmp + (size_t) t * C, C, g_slots[sl[t]][vis].h_attn, Ly.sc_attn, nullptr, 0, 0, 1, C,
                          first || ab ? nullptr : W.h + (size_t) t * C, C, W.r + (size_t) t * C, C, nullptr, nullptr, g_s);
            if (ab) abl_write(W.r + (size_t) t * C, first ? nullptr : W.h + (size_t) t * C, 1, C);
        }
        if (first) ++nb;
        // the MoE: its input and the router for all rows, then each row's experts as the one-token path's
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq, msg + (size_t) 3 * TC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq};
                k::loop_gates(&gt, 1, T, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms(W.xq, Ly.ffn_norm, T, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        k::mv_f16_rows(Ly.router16, c.E, C, W.xq, C, T, W.rlog, c.E, g_s);
        const bool exp_tc = exp_mma && !g_lane && k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + c.K);
        for (int t = 0; t < T; ++t) {
            float* xt = W.xq + (size_t) t * C;
            k::route_token(W.rlog + (size_t) t * c.E, Ly.probs_b, c.E, c.K, c.route_scale, Ly.tab_blob, Ly.tab_sc[0],
                           Ly.tab_sc[1], Ly.tab_sc[2], rtop, rw, W.blob, W.tok, W.inv, W.sg, W.su, W.wt, g_s, xt, C,
                           exp_tc ? (uint16_t*) W.gu32 : nullptr);
#ifdef IK2_EXL3
            if (Ly.ty[0] == kEXL3) exl3_experts(Ly, c, W.blob, xt, W.y32, g_s);   // (an EXL3 pack: the token path's)
            else
#endif
            if (exp_tc) {
                k::experts_gate_up_swiglu_mma(W.blob, c.K, Ly.eb[0], (const uint16_t*) W.gu32, C, c.F, W.sg, W.su,
                                              c.gate_cap, c.up_cap, W.h16, g_s);
                k::experts_down_mma(W.blob, c.K, Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
            } else {
                k::experts_gate_up_swiglu(W.blob, W.tok, c.K, Ly.ty[0], Ly.ty[1], Ly.eb[0], xt, C, c.F, W.sg, W.su,
                                          c.gate_cap, c.up_cap, W.h16, g_s);
                k::experts_down(W.blob, c.K, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
            }
            const bool ab = abl::row(sl[t]);
            k::moe_combine_conv(W.y32, W.inv, W.wt, c.K, C, g_slots[sl[t]][vis].h_mlp, Ly.sc_mlp,
                                ab ? nullptr : W.r + (size_t) t * C, W.h + (size_t) t * C, g_s);
            if (ab) abl_write(W.h + (size_t) t * C, W.r + (size_t) t * C, 1, C);
        }
    }
    {   // the head: every row's argmax (on the raw logits, as the token path's), and with cand its candidates
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
        exact_rows(M.out_w, 0, c.n_rows, W.xq, C, T, W.logits, c.n_rows);
        k::argmax_rows(W.logits, c.n_rows, T, c.n_vocab, W.argmax_d, g_s);
        CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) T * 4, cudaMemcpyDeviceToHost, g_s));
        if (cand) {
            const size_t cs = 2 + 2 * (size_t) kCandCap;
            k::softcap(W.logits, (size_t) T * c.n_rows, c.logit_cap, g_s);
            for (int t = 0; t < T; ++t)
                k::cand_topk(W.logits + (size_t) t * c.n_rows, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap,
                             W.cand_part, g_parb.cand_d + t * cs, g_s);
            CU(cudaMemcpyAsync(g_parb.cand_h, g_parb.cand_d, (size_t) T * cs * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

// one step of T rows (sorted by slot): tok[t] at pos[t] in slot sl[t] -> am[t] each row's argmax (and with cand its
// candidates: par_cands)
void par_step(Model& M, int T, const int* tok, const int* pos, const int* sl, bool cand, int* am) {
    g_offs.keep_dirty = true;
    const Config& c = M.c;
    if (T < 1 || T > kParMax) die("par_step: 1 .. 8 rows");
    if (!g_parb.ready) par_init(M);
    Work& W = dev_work(0);
    const size_t rb = embd_row_bytes(M.embd_type, c.C);
    int key = cand ? 1 : 0;
    for (int t = 0; t < T; ++t) {
        embd_decode(M.embd_type, M.embd + (size_t) tok[t] * rb, c.C, g_parb.emb_h + (size_t) t * c.C);
        g_parb.pos_h[t] = pos[t];
        key |= 2 << sl[t];
        if (abl::row(sl[t])) key |= 1 << (12 + sl[t]);   // (--ablate: the rows that project - their launches)
    }
    if (!g_graph) {
        par_launches(M, W, T, sl, cand);
    } else {
        FastGraph& G = g_pgraph[key];
        if (!G.exec && !g_graph_full) {
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeThreadLocal));
            par_launches(M, W, T, sl, cand);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            graph_exec(G);
        }
        if (G.exec) CU(cudaGraphLaunch(G.exec, g_s));
        else par_launches(M, W, T, sl, cand);
    }
    CU(cudaStreamSynchronize(g_s));
    for (int t = 0; t < T; ++t) am[t] = W.argmax_h[t];
}
// row t's candidates of the last par_step with cand (logit, token); false: more than kept (then its logits)
bool par_cands(const Model& M, int t, std::vector<std::pair<float, int>>& cd) {
    const int* r = g_parb.cand_h + (size_t) t * (2 + 2 * kCandCap);
    if (r[0] > kCandCap) {
        std::vector<float> row((size_t) M.c.n_vocab);
        CU(cudaMemcpy(row.data(), dev_work(0).logits + (size_t) t * M.c.n_rows, (size_t) M.c.n_vocab * 4,
                      cudaMemcpyDeviceToHost));
        cd.resize(M.c.n_vocab);
        for (int v = 0; v < M.c.n_vocab; ++v) cd[v] = {row[v], v};
        return false;
    }
    const int* idx = r + 2;
    const float* val = (const float*) (r + 2 + kCandCap);
    cd.resize(r[0]);
    for (int i = 0; i < r[0]; ++i) cd[i] = {val[i], idx[i]};
    return true;
}


// ---- speculative decoding on the resident path: the drafter's tokens verified as one window (fast_block)

void embed_row(Model& M, int t, float* raw, float* out);

// GEN's starts=<ids>;<ids>;..: the answer opens with one of these token sequences - the server's required tool call
// on Inkling's form (serve/server.py's Service.prepare), a call to any tool: its name comes first, so the prompt can
// open only the model's message and the sequences are each tool's name and the call's segment.  While more than one
// still matches, a token is the model's pick among the ones they go on with; with one left, its tokens follow
// (`alive`: the sequences still matching, `sd`: the tokens of them written)
struct Starts {
    std::vector<std::vector<int>> seqs;
    std::vector<int> alive;
    int sd = 0;
    void parse(const std::string& v, int vocab) {   // "1,2,3;4,5" (a sequence with a token outside 0..vocab-1 is dropped)
        seqs.clear();
        for (size_t a = 0; a <= v.size();) {
            size_t b = v.find(';', a);
            if (b == std::string::npos) b = v.size();
            std::vector<int> q;
            bool ok = true;
            for (size_t x = a; x < b;) {
                const long tk = std::strtol(v.c_str() + x, nullptr, 10);
                if (tk < 0 || tk >= vocab) ok = false;
                q.push_back((int) tk);
                while (x < b && v[x] != ',') ++x;
                ++x;
            }
            if (ok && !q.empty()) seqs.push_back(q);
            a = b + 1;
        }
        alive.clear(), sd = 0;
        for (int j = 0; j < (int) seqs.size(); ++j) alive.push_back(j);
    }
    bool on() const { return !alive.empty(); }
    std::vector<int> opts() const {   // the tokens the matching sequences go on with
        std::vector<int> o;
        for (int j : alive)
            if (std::find(o.begin(), o.end(), seqs[j][sd]) == o.end()) o.push_back(seqs[j][sd]);
        return o;
    }
    void took(int t) {   // a token written: the sequences it matches; once one is whole, the answer goes on freely
        if (alive.empty()) return;
        std::vector<int> keep;
        for (int j : alive)
            if (seqs[j][sd] == t) keep.push_back(j);
        alive.swap(keep), ++sd;
        for (int j : alive)
            if ((int) seqs[j].size() == sd) {
                alive.clear();
                break;
            }
    }
};
// GEN's think_open=<id> think_end=<id> think_soft=<n> think_hard=<n> think_stop=<ids> think_weak=<ids> think_dig=<ids>
// think_after=<ids>;<ids>..: the thinking budget.  Inkling's reasoning is a segment (think_open, the model's
// <|content_thinking|>, to think_end, its <|end_message|>), its tokens counted from the request's start: past
// think_soft the first token that ends a sentence or line (think_stop; think_weak: a bare . ! ? that does not follow a
// token ending in a digit or a dot, think_dig), at think_hard whatever the token, closes the segment IN THE DECODE - the
// tokens that follow are forced through Starts: think_end, then one of think_after (the next message's opening: its
// text segment, or a call to one of the request's tools - the model's pick among them) - and the thinking is closed
// once (`done`).  The state is never cut: no stop and restart, which this engine could not take back past a
// token or two.  A window of drafts is cut short of think_soft and single steps follow, so a close lands on its token.
struct ThinkCut {
    int open = -1, end = -1, soft = 0, hard = 0, prev = -1;
    std::unordered_set<int> stop, weak, dig;
    std::vector<std::vector<int>> after;
    bool in = false, done = false;
    int n = 0;
    bool on() const { return soft > 0 && open >= 0 && end >= 0 && !after.empty() && !done; }
    void parse_set(std::unordered_set<int>& o, const std::string& v, int vocab) {
        o.clear();
        for (size_t a = 0; a < v.size();) {
            const long t = std::strtol(v.c_str() + a, nullptr, 10);
            if (t >= 0 && t < vocab) o.insert((int) t);
            const size_t b = v.find(',', a);
            if (b == std::string::npos) break;
            a = b + 1;
        }
    }
    // a token written (every one, in order): true when the segment must close now
    bool saw(int t) {
        if (!on()) return false;
        const int before = prev;
        prev = t;
        if (!in) {
            in = t == open;
            return false;
        }
        if (t == end) {
            in = false;
            return false;
        }
        ++n;
        if (n >= hard || (n >= soft && (stop.count(t) || (weak.count(t) && !dig.count(before))))) {
            done = true, in = false;
            return true;
        }
        return false;
    }
    // the room a window of drafts may take: none may carry the count to think_soft (a close lands on a single step)
    int room(int r) const {
        if (!on() || !in) return r;
        return std::min(r, std::max(1, soft - n - 1));
    }
    void close(Starts& st) const {   // the forced close: think_end, then the next message's opening
        st.seqs.clear(), st.alive.clear(), st.sd = 0;
        for (const auto& a : after) {
            std::vector<int> q{end};
            q.insert(q.end(), a.begin(), a.end());
            st.alive.push_back((int) st.seqs.size());
            st.seqs.push_back(q);
        }
    }
};
// one GEN key of the thinking budget into tc: true when it is one
inline bool think_key(ThinkCut& tc, const std::string& k, const std::string& v, int vocab) {
    if (k == "think_open") tc.open = std::atoi(v.c_str());
    else if (k == "think_end") tc.end = std::atoi(v.c_str());
    else if (k == "think_soft") tc.soft = std::atoi(v.c_str());
    else if (k == "think_hard") tc.hard = std::atoi(v.c_str());
    else if (k == "think_stop") tc.parse_set(tc.stop, v, vocab);
    else if (k == "think_weak") tc.parse_set(tc.weak, v, vocab);
    else if (k == "think_dig") tc.parse_set(tc.dig, v, vocab);
    else if (k == "think_after") {
        Starts st;
        st.parse(v, vocab);
        tc.after = st.seqs;
    } else return false;
    if (tc.hard < tc.soft) tc.hard = tc.soft;
    return true;
}
// the pick among opts o from (logit, token) candidates: greedy the largest (ties: the lower token), else `sample` of
// them; a token missing from cd (outside the candidates a step keeps) is none of it, and with none there, o's first
template <class F>
int pick_among(const std::vector<int>& o, const std::vector<std::pair<float, int>>& cd, double temp, F sample) {
    if (o.size() == 1) return o[0];
    std::vector<std::pair<float, int>> in;
    for (const auto& e : cd)
        if (std::find(o.begin(), o.end(), e.second) != o.end()) in.push_back(e);
    if (in.empty()) return o[0];
    if (temp <= 0)
        return std::min_element(in.begin(), in.end(),
                                [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                                })->second;
    return sample(in);
}

struct SampleCfg {   // temp <= 0: greedy
    double temp = 0, top_p = 1;
    int top_k = 0;
    std::mt19937_64* rng = nullptr;
    uint64_t salt = 0;   // the request's: a window's tokens are drawn with k::gumbel_noise(salt, position, token)
};
// the serve loop's sampling distribution over candidates cd (logit, token): softmax(logit / temp) over the top_p
// mass of the min(top_k, kCandK) largest (ties: the lower token first) - pick_top's - as (token, probability)
std::vector<std::pair<int, double>> sample_dist(std::vector<std::pair<float, int>>& cd, const SampleCfg& sc) {
    const int kk = std::min((int) cd.size(), sc.top_k > 0 ? std::min(sc.top_k, kCandK) : kCandK);
    std::partial_sort(cd.begin(), cd.begin() + kk, cd.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          return a.first > b.first || (a.first == b.first && a.second < b.second);
                      });
    std::vector<double> pr(kk);
    double z = 0;
    for (int j = 0; j < kk; ++j) z += (pr[j] = std::exp((cd[j].first - cd[0].first) / sc.temp));
    double acc = 0;
    int keep = kk;
    for (int j = 0; j < kk; ++j) {
        acc += pr[j] / z;
        if (acc >= sc.top_p) {
            keep = j + 1;
            break;
        }
    }
    double zk = 0;
    for (int j = 0; j < keep; ++j) zk += pr[j];
    std::vector<std::pair<int, double>> out(keep);
    for (int j = 0; j < keep; ++j) out[j] = {cd[j].second, pr[j] / zk};
    return out;
}
int sample_from(const std::vector<std::pair<int, double>>& d, std::mt19937_64& rng, int skip = -1) {
    double z = 0;
    for (const auto& e : d)
        if (e.first != skip) z += e.second;
    if (z <= 0) return d[0].first;
    double u = std::uniform_real_distribution<double>(0, z)(rng);
    for (const auto& e : d) {
        if (e.first == skip) continue;
        u -= e.second;
        if (u <= 0) return e.first;
    }
    for (auto it = d.rbegin(); it != d.rend(); ++it)
        if (it->first != skip) return it->first;
    return d[0].first;
}

// When to draft and how wide (IK2_DRAFT_WIDTH the widest; IK2_DRAFT_ADAPT=0: always that wide): a step's expected
// tokens (1 - a^B) / (1 - a) - a the drafts' acceptance, each accepted given the one before it, from the recent
// steps - over its measured time, against a plain token's; a plain run drafts once in a while to look again.
struct SpecCtl {
    int wmax = kBlockMax;
    bool adapt = true;
    double c_plain = 7.8e-3, c[kBlockMax + 1] = {};
    double S = 1, F = 1;   // (the drafts accepted, the ones rejected: decayed counts)
    int plain_run = 0;
    int probe = getenv("IK2_DRAFT_PROBE") ? atoi(getenv("IK2_DRAFT_PROBE")) : 4;   // plain tokens before a look
    int probe_w = getenv("IK2_DRAFT_PROBE_W") ? std::clamp(atoi(getenv("IK2_DRAFT_PROBE_W")), 2, kBlockMax) : 4;   // the look's width
    double decay = getenv("IK2_DRAFT_DECAY") ? atof(getenv("IK2_DRAFT_DECAY")) : 0.85;
    uint64_t steps = 0, plain = 0, drafted = 0, accepted = 0;
    uint64_t hist[kBlockMax] = {};
    // (a step's seconds by width before any is measured: an RTX 3090's at a 262,144 context - the drafter and the
    //  exact window.  A width's first step is not counted (it records the width's CUDA graph: 38 ms once put a width
    //  aside for good), and the widths not measured yet follow the measured ones' ratio to these)
    double prior[kBlockMax + 1] = {0, 7.8e-3, 13.2e-3, 14.9e-3, 17.0e-3, 19.1e-3, 21.0e-3, 23.2e-3, 25.3e-3};
    int seen[kBlockMax + 1] = {};
    SpecCtl() {
        for (int b = 0; b <= kBlockMax; ++b) c[b] = prior[b];
    }
    void took_width(int B, double t) {
        if (seen[B]++ == 0) return;
        c[B] = seen[B] == 2 ? t : 0.8 * c[B] + 0.2 * t;
        double r = 0;
        int n = 0;
        for (int b = 2; b <= kBlockMax; ++b)
            if (seen[b] >= 2) r += c[b] / prior[b], ++n;
        for (int b = 2; b <= kBlockMax && n; ++b)
            if (seen[b] < 2) c[b] = prior[b] * r / n;
    }
    // The drafter's drafts are kept in runs: a draft whose predecessors were kept is kept far more often than the
    // first one (code: 0.78 the first, 0.8 .. 0.9 each one after), which one acceptance for every position (a
    // geometric window) undervalues - it chose windows of 3 where 5 gave 5% more.  So: the kept share by position
    // (pa / pn: of the drafts reached - every one before them kept - the ones kept; decayed counts over priors).
    // IK2_DRAFT_POLICY=geo: one acceptance for all positions, as before.
    bool by_pos = !(getenv("IK2_DRAFT_POLICY") && std::string(getenv("IK2_DRAFT_POLICY")) == "geo");
    double pn[kBlockMax] = {3, 3, 3, 3, 3, 3, 3, 3}, pa[kBlockMax] = {2.1, 2.25, 2.4, 2.4, 2.4, 2.55, 2.55, 2.55};
    double pos_decay = getenv("IK2_DRAFT_POS_DECAY") ? atof(getenv("IK2_DRAFT_POS_DECAY")) : 0.9;
    double expect(int b) const {   // the tokens a window of b gives: the anchor's next and the drafts kept before a miss
        if (!by_pos) {
            const double a = std::min(0.98, (S + 0.5) / (S + F + 1.0));
            return (1.0 - std::pow(a, b)) / (1.0 - a);
        }
        double e = 1.0, reach = 1.0;
        for (int j = 0; j + 1 < b; ++j) reach *= std::min(0.98, pa[j] / pn[j]), e += reach;
        return e;
    }
    int choose(int room) {   // room: the widest a step may be (1: plain)
        const int bmax = std::min(wmax, room);
        if (bmax < 2) return 1;
        if (!adapt) return bmax;
        int best = 1;
        double vb = 1.0 / c_plain;
        for (int b = 2; b <= bmax; ++b) {
            const double v = expect(b) / wc(b);
            if (v > vb) vb = v, best = b;
        }
        if (best == 1 && plain_run >= probe) best = std::min(probe_w, bmax);   // (a look at the acceptance again)
        return best;
    }
    void took_plain(double t) {
        if (fresh_plain > 0) {   // (a depth's first plain tokens: the gate's alone - the widths' estimate as before)
            p_now = fresh_plain == kFreshPlain ? t : std::min(p_now, t), --fresh_plain;
        } else {
            if (!plain_meas && !warm) {   // (the first one measured: this PC's, and the widths not measured yet by its ratio)
                plain_meas = true;
                for (int b = 2; b <= kBlockMax; ++b)
                    if (seen[b] < 2) c[b] = prior[b] * t / prior[1];
                c_plain = t;
            }
            c_plain = 0.9 * c_plain + 0.1 * t;
            p_now = p_now > 0 ? 0.7 * p_now + 0.3 * t : t;
        }
        ++plain, ++plain_run;
    }
    // Drafting by its measured speed where the answer is (IK2_DRAFT_GATE=0: without): deep in a long context a
    // window can cost more than the plain tokens it gives (a Radeon 250,000 tokens deep: a window of 2 the time of 4
    // plain tokens), which the looks above then pay again every `probe` tokens.  So the answer's rounds are timed
    // against its plain tokens at this depth - begin(): an answer far from the depth the times were measured at
    // takes them anew (the plain token's first) - and where the rounds give fewer tokens a second the answer goes on
    // in plain tokens (lost), with a look again only as often as the looks cost a fiftieth of its time (kPause plain
    // tokens at least where a window took longer than as many plain tokens as it is wide), half as often after each look that loses; a look that wins drafts again.  An answer at a new depth past kDeep tokens
    // times the narrowest window first (calib: a window of 2, the cheapest look - the other widths follow its ratio).  The decision
    // only: the tokens are the same.  (p_now: the plain token's time as measured here - c_plain above stays the
    // estimate the widths are chosen with, as before.)
    static constexpr int kFreshPlain = 2, kPause = 128, kDeep = 65536;
    bool gate = !(getenv("IK2_DRAFT_GATE") && !atoi(getenv("IK2_DRAFT_GATE")));
    int depth0 = -1, fresh_plain = 0, look = 0, n_wide = 0;
    bool lost = false, calib = false;
    double mt = 0, mT = 0, mn = 0;   // (this answer's rounds: tokens, seconds, rounds - decayed)
    double p_now = 0;
    uint64_t pauses = 0;
    void begin(int P) {
        lost = false, mt = mT = mn = 0, look = probe, n_wide = 0;
        // (the rests and a new block's worth: each request's own - the text before it says little about this one)
        conf_net = 0, conf_back = conf_wait = 0, vf = c_plain > 0 ? c_draft / c_plain : 0.3;
        tr_t = tr_T = tr_lt = tr_lT = 0, tr_hold = tr_level = tr_strike = 0;
        if (!gate || !adapt) return;
        if (depth0 >= 0 && P <= depth0 + depth0 / 4 + 4096 && P >= depth0 - depth0 / 5 - 4096) return;
        depth0 = P, fresh_plain = kFreshPlain, calib = P >= kDeep;
        for (int b = 2; b <= kBlockMax; ++b)
            if (seen[b] >= 2) seen[b] = 1;   // (the next window of the width: its time as it is here)
    }
    bool held() const { return gate && adapt && (fresh_plain > 0 || (lost && plain_run < look)); }
    void measured(int B, int acc, double t) {
        if (!gate || !adapt || t <= 0 || p_now <= 0) return;
        if (!lost) n_wide = t >= B * p_now ? n_wide + 1 : 0;
        if (seen[B] < 2) return;   // (a width's first step is not its time)
        calib = false;
        if (lost) {
            if ((acc + 1) / t > 1.0 / p_now) lost = false, mt = acc + 1, mT = t, mn = 1, look = probe;
            else look = std::min(look * 2, 4096);
            return;
        }
        mt = 0.9 * mt + acc + 1, mT = 0.9 * mT + t, mn = 0.9 * mn + 1;
        // (a window of B longer than B plain tokens: no acceptance wins - twice in a row, so that one slow window,
        //  e.g. one that fetched its experts, does not pause an answer)
        const bool wide = n_wide >= 2 && c[B] >= B * p_now;
        if (wide || (mn >= 6.0 && mt / mT < 0.9 / p_now)) {
            const double over = std::max(mT / mn, c[B]) - mt / mn * p_now;   // (a look's seconds over its tokens' in plain)
            lost = true, ++pauses;
            look = (int) std::clamp(over / (0.02 * p_now), (double) (wide ? std::max(probe, kPause) : probe), 4096.0);
        }
    }
    // (td, cf, s: the drafter's seconds of the step, its probability of each draft and the request's kind - given
    //  where the drafter reports them: the record of the rule by confidence learns from these windows too, see `warm`)
    void took_spec(int B, int acc, double t, double td = 0, const float* cf = nullptr, int s = 0) {
        took_width(B, split ? std::max(t - td, 0.0) : t);
        measured(B, acc, t);
        S = decay * S + acc, F = decay * F + (acc < B - 1 ? 1 : 0);
        for (int j = 0; j + 1 < B && j <= acc; ++j)   // (draft j was reached: the j before it were kept)
            pn[j] = pos_decay * pn[j] + 1.0, pa[j] = pos_decay * pa[j] + (j < acc ? 1.0 : 0.0);
        if (cf && B >= 2 && cf[0] >= 0) {
            if (td > 0) note_draft(td);
            lam_add(acc + 1, t);
            judged(B, acc, cf, s);
        }
        ++steps, drafted += B - 1, accepted += acc, ++hist[acc];
        plain_run = 0;
    }
    // The prompt lookup's drafts (the tokens after the latest earlier copy of the text's end, k of them): their own
    // acceptance (copied text is kept long or not at all), the same window costs.  pick: a step's source and width
    // - 0 a plain token, 1 the drafter's B - 1 drafts, 2 the lookup's - the most tokens a second expected.
    double SL = 2, FL = 1;
    uint64_t l_steps = 0, l_drafted = 0, l_accepted = 0;
    bool use_model = true, use_lookup = true;   // (the sources this start runs: --drafting's choice)
    int pick(int room, int k, int& B) {
        const int bmax = std::min(wmax, room);
        B = 1;
        if (bmax < 2 || held()) return 0;
        if (gate && adapt && calib) {   // (this depth's first window: the narrowest)
            B = 2;
            return use_model ? 1 : use_lookup && k > 0 ? 2 : (B = 1, 0);
        }
        int src = 0;
        double vb = 1.0 / c_plain;
        if (use_lookup && k > 0) {
            const double a = std::min(0.98, (SL + 0.5) / (SL + FL + 1.0));
            for (int b = 2; b <= std::min(bmax, k + 1); ++b) {
                const double e = (1.0 - std::pow(a, b)) / (1.0 - a), v = e / c[b];
                if (v > vb) vb = v, B = b, src = 2;
            }
        }
        if (use_model) {
            const int bm = choose(room);
            if (bm >= 2) {
                const double v = expect(bm) / wc(bm);
                if (src == 0 || v > vb || plain_run >= probe) vb = v, B = bm, src = 1;
            }
        }
        return src;
    }
    void took_lookup(int B, int acc, double t) {
        took_width(B, t);
        measured(B, acc, t);
        SL = decay * SL + acc, FL = decay * FL + (acc < B - 1 ? 1 : 0);
        ++l_steps, l_drafted += B - 1, l_accepted += acc;
        plain_run = 0;
    }
    // The width from the drafter's own probability of each draft (IK2_DRAFT_CONF=0: by position alone, as before):
    // a draft is kept about as often as the drafter was sure of it, so a step's drafts say how many are worth a
    // window slot - the chance each is kept from the record of the drafts reached, by confidence bin and position
    // (decayed counts; before any record the drafter's probability itself), greedy and sampled requests apart.
    // The window then ends where the next draft's expected token no longer pays its slot's time (choose_conf).
    static constexpr int kCB = 10;
    bool conf_on = !(getenv("IK2_DRAFT_CONF") && !atoi(getenv("IK2_DRAFT_CONF")));
    double qa[2][kBlockMax][kCB] = {}, qn[2][kBlockMax][kCB] = {}, QA[2][kCB] = {}, QN[2][kCB] = {};
    double c_draft = 0;   // (a step's drafting, seconds)
    bool plain_meas = false;
    // The start (IK2_DRAFT_START: 1 the start below, 0 the rule above from a start's first token).  Before any
    // record the rule above takes the drafter's own probability, which says more than the model then keeps, and it
    // pays the drafter's step before it knows a window's worth: where that step costs about a plain token the first
    // answers after a start ran slower than under the rule by position.  So a start runs the rule by position with
    // the costs it always started from, the record learning from that rule's own windows (the drafter reports its
    // probabilities either way), and the rule above takes over - greedy and sampled requests each on their own
    // record - once the record outweighs the drafter's word: IK2_DRAFT_LEARN judged drafts (16: four times
    // the weight q() gives the drafter's probability) in every confidence bin that holds a tenth of the judged
    // drafts or more.  Counts of the record alone: a PC whose drafter is followed at every step is there within
    // some tens of steps, one that drafts little stays with the rule by position for as long.  At the handover the
    // costs become the rule's: the plain token as measured, the windows without the drafter's step (split), the
    // widths not measured yet by the measured ones' ratio.
    // Not on AMD: there the rule above was measured from a start's first token and found right (a PC bound by its
    // memory bus, the drafter's step a fraction of its plain token).
#ifdef MAYA_USE_HIP
    static constexpr bool kWarmStart = false;
#else
    static constexpr bool kWarmStart = true;
#endif
    bool warm = getenv("IK2_DRAFT_START") ? atoi(getenv("IK2_DRAFT_START")) != 0 : kWarmStart;
    double learn = getenv("IK2_DRAFT_LEARN") ? std::max(0.0, atof(getenv("IK2_DRAFT_LEARN"))) : 16.0;
    bool live[2] = {false, false};   // (the rule above runs: greedy, sampled)
    bool split = false;              // (c[]: the windows alone - a window of the rule by position adds the drafter's step)
    uint64_t handed[2] = {0, 0};     // (the judged drafts at the handover)
    double wc(int b) const { return split ? c[b] + c_draft : c[b]; }
    bool learned(int s) const {
        double n = 0, low = 0;
        for (int b = 0; b < kCB; ++b) {
            n += QN[s][b];
            if (QN[s][b] < learn) low = std::max(low, QN[s][b]);
        }
        return n >= learn && n >= kCB * low;
    }
    // (a step of a request of kind s: true where the rule above chooses it)
    bool conf_live(int s) {
        if (!conf_on) return false;
        if (live[s]) return true;
        if (warm && !learned(s)) return false;
        live[s] = true;
        for (int b = 0; b < kCB; ++b) handed[s] += (uint64_t) (QN[s][b] + 0.5);
        if (!warm || split) return true;   // (no other start, or the costs are the rule's already)
        split = plain_meas = true;
        if (p_now > 0) c_plain = p_now;
        double r = 0;
        int n = 0;
        for (int b = 2; b <= kBlockMax; ++b)
            if (seen[b] >= 2) c[b] = std::max(c[b] - c_draft, 0.25 * c[b]), r += c[b] / prior[b], ++n;
        for (int b = 2; b <= kBlockMax; ++b)
            if (seen[b] < 2) c[b] = n ? prior[b] * r / n : prior[b] * c_plain / prior[1];
        return true;
    }
    // (the drafter's step is not free - on a PC bound by its memory bus a quarter of a token - so after drafts
    //  while the recent drafts lose time on balance (conf_net: the seconds a drafting step saved against plain
    //  tokens, no window: minus its own time - decayed) it rests after one that lost: 1, 2, 4 .. plain tokens,
    //  IK2_DRAFT_REST the most (0, the default: never - on a Radeon 8065S the rests lost more windows than they saved); a step that won halves the rest, a balance back above zero ends it.
    //  Text the drafter follows - code, lists, a long document's words - drafts at every step as before)
    int conf_back = 0, conf_wait = 0;
    double conf_net = 0;
    int conf_rest = getenv("IK2_DRAFT_REST") ? std::max(0, atoi(getenv("IK2_DRAFT_REST"))) : 0;
    // (a block of drafts is done - used up, or replaced: net the seconds it saved against plain tokens, its
    //  drafting paid.  While the blocks lose on balance the drafter rests between them - 4, 8 .. IK2_DRAFT_REST
    //  plain tokens (0, the default: never), twice as long after each block that lost, half after one that won - and a
    //  balance back above zero ends the rests.  The balance is kept within a drafter step's time either way, so
    //  that two or three blocks change the mode: plain prose is left at a plain token's speed within a few
    //  tokens, and code after it drafts again at its first block that pays)
    void block_done(double net) {
        conf_net = std::clamp(0.75 * conf_net + 0.25 * net, -c_draft, c_draft);
        // (a block that clearly paid - more than the drafter's step again: drafting at once, the rest's length
        //  a quarter but kept, so that one lucky block in prose costs one more block and not the climb again)
        if (net >= c_draft) conf_net = std::max(conf_net, 0.0);
        if (net >= c_draft) conf_back /= 4;
        else if (net > 0.5 * c_draft) conf_back /= 2;
        else if (net <= 0 && conf_net < 0) conf_back = std::min(std::max(4, conf_back * 2), std::max(4, conf_rest));
        conf_wait = resting() ? conf_back : 0;
        ++blocks, rests += conf_wait > 0;
    }
    uint64_t blocks = 0, rests = 0;
    bool resting() const { return conf_rest > 0 && conf_net < 0; }
    // (IK2_DRAFT_TRUST=1, off by default: the drafting judged by what the answer really ran at - every step, the
    //  drafter's steps that gave no window included - against plain tokens: over a stretch of kTrustN tokens and
    //  over the request's longer run (decayed, about seventy tokens).  Where both ran slower than plain tokens the
    //  drafter rests kTrustRest plain tokens, four times as long after each further stretch that lost, a stretch
    //  that clearly paid one level back.  Text the drafter follows on the whole never rests - one poor stretch in
    //  it is not a reason (the first try rested on those: a thinking answer lost 14%).  Each request starts clean.
    //  The decision only: the tokens are the same)
    static constexpr int kTrustN = 12, kTrustRest = 48;
    int trust_on = getenv("IK2_DRAFT_TRUST") ? atoi(getenv("IK2_DRAFT_TRUST")) : 0;
    double tr_t = 0, tr_T = 0, tr_lt = 0, tr_lT = 0;
    int tr_hold = 0, tr_level = 0, tr_strike = 0;
    uint64_t tr_rests = 0, tr_rested = 0;
    bool trust_skip() {
        if (tr_hold <= 0) return false;
        --tr_hold, ++tr_rested;
        return true;
    }
    void trust_add(double tokens, double secs) {
        if (!trust_on || c_plain <= 0 || secs <= 0) return;
        tr_t += tokens, tr_T += secs;
        tr_lt = 0.98 * tr_lt + tokens, tr_lT = 0.98 * tr_lT + secs;
        if (tr_t < kTrustN) return;
        const double gain = tr_t * c_plain / tr_T;   // (above 1: the stretch beat plain tokens)
        const double run = tr_lt * c_plain / tr_lT;  // (... the longer run)
        if (gain < 1.0 && run < 1.0 && tr_lt >= 20.0) {
            tr_hold = std::min(kTrustRest << (2 * tr_level), 768), tr_level = std::min(tr_level + 1, 2);
            ++tr_rests;
        } else if (gain > 1.05 && tr_level > 0) {
            --tr_level;
        }
        tr_t = tr_T = 0;
    }
    // (a step's worth in tokens over the answer's rate: a plain token's, and a new block's - what the recent new
    //  blocks' best windows were expected to give, less the drafter's step)
    double vf = 1.0;
    double plain_value() const { return 1.0 - lam() * c_plain; }
    double fresh_value() const { return vf - lam() * c_draft; }
    void note_fresh(double v) { vf = 0.8 * vf + 0.2 * v; }
    void conf_count(int B) { ++conf_steps, conf_plain += B == 1; }
    uint64_t conf_steps = 0, conf_plain = 0;
    int conf_idle = 0;   // (steps in a row whose drafts gave no window)
    static int cbin(float cf) {
        static const float e[kCB - 1] = {0.2f, 0.35f, 0.5f, 0.65f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
        int b = 0;
        while (b < kCB - 1 && cf >= e[b]) ++b;
        return b;
    }
    void judged(int B, int acc, const float* cf, int s) {   // (a window's drafts reached: kept or not, by bin and position)
        for (int j = 0; j + 1 < B && j <= acc; ++j) {
            const int b = cbin(cf[j]);
            const double k = j < acc ? 1.0 : 0.0;
            qn[s][j][b] = 0.995 * qn[s][j][b] + 1.0, qa[s][j][b] = 0.995 * qa[s][j][b] + k;
            QN[s][b] = 0.998 * QN[s][b] + 1.0, QA[s][b] = 0.998 * QA[s][b] + k;
        }
    }
    double q(int s, int j, float cf) const {
        const int b = cbin(cf);
        const double all = (QA[s][b] + 4.0 * cf) / (QN[s][b] + 4.0);
        return std::min(0.99, (qa[s][j][b] + 4.0 * all) / (qn[s][j][b] + 4.0));
    }
    // (the width that gives the most tokens over the answer's own recent rate L: expected tokens - L x its time -
    //  a step is worth what it adds at the rate the answer runs at, not its own ratio alone)
    double lam_t = 0, lam_T = 0;
    void lam_add(double tokens, double secs) { lam_t = 0.98 * lam_t + tokens, lam_T = 0.98 * lam_T + secs; }
    double lam() const { return lam_t > 8 && lam_T > 0 ? std::max(lam_t / lam_T, 1.0 / c_plain) : 1.0 / c_plain; }
    void note_draft(double td) { c_draft = c_draft > 0 ? 0.9 * c_draft + 0.1 * td : td; }
    int choose_conf(int K, const float* cf, int s) {   // K drafts with their confidences: the width (1: plain)
        int best = 1;
        const double L = lam();
        double vb = 1.0 - L * c_plain, e = 1.0, reach = 1.0;
        for (int b = 2; b <= K + 1 && b <= kBlockMax; ++b) {
            reach *= q(s, b - 2, cf[b - 2]), e += reach;
            const double v = e - L * c[b];
            if (v > vb) vb = v, best = b;
        }
        ++conf_steps;
        if (best == 1) ++conf_plain, ++conf_idle;
        else conf_idle = 0;
        return best;
    }
    // (choose_conf's width for K drafts and its worth v, nothing counted)
    int best_conf(int K, const float* cf, int s, double& v) const {
        int best = 1;
        const double L = lam();
        double e = 1.0, reach = 1.0;
        v = 1.0 - L * c_plain;
        for (int b = 2; b <= K + 1 && b <= kBlockMax; ++b) {
            reach *= q(s, b - 2, cf[b - 2]), e += reach;
            const double w = e - L * c[b];
            if (w > v) v = w, best = b;
        }
        return best;
    }
    // (the rests between blocks: plain tokens)
    bool conf_skip() {
        if (conf_wait > 0) return --conf_wait, true;
        return false;
    }
    void took_conf(int B, int acc, double tw, double td, const float* cf, int s) {
        took_width(B, tw);
        measured(B, acc, tw + td);
        lam_add(acc + 1, tw + td);
        S = decay * S + acc, F = decay * F + (acc < B - 1 ? 1 : 0);
        for (int j = 0; j + 1 < B && j <= acc; ++j)
            pn[j] = pos_decay * pn[j] + 1.0, pa[j] = pos_decay * pa[j] + (j < acc ? 1.0 : 0.0);
        judged(B, acc, cf, s);
        ++steps, drafted += B - 1, accepted += acc, ++hist[acc];
        plain_run = 0;
    }
    uint64_t offered() const { return drafted + l_drafted; }
    uint64_t kept() const { return accepted + l_accepted; }
};

bool g_lookup = false;   // the prompt lookup (src/spec/suffix_drafter): drafts copied from the text so far
// where a verify window runs: the resident path, and the offload path's mode A with the window's staging (g_off_draft)
// - on two GPUs too (GPU 1's share of the exact window: two_send_win)
inline bool spec_path() {
    return g_block && (g_fast || (g_off && g_off_draft && !g_lane && !g_kv_streaming && (!g_two.on || g_block_exact) &&
                                  !g_offs.wstage.empty()));
}

// VRAM drafting takes beside the model (the plan's check that it changes nothing): the window's records (every
// visit's four convs, for rollback_block) and buffers, whichever drafts; with the drafter (path) its weights (the
// file's: BF16 in mtp.safetensors, the layers' matrices Q8_0 in a GGUF), its fold through the head (FP16 [256][n_rows]
// and a bias), its layer without a window's context (FP16 K and V, 8 heads of 128: 4 KiB a position, IK2_DRAFT_CTX's
// positions), its windowed layers' rings (F32, 2048 positions: Inkling-2-Mini's drafter 2, Small's 4), its
// attention's partials (not a context's size: its logits stay in shared memory) and the target's taps (4 rows of a
// chunk, F32).  (The fold reads a Q8_0 head a chunk at a time - no FP16 copy of it; an FP16 head is the model's
// own.)  tools/ik2_fit.py's draft_gib has the same figures.
size_t draft_room(const std::string& path, int ctx, int chunk, const Config& c, int n_rows, bool kv8 = false) {
    const size_t C = c.C, KD = (size_t) c.KV * c.D;
    size_t b = (size_t) c.n_visit * (2 * KD + 2 * C) * (3 + 8) * 4 + ((size_t) 16 << 20);
    if (path.empty()) return b;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const size_t file = f ? (size_t) f.tellg() : ((size_t) 640 << 20);
    const size_t rings = c.C == 2304 ? 2 : 4, heads = c.C == 2304 ? 24 : 48;
    b += file + (size_t) n_rows * 258 * 2 + (size_t) ik2::draft::context_rows(ctx) * (kv8 ? 2048 : 4096) +
         rings * 2048 * 8 * 128 * 8 + k::draft_attn_scratch((int) heads) * 4 +
         (size_t) 4 * std::max(chunk, 8) * C * 4 + ((size_t) 32 << 20);
    return b;
}

// A window's sampled token of a position: the token of the most log-probability plus its noise (k::gumbel_noise of
// the request's salt, the position and the token) - a sample of dist exactly (the Gumbel-max trick; the lower token
// of equal sums).  The drafter draws its draft of the position with the same noise over its own logits, so the two
// agree wherever the drafter's distribution is close to the model's - not only where the model's best token has the
// probability to be taken (a draft that was the drafter's best token was kept with the model's probability of it:
// 60% of the drafts of a code answer at temperature 1, where a greedy one keeps 65%).
int gumbel_pick(const std::vector<std::pair<int, double>>& dist, uint64_t salt, int pos) {
    float best = -INFINITY;
    int tok = dist.empty() ? 0 : dist[0].first;
    for (const auto& e : dist) {
        if (e.second <= 0) continue;
        const float v = std::log((float) e.second) + k::gumbel_noise(salt, pos, e.first);
        if (v > best || (v == best && e.first < tok)) best = v, tok = e.first;
    }
    return tok;
}
// a sampled step's pick at a drafted position: the draft with the target's probability of it, else the target's
// distribution without it - the target's own distribution, whatever drafted (speculative sampling with a point-mass
// draft).  accepted: the draft was kept.
int spec_pick(const std::vector<std::pair<int, double>>& dist, int draft, std::mt19937_64& rng, bool& accepted) {
    double pd = 0;
    for (const auto& e : dist)
        if (e.first == draft) pd = e.second;
    accepted = std::uniform_real_distribution<double>(0, 1)(rng) < pd;
    return accepted ? draft : sample_from(dist, rng, draft);
}

double g_sp_draft = 0, g_sp_block = 0, g_sp_tail = 0;   // IK2_SPEC_PROF: a step's drafting, window and the rest, s
uint64_t g_sp_n = 0;
std::string g_sp_seq;   // (a step's width and kept drafts, "5:4 5:0 ...")
// (IK2_DRAFT_COUPLE=0: a sampled window's drafts the drafter's best tokens, kept with the model's probability of them)
const bool g_draft_couple = !(getenv("IK2_DRAFT_COUPLE") && !std::atoi(getenv("IK2_DRAFT_COUPLE")));
int g_window_check = 0;                       // IK2_WINDOW_CHECK: windows still to check against fast_token
uint64_t g_window_rows = 0, g_window_same = 0;   // (rows checked, rows the same to the bit)

// (IK2_DRAFT_REUSE: 1 a block of drafts used to its end and the rests between blocks in greedy requests, 2 in
//  sampled ones too, 0 - the default - never: with them on, the standard speed test's three answers (text the
//  drafter follows a little) ran about a tenth slower than without them.  Measured on a Radeon 8065S at temperature 1: the drafts after a sampled token the
//  block did not expect are kept less - 62% against a new block's 82% - and code, tables and thinking lost 7-10%)
const int g_draft_reuse = getenv("IK2_DRAFT_REUSE") ? std::atoi(getenv("IK2_DRAFT_REUSE")) : 0;
FILE* g_spec_log = nullptr;   // IK2_SPEC_LOG=FILE (measurement): a line a step - see docs/SETTINGS.md

// The drafter's K drafts after the anchor at position P (dr) and its probability of each (cf; -1: none given).
void spec_drafts(Model& M, ik2::draft::Drafter* drafter, int anchor, int P, int K, const SampleCfg& sc, int* dr,
                 float* cf, double* t_draft) {
    const Config& c = M.c;
    const double t0 = now();
    static float *raw = nullptr, *anchor_h = nullptr;
    if (!raw) raw = dalloc<float>(c.C), anchor_h = dalloc<float>(c.C);
    embed_row(M, anchor, raw, anchor_h);
    ik2::draft::Noise nz;
    // (the drafter is less sure than the model where the model is sure: its logits over a share of the temperature,
    //  IK2_DRAFT_COUPLE_T, so that its draws stay on the model's token there - any draft leaves the model's draw exact)
    static const double couple_t = getenv("IK2_DRAFT_COUPLE_T") ? std::atof(getenv("IK2_DRAFT_COUPLE_T")) : 1.0;
    nz.salt = sc.salt, nz.inv_temp = sc.temp > 0 ? (float) (1.0 / (sc.temp * couple_t)) : 0.0f, nz.cap = c.logit_cap;
    drafter_propose(drafter, anchor, anchor_h, P, g_draft_head16, c.n_rows, c.n_vocab, dr, K,
                    sc.temp > 0 && g_draft_couple ? &nz : nullptr, cf);
    if (t_draft) *t_draft += now() - t0;
    g_sp_draft += now() - t0;
}

// One speculative step: the anchor (the last chosen token, not run yet) at position P, B - 1 drafts after it, the B
// verified as one window.  next: the tokens chosen after the anchor - the accepted drafts and the target's own next
// token (the last: not run yet, the next step's anchor), cut after a stop token.  The anchor and next but its last
// are then in the cache, the convs' histories taken back to them and the drafter's context written for them.
// given: the B - 1 drafts from elsewhere (the prompt lookup's), else the drafter's.  t_draft: the drafter's seconds.
void spec_step(Model& M, ik2::draft::Drafter* drafter, int anchor, int P, int B, const SampleCfg& sc,
               const std::vector<int>& stops, std::vector<int>& next, const int* given = nullptr,
               double* t_draft = nullptr, const float* given_cf = nullptr, float* cf_out = nullptr) {
    // (given with given_cf: the drafter's drafts, made before the width was chosen - spec_drafts.  cf_out: the
    //  probabilities of the drafts made here, -1 where the drafter gives none)
    const Config& c = M.c;
    int dr[kBlockMax];
    float cf[kBlockMax];
    for (int j = 0; j < kBlockMax; ++j) cf[j] = given_cf ? given_cf[j] : -1.0f;
    if (given) {
        for (int j = 0; j + 1 < B; ++j) dr[j] = given[j];
    } else {
        spec_drafts(M, drafter, anchor, P, B - 1, sc, dr, cf, t_draft);
        if (cf_out)
            for (int j = 0; j < kBlockMax; ++j) cf_out[j] = cf[j];
    }
    const bool looked_up = given && !given_cf;
    std::vector<int> log_picks;
    const double t_sp0 = now();
    double t_sp1 = t_sp0;
    int tk[kBlockMax];
    tk[0] = anchor;
    for (int j = 1; j < B; ++j) tk[j] = dr[j - 1];
    next.clear();
    std::vector<float> lo;
    if (g_window_check > 0) {   // (IK2_WINDOW_CHECK=n: the first n windows against the one-token path, logit for logit)
        --g_window_check;
        std::vector<float> lb, lt;
        fast_block(M, tk, B, P, OutMode::kLogits, lb, nullptr);
        block_rollback(0);
        for (int j = 0; j < B; ++j) fast_token(M, tk[j], P + j, OutMode::kLogits, lt, nullptr);
        int same = 0;
        double mx = 0;
        for (int j = 0; j < B; ++j) {
            const float *a = lb.data() + (size_t) j * c.n_vocab, *b = lt.data() + (size_t) j * c.n_vocab;
            same += !std::memcmp(a, b, (size_t) c.n_vocab * 4);
            for (int v = 0; v < c.n_vocab; ++v) mx = std::max(mx, (double) std::fabs(a[v] - b[v]));
        }
        g_window_rows += B, g_window_same += same;
        std::fprintf(stderr, "window check: %d tokens at %d, %d of %d rows the one-token path's to the bit "
                     "(max |dlogit| %.3g)\n", B, P, same, B, mx);
        block_rollback(0);   // (and the window again: its records and the drafter's taps)
    }
    if (sc.temp <= 0) {
        std::vector<int> g;
        fast_block(M, tk, B, P, OutMode::kArgmax, lo, &g);
        t_sp1 = now();
        int n = 0;
        while (n < B - 1 && dr[n] == g[n]) ++n;
        if (g_spec_log) log_picks = g;
        for (int j = 0; j < n; ++j) next.push_back(dr[j]);
        next.push_back(g[n]);
    } else {
        // the drafts are the drafter's argmax (a point mass): accept draft d with the target's probability of it,
        // else sample the target's distribution without d - the target's distribution exactly
        fast_block(M, tk, B, P, OutMode::kCand, lo, nullptr);
        for (int j = 0; j < B; ++j) {
            std::vector<std::pair<float, int>> cd;
            if (!block_cands(M, j, cd)) {   // (more candidates than kept: the row's logits)
                std::vector<float> row((size_t) c.n_vocab);
                CU(cudaMemcpy(row.data(), dev_work(0).logits + (size_t) j * c.n_rows, (size_t) c.n_vocab * 4,
                              cudaMemcpyDeviceToHost));
                cd.resize(c.n_vocab);
                for (int v = 0; v < c.n_vocab; ++v) cd[v] = {row[v], v};
            }
            const auto dist = sample_dist(cd, sc);
            if (g_draft_couple) {   // (the position's token, drawn with its noise; a draft is kept where it is that token)
                const int tok = gumbel_pick(dist, sc.salt, P + j + 1);
                next.push_back(tok);
                if (j == B - 1 || tok != dr[j]) break;
                continue;
            }
            if (j == B - 1) {
                next.push_back(sample_from(dist, *sc.rng));
                break;
            }
            bool kept = false;
            next.push_back(spec_pick(dist, dr[j], *sc.rng, kept));
            if (!kept) break;
        }
    }
    for (size_t j = 0; j + 1 < next.size(); ++j)   // (a stop among the accepted: it is the last)
        if (std::find(stops.begin(), stops.end(), next[j]) != stops.end()) {
            next.resize(j + 1);
            break;
        }
    const int m = (int) next.size();   // (the anchor and next[0 .. m - 2] are kept: m positions)
    if (m < B) block_rollback(m);
    if (drafter) {   // (its context for the kept positions, whichever drafted)
        drafter_write_context(drafter, g_taps, g_taps_ld, 0, m, P);
        drafter_set_f_rnn(drafter, g_taps, g_taps_ld, m - 1);
    }
    static const bool sp_prof = getenv("IK2_SPEC_PROF") && std::atoi(getenv("IK2_SPEC_PROF"));
    if (sp_prof) {   // (the tail waited for: the rollback and the drafter's context)
        CU(cudaStreamSynchronize(g_s));
        g_sp_block += t_sp1 - t_sp0, g_sp_tail += now() - t_sp1, ++g_sp_n;
        g_sp_seq += std::to_string(B) + ":" + std::to_string(m - 1) + (looked_up ? "L " : " ");
    }
    if (g_spec_log) {   // W position width source anchor kept | draft:confidence .. | the model's tokens ..
        if (log_picks.empty()) log_picks = next;
        std::fprintf(g_spec_log, "W %d %d %c %d %d |", P, B, looked_up ? 'L' : given ? 'C' : 'M', anchor, m - 1);
        for (int j = 0; j + 1 < B; ++j) std::fprintf(g_spec_log, " %d:%.4f", dr[j], cf[j]);
        std::fprintf(g_spec_log, " |");
        for (int t : log_picks) std::fprintf(g_spec_log, " %d", t);
        std::fprintf(g_spec_log, "\n");
    }
}

void forward(Model& M, const int* tok, int T, int pos0, bool all_logits, OutMode out_mode, const std::string& dump,
             std::vector<float>& logits_out, std::vector<int>* argmax_out, double& t_exp) {
    const Config& c = M.c;
    const int C = c.C;
    lend_check(M, pos0 + T);
    if ((g_fast || g_off) && T == 1 && dump.empty() && !g_prof && !g_rec && !g_trace && g_pop.empty() &&
        g_img.at(pos0) < 0) {
        fast_token(M, tok[0], pos0, out_mode, logits_out, argmax_out);
        return;
    }
    lane_tune_break();   // (a prompt's chunk: no token's time runs over it)
    // (IK2_PFX_WIN=1, off by default: a prompt of 2 .. 96 tokens through the verify windows, 8 tokens a window - a
    //  window's rows are the one-token path's to the bit, its dense weights read once for its tokens.  On a PC bound
    //  by its memory bus the chunk path below reads such a prompt no faster than it decodes (measured on a
    //  Radeon 8065S).  The drafter's taps: a window leaves its own in rows 0 .. n - 1, moved here to the chunk's rows)
    static const int pfx_win = getenv("IK2_PFX_WIN") ? std::atoi(getenv("IK2_PFX_WIN")) : 0;
    if (pfx_win && T >= 2 && T <= 96 && !all_logits && spec_path() && g_block_exact && dump.empty() && !g_prof &&
        !g_rec && !g_trace && g_pop.empty() && (!g_taps || T + kBlockMax <= g_taps_ld) && !M.V.empty() &&
        M.V[0].rec_old[0] && M.V[0].rec_x[0]) {
        bool img = false;
        for (int t = 0; t < T; ++t) img = img || g_img.at(pos0 + t) >= 0;
        if (!img) {
            OutMode om = out_mode;
            if (om == OutMode::kCand) om = OutMode::kLogits, g_cand.n = -1;   // (as below: the logits)
            const int ntap = g_final_tap + 1;
            const size_t pl = (size_t) g_taps_ld * C;
            for (int a = 0; a < T; a += kBlockMax) {
                const int n = std::min(kBlockMax, T - a);
                const bool last = a + n >= T;
                std::vector<float> lo;
                std::vector<int> am;
                fast_block(M, tok + a, n, pos0 + a, last ? om : OutMode::kNone, lo, &am);
                if (g_taps && T > kBlockMax)   // (the first window's rows wait past the chunk's)
                    for (int tp = 0; tp < ntap; ++tp)
                        CU(cudaMemcpyAsync(g_taps + tp * pl + (size_t) (a ? a : T) * C, g_taps + tp * pl,
                                           (size_t) n * C * 4, cudaMemcpyDeviceToDevice, g_s));
                if (last && om == OutMode::kArgmax) argmax_out->assign(1, am.back());
                if (last && om == OutMode::kLogits) logits_out.insert(logits_out.end(), lo.end() - c.n_vocab, lo.end());
            }
            if (g_taps && T > kBlockMax)
                for (int tp = 0; tp < ntap; ++tp)
                    CU(cudaMemcpyAsync(g_taps + tp * pl, g_taps + tp * pl + (size_t) T * C, (size_t) kBlockMax * C * 4,
                                       cudaMemcpyDeviceToDevice, g_s));
            return;
        }
    }
    wl_back(M);   // (the work buffers' rows are this chunk's)
    if (T > 1) note_ctx(tok, T);   // (a prompt's tokens: the drafter's context rows)
    if (T > 1 && !(T <= 8 && g_group && g_group_attn)) kv_swing(M, true, pos0);   // (run_layer_attn's staged chunks)
    if (out_mode == OutMode::kCand) out_mode = OutMode::kLogits, g_cand.n = -1;   // (this path: the logits)
    use_dev(M.L[0].dev);
    off_keep_sync(c.E);
    Work* Wp = &dev_work(g_cur);
    ExpertCache* ECp = &dev_cache(g_cur);
#define W (*Wp)
#define EC (*ECp)
    // (the offload path: a prompt streams its experts through the cache without pushing the tier out - the slot
    //  it takes is the one it took last, evict_scan; IK2_SCAN=0: the usual order)
    if (g_off) EC.scan = T > 1 && !(getenv("IK2_SCAN") && !std::atoi(getenv("IK2_SCAN")));
    // the embedding rows, normed (pinned host staging, no stream sync needed)
    {
        const size_t rb = embd_row_bytes(M.embd_type, C);
        for (int t = 0; t < T; ++t)
            embd_decode(M.embd_type, M.embd + (size_t) tok[t] * rb, C, W.emb_h + (size_t) t * C);
        CU(cudaMemcpyAsync(W.tmp, W.emb_h, (size_t) T * C * 4, cudaMemcpyHostToDevice, g_s));
        k::rms(W.tmp, M.embd_norm, T, C, c.eps, W.h, g_s);
        place_pictures(W.h, T, pos0, C, g_s);
        for (int t = 0; t < T; ++t) W.pos_h[t] = pos0 + t;
        CU(cudaMemcpyAsync(W.pos, W.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    }
    int nb = 0;
    const size_t TC = (size_t) T * C;
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    auto dump_f = [&](const std::string& name, const float* d, size_t n) {
        if (dump.empty()) return;
        std::vector<float> h(n);
        CU(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
        FILE* f = std::fopen((dump + "/" + name + ".f32").c_str(), "wb");
        if (!f) die("cannot write in " + dump);
        std::fwrite(h.data(), 4, n, f);
        std::fclose(f);
    };

    int nb_pre = 0, n_bank = 0;   // (a looped core: the blocks before it, the states of the pass before's bank)
    // (the split: a prompt's pass here - more tokens than a verify window - gives its layers' experts to every GPU as
    //  forward_prefill_sup's do (pfx_plan): a short prompt no longer streams the other GPUs' experts and the ones in
    //  host memory through GPU 0's link alone; the same bits, pfx_take)
    struct PfxPass {
        bool was;
        explicit PfxPass(bool on) : was(g_pfx_pass) { g_pfx_pass = on || was; }
        ~PfxPass() { g_pfx_pass = was; }
    } pfx_pass(T > kTwoWin && !(getenv("IK2_PFX_SHORT") && !std::atoi(getenv("IK2_PFX_SHORT"))));
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;   // (the layer: its weights, its experts in the cache; the state is the visit's)
        Layer& Ly = bind_visit(M, vis);
        if (Ly.dev != g_cur) {   // the next GPU's layers: the stream and the block states go along
            const int from = g_cur;
            Work& F = dev_work(from);
            Work& Tn = dev_work(Ly.dev);
            CU(cudaStreamSynchronize(g_dev[from].s));
            CU(cudaMemcpyPeer(Tn.h, Ly.dev, F.h, from, TC * 4));
            for (int i = 0; i < nb; ++i)
                CU(cudaMemcpyPeer(Tn.blocks + (size_t) i * Tn.blk_ld * C, Ly.dev, F.blocks + (size_t) i * F.blk_ld * C,
                                  from, TC * 4));
            CU(cudaMemcpyPeer(Tn.pos, Ly.dev, F.pos, from, (size_t) T * 4));
            // A hop inside a looped core's later pass: the layers over there read their messages from the pass before's
            // bank, filled on this GPU - it goes along too (#1107). (lp_pre is written and read at core0 only.)
            if (c.n_pass > 1 && M.V[vis].pass > 0 && n_bank > 0)
                CU(cudaMemcpyPeer(Tn.lp_bank, Ly.dev, F.lp_bank, from, (size_t) n_bank * TC * 4));
            use_dev(Ly.dev);
            Wp = &dev_work(g_cur);
            ECp = &dev_cache(g_cur);
        }
        g_pf.start();
        // A looped core.  Its first pass: the stream it is given is kept.  A later pass starts again from that stream
        // and the blocks before the core, and reads the pass before through messages: that pass's bank is the blocks
        // it added after its first (the first is the kept stream) and its final stream.
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, blk(i), TC * 4, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, TC * 4, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
            }
        }
        if (M.V[vis].pass > 0) {   // the layer's messages: q's, k's, v's, the MoE's
            k::ResStates st{};
            for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * TC;
            // (two queries a launch: the kernel takes at most three)
            k::attn_res(st, n_bank, Ly.lp_query, 2, T, C, 1e-6f, W.lp_msg, g_s);
            k::attn_res(st, n_bank, Ly.lp_query + (size_t) 2 * C, 2, T, C, 1e-6f, W.lp_msg + 2 * TC, g_s);
            msg = W.lp_msg;
        }
        // (the drafter's taps: the stream at the start of layers 5, 11, .., 41 - and of a looped model's visits 5, 23
        // and 41, its mtp_config's target_layer_ids)
        if (g_taps) {
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        }
        run_layer_attn(M, Ly, l, T, pos0, W.h, W.pos, nb, 0, W.r, W, msg);
        dump_f("blk." + std::to_string(vis) + ".attn_out", W.r, TC);
        if (l % c.block == 0) ++nb;
        // the MoE
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {   // (its message gates the input before the norm)
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq, msg + (size_t) 3 * TC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq};
                loop_gates_chunk(W, &gt, 1, T, C, c.rank, 1e-6f);
                k::rms_f16(W.xq, Ly.ffn_norm, T, C, c.eps, W.x16, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm;
                outs.y16[0] = W.x16;
                outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        g_pf.lap(Ly.sliding ? g_pf.attn_swa : g_pf.attn);
        gemm16(Ly.router16, c.E, C, W.x16, T, W.rlog, c.E);
        const int S = T * c.K;
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route(W.rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        CU(cudaMemcpyAsync(W.route_h, W.route_d, (size_t) S * 8, cudaMemcpyDeviceToHost, g_s));
        const bool cpu_lane = g_cpu && g_overlap && !g_prof && T <= 8 && Ly.ty[0] == k::kNVFP4 &&
                              Ly.ty[1] == k::kNVFP4 && Ly.ty[2] == k::kNVFP4;
        if (cpu_lane) CU(cudaMemcpyAsync(W.x_h, W.xq, TC * 4, cudaMemcpyDeviceToHost, g_s));
        CU(cudaStreamSynchronize(g_s));
        const int* top = W.route_h;
        const float* w = (const float*) (W.route_h + S);
        pop_count(l, top, S);
        g_pf.lap(g_pf.route);
        if (!dump.empty()) {   // the experts picked, [T][K] int32 (compare with the reference's blk.L.picks)
            FILE* f = std::fopen((dump + "/blk." + std::to_string(vis) + ".picks.i32").c_str(), "wb");
            if (f) std::fwrite(top, 4, (size_t) S, f), std::fclose(f);
        }
        if (g_trace) {
            const int hdr[3] = {l, T, c.K};
            std::fwrite(hdr, 4, 3, g_trace);
            std::fwrite(top, 4, S, g_trace);
        }
        if (g_tp && T == 1 && g_overlap && !g_prof) {   // tensor-parallel experts, one token
            const double te0 = now();
            const int F = c.F, Fd = F / 2, Cd = C / 2;
            CU(cudaEventRecord(g_ep_x, g_dev[0].s));
            const uint8_t* canon[2][16];
            // (1) each GPU: its halves in (hits run first), its half of h for every pick into tp_h (row = the pick)
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                ExpertCache& Ed = dev_cache(d);
                const uint64_t tick = ++Ed.tick;
                int ord[16], nhit = 0, nmis = 0, mis[16];
                for (int i = 0; i < S; ++i) {
                    bool missed = false;
                    canon[d][i] = Ed.get(Ly, l, top[i], tick, g_cs, &missed, true, false);
                    if (missed) mis[nmis++] = i;
                    else ord[nhit++] = i;
                }
                for (int j = 0; j < nmis; ++j) ord[nhit + j] = mis[j];
                CU(cudaEventRecord(g_ep_cp[d], g_cs));
                const int ps = Wd.pack_slot;
                Wd.pack_slot = (Wd.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = Wd.pack_h[ps];
                uint8_t* pk_d = Wd.pack_d[ps];
                const uint8_t* blob[16];
                int zeros[16] = {}, orow[16];
                float sgv[16], suv[16];
                for (int j = 0; j < S; ++j) {
                    const int i = ord[j], e = top[i];
                    blob[j] = canon[d][i], orow[j] = i;
                    sgv[j] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                    suv[j] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                }
                std::memcpy(pk, blob, S * sizeof(void*));
                std::memcpy(pk + 512, zeros, S * 4);
                std::memcpy(pk + 768, orow, S * 4);
                std::memcpy(pk + 1024, sgv, S * 4);
                std::memcpy(pk + 1280, suv, S * 4);
                std::memcpy(pk + 1536, canon[d], S * sizeof(void*));
                CU(cudaMemcpyAsync(pk_d, pk, 1600, cudaMemcpyHostToDevice, g_s));
                const auto* pb = (const uint8_t* const*) pk_d;
                const int* ptk = (const int*) (pk_d + 512);
                const int* por = (const int*) (pk_d + 768);
                const float* psg = (const float*) (pk_d + 1024);
                const float* psu = (const float*) (pk_d + 1280);
                if (d == 1) {
                    CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
                    CU(cudaMemcpyPeerAsync(Wd.xq, 1, dev_work(0).xq, 0, (size_t) C * 4, g_s));
                }
                size_t o, b0g;
                tp_part(Ly, d, 0, o, b0g);
                for (int part = 0; part < 2; ++part) {
                    const int p0 = part ? nhit : 0, m = part ? nmis : nhit;
                    if (part) CU(cudaStreamWaitEvent(g_s, g_ep_cp[d], 0));
                    if (!m) continue;
                    k::experts_gate_up_swiglu_rows(pb + p0, ptk + p0, m, Ly.ty[0], Ly.ty[1], b0g, Wd.xq, C, Fd,
                                                   psg + p0, psu + p0, c.gate_cap, c.up_cap, Wd.tp_h + (size_t) d * Fd,
                                                   por + p0, F, g_s);
                }
                CU(cudaEventRecord(g_tp_h[d], g_s));
                Wd.tp_pk = pk_d;
            }
            // (2) each GPU: the other's half of h in, its rows of down; GPU 1's rows to GPU 0, combined there
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                const Work& O = dev_work(1 - d);
                CU(cudaStreamWaitEvent(g_s, g_tp_h[1 - d], 0));
                CU(cudaMemcpy2DAsync(Wd.tp_h + (size_t) (1 - d) * Fd, (size_t) F * 2, O.tp_h + (size_t) (1 - d) * Fd,
                                     (size_t) F * 2, (size_t) Fd * 2, S, cudaMemcpyDefault, g_s));
                size_t o, b0g, b1u;
                tp_part(Ly, d, 0, o, b0g);
                tp_part(Ly, d, 1, o, b1u);
                k::experts_down((const uint8_t* const*) (Wd.tp_pk + 1536), S, Ly.ty[2], b0g + b1u, Wd.tp_h, Cd, F,
                                Wd.y32, g_s);
                if (d == 1) {
                    CU(cudaMemcpyPeerAsync(dev_work(0).y32 + (size_t) 8 * C, 0, Wd.y32, 1, (size_t) S * Cd * 4, g_s));
                    CU(cudaEventRecord(g_ep_done, g_s));
                }
            }
            CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
            {
                const int ps = W.pack_slot;
                W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = W.pack_h[ps];
                uint8_t* pk_d = W.pack_d[ps];
                int id[16];
                float wt[16];
                for (int i = 0; i < S; ++i) {
                    id[i] = i;
                    wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][top[i]]);
                }
                std::memcpy(pk + 768, id, S * 4);
                std::memcpy(pk + 1536, wt, S * 4);
                CU(cudaMemcpyAsync(pk_d + 768, pk + 768, 1024, cudaMemcpyHostToDevice, g_s));
                k::moe_combine_f32(W.y32, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), 1, c.K, Cd, W.tmp,
                                   false, g_s);
                k::moe_combine_f32(W.y32 + (size_t) 8 * C, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), 1,
                                   c.K, Cd, W.tmp + Cd, false, g_s);
            }
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            conv_write(W.tmp, Ly.h_mlp, Ly.sc_mlp, T, C, W.r, W.h);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        if (g_ep && T == 1 && g_overlap && !g_prof) {
            const double te0 = now();
            const int F = c.F;
            int row_of[16], n_d[2] = {0, 0};
            const uint8_t* blob_d[2][16];
            float sg_d[2][16], su_d[2][16];
            int dev_of[16];
            for (int i = 0; i < S; ++i) dev_of[i] = ep_owner(l, top[i]);
            // GPU 1 first (it has the farther to go): x over, its picks (hits first, then the copied ones), y back
            CU(cudaEventRecord(g_ep_x, g_dev[0].s));
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                ExpertCache& Ed = dev_cache(d);
                const uint64_t tick = ++Ed.tick;
                int hit[16], mis[16], nhit = 0, nmis = 0;
                const uint8_t* where[16];
                for (int i = 0; i < S; ++i) {
                    if (dev_of[i] != d) continue;
                    bool missed = false;
                    where[i] = Ed.get(Ly, l, top[i], tick, g_cs, &missed, true, false);
                    (missed ? mis[nmis++] : hit[nhit++]) = i;
                }
                CU(cudaEventRecord(g_ep_cp[d], g_cs));
                int n = 0;
                for (int pass = 0; pass < 2; ++pass)
                    for (int j = 0; j < (pass ? nmis : nhit); ++j) {
                        const int i = pass ? mis[j] : hit[j], e = top[i];
                        blob_d[d][n] = where[i];
                        sg_d[d][n] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                        su_d[d][n] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                        row_of[i] = n++;
                    }
                n_d[d] = n;
                if (d == 1) CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
                if (!n) continue;
                const int ps = Wd.pack_slot;
                Wd.pack_slot = (Wd.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = Wd.pack_h[ps];
                uint8_t* pk_d = Wd.pack_d[ps];
                const int zeros[16] = {};
                std::memcpy(pk, blob_d[d], n * sizeof(void*));
                std::memcpy(pk + 512, zeros, n * 4);
                std::memcpy(pk + 1024, sg_d[d], n * 4);
                std::memcpy(pk + 1280, su_d[d], n * 4);
                CU(cudaMemcpyAsync(pk_d, pk, 1536, cudaMemcpyHostToDevice, g_s));
                const auto* pb = (const uint8_t* const*) pk_d;
                const int* ptk = (const int*) (pk_d + 512);
                const float* psg = (const float*) (pk_d + 1024);
                const float* psu = (const float*) (pk_d + 1280);
                if (d == 1) CU(cudaMemcpyPeerAsync(Wd.xq, 1, dev_work(0).xq, 0, (size_t) C * 4, g_s));
                for (int part = 0; part < 2; ++part) {
                    const int p0 = part ? nhit : 0, m = part ? nmis : nhit;
                    if (part) CU(cudaStreamWaitEvent(g_s, g_ep_cp[d], 0));
                    if (!m) continue;
                    k::experts_gate_up_swiglu(pb + p0, ptk + p0, m, Ly.ty[0], Ly.ty[1], Ly.eb[0], Wd.xq, C, F, psg + p0,
                                              psu + p0, c.gate_cap, c.up_cap, Wd.h16 + (size_t) p0 * F, g_s);
                    k::experts_down(pb + p0, m, Ly.ty[2], Ly.eb[0] + Ly.eb[1], Wd.h16 + (size_t) p0 * F, C, F,
                                    Wd.y32 + (size_t) p0 * C, g_s);
                }
                if (d == 1) {
                    CU(cudaMemcpyPeerAsync(dev_work(0).y32 + (size_t) 8 * C, 0, Wd.y32, 1, (size_t) n * C * 4, g_s));
                    CU(cudaEventRecord(g_ep_done, g_s));
                }
            }
            // on GPU 0 (current): the combine over both GPUs' rows (GPU 1's from row 8)
            if (n_d[1]) CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
            {
                const int ps = W.pack_slot;
                W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = W.pack_h[ps];
                uint8_t* pk_d = W.pack_d[ps];
                int id[16];
                float wt[16];
                for (int i = 0; i < S; ++i) {
                    id[i] = (dev_of[i] ? 8 : 0) + row_of[i];
                    wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][top[i]]);
                }
                std::memcpy(pk + 768, id, S * 4);
                std::memcpy(pk + 1536, wt, S * 4);
                CU(cudaMemcpyAsync(pk_d + 768, pk + 768, 1024, cudaMemcpyHostToDevice, g_s));
                k::moe_combine_f32(W.y32, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), T, c.K, C, W.tmp,
                                   false, g_s);
            }
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            conv_write(W.tmp, Ly.h_mlp, Ly.sc_mlp, T, C, W.r, W.h);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
#ifdef IK2_EXL3
        // (an EXL3 pack, every expert in VRAM, a short prompt: each token's picks through the one-token kernels - an
        //  expert's trellis read per pick instead of decoding every expert a visit touches to FP16 for a few tokens;
        //  a 64-token prompt's experts were 0.3 s of FP16 decodes.  Its sums are the token path's)
        if (g_fast && T <= 64 && S <= W.rg_slots && !Ly.tab_h.empty() && Ly.ty[0] == kEXL3 &&
            (size_t) S * 16 <= W.rg_bytes) {   // (a token here too: IK2_PROF, a picture's rows, a dump of one token)
            const double te0 = now();
            const size_t o_wt = (size_t) S * 8, o_id = o_wt + (size_t) S * 4;
            auto** pb = (const uint8_t**) W.rg_h;
            float* wt = (float*) (W.rg_h + o_wt);
            int* id = (int*) (W.rg_h + o_id);
            for (int i = 0; i < S; ++i) pb[i] = Ly.tab_h[top[i]], wt[i] = w[i], id[i] = i;
            CU(cudaMemcpyAsync(W.rg_d, W.rg_h, o_id + (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            for (int t = 0; t < T; ++t)
                exl3_experts(Ly, c, (const uint8_t* const*) W.rg_d + (size_t) t * c.K, W.xq + (size_t) t * C,
                             W.y32 + (size_t) t * c.K * C, g_s);
            k::moe_combine_f32(W.y32, (const int*) (W.rg_d + o_id), (const float*) (W.rg_d + o_wt), T, c.K, C, W.tmp,
                               false, g_s);
            g_pf.lap(g_pf.experts);
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            conv_write(W.tmp, Ly.h_mlp, Ly.sc_mlp, T, C, W.r, W.h);
            g_pf.lap(g_pf.rest);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
#endif
#ifdef MAYA_USE_HIP   // (AMD, the offload path: a short prompt the resident path's way too - its sums are other bits there
                      //  than the matrix cores'; a tier expert read in VRAM, the others where they are pinned)
        const bool rg_off = g_off && !g_offs.tab;
#else
        const bool rg_off = false;
#endif
        if ((g_fast || rg_off) && T > 1 && S <= W.rg_slots && (rg_off || !Ly.tab_h.empty()) && Ly.ty[0] != kEXL3) {
            // Every expert in VRAM and a prompt of a few tokens (a chat turn): the experts straight over their
            // blocks, an expert's blocks read once for up to kGroupMax of the tokens that picked it.  (The GEMM path
            // below decodes a whole expert to FP16 for the two or three tokens it has: a 47-token prompt took 0.34 s.)
            const double te0 = now();
            const int GM = W.rg_groups;
            const size_t o_n = (size_t) GM * 8, o_tok = o_n + (size_t) GM * 4, o_row = o_tok + (size_t) GM * k::kGroupMax * 4,
                         o_sg = o_row + (size_t) GM * k::kGroupMax * 4, o_su = o_sg + (size_t) W.rg_slots * 4,
                         o_wt = o_su + (size_t) W.rg_slots * 4, o_id = o_wt + (size_t) W.rg_slots * 4;
            auto** gb = (const uint8_t**) W.rg_h;
            int *gn = (int*) (W.rg_h + o_n), *gtok = (int*) (W.rg_h + o_tok), *grow = (int*) (W.rg_h + o_row);
            float *sg = (float*) (W.rg_h + o_sg), *su = (float*) (W.rg_h + o_su), *wt = (float*) (W.rg_h + o_wt);
            int* id = (int*) (W.rg_h + o_id);
            if (++W.stamp == 0) {
                std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                W.stamp = 1;
            }
            const uint32_t stp = W.stamp;
            int G = 0;
            for (int i = 0; i < S; ++i) {   // slot i (token i / K, one of its picks): row i of h16 and y32
                const int e = top[i];
                int g = W.gi_stamp[e] == stp ? W.gi_idx[e] : -1;
                if (g < 0 || gn[g] == k::kGroupMax) {   // the expert's first group, or its next
                    g = G++;
                    W.gi_stamp[e] = stp, W.gi_idx[e] = g;
                    if (rg_off) {
                        const auto& P = EC.pools[EC.layer_pool[l]];
                        const int sl = EC.loc[(size_t) l * c.E + e];
                        gb[g] = sl >= 0 ? P.at(sl) : g_offs.host[l] + (size_t) e * Ly.slot_bytes;
                    } else {
                        gb[g] = Ly.tab_h[e];
                    }
                    gn[g] = 0;
                }
                gtok[(size_t) g * k::kGroupMax + gn[g]] = i / c.K;
                grow[(size_t) g * k::kGroupMax + gn[g]] = i;
                ++gn[g];
                sg[i] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                su[i] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
                id[i] = i;
            }
            // (the stream was synchronised after the routing: the copy of the last layer's tables is done)
            CU(cudaMemcpyAsync(W.rg_d, W.rg_h, W.rg_bytes, cudaMemcpyHostToDevice, g_s));
            k::experts_gate_up_swiglu_g((const uint8_t* const*) W.rg_d, (const int*) (W.rg_d + o_n),
                                        (const int*) (W.rg_d + o_tok), (const int*) (W.rg_d + o_row), G, Ly.ty[0],
                                        Ly.ty[1], Ly.eb[0], W.xq, C, c.F, (const float*) (W.rg_d + o_sg),
                                        (const float*) (W.rg_d + o_su), c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_down_g((const uint8_t* const*) W.rg_d, (const int*) (W.rg_d + o_n), (const int*) (W.rg_d + o_row),
                              G, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
            k::moe_combine_f32(W.y32, (const int*) (W.rg_d + o_id), (const float*) (W.rg_d + o_wt), T, c.K, C, W.tmp,
                               false, g_s);
            g_pf.lap(g_pf.experts);
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            conv_write(W.tmp, Ly.h_mlp, Ly.sc_mlp, T, C, W.r, W.h);
            g_pf.lap(g_pf.rest);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        if (g_mv && S <= 64 && !g_off && Ly.ty[0] != kEXL3) {   // (an EXL3 pack's experts: run_prefill_moe's)
            const double te0 = now();
            // the token path: each slot (token t's pick i) its expert's blob straight from the cache
            // The slots already in VRAM first, then the ones copied in now: the first group's experts run while the
            // second's blocks are on their way (the copies on a stream of their own).
            const uint8_t* blob[64];
            int tk[64], id[64];
            float sg[64], su[64], wt[64];
            const uint64_t tick = ++EC.tick;
            const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
            const uint8_t* where[64];
            char late[64] = {};
            int slot_of[64];
            if (++W.stamp == 0) {
                std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                W.stamp = 1;
            }
            const uint32_t stp = W.stamp;
            lazy_poll();
            double acc_up = 0, acc_cpu = 0;
            int urgent[64], lazy[64];
            int n_urgent = 0, n_lazy = 0;
            for (int i = 0; i < S; ++i) {
                const int e = top[i];
                if (W.seen_stamp[e] == stp) {   // a second token of this call on an expert missing in it
                    late[i] = W.seen_late[e];
                    where[i] = EC.has(l, e) ? EC.get(Ly, l, e, tick, cst, nullptr, false, false) : nullptr;
                    slot_of[i] = where[i] ? EC.last_handle : -1;
                    continue;
                }
                if (EC.has(l, e)) {
                    where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                    slot_of[i] = EC.last_handle;
                    if (EC.slot_sseq(EC.last_handle) > g_seq_done) late[i] = 1;   // still arriving from a lazy copy
                    continue;
                }
                // a miss: the CPU's or the link's, whichever is free first
                if (cpu_lane && acc_cpu + g_t_cpu <= acc_up + g_t_up) {
                    late[i] = 2, acc_cpu += g_t_cpu;
                    if (g_cpu_lazy) {   // a slot for its blocks, copied in afterwards
                        where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                        slot_of[i] = EC.last_handle;
                        lazy[n_lazy++] = i;
                    } else {            // no slot taken: nothing in VRAM is evicted for it
                        ++EC.misses;
                        where[i] = nullptr, slot_of[i] = -1;
                    }
                } else {
                    late[i] = 1, acc_up += g_t_up;
                    where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                    slot_of[i] = EC.last_handle;
                    urgent[n_urgent++] = i;
                }
                W.seen_stamp[e] = stp;
                W.seen_late[e] = late[i];
            }
            int nh = 0, nw = 0;
            for (int i = 0; i < S; ++i) nh += late[i] == 0, nw += late[i] == 1;
            for (int ui = 0; ui < n_urgent; ++ui) {
                const int i = urgent[ui];
                EC.copy_in(Ly, top[i], (uint8_t*) where[i], cst);
            }
            if (nw && cst != g_s) CU(cudaEventRecord(g_ev, g_cs));
            if (n_lazy > 0) {
                const uint64_t seq = g_seq_next++;
                if (seq > g_seq_done + kRing - 1) {   // the ring's entry is still an unfinished batch's
                    CU(cudaStreamSynchronize(g_cs));
                    g_seq_done = seq - 1;
                }
                for (int li = 0; li < n_lazy; ++li) {
                    const int i = lazy[li];
                    EC.copy_in(Ly, top[i], (uint8_t*) where[i], g_cs);
                    EC.slot_sseq(slot_of[i]) = seq;
                }
                CU(cudaEventRecord(g_ring[seq % kRing], g_cs));
            }
            const int ps = W.pack_slot;
            W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
            uint8_t* pk = W.pack_h[ps];
            uint8_t* pk_d = W.pack_d[ps];
            float* yh = W.y_h[ps];
            int ph = 0, pm = nh, pc = nh + nw;
            ik2::cpu::ExpertJob jobs[64];
            const int n_jobs = S - nh - nw;
            for (int i = 0; i < S; ++i) {
                const int e = top[i], p = late[i] == 2 ? pc++ : late[i] ? pm++ : ph++;
                blob[p] = where[i];
                tk[p] = i / c.K;
                id[i] = p;
                sg[p] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                su[p] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
                if (late[i] == 2) {
                    auto& J = jobs[p - nh - nw];
                    J.gate = Ly.host[0] + (size_t) e * Ly.stride[0];
                    J.up = Ly.host[1] + (size_t) e * Ly.stride[1];
                    J.down = Ly.host[2] + (size_t) e * Ly.stride[2];
                    J.x = W.x_h + (size_t) (i / c.K) * C;
                    J.sg = sg[p], J.su = su[p];
                    J.y = yh + (size_t) (p - nh - nw) * C;
                }
            }
            g_n_cpu += n_jobs, g_n_wait += nw;
            // the groups: a part's (0: in VRAM, 1: waited for) slots by expert, each expert's blocks read once
            int ng[2] = {0, 0};
            const uint8_t* gb[64];
            int gn[64];
            int gtok[64 * k::kGroupMax];
            int grow[64 * k::kGroupMax];
            int G = 0;
            for (int part = 0; part < 2; ++part) {
                if (++W.stamp == 0) {
                    std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                    std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                    W.stamp = 1;
                }
                const uint32_t gstp = W.stamp;
                for (int i = 0; i < S; ++i) {
                    if (late[i] != part) continue;
                    const int e = top[i];
                    int g;
                    if (W.gi_stamp[e] != gstp) {
                        W.gi_stamp[e] = gstp;
                        g = G++;
                        W.gi_idx[e] = g;
                        gb[g] = where[i];
                        gn[g] = 0;
                        ++ng[part];
                    } else {
                        g = W.gi_idx[e];
                    }
                    gtok[(size_t) g * k::kGroupMax + gn[g]] = i / c.K;
                    grow[(size_t) g * k::kGroupMax + gn[g]] = id[i];
                    ++gn[g];
                }
            }
            g_pf.lap(g_pf.upload);
            // one copy of the tables from pinned memory: [64] pointers, then tok, inv, sg, su, wt [64] each
            std::memcpy(pk, blob, S * sizeof(void*));
            std::memcpy(pk + 512, tk, S * 4);
            std::memcpy(pk + 768, id, S * 4);
            std::memcpy(pk + 1024, sg, S * 4);
            std::memcpy(pk + 1280, su, S * 4);
            std::memcpy(pk + 1536, wt, S * 4);
            // ... and the groups: [64] pointers, n [64], tok [64][8], row [64][8]
            std::memcpy(pk + 1792, gb, G * sizeof(void*));
            std::memcpy(pk + 2304, gn, G * 4);
            std::memcpy(pk + 2560, gtok, (size_t) G * k::kGroupMax * 4);
            std::memcpy(pk + 4608, grow, (size_t) G * k::kGroupMax * 4);
            CU(cudaMemcpyAsync(pk_d, pk, 6656, cudaMemcpyHostToDevice, g_s));
            const auto* pgb = (const uint8_t* const*) (pk_d + 1792);
            const int* pgn = (const int*) (pk_d + 2304);
            const int* pgt = (const int*) (pk_d + 2560);
            const int* pgr = (const int*) (pk_d + 4608);
            const auto* pb = (const uint8_t* const*) pk_d;
            const int* ptk = (const int*) (pk_d + 512);
            const int* pid = (const int*) (pk_d + 768);
            const float* psg = (const float*) (pk_d + 1024);
            const float* psu = (const float*) (pk_d + 1280);
            const float* pwt = (const float*) (pk_d + 1536);
            const int F = c.F;
            for (int part = 0; part < 2; ++part) {
                const int p0 = part ? nh : 0, n = part ? nw : nh;
                if (part && cst != g_s) CU(cudaStreamWaitEvent(g_s, g_ev, 0));
                if (!n) continue;
                if (g_group && g_group_exp && T > 1) {
                    const int g0 = part ? ng[0] : 0, gc = ng[part];
                    k::experts_gate_up_swiglu_g(pgb + g0, pgn + g0, pgt + (size_t) g0 * k::kGroupMax,
                                                pgr + (size_t) g0 * k::kGroupMax, gc, Ly.ty[0], Ly.ty[1], Ly.eb[0],
                                                W.xq, C, F, psg, psu, c.gate_cap, c.up_cap, W.h16, g_s);
                    k::experts_down_g(pgb + g0, pgn + g0, pgr + (size_t) g0 * k::kGroupMax, gc, Ly.ty[2],
                                      Ly.eb[0] + Ly.eb[1], W.h16, C, F, W.y32, g_s);
                    continue;
                }
                k::experts_gate_up_swiglu(pb + p0, ptk + p0, n, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq, C, F, psg + p0,
                                          psu + p0, c.gate_cap, c.up_cap, W.h16 + (size_t) p0 * F, g_s);
                k::experts_down(pb + p0, n, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16 + (size_t) p0 * F, C, F,
                                W.y32 + (size_t) p0 * C, g_s);
            }
            if (n_jobs > 0) {
                const double tc0 = now();
                g_cpu->run(jobs, n_jobs, C, c.F, c.gate_cap, c.up_cap);
                const double dt = (now() - tc0) / n_jobs;
                g_t_cpu = 0.9 * g_t_cpu + 0.1 * std::min(dt, std::max(2.0e-3, 3.0 * g_t_cpu));
                CU(cudaMemcpyAsync(W.y32 + (size_t) (nh + nw) * C, yh, (size_t) n_jobs * C * 4, cudaMemcpyHostToDevice,
                                   g_s));
            }
            k::moe_combine_f32(W.y32, pid, pwt, T, c.K, C, W.tmp, false, g_s);
            g_pf.lap(g_pf.experts);
            t_exp += now() - te0;
            conv_rec(Ly, 3, W.tmp, Ly.h_mlp, T, C);
            conv_write(W.tmp, Ly.h_mlp, Ly.sc_mlp, T, C, W.r, W.h);
            g_pf.lap(g_pf.rest);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        run_prefill_moe(M, Ly, l, T, W.x16, top, w, W.r, W.h, W, EC, t_exp, W.xq);
        g_pf.lap(g_pf.rest);
        dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
    }
    run_head(M, T, all_logits, out_mode, nb, W.h, W, logits_out, argmax_out);
#undef W
#undef EC
}

// Layer-major super-chunk prefill (single GPU, no dump, no drafter):
// A long prompt in fewer passes: the prefill scratch for a pass of T tokens (~256 KB a token) is lent by the expert
// cache (ExpertCache::lend), which a long prefill streams through anyway, and given back afterwards - so the passes
// can be as long as the cache allows without the decode's cache being smaller (IK2_BORROW=0: off).
struct BigScratch {
    int pool = -1, T_sup = 0;
    size_t blk_ld = 0;
    float *h = nullptr, *r = nullptr, *tmp = nullptr, *blocks = nullptr, *gu32 = nullptr, *qkv = nullptr,
          *y32 = nullptr, *sg = nullptr, *su = nullptr, *wt = nullptr, *wtr = nullptr, *rlog = nullptr;
    uint16_t *xq16_sup = nullptr, *ex16 = nullptr, *h16 = nullptr;
    int *pos = nullptr, *route_d = nullptr, *gidx = nullptr, *inv = nullptr;
    float* lg = nullptr;
    uint16_t* lg16 = nullptr;
    size_t lg_cap = 0;
};
// the scratch of a T-token pass, carved from base (or only its size, base null)
size_t big_carve(const Config& c, int T, size_t gu32_have, size_t lg_want, size_t lg_have, Work* W, uint8_t* base) {
    const size_t C = c.C, F = c.F, S = (size_t) T * c.K, nblk = c.n_layer / c.block + 1;
    const size_t Tr = std::max<size_t>(64, T);
    size_t off = 0;
    auto take = [&](size_t bytes) {
        uint8_t* p = base ? base + off : nullptr;
        off += (bytes + 255) / 256 * 256;
        return p;
    };
    float* h = (float*) take(T * C * 4);
    float* r = (float*) take(T * C * 4);
    float* tmp = (float*) take(T * C * 4);
    float* blocks = (float*) take(nblk * T * C * 4);
    uint16_t* xq = (uint16_t*) take(T * C * 2);
    int* pos = (int*) take((size_t) T * 4);
    float* rlog = (float*) take((size_t) T * c.E * 4);
    int* route = (int*) take(S * 8);
    uint16_t* ex16 = (uint16_t*) take(T * C * 2);
    uint16_t* h16 = (uint16_t*) take(Tr * F * 2);
    const bool new_gu = (size_t) T * 2 * F * 4 > gu32_have;
    float* gu32 = new_gu ? (float*) take((size_t) T * 2 * F * 4) : nullptr;
    float* y32 = (float*) take(Tr * C * 4);
    float* sg = (float*) take(S * 4);
    float* su = (float*) take(S * 4);
    float* wt = (float*) take(S * 4);
    float* wtr = (float*) take(S * 4);
    int* gidx = (int*) take(S * 4);
    int* inv = (int*) take(S * 4);
    // the attention's logits and probabilities, room for kAttnRows queries at the prompt's end (lg_want of each)
    const bool new_lg = lg_want > lg_have;
    float* lg = new_lg ? (float*) take(lg_want * 4) : nullptr;
    uint16_t* lg16 = new_lg ? (uint16_t*) take(lg_want * 2) : nullptr;
    if (W && base) {
        W->h = h, W->r = r, W->tmp = tmp, W->blocks = blocks, W->xq16_sup = xq, W->pos = pos, W->rlog = rlog;
        W->route_d = route, W->ex16 = ex16, W->h16 = h16, W->y32 = y32;
        W->sg = sg, W->su = su, W->wt = wt, W->wtr = wtr, W->gidx = gidx, W->inv = inv;
        if (new_gu) W->gu32 = gu32, W->qkv = gu32, W->lg16 = (uint16_t*) gu32;
        if (new_lg) W->lg = lg, W->lg16 = lg16, W->lg_cap = lg_want;
        W->blk_ld = (size_t) T;
        W->T_sup = T;
    }
    return off;
}
// Tokens a pass for a prompt of n new tokens: W.T_sup, or more with a lent scratch (then big_end gives it back).
int big_begin(const Model& M, Work& W, ExpertCache& EC, int n, int ctx_end, BigScratch& bs) {
    bs.pool = -1;
    // (the offload path lends none of the tier: what a prompt took would be gone from it for the decode.  The drafter
    //  loaded: none either - its taps of a pass are kept in host memory, a lent pass could be the context's length)
    if (W.T_sup <= 0 || dual() || (g_off && EC.tier_only) || g_taps ||
        (getenv("IK2_BORROW") && !std::atoi(getenv("IK2_BORROW"))))
        return W.T_sup;
    const Config& c = M.c;
    // the attention's scratch for 256 queries against the whole context: few, large GEMMs (the default ~400 MB left
    // room for only ~20 queries a step at 100k tokens) - also lent for a short prompt at the end of a long context
    const size_t lg_want = (g_flash && !g_kv_fp8 && c.D == 128) ? 0 : (size_t) c.H * 256 * (size_t) ctx_end;
    const bool long_ctx = lg_want > W.lg_cap;
    if (n <= W.T_sup && !long_ctx) return W.T_sup;
    int p = -1;
    size_t most = 0;
    for (size_t i = 0; i < EC.pools.size(); ++i) {
        const size_t b = (size_t) EC.pools[i].n_active * EC.pools[i].slot_bytes;
        if (b > most) most = b, p = (int) i;
    }
    if (p < 0) return W.T_sup;
    const auto& P = EC.pools[p];
    // (prefetch_layer still needs two layers' slots; a pool in pieces lends within its last one)
    const int k_max = std::min(P.n_active - (2 * c.E + 80), P.lend_room());
    if (k_max <= 0) return W.T_sup;
    const size_t avail = (size_t) k_max * P.slot_bytes;
    const size_t lg_bytes = long_ctx ? (lg_want * 4 + 255) / 256 * 256 + lg_want * 2 + 256 : 0;
    if (lg_bytes >= avail) return W.T_sup;
    int T = W.T_sup;
    if (n > W.T_sup) {
        const size_t per_tok = big_carve(c, 1 << 14, W.gu32_bytes, 0, 0, nullptr, nullptr) >> 14;
        const int T_cap = (int) std::min<size_t>((size_t) W.T_host, (avail - lg_bytes) / (per_tok + 1));
        if (T_cap > W.T_sup) {
            const int passes = (n + T_cap - 1) / T_cap;
            T = (n + passes - 1) / passes;
            while (T > W.T_sup && big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, nullptr, nullptr) > avail) T -= 256;
            if (T < W.T_sup) T = W.T_sup;
        }
    }
    if (T == W.T_sup && !long_ctx) return W.T_sup;
    const size_t bytes = T > W.T_sup ? big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, nullptr, nullptr) : lg_bytes;
    const int k = (int) ((bytes + P.slot_bytes - 1) / P.slot_bytes);
    CU(cudaStreamSynchronize(g_cs));
    CU(cudaStreamSynchronize(g_s));
    g_seq_done = g_seq_next - 1;
    uint8_t* base = EC.lend(p, k);
    if (!base) return W.T_sup;
    bs.h = W.h, bs.r = W.r, bs.tmp = W.tmp, bs.blocks = W.blocks, bs.gu32 = W.gu32, bs.qkv = W.qkv, bs.y32 = W.y32;
    bs.sg = W.sg, bs.su = W.su, bs.wt = W.wt, bs.wtr = W.wtr, bs.rlog = W.rlog, bs.xq16_sup = W.xq16_sup;
    bs.ex16 = W.ex16, bs.h16 = W.h16, bs.pos = W.pos, bs.route_d = W.route_d, bs.gidx = W.gidx, bs.inv = W.inv;
    bs.blk_ld = W.blk_ld, bs.T_sup = W.T_sup;
    bs.lg = W.lg, bs.lg16 = W.lg16, bs.lg_cap = W.lg_cap;
    if (T > W.T_sup) {
        big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, &W, base);
    } else {   // only the attention's scratch
        W.lg = (float*) base;
        W.lg16 = (uint16_t*) (base + (lg_want * 4 + 255) / 256 * 256);
        W.lg_cap = lg_want;
    }
    bs.pool = p;
    return T;
}
void big_end(Work& W, ExpertCache& EC, BigScratch& bs) {
    if (bs.pool < 0) return;
    CU(cudaStreamSynchronize(g_cs));
    CU(cudaStreamSynchronize(g_s));
    W.h = bs.h, W.r = bs.r, W.tmp = bs.tmp, W.blocks = bs.blocks, W.gu32 = bs.gu32, W.qkv = bs.qkv, W.y32 = bs.y32;
    W.sg = bs.sg, W.su = bs.su, W.wt = bs.wt, W.wtr = bs.wtr, W.rlog = bs.rlog, W.xq16_sup = bs.xq16_sup;
    W.ex16 = bs.ex16, W.h16 = bs.h16, W.pos = bs.pos, W.route_d = bs.route_d, W.gidx = bs.gidx, W.inv = bs.inv;
    W.blk_ld = bs.blk_ld, W.T_sup = bs.T_sup;
    W.lg = bs.lg, W.lg16 = bs.lg16, W.lg_cap = bs.lg_cap;
    EC.give_back(bs.pool);
    bs.pool = -1;
}

// (the drafter's layer taps of a layer-major pass, [g_final_tap][T][C] pinned: the pass sweeps every token through a
//  layer before the next, so a token's taps are all there only at its end - g_taps holds g_taps_ld rows)
float* g_sup_taps_h = nullptr;
size_t g_sup_taps_n = 0;

// Sweeps each layer once across up to W.T_sup tokens (sub-chunked attention for KV/attention scratch, then one combined MoE pass).
// drafter: its context written for the pass's positions (and its f_rnn from the last one with f_rnn) - the same
// passes as without it, so that drafting on and off read a prompt to the same bits.
void forward_prefill_sup(Model& M, const int* tok, int T, int pos0, int sub_chunk, OutMode out_mode,
                         std::vector<float>& logits_out, std::vector<int>* argmax_out, double& t_exp,
                         ik2::draft::Drafter* drafter = nullptr, bool f_rnn = false) {
    const Config& c = M.c;
    const int C = c.C;
    lend_check(M, pos0 + T);
    wl_back(M);
    note_ctx(tok, T);   // (a prompt's tokens: the drafter's context rows)
    kv_swing(M, true, pos0);
    use_dev(M.L[0].dev);
    off_keep_sync(c.E);
    Work& W = dev_work(g_cur);
    ExpertCache& EC = dev_cache(g_cur);
    const bool taps = drafter && g_taps;
    if (taps && g_sup_taps_n < (size_t) g_final_tap * T * C) {
        if (g_sup_taps_h) CU(cudaFreeHost(g_sup_taps_h));
        g_sup_taps_n = (size_t) g_final_tap * T * C;
        CU(cudaHostAlloc(&g_sup_taps_h, g_sup_taps_n * 4, cudaHostAllocPortable));
    }

    // Embed and norm all T tokens in sub-chunks of <= W.Tm
    {
        const size_t rb = embd_row_bytes(M.embd_type, C);
        for (int off = 0; off < T; off += W.Tm) {
            const int ts = std::min(W.Tm, T - off);
            for (int t = 0; t < ts; ++t)
                embd_decode(M.embd_type, M.embd + (size_t) tok[off + t] * rb, C, W.emb_h + (size_t) t * C);
            CU(cudaMemcpyAsync(W.tmp, W.emb_h, (size_t) ts * C * 4, cudaMemcpyHostToDevice, g_s));
            k::rms(W.tmp, M.embd_norm, ts, C, c.eps, W.h + (size_t) off * C, g_s);
            place_pictures(W.h + (size_t) off * C, ts, pos0 + off, C, g_s);
            if (off + ts < T) CU(cudaStreamSynchronize(g_s));   // (W.emb_h reused on next iteration)
        }
        for (int t = 0; t < T; ++t) W.pos_h[t] = pos0 + t;
        CU(cudaMemcpyAsync(W.pos, W.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    }

    // (enough tokens that a layer uses most of its experts; below, the misses copied after the routing cost less than
    // prefetching experts that turn out unused - a 119-token turn took 3.4 s with 2E, 1.9 s without)
    const bool pf = (size_t) T * c.K >= (size_t) 8 * c.E;
    EC.scan = pf && !(getenv("IK2_SCAN") && !std::atoi(getenv("IK2_SCAN")));
    if (dual()) dev_cache(1).scan = EC.scan;
    // (under EP each GPU prefetches the experts it owns, by GPU 0's picks so far)
    // One layer ahead: two or three layers in flight cost more than they hide - their slots squeeze the cache (2x RTX
    // PRO 6000, a 21.8k prompt: copies 244 -> 328 GiB, 8.05 -> 9.73 s); the next layer's prefetch issued before this
    // layer's routing round trip instead of after its experts are queued was slower too
    const int depth = 1;
    auto prefetch = [&](int ll, int ahead) {
        if (!dual()) {
            prefetch_layer(M, ll, W, EC, T, nullptr, -1, ahead);
            return;
        }
        use_dev(1);
        prefetch_layer(M, ll, dev_work(1), dev_cache(1), T, &W, g_tp ? -1 : 1, ahead);
        use_dev(0);
        prefetch_layer(M, ll, W, EC, T, nullptr, g_tp ? -1 : 0, ahead);
    };
    if (pf)
        for (int ll = 0; ll < depth; ++ll) prefetch(ll, ll + 1);
    int nb = 0;
    g_pfx_pass = true;   // (the split: the layers' experts on every GPU - pfx_plan)
    for (int vis = 0; vis < c.n_visit; ++vis) {   // (no loop here: a looped model's prompts go through forward())
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis);
        g_pf.start();
        if (taps) {   // (the drafter's taps: the stream at the start of its layers, as forward()'s)
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_sup_taps_h + (size_t) tap * T * C, W.h, (size_t) T * C * 4, cudaMemcpyDeviceToHost,
                                   g_s));
        }
        for (int off = 0; off < T; off += sub_chunk) {
            const int ts = std::min(sub_chunk, T - off);
            run_layer_attn(M, Ly, l, ts, pos0 + off, W.h + (size_t) off * C, W.pos + off, nb, off,
                           W.r + (size_t) off * C, W);
        }
        if (l % c.block == 0) ++nb;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + (size_t) i * W.blk_ld * C;
            st.st[nb] = W.r;
            k::RmsOuts outs{};
            outs.w[0] = Ly.ffn_norm;
            outs.y16[0] = W.xq16_sup;
            k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
        }
        g_pf.lap(g_pf.attn);
        gemm16(Ly.router16, c.E, C, W.xq16_sup, T, W.rlog, c.E);
        const int S = T * c.K;
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route(W.rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        CU(cudaMemcpyAsync(W.route_h, W.route_d, (size_t) S * 8, cudaMemcpyDeviceToHost, g_s));
        CU(cudaStreamSynchronize(g_s));
        const int* top_h = W.route_h;
        const float* w_h = (const float*) (W.route_h + S);
        pop_count(l, top_h, S);
        g_pf.lap(g_pf.route);
        if (g_trace) {
            const int hdr[3] = {l, T, c.K};
            std::fwrite(hdr, 4, 3, g_trace);
            std::fwrite(top_h, 4, S, g_trace);
        }
        run_prefill_moe(M, Ly, l, T, W.xq16_sup, top_h, w_h, W.r, W.h, W, EC, t_exp);
        if (pf) prefetch(l + depth, depth);
        g_pf.lap(g_pf.rest);
    }
    g_pfx_pass = false;
    if (g_pfx.on && getenv("IK2_PFX_LOG") && std::atoi(getenv("IK2_PFX_LOG"))) pfx_log();
    EC.scan = false;
    if (dual()) dev_cache(1).scan = false;

    if (out_mode != OutMode::kNone) {
        g_pf.start();
        const int last = T - 1;
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + ((size_t) i * W.blk_ld + last) * C;
        st.st[nb] = W.h + (size_t) last * C;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm;
        outs.y16[0] = W.x16;
        outs.y32[0] = g_dense_q8 ? W.xq : nullptr;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
        matmul(M.out_w, W.xq, W.x16, 1, W.logits, c.n_rows);
        if (out_mode == OutMode::kArgmax) {
            argmax_out->resize(1);
            k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, 4, cudaMemcpyDeviceToHost, g_s));
            CU(cudaStreamSynchronize(g_s));
            (*argmax_out)[0] = W.argmax_h[0];
        } else {
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            const size_t at = logits_out.size();
            logits_out.resize(at + (size_t) c.n_vocab);
            CU(cudaMemcpyAsync(logits_out.data() + at, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
            CU(cudaStreamSynchronize(g_s));
        }
        g_pf.lap(g_pf.rest);
    } else {
        CU(cudaStreamSynchronize(g_s));
    }
    if (taps) {
        // (the drafter's context for the pass's positions, g_taps_ld at a time: the layer taps back from the host and
        //  the final normed hidden (run_head's) made here - forward()'s chunks give it the same rows)
        for (int off = 0; off < T; off += g_taps_ld) {
            const int n = std::min(g_taps_ld, T - off);
            for (int t = 0; t < g_final_tap; ++t)
                CU(cudaMemcpyAsync(g_taps + (size_t) t * g_taps_ld * C, g_sup_taps_h + ((size_t) t * T + off) * C,
                                   (size_t) n * C * 4, cudaMemcpyHostToDevice, g_s));
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + ((size_t) i * W.blk_ld + off) * C;
            st.st[nb] = W.h + (size_t) off * C;
            k::attn_res(st, nb + 1, M.out_res_score, 1, n, C, 1e-6f, W.tmp, g_s);
            k::rms(W.tmp, M.out_norm, n, C, c.eps, g_taps + (size_t) g_final_tap * g_taps_ld * C, g_s);
            drafter_write_context(drafter, g_taps, g_taps_ld, 0, n, pos0 + off);
            if (f_rnn && off + n == T) drafter_set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
        }
        CU(cudaStreamSynchronize(g_s));
    }
}

// every short conv's history as after the first n of the verify window's tokens
void rollback(Model& M, int n) {
    const int C = M.c.C, KD = M.c.KV * M.c.D;
    for (int vis = 0; vis < (int) M.V.size(); ++vis) {
        Layer& Ly = bind_visit(M, vis);
        float* hist[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
        const int cc[4] = {KD, KD, C, C};
        for (int i = 0; i < 4; ++i) k::conv_hist_after(Ly.rec_old[i], Ly.rec_x[i], n, cc[i], hist[i], g_s);
    }
}

// the embedding row of token t, normed as the model's input, into out (device [C])
void embed_row(Model& M, int t, float* raw, float* out) {
    const int C = M.c.C;
    float* e = dev_work(M.L[0].dev).emb_h;
    const size_t rb = embd_row_bytes(M.embd_type, C);
    embd_decode(M.embd_type, M.embd + (size_t) t * rb, C, e);
    CU(cudaMemcpyAsync(raw, e, (size_t) C * 4, cudaMemcpyHostToDevice, g_s));
    k::rms(raw, M.embd_norm, 1, C, M.c.eps, out, g_s);
}

}  // namespace

// Hardware check: what Inkling 2 is supported on is listed in docs/INKLING2.md.  Outside it the engine stops with one
// line saying why; IK2_UNSUPPORTED=1 runs it anyway where it can run at all (two GPUs, smaller cards with the experts
// streamed from RAM, Windows: untested).
// Greedy decode on the resident path from `anchor` (chosen, not run yet) at position P until out holds gen tokens
// (the anchor first): each step a plain token or a window of the drafter's or the prompt lookup's drafts (ctl.pick);
// lk holds the text before the anchor.  The CLI's generation and --drafting auto's trials.
void decode_greedy(Model& M, ik2::draft::Drafter* drafter, int anchor, int P, int gen, int ctx, SpecCtl& ctl,
                   maya::spec::SuffixDrafter& lk, std::vector<int>& out, double* t_draft) {
    double t_exp = 0;
    const SampleCfg sc;
    std::vector<int> next;
    out.push_back(anchor);
    ctl.begin(P);
    while ((int) out.size() < gen && P < ctx) {
        lk.append(anchor);
        const int room = std::min(gen - (int) out.size(), ctx - P);
        int32_t ld[kBlockMax];
        const int k = g_lookup && ctl.use_lookup && room >= 2 ? lk.propose(std::min(room, kBlockMax) - 1, ld) : 0;
        int B = 1;
        int src = ctl.pick(room, k, B);
        if (src == 1 && !drafter) src = 0, B = 1;
        const double ts = now();
        if (B < 2) {
            std::vector<float> lo;
            std::vector<int> ag;
            forward(M, &anchor, 1, P, false, OutMode::kArgmax, std::string(), lo, &ag, t_exp);
            if (drafter) {
                drafter_write_context(drafter, g_taps, g_taps_ld, 0, 1, P);
                drafter_set_f_rnn(drafter, g_taps, g_taps_ld, 0);
            }
            CU(cudaStreamSynchronize(g_s));
            ctl.took_plain(now() - ts);
            anchor = ag[0], P += 1;
            out.push_back(anchor);
            continue;
        }
        int given[kBlockMax];
        for (int j = 0; j + 1 < B; ++j) given[j] = ld[j];
        spec_step(M, drafter, anchor, P, B, sc, std::vector<int>{}, next, src == 2 ? given : nullptr, t_draft);
        CU(cudaStreamSynchronize(g_s));
        if (src == 2) ctl.took_lookup(B, (int) next.size() - 1, now() - ts);
        else ctl.took_spec(B, (int) next.size() - 1, now() - ts);
        for (int j = 0; j + 1 < (int) next.size(); ++j) lk.append(next[j]);
        for (int j = 0; j < (int) next.size() && (int) out.size() < gen; ++j) out.push_back(next[j]);
        P += (int) next.size();
        anchor = next.back();
    }
}

// --drafting auto: which of no drafting, the prompt lookup, the drafter, and both decodes fastest on this PC -
// measured once at the first start (before READY, on IK2_DRAFT_IDS's requests: the server's chat, code and tool call
// in the model's own template) and remembered in IK2_DRAFT_FILE (the server's data folder) a line a key: the engine
// build (ik2_draft_key.hpp: another build's choice is not read - measured once by this one), the GPU, its driver, the
// model and the drafter files, the context and the cache; IK2_DRAFT_MEASURE=1 measures again.  A line:
// "<key>\t<none> <lookup> <drafter> <both> tok/s <date>" (-1: not measured here).
const char* kDraftNames[4] = {"no drafting", "the prompt lookup", "the drafter", "the drafter and the prompt lookup"};
std::string draft_key(const std::string& model, const std::string& draft_path, int ctx) {
    cudaDeviceProp p{};
    int dev = 0, drv = 0;
    CU(cudaGetDevice(&dev));
    CU(cudaGetDeviceProperties(&p, dev));
    (void) cudaDriverGetVersion(&drv);
    auto fsize = [](const std::string& f) -> long long {
        std::ifstream in(f, std::ios::binary | std::ios::ate);
        return in ? (long long) in.tellg() : -1;
    };
    const std::string base = model.substr(model.find_last_of("/\\") + 1);
    char buf[640];
    std::snprintf(buf, sizeof buf, "%s %.0f GB sm_%d%d|driver %d|%s %lld|drafter %lld|ctx %d %s",
                  p.name, p.totalGlobalMem / 1e9, p.major, p.minor, drv, base.c_str(), fsize(model),
                  draft_path.empty() ? -1LL : fsize(draft_path), ctx, g_kv_fp8 ? "fp8" : "f16");
    std::string key = buf;
    // (two GPUs, the split: its own measurement - GPU 1 by name and size; more: each of them)
    for (int d = 1; g_two.want && d <= g_peer_want; ++d) {
        cudaDeviceProp p1{};
        CU(cudaGetDeviceProperties(&p1, d));
        std::snprintf(buf, sizeof buf, "|gpu%d %s %.0f GB sm_%d%d", d, p1.name, p1.totalGlobalMem / 1e9, p1.major, p1.minor);
        key += buf;
    }
    return ik2::dkey::make(MAYA_RELEASE, MAYA_BUILD_ID, key);
}
// the remembered choice (0 .. 3, kDraftNames), or -1; tps: its four figures
int draft_remembered(const std::string& key, double* tps, std::string& date) {
    const char* f = getenv("IK2_DRAFT_FILE");
    const char* again = getenv("IK2_DRAFT_MEASURE");
    if (!f || !*f || (again && std::atoi(again))) return -1;
    std::ifstream in(f);
    std::string line;
    int c = -1;
    while (std::getline(in, line)) {
        const size_t tab = line.find('\t');
        if (tab == std::string::npos || !ik2::dkey::own(line, key)) continue;
        char d[64] = "";
        int ch = -1;
        if (std::sscanf(line.c_str() + tab + 1, "%lf %lf %lf %lf %d %63s", &tps[0], &tps[1], &tps[2], &tps[3], &ch,
                        d) == 6 && ch >= 0 && ch < 4)
            c = ch, date = d;   // (the last line of the key wins)
    }
    return c;
}
void draft_remember(const std::string& key, const double* tps, int c) {
    const char* f = getenv("IK2_DRAFT_FILE");
    if (!f || !*f) return;
    std::vector<std::string> keep;
    {
        std::ifstream in(f);
        std::string line;
        while (std::getline(in, line))
            if (!ik2::dkey::own(line, key)) keep.push_back(line);   // (the other builds' lines stay)
    }
    char day[32];
    const std::time_t tt = std::time(nullptr);
    std::strftime(day, sizeof day, "%Y-%m-%d", std::localtime(&tt));
    char vals[200];
    std::snprintf(vals, sizeof vals, "%.3f %.3f %.3f %.3f %d %s", tps[0], tps[1], tps[2], tps[3], c, day);
    keep.push_back(key + "\t" + vals);
    const std::string tmp = std::string(f) + ".tmp";
    {
        std::ofstream out(tmp);
        for (const auto& l : keep) out << l << "\n";
        if (!out) return;
    }
    std::remove(f);
    std::rename(tmp.c_str(), f);
}
// the fastest of the four figures (-1: not measured); a drafter within `tie` of no drafting: no drafting
int draft_best(const double* tps, double tie) {
    int best = 0;
    for (int m = 1; m < 4; ++m)
        if (tps[m] > tps[best]) best = m;
    if (best && tps[best] < tps[0] * (1.0 + tie)) best = 0;   // (no clear gain: no drafting)
    return best;
}

// The first start where the experts wait in host memory (the offload path): the drafter's room comes out of the
// experts' VRAM tier, so plain decoding and drafting are two layouts - each is timed on its own, in a short run of
// this program before this process takes any VRAM (IK2_DRAFT_PART=draft: the drafting layout's sources;
// plain: --drafting off's layout), a line each in IK2_DRAFT_FILE.part ("<part>\t<key>\t<4 figures>", "skip": nothing
// to split here), their start lines in IK2_DRAFT_FILE.measure.log.  The start itself then finds the remembered
// choice, as every later start does - its layout, its tokens, its speed.
int g_part = 0;   // (1: the drafting layout's run, 2: plain decoding's)
FILE* g_part_out = nullptr;   // (a part run: the start's own output)
FILE* part_dup_stdout() {
#ifdef _WIN32
    return _fdopen(_dup(_fileno(stdout)), "w");
#else
    return fdopen(dup(fileno(stdout)), "w");
#endif
}
std::string draft_part_file() {
    const char* f = getenv("IK2_DRAFT_FILE");
    return f && *f ? std::string(f) + ".part" : std::string();
}
[[noreturn]] void draft_part_done(const char* part, const std::string& key, const double* tps) {
    const std::string f = draft_part_file();
    if (!f.empty()) {
        if (FILE* out = std::fopen(f.c_str(), "a")) {
            std::fprintf(out, "%s\t%s\t%.3f %.3f %.3f %.3f\n", part, key.c_str(), tps ? tps[0] : -1.0,
                         tps ? tps[1] : -1.0, tps ? tps[2] : -1.0, tps ? tps[3] : -1.0);
            std::fclose(out);
        }
    }
    std::printf("measurement run (%s): done\n", part);
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(0);   // (the driver frees this run's VRAM; nothing of it is kept)
}
// the part's line: true with its key and figures
bool draft_part_read(const char* part, std::string& key, double* tps) {
    std::ifstream in(draft_part_file());
    std::string line;
    bool ok = false;
    while (std::getline(in, line)) {
        const size_t t1 = line.find('\t'), t2 = t1 == std::string::npos ? t1 : line.find('\t', t1 + 1);
        if (t2 == std::string::npos || line.compare(0, t1, part) != 0) continue;
        double v[4];
        if (std::sscanf(line.c_str() + t2 + 1, "%lf %lf %lf %lf", &v[0], &v[1], &v[2], &v[3]) != 4) continue;
        key = line.substr(t1 + 1, t2 - t1 - 1);
        for (int i = 0; i < 4; ++i) tps[i] = v[i];
        ok = true;
    }
    return ok;
}
void env_set(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    if (*v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}
#ifdef MAYA_USE_SYCL
// An Arc A-series card (Alchemist, PCI device 56xx) on native Linux: its own settings, each only where it is not set
// already (measured on an A770 16 GB, i915 driver):
// - i915 submits a kernel in ~265 us by default; the driver's direct submission (NEOReadDebugKeys=1
//   EnableDirectSubmission=1) takes that to a few us - decode ~2 -> ~18 tokens/s, the same tokens.  The driver reads
//   them when it starts, so they are set before this process's first device call, where the kernel shows such a card
//   bound to i915 (/sys/bus/pci/drivers/i915 - WSL2 and Windows have none).
// - Fewer rows a sub-group in the experts' kernels (IK2_XE_ROWS 2, IK2_XE_Q8_ROWS 1: the same sums, the same bits),
//   the large register file for the kernels, and a smaller staging for a larger VRAM tier (IK2_STAGE 64): decode
//   +26%, prompt +20% at 2K and +34% at 8K on that card.
// Battlemage, and every card on Windows and WSL2: none of it.  IK2_ARC_TUNE=0: not the second part; =1 (tests): the
// second part on any Intel GPU and system.
void intel_defaults() {
    std::string said;
    auto def = [&](const char* k, const char* v) {
        if (const char* e = getenv(k); e && *e) return;
        env_set(k, v);
        said += std::string(said.empty() ? "" : " ") + k + "=" + v;
    };
    auto alchemist = [](long id) { return id >= 0x5690 && id <= 0x56BF; };
    bool native_linux = false;
#ifdef __linux__
    {
        std::ifstream f("/proc/sys/kernel/osrelease");
        std::string r;
        std::getline(f, r);
        for (auto& ch : r) ch = (char) std::tolower((unsigned char) ch);
        native_linux = !r.empty() && r.find("microsoft") == std::string::npos && r.find("wsl") == std::string::npos;
    }
    if (native_linux && !getenv("EnableDirectSubmission") && !getenv("NEOReadDebugKeys")) {
        std::error_code ec;
        bool on_i915 = false;
        for (const auto& de : std::filesystem::directory_iterator("/sys/bus/pci/drivers/i915", ec)) {
            std::ifstream fv(de.path() / "vendor"), fd(de.path() / "device");
            std::string v, d;
            if (!(fv >> v) || !(fd >> d)) continue;
            if (std::strtol(v.c_str(), nullptr, 16) == 0x8086 && alchemist(std::strtol(d.c_str(), nullptr, 16)))
                on_i915 = true;
        }
        if (on_i915) def("NEOReadDebugKeys", "1"), def("EnableDirectSubmission", "1");
    }
#endif
    const int id = maya::sycl_compat::pci_device_id();   // (the driver starts here)
    const char* tune = getenv("IK2_ARC_TUNE");
    if (tune && *tune ? std::atoi(tune) != 0 : native_linux && alchemist(id)) {
        def("IK2_XE_ROWS", "2");
        def("IK2_XE_Q8_ROWS", "1");
        def("IK2_STAGE", "64");
        def("SYCL_PROGRAM_APPEND_COMPILE_OPTIONS", "-ze-opt-large-register-file");
    }
    if (!said.empty()) {
        std::printf("NOTE maya-ik2: Intel GPU %04x: its own settings %s (any of them set by hand is kept; IK2_ARC_TUNE=0: "
                    "the kernels' settings of other cards)\n", id < 0 ? 0 : id, said.c_str());
        std::fflush(stdout);
    }
}
#endif
// this program again with the same arguments and IK2_DRAFT_PART=part, waited for; its exit code (-1: not started)
int draft_part_run(int argc, char** argv, const char* part) {
    env_set("IK2_DRAFT_PART", part);
    int rc = -1;
#ifdef _WIN32
    char exe[MAX_PATH + 1] = "";
    const DWORD n = GetModuleFileNameA(nullptr, exe, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        auto quote = [](const std::string& a) {   // (the C runtime's rules: \" a quote, the backslashes before one doubled)
            if (!a.empty() && a.find_first_of(" \t\"") == std::string::npos) return a;
            std::string q = "\"";
            size_t bs = 0;
            for (char ch : a) {
                if (ch == '\\') {
                    ++bs;
                } else if (ch == '"') {
                    q.append(bs + 1, '\\');
                    bs = 0;
                } else {
                    bs = 0;
                }
                q.push_back(ch);
            }
            q.append(bs, '\\');
            return q + "\"";
        };
        std::vector<std::string> qs;
        qs.push_back(quote(exe));
        for (int i = 1; i < argc; ++i) qs.push_back(quote(argv[i]));
        std::vector<const char*> av;
        for (const auto& s : qs) av.push_back(s.c_str());
        av.push_back(nullptr);
        rc = (int) _spawnv(_P_WAIT, exe, av.data());
    }
#else
    std::vector<char*> av(argv, argv + argc);
    av.push_back(nullptr);
    const pid_t pid = fork();
    if (pid == 0) {
        execv("/proc/self/exe", av.data());
        _exit(127);
    }
    if (pid > 0) {
        int st = 0;
        if (waitpid(pid, &st, 0) == pid && WIFEXITED(st)) rc = WEXITSTATUS(st);
    }
#endif
    env_set("IK2_DRAFT_PART", "");
    return rc;
}

// --check-sampling (no GPU, no model): sampled drafting keeps the distribution - a drafted position's pick (spec_pick:
// the draft with the model's probability of it, else the distribution without it) against the plain pick
// (sample_from) of the same distribution, a chi-square of each against the probabilities themselves, on candidate
// lists like the engine's (random logits, temperatures, top_p / top_k) and drafts likely, unlikely and impossible.
// Exit 0: every p-value above 1e-4.
int check_sampling() {
    std::mt19937_64 rng(20261121);
    int fails = 0;
    auto chi_p = [](double chi, int df) {   // (upper tail, Wilson-Hilferty)
        if (df <= 0) return 1.0;
        const double z = (std::cbrt(chi / df) - (1.0 - 2.0 / (9.0 * df))) / std::sqrt(2.0 / (9.0 * df));
        return 0.5 * std::erfc(z / std::sqrt(2.0));
    };
    const double temps[3] = {0.7, 1.0, 1.3}, tops[3] = {1.0, 0.9, 0.95};
    const int topks[3] = {0, 20, 0};
    for (int cs = 0; cs < 3; ++cs) {
        std::vector<std::pair<float, int>> cd(64);
        for (int i = 0; i < 64; ++i) cd[i] = {(float) std::normal_distribution<double>(0, 2.0)(rng), 1000 + i};
        SampleCfg sc;
        sc.temp = temps[cs], sc.top_p = tops[cs], sc.top_k = topks[cs];
        const auto dist = sample_dist(cd, sc);
        const int drafts[3] = {dist[0].first, dist[std::min<size_t>(3, dist.size() - 1)].first, 99999};
        // (the drafter's distribution for the noise-coupled draws: the model's logits moved a little, at the same
        //  temperature - a drafter that is close but not the model)
        std::vector<std::pair<float, int>> cq = cd;
        for (auto& e : cq) e.first += (float) std::normal_distribution<double>(0, 0.5)(rng);
        const uint64_t salt = rng();
        for (int dk = 0; dk < 6; ++dk) {   // (dk 3: the plain pick; 4, 5: the noise-coupled draws)
            std::map<int, int> n;
            const int N = 400000;
            int kept = 0;
            for (int i = 0; i < N; ++i) {
                bool acc = false;
                int t;
                if (dk >= 4) {
                    // the window's token of position i; dk 5: against a draft drawn with the same noise from cq -
                    // kept where the two agree (the token is the model's draw either way)
                    t = gumbel_pick(dist, salt, i);
                    if (dk == 5) {
                        float bq = -INFINITY;
                        int dq = -1;
                        for (const auto& e : cq) {
                            const float v = e.first / (float) sc.temp + k::gumbel_noise(salt, i, e.second);
                            if (v > bq) bq = v, dq = e.second;
                        }
                        acc = dq == t;
                    }
                } else {
                    t = dk == 3 ? sample_from(dist, rng) : spec_pick(dist, drafts[dk], rng, acc);
                }
                ++n[t], kept += acc;
            }
            double chi = 0;
            int df = -1, outside = 0;
            for (const auto& e : dist) {
                const double want = e.second * N, got = n.count(e.first) ? n[e.first] : 0;
                if (want >= 5) chi += (got - want) * (got - want) / want, ++df;
            }
            for (const auto& kv : n) {
                bool in = false;
                for (const auto& e : dist) in |= e.first == kv.first;
                if (!in) outside += kv.second;
            }
            const double p = chi_p(chi, df);
            const bool ok = p > 1e-4 && outside == 0;
            fails += !ok;
            std::printf("check sampling: temperature %.1f top_p %.2f top_k %d, %s: chi-square %.1f (%d df), p %.3g, "
                        "drafts kept %.1f%%%s - %s\n", sc.temp, sc.top_p, sc.top_k,
                        dk == 3 ? "plain pick" : dk == 0 ? "the likeliest draft" : dk == 1 ? "a less likely draft"
                        : dk == 2 ? "an impossible draft" : dk == 4 ? "the noise's draw" : "a draft drawn with the same noise",
                        chi, df, p, 100.0 * kept / N, outside ? " (tokens outside the distribution)" : "",
                        ok ? "ok" : "FAIL");
        }
    }
    std::printf(fails ? "check sampling: FAILED (%d)\n" : "check sampling: the distribution is kept\n", fails);
    return fails ? 1 : 0;
}

void check_hardware(int n_gpu, bool serve) {
    auto refuse = [&](const std::string& m) {   // (--serve: the server prints a NOTE line)
        if (serve) std::printf("NOTE maya-ik2: %s\n", m.c_str()), std::fflush(stdout);
        die(m);
    };
    const bool force = getenv("IK2_UNSUPPORTED") && std::atoi(getenv("IK2_UNSUPPORTED"));
    const std::string run_anyway = " (IK2_UNSUPPORTED=1 runs it anyway, untested)";
    int nd = 0;
    const cudaError_t e = cudaGetDeviceCount(&nd);
#ifdef MAYA_USE_HIP
    const char* vendor = "AMD";
#elif defined(MAYA_USE_SYCL)
    const char* vendor = "Intel";
#else
    const char* vendor = "NVIDIA";
#endif
    if (e != cudaSuccess || nd < 1)
        refuse(std::string("no ") + vendor + " GPU visible (" + (e != cudaSuccess ? cudaGetErrorString(e) : "0 devices") +
            "): Inkling 2 needs one " + vendor + " GPU");
    // (--gpus N, N up to 1 + kMaxPeers: GPU 0 and N - 1 GPUs with further shares of the experts, the split)
    if (n_gpu < 1 || n_gpu > 1 + kMaxPeers)
        refuse("--gpus " + std::to_string(n_gpu) + ": Inkling 2 runs on 1 .. " + std::to_string(1 + kMaxPeers) + " GPUs");
    const bool old_two = (getenv("IK2_EP") && std::atoi(getenv("IK2_EP"))) || (getenv("IK2_TP") && std::atoi(getenv("IK2_TP")));
    if (n_gpu == 2 && old_two && !force)
        refuse("--gpus 2 with IK2_EP=1 / IK2_TP=1: the older two-GPU modes are not supported (without them: "
               "the two-GPU split)" + run_anyway);
    if (n_gpu > 2 && old_two)
        refuse("--gpus " + std::to_string(n_gpu) + " with IK2_EP=1 / IK2_TP=1: the older modes are two GPUs only "
               "(without them: the split over all " + std::to_string(n_gpu) + ")");
#ifdef MAYA_USE_HIP   // (the split runs GPU 0 on the offload path, not checked on AMD yet)
    if (n_gpu >= 2 && !force)
        refuse("--gpus " + std::to_string(n_gpu) + ": " + (n_gpu == 2 ? "two" : "several") +
               " AMD GPUs are not supported yet" + run_anyway);
#endif
#ifdef MAYA_USE_SYCL   // (Intel: one GPU and the offload path - the compat layer has no second device)
    if (n_gpu >= 2) refuse("--gpus " + std::to_string(n_gpu) + ": more than one Intel GPU is not supported yet");
#endif
    if (n_gpu >= 2 && nd < n_gpu)
        refuse("--gpus " + std::to_string(n_gpu) + ": " + std::to_string(nd) + " GPU" + (nd == 1 ? "" : "s") + " visible");
    for (int d = 0; d < std::min(n_gpu, nd); ++d) {
        cudaDeviceProp p{};
        CU(cudaGetDeviceProperties(&p, d));
#ifdef MAYA_USE_HIP
        // (AMD, Linux: every arch of this build - include/maya/hip_compat; the device check of the build's arch
        //  list stops a card it has no code for with a clear line, as the other engines)
        std::string arch = p.gcnArchName;
        arch = arch.substr(0, arch.find(':'));
        const std::string gpu = "GPU " + std::to_string(d) + " (" + p.name + ", " + arch + ")";
        if ((std::string(",") + MAYA_HIP_ARCHS + ",").find("," + arch + ",") == std::string::npos)
            refuse("this build has no kernels for " + gpu + ": it is built for " + MAYA_HIP_ARCHS +
                   " (add " + arch + " to CMAKE_HIP_ARCHITECTURES and rebuild)");
        if (arch.rfind("gfx11", 0) != 0 && arch.rfind("gfx12", 0) != 0 && !force)   // (the matrix-core prompt paths)
            refuse(gpu + ": maya-ik2 on AMD needs an RDNA 3 / 3.5 / 4 GPU (gfx11 / gfx12)" + run_anyway);
#else
        const std::string gpu = "GPU " + std::to_string(d) + " (" + p.name + ", sm_" + std::to_string(p.major) +
                                std::to_string(p.minor) + ")";
        if (p.major < 7) refuse(gpu + " is too old: maya-ik2 needs an NVIDIA GPU of sm_70 (Volta) or newer");
#endif
        CU(cudaSetDevice(d));
#ifndef MAYA_USE_HIP   // (a kernel of this build for the GPU: none when its arch is not in the list)
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, unpack_segments_kernel) != cudaSuccess) {
            (void) cudaGetLastError();
            refuse("this build has no kernels for " + gpu + ": add " + std::to_string(p.major) + std::to_string(p.minor) +
                " to CMAKE_CUDA_ARCHITECTURES and rebuild");
        }
#endif
        // (a card that does not hold every expert takes the offload path: a tier of them in VRAM, the rest in RAM;
        //  under 7 GiB - an 8 GB card's - the dense weights, the caches and the smallest tier do not fit beside)
#ifdef MAYA_USE_HIP   // (AMD: a discrete card from 12 GB - 11 GiB - on the offload path; an APU as before, 22 GiB)
        if (p.totalGlobalMem < ((p.integrated ? 22ull : 11ull) << 30) && !force) {
            char m[64];
            std::snprintf(m, sizeof m, "%.1f GB", (double) p.totalGlobalMem / 1e9);
            refuse(gpu + " has " + m + ", Inkling 2 needs " +
                   (p.integrated ? "24 GB of the APU's memory" : "an AMD card of 12 GB or more") + run_anyway);
        }
#else
        if (p.totalGlobalMem < (7ull << 30) && !force) {
            char m[64];
            std::snprintf(m, sizeof m, "%.1f GB", (double) p.totalGlobalMem / 1e9);
            refuse(gpu + " has " + m + ", Inkling 2 needs a card of 8 GB or more" + run_anyway);
        }
#endif
    }
    CU(cudaSetDevice(0));
}

// ---- IK2_HOT: the offload path's VRAM tier follows the answers (maya-hy4's HY4_HOT, maya-ds4's learned profile).
// Which experts sit in VRAM - GPU 0's tier slots and each other GPU's blocks - moves a layer at a time: an expert in
// host memory that the answers pick more than one in VRAM (by more than ratio x + margin picks: a copy costs about the
// misses of a few tokens) takes its place.  The scores: GPU 0's heat (the token path's and the verify windows' picks;
// a prompt's routing predicts an answer's poorly) since the last round, older picks fading over `horizon` tokens; a
// start without a saved file seeds them with the profile's counts (IK2_WARM) as horizon / 4 tokens of history.  The
// swaps run where nothing reads the slots: between requests (the serve loop's wait for its next line, a few at a
// time, stopping when a line comes - after at least IK2_HOT_MIN_MS, by default a hundredth of the last request's
// time) and right after the load (the saved scores' placement: the warm start); the tables are written after them,
// so no token sees a half-moved expert.  Every choice the load makes (lane parity or mode A, the split and its
// dealing, drafting) is made on the profile's placement before the warm start's swaps, and an expert's rows are the
// same kernels on the same bytes wherever it sits (mode A: the resident kernels; lane parity: ik2_exact.h's on a GPU
// and on the CPU lane alike) - so the answers are those of IK2_HOT=0, bit for bit.  The scores are saved after every
// round to IK2_HOT_FILE (default ik2-expert-hot.bin beside the model's first file: this PC's, this model's) and read
// at the next start.  GPU 0's tier experts have no copy in RAM (the load pins only the rest): one leaving VRAM gets
// one first (its rows' pages on the CPU lane's NUMA nodes as at the load, then pinned) while the RAM's available
// memory stays above a tenth of the total - else GPU 0's swaps wait and the other GPUs' go on.
struct HotState {
    bool on = false;
    int log = 0;                            // IK2_HOT_LOG: 1 a line a round, 2 every swap too
    std::string file;
    double horizon = 4096.0, ratio = 1.25, margin = 2.0, min_ms = -1.0;
    size_t max_swaps = (size_t) 1 << 30;    // IK2_HOT_SWAPS: a round's swaps at most
    std::vector<float> score;               // [n_layer * E]
    std::vector<uint32_t> prev;             // GPU 0's heat at the last round
    std::vector<int8_t> where;              // -1 host memory, 0 GPU 0's tier, 1 + p the split's peer p
    std::vector<std::vector<const uint8_t*>> ptab;   // [peer][n_layer * E] its block of the expert (T.tab's mirror)
    std::vector<std::pair<int, int>> plan;  // (hot, cold) keys, the most gain first
    size_t next = 0;
    bool fresh = false;                     // a line was served since the last round
    bool pool = false;                      // the places dealt a slot size at a time, not a layer at a time (hot_round)
    double last_req_s = 0, t_line = 0;
    long long ram_left = 0;                 // bytes of new host copies the RAM allows this round
    uint8_t* bounce = nullptr;              // (pinned: a GPU 0 slot's bytes on their way to its host copy)
    size_t bounce_bytes = 0;
    int numa = 1;
    long long swaps = 0, rounds = 0, n_host = 0, waits_ram = 0;
    double t_swap = 0;
    unsigned long long picks = 0, held = 0, picks_all = 0, held_all = 0;
};
HotState g_hot;

long long hot_mem_avail(long long* total) {
    long long av = -1, tot = -1;
#ifndef _WIN32
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char ln[256];
        while (std::fgets(ln, sizeof ln, f)) {
            if (!std::strncmp(ln, "MemAvailable:", 13)) av = std::atoll(ln + 13) * 1024;
            if (!std::strncmp(ln, "MemTotal:", 9)) tot = std::atoll(ln + 9) * 1024;
        }
        std::fclose(f);
    }
#endif
    if (total) *total = tot;
    return av;
}
inline bool hot_has_host(const Model& M, int key) {
    const Layer& Ly = M.L[(size_t) key / M.c.E];
    return Ly.nopin.empty() || !Ly.nopin[(size_t) key % M.c.E];
}
void hot_save(const Model& M) {
    if (g_hot.file.empty()) return;
    const std::string tmp = g_hot.file + ".tmp";
    FILE* o = std::fopen(tmp.c_str(), "wb");
    if (!o) return;
    const char magic[8] = {'I', 'K', '2', 'H', 'O', 'T', '1', 0};
    const int32_t hdr[2] = {(int32_t) M.c.n_layer, (int32_t) M.c.E};
    bool ok = std::fwrite(magic, 1, 8, o) == 8 && std::fwrite(hdr, 4, 2, o) == 2 &&
              std::fwrite(g_hot.score.data(), 4, g_hot.score.size(), o) == g_hot.score.size();
    ok = std::fclose(o) == 0 && ok;
#ifdef _WIN32   // (Windows: rename does not replace a file - the scores were kept from a PC's first answers only)
    if (ok) std::remove(g_hot.file.c_str());
#endif
    if (!ok || std::rename(tmp.c_str(), g_hot.file.c_str()) != 0) std::remove(tmp.c_str());
}
bool hot_read(const Model& M) {
    FILE* f = std::fopen(g_hot.file.c_str(), "rb");
    if (!f) return false;
    char magic[8] = {};
    int32_t hdr[2] = {};
    std::vector<float> s((size_t) M.c.n_layer * M.c.E);
    const bool ok = std::fread(magic, 1, 8, f) == 8 && !std::memcmp(magic, "IK2HOT1", 8) && std::fread(hdr, 4, 2, f) == 2 &&
                    hdr[0] == M.c.n_layer && hdr[1] == M.c.E && std::fread(s.data(), 4, s.size(), f) == s.size();
    std::fclose(f);
    if (ok) g_hot.score.swap(s);
    return ok;
}
// GPU 0's heat since the last round into the scores; the round's swaps planned (hot_do runs them)
void hot_round(const Model& M, bool heat) {
    const Config& c = M.c;
    const int E = c.E, nE = c.n_layer * E;
    if (heat) {
        std::vector<uint32_t> h((size_t) nE);
        CU(cudaSetDevice(0));
        CU(cudaMemcpy(h.data(), g_offs.heat, (size_t) nE * 4, cudaMemcpyDeviceToHost));
        unsigned long long picks = 0, held = 0;
        for (int i = 0; i < nE; ++i) {
            const uint32_t d = h[(size_t) i] - g_hot.prev[(size_t) i];
            picks += d, held += g_hot.where[(size_t) i] >= 0 ? d : 0;
        }
        g_hot.prev.swap(h);
        if (!picks) return;   // (nothing answered since: the plan as it was)
        g_hot.picks = picks, g_hot.held = held, g_hot.picks_all += picks, g_hot.held_all += held;
        const double toks = (double) picks / ((double) c.K * std::max<size_t>(1, M.V.size()));
        const float decay = (float) std::exp(-toks / g_hot.horizon);
        for (int i = 0; i < nE; ++i) g_hot.score[(size_t) i] = g_hot.score[(size_t) i] * decay + (float) (g_hot.prev[(size_t) i] - h[(size_t) i]);
    }
    long long tot = 0;
    const long long av = hot_mem_avail(&tot);
    g_hot.ram_left = av > 0 && tot > 0 ? std::max(0LL, av - tot / 10) : 0;
    std::vector<std::tuple<float, int, int>> pl;
    std::vector<int> ram, res;
    auto deal = [&](const std::vector<float>& S) {   // (a group's swaps: its most picked in RAM for its least picked in VRAM)
        if (ram.empty() || res.empty()) return;
        std::sort(ram.begin(), ram.end(), [&](int a, int b) { return S[a] != S[b] ? S[a] > S[b] : a < b; });
        std::sort(res.begin(), res.end(), [&](int a, int b) { return S[a] != S[b] ? S[a] < S[b] : a < b; });
        for (size_t i = 0; i < std::min(ram.size(), res.size()); ++i) {
            const float sh = S[(size_t) ram[i]], sc = S[(size_t) res[i]];
            if (!(sh > g_hot.ratio * sc + g_hot.margin)) break;
            pl.emplace_back(sh - sc, ram[i], res[i]);
        }
    };
    if (g_hot.pool) {
        // (the bus-fetch decode mode on one GPU: the GPU fetches every miss itself, so a miss costs its bytes whichever
        //  layer it is in - a slot size's places go to the most picked experts of all its layers, a looped layer's
        //  expert counting its picks of every visit.  The scores the places go by: the answers' picks and, beside
        //  them, IK2_HOT_PRIOR tokens (2048) of every expert picked alike, a layer's visits counted - so a text unlike
        //  the answers before it still finds the looped layers' experts first.)
        const ExpertCache& ECp = g_dev[0].EC;
        static const double prior_toks = getenv("IK2_HOT_PRIOR") ? std::max(0.0, std::atof(getenv("IK2_HOT_PRIOR"))) : 2048.0;
#ifdef MAYA_USE_SYCL   // (IK2_HOT_CORE=keep: a looped layer's expert in VRAM is never given up - tests)
        static const bool keep_core = getenv("IK2_HOT_CORE") && !std::strcmp(getenv("IK2_HOT_CORE"), "keep");
#endif
        std::vector<int> vis_l((size_t) c.n_layer, 0);
        for (const auto& Vi : M.V) ++vis_l[(size_t) Vi.l];
        std::vector<float> Sp(g_hot.score);
        for (int i = 0; i < nE; ++i) Sp[(size_t) i] += (float) (prior_toks * c.K * vis_l[(size_t) i / E] / E);
        for (size_t pool = 0; pool < ECp.pools.size(); ++pool) {
            ram.clear(), res.clear();
            for (int i = 0; i < nE; ++i) {
                if (ECp.layer_pool[(size_t) i / E] != (int) pool) continue;
                if (g_lend.placed.size() == (size_t) nE && g_lend.placed[(size_t) i]) continue;
#ifdef MAYA_USE_SYCL   // (in a work buffer's rows already: left where it is)
                if (g_wl.on && g_wl.placed[(size_t) i]) continue;
                if (keep_core && g_hot.where[(size_t) i] >= 0 && vis_l[(size_t) i / E] > 1) continue;
#endif
                (g_hot.where[(size_t) i] < 0 ? ram : res).push_back(i);
            }
            deal(Sp);
        }
        g_lend.value.assign(Sp.begin(), Sp.end());   // (the lent rows take the next most picked by these scores)
#ifdef MAYA_USE_SYCL   // (and not by the load's order)
        g_tier_rank.clear();
#endif
    } else
        for (int l = 0; l < c.n_layer; ++l) {
            ram.clear(), res.clear();
            for (int e = 0; e < E; ++e) (g_hot.where[(size_t) l * E + e] < 0 ? ram : res).push_back(l * E + e);
            deal(g_hot.score);
        }
    std::stable_sort(pl.begin(), pl.end(), [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
    if (pl.size() > g_hot.max_swaps) pl.resize(g_hot.max_swaps);
    g_hot.plan.clear();
    for (const auto& t : pl) g_hot.plan.emplace_back(std::get<1>(t), std::get<2>(t));
    g_hot.next = 0;
    ++g_hot.rounds;
}
// the tables after swaps: GPU 0's (off_tables), who holds what (g_hold_d, g_fhold_d), and every peer's rows of the
// layers a swap touched (any GPU's: a peer's token table marks the experts in RAM it fetches - in parts, all of them)
void hot_tables(Model& M, const std::vector<char>& touched) {
    const Config& c = M.c;
    const int E = c.E, nE = c.n_layer * E;
    ExpertCache& EC = g_dev[0].EC;
    ++EC.tick;
    g_offs.tick = ~0ull;
    off_tables(M);
    CU(cudaSetDevice(0));
    if (g_hold_d) CU(cudaMemcpy(g_hold_d, g_held.data(), (size_t) nE, cudaMemcpyHostToDevice));
    if (g_fhold_d) {
        std::vector<uint8_t> h(g_held);
        for (int i = 0; i < nE; ++i)
            if (!h[(size_t) i] && !g_fby.empty()) h[(size_t) i] = g_fby[(size_t) i];
        CU(cudaMemcpy(g_fhold_d, h.data(), (size_t) nE, cudaMemcpyHostToDevice));
    }
    std::vector<const uint8_t*> row((size_t) E);
    for (int p = 0; p < g_n_peer; ++p) {
        TwoGpu& T = g_peer[p];
        CU(cudaSetDevice(T.dev));
        for (int l = 0; l < c.n_layer; ++l) {
            if (!touched[(size_t) l]) continue;
            const uint8_t* const* src = g_hot.ptab[(size_t) p].data() + (size_t) l * E;
            CU(cudaMemcpy(T.tab[(size_t) l], src, (size_t) E * sizeof(void*), cudaMemcpyHostToDevice));
            // (prompts on every GPU read a held expert's bytes through their own copy of this table: kept as now)
            if (p < kMaxPeers && g_pfx.by[p] && (size_t) l < g_pfx.by[p]->tab.size())
                std::copy(src, src + E, g_pfx.by[p]->tab[(size_t) l].begin());
            if (p == 0 && (size_t) l < g_pf1.tab.size()) g_pf1.tab[(size_t) l].clear();   // (IK2_PF_GPU1: read again)
            if ((size_t) l < T.ftab.size() && T.ftab[(size_t) l]) {
                for (int e = 0; e < E; ++e) {
                    const uint8_t f = g_fby.empty() ? 0 : g_fby[(size_t) l * E + e];
                    row[(size_t) e] = src[e] ? src[e] : f == p + 1 || f == kPartBy ? kFetchHere : nullptr;
                }
                CU(cudaMemcpy(T.ftab[(size_t) l], row.data(), (size_t) E * sizeof(void*), cudaMemcpyHostToDevice));
            }
        }
    }
    CU(cudaSetDevice(0));
}
// a GPU 0 tier expert's copy in RAM (Linux, the load's pin_later blocks): its rows' pages on the lane's NUMA nodes,
// its bytes from the slot, its pages pinned - those it shares with a neighbour that has a copy are pinned already
bool hot_pin_copy(Model& M, int key, const uint8_t* slot) {
#ifdef _WIN32
    (void) M, (void) key, (void) slot;
    return false;
#else
    const Config& c = M.c;
    Layer& Ly = M.L[(size_t) key / c.E];
    const int e = key % c.E;
    const size_t sb = Ly.slot_bytes;
    uint8_t* hp = (uint8_t*) Ly.host[0] + (size_t) e * sb;
    const uintptr_t pg = hot_page(), s0 = (uintptr_t) hp, s1 = s0 + sb;
    uintptr_t a = s0 & ~(pg - 1), b = (s1 + pg - 1) & ~(pg - 1);
    if ((s0 & (pg - 1)) && e > 0 && !Ly.nopin[(size_t) e - 1]) a += pg;
    if ((s1 & (pg - 1)) && e + 1 < c.E && !Ly.nopin[(size_t) e + 1]) b -= pg;
    if (g_hot.numa > 1) {
        std::vector<ik2::lane::Span> sp;
        const int R[3] = {c.F, c.F, c.C};
        size_t ro = 0;
        if (Ly.ty[0] == kEXL3)   // (an EXL3 expert: its bytes in parts, as at the load)
            for (int q = 0; q < g_hot.numa; ++q) {
                const size_t a0 = sb * q / g_hot.numa / 4096 * 4096, a1 = q + 1 == g_hot.numa ? sb : sb * (q + 1) / g_hot.numa / 4096 * 4096;
                sp.push_back({hp + a0, a1 - a0, q});
            }
        for (int r = 0; r < 3 && Ly.ty[0] != kEXL3; ro += Ly.eb[r], ++r) {
            if (Ly.eb[r] == 0 || Ly.eb[r] % (size_t) R[r]) continue;
            const size_t rb = Ly.eb[r] / (size_t) R[r];
            for (int q = 0; q < g_hot.numa; ++q) {
                const int r0 = ik2::lane::part_row(q, R[r], g_hot.numa), r1 = ik2::lane::part_row(q + 1, R[r], g_hot.numa);
                sp.push_back({hp + ro + (size_t) r0 * rb, (size_t) (r1 - r0) * rb, q});
            }
        }
        ik2::lane::place(sp);
    }
    CU(cudaSetDevice(0));
    CU(cudaMemcpy(g_hot.bounce, slot, sb, cudaMemcpyDeviceToHost));
    std::memcpy(hp, g_hot.bounce, sb);
    if (b > a) {
        if (cudaHostRegister((void*) a, b - a, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, (void*) a, 0) != cudaSuccess || dp != (void*) a) {
            cudaGetLastError();
            cudaHostUnregister((void*) a);
            return false;
        }
    }
    Ly.nopin[(size_t) e] = 0;
    if (Ly.hotpin.empty()) Ly.hotpin.assign((size_t) c.E, 0);
    Ly.hotpin[(size_t) e] = 1;
    g_hot.ram_left -= (long long) (b > a ? b - a : 0);
    ++g_hot.n_host;
    return true;
#endif
}
// The RAM for experts about to be pinned (Linux; need: bytes): more than the PC has at all (MemTotal less 1 GiB for the
// system) - a refusal in one line, before the pinning fills the RAM and the system ends the engine; more than is free
// now - a NOTE, and the load goes on (what the free figure leaves out, a ZFS cache or swap, may still make room).
// IK2_UNSUPPORTED=1: no refusal.  what: the line's start, a %.1f for the GiB; more: the other way out to name.
void pin_ram_check(size_t need, const char* what, const char* more) {
    long long tot = 0;
    const long long av = hot_mem_avail(&tot);
    if (av <= 0 || (long long) need <= av) return;
    char m[480], w[160];
    std::snprintf(w, sizeof w, what, need / 1073741824.0);
    if (tot > 0 && (long long) need + (1LL << 30) > tot && !(getenv("IK2_UNSUPPORTED") && std::atoi(getenv("IK2_UNSUPPORTED")))) {
        std::snprintf(m, sizeof m, "%s and this PC has %.1f GiB in all: a smaller context (--max-context), %s or more "
                      "RAM (IK2_UNSUPPORTED=1 tries anyway)", w, tot / 1073741824.0, more);
        std::printf("NOTE maya-ik2: %s\n", m), std::fflush(stdout);
        die(m);
    }
    std::printf("NOTE maya-ik2: %s, %.1f GiB is free now - other programs' memory may have to make room (the load may "
                "run out of memory)\n", w, av / 1073741824.0);
    std::fflush(stdout);
}
// an expert without its copy in RAM (nopin: GPU 0's tier, or split_unpin_plan's) given one from where the files are
// mapped, its pages pinned as hot_pin_copy's (those it shares with a neighbour that has a copy are pinned already);
// the bytes it pinned in *pinned
bool pin_from_file(Model& M, int key, size_t* pinned) {
#ifdef _WIN32
    (void) M, (void) key, (void) pinned;
    return false;
#else
    const Config& c = M.c;
    Layer& Ly = M.L[(size_t) key / c.E];
    const int e = key % c.E;
    if (Ly.nopin.empty() || !Ly.nopin[(size_t) e]) return true;
    const size_t sb = Ly.slot_bytes;
    uint8_t* hp = (uint8_t*) Ly.host[0] + (size_t) e * sb;
    const uintptr_t pg = hot_page(), s0 = (uintptr_t) hp, s1 = s0 + sb;
    uintptr_t a = s0 & ~(pg - 1), b = (s1 + pg - 1) & ~(pg - 1);
    if ((s0 & (pg - 1)) && e > 0 && !Ly.nopin[(size_t) e - 1]) a += pg;
    if ((s1 & (pg - 1)) && e + 1 < c.E && !Ly.nopin[(size_t) e + 1]) b -= pg;
    size_t off = 0;
    for (int r = 0; r < 3; off += Ly.eb[r], ++r)
        if (Ly.eb[r]) std::memcpy(hp + off, Ly.fh[r] + (size_t) e * Ly.fstride[r], Ly.eb[r]);
    if (b > a) {
        if (cudaHostRegister((void*) a, b - a, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, (void*) a, 0) != cudaSuccess || dp != (void*) a) {
            cudaGetLastError();
            cudaHostUnregister((void*) a);
            return false;
        }
    }
    Ly.nopin[(size_t) e] = 0;
    if (Ly.pin_edge.empty()) Ly.pin_edge.assign((size_t) c.E, 0);
    Ly.pin_edge[(size_t) e] = 1;   // (its end pages may be its neighbours' pinned pieces: copy_in splits it there)
    if (pinned) *pinned = b > a ? b - a : 0;
    return true;
#endif
}
// after the split (or none): split_unpin_plan's experts that no GPU took read and pinned now - checked against the
// free RAM first, so a PC that cannot hold them is told so before it runs out of memory
void split_pin_rest(Model& M, ExpertCache& EC) {
    if (!g_split_unpin) return;
    const Config& c = M.c;
    const int E = c.E, nE = c.n_layer * E;
    std::vector<int> rest;
    size_t need = 0;
    for (int i = 0; i < nE; ++i) {
        const Layer& Ly = M.L[(size_t) i / E];
        if (Ly.nopin.empty() || !Ly.nopin[(size_t) (i % E)] || EC.loc[(size_t) i] >= 0) continue;
        if (g_two.on && !g_held.empty() && g_held[(size_t) i]) continue;
        rest.push_back(i), need += Ly.slot_bytes;
    }
    if (rest.empty()) return;
    pin_ram_check(need, "the experts no GPU holds need %.1f GiB more of RAM", "more VRAM");
    size_t pinned = 0;
    for (int i : rest) {
        size_t p = 0;
        if (!pin_from_file(M, i, &p))
            die("the split: an expert no GPU took could not be pinned (IK2_SPLIT_PIN=1: every one pinned at the load)");
        pinned += p;
    }
    std::printf("the split: %zu experts no GPU took (%.1f GiB) read and pinned after it\n", rest.size(),
                pinned / 1073741824.0);
    std::fflush(stdout);
}
// up to n of the plan's swaps: the GPUs idle, each pair's hot expert into its cold one's slot or block (GPU 0's cold
// one copied to RAM first where it has no copy there), every GPU's copies at once, then the tables
size_t hot_do(Model& M, size_t n) {
    const Config& c = M.c;
    const int E = c.E;
    ExpertCache& EC = g_dev[0].EC;
    const double t0 = now();
    for (int d = 0; d <= g_n_peer; ++d) {
        CU(cudaSetDevice(d ? g_peer[d - 1].dev : 0));
        CU(cudaDeviceSynchronize());
    }
    std::vector<char> touched((size_t) c.n_layer, 0);
    std::vector<std::pair<int, int>> done;
    const uint64_t b0 = EC.bytes_up;
    size_t k = 0;
    for (; g_hot.next < g_hot.plan.size() && k < n; ++g_hot.next, ++k) {
        const int h = g_hot.plan[g_hot.next].first, cd = g_hot.plan[g_hot.next].second;
        if (g_hot.where[(size_t) h] >= 0 || g_hot.where[(size_t) cd] < 0) continue;   // (moved since it was planned)
        const int l = h / E, w = g_hot.where[(size_t) cd];
        Layer& Ly = M.L[(size_t) l];
        if (!hot_has_host(M, h)) continue;   // (a host expert without its bytes: never on the load's layout)
        uint8_t* dst = nullptr;
        if (w == 0) {
            auto& P = EC.pools[(size_t) EC.layer_pool[(size_t) l]];
            const int s = EC.loc[(size_t) cd];
            dst = P.at(s);
            if (!hot_has_host(M, cd)) {
                if (g_hot.ram_left < (long long) Ly.slot_bytes || !g_hot.bounce || !hot_pin_copy(M, cd, dst)) {
                    ++g_hot.waits_ram;
                    continue;
                }
            }
            CU(cudaSetDevice(0));
            EC.copy_in(Ly, h % E, dst, g_s);
            EC.loc[(size_t) h] = s, EC.loc[(size_t) cd] = -1, P.owner[(size_t) s] = h;
        } else {
            TwoGpu& T = g_peer[w - 1];
            auto& pt = g_hot.ptab[(size_t) w - 1];
            if (!hot_has_host(M, cd)) {   // (split_unpin_plan's: its copy in RAM first, from the files)
                size_t pb = 0;
                if (g_hot.ram_left < (long long) Ly.slot_bytes || !pin_from_file(M, cd, &pb)) {
                    ++g_hot.waits_ram;
                    continue;
                }
                g_hot.ram_left -= (long long) pb;
            }
            dst = (uint8_t*) pt[(size_t) cd];
            CU(cudaSetDevice(T.dev));
            EC.copy_in(Ly, h % E, dst, T.s);
            pt[(size_t) h] = dst, pt[(size_t) cd] = nullptr;
            T.own[(size_t) h] = 1, T.own[(size_t) cd] = 0;
            g_held[(size_t) h] = (uint8_t) w, g_held[(size_t) cd] = 0;
        }
        if (!g_fby.empty()) g_fby[(size_t) cd] = g_fby[(size_t) h], g_fby[(size_t) h] = 0;
        g_hot.where[(size_t) h] = (int8_t) w, g_hot.where[(size_t) cd] = -1;
        touched[(size_t) l] = 1, touched[(size_t) (cd / E)] = 1;
        done.emplace_back(h, cd);
    }
    EC.bytes_up = b0;
    if (done.empty()) return k;
    for (int d = 0; d <= g_n_peer; ++d) {
        CU(cudaSetDevice(d ? g_peer[d - 1].dev : 0));
        CU(cudaDeviceSynchronize());
    }
    hot_tables(M, touched);
    g_hot.swaps += (long long) done.size();
    g_hot.t_swap += now() - t0;
    if (g_hot.log > 1)
        for (const auto& pr : done)
            std::fprintf(stderr, "hot: layer %d expert %d (%.1f) in, %d (%.1f) out\n", pr.first / E, pr.first % E,
                         g_hot.score[(size_t) pr.first], pr.second % E, g_hot.score[(size_t) pr.second]);
    return k;
}
void hot_say(FILE* o, const char* what) {
    std::fprintf(o, "hot: %s - round %lld: %.1f%% of %llu picks held in VRAM (%.1f%% since the start); %zu swaps planned, "
                    "%lld made in all (%.2f s), %lld RAM copies of GPU 0's experts made, %lld waited for RAM\n", what,
                 g_hot.rounds, g_hot.picks ? 100.0 * g_hot.held / g_hot.picks : 0.0, g_hot.picks,
                 g_hot.picks_all ? 100.0 * g_hot.held_all / g_hot.picks_all : 0.0, g_hot.plan.size(), g_hot.swaps,
                 g_hot.t_swap, g_hot.n_host, g_hot.waits_ram);
    std::fflush(o);
}
// at the load's end (the offload path, every choice made): where each expert sits, the scores (the saved file's, else
// the profile's counts), then the file's placement by swaps (the warm start)
void hot_init(Model& M, const std::string& model, const std::vector<double>& prof) {
    const char* he = getenv("IK2_HOT");
    if ((he && *he && !std::atoi(he)) || !g_off || g_offs.tab || !g_offs.heat || g_tp || g_ep) return;
    const Config& c = M.c;
    // (by default for IQ experts - Inkling 2 Small: 3x V100 256K decode 16.1 -> 28.4 tok/s warm, the same tokens;
    //  Inkling 2 Mini's NVFP4 / Q8_0 tier measured no faster on 2x V100 at 8 GB (39.4 vs 40.3 over both orders):
    //  IK2_HOT=1 there)
    bool iq = false;
    for (int l = 0; l < c.n_layer; ++l) iq = iq || lane_iq(M.L[(size_t) l].ty[0]) || lane_iq(M.L[(size_t) l].ty[2]);
    // (IK2_HOT_POOL=1: the places dealt a slot size at a time - one GPU's bus-fetch mode; tests until its rule is in)
#ifdef MAYA_USE_SYCL   // (Intel: on for every type and dealt a slot size at a time - the GPU fetches every miss itself)
    const bool pool = true;
#else
    const bool pool = !g_lane && !g_two.on && getenv("IK2_HOT_POOL") && std::atoi(getenv("IK2_HOT_POOL")) > 0;
    if (!iq && !(he && *he)) return;
#endif
    const int E = c.E, nE = c.n_layer * E;
    ExpertCache& EC = g_dev[0].EC;
    g_hot.where.assign((size_t) nE, -1);
    for (int i = 0; i < nE; ++i) {
        const int l = i / E, s = EC.loc[(size_t) i];
        if (s >= 0 && s < EC.pools[(size_t) EC.layer_pool[(size_t) l]].n_active) g_hot.where[(size_t) i] = 0;
        else if (g_two.on && g_held[(size_t) i]) g_hot.where[(size_t) i] = (int8_t) g_held[(size_t) i];
    }
    bool any = false;   // (a layer with experts both in VRAM and in RAM)
    for (int l = 0; l < c.n_layer && !any; ++l) {
        int nv = 0;
        for (int e = 0; e < E; ++e) nv += g_hot.where[(size_t) l * E + e] >= 0;
        any = nv > 0 && nv < E;
    }
    if (pool) {   // (a slot size's places move between its layers)
        int nv = 0;
        for (int i = 0; i < nE; ++i) nv += g_hot.where[(size_t) i] >= 0;
        any = nv > 0 && nv < nE;
    }
    g_hot.pool = pool;
    if (!any) {
        std::printf("hot: nothing to move (no layer holds some of its experts in VRAM and the rest in RAM)\n");
        return;
    }
    g_hot.ptab.assign((size_t) g_n_peer, std::vector<const uint8_t*>((size_t) nE, nullptr));
    for (int p = 0; p < g_n_peer; ++p) {
        CU(cudaSetDevice(g_peer[p].dev));
        for (int l = 0; l < c.n_layer; ++l)
            CU(cudaMemcpy(g_hot.ptab[(size_t) p].data() + (size_t) l * E, g_peer[p].tab[(size_t) l], (size_t) E * sizeof(void*),
                          cudaMemcpyDeviceToHost));
    }
    CU(cudaSetDevice(0));
    if (const char* v = getenv("IK2_HOT_HORIZON"); v && std::atof(v) > 0) g_hot.horizon = std::atof(v);
    if (const char* v = getenv("IK2_HOT_SWAPS"); v && *v) g_hot.max_swaps = (size_t) std::max(0LL, std::atoll(v));
    if (const char* v = getenv("IK2_HOT_MIN_MS"); v && *v) g_hot.min_ms = std::atof(v);
    g_hot.log = getenv("IK2_HOT_LOG") ? std::atoi(getenv("IK2_HOT_LOG")) : 0;
    if (const char* f = getenv("IK2_HOT_FILE"); f && *f) g_hot.file = f;
    else {   // (beside the profile the setup gives - Maya's data folder: this PC's - else beside the model)
        const char* wf = getenv("IK2_WARM");
        const std::string base = wf && *wf && std::strcmp(wf, "1") ? std::string(wf) : model;
        const size_t sl = base.find_last_of("/\\"), ms = model.find_last_of("/\\");
        std::string stem = model.substr(ms == std::string::npos ? 0 : ms + 1);
        if (const size_t dash = stem.find("-0000"); dash != std::string::npos) stem.resize(dash);
        if (stem.size() > 5 && stem.compare(stem.size() - 5, 5, ".gguf") == 0) stem.resize(stem.size() - 5);
        for (char& ch : stem) ch = std::isalnum((unsigned char) ch) || ch == '-' || ch == '_' || ch == '.' ? ch : '_';
        g_hot.file = (sl == std::string::npos ? std::string(".") : base.substr(0, sl)) + "/ik2-expert-hot-" + stem + ".bin";
    }
    bool have = false;
    if (g_hot.file != "none") have = hot_read(M);
    else g_hot.file.clear();
    if (!have) {   // (the profile's counts as horizon / 4 tokens of each layer's picks; none: no history)
        g_hot.score.assign((size_t) nE, 0.0f);
        std::vector<int> visits((size_t) c.n_layer, 0);
        for (const auto& Vi : M.V) ++visits[(size_t) Vi.l];
        for (int l = 0; !prof.empty() && !pool && l < c.n_layer; ++l) {   // (dealt by slot size: hot_round's even prior)
            double tot = 0;
            for (int e = 0; e < E; ++e) tot += prof[(size_t) l * E + e];
            const double want = g_hot.horizon / 4.0 * c.K * visits[(size_t) l];
            for (int e = 0; tot > 0 && e < E; ++e)
                g_hot.score[(size_t) l * E + e] = (float) (prof[(size_t) l * E + e] / tot * want);
        }
    }
    g_hot.prev.assign((size_t) nE, 0);
    CU(cudaMemcpy(g_hot.prev.data(), g_offs.heat, (size_t) nE * 4, cudaMemcpyDeviceToHost));
    size_t sbm = 0;
    for (const auto& Ly : M.L) sbm = std::max(sbm, Ly.slot_bytes);
    bool nopin = false;
    for (const auto& Ly : M.L) nopin = nopin || !Ly.nopin.empty();
    if (nopin && cudaHostAlloc((void**) &g_hot.bounce, sbm, cudaHostAllocPortable) != cudaSuccess)
        cudaGetLastError(), g_hot.bounce = nullptr;
    g_hot.bounce_bytes = g_hot.bounce ? sbm : 0;
    g_hot.numa = ik2::lane::numa_parts() > 1 && lane_numa_wanted(M) ? ik2::lane::numa_parts() : 1;
    g_hot.on = true;
    if (have) {   // the warm start: the saved scores' placement
        hot_round(M, false);
        const size_t n = g_hot.plan.size();
        const double t0 = now();
        while (g_hot.next < g_hot.plan.size()) hot_do(M, 64);
        std::printf("hot: the experts in VRAM follow the answers (IK2_HOT=0: fixed) - warm start from %s: %lld of %zu "
                    "planned swaps in %.1f s (%lld RAM copies of GPU 0's experts)\n", g_hot.file.c_str(), g_hot.swaps,
                    n, now() - t0, g_hot.n_host);
    } else
        std::printf("hot: the experts in VRAM follow the answers (IK2_HOT=0: fixed) - learning from this start's "
                    "answers, kept in %s\n", g_hot.file.empty() ? "no file" : g_hot.file.c_str());
    g_hot.plan.clear(), g_hot.next = 0;
    std::fflush(stdout);
}
// between requests (the serve loop's wait): this request's picks into the scores and the plan, then swaps a few at a
// time until a line comes (after IK2_HOT_MIN_MS at least: by default a hundredth of the last request's time, at most
// 100 ms); the scores saved once a round is planned
template <class Stop>
void hot_idle(Model& M, Stop&& stop) {
    if (!g_hot.on) return;
    if (g_hot.fresh) {
        g_hot.fresh = false;
        const long long r0 = g_hot.rounds;
        hot_round(M, true);
        if (g_hot.rounds != r0) {
            hot_save(M);
            if (g_hot.log) hot_say(stderr, "between requests");
        }
    }
    const double min_ms = g_hot.min_ms >= 0 ? g_hot.min_ms : std::min(100.0, 10.0 * g_hot.last_req_s);
    const double t0 = now();
    while (g_hot.next < g_hot.plan.size()) {
        hot_do(M, 8);
        if ((now() - t0) * 1e3 >= min_ms && stop()) break;
    }
}

int main(int argc, char** argv) {
    std::string model, toks, dump, draft_path, drafting;
    int gen = 16, chunk = 2048, ctx = 262144, threads = 8, n_gpu = 1;
    bool serve = false, serve_maya = true;   // (--serve: Maya's engine protocol; --serve-ik2: the @-line one)
    std::vector<int> eos_ids;                 // --eos a,b: the tokens a request ends at (Maya's protocol)
    double cache_gb = 60;
    bool cache_set = false;
    int image_token = 200054;   // --image-token: Inkling 2's <|unused_200054|>, the template's placeholder of a picture
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value of " + a);
            return argv[++i];
        };
        if (a == "--check-sampling") return check_sampling();   // (no GPU, no model)
        if (a == "--model") model = next();
        else if (a == "--tokens") {   // (--tokens @FILE: the ids from a file - a long prompt passes a shell's limit)
            toks = next();
            if (!toks.empty() && toks[0] == '@') {
                std::ifstream in(toks.substr(1));
                toks.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
                while (!toks.empty() && std::isspace((unsigned char) toks.back())) toks.pop_back();
            }
        }
        else if (a == "--gen") gen = std::atoi(next().c_str());
        else if (a == "--chunk") chunk = std::atoi(next().c_str());
        else if (a == "--ctx" || a == "--max-context") ctx = std::atoi(next().c_str());   // (--max-context: serve/server.py's name)
        else if (a == "--cache-gb") cache_gb = std::atof(next().c_str()), cache_set = true;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--gpus") n_gpu = std::atoi(next().c_str());
        else if (a == "--draft") draft_path = next();
        else if (a == "--serve") serve = true;
        else if (a == "--serve-ik2") serve = true, serve_maya = false;
        else if (a == "--eos") {
            const std::string v = next();
            for (const char* p = v.c_str(); *p;) {
                eos_ids.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        }
        else if (a == "--image-token") image_token = std::atoi(next().c_str());
        else if (a == "--kv-streaming") {
            const std::string v = next();
            if (v == "auto") g_kv_stream = -1;
            else if (v == "on") g_kv_stream = 1;
            else if (v == "off") g_kv_stream = 0;
            else die("--kv-streaming: auto, on or off");
        }
        else if (a == "--kv-resident") g_kv_resident = std::max(0, std::atoi(next().c_str()));
        else if (a == "--parallel") g_par = std::clamp(std::atoi(next().c_str()), 1, kParMax);
        else if (a == "--dump") dump = next();
        else if (a == "--ablate") {   // (a control vector: the refusal direction, projected out per conversation)
            abl::path = next();
            if (abl::path.empty()) die("--ablate needs a file (a control vector GGUF)");
        }
        else if (a == "--ablate-layer") {
            abl::layer = std::atoi(next().c_str());
            if (abl::layer < 1 || abl::layer > 4096) die("--ablate-layer takes 1..4096");
        }
        else if (a == "--ablate-scale") {
            const double v = std::atof(next().c_str());
            if (!(v >= 1e-6 && v <= 1e6)) die("--ablate-scale takes 1e-6..1e6");
            abl::want_scale = (float) v;
        }
        else if (a == "--ablate-default") {   // on (every conversation, as a startup flag) | off (GEN ablate=1 turns it on)
            const std::string v = next();
            if (v != "on" && v != "off" && v != "1" && v != "0") die("--ablate-default: on or off");
            abl::dflt = v == "on" || v == "1";
        }
        else if (a == "--drafting") {   // (auto: measured once on this PC; on: the drafter and the prompt lookup; off)
            drafting = next();
            if (drafting != "auto" && drafting != "on" && drafting != "off") die("--drafting: auto, on or off");
        }
        else die("unknown argument " + a);
    }
    g_depth = getenv("IK2_DEPTH") ? std::max(0, std::atoi(getenv("IK2_DEPTH"))) : 0;   // (tests: a long context's speed without its prompt)
    if (const char* pt = getenv("IK2_DRAFT_PART"); pt && *pt && serve) {   // (a first start's measurement run)
        g_part = std::string(pt) == "draft" ? 1 : std::string(pt) == "plain" ? 2 : 0;
        const std::string pf = draft_part_file();
        if (!g_part || pf.empty()) die("IK2_DRAFT_PART: draft or plain, with IK2_DRAFT_FILE");
        std::fflush(stdout);
        g_part_out = part_dup_stdout();   // (the start's own output: one line of the draft run)
        const std::string lf = pf.substr(0, pf.size() - 5) + ".measure.log";
        if (!std::freopen(lf.c_str(), "a", stdout)) die("cannot write " + lf);
        std::printf("--- measurement run: %s ---\n", pt);
        if (g_part == 2) drafting = "off";   // (plain decoding's own layout: nothing of the drafter's planned)
    }
    if (drafting.empty()) drafting = draft_path.empty() ? "off" : "on";   // (--draft alone: as before, drafting on)
    if (drafting == "off") draft_path.clear();
    g_lookup = drafting != "off" && !(getenv("IK2_LOOKUP") && !std::atoi(getenv("IK2_LOOKUP")));
    if (g_par > 1 && serve && (!draft_path.empty() || g_lookup)) {   // (a drafter's state is one conversation's)
        std::printf("NOTE maya-ik2: drafting off with --parallel %d (several conversations decode together)\n", g_par);
        draft_path.clear(), g_lookup = false, drafting = "off";
    }
    g_prof = getenv("IK2_PROF") && std::atoi(getenv("IK2_PROF"));
    g_flash = !(getenv("IK2_FLASH") && !std::atoi(getenv("IK2_FLASH")));
#ifdef MAYA_GPU_PORTABLE
    if (!k::attn_flash_available()) g_flash = false;   // (AMD: the fused prompt attention where its kernel is built)
#endif
    g_mv = !getenv("IK2_MV") || std::atoi(getenv("IK2_MV"));
    g_group = !getenv("IK2_GROUP") || std::atoi(getenv("IK2_GROUP"));
    if (getenv("IK2_GROUP")) {
        const int v = std::atoi(getenv("IK2_GROUP"));
        g_group_exp = v == 1 || v >= 3, g_group_attn = v >= 2;
    }
    g_dense_q8 = getenv("IK2_DENSE") && std::string(getenv("IK2_DENSE")) == "q8";
    if (getenv("IK2_KV")) {
        const std::string kv = getenv("IK2_KV");
        if (kv == "f16" || kv == "fp16") g_kv_fp8 = false;
        else if (kv == "fp8" || kv == "e4m3") g_kv_fp8 = true;
        else die("unknown IK2_KV=" + kv + " (expected fp8 or f16)");
    }
    if (getenv("IK2_TRACE") && *getenv("IK2_TRACE")) {
        g_trace = std::fopen(getenv("IK2_TRACE"), "wb");
        if (!g_trace) die(std::string("cannot write ") + getenv("IK2_TRACE"));
    }
    if (model.empty() || (toks.empty() && !serve))
        die("usage: maya-ik2 --model FIRST.gguf (--tokens 1,2,3 [--gen N] | --serve) [--chunk 2048] [--ctx N] ...");
    std::vector<int> prompt;
    for (const char* p = toks.c_str(); *p;) {
        prompt.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
#ifdef MAYA_USE_SYCL
    intel_defaults();   // (before the first device call: the driver's own settings)
#endif
    check_hardware(n_gpu, serve);
    // --gpus 2: the split (TwoGpu) - the engine runs as on one GPU (GPU 0), GPU 1 added to the token path at load;
    // IK2_EP=1 / IK2_TP=1: the older two-GPU modes on the cache path instead (IK2_UNSUPPORTED)
    // (--gpus N, three or more: the split over all of them - GPUs 1 .. N-1 each a further share of the experts)
    if (n_gpu > 2 || (n_gpu == 2 && !(getenv("IK2_EP") && std::atoi(getenv("IK2_EP"))) &&
                      !(getenv("IK2_TP") && std::atoi(getenv("IK2_TP"))))) {
        g_two.want = true;
        g_peer_want = n_gpu - 1;
        n_gpu = 1;
    }
#ifdef MAYA_USE_HIP
    {   // (AMD: the GEMMs' measured kernels - lt-picks.txt beside the GGUF, or IK2_LT_STORE's file; empty: none kept)
        const char* ls = std::getenv("IK2_LT_STORE");
        const size_t sl = model.find_last_of('/');
        const std::string dir = sl == std::string::npos ? std::string(".") : model.substr(0, sl);
        maya::ds4::lt::set_store(ls != nullptr ? ls : (dir + "/lt-picks.txt").c_str(), "IK2_LT_STORE");
    }
#endif
    // --drafting auto, nothing remembered for this PC yet: where the experts wait in host memory, plain decoding and
    // drafting are timed each on its own layout, in two runs of this program before this one takes any VRAM (the
    // drafting run says "skip" at once where there is nothing to split: every expert in VRAM, no room for a drafter).
    // (NVIDIA; IK2_DRAFT_SPLIT=1: on AMD too, =0: off - then, and when a run fails, the one-load measurement below)
    {
#ifdef MAYA_GPU_PORTABLE
        const bool split_def = false;
#else
        const bool split_def = true;
#endif
        const char* sp = getenv("IK2_DRAFT_SPLIT");
        const char* idf = getenv("IK2_DRAFT_IDS");
        if (serve && !g_part && drafting == "auto" && (!draft_path.empty() || g_lookup) && !g_two.want && n_gpu == 1 &&
            (sp && *sp ? std::atoi(sp) != 0 : split_def) && !draft_part_file().empty() && idf && *idf) {
            const std::string key = draft_key(model, draft_path, ctx);
            double tp[4] = {-1, -1, -1, -1}, td[4] = {-1, -1, -1, -1};
            std::string date, k1, k2;
            if (draft_remembered(key, tp, date) < 0) {
                const std::string pf = draft_part_file();
                std::remove(pf.c_str());
                std::remove((pf.substr(0, pf.size() - 5) + ".measure.log").c_str());
                std::fflush(stdout);
                const double tm0 = now();
                const int r1 = draft_part_run(argc, argv, "draft");
                if (r1 == 0 && draft_part_read("draft", k1, td)) {
                    const int r2 = draft_part_run(argc, argv, "plain");
                    if (r2 == 0 && draft_part_read("plain", k2, tp) && tp[0] > 0) {
                        const double tie = getenv("IK2_DRAFT_TIE") ? std::atof(getenv("IK2_DRAFT_TIE")) : 0.03;
                        const double tps[4] = {tp[0], td[1], td[2], td[3]};
                        const int best = draft_best(tps, tie);
                        draft_remember(k1, tps, best);
                        env_set("IK2_DRAFT_MEASURE", "0");   // (measured now: the start below takes it)
                        std::printf("NOTE maya-ik2: measured this PC once in %.0f s: drafting - %s (no drafting %.1f, "
                                    "the prompt lookup %.1f, the drafter %.1f, both %.1f tokens/s); plain decoding and "
                                    "drafting were timed each on its own layout - this start and every later one run "
                                    "on the faster one's\n", now() - tm0, kDraftNames[best], tps[0], tps[1], tps[2],
                                    tps[3]);
                    } else {
                        std::printf("NOTE maya-ik2: plain decoding's measurement run did not finish (exit %d) - "
                                    "measured in this start instead\n", r2);
                    }
                } else if (r1 != 0 || !draft_part_read("skip", k1, td)) {
                    std::printf("NOTE maya-ik2: the drafting measurement run did not finish (exit %d) - measured in "
                                "this start instead\n", r1);
                }
                std::remove(pf.c_str());
                std::fflush(stdout);
            }
        }
    }
    // IK2_VRAM_GB=N (tests): the first GPU as a card of N GiB - the rest of its memory taken now and kept, so every
    // figure the engine reads (cudaMemGetInfo) is a smaller card's
    // (two GPUs: each of them; IK2_VRAM_GB1: GPU 1's own - IK2_VRAM_GB2 GPU 2's, and so on, on more)
    for (int d = 0; d < (g_two.want ? 1 + g_peer_want : 1); ++d) {
        const std::string own_vg = "IK2_VRAM_GB" + std::to_string(d);
        const char* vg = getenv(d >= 1 && getenv(own_vg.c_str()) ? own_vg.c_str() : "IK2_VRAM_GB");
        if (!vg || !*vg) continue;
        CU(cudaSetDevice(d));
        size_t fr = 0, tot = 0;
        CU(mem_info(&fr, &tot));
        const size_t want = (size_t) (std::atof(vg) * 1073741824.0);
#ifdef MAYA_USE_HIP
        cudaDeviceProp pr{};
        CU(cudaGetDeviceProperties(&pr, d));
        if (pr.integrated && d == 0 && want < tot) {   // (an APU: the cap above, no ballast)
            g_emu_cap = want, g_emu_free0 = fr;
            std::printf("IK2_VRAM_GB=%s: GPU %d (an APU) as a card of %.1f GiB (its free figures capped)\n", vg, d,
                        want / 1073741824.0);
            continue;
        }
#endif
        if (want < tot) {
            void* ballast = nullptr;
            CU(cudaMalloc(&ballast, tot - want));
            std::printf("IK2_VRAM_GB=%s: GPU %d as a card of %.1f GiB (%.1f GiB held back)\n", vg, d,
                        want / 1073741824.0, (tot - want) / 1073741824.0);
        }
    }
    CU(cudaSetDevice(0));
    const double t_start = now();
    Shards S(model);
    Model M;
    Config& c = M.c;
    // (unsloth's files since 2026-11-23 are written as llama.cpp master writes them: general.architecture inkling2_loop,
    // a layer's arrays where PR #32187 writes a visit's, and the loop's own key and tensor names - the same weights)
    const auto* arch = S.get("general.architecture");
    const bool ml = arch && arch->s == "inkling2_loop";
    const std::string a = ml ? "inkling2_loop." : "inkling2.";
    // a key under PR #32187's name, else under llama.cpp master's; a value master writes a visit (an array of equal
    // values) read as one
    auto key = [&](const char* k1, const char* k2 = nullptr) -> double {
        const auto* v = S.get(a + k1);
        if (!v && k2) v = S.get(a + k2);
        if (!v) die(std::string("no key ") + a + k1);
        return v->items.empty() ? v->num() : v->items[0].num();
    };
    c.n_visit = (int) key("block_count");
    c.C = (int) key("embedding_length");
    c.H = (int) key("attention.head_count");
    c.KV = (int) key("attention.head_count_kv");
    c.D = (int) key("attention.key_length");
    c.E = (int) key("expert_count");
    c.K = (int) key("expert_used_count");
    c.F = (int) key("expert_feed_forward_length");
    c.window = (int) key("attention.sliding_window");
    c.d_rel = (int) key("d_rel", "attention.relative_length");
    c.extent = (int) key("rel_extent", "attention.relative_extent");
    c.extent_swa = S.get(a + "rel_extent_swa") ? (int) key("rel_extent_swa") : c.window;   // (master: the window)
    c.block = (int) key("attn_res.block_size");
    c.n_vocab = (int) key("unpadded_vocab_size", "vocab_size_unpadded");
    c.eps = (float) key("attention.layer_norm_rms_epsilon");
    c.route_scale = (float) key("expert_weights_scale");
    c.qk_clip = (float) key("qk_clip_threshold", "attention.qk_clip");
    c.rel_clip = (float) key("rel_clip_threshold", "attention.relative_clip");
    c.alpha = (float) key("log_scaling_alpha", "attention.log_scale_alpha");
    c.n_floor = (float) key("log_scaling_n_floor", "attention.log_scale_floor");
    c.gate_cap = (float) key("mlp_gate_softcap", "activation.situ_beta");
    c.up_cap = (float) key("mlp_up_softcap", "activation.situ_linear_beta");
    c.logit_cap = (float) key("final_logit_softcapping");
    if (S.get(a + "exl3")) {   // an EXL3 pack (tools/ik2/pack_exl3.py)
#ifndef IK2_EXL3
        die("an EXL3 pack: this build has no EXL3 kernels (NVIDIA builds have them)");
#endif
        c.exl3 = true;
        if (const auto* v = S.get(a + "exl3.codebook")) c.exl3_cb = (int) v->num();
        const auto* g = S.get(a + "exl3.k2_gate_up");
        const auto* d = S.get(a + "exl3.k2_down");
        if (!g || !d) die("an EXL3 pack without its bitrates (inkling2.exl3.k2_gate_up / k2_down)");
        for (const auto& it : g->items) c.exl3_k2_gu.push_back((int) it.num());
        for (const auto& it : d->items) c.exl3_k2_dn.push_back((int) it.num());
        if (const auto* al = S.get(a + "exl3.align"); al && (int) al->num() != 256) die("an EXL3 pack aligned other than 256");
#ifdef IK2_EXL3
        if (const auto* dn = S.get(a + "exl3.dense"); dn && dn->s == "exl3") g_exl3_dense = true;
#endif
    }
    // the loop (Inkling-2-Mini): block_count counts the layer visits, the core's layers once a pass
    if (S.get(a + "num_loops") || S.get(a + "loop.count")) c.n_pass = (int) key("num_loops", "loop.count");
    if (c.n_pass > 1) {
        c.core0 = (int) key("loop.core_start", "loop.start"), c.core1 = (int) key("loop.core_end", "loop.end"),
        c.rank = (int) key("loop.gate_rank");
        if (ml) {   // (master's block_count counts the file's layers, not a token's visits; a loop that varies has other weights a pass)
            if (S.get(a + "loop.varying") && S.get(a + "loop.varying")->num() != 0)
                die("the looped core varies from pass to pass (loop.varying): not read");
            c.n_visit += (c.n_pass - 1) * (c.core1 - c.core0);
        }
        if (c.core0 <= 0 || c.core1 <= c.core0 || c.core0 % c.block || (c.core1 - c.core0) % c.block || c.rank <= 0)
            die("the looped core must start after the first block and span whole blocks");
    }
    const int n_core = c.core1 - c.core0;
    c.n_layer = c.n_visit - (c.n_pass - 1) * n_core;
    {   // the pattern is a visit's; a layer's is its first visit's (the same in every pass)
        const auto* sp = S.get(a + "attention.sliding_window_pattern");
        const bool by_layer = ml && sp && (int) sp->items.size() == c.n_layer;   // (master's array is a layer's)
        if (!sp || (!by_layer && (int) sp->items.size() != c.n_visit)) die("sliding_window_pattern");
        for (int l = 0; l < c.n_layer; ++l)
            c.sliding.push_back(sp->items[by_layer ? l : (l < c.core1 ? l : l + (c.n_pass - 1) * n_core)].u != 0);
    }
    // (a row of an expert is whole blocks of its type: checked per tensor below; 64 covers NVFP4 and Q8_0)
    if (c.D != 128 || c.H % c.KV || c.C % 64 || c.F % 64) die("unexpected shapes");
    const int n_sliding = (int) std::count(c.sliding.begin(), c.sliding.end(), true);
    std::printf("maya-ik2: %d layers (%d sliding), %d experts (%d a token), width %d, vocab %d; %zu shards\n",
                c.n_layer, n_sliding, c.E, c.K, c.C, c.n_vocab, S.files.size());
    if (c.n_pass > 1) {
        std::printf("looped: layers %d .. %d run %d times - %d layer visits a token; message gates of rank %d\n", c.core0,
                    c.core1 - 1, c.n_pass, c.n_visit, c.rank);
        // if (n_gpu != 1) die("a looped model: one GPU so far (--gpus 1)");
        if (!draft_path.empty() && (c.C != 2304 || c.n_visit != 48)) die("--draft: a looped model other than Inkling-2-Mini");
    }
    if (getenv("IK2_POP_OUT")) g_pop.assign((size_t) c.n_layer * c.E, 0), g_pop_E = c.E;
    g_tp_F = c.F, g_tp_C = c.C;
    if (n_gpu == 2 && getenv("IK2_EP") && std::atoi(getenv("IK2_EP"))) {
        const double share = getenv("IK2_EP_SPLIT") ? std::atof(getenv("IK2_EP_SPLIT")) : 0.5;
        g_pop_E_ep = c.E;
        g_ep_own.assign((size_t) c.n_layer * c.E, 0);
        std::vector<uint64_t> cnt;
        if (const char* wf = getenv("IK2_WARM"); wf && *wf) {
            FILE* in = std::fopen(wf, "rb");
            int32_t hdr[2] = {0, 0};
            if (in && std::fread(hdr, 4, 2, in) == 2 && hdr[0] == c.n_layer && hdr[1] == c.E) {
                cnt.resize((size_t) c.n_layer * c.E);
                if (std::fread(cnt.data(), 8, cnt.size(), in) != cnt.size()) cnt.clear();
            }
            if (in) std::fclose(in);
        }
        for (int l = 0; l < c.n_layer; ++l) {
            if (cnt.empty()) {
                for (int e = 0; e < c.E; ++e)
                    g_ep_own[(size_t) l * c.E + e] = ((uint32_t) (e * 2654435761u + l * 40503u) >> 8) % 10000 < share * 10000;
                continue;
            }
            std::vector<int> ord(c.E);
            for (int e = 0; e < c.E; ++e) ord[e] = e;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[(size_t) l * c.E + a] > cnt[(size_t) l * c.E + b]; });
            double got[2] = {0, 0};
            const double want[2] = {1.0 - share, share};
            for (int e : ord) {   // (the GPU furthest below its share takes the next most picked)
                const double v = (double) cnt[(size_t) l * c.E + e] + 1.0;
                const int d = got[0] / want[0] <= got[1] / want[1] ? 0 : 1;
                g_ep_own[(size_t) l * c.E + e] = (uint8_t) d;
                got[d] += v;
            }
        }
    }

    {
        int nd = 0;
        CU(cudaGetDeviceCount(&nd));
        if (n_gpu < 1 || n_gpu > nd) die("--gpus " + std::to_string(n_gpu) + ": " + std::to_string(nd) + " visible");
    }
    g_dev.resize(n_gpu);
    for (int d = 0; d < n_gpu; ++d) {
        CU(cudaSetDevice(d));
        CU(cudaStreamCreate(&g_dev[d].s));
        CU(cudaStreamCreate(&g_dev[d].cs));
        CU(cudaEventCreateWithFlags(&g_dev[d].ev, cudaEventDisableTiming));
        CB(cublasCreate(&g_dev[d].blas));
        CB(cublasSetStream(g_dev[d].blas, g_dev[d].s));
        CB(cublasSetMathMode(g_dev[d].blas, CUBLAS_DEFAULT_MATH));
    }
    g_ep = n_gpu == 2 && getenv("IK2_EP") && std::atoi(getenv("IK2_EP"));
    g_tp = n_gpu == 2 && !g_ep && getenv("IK2_TP") && std::atoi(getenv("IK2_TP"));
    if (abl::path.empty() && (abl::layer != 0 || abl::want_scale != 0.0f))
        die(std::string(abl::layer != 0 ? "--ablate-layer" : "--ablate-scale") + " without --ablate FILE: nothing to project out");
    if (!abl::path.empty() && dual()) {   // (the expert-parallel / tensor-parallel modes sum the residual on the other GPU)
        std::fprintf(stderr, "NOTE: IK2_EP / IK2_TP: no --ablate (those modes do not project; the layer split does)\n");
    } else if (!abl::path.empty()) {   // (the direction read once, a copy on every GPU)
        abl::scale = abl::want_scale;
        std::string err;
        if (!::mm3::ablate::load(abl::path, abl::layer, c.C, abl::scale, abl::dir, abl::what, err, "maya-ik2")) die(err);
        abl::dev.assign((size_t) n_gpu, nullptr);
        for (int d = 0; d < n_gpu; ++d) {
            CU(cudaSetDevice(d));
            CU(cudaMalloc(&abl::dev[(size_t) d], abl::dir.size() * 4));
            CU(cudaMemcpy(abl::dev[(size_t) d], abl::dir.data(), abl::dir.size() * 4, cudaMemcpyHostToDevice));
        }
        CU(cudaSetDevice(0));
        abl::loaded = true;
        for (bool& o : abl::on) o = abl::dflt;
        std::fprintf(stderr, "%s (default %s)\n", abl::what.c_str(), abl::dflt ? "on" : "off");
    }
    if (dual()) {
        // (their copies are the runtime's peer copies: peer access only where mm3_link.cuh's test copy passes, and
        //  not at all where the IOMMU translates - those modes have no host-memory hand-off: refused there)
        gpulink::Links lk;
        std::string err;
        std::vector<void*> tb(2);
        for (int d = 0; d < 2; ++d) {
            CU(cudaSetDevice(d));
            CU(cudaMalloc(&tb[d], (size_t) 4 << 20));
        }
        if (!lk.setup({0, 1}, {0, 1, 1, 0}, tb, (size_t) 4 << 20, {g_dev[0].s, g_dev[1].s}, false,
                      getenv("IK2_PEER") && std::atoi(getenv("IK2_PEER")), 1, 1, "IK2_HOST_STAGE", err))
            die(err);
        for (int d = 0; d < 2; ++d) {
            CU(cudaSetDevice(d));
            CU(cudaFree(tb[d]));
        }
        if (lk.of(0, 1) == gpulink::kHost || lk.of(1, 0) == gpulink::kHost)
            die("IK2_EP / IK2_TP: " + lk.say + " - these modes copy only peer to peer or by the driver (the two-GPU "
                "split without them hands over through host memory)");
        const int p01 = lk.all_peer, p10 = lk.all_peer;
        CU(cudaSetDevice(0));
        CU(cudaEventCreateWithFlags(&g_ep_x, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&g_ep_cp[0], cudaEventDisableTiming));
        CU(cudaSetDevice(1));
        CU(cudaEventCreateWithFlags(&g_ep_cp[1], cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&g_ep_done, cudaEventDisableTiming));
        CU(cudaSetDevice(0));
        CU(cudaEventCreateWithFlags(&g_tp_h[0], cudaEventDisableTiming));
        CU(cudaSetDevice(1));
        CU(cudaEventCreateWithFlags(&g_tp_h[1], cudaEventDisableTiming));
        std::printf("%s over 2 GPUs (peer access %s)\n", g_tp ? "experts tensor-parallel" : "expert parallel",
                    p01 && p10 ? "on" : "off: copies through the host");
    }
    use_dev(0);
    g_overlap = !getenv("IK2_OVERLAP") || std::atoi(getenv("IK2_OVERLAP"));
    for (auto& e : g_ring) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    // (off by default: on an RTX PRO 6000 node's Xeon 6737P an NVFP4 expert takes 0.73 ms on 7 threads against 0.33 ms
    //  over PCIe, and the lane measured 16.4 against 16.8 tok/s - IK2_CPU=1 to try it)
    if (getenv("IK2_CPU") && std::atoi(getenv("IK2_CPU")) && ik2::cpu::available() && threads > 1 && n_gpu == 1)
        g_cpu = std::make_unique<ik2::cpu::Lane>(ik2::cpu::recommended_workers(threads));
    if (getenv("IK2_UP_MS")) g_t_up = std::atof(getenv("IK2_UP_MS")) * 1e-3;
    g_cpu_lazy = !getenv("IK2_CPU_LAZY") || std::atoi(getenv("IK2_CPU_LAZY"));
    if (n_gpu > 1 && getenv("IK2_DENSE")) die("IK2_DENSE with --gpus > 1");

    // --drafting auto: this PC's choice when it was measured before (then only that drafter takes room), else every
    // source that fits, measured before READY (serve)
    std::string draft_key_s;
    int draft_choice = -1;
    if (drafting == "auto" && (!draft_path.empty() || g_lookup)) {
        draft_key_s = draft_key(model, draft_path, ctx);
        double tps[4] = {-1, -1, -1, -1};
        std::string date;
        draft_choice = draft_remembered(draft_key_s, tps, date);
        if (draft_choice >= 0) {
            if (draft_choice < 2) draft_path.clear();
            g_lookup = g_lookup && (draft_choice == 1 || draft_choice == 3);
            std::printf("drafting: %s - the fastest on this PC (measured %s: no drafting %.1f, the prompt lookup %.1f, "
                        "the drafter %.1f, both %.1f tokens/s)\n", kDraftNames[draft_choice], date.c_str(), tps[0],
                        tps[1], tps[2], tps[3]);
        }
    }

    // Do the experts all fit in VRAM beside the dense weights and the K / V cache (Inkling-2-Mini's 14.7 GiB on a 24 GB
    // card)?  Then they all stay there: the dense weights are kept as the GGUF's blocks unless IK2_DENSE says otherwise
    // (half an FP16 copy's bytes, a token's products straight over them) and tokens take the resident path
    // (IK2_FAST=0: off; IK2_GRAPH=0: its launches one by one instead of a CUDA graph a token).
    g_graph = !(getenv("IK2_GRAPH") && !std::atoi(getenv("IK2_GRAPH"))) && !maya::ablcap::on();   // (a fitting run reads each write out on the host)
#ifdef MAYA_USE_SYCL
    g_graph = false;   // (Intel: no graphs - every launch as it comes)
    // (the products' path of this run, one line: oneMKL where its libraries are found, else the engine's own kernels)
    std::fprintf(stderr, "maya (Intel): %s\n", maya::sycl_compat::product_path().line.c_str());
#endif
    g_block = !(getenv("IK2_BLOCK") && !std::atoi(getenv("IK2_BLOCK")));
    g_block_exact = !(getenv("IK2_BLOCK_EXACT") && !std::atoi(getenv("IK2_BLOCK_EXACT")));
#ifdef IK2_EXL3
    if (c.exl3) {   // (an EXL3 pack: what its experts' path covers so far - one GPU, no CPU lane, the exact window)
        auto on = [](const char* e) { return getenv(e) && std::atoi(getenv(e)); };
        if (dual()) die("EXL3 experts: no IK2_EP / IK2_TP so far (--gpus N: the split runs them)");
        if (g_cpu) {   // (the cache path's lane takes NVFP4 layers only, as with a GGUF's other types: none here)
            std::printf("NOTE IK2_CPU: the cache path's CPU lane computes NVFP4 experts, an EXL3 pack has none - not "
                        "started (the offload path's lane, IK2_LANE, has EXL3 rows)\n");
            g_cpu.reset();
        }
        if (!g_block_exact) die("EXL3 experts: the exact window only (no IK2_BLOCK_EXACT=0)");
        if (!ik2::exl3::prepare(g_s)) die("EXL3 kernels: the stream's scratch could not be allocated");
        std::printf("EXL3 experts: codebook %d, gate/up %s bits, down %s bits by layer\n", c.exl3_cb,
                    [&] { std::string t; for (int v : c.exl3_k2_gu) t += (t.empty() ? "" : ",") + std::to_string(v / 2) + (v & 1 ? ".5" : ""); return t; }().c_str(),
                    [&] { std::string t; for (int v : c.exl3_k2_dn) t += (t.empty() ? "" : ",") + std::to_string(v / 2) + (v & 1 ? ".5" : ""); return t; }().c_str());
    }
#endif
    g_window_check = getenv("IK2_WINDOW_CHECK") ? std::atoi(getenv("IK2_WINDOW_CHECK")) : 0;
    if (g_block_exact && !k::experts_block_exact()) {   // (IK2_EXPERT_MMA_SPLIT* not the defaults: no exact window)
        if (!draft_path.empty())
            std::printf("INFO maya-ik2: drafting off - IK2_EXPERT_MMA_SPLIT / _DOWN are not 8 / 4, and the verify "
                        "window would then change the answers\n");
        g_block = false;
    }
#ifdef MAYA_USE_SYCL
    // (Intel: a token's attention on the scalar kernels - the tensor-core kernel's portable form there is recompiled
    //  for want of registers and reads the cache slowly: on an Arc B580 the scalar kernels decode about 1.3x as fast
    //  after a 2 K prompt and 1.6x after an 8 K one, the same tokens.  IK2_ATTN_MMA=1: that kernel.)
    g_attn_mma = c.D == 128 && c.H / c.KV <= 8 ? (getenv("IK2_ATTN_MMA") ? std::atoi(getenv("IK2_ATTN_MMA")) : 0) : 0;
#else
    g_attn_mma = c.D == 128 && c.H / c.KV <= 8 ? (getenv("IK2_ATTN_MMA") ? std::atoi(getenv("IK2_ATTN_MMA")) : 1) : 0;
#endif
    g_mma_split = k::attn_decode_mma_blocks(c.KV);
    if (getenv("IK2_ATTN_S8")) k::attn_decode_mma_set_s8(std::atoi(getenv("IK2_ATTN_S8")) != 0);   // (AMD: 0 = h4)
    if (getenv("IK2_ATTN_RDNA")) k::attn_decode_rdna_set(std::atoi(getenv("IK2_ATTN_RDNA")));   // (AMD RDNA 3 / 4: 1 = on)
    std::fprintf(stderr, "maya-ik2: one-token attention %d blocks a K/V head, FP8 dequant %s, RDNA kernel %d\n",
                 g_mma_split, k::attn_decode_mma_s8() ? "s8" : "h4",
                 k::attn_decode_rdna_mode() && k::attn_decode_rdna_available() ? 1 : 0);
    // Older NVIDIA (docs/INKLING2.md 8): Volta (sm_70) and Turing (sm_75) take their own attention and expert kernels
    // (k::arch_class); a prompt's attention goes through cuBLAS there (the fused kernel is Ampere's: cp.async, and more
    // shared memory than a Turing SM has).  Drafting needs a verify window with the token path's own arithmetic: the
    // window's experts and attention go through each class's token kernels (Volta: experts_block_*'s mma.m8n8k4 twins,
    // the attention a token at a time; Turing: Ampere's window kernels on its mma16816), checked to the bit - so it
    // drafts there as on Ampere, and --drafting auto measures whether it is the faster one.
    {
        int cls = 80;
        for (int d = 0; d < n_gpu; ++d) use_dev(d), cls = std::min(cls, k::arch_class());
        use_dev(0);
        if (cls < 80) g_flash = cls == 75 && getenv("IK2_FLASH_TURING") && std::atoi(getenv("IK2_FLASH_TURING"));   // (Turing: its own layout, FP16 KV)
        g_flash_tu = cls < 80;
        g_pa70 = (cls == 70 || (cls == 75 && getenv("IK2_PA70_TURING") && std::atoi(getenv("IK2_PA70_TURING")))) &&
                 !(getenv("IK2_PA70") && !std::atoi(getenv("IK2_PA70")));
        if (cls == 75) g_pa70_min = 16384;   // (Turing, IK2_PA70_TURING=1: even with the cuBLAS path at ~16K, ahead above)
        if (getenv("IK2_PA70_MIN")) g_pa70_min = std::max(0, std::atoi(getenv("IK2_PA70_MIN")));
        if (cls < 80 && !g_block_exact && (!draft_path.empty() || g_lookup)) {   // (the tiles' window: Ampere's)
            std::printf("NOTE maya-ik2: drafting off - IK2_BLOCK_EXACT=0's verify window is Ampere's (this GPU: sm_%d "
                        "class); plain decoding\n", cls);
            std::fflush(stdout);
            draft_path.clear(), g_lookup = false;
            g_block = false;
        }
    }
    if (n_gpu == 1 && !g_cpu) {
        size_t exp_b = 0, dense_b = 0, kv_b = 0;
        std::map<std::string, size_t> exp_layer;   // (a layer's experts: "blk.N" -> bytes)
        for (const auto& kv : S.by_name) {
            const auto& t = *kv.second.second;
            // (an EXL3 pack: the experts' I8 blocks and the F16 dense matrices count too)
            const bool x3 = c.exl3 && (int) t.type == 24 && t.name.find("_exps.weight") != std::string::npos;
            const bool x3d = c.exl3 && (int) t.type == 24 && t.name.size() > 5 && t.name.compare(t.name.size() - 5, 5, ".exl3") == 0;
            if (!k::block_values((int) t.type) && !x3 && !x3d && (int) t.type != kGgF16) continue;
            if (t.name.find("_exps.weight") != std::string::npos)
                exp_b += tensor_bytes(t), exp_layer[t.name.substr(0, t.name.find('.', 4))] += tensor_bytes(t);
            else if (t.name != "token_embd.weight") dense_b += tensor_bytes(t);
        }
        for (int l = 0; l < c.n_layer; ++l) {
            const size_t cap = c.sliding[l] ? (size_t) std::min(ctx, c.window + std::max(chunk, ik2::draft::kBlock)) : (size_t) ctx;
            kv_b += (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * cap * c.KV * c.D * (g_kv_fp8 ? 1 : 2) * 2 *
                    (c.sliding[l] && serve ? g_par : 1);   // (--parallel: a sliding ring a conversation)
        }
        g_dense_bytes = dense_b, g_exp_bytes = exp_b;
        size_t fr0 = 0, tot0 = 0;
        CU(mem_info(&fr0, &tot0));
#ifdef MAYA_USE_HIP
        {   // (an AMD APU whose memory is the RAM - Strix / Gorgon Halo on Linux: HIP's free figure is the GTT's, which
            //  can exceed what the RAM has left; the engines keep max(8 GiB, 10% of the RAM) free for the system)
            cudaDeviceProp p{};
            CU(cudaGetDeviceProperties(&p, 0));
            g_apu = p.integrated && !getenv("IK2_VRAM_GB");   // (IK2_VRAM_GB: tests - the APU as a discrete card)
            FILE* mi = p.integrated ? std::fopen("/proc/meminfo", "r") : nullptr;
            if (mi) {
                char line[256];
                unsigned long long tot_kb = 0, av_kb = 0;
                while (std::fgets(line, sizeof line, mi)) {
                    std::sscanf(line, "MemTotal: %llu kB", &tot_kb);
                    std::sscanf(line, "MemAvailable: %llu kB", &av_kb);
                }
                std::fclose(mi);
                const size_t margin = std::max<size_t>((size_t) 8 << 30, (size_t) (tot_kb * 1024 / 10));
                const size_t room = av_kb * 1024 > margin ? (size_t) (av_kb * 1024 - margin) : 0;
                if (av_kb && room < fr0) fr0 = room;
            }
        }
#endif
#ifdef MAYA_USE_SYCL   // (IK2_RESERVE_MB, tests: a file that only just fits a card run with every expert in VRAM)
        const size_t reserve = getenv("IK2_RESERVE_MB") ? (size_t) std::atoll(getenv("IK2_RESERVE_MB")) << 20
                                                        : (size_t) 3 << 29;
#else
        const size_t reserve = (size_t) 3 << 29;   // (the work buffers and a quarter of a GiB of room: 1.5 GiB)
#endif
        // (an APU: the host copy of the cache path is the same RAM again, so where every expert fits they all stay
        //  whatever their size - --cache-gb given: its cap as everywhere)
        bool fits = exp_b + dense_b + kv_b + reserve <= fr0 &&
                    (exp_b <= (size_t) (cache_gb * 1073741824.0) || (g_apu && !cache_set));
        if (fits && g_apu && !cache_set) cache_gb = std::max(cache_gb, exp_b / 1073741824.0 * 1.02 + 1.0);
        // KV streaming (g_kv_stream): auto takes it only where the cache alone does not fit beside the dense weights
        // and a half-GiB tier of experts (the offload layout, below), and only where the RAM holds the rows beside its
        // experts; where the offload path does not run, where the cache does not fit beside every expert.  The rows
        // in RAM are pinned: never more than the RAM has free.
        // (KV streaming: GPU 0 owns all KV buffers even on multi-GPU splits; the CPU lane stays off beside it below)
        // (two GPUs or more: only when asked, --kv-streaming on - auto leaves the cache in VRAM there, as it was)
        if (g_kv_stream == 1 || (g_kv_stream != 0 && !g_two.want)) {
            const size_t eb = g_kv_fp8 ? 1 : 2, vis_b = (size_t) ctx * c.KV * c.D * eb * 2;
            size_t slide_b = 0;
            int n_full = 0;
            for (int l = 0; l < c.n_layer; ++l) {
                const int mult = l >= c.core0 && l < c.core1 ? c.n_pass : 1;
                if (!c.sliding[l]) n_full += mult;
                else slide_b += (size_t) mult * std::min(ctx, c.window + std::max(chunk, ik2::draft::kBlock)) * c.KV * c.D * eb * 2;
            }
            // (the attention's logits / probabilities scratch grows with the context: 8 H floats a position, half
            //  again for its FP16 probabilities - counted here, the 1.5 GiB reserve aside)
            const size_t scratch = (size_t) 48 * c.H * (size_t) ctx;
            const size_t base = exp_b + dense_b + slide_b + reserve + scratch;
            const size_t cap_b = (size_t) (cache_gb * 1073741824.0);
            const size_t GiB = (size_t) 1 << 30;
            // (the tokens' ring: kKvRing slots of a K and a V part, a slot at least a block of the attention kernel's
            //  keys at the last position)
            int blo = 0, bhi = 0;
            k::attn_decode_mma_keys(std::max(0, ctx - 1), g_mma_split, 0, 1, blo, bhi);
            const size_t ring_rows = (size_t) std::max(bhi - blo, g_ring_tgt);
            const size_t ring_b = (size_t) kKvRing * 2 * ring_rows * c.KV * c.D * eb;
            // n_res: the full visits in VRAM for the tokens, the swing visit (the prompts' staging pair) one of them
            // A token reads the WHOLE cache but only the ~8 experts a layer it picks: where the model and the cache do
            // not fit together, the experts leave VRAM first (the offload path: a tier of the most-used ones stays,
            // the others in RAM fetched by the GPU / the CPU lane) and the cache stays in VRAM; rows go to RAM only
            // where the cache alone does not fit beside the dense weights and a half-GiB tier.  (Not where the
            // offload path does not run: AMD, IK2_OFF=0, IK2_DENSE - there every expert stays and the cache streams.)
            bool off_ok = !getenv("IK2_DENSE") && !(getenv("IK2_OFF") && *getenv("IK2_OFF") && !std::atoi(getenv("IK2_OFF")));
#ifdef MAYA_USE_HIP
            if (g_apu) off_ok = false;   // (an APU: its memory is the RAM - every expert stays, the cache streams)
#endif
            int host_n = 0, n_res = n_full;
            bool all_exp = false;
            if (n_full > 0 && (g_kv_stream == 1 || !fits)) {
                if (g_kv_resident >= 0) n_res = std::max(1, std::min(g_kv_resident, n_full));
                else n_res = base + ring_b + vis_b <= fr0 ? (int) std::min<size_t>(n_full, (fr0 - base - ring_b) / vis_b) : 1;
                all_exp = exp_b <= cap_b && base + ring_b + (size_t) n_res * vis_b <= fr0;
                if (g_kv_stream != 1 && (off_ok || !all_exp)) {
                    all_exp = false;
                    // (an offload layout: the cache in VRAM as in v1.1.73 wherever it leaves the experts a tier of half a GiB)
                    const size_t rest = dense_b + slide_b + reserve + scratch + GiB / 2;
                    if (rest + (size_t) n_full * vis_b <= fr0) n_res = n_full;
                    else if (g_kv_resident < 0)
                        n_res = rest + ring_b + vis_b <= fr0 ? (int) std::min<size_t>(n_full, (fr0 - rest - ring_b) / vis_b) : 1;
                }
                host_n = n_full - n_res;
            }
            if (host_n > 0) {
                const size_t host_b = (size_t) (host_n + 1) * vis_b;   // (the swing visit's rows too, for prompts)
                const size_t ram = host_ram_avail();
                const size_t need = host_b + 4 * GiB + (all_exp ? 0 : exp_b);   // (offload: its experts pinned too)
                if (ram && need > ram) {
                    char nb[320];
                    std::snprintf(nb, sizeof nb, "KV streaming: the context of %d tokens needs %.1f GiB of RAM for %d "
                                  "full-attention visits' K / V (%.1f GiB with %s), %.1f GiB free - a smaller --ctx, "
                                  "or more RAM", ctx, host_b / (double) GiB, host_n, need / (double) GiB,
                                  all_exp ? "4 GiB for the system" : "the experts and 4 GiB for the system",
                                  ram / (double) GiB);
                    if (g_kv_stream == 1) die(nb);
                    std::printf("NOTE %s; streaming not taken\n", nb);
                    host_n = 0;
                } else {
                    kv_b = slide_b + (size_t) (n_full - host_n) * vis_b + ring_b;
                    fits = all_exp;
                    g_ring_rows = ring_rows;
                    std::printf("INFO kv_streaming=on kv_resident=%d kv_host_gb=%.2f: %d of %d full-attention visits' "
                                "K / V in RAM, %d in VRAM (one of them the prompts' staging pair, %.2f GiB) + a ring of "
                                "%.2f GiB%s\n",
                                n_full - host_n, host_b / (double) GiB, host_n, n_full, n_full - host_n,
                                vis_b / (double) GiB, ring_b / (double) GiB, all_exp ? "; every expert stays in VRAM" : "");
                }
            }
            g_kv_host.assign(c.n_visit, 0);
            // (the last full visits; the one before them the swing visit)
            for (int v = c.n_visit - 1, left = host_n; v >= 0 && host_n > 0 && left >= 0; --v) {
                const int l = (c.n_pass == 1 || v < c.core0) ? v
                            : v < c.core0 + c.n_pass * (c.core1 - c.core0) ? c.core0 + (v - c.core0) % (c.core1 - c.core0)
                                                                          : v - (c.n_pass - 1) * (c.core1 - c.core0);
                if (c.sliding[l]) continue;
                if (left > 0) g_kv_host[v] = 1;
                else g_kv_swing = v;
                --left;
            }
            g_kv_streaming = host_n > 0;
        }
        // Where they do not all fit (a card under 24 GB, or a context past what one holds), the offload token path:
        // the resident path's launches with a tier of the experts in VRAM and the others fetched by the GPU from
        // host memory (ik2_off.cuh).  IK2_OFF=0: the cache path instead (forward() a visit at a time); IK2_OFF=1:
        // the offload path even where every expert fits (tests).  Not with two GPUs or the CPU lane (n_gpu == 1,
        // !g_cpu here).
        const char* off_env = getenv("IK2_OFF");
        int off_set = off_env && *off_env ? std::atoi(off_env) : -1;
        // Two GPUs: where GPU 0 holds every expert, the resident path there alone (one GPU's speed, v1.1.73's path;
        // IK2_TWO=1: the split anyway), else the split - GPU 0 on the offload path, GPU 1 with the next experts
        if (g_two.want) {
            const char* tw = getenv("IK2_TWO");
            if (fits && !(tw && std::atoi(tw)) && off_set != 1) {
                std::printf("%s: GPU 0 holds every expert - they all stay there and %s not used (the "
                            "resident path; IK2_TWO=1: the split anyway)\n", g_peer_want == 1 ? "two GPUs" : "the split",
                            g_peer_want == 1 ? "GPU 1 is" : "the other GPUs are");
                g_two.want = false;
            } else {
                off_set = 1;
            }
        }
        if (fits && !getenv("IK2_DENSE")) g_dense_q8 = true;
        g_fast_want = fits && off_set != 1 && g_dense_q8 && !(getenv("IK2_FAST") && !std::atoi(getenv("IK2_FAST")));
        g_off_want = (off_set == 1 || (off_set != 0 && !fits)) && !getenv("IK2_DENSE");
#ifdef MAYA_USE_HIP   // (an AMD APU: the RAM is its memory, nothing to gain - the cache path where they do not fit)
        if (g_apu && off_set != 1) g_off_want = false;
#endif
        if (g_off_want) g_dense_q8 = true;
        std::printf("experts %.1f GiB, dense weights %.1f GiB as blocks, K / V cache %.1f GiB, %.1f GiB free: %s\n",
                    exp_b / 1073741824.0, dense_b / 1073741824.0, kv_b / 1073741824.0, fr0 / 1073741824.0,
                    fits && !g_off_want ? "every expert stays in VRAM"
                    : g_off_want ? "the experts in host memory, a tier of them in VRAM, the rest fetched by the GPU"
                                 : "the experts in host memory, a cache of them in VRAM");
        // Drafting never changes the context, the cache or the pictures' room of this plan.  Where every expert stays
        // in VRAM (the resident path) a loaded drafter takes room only where everything above stays as it is: its room
        // - the drafter's, or the prompt lookup's window records alone - beside the model at this context.  The
        // pictures' encoder has no room in this plan and takes none from the drafter: the server starts it when a
        // picture arrives, on the GPU only while the VRAM then free holds it beside the model and the drafter, else on
        // the CPU (the plan is the same with pictures on or off).  Where the experts already left VRAM for the cache
        // (the offload path: a long context) the drafter's room is the experts' too - the tier gives it, at most half
        // of what it had, with the verify window's staging; the drafter's context rows FP16, else FP8, else FP8 rows of
        // the last positions only (half the context, a quarter .. 65,536: its drafts read less far back, the model
        // checks every token as ever).  The window there is mode A's (the resident kernels over the tier's bytes): one
        // GPU, the whole cache in VRAM, no lane parity.  Else it is left out, said why.
        const size_t used = exp_b + dense_b + kv_b + reserve;
        const bool off_layout = g_off_want && !g_fast_want;
        std::string off_why;
        size_t tier_room = 0, stage_b = 0;
        if (off_layout) {
            const char* le = getenv("IK2_LANE");
            // (two GPUs: mode A whatever IK2_LANE says - the split's own arithmetic, with drafting or without)
            const bool lane0 = (g_two.want && !split_lane_asked()) || (le && *le && std::string(le) == "0");
            if (g_kv_streaming)
                off_why = "at this context part of the cache streams from RAM, and the verify window reads the "
                          "whole cache in VRAM (plain decoding)";
            else if (le && *le && !lane0)
                off_why = "IK2_LANE asks for lane parity, and the verify window has mode A's arithmetic (plain decoding)";
#ifdef MAYA_USE_SYCL
            // (Intel, a 12 GB card: a window of 2 .. 6 rows takes 6 to 10 times a token's time - its misses
            //  are fetched for every row and its experts are the portable kernels - and the drafter's room comes
            //  from the tier: plain decoding is about a third faster.  --drafting on still loads it.)
            else if (drafting == "auto")
                off_why = "on this GPU a verify window with experts fetched from host memory costs more than the "
                          "tokens it saves (plain decoding; --drafting on: the drafter anyway)";
#endif
#ifndef MAYA_GPU_PORTABLE
            // (NVIDIA: plain decoding there is lane parity where that is the faster mode, the window mode A's -
            //  --drafting auto measures the two once on this PC, below; a remembered choice of a drafter: mode A)
            else if (!lane0 && drafting == "auto" && draft_choice < 0)
                g_off_measure = true;
            else if (!lane0 && drafting != "on" && drafting != "auto")
                off_why = "with the experts in host memory the verify window is mode A's (plain decoding)";
#endif
            const size_t fixed = dense_b + kv_b + reserve + (size_t) 48 * c.H * (size_t) ctx;
            tier_room = fr0 > fixed ? fr0 - fixed : 0;
            std::vector<size_t> sizes;   // (the window's staging: kOffWin slots a slot size)
            for (const auto& e : exp_layer) {
                const size_t sb = (e.second / c.E + 255) / 256 * 256;
                if (std::find(sizes.begin(), sizes.end(), sb) == sizes.end()) sizes.push_back(sb), stage_b += kOffWin * sb;
            }
        }
        auto room_ok = [&](size_t need, std::string& why) {
            if (off_layout) {
                if (!off_why.empty()) why = off_why;
                else if (need + stage_b > tier_room / 2) why = "its room does not fit beside the model at this context";
            } else if (!g_fast_want) why = "it runs where every expert stays in VRAM (the resident path), not here";
            else if (used + need > fr0) why = "its room does not fit beside the model at this context";
            return why.empty();
        };
        for (int pass = 0; pass < 2; ++pass) {   // (the drafter, else the prompt lookup alone)
            const bool model_drafter = pass == 0;
            if (model_drafter ? draft_path.empty() : !g_lookup) continue;
            const auto* head = S.info("output.weight");
            int head_rows = head ? (int) (head->elements() / c.C) : 201024;
#ifdef IK2_EXL3
            const bool head_x3 = x3_has(S, "output.weight");   // (an EXL3 head: an FP16 copy for the drafter, counted)
            if (head_x3) head_rows = x3_rows(S, "output.weight");
#else
            const bool head_x3 = false;
#endif
            // (the fold reads an FP16 head or a planar Q8_0 one: on the layout that keeps the dense weights as their blocks,
            //  a head of another type - UD-IQ3_XXS's is Q5_K, a 150 GB Inkling-2-Small's Q6_K - gets an FP16 copy for
            //  the drafter where every expert stays in VRAM, or on the offload path out of the experts' tier, where it
            //  has the room (head_f16_b, counted below); the model's own logits still come from the blocks, so its
            //  answers are the same with the drafter and without.  Inkling 2 Mini's heads are Q8_0: no copy)
            // (an EXL3 pack's F16 head: the fold reads it as it is, M.out_w.f16 - no copy either)
            const bool head_q8 = head && (((int) head->type == k::kQ8_0 && c.C % 128 == 0) || (int) head->type == kGgF16);
            const size_t head_f16_b = model_drafter && g_dense_q8 && !head_q8 ? (size_t) head_rows * c.C * 2 : 0;
            if (head_f16_b && !head_x3 && !(head && (g_fast_want || off_layout) && k::block_values((int) head->type))) {
                std::printf("NOTE maya-ik2: the drafter left out: the output head is %s, and the fold reads an FP16 or a "
                            "planar Q8_0 one\n",
                            head ? head->type_name() : "missing");
                draft_path.clear();
                continue;
            }
            // (the drafter: its context rows in FP16, else in FP8 - IK2_DRAFT_KV takes one; the load below measures)
            const char* kv_env = getenv("IK2_DRAFT_KV");
            const bool only16 = kv_env && std::string(kv_env) == "f16", only8 = kv_env && std::string(kv_env) == "fp8";
            size_t need = draft_room(model_drafter ? draft_path : std::string(), ctx, chunk, c, head_rows, only8) + head_f16_b;
            std::string why;
            if (off_layout && model_drafter && off_why.empty()) {
                std::vector<std::pair<int, bool>> tries;   // (rows, FP8)
                if (!only8) tries.push_back({ctx, false});
                if (!only16)
                    for (int r = ctx; r >= std::min(ctx, 65536); r /= 2) {
                        tries.push_back({r, true});
                        if (getenv("IK2_DRAFT_CTX")) break;   // (the rows by hand)
                    }
                bool ok = false;
                for (const auto& t : tries) {
                    ik2::draft::plan_context_rows(t.first == ctx ? 0 : t.first);
                    need = draft_room(draft_path, ctx, chunk, c, head_rows, t.second) + head_f16_b;
                    why.clear();
                    if ((ok = room_ok(need, why))) {
                        g_draft_kv8 = t.second ? 1 : 0;
                        break;
                    }
                }
                if (!ok) ik2::draft::plan_context_rows(0);
            } else if (model_drafter && !only8 && !only16 && !room_ok(need, why)) {
                why.clear();
                need = draft_room(draft_path, ctx, chunk, c, head_rows, true) + head_f16_b;
            }
            why.clear();
            if (room_ok(need, why)) {
                if (off_layout) {
                    const int rows = ik2::draft::context_rows(ctx);
                    char back[96] = "";
                    if (model_drafter && rows < ctx)
                        std::snprintf(back, sizeof back, "; its drafts read the last %d tokens", rows);
                    std::printf("drafting: %s, %.2f GiB of VRAM from the experts' tier with the window's staging (the "
                                "context and the cache as without it%s)\n",
                                model_drafter ? (g_lookup ? "the drafter and the prompt lookup" : "the drafter")
                                              : "the prompt lookup", (need + stage_b) / 1073741824.0, back);
                    g_off_draft = true;
                } else {
                    std::printf("drafting: %s, %.2f GiB of VRAM beside the model (the plan as without it)\n",
                                model_drafter ? (g_lookup ? "the drafter and the prompt lookup" : "the drafter")
                                              : "the prompt lookup", need / 1073741824.0);
                }
                break;
            }
            std::printf("NOTE maya-ik2: %s left out (%.2f GiB): %s\n", model_drafter ? "the drafter" : "the prompt lookup",
                        (need + (off_layout ? stage_b : 0)) / 1073741824.0, why.c_str());
            if (model_drafter) draft_path.clear();
            else g_lookup = false;
        }
        std::fflush(stdout);
    } else if (!draft_path.empty() || g_lookup) {
        std::printf("NOTE maya-ik2: drafting off - it runs on one GPU with every expert in VRAM, not here\n");
        draft_path.clear(), g_lookup = false;
    }
    if (g_part == 1) {
        if (!(g_off_draft && drafting == "auto" && draft_choice < 0)) draft_part_done("skip", draft_key_s, nullptr);
        std::fprintf(g_part_out, "NOTE maya-ik2: measuring this PC once, before the first answer: drafting and plain "
                                 "decoding, each on its own layout (two short runs of the engine before the start "
                                 "itself); remembered, the next starts skip it\n");
        std::fflush(g_part_out);
    }

    // the dense weights
    const double t_dense = now();
    size_t f_dense0[16] = {};
    for (int d = 0; d < std::min(n_gpu, 16); ++d) f_dense0[d] = free_on(d);
    const size_t C = c.C, HD = (size_t) c.H * c.D, KD = (size_t) c.KV * c.D;
    M.L.resize(c.n_layer);
    // two layouts: llama.cpp PR #32187's (ref/inkling2.py's: the short convs folded, gate and up apart) and unsloth's
    // "GGUF_shard_rewrite" one that llama.cpp's master reads (names of its own, the convs' residual and scale outside
    // their weights, gate and up fused - gate's rows first - with one scale): the second's folded here as it loads
    const bool rw = S.info("blk.0.ffn_gate_up_exps.weight") != nullptr;
    auto nm = [&](const std::string& b, const char* old_name) -> std::string {
        static const std::map<std::string, std::string> m = {
            {"attn_r.weight", "attn_rel.weight"}, {"attn_r_clip.weight", "attn_rel_clip.weight"},
            {"attn_rel_proj.weight", "attn_rel_bias.weight"}, {"attn_res_score.weight", "attn_res_query.weight"},
            {"ffn_res_score.weight", "ffn_res_query.weight"}, {"output_res_score.weight", "output_res_query.weight"},
            {"attn_q_in_norm.weight", "attn_q_inp_norm.weight"}, {"attn_k_in_norm.weight", "attn_k_inp_norm.weight"},
            {"attn_v_in_norm.weight", "attn_v_inp_norm.weight"}, {"shortconv_k.weight", "attn_k_conv.weight"},
            {"shortconv_v.weight", "attn_v_conv.weight"}, {"shortconv_attn.weight", "attn_post_conv.weight"},
            {"shortconv_mlp.weight", "ffn_post_conv.weight"}, {"shortconv_k_dyn.weight", "attn_k_conv_proj.weight"},
            {"shortconv_v_dyn.weight", "attn_v_conv_proj.weight"}};
        auto it = m.find(old_name);
        return b + (rw && it != m.end() ? it->second : std::string(old_name));
    };
    // a conv's weights [C'][4] with the residual (tap 3: the current token) and the output scale folded in
    auto conv_w = [&](const std::string& b, const char* n, size_t Cc, bool dynamic) -> float* {
        auto w = host_f32(S, nm(b, n), Cc * 4);
        if (rw) {
            const float sc = 1.0f / std::sqrt((float) ((dynamic ? 2 : 1) * 4 + 1));
            for (size_t i = 0; i < Cc; ++i) {
                for (int j = 0; j < 4; ++j) w[i * 4 + j] *= sc;
                w[i * 4 + 3] += sc;
            }
        }
        return dev_f32(w);
    };
    auto dyn_host = [&](const std::string& b, const char* n) -> std::vector<float> {
        auto w = host_f32(S, nm(b, n), (size_t) c.KV * 4 * C);
        if (rw)
            for (auto& x : w) x *= 1.0f / std::sqrt(9.0f);
        return w;
    };
    std::printf("layout: %s\n", rw ? "unsloth's GGUF_shard_rewrite (llama.cpp master)" : "llama.cpp PR #32187");
    struct ExpJob {
        int l;
        std::string name;   // a tensor read whole into pinned memory
        std::vector<int> roles;
    };
    std::vector<ExpJob> exp_jobs;
    size_t host_total = 0;
    M.embd_norm = load_f32(S, "token_embd_norm.weight", C);   // (on GPU 0, where the embedding rows go)
    std::vector<float> lp_q, lp_kv;   // a looped core's message queries, [2 n_core][C] each
    std::vector<float> lp_all;
    if (c.n_pass > 1 && !ml) {   // (master: a core layer's four rows are its own loop_msg_query, read below)
        lp_q = host_f32(S, "loop_res_query.weight", (size_t) 2 * n_core * C);
        lp_kv = host_f32(S, "loop_kv_res_query.weight", (size_t) 2 * n_core * C);
    }
    for (int l = 0; l < c.n_layer; ++l) {
        Layer& Ly = M.L[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        Ly.dev = dual() ? 0 : l * n_gpu / c.n_layer;
        use_dev(Ly.dev);
        Ly.sliding = c.sliding[l];
        auto sink_v = host_f32(S, b + "attn_sink_proj.weight", (size_t) c.H * C);
        if (Ly.sliding) {
            std::vector<MatPart> qkv_parts = {
                {b + "attn_q.weight", (int) HD, {}},
                {b + "attn_k.weight", (int) KD, {}},
                {b + "attn_v.weight", (int) KD, {}},
                {nm(b, "attn_r.weight"), c.H * c.d_rel, {}},
                {b + "attn_gate.weight", (int) HD, {}},
            };
            if (!g_dense_q8) {
                qkv_parts.push_back({"", c.H, std::move(sink_v)});
                Ly.wqkvrg = load_fused_f16(S, qkv_parts, (int) C);
            } else {
                if (!try_load_fused_raw(S, qkv_parts, (int) C, Ly.wqkvrg)) {
                    Ly.wq = load_mat(S, b + "attn_q.weight", (int) HD, (int) C);
                    Ly.wk = load_mat(S, b + "attn_k.weight", (int) KD, (int) C);
                    Ly.wv = load_mat(S, b + "attn_v.weight", (int) KD, (int) C);
                    Ly.wr = load_mat(S, nm(b, "attn_r.weight"), c.H * c.d_rel, (int) C);
                    Ly.wgate = load_mat(S, b + "attn_gate.weight", (int) HD, (int) C);
                }
                Ly.sink16 = dev_f16(sink_v);
            }
        } else {
            std::vector<MatPart> qrg_parts = {
                {b + "attn_q.weight", (int) HD, {}},
                {nm(b, "attn_r.weight"), c.H * c.d_rel, {}},
                {b + "attn_gate.weight", (int) HD, {}},
            };
            auto kd_v = dyn_host(b, "shortconv_k_dyn.weight");
            auto vd_v = dyn_host(b, "shortconv_v_dyn.weight");
            if (!g_dense_q8) {
                qrg_parts.push_back({"", c.H, std::move(sink_v)});
                Ly.wqrg = load_fused_f16(S, qrg_parts, (int) C);
                Ly.wk_dyn = load_fused_f16(S, {{b + "attn_k.weight", (int) KD, {}}, {"", c.KV * 4, std::move(kd_v)}},
                                           (int) C);
                Ly.wv_dyn = load_fused_f16(S, {{b + "attn_v.weight", (int) KD, {}}, {"", c.KV * 4, std::move(vd_v)}},
                                           (int) C);
            } else {
                if (!try_load_fused_raw(S, qrg_parts, (int) C, Ly.wqrg)) {
                    Ly.wq = load_mat(S, b + "attn_q.weight", (int) HD, (int) C);
                    Ly.wr = load_mat(S, nm(b, "attn_r.weight"), c.H * c.d_rel, (int) C);
                    Ly.wgate = load_mat(S, b + "attn_gate.weight", (int) HD, (int) C);
                }
                Ly.wk = load_mat(S, b + "attn_k.weight", (int) KD, (int) C);
                Ly.wv = load_mat(S, b + "attn_v.weight", (int) KD, (int) C);
                Ly.sink16 = dev_f16(sink_v);
                Ly.sc_k_dyn16 = dev_f16(kd_v);
                Ly.sc_v_dyn16 = dev_f16(vd_v);
            }
        }
        Ly.wo = load_mat(S, b + "attn_output.weight", (int) C, (int) HD);
        Ly.router16 = load_f16(S, b + "ffn_gate_inp.weight", (size_t) c.E * C);
        Ly.probs_b = load_f32(S, b + "exp_probs_b.bias", c.E);
        Ly.ffn_norm = load_f32(S, b + "ffn_norm.weight", C);
        if (Ly.sliding) {
            Ly.attn_norm = load_f32(S, b + "attn_norm.weight", C);
        } else {
            Ly.q_in_norm = load_f32(S, nm(b, "attn_q_in_norm.weight"), C);
            Ly.k_in_norm = load_f32(S, nm(b, "attn_k_in_norm.weight"), C);
            Ly.v_in_norm = load_f32(S, nm(b, "attn_v_in_norm.weight"), C);
        }
        Ly.q_clip = load_f32(S, b + "attn_q_clip.weight", HD);
        Ly.r_clip = load_f32(S, nm(b, "attn_r_clip.weight"), (size_t) c.H * c.d_rel);
        {   // [extent][d_rel]: PR #32187's attn_rel_proj is [d_rel][extent], the rewrite's attn_rel_bias already this
            const int ext = Ly.sliding ? c.extent_swa : c.extent;
            const auto v = host_f32(S, nm(b, "attn_rel_proj.weight"), (size_t) ext * c.d_rel);
            std::vector<float> t(v.size());
            if (rw) {
                t = v;
            } else {
                for (int r = 0; r < c.d_rel; ++r)
                    for (int e = 0; e < ext; ++e) t[(size_t) e * c.d_rel + r] = v[(size_t) r * ext + e];
            }
            Ly.rel_proj = dev_f32(t);
        }
        if (l > 0) {
            const std::string rn = nm(b, "attn_res_score.weight");
            const auto* ti = S.info(rn);
            if (!ti) die(rn);
            Ly.n_res_q = (int) (ti->elements() / C);
            Ly.res_score = load_f32(S, rn, (size_t) Ly.n_res_q * C);
        }
        Ly.ffn_res_score = load_f32(S, nm(b, "ffn_res_score.weight"), C);
        Ly.sc_k = conv_w(b, "shortconv_k.weight", KD, !Ly.sliding);
        Ly.sc_v = conv_w(b, "shortconv_v.weight", KD, !Ly.sliding);
        Ly.sc_attn = conv_w(b, "shortconv_attn.weight", C, false);
        Ly.sc_mlp = conv_w(b, "shortconv_mlp.weight", C, false);
        // the experts: (role tensor, its roles); a fused gate_up is gate's F rows then up's, an expert's 2 F rows
        std::vector<std::pair<std::string, std::vector<int>>> parts;
        if (rw) parts = {{"gate_up", {0, 1}}, {"down", {2}}};
        else parts = {{"gate", {0}}, {"up", {1}}, {"down", {2}}};
        for (const auto& pr : parts) {
            const std::string n = b + "ffn_" + pr.first + "_exps.weight";
            const auto* ti = S.info(n);
            if (!ti) die("no " + n);
            const int nr = (int) pr.second.size();
            if (c.exl3) {   // (an EXL3 pack: an expert's blocks as raw bytes, [E][the roles' blocks], I8)
                if (!rw || (int) ti->type != 24) die(n + ": an EXL3 pack's experts are I8 bytes in the fused layout");
                if ((int) c.exl3_k2_gu.size() != c.n_layer || (int) c.exl3_k2_dn.size() != c.n_layer)
                    die("an EXL3 pack's bitrates: not one a layer");
                const size_t per = tensor_bytes(*ti) / c.E;
                auto up = [](size_t v) { return (v + 255) / 256 * 256; };
                for (int i = 0; i < nr; ++i) {
                    const int r = pr.second[i];
                    const int k2 = r < 2 ? c.exl3_k2_gu[l] : c.exl3_k2_dn[l];
#ifdef IK2_EXL3
                    if (!ik2::exl3::k2_supported(k2, c.exl3_cb))
                        die(n + ": an EXL3 bitrate the kernels do not take (k2 " + std::to_string(k2) + ")");
#endif
                    const int64_t kk = r < 2 ? C : c.F, nn = r < 2 ? c.F : C;
                    const size_t bb = up((size_t) kk * 2) + up((size_t) nn * 2) +
                                      up((size_t) (kk / 16) * (size_t) (nn / 16) * 16u * (size_t) k2);
                    Ly.ty[r] = kEXL3, Ly.k2[r] = k2, Ly.eb[r] = bb, Ly.stride[r] = per, Ly.scale[r].clear();
                }
                size_t sum = 0;
                for (int r : pr.second) sum += Ly.eb[r];
                if (sum != per || tensor_bytes(*ti) != per * c.E) die(n + ": not the blocks its bitrates make");
                host_total += tensor_bytes(*ti);
                exp_jobs.push_back({l, n, pr.second});
                continue;
            }
            if (ti->elements() != (uint64_t) c.E * c.F * C * nr) die(n + ": shape");
            if (!k::block_values((int) ti->type)) die(n + ": type " + ti->type_name() + " not decoded here");
            // (a row: C values of gate / up and of a fused gate_up, F of down - the width this tensor is read with)
            const int row_w = pr.first == "down" ? c.F : C;
            if (row_w % k::block_values((int) ti->type))
                die(n + ": a row is not whole " + ti->type_name() + " blocks");
            const size_t per = tensor_bytes(*ti) / c.E;
            std::vector<float> sc;
            const std::string sn = b + "ffn_" + pr.first + "_exps.scale";
            if (S.info(sn)) sc = host_f32(S, sn, c.E);
            else if (ti->type == k::kNVFP4) die(n + ": NVFP4 without its .scale");
            for (int i = 0; i < nr; ++i) {
                const int r = pr.second[i];
                Ly.ty[r] = (int) ti->type;
                Ly.eb[r] = per / nr;
                Ly.stride[r] = per;
                Ly.scale[r] = sc;
            }
            host_total += tensor_bytes(*ti);
            exp_jobs.push_back({l, n, pr.second});
        }
#ifdef IK2_EXL3
        if (c.exl3) {   // (an expert's slot: gate | up | down, each suh | svh | trellis from a 256-byte boundary)
            auto up = [](size_t v) { return (v + 255) / 256 * 256; };
            size_t off = 0;
            for (int r = 0; r < 3; ++r) {
                const size_t kk = r < 2 ? C : c.F, nn = r < 2 ? c.F : C;
                Ly.x3.suh[r] = off, Ly.x3.svh[r] = off + up(kk * 2), Ly.x3.trellis[r] = off + up(kk * 2) + up(nn * 2);
                Ly.x3.k2[r] = Ly.k2[r];
                off += Ly.eb[r];
            }
            Ly.x3.cb = c.exl3_cb;
            if (Ly.k2[0] != Ly.k2[1] || !ik2::exl3::k2_supported(Ly.k2[0], c.exl3_cb) ||
                !ik2::exl3::k2_supported(Ly.k2[2], c.exl3_cb))
                die("layer " + std::to_string(l) + ": EXL3 bitrates the kernels do not take");
        }
#endif
        if (c.n_pass > 1 && l >= c.core0 && l < c.core1) {   // the core: its later passes' message gates and queries
            static const char* mod[4] = {"attn", "k", "v", "mlp"};
            static const char* mod_ml[4] = {"q", "k", "v", "ffn"};   // (master's *_ctrl)
            for (int m = 0; m < 4; ++m) {
                const std::string p = ml ? b + "loop_" + mod_ml[m] + "_ctrl_" : b + "loop_" + mod[m] + "_";
                Ly.lp_down[m] = load_f32(S, p + "down.weight", (size_t) c.rank * 2 * C);
                for (int fg = 0; fg < 2; ++fg) {   // (the file's [C][rank] by rank, [rank][C]: k::loop_gate's layout)
                    const auto w = host_f32(S, p + (fg ? "gain.weight" : "forget.weight"), C * c.rank);
                    std::vector<float> t(w.size());
                    for (size_t ch = 0; ch < C; ++ch)
                        for (int r = 0; r < c.rank; ++r) t[(size_t) r * C + ch] = w[ch * c.rank + r];
                    (fg ? Ly.lp_gain[m] : Ly.lp_forget[m]) = dev_f32(t);
                }
            }
            // loop_res_query: rows 2 i (q's) and 2 i + 1 (the MoE's) of core layer i; loop_kv_res_query: k's and v's
            const size_t i = (size_t) (l - c.core0);
            std::vector<float> q(4 * C);
            if (ml) {   // (master keeps a core layer's four rows together, in this order)
                q = host_f32(S, b + "loop_msg_query.weight", (size_t) 4 * C);
            } else {
                std::memcpy(q.data(), lp_q.data() + 2 * i * C, C * 4);
                std::memcpy(q.data() + C, lp_kv.data() + 2 * i * C, C * 4);
                std::memcpy(q.data() + 2 * C, lp_kv.data() + (2 * i + 1) * C, C * 4);
                std::memcpy(q.data() + 3 * C, lp_q.data() + (2 * i + 1) * C, C * 4);
            }
            Ly.lp_query = dev_f32(q);
            lp_all.insert(lp_all.end(), q.begin(), q.end());
            if (l == c.core1 - 1) M.lp_query_all = dev_f32(lp_all);
        }
    }
    // the visits of a token and their state (FP8 E4M3 or FP16 KV; sliding layers ring-buffered in both CLI and --serve)
    M.V.resize(c.n_visit);
    for (int v = 0; v < c.n_visit; ++v) {
        Visit& Vi = M.V[v];
        if (c.n_pass == 1 || v < c.core0) Vi.l = v;
        else if (v < c.core0 + c.n_pass * n_core) Vi.l = c.core0 + (v - c.core0) % n_core, Vi.pass = (v - c.core0) / n_core;
        else Vi.l = v - (c.n_pass - 1) * n_core;
        const Layer& Ly = M.L[Vi.l];
        use_dev(Ly.dev);
        Vi.kv_cap = Ly.sliding ? std::min(ctx, c.window + std::max(chunk, ik2::draft::kBlock)) : ctx;
        const bool kv_host = v < (int) g_kv_host.size() && g_kv_host[v];
        if (kv_host || v == g_kv_swing) {   // (KV streaming: pinned host RAM, mapped for the GPU)
            const size_t b = (size_t) Vi.kv_cap * KD * (g_kv_fp8 ? 1 : 2);
            void *hk = nullptr, *hv = nullptr, *dk = nullptr, *dv = nullptr;
            if (cudaHostAlloc(&hk, b, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc(&hv, b, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
                die("KV streaming: no " + std::to_string(2 * b >> 20) + " MiB of pinned RAM for visit " +
                    std::to_string(v) + "'s K / V - a smaller --ctx");
            CU(cudaHostGetDevicePointer(&dk, hk, 0));
            CU(cudaHostGetDevicePointer(&dv, hv, 0));
            if (g_depth > 0) std::memset(hk, 0, b), std::memset(hv, 0, b);
            if (kv_host) {
                if (g_kv_fp8) Vi.kc8 = (uint8_t*) dk, Vi.vc8 = (uint8_t*) dv;
                else Vi.kc = (uint16_t*) dk, Vi.vc = (uint16_t*) dv;
                Vi.kv_host = true;
            } else {   // (the swing visit: its VRAM too, the tokens' - and the prompts' staging pair)
                g_swing_hk = dk, g_swing_hv = dv;
                g_swing_dk = dalloc<uint8_t>(b), g_swing_dv = dalloc<uint8_t>(b);
                if (g_kv_fp8) Vi.kc8 = (uint8_t*) g_swing_dk, Vi.vc8 = (uint8_t*) g_swing_dv;
                else Vi.kc = (uint16_t*) g_swing_dk, Vi.vc = (uint16_t*) g_swing_dv;
            }
            if (!g_ring_k[0] && g_ring_rows) {
                CU(cudaStreamCreateWithFlags(&g_kv_cs, cudaStreamNonBlocking));
                for (int s = 0; s < kKvRing; ++s) {
                    g_ring_k[s] = dalloc<uint8_t>(g_ring_rows * KD * (g_kv_fp8 ? 1 : 2));
                    g_ring_v[s] = dalloc<uint8_t>(g_ring_rows * KD * (g_kv_fp8 ? 1 : 2));
                    CU(cudaEventCreateWithFlags(&g_ring_ready[s], cudaEventDisableTiming));
                    CU(cudaEventCreateWithFlags(&g_ring_done[s], cudaEventDisableTiming));
                }
            }
        } else if (g_kv_fp8) {
            // (a visit's K and V in one allocation, V after K: the driver rounds every allocation up to its own
            //  granule - 2 MiB on NVIDIA - and a sliding visit's 3 MiB twice was 8 MiB of VRAM, 80 MiB a model)
            const size_t n = (size_t) Vi.kv_cap * KD;
            Vi.kc8 = dalloc<uint8_t>(2 * n);
            Vi.vc8 = Vi.kc8 + n;
        } else {
            const size_t n = (size_t) Vi.kv_cap * KD;
            Vi.kc = dalloc<uint16_t>(2 * n);
            Vi.vc = Vi.kc + n;
        }
        if (g_depth > 0 && !Vi.kv_host) {   // (IK2_DEPTH tests: the positions before the prompt read as zeros)
            const size_t b = (size_t) Vi.kv_cap * KD * (g_kv_fp8 ? 1 : 2);
            CU(cudaMemset(g_kv_fp8 ? (void*) Vi.kc8 : (void*) Vi.kc, 0, b));
            CU(cudaMemset(g_kv_fp8 ? (void*) Vi.vc8 : (void*) Vi.vc, 0, b));
        }
        Vi.h_k = dalloc<float>(3 * KD);
        Vi.h_v = dalloc<float>(3 * KD);
        Vi.h_attn = dalloc<float>(3 * C);
        Vi.h_mlp = dalloc<float>(3 * C);
    }
#ifdef IK2_EXL3
    if (x3_has(S, "output.weight")) c.n_rows = x3_rows(S, "output.weight");   // (an EXL3 head: its padded rows)
    else
#endif
    c.n_rows = (int) (S.info("output.weight")->elements() / C);
    M.out_w = load_mat(S, "output.weight", c.n_rows, (int) C);
    if (g_dense_q8) {   // (a layer's largest; the head's logits go a token at a time over its blocks)
        g_w16_n = (2 * HD + 2 * KD + (size_t) c.H * c.d_rel) * C;
        g_w16 = dalloc<uint16_t>(g_w16_n);
    }
    M.out_norm = load_f32(S, "output_norm.weight", C);
    M.out_res_score = load_f32(S, rw ? "output_res_query.weight" : "output_res_score.weight", C);
    M.embd = S.data("token_embd.weight");
    M.embd_type = (int) S.info("token_embd.weight")->type;
    if (!k::block_values(M.embd_type) && M.embd_type != kGgBF16 && M.embd_type != kGgF16e) die("token_embd's type");
    if (g_stage) cudaFree(g_stage), g_stage = nullptr, g_stage_bytes = 0;
    {
        size_t kv_bytes = 0;
        for (const auto& Vi : M.V) kv_bytes += (size_t) Vi.kv_cap * KD * (g_kv_fp8 ? 1 : 2) * 2;
        std::printf("kv cache: %s (%.2f GiB across %d layer%s)\n", g_kv_fp8 ? "FP8 E4M3" : "FP16",
                    kv_bytes / 1073741824.0, c.n_visit, c.n_pass > 1 ? " visits" : "s");
        std::fflush(stdout);
    }
    // (a device's K / V cache in VRAM, and in pinned RAM - KV streaming's visits, the swing's staging pair - in *ram)
    auto kv_vram = [&](int d, size_t* ram) {
        const size_t el = g_kv_fp8 ? 1 : 2;
        size_t v = 0, h = 0;
        for (const auto& Vi : M.V) {
            if (M.L[Vi.l].dev != d) continue;
            const size_t b = (size_t) Vi.kv_cap * KD * el * 2;
            (Vi.kv_host ? h : v) += b;
            if (g_swing_dk && (g_kv_fp8 ? (void*) Vi.kc8 : (void*) Vi.kc) == g_swing_dk) h += b;
        }
        if (d == 0 && g_ring_k[0]) v += (size_t) kKvRing * 2 * g_ring_rows * KD * el;
        if (ram) *ram = h;
        return v;
    };
    size_t fr = 0, tot = 0;
    for (int d = 0; d < n_gpu; ++d) {
        use_dev(d);
        CU(mem_info(&fr, &tot));
        if (d < 16) {   // (the VRAM line's weights: what this step took here, less its K / V cache)
            const size_t took = f_dense0[d] > fr ? f_dense0[d] - fr : 0, kv = kv_vram(d, nullptr);
            g_vparts[d].weights = took > kv ? took - kv : 0, g_vparts[d].measured = true;
        }
        std::printf("dense weights in VRAM: %.1f s; GPU %d: %.1f GiB of %.1f free\n", now() - t_dense, d,
                    fr / 1073741824.0, tot / 1073741824.0);
        std::fflush(stdout);
    }

    // the experts into pinned host memory: the allocations, then the reads, several files at once.  IK2_HOST=mmap:
    // read where the files are mapped instead (pageable: slower copies, no 323 GiB of host memory - for several
    // GPUs whose caches hold most of the experts)
    const double t_host = now();
    Pinned pin;
    double t_alloc = 0;
    // (the resident path keeps every expert in VRAM, so no pinned host copy is needed: the experts go from where the
    //  files are mapped straight to their slots, and stay in the page cache for the next load - IK2_HOST=pinned: as
    //  for the other models)
    const bool host_mmap = getenv("IK2_HOST") ? std::string(getenv("IK2_HOST")) == "mmap" : g_fast_want;
    // The offload path pins only the experts the VRAM tier does not hold (owner, v1.1.73): the layers' blocks only
    // reserved here (no RAM), the tier planned on the real free VRAM (EC.init), copied in from where the files are
    // mapped, then the rest read and pinned (below the warm) - an 8 GB card's tier is RAM a 16 GB PC does not need.
    // Linux, where the GPU reads a registered range at its own address; IK2_PIN_ALL=1: every expert pinned here.
    bool pin_later = false;
    bool res_stage = false;   // (the resident path's experts read a layer at a time, not from the files' mapping)
#ifndef _WIN32
    if (!host_mmap && g_off_want && !(getenv("IK2_PIN_ALL") && std::atoi(getenv("IK2_PIN_ALL"))) &&
        !(getenv("IK2_TIER_MIN") && std::atoi(getenv("IK2_TIER_MIN"))) &&
        !(getenv("IK2_ALLOC") && std::string(getenv("IK2_ALLOC")) == "hostalloc")) {
        int dv = 0, same = 0;
        CU(cudaGetDevice(&dv));
        CU(cudaDeviceGetAttribute(&same, cudaDevAttrCanUseHostPointerForRegisteredMem, dv));
        pin_later = same && host_register_works();
    }
#else
    // (Windows: the GPU does not read a registered range at its own address - each run of experts registered has a
    //  device address of its own, so the fetch finds an expert through a table of them, g_offs.tab)
    if (!host_mmap && g_off_want && !(getenv("IK2_PIN_ALL") && std::atoi(getenv("IK2_PIN_ALL"))) &&
        !(getenv("IK2_TIER_MIN") && std::atoi(getenv("IK2_TIER_MIN"))) &&
        !(getenv("IK2_ALLOC") && std::string(getenv("IK2_ALLOC")) == "hostalloc"))
        pin_later = g_offs.tab = true;
#endif
#ifdef MAYA_USE_SYCL   // (Intel: memory that exists cannot be registered - the experts are read into host memory that
                       //  is the device's too, every layer's allocated here: IK2_ALLOC=hostalloc's way)
    pin_later = g_offs.tab = false;
#endif
    if (host_mmap) {
        if (g_cpu) die("IK2_HOST=mmap with the CPU lane");
        if (g_off_want) die("IK2_HOST=mmap with the offload path (it reads pinned host memory: IK2_OFF=0)");
#ifdef __linux__
        // (the files and the experts' VRAM do not fit the RAM together - a 150 GB model on an APU, whose VRAM is the
        //  RAM: reading the whole files ahead fills the RAM the slots need, and the load crawls at a page fault at a
        //  time.  There the resident path reads a layer at a time into a pinned block, with the reads' threads.)
        if (g_fast_want)
            if (FILE* mi = std::fopen("/proc/meminfo", "r")) {
                char line[256];
                unsigned long long av_kb = 0;
                while (std::fgets(line, sizeof line, mi)) std::sscanf(line, "MemAvailable: %llu kB", &av_kb);
                std::fclose(mi);
                cudaDeviceProp dp{};
                CU(cudaGetDeviceProperties(&dp, 0));
                // (an integrated GPU's slots come out of the same RAM as the page cache)
                const size_t need = host_total + (dp.integrated ? host_total : 0);
                res_stage = av_kb && (size_t) av_kb * 1024 < need + ((size_t) 4 << 30);
            }
#endif
        for (const auto& J : exp_jobs) {
            Layer& Ly = M.L[J.l];
            const uint8_t* p = S.data(J.name);
            for (size_t i = 0; i < J.roles.size(); ++i) Ly.host[J.roles[i]] = p + i * Ly.eb[J.roles[i]];
            if (!res_stage) {   // (read ahead: a cold file otherwise comes in a page fault at a time)
                const size_t pg = 4096, a0 = (size_t) p & ~(pg - 1);
                ::madvise((void*) a0, (size_t) p - a0 + tensor_bytes(*S.info(J.name)), MADV_WILLNEED);
            }
        }
        std::printf(res_stage ? "experts: read a layer at a time into VRAM (the RAM does not hold the files beside them)\n"
                              : "experts: read where the files are mapped (IK2_HOST=mmap)\n");
        std::fflush(stdout);
    } else if (pin_later) {
        pin.blocks.resize(c.n_layer);
        for (int l = 0; l < c.n_layer; ++l) {
            Layer& Ly = M.L[l];
            const size_t slot_bytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2], layer_bytes = (size_t) c.E * slot_bytes;
#ifdef _WIN32   // (address space only: the runs the tier does not hold are committed below the warm)
            void* p = VirtualAlloc(nullptr, layer_bytes, MEM_RESERVE, PAGE_READWRITE);
            if (!p) die("the offload path: no address space for layer " + std::to_string(l) + "'s experts");
#else
            void* p = ::mmap(nullptr, layer_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) die("the offload path: no address space for layer " + std::to_string(l) + "'s experts");
#endif
            pin.blocks[l] = {p, layer_bytes, true, false};
            Ly.host_contig = true;
            Ly.slot_bytes = slot_bytes;
            Ly.stride[0] = Ly.stride[1] = Ly.stride[2] = slot_bytes;
            Ly.host[0] = (const uint8_t*) p;
            Ly.host[1] = Ly.host[0] + Ly.eb[0];
            Ly.host[2] = Ly.host[1] + Ly.eb[1];
            Ly.nopin.assign(c.E, 1);   // (till the rest is pinned, every copy in comes from the files)
        }
        for (const auto& J : exp_jobs) {
            Layer& Ly = M.L[J.l];
            const uint8_t* p = S.data(J.name);
            const size_t per = tensor_bytes(*S.info(J.name)) / c.E;
            for (size_t i = 0; i < J.roles.size(); ++i)
                Ly.fh[J.roles[i]] = p + i * Ly.eb[J.roles[i]], Ly.fstride[J.roles[i]] = per;
        }
        std::printf("experts: %.1f GiB, pinned once the VRAM tier is planned (only the ones it does not hold)\n",
                    host_total / 1073741824.0);
        std::fflush(stdout);
    } else {
        // Pinned host memory: anonymous mappings read into and then registered with CUDA, a layer as soon as its
        // reads are done (323 GiB in ~60 s from VAST); IK2_ALLOC=hostalloc: cudaHostAlloc instead, which pins at
        // ~3 GiB/s (the driver serializes it; 110-190 s)
#ifndef _WIN32
        bool use_mmap_reg = !(getenv("IK2_ALLOC") && std::string(getenv("IK2_ALLOC")) == "hostalloc") &&
                            host_register_works();
        pin.blocks.resize(c.n_layer);
        if (use_mmap_reg) {
            for (int l = 0; l < c.n_layer; ++l) {
                const Layer& Ly = M.L[l];
                const size_t slot_bytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
                const size_t layer_bytes = (size_t) c.E * slot_bytes;
                void* p = ::mmap(nullptr, layer_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p == MAP_FAILED) {
                    for (int k = 0; k < l; ++k) ::munmap(pin.blocks[k].ptr, pin.blocks[k].bytes);
                    pin.blocks.assign(c.n_layer, {});
                    use_mmap_reg = false;
                    break;
                }
                pin.blocks[l] = {p, layer_bytes, true, false};
            }
        }
#else
        bool use_mmap_reg = false;
        pin.blocks.resize(c.n_layer);
#endif
        // (pinned: the allocations and the reads overlap - a layer's reads start as soon as its buffer exists;
        // IK2_ALLOC_THREADS threads allocate, default 1)
        std::vector<std::atomic<int>> ready(c.n_layer);
        for (auto& r : ready) r.store(use_mmap_reg ? 1 : 0);
        for (int l = 0; l < c.n_layer; ++l) {
            Layer& Ly = M.L[l];
            const size_t slot_bytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
            Ly.host_contig = true;
            Ly.slot_bytes = slot_bytes;
            Ly.stride[0] = Ly.stride[1] = Ly.stride[2] = slot_bytes;
        }
        std::vector<std::thread> alloc_th;
        std::atomic<int> next_alloc{0};
        double t_alloc_end = 0;
        std::atomic<int> alloc_left{use_mmap_reg ? 0 : c.n_layer};
        if (!use_mmap_reg) {
            const int na = std::max(1, getenv("IK2_ALLOC_THREADS") ? std::atoi(getenv("IK2_ALLOC_THREADS")) : 1);
            for (int t = 0; t < na; ++t)
                alloc_th.emplace_back([&]() {
#if defined(__linux__)
                    // (the offload path on a PC of several NUMA nodes: the pinned experts spread over all of them,
                    //  page by page, so the CPU lane's threads on every node stream them at the sum of the nodes'
                    //  bandwidth - Jupiter's two Xeons: 85 GB/s against 50 from one node; IK2_NUMA=0: where the
                    //  allocation lands)
                    if (g_off_want && !(getenv("IK2_NUMA") && !std::atoi(getenv("IK2_NUMA")))) {
                        int nn = 0;
                        while (nn < 64 && std::filesystem::exists("/sys/devices/system/node/node" + std::to_string(nn))) ++nn;
                        if (nn > 1) {
                            const unsigned long mask = nn >= 64 ? ~0ul : (1ul << nn) - 1;
                            syscall(SYS_set_mempolicy, 3 /* MPOL_INTERLEAVE */, &mask, (unsigned long) nn + 1);
                        }
                    }
#endif
                    for (;;) {
                        const int l = next_alloc++;
                        if (l >= c.n_layer) return;
                        const size_t layer_bytes = (size_t) c.E * M.L[l].slot_bytes;
                        void* p = nullptr;
                        // (the offload path: mapped too - the GPU reads its misses from here itself)
                        CU(cudaHostAlloc(&p, layer_bytes, cudaHostAllocPortable | (g_off_want ? cudaHostAllocMapped : 0)));
                        pin.blocks[l] = {p, layer_bytes, false, false};
                        ready[l].store(1, std::memory_order_release);
                        if (--alloc_left == 0) t_alloc_end = now();
                    }
                });
        }
        auto wait_layer = [&](int l) {
            while (!ready[l].load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            Layer& Ly = M.L[l];
            uint8_t* buf = (uint8_t*) pin.blocks[l].ptr;
            Ly.host[0] = buf;
            Ly.host[1] = buf + Ly.eb[0];
            Ly.host[2] = buf + Ly.eb[0] + Ly.eb[1];
        };
        std::vector<std::atomic<int>> jobs_left(c.n_layer);
        for (auto& v : jobs_left) v.store(0);
        for (const auto& J : exp_jobs) ++jobs_left[J.l];
        std::mutex reg_m;
        std::condition_variable reg_cv;
        std::deque<int> reg_q;
        int reg_fail = 0;
        std::thread reg_th;
        if (use_mmap_reg)
            reg_th = std::thread([&]() {   // registers each layer once its reads are done, while the others are read
                for (int done = 0; done < c.n_layer; ++done) {
                    int l;
                    {
                        std::unique_lock<std::mutex> lk(reg_m);
                        reg_cv.wait(lk, [&] { return !reg_q.empty(); });
                        l = reg_q.front();
                        reg_q.pop_front();
                    }
                    const unsigned fl = cudaHostRegisterPortable | (g_off_want ? cudaHostRegisterMapped : 0);
                    if (cudaHostRegister(pin.blocks[l].ptr, pin.blocks[l].bytes, fl) == cudaSuccess)
                        pin.blocks[l].registered = true;
                    else
                        cudaGetLastError(), ++reg_fail;
                }
            });
        auto layer_read = [&](int l) {
            if (!use_mmap_reg) return;
            {
                std::lock_guard<std::mutex> lk(reg_m);
                reg_q.push_back(l);
            }
            reg_cv.notify_one();
        };
        for (int l = 0; l < c.n_layer; ++l)
            if (jobs_left[l].load() == 0) layer_read(l);
        std::vector<std::thread> th;
        std::atomic<int> next{0};
        for (int t = 0; t < threads; ++t)
            th.emplace_back([&]() {
                for (;;) {
                    const int j = next++;
                    if (j >= (int) exp_jobs.size()) return;
                    const auto& J = exp_jobs[j];
                    wait_layer(J.l);
                    const Layer& Ly = M.L[J.l];
                    const size_t role_off = J.roles[0] == 0 ? 0 : (J.roles[0] == 1 ? Ly.eb[0] : Ly.eb[0] + Ly.eb[1]);
                    const size_t exp_bytes = tensor_bytes(*S.info(J.name)) / c.E;
                    uint8_t* dst = (uint8_t*) pin.blocks[J.l].ptr + role_off;
                    read_into_strided(S.paths[S.file_of(J.name)], S.file_offset(J.name), c.E, exp_bytes,
                                      Ly.slot_bytes, dst);
                    if (--jobs_left[J.l] == 0) layer_read(J.l);
                }
            });
        for (auto& t : alloc_th) t.join();
        for (auto& t : th) t.join();
        for (int l = 0; l < c.n_layer; ++l) wait_layer(l);   // (host[] of layers no job read)
        t_alloc = (use_mmap_reg ? 0.0 : t_alloc_end - t_host);
        const double t_read = now() - t_host - t_alloc;   // (the reads left after the last allocation)
        double t_pin = 0;
        if (use_mmap_reg) {
            const double tp0 = now();
            reg_th.join();   // (the layers read last are still registering)
            t_pin = now() - tp0;
            if (reg_fail > 0)
                std::fprintf(stderr, "maya-ik2: warning: cudaHostRegister failed on %d layers (running pageable)\n",
                             reg_fail);
        }
        if (use_mmap_reg) {
            std::printf("experts in pinned (mmap+register) memory: %.1f GiB; allocating %.1f s, reading %.1f s "
                        "(%.2f GiB/s), pinning %.1f s\n",
                        host_total / 1073741824.0, t_alloc, t_read, host_total / 1073741824.0 / t_read, t_pin);
        } else {
            std::printf("experts in pinned memory: %.1f GiB; allocating %.1f s, reading %.1f s (%.2f GiB/s)\n",
                        host_total / 1073741824.0, t_alloc, t_read, host_total / 1073741824.0 / t_read);
        }
        std::fflush(stdout);
    }

    // (GPU 0's free memory before drafting's allocations below - the head's FP16 copy, the convs' records, the Q6_K
    //  scratch: the prompt path's choice (W.T_sup) is made on it, so that drafting on and off take the same one)
    size_t fr_plain0 = 0;
    {
        size_t t0 = 0;
        DevScope on(0);
        CU(mem_info(&fr_plain0, &t0));
    }
    // the drafter: loaded on GPU 0 below, after the work buffers and before the expert cache (draft_path: planned)
    ik2::draft::Drafter* drafter = nullptr;
    uint16_t* draft_head = M.out_w.f16;
    if (!draft_path.empty()) {
        if (n_gpu != 1) die("--draft: one GPU only so far");
        // (a Q8_0 head: the fold reads its blocks a chunk at a time and the base logits are products with them - no
        //  FP16 copy of it, 0.9 GiB for Inkling 2's, which at a long context's start had no room beside the cache)
        if (!draft_head && !M.out_w.q8 && M.out_w.raw && k::block_values(M.out_w.type)) {
            // (a head kept as other blocks - Q6_K, Q5_K: an FP16 copy of it for the drafter's fold and base logits)
            draft_head = g_draft_head16 = dalloc<uint16_t>((size_t) c.n_rows * c.C);
            k::decode_f16(M.out_w.type, M.out_w.raw, (size_t) c.n_rows * c.C, draft_head, g_s);
            CU(cudaStreamSynchronize(g_s));
            std::printf("drafter: an FP16 copy of the %.2f GiB output head for it (the model's own logits: from its "
                        "blocks, as without the drafter)\n", (size_t) c.n_rows * c.C * 2 / 1073741824.0);
        }
#ifdef IK2_EXL3
        // (an EXL3 head: its decode for the drafter's fold and base logits, as planar Q8_0 - read the way a GGUF's Q8_0
        //  head is, half an FP16 copy's bytes a window, and the drafter's step then a CUDA graph; IK2_EXL3_DRAFT_F16=1:
        //  an FP16 copy.  Either way only the drafts read it: the model's own logits come from the EXL3 head)
        static const bool x3_f16 = getenv("IK2_EXL3_DRAFT_F16") && std::atoi(getenv("IK2_EXL3_DRAFT_F16"));
        if (!draft_head && !M.out_w.x3.empty() && x3_f16) {
            draft_head = g_draft_head16 = dalloc<uint16_t>((size_t) c.n_rows * c.C);
            for (const auto& sg : M.out_w.x3) {
                if (sg.f16) CU(cudaMemcpy(draft_head + (size_t) sg.r0 * c.C, sg.f16, (size_t) sg.n * c.C * 2, cudaMemcpyDeviceToDevice));
                else ik2::exl3::reconstruct_rows(sg.m, draft_head + (size_t) sg.r0 * c.C, false, g_s);
            }
            CU(cudaStreamSynchronize(g_s));
            std::printf("drafter: an FP16 copy of the EXL3 head, %.2f GiB (the model's own logits: from the EXL3 head)\n",
                        (size_t) c.n_rows * c.C * 2 / 1073741824.0);
        } else if (!draft_head && !M.out_w.x3.empty()) {
            if (c.C % 32) die("--draft: an EXL3 head of width " + std::to_string(c.C) + " (not a multiple of 32)");
            g_x3_hq8 = dalloc<int8_t>((size_t) c.n_rows * c.C);
            g_x3_hq8d = dalloc<uint16_t>((size_t) c.n_rows * (c.C / 32));
            constexpr int kChunk = 16384;   // (rows decoded at a time: a multiple of 128, the views' unit)
            uint16_t* tmp = dalloc<uint16_t>((size_t) kChunk * c.C);
            auto quant = [&](const uint16_t* src, size_t r0, size_t nr) {
                const size_t nblk = nr * (c.C / 32);
                f16_to_q8p_kernel<<<(unsigned) ((nblk * 32 + 255) / 256), 256, 0, g_s>>>(
                    src, nblk, g_x3_hq8 + r0 * c.C, g_x3_hq8d + r0 * (c.C / 32));
                CU(cudaGetLastError());
            };
            for (const auto& sg : M.out_w.x3) {
                if (sg.f16) {
                    quant(sg.f16, (size_t) sg.r0, (size_t) sg.n);
                    continue;
                }
                for (int c0 = 0; c0 < sg.n; c0 += kChunk) {
                    const int nc = std::min(kChunk, sg.n - c0);
                    ik2::exl3::reconstruct_rows(ik2::exl3::view(sg.m, c0, nc), tmp, false, g_s);
                    quant(tmp, (size_t) sg.r0 + c0, (size_t) nc);
                }
            }
            CU(cudaStreamSynchronize(g_s));
            cudaFree(tmp);
            std::printf("drafter: the EXL3 head's decode as planar Q8_0, %.2f GiB (the model's own logits: from the EXL3 "
                        "head)\n", ((size_t) c.n_rows * c.C + (size_t) c.n_rows * (c.C / 32) * 2) / 1073741824.0);
        }
#endif
        if (!draft_head && !M.out_w.q8 && !g_x3_hq8) die("--draft: the output head is neither FP16 nor planar Q8_0");
        if (draft_head && !g_draft_head16) g_draft_head16 = draft_head;   // (an F16 head, an EXL3 pack's: read as it is)
        g_final_tap = c.n_pass == 1 ? 7 : 3;
        g_taps_ld = std::max(chunk, ik2::draft::kBlock);
    }
    if (!draft_path.empty() || g_lookup) {   // (the verify window's records of every conv: rollback_block)
        for (auto& Vi : M.V) {
            const size_t cc[4] = {KD, KD, C, C};
            for (int i = 0; i < 4; ++i) {
                Vi.rec_old[i] = dalloc<float>(3 * cc[i]);
                Vi.rec_x[i] = dalloc<float>((size_t) ik2::draft::kBlock * cc[i]);
            }
        }
        // (Q6_K blocks - Inkling 2 Small's head and attention outputs - in a verify window: the column products'
        //  scratch now, before the tier takes the room; at the first window, inside a captured graph on the offload
        //  path, it could not be allocated - the drafter's windows and the prompt lookup's alike)
        auto q6 = [](const Mat& m) { return m.raw && !m.q8 && m.type == k::kQ6_K; };
        bool any_q6 = q6(M.out_w);
        for (const Layer& Ly : M.L)
            for (const Mat* m : {&Ly.wq, &Ly.wk, &Ly.wv, &Ly.wr, &Ly.wgate, &Ly.wo, &Ly.wqkvrg, &Ly.wqrg}) {
                any_q6 = any_q6 || q6(*m);
                for (int i = 0; i < m->nseg; ++i) any_q6 = any_q6 || q6(m->seg[i]);
            }
        if (any_q6) k::q6k_cols_reserve();
    }
    {   // (the VRAM line's verify window: what the steps above took on GPU 0 beside the drafter's head copy)
        const size_t head = g_draft_head16 ? (size_t) c.n_rows * c.C * 2 : g_x3_hq8 ? (size_t) c.n_rows * (c.C + c.C / 16) : 0, f = free_on(0);
        const size_t took = fr_plain0 > f ? fr_plain0 - f : 0;
        g_vparts[0].window = took > head ? took - head : 0;
    }

    // the work buffers and the expert cache, a set a GPU
    for (int d = 0; d < n_gpu; ++d) {
    use_dev(d);
    CU(mem_info(&fr, &tot));
    Work& W = g_dev[d].W;
    W.Tm = std::max(chunk, 1);
    mem_log("before the work buffers");
    W.ctx = ctx;
    W.nk_max = std::min(ctx, ctx);
    // Tokens a layer-major prefill pass (every expert not in VRAM streams in once a pass): 16384 when there is room
    // (a pass's scratch is ~280 KB a token: 4.6 GB, taken from the expert cache), else 4096.
    // (a looped model's prompts go through forward(): forward_prefill_sup has no loop yet)
    // ... nor the resident path's models: a pass borrows cache slots, which would evict experts.
    // (Drafting on or off, the same choice - its passes give other bits than forward()'s chunks: the drafter's context
    //  comes from forward_prefill_sup's taps too, and GPU 0's room is counted before drafting's allocations)
    const size_t fr_sup = d == 0 ? fr_plain0 : fr;
    // The pass size from GPU 0's measured room: 4096 tokens, doubled (8192, 16384) while the bigger pass's scratch
    // stays within a ninth of that room (a 32 GB card at 256K context, 21.4 GiB: 8192 - a prompt of up to 8K in one sweep
    // of the experts, half the expert streaming of two 4096 passes, for ~1.2 GiB less expert tier; below ~20.7 GiB, as
    // with a longer context, 4096), never past the context.
    // (the scratch a pass of T tokens takes: this loop's T_buf-sized buffers, from the model's own sizes)
    auto sup_bytes = [&](size_t T) {
        const size_t S = T * c.K, n_blk = (size_t) (c.n_layer / c.block + 1);
        return T * (4 * ((5 + n_blk) * C + c.E + 2 * (size_t) c.F) + 2 * (2 * C + (size_t) c.F) + 4) + S * 8 * 4 +
               (g_tp ? S * c.F * 2 : 0);
    };
    if (d == 0) {
        W.T_sup = 0;
        if ((n_gpu == 1 || dual()) && c.n_pass == 1 && !g_fast_want && fr_sup >= (20ULL << 30)) {
            W.T_sup = 4096;
            while (W.T_sup < 16384 && W.T_sup < ctx && sup_bytes((size_t) W.T_sup * 2) * 9 <= fr_sup) W.T_sup *= 2;
        }
        // IK2_SUP=N: tokens a layer-major prefill pass (each pass streams every expert not in the cache once)
        if (W.T_sup > 0 && getenv("IK2_SUP")) W.T_sup = std::max(W.Tm, std::atoi(getenv("IK2_SUP")));
        if (W.T_sup > 0)
            std::printf("prompt passes: %d tokens (scratch %.2f GiB of GPU 0's %.1f GiB free%s)\n", W.T_sup,
                        sup_bytes(W.T_sup) / 1073741824.0, fr_sup / 1073741824.0,
                        getenv("IK2_SUP") ? ", IK2_SUP" : "; IK2_SUP=N sets it");
    } else {
        W.T_sup = g_dev[0].W.T_sup;   // (one pass size on every device: the passes run across them)
    }
    const size_t Tm = W.Tm, S8 = Tm * c.K;
    const size_t T_buf = std::max(Tm, (size_t) W.T_sup), S_buf = T_buf * c.K;
    W.blk_ld = T_buf;
    for (float** p : {&W.h, &W.r, &W.tmp}) *p = dalloc<float>(T_buf * C);
    for (float** p : {&W.res, &W.a, &W.xq, &W.xk, &W.xv}) *p = dalloc<float>(Tm * C);
    W.q = dalloc<float>(Tm * HD), W.gate = dalloc<float>(Tm * HD), W.o = dalloc<float>(Tm * HD);
    W.kk = dalloc<float>(Tm * KD), W.vv = dalloc<float>(Tm * KD), W.kconv = dalloc<float>(Tm * KD);
    W.vconv = dalloc<float>(Tm * KD);
    W.rr = dalloc<float>(Tm * c.H * c.d_rel), W.sink = dalloc<float>(Tm * c.H);
    W.dyn = dalloc<float>(2 * Tm * c.KV * 4);   // (a full layer's dynamic taps: k's, and on the resident path v's beside)
    W.lg_cap = std::max((size_t) 8 * c.H * (size_t) ctx + (size_t) 8 * c.H * 128 * 130, (size_t) 64 << 20);
    W.lg = dalloc<float>(W.lg_cap);
    W.blocks = dalloc<float>((size_t) (c.n_layer / c.block + 1) * T_buf * C);
    W.x16 = dalloc<uint16_t>(Tm * std::max(C, HD)), W.xk16 = dalloc<uint16_t>(Tm * C), W.xv16 = dalloc<uint16_t>(Tm * C);
    if (W.T_sup > 0 || dual()) W.xq16_sup = dalloc<uint16_t>(T_buf * C);
    if (!getenv("IK2_RELB") || std::atoi(getenv("IK2_RELB"))) {
        W.relb_ext = std::max(c.extent, c.extent_swa);
        W.relb = dalloc<float>((size_t) Work::kRelbRows * c.H * W.relb_ext);
    }
    if (g_kv_fp8) {
        // (the FP16 copies of a visit's FP8 rows: read only by the prompt attention that goes through cuBLAS - Volta,
        //  Turing, IK2_FLASH=0, IK2_RELB=0.  Where the fused attention reads the FP8 rows themselves - every other
        //  card - they are not allocated: 2 x 64 MiB at 32K context or more go to the experts)
        W.kv_tmp_cap = std::min(ctx, 32768);
        const bool fused = g_flash && !g_flash_tu && c.D == 128 && W.relb;
        if (!fused) {
            W.kv_k16 = dalloc<uint16_t>((size_t) W.kv_tmp_cap * KD);
            W.kv_v16 = dalloc<uint16_t>((size_t) W.kv_tmp_cap * KD);
        }
    }
    W.pos = dalloc<int>(T_buf);
    W.rlog = dalloc<float>(T_buf * c.E), W.route_d = dalloc<int>(S_buf * 2);
    W.ex16 = dalloc<uint16_t>(T_buf * C), W.w16 = dalloc<uint16_t>((size_t) 2 * c.F * C);   // (one expert's tokens)
    W.h16 = dalloc<uint16_t>(std::max<size_t>(64, T_buf) * c.F);
    W.gu32_bytes = 4 * std::max({S8 * 2 * (size_t) c.F,
                  Tm * std::max<size_t>(2 * HD + 2 * KD + (size_t) c.H * c.d_rel + c.H,
                                        (2 * HD + (size_t) c.H * c.d_rel + c.H) + 2 * (KD + (size_t) c.KV * 4)),
                  T_buf * 2 * (size_t) c.F, (W.lg_cap + 1) / 2});
    W.gu32 = dalloc<float>(W.gu32_bytes / 4);
    W.qkv = W.gu32;
    W.lg16 = (uint16_t*) W.gu32;
    W.y32 = dalloc<float>(std::max<size_t>(64, T_buf) * C);
    if (c.exl3) {   // (the EXL3 window: its picks' slots and their rows in pick order)
        W.x3plan = dalloc<const uint8_t*>(std::max<size_t>(64, S_buf));
        W.x3part = dalloc<float>(std::max<size_t>(64, S_buf) * c.F);
        W.x3grp = dalloc<unsigned long long>(64 + (65 + 64 + 2) / 2 + 1);
        // (the prompt's starts, then the grouped path's ranges - or the offload path's batches, one an expert at most)
        W.x3bnd = dalloc<int>((size_t) (c.E + 1) * (c.E + 2));
        for (int p = 0; p < 2; ++p) CU(cudaHostAlloc(&W.x3bnd_h[p], (size_t) (c.E + 1) * (c.E + 2) * 4, cudaHostAllocPortable));
        W.x3eptr = dalloc<unsigned long long>((size_t) c.E);
        for (int p = 0; p < 2; ++p) CU(cudaHostAlloc(&W.x3eptr_h[p], (size_t) c.E * (c.E + 1) * 8, cudaHostAllocPortable));
    }
    if (g_tp) W.tp_h = dalloc<uint16_t>(std::max<size_t>(64, S_buf) * c.F);   // (one expert's tokens; the token path's <= 64 rows)
    W.wtr = dalloc<float>(S_buf);
    W.sg = dalloc<float>(S_buf), W.su = dalloc<float>(S_buf), W.wt = dalloc<float>(S_buf);
    W.gidx = dalloc<int>(S_buf), W.inv = dalloc<int>(S_buf);
    W.blob = dalloc<const uint8_t*>(S8), W.tok = dalloc<int>(S8);
    for (int i = 0; i < Work::kPackRing; ++i) {
        CU(cudaHostAlloc(&W.pack_h[i], 8192, cudaHostAllocPortable));
        W.pack_d[i] = dalloc<uint8_t>(8192);
        if (g_cpu) CU(cudaHostAlloc(&W.y_h[i], (size_t) 64 * C * 4, cudaHostAllocPortable));
    }
    W.T_host = (int) std::max<size_t>(T_buf, W.T_sup > 0 ? (size_t) ctx : 0);   // (a lent scratch can take up to ctx)
    const size_t S_host = (size_t) W.T_host * c.K;
    for (int i = 0; i < 2; ++i) {
        CU(cudaHostAlloc(&W.gidx_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.inv_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.sg_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.su_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.wt_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.wtr_h[i], S_host * 4, cudaHostAllocPortable));
    }
    CU(cudaHostAlloc(&W.x_h, (size_t) 8 * C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.emb_h, Tm * C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.pos_h, (size_t) W.T_host * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.route_h, S_host * 8, cudaHostAllocPortable));
    W.argmax_d = dalloc<int>(Tm);
    CU(cudaHostAlloc(&W.argmax_h, Tm * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.logits_h, (size_t) c.n_rows * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.cand_h, (size_t) (2 + 2 * kCandCap) * 4, cudaHostAllocPortable));
    {   // (IK2_RG_SLOTS: the slots - tokens x picks - up to which a prompt's experts go by groups; 0: never)
        // (96 tokens by default: past ~128 the FP16 GEMMs are the faster way)
        const int want = getenv("IK2_RG_SLOTS") ? std::atoi(getenv("IK2_RG_SLOTS")) : 96 * c.K;
        W.rg_slots = std::max(0, std::min(want, (int) std::max<size_t>(64, T_buf)));
        W.rg_groups = c.E + W.rg_slots / k::kGroupMax;
        W.rg_bytes = (size_t) W.rg_groups * (8 + 4 + 8 * k::kGroupMax) + (size_t) W.rg_slots * 16;
        CU(cudaHostAlloc(&W.rg_h, W.rg_bytes, cudaHostAllocPortable));
        W.rg_d = dalloc<uint8_t>(W.rg_bytes);
    }
    W.cand_d = dalloc<int>(2 + 2 * kCandCap);
    W.cand_part = dalloc<int>(k::cand_scratch(c.n_vocab));
    const int n_ev = (c.E + Work::kMissBatch - 1) / Work::kMissBatch;
    W.miss_ev.resize(n_ev);
    for (int i = 0; i < n_ev; ++i) CU(cudaEventCreateWithFlags(&W.miss_ev[i], cudaEventDisableTiming));
    for (int r = 0; r < Work::kPfRing; ++r) {
        W.pf_evs[r].resize(n_ev);
        for (int i = 0; i < n_ev; ++i) CU(cudaEventCreateWithFlags(&W.pf_evs[r][i], cudaEventDisableTiming));
    }
    W.cnt.assign(c.E + 1, 0);
    W.start.assign(c.E + 1, 0);
    W.fill.assign(c.E + 1, 0);
    W.hit_exps.reserve(c.E);
    W.miss_exps.reserve(c.E);
    W.slot_ptrs.assign(c.E, nullptr);
    W.seen_stamp.assign(c.E, 0);
    W.gi_stamp.assign(c.E, 0);
    W.seen_late.assign(c.E, 0);
    W.gi_idx.assign(c.E, 0);
    W.logits = dalloc<float>((size_t) 16 * c.n_rows);
    if (c.n_pass > 1) {
        W.lp_pre = dalloc<float>(Tm * C);
        W.lp_bank = dalloc<float>((size_t) (n_core / c.block) * Tm * C);   // (the pass's blocks after its first, its final stream)
        W.lp_msg = dalloc<float>(4 * Tm * C);
        W.lp_msg_all = dalloc<float>((size_t) (c.core1 - c.core0) * 4 * C);
        W.lp_in = dalloc<float>(3 * Tm * C);
        W.lp_g = dalloc<float>(3 * Tm * (2 * (size_t) c.rank + 2));
        W.lp_a = dalloc<float>(3 * Tm * (size_t) c.rank);
        W.lp_f = dalloc<float>(2 * Tm * C);
    }
    if (d < 16) {   // (the VRAM line's work buffers: a prompt pass's - sup_bytes' - and one token's, the rest of them)
        size_t f1 = 0, t1 = 0;
        CU(mem_info(&f1, &t1));
        const size_t w = fr > f1 ? fr - f1 : 0, sup = W.T_sup > 0 ? std::min(w, sup_bytes(T_buf)) : 0;
        g_vparts[d].prompt = sup, g_vparts[d].act = w - sup;
    }
    for (auto& Vi : M.V) {   // the conv histories start at zero
        if (M.L[Vi.l].dev != d) continue;
        CU(cudaMemset(Vi.h_k, 0, 3 * KD * 4));
        CU(cudaMemset(Vi.h_v, 0, 3 * KD * 4));
        CU(cudaMemset(Vi.h_attn, 0, 3 * C * 4));
        CU(cudaMemset(Vi.h_mlp, 0, 3 * C * 4));
    }
    mem_log("before the staging");
    ExpertCache& EC = g_dev[d].EC;
    if (g_off_want && d == 0) {   // the offload path's staging: 2 K slots a slot size (an expert's bytes)
        g_offs.pool.assign(c.n_layer, -1);
        std::vector<size_t> sizes;
        for (int l = 0; l < c.n_layer; ++l) {
            const size_t sb = M.L[l].slot_bytes;
            if (sb % 16 || !M.L[l].host_contig) die("the offload path: an expert's blocks not as it needs them");
            auto it = std::find(sizes.begin(), sizes.end(), sb);
            g_offs.pool[l] = (int) (it - sizes.begin());
            if (it == sizes.end()) sizes.push_back(sb);
        }
#ifdef MAYA_USE_SYCL
        // (Intel: the staging is the part of the VRAM that follows the text - an expert fetched once stays for the
        //  tokens after it, where the tier is the profile's fixed choice.  A third of the VRAM the experts get, no
        //  more than half of what does not fit, shared by the slot sizes: on a 12 GB card the decode after a short
        //  prompt is 1.4x the 2 K slots', after a long one 1.09x, the same tokens.  IK2_STAGE: the slots by hand.)
        int st_auto = 2 * c.K;
        std::vector<int> st_per;
        {
            size_t fr_s = 0, tot_s = 0, per = 0;
            CU(mem_info(&fr_s, &tot_s));
            for (size_t sb : sizes) per += sb;
            const size_t have = fr_s > ((size_t) 1 << 30) ? fr_s - ((size_t) 1 << 30) : 0;
            const size_t lack = host_total > have ? host_total - have : 0;
            if (per)
                st_auto = (int) std::min<size_t>(512, std::max<size_t>(2 * c.K, std::min(have / 3, lack / 2) / per));
            // (a looped model, the looped order: the staging leaves the tier the room of the looped layers whole -
            //  every visit of theirs then finds its experts in VRAM - where that still leaves it 2 K slots a size;
            //  the tier takes what is left below, less the same quarter of a GiB.  IK2_STAGE as before.)
            // (IK2_TIER_CORE=whole only: on a 12 GB card it fetched more a token than the wider staging - 266 vs 255
            //  MiB at a 16 K context, 319 vs 249 at 32 K)
            const char* tc = getenv("IK2_TIER_CORE");
            const bool core_whole = tc && !std::strcmp(tc, "whole");
            const int ord = ik2::tier::forced_order(getenv("IK2_TIER_ORDER"));
            if (per && c.n_pass > 1 && (ord < 0 || ord == 2) && !getenv("IK2_STAGE") && core_whole) {
                std::vector<int> vis(c.n_layer, 0);
                for (const auto& Vi : M.V) ++vis[Vi.l];
                size_t core = (size_t) 32 << 20;   // (the staging's own lists and the tier's rounding)
                for (int l = 0; l < c.n_layer; ++l)
                    if (vis[l] > 1) core += (size_t) c.E * ((M.L[l].slot_bytes + 255) / 256 * 256);
                const size_t room_t = (size_t) (getenv("IK2_ROOM_MB") ? std::atof(getenv("IK2_ROOM_MB")) : 256.0) << 20;
                const size_t left = fr_s > room_t + core ? fr_s - room_t - core : 0;
                if (left / per >= (size_t) (2 * c.K) && left / per < (size_t) st_auto) {
                    st_auto = (int) (left / per);
                    std::printf("staging: %d slots a size, so that the tier holds the looped layers whole (%.2f GiB)\n",
                                st_auto, core / 1073741824.0);
                } else if (left / per < (size_t) (2 * c.K))
                    std::printf("NOTE maya-ik2: the looped layers (%.2f GiB) do not fit the VRAM tier whole beside the "
                                "staging at this context\n", core / 1073741824.0);
            }
        }
        // (every slot size the same count: Mini's 4 last layers - slots twice the others', 4 of a token's 48 visits -
        //  dealt fewer by their visits, or more by their bytes, both fetched more bytes a token: 273 / 314 vs 251 MiB)
        st_per.assign(sizes.size(), st_auto);
        if (const char* se = getenv("IK2_STAGE")) {   // (by hand: one figure, or one a slot size - "400,32")
            int last = st_auto;
            for (size_t i = 0; i < st_per.size(); ++i) {
                if (se && *se) last = std::atoi(se);
                st_per[i] = last;
                if (se) se = std::strchr(se, ','), se = se ? se + 1 : nullptr;
            }
        }
        for (int& n : st_per) n = std::max(c.K, n);
        size_t st_i = 0;
#else
        const int n_st = std::max(c.K, getenv("IK2_STAGE") ? std::atoi(getenv("IK2_STAGE")) : 2 * c.K);
#endif
        for (size_t sb : sizes) {
#ifdef MAYA_USE_SYCL
            int n_st = st_per[st_i++];
            // (Intel: a slot size's staging the driver refuses in one allocation, larger than the most it gives in
            //  one: as many slots as one allocation holds - the kernels address the staging as one block)
            uint8_t* st_whole = nullptr;
            if ((size_t) n_st * sb > maya::sycl_compat::max_alloc() &&
                cudaMalloc(&st_whole, (size_t) n_st * sb) != cudaSuccess) {
                const int n1 = std::max(c.K, (int) (maya::sycl_compat::max_alloc() / sb));
                std::printf("staging: %d slots of %.1f MiB instead of %d (the most this GPU gives in one allocation)\n",
                            n1, sb / 1048576.0, n_st);
                n_st = n1, st_whole = nullptr;
            }
#endif
            k::OffStage st;
            st.sb = sb, st.n = n_st;
#ifdef MAYA_USE_SYCL
            st.data = st_whole ? st_whole : dalloc<uint8_t>((size_t) n_st * sb);
#else
            st.data = dalloc<uint8_t>((size_t) n_st * sb);
#endif
            st.tag = dalloc<int>(n_st);
            st.used = dalloc<uint32_t>(n_st);
            st.hand = dalloc<int>(1);
            CU(cudaMemsetAsync(st.tag, 0xff, (size_t) n_st * 4, g_s));
            CU(cudaMemsetAsync(st.used, 0, (size_t) n_st * 4, g_s));
            CU(cudaMemsetAsync(st.hand, 0, 4, g_s));
            g_offs.stage.push_back(st);
            std::vector<cudaEvent_t> a(n_st), b(n_st);
            for (int i = 0; i < n_st; ++i) {
                CU(cudaEventCreateWithFlags(&a[i], cudaEventDisableTiming));
                CU(cudaEventCreateWithFlags(&b[i], cudaEventDisableTiming));
            }
            g_offs.ring_free.push_back(a), g_offs.ring_full.push_back(b), g_offs.ring_hand.push_back(0);
            g_offs.ring_n.push_back(n_st);
        }
        g_offs.fl = dalloc<k::OffFetch>(1);
        if (g_off_draft) {   // (the verify window's staging and lists)
            if (c.K * ik2::draft::kBlock > kOffWin) die("the offload path's window: more picks than its staging");
            for (size_t sb : sizes) {
                k::OffStage st;
                st.sb = sb, st.n = kOffWin;
                st.data = dalloc<uint8_t>((size_t) kOffWin * sb);
                st.tag = dalloc<int>(kOffWin);
                st.used = dalloc<uint32_t>(kOffWin);
                st.hand = dalloc<int>(1);
                CU(cudaMemsetAsync(st.tag, 0xff, (size_t) kOffWin * 4, g_s));
                CU(cudaMemsetAsync(st.used, 0, (size_t) kOffWin * 4, g_s));
                CU(cudaMemsetAsync(st.hand, 0, 4, g_s));
                g_offs.wstage.push_back(st);
            }
            g_offs.flw = dalloc<k::OffFetch>(kOffWin / k::kOffMaxK);
            CU(cudaMemsetAsync(g_offs.flw, 0, sizeof(k::OffFetch) * (kOffWin / k::kOffMaxK), g_s));
        }
        g_offs.cnt = dalloc<k::OffCount>(1);
        g_offs.heat = dalloc<uint32_t>((size_t) c.n_layer * c.E);
        CU(cudaMemsetAsync(g_offs.cnt, 0, sizeof(k::OffCount), g_s));
        CU(cudaMemsetAsync(g_offs.heat, 0, (size_t) c.n_layer * c.E * 4, g_s));
        CU(cudaStreamSynchronize(g_s));
        int sms = 0;
        CU(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        g_offs.blocks = std::max(8, 2 * sms);
    }
    mem_log("after the staging");
    // The drafter, now that the work buffers have their VRAM: it takes room only where the cache still holds every
    // expert beside it (the resident path, the plan's - drafting never changes it) - its context rows in FP16, else
    // in FP8 (2 KiB a position instead of 4: the drafts only, the target checks every token; IK2_DRAFT_KV=f16 / fp8
    // takes one), else it is left out with a NOTE.  Measured here, not estimated: the plan reserves a fixed 1.5 GiB
    // for the work buffers, and at 262,144 tokens they take more - a drafter loaded before them took the experts'
    // last 135 MiB, and the model ran on the cache path at two thirds of its speed.
    if (d == 0 && !draft_path.empty()) {
        size_t cache_need = 0;   // (every expert in slots, as ExpertCache::init sizes them)
        for (int l = 0; l < c.n_layer; ++l)
            cache_need += (size_t) c.E * ((M.L[l].eb[0] + M.L[l].eb[1] + M.L[l].eb[2] + 255) / 256 * 256);
        const size_t keep = cache_need + ((size_t) 256 << 20) + ((size_t) 32 << 20);   // (+ the cache's room, slack)
        const char* kv_env = getenv("IK2_DRAFT_KV");
        const std::string kv_want = kv_env && *kv_env ? kv_env : "auto";
        if (kv_want != "auto" && kv_want != "f16" && kv_want != "fp8")
            die("unknown IK2_DRAFT_KV=" + kv_want + " (expected f16 or fp8)");
        const double t0 = now();
        size_t short_b = 0;
        // (the offload path: the plan's rows; it keeps the tier half a GiB beside the 1 GiB left free there)
        const bool off_dr = g_off_want && !g_fast_want;
        const size_t off_keep = (size_t) 3 << 29;
        // (IK2_DRAFT_GPU=N: the drafter on GPU N, in the two-GPU split with the target's head as planar Q8 - the
        //  drafter's VRAM is then N's, the expert tier of GPU 0 keeps it; see DraftRemote)
        const char* dg_env = getenv("IK2_DRAFT_GPU");
        const int dg = dg_env && *dg_env ? std::atoi(dg_env) : -1;
        if (dg > 0 && g_drem.dev < 0) {
            // (an EXL3 head: its planar Q8_0 decode, g_x3_hq8, goes over the same way - GPU 0's copy then freed)
            const int8_t* hq8 = M.out_w.q8 ? M.out_w.q8 : g_x3_hq8;
            const uint16_t* hq8d = M.out_w.q8 ? M.out_w.q8d : g_x3_hq8d;
            if (!g_two.want || dg != g_two.dev || draft_head || !hq8 || dual())   // (GPU 1: pf1_peer's link)
                std::printf("NOTE maya-ik2: IK2_DRAFT_GPU=%d is for the two-GPU split with the head as Q8: the drafter stays on GPU 0 "
                            "(gpus %d, split %d on GPU %d, head f16 %d, head q8 %d, ep/tp %d)\n", dg, n_gpu, (int) g_two.want, g_two.dev,
                            draft_head != nullptr, hq8 != nullptr, (int) dual());
            else {
                DraftRemote& R = g_drem;
                R.dev = dg, R.C = c.C, R.ld = g_taps_ld, R.ntap = g_final_tap + 1;
                CU(cudaEventCreateWithFlags(&R.ev_src, cudaEventDisableTiming));
                // (pinned with GPU 0 current: its stream does the copy down, the drafter's the copy up)
                CU(cudaHostAlloc((void**) &R.host, (size_t) R.ntap * R.ld * R.C * sizeof(float), cudaHostAllocPortable));
                CU(cudaHostAlloc((void**) &R.host_anchor, (size_t) R.C * sizeof(float), cudaHostAllocPortable));
                DevScope on(dg);
                CU(cudaStreamCreate(&R.s));
                CB(cublasCreate(&R.blas));
                CB(cublasSetStream(R.blas, R.s));
                CB(cublasSetMathMode(R.blas, CUBLAS_DEFAULT_MATH));
                CU(cudaEventCreateWithFlags(&R.ev_cp, cudaEventDisableTiming));
                R.taps = dalloc<float>((size_t) R.ntap * R.ld * R.C);
                R.anchor = dalloc<float>((size_t) R.C);
                const size_t qb = (size_t) c.n_rows * c.C, db = (size_t) c.n_rows * (c.C / 32) * sizeof(uint16_t);
                R.q8 = dalloc<int8_t>(qb);
                R.q8d = dalloc<uint16_t>(db / sizeof(uint16_t));
                CU(cudaMemcpyPeer(R.q8, dg, hq8, 0, qb));
                CU(cudaMemcpyPeer(R.q8d, dg, hq8d, 0, db));
            }
            if (g_drem.dev >= 0 && !M.out_w.q8 && g_x3_hq8) {   // (only the drafter read it: GPU 0's room back)
                CU(cudaFree(g_x3_hq8));
                CU(cudaFree(g_x3_hq8d));
                g_x3_hq8 = nullptr, g_x3_hq8d = nullptr;
            }
        }
        bool blas_refused = false;
        for (int kv8 = kv_want == "fp8" || (off_dr && g_draft_kv8 == 1) ? 1 : 0;
             kv8 <= (kv_want == "f16" || (off_dr && g_draft_kv8 == 0) ? 0 : 1) && !drafter; ++kv8) {
            ik2::draft::Drafter* dr = nullptr;
            try {
                if (g_drem.dev >= 0) {
                    DevScope on(g_drem.dev);
                    dr = ik2::draft::load(draft_path, c.C, ctx, g_drem.blas, g_drem.s, kv8 != 0);
                    ik2::draft::fold_q8(dr, g_drem.q8, g_drem.q8d, c.n_rows);
                    ik2::draft::set_head_q8(dr, g_drem.q8, g_drem.q8d);
                    CU(cudaStreamSynchronize(g_drem.s));
                } else {
                dr = ik2::draft::load(draft_path, c.C, ctx, g_blas, g_s, kv8 != 0);
                if (draft_head) {
                {
                    // (IK2_DRAFT_VOCAB=FILE: int32 token ids, the most frequent first - the drafts among the first
                    //  IK2_DRAFT_VOCAB_N of them, 32768; the drafter's step then reads that many rows of the head.
                    //  Inkling-2-Mini's list, data/draft-vocab-ik2mini.bin, maya.py sets: on a 3090 with DSpark code
                    //  223 -> 232 tok/s, prose 135 -> 140 with the context's rows below; the same tokens)
                    if (const char* vf = getenv("IK2_DRAFT_VOCAB"); vf && *vf) {
                        std::vector<int> ids;
                        if (FILE* f = std::fopen(vf, "rb")) {
                            int32_t v;
                            std::vector<char> seen((size_t) c.n_vocab, 0);
                            while (std::fread(&v, 4, 1, f) == 1)
                                if (v >= 0 && v < c.n_vocab && !seen[v]) seen[v] = 1, ids.push_back(v);
                            std::fclose(f);
                        }
                        const int want = getenv("IK2_DRAFT_VOCAB_N") ? std::atoi(getenv("IK2_DRAFT_VOCAB_N")) : 32768;
                        const int n = std::min({(int) ids.size(), want, 65504}) / 32 * 32;
                        if (n >= 1024) ik2::draft::set_vocab(dr, ids.data(), n);
                        std::printf("drafter: a draft vocabulary of %d tokens (%d in %s)\n", n >= 1024 ? n : 0,
                                    (int) ids.size(), vf);
                    }
                    ik2::draft::fold(dr, draft_head, c.n_rows);
                }
                } else {
                    const int8_t* hq = M.out_w.q8 ? M.out_w.q8 : g_x3_hq8;   // (an EXL3 head: its Q8_0 decode)
                    const uint16_t* hd = M.out_w.q8 ? M.out_w.q8d : g_x3_hq8d;
                    // (IK2_DRAFT_VOCAB on a planar Q8_0 head too: the drafts among its first tokens, as the FP16 head's)
                    if (const char* vf = getenv("IK2_DRAFT_VOCAB"); vf && *vf) {
                        std::vector<int> ids;
                        if (FILE* f = std::fopen(vf, "rb")) {
                            int32_t v;
                            std::vector<char> seen((size_t) c.n_vocab, 0);
                            while (std::fread(&v, 4, 1, f) == 1)
                                if (v >= 0 && v < c.n_vocab && !seen[v]) seen[v] = 1, ids.push_back(v);
                            std::fclose(f);
                        }
                        const int want = getenv("IK2_DRAFT_VOCAB_N") ? std::atoi(getenv("IK2_DRAFT_VOCAB_N")) : 32768;
                        // (IK2_DRAFT_VOCAB_DYN rows more, 4096: the context's tokens outside the list, note_tokens)
                        const int dyn = std::max(0, getenv("IK2_DRAFT_VOCAB_DYN") ? std::atoi(getenv("IK2_DRAFT_VOCAB_DYN")) : 4096) / 32 * 32;
                        const int n = std::min({(int) ids.size(), want, 65504 - dyn}) / 32 * 32;
                        if (n >= 1024) ik2::draft::set_vocab(dr, ids.data(), n);
                        if (n >= 1024 && dyn > 0) ik2::draft::set_vocab_dyn(dr, dyn);
                        std::printf("drafter: a draft vocabulary of %d tokens (%d in %s)%s\n", n >= 1024 ? n : 0,
                                    (int) ids.size(), vf, n >= 1024 && dyn > 0 ? (" and " + std::to_string(dyn) +
                                    " rows for the context's other tokens").c_str() : "");
                    }
                    ik2::draft::fold_q8(dr, hq, hd, c.n_rows);
                    if (ik2::draft::vocab_dyn(dr) > 0) g_dr_note = dr;
                    ik2::draft::set_head_q8(dr, hq, hd);
                }
                }
            } catch (const std::exception& e) {
                // (a BLAS call refused - #1514: a ROCm build whose BLAS could not load its kernel for the GPU - leaves
                //  the GPU as it was: the model then runs without drafting, the same answers, said in one line)
                if (!std::strstr(e.what(), ": cuBLAS ")) die(e.what());
                if (g_dr_note == dr) g_dr_note = nullptr;
                if (dr) ik2::draft::destroy(dr);
                (void) cudaGetLastError();
                std::printf("NOTE maya-ik2: the drafter left out: %s - the GPU's BLAS library refused it; the answers "
                            "are the same, without drafting's speed\n", e.what());
                blas_refused = true;
                break;
            }
            g_taps = dalloc<float>((size_t) (g_final_tap + 1) * g_taps_ld * c.C);
            CU(cudaStreamSynchronize(g_s));
            size_t fr_now = 0, tot_now = 0;
            CU(mem_info(&fr_now, &tot_now));
            if (off_dr ? fr_now >= off_keep : (!g_fast_want || fr_now >= keep)) {
                drafter = dr;
                break;
            }
            short_b = (off_dr ? off_keep : keep) - fr_now;
            if (g_dr_note == dr) g_dr_note = nullptr;
            ik2::draft::destroy(dr);
            CU(cudaFree(g_taps));
            g_taps = nullptr;
        }
        if (drafter) {
            std::printf("drafter: %s, %s matrices, its context rows %s%s, %.2f GiB of VRAM, %.1f s\n",
                        draft_path.c_str(), ik2::draft::matrices_q8(drafter) ? "Q8_0" : "BF16",
                        ik2::draft::context_fp8(drafter) ? "FP8" : "FP16",
                        ik2::draft::context_fp8(drafter) && kv_want == "auto" ? (off_dr ? " (the plan's)" : " (FP16's do not fit beside every expert)")
                                                                               : "",
                        ik2::draft::bytes(drafter) / 1073741824.0, now() - t0);
            if (g_drem.dev >= 0)
                std::printf("drafter: on GPU %d (IK2_DRAFT_GPU): its VRAM is that GPU's, GPU 0's expert tier keeps the room\n", g_drem.dev);
        } else {
            if (blas_refused)
                ;   // (said above)
            else if (off_dr)
                std::printf("NOTE maya-ik2: the drafter left out: beside it the experts' tier would have no room (%.2f "
                            "GiB short) - a smaller --max-context leaves it room\n", short_b / 1073741824.0);
            else
                std::printf("NOTE maya-ik2: the drafter left out: beside it the cache would not hold every expert (%.2f "
                            "GiB short%s) - a smaller --max-context leaves it room\n", short_b / 1073741824.0,
                            kv_want == "f16" ? " with FP16 context rows" : "");
            draft_path.clear();
#ifdef IK2_EXL3
            if (g_x3_hq8 && !M.out_w.q8) {   // (an EXL3 head's planar Q8_0 copy: only the drafter read it)
                CU(cudaFree(g_x3_hq8));
                CU(cudaFree(g_x3_hq8d));
                g_x3_hq8 = nullptr, g_x3_hq8d = nullptr;
            }
#endif
            if (off_dr && !g_lookup) {   // (no window then: its staging back to the tier)
                for (auto& st : g_offs.wstage) cudaFree(st.data), cudaFree(st.tag), cudaFree(st.used), cudaFree(st.hand);
                g_offs.wstage.clear();
                g_off_draft = false;
            }
        }
        std::fflush(stdout);
    }
    mem_log("before the tier");
    CU(mem_info(&fr, &tot));
    // (what is left free: 2 GiB beside a cache that streams experts in and out; a quarter of one when every expert
    //  stays in VRAM - nothing more is allocated but a token's graph; the offload path: IK2_ROOM_MB, 1 GiB)
#ifdef MAYA_USE_SYCL
    // (Intel: the offload path only; a quarter of a GiB stays free - a 2 K prompt and 200 tokens ran the same
    //  with none left on a 12 GB card.  IK2_ROOM_MB as elsewhere.)
    const size_t room = (size_t) (getenv("IK2_ROOM_MB") ? std::atof(getenv("IK2_ROOM_MB")) : 256.0) << 20;
#else
    const size_t room = g_fast_want ? (size_t) 256 << 20
                      : g_off_want ? (size_t) (getenv("IK2_ROOM_MB") ? std::atof(getenv("IK2_ROOM_MB")) : 1024.0) << 20
                                   : (size_t) 2 << 30;
#endif
    const size_t budget = std::min((size_t) (cache_gb * 1073741824.0), fr > room ? fr - room : (size_t) 0);
    EC.tp = g_tp ? d : -1;
    EC.tier_only = g_off_want && d == 0 && !(getenv("IK2_TIER_MIN") && std::atoi(getenv("IK2_TIER_MIN")));
    // Windows with an NVIDIA card (#1378): the experts this tier leaves in RAM are pinned for the GPU, and Windows locks
    // only part of the RAM - where they pass the process's pinning budget left (the #1366 figures, read, no pin tried)
    // the pinning will be refused and the load goes on on the cache path, which needs a layer's every expert in each
    // pool at once.  The tier sized by picks alone left pools under that (2 of 4 on a 72 GB card, all on a 24 GB one)
    // and the start ended there.  So the pools are planned with the cache path's least from the start, said in one
    // line; the pinning then holds itself to the budget (below the warm: no pin that would be refused is tried).  No
    // budget read, the experts under it, or a tier too small for one pool of a layer's experts: the plan as before.
    // IK2_TIER_CACHE_MIN=0: as before
    if (EC.tier_only && pin_later && !(getenv("IK2_TIER_CACHE_MIN") && !std::atoi(getenv("IK2_TIER_CACHE_MIN")))) {
        size_t all_b = 0, one_b = 0;   // (every expert's bytes; a layer's experts in the largest slots)
        for (int l = 0; l < c.n_layer; ++l) {
            all_b += (size_t) c.E * M.L[l].slot_bytes;
            one_b = std::max(one_b, (size_t) c.E * ((M.L[l].slot_bytes + 255) / 256 * 256));
        }
        const size_t need = all_b > budget ? all_b - budget : 0;
        uint64_t left = 0;
        // (the pinning below holds itself to the budget less IK2_PIN_ROOM_MB; a quarter of a GiB more here for what
        //  the tier's whole slots and the runs' end pages add to the experts left in RAM)
        if (need > 0 && one_b <= budget && pin_budget_left(left) &&
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
            // (Windows with an NVIDIA card: the margin kept under the budget too - the pinning below, winpin)
            maya::core::winpin::experts_cap(left, pin_budget_room()) < need + ((size_t) 256 << 20)) {
#else
            left < need + pin_budget_room() + ((size_t) 256 << 20)) {
#endif
            EC.cache_min = true;
            std::printf("NOTE maya-ik2: the %.1f GiB of experts the VRAM tier does not hold pass what Windows lets this "
                        "engine pin (%.1f GiB left) - the tier is planned for the cache path, which reads the ones "
                        "over that from the model files (slower than the offload path; IK2_TIER_CACHE_MIN=0: the plan "
                        "as before)\n",
                        need / 1073741824.0, left / 1073741824.0);
            std::fflush(stdout);
        }
    }
    // (IK2_TIER_CACHE_MIN=2: that plan on any system, no budget known - tests, with IK2_PIN_CAP_GB for a refusal)
    if (const char* cm = getenv("IK2_TIER_CACHE_MIN"); cm && std::atoi(cm) == 2 && EC.tier_only && pin_later)
        EC.cache_min = true;
    std::vector<double> off_value;   // (the offload path: the profile's picks an expert, the tier's pools sized by them)
    if (g_off_want && d == 0)
        if (const char* wf = getenv("IK2_WARM"); wf && *wf)
            if (FILE* in = std::fopen(wf, "rb")) {
                int32_t hdr[2] = {0, 0};
                std::vector<uint64_t> cnt((size_t) c.n_layer * c.E);
                if (std::fread(hdr, 4, 2, in) == 2 && hdr[0] == c.n_layer && hdr[1] == c.E &&
                    std::fread(cnt.data(), 8, cnt.size(), in) == cnt.size())
                    off_value.assign(cnt.begin(), cnt.end());
                std::fclose(in);
            }
    // The tier's order (ik2_tier.hpp; owner, v1.1.83): on a looped model's offload path where the decode will be lane
    // parity, whole layers by visits a byte (the looped layers first), inside a layer by picks - fewer layer visits a
    // token then wait for an expert from RAM; elsewhere picks a byte, v1.1.82's order (mode A: until it is measured
    // per PC).  IK2_TIER_ORDER=layers / picks: either one (tests).  The decode mode is chosen as v1.1.82 chose it:
    // from the share of the profile's picks v1.1.82's tier holds (worked out here, or after the warm below).
    std::vector<int> tier_order, tier_rank;
    bool tier_guess = false;   // (lane parity assumed: no calibration of this PC kept yet - its first start)
    int mode_pred = -1;        // (the decode mode the load below will choose: 0 mode A, 1 lane parity, -1 not worked out)
    auto picks_share = [&]() {   // (v1.1.82's tier - the pools sized by picks a byte, each the most picked - its share)
        ExpertCache T;
        T.tp = EC.tp, T.tier_only = EC.tier_only, T.cache_min = EC.cache_min;
        T.init(M.L, dual() ? -1 : d, c.n_layer, c.E, budget, &off_value, nullptr, false);
        std::vector<char> held((size_t) c.n_layer * c.E, 0);
        for (size_t p = 0; p < T.pools.size(); ++p) {
            std::vector<int> idx;
            for (int l = 0; l < c.n_layer; ++l)
                if (T.layer_pool[l] == (int) p)
                    for (int e = 0; e < c.E; ++e)
                        if (!g_ep || ep_owner(l, e) == d) idx.push_back(l * c.E + e);
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return off_value[a] > off_value[b]; });
            for (int i = 0; i < std::min((int) idx.size(), T.pools[p].n_active); ++i) held[(size_t) idx[i]] = 1;
        }
        double hit = 0, all = 0;   // (summed as the decode mode's estimate sums them)
        for (int i = 0; i < c.n_layer * c.E; ++i) all += off_value[(size_t) i], hit += held[(size_t) i] ? off_value[(size_t) i] : 0.0;
        return all > 0 ? hit / all : 0.0;
    };
    if (g_off_want && d == 0 && !off_value.empty()) {
        // (the decode mode the load below will choose - its own rules - worked out under a forced order too: the
        //  recent experts follow the mode, not the order)
        const int forced = ik2::tier::forced_order(getenv("IK2_TIER_ORDER"));
        int want = 0;
        {
            const char* le = getenv("IK2_LANE");
#ifdef MAYA_GPU_PORTABLE
            const char* lane_def = "0";
#else
            const char* lane_def = "auto";
#endif
            const bool meas = g_off_measure && g_off_draft && !g_two.want && !g_kv_streaming;
            const bool lane_asked = le && *le && std::string(le) != "0";
            const std::string lw = (g_two.want && !split_lane_ok()) || (g_kv_streaming && !lane_asked) || (g_off_draft && !meas) ? "0"
                                   : le && *le ? le : lane_def;
            want = 0;
            if (c.n_pass > 1 && lw != "0" && lane_formats(M)) {
                k::LaneCost cal{};
                int th = 0;
                const int thr = getenv("IK2_LANE_THREADS") ? std::atoi(getenv("IK2_LANE_THREADS")) : -1;
                if (lw != "auto") want = 1;
                else if (lane_calib_read(lane_calib_path(), lane_calib_key(M, thr), cal, th)) {
                    g_tier_h_picks = picks_share();
#if !defined(MAYA_GPU_PORTABLE) && !defined(_WIN32)
                    // (where the recent experts switch on by themselves - the rule below: the misses they and the
                    //  lent rows leave)
                    const char* re = getenv("IK2_RECENT");
                    const char* ke = getenv("IK2_KEEP_EST");
                    if (!g_two.want && !dual() && !g_kv_streaming && !g_off_draft && !g_off_measure && !(re && *re) &&
                        !(ke && *ke && !std::atoi(ke))) {
                        g_keep_key = lane_calib_key(M, thr);
                        g_keep_f = kKeepPrior;
                        keep_read(g_keep_key, g_keep_f);
                    }
#endif
                    want = g_two.want ? split_order_lane(M, budget, cal, off_value)
                                      : ik2::tier::lane_estimate(g_tier_h_picks, c.K, cal.lat, cal.cpu[0], cal.fetch[0],
                                                                 cal.gpu[0], g_keep_f).lane;
                } else
                    want = 1, tier_guess = forced < 0;
            }
            mode_pred = want;
            if (forced >= 0) want = forced;
#ifdef MAYA_USE_SYCL
            // (Intel: the GPU fetches every miss itself - a looped layer whole in VRAM saves its three visits' copies;
            //  B580, 12 GB: decode 1.2x the picks order's, the same tokens.  Past the looped layers the room goes to
            //  the other layers' most picked experts, not to those layers whole: the looped order.)
            if (forced < 0 && c.n_pass > 1) want = 2;
#endif
        }
        if (want >= 1) {
            std::vector<int> visits(c.n_layer, 0);
            for (const auto& Vi : M.V) ++visits[Vi.l];
            std::vector<size_t> sb(c.n_layer);
            for (int l = 0; l < c.n_layer; ++l) sb[l] = M.L[l].slot_bytes;
            tier_order = want == 2 ? ik2::tier::looped_order(visits, sb, off_value, c.E)
                                   : ik2::tier::layer_order(visits, sb, off_value, c.E);
            tier_rank = ik2::tier::ranks(tier_order);
            if (g_tier_h_picks < 0) g_tier_h_picks = picks_share();
        }
        g_tier_rank = tier_rank;
    }
    // The recent experts (one GPU, the bus-fetch decode mode - mode A): a part of the tier's room goes to staging
    // slots that keep the last tokens' fetched experts - a token picks many of the experts the tokens before it
    // picked, and the tier's order is the profile's, not the answer's.  A prompt reads a kept expert in place, as it
    // reads the tier's, so it copies as many experts as before; the kept slots start as the tier's next experts, so
    // the card holds what it held.  The same answers: an expert's bytes are the same wherever they sit.
    // How many: IK2_RECENT_PCT percent (25) of the room, at most the bytes of the experts the room does not hold -
    // nothing where every expert is in VRAM - dealt over the slot sizes by the layer visits a token makes with each.
    // The cost: the tokens replace kept experts a prompt then copies again, once a prompt - 1 to 2% of a 2K / 8K
    // prompt's time on a 10 / 8 GB card against +25 to +45% decode.  For mode A, where it is on by itself (below);
    // not for lane parity (a smaller tier costs it more than the kept experts give back), never on a split, with KV
    // streaming or with drafting on this path.  IK2_RECENT=0: off, =1: on wherever it can run, =N (2 or more): N
    // staging slots in all (tests).
    size_t tier_budget = budget;
    if (g_off_want && d == 0 && !g_offs.stage.empty() && !g_two.want && !dual() && !g_kv_streaming && !g_off_draft &&
        !g_off_measure && !M.V.empty()) {
        const char* re = getenv("IK2_RECENT");
        const int rv = re && *re ? std::atoi(re) : -1;
        // (unset: on where the load will decode in mode A - a looped model with its profile, the mode worked out above
        //  from this PC's kept calibration as the load works it out; a first start without one assumes lane parity,
        //  so the experts are kept from the second start on.  NVIDIA, Linux and Windows; AMD's prompt path took only
        //  the ring's size - there by IK2_RECENT=1 until it is measured.  Windows pins the kept experts' RAM too and
        //  locks only part of the RAM for the GPU (#1378), so there only where that fits - the check below)
        bool on = rv >= 1;
#if !defined(MAYA_GPU_PORTABLE)   // (NVIDIA; AMD and Intel by IK2_RECENT=1)
        if (rv < 0 && c.n_pass > 1 && !off_value.empty() && mode_pred == 0) on = true;
#endif
        if (on) {
            const size_t n_pool = g_offs.stage.size();
            std::vector<long long> vis(n_pool, 0), have(n_pool, 0);
            for (const auto& Vi : M.V) ++vis[(size_t) g_offs.pool[Vi.l]];
            size_t all_b = 0;
            long long vis_b = 0;
            for (int l = 0; l < c.n_layer; ++l) all_b += (size_t) c.E * M.L[l].slot_bytes, have[(size_t) g_offs.pool[l]] += c.E;
            for (size_t pi = 0; pi < n_pool; ++pi) vis_b += vis[pi] * (long long) g_offs.stage[pi].sb;
            const double pct = getenv("IK2_RECENT_PCT") ? std::min(90.0, std::max(0.0, std::atof(getenv("IK2_RECENT_PCT")))) : 25.0;
            const size_t keep_b = all_b > budget ? std::min((size_t) (budget * (pct / 100.0)), all_b - budget) : 0;
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
            // (Windows, on by themselves - never run on a Windows PC of ours, so only where nothing new can go wrong:
            //  the experts they leave in RAM fit Windows' pinning budget and the free RAM (win_keep_fits), and the
            //  smaller tier is not the first to fall under what the cache path needs, should the pinning be refused
            //  after all.  Else off for this run, in one line, and the load is the release's.  IK2_RECENT=1: no check)
            if (rv < 0 && keep_b > 0) {
                std::string why;
                bool fits = !pin_later || win_keep_fits(all_b - budget + keep_b, why);
                if (fits && !EC.tier_only) fits = false, why = "IK2_TIER_MIN is set";
                if (fits) {
                    auto least = [&](size_t b) {   // (every pool at least a layer's experts: the cache path's need)
                        ExpertCache T;
                        T.tp = EC.tp, T.tier_only = true;
                        T.init(M.L, d, c.n_layer, c.E, b, off_value.empty() ? nullptr : &off_value,
                               tier_order.empty() ? nullptr : &tier_order, false);
                        for (const auto& P : T.pools)
                            if (P.n_slots < std::min(c.E, P.n_layers * c.E)) return false;
                        return true;
                    };
                    if (least(budget) && !least(budget - keep_b))
                        fits = false, why = "the smaller VRAM tier would leave the engine no other way to run should "
                                            "Windows refuse to pin the experts";
                }
                if (!fits) {
                    vis_b = 0;   // (none dealt below: nothing is kept, the tier has its whole room)
                    std::printf("recent experts: off for this run - %s (the load goes on as without them; "
                                "IK2_RECENT=1: on without this check)\n", why.c_str());
                    std::fflush(stdout);
                }
            }
#endif
            size_t took = 0;
            int n_keep = 0;
            g_offs.keep_tag.assign(n_pool, {});
            for (size_t pi = 0; pi < n_pool && vis_b > 0; ++pi) {
                k::OffStage& st = g_offs.stage[pi];
                long long nk = rv >= 2 ? (long long) rv * vis[pi] / (long long) M.V.size() - st.n
                                       : (long long) keep_b * vis[pi] / vis_b;
                nk = std::min(nk, have[pi]);
                if (nk <= 0 || took + (size_t) nk * st.sb > budget / 10 * 9) continue;
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
                // (Windows, never run on a PC of ours: the larger staging made before the old one is let go - the
                //  tier is not allocated yet, the room is there.  Refused: this pool stays as it was, no more are
                //  dealt, one line, the load goes on)
                const int n = st.n + (int) nk;
                void *nd = nullptr, *nt = nullptr, *nu = nullptr;
                if (cudaMalloc(&nd, (size_t) n * st.sb) != cudaSuccess || cudaMalloc(&nt, (size_t) n * 4) != cudaSuccess ||
                    cudaMalloc(&nu, (size_t) n * 4) != cudaSuccess) {
                    cudaGetLastError();
                    if (nd) cudaFree(nd);
                    if (nt) cudaFree(nt);
                    if (nu) cudaFree(nu);
                    std::printf("recent experts: the card refused the larger staging - %s for this run; the load goes "
                                "on\n", n_keep ? "fewer are kept" : "off");
                    break;
                }
                cudaFree(st.data), cudaFree(st.tag), cudaFree(st.used);
                st.data = (uint8_t*) nd, st.tag = (int*) nt, st.used = (uint32_t*) nu;
#else
                cudaFree(st.data), cudaFree(st.tag), cudaFree(st.used);
                const int n = st.n + (int) nk;
                st.data = dalloc<uint8_t>((size_t) n * st.sb);
                st.tag = dalloc<int>(n);
                st.used = dalloc<uint32_t>(n);
#endif
                CU(cudaMemsetAsync(st.tag, 0xff, (size_t) n * 4, g_s));
                CU(cudaMemsetAsync(st.used, 0, (size_t) n * 4, g_s));
                for (int i = st.n; i < n; ++i) {
                    cudaEvent_t a, b;
                    CU(cudaEventCreateWithFlags(&a, cudaEventDisableTiming));
                    CU(cudaEventCreateWithFlags(&b, cudaEventDisableTiming));
                    g_offs.ring_free[pi].push_back(a), g_offs.ring_full[pi].push_back(b);
                }
                st.n = n;
                g_offs.keep_tag[pi].assign((size_t) nk, -1);
                took += (size_t) nk * st.sb, n_keep += (int) nk;
            }
            if (n_keep) {
                g_offs.keep = true;
                g_offs.vis.assign((size_t) c.n_layer, 0);
                for (const auto& Vi : M.V) ++g_offs.vis[(size_t) Vi.l];
                g_offs.keep_low.assign(n_pool, {}), g_offs.keep_low_at.assign(n_pool, 0);
                g_offs.keep_loc.assign((size_t) c.n_layer * c.E, -1);
                tier_budget = budget - took;
            }
        }
    }
    EC.init(M.L, dual() ? -1 : d, c.n_layer, c.E, tier_budget, off_value.empty() ? nullptr : &off_value,
            tier_order.empty() ? nullptr : &tier_order);
    if (g_off_want && d == 0) g_lend.value = off_value;
    std::printf("expert cache, GPU %d: %d slots across %zu pools (%.1f GiB); load %.1f s in all\n", d, EC.total_slots(),
                EC.pools.size(), EC.total_bytes() / 1073741824.0, now() - t_start);
    for (size_t p = 0; p < EC.pools.size(); ++p)
        std::printf("  pool %zu: %d slots of %.1f MiB (%.1f GiB, %d layers)\n", p, EC.pools[p].n_slots,
                    EC.pools[p].slot_bytes / 1048576.0,
                    (double) EC.pools[p].n_slots * EC.pools[p].slot_bytes / 1073741824.0, EC.pools[p].n_layers);
    const char* wf = getenv("IK2_WARM");
    if ((wf && *wf) || g_ep) {   // the cache filled with the most picked experts (IK2_POP_OUT's file or all owned for EP)
        FILE* in = (wf && *wf) ? std::fopen(wf, "rb") : nullptr;
        int32_t hdr[2] = {0, 0};
        std::vector<uint64_t> cnt;
        if (in && std::fread(hdr, 4, 2, in) == 2 && hdr[0] == c.n_layer && hdr[1] == c.E) {
            cnt.resize((size_t) c.n_layer * c.E);
            if (std::fread(cnt.data(), 8, cnt.size(), in) != cnt.size()) cnt.clear();
        }
        if (in) std::fclose(in);
        if (cnt.empty() && g_ep) cnt.assign((size_t) c.n_layer * c.E, 1);
        if (cnt.empty()) {
            std::printf("warm: the cache starts empty\n");
        } else {
            const double tw = now();
            const uint64_t m0 = EC.misses, b0 = EC.bytes_up;
            int n = 0;
            for (size_t p = 0; p < EC.pools.size(); ++p) {
                std::vector<int> idx;
                for (int l = 0; l < c.n_layer; ++l)
                    if (EC.layer_pool[l] == (int) p)
                        for (int e = 0; e < c.E; ++e)
                            if (!g_ep || ep_owner(l, e) == d) idx.push_back(l * c.E + e);
                // the most picked first; the chosen ones then go in least picked first, so that the evictions that
                // start from the oldest take the least picked
                // (the tier's whole-layer order, where it was filled so: the first in it, as the pools were sized)
                if (!tier_rank.empty())
                    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return tier_rank[a] < tier_rank[b]; });
                else
                    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
                const int k = std::min((int) idx.size(), EC.pools[p].n_active);
                for (int i = k - 1; i >= 0; --i) {
                    const int l = idx[i] / c.E, e = idx[i] % c.E;
                    EC.get(M.L[l], l, e, EC.tick, g_cs, nullptr, true, true);
                    ++n;
                }
            }
            CU(cudaStreamSynchronize(g_cs));
            ++EC.tick;   // (taken in the tick the first prefetch uses, they would all count as in use: none evictable)
            // the profile also seeds the prefetch's picture of which experts a pass uses (W.use, as 100k picks a
            // layer): without it the first long-enough request prefetches all 18k experts
            W.use.assign((size_t) c.n_layer * c.E, 0), W.use_tot.assign(c.n_layer, 0);
            for (int l = 0; l < c.n_layer; ++l) {
                long double sum = 0;
                for (int e = 0; e < c.E; ++e) sum += cnt[(size_t) l * c.E + e];
                if (sum <= 0) continue;
                for (int e = 0; e < c.E; ++e) {
                    W.use[(size_t) l * c.E + e] = (uint64_t) (100000.0L * cnt[(size_t) l * c.E + e] / sum + 0.5L);
                    W.use_tot[l] += W.use[(size_t) l * c.E + e];
                }
            }
            std::printf("warm: %d experts (%.1f GiB) copied in %.1f s\n", n, (EC.bytes_up - b0) / 1073741824.0,
                        now() - tw);
            EC.misses = m0, EC.bytes_up = b0;
        }
    }
    bool off_cache = false;   // (the experts the tier does not hold not all pinned: the cache path instead, below)
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
    bool two_early_done = false;   // (the split made before the pinning, below)
#endif
    if (g_off_want && d == 0) {   // the offload path: the tier is what the cache holds (warmed above), tables a layer
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
        // Windows with an NVIDIA card, --gpus 2 and more (#1320, #1381): the experts GPU 0's tier does not hold are
        // pinned in RAM before the split gives the other GPUs theirs, and Windows locks only part of the RAM for the
        // GPU (#1378) - a PC whose cards hold the whole model between them stopped at the pinning, and since v1.1.89
        // goes on on the cache path with GPU 0 alone.  Where the pinning is known to fail - the experts to pin pass the
        // pinning budget left (the read #1378's tier plan above makes) or the RAM / commit free now - the split is made
        // first: the experts the other GPUs take are marked as the tier's are (no copy in RAM, copied to their GPU from
        // the files' mapping), and only what no GPU holds is read and pinned.  A model with looped layers only (Inkling
        // 2 Mini, the one this ran on; its prompts run on GPU 0 and read the other GPUs' experts from the files).
        // Everywhere else, and where the pinning fits: the load as before, the split after the pinning.
        // IK2_SPLIT_EARLY=1: always (tests, or a PC whose pinning is refused under the budget); =0: never
        if (pin_later && g_two.want && c.n_pass > 1) {
            size_t need = 0;   // (the experts GPU 0's tier does not hold)
            for (int l = 0; l < c.n_layer; ++l)
                for (int e = 0; e < c.E; ++e) need += EC.loc[(size_t) l * c.E + e] >= 0 ? 0 : M.L[l].slot_bytes;
            const char* se = getenv("IK2_SPLIT_EARLY");
            bool early = se && *se && std::atoi(se) != 0;
            double left_gb = -1, free_gb = -1;   // (-1: not read)
            if (!(se && *se)) {
                // (the same rule as the pinning's below: the budget left less its margin and IK2_PIN_ROOM_MB, a quarter
                //  of a GiB for the runs' end pages - where that pinning would leave experts out, the split comes first)
                if (uint64_t left = 0; pin_budget_left(left)) {
                    left_gb = left / 1073741824.0;
                    early = maya::core::winpin::experts_cap(left, pin_budget_room()) < need + ((size_t) 256 << 20);
                }
                MEMORYSTATUSEX ms{};
                ms.dwLength = sizeof ms;
                if (GlobalMemoryStatusEx(&ms)) {
                    const uint64_t fr_ram = std::min<uint64_t>(ms.ullAvailPhys, ms.ullAvailPageFile);
                    free_gb = fr_ram / 1073741824.0;
                    early = early || fr_ram < need;
                }
            }
            if (early && need > 0) {
                std::printf("the split: made before the pinning - the %.1f GiB of experts GPU 0's tier does not hold %s "
                            "(pinning budget left %.1f GiB, RAM free %.1f GiB; IK2_SPLIT_EARLY=0: pinned first, as "
                            "before)\n", need / 1073741824.0,
                            se && *se ? "by IK2_SPLIT_EARLY" : "would not all be pinned by Windows", left_gb, free_gb);
                std::fflush(stdout);
                for (int l = 0; l < c.n_layer; ++l) {   // (the split's tables read these: made here, not below)
                    Layer& Ly = M.L[l];
                    Ly.tab_blob = dalloc<const uint8_t*>(c.E);
                    for (int r = 0; r < 3; ++r)
                        if (!Ly.scale[r].empty()) Ly.tab_sc[r] = dev_f32(Ly.scale[r]);
                }
                g_split_early = true;   // (mode A: split_lane_ok)
                pfx_reserve(M, g_dev[0].W.T_sup);   // (prompts on every GPU: their scratch before the split's room)
                // (no GPU beside GPU 0 took an expert: one GPU, its decode mode chosen as before)
                if (!two_setup(M, EC, off_value)) g_split_early = false;
                two_early_done = true;
            }
        }
#endif
        if (pin_later) {   // the experts the tier does not hold: read into their blocks, then pinned a run at a time
            const double tp0 = now();
            for (int l = 0; l < c.n_layer; ++l)
                for (int e = 0; e < c.E; ++e) M.L[l].nopin[e] = EC.loc[(size_t) l * c.E + e] >= 0;
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
            if (two_early_done && g_two.on) {   // (the experts neither GPU 0's tier nor the other GPUs hold: the rest)
                for (int l = 0; l < c.n_layer; ++l)
                    for (int e = 0; e < c.E; ++e)
                        M.L[l].nopin[e] = (EC.loc[(size_t) l * c.E + e] >= 0) || (g_two.on && g_held[(size_t) l * c.E + e]);
                // (every expert has a home: GPU 0's tier, another GPU that is on, or the RAM pinned below.  One marked
                //  out of RAM without a GPU: a debug build stops here; a release build keeps it in RAM, one line)
                int lost = 0;
                for (int i = 0; i < c.n_layer * c.E; ++i) {
                    const int h = g_held.size() == (size_t) c.n_layer * c.E ? g_held[(size_t) i] : 0;
                    const bool gpu = EC.loc[(size_t) i] >= 0 || (h >= 1 && h <= g_n_peer && g_peer[h - 1].on);
                    if (M.L[(size_t) i / c.E].nopin[(size_t) i % c.E] && !gpu)
                        M.L[(size_t) i / c.E].nopin[(size_t) i % c.E] = 0, ++lost;
                }
                if (lost) {
#ifndef NDEBUG
                    die("the split: " + std::to_string(lost) + " experts marked out of RAM are on no GPU (the early "
                        "split's marks)");
#else
                    std::printf("NOTE maya-ik2: the split: %d experts were marked out of RAM without a GPU that holds "
                                "them - kept in RAM (please report this line)\n", lost);
                    std::fflush(stdout);
#endif
                }
            }
#endif
            g_split_unpin = split_unpin_plan(M, off_value);   // (the split's share out of RAM where it does not fit)
            // The experts over the system's pinning budget get no copy in RAM (#1378): no pin that the system would
            // refuse is tried - after one Windows refused, the card refused every allocation of the load - and
            // nothing is read into RAM that could not be pinned.  They are marked as the tier's are (nopin: copied in
            // from where the files are mapped when they are picked), the most picked keep their pinned copies, and the
            // load goes on on the cache path below.  No budget known (Linux, AMD), or all of them under it: none.
            size_t file_b = 0;        // (their bytes)
            bool by_budget = false;   // (the pinning held to the budget: no refusal met)
            if (uint64_t left = 0; !(getenv("IK2_PIN_CAP_GB") && *getenv("IK2_PIN_CAP_GB")) && pin_budget_left(left)) {
#ifdef _WIN32
                const size_t pgb = 2 * 4096;   // (a run's first and last page, counted with every expert: never under)
#else
                const size_t pgb = 2 * (size_t) sysconf(_SC_PAGESIZE);
#endif
                size_t need = 0;
                std::vector<int> idx;
                for (int l = 0; l < c.n_layer; ++l)
                    for (int e = 0; e < c.E; ++e)
                        if (!M.L[l].nopin[e]) need += M.L[l].slot_bytes + pgb, idx.push_back(l * c.E + e);
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
                // (Windows with an NVIDIA card: never up to the whole budget left - Windows refused pins 0.1 to 0.6 GiB
                //  under it, and after one the card took no allocation (#1378, #1366).  max(1.5 GiB, 3%) of it stays
                //  unpinned beside IK2_PIN_ROOM_MB: winpin::experts_cap)
                const size_t room = pin_budget_room(), cap = (size_t) maya::core::winpin::experts_cap(left, room);
#else
                const size_t room = pin_budget_room(), cap = left > room ? (size_t) left - room : 0;
#endif
                if (need > cap) {
                    by_budget = true;
                    if (!off_value.empty())
                        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return off_value[a] > off_value[b]; });
                    size_t acc = 0;
                    for (int i : idx) {
                        Layer& Ly = M.L[i / c.E];
                        if (acc + Ly.slot_bytes + pgb <= cap) acc += Ly.slot_bytes + pgb;
                        else Ly.nopin[i % c.E] = 1, file_b += Ly.slot_bytes;
                    }
                }
            }
#ifndef _WIN32
            {   // (the RAM for them checked first: a PC short of it told so in one line, not ended by the system)
                size_t need = 0;
                for (int l = 0; l < c.n_layer; ++l)
                    for (int e = 0; e < c.E; ++e) need += M.L[l].nopin[e] ? 0 : M.L[l].slot_bytes;
                pin_ram_check(need, "the experts the GPUs do not hold need %.1f GiB of RAM",
                              g_two.want ? "more VRAM" : "a second GPU (--gpus 2, Linux), more VRAM");
            }
#endif
#ifdef _WIN32
            SYSTEM_INFO si{};
            GetSystemInfo(&si);
            const size_t pg = si.dwPageSize;
            g_offs.htab_h.assign((size_t) c.n_layer * c.E, nullptr);
#else
            const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
#endif
            auto runs_of = [&](int l, auto&& f) {   // f(e0, n): a run of the layer's experts not in the tier
                const auto& np = M.L[l].nopin;
                for (int e = 0; e < c.E;) {
                    int e1 = e;
                    while (e1 < c.E && !np[e1]) ++e1;
                    if (e1 > e) f(e, e1 - e);
                    e = e1 + 1;
                }
            };
            std::vector<std::atomic<int>> left(c.n_layer);
            for (auto& v : left) v.store(0);
            for (const auto& J : exp_jobs) ++left[J.l];
            std::atomic<int> next{0}, fails{0};
            std::atomic<size_t> pinned{0};
            std::mutex rm;
            auto run_span = [&](int l, int e0, int n) {   // (a run's pages: its own, the tier's experts between runs
                const uint8_t* blk = (const uint8_t*) pin.blocks[l].ptr;   //  are each far over a page)
                const size_t sb = M.L[l].slot_bytes;
                return std::make_pair(((uintptr_t) blk + (size_t) e0 * sb) & ~(uintptr_t) (pg - 1),
                                      ((uintptr_t) blk + (size_t) (e0 + n) * sb + pg - 1) & ~(uintptr_t) (pg - 1));
            };
#ifdef _WIN32
            // (Windows: the reserved blocks get RAM where the runs are - committed before any of their reads)
            for (int l = 0; l < c.n_layer; ++l)
                runs_of(l, [&](int e0, int n) {
                    const auto ab = run_span(l, e0, n);
                    if (!VirtualAlloc((void*) ab.first, ab.second - ab.first, MEM_COMMIT, PAGE_READWRITE))
                        die("the offload path: no RAM for the experts the VRAM tier does not hold (Windows' commit "
                            "limit: a larger page file, or IK2_PIN_ALL=1)");
                });
#else
            // (the CPU lane's NUMA placement, lane_numa_wanted: each expert's gate / up / down rows split over the
            //  nodes, part q's pages first touched on node q - before the reads and the pinning, which never moves a
            //  page; the lane's workers take a piece on its rows' node first.  Not where the load predicts the
            //  bus-fetch mode on one GPU: no lane reads the rows there (the split decides its mode later, by its timings))
            if (const int np = ik2::lane::numa_parts(); np > 1 && lane_numa_wanted(M) && (mode_pred != 0 || g_two.want)) {
                std::vector<ik2::lane::Span> sp;
                for (int l = 0; l < c.n_layer; ++l) {
                    const Layer& Ly = M.L[l];
                    uint8_t* blk = (uint8_t*) pin.blocks[l].ptr;
                    if (Ly.ty[0] == kEXL3) {   // (an EXL3 expert: its pieces read every tile row - its bytes in np
                                               //  parts, half of each piece's reads on its worker's node on two)
                        runs_of(l, [&](int e0, int n) {
                            for (int e = e0; e < e0 + n; ++e)
                                for (int q = 0; q < np; ++q) {
                                    const size_t a = Ly.slot_bytes * q / np / 4096 * 4096, b = q + 1 == np ? Ly.slot_bytes : Ly.slot_bytes * (q + 1) / np / 4096 * 4096;
                                    sp.push_back({blk + (size_t) e * Ly.slot_bytes + a, b - a, q});
                                }
                        });
                        continue;
                    }
                    const int R[3] = {c.F, c.F, c.C};
                    size_t ro = 0;
                    for (int r = 0; r < 3; ro += Ly.eb[r], ++r) {
                        if (Ly.eb[r] == 0 || Ly.eb[r] % (size_t) R[r]) continue;
                        const size_t rb = Ly.eb[r] / (size_t) R[r];
                        runs_of(l, [&](int e0, int n) {
                            for (int e = e0; e < e0 + n; ++e)
                                for (int q = 0; q < np; ++q) {
                                    const int a = ik2::lane::part_row(q, R[r], np), b = ik2::lane::part_row(q + 1, R[r], np);
                                    sp.push_back({blk + (size_t) e * Ly.slot_bytes + ro + (size_t) a * rb, (size_t) (b - a) * rb, q});
                                }
                        });
                    }
                }
                const double tn = now();
                if (ik2::lane::place(sp) > 1) {
                    double on = 0;   // (a sample of the spans: the share of their pages on their node)
                    int ns = 0;
                    for (size_t i = 0; i < sp.size(); i += std::max<size_t>(1, sp.size() / 48))
                        if (const double f = ik2::lane::on_node(sp[i].p, sp[i].bytes, sp[i].node); f >= 0) on += f, ++ns;
                    std::printf("lane: the RAM experts' rows over %d NUMA nodes (%.1f s, %.0f%% of the pages on their node)\n",
                                np, now() - tn, ns ? 100.0 * on / ns : -1.0);
                    std::fflush(stdout);
                }
            }
#endif
            // (a run pinned whole, as ever; where the system refuses that - Windows locks only part of the RAM for the
            //  GPU, #1378 - in pieces of whole experts, IK2_PIN_CHUNK_MB (256) at most, until a piece is refused or
            //  IK2_PIN_CAP_GB is reached; the rest stays in plain RAM and the load goes on on the cache path below.
            //  IK2_PIN_CHUNK_MB set: every run in pieces - tests)
            const char* cap_e = getenv("IK2_PIN_CAP_GB");
            const char* chk_e = getenv("IK2_PIN_CHUNK_MB");
            const size_t pin_cap = cap_e && *cap_e ? (size_t) (std::max(0.0, std::atof(cap_e)) * 1073741824.0) : SIZE_MAX;
            const size_t piece_b = (size_t) (std::max(1.0, chk_e && *chk_e ? std::atof(chk_e) : 256.0) * 1048576.0);
            const bool pieces_always = chk_e && *chk_e;
            std::atomic<bool> refused{false};
            std::atomic<size_t> reg_b{0}, left_b{0};   // (pinned ranges' bytes; the experts' not pinned)
            left_b = file_b;
            // (a layer's experts that a refused piece left in plain RAM - a layer is one thread's alone)
            std::vector<std::vector<uint8_t>> unp(c.n_layer);
            std::atomic<int> n_pieced{0};
            auto reg = [&](uintptr_t a, uintptr_t b) {   // one range pinned and kept (false: refused, or over the cap)
                const size_t sz = b - a;
                if (pin_cap != SIZE_MAX && reg_b.fetch_add(sz) + sz > pin_cap) {
                    reg_b -= sz;
                    return false;
                }
                if (cudaHostRegister((void*) a, sz, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
                    cudaGetLastError();
                    if (pin_cap != SIZE_MAX) reg_b -= sz;
                    return false;
                }
                std::lock_guard<std::mutex> lk(rm);
                pin.runs.push_back({(void*) a, sz});
                return true;
            };
            auto map = [&](int l, uintptr_t a, int e0, int e1) {   // (a pinned range's experts e0 .. e1 - 1, each whole in it)
                void* dp = nullptr;
#ifdef _WIN32
                // (the range's own device address: each of its experts' in the table)
                const uint8_t* blk = (const uint8_t*) pin.blocks[l].ptr;
                if (cudaHostGetDevicePointer(&dp, (void*) a, 0) != cudaSuccess || !dp)
                    cudaGetLastError(), ++fails;
                else
                    for (int e = e0; e < e1; ++e)
                        g_offs.htab_h[(size_t) l * c.E + e] =
                            (const uint8_t*) dp + ((uintptr_t) blk + (size_t) e * M.L[l].slot_bytes - a);
#else
                (void) l, (void) e0, (void) e1;
                if (cudaHostGetDevicePointer(&dp, (void*) a, 0) != cudaSuccess || dp != (void*) a)
                    cudaGetLastError(), ++fails;
#endif
            };
#ifdef _WIN32
            // (an expert across two pinned pieces: Windows gives each its own device address, so a pinned copy of
            //  its own for the GPU - the same bytes; false: refused)
            auto own_copy = [&](int l, int e) {
                const size_t sb = M.L[l].slot_bytes;
                void *q = nullptr, *dp = nullptr;
                if (cudaHostAlloc(&q, sb, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                    cudaGetLastError();
                    refused = true;
                    return false;
                }
                std::memcpy(q, (const uint8_t*) pin.blocks[l].ptr + (size_t) e * sb, sb);
                {
                    std::lock_guard<std::mutex> lk(rm);
                    pin.own.push_back(q);
                }
                if (cudaHostGetDevicePointer(&dp, q, 0) != cudaSuccess || !dp) {
                    cudaGetLastError(), ++fails;
                    return false;
                }
                g_offs.htab_h[(size_t) l * c.E + e] = (const uint8_t*) dp;
                return true;
            };
#endif
            auto pin_run = [&](int l, int e0, int n) {
                const auto ab = run_span(l, e0, n);
                Layer& Ly = M.L[l];
                const size_t sb = Ly.slot_bytes;
                if (!pieces_always && !refused && reg(ab.first, ab.second)) {   // (whole)
                    map(l, ab.first, e0, e0 + n);
                    pinned += (size_t) n * sb;
                    return;
                }
                // (in pieces: experts [k0, k1) each; a piece's pages from its first expert's page (the run's own first
                //  page for the first) up to the next piece's, the run's own last page for the last - no page in two)
                ++n_pieced;
                const uintptr_t blk = (uintptr_t) pin.blocks[l].ptr;
                auto edge = [&](int k) { return k == e0 + n ? ab.second : (blk + (size_t) k * sb) & ~(uintptr_t) (pg - 1); };
                auto across = [&](int k) { return ((blk + (size_t) k * sb) & (pg - 1)) != 0; };   // (expert k - 1 ends on k's page)
                const int per = (int) std::max<size_t>(1, piece_b / sb);
                if (Ly.pin_edge.empty()) Ly.pin_edge.assign(c.E, 0);   // (a run's layer: this thread's alone)
                bool prev = false;   // (the piece before was pinned)
                for (int k0 = e0; k0 < e0 + n; k0 += per) {
                    const int k1 = std::min(e0 + n, k0 + per);
                    const uintptr_t a = edge(k0), b = edge(k1);
                    const bool ok = b > a && !refused && reg(a, b);
                    if (!ok && b > a) refused = true;
                    if (!ok && unp[l].empty()) unp[l].assign(c.E, 0);
                    if (k0 > e0 && across(k0)) {   // (expert k0 - 1: pinned only where both of its pieces are)
                        Ly.pin_edge[k0 - 1] = 1;
                        if (!prev && !ok) unp[l][k0 - 1] = 1;   // (in neither: its pages are no pinned piece's)
                        bool both = prev && ok;
#ifdef _WIN32
                        both = both && own_copy(l, k0 - 1);
#endif
                        if (both) pinned += sb;
                        else left_b += sb;
                    }
                    const int m1 = k1 < e0 + n && across(k1) ? k1 - 1 : k1;   // (the last one's with the next piece)
                    if (ok) {
                        map(l, a, k0, m1);
                        pinned += (size_t) (m1 - k0) * sb;
                    } else {
                        left_b += (size_t) (m1 - k0) * sb;
                        for (int k = k0; k < m1; ++k) unp[l][k] = 1;
                    }
                    prev = ok;
                }
            };
            std::vector<std::thread> th;
            for (int t = 0; t < std::max(1, threads); ++t)
                th.emplace_back([&]() {
                    for (;;) {
                        const int j = next++;
                        if (j >= (int) exp_jobs.size()) return;
                        const auto& J = exp_jobs[j];
                        const Layer& Ly = M.L[J.l];
                        const size_t role_off = J.roles[0] == 0 ? 0 : (J.roles[0] == 1 ? Ly.eb[0] : Ly.eb[0] + Ly.eb[1]);
                        const size_t exp_bytes = tensor_bytes(*S.info(J.name)) / c.E;
                        uint8_t* blk = (uint8_t*) pin.blocks[J.l].ptr;
                        runs_of(J.l, [&](int e0, int n) {
                            read_into_strided(S.paths[S.file_of(J.name)], S.file_offset(J.name) + (uint64_t) e0 * exp_bytes,
                                              n, exp_bytes, Ly.slot_bytes, blk + (size_t) e0 * Ly.slot_bytes + role_off);
                        });
                        if (--left[J.l]) continue;
                        // (the layer's reads done: its runs pinned, mapped)
                        runs_of(J.l, [&](int e0, int n) { pin_run(J.l, e0, n); });
                    }
                });
            for (auto& t : th) t.join();
            if (fails) die("the offload path: the experts the tier does not hold are not mapped for the GPU (IK2_OFF=0 "
                           "runs the cache path)");
            const bool part = left_b.load() > 0;   // (some of them not pinned: the cache path, below)
            // The experts that a refused pin left in plain RAM (#1378): the files' mapping holds the same bytes, so
            // they are not held a second time - marked as the tier's are (nopin: copied in from the mapping when they
            // are picked) and their RAM given back.  Whole pages inside their run only (its first and last may be a
            // pinned piece's).  IK2_PIN_KEEP_RAM=1: left in RAM, as before
            size_t back_b = 0;   // (their bytes)
            const bool give_back = !(getenv("IK2_PIN_KEEP_RAM") && std::atoi(getenv("IK2_PIN_KEEP_RAM")));
            for (int l = 0; l < c.n_layer && give_back; ++l) {
                if (unp[l].empty()) continue;
                Layer& Ly = M.L[l];
                const uintptr_t blk = (uintptr_t) pin.blocks[l].ptr;
                for (int e = 0; e < c.E;) {
                    int e1 = e;
                    while (e1 < c.E && unp[l][e1]) Ly.nopin[e1++] = 1;
                    if (e1 == e) {
                        ++e;
                        continue;
                    }
                    const uintptr_t a = (blk + (size_t) e * Ly.slot_bytes + pg - 1) & ~(uintptr_t) (pg - 1),
                                    b = (blk + (size_t) e1 * Ly.slot_bytes) & ~(uintptr_t) (pg - 1);
                    if (b > a) {
#ifdef _WIN32
                        VirtualFree((void*) a, b - a, MEM_DECOMMIT);
#else
                        ::madvise((void*) a, b - a, MADV_DONTNEED);
#endif
                    }
                    back_b += (size_t) (e1 - e) * Ly.slot_bytes;
                    e = e1;
                }
            }
            double anon = 0;
#ifdef _WIN32
            double in_ram = -1;   // (the process's working set: the RAM it holds now)
            {   // (the process's private commit - what it takes of the RAM and the page file)
                PROCESS_MEMORY_COUNTERS_EX pm{};
                pm.cb = sizeof pm;
                if (K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*) &pm, sizeof pm))
                    anon = pm.PrivateUsage / 1073741824.0, in_ram = pm.WorkingSetSize / 1073741824.0;
            }
            if (!part) {
                g_offs.htab_d = dalloc<const uint8_t*>(g_offs.htab_h.size());
                CU(cudaMemcpy(g_offs.htab_d, g_offs.htab_h.data(), g_offs.htab_h.size() * sizeof(void*),
                              cudaMemcpyHostToDevice));
            }
#else
            if (FILE* f = std::fopen("/proc/self/status", "r")) {
                char ln[256];
                while (std::fgets(ln, sizeof ln, f))
                    if (!std::strncmp(ln, "RssAnon:", 8)) anon = std::atof(ln + 8) / 1048576.0;
                std::fclose(f);
            }
#endif
            if (part) {
                // The system would not lock them all (#1378: Windows locks only part of the RAM for the GPU; or
                // IK2_PIN_CAP_GB): the GPU cannot fetch an expert from plain RAM, so the load goes on on the cache path
                // - every expert the tier does not hold copied in when it is picked, by DMA where it is pinned, through
                // the driver's staging where not.  The last pinned ranges are let go again first, IK2_PIN_ROOM_MB
                // (1024) of them, so what is pinned later in the load still can be.
                // (held to the budget: that room was never pinned, nothing to let go)
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
                // (held to the budget and a pin refused all the same: the room let go too, a step down - winpin)
                const size_t room = (size_t) maya::core::winpin::room_to_free(by_budget, refused, pin_budget_room());
#else
                const size_t room = by_budget ? 0 : pin_budget_room();
#endif
                size_t freed = 0, kept = 0;
                while (freed < room && !pin.runs.empty()) {
                    cudaHostUnregister(pin.runs.back().first);
                    freed += pin.runs.back().second;
                    pin.runs.pop_back();
                }
                for (const auto& r : pin.runs) kept += r.second;
                for (const auto& P : EC.pools)   // (the cache path's least: a layer's every expert in its pool at once)
                    if (P.n_active < std::min(c.E, P.n_layers * c.E))
                        die("the offload path: the system would not lock the experts in RAM for the GPU, and the VRAM "
                            "tier is too small for the cache path instead (more free RAM, or a smaller --max-context)");
                for (auto* v : {&g_offs.stage, &g_offs.wstage}) {   // (the offload path's staging: not used now)
                    for (auto& st : *v) cudaFree(st.data), cudaFree(st.tag), cudaFree(st.used), cudaFree(st.hand);
                    v->clear();
                }
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
                if (g_offs.keep)   // (the budget said they fit and a pin was refused all the same)
                    std::printf("recent experts: off for this run - the VRAM tier keeps the smaller size planned with "
                                "them (IK2_RECENT=0: the whole tier)\n");
#endif
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
                if (two_early_done && g_two.on) {
                    // (the early split, and Windows would not pin even the rest: the cache path runs on GPU 0 alone, as
                    //  it does without the early split - the other GPUs' experts come from the files' mapping when
                    //  picked, as the tier's do; their VRAM stays taken until the engine ends)
                    for (int p = 0; p < g_n_peer; ++p) g_peer[p].on = false;
                    g_n_peer = 0;
                    std::fill(g_held.begin(), g_held.end(), (uint8_t) 0);
                    std::printf("NOTE maya-ik2: the split: left out for this run - Windows would not pin the experts no "
                                "GPU holds either; GPU 0 alone (IK2_SPLIT_EARLY=0: the load as before)\n");
                }
#endif
                g_offs.keep = false;
                g_off_draft = false;
                off_cache = true;
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
                if ((!by_budget || refused) && !(cap_e && *cap_e)) {   // (a refusal under the budget too)
#else
                if (!by_budget && !(cap_e && *cap_e)) {
#endif
                    // (a pin was refused by the system itself.  On Windows the card then took no allocation at all, of
                    //  any size, and the load ended in "out of memory" with VRAM free (#1378): said here, with the
                    //  setting that keeps the pinning under the refusal)
                    void* q = nullptr;
                    if (cudaMalloc(&q, (size_t) 1 << 20) != cudaSuccess) {
                        cudaGetLastError();
                        char m[400];
                        std::snprintf(m, sizeof m, "the system refused to lock more RAM for the GPU after %.1f GiB, and "
                                      "the card takes no allocation after that refusal (not a lack of VRAM) - "
                                      "IK2_PIN_CAP_GB=%d in the config's \"env\" keeps the pinning under it: the rest of "
                                      "the experts is then read from the model files (the cache path)",
                                      (kept + freed) / 1073741824.0,
                                      (int) std::max(0.0, (kept + freed) / 1073741824.0 - 2.0));
                        die(m);
                    }
                    cudaFree(q);
                }
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
                if (by_budget && refused)
                    std::printf("NOTE maya-ik2: Windows refused a pin under its budget all the same - %.1f GiB of the "
                                "pinned experts let go again, so what the load pins after them still can be; the card "
                                "still takes allocations\n", freed / 1073741824.0);
#endif
                const double all_gib = (pinned.load() + left_b.load()) / 1073741824.0;
                if (by_budget)
                    std::printf("NOTE maya-ik2: of the %.1f GiB of experts the VRAM tier does not hold, %.1f GiB are pinned "
                                "in RAM - what the system lets this engine pin - and the rest is read from the model files "
                                "when it is picked: the cache path (slower than the offload path)\n", all_gib,
                                kept / 1073741824.0);
                else
                    std::printf("NOTE maya-ik2: the system would not lock all the experts the VRAM tier does not hold for "
                                "the GPU: %.1f of their %.1f GiB pinned, the rest %s - the cache path (slower than the "
                                "offload path; more free RAM pins more)\n", kept / 1073741824.0, all_gib,
                                back_b ? "read from the model files when it is picked" : "in plain RAM");
                std::printf("experts: %.1f GiB in RAM, read in %.1f s; the engine's RAM %.1f GiB in all\n",
                            (pinned.load() + left_b.load() - file_b - back_b) / 1073741824.0, now() - tp0, anon);
#ifdef _WIN32
                // (the figure above is the commit, which on Windows is more than the RAM held: both said)
                if (in_ram >= 0)
                    std::printf("memory: %.1f GiB of RAM held by the engine now (its working set); %.1f GiB is its "
                                "commit\n", in_ram, anon);
#endif
            } else {
                std::printf("experts in pinned memory: %.1f GiB (the %.1f GiB the tier holds not in RAM), read and pinned "
                            "in %.1f s; the engine's RAM %.1f GiB in all\n", pinned.load() / 1073741824.0,
                            (host_total - pinned.load()) / 1073741824.0, now() - tp0, anon);
                if (n_pieced.load())
                    std::printf("experts: %d runs pinned in pieces of up to %.0f MiB (the system refused them whole)\n",
                                n_pieced.load(), piece_b / 1048576.0);
            }
            std::fflush(stdout);
        }
    }
    if (g_off_want && d == 0 && !off_cache) {
        g_offs.host.assign(c.n_layer, nullptr);
        for (int l = 0; l < c.n_layer; ++l) {
            // (pinned in runs: at their own addresses, checked above - Windows: the layer's row of the table)
            void* dp = g_offs.tab ? (void*) (g_offs.htab_d + (size_t) l * c.E) : (void*) M.L[l].host[0];
            if (M.L[l].nopin.empty() && (cudaHostGetDevicePointer(&dp, (void*) M.L[l].host[0], 0) != cudaSuccess || !dp))
                die("the offload path: layer " + std::to_string(l) + "'s experts are not mapped for the GPU (pinning "
                    "failed - IK2_OFF=0 runs the cache path)");
            g_offs.host[l] = (const uint8_t*) dp;
        }
        auto blocks = [](const Mat& m) { return m.raw || m.q8 || m.nseg || m.f16 || mat_x3(m); };   // (f16 / x3: an EXL3 pack's)
        bool raw = blocks(M.out_w);
        for (const auto& Ly : M.L)
            raw = raw && blocks(Ly.wo) && (Ly.sliding ? blocks(Ly.wqkvrg) : (blocks(Ly.wqrg) && blocks(Ly.wk) && blocks(Ly.wv)));
        if (!raw) die("the offload path: a dense matrix is not kept as blocks");
        for (int l = 0; l < c.n_layer; ++l) {
            Layer& Ly = M.L[l];
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
            if (two_early_done) break;   // (made before the early split, above)
#endif
            Ly.tab_blob = dalloc<const uint8_t*>(c.E);
            for (int r = 0; r < 3; ++r)
                if (!Ly.scale[r].empty()) Ly.tab_sc[r] = dev_f32(Ly.scale[r]);
        }
        g_off = true;
        off_tables(M);
        lend_init(M);
        // The decode mode (owner, v1.1.73): lane parity wherever it is the faster one on this PC (IK2_LANE unset or
        // auto: decided from the calibration's figures), else mode A (the resident kernels, the bus only);
        // IK2_LANE=0: mode A, =1 / fetch / cpu: lane parity (tests).
        const char* le = getenv("IK2_LANE");
        // (two GPUs: mode A - GPU 1's rows are the resident kernels', so GPU 0's must be too)
        // (KV streaming: mode A too - the lane is not combined with the streamed visits' copies)
        const bool lane_asked = le && *le && std::string(le) != "0";
#ifdef MAYA_GPU_PORTABLE
        // (AMD: mode A by default - the resident path's scalar expert kernels, the same answers as every expert in
        //  VRAM; lane parity's ik2_exact.h sums are other bits there, so only by hand: IK2_LANE=1 / auto)
        const char* lane_def = "0";
#else
        const char* lane_def = "auto";
#endif
        // (drafting on the offload path: mode A - the verify window's arithmetic)
        g_off_measure = g_off_measure && g_off_draft && !g_two.want && !g_kv_streaming;
        // (split_unpin_plan's layout: mode A - the CPU lane reads the RAM experts, set before the split's rest is
        //  pinned)
        const std::string lw = (g_two.want && (!split_lane_ok() || g_split_unpin)) || (g_kv_streaming && !lane_asked) ||
                                       (g_off_draft && !g_off_measure)
                                   ? "0"
                               : le && *le ? le : lane_def;
        if (g_off_draft && !g_off_measure && !(le && *le) && std::string(lane_def) != "0")
            std::printf("NOTE maya-ik2: drafting on the offload path decodes in mode A (the resident kernels; lane "
                        "parity off): the answers are mode A's with drafting or without (IK2_LANE=0), and can differ "
                        "from lane parity's where two tokens are nearly tied\n");
        if (lw != "0") {
            g_lane = lane_init(M, lw, getenv("IK2_LANE_THREADS") ? std::atoi(getenv("IK2_LANE_THREADS")) : -1);
            if (!g_lane) std::printf("lane parity: off - an expert format the exact lane does not have\n");
        }
        g_split_lane_auto = g_two.want && g_lane && lw == "auto";   // (the split: decided by its own timings, below)
        auto one_gpu_mode = [&]() {
            // a visit's expected misses from the tier's share of the profile's picks (all picks' share of the bytes
            // when there is no profile), then mode A's time (copies, then the experts; the resident kernels taken
            // as twice as fast as the exact ones) against lane parity's best split of them
            // (the profile's own counts and v1.1.82's tier - picks a byte - whatever order the tier was filled in, so
            //  the mode is the one v1.1.82 chose: ik2_tier.hpp's lane_estimate)
            double h = g_tier_h_picks;
            if (h < 0) {
                double hit = 0, all = 0;
                for (int i = 0; i < c.n_layer * c.E; ++i) {
                    const double v = off_value.empty() ? 1.0 : off_value[(size_t) i];
                    all += v, hit += EC.loc[(size_t) i] >= 0 ? v : 0.0;
                }
                h = all > 0 ? hit / all : 0.0;
            }
            const k::LaneCost& cs = g_offs.cost_h;
            const auto est = ik2::tier::lane_estimate(h, c.K, cs.lat, cs.cpu[0], cs.fetch[0], cs.gpu[0], g_keep_f);
            const bool faster = est.lane;
            std::printf("decode mode: %s (a visit ~%.0f us with the lane, ~%.0f us without; tier %.0f%% of the "
                        "profile's picks)\n", faster ? "lane parity" : "A (the lane is not faster here)", est.t_b,
                        est.t_a, 100.0 * h);
            if (!faster) g_lane = false, g_offs.lane.reset();
            if (faster && g_offs.keep)   // (the plan read the same calibration: not expected)
                std::printf("NOTE maya-ik2: the recent experts were planned for mode A and the decode is lane parity: "
                            "the same answers, a smaller tier - IK2_RECENT=0 gives the room back\n");
            if (!faster && tier_guess)
                std::printf("NOTE maya-ik2: the VRAM tier was filled for lane parity (whole layers, the looped ones "
                            "first: no calibration of this PC kept yet); once it is kept (the next start) the tier is "
                            "filled for mode A (picks a byte). The answers are mode A's either way.\n");
        };
        if (g_lane && lw == "auto" && !g_two.want) one_gpu_mode();
        if (!tier_rank.empty()) {   // (the tier's order and what it holds of the profile's picks)
            double hit = 0, all = 0;
            for (int i = 0; i < c.n_layer * c.E; ++i)
                all += off_value[(size_t) i], hit += EC.loc[(size_t) i] >= 0 ? off_value[(size_t) i] : 0.0;
            const std::string core = c.n_pass > 1 ? " (looped layers " + std::to_string(c.core0) + " .. " +
                                                        std::to_string(c.core1 - 1) + " first)" : "";
            std::printf("vram tier: whole layers, the most layer visits a byte first%s, inside a layer by picks: %.0f%% "
                        "of the profile's picks (by picks a byte it would be %.0f%%)\n", core.c_str(),
                        all > 0 ? 100.0 * hit / all : 0.0, 100.0 * g_tier_h_picks);
        }
        g_off_measure = g_off_measure && g_lane;   // (mode A is this PC's plain decoding anyway: measured as everywhere)
        // two GPUs: GPU 1's experts - a token's launches on both devices one by one (2x V100, 2x 12 GB: 78.7 tok/s,
        // against 73.1 as one CUDA graph across them; IK2_TWO_GRAPH=1: the graph, where every copy is a peer one)
#if defined(_WIN32) && !defined(MAYA_USE_HIP)
        if (g_two.want && !two_early_done) pfx_reserve(M, g_dev[0].W.T_sup);   // (prompts on every GPU: their scratch before the split's room)
        if (g_two.want && (two_early_done ? g_two.on : two_setup(M, EC, off_value))) {
#else
        if (g_two.want) pfx_reserve(M, g_dev[0].W.T_sup);   // (prompts on every GPU: their scratch before the split's room)
        if (g_two.want && two_setup(M, EC, off_value)) {
#endif
            bool peer_all = true;   // (every GPU beside GPU 0: peer copies, no ring)
            for (int p = 0; p < g_n_peer; ++p) peer_all = peer_all && !g_peer[p].mail && g_peer[p].link.all_peer;
            // (IK2_PART: the graph by default - its hand-offs one by one cost more than the parts save; Small on 3x
            //  V100 16.9 tok/s as one graph, 14.4 one by one, 15.2 whole experts one by one)
            const char* tg = getenv("IK2_TWO_GRAPH");
            g_graph = g_graph && peer_all && (tg && *tg ? std::atoi(tg) != 0 : g_mpart.on);
            if (g_lane && g_split_lane_auto && !g_pfetch) {   // (GPU 0 fetches every miss: the calibration's figures)
                std::vector<char> tier((size_t) c.n_layer * c.E, 0);
                for (int i = 0; i < c.n_layer * c.E; ++i) tier[(size_t) i] = EC.loc[(size_t) i] >= 0;
                std::vector<double> own, ram;
                split_shares(M, tier, off_value, own, ram);
                std::vector<int> visits(c.n_layer, 0);
                for (const auto& Vi : M.V) ++visits[Vi.l];
                std::vector<double> fe(1 + g_n_peer, 0.0);
                const k::LaneCost& cs = g_offs.cost_h;
                fe[0] = cs.fetch[0];
                const double t_a = split_lane_us(false, own, ram, visits, c.K, fe, cs.cpu[0], cs.lat, cs.gpu[0]);
                const double t_l = split_lane_us(true, own, ram, visits, c.K, fe, cs.cpu[0], cs.lat, cs.gpu[0]);
                const bool lane = t_l < 0.95 * t_a;
                std::printf("decode mode (the split): %s (a token's experts ~%.1f ms with the lane, ~%.1f ms without)\n",
                            lane ? "lane parity" : "A (the lane is not faster here)", t_l / 1000.0, t_a / 1000.0);
                if (!lane) g_lane = false, g_offs.lane.reset();
            }
        } else if (g_lane && g_split_lane_auto) {   // (no split after all: one GPU's choice)
            g_split_lane_auto = false;
            one_gpu_mode();
        }
        split_pin_rest(M, EC);   // (split_unpin_plan's experts no GPU took: pinned now, the RAM checked first)
        ahead_setup(M);
#ifdef MAYA_USE_SYCL
        hfetch_setup(M);
#endif
        if (g_two.want) pfx_init(M, EC);
        int n_tier = 0;
        for (int i = 0; i < c.n_layer * c.E; ++i) n_tier += EC.loc[i] >= 0;
        size_t st_b = 0;
        for (const auto& st : g_offs.stage) st_b += (size_t) st.n * st.sb;
        std::printf("offload: %d of %d experts in VRAM (%.1f GiB), the rest fetched by the GPU from pinned host "
                    "memory through %zu staging pools (%.2f GiB); tokens take the resident path's launches%s\n",
                    n_tier, c.n_layer * c.E, EC.total_bytes() / 1073741824.0, g_offs.stage.size(), st_b / 1073741824.0,
                    g_graph ? ", a CUDA graph each" : "");
        if (g_offs.keep) {   // (the recent experts' slots: the tier's next experts to begin with, their tags set)
            int n_keep = 0;
            size_t keep_b = 0;
            for (size_t pi = 0; pi < g_offs.stage.size(); ++pi) {
                const auto& st = g_offs.stage[pi];
                auto& kt = g_offs.keep_tag[pi];
                if (kt.empty()) continue;
                std::vector<int> idx;
                for (int l = 0; l < c.n_layer; ++l)
                    if (g_offs.pool[l] == (int) pi)
                        for (int e = 0; e < c.E; ++e)
                            if (EC.loc[(size_t) l * c.E + e] < 0) idx.push_back(l * c.E + e);
                if (!off_value.empty())
                    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return off_value[a] > off_value[b]; });
                const int r0 = g_offs.ring_n[pi];
                for (size_t i = 0; i < kt.size() && i < idx.size(); ++i) {
                    const int key = idx[i];
                    EC.copy_in(M.L[key / c.E], key % c.E, st.data + (size_t) (r0 + (int) i) * st.sb, g_s);
                    kt[i] = key;
                }
                CU(cudaMemcpyAsync(st.tag + r0, kt.data(), kt.size() * 4, cudaMemcpyHostToDevice, g_s));
                CU(cudaStreamSynchronize(g_s));
                n_keep += (int) kt.size(), keep_b += kt.size() * st.sb;
            }
            std::printf("recent experts: %d staging slots (%.2f GiB of the tier's room) keep the last tokens' fetched "
                        "experts; a prompt reads them in place%s\n", n_keep, keep_b / 1073741824.0,
                        g_lane ? " (lane parity decodes here: IK2_RECENT=0 gives the tier its room back)" : "");
        }
        wl_init(M);   // (after the decode mode: by itself in the bus-fetch mode)
        hot_init(M, model, off_value);   // (IK2_HOT: after every choice above - the tier then follows the answers)
    }
    if (g_fast_want && d == 0) {   // the resident path: every expert in now, and where each is on the device
        auto blocks = [](const Mat& m) { return m.raw || m.q8 || m.nseg || m.f16 || mat_x3(m); };   // (the GGUF's blocks: whole, planar or in parts; an EXL3 pack's)
        bool all = !EC.pools.empty(), raw = blocks(M.out_w);
        for (const auto& P : EC.pools) all = all && P.n_active >= P.n_layers * c.E;
        for (const auto& Ly : M.L)
            raw = raw && blocks(Ly.wo) && (Ly.sliding ? blocks(Ly.wqkvrg) : (blocks(Ly.wqrg) && blocks(Ly.wk) && blocks(Ly.wv)));
        if (all && raw) {
            const double tw = now();
            const uint64_t m0 = EC.misses, b0 = EC.bytes_up;
            int n = 0;
            uint8_t* stage = nullptr;   // (res_stage: a layer's experts, slot by slot, pinned)
            if (res_stage) {
                size_t mx = 0;
                for (const auto& Ly : M.L) mx = std::max(mx, (size_t) c.E * (Ly.eb[0] + Ly.eb[1] + Ly.eb[2]));
                CU(cudaHostAlloc((void**) &stage, mx, cudaHostAllocPortable));
            }
            for (int l = 0; l < c.n_layer; ++l) {
                Layer& Ly = M.L[l];
                const bool keep_contig = Ly.host_contig;
                const size_t keep_slot = Ly.slot_bytes, keep_stride[3] = {Ly.stride[0], Ly.stride[1], Ly.stride[2]};
                const uint8_t* keep_host[3] = {Ly.host[0], Ly.host[1], Ly.host[2]};
                if (stage) {
                    const size_t sb = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
                    std::vector<std::thread> th;
                    const int per_job = std::max(1, threads / 3);
                    for (const auto& J : exp_jobs) {
                        if (J.l != l) continue;
                        // (a tensor's parts of an expert, one after the other in the slot from its first role on)
                        const size_t role_off = J.roles[0] == 0 ? 0 : (J.roles[0] == 1 ? Ly.eb[0] : Ly.eb[0] + Ly.eb[1]);
                        const size_t exp_bytes = tensor_bytes(*S.info(J.name)) / c.E;
                        const ExpJob* Jp = &J;
                        for (int t = 0; t < per_job; ++t) {
                            const int e0 = (int) ((long long) c.E * t / per_job), e1 = (int) ((long long) c.E * (t + 1) / per_job);
                            if (e1 > e0)
                                th.emplace_back([&S, Jp, stage, e0, e1, role_off, exp_bytes, sb]() {
                                    read_into_strided(S.paths[S.file_of(Jp->name)],
                                                      S.file_offset(Jp->name) + (uint64_t) e0 * exp_bytes, e1 - e0,
                                                      exp_bytes, sb, stage + (size_t) e0 * sb + role_off);
                                });
                        }
                    }
                    for (auto& t : th) t.join();
                    Ly.host_contig = true, Ly.slot_bytes = sb;
                    Ly.host[0] = stage, Ly.host[1] = stage + Ly.eb[0], Ly.host[2] = stage + Ly.eb[0] + Ly.eb[1];
                    Ly.stride[0] = Ly.stride[1] = Ly.stride[2] = sb;
                }
                for (int e = 0; e < c.E; ++e)
                    if (!EC.has(l, e)) EC.get(Ly, l, e, EC.tick, g_cs, nullptr, true, true), ++n;
                if (stage) {   // (the block is the next layer's: this one's copies done first)
                    CU(cudaStreamSynchronize(g_cs));
                    Ly.host_contig = keep_contig, Ly.slot_bytes = keep_slot;
                    for (int r = 0; r < 3; ++r) Ly.host[r] = keep_host[r], Ly.stride[r] = keep_stride[r];
                }
            }
            CU(cudaStreamSynchronize(g_cs));
            if (stage) CU(cudaFreeHost(stage));
            ++EC.tick;
            for (int l = 0; l < c.n_layer; ++l) {
                Layer& Ly = M.L[l];
                const auto& P = EC.pools[EC.layer_pool[l]];
                std::vector<const uint8_t*> tab(c.E);
                for (int e = 0; e < c.E; ++e) tab[e] = P.at(EC.loc[(size_t) l * c.E + e]);
                Ly.tab_blob = dalloc<const uint8_t*>(c.E);
                CU(cudaMemcpy(Ly.tab_blob, tab.data(), (size_t) c.E * sizeof(void*), cudaMemcpyHostToDevice));
                Ly.tab_h = tab;
                for (int r = 0; r < 3; ++r)
                    if (!Ly.scale[r].empty()) Ly.tab_sc[r] = dev_f32(Ly.scale[r]);
            }
            EC.misses = m0, EC.bytes_up = b0;
            g_fast = true;
            std::printf("resident: every expert in VRAM (%d copied in %.1f s); tokens take the resident path%s\n", n,
                        now() - tw, g_graph ? ", a CUDA graph each" : "");
        } else {
            std::printf("resident path off: %s\n", all ? "a dense matrix is not kept as blocks" : "the cache does not hold every expert");
        }
    }
    std::fflush(stdout);
    }
    // the caches' counters, summed over the GPUs
    auto ec_sum = [&](auto f) {
        double v = 0;
        for (auto& D : g_dev) v += (double) f(D.EC);
        return v;
    };

    if (serve) {
        // --serve: requests on stdin, a line each - "GEN max_new temperature top_p seed stop,stop ids,ids,..." - and
        // the answer on stdout as "@TOK id" lines then "@END reason prompt_tokens cached_tokens prompt_s gen_s".  The
        // tokens whose state the model holds are kept: a request that starts with them runs only what follows.
        std::vector<int> hist;
        std::vector<uint64_t> hist_sig;   // a picture row's hash at its position (shorter than hist: the rest are tokens)
        std::vector<float> last;
        double t_exp = 0;
        // Snapshots of every short conv's history (plus sliding-layer KV windows in host RAM) at the end of a
        // request's prompt (before its generation): an agent's next turn usually agrees with the last one up to
        // there and no further (the model's own reply comes back re-rendered, its thinking dropped), so the state
        // goes back to that point instead of the start. Full-layer KV needs nothing: positions rewrite cleanly.
        struct Snap {
            int pos = -1;
            int slot = 0;   // (--parallel: the conversation's)
            std::vector<float*> h;   // [layer * 4 + conv]
            std::vector<std::vector<uint8_t>> kv_k, kv_v;
        };
        const size_t kv_elem_b = g_kv_fp8 ? 1 : 2;
        std::vector<Snap> snaps(8);
        for (auto& sn : snaps) {
            sn.kv_k.resize(M.V.size());
            sn.kv_v.resize(M.V.size());
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                auto& Ly = bind_visit(M, (int) l);
                use_dev(Ly.dev);
                const size_t cc[4] = {KD, KD, C, C};
                for (int i = 0; i < 4; ++i) sn.h.push_back(dalloc<float>(3 * cc[i]));
                if (Ly.sliding && Ly.kv_cap < ctx) {
                    const size_t bytes = (size_t) c.window * KD * kv_elem_b;
                    sn.kv_k[l].resize(bytes);
                    sn.kv_v[l].resize(bytes);
                }
            }
        }
        int snap_next = 0;
        auto snap_copy = [&](Snap& sn, bool save) {
            const size_t cc[4] = {KD, KD, C, C};
            const cudaMemcpyKind kv_dir = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
            const size_t row_b = (size_t) KD * kv_elem_b;
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                Layer& Ly = bind_visit(M, (int) l);
                use_dev(Ly.dev);
                float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                for (int i = 0; i < 4; ++i) {
                    float* sv = sn.h[l * 4 + i];
                    CU(cudaMemcpyAsync(save ? sv : hs[i], save ? hs[i] : sv, 3 * cc[i] * 4, cudaMemcpyDeviceToDevice, g_s));
                }
                if (sn.pos > 0 && Ly.sliding && Ly.kv_cap < ctx) {
                    const int w = std::min(sn.pos, c.window);
                    const int k_start = sn.pos - w;
                    const int s0 = k_start % Ly.kv_cap;
                    const int n1 = std::min(w, Ly.kv_cap - s0);
                    const int n2 = w - n1;
                    uint8_t* dk = g_kv_fp8 ? Ly.kc8 : (uint8_t*) Ly.kc;
                    uint8_t* dv = g_kv_fp8 ? Ly.vc8 : (uint8_t*) Ly.vc;
                    uint8_t* hk = sn.kv_k[l].data();
                    uint8_t* hv = sn.kv_v[l].data();
                    CU(cudaMemcpyAsync(save ? hk : dk + (size_t) s0 * row_b, save ? dk + (size_t) s0 * row_b : hk,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    CU(cudaMemcpyAsync(save ? hv : dv + (size_t) s0 * row_b, save ? dv + (size_t) s0 * row_b : hv,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    if (n2 > 0) {
                        CU(cudaMemcpyAsync(save ? hk + (size_t) n1 * row_b : dk,
                                           save ? dk : hk + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                        CU(cudaMemcpyAsync(save ? hv + (size_t) n1 * row_b : dv,
                                           save ? dv : hv + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                    }
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
        };
        auto reset = [&]() {
            for (auto& sn : snaps) sn.pos = -1;
            for (int vis = 0; vis < (int) M.V.size(); ++vis) {
                Layer& Ly = bind_visit(M, vis);
                use_dev(Ly.dev);
#ifdef MAYA_GPU_PORTABLE   // (AMD: on the engine's stream - a plain memset is a device-wide wait there, 192 a request)
                CU(cudaMemsetAsync(Ly.h_k, 0, 3 * KD * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_v, 0, 3 * KD * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_attn, 0, 3 * C * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_mlp, 0, 3 * C * 4, g_s));
#else
                CU(cudaMemset(Ly.h_k, 0, 3 * KD * 4));
                CU(cudaMemset(Ly.h_v, 0, 3 * KD * 4));
                CU(cudaMemset(Ly.h_attn, 0, 3 * C * 4));
                CU(cudaMemset(Ly.h_mlp, 0, 3 * C * 4));
#endif
            }
            hist.clear();
            hist_sig.clear();
            last.clear();
        };
        // The session cache (IK2_SESSION_CACHE_GB, 0 / unset: off): the state at the latest snapshot of a session
        // that is about to be replaced - another session's request, or one that shares too little to continue it -
        // put aside in host RAM (the full layers' KV rows before it, the snapshot itself, the drafter's context
        // rows), and taken up again by a request that starts with that session's tokens.  Agents that take turns on
        // one engine (a coding agent and its subagents, two chats) then each read only their new tokens.  Least
        // recently used goes first past the budget; a session shorter than IK2_SESSION_CACHE_MIN (1024) is not kept.
        struct Stash {
            std::vector<int> tok;                           // the session's tokens up to its snapshot (pos)
            std::vector<uint64_t> sig;
            int pos = 0;
            std::vector<std::vector<float>> h;              // [visit * 4 + conv]
            std::vector<std::vector<uint8_t>> kv_k, kv_v;   // [visit]: a full layer's rows 0 .. pos - 1, a window's Snap copy
            std::vector<uint8_t> draft;
            // the session's earlier snapshots (pos ascending, each before `pos`): a request that leaves the session
            // before its end goes back to the latest of them at or before where it leaves, as the session on the GPU
            // does to its own snapshots (#1497) - the convs' histories and the windows there, the full layers' rows
            // before it out of kv_k / kv_v above
            struct Pt {
                int pos = 0;
                std::vector<std::vector<float>> h;               // [visit * 4 + conv]
                std::vector<std::vector<uint8_t>> kv_k, kv_v;    // [visit]: a window's Snap copy (a full layer: none)
                size_t bytes() const {
                    size_t b = 0;
                    for (const auto& v : h) b += v.size() * 4;
                    for (size_t l = 0; l < kv_k.size(); ++l) b += kv_k[l].size() + kv_v[l].size();
                    return b;
                }
            };
            std::vector<Pt> pts;
            size_t bytes = 0;
            uint64_t used = 0;
        };
        constexpr int kStashPts = 16;   // (the earlier snapshots an entry keeps at most: the latest ones)
        const int ck_stride = getenv("IK2_CHECKPOINTS") ? std::max(0, std::atoi(getenv("IK2_CHECKPOINTS"))) : 0;
        constexpr int kCk = 4;          // (a long read's checkpoints kept at most: the latest - see ck_take)
        std::list<Stash> stash;
        size_t sc_budget = getenv("IK2_SESSION_CACHE_GB")
                               ? (size_t) (std::max(0.0, std::atof(getenv("IK2_SESSION_CACHE_GB"))) * 1073741824.0)
                               : 0;
        const int sc_min = getenv("IK2_SESSION_CACHE_MIN") ? std::max(1, std::atoi(getenv("IK2_SESSION_CACHE_MIN"))) : 1024;
        size_t sc_bytes = 0;
        uint64_t sc_clock = 0;
        // (off with --parallel: its own loop keeps each conversation in a slot; off with KV streaming: a full visit's
        //  K / V in host RAM or swinging between the two, where the copies below expect them in VRAM)
        if (sc_budget && (g_par > 1 || g_kv_streaming || g_kv_swing >= 0)) {
            std::fprintf(stderr, "session cache: off (%s)\n",
                         g_par > 1 ? "--parallel" : "the K / V cache streamed from RAM");
            sc_budget = 0;
        }
        if (sc_budget)
            std::fprintf(stderr, "session cache: up to %.1f GiB of host RAM, sessions of %d tokens or more\n",
                         sc_budget / 1073741824.0, sc_min);
        auto full_kv = [&](const Layer& Ly) { return !(Ly.sliding && Ly.kv_cap < ctx); };
        // the session on the GPU (its latest snapshot) into the cache; `keep`: an entry not to evict or replace
        auto stash_put = [&](std::list<Stash>::iterator keep) {
            if (!sc_budget) return;
            int b = -1;
            for (int i = 0; i < (int) snaps.size(); ++i)
                if (snaps[i].pos >= 0 && (b < 0 || snaps[i].pos > snaps[b].pos)) b = i;
            if (b < 0 || snaps[b].pos < sc_min || snaps[b].pos > (int) hist.size()) return;
            const Snap& sn = snaps[b];
            const int pos = sn.pos;
            auto sig_at = [&](const std::vector<uint64_t>& s, int i) { return i < (int) s.size() ? s[i] : (uint64_t) 0; };
            // (an entry of this session at an earlier turn: a prefix of it, superseded - its points go on in the new
            //  entry: the full layers' rows before them are the new entry's too)
            std::vector<Stash::Pt> old_pts;
            for (auto it = stash.begin(); it != stash.end();) {
                bool prefix = it != keep && it->pos <= pos;
                for (int i = 0; prefix && i < it->pos; ++i)
                    prefix = it->tok[i] == hist[i] && sig_at(it->sig, i) == sig_at(hist_sig, i);
                if (prefix) {
                    for (auto& q : it->pts) old_pts.push_back(std::move(q));
                    if (it->pos < pos) {
                        Stash::Pt q;
                        q.pos = it->pos, q.h = std::move(it->h);
                        q.kv_k.resize(it->kv_k.size()), q.kv_v.resize(it->kv_v.size());
                        for (size_t l = 0; l < it->kv_k.size(); ++l)
                            if (!full_kv(bind_visit(M, (int) l)))
                                q.kv_k[l] = std::move(it->kv_k[l]), q.kv_v[l] = std::move(it->kv_v[l]);
                        old_pts.push_back(std::move(q));
                    }
                    sc_bytes -= it->bytes, it = stash.erase(it);
                } else {
                    ++it;
                }
            }
            const double ts = now();
            Stash s;
            s.pos = pos;
            s.tok.assign(hist.begin(), hist.begin() + pos);
            s.sig.assign(hist_sig.begin(), hist_sig.begin() + std::min((size_t) pos, hist_sig.size()));
            const size_t cc[4] = {KD, KD, C, C};
            const size_t row_b = (size_t) KD * kv_elem_b;
            s.h.resize(M.V.size() * 4), s.kv_k.resize(M.V.size()), s.kv_v.resize(M.V.size());
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                Layer& Ly = bind_visit(M, (int) l);
                use_dev(Ly.dev);
                for (int i = 0; i < 4; ++i) {
                    s.h[l * 4 + i].resize(3 * cc[i]);
                    CU(cudaMemcpyAsync(s.h[l * 4 + i].data(), sn.h[l * 4 + i], 3 * cc[i] * 4, cudaMemcpyDeviceToHost, g_s));
                }
                if (!full_kv(Ly)) {
                    s.kv_k[l] = sn.kv_k[l], s.kv_v[l] = sn.kv_v[l];
                } else {
                    s.kv_k[l].resize((size_t) pos * row_b), s.kv_v[l].resize((size_t) pos * row_b);
                    CU(cudaMemcpyAsync(s.kv_k[l].data(), g_kv_fp8 ? Ly.kc8 : (uint8_t*) Ly.kc, (size_t) pos * row_b,
                                       cudaMemcpyDeviceToHost, g_s));
                    CU(cudaMemcpyAsync(s.kv_v[l].data(), g_kv_fp8 ? Ly.vc8 : (uint8_t*) Ly.vc, (size_t) pos * row_b,
                                       cudaMemcpyDeviceToHost, g_s));
                }
            }
            // the session's other snapshots (all of them before pos, in this session's tokens) as its points
            for (int i = 0; i < (int) snaps.size(); ++i) {
                const Snap& o = snaps[i];
                if (i == b || o.pos <= 0 || o.pos >= pos) continue;
                Stash::Pt q;
                q.pos = o.pos;
                q.h.resize(M.V.size() * 4), q.kv_k.resize(M.V.size()), q.kv_v.resize(M.V.size());
                for (size_t l = 0; l < M.V.size(); ++l) {
                    Layer& Ly = bind_visit(M, (int) l);
                    use_dev(Ly.dev);
                    for (int k = 0; k < 4; ++k) {
                        q.h[l * 4 + k].resize(3 * cc[k]);
                        CU(cudaMemcpyAsync(q.h[l * 4 + k].data(), o.h[l * 4 + k], 3 * cc[k] * 4, cudaMemcpyDeviceToHost, g_s));
                    }
                    if (!full_kv(Ly)) q.kv_k[l] = o.kv_k[l], q.kv_v[l] = o.kv_v[l];
                }
                old_pts.push_back(std::move(q));
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
            std::sort(old_pts.begin(), old_pts.end(), [](const Stash::Pt& a, const Stash::Pt& z) { return a.pos > z.pos; });
            for (auto& q : old_pts)   // (the latest first; one a position)
                if ((int) s.pts.size() < kStashPts && (s.pts.empty() || q.pos < s.pts.back().pos))
                    s.pts.push_back(std::move(q));
            std::reverse(s.pts.begin(), s.pts.end());
            if (drafter) ik2::draft::save_context(drafter, pos, s.draft);
            s.bytes = s.tok.size() * 4 + s.sig.size() * 8 + s.draft.size();
            for (auto& v : s.h) s.bytes += v.size() * 4;
            for (size_t l = 0; l < s.kv_k.size(); ++l) s.bytes += s.kv_k[l].size() + s.kv_v[l].size();
            for (const auto& q : s.pts) s.bytes += q.bytes();
            while (s.bytes > sc_budget && !s.pts.empty())   // (the earliest points give way first)
                s.bytes -= s.pts.front().bytes(), s.pts.erase(s.pts.begin());
            if (s.bytes > sc_budget) return;
            while (sc_bytes + s.bytes > sc_budget) {   // (the least recently used first)
                auto lru = stash.end();
                for (auto it = stash.begin(); it != stash.end(); ++it)
                    if (it != keep && (lru == stash.end() || it->used < lru->used)) lru = it;
                if (lru == stash.end()) return;
                sc_bytes -= lru->bytes;
                stash.erase(lru);
            }
            s.used = ++sc_clock;
            sc_bytes += s.bytes;
            std::fprintf(stderr, "session cache: put aside %d tokens (%.0f MiB) in %.0f ms; %zu sessions, %.1f GiB\n", pos,
                         s.bytes / 1048576.0, (now() - ts) * 1e3, stash.size() + 1, sc_bytes / 1073741824.0);
            stash.push_back(std::move(s));
        };
        // the cached session a request starts with (its tokens, then at least one more), or one it leaves after one of
        // the session's earlier points (#1497): -> (the entry, the position it gives), the latest such position
        auto stash_find = [&](const std::vector<int>& ids, const std::vector<uint64_t>& sig) {
            auto best = stash.end();
            int bp = 0;
            for (auto it = stash.begin(); it != stash.end(); ++it) {
                if (std::min(it->pos, (int) ids.size() - 1) <= bp) continue;
                int m = 0;   // (the tokens the request shares with it)
                while (m < it->pos && m < (int) ids.size() && it->tok[m] == ids[m] &&
                       (m < (int) it->sig.size() ? it->sig[m] : (uint64_t) 0) == sig[m])
                    ++m;
                int p = m == it->pos && it->pos < (int) ids.size() ? it->pos : 0;
                if (!p)
                    for (const auto& q : it->pts)
                        if (q.pos <= m && q.pos < (int) ids.size()) p = std::max(p, q.pos);
                if (p > bp) best = it, bp = p;
            }
            return std::make_pair(best, bp);
        };
        // a cached session back on the GPU, as the session there: at its end (it leaves the cache), or at one of its
        // points p (the request leaves it there: it stays in the cache for a request that goes on with it)
        auto stash_take = [&](std::list<Stash>::iterator it, int p) {
            const double ts = now();
            Stash& s = *it;
            const bool whole = p == s.pos;
            const Stash::Pt* pt = nullptr;
            for (const auto& q : s.pts)
                if (q.pos == p) pt = &q;
            if (!whole && !pt) die("session cache: no point at " + std::to_string(p));
            lend_check(M, p);   // (experts lent the K / V rows it writes given back first)
            const int si = snap_next;
            Snap& sn = snaps[si];
            snap_next = (snap_next + 1) % (int) snaps.size();
            const size_t cc[4] = {KD, KD, C, C};
            const size_t row_b = (size_t) KD * kv_elem_b;
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                Layer& Ly = bind_visit(M, (int) l);
                use_dev(Ly.dev);
                const auto& hh = whole ? s.h : pt->h;
                for (int i = 0; i < 4; ++i)
                    CU(cudaMemcpyAsync(sn.h[l * 4 + i], hh[l * 4 + i].data(), 3 * cc[i] * 4, cudaMemcpyHostToDevice, g_s));
                if (!full_kv(Ly)) {
                    if (whole) sn.kv_k[l] = std::move(s.kv_k[l]), sn.kv_v[l] = std::move(s.kv_v[l]);
                    else sn.kv_k[l] = pt->kv_k[l], sn.kv_v[l] = pt->kv_v[l];
                } else {
                    CU(cudaMemcpyAsync(g_kv_fp8 ? Ly.kc8 : (uint8_t*) Ly.kc, s.kv_k[l].data(), (size_t) p * row_b,
                                       cudaMemcpyHostToDevice, g_s));
                    CU(cudaMemcpyAsync(g_kv_fp8 ? Ly.vc8 : (uint8_t*) Ly.vc, s.kv_v[l].data(), (size_t) p * row_b,
                                       cudaMemcpyHostToDevice, g_s));
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
            for (auto& o : snaps) o.pos = -1;
            // (the entry's points before p: the GPU's other snapshots, the latest first - the session can still go
            //  back to them, and a later put aside keeps them)
            int j = 0;
            for (int k = (int) s.pts.size() - 1; k >= 0; --k) {
                const auto& q = s.pts[k];
                if (q.pos >= p) continue;
                if (j == si) ++j;
                if (j >= (int) snaps.size()) break;
                Snap& o = snaps[j++];
                for (size_t l = 0; l < M.V.size(); ++l) {
                    Layer& Ly = bind_visit(M, (int) l);
                    use_dev(Ly.dev);
                    for (int i = 0; i < 4; ++i)
                        CU(cudaMemcpyAsync(o.h[l * 4 + i], q.h[l * 4 + i].data(), 3 * cc[i] * 4, cudaMemcpyHostToDevice, g_s));
                    if (!full_kv(Ly)) o.kv_k[l] = q.kv_k[l], o.kv_v[l] = q.kv_v[l];
                }
                o.pos = q.pos;
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
            sn.pos = p;
            snap_copy(sn, false);   // (the convs' histories and the windows, as a snapshot of this session's)
            if (drafter) {
                if (whole) ik2::draft::load_context(drafter, s.pos, s.draft);
                else ik2::draft::load_context_prefix(drafter, s.pos, p, s.draft);
            }
            last.clear();
            if (whole) {
                hist = std::move(s.tok);
                hist_sig = std::move(s.sig);
                sc_bytes -= s.bytes;
                stash.erase(it);
            } else {
                hist.assign(s.tok.begin(), s.tok.begin() + p);
                hist_sig.assign(s.sig.begin(), s.sig.begin() + std::min((size_t) p, s.sig.size()));
            }
            std::fprintf(stderr, "session cache: took up %d tokens%s in %.0f ms; %zu sessions, %.1f GiB %s\n", p,
                         whole ? "" : (" (of " + std::to_string(s.pos) + ": the request leaves it there)").c_str(),
                         (now() - ts) * 1e3, stash.size(), sc_bytes / 1073741824.0, whole ? "left" : "kept");
            return p;
        };
        auto parse_ints = [](const std::string& t) {
            std::vector<int> v;
            for (const char* p = t.c_str(); *p;) {
                if (*p == '-' && p[1] == 0) break;
                v.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
            return v;
        };
        std::signal(SIGUSR1, on_usr1);
        // Maya's protocol (serve/server.py's StrataEngine): "GEN <max_new> [key=value ...] <ids>" in; "PP ..." per
        // prompt pass, "T <id>" per token and "DONE <generated> <prompt> <prompt_ms> <decode_ms> <stop|length|cancel>
        // 0 0 <reused>" out; "STOP" mid-request ends it at the next token (or between the prompt's passes), "QUIT"
        // ends the engine.  The tokens a request ends at: --eos, else the GGUF's eos and <|endoftext|>.
        if (eos_ids.empty()) {
            if (const auto* e = S.get("tokenizer.ggml.eos_token_id")) eos_ids.push_back((int) e->u);
            eos_ids.push_back(199999);   // (Inkling 2's <|endoftext|>)
        }
        // --drafting auto, not measured on this PC yet: each source that loaded - none, the prompt lookup, the
        // drafter, both - times greedy answers to IK2_DRAFT_IDS's requests (IK2_DRAFT_TOKENS each, 128), the
        // fastest kept (within IK2_DRAFT_TIE, 3%, of none: none) and remembered; the answers are the same whichever
        // (drafting on = off), so one load measures them all
        // (the offload path where plain decoding is lane parity: that against drafting in mode A - set_lane - and the
        //  mode of the fastest kept; the remembered choice gives every later start the same mode, so the same answers)
        const bool lane_meas = g_off_measure && g_lane && g_block && !g_offs.wstage.empty();
        auto set_lane = [&](bool on) {
            if (g_lane == on) return;
            for (auto& G : g_fgraph)   // (the tokens' graphs hold a mode's launches)
                if (G.exec) cudaGraphExecDestroy(G.exec), cudaGraphDestroy(G.graph), G.exec = nullptr, G.graph = nullptr;
            g_lane = on;
        };
        const bool meas = drafting == "auto" && draft_choice < 0 && (drafter || g_lookup) && (spec_path() || lane_meas);
        if (g_part == 1 && !(meas && g_off && g_off_draft)) draft_part_done("skip", draft_key_s, nullptr);
        if (meas || g_part == 2) {
            std::vector<std::vector<int>> reqs;
            if (const char* f = getenv("IK2_DRAFT_IDS")) {
                std::ifstream in(f);
                std::string l;
                while (std::getline(in, l))
                    if (!l.empty() && l[0] != '#') {
                        auto v = parse_ints(l);
                        if (!v.empty() && (int) v.size() + 256 < ctx) reqs.push_back(std::move(v));
                    }
            }
            if (reqs.empty() && g_part) draft_part_done("skip", draft_key_s, nullptr);
            if (reqs.empty() && lane_meas) {
                std::printf("NOTE maya-ik2: drafting off, not measured against plain decoding here (no requests to time "
                            "it on: IK2_DRAFT_IDS) - lane parity, as without a drafter; --drafting on drafts (mode A)\n");
                drafter = nullptr, g_lookup = false, g_dr_note = nullptr;
            } else if (reqs.empty()) {
                std::printf("NOTE maya-ik2: drafting on, not measured (no requests to time it on: IK2_DRAFT_IDS)\n");
            } else {
                const int gen_n = getenv("IK2_DRAFT_TOKENS") ? std::max(16, std::atoi(getenv("IK2_DRAFT_TOKENS"))) : 128;
                const double tie = getenv("IK2_DRAFT_TIE") ? std::atof(getenv("IK2_DRAFT_TIE")) : 0.03;
                // (a part run: the drafting layout's sources, or plain decoding alone on its own)
                const bool have[4] = {g_part != 1, g_lookup, drafter != nullptr, drafter && g_lookup};
                std::printf("NOTE maya-ik2: measuring this PC once, before the first answer: drafting (%zu requests, %d "
                            "tokens each, a source at a time); remembered, the next starts skip it\n", reqs.size(), gen_n);
                std::fflush(stdout);
                const double tm0 = now();
                auto trial = [&](int mode, int gen_t, double& secs) {
                    int made = 0;
                    secs = 0;
                    if (lane_meas) set_lane(mode == 0);
                    for (const auto& ids : reqs) {
                        reset();
                        int first = 0;
                        for (size_t p0 = 0; p0 < ids.size(); p0 += chunk) {
                            const int n = (int) std::min<size_t>(chunk, ids.size() - p0);
                            const bool last_c = p0 + n == ids.size();
                            std::vector<float> lo;
                            std::vector<int> ag;
                            forward(M, ids.data() + p0, n, (int) p0, false, last_c ? OutMode::kArgmax : OutMode::kNone,
                                    std::string(), lo, &ag, t_exp);
                            if (drafter) {
                                drafter_write_context(drafter, g_taps, g_taps_ld, 0, n, (int) p0);
                                if (last_c) drafter_set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
                            }
                            if (last_c) first = ag[0];
                        }
                        CU(cudaStreamSynchronize(g_s));
                        SpecCtl ctl;
                        ctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : kBlockMax;
                        ctl.use_lookup = mode == 1 || mode == 3, ctl.use_model = mode >= 2;
                        if (mode == 0) ctl.wmax = 1;   // (plain tokens only)
                        maya::spec::SuffixDrafter lk1;
                        lk1.append(ids.data(), ids.size());
                        std::vector<int> out;
                        const double t0 = now();
                        decode_greedy(M, mode >= 2 ? drafter : nullptr, first, (int) ids.size(), gen_t, ctx, ctl, lk1, out,
                                      nullptr);
                        secs += now() - t0;
                        made += (int) out.size() - 1;
                    }
                    return made / std::max(1e-9, secs);
                };
                double warm = 0, tps[4] = {-1, -1, -1, -1};
                trial(have[3] ? 3 : have[2] ? 2 : have[1] ? 1 : 0, 24, warm);   // (the windows' graphs made once, untimed)
                for (int m = 0; m < 4; ++m)
                    if (have[m]) tps[m] = trial(m, gen_n, warm);
                if (g_part) draft_part_done(g_part == 1 ? "draft" : "plain", draft_key_s, tps);
                const int best = draft_best(tps, tie);
                draft_choice = best;
                draft_remember(draft_key_s, tps, best);
                if (lane_meas) {
                    set_lane(best == 0);
                    if (best) g_offs.lane.reset();
                }
                reset();
                std::printf("NOTE maya-ik2: measured this PC once in %.0f s: drafting - %s (no drafting %.1f, the prompt "
                            "lookup %.1f, the drafter %.1f, both %.1f tokens/s)%s\n", now() - tm0, kDraftNames[best],
                            tps[0], tps[1], tps[2], tps[3],
                            !lane_meas ? "" : best ? "; plain decoding was timed in lane parity, drafting in mode A - "
                                                     "this PC decodes in mode A, at every start"
                                               : "; plain decoding was timed in lane parity, drafting in mode A - "
                                                 "this PC keeps lane parity, at every start");
            }
            if (draft_choice >= 0) {   // (the sources not chosen: off - the drafter's room stays as it was planned)
                if (draft_choice < 2) drafter = nullptr, g_dr_note = nullptr;
                if (draft_choice != 1 && draft_choice != 3) g_lookup = false;
            }
        }
        // --parallel N: the resident path on one GPU only (the offload / cache paths, two GPUs and KV streaming: one at a time)
        int ctx_s = ctx;
        size_t slot_extra = 0;
        if (g_par > 1 && !(serve_maya && g_fast && !g_off && n_gpu == 1 && !g_two.on && !g_kv_streaming && !g_tp &&
                            ctx / g_par >= 4096)) {
            std::printf("NOTE maya-ik2: --parallel %d not taken - several conversations at once run where every expert "
                        "stays in VRAM on one GPU (the resident path), with at least 4096 positions each; one at a time\n",
                        g_par);
            g_par = 1;
        }
        if (g_par > 1) {
            // (the extra slots come out of what every expert, the cache and the work buffers leave: as many
            //  conversations as that holds with kParKeep to spare - a NOTE where it is fewer than asked, not an out of
            //  memory at the start; a 3090 at 256K holds 7)
            constexpr size_t kParKeep = (size_t) 128 << 20;
            size_t fr = 0, tot = 0;
            CU(mem_info(&fr, &tot));
            const size_t per = slot_bytes(M);
            const int fit = 1 + (int) std::min<size_t>(kParMax - 1, fr > kParKeep ? (fr - kParKeep) / per : 0);
            if (fit < g_par) {
                std::printf("NOTE maya-ik2: --parallel %d: the VRAM left beside the model holds %d conversations at once "
                            "(%.2f GiB free, %.2f GiB a conversation)%s\n", g_par, fit, fr / 1073741824.0,
                            per / 1073741824.0, fit > 1 ? "" : " - one at a time");
                g_par = fit;
            }
        }
        if (g_par > 1) {
            ctx_s = ctx / g_par;
            slot_extra = slots_init(M, g_par, ctx, ctx_s);
            std::printf("parallel: %d conversations at once, %d positions each (%.2f GiB more for their rings and "
                        "convs)\n", g_par, ctx_s, slot_extra / 1073741824.0);
        }
        size_t kv_total = slot_extra;
        for (const auto& Vi : M.V) kv_total += (size_t) Vi.kv_cap * KD * kv_elem_b * 2;
        if (serve_maya) {
            // (dspark= / lookup=: the drafters this start runs - the Monitor's Speculation; drafting= the choice)
            const bool sp = (drafter || g_lookup) && spec_path();
            const char* wd = getenv("IK2_WATCHDOG_S");
            // (starts=1: GEN's starts= is read - the server's required tool call, Service.prepare)
            std::printf("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=%s ctx=%d gpus=%d dspark=%d lookup=%d "
                        "drafting=%s experts=%d parallel=%d watchdog_s=%d path=%s starts=1 think=1 lane=%d\n",
                        g_kv_fp8 ? "fp8" : "f16", ctx,
                        g_two.on ? 1 + g_n_peer : n_gpu, sp && drafter ? 1 : 0, sp && g_lookup ? 1 : 0, drafting.c_str(),
                        c.n_layer * c.E, g_par, wd && *wd ? std::max(0, std::atoi(wd)) : 600,
                        g_fast ? "resident" : g_off ? "offload" : "cache", g_off && g_lane ? 1 : 0);
            // what fills each GPU (the Monitor's map): the dense weights, the experts' pool, the K / V cache
            // (two GPUs, the split: GPU 1 holds only its experts - g_two's own bytes; more: each one's)
            for (int d = 0; d < (g_two.on ? 1 + g_n_peer : n_gpu); ++d) {
                const bool peer = g_two.on && d >= 1;
                const int pd = peer ? g_peer[d - 1].dev : d;
                if (!peer) use_dev(d);
                else CU(cudaSetDevice(pd));
                size_t fr = 0, tot = 0;
                CU(mem_info(&fr, &tot));
                char pci[32] = "-";
                cudaDeviceGetPCIBusId(pci, sizeof pci, pd);
                size_t kv_d = d == 0 ? slot_extra : 0, kv_ram = 0;
                if (!peer) kv_d += kv_vram(d, &kv_ram);
                // (GPU 0's: the drafter - its head's FP16 copy, its own weights and context rows, the taps it reads -
                //  and the verify window's records and staging; the offload path's staging with one token's buffers)
                const VramParts V = !peer && d < 16 ? g_vparts[d] : VramParts{};
                size_t dr_b = 0, act_b = V.act, win_b = V.window;
                if (!peer && d == 0) {
                    dr_b = (g_draft_head16 ? (size_t) c.n_rows * c.C * 2 : g_x3_hq8 ? (size_t) c.n_rows * (c.C + c.C / 16) : 0) +
                           (drafter && g_drem.dev < 0 ? ik2::draft::bytes(drafter) : 0) +
                           (g_taps ? (size_t) (g_final_tap + 1) * g_taps_ld * c.C * 4 : 0);
                    for (const auto& st : g_offs.stage) act_b += (size_t) st.n * (st.sb + 8) + 4;
                    for (const auto& st : g_offs.wstage) win_b += (size_t) st.n * (st.sb + 8) + 4;
                }
                std::printf("VRAM dev=%d pci=%s total=%zu free=%zu weights=%zu kv=%zu kv_ram=%zu pool=%zu act=%zu "
                            "prompt=%zu drafter=%zu window=%zu\n", pd, pci, tot, fr,
                            V.measured ? V.weights : n_gpu == 1 && d == 0 ? g_dense_bytes : (size_t) 0, kv_d, kv_ram,
                            peer ? g_peer[d - 1].bytes : g_dev[d].EC.total_bytes(), act_b, V.prompt, dr_b, win_b);
            }
            use_dev(0);
            if (abl::loaded)   // (--ablate: GEN ablate=0|1 turns its projection off / on for a request)
                std::printf("INFO ablate=1 ablate_default=%d\n", abl::dflt ? 1 : 0);
            // (the split's GPU 1 was made current above without use_dev: back to GPU 0 - else the first request's
            //  launches met GPU 1's context, "invalid resource handle": two GPUs through the server since v1.1.74)
            if (g_two.on) CU(cudaSetDevice(0));
            if (g_par > 1) std::printf("READY %d stop multi=%d\n", ctx_s, g_par);
            else std::printf("READY %d stop\n", ctx);
        } else {
            std::printf("@READY ctx %d\n", ctx);
        }
        std::fflush(stdout);
        // stdin on a thread: a STOP while a request runs is seen at once (the request loop looks at g_cancel)
        // (static: the reader thread is detached and may outlive this scope at QUIT)
        static std::mutex in_m;
        static std::condition_variable in_cv;
        static std::deque<std::string> in_q;
        static bool in_eof = false;
        static std::atomic<bool> busy{false};
        std::thread([]() {
            std::string l;
            while (std::getline(std::cin, l)) {
                if ((l == "STOP" || l.rfind("STOP ", 0) == 0) && g_par == 1) {   // (--parallel: the loop's, by rid)
                    if (busy) g_cancel = 1;
                    continue;
                }
                std::lock_guard<std::mutex> lk(in_m);
                in_q.push_back(l);
                in_cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(in_m);
            in_eof = true;
            in_cv.notify_one();
        }).detach();
        auto next_line = [&](std::string& l) {
            std::unique_lock<std::mutex> lk(in_m);
            if (!g_keep_key.empty() && !g_lane && g_offs.keep && g_tier_h_picks >= 0 && g_tier_h_picks < 1) {
                // (the bus-fetch mode with its kept experts: what a token really fetched of the estimate's misses,
                //  once 256 tokens' picks are counted - kept for the next start's choice)
                k::OffCount oc{};
                CU(cudaMemcpyAsync(&oc, g_offs.cnt, sizeof oc, cudaMemcpyDeviceToHost, g_s));
                CU(cudaStreamSynchronize(g_s));
                if (oc.picks >= (unsigned long long) 256 * c.K * M.V.size()) {
                    const float f = (float) std::min(2.0, std::max(0.01, (double) oc.fetched / (double) oc.picks /
                                                                             (1.0 - g_tier_h_picks)));
                    if (g_keep_wrote < 0 || std::fabs(f - g_keep_wrote) > 0.05f * g_keep_wrote) keep_write(g_keep_key, f), g_keep_wrote = f;
                }
            }
            if (g_hot.on && g_par == 1) {   // (IK2_HOT: the last line's picks counted, swaps until the next one comes)
                if (g_hot.t_line > 0) g_hot.last_req_s = now() - g_hot.t_line, g_hot.fresh = true;
                if (!in_eof) {   // (a line waiting already: the minimum's swaps, then that line)
                    lk.unlock();
                    hot_idle(M, [&] {
                        std::lock_guard<std::mutex> g(in_m);
                        return !in_q.empty() || in_eof;
                    });
                    lk.lock();
                }
            }
            in_cv.wait(lk, [&] { return !in_q.empty() || in_eof; });
            if (in_q.empty()) return false;
            l = std::move(in_q.front());
            in_q.pop_front();
            g_hot.t_line = now();
            return true;
        };
        // STAT's expert tiers and K / V figures (the Monitor's "Where the experts live", Throughput and Context): the
        // experts in VRAM and in RAM (count, GB), the share of the picks VRAM held and those a token fetched from RAM or
        // ran on the CPU lane since the last reading; the positions held, the cache's size
        // GPU 0's offload counters with the split's own fetches folded in: GPU 0 counts every pick, and a pick another
        // GPU took from RAM (IK2_SPLIT_FETCH's peers, IK2_PART's parts - kHeldElsewhere / kFetchHere in its table)
        // as held - those picks (theirs less the ones found in their staging) move from held to fetched
        auto off_now = [&]() -> k::OffCount {
            k::OffCount oc{};
            CU(cudaMemcpyAsync(&oc, g_offs.cnt, sizeof oc, cudaMemcpyDeviceToHost, g_s));
            CU(cudaStreamSynchronize(g_s));
            auto fold = [&](const k::OffCount* d, int dev) {
                if (!d) return;
                k::OffCount a{};
                CU(cudaSetDevice(dev));
                CU(cudaMemcpy(&a, d, sizeof a, cudaMemcpyDeviceToHost));
                const unsigned long long took = a.picks > a.stage ? a.picks - a.stage : 0;
                oc.tier -= std::min(oc.tier, took);
                oc.fetched += a.fetched, oc.bytes += a.bytes;
            };
            if (g_mpart.on) fold(g_mpart.g0.cnt, 0);
            for (int q = 0; g_pfetch && q < g_n_peer; ++q) fold(g_peer[q].cnt, g_peer[q].dev);
            CU(cudaSetDevice(g_cur));
            return oc;
        };
        k::OffCount oc_prev{};
        double ec_h_prev = ec_sum([](ExpertCache& e) { return e.hits; });
        double ec_m_prev = ec_sum([](ExpertCache& e) { return e.misses; });
        auto tier_kv = [&](int toks, long long kv_used) -> std::string {
            int nv = 0;
            double vb = 0;
            for (auto& D : g_dev) {
                for (int v : D.EC.loc) nv += v >= 0;
                vb += (double) D.EC.total_bytes();
            }
            for (int p = 0; g_two.on && p < g_n_peer; ++p) nv += g_peer[p].n_exp, vb += (double) g_peer[p].bytes;
            nv = std::min(nv, c.n_layer * c.E);
            double hit = 1, fetch = 0, cpu = 0;
            if (g_off) {
                const k::OffCount oc = off_now();
                const double p = (double) (oc.picks - oc_prev.picks);
                if (p > 0)
                    hit = std::min(1.0, std::max(0.0, ((double) oc.tier - (double) oc_prev.tier + (double) oc.stage -
                                                       (double) oc_prev.stage) / p));
                if (toks > 0) fetch = (double) (oc.fetched - oc_prev.fetched) / toks, cpu = (double) (oc.cpu - oc_prev.cpu) / toks;
                oc_prev = oc;
            } else if (!g_fast) {
                const double h = ec_sum([](ExpertCache& e) { return e.hits; });
                const double m = ec_sum([](ExpertCache& e) { return e.misses; });
                if (h + m > ec_h_prev + ec_m_prev) hit = (h - ec_h_prev) / (h + m - ec_h_prev - ec_m_prev);
                if (toks > 0) fetch = (m - ec_m_prev) / toks;
                ec_h_prev = h, ec_m_prev = m;
            }
            char b[400];
            std::snprintf(b, sizeof b, "vram_used=%d ram_used=%d vram_gb=%.2f ram_gb=%.2f vram_hit=%.4f ram_fetch=%.2f "
                          "cpu=%.2f disk=0 promo=0 kv_used=%lld kv_cap=%d kv_gb=%.2f", nv, c.n_layer * c.E - nv, vb / 1e9,
                          std::max(0.0, (double) g_exp_bytes - vb) / 1e9, hit, fetch, cpu, kv_used, ctx, kv_total / 1e9);
            return std::string(b);
        };
        // a request's expert picks found in VRAM and all of them, as counters (DONE's last two fields: the differences)
        auto pick_counts = [&](int decoded, unsigned long long& h, unsigned long long& n) {
            if (g_off) {
                const k::OffCount oc = off_now();
                h = oc.tier + oc.stage, n = oc.picks;
            } else if (g_fast) {
                h = n = (unsigned long long) decoded * c.n_visit * c.K;
            } else {
                h = (unsigned long long) ec_sum([](ExpertCache& e) { return e.hits; });
                n = h + (unsigned long long) ec_sum([](ExpertCache& e) { return e.misses; });
            }
        };
        if (serve_maya) watchdog_start();
        if (g_par > 1) {
            // ---- --parallel N: requests tagged rid=<id> ("T <rid> <id>", "PP <rid> ...", "DONE <rid> ...", "ERR <rid>
            // ..."), "STOP <rid>" ends one.  Arrival order: a request takes a free conversation as it comes (the one
            // whose kept tokens it shares the most of, else the longest unused); each turn the earliest one still
            // reading its prompt runs one pass of it (the same passes as alone), then every writing one's next token
            // in one step.  Drafting is off (a drafter's state is one conversation's).
            struct Req {
                int rid = 0;
                std::vector<int> ids;
                std::vector<uint64_t> sig;
                Pictures img;
                int max_new = 0, top_k = 0;
                double temp = 0, top_p = 1;
                std::mt19937_64 rng;
                int slot = -1, phase = 0;   // 1: reading its prompt, 2: writing
                bool abl = false;           // --ablate: this request projects the direction out (GEN ablate=, else the default)
                size_t p0 = 0;
                int cached = 0, n_out = 0, tok = -1;
                double t0 = 0, t1 = 0;
                bool cancel = false;
                Starts starts;   // (GEN's starts=: the answer's opening)
                ThinkCut tc;     // (GEN's think_*: the thinking budget)
            };
            struct SlotH {
                std::vector<int> hist;
                std::vector<uint64_t> sig;
                std::vector<float> last;
                double used = 0;
                bool busy = false;
                bool abl = false;   // (--ablate: the setting its kept state was read with)
            };
            std::vector<SlotH> sh(g_par);
            std::deque<Req> waiting;
            std::list<Req> act;
            std::mt19937_64 rng_g(1234);
            bool quit = false;
            auto slot_reset = [&](int s) {
                bind_slot(M, s);
                for (int vis = 0; vis < (int) M.V.size(); ++vis) {
                    Layer& Ly = bind_visit(M, vis);
                    use_dev(Ly.dev);
                    CU(cudaMemsetAsync(Ly.h_k, 0, 3 * KD * 4, g_s));
                    CU(cudaMemsetAsync(Ly.h_v, 0, 3 * KD * 4, g_s));
                    CU(cudaMemsetAsync(Ly.h_attn, 0, 3 * C * 4, g_s));
                    CU(cudaMemsetAsync(Ly.h_mlp, 0, 3 * C * 4, g_s));
                }
                for (auto& sn : snaps)
                    if (sn.slot == s) sn.pos = -1;
                sh[s].hist.clear(), sh[s].sig.clear(), sh[s].last.clear();
            };
            auto sample = [&](Req& r, std::vector<std::pair<float, int>>& cd) -> int {   // (as the one-at-a-time loop's)
                const int kk = std::min((int) cd.size(), r.top_k > 0 ? std::min(r.top_k, kCandK) : kCandK);
                std::partial_sort(cd.begin(), cd.begin() + kk, cd.end(),
                                  [](const std::pair<float, int>& a2, const std::pair<float, int>& b2) {
                                      return a2.first > b2.first || (a2.first == b2.first && a2.second < b2.second);
                                  });
                std::vector<double> pr(kk);
                double z = 0;
                for (int j = 0; j < kk; ++j) z += (pr[j] = std::exp((cd[j].first - cd[0].first) / r.temp));
                double acc = 0;
                int keep = kk;
                for (int j = 0; j < kk; ++j) {
                    acc += pr[j] / z;
                    if (acc >= r.top_p) {
                        keep = j + 1;
                        break;
                    }
                }
                double zk = 0;
                for (int j = 0; j < keep; ++j) zk += pr[j];
                double u = std::uniform_real_distribution<double>(0, zk)(r.rng);
                for (int j = 0; j < keep; ++j) {
                    u -= pr[j];
                    if (u <= 0) return cd[j].second;
                }
                return cd[keep - 1].second;
            };
            auto pick_last = [&](Req& r, const std::vector<float>& lg) -> int {
                if (r.temp <= 0) return (int) (std::max_element(lg.begin(), lg.begin() + c.n_vocab) - lg.begin());
                std::vector<std::pair<float, int>> cd(c.n_vocab);
                for (int v = 0; v < c.n_vocab; ++v) cd[v] = {lg[v], v};
                return sample(r, cd);
            };
            auto done_line = [&](Req& r, const char* reason) {
                const double tn = now();
                const unsigned long long picks = (unsigned long long) r.n_out * c.n_visit * c.K;
                std::printf("DONE %d %d %zu %.1f %.1f %s 0 0 %d %llu %llu\n", r.rid, r.n_out, r.ids.size(),
                            ((r.phase == 2 ? r.t1 : tn) - r.t0) * 1e3, r.phase == 2 ? (tn - r.t1) * 1e3 : 0.0, reason,
                            r.cached, picks, picks);
                if (r.slot >= 0) sh[r.slot].busy = false, sh[r.slot].used = tn;
            };
            // the prompt read: its kept state saved (the conversation's next turn goes back to it), its first token
            auto prompt_done = [&](Req& r) {
                SlotH& S = sh[r.slot];
                if ((size_t) r.cached < r.ids.size()) {
                    S.hist = r.ids, S.sig = r.sig;
                    Snap& sn = snaps[snap_next];
                    snap_next = (snap_next + 1) % (int) snaps.size();
                    sn.pos = (int) S.hist.size(), sn.slot = r.slot;
                    bind_slot(M, r.slot);
                    snap_copy(sn, true);
                }
                r.t1 = now();
                r.phase = 2;
                if (r.starts.on()) {   // (an opening: the first token among its sequences')
                    const std::vector<int> o = r.starts.opts();
                    std::vector<std::pair<float, int>> cd;
                    if (o.size() > 1)
                        for (int t : o) cd.push_back({S.last[t], t});
                    r.tok = pick_among(o, cd, r.temp,
                                       [&](std::vector<std::pair<float, int>>& x) { return sample(r, x); });
                } else {
                    r.tok = pick_last(r, S.last);
                }
                r.starts.took(r.tok);
            };
            auto admit = [&](Req&& rq) {
                int s = -1;
                size_t bestL = 0;
                for (int i = 0; i < g_par; ++i) {
                    if (sh[i].busy) continue;
                    size_t L = 0;
                    const auto& H = sh[i].hist;
                    while (sh[i].abl == rq.abl && L < H.size() && L < rq.ids.size() && H[L] == rq.ids[L] &&
                           (L < sh[i].sig.size() ? sh[i].sig[L] : 0) == rq.sig[L])   // (another setting's cache: no prefix)
                        ++L;
                    if (s < 0 || L > bestL || (L == bestL && sh[i].used < sh[s].used)) s = i, bestL = L;
                }
                act.push_back(std::move(rq));
                Req& r = act.back();
                r.slot = s;
                sh[s].busy = true;
                bind_slot(M, s);
                SlotH& S = sh[s];
                if (abl::loaded) abl::on[s] = r.abl, S.abl = r.abl;   // (the slot's conversation from here on)
                size_t L = bestL;
                if (L < S.hist.size() || L == r.ids.size()) {
                    int best = -1;
                    for (int i = 0; i < (int) snaps.size(); ++i)
                        if (snaps[i].slot == s && snaps[i].pos >= 0 && snaps[i].pos <= (int) L &&
                            snaps[i].pos < (int) r.ids.size() && (best < 0 || snaps[i].pos > snaps[best].pos))
                            best = i;
                    if (L == S.hist.size() && L == r.ids.size() && !S.last.empty()) {
                        // (the same tokens again: the last logits answer)
                    } else if (best >= 0) {
                        const int sp = snaps[best].pos;
                        snap_copy(snaps[best], false);
                        for (auto& sn : snaps)
                            if (sn.slot == s && sn.pos > sp) sn.pos = -1;
                        S.hist.resize(sp);
                        if (S.sig.size() > (size_t) sp) S.sig.resize(sp);
                        S.last.clear();
                        L = sp;
                    } else {
                        slot_reset(s), L = 0;
                    }
                }
                r.cached = (int) L, r.p0 = L, r.t0 = now(), r.phase = 1;
                if (L == r.ids.size()) prompt_done(r);
            };
            auto take = [&](const std::string& l) {   // one input line
                std::istringstream in(l);
                std::string cmd;
                in >> cmd;
                if (cmd == "QUIT") {
                    quit = true;
                    return;
                }
                if (cmd == "STOP") {   // "STOP <rid>": that request; "STOP": every one
                    std::string w;
                    const bool all = !(in >> w);
                    const int rid = all ? -1 : std::atoi(w.c_str());
                    for (auto& r : act)
                        if (all || r.rid == rid) r.cancel = true;
                    for (auto it = waiting.begin(); it != waiting.end();)
                        if (all || it->rid == rid) {
                            std::printf("DONE %d 0 %zu 0 0 cancel 0 0 0 0 0\n", it->rid, it->ids.size());
                            it = waiting.erase(it);
                        } else {
                            ++it;
                        }
                    return;
                }
                const bool geni = cmd == "GENI";
                if (cmd != "GEN" && !geni) return;
                lane_tune_break();   // (a request's start)
                Req r;
                r.abl = abl::loaded && abl::dflt;   // (--ablate: GEN ablate= overrides)
                std::string w, ids_s, emb_path;
                long long seed = -1;
                in >> r.max_new;
                while (in >> w) {
                    const size_t eq = w.find('=');
                    if (eq == std::string::npos) {
                        if (geni && emb_path.empty() && ids_s.empty() && w.find_first_not_of("0123456789,-") != std::string::npos)
                            emb_path = w;
                        else
                            ids_s = w;
                        continue;
                    }
                    const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
                    if (k == "temperature") r.temp = std::atof(v.c_str());
                    else if (k == "top_p") r.top_p = std::atof(v.c_str());
                    else if (k == "top_k") r.top_k = std::atoi(v.c_str());
                    else if (k == "seed") seed = std::atoll(v.c_str());
                    else if (k == "rid") r.rid = std::atoi(v.c_str());
                    else if (k == "starts") r.starts.parse(v, c.n_vocab);
                    else if (think_key(r.tc, k, v, c.n_vocab)) {}
                    else if (k == "ablate") r.abl = abl::loaded && std::atoi(v.c_str()) != 0;
                }
                r.ids = parse_ints(ids_s);
                r.rng.seed(seed >= 0 ? (uint64_t) seed : rng_g());
                if (r.ids.empty() || (int) r.ids.size() + r.max_new > ctx_s) {
                    std::printf("ERR %d %s\nDONE %d 0 %zu 0 0 cancel 0 0 0 0 0\n", r.rid,
                                r.ids.empty() ? "an empty prompt" :
                                    ("the prompt and max_tokens pass the context (" + std::to_string(ctx_s) + ")").c_str(),
                                r.rid, r.ids.size());
                    return;
                }
                r.sig.assign(r.ids.size(), 0);
                if (!emb_path.empty()) {
                    const std::string err = load_pictures(emb_path, r.ids, image_token, c.C, r.img, r.sig);
                    if (!err.empty()) {
                        std::printf("ERR %d %s\nDONE %d 0 %zu 0 0 cancel 0 0 0 0 0\n", r.rid, err.c_str(), r.rid,
                                    r.ids.size());
                        return;
                    }
                }
                waiting.push_back(std::move(r));
            };
            const int par_decode_pct = getenv("IK2_PAR_DECODE_PCT")
                ? std::clamp(std::atoi(getenv("IK2_PAR_DECODE_PCT")), 0, 90) : 0;
            uint64_t steps = 0;
            int stat_tok = 0;
            double stat_t = now();
            while (!quit) {
                {   // the input: wait for it when nothing runs, else take what came
                    std::unique_lock<std::mutex> lk(in_m);
                    if (act.empty() && waiting.empty()) in_cv.wait(lk, [&] { return !in_q.empty() || in_eof; });
                    if (in_q.empty() && in_eof && act.empty() && waiting.empty()) break;
                    std::vector<std::string> got(in_q.begin(), in_q.end());
                    in_q.clear();
                    lk.unlock();
                    for (const auto& l : got)
                        if (!quit) take(l);
                }
                if (quit) {
                    pop_dump();
                    break;
                }
                int n_busy = 0;
                for (const auto& S : sh) n_busy += S.busy;
                while (!waiting.empty() && n_busy < g_par) {
                    Req r = std::move(waiting.front());
                    waiting.pop_front();
                    admit(std::move(r));
                    ++n_busy;
                }
                g_wd_busy = !act.empty();
                if (act.empty()) {
                    std::fflush(stdout);
                    continue;
                }
                // a reader stopped: nothing of its prompt is kept
                for (auto it = act.begin(); it != act.end();) {
                    if (it->phase == 1 && it->cancel) {
                        slot_reset(it->slot);
                        done_line(*it, "cancel");
                        it = act.erase(it);
                    } else {
                        ++it;
                    }
                }
                // one prompt pass: the earliest reader's (act is in arrival order)
                bool did_prefill = false;
                double prefill_s = 0.0;
                for (auto& r : act) {
                    if (r.phase != 1) continue;
                    bind_slot(M, r.slot);
                    const int n = (int) std::min<size_t>(chunk, r.ids.size() - r.p0);
                    const bool last_c = r.p0 + n == r.ids.size();
                    std::vector<float> lo;
                    beat("a prompt pass (--parallel)");
                    const double pf_t0 = now();
                    std::swap(g_img, r.img);
                    forward(M, r.ids.data() + r.p0, n, (int) r.p0, false, last_c ? OutMode::kLogits : OutMode::kNone,
                            std::string(), lo, nullptr, t_exp);
                    std::swap(g_img, r.img);
                    prefill_s = now() - pf_t0;
                    did_prefill = true;
                    if (last_c) sh[r.slot].last = std::move(lo);
                    r.p0 += n;
                    const double ms = (now() - r.t0) * 1e3;
                    std::printf("PP %d %zu %zu %.0f %.1f %d\n", r.rid, r.p0, r.ids.size(), ms,
                                (r.p0 - r.cached) / std::max(1e-3, ms / 1e3), r.cached);
                    if (last_c) prompt_done(r);
                    break;
                }
                bool still_reading = false;
                if (did_prefill) {
                    for (const auto& r : act)
                        if (r.phase == 1) {
                            still_reading = true;
                            break;
                        }
                }
                // IK2_PAR_DECODE_PCT: give the active writers a time-budgeted share of the GPU after each prompt pass
                // so a long prompt read does not starve decoding to 1 token per pass (0: one step per pass, as before)
                const double decode_budget = (did_prefill && par_decode_pct > 0 && still_reading)
                    ? prefill_s * (double) par_decode_pct / (double) (100 - par_decode_pct)
                    : 0.0;
                const double decode_t0 = now();
                // the writers: each one's token out, then the next of those going on in one step
                for (;;) {
                    std::vector<Req*> rows;
                    for (auto& r : act)
                        if (r.phase == 2) rows.push_back(&r);
                    std::sort(rows.begin(), rows.end(), [](const Req* a, const Req* b) { return a->slot < b->slot; });
                    std::vector<Req*> go;
                    for (Req* r : rows) {
                        if (r->cancel || r->max_new <= 0) {
                            done_line(*r, r->cancel ? "cancel" : "length");
                            r->phase = 3;
                            continue;
                        }
                        ++r->n_out;
                        std::printf("T %d %d\n", r->rid, r->tok);
                        if (r->tc.saw(r->tok)) r->tc.close(r->starts);   // (the thinking budget: forced on from here)
                        if (std::find(eos_ids.begin(), eos_ids.end(), r->tok) != eos_ids.end()) {
                            done_line(*r, "stop");
                            r->phase = 3;
                        } else if (r->n_out >= r->max_new) {
                            done_line(*r, "length");
                            r->phase = 3;
                        } else {
                            go.push_back(r);
                        }
                    }
                    if (!go.empty()) {
                        const int T = (int) go.size();
                        int tk[kParMax], ps[kParMax], sl[kParMax], am[kParMax];
                        bool cand = false;
                        for (int t = 0; t < T; ++t) {
                            tk[t] = go[t]->tok, ps[t] = (int) sh[go[t]->slot].hist.size(), sl[t] = go[t]->slot;
                            cand = cand || go[t]->temp > 0 || (go[t]->starts.on() && go[t]->starts.opts().size() > 1);
                        }
                        beat("a decode step (--parallel, the conversations' tokens together)");
                        par_step(M, T, tk, ps, sl, cand, am);
                        for (int t = 0; t < T; ++t) {
                            Req& r = *go[t];
                            sh[r.slot].hist.push_back(r.tok);
                            if (r.starts.on()) {   // (an opening: among its tokens, from this step's candidates)
                                const std::vector<int> o = r.starts.opts();
                                std::vector<std::pair<float, int>> cd;
                                if (o.size() > 1) par_cands(M, t, cd);
                                r.tok = pick_among(o, cd, r.temp,
                                                   [&](std::vector<std::pair<float, int>>& x) { return sample(r, x); });
                            } else if (r.temp <= 0) {
                                r.tok = am[t];
                            } else {
                                std::vector<std::pair<float, int>> cd;
                                par_cands(M, t, cd);
                                r.tok = sample(r, cd);
                            }
                            r.starts.took(r.tok);
                        }
                        stat_tok += T;
                        if (++steps % 16 == 0) {
                            long long held = 0;
                            for (const auto& S : sh) held += (long long) S.hist.size();
                            const double tn = now();
                            std::printf("STAT tok_s=%.1f ms_tok=%.2f active=%d %s\n", stat_tok / std::max(1e-9, tn - stat_t),
                                        stat_tok ? (tn - stat_t) * 1e3 / stat_tok * T : 0.0, T,
                                        tier_kv(stat_tok, held).c_str());
                            stat_tok = 0, stat_t = tn;
                        }
                    }
                    act.remove_if([](const Req& r) { return r.phase == 3; });
                    std::fflush(stdout);
                    if (decode_budget <= 0.0 || go.empty() || now() - decode_t0 >= decode_budget) break;
                    {
                        std::unique_lock<std::mutex> lk(in_m);
                        if (!in_q.empty()) {
                            std::vector<std::string> got(in_q.begin(), in_q.end());
                            in_q.clear();
                            lk.unlock();
                            for (const auto& l : got)
                                if (!quit) take(l);
                        }
                    }
                    if (quit) {
                        pop_dump();
                        break;
                    }
                }
                g_wd_busy = !act.empty();
            }
            g_cpu.reset();
            g_offs.lane.reset();
            std::fflush(stdout);
            std::_Exit(0);   // (QUIT: out at once - the OS frees the pinned runs and the driver's state; a full teardown took >30 s)
        }
        std::string line;
        std::mt19937_64 rng(1234);
        // speculative decoding (--draft, the resident path): the controller decides each step; IK2_DRAFT_WIDTH the
        // widest window, IK2_DRAFT_ADAPT=0 always that wide
        SpecCtl sctl;
        const bool spec_on = (drafter || g_lookup) && spec_path();
        sctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : kBlockMax;
        sctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        sctl.use_model = drafter != nullptr, sctl.use_lookup = g_lookup;
        sctl.conf_on = sctl.conf_on && sctl.adapt && drafter && g_drem.dev < 0 && ik2::draft::gives_conf(drafter);
        if (const char* lf = getenv("IK2_SPEC_LOG"); lf && *lf) g_spec_log = std::fopen(lf, "a");
        if (g_spec_log) std::setvbuf(g_spec_log, nullptr, _IOLBF, 0);
        static maya::spec::SuffixDrafter lk;   // (the prompt lookup: a request's tokens so far)
        while (next_line(line)) {
            std::istringstream in(line);
            std::string cmd, stops_s, ids_s, emb_path;
            int max_new = 0, top_k = 0, spec_key = 0, abl_key = -1;   // (abl_key: GEN ablate=0|1, -1 as started)
            double temp = 0, top_p = 1;
            long long seed = -1;
            in >> cmd;
            if (cmd == "QUIT") {
                pop_dump();
                break;
            }
            // GENI: GEN with the request's pictures - "GENI <max_new> [key=value ...] <pictures file> <ids>", the file
            // the image encoder's rows (SVE1 records back to back), one row an image token of the ids in order
            const bool geni = cmd == "GENI";
            if (cmd != "GEN" && !geni) {   // (Maya's PAUSE / WRAP and the like: not offered in READY, so not sent)
                if (!serve_maya) {
                    std::printf("@END error unknown_command 0 0 0 0\n");
                    std::fflush(stdout);
                }
                continue;
            }
            lane_tune_break();   // (a request's start)
            std::vector<int> stops;
            Starts starts;   // (GEN's starts=: the answer's opening, one of these sequences)
            ThinkCut tc;     // (GEN's think_*: the thinking budget, closed in the decode)
            if (serve_maya) {
                in >> max_new;
                std::string w;
                while (in >> w) {
                    const size_t eq = w.find('=');
                    if (eq == std::string::npos) {
                        if (geni && emb_path.empty() && ids_s.empty() && w.find_first_not_of("0123456789,-") != std::string::npos)
                            emb_path = w;   // (the pictures' file comes before the ids)
                        else
                            ids_s = w;
                        continue;
                    }
                    const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
                    if (k == "temperature") temp = std::atof(v.c_str());
                    else if (k == "top_p") top_p = std::atof(v.c_str());
                    else if (k == "top_k") top_k = std::atoi(v.c_str());
                    else if (k == "seed") seed = std::atoll(v.c_str());
                    else if (k == "spec") spec_key = std::atoi(v.c_str());   // (1: no drafting; 2 .. 8: the widest window)
                    else if (k == "starts") starts.parse(v, c.n_vocab);
                    else if (think_key(tc, k, v, c.n_vocab)) {}
                    else if (k == "ablate") abl_key = std::atoi(v.c_str()) != 0 ? 1 : 0;   // (--ablate: this request's)
                }
                stops = eos_ids;
            } else {
                in >> max_new >> temp >> top_p >> seed >> stops_s >> ids_s;
                stops = parse_ints(stops_s);
            }
            const std::vector<int> ids = parse_ints(ids_s);
            if (ids.empty() || (int) ids.size() + max_new > ctx) {
                if (serve_maya)
                    std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0 0 0\n",
                                ids.empty() ? "an empty prompt" :
                                    ("the prompt and max_tokens pass the context (" + std::to_string(ctx) + ")").c_str(),
                                ids.size());
                else
                    std::printf("@END error %s %zu 0 0 0\n", ids.empty() ? "empty_prompt" : "context_length", ids.size());
                std::fflush(stdout);
                continue;
            }
            g_img.clear();
            std::vector<uint64_t> sig(ids.size(), 0);
            if (!emb_path.empty()) {
                const std::string err = load_pictures(emb_path, ids, image_token, c.C, g_img, sig);
                if (!err.empty()) {
                    g_img.clear();
                    std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0 0 0\n", err.c_str(), ids.size());
                    std::fflush(stdout);
                    continue;
                }
            }
            busy = true;
            g_wd_busy = true;
            beat("the request's start (its kept state)");
            if (seed >= 0) rng.seed((uint64_t) seed);
            const uint64_t req_salt = rng();   // (the request's noise for its windows' tokens: its seed's, or a new one)
            g_cancel = 0;
            // (drafting for this request: spec=1 asks for none; the prompt lookup's history its tokens; the Monitor's
            //  figures - STAT draft_acc / draft_off, DONE's kept and offered - this request's drafts)
            const bool req_spec = spec_on && spec_key != 1;
            const int req_wmax = spec_key >= 2 ? std::min(spec_key, kBlockMax) : kBlockMax;
            const uint64_t kept0 = sctl.kept(), offered0 = sctl.offered();
            uint64_t req_rounds = 0;
            double req_draft_s = 0, req_verify_s = 0;
            // (the drafter's block in use: its drafts and their probabilities, the position of its anchor, the
            //  position its next step is at, the seconds it saved so far)
            struct {
                bool live = false, judge = false;   // (judge: its balance counts - a plain token's time was known)
                int P = 0, n = 0, next = -1;
                int dr[kBlockMax] = {};
                float cf[kBlockMax] = {};
                double net = 0;
            } blk;
            // (the drafter's context rows of plain tokens: their taps kept and the rows written together before
            //  the drafter's next block or window - a row alone is some 45 short launches, about 2% of a
            //  token's time on a Radeon 8065S, which a resting drafter paid at every token)
            static constexpr int kDefer = 128;
            static float* def_taps = nullptr;
            int def_n = 0, def_pos = 0;
            auto def_flush = [&] {
                if (!def_n) return;
                drafter_write_context(drafter, def_taps, kDefer, 0, def_n, def_pos);
                drafter_set_f_rnn(drafter, def_taps, kDefer, def_n - 1);
                def_n = 0;
            };
            const bool blk_on = g_draft_reuse >= 2 || (g_draft_reuse == 1 && temp <= 0);
            auto blk_end = [&] {
                if (blk.live && blk.judge && blk_on) sctl.block_done(blk.net);
                blk.live = false;
            };
            if (g_spec_log) std::fprintf(g_spec_log, "R temp=%g spec=%d conf=%d\n", temp, req_spec ? 1 : 0, sctl.conf_on ? 1 : 0);
            static bool spec_log_live[2] = {false, false};
            if (req_spec) {
                lk.reset();
                lk.append(ids.data(), ids.size());
                sctl.begin((int) ids.size());
            }
            int stat_n = 0;      // (the tokens and the time at the last STAT: its rate the interval's)
            double stat_t = 0, stat_t0 = 0;   // (stat_t0: the first answer token's time)
            auto stat_line = [&](int made, double t_now) {
                const double dt = t_now - stat_t;
                const int dn = made - stat_n;
                std::string dr;
                if (req_spec) {
                    char b[160];
                    std::snprintf(b, sizeof b, " draft_acc=%llu draft_off=%llu draft_rounds=%llu draft_ms=%.1f verify_ms=%.1f",
                                  (unsigned long long) (sctl.kept() - kept0),
                                  (unsigned long long) (sctl.offered() - offered0), (unsigned long long) req_rounds,
                                  req_draft_s * 1e3, req_verify_s * 1e3);
                    dr = b;
                }
                // (a reading right after the last - the answer's stop token just after a window's STAT: one token in
                //  microseconds - says nothing of the rate: the answer's own since its first token instead)
                const bool brief = dt < 0.25 && made > 0 && t_now > stat_t0;
                const double rt = brief ? made / (t_now - stat_t0) : dt > 0 && dn > 0 ? dn / dt : 0.0;
                std::printf("STAT tok_s=%.1f ms_tok=%.2f active=1 %s%s\n", rt, rt > 0 ? 1e3 / rt : 0.0,
                            tier_kv(dn, (long long) hist.size()).c_str(), dr.c_str());
                stat_n = made, stat_t = t_now;
            };
            size_t L = 0;   // (a picture's position is the same only with the same rows: its hash beside its token)
            if (abl::loaded) {   // (--ablate: the conversation's setting; the state kept was read with one - the other starts over)
                const bool want = abl_key >= 0 ? abl_key != 0 : abl::dflt;
                if (want != abl::on[g_slot_cur]) reset();
                abl::on[g_slot_cur] = want;
            }
            auto hsig = [&](size_t i) { return i < hist_sig.size() ? hist_sig[i] : (uint64_t) 0; };
            while (L < hist.size() && L < ids.size() && hist[L] == ids[L] && hsig(L) == sig[L]) ++L;
            if (sc_budget && !stash.empty()) {
                // what the session on the GPU gives this request (a continuation, or a snapshot to go back to)
                // against the cached session it starts with: the longer one goes on
                size_t here = 0;
                if (L == hist.size()) {
                    here = L;
                } else {
                    for (const auto& sn : snaps)
                        if (sn.pos >= 0 && sn.pos <= (int) L && sn.pos < (int) ids.size()) here = std::max(here, (size_t) sn.pos);
                }
                const auto [it, sp] = stash_find(ids, sig);
                if (it != stash.end() && (size_t) sp > here) {
                    it->used = ++sc_clock;
                    stash_put(it);   // (the session on the GPU first: this request replaces it)
                    L = (size_t) stash_take(it, sp);
                }
            }
            if (L < hist.size() || L == ids.size()) {
                // back to the latest snapshot at or before L that leaves a token to run (one past it is dropped:
                // its position's state follows from a prefix the request does not share)
                int best = -1;
                for (int i = 0; i < (int) snaps.size(); ++i)
                    if (snaps[i].pos >= 0 && snaps[i].pos <= (int) L && snaps[i].pos < (int) ids.size() &&
                        (best < 0 || snaps[i].pos > snaps[best].pos))
                        best = i;
                if (L == hist.size() && L == ids.size() && !last.empty()) {
                    // (the same tokens again: the last logits answer)
                } else if (best >= 0) {
                    const int sp = snaps[best].pos;
                    snap_copy(snaps[best], false);
                    for (auto& sn : snaps)
                        if (sn.pos > sp) sn.pos = -1;
                    hist.resize(sp);
                    if (hist_sig.size() > (size_t) sp) hist_sig.resize(sp);
                    last.clear();
                    L = sp;
                } else {
                    stash_put(stash.end());   // (another session, or too little shared: the one there is kept aside)
                    reset(), L = 0;
                }
            }
            const int cached = (int) L;
            // Checkpoints on a long read (IK2_CHECKPOINTS=N tokens; unset / 0: none - #1396): a snapshot at the end of
            // a prompt pass every N tokens or more, the latest kCk of them, so that a later request that leaves this
            // prompt before its end (an edited tail, or the session taken up from the session cache) goes back to the
            // last one before where it leaves instead of reading it all again.  They count only once the prompt is
            // read whole (a cancelled read leaves none).
            std::vector<std::pair<int, int>> ck_pend;   // (slot, position)
            int ck_last = (int) L;
            auto ck_take = [&](int at) {
                if (ck_stride <= 0 || at - ck_last < ck_stride) return;
                int si;
                if ((int) ck_pend.size() >= kCk) si = ck_pend.front().first, ck_pend.erase(ck_pend.begin());
                else si = snap_next, snap_next = (snap_next + 1) % (int) snaps.size();
                Snap& sn = snaps[si];
                sn.pos = at;   // (snap_copy's window rows end there)
                snap_copy(sn, true);
                sn.pos = -1;
                ck_pend.emplace_back(si, at);
                ck_last = at;
            };
            const double t0 = now();
            const uint64_t miss0 = dev_cache(0).misses, bytes0 = dev_cache(0).bytes_up;
            for (auto& v : g_cnt_hist) v = 0;
            for (auto& v : g_src_hist) v = 0;
            bool cancelled = false;
            g_lend.want = (int) ids.size();   // (KV lending: at the answer's first token)
            if (L < ids.size()) {
                const int T_sup = g_dev[0].W.T_sup;
                const int sub_chunk = std::min(g_dev[0].W.Tm, 512);
                if (T_sup > 0 && (n_gpu == 1 || dual()) && (int) (ids.size() - L) > 64) {
                    BigScratch bs;
                    const int T_pass = big_begin(M, g_dev[0].W, dev_cache(0), (int) (ids.size() - L), (int) ids.size(), bs);
                    for (size_t p0 = L; p0 < ids.size(); p0 += T_pass) {
                        beat("a prompt pass (the layer-major path)");
                        if (g_cancel) {   // (a prompt half run: nothing of it is kept)
                            cancelled = true;
                            break;
                        }
                        const int n = (int) std::min<size_t>(T_pass, ids.size() - p0);
                        const bool last_c = p0 + n == ids.size();
                        std::vector<float> lo;
                        forward_prefill_sup(M, ids.data() + p0, n, (int) p0, sub_chunk,
                                            last_c ? OutMode::kLogits : OutMode::kNone, lo, nullptr, t_exp, drafter,
                                            last_c);   // (the drafter's context for these positions: their taps)
                        if (last_c) last = std::move(lo);
                        else ck_take((int) (p0 + n));
                        if (serve_maya) {   // (read, total, ms, tok/s, reused)
                            const double ms = (now() - t0) * 1e3;
                            std::printf("PP %zu %zu %.0f %.1f %d\n", p0 + n, ids.size(), ms,
                                        (p0 + n - L) / std::max(1e-3, ms / 1e3), (int) L);
                            std::fflush(stdout);
                        }
                    }
                    big_end(g_dev[0].W, dev_cache(0), bs);
                } else {
                    for (size_t p0 = L; p0 < ids.size(); p0 += chunk) {
                        beat("a prompt pass");
                        if (g_cancel) {   // (a prompt half run: nothing of it is kept)
                            cancelled = true;
                            break;
                        }
                        const int n = (int) std::min<size_t>(chunk, ids.size() - p0);
                        const bool last_c = p0 + n == ids.size();
                        std::vector<float> lo;
                        forward(M, ids.data() + p0, n, (int) p0, false, last_c ? OutMode::kLogits : OutMode::kNone,
                                std::string(), lo, nullptr, t_exp);
                        if (last_c) last = std::move(lo);
                        else ck_take((int) (p0 + n));
                        if (drafter) {   // (the drafter's context for these positions, from their taps)
                            drafter_write_context(drafter, g_taps, g_taps_ld, 0, n, (int) p0);
                            if (last_c) drafter_set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
                        }
                        if (serve_maya) {   // (read, total, ms, tok/s, reused: the page's live bar and prompt speed;
                                            //  the layer-major path above and --parallel print theirs, this path none)
                            const double ms = (now() - t0) * 1e3;
                            std::printf("PP %zu %zu %.0f %.1f %d\n", p0 + n, ids.size(), ms,
                                        (p0 + n - L) / std::max(1e-3, ms / 1e3), (int) L);
                            std::fflush(stdout);
                        }
                    }
                }
            }
            if (cancelled) {
                stash_put(stash.end());   // (its snapshots are still good: the prompt ran only past them)
                reset();
                if (serve_maya) std::printf("DONE 0 %zu %.1f 0 cancel 0 0 %d 0 0\n", ids.size(), (now() - t0) * 1e3, cached);
                else std::printf("@END cancelled %zu %d %.3f %.3f\n", ids.size(), cached, now() - t0, 0.0);
                std::fflush(stdout);
                busy = false;
                g_wd_busy = false;
                continue;
            }
            if (L < ids.size()) {
                hist = ids;
                hist_sig = sig;
                for (const auto& [si, at] : ck_pend) snaps[si].pos = at;   // (the read's checkpoints: good now)
                Snap& sn = snaps[snap_next];
                snap_next = (snap_next + 1) % (int) snaps.size();
                sn.pos = (int) hist.size();
                snap_copy(sn, true);
            }
            const double t1 = now();
            if (getenv("IK2_STATS"))
                std::printf("prefill stats: %zu tokens run, %llu expert copies (%.1f GiB) in %.2f s; experts that ran 1 / 2 / 3-7 / 8+ "
                            "tokens: %llu / %llu / %llu / %llu\n",
                            ids.size() - (size_t) cached, (unsigned long long) (dev_cache(0).misses - miss0),
                            (dev_cache(0).bytes_up - bytes0) / 1073741824.0, t1 - t0,
                            (unsigned long long) g_cnt_hist[0], (unsigned long long) g_cnt_hist[1],
                            (unsigned long long) g_cnt_hist[2], (unsigned long long) g_cnt_hist[3]);
            if (getenv("IK2_STATS"))
                std::printf("prefill sources: used and cached %llu, used and prefetched %llu, used and copied after the "
                            "routing %llu, prefetched and unused %llu\n",
                            (unsigned long long) g_src_hist[0], (unsigned long long) g_src_hist[1],
                            (unsigned long long) g_src_hist[2], (unsigned long long) g_src_hist[3]);
            // softmax(logits / T) over the top_p mass of the 1000 largest of the (logit, token) pairs given (the
            // whole vocabulary, or the candidates the resident token path found on the device: every logit of the
            // highest bins that hold 1000 - the same 1000 either way; ties: the lower token first)
            auto pick_top = [&](std::vector<std::pair<float, int>>& cd) -> int {
                const int kk = std::min((int) cd.size(), top_k > 0 ? std::min(top_k, kCandK) : kCandK);
                std::partial_sort(cd.begin(), cd.begin() + kk, cd.end(),
                                  [](const std::pair<float, int>& a2, const std::pair<float, int>& b2) {
                                      return a2.first > b2.first || (a2.first == b2.first && a2.second < b2.second);
                                  });
                std::vector<double> pr(kk);
                double z = 0;
                for (int j = 0; j < kk; ++j) z += (pr[j] = std::exp((cd[j].first - cd[0].first) / temp));
                double acc = 0;
                int keep = kk;
                for (int j = 0; j < kk; ++j) {
                    acc += pr[j] / z;
                    if (acc >= top_p) {
                        keep = j + 1;
                        break;
                    }
                }
                double zk = 0;
                for (int j = 0; j < keep; ++j) zk += pr[j];
                double u = std::uniform_real_distribution<double>(0, zk)(rng);
                for (int j = 0; j < keep; ++j) {
                    u -= pr[j];
                    if (u <= 0) return cd[j].second;
                }
                return cd[keep - 1].second;
            };
            auto pick = [&](const float* r) -> int {
                if (temp <= 0) return (int) (std::max_element(r, r + c.n_vocab) - r);
                std::vector<std::pair<float, int>> cd(c.n_vocab);
                for (int v = 0; v < c.n_vocab; ++v) cd[v] = {r[v], v};
                return pick_top(cd);
            };
            auto pick_cand = [&]() -> int {
                std::vector<std::pair<float, int>> cd(g_cand.n);
                for (int i = 0; i < g_cand.n; ++i) cd[i] = {g_cand.val[i], g_cand.idx[i]};
                return pick_top(cd);
            };
            // IK2_CAND=0: sampling takes the whole vocabulary's logits from the device every token
            const bool use_cand = !(getenv("IK2_CAND") && !std::atoi(getenv("IK2_CAND")));
            bool cand = false;   // the last token's logits came as candidates (g_cand), not in `last`
            int pending_sample = -1;   // (a speculative window's last token, sampled already)
            const char* reason = "length";
            int n_out = 0;
            // (starts=: a token among the opening's - from the logits of the step before it, asked for below - and
            //  no drafts until the opening is written)
            auto among = [&](const float* r) -> int {
                const std::vector<int> o = starts.opts();
                std::vector<std::pair<float, int>> cd;
                if (o.size() > 1)
                    for (int t : o) cd.push_back({r[t], t});
                return pick_among(o, cd, temp, [&](std::vector<std::pair<float, int>>& x) { return pick_top(x); });
            };
            int greedy_tok = temp <= 0 && !last.empty() ? (starts.on() ? among(last.data()) : pick(last.data())) : -1;
            stat_t = stat_t0 = t1;
            unsigned long long ph0 = 0, pn0 = 0;
            pick_counts(0, ph0, pn0);
            for (int i = 0; i < max_new; ++i) {
                beat("a decode step");
                if (g_cancel) {
                    reason = "cancelled";
                    break;
                }
                // (a STAT every 32 tokens - drafting or not: with drafting on, the plain steps between its windows
                //  printed none, and an answer that drafted little left the Monitor's tiers a minute stale)
                if (serve_maya && n_out - stat_n >= 32) stat_line(n_out, now());
                const int tok = temp <= 0             ? greedy_tok
                                : pending_sample >= 0 ? pending_sample
                                : starts.on()         ? among(last.data())
                                : cand                ? pick_cand()
                                                      : pick(last.data());
                pending_sample = -1;
                starts.took(tok);
                if (tc.saw(tok)) tc.close(starts);   // (the thinking budget: the segment ends here, forced on)
                // the next token is a choice among the opening's: this step gives the whole logits
                const bool choice = starts.on() && starts.opts().size() > 1;
                ++n_out;
                std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", tok);
                std::fflush(stdout);
                if (std::find(stops.begin(), stops.end(), tok) != stops.end()) {
                    reason = "stop";
                    break;
                }
                if (i + 1 == max_new) break;
                if (req_spec) lk.append(tok);
                // (the step: a plain token, or a window of the drafter's or the prompt lookup's drafts)
                int B = 1, src = 0;
                int32_t ld[kBlockMax];
                int c_dr[kBlockMax];
                float c_cf[kBlockMax];
                bool c_given = false, blk_used = false;
                double c_td = 0;
                if (req_spec && !starts.on()) {
                    const int room = tc.room(std::min({max_new - i - 1, ctx - (int) hist.size(), req_wmax}));
                    const int k = g_lookup && room >= 2 ? lk.propose(std::min(room, kBlockMax) - 1, ld) : 0;
                    src = sctl.pick(room, k, B);
                    if (src == 1 && !drafter) src = 0, B = 1;
                    // (the drafter's drafts first, the width from how sure it is of each.  A block of drafts is used to
                    //  its end (IK2_DRAFT_REUSE=0: a new block every step): where the model took the block's own draft
                    //  the drafts after it stand; where it took another token the Markov head alone drafts them again
                    //  after that token - redraft, the block's hidden rows and base logits as they are; and a new
                    //  block, the drafter's whole step, only where none is left or where one is expected to give more
                    //  than the rest of this one.  Drafts only: the model judges every token as before)
                    if (src != 2 && room >= 2 && !sctl.held() && !sctl.calib && sctl.conf_live(temp > 0 ? 1 : 0)) {
                        const int p = (int) hist.size(), s = temp > 0 ? 1 : 0;
                        if (g_spec_log && !spec_log_live[s])   // (H position kind judged drafts: the rule by confidence from here)
                            spec_log_live[s] = true, std::fprintf(g_spec_log, "H %d %d %llu\n", p, s, (unsigned long long) sctl.handed[s]);
                        const int K = std::min({room, sctl.wmax, kBlockMax}) - 1;
                        int j0 = 0;
                        B = 1, src = 0;
                        if (blk.live && (!blk_on || blk.next != p || p - blk.P >= blk.n)) blk_end();
                        if (blk.live) {
                            j0 = p - blk.P;
                            if (tok != blk.dr[j0 - 1]) {
                                const double t0 = now();
                                const bool ok = g_drem.dev < 0 && ik2::draft::redraft(drafter, j0, tok, blk.dr, blk.cf);
                                c_td = now() - t0, req_draft_s += c_td, blk.net -= c_td;
                                if (g_spec_log) std::fprintf(g_spec_log, "r %d %d %.2f\n", p, j0, c_td * 1e3);
                                if (!ok) blk_end();
                            }
                        }
                        double vt = sctl.plain_value();
                        int Bt = blk.live ? sctl.best_conf(std::min(K, blk.n - j0), blk.cf + j0, s, vt) : 1;
                        const bool fresh = blk.live ? !sctl.resting() && sctl.fresh_value() > vt : !sctl.conf_skip() && !sctl.trust_skip();
                        if (fresh) {
                            blk_end();
                            def_flush();
                            SampleCfg sc0;
                            sc0.temp = temp, sc0.salt = req_salt;
                            const double t0 = now();
                            spec_drafts(M, drafter, tok, p, K, sc0, blk.dr, blk.cf, &req_draft_s);
                            const double td = now() - t0;
                            c_td += td;
                            sctl.note_draft(td);
                            blk.live = true, blk.judge = sctl.plain_meas, blk.P = p, blk.n = K, blk.net = -td, j0 = 0;
                            Bt = sctl.best_conf(K, blk.cf, s, vt);
                            sctl.note_fresh(vt);
                            if (g_spec_log) {
                                std::fprintf(g_spec_log, "%c %d %.2f |", Bt < 2 ? 'D' : 'F', p, td * 1e3);
                                for (int j = 0; j < K; ++j) std::fprintf(g_spec_log, " %d:%.4f", blk.dr[j], blk.cf[j]);
                                std::fprintf(g_spec_log, "\n");
                            }
                        }
                        if (blk.live && Bt >= 2) {
                            B = Bt, src = 1, c_given = true;
                            for (int j = 0; j + 1 < B; ++j) c_dr[j] = blk.dr[j0 + j], c_cf[j] = blk.cf[j0 + j];
                        }
                        sctl.conf_count(B);
                        blk_used = blk.live;
                    }
                }
                if (B >= 2) {
                    def_flush();
                    SampleCfg sc;
                    sc.temp = temp, sc.top_p = top_p, sc.top_k = top_k, sc.rng = &rng, sc.salt = req_salt;
                    std::vector<int> next;
                    const double ts = now();
                    int given[kBlockMax];
                    for (int j = 0; j + 1 < B; ++j) given[j] = ld[j];
                    float own_cf[kBlockMax];   // (the rule by position: its drafts' probabilities, for the record)
                    for (int j = 0; j < kBlockMax; ++j) own_cf[j] = -1.0f;
                    const double td0 = req_draft_s;
                    spec_step(M, drafter, tok, (int) hist.size(), B, sc, stops, next,
                              src == 2 ? given : c_given ? c_dr : nullptr, &req_draft_s, c_given && src != 2 ? c_cf : nullptr,
                              own_cf);
                    CU(cudaStreamSynchronize(g_s));
                    const double tw = now() - ts;
                    req_verify_s += tw, ++req_rounds;
                    if (g_spec_log) std::fprintf(g_spec_log, "t %.2f %.2f\n", c_td * 1e3, tw * 1e3);
                    if (src == 2) sctl.took_lookup(B, (int) next.size() - 1, tw), sctl.lam_add((double) next.size(), tw);
                    else if (c_given) {
                        sctl.took_conf(B, (int) next.size() - 1, tw, c_td, c_cf, temp > 0 ? 1 : 0);
                        sctl.trust_add((double) next.size(), tw + c_td);
                        // (a width's first window of a start or a depth at the width's usual time: it is slow once -
                        //  nearly twice its usual time on a Radeon 8065S - and would send good text to rest)
                        blk.net += (double) next.size() * sctl.c_plain - (sctl.seen[B] >= 2 ? tw : std::min(tw, sctl.c[B]));
                    }
                    else sctl.took_spec(B, (int) next.size() - 1, tw, req_draft_s - td0, sctl.conf_on ? own_cf : nullptr,
                                        temp > 0 ? 1 : 0);
                    hist.push_back(tok);
                    for (size_t j = 0; j + 1 < next.size(); ++j) {
                        std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", next[j]);
                        tc.saw(next[j]);   // (a window stops short of the budget: this never closes)
                        hist.push_back(next[j]);
                        lk.append(next[j]);
                    }
                    if (serve_maya && n_out + (int) next.size() - 1 - stat_n >= 32) stat_line(n_out + (int) next.size() - 1, now());
                    std::fflush(stdout);
                    n_out += (int) next.size() - 1;
                    i += (int) next.size() - 1;
                    if (temp <= 0) greedy_tok = next.back();
                    else pending_sample = next.back();
                    if (blk_used) blk.next = (int) hist.size();
                    last.clear();
                    cand = false;
                    if (g_cancel) {
                        reason = "cancelled";
                        break;
                    }
                    continue;
                }
                const double tp0 = now();
                if (choice) {
                    std::vector<float> lo;
                    forward(M, &tok, 1, (int) hist.size(), false, OutMode::kLogits, std::string(), lo, nullptr, t_exp);
                    last = std::move(lo);
                    cand = false;
                    if (temp <= 0) greedy_tok = among(last.data());
                } else if (temp <= 0) {
                    std::vector<float> lo;
                    std::vector<int> ag;
                    forward(M, &tok, 1, (int) hist.size(), false, OutMode::kArgmax, std::string(), lo, &ag, t_exp);
                    greedy_tok = starts.on() ? starts.opts()[0] : ag[0];   // (one way on: its token)
                    last.clear();
                } else {
                    std::vector<float> lo;
                    forward(M, &tok, 1, (int) hist.size(), false, use_cand ? OutMode::kCand : OutMode::kLogits,
                            std::string(), lo, nullptr, t_exp);
                    cand = use_cand && g_cand.n >= 0;
                    last = std::move(lo);
                }
                if (drafter && spec_on) {   // (the drafter's context for the token: its taps, row 0)
                    const size_t tc = (size_t) M.c.C;
                    if (blk_on && req_spec && g_drem.dev < 0 && def_n < kDefer) {
                        if (!def_taps) def_taps = dalloc<float>((size_t) ik2::draft::kTaps * kDefer * tc);
                        if (!def_n) def_pos = (int) hist.size();
                        for (int t = 0; t < ik2::draft::kTaps; ++t)
                            CU(cudaMemcpyAsync(def_taps + ((size_t) t * kDefer + def_n) * tc, g_taps + (size_t) t * g_taps_ld * tc,
                                               tc * 4, cudaMemcpyDeviceToDevice, g_s));
                        ++def_n;
                    } else {
                        def_flush();
                        drafter_write_context(drafter, g_taps, g_taps_ld, 0, 1, (int) hist.size());
                        drafter_set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                    }
                }
                if (req_spec) {
                    CU(cudaStreamSynchronize(g_s));
                    sctl.took_plain(now() - tp0);
                    sctl.lam_add(1.0, now() - tp0 + c_td);
                    if (c_td > 0) sctl.trust_add(1.0, now() - tp0 + c_td);   // (a drafter's step that gave no window)
                    if (g_spec_log) std::fprintf(g_spec_log, "P %d %d %.2f\n", (int) hist.size(), tok, (now() - tp0) * 1e3);
                }
                hist.push_back(tok);
                if (blk_used) blk.next = (int) hist.size();
            }
            def_flush();
            if (spec_on && getenv("IK2_STATS"))
                std::fprintf(stderr, "speculative: %llu windows, %llu of %llu drafts accepted (the lookup's %llu of "
                             "%llu), %llu plain tokens\n", (unsigned long long) (sctl.steps + sctl.l_steps),
                             (unsigned long long) sctl.kept(), (unsigned long long) sctl.offered(),
                             (unsigned long long) sctl.l_accepted, (unsigned long long) sctl.l_drafted,
                             (unsigned long long) sctl.plain);
            if (serve_maya) stat_line(n_out, now());
            unsigned long long ph1 = 0, pn1 = 0;
            pick_counts(n_out, ph1, pn1);
            if (g_prof && serve_maya) {   // (IK2_PROF=1: where this request's time went - prompt and decode together)
                std::fprintf(stderr, "NOTE profile attention (full layers) %.2f s, (sliding) %.2f s, router %.2f s, uploads %.2f s, experts %.2f s, rest %.2f s\n", g_pf.attn, g_pf.attn_swa,
                            g_pf.route, g_pf.upload, g_pf.experts, g_pf.rest);
                for (int sl = 1; sl >= 0; --sl)
                    std::fprintf(stderr, "NOTE profile %s layers: norm+residual %.2f s, projections+convs %.2f s, prep_qkv %.2f s, attention core %.2f s, gate+o-proj %.2f s\n", sl ? "sliding" : "full", g_pf.ph[sl][0], g_pf.ph[sl][1], g_pf.ph[sl][2], g_pf.ph[sl][3], g_pf.ph[sl][4]);
                std::fprintf(stderr, "NOTE profile experts: gather %.2f s, decode gate/up %.2f s, gemm gate/up %.2f s, swiglu+decode down %.2f s, gemm down %.2f s, scatter %.2f s\n", g_pf.ex[0], g_pf.ex[1], g_pf.ex[2], g_pf.ex[3], g_pf.ex[4], g_pf.ex[5]);
                std::fprintf(stderr, "NOTE profile GPU 0 waited for GPU 1's experts %.2f s\n", g_pf.p1w);
                g_pf.p1w = 0;
                std::fprintf(stderr, "NOTE profile phase0 (norm+residual) pieces: looped visits full/sliding: attn_res %.2f/%.2f s, loop gates %.2f/%.2f s, 3x rms %.2f/%.2f s; plain sliding attn_res_rms %.2f s\n", g_pf.p0[0], g_pf.p0s[0], g_pf.p0[1], g_pf.p0s[1], g_pf.p0[2], g_pf.p0s[2], g_pf.p0s[3]);
                std::memset(g_pf.p0, 0, sizeof g_pf.p0), std::memset(g_pf.p0s, 0, sizeof g_pf.p0s);
                std::memset(g_pf.ex, 0, sizeof g_pf.ex);
                std::memset(g_pf.ph, 0, sizeof g_pf.ph);
                g_pf.attn_swa = g_pf.attn = g_pf.route = g_pf.upload = g_pf.experts = g_pf.rest = 0;
            }
            if (serve_maya)   // (DONE's 6th and 7th fields: this answer's drafts kept and offered; 9th, 10th its picks
                              //  found in VRAM and all its picks)
                std::printf("DONE %d %zu %.1f %.1f %s %llu %llu %d %llu %llu\n", n_out, ids.size(), (t1 - t0) * 1e3,
                            (now() - t1) * 1e3, std::strcmp(reason, "cancelled") == 0 ? "cancel" : reason,
                            (unsigned long long) (sctl.kept() - kept0), (unsigned long long) (sctl.offered() - offered0),
                            cached, ph1 - ph0, pn1 - pn0);
            else
                std::printf("@END %s %zu %d %.3f %.3f\n", reason, ids.size(), cached, t1 - t0, now() - t1);
            std::fflush(stdout);
            busy = false;
            g_wd_busy = false;
        }
        g_cpu.reset();
        g_offs.lane.reset();   // (the CPU lane's thread polls mapped memory: stopped before the driver goes)
        std::fflush(stdout);
        std::_Exit(0);   // (QUIT / end of input: out at once, as maya-hy4 - the OS frees the pinned runs and the driver's state)
    }
    if (g_depth + (int) prompt.size() + gen > ctx) die("prompt + gen past --ctx");
    if (g_depth > 0 && (serve || g_dev[0].W.T_sup > 0)) die("IK2_DEPTH: the CLI only (its plain and drafting loops)");
    // the prompt
    std::vector<float> logits;
    double t_exp = 0;
    const double tp = now();
#ifdef IK2_EXL3
    if (getenv("IK2_EXL3_MV_BENCH") && std::atoi(getenv("IK2_EXL3_MV_BENCH")) && c.exl3) {
        int gl = -1;
        for (int l = 0; l < c.n_layer && gl < 0; ++l)
            if (!M.L[l].sliding) gl = l;
        const Layer& L0 = M.L[0];
        std::vector<std::pair<const char*, const Mat*>> mats = {{"sl qkvrg", &L0.wqkvrg}, {"sl wo", &L0.wo}};
        if (L0.wqkvrg.x3.empty()) mats = {{"sl q", &L0.wq}, {"sl k", &L0.wk}, {"sl v", &L0.wv}, {"sl wo", &L0.wo}};
        if (gl >= 0) {
            const Layer& G = M.L[gl];
            mats.push_back({"gl qrg", &G.wqrg});
            mats.push_back({"gl k", G.wk.x3.empty() ? &G.wk_dyn : &G.wk});
            mats.push_back({"gl v", G.wv.x3.empty() ? &G.wv_dyn : &G.wv});
            mats.push_back({"gl wo", &G.wo});
        }
        mats.push_back({"head", &M.out_w});
        x3_mv_bench(mats);
        return 0;
    }
#endif
    const bool all = !dump.empty();
    int first_best = -1;
    const int T_sup = g_dev[0].W.T_sup;
    const int sub_chunk = std::min(g_dev[0].W.Tm, 512);
    g_lend.want = g_depth + (int) prompt.size();   // (KV lending: at the answer's first token)
    if (T_sup > 0 && (n_gpu == 1 || dual()) && !all && (int) prompt.size() > 64) {   // (the drafter's context: its taps)
        BigScratch bs;
        const int T_pass = big_begin(M, g_dev[0].W, dev_cache(0), (int) prompt.size(), (int) prompt.size(), bs);
        if (T_pass != T_sup) std::printf("prefill passes of %d tokens (scratch lent by the expert cache)\n", T_pass);
        for (int p0 = 0; p0 < (int) prompt.size(); p0 += T_pass) {
            const int n = std::min(T_pass, (int) prompt.size() - p0);
            const bool last = p0 + n == (int) prompt.size();
            const OutMode om = (last && (gen > 0 || drafter)) ? OutMode::kArgmax : OutMode::kNone;
            std::vector<float> lo;
            std::vector<int> ag;
            forward_prefill_sup(M, prompt.data() + p0, n, p0, sub_chunk, om, lo, &ag, t_exp, drafter, last);
            if (last && !ag.empty()) first_best = ag[0];
        }
        big_end(g_dev[0].W, dev_cache(0), bs);
    } else {
        for (int p0 = 0; p0 < (int) prompt.size(); p0 += chunk) {
            const int n = std::min(chunk, (int) prompt.size() - p0);
            const bool last = p0 + n == (int) prompt.size();
            const OutMode om = all ? OutMode::kLogits : (!last ? OutMode::kNone : ((gen > 0 || drafter) ? OutMode::kArgmax : OutMode::kNone));
            std::vector<float> lo;
            std::vector<int> ag;
            forward(M, prompt.data() + p0, n, g_depth + p0, all, om, all ? dump : std::string(), lo, &ag, t_exp);
            if (all) logits.insert(logits.end(), lo.begin(), lo.end());
            else if (last && !ag.empty()) first_best = ag[0];
            if (drafter) {
                drafter_write_context(drafter, g_taps, g_taps_ld, 0, n, g_depth + p0);
                if (last) drafter_set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
            }
        }
    }
    const double prompt_s = now() - tp;
    std::printf("prompt: %zu tokens in %.2f s (%.1f tok/s); experts %.2f s of it, uploads %.2f s; cache %llu hits, "
                "%llu misses, %.1f GiB copied\n",
                prompt.size(), prompt_s, prompt.size() / prompt_s, t_exp, ec_sum([](ExpertCache& e) { return e.t_up; }),
                (unsigned long long) ec_sum([](ExpertCache& e) { return e.hits; }),
                (unsigned long long) ec_sum([](ExpertCache& e) { return e.misses; }),
                ec_sum([](ExpertCache& e) { return e.bytes_up; }) / 1073741824.0);
    if (g_lend.want >= 0 && getenv("IK2_LEND_WAIT") && std::atoi(getenv("IK2_LEND_WAIT"))) {   // (tests: the steady speed)
        const double tw = now();
        lend_grow(M, g_lend.want);
        g_lend.want = -1;
        do lend_land(M, true), lend_issue(M);
        while (g_lend.pending);
        std::printf("kv lending: %zu experts landed %.2f s after the prompt\n", g_lend.slots.size(), now() - tw);
    }
    std::fflush(stdout);
    if (all) {
        // log-probabilities of every prompt position
        std::vector<float> lp(logits.size());
        for (size_t t = 0; t < prompt.size(); ++t) {
            const float* r = logits.data() + t * c.n_vocab;
            double m = -1e30, s = 0;
            for (int v = 0; v < c.n_vocab; ++v) m = std::max(m, (double) r[v]);
            for (int v = 0; v < c.n_vocab; ++v) s += std::exp(r[v] - m);
            const double ls = m + std::log(s);
            for (int v = 0; v < c.n_vocab; ++v) lp[t * c.n_vocab + v] = (float) (r[v] - ls);
        }
        FILE* f = std::fopen((dump + "/logprobs.f32").c_str(), "wb");
        std::fwrite(lp.data(), 4, lp.size(), f);
        std::fclose(f);
        const float* r_last = logits.data() + (prompt.size() - 1) * c.n_vocab;
        first_best = (int) (std::max_element(r_last, r_last + c.n_vocab) - r_last);
        logits.clear();
    }
    // (IK2_BLOCK_WARM=1: the windows' CUDA graphs recorded before the generation is timed - a width's first window
    //  records its graph, tens of ms once a process)
    if (getenv("IK2_BLOCK_WARM") && std::atoi(getenv("IK2_BLOCK_WARM")) && (drafter || g_lookup) && spec_path() &&
        (int) prompt.size() + kBlockMax <= ctx) {
        const double tw = now();
        int tk[kBlockMax];
        for (int j = 0; j < kBlockMax; ++j) tk[j] = first_best;
        for (int T = 2; T <= kBlockMax; ++T) {
            std::vector<float> lo;
            std::vector<int> g;
            fast_block(M, tk, T, (int) prompt.size(), OutMode::kArgmax, lo, &g);
            block_rollback(0);
        }
        CU(cudaStreamSynchronize(g_s));
        std::printf("windows of 2 .. %d tokens recorded in %.2f s\n", kBlockMax, now() - tw);
    }
    // greedy generation
    g_pf = Prof{};
    std::vector<int> out;
    const double tg = now();
    const uint64_t h0 = (uint64_t) ec_sum([](ExpertCache& e) { return e.hits; }),
                   m0 = (uint64_t) ec_sum([](ExpertCache& e) { return e.misses; });
    int n_steps = 0;
    const int verify_check = getenv("IK2_VERIFY_CHECK") ? std::atoi(getenv("IK2_VERIFY_CHECK")) : 0;
    const int block_check = getenv("IK2_BLOCK_CHECK") ? std::atoi(getenv("IK2_BLOCK_CHECK")) : 0;
    double t_draft = 0, t_verify = 0;
    std::vector<int> acc_hist(ik2::draft::kBlock, 0);
    // IK2_FORCE=FILE (comma-separated ids): the tokens fed are these instead of the model's own picks, and how often
    // its pick agrees with the next one is counted - two builds then run the same tokens (a fair speed comparison)
    // and the agreement measures their numerics on real text
    std::vector<int> force;
    int agree = 0;
    if (getenv("IK2_FORCE")) {
        FILE* ff = std::fopen(getenv("IK2_FORCE"), "r");
        if (!ff) die("IK2_FORCE: cannot read the file");
        int v;
        while (std::fscanf(ff, "%d,", &v) == 1) force.push_back(v);
        std::fclose(ff);
    }
    // IK2_LOGITS_OUT=FILE: every generated token's logits [n_vocab] F32 appended there (with IK2_FORCE: two builds'
    // logits over the same tokens, to compare)
    FILE* lo = getenv("IK2_LOGITS_OUT") ? std::fopen(getenv("IK2_LOGITS_OUT"), "wb") : nullptr;
    const bool lookup_only = !drafter && g_lookup && spec_path();   // (then the drafting loop below)
    for (int i = 0, best = first_best; i < gen && !drafter && !lookup_only; ++i) {
        const int tok = i < (int) force.size() ? force[i] : best;
        if (i < (int) force.size()) agree += best == force[i];
        out.push_back(tok);
        std::printf("%d%s", tok, i + 1 < gen ? "," : "\n");
        std::fflush(stdout);
        if (i + 1 == gen) break;
        std::vector<int> ag;
        if (lo) logits.clear();
        forward(M, &tok, 1, g_depth + (int) prompt.size() + i, false, lo ? OutMode::kLogits : OutMode::kArgmax, std::string(),
                logits, &ag, t_exp);
        if (lo) {
            std::fwrite(logits.data(), sizeof(float), (size_t) c.n_vocab, lo);
            best = (int) (std::max_element(logits.begin(), logits.begin() + c.n_vocab) - logits.begin());
        } else {
            best = ag[0];
        }
    }
    if (lo) std::fclose(lo);
    if (!force.empty())
        std::printf("forced: %d tokens fed, the model's pick agreed with the next one %d times (%.2f%%)\n",
                    (int) std::min<size_t>(force.size(), out.size()), agree,
                    100.0 * agree / std::max<size_t>(1, std::min<size_t>(force.size(), out.size())));

    SpecCtl ctl;
    if ((drafter || g_lookup) && spec_path()) {
        // (the resident path: the controller picks plain tokens or a window of the drafter's or the prompt lookup's
        //  drafts; greedy, as the CLI's generation is)
        ctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : kBlockMax;
        ctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        ctl.use_model = drafter != nullptr, ctl.use_lookup = g_lookup;
        maya::spec::SuffixDrafter lk;
        lk.append(prompt.data(), prompt.size());
        int anchor = first_best, P = g_depth + (int) prompt.size();   // (IK2_DEPTH: the tests' deep points)
        out.push_back(anchor);
        ctl.begin(P);
        const SampleCfg sc;
        std::vector<int> next;
        while ((int) out.size() < gen && P < ctx) {
            lk.append(anchor);
            const int room = std::min(gen - (int) out.size(), ctx - P);
            int32_t ld[kBlockMax];
            const int k = g_lookup && room >= 2 ? lk.propose(std::min(room, kBlockMax) - 1, ld) : 0;
            int B = 1;
            int src = ctl.pick(room, k, B);
            if (src == 1 && !drafter) src = 0, B = 1;
            const double ts = now();
            if (B < 2) {
                std::vector<float> lo;
                std::vector<int> ag;
                forward(M, &anchor, 1, P, false, OutMode::kArgmax, std::string(), lo, &ag, t_exp);
                if (drafter) {
                    drafter_write_context(drafter, g_taps, g_taps_ld, 0, 1, P);
                    drafter_set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                }
                CU(cudaStreamSynchronize(g_s));
                ctl.took_plain(now() - ts);
                anchor = ag[0], P += 1;
                out.push_back(anchor);
                continue;
            }
            int given[kBlockMax];
            for (int j = 0; j + 1 < B; ++j) given[j] = ld[j];
            spec_step(M, drafter, anchor, P, B, sc, std::vector<int>{}, next, src == 2 ? given : nullptr, &t_draft);
            CU(cudaStreamSynchronize(g_s));
            if (src == 2) ctl.took_lookup(B, (int) next.size() - 1, now() - ts);
            else ctl.took_spec(B, (int) next.size() - 1, now() - ts);
            for (int j = 0; j + 1 < (int) next.size(); ++j) lk.append(next[j]);
            for (int j = 0; j < (int) next.size() && (int) out.size() < gen; ++j) out.push_back(next[j]);
            P += (int) next.size();
            anchor = next.back();
        }
        for (size_t j = 0; j < out.size(); ++j) std::printf("%d%s", out[j], j + 1 < out.size() ? "," : "\n");
    } else if (drafter) {
        // draft 7 after the anchor, verify the 8 in one call, keep the agreeing prefix and the target's next token
        float *raw = dalloc<float>(c.C), *anchor_h = dalloc<float>(c.C);
        auto argmax_row = [&](const float* r) { return (int) (std::max_element(r, r + c.n_vocab) - r); };
        int anchor = first_best, P = (int) prompt.size();
        out.push_back(anchor);
        // IK2_DRAFT_WIDTH: the tokens a step verifies, the anchor and width - 1 drafts (2 .. 8)
        const int width = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, ik2::draft::kBlock)
                                                    : ik2::draft::kBlock;
        const bool margin_check = getenv("IK2_MARGIN") != nullptr;
        while ((int) out.size() < gen && P < ctx) {
            const int B = std::min(width, ctx - P);
            const double t0 = now();
            embed_row(M, anchor, raw, anchor_h);
            int dr[ik2::draft::kBlock - 1];
            if (B > 1) drafter_propose(drafter, anchor, anchor_h, P, draft_head, c.n_rows, c.n_vocab, dr, B - 1);
            const double t1 = now();
            int tk[ik2::draft::kBlock];
            tk[0] = anchor;
            for (int j = 1; j < B; ++j) tk[j] = dr[j - 1];
            g_rec = true;
            logits.clear();
            std::vector<int> ag;
            const bool need_logits = n_steps < verify_check || margin_check;
            const bool use_block = g_fast && g_block && !need_logits;
            if (use_block && n_steps < block_check) {
                // (IK2_BLOCK_CHECK=n: the first n windows through both paths, their logits compared; forward()'s
                //  then taken)
                std::vector<float> lb;
                fast_block(M, tk, B, P, OutMode::kLogits, lb, nullptr);
                block_rollback(0);
                forward(M, tk, B, P, true, OutMode::kLogits, std::string(), logits, nullptr, t_exp);
                double mx = 0, kl = 0;
                int dis = 0;
                for (int j = 0; j < B; ++j) {
                    const float* a = logits.data() + (size_t) j * c.n_vocab;
                    const float* b = lb.data() + (size_t) j * c.n_vocab;
                    double ma = -1e30, mb = -1e30, sa = 0, sb = 0;
                    for (int v = 0; v < c.n_vocab; ++v) ma = std::max(ma, (double) a[v]), mb = std::max(mb, (double) b[v]);
                    for (int v = 0; v < c.n_vocab; ++v) sa += std::exp(a[v] - ma), sb += std::exp(b[v] - mb);
                    for (int v = 0; v < c.n_vocab; ++v) {
                        mx = std::max(mx, (double) std::fabs(a[v] - b[v]));
                        const double pa = std::exp(a[v] - ma) / sa;
                        if (pa > 0) kl += pa * ((a[v] - ma - std::log(sa)) - (b[v] - mb - std::log(sb)));
                    }
                    dis += argmax_row(a) != argmax_row(b);
                }
                std::printf("block check, step %d (%d tokens at %d): max |dlogit| %.4f, KL %.2e a row, argmax differs in %d\n",
                            n_steps, B, P, mx, kl / B, dis);
                ag.clear();
                for (int j = 0; j < B; ++j) ag.push_back(argmax_row(logits.data() + (size_t) j * c.n_vocab));
            } else if (use_block)
                fast_block(M, tk, B, P, OutMode::kArgmax, logits, &ag);
            else
                forward(M, tk, B, P, true, need_logits ? OutMode::kLogits : OutMode::kArgmax, std::string(), logits,
                        &ag, t_exp);
            if (n_steps < verify_check) {
                // the same window again through each other path (the convs' history taken back first): the
                // logits' largest difference and the argmax disagreements against the grouped run
                const bool ge = g_group_exp, ga = g_group_attn;
                const int modes[3][2] = {{0, 0}, {1, 0}, {0, 1}};
                const char* names[3] = {"neither grouped", "experts grouped only", "attention grouped only"};
                for (int m = 0; m < 3; ++m) {
                    rollback(M, 0);
                    g_group_exp = modes[m][0], g_group_attn = modes[m][1];
                    std::vector<float> lb;
                    forward(M, tk, B, P, true, OutMode::kLogits, std::string(), lb, nullptr, t_exp);
                    double mx = 0;
                    int dis = 0;
                    for (int j = 0; j < B; ++j) {
                        const float* a = logits.data() + (size_t) j * c.n_vocab;
                        const float* b = lb.data() + (size_t) j * c.n_vocab;
                        for (int v = 0; v < c.n_vocab; ++v) mx = std::max(mx, (double) std::fabs(a[v] - b[v]));
                        dis += argmax_row(a) != argmax_row(b);
                    }
                    std::printf("verify check, step %d, grouped vs %s: max |dlogit| %.4f, argmax differs in %d of %d rows\n",
                                n_steps, names[m], mx, dis, B);
                }
                g_group_exp = ge, g_group_attn = ga;
                rollback(M, 0);
                logits.clear();
                forward(M, tk, B, P, true, OutMode::kLogits, std::string(), logits, nullptr, t_exp);
            }
            g_rec = false;
            int g[ik2::draft::kBlock];
            if (need_logits) {
                for (int j = 0; j < B; ++j) g[j] = argmax_row(logits.data() + (size_t) j * c.n_vocab);
            } else {
                for (int j = 0; j < B; ++j) g[j] = ag[j];
            }
            if (margin_check) {   // the target's top-2 margin at each verified position (near ties flip)
                for (int j = 0; j < B; ++j) {
                    const float* r = logits.data() + (size_t) j * c.n_vocab;
                    float b1 = -1e30f, b2 = -1e30f;
                    int i1 = -1, i2 = -1;
                    for (int v = 0; v < c.n_vocab; ++v) {
                        if (r[v] > b1) b2 = b1, i2 = i1, b1 = r[v], i1 = v;
                        else if (r[v] > b2) b2 = r[v], i2 = v;
                    }
                    if (b1 - b2 < 0.05f)
                        std::printf("near tie at position %d: %d %.4f, %d %.4f\n", P + j, i1, b1, i2, b2);
                }
            }
            int n = 0;
            while (n < B - 1 && dr[n] == g[n]) ++n;
            if (n + 1 < B) {
                if (use_block && n_steps >= block_check) block_rollback(n + 1);
                else rollback(M, n + 1);
            }
            drafter_write_context(drafter, g_taps, g_taps_ld, 0, n + 1, P);
            drafter_set_f_rnn(drafter, g_taps, g_taps_ld, n);
            for (int j = 0; j < n && (int) out.size() < gen; ++j) out.push_back(dr[j]);
            if ((int) out.size() < gen) out.push_back(g[n]);
            anchor = g[n];
            P += n + 1;
            ++n_steps;
            ++acc_hist[n];
            t_draft += t1 - t0;
            t_verify += now() - t1;
        }
        for (size_t j = 0; j < out.size(); ++j) std::printf("%d%s", out[j], j + 1 < out.size() ? "," : "\n");
    }
    const double gen_s = now() - tg;
    if ((drafter || g_lookup) && (ctl.steps || ctl.plain || ctl.l_steps)) {
        if (ctl.l_steps)
            std::printf("speculative: the prompt lookup %llu windows (%llu drafts, %llu accepted: %.2f tokens a window)\n",
                        (unsigned long long) ctl.l_steps, (unsigned long long) ctl.l_drafted,
                        (unsigned long long) ctl.l_accepted, 1.0 + (double) ctl.l_accepted / ctl.l_steps);
        std::printf("speculative: %llu windows (%llu drafts, %llu accepted: %.2f tokens a window; accepted drafts:",
                    (unsigned long long) ctl.steps, (unsigned long long) ctl.drafted, (unsigned long long) ctl.accepted,
                    ctl.steps ? 1.0 + (double) ctl.accepted / ctl.steps : 0.0);
        for (int j = 0; j < kBlockMax; ++j) std::printf(" %llu", (unsigned long long) ctl.hist[j]);
        std::printf("), %llu plain tokens; a window %.1f ms (widths 2 .. 6:", (unsigned long long) ctl.plain,
                    ctl.c[std::min(ctl.wmax, kBlockMax)] * 1e3);
        for (int b = 2; b <= 6; ++b) std::printf(" %.1f", ctl.c[b] * 1e3);
        std::printf("), a plain token %.1f ms", ctl.c_plain * 1e3);
        if (ctl.pauses)
            std::printf("; drafting paused %llu time%s (its rounds measured slower than plain tokens at this depth)",
                        (unsigned long long) ctl.pauses, ctl.pauses == 1 ? "" : "s");
        std::printf("\n");
    }
    if (g_sp_n)
        std::printf("steps: %llu, a step's drafting %.2f ms, its window %.2f ms, the rest %.2f ms\n",
                    (unsigned long long) g_sp_n, g_sp_draft * 1e3 / g_sp_n, g_sp_block * 1e3 / g_sp_n,
                    g_sp_tail * 1e3 / g_sp_n);
    if (g_sp_n) std::printf("step widths and kept drafts: %s\n", g_sp_seq.c_str());
    if (g_sp_n && drafter) {
        double sub = 0, wait = 0;
        ik2::draft::propose_times(&sub, &wait);
        std::printf("the drafter's step: %.2f ms queueing its launches, %.2f ms waiting for them after\n", sub, wait);
    }
    if (g_window_rows)
        std::printf("window check: %llu of %llu rows the one-token path's to the bit\n",
                    (unsigned long long) g_window_same, (unsigned long long) g_window_rows);
    if (drafter && n_steps) {
        std::printf("speculative: %d steps, %.2f tokens a step (accepted drafts: ", n_steps,
                    (double) (out.size() - 1) / n_steps);
        for (int j = 0; j < ik2::draft::kBlock; ++j) std::printf("%d%s", acc_hist[j], j + 1 < ik2::draft::kBlock ? " " : "");
        std::printf("); drafting %.1f ms a step, verifying %.1f ms\n", t_draft * 1e3 / n_steps, t_verify * 1e3 / n_steps);
    }
    if (g_cpu)
        std::printf("CPU lane: %d threads, %llu experts computed on the CPU (%.2f ms each at the end), %llu waited for\n",
                    g_cpu->threads(), (unsigned long long) g_n_cpu, g_t_cpu * 1e3, (unsigned long long) g_n_wait);
    if (g_prof)
        std::printf("profile (all calls): attention %.2f s, router %.2f s, uploads %.2f s, experts %.2f s, rest %.2f s\n",
                    g_pf.attn, g_pf.route, g_pf.upload, g_pf.experts, g_pf.rest);
    if (g_off) {   // (the offload path's counters since load: decoded tokens only)
        k::OffCount oc{};
        CU(cudaMemcpyAsync(&oc, g_offs.cnt, sizeof oc, cudaMemcpyDeviceToHost, g_s));
        CU(cudaStreamSynchronize(g_s));
        const double p = oc.picks ? 100.0 / (double) oc.picks : 0.0;
        std::printf("offload: %llu picks, %.1f%% in the VRAM tier, %.1f%% in staging, %.1f%% fetched (%.2f GiB, %.1f MiB "
                    "a token), %.1f%% on the CPU lane\n", oc.picks, oc.tier * p, oc.stage * p, oc.fetched * p,
                    oc.bytes / 1073741824.0,
                    oc.picks ? oc.bytes / 1048576.0 / ((double) oc.picks / (M.c.n_visit * M.c.K)) : 0.0, oc.cpu * p);
        if (g_ahead.on) std::printf("look-ahead: GPU 0 copied %.1f%% of the picks ahead\n", oc.ahead * p);
        if (g_mpart.on) {   // (IK2_PART: GPU 0's part of each miss; every other GPU copies the same picks' parts)
            k::OffCount po{};
            CU(cudaMemcpy(&po, g_mpart.g0.cnt, sizeof po, cudaMemcpyDeviceToHost));
            std::printf("offload: in parts on %d GPUs - %.1f%% of the picks (GPU 0: %.1f%% from its staging, %.1f%% "
                        "copied, %.1f%% copied ahead, %.2f GiB)\n", g_mpart.nf, po.picks * p, po.stage * p,
                        po.fetched * p, po.ahead * p, po.bytes / 1073741824.0);
        }
        for (int q = 0; g_pfetch && q < g_n_peer; ++q) {   // (GPU 0's "VRAM tier" above counts these picks too)
            if (!g_peer[q].cnt) continue;
            k::OffCount po{};
            CU(cudaSetDevice(g_peer[q].dev));
            CU(cudaMemcpy(&po, g_peer[q].cnt, sizeof po, cudaMemcpyDeviceToHost));
            CU(cudaSetDevice(0));
            std::printf("offload: GPU %d fetched %.1f%% of the picks (%.1f%% from its staging, %.1f%% copied ahead) over "
                        "its own link\n", g_peer[q].dev, po.fetched * p, po.stage * p, po.ahead * p);
        }
        if (g_lane)
            std::printf("lane: %.0f / %.0f us an expert as measured (NVFP4 / Q8_0)\n", g_offs.lane->us_expert(0),
                        g_offs.lane->us_expert(1));
#ifdef MAYA_USE_SYCL
        if (g_wl.on) {
            if (g_wl.check) wl_verify(M);
            std::printf("work lending: %zu experts lent now, %llu copied and %llu given back in all; %.2f s of host time",
                        g_wl.slots.size(), (unsigned long long) g_wl.n_lent, (unsigned long long) g_wl.n_back, g_wl.t_host);
            if (g_wl.check)
                std::printf("; check: %llu compared, %llu differ", (unsigned long long) g_wl.n_checked,
                            (unsigned long long) g_wl.n_bad);
            std::printf("\n");
        }
#endif
        if (g_lend.on)
            std::printf("kv lending: %zu experts lent now (from position %d up), %llu copied and %llu given back in all; "
                        "lending %.2f s of host time\n", g_lend.slots.size(),
                        g_lend.slots.empty() ? -1 : g_lend.floor, (unsigned long long) g_lend.n_lent,
                        (unsigned long long) g_lend.n_back, g_lend.t_lend);
        if (g_wl.on) {
            if (g_wl.check) wl_verify(M);
            std::printf("work lending: %zu experts lent now, %llu copied and %llu given back in all; %.2f s of host time",
                        g_wl.slots.size(), (unsigned long long) g_wl.n_lent, (unsigned long long) g_wl.n_back, g_wl.t_host);
            if (g_wl.check)
                std::printf("; check: %llu compared, %llu differ", (unsigned long long) g_wl.n_checked,
                            (unsigned long long) g_wl.n_bad);
            if (g_wl.hr_on)
                std::printf("; headroom: taken %llu times, given back %llu", (unsigned long long) g_wl.hr_grows,
                            (unsigned long long) g_wl.hr_drops);
            std::printf("\n");
        }
    }
    if (out.size() > 1)
        std::printf("generation: %d tokens in %.2f s (%.2f tok/s); cache %llu hits, %llu misses in it\n",
                    (int) out.size() - 1, gen_s, (out.size() - 1) / gen_s, (unsigned long long) (ec_sum([](ExpertCache& e) { return e.hits; }) - h0),
                    (unsigned long long) (ec_sum([](ExpertCache& e) { return e.misses; }) - m0));
    std::printf("generated:");
    for (int t : out) std::printf(" %d", t);
    std::printf("\n");
    std::fflush(stdout);
    if (g_trace) std::fclose(g_trace);
    pop_dump();
    if (g_hot.on) {   // (IK2_HOT: the last answers' picks into the saved scores)
        hot_round(M, true);
        hot_save(M);
        hot_say(stderr, "at the end");
    }
    g_cpu.reset();
    g_offs.lane.reset();
    return 0;
}
