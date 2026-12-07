// Project Maya - qwen4moe
//
// gpu/q4g_backend.cu - the CUDA/HIP q4_dev_ops (docs/qwen4moe/GPU_DESIGN.md 3.1, 3.10; row G12 of section 8): the
// device context of gpu/q4g_ctx.h plus a launcher per kernel family, and make_gpu_dev_ops / make_gpu_backend. The
// families of the landed packages go to their launchers (G2 decode, G3 GEMV, G5 norms and elementwise, G6 HC,
// G7 MoE, G8 attention and QSA, G9 GDN, G10 PLE; the prefill dispatch (4.7) groups a chunk's slots by expert); a family whose
// package has not landed throws "not built" here, and the schedule (q4_dev_forward.cpp) runs G12's own fallback
// kernels for it instead (q4_dev_fb, below; their bodies in gpu/q4k_fb.h, shared with sycl/q4s_backend.cpp): small,
// correct, not fast. The same source builds as CUDA, as HIP and under the CPU emulation
// (tests/qwen4moe/gpu/test_backend.cpp includes it); its SYCL twin is sycl/q4s_backend.cpp.
//
// mm: a prompt (T > 8, contiguous columns) of a type G4's GEMM takes goes to q4g_gemm (bit for bit the GEMV's column),
// or, for a weight class the fast mask lets through and from the size on where it wins, to q4g_gemm_f16 / q4g_gemm_mma
// (4.3). Shorter cuts (T <= 8) go column by column: with set_fast(true) the fast GEMV family (gpu/q4k_gemvf.h) where
// the type has one, else G3's dp4a path for Q4_WQ8TYPES (both quantise the activations once for the cut first).
// Gathered columns (cols) keep the canonical path; the grouped ones (tiles) take q4g_pf_gemm when the prompt switch and
// MAYA_Q4_GPU_GEMM let it, and the canonical grouped GEMM otherwise.

#include "../q4_dev_forward.h"
#include "../q4_dev_hcfast.h"
#include "../q4_dev_mm_multi.h"
#include "../q4_exact.h"
#include "q4a_attn.h"
#include "q4a_moe_exl3.h"
#include "q4a_selftest.h"
#include "q4g_ctx.h"
#include "q4k_decode.h"
#include "q4k_attn.h"
#include "q4k_attn_fast.h"
#include "q4k_attn_pf.h"
#include "q4k_elem.h"
#include "q4k_fb.h"
#include "q4k_gdn.h"
#include "q4k_gdn_fast.h"
#include "q4k_gemv.h"
#include "q4k_gemvf.h"
#include "q4k_gemvp.h"
#include "q4k_dec_mm.h"
#include "q4k_gemvx.h"
#include "q4k_gemm_tc.h"
#include "q4k_pf_tc.h"
#include "q4k_hc.h"
#include "q4k_head.h"
#include "q4k_hcfast.h"
#include "q4k_moe.h"
#include "q4k_moefast.h"
#include "q4k_norm.h"
#include "q4k_pfil.h"
#include "q4k_ple.h"
#include "q4k_qsa.h"
#include "q4k_selftest.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// G4's activation-column scales (gpu/q4g_gemm.cu): one pass over the activation tile a launch
void q4g_csx(q4g_stream_t s, const q4a_mm & a);

// G9's launchers (gpu/q4g_gdn.cu; no header declares them)
void q4g_gdn_conv(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_prep(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_scan(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_wy(q4g_stream_t s, const q4a_gdn & a);
// the tensor-core HC, QSA and GDN prompt paths below are tuned and checked on NVIDIA cards only
#if defined(Q4_GPU_CUDA)
constexpr bool q4g_nv_only = true;
#else
constexpr bool q4g_nv_only = false;
#endif
bool q4g_gdn_wy_tc_supported(const q4a_gdn & a);
void q4g_gdn_wy_tc(q4g_stream_t s, const q4a_gdn & a, float * wy_buf, uint64_t wy_floats);
void q4g_gdn_out(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_fast(q4g_stream_t s, const q4a_gdn_fast & a);
void q4g_gdn_scan_fast_only(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_check();
// G4's launchers (gpu/q4g_gemm.cu; no header declares them)
void q4g_gemm(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_f16(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_mma(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_thin(q4g_stream_t s, const q4a_mm & a);
bool q4g_gemm_supported(uint32_t type);
bool q4g_gemm_mma_supported();
void q4g_gemm_check();
// the batched prompt path's grouped expert GEMM (gpu/q4g_pfil.cu)
void q4g_pf_gemm(q4g_stream_t s, const q4a_mm & a);
void q4g_pf_check();
// G8 fast batched/prefill attention & G11 greedy pick (gpu/q4g_attn.cu, gpu/q4g_head.cu)
bool q4g_attn_prefill_supported();
void q4g_attn_ex_fast(q4g_stream_t s, const q4a_attn & a);
void q4g_attn_prefill(q4g_stream_t s, const q4a_attn & a);
void q4g_greedy_pick(q4g_stream_t s, const q4a_head & a);
q4g_error_t q4g_selftest(q4g_stream_t stream, const q4a_selftest & a);
// EXL3 (gpu/q4g_exl3.cu)
int  q4g_exl3_slices(const q4a_mm & a, int n_cu);
void q4g_exl3_mm(q4g_stream_t s, const q4a_mm & a, int ks, float * xh, float * part);
void q4g_exl3_mm_group(q4g_stream_t s, const q4a_mm & base, const q4a_mm_gm * mats, int n_mat, int max_T, int ks,
                       float * xh, float * part, const int32_t * n_dev);
int  q4g_exl3_fast_ksplit(int n_in, int total_blk, int n_cu, int tc);
void q4g_exl3_fast_mm(q4g_stream_t s, const float * x, int32_t ldx, int32_t T, const q4_wdesc * ws, float * const * ys,
                      const int32_t * ldys, int32_t n_mat, int ksplit, int32_t * counters, float * partials);
bool q4g_exl3_tc_supported();
void q4g_exl3_tc_mm(q4g_stream_t s, const float * x, int32_t ldx, int32_t T, const q4_wdesc * ws, float * const * ys,
                    const int32_t * ldys, int32_t n_mat, uint16_t * xh, float * xsc, uint16_t * w16,
                    uint64_t cap_w16);
void q4g_exl3_fast_check();
// the exact router (gpu/q4g_route.cu)
void q4g_route(q4g_stream_t s, const q4a_route & a);
void q4g_route_merge(q4g_stream_t s, const q4a_route_merge & a);
void q4g_route_check();
void q4g_exl3_check();
// fused hyper-connections (gpu/q4g_hc.cu)
void q4g_hc_repack_up(q4g_stream_t s, const q4a_hc_repack & a);
void q4g_hc_fused(q4g_stream_t s, const q4a_hc_fused & a);
void q4g_hc_fused_check();
// fast fused EXL3 MoE + router (gpu/q4g_moe_exl3.cu)
void q4g_moe_exl3_fast(q4g_stream_t s, const q4a_moe_exl3 & a);
bool q4g_moe_exl3_prefill_supported();
void q4g_moe_exl3_prefill(q4g_stream_t s, const q4a_moe_exl3_prefill & a);
void q4g_moe_exl3_check();

// ================================================================================================================
// the fallback kernels (q4a_fb, q4_dev_forward.h; the bodies in gpu/q4k_fb.h, shared with sycl/q4s_backend.cpp):
// grids sized for seq.T_cap, the live T, n0 and slot read from the device record, so a captured graph replays them

namespace {

template <int OP> __global__ void Q4_LAUNCH_BOUNDS(q4fb_nt) q4fb_elem_entry(const q4a_fb a) {
    q4fb_elementwise<OP>(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4fb_nt) q4fb_steer_proj_entry(const q4a_fb a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4fb_steer_proj_body(q4_item(), lds, a);
}

unsigned q4fb_cdiv(int64_t n, int64_t d) {
    return (unsigned) ((n + d - 1) / d);
}

const char * q4fb_name(int32_t op) {
    switch (op) {
        case q4fb_embed: return "embed";
        case q4fb_tap: return "tap";
        case q4fb_mtp_cat: return "mtp_cat";
        case q4fb_cell_pos: return "cell_pos";
        case q4fb_moe_x: return "moe_x";
        case q4fb_moe_comb: return "moe_comb";
        case q4fb_moe_combine: return "moe_combine";
        case q4fb_last_h: return "last_h";
        case q4fb_steer_add: return "steer_add";
        case q4fb_steer_proj: return "steer_proj";
        default: return "unknown";
    }
}

void q4fb_launch(q4g_stream_t s, const q4a_fb & a) {
    if (a.T <= 0 && (a.seq.step == nullptr || a.seq.T_cap <= 0)) {
        throw q4::error(std::string("GPU backend: the fallback kernel ") + q4fb_name(a.op) + " has no step record");
    }
    const int64_t Tc = a.T > 0 ? a.T : a.seq.T_cap;
    const dim3    nt((unsigned) q4fb_nt);
    void (*k)(const q4a_fb) = nullptr;
    switch (a.op) {
#define Q4FB_ELEM(OP, X, Y)                                                           \
    case OP:                                                                          \
        k = &q4fb_elem_entry<OP>;                                                     \
        Q4_LAUNCH(k, dim3(q4fb_cdiv((X), q4fb_nt), (unsigned) (Y), 1u), nt, 0, s, a); \
        break;
        Q4FB_ELEM(q4fb_embed, a.n, Tc * a.hc)
        Q4FB_ELEM(q4fb_tap, a.n, Tc)
        Q4FB_ELEM(q4fb_mtp_cat, (int64_t) 2 * a.n, Tc * a.hc)
        Q4FB_ELEM(q4fb_cell_pos, 3, Tc)
        Q4FB_ELEM(q4fb_moe_x, a.n, Tc * std::max(a.k_il, 1))
        Q4FB_ELEM(q4fb_moe_comb, a.n, Tc)
        Q4FB_ELEM(q4fb_moe_combine, a.n, Tc)
        Q4FB_ELEM(q4fb_last_h, a.n, 1)
        Q4FB_ELEM(q4fb_steer_add, a.n, Tc * a.hc)
#undef Q4FB_ELEM
        case q4fb_steer_proj: {
            const size_t lb = (size_t) (q4fb_nt / 16 + 1) * sizeof(float);
            k               = &q4fb_steer_proj_entry;
            Q4_LAUNCH(k, dim3((unsigned) (Tc * a.hc)), nt, lb, s, a);
            break;
        }
        default:
            throw q4::error("GPU backend: unknown fallback op " + std::to_string(a.op));
    }
    const q4g_error_t e = Q4G(GetLastError)();
    if (e != Q4G(Success)) {  // design 3.9: the call and the kernel family
        throw q4::error(std::string("GPU backend: the launch of the fallback kernel ") + q4fb_name(a.op) +
                        " (G12 fallbacks) failed: " + Q4G(GetErrorString)(e));
    }
}

void q4fb_check() {
#define Q4FB_CK(OP) q4g_check_kernel(&q4fb_elem_entry<OP>, q4fb_nt, "q4fb_elem<" #OP ">");
    Q4FB_CK(q4fb_embed)
    Q4FB_CK(q4fb_tap)
    Q4FB_CK(q4fb_mtp_cat)
    Q4FB_CK(q4fb_cell_pos)
    Q4FB_CK(q4fb_moe_x)
    Q4FB_CK(q4fb_moe_comb)
    Q4FB_CK(q4fb_moe_combine)
    Q4FB_CK(q4fb_last_h)
    Q4FB_CK(q4fb_steer_add)
#undef Q4FB_CK
    q4g_check_kernel(&q4fb_steer_proj_entry, q4fb_nt, "q4fb_steer_proj");
}

#if defined(Q4_GPU_CUDA)
// Graph-capturable 2-rank zero-copy host-mapped AllReduce for PCIe PHB/NUMA pairs: each rank writes its local
// [T * E] floats to its own bank slot in portable mapped host memory, publishes a system-scope release flag
// (padded to its own 128-byte cache line), spins with system-scope acquire on the peer's flag, and sums the
// peer's slot via L1-bypassing loads (ld.global.cv.v4.f32). Reads tp_ar_base from the device step header so
// CUDA graphs replay without recapturing and dual banks alternate cleanly across consecutive odd/even steps.
constexpr int q4g_tp_ar2_nt = 512;

__device__ __forceinline__ void q4g_st_rel_sys_u32(uint32_t * p, uint32_t v) {
    asm volatile("fence.acq_rel.sys;\n\t"
                 "st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t q4g_ld_acq_sys_u32(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float4 q4g_ld_cv_f4(const float4 * p) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

__global__ void Q4_LAUNCH_BOUNDS(q4g_tp_ar2_nt) q4k_tp_ar2_entry(const q4a_tp_ar2 a) {
    const q4_item  it   = q4_item();
    const uint32_t seq  = a.step->tp_ar_base + a.site + 1u;
    const uint32_t bank = seq & 1u;
    const int      rank = a.rank;
    const int      peer = rank ^ 1;
    const int      tid  = it.tid();
    const int      n_f4 = a.n_floats >> 2;
    float4 *       loc4 = reinterpret_cast<float4 *>(a.local);
    float4 *       my4  = reinterpret_cast<float4 *>(a.data + (size_t) (bank * 2u + (uint32_t) rank) * a.stride);
    const float4 * pr4  = reinterpret_cast<const float4 *>(a.data + (size_t) (bank * 2u + (uint32_t) peer) * a.stride);

    float4 reg[4];
    int    nr = 0;
    for (int i = tid; i < n_f4; i += q4g_tp_ar2_nt) {
        const float4 v = loc4[i];
        my4[i]         = v;
        if (nr < 4) {
            reg[nr++] = v;
        }
    }
    q4_sync(it);
    if (tid == 0) {
        q4g_st_rel_sys_u32(a.flags + (bank * 2u + (uint32_t) rank) * 32u, seq);
        const uint32_t * pf = a.flags + (bank * 2u + (uint32_t) peer) * 32u;
        while (q4g_ld_acq_sys_u32(pf) != seq) {
        }
    }
    q4_sync(it);
    int k = 0;
    for (int i = tid; i < n_f4; i += q4g_tp_ar2_nt) {
        const float4 pv = q4g_ld_cv_f4(pr4 + i);
        const float4 lv = k < 4 ? reg[k] : loc4[i];
        ++k;
        loc4[i] = make_float4(lv.x + pv.x, lv.y + pv.y, lv.z + pv.z, lv.w + pv.w);
    }
}
#endif

// ================================================================================================================
// the per-family profile (Q4_PROF=1): one timing event pair around each launch group, folded per family when the
// queue is drained (q4g_ops::sync below). A debug tool only: it is off unless the variable is set, it records
// nothing for a step of at most 8 inputs (a decode step may be a captured graph, which takes no events), and the
// fold prints one line per family with the chunk's total. Not part of any result: a profile run's numbers do not
// enter the tables as they are (the events cost a few microseconds each).


enum : int {
    PF_GEMM, PF_GEMM_GROUP, PF_GEMV, PF_QUANT, PF_MOE_DISP, PF_MOE_UP, PF_MOE_DOWN, PF_ROUTER,
    PF_ATTN_PREP, PF_QSA_POOL, PF_QSA_SEL, PF_ATTN, PF_GDN, PF_NORM, PF_ELEM, PF_HC_MIX, PF_HC_COMB, PF_PLE, PF_FB,
    PF_COPY, PF_N
};

const char * const pf_names[PF_N] = {"gemm",     "gemm_group", "gemv",    "quant",     "moe_dispatch",
                                     "moe_up",   "moe_down", "router",  "attn_prep", "qsa_pool", "qsa_select",
                                     "attn",     "gdn",      "norm",    "elem",      "hc_mix",   "hc_comb",
                                     "ple",      "fallback", "copy"};

struct pf_state {
    bool         on      = false;
    int          cap     = 0;
    int          used    = 0;  // spans recorded since the last fold
    q4g_event_t * ev     = nullptr;  // 2 events per span
    int32_t *    slot    = nullptr;
    float        ms[PF_N]    = {};
    int64_t      calls[PF_N] = {};
};

pf_state & pf() {
    static pf_state s = [] {
        pf_state     p;
        const char * e = std::getenv("Q4_PROF");
        p.on           = e != nullptr && std::atoi(e) != 0;
        if (p.on) {
            p.cap  = 4096;
            p.ev   = new q4g_event_t[2 * (size_t) p.cap]();
            p.slot = new int32_t[(size_t) p.cap]();
            for (int i = 0; i < 2 * p.cap; ++i) {
                if (Q4G(EventCreate)(&p.ev[i]) != Q4G(Success)) {
                    p.on = false;  // no timing events on this runtime: stay off
                    break;
                }
            }
        }
        return p;
    }();
    return s;
}

// one launch group's span; records nothing when the profile is off, the ring is full, or the step is short (a decode
// step may be a captured graph, and a graph takes no events)
class pf_span {
  public:
    pf_span(q4g_ops_base & o, const q4_launch & l, int fam, bool live) {
        pf_state & p = pf();
        if (!p.on || !live || p.used >= p.cap) {
            return;
        }
        i_      = p.used++;
        s_      = (q4g_stream_t) o.stream(l);
        p.slot[i_] = (int32_t) fam;
        (void) Q4G(EventRecord)(p.ev[2 * (size_t) i_], s_);
    }
    ~pf_span() {
        if (i_ >= 0) {
            (void) Q4G(EventRecord)(pf().ev[2 * (size_t) i_ + 1], s_);
        }
    }
    pf_span(const pf_span &)            = delete;
    pf_span & operator=(const pf_span &) = delete;

  private:
    int          i_ = -1;
    q4g_stream_t s_ = nullptr;
};

// the queue is drained: fold the chunk's spans and print one line per family, largest first
void pf_fold() {
    pf_state & p = pf();
    if (!p.on || p.used == 0) {
        return;
    }
    float tot = 0.0f;
    for (int i = 0; i < p.used; ++i) {
        float ms = 0.0f;
        if (Q4G(EventElapsedTime)(&ms, p.ev[2 * (size_t) i], p.ev[2 * (size_t) i + 1]) != Q4G(Success)) {
            continue;
        }
        p.ms[p.slot[i]] += ms;
        ++p.calls[p.slot[i]];
        tot += ms;
    }
    int order[PF_N];
    for (int i = 0; i < PF_N; ++i) {
        order[i] = i;
    }
    std::sort(order, order + PF_N, [&](int a, int b) { return p.ms[a] > p.ms[b]; });
    std::printf("prof: %" PRId64 " us of device time in %d groups:\n", (int64_t) (tot * 1000.0f), p.used);
    for (int k = 0; k < PF_N; ++k) {
        const int i = order[k];
        if (p.calls[i] == 0) {
            continue;
        }
        const int64_t us   = (int64_t) (p.ms[i] * 1000.0f + 0.5f);           // microseconds, the group total
        const int64_t pc   = (int64_t) (1000.0f * p.ms[i] / (tot > 0.0f ? tot : 1.0f) + 0.5f);  // tenths of a %
        const int64_t each = p.calls[i] > 0 ? us / p.calls[i] : 0;
        std::printf("  %-13s %8" PRId64 " us %3" PRId64 ".%" PRId64 "%% %6" PRId64 " groups %7" PRId64
                    " us/group\n",
                    pf_names[i], us, pc / 10, pc % 10, (int64_t) p.calls[i], each);
    }
    std::fflush(stdout);
    for (int i = 0; i < PF_N; ++i) {
        p.ms[i]    = 0.0f;
        p.calls[i] = 0;
    }
    p.used = 0;
}


// ================================================================================================================
// the ops object

class q4g_ops final : public q4g_ops_base, public q4_dev_fb, public q4_dev_mm_multi_ops, public q4_dev_hcfast_ops {
  public:
    explicit q4g_ops(const std::vector<int> & devices) : q4g_ops_base(devices) {
        for (int d = 0; d < n_devices(); ++d) {
            (void) stream(q4_launch{d, q4_queue_compute});  // the current device for the checks (rule R4)
            q4g_gemv_check();
            q4g_gemm_check();
            q4g_gemv_fast_check();
            q4g_gemv_multi_check();
            q4g_gemv_exact_check();
            q4g_dec_mm_check();
            q4g_moevf_check();
            q4g_moef_check();
#if defined(Q4_GPU_CUDA)
            sm86_.push_back(info(d).arch == "sm_86");
#endif
            q4g_norm_check();
            q4g_elem_check();
            q4g_gdn_check();
            q4g_gdn_fast_check();
            q4g_gemm_tc_check();
            q4g_pf_tc_check();
            q4g_attn_pf_check();
            q4g_hc_check();
            q4g_hcfast_check();
            q4g_head_check();
            q4g_ple_check();
            q4g_moe_check();
            q4g_pf_check();
            q4g_attn_check();
            q4g_attn_fast_check();
            q4g_qsa_check();
            q4g_decode_check();
            q4g_exl3_check();
            q4g_exl3_fast_check();
            q4g_route_check();
            q4g_hc_fused_check();
            q4g_moe_exl3_check();
            q4fb_check();
#if defined(Q4_GPU_CUDA)
            q4g_check_kernel(&q4k_tp_ar2_entry, q4g_tp_ar2_nt, "q4k_tp_ar2");
#endif
            (void) n_cu(d);
            (void) q8_buf(d, 65536u);
            (void) x3_buf(d, 131072u);
            (void) x3_part(d, 2u * 1024u * 1024u);
            (void) x3_cnt(d, 4096u);
            (void) x3_meta(d, 16384u);
        }
    }
    ~q4g_ops() override {
        free_pool(q8_);
        free_pool(x3_);
        free_pool(x3p_);
        free_pool(x3c_);
        free_pool(x3m_);
        for (size_t d = 0; d < tc_.size(); ++d) {
            try {
                release((int) d, tc_[d].w16, q4_mem::device);
                release((int) d, tc_[d].w16_lo, q4_mem::device);
                release((int) d, tc_[d].x16, q4_mem::device);
                release((int) d, tc_[d].x16_lo, q4_mem::device);
                release((int) d, tc_[d].inv_wr, q4_mem::device);
                release((int) d, tc_[d].inv_cs, q4_mem::device);
                release((int) d, tc_[d].hc_gate, q4_mem::device);
            } catch (...) {
            }
        }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        for (size_t d = 0; d < moe_dma_.size(); ++d) {
            moe_dma_state & st_d = moe_dma_[d];
            if (st_d.inited) {
                (void) stream(q4_launch{(int) d, q4_queue_compute});
                if (st_d.h_meta != nullptr) {
                    (void) q4g_free_host(st_d.h_meta);
                }
                if (st_d.ev_tc != nullptr) {
                    (void) Q4G(EventDestroy)(st_d.ev_tc);
                }
                for (int i = 0; i < 2; ++i) {
                    if (st_d.ev_dma[i] != nullptr) {
                        (void) Q4G(EventDestroy)(st_d.ev_dma[i]);
                    }
                    if (st_d.ev_comp[i] != nullptr) {
                        (void) Q4G(EventDestroy)(st_d.ev_comp[i]);
                    }
                }
                for (int i = 0; i < 4; ++i) {
                    if (st_d.ev_ring[i] != nullptr) {
                        (void) Q4G(EventDestroy)(st_d.ev_ring[i]);
                    }
                }
            }
        }
#endif
    }
    void graph_begin(const q4_launch & l) override {
        q4g_ops_base::graph_begin(l);
        capturing_ = true;
    }
    int graph_end(const q4_launch & l) override {
        capturing_ = false;
        return q4g_ops_base::graph_end(l);
    }

    void set_fast(bool on) override {
        fast_ = on;
        any_fast_ |= on;
    }
    void set_prefill_fast(bool on) override { prefill_fast_ = on; }
    void set_prompt_fast(bool on) override { prompt_fast_ = on; }
    void set_fast_class(uint32_t cls) override { fast_cls_ = cls; }
    void sync(const q4_launch & l) override {
        q4g_ops_base::sync(l);
        pf_fold();
    }
    void reserve_fast(int dev, uint64_t floats) override {
        if (floats > 0) {
            (void) get_scratch(q8_, dev, floats);
        }
    }

    void fb(const q4_launch & l, const q4a_fb & a) override {
        pf_span pf(*this, l, PF_FB, a.seq.T_cap > 8);
        q4fb_launch(st(l), a);
    }

    bool mm_group_built() const override { return true; }
    bool mm_split_built() const override { return true; }

    bool route_built() const override { return true; }
    void route(const q4_launch & l, const q4a_route & a) override { q4g_route(st(l), a); }
    void route_merge(const q4_launch & l, const q4a_route_merge & a) override { q4g_route_merge(st(l), a); }

    bool hc_fused_built() const override { return true; }
    void hc_repack_up(const q4_launch & l, const q4a_hc_repack & a) override { q4g_hc_repack_up(st(l), a); }
    void hc_fused(const q4_launch & l, const q4a_hc_fused & a) override { q4g_hc_fused(st(l), a); }

    bool exl3_fast_built() const override { return true; }
    void exl3_mm_multi(const q4_launch & l, const float * x, int32_t ldx, int32_t T, const q4_wdesc * ws,
                       float * const * ys, const int32_t * ldys, int32_t n_mat) override {
        if (T <= 0 || n_mat <= 0) {
            return;
        }
        if (prefill_fast_ && T >= 16 && q4g_exl3_tc_supported()) {
            const uint64_t xh_f = ((uint64_t) T * (uint64_t) ws[0].n_in + 1u) / 2u;
            const uint64_t sc_o = (xh_f + 3u) & ~(uint64_t) 3u;
            const uint64_t t_al = ((uint64_t) T + 3u) & ~(uint64_t) 3u;
            float *        buf  = x3_buf(l.dev, sc_o + 2u * t_al + 4u);
            uint16_t *     w16  = nullptr;
            uint64_t       cap  = 0;
            if (T >= 128) {
                uint64_t max_w = 0;
                for (int i = 0; i < n_mat; ++i) {
                    const uint64_t elems = (uint64_t) ws[i].n_out * (uint64_t) ws[i].n_in;
                    if (elems > max_w) {
                        max_w = elems;
                    }
                }
                const uint64_t      req = std::min<uint64_t>(max_w, 16ULL << 20);
                const q4g_tc_bufs & tb  = tc_buf(l.dev, req, 0, 0, 0, 0, false);
                w16                     = tb.w16;
                cap                     = tb.cap_w16;
            }
            q4g_exl3_tc_mm(st(l), x, ldx, T, ws, ys, ldys, n_mat, reinterpret_cast<uint16_t *>(buf), buf + sc_o, w16,
                           cap);
            return;
        }
        int total_blk = 0;
        for (int i = 0; i < n_mat; ++i) {
            total_blk += ws[i].n_out >> 7;
        }
        const int tc = T <= 1 ? 1 : T == 2 ? 2 : T == 3 ? 3 : T <= 4 ? 4 : 8;
        const int ks = q4g_exl3_fast_ksplit(ws[0].n_in, total_blk, n_cu(l.dev), tc);
        int32_t * ct = ks > 1 ? x3_cnt(l.dev, (uint64_t) total_blk) : nullptr;
        const int tn = T < 8 ? T : 8;
        float *   pt = ks > 1 ? x3_part(l.dev, (uint64_t) ks * (uint64_t) tn * (uint64_t) total_blk * 128u) : nullptr;
        q4g_exl3_fast_mm(st(l), x, ldx, T, ws, ys, ldys, n_mat, ks, ct, pt);
    }

    bool moe_exl3_fast_built() const override { return true; }
    void moe_exl3_fast(const q4_launch & l, const q4a_moe_exl3 & a0) override {
        if (a0.T <= 0) {
            return;
        }
        q4a_moe_exl3  a       = a0;
        const int     spt     = a.k_il + (a.has_sh ? 1 : 0);
        const int     S_tot   = a.T * spt;
        const int     n_ctr_a = S_tot * (a.n_ff >> 7);
        const int     n_ctr_b = a.T * (a.n_embd >> 7);
        const int     ctr_b_o = (q4a_moe_meta_ctr_a + n_ctr_a + 15) & ~15;
        a.ctr_b_off           = ctr_b_o;
        a.meta                = x3_meta(l.dev, (uint64_t) (ctr_b_o + n_ctr_b));
        const auto al4        = [](uint64_t n) { return (n + 3u) & ~(uint64_t) 3u; };
        const uint64_t n_wts  = al4((uint64_t) S_tot);
        const uint64_t n_gu   = al4((uint64_t) S_tot * (uint64_t) a.n_ff);
        const uint64_t n_dout = al4((uint64_t) S_tot * (uint64_t) a.n_embd);
        float *        ws     = x3_part(l.dev, n_wts + 3u * n_gu + n_dout);
        a.wts                 = ws;
        a.gu_g                = ws + n_wts;
        a.gu_u                = ws + n_wts + n_gu;
        a.act_had             = ws + n_wts + 2u * n_gu;
        a.d_out               = ws + n_wts + 3u * n_gu;
        q4g_moe_exl3_fast(st(l), a);
    }

    bool moe_exl3_prefill_built() const override { return prefill_fast_ && q4g_moe_exl3_prefill_supported(); }
    void moe_exl3_prefill(const q4_launch & l, const q4a_moe_exl3_prefill & a0) override {
        if (a0.T <= 0) {
            return;
        }
        q4a_moe_exl3_prefill a  = a0;
        const uint64_t       S  = (uint64_t) a.T * (uint64_t) a.k_il;
        const uint64_t       mt = (uint64_t) a.ne + (S + 63u) / 64u;
        a.max_tiles             = (int32_t) mt;
        const auto al4          = [](uint64_t n) { return (n + 3u) & ~(uint64_t) 3u; };
        const uint64_t o_cnt    = 0u;
        const uint64_t o_off    = o_cnt + al4(256u);
        const uint64_t o_cur    = o_off + al4(257u);
        const uint64_t o_te     = o_cur + al4(256u);
        const uint64_t o_tp     = o_te + al4(mt);
        const uint64_t o_tm     = o_tp + al4(mt);
        const uint64_t o_nt     = o_tm + al4(mt);
        const uint64_t o_sel    = o_nt + al4(2u);
        const uint64_t o_ss     = o_sel + al4(S);
        int32_t *      meta     = x3_meta(l.dev, o_ss + al4(S));
        a.exp_cnt               = meta + o_cnt;
        a.exp_off               = meta + o_off;
        a.exp_cur               = meta + o_cur;
        a.tile_e                = meta + o_te;
        a.tile_pos              = meta + o_tp;
        a.tile_m                = meta + o_tm;
        a.n_tiles               = meta + o_nt;
        a.sel                   = meta + o_sel;
        a.sorted_slot           = meta + o_ss;
        const uint64_t n_w      = al4(S);
        float *        fw       = x3_part(l.dev, 2u * n_w);
        a.wts                   = fw;
        a.sorted_wt             = fw + n_w;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (a.phase == 0 && a.n_ram > 0 && a.cpu_mask == nullptr && a.ram_ids != nullptr &&
            a.ram_gate != nullptr && a.ram_up != nullptr && a.ram_down != nullptr &&
            a.gate.stride > 0 && a.up.stride > 0 && a.down.stride > 0 && !capturing_) {
            const auto     al256 = [](uint64_t n) { return (n + 255u) & ~(uint64_t) 255u; };
            const uint64_t eb_g  = a.gate.stride;
            const uint64_t eb_u  = a.up.stride;
            const uint64_t eb_d  = a.down.stride;
            const uint64_t off_u = al256(eb_g);
            const uint64_t off_d = off_u + al256(eb_u);
            const uint64_t eb_t  = off_d + al256(eb_d);
            // Double-buffer RAM expert DMA across idle arena tail (stage[0], ~36 MiB) + idle tc_buf.w16 (stage[1],
            // 64 MiB), or split tc_buf.w16 (2 x 32 MiB) when no arena tail is available -> 2 batches, 0 extra VRAM.
            const q4g_tc_bufs & tb   = tc_buf(l.dev, 32ULL << 20, 0, 0, 0, 0, false);
            const uint64_t      tc_b = (tb.cap_w16 * sizeof(uint16_t)) & ~(uint64_t) 255u;
            uint8_t *           stage[2]  = {nullptr, nullptr};
            uint64_t            buf_b[2]  = {0, 0};
            if (a.dma_buf != nullptr && a.dma_buf_bytes > 32768u + eb_t && tb.w16 != nullptr && tc_b > 32768u + eb_t) {
                stage[0] = a.dma_buf;
                buf_b[0] = a.dma_buf_bytes & ~(uint64_t) 255u;
                stage[1] = reinterpret_cast<uint8_t *>(tb.w16);
                buf_b[1] = tc_b;
            } else if (tb.w16 != nullptr) {
                const uint64_t hb = ((tb.cap_w16 / 2u) * sizeof(uint16_t)) & ~(uint64_t) 255u;
                stage[0]          = reinterpret_cast<uint8_t *>(tb.w16);
                stage[1]          = stage[0] + hb;
                buf_b[0]          = hb;
                buf_b[1]          = hb;
            }
            if (stage[0] != nullptr && stage[1] != nullptr && buf_b[0] > 32768u + eb_t && buf_b[1] > 32768u + eb_t) {
                const uint64_t usable[2] = {buf_b[0] - 32768u, buf_b[1] - 32768u};
                const int      cap[2]    = {(int) std::min<uint64_t>(48u, usable[0] / eb_t),
                                            (int) std::min<uint64_t>(48u, usable[1] / eb_t)};
                int            b_off[17];
                int            n_batches = 0;
                b_off[0]                 = 0;
                while (b_off[n_batches] < a.n_ram && n_batches < 16) {
                    const int c = cap[n_batches & 1];
                    b_off[n_batches + 1] = std::min(a.n_ram, b_off[n_batches] + c);
                    ++n_batches;
                }
                if (b_off[n_batches] == a.n_ram && n_batches >= 1 && n_batches <= 16) {
                    moe_dma_state & dm = get_moe_dma(l.dev);
                    const int       rs = dm.ring_cur;
                    dm.ring_cur        = (rs + 1) & 3;
                    if (dm.ring_used[rs]) {
                        Q4G_CHECK(Q4G(EventSynchronize)(dm.ev_ring[rs]));
                    }
                    uint8_t * const d_meta[2] = {stage[0] + usable[0], stage[1] + usable[1]};
                    // Device metadata layout in d_meta[buf] (32 KiB):
                    //   [0..255]: sub_mask[256] | [256..2303]: tab_g[256] | [2304..4351]: tab_u[256]
                    //   [4352..6399]: tab_d[256] | [6400..6655]: vram_mask[256] (in d_meta[0])
                    constexpr size_t k_tab_b   = 256u * sizeof(const uint8_t *);
                    constexpr size_t k_batch_h = 256u + 3u * k_tab_b;  // 6400 B per batch
                    uint8_t * const  h_slot    = static_cast<uint8_t *>(dm.h_meta) + (size_t) rs * k_moe_dma_slot_b;
                    uint8_t * const  h_vmask   = h_slot;
                    std::memset(h_vmask, 0, 256u);
                    for (int e = 0; e < a.ne; ++e) {
                        h_vmask[e] = 1u;
                    }
                    for (int i = 0; i < a.n_ram; ++i) {
                        const int e = a.ram_ids[i];
                        if (e >= 0 && e < a.ne) {
                            h_vmask[e] = 0u;
                        }
                    }

                    const q4g_stream_t sc = st(l);
                    const q4g_stream_t sd = st({l.dev, q4_queue_copy});
                    Q4G_CHECK(Q4G(EventRecord)(dm.ev_tc, sc));
                    Q4G_CHECK(Q4G(StreamWaitEvent)(sd, dm.ev_tc, 0));

                    auto issue_dma = [&](int b) {
                        const int       buf   = b & 1;
                        const int       i0    = b_off[b];
                        const int       i1    = b_off[b + 1];
                        uint8_t * const h_b   = h_slot + 256u + (size_t) b * k_batch_h;
                        uint8_t * const h_msk = h_b;
                        const uint8_t ** h_tg = reinterpret_cast<const uint8_t **>(h_b + 256u);
                        const uint8_t ** h_tu = reinterpret_cast<const uint8_t **>(h_b + 256u + k_tab_b);
                        const uint8_t ** h_td = reinterpret_cast<const uint8_t **>(h_b + 256u + 2u * k_tab_b);
                        std::memset(h_b, 0, k_batch_h);
                        for (int i = i0; i < i1; ++i) {
                            const int        e     = a.ram_ids[i];
                            uint8_t * const  dst_e = stage[buf] + (uint64_t) (i - i0) * eb_t;
                            const uint8_t *  sg    = a.ram_gate[i];
                            const uint8_t *  su    = a.ram_up[i];
                            const uint8_t *  sdn   = a.ram_down[i];
                            h_msk[e]               = 1u;
                            h_tg[e]                = dst_e;
                            h_tu[e]                = dst_e + off_u;
                            h_td[e]                = dst_e + off_d;
                            if (su == sg + off_u && sdn == sg + off_d && off_u == eb_g && (off_d - off_u) == eb_u) {
                                Q4G_CHECK(Q4G(MemcpyAsync)(dst_e, sg, (size_t) (off_d + eb_d),
                                                           Q4G(MemcpyHostToDevice), sd));
                            } else {
                                Q4G_CHECK(Q4G(MemcpyAsync)(dst_e, sg, (size_t) eb_g, Q4G(MemcpyHostToDevice), sd));
                                Q4G_CHECK(
                                    Q4G(MemcpyAsync)(dst_e + off_u, su, (size_t) eb_u, Q4G(MemcpyHostToDevice), sd));
                                Q4G_CHECK(
                                    Q4G(MemcpyAsync)(dst_e + off_d, sdn, (size_t) eb_d, Q4G(MemcpyHostToDevice), sd));
                            }
                        }
                        Q4G_CHECK(Q4G(MemcpyAsync)(d_meta[buf], h_b, k_batch_h, Q4G(MemcpyHostToDevice), sd));
                        Q4G_CHECK(Q4G(EventRecord)(dm.ev_dma[buf], sd));
                    };

                    // Kick off Batch 0 (and Batch 1 if present) immediately on copy stream to overlap with VRAM compute!
                    issue_dma(0);
                    if (n_batches > 1) {
                        issue_dma(1);
                    }

                    // Compute stream: route + full scatter + VRAM experts Stage A & B.
                    uint8_t * const d_vmask = d_meta[0] + k_batch_h;
                    Q4G_CHECK(Q4G(MemcpyAsync)(d_vmask, h_vmask, 256u, Q4G(MemcpyHostToDevice), sc));
                    q4a_moe_exl3_prefill ap1 = a;
                    ap1.phase                = 1;
                    ap1.cpu_mask             = nullptr;
                    q4g_moe_exl3_prefill(sc, ap1);

                    q4a_moe_exl3_prefill av = a;
                    av.phase                = 4;
                    av.cpu_mask             = d_vmask;
                    q4g_moe_exl3_prefill(sc, av);

                    // Compute each staged RAM batch on GDDR7 while copy stream double-buffers ahead.
                    for (int b = 0; b < n_batches; ++b) {
                        const int buf = b & 1;
                        const int i0  = b_off[b];
                        const int i1  = b_off[b + 1];
                        Q4G_CHECK(Q4G(StreamWaitEvent)(sc, dm.ev_dma[buf], 0));
                        q4a_moe_exl3_prefill ab = a;
                        ab.phase                = 4;
                        ab.cpu_mask             = d_meta[buf];
                        ab.gate.table           = reinterpret_cast<const uint8_t * const *>(d_meta[buf] + 256u);
                        ab.up.table             = reinterpret_cast<const uint8_t * const *>(d_meta[buf] + 256u + k_tab_b);
                        ab.down.table           = reinterpret_cast<const uint8_t * const *>(d_meta[buf] + 256u + 2u * k_tab_b);
                        ab.max_tiles            = std::min(a.max_tiles, (i1 - i0) + (int32_t) ((S + 63u) / 64u));
                        q4g_moe_exl3_prefill(sc, ab);
                        Q4G_CHECK(Q4G(EventRecord)(dm.ev_comp[buf], sc));
                        if (b + 2 < n_batches) {
                            Q4G_CHECK(Q4G(StreamWaitEvent)(sd, dm.ev_comp[buf], 0));
                            issue_dma(b + 2);
                        }
                    }
                    q4a_moe_exl3_prefill ap3 = a;
                    ap3.phase                = 3;
                    q4g_moe_exl3_prefill(sc, ap3);
                    Q4G_CHECK(Q4G(EventRecord)(dm.ev_ring[rs], sc));
                    dm.ring_used[rs] = true;
                    return;
                }
            }
        }
#endif
        q4g_moe_exl3_prefill(st(l), a);
    }

    bool gdn_fast_built() const override { return true; }
    void gdn_fast(const q4_launch & l, const q4a_gdn_fast & a) override { q4g_gdn_fast(st(l), a); }
    void gdn_scan_fast(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_scan_fast_only(st(l), a); }

    bool attn_fast_built() const override { return true; }
    void attn_prep_v2(const q4_launch & l, const q4a_attn_prep & a) override { q4g_attn_prep(st(l), a); }
    void qsa_pool_v2(const q4_launch & l, const q4a_qsa_pool & a, int32_t pools_cap) override {
        q4g_qsa_pool(st(l), a, pools_cap);
    }
    void qsa_select_v2(const q4_launch & l, const q4a_qsa_sel & a, int32_t max_pools, int32_t ta) override {
        q4g_qsa_select(st(l), a, max_pools, ta);
    }
    void attn_fast(const q4_launch & l, const q4a_attn & a0) override {
        q4a_attn       a      = a0;
        const uint64_t t_part = (uint64_t) (a.seq.T_cap < q4a_attn_ta ? a.seq.T_cap : q4a_attn_ta);
        const uint64_t np     = t_part * (uint64_t) a.nh * (uint64_t) a.ns_max * 260u;
        a.part                = x3_part(l.dev, np);
        q4g_attn_ex_fast(st(l), a);
    }
    bool attn_prefill_built() const override { return prefill_fast_ && q4g_attn_prefill_supported(); }
    void attn_prefill(const q4_launch & l, const q4a_attn & a) override { q4g_attn_prefill(st(l), a); }

    bool ple_built() const override { return true; }

    bool head_built() const override { return true; }
    void embed(const q4_launch & l, const q4a_head & a) override { q4g_embed(st(l), a); }
    void mtp_in(const q4_launch & l, const q4a_head & a) override { q4g_mtp_in(st(l), a); }
    void draft_pick(const q4_launch & l, const q4a_head & a0) override {
        q4a_head a = a0;
        if (a.part == nullptr && a.scratch == nullptr && a.n_vocab > 4096) {
            constexpr int32_t np = 128;
            a.n_part             = np;
            a.part = reinterpret_cast<q4a_top *>(x3_meta(l.dev, (uint64_t) np * (uint64_t) Q4A_DRAFT_K * 2u));
        }
        q4g_draft_pick(st(l), a);
    }
    void greedy_pick(const q4_launch & l, const q4a_head & a0) override {
        q4a_head a = a0;
        if (a.part == nullptr) {
            constexpr int32_t np = 128;
            a.n_part             = np;
            a.part = reinterpret_cast<q4a_top *>(x3_meta(l.dev, (uint64_t) a.n_max * (uint64_t) np * 2u));
        }
        q4g_greedy_pick(st(l), a);
    }
#if defined(Q4_GPU_CUDA)
    bool tp_ar2_built() const override { return true; }
    void tp_ar2(const q4_launch & l, const q4a_tp_ar2 & a) override {
        if (a.local == nullptr || a.data == nullptr || a.flags == nullptr || a.step == nullptr ||
            (a.rank != 0 && a.rank != 1) || a.n_floats <= 0 || (a.n_floats & 3) != 0 ||
            (uint32_t) a.n_floats > a.stride) {
            throw q4::error("q4g_tp_ar2: bad arguments");
        }
        void (*k)(const q4a_tp_ar2) = &q4k_tp_ar2_entry;
        Q4_LAUNCH(k, dim3(1u, 1u, 1u), dim3((unsigned) q4g_tp_ar2_nt), 0, st(l), a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
#endif
    uint64_t scratch_gen() const override { return scratch_gen_; }

    void mm_group(const q4_launch & l, const q4a_mm & base, const q4a_mm_gm * mats, int32_t n_mat, int32_t max_T,
                  const int32_t * n_dev) override {
        if (n_mat <= 0) {
            return;
        }
        const int ks = q4g_exl3_slices(base, n_cu(l.dev));  // (the single product's split: the same sums)
        float *   xh = x3_buf(l.dev, (uint64_t) n_mat * (uint64_t) max_T * (uint64_t) base.w.n_in);
        float *   pt = ks > 1 ? x3_part(l.dev, (uint64_t) n_mat * (uint64_t) ks * (uint64_t) max_T *
                                             (uint64_t) base.w.n_out)
                              : nullptr;
        q4g_exl3_mm_group(st(l), base, mats, n_mat, max_T, ks, xh, pt, n_dev);
    }

    void mm(const q4_launch & l, const q4a_mm & a) override {
        const q4g_stream_t s = st(l);
        if (a.T <= 0 || a.w.n_out == 0) {
            return;
        }
        if (q4::is_exl3_type(a.w.type)) {  // gpu/q4g_exl3.cu: its own input transform, product and output transform
            const int ks = q4g_exl3_slices(a, n_cu(l.dev));
            float *   xh = x3_buf(l.dev, (uint64_t) 8 * (uint64_t) a.w.n_in);
            float *   pt = ks > 1 ? x3_part(l.dev, (uint64_t) ks * 8 * (uint64_t) a.w.n_out) : nullptr;
            q4g_exl3_mm(s, a, ks, xh, pt);
            return;
        }
#if !defined(Q4_GPU_EMU)
        if (prefill_fast_ && a.T >= 16 && a.cols == nullptr && a.tiles == nullptr && a.w_hi == nullptr &&
            a.w.experts == nullptr && a.w.expert_stride == 0 && a.epi == q4_epi_none && a.w.n_out <= 32 &&
            (a.w.n_in & 7) == 0 && (a.ldx & 3) == 0 && (a.w.type == q4::T_F16 || a.w.type == q4::T_F32)) {
            q4g_gemm_thin(s, a);
            return;
        }
        if (prefill_fast_ && a.T >= 16 && a.cols == nullptr && a.tiles == nullptr && a.w_hi == nullptr &&
            a.w.experts == nullptr && a.w.expert_stride == 0 && q4g_gemm_mma_supported() &&
            q4g_gemm_supported(a.w.type)) {
            q4g_gemm_mma(s, a);
            return;
        }
#endif
        // a prompt (T > 8) of a type G4's GEMM takes: the canonical GEMM (bit for bit the GEMV's column), or, for a
        // class the fast mask lets through and from the size on where it wins, the matrix-unit body (4.3). The F16
        // body is the A/B (MAYA_Q4_GPU_GEMM=f16) and never chosen by itself: measured on a V100 at T = 65 .. 114 it
        // is the slowest of the three (108.2 tok/s of prompt against the canonical GEMM's 114.8 and the
        // matrix-unit body's 113.3), and below T = 256 the canonical body wins (and it is the exact one). The
        // batched prompt switch (4.7) gates them as well: MAYA_Q4_GPU_PREFILL=0 leaves every prompt GEMM canonical
        const int  gemm_k = gemm_env();
        if (gemm_k != 4 && a.T > 8 && a.cols == nullptr && a.tiles == nullptr && a.w_hi == nullptr &&
            q4g_gemm_supported(a.w.type)) {
#if defined(Q4_GPU_HIP)
            // AMD: the prompt body serves every class, not only a mask class. A class the mask keeps canonical at a
            // decode step (the GDN's, whose fast GEMV does not clear the golden gate) has no fast path to prefer at a
            // prompt either, and the canonical GEMM reads it 3.2x slower (2235 us a launch against 701 at a 512-input
            // chunk, Radeon 8065S): at a prompt the batched body is the design's (its own 2e-3 bar), so the mask has
            // nothing to say about a prompt - only about a step.
            const bool tc_ok = (fast_ || prompt_fast_) && gemmtc_ && gemm_k == 0 && a.T >= 128 &&
                               q4g_gemm_tc_supported();
            const bool ok    = (fast_ || prompt_fast_) && q4g_gemm_mma_supported();
#else
            const bool tc_ok = any_fast_ && prompt_fast_ && gemmtc_ && gemm_k == 0 && a.T >= 128 &&
                               q4g_gemm_tc_supported();
            const bool ok    = fast_ && prompt_fast_ && q4g_gemm_mma_supported();  // a mask class, while the prompt path runs
#endif
            pf_span pf(*this, l, PF_GEMM, true);
            if (tc_ok) {
                const int64_t       ldk = (a.w.n_in + 31) & ~31;
                if (q4g_nv_only && fast_cls_ == q4fast_hc && q4g_hc_down_tc_supported(a)) {
                    const q4g_tc_bufs & tb = tc_buf(l.dev, (uint64_t) a.w.n_out * ldk, 0, a.w.n_out, 0, 0, false);
                    q4g_hc_down_tc(s, a, tb);
                    return;
                }
                const q4g_tc_bufs & tb  = tc_buf(l.dev, (uint64_t) a.w.n_out * (uint64_t) ldk,
                                                 (uint64_t) a.T * (uint64_t) ldk, (uint64_t) a.w.n_out,
                                                 (uint64_t) a.T, 0);
#if defined(Q4_GPU_HIP)
                const bool use_fp22 = (fast_cls_ == q4fast_router || fast_cls_ == q4fast_head || fast_cls_ == 0);
#else
                const bool use_fp22 = (fast_cls_ == q4fast_gdn || fast_cls_ == q4fast_router || fast_cls_ == q4fast_head || fast_cls_ == 0);
#endif
                q4g_gemm_tc(s, a, tb, false, use_fp22);
            } else
            if (!ok || (gemm_k == 0 && a.T < gemm_mma_min_)) {
                q4g_gemm(s, a);
            } else if (gemm_k == 2) {
                q4g_gemm_f16(s, a);
            } else {
#if defined(Q4_GPU_HIP)
                // the AMD prompt body: its activation-column scales once for the launch, in the same scratch the
                // fast GEMV's quantised inputs use (q8_buf: per context, reserved for T_cap columns of the widest
                // input)
                if (!csx_on()) {
                    q4g_gemm_mma(s, a);
                } else {
                    q4a_mm c = a;
                    q4a_mm q = a;
                    q.y      = q8_buf(l.dev, (uint64_t) a.T);
                    q.ldy    = 1;
                    q4g_csx(s, q);
                    c.csx = q.y;
                    q4g_gemm_mma(s, c);
                }
#else
                q4g_gemm_mma(s, a);
#endif
            }
            return;
        }
        // a grouped launch (tiles): the prefill MoE's expert blocks (4.7). The F16 grouped body (gpu/q4k_pfil.h,
        // decodes each weight row once per 64-column tile) is opt-in: it is the one fast body whose F16 staging of
        // the columns and the weights moves a prompt's logits measurably (a 25-prefix A/B against the canonical
        // grouped body: KL max 1.5e-2, one flip at a 0.078 margin, for ~5% of a 512-token chunk), so the default
        // keeps the canonical grouped GEMM (bit for bit the per-slot path) and MAYA_Q4_GPU_GEMM=f16|mma selects it.
        if (a.tiles != nullptr && a.cols != nullptr && q4g_gemm_supported(a.w.type)) {
            pf_span pf(*this, l, PF_GEMM_GROUP, true);
            const int g = gemm_env();
            // from four full tiles' worth of columns on (a chunk of 256 inputs at eight slots): below that the
            // dispatch's tiles are narrower than a quarter of its 64 columns and the canonical grouped GEMM, which
            // shares a decode between 4 columns only, is the better and the exact one
#if defined(Q4_GPU_HIP)
            // AMD: pre-converted X_f16 + wave32 WMMA grouped MoE when supported; falls back to the AMD grouped body.
            if (prompt_fast_ && gemmtc_ && g == 0 && a.T >= 2048 && q4g_pf_tc_supported()) {
                const int64_t       ldk = (a.w.n_in + 31) & ~31;
                const q4g_tc_bufs & tb =
                    tc_buf(l.dev, 0, (uint64_t) a.T * (uint64_t) ldk, 0, (uint64_t) a.T, 0, false);
                q4g_pf_tc(s, a, tb);
                return;
            }
            // AMD: the grouped body is the default of a prompt (its matrix-unit body is the design's, run to run
            // bit-identical: tests/qwen4moe/gpu_real/q4_real_pfil_amd.cpp); MAYA_Q4_GPU_GEMM=canon keeps the
            // canonical grouped GEMM for the A/B
            const bool pf_ok = prompt_fast_ && g != 1 && a.T >= 2048;
#else
            if (prompt_fast_ && gemmtc_ && g == 0 && a.T >= 2048 && q4g_pf_tc_supported()) {
                const int64_t       ldk = (a.w.n_in + 31) & ~31;
                const q4g_tc_bufs & tb =
                    tc_buf(l.dev, 0, (uint64_t) a.T * (uint64_t) ldk, 0, (uint64_t) a.T, 0, false);
                q4g_pf_tc(s, a, tb);
                return;
            }
            const bool pf_ok = prompt_fast_ && (g == 2 || g == 3) && a.T >= 2048;
#endif
            if (pf_ok) {
#if defined(Q4_GPU_HIP)
                // the column scales once for the launch, as for the dense bodies above
                if (!csx_on()) {
                    q4g_pf_gemm(s, a);
                } else {
                    q4a_mm c = a;
                    q4a_mm q = a;
                    q.y      = q8_buf(l.dev, (uint64_t) a.T);
                    q.ldy    = 1;
                    q4g_csx(s, q);
                    c.csx = q.y;
                    q4g_pf_gemm(s, c);
                }
#else
                q4g_pf_gemm(s, a);
#endif
            } else {
                q4g_gemm(s, a);
            }
            return;
        }
        // T <= 8 column by column: the fast GEMV family (gpu/q4g_gemvf.cu) for a class the mask lets through and a
        // type it has; else G3's dp4a path for a mask class of Q4_WQ8TYPES; else the canonical GEMV (bit for bit)
        const int P = fast_prec();
        bool      canonical = false;
#if defined(Q4_GPU_HIP)
        if (decmm_ && fast_ && a.w_hi == nullptr && fast_cls_ != q4fast_head && a.w.type == q4::T_Q8_0 &&
            q4g_dec_mm_supported(a)) {
            q4g_dec_mm(s, a);
            return;
        }
        canonical = a.w.type == q4::T_Q8_0;  // the direct FP32 decoder is faster than staged integer codes on AMD
#endif
        if (!canonical && decmm_ && fast_ && a.w_hi == nullptr &&
            (fast_cls_ != q4fast_head || (a.w.type == q4::T_Q4_K && a.T > 1)) && q4g_dec_mm_supported(a)) {
            q4g_dec_mm(s, a);
            return;
        }
        const bool gfast = !canonical && fast_ && a.cols == nullptr && a.w_hi == nullptr && a.w.n_in % 32 == 0 &&
                           q4g_gemv_fast_supported(a.w.type);
        const bool fast = !canonical && !gfast && fast_ && a.cols == nullptr && a.w_hi == nullptr &&
                          a.w.n_in % 32 == 0 && q4g_gemv_q8_supported(a.w.type);
        const bool xfast = !canonical && gdnx_ && any_fast_ && !gfast && !fast && fast_cls_ == q4fast_gdn &&
                           a.cols == nullptr && a.w_hi == nullptr && a.w.n_in % 32 == 0 &&
                           q4g_gemv_exact_supported(a.w.type);
        pf_span    pf(*this, l, PF_GEMV, a.T > 8);
        q4a_mm     c     = a;
        if (gfast && q4f_quantised(a.w.type)) {  // the activation codes once for every column (q4k_quantf)
            const int64_t ldq = q4_xq_row_floats(a.w.n_in, P);
            float *       qx  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
            q4a_mm        q   = a;
            q.y               = qx;
            q.ldy             = (int32_t) ldq;
            q4g_quant_fast(s, q, P);
            c.x   = qx;
            c.ldx = (int32_t) ldq;
        } else if (fast) {
            const int64_t ldq = q4_q8_row_floats(a.w.n_in);
            float *       q8  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
            q4a_mm        q   = a;
            q.y               = q8;
            q.ldy             = (int32_t) ldq;
            q4g_quant_q8(s, q);
            c.x   = q8;
            c.ldx = (int32_t) ldq;
        }
        for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
            q4a_mm k = c;
            k.T      = a.T - t0 < 8 ? a.T - t0 : 8;
            if (a.cols != nullptr) {
                k.cols = a.cols + t0;
            } else {
                k.x = c.x + (int64_t) t0 * c.ldx;
                k.y = a.y + (int64_t) t0 * a.ldy;
                if (a.y2 != nullptr) {
                    k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                }
                if (a.col_scale != nullptr) {
                    k.col_scale = a.col_scale + t0;
                }
            }
            if (gfast) {
                q4g_gemv_fast(s, k, P);
            } else if (xfast) {
                q4g_gemv_exact(s, k, 0, 0, a.T <= 8 && sm86(l.dev));
            } else if (fast) {
                q4g_gemv_q8(s, k);
            } else {
                q4g_gemv(s, k);
            }
        }
    }
    void mm_multi(const q4_launch & l, const q4a_mm * a, int n) override {
#if defined(Q4_GPU_HIP)
        const bool tc_m_ok = a != nullptr && n >= 2 && a[0].T >= 128 && gemmtc_ && gemm_env() == 0 && prompt_fast_ &&
                             (fast_ || prompt_fast_) && q4g_gemm_tc_supported();
#else
        const bool tc_m_ok = a != nullptr && n >= 2 && a[0].T >= 128 && gemmtc_ && gemm_env() == 0 && prompt_fast_ &&
                             any_fast_ && q4g_gemm_tc_supported();
#endif
        if (tc_m_ok) {
            bool    ok      = true;
            int64_t max_out = 0;
            for (int i = 0; i < n; ++i) {
                if (a[i].cols != nullptr || a[i].tiles != nullptr || a[i].T != a[0].T || a[i].x != a[0].x ||
                    a[i].ldx != a[0].ldx || a[i].w.n_in != a[0].w.n_in || !q4g_gemm_supported(a[i].w.type)) {
                    ok = false;
                    break;
                }
                if (a[i].w.n_out > max_out) {
                    max_out = a[i].w.n_out;
                }
            }
            if (ok && max_out > 0) {
                const q4g_stream_t  s   = st(l);
                const int64_t       ldk = (a[0].w.n_in + 31) & ~31;
                pf_span             pf(*this, l, PF_GEMM, true);
                const q4g_tc_bufs & tb = tc_buf(l.dev, (uint64_t) max_out * (uint64_t) ldk,
                                                (uint64_t) a[0].T * (uint64_t) ldk, (uint64_t) max_out,
                                                (uint64_t) a[0].T, 0);
                bool                did_x = false;
                for (int i = 0; i < n; ++i) {
                    if (a[i].w.n_out <= 0) {
                        continue;
                    }
#if defined(Q4_GPU_HIP)
                    const bool use_fp22 = (fast_cls_ == q4fast_router || fast_cls_ == q4fast_head || fast_cls_ == 0);
#else
                    const bool use_fp22 = (fast_cls_ == q4fast_gdn || fast_cls_ == q4fast_router || fast_cls_ == q4fast_head || fast_cls_ == 0);
#endif
                    q4g_gemm_tc(s, a[i], tb, did_x, use_fp22);
                    did_x = true;
                }
                return;
            }
        }
        if (decmm_ && multi_ && fast_ && fast_cls_ != q4fast_head && q4g_dec_mm_multi_supported(a, n)) {
            q4g_dec_mm_multi(st(l), a, n);
            return;
        }
        if (!multi_ || !fast_ || a == nullptr || n < 2 || n > 3 || !q4g_mm_multi_supported(a, n)) {
            for (int i = 0; i < n && a != nullptr; ++i) {
                mm(l, a[i]);
            }
            return;
        }
        const q4g_stream_t s = st(l);
        const int          P = fast_prec();
        q4a_mm             c[3] = {};
        for (int i = 0; i < n; ++i) {
            c[i] = a[i];
        }
        if (q4f_quantised(a[0].w.type)) {
            const int64_t ldq = q4_xq_row_floats(a[0].w.n_in, P);
            float *       qx  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a[0].T);
            q4a_mm        q   = a[0];
            q.y               = qx;
            q.ldy             = (int32_t) ldq;
            q4g_quant_fast(s, q, P);
            for (int i = 0; i < n; ++i) {
                c[i].x   = qx;
                c[i].ldx = (int32_t) ldq;
            }
        }
        q4g_gemv_multi(s, c, n, P);
    }
    void quant_q8(const q4_launch & l, const q4a_mm & a) override { q4g_quant_q8(st(l), a); }
    void norm(const q4_launch & l, const q4a_norm & a) override {
        pf_span pf(*this, l, PF_NORM, a.rows > 8);
        if (hcfast_ && any_fast_ && q4g_norm_fast_supported(a)) {
            q4g_norm_fast(st(l), a);
            return;
        }
        q4g_norm(st(l), a);
    }
    void rope(const q4_launch & l, const q4a_rope & a) override { q4g_rope(st(l), a); }
    void elem(const q4_launch & l, const q4a_elem & a) override {
        pf_span pf(*this, l, PF_ELEM, a.rows > 8);
        q4g_elem(st(l), a);
    }
    void steer(const q4_launch & l, const q4a_steer & a) override {
        pf_span pf(*this, l, PF_ELEM, a.rows > 8);
        q4g_steer(st(l), a);
    }
    void hc_up_mix(const q4_launch & l, const q4a_hc & a) override {
        pf_span pf(*this, l, PF_HC_MIX, a.mix.T > 8);
#if defined(Q4_GPU_HIP)
        const bool hc_tc_ok = a.mix.T >= 128 && prompt_fast_ && gemmtc_ && gemm_env() == 0 &&
                              q4g_gemm_supported(a.mix.w_up.type) && q4g_gemm_tc_supported();
#else
        const bool hc_tc_ok = a.mix.T >= 128 && any_fast_ && prompt_fast_ && gemmtc_ && gemm_env() == 0 &&
                              q4g_gemm_supported(a.mix.w_up.type) && q4g_gemm_tc_supported();
#endif
        if (hc_tc_ok) {
            const int64_t       D   = (int64_t) a.mix.hc * a.mix.n_embd;
            const int64_t       ldk = (a.mix.w_up.n_in + 31) & ~31;
            const bool          mix4 = q4g_nv_only && q4g_hc_mix4_supported(a.mix);
            const int32_t       ts   = mix4 || a.mix.T < 512 ? a.mix.T : 512;
            const q4g_tc_bufs & tb  = tc_buf(l.dev, (uint64_t) D * (uint64_t) ldk, (uint64_t) ts * (uint64_t) ldk,
                                             (uint64_t) D, (uint64_t) ts, mix4 ? 0 : (uint64_t) ts * (uint64_t) D, false);
            q4g_hc_up_mix_tc(st(l), a.mix, tb, ts, mix4);
            return;
        }
        if (hcfast_ && any_fast_ && q4g_hc_up_mix_q4k_supported(a.mix)) {
            q4g_hc_up_mix_q4k(st(l), a.mix);
            return;
        }
#if defined(Q4_GPU_CUDA)
        if (sm86(l.dev) && hcfast_ && any_fast_ && q4g_hc_rank256_supported(a.mix)) {
            q4g_hc_mix_rank256(st(l), a.mix);
            return;
        }
#endif
        q4g_hc_up_mix(st(l), a.mix);
    }
    void hc_combine(const q4_launch & l, const q4a_hc & a) override {
        pf_span pf(*this, l, PF_HC_COMB, a.combine.T > 8);
        q4g_hc_combine(st(l), a.combine, q4g_nv_only && prompt_fast_);
    }
    void hc_combine_norm(const q4_launch & l, const q4a_hc_combine & c, const q4a_norm & n) override {
        if (hcfast_ && any_fast_ && q4g_hc_combine_norm_supported(c, n)) {
            q4g_hc_combine_norm(st(l), c, n);
            return;
        }
        q4a_hc h{};
        h.combine = c;
        hc_combine(l, h);
        norm(l, n);
    }
    bool shexp_gu_swiglu(const q4_launch & l, const q4a_mm & gate, const q4a_mm & up, float * y) override {
        if (decmm_ && fast_ && q4g_shexp_gu_swiglu_supported(gate, up, y)) {
            q4g_shexp_gu_swiglu(st(l), gate, up, y);
            return true;
        }
        return false;
    }
    bool gdn_step_t1(const q4_launch & l, const q4a_gdn & g) override {
        if (gdnfast_ && any_fast_ && q4g_gdn_fast_supported(g)) {
            q4g_gdn_step_t1(st(l), g);
            return true;
        }
        return false;
    }
    void router(const q4_launch & l, const q4a_router & a) override {
        pf_span pf(*this, l, PF_ROUTER, a.T > 8);
        if (attnfast_ && any_fast_ && q4g_router_fast_supported(a)) {
            q4g_router_fast(st(l), a);
            return;
        }
        q4g_router(st(l), a);
    }
    // the prefill dispatch (4.7): the router's counts, the experts' prefix sums and tiles, the slot lists
    void moe_count(const q4_launch & l, const q4a_moe & a) override {
        pf_span pf(*this, l, PF_MOE_DISP, a.T > 8);
        q4g_moe_count(st(l), a);
    }
    void moe_scan(const q4_launch & l, const q4a_moe & a) override {
        pf_span pf(*this, l, PF_MOE_DISP, a.T > 8);
        q4g_moe_scan(st(l), a);
    }
    void moe_fill(const q4_launch & l, const q4a_moe & a) override {
        pf_span pf(*this, l, PF_MOE_DISP, a.T > 8);
        q4g_moe_fill(st(l), a);
    }
    // the routed experts: at T <= 8 the fast family where the mask's class lets it through and the shapes fit (one
    // launch per pass, the k_il slots looped inside the work-group), else G7's canonical kernels (bit for bit)
    void moe_up(const q4_launch & l, const q4a_moe & a) override {
        pf_span            pf(*this, l, PF_MOE_UP, a.T > 8);
        const q4g_stream_t s = st(l);
        if (!moe_fast(a)) {
            if (decmm_ && fast_ && (fast_cls_ & q4fast_experts) != 0 && q4g_moef_q4k_up_supported(a)) {
                q4g_moef_q4k_up(s, a);
                return;
            }
#if defined(Q4_GPU_CUDA)
            if (sm86(l.dev) && decmm_ && fast_ && (fast_cls_ & q4fast_experts) != 0 &&
                q4g_moef_iq4xs_up_supported(a)) {
                q4g_moef_iq4xs_up(s, a);
                return;
            }
#endif
            q4g_moe_up(s, a);
            return;
        }
        const int      P   = fast_prec();
        const bool     mr  = q4a_moe_merged(a);
        const uint32_t ty  = q4a_moe_gu_type(a);
        const q4_wdesc w   = mr ? a.gate_up : a.gate;
        q4a_moevf      g   = moe_args(a, w);
        g.x                = a.cur;
        g.ldx              = a.ldx;
        if (q4f_quantised(ty)) {  // the tokens' rows as codes once (both passes read them)
            const int64_t ldq = q4_xq_row_floats(w.n_in, P);
            float *       qx  = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) a.T);
            q4a_mm        mm{};
            mm.w   = w;
            mm.x   = a.cur;
            mm.ldx = a.ldx;
            mm.y   = qx;
            mm.ldy = (int32_t) ldq;
            mm.T   = a.T;
            q4g_quant_fast(s, mm, P);
            g.x   = qx;
            g.ldx = (int32_t) ldq;
        }
        g.y   = a.act;  // the gate rows at act[slot][0 .. n_ff), the up rows at act[slot][n_ff .. 2 * n_ff)
        g.ldy = a.lda;
        if (!mr && decmm_ && a.up.type == a.gate.type && a.up.row_bytes == a.gate.row_bytes &&
            q4g_moef_gu_supported(ty, w.row_bytes, sm86(l.dev))) {
            q4g_moef_gu_swiglu(s, g, a.up, P);
            return;
        }
        q4g_moevf_rows(s, g, P);
        if (!mr) {
            g.mm.w = a.up;
            g.y    = a.act + a.n_ff;
            q4g_moevf_rows(s, g, P);
        }
        q4a_elem e{};  // act[slot][r] = silu(gate) * up, in place over the gate rows
        e.op   = q4_elem_swiglu;
        e.a    = a.act;
        e.lda  = a.lda;
        e.b    = a.act + a.n_ff;
        e.ldb  = a.lda;
        e.y    = a.act;
        e.ldy  = a.lda;
        e.rows = a.T * a.k0;
        e.n    = a.n_ff;
        q4g_elem(s, e);
    }

    void moe_down(const q4_launch & l, const q4a_moe & a) override {
        pf_span            pf(*this, l, PF_MOE_DOWN, a.T > 8);
        const q4g_stream_t s = st(l);
        if (!moe_fast(a)) {
            if (decmm_ && fast_ && (fast_cls_ & q4fast_experts) != 0 && q4g_moef_q4k_down_supported(a)) {
                q4g_moef_q4k_down(s, a);
                return;
            }
            q4g_moe_down(s, a);
            return;
        }
        const int     P   = fast_prec();
        const int64_t ldq = q4_xq_row_floats(a.down.n_in, P);
        float *       qa  = nullptr;
        if (q4f_quantised(a.down.type)) {  // the slots' act rows as codes; a float type reads them as they are
            qa     = q8_buf(l.dev, (uint64_t) ldq * (uint64_t) (a.T * a.k0));
            q4a_mm mm{};
            mm.w   = a.down;
            mm.x   = a.act;
            mm.ldx = a.lda;
            mm.y   = qa;
            mm.ldy = (int32_t) ldq;
            mm.T   = a.T * a.k0;
            q4g_quant_fast(s, mm, P);
        }
        q4a_moevf g = moe_args(a, a.down);
        g.src       = qa != nullptr ? qa : a.act;
        g.ldq       = (int32_t) (qa != nullptr ? ldq : a.lda);
        g.wts       = a.wts;
        g.lwt       = a.lwt;
        g.y         = a.out;
        g.ldy       = a.ldo;
        g.sh        = a.sh;
        g.ldsh      = a.ldh;
#if defined(Q4_GPU_CUDA)
        if (decmm_ && q4g_moef_down_cu_supported(a.down.type, a.down.row_bytes)) {
            q4g_moef_down_cu(s, g, P);
            return;
        }
#endif
        q4g_moevf_down(s, g, P);
    }

    void attn_prep(const q4_launch & l, const q4a_attn_prep & a) override {
        pf_span pf(*this, l, PF_ATTN_PREP, a.seq.T_cap > 8);
#if defined(Q4_GPU_CUDA)
        if (attnfast_ && any_fast_ && q4g_attn_prep_fast_supported(a)) {
            q4g_attn_prep_fast(st(l), a);
            return;
        }
#endif
        q4g_attn_prep(st(l), a);
    }
    void qsa_pool(const q4_launch & l, const q4a_qsa & a) override {
        pf_span pf(*this, l, PF_QSA_POOL, a.pool.seq.T_cap > 8);
#if defined(Q4_GPU_CUDA)
        if (attnfast_ && any_fast_ && q4g_qsa_pool_fast_supported(a.pool)) {
            q4g_qsa_pool_fast(st(l), a.pool, a.pools_cap);
            return;
        }
#endif
        q4g_qsa_pool(st(l), a.pool, a.pools_cap);
    }
    void qsa_score(const q4_launch & l, const q4a_qsa & a) override {
        pf_span pf(*this, l, PF_QSA_SEL, a.sel.seq.T_cap > 8);
        if (q4g_nv_only && prompt_fast_ && gemmtc_ && a.sel.seq.T_cap > 8 && q4g_qsa_tc_supported(a.sel)) {
            const uint64_t need_f = (uint64_t) a.sel.seq.T_cap * (uint64_t) a.sel.ld_score;
            const uint64_t req_w  = std::min<uint64_t>(need_f * 2u, 32ULL << 20);
            const q4g_tc_bufs & tb = tc_buf(l.dev, req_w, 0, 0, 0, 0, false);
            const int           ta_buf = (int) ((tb.cap_w16 / 2u) / (uint64_t) a.sel.ld_score);
            if (ta_buf >= q4a_attn_ta) {
                q4g_qsa_select_pf(st(l), a.sel, a.max_pools, reinterpret_cast<float *>(tb.w16), ta_buf);
                return;
            }
            q4g_qsa_select_pf(st(l), a.sel, a.max_pools, nullptr, 0);
            return;
        }
#if defined(Q4_GPU_CUDA)
        if (attnfast_ && any_fast_ && q4g_qsa_score_fast_supported(a.sel)) {
            q4g_qsa_score_fast(st(l), a.sel, a.max_pools);
            return;
        }
#endif
        q4g_qsa_select(st(l), a.sel, a.max_pools);
    }
    void attn(const q4_launch & l, const q4a_attn & a) override {
        pf_span pf(*this, l, PF_ATTN, a.seq.T_cap > 8);
        if (attnfast_ && any_fast_ && q4g_attn_fast_supported(a)) {
            q4g_attn_fast(st(l), a);
            return;
        }
        if (prompt_fast_ && gemmtc_ && q4g_attn_pf_supported(a)) {
            q4g_attn_pf(st(l), a);
            return;
        }
        q4g_attn(st(l), a);
    }
    void ple_gate(const q4_launch & l, const q4a_ple & a) override {
        pf_span pf(*this, l, PF_PLE, a.seq.T_cap > 8);
        q4g_ple_gate(st(l), a);
    }
    void ple_conv(const q4_launch & l, const q4a_ple & a) override {
        pf_span pf(*this, l, PF_PLE, a.seq.T_cap > 8);
        q4g_ple_conv(st(l), a);
    }
    void gdn_conv(const q4_launch & l, const q4a_gdn & a) override {
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        q4g_gdn_conv(st(l), a);
    }
    void gdn_prep(const q4_launch & l, const q4a_gdn & a) override {
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        q4g_gdn_prep(st(l), a);
    }
    void gdn_scan(const q4_launch & l, const q4a_gdn & a) override {
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        if (q4g_nv_only && prompt_fast_ && gemmtc_ && a.seq.T_cap > 8 && a.st.win == nullptr && q4g_gdn_wy_tc_supported(a)) {
            const uint64_t blk_f   = a.fuse_out != 0u ? 14464ull : q4a_gdn_wy_block(a.S);
            const uint64_t per_ch  = (uint64_t) a.Hv * blk_f;
            const uint64_t nch     = (uint64_t) ((a.seq.T_cap + Q4A_GDN_WY_C - 1) / Q4A_GDN_WY_C);
            const uint64_t need_f  = nch * per_ch;
            const uint64_t req_w   = std::min<uint64_t>(need_f * 2u, 32ULL << 20);
            const q4g_tc_bufs & tb = tc_buf(l.dev, req_w, 0, 0, 0, 0, false);
            const uint64_t cap_f   = tb.cap_w16 / 2u;
            if (cap_f >= per_ch) {
                q4g_gdn_wy_tc(st(l), a, reinterpret_cast<float *>(tb.w16), cap_f);
                return;
            }
        }
        if (a.fuse_out != 0u) {
            q4a_gdn c = a;
            c.fuse_out = 0u;
            q4g_gdn_conv(st(l), c);
            q4g_gdn_prep(st(l), c);
            q4g_gdn_scan(st(l), c);
            q4g_gdn_out(st(l), c);
            return;
        }
        q4g_gdn_scan(st(l), a);
    }
    void gdn_wy(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_wy(st(l), a); }
    void gdn_out(const q4_launch & l, const q4a_gdn & a) override {
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        q4g_gdn_out(st(l), a);
    }
    void decode_rows(const q4_launch & l, const q4a_mm & a) override {
        if (q4::is_exl3_type(a.w.type)) {
            throw q4::error("GPU backend: the rows of an EXL3 matrix cannot be decoded alone");
        }
        q4g_decode_rows(st(l), a);
    }
    void selftest(const q4_launch & l, const q4a_selftest & a) override { Q4G_CHECK(q4g_selftest(st(l), a)); }

    // the families whose packages have not landed (the schedule runs the fallbacks above instead)
#define Q4G_NOT_BUILT(name, arg, pkg) \
    void name(const q4_launch &, const arg &) override { not_built(#name, pkg); }
    Q4G_NOT_BUILT(qsa_topk, q4a_qsa, "G8 (qsa_score runs the top-k)")
    Q4G_NOT_BUILT(attn_merge, q4a_attn, "G8 (attn runs the merge)")
#undef Q4G_NOT_BUILT

  private:
    [[noreturn]] static void not_built(const char * fam, const char * pkg) {
        throw q4::error(std::string("GPU backend: the ") + fam + " kernels (" + pkg + ") are not built yet");
    }
    template <typename T> struct scratch_pool {
        std::vector<T *>      prim, big;
        std::vector<uint64_t> prim_n, big_n;
        std::vector<uint8_t>  big_cap;
        uint64_t              prim_min  = 0;
        bool                  zero_init = false;
    };
    template <typename T> void free_pool(scratch_pool<T> & p) {
        for (size_t d = 0; d < p.prim.size(); ++d) {
            try {
                release((int) d, p.prim[d], q4_mem::device);
            } catch (...) {
            }
            try {
                release((int) d, p.big[d], q4_mem::device);
            } catch (...) {
            }
        }
    }
    // Primary fixed-size decode buffer (stable pointer for captured CUDA graphs) plus a geometrically-growing
    // overflow buffer for larger prefills so prefill growth never moves primary pointers or invalidates graphs.
    template <typename T> T * get_scratch(scratch_pool<T> & p, int dev, uint64_t n) {
        const size_t d = (size_t) dev;
        if (d >= p.prim.size()) {
            p.prim.resize(d + 1, nullptr);
            p.prim_n.resize(d + 1, 0);
            p.big.resize(d + 1, nullptr);
            p.big_n.resize(d + 1, 0);
            p.big_cap.resize(d + 1, 0);
        }
        if (p.prim[d] == nullptr && n <= p.prim_min) {
            const uint64_t cap = p.prim_min;
            p.prim[d]          = static_cast<T *>(alloc(dev, (size_t) cap * sizeof(T), q4_mem::device));
            if (p.zero_init) {
                fill(q4_launch{dev, q4_queue_compute}, p.prim[d], 0, (size_t) cap * sizeof(T));
            }
            p.prim_n[d] = cap;
            ++scratch_gen_;
            return p.prim[d];
        }
        if (n <= p.prim_n[d]) {
            return p.prim[d];
        }
        if (p.big_n[d] < n) {
            const uint64_t cap = n > (1ULL << 20) ? ((n + 65535u) & ~(uint64_t) 65535u)
                                                  : std::max(n, std::max(p.prim_min * 2u, p.big_n[d] * 2u));
            release(dev, p.big[d], q4_mem::device);
            p.big[d] = nullptr;
            p.big[d] = static_cast<T *>(alloc(dev, (size_t) cap * sizeof(T), q4_mem::device));
            if (p.zero_init) {
                fill(q4_launch{dev, q4_queue_compute}, p.big[d], 0, (size_t) cap * sizeof(T));
            }
            p.big_n[d] = cap;
            if (p.big_cap[d]) {
                ++scratch_gen_;
                p.big_cap[d] = 0;
            }
        }
        if (capturing_) {
            p.big_cap[d] = 1;
        }
        return p.big[d];
    }
    q4g_stream_t st(const q4_launch & l) const { return (q4g_stream_t) stream(l); }
    float *      q8_buf(int dev, uint64_t floats) { return get_scratch(q8_, dev, floats); }
    float *      x3_buf(int dev, uint64_t floats) { return get_scratch(x3_, dev, floats); }
    int          n_cu(int dev) {  // the device's compute units, asked once (info() also asks the free memory)
        if ((size_t) dev >= cu_.size()) {
            cu_.resize((size_t) dev + 1, -1);
        }
        if (cu_[(size_t) dev] < 0) {
            cu_[(size_t) dev] = info(dev).n_cu;
        }
        return cu_[(size_t) dev];
    }
    float *               x3_part(int dev, uint64_t floats) { return get_scratch(x3p_, dev, floats); }
    int32_t *             x3_cnt(int dev, uint64_t n) { return get_scratch(x3c_, dev, n); }
    int32_t *             x3_meta(int dev, uint64_t n) { return get_scratch(x3m_, dev, n); }
    bool sm86(int dev) const {
#if defined(Q4_GPU_CUDA)
        return sm86_[dev];
#else
        (void) dev;
        return false;
#endif
    }
    // The routed experts' fast passes require the class, act buffer and a tile that fits.
    bool moe_fast(const q4a_moe & a) const {
        if (!fast_ || (fast_cls_ & q4fast_experts) == 0 || a.T > 8 || a.act == nullptr || a.k_il <= 0) {
            return false;
        }
        const bool     mr = q4a_moe_merged(a);
        const q4_wdesc w  = mr ? a.gate_up : a.gate;
        if (!q4g_moevf_supported(w.type, w.row_bytes) || !q4g_moevf_supported(a.down.type, a.down.row_bytes)) {
            return false;
        }
        return mr || (a.up.type == a.gate.type && q4g_moevf_supported(a.up.type, a.up.row_bytes));
    }
    static q4a_moevf moe_args(const q4a_moe & a, const q4_wdesc & w) {
        q4a_moevf g{};
        g.mm.w   = w;
        g.mm.T   = a.T;
        g.sel    = a.sel;
        g.lsel   = a.lsel;
        g.k0     = a.k0;
        g.k_il   = a.k_il;
        g.lane   = a.lane;
        g.ldlane = a.ldlane;
        return g;
    }
    // from which T the matrix-unit GEMM body is used (below it the canonical GEMM is faster; measured on a V100);
    // MAYA_Q4_GPU_GEMM=canon|f16|mma forces one body for every prompt-sized mm, gemv turns the GEMM off (the A/B)
    // measured on a V100, T = 65 .. 114 (mean of the three goldens): the canonical GEMM 114.8 tok/s of prompt, the
    // matrix-unit body 113.3, the F16 body 108.2, no GEMM at all (8-column GEMV cuts) 119.5 (not exact)
    int gemm_mma_min_ = 256;
    static int gemm_env() {
        static const int k = [] {
            const char * e = std::getenv("MAYA_Q4_GPU_GEMM");
            if (e == nullptr) {
                return 0;
            }
            if (std::strcmp(e, "canon") == 0) {
                return 1;
            }
            if (std::strcmp(e, "gemv") == 0) {
                return 4;  // no GEMM at all: every prompt cuts into GEMV launches of 8 columns (the A/B)
            }
            return std::strcmp(e, "f16") == 0 ? 2 : std::strcmp(e, "mma") == 0 ? 3 : 0;
        }();
        return k;
    }
    // MAYA_Q4_GPU_CSX=0 makes the AMD prompt bodies compute the activation columns' scales themselves (the A/B of the
    // once-a-launch pass above)
#if defined(Q4_GPU_HIP)
    static bool csx_on() {
        static const bool k = [] {
            const char * e = std::getenv("MAYA_Q4_GPU_CSX");
            return e == nullptr || std::strcmp(e, "0") != 0;
        }();
        return k;
    }
#endif
    // the precision of the fast GEMV's activation codes (q4k_quantf: 1 = int8, 2 = 16-bit); MAYA_Q4_GPU_FASTPREC
    // overrides the per-class choice
    int fast_prec() const {
        const int p = fast_prec_env();
        if (p == 1 || p == 2) {
            return p;
        }
#if defined(Q4_GPU_HIP)
        if (fast_cls_ == q4fast_attn) {
            return 2;
        }
#endif
        return fast_cls_ != 0 && fast_cls_ & prec2_ ? 2 : 1;
    }
    static int fast_prec_env() {
        static const int p = [] {
            const char * e = std::getenv("MAYA_Q4_GPU_FASTPREC");
            return e != nullptr ? std::atoi(e) : 0;
        }();
        return p;
    }
    // the classes whose fast GEMV runs at prec 2: the default set of q4_dev_forward.h, MAYA_Q4_GPU_FASTP2=<mask>
    // overrides it (the per-class A/B)
    static uint32_t fast_prec2_env() {
        static const uint32_t m = [] {
            const char * e = std::getenv("MAYA_Q4_GPU_FASTP2");
            return e != nullptr ? (uint32_t) std::strtoul(e, nullptr, 0) : q4_fast_prec2_default;
        }();
        return m;
    }

#if defined(Q4_GPU_CUDA)
    std::vector<bool> sm86_;
#endif
    bool                  fast_         = false;  // this class's decode GEMV (q4fast_*)
    bool                  any_fast_     = false;  // set_fast(true) was called (never under --repeatable)
    bool                  prefill_fast_ = false;
    bool                  capturing_    = false;
    uint64_t              scratch_gen_  = 1;
    bool                  multi_    = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_MULTI");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  gdnx_     = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_GDNX");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  hcfast_   = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_HCFAST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  decmm_    = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_DECMM");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  attnfast_ = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_ATTNFAST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  gdnfast_  = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_GDNFAST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  gemmtc_   = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_GEMMTC");
        return e == nullptr || std::atoi(e) != 0;
    }();
    bool                  prompt_fast_ = false;  // the prompt-sized GEMMs' fast bodies (set_prompt_fast)
    uint32_t              fast_cls_ = 0;  // the class of the next mm calls (q4fast_*; 0: unknown)
    uint32_t              prec2_    = fast_prec2_env();  // the classes whose fast GEMV runs at prec 2 (bit-for-bit closer)
    const q4g_tc_bufs & tc_buf(int dev, uint64_t need_w16, uint64_t need_x16, uint64_t need_wr, uint64_t need_cs,
                               uint64_t need_hcg, bool need_lo = true) {
        if ((size_t) dev >= tc_.size()) {
            tc_.resize((size_t) dev + 1);
        }
        q4g_tc_bufs &  b       = tc_[(size_t) dev];
        const uint64_t w16_cap = need_w16 > (32ULL << 20) ? (32ULL << 20) : need_w16;
        if (b.cap_w16 < w16_cap) {
            release(dev, b.w16, q4_mem::device);
            release(dev, b.w16_lo, q4_mem::device);
            b.w16        = nullptr;
            b.w16_lo     = nullptr;
            b.cap_w16    = 0;
            b.w16        = static_cast<uint16_t *>(alloc(dev, (size_t) w16_cap * sizeof(uint16_t), q4_mem::device));
            if (need_lo) {
                b.w16_lo = static_cast<uint16_t *>(alloc(dev, (size_t) w16_cap * sizeof(uint16_t), q4_mem::device));
            }
            b.cap_w16    = w16_cap;
        } else if (need_lo && b.w16_lo == nullptr && b.cap_w16 > 0) {
            b.w16_lo = static_cast<uint16_t *>(alloc(dev, (size_t) b.cap_w16 * sizeof(uint16_t), q4_mem::device));
        }
        if (b.cap_x16 < need_x16) {
            release(dev, b.x16, q4_mem::device);
            b.x16     = nullptr;
            b.cap_x16 = 0;
            b.x16     = static_cast<uint16_t *>(alloc(dev, (size_t) need_x16 * sizeof(uint16_t), q4_mem::device));
            b.cap_x16 = need_x16;
        }
        if (need_lo && b.cap_x16_lo < need_x16) {
            release(dev, b.x16_lo, q4_mem::device);
            b.x16_lo     = nullptr;
            b.cap_x16_lo = 0;
            b.x16_lo     = static_cast<uint16_t *>(alloc(dev, (size_t) need_x16 * sizeof(uint16_t), q4_mem::device));
            b.cap_x16_lo = need_x16;
        }
        const uint64_t wr_cap = need_wr > 32768ULL ? 32768ULL : need_wr;
        if (b.cap_wr < wr_cap) {
            release(dev, b.inv_wr, q4_mem::device);
            b.inv_wr = nullptr;
            b.cap_wr = 0;
            b.inv_wr = static_cast<float *>(alloc(dev, (size_t) wr_cap * sizeof(float), q4_mem::device));
            b.cap_wr = wr_cap;
        }
        if (b.cap_cs < need_cs) {
            release(dev, b.inv_cs, q4_mem::device);
            b.inv_cs = nullptr;
            b.cap_cs = 0;
            b.inv_cs = static_cast<float *>(alloc(dev, (size_t) need_cs * sizeof(float), q4_mem::device));
            b.cap_cs = need_cs;
        }
        if (b.cap_hcg < need_hcg) {
            release(dev, b.hc_gate, q4_mem::device);
            b.hc_gate = nullptr;
            b.cap_hcg = 0;
            b.hc_gate = static_cast<float *>(alloc(dev, (size_t) need_hcg * sizeof(float), q4_mem::device));
            b.cap_hcg = need_hcg;
        }
        return b;
    }
    std::vector<q4g_tc_bufs> tc_;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    static constexpr size_t k_moe_dma_slot_b = 256u + 16u * (256u + 3u * 256u * sizeof(const uint8_t *));
    struct moe_dma_state {
        bool        inited       = false;
        void *      h_meta       = nullptr;
        q4g_event_t ev_tc        = nullptr;
        q4g_event_t ev_dma[2]    = {nullptr, nullptr};
        q4g_event_t ev_comp[2]   = {nullptr, nullptr};
        q4g_event_t ev_ring[4]   = {nullptr, nullptr};
        bool        ring_used[4] = {false, false, false, false};
        int         ring_cur     = 0;
    };
    std::vector<moe_dma_state> moe_dma_;
    moe_dma_state &            get_moe_dma(int dev) {
        if ((size_t) dev >= moe_dma_.size()) {
            moe_dma_.resize((size_t) dev + 1u);
        }
        moe_dma_state & dm = moe_dma_[(size_t) dev];
        if (!dm.inited) {
            (void) stream(q4_launch{dev, q4_queue_compute});
            Q4G_CHECK(q4g_malloc_host(&dm.h_meta, 4u * k_moe_dma_slot_b));
            Q4G_CHECK(Q4G(EventCreateWithFlags)(&dm.ev_tc, Q4G(EventDisableTiming)));
            for (int i = 0; i < 2; ++i) {
                Q4G_CHECK(Q4G(EventCreateWithFlags)(&dm.ev_dma[i], Q4G(EventDisableTiming)));
                Q4G_CHECK(Q4G(EventCreateWithFlags)(&dm.ev_comp[i], Q4G(EventDisableTiming)));
            }
            for (int i = 0; i < 4; ++i) {
                Q4G_CHECK(Q4G(EventCreateWithFlags)(&dm.ev_ring[i], Q4G(EventDisableTiming)));
            }
            dm.inited = true;
        }
        return dm;
    }
#endif
    std::vector<int>         cu_;
    scratch_pool<float>      q8_{{}, {}, {}, {}, {}, 65536u, false};
    scratch_pool<float>      x3_{{}, {}, {}, {}, {}, 131072u, false};
    scratch_pool<float>      x3p_{{}, {}, {}, {}, {}, 2u * 1024u * 1024u, false};
    scratch_pool<int32_t>    x3c_{{}, {}, {}, {}, {}, 4096u, true};
    scratch_pool<int32_t>    x3m_{{}, {}, {}, {}, {}, 16384u, false};
};

}  // namespace

namespace q4 {

std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options & opt) {
    return std::unique_ptr<q4_dev_ops>(new q4g_ops(opt.devices));
}

std::unique_ptr<backend> make_gpu_backend(const model & m, const gpu_backend_options & opt) {
    return make_dev_backend(m, opt, make_gpu_dev_ops(opt));
}

}  // namespace q4
