// Project Maya - qwen4moe
//
// metal/q4m_backend.cpp - the Metal q4_dev_ops (docs/qwen4moe/GPU_DESIGN.md 3.1, 3.10, 5.7; row G12 of section 8), the
// twin of gpu/q4g_backend.cu and sycl/q4s_backend.cpp: the device context of metal/q4m_ctx.h plus a launcher per
// kernel family, and make_gpu_dev_ops / make_gpu_backend for a build that links q4_metal (Q4_WITH_METAL;
// maya-qwen4moe --backend metal). Every family runs the canonical body of the other backends (the Metal entry points
// of metal/q4m_*.metal over the shared gpu/q4k_*.h), with the grids, work-group sizes and group-local bytes of
// gpu/q4g_*.cu, so the schedule (q4_dev_forward.cpp) runs unchanged on an Apple GPU and a step has the bits of the
// CUDA, HIP and SYCL canonical paths. The fallback kernels of q4_dev_fb run from the same bodies (gpu/q4k_fb.h).
// Two fast bodies: the prompt GEMM on simdgroup_matrix (metal/q4m_gemm_fast.metal), dense and grouped, while the
// schedule's prompt switch is on (set_prompt_fast: the fast paths, never --repeatable), as CUDA's tensor-core GEMM;
// and the T = 1 Q8_0 GEMV of q4m_gemv1 under set_fast (below).
//
// Plain C++: the Metal objects stay behind q4m_ops_base::launch. The launchers read the host side of the body headers
// (the q4a_check_* refusals, the grids and the group-local sizes); the host compiler needs a definition of every name
// a body uses to parse those headers, and takes them from the CPU emulation's (gpu/q4_gpu_emu.h: plain C++). The Metal
// compiler is the only one that compiles the bodies for this backend.
//
// Metal's 32 KiB of group-local memory: the canonical GEMM's x tile drops its padding (Q4K_GEMM_PAD 0, gpu/q4k_gemm.h)
// and gdn_wy runs the scan (the WY form's matrices take 34 KiB). The norm runs a row per work-group (q4m_norm_row), and
// a T = 1 GEMV of Q8_0 rows its own canonical kernel (q4m_gemv1, metal/q4m_gemv1.metal). All of these keep the bits;
// under set_fast, a T = 1 GEMV of Q8_0 rows with at most 1024 outputs takes q4m_gemv1's fast kernel. FITQ and its
// 8-bit group-128 repack have no Metal kernels yet: make_gpu_backend refuses a FITQ model before any upload.

#if !defined(Q4_GPU_EMU)
#    define Q4_GPU_EMU 1  // the host side of the body headers (see above); no body is compiled here
#endif
#if !defined(Q4_EMU_WARP)
#    define Q4_EMU_WARP 32
#endif
#define Q4K_GEMM_PAD 0  // the Metal library's tile (metal/q4m_mm.metal compiles q4k_gemm.h with Q4_GPU_METAL)

#include "../gpu/q4a_selftest.h"
#include "../gpu/q4k_attn.h"
#include "../gpu/q4k_decode.h"
#include "../gpu/q4k_elem.h"
#include "../gpu/q4k_fb.h"
#include "../gpu/q4k_gdn.h"
#include "../gpu/q4k_gemm.h"
#include "../gpu/q4k_gemv.h"
#include "../gpu/q4k_hc.h"
#include "../gpu/q4k_head.h"
#include "../gpu/q4k_moe.h"
#include "../gpu/q4k_norm.h"
#include "../gpu/q4k_ple.h"
#include "../gpu/q4k_qsa.h"
#include "../gpu/q4k_selftest.h"
#include "../q4_dev_forward.h"
#include "../q4_dev_hcfast.h"
#include "q4m_args.h"
#include "q4m_ctx.h"
#include "q4m_launch.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// the work-group sizes of the Metal entry points (metal/q4m_*.metal; the q4g_*_nt of the CUDA launchers)
constexpr int q4m_decode_nt         = 64;
constexpr int q4m_gemv_small_nt     = 64;    // q4m_gemv64_*
constexpr int q4m_gemv_small_rows   = 1024;  // outputs up to this many rows take it (measured on the M4 Max)
constexpr int q4m_gemvmc_nt         = 64;    // q4m_gemvmc_q8_*
constexpr int q4m_gemvmc_small_rows = 1024;  // q4m_gemvmc_q8: one row a 16-group up to this many outputs, else two
constexpr int q4m_gemv1c_nt         = 64;    // q4m_gemv1c_Q8_0 (four rows a work-group)
constexpr int q4m_gemv1f_sg         = 4;     // q4m_gemv1f_Q8_0: SIMD-groups a work-group (one row)
constexpr int q4m_norm_row_nt       = 256;  // q4m_norm_row
constexpr int q4m_hc_nt             = 256;
constexpr int q4m_moe_nt            = 256;
constexpr int q4m_moe_small_nt      = 64;
constexpr int q4m_attn_nt           = 256;
constexpr int q4m_qsa_pool_nt       = 64;
constexpr int q4m_qsa_score_nt      = 256;
constexpr int q4m_qsa_topk_nt       = 512;
constexpr int q4m_gdn_nt            = Q4K_GDN_NT;
constexpr int q4m_gdn_c             = Q4A_GDN_WY_C;
constexpr int q4m_ple_nt            = 256;
constexpr int q4m_ple_conv_nt       = 256;
constexpr int q4m_embed_nt          = 64;
constexpr int q4m_mtp_in_nt         = 128;
constexpr int q4m_draft_pick_nt     = 512;
constexpr int q4m_draft_pick_p1_nt  = 512;
constexpr int q4m_draft_pick_p1_nb  = 64;
constexpr int q4m_draft_pick_p2_nt  = 256;
constexpr int q4m_gemm_fast_nt      = 128;  // q4m_gemm_fast_* (metal/q4m_gemm_fast.metal): its tile
constexpr int q4m_gemm_fast_bm      = 64;
constexpr int q4m_gemm_fast_bn      = 32;
constexpr int q4m_gemm_fast_bk      = 32;

unsigned cdiv(int64_t n, int64_t d) {
    return (unsigned) ((n + d - 1) / d);
}

// a Q6_K expert weight whose dots run segments of 32 values (n_in >= 512) and whose blocks start at even addresses
// (q4m_q6k_seg32 reads halfwords and words at or below them inside the block)
bool q4m_q6w_weight(const q4_wdesc & w, int n_in) {
    return w.type == q4::T_Q6_K && q4_seg_len(n_in) == 32 && (w.experts != nullptr || w.data != nullptr) &&
           ((uintptr_t) w.data & 3u) == 0 && (w.expert_stride & 3u) == 0;
}

// x rows of the decode passes on 16 bytes (float4 loads)
bool q4m_q6w_rows(const float * x, int32_t ld) {
    return ((uintptr_t) x & 15u) == 0 && (ld & 3) == 0;
}

// the name of a weight type in the entry points' names (q4m_gemv_Q4_K_1, ...): nullptr for a type of no Metal kernel
const char * type_name(uint32_t type) {
    switch (type) {
#define Q4M_CASE(T) \
    case q4::T_##T: return #T;
        Q4_WTYPES(Q4M_CASE)
#undef Q4M_CASE
        default: return nullptr;
    }
}

// "<family>_<TYPE>" (or "<family>_<TYPE>_<n>"); throws q4::error naming the family for a type without a Metal kernel
std::string typed(const char * family, uint32_t type, int n = -1) {
    const char * t = type_name(type);
    if (t == nullptr) {
        throw q4::error(std::string("Metal backend: ") + family + ": no kernel for weight type " +
                        std::to_string(type) +
                        (type == q4::T_FITQ || type == q4::T_I8G128 ? " (FITQ weights are not supported on Metal yet)"
                                                                     : ""));
    }
    std::string s = std::string(family) + "_" + t;
    if (n >= 0) {
        s += "_" + std::to_string(n);
    }
    return s;
}

const char * fb_name(int32_t op) {
    switch (op) {
        case q4fb_embed: return "q4m_fb_embed";
        case q4fb_tap: return "q4m_fb_tap";
        case q4fb_mtp_cat: return "q4m_fb_mtp_cat";
        case q4fb_cell_pos: return "q4m_fb_cell_pos";
        case q4fb_moe_x: return "q4m_fb_moe_x";
        case q4fb_moe_comb: return "q4m_fb_moe_comb";
        case q4fb_moe_comb_bf16: return "q4m_fb_moe_comb_bf16";
        default: return nullptr;
    }
}

const char * elem_name(int32_t op) {
    switch (op) {
#define Q4M_CASE(O) \
    case q4_elem_##O: return "q4m_elem_" #O;
        Q4M_CASE(copy)
        Q4M_CASE(scale)
        Q4M_CASE(add)
        Q4M_CASE(mul)
        Q4M_CASE(sigmoid)
        Q4M_CASE(silu)
        Q4M_CASE(mul_sigmoid)
        Q4M_CASE(swiglu)
#undef Q4M_CASE
        default: return nullptr;
    }
}

// ---- the memory a launch touches (q4m_access, metal/q4m_ctx.h "Order"): each range bounds every byte the body may
// read or write through that pointer, from the body's indexing. A family whose rows are chosen on the device (column
// lists, tiles) or whose body these helpers do not describe names nothing, and runs between two barriers.

// rows rows of n values of el bytes, one every ld values: from the first value to past the last
void acc_rows(q4m_access & c, const void * p, int64_t rows, int64_t ld, int64_t n, bool write, uint64_t el = 4) {
    if (p == nullptr || rows <= 0 || n <= 0) {
        return;
    }
    if (ld < 0) {
        c.unnamed = true;
        return;
    }
    const uint64_t b = (uint64_t) ((rows - 1) * ld + n) * el;
    if (write) {
        c.wr(p, b);
    } else {
        c.rd(p, b);
    }
}

// the rows of weight w a body reads: all n_rows rows of a 2-D weight; for a 3-D one of n_expert experts, every
// expert at its stride, or through the expert table (q4m_access::reads_weights: the table's entries point anywhere)
void acc_weight(q4m_access & c, const q4_wdesc & w, int64_t n_rows, int64_t n_expert = 0) {
    if (w.fitq != nullptr) {
        c.unnamed = true;
    } else if (w.experts != nullptr) {
        if (n_expert <= 0) {
            c.unnamed = true;
            return;
        }
        c.rd(w.experts, (uint64_t) n_expert * sizeof(const uint8_t *));
        c.reads_weights = true;
    } else if (w.expert_stride != 0) {
        if (n_expert <= 0) {
            c.unnamed = true;
            return;
        }
        c.rd(w.data, (uint64_t) n_expert * w.expert_stride);
    } else {
        c.rd(w.data, (uint64_t) n_rows * w.row_bytes);
    }
}

// a GEMV or a GEMM over contiguous columns (q4k_mm_store, q4k_mm_col: column t < T reads x row t, writes y row t)
q4m_access acc_mm(const q4a_mm & a) {
    q4m_access c;
    if (a.cols != nullptr || a.tiles != nullptr || a.csx != nullptr || a.epi < q4_epi_none ||
        a.epi > q4_epi_scale_silu_lo) {
        c.unnamed = true;
        return c;
    }
    acc_weight(c, a.w, a.w.n_out);
    acc_rows(c, a.x, a.T, a.ldx, a.w.n_in, false);
    if (a.epi == q4_epi_scale_silu_lo && a.y2 != nullptr) {  // rows < n_lo into y, the others into y2
        acc_rows(c, a.y, a.T, a.ldy, a.n_lo, true);
        acc_rows(c, a.y2, a.T, a.ldy2, a.w.n_out - a.n_lo, true);
    } else {
        acc_rows(c, a.y, a.T, a.ldy, a.w.n_out, true);
    }
    if (a.epi == q4_epi_col) {
        c.rd(a.col_scale, (uint64_t) a.T * sizeof(float));
    }
    return c;
}

q4m_access acc_norm(const q4a_norm & a) {
    q4m_access c;
    acc_rows(c, a.x, a.rows, a.ldx, a.n, false);
    acc_rows(c, a.y, a.rows, a.ldy, a.n, true);
    acc_rows(c, a.w, a.w_groups, a.n, a.n, false);
    acc_rows(c, a.z, a.rows, a.ldz, a.n, false);
    if (a.rope != nullptr) {
        if (a.rope_rows_per <= 0) {
            c.unnamed = true;
        } else {
            acc_rows(c, a.rope, (a.rows + a.rope_rows_per - 1) / a.rope_rows_per, a.rope_ld, a.n_rot, false);
        }
    }
    return c;
}

// the routed experts' gate/up and down weights: every kernel of the family asks the down table whether a slot's
// expert is resident (q4m_expert_live)
void acc_experts(q4m_access & c, const q4a_moe & a, bool gate_up) {
    if (gate_up) {
        if (q4a_moe_merged(a)) {
            acc_weight(c, a.gate_up, 2 * (int64_t) a.n_ff, a.n_expert);
        } else {
            acc_weight(c, a.gate, a.n_ff, a.n_expert);
            acc_weight(c, a.up, a.n_ff, a.n_expert);
        }
        if (a.down.experts != nullptr) {
            c.rd(a.down.experts, (uint64_t) a.n_expert * sizeof(const uint8_t *));
        }
    } else {
        acc_weight(c, a.down, a.n_embd, a.n_expert);
    }
    if (a.n_expert <= 0) {
        c.unnamed = true;
    }
}

// a launch: an exception that is not q4::error becomes one naming the family (3.9)
template <class F> void run(const char * fam, F && f) {
    try {
        f();
    } catch (const q4::error &) {
        throw;
    } catch (const std::exception & e) {
        throw q4::error(std::string("Metal backend: ") + fam + ": " + e.what());
    }
}

}  // namespace

// ================================================================================================================
// the launchers (metal/q4m_launch.h)

bool q4m_type_supported(uint32_t type) {
    return type_name(type) != nullptr;
}

void q4m_decode_rows(q4m_ops_base & o, const q4_launch & l, const q4a_decode & d) {
    q4a_check_decode(d);
    if (d.n_rows == 0 || d.n_experts == 0) {
        return;
    }
    o.launch(l, typed("q4m_decode_rows", d.w.type).c_str(), q4m_grid{ (unsigned) d.n_rows, (unsigned) d.n_experts, 1u },
             q4m_decode_nt, 0, d);
}

void q4m_gemv(q4m_ops_base & o, const q4_launch & l, const q4a_mm & a) {
    q4a_check_mm(a, "gemv");
    if (a.w.n_out == 0) {
        return;
    }
    const q4m_access acc = acc_mm(a);
    // a narrow output (a decode column): 64 threads a work-group, four rows each, so the rows spread over more of the
    // GPU's cores (q4m_gemv64_*: the same row per 16-group, the same bits)
    if (q4_gemv_tc(a.T) == 1 && a.w.n_out <= q4m_gemv_small_rows) {
        o.launch(l, typed("q4m_gemv64", a.w.type, 1).c_str(), q4m_grid{ cdiv(a.w.n_out, q4m_gemv_small_nt / 16), 1u, 1u },
                 q4m_gemv_small_nt, 0, a, &acc);
        return;
    }
    // the same at 2 to 8 columns for the element types: one column a row of work-groups (q4m_gemv64c_<type>, grid y
    // = T; metal/q4m_mm.metal)
    const bool elem = a.w.type == q4::T_F32 || a.w.type == q4::T_BF16 || a.w.type == q4::T_F16;
    if (a.T >= 2 && a.T <= 8 && elem && a.w.n_out <= q4m_gemv_small_rows) {
        o.launch(l, typed("q4m_gemv64c", a.w.type).c_str(),
                 q4m_grid{ cdiv(a.w.n_out, q4m_gemv_small_nt / 16), (unsigned) a.T, 1u }, q4m_gemv_small_nt, 0, a, &acc);
        return;
    }
    // 2 to 8 columns of Q8_0 rows (a verify step): q4m_gemvmc_q8 (metal/q4m_gemvmc.metal), the block by aligned
    // word loads, x by float4 loads, each value decoded once for every column and each x value loaded once for the
    // 16-group's rows: up to 1024 outputs one row a 16-group and one column a work-group row (grid y = T), wider two
    // rows and every column, TC = T (measured on the M4 Max at the decode shapes of Qwen4-35B-A3B). Needs n_in a
    // multiple of 512 and every column's x 16-byte aligned.
    const int tc = q4_gemv_tc(a.T);
    if (tc > 1 && a.w.type == q4::T_Q8_0 && a.w.experts == nullptr && a.w.n_in % 512 == 0 &&
        ((uintptr_t) a.x & 15u) == 0u && a.ldx % 4 == 0) {
        const int         r    = a.w.n_out > q4m_gemvmc_small_rows ? 2 : 1;
        const int         cg   = r == 1 ? 1 : a.T;  // columns a work-group
        const std::string name = "q4m_gemvmc_q8_" + std::to_string(cg) + "_" + std::to_string(r);
        o.launch(l, name.c_str(), q4m_grid{ cdiv(a.w.n_out, (int64_t) (q4m_gemvmc_nt / 16) * r), (unsigned) ((a.T + cg - 1) / cg), 1u },
                 q4m_gemvmc_nt, 0, a, &acc);
        return;
    }
    o.launch(l, typed("q4m_gemv", a.w.type, q4_gemv_tc(a.T)).c_str(), q4m_grid{ cdiv(a.w.n_out, 16), 1u, 1u },
             Q4_GEMV_NT, 0, a, &acc);
}

bool q4m_gemv1(q4m_ops_base & o, const q4_launch & l, const q4a_mm & a, bool fast) {
    if (a.T < 1 || a.T > 8 || a.w.type != q4::T_Q8_0 || a.w.experts != nullptr || ((uintptr_t) a.x & 15u) != 0u ||
        ((a.cols != nullptr || a.T > 1) && a.ldx % 4 != 0)) {
        return false;
    }
    // the fast kernel only where it measured faster than the canonical one: outputs of up to 1024 rows. A verify
    // step (T = 2 to 8) takes it too, a work-group row a column (grid y = T): each column the bits of the decode
    // step's own launch
    fast = fast && a.w.n_out <= q4m_gemv_small_rows;
    if (a.T > 1 && !fast) {
        return false;
    }
    if (!fast && a.w.n_in % 512 != 0) {
        return false;
    }
    q4a_check_mm(a, "gemv");
    if (a.w.n_out == 0) {
        return true;
    }
    const q4m_access acc = acc_mm(a);
    if (fast) {
        o.launch(l, "q4m_gemv1f_Q8_0", q4m_grid{ (unsigned) a.w.n_out, (unsigned) a.T, 1u }, 32 * q4m_gemv1f_sg,
                 (size_t) q4m_gemv1f_sg * sizeof(float), a, &acc);
        return true;
    }
    o.launch(l, "q4m_gemv1c_Q8_0", q4m_grid{ cdiv(a.w.n_out, q4m_gemv1c_nt / 16), 1u, 1u }, q4m_gemv1c_nt, 0, a,
             &acc);
    return true;
}

void q4m_gemm(q4m_ops_base & o, const q4_launch & l, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm");
    if (a.w.n_out == 0) {
        return;
    }
    // a grouped launch (4.7) has one work-group per 16-column block of every tile (<= 64 columns: four blocks)
    const unsigned gy  = a.tiles != nullptr ? (unsigned) (4 * a.n_tiles) : cdiv(a.T, 16);
    const size_t   lds = (size_t) 16 * (size_t) q4k_gemm_xcol(q4_seg_len(a.w.n_in)) * sizeof(float);
    const q4m_access acc = acc_mm(a);  // (a grouped launch names nothing: its tiles' columns come from the device)
    o.launch(l, typed("q4m_gemm", a.w.type).c_str(), q4m_grid{ cdiv(a.w.n_out, 16), gy, 1u }, Q4_GEMM_NT, lds, a,
             &acc);
}

// The fast prompt GEMM (metal/q4m_gemm_fast.metal): the canonical GEMM's checks and shapes, one work-group of 128
// threads per 64 rows x 32 columns (a grouped launch: two per tile of <= 64 columns), group-local memory for the
// round's 64 x 32 weights and 32 x 32 activations (FP32; the epilogue reuses it for its 64 x 32 results)
void q4m_gemm_fast(q4m_ops_base & o, const q4_launch & l, const q4a_mm & a) {
    q4a_check_gemm(a, "gemm");
    if (a.w.n_out == 0) {
        return;
    }
    const unsigned gy  = a.tiles != nullptr ? (unsigned) (2 * a.n_tiles) : cdiv(a.T, q4m_gemm_fast_bn);
    const size_t   lds = (size_t) (q4m_gemm_fast_bm + q4m_gemm_fast_bn) * q4m_gemm_fast_bk * sizeof(float);
    const q4m_access acc = acc_mm(a);  // (a grouped launch names nothing, as in q4m_gemm)
    o.launch(l, typed("q4m_gemm_fast", a.w.type).c_str(), q4m_grid{ cdiv(a.w.n_out, q4m_gemm_fast_bm), gy, 1u },
             q4m_gemm_fast_nt, lds, a, &acc);
}

void q4m_quant_q8(q4m_ops_base & o, const q4_launch & l, const q4a_mm & a) {
    q4a_check_mm(a, "quant_q8");
    const int nb = a.w.n_in / 32;
    o.launch(l, "q4m_quant_q8", q4m_grid{ cdiv(nb, Q4_GEMV_NT / 16), (unsigned) a.T, 1u }, Q4_GEMV_NT, 0, a);
}

// one work-group of 256 threads a row (q4m_norm_row, metal/q4m_norm.metal): the canonical sum by one 16-group, the
// stores by the whole group; the bits of q4k_norm, which leaves a row to one 16-group (latency-bound on an Apple GPU)
void q4m_norm(q4m_ops_base & o, const q4_launch & l, const q4a_norm & a) {
    q4a_check_norm(a);
    if (a.rows == 0) {
        return;
    }
    const q4m_access acc = acc_norm(a);
    o.launch(l, "q4m_norm_row", q4m_grid{ (unsigned) a.rows, 1u, 1u }, q4m_norm_row_nt, 16, a, &acc);
}

void q4m_rope(q4m_ops_base & o, const q4_launch & l, const q4a_rope & a) {
    q4a_check_rope(a);
    if (a.rows == 0) {
        return;
    }
    q4m_access acc;
    acc_rows(acc, a.x, a.rows, a.ldx, a.n, false);
    acc_rows(acc, a.y, a.rows, a.ldy, a.n, true);
    if (a.rope_rows_per <= 0) {
        acc.unnamed = true;
    } else {
        acc_rows(acc, a.rope, (a.rows + a.rope_rows_per - 1) / a.rope_rows_per, a.rope_ld, a.n_rot, false);
    }
    o.launch(l, "q4m_rope", q4m_grid{ q4a_rope_groups_x(a), q4a_rope_groups_y(a), 1u }, q4k_norm_nt, 0, a, &acc);
}

void q4m_elem(q4m_ops_base & o, const q4_launch & l, const q4a_elem & a) {
    q4a_check_elem(a);
    if (a.rows == 0 || a.n == 0) {
        return;
    }
    const char * name = elem_name(a.op);
    if (name == nullptr) {
        throw q4::error("Metal backend: elem: unknown op " + std::to_string(a.op));
    }
    q4m_access acc;
    acc_rows(acc, a.a, a.rows, a.lda, a.n, false);
    acc_rows(acc, a.b, a.rows, a.ldb, a.n, false);
    acc_rows(acc, a.y, a.rows, a.ldy, a.n, true);
    o.launch(l, name, q4m_grid{ q4a_elem_groups_x(a), q4a_elem_groups_y(a), 1u }, q4k_elem_nt, 0, a, &acc);
}

void q4m_steer(q4m_ops_base & o, const q4_launch & l, const q4a_steer & a) {
    q4a_check_steer(a);
    if (a.rows == 0 || a.n == 0 || a.scale == 0.0f) {
        return;
    }
    o.launch(l, "q4m_steer", q4m_grid{ q4a_steer_groups(a), 1u, 1u }, q4k_steer_nt, 0, a);
}

void q4m_hc_up_mix(q4m_ops_base & o, const q4_launch & l, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    const int64_t d = (int64_t) a.hc * a.n_embd;
    q4m_access    acc;
    acc_weight(acc, a.w_up, d);
    acc_rows(acc, a.xn, a.T, a.ldx, d, false);
    acc_rows(acc, a.lo, a.T, a.ldl, a.w_up.n_in, false);
    acc_rows(acc, a.mixed, a.T, a.ldm, a.n_embd, true);
    o.launch(l, typed("q4m_hc_up_mix", a.w_up.type).c_str(), q4m_grid{ cdiv(a.n_embd, 16), (unsigned) a.T, 1u },
             q4m_hc_nt, 0, a, &acc);
}

void q4m_hc_combine(q4m_ops_base & o, const q4_launch & l, const q4a_hc_combine & a) {
    q4a_check_hc_combine(a);
    const int64_t n = (int64_t) a.T * a.hc * a.n_embd;
    q4m_access    acc;  // res in place: one written range
    acc_rows(acc, a.res, a.T, a.ldr, (int64_t) a.hc * a.n_embd, true);
    acc_rows(acc, a.blk, a.T, a.ldb, a.n_embd, false);
    acc_rows(acc, a.inject, a.T, a.hc, a.hc, false);
    o.launch(l, "q4m_hc_combine", q4m_grid{ cdiv(n, q4m_hc_nt), 1u, 1u }, q4m_hc_nt, 0, a, &acc);
}

// Row r of the norm must be stream s of token t (r = t * hc + s): it reads the residual the combine writes, rows of
// n_embd. The norm's output, z and rope stay apart from what the combine reads and writes, since another work-group
// may still be combining its row while one writes its norm.
bool q4m_hc_combine_norm(q4m_ops_base & o, const q4_launch & l, const q4a_hc_combine & c, const q4a_norm & n) {
    q4a_check_hc_combine(c);
    q4a_check_norm(n);
    const int64_t d = (int64_t) c.hc * c.n_embd;
    if (c.T <= 0 || c.hc <= 0 || n.x != c.res || n.ldx != c.n_embd || c.ldr != d || n.n != c.n_embd ||
        (int64_t) n.rows != (int64_t) c.T * c.hc || n.z != nullptr || n.rope != nullptr || n.y == nullptr) {
        return false;
    }
    q4m_access cw, nw;  // the combine's ranges, the norm's output
    acc_rows(cw, c.res, c.T, c.ldr, d, true);
    acc_rows(cw, c.blk, c.T, c.ldb, c.n_embd, false);
    acc_rows(cw, c.inject, c.T, c.hc, c.hc, false);
    acc_rows(nw, n.y, n.rows, n.ldy, n.n, true);
    if (cw.unnamed || nw.unnamed || nw.n != 1) {
        return false;
    }
    for (int i = 0; i < cw.n; ++i) {
        if (nw.s[0].lo < cw.s[i].hi && cw.s[i].lo < nw.s[0].hi) {
            return false;
        }
    }
    q4m_access acc = cw;
    acc_rows(acc, n.y, n.rows, n.ldy, n.n, true);
    acc_rows(acc, n.w, n.w_groups, n.n, n.n, false);
    q4m_hc_norm_args a;
    a.c = c;
    a.n = n;
    o.launch(l, "q4m_hc_combine_norm", q4m_grid{ (unsigned) n.rows, 1u, 1u }, q4m_norm_row_nt, 16, a, &acc);
    return true;
}

void q4m_router(q4m_ops_base & o, const q4_launch & l, const q4a_router & a) {
    q4a_check_router(a);
    q4m_access acc;
    acc_rows(acc, a.logits, a.T, a.ld, a.ne, false);
    acc_rows(acc, a.sg_logit, a.T, 1, 1, false);
    acc_rows(acc, a.sel, a.T, a.k0, a.k0, true);
    acc_rows(acc, a.wts, a.T, a.k0, a.k0, true);
    acc_rows(acc, a.sg, a.T, 1, 1, true);
    acc_rows(acc, a.counts, 1, a.ne, a.ne, true);  // (atomic adds)
    acc.unnamed = acc.unnamed || a.rot_x != nullptr || a.rot_fitq != nullptr;
    o.launch(l, "q4m_router", q4m_grid{ (unsigned) a.T, 1u, 1u }, q4m_moe_nt,
             q4a_router_lds(q4m_moe_nt, a.ne, a.k0, a.n_groups), a, &acc);
}

void q4m_moe_count(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    if (a.zero_counts) {
        o.fill(l, a.counts, 0, (size_t) a.n_expert * sizeof(int32_t));  // in order: after the earlier work
    }
    o.launch(l, "q4m_moe_count", q4m_grid{ (unsigned) a.T, 1u, 1u }, q4m_moe_small_nt, 0, a);
}

void q4m_moe_scan(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    o.launch(l, "q4m_moe_scan", q4m_grid{ 1u, 1u, 1u }, q4m_moe_nt, q4k_moe_scan_lds(q4m_moe_nt), a);
}

void q4m_moe_fill(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    o.launch(l, "q4m_moe_fill", q4m_grid{ (unsigned) a.T, 1u, 1u }, q4m_moe_small_nt, 0, a);
}

// the decode gate/up: q4m_moe_up_q6w for Q6_K at segments of 32 (metal/q4m_moe.metal: the bits of q4k_moe_up, the
// Q6_K codes from aligned words), else q4k_moe_up's instance of the type
void q4m_moe_up(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a) {
    q4a_check_moe(a);
    if (a.k_il == 0) {
        return;
    }
    q4m_access acc;  // slot t * k0 + j of token t < T, j < k_il: its act row of n_ff values
    acc_experts(acc, a, true);
    acc_rows(acc, a.cur, a.T, a.ldx, a.n_embd, false);
    acc_rows(acc, a.sel, a.T, a.lsel, a.k_il, false);
    acc_rows(acc, a.act, (int64_t) a.T * a.k0, a.lda, a.n_ff, true);
    const bool merged = q4a_moe_merged(a);
    if (q4m_q6w_weight(merged ? a.gate_up : a.gate, a.n_embd) &&
        (merged || q4m_q6w_weight(a.up, a.n_embd)) && q4m_q6w_rows(a.cur, a.ldx)) {
        o.launch(l, "q4m_moe_up_q6w", q4m_grid{ cdiv(a.n_ff, q4m_moe_small_nt / 16), (unsigned) a.k_il, (unsigned) a.T },
                 q4m_moe_small_nt, 0, a, &acc);
        return;
    }
    o.launch(l, typed("q4m_moe_up", q4a_moe_gu_type(a)).c_str(),
             q4m_grid{ cdiv(a.n_ff, 16), (unsigned) a.k_il, (unsigned) a.T }, q4m_moe_nt, 0, a, &acc);
}

// The slots' d rows in parallel into the lane buffer (q4m_moe_down_dec_*, or q4m_moe_down_q6w for Q6_K at segments of
// 32), then the combine in slot order (q4m_moe_combine): the arithmetic of q4k_moe_down, which runs a row's slots one
// after another. The lane buffer holds the CPU lane's rows of the slots whose expert is not resident (those the device
// pass skips).
void q4m_moe_down(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a) {
    q4a_check_moe(a);
    if (a.k_il == 0) {
        return;
    }
    const int64_t slots = (int64_t) a.T * a.k0;
    if (a.lane != nullptr && a.ldlane >= a.n_embd) {
        q4m_access dec;  // the slots' d rows into the lane buffer
        acc_experts(dec, a, false);
        acc_rows(dec, a.sel, a.T, a.lsel, a.k_il, false);
        acc_rows(dec, a.act, slots, a.lda, a.n_ff, false);
        acc_rows(dec, a.lane, slots, a.ldlane, a.n_embd, true);
        const bool        q6w  = q4m_q6w_weight(a.down, a.n_ff) && q4m_q6w_rows(a.act, a.lda);
        const std::string name = q6w ? std::string("q4m_moe_down_q6w") : typed("q4m_moe_down_dec", a.down.type);
        o.launch(l, name.c_str(), q4m_grid{ cdiv(a.n_embd, 16), (unsigned) (a.T * a.k_il), 1u }, q4m_moe_nt, 0, a,
                 &dec);
        q4m_moe_combine(o, l, a);
        return;
    }
    q4m_access acc;  // the dots and the slots' sum in one pass (the lane rows of absent experts read)
    acc_experts(acc, a, false);
    acc_rows(acc, a.sel, a.T, a.lsel, a.k_il, false);
    acc_rows(acc, a.act, slots, a.lda, a.n_ff, false);
    acc_rows(acc, a.lane, slots, a.ldlane, a.n_embd, false);
    acc_rows(acc, a.wts, a.T, a.lwt, a.k_il, false);
    acc_rows(acc, a.sh, a.T, a.ldh, a.n_embd, false);
    acc_rows(acc, a.out, a.T, a.ldo, a.n_embd, true);
    o.launch(l, typed("q4m_moe_down", a.down.type).c_str(), q4m_grid{ cdiv(a.n_embd, 16), (unsigned) a.T, 1u },
             q4m_moe_nt, 0, a, &acc);
}

void q4m_moe_up_slots(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    if (a.k_il == 0) {
        return;
    }
    o.launch(l, typed("q4m_moe_up_slots", q4a_moe_gu_type(a)).c_str(),
             q4m_grid{ cdiv(a.n_ff, 16), (unsigned) (a.T * a.k_il), 1u }, q4m_moe_nt, 0, a);
}

void q4m_moe_down_slots(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    if (a.k_il == 0) {
        return;
    }
    o.launch(l, typed("q4m_moe_down_slots", a.down.type).c_str(),
             q4m_grid{ cdiv(a.n_embd, 16), (unsigned) (a.T * a.k_il), 1u }, q4m_moe_nt, 0, a);
}

void q4m_moe_combine(q4m_ops_base & o, const q4_launch & l, const q4a_moe & a) {
    q4a_check_moe(a);
    if (a.k_il == 0) {
        return;
    }
    q4m_access acc;
    acc_rows(acc, a.lane, (int64_t) a.T * a.k0, a.ldlane, a.n_embd, false);
    acc_rows(acc, a.wts, a.T, a.lwt, a.k_il, false);
    acc_rows(acc, a.sh, a.T, a.ldh, a.n_embd, false);
    acc_rows(acc, a.out, a.T, a.ldo, a.n_embd, true);
    o.launch(l, "q4m_moe_combine", q4m_grid{ cdiv(a.n_embd, 16), (unsigned) a.T, 1u }, q4m_moe_nt, 0, a, &acc);
}

void q4m_attn_prep(q4m_ops_base & o, const q4_launch & l, const q4a_attn_prep & a) {
    const uint64_t lds  = q4k_attn_prep_check(a);
    const int      rows = a.nh + 2 * a.kv.nkv + a.ih;
    o.launch(l, "q4m_attn_prep", q4m_grid{ cdiv(rows, 16), (unsigned) a.seq.T_cap, 1u }, q4m_attn_nt, (size_t) lds,
             a);
}

// per sub-batch of ta tokens: the partial slots, then their merge
void q4m_attn(q4m_ops_base & o, const q4_launch & l, const q4a_attn & a0, int ta) {
    const uint64_t lds = q4k_attn_args_check(a0, ta);
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_attn  a = a0;
        const int n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0        = t0;
        o.launch(l, "q4m_attn", q4m_grid{ (unsigned) a.ns_max, (unsigned) a.kv.nkv, (unsigned) n }, q4m_attn_nt,
                 (size_t) lds, a);
        o.launch(l, "q4m_attn_merge", q4m_grid{ (unsigned) a.nh, (unsigned) n, 1u }, q4m_attn_nt,
                 (size_t) (q4a_attn_slots * 4), a);
    }
}

void q4m_qsa_pool(q4m_ops_base & o, const q4_launch & l, const q4a_qsa_pool & a, int pools_cap) {
    const uint64_t lds = q4k_qsa_pool_check(a, pools_cap);
    if (pools_cap > 0) {
        o.launch(l, "q4m_qsa_pool", q4m_grid{ cdiv(pools_cap, 4), 1u, 1u }, q4m_qsa_pool_nt, (size_t) lds, a);
    }
    const unsigned gx = cdiv(a.seq.T_cap, 4);
    o.launch(l, "q4m_qsa_tail", q4m_grid{ gx > 0u ? gx : 1u, 1u, 1u }, q4m_qsa_pool_nt, (size_t) (lds / 2), a);
}

// per sub-batch of ta tokens: the scores of every pool, then the top-k
void q4m_qsa_select(q4m_ops_base & o, const q4_launch & l, const q4a_qsa_sel & a0, int max_pools, int ta) {
    const uint64_t lds = q4k_qsa_sel_check(a0, max_pools, ta);
    const unsigned gx  = (unsigned) (q4a_kpool_pad(max_pools) / 64);
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_qsa_sel a = a0;
        const int   n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0          = t0;
        o.launch(l, "q4m_qsa_score", q4m_grid{ gx, (unsigned) n, 1u }, q4m_qsa_score_nt, (size_t) lds, a);
        o.launch(l, "q4m_qsa_topk", q4m_grid{ (unsigned) n, 1u, 1u }, q4m_qsa_topk_nt, (size_t) q4k_topk_lds, a);
    }
}

void q4m_gdn_conv(q4m_ops_base & o, const q4_launch & l, const q4a_gdn & a) {
    q4a_check_gdn(a, "conv");
    o.launch(l, "q4m_gdn_conv", q4m_grid{ cdiv(q4a_gdn_cd(a), q4m_gdn_nt), cdiv(a.seq.T_cap, Q4K_GDN_CONV_TT), 1u },
             q4m_gdn_nt, 0, a);
}

void q4m_gdn_prep(q4m_ops_base & o, const q4_launch & l, const q4a_gdn & a) {
    q4a_check_gdn(a, "prep");
    const unsigned gx = std::max(cdiv(2 * a.Hk, q4m_gdn_nt / 16), cdiv(a.Hv, q4m_gdn_nt));
    o.launch(l, "q4m_gdn_prep", q4m_grid{ gx, (unsigned) a.seq.T_cap, 1u }, q4m_gdn_nt, 0, a);
}

void q4m_gdn_scan(q4m_ops_base & o, const q4_launch & l, const q4a_gdn & a) {
    q4a_check_gdn(a, "scan");
    const char * name = a.S == 16 ? "q4m_gdn_scan_1" : a.S == 32 ? "q4m_gdn_scan_2" : a.S == 64 ? "q4m_gdn_scan_4"
                      : a.S == 128 ? "q4m_gdn_scan_8" : "q4m_gdn_scan_16";  // 256 (q4a_check_gdn)
    o.launch(l, name, q4m_grid{ cdiv((int64_t) a.Hv * a.S, q4m_gdn_nt / 16), 1u, 1u }, q4m_gdn_nt,
             q4k_gdn_scan_lds_bytes(a.S), a);
}

// The WY chunked form asks 34 KiB of group-local memory for its two 64 x 65 matrices, more than an Apple GPU has
// (32 KiB): there the sequential scan runs instead, which leaves the same state and outputs as the reference
// (bit for bit its CPU twin; the WY form is a faster way to the same values, within its N(1e-6) bar)
void q4m_gdn_wy(q4m_ops_base & o, const q4_launch & l, const q4a_gdn & a) {
    q4a_check_gdn(a, "wy");
    if (q4k_gdn_wy_mat_lds_bytes() > o.info(l.dev).lds_max) {
        q4m_gdn_scan(o, l, a);
        return;
    }
    o.launch(l, "q4m_gdn_wy_mat", q4m_grid{ cdiv(a.seq.T_cap, q4m_gdn_c), (unsigned) a.Hv, 1u }, q4m_gdn_nt,
             q4k_gdn_wy_mat_lds_bytes(), a);
    const char * name = a.S == 16 ? "q4m_gdn_wy_state_1" : a.S == 32 ? "q4m_gdn_wy_state_2"
                      : a.S == 64 ? "q4m_gdn_wy_state_4" : "q4m_gdn_wy_state_8";  // 128 (q4a_check_gdn)
    o.launch(l, name, q4m_grid{ cdiv((int64_t) a.Hv * a.S, q4m_gdn_nt / 16), 1u, 1u }, q4m_gdn_nt,
             q4k_gdn_wy_state_lds_bytes(a.S), a);
}

void q4m_gdn_out(q4m_ops_base & o, const q4_launch & l, const q4a_gdn & a) {
    q4a_check_gdn(a, "out");
    o.launch(l, "q4m_gdn_out", q4m_grid{ cdiv(a.Hv, q4m_gdn_nt / 16), (unsigned) a.seq.T_cap, 1u }, q4m_gdn_nt, 0, a);
}

void q4m_ple_gate(q4m_ops_base & o, const q4_launch & l, const q4a_ple & a) {
    q4a_check_ple(a);
    if (q4a_ple_gate_vec_ok(a)) {
        o.launch(l, "q4m_ple_gate_vec", q4m_grid{ (unsigned) a.seq.T_cap, 1u, 1u }, q4k_ple_gate_vec_nt,
                 q4k_ple_gate_vec_lds, a);
        return;
    }
    const int32_t rows = a.seq.T_cap * a.hc;
    o.launch(l, "q4m_ple_gate", q4m_grid{ cdiv(rows, q4m_ple_nt / 16), 1u, 1u }, q4m_ple_nt, 0, a);
}

void q4m_ple_conv(q4m_ops_base & o, const q4_launch & l, const q4a_ple & a) {
    q4a_check_ple_conv(a);
    const int32_t d = a.hc * a.n_embd;
    if (q4a_ple_conv_2d_ok(a)) {
        o.launch(l, "q4m_ple_conv_2d", q4m_grid{ cdiv(d >> 2, q4k_ple_conv2d_nt), q4a_ple_conv_2d_gy(a), 1u },
                 q4k_ple_conv2d_nt, 0, a);
        o.launch(l, "q4m_ple_conv_hist", q4m_grid{ cdiv(d, q4m_ple_conv_nt), 1u, 1u }, q4m_ple_conv_nt, 0, a);
        return;
    }
    o.launch(l, "q4m_ple_conv", q4m_grid{ cdiv(d, q4m_ple_conv_nt), 1u, 1u }, q4m_ple_conv_nt, 0, a);
}

// T is not read here: the record is device memory, and the work-groups past the live inputs return (the grid is the
// record's capacity). Without a table the record carries the rows and the F32 instance only copies.
void q4m_embed(q4m_ops_base & o, const q4_launch & l, const q4a_head & a) {
    q4a_check_embed(a);
    int            qk = 0, bytes = 0;
    const uint32_t type = q4d_block_of(a.embd.type, qk, bytes) ? a.embd.type : (uint32_t) q4::T_F32;
    o.launch(l, typed("q4m_embed", type).c_str(), q4m_grid{ (unsigned) (a.seq.T_cap > 0 ? a.seq.T_cap : 1), 1u, 1u },
             q4m_embed_nt, 0, a);
}

void q4m_mtp_in(q4m_ops_base & o, const q4_launch & l, const q4a_head & a) {
    q4a_check_mtp_in(a);
    o.launch(l, "q4m_mtp_in", q4m_grid{ (unsigned) ((a.seq.T_cap > 0 ? a.seq.T_cap : 1) * a.hc), 1u, 1u },
             q4m_mtp_in_nt, (size_t) Q4_RED_FLOATS(q4m_mtp_in_nt) * sizeof(float), a);
}

void q4m_draft_pick(q4m_ops_base & o, const q4_launch & l, const q4a_head & a) {
    q4a_check_draft_pick(a);
    if (a.scratch != nullptr && a.n_vocab >= 4096) {
        o.launch(l, "q4m_draft_pick_p1", q4m_grid{ (unsigned) q4m_draft_pick_p1_nb, 1u, 1u }, q4m_draft_pick_p1_nt,
                 q4k_draft_pick_p1_lds_bytes(q4m_draft_pick_p1_nt), a);
        o.launch(l, "q4m_draft_pick_p2", q4m_grid{ 1u, 1u, 1u }, q4m_draft_pick_p2_nt,
                 q4k_draft_pick_p2_lds_bytes(q4m_draft_pick_p2_nt), a);
        return;
    }
    o.launch(l, "q4m_draft_pick", q4m_grid{ 1u, 1u, 1u }, q4m_draft_pick_nt, q4k_draft_pick_lds_bytes(q4m_draft_pick_nt),
             a);
}

void q4m_selftest(q4m_ops_base & o, const q4_launch & l, const q4a_selftest & a) {
    if (a.n_groups < 1 || (a.nt != 64 && a.nt != 128 && a.nt != 256 && a.nt != 512)) {
        throw q4::error("Metal backend: selftest: " + std::to_string(a.n_groups) + " work-groups of " +
                        std::to_string(a.nt) + " threads (64, 128, 256 or 512)");
    }
    o.launch(l, ("q4m_selftest_" + std::to_string(a.nt)).c_str(), q4m_grid{ (unsigned) a.n_groups, 1u, 1u }, a.nt,
             q4k_selftest_lds_bytes(a.nt), a);
}

namespace {

// ================================================================================================================
// the ops object: q4_dev_ops over the launchers above, and q4_dev_fb (the fallback kernels, the path switches)

class q4m_ops final : public q4m_ops_base, public q4_dev_fb, public q4_dev_hcfast_ops {
  public:
    explicit q4m_ops(const std::vector<int> & devices) : q4m_ops_base(devices) {}

    // q4_dev_hcfast_ops: the combine and the norm in one launch with their bits (any mode, as the canonical pair);
    // every other hook declines
    void hc_combine_norm(const q4_launch & l, const q4a_hc_combine & c, const q4a_norm & n) override {
        run("hc_combine_norm", [&] {
            if (q4m_hc_combine_norm(*this, l, c, n)) {
                return;
            }
            q4m_hc_combine(*this, l, c);
            q4m_norm(*this, l, n);
        });
    }
    bool shexp_gu_swiglu(const q4_launch &, const q4a_mm &, const q4a_mm &, float *) override { return false; }
    bool gdn_step_t1(const q4_launch &, const q4a_gdn &) override { return false; }

    void fb(const q4_launch & l, const q4a_fb & a) override {
        run("fallback", [&] {
            if (a.seq.step == nullptr || a.seq.T_cap <= 0) {
                throw q4::error("Metal backend: the fallback kernel has no step record");
            }
            const char * name = fb_name(a.op);
            if (name == nullptr) {
                throw q4::error("Metal backend: unknown fallback op " + std::to_string(a.op));
            }
            const int64_t Tc = a.seq.T_cap;
            int64_t       X = a.n, Y = Tc;
            switch (a.op) {
                case q4fb_embed: Y = Tc * a.hc; break;
                case q4fb_mtp_cat: X = (int64_t) 2 * a.n; Y = Tc * a.hc; break;
                case q4fb_cell_pos: X = 3; break;
                case q4fb_moe_x: Y = Tc * (a.k_il > 1 ? a.k_il : 1); break;
                default: break;
            }
            launch(l, name, q4m_grid{ cdiv(X, q4fb_nt), (unsigned) Y, 1u }, q4fb_nt, 0, a);
        });
    }
    void set_fast(bool on) override { fast_ = on; }
    void set_prompt_fast(bool on) override { prompt_fast_ = on; }
    void reserve_fast(int dev, uint64_t floats) override {
        (void) dev;
        (void) floats;
    }

    // a grouped launch (the prefill MoE's expert blocks, 4.7) and a prompt (T > 8, contiguous columns): the fast GEMM
    // (metal/q4m_gemm_fast.metal) while the schedule's prompt switch is on (never under --repeatable), else the
    // canonical GEMM (bit for bit the GEMV's column). Shorter cuts and gathered columns: the GEMV, 8 columns a launch
    void mm(const q4_launch & l, const q4a_mm & a) override {
        if (a.T <= 0 || a.w.n_out == 0) {
            return;
        }
        run("mm", [&] {
            if (a.tiles != nullptr || (a.T > 8 && a.cols == nullptr)) {
                if (prompt_fast_) {
                    q4m_gemm_fast(*this, l, a);
                } else {
                    q4m_gemm(*this, l, a);
                }
                return;
            }
            for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
                q4a_mm k = a;
                k.T      = a.T - t0 < 8 ? a.T - t0 : 8;
                if (a.cols != nullptr) {
                    k.cols = a.cols + t0;
                } else {
                    k.x = a.x + (int64_t) t0 * a.ldx;
                    k.y = a.y + (int64_t) t0 * a.ldy;
                    if (a.y2 != nullptr) {
                        k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
                    }
                    if (a.col_scale != nullptr) {
                        k.col_scale = a.col_scale + t0;
                    }
                }
                if (!q4m_gemv1(*this, l, k, fast_)) {
                    q4m_gemv(*this, l, k);
                }
            }
        });
    }
    void quant_q8(const q4_launch & l, const q4a_mm & a) override { run("quant_q8", [&] { q4m_quant_q8(*this, l, a); }); }
    void decode_rows(const q4_launch & l, const q4a_mm & a) override {
        run("decode_rows", [&] { q4m_decode_rows(*this, l, q4a_decode_all(a)); });
    }
    void norm(const q4_launch & l, const q4a_norm & a) override { run("norm", [&] { q4m_norm(*this, l, a); }); }
    void rope(const q4_launch & l, const q4a_rope & a) override { run("rope", [&] { q4m_rope(*this, l, a); }); }
    void elem(const q4_launch & l, const q4a_elem & a) override { run("elem", [&] { q4m_elem(*this, l, a); }); }
    void steer(const q4_launch & l, const q4a_steer & a) override { run("steer", [&] { q4m_steer(*this, l, a); }); }
    void hc_up_mix(const q4_launch & l, const q4a_hc & a) override {
        run("hc_up_mix", [&] { q4m_hc_up_mix(*this, l, a.mix); });
    }
    void hc_combine(const q4_launch & l, const q4a_hc & a) override {
        run("hc_combine", [&] { q4m_hc_combine(*this, l, a.combine); });
    }
    void router(const q4_launch & l, const q4a_router & a) override { run("router", [&] { q4m_router(*this, l, a); }); }
    void moe_count(const q4_launch & l, const q4a_moe & a) override {
        run("moe_count", [&] { q4m_moe_count(*this, l, a); });
    }
    void moe_scan(const q4_launch & l, const q4a_moe & a) override { run("moe_scan", [&] { q4m_moe_scan(*this, l, a); }); }
    void moe_fill(const q4_launch & l, const q4a_moe & a) override { run("moe_fill", [&] { q4m_moe_fill(*this, l, a); }); }
    void moe_up(const q4_launch & l, const q4a_moe & a) override { run("moe_up", [&] { q4m_moe_up(*this, l, a); }); }
    void moe_down(const q4_launch & l, const q4a_moe & a) override { run("moe_down", [&] { q4m_moe_down(*this, l, a); }); }
    void attn_prep(const q4_launch & l, const q4a_attn_prep & a) override {
        run("attn_prep", [&] { q4m_attn_prep(*this, l, a); });
    }
    void qsa_pool(const q4_launch & l, const q4a_qsa & q) override {
        run("qsa_pool", [&] { q4m_qsa_pool(*this, l, q.pool, q.pools_cap); });
    }
    // the scores and the top-k of every sub-batch (qsa_topk is part of this launcher, as on SYCL)
    void qsa_score(const q4_launch & l, const q4a_qsa & q) override {
        run("qsa_score", [&] { q4m_qsa_select(*this, l, q.sel, q.max_pools, q4a_attn_ta); });
    }
    // attention over every sub-batch, each followed by its merge (attn_merge is part of this launcher)
    void attn(const q4_launch & l, const q4a_attn & a) override { run("attn", [&] { q4m_attn(*this, l, a, q4a_attn_ta); }); }
    void gdn_conv(const q4_launch & l, const q4a_gdn & a) override { run("gdn_conv", [&] { q4m_gdn_conv(*this, l, a); }); }
    void gdn_prep(const q4_launch & l, const q4a_gdn & a) override { run("gdn_prep", [&] { q4m_gdn_prep(*this, l, a); }); }
    void gdn_scan(const q4_launch & l, const q4a_gdn & a) override { run("gdn_scan", [&] { q4m_gdn_scan(*this, l, a); }); }
    void gdn_wy(const q4_launch & l, const q4a_gdn & a) override { run("gdn_wy", [&] { q4m_gdn_wy(*this, l, a); }); }
    void gdn_out(const q4_launch & l, const q4a_gdn & a) override { run("gdn_out", [&] { q4m_gdn_out(*this, l, a); }); }
    void ple_gate(const q4_launch & l, const q4a_ple & a) override { run("ple_gate", [&] { q4m_ple_gate(*this, l, a); }); }
    void ple_conv(const q4_launch & l, const q4a_ple & a) override { run("ple_conv", [&] { q4m_ple_conv(*this, l, a); }); }
    void embed(const q4_launch & l, const q4a_head & a) override { run("embed", [&] { q4m_embed(*this, l, a); }); }
    void mtp_in(const q4_launch & l, const q4a_head & a) override { run("mtp_in", [&] { q4m_mtp_in(*this, l, a); }); }
    void draft_pick(const q4_launch & l, const q4a_head & a) override {
        run("draft_pick", [&] { q4m_draft_pick(*this, l, a); });
    }
    void selftest(const q4_launch & l, const q4a_selftest & a) override {
        run("selftest", [&] { q4m_selftest(*this, l, a); });
    }

    // the families the launchers above run inside another (as on SYCL): the schedule never calls them
    void qsa_topk(const q4_launch &, const q4a_qsa &) override { not_built("qsa_topk", "qsa_score runs the top-k"); }
    void attn_merge(const q4_launch &, const q4a_attn &) override { not_built("attn_merge", "attn runs the merge"); }

  private:
    [[noreturn]] static void not_built(const char * fam, const char * why) {
        throw q4::error(std::string("Metal backend: the ") + fam + " kernels are not launched on their own (" + why +
                        ")");
    }

    bool fast_        = false;  // the schedule's decode fast-path switch (of the families here only the T = 1 Q8_0
                                // GEMV has a fast kernel: q4m_gemv1)
    bool prompt_fast_ = false;  // the prompt switch (set_prompt_fast): the fast GEMM for T > 8 and grouped launches
};

}  // namespace

namespace q4 {

std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options & opt) {
    return std::unique_ptr<q4_dev_ops>(new q4m_ops(opt.devices));
}

std::vector<q4_dev_info> probe_gpu_devices() {
    return q4m_probe_devices();
}

std::unique_ptr<backend> make_gpu_backend(const model & m, const gpu_backend_options & opt) {
    // refused before the device, the kernel library and the weights' upload
    if (m.file().is_fitq()) {
        throw q4::error("Metal backend: the model has FITQ weights, and the Metal backend has no FITQ kernels: use a "
                        "GGUF quant of the model");
    }
    return make_dev_backend(m, opt, make_gpu_dev_ops(opt));
}

}  // namespace q4
