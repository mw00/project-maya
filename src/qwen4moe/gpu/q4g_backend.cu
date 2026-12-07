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
#include "q4a_selftest.h"
#include "q4g_ctx.h"
#include "q4k_attn.h"
#include "q4k_attn_fast.h"
#include "q4k_attn_pf.h"
#include "q4k_attn_tc.h"
#include "q4k_decode.h"
#include "q4k_fast_mm.h"
#include "q4k_gemm.h"
#include "q4k_elem.h"
#include "q4k_fb.h"
#include "q4k_gdn.h"
#include "q4k_gdn_fast.h"
#include "q4k_gdn_wy.h"
#include "q4k_moe_fast.h"
#include "q4k_tp_mailbox.h"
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
void q4g_gdn_check();

// G4's launchers (gpu/q4g_gemm.cu; no header declares them)
void q4g_gemm(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_f16(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_mma(q4g_stream_t s, const q4a_mm & a);
bool q4g_gemm_supported(uint32_t type);
bool q4g_gemm_mma_supported();
// the batched prompt path's grouped expert GEMM (gpu/q4g_pfil.cu)
void q4g_pf_gemm(q4g_stream_t s, const q4a_mm & a);
void q4g_pf_check();
q4g_error_t q4g_selftest(q4g_stream_t stream, const q4a_selftest & a);
// EXL3 (gpu/q4g_exl3.cu)
int  q4g_exl3_slices(const q4a_mm & a, int n_cu);
void q4g_exl3_mm(q4g_stream_t s, const q4a_mm & a, int ks, float * xh, float * part);
void q4g_exl3_check();
// FITQ (gpu/q4g_fitq.cu)
int  q4g_fitq_slices(const q4a_mm & a, int n_cu);
void q4g_fitq_scratch(const q4a_mm & a, int ks, uint64_t * xh_floats, uint64_t * part_floats);
void q4g_fitq_mm(q4g_stream_t s, const q4a_mm & a, int ks, float * xh, float * part);
void q4g_fitq_repack_inplace(q4g_stream_t s, void * payload, void * tmp, size_t tmp_bytes, int N, int K, int code);
bool q4g_fitq_can_imma(const q4a_mm & a);
int  q4g_fitq_imma_slices(const q4a_mm & a, int n_cu);
void q4g_fitq_imma_scratch(const q4a_mm & a, int ks, uint64_t * x_floats, uint64_t * z_floats);
void q4g_fitq_imma_rot_a8(q4g_stream_t s, const q4_wdesc & w, const float * x, int32_t ldx, int32_t T, float * x_buf);
void q4g_fitq_imma_mm(q4g_stream_t s, const q4a_mm & a, int ks, float * x_buf, float * z_buf);
void q4g_fitq_imma_moe_dyn_scratch(const q4a_mm & a, int x_rows, int max_tiles, int ks, uint64_t * x_floats,
                                   uint64_t * z_floats);
void q4g_fitq_imma_moe_dyn(q4g_stream_t s, const q4a_mm & a, const int32_t * tok_in, const int32_t * d_meta,
                           int x_rows, int max_tiles, int ks, float * x_buf, float * z_buf, bool bf16_in = false,
                           bool bf16_out = false);
void q4g_fitq_check();

// ================================================================================================================
// the fallback kernels (q4a_fb, q4_dev_forward.h; the bodies in gpu/q4k_fb.h, shared with sycl/q4s_backend.cpp):
// grids sized for seq.T_cap, the live T, n0 and slot read from the device record, so a captured graph replays them

namespace {

constexpr int q4fb_ant  = 128;  // attention: one work-group per (input, head)
constexpr int q4fb_dpt  = 4;    // attention: head dims per thread (hd <= 512)

// the KV types: T_F32 = 0, T_F16 = 1, T_Q8_0 = 8 (blocks of 32 values: the F16 scale, then 32 int8, 34 bytes)
constexpr uint32_t q4fb_q8 = 8;

Q4_DEV uint64_t q4fb_rb(uint32_t type, int32_t n) {
    return type == 0 ? (uint64_t) n * 4u : type == q4fb_q8 ? (uint64_t) (n / 32) * 34u : (uint64_t) n * 2u;
}

Q4_DEV float q4fb_ld(const uint8_t * row, uint32_t type, int32_t i) {
    if (type == q4fb_q8) {  // as q4::dequantize_row: (float) q * f16(d)
        const uint8_t * b = row + (uint64_t) (i / 32) * 34u;
        return (float) (int8_t) b[2 + i % 32] * q4_f16_to_f32((uint16_t) (b[0] | (b[1] << 8)));
    }
    return type == 0 ? reinterpret_cast<const float *>(row)[i] : q4_f16_to_f32(reinterpret_cast<const uint16_t *>(row)[i]);
}

// value i of the Q8_0 block of src that holds it, as q4::quantize_row(T_Q8_0) (q4_quant.cpp enc_q8_0) stores it:
// amax (the first maximum), d = amax / 127, id = 1 / d (0 for d = 0), q = the low byte of trunc(roundf(x * id)); *h
// gets the scale's F16 bits
Q4_DEV uint8_t q4fb_q8_code(const float * src, int32_t i, uint16_t * h) {
    const float * x    = src + (i / 32) * 32;
    float         amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float v = q4_fabsf(x[j]);
        amax          = amax > v ? amax : v;
    }
    const float d  = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    *h             = q4_f32_to_f16(d);
    const float   r = q4x_roundf(x[i % 32] * id);
    const int32_t t = r > -2147483904.0f && r < 2147483648.0f ? (int32_t) r : (int32_t) 0x80000000u;  // trunc_i32
    return (uint8_t) ((uint32_t) t & 0xffu);
}

// stores value i of the row src (n values; Q8_0: the whole row is read for i's block) into row in the KV type
Q4_DEV void q4fb_st(uint8_t * row, uint32_t type, int32_t i, const float * src) {
    if (type == 0) {
        reinterpret_cast<float *>(row)[i] = src[i];
    } else if (type == q4fb_q8) {
        uint16_t        h = 0;
        const uint8_t   q = q4fb_q8_code(src, i, &h);
        uint8_t * const b = row + (uint64_t) (i / 32) * 34u;
        b[2 + i % 32]     = q;
        if (i % 32 == 0) {
            b[0] = (uint8_t) (h & 0xffu);
            b[1] = (uint8_t) (h >> 8);
        }
    } else {
        reinterpret_cast<uint16_t *>(row)[i] = q4_f32_to_f16(src[i]);
    }
}

Q4_DEV float q4fb_round(uint32_t type, const float * src, int32_t i) {  // value i of src as the KV type stores it
    if (type == q4fb_q8) {
        uint16_t      h = 0;
        const uint8_t q = q4fb_q8_code(src, i, &h);
        return (float) (int8_t) q * q4_f16_to_f32(h);
    }
    return type == 0 ? src[i] : q4_f16_to_f32(q4_f32_to_f16(src[i]));
}

Q4_DEV uint8_t * q4fb_page(const q4a_kv & kv, int32_t slot, int32_t c) {
    const int32_t page = kv.page_tab[(int64_t) slot * kv.max_pages + c / kv.page_cells];
    return q4a_page_base(kv, page);
}

// the reference's dot product (eight partial sums, then a fixed tree), y in the KV type
Q4_DEV float q4fb_dot_kv(const float * a, const uint8_t * y, uint32_t type, int32_t n) {
    float   acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t i      = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] = acc[k] + a[i + k] * q4fb_ld(y, type, i + k);
        }
    }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < n; ++i) {
        s = s + a[i] * q4fb_ld(y, type, i);
    }
    return s;
}

template <int OP> Q4_DEV void q4fb_elementwise_ext(const q4_item & it, const q4a_fb & a) {
    const int i = it.bx() * it.nt() + it.tid();
    const int r = it.by();
    if (i >= (OP == q4fb_qsa_score ? a.ldy : (OP == q4fb_mtp_cat ? 2 * a.n : a.n))) {
        return;
    }
    const int64_t E = a.n, hc = a.hc;
    if (OP == q4fb_embed) {
        a.y[(int64_t) r * E + i] = a.a[(r / hc) * E + i];
    } else if (OP == q4fb_hc_mix) {
        float sum = 0.0f;
        for (int64_t s = 0; s < hc; ++s) {
            const int64_t k = ((int64_t) r * hc + s) * E + i;
            sum             = sum + a.a[k] * q4x_sigmoid(a.b[k]);
        }
        a.y[(int64_t) r * E + i] = a.alpha * sum;
    } else if (OP == q4fb_hc_combine) {
        float w = q4x_sigmoid(a.b[r]);
        w       = w * 2.0f;
        float * y = a.y + (int64_t) r * E + i;
        *y        = a.a[(r / hc) * E + i] * w + *y;
    } else if (OP == q4fb_tap) {
        float acc = a.a[(int64_t) r * hc * E + i];
        for (int64_t s = 1; s < hc; ++s) {
            acc = acc + a.a[((int64_t) r * hc + s) * E + i];
        }
        a.y[(int64_t) r * E + i] = acc * a.alpha;
    } else if (OP == q4fb_mtp_cat) {  // r: input * hc + stream
        a.y[(int64_t) r * 2 * E + i] = i < E ? a.a[(r / hc) * E + i] : a.b[(int64_t) r * E + (i - E)];
    } else if (OP == q4fb_moe_gather) {
        a.y[(int64_t) r * E + i] = a.a[(int64_t) (r / a.k0) * E + i];
    } else if (OP == q4fb_rows_gather) {
        a.y[(int64_t) r * E + i] = a.a[(int64_t) (a.idx[r] / a.k0) * E + i];
    } else if (OP == q4fb_cols_put) {
        float v = a.a[(int64_t) r * (a.lda > 0 ? a.lda : E) + i];
        if (a.kern != 0) {
            v = q4_bf16_lo(q4_pack_bf16x2_fast(v, 0.0f));
        }
        a.y[(int64_t) r * a.ldy + a.k0 + i] = v;
    } else if (OP == q4fb_kv_stage) {  // r: page pool0 + r; i: a word of the layer's region
        const int32_t    slot = a.step != nullptr ? a.step->slot : a.slot;
        const int32_t    k    = a.pool0 + r;
        const int32_t    p    = a.kv.page_tab[(int64_t) slot * a.kv.max_pages + k];
        const uint32_t * src  = reinterpret_cast<const uint32_t *>(q4a_page_base(a.kv, p) + a.kv.k_off);
        reinterpret_cast<uint32_t *>(a.y)[(int64_t) k * E + i] = src[i];
    } else if (OP == q4fb_rows_scatter) {
        a.y[(int64_t) a.idx[r] * E + i] = a.a[(int64_t) r * E + i];
    } else if (OP == q4fb_moe_combine) {
        const int64_t s0 = (int64_t) r * a.k0;
        float         o  = 0.0f;
        if (a.kern != 0) {
            for (int64_t j = 0; j < a.k_il; ++j) {
                const float wj = a.w[s0 + j];
                if (wj != 0.0f) {
                    o = o + a.a[(s0 + j) * E + i] * wj;
                }
            }
            if (a.d != nullptr) {
                o = o + a.d[(int64_t) r * E + i];
            }
        } else {
            o = a.a[s0 * E + i] * a.w[s0];
            for (int64_t j = 1; j < a.k_il; ++j) {
                o = o + a.a[(s0 + j) * E + i] * a.w[s0 + j];
            }
        }
        if (a.b != nullptr) {
            o = o + a.b[(int64_t) r * E + i] * a.c[r];
        }
        a.y[(int64_t) r * E + i] = o;
    } else if (OP == q4fb_ple_gated) {
        a.y[(int64_t) r * E + i] = a.a[(r / hc) * E + i] * a.b[r];
    } else if (OP == q4fb_kv_write) {  // i: kv head * hd + dim; r: input
        const int32_t  n0   = a.step != nullptr ? a.step->n0 : a.n0;
        const int32_t  slot = a.step != nullptr ? a.step->slot : a.slot;
        const int32_t  hd = a.kv.hd, h = i / hd, c = n0 + r;
        const uint64_t rb = q4fb_rb(a.kv.kv_type, hd);
        uint8_t *      pg = q4fb_page(a.kv, slot, c);
        const uint64_t at = (uint64_t) ((c % a.kv.page_cells) * a.kv.nkv + h) * rb;
        q4fb_st(pg + a.kv.k_off + at, a.kv.kv_type, i % hd, a.a + (int64_t) r * a.n + (int64_t) h * hd);
        q4fb_st(pg + a.kv.v_off + at, a.kv.kv_type, i % hd, a.b + (int64_t) r * a.n + (int64_t) h * hd);
    } else if (OP == q4fb_qsa_keep) {  // the raw keys of the cells after the last complete pool, rounded; and of every
                                       // cell of the step into the whole-cell rows (the state as bytes)
        const int32_t  n0      = a.step != nullptr ? a.step->n0 : a.n0;
        const int32_t  slot    = a.step != nullptr ? a.step->slot : a.slot;
        const int32_t  n_pools = a.step != nullptr ? a.step->n_pools : a.n_pools;
        const int32_t  c       = n0 + r;
        const uint64_t rb      = q4fb_rb(a.kv.kv_type, a.n);
        if (c >= n_pools * a.kp) {
            uint8_t * row = q4a_state_at(a.st, slot) + (uint64_t) (c % a.kp) * rb;
            q4fb_st(row, a.kv.kv_type, i, a.a + (int64_t) r * a.n);
        }
        if (a.snap_base != nullptr && a.snap_stride == 0u) {
            const int32_t T_s    = a.step != nullptr ? a.step->T : a.T;
            const int32_t end_s  = n0 + T_s - 1;
            const int32_t base_s = (end_s / a.kp) * a.kp;
            if (c >= base_s && c < end_s) {
                uint8_t * srow = a.snap_base + a.st.off + (uint64_t) (c % a.kp) * rb;
                q4fb_st(srow, a.kv.kv_type, i, a.a + (int64_t) r * a.n);
            }
        }
        if (a.ka.base != nullptr) {
            uint8_t * row = q4a_state_at(a.ka, slot) + (uint64_t) c * rb;
            q4fb_st(row, a.kv.kv_type, i, a.a + (int64_t) r * a.n);
        }
    } else if (OP == q4fb_qsa_score) {  // i: pool, r: input
        const int32_t n0      = a.step != nullptr ? a.step->n0 : a.n0;
        const int32_t slot    = a.step != nullptr ? a.step->slot : a.slot;
        const int32_t n_pools = a.step != nullptr ? a.step->n_pools : a.n_pools;
        const int32_t rank    = n0 + r;
        const int32_t vis     = (rank + 1) / a.kp < n_pools ? (rank + 1) / a.kp : n_pools;
        float         s       = q4_neg_inf();
        if (i < vis) {
            const int32_t   idim = a.kv.hd, ppp = a.kv.page_cells / a.kp;
            const uint8_t * kp   = q4fb_page(a.kv, slot, i * a.kp) + a.kv.kp_off +
                                 (uint64_t) (i % ppp) * q4fb_rb(a.kv.kv_type, idim);
            s = 0.0f;
            for (int32_t h = 0; h < a.n; ++h) {
                const float qk = q4fb_dot_kv(a.a + ((int64_t) r * a.n + h) * idim, kp, a.kv.kv_type, idim);
                s              = s + (qk > 0.0f ? qk : 0.0f) * a.alpha;
            }
            s = s + 0.0f;
        }
        a.y[(int64_t) r * a.ldy + i] = s;
    }
}

template <int OP> __global__ void Q4_LAUNCH_BOUNDS(q4fb_nt) q4fb_elem_entry(const q4a_fb a) {
    q4fb_elementwise<OP>(q4_item(), a);
}

template <int OP> __global__ void Q4_LAUNCH_BOUNDS(q4fb_nt) q4fb_elem_ext_entry(const q4a_fb a) {
    q4fb_elementwise_ext<OP>(q4_item(), a);
}

// one thread per row (ple_gate) or per channel (ple_conv)
template <int OP> __global__ void Q4_LAUNCH_BOUNDS(q4fb_nt) q4fb_row_entry(const q4a_fb a) {
    const q4_item it = q4_item();
    const int     r = it.bx() * it.nt() + it.tid();
    if (OP == q4fb_ple_gate) {
        if (r >= a.T * a.hc) {
            return;
        }
        float sum = 0.0f;  // (the reference sums in FP64; FP32 here: no FP64 on every device)
        for (int64_t i = 0; i < a.n; ++i) {
            sum = sum + a.a[(int64_t) r * a.n + i] * a.b[(int64_t) r * a.n + i];
        }
        float s = (float) sum;
        s       = s * a.alpha;
        const float m   = q4_fabsf(s) > 1e-6f ? q4_fabsf(s) : 1e-6f;
        const float mag = q4_sqrtf(m);
        const float sg  = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
        a.y[r]          = q4x_sigmoid(sg * mag);
    } else if (OP == q4fb_steer) {  // row r of y: q4_steer.h steer_row, the same arithmetic in the same order
        if (r >= a.T) {
            return;
        }
        float *       row = a.y + (int64_t) r * a.n;
        const float * dir = a.w;
        if (a.kern != 0) {
            for (int64_t j = 0; j < a.n; ++j) {
                row[j] = row[j] + a.alpha * dir[j];
            }
            return;
        }
        float d = 0.0f;
        for (int64_t j = 0; j < a.n; ++j) {
            d = d + row[j] * dir[j];
        }
        const float k = a.alpha * d;
        for (int64_t j = 0; j < a.n; ++j) {
            row[j] = row[j] - k * dir[j];
        }
    } else {  // q4fb_ple_conv: channel r of [history | the step's inputs], dilated by dil
        if (r >= a.n) {
            return;
        }
        const int64_t D = a.n, H = a.hist;
        const int32_t slot = a.step != nullptr ? a.step->slot : a.slot;
        float *       hist = reinterpret_cast<float *>(q4a_state_at(a.st, slot)) + (int64_t) r * H;
        const float * w    = a.w + (int64_t) r * a.kern;
        for (int64_t t = 0; t < a.T; ++t) {
            float sum = 0.0f;
            for (int64_t k = 0; k < a.kern; ++k) {
                const int64_t j = t + k * a.dil;
                const float   v = j < H ? hist[j] : a.a[(j - H) * D + r];
                sum             = sum + w[k] * v;
            }
            float * y = a.y + t * D + r;
            *y        = *y + (a.c[t * D + r] + q4x_silu(sum));
        }
        if (a.snap_base != nullptr && a.T > 1) {
            if (a.snap_bf16 != 0u) {
                for (int64_t ts = 1; ts < a.T; ++ts) {
                    uint16_t * sh = reinterpret_cast<uint16_t *>(a.snap_base + (uint64_t) (ts - 1) * a.snap_stride) +
                                    (int64_t) r * H;
                    for (int64_t j = 0; j < H; ++j) {
                        const int64_t s = ts + j;
                        sh[j]           = q4_f32_to_bf16(s < H ? hist[s] : a.a[(s - H) * D + r]);
                    }
                }
            } else {
                for (int64_t ts = 1; ts < a.T; ++ts) {
                    float * sh = reinterpret_cast<float *>(a.snap_base + (uint64_t) (ts - 1) * a.snap_stride) +
                                 (int64_t) r * H;
                    for (int64_t j = 0; j < H; ++j) {
                        const int64_t s = ts + j;
                        sh[j]           = s < H ? hist[s] : a.a[(s - H) * D + r];
                    }
                }
            }
        }
        for (int64_t j = 0; j < H; ++j) {
            const int64_t s = a.T + j;
            hist[j]         = s < H ? hist[s] : a.a[(s - H) * D + r];
        }
    }
}

// the pools pool0 .. n_pools-1 (one work-group each, idim <= 256): mean of the rounded raw keys, RMSNorm, weight,
// rotation at the pool's first cell, rounded into the page
__global__ void Q4_LAUNCH_BOUNDS(q4fb_nt) q4fb_pool_entry(const q4a_fb a) {
    const q4_item it = q4_item();
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    float *        x       = reinterpret_cast<float *>(lds);  // [idim + 1]
    const int32_t  n0      = a.step != nullptr ? a.step->n0 : a.n0;
    const int32_t  slot    = a.step != nullptr ? a.step->slot : a.slot;
    const int32_t  n_pools = a.step != nullptr ? a.step->n_pools : a.n_pools;
    const int32_t  pool0   = a.step != nullptr ? a.step->pool0 : a.pool0;
    if (it.bx() >= n_pools - pool0) {
        return;
    }
    const int32_t  i = it.tid(), n = a.n, p = pool0 + it.bx();
    const uint32_t ty = a.kv.kv_type;
    const uint64_t rb = q4fb_rb(ty, n);
    if (i < n) {
        float acc = 0.0f;
        for (int32_t m = 0; m < a.kp; ++m) {
            const int32_t c = p * a.kp + m;
            const float   v = c < n0 ? q4fb_ld(q4a_state_at(a.st, slot) + (uint64_t) (c % a.kp) * rb, ty, i)
                                     : q4fb_round(ty, a.a + (int64_t) (c - n0) * n, i);
            acc = m == 0 ? v : acc + v;
        }
        x[i] = acc * (1.0f / (float) a.kp);
    }
    q4_sync(it);
    if (i == 0) {
        float sum = 0.0f;
        for (int32_t k = 0; k < n; ++k) {
            sum = sum + x[k] * x[k];
        }
        const float mean = sum / (float) n;
        x[n]             = 1.0f / q4_sqrtf(mean + a.eps);
    }
    q4_sync(it);
    float y = 0.0f;
    if (i < n) {
        y = x[i] * x[n];
        y = y * a.w[i];
    }
    q4_sync(it);
    if (i < n) {
        x[i] = y;
    }
    q4_sync(it);
    float o = 0.0f;
    if (i < n) {
        const float * rope = a.rope + (int64_t) it.bx() * a.n_rot;
        const int32_t half = a.n_rot / 2;
        o                  = x[i];
        if (i < half) {
            o = x[i] * rope[2 * i] - x[i + half] * rope[2 * i + 1];
        } else if (i < a.n_rot) {
            const int32_t j = i - half;
            o               = x[j] * rope[2 * j + 1] + x[i] * rope[2 * j];
        }
    }
    q4_sync(it);
    if (i < n) {
        x[i] = o;  // the whole row in group memory: a Q8_0 block's scale needs its 32 values
    }
    q4_sync(it);
    if (i < n) {
        const int32_t ppp = a.kv.page_cells / a.kp;
        uint8_t *     row = q4fb_page(a.kv, slot, p * a.kp) + a.kv.kp_off + (uint64_t) (p % ppp) * rb;
        q4fb_st(row, ty, i, x);
    }
}

// attention of one (input, head) over its kept cells: tiles of NT cells, an online softmax, times sigmoid(gate)
__global__ void Q4_LAUNCH_BOUNDS(q4fb_ant) q4fb_attn_entry(const q4a_fb a) {
    constexpr int NT = q4fb_ant;
    const q4_item it = q4_item();
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const int32_t  hd = a.kv.hd;
    float *        qs  = reinterpret_cast<float *>(lds);          // [hd]
    float *        ps  = qs + hd;                                 // [NT]
    int32_t *      cs  = reinterpret_cast<int32_t *>(ps + NT);    // [NT]
    float *        red = reinterpret_cast<float *>(cs + NT);      // [NT / 16]
    const int32_t  r = it.bx(), t = r / a.nh, h = r % a.nh, kvh = h / (a.nh / a.nkv), tid = it.tid();
    const int32_t  n0   = a.step != nullptr ? a.step->n0 : a.n0;
    const int32_t  slot = a.step != nullptr ? a.step->slot : a.slot;
    const int32_t  rank = n0 + t;
    const uint32_t ty   = a.kv.kv_type;
    const uint64_t rb   = q4fb_rb(ty, hd);
    for (int32_t k = tid; k < hd; k += NT) {
        qs[k] = a.a[(int64_t) r * a.lda + k];
    }
    int32_t cnt = 0, n_keep = rank + 1;
    const int32_t * pk = a.idx != nullptr ? a.idx + (int64_t) t * a.n_top : nullptr;
    if (pk != nullptr) {
        while (cnt < a.n_top && pk[cnt] >= 0) {
            ++cnt;
        }
        n_keep = cnt * a.kp + (rank + 1) % a.kp;
    }
    q4_sync(it);
    float m = q4_neg_inf(), l = 0.0f, acc[q4fb_dpt] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t j0 = 0; j0 < n_keep; j0 += NT) {
        const int32_t j = j0 + tid;
        float         s = q4_neg_inf();
        int32_t       c = -1;
        if (j < n_keep) {
            if (pk == nullptr) {
                c = j;
            } else if (j < cnt * a.kp) {
                c = pk[j / a.kp] * a.kp + j % a.kp;
            } else {
                c = rank - ((rank + 1) % a.kp) + 1 + (j - cnt * a.kp);
            }
            const uint8_t * kr = q4fb_page(a.kv, slot, c) + a.kv.k_off +
                                 (uint64_t) ((c % a.kv.page_cells) * a.kv.nkv + kvh) * rb;
            s = q4fb_dot_kv(qs, kr, ty, hd) * a.alpha;
        }
        const float tmax = q4_block_max<NT>(it, s, red);
        const float mn   = m > tmax ? m : tmax;
        const float corr = m == q4_neg_inf() ? 0.0f : q4x_expf(m - mn);
        const float p    = j < n_keep ? q4x_expf(s - mn) : 0.0f;
        ps[tid]          = p;
        cs[tid]          = c;
        const float tsum = q4_block_sum16<NT>(it, p, red);
        l                = l * corr + tsum;
        const int32_t nj = n_keep - j0 < NT ? n_keep - j0 : NT;
        for (int k = 0; k < q4fb_dpt; ++k) {
            const int32_t dd = tid + k * NT;
            if (dd < hd) {
                float v = acc[k] * corr;
                for (int32_t jj = 0; jj < nj; ++jj) {
                    const int32_t   cc = cs[jj];
                    const uint8_t * vr = q4fb_page(a.kv, slot, cc) + a.kv.v_off +
                                         (uint64_t) ((cc % a.kv.page_cells) * a.kv.nkv + kvh) * rb;
                    v = v + ps[jj] * q4fb_ld(vr, ty, dd);
                }
                acc[k] = v;
            }
        }
        m = mn;
        q4_sync(it);
    }
    for (int k = 0; k < q4fb_dpt; ++k) {
        const int32_t dd = tid + k * NT;
        if (dd < hd) {
            const float o = l > 0.0f ? acc[k] / l : 0.0f;
            a.y[(int64_t) r * a.ldy + dd] = o * q4x_sigmoid(a.b[(int64_t) r * a.ldb + dd]);
        }
    }
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_qsa_score_fast_entry(const q4a_fb a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_score_fast<256>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_qsa_score_tc_entry(const q4a_fb a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_score_tc<128>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(512) q4fb_qsa_topk_fast_entry(const q4a_fb a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_topk_fast<512>(q4_item(), lds, a);
}

template <int DPT> __global__ void Q4_LAUNCH_BOUNDS(256) q4fb_attn_split_fast_entry(const q4a_attn_fast fa) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_split_fast<256, DPT>(q4_item(), lds, fa);
}

__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_attn_tc_entry(const q4a_attn_fast fa) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_tc<128>(q4_item(), lds, fa);
}

__global__ void Q4_LAUNCH_BOUNDS(256, 2) q4fb_attn_tc_bq4_entry(const q4a_attn_fast fa) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_tc_bq4<256>(q4_item(), lds, fa);
}

__global__ void Q4_LAUNCH_BOUNDS(512, 1) q4fb_attn_tc_bq16_entry(const q4a_attn_fast fa) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_tc_bq16<512>(q4_item(), lds, fa);
}

__global__ void Q4_LAUNCH_BOUNDS(128, 2) q4fb_attn_tc_fa2_entry(const q4a_attn_fast fa) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_tc_fa2<128>(q4_item(), lds, fa);
}

__global__ void Q4_LAUNCH_BOUNDS(128, 2) q4fb_attn_tc_fa2_qsa_entry(const q4a_attn_fast fa) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_tc_fa2_qsa<128>(q4_item(), lds, fa);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_attn_merge_fast_entry(const q4a_attn_fast fa) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_merge_fast<256>(q4_item(), lds, fa);
}

template <int NT, int RPB, uint32_t TYPE, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4fb_gemv_dense_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemv_dense_fast<NT, RPB, TYPE, TC>(q4_item(), lds, a);
}

template <int NT, int RPB, uint32_t TYPE, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4fb_gemv_dense_multi_entry(const q4a_mm_multi m) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemv_dense_multi_fast<NT, RPB, TYPE, TC>(q4_item(), lds, m);
}

template <uint32_t TYPE, int BM = 64, bool X_BF16 = false>
__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_gemm_bf16_tc_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_bf16_tc<128, TYPE, BM, X_BF16>(q4_item(), lds, a);
}

template <uint32_t TYPE, bool X_BF16 = false>
__global__ void Q4_LAUNCH_BOUNDS(256, 2) q4fb_gemm_bf16_tc256_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_bf16_tc256<256, TYPE, X_BF16>(q4_item(), lds, a);
}

template <int NT, int RPB, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4fb_gemv_i8g128_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemv_i8g128_fast<NT, RPB, TC>(q4_item(), lds, a);
}

template <int NT, int RPB, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4fb_gemv_i8g128_multi_entry(const q4a_mm_multi m) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemv_i8g128_multi_fast<NT, RPB, TC>(q4_item(), lds, m);
}

template <int NT, int RPB, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4fb_gemv_i8g128_dp4a_entry(const q4a_mm a, const uint8_t * xq, uint64_t xq_rb) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemv_i8g128_dp4a_fast<NT, RPB, TC>(q4_item(), lds, a, xq, xq_rb);
}

template <int NT, int RPB, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4fb_gemv_i8g128_dp4a_multi_entry(const q4a_mm_multi m, const uint8_t * xq,
                                                                       uint64_t xq_rb) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemv_i8g128_dp4a_multi_fast<NT, RPB, TC>(q4_item(), lds, m, xq, xq_rb);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_hc_up_mix_mv_i8g128_entry(const q4a_hc_up_mix a) {
    q4k_hc_up_mix_mv_i8g128<128, TC>(q4_item(), a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_hc_up_mix_mv_i8g128_dp4a_entry(const q4a_hc_up_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_mv_i8g128_dp4a<128, TC>(q4_item(), lds, a);
}

template <int MAX_R>
__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_gemm_i8g128_small_n_entry(const q4a_mm a) {
    q4k_gemm_i8g128_small_n<128, MAX_R>(q4_item(), a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_down_sh_swiglu_dp4a_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_down_sh_swiglu_dp4a<128, TC>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_bf16_to_f32_entry(float * dst, const uint16_t * src, uint64_t n) {
    q4k_bf16_to_f32<256>(q4_item(), dst, src, n);
}

template <bool X_BF16 = false>
__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_quant_x_i8g128_entry(const float * x, int32_t ldx, int32_t T, int32_t n_in,
                                                                uint8_t * xq, uint64_t xq_rb, const int32_t * cols) {
    q4k_quant_x_i8g128<256, X_BF16>(q4_item(), x, ldx, T, n_in, xq, xq_rb, cols);
}

__global__ void Q4_LAUNCH_BOUNDS(256, 2) q4fb_gemm_i8g128_imma256_entry(const q4a_mm a, const uint8_t * xq,
                                                                         uint64_t xq_rb) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_i8g128_imma256<256>(q4_item(), lds, a, xq, xq_rb);
}

__global__ void Q4_LAUNCH_BOUNDS(128, 4) q4fb_gemm_i8g128_imma_narrow_entry(const q4a_mm a, const uint8_t * xq,
                                                                            uint64_t xq_rb) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_i8g128_imma_narrow<128>(q4_item(), lds, a, xq, xq_rb);
}

__global__ void Q4_LAUNCH_BOUNDS(256, 2) q4fb_gemm_i8g128_imma128x64_entry(const q4a_mm a, const uint8_t * xq,
                                                                             uint64_t xq_rb) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_i8g128_imma128x64<256>(q4_item(), lds, a, xq, xq_rb);
}

__global__ void Q4_LAUNCH_BOUNDS(128, 4) q4fb_gemm_i8g128_imma128x32_entry(const q4a_mm a, const uint8_t * xq,
                                                                           uint64_t xq_rb) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_i8g128_imma128x32<128>(q4_item(), lds, a, xq, xq_rb);
}

__global__ void Q4_LAUNCH_BOUNDS(128, 4) q4fb_gemm_i8g128_imma64x64_entry(const q4a_mm a, const uint8_t * xq,
                                                                          uint64_t xq_rb) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_i8g128_imma64x64<128>(q4_item(), lds, a, xq, xq_rb);
}

template <int X_MODE = 0>
__global__ void Q4_LAUNCH_BOUNDS(256, 2) q4fb_hc_up_mix_i8g128_imma256_entry(const q4a_hc_up_mix a,
                                                                              const uint8_t * lo_q, uint64_t lo_rb) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_i8g128_imma256<256, X_MODE>(q4_item(), lds, a, lo_q, lo_rb);
}

template <int X_MODE = 2>
__global__ void Q4_LAUNCH_BOUNDS(256, 3) q4fb_hc_up_mix_i8g128_n256_entry(const q4a_hc_up_mix a,
                                                                           const uint8_t * lo_q, uint64_t lo_rb) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_i8g128_imma256_n256<256, X_MODE>(q4_item(), lds, a, lo_q, lo_rb);
}

template <uint32_t TYPE = q4::T_BF16>
__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_gemm_bf16_pair_tc_entry(const q4a_mm a0, const q4a_mm a1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemm_bf16_pair_tc<128, TYPE>(q4_item(), lds, a0, a1);
}

template <uint32_t TYPE, int MAX_R, bool X_BF16 = false>
__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_gemm_small_n_entry(const q4a_mm a) {
    q4k_gemm_dense_small_n<128, TYPE, MAX_R, X_BF16>(q4_item(), a);
}

template <uint32_t TYPE, int TC>
__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_hc_up_mix_mv_entry(const q4a_hc_up_mix a) {
    q4k_hc_up_mix_mv<128, TYPE, TC>(q4_item(), a);
}

template <bool X_BF16>
__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_hc_up_mix_tc_entry(const q4a_hc_up_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_tc<128, X_BF16>(q4_item(), lds, a);
}

template <bool X_BF16>
__global__ void Q4_LAUNCH_BOUNDS(256, 2) q4fb_hc_up_mix_tc256_entry(const q4a_hc_up_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_tc256<256, X_BF16>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_hc_mix_fast_entry(const float * xn, const float * gate, float * y, float alpha, int32_t E, int32_t hc) {
    q4k_hc_mix_fast<256>(q4_item(), xn, gate, y, alpha, E, hc);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_hc_combine_fast_entry(const float * blk, const float * inj, float * res, int32_t E, int32_t hc) {
    q4k_hc_combine_fast<256>(q4_item(), blk, inj, res, E, hc);
}

template <int OUT_MODE = 0, bool INJ_I8 = false, int RES_MODE = 0>
__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_hc_combine_norm_bf16_entry(const float * blk, const float * inj, float * res, const q4a_norm na, int32_t hc, const uint8_t * next_inj_w, uint64_t next_inj_rb, float * next_inj_out, float next_inj_alpha) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_combine_norm_bf16<256, OUT_MODE, INJ_I8, RES_MODE>(q4_item(), lds, blk, inj, res, na, hc, next_inj_w, next_inj_rb, next_inj_out, next_inj_alpha);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_hc_combine_norm_i8_4s_entry(const float * blk, const float * inj, float * res, const q4a_norm na) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_combine_norm_i8_4s<256>(q4_item(), lds, blk, inj, res, na);
}

template <bool BF16_IO = false>
__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_gdn_conv_prep_fast_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_conv_prep_fast<128, BF16_IO>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_gdn_conv_prep_dec_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_conv_prep_dec<128>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(512, 1) q4fb_gdn_scan_out_dec_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_scan_out_dec<512>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(128, 6) q4fb_gdn_scan_out_dec_split_entry(const q4a_gdn a, float * tmp) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_scan_out_dec_split<128>(q4_item(), lds, a, tmp);
}

template <bool BF16_X = false>
__global__ void Q4_LAUNCH_BOUNDS(128, 3) q4fb_gdn_wy_mat_tc_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_mat_tc<128, BF16_X>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256, 1) q4fb_gdn_wy_state_tc_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_state_tc<256>(q4_item(), lds, a);
}

template <bool SNAP_TAIL = false, bool BF16_X = false>
__global__ void Q4_LAUNCH_BOUNDS(128, 3) q4fb_gdn_wy_state_tc_split_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_state_tc_split<128, SNAP_TAIL, BF16_X>(q4_item(), lds, a);
}

template <bool BF16_IO = false>
__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_gdn_out_fast_entry(const q4a_gdn a) {
    q4k_gdn_out_fast<256, BF16_IO>(q4_item(), a);
}

// Fast vectorized G10 PLE gate + grouped RMSNorm (n_embd % 4 == 0, n_embd <= 2048):
// 1 CTA (256 threads) per (t, s) row; keeps gated = value * gate in registers so a.gated is never re-read.
__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_ple_gate_g10_fast_entry(const q4a_ple a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it  = q4_item();
    const int     row = it.bx();
    const int     T   = a.seq.step->T;
    if (row >= a.hc * T) {
        return;
    }
    const int     tid = it.tid();
    const int     n4  = a.n_embd >> 2;
    const int     s   = row % a.hc;
    const float * kn  = a.keyn + (int64_t) row * a.n_embd;
    const float * qy  = a.query + (int64_t) row * a.n_embd;
    const float * vl  = a.value + (int64_t) (row / a.hc) * a.n_embd;
    float *       gd  = a.gated + (int64_t) row * a.n_embd;
    float *       nm  = a.normalized + (int64_t) row * a.n_embd;
    const float * nw  = a.norm_w + (int64_t) s * a.n_embd;

    q4_f4 v0{ 0.0f, 0.0f, 0.0f, 0.0f }, v1{ 0.0f, 0.0f, 0.0f, 0.0f };
    float dot = 0.0f;
    if (tid < n4) {
        const q4_f4 k0 = q4_ld_f4(kn + 4 * tid);
        const q4_f4 q0 = q4_ld_f4(qy + 4 * tid);
        v0             = q4_ld_f4(vl + 4 * tid);
        dot            = q4_fma(k0.x, q0.x, q4_fma(k0.y, q0.y, q4_fma(k0.z, q0.z, k0.w * q0.w)));
    }
    if (tid + 256 < n4) {
        const int   j  = tid + 256;
        const q4_f4 k1 = q4_ld_f4(kn + 4 * j);
        const q4_f4 q1 = q4_ld_f4(qy + 4 * j);
        v1             = q4_ld_f4(vl + 4 * j);
        dot            = q4_fma(k1.x, q1.x, q4_fma(k1.y, q1.y, q4_fma(k1.z, q1.z, q4_fma(k1.w, q1.w, dot))));
    }
    float * sm  = reinterpret_cast<float *>(lds);
    float   tot = q4_block_sum16<256>(it, dot, sm);
    const float sc   = tot * q4_rsqrtf_fast((float) a.n_embd);
    const float mag  = q4_sqrtf(q4_max(q4_fabsf(sc), 1e-6f));
    const float sgn  = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    const float gate = q4_sigmoid_fast(sgn * mag);
    if (tid == 0) {
        a.gate[row] = gate;
    }
    float ss = 0.0f;
    if (tid < n4) {
        v0.x *= gate; v0.y *= gate; v0.z *= gate; v0.w *= gate;
        q4_st_f4(gd + 4 * tid, v0);
        ss = q4_fma(v0.x, v0.x, q4_fma(v0.y, v0.y, q4_fma(v0.z, v0.z, v0.w * v0.w)));
    }
    if (tid + 256 < n4) {
        v1.x *= gate; v1.y *= gate; v1.z *= gate; v1.w *= gate;
        q4_st_f4(gd + 4 * (tid + 256), v1);
        ss = q4_fma(v1.x, v1.x, q4_fma(v1.y, v1.y, q4_fma(v1.z, v1.z, q4_fma(v1.w, v1.w, ss))));
    }
    const float sst = q4_block_sum16<256>(it, ss, sm);
    const float rsc = q4_rsqrtf_fast(sst / (float) a.n_embd + a.eps);
    if (tid < n4) {
        const q4_f4 w0 = q4_ld_f4(nw + 4 * tid);
        q4_st_f4(nm + 4 * tid, q4_f4{ (v0.x * rsc) * w0.x, (v0.y * rsc) * w0.y, (v0.z * rsc) * w0.z, (v0.w * rsc) * w0.w });
    }
    if (tid + 256 < n4) {
        const int   j  = tid + 256;
        const q4_f4 w1 = q4_ld_f4(nw + 4 * j);
        q4_st_f4(nm + 4 * j, q4_f4{ (v1.x * rsc) * w1.x, (v1.y * rsc) * w1.y, (v1.z * rsc) * w1.z, (v1.w * rsc) * w1.w });
    }
}

// Fast 2D parallel vectorized PLE conv + residual add over both channels (float4) and tokens (8 tokens/CTA).
__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_ple_conv_g10_fast_entry(const q4a_ple a) {
    const q4_item it = q4_item();
    const int32_t T  = a.seq.step->T;
    const int32_t d  = a.hc * a.n_embd;
    const int32_t c  = (it.bx() * 256 + it.tid()) * 4;
    const int32_t t0 = it.by() * 8;
    if (c >= d || t0 >= T) {
        return;
    }
    const int32_t t1 = (t0 + 8 < T) ? (t0 + 8) : T;
    const float * h  = reinterpret_cast<const float *>(q4a_state_at(a.st, a.seq.step->slot));
    const int32_t K  = a.kern;
    const int32_t H  = a.hist;
    const int32_t NG = a.ngram;
    for (int32_t t = t0; t < t1; ++t) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            const int32_t p = t + k * NG;
            q4_f4         v;
            if (p >= H) {
                v = q4_ld_f4(a.normalized + (int64_t) (p - H) * d + c);
            } else {
                v.x = h[(int64_t) (c + 0) * H + p];
                v.y = h[(int64_t) (c + 1) * H + p];
                v.z = h[(int64_t) (c + 2) * H + p];
                v.w = h[(int64_t) (c + 3) * H + p];
            }
            s0 = q4_fma(a.conv_w[(int64_t) (c + 0) * K + k], v.x, s0);
            s1 = q4_fma(a.conv_w[(int64_t) (c + 1) * K + k], v.y, s1);
            s2 = q4_fma(a.conv_w[(int64_t) (c + 2) * K + k], v.z, s2);
            s3 = q4_fma(a.conv_w[(int64_t) (c + 3) * K + k], v.w, s3);
        }
        const q4_f4 cv{ s0 * q4_sigmoid_fast(s0), s1 * q4_sigmoid_fast(s1), s2 * q4_sigmoid_fast(s2),
                        s3 * q4_sigmoid_fast(s3) };
        const int64_t o   = (int64_t) t * d + c;
        const q4_f4   gdv = q4_ld_f4(a.gated + o);
        const q4_f4   rsv = q4_ld_f4(a.res + o);
        q4_st_f4(a.conv + o, cv);
        q4_st_f4(a.res + o, q4_f4{ rsv.x + gdv.x + cv.x, rsv.y + gdv.y + cv.y, rsv.z + gdv.z + cv.z, rsv.w + gdv.w + cv.w });
    }
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_ple_hist_g10_fast_entry(const q4a_ple a) {
    const q4_item it = q4_item();
    const int32_t T  = a.seq.step->T;
    const int32_t d  = a.hc * a.n_embd;
    const int32_t c  = it.bx() * 256 + it.tid();
    if (c >= d || T <= 0) {
        return;
    }
    float * h = reinterpret_cast<float *>(q4a_state_at(a.st, a.seq.step->slot)) + (int64_t) c * a.hist;
    if (a.snap_tail != nullptr && T >= 2) {
        float * hs = reinterpret_cast<float *>(a.snap_tail + a.st.off) + (int64_t) c * a.hist;
        for (int32_t j = 0; j < a.hist; ++j) {
            const int32_t p = (T - 1) + j;
            hs[j]           = p < a.hist ? h[p] : a.normalized[(int64_t) (p - a.hist) * d + c];
        }
    }
    for (int32_t j = 0; j < a.hist; ++j) {
        const int32_t p = T + j;
        h[j]            = p < a.hist ? h[p] : a.normalized[(int64_t) (p - a.hist) * d + c];
    }
}

__global__ void Q4_LAUNCH_BOUNDS(256)
    q4fb_mtp_add_e_entry(float * res, const float * e_proj, int32_t T, int32_t hc, int32_t E) {
    const q4_item it = q4_item();
    const int32_t c4 = it.bx() * 256 + it.tid();
    const int32_t e4 = E >> 2;
    if (c4 >= e4) {
        return;
    }
    const int32_t rows = T * hc;
    for (int32_t r = it.by(); r < rows; r += it.nby()) {
        const int32_t t = r / hc;
        const q4_f4   a = q4_ld_f4(res + (int64_t) r * E + (int64_t) c4 * 4);
        const q4_f4   b = q4_ld_f4(e_proj + (int64_t) t * E + (int64_t) c4 * 4);
        q4_st_f4(res + (int64_t) r * E + (int64_t) c4 * 4, q4_f4{ a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w });
    }
}

template <int NT, int RPB, bool OUT_BF16 = false>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4fb_norm_fast_entry(const q4a_norm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_norm_fast<NT, RPB, OUT_BF16>(q4_item(), lds, a);
}

unsigned q4fb_cdiv(int64_t n, int64_t d) {
    return (unsigned) ((n + d - 1) / d);
}

template <int NT, int RPB, uint32_t TYPE>
void q4fb_gemv_dense_rpb(q4g_stream_t s, const q4a_mm & a) {
    void (*k)(const q4a_mm) = nullptr;
    int tc                  = 1;
    if (a.T <= 1) {
        tc = 1;
        k  = &q4fb_gemv_dense_entry<NT, RPB, TYPE, 1>;
    } else if (a.T == 2) {
        tc = 2;
        k  = &q4fb_gemv_dense_entry<NT, RPB, TYPE, 2>;
    } else if (a.T == 3) {
        tc = 3;
        k  = &q4fb_gemv_dense_entry<NT, RPB, TYPE, 3>;
    } else if (a.T == 4) {
        tc = 4;
        k  = &q4fb_gemv_dense_entry<NT, RPB, TYPE, 4>;
    } else {
        tc = 8;
        k  = &q4fb_gemv_dense_entry<NT, RPB, TYPE, 8>;
    }
    const size_t lb = (size_t) RPB * (size_t) tc * (size_t) (NT / 16) * sizeof(float);
    Q4_LAUNCH(k, dim3(q4fb_cdiv(a.w.n_out, RPB)), dim3((unsigned) NT), lb, s, a);
}

template <uint32_t TYPE>
void q4fb_gemv_dense_t(q4g_stream_t s, const q4a_mm & a) {
    if (a.w.n_out <= 32 || (a.w.n_out <= 512 && a.w.n_in >= 4096)) {
        q4fb_gemv_dense_rpb<128, 1, TYPE>(s, a);
    } else if (a.w.n_out <= 256) {
        q4fb_gemv_dense_rpb<64, 2, TYPE>(s, a);
    } else if (a.w.n_in <= 512 && a.w.n_out >= 1024) {
        q4fb_gemv_dense_rpb<128, 8, TYPE>(s, a);
    } else {
        q4fb_gemv_dense_rpb<128, 4, TYPE>(s, a);
    }
}

template <int NT, int RPB, uint32_t TYPE>
void q4fb_gemv_dense_multi_rpb(q4g_stream_t s, q4a_mm_multi m) {
    void (*k)(const q4a_mm_multi) = nullptr;
    const int T                   = m.mm[0].T;
    int       tc                  = 1;
    if (T <= 1) {
        tc = 1;
        k  = &q4fb_gemv_dense_multi_entry<NT, RPB, TYPE, 1>;
    } else if (T == 2) {
        tc = 2;
        k  = &q4fb_gemv_dense_multi_entry<NT, RPB, TYPE, 2>;
    } else if (T == 3) {
        tc = 3;
        k  = &q4fb_gemv_dense_multi_entry<NT, RPB, TYPE, 3>;
    } else if (T == 4) {
        tc = 4;
        k  = &q4fb_gemv_dense_multi_entry<NT, RPB, TYPE, 4>;
    } else {
        tc = 8;
        k  = &q4fb_gemv_dense_multi_entry<NT, RPB, TYPE, 8>;
    }
    m.block0[0] = 0;
    for (int i = 0; i < m.n; ++i) {
        m.block0[i + 1] = m.block0[i] + (m.mm[i].w.n_out + RPB - 1) / RPB;
    }
    const size_t lb = (size_t) RPB * (size_t) tc * (size_t) (NT / 16) * sizeof(float);
    Q4_LAUNCH(k, dim3((unsigned) m.block0[m.n]), dim3((unsigned) NT), lb, s, m);
}

void q4fb_gemv_dense_multi(q4g_stream_t s, const q4a_mm * a, int n) {
    q4a_mm_multi m;
    m.n      = n;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (a[i].w.type != q4::T_I8G128) {
            q4a_check_mm(a[i], "gemv_dense_multi");
        }
        m.mm[i] = a[i];
        rows += a[i].w.n_out;
    }
    if (rows == 0) {
        return;
    }
    if (a[0].w.type == q4::T_I8G128) {
        auto launch_i8 = [&](auto rpb_tag, auto nt_tag) {
            constexpr int RPB = decltype(rpb_tag)::value;
            constexpr int NT  = decltype(nt_tag)::value;
            void (*k)(const q4a_mm_multi) = nullptr;
            const int T = m.mm[0].T;
            int tc = 1;
            if (T <= 1) { tc = 1; k = &q4fb_gemv_i8g128_multi_entry<NT, RPB, 1>; }
            else if (T == 2) { tc = 2; k = &q4fb_gemv_i8g128_multi_entry<NT, RPB, 2>; }
            else if (T == 3) { tc = 3; k = &q4fb_gemv_i8g128_multi_entry<NT, RPB, 3>; }
            else if (T == 4) { tc = 4; k = &q4fb_gemv_i8g128_multi_entry<NT, RPB, 4>; }
            else { tc = 8; k = &q4fb_gemv_i8g128_multi_entry<NT, RPB, 8>; }
            m.block0[0] = 0;
            for (int i = 0; i < m.n; ++i) {
                m.block0[i + 1] = m.block0[i] + (m.mm[i].w.n_out + RPB - 1) / RPB;
            }
            const size_t lb = (size_t) RPB * (size_t) tc * (size_t) (NT / 16) * sizeof(float);
            Q4_LAUNCH(k, dim3((unsigned) m.block0[m.n]), dim3((unsigned) NT), lb, s, m);
        };
        if (rows <= 512 && a[0].w.n_in >= 4096) {
            launch_i8(std::integral_constant<int, 1>{}, std::integral_constant<int, 128>{});
        } else if (rows <= 512) {
            launch_i8(std::integral_constant<int, 2>{}, std::integral_constant<int, 64>{});
        } else {
            launch_i8(std::integral_constant<int, 4>{}, std::integral_constant<int, 128>{});
        }
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    if (a[0].w.type == q4::T_BF16) {
        if (rows <= 128 || (rows <= 512 && a[0].w.n_in >= 4096)) {
            q4fb_gemv_dense_multi_rpb<128, 1, q4::T_BF16>(s, m);
        } else if (rows <= 512) {
            q4fb_gemv_dense_multi_rpb<64, 2, q4::T_BF16>(s, m);
        } else {
            q4fb_gemv_dense_multi_rpb<128, 4, q4::T_BF16>(s, m);
        }
    } else {
        if (rows <= 128 || (rows <= 512 && a[0].w.n_in >= 4096)) {
            q4fb_gemv_dense_multi_rpb<128, 1, q4::T_F32>(s, m);
        } else if (rows <= 512) {
            q4fb_gemv_dense_multi_rpb<64, 2, q4::T_F32>(s, m);
        } else {
            q4fb_gemv_dense_multi_rpb<128, 4, q4::T_F32>(s, m);
        }
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

const char * q4fb_name(int32_t op) {
    switch (op) {
        case q4fb_embed: return "embed";
        case q4fb_hc_mix: return "hc_mix";
        case q4fb_hc_combine: return "hc_combine";
        case q4fb_kv_write: return "kv_write";
        case q4fb_qsa_pool: return "qsa_pool";
        case q4fb_qsa_keep: return "qsa_keep";
        case q4fb_qsa_score: return "qsa_score";
        case q4fb_qsa_topk: return "qsa_topk";
        case q4fb_attn: return "attn";
        case q4fb_moe_gather: return "moe_gather";
        case q4fb_moe_combine: return "moe_combine";
        case q4fb_ple_gate: return "ple_gate";
        case q4fb_ple_gated: return "ple_gated";
        case q4fb_ple_conv: return "ple_conv";
        case q4fb_tap: return "tap";
        case q4fb_mtp_cat: return "mtp_cat";
        case q4fb_rows_gather: return "rows_gather";
        case q4fb_rows_scatter: return "rows_scatter";
        case q4fb_cols_put: return "cols_put";
        case q4fb_kv_stage: return "kv_stage";
        case q4fb_steer: return "steer";
        case q4fb_cell_pos: return "cell_pos";
        case q4fb_moe_x: return "moe_x";
        case q4fb_moe_comb: return "moe_comb";
        default: return "unknown";
    }
}

void q4fb_launch(q4g_stream_t s, const q4a_fb & a) {
    const dim3 nt((unsigned) q4fb_nt);
    void (*k)(const q4a_fb) = nullptr;
    const bool use_seq_fb =
        a.op == q4fb_cell_pos || a.op == q4fb_moe_x || a.op == q4fb_moe_comb ||
        (a.seq.step != nullptr && a.seq.T_cap > 0 &&
         (a.op == q4fb_embed || a.op == q4fb_tap || a.op == q4fb_mtp_cat));
    if (use_seq_fb) {
        if (a.seq.step == nullptr || a.seq.T_cap <= 0) {
            throw q4::error(std::string("GPU backend: the fallback kernel ") + q4fb_name(a.op) + " has no step record");
        }
        const int64_t Tc = a.seq.T_cap;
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
#undef Q4FB_ELEM
            default:
                throw q4::error("GPU backend: unknown fallback op " + std::to_string(a.op));
        }
    } else {
        if (a.T <= 0) {
            return;
        }
        switch (a.op) {
#define Q4FB_ELEM_EXT(OP, X, Y)                                                       \
    case OP:                                                                          \
        k = &q4fb_elem_ext_entry<OP>;                                                 \
        Q4_LAUNCH(k, dim3(q4fb_cdiv((X), q4fb_nt), (unsigned) (Y), 1u), nt, 0, s, a); \
        break;
            Q4FB_ELEM_EXT(q4fb_embed, a.n, (int64_t) a.T * a.hc)
            Q4FB_ELEM_EXT(q4fb_hc_mix, a.n, a.T)
            Q4FB_ELEM_EXT(q4fb_hc_combine, a.n, (int64_t) a.T * a.hc)
            Q4FB_ELEM_EXT(q4fb_tap, a.n, a.T)
            Q4FB_ELEM_EXT(q4fb_mtp_cat, (int64_t) 2 * a.n, (int64_t) a.T * a.hc)
            Q4FB_ELEM_EXT(q4fb_moe_gather, a.n, (int64_t) a.T * a.k0)
            Q4FB_ELEM_EXT(q4fb_rows_gather, a.n, a.T)
            Q4FB_ELEM_EXT(q4fb_rows_scatter, a.n, a.T)
            Q4FB_ELEM_EXT(q4fb_kv_stage, a.n, a.T)
            Q4FB_ELEM_EXT(q4fb_cols_put, a.n, a.T)
            Q4FB_ELEM_EXT(q4fb_moe_combine, a.n, a.T)
            Q4FB_ELEM_EXT(q4fb_ple_gated, a.n, (int64_t) a.T * a.hc)
            Q4FB_ELEM_EXT(q4fb_kv_write, (int64_t) a.kv.nkv * a.kv.hd, a.T)
            Q4FB_ELEM_EXT(q4fb_qsa_keep, a.n, a.T)
            Q4FB_ELEM_EXT(q4fb_qsa_score, a.ldy, a.T)
#undef Q4FB_ELEM_EXT
            case q4fb_steer:
                k = &q4fb_row_entry<q4fb_steer>;
                Q4_LAUNCH(k, dim3(q4fb_cdiv((int64_t) a.T, q4fb_nt)), nt, 0, s, a);
                break;
            case q4fb_ple_gate:
                k = &q4fb_row_entry<q4fb_ple_gate>;
                Q4_LAUNCH(k, dim3(q4fb_cdiv((int64_t) a.T * a.hc, q4fb_nt)), nt, 0, s, a);
                break;
            case q4fb_ple_conv:
                k = &q4fb_row_entry<q4fb_ple_conv>;
                Q4_LAUNCH(k, dim3(q4fb_cdiv(a.n, q4fb_nt)), nt, 0, s, a);
                break;
            case q4fb_qsa_pool: {
                if (a.n > q4fb_nt) {
                    throw q4::error("GPU backend: an indexer head above 256 values is not built");
                }
                const int32_t np    = a.n_pools - a.pool0;
                const int32_t g_cap = (a.T <= 8 && a.step != nullptr && a.kp > 0) ? (a.T / a.kp + 1) : 0;
                const int32_t g     = np > g_cap ? np : g_cap;
                if (g > 0) {
                    k = &q4fb_pool_entry;
                    Q4_LAUNCH(k, dim3((unsigned) g), nt, (a.n + 1) * sizeof(float), s, a);
                }
                break;
            }
            case q4fb_attn: {
                if (a.kv.hd > q4fb_ant * q4fb_dpt) {
                    throw q4::error("GPU backend: a head size above 512 is not built");
                }
                const size_t lb = (size_t) a.kv.hd * 4 + q4fb_ant * 8 + (q4fb_ant / 16) * 4;
                k = &q4fb_attn_entry;
                Q4_LAUNCH(k, dim3((unsigned) (a.T * a.nh)), dim3((unsigned) q4fb_ant), lb, s, a);
                break;
            }
            default:
                throw q4::error("GPU backend: unknown fallback op " + std::to_string(a.op));
        }
    }
    const q4g_error_t e = Q4G(GetLastError)();
    if (e != Q4G(Success)) {  // design 3.9: the call and the kernel family
        throw q4::error(std::string("GPU backend: the launch of the fallback kernel ") + q4fb_name(a.op) +
                        " (G12 fallbacks) failed: " + Q4G(GetErrorString)(e));
    }
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_moe_router_entry(const q4a_router a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_router_fast<256>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_moe_router_warp_entry(const q4a_router a) {
    q4k_moe_router_warp<256>(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_moe_router_plan_warp_entry(const q4a_router ra, const q4a_moe_plan pl) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_router_plan_warp<256>(q4_item(), lds, ra, pl);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_moe_plan_entry(const q4a_moe_plan a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_plan_dev<256>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_moe_plan_p1_entry(const q4a_moe_plan a, int32_t * hist) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_plan_p1<256>(q4_item(), lds, a, hist);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_moe_plan_p2_entry(const q4a_moe_plan a, int32_t * hist) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_plan_p2<256>(q4_item(), lds, a, hist);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_moe_plan_p3_entry(const q4a_moe_plan a, const int32_t * hist) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_plan_p3<256>(q4_item(), lds, a, hist);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_swiglu_dyn_entry(const float * gu, float * act, const int32_t * meta, int32_t n_ff) {
    q4k_swiglu_dyn<256>(q4_item(), gu, act, meta, n_ff);
}

template <bool DOWN_BF16 = false>
__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_moe_accum_entry(const q4a_moe_accum a) {
    q4k_moe_accum_local<256, DOWN_BF16>(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_vec_add_entry(float * dst, const float * src, uint64_t n) {
    q4k_vec_add_f4<256>(q4_item(), dst, src, n);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_tp_send_entry(const q4a_tp_send a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_send<256>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_tp_recv_entry(const q4a_tp_recv a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_recv<256>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_tp_xchg_entry(const q4a_tp_xchg a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tp_xchg<256>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_topk10_part_entry(const float * logits, int32_t n, int32_t id_base,
                                                             q4a_top * out_part) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_topk10_part<256>(q4_item(), lds, logits, n, id_base, out_part);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_topk10_merge_entry(const q4a_top * part, q4a_top * out) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_topk10_merge<256>(q4_item(), lds, part, out);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_ple_gate_fast_entry(const q4a_fb a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it  = q4_item();
    const int     r   = it.bx();
    const int     tid = it.tid();
    const int     w   = q4_warp_id(it);
    const int     ln  = q4_lane(it);
    const float * pa  = a.a + (int64_t) r * a.n;
    const float * pb  = a.b + (int64_t) r * a.n;
    float         sum = 0.0f;
    if ((a.n & 3) == 0) {
        const int n4 = a.n >> 2;
        for (int i = tid; i < n4; i += 256) {
            const q4_f4 va = q4_ld_f4(pa + 4 * i);
            const q4_f4 vb = q4_ld_f4(pb + 4 * i);
            sum += va.x * vb.x + va.y * vb.y + va.z * vb.z + va.w * vb.w;
        }
    } else {
        for (int i = tid; i < a.n; i += 256) {
            sum += pa[i] * pb[i];
        }
    }
    sum = q4_warp_sum_fast(it, sum);
    float * sm = reinterpret_cast<float *>(lds);
    if (tid < Q4_RED_FLOATS(256)) {
        sm[tid] = 0.0f;
    }
    q4_sync(it);
    if (ln == 0) {
        sm[w] = sum;
    }
    q4_sync(it);
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < Q4_RED_FLOATS(256); ++i) {
            tot += sm[i];
        }
        const float s   = tot * a.alpha;
        const float m   = q4_fabsf(s) > 1e-6f ? q4_fabsf(s) : 1e-6f;
        const float mag = q4_sqrtf(m);
        const float sg  = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
        a.y[r]          = q4x_sigmoid(sg * mag);
    }
}

__global__ void Q4_LAUNCH_BOUNDS(32) q4fb_signal_entry(volatile uint32_t * flag, uint32_t val) {
    if (q4_item().tid() == 0) {
        __threadfence_system();
        *flag = val;
    }
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_argmax_part_entry(const float * logits, int32_t n_rows, int32_t ld,
                                                             int32_t n, int32_t id_base, q4a_argmax * out_part) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_argmax_part<256>(q4_item(), lds, logits, n_rows, ld, n, id_base, out_part);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_argmax_merge_entry(const q4a_argmax * part, int32_t n_rows,
                                                              q4a_argmax * out) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_argmax_merge<256>(q4_item(), lds, part, n_rows, out);
}

void q4fb_check() {
#define Q4FB_CK(OP) q4g_check_kernel(&q4fb_elem_entry<OP>, q4fb_nt, "q4fb_elem<" #OP ">");
    Q4FB_CK(q4fb_embed)
    Q4FB_CK(q4fb_tap)
    Q4FB_CK(q4fb_mtp_cat)
    Q4FB_CK(q4fb_cell_pos)
    Q4FB_CK(q4fb_moe_x)
    Q4FB_CK(q4fb_moe_comb)
#undef Q4FB_CK
#define Q4FB_CK_EXT(OP) q4g_check_kernel(&q4fb_elem_ext_entry<OP>, q4fb_nt, "q4fb_elem_ext<" #OP ">");
    Q4FB_CK_EXT(q4fb_embed)
    Q4FB_CK_EXT(q4fb_hc_mix)
    Q4FB_CK_EXT(q4fb_hc_combine)
    Q4FB_CK_EXT(q4fb_tap)
    Q4FB_CK_EXT(q4fb_mtp_cat)
    Q4FB_CK_EXT(q4fb_moe_gather)
    Q4FB_CK_EXT(q4fb_rows_gather)
    Q4FB_CK_EXT(q4fb_rows_scatter)
    Q4FB_CK_EXT(q4fb_kv_stage)
    Q4FB_CK_EXT(q4fb_cols_put)
    Q4FB_CK_EXT(q4fb_moe_combine)
    Q4FB_CK_EXT(q4fb_ple_gated)
    Q4FB_CK_EXT(q4fb_kv_write)
    Q4FB_CK_EXT(q4fb_qsa_keep)
    Q4FB_CK_EXT(q4fb_qsa_score)
#undef Q4FB_CK_EXT
    q4g_check_kernel(&q4fb_row_entry<q4fb_ple_gate>, q4fb_nt, "q4fb_row<ple_gate>");
    q4g_check_kernel(&q4fb_ple_gate_fast_entry, 256, "q4fb_ple_gate_fast");
    q4g_check_kernel(&q4fb_signal_entry, 32, "q4fb_signal");
    q4g_check_kernel(&q4fb_row_entry<q4fb_ple_conv>, q4fb_nt, "q4fb_row<ple_conv>");
    q4g_check_kernel(&q4fb_pool_entry, q4fb_nt, "q4fb_pool");
    q4g_check_kernel(&q4fb_attn_entry, q4fb_ant, "q4fb_attn");
    q4g_check_kernel(&q4fb_qsa_score_fast_entry, 256, "q4fb_qsa_score_fast");
    q4g_check_kernel(&q4fb_qsa_score_tc_entry, 128, "q4fb_qsa_score_tc");
    q4g_check_kernel(&q4fb_qsa_topk_fast_entry, 512, "q4fb_qsa_topk_fast");
    q4g_check_kernel(&q4fb_attn_split_fast_entry<1>, 256, "q4fb_attn_split_fast<1>");
    q4g_check_kernel(&q4fb_attn_split_fast_entry<2>, 256, "q4fb_attn_split_fast<2>");
    q4g_check_kernel(&q4fb_attn_tc_entry, 128, "q4fb_attn_tc");
    q4g_check_kernel(&q4fb_attn_tc_bq4_entry, 256, "q4fb_attn_tc_bq4");
    q4g_prefer_max_smem(&q4fb_attn_tc_bq4_entry);
    q4g_check_kernel(&q4fb_attn_tc_bq16_entry, 512, "q4fb_attn_tc_bq16");
    q4g_prefer_max_smem(&q4fb_attn_tc_bq16_entry);
    q4g_check_kernel(&q4fb_attn_tc_fa2_entry, 128, "q4fb_attn_tc_fa2");
    q4g_prefer_max_smem(&q4fb_attn_tc_fa2_entry);
    q4g_check_kernel(&q4fb_attn_tc_fa2_qsa_entry, 128, "q4fb_attn_tc_fa2_qsa");
    q4g_prefer_max_smem(&q4fb_attn_tc_fa2_qsa_entry);
    q4g_check_kernel(&q4fb_attn_merge_fast_entry, 256, "q4fb_attn_merge_fast");
#define Q4FB_CK_DENSE(TY, TC)                                                                          \
    q4g_check_kernel(&q4fb_gemv_dense_entry<128, 1, q4::T_##TY, TC>, 128, "q4fb_gemv_dense<128,1>");   \
    q4g_check_kernel(&q4fb_gemv_dense_entry<64, 2, q4::T_##TY, TC>, 64, "q4fb_gemv_dense<64,2>");      \
    q4g_check_kernel(&q4fb_gemv_dense_entry<128, 4, q4::T_##TY, TC>, 128, "q4fb_gemv_dense<128,4>");   \
    q4g_check_kernel(&q4fb_gemv_dense_entry<128, 8, q4::T_##TY, TC>, 128, "q4fb_gemv_dense<128,8>");   \
    q4g_check_kernel(&q4fb_gemv_dense_multi_entry<128, 1, q4::T_##TY, TC>, 128, "q4fb_gemv_dmulti<128,1>"); \
    q4g_check_kernel(&q4fb_gemv_dense_multi_entry<64, 2, q4::T_##TY, TC>, 64, "q4fb_gemv_dmulti<64>"); \
    q4g_check_kernel(&q4fb_gemv_dense_multi_entry<128, 4, q4::T_##TY, TC>, 128, "q4fb_gemv_dmulti<128>");
    Q4FB_CK_DENSE(BF16, 1) Q4FB_CK_DENSE(BF16, 2) Q4FB_CK_DENSE(BF16, 3) Q4FB_CK_DENSE(BF16, 4) Q4FB_CK_DENSE(BF16, 8)
    Q4FB_CK_DENSE(F32, 1)  Q4FB_CK_DENSE(F32, 2)  Q4FB_CK_DENSE(F32, 3)  Q4FB_CK_DENSE(F32, 4)  Q4FB_CK_DENSE(F32, 8)
#undef Q4FB_CK_DENSE
    q4g_check_kernel(&q4fb_gemm_bf16_tc_entry<q4::T_BF16, 64, false>, 128, "q4fb_gemm_bf16_tc<BF16,64>");
    q4g_check_kernel(&q4fb_gemm_bf16_tc_entry<q4::T_BF16, 64, true>, 128, "q4fb_gemm_bf16_tc<BF16,64,X16>");
    q4g_check_kernel(&q4fb_gemm_bf16_tc_entry<q4::T_BF16, 32, false>, 128, "q4fb_gemm_bf16_tc<BF16,32>");
    q4g_check_kernel(&q4fb_gemm_bf16_tc_entry<q4::T_F32, 64, false>, 128, "q4fb_gemm_bf16_tc<F32,64>");
    q4g_check_kernel(&q4fb_gemm_bf16_tc256_entry<q4::T_BF16, false>, 256, "q4fb_gemm_bf16_tc256<BF16>");
    q4g_check_kernel(&q4fb_gemm_bf16_tc256_entry<q4::T_BF16, true>, 256, "q4fb_gemm_bf16_tc256<BF16,X16>");
    q4g_check_kernel(&q4fb_gemm_bf16_pair_tc_entry<q4::T_BF16>, 128, "q4fb_gemm_bf16_pair_tc<BF16>");
    q4g_check_kernel(&q4fb_gemm_bf16_pair_tc_entry<q4::T_F32>, 128, "q4fb_gemm_bf16_pair_tc<F32>");
#define Q4FB_CK_I8G(TC)                                                                              \
    q4g_check_kernel(&q4fb_gemv_i8g128_entry<128, 1, TC>, 128, "q4fb_gemv_i8g128<128,1>");           \
    q4g_check_kernel(&q4fb_gemv_i8g128_entry<64, 2, TC>, 64, "q4fb_gemv_i8g128<64,2>");              \
    q4g_check_kernel(&q4fb_gemv_i8g128_entry<128, 4, TC>, 128, "q4fb_gemv_i8g128<128,4>");           \
    q4g_check_kernel(&q4fb_gemv_i8g128_entry<128, 8, TC>, 128, "q4fb_gemv_i8g128<128,8>");           \
    q4g_check_kernel(&q4fb_gemv_i8g128_multi_entry<128, 1, TC>, 128, "q4fb_gemv_i8g128_m<128,1>");   \
    q4g_check_kernel(&q4fb_gemv_i8g128_multi_entry<64, 2, TC>, 64, "q4fb_gemv_i8g128_m<64,2>");      \
    q4g_check_kernel(&q4fb_gemv_i8g128_multi_entry<128, 4, TC>, 128, "q4fb_gemv_i8g128_m<128,4>");
    Q4FB_CK_I8G(1) Q4FB_CK_I8G(2) Q4FB_CK_I8G(3) Q4FB_CK_I8G(4) Q4FB_CK_I8G(8)
#undef Q4FB_CK_I8G
#define Q4FB_CK_I8G_DP4A(TC)                                                                                     \
    q4g_check_kernel(&q4fb_gemv_i8g128_dp4a_entry<128, 1, TC>, 128, "q4fb_gemv_i8g128_dp4a<128,1>");             \
    q4g_check_kernel(&q4fb_gemv_i8g128_dp4a_entry<64, 2, TC>, 64, "q4fb_gemv_i8g128_dp4a<64,2>");                \
    q4g_check_kernel(&q4fb_gemv_i8g128_dp4a_entry<128, 4, TC>, 128, "q4fb_gemv_i8g128_dp4a<128,4>");             \
    q4g_check_kernel(&q4fb_gemv_i8g128_dp4a_entry<128, 8, TC>, 128, "q4fb_gemv_i8g128_dp4a<128,8>");             \
    q4g_check_kernel(&q4fb_gemv_i8g128_dp4a_multi_entry<128, 1, TC>, 128, "q4fb_gemv_i8g128_dp4a_m<128,1>");     \
    q4g_check_kernel(&q4fb_gemv_i8g128_dp4a_multi_entry<64, 2, TC>, 64, "q4fb_gemv_i8g128_dp4a_m<64,2>");        \
    q4g_check_kernel(&q4fb_gemv_i8g128_dp4a_multi_entry<128, 4, TC>, 128, "q4fb_gemv_i8g128_dp4a_m<128,4>");
    Q4FB_CK_I8G_DP4A(1) Q4FB_CK_I8G_DP4A(2) Q4FB_CK_I8G_DP4A(3) Q4FB_CK_I8G_DP4A(4) Q4FB_CK_I8G_DP4A(5) Q4FB_CK_I8G_DP4A(8)
#undef Q4FB_CK_I8G_DP4A
    q4g_check_kernel(&q4fb_hc_up_mix_mv_i8g128_entry<1>, 128, "q4fb_hc_up_mix_mv_i8g128<1>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_i8g128_entry<2>, 128, "q4fb_hc_up_mix_mv_i8g128<2>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_i8g128_entry<3>, 128, "q4fb_hc_up_mix_mv_i8g128<3>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_i8g128_entry<4>, 128, "q4fb_hc_up_mix_mv_i8g128<4>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_i8g128_entry<5>, 128, "q4fb_hc_up_mix_mv_i8g128<5>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_i8g128_dp4a_entry<1>, 128, "q4fb_hc_up_mix_mv_i8g128_dp4a<1>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_i8g128_dp4a_entry<2>, 128, "q4fb_hc_up_mix_mv_i8g128_dp4a<2>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_i8g128_dp4a_entry<3>, 128, "q4fb_hc_up_mix_mv_i8g128_dp4a<3>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_i8g128_dp4a_entry<4>, 128, "q4fb_hc_up_mix_mv_i8g128_dp4a<4>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_i8g128_dp4a_entry<5>, 128, "q4fb_hc_up_mix_mv_i8g128_dp4a<5>");
    q4g_check_kernel(&q4fb_down_sh_swiglu_dp4a_entry<1>, 128, "q4fb_down_sh_swiglu_dp4a<1>");
    q4g_check_kernel(&q4fb_down_sh_swiglu_dp4a_entry<2>, 128, "q4fb_down_sh_swiglu_dp4a<2>");
    q4g_check_kernel(&q4fb_down_sh_swiglu_dp4a_entry<3>, 128, "q4fb_down_sh_swiglu_dp4a<3>");
    q4g_check_kernel(&q4fb_down_sh_swiglu_dp4a_entry<4>, 128, "q4fb_down_sh_swiglu_dp4a<4>");
    q4g_check_kernel(&q4fb_down_sh_swiglu_dp4a_entry<5>, 128, "q4fb_down_sh_swiglu_dp4a<5>");
    q4g_check_kernel(&q4fb_gemm_i8g128_small_n_entry<4>, 128, "q4fb_gemm_i8g128_small_n<4>");
    q4g_check_kernel(&q4fb_bf16_to_f32_entry, 256, "q4fb_bf16_to_f32");
    q4g_check_kernel(&q4fb_quant_x_i8g128_entry<false>, 256, "q4fb_quant_x_i8g128<F32>");
    q4g_check_kernel(&q4fb_quant_x_i8g128_entry<true>, 256, "q4fb_quant_x_i8g128<BF16>");
    q4g_check_kernel(&q4fb_gemm_i8g128_imma256_entry, 256, "q4fb_gemm_i8g128_imma256");
    q4g_check_kernel(&q4fb_gemm_i8g128_imma_narrow_entry, 128, "q4fb_gemm_i8g128_imma_narrow");
    q4g_check_kernel(&q4fb_gemm_i8g128_imma128x64_entry, 256, "q4fb_gemm_i8g128_imma128x64");
    q4g_check_kernel(&q4fb_gemm_i8g128_imma128x32_entry, 128, "q4fb_gemm_i8g128_imma128x32");
    q4g_check_kernel(&q4fb_gemm_i8g128_imma64x64_entry, 128, "q4fb_gemm_i8g128_imma64x64");
    q4g_check_kernel(&q4fb_hc_up_mix_i8g128_imma256_entry<0>, 256, "q4fb_hc_up_mix_i8g128_imma256<F32>");
    q4g_check_kernel(&q4fb_hc_up_mix_i8g128_imma256_entry<1>, 256, "q4fb_hc_up_mix_i8g128_imma256<BF16>");
    q4g_check_kernel(&q4fb_hc_up_mix_i8g128_imma256_entry<2>, 256, "q4fb_hc_up_mix_i8g128_imma256<I8>");
    q4g_check_kernel(&q4fb_hc_up_mix_i8g128_n256_entry<0>, 256, "q4fb_hc_up_mix_i8g128_n256<F32>");
    q4g_check_kernel(&q4fb_hc_up_mix_i8g128_n256_entry<1>, 256, "q4fb_hc_up_mix_i8g128_n256<BF16>");
    q4g_check_kernel(&q4fb_hc_up_mix_i8g128_n256_entry<2>, 256, "q4fb_hc_up_mix_i8g128_n256<I8>");
    q4g_prefer_max_smem(&q4fb_gemm_i8g128_imma256_entry);
    q4g_prefer_max_smem(&q4fb_gemm_i8g128_imma_narrow_entry);
    q4g_prefer_max_smem(&q4fb_gemm_i8g128_imma128x64_entry);
    q4g_prefer_max_smem(&q4fb_gemm_i8g128_imma128x32_entry);
    q4g_prefer_max_smem(&q4fb_gemm_i8g128_imma64x64_entry);
    q4g_prefer_max_smem(&q4fb_hc_up_mix_i8g128_imma256_entry<0>);
    q4g_prefer_max_smem(&q4fb_hc_up_mix_i8g128_imma256_entry<1>);
    q4g_prefer_max_smem(&q4fb_hc_up_mix_i8g128_imma256_entry<2>);
    q4g_prefer_max_smem(&q4fb_hc_up_mix_i8g128_n256_entry<0>);
    q4g_prefer_max_smem(&q4fb_hc_up_mix_i8g128_n256_entry<1>);
    q4g_prefer_max_smem(&q4fb_hc_up_mix_i8g128_n256_entry<2>);
    q4g_check_kernel(&q4fb_gemm_small_n_entry<q4::T_BF16, 4, false>, 128, "q4fb_gemm_small_n<BF16,4>");
    q4g_check_kernel(&q4fb_gemm_small_n_entry<q4::T_BF16, 4, true>, 128, "q4fb_gemm_small_n<BF16,4,X16>");
    q4g_check_kernel(&q4fb_gemm_small_n_entry<q4::T_BF16, 16, false>, 128, "q4fb_gemm_small_n<BF16,16>");
    q4g_check_kernel(&q4fb_gemm_small_n_entry<q4::T_F32, 4, false>, 128, "q4fb_gemm_small_n<F32,4>");
    q4g_check_kernel(&q4fb_gemm_small_n_entry<q4::T_F32, 16, false>, 128, "q4fb_gemm_small_n<F32,16>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_entry<q4::T_BF16, 1>, 128, "q4fb_hc_up_mix_mv<BF16,1>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_entry<q4::T_BF16, 2>, 128, "q4fb_hc_up_mix_mv<BF16,2>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_entry<q4::T_BF16, 3>, 128, "q4fb_hc_up_mix_mv<BF16,3>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_entry<q4::T_BF16, 4>, 128, "q4fb_hc_up_mix_mv<BF16,4>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_entry<q4::T_F32, 1>, 128, "q4fb_hc_up_mix_mv<F32,1>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_entry<q4::T_F32, 2>, 128, "q4fb_hc_up_mix_mv<F32,2>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_entry<q4::T_F32, 3>, 128, "q4fb_hc_up_mix_mv<F32,3>");
    q4g_check_kernel(&q4fb_hc_up_mix_mv_entry<q4::T_F32, 4>, 128, "q4fb_hc_up_mix_mv<F32,4>");
    q4g_check_kernel(&q4fb_hc_up_mix_tc_entry<false>, 128, "q4fb_hc_up_mix_tc<F32>");
    q4g_check_kernel(&q4fb_hc_up_mix_tc_entry<true>, 128, "q4fb_hc_up_mix_tc<BF16>");
    q4g_check_kernel(&q4fb_hc_up_mix_tc256_entry<false>, 256, "q4fb_hc_up_mix_tc256<F32>");
    q4g_check_kernel(&q4fb_hc_up_mix_tc256_entry<true>, 256, "q4fb_hc_up_mix_tc256<BF16>");
    q4g_check_kernel(&q4fb_hc_mix_fast_entry, 256, "q4fb_hc_mix_fast");
    q4g_check_kernel(&q4fb_hc_combine_fast_entry, 256, "q4fb_hc_combine_fast");
    q4g_check_kernel(&q4fb_hc_combine_norm_bf16_entry<0, false, 0>, 256, "q4fb_hc_combine_norm_bf16");
    q4g_check_kernel(&q4fb_hc_combine_norm_bf16_entry<1, false, 0>, 256, "q4fb_hc_combine_norm_i8");
    q4g_check_kernel(&q4fb_hc_combine_norm_bf16_entry<1, true, 0>, 256, "q4fb_hc_combine_norm_i8_inji8");
    q4g_check_kernel(&q4fb_hc_combine_norm_bf16_entry<1, false, 1>, 256, "q4fb_hc_combine_norm_i8_r1");
    q4g_check_kernel(&q4fb_hc_combine_norm_bf16_entry<1, true, 1>, 256, "q4fb_hc_combine_norm_i8_inji8_r1");
    q4g_check_kernel(&q4fb_hc_combine_norm_bf16_entry<1, false, 2>, 256, "q4fb_hc_combine_norm_i8_r2");
    q4g_check_kernel(&q4fb_hc_combine_norm_bf16_entry<1, true, 2>, 256, "q4fb_hc_combine_norm_i8_inji8_r2");
    q4g_check_kernel(&q4fb_hc_combine_norm_bf16_entry<1, false, 3>, 256, "q4fb_hc_combine_norm_r3");
    q4g_check_kernel(&q4fb_hc_combine_norm_bf16_entry<2, false, 0>, 256, "q4fb_hc_combine_norm_f32");
    q4g_check_kernel(&q4fb_hc_combine_norm_i8_4s_entry, 256, "q4fb_hc_combine_norm_i8_4s");
    q4g_check_kernel(&q4fb_gdn_conv_prep_fast_entry<false>, 128, "q4fb_gdn_conv_prep_fast");
    q4g_check_kernel(&q4fb_gdn_conv_prep_fast_entry<true>, 128, "q4fb_gdn_conv_prep_fast<BF16>");
    q4g_check_kernel(&q4fb_gdn_conv_prep_dec_entry, 128, "q4fb_gdn_conv_prep_dec");
    q4g_check_kernel(&q4fb_gdn_scan_out_dec_entry, 512, "q4fb_gdn_scan_out_dec");
    q4g_check_kernel(&q4fb_gdn_scan_out_dec_split_entry, 128, "q4fb_gdn_scan_out_dec_split");
    q4g_check_kernel(&q4fb_gdn_wy_mat_tc_entry<false>, 128, "q4fb_gdn_wy_mat_tc");
    q4g_check_kernel(&q4fb_gdn_wy_mat_tc_entry<true>, 128, "q4fb_gdn_wy_mat_tc<BF16>");
    q4g_check_kernel(&q4fb_gdn_wy_state_tc_entry, 256, "q4fb_gdn_wy_state_tc");
    q4g_check_kernel(&q4fb_gdn_wy_state_tc_split_entry<false, false>, 128, "q4fb_gdn_wy_state_tc_split<0>");
    q4g_check_kernel(&q4fb_gdn_wy_state_tc_split_entry<true, false>, 128, "q4fb_gdn_wy_state_tc_split<1>");
    q4g_check_kernel(&q4fb_gdn_wy_state_tc_split_entry<false, true>, 128, "q4fb_gdn_wy_state_tc_split<0,BF16>");
    q4g_check_kernel(&q4fb_gdn_wy_state_tc_split_entry<true, true>, 128, "q4fb_gdn_wy_state_tc_split<1,BF16>");
    q4g_prefer_max_smem(&q4fb_gdn_wy_mat_tc_entry<false>);
    q4g_prefer_max_smem(&q4fb_gdn_wy_mat_tc_entry<true>);
    q4g_prefer_max_smem(&q4fb_gdn_wy_state_tc_entry);
    q4g_prefer_max_smem(&q4fb_gdn_wy_state_tc_split_entry<false, false>);
    q4g_prefer_max_smem(&q4fb_gdn_wy_state_tc_split_entry<true, false>);
    q4g_prefer_max_smem(&q4fb_gdn_wy_state_tc_split_entry<false, true>);
    q4g_prefer_max_smem(&q4fb_gdn_wy_state_tc_split_entry<true, true>);
    q4g_check_kernel(&q4fb_gdn_out_fast_entry<false>, 256, "q4fb_gdn_out_fast");
    q4g_check_kernel(&q4fb_gdn_out_fast_entry<true>, 256, "q4fb_gdn_out_fast<BF16>");
    q4g_check_kernel(&q4fb_ple_gate_g10_fast_entry, 256, "q4fb_ple_gate_g10_fast");
    q4g_check_kernel(&q4fb_ple_conv_g10_fast_entry, 256, "q4fb_ple_conv_g10_fast");
    q4g_check_kernel(&q4fb_ple_hist_g10_fast_entry, 256, "q4fb_ple_hist_g10_fast");
    q4g_check_kernel(&q4fb_norm_fast_entry<256, 1, false>, 256, "q4fb_norm_fast<256,1>");
    q4g_check_kernel(&q4fb_norm_fast_entry<256, 8, false>, 256, "q4fb_norm_fast<256,8>");
    q4g_check_kernel(&q4fb_norm_fast_entry<256, 8, true>, 256, "q4fb_norm_fast<256,8,BF16>");
    q4g_check_kernel(&q4fb_moe_router_entry, 256, "q4fb_moe_router");
    q4g_check_kernel(&q4fb_moe_router_warp_entry, 256, "q4fb_moe_router_warp");
    q4g_check_kernel(&q4fb_moe_router_plan_warp_entry, 256, "q4fb_moe_router_plan_warp");
    q4g_check_kernel(&q4fb_moe_plan_entry, 256, "q4fb_moe_plan");
    q4g_check_kernel(&q4fb_moe_plan_p1_entry, 256, "q4fb_moe_plan_p1");
    q4g_check_kernel(&q4fb_moe_plan_p2_entry, 256, "q4fb_moe_plan_p2");
    q4g_check_kernel(&q4fb_moe_plan_p3_entry, 256, "q4fb_moe_plan_p3");
    q4g_check_kernel(&q4fb_swiglu_dyn_entry, 256, "q4fb_swiglu_dyn");
    q4g_check_kernel(&q4fb_moe_accum_entry<false>, 256, "q4fb_moe_accum<F32>");
    q4g_check_kernel(&q4fb_moe_accum_entry<true>, 256, "q4fb_moe_accum<BF16>");
    q4g_check_kernel(&q4fb_vec_add_entry, 256, "q4fb_vec_add");
    q4g_check_kernel(&q4fb_mtp_add_e_entry, 256, "q4fb_mtp_add_e");
    q4g_check_kernel(&q4fb_tp_send_entry, 256, "q4fb_tp_send");
    q4g_check_kernel(&q4fb_tp_recv_entry, 256, "q4fb_tp_recv");
    q4g_check_kernel(&q4fb_tp_xchg_entry, 256, "q4fb_tp_xchg");
    q4g_check_kernel(&q4fb_topk10_part_entry, 256, "q4fb_topk10_part");
    q4g_check_kernel(&q4fb_topk10_merge_entry, 256, "q4fb_topk10_merge");
    q4g_check_kernel(&q4fb_argmax_part_entry, 256, "q4fb_argmax_part");
    q4g_check_kernel(&q4fb_argmax_merge_entry, 256, "q4fb_argmax_merge");
}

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
            q4g_gemv_fast_check();
            q4g_gemv_multi_check();
            q4g_gemv_exact_check();
            q4g_dec_mm_check();
            q4g_moevf_check();
            q4g_moef_check();
#if defined(Q4_GPU_CUDA)
            sm86_.push_back(info(d).arch == "sm_86");
            int  cur_dev = 0;
            int  optin   = 0;
            bool bq16    = false;
            bool fa2     = false;
            if (Q4G(GetDevice)(&cur_dev) == Q4G(Success) &&
                Q4G(DeviceGetAttribute)(&optin, Q4G(DevAttrMaxSharedMemoryPerBlockOptin), cur_dev) == Q4G(Success)) {
                if (optin >= (int) q4kf_tc_bq16_qsa_lds) {
                    bq16 = (Q4G(FuncSetAttribute)((const void *) &q4fb_attn_tc_bq16_entry,
                                                  Q4G(FuncAttributeMaxDynamicSharedMemorySize),
                                                  (int) q4kf_tc_bq16_qsa_lds) == Q4G(Success));
                    (void) Q4G(GetLastError)();
                }
                if (optin >= (int) q4kf_tc_fa2_dense_lds) {
                    fa2 = (Q4G(FuncSetAttribute)((const void *) &q4fb_attn_tc_fa2_entry,
                                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize),
                                                 (int) q4kf_tc_fa2_dense_lds) == Q4G(Success)) &&
                          (Q4G(FuncSetAttribute)((const void *) &q4fb_attn_tc_fa2_qsa_entry,
                                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize),
                                                 (int) q4kf_tc_fa2_qsa_lds) == Q4G(Success));
                    (void) Q4G(GetLastError)();
                }
            }
            bq16_ok_.push_back(bq16);
            fa2_ok_.push_back(fa2);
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
            q4g_fitq_check();
            q4g_exl3_check();
            q4fb_check();
        }
    }
    ~q4g_ops() override {
        if (mb_host_ != nullptr) {
            auto * ctrl = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(mb_host_) + mb_off_ctrl_);
            ctrl[0]     = 1u;
            for (int d = 0; d < 2; ++d) {
                try {
                    sync(q4_launch{ d, q4_queue_compute });
                } catch (...) {
                }
            }
            for (int d = 0; d < 2; ++d) {
                try {
                    release(d, mb_st_s_[d], q4_mem::device);
                    release(d, mb_st_r_[d], q4_mem::device);
                } catch (...) {
                }
            }
            try {
                release(0, mb_host_, q4_mem::host_mapped);
            } catch (...) {
            }
            mb_host_ = nullptr;
            mb_on_   = false;
        }
        for (size_t d = 0; d < q8_.size(); ++d) {
            try {
                release((int) d, q8_[d], q4_mem::device);
            } catch (...) {
            }
        }
        for (std::vector<float *> * v : {&fq_x_, &fq_p_, &fq_z_, &x3_x_, &x3_p_, &att_p_, &gdn_wy_, &gdn_dec_, &topk_part_}) {
            for (size_t d = 0; d < v->size(); ++d) {
                try {
                    release((int) d, (*v)[d], q4_mem::device);
                } catch (...) {
                }
            }
        }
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
    }

    void set_fast(bool on) override {
        fast_ = on;
        any_fast_ |= on;
    }
    void set_prompt_fast(bool on) override { prompt_fast_ = on; }
    void set_fast_class(uint32_t cls) override { fast_cls_ = cls; }
    void sync(const q4_launch & l) override {
        q4g_ops_base::sync(l);
        pf_fold();
    }
    void reserve_fast(int dev, uint64_t floats) override {
        if ((size_t) dev >= q8_.size()) {
            q8_.resize((size_t) dev + 1, nullptr);
            q8_n_.resize((size_t) dev + 1, 0);
        }
        if (q8_n_[(size_t) dev] < floats) {
            release(dev, q8_[(size_t) dev], q4_mem::device);
            q8_[(size_t) dev]   = nullptr;
            q8_n_[(size_t) dev] = 0;
            q8_[(size_t) dev]   = static_cast<float *>(alloc(dev, (size_t) floats * sizeof(float), q4_mem::device));
            q8_n_[(size_t) dev] = floats;
        }
        // Pre-allocate dynamic prefill/decode scratch buffers upfront when comfortable VRAM headroom exists,
        // preventing mid-prefill cudaFree()/cudaMalloc() pipeline drains (~15 ms on 24 GiB+ cards).
        if (info(dev).mem_free > (512ull << 20)) {
            try {
                (void) grow(fq_x_, fq_xn_, dev, std::max<uint64_t>(floats, 4500000ull));
                (void) grow(gdn_wy_, gdn_wyn_, dev, q4a_gdn_wy_floats(32, 128, 2048));
                (void) grow_zero(gdn_dec_, gdn_decn_, dev, 65536ull);
                (void) grow_zero(fq_z_, fq_zn_, dev, 262144ull);
                (void) grow(att_p_, att_pn_, dev, 524288ull);
                (void) grow(topk_part_, topk_part_n_, dev, 4096ull);
            } catch (const std::exception &) {
            }
        }
    }

    uint64_t scratch_gen() const override { return scratch_gen_; }

    bool topk10_supported(int dev) const override {
        (void) dev;
        return any_fast_;
    }

    void topk10_row(const q4_launch & l, const float * logits, int32_t n, int32_t id_base, q4a_top * out) override {
        if (n <= 0) {
            return;
        }
        const uint64_t pfloats = ((uint64_t) q4kf_topk10_blocks * (uint64_t) Q4A_DRAFT_K * sizeof(q4a_top) + 3u) / 4u;
        q4a_top *      part    = reinterpret_cast<q4a_top *>(grow(topk_part_, topk_part_n_, l.dev, pfloats));
        const q4g_stream_t s   = st(l);
        auto * kp              = &q4fb_topk10_part_entry;
        auto * km              = &q4fb_topk10_merge_entry;
        Q4_LAUNCH(kp, dim3((unsigned) q4kf_topk10_blocks), dim3(256u), q4kf_topk10_part_lds, s, logits, n, id_base, part);
        Q4_LAUNCH(km, dim3(1u), dim3(256u), q4kf_topk10_mrg_lds, s, part, out);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    bool argmax_supported(int dev) const override {
        (void) dev;
        return any_fast_;
    }

    void argmax_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t ld, int32_t n, int32_t id_base,
                     q4a_argmax * out) override {
        if (n_rows <= 0 || n <= 0) {
            return;
        }
        const uint64_t pfloats =
            ((uint64_t) n_rows * (uint64_t) q4kf_argmax_blocks * sizeof(q4a_argmax) + 3u) / 4u;
        q4a_argmax *       part = reinterpret_cast<q4a_argmax *>(grow(topk_part_, topk_part_n_, l.dev, pfloats));
        const q4g_stream_t s    = st(l);
        auto *             kp   = &q4fb_argmax_part_entry;
        auto *             km   = &q4fb_argmax_merge_entry;
        Q4_LAUNCH(kp, dim3((unsigned) q4kf_argmax_blocks, (unsigned) n_rows, 1u), dim3(256u), q4kf_argmax_part_lds, s,
                  logits, n_rows, ld, n, id_base, part);
        Q4_LAUNCH(km, dim3(1u, (unsigned) n_rows, 1u), dim3(256u), q4kf_argmax_mrg_lds, s, part, n_rows, out);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    bool moe_gpu_supported(int dev) const override {
        return any_fast_ && is_sm80(dev);
    }

    void moe_router(const q4_launch & l, const q4a_router & a) override {
        pending_rtr_on_ = false;
        if (a.T <= 0) {
            return;
        }
#if defined(Q4_GPU_CUDA)
        if (a.n_groups < 0 && a.T <= 8 && a.ne == 256 && a.k0 == 8 && (a.ld & 3) == 0 &&
            (((uintptr_t) a.logits & 15u) == 0u)) {
            pending_rtr_    = a;
            pending_rtr_s_  = st(l);
            pending_rtr_on_ = true;
            return;
        }
        if (a.ne == 256 && a.n_groups <= 1 && a.k0 > 0 && a.k0 <= 16 && (a.ld & 3) == 0 &&
            (((uintptr_t) a.logits & 15u) == 0u)) {
            auto * kw = &q4fb_moe_router_warp_entry;
            Q4_LAUNCH(kw, dim3(q4fb_cdiv(a.T, 8)), dim3(256u), 0, st(l), a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        auto * k = &q4fb_moe_router_entry;
        Q4_LAUNCH(k, dim3((unsigned) a.T), dim3(256u), q4kf_moe_router_lds, st(l), a);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void moe_plan(const q4_launch & l, const q4a_moe_plan & a) override {
        const q4g_stream_t s = st(l);
        if (pending_rtr_on_ && pending_rtr_s_ == s && a.T == pending_rtr_.T && a.ne == 256 && a.k0 == 8) {
            pending_rtr_on_ = false;
            auto * kf       = &q4fb_moe_router_plan_warp_entry;
            Q4_LAUNCH(kf, dim3(1u), dim3(256u), q4kf_moe_rtr_plan_lds, s, pending_rtr_, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        pending_rtr_on_ = false;
        if ((int64_t) a.T * (int64_t) a.k0 >= 1024 && a.ne > 0 && a.ne <= 512) {
            int32_t * hist =
                reinterpret_cast<int32_t *>(grow(fq_x_, fq_xn_, l.dev, (uint64_t) q4kf_moe_plan_g * 512u));
            auto * k1 = &q4fb_moe_plan_p1_entry;
            auto * k2 = &q4fb_moe_plan_p2_entry;
            auto * k3 = &q4fb_moe_plan_p3_entry;
            Q4_LAUNCH(k1, dim3((unsigned) q4kf_moe_plan_g), dim3(256u), q4kf_moe_plan_p_lds, s, a, hist);
            Q4_LAUNCH(k2, dim3(1u), dim3(256u), q4kf_moe_plan_lds, s, a, hist);
            Q4_LAUNCH(k3, dim3((unsigned) q4kf_moe_plan_g), dim3(256u), q4kf_moe_plan_p_lds, s, a, hist);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        auto * k = &q4fb_moe_plan_entry;
        Q4_LAUNCH(k, dim3(1u), dim3(256u), q4kf_moe_plan_lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void fitq_moe_dyn(const q4_launch & l, const q4a_fitq_moe_dyn & a) override {
        q4a_mm m  = a.mm;
        m.n_tiles = a.est_tiles > 0 ? a.est_tiles : 1;
        m.ks_tiles = m.n_tiles;
        const int ks = q4g_fitq_imma_slices(m, n_cu(l.dev));
        uint64_t  nx = 0, nz = 0;
        q4g_fitq_imma_moe_dyn_scratch(m, a.x_rows, a.max_tiles, ks, &nx, &nz);
        float * xb = grow(fq_x_, fq_xn_, l.dev, nx);
        float * zb = grow_zero(fq_z_, fq_zn_, l.dev, nz);
        q4g_fitq_imma_moe_dyn(st(l), a.mm, a.tok_in, a.d_meta, a.x_rows, a.max_tiles, ks, xb, zb, a.bf16_in,
                              a.bf16_out);
    }

    void swiglu_dyn(const q4_launch & l, const float * gu, float * act, const int32_t * meta, int32_t n_ff,
                    int32_t max_rows) override {
        const uint64_t total4 = (uint64_t) max_rows * (uint64_t) (n_ff >> 2);
        const unsigned grid   = (unsigned) std::min<uint64_t>(512u, (total4 + 255u) / 256u);
        if (grid == 0u) {
            return;
        }
        auto * k = &q4fb_swiglu_dyn_entry;
        Q4_LAUNCH(k, dim3(grid), dim3(256u), 0, st(l), gu, act, meta, n_ff);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void moe_accum_local(const q4_launch & l, const q4a_moe_accum & a) override {
        if (a.T <= 0 || a.E <= 0) {
            return;
        }
        const unsigned gy = (unsigned) (((a.E >> 2) + 255) / 256);
        auto *         k  = a.down_bf16 != 0u ? &q4fb_moe_accum_entry<true> : &q4fb_moe_accum_entry<false>;
        Q4_LAUNCH(k, dim3((unsigned) a.T, gy), dim3(256u), 0, st(l), a);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void vec_add(const q4_launch & l, float * dst, const float * src, uint64_t n) override {
        const uint64_t n4   = n >> 2;
        const unsigned grid = (unsigned) std::min<uint64_t>(512u, (n4 + 255u) / 256u);
        if (grid == 0u) {
            return;
        }
        auto * k = &q4fb_vec_add_entry;
        Q4_LAUNCH(k, dim3(grid), dim3(256u), 0, st(l), dst, src, n);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void mtp_add_e(const q4_launch & l, float * res, const float * e_proj, int32_t T, int32_t hc, int32_t E) override {
        if (T <= 0 || hc <= 0 || E <= 0) {
            return;
        }
        const unsigned gx = q4fb_cdiv(E >> 2, 256);
        const unsigned gy = (unsigned) std::min<int64_t>((int64_t) T * hc, 65535);
        auto *         k  = &q4fb_mtp_add_e_entry;
        Q4_LAUNCH(k, dim3(gx, gy), dim3(256u), 0, st(l), res, e_proj, T, hc, E);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    bool tp_mb_init(uint64_t slot_bytes) override {
        if (!fast_ || n_devices() != 2 || !is_sm80(0) || !is_sm80(1)) {
            return false;
        }
        const uint64_t sb = (slot_bytes + 63u) & ~uint64_t(63u);
        if (mb_on_) {
            return sb <= mb_slot_;
        }
        const uint64_t fbytes = (uint64_t) q4_tp_mb_slots * (uint64_t) q4_tp_mb_max_blocks *
                                (uint64_t) q4_tp_mb_flag_stride * 4u;
        mb_off_slots_[0] = 0u;
        mb_off_slots_[1] = (uint64_t) q4_tp_mb_slots * sb;
        mb_off_flags_[0] = 2u * (uint64_t) q4_tp_mb_slots * sb;
        mb_off_flags_[1] = mb_off_flags_[0] + fbytes;
        mb_off_ack_[0]   = mb_off_flags_[1] + fbytes;
        mb_off_ack_[1]   = mb_off_ack_[0] + 128u;
        mb_off_ctrl_     = mb_off_ack_[1] + 128u;
        const uint64_t total = mb_off_ctrl_ + 256u;
        try {
            mb_host_ = alloc(0, (size_t) total, q4_mem::host_mapped);
            std::memset(mb_host_, 0, (size_t) total);
            for (int d = 0; d < 2; ++d) {
                const q4_launch ld{ d, q4_queue_compute };
                (void) stream(ld);
                mb_dev_[d]  = static_cast<uint8_t *>(device_ptr(mb_host_));
                mb_st_s_[d] = static_cast<uint32_t *>(alloc(d, 16u, q4_mem::device));
                mb_st_r_[d] = static_cast<uint32_t *>(alloc(d, 16u, q4_mem::device));
                fill(ld, mb_st_s_[d], 0, 16u);
                fill(ld, mb_st_r_[d], 0, 16u);
                sync(ld);
            }
            mb_slot_ = sb;
            mb_on_   = true;
            return true;
        } catch (const std::exception &) {
            for (int d = 0; d < 2; ++d) {
                if (mb_st_s_[d] != nullptr) {
                    try { release(d, mb_st_s_[d], q4_mem::device); } catch (...) {}
                    mb_st_s_[d] = nullptr;
                }
                if (mb_st_r_[d] != nullptr) {
                    try { release(d, mb_st_r_[d], q4_mem::device); } catch (...) {}
                    mb_st_r_[d] = nullptr;
                }
            }
            if (mb_host_ != nullptr) {
                try { release(0, mb_host_, q4_mem::host_mapped); } catch (...) {}
                mb_host_ = nullptr;
            }
            mb_on_ = false;
            return false;
        }
    }

    void tp_mb_send(int ch, const q4a_tp_xfer & x) override {
        const int      sdev = ch == 0 ? 0 : 1;
        q4a_tp_send    a{};
        for (int i = 0; i < 3; ++i) {
            a.src[i] = static_cast<const uint8_t *>(x.src[i]);
            a.len[i] = x.len[i];
        }
        const uint64_t wire0 = x.bf16_0 != 0u ? (a.len[0] >> 1) : a.len[0];
        a.off[0]             = 0u;
        a.off[1]             = q4_tp_mb_align16(wire0);
        a.off[2]             = a.off[1] + q4_tp_mb_align16(a.len[1]);
        const uint64_t tot   = a.off[2] + a.len[2];
        uint8_t *      b     = mb_dev_[sdev];
        a.slots              = b + mb_off_slots_[ch];
        a.data_flags         = reinterpret_cast<uint32_t *>(b + mb_off_flags_[ch]);
        a.ack_flag           = reinterpret_cast<const uint32_t *>(b + mb_off_ack_[ch]);
        a.state              = mb_st_s_[sdev];
        a.ctrl               = reinterpret_cast<const uint32_t *>(b + mb_off_ctrl_);
        a.slot_bytes         = mb_slot_;
        a.bf16_0             = x.bf16_0;
        auto * k             = &q4fb_tp_send_entry;
        Q4_LAUNCH(k, dim3(q4_tp_mb_blocks(tot)), dim3(256u), q4kf_tp_mb_lds,
                  st(q4_launch{ sdev, q4_queue_compute }), a);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void tp_mb_recv(int ch, const q4a_tp_xfer & x) override {
        const int      rdev = ch == 0 ? 1 : 0;
        q4a_tp_recv    a{};
        for (int i = 0; i < 3; ++i) {
            a.dst[i] = static_cast<uint8_t *>(x.dst[i]);
            a.len[i] = x.len[i];
        }
        const uint64_t wire0 = x.bf16_0 != 0u ? (a.len[0] >> 1) : a.len[0];
        a.off[0]             = 0u;
        a.off[1]             = q4_tp_mb_align16(wire0);
        a.off[2]             = a.off[1] + q4_tp_mb_align16(a.len[1]);
        const uint64_t tot   = a.off[2] + a.len[2];
        uint8_t *      b     = mb_dev_[rdev];
        a.slots              = b + mb_off_slots_[ch];
        a.data_flags         = reinterpret_cast<const uint32_t *>(b + mb_off_flags_[ch]);
        a.ack_flag           = reinterpret_cast<uint32_t *>(b + mb_off_ack_[ch]);
        a.state              = mb_st_r_[rdev];
        a.ctrl               = reinterpret_cast<const uint32_t *>(b + mb_off_ctrl_);
        a.slot_bytes         = mb_slot_;
        a.mode               = x.mode;
        a.bf16_0             = x.bf16_0;
        a.n_runs           = x.n_runs;
        a.run_bytes        = x.run_bytes;
        a.run_stride       = x.run_stride;
        a.out_pitch        = x.out_pitch;
        auto * k           = &q4fb_tp_recv_entry;
        Q4_LAUNCH(k, dim3(q4_tp_mb_blocks(tot)), dim3(256u), q4kf_tp_mb_lds,
                  st(q4_launch{ rdev, q4_queue_compute }), a);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void tp_mb_xchg(const q4a_tp_xchg_req & x) override {
        const uint64_t wire    = x.len >> 1;
        uint32_t       n_tx    = 1u;
        uint32_t       n_waves = 1u;
        if (wire > 262144u) {
            n_tx    = 8u;
            n_waves = 8u;
        } else if (wire > 32768u) {
            n_tx    = 4u;
            n_waves = 4u;
        }
        auto * k = &q4fb_tp_xchg_entry;
        for (int d = 1; d >= 0; --d) {
            const int  ch_out = d;
            const int  ch_in  = 1 - d;
            uint8_t *  b      = mb_dev_[d];
            q4a_tp_xchg a{};
            a.src        = static_cast<const uint8_t *>(x.src[d]);
            a.dst        = static_cast<uint8_t *>(x.dst[d]);
            a.local_dst  = static_cast<uint8_t *>(x.local_dst[d]);
            a.len        = x.len;
            a.slots_out  = b + mb_off_slots_[ch_out];
            a.flags_out  = reinterpret_cast<uint32_t *>(b + mb_off_flags_[ch_out]);
            a.ack_out    = reinterpret_cast<const uint32_t *>(b + mb_off_ack_[ch_out]);
            a.slots_in   = b + mb_off_slots_[ch_in];
            a.flags_in   = reinterpret_cast<const uint32_t *>(b + mb_off_flags_[ch_in]);
            a.ack_in     = reinterpret_cast<uint32_t *>(b + mb_off_ack_[ch_in]);
            a.state_s    = mb_st_s_[d];
            a.state_r    = mb_st_r_[d];
            a.ctrl       = reinterpret_cast<const uint32_t *>(b + mb_off_ctrl_);
            a.slot_bytes = mb_slot_;
            a.mode       = x.mode;
            a.n_tx       = n_tx;
            a.n_waves    = n_waves;
            a.n_runs     = x.n_runs;
            a.run_bytes  = x.run_bytes;
            a.run_stride = x.run_stride;
            a.out_pitch  = x.out_pitch;
            Q4_LAUNCH(k, dim3(2u * n_tx), dim3(256u), q4kf_tp_mb_lds, st(q4_launch{ d, q4_queue_compute }), a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }

    bool hc_fast_supported(int dev) const override {
        return any_fast_ && is_sm80(dev);
    }

    void norm_bf16(const q4_launch & l, const q4a_norm & a) override {
        if (a.rows <= 0) {
            return;
        }
        q4a_check_norm(a);
        auto * k = &q4fb_norm_fast_entry<256, 8, true>;
        Q4_LAUNCH(k, dim3(q4fb_cdiv(a.rows, 8)), dim3(256u), 512u, st(l), a);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void hc_combine_norm_bf16(const q4_launch & l, const float * blk, const float * inj, float * res,
                              const q4a_norm & na, int32_t hc, const q4_wdesc * next_inj, float * next_inj_out,
                              float next_inj_alpha, int32_t out_mode) override {
        if (na.rows <= 0 || hc <= 0) {
            return;
        }
        q4a_check_norm(na);
        const uint8_t * ni_w     = (next_inj != nullptr && next_inj->data != nullptr) ? next_inj->data : nullptr;
        const uint64_t  ni_rb    = (next_inj != nullptr) ? next_inj->row_bytes : 0u;
        const int32_t   res_mode = (out_mode >> 3) & 3;
        const int32_t   base_out = out_mode & 7;
        if (res_mode == 3) {
            auto * k = &q4fb_hc_combine_norm_bf16_entry<1, false, 3>;
            Q4_LAUNCH(k, dim3((unsigned) (na.rows / hc)), dim3(256u), 256u, st(l), blk, inj, res, na, hc, nullptr, 0u,
                      nullptr, 0.0f);
        } else if (base_out == 1) {
            const bool inj_i8 = (ni_w != nullptr && next_inj->type == q4::T_I8G128);
            if (res_mode == 0 && ni_w == nullptr && na.n == 2048 && hc == 4 && (((uintptr_t) res & 15u) == 0u) &&
                (((uintptr_t) na.y & 15u) == 0u) && (blk == nullptr || (((uintptr_t) blk & 15u) == 0u)) &&
                (na.w == nullptr || (((uintptr_t) na.w & 15u) == 0u))) {
                auto * k = &q4fb_hc_combine_norm_i8_4s_entry;
                Q4_LAUNCH(k, dim3((unsigned) (na.rows >> 2), 4u, 1u), dim3(256u), 64u, st(l), blk, inj, res, na);
            } else if (res_mode == 2) {
                auto * k = inj_i8 ? &q4fb_hc_combine_norm_bf16_entry<1, true, 2>
                                  : &q4fb_hc_combine_norm_bf16_entry<1, false, 2>;
                Q4_LAUNCH(k, dim3((unsigned) (na.rows / hc)), dim3(256u), 256u, st(l), blk, inj, res, na, hc, ni_w,
                          ni_rb, next_inj_out, next_inj_alpha);
            } else if (res_mode == 1) {
                auto * k = inj_i8 ? &q4fb_hc_combine_norm_bf16_entry<1, true, 1>
                                  : &q4fb_hc_combine_norm_bf16_entry<1, false, 1>;
                Q4_LAUNCH(k, dim3((unsigned) (na.rows / hc)), dim3(256u), 256u, st(l), blk, inj, res, na, hc, ni_w,
                          ni_rb, next_inj_out, next_inj_alpha);
            } else {
                auto * k = inj_i8 ? &q4fb_hc_combine_norm_bf16_entry<1, true, 0>
                                  : &q4fb_hc_combine_norm_bf16_entry<1, false, 0>;
                Q4_LAUNCH(k, dim3((unsigned) (na.rows / hc)), dim3(256u), 256u, st(l), blk, inj, res, na, hc, ni_w,
                          ni_rb, next_inj_out, next_inj_alpha);
            }
        } else if (base_out == 2) {
            auto * k = &q4fb_hc_combine_norm_bf16_entry<2, false, 0>;
            Q4_LAUNCH(k, dim3((unsigned) (na.rows / hc)), dim3(256u), 256u, st(l), blk, inj, res, na, hc, ni_w, ni_rb,
                      next_inj_out, next_inj_alpha);
        } else {
            auto * k = &q4fb_hc_combine_norm_bf16_entry<0, false, 0>;
            Q4_LAUNCH(k, dim3((unsigned) (na.rows / hc)), dim3(256u), 256u, st(l), blk, inj, res, na, hc, ni_w, ni_rb,
                      next_inj_out, next_inj_alpha);
        }
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void launch_i8_dp4a(q4g_stream_t s, const q4a_mm & a, const uint8_t * xq, uint64_t rb) {
        auto run = [&](auto rpb_tag, auto nt_tag) {
            constexpr int RPB = decltype(rpb_tag)::value;
            constexpr int NT  = decltype(nt_tag)::value;
            void (*k)(const q4a_mm, const uint8_t *, uint64_t) = nullptr;
            int tc = 1;
            if (a.T <= 1) { tc = 1; k = &q4fb_gemv_i8g128_dp4a_entry<NT, RPB, 1>; }
            else if (a.T == 2) { tc = 2; k = &q4fb_gemv_i8g128_dp4a_entry<NT, RPB, 2>; }
            else if (a.T == 3) { tc = 3; k = &q4fb_gemv_i8g128_dp4a_entry<NT, RPB, 3>; }
            else if (a.T == 4) { tc = 4; k = &q4fb_gemv_i8g128_dp4a_entry<NT, RPB, 4>; }
            else if (a.T == 5) { tc = 5; k = &q4fb_gemv_i8g128_dp4a_entry<NT, RPB, 5>; }
            else { tc = 8; k = &q4fb_gemv_i8g128_dp4a_entry<NT, RPB, 8>; }
            const size_t lb = (size_t) RPB * (size_t) tc * (size_t) (NT / 16) * sizeof(float);
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.w.n_out, RPB)), dim3((unsigned) NT), lb, s, a, xq, rb);
        };
        if (a.w.n_out <= 32 || (a.w.n_out <= 512 && a.w.n_in >= 4096)) {
            run(std::integral_constant<int, 1>{}, std::integral_constant<int, 128>{});
        } else if (a.w.n_out <= 256) {
            run(std::integral_constant<int, 2>{}, std::integral_constant<int, 64>{});
        } else if (a.w.n_in <= 512 && a.w.n_out >= 1024) {
            run(std::integral_constant<int, 8>{}, std::integral_constant<int, 128>{});
        } else {
            run(std::integral_constant<int, 4>{}, std::integral_constant<int, 128>{});
        }
    }

    void launch_i8_dp4a_multi(q4g_stream_t s, int dev, const q4a_mm * a, int n) {
        q4a_mm_multi m;
        m.n      = n;
        int rows = 0;
        for (int i = 0; i < n; ++i) {
            m.mm[i] = a[i];
            rows += a[i].w.n_out;
        }
        if (rows == 0) {
            return;
        }
        const uint64_t rb = q4::i8g128_row_bytes(a[0].w.n_in);
        uint8_t *      xq = reinterpret_cast<uint8_t *>(q8_buf(dev, ((uint64_t) a[0].T * rb + 3u) >> 2));
        auto *         kq = &q4fb_quant_x_i8g128_entry<false>;
        Q4_LAUNCH(kq, dim3((unsigned) (a[0].w.n_in >> 7), q4fb_cdiv(a[0].T, 8), 1u), dim3(256u), 0, s, a[0].x,
                  a[0].ldx, a[0].T, a[0].w.n_in, xq, rb, static_cast<const int32_t *>(nullptr));
        auto run = [&](auto rpb_tag, auto nt_tag) {
            constexpr int RPB = decltype(rpb_tag)::value;
            constexpr int NT  = decltype(nt_tag)::value;
            void (*k)(const q4a_mm_multi, const uint8_t *, uint64_t) = nullptr;
            const int T = m.mm[0].T;
            int tc = 1;
            if (T <= 1) { tc = 1; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 1>; }
            else if (T == 2) { tc = 2; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 2>; }
            else if (T == 3) { tc = 3; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 3>; }
            else if (T == 4) { tc = 4; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 4>; }
            else if (T == 5) { tc = 5; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 5>; }
            else { tc = 8; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 8>; }
            m.block0[0] = 0;
            for (int i = 0; i < m.n; ++i) {
                m.block0[i + 1] = m.block0[i] + (m.mm[i].w.n_out + RPB - 1) / RPB;
            }
            const size_t lb = (size_t) RPB * (size_t) tc * (size_t) Q4_RED_FLOATS(NT) * sizeof(float);
            Q4_LAUNCH(k, dim3((unsigned) m.block0[m.n]), dim3((unsigned) NT), lb, s, m, xq, rb);
        };
        if (rows <= 512 && a[0].w.n_in >= 4096) {
            run(std::integral_constant<int, 1>{}, std::integral_constant<int, 128>{});
        } else if (rows <= 512) {
            run(std::integral_constant<int, 2>{}, std::integral_constant<int, 64>{});
        } else {
            run(std::integral_constant<int, 4>{}, std::integral_constant<int, 128>{});
        }
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void launch_i8_imma(q4g_stream_t s, const q4a_mm & a, const uint8_t * xq, uint64_t rb) {
        if (a.w.n_out <= 512 && a.T >= 512) {
            auto * k = &q4fb_gemm_i8g128_imma128x64_entry;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.w.n_out, 128), q4fb_cdiv(a.T, 64)), dim3(256u),
                      q4kf_i8g128_gemm128x64_lds, s, a, xq, rb);
        } else if (a.w.n_out <= 512) {
            auto * k = &q4fb_gemm_i8g128_imma_narrow_entry;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.w.n_out, 32), q4fb_cdiv(a.T, 64)), dim3(128u),
                      q4kf_i8g128_gemm_narrow_lds, s, a, xq, rb);
        } else {
            auto * k = &q4fb_gemm_i8g128_imma256_entry;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.w.n_out, 64), q4fb_cdiv(a.T, 128)), dim3(256u),
                      q4kf_i8g128_gemm256_lds, s, a, xq, rb);
        }
    }

    void mm_x_i8g128(const q4_launch & l, const q4a_mm & a) override {
        if (a.T <= 0) {
            return;
        }
        const q4g_stream_t s  = st(l);
        const uint64_t     rb = q4::i8g128_row_bytes(a.w.n_in);
        const uint8_t *    xq = reinterpret_cast<const uint8_t *>(a.x);
        if (a.T <= 8) {
            launch_i8_dp4a(s, a, xq, rb);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        launch_i8_imma(s, a, xq, rb);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void mm_x_i8g128_multi(const q4_launch & l, const q4a_mm * a, int n) override {
        if (n <= 0 || a[0].T <= 0) {
            return;
        }
        const q4g_stream_t s = st(l);
        q4a_mm_multi       m;
        m.n      = n;
        int rows = 0;
        for (int i = 0; i < n; ++i) {
            m.mm[i] = a[i];
            rows += a[i].w.n_out;
        }
        if (rows == 0) {
            return;
        }
        const uint64_t  rb = q4::i8g128_row_bytes(a[0].w.n_in);
        const uint8_t * xq = reinterpret_cast<const uint8_t *>(a[0].x);
        auto            run = [&](auto rpb_tag, auto nt_tag) {
            constexpr int RPB = decltype(rpb_tag)::value;
            constexpr int NT  = decltype(nt_tag)::value;
            void (*k)(const q4a_mm_multi, const uint8_t *, uint64_t) = nullptr;
            const int T = m.mm[0].T;
            int       tc = 1;
            if (T <= 1) { tc = 1; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 1>; }
            else if (T == 2) { tc = 2; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 2>; }
            else if (T == 3) { tc = 3; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 3>; }
            else if (T == 4) { tc = 4; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 4>; }
            else if (T == 5) { tc = 5; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 5>; }
            else { tc = 8; k = &q4fb_gemv_i8g128_dp4a_multi_entry<NT, RPB, 8>; }
            m.block0[0] = 0;
            for (int i = 0; i < m.n; ++i) {
                m.block0[i + 1] = m.block0[i] + (m.mm[i].w.n_out + RPB - 1) / RPB;
            }
            const size_t lb = (size_t) RPB * (size_t) tc * (size_t) Q4_RED_FLOATS(NT) * sizeof(float);
            Q4_LAUNCH(k, dim3((unsigned) m.block0[m.n]), dim3((unsigned) NT), lb, s, m, xq, rb);
        };
        if (rows <= 512 && a[0].w.n_in >= 4096) {
            run(std::integral_constant<int, 1>{}, std::integral_constant<int, 128>{});
        } else if (rows <= 512) {
            run(std::integral_constant<int, 2>{}, std::integral_constant<int, 64>{});
        } else {
            run(std::integral_constant<int, 4>{}, std::integral_constant<int, 128>{});
        }
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void down_sh_swiglu_i8(const q4_launch & l, const q4a_mm & a) override {
        if (a.T <= 0 || a.w.n_out <= 0) {
            return;
        }
        const q4g_stream_t s  = st(l);
        const unsigned     gx = q4fb_cdiv(a.w.n_out, 8);
        if (a.T == 1) {
            auto * k = &q4fb_down_sh_swiglu_dp4a_entry<1>;
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), q4kf_down_sh_swiglu_lds, s, a);
        } else if (a.T == 2) {
            auto * k = &q4fb_down_sh_swiglu_dp4a_entry<2>;
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), q4kf_down_sh_swiglu_lds, s, a);
        } else if (a.T == 3) {
            auto * k = &q4fb_down_sh_swiglu_dp4a_entry<3>;
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), q4kf_down_sh_swiglu_lds, s, a);
        } else if (a.T == 5) {
            auto * k = &q4fb_down_sh_swiglu_dp4a_entry<5>;
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), q4kf_down_sh_swiglu_lds, s, a);
        } else {
            auto * k = &q4fb_down_sh_swiglu_dp4a_entry<4>;
            Q4_LAUNCH(k, dim3(gx, q4fb_cdiv(a.T, 4), 1u), dim3(128u), q4kf_down_sh_swiglu_lds, s, a);
        }
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void bf16_to_f32(const q4_launch & l, float * dst, const uint16_t * src, uint64_t n) override {
        if (n == 0u) {
            return;
        }
        const unsigned g = (unsigned) std::min<uint64_t>(512u, (((n + 7u) >> 3) + 255u) / 256u);
        auto *         k = &q4fb_bf16_to_f32_entry;
        Q4_LAUNCH(k, dim3(g > 0u ? g : 1u), dim3(256u), 0, st(l), dst, src, n);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void mm_pair_bf16(const q4_launch & l, const q4a_mm & a0, const q4a_mm & a1) override {
        if (a0.T <= 0) {
            return;
        }
        q4a_check_gemm(a0, "gemm_bf16_pair_tc");
        q4a_check_gemm(a1, "gemm_bf16_pair_tc");
        if (a0.w.type == q4::T_F32) {
            auto * k = &q4fb_gemm_bf16_pair_tc_entry<q4::T_F32>;
            Q4_LAUNCH(k, dim3(1u, q4fb_cdiv(a0.T, 32), 1u), dim3(128u), q4kf_bf16_pair_lds, st(l), a0, a1);
        } else {
            auto * k = &q4fb_gemm_bf16_pair_tc_entry<q4::T_BF16>;
            Q4_LAUNCH(k, dim3(1u, q4fb_cdiv(a0.T, 32), 1u), dim3(128u), q4kf_bf16_pair_lds, st(l), a0, a1);
        }
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void gdn_conv_prep_fast(const q4_launch & l, const q4a_gdn & a) override {
        q4a_check_gdn(a, "conv");
        auto * k = ((a.fuse_out & 2u) != 0u) ? &q4fb_gdn_conv_prep_fast_entry<true>
                                            : &q4fb_gdn_conv_prep_fast_entry<false>;
        Q4_LAUNCH(k, dim3((unsigned) (2 * a.Hk + a.Hv), q4fb_cdiv(a.seq.T_cap, q4kf_gdn_cp_tt), 1u), dim3(128u),
                  q4kf_gdn_conv_prep_lds, st(l), a);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void gdn_conv_prep_dec(const q4_launch & l, const q4a_gdn & a) override {
        q4a_check_gdn(a, "conv");
        auto * k = &q4fb_gdn_conv_prep_dec_entry;
        Q4_LAUNCH(k, dim3((unsigned) (2 * a.Hk + a.Hv)), dim3(128u), q4kf_gdn_conv_prep_lds, st(l), a);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void gdn_scan_out_dec(const q4_launch & l, const q4a_gdn & a) override {
        q4a_check_gdn(a, "scan");
        if ((n_cu(l.dev) >= 48 || 2 * a.Hv <= n_cu(l.dev)) && a.S == 128 && a.Hv <= 64) {
            const uint64_t need = (uint64_t) 8 * (uint64_t) a.Hv * 128u + (uint64_t) 8 * (uint64_t) a.Hv * 8u +
                                  (uint64_t) a.Hv;
            float * tmp = grow_zero(gdn_dec_, gdn_decn_, l.dev, need);
            auto *  k   = &q4fb_gdn_scan_out_dec_split_entry;
            Q4_LAUNCH(k, dim3((unsigned) a.Hv, 8u, 1u), dim3(128u), q4kf_gdn_scan_out_split_lds, st(l), a, tmp);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        auto * k = &q4fb_gdn_scan_out_dec_entry;
        Q4_LAUNCH(k, dim3((unsigned) a.Hv), dim3(512u), q4kf_gdn_scan_out_lds, st(l), a);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void mm_x_bf16(const q4_launch & l, const q4a_mm & a) override {
        if (a.T <= 0) {
            return;
        }
        const q4g_stream_t s = st(l);
        if (a.w.type == q4::T_I8G128) {
            const uint64_t rb = q4::i8g128_row_bytes(a.w.n_in);
            uint8_t *      xq = reinterpret_cast<uint8_t *>(q8_buf(l.dev, ((uint64_t) a.T * rb + 3u) >> 2));
            auto *         kq = &q4fb_quant_x_i8g128_entry<true>;
            Q4_LAUNCH(kq, dim3((unsigned) (a.w.n_in >> 7), q4fb_cdiv(a.T, 8), 1u), dim3(256u), 0, s, a.x, a.ldx, a.T,
                      a.w.n_in, xq, rb, a.cols);
            launch_i8_imma(s, a, xq, rb);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (a.w.n_out <= 4) {
            q4a_check_gemm(a, "gemm_small_n_x16");
            auto * k = &q4fb_gemm_small_n_entry<q4::T_BF16, 4, true>;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.T, 2)), dim3(128u), 0, s, a);
        } else if (a.T >= 128 && a.w.n_out >= 64) {
            q4a_check_gemm(a, "gemm_bf16_tc256_x16");
            auto * k = &q4fb_gemm_bf16_tc256_entry<q4::T_BF16, true>;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.w.n_out, 64), q4fb_cdiv(a.T, 128)), dim3(256u), q4kf_bf16_gemm256_lds, s, a);
        } else {
            q4a_check_gemm(a, "gemm_bf16_tc_x16");
            auto * k = &q4fb_gemm_bf16_tc_entry<q4::T_BF16, 64, true>;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.w.n_out, 64), q4fb_cdiv(a.T, 64)), dim3(128u), q4kf_bf16_gemm_lds, s, a);
        }
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void hc_up_mix(const q4_launch & l, const q4a_hc_up_mix & a) override {
        if (a.T <= 0 || a.E <= 0) {
            return;
        }
        const q4g_stream_t s = st(l);
        if (a.up.type == q4::T_I8G128) {
            if (a.T <= 8) {
                if (a.xn_bf16 == 2u && a.n_lo == 256 && a.hc == 4) {
                    const unsigned gx4 = q4fb_cdiv(a.E, 4);
                    if (a.T == 1) {
                        auto * k = &q4fb_hc_up_mix_mv_i8g128_dp4a_entry<1>;
                        Q4_LAUNCH(k, dim3(gx4, 1u, 1u), dim3(128u), q4kf_hc_up_dp4a_lds, s, a);
                    } else if (a.T == 2) {
                        auto * k = &q4fb_hc_up_mix_mv_i8g128_dp4a_entry<2>;
                        Q4_LAUNCH(k, dim3(gx4, 1u, 1u), dim3(128u), q4kf_hc_up_dp4a_lds, s, a);
                    } else if (a.T == 3) {
                        auto * k = &q4fb_hc_up_mix_mv_i8g128_dp4a_entry<3>;
                        Q4_LAUNCH(k, dim3(gx4, 1u, 1u), dim3(128u), q4kf_hc_up_dp4a_lds, s, a);
                    } else if (a.T == 5) {
                        auto * k = &q4fb_hc_up_mix_mv_i8g128_dp4a_entry<5>;
                        Q4_LAUNCH(k, dim3(gx4, 1u, 1u), dim3(128u), q4kf_hc_up_dp4a_lds, s, a);
                    } else {
                        auto * k = &q4fb_hc_up_mix_mv_i8g128_dp4a_entry<4>;
                        Q4_LAUNCH(k, dim3(gx4, q4fb_cdiv(a.T, 4), 1u), dim3(128u), q4kf_hc_up_dp4a_lds, s, a);
                    }
                } else {
                    const unsigned gx = q4fb_cdiv(a.E, 8);
                    if (a.T == 1) {
                        auto * k = &q4fb_hc_up_mix_mv_i8g128_entry<1>;
                        Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), 0, s, a);
                    } else if (a.T == 2) {
                        auto * k = &q4fb_hc_up_mix_mv_i8g128_entry<2>;
                        Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), 0, s, a);
                    } else if (a.T == 3) {
                        auto * k = &q4fb_hc_up_mix_mv_i8g128_entry<3>;
                        Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), 0, s, a);
                    } else if (a.T == 5) {
                        auto * k = &q4fb_hc_up_mix_mv_i8g128_entry<5>;
                        Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), 0, s, a);
                    } else {
                        auto * k = &q4fb_hc_up_mix_mv_i8g128_entry<4>;
                        Q4_LAUNCH(k, dim3(gx, q4fb_cdiv(a.T, 4), 1u), dim3(128u), 0, s, a);
                    }
                }
            } else {
                const uint64_t rb = q4::i8g128_row_bytes(a.n_lo);
                uint8_t *      lq = reinterpret_cast<uint8_t *>(q8_buf(l.dev, ((uint64_t) a.T * rb + 3u) >> 2));
                auto *         kq = &q4fb_quant_x_i8g128_entry<false>;
                Q4_LAUNCH(kq, dim3((unsigned) (a.n_lo >> 7), q4fb_cdiv(a.T, 8), 1u), dim3(256u), 0, s, a.lo, a.n_lo,
                          a.T, a.n_lo, lq, rb, static_cast<const int32_t *>(nullptr));
                if (a.n_lo == 256 && a.hc == 4) {
                    if (a.xn_bf16 == 2u) {
                        auto * k = &q4fb_hc_up_mix_i8g128_n256_entry<2>;
                        Q4_LAUNCH(k, dim3(q4fb_cdiv(a.E, 64), q4fb_cdiv(a.T, 64), 1u), dim3(256u),
                                  q4kf_i8g128_hc_up_n256_lds, s, a, lq, rb);
                    } else if (a.xn_bf16 == 1u) {
                        auto * k = &q4fb_hc_up_mix_i8g128_n256_entry<1>;
                        Q4_LAUNCH(k, dim3(q4fb_cdiv(a.E, 64), q4fb_cdiv(a.T, 64), 1u), dim3(256u),
                                  q4kf_i8g128_hc_up_n256_lds, s, a, lq, rb);
                    } else {
                        auto * k = &q4fb_hc_up_mix_i8g128_n256_entry<0>;
                        Q4_LAUNCH(k, dim3(q4fb_cdiv(a.E, 64), q4fb_cdiv(a.T, 64), 1u), dim3(256u),
                                  q4kf_i8g128_hc_up_n256_lds, s, a, lq, rb);
                    }
                } else if (a.xn_bf16 == 2u) {
                    auto * k = &q4fb_hc_up_mix_i8g128_imma256_entry<2>;
                    Q4_LAUNCH(k, dim3(q4fb_cdiv(a.E, 64), q4fb_cdiv(a.T, 128), 1u), dim3(256u), q4kf_i8g128_hc_up_lds,
                              s, a, lq, rb);
                } else if (a.xn_bf16 == 1u) {
                    auto * k = &q4fb_hc_up_mix_i8g128_imma256_entry<1>;
                    Q4_LAUNCH(k, dim3(q4fb_cdiv(a.E, 64), q4fb_cdiv(a.T, 128), 1u), dim3(256u), q4kf_i8g128_hc_up_lds,
                              s, a, lq, rb);
                } else {
                    auto * k = &q4fb_hc_up_mix_i8g128_imma256_entry<0>;
                    Q4_LAUNCH(k, dim3(q4fb_cdiv(a.E, 64), q4fb_cdiv(a.T, 128), 1u), dim3(256u), q4kf_i8g128_hc_up_lds,
                              s, a, lq, rb);
                }
            }
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (a.T <= 8) {
            auto launch_mv = [&](auto tag) {
                constexpr uint32_t TY = decltype(tag)::value;
                const unsigned     gx = q4fb_cdiv(a.E, 4);
                if (a.T == 1) {
                    auto * k = &q4fb_hc_up_mix_mv_entry<TY, 1>;
                    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), 0, s, a);
                } else if (a.T == 2) {
                    auto * k = &q4fb_hc_up_mix_mv_entry<TY, 2>;
                    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), 0, s, a);
                } else if (a.T == 3) {
                    auto * k = &q4fb_hc_up_mix_mv_entry<TY, 3>;
                    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), 0, s, a);
                } else {
                    auto * k = &q4fb_hc_up_mix_mv_entry<TY, 4>;
                    Q4_LAUNCH(k, dim3(gx, q4fb_cdiv(a.T, 4), 1u), dim3(128u), 0, s, a);
                }
            };
            if (a.up.type == q4::T_BF16) {
                launch_mv(std::integral_constant<uint32_t, q4::T_BF16>{});
            } else {
                launch_mv(std::integral_constant<uint32_t, q4::T_F32>{});
            }
        } else if (a.T >= 128) {
            if (a.xn_bf16 != 0u) {
                auto * k = &q4fb_hc_up_mix_tc256_entry<true>;
                Q4_LAUNCH(k, dim3(q4fb_cdiv(a.E, 64), q4fb_cdiv(a.T, 128), 1u), dim3(256u), q4kf_hc_up_mix256_lds, s, a);
            } else {
                auto * k = &q4fb_hc_up_mix_tc256_entry<false>;
                Q4_LAUNCH(k, dim3(q4fb_cdiv(a.E, 64), q4fb_cdiv(a.T, 128), 1u), dim3(256u), q4kf_hc_up_mix256_lds, s, a);
            }
        } else {
            if (a.xn_bf16 != 0u) {
                auto * k = &q4fb_hc_up_mix_tc_entry<true>;
                Q4_LAUNCH(k, dim3(q4fb_cdiv(a.E, 64), q4fb_cdiv(a.T, 64), 1u), dim3(128u), q4kf_hc_up_mix_lds, s, a);
            } else {
                auto * k = &q4fb_hc_up_mix_tc_entry<false>;
                Q4_LAUNCH(k, dim3(q4fb_cdiv(a.E, 64), q4fb_cdiv(a.T, 64), 1u), dim3(128u), q4kf_hc_up_mix_lds, s, a);
            }
        }
        Q4G_CHECK(Q4G(GetLastError)());
    }

    bool fitq_repack_supported(int dev) const override {
        return any_fast_ && is_sm80(dev);
    }

    bool fitq_rot_a8_supported(int dev) const override {
        return any_fast_ && is_sm80(dev);
    }

    void fitq_rot_a8(const q4_launch & l, const q4_wdesc & w, const float * x, int32_t ldx, int32_t T,
                     float * xq_buf) override {
        if (!fitq_rot_a8_supported(l.dev) || xq_buf == nullptr || T <= 0) {
            return;
        }
        q4g_fitq_imma_rot_a8(st(l), w, x, ldx, T, xq_buf);
    }

    bool host_signal_supported(int dev) const override {
        (void) dev;
#if defined(Q4_GPU_CUDA)
        return true;
#else
        return false;
#endif
    }

    void host_signal(const q4_launch & l, uint32_t * flag_dev, uint32_t val) override {
        if (flag_dev == nullptr) {
            return;
        }
        auto * k = &q4fb_signal_entry;
        Q4_LAUNCH(k, dim3(1u), dim3(1u), 0, st(l), reinterpret_cast<volatile uint32_t *>(flag_dev), val);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void fitq_repack_batch(int dev, const q4_fitq_repack_job * jobs, size_t n_jobs) override {
        if (n_jobs == 0 || !fitq_repack_supported(dev)) {
            return;
        }
        const size_t tmp_bytes = 16u << 20;
        void *       tmp       = alloc(dev, tmp_bytes, q4_mem::device);
        const q4_launch l{ dev, q4_queue_compute };
        try {
            const q4g_stream_t s = st(l);
            for (size_t i = 0; i < n_jobs; ++i) {
                q4g_fitq_repack_inplace(s, jobs[i].payload, tmp, tmp_bytes, jobs[i].N, jobs[i].K, jobs[i].code);
            }
            sync(l);
        } catch (...) {
            try {
                release(dev, tmp, q4_mem::device);
            } catch (...) {
            }
            throw;
        }
        release(dev, tmp, q4_mem::device);
    }

    void fb(const q4_launch & l, const q4a_fb & a) override {
        pf_span pf(*this, l, PF_FB, a.T > 8 || a.seq.T_cap > 8);
        if (a.T <= 0 && (a.seq.step == nullptr || a.seq.T_cap <= 0)) {
            return;
        }
        const q4g_stream_t s = st(l);
        if (a.T > 0 && any_fast_ && a.op == q4fb_hc_mix && (a.n & 3) == 0) {
            auto * k = &q4fb_hc_mix_fast_entry;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.n >> 2, 256), (unsigned) a.T, 1u), dim3(256u), 0, s, a.a, a.b, a.y, a.alpha,
                      a.n, a.hc);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (a.T > 0 && any_fast_ && a.op == q4fb_hc_combine && (a.n & 3) == 0) {
            auto * k = &q4fb_hc_combine_fast_entry;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.n >> 2, 256), (unsigned) ((int64_t) a.T * a.hc), 1u), dim3(256u), 0, s, a.a,
                      a.b, a.y, a.n, a.hc);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (a.T > 0 && any_fast_ && a.op == q4fb_ple_gate && a.T * a.hc > 0) {
            auto * k = &q4fb_ple_gate_fast_entry;
            Q4_LAUNCH(k, dim3((unsigned) (a.T * a.hc)), dim3(256u), 64u, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (a.T > 0 && a.op == q4fb_qsa_topk) {
            auto * k = &q4fb_qsa_topk_fast_entry;
            Q4_LAUNCH(k, dim3((unsigned) a.T), dim3(512u), q4kf_topk_lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (a.T >= 16 && any_fast_ && a.op == q4fb_qsa_score && is_sm80(l.dev) && a.kv.kv_type == q4a_kv_f16 &&
            a.kv.hd == 128 && a.n == 4) {
            auto * k = &q4fb_qsa_score_tc_entry;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.ldy, 64), q4fb_cdiv(a.T, 16), 1u), dim3(128u), q4kf_qsa_score_tc_lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (a.T > 0 && any_fast_ && a.op == q4fb_qsa_score && (size_t) a.n * (size_t) a.kv.hd * sizeof(float) <= 16384u) {
            auto *       k  = &q4fb_qsa_score_fast_entry;
            const size_t lb = (size_t) a.n * (size_t) a.kv.hd * sizeof(float);
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.ldy, 16), (unsigned) a.T, 1u), dim3(256u), lb, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (a.T > 0 && any_fast_ && a.op == q4fb_attn && a.kv.hd <= 512 && a.nkv > 0 && (a.nh % a.nkv) == 0) {
            const int grp      = a.nh / a.nkv;
            const int max_keep = a.idx != nullptr ? (a.n_top * a.kp + a.kp) : (a.n0 + a.T);
            const int ncu      = n_cu(l.dev);
            const bool use_tc  = is_sm80(l.dev) && a.kv.hd == 256 && a.kv.kv_type == q4a_kv_f16 && grp <= 16;
            q4a_attn_fast fa{};
            fa.fb = a;
            if (use_tc) {
                const int fa2_base = ((a.T + 7) / 8) * a.nkv;
                if (fa2_ok(l.dev) && grp <= 8 && a.T >= 16 && fa2_base >= ncu) {
                    if (a.idx == nullptr) {
                        fa.ns    = 1;
                        fa.n_hg  = 1;
                        fa.bq    = 8;
                        auto * k = &q4fb_attn_tc_fa2_entry;
                        Q4_LAUNCH(k, dim3(1u, (unsigned) fa2_base, 1u), dim3(128u), q4kf_tc_fa2_dense_lds, s, fa);
                        Q4G_CHECK(Q4G(GetLastError)());
                        return;
                    }
                    const int max_p = (a.n0 + a.T - 1) / 4 + 1;
                    if (a.step == nullptr && a.kp == 4 && (a.kv.page_cells % 4) == 0 && a.n_top <= 512 &&
                        max_p <= 32768) {
                        const int max_u = std::min<int>(max_p, 8 * a.n_top + 8);
                        fa.ns           = max_u;
                        fa.n_hg         = 1;
                        fa.bq           = 8;
                        fa.part_o       = grow(att_p_, att_pn_, l.dev, (uint64_t) fa2_base * (uint64_t) max_u);
                        auto * k        = &q4fb_attn_tc_fa2_qsa_entry;
                        Q4_LAUNCH(k, dim3(1u, (unsigned) fa2_base, 1u), dim3(128u), q4kf_tc_fa2_qsa_lds, s, fa);
                        Q4G_CHECK(Q4G(GetLastError)());
                        return;
                    }
                }
                const int bq16_base = ((a.T + 15) / 16) * a.nkv;
                if (bq16_ok(l.dev) && grp <= 8 && a.T >= 16 && bq16_base >= ncu &&
                    (a.idx == nullptr ||
                     (a.step == nullptr && a.n_top <= 64 && a.kp > 0 && ((a.n0 + a.T - 1) / a.kp + 1) <= 8192))) {
                    fa.ns           = 1;
                    fa.n_hg         = 1;
                    fa.bq           = 16;
                    auto *       k  = &q4fb_attn_tc_bq16_entry;
                    const size_t lb = a.idx != nullptr ? q4kf_tc_bq16_qsa_lds : q4kf_tc_bq16_dense_lds;
                    Q4_LAUNCH(k, dim3(1u, (unsigned) bq16_base, 1u), dim3(512u), lb, s, fa);
                    Q4G_CHECK(Q4G(GetLastError)());
                    return;
                }
                const int bq4_base = ((a.T + 3) / 4) * a.nkv;
                if (grp <= 8 && a.T >= 4 && bq4_base >= ncu &&
                    (a.idx == nullptr || (a.n_top <= 512 && a.kp > 0))) {
                    fa.ns          = 1;
                    fa.n_hg        = 1;
                    fa.bq          = 4;
                    auto *       k = &q4fb_attn_tc_bq4_entry;
                    const size_t lb = a.idx != nullptr ? q4kf_tc_bq4_qsa_lds : q4kf_tc_bq4_dense_lds;
                    Q4_LAUNCH(k, dim3(1u, (unsigned) bq4_base, 1u), dim3(256u), lb, s, fa);
                    Q4G_CHECK(Q4G(GetLastError)());
                    return;
                }
                const int bq     = (a.idx == nullptr && grp <= 8 && a.T >= 2) ? 2 : 1;
                const int tb_cnt = (a.T + bq - 1) / bq;
                const int base   = tb_cnt * a.nkv;
                int       ns     = 1;
                if (base < ncu && ((a.step != nullptr && a.T <= 8) || max_keep > 64)) {
                    const int target = (2 * ncu + base - 1) / base;
                    const int cap_k  = (a.step != nullptr && a.T <= 8) ? q4_attn_ns_bucket(max_keep)
                                                                       : ((max_keep + 63) / 64);
                    ns               = target < cap_k ? target : cap_k;
                    if (ns > 64) {
                        ns = 64;
                    }
                    if (ns < 1) {
                        ns = 1;
                    }
                }
                fa.ns   = ns;
                fa.n_hg = 1;
                fa.bq   = bq;
                if (ns > 1) {
                    const uint64_t o_n  = (uint64_t) a.T * (uint64_t) a.nh * (uint64_t) ns * (uint64_t) a.kv.hd;
                    const uint64_t m_n  = (uint64_t) a.T * (uint64_t) a.nh * (uint64_t) ns * 2u;
                    const uint64_t need = a.T <= 8 ? std::max<uint64_t>(o_n + m_n, (uint64_t) 8 * (uint64_t) a.nh * 64u *
                                                                                       ((uint64_t) a.kv.hd + 2u))
                                                   : (o_n + m_n);
                    float *        buf  = grow(att_p_, att_pn_, l.dev, need);
                    fa.part_o           = buf;
                    fa.part_ml          = buf + o_n;
                }
                auto * k = &q4fb_attn_tc_entry;
                Q4_LAUNCH(k, dim3((unsigned) ns, (unsigned) base, 1u), dim3(128u), q4kf_tc_lds, s, fa);
                if (ns > 1) {
                    auto * m = &q4fb_attn_merge_fast_entry;
                    Q4_LAUNCH(m, dim3((unsigned) (a.T * a.nh)), dim3(256u), 320u, s, fa);
                }
            } else {
                const int n_hg = (grp + 7) / 8;
                const int base = a.T * a.nkv * n_hg;
                int       ns   = 1;
                if (base < ncu && ((a.step != nullptr && a.T <= 8) || max_keep > 32)) {
                    const int target = (2 * ncu + base - 1) / base;
                    const int cap_k  = (a.step != nullptr && a.T <= 8) ? q4_attn_ns_bucket(max_keep)
                                                                       : ((max_keep + 31) / 32);
                    ns               = target < cap_k ? target : cap_k;
                    if (ns > 64) {
                        ns = 64;
                    }
                    if (ns < 1) {
                        ns = 1;
                    }
                }
                fa.ns   = ns;
                fa.n_hg = n_hg;
                fa.bq   = 1;
                if (ns > 1) {
                    const uint64_t o_n  = (uint64_t) a.T * (uint64_t) a.nh * (uint64_t) ns * (uint64_t) a.kv.hd;
                    const uint64_t m_n  = (uint64_t) a.T * (uint64_t) a.nh * (uint64_t) ns * 2u;
                    const uint64_t need = a.T <= 8 ? std::max<uint64_t>(o_n + m_n, (uint64_t) 8 * (uint64_t) a.nh * 64u *
                                                                                       ((uint64_t) a.kv.hd + 2u))
                                                   : (o_n + m_n);
                    float *        buf  = grow(att_p_, att_pn_, l.dev, need);
                    fa.part_o           = buf;
                    fa.part_ml          = buf + o_n;
                }
                const size_t lb = (size_t) 8 * (size_t) a.kv.hd * 4u + 1280u;
                if (a.kv.hd <= 256) {
                    auto * k = &q4fb_attn_split_fast_entry<1>;
                    Q4_LAUNCH(k, dim3((unsigned) ns, (unsigned) base, 1u), dim3(256u), lb, s, fa);
                } else {
                    auto * k = &q4fb_attn_split_fast_entry<2>;
                    Q4_LAUNCH(k, dim3((unsigned) ns, (unsigned) base, 1u), dim3(256u), lb, s, fa);
                }
                if (ns > 1) {
                    auto * m = &q4fb_attn_merge_fast_entry;
                    Q4_LAUNCH(m, dim3((unsigned) (a.T * a.nh)), dim3(256u), 320u, s, fa);
                }
            }
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        q4fb_launch(s, a);
    }


    void mm(const q4_launch & l, const q4a_mm & a) override {
        const q4g_stream_t s = st(l);
        if (a.T <= 0 || a.w.n_out == 0) {
            return;
        }
        if (q4::is_fitq_type(a.w.type)) {  // gpu/q4g_fitq.cu: its own input transform, product and output transform
            if (any_fast_ && is_sm80(l.dev) && q4g_fitq_can_imma(a)) {
                const int ks = q4g_fitq_imma_slices(a, n_cu(l.dev));
                uint64_t  nx = 0, nz = 0;
                q4g_fitq_imma_scratch(a, ks, &nx, &nz);
                float * xb = grow(fq_x_, fq_xn_, l.dev, nx);
                float * zb = grow_zero(fq_z_, fq_zn_, l.dev, nz);
                q4g_fitq_imma_mm(s, a, ks, xb, zb);
                return;
            }
            const int ks = q4g_fitq_slices(a, n_cu(0));  // (the first device's: another device's share sums alike)
            uint64_t  nx = 0, np = 0;
            q4g_fitq_scratch(a, ks, &nx, &np);
            float *   xh = grow(fq_x_, fq_xn_, l.dev, nx);
            float *   pt = np > 0 ? grow(fq_p_, fq_pn_, l.dev, np) : nullptr;
            q4g_fitq_mm(s, a, ks, xh, pt);
            return;
        }
        if (q4::is_exl3_type(a.w.type)) {  // gpu/q4g_exl3.cu: its own input transform, product and output transform
            const int ks = q4g_exl3_slices(a, n_cu(0));
            float *   xh = grow(x3_x_, x3_xn_, l.dev, (uint64_t) 8 * (uint64_t) a.w.n_in);
            float *   pt = ks > 1 ? grow(x3_p_, x3_pn_, l.dev, (uint64_t) ks * 8 * (uint64_t) a.w.n_out) : nullptr;
            q4g_exl3_mm(s, a, ks, xh, pt);
            return;
        }
        if (any_fast_ && a.tiles == nullptr && a.w.type == q4::T_I8G128) {
            if (a.T > 8 && a.w.n_out <= 4 && a.cols == nullptr) {
                const unsigned grid = q4fb_cdiv(a.T, 2);  // safe for wave32 (4 warps) and wave64 (2 warps)
                auto *         k    = &q4fb_gemm_i8g128_small_n_entry<4>;
                Q4_LAUNCH(k, dim3(grid), dim3(128u), 0, s, a);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
            const uint64_t rb = q4::i8g128_row_bytes(a.w.n_in);
            uint8_t *      xq = reinterpret_cast<uint8_t *>(q8_buf(l.dev, ((uint64_t) a.T * rb + 3u) >> 2));
            auto *         kq = &q4fb_quant_x_i8g128_entry<false>;
            Q4_LAUNCH(kq, dim3((unsigned) (a.w.n_in >> 7), q4fb_cdiv(a.T, 8), 1u), dim3(256u), 0, s, a.x, a.ldx, a.T,
                      a.w.n_in, xq, rb, a.cols);
            if (a.T > 8 && is_sm80(l.dev)) {
                launch_i8_imma(s, a, xq, rb);
            } else {
                launch_i8_dp4a(s, a, xq, rb);
            }
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (any_fast_ && a.tiles == nullptr && (a.w.type == q4::T_BF16 || a.w.type == q4::T_F32)) {
            if (a.T > 8 && a.w.n_out <= 16 && a.cols == nullptr) {
                q4a_check_gemm(a, "gemm_small_n");
                const unsigned grid = q4fb_cdiv(a.T, 2);  // safe for wave32 (4 warps) and wave64 (2 warps)
                if (a.w.type == q4::T_BF16) {
                    if (a.w.n_out <= 4) {
                        auto * k = &q4fb_gemm_small_n_entry<q4::T_BF16, 4>;
                        Q4_LAUNCH(k, dim3(grid), dim3(128u), 0, s, a);
                    } else {
                        auto * k = &q4fb_gemm_small_n_entry<q4::T_BF16, 16>;
                        Q4_LAUNCH(k, dim3(grid), dim3(128u), 0, s, a);
                    }
                } else {
                    if (a.w.n_out <= 4) {
                        auto * k = &q4fb_gemm_small_n_entry<q4::T_F32, 4>;
                        Q4_LAUNCH(k, dim3(grid), dim3(128u), 0, s, a);
                    } else {
                        auto * k = &q4fb_gemm_small_n_entry<q4::T_F32, 16>;
                        Q4_LAUNCH(k, dim3(grid), dim3(128u), 0, s, a);
                    }
                }
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
            if (a.T > 8 && a.w.type == q4::T_BF16 && is_sm80(l.dev)) {
                q4a_check_gemm(a, "gemm_bf16_tc");
                if (a.T >= 128 && a.w.n_out >= 64) {
                    auto * k = &q4fb_gemm_bf16_tc256_entry<q4::T_BF16, false>;
                    Q4_LAUNCH(k, dim3(q4fb_cdiv(a.w.n_out, 64), q4fb_cdiv(a.T, 128)), dim3(256u), q4kf_bf16_gemm256_lds,
                              s, a);
                } else if (a.w.n_out <= 256 && a.w.n_in < 4096) {
                    auto * k = &q4fb_gemm_bf16_tc_entry<q4::T_BF16, 32, false>;
                    Q4_LAUNCH(k, dim3(q4fb_cdiv(a.w.n_out, 32), q4fb_cdiv(a.T, 64)), dim3(128u), q4kf_bf16_gemm32_lds,
                              s, a);
                } else {
                    auto * k = &q4fb_gemm_bf16_tc_entry<q4::T_BF16, 64, false>;
                    Q4_LAUNCH(k, dim3(q4fb_cdiv(a.w.n_out, 64), q4fb_cdiv(a.T, 64)), dim3(128u), q4kf_bf16_gemm_lds,
                              s, a);
                }
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
            if (a.T <= 8) {
                q4a_check_mm(a, "gemv_dense_fast");
                if (a.w.type == q4::T_BF16) {
                    q4fb_gemv_dense_t<q4::T_BF16>(s, a);
                } else {
                    q4fb_gemv_dense_t<q4::T_F32>(s, a);
                }
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
        }
        // a prompt (T > 8) of a type G4's GEMM takes: the canonical GEMM (bit for bit the GEMV's column), or, for a
        // class the fast mask lets through and from the size on where it wins, the matrix-unit body (4.3).
        const int  gemm_k = gemm_env();
        if (gemm_k != 4 && a.T > 8 && a.cols == nullptr && a.tiles == nullptr && q4g_gemm_supported(a.w.type)) {
#if defined(Q4_GPU_HIP)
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
        if (a.tiles != nullptr && a.cols != nullptr && q4g_gemm_supported(a.w.type)) {
            pf_span pf(*this, l, PF_GEMM_GROUP, true);
            const int g = gemm_env();
#if defined(Q4_GPU_HIP)
            if (prompt_fast_ && gemmtc_ && g == 0 && a.T >= 2048 && q4g_pf_tc_supported()) {
                const int64_t       ldk = (a.w.n_in + 31) & ~31;
                const q4g_tc_bufs & tb =
                    tc_buf(l.dev, 0, (uint64_t) a.T * (uint64_t) ldk, 0, (uint64_t) a.T, 0, false);
                q4g_pf_tc(s, a, tb);
                return;
            }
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
        if (decmm_ && fast_ && fast_cls_ != q4fast_head && a.w.type == q4::T_Q8_0 && q4g_dec_mm_supported(a)) {
            q4g_dec_mm(s, a);
            return;
        }
        canonical = a.w.type == q4::T_Q8_0;  // the direct FP32 decoder is faster than staged integer codes on AMD
#endif
        if (!canonical && decmm_ && fast_ && (fast_cls_ != q4fast_head || (a.w.type == q4::T_Q4_K && a.T > 1)) && q4g_dec_mm_supported(a)) {
            q4g_dec_mm(s, a);
            return;
        }
        const bool gfast = !canonical && fast_ && a.cols == nullptr && a.w.n_in % 32 == 0 &&
                           q4g_gemv_fast_supported(a.w.type);
        const bool fast = !canonical && !gfast && fast_ && a.cols == nullptr && a.w.n_in % 32 == 0 &&
                          q4g_gemv_q8_supported(a.w.type);
        const bool xfast = !canonical && gdnx_ && any_fast_ && !gfast && !fast && fast_cls_ == q4fast_gdn &&
                           a.cols == nullptr && a.w.n_in % 32 == 0 && q4g_gemv_exact_supported(a.w.type);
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
        if (any_fast_ && a != nullptr && n >= 2 && n <= 4 && a[0].T > 8 && is_sm80(l.dev)) {
            q4a_mm i8_jobs[4];
            int    ni8 = 0;
            for (int i = 0; i < n; ++i) {
                if (a[i].w.type == q4::T_I8G128 && a[i].T == a[0].T && a[i].x == a[0].x && a[i].ldx == a[0].ldx &&
                    a[i].w.n_in == a[0].w.n_in && a[i].cols == nullptr && a[i].tiles == nullptr &&
                    a[i].w.experts == nullptr && a[i].w.n_out > 4 && ni8 < 4) {
                    i8_jobs[ni8++] = a[i];
                }
            }
            if (ni8 > 1) {
                const q4g_stream_t s  = st(l);
                const uint64_t     rb = q4::i8g128_row_bytes(i8_jobs[0].w.n_in);
                uint8_t *          xq = reinterpret_cast<uint8_t *>(q8_buf(l.dev, ((uint64_t) i8_jobs[0].T * rb + 3u) >> 2));
                auto *             kq = &q4fb_quant_x_i8g128_entry<false>;
                Q4_LAUNCH(kq, dim3((unsigned) (i8_jobs[0].w.n_in >> 7), q4fb_cdiv(i8_jobs[0].T, 8), 1u), dim3(256u), 0,
                          s, i8_jobs[0].x, i8_jobs[0].ldx, i8_jobs[0].T, i8_jobs[0].w.n_in, xq, rb,
                          static_cast<const int32_t *>(nullptr));
                for (int i = 0; i < ni8; ++i) {
                    launch_i8_imma(s, i8_jobs[i], xq, rb);
                }
                Q4G_CHECK(Q4G(GetLastError)());
                for (int i = 0; i < n; ++i) {
                    if (!(a[i].w.type == q4::T_I8G128 && a[i].T == a[0].T && a[i].x == a[0].x && a[i].ldx == a[0].ldx &&
                          a[i].w.n_in == a[0].w.n_in && a[i].cols == nullptr && a[i].tiles == nullptr &&
                          a[i].w.experts == nullptr && a[i].w.n_out > 4)) {
                        mm(l, a[i]);
                    }
                }
                return;
            }
        }
        if (any_fast_ && a != nullptr && n >= 2 && n <= 4 && a[0].T >= 1 && a[0].T <= 8) {
            q4a_mm i8_jobs[4];
            int    ni8 = 0;
            for (int i = 0; i < n; ++i) {
                if (a[i].w.type == q4::T_I8G128 && a[i].T == a[0].T && a[i].cols == nullptr &&
                    a[i].tiles == nullptr && a[i].w.experts == nullptr && a[i].w.n_out > 0 && ni8 < 4) {
                    i8_jobs[ni8++] = a[i];
                }
            }
            if (ni8 > 1) {
                launch_i8_dp4a_multi(st(l), l.dev, i8_jobs, ni8);
                for (int i = 0; i < n; ++i) {
                    if (a[i].w.type != q4::T_I8G128) {
                        mm(l, a[i]);
                    }
                }
                return;
            }
        }
        if (a != nullptr && n >= 2 && n <= 4 && a[0].T >= 1 && a[0].T <= 8 &&
            (a[0].w.type == q4::T_BF16 || a[0].w.type == q4::T_F32)) {
            bool same = true;
            for (int i = 0; i < n && same; ++i) {
                same = a[i].T == a[0].T && a[i].cols == nullptr && a[i].tiles == nullptr &&
                       a[i].w.type == a[0].w.type && a[i].w.experts == nullptr && a[i].w.n_out > 0;
            }
            if (same) {
                if (any_fast_) {
                    q4fb_gemv_dense_multi(st(l), a, n);
                    return;
                }
                q4g_gemv_multi(st(l), a, n);
                return;
            }
        }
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
            bool canon = a != nullptr && n >= 2 && n <= 4 && (!fast_ || !q4g_gemv_q8_supported(a[0].w.type));
            for (int i = 0; i < n && canon; ++i) {
                canon = a[i].T >= 1 && a[i].T <= 8 && a[i].cols == nullptr && a[i].tiles == nullptr &&
                        a[i].w.type == a[0].w.type && a[i].T == a[0].T && !q4::is_fitq_type(a[i].w.type) &&
                        !q4::is_exl3_type(a[i].w.type) && a[i].w.experts == nullptr && a[i].w.n_out > 0 &&
                        q4g_gemv_supported(a[i].w.type);
            }
            if (canon) {
                q4g_gemv_multi(st(l), a, n);
                return;
            }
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
        if (any_fast_ && a.rows > 0) {
            q4a_check_norm(a);
            const q4g_stream_t s = st(l);
            if (a.rows <= 64 && a.n >= 256) {
                auto * k = &q4fb_norm_fast_entry<256, 1>;
                Q4_LAUNCH(k, dim3((unsigned) a.rows), dim3(256u), 64u, s, a);
            } else {
                auto * k = &q4fb_norm_fast_entry<256, 8>;
                Q4_LAUNCH(k, dim3(q4fb_cdiv(a.rows, 8)), dim3(256u), 512u, s, a);
            }
            Q4G_CHECK(Q4G(GetLastError)());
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
        if (q4f_quantised(ty)) {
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
        g.y   = a.act;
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
        q4a_elem e{};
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
        if (q4f_quantised(a.down.type)) {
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
        if (any_fast_ && (a.n_embd & 3) == 0 && a.n_embd <= 2048) {
            q4a_check_ple(a);
            auto * k = &q4fb_ple_gate_g10_fast_entry;
            Q4_LAUNCH(k, dim3((unsigned) ((int64_t) a.seq.T_cap * a.hc)), dim3(256u), 64u, st(l), a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        q4g_ple_gate(st(l), a);
    }
    void ple_conv(const q4_launch & l, const q4a_ple & a) override {
        pf_span pf(*this, l, PF_PLE, a.seq.T_cap > 8);
        if (any_fast_ && a.seq.T_cap > 8 && a.st.win == nullptr && (((int64_t) a.hc * a.n_embd) & 3) == 0) {
            q4a_check_ple_conv(a);
            const q4g_stream_t s  = st(l);
            const int64_t      d  = (int64_t) a.hc * a.n_embd;
            auto *             kc = &q4fb_ple_conv_g10_fast_entry;
            Q4_LAUNCH(kc, dim3(q4fb_cdiv(d >> 2, 256), q4fb_cdiv(a.seq.T_cap, 8), 1u), dim3(256u), 0, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            auto * kh = &q4fb_ple_hist_g10_fast_entry;
            Q4_LAUNCH(kh, dim3(q4fb_cdiv(d, 256)), dim3(256u), 0, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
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
        if (q4g_nv_only && prompt_fast_ && gemmtc_ && a.seq.T_cap > 8 && a.st.win == nullptr &&
            a.snap_base == nullptr && q4g_gdn_wy_tc_supported(a)) {
            const uint64_t per_ch  = (uint64_t) a.Hv * q4a_gdn_wy_block(a.S);
            const uint64_t need_f  = q4a_gdn_wy_floats(a.Hv, a.S, a.seq.T_cap);
            const uint64_t req_w   = std::min<uint64_t>(need_f * 2u, 32ULL << 20);
            const q4g_tc_bufs & tb = tc_buf(l.dev, req_w, 0, 0, 0, 0, false);
            const uint64_t cap_f   = tb.cap_w16 / 2u;
            if (cap_f >= per_ch) {
                q4g_gdn_wy_tc(st(l), a, reinterpret_cast<float *>(tb.w16), cap_f);
                return;
            }
        }
        q4g_gdn_scan(st(l), a);
    }
    void gdn_wy(const q4_launch & l, const q4a_gdn & a) override {
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        q4a_gdn c = a;
        if (c.wy == nullptr) {
            const uint64_t need = q4a_gdn_wy_floats(c.Hv, c.S, c.seq.T_cap);
            c.wy                = grow(gdn_wy_, gdn_wyn_, l.dev, need);
            c.wy_floats         = need;
        }
        if (any_fast_ && is_sm80(l.dev) && c.S == 128) {
            q4a_check_gdn(c, "wy");
            const q4g_stream_t s       = st(l);
            const bool         bf16_io = (c.fuse_out & 2u) != 0u;
            const unsigned     g_hv    = (c.Hv == 2 * c.Hk) ? (unsigned) c.Hk : (unsigned) c.Hv;
            auto *             km      = bf16_io ? &q4fb_gdn_wy_mat_tc_entry<true> : &q4fb_gdn_wy_mat_tc_entry<false>;
            Q4_LAUNCH(km, dim3(q4fb_cdiv(c.seq.T_cap, Q4A_GDN_WY_C), g_hv), dim3(128u), q4kf_gdn_wy_mat_lds, s, c);
            Q4G_CHECK(Q4G(GetLastError)());
            if ((n_cu(l.dev) > 40 || bf16_io || (c.snap_base != nullptr && c.snap_stride == 0u)) && c.o != nullptr) {
                const bool snap_tail = (c.snap_base != nullptr && c.snap_stride == 0u);
                auto *     ks        = bf16_io ? (snap_tail ? &q4fb_gdn_wy_state_tc_split_entry<true, true>
                                                            : &q4fb_gdn_wy_state_tc_split_entry<false, true>)
                                               : (snap_tail ? &q4fb_gdn_wy_state_tc_split_entry<true, false>
                                                            : &q4fb_gdn_wy_state_tc_split_entry<false, false>);
                Q4_LAUNCH(ks, dim3((unsigned) c.Hv, 4u, 1u), dim3(128u), q4kf_gdn_wy_state_split_lds, s, c);
                Q4G_CHECK(Q4G(GetLastError)());
                if ((c.fuse_out & 1u) != 0u && c.y != nullptr && c.z != nullptr && c.norm_w != nullptr) {
                    auto * ko = bf16_io ? &q4fb_gdn_out_fast_entry<true> : &q4fb_gdn_out_fast_entry<false>;
                    Q4_LAUNCH(ko, dim3((unsigned) c.Hv, q4fb_cdiv(c.seq.T_cap, 8), 1u), dim3(256u), 0, s, c);
                    Q4G_CHECK(Q4G(GetLastError)());
                }
            } else {
                auto * ks = &q4fb_gdn_wy_state_tc_entry;
                Q4_LAUNCH(ks, dim3((unsigned) c.Hv), dim3(256u), q4kf_gdn_wy_state_lds, s, c);
                Q4G_CHECK(Q4G(GetLastError)());
            }
            return;
        }
        q4g_gdn_wy(st(l), c);
    }
    void gdn_out(const q4_launch & l, const q4a_gdn & a) override {
        pf_span pf(*this, l, PF_GDN, a.seq.T_cap > 8);
        q4g_gdn_out(st(l), a);
    }
    void decode_rows(const q4_launch & l, const q4a_mm & a) override {
        if (q4::is_fitq_type(a.w.type) || q4::is_exl3_type(a.w.type)) {
            throw q4::error("GPU backend: the rows of a FITQ or EXL3 matrix cannot be decoded alone");
        }
        q4g_decode_rows(st(l), a);
    }
    void selftest(const q4_launch & l, const q4a_selftest & a) override { Q4G_CHECK(q4g_selftest(st(l), a)); }

    // the families whose packages have not landed (the schedule runs the fallbacks above instead)
#define Q4G_NOT_BUILT(name, arg, pkg) \
    void name(const q4_launch &, const arg &) override { not_built(#name, pkg); }
    Q4G_NOT_BUILT(qsa_topk, q4a_qsa, "G8 (qsa_score runs the top-k)")
    Q4G_NOT_BUILT(attn_merge, q4a_attn, "G8 (attn runs the merge)")
    void embed(const q4_launch & l, const q4a_head & a) override { q4g_embed(st(l), a); }
    void mtp_in(const q4_launch & l, const q4a_head & a) override { q4g_mtp_in(st(l), a); }
    void draft_pick(const q4_launch & l, const q4a_head & a) override { q4g_draft_pick(st(l), a); }
#undef Q4G_NOT_BUILT

  private:
    [[noreturn]] static void not_built(const char * fam, const char * pkg) {
        throw q4::error(std::string("GPU backend: the ") + fam + " kernels (" + pkg + ") are not built yet");
    }
    q4g_stream_t st(const q4_launch & l) const { return (q4g_stream_t) stream(l); }
    bool sm86(int dev) const {
#if defined(Q4_GPU_CUDA)
        return sm86_[dev];
#else
        (void) dev;
        return false;
#endif
    }
    bool bq16_ok(int dev) const {
#if defined(Q4_GPU_CUDA)
        return (size_t) dev < bq16_ok_.size() && bq16_ok_[(size_t) dev];
#else
        (void) dev;
        return false;
#endif
    }
    bool fa2_ok(int dev) const {
#if defined(Q4_GPU_CUDA)
        return (size_t) dev < fa2_ok_.size() && fa2_ok_[(size_t) dev];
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
    // a device scratch that grows to the largest size asked (the FITQ input transform's, its split products' sums)
    float * grow(std::vector<float *> & v, std::vector<uint64_t> & n, int dev, uint64_t floats) {
        if ((size_t) dev >= v.size()) {
            v.resize((size_t) dev + 1, nullptr);
            n.resize((size_t) dev + 1, 0);
        }
        if (n[(size_t) dev] < floats) {
            const uint64_t floor_f = (v[(size_t) dev] == nullptr && floats > 0u) ? (2ull << 20) : floats;
            const uint64_t cap     = (v[(size_t) dev] != nullptr && floats <= (32ull << 20))
                                         ? std::max<uint64_t>(floats, n[(size_t) dev] * 2u)
                                         : std::max<uint64_t>(floats, floor_f);
            release(dev, v[(size_t) dev], q4_mem::device);
            v[(size_t) dev] = nullptr;
            v[(size_t) dev] = static_cast<float *>(alloc(dev, (size_t) cap * sizeof(float), q4_mem::device));
            n[(size_t) dev] = cap;
            ++scratch_gen_;
        }
        return v[(size_t) dev];
    }
    float * grow_zero(std::vector<float *> & v, std::vector<uint64_t> & n, int dev, uint64_t floats) {
        if ((size_t) dev >= v.size()) {
            v.resize((size_t) dev + 1, nullptr);
            n.resize((size_t) dev + 1, 0);
        }
        if (n[(size_t) dev] < floats) {
            const uint64_t floor_f = (v[(size_t) dev] == nullptr && floats > 0u) ? (2ull << 20) : floats;
            const uint64_t cap     = (v[(size_t) dev] != nullptr && floats <= (32ull << 20))
                                         ? std::max<uint64_t>(floats, n[(size_t) dev] * 2u)
                                         : std::max<uint64_t>(floats, floor_f);
            release(dev, v[(size_t) dev], q4_mem::device);
            v[(size_t) dev] = nullptr;
            v[(size_t) dev] = static_cast<float *>(alloc(dev, (size_t) cap * sizeof(float), q4_mem::device));
            n[(size_t) dev] = cap;
            fill(q4_launch{ dev, q4_queue_compute }, v[(size_t) dev], 0, (size_t) cap * sizeof(float));
            ++scratch_gen_;
        }
        return v[(size_t) dev];
    }
    int n_cu(int dev) {  // the device's compute units, asked once
        if ((size_t) dev >= cu_.size()) {
            cu_.resize((size_t) dev + 1, -1);
        }
        if (cu_[(size_t) dev] < 0) {
            cu_[(size_t) dev] = info(dev).n_cu;
        }
        return cu_[(size_t) dev];
    }
    bool is_sm80(int dev) const {
        if ((size_t) dev >= sm80_.size()) {
            sm80_.resize((size_t) dev + 1, -1);
        }
        if (sm80_[(size_t) dev] < 0) {
            const std::string & ar = info(dev).arch;
            int                 ok = 0;
            if (ar.size() > 3 && ar[0] == 's' && ar[1] == 'm' && ar[2] == '_') {
                try {
                    ok = std::stoi(ar.substr(3)) >= 80 ? 1 : 0;
                } catch (...) {
                    ok = 0;
                }
            }
            sm80_[(size_t) dev] = ok;
        }
        return sm80_[(size_t) dev] != 0;
    }
    std::vector<float *>       fq_x_, fq_p_, fq_z_;
    std::vector<uint64_t>      fq_xn_, fq_pn_, fq_zn_;
    std::vector<float *>       x3_x_, x3_p_;   // EXL3: the input transform's 8 columns, the split products' partial sums
    std::vector<uint64_t>      x3_xn_, x3_pn_;
    std::vector<float *>       att_p_, gdn_wy_, gdn_dec_, topk_part_;
    std::vector<uint64_t>      att_pn_, gdn_wyn_, gdn_decn_, topk_part_n_;
    q4a_router                 pending_rtr_{};
    q4g_stream_t               pending_rtr_s_  = nullptr;
    bool                       pending_rtr_on_ = false;
    uint64_t                   scratch_gen_ = 0u;
    std::vector<int>           cu_;
    mutable std::vector<int>   sm80_;
    bool                  mb_on_ = false;
    uint64_t              mb_slot_ = 0u;
    void *                mb_host_ = nullptr;
    uint8_t *             mb_dev_[2]   = { nullptr, nullptr };
    uint32_t *            mb_st_s_[2]  = { nullptr, nullptr };
    uint32_t *            mb_st_r_[2]  = { nullptr, nullptr };
    uint64_t              mb_off_slots_[2] = { 0u, 0u };
    uint64_t              mb_off_flags_[2] = { 0u, 0u };
    uint64_t              mb_off_ack_[2]   = { 0u, 0u };
    uint64_t              mb_off_ctrl_     = 0u;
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
    float *      q8_buf(int dev, uint64_t floats) {  // reserve_fast took it at creation
        if ((size_t) dev >= q8_.size() || q8_n_[(size_t) dev] < floats) {
            throw q4::error("GPU backend: the fast GEMV's input scratch was not reserved for " +
                            std::to_string(floats) + " floats");
        }
        return q8_[(size_t) dev];
    }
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
    std::vector<bool> bq16_ok_;
    std::vector<bool> fa2_ok_;
#endif
    bool                  fast_     = false;  // this class's decode GEMV (q4fast_*)
    bool                  any_fast_ = false;  // set_fast(true) was called (never under --repeatable)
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
            b.w16     = nullptr;
            b.w16_lo  = nullptr;
            b.cap_w16 = 0;
            b.w16     = static_cast<uint16_t *>(alloc(dev, (size_t) w16_cap * sizeof(uint16_t), q4_mem::device));
            b.w16_lo  = static_cast<uint16_t *>(alloc(dev, (size_t) w16_cap * sizeof(uint16_t), q4_mem::device));
            b.cap_w16 = w16_cap;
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
    std::vector<float *>  q8_;
    std::vector<uint64_t> q8_n_;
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
