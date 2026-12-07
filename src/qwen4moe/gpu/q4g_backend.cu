// Project Maya - qwen4moe
//
// gpu/q4g_backend.cu - the CUDA/HIP q4_dev_ops (docs/qwen4moe/GPU_DESIGN.md 3.1, 3.10; row G12 of section 8): the
// device context of gpu/q4g_ctx.h plus a launcher per kernel family, and make_gpu_dev_ops / make_gpu_backend. The
// families of the landed packages go to their launchers (G2 decode, G3 GEMV, G5 norms and elementwise, G9 GDN); a
// family whose package has not landed throws "not built" here, and the schedule (q4_dev_forward.cpp) runs G12's own
// fallback kernels for it instead (q4_dev_fb, below): small, correct, not fast. The same source builds as CUDA, as
// HIP and under the CPU emulation (tests/qwen4moe/gpu/test_backend.cpp includes it).
//
// mm: T is cut into launches of at most 8 columns (the GEMV of G3; the GEMM of G4 replaces this when it lands). With
// set_fast(true) the types of Q4_WQ8TYPES take G3's dp4a path (x quantised to q8 rows first), except gathered
// columns (cols), which keep the canonical path.

#include "../q4_dev_forward.h"
#include "../q4_exact.h"
#include "q4a_attn.h"
#include "q4a_hc.h"
#include "q4a_head.h"
#include "q4a_moe.h"
#include "q4a_moe_exl3.h"
#include "q4a_ple.h"
#include "q4a_selftest.h"
#include "q4g_ctx.h"
#include "q4k_decode.h"
#include "q4k_elem.h"
#include "q4k_gdn.h"
#include "q4k_gemv.h"
#include "q4k_norm.h"
#include "q4k_selftest.h"

#include <string>

// G9's launchers (gpu/q4g_gdn.cu; no header declares them)
void q4g_gdn_conv(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_prep(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_scan(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_wy(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_out(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_fast(q4g_stream_t s, const q4a_gdn_fast & a);
void q4g_gdn_scan_fast_only(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_check();
// G8 attention & QSA (gpu/q4g_attn.cu, gpu/q4g_qsa.cu)
bool q4g_attn_prefill_supported();
void q4g_attn_prep(q4g_stream_t s, const q4a_attn_prep & a);
void q4g_attn_fast(q4g_stream_t s, const q4a_attn & a);
void q4g_attn_prefill(q4g_stream_t s, const q4a_attn & a);
void q4g_attn_check();
void q4g_qsa_pool(q4g_stream_t s, const q4a_qsa_pool & a, int pools_cap);
void q4g_qsa_select(q4g_stream_t s, const q4a_qsa_sel & a, int max_pools, int ta);
void q4g_qsa_check();
// G10 PLE (gpu/q4g_ple.cu)
void q4g_ple_gate(q4g_stream_t s, const q4a_ple & a);
void q4g_ple_conv(q4g_stream_t s, const q4a_ple & a);
void q4g_ple_check();
// G11 head / MTP / draft_pick (gpu/q4g_head.cu)
void q4g_embed(q4g_stream_t s, const q4a_head & a);
void q4g_mtp_in(q4g_stream_t s, const q4a_head & a);
void q4g_draft_pick(q4g_stream_t s, const q4a_head & a);
void q4g_greedy_pick(q4g_stream_t s, const q4a_head & a);
void q4g_head_check();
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
                    const int32_t * ldys, int32_t n_mat, uint16_t * xh, float * xsc);
void q4g_exl3_fast_check();
#if !defined(Q4_GPU_EMU)
// G4 GEMM (gpu/q4g_gemm.cu)
bool q4g_gemm_supported(uint32_t type);
bool q4g_gemm_mma_supported();
void q4g_gemm_mma(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_thin(q4g_stream_t s, const q4a_mm & a);
void q4g_gemm_check();
#endif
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
// the fallback kernels (q4a_fb, q4_dev_forward.h)

namespace {

constexpr int q4fb_nt   = 256;  // elementwise and per-row kernels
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
    return q4a_page_base(kv, slot, c);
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

template <int OP> Q4_DEV void q4fb_elementwise(const q4_item & it, const q4a_fb & a) {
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
        float * y = a.y + (int64_t) r * E + i;
        if (a.alpha != 0.0f) {
            const float w = 2.0f * q4_fast_sigmoid(a.b[r]);
            *y            = q4_fma(w, a.a[(r / hc) * E + i], *y);
        } else {
            float w = q4x_sigmoid(a.b[r]);
            w       = w * 2.0f;
            *y      = a.a[(r / hc) * E + i] * w + *y;
        }
    } else if (OP == q4fb_tap) {
        float acc = a.a[(int64_t) r * hc * E + i];
        for (int64_t s = 1; s < hc; ++s) {
            acc = acc + a.a[((int64_t) r * hc + s) * E + i];
        }
        a.y[(int64_t) r * E + i] = acc * a.alpha;
    } else if (OP == q4fb_mtp_cat) {  // r: input * hc + stream
        a.y[(int64_t) r * 2 * E + i] = i < E ? a.a[(r / hc) * E + i] : a.b[(int64_t) r * E + (i - E)];
    } else if (OP == q4fb_last_h) {
        const int32_t slot = reinterpret_cast<const q4_step *>(a.idx)->slot;
        float *       lh   = reinterpret_cast<float *>(q4a_state_at(a.st, slot));
        if (a.y != nullptr) {
            a.y[i] = lh[i];
            for (int t = 1; t < a.T; ++t) {
                a.y[(int64_t) t * E + i] = a.a[(int64_t) (t - 1) * E + i];
            }
        }
        lh[i] = a.a[(int64_t) (a.T - 1) * E + i];
    } else if (OP == q4fb_moe_gather) {
        a.y[(int64_t) r * E + i] = a.a[(int64_t) (r / a.k0) * E + i];
    } else if (OP == q4fb_moe_combine) {
        const int64_t s0 = (int64_t) r * a.k0;
        float         o  = a.a[s0 * E + i] * a.w[s0];
        for (int64_t j = 1; j < a.k_il; ++j) {
            o = o + a.a[(s0 + j) * E + i] * a.w[s0 + j];
        }
        if (a.b != nullptr) {
            o = o + a.b[(int64_t) r * E + i] * a.c[r];
        }
        a.y[(int64_t) r * E + i] = o;
    } else if (OP == q4fb_ple_gated) {
        a.y[(int64_t) r * E + i] = a.a[(r / hc) * E + i] * a.b[r];
    } else if (OP == q4fb_kv_write) {  // i: kv head * hd + dim; r: input
        const int32_t hd = a.kv.hd, h = i / hd, c = a.n0 + r;
        const uint64_t rb = q4fb_rb(a.kv.kv_type, hd);
        uint8_t *      pg = q4fb_page(a.kv, a.slot, c);
        const uint64_t at = (uint64_t) ((c % a.kv.page_cells) * a.kv.nkv + h) * rb;
        q4fb_st(pg + a.kv.k_off + at, a.kv.kv_type, i % hd, a.a + (int64_t) r * a.n + (int64_t) h * hd);
        q4fb_st(pg + a.kv.v_off + at, a.kv.kv_type, i % hd, a.b + (int64_t) r * a.n + (int64_t) h * hd);
    } else if (OP == q4fb_qsa_keep) {  // the raw keys of the cells after the last complete pool, rounded; and of every
                                       // cell of the step into the whole-cell rows (the state as bytes)
        const int32_t  c  = a.n0 + r;
        const uint64_t rb = q4fb_rb(a.kv.kv_type, a.n);
        if (c >= a.n_pools * a.kp) {
            uint8_t * row = q4a_state_at(a.st, a.slot) + (uint64_t) (c % a.kp) * rb;
            q4fb_st(row, a.kv.kv_type, i, a.a + (int64_t) r * a.n);
        }
        if (a.ka.base != nullptr) {
            uint8_t * row = q4a_state_at(a.ka, a.slot) + (uint64_t) c * rb;
            q4fb_st(row, a.kv.kv_type, i, a.a + (int64_t) r * a.n);
        }
    } else if (OP == q4fb_qsa_score) {  // i: pool, r: input
        const int32_t rank = a.n0 + r;
        const int32_t vis  = (rank + 1) / a.kp < a.n_pools ? (rank + 1) / a.kp : a.n_pools;
        float         s    = q4_neg_inf();
        if (i < vis) {
            const int32_t  idim = a.kv.hd, ppp = a.kv.page_cells / a.kp;
            const uint8_t * kp  = q4fb_page(a.kv, a.slot, i * a.kp) + a.kv.kp_off +
                                 (uint64_t) (i % ppp) * q4fb_rb(a.kv.kv_type, idim);
            s = 0.0f;
            for (int32_t h = 0; h < a.n; ++h) {
                const float qk = q4fb_dot_kv(a.a + ((int64_t) r * a.n + h) * idim, kp, a.kv.kv_type, idim);
                s              = s + (qk > 0.0f ? qk : 0.0f) * a.alpha;
            }
            s = s + 0.0f;
        }
        a.y[(int64_t) r * a.ldy + i] = s;
    } else if (OP == q4fb_steer_add) {  // residual steering (add): y[r][i] += alpha * dir[i]
        const float v            = a.alpha * a.a[i];
        a.y[(int64_t) r * E + i] = a.y[(int64_t) r * E + i] + v;
    }
}

template <int OP> __global__ void Q4_LAUNCH_BOUNDS(q4fb_nt) q4fb_elem_entry(const q4a_fb a) {
    q4fb_elementwise<OP>(q4_item(), a);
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
    } else {  // q4fb_ple_conv: channel r of [history | the step's inputs], dilated by dil
        if (r >= a.n) {
            return;
        }
        const int64_t D = a.n, H = a.hist;
        float *       hist = reinterpret_cast<float *>(q4a_state_at(a.st, a.slot)) + (int64_t) r * H;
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
    float *        x    = reinterpret_cast<float *>(lds);  // [idim + 1]
    const int32_t  i = it.tid(), n = a.n, p = a.pool0 + it.bx();
    const uint32_t ty = a.kv.kv_type;
    const uint64_t rb = q4fb_rb(ty, n);
    if (i < n) {
        float acc = 0.0f;
        for (int32_t m = 0; m < a.kp; ++m) {
            const int32_t c = p * a.kp + m;
            const float   v = c < a.n0 ? q4fb_ld(q4a_state_at(a.st, a.slot) + (uint64_t) (c % a.kp) * rb, ty, i)
                                       : q4fb_round(ty, a.a + (int64_t) (c - a.n0) * n, i);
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
        uint8_t *     row = q4fb_page(a.kv, a.slot, p * a.kp) + a.kv.kp_off + (uint64_t) (p % ppp) * rb;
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
    const int32_t  rank = a.n0 + t;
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
            const uint8_t * kr = q4fb_page(a.kv, a.slot, c) + a.kv.k_off +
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
                    const uint8_t * vr = q4fb_page(a.kv, a.slot, cc) + a.kv.v_off +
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

// residual steering (project): one work-group per row r < T * hc; y[r][j] -= (alpha * (y[r] . dir)) * dir[j]
__global__ void Q4_LAUNCH_BOUNDS(q4fb_nt) q4fb_steer_proj_entry(const q4a_fb a) {
    constexpr int NT = q4fb_nt;
    const q4_item it = q4_item();
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    float *       red = reinterpret_cast<float *>(lds);  // [NT / 16 + 1]
    const int32_t r   = it.bx();
    const int32_t tid = it.tid();
    const int32_t n   = a.n;
    float *       row = a.y + (int64_t) r * n;
    const float * dir = a.a;
    float         d   = 0.0f;
    if (a.eps != 0.0f) {  // repeatable: exact sequential dot matching q4_steer.h
        if (tid == 0) {
            for (int32_t j = 0; j < n; ++j) {
                d = d + row[j] * dir[j];
            }
            red[0] = a.alpha * d;
        }
        q4_sync(it);
        d = red[0];
    } else {
        float part = 0.0f;
        for (int32_t j = tid; j < n; j += NT) {
            part = part + row[j] * dir[j];
        }
        const float sum = q4_block_sum16<NT>(it, part, red);
        if (tid == 0) {
            red[0] = a.alpha * sum;
        }
        q4_sync(it);
        d = red[0];
    }
    for (int32_t j = tid; j < n; j += NT) {
        row[j] = row[j] - d * dir[j];
    }
}

unsigned q4fb_cdiv(int64_t n, int64_t d) {
    return (unsigned) ((n + d - 1) / d);
}

void q4fb_launch(q4g_stream_t s, const q4a_fb & a) {
    if (a.T <= 0) {
        return;
    }
    const dim3 nt((unsigned) q4fb_nt);
    void (*k)(const q4a_fb) = nullptr;
    switch (a.op) {
#define Q4FB_ELEM(OP, X, Y)                                                       \
    case OP:                                                                      \
        k = &q4fb_elem_entry<OP>;                                                 \
        Q4_LAUNCH(k, dim3(q4fb_cdiv((X), q4fb_nt), (unsigned) (Y), 1u), nt, 0, s, a); \
        break;
        Q4FB_ELEM(q4fb_embed, a.n, (int64_t) a.T * a.hc)
        Q4FB_ELEM(q4fb_hc_mix, a.n, a.T)
        Q4FB_ELEM(q4fb_hc_combine, a.n, (int64_t) a.T * a.hc)
        Q4FB_ELEM(q4fb_tap, a.n, a.T)
        Q4FB_ELEM(q4fb_mtp_cat, (int64_t) 2 * a.n, (int64_t) a.T * a.hc)
        Q4FB_ELEM(q4fb_last_h, a.n, 1)
        Q4FB_ELEM(q4fb_moe_gather, a.n, (int64_t) a.T * a.k0)
        Q4FB_ELEM(q4fb_moe_combine, a.n, a.T)
        Q4FB_ELEM(q4fb_ple_gated, a.n, (int64_t) a.T * a.hc)
        Q4FB_ELEM(q4fb_kv_write, (int64_t) a.kv.nkv * a.kv.hd, a.T)
        Q4FB_ELEM(q4fb_qsa_keep, a.n, a.T)
        Q4FB_ELEM(q4fb_qsa_score, a.ldy, a.T)
        Q4FB_ELEM(q4fb_steer_add, a.n, (int64_t) a.T * a.hc)
#undef Q4FB_ELEM
        case q4fb_steer_proj: {
            const size_t lb = (size_t) (q4fb_nt / 16 + 1) * sizeof(float);
            k               = &q4fb_steer_proj_entry;
            Q4_LAUNCH(k, dim3((unsigned) ((int64_t) a.T * a.hc)), nt, lb, s, a);
            break;
        }
        case q4fb_ple_gate:
            k = &q4fb_row_entry<q4fb_ple_gate>;
            Q4_LAUNCH(k, dim3(q4fb_cdiv((int64_t) a.T * a.hc, q4fb_nt)), nt, 0, s, a);
            break;
        case q4fb_ple_conv:
            k = &q4fb_row_entry<q4fb_ple_conv>;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.n, q4fb_nt)), nt, 0, s, a);
            break;
        case q4fb_qsa_pool:
            if (a.n > q4fb_nt) {
                throw q4::error("GPU backend: an indexer head above 256 values is not built");
            }
            if (a.n_pools > a.pool0) {
                k = &q4fb_pool_entry;
                Q4_LAUNCH(k, dim3((unsigned) (a.n_pools - a.pool0)), nt, (a.n + 1) * sizeof(float), s,
                          a);
            }
            break;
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
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4fb_check() {
#define Q4FB_CK(OP) q4g_check_kernel(&q4fb_elem_entry<OP>, q4fb_nt, "q4fb_elem<" #OP ">");
    Q4FB_CK(q4fb_embed)
    Q4FB_CK(q4fb_hc_mix)
    Q4FB_CK(q4fb_hc_combine)
    Q4FB_CK(q4fb_tap)
    Q4FB_CK(q4fb_mtp_cat)
    Q4FB_CK(q4fb_last_h)
    Q4FB_CK(q4fb_moe_gather)
    Q4FB_CK(q4fb_moe_combine)
    Q4FB_CK(q4fb_ple_gated)
    Q4FB_CK(q4fb_kv_write)
    Q4FB_CK(q4fb_qsa_keep)
    Q4FB_CK(q4fb_qsa_score)
    Q4FB_CK(q4fb_steer_add)
#undef Q4FB_CK
    q4g_check_kernel(&q4fb_steer_proj_entry, q4fb_nt, "q4fb_steer_proj");
    q4g_check_kernel(&q4fb_row_entry<q4fb_ple_gate>, q4fb_nt, "q4fb_row<ple_gate>");
    q4g_check_kernel(&q4fb_row_entry<q4fb_ple_conv>, q4fb_nt, "q4fb_row<ple_conv>");
    q4g_check_kernel(&q4fb_pool_entry, q4fb_nt, "q4fb_pool");
    q4g_check_kernel(&q4fb_attn_entry, q4fb_ant, "q4fb_attn");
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
// the ops object

class q4g_ops final : public q4g_ops_base, public q4_dev_fb {
  public:
    explicit q4g_ops(const std::vector<int> & devices) : q4g_ops_base(devices) {
        for (int d = 0; d < n_devices(); ++d) {
            (void) stream(q4_launch{d, q4_queue_compute});  // the current device for the checks (rule R4)
            q4g_gemv_check();
#if !defined(Q4_GPU_EMU)
            q4g_gemm_check();
#endif
            q4g_norm_check();
            q4g_elem_check();
            q4g_gdn_check();
            q4g_decode_check();
            q4g_exl3_check();
            q4g_exl3_fast_check();
            q4g_route_check();
            q4g_hc_fused_check();
            q4g_moe_exl3_check();
            q4g_attn_check();
            q4g_qsa_check();
            q4g_ple_check();
            q4g_head_check();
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
    }
    void graph_begin(const q4_launch & l) override {
        q4g_ops_base::graph_begin(l);
        capturing_ = true;
    }
    int graph_end(const q4_launch & l) override {
        capturing_ = false;
        return q4g_ops_base::graph_end(l);
    }

    void set_fast(bool on) override { fast_ = on; }
    void set_prefill_fast(bool on) override { prefill_fast_ = on; }

    void fb(const q4_launch & l, const q4a_fb & a) override { q4fb_launch(st(l), a); }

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
            float *        buf  = x3_buf(l.dev, sc_o + (uint64_t) T + 4u);
            q4g_exl3_tc_mm(st(l), x, ldx, T, ws, ys, ldys, n_mat, reinterpret_cast<uint16_t *>(buf), buf + sc_o);
            return;
        }
        int total_blk = 0;
        for (int i = 0; i < n_mat; ++i) {
            total_blk += ws[i].n_out >> 7;
        }
        const int tc = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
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
        q4g_attn_fast(st(l), a);
    }
    bool attn_prefill_built() const override { return prefill_fast_ && q4g_attn_prefill_supported(); }
    void attn_prefill(const q4_launch & l, const q4a_attn & a) override { q4g_attn_prefill(st(l), a); }

    bool ple_built() const override { return true; }
    void ple_gate(const q4_launch & l, const q4a_ple & a) override { q4g_ple_gate(st(l), a); }
    void ple_conv(const q4_launch & l, const q4a_ple & a) override { q4g_ple_conv(st(l), a); }

    bool head_built() const override { return true; }
    void embed(const q4_launch & l, const q4a_head & a) override { q4g_embed(st(l), a); }
    void mtp_in(const q4_launch & l, const q4a_head & a) override { q4g_mtp_in(st(l), a); }
    void draft_pick(const q4_launch & l, const q4a_head & a0) override {
        q4a_head a = a0;
        if (a.part == nullptr && a.n_vocab > 4096) {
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
        if (prefill_fast_ && a.T >= 16 && a.cols == nullptr && a.w_hi == nullptr && a.w.experts == nullptr &&
            a.w.expert_stride == 0 && a.epi == q4_epi_none && a.w.n_out <= 32 && (a.w.n_in & 7) == 0 &&
            (a.ldx & 3) == 0 && (a.w.type == q4::T_F16 || a.w.type == q4::T_F32)) {
            q4g_gemm_thin(s, a);
            return;
        }
        if (prefill_fast_ && a.T >= 16 && a.cols == nullptr && a.w_hi == nullptr && a.w.experts == nullptr &&
            a.w.expert_stride == 0 && q4g_gemm_mma_supported() && q4g_gemm_supported(a.w.type)) {
            q4g_gemm_mma(s, a);
            return;
        }
#endif
        const bool fast = fast_ && a.cols == nullptr && a.w_hi == nullptr && a.w.n_in % 32 == 0 &&
                          q4g_gemv_q8_supported(a.w.type);
        q4a_mm     c    = a;
        if (fast) {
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
            if (fast) {
                q4g_gemv_q8(s, k);
            } else {
                q4g_gemv(s, k);
            }
        }
    }
    void quant_q8(const q4_launch & l, const q4a_mm & a) override { q4g_quant_q8(st(l), a); }
    void norm(const q4_launch & l, const q4a_norm & a) override { q4g_norm(st(l), a); }
    void rope(const q4_launch & l, const q4a_rope & a) override { q4g_rope(st(l), a); }
    void elem(const q4_launch & l, const q4a_elem & a) override { q4g_elem(st(l), a); }
    void gdn_conv(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_conv(st(l), a); }
    void gdn_prep(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_prep(st(l), a); }
    void gdn_scan(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_scan(st(l), a); }
    void gdn_wy(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_wy(st(l), a); }
    void gdn_out(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_out(st(l), a); }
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
    Q4G_NOT_BUILT(hc_up_mix, q4a_hc, "G6")
    Q4G_NOT_BUILT(hc_combine, q4a_hc, "G6")
    Q4G_NOT_BUILT(router, q4a_router, "G7")
    Q4G_NOT_BUILT(moe_count, q4a_moe, "G7")
    Q4G_NOT_BUILT(moe_scan, q4a_moe, "G7")
    Q4G_NOT_BUILT(moe_fill, q4a_moe, "G7")
    Q4G_NOT_BUILT(moe_up, q4a_moe, "G7")
    Q4G_NOT_BUILT(moe_down, q4a_moe, "G7")
    Q4G_NOT_BUILT(attn_prep, q4a_attn, "G8")
    Q4G_NOT_BUILT(qsa_pool, q4a_qsa, "G8")
    Q4G_NOT_BUILT(qsa_score, q4a_qsa, "G8")
    Q4G_NOT_BUILT(qsa_topk, q4a_qsa, "G8")
    Q4G_NOT_BUILT(attn, q4a_attn, "G8")
    Q4G_NOT_BUILT(attn_merge, q4a_attn, "G8")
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
            const uint64_t cap = std::max(n, std::max(p.prim_min * 2u, p.big_n[d] * 2u));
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
    bool                  fast_         = false;
    bool                  prefill_fast_ = false;
    bool                  capturing_    = false;
    uint64_t              scratch_gen_ = 1;
    std::vector<int>      cu_;
    scratch_pool<float>   q8_{{}, {}, {}, {}, {}, 65536u, false};
    scratch_pool<float>   x3_{{}, {}, {}, {}, {}, 131072u, false};
    scratch_pool<float>   x3p_{{}, {}, {}, {}, {}, 2u * 1024u * 1024u, false};
    scratch_pool<int32_t> x3c_{{}, {}, {}, {}, {}, 4096u, true};
    scratch_pool<int32_t> x3m_{{}, {}, {}, {}, {}, 16384u, false};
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
