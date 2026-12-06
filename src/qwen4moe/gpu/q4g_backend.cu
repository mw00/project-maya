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
#include "q4a_selftest.h"
#include "q4g_ctx.h"
#include "q4k_attn_fast.h"
#include "q4k_decode.h"
#include "q4k_fast_mm.h"
#include "q4k_gemm.h"
#include "q4k_elem.h"
#include "q4k_gdn.h"
#include "q4k_gdn_fast.h"
#include "q4k_moe_fast.h"
#include "q4k_tp_mailbox.h"
#include "q4k_gemv.h"
#include "q4k_norm.h"
#include "q4k_selftest.h"

#include <cstring>
#include <string>

// G9's launchers (gpu/q4g_gdn.cu; no header declares them)
void q4g_gdn_conv(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_prep(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_scan(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_wy(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_out(q4g_stream_t s, const q4a_gdn & a);
void q4g_gdn_check();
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
                           int x_rows, int max_tiles, int ks, float * x_buf, float * z_buf);
void q4g_fitq_check();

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
            for (int64_t ts = 1; ts < a.T; ++ts) {
                float * sh = reinterpret_cast<float *>(a.snap_base + (uint64_t) (ts - 1) * a.snap_stride) +
                             (int64_t) r * H;
                for (int64_t j = 0; j < H; ++j) {
                    const int64_t s = ts + j;
                    sh[j]           = s < H ? hist[s] : a.a[(s - H) * D + r];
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

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_hc_mix_fast_entry(const float * xn, const float * gate, float * y, float alpha, int32_t E, int32_t hc) {
    q4k_hc_mix_fast<256>(q4_item(), xn, gate, y, alpha, E, hc);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_hc_combine_fast_entry(const float * blk, const float * inj, float * res, int32_t E, int32_t hc) {
    q4k_hc_combine_fast<256>(q4_item(), blk, inj, res, E, hc);
}

__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_gdn_wy_mat_tc_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_mat_tc<128>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(128) q4fb_gdn_wy_state_tc_entry(const q4a_gdn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gdn_wy_state_tc<128>(q4_item(), lds, a);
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
        q4a_check_mm(a[i], "gemv_dense_multi");
        m.mm[i] = a[i];
        rows += a[i].w.n_out;
    }
    if (rows == 0) {
        return;
    }
    if (a[0].w.type == q4::T_BF16) {
        if (rows <= 512 && a[0].w.n_in >= 4096) {
            q4fb_gemv_dense_multi_rpb<128, 1, q4::T_BF16>(s, m);
        } else if (rows <= 512) {
            q4fb_gemv_dense_multi_rpb<64, 2, q4::T_BF16>(s, m);
        } else {
            q4fb_gemv_dense_multi_rpb<128, 4, q4::T_BF16>(s, m);
        }
    } else {
        if (rows <= 512 && a[0].w.n_in >= 4096) {
            q4fb_gemv_dense_multi_rpb<128, 1, q4::T_F32>(s, m);
        } else if (rows <= 512) {
            q4fb_gemv_dense_multi_rpb<64, 2, q4::T_F32>(s, m);
        } else {
            q4fb_gemv_dense_multi_rpb<128, 4, q4::T_F32>(s, m);
        }
    }
    Q4G_CHECK(Q4G(GetLastError)());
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
        Q4FB_ELEM(q4fb_moe_gather, a.n, (int64_t) a.T * a.k0)
        Q4FB_ELEM(q4fb_rows_gather, a.n, a.T)
        Q4FB_ELEM(q4fb_rows_scatter, a.n, a.T)
        Q4FB_ELEM(q4fb_kv_stage, a.n, a.T)
        Q4FB_ELEM(q4fb_cols_put, a.n, a.T)
        Q4FB_ELEM(q4fb_moe_combine, a.n, a.T)
        Q4FB_ELEM(q4fb_ple_gated, a.n, (int64_t) a.T * a.hc)
        Q4FB_ELEM(q4fb_kv_write, (int64_t) a.kv.nkv * a.kv.hd, a.T)
        Q4FB_ELEM(q4fb_qsa_keep, a.n, a.T)
        Q4FB_ELEM(q4fb_qsa_score, a.ldy, a.T)
#undef Q4FB_ELEM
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
    Q4G_CHECK(Q4G(GetLastError)());
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_moe_router_entry(const q4a_router a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_router_fast<256>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_moe_plan_entry(const q4a_moe_plan a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_plan_dev<256>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_swiglu_dyn_entry(const float * gu, float * act, const int32_t * meta, int32_t n_ff) {
    q4k_swiglu_dyn<256>(q4_item(), gu, act, meta, n_ff);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4fb_moe_accum_entry(const q4a_moe_accum a) {
    q4k_moe_accum_local<256>(q4_item(), a);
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
    Q4FB_CK(q4fb_hc_mix)
    Q4FB_CK(q4fb_hc_combine)
    Q4FB_CK(q4fb_tap)
    Q4FB_CK(q4fb_mtp_cat)
    Q4FB_CK(q4fb_moe_gather)
    Q4FB_CK(q4fb_rows_gather)
    Q4FB_CK(q4fb_rows_scatter)
    Q4FB_CK(q4fb_kv_stage)
    Q4FB_CK(q4fb_cols_put)
    Q4FB_CK(q4fb_moe_combine)
    Q4FB_CK(q4fb_ple_gated)
    Q4FB_CK(q4fb_kv_write)
    Q4FB_CK(q4fb_qsa_keep)
    Q4FB_CK(q4fb_qsa_score)
#undef Q4FB_CK
    q4g_check_kernel(&q4fb_row_entry<q4fb_ple_gate>, q4fb_nt, "q4fb_row<ple_gate>");
    q4g_check_kernel(&q4fb_ple_gate_fast_entry, 256, "q4fb_ple_gate_fast");
    q4g_check_kernel(&q4fb_signal_entry, 32, "q4fb_signal");
    q4g_check_kernel(&q4fb_row_entry<q4fb_ple_conv>, q4fb_nt, "q4fb_row<ple_conv>");
    q4g_check_kernel(&q4fb_pool_entry, q4fb_nt, "q4fb_pool");
    q4g_check_kernel(&q4fb_attn_entry, q4fb_ant, "q4fb_attn");
    q4g_check_kernel(&q4fb_qsa_score_fast_entry, 256, "q4fb_qsa_score_fast");
    q4g_check_kernel(&q4fb_qsa_topk_fast_entry, 512, "q4fb_qsa_topk_fast");
    q4g_check_kernel(&q4fb_attn_split_fast_entry<1>, 256, "q4fb_attn_split_fast<1>");
    q4g_check_kernel(&q4fb_attn_split_fast_entry<2>, 256, "q4fb_attn_split_fast<2>");
    q4g_check_kernel(&q4fb_attn_tc_entry, 128, "q4fb_attn_tc");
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
    q4g_check_kernel(&q4fb_hc_mix_fast_entry, 256, "q4fb_hc_mix_fast");
    q4g_check_kernel(&q4fb_hc_combine_fast_entry, 256, "q4fb_hc_combine_fast");
    q4g_check_kernel(&q4fb_gdn_wy_mat_tc_entry, 128, "q4fb_gdn_wy_mat_tc");
    q4g_check_kernel(&q4fb_gdn_wy_state_tc_entry, 128, "q4fb_gdn_wy_state_tc");
    q4g_check_kernel(&q4fb_norm_fast_entry<256, 1, false>, 256, "q4fb_norm_fast<256,1>");
    q4g_check_kernel(&q4fb_norm_fast_entry<256, 8, false>, 256, "q4fb_norm_fast<256,8>");
    q4g_check_kernel(&q4fb_norm_fast_entry<256, 8, true>, 256, "q4fb_norm_fast<256,8,BF16>");
    q4g_check_kernel(&q4fb_moe_router_entry, 256, "q4fb_moe_router");
    q4g_check_kernel(&q4fb_moe_plan_entry, 256, "q4fb_moe_plan");
    q4g_check_kernel(&q4fb_swiglu_dyn_entry, 256, "q4fb_swiglu_dyn");
    q4g_check_kernel(&q4fb_moe_accum_entry, 256, "q4fb_moe_accum");
    q4g_check_kernel(&q4fb_vec_add_entry, 256, "q4fb_vec_add");
    q4g_check_kernel(&q4fb_tp_send_entry, 256, "q4fb_tp_send");
    q4g_check_kernel(&q4fb_tp_recv_entry, 256, "q4fb_tp_recv");
    q4g_check_kernel(&q4fb_tp_xchg_entry, 256, "q4fb_tp_xchg");
    q4g_check_kernel(&q4fb_topk10_part_entry, 256, "q4fb_topk10_part");
    q4g_check_kernel(&q4fb_topk10_merge_entry, 256, "q4fb_topk10_merge");
    q4g_check_kernel(&q4fb_argmax_part_entry, 256, "q4fb_argmax_part");
    q4g_check_kernel(&q4fb_argmax_merge_entry, 256, "q4fb_argmax_merge");
}

// ================================================================================================================
// the ops object

class q4g_ops final : public q4g_ops_base, public q4_dev_fb {
  public:
    explicit q4g_ops(const std::vector<int> & devices) : q4g_ops_base(devices) {
        for (int d = 0; d < n_devices(); ++d) {
            (void) stream(q4_launch{d, q4_queue_compute});  // the current device for the checks (rule R4)
            q4g_gemv_check();
            q4g_norm_check();
            q4g_elem_check();
            q4g_gdn_check();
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
        for (std::vector<float *> * v : {&fq_x_, &fq_p_, &fq_z_, &x3_x_, &x3_p_, &att_p_, &gdn_wy_, &topk_part_}) {
            for (size_t d = 0; d < v->size(); ++d) {
                try {
                    release((int) d, (*v)[d], q4_mem::device);
                } catch (...) {
                }
            }
        }
    }

    void set_fast(bool on) override { fast_ = on; }

    uint64_t scratch_gen() const override { return scratch_gen_; }

    bool topk10_supported(int dev) const override {
        (void) dev;
        return fast_;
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
        return fast_;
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
        return fast_ && is_sm80(dev);
    }

    void moe_router(const q4_launch & l, const q4a_router & a) override {
        if (a.T <= 0) {
            return;
        }
        auto * k = &q4fb_moe_router_entry;
        Q4_LAUNCH(k, dim3((unsigned) a.T), dim3(256u), q4kf_moe_router_lds, st(l), a);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    void moe_plan(const q4_launch & l, const q4a_moe_plan & a) override {
        auto * k = &q4fb_moe_plan_entry;
        Q4_LAUNCH(k, dim3(1u), dim3(256u), q4kf_moe_plan_lds, st(l), a);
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
        q4g_fitq_imma_moe_dyn(st(l), a.mm, a.tok_in, a.d_meta, a.x_rows, a.max_tiles, ks, xb, zb);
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
        auto *         k  = &q4fb_moe_accum_entry;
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
        return fast_ && is_sm80(dev);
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

    void mm_x_bf16(const q4_launch & l, const q4a_mm & a) override {
        if (a.T <= 0) {
            return;
        }
        const q4g_stream_t s = st(l);
        if (a.w.n_out <= 4) {
            q4a_check_gemm(a, "gemm_small_n_x16");
            auto * k = &q4fb_gemm_small_n_entry<q4::T_BF16, 4, true>;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.T, 2)), dim3(128u), 0, s, a);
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
        return fast_ && is_sm80(dev);
    }

    bool fitq_rot_a8_supported(int dev) const override {
        return fast_ && is_sm80(dev);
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
        if (a.T <= 0) {
            return;
        }
        const q4g_stream_t s = st(l);
        if (fast_ && a.op == q4fb_hc_mix && (a.n & 3) == 0) {
            auto * k = &q4fb_hc_mix_fast_entry;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.n >> 2, 256), (unsigned) a.T, 1u), dim3(256u), 0, s, a.a, a.b, a.y, a.alpha,
                      a.n, a.hc);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (fast_ && a.op == q4fb_hc_combine && (a.n & 3) == 0) {
            auto * k = &q4fb_hc_combine_fast_entry;
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.n >> 2, 256), (unsigned) ((int64_t) a.T * a.hc), 1u), dim3(256u), 0, s, a.a,
                      a.b, a.y, a.n, a.hc);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (fast_ && a.op == q4fb_ple_gate && a.T * a.hc > 0) {
            auto * k = &q4fb_ple_gate_fast_entry;
            Q4_LAUNCH(k, dim3((unsigned) (a.T * a.hc)), dim3(256u), 64u, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (a.op == q4fb_qsa_topk) {
            auto * k = &q4fb_qsa_topk_fast_entry;
            Q4_LAUNCH(k, dim3((unsigned) a.T), dim3(512u), q4kf_topk_lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (fast_ && a.op == q4fb_qsa_score && (size_t) a.n * (size_t) a.kv.hd * sizeof(float) <= 16384u) {
            auto *       k  = &q4fb_qsa_score_fast_entry;
            const size_t lb = (size_t) a.n * (size_t) a.kv.hd * sizeof(float);
            Q4_LAUNCH(k, dim3(q4fb_cdiv(a.ldy, 16), (unsigned) a.T, 1u), dim3(256u), lb, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (fast_ && a.op == q4fb_attn && a.kv.hd <= 512 && a.nkv > 0 && (a.nh % a.nkv) == 0) {
            const int grp      = a.nh / a.nkv;
            const int max_keep = a.idx != nullptr ? (a.n_top * a.kp + a.kp) : (a.n0 + a.T);
            const int ncu      = n_cu(l.dev);
            const bool use_tc  = is_sm80(l.dev) && a.kv.hd == 256 && a.kv.kv_type == q4a_kv_f16 && grp <= 16;
            q4a_attn_fast fa{};
            fa.fb = a;
            if (use_tc) {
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

    // products of one input in one launch: canonical GEMVs (T <= 8, no gather) of one weight type with a decoder,
    // the fast path off (or a weight type without a q8 fast path) - each work-group the single product's
    void mm_multi(const q4_launch & l, const q4a_mm * a, int n) override {
        bool fuse = n > 1 && (!fast_ || !q4g_gemv_q8_supported(a[0].w.type));
        for (int i = 0; i < n && fuse; ++i) {
            fuse = a[i].T >= 1 && a[i].T <= 8 && a[i].cols == nullptr && a[i].tiles == nullptr &&
                   a[i].w.type == a[0].w.type && a[i].T == a[0].T && !q4::is_fitq_type(a[i].w.type) &&
                   !q4::is_exl3_type(a[i].w.type) && a[i].w.experts == nullptr && a[i].w.n_out > 0 &&
                   q4g_gemv_supported(a[i].w.type);
        }
        if (!fuse) {
            for (int i = 0; i < n; ++i) {
                mm(l, a[i]);
            }
            return;
        }
        if (fast_ && (a[0].w.type == q4::T_BF16 || a[0].w.type == q4::T_F32)) {
            q4fb_gemv_dense_multi(st(l), a, n);
            return;
        }
        q4g_gemv_multi(st(l), a, n);
    }

    void mm(const q4_launch & l, const q4a_mm & a) override {
        const q4g_stream_t s = st(l);
        if (a.T <= 0 || a.w.n_out == 0) {
            return;
        }
        if (q4::is_fitq_type(a.w.type)) {  // gpu/q4g_fitq.cu: its own input transform, product and output transform
            if (fast_ && is_sm80(l.dev) && q4g_fitq_can_imma(a)) {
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
        if (fast_ && a.tiles == nullptr && (a.w.type == q4::T_BF16 || a.w.type == q4::T_F32)) {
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
                if (a.w.n_out <= 256 && a.w.n_in < 4096) {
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
        if (a.T > 8 && a.tiles == nullptr && q4g_gemm_supported(a.w.type)) {
            // a prompt's columns through the GEMM (design 4.3): keep FP32 weights (router) exact FP32;
            // quantized types take the matrix-unit fast path when fast_ is on.
            if (fast_ && a.w.type != q4::T_F32 && a.T >= 64 && q4g_gemm_mma_supported()) {
                q4g_gemm_mma(s, a);
            } else {
                q4g_gemm(s, a);
            }
            return;
        }
        const bool fast = fast_ && a.cols == nullptr && a.w.n_in % 32 == 0 && q4g_gemv_q8_supported(a.w.type);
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
    void norm(const q4_launch & l, const q4a_norm & a) override {
        if (fast_ && a.rows > 0) {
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
    void elem(const q4_launch & l, const q4a_elem & a) override { q4g_elem(st(l), a); }
    void gdn_conv(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_conv(st(l), a); }
    void gdn_prep(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_prep(st(l), a); }
    void gdn_scan(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_scan(st(l), a); }
    void gdn_wy(const q4_launch & l, const q4a_gdn & a) override {
        q4a_gdn c = a;
        if (c.wy == nullptr) {
            const uint64_t need = q4a_gdn_wy_floats(c.Hv, c.S, c.seq.T_cap);
            c.wy                = grow(gdn_wy_, gdn_wyn_, l.dev, need);
            c.wy_floats         = need;
        }
        if (fast_ && is_sm80(l.dev) && c.S == 128) {
            q4a_check_gdn(c, "wy");
            const q4g_stream_t s  = st(l);
            auto *             km = &q4fb_gdn_wy_mat_tc_entry;
            Q4_LAUNCH(km, dim3(q4fb_cdiv(c.seq.T_cap, Q4A_GDN_WY_C), (unsigned) c.Hv), dim3(128u), q4kf_gdn_wy_mat_lds,
                      s, c);
            Q4G_CHECK(Q4G(GetLastError)());
            auto * ks = &q4fb_gdn_wy_state_tc_entry;
            Q4_LAUNCH(ks, dim3((unsigned) (c.Hv * 4)), dim3(128u), q4kf_gdn_wy_state_lds, s, c);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        q4g_gdn_wy(st(l), c);
    }
    void gdn_out(const q4_launch & l, const q4a_gdn & a) override { q4g_gdn_out(st(l), a); }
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
    Q4G_NOT_BUILT(ple_gate, q4a_ple, "G10")
    Q4G_NOT_BUILT(ple_conv, q4a_ple, "G10")
    Q4G_NOT_BUILT(embed, q4a_head, "G11")
    Q4G_NOT_BUILT(mtp_in, q4a_head, "G11")
    Q4G_NOT_BUILT(draft_pick, q4a_head, "G11")
#undef Q4G_NOT_BUILT

  private:
    [[noreturn]] static void not_built(const char * fam, const char * pkg) {
        throw q4::error(std::string("GPU backend: the ") + fam + " kernels (" + pkg + ") are not built yet");
    }
    q4g_stream_t st(const q4_launch & l) const { return (q4g_stream_t) stream(l); }
    float *      q8_buf(int dev, uint64_t floats) {
        if ((size_t) dev >= q8_.size()) {
            q8_.resize((size_t) dev + 1, nullptr);
            q8_n_.resize((size_t) dev + 1, 0);
        }
        if (q8_n_[(size_t) dev] < floats) {
            const uint64_t cap = std::max<uint64_t>(floats, 65536u);
            release(dev, q8_[(size_t) dev], q4_mem::device);
            q8_[(size_t) dev]   = nullptr;
            q8_[(size_t) dev]   = static_cast<float *>(alloc(dev, (size_t) cap * sizeof(float), q4_mem::device));
            q8_n_[(size_t) dev] = cap;
            ++scratch_gen_;
        }
        return q8_[(size_t) dev];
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
    std::vector<float *>       att_p_, gdn_wy_, topk_part_;
    std::vector<uint64_t>      att_pn_, gdn_wyn_, topk_part_n_;
    uint64_t                   scratch_gen_ = 0u;
    std::vector<int>           cu_;
    mutable std::vector<int>   sm80_;
    bool                  fast_ = false;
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
