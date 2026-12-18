// Project Maya - qwen4moe
//
// gpu/q4g_attn_fast.cu - CUDA / HIP / emulation launchers for fast T = 1 GQA attention and MoE router
// (gpu/q4k_attn_fast.h).
//
#include "q4k_attn_fast.h"
#include "q4k_qsa.h"

template <int NT, int GRP_C = 0, uint32_t KT_C = 0xffffffffu>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_fast_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_fast<NT, GRP_C, KT_C>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_fast_merge_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_fast_merge<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_router_fast_entry(const q4a_router a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_router_fast<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_router_v2_entry(const q4a_router a) {
    q4k_router_v2<NT>(q4_item(), a);
}

#if defined(Q4_GPU_CUDA)
__global__ void Q4_LAUNCH_BOUNDS(q4k_attn_fast_nt) q4k_router_v2_top8_entry(const q4a_router a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_router_v2_top8(q4_item(), lds, a);
}
#endif

#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
// One warp (32 threads) per row of attn_prep (hd = 256, or idim = 128, Q8_0 KV, n_rot in {0,64,128,256}):
// zero shared memory, zero __syncthreads(), coalesced 32-lane loads/stores and warp-shuffle norm + Q8_0 quant.
__global__ void Q4_LAUNCH_BOUNDS(32) q4k_attn_prep_fast_entry(const q4a_attn_prep a) {
    const q4_item   it;
    const q4_step & st = *a.seq.step;
    const int       t  = it.by();
    if (t >= st.T) {
        return;
    }
    const int r   = it.bx();
    const int hd  = a.kv.hd;
    const int nkv = a.kv.nkv;
    const int l   = it.tid();

    int           kind = -1, h = 0, n = 0;
    const float * src = nullptr;
    const float * w   = nullptr;
    if (r < a.nh) {
        kind = 0; h = r; n = hd;
        src = a.qg + (int64_t) t * a.ldqg + (int64_t) h * 2 * hd;
        w   = a.q_norm;
    } else if (r < a.nh + nkv) {
        kind = 1; h = r - a.nh; n = hd;
        src = a.k + (int64_t) t * a.ldk + (int64_t) h * hd;
        w   = a.k_norm;
    } else if (r < a.nh + 2 * nkv) {
        kind = 2; h = r - a.nh - nkv; n = hd;
        src = a.v + (int64_t) t * a.ldv + (int64_t) h * hd;
    } else if (r < a.nh + 2 * nkv + a.ih) {
        kind = 3; h = r - a.nh - 2 * nkv; n = a.idim;
        src = a.iq + (int64_t) t * a.ldiq + (int64_t) h * a.idim;
        w   = a.iq_norm;
    } else {
        return;
    }

    float x[8];
    const int K = n >> 5;  // 8 for hd=256, 4 for idim=128
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        x[k] = (k < K) ? src[k * 32 + l] : 0.0f;
    }

    if (kind != 2) {
        float ss = 0.0f;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            if (k < K) {
                ss = q4x_fma(x[k], x[k], ss);
            }
        }
        Q4_UNROLL
        for (int off = 16; off >= 1; off >>= 1) {
            ss += q4_shfl_xor(it, ss, off);
        }
        const float scale = 1.0f / q4_sqrtf(ss / (float) n + a.eps);
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            if (k < K) {
                x[k] = (x[k] * scale) * w[k * 32 + l];
            }
        }
        if (a.n_rot > 0) {
            const float * rope = q4a_rope_rows(a.seq) + (int64_t) t * a.n_rot;
            if (a.n_rot == 64) {
                const float c = rope[2 * l], s = rope[2 * l + 1];
                const float x0 = x[0], x1 = x[1];
                x[0] = x0 * c - x1 * s;
                x[1] = x0 * s + x1 * c;
            } else if (a.n_rot == 128) {
                Q4_UNROLL
                for (int k = 0; k < 2; ++k) {
                    const int   ic = k * 32 + l;
                    const float c = rope[2 * ic], s = rope[2 * ic + 1];
                    const float x0 = x[k], x1 = x[k + 2];
                    x[k]     = x0 * c - x1 * s;
                    x[k + 2] = x0 * s + x1 * c;
                }
            } else if (a.n_rot == 256) {
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    const int   ic = k * 32 + l;
                    const float c = rope[2 * ic], s = rope[2 * ic + 1];
                    const float x0 = x[k], x1 = x[k + 4];
                    x[k]     = x0 * c - x1 * s;
                    x[k + 4] = x0 * s + x1 * c;
                }
            }
        }
    }

    if (kind == 0) {
        float * qo = a.q + ((int64_t) t * a.nh + h) * hd;
        float * go = a.gate + ((int64_t) t * a.nh + h) * hd;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            qo[k * 32 + l] = x[k];
            go[k * 32 + l] = src[hd + k * 32 + l];
        }
    } else if (kind == 1 || kind == 2) {
        uint8_t * dst = kind == 1 ? q4a_k_row(a.kv, st.slot, st.n0 + t, h)
                                  : q4a_v_row(a.kv, st.slot, st.n0 + t, h);
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            float amax = q4_fabsf(x[k]);
            Q4_UNROLL
            for (int off = 16; off >= 1; off >>= 1) {
                const float o = q4_shfl_xor(it, amax, off);
                amax          = amax > o ? amax : o;
            }
            const float    d  = amax / 127.0f;
            const float    id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t *      b  = dst + k * 34;
            if (l == 0) {
                *reinterpret_cast<uint16_t *>(b) = q4_f32_to_f16(d);
            }
            b[2 + l] = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(x[k] * id)) & 0xffu);
        }
    } else {
        float * qo = a.iq_out + ((int64_t) t * a.ih + h) * a.idim;
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            qo[k * 32 + l] = x[k];
        }
    }
}

// Fast QSA pool scoring for idim = 128, ih = 4, Q8_0 KV, T <= 8:
// 64 threads/block = 4 half-warps (4 pools/iteration), sharing iq[4][128] in LDS and decoding Q8_0 once across all 4 heads.
// Grid-strided over p so small contexts never launch tens of thousands of idle CTAs, while long contexts reuse LDS qs.
__global__ void Q4_LAUNCH_BOUNDS(64) q4k_qsa_score_fast_entry(const q4a_qsa_sel a) {
    Q4_DYNAMIC_SMEM(float, qs);
    const q4_item   it;
    const q4_step & st = *a.seq.step;
    const int       y  = it.by();
    const int       t  = a.t0 + y;
    if (t >= st.T) {
        return;
    }
    const int pad = q4a_kpool_pad(st.n_pools);
    const int p0  = it.bx() * 4 + (it.tid() >> 4);
    if (p0 >= pad) {
        return;
    }
    for (int i = it.tid(); i < 4 * 128; i += 64) {
        qs[i] = a.iq[(int64_t) t * 512 + i];
    }
    q4_sync(it);

    const int nv     = q4a_pools_visible(st.n_pools, st.n0 + t, a.kp);
    const int lane   = it.tid() & 15;
    const int blk    = lane >> 2;
    const int sub    = lane & 3;
    const int stride = it.nbx() * 4;
    float *   row    = a.score + (int64_t) y * a.ld_score;

    for (int p = p0; p < pad; p += stride) {
        // The padded pool count and stride are multiples of four. Skip whole blocks
        // together; both half-warps must still participate in the final q4_sum16.
        if ((p & ~3) >= nv) {
            if (lane == 0) {
                row[p] = q4k_ninf();
            }
            continue;
        }
        float kv[8] = {};
        if (p < nv) {
            const uint8_t *  key = q4a_pool_key(a.kv, st.slot, p, a.kp, 128);
            const uint8_t *  bp  = key + blk * 34;
            const float      d   = q4d_f16(*reinterpret_cast<const uint16_t *>(bp));
            const uint16_t * qp  = reinterpret_cast<const uint16_t *>(bp + 2 + sub * 8);
            Q4_UNROLL
            for (int m = 0; m < 4; ++m) {
                const uint16_t qw = qp[m];
                kv[2 * m]         = (float) (int8_t) (qw & 0xffu) * d;
                kv[2 * m + 1]     = (float) (int8_t) (qw >> 8) * d;
            }
        }

        float s = 0.0f;
        Q4_UNROLL
        for (int h = 0; h < 4; ++h) {
            const float * qh  = qs + h * 128 + lane * 8;
            const q4f_w4  q0  = q4f_ld16(qh);
            const q4f_w4  q1  = q4f_ld16(qh + 4);
            float         acc = 0.0f;
            acc = q4x_fma(q4_as_f32(q0.v[0]), kv[0], acc);
            acc = q4x_fma(q4_as_f32(q0.v[1]), kv[1], acc);
            acc = q4x_fma(q4_as_f32(q0.v[2]), kv[2], acc);
            acc = q4x_fma(q4_as_f32(q0.v[3]), kv[3], acc);
            acc = q4x_fma(q4_as_f32(q1.v[0]), kv[4], acc);
            acc = q4x_fma(q4_as_f32(q1.v[1]), kv[5], acc);
            acc = q4x_fma(q4_as_f32(q1.v[2]), kv[6], acc);
            acc = q4x_fma(q4_as_f32(q1.v[3]), kv[7], acc);
            const float dh = q4_sum16(it, acc);
            s              = s + q4_max(dh, 0.0f) * a.wgt;
        }
        if (lane == 0) {
            row[p] = p < nv ? s + 0.0f : q4k_ninf();
        }
    }
}

// Fast QSA tail (idim = 128, Q8_0 KV, T <= 8): 1 warp per token, zero LDS, zero barriers.
__global__ void Q4_LAUNCH_BOUNDS(32) q4k_qsa_tail_fast_entry(const q4a_qsa_pool a) {
    const q4_item   it;
    const q4_step & st = *a.seq.step;
    const int       t  = it.bx();
    if (t >= st.T) {
        return;
    }
    const int     c0  = st.n_pools * a.kp > st.n0 ? st.n_pools * a.kp : st.n0;
    const int     c   = st.n0 + t;
    const int     l   = it.tid();
    const float * src = a.kraw + (int64_t) t * a.ldk;

    float x[4];
    Q4_UNROLL
    for (int k = 0; k < 4; ++k) {
        x[k] = src[k * 32 + l];
    }

    uint8_t * dst_ka = a.ka.base != nullptr
                           ? q4a_state_at(a.ka, st.slot) + (uint64_t) c * q4a_kv_row_bytes(a.kv.kv_type, 128)
                           : nullptr;
    uint8_t * dst_pk = c >= c0 ? q4a_pool_raw_key(a.st, st.slot, c % a.kp, a.kv.kv_type, 128) : nullptr;
    if (dst_ka == nullptr && dst_pk == nullptr) {
        return;
    }

    Q4_UNROLL
    for (int k = 0; k < 4; ++k) {
        float amax = q4_fabsf(x[k]);
        Q4_UNROLL
        for (int off = 16; off >= 1; off >>= 1) {
            const float o = q4_shfl_xor(it, amax, off);
            amax          = amax > o ? amax : o;
        }
        const float    d  = amax / 127.0f;
        const float    id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t h  = q4_f32_to_f16(d);
        const uint8_t  q  = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(x[k] * id)) & 0xffu);
        if (dst_ka != nullptr) {
            uint8_t * b = dst_ka + k * 34;
            if (l == 0) {
                *reinterpret_cast<uint16_t *>(b) = h;
            }
            b[2 + l] = q;
        }
        if (dst_pk != nullptr) {
            uint8_t * b = dst_pk + k * 34;
            if (l == 0) {
                *reinterpret_cast<uint16_t *>(b) = h;
            }
            b[2 + l] = q;
        }
    }
}

__global__ void Q4_LAUNCH_BOUNDS(64) q4k_qsa_pool_dec_entry(const q4a_qsa_pool a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_pool<64>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
// 8-warp (256-thread) parallel Q8_0 pool builder for idim == 128:
// loads 8 consecutive pool cells in parallel (8x MLP hiding DRAM latency), stages into 4 KB SMEM, and sums in exact
// ascending m = 0..kp-1 order (0-ULP bit-exact to q4k_qsa_pool).
__global__ void Q4_LAUNCH_BOUNDS(256) q4k_qsa_pool_q8_dec_entry(const q4a_qsa_pool a) {
    const q4_item   it;
    const q4_step & st = *a.seq.step;
    const int       p  = st.pool0 + it.bx();
    if (p >= st.n_pools) {
        return;
    }
    const int tid = it.tid();  // 0..255
    const int w   = tid >> 5;  // 0..7
    const int l   = tid & 31;  // 0..31
    const int kp  = a.kp;
    Q4_DYNAMIC_SMEM(float, sm_buf);  // 8 * 128 floats = 4 KB
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int mb = 0; mb < kp; mb += 8) {
        const int m = mb + w;
        if (m < kp) {
            const int c = p * kp + m;
            float *   dst_w = sm_buf + w * 128;
            if (c < st.n0) {
                const uint8_t * row = q4a_pool_raw_key(a.st, st.slot, c % kp, q4a_kv_q8_0, 128);
                Q4_UNROLL for (int k = 0; k < 4; ++k) {
                    const uint8_t * b  = row + k * 34;
                    const float     dh = q4_f16_to_f32(*reinterpret_cast<const uint16_t *>(b));
                    dst_w[k * 32 + l]  = (float) (int8_t) b[2 + l] * dh;
                }
            } else {
                const float * src = a.kraw + (int64_t) (c - st.n0) * a.ldk;
                Q4_UNROLL for (int k = 0; k < 4; ++k) {
                    const float x    = src[k * 32 + l];
                    float       amax = q4_fabsf(x);
                    Q4_UNROLL for (int off = 16; off >= 1; off >>= 1) {
                        const float o = q4_shfl_xor(it, amax, off);
                        amax          = amax > o ? amax : o;
                    }
                    const float    d  = amax / 127.0f;
                    const float    id = d != 0.0f ? 1.0f / d : 0.0f;
                    const uint16_t h  = q4_f32_to_f16(d);
                    const float    dh = q4_f16_to_f32(h);
                    const uint8_t  q  = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(x * id)) & 0xffu);
                    dst_w[k * 32 + l] = (float) (int8_t) q * dh;
                }
            }
        }
        q4_sync(it);
        if (w == 0) {
            const int cnt = (kp - mb < 8) ? (kp - mb) : 8;
            for (int j = 0; j < cnt; ++j) {
                const float * src_w = sm_buf + j * 128;
                Q4_UNROLL for (int k = 0; k < 4; ++k) {
                    const float v = src_w[k * 32 + l];
                    acc[k]        = (mb == 0 && j == 0) ? v : (acc[k] + v);
                }
            }
        }
        if (mb + 8 < kp) {
            q4_sync(it);
        }
    }
    if (w == 0) {
        const float inv_kp = 1.0f / (float) kp;
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            sm_buf[k * 32 + l] = acc[k] * inv_kp;
        }
    }
    q4_sync(it);
    q4k_norm_rope16(it, sm_buf, 128, tid < 16, a.eps, a.k_norm,
                    a.n_rot > 0 ? q4a_rope_pool_rows(a.seq) + (int64_t) (p - st.pool0) * a.n_rot : nullptr,
                    a.n_rot);
    if (w == 0) {
        uint8_t * dst = q4a_pool_key(a.kv, st.slot, p, kp, 128);
        Q4_UNROLL for (int k = 0; k < 4; ++k) {
            const float x    = sm_buf[k * 32 + l];
            float       amax = q4_fabsf(x);
            Q4_UNROLL for (int off = 16; off >= 1; off >>= 1) {
                const float o = q4_shfl_xor(it, amax, off);
                amax          = amax > o ? amax : o;
            }
            const float    d  = amax / 127.0f;
            const float    id = d != 0.0f ? 1.0f / d : 0.0f;
            const uint16_t h  = q4_f32_to_f16(d);
            const uint8_t  q  = (uint8_t) ((uint32_t) q4k_trunc_i32(q4x_roundf(x * id)) & 0xffu);
            uint8_t *      b  = dst + k * 34;
            if (l == 0) {
                *reinterpret_cast<uint16_t *>(b) = h;
            }
            b[2 + l] = q;
        }
    }
}
#endif

void q4g_qsa_pool_fast(q4g_stream_t s, const q4a_qsa_pool & a, int pools_cap) {
    const uint64_t lds = q4k_qsa_pool_check(a, pools_cap);
    if (pools_cap > 0) {
        const int max_new = (a.kp > 0 && a.seq.T_cap > 0) ? ((a.seq.T_cap + a.kp - 1) / a.kp + 1) : pools_cap;
        const int eff_cap = max_new < pools_cap ? max_new : pools_cap;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (a.kv.kv_type == q4a_kv_q8_0 && a.idim == 128) {
            auto * kp = &q4k_qsa_pool_q8_dec_entry;
            Q4_LAUNCH(kp, dim3((unsigned) eff_cap, 1u, 1u), dim3(256u), 8u * 128u * sizeof(float), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        } else
#endif
        {
            auto * kp = &q4k_qsa_pool_dec_entry;
            Q4_LAUNCH(kp, dim3((unsigned) ((eff_cap + 3) / 4), 1u, 1u), dim3(64u), (size_t) lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
    auto * k = &q4k_qsa_tail_fast_entry;
    Q4_LAUNCH(k, dim3((unsigned) a.seq.T_cap, 1u, 1u), dim3(32u), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_attn_prep_fast(q4g_stream_t s, const q4a_attn_prep & a) {
    const unsigned rows = (unsigned) (a.nh + 2 * a.kv.nkv + (a.iq != nullptr ? a.ih : 0));
    auto *         k    = &q4k_attn_prep_fast_entry;
    Q4_LAUNCH(k, dim3(rows, (unsigned) a.seq.T_cap, 1u), dim3(32u), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4k_qsa_topk_dec_entry(const q4a_qsa_sel a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_topk_fast<256>(q4_item(), lds, a);
}

void q4g_qsa_score_fast(q4g_stream_t s, const q4a_qsa_sel & a0, int32_t max_pools, int n_cu) {
    q4a_qsa_sel a = a0;
    a.t0          = 0;
    const int32_t pad     = q4a_kpool_pad(max_pools);
    const int32_t full_gx = (pad + 3) / 4;
    const int32_t cap_gx  = (n_cu > 0 ? n_cu * 2 : full_gx);
    const int32_t gx      = full_gx < cap_gx ? full_gx : cap_gx;
    auto *        k       = &q4k_qsa_score_fast_entry;
    Q4_LAUNCH(k, dim3((unsigned) gx, (unsigned) a.seq.T_cap, 1u), dim3(64u), 4u * 128u * sizeof(float), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
    auto * kt = &q4k_qsa_topk_dec_entry;
    Q4_LAUNCH(kt, dim3((unsigned) a0.seq.T_cap, 1u, 1u), dim3(256u), q4k_qsa_topk_fast_lds(), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

void q4g_attn_fast(q4g_stream_t s, const q4a_attn & a0) {
    (void) q4k_attn_args_check(a0, a0.seq.T_cap);
    q4a_attn       a     = a0;
    a.t0                 = 0;
    const int32_t  slots = a.fast_slots > 0 ? a.fast_slots : q4a_attn_slots;
    if (slots < 1 || slots > q4k_attn_fast_nt) {
        throw q4::error("q4g_attn_fast: fast_slots out of range (1..256)");
    }
    a.fast_slots         = slots;
    const int      grp   = a.nh / a.kv.nkv;
    uint64_t       lds   = q4k_attn_fast_lds(grp);
    {
        void (*k)(const q4a_attn) = &q4k_attn_fast_entry<q4k_attn_fast_nt, 0, 0xffffffffu>;
        if (grp == 8) {
            if (a.kv.kv_type == q4a_kv_q8_0) {
                k = &q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_q8_0>;
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
                lds = q4k_al16(8u * 256u * 4u) + q4k_al16(8u * 32u * 4u) + q4k_al16(32u * 4u) +
                      q4k_al16(6u * 8u * 4u);
#endif
            } else if (a.kv.kv_type == q4a_kv_f16) {
                k = &q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_f16>;
            } else if (a.kv.kv_type == q4a_kv_f32) {
                k = &q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_f32>;
            }
        }
        Q4_LAUNCH(k, dim3((unsigned) slots, (unsigned) a.kv.nkv, (unsigned) a.seq.T_cap),
                  dim3((unsigned) q4k_attn_fast_nt), (size_t) lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    {
        auto * k = &q4k_attn_fast_merge_entry<q4k_attn_fast_nt>;
        Q4_LAUNCH(k, dim3((unsigned) a.nh, (unsigned) a.seq.T_cap, 1u), dim3((unsigned) q4k_attn_fast_nt),
                  (size_t) (slots * 4), s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

#if defined(Q4_GPU_CUDA)
// Single-warp (32-thread, 8 elements/thread) router for ne = 256, k0 <= 16, n_groups <= 1:
// zero shared memory, zero __syncthreads(), pure warp-shuffle reductions.
__global__ void Q4_LAUNCH_BOUNDS(32) q4k_router_fast_warp_entry(const q4a_router a) {
    const q4_item it;
    const int     t = it.bx();
    if (t >= a.T) {
        return;
    }
    const int     lane   = it.tid();
    const int     k_il   = a.k_il > 0 ? a.k_il : a.k0;
    const float * logits = a.logits + (int64_t) t * a.ne;

    float lv[8];
    float mx = q4_neg_inf();
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        lv[k] = logits[k * 32 + lane];
        mx    = q4_max(mx, lv[k]);
    }
    Q4_UNROLL
    for (int off = 16; off >= 1; off >>= 1) {
        mx = q4_max(mx, q4_shfl_xor(it, mx, off));
    }

    float ev[8];
    float sum = 0.0f;
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        ev[k] = __expf(lv[k] - mx);
        sum += ev[k];
    }
    Q4_UNROLL
    for (int off = 16; off >= 1; off >>= 1) {
        sum += q4_shfl_xor(it, sum, off);
    }

    const float inv_sum = 1.0f / sum;
    float       pm[8];
    Q4_UNROLL
    for (int k = 0; k < 8; ++k) {
        pm[k] = ev[k] * inv_sum;
    }

    int32_t my_sel = 0;
    float   my_w   = 0.0f;
    for (int j = 0; j < a.k0; ++j) {
        q4m_pick best;
        best.v = pm[0];
        best.i = lane;
        Q4_UNROLL
        for (int k = 1; k < 8; ++k) {
            q4m_pick o;
            o.v  = pm[k];
            o.i  = k * 32 + lane;
            best = q4m_pick_better(best, o);
        }
        Q4_UNROLL
        for (int off = 16; off >= 1; off >>= 1) {
            q4m_pick o;
            o.v  = q4_shfl_xor(it, best.v, off);
            o.i  = q4_shfl_xor(it, best.i, off);
            best = q4m_pick_better(best, o);
        }
        const int hit = ((best.i & 31) == lane) ? (best.i >> 5) : -1;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            if (k == hit) {
                pm[k] = q4_neg_inf();
            }
        }
        if (lane == j) {
            my_sel = best.i;
            my_w   = best.v;
        }
    }

    // Compensated sum across lanes 0 .. k0 - 1 in lane 0
    float sp = my_w;
    float c2 = 0.0f;
    for (int j = 1; j < a.k0; ++j) {
        const float wv = q4_shfl(it, my_w, j);
        if (lane == 0) {
            const float tt  = sp + wv;
            const float z   = tt - sp;
            const float err = (sp - (tt - z)) + (wv - z);
            c2              = c2 + err;
            sp              = tt;
        }
    }
    float wclamp = lane == 0 ? fmaxf(sp + c2, q4m_weight_sum_floor) : 0.0f;
    wclamp       = q4_shfl(it, wclamp, 0);

    if (lane < a.k0) {
        a.wts[(int64_t) t * a.k0 + lane] = my_w / wclamp;
        a.sel[(int64_t) t * a.k0 + lane] = my_sel;
    }
    if (a.counts != nullptr && lane < k_il && lane < a.k0) {
        q4_atomic_add(&a.counts[my_sel], 1);
    }
    if (lane == 0) {
        a.sg[t] = (1.0f / (1.0f + __expf(-a.sg_logit[t])));
    }
}
#endif

void q4g_router_fast(q4g_stream_t s, const q4a_router & a) {
    q4a_check_router(a);
#if defined(Q4_GPU_CUDA)
    auto * kw = &q4k_router_fast_warp_entry;
    Q4_LAUNCH(kw, dim3((unsigned) a.T), dim3(32u), 0, s, a);
#else
    const size_t lds = (256u + 16u + 16u + 16u) * sizeof(float);
    auto *       k   = &q4k_router_fast_entry<q4k_attn_fast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.T), dim3((unsigned) q4k_attn_fast_nt), lds, s, a);
#endif
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_router_v2(q4g_stream_t s, const q4a_router & a) {
    q4a_check_router(a);
#if defined(Q4_GPU_CUDA)
    if (a.T <= 8 && a.k0 <= 8) {
        constexpr size_t lds = 64u * (sizeof(float) + sizeof(int32_t));
        auto *           k   = &q4k_router_v2_top8_entry;
        Q4_LAUNCH(k, dim3((unsigned) a.T), dim3((unsigned) q4k_attn_fast_nt), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    if (a.T <= 8) {
        auto * k = &q4k_router_v2_entry<32>;
        Q4_LAUNCH(k, dim3((unsigned) a.T), dim3(32u), 0u, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    const unsigned gx = (unsigned) ((a.T + 7) / 8);
    auto *         k  = &q4k_router_v2_entry<q4k_attn_fast_nt>;
    Q4_LAUNCH(k, dim3(gx), dim3((unsigned) q4k_attn_fast_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_attn_fast_check() {
    q4g_check_kernel(&q4k_attn_fast_entry<q4k_attn_fast_nt, 0, 0xffffffffu>, q4k_attn_fast_nt, "q4k_attn_fast<256>");
    q4g_check_kernel(&q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_q8_0>, q4k_attn_fast_nt, "q4k_attn_fast<256, 8, q8_0>");
    q4g_check_kernel(&q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_f16>, q4k_attn_fast_nt, "q4k_attn_fast<256, 8, f16>");
    q4g_check_kernel(&q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_f32>, q4k_attn_fast_nt, "q4k_attn_fast<256, 8, f32>");
    q4g_check_kernel(&q4k_attn_fast_merge_entry<q4k_attn_fast_nt>, q4k_attn_fast_nt, "q4k_attn_fast_merge<256>");
    q4g_check_kernel(&q4k_router_fast_entry<q4k_attn_fast_nt>, q4k_attn_fast_nt, "q4k_router_fast<256>");
    q4g_check_kernel(&q4k_router_v2_entry<q4k_attn_fast_nt>, q4k_attn_fast_nt, "q4k_router_v2<256>");
#if defined(Q4_GPU_CUDA)
    q4g_check_kernel(&q4k_router_fast_warp_entry, 32, "q4k_router_fast_warp");
    q4g_check_kernel(&q4k_router_v2_top8_entry, q4k_attn_fast_nt, "q4k_router_v2_top8");
    q4g_check_kernel(&q4k_router_v2_entry<32>, 32, "q4k_router_v2<32>");
#endif
#if defined(Q4_GPU_CUDA) || (defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU))
    q4g_check_kernel(&q4k_attn_prep_fast_entry, 32, "q4k_attn_prep_fast");
    q4g_check_kernel(&q4k_qsa_score_fast_entry, 64, "q4k_qsa_score_fast");
    q4g_check_kernel(&q4k_qsa_tail_fast_entry, 32, "q4k_qsa_tail_fast");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_qsa_pool_q8_dec_entry, 256, "q4k_qsa_pool_q8_dec");
#endif
#endif
}
