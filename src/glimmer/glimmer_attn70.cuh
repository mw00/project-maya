#pragma once
// engine/src/glimmer/glimmer_attn70.cuh - split-K tensor-core attention for draft-verify rows and for the drafter (Volta)
//
// k_flash_decode_q8_part gives each row its own blocks, so a 16-row verify block reads and dequantizes the K/V cache 16
// times (13 full layers at 98K keys: 119 ms). Here all rows of a block share the 64-key K/V tiles and the scores and
// the values go through the fp16 tensor cores, as in k_gqa_flash_wmma70_prefill; the keys are split over `splits` blocks
// that write unnormalized partials for k_flash_decode_combine. The split bounds come from *d_pos inside the kernel, so
// the grid is fixed and CUDA-graph replays stay valid at any length.
#include "glimmer_kernels.cuh"
#include <mma.h>

namespace strata::glimmer::kernels {

namespace split70 {
constexpr int kKT = wmma70::kKT, kLdKV = wmma70::kLdKV, kLdS = wmma70::kLdS, kLdP = wmma70::kLdP;
constexpr int smem_bytes(int warps) { return 2 * wmma70::kKVBytes + warps * wmma70::kWarpBytes; }
}  // namespace split70

// A warp takes 16 queries: 16 / kHpk consecutive tokens times the kHpk query heads of one KV head.
// Grid: (ceil(T * kHpk / (16 * kWarps)), n_kv, splits), block kWarps * 32, smem split70::smem_bytes(kWarps). head_dim 128.
// kCausal: *d_pos is the first row's position. Otherwise (drafter) it is the K/V length that every row sees.
template <bool kQ8, int kWarps, int kHpk, bool kCausal>
__global__ void __launch_bounds__(kWarps * 32) k_split_attention70(
    const float* __restrict__ q, const void* __restrict__ cache_k, const void* __restrict__ cache_v,
    float* __restrict__ part_o, float2* __restrict__ part_ml, const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, float scale, int splits,
    const int* __restrict__ row_depth = nullptr, const uint32_t* __restrict__ row_mask = nullptr) {
    // row_depth / row_mask (kCausal): the rows are a draft tree. Row i sits at position *d_pos + row_depth[i] and sees the
    // block's rows whose bits are set in row_mask[i].
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    using namespace nvcuda;
    using namespace split70;
    constexpr int kD = 128, kTok = 16 / kHpk;
    extern __shared__ __align__(128) unsigned char smem[];
    __half* s_k = reinterpret_cast<__half*>(smem);
    __half* s_v = reinterpret_cast<__half*>(smem + wmma70::kKVBytes);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    unsigned char* wbase = smem + 2 * wmma70::kKVBytes + warp * wmma70::kWarpBytes;
    float* s_s = reinterpret_cast<float*>(wbase);
    __half* s_q = reinterpret_cast<__half*>(wbase);   // staging only, before the first S tile
    __half* s_p = reinterpret_cast<__half*>(wbase + wmma70::kSBytes);
    float* s_a = reinterpret_cast<float*>(wbase + wmma70::kSBytes + wmma70::kPBytes);

    const int kv_h = static_cast<int>(blockIdx.y), split = static_cast<int>(blockIdx.z);
    const int nv = n_kv * kD;
    const int blk_tok = static_cast<int>(blockIdx.x) * kWarps * kTok;
    const int tok0 = blk_tok + warp * kTok;
    const bool warp_ok = tok0 < T;
    const int len = *d_pos;
    auto key_end = [&](int tok) { return kCausal ? len + tok + 1 : len; };
    auto key_beg = [&](int end) { return (sw_win > 0 && end > sw_win) ? end - sw_win : 0; };
    auto tok_beg = [&](int tok) { return key_beg(row_depth ? len + row_depth[tok] + 1 : key_end(tok)); };
    // The block's keys (the union over its tokens), cut into whole tiles for each split.
    int all_beg = tok_beg(blk_tok);
    if (row_depth) for (int t = blk_tok + 1; t < min(T, blk_tok + kWarps * kTok); ++t) all_beg = min(all_beg, tok_beg(t));
    const int all_end = key_end(min(T, blk_tok + kWarps * kTok) - 1);
    const int per = ((all_end - all_beg + kKT - 1) / kKT + splits - 1) / splits * kKT;
    const int blk_beg = all_beg + split * per, blk_end = min(all_end, blk_beg + per);
    // The warp's keys, and those of the lane pair's query sr.
    const int warp_beg = row_depth && kTok > 1 ? all_beg : (tok0 < T ? tok_beg(tok0) : 0), warp_end = key_end(min(T, tok0 + kTok) - 1);
    const int sr = lane >> 1, sc0 = (lane & 1) * (kKT / 2);
    const int my_tok = tok0 + sr / kHpk;
    const int my_end = (my_tok < T) ? key_end(my_tok) : 0, my_beg = (my_tok < T) ? tok_beg(my_tok) : 0;
    const uint32_t my_mask = (row_mask && my_tok < T) ? row_mask[my_tok] : 0xffffffffu;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[8];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) wmma::fill_fragment(o[dt], 0.0f);
    if (warp_ok) {
        for (int i = lane; i < 16 * 32; i += 32) {
            const int r = i >> 5, c = (i & 31) * 4, tok = min(tok0 + r / kHpk, T - 1);
            const float4 v = *reinterpret_cast<const float4*>(
                q + (static_cast<size_t>(tok) * n_head + kv_h * kHpk + r % kHpk) * kD + c);
            __half2* dst = reinterpret_cast<__half2*>(s_q + r * kLdKV + c);
            dst[0] = __floats2half2_rn(v.x, v.y);
            dst[1] = __floats2half2_rn(v.z, v.w);
        }
        __syncwarp();
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) wmma::load_matrix_sync(qa[kc], s_q + kc * 16, kLdKV);
        __syncwarp();
    }
    float m = -1e30f, l = 0.0f;

    for (int kt0 = blk_beg; kt0 < blk_end; kt0 += kKT) {
        const int kt_len = min(kKT, blk_end - kt0);
        for (int idx = tid; idx < kKT * 16; idx += kWarps * 32) {
            const int lt = idx >> 4, lc = (idx & 15) * 8;
            __half hk[8], hv[8];
            if (lt >= kt_len) {   // past the last key: zero, so the tile's unused rows add nothing
                *reinterpret_cast<int4*>(hk) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(hv) = make_int4(0, 0, 0, 0);
            } else if constexpr (kQ8) {
                const int slot = swa_slot(kt0 + lt, sw_win), stride = kv8_stride(n_kv, kD), e0 = kv_h * kD + lc;
                const int8_t* kc8 = static_cast<const int8_t*>(cache_k) + static_cast<size_t>(slot) * stride;
                const int8_t* vc8 = static_cast<const int8_t*>(cache_v) + static_cast<size_t>(slot) * stride;
                const float ks = __half2float(reinterpret_cast<const __half*>(kc8 + nv)[e0 >> 5]);
                const float vs = __half2float(reinterpret_cast<const __half*>(vc8 + nv)[e0 >> 5]);
                const int2 kq = *reinterpret_cast<const int2*>(kc8 + e0);
                const int2 vq = *reinterpret_cast<const int2*>(vc8 + e0);
                const int8_t* kb = reinterpret_cast<const int8_t*>(&kq);
                const int8_t* vb = reinterpret_cast<const int8_t*>(&vq);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hk[j] = __float2half_rn(static_cast<float>(kb[j]) * ks);
                    hv[j] = __float2half_rn(static_cast<float>(vb[j]) * vs);
                }
            } else {
                const size_t off = static_cast<size_t>(swa_slot(kt0 + lt, sw_win)) * nv + kv_h * kD + lc;
                *reinterpret_cast<int4*>(hk) = *reinterpret_cast<const int4*>(static_cast<const __half*>(cache_k) + off);
                *reinterpret_cast<int4*>(hv) = *reinterpret_cast<const int4*>(static_cast<const __half*>(cache_v) + off);
            }
            *reinterpret_cast<int4*>(s_k + lt * kLdKV + lc) = *reinterpret_cast<const int4*>(hk);
            *reinterpret_cast<int4*>(s_v + lt * kLdKV + lc) = *reinterpret_cast<const int4*>(hv);
        }
        __syncthreads();
        if (warp_ok && kt0 < warp_end && kt0 + kt_len > warp_beg) {
#pragma unroll
            for (int nt = 0; nt < kKT / 16; ++nt) {   // S = Q K^T: 16 queries x 64 keys
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
                wmma::fill_fragment(sf, 0.0f);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                    wmma::load_matrix_sync(kb, s_k + nt * 16 * kLdKV + kc * 16, kLdKV);
                    wmma::mma_sync(sf, qa[kc], kb, sf);
                }
                wmma::store_matrix_sync(s_s + nt * 16, sf, kLdS, wmma::mem_row_major);
            }
            __syncwarp();
            // Online softmax of query sr over this tile; each lane of the pair takes 32 columns.
            float tmax = -1e30f;
            for (int j = 0; j < kKT / 2; ++j) {
                const int c = sc0 + j, t = kt0 + c;
                const float x = (c < kt_len && t >= my_beg && t < my_end && (t < len || !kCausal || (my_mask >> (t - len) & 1u))) ? s_s[sr * kLdS + c] * scale : -1e30f;
                s_s[sr * kLdS + c] = x;
                tmax = fmaxf(tmax, x);
            }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            const float m_new = fmaxf(m, tmax);
            const float alpha = expf(m - m_new);
            float sum = 0.0f;
            for (int j = 0; j < kKT / 2; ++j) {
                const int c = sc0 + j;
                const float x = s_s[sr * kLdS + c];
                const float p = (x > -1e29f) ? expf(x - m_new) : 0.0f;
                sum += p;
                s_p[sr * kLdP + c] = __float2half_rn(p);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            l = l * alpha + sum;
            m = m_new;
#pragma unroll
            for (int j = 0; j < 8; ++j) s_a[sr * 16 + (lane & 1) * 8 + j] = alpha;
            __syncwarp();
            // O = O * alpha (a row's factor sits at the row's elements of an accumulator fragment), then O += P V.
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> af;
            wmma::load_matrix_sync(af, s_a, 16, wmma::mem_row_major);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int e = 0; e < af.num_elements; ++e) o[dt].x[e] *= af.x[e];
            }
#pragma unroll
            for (int kk = 0; kk < kKT / 16; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                wmma::load_matrix_sync(pa, s_p + kk * 16, kLdP);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                    wmma::load_matrix_sync(vb, s_v + kk * 16 * kLdKV + dt * 16, kLdKV);
                    wmma::mma_sync(o[dt], pa, vb, o[dt]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if (!warp_ok) return;
    auto part = [&](int r) {
        return (static_cast<size_t>(tok0 + r / kHpk) * n_head + kv_h * kHpk + r % kHpk) * splits + split;
    };
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        wmma::store_matrix_sync(s_s, o[dt], 16, wmma::mem_row_major);
        __syncwarp();
        if (my_tok < T) {
            const float4* src = reinterpret_cast<const float4*>(s_s + sr * 16 + (lane & 1) * 8);
            float4* dst = reinterpret_cast<float4*>(part_o + part(sr) * kD + dt * 16 + (lane & 1) * 8);
            dst[0] = src[0];
            dst[1] = src[1];
        }
        __syncwarp();
    }
    if ((lane & 1) == 0 && my_tok < T) part_ml[part(sr)] = make_float2(m, l);
#endif
}

}  // namespace strata::glimmer::kernels
