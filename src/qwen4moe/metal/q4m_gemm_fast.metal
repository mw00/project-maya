// Project Maya - qwen4moe
//
// q4m_gemm_fast.metal - the fast prompt GEMM of the Metal backend (docs/qwen4moe/GPU_DESIGN.md 4.3, 5.7): the
// matrix-unit body of a prompt-sized product (T > 8) and of the grouped MoE launch (q4a_mm::tiles, 4.7) on an Apple
// GPU, through simdgroup_matrix. It runs only on the prompt fast path (q4_dev_fb::set_prompt_fast, never under
// --repeatable); the canonical q4m_gemm_<T> (q4m_mm.metal) keeps the bits of the GEMV's column.
//
// The tile (ggml-metal's kernel_mul_mm is the pattern): a work-group of 128 threads (four SIMD-groups) computes 64 rows
// of w by 32 columns of x, K in rounds of 32 values. Each round the threads decode the 64 x 32 weights (two threads a
// row, 16 values each, through the canonical decoders q4d<TYPE>::run, so a weight value is exact before it is stored)
// and stage the 32 x 32 activations in group-local memory, both as 8 x 8 blocks; then each SIMD-group multiplies its
// 32 rows by 16 columns (4 x 2 blocks of 8 x 8) into FP32 accumulators, C^T = X . W^T, so a block of C^T has the
// layout of y ([t][r]). The epilogue goes through group-local memory and q4k_mm_store (every epilogue of q4a_mm, the
// column gather / scatter, the F8_E4M3 tensor scale).
//
// Precision. Weights and activations stay FP32 in group-local memory, so the products are the canonical path's and only
// their order of summation differs (the matrix unit's 8-value steps, accumulated in FP32): N(1e-5) against the
// canonical GEMM in tests/qwen4moe/metal/test_gemm_fast_metal.cpp (measured worst 0.11 of that bar, at the model's
// shapes and T = 512), and no F16 overflow, so no per-row or per-column scale as in gpu/q4k_gemm.h's F16 path. F16
// weights in group-local memory (ggml's choice) measured no faster on the M4 Max at the model's shapes. On the real
// model (Qwen4-35B-A3B UD-Q6_K_XL, a 512-token prompt) the logits after the prompt are within KL 6e-8 of the
// canonical path's and the perplexity over the prompt 2.2860 against 2.2864.
//
// Grids (metal/q4m_backend.cpp): dense, (ceil(n_out / 64), ceil(T / 32)); grouped, (ceil(n_out / 64), 2 * n_tiles),
// tile tiles[3 * (y / 2)] = (expert, first packed column, columns <= 64) and y % 2 its first or second 32 columns.
// The products skip the 8-column blocks past the tile's last column (a narrow expert tile at a short prompt), and rows
// past n_out read the last row (computed, not stored). An expert that is not on the device
// (experts[e] == nullptr) leaves its slots unwritten, as the canonical body does.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_gemm.h"

constant constexpr int q4m_gf_nt = 128;  // threads a work-group: four SIMD-groups
constant constexpr int q4m_gf_bm = 64;   // rows of w a work-group
constant constexpr int q4m_gf_bn = 32;   // columns of x a work-group
constant constexpr int q4m_gf_bk = 32;   // values of K a round

// K bytes at p (2-byte aligned) as K / 4 little-endian words: 32-bit loads where p allows them, else 16-bit pairs
template <int K>
inline void q4m_gf_words(const uint8_t * p, thread uint32_t (&w)[K / 4]) {
    if ((((uintptr_t) p) & 3u) == 0u) {
        for (int j = 0; j < K / 4; ++j) {
            w[j] = reinterpret_cast<const uint32_t *>(p)[j];
        }
    } else {
        for (int j = 0; j < K / 4; ++j) {
            const ushort * q = reinterpret_cast<const ushort *>(p);
            w[j]             = (uint32_t) q[2 * j] | ((uint32_t) q[2 * j + 1] << 16);
        }
    }
}

// 16 values of a weight row from element k (k % 16 == 0) into v; zeros past n (an element-type row whose length 32
// does not divide). Q6_K takes four codes a word (the values of q4d<Q6_K>::run<16>: the same products of the same
// codes, (float) (code - 32) being exact; measured 29 % off the expert GEMM at 57 tokens); the other types take
// q4d<TYPE> itself (a word-wise Q8_0 measured slower).
template <uint32_t TYPE>
inline void q4m_gf_row16(const uint8_t * row, int k, int n, thread float (&v)[16]) {
    using D = q4d<TYPE>;
    if constexpr (TYPE == q4::T_Q6_K) {  // 210-byte blocks: every field 2-byte aligned
        const uint8_t * b  = row + (uint64_t) (k >> 8) * 210;
        const int       i  = k & 255;
        const int       h  = i >> 7;
        const int       qq = (i >> 5) & 3;
        const int       l  = i & 31;
        const float     ds = q4d_f16(q4d_le16(b + 208)) * (float) (int) (int8_t) b[192 + (i >> 4)];
        uint32_t        lo[4], hi[4];
        q4m_gf_words<16>(b + 64 * h + l + ((qq & 1) << 5), lo);
        q4m_gf_words<16>(b + 128 + 32 * h + l, hi);
        const uint32_t sl = (uint32_t) ((qq >> 1) << 2), sh = (uint32_t) (2 * qq);
        for (int j = 0; j < 4; ++j) {
            const uint32_t c = ((lo[j] >> sl) & 0x0f0f0f0fu) | (((hi[j] >> sh) & 0x03030303u) << 4);
            const float4   q = float4(as_type<uchar4>(c)) - 32.0f;
            v[4 * j]         = ds * q.x;
            v[4 * j + 1]     = ds * q.y;
            v[4 * j + 2]     = ds * q.z;
            v[4 * j + 3]     = ds * q.w;
        }
        return;
    }
    if (k + 16 <= n) {
        D::template run<16>(row + (uint64_t) (k / D::QK) * D::BYTES, k % D::QK, v);
        return;
    }
    for (int j = 0; j < 16; ++j) {
        v[j] = 0.0f;
        if (k + j < n) {
            float w[1];
            D::template run<1>(row + (uint64_t) (k + j) * D::BYTES, 0, w);
            v[j] = w[0];
        }
    }
}

template <uint32_t TYPE>
inline void q4m_gemm_fast_body(const q4a_mm & a, threadgroup uchar * lds, uint tid, uint sg, uint bx, uint by) {
    // the work-group's columns: launch columns tc .. tc + ncol - 1
    const bool grouped = a.tiles != nullptr;
    const int  ti      = grouped ? (int) (by >> 1) : 0;
    const int  nb      = grouped ? (int) (by & 1) : (int) by;
    const int  tc      = (grouped ? (int) a.tiles[3 * ti + 1] : 0) + nb * q4m_gf_bn;
    int        ncol    = grouped ? (int) a.tiles[3 * ti + 2] - nb * q4m_gf_bn : a.T - tc;
    ncol               = metal::min(ncol, metal::min(q4m_gf_bn, a.T - tc));
    if (ncol <= 0) {
        return;  // the second half of a tile of 32 columns or fewer; uniform across the work-group
    }
    const uint8_t * base = q4d_expert(a.w, grouped ? (int) a.tiles[3 * ti] : 0);
    if (base == nullptr) {
        return;  // an expert that is not on this device: its outputs stay unwritten
    }
    const int n     = a.w.n_in;
    const int n_out = a.w.n_out;
    const int r0    = (int) bx * q4m_gf_bm;

    threadgroup float * sa = reinterpret_cast<threadgroup float *>(lds);                                // 32 blocks
    threadgroup float * sb = reinterpret_cast<threadgroup float *>(lds + q4m_gf_bm * q4m_gf_bk * sizeof(float));  // 16

    // this thread's weight row and 16 values of the round; its x column and 8 values of the round
    const int       lr   = (int) (tid >> 1);
    const int       lh   = (int) (tid & 1);
    const uint8_t * wrow = base + (uint64_t) metal::min(r0 + lr, n_out - 1) * a.w.row_bytes;
    const int       xc   = (int) (tid >> 2);
    const int       xq   = (int) (tid & 3);
    const float *   xrow = a.x + (int64_t) q4k_mm_col(a, tc + metal::min(xc, ncol - 1)) * a.ldx;
    // where they go: W^T blocks (block 8 * kb + rb holds rows 8 rb .., K 8 kb .., element (k, r) at 8 k + r) and
    // X blocks (block 4 * kb + cb holds columns 8 cb .., element (c, k) at 8 c + k)
    threadgroup float * sa_w = sa + 64 * (8 * (2 * lh) + (lr >> 3)) + (lr & 7);
    threadgroup float * sb_w = sb + 64 * (4 * xq + (xc >> 3)) + 8 * (xc & 7);

    // the SIMD-group's part: rows 32 (sg & 1) .. + 31 (row blocks 4 (sg & 1) .. + 3), columns 16 (sg >> 1) .. + 15
    // (column blocks 2 (sg >> 1), + 1), of which ncb are live: a narrow expert tile skips the products past its columns
    const int                 ncb = metal::clamp((ncol - 16 * (int) (sg >> 1) + 7) / 8, 0, 2);
    threadgroup const float * lsa = sa + 64 * 4 * (sg & 1);
    threadgroup const float * lsb = sb + 64 * 2 * (sg >> 1);

    metal::simdgroup_float8x8 mc[8];
    for (int i = 0; i < 8; ++i) {
        mc[i] = metal::make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    for (int k0 = 0; k0 < n; k0 += q4m_gf_bk) {
        float w[16];
        q4m_gf_row16<TYPE>(wrow, k0 + 16 * lh, n, w);
        float4    x0, x1;
        const int kx = k0 + 8 * xq;
        if (kx + 8 <= n) {
            x0 = float4(xrow[kx], xrow[kx + 1], xrow[kx + 2], xrow[kx + 3]);
            x1 = float4(xrow[kx + 4], xrow[kx + 5], xrow[kx + 6], xrow[kx + 7]);
        } else {
            float t[8];
            for (int j = 0; j < 8; ++j) {
                t[j] = kx + j < n ? xrow[kx + j] : 0.0f;
            }
            x0 = float4(t[0], t[1], t[2], t[3]);
            x1 = float4(t[4], t[5], t[6], t[7]);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);  // the last round's products are read
        for (int j = 0; j < 16; ++j) {  // value j is K 16 lh + j: block 2 lh + j / 8, row j % 8 of it
            sa_w[64 * 8 * (j >> 3) + 8 * (j & 7)] = w[j];
        }
        *reinterpret_cast<threadgroup float4 *>(sb_w)     = x0;
        *reinterpret_cast<threadgroup float4 *>(sb_w + 4) = x1;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (ncb > 0) {
            threadgroup const float * pa = lsa;
            threadgroup const float * pb = lsb;
            for (int kb = 0; kb < q4m_gf_bk / 8; ++kb) {
                metal::simdgroup_float8x8 ma[4], mb[2];
                for (int i = 0; i < 4; ++i) {
                    metal::simdgroup_load(ma[i], pa + 64 * i);
                }
                metal::simdgroup_load(mb[0], pb);
                for (int i = 0; i < 4; ++i) {
                    metal::simdgroup_multiply_accumulate(mc[i], mb[0], ma[i], mc[i]);
                }
                if (ncb > 1) {
                    metal::simdgroup_load(mb[1], pb + 64);
                    for (int i = 0; i < 4; ++i) {
                        metal::simdgroup_multiply_accumulate(mc[4 + i], mb[1], ma[i], mc[4 + i]);
                    }
                }
                pa += 64 * 8;
                pb += 64 * 4;
            }
        }
    }
    // the epilogue: C^T through group-local memory ([32 columns][64 rows]), then every store by q4k_mm_store
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    threadgroup float * cs = reinterpret_cast<threadgroup float *>(lds);
    for (int i = 0; i < 8; ++i) {  // mc[i]: column block 2 (sg >> 1) + i / 4, row block 4 (sg & 1) + i % 4
        const int cb = 2 * (int) (sg >> 1) + i / 4;
        const int rb = 4 * (int) (sg & 1) + i % 4;
        metal::simdgroup_store(mc[i], cs + 8 * cb * q4m_gf_bm + 8 * rb, q4m_gf_bm);
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int e = (int) tid; e < q4m_gf_bm * q4m_gf_bn; e += q4m_gf_nt) {
        const int r = e % q4m_gf_bm;
        const int c = e / q4m_gf_bm;
        if (c < ncol && r0 + r < n_out) {
            q4k_mm_store<TYPE>(a, r0 + r, tc + c, cs[c * q4m_gf_bm + r]);
        }
    }
}

#define Q4M_GEMM_FAST(T)                                                                                      \
    [[kernel, max_total_threads_per_threadgroup(q4m_gf_nt)]] void q4m_gemm_fast_##T(                              \
        device const uchar * args [[buffer(0)]], threadgroup uchar * lds [[threadgroup(0)]],                      \
        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],                     \
        uint3 tg [[threadgroup_position_in_grid]]) {                                                              \
        q4m_gemm_fast_body<q4::T_##T>(*reinterpret_cast<const device q4a_mm *>(args), lds, tid, sg, tg.x, tg.y); \
    }
Q4_WTYPES(Q4M_GEMM_FAST)
#undef Q4M_GEMM_FAST
