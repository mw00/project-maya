// mla_latent_attn_wmma.inc - AMD WMMA decode / verify kernel of mla_latent_attn.cu (included inside its anonymous namespace; compiled for gfx11 and gfx12 only).
//
// Cache: type kF16x2, one fp32 value x per cache element stored as two fp16 numbers, hi = fp16(x), lo = fp16((x - hi) * 2048), in two planes of one row:
//   row = [hi[576] | lo[576]] halves (2304 B, the bytes of an fp32 row), 512 latent values then 64 rope values.  Nothing is converted in the kernel.
// Precision: a product is  hi_a hi_b + (hi_a lo_b + lo_a hi_b) / 2048  (the lo * lo term, ~2^-22 relative, is dropped), three WMMA 16x16x16 f16 -> f32 per product, the cross terms in a
// second accumulator that is added with the exact factor 1/2048: the arithmetic of the CUDA tensor-core split path (mla_latent_attn_tc.inc), fp32-class accuracy.
//
// One block = one query token x 16 heads, 8 waves of 32.  Dense visibility only (n_kv of the token), key tiles of 16 slots, split-K chunks as in the other kernels.
//   scores   S^T[16 keys x 16 heads] = C[16 x 576] . Q^T: A = the key tile (rows = keys, k = dims, from LDS), B = the query (columns = heads, hi / lo fragments in registers).  Wave w owns the
//            k-steps w, w + 8, ... (4 or 5 of the 36), its partial sums go to LDS and are added in a fixed order (waves 0 .. 7).
//   softmax  thread (head tid / 16, key tid % 16), online, as in the other kernels; P is written as fp16 hi / lo.
//   PV       O[16 heads x 512] += P[16 x 16 keys] . C: A = P (rows = heads, k = keys), B = the key tile read against its layout (k = 16 keys of one dim, strided LDS reads);
//            wave w owns the 64 dims [64 w, 64 w + 64).  Both accumulators are rescaled with the online-softmax correction every tile.
// Fragment layouts (see ling32_dev.cuh): gfx11 A / B fragments are 16 halves per lane (lane l = row / column l % 16, lanes 16..31 repeat 0..15), accumulator element i of lane l is
// (row 2 i + l / 16, column l % 16); gfx12: 8 halves per lane (lane l = row / column l % 16, k = 8 (l / 16) .. +7), accumulator element i is (row 8 (l / 16) + i, column l % 16).

constexpr int kMwCS = kW + 8;   // smem row stride of a key tile plane (halves): 584 = 8 mod 32 words
constexpr int kMwPS = 24;       // smem row stride of P (halves)

constexpr size_t mw_smem_bytes() {
    return static_cast<size_t>(2) * 16 * kMwCS * 2 + 8 * 16 * 16 * 4 + static_cast<size_t>(2) * 16 * kMwPS * 2 + (16 + 32) * 4 + 64;
}

#if defined(MAYA_QWEN_USE_HIP)
#if defined(__GFX12__)
typedef _Float16 mw_frag __attribute__((ext_vector_type(8)));
constexpr int kMwHalves = 8;
#else
typedef _Float16 mw_frag __attribute__((ext_vector_type(16)));
constexpr int kMwHalves = 16;
#endif
typedef float mw_acc __attribute__((ext_vector_type(8)));

__device__ __forceinline__ mw_acc mw_mma(const mw_frag& a, const mw_frag& b, const mw_acc& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    return c;   // host pass / other targets: never run
#endif
}
__device__ __forceinline__ int mw_row_of(int i, int lane) {
#if defined(__GFX12__)
    return 8 * (lane >> 4) + i;
#else
    return 2 * i + (lane >> 4);
#endif
}
// the fragment of one row of a tile (halves, k contiguous): p points at the row's first k of this 16-k step
__device__ __forceinline__ mw_frag mw_load(const __half* p, int lane) {
    mw_frag f;
#if defined(__GFX12__)
    const uint4 v = *reinterpret_cast<const uint4*>(p + (lane >> 4) * 8);
    __builtin_memcpy(&f, &v, 16);
#else
    (void)lane;
    const uint4 v0 = *reinterpret_cast<const uint4*>(p), v1 = *reinterpret_cast<const uint4*>(p + 8);
    __builtin_memcpy(reinterpret_cast<char*>(&f), &v0, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v1, 16);
#endif
    return f;
}
// k index of fragment element j for this lane
__device__ __forceinline__ int mw_k_of(int j, int lane) {
#if defined(__GFX12__)
    return 8 * (lane >> 4) + j;
#else
    (void)lane;
    return j;
#endif
}
__device__ __forceinline__ void mw_split(float x, _Float16& hi, _Float16& lo) {
    hi = static_cast<_Float16>(x);
    lo = static_cast<_Float16>((x - static_cast<float>(hi)) * 2048.0f);
}

__global__ void __launch_bounds__(kThreads) mla_wmma_kernel(const DevArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Chi = reinterpret_cast<__half*>(smem_raw);       // [16 keys][kMwCS]
    __half* Clo = Chi + 16 * kMwCS;
    float* Sp = reinterpret_cast<float*>(Clo + 16 * kMwCS);   // [8 waves][16 heads][16 keys]
    __half* Ph = reinterpret_cast<__half*>(Sp + 8 * 256);     // [16 heads][kMwPS]
    __half* Pl = Ph + 16 * kMwPS;
    float* Corr = reinterpret_cast<float*>(Pl + 16 * kMwPS);  // [16]
    float* Fin = Corr + 16;                                   // [32]: l, m per head

    const int t = blockIdx.x, hb = blockIdx.y, s = blockIdx.z;   // token fastest (see mla_fast_kernel)
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int h0 = hb * 16;
    const int nkv = n_kv_of(a, t);
    const int end = min(nkv, a.max_idx);
    auto tile_start = [&](int tau) { return (s + (tau / (kUnit / kBN)) * a.nsplit) * kUnit + (tau % (kUnit / kBN)) * kBN; };
    const bool nonempty = tile_start(0) < end;

    mw_acc o1[4], ox[4];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) { o1[n][i] = 0.0f; ox[n][i] = 0.0f; }
    float m_run = neg_inf(), l_run = 0.0f;

    const int nks = w < 4 ? 5 : 4;   // k-steps of this wave: w + 8 i
    mw_frag qh[5], ql[5];
    uint4 r[9];
    const __half* lat = static_cast<const __half*>(a.lat);

    auto issue = [&](int j0) {
#pragma unroll
        for (int u = 0; u < 9; ++u) {
            const int idx = tid + kThreads * u, key = idx / 144, c = idx - key * 144;
            int row = j0 + key;
            row = row < end ? row : j0;   // an invisible row reads row j0 (finite data: its probability is exactly zero)
            r[u] = __ldg(reinterpret_cast<const uint4*>(lat + static_cast<int64_t>(row) * a.lat_stride) + c);
        }
    };
    auto commit = [&]() {
#pragma unroll
        for (int u = 0; u < 9; ++u) {
            const int idx = tid + kThreads * u, key = idx / 144, c = idx - key * 144;
            __half* dst = c < 72 ? Chi + key * kMwCS + c * 8 : Clo + key * kMwCS + (c - 72) * 8;
            *reinterpret_cast<uint4*>(dst) = r[u];
        }
    };

    if (nonempty) {
        const int hq = h0 + (lane & 15);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            if (i >= nks) break;
            const int k0 = 16 * (w + 8 * i);
#pragma unroll
            for (int j = 0; j < kMwHalves; ++j) {
                const int k = k0 + mw_k_of(j, lane);
                float v = 0.0f;
                if (hq < a.H) v = k < kR ? __ldg(a.q_abs + t * a.qa_tok + static_cast<int64_t>(hq) * a.qa_head + k) : __ldg(a.q_rope + t * a.qr_tok + static_cast<int64_t>(hq) * a.qr_head + (k - kR));
                _Float16 hi, lo;
                mw_split(v, hi, lo);
                qh[i][j] = hi;
                ql[i][j] = lo;
            }
        }
        issue(tile_start(0));
        commit();
    }

    for (int tau = 0; nonempty; ++tau) {
        const int j0 = tile_start(tau);
        if (j0 >= end) break;
        const int jn = tile_start(tau + 1);
        const bool has_next = jn < end;
        __syncthreads();  // A: the tile is committed
        if (has_next) issue(jn);

        // ---- scores: partial sums over this wave's k-steps for the 16 keys x 16 heads
        {
            mw_acc c1, cx;
#pragma unroll
            for (int i = 0; i < 8; ++i) { c1[i] = 0.0f; cx[i] = 0.0f; }
#pragma unroll
            for (int i = 0; i < 5; ++i) {
                if (i >= nks) break;
                const int k0 = 16 * (w + 8 * i);
                const mw_frag ah = mw_load(Chi + (lane & 15) * kMwCS + k0, lane), al = mw_load(Clo + (lane & 15) * kMwCS + k0, lane);
                c1 = mw_mma(ah, qh[i], c1);
                cx = mw_mma(ah, ql[i], cx);
                cx = mw_mma(al, qh[i], cx);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) Sp[w * 256 + (lane & 15) * 16 + mw_row_of(i, lane)] = c1[i] + cx[i] * kInv2048;
        }
        __syncthreads();  // B

        // ---- online softmax: thread -> (head tid / 16, key tid % 16)
        {
            const int head = tid >> 4, key = tid & 15;
            float ssum = Sp[head * 16 + key];
#pragma unroll
            for (int w2 = 1; w2 < 8; ++w2) ssum += Sp[w2 * 256 + head * 16 + key];
            const float sv = (j0 + key) < end ? ssum * a.scale : neg_inf();
            float cm = sv;
#pragma unroll
            for (int mk = 8; mk >= 1; mk >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, mk));
            const float mn = fmaxf(m_run, cm);
            float p, corr;
            if (mn == neg_inf()) { p = 0.0f; corr = 1.0f; }
            else {
                p = (sv == neg_inf()) ? 0.0f : expf(sv - mn);
                corr = (m_run == neg_inf()) ? 0.0f : expf(m_run - mn);
            }
            float ps = p;
#pragma unroll
            for (int mk = 8; mk >= 1; mk >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, mk);
            l_run = l_run * corr + ps;
            m_run = mn;
            const __half ph = __float2half(p);
            Ph[head * kMwPS + key] = ph;
            Pl[head * kMwPS + key] = __float2half((p - __half2float(ph)) * 2048.0f);
            if (key == 0) Corr[head] = corr;
        }
        __syncthreads();  // C

        // ---- O += P C : wave w, dims [64 w, 64 w + 64)
        {
            const mw_frag ah = mw_load(Ph + (lane & 15) * kMwPS, lane), al = mw_load(Pl + (lane & 15) * kMwPS, lane);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col = 64 * w + 16 * n + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float cr = Corr[mw_row_of(i, lane)];
                    o1[n][i] *= cr;
                    ox[n][i] *= cr;
                }
                mw_frag bh, bl;
#pragma unroll
                for (int j = 0; j < kMwHalves; ++j) {
                    const int key = mw_k_of(j, lane);
                    const unsigned short xh = __half_as_ushort(Chi[key * kMwCS + col]), xl = __half_as_ushort(Clo[key * kMwCS + col]);
                    bh[j] = __builtin_bit_cast(_Float16, xh);
                    bl[j] = __builtin_bit_cast(_Float16, xl);
                }
                o1[n] = mw_mma(ah, bh, o1[n]);
                ox[n] = mw_mma(ah, bl, ox[n]);
                ox[n] = mw_mma(al, bh, ox[n]);
            }
        }
        __syncthreads();  // D
        if (has_next) commit();
    }

    // ---- epilogue
    __syncthreads();
    if ((tid & 15) == 0) { Fin[tid >> 4] = l_run; Fin[16 + (tid >> 4)] = m_run; }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int col = 64 * w + 16 * n + (lane & 15);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = mw_row_of(i, lane), h = h0 + row;
            if (h >= a.H) continue;
            const float val = o1[n][i] + ox[n][i] * kInv2048;
            if (a.direct) {
                const float mult = final_mult(Fin[16 + row], Fin[row], a.sinks, h);
                a.out[t * a.out_tok + static_cast<int64_t>(h) * a.out_head + col] = val * mult;
            } else if (nonempty || a.zero_empty) {
                a.part[((static_cast<int64_t>(h) * a.T + t) * a.nsplit + s) * kR + col] = val;
            }
        }
    }
    if (!a.direct && tid < 16 && h0 + tid < a.H) {
        const int64_t base = (static_cast<int64_t>(h0 + tid) * a.T + t) * a.nsplit + s;
        a.pmd[base * 2] = Fin[16 + tid];
        a.pmd[base * 2 + 1] = Fin[tid];
    }
}
#else
__global__ void mla_wmma_kernel(const DevArgs) {}
#endif
