// mla_latent_attn_tc.inc - the tensor-core kernel of mla_latent_attn.cu (included inside its anonymous namespace; sm_80+, mma.sync m16n8k16 fp16 -> fp32).
//
// One block = one query token x 16 consecutive heads (the 16 rows of an mma tile), 8 warps, key tiles of 16 slots.
//   scores   S[16 x 16 keys] = Q[16 x 576] . C^T.  Warp w: K-slice kg = w & 3 (9 k-steps of 16), key half = w >> 2 (8 keys).  The query
//            fragments stay in registers for the whole block (hi + lo halves).  The four K-slice partial sums are added in a fixed
//            order through shared memory.
//   softmax  as in the fp32 kernel (online, per row).
//   PV       O[16 x 512] += P[16 x 16 keys] . C.  Warp w owns the 64 columns [64 w, 64 w + 64).
//
// Precision (the "split" mode).  An fp32 operand x is written as x = hi + lo / 2048 with hi = fp16(x) and lo = fp16((x - hi) * 2048).  A
// product is  hi_a hi_b + (hi_a lo_b + lo_a hi_b) / 2048  (the lo * lo term, about 2^-22 relative, is dropped).  The cross terms run through a
// separate accumulator that is added with the exact factor 1/2048, so the small parts never meet the subnormal range of fp16.  The
// error per product is then about 2^-22 relative, the same order as an fp32 FMA chain.  An fp16 cache has no lo part: its products are
// hi_q c + lo_q c / 2048.  "Fast" mode keeps only the hi parts (every operand rounded to fp16).
// Operand ranges: |x| must stay below 65504 (the fp16 maximum); latent rows and queries of the models this was built for are far below.
//
// smem: the key tile is kept in the cache's own precision (fp32, or fp16 as loaded); the hi / lo split of a B fragment happens in
// registers right after the fragment load.  The probabilities P are stored as fp16 hi (+ lo) with the keys of a 16-key k-step permuted
// (p_slot) so that the PV B fragments need no ldmatrix.trans: slot 2t, 2t+1, 2t+8, 2t+9 hold keys t, t+4, t+8, t+12.

constexpr int kTcCS = kW + 8;  // smem row stride of the key tile (elements); 584 floats = 8 mod 32 banks, 584 halves = 4 mod 32 words
constexpr int kPS = 24;        // P row stride (halves)
constexpr float kInv2048 = 1.0f / 2048.0f;

template <bool F16C> struct CsType { using type = float; };
template <> struct CsType<true> { using type = __half; };

constexpr size_t tc_smem_bytes(bool f16c, int mt, bool split) {
    const size_t ro = 16 * mt;
    return static_cast<size_t>(16) * kTcCS * (f16c ? 2 : 4) + 4 * ro * 16 * 4 + ro * kPS * 2 * (split ? 2 : 1) + ro * 4 + 2 * ro * 4 + 2 * kBN * 4 + 20 + kPreCap * 4 +
           ((split && mt > 1) ? static_cast<size_t>(4) * 9 * mt * 32 * 16 + 16 : 0);
}

__device__ __forceinline__ uint32_t h2bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

__device__ __forceinline__ void split_h2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    const float2 hf = __half22float2(h);
    hi = h2bits(h);
    lo = h2bits(__floats2half2_rn((x0 - hf.x) * 2048.0f, (x1 - hf.y) * 2048.0f));
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750   // Turing: two m16n8k8 steps on the same fp32 accumulators (A {a0, a1} and b0 carry k 0..7, {a2, a3} and b1 carry k 8..15)
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ int p_slot(int key) { return (key & 8) + ((key & 3) << 1) + ((key >> 2) & 1); }

template <int CS> __device__ __forceinline__ void tc_commit(Loader<1, CS>& l, __half* c, int tid) { l.commit_raw(c, tid); }
template <int CS> __device__ __forceinline__ void tc_commit(Loader<2, CS>& l, __half* c, int tid) { l.commit_half(c, tid); }
template <int CT, int CS> __device__ __forceinline__ void tc_commit(Loader<CT, CS>& l, float* c, int tid) { l.commit(c, tid); }

// MT = m-tiles of 16 heads a block take (1 or 2).  MT = 2 (32 heads a block, fast mode only) loads and converts every key tile once for 32 rows instead of 16: the query fragments of both
// tiles stay in registers, every B fragment feeds two mma.  A row's arithmetic does not depend on MT (the mma rows and the order of the K-slice partial sums are the same).
template <int CT, bool SPLIT, int MT = 1>
__global__ void __launch_bounds__(kThreads, (SPLIT || MT > 1 ? 1 : 2)) mla_tc_kernel(const DevArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr bool F16C = (CT == 1) || (CT == 2 && !SPLIT);   // the key tile is fp16 in shared memory (an fp16 cache as loaded, or Q8_0 dequantised once into one plane)
    constexpr int RO = 16 * MT;                               // rows of the block
    using E = typename CsType<F16C>::type;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    E* Cs = reinterpret_cast<E*>(smem_raw);                                                          // [16][kTcCS]
    float* Sp = reinterpret_cast<float*>(smem_raw + static_cast<size_t>(16) * kTcCS * sizeof(E));    // [4][RO][16]
    __half* Ph = reinterpret_cast<__half*>(Sp + 4 * RO * 16);                                        // [RO][kPS]
    __half* Pl = Ph + RO * kPS;
    float* Corr = reinterpret_cast<float*>(Pl + (SPLIT ? RO * kPS : 0));                             // [RO]
    float* Fin = Corr + RO;                                                                          // [2 RO]
    int* Prow = reinterpret_cast<int*>(Fin + 2 * RO);                                                // [2][16]
    int* Pany = Prow + 2 * kBN;                                                                      // [2] does the tile have a visible row
    int* Pnext = Pany + 2;                                                                           // [3] next tile index of the two buffers, [2] the first tile
    int* PreRow = Pnext + 3;   // [kPreCap] pre-resolved rows of the whole block
    constexpr bool QLS = SPLIT && MT > 1;   // the 32-row split tile keeps the low halves of its query fragments in shared memory (registers: 255 and spilled otherwise)
    uint32_t* Qls = reinterpret_cast<uint32_t*>((reinterpret_cast<uintptr_t>(PreRow + kPreCap) + 15) & ~static_cast<uintptr_t>(15));   // [4 kg][9 ks][MT][32 lane][4 part]

    pdl_wait();
    const int t = blockIdx.x, hb = blockIdx.y, s = blockIdx.z;   // token fastest (see mla_fast_kernel)
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, tq = lane & 3, kg = w & 3, kh = w >> 2;
    const int h0 = hb * RO;
    const int nkv = n_kv_of(a, t);
    const int qpos = a.q_pos ? __ldg(a.q_pos + t) : 0;
    const int end = a.sel ? min(a.n_sel, a.max_idx) : min(nkv, a.max_idx);
    auto tile_start = [&](int tau) { return (s + (tau / (kUnit / kBN)) * a.nsplit) * kUnit + (tau % (kUnit / kBN)) * kBN; };
    const bool nonempty = tile_start(0) < end;
    // rows of every tile of this block, resolved once up front when that needs global loads and the table fits
    const int units_total = (end + kUnit - 1) / kUnit;
    const int n_blk_units = units_total > s ? (units_total - s + a.nsplit - 1) / a.nsplit : 0;
    const bool pre_ok = (a.kv_pos || a.sel || a.sel_mask || a.page_table) && n_blk_units * kUnit <= kPreCap;
    auto rowv = [&](int idx) -> int {
        if (idx >= end) return -1;
        if (!pre_ok) return resolve_row(a, t, nkv, qpos, idx, end);
        return PreRow[(((idx >> 6) - s) / a.nsplit) * kUnit + (idx & (kUnit - 1))];
    };

    float acc[MT][8][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
    float m_run[MT], l_run[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { m_run[m] = neg_inf(); l_run[m] = 0.0f; }

    uint32_t qh[MT][9][4], ql[MT][9][4];
    Loader<CT, kTcCS> ld;
    if constexpr (CT == 0) ld.old_below = a.lat_old ? max(0, nkv - a.recent) : 0;
    if (nonempty) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int ks = 0; ks < 9; ++ks) {
                const int k0 = 16 * (9 * kg + ks);
#pragma unroll
                for (int part = 0; part < 4; ++part) {
                    const int r = g + ((part & 1) ? 8 : 0) + 16 * m, k = k0 + 2 * tq + ((part & 2) ? 8 : 0), h = h0 + r;
                    float2 v = make_float2(0.f, 0.f);
                    if (h < a.H) {
                        const float* src = k < kR ? a.q_abs + t * a.qa_tok + static_cast<int64_t>(h) * a.qa_head + k
                                                  : a.q_rope + t * a.qr_tok + static_cast<int64_t>(h) * a.qr_head + (k - kR);
                        v = *reinterpret_cast<const float2*>(src);
                    }
                    uint32_t lo;
                    split_h2(v.x, v.y, qh[m][ks][part], lo);
                    if (QLS) { if (kh == 0) Qls[((((kg * 9 + ks) * MT + m) * 32) + lane) * 4 + part] = lo; }
                    else ql[m][ks][part] = lo;
                }
            }
        if (QLS) __syncthreads();
        if (pre_ok) {
            for (int e = tid; e < n_blk_units * kUnit; e += kThreads)
                PreRow[e] = resolve_row(a, t, nkv, qpos, (s + (e >> 6) * a.nsplit) * kUnit + (e & (kUnit - 1)), end);
            __syncthreads();
        }
        if (tid < 32) {
            int tau0 = 0;
            while ((tau0 & 3) == 0 && tile_start(tau0) < end && !unit_any_f(a, rowv, tile_start(tau0), tid)) tau0 += 4;
            const int pr = tid < kBN ? rowv(tile_start(tau0) + tid) : -1;
            if (tid < kBN) Prow[tid] = pr;
            const unsigned any = __ballot_sync(0xffffffffu, pr >= 0);
            if (tid == 0) { Pany[0] = any != 0u ? 1 : 0; Pnext[2] = tau0; }
        }
        __syncthreads();
        ld.issue(a, Prow, tid);
        tc_commit(ld, Cs, tid);
    }

    const int tau_first = nonempty ? Pnext[2] : 0;
    int buf = 0;
    for (int tau = tau_first; tile_start(tau) < end; buf ^= 1) {
        if (tid < 32) {   // warp 0 finds the next tile that has a visible slot (jumping over invisible units) and resolves its rows
            int tn = tau + 1;
            while ((tn & 3) == 0 && tile_start(tn) < end && !unit_any_f(a, rowv, tile_start(tn), tid)) tn += 4;
            const int jn = tile_start(tn);
            if (jn < end) {
                const int pr = tid < kBN ? rowv(jn + tid) : -1;
                if (tid < kBN) Prow[(buf ^ 1) * kBN + tid] = pr;
                const unsigned any = __ballot_sync(0xffffffffu, pr >= 0);
                if (tid == 0) Pany[buf ^ 1] = any != 0u ? 1 : 0;
            }
            if (tid == 0) Pnext[buf ^ 1] = tn;
        }
        __syncthreads();  // A
        const int tau_nx = Pnext[buf ^ 1];
        const bool has_next = tile_start(tau_nx) < end;
        const bool cur_valid = Pany[buf] != 0, nxt_valid = has_next && Pany[buf ^ 1] != 0;
        if (nxt_valid) ld.issue(a, Prow + (buf ^ 1) * kBN, tid);

        if (cur_valid) {
        // ---- scores: partial sums over this warp's K-slice for 8 keys
        {
            float c1[MT][4], cx[MT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int i = 0; i < 4; ++i) { c1[m][i] = 0.f; cx[m][i] = 0.f; }
            const E* brow = Cs + (8 * kh + g) * kTcCS;
#pragma unroll
            for (int ks = 0; ks < 9; ++ks) {
                const int k0 = 16 * (9 * kg + ks);
                uint32_t bh0, bh1, bl0 = 0, bl1 = 0;
                if (F16C) {
                    bh0 = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const __half*>(brow) + k0 + 2 * tq);
                    bh1 = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const __half*>(brow) + k0 + 8 + 2 * tq);
                } else {
                    const float2 x0 = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(brow) + k0 + 2 * tq);
                    const float2 x1 = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(brow) + k0 + 8 + 2 * tq);
                    if (SPLIT) { split_h2(x0.x, x0.y, bh0, bl0); split_h2(x1.x, x1.y, bh1, bl1); }
                    else { bh0 = h2bits(__floats2half2_rn(x0.x, x0.y)); bh1 = h2bits(__floats2half2_rn(x1.x, x1.y)); }
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma16816(c1[m], qh[m][ks], bh0, bh1);
                    if (SPLIT) {
                        if (!F16C) mma16816(cx[m], qh[m][ks], bl0, bl1);
                        uint32_t qa[4];
                        if (QLS) {
                            const uint4 q4 = *reinterpret_cast<const uint4*>(Qls + ((((kg * 9 + ks) * MT + m) * 32) + lane) * 4);
                            qa[0] = q4.x; qa[1] = q4.y; qa[2] = q4.z; qa[3] = q4.w;
                        } else {
                            qa[0] = ql[m][ks][0]; qa[1] = ql[m][ks][1]; qa[2] = ql[m][ks][2]; qa[3] = ql[m][ks][3];
                        }
                        mma16816(cx[m], qa, bh0, bh1);
                    }
                }
            }
            float* sp = Sp + kg * RO * 16;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                *reinterpret_cast<float2*>(sp + (g + 16 * m) * 16 + 8 * kh + 2 * tq) = make_float2(c1[m][0] + cx[m][0] * kInv2048, c1[m][1] + cx[m][1] * kInv2048);
                *reinterpret_cast<float2*>(sp + (g + 8 + 16 * m) * 16 + 8 * kh + 2 * tq) = make_float2(c1[m][2] + cx[m][2] * kInv2048, c1[m][3] + cx[m][3] * kInv2048);
            }
        }
        __syncthreads();  // B

        // ---- online softmax: thread -> key (tid & 15) of rows (tid >> 4) + 16 j
        {
            const int key = tid & 15;
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                const int row = (tid >> 4) + 16 * j, idx = row * 16 + key;
                const float ssum = ((Sp[idx] + Sp[RO * 16 + idx]) + Sp[2 * RO * 16 + idx]) + Sp[3 * RO * 16 + idx];
                const float sv = Prow[buf * kBN + key] >= 0 ? ssum * a.scale : neg_inf();
                float cm = sv;
#pragma unroll
                for (int mk = 8; mk >= 1; mk >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, mk));
                const float mn = fmaxf(m_run[j], cm);
                float p, corr;
                if (mn == neg_inf()) { p = 0.0f; corr = 1.0f; }
                else {
                    p = (sv == neg_inf()) ? 0.0f : expf(sv - mn);
                    corr = (m_run[j] == neg_inf()) ? 0.0f : expf(m_run[j] - mn);
                }
                float ps = p;
#pragma unroll
                for (int mk = 8; mk >= 1; mk >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, mk);
                l_run[j] = l_run[j] * corr + ps;
                m_run[j] = mn;
                const __half ph = __float2half(p);
                Ph[row * kPS + p_slot(key)] = ph;
                if (SPLIT) Pl[row * kPS + p_slot(key)] = __float2half((p - __half2float(ph)) * 2048.0f);
                if (key == 0) Corr[row] = corr;
            }
        }
        __syncthreads();  // C

        // ---- O += P C : warp w, columns [64 w, 64 w + 64)
        {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const float c0 = Corr[g + 16 * m], c1v = Corr[g + 8 + 16 * m];
#pragma unroll
                for (int n = 0; n < 8; ++n) { acc[m][n][0] *= c0; acc[m][n][1] *= c0; acc[m][n][2] *= c1v; acc[m][n][3] *= c1v; }
            }
            uint32_t ah[MT][4], al[MT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                ah[m][0] = *reinterpret_cast<const uint32_t*>(Ph + (g + 16 * m) * kPS + 2 * tq);
                ah[m][1] = *reinterpret_cast<const uint32_t*>(Ph + (g + 8 + 16 * m) * kPS + 2 * tq);
                ah[m][2] = *reinterpret_cast<const uint32_t*>(Ph + (g + 16 * m) * kPS + 2 * tq + 8);
                ah[m][3] = *reinterpret_cast<const uint32_t*>(Ph + (g + 8 + 16 * m) * kPS + 2 * tq + 8);
                if (SPLIT) {
                    al[m][0] = *reinterpret_cast<const uint32_t*>(Pl + (g + 16 * m) * kPS + 2 * tq);
                    al[m][1] = *reinterpret_cast<const uint32_t*>(Pl + (g + 8 + 16 * m) * kPS + 2 * tq);
                    al[m][2] = *reinterpret_cast<const uint32_t*>(Pl + (g + 16 * m) * kPS + 2 * tq + 8);
                    al[m][3] = *reinterpret_cast<const uint32_t*>(Pl + (g + 8 + 16 * m) * kPS + 2 * tq + 8);
                }
            }
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int col = 64 * w + 8 * n + g;
                uint32_t bh0, bh1, bl0 = 0, bl1 = 0;
                if (F16C) {
                    const __half* cb = reinterpret_cast<const __half*>(Cs) + col;
                    const unsigned short k0 = __half_as_ushort(cb[tq * kTcCS]), k1 = __half_as_ushort(cb[(tq + 4) * kTcCS]);
                    const unsigned short k2 = __half_as_ushort(cb[(tq + 8) * kTcCS]), k3 = __half_as_ushort(cb[(tq + 12) * kTcCS]);
                    bh0 = static_cast<uint32_t>(k0) | (static_cast<uint32_t>(k1) << 16);
                    bh1 = static_cast<uint32_t>(k2) | (static_cast<uint32_t>(k3) << 16);
                } else {
                    const float* cb = reinterpret_cast<const float*>(Cs) + col;
                    const float x0 = cb[tq * kTcCS], x1 = cb[(tq + 4) * kTcCS], x2 = cb[(tq + 8) * kTcCS], x3 = cb[(tq + 12) * kTcCS];
                    if (SPLIT) { split_h2(x0, x1, bh0, bl0); split_h2(x2, x3, bh1, bl1); }
                    else { bh0 = h2bits(__floats2half2_rn(x0, x1)); bh1 = h2bits(__floats2half2_rn(x2, x3)); }
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma16816(acc[m][n], ah[m], bh0, bh1);
                    if (SPLIT) {
                        float tmp[4] = {0.f, 0.f, 0.f, 0.f};
                        if (!F16C) mma16816(tmp, ah[m], bl0, bl1);
                        mma16816(tmp, al[m], bh0, bh1);
                        acc[m][n][0] += tmp[0] * kInv2048; acc[m][n][1] += tmp[1] * kInv2048; acc[m][n][2] += tmp[2] * kInv2048; acc[m][n][3] += tmp[3] * kInv2048;
                    }
                }
            }
        }
        }
        __syncthreads();  // D
        if (nxt_valid) tc_commit(ld, Cs, tid);
        tau = tau_nx;
    }

    // ---- epilogue
    __syncthreads();
    if ((tid & 15) == 0) {
#pragma unroll
        for (int j = 0; j < MT; ++j) { Fin[(tid >> 4) + 16 * j] = l_run[j]; Fin[RO + (tid >> 4) + 16 * j] = m_run[j]; }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = g + 8 * rr + 16 * m, h = h0 + r;
            if (h >= a.H) continue;
            const float l = Fin[r], mx = Fin[RO + r];
            if (a.direct) {
                const float mult = final_mult(mx, l, a.sinks, h);
                float* o = a.out + t * a.out_tok + static_cast<int64_t>(h) * a.out_head;
#pragma unroll
                for (int n = 0; n < 8; ++n)
                    *reinterpret_cast<float2*>(o + 64 * w + 8 * n + 2 * tq) = make_float2(acc[m][n][2 * rr] * mult, acc[m][n][2 * rr + 1] * mult);
            } else {
                const int64_t base = (static_cast<int64_t>(h) * a.T + t) * a.nsplit + s;
                if (nonempty || a.zero_empty) {
                    float* o = a.part + base * kR;
#pragma unroll
                    for (int n = 0; n < 8; ++n) *reinterpret_cast<float2*>(o + 64 * w + 8 * n + 2 * tq) = make_float2(acc[m][n][2 * rr], acc[m][n][2 * rr + 1]);
                }
                if (w == 0 && tq == 0) { a.pmd[base * 2] = mx; a.pmd[base * 2 + 1] = l; }
            }
        }
#endif
}
