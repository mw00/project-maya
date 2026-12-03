// src/ik2/ik2_rdna_at.inc - AMD (HIP) only, included by ik2_rdna.inc: the prompt's fused attention,
// attn_flash_rdna_kernel's job with its relative bias read early.  That kernel reads a logit's bias value from the
// table in global memory inside the logit's own line, one value at a time behind a branch: a wave waits for each of
// the 16 reads of a tile in turn, and on a sliding layer (every key within the bias's extent) that wait is most of
// the tile's time.  Here a wave asks for the tile's 16 values at once, before its Q K^T products, so the reads are
// in flight while the matrix cores work; a lane outside the extent reads the row's first value and drops it.
// The arithmetic is attn_flash_rdna_kernel's, line for line - the queries, the products in the same order, the
// online softmax, the partial sums - and the bias goes onto a logit as the compiler puts it there in that kernel
// (the scaled product rounded, then bias x log2(e) fused on: written out, since the line's shape changed), so the
// partials are the same bits; tests/ik2_rdna_at_test.cu holds them to it.  The splits and the combine: untouched.
//
// A block can also take RB heads of one K / V head (4 waves a head): they read the same keys in the same tiles (a
// block's tiles follow from its queries, not from its head), so the tile is loaded, made FP16 and transposed once
// for them, by all of the block's threads (a wave's P unpadded, so that two blocks of three heads share a CU's
// shared memory).  Measured on an RDNA 3.5 integrated GPU it does not pay - sliding layers the same, full layers
// at a long context slower (the larger block waits longer at its barriers than the conversion saves) - so the
// default is one head a block; the other shapes stay as a measurement for other GPUs.
// IK2_RDNA_AT=0: attn_flash_rdna_kernel again; 12 / 13 / 16: 2 / 3 / 6 heads a block.

namespace {

constexpr int kRgPld = kRfBN;   // (a wave's P [16][key])

template <class KVT, int RB>
__global__ void __launch_bounds__(kRfNW * 32 * RB)
attn_flash_rdna_g_kernel(const uint16_t* __restrict__ q16, int q_ld, const KVT* __restrict__ kc,
                         const KVT* __restrict__ vc, int kv_cap, int H, int KV, int Tq, int qpos0, float qk_scale,
                         const float* __restrict__ bias, int extent, int window, int n_split,
                         float* __restrict__ o_part, float2* __restrict__ ml_part) {
#if defined(MAYA_RDNA_WMMA)
    using namespace maya::kernels;
    constexpr int NT = kRfNW * 32 * RB;
    constexpr bool F8 = sizeof(KVT) == 1;
    __shared__ __align__(16) uint16_t Ks[kRfBN * kRfLd];                 // [key][dim]
    __shared__ __align__(16) uint16_t Vt[kFaD * kRfVld];                 // [dim][key]
    __shared__ __align__(16) uint16_t Pss[kRfNW * RB * 16 * kRgPld];     // each wave's P [16][key]
    const int tid = threadIdx.x, warp = tid >> 5, hi = (tid & 31) >> 4, ln = tid & 15;
    uint16_t* Ps = Pss + warp * 16 * kRgPld;
    // (the block's heads share a K / V head: RB divides H / KV)
    const int h = blockIdx.y * RB + warp / kRfNW, split = blockIdx.z, g = (blockIdx.y * RB) / (H / KV), KD = KV * kFaD;
    constexpr int BM = 16 * kRfNW;
    const int i0 = blockIdx.x * BM, i_last = min(Tq, i0 + BM) - 1;
    const int k_hi = qpos0 + i_last + 1, k_lo = max(0, qpos0 + i0 - window + 1);
    const int n_tiles = (k_hi - k_lo + kRfBN - 1) / kRfBN;
    const int per = (n_tiles + n_split - 1) / n_split;
    const int t0 = min(n_tiles, split * per), t1 = min(n_tiles, t0 + per);
    const int wi = i0 + (warp % kRfNW) * 16;
    wmma_h16 qf[kFaD / 16];   // (the lane's query row wi + ln, its 128 dims)
    {
        const int iq = wi + ln;
        const uint16_t* qr = q16 + (size_t) (iq < Tq ? iq : 0) * q_ld + (size_t) h * kFaD;
#pragma unroll
        for (int kk = 0; kk < kFaD / 16; ++kk) qf[kk] = iq < Tq ? rm_frag(qr + kk * 16) : wmma_h16{};
    }
    wmma_f8 o[kFaD / 16];
#pragma unroll
    for (int j = 0; j < kFaD / 16; ++j) o[j] = wmma_f8{};
    float mx[8], ls[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) mx[i] = -INFINITY, ls[i] = 0.0f;
    const float sc = qk_scale * kLog2e;
    using Raw = typename std::conditional<F8, uint2, uint4>::type;
    Raw zr;
    __builtin_memset(&zr, 0, sizeof zr);
    auto h8 = [&](const Raw& r) -> uint4 {
        if constexpr (F8) return e4m3x8_h8(r);
        else return r;
    };
    for (int t = t0; t < t1; ++t) {
        const int kt = k_lo + t * kRfBN;
        __syncthreads();   // (the previous tile's reads done)
        // K: 8 values a thread a turn, by (key c / 16, 8 dims from 8 (c % 16))
#pragma unroll
        for (int c = tid; c < kRfBN * kFaD / 8; c += NT) {
            const int row = c >> 4, col = (c & 15) * 8, kp = kt + row;
            const bool ok = kp < k_hi;
            const int pr = ok ? (kv_cap > 0 ? kp % kv_cap : kp) : 0;
            *(uint4*) (Ks + row * kRfLd + col) = h8(ok ? *(const Raw*) (kc + (size_t) pr * KD + (size_t) g * kFaD + col) : zr);
        }
        // V transposed: a pair of keys (c % 16) x 8 dims (from 8 (c / 16)) a thread a turn, taken from the block's
        // other end so that K's and V's turns spread over the threads; a row's 16 words as attn_flash_rdna_kernel's
#pragma unroll
        for (int c = NT - 1 - tid; c < (kRfBN / 2) * (kFaD / 8); c += NT) {
            const int vp = c & 15, vh = c >> 4;
            Raw vr[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int kp = kt + 2 * vp + j;
                const bool ok = kp < k_hi;
                const int pr = ok ? (kv_cap > 0 ? kp % kv_cap : kp) : 0;
                vr[j] = ok ? *(const Raw*) (vc + (size_t) pr * KD + (size_t) g * kFaD + 8 * vh) : zr;
            }
            uint32_t* Vt32 = (uint32_t*) Vt;
            const uint4 a = h8(vr[0]), b = h8(vr[1]);
            const uint32_t aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int d = 8 * vh + 2 * m;
                Vt32[d * (kRfVld / 2) + vp] = (aw[m] & 0xFFFFu) | (bw[m] << 16);
                Vt32[(d + 1) * (kRfVld / 2) + vp] = (aw[m] >> 16) | (bw[m] & 0xFFFF0000u);
            }
        }
        __syncthreads();
        // does this wave's rows see any key of the tile, and is any distance within the bias's extent?
        const bool any = !(kt > qpos0 + wi + 15 || kt + kRfBN - 1 < qpos0 + wi - window + 1) && wi < Tq;
        const bool near = qpos0 + wi - (kt + kRfBN - 1) < extent;
        if (!any) continue;
        // the tile's bias values (the table's value at the distance; a lane out of the extent: the row's first, unused)
        float bv[kRfBN / 16][8];
#pragma unroll
        for (int j = 0; j < kRfBN / 16; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) bv[j][i] = 0.0f;
        if (near) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ia = wi + wmma_row(i, hi), qa = qpos0 + ia;
                const float* brow = bias + ((size_t) (ia < Tq ? ia : 0) * H + h) * extent;
#pragma unroll
                for (int j = 0; j < kRfBN / 16; ++j) {
                    const int dist = qa - (kt + 16 * j + ln);
                    bv[j][i] = brow[ia < Tq && dist >= 0 && dist < extent ? dist : 0];
                }
            }
        }
        wmma_f8 s[kRfBN / 16];
#pragma unroll
        for (int j = 0; j < kRfBN / 16; ++j) s[j] = wmma_f8{};
#pragma unroll
        for (int kk = 0; kk < kFaD / 16; ++kk)
#pragma unroll
            for (int j = 0; j < kRfBN / 16; ++j)
                s[j] = wmma_f16(qf[kk], rm_frag(Ks + (16 * j + ln) * kRfLd + kk * 16), s[j]);
        float u[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = wmma_row(i, hi), ia = wi + m, qa = qpos0 + ia;
            float mxi = -INFINITY;
#pragma unroll
            for (int j = 0; j < kRfBN / 16; ++j) {
                const int kp = kt + 16 * j + ln, dist = qa - kp;
                float v = s[j][i] * sc;
                if (near && ia < Tq && dist >= 0 && dist < extent) v = __builtin_fmaf(bv[j][i], kLog2e, v);
                v = (dist < 0 || kp < qa - window + 1 || ia >= Tq) ? -INFINITY : v;
                s[j][i] = v;
                mxi = fmaxf(mxi, v);
            }
#pragma unroll
            for (int sh = 1; sh < 16; sh <<= 1) mxi = fmaxf(mxi, __shfl_xor_sync(0xffffffffu, mxi, sh));
            const float mn = fmaxf(mx[i], mxi);
            const float cf = mn == -INFINITY ? 1.0f : exp2f(mx[i] - mn);
            u[i] = mn == -INFINITY ? 0.0f : mn;
            mx[i] = mn;
            ls[i] *= cf;
#pragma unroll
            for (int j = 0; j < kFaD / 16; ++j) o[j][i] *= cf;
        }
#pragma unroll
        for (int j = 0; j < kRfBN / 16; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float p = exp2f(s[j][i] - u[i]);
                ls[i] += p;
                Ps[wmma_row(i, hi) * kRgPld + 16 * j + ln] = f2h(p);
            }
        __syncwarp();
#pragma unroll
        for (int kk = 0; kk < kRfBN / 16; ++kk) {
            const wmma_h16 a = rm_frag(Ps + ln * kRgPld + kk * 16);
#pragma unroll
            for (int j = 0; j < kFaD / 16; ++j) o[j] = wmma_f16(a, rm_frag(Vt + (16 * j + ln) * kRfVld + kk * 16), o[j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int sh = 1; sh < 16; sh <<= 1) ls[i] += __shfl_xor_sync(0xffffffffu, ls[i], sh);
    // the split's partials: o_part [split][Tq][H][D], ml_part [split][Tq][H] = (max in log2 units, sum)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int ia = wi + wmma_row(i, hi);
        if (ia >= Tq) continue;
        float* op = o_part + (((size_t) split * Tq + ia) * H + h) * kFaD + ln;
#pragma unroll
        for (int j = 0; j < kFaD / 16; ++j) op[16 * j] = o[j][i];
        if (ln == 0) ml_part[((size_t) split * Tq + ia) * H + h] = make_float2(mx[i], ls[i]);
    }
#else
    __trap();   // (never launched: attn_flash_available() is false without the matrix cores)
#endif
}

int g_ra_set = -1;   // attn_flash_rdna_set

template <class KVT>
bool attn_flash_rdna_g(const uint16_t* q16, int q_ld, const KVT* kc, const KVT* vc, int kv_cap, int H, int KV, int Tq,
                       int qpos0, float qk_scale, const float* bias, int extent, int window, int n_split,
                       float* o_part, float2* ml_part, cudaStream_t s) {
    static const int env = std::getenv("IK2_RDNA_AT") ? std::atoi(std::getenv("IK2_RDNA_AT")) : 1;
    const int mode = g_ra_set >= 0 ? g_ra_set : env;
    if (mode <= 0 || KV <= 0 || H % KV) return false;
    const int rb = mode >= 10 ? mode - 10 : 1;   // (10 + n: n heads a block, a measurement)
    if (rb < 1 || (H / KV) % rb) return false;
    const dim3 grid((unsigned) ((Tq + 16 * kRfNW - 1) / (16 * kRfNW)), (unsigned) (H / rb), (unsigned) n_split);
#define RA_LAUNCH(RR)                                                                                                     case RR:                                                                                                                  attn_flash_rdna_g_kernel<KVT, RR><<<grid, kRfNW * 32 * RR, 0, s>>>(q16, q_ld, kc, vc, kv_cap, H, KV, Tq, qpos0,                                                                           qk_scale, bias, extent, window, n_split,                                                                             o_part, ml_part);                                  break;
    switch (rb) {
        RA_LAUNCH(1)
        RA_LAUNCH(2)
        RA_LAUNCH(3)
        RA_LAUNCH(6)
    default: return false;
    }
#undef RA_LAUNCH
    check("attn_flash_rdna_g");
    return true;
}

}  // namespace

void attn_flash_rdna_set(int mode) { g_ra_set = mode; }
