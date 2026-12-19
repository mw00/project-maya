// Dense K-quant prefill: decode each weight tile once for 64 input columns.
// Included inside nc_iq_gpu.cu's anonymous namespace, after the IQ decoders.
#if defined(MAYA_USE_HIP)
using kp_h16 = _Float16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ iq_hip_f8v kp_mma(kp_h16 a, kp_h16 b, iq_hip_f8v c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__GFX12__)
    using h8 = _Float16 __attribute__((ext_vector_type(8)));
    const int k0 = ((int) threadIdx.x & 31) / 16 * 8;
    h8 aa, bb;
    for (int i = 0; i < 8; ++i) { aa[i] = a[k0 + i]; bb[i] = b[k0 + i]; }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa, bb, c);
#else
    __builtin_trap();
    return c;
#endif
}

template <uint32_t TYPE, bool RELU2>
__global__ __launch_bounds__(128) void kquant_dense_prefill_kernel(
        const uint8_t * __restrict__ W, const float * __restrict__ X, int ldx,
        float * __restrict__ Y, int ldy, int N, int K, int T) {
    constexpr int LD = 40;
    alignas(16) __shared__ _Float16 sx[64 * LD], sw[64 * LD];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 1, wn = wave >> 1;
    const int t0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const int r = tid >> 1, c = (tid & 1) * 16;
    iq_hip_f8v acc[2][2] = {};
    const size_t rb = (size_t) (K >> 8) * IqTraits<TYPE>::B;
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int j = 0; j < 16; ++j) {
            sx[r * LD + c + j] = t0 + r < T ? (_Float16) X[(size_t) (t0 + r) * ldx + k0 + c + j] : (_Float16) 0;
        }
        if (n0 + r < N) {
            const uint8_t * blk = W + (size_t) (n0 + r) * rb + (size_t) (k0 >> 8) * IqTraits<TYPE>::B;
            const float d = TYPE == T_Q3_K ? iq_load_f16(blk + 108) :
                            TYPE == T_Q6_K ? iq_load_f16(blk + 208) : iq_load_f16(blk);
            const float dm = TYPE == T_Q4_K ? iq_load_f16(blk + 2) : 0.0f;
            for (int h = 0; h < 2; ++h) {
                int32_t lo, hi;
                float sc, mn;
                iq_decode8_d<TYPE, false>(blk, nullptr, d, dm, (k0 >> 5) & 7, c / 8 + h, lo, hi, sc, mn);
                for (int j = 0; j < 4; ++j) {
                    sw[r * LD + c + h * 8 + j] = (_Float16) (sc * (float) (int8_t) ((lo >> (8 * j)) & 255) - mn);
                    sw[r * LD + c + h * 8 + j + 4] = (_Float16) (sc * (float) (int8_t) ((hi >> (8 * j)) & 255) - mn);
                }
            }
        } else {
            for (int j = 0; j < 16; ++j) { sw[r * LD + c + j] = (_Float16) 0; }
        }
        iq_hip_lds_sync();
        for (int kk = 0; kk < 32; kk += 16) {
            kp_h16 a[2], b[2];
            for (int i = 0; i < 2; ++i) {
                __builtin_memcpy(&a[i], sx + (32 * wm + 16 * i + (lane & 15)) * LD + kk, 32);
                __builtin_memcpy(&b[i], sw + (32 * wn + 16 * i + (lane & 15)) * LD + kk, 32);
            }
            for (int mi = 0; mi < 2; ++mi) {
                for (int ni = 0; ni < 2; ++ni) { acc[mi][ni] = kp_mma(a[mi], b[ni], acc[mi][ni]); }
            }
        }
        iq_hip_lds_sync();
    }
    for (int mi = 0; mi < 2; ++mi) {
        for (int ni = 0; ni < 2; ++ni) {
            const int n = n0 + 32 * wn + 16 * ni + (lane & 15);
            for (int i = 0; i < 8; ++i) {
                const int t = t0 + 32 * wm + 16 * mi + iq_hip_wmma_row(i, lane >> 4);
                if (t < T && n < N) {
                    const float v = acc[mi][ni][i];
                    Y[(size_t) t * ldy + n] = RELU2 ? iq_clamped_relu2(v) : v;
                }
            }
        }
    }
}
#endif
