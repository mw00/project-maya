// src/kernels/cuda/glm_hip_kda.cu - HIP-only vectorized KDA prep (uint2 BF16 loads, 0-ULP exact) & zero-spill KDA window.
#if defined(MAYA_USE_HIP)

#include "maya/kernels/glm_hip_kda.hpp"

#include <cuda_fp16.h>
#include <cstdlib>

namespace maya::kernels::glm_hip_kda {
namespace {

struct block_q8_1_kda {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_1_kda) == 36, "block_q8_1 size");

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    v = warp == 0 ? (lane < 4 ? sred[lane] : 0.0f) : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sred[0] = v;
    __syncthreads();
    return sred[0];
}

__device__ __forceinline__ float block_sum_256(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    v = warp == 0 ? (lane < 8 ? sred[lane] : 0.0f) : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) sred[0] = v;
    __syncthreads();
    return sred[0];
}

__device__ __forceinline__ float dsigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ void q8_1_store_warp(float v, block_q8_1_kda* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

// Vectorized T=1 KDA prep: coalesced uint2 BF16 loads (256B/warp) + LDS transpose for 0-ULP bit-exact order.
__global__ void __launch_bounds__(128) kda_prep_hip_kernel(const glmf::KdaPrepArgs a) {
    constexpr int HD = 128;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h = blockIdx.x, role = blockIdx.y;
    const int d_inner = a.n_head * HD;
    __shared__ float sred[4];
    __shared__ float sv[HD];

    if (role < 3) {
        const int c = h * HD + tid;
        const int hist = a.d_conv - 1;
        float* st = a.conv_state + (size_t) role * d_inner * hist + (size_t) hist * c;
        const float* w = a.conv_w[role] + (size_t) a.d_conv * c;
        const float xp = a.proj[role][c];
        float acc = 0.0f;
        for (int tap = 0; tap < hist; ++tap) acc += w[tap] * st[tap];
        acc += w[hist] * xp;
        float y = acc / (1.0f + __expf(-acc));
        for (int j = 0; j + 1 < hist; ++j) st[j] = st[j + 1];
        st[hist - 1] = xp;
        if (role < 2) {
            const float ss = block_sum_128(y * y, sred);
            y = y * rsqrtf(ss + 1e-6f);
        }
        a.out[role][c] = y;
        return;
    }

    const bool is_g1 = role < 7;
    const int quarter = (role - 3) & 3;
    const float* in = is_g1 ? a.fa : a.ga;
    const uint16_t* W = is_g1 ? a.f_b : a.g_b;
    sv[tid] = in[tid];
    __syncthreads();
    const float4 xv = *reinterpret_cast<const float4*>(&sv[4 * lane]);
    const int rbase = quarter * 32 + warp * 8;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int c = h * HD + rbase + r;
        const uint2 wv = *reinterpret_cast<const uint2*>(W + (size_t) c * HD + 4 * lane);
        float acc = __uint_as_float(wv.x << 16) * xv.x + __uint_as_float(wv.x & 0xffff0000u) * xv.y +
                    __uint_as_float(wv.y << 16) * xv.z + __uint_as_float(wv.y & 0xffff0000u) * xv.w;
        acc = warp_sum(acc);
        if (lane == 0) {
            if (is_g1) {
                const float v = acc + a.dt_bias[c];
                a.g1[c] = a.lower_bound * dsigmoid(-v * a.ssm_a[h]);
            } else {
                a.g2[c] = acc;
            }
        }
    }
}

// Vectorized & zero-spill multi-token KDA prep (NT = 2..4): compile-time NT eliminates acc[8] scratch spills!
template <int NT>
__global__ void __launch_bounds__(128) kda_prep_win_hip_kernel(const glmf::KdaPrepArgs a) {
    constexpr int HD = 128;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h = blockIdx.x, role = blockIdx.y;
    const int d_inner = a.n_head * HD;
    __shared__ float sred[4];
    __shared__ float sv[NT][HD];

    if (role < 3) {
        const int c = h * HD + tid;
        const int hist = a.d_conv - 1;
        float* st = a.conv_state + (size_t) role * d_inner * hist + (size_t) hist * c;
        const float* w = a.conv_w[role] + (size_t) a.d_conv * c;
        float st_r[4];
        float w_r[5];
        for (int tap = 0; tap < hist; ++tap) { st_r[tap] = st[tap]; w_r[tap] = w[tap]; }
        w_r[hist] = w[hist];
#pragma unroll
        for (int tok = 0; tok < NT; ++tok) {
            const float xp = a.proj[role][(size_t) tok * d_inner + c];
            float acc = 0.0f;
            for (int tap = 0; tap < hist; ++tap) acc += w_r[tap] * st_r[tap];
            acc += w_r[hist] * xp;
            float y = acc / (1.0f + __expf(-acc));
            for (int j = 0; j + 1 < hist; ++j) st_r[j] = st_r[j + 1];
            st_r[hist - 1] = xp;
            if (role < 2) {
                const float ss = block_sum_128(y * y, sred);
                y = y * rsqrtf(ss + 1e-6f);
            }
            a.out[role][(size_t) tok * d_inner + c] = y;
        }
        for (int j = 0; j < hist; ++j) st[j] = st_r[j];
        return;
    }

    const bool is_g1 = role < 7;
    const int quarter = (role - 3) & 3;
    const float* in = is_g1 ? a.fa : a.ga;
    const uint16_t* W = is_g1 ? a.f_b : a.g_b;
#pragma unroll
    for (int tok = 0; tok < NT; ++tok) sv[tok][tid] = in[(size_t) tok * HD + tid];
    __syncthreads();

    float4 xv[NT];
#pragma unroll
    for (int tok = 0; tok < NT; ++tok) xv[tok] = *reinterpret_cast<const float4*>(&sv[tok][4 * lane]);

    const int rbase = quarter * 32 + warp * 8;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int c = h * HD + rbase + r;
        const uint2 wv = *reinterpret_cast<const uint2*>(W + (size_t) c * HD + 4 * lane);
        const float w0 = __uint_as_float(wv.x << 16);
        const float w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16);
        const float w3 = __uint_as_float(wv.y & 0xffff0000u);
#pragma unroll
        for (int tok = 0; tok < NT; ++tok) {
            const float sum = warp_sum(w0 * xv[tok].x + w1 * xv[tok].y + w2 * xv[tok].z + w3 * xv[tok].w);
            if (lane == 0) {
                if (is_g1) {
                    const float v = sum + a.dt_bias[c];
                    a.g1[(size_t) tok * d_inner + c] = a.lower_bound * dsigmoid(-v * a.ssm_a[h]);
                } else {
                    a.g2[(size_t) tok * d_inner + c] = sum;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
kda_rec_win_hip_kernel(const float* __restrict__ q, const float* __restrict__ k,
                       const float* __restrict__ v, const float* __restrict__ g1,
                       const float* __restrict__ beta_raw, float* __restrict__ state,
                       const float* __restrict__ g2, const float* __restrict__ norm_w,
                       float eps, int n_head, uint8_t* __restrict__ out_bytes,
                       size_t out_stride_bytes, int n_tok) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int t = threadIdx.x, j = t & (HD - 1), half = t >> 7, lane = t & 31;
    const size_t d_inner = (size_t) n_head * HD;
    __shared__ float sq[HD], sk[HD], sdec[HD], sdel[HD];
    __shared__ float sacc[2][HD];
    __shared__ float sred[8];
    float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) reg[ii] = Sh[(half * 64 + ii) * HD + j];
    const float nw = half == 0 ? norm_w[j] : 0.0f;

    for (int tok = 0; tok < n_tok; ++tok) {
        const size_t off = (size_t) tok * d_inner + (size_t) h * HD;
        if (t < HD) {
            sq[t] = q[off + t];
            sk[t] = k[off + t];
            sdec[t] = __expf(g1[off + t]);
        }
        const float b = 1.0f / (1.0f + expf(-beta_raw[(size_t) tok * n_head + h]));
        __syncthreads();
        float A = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float s = reg[ii] * sdec[i];
            reg[ii] = s;
            A += s * sk[i];
        }
        sacc[half][j] = A;
        __syncthreads();
        if (half == 0) sdel[j] = b * (v[off + j] - (sacc[0][j] + sacc[1][j]));
        __syncthreads();
        const float dl = sdel[j];
        float O = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float s2 = reg[ii] + sk[i] * dl;
            reg[ii] = s2;
            O += s2 * sq[i];
        }
        __syncthreads();
        sacc[half][j] = O;
        __syncthreads();
        const float o = (sacc[0][j] + sacc[1][j]) * rsqrtf((float) HD);
        float ss = half == 0 ? o * o : 0.0f;
        ss = block_sum_256(ss, sred);
        const float inv = rsqrtf(ss / (float) HD + eps);
        if (half == 0) {
            const float gv = o * inv * nw * dsigmoid(g2[off + j]);
            auto* out_q8 = (block_q8_1_kda*) (out_bytes + (size_t) tok * out_stride_bytes);
            q8_1_store_warp(gv, out_q8 + h * (HD / 32) + (j >> 5), lane);
        }
        if (tok + 1 < n_tok) __syncthreads();
    }
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) Sh[(half * 64 + ii) * HD + j] = reg[ii];
}

} // namespace

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_HIP_KDA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

bool kda_prep(const glmf::KdaPrepArgs& a, cudaStream_t s) {
    if (!enabled() || a.head_dim != 128 || a.n_head <= 0 || a.d_conv > 5) return false;
    kda_prep_hip_kernel<<<dim3((unsigned) a.n_head, 11), 128, 0, s>>>(a);
    return true;
}

bool kda_win(const glmf::KdaPrepArgs& a, const float* beta_raw, float* state, const float* norm_w, float eps,
             float* tmp, void* out_q8_1, size_t out_stride_bytes, int n_tok, cudaStream_t s) {
    if (!enabled() || a.head_dim != 128 || a.n_head <= 0 || a.d_conv > 5 || tmp == nullptr ||
        n_tok < 2 || n_tok > 4)
        return false;
    const size_t di = (size_t) a.n_head * a.head_dim;
    glmf::KdaPrepArgs pa = a;
    pa.out[0] = tmp;
    pa.out[1] = tmp + 8 * di;
    pa.out[2] = tmp + 16 * di;
    pa.g1 = tmp + 24 * di;
    pa.g2 = tmp + 32 * di;
    const dim3 gprep((unsigned) a.n_head, 11);
    if (n_tok == 2) kda_prep_win_hip_kernel<2><<<gprep, 128, 0, s>>>(pa);
    else if (n_tok == 3) kda_prep_win_hip_kernel<3><<<gprep, 128, 0, s>>>(pa);
    else kda_prep_win_hip_kernel<4><<<gprep, 128, 0, s>>>(pa);
    kda_rec_win_hip_kernel<<<(unsigned) a.n_head, 256, 0, s>>>(pa.out[0], pa.out[1], pa.out[2], pa.g1, beta_raw,
                                                               state, pa.g2, norm_w, eps, a.n_head,
                                                               (uint8_t*) out_q8_1, out_stride_bytes, n_tok);
    return true;
}

} // namespace maya::kernels::glm_hip_kda

#endif // MAYA_USE_HIP
