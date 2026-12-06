// Project Maya - qwen4moe
//
// gpu/q4g_hcfast.cu - CUDA / HIP / emulation entry points and launchers for fast RMSNorm, fused HC combine +
// RMSNorm, and coalesced Q4_K HC up-mix (gpu/q4k_hcfast.h).
//
#include "q4k_hcfast.h"

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_norm_fast_entry(const q4a_norm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_norm_fast<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_combine_norm_entry(const q4a_hc_combine c, const q4a_norm n) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_combine_norm<NT>(q4_item(), lds, c, n);
}

template <int NT, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_up_mix_q4k_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_q4k<NT, TC>(q4_item(), lds, a);
}

void q4g_norm_fast(q4g_stream_t s, const q4a_norm & a) {
    q4a_check_norm(a);
    if (a.rows == 0) {
        return;
    }
    auto * k = &q4k_norm_fast_entry<q4k_hcfast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.rows, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 16u * sizeof(float), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_combine_norm(q4g_stream_t s, const q4a_hc_combine & c, const q4a_norm & n) {
    q4a_check_hc_combine(c);
    q4a_check_norm(n);
    auto * k = &q4k_hc_combine_norm_entry<q4k_hcfast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) n.rows, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), 16u * sizeof(float), s, c, n);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_up_mix_q4k(q4g_stream_t s, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    const int      tc  = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    const unsigned gx  = (unsigned) ((a.n_embd + 7) / 8);
    const size_t   lds = (size_t) (tc * 256 + 16 * tc * a.hc) * sizeof(float);
    void (*k)(const q4a_hc_mix) = tc == 1 ? &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 1>
                                : tc == 2 ? &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 2>
                                : tc == 4 ? &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 4>
                                          : &q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 8>;
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_hcfast_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

#if defined(Q4_GPU_CUDA)
// Four streams of four output elements. Each half-warp evaluates one gate in
// canonical element order. All streams run in parallel before the ordered mix.
template <uint32_t Type>
__global__ void Q4_LAUNCH_BOUNDS(256) q4k_hc_mix_rank256_entry(const q4a_hc_mix a) {
    using D = q4d<Type>;
    constexpr int bytes = 256 / D::QK * D::BYTES;
    constexpr int words = 4 * bytes / sizeof(uint2);
    __shared__ uint2 weights[4][words];
    __shared__ float xs[256], products[4][4];
    const int tid = threadIdx.x, stream = tid / 64, element = (tid % 64) / 16, lane = tid % 16;
    const int row = blockIdx.x * 4 + element, t = blockIdx.y;
    const uint8_t * base = a.w_up.data + ((uint64_t) stream * a.n_embd + blockIdx.x * 4) * bytes;
    for (int i = tid % 64; i < words; i += 64) {
        weights[stream][i] = reinterpret_cast<const uint2 *>(base)[i];
    }
    xs[tid ^ (tid / 16)] = a.lo[(int64_t) t * a.ldl + tid];
    __syncthreads();
    const uint8_t * w = reinterpret_cast<const uint8_t *>(weights[stream]) + element * bytes;
    float v[16];
    D::template run<16>(w + (16 * lane / D::QK) * D::BYTES, (16 * lane) % D::QK, v);
    float acc = 0.0f;
    Q4_UNROLL
    for (int i = 0; i < 16; ++i) {
        acc = q4_fma(v[i], xs[16 * lane + (i ^ lane)], acc);
    }
    const float gate = q4_sum16(q4_item(), acc) * a.w_up.scale;
    if (lane == 0) {
        products[stream][element] = a.xn[(int64_t) t * a.ldx + stream * a.n_embd + row] * q4x_sigmoid(gate);
    }
    __syncthreads();
    if (tid < 4) {
        float sum = 0.0f;
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            sum += products[s][tid];
        }
        a.mixed[(int64_t) t * a.ldm + blockIdx.x * 4 + tid] = sum * 0.25f;
    }
}

void q4g_hc_mix_rank256(q4g_stream_t s, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    auto * k = a.w_up.type == q4::T_Q6_K ? &q4k_hc_mix_rank256_entry<q4::T_Q6_K>
                                         : &q4k_hc_mix_rank256_entry<q4::T_Q8_0>;
    Q4_LAUNCH(k, dim3(a.n_embd / 4, a.T), dim3(256), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

void q4g_hcfast_check() {
#if defined(Q4_GPU_CUDA)
    q4g_check_kernel(&q4k_hc_mix_rank256_entry<q4::T_Q6_K>, 256, "q4k_hc_mix_rank256<Q6_K>");
    q4g_check_kernel(&q4k_hc_mix_rank256_entry<q4::T_Q8_0>, 256, "q4k_hc_mix_rank256<Q8_0>");
#endif
    q4g_check_kernel(&q4k_norm_fast_entry<q4k_hcfast_nt>, q4k_hcfast_nt, "q4k_norm_fast<256>");
    q4g_check_kernel(&q4k_hc_combine_norm_entry<q4k_hcfast_nt>, q4k_hcfast_nt, "q4k_hc_combine_norm<256>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 1>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 1>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 2>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 2>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 4>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 4>");
    q4g_check_kernel(&q4k_hc_up_mix_q4k_entry<q4k_hcfast_nt, 8>, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 8>");
}
