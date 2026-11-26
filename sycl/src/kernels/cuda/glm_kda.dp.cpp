// src/kernels/cuda/glm_kda.cu - the glm5-next KDA pieces.  See glm_kda.hpp for the math and layouts.
//
// Five kernels:
//
//   conv       one thread per (channel, token): the d_conv taps read x_proj where the window is
//              inside the sequence and the state columns where it is not, then SiLU.  READS the
//              history only - the slide is a separate kernel, because an in-place slide while
//              earlier tokens' threads still read the old columns is a race.
//   conv_slide one thread per channel: the history becomes the last (d_conv-1) columns of
//              [state | x_proj], oldest first; values are staged in registers before the write.
//   gate       one thread per output element: the lower-bound squash, reshaping (d_inner, T) into
//              (head_dim, n_head, T) on the way through.
//   recurrence ONE BLOCK PER HEAD, tokens looped INSIDE the block (the state is carried by the
//              block, so the sequential dependency never leaves the SM).  Phases per token,
//              __syncthreads between: key-axis row scale -> u = S^T k (one thread per j, reducing
//              over the key axis - strided, and fine at decode sizes) -> delta -> outer update ->
//              o = S^T q.  The 1/sqrt(dv) scale lands on o here, like ggml's kernel.
//   out_gate   one thread per (head, token): two passes over head_dim - the sum of squares for the
//              RMS, then the normed-and-gated write.
//
// All arithmetic f32; the parity harness holds the kernels to ref/glm.py's f64 loop at f32 tolerance.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/kernels/glm_kda.hpp"

#include <cstdio>
#include <cstdlib>

namespace maya::kernels {
namespace {

constexpr int KD_THREADS = 256;
constexpr int KD_MAX_D_CONV = 16;   // the slide's register staging

__dpct_inline__ float dsigmoid(float x) {
    return 1.0f / (1.0f + sycl::native::exp(-x));
}

__dpct_inline__ void glm_kda_conv_kernel(const float *__restrict__ x_proj,
                                         const float *__restrict__ conv_w,
                                         const float *__restrict__ conv_state,
                                         int d_inner, int d_conv, int T,
                                         float *__restrict__ out) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    const int total = d_inner * T;
    if (idx >= total) return;
    const int c = idx % d_inner;      // ggml order: features fastest
    const int t = idx / d_inner;
    const int hist = d_conv - 1;

    float acc = 0.0f;
    for (int tap = 0; tap < d_conv; ++tap) {
        const int src = t - hist + tap;
        const float x = src >= 0 ? x_proj[(size_t) src * d_inner + c]
                                 : conv_state[(size_t)(src + hist) + (size_t) hist * c];
        acc += conv_w[(size_t) tap + (size_t) d_conv * c] * x;
    }
    out[(size_t)t * d_inner + c] =
        acc / (1.0f + sycl::native::exp(-acc)); // silu
}

__dpct_inline__ void glm_kda_conv_slide_kernel(const float *__restrict__ x_proj,
                                               float *__restrict__ conv_state,
                                               int d_inner, int d_conv, int T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int c = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (c >= d_inner) return;
    const int hist = d_conv - 1;
    float nv[KD_MAX_D_CONV];
    for (int j = 0; j < hist; ++j) {
        const int src = T - hist + j;   // may still reach into the old state when T < hist
        nv[j] = src >= 0 ? x_proj[(size_t) src * d_inner + c]
                         : conv_state[(size_t)(src + hist) + (size_t) hist * c];
    }
#pragma unroll
    for (int j = 0; j < hist; ++j)
        conv_state[(size_t)j + (size_t)hist * c] = nv[j];
}

__dpct_inline__ void glm_kda_gate_kernel(const float *__restrict__ g,
                                         const float *__restrict__ ssm_a,
                                         float lower_bound, int head_dim,
                                         int n_head, int T,
                                         float *__restrict__ g1) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    const int total = head_dim * n_head * T;
    if (idx >= total) return;
    const int e = idx % head_dim;
    const int h = (idx / head_dim) % n_head;
    const int t = idx / (head_dim * n_head);
    // g arrives (d_inner, T) in ggml head order: row e + head_dim*h
    const float v = g[(size_t)(e + head_dim * h) + (size_t) t * head_dim * n_head];
    g1[idx] = lower_bound * dsigmoid(-v * ssm_a[h]);
}

/*
DPCT1110: The total declared local variable size in device function
glm_kda_recurrence_kernel exceeds 128 bytes and may cause high register
pressure. Consult with your hardware vendor to find the total register size
available and adjust the code, or use smaller sub-group size to avoid high
register pressure.
*/
__dpct_inline__ void glm_kda_recurrence_kernel(
    const float *__restrict__ q, const float *__restrict__ k,
    const float *__restrict__ v, const float *__restrict__ g1,
    const float *__restrict__ beta, float *__restrict__ state, int n_head,
    int head_dim, int T, float *__restrict__ out, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int h = item_ct1.get_group(2);
    if (h >= n_head) return;
    const int dk = head_dim;
    const int tid = item_ct1.get_local_id(2);
    const int nt = item_ct1.get_local_range(2);
    const float scale = sycl::rsqrt((float)dk);

    float* S = state + (size_t) h * dk * dk;   // S[i*dk + j], row i = KEY axis
    auto smem = (float *)dpct_local;           // u (dk) then delta (dk)
    float* s_u = smem;
    float* s_delta = smem + dk;

    for (int t = 0; t < T; ++t) {
        const float* qt = q + ((size_t) t * n_head + h) * dk;
        const float* kt = k + ((size_t) t * n_head + h) * dk;
        const float* vt = v + ((size_t) t * n_head + h) * dk;
        const float* gt = g1 + ((size_t) t * n_head + h) * dk;
        const float b = beta[(size_t) t * n_head + h];

        // the gate scales the KEY axis: S[i][:] *= exp(g1[i])
        for (int i = tid; i < dk; i += nt) {
            const float decay = sycl::native::exp(gt[i]);
#pragma unroll
            for (int j = 0; j < dk; ++j) S[(size_t)i * dk + j] *= decay;
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();

        // u[j] = sum_i S[i][j] * k[i]   (= (S^T k)[j])
        for (int j = tid; j < dk; j += nt) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < dk; ++i) acc += S[(size_t)i * dk + j] * kt[i];
            s_u[j] = acc;
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();

        // delta[j] = beta * (v[j] - u[j])
#pragma unroll
        for (int j = tid; j < dk; j += nt) s_delta[j] = b * (vt[j] - s_u[j]);
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();

        // S[i][j] += k[i] * delta[j]
        for (int idx = tid; idx < dk * dk; idx += nt) {
            const int i = idx / dk, j = idx % dk;
            S[(size_t) i * dk + j] += kt[i] * s_delta[j];
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();

        // o[j] = (1/sqrt(dk)) * sum_i S[i][j] * q[i]   (= (1/sqrt(dv)) * (S^T q)[j])
        for (int j = tid; j < dk; j += nt) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < dk; ++i) acc += S[(size_t)i * dk + j] * qt[i];
            out[((size_t) t * n_head + h) * dk + j] = acc * scale;
        }
        /*
        DPCT1118: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
}

__dpct_inline__ void glm_kda_out_gate_kernel(const float *__restrict__ o,
                                             const float *__restrict__ norm_w,
                                             const float *__restrict__ g2,
                                             int head_dim, int n_head, int T,
                                             float eps,
                                             float *__restrict__ gated) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    if (idx >= n_head * T) return;
    const int h = idx % n_head;
    const int t = idx / n_head;
    const float* ot = o + ((size_t) t * n_head + h) * head_dim;
    const float* gt = g2 + ((size_t) t * n_head + h) * head_dim;

    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < head_dim; ++e) ss += ot[e] * ot[e];
    const float inv = sycl::rsqrt(ss / (float)head_dim + eps);
#pragma unroll
    for (int e = 0; e < head_dim; ++e)
        gated[((size_t) t * n_head + h) * head_dim + e] = ot[e] * inv * norm_w[e] * dsigmoid(gt[e]);
}

}  // namespace

void glm_kda_conv(const float* x_proj, const float* conv_w, float* conv_state, int d_inner, int d_conv,
                  int T, float* out, void* stream) {
    if (d_inner <= 0 || d_conv <= 1 || T <= 0) return;
    if (d_conv > KD_MAX_D_CONV + 1) {
        std::fprintf(stderr, "glm_kda_conv: d_conv %d exceeds the kernel's %d\n", d_conv, KD_MAX_D_CONV + 1);
        std::exit(1);
    }
    dpct::queue_ptr st = maya::gpuport::q_of(stream);
    const int total = d_inner * T;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        st->parallel_for<dpct_kernel_name<class glm_kda_conv_kernel_7cd16d>>(
            sycl::nd_range<3>(
                sycl::range(1, 1, (total + KD_THREADS - 1) / KD_THREADS) *
                    sycl::range(1, 1, KD_THREADS),
                sycl::range(1, 1, KD_THREADS)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                glm_kda_conv_kernel(x_proj, conv_w, conv_state, d_inner, d_conv,
                                    T, out);
            });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        st->parallel_for<
            dpct_kernel_name<class glm_kda_conv_slide_kernel_d120c9>>(
            sycl::nd_range<3>(
                sycl::range(1, 1, (d_inner + KD_THREADS - 1) / KD_THREADS) *
                    sycl::range(1, 1, KD_THREADS),
                sycl::range(1, 1, KD_THREADS)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                glm_kda_conv_slide_kernel(x_proj, conv_state, d_inner, d_conv,
                                          T);
            });
    }
}

void glm_kda_gate(const float* g, const float* ssm_a, float lower_bound, int head_dim, int n_head, int T,
                  float* g1, void* stream) {
    if (head_dim <= 0 || n_head <= 0 || T <= 0) return;
    const int total = head_dim * n_head * T;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<dpct_kernel_name<class glm_kda_gate_kernel_97ea07>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (total + KD_THREADS - 1) / KD_THREADS) *
                        sycl::range(1, 1, KD_THREADS),
                    sycl::range(1, 1, KD_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    glm_kda_gate_kernel(g, ssm_a, lower_bound, head_dim, n_head,
                                        T, g1);
                });
    }
}

void glm_kda_recurrence(const float* q, const float* k, const float* v, const float* g1, const float* beta,
                        float* state, int n_head, int head_dim, int T, float* out, void* stream) {
    if (n_head <= 0 || head_dim <= 0 || T <= 0) return;
    if (head_dim > KD_THREADS) {
        std::fprintf(stderr, "glm_kda_recurrence: head_dim %d exceeds the kernel's %d threads\n", head_dim,
                     KD_THREADS);
        std::exit(1);
    }
    /*
    DPCT1083: The size of local memory in the migrated code may be different
    from the original code. Check that the allocated memory size in the migrated
    code is correct.
    */
    const size_t smem = (size_t)2 * head_dim * sizeof(float);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class glm_kda_recurrence_kernel_bbebc7>>(
                    sycl::nd_range<3>(sycl::range(1, 1, n_head) *
                                          sycl::range(1, 1, KD_THREADS),
                                      sycl::range(1, 1, KD_THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        glm_kda_recurrence_kernel(
                            q, k, v, g1, beta, state, n_head, head_dim, T, out,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
    }
}

void glm_kda_out_gate(const float* o, const float* norm_w, const float* g2, int head_dim, int n_head, int T,
                      float eps, float* gated, void* stream) {
    if (head_dim <= 0 || n_head <= 0 || T <= 0) return;
    const int total = n_head * T;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<
                dpct_kernel_name<class glm_kda_out_gate_kernel_84731c>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (total + KD_THREADS - 1) / KD_THREADS) *
                        sycl::range(1, 1, KD_THREADS),
                    sycl::range(1, 1, KD_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    glm_kda_out_gate_kernel(o, norm_w, g2, head_dim, n_head, T,
                                            eps, gated);
                });
    }
}

}  // namespace maya::kernels
