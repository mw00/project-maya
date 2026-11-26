// src/kernels/cuda/router_sigmoid.cu - the glm5-next MoE router.  See router_sigmoid.hpp for the math.
//
// The same one-block-per-token shape as router_top10.cu, and simpler: sigmoid needs no max
// subtraction (it is bounded in (0, 1)), so there is no tree reduction at all - the kernel is
//
//     parallel : p[e] = sigmoid(l[e]);  sel[e] = p[e] + bias[e]
//     parallel : rank(e) over sel, the SAME stable-descending rank formula router_top10 uses
//     one thread: gather w in rank order, sum it ascending in double, clamp at 2**-14, scale
//
// The rank formula is reproduced exactly because it IS the tie rule:
//
//     rank(e) = #{ f : sel[f] > sel[e] }  +  #{ f < e : sel[f] == sel[e] }
//
// which is "stable argsort of -sel, ties by ascending index" - what ref/glm.py's top_k_desc
// produces with numpy's stable sort.  The bias is applied to sel ONLY; the gathered weights are
// the unbiased p (router_sigmoid.hpp's trap).
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/kernels/router_sigmoid.hpp"

#include <cstdio>
#include <cstdlib>

namespace maya::kernels {
namespace {

constexpr int RS_MAX_THREADS = 512;

__dpct_inline__ void router_sigmoid_kernel(
    const float *__restrict__ logits, const float *__restrict__ bias,
    int n_tokens, int n_expert, int k, float w_scale, int norm_w,
    int *__restrict__ ids, float *__restrict__ weights, uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    auto s_mem = (float *)dpct_local; // p (n_expert) then sel (n_expert)
    float* s_p = s_mem;
    float* s_sel = s_mem + n_expert;

    const int t = item_ct1.get_group(2);
    if (t >= n_tokens) return;
    const int tid = item_ct1.get_local_id(2);
    const int nt = item_ct1.get_local_range(2);
    const float* l = logits + (size_t) t * n_expert;
    // the bias is a PER-LAYER parameter (ffn_exp_probs_b, n_expert values) broadcast across tokens
    const float* b = bias;

    for (int e = tid; e < n_expert; e += nt) {
        const float x = l[e];
        const float p = 1.0f / (1.0f + sycl::native::exp(-x));
        s_p[e] = p;
        s_sel[e] = b ? p + b[e] : p;
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();

    // the selection, by rank over sel
    for (int e = tid; e < n_expert; e += nt) {
        const float v = s_sel[e];
        int rank = 0;
        for (int f = 0; f < n_expert; ++f) {
            const float u = s_sel[f];
            rank += u > v ? 1 : 0;
            rank += (f < e && u == v) ? 1 : 0;
        }
        if (rank < k) {
            ids[(size_t) t * k + rank] = e;
        }
    }
    /*
    DPCT1065: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();

    // the weights, from the UNBIASED p, in rank order, summed ascending on one thread
    if (tid == 0) {
        double sum = 0.0;
#pragma unroll
        for (int i = 0; i < k; ++i) sum += (double)s_p[ids[(size_t)t * k + i]];
        const float inv =
            (float)(norm_w ? 1.0 / sycl::fmax(sum, 6.103515625e-5) : 1.0);
#pragma unroll
        for (int i = 0; i < k; ++i) weights[(size_t)t * k + i] =
            (float)((double)s_p[ids[(size_t)t * k + i]] * inv * w_scale);
    }
}

}  // namespace

void router_sigmoid(const float* logits, const float* bias, int n_tokens, int n_expert, int k,
                    float w_scale, bool norm_w, int* ids, float* weights, void* stream) {
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if (k > 64) {
        std::fprintf(stderr, "router_sigmoid: k %d exceeds the kernel's 64\n", k);
        std::exit(1);
    }
    if (n_expert > RS_MAX_THREADS) {
        std::fprintf(stderr, "router_sigmoid: n_expert %d is past the kernel's %d\n", n_expert, RS_MAX_THREADS);
        std::exit(1);
    }
    int threads = (n_expert + 31) & ~31;   // at least one full warp, like router_top10
    /*
    DPCT1083: The size of local memory in the migrated code may be different
    from the original code. Check that the allocated memory size in the migrated
    code is correct.
    */
    const size_t smem = (size_t)2 * n_expert * sizeof(float);
    /*
    DPCT1049: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            ((sycl::queue *)(maya::gpuport::q_of(stream)))->get_device(),
            {sycl::aspect::fp64});

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class router_sigmoid_kernel_a47115>>(
                    sycl::nd_range<3>(sycl::range(1, 1, n_tokens) *
                                          sycl::range(1, 1, threads),
                                      sycl::range(1, 1, threads)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        router_sigmoid_kernel(
                            logits, bias, n_tokens, n_expert, k, w_scale,
                            norm_w ? 1 : 0, ids, weights,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
    }
}

}  // namespace maya::kernels
