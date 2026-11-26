// src/kernels/cuda/glm_dsa.cu - the glm5-next DSA indexer and absorbed-MLA attention.
// See glm_dsa.hpp for the math and layouts.
//
// Four kernels:
//
//   pool      one thread per (key-dim element, pool): kpool exponentials, then the weighted sum.
//             The softmax is PER KEY-DIM ELEMENT - the quirk the parity harness pins.
//   score     one thread per (query, pool): a relu'd dot per indexer head, weighted and summed.
//   select    one thread per query: the router rank formula (stable descending, ties by lower
//             index) over the VISIBLE pools, then cell expansion and the tail append, padded -1.
//             O(n_vis^2) comparisons per query; decode's n_vis is small, and prefill's is the one
//             place a radix top-k would pay - later, behind the same parity.
//   attention one block per (query, head): scores over the valid cells (shared), softmax on one
//             thread, ctx in shared (kv_lora floats), then the v-absorbed output.  Padding cells
//             are EXCLUDED from the softmax and from the ctx gather, which is numerically the
//             graph's -inf additive mask (they would contribute exp(-inf) = 0).
//
// All arithmetic f32 with precise expf (the glm_ffn accuracy contract: __expf's argument-scaled ulp
// error is visible from |x| ~ 10); the parity harness holds the kernels to ref/glm.py's f64 at f32
// tolerance.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/kernels/glm_dsa.hpp"

#include <cstdio>
#include <cstdlib>

namespace maya::kernels {
namespace {

constexpr int DS_THREADS = 256;
constexpr int DS_MAX_KPOOL = 16;

__dpct_inline__ void glm_dsa_pool_kernel(const float *__restrict__ ik,
                                         const float *__restrict__ ig,
                                         const float *__restrict__ ape,
                                         int key_dim, int kpool, int n_pools,
                                         float *__restrict__ pooled) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    const int total = key_dim * n_pools;
    if (idx >= total) return;
    const int p = idx / key_dim;
    const int e = idx % key_dim;

    // per-key-dim softmax over the pool's members: logits_m = ig[e, member_m] + ape[e, m]
    float logits[DS_MAX_KPOOL];
    float mx = -INFINITY;
#pragma unroll
    for (int m = 0; m < kpool; ++m) {
        logits[m] = ig[(size_t) e + key_dim * (p * kpool + m)] + ape[(size_t) e + key_dim * m];
        mx = sycl::fmax(mx, logits[m]);
    }
    float denom = 0.0f;
#pragma unroll
    for (int m = 0; m < kpool; ++m) {
        logits[m] = sycl::native::exp(logits[m] - mx);
        denom += logits[m];
    }
    float acc = 0.0f;
#pragma unroll
    for (int m = 0; m < kpool; ++m) acc +=
        (logits[m] / denom) * ik[(size_t)e + key_dim * (p * kpool + m)];
    pooled[(size_t) e + key_dim * p] = acc;
}

__dpct_inline__ void glm_dsa_score_kernel(const float *__restrict__ iq,
                                          const float *__restrict__ pooled,
                                          const float *__restrict__ weights,
                                          int key_dim, int idx_heads,
                                          int n_tokens, int n_pools,
                                          float *__restrict__ score) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    const int total = n_tokens * n_pools;
    if (idx >= total) return;
    const int p = idx % n_pools;
    const int t = idx / n_pools;

    float acc = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < key_dim; ++e)
            dot += iq[(size_t) e + key_dim * h + (size_t) key_dim * idx_heads * t] * pooled[(size_t) e + key_dim * p];
        acc += sycl::fmax(dot, 0.0f) * weights[(size_t)h + idx_heads * t];
    }
    score[(size_t) p + (size_t) n_pools * t] = acc;
}

__dpct_inline__ void
glm_dsa_select_kernel(const float *__restrict__ score, int n_pools, int kpool,
                      int top_pools, int select_tail, int T, int n_sel,
                      const int *__restrict__ pos, int *__restrict__ cells) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (t >= T) return;
    // pos[t] is the query's GLOBAL position: a T=1 streaming call passes its cache slot, a
    // batched call passes the identity.  Visibility follows the global position either way.
    const int n_vis = (pos[t] + 1) / kpool;   // pools whose last member is <= pos[t]
    int* row = cells + (size_t) n_sel * t;
#pragma unroll
    for (int s = 0; s < n_sel; ++s) row[s] = -1;

    for (int p = 0; p < n_vis; ++p) {
        const float v = score[(size_t) p + (size_t) n_pools * t];
        int rank = 0;
        for (int q = 0; q < n_vis; ++q) {
            const float u = score[(size_t) q + (size_t) n_pools * t];
            rank += u > v ? 1 : 0;
            rank += (q < p && u == v) ? 1 : 0;
        }
        if (rank < top_pools)
#pragma unroll
            for (int m = 0; m < kpool; ++m)
                row[rank * kpool + m] = p * kpool + m;
    }
    if (select_tail) {
        for (int m = 0; m < kpool - 1; ++m) {
            const int cell = n_vis * kpool + m;
            if (cell <= pos[t]) row[top_pools * kpool + m] = cell;
        }
    }
}

/*
DPCT1110: The total declared local variable size in device function
glm_mla_attention_kernel exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void glm_mla_attention_kernel(
    const float *__restrict__ q_abs, const float *__restrict__ latents,
    const int *__restrict__ cells, const float *__restrict__ wv_b, int kv_lora,
    int n_head, int v_head, int qk_nope, int n_sel, float *__restrict__ out,
    uint8_t *dpct_local) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int block = item_ct1.get_group(2);
    const int h = block % n_head;
    const int t = block / n_head;
    const int tid = item_ct1.get_local_id(2);
    const int nt = item_ct1.get_local_range(2);
    const int* row = cells + (size_t) n_sel * t;
    const float scale = sycl::rsqrt((float)qk_nope);

    auto smem = (float *)dpct_local; // probs (n_sel) then ctx (kv_lora)
    float* s_prob = smem;
    float* s_ctx = smem + n_sel;

    // scores over the valid cells: s_s = (q_abs_h . latent_s) * scale
    for (int s = tid; s < n_sel; s += nt) {
        const int cell = row[s];
        if (cell < 0) {
            s_prob[s] = -INFINITY;
            continue;
        }
        const float* lat = latents + (size_t) kv_lora * cell;
        const float* qa = q_abs + (size_t) kv_lora * h + (size_t) kv_lora * n_head * t;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < kv_lora; ++e) dot += qa[e] * lat[e];
        s_prob[s] = dot * scale;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);

    // softmax over the VALID cells, on one thread (n_sel <= ~520 values)
    if (tid == 0) {
        float mx = -INFINITY;
#pragma unroll
        for (int s = 0; s < n_sel; ++s) mx = sycl::fmax(mx, s_prob[s]);
        float denom = 0.0f;
        for (int s = 0; s < n_sel; ++s) {
            const float e = (s_prob[s] == -INFINITY)
                                ? 0.0f
                                : sycl::native::exp(s_prob[s] - mx);
            s_prob[s] = e;
            denom += e;
        }
        const float inv = 1.0f / denom;
#pragma unroll
        for (int s = 0; s < n_sel; ++s) s_prob[s] *= inv;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);

    // ctx[e] = sum_s prob_s * latent_s, over the VALID cells only
    for (int e = tid; e < kv_lora; e += nt) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < n_sel; ++s)
            if (row[s] >= 0) acc += s_prob[s] * latents[(size_t) e + (size_t) kv_lora * row[s]];
        s_ctx[e] = acc;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);

    // out[v, h, t] = sum_c wv_b[c, v, h] * ctx[c]
    for (int v = tid; v < v_head; v += nt) {
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < kv_lora; ++c)
            acc += wv_b[(size_t) c + (size_t) kv_lora * v + (size_t) kv_lora * v_head * h] * s_ctx[c];
        out[(size_t) v + v_head * h + (size_t) v_head * n_head * t] = acc;
    }
}

}  // namespace

void glm_dsa_pool(const float* ik, const float* ig, const float* ape, int key_dim, int kpool, int n_pools,
                  float* pooled, void* stream) {
    if (key_dim <= 0 || kpool <= 0 || n_pools <= 0) return;
    if (kpool > DS_MAX_KPOOL) {
        std::fprintf(stderr, "glm_dsa_pool: kpool %d exceeds the kernel's %d\n", kpool, DS_MAX_KPOOL);
        std::exit(1);
    }
    const int total = key_dim * n_pools;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<dpct_kernel_name<class glm_dsa_pool_kernel_c8ed98>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (total + DS_THREADS - 1) / DS_THREADS) *
                        sycl::range(1, 1, DS_THREADS),
                    sycl::range(1, 1, DS_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    glm_dsa_pool_kernel(ik, ig, ape, key_dim, kpool, n_pools,
                                        pooled);
                });
    }
}

void glm_dsa_score(const float* iq, const float* pooled, const float* weights, int key_dim, int idx_heads,
                   int n_tokens, int n_pools, float* score, void* stream) {
    if (key_dim <= 0 || idx_heads <= 0 || n_tokens <= 0 || n_pools <= 0) return;
    const int total = n_tokens * n_pools;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<dpct_kernel_name<class glm_dsa_score_kernel_d3b70e>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (total + DS_THREADS - 1) / DS_THREADS) *
                        sycl::range(1, 1, DS_THREADS),
                    sycl::range(1, 1, DS_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    glm_dsa_score_kernel(iq, pooled, weights, key_dim,
                                         idx_heads, n_tokens, n_pools, score);
                });
    }
}

void glm_dsa_select(const float* score, int n_pools, int kpool, int top_pools, int select_tail, int T,
                    int n_sel, const int* pos, int* cells, void* stream) {
    // top_pools == 0 is LEGITIMATE at the sequence's start (no pool completed yet): with
    // select_tail the current token is still visible through the tail cells, so the kernel
    // must run and write them - returning here would leave the previous call's cells stale
    // and the attention reading zeroed latents (the bug that made position 0 diverge).
    if (n_pools < 0 || kpool <= 0 || top_pools < 0 || T <= 0) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<
                dpct_kernel_name<class glm_dsa_select_kernel_30a8bc>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (T + DS_THREADS - 1) / DS_THREADS) *
                        sycl::range(1, 1, DS_THREADS),
                    sycl::range(1, 1, DS_THREADS)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    glm_dsa_select_kernel(score, n_pools, kpool, top_pools,
                                          select_tail, T, n_sel, pos, cells);
                });
    }
}

void glm_mla_attention(const float* q_abs, const float* latents, const int* cells, const float* wv_b,
                       int kv_lora, int n_head, int v_head, int qk_nope, int T, int n_sel, float* out,
                       void* stream) {
    if (kv_lora <= 0 || n_head <= 0 || v_head <= 0 || T <= 0 || n_sel <= 0) return;
    /*
    DPCT1083: The size of local memory in the migrated code may be different
    from the original code. Check that the allocated memory size in the migrated
    code is correct.
    */
    const size_t smem = ((size_t)n_sel + kv_lora) * sizeof(float);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                    sycl::range(smem), cgh);

                cgh.parallel_for<
                    dpct_kernel_name<class glm_mla_attention_kernel_92eaa6>>(
                    sycl::nd_range<3>(sycl::range(1, 1, T * n_head) *
                                          sycl::range(1, 1, DS_THREADS),
                                      sycl::range(1, 1, DS_THREADS)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        glm_mla_attention_kernel(
                            q_abs, latents, cells, wv_b, kv_lora, n_head,
                            v_head, qk_nope, n_sel, out,
                            dpct_local_acc_ct1
                                .get_multi_ptr<sycl::access::decorated::no>()
                                .get());
                    });
            });
    }
}

}  // namespace maya::kernels
