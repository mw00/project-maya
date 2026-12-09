// Capture/direct repeated-step parity, dynamic tables, plans and request counts.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "../src/core/glm_layer_graphs.hpp"
#include "maya/kernels/glm_fast.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace gf = maya::kernels::glmf;
using maya::core::glmfast::LayerGraphs;

static void check(dpct::err0 e) {
}
static void require(bool ok, const std::string& msg) {
    if (!ok) { std::fprintf(stderr, "glm_layer_graph_test: %s\n", msg.c_str()); std::exit(1); }
}
template<class T> static T* alloc(size_t n) {
    T* p = nullptr;
    check(DPCT_CHECK_ERROR(p = (T *)sycl::malloc_device(
                               n * sizeof(T), dpct::get_in_order_queue())));
    check(DPCT_CHECK_ERROR(
        (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memset(p, 0, n * sizeof(T)).wait()));
    return p;
}
__dpct_inline__ void planned(const unsigned long long *table, const int *index,
                             unsigned *counter, int *output,
                             unsigned long long plan, int layer) {
    *output = *(const int*) table[*index] + (int) plan * 17 + layer * 23 + (int) *counter;
    ++*counter;
}

int main() {
    constexpr int H = 2, HD = 128, N = H * HD, S = H * HD * HD, Q = N / 32 * 36, STEPS = 96;
    dpct::queue_ptr stream = &dpct::get_in_order_queue();
    check(DPCT_CHECK_ERROR(stream =
                               dpct::get_current_device().create_queue(true)));
    float *q = alloc<float>(N), *k = alloc<float>(N), *v = alloc<float>(N), *g1 = alloc<float>(N);
    float *g2 = alloc<float>(N), *beta = alloc<float>(H), *norm = alloc<float>(HD);
    float *sa = alloc<float>(S), *sb = alloc<float>(S);
    unsigned char *oa = alloc<unsigned char>(Q), *ob = alloc<unsigned char>(Q);
    int *values = alloc<int>(2), *index = alloc<int>(1), *pa = alloc<int>(1), *pb = alloc<int>(1);
    unsigned *ca = alloc<unsigned>(1), *cb = alloc<unsigned>(1);
    auto* table = alloc<unsigned long long>(2);
    std::vector<float> h(N), a(S), b(S);
    std::vector<unsigned char> qa(Q), qb(Q);
    for (int i = 0; i < N; ++i) h[i] = 0.03f * std::cos((float) i);
    /*
    DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in
    the original code the source host memory is pageable memory. If the memory
    is not pageable, call wait() on event return by memcpy API to ensure
    synchronization behavior.
    */
    check(DPCT_CHECK_ERROR(
        (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(k, h.data(), N * 4)));
    std::fill(h.begin(), h.end(), -0.2f);
    /*
    DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in
    the original code the source host memory is pageable memory. If the memory
    is not pageable, call wait() on event return by memcpy API to ensure
    synchronization behavior.
    */
    check(DPCT_CHECK_ERROR(
        (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(g1, h.data(), N * 4)));
    std::fill(h.begin(), h.end(), 0.5f);
    /*
    DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in
    the original code the source host memory is pageable memory. If the memory
    is not pageable, call wait() on event return by memcpy API to ensure
    synchronization behavior.
    */
    check(DPCT_CHECK_ERROR(
        (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(g2, h.data(), N * 4)));
    std::fill(h.begin(), h.end(), 1.0f);
    /*
    DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in
    the original code the source host memory is pageable memory. If the memory
    is not pageable, call wait() on event return by memcpy API to ensure
    synchronization behavior.
    */
    check(DPCT_CHECK_ERROR(
        (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(norm, h.data(), HD * 4)));
    LayerGraphs graphs;
    uint64_t expected = 0;
    std::string err;
    for (int step = 0; step < STEPS; ++step) {
        const int layer = step % 2, selected = step % 2;
        const unsigned long long plan = (unsigned long long) ((step / 9) % 3);
        for (int i = 0; i < N; ++i) h[i] = 0.025f * std::sin((float) (i + step));
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        check(DPCT_CHECK_ERROR(stream->memcpy(q, h.data(), N * 4)));
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        check(DPCT_CHECK_ERROR(stream->memcpy(v, h.data(), N * 4)));
        int vals[2] = {step + 19, 137 - step};
        unsigned long long pointers[2] = {(unsigned long long) (values + (step % 2)),
                                         (unsigned long long) (values + (1 - step % 2))};
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        check(DPCT_CHECK_ERROR(stream->memcpy(values, vals, sizeof vals)));
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        check(DPCT_CHECK_ERROR(
            stream->memcpy(index, &selected, sizeof selected)));
        /*
        DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API.
        While the origin API might be synchronous, it depends on the type of
        operand memory, so you may need to call wait() on event return by memcpy
        API to ensure synchronization behavior.
        */
        check(
            DPCT_CHECK_ERROR(stream->memcpy(table, pointers, sizeof pointers)));
        gf::kda_rec(q, k, v, g1, beta, sa, g2, norm, 1e-5f, H, HD, oa, stream);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            stream->parallel_for<dpct_kernel_name<class planned_97e5fa>>(
                sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    planned(table, index, ca, pa, plan, layer);
                });
        }
        bool replayed = false;
        require(graphs.enqueue(layer, {plan, sb, nullptr}, stream, expected, 1, [&]() {
            gf::kda_rec(q, k, v, g1, beta, sb, g2, norm, 1e-5f, H, HD, ob, stream);
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                stream->parallel_for<dpct_kernel_name<class planned_5d0ad8>>(
                    sycl::nd_range<3>(sycl::range(1, 1, 1),
                                      sycl::range(1, 1, 1)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        planned(table, index, cb, pb, plan, layer);
                    });
            }
            ++expected;
            return true;
        }, replayed, err), err);
        check(DPCT_CHECK_ERROR(stream->wait()));
        check(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(a.data(), sa, S * 4).wait()));
        check(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(b.data(), sb, S * 4).wait()));
        check(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(qa.data(), oa, Q).wait()));
        check(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(qb.data(), ob, Q).wait()));
        int x = 0, y = 0;
        unsigned count = 0;
        check(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(&x, pa, sizeof x).wait()));
        check(DPCT_CHECK_ERROR(
            (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(&y, pb, sizeof y).wait()));
        check(DPCT_CHECK_ERROR((dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue())
                                   .memcpy(&count, cb, sizeof count)
                                   .wait()));
        require(a == b && qa == qb, "KDA state/quant bytes differ at step " + std::to_string(step));
        require(x == y, "dynamic table or captured plan differs");
        require(count == expected && expected == (uint64_t) step + 1, "replayed request count differs");
    }
    // (a graph per layer and key is kept: a changed plan captures another graph and invalidates none)
    require(graphs.replays > 0 && graphs.invalidations == 0 && graphs.captures < STEPS, "capture cache not exercised");
    const uint64_t before = expected;
    bool replayed = false;
    err.clear();
    require(!graphs.enqueue(99, {}, stream, expected, 1, [&]() {
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            stream->parallel_for<dpct_kernel_name<class planned_b2f6c2>>(
                sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    planned(table, index, cb, pb, 0, 99);
                });
        }
        return true;   // deliberately missing host request accounting
    }, replayed, err), "bad capture request accounting was accepted");
    require(expected == before, "failed capture changed expected requests");
    check(DPCT_CHECK_ERROR(stream->wait()));
    unsigned count = 0;
    check(DPCT_CHECK_ERROR(
        (dpct::get_current_device().queues_wait_and_throw(), dpct::get_in_order_queue()).memcpy(&count, cb, sizeof count).wait()));
    require(count == expected, "abandoned capture executed");
    std::printf("glm_layer_graph_test: PASS (%d repeated steps, %llu captures, %llu replays, %llu invalidations; dynamic tables/plans, request accounting, abandoned capture)\n",
                STEPS, (unsigned long long) graphs.captures, (unsigned long long) graphs.replays,
                (unsigned long long) graphs.invalidations);
    graphs.clear();
    for (void *p : {q, k, v, g1, g2, beta, norm, sa, sb})
        check(DPCT_CHECK_ERROR(sycl::free(p, dpct::get_in_order_queue())));
    for (void *p : {oa, ob})
        check(DPCT_CHECK_ERROR(sycl::free(p, dpct::get_in_order_queue())));
    for (void *p : {values, index, pa, pb})
        check(DPCT_CHECK_ERROR(sycl::free(p, dpct::get_in_order_queue())));
    check(DPCT_CHECK_ERROR(sycl::free(ca, dpct::get_in_order_queue())));
        check(DPCT_CHECK_ERROR(sycl::free(cb, dpct::get_in_order_queue())));
        check(DPCT_CHECK_ERROR(sycl::free(table, dpct::get_in_order_queue())));
    check(DPCT_CHECK_ERROR(dpct::get_current_device().destroy_queue(stream)));
    return 0;
}
