// Project Maya - qwen4moe
//
// SYCL toolchain probe: three small kernels that use what the engine's SYCL kernels need - sub-group shuffles and
// reductions, local memory, work-group barriers and group algorithms, sycl::half and bfloat16 - each checked against
// the same computation on the host.
//   rowdot  : y = W x with FP16 rows and BF16 activations (GGUF bit layout), one work-group per row, with the
//             sub-group width pinned to each width the device offers of 16, 32 and 64 (the kernel must then run at
//             that width), and left to the compiler
//   router  : softmax over the experts, top-k, renormalise (sum clamped to >= 2^-14), one work-group per token
//   convert : float -> bfloat16 / half on the device, bit-compared with host round-to-nearest-even
// INFO lines are not checks: whether FP32 denormals survive on the host and in a kernel (FTZ/DAZ), and what was
// skipped. Exit status 0 when every check passes, 1 when one fails, 2 on a SYCL error. It runs on the device the
// runtime picks (ONEAPI_DEVICE_SELECTOR=opencl:cpu or level_zero:gpu for DPC++, ACPP_VISIBILITY_MASK=omp or ocl for
// AdaptiveCpp).
//
// tools/qwen4/sycl_toolchain.sh builds and runs it on the CPU. On a machine with an Intel GPU, with the float flags
// SYCL_TOOLCHAIN.md proposes for the engine:
//   Linux    icpx -fsycl -O2 -fno-fast-math -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
//                 tools/qwen4/sycl_probe.cpp -o sycl_probe
//   Windows  icx -fsycl /O2 /EHsc /fp:precise /Qfma- -Wno-overriding-option -foffload-fp32-prec-div
//                -foffload-fp32-prec-sqrt tools\qwen4\sycl_probe.cpp      (in the oneAPI command prompt)
// then run it with ONEAPI_DEVICE_SELECTOR=level_zero:gpu.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#if defined(__ACPP__) || defined(__HIPSYCL__) || defined(__ADAPTIVECPP__)
#    define Q4P_IMPL "AdaptiveCpp"
#    define Q4P_PINS_SG 0
#    define Q4P_REQD_SG(n)  // AdaptiveCpp 25.10 ignores the attribute (the host backend's sub-group is 1 wide)
#else
#    define Q4P_IMPL "DPC++"
#    define Q4P_PINS_SG 1
#    define Q4P_REQD_SG(n) [[sycl::reqd_sub_group_size(n)]]
#endif

namespace {

// BF16 as GGUF stores it: the top half of an IEEE float. Decoding is exact.
inline float bf16_bits_to_f32(uint16_t h) {
    return sycl::bit_cast<float>(uint32_t(h) << 16);
}

// float -> BF16 bits, round to nearest even (NaN kept quiet). Same code on host and device.
inline uint16_t f32_to_bf16_bits(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return uint16_t((u >> 16) | 0x40u);
    }
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Sum over the sub-group with an explicit xor butterfly. Every lane ends with the same bits.
inline float sg_sum_butterfly(const sycl::sub_group & sg, float v) {
    for (int m = int(sg.get_local_linear_range()) / 2; m > 0; m >>= 1) {
        v += sycl::permute_group_by_xor(sg, v, m);
    }
    return v;
}

template <int SG> class k_rowdot;
class k_router;
class k_convert;
class k_denormal;

constexpr int ROWDOT_WG = 128;

// y[r] = sum_k W[r][k] * x[k]; y2 is the same sum through reduce_over_group over the whole work-group.
// stat[0] counts lanes whose butterfly result differs from lane 0's (select_from_group) or from the built-in
// sub-group sum beyond rounding; stat[1] receives the sub-group width the kernel ran with.
struct rowdot_args {
    const sycl::half * w;
    const uint16_t *   x;
    float *            y;
    float *            y2;
    int *              stat;
    int                cols;
};

inline void rowdot_body(const sycl::nd_item<1> & it, const sycl::local_accessor<float, 1> & part,
                        const rowdot_args & a) {
    const int             row  = int(it.get_group(0));
    const int             lid  = int(it.get_local_id(0));
    const sycl::sub_group sg   = it.get_sub_group();
    const int             sgw  = int(sg.get_local_linear_range());
    const int             sgi  = int(sg.get_group_linear_id());
    const int             nsg  = int(sg.get_group_linear_range());
    const int             lane = int(sg.get_local_linear_id());

    const sycl::half * wr  = a.w + size_t(row) * size_t(a.cols);
    float              acc = 0.0f;
    for (int k = lid; k < a.cols; k += ROWDOT_WG) {
        acc += float(wr[k]) * bf16_bits_to_f32(a.x[k]);
    }

    const float v  = sg_sum_butterfly(sg, acc);
    const float v0 = sycl::select_from_group(sg, v, 0);
    const float vb = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
    if (v != v0 || sycl::fabs(v - vb) > 1e-4f * (sycl::fabs(vb) + 1.0f)) {
        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(a.stat[0]) += 1;
    }
    if (row == 0 && lid == 0) {
        a.stat[1] = sgw;
    }
    if (lane == 0) {
        part[sgi] = v;
    }
    sycl::group_barrier(it.get_group());
    if (sgi == 0) {
        float t = 0.0f;
        for (int i = lane; i < nsg; i += sgw) {
            t += part[i];
        }
        // a shift-down tree, then broadcast lane 0's total
        for (int d = 1; d < sgw; d <<= 1) {
            const float o = sycl::shift_group_left(sg, t, d);
            t += (lane + d < sgw) ? o : 0.0f;
        }
        t = sycl::group_broadcast(sg, t, 0);
        if (lane == 0) {
            a.y[row] = t;
        }
    }
    const float all = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
    if (lid == 0) {
        a.y2[row] = all;
    }
}

// SG > 0: the kernel requires that sub-group width; SG == 0: the implementation picks it.
template <int SG> void rowdot(sycl::queue & q, const rowdot_args & a, int rows) {
    q.submit([&](sycl::handler & h) {
         sycl::local_accessor<float, 1> part(sycl::range<1>(ROWDOT_WG), h);  // one slot per sub-group (any width)
         const sycl::nd_range<1> nr(sycl::range<1>(size_t(rows) * ROWDOT_WG), sycl::range<1>(ROWDOT_WG));
         if constexpr (SG > 0) {
             h.parallel_for<k_rowdot<SG>>(nr, [=](sycl::nd_item<1> it) Q4P_REQD_SG(SG) { rowdot_body(it, part, a); });
         } else {
             h.parallel_for<k_rowdot<SG>>(nr, [=](sycl::nd_item<1> it) { rowdot_body(it, part, a); });
         }
     }).wait_and_throw();
}

constexpr int ROUTER_WG   = 64;
constexpr int ROUTER_KMAX = 16;

void router(sycl::queue & q, const float * logits, int * idx, float * wts, int n_tok, int n_exp, int k) {
    q.submit([&](sycl::handler & h) {
         sycl::local_accessor<float, 1> p(sycl::range<1>(size_t(n_exp)), h);
         h.parallel_for<k_router>(
             sycl::nd_range<1>(sycl::range<1>(size_t(n_tok) * ROUTER_WG), sycl::range<1>(ROUTER_WG)),
             [=](sycl::nd_item<1> it) {
                 const auto    grp = it.get_group();
                 const int     t   = int(it.get_group(0));
                 const int     lid = int(it.get_local_id(0));
                 const float * l   = logits + size_t(t) * size_t(n_exp);

                 float mx = -INFINITY;
                 for (int e = lid; e < n_exp; e += ROUTER_WG) {
                     mx = sycl::fmax(mx, l[e]);
                 }
                 mx      = sycl::reduce_over_group(grp, mx, sycl::maximum<float>());
                 float s = 0.0f;
                 for (int e = lid; e < n_exp; e += ROUTER_WG) {
                     const float v = sycl::exp(l[e] - mx);
                     p[e]          = v;
                     s += v;
                 }
                 s               = sycl::reduce_over_group(grp, s, sycl::plus<float>());
                 const float inv = 1.0f / s;
                 for (int e = lid; e < n_exp; e += ROUTER_WG) {
                     p[e] *= inv;
                 }
                 sycl::group_barrier(grp);

                 // k rounds of a group-wide argmax; the key orders by probability, then by the lower index
                 float wv[ROUTER_KMAX];
                 int   wi[ROUTER_KMAX];
                 float wsum = 0.0f;
                 for (int j = 0; j < k; ++j) {
                     uint64_t best = 0;
                     for (int e = lid; e < n_exp; e += ROUTER_WG) {
                         const float v = p[e];
                         if (v >= 0.0f) {
                             const uint64_t key = (uint64_t(sycl::bit_cast<uint32_t>(v)) << 32) |
                                                  uint64_t(0xffffffffu - uint32_t(e));
                             best = key > best ? key : best;
                         }
                     }
                     best        = sycl::reduce_over_group(grp, best, sycl::maximum<uint64_t>());
                     const int e = int(0xffffffffu - uint32_t(best & 0xffffffffu));
                     wv[j]       = sycl::bit_cast<float>(uint32_t(best >> 32));
                     wi[j]       = e;
                     wsum += wv[j];
                     if (e % ROUTER_WG == lid) {
                         p[e] = -1.0f;  // only its owner reads p[e], so no barrier is needed
                     }
                 }
                 if (lid == 0) {
                     const float d = 1.0f / sycl::fmax(wsum, 6.103515625e-5f);
                     for (int j = 0; j < k; ++j) {
                         idx[t * k + j] = wi[j];
                         wts[t * k + j] = wv[j] * d;
                     }
                 }
             });
     }).wait_and_throw();
}

void convert(sycl::queue & q, const float * in, uint16_t * bf_manual, uint16_t * bf_ext, uint16_t * hf, int n) {
    q.parallel_for<k_convert>(sycl::range<1>(size_t(n)), [=](sycl::id<1> i) {
         const float f = in[i];
         bf_manual[i]  = f32_to_bf16_bits(f);
#if defined(SYCL_EXT_ONEAPI_BFLOAT16)
         bf_ext[i] = sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(f));
#else
         bf_ext[i] = f32_to_bf16_bits(f);
#endif
         hf[i] = sycl::bit_cast<uint16_t>(sycl::half(f));
     }).wait_and_throw();
}

int g_fail = 0;

void check(bool ok, const char * what, const char * detail) {
    std::printf("%s %-34s %s\n", ok ? "PASS" : "FAIL", what, detail);
    if (!ok) {
        ++g_fail;
    }
}

template <int SG> void test_rowdot(sycl::queue & q, std::mt19937 & rng) {
    const int                             rows = 64, cols = 4096 + 37;
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<sycl::half>               w(size_t(rows) * cols);
    std::vector<uint16_t>                 x(cols);
    for (auto & v : w) {
        v = sycl::half(u(rng));
    }
    for (auto & v : x) {
        v = f32_to_bf16_bits(u(rng));
    }
    sycl::half * dw  = sycl::malloc_device<sycl::half>(w.size(), q);
    uint16_t *   dx  = sycl::malloc_device<uint16_t>(x.size(), q);
    float *      dy  = sycl::malloc_device<float>(size_t(rows) * 2, q);
    int *        stat = sycl::malloc_shared<int>(2, q);
    stat[0] = stat[1] = 0;
    q.memcpy(dw, w.data(), w.size() * sizeof(sycl::half)).wait();
    q.memcpy(dx, x.data(), x.size() * sizeof(uint16_t)).wait();
    rowdot<SG>(q, rowdot_args{ dw, dx, dy, dy + rows, stat, cols }, rows);
    std::vector<float> y(size_t(rows) * 2);
    q.memcpy(y.data(), dy, y.size() * sizeof(float)).wait();

    double max_rel = 0.0;
    for (int r = 0; r < rows; ++r) {
        double ref = 0.0, mag = 0.0;
        for (int k = 0; k < cols; ++k) {
            const double t = double(float(w[size_t(r) * cols + k])) * double(bf16_bits_to_f32(x[k]));
            ref += t;
            mag += std::fabs(t);
        }
        for (int j = 0; j < 2; ++j) {
            max_rel = std::max(max_rel, std::fabs(double(y[size_t(j) * rows + r]) - ref) / mag);
        }
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "rows=%d cols=%d max|err|/sum|terms|=%.2e lane-mismatch=%d ran with sg=%d", rows,
                  cols, max_rel, stat[0], stat[1]);
    char name[48];
    if (SG > 0) {
        std::snprintf(name, sizeof name, "rowdot fp16*bf16, sub-group %d", SG);
    } else {
        std::snprintf(name, sizeof name, "rowdot fp16*bf16, sub-group any");
    }
    // a pinned kernel must run at exactly its width
    check(max_rel < 2e-6 && stat[0] == 0 && (SG == 0 || stat[1] == SG), name, buf);
    sycl::free(dw, q);
    sycl::free(dx, q);
    sycl::free(dy, q);
    sycl::free(stat, q);
}

void test_router(sycl::queue & q, std::mt19937 & rng) {
    const int        n_tok = 33, n_exp = 256, k = 8;
    std::vector<int> perm(n_exp);
    std::vector<float> lg(size_t(n_tok) * n_exp);
    for (int t = 0; t < n_tok; ++t) {
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int e = 0; e < n_exp; ++e) {
            lg[size_t(t) * n_exp + e] = 0.02f * float(perm[e]) - 2.0f;  // distinct: neighbours 2% apart
        }
    }
    float * dl = sycl::malloc_device<float>(lg.size(), q);
    int *   di = sycl::malloc_device<int>(size_t(n_tok) * k, q);
    float * dw = sycl::malloc_device<float>(size_t(n_tok) * k, q);
    q.memcpy(dl, lg.data(), lg.size() * sizeof(float)).wait();
    router(q, dl, di, dw, n_tok, n_exp, k);
    std::vector<int>   gi(size_t(n_tok) * k);
    std::vector<float> gw(size_t(n_tok) * k);
    q.memcpy(gi.data(), di, gi.size() * sizeof(int)).wait();
    q.memcpy(gw.data(), dw, gw.size() * sizeof(float)).wait();

    int    idx_bad = 0;
    double max_err = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        const float *       l = &lg[size_t(t) * n_exp];
        std::vector<double> p(n_exp);
        const double        mx = *std::max_element(l, l + n_exp);
        double              s  = 0.0;
        for (int e = 0; e < n_exp; ++e) {
            p[e] = std::exp(double(l[e]) - mx);
            s += p[e];
        }
        std::vector<int> order(n_exp);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
        double ws = 0.0;
        for (int j = 0; j < k; ++j) {
            ws += p[order[j]] / s;
        }
        for (int j = 0; j < k; ++j) {
            idx_bad += gi[size_t(t) * k + j] != order[j];
            max_err = std::max(max_err, std::fabs(double(gw[size_t(t) * k + j]) - p[order[j]] / s / ws));
        }
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "tokens=%d experts=%d k=%d index-mismatch=%d max|w-ref|=%.2e", n_tok, n_exp, k,
                  idx_bad, max_err);
    check(idx_bad == 0 && max_err < 1e-6, "router softmax+top-k (group algos)", buf);
    sycl::free(dl, q);
    sycl::free(di, q);
    sycl::free(dw, q);
}

void test_convert(sycl::queue & q, std::mt19937 & rng) {
    std::vector<float> in = { 0.0f, -0.0f, 1.0f, -1.5f, 65504.0f, 65520.0f, 1e-8f, 5.9604645e-8f, 3.0e38f, -3.4e38f,
                              1.00390625f, 1.01171875f, 1.0f + 1.0f / 2048.0f, 1.0f + 3.0f / 2048.0f };
    std::uniform_real_distribution<float> u(-1000.0f, 1000.0f);
    while (in.size() < 4096) {
        in.push_back(u(rng));
    }
    const int  n  = int(in.size());
    float *    di = sycl::malloc_device<float>(n, q);
    uint16_t * db = sycl::malloc_device<uint16_t>(size_t(n) * 3, q);
    q.memcpy(di, in.data(), n * sizeof(float)).wait();
    convert(q, di, db, db + n, db + 2 * size_t(n), n);
    std::vector<uint16_t> out(size_t(n) * 3);
    q.memcpy(out.data(), db, out.size() * sizeof(uint16_t)).wait();
    int bad_bm = 0, bad_be = 0, bad_h = 0;
    for (int i = 0; i < n; ++i) {
        const uint16_t rb = f32_to_bf16_bits(in[i]);
        const uint16_t rh = sycl::bit_cast<uint16_t>(sycl::half(in[i]));
        bad_bm += out[i] != rb;
        bad_be += out[size_t(n) + i] != rb;
        bad_h += out[2 * size_t(n) + i] != rh;
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "n=%d bf16(manual) bad=%d bf16(%s) bad=%d half bad=%d", n, bad_bm,
#if defined(SYCL_EXT_ONEAPI_BFLOAT16)
                  "ext::oneapi::bfloat16",
#else
                  "manual again",
#endif
                  bad_be, bad_h);
    check(bad_bm == 0 && bad_be == 0 && bad_h == 0, "convert float->bf16/half (RNE)", buf);
    sycl::free(di, q);
    sycl::free(db, q);
}

// Not a check: does FLT_MIN * 0.5 (a denormal) survive on the host and in a kernel? icpx's default -fp-model=fast
// sets FTZ/DAZ for the whole process when main() is compiled with it, and makes kernels flush; GPUs may flush anyway.
void report_denormals(sycl::queue & q) {
    float * d = sycl::malloc_shared<float>(3, q);
    d[0]      = std::numeric_limits<float>::min();
    d[1]      = 0.5f;
    d[2]      = -1.0f;
    q.single_task<k_denormal>([=]() { d[2] = d[0] * d[1]; }).wait_and_throw();
    volatile float a = std::numeric_limits<float>::min();
    volatile float b = 0.5f;
    const float    h = a * b;
    std::printf("INFO %-34s host %s, kernel %s (FLT_MIN*0.5 = %g in the kernel)\n", "fp32 denormals",
                h != 0.0f ? "kept" : "flushed", d[2] != 0.0f ? "kept" : "flushed", double(d[2]));
    sycl::free(d, q);
}

}  // namespace

int main() {
    try {
        sycl::queue        q{ sycl::default_selector_v };
        const sycl::device d = q.get_device();
        std::printf("implementation : %s\n", Q4P_IMPL);
        std::printf("device         : %s\n", d.get_info<sycl::info::device::name>().c_str());
        std::printf("platform       : %s\n", d.get_platform().get_info<sycl::info::platform::name>().c_str());
        std::printf("driver         : %s\n", d.get_info<sycl::info::device::driver_version>().c_str());
        std::printf("compute units  : %u, local mem %llu bytes, max work-group %zu\n",
                    d.get_info<sycl::info::device::max_compute_units>(),
                    (unsigned long long) d.get_info<sycl::info::device::local_mem_size>(),
                    d.get_info<sycl::info::device::max_work_group_size>());
        std::printf("sub-group sizes:");
        for (size_t s : d.get_info<sycl::info::device::sub_group_sizes>()) {
            std::printf(" %zu", s);
        }
        std::printf("\naspects        : fp16=%d fp64=%d usm_device=%d\n", int(d.has(sycl::aspect::fp16)),
                    int(d.has(sycl::aspect::fp64)), int(d.has(sycl::aspect::usm_device_allocations)));

        std::mt19937 rng(1234);
        const auto   sgs = d.get_info<sycl::info::device::sub_group_sizes>();
        const auto   has = [&](size_t w) { return std::find(sgs.begin(), sgs.end(), w) != sgs.end(); };
#if Q4P_PINS_SG
        // 16 and 32: Intel GPUs (and NVIDIA / RDNA wave32 widths); 64: AMD wave64 - the CPU device offers all three
        if (has(16)) {
            test_rowdot<16>(q, rng);
        }
        if (has(32)) {
            test_rowdot<32>(q, rng);
        }
        if (has(64)) {
            test_rowdot<64>(q, rng);
        }
#else
        (void) has;
        std::printf("INFO %-34s %s\n", "pinned sub-group widths", "skipped: AdaptiveCpp ignores reqd_sub_group_size");
#endif
        test_rowdot<0>(q, rng);
        test_router(q, rng);
        test_convert(q, rng);
        report_denormals(q);
    } catch (const sycl::exception & e) {
        std::printf("FAIL sycl::exception: %s\n", e.what());
        return 2;
    }
    std::printf("%s: %d check(s) failed\n", g_fail ? "FAILED" : "OK", g_fail);
    return g_fail ? 1 : 0;
}
