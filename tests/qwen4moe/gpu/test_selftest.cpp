// Project Maya - qwen4moe
//
// test_selftest.cpp - the self-test kernels of the portability layer (gpu/q4k_selftest.h; package G0 of
// docs/qwen4moe/GPU_DESIGN.md, sections 1.3 and 8) through their real entry points and launchers (q4g_selftest.cu,
// SYCL: sycl/q4s_selftest.cpp), against a scalar model on the host:
//   selftest_nt      NT = 64, 128, 256 and 512 on three work-groups, the plain and the struct form of the launcher:
//                    every output but info[0] (the sub-group width) and tf[3] (the math library) is B against the
//                    model, which does not depend on the width, so the five runs (emulation 16/32/64, SYCL 16/32)
//                    give the same bits; tf[3] is B in the emulation (the host's library) and within 2^-20 of the sum
//                    of its terms' magnitudes elsewhere; info[0] is the device's width
//   selftest_checks  the context check of the four kernels passes; a check of the 512-thread kernel for 1024 threads
//                    (SYCL: for more items than the device runs) is refused with the kernel's name; launches of 1024
//                    threads and of no work-group are refused
// The model computes the sub-group machinery on its own (q4c_sum16 and q4c_block_sum16 of q4_canon.h for the
// canonical sums, plain loops for maxima, shuffles, group-local memory, atomics and int8 dots, q4::fp32_to_fp16 and
// friends for the conversions); the element functions of tf[3] are q4_gpu.h's own, called on the host.
//
// One source for every backend: built as the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W),
// and included by tests/qwen4moe/sycl/test_selftest_sycl.cpp for SYCL. Arguments: case-name filters, -v.

#include "gpu/q4a_selftest.h"
#include "gpu/q4k_selftest.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    include "../../../src/qwen4moe/sycl/q4s_selftest.cpp"
#elif defined(Q4_TEST_METAL)  // tests/qwen4moe/metal/test_selftest_metal.cpp: the Metal launcher (q4t_metal.h)
#    include "metal/q4t_metal.h"
#else
#    include "../../../src/qwen4moe/gpu/q4g_selftest.cu"
#endif

#include "q4_canon.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int n_groups = 3;

// ----------------------------------------------------------------------------------------------------------------
// the scalar model

struct outputs {
    std::vector<float> tf, gf;
    std::vector<int>   ti, gi;
    int                info = 0;
};

uint32_t u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// c + the four products of the signed bytes of a and b (wrapping like the hardware)
int dp4a_model(int a, int b, int c) {
    uint32_t s = (uint32_t) c;
    for (int j = 0; j < 4; ++j) {
        const int8_t aj = (int8_t) (uint8_t) ((uint32_t) a >> (8 * j));
        const int8_t bj = (int8_t) (uint8_t) ((uint32_t) b >> (8 * j));
        s += (uint32_t) ((int) aj * (int) bj);
    }
    return (int) s;
}

int segments_model(int k) {
    int n = 0;
    for (int i = 0; i < 4; ++i) {
        const int ki = k >> i;
        const int w  = 16 * q4c_seg_len(ki);
        n += (ki + w - 1) / w;
    }
    return n;
}

float tf3_terms(float v, double * abs_sum) {
    const float a     = q4_fabsf(v);
    const float t[10] = { q4_sigmoid(v), q4_silu(v),       q4_softplus(v), q4_sqrtf(a), q4_logf(a + 1.0f),
                          q4_log1pf(a),  q4_expf(-a),      q4_fma(v, v, -a), q4_rintf(v * 4.0f), v };
    if (abs_sum) {
        *abs_sum = 0.0;
        for (int k = 0; k < 10; ++k) {
            *abs_sum += std::fabs((double) t[k]);
        }
    }
    return ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])) + (t[8] + t[9]);
}

outputs model(int nt, const std::vector<float> & x, std::vector<double> * tf3_abs) {
    outputs o;
    o.tf.assign((size_t) n_groups * nt * Q4K_ST_TF, 0.0f);
    o.ti.assign((size_t) n_groups * nt * Q4K_ST_TI, 0);
    o.gf.assign((size_t) n_groups * Q4K_ST_GF, 0.0f);
    o.gi.assign((size_t) n_groups * Q4K_ST_GI, 0);
    tf3_abs->assign((size_t) n_groups * nt, 0.0);
    for (int g = 0; g < n_groups; ++g) {
        const float * xg = x.data() + (size_t) g * nt;
        for (int t = 0; t < nt; ++t) {
            const size_t i  = (size_t) g * nt + t;
            const float  v  = xg[t];
            const float * s = xg + (t & ~15);  // the thread's group of 16
            float m16 = s[0];
            for (int l = 1; l < 16; ++l) {
                m16 = std::max(m16, s[l]);
            }
            float * tf = &o.tf[i * Q4K_ST_TF];
            tf[0]      = q4c_sum16(s);
            tf[1]      = m16;
            const float conv = q4::fp16_to_fp32(q4::fp32_to_fp16(v)) + q4::bf16_to_fp32(q4::fp32_to_bf16(v));
            tf[2]            = (conv + (xg[t ^ 1] + s[0])) + xg[nt - 1 - t];
            tf[3]            = tf3_terms(v, &(*tf3_abs)[i]);
            int * ti = &o.ti[i * Q4K_ST_TI];
            ti[0]    = Q4K_ST_FLAGS;
            const int pa = (int) (u32(v) ^ 0x5a5a5a5au);
            const int pb = (int) ((unsigned) (t * 37 + 11) * 0x01000193u);
            int       d  = dp4a_model(pa, pb, t);
            for (int k = 0; k < 4; ++k) {
                d = dp4a_model(pa >> k, pb, d);
            }
            ti[1] = d + segments_model(nt + t);
        }
        float mx = xg[0];
        for (int t = 1; t < nt; ++t) {
            mx = std::max(mx, xg[t]);
        }
        o.gf[(size_t) g * Q4K_ST_GF]     = q4c_block_sum16(xg, nt);
        o.gf[(size_t) g * Q4K_ST_GF + 1] = mx;
        o.gi[(size_t) g * Q4K_ST_GI]     = nt;
        o.gi[(size_t) g * Q4K_ST_GI + 1] = 2 * nt;
    }
    return o;
}

// Seeded inputs with planted values: zeros (no -0: max of +0 and -0 may give either), FP16 overflow and underflow,
// FP16 subnormals, halfway cases of the conversions, and large magnitudes. Finite throughout.
std::vector<float> inputs(int nt, uint64_t seed) {
    q4t::rng           r(seed);
    std::vector<float> x = q4t::uniform_vec(r, (size_t) n_groups * nt, -6.0f, 6.0f);
    const float planted[] = { 0.0f, 70000.0f, -65520.0f, 65504.0f, 1.0e-30f, -3.0e-8f, 6.0e-6f, 1.00048828125f,
                              -2.001953125f, 1.0e5f, -1.0e4f, 0.5f };
    const size_t n_pl = sizeof planted / sizeof planted[0];
    for (size_t k = 0; k < x.size(); k += 7) {
        x[k] = planted[(k / 7) % n_pl];
    }
    return x;
}

// ----------------------------------------------------------------------------------------------------------------
// the backend

struct dev_out {
    q4t::dev_buf<float> x, tf, gf;
    q4t::dev_buf<int>   ti, gi, info;

    dev_out(int nt, const std::vector<float> & xs) :
        x(xs),
        tf((size_t) n_groups * nt * Q4K_ST_TF),
        gf((size_t) n_groups * Q4K_ST_GF),
        ti((size_t) n_groups * nt * Q4K_ST_TI),
        gi((size_t) n_groups * Q4K_ST_GI),
        info(1) {
        tf.fill_bytes(0xff);
        gf.fill_bytes(0xff);
        ti.fill_bytes(0xff);
        gi.fill_bytes(0);
        info.fill_bytes(0);
    }

    q4a_selftest args(int nt) const {
        q4a_selftest a;
        a.nt       = nt;
        a.n_groups = n_groups;
        a.x        = x.p;
        a.tf       = tf.p;
        a.ti       = ti.p;
        a.gf       = gf.p;
        a.gi       = gi.p;
        a.info     = info.p;
        return a;
    }

    outputs download() const {
        outputs o;
        o.tf   = tf.download();
        o.gf   = gf.download();
        o.ti   = ti.download();
        o.gi   = gi.download();
        o.info = info.download()[0];
        return o;
    }
};

// One launch, synchronous: {ok, message}. struct_form: the q4a_selftest overload of the launcher.
std::pair<bool, std::string> run_selftest(const q4a_selftest & a, bool struct_form) {
#if defined(Q4_GPU_SYCL)
    try {
        if (struct_form) {
            q4s_selftest(q4t::queue(), a);
        } else {
            q4s_selftest(q4t::queue(), a.nt, a.n_groups, a.x, a.tf, a.ti, a.gf, a.gi, a.info);
        }
        q4t::queue().wait_and_throw();
    } catch (const std::exception & ex) {
        return { false, ex.what() };
    }
    return { true, "" };
#else
    const q4g_error_t e = struct_form ? q4g_selftest((q4g_stream_t) 0, a)
                                      : q4g_selftest(a.nt, a.n_groups, a.x, a.tf, a.ti, a.gf, a.gi, a.info,
                                                     (q4g_stream_t) 0);
    if (e != Q4G(Success)) {
        return { false, Q4G(GetErrorString)(e) };
    }
    const q4g_error_t s = Q4G(DeviceSynchronize)();
    if (s != Q4G(Success)) {
        return { false, Q4G(GetErrorString)(s) };
    }
    return { true, "" };
#endif
}

void check_run(int nt, bool struct_form) {
    const std::string  tag = "NT " + std::to_string(nt) + (struct_form ? " (q4a_selftest)" : "");
    const std::vector<float> x = inputs(nt, 1000 + (uint64_t) nt);
    std::vector<double>      tf3_abs;
    const outputs            want = model(nt, x, &tf3_abs);
    dev_out                  dev(nt, x);
    const auto               r = run_selftest(dev.args(nt), struct_form);
    Q4T_CHECK(r.first, "%s: the launch failed: %s", tag.c_str(), r.second.c_str());
    if (!r.first) {
        return;
    }
    const outputs got = dev.download();
    const size_t  n   = (size_t) n_groups * nt;

    // tf[0..2] B, tf[3] separately
    std::vector<float> g3(n), w3(n), g02, w02;
    for (size_t i = 0; i < n; ++i) {
        for (int k = 0; k < 3; ++k) {
            g02.push_back(got.tf[i * Q4K_ST_TF + k]);
            w02.push_back(want.tf[i * Q4K_ST_TF + k]);
        }
        g3[i] = got.tf[i * Q4K_ST_TF + 3];
        w3[i] = want.tf[i * Q4K_ST_TF + 3];
    }
    q4t::check_bits(tag + ": tf[0..2] (sum16, max16, shuffles + group-local memory + conversions)", g02, w02);
#if defined(Q4_GPU_EMU) && !defined(Q4_TEST_METAL)
    q4t::check_bits(tag + ": tf[3] (math wrappers, the host's library)", g3, w3);
#else
    double worst = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = std::fabs((double) g3[i] - (double) w3[i]) / std::max(tf3_abs[i], 1e-30);
        worst          = std::isnan(e) ? INFINITY : std::max(worst, e);
    }
    const double bar = std::ldexp(1.0, -20);
    q4t::record(tag + ": tf[3] (math wrappers) / sum of |terms|", "N", worst, bar, worst <= bar);
#endif
    q4t::check_ints(tag + ": ti (lane identities, int8 dots, unrolled loop)", got.ti.data(), want.ti.data(),
                    got.ti.size());
    q4t::check_bits(tag + ": gf (block_sum16, block_max)", got.gf, want.gf);
    q4t::check_ints(tag + ": gi (atomics)", got.gi.data(), want.gi.data(), got.gi.size());
    Q4T_CHECK(got.info == q4t::device_warp(), "%s: info[0] = %d, the device's width is %d", tag.c_str(), got.info,
              q4t::device_warp());
}

}  // namespace

Q4T_CASE(selftest_nt) {
    for (const int nt : { 64, 128, 256, 512 }) {
        check_run(nt, false);
    }
    check_run(256, true);
}

Q4T_CASE(selftest_checks) {
    const std::vector<float> x = inputs(512, 7);
    dev_out                  dev(512, x);
#if defined(Q4_TEST_METAL)
    // the pipeline of the 512-thread kernel launched with 1024 threads, and the shapes the launcher refuses
    {
        bool        refused = false;
        std::string msg;
        try {
            q4a_selftest a = dev.args(512);
            q4t::metal_ops().launch(q4t::metal_launch, "q4m_selftest_512", q4m_grid{ 1u, 1u, 1u }, 1024,
                                    q4k_selftest_lds_bytes(512), a);
        } catch (const std::exception & ex) {
            msg     = ex.what();
            refused = msg.find("q4m_selftest_512") != std::string::npos;
        }
        q4t::record("rejected: the 512-thread pipeline launched with 1024 threads", "R", refused ? 0 : 1, 0, refused,
                    msg);
    }
    for (const int nt : { 1024, 32, 0 }) {
        Q4T_CHECK(q4g_selftest(nt, n_groups, dev.x.p, dev.tf.p, dev.ti.p, dev.gf.p, dev.gi.p, dev.info.p,
                               (q4g_stream_t) 0) != Q4G(Success),
                  "q4m_selftest accepted nt = %d", nt);
    }
    Q4T_CHECK(q4g_selftest(64, 0, dev.x.p, dev.tf.p, dev.ti.p, dev.gf.p, dev.gi.p, dev.info.p, (q4g_stream_t) 0) !=
                  Q4G(Success),
              "q4m_selftest accepted an empty grid");
#elif defined(Q4_GPU_SYCL)
    sycl::queue & q = q4t::queue();
    bool          fine = true;
    std::string   msg;
    try {
        q4s_selftest_check(q);
    } catch (const std::exception & ex) {
        fine = false;
        msg  = ex.what();
    }
    Q4T_CHECK(fine, "q4s_selftest_check refused the self-test kernels: %s", msg.c_str());
    // the kernel of 512 items, checked for more than it (and the device) runs
    const size_t dev_max = q.get_device().get_info<sycl::info::device::max_work_group_size>();
    const size_t big     = std::max<size_t>(1024, dev_max + 1);
    bool         refused = false;
    msg.clear();
    try {
        q4s_check_kernel<q4s_k_selftest<512>>(q, big, "q4s_selftest<512>");
    } catch (const std::exception & ex) {
        msg     = ex.what();
        refused = msg.find("q4s_selftest<512>") != std::string::npos;
    }
    q4t::record("rejected: q4s_check_kernel of the 512-item kernel for " + std::to_string(big) + " items", "R",
                refused ? 0 : 1, 0, refused, msg);
    // launches the launcher refuses
    for (const int nt : { 1024, 32, 0 }) {
        bool bad = false;
        try {
            q4s_selftest(q, nt, n_groups, dev.x.p, dev.tf.p, dev.ti.p, dev.gf.p, dev.gi.p, dev.info.p);
        } catch (const std::invalid_argument &) {
            bad = true;
        }
        Q4T_CHECK(bad, "q4s_selftest accepted nt = %d", nt);
    }
    {
        bool bad = false;
        try {
            q4s_selftest(q, 64, 0, dev.x.p, dev.tf.p, dev.ti.p, dev.gf.p, dev.gi.p, dev.info.p);
        } catch (const std::invalid_argument &) {
            bad = true;
        }
        Q4T_CHECK(bad, "q4s_selftest accepted an empty grid");
    }
#else
    bool        fine = true;
    std::string msg;
    try {
        q4g_selftest_check();
    } catch (const std::exception & ex) {
        fine = false;
        msg  = ex.what();
    }
    Q4T_CHECK(fine, "q4g_selftest_check refused the self-test kernels: %s", msg.c_str());
    // the kernel of 512 threads, checked for 1024 (the device runs at most Q4_NT_MAX with these launch bounds)
    bool refused = false;
    msg.clear();
    try {
        q4g_check_kernel(&q4g_selftest_kernel<512>, 1024, "q4g_selftest_kernel<512>");
    } catch (const std::exception & ex) {
        msg     = ex.what();
        refused = msg.find("q4g_selftest_kernel<512>") != std::string::npos;
    }
    q4t::record("rejected: q4g_check_kernel of the 512-thread kernel for 1024 threads", "R", refused ? 0 : 1, 0,
                refused, msg);
    // launches the launcher refuses, and a launch of 1024 threads past it
    for (const int nt : { 1024, 32, 0 }) {
        const q4g_error_t e = q4g_selftest(nt, n_groups, dev.x.p, dev.tf.p, dev.ti.p, dev.gf.p, dev.gi.p, dev.info.p,
                                           (q4g_stream_t) 0);
        Q4T_CHECK(e != Q4G(Success), "q4g_selftest accepted nt = %d", nt);
    }
    {
        const q4g_error_t e = q4g_selftest(64, 0, dev.x.p, dev.tf.p, dev.ti.p, dev.gf.p, dev.gi.p, dev.info.p,
                                           (q4g_stream_t) 0);
        Q4T_CHECK(e != Q4G(Success), "q4g_selftest accepted an empty grid");
    }
    {
        Q4_LAUNCH(q4g_selftest_kernel<512>, dim3(1), dim3(1024), q4k_selftest_lds_bytes(512), (q4g_stream_t) 0,
                  dev.x.p, dev.tf.p, dev.ti.p, dev.gf.p, dev.gi.p, dev.info.p);
        const q4g_error_t e = Q4G(GetLastError)();
        (void) Q4G(DeviceSynchronize)();
        (void) Q4G(GetLastError)();  // a GPU may also report the refusal here; the next case starts clean
        q4t::record("rejected: a launch of 1024 threads", "R", e != Q4G(Success) ? 0 : 1, 0, e != Q4G(Success),
                    Q4G(GetErrorString)(e));
    }
#endif
    // after the refusals, the kernels still run
    check_run(512, true);
}

int main(int argc, char ** argv) {
    std::string suite = std::string("test_selftest [") + Q4_GPU_BACKEND;
    try {
        suite += " " + std::to_string(q4t::device_warp()) + "]";
    } catch (const std::exception & e) {
        std::printf("test_selftest: no device: %s\n", e.what());
        return 1;
    }
    return q4t::run(argc, argv, suite.c_str());
}
