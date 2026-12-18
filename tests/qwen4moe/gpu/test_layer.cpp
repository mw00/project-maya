// Project Maya - qwen4moe
//
// test_layer.cpp - the proof kernels of the portability layer (package G0; docs/qwen4moe/GPU_DESIGN.md, sections 5
// and 7.3): every primitive of src/qwen4moe/gpu/q4_gpu.h runs on the device against q4_canon.h and host arithmetic,
// bit for bit (class B). The kernels are in q4t_layer.h.
//   layer_probe     the sub-group width the kernels were built for is the device's (SYCL: q4s_probe, lane order too)
//   layer_fp        the arithmetic the exact functions rely on (5.4): correctly rounded / and sqrt, fma, no
//                   contraction of a*b + c, subnormals kept, rint, truncation
//   layer_exact     q4x_* on the device: the sample hashes equal the host's (q4_test_util.h, test_exact), and chosen
//                   inputs bit for bit; with Q4T_EXACT_FULL=1 also the hashes over all 2^32 inputs
//   layer_sum16, layer_block, layer_dot16, layer_gemv_lds    the canonical orders of 5.3 against q4c_*: the same
//                   bits at every sub-group width
//   layer_lanes     lane ids, ballots, popc, whole-sub-group integer sum and max, shuffles (modelled at the width)
//   layer_half, layer_dp4a    FP16 / BF16 conversions against q4::fp16_to_fp32 & co. (all 65536 halves and the
//                   rounding edges), int8 dot products
//   layer_lds, layer_atomic, layer_grid    group-local memory carving and barriers, integer atomics, 3-D grids
//   layer_canon     host only: q4_canon.h against the text of 5.3 and an independent formulation
//   layer_runtime   CUDA, HIP, emulation: devices, memory accounting, mapped host memory, events, stream capture and
//                   graph replay
//   layer_rules, layer_race    emulation only: every dynamic rule break fails its launch with the rule's message,
//                   bad launch shapes are refused, and a missing barrier shows up as NaN (fiber mode; in thread mode
//                   ThreadSanitizer reports it: tools/qwen4/gpu_emu_tests.sh, part tsan)
// Built three times for the emulation (-DQ4_GPU_EMU -DQ4_EMU_WARP=16/32/64) and twice for SYCL (sycl/
// test_layer_sycl.cpp includes this file; -DQ4_SYCL_SG=16/32) by cmake/qwen4moe.cmake and tools/qwen4/
// gpu_emu_tests.sh; on a GPU (Step 9) as CUDA or HIP. Arguments: case-name filters, -v (every measurement).
// The inputs do not depend on the compiler (q4t::rng, one draw per statement), so the hash a B check prints with its
// measurement (the expected values) is the same in every build at a width (but the emulation's thread mode, which
// runs fewer blocks in some cases): the logs of the emulation, SYCL and a GPU compare line by line.

#include "gpu/q4_gpu.h"
#include "q4t_layer.h"
#include "q4_test_util.h"
#include "q4_canon.h"
#include "q4_gguf.h"
#include "q4_quant.h"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using q4t::dev_buf;

unsigned blocks_for(size_t n, unsigned nt) {
    return (unsigned) ((n + nt - 1) / nt);
}

// the device's sub-group width (the host's view: q4_dev_info::warp, or Q4_SYCL_SG)
int width() {
    return q4t::device_warp();
}

bool emu_threads() {
#if defined(Q4_GPU_EMU)
    return q4emu::use_threads();
#else
    return false;
#endif
}

std::string hex64(uint64_t v) {
    char b[32];
    std::snprintf(b, sizeof b, "0x%016" PRIx64, v);
    return b;
}

// values of mixed magnitude: a sum of them depends on its order (one draw per statement: the order in which a
// compiler evaluates function arguments or operands is its own, and the inputs must not depend on the compiler)
float mixed(q4t::rng & r) {
    const float m = r.normal();
    const int   e = (int) r.range(-20, 20);
    return std::ldexp(m, e);
}

// 1 + a random 23-bit fraction, times 2^e for e random in [lo, hi]
float significand24(q4t::rng & r, int lo, int hi) {
    const float m = 1.0f + (float) (r.u32() >> 9) * 0x1p-23f;
    const int   e = (int) r.range(lo, hi);
    return std::ldexp(m, e);
}

}  // namespace

// ----------------------------------------------------------------------------------------------------------------
// the build and the device

Q4T_CASE(layer_probe) {
    q4t::note("  backend %s, device %s, sub-group width %d\n", Q4_GPU_BACKEND, q4t::device_name().c_str(), width());
    dev_buf<int> out(1);
    out.fill_bytes(0);
    if (!q4t::launch_ok("q4tk_width", q4tk_width{ out.p }, 1, 1, 1, 64)) {
        return;
    }
    const int built = out.download()[0];
    Q4T_CHECK(built == width(), "kernels built for width %d, the device runs %d", built, width());
#if defined(Q4_GPU_EMU)
    Q4T_CHECK(built == Q4_EMU_WARP, "emulation width %d, expected %d", built, Q4_EMU_WARP);
#endif
#if defined(Q4_GPU_SYCL)
    int * p = sycl::malloc_shared<int>(2, q4t::queue());
    p[0] = p[1] = -1;
    q4s_probe(q4t::queue(), p);
    Q4T_CHECK(p[0] == Q4_SYCL_SG, "q4s_probe: the device runs sub-groups of %d for a kernel pinned to %d", p[0],
              Q4_SYCL_SG);
    Q4T_CHECK(p[1] == 1, "q4s_probe: sub-groups are not consecutive work-items (lane = tid %% %d)", Q4_SYCL_SG);
    sycl::free(p, q4t::queue());
    std::string sizes;
    for (const size_t s : q4t::queue().get_device().get_info<sycl::info::device::sub_group_sizes>()) {
        sizes += " " + std::to_string(s);
    }
    q4t::note("  SYCL sub-group sizes of the device:%s\n", sizes.c_str());
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// floating point: the conditions of 5.4

Q4T_CASE(layer_fp) {
    q4t::rng           r(7);
    const int          n = 1 << 15;
    std::vector<float> a(n), b(n), c(n);
    for (int i = 0; i < n; ++i) {
        float x, y, z;
        switch (i % 8) {
            case 0:  // ordinary values
                x = r.normal(), y = r.normal(), z = r.normal();
                break;
            case 1:  // products in the subnormal range, subnormal addends
                x = r.log_uniform(-126, -100), y = r.log_uniform(-30, -10), z = q4x_f32(r.u32() & 0x807fffffu);
                break;
            case 2:  // c cancels the rounded product: fma(a, b, c) is the rounding error, a*b + c is 0
                x = 1.0f + (float) (r.u32() >> 9) * 0x1p-23f, y = 1.0f + (float) (r.u32() >> 9) * 0x1p-23f;
                z = -(x * y);
                break;
            case 3:  // any finite values
                x = r.any_float(), y = r.any_float(), z = r.any_float();
                break;
            case 4:  // quotients of full 24-bit significands (where an approximate division is off)
                x = significand24(r, -60, 60);
                y = significand24(r, -60, 60);
                z = 0.0f;
                break;
            case 5:  // square roots of any bit pattern (NaN and infinity included)
                x = q4x_f32(r.u32()), y = r.normal(), z = r.normal();
                break;
            case 6:  // rint ties, truncation of large values
                x = (float) r.range(-100000, 100000) + 0.5f, y = r.uniform(-3e9f, 3e9f), z = 0.0f;
                break;
            default:  // subnormal operands
                x = q4x_f32(r.u32() & 0x807fffffu), y = r.normal(), z = r.normal();
                break;
        }
        a[i] = x, b[i] = y, c[i] = z;
    }
    dev_buf<float> da(a), db(b), dc(c), dout((size_t) 9 * n);
    if (!q4t::launch_ok("q4tk_fp_probe", q4tk_fp_probe{ da.p, db.p, dc.p, dout.p, n }, blocks_for(n, 256), 1, 1,
                        256)) {
        return;
    }
    const std::vector<float> got = dout.download();
    std::vector<float>       want((size_t) 9 * n);
    int                      n_fused_differs = 0;
    for (int i = 0; i < n; ++i) {
        const float x = a[i], y = b[i], z = c[i];
        float *     w = &want[(size_t) 9 * i];
        w[0]          = x / y;
        w[1]          = std::sqrt(std::fabs(x));
        w[2]          = q4x_fma(x, y, z);
        const float p = x * y;
        w[3]          = p + z;
        w[4]          = p;
        w[5]          = x + z;
        w[6]          = std::rint(x);
        w[7]          = x * 0x1p-100f;
        w[8]          = (y > -2147483648.0f && y < 2147483648.0f) ? (float) (int) y : 0.0f;
        n_fused_differs += q4t::same_bits(w[2], w[3]) ? 0 : 1;
    }
    static const char * names[9] = { "a / b (correctly rounded)", "sqrt (correctly rounded)", "fma",
                                     "a * b + c (two roundings: no contraction)", "a * b", "a + c", "rint",
                                     "a * 2^-100 (subnormals kept)", "(int) truncation" };
    for (int k = 0; k < 9; ++k) {
        std::vector<float> g(n), w(n);
        for (int i = 0; i < n; ++i) {
            g[i] = got[(size_t) 9 * i + k];
            w[i] = want[(size_t) 9 * i + k];
        }
        q4t::check_bits(std::string("fp ") + names[k], g, w);
    }
    q4t::note("  %d of %d inputs have fma(a, b, c) != a * b + c (so a contraction would show)\n", n_fused_differs, n);
}

// ----------------------------------------------------------------------------------------------------------------
// the exact functions on the device

Q4T_CASE(layer_exact) {
    std::vector<float> v = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f, 20.0f, 0x1.400002p+4f, -20.0f,
        0x1.62e42ep+6f, 0x1.62e430p+6f, -0x1.9fe368p+6f, -0x1.9fe36ap+6f, -0x1.5d589ep+6f, -87.3f, -100.0f,
        0x1p-149f, -0x1p-149f, 0x1p-126f, -0x1p-126f, 3.4028235e38f, -3.4028235e38f, q4x_f32(0x7f800000u),
        q4x_f32(0xff800000u), q4x_f32(0x7fc00000u), q4x_f32(0xffc00001u), 0x1p+23f, 8388607.5f, -8388607.5f,
        0.34657359f, -0.34657359f, -0x1.2bec32p-2f, 0x1.a8279ap-2f, -0x1.fffffep-1f, 1e-30f, -1e-30f,
    };
    q4t::rng r(17);
    for (int i = 0; i < 4096; ++i) {
        v.push_back(q4x_f32(r.u32()));  // any bit pattern
    }
    for (int i = 0; i < 2048; ++i) {
        v.push_back(r.uniform(-104.0f, -87.0f));  // exp results in the subnormal range
    }
    const int          nv = (int) v.size();
    dev_buf<uint64_t>  parts((size_t) q4t::exact_n_fn * q4t::exact_parts);
    dev_buf<float>     dv(v), dvals((size_t) q4t::exact_n_fn * nv);
    const unsigned     nb = blocks_for((size_t) std::max(nv, q4t::exact_parts), 256);
    if (!q4t::launch_ok("q4tk_exact", q4tk_exact{ parts.p, q4t::exact_n_small, dv.p, dvals.p, nv }, nb, 1, 1, 256)) {
        return;
    }
    const std::vector<uint64_t> hp   = parts.download();
    const std::vector<float>    vals = dvals.download();
    // Q4T_EXACT_FULL=1: also every one of the 2^32 inputs (seconds on a GPU, half an hour in the emulation)
    const char *          full_env = std::getenv("Q4T_EXACT_FULL");
    const bool            full     = full_env != nullptr && *full_env != '\0' && *full_env != '0';
    std::vector<uint64_t> hf;
    if (full && q4t::launch_ok("q4tk_exact (2^32 inputs)", q4tk_exact{ parts.p, 1ull << 32, dv.p, dvals.p, 0 },
                               blocks_for(q4t::exact_parts, 256), 1, 1, 256)) {
        hf = parts.download();
    }
    for (int j = 0; j < q4t::exact_n_fn; ++j) {
        const uint64_t h  = q4t::exact_combine(&hp[(size_t) j * q4t::exact_parts]);
        const bool     ok = h == q4t::exact_golden_small[j];
        q4t::record(std::string("exact hash of ") + q4t::exact_name(j) + " (2^22 inputs) = host", "B", ok ? 0 : 1, 0,
                    ok, hex64(h) + (ok ? " = golden" : " != golden " + hex64(q4t::exact_golden_small[j])));
        if (!hf.empty()) {
            const uint64_t g   = q4t::exact_combine(&hf[(size_t) j * q4t::exact_parts]);
            const bool     gok = g == q4t::exact_golden_full[j];
            q4t::record(std::string("exact hash of ") + q4t::exact_name(j) + " (all 2^32 inputs) = host", "B",
                        gok ? 0 : 1, 0, gok,
                        hex64(g) + (gok ? " = golden" : " != golden " + hex64(q4t::exact_golden_full[j])));
        }
        std::vector<float> want(nv);
        for (int i = 0; i < nv; ++i) {
            want[i] = q4t::exact_eval(j, v[i]);
        }
        q4t::check_bits(std::string("exact ") + q4t::exact_name(j) + " on chosen inputs = host", &vals[(size_t) j * nv],
                        want.data(), (size_t) nv);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the canonical orders (5.3)

Q4T_CASE(layer_sum16) {
    q4t::rng           r(3);
    const int          groups = 4096, n = 16 * groups;
    std::vector<float> in(n);
    for (int g = 0; g < groups; ++g) {
        for (int l = 0; l < 16; ++l) {
            float x;
            switch (g % 4) {
                case 0: x = r.normal(); break;
                case 1: x = mixed(r); break;
                case 2:  // large values cancelling, plus small ones
                    x = (l % 2 ? -1.0f : 1.0f) * std::ldexp(1.0f + r.uniform(0.0f, 1.0f), 24);
                    x += r.normal();
                    break;
                default: x = r.log_uniform(-30, 30); break;
            }
            in[16 * g + l] = x;
        }
    }
    // a few groups with infinities, NaN and overflow
    const float inf = q4x_f32(0x7f800000u);
    for (int l = 0; l < 16; ++l) {
        in[16 * 0 + l] = l == 3 ? inf : 1.0f;
        in[16 * 1 + l] = l == 3 ? inf : l == 12 ? -inf : 2.0f;
        in[16 * 2 + l] = l == 5 ? q4x_f32(0x7fc00000u) : 3.0f;
        in[16 * 3 + l] = 3.4028235e38f;
    }
    dev_buf<float> din(in), ds(n), dm(n);
    if (!q4t::launch_ok("q4tk_sum16", q4tk_sum16{ din.p, ds.p, dm.p, n }, blocks_for(n, 256), 1, 1, 256)) {
        return;
    }
    std::vector<float> ws(n), wm(n);
    int                order_matters = 0;
    for (int g = 0; g < groups; ++g) {
        const float s = q4c_sum16(&in[16 * g]);
        float       m = in[16 * g], seq = 0.0f;
        for (int l = 0; l < 16; ++l) {
            m = std::fmax(m, in[16 * g + l]);
            seq += in[16 * g + l];
        }
        order_matters += q4t::same_bits(seq, s) ? 0 : 1;
        for (int l = 0; l < 16; ++l) {
            ws[16 * g + l] = s;
            wm[16 * g + l] = m;
        }
    }
    q4t::check_bits("q4_sum16 = q4c_sum16 (every lane)", ds.download(), ws);
    q4t::check_bits("q4_max16 (every lane)", dm.download(), wm);
    q4t::note("  %d of %d groups: a sequential sum gives other bits than the canonical one\n", order_matters, groups);
}

namespace {

template <int NT>
void run_block(q4t::rng & r) {
    const int          nb = emu_threads() ? 2 : (NT >= 512 ? 8 : 32);
    const int          n  = NT * nb;
    std::vector<float> in(n);
    for (auto & x : in) {
        x = mixed(r);
    }
    dev_buf<float> din(in), ds(n), dm(n);
    const std::string what = "q4_block_sum16<" + std::to_string(NT) + ">";
    if (!q4t::launch_ok(what.c_str(), q4tk_block<NT>{ din.p, ds.p, dm.p }, (unsigned) nb, 1, 1, NT,
                        (size_t) Q4_RED_FLOATS(NT) * sizeof(float))) {
        return;
    }
    std::vector<float> ws(n), wm(n);
    int                order_matters = 0;
    for (int b = 0; b < nb; ++b) {
        const float s = q4c_block_sum16(&in[(size_t) b * NT], NT);
        float       m = in[(size_t) b * NT], seq = 0.0f;
        for (int t = 0; t < NT; ++t) {
            m = std::fmax(m, in[(size_t) b * NT + t]);
            seq += in[(size_t) b * NT + t];
        }
        order_matters += q4t::same_bits(seq, s) ? 0 : 1;
        for (int t = 0; t < NT; ++t) {
            ws[(size_t) b * NT + t] = s;
            wm[(size_t) b * NT + t] = m;
        }
    }
    q4t::check_bits(what + " = q4c_block_sum16 (every thread)", ds.download(), ws);
    q4t::check_bits("q4_block_max<" + std::to_string(NT) + "> (every thread)", dm.download(), wm);
    q4t::note("  NT %4d: %d of %d groups: a sequential sum gives other bits\n", NT, order_matters, nb);
}

}  // namespace

Q4T_CASE(layer_block) {
    q4t::rng r(5);
    run_block<64>(r);
    run_block<128>(r);
    run_block<256>(r);
    run_block<512>(r);  // Q4_NT_MAX (rule R4)
}

Q4T_CASE(layer_dot16) {
    q4t::rng         r(9);
    std::vector<int> lens = { 1,   2,   3,   7,   15,  16,  17,  31,   32,   33,   47,   63,   64,   65,  95,  96, 97,
                              127, 128, 129, 255, 256, 257, 300, 511,  512,  513,  1000, 1024, 2048, 4096, 4128, 5000 };
    for (int i = 0; i < 40; ++i) {
        lens.push_back((int) r.range(1, 3000));
    }
    const int        rows = (int) lens.size();
    std::vector<int> off(rows);
    int              total = 0;
    for (int i = 0; i < rows; ++i) {
        off[i] = total;
        total += lens[i];
    }
    std::vector<float> a(total), b(total);
    for (int i = 0; i < rows; ++i) {
        const bool wide = i % 3 == 2;  // every third row: values of mixed magnitude
        for (int e = 0; e < lens[i]; ++e) {
            a[off[i] + e] = wide ? mixed(r) : r.normal();
            b[off[i] + e] = r.normal();
        }
    }
    std::vector<float>  wd((size_t) 16 * rows), wsum((size_t) 16 * rows), dot1(rows);
    std::vector<double> dref(rows), absdot(rows);
    for (int i = 0; i < rows; ++i) {
        const float d = q4c_dot16(&a[off[i]], &b[off[i]], lens[i]);
        const float s = q4c_vsum16(&a[off[i]], lens[i]);
        for (int l = 0; l < 16; ++l) {
            wd[(size_t) 16 * i + l]   = d;
            wsum[(size_t) 16 * i + l] = s;
        }
        dot1[i] = d;
        dref[i] = q4t::dot_ref(&a[off[i]], &b[off[i]], lens[i], &absdot[i]);
    }
    dev_buf<float> da(a), db(b);
    dev_buf<int>   doff(off), dlen(lens);
    for (const unsigned nt : { 64u, 256u }) {
        dev_buf<float> dd((size_t) 16 * rows), dsum((size_t) 16 * rows);
        const unsigned nb = blocks_for((size_t) rows, nt / 16);  // the last block has 16-groups past the last row
        if (!q4t::launch_ok("q4tk_dot16", q4tk_dot16{ da.p, db.p, doff.p, dlen.p, dd.p, dsum.p, rows }, nb, 1, 1, nt)) {
            return;
        }
        const std::string sfx = " (NT " + std::to_string(nt) + ", k = 1 .. 5000, every lane)";
        q4t::check_bits("q4_dot16 = q4c_dot16" + sfx, dd.download(), wd);
        q4t::check_bits("q4_vsum16 = q4c_vsum16" + sfx, dsum.download(), wsum);
    }
    // the canonical order is also accurate: against the exact dot product (as the GEMV tests will measure it)
    q4t::check_P("q4c_dot16 against the dot product in 64-bit arithmetic", dot1.data(), dref.data(), absdot.data(),
                 (size_t) rows, 1e-6);
}

Q4T_CASE(layer_gemv_lds) {
    q4t::rng       r(21);
    const int      rows = 37;
    const unsigned nt   = 128;  // 8 rows per work-group: 5 work-groups, the last one partly empty
    for (const int k : { 1, 16, 100, 1000, 4128 }) {
        const std::vector<float> w = q4t::normal_vec(r, (size_t) rows * k), x = q4t::normal_vec(r, (size_t) k);
        dev_buf<float>           dw(w), dx(x), dy(rows);
        const size_t             lds = ((size_t) k * sizeof(float) + 15) & ~(size_t) 15;
        if (!q4t::launch_ok("q4tk_gemv_lds", q4tk_gemv_lds{ dw.p, dx.p, dy.p, rows, k }, blocks_for(rows, nt / 16), 1,
                            1, nt, lds)) {
            return;
        }
        std::vector<float> want(rows);
        for (int i = 0; i < rows; ++i) {
            want[i] = q4c_dot16(&w[(size_t) i * k], x.data(), k);
        }
        q4t::check_bits("q4_dot16 with x in group-local memory = q4c_dot16 (k " + std::to_string(k) + ")",
                        dy.download(), want);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// lanes

Q4T_CASE(layer_lanes) {
    const int          W = width();
    const unsigned     nt = 256, nb = 4;
    const int          n  = (int) (nt * nb);
    q4t::rng           r(13);
    std::vector<int>   vi(n);
    std::vector<float> vf(n);
    for (int i = 0; i < n; ++i) {
        vi[i] = (int) r.range(-(1 << 20), 1 << 20);
        vf[i] = r.normal();
    }
    struct combo {
        int mask, mul, add;
    };
    const combo combos[] = { { 1, 1, 1 }, { 2, 3, 5 }, { 4, 0, 0 }, { 8, 7, W - 1 }, { W / 2, 5, 2 }, { W - 1, 1, 0 },
                             { 5, W - 1, 3 } };
    dev_buf<int>       dvi(vi), ids(n), popc(n), wsum(n), xi(n), si(n);
    dev_buf<float>     dvf(vf), wmax(n), xf(n), sf(n);
    dev_buf<q4_mask_t> ballot(n);
    std::vector<int>   g_ids, w_ids, g_popc, w_popc, g_wsum, w_wsum, g_xi, w_xi, g_si, w_si;
    std::vector<float> g_wmax, w_wmax, g_xf, w_xf, g_sf, w_sf;
    std::vector<q4_mask_t> g_bal, w_bal;
    for (const combo & cb : combos) {
        const q4tk_lanes k{ dvi.p, dvf.p, ids.p, ballot.p, popc.p, wsum.p, wmax.p, xi.p, xf.p, si.p, sf.p,
                            cb.mask, cb.mul, cb.add };
        if (!q4t::launch_ok("q4tk_lanes", k, nb, 1, 1, nt)) {
            return;
        }
        const auto append = [](auto & dst, const auto & src) { dst.insert(dst.end(), src.begin(), src.end()); };
        append(g_ids, ids.download());
        append(g_popc, popc.download());
        append(g_wsum, wsum.download());
        append(g_xi, xi.download());
        append(g_si, si.download());
        append(g_wmax, wmax.download());
        append(g_xf, xf.download());
        append(g_sf, sf.download());
        append(g_bal, ballot.download());
        for (int i = 0; i < n; ++i) {
            const int tid = i % (int) nt, lane = tid % W, base = i - lane;
            w_ids.push_back(lane | ((tid / W) << 8) | ((tid & 15) << 16) | ((tid >> 4) << 24));
            q4_mask_t m = 0;
            int       s = 0;
            float     mx = vf[base];
            for (int j = 0; j < W; ++j) {
                m |= (q4_mask_t) (vi[base + j] & 1) << j;
                s += vi[base + j];
                mx = std::fmax(mx, vf[base + j]);
            }
            w_bal.push_back(m);
            int pc = 0;
            for (int j = 0; j < 64; ++j) {
                pc += (int) ((m >> j) & 1);
            }
            w_popc.push_back(pc);
            w_wsum.push_back(s);
            w_wmax.push_back(mx);
            w_xi.push_back(vi[base + (lane ^ cb.mask)]);
            w_xf.push_back(vf[base + (lane ^ cb.mask)]);
            const int src = (lane * cb.mul + cb.add) % W;
            w_si.push_back(vi[base + src]);
            w_sf.push_back(vf[base + src]);
        }
    }
    const size_t m = w_ids.size();
    q4t::check_ints<int>("q4_lane, q4_warp_id, q4_lane16, q4_group16", g_ids.data(), w_ids.data(), m);
    q4t::check_ints<q4_mask_t>("q4_ballot", g_bal.data(), w_bal.data(), m);
    q4t::check_ints<int>("q4_popc", g_popc.data(), w_popc.data(), m);
    q4t::check_ints<int>("q4_warp_sum_i32", g_wsum.data(), w_wsum.data(), m);
    q4t::check_bits("q4_warp_max", g_wmax.data(), w_wmax.data(), m);
    q4t::check_ints<int>("q4_shfl_xor (int)", g_xi.data(), w_xi.data(), m);
    q4t::check_bits("q4_shfl_xor (float)", g_xf.data(), w_xf.data(), m);
    q4t::check_ints<int>("q4_shfl (int)", g_si.data(), w_si.data(), m);
    q4t::check_bits("q4_shfl (float)", g_sf.data(), w_sf.data(), m);
}

// ----------------------------------------------------------------------------------------------------------------
// numbers

Q4T_CASE(layer_half) {
    std::vector<uint16_t> h(65536);
    for (int i = 0; i < 65536; ++i) {
        h[i] = (uint16_t) i;
    }
    // every finite half, the midpoints between neighbours (ties) and one float on each side of them, the overflow
    // edge, random patterns (NaN and infinities included)
    std::vector<float> f;
    for (int i = 0; i < 0x7c00; ++i) {
        for (const uint32_t s : { 0u, 0x8000u }) {
            const float lo = q4::fp16_to_fp32((uint16_t) (i | s));
            const float hi = q4::fp16_to_fp32((uint16_t) ((i + 1) | s));  // 0x7c00: infinity
            f.push_back(lo);
            if (i + 1 < 0x7c00) {
                const float mid = 0.5f * lo + 0.5f * hi;  // exact: both are halves, the midpoint has 12 bits
                f.push_back(mid);
                f.push_back(q4x_f32(q4x_u32(mid) + 1));
                f.push_back(q4x_f32(q4x_u32(mid) - 1));
            }
        }
    }
    for (uint32_t u = 0x477fe000u; u <= 0x47800000u; u += 1) {  // 65504 .. 65536: the rounding to infinity
        f.push_back(q4x_f32(u));
        f.push_back(-q4x_f32(u));
    }
    q4t::rng r(23);
    for (int i = 0; i < (1 << 17); ++i) {
        f.push_back(q4x_f32(r.u32()));
    }
    const int nf = (int) f.size();
    dev_buf<uint16_t> dh(h), df2h(nf), df2b(nf);
    dev_buf<float>    dh2f(65536), df(f), db2f(nf);
    const q4tk_half   k{ dh.p, dh2f.p, 65536, df.p, df2h.p, df2b.p, db2f.p, nf };
    if (!q4t::launch_ok("q4tk_half", k, blocks_for((size_t) std::max(nf, 65536), 256), 1, 1, 256)) {
        return;
    }
    std::vector<float>    w_h2f(65536), w_b2f(nf);
    std::vector<uint16_t> w_f2h(nf), w_f2b(nf);
    for (int i = 0; i < 65536; ++i) {
        w_h2f[i] = q4::fp16_to_fp32(h[i]);
    }
    for (int i = 0; i < nf; ++i) {
        w_f2h[i] = q4::fp32_to_fp16(f[i]);
        w_f2b[i] = q4::fp32_to_bf16(f[i]);
        w_b2f[i] = q4::bf16_to_fp32((uint16_t) (q4x_u32(f[i]) >> 16));
    }
    const auto f16_nan  = [](uint16_t x, uint16_t y) { return q4t::f16_is_nan(x) && q4t::f16_is_nan(y); };
    const auto bf16_nan = [](uint16_t x, uint16_t y) {
        return (x & 0x7f80u) == 0x7f80u && (x & 0x7fu) != 0 && (y & 0x7f80u) == 0x7f80u && (y & 0x7fu) != 0;
    };
    q4t::check_bits("q4_f16_to_f32 = q4::fp16_to_fp32 (all 65536)", dh2f.download(), w_h2f);
    const std::vector<uint16_t> g_f2h = df2h.download(), g_f2b = df2b.download();
    q4t::check_ints<uint16_t>("q4_f32_to_f16 = q4::fp32_to_fp16 (" + std::to_string(nf) + " floats: ties, edges)",
                              g_f2h.data(), w_f2h.data(), (size_t) nf, +f16_nan);
    q4t::check_ints<uint16_t>("q4_f32_to_bf16 = q4::fp32_to_bf16", g_f2b.data(), w_f2b.data(), (size_t) nf, +bf16_nan);
    q4t::check_bits("q4_bf16_to_f32 = q4::bf16_to_fp32", db2f.download(), w_b2f);
}

Q4T_CASE(layer_dp4a) {
    q4t::rng         r(29);
    const int        n = 1 << 16;
    std::vector<int> a(n), b(n), c(n), want(n);
    for (int i = 0; i < n; ++i) {
        a[i] = (int) r.u32();
        b[i] = (int) r.u32();
        c[i] = (int) r.range(-(1 << 28), 1 << 28);
    }
    a[0] = b[0] = (int) 0x80808080u;  // -128 * -128, four times
    a[1] = (int) 0x7f7f7f7fu, b[1] = (int) 0x80808080u;
    a[2] = (int) 0x80808080u, b[2] = (int) 0x7f7f7f7fu, c[2] = -(1 << 28);
    for (int i = 0; i < n; ++i) {
        int s = c[i];
        for (int byte = 0; byte < 4; ++byte) {
            s += (int) (int8_t) (uint8_t) ((unsigned) a[i] >> (8 * byte)) *
                 (int) (int8_t) (uint8_t) ((unsigned) b[i] >> (8 * byte));
        }
        want[i] = s;
    }
    dev_buf<int> da(a), db(b), dc(c), dout(n);
    if (!q4t::launch_ok("q4tk_dp4a", q4tk_dp4a{ da.p, db.p, dc.p, dout.p, n }, blocks_for(n, 256), 1, 1, 256)) {
        return;
    }
    const std::vector<int> got = dout.download();
    q4t::check_ints<int>("q4_dp4a", got.data(), want.data(), (size_t) n);
}

// ----------------------------------------------------------------------------------------------------------------
// memory, atomics, the grid

Q4T_CASE(layer_lds) {
    const unsigned nt = 256, nb = 4;
    const int      n  = (int) (nt * nb);
    dev_buf<float> out(n);
    dev_buf<int>   flags(n);
    if (!q4t::launch_ok("q4tk_lds", q4tk_lds{ out.p, flags.p }, nb, 1, 1, nt, 16 + 32 + nt * sizeof(float))) {
        return;
    }
    std::vector<float> want(n);
    std::vector<int>   want_flags(n, 1);
    for (int i = 0; i < n; ++i) {
        const int bx = i / (int) nt, tid = i % (int) nt;
        want[i]      = (float) (bx * 10000 + (tid + 1) % (int) nt) + 1.0f + 2.0f;
    }
    q4t::check_bits("q4_lds_take and q4_sync: values written before the barrier", out.download(), want);
    const std::vector<int> g = flags.download();
    q4t::check_ints<int>("q4_lds_take: 16-byte alignment and spacing", g.data(), want_flags.data(), (size_t) n);
}

Q4T_CASE(layer_atomic) {
    const unsigned     nt = 256, nb = 64;
    const int          n  = (int) (nt * nb);
    dev_buf<int>       counter(1), seen(n);
    dev_buf<unsigned>  ucounter(1);
    counter.fill_bytes(0);
    ucounter.fill_bytes(0);
    seen.fill_bytes(0);
    if (!q4t::launch_ok("q4tk_atomic", q4tk_atomic{ counter.p, ucounter.p, seen.p }, nb, 1, 1, nt)) {
        return;
    }
    const int      c = counter.download()[0];
    const unsigned u = ucounter.download()[0];
    Q4T_CHECK(c == n, "q4_atomic_add (int): %d, expected %d", c, n);
    Q4T_CHECK(u == 2u * (unsigned) n, "q4_atomic_add (unsigned): %u, expected %u", u, 2u * (unsigned) n);
    const std::vector<int> s = seen.download();
    const std::vector<int> ones(n, 1);
    q4t::check_ints<int>("q4_atomic_add: every old value once", s.data(), ones.data(), (size_t) n);
}

Q4T_CASE(layer_grid) {
    struct shape {
        unsigned gx, gy, gz, nt;
    };
    for (const shape & s : { shape{ 3, 5, 2, 64 }, shape{ 1, 1000, 1, 64 }, shape{ 2, 1, 300, 128 } }) {
        const size_t     total = (size_t) s.gx * s.gy * s.gz * s.nt;
        dev_buf<int>     out(4 * total);
        if (!q4t::launch_ok("q4tk_grid", q4tk_grid{ out.p }, s.gx, s.gy, s.gz, s.nt)) {
            return;
        }
        std::vector<int> want(4 * total);
        for (size_t lin = 0; lin < total; ++lin) {
            const size_t blk = lin / s.nt;
            want[4 * lin + 0] = (int) (blk % s.gx);
            want[4 * lin + 1] = (int) (blk / s.gx % s.gy);
            want[4 * lin + 2] = (int) (blk / ((size_t) s.gx * s.gy));
            want[4 * lin + 3] = (int) (s.gx + 1000 * s.gy + 1000000 * s.gz);
        }
        const std::vector<int> g = out.download();
        q4t::check_ints<int>("q4_item over a grid of " + std::to_string(s.gx) + " x " + std::to_string(s.gy) + " x " +
                                 std::to_string(s.gz),
                             g.data(), want.data(), want.size());
    }
}

// ----------------------------------------------------------------------------------------------------------------
// q4_canon.h on the host: the text of 5.3 and an independent formulation

Q4T_CASE(layer_canon) {
    q4t::rng r(31);
    int      bad = 0;
    for (int k = 0; k <= 5000; ++k) {
        bad += q4_seg_len(k) == q4c_seg_len(k) ? 0 : 1;
        const int l = q4c_seg_len(k);
        // the largest power of two <= 32 with 16 * l <= k, at least 1
        int want = 1;
        for (int p = 1; p <= 32; p *= 2) {
            if (16 * p <= k) {
                want = p;
            }
        }
        bad += l == want ? 0 : 1;
    }
    Q4T_CHECK(bad == 0, "q4_seg_len / q4c_seg_len: %d of 5001 lengths wrong", bad);

    std::vector<float> got, want;
    for (int t = 0; t < 20000; ++t) {
        float v[16];
        for (float & x : v) {
            x = mixed(r);
        }
        got.push_back(q4c_sum16(v));
        want.push_back((((v[0] + v[8]) + (v[4] + v[12])) + ((v[2] + v[10]) + (v[6] + v[14]))) +
                       (((v[1] + v[9]) + (v[5] + v[13])) + ((v[3] + v[11]) + (v[7] + v[15]))));
    }
    q4t::check_bits("q4c_sum16 = the formula of 5.3", got, want);

    // the dot order element by element: element e is in segment e / Lr, which is lane (e / Lr) % 16's
    got.clear(), want.clear();
    std::vector<float> gs, ws;
    for (const int k : { 1, 5, 16, 17, 100, 511, 512, 513, 4096, 4128, 5000 }) {
        const std::vector<float> a = q4t::normal_vec(r, (size_t) k), b = q4t::normal_vec(r, (size_t) k);
        const std::vector<float> ones(k, 1.0f);
        const int                lr = q4c_seg_len(k);
        float                    acc[16] = {};
        for (int e = 0; e < k; ++e) {
            acc[(e / lr) % 16] = q4x_fma(a[e], b[e], acc[(e / lr) % 16]);
        }
        got.push_back(q4c_dot16(a.data(), b.data(), k));
        want.push_back(q4c_sum16(acc));
        gs.push_back(q4c_vsum16(a.data(), k));
        ws.push_back(q4c_dot16(a.data(), ones.data(), k));  // a sum is a dot product with ones
    }
    q4t::check_bits("q4c_dot16 = the dot order element by element", got, want);
    q4t::check_bits("q4c_vsum16 = q4c_dot16 with ones", gs, ws);

    // block sums: groups of 16, then lane l sums groups l, l + 16, ... from +0
    got.clear(), want.clear();
    for (const int nt : { 64, 128, 256, 512, 1024 }) {
        const std::vector<float> v = q4t::normal_vec(r, (size_t) nt, 1000.0f);
        float                    s[16];
        for (int l = 0; l < 16; ++l) {
            s[l] = 0.0f;
            for (int g = l; g < nt / 16; g += 16) {
                s[l] = s[l] + q4c_sum16(&v[(size_t) 16 * g]);
            }
        }
        got.push_back(q4c_block_sum16(v.data(), nt));
        want.push_back(q4c_sum16(s));
    }
    q4t::check_bits("q4c_block_sum16 = its definition", got, want);

    // a stored row: q4c_gemv_row decodes with q4::dequantize_row (Q8_0, F16, F32 rows here)
    got.clear(), want.clear();
    const int                k = 4096;
    const std::vector<float> w = q4t::normal_vec(r, (size_t) k), x = q4t::normal_vec(r, (size_t) k);
    for (const uint32_t type : { (uint32_t) q4::T_Q8_0, (uint32_t) q4::T_F16, (uint32_t) q4::T_F32 }) {
        std::vector<uint8_t> row((size_t) k * 4);
        q4::quantize_row(type, w.data(), row.data(), k);
        std::vector<float> dec(k);
        q4::dequantize_row(type, row.data(), dec.data(), k);
        got.push_back(q4c_gemv_row(type, row.data(), x.data(), k));
        want.push_back(q4c_dot16(dec.data(), x.data(), k));
        float y = 0.0f;
        q4c_gemv(type, row.data(), (uint64_t) row.size(), 1, x.data(), k, &y);
        got.push_back(y);
        want.push_back(want.back());
    }
    q4t::check_bits("q4c_gemv_row = dequantize_row + q4c_dot16 (Q8_0, F16, F32)", got, want);
}

// ----------------------------------------------------------------------------------------------------------------
// the runtime (CUDA, HIP and the emulation; SYCL's runtime is the queue)

#if !defined(Q4_GPU_SYCL)
Q4T_CASE(layer_runtime) {
    int n_dev = 0;
    Q4G_CHECK(Q4G(GetDeviceCount)(&n_dev));
    Q4T_CHECK(n_dev >= 1, "no device");
    Q4T_CHECK(Q4G(SetDevice)(n_dev) != Q4G(Success), "selecting device %d of %d did not fail", n_dev, n_dev);
    (void) Q4G(GetLastError)();
    Q4G_CHECK(Q4G(SetDevice)(0));

    // memory: an allocation past the device's memory fails; the accounting
    size_t free0 = 0, total = 0;
    Q4G_CHECK(Q4G(MemGetInfo)(&free0, &total));
    void * big = nullptr;
    Q4T_CHECK(Q4G(Malloc)(&big, total + ((size_t) 1 << 20)) != Q4G(Success), "allocating more than the device has "
                                                                              "did not fail");
    (void) Q4G(GetLastError)();
#    if defined(Q4_GPU_EMU)
    {
        void * p = nullptr;
        Q4G_CHECK(Q4G(Malloc)(&p, (size_t) 3 << 20));
        size_t free1 = 0;
        Q4G_CHECK(Q4G(MemGetInfo)(&free1, &total));
        Q4T_CHECK(free1 == free0 - ((size_t) 3 << 20), "emulated free memory %zu after 3 MiB, expected %zu", free1,
                  free0 - ((size_t) 3 << 20));
        Q4G_CHECK(Q4G(Free)(p));
        Q4G_CHECK(Q4G(MemGetInfo)(&free1, &total));
        Q4T_CHECK(free1 == free0, "emulated free memory not restored: %zu, expected %zu", free1, free0);
    }
#    endif

    // mapped host memory: a kernel writes through the device alias, the host reads it
    {
        const int n    = 1024;
        void *    host = nullptr;
        void *    dev  = nullptr;
        Q4G_CHECK(q4g_malloc_host_mapped(&host, (size_t) n * 4 * sizeof(int)));
        Q4G_CHECK(q4g_host_device_ptr(&dev, host));
        int * h = (int *) host;
        for (int i = 0; i < n; ++i) {
            h[i] = i, h[n + i] = 3 * i, h[2 * n + i] = -i;
        }
        int * d = (int *) dev;
        if (q4t::launch_ok("q4tk_dp4a (mapped)", q4tk_dp4a{ d, d + n, d + 2 * n, d + 3 * n, n }, blocks_for(n, 256), 1,
                           1, 256)) {
            int bad = 0;
            for (int i = 0; i < n; ++i) {
                int s = h[2 * n + i];
                for (int byte = 0; byte < 4; ++byte) {
                    s += (int) (int8_t) (uint8_t) ((unsigned) h[i] >> (8 * byte)) *
                         (int) (int8_t) (uint8_t) ((unsigned) h[n + i] >> (8 * byte));
                }
                bad += h[3 * n + i] == s ? 0 : 1;
            }
            Q4T_CHECK(bad == 0, "mapped host memory: %d of %d results wrong", bad, n);
        }
        Q4G_CHECK(q4g_free_host(host));
    }

    // events
    {
        q4g_event_t e0, e1;
        Q4G_CHECK(Q4G(EventCreate)(&e0));
        Q4G_CHECK(Q4G(EventCreate)(&e1));
        Q4G_CHECK(Q4G(EventRecord)(e0, (q4g_stream_t) 0));
        Q4G_CHECK(Q4G(EventRecord)(e1, (q4g_stream_t) 0));
        Q4G_CHECK(Q4G(EventSynchronize)(e1));
        float ms = -1.0f;
        Q4G_CHECK(Q4G(EventElapsedTime)(&ms, e0, e1));
        Q4T_CHECK(ms >= 0.0f, "event time %g ms", (double) ms);
        Q4G_CHECK(Q4G(EventDestroy)(e0));
        Q4G_CHECK(Q4G(EventDestroy)(e1));
    }

    // a graph: copies in, a launch, a copy out, captured on a stream; nothing runs during the capture, and each
    // replay reads the host buffers as they are then (6.3: graph = eager)
    {
        const int      n     = 2048;
        const size_t   bytes = (size_t) n * sizeof(int);
        q4g_stream_t   s;
        Q4G_CHECK(Q4G(StreamCreate)(&s));
        void *pa = nullptr, *pb = nullptr, *pc = nullptr, *po = nullptr;
        Q4G_CHECK(q4g_malloc_host(&pa, bytes));
        Q4G_CHECK(q4g_malloc_host(&pb, bytes));
        Q4G_CHECK(q4g_malloc_host(&pc, bytes));
        Q4G_CHECK(q4g_malloc_host(&po, bytes));
        int *    ha = (int *) pa, *hb = (int *) pb, *hc = (int *) pc, *ho = (int *) po;
        q4t::rng r(37);
        for (int i = 0; i < n; ++i) {
            ha[i] = (int) r.u32(), hb[i] = (int) r.u32(), hc[i] = i, ho[i] = 0;
        }
        dev_buf<int> da(n), db(n), dc(n), dout(n);
        dout.fill_bytes(0);
        Q4G_CHECK(Q4G(StreamBeginCapture)(s, Q4G(StreamCaptureModeGlobal)));
        Q4G_CHECK(Q4G(MemcpyAsync)(da.p, ha, bytes, Q4G(MemcpyHostToDevice), s));
        Q4G_CHECK(Q4G(MemcpyAsync)(db.p, hb, bytes, Q4G(MemcpyHostToDevice), s));
        Q4G_CHECK(Q4G(MemcpyAsync)(dc.p, hc, bytes, Q4G(MemcpyHostToDevice), s));
        auto * kern = &q4t::q4t_entry<q4tk_dp4a>;
        Q4_LAUNCH(kern, dim3(blocks_for(n, 256)), dim3(256), 0, s, q4tk_dp4a{ da.p, db.p, dc.p, dout.p, n });
        Q4G_CHECK(Q4G(MemcpyAsync)(ho, dout.p, bytes, Q4G(MemcpyDeviceToHost), s));
        q4g_graph_t graph;
        Q4G_CHECK(Q4G(StreamEndCapture)(s, &graph));
        int ran = 0;
        for (int i = 0; i < n; ++i) {
            ran += ho[i] != 0 ? 1 : 0;
        }
        Q4T_CHECK(ran == 0, "%d results written during the capture", ran);
        q4g_graph_exec_t exec;
        Q4G_CHECK(q4g_graph_instantiate(&exec, graph));
        for (int replay = 0; replay < 2; ++replay) {
            if (replay == 1) {
                for (int i = 0; i < n; ++i) {
                    hc[i] = -7 * i;  // the second replay must see these
                }
            }
            Q4G_CHECK(Q4G(GraphLaunch)(exec, s));
            Q4G_CHECK(Q4G(StreamSynchronize)(s));
            int bad = 0;
            for (int i = 0; i < n; ++i) {
                int v = hc[i];
                for (int byte = 0; byte < 4; ++byte) {
                    v += (int) (int8_t) (uint8_t) ((unsigned) ha[i] >> (8 * byte)) *
                         (int) (int8_t) (uint8_t) ((unsigned) hb[i] >> (8 * byte));
                }
                bad += ho[i] == v ? 0 : 1;
            }
            Q4T_CHECK(bad == 0, "graph replay %d: %d of %d results wrong", replay, bad, n);
        }
        Q4G_CHECK(Q4G(GraphExecDestroy)(exec));
        Q4G_CHECK(Q4G(GraphDestroy)(graph));
        Q4G_CHECK(Q4G(StreamDestroy)(s));
        for (void * p : { pa, pb, pc, po }) {
            Q4G_CHECK(q4g_free_host(p));
        }
    }
}
#endif  // !Q4_GPU_SYCL

// ----------------------------------------------------------------------------------------------------------------
// rule breaks (the emulation's checks, 7.2)

#if defined(Q4_GPU_EMU)
namespace {

// the launch must fail, with `needle` in its message; then a valid launch must succeed again
template <class F>
void expect_rejected(const std::string & what, const F & f, unsigned gx, unsigned gy, unsigned gz, unsigned nt,
                     size_t lds, const char * needle) {
    const q4t::launch_result r  = q4t::launch(f, gx, gy, gz, nt, lds);
    const bool               ok = !r.ok && r.message.find(needle) != std::string::npos;
    q4t::record("rejected: " + what, "R", ok ? 0 : 1, 0, ok, r.ok ? std::string("the launch succeeded") : r.message);
    dev_buf<int> d(1);
    d.fill_bytes(0);
    const q4t::launch_result after = q4t::launch(q4tk_touch{ d.p }, 1, 1, 1, 64, 0);
    Q4T_CHECK(after.ok && d.download()[0] == 1, "a valid launch after '%s' failed: %s", what.c_str(),
              after.message.c_str());
}

}  // namespace

Q4T_CASE(layer_rules) {
    dev_buf<float>     out(2048);
    dev_buf<q4_mask_t> masks(2048);
    dev_buf<int>       touch(1);
    // R5: shuffles, ballots and barriers in divergent code
    expect_rejected("a shuffle in lane-divergent code (lanes return)", q4tk_bad_shfl_divergent{ out.p }, 2, 1, 1, 64,
                    0, "lane-divergent");
    expect_rejected("a shuffle by some lanes while the others reach the barrier", q4tk_bad_shfl_barrier{ out.p }, 2, 1,
                    1, 64, 0, "lane-divergent");
    expect_rejected("a ballot in lane-divergent code", q4tk_bad_ballot{ masks.p }, 1, 1, 1, 128, 0, "lane-divergent");
    expect_rejected("a barrier after some threads returned", q4tk_bad_barrier_return{ out.p }, 1, 1, 1, 64,
                    64 * sizeof(float), "divergent code");
    // R4: launch shapes; R3: group-local memory
    for (const unsigned nt : { 32u, 96u, 576u, 1024u, 2048u, 0u }) {  // 1024: above Q4_NT_MAX = 512
        expect_rejected("a work-group of " + std::to_string(nt) + " threads", q4tk_touch{ touch.p }, 1, 1, 1, nt, 0,
                        "multiple of 64");
    }
    {
        // the context check (q4g_check_kernel, 5.1): the emulated device runs Q4_NT_MAX threads, so a kernel launched
        // with 1024 is refused at context creation with its name, and one of 512 passes
        auto * k   = &q4t::q4t_entry<q4tk_touch>;
        bool   ok  = false;
        std::string msg;
        try {
            q4g_check_kernel(k, 1024, "q4tk_touch<1024>");
        } catch (const std::exception & ex) {
            msg = ex.what();
            ok  = msg.find("q4tk_touch<1024>") != std::string::npos;
        }
        q4t::record("rejected: q4g_check_kernel of a 1024-thread kernel", "R", ok ? 0 : 1, 0, ok, msg);
        bool fine = true;
        try {
            q4g_check_kernel(k, Q4_NT_MAX, "q4tk_touch<512>");
        } catch (const std::exception &) {
            fine = false;
        }
        Q4T_CHECK(fine, "q4g_check_kernel refused %d threads", Q4_NT_MAX);
    }
    expect_rejected("49168 bytes of group-local memory", q4tk_touch{ touch.p }, 1, 1, 1, 64, Q4_LDS_MAX + 16,
                    "48 KiB");
    expect_rejected("a grid with gy = 65536", q4tk_touch{ touch.p }, 1, 65536, 1, 64, 0, "grid out of range");
    expect_rejected("a grid with gz = 65536", q4tk_touch{ touch.p }, 1, 1, 65536, 64, 0, "grid out of range");
    expect_rejected("an empty grid", q4tk_touch{ touch.p }, 0, 1, 1, 64, 0, "grid out of range");
    {
        auto * k = &q4t::q4t_entry<q4tk_touch>;  // a 2-D work-group, which q4t::launch cannot express
        Q4_LAUNCH(k, dim3(1), dim3(64, 2, 1), 0, (q4g_stream_t) 0, q4tk_touch{ touch.p });
        const q4g_error_t e  = Q4G(GetLastError)();
        const bool        ok = e != Q4G(Success) && q4emu::last_message().find("1-D") != std::string::npos;
        q4t::record("rejected: a 2-D work-group of 64 x 2", "R", ok ? 0 : 1, 0, ok, q4emu::last_message());
    }
    // the largest valid shapes still run
    const q4t::launch_result r = q4t::launch(q4tk_touch{ touch.p }, 1, 1, 1, Q4_NT_MAX, Q4_LDS_MAX);
    Q4T_CHECK(r.ok, "%d threads with 48 KiB of group-local memory failed: %s", Q4_NT_MAX, r.message.c_str());
}

Q4T_CASE(layer_race) {
    const unsigned nt = 64, nb = 2;
    dev_buf<float> out(nt * nb);
    if (!q4t::launch_ok("q4tk_bad_race", q4tk_bad_race{ out.p }, nb, 1, 1, nt, nt * sizeof(float))) {
        return;
    }
    if (emu_threads()) {
        // the interleaving is the OS's: no fixed result; a ThreadSanitizer build reports the race here
        // (tools/qwen4/gpu_emu_tests.sh --only tsan)
        q4t::note("  (thread mode: the race ran; ThreadSanitizer reports it)\n");
        return;
    }
    const std::vector<float> g = out.download();
    int                      n_nan = 0;
    for (unsigned b = 0; b < nb; ++b) {
        for (unsigned t = 0; t + 1 < nt; ++t) {
            n_nan += std::isnan(g[b * nt + t]) ? 1 : 0;
        }
        Q4T_CHECK(g[b * nt + nt - 1] == 0.0f, "the last thread reads thread 0's slot, written before it ran");
    }
    const bool ok = n_nan == (int) ((nt - 1) * nb);
    q4t::record("a missing barrier reads the 0xff fill (NaN)", "R", ok ? 0 : 1, 0, ok,
                std::to_string(n_nan) + " of " + std::to_string((nt - 1) * nb) + " reads are NaN");
}
#endif  // Q4_GPU_EMU

int main(int argc, char ** argv) {
    std::string suite = std::string("test_layer [") + Q4_GPU_BACKEND;
    try {
        suite += " " + std::to_string(width()) + "]";
    } catch (const std::exception & e) {
        std::printf("test_layer: no device: %s\n", e.what());
        return 1;
    }
    return q4t::run(argc, argv, suite.c_str());
}
