// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
//
// tests/maya-core/gpu/test_guards.cpp - the guards in front of the tensor-core paths, each driven both ways under the
// CPU emulation (widths 16, 32 and 64; q4_gpu_test_guards_w<W>, a plain ctest program):
//
//   fitq_matrix_8bit   the 8-bit matrix path of the FITQ product: a device that has the instruction and passes the
//                      start-up self-check is admitted, and the product then launches the path's kernels; a device
//                      without the instruction, the switch off, and a self-check that finds a fault are each refused,
//                      and the product then launches none of them. Admitted or refused, the product's bits are the
//                      same: the path is integer-exact, so the guard can never change a result
//   dense_8bit         the same for the 8-bit tensor-core path of the 8-bit dense layers, against the general
//                      decode kernel of the same weights
//   sm75               the half-precision path of cards with the 16x8x8 matrix instruction: admitted after a
//                      self-check that passes; refused on a device without the instruction, with the switch off,
//                      after a failed allocation (for that start only) and after a self-check that finds a fault.
//                      Its kernels need the instruction, so the emulation holds the guard, not their arithmetic
//   fitq_fast_shapes   the FITQ fast product over a ladder of shapes from one 16x16 tile up, and steps of 1 to 33
//                      inputs: the general path equals the host reference bit for bit; the fast path gives the same
//                      bits twice and is either the general path's bits (a shape it left alone) or near them (a
//                      shape it took); the model's own shapes are taken
//
// The cases ask the guards through the entry points the kernel sources keep for tests (prepare with a mode and an
// injected fault, the "is it admitted" question, the launch counters) and never read a state number, so they hold
// whatever the guards look like inside. A path the emulation cannot run at a width prints that it was not run.

#include "../../../maya-core/gpu/q4g_ctx.cu"  // first: it defines the probe kernel of q4_gpu.h
#include "../../../maya-core/gpu/q4g_attn.cu"
#include "../../../maya-core/gpu/q4g_attn_fast.cu"
#include "../../../maya-core/gpu/q4g_decode.cu"
#include "../../../maya-core/gpu/q4g_elem.cu"
#include "../../../maya-core/gpu/q4g_gdn.cu"
#include "../../../maya-core/gpu/q4g_gdn_fast.cu"
#include "../../../maya-core/gpu/q4g_gemm_tc.cu"
#include "../../../maya-core/gpu/q4g_pf_tc.cu"
#include "../../../maya-core/gpu/q4g_attn_pf.cu"
#include "../../../maya-core/gpu/q4g_gemm.cu"
#include "../../../maya-core/gpu/q4g_gemvf.cu"
#include "../../../maya-core/gpu/q4g_gemvp.cu"
#include "../../../maya-core/gpu/q4g_gemv.cu"
#include "../../../maya-core/gpu/q4g_gemvx.cu"
#include "../../../maya-core/gpu/q4g_dec_mm.cu"
#include "../../../maya-core/gpu/q4g_hc.cu"
#include "../../../maya-core/gpu/q4g_head.cu"
#include "../../../maya-core/gpu/q4g_hcfast.cu"
#include "../../../maya-core/gpu/q4g_moe.cu"
#include "../../../maya-core/gpu/q4g_moefast.cu"
#include "../../../maya-core/gpu/q4g_norm.cu"
#include "../../../maya-core/gpu/q4g_ple.cu"
#include "../../../maya-core/gpu/q4g_qsa.cu"
#include "../../../maya-core/gpu/q4g_selftest.cu"
#include "../../../maya-core/gpu/q4g_pfil.cu"
#include "../../../maya-core/gpu/q4g_fitq.cu"
#include "../../../maya-core/gpu/q4g_w12.cu"
#include "../../../maya-core/gpu/q4g_w34.cu"
#include "../../../maya-core/gpu/q4g_w567.cu"
#include "../../../maya-core/gpu/q4g_backend.cu"

#include "q4_fitq.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

// ---- a synthetic FITQ matrix with 8-bit rows (the plain8 record): [out_signs | s_row | u8 rows] -----------------
struct synth {
    std::vector<uint8_t>  span;
    std::vector<uint32_t> in_signs;
    q4::fitq_matrix_desc  h{};
    q4_fitq_slice_desc    s{};
};

uint64_t up64(uint64_t n) { return (n + 63ull) & ~63ull; }

synth make_plain8(q4t::rng & r, int32_t K, int32_t N, int32_t rot_in, int32_t rot_out) {
    synth          o;
    const uint64_t os = rot_out > 1 ? ((uint64_t) N + 31) / 32 * 4 : 0;
    const uint64_t off_sr = os > 0 ? up64(os) : 0, off_w = up64(off_sr + (uint64_t) N * 2);
    o.span.assign((size_t) (off_w + (uint64_t) N * K), 0);
    for (uint64_t i = 0; i < os / 4; ++i) {
        const uint32_t v = r.u32();
        std::memcpy(o.span.data() + i * 4, &v, 4);
    }
    for (int32_t i = 0; i < N; ++i) {
        const uint16_t v = q4::fp32_to_fp16(0.01f + 0.15f * std::fabs(r.uniform()));
        std::memcpy(o.span.data() + off_sr + (uint64_t) i * 2, &v, 2);
    }
    for (uint64_t i = 0; i < (uint64_t) N * K; ++i) {
        o.span[(size_t) (off_w + i)] = (uint8_t) (r.u32() & 0xFFu);
    }
    if (rot_in > 1) {
        o.in_signs.resize((size_t) ((K + 31) / 32));
        for (uint32_t & w : o.in_signs) {
            w = r.u32();
        }
    }
    o.h.code          = q4::FITQ_PLAIN8;
    o.h.rot_in        = rot_in;
    o.h.rot_out       = rot_out;
    o.h.n_in          = K;
    o.h.n_out         = N;
    o.h.raw_n_out     = N;
    o.h.unit          = 1.0f;
    o.h.centre256     = 32768;
    o.h.span_base     = o.span.data();
    o.h.span_bytes    = o.span.size();
    o.h.off_streams   = off_w;
    o.h.off_s_row     = off_sr;
    o.h.off_out_signs = os > 0 ? 0 : UINT64_MAX;
    o.h.streams       = o.span.data() + off_w;
    o.h.streams_bytes = (uint64_t) N * K;
    o.h.s_row         = reinterpret_cast<const uint16_t *>(o.span.data() + off_sr);
    o.h.out_signs     = os > 0 ? reinterpret_cast<const uint32_t *>(o.span.data()) : nullptr;
    o.h.in_signs      = o.in_signs.empty() ? nullptr : o.in_signs.data();
    o.s.off_streams   = off_w;
    o.s.off_s_row     = off_sr;
    o.s.off_out_signs = o.h.off_out_signs;
    o.s.unit          = 1.0f;
    o.s.centre256     = 32768;
    o.s.rot_in        = rot_in;
    o.s.rot_out       = rot_out;
    o.s.raw_n_out     = N;
    o.s.row_block     = 0;
    o.s.code          = q4::FITQ_PLAIN8;
    return o;
}

// the matrix on the device, and one product of it
struct on_dev {
    q4t::dev_buf<uint8_t>            span;
    q4t::dev_buf<uint32_t>           signs;
    q4t::dev_buf<q4_fitq_slice_desc> desc;
    q4t::dev_buf<float>              scratch;
    int32_t                          K, N, rot_in, rot_out;
    explicit on_dev(const synth & m)
        : span(m.span), signs(m.in_signs.empty() ? std::vector<uint32_t>(1, 0u) : m.in_signs),
          desc(std::vector<q4_fitq_slice_desc>{[&] {
              q4_fitq_slice_desc d = m.s;
              return d;
          }()}),
          scratch(std::vector<float>((size_t) 1 << 19, 0.0f)), K((int32_t) m.h.n_in), N((int32_t) m.h.n_out),
          rot_in(m.h.rot_in), rot_out(m.h.rot_out) {
        std::vector<q4_fitq_slice_desc> d{m.s};
        d[0].in_signs = m.in_signs.empty() ? nullptr : signs.p;
        desc.upload(d);
    }
    std::vector<float> mm(const std::vector<float> & x, int32_t T, const q4_gpu_caps * caps, bool fast) {
        q4t::dev_buf<float> dx(x), dy((size_t) T * (size_t) N);
        q4a_mm              a{};
        a.w.type         = q4::T_FITQ;
        a.w.n_in         = K;
        a.w.n_out        = N;
        a.w.data         = span.p;
        a.w.fitq         = desc.p;
        a.w.fitq_rot_in  = rot_in;
        a.w.fitq_rot_out = rot_out;
        a.x              = dx.p;
        a.ldx            = K;
        a.y              = dy.p;
        a.ldy            = N;
        a.T              = T;
        q4g_fitq_mm(nullptr, a, scratch.p, (uint64_t) scratch.n, caps, fast);
        Q4G_CHECK(Q4G(DeviceSynchronize)());
        return dy.download();
    }
};

std::vector<float> inputs(q4t::rng & r, size_t n) {
    std::vector<float> x(n);
    for (float & v : x) {
        v = r.uniform();
    }
    return x;
}

bool same(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

double rel(const std::vector<float> & y, const std::vector<float> & ref) {
    double d2 = 0, r2 = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        d2 += ((double) y[i] - ref[i]) * ((double) y[i] - ref[i]);
        r2 += (double) ref[i] * ref[i];
    }
    return std::sqrt(d2 / std::max(r2, 1e-30));
}

[[maybe_unused]] q4_gpu_caps caps_with_8bit_tc() {  // only emulation widths with the matrix instruction
    q4_gpu_caps c{};
    c.n_cu           = 80;
    c.warp           = Q4_WARP;  // (the sub-group width of this build)
    c.cc             = 86;
    c.cc_major       = 8;
    c.cc_minor       = 6;
    c.smem_per_block = 49152;
    c.smem_per_sm    = 98304;
    c.smem_optin     = 49152;
    c.l2_bytes       = 4u << 20;
    c.has_sm80_mma   = true;
    return c;
}

q4_gpu_caps caps_without_tc() {  // a device with no matrix instruction of the 8-bit kind
    q4_gpu_caps c{};
    c.n_cu           = 80;
    c.warp           = Q4_WARP;  // (the sub-group width of this build)
    c.cc             = 70;
    c.cc_major       = 7;
    c.smem_per_block = 49152;
    c.smem_per_sm    = 98304;
    c.smem_optin     = 49152;
    c.l2_bytes       = 4u << 20;
    return c;
}

Q4T_CASE(fitq_matrix_8bit) {
#if Q4K_FITQ_IMMA_HOST_ENABLED
    q4t::rng r(0x6A7D0001ull);
    const synth              m = make_plain8(r, 256, 128, 256, 128);
    on_dev                   d(m);
    const int32_t            T = 4;
    const std::vector<float> x = inputs(r, (size_t) T * 256);

    // refused: a device without the instruction, whatever the switch asks
    q4_gpu_caps none = caps_without_tc();
    q4g_fitq_prepare_imma_mode(&none, q4g_fitq_imma_mode::auto_mode, false);
    Q4T_CHECK(!q4g_fitq_has_imma(nullptr, &none), "a device without the instruction is refused");
    q4g_fitq_prepare_imma_mode(&none, q4g_fitq_imma_mode::on, false);
    Q4T_CHECK(!q4g_fitq_has_imma(nullptr, &none), "a device without the instruction is refused with the switch on too");
    uint64_t                 c0    = q4g_fitq_imma_launch_count();
    const std::vector<float> y_gen = d.mm(x, T, &none, true);
    Q4T_CHECK(q4g_fitq_imma_launch_count() == c0, "a refused device launches none of the path's kernels");

    // admitted: the instruction, and a self-check that passes
    q4_gpu_caps ok = caps_with_8bit_tc();
    q4g_fitq_prepare_imma_mode(&ok, q4g_fitq_imma_mode::auto_mode, false);
    Q4T_CHECK(q4g_fitq_has_imma(nullptr, &ok), "a device with the instruction is admitted after its self-check");
    c0                             = q4g_fitq_imma_launch_count();
    const std::vector<float> y_tc  = d.mm(x, T, &ok, true);
    Q4T_CHECK(q4g_fitq_imma_launch_count() > c0, "an admitted device runs the product on the path's kernels");
    q4t::check_bits("fitq_8bit_admitted_vs_refused", y_tc.data(), y_gen.data(), y_gen.size());

    // refused: the switch off
    q4_gpu_caps off = caps_with_8bit_tc();
    q4g_fitq_prepare_imma_mode(&off, q4g_fitq_imma_mode::off, false);
    Q4T_CHECK(!q4g_fitq_has_imma(nullptr, &off), "the switch off is refused");
    c0                             = q4g_fitq_imma_launch_count();
    const std::vector<float> y_off = d.mm(x, T, &off, true);
    Q4T_CHECK(q4g_fitq_imma_launch_count() == c0, "with the switch off the product launches none of the path's kernels");
    q4t::check_bits("fitq_8bit_off_vs_refused", y_off.data(), y_gen.data(), y_gen.size());

    // refused: a self-check that finds a fault, also when the switch says on (last: the verdict is kept for the device)
    q4_gpu_caps bad = caps_with_8bit_tc();
    q4g_fitq_prepare_imma_mode(&bad, q4g_fitq_imma_mode::on, /*inject_fault=*/true);
    Q4T_CHECK(!q4g_fitq_has_imma(nullptr, &bad), "a self-check that finds a fault is refused");
    c0                             = q4g_fitq_imma_launch_count();
    const std::vector<float> y_bad = d.mm(x, T, &bad, true);
    Q4T_CHECK(q4g_fitq_imma_launch_count() == c0, "after a failed self-check the product launches none of the path's kernels");
    q4t::check_bits("fitq_8bit_fault_vs_refused", y_bad.data(), y_gen.data(), y_gen.size());
#else
    std::printf("  fitq_matrix_8bit: not run: the emulation does not hold this path at this width\n");
#endif
}

Q4T_CASE(dense_8bit) {
#if Q4K_I8G128_IMMA_HOST_ENABLED
    q4t::rng      r(0x6A7D0002ull);
    const int32_t K = 256, N = 128, T = 4;
    uint64_t      rng = 0xD8D8D8D801ull;
    std::vector<uint8_t> hw;
    uint64_t             rb = 0;
    q4k_i8_imma_chk::fill_i8g128_rows(rng, N, K, hw, rb);
    const std::vector<float> hx = inputs(r, (size_t) T * K);
    q4t::dev_buf<uint8_t>    dw(hw), dxq((size_t) T * (size_t) rb);
    q4t::dev_buf<float>      dx(hx), dy((size_t) T * N);
    q4g_quant_i8g128(nullptr, dx.p, K, T, K, dxq.p);
    q4a_mm a{};
    a.w.data      = dw.p;
    a.w.type      = q4::T_I8G128;
    a.w.n_in      = K;
    a.w.n_out     = N;
    a.w.row_bytes = rb;
    a.x           = dx.p;
    a.ldx         = K;
    a.y           = dy.p;
    a.ldy         = N;
    a.T           = T;
    // the general decode kernel: what a refused device runs
    q4g_dec_i8g128(nullptr, a, dxq.p, 80);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
    const std::vector<float> y_gen = dy.download();

    q4g_i8g128_imma_test_reset();
    q4_gpu_caps none = caps_without_tc();
    q4g_i8g128_imma_test_prepare_mode(&none, "auto", false, false);
    Q4T_CHECK(!q4g_i8g128_imma_ready(nullptr, &none), "a device without the instruction is refused");
    q4g_i8g128_imma_test_prepare_mode(&none, "on", false, false);
    Q4T_CHECK(!q4g_i8g128_imma_ready(nullptr, &none), "a device without the instruction is refused with the switch on too");

    q4_gpu_caps off = caps_with_8bit_tc();
    q4g_i8g128_imma_test_prepare_mode(&off, "off", false, false);
    Q4T_CHECK(!q4g_i8g128_imma_ready(nullptr, &off), "the switch off is refused");

    q4_gpu_caps oom = caps_with_8bit_tc();
    q4g_i8g128_imma_test_prepare_mode(&oom, "auto", false, /*inject_alloc_fail=*/true);
    Q4T_CHECK(!q4g_i8g128_imma_ready(nullptr, &oom), "a self-check that could not get its memory is refused");

    q4_gpu_caps ok = caps_with_8bit_tc();
    q4g_i8g128_imma_test_prepare_mode(&ok, "auto", false, false);
    Q4T_CHECK(q4g_i8g128_imma_ready(nullptr, &ok), "a device with the instruction is admitted after its self-check "
              "(the failed allocation before it left no verdict behind)");
    const uint64_t c0 = q4g_i8g128_imma_launch_count();
    q4g_i8g128_imma_mm(nullptr, a, dxq.p, &ok);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
    Q4T_CHECK(q4g_i8g128_imma_launch_count() > c0, "an admitted device runs the product on the path's kernels");
    const std::vector<float> y_tc = dy.download();
    q4t::check_bits("dense_8bit_admitted_vs_general", y_tc.data(), y_gen.data(), y_gen.size());

    q4g_i8g128_imma_test_reset();
    q4_gpu_caps bad = caps_with_8bit_tc();
    q4g_i8g128_imma_test_prepare_mode(&bad, "on", /*inject_fault=*/true, false);
    Q4T_CHECK(!q4g_i8g128_imma_ready(nullptr, &bad), "a self-check that finds a fault is refused, switch on or not");
    q4g_i8g128_imma_test_reset();
#else
    std::printf("  dense_8bit: not run: the emulation does not hold this path at this width\n");
#endif
}

Q4T_CASE(sm75) {
#if defined(Q4_GPU_EMU)
    auto with_1688 = [] {
        q4_gpu_caps c{};
        c.cc           = 75;
        c.cc_major     = 7;
        c.cc_minor     = 5;
        c.has_hmma1688 = true;
        return c;
    };
    q4g_sm75_tc_test_reset();
    q4_gpu_caps other = caps_without_tc();  // (another matrix instruction, not this one)
    other.has_hmma884 = true;
    q4g_sm75_tc_test_prepare(&other, "auto");
    Q4T_CHECK(!q4k_sm75_chk::ready_cur(), "a device without the instruction is refused");
    q4g_sm75_tc_test_prepare(&other, "on");
    Q4T_CHECK(!q4k_sm75_chk::ready_cur(), "a device without the instruction is refused with the switch on too");

    q4g_sm75_tc_test_reset();
    q4_gpu_caps c = with_1688();
    q4g_sm75_tc_test_prepare(&c, "off");
    Q4T_CHECK(!q4k_sm75_chk::ready_cur(), "the switch off is refused");

    q4g_sm75_tc_test_reset();
    c = with_1688();
    q4g_sm75_tc_test_prepare(&c, "auto", false, /*inject_alloc_fail=*/true);
    Q4T_CHECK(!q4k_sm75_chk::ready_cur(), "a self-check that could not get its memory is refused");
    c = with_1688();
    q4g_sm75_tc_test_prepare(&c, "auto");
    Q4T_CHECK(q4k_sm75_chk::ready_cur(), "a device with the instruction is admitted after its self-check (the failed "
              "allocation before it left no verdict behind)");

    q4g_sm75_tc_test_reset();
    c = with_1688();
    q4g_sm75_tc_test_prepare(&c, "on", /*inject_fault=*/true);
    Q4T_CHECK(!q4k_sm75_chk::ready_cur(), "a self-check that finds a fault is refused, switch on or not");
    q4g_sm75_tc_test_reset();
#endif
}

Q4T_CASE(fitq_fast_shapes) {
    q4t::rng r(0x6A7D0004ull);
    struct shape {
        int32_t K, N, rot_in, rot_out;
        bool    model;  // a shape of the kind real checkpoints have: the fast path must take it
    };
    const shape shapes[] = {
        {16, 16, 1, 1, false},    {16, 32, 16, 16, false},   {32, 16, 32, 16, false},  {32, 48, 32, 16, false},
        {48, 64, 16, 16, false},  {64, 32, 64, 16, false},   {64, 64, 64, 64, false},  {64, 128, 64, 32, false},
        {128, 64, 128, 64, false}, {256, 128, 256, 128, true}, {512, 128, 512, 128, true},
    };
    q4_gpu_caps caps = caps_without_tc();
    int         taken = 0, left = 0;
    for (const shape & sh : shapes) {
        const synth m = make_plain8(r, sh.K, sh.N, sh.rot_in, sh.rot_out);
        on_dev      d(m);
        for (int32_t T : {1, 8, 9, 12, 33}) {
            const std::vector<float> x = inputs(r, (size_t) T * (size_t) sh.K);
            std::vector<float>       ref((size_t) T * (size_t) sh.N, 0.0f);
            q4::fitq_matmul_f32(nullptr, m.h, x.data(), sh.K, T, ref.data(), sh.N);
            const std::vector<float> gen = d.mm(x, T, &caps, false);
            char                     what[96];
            std::snprintf(what, sizeof what, "general_%dx%d_rot%d_%d_T%d", sh.K, sh.N, sh.rot_in, sh.rot_out, T);
            q4t::check_bits(what, gen.data(), ref.data(), ref.size());
            const std::vector<float> f1 = d.mm(x, T, &caps, true), f2 = d.mm(x, T, &caps, true);
            Q4T_CHECK(same(f1, f2), "the fast product gives the same bits twice");
            const bool is_gen = same(f1, ref);
            const double dist = rel(f1, ref);
            if (!is_gen && !(dist <= 0.1)) {
                std::printf("  %dx%d rot %d/%d, %d inputs: the fast product is %.3g away from the general path\n", sh.K,
                            sh.N, sh.rot_in, sh.rot_out, T, dist);
            }
            Q4T_CHECK(is_gen || dist <= 0.1, "the fast product is the general path's bits or near them");
            (is_gen ? left : taken) += 1;
            if (sh.model && T > 1) {
                Q4T_CHECK(!is_gen, "a shape real checkpoints have is taken by the fast path");
            }
        }
    }
    std::printf("  fitq_fast_shapes: %d products taken by the fast path, %d left to the general path\n", taken, left);
    Q4T_CHECK(taken > 0, "the fast path takes at least the model's own shapes");
}

}  // namespace

int main(int argc, char ** argv) {
    q4g_fitq_check();
    return q4t::run(argc, argv, "guards");
}
