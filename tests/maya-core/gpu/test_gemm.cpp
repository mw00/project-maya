// Project Maya - qwen4moe
//
// test_gemm.cpp - the GEMM kernels, T > 8 (gpu/q4k_gemm.h; docs/maya-core/GPU_DESIGN.md 4.3, row G4 of section 8):
//   canonical   every weight type of Q4_WTYPES, the edge lengths of 7.3, n_out across the tile edges, T = 9, 17, 65
//               and 600: bit for bit q4c_gemv_row (q4_canon.h), class B, and bit for bit the GEMV kernel's own column
//               for the same token (q4g_gemv / q4s_gemv run with T = 1); nothing outside the T columns and the n_out
//               rows written
//   epilogues   scale, col (per launch column), scale_silu_lo with and without y2, the cols gather / scatter and the
//               F8_E4M3 tensor scale: B against the CPU twin of the epilogue (q4x_silu) on q4c_gemv_row
//   reference   the reference's matmul dumps (q4_ref.cpp:739) on the tiny models: attn_gated -> attn_output,
//               final_output -> linear_attn_out, ffn_swiglu -> ffn_shexp, result_norm -> result_output; P(1e-6)
//               against the dump, B against q4c_gemv_row
//   fast_f16    the F16 fast path against the canonical path, class F(2e-3) (N), on ordinary inputs and on inputs with
//               a wide dynamic range (which the per-column power-of-two scale exists for)
//   mma         the matrix-unit entry (the vendor bodies of gpu/q4k_mma_nv.h, gpu/q4k_mma_amd.h, sycl/q4s_xmx.h; the
//               F16 twin where the target has none) against the canonical path, class F(2e-3), and nothing outside
//   launcher    refusals (q4a_check_gemm) and the context check of every instance
//   bench       with Q4_GEMM_BENCH=1 only: time per call, GB/s of the weight bytes and TFLOP/s at the real model's
//               prompt shapes (GPU_DESIGN 2.3: the expert FFN, the q / k / v and output projections; the head at
//               T = 32), T = 32, 128 and 512, the launches queued back to back and timed to the device's completion
//
// One source for every backend: built as the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W),
// for a GPU (nvcc -x cu / hipcc), and included by tests/maya-core/sycl/test_gemm_sycl.cpp for SYCL. Run from the
// repository root (or set Q4_TINY_DIR). The documented tiny-model command (make_tiny_gguf.py --variant all, no
// --quantize) writes the four base models the reference case needs, so a missing one fails unless Q4_TINY_OPTIONAL=1;
// the 15 quantised copies of q4tiny-wide need --quantize and are checked when present, skipped with a note otherwise.

#include "gpu/q4k_gemm.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    if !defined(Q4T_LINKED_LAUNCHERS)
#        include "../../../maya-core/sycl/q4s_gemm.cpp"
#        include "../../../maya-core/sycl/q4s_gemv.cpp"  // the canonical GEMV's column, for the cross-check
#    else
#        include "gpu/q4k_gemv.h"
#    endif
#elif defined(Q4_TEST_METAL)  // tests/maya-core/metal/test_gemm_metal.cpp: the Metal launchers
#    include "metal/q4t_metal.h"
#else
#    include "../../../maya-core/gpu/q4g_gemm.cu"
#    include "../../../maya-core/gpu/q4g_gemv.cu"  // the canonical GEMV's column, for the cross-check
#endif

#include "q4_canon.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_ref.h"
#include "q4_test_util.h"

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {

// ----------------------------------------------------------------------------------------------------------------
// the backend: one launcher call, synchronous

void sync_dev() {
#if defined(Q4_GPU_SYCL)
    q4t::queue().wait_and_throw();
#else
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void gemm(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_gemm(q4t::queue(), a);
#else
    q4g_gemm((q4g_stream_t) 0, a);
#endif
    sync_dev();
}

void gemm_f16(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_gemm_f16(q4t::queue(), a);
#else
    q4g_gemm_f16((q4g_stream_t) 0, a);
#endif
    sync_dev();
}

void gemm_mma(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_gemm_mma(q4t::queue(), a);
#else
    q4g_gemm_mma((q4g_stream_t) 0, a);
#endif
    sync_dev();
}

void gemv(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_gemv(q4t::queue(), a);
#else
    q4g_gemv((q4g_stream_t) 0, a);
#endif
    sync_dev();
}

const char * tname(uint32_t t) {
    return q4::type_name(t);
}

// Under AddressSanitizer the emulation runs every GPU thread as an OS thread (about 50 times slower): the cases then
// take one length per type and T = 9 and 17. Q4_TEST_LIGHT=1 asks for the same anywhere.
bool light() {
#if defined(__SANITIZE_ADDRESS__)
    return true;
#else
    const char * e = std::getenv("Q4_TEST_LIGHT");
    return e && std::strcmp(e, "1") == 0;
#endif
}

std::vector<uint32_t> all_types() {
    std::vector<uint32_t> v;
#define Q4_CASE(T) v.push_back(q4::T_##T);
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
    return v;
}

int block_of(uint32_t t) {
    int qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    return qk;
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}

// a random FP16 scale of moderate size (2^-8 .. 2^-4, either sign)
uint16_t sane_f16(q4t::rng & r) {
    return (uint16_t) (((r.u32() & 1u) << 15) | ((uint32_t) (7 + r.range(0, 3)) << 10) | (r.u32() & 0x3ffu));
}

// the FP16 fields of a block (q4k_decode.h's layouts)
std::vector<int> f16_fields(uint32_t t) {
    switch (t) {
        case q4::T_Q4_1: case q4::T_Q5_1: case q4::T_Q4_K: case q4::T_Q5_K: return {0, 2};
        case q4::T_Q2_K: return {80, 82};
        case q4::T_Q3_K: return {108};
        case q4::T_Q6_K: return {208};
        case q4::T_Q4_0: case q4::T_Q5_0: case q4::T_Q8_0: case q4::T_IQ4_NL: case q4::T_IQ2_XXS: case q4::T_IQ2_XS:
        case q4::T_IQ2_S: case q4::T_IQ3_XXS: case q4::T_IQ3_S: case q4::T_IQ1_S: case q4::T_IQ4_XS: return {0};
        default: return {};
    }
}

// n_rows rows of n_in values of type t: random codes with finite, moderate scales (no NaN or infinity)
std::vector<uint8_t> sane_weight(q4t::rng & r, uint32_t t, int64_t n_in, int64_t n_rows) {
    const uint64_t       rb = q4::row_bytes(t, n_in);
    std::vector<uint8_t> b((size_t) (rb * (uint64_t) n_rows));
    const int            qk = block_of(t);
    if (qk == 1) {
        const int64_t n = n_in * n_rows;
        for (int64_t i = 0; i < n; ++i) {
            const float v = r.normal() * 0.1f;
            if (t == q4::T_F32) {
                std::memcpy(b.data() + 4 * i, &v, 4);
            } else if (t == q4::T_F16) {
                put16(b.data() + 2 * i, q4::fp32_to_fp16(v));
            } else if (t == q4::T_BF16) {
                put16(b.data() + 2 * i, q4::fp32_to_bf16(v));
            } else {
                b[(size_t) i] = q4::fp32_to_e4m3(v * 5.0f);
            }
        }
        return b;
    }
    for (auto & x : b) {
        x = (uint8_t) r.u32();
    }
    int bytes = 0;
    q4d_block_of(t, bytes, bytes);
    const size_t nb = b.size() / (size_t) bytes;
    for (size_t k = 0; k < nb; ++k) {
        uint8_t * blk = b.data() + k * (size_t) bytes;
        for (int off : f16_fields(t)) {
            put16(blk + off, sane_f16(r));
        }
        if (t == q4::T_IQ1_M) {  // the FP16 scale is the top nibbles of the four 16-bit words at 48 .. 55
            const uint16_t h = sane_f16(r);
            for (int q = 0; q < 4; ++q) {
                blk[48 + 2 * q + 1] = (uint8_t) ((blk[48 + 2 * q + 1] & 0x0f) | (((h >> (4 * q)) & 15) << 4));
            }
        }
        if (t == q4::T_MXFP4) {
            blk[0] = (uint8_t) (118 + r.range(0, 6));
        }
        if (t == q4::T_NVFP4) {
            for (int q = 0; q < 4; ++q) {
                blk[q] = (uint8_t) (0x28 + r.range(0, 15));
            }
        }
    }
    return b;
}

// one weight on the device, with its host bytes
struct dev_weight {
    std::vector<uint8_t>  host;
    q4t::dev_buf<uint8_t> dev;
    q4_wdesc              w;

    dev_weight(uint32_t t, int64_t n_in, int64_t n_out, std::vector<uint8_t> bytes)
        : host(std::move(bytes)), dev(host.size() ? host.size() : 1) {
        dev.upload(host);
        w.type      = t;
        w.n_in      = (int32_t) n_in;
        w.n_out     = (int32_t) n_out;
        w.row_bytes = q4::row_bytes(t, n_in);
        w.data      = dev.p;
    }

    const uint8_t * row(int64_t r) const { return host.data() + (uint64_t) r * w.row_bytes; }
};

const float k_sentinel = -12345.5f;

// the CPU twin of the epilogue (q4k_mm_store) on the canonical dot v: writes into y / y2 (host arrays)
void twin_store(const q4a_mm & a, const float * col_scale, int r, int t, float v, std::vector<float> & y,
                std::vector<float> & y2, const int32_t * cols) {
    const int ct = cols != nullptr ? cols[t] : t;
    if (a.w.type == q4::T_F8_E4M3) {
        v = v * a.w.scale;
    }
    if (a.epi == q4_epi_scale) {
        v = v * a.alpha;
    } else if (a.epi == q4_epi_col) {
        v = v * col_scale[t];  // q4a_mm.h: col_scale[t], t the launch column
    } else if (a.epi == q4_epi_scale_silu_lo) {
        v = v * a.alpha;
        if (r < a.n_lo) {
            v = q4x_silu(v);
        } else if (a.y2 != nullptr) {
            y2[(size_t) ct * a.ldy2 + (r - a.n_lo)] = v;
            return;
        }
    }
    y[(size_t) ct * a.ldy + r] = v;
}

// the lengths of 7.3 that reach every segment length of the type, and the two of them that the default run keeps
// (the emulation is about three orders of magnitude slower than a device)
std::vector<int64_t> lengths_of(int qk) {
    switch (qk) {
        case 1: return {1, 15, 16, 17, 33, 96, 513, 1000, 4128};  // 513, 1000: L 32 with a short last segment
        case 32: return {32, 96, 4128};
        case 64: return {64, 192, 4160};
        default: return {256, 768, 4352};
    }
}

// the T values of a length: the tile edge and one more, 65 for the medium rows
std::vector<int> t_values(int64_t n_in) {
    if (light()) {
        return {9, 17};
    }
    return n_in > 128 && n_in <= 520 ? std::vector<int>{9, 65} : std::vector<int>{9, 17};
}

// ----------------------------------------------------------------------------------------------------------------
// canonical: every type, the edge lengths, T across the tile edges, and the GEMV's own column

Q4T_CASE(canonical) {
    q4t::rng r(0x6e3e0001);
    const int64_t n_outs[] = {17, 33, 5};
    for (uint32_t t : all_types()) {
        size_t      bad = 0, n = 0, bad_g = 0, n_g = 0;
        std::string ex;
        const int   qk = block_of(t);
        const auto  ls = lengths_of(qk);
        // the lengths the run keeps: one under ASan, else the edges of the type and the short-tail ones
        std::vector<int64_t> use;
        if (light()) {
            use = {ls[0]};
        } else if (qk == 1) {
            use = {1, 17, 513, 4128};
        } else {
            use = {ls[0], ls[ls.size() - 1]};
        }
        int k = 0;
        for (int64_t n_in : use) {
            const int64_t n_out = n_outs[(size_t) k++ % 3];
            dev_weight    W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
            const int64_t ldx = n_in + 3, ldy = n_out + 2;
            int           tmax = 0;
            for (int T : t_values(n_in)) {
                tmax = T > tmax ? T : tmax;
            }
            const std::vector<float> xh = q4t::normal_vec(r, (size_t) (tmax * ldx));
            q4t::dev_buf<float>      x(xh), y((size_t) (tmax * ldy));
            // the CPU twin: every row with every column
            std::vector<float> want((size_t) (tmax * ldy), k_sentinel);
            for (int c = 0; c < tmax; ++c) {
                for (int64_t o = 0; o < n_out; ++o) {
                    want[(size_t) (c * ldy + o)] = q4c_gemv_row(t, W.row(o), xh.data() + c * ldx, n_in);
                }
            }
            for (int T : t_values(n_in)) {
                y.upload(std::vector<float>(y.n, k_sentinel));
                q4a_mm a{};
                a.w   = W.w;
                a.x   = x.p;
                a.ldx = (int32_t) ldx;
                a.y   = y.p;
                a.ldy = (int32_t) ldy;
                a.T   = T;
                gemm(a);
                const std::vector<float> got = y.download();
                for (int c = 0; c < tmax; ++c) {
                    for (int64_t o = 0; o < ldy; ++o) {
                        const size_t i  = (size_t) (c * ldy + o);
                        const float  wv = c < T && o < n_out ? want[i] : k_sentinel;
                        ++n;
                        if (!q4t::same_bits(got[i], wv)) {
                            if (bad++ == 0) {
                                char b[160];
                                std::snprintf(b, sizeof b, "n_in %" PRId64 " T %d col %d row %" PRId64 ": %.9g want %.9g",
                                              n_in, T, c, o, got[i], wv);
                                ex = b;
                            }
                        }
                    }
                }
            }
            // the GEMV kernel's own column, token by token, against the GEMM's column: the same weight, the same x row
            {
                q4t::dev_buf<float> yg((size_t) ldy);
                const int           T = tmax;
                q4a_mm              a{};
                a.w   = W.w;
                a.x   = x.p;
                a.ldx = (int32_t) ldx;
                a.y   = y.p;
                a.ldy = (int32_t) ldy;
                a.T   = T;
                gemm(a);
                const std::vector<float> got = y.download();
                q4a_mm                   g   = a;
                g.y                          = yg.p;
                g.T                          = 1;
                for (int c = 0; c < T; c += (T > 70 ? 29 : 1)) {
                    g.x = x.p + (int64_t) c * ldx;
                    gemv(g);
                    const std::vector<float> gc = yg.download();
                    for (int64_t o = 0; o < n_out; ++o) {
                        ++n_g;
                        if (!q4t::same_bits(gc[(size_t) o], got[(size_t) (c * ldy + o)]) && bad_g++ == 0) {
                            char b[160];
                            std::snprintf(b, sizeof b, "n_in %" PRId64 " T %d col %d row %" PRId64 ": gemm %.9g gemv %.9g",
                                          n_in, T, c, o, got[(size_t) (c * ldy + o)], gc[(size_t) o]);
                            ex = ex.empty() ? b : ex;
                        }
                    }
                }
            }
        }
        // the design's largest batch, T = 600, on the type's shortest row and a single tile of rows
        if (!light()) {
            const int64_t n_in = qk == 1 ? 96 : qk, n_out = 5, ldx = n_in, ldy = n_out, T = 600;
            dev_weight    W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
            const std::vector<float> xh = q4t::normal_vec(r, (size_t) (T * ldx));
            q4t::dev_buf<float>      x(xh), y((size_t) (T * ldy));
            y.upload(std::vector<float>(y.n, k_sentinel));
            q4a_mm a{};
            a.w   = W.w;
            a.x   = x.p;
            a.ldx = (int32_t) ldx;
            a.y   = y.p;
            a.ldy = (int32_t) ldy;
            a.T   = T;
            gemm(a);
            const std::vector<float> got = y.download();
            q4t::dev_buf<float>      yg((size_t) ldy);
            q4a_mm                   g = a;
            g.y                        = yg.p;
            g.T                        = 1;
            for (int c = 0; c < T; ++c) {
                for (int64_t o = 0; o < n_out; ++o) {
                    const float wv = q4c_gemv_row(t, W.row(o), xh.data() + c * ldx, n_in);
                    ++n;
                    if (!q4t::same_bits(got[(size_t) (c * ldy + o)], wv) && bad++ == 0) {
                        char b[160];
                        std::snprintf(b, sizeof b, "T 600 n_in %" PRId64 " col %d row %" PRId64 ": %.9g want %.9g", n_in,
                                      c, o, got[(size_t) (c * ldy + o)], wv);
                        ex = ex.empty() ? b : ex;
                    }
                }
                // and the GEMV kernel's own column for this token, every one of the 600
                g.x = x.p + (int64_t) c * ldx;
                gemv(g);
                const std::vector<float> gc = yg.download();
                for (int64_t o = 0; o < n_out; ++o) {
                    ++n_g;
                    if (!q4t::same_bits(gc[(size_t) o], got[(size_t) (c * ldy + o)]) && bad_g++ == 0) {
                        char b[160];
                        std::snprintf(b, sizeof b, "T 600 n_in %" PRId64 " col %d row %" PRId64 ": gemm %.9g gemv %.9g",
                                      n_in, c, o, got[(size_t) (c * ldy + o)], gc[(size_t) o]);
                        ex = ex.empty() ? b : ex;
                    }
                }
            }
        }
        q4t::record(std::string("canonical ") + tname(t) + " = q4c_gemv_row, T to 600 across the tile edges, " +
                        std::to_string(n) + " values",
                    "B", (double) bad, 0.0, bad == 0, ex);
        q4t::record(std::string("canonical ") + tname(t) + " = the GEMV kernel's column, " + std::to_string(n_g) +
                        " values",
                    "B", (double) bad_g, 0.0, bad_g == 0, ex);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the grouped launch of 4.7 (the MoE prefill): tiles (expert, first packed column, columns) through the canonical body

Q4T_CASE(grouped) {
    q4t::rng       r(0x6e3e0006);
    const uint32_t types[] = {q4::T_Q4_K, q4::T_Q8_0, q4::T_IQ1_S, q4::T_F16};
    for (uint32_t t : types) {
        const int  qk      = block_of(t);
        const int64_t n_in = qk < 256 ? 96 : 256;
        const int64_t n_out = 21;                     // two row tiles: 16 rows and 5 more
        const int     n_exp = 3, n_slots = 24;        // 24 packed columns; cols: the token of every slot
        const uint64_t rowb   = q4::row_bytes(t, n_in);
        // three experts in one 3-D view (expert e at data + e * expert_stride: the resident case of q4_wdesc)
        std::vector<uint8_t> bytes = sane_weight(r, t, n_in, n_out);
        for (int e = 1; e < n_exp; ++e) {
            const std::vector<uint8_t> b = sane_weight(r, t, n_in, n_out);
            bytes.insert(bytes.end(), b.begin(), b.end());
        }
        q4t::dev_buf<uint8_t> wd(bytes);
        // the packed column list: the token of every slot. q4k_mm_store writes y row cols[t] as well, so it is a
        // permutation here (5 and 24 are coprime): one y row per slot, and a slot's result does not depend on place
        const int            T = n_slots;  // token rows read and written (see above)
        std::vector<int32_t> cols((size_t) n_slots);
        for (int s = 0; s < n_slots; ++s) {
            cols[(size_t) s] = (s * 5) % n_slots;
        }
        // tile 0: expert 1, columns 0 .. 19 (a full 16-column block and a 4-column one); tile 1: expert 2, 4 columns
        const int32_t tiles[] = {1, 0, 20, 2, 20, 4};
        const int     n_tiles = 2;
        // the token rows and the packed rows of y
        const int64_t       ldx = n_in + 3, ldy = n_out + 1;
        std::vector<float>  xh = q4t::normal_vec(r, (size_t) (T * ldx));
        q4t::dev_buf<float> x(xh), y((size_t) (T * ldy));
        q4t::dev_buf<int32_t> dc(cols);
        q4t::dev_buf<int32_t> dt(std::vector<int32_t>(tiles, tiles + 6));
        q4a_mm a{};
        a.w.type          = t;
        a.w.n_in          = (int32_t) n_in;
        a.w.n_out         = (int32_t) n_out;
        a.w.row_bytes     = rowb;
        a.w.expert_stride = rowb * (uint64_t) n_out;
        a.w.data          = wd.p;
        a.x               = x.p;
        a.ldx             = (int32_t) ldx;
        a.y               = y.p;
        a.ldy             = (int32_t) ldy;
        a.T               = n_slots;
        a.cols            = dc.p;
        a.tiles           = dt.p;
        a.n_tiles         = n_tiles;
        a.max_experts     = n_exp;
        y.upload(std::vector<float>(y.n, k_sentinel));
        gemm(a);
        const std::vector<float> got = y.download();
        size_t bad = 0, n = 0;
        std::string ex;
        for (int s = 0; s < n_slots; ++s) {
            const int       e     = s < 20 ? 1 : 2;
            const int       first = s < 20 ? 0 : 20;
            const uint8_t * row0  = bytes.data() + ((uint64_t) e * (uint64_t) n_out) * rowb;
            const int       ct    = cols[(size_t) s];
            for (int64_t o = 0; o < n_out; ++o) {
                const float wv = q4c_gemv_row(t, row0 + (uint64_t) o * rowb, xh.data() + ct * ldx, n_in);
                ++n;
                if (!q4t::same_bits(got[(size_t) (ct * ldy + o)], wv) && bad++ == 0) {
                    char b[160];
                    std::snprintf(b, sizeof b,
                                  "slot %d (expert %d, first %d) n_in %" PRId64 " row %" PRId64 ": %.9g want %.9g",
                                  s, e, first, n_in, o, got[(size_t) (ct * ldy + o)], wv);
                    ex = b;
                }
            }
            if (!q4t::same_bits(got[(size_t) (ct * ldy + n_out)], k_sentinel)) {
                ++bad;  // nothing past row n_out - 1
            }
        }
        q4t::record(std::string("grouped tiles ") + tname(t) + " = q4c_gemv_row per slot (" + std::to_string(n_tiles) +
                        " tiles, " + std::to_string(n_slots) + " slots, " + std::to_string(n) + " values), worst at " + ex,
                    "B", (double) bad, 0.0, bad == 0, ex);
        // an expert that is not on this device (experts[e] == nullptr): its slots stay unwritten
        std::vector<const uint8_t *> tab = {wd.p, wd.p + a.w.expert_stride, nullptr};
        q4t::dev_buf<const uint8_t *> td(tab);
        const int32_t                tiles2[] = {0, 0, 8, 2, 8, 4};
        q4t::dev_buf<int32_t>        dt2(std::vector<int32_t>(tiles2, tiles2 + 6));
        a.w.experts = td.p;
        a.tiles     = dt2.p;
        a.cols      = dc.p;
        y.upload(std::vector<float>(y.n, k_sentinel));
        gemm(a);
        const std::vector<float> g2 = y.download();
        size_t                   bad2 = 0, n2 = 0;
        for (int s = 0; s < n_slots; ++s) {
            if (s >= 12) {
                continue;  // the two tiles cover 12 slots
            }
            const int ct = cols[(size_t) s];
            for (int64_t o = 0; o < ldy; ++o) {
                ++n2;
                if (s < 8) {
                    const float wv = o < n_out ? q4c_gemv_row(t, bytes.data() + (uint64_t) o * rowb,
                                                              xh.data() + ct * ldx, n_in)
                                               : k_sentinel;
                    bad2 += !q4t::same_bits(g2[(size_t) (ct * ldy + o)], wv);
                } else {
                    bad2 += !q4t::same_bits(g2[(size_t) (ct * ldy + o)], k_sentinel);  // expert 2 is not resident
                }
            }
        }
        q4t::record(std::string("grouped tiles ") + tname(t) + " leaves an absent expert's slots unwritten (" +
                        std::to_string(n2) + " values)",
                    "B", (double) bad2, 0.0, bad2 == 0);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// epilogues, gather / scatter, the F8 scale

Q4T_CASE(epilogues) {
    q4t::rng       r(0x6e3e0002);
    const uint32_t types[] = {q4::T_Q4_K, q4::T_F32, q4::T_IQ1_S, q4::T_Q8_0, q4::T_F8_E4M3};
    for (uint32_t t : types) {
        // rows: y holds a row per column of the batch (a launch writes y row cols[t] or t) and every gather target
        const int64_t n_in = block_of(t) == 1 ? 96 : 512, n_out = 37, n_lo = 33, rows = 64;
        dev_weight    W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
        if (t == q4::T_F8_E4M3) {
            W.w.scale = 0.37f;
        }
        const int64_t      ldx = n_in, ldy = n_out + 1, ldy2 = 6;
        std::vector<float> xh = q4t::normal_vec(r, (size_t) (rows * ldx));
        // q4_epi_col indexes col_scale by the launch column (q4a_mm.h, and G3's note), not by the token row: it needs
        // an entry per column of the largest batch, whatever the gather does with the rows of y
        std::vector<float> cs = q4t::uniform_vec(r, 63, 0.0f, 1.0f);
        q4t::dev_buf<float> x(xh), y((size_t) (rows * ldy)), y2((size_t) (rows * ldy2)), col_scale(cs);
        size_t      bad = 0, n = 0;
        std::string ex;
        for (int epi = 0; epi <= 4; ++epi) {  // 4: scale_silu_lo with y2
            for (int T : light() ? std::vector<int>{17} : std::vector<int>{9, 17, 63}) {
                for (int gather = 0; gather < 2; ++gather) {
                    std::vector<int32_t> ch;
                    for (int c = 0; c < T; ++c) {
                        ch.push_back((int32_t) ((7 * c + 3) % rows));
                    }
                    q4t::dev_buf<int32_t> cols(ch);
                    q4a_mm                a{};
                    a.w     = W.w;
                    a.x     = x.p;
                    a.ldx   = (int32_t) ldx;
                    a.y     = y.p;
                    a.ldy   = (int32_t) ldy;
                    a.T     = T;
                    a.alpha = epi == 1 ? 1.0f / 3.0f : 0.25f;
                    a.epi   = epi == 4 ? q4_epi_scale_silu_lo : epi;
                    a.n_lo  = (int32_t) n_lo;
                    if (epi == 4) {
                        a.y2   = y2.p;
                        a.ldy2 = (int32_t) ldy2;
                    }
                    a.col_scale = col_scale.p;
                    a.cols      = gather ? cols.p : nullptr;
                    std::vector<float> wy((size_t) (rows * ldy), k_sentinel), wy2((size_t) (rows * ldy2), k_sentinel);
                    y.upload(wy);
                    y2.upload(wy2);
                    gemm(a);
                    const int32_t * hc = gather ? ch.data() : nullptr;
                    for (int c = 0; c < T; ++c) {
                        const int xr = hc ? hc[c] : c;
                        for (int64_t o = 0; o < n_out; ++o) {
                            const float v = q4c_gemv_row(t, W.row(o), xh.data() + xr * ldx, n_in);
                            twin_store(a, cs.data(), (int) o, c, v, wy, wy2, hc);
                        }
                    }
                    const std::vector<float> gy = y.download(), gy2 = y2.download();
                    for (size_t i = 0; i < gy.size() + gy2.size(); ++i) {
                        const float g = i < gy.size() ? gy[i] : gy2[i - gy.size()];
                        const float w = i < gy.size() ? wy[i] : wy2[i - gy.size()];
                        ++n;
                        if (!q4t::same_bits(g, w) && bad++ == 0) {
                            char b[160];
                            std::snprintf(b, sizeof b, "epi %d T %d gather %d at %zu: %.9g want %.9g", epi, T, gather,
                                          i, g, w);
                            ex = b;
                        }
                    }
                }
            }
        }
        q4t::record(std::string("epilogues ") + tname(t) + " (scale, col, silu_lo, y2, cols" +
                        (t == q4::T_F8_E4M3 ? ", tensor scale" : "") + "), " + std::to_string(n) + " values",
                    "B", (double) bad, 0.0, bad == 0, ex);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the reference's matmul dumps on the tiny models

bool tiny_optional() {
    const char * e = std::getenv("Q4_TINY_OPTIONAL");
    return e && std::strcmp(e, "1") == 0;
}

// the 15 quantised copies of q4tiny-wide exist only when make_tiny_gguf.py ran with --quantize (which needs a
// llama-quantize binary); they are checked when present and skipped with a note when not. The base models are required.
bool tiny_quantised(const std::string & v) {
    return v.rfind("wide-", 0) == 0;
}

std::vector<std::string> tiny_models() {
    if (light()) {
        return {"full", "wide-Q4_K_M"};
    }
    std::vector<std::string> v = {"full", "split", "sparse", "wide"};
    for (const char * q : {"Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K",
                           "IQ4_NL", "IQ4_XS", "MXFP4_MOE", "BF16", "F16"}) {
        v.push_back(std::string("wide-") + q);
    }
    return v;
}

struct ref_tally {
    double      worst_p = 0.0;
    size_t      bad_b = 0, n = 0, n_mats = 0;
    std::string ex;
};

// one dumped product through the GEMM: x [T][n_in] -> y_ref [T][n_out] through tensor t; P against the dump, B
// against q4c_gemv_row
void check_dumped(const q4::gguf_tensor * t, const q4t::dump_tensor * xd, const q4t::dump_tensor * yd,
                  const std::string & what, ref_tally & tl) {
    if (t == nullptr || xd == nullptr || yd == nullptr) {
        return;
    }
    const int64_t n_in = t->ne[0], n_out = t->ne[1];
    const int64_t T    = xd->size() / n_in;
    if (T < 1 || xd->size() != T * n_in || yd->size() != T * n_out) {
        Q4T_CHECK(false, "%s: dump shapes do not match the tensor (%" PRId64 " x %" PRId64 ")", what.c_str(), n_in, n_out);
        return;
    }
    dev_weight W(t->type, n_in, n_out,
                 std::vector<uint8_t>(t->data, t->data + q4::row_bytes(t->type, n_in) * (uint64_t) n_out));
    q4t::dev_buf<float> x(xd->data), y((size_t) (T * n_out));
    q4a_mm a{};
    a.w   = W.w;
    a.x   = x.p;
    a.ldx = (int32_t) n_in;
    a.y   = y.p;
    a.ldy = (int32_t) n_out;
    a.T   = (int32_t) T;
    gemm(a);
    const std::vector<float> got = y.download();
    std::vector<float>       wrow((size_t) n_in);
    for (int64_t o = 0; o < n_out; ++o) {
        q4::dequantize_row(t->type, W.row(o), wrow.data(), n_in);
        for (int64_t c = 0; c < T; ++c) {
            const float * xc = xd->data.data() + c * n_in;
            const float   g  = got[(size_t) (c * n_out + o)];
            const float   cb = q4c_dot16(wrow.data(), xc, n_in);
            double        absdot = 0;
            q4t::dot_ref(wrow.data(), xc, n_in, &absdot);
            const double d = std::fabs((double) g - (double) yd->data[(size_t) (c * n_out + o)]);
            const double e = absdot > 0 ? d / absdot : (d == 0 ? 0.0 : INFINITY);
            if (!(e <= tl.worst_p)) {
                tl.worst_p = e;
                tl.ex      = what;
            }
            ++tl.n;
            if (!q4t::same_bits(g, cb)) {
                ++tl.bad_b;
            }
        }
    }
    ++tl.n_mats;
}

Q4T_CASE(reference) {
    ref_tally tl;
    int       n_models = 0;
    for (const std::string & v : tiny_models()) {
        const std::string path = q4t::tiny_dir() + "/q4tiny-" + v + ".gguf";
        if (!std::ifstream(path).good()) {
            if (tiny_quantised(v) || tiny_optional()) {
                q4t::note("  skipped (%s): no %s\n",
                          tiny_quantised(v) ? "the quantised copy needs make_tiny_gguf.py --quantize" : "Q4_TINY_OPTIONAL=1",
                          path.c_str());
            } else {
                Q4T_CHECK(false, "no %s (generate the tiny models, or set Q4_TINY_OPTIONAL=1)", path.c_str());
            }
            continue;
        }
        const std::unique_ptr<q4::model> m = q4::model::load(path);
        q4::ref_engine                   e(*m);
        q4t::dump_capture                cap;
        cap.attach(e);
        const int32_t seq = e.seq_new();
        e.forward_tokens(seq, {1, 17, 42, 99, 7, 250}, q4::ref_logits::all);
        q4t::dump_capture::detach(e);
        ++n_models;
        const auto & L = m->w().layers;
        for (int il = 0; il < (int) m->hp().n_layer; ++il) {
            auto first = [&](const char * name) {
                const auto all = cap.all(name, il);
                return all.empty() ? nullptr : all.back();
            };
            const std::string tag = "q4tiny-" + v + " layer " + std::to_string(il);
            if (m->hp().is_recr[(size_t) il]) {
                check_dumped(L[(size_t) il].ssm_out, first("final_output"), first("linear_attn_out"), tag + " ssm_out", tl);
            } else {
                check_dumped(L[(size_t) il].wo, first("attn_gated"), first("attn_output"), tag + " wo", tl);
            }
            check_dumped(L[(size_t) il].ffn_down_shexp, first("ffn_swiglu"), first("ffn_shexp"), tag + " down_shexp", tl);
        }
        const auto rn = cap.all("result_norm", -1), ro = cap.all("result_output", -1);
        check_dumped(m->w().output, rn.empty() ? nullptr : rn.back(), ro.empty() ? nullptr : ro.back(),
                     "q4tiny-" + v + " output", tl);
    }
    q4t::note("  %d tiny models, %zu products, %zu values\n", n_models, tl.n_mats, tl.n);
    q4t::record("reference matmul dumps (" + std::to_string(tl.n_mats) + " products of " + std::to_string(n_models) +
                    " tiny models) through the GEMM, worst at " + tl.ex,
                "P(1e-06)", tl.worst_p, 1e-6, tl.worst_p <= 1e-6);
    q4t::record("reference products = q4c_gemv_row (" + std::to_string(tl.n) + " values)", "B", (double) tl.bad_b, 0.0,
                tl.bad_b == 0);
    Q4T_CHECK(tiny_optional() || tl.n_mats > 0, "no product checked");
}

// ----------------------------------------------------------------------------------------------------------------
// the fast paths: F16 and the matrix units against the canonical path

// the largest |y - y_c| / (eps * ||y_c||2) and |y - y_c| / (10 eps max |y_c|) over one launch: class N(eps)'s numbers
// A NaN or an infinity on either side fails the launch (std::fmax would drop a NaN difference).
void tally_N(const std::vector<float> & got, const std::vector<float> & ref, double eps, double & worst,
             std::string & ex, const std::string & what) {
    double d2 = 0.0, r2 = 0.0, dm = 0.0, rm = 0.0;
    size_t bad = got.size() != ref.size() ? 1 : 0;
    for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++bad;
            continue;
        }
        const double d = (double) got[i] - (double) ref[i];
        d2 += d * d;
        r2 += (double) ref[i] * (double) ref[i];
        dm = std::fmax(dm, std::fabs(d));
        rm = std::fmax(rm, std::fabs((double) ref[i]));
    }
    const double l2  = r2 > 0 ? std::sqrt(d2 / r2) / eps : (d2 == 0 ? 0.0 : INFINITY);
    const double lmx = rm > 0 ? dm / rm / (10.0 * eps) : (dm == 0 ? 0.0 : INFINITY);
    const double e   = (bad != 0 || std::isnan(l2) || std::isnan(lmx)) ? INFINITY : std::fmax(l2, lmx);
    if (!(e <= worst)) {
        worst = e;
        ex    = what;
    }
}

// The wide dynamic range of the fast paths (4.3): x * 2^20 overflows F16 (65504) unless the column is scaled by a power
// of two, and x * 2^-20 underflows it. Every third value of the chosen columns is the large one.
constexpr float k_wide_big = 1048576.0f;  // 2^20

void widen(std::vector<float> & xh, size_t i) {
    xh[i] *= (i % 3 == 0) ? k_wide_big : 1.0f / k_wide_big;
}

// An F32 weight whose rows 1, 5, 9, ... are scaled by 2^23 (|w| near 1e6, past F16's range unless the row is scaled),
// the others sane_weight's: the per-row power-of-two scale of the fast paths (4.3)
std::vector<uint8_t> big_rows_f32(q4t::rng & r, int64_t n_in, int64_t n_out) {
    std::vector<uint8_t> b = sane_weight(r, q4::T_F32, n_in, n_out);
    for (int64_t o = 1; o < n_out; o += 4) {
        for (int64_t k = 0; k < n_in; ++k) {
            float v = 0.0f;
            std::memcpy(&v, b.data() + 4 * (o * n_in + k), 4);
            v *= 8388608.0f;
            std::memcpy(b.data() + 4 * (o * n_in + k), &v, 4);
        }
    }
    return b;
}

// the largest |value| of an F32 weight's bytes, or of a vector
float max_abs_f32(const std::vector<uint8_t> & b) {
    float m = 0.0f;
    for (size_t i = 0; i + 4 <= b.size(); i += 4) {
        float v = 0.0f;
        std::memcpy(&v, b.data() + i, 4);
        m = std::fmax(m, std::fabs(v));
    }
    return m;
}

float max_abs(const std::vector<float> & v) {
    float m = 0.0f;
    for (float x : v) {
        m = std::fmax(m, std::fabs(x));
    }
    return m;
}

// the fast paths' weight of type t: the F32 one has big_rows_f32's rows; checks that they do overflow F16 unscaled
std::vector<uint8_t> fast_weight(q4t::rng & r, uint32_t t, int64_t n_in, int64_t n_out) {
    if (t != q4::T_F32) {
        return sane_weight(r, t, n_in, n_out);
    }
    std::vector<uint8_t> b = big_rows_f32(r, n_in, n_out);
    Q4T_CHECK(max_abs_f32(b) > 65504.0f, "the F32 weight's big rows do not overflow F16 unscaled (%g)",
              (double) max_abs_f32(b));
    return b;
}

Q4T_CASE(fast_f16) {
#if defined(Q4_TEST_METAL)
    q4t::note("fast_f16: not built on Metal (the canonical path only)");
    return;
#endif
    q4t::rng       r(0x6e3e0003);
    // F32: rows near 1e6 that overflow F16 unless the row is scaled (fast_weight)
    const uint32_t types[] = {q4::T_Q4_K, q4::T_Q6_K, q4::T_Q8_0, q4::T_IQ1_S, q4::T_F16, q4::T_F32};
    const double   eps     = 2e-3;
    for (uint32_t t : types) {
        const int qk = block_of(t);
        double    worst = 0.0, worst_w = 0.0;
        size_t    n = 0, bad_s = 0;
        std::string ex, exw;
        // one length per type: the emulation is three orders of magnitude slower than a device, and the bar is a
        // property of the arithmetic, not of the length
        for (int64_t n_in : std::vector<int64_t>{qk < 256 ? 96 : 256}) {
            const int64_t n_out = 37, ldx = n_in + 1, ldy = n_out + 3;
            dev_weight    W(t, n_in, n_out, fast_weight(r, t, n_in, n_out));
            for (int wide = 0; wide < 2; ++wide) {
                std::vector<float> xh = q4t::normal_vec(r, (size_t) (80 * ldx));
                if (wide) {  // a dynamic range that overflows F16 unless the column is scaled (4.3)
                    for (size_t i = 0; i < xh.size(); ++i) {
                        widen(xh, i);
                    }
                    Q4T_CHECK(max_abs(xh) > 65504.0f, "the wide x does not overflow F16 unscaled (%g)",
                              (double) max_abs(xh));
                }
                q4t::dev_buf<float> x(xh), y((size_t) (80 * ldy)), yc((size_t) (80 * ldy));
                for (int T : (light() ? std::vector<int>{17} : std::vector<int>{17, 65})) {
                    q4a_mm a{};
                    a.w   = W.w;
                    a.x   = x.p;
                    a.ldx = (int32_t) ldx;
                    a.y   = yc.p;
                    a.ldy = (int32_t) ldy;
                    a.T   = T;
                    gemm(a);
                    const std::vector<float> canon = yc.download();
                    y.upload(std::vector<float>(y.n, k_sentinel));
                    a.y = y.p;
                    gemm_f16(a);
                    const std::vector<float> fast = y.download();
                    for (int c = 0; c < T; ++c) {
                        std::vector<float> gv((size_t) n_out), rv((size_t) n_out);
                        for (int64_t o = 0; o < n_out; ++o) {
                            gv[(size_t) o] = fast[(size_t) (c * ldy + o)];
                            rv[(size_t) o] = canon[(size_t) (c * ldy + o)];
                            ++n;
                        }
                        char b[96];
                        std::snprintf(b, sizeof b, "%s n_in %" PRId64 " T %d col %d", wide ? "wide" : "normal", n_in, T, c);
                        tally_N(gv, rv, eps, wide ? worst_w : worst, wide ? exw : ex, b);
                    }
                    for (int c = 0; c < 80; ++c) {  // nothing stored outside the T columns and the n_out rows
                        for (int64_t o = 0; o < ldy; ++o) {
                            if (c >= T || o >= n_out) {
                                bad_s += !q4t::same_bits(fast[(size_t) (c * ldy + o)], k_sentinel);
                            }
                        }
                    }
                }
            }
        }
        q4t::record(std::string("fast F16 ") + tname(t) + " within F(2e-3) of the canonical path, " +
                        std::to_string(n) + " values, worst at " + ex,
                    "F(2e-3)", worst, 1.0, worst <= 1.0);
        q4t::record(std::string("fast F16 ") + tname(t) + " within F(2e-3), wide dynamic range, worst at " + exw,
                    "F(2e-3)", worst_w, 1.0, worst_w <= 1.0);
        q4t::record(std::string("fast F16 ") + tname(t) + " stores nothing outside n_out rows x T columns", "B",
                    (double) bad_s, 0.0, bad_s == 0);
    }
}

Q4T_CASE(mma) {
#if defined(Q4_TEST_METAL)
    q4t::note("mma: not built on Metal (the canonical path only)");
    return;
#endif
    q4t::rng       r(0x6e3e0004);
    const uint32_t types[] = {q4::T_Q4_K, q4::T_Q8_0, q4::T_IQ1_S, q4::T_F16, q4::T_F32};
    const double   eps     = 2e-3;
    for (uint32_t t : types) {
        const int qk = block_of(t);
        double    worst = 0.0;
        size_t    n = 0, bad_s = 0;
        std::string ex;
        for (int64_t n_in : (qk == 1 ? std::vector<int64_t>{96, 100} : std::vector<int64_t>{qk < 256 ? 96 : 256})) {
            // 100 for the element types: the round's last K step is not a multiple of 16, the tail the matrix-unit
            // bodies zero (gpu/q4k_mma_nv.h, gpu/q4k_mma_amd.h, sycl/q4s_xmx.h). The emulation runs the F16 twin, so
            // this length is the one the real-hardware run (Step 9) needs and the twin checks here
            const int64_t n_out = 70, ldx = n_in + 2, ldy = n_out + 1;  // 70 rows: two row tiles of 64 and 6 more
            dev_weight    W(t, n_in, n_out, fast_weight(r, t, n_in, n_out));
            std::vector<float> xh = q4t::normal_vec(r, (size_t) (80 * ldx));
            // every third column has fast_f16's wide dynamic range (F16 overflows unless that column is scaled), so
            // a tile mixes scaled and unscaled columns
            for (size_t i = 0; i < xh.size(); ++i) {
                if ((i / (size_t) ldx) % 3 == 2) {
                    widen(xh, i);
                }
            }
            Q4T_CHECK(max_abs(xh) > 65504.0f, "the wide columns do not overflow F16 unscaled (%g)",
                      (double) max_abs(xh));
            q4t::dev_buf<float> x(xh), y((size_t) (80 * ldy)), yc((size_t) (80 * ldy));
            for (int T : (light() ? std::vector<int>{17} : std::vector<int>{17, 65})) {
                q4a_mm a{};
                a.w   = W.w;
                a.x   = x.p;
                a.ldx = (int32_t) ldx;
                a.y   = yc.p;
                a.ldy = (int32_t) ldy;
                a.T   = T;
                gemm(a);
                const std::vector<float> canon = yc.download();
                y.upload(std::vector<float>(y.n, k_sentinel));
                a.y = y.p;
                gemm_mma(a);
                const std::vector<float> got = y.download();
                for (int c = 0; c < T; ++c) {
                    std::vector<float> gv((size_t) n_out), rv((size_t) n_out);
                    for (int64_t o = 0; o < n_out; ++o) {
                        gv[(size_t) o] = got[(size_t) (c * ldy + o)];
                        rv[(size_t) o] = canon[(size_t) (c * ldy + o)];
                        ++n;
                    }
                    char b[96];
                    std::snprintf(b, sizeof b, "n_in %" PRId64 " T %d col %d", n_in, T, c);
                    tally_N(gv, rv, eps, worst, ex, b);
                }
                for (int c = 0; c < 80; ++c) {  // nothing stored outside the T columns and the n_out rows
                    for (int64_t o = 0; o < ldy; ++o) {
                        if (c >= T || o >= n_out) {
                            bad_s += !q4t::same_bits(got[(size_t) (c * ldy + o)], k_sentinel);
                        }
                    }
                }
            }
        }
        q4t::record(std::string("mma ") + tname(t) + " within F(2e-3) of the canonical path, " + std::to_string(n) +
                        " values, worst at " + ex,
                    "F(2e-3)", worst, 1.0, worst <= 1.0);
        q4t::record(std::string("mma ") + tname(t) + " stores nothing outside n_out rows x T columns", "B",
                    (double) bad_s, 0.0, bad_s == 0);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the launcher: refusals, the context check

template <class F> bool throws(F && f) {
    try {
        f();
    } catch (const q4::error &) {
        return true;
    }
    return false;
}

// a grouped launch's fields (4.7), for the refusals: host arrays, never read, since the launch is refused first
void grouped(q4a_mm & a) {
    static const int32_t tl[3] = {0, 0, 16}, cl[16] = {};
    a.tiles                    = tl;
    a.n_tiles                  = 1;
    a.cols                     = cl;
    a.max_experts              = 1;
}

Q4T_CASE(launcher) {
    q4t::rng   r(0x6e3e0005);
    dev_weight W(q4::T_Q4_K, 512, 16, sane_weight(r, q4::T_Q4_K, 512, 16));
    q4t::dev_buf<float> x((size_t) (16 * 512)), y((size_t) (16 * 16));  // 16: the batch the refusals use
    q4a_mm base{};
    base.w   = W.w;
    base.x   = x.p;
    base.ldx = 512;
    base.y   = y.p;
    base.ldy = 16;
    base.T   = 16;
    struct bad_case {
        const char * what;
        void (*edit)(q4a_mm &);
        int path;  // 0 gemm, 1 gemm_f16, 2 gemm_mma
    };
    const bad_case cases[] = {
        {"T 0", [](q4a_mm & a) { a.T = 0; }, 0},
        {"tiles", [](q4a_mm & a) { a.n_tiles = 1; }, 0},
        {"row_bytes", [](q4a_mm & a) { a.w.row_bytes += 1; }, 0},
        {"n_in not a block multiple", [](q4a_mm & a) { a.w.n_in = 300; }, 0},
        {"ldx", [](q4a_mm & a) { a.ldx = 100; }, 0},
        {"ldy", [](q4a_mm & a) { a.ldy = 8; }, 0},
        {"epi col without col_scale", [](q4a_mm & a) { a.epi = q4_epi_col; }, 0},
        {"unknown epi", [](q4a_mm & a) { a.epi = 7; }, 0},
        {"n_lo", [](q4a_mm & a) { a.epi = q4_epi_scale_silu_lo; a.n_lo = 17; }, 0},
        {"unknown type", [](q4a_mm & a) { a.w.type = 4; }, 0},
        {"f16 ldx", [](q4a_mm & a) { a.ldx = 100; }, 1},
        {"f16 ldy", [](q4a_mm & a) { a.ldy = 8; }, 1},
        {"mma ldx", [](q4a_mm & a) { a.ldx = 100; }, 2},
        {"mma T", [](q4a_mm & a) { a.T = 0; }, 2},
        // a grouped launch is the canonical body's only (refused before anything reads these host arrays)
        {"f16 tiles", [](q4a_mm & a) { grouped(a); }, 1},
        {"mma tiles", [](q4a_mm & a) { grouped(a); }, 2},
        // grid y = 4 * n_tiles must stay within 65535 (R4)
        {"n_tiles 16384", [](q4a_mm & a) { grouped(a); a.n_tiles = 16384; }, 0},
    };
    int n_ok = 0;
    for (const auto & c : cases) {
        q4a_mm a = base;
        c.edit(a);
        const bool t = throws([&] {
            if (c.path == 0) {
                gemm(a);
            } else if (c.path == 1) {
                gemm_f16(a);
            } else {
                gemm_mma(a);
            }
        });
        Q4T_CHECK(t, "launcher: %s was not refused", c.what);
        n_ok += t;
    }
    for (uint32_t t : all_types()) {
#if defined(Q4_GPU_SYCL)
        Q4T_CHECK(q4s_gemm_supported(t), "gemm_supported %s", tname(t));
#else
        Q4T_CHECK(q4g_gemm_supported(t), "gemm_supported %s", tname(t));
#endif
    }
    bool check_ok = true;
    try {
#if defined(Q4_GPU_SYCL)
        q4s_gemm_check(q4t::queue());
        q4t::note("  gemm_mma_supported %d (this build's matrix-unit body)\n", (int) q4s_gemm_mma_supported());
#else
        q4g_gemm_check();
        q4t::note("  gemm_mma_supported %d (this build's matrix-unit body)\n", (int) q4g_gemm_mma_supported());
#endif
    } catch (const std::exception & e) {
        check_ok = false;
        q4t::note("  gemm_check: %s\n", e.what());
    }
    Q4T_CHECK(check_ok, "the context check of every GEMM instance failed");
    q4t::note("  %d refusals, every instance checked\n", n_ok);
}

// ----------------------------------------------------------------------------------------------------------------
// bench (Q4_GEMM_BENCH=1): the real model's prompt shapes

// one launch of a path (0 canonical, 1 F16, 2 matrix unit), queued without waiting for the device
void launch_path(int path, const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    if (path == 0) {
        q4s_gemm(q4t::queue(), a);
    } else if (path == 1) {
        q4s_gemm_f16(q4t::queue(), a);
    } else {
        q4s_gemm_mma(q4t::queue(), a);
    }
#else
    if (path == 0) {
        q4g_gemm((q4g_stream_t) 0, a);
    } else if (path == 1) {
        q4g_gemm_f16((q4g_stream_t) 0, a);
    } else {
        q4g_gemm_mma((q4g_stream_t) 0, a);
    }
#endif
}

Q4T_CASE(bench) {
    const char * e = std::getenv("Q4_GEMM_BENCH");
    if (!e || std::strcmp(e, "1") != 0) {
        q4t::note("  skipped (set Q4_GEMM_BENCH=1)\n");
        return;
    }
#if defined(Q4_GPU_SYCL)
    q4t::note("  matrix-unit body on this device: %s\n", q4s_gemm_mma_supported() ? "yes" : "no (the F16 twin)");
#else
    q4t::note("  matrix-unit body on this device: %s\n", q4g_gemm_mma_supported() ? "yes" : "no (the F16 twin)");
#endif
    q4t::rng r(0x6e3e0006);
    struct shape {
        const char * name;
        int64_t      n_in, n_out;
    };
    // A35 (2.3): E 2048, nh 16, nkv 2, hd 256 (q carries its gate: 2 * nh * hd), nff 512, V 248320
    const shape    shapes[] = {{"ffn gate/up, k, v", 2048, 512}, {"ffn down", 512, 2048}, {"q", 2048, 8192},
                               {"o", 4096, 2048},                {"head", 2048, 248320}};
    const uint32_t types[]  = {q4::T_Q4_K, q4::T_Q8_0, q4::T_IQ2_XXS};
    q4t::note("  %-18s %-10s %-8s %3s %10s %7s %7s %10s %7s %7s %10s %7s %7s\n", "shape", "n_in x n_out", "type", "T",
              "canon us", "GB/s", "TFLOP/s", "f16 us", "GB/s", "TFLOP/s", "mma us", "GB/s", "TFLOP/s");
    for (const auto & sh : shapes) {
        for (uint32_t t : types) {
            std::vector<uint8_t> bytes(q4::row_bytes(t, sh.n_in) * (uint64_t) sh.n_out);
            for (size_t i = 0; i < bytes.size(); i += 4) {
                const uint32_t u = r.u32() & 0x3bff3bffu;  // finite FP16 fields wherever they fall
                std::memcpy(bytes.data() + i, &u, std::min<size_t>(4, bytes.size() - i));
            }
            dev_weight W(t, sh.n_in, sh.n_out, std::move(bytes));
            const double gb = (double) W.host.size() * 1e-9;
            W.host.clear();
            W.host.shrink_to_fit();
            q4t::dev_buf<float> x(q4t::normal_vec(r, (size_t) (512 * sh.n_in)));
            // the head only at T = 32 (its T = 512 output alone is 508 MB)
            const std::vector<int> ts = sh.n_out > 32000 ? std::vector<int>{32} : std::vector<int>{32, 128, 512};
            for (int T : ts) {
                q4t::dev_buf<float> y((size_t) T * (size_t) sh.n_out);
                q4a_mm a{};
                a.w   = W.w;
                a.x   = x.p;
                a.ldx = (int32_t) sh.n_in;
                a.y   = y.p;
                a.ldy = (int32_t) sh.n_out;
                a.T   = T;
                const double flop = 2.0 * (double) sh.n_in * (double) sh.n_out * (double) T;
                double       us[3];
                for (int path = 0; path < 3; ++path) {
                    launch_path(path, a);  // warm up, then one timed call to size the timed run
                    sync_dev();
                    auto t0 = std::chrono::steady_clock::now();
                    launch_path(path, a);
                    sync_dev();
                    const double one   = q4t::seconds_since(t0);
                    const int    iters = one > 0.1 ? 1 : (int) std::min(1000.0, 0.2 / std::max(one, 1e-6)) + 1;
                    t0                 = std::chrono::steady_clock::now();
                    for (int i = 0; i < iters; ++i) {
                        launch_path(path, a);
                    }
                    sync_dev();
                    us[path] = q4t::seconds_since(t0) / iters * 1e6;
                }
                char dims[32];
                std::snprintf(dims, sizeof dims, "%" PRId64 "x%" PRId64, sh.n_in, sh.n_out);
                q4t::note("  %-18s %-10s %-8s %3d %10.1f %7.1f %7.2f %10.1f %7.1f %7.2f %10.1f %7.1f %7.2f\n", sh.name,
                          dims, tname(t), T, us[0], gb / (us[0] * 1e-6), flop / (us[0] * 1e6), us[1],
                          gb / (us[1] * 1e-6), flop / (us[1] * 1e6), us[2], gb / (us[2] * 1e-6), flop / (us[2] * 1e6));
            }
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_gemm");
}
