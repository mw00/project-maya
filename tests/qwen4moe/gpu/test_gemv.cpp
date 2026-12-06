// Project Maya - qwen4moe
//
// test_gemv.cpp - the GEMV kernels, T = 1 to 8 (gpu/q4k_gemv.h; docs/qwen4moe/GPU_DESIGN.md 4.2, row G3 of section 8):
//   canonical   every weight type of Q4_WTYPES, the edge lengths of 7.3, n_out across work-group edges, T = 1 .. 8:
//               bit for bit q4c_gemv_row (q4_canon.h), class B; nothing outside the T columns and n_out rows written
//   epilogues   scale, col (per launch column), scale_silu_lo with and without y2, the cols gather / scatter, the F8_E4M3
//               tensor scale: B against the CPU twin of the epilogue (q4x_silu) on q4c_gemv_row
//   reference   the reference's matmul dumps (q4_ref.cpp:739) on the tiny models (the F32 ones and the 15 quantised
//               copies of q4tiny-wide): attn_gated -> attn_output, final_output -> linear_attn_out, ffn_swiglu ->
//               ffn_shexp, result_norm -> result_output; P(1e-6) against the dump, B against q4c_gemv_row
//   fast_q8     quant_q8 bit for bit its CPU twin; gemv_q8 for every type of Q4_WQ8TYPES and T = 1 .. 8 within the bar
//               of 4.2 against the canonical result: |y - y_c| <= 2^-7 sum |w_i| m_b(i) + 1e-6 sum |w_i x_i|
//               (worst reported as the ratio to the bar); its epilogues B against the twin on its own plain output
//   split       two matrices in one launch (q4a_mm::w_hi): the bits of the two launches (not SYCL)
//   launcher    refusals (q4a_check_mm) and the context check of every instance
//   bench       with Q4_GEMV_BENCH=1 only: time per call and GB/s of the weight bytes at the real model's shapes
//               (GPU_DESIGN 2.3: n_embd 2048, expert FFN 512, vocab 248320)
//
// One source for every backend: built as the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W),
// for a GPU (nvcc -x cu / hipcc), and included by tests/qwen4moe/sycl/test_gemv_sycl.cpp for SYCL. Run from the
// repository root (or set Q4_TINY_DIR); a missing tiny model fails unless Q4_TINY_OPTIONAL=1.

#include "gpu/q4k_gemv.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    include "../../../src/qwen4moe/sycl/q4s_gemv.cpp"
#else
#    include "../../../src/qwen4moe/gpu/q4g_gemv.cu"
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

void gemv(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_gemv(q4t::queue(), a);
#else
    q4g_gemv((q4g_stream_t) 0, a);
#endif
    sync_dev();
}

void gemv_q8(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_gemv_q8(q4t::queue(), a);
#else
    q4g_gemv_q8((q4g_stream_t) 0, a);
#endif
    sync_dev();
}

void quant_q8(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_quant_q8(q4t::queue(), a);
#else
    q4g_quant_q8((q4g_stream_t) 0, a);
#endif
    sync_dev();
}

const char * tname(uint32_t t) {
    return q4::type_name(t);
}

// Under AddressSanitizer the emulation runs every GPU thread as an OS thread (about 50 times slower): the cases then
// take T = 1, 3 and 8 (TC 1, 4 with a computed extra column, 8) and three of the tiny models; every type, length and
// epilogue stays. Q4_TEST_LIGHT=1 asks for the same anywhere.
bool light() {
#if defined(__SANITIZE_ADDRESS__)
    return true;
#else
    const char * e = std::getenv("Q4_TEST_LIGHT");
    return e && std::strcmp(e, "1") == 0;
#endif
}

std::vector<int> t_values() {
    return light() ? std::vector<int>{1, 3, 8} : std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8};
}

std::vector<uint32_t> all_types() {
    std::vector<uint32_t> v;
#define Q4_CASE(T) v.push_back(q4::T_##T);
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
    return v;
}

std::vector<uint32_t> q8_types() {
    std::vector<uint32_t> v;
#define Q4_CASE(T) v.push_back(q4::T_##T);
    Q4_WQ8TYPES(Q4_CASE)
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
    std::vector<uint8_t>   host;
    q4t::dev_buf<uint8_t>  dev;
    q4_wdesc               w;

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

// ----------------------------------------------------------------------------------------------------------------
// canonical: every type, edge lengths, T = 1 .. 8

std::vector<int64_t> lengths_of(int qk) {
    switch (qk) {
        // 256, 320: segments of 16; 513, 1000: of 32 with a short last one
        case 1: return {1, 15, 16, 17, 33, 96, 256, 320, 513, 1000, 2048, 4128};
        case 32: return {32, 96, 4128};
        case 64: return {64, 192, 4160};
        default: return {256, 768, 4352};
    }
}

Q4T_CASE(canonical) {
    q4t::rng r(0x6e3d0001);
    const int64_t n_outs[] = {17, 33, 5};
    for (uint32_t t : all_types()) {
        size_t      bad = 0, n = 0;
        std::string ex;
        int         k   = 0;
        for (int64_t n_in : lengths_of(block_of(t))) {
            const int64_t n_out = n_outs[k++ % 3];
            dev_weight    W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
            // 256, 320 (segments of 16) and 2048 (of 32): every column of x 16-byte aligned (the element types' vector
            // loads, q4k_gemv_dot_vec, at every T); the others misaligned past the first (the byte loads)
            const bool    al  = n_in == 2048 || n_in == 256 || n_in == 320;
            const int64_t ldx = al ? n_in + 4 : n_in + 3, ldy = n_out + 2;
            const std::vector<float> xh = q4t::normal_vec(r, (size_t) (8 * ldx));
            q4t::dev_buf<float>      x(xh), y((size_t) (8 * ldy));
            // the CPU twin: every row with every column
            std::vector<float> want((size_t) (8 * ldy));
            for (int c = 0; c < 8; ++c) {
                for (int64_t o = 0; o < n_out; ++o) {
                    want[(size_t) (c * ldy + o)] = q4c_gemv_row(t, W.row(o), xh.data() + c * ldx, n_in);
                }
            }
            for (int T : t_values()) {
                y.upload(std::vector<float>(y.n, k_sentinel));
                q4a_mm a{};
                a.w   = W.w;
                a.x   = x.p;
                a.ldx = (int32_t) ldx;
                a.y   = y.p;
                a.ldy = (int32_t) ldy;
                a.T   = T;
                gemv(a);
                const std::vector<float> got = y.download();
                for (int c = 0; c < 8; ++c) {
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
        }
        q4t::record(std::string("canonical ") + tname(t) + " = q4c_gemv_row, T 1..8, " + std::to_string(n) + " values",
                    "B", (double) bad, 0.0, bad == 0, ex);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// epilogues, gather / scatter, the F8 scale

Q4T_CASE(epilogues) {
    q4t::rng r(0x6e3d0002);
    const uint32_t types[] = {q4::T_Q4_K, q4::T_F32, q4::T_IQ1_S, q4::T_Q8_0, q4::T_F8_E4M3};
    for (uint32_t t : types) {
        const int64_t n_in = block_of(t) == 1 ? 96 : 512, n_out = 37, n_lo = 33, rows = 11;
        dev_weight    W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
        if (t == q4::T_F8_E4M3) {
            W.w.scale = 0.37f;
        }
        const int64_t      ldx = n_in, ldy = n_out + 1, ldy2 = 6;
        std::vector<float> xh = q4t::normal_vec(r, (size_t) (rows * ldx));
        std::vector<float> cs = q4t::uniform_vec(r, (size_t) rows, 0.0f, 1.0f);
        q4t::dev_buf<float> x(xh), y((size_t) (rows * ldy)), y2((size_t) (rows * ldy2)), col_scale(cs);
        size_t bad = 0, n = 0;
        std::string ex;
        for (int epi = 0; epi <= 4; ++epi) {     // 4: scale_silu_lo with y2
            for (int T : light() ? std::vector<int>{3} : std::vector<int>{1, 3, 8}) {
                for (int gather = 0; gather < 2; ++gather) {
                    std::vector<int32_t> ch;
                    for (int c = 0; c < T; ++c) {
                        ch.push_back((int32_t) ((7 * c + 3) % rows));
                    }
                    q4t::dev_buf<int32_t> cols(ch);
                    q4a_mm a{};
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
                    gemv(a);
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

std::vector<std::string> tiny_models() {
    if (light()) {
        return {"full", "wide-Q4_K_M", "wide-IQ4_XS"};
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

// one dumped product: x [T][n_in] -> y_ref [T][n_out] through tensor t; P against the dump, B against q4c
void check_dumped(const q4::gguf_tensor * t, const q4t::dump_tensor * xd, const q4t::dump_tensor * yd,
                  const std::string & what, ref_tally & tl) {
    if (t == nullptr || xd == nullptr || yd == nullptr) {
        return;
    }
    const int64_t n_in = t->ne[0], n_out = t->ne[1];
    const int64_t T    = xd->size() / n_in;
    if (T < 1 || T > 8 || xd->size() != T * n_in || yd->size() != T * n_out) {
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
    gemv(a);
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
            if (tiny_optional()) {
                q4t::note("  skipped (Q4_TINY_OPTIONAL=1): no %s\n", path.c_str());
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
                    " tiny models), worst at " + tl.ex,
                "P(1e-06)", tl.worst_p, 1e-6, tl.worst_p <= 1e-6);
    q4t::record("reference products = q4c_gemv_row (" + std::to_string(tl.n) + " values)", "B", (double) tl.bad_b, 0.0,
                tl.bad_b == 0);
    Q4T_CHECK(tiny_optional() || tl.n_mats > 0, "no product checked");
}

// ----------------------------------------------------------------------------------------------------------------
// the fast path

// the CPU twin of q4k_quant_q8: one row of n values into its q8 row (q4_q8_row_floats(n) floats)
void twin_quant(const float * x, int64_t n, std::vector<float> & out) {
    const int64_t nb = n / 32;
    out.assign((size_t) q4_q8_row_floats(n), 0.0f);
    int8_t * qs = (int8_t *) out.data();
    float *  ds = out.data() + n / 4;
    for (int64_t b = 0; b < nb; ++b) {
        float m = 0.0f;
        for (int j = 0; j < 32; ++j) {
            m = std::fmax(m, std::fabs(x[32 * b + j]));
        }
        const float id = m > 0.0f ? 127.0f / m : 0.0f;
        int         s  = 0;
        for (int j = 0; j < 32; ++j) {
            const int q       = (int) std::nearbyint(x[32 * b + j] * id);
            qs[32 * b + j]    = (int8_t) q;
            s += q;
        }
        ds[b]      = m / 127.0f;
        ds[nb + b] = (float) s;
    }
}

Q4T_CASE(fast_q8) {
    q4t::rng r(0x6e3d0003);
    size_t   bad_q = 0, n_q = 0;
    for (uint32_t t : q8_types()) {
        const int qk    = block_of(t);
        double    worst = 0.0;
        size_t    n = 0, bad_e = 0, bad_s = 0;
        std::string ex;
        for (int64_t n_in : {(int64_t) (qk < 256 ? 64 : 256), (int64_t) 2048, (int64_t) (qk < 256 ? 4128 : 4352)}) {
            const int64_t n_out = 33, ldx = n_in + 5, ldq = q4_q8_row_floats(n_in) + 2, ldy = n_out + 2;
            dev_weight    W(t, n_in, n_out, sane_weight(r, t, n_in, n_out));
            std::vector<float> xh = q4t::normal_vec(r, (size_t) (8 * ldx));
            for (size_t i = 0; i < xh.size(); i += 97) {
                xh[i] *= 40.0f;  // a few large values: blocks with a wide range
            }
            q4t::dev_buf<float> x(xh), xq((size_t) (8 * ldq)), y((size_t) (8 * ldy)), yc((size_t) (8 * ldy));
            q4a_mm q{};
            q.w.n_in = (int32_t) n_in;
            q.x      = x.p;
            q.ldx    = (int32_t) ldx;
            q.y      = xq.p;
            q.ldy    = (int32_t) ldq;
            q.T      = 8;
            xq.fill_bytes(0);
            quant_q8(q);
            const std::vector<float> gq = xq.download();
            std::vector<float>       tq;
            for (int c = 0; c < 8; ++c) {
                twin_quant(xh.data() + c * ldx, n_in, tq);
                for (size_t i = 0; i < tq.size(); ++i) {
                    ++n_q;
                    bad_q += std::memcmp(&tq[i], &gq[(size_t) c * ldq + i], 4) != 0;
                }
            }
            // the canonical result and the bar of every row and column
            std::vector<float>  wrow((size_t) n_in), ycan((size_t) (8 * n_out));
            std::vector<double> bars((size_t) (8 * n_out)), mb((size_t) (n_in / 32));
            for (int c = 0; c < 8; ++c) {
                const float * xc = xh.data() + c * ldx;
                for (int64_t b = 0; b < n_in / 32; ++b) {
                    mb[(size_t) b] = 0.0;
                    for (int j = 0; j < 32; ++j) {
                        mb[(size_t) b] = std::fmax(mb[(size_t) b], std::fabs((double) xc[32 * b + j]));
                    }
                }
                for (int64_t o = 0; o < n_out; ++o) {
                    q4::dequantize_row(t, W.row(o), wrow.data(), n_in);
                    double bar = 0.0, absdot = 0.0;
                    for (int64_t i = 0; i < n_in; ++i) {
                        bar += std::fabs((double) wrow[(size_t) i]) * mb[(size_t) (i / 32)];
                        absdot += std::fabs((double) wrow[(size_t) i] * (double) xc[i]);
                    }
                    ycan[(size_t) (c * n_out + o)] = q4c_dot16(wrow.data(), xc, n_in);
                    bars[(size_t) (c * n_out + o)] = bar * 0x1p-7 + 1e-6 * absdot;
                }
            }
            for (int T : t_values()) {
                y.upload(std::vector<float>(y.n, k_sentinel));
                q4a_mm a{};
                a.w   = W.w;
                a.x   = xq.p;
                a.ldx = (int32_t) ldq;
                a.y   = y.p;
                a.ldy = (int32_t) ldy;
                a.T   = T;
                gemv_q8(a);
                const std::vector<float> got = y.download();
                for (int c = 0; c < 8; ++c) {  // nothing stored past column T - 1 or row n_out - 1
                    for (int64_t o = 0; o < ldy; ++o) {
                        if (c >= T || o >= n_out) {
                            bad_s += !q4t::same_bits(got[(size_t) (c * ldy + o)], k_sentinel);
                        }
                    }
                }
                for (int64_t o = 0; o < n_out; ++o) {
                    for (int c = 0; c < T; ++c) {
                        const float  yc_v = ycan[(size_t) (c * n_out + o)];
                        const double bar  = bars[(size_t) (c * n_out + o)];
                        const double err = std::fabs((double) got[(size_t) (c * ldy + o)] - (double) yc_v);
                        const double e   = bar > 0 ? err / bar : (err == 0 ? 0.0 : INFINITY);
                        ++n;
                        if (!(e <= worst)) {
                            worst = e;
                            char b[128];
                            std::snprintf(b, sizeof b, "n_in %" PRId64 " T %d row %" PRId64 " col %d", n_in, T, o, c);
                            ex = b;
                        }
                    }
                }
            }
            // the epilogues of the fast path: the twin on its own plain output (T = 5, silu_lo with y2, cols)
            {
                q4a_mm a{};
                a.w   = W.w;
                a.x   = xq.p;
                a.ldx = (int32_t) ldq;
                a.y   = yc.p;
                a.ldy = (int32_t) ldy;
                a.T   = 5;
                gemv_q8(a);
                const std::vector<float> plain = yc.download();
                const std::vector<int32_t> ch = {4, 0, 3, 1, 2};
                q4t::dev_buf<int32_t>      cols(ch);
                q4t::dev_buf<float>        y2((size_t) (8 * 8));
                std::vector<float> wy((size_t) (8 * ldy), k_sentinel), wy2((size_t) 64, k_sentinel), cs;
                y.upload(wy);
                y2.upload(wy2);
                a.y     = y.p;
                a.epi   = q4_epi_scale_silu_lo;
                a.alpha = 0.25f;
                a.n_lo  = 29;
                a.y2    = y2.p;
                a.ldy2  = 8;
                a.cols  = cols.p;
                gemv_q8(a);
                for (int c = 0; c < 5; ++c) {
                    for (int64_t o = 0; o < n_out; ++o) {
                        twin_store(a, cs.data(), (int) o, c, plain[(size_t) (ch[(size_t) c] * ldy + o)], wy, wy2,
                                   ch.data());
                    }
                }
                const std::vector<float> gy = y.download(), gy2 = y2.download();
                for (size_t i = 0; i < gy.size(); ++i) {
                    bad_e += !q4t::same_bits(gy[i], wy[i]);
                }
                for (size_t i = 0; i < gy2.size(); ++i) {
                    bad_e += !q4t::same_bits(gy2[i], wy2[i]);
                }
            }
        }
        q4t::record(std::string("fast ") + tname(t) + " within 2^-7 sum|w| m_b + 1e-6 sum|wx| of q4c, T 1..8, " +
                        std::to_string(n) + " values (ratio to the bar), worst at " + ex,
                    "bar", worst, 1.0, worst <= 1.0);
        q4t::record(std::string("fast ") + tname(t) + " epilogues = twin on its plain output", "B", (double) bad_e, 0.0,
                    bad_e == 0);
        q4t::record(std::string("fast ") + tname(t) + " stores nothing past column T - 1 or row n_out - 1", "B",
                    (double) bad_s, 0.0, bad_s == 0);
    }
    q4t::record("quant_q8 = its CPU twin (" + std::to_string(n_q) + " words)", "B", (double) bad_q, 0.0, bad_q == 0);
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

#if !defined(Q4_GPU_SYCL)
// two matrices of one type and width in one launch (q4a_mm::w_hi, the HC down and inject): the rows below n_lo from
// w, the others from w_hi, through q4_epi_scale_silu_lo into y and y2 - the bits of the two launches apart
Q4T_CASE(split) {
    q4t::rng r(0x6e3d0009);
    for (uint32_t t : {(uint32_t) q4::T_F16, (uint32_t) q4::T_F32, (uint32_t) q4::T_Q8_0}) {
        for (int64_t n_in : {(int64_t) 8192, (int64_t) 4128}) {
            const int64_t n_lo = 37, n_hi = 4;
            dev_weight    A(t, n_in, n_lo, sane_weight(r, t, n_in, n_lo));
            dev_weight    Bm(t, n_in, n_hi, sane_weight(r, t, n_in, n_hi));
            const int64_t ldx = n_in + 4;
            q4t::dev_buf<float> x(q4t::normal_vec(r, (size_t) (8 * ldx)));
            for (int T : {1, 3}) {
                q4t::dev_buf<float> y1((size_t) (8 * n_lo)), z1((size_t) (8 * n_hi)), y2((size_t) (8 * n_lo)),
                    z2((size_t) (8 * n_hi));
                for (auto * b : {&y1, &z1, &y2, &z2}) {
                    b->upload(std::vector<float>(b->n, k_sentinel));
                }
                q4a_mm a{};
                a.x     = x.p;
                a.ldx   = (int32_t) ldx;
                a.T     = T;
                a.alpha = 0.25f;
                q4a_mm lo = a;  // the two launches
                lo.w      = A.w;
                lo.y      = y1.p;
                lo.ldy    = (int32_t) n_lo;
                lo.epi    = q4_epi_scale_silu_lo;
                lo.n_lo   = (int32_t) n_lo;
                gemv(lo);
                q4a_mm hi = a;
                hi.w      = Bm.w;
                hi.y      = z1.p;
                hi.ldy    = (int32_t) n_hi;
                hi.epi    = q4_epi_scale;
                gemv(hi);
                q4a_mm both  = a;  // and the one
                both.w       = A.w;
                both.w.n_out = (int32_t) (n_lo + n_hi);
                both.w_hi    = Bm.w.data;
                both.y       = y2.p;
                both.ldy     = (int32_t) n_lo;
                both.epi     = q4_epi_scale_silu_lo;
                both.n_lo    = (int32_t) n_lo;
                both.y2      = z2.p;
                both.ldy2    = (int32_t) n_hi;
                gemv(both);
                char what[96];
                std::snprintf(what, sizeof what, "split %s n_in %lld T %d: low rows", q4::type_name(t),
                              (long long) n_in, T);
                q4t::check_bits(what, y2.download(), y1.download());
                std::snprintf(what, sizeof what, "split %s n_in %lld T %d: high rows", q4::type_name(t),
                              (long long) n_in, T);
                q4t::check_bits(what, z2.download(), z1.download());
            }
        }
    }
}
#endif

Q4T_CASE(launcher) {
    q4t::rng   r(0x6e3d0004);
    dev_weight W(q4::T_Q4_K, 512, 16, sane_weight(r, q4::T_Q4_K, 512, 16));
    dev_weight F(q4::T_F16, 64, 16, sane_weight(r, q4::T_F16, 64, 16));
    q4t::dev_buf<float> x((size_t) (9 * 512)), y((size_t) (9 * 16));
    q4a_mm base{};
    base.w   = W.w;
    base.x   = x.p;
    base.ldx = 512;
    base.y   = y.p;
    base.ldy = 16;
    base.T   = 1;
    struct bad_case {
        const char * what;
        void (*edit)(q4a_mm &);
        int path;  // 0 gemv, 1 gemv_q8, 2 quant_q8
    };
    const bad_case cases[] = {
        {"T 0", [](q4a_mm & a) { a.T = 0; }, 0},
        {"T 9", [](q4a_mm & a) { a.T = 9; }, 0},
        {"tiles", [](q4a_mm & a) { a.n_tiles = 1; }, 0},
        {"row_bytes", [](q4a_mm & a) { a.w.row_bytes += 1; }, 0},
        {"n_in not a block multiple", [](q4a_mm & a) { a.w.n_in = 300; }, 0},
        {"ldx", [](q4a_mm & a) { a.ldx = 100; }, 0},
        {"ldy", [](q4a_mm & a) { a.ldy = 8; }, 0},
        {"epi col without col_scale", [](q4a_mm & a) { a.epi = q4_epi_col; }, 0},
        {"unknown epi", [](q4a_mm & a) { a.epi = 7; }, 0},
        {"n_lo", [](q4a_mm & a) { a.epi = q4_epi_scale_silu_lo; a.n_lo = 17; }, 0},
        {"unknown type", [](q4a_mm & a) { a.w.type = 4; }, 0},
        {"q8 ldx", [](q4a_mm & a) { a.ldx = 100; }, 1},
        {"q8 misaligned", [](q4a_mm & a) { a.w.data += 2; a.ldx = 512; }, 1},
        {"quant ldy", [](q4a_mm & a) { a.ldy = 8; }, 2},
        {"quant n_in", [](q4a_mm & a) { a.w.n_in = 48; }, 2},
    };
    int n_ok = 0;
    for (const auto & c : cases) {
        q4a_mm a = base;
        c.edit(a);
        const bool t = throws([&] {
            if (c.path == 0) {
                gemv(a);
            } else if (c.path == 1) {
                gemv_q8(a);
            } else {
                quant_q8(a);
            }
        });
        Q4T_CHECK(t, "launcher: %s was not refused", c.what);
        n_ok += t;
    }
    q4a_mm f = base;
    f.w      = F.w;
    f.ldx    = 512;
    Q4T_CHECK(throws([&] { gemv_q8(f); }), "launcher: gemv_q8 of F16 was not refused");
    Q4T_CHECK(!throws([&] { gemv(f); }), "launcher: gemv of F16 was refused");
    Q4T_CHECK(q4q_has(q4::T_Q4_K) && !q4q_has(q4::T_F16), "q4q_has");
    for (uint32_t t : all_types()) {
#if defined(Q4_GPU_SYCL)
        Q4T_CHECK(q4s_gemv_supported(t), "gemv_supported %s", tname(t));
#else
        Q4T_CHECK(q4g_gemv_supported(t), "gemv_supported %s", tname(t));
#endif
    }
    bool check_ok = true;
    try {
#if defined(Q4_GPU_SYCL)
        q4s_gemv_check(q4t::queue());
#else
        q4g_gemv_check();
#endif
    } catch (const std::exception & e) {
        check_ok = false;
        q4t::note("  gemv_check: %s\n", e.what());
    }
    Q4T_CHECK(check_ok, "the context check of every GEMV instance failed");
    q4t::note("  %d refusals, every instance checked\n", n_ok);
}

// ----------------------------------------------------------------------------------------------------------------
// bench (Q4_GEMV_BENCH=1): the real model's shapes

Q4T_CASE(bench) {
    const char * e = std::getenv("Q4_GEMV_BENCH");
    if (!e || std::strcmp(e, "1") != 0) {
        q4t::note("  skipped (set Q4_GEMV_BENCH=1)\n");
        return;
    }
    q4t::rng r(0x6e3d0005);
    struct shape {
        const char * name;
        int64_t      n_in, n_out;
    };
    const shape    shapes[] = {{"expert up 2048x512", 2048, 512}, {"expert down 512x2048", 512, 2048},
                               {"q 2048x8192", 2048, 8192}, {"head 2048x248320", 2048, 248320}};
    const uint32_t types[]  = {q4::T_Q4_K, q4::T_Q5_K, q4::T_Q8_0, q4::T_IQ2_XXS, q4::T_IQ1_S, q4::T_Q6_K};
    q4t::note("  %-22s %-8s %2s %12s %10s %12s %10s\n", "shape", "type", "T", "canon us", "GB/s", "dp4a us", "GB/s");
    for (const auto & sh : shapes) {
        for (uint32_t t : types) {
            std::vector<uint8_t> bytes(q4::row_bytes(t, sh.n_in) * (uint64_t) sh.n_out);
            for (size_t i = 0; i < bytes.size(); i += 4) {
                const uint32_t u = r.u32() & 0x3bff3bffu;  // finite FP16 fields wherever they fall
                std::memcpy(bytes.data() + i, &u, std::min<size_t>(4, bytes.size() - i));
            }
            dev_weight          W(t, sh.n_in, sh.n_out, std::move(bytes));
            const double        gb = (double) W.host.size() * 1e-9;
            W.host.clear();
            W.host.shrink_to_fit();
            q4t::dev_buf<float> x(q4t::normal_vec(r, (size_t) (8 * sh.n_in))), xq((size_t) (8 * q4_q8_row_floats(sh.n_in))),
                y((size_t) (8 * sh.n_out));
            for (int T : {1, 8}) {
                q4a_mm a{};
                a.w   = W.w;
                a.x   = x.p;
                a.ldx = (int32_t) sh.n_in;
                a.y   = y.p;
                a.ldy = (int32_t) sh.n_out;
                a.T   = T;
                q4a_mm q = a;
                q.y      = xq.p;
                q.ldy    = (int32_t) q4_q8_row_floats(sh.n_in);
                quant_q8(q);
                q4a_mm f = a;
                f.x      = xq.p;
                f.ldx    = q.ldy;
                double us[2];
                for (int path = 0; path < 2; ++path) {
                    auto run = [&] {
#if defined(Q4_GPU_SYCL)
                        path ? q4s_gemv_q8(q4t::queue(), f) : q4s_gemv(q4t::queue(), a);
#else
                        path ? q4g_gemv_q8((q4g_stream_t) 0, f) : q4g_gemv((q4g_stream_t) 0, a);
#endif
                    };
                    for (int i = 0; i < 3; ++i) {
                        run();
                    }
                    sync_dev();
                    int        iters = 0;
                    const auto t0    = std::chrono::steady_clock::now();
                    double     el    = 0.0;
                    do {
                        for (int i = 0; i < 20; ++i) {
                            run();
                        }
                        iters += 20;
                        sync_dev();
                        el = q4t::seconds_since(t0);
                    } while (el < 0.2);
                    us[path] = el / iters * 1e6;
                }
                q4t::note("  %-22s %-8s %2d %12.1f %10.1f %12.1f %10.1f\n", sh.name, tname(t), T, us[0],
                          gb / (us[0] * 1e-6), us[1], gb / (us[1] * 1e-6));
            }
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_gemv");
}
