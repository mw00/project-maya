// sycl/tests/mmq_parity.dp.cpp - the port's MMQ kernels (sycl/native/mmq.cpp) against ggml's own CPU dequantizer and a
// double product, for the packs' types (IQ1_S, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q5_K).
//
//   build-sycl-aot/sycl/tests/mmq_parity [--bench]
//
// maya's own test of the path (tests/hip/prefill_mmq_parity.cpp) has instances for Q2_0 only, so this is a test of the
// port's with maya's screen: a CPU double product of ggml's dequantized weights and the original activations beside the
// device's (its activations rounded to q8_1), through permuted source and destination row maps, with one row of zeros;
//   rel_l2 <= 0.04,  max_abs / ref_rms <= 0.35,  the zero row's output <= max(1e-5, 1e-4 * ref_rms),
// and no output left unwritten.  What this kernel claims beyond the screen, each pass checks too:
//   - quantize: every block's bits equal a host implementation of ggml-cuda's quantize_mmq_q8_1 (scale, sum, int8);
//   - whole tiles: an expert's output bits are the same in a launch of every expert and in a launch of itself alone
//     (the row shift and the pointer shifts are the GLM prompt path's: xq and dst passed `shift` rows back);
//   - to_f16: ggml's decode of the weights rounded to half, bit for bit.
// The geometries are the packs': GLM-5.3-Flash (n_embd 4096, n_ff 2048), DeepSeek (5120, 2304), and two small ones.
// --bench times the GLM and DeepSeek products of 2048 rows on one expert and prints them (no pass or fail).

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml.h"

#include "maya/prefill/moe_mmq.hpp"
#include "maya/prefill/moe_mmq_strata.hpp"
#include "maya/sycl_queue.hpp"

namespace {

using maya::prefill::mmq::Context;
using maya::prefill::mmq::Product;
using maya::prefill::mmq::matrix_bytes;
using maya::prefill::mmq::q8_bytes;
using maya::prefill::mmq::quantize;
using maya::prefill::mmq::supported;

constexpr int kQ8Block = 144;
constexpr int kQk = 256;
const ggml_type kTypes[] = {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                            GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K};
constexpr int kTypeCount = (int)(sizeof(kTypes) / sizeof(kTypes[0]));

const char* type_name(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S: return "IQ1_S";
        case GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
        case GGML_TYPE_IQ2_S: return "IQ2_S";
        case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
        case GGML_TYPE_IQ3_S: return "IQ3_S";
        case GGML_TYPE_IQ4_XS: return "IQ4_XS";
        case GGML_TYPE_Q5_K: return "Q5_K";
        default: return "?";
    }
}

int g_products = 0, g_blocks = 0, g_f16 = 0, g_same_bits = 0;

struct Dev {
    sycl::queue& q;
    void* p;
    Dev(sycl::queue& queue, size_t bytes) : q(queue), p(sycl::malloc_device(std::max<size_t>(bytes, 64), queue)) {
        if (!p) throw std::runtime_error("device allocation of " + std::to_string(bytes) + " bytes failed");
    }
    ~Dev() { sycl::free(p, q); }
    Dev(const Dev&) = delete;
    template <typename T>
    T* as() {
        return (T*)p;
    }
    void put(const void* src, size_t bytes) { q.memcpy(p, src, bytes).wait(); }
    void get(void* dst, size_t bytes) const { q.memcpy(dst, p, bytes).wait(); }
};

inline uint32_t bits_of(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return u;
}

inline float float_of(uint32_t u) {
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

// NaN, with a payload no kernel here writes: what a launch leaves is told from what it computed
constexpr uint32_t kUntouched = 0x7fc00001u;
constexpr const char* kSimd = "MAYA_SYCL_MMQ_SIMD";  // the library's switch between its two product kernels

bool same_bits(const std::vector<float>& a, const std::vector<float>& b);

// synthesized-but-valid blocks (random f16 scale, the rest random bytes: every bit pattern is a block), an expert each
std::vector<std::vector<uint8_t>> make_experts(ggml_type type, int64_t rows, int64_t cols, int experts, uint32_t seed) {
    const size_t rb = ggml_row_size(type, cols), ts = ggml_type_size(type);
    if (ggml_blck_size(type) != kQk || cols % kQk != 0 || rb != (size_t)(cols / kQk) * ts)
        throw std::runtime_error("make_experts: " + std::to_string((int)type) + " does not tile " + std::to_string(cols));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(1.f / 512.f, 0.5f);
    std::vector<std::vector<uint8_t>> w;
    for (int e = 0; e < experts; ++e) {
        std::vector<uint8_t> one((size_t)rows * rb);
        for (size_t b = 0; b < one.size() / ts; ++b) {
            uint8_t* blk = one.data() + b * ts;
            const uint16_t h = ggml_fp32_to_fp16((b & 1) ? scale(rng) : -scale(rng));
            blk[0] = (uint8_t)h;
            blk[1] = (uint8_t)(h >> 8);
            size_t start = 2;
            if (type == GGML_TYPE_Q5_K) {
                const uint16_t hm = ggml_fp32_to_fp16(scale(rng));
                blk[2] = (uint8_t)hm;
                blk[3] = (uint8_t)(hm >> 8);
                start = 4;
            }
            for (size_t i = start; i < ts; ++i) blk[i] = (uint8_t)byte(rng);
        }
        w.push_back(std::move(one));
    }
    return w;
}

// normal values, one row a hundred thousandth as large (half scales below the smallest normal one), the last row zeros
std::vector<float> make_activations(int rows, int64_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t)rows * cols);
    for (auto& v : x) v = nd(rng);
    if (rows > 2) std::transform(x.end() - 2 * cols, x.end() - cols, x.end() - 2 * cols, [](float v) { return v * 1e-4f; });
    std::fill(x.end() - cols, x.end(), 0.0f);
    return x;
}

std::vector<int32_t> permutation(int rows, int shift, bool reverse) {
    std::vector<int32_t> p((size_t)rows);
    for (int i = 0; i < rows; ++i)
        p[(size_t)i] = reverse ? (int32_t)((rows - 1 - i + shift) % rows) : (int32_t)((i + shift) % rows);
    return p;
}

std::vector<float> decode(const std::vector<uint8_t>& w, ggml_type type, int64_t rows, int64_t cols) {
    const ggml_type_traits* tr = ggml_get_type_traits(type);
    if (!tr || !tr->to_float) throw std::runtime_error("ggml has no CPU dequantizer for type " + std::to_string((int)type));
    const size_t rb = ggml_row_size(type, cols);
    if (w.size() != (size_t)rows * rb) throw std::runtime_error("matrix byte count mismatch");
    std::vector<float> out((size_t)rows * cols);
    for (int64_t r = 0; r < rows; ++r) tr->to_float(w.data() + (size_t)r * rb, out.data() + (size_t)r * cols, cols);
    return out;
}

// the quantizer's block as ggml-cuda defines it, in host arithmetic: the scale from the largest magnitude of each 32,
// the int8 rounded half away from zero, the sum of the floats as its eight threads add theirs
struct Q8 {
    uint16_t ds[8];
    int8_t q[128];
};

Q8 expected_block(const float* x, int64_t cols, int64_t col0) {
    Q8 b{};
    for (int k = 0; k < 4; ++k) {
        float t[8] = {}, amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = col0 + 32 * k + j < cols ? x[col0 + 32 * k + j] : 0.0f;
            t[j / 4] += v;
            amax = std::max(amax, std::fabs(v));
        }
        const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
        b.ds[2 * k] = ggml_fp32_to_fp16(amax == 0.0f ? 0.0f : 1.0f / d_inv);
        b.ds[2 * k + 1] = ggml_fp32_to_fp16(((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7])));
        for (int j = 0; j < 32; ++j) b.q[32 * k + j] = (int8_t)(int)std::round((col0 + 32 * k + j < cols ? x[col0 + 32 * k + j] : 0.0f) * d_inv);
    }
    return b;
}

struct Metrics {
    double rel_l2 = 0, max_over_rms = 0, zero_row_max = 0, ref_rms = 0;
};

// One grouped product of `counts` rows an expert, the first at sorted row `row0`, as the GLM prompt path calls it for
// a set whose rows start `shift` rows into the sorted order: the set's rows alone are quantized into the set's
// buffer (`total_rows` of them, `shift` blocks in), and xq and dst are passed `shift` rows back with bounds naming
// the set's rows in the sorted order.  Returns the outputs, a row `ld` floats apart, the rows outside the launch's
// bounds untouched (NaN).
std::vector<float> run_product(Context& ctx, sycl::queue& q, const std::string& name, ggml_type type, int64_t out_rows, int64_t cols,
                               const std::vector<std::vector<uint8_t>>& expert_weights, const std::vector<int>& counts,
                               const std::vector<float>& x, const std::vector<int32_t>& src_ids, const std::vector<int32_t>& dst_ids,
                               int row0, int shift, int64_t ld) {
    const int rows = (int)src_ids.size(), experts = (int)counts.size();
    const int n = (int)std::accumulate(counts.begin(), counts.end(), 0);  // the rows the launch's buffers hold
    const size_t expert_bytes = matrix_bytes((int)type, out_rows, cols);
    if (!supported((int)type) || experts <= 0 || n <= 0 || ld < out_rows || (int)expert_weights.size() != experts ||
        dst_ids.size() != (size_t)rows || x.size() != (size_t)rows * cols)
        throw std::runtime_error(name + ": invalid test geometry");
    std::vector<uint8_t> w((size_t)experts * expert_bytes);
    for (int e = 0; e < experts; ++e) {
        if (expert_weights[(size_t)e].size() != expert_bytes) throw std::runtime_error(name + ": expert size mismatch");
        std::copy(expert_weights[(size_t)e].begin(), expert_weights[(size_t)e].end(), w.begin() + (ptrdiff_t)((size_t)e * expert_bytes));
    }
    std::vector<int32_t> bounds((size_t)experts + 1), ids((size_t)shift + n);
    std::vector<char> covered((size_t)rows, 0);
    for (int e = 0; e < experts; ++e) {
        bounds[(size_t)e + 1] = bounds[(size_t)e] + counts[(size_t)e];
        for (int r = row0 + bounds[(size_t)e]; r < row0 + bounds[(size_t)e + 1]; ++r) covered[(size_t)r] = 1;
    }
    if (row0 + bounds.back() > rows) throw std::runtime_error(name + ": the bounds pass the last row");
    for (auto& b : bounds) b += shift;
    for (int i = 0; i < n; ++i) ids[(size_t)shift + i] = shift + dst_ids[(size_t)row0 + i];

    Dev dw(q, w.size()), dx(q, x.size() * 4), dxq(q, (size_t)q8_bytes(n, cols) + (size_t)shift * kQ8Block), dsrc(q, n * 4),
        ddst(q, ids.size() * 4), dbounds(q, bounds.size() * 4);
    const size_t ld_total = (size_t)rows * (size_t)ld;
    Dev dy(q, ld_total * 4);
    dw.put(w.data(), w.size());
    dx.put(x.data(), x.size() * 4);
    dsrc.put(src_ids.data() + row0, n * 4);
    ddst.put(ids.data(), ids.size() * 4);
    dbounds.put(bounds.data(), bounds.size() * 4);

    quantize(dx.as<float>(), dsrc.as<int32_t>(), (uint8_t*)dxq.p + (size_t)shift * kQ8Block, (int)type, cols, cols, n, &q);
    Product p;
    p.w = dw.p;
    p.type = (int)type;
    p.w_rows = out_rows;
    p.w_cols = cols;
    p.expert_bytes = expert_bytes;
    p.n = experts;
    p.xq = dxq.p;
    p.bounds = dbounds.as<int32_t>();
    p.ids = ddst.as<int32_t>();
    p.total_rows = n;
    p.max_rows = *std::max_element(counts.begin(), counts.end());
    p.dst = dy.as<float>() - (size_t)shift * (size_t)ld;
    p.ld_dst = ld;
    const std::vector<float> untouched(ld_total, float_of(kUntouched));
    const auto product = [&] {
        dy.put(untouched.data(), untouched.size() * 4);
        ctx.run(p, &q);
        q.wait_and_throw();
    };
    // the library picks its product kernel by MAYA_SYCL_MMQ_SIMD: 1 the SIMD one, else the matrix units'.  The other
    // kernel on the same rows: the same bits
    const char* const was = std::getenv(kSimd);
    std::vector<float> got(ld_total), other(ld_total);
    product();
    dy.get(got.data(), got.size() * 4);
    if (was && was[0] == '1') unsetenv(kSimd);
    else setenv(kSimd, "1", 1);
    product();
    dy.get(other.data(), other.size() * 4);
    if (was) setenv(kSimd, was, 1);
    else unsetenv(kSimd);
    if (!same_bits(got, other)) throw std::runtime_error(name + ": the two product kernels give different bits");
    ++g_same_bits;

    const int cblks = (int)maya::prefill::mmq_strata::blocks(1, cols);
    std::vector<uint8_t> xq((size_t)(cblks * n + shift) * kQ8Block);
    dxq.get(xq.data(), xq.size());
    int differing = 0;
    for (int i = 0; i < n && differing < 5; ++i)
        for (int cb = 0; cb < cblks; ++cb) {
            const Q8 got = *(const Q8*)(xq.data() + ((size_t)cb * n + shift + i) * kQ8Block);
            const Q8 want = expected_block(x.data() + (size_t)src_ids[(size_t)row0 + i] * cols, cols, (int64_t)cb * 128);
            if (std::memcmp(got.ds, want.ds, sizeof want.ds) != 0 || std::memcmp(got.q, want.q, sizeof want.q) != 0) {
                if (differing == 0)
                    std::printf("  quantizer: row %d column block %d differs: ds got %04x%04x%04x%04x%04x%04x%04x%04x want %04x%04x%04x%04x%04x%04x%04x%04x; q[0..3] got %d %d %d %d want %d %d %d %d\n",
                                row0 + i, cb, got.ds[0], got.ds[1], got.ds[2], got.ds[3], got.ds[4], got.ds[5], got.ds[6], got.ds[7], want.ds[0], want.ds[1],
                                want.ds[2], want.ds[3], want.ds[4], want.ds[5], want.ds[6], want.ds[7], got.q[0], got.q[1], got.q[2], got.q[3],
                                want.q[0], want.q[1], want.q[2], want.q[3]);
                ++differing;
            }
        }
    if (differing != 0) throw std::runtime_error(name + ": the quantizer's blocks are not ggml-cuda's");
    g_blocks += n * cblks;

    std::vector<double> ref(ld_total, std::numeric_limits<double>::quiet_NaN());
    for (int e = 0; e < experts; ++e) {
        const std::vector<float> wd = decode(expert_weights[(size_t)e], type, out_rows, cols);
        for (int r = row0 + bounds[(size_t)e] - shift; r < row0 + bounds[(size_t)e + 1] - shift; ++r) {
            const float* xr = x.data() + (size_t)src_ids[(size_t)r] * cols;
            double* out = ref.data() + (size_t)dst_ids[(size_t)r] * (size_t)ld;
            for (int64_t o = 0; o < out_rows; ++o) {
                const float* wr = wd.data() + (size_t)o * cols;
                double acc = 0;
                for (int64_t k = 0; k < cols; ++k) acc += (double)wr[k] * (double)xr[k];
                out[o] = acc;
            }
        }
    }
    double err2 = 0, ref2 = 0, max_abs = 0, zero_max = 0;
    std::vector<int> bad_r, bad_o;
    for (int r = 0; r < rows; ++r) {
        const size_t row = (size_t)dst_ids[(size_t)r] * (size_t)ld;
        if (!covered[(size_t)r]) {
            for (int64_t o = 0; o < ld; ++o)
                if (!std::isnan(got[row + o])) throw std::runtime_error(name + ": a row outside the launch's bounds was written");
            continue;
        }
        for (int64_t o = 0; o < out_rows; ++o) {
            if (!std::isfinite(got[row + o]) || !std::isfinite(ref[row + o])) {
                bad_r.push_back(r);
                bad_o.push_back((int)o);
                continue;
            }
            const double d = (double)got[row + o] - ref[row + o];
            err2 += d * d;
            ref2 += ref[row + o] * ref[row + o];
            max_abs = std::max(max_abs, std::fabs(d));
        }
        const float* xr = x.data() + (size_t)src_ids[(size_t)r] * cols;
        if (std::all_of(xr, xr + cols, [](float v) { return v == 0.0f; }))
            for (int64_t o = 0; o < out_rows; ++o) zero_max = std::max(zero_max, (double)std::fabs(got[row + o]));
        for (int64_t o = out_rows; o < ld; ++o)
            if (!std::isnan(got[row + o])) throw std::runtime_error(name + ": a column past ld_dst was written");
    }
    const int judged = (int)std::accumulate(covered.begin(), covered.end(), 0);
    if (!bad_r.empty()) {
        std::string where;
        for (size_t i = 0; i < std::min<size_t>(bad_r.size(), 32); ++i)
            where += "(" + std::to_string(bad_r[i]) + "," + std::to_string(bad_o[i]) +
                       (bits_of(got[(size_t)dst_ids[(size_t)bad_r[i]] * (size_t)ld + bad_o[i]]) == kUntouched ? ",unwritten) "
                            : "," + std::to_string(got[(size_t)dst_ids[(size_t)bad_r[i]] * (size_t)ld + bad_o[i]]) + ") ");
        throw std::runtime_error(name + ": " + std::to_string(bad_r.size()) + " outputs not finite (sorted row, column): " + where);
    }
    Metrics m;
    m.ref_rms = std::sqrt(ref2 / (double)judged * 1.0 / (double)out_rows);
    m.rel_l2 = m.ref_rms > 0 ? std::sqrt(err2 / ((double)judged * out_rows)) / m.ref_rms : std::sqrt(err2);
    m.max_over_rms = m.ref_rms > 0 ? max_abs / m.ref_rms : max_abs;
    m.zero_row_max = zero_max;
    std::printf("%s: type=%d out_rows=%lld cols=%lld rows=%d experts=%d shift=%d ref_rms=%.4g rel_l2=%.3g max_abs/ref_rms=%.3g zero_row_max=%.3g\n",
                name.c_str(), (int)type, (long long)out_rows, (long long)cols, rows, experts, shift, m.ref_rms, m.rel_l2, m.max_over_rms,
                m.zero_row_max);
    if (m.rel_l2 > 0.04 || m.max_over_rms > 0.35 || m.zero_row_max > std::max(1e-5, 1e-4 * m.ref_rms))
        throw std::runtime_error(name + ": parity screen failed");
    ++g_products;
    return got;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

// every pass of one type on one geometry: maya's batches and larger ones, the row shift, and the whole-tiles check
void check_products(Context& ctx, sycl::queue& q, ggml_type type, int64_t out_rows, int64_t cols, const char* what,
                    const std::vector<std::vector<int>>& batches) {
    const int most = (int)std::max_element(batches.begin(), batches.end(),
                                           [](const std::vector<int>& a, const std::vector<int>& b) { return a.size() < b.size(); })
                        ->size();
    const auto experts = make_experts(type, out_rows, cols, most, 100u + (uint32_t)type * 7u + (uint32_t)cols);
    int trial = 0;
    for (const std::vector<int>& counts : batches) {
        const int rows = (int)std::accumulate(counts.begin(), counts.end(), 0), n = (int)counts.size();
        const std::vector<float> x = make_activations(rows, cols, 1000u + (uint32_t)trial);
        const std::vector<int32_t> src = permutation(rows, trial + 1, false), dst = permutation(rows, trial + 2, true);
        const std::string name = std::string(what) + "-" + type_name(type) + "-pass" + std::to_string(trial);
        const int64_t ld = out_rows + (trial % 2 ? 5 : 0);
        const int shift = trial % 3;
        const std::vector<std::vector<uint8_t>> weights(experts.begin(), experts.begin() + n);
        const std::vector<float> grouped = run_product(ctx, q, name, type, out_rows, cols, weights, counts, x, src, dst, 0, shift, ld);

        // whole tiles: the same product again, and one launch an expert (each with its own row shift): the same bits
        if (!same_bits(grouped, run_product(ctx, q, name + "-again", type, out_rows, cols, weights, counts, x, src, dst, 0, shift, ld)))
            throw std::runtime_error(name + ": two launches of one product gave different bits");
        ++g_same_bits;

        if (n > 1) {
            int lo = 0;
            for (int e = 0; e < n; ++e) {
                if (counts[(size_t)e] <= 0) continue;
                const std::vector<float> alone = run_product(ctx, q, name + "-expert" + std::to_string(e), type, out_rows, cols,
                                                             {experts[(size_t)e]}, {counts[(size_t)e]}, x, src, dst, lo, shift + lo, ld);
                for (int r = lo; r < lo + counts[(size_t)e]; ++r)
                    if (std::memcmp(&alone[(size_t)dst[(size_t)r] * ld], &grouped[(size_t)dst[(size_t)r] * ld], (size_t)out_rows * 4) != 0)
                        throw std::runtime_error(name + ": expert " + std::to_string(e) + " has other bits in a launch of its own");
                lo += counts[(size_t)e];
            }
            ++g_same_bits;
        }
        ++trial;
    }
}

void check_queries() {
    using maya::prefill::mmq::built;
    using maya::prefill::mmq::glu_supported;
    using maya::prefill::mmq::q8_block_bytes;
    using maya::prefill::mmq::set_whole_tiles;
    using maya::prefill::mmq::to_f16_supported;
    using maya::prefill::mmq::whole_tiles;
    const std::string who = "queries";
    if (!built()) throw std::runtime_error(who + ": built() is false");
    for (ggml_type t : kTypes)
        if (!supported((int)t) || !to_f16_supported((int)t)) throw std::runtime_error(who + ": type " + std::to_string((int)t) + " is not covered");
    for (ggml_type t : {GGML_TYPE_Q2_0, GGML_TYPE_IQ1_M, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_F16})
        if (supported((int)t) || to_f16_supported((int)t)) throw std::runtime_error(who + ": type " + std::to_string((int)t) + " is covered");
    if (q8_block_bytes() != kQ8Block || maya::prefill::mmq_strata::block_bytes() != kQ8Block) throw std::runtime_error(who + ": a q8 block is not 144 bytes");
    for (ggml_type t : kTypes) {
        if (maya::prefill::mmq_strata::ds_halves((int)t) != 8) throw std::runtime_error(who + ": ds_halves of a covered type is not 8");
        for (int64_t rows : {1, 7, 2048})
            for (int64_t cols : {2048, 2304, 4096, 5120}) {
                if (matrix_bytes((int)t, rows, cols) != (size_t)rows * ggml_row_size(t, cols)) throw std::runtime_error(who + ": matrix_bytes");
                const int64_t padded = (cols + 511) / 512 * 512;
                if (q8_bytes(rows, cols) != (size_t)(padded / 128 * rows + 128) * kQ8Block ||
                    maya::prefill::mmq_strata::blocks(rows, cols) != padded / 128 * rows)
                    throw std::runtime_error(who + ": q8_bytes or mmq_strata::blocks");
            }
    }
    if (glu_supported(GGML_TYPE_IQ1_S, 2048)) throw std::runtime_error(who + ": glu_supported is true");
    if (!whole_tiles() || !set_whole_tiles(false) || whole_tiles() || set_whole_tiles(true) || !whole_tiles())
        throw std::runtime_error(who + ": set_whole_tiles / whole_tiles");
    std::printf("queries: built, %d types covered, sizes as ggml's, whole tiles on\n", kTypeCount);
}

// to_f16 against ggml's decode rounded to half; iota; swiglu; gather_native; a refused stride
void check_helpers(Context& ctx, sycl::queue& q) {
    for (ggml_type type : kTypes) {
        const int64_t rows = 33, cols = 1536, n = rows * cols;
        const auto w = make_experts(type, rows, cols, 1, 77u)[0];
        std::vector<float> f = decode(w, type, rows, cols);
        std::vector<uint16_t> ref((size_t)n);
        for (int64_t i = 0; i < n; ++i) ref[(size_t)i] = ggml_fp32_to_fp16(f[(size_t)i]);
        Dev dw(q, w.size()), dy(q, (size_t)n * 2);
        // (ToF16Fast writes 64-bit words from an even weight address: the buffers here line up, or it would not run)
        if (((uintptr_t)dw.p & 1) != 0 || ((uintptr_t)dy.p & 7) != 0)
            throw std::runtime_error("to_f16: the buffers do not line up for the fast dequantizer");
        dw.put(w.data(), w.size());
        const std::vector<uint16_t> bad((size_t)n, 0xDEAD);
        dy.put(bad.data(), bad.size() * 2);
        if (!maya::prefill::mmq::to_f16((int)type, dw.p, dy.as<uint16_t>(), n, &q)) throw std::runtime_error("to_f16: not covered");
        q.wait_and_throw();
        std::vector<uint16_t> got((size_t)n);
        dy.get(got.data(), got.size() * 2);
        for (int64_t i = 0; i < n; ++i)
            if (got[(size_t)i] != ref[(size_t)i])
                throw std::runtime_error("to_f16: value " + std::to_string(i) + " of type " + std::to_string((int)type) + " is " +
                                         std::to_string(got[(size_t)i]) + ", ggml's rounded to half is " + std::to_string(ref[(size_t)i]));
        g_f16 += (int)n;
    }
    std::printf("to_f16: %d values of %d types, ggml's decode rounded to half, bit for bit\n", g_f16, kTypeCount);

    const int64_t n = 1000003;
    std::vector<int32_t> iota((size_t)n);
    {
        Dev d(q, n * 4);
        std::vector<int32_t> bad((size_t)n, -1);
        d.put(bad.data(), bad.size() * 4);
        maya::prefill::mmq::iota(d.as<int32_t>(), n, &q);
        q.wait_and_throw();
        d.get(iota.data(), iota.size() * 4);
    }
    for (int64_t i = 0; i < n; ++i)
        if (iota[(size_t)i] != (int32_t)i) throw std::runtime_error("iota: value " + std::to_string(i));

    for (bool interleaved : {false, true}) {
        const int64_t rows = 37, n_ff = 129;
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.f, 2.f);
        std::vector<float> gu((size_t)rows * 2 * n_ff), h((size_t)rows * n_ff);
        for (auto& v : gu) v = nd(rng);
        Dev dgu(q, gu.size() * 4), dh(q, h.size() * 4);
        dgu.put(gu.data(), gu.size() * 4);
        maya::prefill::mmq::swiglu(dgu.as<float>(), dh.as<float>(), rows, n_ff, interleaved, &q);
        q.wait_and_throw();
        dh.get(h.data(), h.size() * 4);
        double worst = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t k = 0; k < n_ff; ++k) {
                const double g = gu[(size_t)r * 2 * n_ff + (interleaved ? 2 * k : k)], u = gu[(size_t)r * 2 * n_ff + (interleaved ? 2 * k + 1 : n_ff + k)];
                worst = std::max(worst, std::fabs((h[(size_t)r * n_ff + k] - g / (1.0 + std::exp(-g)) * u) / (1.0 + std::fabs(h[(size_t)r * n_ff + k]))));
            }
        if (worst > 1e-6) throw std::runtime_error("swiglu: worst relative difference " + std::to_string(worst));
    }

    {
        const size_t na = 48 * 1024 + 16, nc = 16 * 1024;
        std::mt19937 rng(9);
        std::vector<uint8_t> gate(na), up(na), down(nc), got(na + na + nc);
        for (auto& v : gate) v = (uint8_t)rng();
        for (auto& v : up) v = (uint8_t)rng();
        for (auto& v : down) v = (uint8_t)rng();
        Dev dg(q, na), du(q, na), dd(q, nc), dst(q, got.size());
        dg.put(gate.data(), na);
        du.put(up.data(), na);
        dd.put(down.data(), nc);
        maya::prefill::mmq::gather_native(dg.p, du.p, na, dd.p, nc, dst.p, (uint8_t*)dst.p + 2 * na, &q);
        q.wait_and_throw();
        dst.get(got.data(), got.size());
        if (std::memcmp(got.data(), gate.data(), na) != 0 || std::memcmp(got.data() + na, up.data(), na) != 0 ||
            std::memcmp(got.data() + 2 * na, down.data(), nc) != 0)
            throw std::runtime_error("gather_native: the bytes are not gate, then up, then down");
    }

    {
        const int64_t out_rows = 128, cols = 512;
        const auto w = make_experts(GGML_TYPE_IQ1_S, out_rows, cols, 1, 3);
        const std::vector<float> x = make_activations(3, cols, 11);
        const std::vector<int32_t> id = {0, 1, 2};
        const size_t expert_bytes = matrix_bytes(GGML_TYPE_IQ1_S, out_rows, cols);
        Dev dw(q, expert_bytes), dx(q, x.size() * 4), dxq(q, q8_bytes(3, cols)), did(q, 12), db(q, 8), dy(q, 3 * out_rows * 4);
        dw.put(w[0].data(), expert_bytes);
        dx.put(x.data(), x.size() * 4);
        did.put(id.data(), 12);
        const int32_t bounds[2] = {0, 3};
        db.put(bounds, 8);
        const std::vector<float> nan(3 * out_rows, std::numeric_limits<float>::quiet_NaN());
        dy.put(nan.data(), nan.size() * 4);
        quantize(dx.as<float>(), did.as<int32_t>(), dxq.p, GGML_TYPE_IQ1_S, cols, cols, 3, &q);
        Product p;
        p.w = dw.p;
        p.type = GGML_TYPE_IQ1_S;
        p.w_rows = out_rows;
        p.w_cols = cols;
        p.expert_bytes = expert_bytes + 1;  // not a whole block
        p.n = 1;
        p.xq = dxq.p;
        p.bounds = db.as<int32_t>();
        p.ids = did.as<int32_t>();
        p.total_rows = 3;
        p.max_rows = 3;
        p.dst = dy.as<float>();
        p.ld_dst = out_rows;
        const int before = maya::prefill::mmq::launch_errors();
        ctx.run(p, &q);
        q.wait_and_throw();
        std::vector<float> got(3 * out_rows);
        dy.get(got.data(), got.size() * 4);
        if (maya::prefill::mmq::launch_errors() != before + 1 || !std::all_of(got.begin(), got.end(), [](float v) { return std::isnan(v); }))
            throw std::runtime_error("a stride that is not whole blocks was not refused without a launch");
        std::printf("refused stride: counted (the line above is that refusal), nothing written\n");
    }
    std::printf("iota, swiglu (both layouts), gather_native: as the host computes them\n");
}

void bench(Context& ctx, sycl::queue& q) {
    struct Shape {
        ggml_type type;
        int64_t out_rows, cols;
        int experts, rows_e;
        const char* what;
    };
    const Shape shapes[] = {{GGML_TYPE_IQ1_S, 4096, 4096, 8, 256, "GLM gate/up 4096x4096"},
                            {GGML_TYPE_IQ1_S, 4096, 2048, 8, 256, "GLM down 4096x2048"},
                            {GGML_TYPE_IQ1_S, 4608, 5120, 8, 256, "DeepSeek gate/up 4608x5120"},
                            {GGML_TYPE_IQ2_XXS, 5120, 2304, 8, 256, "DeepSeek down 5120x2304"},
                            {GGML_TYPE_IQ2_S, 4096, 4096, 8, 256, "GLM gate/up 4096x4096, IQ2_S"},  // two scales a 32
                            {GGML_TYPE_IQ3_XXS, 4096, 4096, 8, 256, "GLM gate/up 4096x4096, IQ3_XXS"},
                            {GGML_TYPE_IQ3_S, 4096, 4096, 8, 256, "Maya-L gate/up 4096x4096, IQ3_S"},
                            {GGML_TYPE_IQ3_S, 4096, 2048, 8, 256, "GLM down 4096x2048, IQ3_S"},
                            {GGML_TYPE_IQ4_XS, 4096, 2048, 8, 256, "Maya-L down 4096x2048, IQ4_XS"},
                            {GGML_TYPE_Q5_K, 4096, 2048, 8, 256, "Maya-L down 4096x2048, Q5_K"},
                            {GGML_TYPE_IQ1_S, 4096, 4096, 1, 32, "GLM gate/up 4096x4096, one pass"}};  // the last: 256 sub-groups, nothing behind them
    for (const Shape& s : shapes) {
        const int experts = s.experts, rows_e = s.rows_e, rows = experts * rows_e;
        const auto w = make_experts(s.type, s.out_rows, s.cols, experts, 42);
        const std::vector<float> x = make_activations(rows, s.cols, 43);
        std::vector<uint8_t> wall;
        for (const auto& one : w) wall.insert(wall.end(), one.begin(), one.end());
        const size_t expert_bytes = matrix_bytes((int)s.type, s.out_rows, s.cols);
        std::vector<int32_t> bounds(experts + 1), ids((size_t)rows);
        for (int e = 0; e < experts; ++e) bounds[(size_t)e + 1] = bounds[(size_t)e] + rows_e;
        for (int r = 0; r < rows; ++r) ids[(size_t)r] = r;
        Dev dw(q, wall.size()), dx(q, x.size() * 4), dxq(q, q8_bytes(rows, s.cols)), did(q, ids.size() * 4), db(q, bounds.size() * 4),
            dy(q, (size_t)rows * (size_t)s.out_rows * 4);
        dw.put(wall.data(), wall.size());
        dx.put(x.data(), x.size() * 4);
        did.put(ids.data(), ids.size() * 4);
        db.put(bounds.data(), bounds.size() * 4);
        Product p;
        p.w = dw.p;
        p.type = (int)s.type;
        p.w_rows = s.out_rows;
        p.w_cols = s.cols;
        p.expert_bytes = expert_bytes;
        p.n = experts;
        p.xq = dxq.p;
        p.bounds = db.as<int32_t>();
        p.ids = did.as<int32_t>();
        p.total_rows = rows;
        p.max_rows = rows_e;
        p.dst = dy.as<float>();
        p.ld_dst = s.out_rows;
        using Clock = std::chrono::steady_clock;
        const double macs = (double)rows * (double)s.out_rows * (double)s.cols;
        for (const char* kernel : {"matrix units", "SIMD"}) {
            if (kernel[0] == 'S') setenv(kSimd, "1", 1);
            else unsetenv(kSimd);
            double best_product = 1e9, best_quantize = 1e9;
            for (int rep = 0; rep < 4; ++rep) {
                q.wait();
                auto t0 = Clock::now();
                quantize(dx.as<float>(), nullptr, dxq.p, (int)s.type, s.cols, s.cols, rows, &q);
                q.wait();
                auto t1 = Clock::now();
                ctx.run(p, &q);
                q.wait();
                auto t2 = Clock::now();
                best_quantize = std::min(best_quantize, std::chrono::duration<double, std::milli>(t1 - t0).count());
                best_product = std::min(best_product, std::chrono::duration<double, std::milli>(t2 - t1).count());
            }
            std::printf("bench %s: %d experts x %d rows, %s kernel: quantize %.2f ms, product %.2f ms = %.0f GMAC/s\n", s.what, experts,
                        rows_e, kernel, best_quantize, best_product, macs / best_product / 1e6);
        }
    }
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--bench") != 0)) {
        std::fprintf(stderr, "usage: mmq_parity [--bench]\n");
        return 2;
    }
    maya::gpuport::require_gpu("mmq_parity");
    sycl::queue q = *dpct::get_current_device().create_queue(true);
    std::printf("mmq_parity on %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    Context ctx;
    if (argc == 2) {
        bench(ctx, q);
        return 0;
    }
    check_queries();
    const std::vector<std::vector<int>> maya_batches{{1, 3, 3}, {4, 1, 2}, {2, 3}};
    const std::vector<std::vector<int>> more_batches{{0, 5, 0, 9}, {1}, {4, 0, 1}, {9, 9, 9, 9, 9, 9, 9, 9}};
    for (ggml_type type : kTypes) {
        check_products(ctx, q, type, 4096, 4096, "glm-gate-up", maya_batches);
        check_products(ctx, q, type, 4096, 2048, "glm-down", maya_batches);
        check_products(ctx, q, type, 4608, 5120, "ds-gate-up", maya_batches);
        check_products(ctx, q, type, 5120, 2304, "ds-down", maya_batches);
        check_products(ctx, q, type, 96, 768, "small", more_batches);
        check_products(ctx, q, type, 512, 1024, "wide", {{259, 2, 61}, {1, 400}, {17, 1, 1, 1}});
        check_products(ctx, q, type, 4096, 4096, "glm-gate-up-wide", {{70, 1, 5}});
    }
    check_helpers(ctx, q);
    std::printf("mmq_parity passed: %d products screened, %d q8 blocks bit for bit, %d same-bits checks, %d values to_f16\n", g_products,
                g_blocks, g_same_bits, g_f16);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "mmq_parity failed: %s\n", e.what());
    return 1;
}
