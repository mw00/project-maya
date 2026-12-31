// Project Maya - qwen4moe
//
// Tests of the CPU kernel lane (maya-core/cpu/q4_cpu.h, docs/maya-core/CPU_LANE.md) on every lane this CPU runs.
// Parts (each named in its lines; `q4_test_cpu_lane <part> ...` runs only those, e.g. `q4_test_cpu_lane Q4_K moe`):
//   lanes     dispatch: generic first, every lane named, the reference's lane switch
//   quant     the q8_32 / q8_256 activation quantizers against an independent implementation of their definition,
//             the same bytes in every lane and with a thread pool, the rounding bound d / 2
//   <TYPE>    one part per lane type (F32 ... IQ1_M) and one for the scalar path ("scalar"): rows of the real widths
//             (2048, 512, 4096, 8192, 1152, 4304, 4608 where the block divides; 4301 for the tail of F32/F16/BF16) with
//             edge cases (zero, huge, tiny and NaN/Inf scales or values, a distinct last block), times activations with
//             edge cases (zero and tiny blocks, a huge block, a large last block, NaN, Inf). For each vec_dot:
//               - F32/F16/BF16 and the scalar path: the bits of the reference's dot product (q4_ref.cpp dot());
//               - quantized: the lane's arithmetic is exact but for its FP32 roundings,
//                   |dot - sum_j w_j * (d_b q_j)| <= 2 u (nb / 8 + 8) M   (u = 2^-24, M = sum_j |w_j d_b q_j| with
//                                                                          the min part of Q4_K/Q5_K/Q5_1 counted apart)
//                 and the activation rounding is the only other error against q4_quant's dot_row_f32:
//                   |dot - dot_row_f32| <= sum_j |w_j| (d_b / 2 + 3 u |x_j|) + 2 u (nb / 8 + 8) M + 40 u sum_j |w_j x_j|
//               - every lane the same bits as the generic one (NaN as NaN);
//             then matvec and matmul (1, 7 and 64 tokens, 1 and 4 threads): bit-identical with vec_dot.
//   moe       moe_ffn on synthetic layers (the real model's types, merged gate_up, gate and up of different types,
//             duplicate experts, experts without tokens, k_use < k, no shared expert, a shared expert without gate;
//             N = 1, 7, 64): the bits of the same layer composed from vec_dot and the reference's float operations, with
//             1 and 4 threads; F32/F16/BF16 layers the bits of the FP32 reference arithmetic, quantized ones within a
//             relative error of it; an expert id out of range throws.
//   models    the tiny models through q4_ref with and without the lane: F32/F16/BF16 models give the same logits bit for
//             bit, quantized ones agree on the top token and stay within a relative error (skipped, with a note, without
//             bench/qwen4moe/q4tiny-*.gguf: tools/qwen4/make_tiny_gguf.py)
// --override (run by ctest with MAYA_Q4_CPU_LANE=generic|avx2|avx512|off): the variable's effect only, plus a smoke test.

#include "cpu/q4_cpu.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_ref.h"
#include "q4_threads.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace {

namespace cpu = q4::cpu;
namespace wt  = q4::cpu::wt;

using vecf = std::vector<float>;
using vecb = std::vector<uint8_t>;

// ---------------------------------------------------------------------------------------------------------------
// checks

int         g_checks = 0, g_failed = 0, g_part_failed = 0;
std::string g_part;

#define CHECKF(cond, ...)                                                                  \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            ++g_failed;                                                                    \
            if (++g_part_failed <= 12) {                                                   \
                std::printf("FAIL %s: ", g_part.c_str());                                  \
                std::printf(__VA_ARGS__);                                                  \
                std::printf("  (line %d)\n", __LINE__);                                    \
            }                                                                              \
        }                                                                                  \
    } while (0)

const float  k_nan = std::numeric_limits<float>::quiet_NaN();
const float  k_inf = std::numeric_limits<float>::infinity();
const double k_u   = 1.0 / 16777216.0;  // 2^-24, the unit roundoff of FP32

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
// the same bits, or both NaN
bool same(float a, float b) { return bits(a) == bits(b) || (std::isnan(a) && std::isnan(b)); }

// deterministic numbers, the same on every platform
struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float   uniform() { return (float) ((double) (next() >> 40) * (1.0 / 16777216.0)); }  // [0, 1)
    float   normal() { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
    uint8_t byte() { return (uint8_t) (next() >> 56); }
    int     below(int n) { return (int) (next() % (uint64_t) n); }
};

// q4_ref.cpp's dot(): eight partial sums, reduced pairwise, then the tail
float ref_dot(const float * a, const float * b, int64_t n) {
    float   acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t i      = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// types

const uint32_t k_types[] = {wt::F32,    wt::F16,    wt::BF16,   wt::Q4_0,   wt::Q8_0,    wt::Q5_1,   wt::IQ4_NL,
                            wt::Q4_K,   wt::Q5_K,   wt::Q6_K,   wt::IQ4_XS, wt::IQ3_XXS, wt::IQ3_S,
                            wt::IQ2_XXS, wt::IQ2_XS, wt::IQ2_S, wt::IQ1_S,  wt::IQ1_M};
// scalar-path types (decoded and dotted in FP32 as the reference does)
const uint32_t k_scalar_types[] = {q4::T_Q4_1, q4::T_Q5_0, q4::T_Q2_K, q4::T_Q3_K, q4::T_MXFP4};

const int64_t k_widths[] = {2048, 512, 4096, 8192, 1152, 4304, 4608};

bool is_ftype(uint32_t t) { return t == wt::F32 || t == wt::F16 || t == wt::BF16; }
bool has_min(uint32_t t) { return t == wt::Q4_K || t == wt::Q5_K || t == wt::Q5_1; }
int64_t blk(uint32_t t) { return q4::get_type_info(t)->block; }
int64_t blk_bytes(uint32_t t) { return q4::get_type_info(t)->bytes; }

std::string upper(const char * s) {
    std::string r = s;
    for (char & c : r) {
        c = (char) std::toupper((unsigned char) c);
    }
    return r;
}
std::string tname(uint32_t t) { return upper(q4::type_name(t)); }

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) v;
    p[1] = (uint8_t) (v >> 8);
}
uint16_t get16(const uint8_t * p) { return (uint16_t) (p[0] | (p[1] << 8)); }

// the FP16 scale fields of a block: d (and dmin, or Q5_1's m); IQ1_M spreads d over the top nibbles of its scales
void set_scales(uint32_t t, uint8_t * b, uint16_t d, uint16_t dmin) {
    switch (t) {
        case wt::Q6_K: put16(b + 208, d); break;
        case wt::IQ1_M:
            for (int i = 0; i < 4; ++i) {
                const uint16_t s = get16(b + 48 + 2 * i);
                put16(b + 48 + 2 * i, (uint16_t) ((s & 0x0FFF) | (((d >> (4 * i)) & 0xF) << 12)));
            }
            break;
        case q4::T_Q2_K: put16(b + 80, d); put16(b + 82, dmin); break;
        case q4::T_MXFP4: b[0] = (uint8_t) (d == 0 ? 0 : d == 0x7BFF ? 0xE0 : 0x7F); break;  // E8M0 exponent
        case q4::T_Q3_K: put16(b + 108, d); break;
        default:
            put16(b, d);
            if (has_min(t)) {
                put16(b + 2, dmin);
            }
    }
}

// weight cases: the scale fields of a row (the quantized types) or its values (F32/F16/BF16)
enum wcase { w_normal, w_zero, w_huge, w_tiny, w_last, w_special, k_wcases };
const char * wcase_name[] = {"normal", "zero scales", "huge scales", "tiny scales", "distinct last block",
                             "NaN/Inf/huge values"};

std::vector<int> wcases_of(uint32_t t) {
    if (is_ftype(t)) {
        return {w_normal, w_special};
    }
    return {w_normal, w_zero, w_huge, w_tiny, w_last};
}

uint16_t f16(float v) { return q4::fp32_to_fp16(v); }

// one row of n values of type t in case c
vecb make_row(uint32_t t, int64_t n, int c, rng & R) {
    const int64_t rb = (int64_t) q4::row_bytes(t, n);
    vecb          row((size_t) rb);
    if (is_ftype(t)) {
        vecf v((size_t) n);
        for (auto & x : v) {
            x = R.normal() * 0.05f;
        }
        if (c == w_special) {
            v[3]                 = k_nan;
            v[(size_t) n / 2]    = k_inf;
            v[(size_t) n - 1]    = -k_inf;  // the last value (in the tail when n % 8 != 0)
            v[(size_t) n / 3]    = t == wt::F16 ? 60000.0f : 1e30f;
            v[(size_t) n / 3 + 1] = 1e-41f;  // FP32 subnormal (0 in F16)
        }
        q4::quantize_row(t, v.data(), row.data(), n);
        return row;
    }
    const int64_t nb = n / blk(t), bb = blk_bytes(t);
    if (q4::quant_can_quantize(t)) {
        vecf v((size_t) n);
        for (auto & x : v) {
            x = R.normal() * 0.05f + (t == q4::T_Q4_1 || t == wt::Q5_1 ? 0.01f : 0.0f);
        }
        q4::quantize_row(t, v.data(), row.data(), n);
    } else {
        for (auto & b : row) {
            b = R.byte();
        }
    }
    for (int64_t i = 0; i < nb; ++i) {
        uint8_t * b = row.data() + i * bb;
        if (q4::quant_can_quantize(t) && (c == w_normal || (c == w_zero && (i & 1)) || (c == w_last && i + 1 < nb))) {
            continue;  // the quantizer's own scales
        }
        uint16_t d = f16(0.0005f + R.uniform() * 0.0045f), dm = f16(R.uniform() * 0.002f);
        if (t == wt::Q5_1) {
            dm = f16((R.uniform() - 0.5f) * 0.004f);
        }
        if (c == w_zero && !(i & 1)) {
            d = dm = 0;
        } else if (c == w_huge || (c == w_last && i + 1 == nb)) {
            d = dm = 0x7BFF;  // 65504
        } else if (c == w_tiny) {
            d  = (uint16_t) (1 + R.below(0x3FF));  // FP16 subnormals
            dm = (uint16_t) (1 + R.below(0x3FF));
        }
        set_scales(t, b, d, dm);
        if (t == wt::Q8_0 && (c == w_huge || c == w_last)) {
            // the extreme bytes a GGUF may hold: -128 puts |w| = 128 into vpmaddubsw / vpdpbusd (2 * 128 * 127 fits)
            for (int j = 0; j < 12; ++j) {
                b[2 + j] = j < 8 ? 0x80 : 0x7F;
            }
        }
    }
    return row;
}

// activation cases
enum acase { a_normal, a_zero_tiny, a_huge, a_last, a_nan, a_inf, k_acases };
const char * acase_name[] = {"normal", "zero and tiny blocks", "huge block", "large last block", "NaN", "Inf"};

vecf make_act(int64_t n, int c, rng & R) {
    vecf x((size_t) n);
    for (int64_t j = 0; j < n; ++j) {
        x[(size_t) j] = R.normal() * (j % 97 == 13 ? 20.0f : 1.0f);
    }
    const int64_t B = n >= 1024 ? 256 : 32;
    switch (c) {
        case a_zero_tiny:
            for (int64_t j = 0; j < B; ++j) {
                x[(size_t) j]     = 0.0f;
                x[(size_t) (B + j)] = R.normal() * 1e-31f;  // below k_act_tiny: read as zero
            }
            break;
        case a_huge:
            for (int64_t j = B; j < 2 * B && j < n; ++j) {
                x[(size_t) j] *= 1e15f;
            }
            break;
        case a_last:
            for (int64_t j = n - std::min<int64_t>(n, 256); j < n; ++j) {
                x[(size_t) j] *= 1000.0f;
            }
            break;
        case a_nan: x[(size_t) n / 3] = k_nan; break;
        case a_inf: x[(size_t) n - 1] = k_inf; break;
        default: break;
    }
    return x;
}

bool all_finite(const vecf & v) {
    for (float f : v) {
        if (!std::isfinite(f)) {
            return false;
        }
    }
    return true;
}

// one activation row of a lane, in the type's format
struct act_one {
    cpu::act_rows rows;
    const cpu::act_row & set(const cpu::lane & ln, uint32_t type, const vecf & x) {
        cpu::act_format f = cpu::act_format_of(type);
        rows.set(ln, f == cpu::act_format::none ? cpu::act_format::f32 : f, x.data(), (int64_t) x.size(), 1,
                 (int64_t) x.size());
        return rows.row(0);
    }
};

// ---------------------------------------------------------------------------------------------------------------
// part: lanes

std::vector<const cpu::lane *> g_lanes;

void part_lanes() {
    const cpu::cpu_features & f = cpu::features();
    std::printf("cpu: x86 %d, avx %d avx2 %d fma %d f16c %d, avx512 f %d bw %d vl %d dq %d vnni %d, avx-vnni %d, "
                "os ymm %d zmm %d\n",
                f.x86, f.avx, f.avx2, f.fma, f.f16c, f.avx512f, f.avx512bw, f.avx512vl, f.avx512dq, f.avx512vnni,
                f.avxvnni, f.os_avx, f.os_avx512);
    CHECKF(!g_lanes.empty() && g_lanes[0]->level == cpu::isa::generic, "the generic lane is not first");
    CHECKF(cpu::lane_for(cpu::isa::generic) != nullptr, "no generic lane");
    for (const cpu::lane * l : g_lanes) {
        CHECKF(cpu::lane_for(l->level) == l, "lane_for(%s) is not the listed lane", cpu::isa_name(l->level));
        std::printf("lane %-8s %s\n", cpu::lane_name(*l).c_str(), cpu::describe(*l, nullptr).c_str());
        for (uint32_t t : k_types) {
            CHECKF(l->k.type[t].dot != nullptr, "%s has no %s kernel", cpu::isa_name(l->level), tname(t).c_str());
        }
        CHECKF(l->k.quant[(int) cpu::act_format::q8_32] && l->k.quant[(int) cpu::act_format::q8_256],
               "%s has no quantizer", cpu::isa_name(l->level));
    }
    if (cpu::lane_for(cpu::isa::avx512) != nullptr) {
        CHECKF(cpu::lane_for(cpu::isa::avx2) != nullptr, "an avx512 lane without the avx2 lane");
    }
    // the CPU's best lane must be available when compiled in (a lane the CPU runs is never left out)
    if (cpu::runs_avx2(f)) {
        std::printf("lanes: this CPU runs avx2%s\n", cpu::runs_avx512(f) ? " and avx512" : "");
    }
    const std::string env  = [] { const char * v = std::getenv("MAYA_Q4_CPU_LANE"); return v ? std::string(v) : ""; }();
    const std::string fenv = [] { const char * v = std::getenv("MAYA_Q4_REF_LANE"); return v ? std::string(v) : ""; }();
    std::printf("default lane: %s%s%s\n", cpu::lane_name(cpu::default_lane()).c_str(),
                cpu::default_lane().note.empty() ? "" : ", ", cpu::default_lane().note.c_str());
    if (env != "off") {
        CHECKF(cpu::lane_for_reference(true) == &cpu::default_lane(), "the backend's reference has no lane");
    } else {
        CHECKF(cpu::lane_for_reference(true) == nullptr, "MAYA_Q4_CPU_LANE=off leaves the lane on");
    }
    if (fenv != "1" && fenv != "on") {
        CHECKF(cpu::lane_for_reference(false) == nullptr, "a plain reference engine runs through the lane");
    }
    // the scalar path: a type outside the lane types has no kernels and takes FP32 activations
    CHECKF(!cpu::has_kernels(q4::T_Q4_1) && cpu::act_format_of(q4::T_Q4_1) == cpu::act_format::none,
           "Q4_1 is not on the scalar path");
    CHECKF(cpu::has_kernels(q4::T_Q4_0) && cpu::act_format_of(q4::T_Q4_0) == cpu::act_format::q8_32,
           "Q4_0 must be on the q8_32 lane");
    for (uint32_t t : k_types) {
        CHECKF(cpu::has_kernels(t), "%s has no lane kernels", tname(t).c_str());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// part: quant

// the definition of the q8 blocks, written independently of q4_cpu.cpp
void def_quant(const float * x, int64_t n, int64_t B, int8_t * q, float * d, int16_t * s, int64_t sg) {
    for (int64_t b = 0; b < n / B; ++b) {
        bool  bad  = false;
        float amax = 0.0f;
        for (int64_t j = 0; j < B; ++j) {
            bad  = bad || !std::isfinite(x[b * B + j]);
            amax = std::max(amax, std::fabs(x[b * B + j]));
        }
        if (bad || amax < 1e-30f) {
            d[b] = bad ? k_nan : 0.0f;
            for (int64_t j = 0; j < B; ++j) {
                q[b * B + j] = 0;
            }
        } else {
            d[b]           = amax / 127.0f;
            const float id = 127.0f / amax;
            for (int64_t j = 0; j < B; ++j) {
                q[b * B + j] = (int8_t) std::nearbyint(x[b * B + j] * id);
            }
        }
    }
    for (int64_t g = 0; g < n / sg; ++g) {
        int sum = 0;
        for (int64_t j = 0; j < sg; ++j) {
            sum += q[g * sg + j];
        }
        s[g] = (int16_t) sum;
    }
}

void part_quant() {
    rng                R(7);
    const cpu::lane &  gen = *cpu::lane_for(cpu::isa::generic);
    q4::thread_pool    pool(4);
    int                n_blocks = 0;
    double             worst    = 0.0;  // max |x - d q| / (d / 2 + 3 u |x|)
    for (cpu::act_format fmt : {cpu::act_format::q8_32, cpu::act_format::q8_256}) {
        const int64_t B  = cpu::act_block(fmt);
        const int64_t sg = fmt == cpu::act_format::q8_32 ? 32 : 16;
        const char *  fn = fmt == cpu::act_format::q8_32 ? "q8_32" : "q8_256";
        for (int64_t n : {(int64_t) 256, (int64_t) 2048, (int64_t) 4608, (int64_t) 8192}) {
            for (int c = 0; c < k_acases; ++c) {
                vecf x = make_act(n, c, R);
                if (c == a_normal) {
                    // ties: amax = 127 makes id = 1, so x * id lands on the halves exactly
                    const float ties[] = {127.0f, 0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.5f, 3.5f, 126.5f};
                    for (size_t j = 0; j < sizeof ties / sizeof ties[0]; ++j) {
                        x[j] = ties[j];
                    }
                    for (int64_t j = (int64_t) (sizeof ties / sizeof ties[0]); j < B; ++j) {
                        x[(size_t) j] = 0.25f;
                    }
                }
                std::vector<int8_t>  q0((size_t) n), q1((size_t) n);
                vecf                 d0((size_t) (n / B)), d1((size_t) (n / B));
                std::vector<int16_t> s0((size_t) (n / sg)), s1((size_t) (n / sg));
                def_quant(x.data(), n, B, q0.data(), d0.data(), s0.data(), sg);
                if (c == a_normal) {
                    const int8_t want[] = {127, 0, 2, 2, 0, -2, -2, 4, 126};
                    CHECKF(std::memcmp(q0.data(), want, sizeof want) == 0, "%s: the definition does not round ties "
                           "to even", fn);
                }
                for (const cpu::lane * l : g_lanes) {
                    cpu::quantize_act(*l, fmt, x.data(), n, q1.data(), d1.data(), s1.data());
                    bool same_d = true;
                    for (size_t b = 0; b < d0.size(); ++b) {
                        same_d = same_d && same(d0[b], d1[b]);
                    }
                    CHECKF(q0 == q1 && same_d && s0 == s1, "%s lane %s, n %lld, %s: not the bytes of the definition",
                           fn, cpu::isa_name(l->level), (long long) n, acase_name[c]);
                }
                // the rounding bound
                for (int64_t b = 0; b < n / B; ++b) {
                    ++n_blocks;
                    if (std::isnan(d0[(size_t) b])) {
                        continue;
                    }
                    for (int64_t j = b * B; j < (b + 1) * B; ++j) {
                        const double xj  = x[(size_t) j];
                        const double err = std::fabs(xj - (double) d0[(size_t) b] * q0[(size_t) j]);
                        const double bnd = d0[(size_t) b] == 0.0f ? 1e-30 : 0.5 * d0[(size_t) b] + 3 * k_u * std::fabs(xj);
                        worst            = std::max(worst, err / bnd);
                        CHECKF(err <= bnd, "%s: |x - d q| = %.3g above %.3g", fn, err, bnd);
                    }
                }
                // act_rows: the same bytes with a pool, rows at 64-byte boundaries
                cpu::act_rows A, P;
                const int64_t nr = 9;
                vecf          xs((size_t) (nr * n));
                for (int64_t r = 0; r < nr; ++r) {
                    std::copy(x.begin(), x.end(), xs.begin() + r * n);
                    xs[(size_t) (r * n)] += (float) r;
                }
                A.set(gen, fmt, xs.data(), n, nr, n, nullptr);
                P.set(gen, fmt, xs.data(), n, nr, n, &pool);
                bool ok = true;
                for (int64_t r = 0; r < nr; ++r) {
                    ok = ok && std::memcmp(A.row(r).q, P.row(r).q, (size_t) n) == 0 &&
                         std::memcmp(A.row(r).d, P.row(r).d, (size_t) (n / B) * 4) == 0 &&
                         std::memcmp(A.row(r).s, P.row(r).s, (size_t) (n / sg) * 2) == 0 &&
                         (reinterpret_cast<uintptr_t>(A.row(r).q) & 63) == 0;
                }
                CHECKF(ok, "%s: act_rows differ with a thread pool, or a row is not 64-byte aligned", fn);
            }
        }
    }
    std::printf("quant: %d blocks; |x - d q| at most %.3f of the bound d/2 + 3u|x|\n", n_blocks, worst);
}

// ---------------------------------------------------------------------------------------------------------------
// part: one weight type

struct type_stats {
    int    dots = 0;
    double kern_ratio = 0.0, act_ratio = 0.0, max_rel = 0.0;
};

// checks one (row, activation) pair on every lane; returns the generic result
float check_pair(uint32_t t, const uint8_t * row, int64_t n, const vecf & x, const char * wc, const char * ac,
                 type_stats & st) {
    const bool        ft     = is_ftype(t) || !cpu::has_kernels(t);
    const cpu::lane & gen    = *cpu::lane_for(cpu::isa::generic);
    vecf              w((size_t) n), wa((size_t) n);
    q4::dequantize_row(t, row, w.data(), n);
    act_one           ag;
    const cpu::act_row & a = ag.set(gen, t, x);
    const float       g = cpu::vec_dot(gen, t, row, a, n);
    ++st.dots;
    const bool finite_in = all_finite(x) && all_finite(w);
    double     swx       = 0.0, exact = 0.0;
    for (int64_t j = 0; j < n; ++j) {
        swx += std::fabs((double) w[(size_t) j] * x[(size_t) j]);
        exact += (double) w[(size_t) j] * x[(size_t) j];
    }
    const float D = finite_in ? q4::dot_row_f32(t, row, x.data(), n) : 0.0f;
    if (ft) {
        const float r = ref_dot(w.data(), x.data(), n);
        CHECKF(same(g, r), "n %lld, %s x %s: %.9g, the reference's dot gives %.9g", (long long) n, wc, ac, g, r);
        if (finite_in && std::isfinite(swx) && std::isfinite(D) && std::isfinite(g)) {  // no overflow on the way
            const double tol = 2.0 * ((double) n / 8 + 40) * k_u * swx + 1e-37;
            CHECKF(std::fabs((double) g - D) <= tol, "n %lld, %s x %s: %.9g vs dot_row_f32 %.9g (tolerance %.3g)",
                   (long long) n, wc, ac, g, D, tol);
            st.max_rel = std::max(st.max_rel, swx > 0 ? std::fabs((double) g - D) / swx : 0.0);
        }
    } else if (!all_finite(x)) {
        CHECKF(std::isnan(g), "n %lld, %s x %s: %.9g, not NaN for a non-finite activation", (long long) n, wc, ac, g);
    } else {
        // the weights split in their scale part (wa) and their min part (w - wa)
        if (has_min(t)) {
            vecb c(row, row + q4::row_bytes(t, n));
            for (int64_t i = 0; i < n / blk(t); ++i) {
                put16(c.data() + i * blk_bytes(t) + 2, 0);
            }
            q4::dequantize_row(t, c.data(), wa.data(), n);
        } else {
            wa = w;
        }
        const int64_t B  = cpu::act_block(cpu::act_format_of(t));
        double        Eq = 0.0, M = 0.0, act_bound = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            const double dq = (double) a.d[j / B] * a.q[j];
            const double wj = w[(size_t) j], xj = x[(size_t) j];
            Eq += wj * dq;
            M += (std::fabs((double) wa[(size_t) j]) + std::fabs(wj - wa[(size_t) j])) * std::fabs(dq);
            act_bound += std::fabs(wj) * (a.d[j / B] == 0.0f ? std::fabs(xj)
                                                             : 0.5 * a.d[j / B] + 3 * k_u * std::fabs(xj));
        }
        const double nb    = (double) (n / B);
        const double tol_k = 2.0 * k_u * (nb / 8 + 8) * M + 1e-37;
        const double tol_a = act_bound + tol_k + 40 * k_u * swx + 1e-37;
        CHECKF(std::fabs((double) g - Eq) <= tol_k, "n %lld, %s x %s: %.9g, the exact sum of the rounded activations "
               "is %.9g (tolerance %.3g)", (long long) n, wc, ac, g, Eq, tol_k);
        CHECKF(std::fabs((double) g - D) <= tol_a, "n %lld, %s x %s: %.9g vs dot_row_f32 %.9g (bound %.3g)",
               (long long) n, wc, ac, g, D, tol_a);
        st.kern_ratio = std::max(st.kern_ratio, std::fabs((double) g - Eq) / tol_k);
        st.act_ratio  = std::max(st.act_ratio, std::fabs((double) g - D) / tol_a);
        st.max_rel    = std::max(st.max_rel, swx > 0 ? std::fabs((double) g - D) / swx : 0.0);
    }
    (void) exact;
    for (size_t li = 1; li < g_lanes.size(); ++li) {
        act_one              al;
        const cpu::act_row & b = al.set(*g_lanes[li], t, x);
        const float          v = cpu::vec_dot(*g_lanes[li], t, row, b, n);
        CHECKF(same(v, g), "lane %s, n %lld, %s x %s: %.9g, the generic lane gives %.9g",
               cpu::isa_name(g_lanes[li]->level), (long long) n, wc, ac, v, g);
    }
    return g;
}

// matvec and matmul against vec_dot, bit for bit: 37 rows (the last work item partial), 1/7/64 tokens, 1/4 threads
void check_matrix(uint32_t t, int64_t n, rng & R, q4::thread_pool & pool) {
    const int64_t           nr = 37, T = 64;
    const std::vector<int>  wc = wcases_of(t);
    const size_t            rb = (size_t) q4::row_bytes(t, n);
    vecb                    W(rb * nr);
    for (int64_t r = 0; r < nr; ++r) {
        const vecb row = make_row(t, n, wc[(size_t) r % wc.size()], R);
        std::copy(row.begin(), row.end(), W.begin() + (int64_t) rb * r);
    }
    vecf X((size_t) (T * n));
    for (int64_t k = 0; k < T; ++k) {
        const vecf x = make_act(n, (int) (k % k_acases), R);
        std::copy(x.begin(), x.end(), X.begin() + k * n);
    }
    const cpu::wmat_view v{W.data(), t, n, nr, rb};
    for (const cpu::lane * l : g_lanes) {
        vecf ref((size_t) (T * nr));
        for (int64_t k = 0; k < T; ++k) {
            act_one              ao;
            const vecf           x(X.begin() + k * n, X.begin() + (k + 1) * n);
            const cpu::act_row & a = ao.set(*l, t, x);
            for (int64_t r = 0; r < nr; ++r) {
                ref[(size_t) (k * nr + r)] = cpu::vec_dot(*l, t, W.data() + rb * r, a, n);
            }
        }
        auto cmp = [&](const vecf & y, int64_t nt, int64_t ys, const char * what) {
            int bad = 0;
            for (int64_t k = 0; k < nt; ++k) {
                for (int64_t r = 0; r < nr; ++r) {
                    bad += !same(y[(size_t) (k * ys + r)], ref[(size_t) (k * nr + r)]);
                }
            }
            CHECKF(bad == 0, "lane %s, n %lld: %s differs from vec_dot in %d of %lld values", cpu::isa_name(l->level),
                   (long long) n, what, bad, (long long) (nt * nr));
        };
        const int64_t ys = nr + 3;  // an output stride wider than the rows
        vecf          y((size_t) (T * ys), -7.0f);
        cpu::matmul(*l, &pool, v, X.data(), n, T, y.data(), ys);
        cmp(y, T, ys, "matmul of 64 tokens, 4 threads");
        std::fill(y.begin(), y.end(), -7.0f);
        cpu::matmul(*l, nullptr, v, X.data(), n, 7, y.data(), ys);
        cmp(y, 7, ys, "matmul of 7 tokens, 1 thread");
        bool untouched = true;
        for (int64_t k = 0; k < 7; ++k) {
            for (int64_t r = nr; r < ys; ++r) {
                untouched = untouched && y[(size_t) (k * ys + r)] == -7.0f;
            }
        }
        CHECKF(untouched, "lane %s: matmul wrote outside its rows", cpu::isa_name(l->level));
        vecf y1((size_t) nr);
        bool mv = true;
        for (int64_t k = 0; k < T; k += 9) {
            cpu::matvec(*l, k % 2 ? &pool : nullptr, v, X.data() + k * n, y1.data());
            for (int64_t r = 0; r < nr; ++r) {
                mv = mv && same(y1[(size_t) r], ref[(size_t) (k * nr + r)]);
            }
        }
        CHECKF(mv, "lane %s, n %lld: matvec differs from vec_dot", cpu::isa_name(l->level), (long long) n);
    }
}

void part_type(uint32_t t) {
    rng             R(1000 + t);
    q4::thread_pool pool(4);
    type_stats      st;
    std::vector<int64_t> widths;
    for (int64_t n : k_widths) {
        if (n % blk(t) == 0) {
            widths.push_back(n);
        }
    }
    if (is_ftype(t)) {
        widths.push_back(4301);  // a tail of 5 values after the 8-value groups
    }
    for (int64_t n : widths) {
        for (int c : wcases_of(t)) {
            const vecb row = make_row(t, n, c, R);
            for (int ac = 0; ac < k_acases; ++ac) {
                const vecf x = make_act(n, ac, R);
                check_pair(t, row.data(), n, x, wcase_name[c], acase_name[ac], st);
            }
        }
    }
    // 2048; 1152 (36 blocks of 32: the tails after the 8- and 16-block loops); 4608 (18 blocks of 256: more than 8)
    for (int64_t n : {(int64_t) 2048, (int64_t) 1152, (int64_t) 4608}) {
        if (n % blk(t) == 0) {
            check_matrix(t, n, R, pool);
        }
    }
    if (is_ftype(t)) {
        check_matrix(t, 4301, R, pool);
    }
    std::string ws;
    for (int64_t n : widths) {
        ws += (ws.empty() ? "" : ",") + std::to_string(n);
    }
    std::printf("%-8s widths %s: %d dots; FP32 error at most %.2f of its bound, total error at most %.2f of the "
                "activation bound, max |dot - dot_row_f32| / sum|w x| = %.2e; %zu lane(s) bit-identical; matmul ok\n",
                tname(t).c_str(), ws.c_str(), st.dots, st.kern_ratio, st.act_ratio, st.max_rel, g_lanes.size());
}

void part_scalar() {
    rng             R(99);
    q4::thread_pool pool(4);
    for (uint32_t t : k_scalar_types) {
        type_stats st;
        for (int64_t n : {(int64_t) 2048, (int64_t) 512}) {
            for (int c : {(int) w_normal, (int) w_zero, (int) w_huge}) {
                const vecb row = make_row(t, n, c, R);
                for (int ac = 0; ac < k_acases; ++ac) {
                    check_pair(t, row.data(), n, make_act(n, ac, R), wcase_name[c], acase_name[ac], st);
                }
            }
        }
        check_matrix(t, 2048, R, pool);
        std::printf("scalar   %-6s %d dots: the reference's bits in every lane; matmul ok\n", tname(t).c_str(),
                    st.dots);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// part: moe

struct wmatrix {
    uint32_t     type = 0;
    int64_t      n_in = 0, n_out = 0;
    size_t       rb   = 0;
    vecb         data;
    mutable vecf dec;  // every row decoded (for the reference products), filled on first use
    cpu::wmat_view view() const { return cpu::wmat_view{data.data(), type, n_in, n_out, rb}; }
    const float *  row_f32(int64_t r) const {
        if (dec.empty()) {
            dec.resize((size_t) (n_in * n_out));
            for (int64_t i = 0; i < n_out; ++i) {
                q4::dequantize_row(type, data.data() + rb * i, dec.data() + i * n_in, n_in);
            }
        }
        return dec.data() + r * n_in;
    }
};

wmatrix make_matrix(uint32_t t, int64_t n_in, int64_t n_out, rng & R, float scale = 1.0f) {
    wmatrix m;
    m.type  = t;
    m.n_in  = n_in;
    m.n_out = n_out;
    m.rb    = (size_t) q4::row_bytes(t, n_in);
    m.data.resize(m.rb * (size_t) n_out);
    for (int64_t r = 0; r < n_out; ++r) {
        vecb row;
        if (is_ftype(t) && scale != 1.0f) {
            vecf v((size_t) n_in);
            for (auto & x : v) {
                x = R.normal() * 0.05f * scale;
            }
            row.resize(m.rb);
            q4::quantize_row(t, v.data(), row.data(), n_in);
        } else {
            row = make_row(t, n_in, w_normal, R);
        }
        std::copy(row.begin(), row.end(), m.data.begin() + (int64_t) m.rb * r);
    }
    return m;
}

struct moe_layer {
    int64_t              D = 0, F = 0, E = 0, Fs = 0;
    bool                 merged = false, shared = false, sgate = false;
    std::vector<wmatrix> gate, up, gate_up, down;
    wmatrix              sh_gate, sh_up, sh_down, sh_inp;
    // views
    std::vector<cpu::wmat_view> vg, vu, vgu, vd;
    cpu::moe_weights weights() {
        vg.clear(), vu.clear(), vgu.clear(), vd.clear();
        for (auto & m : gate) vg.push_back(m.view());
        for (auto & m : up) vu.push_back(m.view());
        for (auto & m : gate_up) vgu.push_back(m.view());
        for (auto & m : down) vd.push_back(m.view());
        cpu::moe_weights mw;
        mw.n_embd   = D;
        mw.n_ff     = F;
        mw.n_expert = E;
        mw.gate     = merged ? nullptr : vg.data();
        mw.up       = merged ? nullptr : vu.data();
        mw.gate_up  = merged ? vgu.data() : nullptr;
        mw.down     = vd.data();
        if (shared) {
            mw.n_ff_sh = Fs;
            mw.sh_gate = sh_gate.view();
            mw.sh_up   = sh_up.view();
            mw.sh_down = sh_down.view();
            if (sgate) {
                mw.sh_gate_inp = sh_inp.view();
            }
        }
        return mw;
    }
};

struct moe_case {
    const char * name;
    uint32_t     tg, tu, td, ts;  // gate, up (merged: tg), down, shared
    bool         merged, shared, sgate;
    int64_t      D, F, E, Fs;
    int          k, k_use;
    bool         dup;  // duplicate experts within a token, few experts used
};

moe_layer make_layer(const moe_case & c, rng & R) {
    moe_layer L;
    L.D = c.D, L.F = c.F, L.E = c.E, L.Fs = c.Fs;
    L.merged = c.merged, L.shared = c.shared, L.sgate = c.sgate;
    for (int64_t e = 0; e < c.E; ++e) {
        if (c.merged) {
            L.gate_up.push_back(make_matrix(c.tg, c.D, 2 * c.F, R));
        } else {
            L.gate.push_back(make_matrix(c.tg, c.D, c.F, R));
            L.up.push_back(make_matrix(c.tu, c.D, c.F, R));
        }
        L.down.push_back(make_matrix(c.td, c.F, c.D, R));
    }
    if (c.shared) {
        L.sh_gate = make_matrix(c.ts, c.D, c.Fs, R);
        L.sh_up   = make_matrix(c.ts, c.D, c.Fs, R);
        L.sh_down = make_matrix(c.ts, c.Fs, c.D, R);
        L.sh_inp  = make_matrix(wt::F32, c.D, 1, R, 4.0f);
    }
    return L;
}

float silu(float v) { return v / (1.0f + std::exp(-v)); }
float sigm(float v) { return 1.0f / (1.0f + std::exp(-v)); }

// y = m . x, row by row: through a lane's vec_dot (activations rounded by that lane), or the reference (ln nullptr:
// dequantize_row, then q4_ref's dot)
void product(const cpu::lane * ln, const wmatrix & m, const float * x, float * y) {
    vecf xv(x, x + m.n_in);
    if (ln != nullptr) {
        act_one              ao;
        const cpu::act_row & a = ao.set(*ln, m.type, xv);
        for (int64_t r = 0; r < m.n_out; ++r) {
            y[r] = cpu::vec_dot(*ln, m.type, m.data.data() + m.rb * r, a, m.n_in);
        }
    } else {
        for (int64_t r = 0; r < m.n_out; ++r) {
            y[r] = ref_dot(m.row_f32(r), xv.data(), m.n_in);
        }
    }
}

// the layer token by token with q4_ref.cpp ffn_layer's float operations around the products
vecf compose(const cpu::lane * ln, const moe_layer & L, const vecf & x, int64_t N, const std::vector<int32_t> & ids,
             const vecf & wts, int k, int k_use) {
    const int64_t D = L.D, F = L.F;
    vecf          out((size_t) (N * D));
    vecf          g((size_t) (2 * F)), u((size_t) F), a((size_t) std::max(F, L.Fs)), d((size_t) D);
    for (int64_t t = 0; t < N; ++t) {
        const float * xt = x.data() + t * D;
        float *       o  = out.data() + t * D;
        for (int j = 0; j < k_use; ++j) {
            const int32_t e = ids[(size_t) (t * k + j)];
            if (L.merged) {
                product(ln, L.gate_up[(size_t) e], xt, g.data());
                std::copy(g.begin() + F, g.begin() + 2 * F, u.begin());
            } else {
                product(ln, L.gate[(size_t) e], xt, g.data());
                product(ln, L.up[(size_t) e], xt, u.data());
            }
            for (int64_t i = 0; i < F; ++i) {
                a[(size_t) i] = silu(g[(size_t) i]) * u[(size_t) i];
            }
            product(ln, L.down[(size_t) e], a.data(), d.data());
            const float w = wts[(size_t) (t * k + j)];
            for (int64_t i = 0; i < D; ++i) {
                const float v = d[(size_t) i] * w;
                o[i]          = j == 0 ? v : o[i] + v;
            }
        }
        if (L.shared) {
            vecf gs((size_t) L.Fs), us((size_t) L.Fs), sh((size_t) D);
            product(ln, L.sh_gate, xt, gs.data());
            product(ln, L.sh_up, xt, us.data());
            for (int64_t i = 0; i < L.Fs; ++i) {
                a[(size_t) i] = silu(gs[(size_t) i]) * us[(size_t) i];
            }
            product(ln, L.sh_down, a.data(), sh.data());
            float sg = 1.0f;
            if (L.sgate) {
                product(ln, L.sh_inp, xt, &sg);
                sg = sigm(sg);
            }
            for (int64_t i = 0; i < D; ++i) {
                o[i] = o[i] + sh[(size_t) i] * sg;
            }
        } else {
            for (int64_t i = 0; i < D; ++i) {
                o[i] = o[i] + 0.0f;
            }
        }
    }
    return out;
}

void part_moe() {
    const moe_case cases[] = {
        // the real model's layer 0 (narrower): IQ1_S gate/up, IQ2_XXS down, Q5_K shared expert with its F32 gate
        {"IQ1_S/IQ2_XXS, Q5_K shared", wt::IQ1_S, wt::IQ1_S, wt::IQ2_XXS, wt::Q5_K, false, true, true, 512, 256, 16,
         256, 8, 8, false},
        // the real model's layer 39: IQ2_XXS gate/up, IQ2_XS down
        {"IQ2_XXS/IQ2_XS, Q5_K shared", wt::IQ2_XXS, wt::IQ2_XXS, wt::IQ2_XS, wt::Q5_K, false, true, true, 512, 256,
         16, 256, 8, 8, false},
        // merged gate_up, k_use < k, duplicate experts and experts without tokens
        {"merged Q4_K/Q6_K, dup, k_use 3 of 4", wt::Q4_K, wt::Q4_K, wt::Q6_K, wt::Q8_0, true, true, true, 512, 256, 8,
         256, 4, 3, true},
        // gate and up of different types, a shared expert without its gate (weight 1)
        {"IQ2_XS gate, IQ3_S up, IQ4_XS down, ungated shared", wt::IQ2_XS, wt::IQ3_S, wt::IQ4_XS, wt::IQ4_NL, false,
         true, false, 512, 256, 8, 256, 4, 4, false},
        // no shared expert
        {"IQ2_S/IQ3_XXS, no shared", wt::IQ2_S, wt::IQ2_S, wt::IQ3_XXS, wt::F32, false, false, false, 512, 256, 8, 0,
         2, 2, true},
        {"IQ1_M/Q5_1, Q5_1 shared", wt::IQ1_M, wt::IQ1_M, wt::Q5_1, wt::Q5_1, false, true, true, 512, 256, 8, 256, 4,
         4, false},
        // FP32 / F16 / BF16 layers: the reference's bits (the tiny model's shapes)
        {"F32 (q4tiny shapes)", wt::F32, wt::F32, wt::F32, wt::F32, true, true, true, 64, 32, 8, 48, 4, 3, true},
        {"F16", wt::F16, wt::F16, wt::F16, wt::F16, false, true, true, 64, 32, 8, 48, 4, 4, false},
        {"BF16 with F32 shared", wt::BF16, wt::BF16, wt::BF16, wt::F32, false, true, true, 64, 32, 8, 48, 4, 4,
         false},
    };
    rng             R(4242);
    q4::thread_pool pool(4);
    for (const moe_case & c : cases) {
        moe_layer              L  = make_layer(c, R);
        const cpu::moe_weights mw = L.weights();
        const bool             fp = is_ftype(c.tg) && is_ftype(c.tu) && is_ftype(c.td) && is_ftype(c.ts);
        double                 worst_rel = 0.0;
        for (int64_t N : {(int64_t) 1, (int64_t) 7, (int64_t) 64}) {
            vecf x((size_t) (N * c.D));
            for (auto & v : x) {
                v = R.normal();
            }
            std::vector<int32_t> ids((size_t) (N * c.k));
            vecf                 wts((size_t) (N * c.k));
            for (int64_t t = 0; t < N; ++t) {
                float sum = 0.0f;
                for (int j = 0; j < c.k; ++j) {
                    int32_t e;
                    if (j >= c.k_use) {
                        e = 999999;  // an unused slot: never read
                    } else if (c.dup) {
                        e = (int32_t) (j == c.k_use - 1 && j > 0 ? ids[(size_t) (t * c.k)] : 1 + 2 * R.below(2));
                    } else {
                        do {
                            e = (int32_t) R.below((int) c.E);
                        } while (std::find(ids.begin() + t * c.k, ids.begin() + t * c.k + j, e) !=
                                 ids.begin() + t * c.k + j);
                    }
                    ids[(size_t) (t * c.k + j)] = e;
                    wts[(size_t) (t * c.k + j)] = 0.1f + R.uniform();
                    sum += wts[(size_t) (t * c.k + j)];
                }
                for (int j = 0; j < c.k; ++j) {
                    wts[(size_t) (t * c.k + j)] /= sum;
                }
            }
            const vecf ref = compose(nullptr, L, x, N, ids, wts, c.k, c.k_use);
            for (const cpu::lane * l : g_lanes) {
                const int64_t os = c.D + 5;
                vecf          o1((size_t) (N * os), -3.0f), o4((size_t) (N * os), -3.0f);
                cpu::moe_ffn(*l, nullptr, mw, x.data(), c.D, N, ids.data(), wts.data(), c.k, c.k_use, o1.data(), os);
                cpu::moe_ffn(*l, &pool, mw, x.data(), c.D, N, ids.data(), wts.data(), c.k, c.k_use, o4.data(), os);
                const vecf want = compose(l, L, x, N, ids, wts, c.k, c.k_use);
                int        bad1 = 0, bad4 = 0, badr = 0;
                double     num = 0.0, den = 0.0;
                for (int64_t t = 0; t < N; ++t) {
                    for (int64_t i = 0; i < c.D; ++i) {
                        const float v = o1[(size_t) (t * os + i)];
                        bad1 += !same(v, want[(size_t) (t * c.D + i)]);
                        bad4 += !same(o4[(size_t) (t * os + i)], v);
                        badr += fp && !same(v, ref[(size_t) (t * c.D + i)]);
                        const double r = ref[(size_t) (t * c.D + i)];
                        num += (v - r) * (v - r);
                        den += r * r;
                    }
                    for (int64_t i = c.D; i < os; ++i) {
                        bad1 += o1[(size_t) (t * os + i)] != -3.0f;
                    }
                }
                const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
                worst_rel        = std::max(worst_rel, rel);
                CHECKF(bad1 == 0, "%s, lane %s, N %lld: %d values differ from the lane's composition", c.name,
                       cpu::isa_name(l->level), (long long) N, bad1);
                CHECKF(bad4 == 0, "%s, lane %s, N %lld: 4 threads change %d values", c.name, cpu::isa_name(l->level),
                       (long long) N, bad4);
                if (fp) {
                    CHECKF(badr == 0, "%s, lane %s, N %lld: %d values differ from the FP32 reference", c.name,
                           cpu::isa_name(l->level), (long long) N, badr);
                } else {
                    CHECKF(rel <= 0.06, "%s, lane %s, N %lld: relative error %.3g against the FP32 reference", c.name,
                           cpu::isa_name(l->level), (long long) N, rel);
                }
            }
        }
        std::printf("moe %-50s N = 1, 7, 64: %s; rms relative error to the FP32 reference %.2e\n", c.name,
                    fp ? "the FP32 reference's bits" : "the lane composition's bits", worst_rel);
    }
    // an expert id out of range throws, before any work
    {
        moe_layer              L  = make_layer(cases[6], R);
        const cpu::moe_weights mw = L.weights();
        vecf                   x((size_t) L.D, 0.5f), o((size_t) L.D);
        for (int32_t bad_id : {(int32_t) -1, (int32_t) L.E}) {
            std::vector<int32_t> ids = {0, bad_id, 2, 3};
            vecf                 wts = {0.25f, 0.25f, 0.25f, 0.25f};
            bool                 threw = false;
            try {
                cpu::moe_ffn(*g_lanes[0], nullptr, mw, x.data(), L.D, 1, ids.data(), wts.data(), 4, 4, o.data(), L.D);
            } catch (const q4::error &) {
                threw = true;
            }
            CHECKF(threw, "expert id %d did not throw", bad_id);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// part: models

bool fp_only(const q4::model & m) {
    for (const q4::gguf_tensor & t : m.file().tensors()) {
        if (t.n_dims >= 2 && t.ne[1] > 1 && !is_ftype(t.type)) {
            return false;
        }
    }
    return true;
}

void part_models() {
    const std::string dir = "bench/qwen4moe/";
    std::error_code   ec;
    if (!std::filesystem::exists(dir + "q4tiny-full.gguf", ec)) {
        std::printf("models: skipped (no %sq4tiny-full.gguf: run python3 tools/qwen4/make_tiny_gguf.py)\n",
                    dir.c_str());
        return;
    }
    const cpu::lane * ln = cpu::lane_for_reference(true);
    const cpu::lane * l0 = cpu::lane_for_reference(false);
    if (ln == nullptr || l0 != nullptr) {
        std::printf("models: skipped (MAYA_Q4_CPU_LANE=off or MAYA_Q4_REF_LANE=1: both engines would run the same "
                    "path)\n");
        return;
    }
    std::vector<std::string> files = {"q4tiny-full.gguf", "q4tiny-wide.gguf"};
    std::vector<std::string> quant;
    for (const auto & it : std::filesystem::directory_iterator(dir, ec)) {
        const std::string f = it.path().filename().string();
        if (f.rfind("q4tiny-wide-", 0) == 0 && it.path().extension() == ".gguf") {
            quant.push_back(f);
        }
    }
    std::sort(quant.begin(), quant.end());
    files.insert(files.end(), quant.begin(), quant.end());
    std::printf("models: lane %s against the plain reference, a 24-token prompt, every row's logits\n",
                cpu::lane_name(*ln).c_str());
    for (const std::string & f : files) {
        if (!std::filesystem::exists(dir + f, ec)) {
            std::printf("  %-28s skipped (absent)\n", f.c_str());
            continue;
        }
        std::unique_ptr<q4::model> m = q4::model::load(dir + f);
        q4::ref_options            o0, o1;
        o0.n_threads = o1.n_threads = 2;
        o1.cpu_lane                 = true;
        q4::ref_engine         e0(*m, o0), e1(*m, o1);
        std::vector<int32_t>   toks;
        const int64_t          V = e0.n_vocab();
        for (int i = 0; i < 24; ++i) {
            toks.push_back((int32_t) ((i * 37 + 11) % V));
        }
        const auto t0 = std::chrono::steady_clock::now();
        const vecf a  = e0.forward_tokens(e0.seq_new(), toks, q4::ref_logits::all);
        const auto t1 = std::chrono::steady_clock::now();
        const vecf b  = e1.forward_tokens(e1.seq_new(), toks, q4::ref_logits::all);
        const auto t2 = std::chrono::steady_clock::now();
        g_part        = "models " + f;
        CHECKF(a.size() == b.size() && !a.empty(), "no logits");
        if (a.size() != b.size() || a.empty()) {
            continue;
        }
        const int64_t rows = (int64_t) a.size() / V;
        int           top  = 0;
        double        mx = 0.0, ma = 0.0, num = 0.0, den = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            const float * ra = a.data() + r * V;
            const float * rb = b.data() + r * V;
            top += std::max_element(ra, ra + V) - ra == std::max_element(rb, rb + V) - rb;
            for (int64_t i = 0; i < V; ++i) {
                mx = std::max(mx, std::fabs((double) ra[i] - rb[i]));
                ma = std::max(ma, std::fabs((double) ra[i]));
                num += ((double) ra[i] - rb[i]) * ((double) ra[i] - rb[i]);
                den += (double) ra[i] * ra[i];
            }
        }
        const bool   exact = fp_only(*m);
        const bool   ident = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        const double rms   = den > 0 ? std::sqrt(num / den) : 0.0;
        std::printf("  %-28s %s top-1 %d of %lld, max_abs %.3g (rel %.3g), rms rel %.3g; %.0f ms -> %.0f ms\n",
                    f.c_str(), ident ? "identical," : "          ", top, (long long) rows, mx, ma > 0 ? mx / ma : 0.0,
                    rms, std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    std::chrono::duration<double, std::milli>(t2 - t1).count());
        if (exact) {
            CHECKF(ident, "an F32/F16/BF16 model's logits change with the lane (max_abs %.3g)", mx);
        } else {
            CHECKF(top >= rows - 2 && rms <= 0.05, "the lane moves the logits too far: top-1 %d of %lld, rms rel "
                   "%.3g (limits: all rows but 2, 0.05)", top, (long long) rows, rms);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// --override: what MAYA_Q4_CPU_LANE does, then a smoke test of the chosen lane

int run_override() {
    g_part                  = "override";
    const char *      v     = std::getenv("MAYA_Q4_CPU_LANE");
    const std::string env   = v ? v : "";
    const cpu::lane & d     = cpu::default_lane();
    int               best  = 0;
    for (int i = 0; i < cpu::k_isa_count; ++i) {
        if (cpu::lane_for((cpu::isa) i)) {
            best = i;
        }
    }
    int want = best;
    for (int i = 0; i < cpu::k_isa_count; ++i) {
        if (env == cpu::isa_name((cpu::isa) i)) {
            want = i;
            while (want > 0 && cpu::lane_for((cpu::isa) want) == nullptr) {
                --want;
            }
        }
    }
    std::printf("override: MAYA_Q4_CPU_LANE=%s -> lane %s%s%s\n", env.c_str(), cpu::lane_name(d).c_str(),
                d.note.empty() ? "" : "; ", d.note.c_str());
    CHECKF((int) d.level == want, "the default lane is %s, %s was expected", cpu::isa_name(d.level),
           cpu::isa_name((cpu::isa) want));
    if (env == "off") {
        CHECKF(cpu::lane_for_reference(true) == nullptr, "off leaves the backend's lane on");
    } else {
        CHECKF(cpu::lane_for_reference(true) == &d, "the backend's reference does not use the default lane");
        if (env != "auto" && !env.empty() && (int) d.level != (env == "avx512" ? 2 : env == "avx2" ? 1 : 0)) {
            CHECKF(!d.note.empty(), "a lane below the one asked for, without a note");
        }
    }
    // smoke: one type per format on the default lane against the generic lane
    rng        R(5);
    type_stats st;
    g_lanes = {cpu::lane_for(cpu::isa::generic)};
    if (d.level != cpu::isa::generic) {
        g_lanes.push_back(&d);
    }
    for (uint32_t t : {wt::F32, wt::Q8_0, wt::Q4_K, wt::IQ2_XXS}) {
        const vecb row = make_row(t, 2048, w_normal, R);
        check_pair(t, row.data(), 2048, make_act(2048, a_normal, R), "normal", "normal", st);
    }
    std::printf("override: %d check(s), %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv) {
    std::vector<std::string> only;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--override") {
            return run_override();
        }
        if (a.rfind("--override=", 0) == 0) {  // ctest's form: the variable set here, before the dispatcher's first use
            const std::string v = a.substr(11);
#ifdef _WIN32
            _putenv_s("MAYA_Q4_CPU_LANE", v.c_str());
#else
            setenv("MAYA_Q4_CPU_LANE", v.c_str(), 1);
#endif
            return run_override();
        }
        if (a == "--help" || a == "-h") {
            std::printf("usage: q4_test_cpu_lane [--override[=LANE]] [part ...]   parts: lanes quant F32 ... IQ1_M scalar moe "
                        "models\n");
            return 0;
        }
        only.push_back(upper(a.c_str()));
    }
    auto want = [&](const std::string & p) {
        return only.empty() || std::find(only.begin(), only.end(), upper(p.c_str())) != only.end();
    };
    const auto t0 = std::chrono::steady_clock::now();
    g_lanes       = cpu::available_lanes();
    auto run = [&](const std::string & name, auto fn) {
        if (!want(name)) {
            return;
        }
        g_part        = name;
        g_part_failed = 0;
        const auto s  = std::chrono::steady_clock::now();
        try {
            fn();
        } catch (const std::exception & e) {
            ++g_failed;
            std::printf("FAIL %s: exception: %s\n", name.c_str(), e.what());
        }
        std::printf("%s: %s (%.2f s)\n", name.c_str(), g_part_failed ? "FAILED" : "ok",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count());
    };
    run("lanes", part_lanes);
    run("quant", part_quant);
    for (uint32_t t : k_types) {
        run(tname(t), [t] { part_type(t); });
    }
    run("scalar", part_scalar);
    run("moe", part_moe);
    run("models", part_models);
    std::printf("test_cpu_lane: %d checks, %d failed, %.2f s\n", g_checks, g_failed,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return g_failed == 0 ? 0 : 1;
}
