// Project Maya - qwen4moe
//
// q4_test_util.h - shared helpers of the qwen4moe kernel tests (docs/maya-core/GPU_DESIGN.md, sections 4.0, 7.3, 7.4):
//   - seeded inputs (q4t::rng), bit comparison with every NaN equal to every NaN (check_bits), and error reports in
//     the tolerance classes of section 4.0: B (check_bits), P(eps) (check_P), U(n) (check_U), N(eps) (check_N); each
//     check records its worst measured error next to its bar, and q4t::run lists them all at the end (a B check with
//     the hash of its expected values: the inputs do not depend on the compiler, so the logs of two builds at one
//     width compare line by line);
//   - a small case runner: Q4T_CASE(name) { ... Q4T_CHECK(cond, "fmt", ...); } and q4t::run(argc, argv, "suite");
//   - reference dump capture (q4t::dump_capture over q4::ref_engine::set_dump), keyed by layer, name, the visit of
//     the layer (its micro-batch) and the occurrence of the name within that visit, and q4t::load_tiny("full");
//   - when maya-core/gpu/q4_gpu.h is included before this header: device buffers (q4t::dev_buf) and launches of
//     kernel functors (q4t::launch) that work the same under CUDA, HIP, the CPU emulation and SYCL, so one test
//     source runs on every backend (tests/maya-core/sycl/test_<family>_sycl.cpp include the gpu/ test).
//
// A kernel functor is a plain struct (pointers and scalars, copied to the device) with
//     Q4_DEV void operator()(const q4_item & it, unsigned char * lds) const;
// q4t::launch(f, gx, gy, gz, nt, lds_bytes) runs it on a grid of (gx, gy, gz) work-groups of nt threads with
// lds_bytes of group-local memory, waits, and returns {ok, message} (the emulation's rule checks fail a launch with
// a message; see q4_gpu_emu.h).
//
// Host code; C++17. The parts that need the reference engine (dump capture, tiny models) link q4_core.

#pragma once

#include "q4_exact.h"
#include "q4t_hash.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if __has_include("q4_ref.h")
#    include "q4_model.h"
#    include "q4_ref.h"
#    define Q4T_HAVE_REF 1
#endif

namespace q4t {
#ifdef Q4_ENTRY_SCOPE
inline namespace Q4_ENTRY_SCOPE {
#endif

// ----------------------------------------------------------------------------------------------------------------
// hashing: fnv_word, hash_bits, exact_input, exact_eval, exact_part_hash, exact_combine are in q4t_hash.h (also
// device code)

inline const char * exact_name(int j) {
    static const char * names[exact_n_fn] = { "q4x_expf", "q4x_log1pf", "q4x_sigmoid",
                                              "q4x_silu", "q4x_softplus", "q4x_roundf" };
    return names[j];
}

// The hashes every backend must reproduce (computed by test_exact on the host, x86-64 with glibc's fmaf; the
// emulation, SYCL and the GPUs compare their own against these): sample N = 2^22. A change to q4_exact.h changes
// them: run test_exact, check the errors, and record the new values here and in the full table.
constexpr uint64_t exact_golden_small[exact_n_fn] = {
    0x10753319439740c6ull,  // q4x_expf
    0x8275a00b0a7d64a2ull,  // q4x_log1pf
    0x69ad1754dde1e69full,  // q4x_sigmoid
    0x5402c7d8f6334791ull,  // q4x_silu
    0xa544550a08f006d5ull,  // q4x_softplus
    0x485ee854f46366e4ull,  // q4x_roundf
};

// ... and N = 2^32, every float (test_exact --full; a GPU checks them in test_layer with Q4T_EXACT_FULL=1)
constexpr uint64_t exact_golden_full[exact_n_fn] = {
    0xd6b043afcea4bb77ull,  // q4x_expf
    0xced60f4ec2cb9e72ull,  // q4x_log1pf
    0xf88286a116c6f0d4ull,  // q4x_sigmoid
    0xb735448f95e466b1ull,  // q4x_silu
    0x57743232b5fe114bull,  // q4x_softplus
    0xa7dd590f734096d8ull,  // q4x_roundf
};

// ----------------------------------------------------------------------------------------------------------------
// random inputs

// xoshiro256** seeded by splitmix64: the same numbers on every platform for a seed
struct rng {
    uint64_t s[4];

    explicit rng(uint64_t seed = 1) {
        for (auto & v : s) {
            seed += 0x9e3779b97f4a7c15ull;
            uint64_t z = seed;
            z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            v          = z ^ (z >> 31);
        }
    }

    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

    uint64_t next() {
        const uint64_t r = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return r;
    }

    uint32_t u32() { return (uint32_t) (next() >> 32); }

    // integer in [lo, hi]
    int64_t range(int64_t lo, int64_t hi) { return lo + (int64_t) (next() % (uint64_t) (hi - lo + 1)); }

    // uniform in [lo, hi) (24 random bits)
    float uniform(float lo = -1.0f, float hi = 1.0f) {
        const float u = (float) (next() >> 40) * 0x1p-24f;
        return lo + (hi - lo) * u;
    }

    // standard normal, nearly (Irwin-Hall: twelve uniforms of 24 bits summed, minus 6, so in [-6, 6)): integers and
    // one rounding, no C library call, so every compiler and C library draws the same numbers for a seed (and a test
    // feeds the same inputs to the emulation, SYCL and each GPU)
    float normal() {
        int64_t s = 0;
        for (int i = 0; i < 12; ++i) {
            s += (int64_t) (next() >> 40);
        }
        return (float) (s - ((int64_t) 6 << 24)) * 0x1p-24f;
    }

    // any float bit pattern; finite_only: NaN and infinities are redrawn
    float any_float(bool finite_only = true) {
        for (;;) {
            const float f = q4x_f32(u32());
            if (!finite_only || std::isfinite(f)) {
                return f;
            }
        }
    }

    // a float with a random exponent in [2^lo, 2^hi) and a random sign
    float log_uniform(int lo, int hi) {
        const int      e = (int) range(lo, hi - 1);
        const uint32_t m = u32() & 0x7fffffu;
        const float    f = std::ldexp(1.0f + (float) m * 0x1p-23f, e);
        return (next() & 1) ? -f : f;
    }
};

inline std::vector<float> uniform_vec(rng & r, size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::vector<float> v(n);
    for (auto & x : v) {
        x = r.uniform(lo, hi);
    }
    return v;
}

inline std::vector<float> normal_vec(rng & r, size_t n, float scale = 1.0f) {
    std::vector<float> v(n);
    for (auto & x : v) {
        x = r.normal() * scale;
    }
    return v;
}

// ----------------------------------------------------------------------------------------------------------------
// bits and errors

// equal bits, where every NaN equals every NaN (payloads and the canonical NaN differ between devices). On Metal a
// subnormal equals the zero of its sign: Apple GPUs flush FP32 subnormal results to zero (and read subnormal inputs as
// zero; the tests that plant subnormal inputs leave them out there), docs/qwen4moe/GPU_DESIGN.md 5.7.
inline bool same_bits(float a, float b) {
#if defined(Q4_TEST_METAL)
    if (std::fpclassify(a) == FP_SUBNORMAL) {
        a = std::copysign(0.0f, a);
    }
    if (std::fpclassify(b) == FP_SUBNORMAL) {
        b = std::copysign(0.0f, b);
    }
#endif
    if (std::isnan(a) || std::isnan(b)) {
        return std::isnan(a) && std::isnan(b);
    }
    return q4x_u32(a) == q4x_u32(b);
}

inline bool f16_is_nan(uint16_t h) {
    return (h & 0x7c00u) == 0x7c00u && (h & 0x3ffu) != 0;
}

// the spacing of floats at |r| (2^-149 below the normal range); r a real number held in double precision
inline double ulp_of(double r) {
    r = std::fabs(r);
    if (!(r >= 0x1p-126)) {
        return 0x1p-149;
    }
    if (r >= 0x1p+128) {
        return 0x1p+104;  // above FLT_MAX: the last binade's spacing
    }
    int e = 0;
    std::frexp(r, &e);  // r = m * 2^e, m in [0.5, 1)
    return std::ldexp(1.0, e - 24);
}

// error of y in ulps of the exact value r: 0 when y is r correctly rounded or both are NaN; infinity when exactly one
// of them is a NaN, or y is infinite and r does not round to it
inline double ulp_err(float y, double r) {
    if (std::isnan(y) || std::isnan(r)) {
        return std::isnan(y) && std::isnan(r) ? 0.0 : INFINITY;
    }
    const float cr = (float) r;  // correctly rounded (to nearest even), infinities included
    if (q4x_u32(y) == q4x_u32(cr)) {
        return 0.0;
    }
    if (std::isinf(y) || std::isinf(r)) {
        return INFINITY;
    }
    return std::fabs((double) y - r) / ulp_of(r);
}

// ----------------------------------------------------------------------------------------------------------------
// reports

struct measured {
    std::string what;
    std::string cls;  // "B", "P(1e-06)", ...
    double      worst  = 0.0;
    double      bar    = 0.0;
    bool        pass   = true;
    bool        hashed = false;  // B checks: the hash of the expected values, the same on every backend for a width
    uint64_t    hash   = 0;
};

inline std::vector<measured> & measurements() {
    static std::vector<measured> m;
    return m;
}

inline int & failures() {
    static int n = 0;
    return n;
}

inline bool & verbose() {
    static bool v = false;
    return v;
}

inline void note(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::fflush(stdout);
}

inline void fail_msg(const char * file, int line, const char * fmt, ...) {
    ++failures();
    std::printf("  FAIL %s:%d: ", file, line);
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    std::fflush(stdout);
}

#define Q4T_CHECK(cond, ...)                                    \
    do {                                                        \
        if (!(cond)) {                                          \
            ::q4t::fail_msg(__FILE__, __LINE__, __VA_ARGS__); \
        }                                                       \
    } while (0)

inline bool record(const std::string & what, const std::string & cls, double worst, double bar, bool pass,
                   const std::string & detail = "") {
    measurements().push_back({ what, cls, worst, bar, pass });
    if (!pass) {
        ++failures();
    }
    if (!pass || verbose()) {
        std::printf("  %s %s %s: worst %.3g (bar %.3g)%s%s\n", pass ? "ok  " : "FAIL", cls.c_str(), what.c_str(),
                    worst, bar, detail.empty() ? "" : ": ", detail.c_str());
    }
    std::fflush(stdout);
    return pass;
}

// the hash of a result array (every NaN as one value), to compare runs at several widths and on several backends
inline uint64_t hash_floats(const float * v, size_t n, uint64_t h = fnv_init) {
    for (size_t i = 0; i < n; ++i) {
        h = fnv_word(h, hash_bits(v[i]));
    }
    return h;
}

// B: the same bits (NaN = NaN); reports the count and the first differences
inline bool check_bits(const std::string & what, const float * got, const float * want, size_t n) {
    size_t      bad = 0, first = n;
    std::string ex;
    for (size_t i = 0; i < n; ++i) {
        if (!same_bits(got[i], want[i])) {  // (on Metal: a subnormal is the zero of its sign, see same_bits)
            if (bad < 4) {
                char b[160];
                std::snprintf(b, sizeof b, "%s[%zu] got %.9g (0x%08x) want %.9g (0x%08x)", bad ? "; " : "", i,
                              (double) got[i], (unsigned) q4x_u32(got[i]), (double) want[i],
                              (unsigned) q4x_u32(want[i]));
                ex += b;
            }
            if (first == n) {
                first = i;
            }
            ++bad;
        }
    }
    char d[64];
    std::snprintf(d, sizeof d, "%zu of %zu differ", bad, n);
    const bool ok = record(what, "B", (double) bad, 0.0, bad == 0, bad ? std::string(d) + ": " + ex : std::string(d));
    measurements().back().hashed = true;
    measurements().back().hash   = hash_floats(want, n);
    return ok;
}

inline bool check_bits(const std::string & what, const std::vector<float> & got, const std::vector<float> & want) {
    if (got.size() != want.size()) {
        return record(what, "B", INFINITY, 0.0, false, "size mismatch");
    }
    return check_bits(what, got.data(), want.data(), got.size());
}

// B for integers (or raw bit patterns: F16, BF16), with an optional "both are NaN" predicate
template <class T>
bool check_ints(const std::string & what, const T * got, const T * want, size_t n,
                bool (*both_nan)(T, T) = nullptr) {
    size_t      bad = 0;
    std::string ex;
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != want[i] && !(both_nan && both_nan(got[i], want[i]))) {
            if (bad < 4) {
                char b[128];
                std::snprintf(b, sizeof b, "%s[%zu] got 0x%llx want 0x%llx", bad ? "; " : "", i,
                              (unsigned long long) (uint64_t) got[i], (unsigned long long) (uint64_t) want[i]);
                ex += b;
            }
            ++bad;
        }
    }
    char d[64];
    std::snprintf(d, sizeof d, "%zu of %zu differ", bad, n);
    const bool ok = record(what, "B", (double) bad, 0.0, bad == 0, bad ? std::string(d) + ": " + ex : std::string(d));
    uint64_t   h  = fnv_init;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t w = (uint64_t) want[i];
        h                = fnv_word(h, (uint32_t) w);
        if (sizeof(T) > 4) {
            h = fnv_word(h, (uint32_t) (w >> 32));
        }
    }
    measurements().back().hashed = true;
    measurements().back().hash   = h;
    return ok;
}

// P(eps): |y - y_ref| <= eps * absdot, absdot = sum |a_i * b_i| over the products the element sums
inline bool check_P(const std::string & what, const float * got, const double * ref, const double * absdot, size_t n,
                    double eps = 1e-6) {
    double worst = 0.0;
    size_t wi    = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) got[i] - ref[i]);
        const double e = absdot[i] > 0 ? d / absdot[i] : (d == 0 ? 0.0 : INFINITY);
        if (!(e <= worst)) {
            worst = e;
            wi    = i;
        }
    }
    char cls[32], d[96];
    std::snprintf(cls, sizeof cls, "P(%.3g)", eps);
    std::snprintf(d, sizeof d, "at %zu of %zu", wi, n);
    return record(what, cls, worst, eps, worst <= eps, d);
}

// U(n): |y - y_ref| <= n ulps of y_ref (y_ref a float, e.g. a reference dump)
inline bool check_U(const std::string & what, const float * got, const float * ref, size_t n, double ulps) {
    double worst = 0.0;
    size_t wi    = 0;
    for (size_t i = 0; i < n; ++i) {
        double e;
        if (std::isnan(got[i]) || std::isnan(ref[i])) {
            e = std::isnan(got[i]) && std::isnan(ref[i]) ? 0.0 : INFINITY;
        } else if (got[i] == ref[i]) {
            e = 0.0;
        } else if (std::isinf(got[i]) || std::isinf(ref[i])) {
            e = INFINITY;
        } else {
            e = std::fabs((double) got[i] - (double) ref[i]) / ulp_of(ref[i]);
        }
        if (!(e <= worst)) {
            worst = e;
            wi    = i;
        }
    }
    char cls[32], d[96];
    std::snprintf(cls, sizeof cls, "U(%g)", ulps);
    std::snprintf(d, sizeof d, "at %zu of %zu", wi, n);
    return record(what, cls, worst, ulps, worst <= ulps, d);
}

// N(eps): ||y - y_ref||_2 <= eps * ||y_ref||_2 and max |y - y_ref| <= 10 eps * max |y_ref|; the worst reported is
// the larger of the two ratios, each divided by its own bar's factor (so the bar is eps)
inline bool check_N(const std::string & what, const float * got, const float * ref, size_t n, double eps) {
    double se = 0, sr = 0, me = 0, mr = 0;
    bool   nan_bad = false;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(got[i]) != std::isnan(ref[i])) {
            nan_bad = true;
            continue;
        }
        if (std::isnan(got[i])) {
            continue;
        }
        const double d = (double) got[i] - (double) ref[i];
        se += d * d;
        sr += (double) ref[i] * (double) ref[i];
        me = std::max(me, std::fabs(d));
        mr = std::max(mr, std::fabs((double) ref[i]));
    }
    const double r2    = sr > 0 ? std::sqrt(se / sr) : (se > 0 ? INFINITY : 0.0);
    const double rm    = mr > 0 ? me / (10.0 * mr) : (me > 0 ? INFINITY : 0.0);
    const double worst = nan_bad ? INFINITY : std::max(r2, rm);
    char         cls[32], d[128];
    std::snprintf(cls, sizeof cls, "N(%.3g)", eps);
    std::snprintf(d, sizeof d, "relative L2 %.3g, max %.3g of max |ref| %.3g", r2, me, mr);
    return record(what, cls, worst, eps, worst <= eps, d);
}

// the dot product in double precision and its sum of |a_i * b_i| (for P)
inline double dot_ref(const float * a, const float * b, int64_t k, double * absdot = nullptr) {
    double s = 0, sa = 0;
    for (int64_t i = 0; i < k; ++i) {
        const double p = (double) a[i] * (double) b[i];
        s += p;
        sa += std::fabs(p);
    }
    if (absdot) {
        *absdot = sa;
    }
    return s;
}

// ----------------------------------------------------------------------------------------------------------------
// case runner

struct case_entry {
    const char *          name;
    std::function<void()> fn;
};

inline std::vector<case_entry> & cases() {
    static std::vector<case_entry> c;
    return c;
}

struct case_reg {
    case_reg(const char * name, std::function<void()> fn) { cases().push_back({ name, std::move(fn) }); }
};

#define Q4T_CAT2(a, b) a##b
#define Q4T_CAT(a, b)  Q4T_CAT2(a, b)
#define Q4T_CASE(name)                                                                     \
    static void                Q4T_CAT(q4t_case_, name)();                                 \
    static const ::q4t::case_reg Q4T_CAT(q4t_reg_, name)(#name, &Q4T_CAT(q4t_case_, name)); \
    static void                Q4T_CAT(q4t_case_, name)()

inline double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Runs every registered case whose name contains one of the arguments (all of them without arguments; -v prints
// every measurement, not only failures). Prints the measurements and returns the process exit status.
inline int run(int argc, char ** argv, const char * suite) {
    std::vector<std::string> filters;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-v") == 0) {
            verbose() = true;
        } else {
            filters.push_back(argv[i]);
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    int        n  = 0;
    for (const auto & c : cases()) {
        bool want = filters.empty();
        for (const auto & f : filters) {
            want = want || std::strstr(c.name, f.c_str()) != nullptr;
        }
        if (!want) {
            continue;
        }
        const int  f0 = failures();
        const auto t1 = std::chrono::steady_clock::now();
        std::printf("%s: %s\n", suite, c.name);
        std::fflush(stdout);
        try {
            c.fn();
        } catch (const std::exception & ex) {
            ++failures();
            std::printf("  FAIL exception: %s\n", ex.what());
        }
        std::printf("  %s (%.2f s)\n", failures() == f0 ? "pass" : "FAILED", seconds_since(t1));
        ++n;
    }
    // the worst error per measurement, for the record (plan section 5: every bar justified by a measured run)
    std::printf("%s: measured\n", suite);
    for (const auto & m : measurements()) {
        char h[32] = "";
        if (m.hashed) {
            std::snprintf(h, sizeof h, " [%016llx]", (unsigned long long) m.hash);
        }
        std::printf("  %-4s %-10s worst %-10.3g bar %-8.3g %s%s\n", m.pass ? "ok" : "FAIL", m.cls.c_str(), m.worst,
                    m.bar, m.what.c_str(), h);
    }
    std::printf("%s: %d cases, %d failures, %.2f s\n", suite, n, failures(), seconds_since(t0));
    return failures() == 0 ? 0 : 1;
}

// ----------------------------------------------------------------------------------------------------------------
// reference dump capture and the tiny models

#if defined(Q4T_HAVE_REF)

// The directory of the tiny GGUFs: $Q4_TINY_DIR, else bench/qwen4moe (tests run from the repository root)
inline std::string tiny_dir() {
    const char * e = std::getenv("Q4_TINY_DIR");
    return e && *e ? std::string(e) : std::string("bench/qwen4moe");
}

// q4tiny-<variant>.gguf ("full", "split", "sparse", "wide", "dense", "wide-Q4_K_M", ...), or nullptr with a note
inline std::unique_ptr<q4::model> load_tiny(const std::string & variant) {
    const std::string path = tiny_dir() + "/q4tiny-" + variant + ".gguf";
    if (!std::ifstream(path).good()) {
        std::printf("  (skipped: no %s; make it with tools/qwen4/make_tiny_gguf.py)\n", path.c_str());
        return nullptr;
    }
    return q4::model::load(path);
}

// One captured activation. llama.cpp names a block's tensors "name-il" (il = layer, the MTP block is n_layer);
// model-level tensors have no layer (-1). Several tensors of a layer share a name (norm, Kcur, hc_norm, ...): occ
// counts them within one visit of the layer. A layer is visited once per micro-batch (layer -1 twice: the inputs
// before the first block, the outputs after the last), so visit is the micro-batch index for a block.
struct dump_tensor {
    std::string        name;  // without the layer suffix
    int                layer = -1, visit = 0, occ = 0, seq = -1;
    int64_t            ne[4] = { 1, 1, 1, 1 };
    std::vector<float> data;

    int64_t size() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

class dump_capture {
  public:
    // start capturing the engine's activations (replaces the engine's dump callback); stop with detach
    void attach(q4::ref_engine & e) {
        e.set_dump([this](const q4::ref_tensor & t) { add(t); });
    }

    static void detach(q4::ref_engine & e) { e.set_dump(nullptr); }

    void clear() {
        tensors_.clear();
        state_.clear();
    }

    const std::vector<dump_tensor> & tensors() const { return tensors_; }

    // the tensor `name` of `layer` (-1: model level), its occ-th occurrence in visit `visit`, of sequence seq (-1:
    // any); nullptr if absent
    const dump_tensor * find(const std::string & name, int layer, int occ = 0, int visit = 0, int seq = -1) const {
        for (const auto & t : tensors_) {
            if (t.layer == layer && t.occ == occ && t.visit == visit && (seq < 0 || t.seq == seq) && t.name == name) {
                return &t;
            }
        }
        return nullptr;
    }

    // like find, but a missing tensor throws (with the key in the message)
    const dump_tensor & at(const std::string & name, int layer, int occ = 0, int visit = 0, int seq = -1) const {
        const dump_tensor * t = find(name, layer, occ, visit, seq);
        if (!t) {
            throw std::runtime_error("no dump " + name + " layer " + std::to_string(layer) + " occ " +
                                     std::to_string(occ) + " visit " + std::to_string(visit));
        }
        return *t;
    }

    // every occurrence of name in layer, in arrival order
    std::vector<const dump_tensor *> all(const std::string & name, int layer, int seq = -1) const {
        std::vector<const dump_tensor *> r;
        for (const auto & t : tensors_) {
            if (t.layer == layer && t.name == name && (seq < 0 || t.seq == seq)) {
                r.push_back(&t);
            }
        }
        return r;
    }

    // how many times the layer was visited (micro-batches through a block)
    int visits(int layer, int seq = -1) const {
        int n = 0;
        for (const auto & t : tensors_) {
            if (t.layer == layer && (seq < 0 || t.seq == seq)) {
                n = std::max(n, t.visit + 1);
            }
        }
        return n;
    }

  private:
    struct seq_state {
        int                                     last_layer = -2;
        std::map<int, int>                      visits;  // per layer: visits so far
        std::map<std::pair<int, std::string>, int> occ;  // per (layer, name) in the current visit of that layer
    };

    void add(const q4::ref_tensor & t) {
        dump_tensor d;
        std::string full = t.name ? t.name : "";
        d.layer          = -1;
        const size_t dash = full.rfind('-');
        if (dash != std::string::npos && dash + 1 < full.size() &&
            full.find_first_not_of("0123456789", dash + 1) == std::string::npos) {
            d.layer = std::atoi(full.c_str() + dash + 1);
            full.resize(dash);
        }
        d.name        = full;
        d.seq         = t.seq;
        seq_state & s = state_[t.seq];
        if (d.layer != s.last_layer) {
            const auto it = s.visits.find(d.layer);
            d.visit       = it == s.visits.end() ? 0 : it->second;
            s.visits[d.layer] = d.visit + 1;
            for (auto i = s.occ.begin(); i != s.occ.end();) {
                i = i->first.first == d.layer ? s.occ.erase(i) : std::next(i);
            }
            s.last_layer = d.layer;
        } else {
            d.visit = s.visits[d.layer] - 1;
        }
        d.occ = s.occ[{ d.layer, d.name }]++;
        for (int i = 0; i < 4; ++i) {
            d.ne[i] = t.ne[i];
        }
        d.data.assign(t.data, t.data + d.size());
        tensors_.push_back(std::move(d));
    }

    std::vector<dump_tensor>   tensors_;
    std::map<int, seq_state>   state_;
};

#endif  // Q4T_HAVE_REF

#ifdef Q4_ENTRY_SCOPE
}  // inline namespace Q4_ENTRY_SCOPE
#endif
}  // namespace q4t

// ----------------------------------------------------------------------------------------------------------------
// device side: present when maya-core/gpu/q4_gpu.h was included before this header

#if defined(Q4_GPU_BACKEND)

namespace q4t {
#ifdef Q4_ENTRY_SCOPE
inline namespace Q4_ENTRY_SCOPE {
#endif

struct launch_result {
    bool        ok = true;
    std::string message;
};

#    if defined(Q4_GPU_SYCL)

// the queue of the tests: in order, on the device ONEAPI_DEVICE_SELECTOR picks (tools/qwen4/gpu_emu_tests.sh runs
// the SYCL tests on the OpenCL CPU device)
inline sycl::queue & queue() {
    static sycl::queue q{ sycl::default_selector_v, sycl::property::queue::in_order{} };
    return q;
}

inline std::string device_name() {
    return queue().get_device().get_info<sycl::info::device::name>();
}

inline int device_warp() {
    return Q4_WARP;  // every kernel is pinned to it ([[sycl::reqd_sub_group_size]]); q4s_probe checks the device
}

inline void * dev_malloc_bytes(size_t n) {
    void * p = sycl::malloc_device(n ? n : 1, queue());
    if (!p) {
        throw std::runtime_error("sycl::malloc_device failed");
    }
    return p;
}

inline void dev_free_bytes(void * p) {
    sycl::free(p, queue());
}

inline void dev_copy(void * dst, const void * src, size_t n) {
    if (n) {
        queue().memcpy(dst, src, n).wait();
    }
}

inline void dev_fill(void * dst, int byte, size_t n) {
    if (n) {
        queue().memset(dst, byte, n).wait();
    }
}

// a kernel of NT items per work-group, as every entry point declares it (Q4S_KERNEL(NT), rule R4)
template <int NT, class F>
void submit_nt(sycl::handler & h, const F & k, unsigned gx, unsigned gy, unsigned gz, const q4s_lds_acc & lds) {
    h.parallel_for(q4s_range(gx, gy, gz, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
        k(q4_item(ndi), q4s_lds_ptr(lds));
    });
}

template <class F>
launch_result launch(const F & f, unsigned gx, unsigned gy, unsigned gz, unsigned nt, size_t lds_bytes) {
    launch_result r;
    try {
        queue()
            .submit([&](sycl::handler & h) {
                q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
                const F     k = f;
                switch (nt) {
                    case 64: submit_nt<64>(h, k, gx, gy, gz, lds); break;
                    case 128: submit_nt<128>(h, k, gx, gy, gz, lds); break;
                    case 256: submit_nt<256>(h, k, gx, gy, gz, lds); break;
                    case 512: submit_nt<512>(h, k, gx, gy, gz, lds); break;
                    default:  // a shape outside the rules (the refusal tests): only the sub-group is pinned
                        h.parallel_for(q4s_range(gx, gy, gz, nt),
                                       [=](sycl::nd_item<3> ndi)
                                           [[sycl::reqd_sub_group_size(Q4_SYCL_SG), sycl::device_has()]] {
                                               k(q4_item(ndi), q4s_lds_ptr(lds));
                                           });
                }
            })
            .wait_and_throw();
    } catch (const sycl::exception & ex) {
        r.ok      = false;
        r.message = ex.what();
    }
    return r;
}

#    elif defined(Q4_TEST_METAL)

// tests/qwen4moe/metal/test_<name>_metal.cpp: the host side compiles as the emulation (the body headers' launch helpers
// and the CPU twins), the kernels run on the Mac's GPU through the Metal backend's launchers (q4t_metal.h). Device
// memory is the backend's (GPU addresses); copies and fills go through its queue and wait for it.
inline q4m_ops_base & metal_ops() {
    static std::unique_ptr<q4_dev_ops> ops = [] {
        if (q4m_probe_devices().empty()) {  // a virtual Mac's GPU, or macOS before 27: the test is skipped
            std::printf("no Metal GPU of family Apple7 under macOS 27 here: skipped\n");
            std::exit(77);
        }
        q4::gpu_backend_options opt;
        return q4::make_gpu_dev_ops(opt);
    }();
    return dynamic_cast<q4m_ops_base &>(*ops);
}

inline const q4_launch metal_launch{ 0, q4_queue_compute };

inline std::string device_name() {
    return metal_ops().info(0).name;
}

inline int device_warp() {
    return metal_ops().info(0).warp;
}

inline void * dev_malloc_bytes(size_t n) {
    return metal_ops().alloc(0, n ? n : 1, q4_mem::device);
}

inline void dev_free_bytes(void * p) {
    metal_ops().release(0, p, q4_mem::device);
}

inline void dev_copy(void * dst, const void * src, size_t n) {
    if (n) {
        metal_ops().copy(metal_launch, dst, src, n);
        metal_ops().sync(metal_launch);
    }
}

inline void dev_fill(void * dst, int byte, size_t n) {
    if (n) {
        metal_ops().fill(metal_launch, dst, byte, n);
        metal_ops().sync(metal_launch);
    }
}

// a test's own kernel does not run on Metal (the library holds the entry points of metal/q4m_*.metal only)
template <class F>
launch_result launch(const F &, unsigned, unsigned, unsigned, unsigned, size_t) {
    return launch_result{ false, "a test kernel does not run on the Metal backend" };
}

#    else  // CUDA, HIP, emulation

inline std::string device_name() {
    return q4g_query_device(0).name;
}

inline int device_warp() {
    return q4g_query_device(0).warp;  // the device's width (a HIP host pass has no meaningful Q4_WARP)
}

inline void * dev_malloc_bytes(size_t n) {
    void * p = nullptr;
    Q4G_CHECK(Q4G(Malloc)(&p, n ? n : 1));
    return p;
}

inline void dev_free_bytes(void * p) {
    Q4G_CHECK(Q4G(Free)(p));
}

inline void dev_copy(void * dst, const void * src, size_t n) {
    if (n) {
        Q4G_CHECK(Q4G(Memcpy)(dst, src, n, Q4G(MemcpyDefault)));
    }
}

inline void dev_fill(void * dst, int byte, size_t n) {
    if (n) {
        Q4G_CHECK(Q4G(Memset)(dst, byte, n));
    }
}

// The tests' entry point launches any NT up to Q4_NT_MAX (and larger shapes for the refusal tests), so it declares
// the largest (rule R4); a launch above it fails on a GPU as in the emulation.
template <class F>
__global__ void Q4_LAUNCH_BOUNDS(Q4_NT_MAX) q4t_entry(const F f) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    f(q4_item(), lds);
}

template <class F>
launch_result launch(const F & f, unsigned gx, unsigned gy, unsigned gz, unsigned nt, size_t lds_bytes) {
    launch_result r;
    auto *        k = &q4t_entry<F>;
    Q4_LAUNCH(k, dim3(gx, gy, gz), dim3(nt), lds_bytes, (q4g_stream_t) 0, f);
    q4g_error_t e = Q4G(GetLastError)();
    if (e == Q4G(Success)) {
        e = Q4G(DeviceSynchronize)();
    }
    if (e != Q4G(Success)) {
        r.ok      = false;
        r.message = Q4G(GetErrorString)(e);
#        if defined(Q4_GPU_EMU)
        r.message += ": " + q4emu::last_message();
#        endif
    }
    return r;
}

#    endif

// a device array of n T (uninitialised), with copies to and from host vectors
template <class T>
struct dev_buf {
    T *    p = nullptr;
    size_t n = 0;

    dev_buf() = default;
    explicit dev_buf(size_t count) : p((T *) dev_malloc_bytes(count * sizeof(T))), n(count) {}
    explicit dev_buf(const std::vector<T> & v) : dev_buf(v.size()) { upload(v); }
    dev_buf(const dev_buf &) = delete;
    dev_buf & operator=(const dev_buf &) = delete;
    dev_buf(dev_buf && o) noexcept : p(o.p), n(o.n) { o.p = nullptr, o.n = 0; }
    ~dev_buf() {
        if (p) {
            dev_free_bytes(p);
        }
    }

    void upload(const std::vector<T> & v) { dev_copy(p, v.data(), std::min(v.size(), n) * sizeof(T)); }

    std::vector<T> download() const {
        std::vector<T> v(n);
        dev_copy(v.data(), p, n * sizeof(T));
        return v;
    }

    void fill_bytes(int byte) { dev_fill(p, byte, n * sizeof(T)); }
};

// launch and require success (a failed launch is a test failure with the backend's message)
template <class F>
bool launch_ok(const char * what, const F & f, unsigned gx, unsigned gy, unsigned gz, unsigned nt,
               size_t lds_bytes = 0) {
    const launch_result r = launch(f, gx, gy, gz, nt, lds_bytes);
    if (!r.ok) {
        fail_msg(__FILE__, __LINE__, "%s: launch failed: %s", what, r.message.c_str());
    }
    return r.ok;
}

#ifdef Q4_ENTRY_SCOPE
}  // inline namespace Q4_ENTRY_SCOPE
#endif
}  // namespace q4t

#endif  // Q4_GPU_BACKEND
