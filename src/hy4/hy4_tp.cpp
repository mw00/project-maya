// src/hy4/hy4_tp.cpp - maya-hy4's tensor parallel: the host's threads (see hy4_tp.hpp).
#include "hy4_tp.hpp"
#include "hy4_tp_affinity.hpp"
#include "hy4_tp_summer_plan.hpp"
#include "hy4_lane.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#if !defined(HY4_TP_HOST_ONLY)
#include <cuda_runtime.h>
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__x86_64__)   // (GCC / Clang: the F16C sums below; MSVC takes the scalar loop)
#define HY4_X86 1
#endif
#define HY4_PAUSE() _mm_pause()
#else
#define HY4_PAUSE() std::this_thread::yield()
#endif

namespace hy4 {

// ---------------------------------------------------------------- Crew
Crew::Crew(int n, double spin_s) {
    if (const char* se = std::getenv("HY4_CREW_SPIN_MS")) spin_s = std::atof(se) * 1e-3;
    for (int i = 0; i < n; ++i)
        th_.emplace_back([this, i, spin_s] {
            unpin_this_thread();   // (not the lane caller's one core, when it starts the crew)
            unsigned seen = 0;
            for (;;) {
                // (a start soon after the last: seen while spinning - no sleep, and no lock every thread would queue
                //  for at once; f_ is whole before gen_ moves, and is not written again until every thread is done)
                bool got = false;
                if (spin_s > 0) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (;;) {
                        if (quit_.load(std::memory_order_relaxed)) return;
                        const unsigned gg = gen_.load(std::memory_order_acquire);
                        if (gg != seen) {
                            seen = gg;
                            got = true;
                            break;
                        }
                        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= spin_s) break;
                        for (int k = 0; k < 16; ++k) {   // (a start seen within a pause, as the sums' helpers)
                            HY4_PAUSE();
                            if (gen_.load(std::memory_order_acquire) != seen) break;
                        }
                    }
                }
                if (!got) {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&] { return quit_.load() || gen_.load() != seen; });
                    if (quit_.load()) return;
                    seen = gen_.load();
                }
                f_(i);
                if (left_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> lk(mu_);   // (no waiter between its check and its sleep)
                    done_cv_.notify_all();
                }
            }
        });
}
Crew::~Crew() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_.store(true);
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
}
void Crew::start(const std::function<void(int)>& f) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        f_ = f;
        left_.store((int) th_.size(), std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
}
void Crew::wait() {
    for (int k = 0; k < 4096; ++k) {   // (most waits: the threads done, or about to be)
        if (left_.load(std::memory_order_acquire) == 0) return;
        HY4_PAUSE();
    }
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return left_.load() == 0; });
}

// ---------------------------------------------------------------- Summer
namespace {
constexpr size_t kTile = 1024;   // (values a pass of the parts: an accumulator in L1)
const char* const kPerEnv = std::getenv("HY4_SUM_PER");
const size_t kPerThread = kPerEnv ? (size_t) std::atol(kPerEnv) : (size_t) 3072;   // (values a thread takes at least:
                                                                                    //  below it fewer threads join)
constexpr double kSpinS = 0.025;      // (a helper spins this long after its last sum, staying warm across P2P windows)
constexpr size_t kAddTeam = 65536;    // (add(): values from which the helpers join)
}  // namespace

Summer::Summer(int helpers, const std::vector<int>& cpus) {
    for (int h = 1; h <= helpers; ++h)
        th_.emplace_back([this, h, cpus] {
            pin_to(cpus);
            uint64_t seen = 0;
            auto last = std::chrono::steady_clock::now();
            for (;;) {
                const uint64_t ga = gen_act_.load(std::memory_order_acquire);
                const uint64_t gg = ga >> 16;
                if (quit_.load(std::memory_order_relaxed)) return;
                if (gg == seen) {
                    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - last).count() < kSpinS) {
                        // (the next sum seen within a pause: 64 pauses between looks are 4 us on a Skylake Xeon, whose
                        //  PAUSE is ~140 cycles - longer than a token window's whole sum, which waits for the last helper)
                        for (int i = 0; i < 64; ++i) {
                            HY4_PAUSE();
                            if ((gen_act_.load(std::memory_order_acquire) >> 16) != seen) break;
                        }
                        continue;
                    }
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_.wait_for(lk, std::chrono::milliseconds(50),
                                     [&] { return quit_.load() || (gen_act_.load() >> 16) != seen; });
                    }
                    sleeping_.fetch_sub(1, std::memory_order_relaxed);
                    continue;
                }
                seen = gg;
                const int act = (int) (ga & 0xffffu);
                if (h < act) {
                    run(std::min(n_, per_ * (size_t) h), std::min(n_, per_ * (size_t) (h + 1)));
                    done_.fetch_add(1, std::memory_order_release);
                }
                last = std::chrono::steady_clock::now();
            }
        });
}
Summer::~Summer() {
    quit_.store(true);
    {
        std::lock_guard<std::mutex> lk(mu_);
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
}
namespace {
inline float h2f(uint16_t h) {   // (IEEE half to float, exact)
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            int ee = -1;
            uint32_t mm = m;
            do {
                ++ee;
                mm <<= 1;
            } while (!(mm & 0x400));
            f = s | ((uint32_t) (127 - 15 - ee) << 23) | ((mm & 0x3ff) << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}
inline uint16_t f2h(float x) {   // (float to IEEE half, round to nearest even; |x| < 65504 here)
    uint32_t b;
    std::memcpy(&b, &x, 4);
    const uint32_t s = (b >> 16) & 0x8000;
    const int e = (int) ((b >> 23) & 0xff) - 127 + 15;
    uint32_t m = b & 0x7fffff;
    if (((b >> 23) & 0xff) == 0xff && m) return (uint16_t) (s | 0x7e00);   // (a NaN stays one, as F16C's)
    if (e <= 0) {   // (a half's subnormal, or zero)
        if (e < -10) return (uint16_t) s;
        m |= 0x800000;
        const int sh = 14 - e;
        uint32_t hm = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) ++hm;
        return (uint16_t) (s | hm);
    }
    uint32_t hm = m >> 13;
    const uint32_t rem = m & 0x1fff;
    uint32_t he = (uint32_t) e;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) {
        if (++hm == 0x400) {
            hm = 0;
            ++he;
        }
    }
    if (he >= 31) return (uint16_t) (s | 0x7c00);
    return (uint16_t) (s | (he << 10) | hm);
}
#if HY4_X86
// (no fma in the target: the products and sums round as the scalar loop's do)
__attribute__((target("f16c,avx2"))) void row16_f16c(const uint16_t* const* p, const float* sc, int np, int E, float* acc) {
    for (int k = 0; k + 8 <= E; k += 8) {
        __m256 a = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (p[0] + k))), _mm256_set1_ps(sc[0]));
        for (int j = 1; j < np; ++j)
            a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (p[j] + k))),
                                               _mm256_set1_ps(sc[j])));
        _mm256_storeu_ps(acc + k, a);
    }
}
__attribute__((target("f16c,avx2"))) void pack16_f16c(const float* acc, int E, float inv, uint16_t* out) {
    const __m256 vi = _mm256_set1_ps(inv);
    for (int k = 0; k + 8 <= E; k += 8)
        _mm_storeu_si128((__m128i*) (out + k), _mm256_cvtps_ph(_mm256_mul_ps(_mm256_loadu_ps(acc + k), vi), 0));
}
bool has_f16c_avx2() {
#if defined(_MSC_VER)
    int r[4];
    __cpuid(r, 1);
    const bool f16c = ((r[2] >> 29) & 1) != 0;
    const bool osx = ((r[2] >> 27) & 1) != 0;
    const bool avx = ((r[2] >> 28) & 1) != 0;
    if (!f16c || !osx || !avx || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return ((r[1] >> 5) & 1) != 0;
#else
    return __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avx2");
#endif
}
const bool g_f16c = has_f16c_avx2();
const bool g_avx512 =
#if defined(_MSC_VER) || defined(_WIN32) || defined(SYCL_LANGUAGE_VERSION)
    false;
#else
    __builtin_cpu_supports("avx512f");
#endif
#endif
}  // namespace

void Summer::run16(size_t r0, size_t r1) const {
    if (r0 == r1) return;
    // The caller and helpers keep their own scratch between sums. No shared row or per-job allocation.
    static thread_local std::vector<float> acc, sc;
    static thread_local std::vector<const uint16_t*> p;
    if (acc.size() < (size_t) E_) acc.resize((size_t) E_);
    if (p.size() < (size_t) n_parts_) p.resize((size_t) n_parts_);
    if (sc.size() < (size_t) n_parts_) sc.resize((size_t) n_parts_);
    [[maybe_unused]] bool use_f16c = false;
#if HY4_X86
    use_f16c = g_f16c && E_ % 8 == 0;
#endif
#if defined(HY4_TP_HOST_ONLY)
    if (summer_test::force_scalar) use_f16c = false;
    if (summer_test::observe_rows) summer_test::observe_rows(r0, r1, use_f16c);
#endif
    for (size_t r = r0; r < r1; ++r) {
        for (int j = 0; j < n_parts_; ++j) {
            p[(size_t) j] = parts16_ + (size_t) j * stride_ + r * (size_t) E_;
            sc[(size_t) j] = scales_[(size_t) j * sstride_ + r];
        }
        int k0 = 0;
#if HY4_X86
        if (use_f16c) {
            row16_f16c(p.data(), sc.data(), n_parts_, E_, acc.data());
            k0 = E_;
        }
#endif
        for (int k = k0; k < E_; ++k) {   // (the same products and order, without F16C)
            float a = h2f(p[0][k]) * sc[0];
            for (int j = 1; j < n_parts_; ++j) a += h2f(p[(size_t) j][k]) * sc[(size_t) j];
            acc[(size_t) k] = a;
        }
        float am = 0.0f;
        for (int k = 0; k < E_; ++k) am = std::max(am, std::fabs(acc[(size_t) k]));
        float f = 1.0f;
        while (am / f > 32768.0f && f < 1e30f) f *= 2.0f;
        osc_[r] = f;
        const float inv = 1.0f / f;
        uint16_t* o = out16_ + r * (size_t) E_;
#if HY4_X86
        if (use_f16c) {
            pack16_f16c(acc.data(), E_, inv, o);
            continue;
        }
#endif
        for (int k = 0; k < E_; ++k) o[k] = f2h(acc[(size_t) k] * inv);
    }
}
void Summer::sum16(uint16_t* out, float* osc, const uint16_t* parts, const float* scales, int n_parts, size_t stride,
                   size_t sstride, size_t rows, int E) {
    mode_ = 3;
    out16_ = out;
    osc_ = osc;
    parts16_ = parts;
    scales_ = scales;
    n_parts_ = n_parts;
    stride_ = stride;
    sstride_ = sstride;
    E_ = E;
    n_ = rows;
    go(rows);
    mode_ = 0;
}
// stream()'s work on values [a0, a1): the parts in order, each when its flag has come.  The caller's thread (a0 0)
// asks `stop` now and then; the others watch stop_
void Summer::run_stream(size_t a0, size_t a1) const {
    const size_t m = a1 > a0 ? a1 - a0 : 0;
    if (m == 0) return;   // (a thread past the values: the caller's waits for every flag)
    static thread_local std::vector<float> accv;
    if (accv.size() < m) accv.resize(m);
    float* acc = accv.data();
    const bool caller = a0 == 0;
    const int total = n_parts_ + n_extra_;
    for (int j = 0; j < total; ++j) {
        const volatile unsigned* f = flags_ + (size_t) j * fstride_;
        for (long spin = 0; (int) (*f - v_) < 0; ++spin) {
            HY4_PAUSE();
            if ((spin & 0xfff) == 0xfff) {
                if (stop_.load(std::memory_order_relaxed)) return;
                if (caller && (spin & 0xffff) == 0xffff && (*stopf_)()) {
                    stop_.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (caller && j == total - 1)
            t_last_ = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        const float* pj = parts_ + (size_t) j * stride_ + a0;
        if (j == 0) {
            std::memcpy(acc, pj, m * sizeof(float));
        } else if (j < n_parts_) {
            for (size_t k = 0; k < m; ++k) acc[k] += pj[k];
        } else if (a0 < n_short_) {
            const size_t ms = std::min(m, n_short_ - a0);
            for (size_t k = 0; k < ms; ++k) acc[k] += pj[k];
        }
    }
    std::memcpy(dst_ + a0, acc, m * sizeof(float));
}
bool Summer::stream(float* dst, const float* parts, int n_parts, size_t stride, size_t n, int n_extra, size_t n_short,
                    const volatile unsigned* flags, size_t fstride, unsigned v, const std::function<bool()>& stop,
                    double* t_last) {
    mode_ = 4;
    dst_ = dst;
    parts_ = parts;
    n_parts_ = n_parts;
    n_extra_ = n_extra;
    n_short_ = std::min(n_short, n);
    stride_ = stride;
    n_ = n;
    flags_ = flags;
    fstride_ = fstride;
    v_ = v;
    stopf_ = &stop;
    stop_.store(false, std::memory_order_relaxed);
    t_last_ = 0.0;
    go(n);
    mode_ = 0;
    if (t_last != nullptr) *t_last = t_last_;
    return !stop_.load(std::memory_order_relaxed);
}
#if HY4_X86
__attribute__((target("avx512f"))) void bf16_load_avx512(const uint16_t* src, float* dst, size_t m) {
    size_t k = 0;
    for (; k + 16 <= m; k += 16) {
        const __m256i h = _mm256_loadu_si256((const __m256i*) (src + k));
        const __m512i u = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
        _mm512_storeu_ps(dst + k, _mm512_castsi512_ps(u));
    }
    for (; k < m; ++k) {
        const uint32_t u = (uint32_t) src[k] << 16;
        std::memcpy(dst + k, &u, 4);
    }
}
__attribute__((target("avx512f"))) void bf16_add_avx512(const uint16_t* src, float* acc, size_t m) {
    size_t k = 0;
    for (; k + 16 <= m; k += 16) {
        const __m256i h = _mm256_loadu_si256((const __m256i*) (src + k));
        const __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
        _mm512_storeu_ps(acc + k, _mm512_add_ps(_mm512_loadu_ps(acc + k), v));
    }
    for (; k < m; ++k) {
        const uint32_t u = (uint32_t) src[k] << 16;
        float v;
        std::memcpy(&v, &u, 4);
        acc[k] += v;
    }
}
__attribute__((target("avx512f"))) void bf16_store_avx512(const float* acc, uint16_t* dst, size_t m) {
    const __m512i c7fff = _mm512_set1_epi32(0x7fff);
    const __m512i c1 = _mm512_set1_epi32(1);
    size_t k = 0;
    for (; k + 16 <= m; k += 16) {
        __m512i u = _mm512_castps_si512(_mm512_loadu_ps(acc + k));
        __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), c1);
        u = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(u, c7fff), lsb), 16);
        _mm256_storeu_si256((__m256i*) (dst + k), _mm512_cvtepi32_epi16(u));
    }
    for (; k < m; ++k) {
        uint32_t u;
        std::memcpy(&u, acc + k, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        dst[k] = (uint16_t) (u >> 16);
    }
}
__attribute__((target("avx512f"))) void bf16_add_store_avx512(const uint16_t* src, const float* acc, uint16_t* dst,
                                                             size_t m) {
    const __m512i c7fff = _mm512_set1_epi32(0x7fff);
    const __m512i c1 = _mm512_set1_epi32(1);
    size_t k = 0;
    for (; k + 16 <= m; k += 16) {
        const __m256i h = _mm256_loadu_si256((const __m256i*) (src + k));
        const __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
        const __m512 s = _mm512_add_ps(_mm512_loadu_ps(acc + k), v);
        __m512i u = _mm512_castps_si512(s);
        __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), c1);
        u = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(u, c7fff), lsb), 16);
        _mm256_storeu_si256((__m256i*) (dst + k), _mm512_cvtepi32_epi16(u));
    }
    for (; k < m; ++k) {
        const uint32_t us = (uint32_t) src[k] << 16;
        float vs;
        std::memcpy(&vs, &us, 4);
        const float sum = acc[k] + vs;
        uint32_t u;
        std::memcpy(&u, &sum, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        dst[k] = (uint16_t) (u >> 16);
    }
}
__attribute__((target("avx2"))) void bf16_load_avx2(const uint16_t* src, float* dst, size_t m) {
    size_t k = 0;
    for (; k + 8 <= m; k += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i*) (src + k));
        const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        _mm256_storeu_ps(dst + k, _mm256_castsi256_ps(u));
    }
    for (; k < m; ++k) {
        const uint32_t u = (uint32_t) src[k] << 16;
        std::memcpy(dst + k, &u, 4);
    }
}
__attribute__((target("avx2"))) void bf16_add_avx2(const uint16_t* src, float* acc, size_t m) {
    size_t k = 0;
    for (; k + 8 <= m; k += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i*) (src + k));
        const __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
        _mm256_storeu_ps(acc + k, _mm256_add_ps(_mm256_loadu_ps(acc + k), v));
    }
    for (; k < m; ++k) {
        const uint32_t u = (uint32_t) src[k] << 16;
        float v;
        std::memcpy(&v, &u, 4);
        acc[k] += v;
    }
}
__attribute__((target("avx2"))) void bf16_store_avx2(const float* acc, uint16_t* dst, size_t m) {
    const __m256i c7fff = _mm256_set1_epi32(0x7fff);
    const __m256i c1 = _mm256_set1_epi32(1);
    const __m256i mask = _mm256_set1_epi32(0xffff);
    size_t k = 0;
    for (; k + 8 <= m; k += 8) {
        __m256i u = _mm256_castps_si256(_mm256_loadu_ps(acc + k));
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), c1);
        u = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, c7fff), lsb), 16);
        u = _mm256_and_si256(u, mask);
        const __m128i lo = _mm256_castsi256_si128(u);
        const __m128i hi = _mm256_extracti128_si256(u, 1);
        _mm_storeu_si128((__m128i*) (dst + k), _mm_packus_epi32(lo, hi));
    }
    for (; k < m; ++k) {
        uint32_t u;
        std::memcpy(&u, acc + k, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        dst[k] = (uint16_t) (u >> 16);
    }
}
__attribute__((target("avx2"))) void bf16_add_store_avx2(const uint16_t* src, const float* acc, uint16_t* dst,
                                                         size_t m) {
    const __m256i c7fff = _mm256_set1_epi32(0x7fff);
    const __m256i c1 = _mm256_set1_epi32(1);
    const __m256i mask = _mm256_set1_epi32(0xffff);
    size_t k = 0;
    for (; k + 8 <= m; k += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i*) (src + k));
        const __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
        const __m256 s = _mm256_add_ps(_mm256_loadu_ps(acc + k), v);
        __m256i u = _mm256_castps_si256(s);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), c1);
        u = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, c7fff), lsb), 16);
        u = _mm256_and_si256(u, mask);
        const __m128i lo = _mm256_castsi256_si128(u);
        const __m128i hi = _mm256_extracti128_si256(u, 1);
        _mm_storeu_si128((__m128i*) (dst + k), _mm_packus_epi32(lo, hi));
    }
    for (; k < m; ++k) {
        const uint32_t us = (uint32_t) src[k] << 16;
        float vs;
        std::memcpy(&vs, &us, 4);
        const float sum = acc[k] + vs;
        uint32_t u;
        std::memcpy(&u, &sum, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        dst[k] = (uint16_t) (u >> 16);
    }
}
#endif
void Summer::set_order(const std::vector<int>& ord) { order_ = ord; }
void Summer::run_stream_bf16(size_t a0, size_t a1) const {
    const size_t m = a1 > a0 ? a1 - a0 : 0;
    if (m == 0) return;
    static thread_local std::vector<float> accv;
    if (accv.size() < m) accv.resize(m);
    float* acc = accv.data();
    uint16_t* dst = out16_ + a0;
    const bool caller = a0 == 0;
    const int total = n_parts_ + n_extra_;
    const bool use_ord = (int) order_.size() == n_parts_;
    for (int step = 0; step < total; ++step) {
        const int j = (step < n_parts_ && use_ord) ? order_[(size_t) step] : step;
        const volatile unsigned* f = flags_ + (size_t) j * fstride_;
        for (long spin = 0; (int) (*f - v_) < 0; ++spin) {
            HY4_PAUSE();
            if ((spin & 0xfff) == 0xfff) {
                if (stop_.load(std::memory_order_relaxed)) return;
                if (caller && (spin & 0xffff) == 0xffff && (*stopf_)()) {
                    stop_.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const bool is_last = (step == total - 1);
        if (caller && is_last)
            t_last_ = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        const uint16_t* pj = parts16_ + (size_t) j * stride_ + a0;
        if (step == 0) {
#if HY4_X86
            if (g_avx512) { bf16_load_avx512(pj, acc, m); continue; }
            if (g_f16c) { bf16_load_avx2(pj, acc, m); continue; }
#endif
            for (size_t k = 0; k < m; ++k) {
                const uint32_t u = (uint32_t) pj[k] << 16;
                std::memcpy(acc + k, &u, 4);
            }
        } else if (j < n_parts_) {
#if HY4_X86
            if (g_avx512) {
                if (is_last) { bf16_add_store_avx512(pj, acc, dst, m); return; }
                bf16_add_avx512(pj, acc, m);
                continue;
            }
            if (g_f16c) {
                if (is_last) { bf16_add_store_avx2(pj, acc, dst, m); return; }
                bf16_add_avx2(pj, acc, m);
                continue;
            }
#endif
            for (size_t k = 0; k < m; ++k) {
                const uint32_t u = (uint32_t) pj[k] << 16;
                float v;
                std::memcpy(&v, &u, 4);
                acc[k] += v;
            }
        } else if (a0 < n_short_) {
            const size_t ms = std::min(m, n_short_ - a0);
#if HY4_X86
            if (g_avx512) {
                if (is_last && ms == m) { bf16_add_store_avx512(pj, acc, dst, m); return; }
                bf16_add_avx512(pj, acc, ms);
                continue;
            }
            if (g_f16c) {
                if (is_last && ms == m) { bf16_add_store_avx2(pj, acc, dst, m); return; }
                bf16_add_avx2(pj, acc, ms);
                continue;
            }
#endif
            for (size_t k = 0; k < ms; ++k) {
                const uint32_t u = (uint32_t) pj[k] << 16;
                float v;
                std::memcpy(&v, &u, 4);
                acc[k] += v;
            }
        }
    }
#if HY4_X86
    if (g_avx512) { bf16_store_avx512(acc, dst, m); return; }
    if (g_f16c) { bf16_store_avx2(acc, dst, m); return; }
#endif
    for (size_t k = 0; k < m; ++k) {
        uint32_t u;
        std::memcpy(&u, acc + k, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        dst[k] = (uint16_t) (u >> 16);
    }
}
bool Summer::stream_bf16(uint16_t* dst, const uint16_t* parts, int n_parts, size_t stride, size_t n, int n_extra,
                         size_t n_short, const volatile unsigned* flags, size_t fstride, unsigned v,
                         const std::function<bool()>& stop, double* t_last) {
    mode_ = 5;
    out16_ = dst;
    parts16_ = parts;
    n_parts_ = n_parts;
    n_extra_ = n_extra;
    n_short_ = std::min(n_short, n);
    stride_ = stride;
    n_ = n;
    flags_ = flags;
    fstride_ = fstride;
    v_ = v;
    stopf_ = &stop;
    stop_.store(false, std::memory_order_relaxed);
    t_last_ = 0.0;
    go(n);
    mode_ = 0;
    if (t_last != nullptr) *t_last = t_last_;
    return !stop_.load(std::memory_order_relaxed);
}
void Summer::run(size_t a0, size_t a1) const {
    if (mode_ == 3) {
        run16(a0, a1);
        return;
    }
    if (mode_ == 4) {
        run_stream(a0, a1);
        return;
    }
    if (mode_ == 5) {
        run_stream_bf16(a0, a1);
        return;
    }
    if (mode_ != 0) {   // (add(): dst = src, or dst += src)
        if (mode_ == 1) std::memcpy(dst_ + a0, parts_ + a0, (a1 - a0) * sizeof(float));
        else
            for (size_t i = a0; i < a1; ++i) dst_[i] += parts_[i];
        return;
    }
    float acc[kTile];
    for (size_t i = a0; i < a1; i += kTile) {
        const size_t m = std::min(kTile, a1 - i);
        const float* p0 = parts_ + i;
        for (size_t k = 0; k < m; ++k) acc[k] = p0[k];
        for (int j = 1; j < n_parts_; ++j) {
            const float* pj = parts_ + (size_t) j * stride_ + i;
            for (size_t k = 0; k < m; ++k) acc[k] += pj[k];
        }
        if (i < n_short_) {
            const size_t ms = std::min(m, n_short_ - i);
            for (int j = n_parts_; j < n_parts_ + n_extra_; ++j) {
                const float* pj = parts_ + (size_t) j * stride_ + i;
                for (size_t k = 0; k < ms; ++k) acc[k] += pj[k];
            }
        }
        std::memcpy(dst_ + i, acc, m * sizeof(float));
    }
}
void Summer::add(float* dst, const float* src, size_t n, bool first) {
    dst_ = dst;
    parts_ = src;
    n_parts_ = 1;
    n_extra_ = 0;
    n_short_ = 0;
    stride_ = 0;
    n_ = n;
    mode_ = first ? 1 : 2;
    if (n < kAddTeam) run(0, n);   // (a window's part: the caller alone - the team's hand-offs cost more than it)
    else go(n);
    mode_ = 0;
}
void Summer::sum(float* dst, const float* parts, int n_parts, size_t stride, size_t n, int n_extra, size_t n_short) {
    mode_ = 0;
    dst_ = dst;
    parts_ = parts;
    n_parts_ = n_parts;
    n_extra_ = n_extra;
    n_short_ = std::min(n_short, n);
    stride_ = stride;
    n_ = n;
    go(n);
}
void Summer::windows_solo(bool on) {
    solo_ = on && kPerEnv == nullptr;   // (HY4_SUM_PER, when set, decides alone)
}
void Summer::go(size_t n) {
    const int threads = (int) th_.size() + 1;
    int act = 1;
    if (mode_ == 3) {
        const auto plan = plan_sum16(n, threads);
        per_ = plan.per;
        act = plan.active;
    } else if (!th_.empty() && !((mode_ == 4 || mode_ == 5) && solo_) && n >= 2 * kPerThread) {
        per_ = std::max(kPerThread, ((n + (size_t) threads - 1) / (size_t) threads + 15) / 16 * 16);
        act = std::min(threads, (int) ((n + per_ - 1) / per_));
    }
    if (act <= 1) {
        per_ = n;
        run(0, n);
        return;
    }
    const unsigned d0 = done_.load(std::memory_order_relaxed);
    const uint64_t next_g = (gen_act_.load(std::memory_order_relaxed) >> 16) + 1u;
    gen_act_.store((next_g << 16) | (uint64_t) act, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) {
        { std::lock_guard<std::mutex> lk(mu_); }
        cv_.notify_all();
    }
    run(0, std::min(n, per_));
    const unsigned want = d0 + (unsigned) (act - 1);
    while ((int) (done_.load(std::memory_order_acquire) - want) < 0) HY4_PAUSE();
}

// ---------------------------------------------------------------- NUMA
int gpu_numa_node(int dev) {
#if defined(__linux__) && !defined(HY4_TP_HOST_ONLY)
    char bus[64] = {0};
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    std::string id(bus);
    for (char& c : id) c = (char) std::tolower((unsigned char) c);
    // (CUDA gives an 8-digit domain: sysfs names 4)
    if (id.size() > 12 && id.compare(0, 4, "0000") == 0) id = id.substr(4);
    std::ifstream f("/sys/bus/pci/devices/" + id + "/numa_node");
    int n = -1;
    if (f >> n) return n;
#else
    (void) dev;
#endif
    return -1;
}
std::vector<int> node_cpus(int node) {
    std::vector<int> v;
#if defined(__linux__)
    if (node < 0) return v;
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string s;
    if (!std::getline(f, s)) return v;
    v = tp_affinity::parse_cpulist(s);
    cpu_set_t allowed;
    if (tp_affinity::inherited_affinity_mask(allowed)) v = tp_affinity::filter_cpus(v, true, allowed);
#else
    (void) node;
#endif
    return v;
}
bool bind_memory_to(int node) {
#if defined(__linux__) && defined(SYS_set_mempolicy)
    if (node < 0 || node >= 128) return false;
    unsigned long mask[2] = {0, 0};
    mask[node / 64] = 1ul << (node % 64);
    return syscall(SYS_set_mempolicy, 2 /* MPOL_BIND */, mask, (unsigned long) 129) == 0;
#else
    (void) node;
    return false;
#endif
}
void unbind_memory() {
#if defined(__linux__) && defined(SYS_set_mempolicy)
    (void) syscall(SYS_set_mempolicy, 0 /* MPOL_DEFAULT */, nullptr, (unsigned long) 0);
#endif
}
void pin_to(const std::vector<int>& cpus) {
#if defined(__linux__)
    if (cpus.empty()) return;
    cpu_set_t allowed;
    const bool has_mask = tp_affinity::inherited_affinity_mask(allowed);
    cpu_set_t set;
    if (tp_affinity::make_affinity_set(cpus, has_mask, allowed, set))
        (void) pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#else
    (void) cpus;
#endif
}

}  // namespace hy4
