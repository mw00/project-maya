#include "nc_threads.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define NC_HAVE_X86_F16C_DISPATCH 1
#endif
namespace nc {
int physical_core_count() {
    const int logical = (int) std::max(1u, std::thread::hardware_concurrency());
#if defined(__linux__)
    std::ifstream fc("/sys/devices/system/cpu/online");
    std::set<std::pair<int, int>> cores;
    const int n = (int) std::max(1u, std::thread::hardware_concurrency());
    for (int c = 0; c < n; ++c) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        std::ifstream f1(base + "core_id"), f2(base + "physical_package_id");
        int core = -1, pkg = -1;
        if ((f1 >> core) && (f2 >> pkg)) { cores.insert({pkg, core}); }
    }
    if (!cores.empty()) { return std::min(logical, (int) cores.size()); }
#endif
    return logical;
}
struct thread_pool::impl {
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_start, cv_done;
    uint64_t generation = 0;
    bool stop = false;
    int active = 0;
    const std::function<void(int64_t, int64_t)> * fn = nullptr;
    int64_t n = 0, chunk = 1, n_chunks = 0;
    std::atomic<int64_t> next{0};
    std::mutex err_mtx;
    std::exception_ptr err;
    void run_chunks() {
        for (;;) {
            const int64_t c = next.fetch_add(1);
            if (c >= n_chunks) { break; }
            const int64_t b = c * chunk;
            const int64_t e = std::min(n, b + chunk);
            try { (*fn)(b, e); }
            catch (...) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!err) { err = std::current_exception(); }
            }
        }
    }
    void loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&] { return stop || generation != seen; });
                if (stop) { return; }
                seen = generation;
            }
            run_chunks();
            { std::lock_guard<std::mutex> lk(mtx); if (--active == 0) { cv_done.notify_one(); } }
        }
    }
};
thread_pool::thread_pool(int n_threads) : p_(new impl) {
    if (n_threads <= 0) { n_threads = physical_core_count(); }
    n_threads_ = std::max(1, n_threads);
    p_->workers.reserve((size_t) n_threads_ - 1);
    for (int i = 1; i < n_threads_; ++i) { p_->workers.emplace_back([this] { p_->loop(); }); }
}
thread_pool::~thread_pool() {
    { std::lock_guard<std::mutex> lk(p_->mtx); p_->stop = true; }
    p_->cv_start.notify_all();
    for (auto & t : p_->workers) { t.join(); }
}
void thread_pool::parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> & fn, int64_t min_chunk) {
    if (n <= 0) { return; }
    min_chunk = std::max<int64_t>(1, min_chunk);
    if (p_->workers.empty() || n <= min_chunk) { fn(0, n); return; }
    const int64_t target = (n + (int64_t) n_threads_ * 4 - 1) / ((int64_t) n_threads_ * 4);
    const int64_t chunk = std::max(min_chunk, target);
    {
        std::lock_guard<std::mutex> lk(p_->mtx);
        p_->fn = &fn; p_->n = n; p_->chunk = chunk; p_->n_chunks = (n + chunk - 1) / chunk;
        p_->next.store(0); p_->active = (int) p_->workers.size(); p_->err = nullptr; ++p_->generation;
    }
    p_->cv_start.notify_all();
    p_->run_chunks();
    {
        std::unique_lock<std::mutex> lk(p_->mtx);
        p_->cv_done.wait(lk, [&] { return p_->active == 0; });
        p_->fn = nullptr;
    }
    if (p_->err) { std::exception_ptr e = p_->err; p_->err = nullptr; std::rethrow_exception(e); }
}

namespace {
inline float f16_to_f32_scalar(uint16_t h) {
    const uint32_t s = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t e = ((uint32_t) h >> 10) & 0x1fu;
    const uint32_t m = (uint32_t) h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) { u = s; }
        else {
            uint32_t mm = m, ee = 127u - 14u;
            while ((mm & 0x400u) == 0u) { mm <<= 1; --ee; }
            u = s | (ee << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31u) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_scalar(float f) {
    if (f > 65504.0f) { f = 65504.0f; }
    else if (f < -65504.0f) { f = -65504.0f; }
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const uint16_t s = (uint16_t) ((u >> 16) & 0x8000u);
    const int      e = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t       m = u & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) { return s; }
        m = (m | 0x800000u) >> (1 - e);
        return (uint16_t) (s | ((m + 0x1000u) >> 13));
    }
    if (e >= 31) { return (uint16_t) (s | 0x7bffu); }
    return (uint16_t) (s | ((uint32_t) e << 10) | ((m + 0x1000u) >> 13));
}

void f16_sum_range_scalar(const uint16_t * const * ins, int n_devs, uint16_t * out, int64_t b, int64_t e) {
    for (int64_t i = b; i < e; ++i) {
        float acc = f16_to_f32_scalar(ins[0][i]);
        for (int d = 1; d < n_devs; ++d) { acc += f16_to_f32_scalar(ins[d][i]); }
        out[i] = f32_to_f16_scalar(acc);
    }
}

#ifdef NC_HAVE_X86_F16C_DISPATCH
__attribute__((target("avx2,f16c")))
void f16_sum_range_avx2(const uint16_t * const * ins, int n_devs, uint16_t * out, int64_t b, int64_t e) {
    const __m256 vmax = _mm256_set1_ps(65504.0f);
    const __m256 vmin = _mm256_set1_ps(-65504.0f);
    int64_t i = b;
    if (n_devs == 4) {
        const uint16_t * p0 = ins[0];
        const uint16_t * p1 = ins[1];
        const uint16_t * p2 = ins[2];
        const uint16_t * p3 = ins[3];
        for (; i + 16 <= e; i += 16) {
            __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + i)));
            __m256 a1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + i + 8)));
            a0 = _mm256_add_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + i))));
            a1 = _mm256_add_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + i + 8))));
            a0 = _mm256_add_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p2 + i))));
            a1 = _mm256_add_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p2 + i + 8))));
            a0 = _mm256_add_ps(a0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p3 + i))));
            a1 = _mm256_add_ps(a1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p3 + i + 8))));
            a0 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a0));
            a1 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a1));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), _mm256_cvtps_ph(a0, _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i + 8), _mm256_cvtps_ph(a1, _MM_FROUND_TO_NEAREST_INT));
        }
    } else if (n_devs == 2) {
        const uint16_t * p0 = ins[0];
        const uint16_t * p1 = ins[1];
        for (; i + 16 <= e; i += 16) {
            __m256 a0 = _mm256_add_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + i))),
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + i))));
            __m256 a1 = _mm256_add_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + i + 8))),
                _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + i + 8))));
            a0 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a0));
            a1 = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a1));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), _mm256_cvtps_ph(a0, _MM_FROUND_TO_NEAREST_INT));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i + 8), _mm256_cvtps_ph(a1, _MM_FROUND_TO_NEAREST_INT));
        }
    }
    for (; i + 8 <= e; i += 8) {
        __m256 a = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ins[0] + i)));
        for (int d = 1; d < n_devs; ++d) {
            a = _mm256_add_ps(a, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ins[d] + i))));
        }
        a = _mm256_min_ps(vmax, _mm256_max_ps(vmin, a));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), _mm256_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT));
    }
    if (i < e) { f16_sum_range_scalar(ins, n_devs, out, i, e); }
}
#endif
}  // namespace

void f16_allreduce_sum_cpu(thread_pool & pool, const uint16_t * const * ins, int n_devs, uint16_t * out, size_t n) {
    if (n == 0 || n_devs <= 0) { return; }
    if (n_devs == 1) {
        std::memcpy(out, ins[0], n * sizeof(uint16_t));
        return;
    }
#ifdef NC_HAVE_X86_F16C_DISPATCH
    static const bool has_avx2_f16c = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c"));
    if (has_avx2_f16c) {
        pool.parallel_for((int64_t) n, [&](int64_t b, int64_t e) {
            f16_sum_range_avx2(ins, n_devs, out, b, e);
        }, 16384);
        return;
    }
#endif
    pool.parallel_for((int64_t) n, [&](int64_t b, int64_t e) {
        f16_sum_range_scalar(ins, n_devs, out, b, e);
    }, 16384);
}

namespace {
void i8_blk256_sum_range_scalar(const int8_t * const * q_ins, const float * const * s_ins, int n_devs,
                                int8_t * q_out, float * s_out, int64_t b0, int64_t b1) {
    float tmp[256];
    for (int64_t b = b0; b < b1; ++b) {
        const size_t off = (size_t) b * 256u;
        const float s0 = s_ins[0][b];
        const int8_t * p0 = q_ins[0] + off;
        for (int i = 0; i < 256; ++i) { tmp[i] = s0 * (float) p0[i]; }
        for (int d = 1; d < n_devs; ++d) {
            const float sd = s_ins[d][b];
            const int8_t * pd = q_ins[d] + off;
            for (int i = 0; i < 256; ++i) { tmp[i] += sd * (float) pd[i]; }
        }
        float mx = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float a = std::fabs(tmp[i]);
            if (a > mx) { mx = a; }
        }
        const float sc  = mx > 1e-30f ? (mx / 127.0f) : 0.0f;
        const float inv = mx > 1e-30f ? (127.0f / mx) : 0.0f;
        s_out[b] = sc;
        int8_t * po = q_out + off;
        for (int i = 0; i < 256; ++i) {
            int qi = (int) std::lrintf(tmp[i] * inv);
            if (qi > 127) { qi = 127; }
            else if (qi < -127) { qi = -127; }
            po[i] = (int8_t) qi;
        }
    }
}

#ifdef NC_HAVE_X86_F16C_DISPATCH
__attribute__((target("avx2,fma")))
void i8_blk256_sum_range_avx2(const int8_t * const * q_ins, const float * const * s_ins, int n_devs,
                              int8_t * q_out, float * s_out, int64_t b0, int64_t b1) {
    alignas(32) float tmp[256];
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int64_t b = b0; b < b1; ++b) {
        const size_t off = (size_t) b * 256u;
        __m256 vmax = _mm256_setzero_ps();
        if (n_devs == 4) {
            const __m256 s0 = _mm256_set1_ps(s_ins[0][b]);
            const __m256 s1 = _mm256_set1_ps(s_ins[1][b]);
            const __m256 s2 = _mm256_set1_ps(s_ins[2][b]);
            const __m256 s3 = _mm256_set1_ps(s_ins[3][b]);
            const int8_t * p0 = q_ins[0] + off;
            const int8_t * p1 = q_ins[1] + off;
            const int8_t * p2 = q_ins[2] + off;
            const int8_t * p3 = q_ins[3] + off;
            for (int i = 0; i < 256; i += 8) {
                __m256 a = _mm256_mul_ps(s0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0 + i)))));
                a = _mm256_fmadd_ps(s1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p1 + i)))), a);
                a = _mm256_fmadd_ps(s2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p2 + i)))), a);
                a = _mm256_fmadd_ps(s3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p3 + i)))), a);
                _mm256_store_ps(tmp + i, a);
                vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, a));
            }
        } else {
            const __m256 s0 = _mm256_set1_ps(s_ins[0][b]);
            const int8_t * p0 = q_ins[0] + off;
            for (int i = 0; i < 256; i += 8) {
                __m256 a = _mm256_mul_ps(s0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p0 + i)))));
                for (int d = 1; d < n_devs; ++d) {
                    const __m256 sd = _mm256_set1_ps(s_ins[d][b]);
                    a = _mm256_fmadd_ps(sd, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q_ins[d] + off + i)))), a);
                }
                _mm256_store_ps(tmp + i, a);
                vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, a));
            }
        }
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 m4 = _mm_max_ps(lo, hi);
        __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
        const float mx  = _mm_cvtss_f32(m1);
        const float sc  = mx > 1e-30f ? (mx / 127.0f) : 0.0f;
        const float inv = mx > 1e-30f ? (127.0f / mx) : 0.0f;
        s_out[b] = sc;
        const __m256 vinv = _mm256_set1_ps(inv);
        int8_t * po = q_out + off;
        for (int i = 0; i < 256; i += 16) {
            const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(tmp + i), vinv));
            const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_load_ps(tmp + i + 8), vinv));
            // Pack 2x8 int32 -> 16 int16 -> 16 int8 (lane-permuted, fix with permute4x64)
            const __m256i p16 = _mm256_packs_epi32(i0, i1);
            const __m256i p16_ord = _mm256_permute4x64_epi64(p16, 0xD8);
            const __m128i lo16 = _mm256_castsi256_si128(p16_ord);
            const __m128i hi16 = _mm256_extracti128_si256(p16_ord, 1);
            const __m128i p8 = _mm_packs_epi16(lo16, hi16);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(po + i), p8);
        }
    }
}
#endif
}  // namespace

void i8_blk256_allreduce_sum_cpu(thread_pool & pool, const int8_t * const * q_ins, const float * const * s_ins,
                                 int n_devs, int8_t * q_out, float * s_out, size_t blk0, size_t n_blks) {
    if (n_blks == 0 || n_devs <= 0) { return; }
#ifdef NC_HAVE_X86_F16C_DISPATCH
    static const bool has_avx2_fma = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
    if (has_avx2_fma) {
        pool.parallel_for((int64_t) n_blks, [&](int64_t b, int64_t e) {
            i8_blk256_sum_range_avx2(q_ins, s_ins, n_devs, q_out, s_out, (int64_t) blk0 + b, (int64_t) blk0 + e);
        }, 64);
        return;
    }
#endif
    pool.parallel_for((int64_t) n_blks, [&](int64_t b, int64_t e) {
        i8_blk256_sum_range_scalar(q_ins, s_ins, n_devs, q_out, s_out, (int64_t) blk0 + b, (int64_t) blk0 + e);
    }, 64);
}
}  // namespace nc
