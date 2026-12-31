// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "include/maya/side_table.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace maya::side {
namespace {

[[noreturn]] void fail(const std::string &message) { throw std::runtime_error("side table: " + message); }

uint16_t load_le16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}
uint32_t load_le32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
void store_le16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
}
void store_le32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
    p[2] = static_cast<uint8_t>(v >> 16);
    p[3] = static_cast<uint8_t>(v >> 24);
}

uint64_t round_shift_even(uint64_t m, int s) {
    if (s <= 0) return m << (-s);
    if (s >= 64) return 0;
    const uint64_t half = 1ull << (s - 1);
    const uint64_t mask = (1ull << s) - 1;
    uint64_t q = m >> s;
    const uint64_t rem = m & mask;
    if (rem > half || (rem == half && (q & 1))) ++q;
    return q;
}

float half_to_float(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t man  = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            const float v = static_cast<float>(std::ldexp(static_cast<double>(man), -24));
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (man << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof x);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t exp  = (x >> 23) & 0xffu;
    const uint32_t man  = x & 0x7fffffu;
    if (exp == 0xffu) {
        if (man) return static_cast<uint16_t>(sign | 0x7e00u | ((man >> 13) & 0x1ffu));
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    const int32_t e    = static_cast<int32_t>(exp) - 127;
    const uint64_t m   = static_cast<uint64_t>(man | 0x800000u);
    if (e > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e >= -14) {
        uint64_t q = round_shift_even(m, 13);
        int32_t he = e + 15;
        if (q == 0x800u) {
            q = 0x400u;
            ++he;
        }
        if (he >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | (static_cast<uint16_t>(he) << 10) | (static_cast<uint16_t>(q) & 0x3ffu));
    }
    const int s = -e - 1;
    if (s >= 32) return static_cast<uint16_t>(sign);
    const uint64_t q = round_shift_even(m, s);
    if (q >= 0x400u) return static_cast<uint16_t>(sign | 0x0400u);
    return static_cast<uint16_t>(sign | q);
}

uint16_t float_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof x);
    if ((x & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((x >> 16) | 0x0040u);
    const uint32_t lsb = (x >> 16) & 1u;
    x += 0x7fffu + lsb;
    return static_cast<uint16_t>(x >> 16);
}

float bf16_to_float(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float out;
    std::memcpy(&out, &bits, sizeof out);
    return out;
}

// Round to nearest, ties to even, to an integral double.
double round_even(double x) {
    const double f = std::floor(x);
    const double d = x - f;
    if (d > 0.5) return f + 1.0;
    if (d < 0.5) return f;
    return std::fmod(f, 2.0) == 0.0 ? f : f + 1.0;
}

float e4m3_to_float(uint8_t code) {
    const float sign = (code & 0x80u) ? -1.0f : 1.0f;
    const int exp = (code >> 3) & 0x0f;
    const int man = code & 0x07;
    if (exp == 15 && man == 7) return std::numeric_limits<float>::quiet_NaN();
    if (exp == 0) return sign * static_cast<float>(man * std::ldexp(1.0, -9));
    return sign * static_cast<float>((8 + man) * std::ldexp(1.0, exp - 10));
}

uint8_t float_to_e4m3(float value) {
    if (std::isnan(value)) return 0x7fu;
    const uint8_t sign = std::signbit(value) ? 0x80u : 0u;
    const double a = std::fabs(static_cast<double>(value));
    if (a == 0.0) return sign;
    if (a >= 448.0) return static_cast<uint8_t>(sign | 0x7eu);
    if (a < std::ldexp(1.0, -6)) {
        double q = round_even(a * 512.0);
        if (q >= 8.0) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    int exp = 0;
    double frac = std::frexp(a, &exp);  // a = frac * 2^exp, frac in [0.5, 1)
    int unbiased = exp - 1;
    double mant = (frac * 2.0 - 1.0) * 8.0;
    double r = round_even(mant);
    if (r >= 8.0) {
        r -= 8.0;
        ++unbiased;
    }
    int biased = unbiased + 7;
    if (biased >= 15 && r >= 7.0) return static_cast<uint8_t>(sign | 0x7eu);
    if (biased > 15) return static_cast<uint8_t>(sign | 0x7eu);
    if (biased < 1) return static_cast<uint8_t>(sign);
    return static_cast<uint8_t>(sign | (biased << 3) | static_cast<int>(r));
}

constexpr float fp4_values[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

uint8_t fp4_encode(float value) {
    const uint8_t sign = std::signbit(value) ? 0x8u : 0u;
    const float a = std::fabs(value);
    uint8_t best = 0;
    float best_err = std::fabs(a - fp4_values[0]);
    for (uint8_t i = 1; i < 8; ++i) {
        const float err = std::fabs(a - fp4_values[i]);
        if (err < best_err || (err == best_err && (i & 1u) == 0u && (best & 1u) != 0u)) {
            best = i;
            best_err = err;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

float fp4_decode(uint8_t code) {
    const float v = fp4_values[code & 7u];
    return (code & 8u) ? -v : v;
}

void decode_block(row_type type, uint32_t values, const uint8_t * src, float scale, float * dst) {
    switch (type) {
    case row_f32:
        for (uint32_t i = 0; i < values; ++i) {
            uint32_t bits = load_le32(src + 4 * i);
            float v;
            std::memcpy(&v, &bits, sizeof v);
            dst[i] = v * scale;
        }
        break;
    case row_f16:
        for (uint32_t i = 0; i < values; ++i) dst[i] = half_to_float(load_le16(src + 2 * i)) * scale;
        break;
    case row_bf16:
        for (uint32_t i = 0; i < values; ++i) dst[i] = bf16_to_float(load_le16(src + 2 * i)) * scale;
        break;
    case row_int8:
        for (uint32_t i = 0; i < values; ++i) {
            dst[i] = static_cast<float>(static_cast<int8_t>(src[i])) * scale;
        }
        break;
    case row_q8_0: {
        for (uint32_t base = 0; base < values; base += 32) {
            const uint8_t * b = src + (base / 32) * 34;
            const float d = half_to_float(load_le16(b)) * scale;
            for (uint32_t i = 0; i < 32; ++i) {
                dst[base + i] = static_cast<float>(static_cast<int8_t>(b[2 + i])) * d;
            }
        }
        break;
    }
    case row_mxfp8: {
        for (uint32_t base = 0; base < values; base += 32) {
            const uint8_t * b = src + (base / 32) * 33;
            const float d = static_cast<float>(std::ldexp(1.0, static_cast<int>(b[0]) - 127)) * scale;
            for (uint32_t i = 0; i < 32; ++i) dst[base + i] = e4m3_to_float(b[1 + i]) * d;
        }
        break;
    }
    case row_nvfp4: {
        for (uint32_t base = 0; base < values; base += 16) {
            const uint8_t * b = src + (base / 16) * 9;
            const float d = e4m3_to_float(b[0]) * scale;
            for (uint32_t i = 0; i < 16; ++i) {
                const uint8_t nib = (i & 1u) ? (b[1 + i / 2] >> 4) : (b[1 + i / 2] & 0x0fu);
                dst[base + i] = fp4_decode(nib) * d;
            }
        }
        break;
    }
    case row_f8_e4m3:
        for (uint32_t i = 0; i < values; ++i) dst[i] = e4m3_to_float(src[i]) * scale;
        break;
    default:
        fail("unknown row type");
    }
}

void encode_block(row_type type, uint32_t values, const float * src, float scale, uint8_t * dst) {
    if (!(scale > 0.0f) || !std::isfinite(scale)) fail("scale must be finite and positive");
    switch (type) {
    case row_f32:
        for (uint32_t i = 0; i < values; ++i) {
            const float v = src[i] / scale;
            uint32_t bits;
            std::memcpy(&bits, &v, sizeof bits);
            store_le32(dst + 4 * i, bits);
        }
        break;
    case row_f16:
        for (uint32_t i = 0; i < values; ++i) store_le16(dst + 2 * i, float_to_half(src[i] / scale));
        break;
    case row_bf16:
        for (uint32_t i = 0; i < values; ++i) store_le16(dst + 2 * i, float_to_bf16(src[i] / scale));
        break;
    case row_int8:
        for (uint32_t i = 0; i < values; ++i) {
            double q = round_even(static_cast<double>(src[i]) / static_cast<double>(scale));
            if (q > 127.0) q = 127.0;
            if (q < -127.0) q = -127.0;
            dst[i] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
        break;
    case row_q8_0: {
        for (uint32_t base = 0; base < values; base += 32) {
            uint8_t * b = dst + (base / 32) * 34;
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[base + i] / scale));
            const uint16_t hscale = float_to_half(amax / 127.0f);
            const float d = half_to_float(hscale);
            store_le16(b, hscale);
            for (uint32_t i = 0; i < 32; ++i) {
                const double v = static_cast<double>(src[base + i]) / static_cast<double>(scale);
                double q = d > 0.0f ? round_even(v / static_cast<double>(d)) : 0.0;
                if (q > 127.0) q = 127.0;
                if (q < -127.0) q = -127.0;
                b[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
        break;
    }
    case row_mxfp8: {
        for (uint32_t base = 0; base < values; base += 32) {
            uint8_t * b = dst + (base / 32) * 33;
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[base + i] / scale));
            uint8_t e8 = 127;
            if (amax > 0.0f) {
                e8 = 254;
                for (int e = 0; e <= 254; ++e) {
                    if (static_cast<double>(amax) <= 448.0 * std::ldexp(1.0, e - 127)) {
                        e8 = static_cast<uint8_t>(e);
                        break;
                    }
                }
            }
            b[0] = e8;
            const double d = std::ldexp(1.0, static_cast<int>(e8) - 127);
            for (uint32_t i = 0; i < 32; ++i) {
                const double v = static_cast<double>(src[base + i]) / static_cast<double>(scale);
                b[1 + i] = float_to_e4m3(static_cast<float>(v / d));
            }
        }
        break;
    }
    case row_nvfp4: {
        for (uint32_t base = 0; base < values; base += 16) {
            uint8_t * b = dst + (base / 16) * 9;
            float amax = 0.0f;
            for (uint32_t i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(src[base + i] / scale));
            uint8_t sbyte = float_to_e4m3(amax / 6.0f);
            if (sbyte == 0 || sbyte == 0x80u) sbyte = amax > 0.0f ? 0x01u : 0u;
            b[0] = sbyte;
            const float d = e4m3_to_float(sbyte);
            for (uint32_t i = 0; i < 16; ++i) {
                if ((i & 1u) == 0) b[1 + i / 2] = 0;
                const float v = (src[base + i] / scale) / d;
                const uint8_t nib = d > 0.0f ? fp4_encode(v) : 0u;
                b[1 + i / 2] |= (i & 1u) ? static_cast<uint8_t>(nib << 4) : nib;
            }
        }
        break;
    }
    case row_f8_e4m3:
        for (uint32_t i = 0; i < values; ++i) dst[i] = float_to_e4m3(src[i] / scale);
        break;
    default:
        fail("unknown row type");
    }
}

void validate_table(const table_desc & t) {
    if (t.type < row_f32 || t.type > row_f8_e4m3) fail("unknown row type");
    if (t.rows == 0) fail("table has no rows");
    if (t.values == 0) fail("table has no values");
    const uint64_t expected = row_bytes(static_cast<row_type>(t.type), t.values);
    if (expected == 0) fail("invalid row geometry");
    if (t.encoded != expected) fail("encoded row size does not match the geometry");
    if (!(t.scale > 0.0f) || !std::isfinite(t.scale)) fail("scale must be finite and positive");
    if (t.rows > std::numeric_limits<uint64_t>::max() / expected) fail("table size overflow");
}

struct MemoryCtx {
    const uint8_t * bytes = nullptr;
    uint64_t total = 0;
};

int memory_read(void * user, const table_desc & t, const uint32_t * ids, uint32_t count, uint8_t * dst,
                size_t dst_bytes, char * err, size_t err_bytes) {
    auto & c = *static_cast<MemoryCtx *>(user);
    if (count > 0 && !ids) {
        std::snprintf(err, err_bytes, "null row id list");
        return 1;
    }
    if (static_cast<uint64_t>(count) * t.encoded > dst_bytes) {
        std::snprintf(err, err_bytes, "destination too small");
        return 1;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (ids[i] >= t.rows) {
            std::snprintf(err, err_bytes, "row id out of range");
            return 1;
        }
        const uint64_t off = static_cast<uint64_t>(ids[i]) * t.encoded;
        if (off + t.encoded > c.total) {
            std::snprintf(err, err_bytes, "source shorter than table");
            return 1;
        }
        std::memcpy(dst + static_cast<size_t>(i) * t.encoded, c.bytes + off, t.encoded);
    }
    return 0;
}

struct FileCtx {
    int fd = -1;
    std::atomic<bool> direct_active{false};
    std::string path;
    uint64_t base_offset = 0;
    uint64_t file_bytes = 0;
    uint64_t encoded = 0;
#if !defined(_WIN32)
    static constexpr uint32_t kMaxWorkers = 32;
    struct Worker {
        std::thread th;
        void * bounce = nullptr;
        size_t bounce_cap = 0;
    };
    void * bounce = nullptr;
    size_t bounce_cap = 0;
    bool direct_verified = false;
    bool pool_started = false;
    bool pool_stop = false;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    uint64_t job_gen = 0;
    uint32_t active_workers = 0;
    uint32_t done_workers = 0;
    // Active batch parameters (valid while workers run).
    const table_desc * cur_t = nullptr;
    const uint32_t * cur_ids = nullptr;
    uint32_t cur_count = 0;
    uint8_t * cur_dst = nullptr;
    std::atomic<uint32_t> cur_next{0};
    std::atomic<int> cur_err{0};
    std::vector<Worker> workers;

    static int pread_direct_one(int fd, uint64_t file_bytes, uint64_t off, uint64_t encoded, uint8_t * out,
                                void *& bounce_ptr, size_t & bounce_bytes) {
        constexpr uint64_t kAlign = 4096;
        const uint64_t lo = off & ~(kAlign - 1);
        uint64_t hi = (off + encoded + kAlign - 1) & ~(kAlign - 1);
        if (hi > file_bytes) hi = (file_bytes + kAlign - 1) & ~(kAlign - 1);
        const size_t span = static_cast<size_t>(hi - lo);
        if (span > bounce_bytes) {
            void * nb = nullptr;
            if (posix_memalign(&nb, kAlign, span) != 0 || !nb) return -2;
            std::free(bounce_ptr);
            bounce_ptr = nb;
            bounce_bytes = span;
        }
        ssize_t got = 0;
        do {
            got = ::pread(fd, bounce_ptr, span, static_cast<off_t>(lo));
        } while (got < 0 && errno == EINTR);
        if (got < 0) return -errno;
        if (static_cast<uint64_t>(got) < off - lo + encoded) return -3;
        std::memcpy(out, static_cast<uint8_t *>(bounce_ptr) + (off - lo), encoded);
        return 0;
    }

    static int pread_buffered_one(int fd, uint64_t off, uint64_t encoded, uint8_t * out) {
        size_t done = 0;
        while (done < encoded) {
            const ssize_t got = ::pread(fd, out + done, encoded - done, static_cast<off_t>(off + done));
            if (got < 0 && errno == EINTR) continue;
            if (got < 0) return -errno;
            if (got == 0) return -3;
            done += static_cast<size_t>(got);
        }
        return 0;
    }

    void ensure_pool() {
        if (pool_started) return;
        pool_started = true;
        workers.resize(kMaxWorkers);
        for (uint32_t w = 0; w < kMaxWorkers; ++w) {
            workers[w].th = std::thread([this, w]() {
                uint64_t seen_gen = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return pool_stop || job_gen != seen_gen; });
                        if (pool_stop) return;
                        seen_gen = job_gen;
                        if (w >= active_workers) continue;
                    }
                    const table_desc & t = *cur_t;
                    const bool use_dir   = direct_active.load(std::memory_order_acquire);
                    const uint32_t kStep = use_dir ? 1u : 16u;
                    for (;;) {
                        const uint32_t i0 = cur_next.fetch_add(kStep, std::memory_order_relaxed);
                        if (i0 >= cur_count) break;
                        if (cur_err.load(std::memory_order_relaxed) != 0) break;
                        const uint32_t i1 = std::min<uint32_t>(cur_count, i0 + kStep);
                        for (uint32_t i = i0; i < i1; ++i) {
                            const uint64_t off = base_offset + static_cast<uint64_t>(cur_ids[i]) * t.encoded;
                            uint8_t * out = cur_dst + static_cast<size_t>(i) * t.encoded;
                            const int rc = use_dir ? pread_direct_one(fd, file_bytes, off, t.encoded, out,
                                                                      workers[w].bounce, workers[w].bounce_cap)
                                                   : pread_buffered_one(fd, off, t.encoded, out);
                            if (rc != 0) {
                                cur_err.store(rc, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (++done_workers == active_workers) cv_done.notify_one();
                    }
                }
            });
        }
    }

    void stop_pool() {
        if (!pool_started) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            pool_stop = true;
        }
        cv_work.notify_all();
        for (auto & w : workers) {
            if (w.th.joinable()) w.th.join();
            if (w.bounce) {
                std::free(w.bounce);
                w.bounce = nullptr;
            }
            w.bounce_cap = 0;
        }
        workers.clear();
        pool_started = false;
    }
#endif
};

int file_read(void * user, const table_desc & t, const uint32_t * ids, uint32_t count, uint8_t * dst,
              size_t dst_bytes, char * err, size_t err_bytes) {
    auto & c = *static_cast<FileCtx *>(user);
    if (count > 0 && !ids) {
        std::snprintf(err, err_bytes, "null row id list");
        return 1;
    }
    if (static_cast<uint64_t>(count) * t.encoded > dst_bytes) {
        std::snprintf(err, err_bytes, "destination too small");
        return 1;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (ids[i] >= t.rows) {
            std::snprintf(err, err_bytes, "row id out of range");
            return 1;
        }
        const uint64_t rel = static_cast<uint64_t>(ids[i]) * t.encoded;
        if (c.base_offset > c.file_bytes || rel > c.file_bytes - c.base_offset ||
            t.encoded > c.file_bytes - c.base_offset - rel) {
            std::snprintf(err, err_bytes, "file shorter than table");
            return 1;
        }
    }
#if !defined(_WIN32)
    // Verify O_DIRECT works on the first read (handles EINVAL/EOPNOTSUPP fallback cleanly on one thread),
    // then fan out batches of >= 4 rows across persistent pread workers to saturate NVMe queue depth.
    uint32_t start_i = 0;
    if (c.direct_active.load(std::memory_order_acquire) && count >= 4 && !c.direct_verified) {
        const uint64_t off0 = c.base_offset + static_cast<uint64_t>(ids[0]) * t.encoded;
        const int rc = FileCtx::pread_direct_one(c.fd, c.file_bytes, off0, t.encoded, dst, c.bounce, c.bounce_cap);
        if (rc == 0) {
            c.direct_verified = true;
            start_i = 1;
        } else if (rc == -EINVAL || rc == -EOPNOTSUPP) {
            c.direct_active.store(false, std::memory_order_release);
            ::close(c.fd);
            c.fd = ::open(c.path.c_str(), O_RDONLY);
            if (c.fd < 0) {
                std::snprintf(err, err_bytes, "cannot reopen table file");
                return 1;
            }
        } else {
            std::snprintf(err, err_bytes, rc == -3 ? "short read" : "read failed");
            return 1;
        }
    }
    const bool dir_now = c.direct_active.load(std::memory_order_acquire);
    const bool pool_eligible = (dir_now && c.direct_verified && (count - start_i) >= 4) ||
                               (!dir_now && (count - start_i) >= 256);
    if (pool_eligible) {
        c.ensure_pool();
        const uint32_t rem = count - start_i;
        const uint32_t nw = std::min<uint32_t>(FileCtx::kMaxWorkers, rem);
        c.cur_t = &t;
        c.cur_ids = ids + start_i;
        c.cur_count = rem;
        c.cur_dst = dst + static_cast<size_t>(start_i) * t.encoded;
        c.cur_next.store(0u, std::memory_order_relaxed);
        c.cur_err.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(c.mu);
            c.active_workers = nw;
            c.done_workers = 0;
            ++c.job_gen;
        }
        c.cv_work.notify_all();
        {
            std::unique_lock<std::mutex> lk(c.mu);
            c.cv_done.wait(lk, [&]() { return c.done_workers == c.active_workers; });
        }
        const int rc = c.cur_err.load(std::memory_order_relaxed);
        if (rc != 0) {
            std::snprintf(err, err_bytes, rc == -3 ? "short read" : (rc == -2 ? "cannot allocate aligned read buffer" : "read failed"));
            return 1;
        }
        return 0;
    }
#endif
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t rel = static_cast<uint64_t>(ids[i]) * t.encoded;
        const uint64_t off = c.base_offset + rel;
        uint8_t * out = dst + static_cast<size_t>(i) * t.encoded;
#if defined(_WIN32)
        FILE * f = std::fopen(c.path.c_str(), "rb");
        if (!f) {
            std::snprintf(err, err_bytes, "cannot reopen table file");
            return 1;
        }
        const bool ok = _fseeki64(f, static_cast<long long>(off), SEEK_SET) == 0 &&
                        std::fread(out, 1, t.encoded, f) == t.encoded;
        std::fclose(f);
        if (!ok) {
            std::snprintf(err, err_bytes, "short read");
            return 1;
        }
#else
        if (c.direct_active.load(std::memory_order_acquire)) {
            const int rc = FileCtx::pread_direct_one(c.fd, c.file_bytes, off, t.encoded, out, c.bounce, c.bounce_cap);
            if (rc == 0) {
                c.direct_verified = true;
                continue;
            }
            if (rc == -EINVAL || rc == -EOPNOTSUPP) {
                c.direct_active.store(false, std::memory_order_release);
                ::close(c.fd);
                c.fd = ::open(c.path.c_str(), O_RDONLY);
                if (c.fd < 0) {
                    std::snprintf(err, err_bytes, "cannot reopen table file");
                    return 1;
                }
            } else {
                std::snprintf(err, err_bytes, rc == -3 ? "short read" : (rc == -2 ? "cannot allocate aligned read buffer" : "read failed"));
                return 1;
            }
        }
        size_t done = 0;
        while (done < t.encoded) {
            ssize_t got = ::pread(c.fd, out + done, t.encoded - done, static_cast<off_t>(off + done));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) {
                std::snprintf(err, err_bytes, "short read");
                return 1;
            }
            done += static_cast<size_t>(got);
        }
#endif
    }
    return 0;
}

int file_is_direct(void * user) {
    return static_cast<FileCtx *>(user)->direct_active.load(std::memory_order_acquire) ? 1 : 0;
}

void file_destroy(void * user) {
    auto * c = static_cast<FileCtx *>(user);
#if !defined(_WIN32)
    c->stop_pool();
    if (c->bounce) std::free(c->bounce);
    if (c->fd >= 0) ::close(c->fd);
#endif
    delete c;
}

}  // namespace

uint64_t row_bytes(row_type type, uint32_t values) {
    if (values == 0) return 0;
    const uint32_t per = block_values(type);
    if (per == 0 || values % per != 0) return 0;
    return static_cast<uint64_t>(values / per) * block_bytes(type);
}

void encode_row(row_type type, uint32_t values, const float * src, float scale, uint8_t * dst) {
    if (!src || !dst) fail("null encode buffer");
    if (row_bytes(type, values) == 0) fail("invalid row geometry");
    encode_block(type, values, src, scale, dst);
}

void decode_row(row_type type, uint32_t values, const uint8_t * src, float scale, float * dst) {
    if (!src || !dst) fail("null decode buffer");
    if (row_bytes(type, values) == 0) fail("invalid row geometry");
    decode_block(type, values, src, scale, dst);
}

source_v1 memory_source(const uint8_t * bytes, uint64_t total_bytes) {
    auto * ctx = new MemoryCtx{bytes, total_bytes};
    source_v1 s{};
    s.struct_size = sizeof s;
    s.context = ctx;
    s.read = memory_read;
    s.destroy = [](void * user) { delete static_cast<MemoryCtx *>(user); };
    return s;
}

source_v1 file_source_at(const char * path, uint64_t base_offset, table_desc table, bool direct,
                         std::string * error) {
    if (error) error->clear();
    if (!path || !*path) {
        if (error) *error = "empty file path";
        return {};
    }
    try {
        validate_table(table);
    } catch (const std::exception & e) {
        if (error) *error = e.what();
        return {};
    }
    const uint64_t need_bytes = table.rows * table.encoded;
#if defined(_WIN32)
    FILE * f = std::fopen(path, "rb");
    if (!f) {
        if (error) *error = std::string("cannot open ") + path;
        return {};
    }
    _fseeki64(f, 0, SEEK_END);
    const long long size = _ftelli64(f);
    std::fclose(f);
    if (size < 0 || base_offset > static_cast<uint64_t>(size) ||
        static_cast<uint64_t>(size) - base_offset < need_bytes) {
        if (error) *error = "file shorter than table";
        return {};
    }
    auto * ctx = new FileCtx{};
    ctx->direct_active.store(false, std::memory_order_relaxed);
    ctx->path = path;
    ctx->base_offset = base_offset;
    ctx->file_bytes = static_cast<uint64_t>(size);
    ctx->encoded = table.encoded;
    source_v1 s{};
    s.struct_size = sizeof s;
    s.context = ctx;
    s.read = file_read;
    s.is_direct = file_is_direct;
    s.destroy = file_destroy;
    return s;
#else
    int flags = O_RDONLY;
#ifdef O_DIRECT
    if (direct) flags |= O_DIRECT;
#endif
    int fd = ::open(path, flags);
    bool direct_active = false;
#ifdef O_DIRECT
    if (fd >= 0 && direct) direct_active = true;
    if (fd < 0 && direct) fd = ::open(path, O_RDONLY);
#endif
    if (fd < 0) {
        if (error) *error = std::string("cannot open ") + path;
        return {};
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        if (error) *error = "table path is not a regular file";
        return {};
    }
    if (st.st_size < 0 || base_offset > static_cast<uint64_t>(st.st_size) ||
        static_cast<uint64_t>(st.st_size) - base_offset < need_bytes) {
        ::close(fd);
        if (error) *error = "file shorter than table";
        return {};
    }
    auto * ctx = new FileCtx{};
    ctx->fd = fd;
    ctx->direct_active.store(direct_active, std::memory_order_release);
    ctx->path = path;
    ctx->base_offset = base_offset;
    ctx->file_bytes = static_cast<uint64_t>(st.st_size);
    ctx->encoded = table.encoded;
    source_v1 s{};
    s.struct_size = sizeof s;
    s.context = ctx;
    s.read = file_read;
    s.is_direct = file_is_direct;
    s.destroy = file_destroy;
    return s;
#endif
}

source_v1 file_source(const char * path, table_desc table, bool direct, std::string * error) {
    return file_source_at(path, 0, table, direct, error);
}

struct ShardedFileCtx {
    struct Shard {
        source_v1 src{};
        table_desc sub_table{};
        uint64_t row_begin = 0;
        uint64_t row_end   = 0;
    };
    std::vector<Shard> shards;
};

int sharded_file_read(void * user, const table_desc & t, const uint32_t * ids, uint32_t count, uint8_t * dst,
                      size_t dst_bytes, char * err, size_t err_bytes) {
    auto & c = *static_cast<ShardedFileCtx *>(user);
    if (static_cast<uint64_t>(count) * t.encoded > dst_bytes) {
        std::snprintf(err, err_bytes, "destination buffer too small");
        return 1;
    }
    if (count == 1u) {
        const uint64_t row = ids[0];
        if (row >= t.rows) {
            std::snprintf(err, err_bytes, "row id out of range");
            return 1;
        }
        auto it = std::upper_bound(
            c.shards.begin(), c.shards.end(), row,
            [](uint64_t r, const ShardedFileCtx::Shard & sh) { return r < sh.row_end; });
        if (it == c.shards.end() || row < it->row_begin || row >= it->row_end) {
            std::snprintf(err, err_bytes, "row id missing from shard map");
            return 1;
        }
        const uint32_t local_row = static_cast<uint32_t>(row - it->row_begin);
        return it->src.read(it->src.context, it->sub_table, &local_row, 1u, dst, t.encoded, err, err_bytes);
    }
    const size_t nsh = c.shards.size();
    std::vector<std::vector<uint32_t>> sh_rows(nsh);
    std::vector<std::vector<uint32_t>> sh_pos(nsh);
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t row = ids[i];
        if (row >= t.rows) {
            std::snprintf(err, err_bytes, "row id out of range");
            return 1;
        }
        auto it = std::upper_bound(
            c.shards.begin(), c.shards.end(), row,
            [](uint64_t r, const ShardedFileCtx::Shard & sh) { return r < sh.row_end; });
        if (it == c.shards.end() || row < it->row_begin || row >= it->row_end) {
            std::snprintf(err, err_bytes, "row id missing from shard map");
            return 1;
        }
        const size_t si = static_cast<size_t>(it - c.shards.begin());
        sh_rows[si].push_back(static_cast<uint32_t>(row - it->row_begin));
        sh_pos[si].push_back(i);
    }
    std::vector<uint8_t> tmp;
    for (size_t si = 0; si < nsh; ++si) {
        const auto & rows = sh_rows[si];
        if (rows.empty()) continue;
        const size_t need = rows.size() * t.encoded;
        if (tmp.size() < need) tmp.resize(need);
        const int rc = c.shards[si].src.read(
            c.shards[si].src.context, c.shards[si].sub_table, rows.data(),
            static_cast<uint32_t>(rows.size()), tmp.data(), need, err, err_bytes);
        if (rc != 0) return rc;
        const auto & pos = sh_pos[si];
        for (size_t k = 0; k < pos.size(); ++k) {
            std::memcpy(dst + static_cast<size_t>(pos[k]) * t.encoded,
                        tmp.data() + k * t.encoded, t.encoded);
        }
    }
    return 0;
}

int sharded_file_is_direct(void * user) {
    const auto & c = *static_cast<const ShardedFileCtx *>(user);
    if (c.shards.empty()) return 0;
    for (const auto & sh : c.shards) {
        if (!sh.src.is_direct || !sh.src.is_direct(sh.src.context)) return 0;
    }
    return 1;
}

void sharded_file_destroy(void * user) {
    auto * c = static_cast<ShardedFileCtx *>(user);
    for (auto & sh : c->shards) {
        if (sh.src.destroy && sh.src.context) sh.src.destroy(sh.src.context);
    }
    delete c;
}

source_v1 sharded_file_source(const std::vector<std::string> & paths, table_desc table, bool direct,
                              std::string * error) {
    if (error) error->clear();
    if (paths.empty()) {
        if (error) *error = "empty shard list";
        return {};
    }
    try {
        validate_table(table);
    } catch (const std::exception & e) {
        if (error) *error = e.what();
        return {};
    }
    auto ctx = std::make_unique<ShardedFileCtx>();
    uint64_t cursor = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        const std::string & p = paths[i];
        if (p.empty()) {
            if (error) *error = "empty shard path at index " + std::to_string(i);
            return {};
        }
        uint64_t sz = 0;
#if defined(_WIN32)
        FILE * f = std::fopen(p.c_str(), "rb");
        if (!f) {
            if (error) *error = "missing shard: " + p;
            return {};
        }
        _fseeki64(f, 0, SEEK_END);
        const long long s = _ftelli64(f);
        std::fclose(f);
        if (s <= 0) {
            if (error) *error = "empty or unreadable shard: " + p;
            return {};
        }
        sz = static_cast<uint64_t>(s);
#else
        struct stat st {};
        if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
            if (error) *error = "missing or non-regular shard: " + p;
            return {};
        }
        if (st.st_size <= 0) {
            if (error) *error = "empty shard: " + p;
            return {};
        }
        sz = static_cast<uint64_t>(st.st_size);
#endif
        if ((sz % table.encoded) != 0) {
            if (error) *error = "shard size not a multiple of row_bytes: " + p;
            return {};
        }
        const uint64_t shard_rows = sz / table.encoded;
        if (shard_rows == 0) {
            if (error) *error = "shard has zero rows: " + p;
            return {};
        }
        table_desc sub = table;
        sub.rows = shard_rows;
        std::string ferr;
        source_v1 sub_src = file_source(p.c_str(), sub, direct, &ferr);
        if (!sub_src.read) {
            for (auto & sh : ctx->shards) {
                if (sh.src.destroy && sh.src.context) sh.src.destroy(sh.src.context);
            }
            if (error) *error = ferr;
            return {};
        }
        ShardedFileCtx::Shard sh{};
        sh.src = sub_src;
        sh.sub_table = sub;
        sh.row_begin = cursor;
        sh.row_end = cursor + shard_rows;
        cursor += shard_rows;
        ctx->shards.push_back(sh);
    }
    if (cursor < table.rows) {
        for (auto & sh : ctx->shards) {
            if (sh.src.destroy && sh.src.context) sh.src.destroy(sh.src.context);
        }
        if (error) *error = "sharded table shorter than expected rows";
        return {};
    }
    source_v1 s{};
    s.struct_size = sizeof s;
    s.context = ctx.release();
    s.read = sharded_file_read;
    s.is_direct = sharded_file_is_direct;
    s.destroy = sharded_file_destroy;
    return s;
}

struct Reader::impl {
    table_desc table{};
    source_v1 source{};
    uint64_t budget = 0;
    uint64_t cap = 0;
    uint64_t stamp = 1;

    std::vector<uint8_t> slab;
    std::vector<uint32_t> slot_row;
    std::vector<uint64_t> slot_stamp;
    std::vector<uint32_t> slot_pins;
    std::vector<uint8_t> slot_valid;
    std::unordered_map<uint32_t, uint32_t> row_slot;

    struct Bypass {
        uint32_t row = 0;
        uint32_t pins = 0;
        std::vector<uint8_t> bytes;
    };
    uint32_t next_slot = 0;
    std::unordered_map<uint32_t, Bypass> bypass;

    counters cnt{};
    uint64_t calls = 0;

    ~impl() {
        if (source.destroy && source.context) source.destroy(source.context);
    }

    void read_rows(const uint32_t * ids, uint32_t n, uint8_t * dst) {
        if (n == 0) return;
        char err[256] = {};
        ++calls;
        if (n >= 16u) {
            std::unordered_map<uint32_t, uint32_t> seen;
            seen.reserve(n);
            std::vector<uint32_t> uniq_ids;
            uniq_ids.reserve(n);
            std::vector<uint32_t> map_idx(n);
            for (uint32_t i = 0; i < n; ++i) {
                auto ins = seen.emplace(ids[i], static_cast<uint32_t>(uniq_ids.size()));
                if (ins.second) uniq_ids.push_back(ids[i]);
                map_idx[i] = ins.first->second;
            }
            if (uniq_ids.size() < n) {
                std::vector<uint8_t> tmp(uniq_ids.size() * table.encoded);
                const int rc = source.read(source.context, table, uniq_ids.data(),
                                           static_cast<uint32_t>(uniq_ids.size()), tmp.data(),
                                           tmp.size(), err, sizeof err);
                if (rc != 0) {
                    throw std::runtime_error(std::string("side table source: ") + (err[0] ? err : "read failed"));
                }
                for (uint32_t i = 0; i < n; ++i) {
                    std::memcpy(dst + static_cast<size_t>(i) * table.encoded,
                                tmp.data() + static_cast<size_t>(map_idx[i]) * table.encoded,
                                table.encoded);
                }
                cnt.rows_read += uniq_ids.size();
                cnt.bytes_read += static_cast<uint64_t>(uniq_ids.size()) * table.encoded;
                return;
            }
        }
        const int rc = source.read(source.context, table, ids, n, dst,
                                   static_cast<size_t>(n) * table.encoded, err, sizeof err);
        if (rc != 0) {
            throw std::runtime_error(std::string("side table source: ") + (err[0] ? err : "read failed"));
        }
        cnt.rows_read += n;
        cnt.bytes_read += static_cast<uint64_t>(n) * table.encoded;
    }

    // Finds a free or unpinned slot, evicting the least recently used unpinned one.
    int64_t take_slot() {
        for (uint64_t s = 0; s < cap; ++s) {
            if (!slot_valid[s]) return static_cast<int64_t>(s);
        }
        int64_t victim = -1;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (uint64_t s = 0; s < cap; ++s) {
            if (slot_pins[s] == 0 && slot_stamp[s] < oldest) {
                oldest = slot_stamp[s];
                victim = static_cast<int64_t>(s);
            }
        }
        if (victim >= 0) {
            row_slot.erase(slot_row[static_cast<uint64_t>(victim)]);
            slot_valid[static_cast<uint64_t>(victim)] = 0;
            ++cnt.evictions;
        }
        return victim;
    }

    void touch(uint64_t s) {
        slot_stamp[s] = stamp++;
    }

    // Stores raw row bytes; returns slot id or -1 when no evictable slot exists.
    int64_t store(uint32_t row, const uint8_t * raw) {
        if (cap == 0) return -1;
        const int64_t s = take_slot();
        if (s < 0) return -1;
        const uint64_t u = static_cast<uint64_t>(s);
        std::memcpy(slab.data() + u * table.encoded, raw, table.encoded);
        slot_row[u] = row;
        slot_stamp[u] = stamp++;
        slot_pins[u] = 0;
        slot_valid[u] = 1;
        row_slot[row] = static_cast<uint32_t>(u);
        return s;
    }

    uint32_t add_bypass(uint32_t row, const uint8_t * raw) {
        const uint32_t id = next_slot++;
        Bypass b;
        b.row = row;
        b.pins = 1;
        b.bytes.assign(raw, raw + table.encoded);
        bypass.emplace(id, std::move(b));
        return id;
    }

    const uint8_t * data_of(uint32_t row, uint32_t slot) const {
        if (slot < cap) {
            if (slot >= slot_valid.size() || !slot_valid[slot] || slot_row[slot] != row) {
                throw std::runtime_error("side table: stale or invalid slot");
            }
            return slab.data() + static_cast<uint64_t>(slot) * table.encoded;
        }
        const auto it = bypass.find(slot);
        if (it == bypass.end() || it->second.row != row) {
            throw std::runtime_error("side table: unknown pinned slot");
        }
        return it->second.bytes.data();
    }
};

Reader::Reader(table_desc table, source_v1 source, uint64_t cache_bytes) : p_(new impl) {
    // Adopt source first so ~impl() releases source.context if validation throws.
    p_->source = source;
    if (table.struct_size != 0 && table.struct_size != sizeof(table_desc)) fail("descriptor size mismatch");
    validate_table(table);
    if (!source.read) fail("source has no read callback");
    if (source.struct_size != 0 && source.struct_size < sizeof(source_v1)) fail("source descriptor too small");
    if (p_->source.struct_size == 0) p_->source.struct_size = sizeof(source_v1);
    p_->table = table;
    p_->budget = cache_bytes;
    uint64_t slots = table.encoded ? cache_bytes / table.encoded : 0;
    if (slots > table.rows) slots = table.rows;
    p_->cap = slots;
    p_->next_slot = static_cast<uint32_t>(std::min<uint64_t>(slots, 0xfffffffeull));
    if (slots > 0) {
        const uint64_t bytes = slots * table.encoded;
        p_->slab.assign(static_cast<size_t>(bytes), 0);
        p_->slot_row.assign(static_cast<size_t>(slots), 0);
        p_->slot_stamp.assign(static_cast<size_t>(slots), 0);
        p_->slot_pins.assign(static_cast<size_t>(slots), 0);
        p_->slot_valid.assign(static_cast<size_t>(slots), 0);
    }
}

Reader::~Reader() = default;

const table_desc & Reader::table() const { return p_->table; }

bool Reader::direct_io() const {
    return p_->source.is_direct && p_->source.is_direct(p_->source.context) != 0;
}

uint64_t Reader::budget_bytes() const { return p_->budget; }
uint64_t Reader::capacity() const { return p_->cap; }
uint64_t Reader::resident_bytes() const {
    uint64_t n = 0;
    for (uint8_t v : p_->slot_valid) n += v ? 1 : 0;
    return n * p_->table.encoded;
}
Reader::counters Reader::stats() const { return p_->cnt; }
uint64_t Reader::source_calls() const { return p_->calls; }

std::string Reader::check() const {
    if (p_->cap * p_->table.encoded > p_->budget) return "capacity exceeds budget";
    if (p_->slab.size() != p_->cap * p_->table.encoded) return "slab size mismatch";
    uint64_t valid = 0;
    for (uint64_t s = 0; s < p_->cap; ++s) {
        if (p_->slot_valid[s]) {
            ++valid;
            if (p_->slot_row[s] >= p_->table.rows) return "slot row out of range";
            const auto it = p_->row_slot.find(p_->slot_row[s]);
            if (it == p_->row_slot.end() || it->second != s) return "slot index disagrees with map";
        }
    }
    if (valid != p_->row_slot.size()) return "map size disagrees with slots";
    for (const auto & [id, b] : p_->bypass) {
        if (id < p_->cap) return "bypass slot id collides with cache";
        if (b.pins == 0) return "bypass entry with no pin";
        if (b.bytes.size() != p_->table.encoded) return "bypass row size mismatch";
    }
    if (resident_bytes() > p_->budget) return "resident bytes exceed budget";
    return {};
}

void Reader::clear_cache() {
    for (uint32_t pins : p_->slot_pins) {
        if (pins != 0) throw std::runtime_error("side table: cannot clear pinned rows");
    }
    std::fill(p_->slot_valid.begin(), p_->slot_valid.end(), 0);
    p_->row_slot.clear();
}

void Reader::gather(const uint32_t * row_ids, size_t n, float * dst, bool prefetch) {
    if (n == 0) return;
    if (!row_ids || !dst) fail("null gather buffer");
    for (size_t i = 0; i < n; ++i) {
        if (row_ids[i] >= p_->table.rows) fail("row id out of range");
    }
    p_->cnt.lookups += n;
    if (!prefetch) {
        std::vector<uint8_t> tmp(p_->table.encoded);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t row = row_ids[i];
            const uint8_t * raw = nullptr;
            const auto it = p_->row_slot.find(row);
            if (it != p_->row_slot.end()) {
                ++p_->cnt.hits;
                p_->touch(it->second);
                raw = p_->slab.data() + static_cast<uint64_t>(it->second) * p_->table.encoded;
            } else {
                p_->read_rows(&row, 1, tmp.data());
                const int64_t slot = p_->store(row, tmp.data());
                if (slot < 0) ++p_->cnt.bypass;
                raw = tmp.data();
            }
            decode_row(static_cast<row_type>(p_->table.type), p_->table.values, raw, p_->table.scale,
                       dst + i * p_->table.values);
        }
        return;
    }
    // Collect misses and read all of them in one source call.
    std::vector<size_t> miss_positions;
    std::vector<uint32_t> miss_rows;
    for (size_t i = 0; i < n; ++i) {
        const auto it = p_->row_slot.find(row_ids[i]);
        if (it != p_->row_slot.end()) {
            ++p_->cnt.hits;
            p_->touch(it->second);
            decode_row(static_cast<row_type>(p_->table.type), p_->table.values,
                       p_->slab.data() + static_cast<uint64_t>(it->second) * p_->table.encoded, p_->table.scale,
                       dst + i * p_->table.values);
        } else {
            miss_positions.push_back(i);
            miss_rows.push_back(row_ids[i]);
        }
    }
    if (miss_rows.empty()) return;
    std::vector<uint8_t> batch(miss_rows.size() * static_cast<size_t>(p_->table.encoded));
    p_->read_rows(miss_rows.data(), static_cast<uint32_t>(miss_rows.size()), batch.data());
    for (size_t k = 0; k < miss_rows.size(); ++k) {
        const uint32_t row = miss_rows[k];
        const size_t pos = miss_positions[k];
        const uint8_t * raw = batch.data() + k * static_cast<size_t>(p_->table.encoded);
        // A duplicate id in the same batch may already have been stored.
        const auto existing = p_->row_slot.find(row);
        if (existing != p_->row_slot.end()) {
            p_->touch(existing->second);
            decode_row(static_cast<row_type>(p_->table.type), p_->table.values,
                       p_->slab.data() + static_cast<uint64_t>(existing->second) * p_->table.encoded,
                       p_->table.scale, dst + pos * p_->table.values);
            continue;
        }
        const int64_t slot = p_->store(row, raw);
        if (slot < 0) ++p_->cnt.bypass;
        decode_row(static_cast<row_type>(p_->table.type), p_->table.values, raw, p_->table.scale,
                   dst + pos * p_->table.values);
    }
}

void Reader::prefetch(const uint32_t * row_ids, size_t n) {
    if (n == 0) return;
    if (!row_ids) fail("null prefetch list");
    for (size_t i = 0; i < n; ++i) {
        if (row_ids[i] >= p_->table.rows) fail("row id out of range");
    }
    p_->cnt.lookups += n;
    std::vector<uint32_t> miss_rows;
    for (size_t i = 0; i < n; ++i) {
        const auto it = p_->row_slot.find(row_ids[i]);
        if (it != p_->row_slot.end()) {
            ++p_->cnt.hits;
            p_->touch(it->second);
        } else {
            miss_rows.push_back(row_ids[i]);
        }
    }
    if (miss_rows.empty()) return;
    // Only rows with room in the cache are fetched; pinned rows are never evicted.
    uint64_t free_slots = 0;
    for (uint64_t s = 0; s < p_->cap; ++s) free_slots += (!p_->slot_valid[s] || p_->slot_pins[s] == 0) ? 1 : 0;
    if (free_slots == 0) return;
    std::vector<uint8_t> batch(miss_rows.size() * static_cast<size_t>(p_->table.encoded));
    p_->read_rows(miss_rows.data(), static_cast<uint32_t>(miss_rows.size()), batch.data());
    for (size_t k = 0; k < miss_rows.size(); ++k) {
        if (free_slots == 0) break;
        const uint32_t row = miss_rows[k];
        const auto existing = p_->row_slot.find(row);
        if (existing != p_->row_slot.end()) {
            ++p_->cnt.hits;
            p_->touch(existing->second);
            continue;
        }
        if (p_->store(row, batch.data() + k * static_cast<size_t>(p_->table.encoded)) < 0) {
            ++p_->cnt.bypass;
        } else {
            --free_slots;
        }
    }
}

void Reader::read_raw(const uint32_t * row_ids, size_t n, uint8_t * dst, bool batch) {
    if (n == 0) return;
    if (!row_ids || !dst) fail("null read_raw buffer");
    for (size_t i = 0; i < n; ++i) {
        if (row_ids[i] >= p_->table.rows) fail("row id out of range");
    }
    const size_t enc = static_cast<size_t>(p_->table.encoded);
    p_->cnt.lookups += n;

    if (!batch) {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t row = row_ids[i];
            uint8_t * out = dst + i * enc;
            const auto it = p_->row_slot.find(row);
            if (it != p_->row_slot.end()) {
                ++p_->cnt.hits;
                p_->touch(it->second);
                std::memcpy(out, p_->slab.data() + static_cast<uint64_t>(it->second) * enc, enc);
            } else {
                p_->read_rows(&row, 1, out);
                if (p_->store(row, out) < 0) ++p_->cnt.bypass;
            }
        }
        return;
    }

    // Fast zero-alloc path when LRU cache is disabled and buffered page-cache reads are active:
    // skips 16K-node unordered_map dedup + temp copy overhead on large Engram prefill batches.
    if (p_->cap == 0 && !direct_io() && n >= 16u) {
        p_->read_rows(row_ids, static_cast<uint32_t>(n), dst);
        p_->cnt.bypass += n;
        return;
    }

    // Deduplicate misses within the batch so repeated pad/ngram rows only issue one source read.
    std::vector<uint32_t> uniq_rows;
    std::vector<std::pair<size_t, size_t>> fill_map;  // (dst_idx, uniq_idx)
    std::unordered_map<uint32_t, size_t> seen;
    uniq_rows.reserve(n);
    fill_map.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t row = row_ids[i];
        const auto it = p_->row_slot.find(row);
        if (it != p_->row_slot.end()) {
            ++p_->cnt.hits;
            p_->touch(it->second);
            std::memcpy(dst + i * enc, p_->slab.data() + static_cast<uint64_t>(it->second) * enc, enc);
            continue;
        }
        auto ins = seen.emplace(row, uniq_rows.size());
        if (ins.second) uniq_rows.push_back(row);
        fill_map.emplace_back(i, ins.first->second);
    }
    if (uniq_rows.empty()) return;

    if (uniq_rows.size() == n && p_->cap == 0) {
        // Fast zero-copy path: every row is a unique miss and cache is disabled -> read straight into dst.
        p_->read_rows(uniq_rows.data(), static_cast<uint32_t>(uniq_rows.size()), dst);
        p_->cnt.bypass += uniq_rows.size();
        return;
    }

    std::vector<uint8_t> tmp(uniq_rows.size() * enc);
    p_->read_rows(uniq_rows.data(), static_cast<uint32_t>(uniq_rows.size()), tmp.data());
    for (size_t u = 0; u < uniq_rows.size(); ++u) {
        if (p_->store(uniq_rows[u], tmp.data() + u * enc) < 0) ++p_->cnt.bypass;
    }
    for (const auto & [dst_idx, u_idx] : fill_map) {
        std::memcpy(dst + dst_idx * enc, tmp.data() + u_idx * enc, enc);
    }
}

void Reader::pin(const uint32_t * row_ids, size_t n, uint32_t * slots, bool batch) {
    if (n == 0) return;
    if (!row_ids || !slots) fail("null pin buffer");
    for (size_t i = 0; i < n; ++i) {
        if (row_ids[i] >= p_->table.rows) fail("row id out of range");
    }
    p_->cnt.lookups += n;
    if (!batch) {
        std::vector<uint8_t> tmp(p_->table.encoded);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t row = row_ids[i];
            const auto it = p_->row_slot.find(row);
            if (it != p_->row_slot.end()) {
                ++p_->cnt.hits;
                p_->touch(it->second);
                ++p_->slot_pins[it->second];
                slots[i] = it->second;
                continue;
            }
            p_->read_rows(&row, 1, tmp.data());
            const int64_t slot = p_->store(row, tmp.data());
            if (slot < 0) {
                slots[i] = p_->add_bypass(row, tmp.data());
                ++p_->cnt.bypass;
            } else {
                ++p_->slot_pins[static_cast<uint64_t>(slot)];
                slots[i] = static_cast<uint32_t>(slot);
            }
        }
        return;
    }
    std::vector<size_t> miss_positions;
    std::vector<uint32_t> miss_rows;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t row = row_ids[i];
        const auto it = p_->row_slot.find(row);
        if (it != p_->row_slot.end()) {
            ++p_->cnt.hits;
            p_->touch(it->second);
            ++p_->slot_pins[it->second];
            slots[i] = it->second;
        } else {
            miss_positions.push_back(i);
            miss_rows.push_back(row);
        }
    }
    if (miss_rows.empty()) return;
    std::vector<uint8_t> data(miss_rows.size() * static_cast<size_t>(p_->table.encoded));
    p_->read_rows(miss_rows.data(), static_cast<uint32_t>(miss_rows.size()), data.data());
    for (size_t k = 0; k < miss_rows.size(); ++k) {
        const uint32_t row = miss_rows[k];
        const size_t pos = miss_positions[k];
        const uint8_t * raw = data.data() + k * static_cast<size_t>(p_->table.encoded);
        const auto existing = p_->row_slot.find(row);
        if (existing != p_->row_slot.end()) {
            ++p_->cnt.hits;
            p_->touch(existing->second);
            ++p_->slot_pins[existing->second];
            slots[pos] = existing->second;
            continue;
        }
        const int64_t slot = p_->store(row, raw);
        if (slot < 0) {
            slots[pos] = p_->add_bypass(row, raw);
            ++p_->cnt.bypass;
        } else {
            ++p_->slot_pins[static_cast<uint64_t>(slot)];
            slots[pos] = static_cast<uint32_t>(slot);
        }
    }
}

void Reader::unpin(const uint32_t * slots, size_t n) {
    if (n == 0) return;
    if (!slots) fail("null unpin list");
    for (size_t i = 0; i < n; ++i) {
        const uint32_t slot = slots[i];
        if (slot < p_->cap) {
            if (!p_->slot_valid[slot] || p_->slot_pins[slot] == 0) fail("unpin of an invalid or free slot");
            --p_->slot_pins[slot];
        } else {
            const auto it = p_->bypass.find(slot);
            if (it == p_->bypass.end() || it->second.pins == 0) fail("unpin of an unknown slot");
            if (--it->second.pins == 0) p_->bypass.erase(it);
        }
    }
}

const uint8_t * Reader::row_data(uint32_t row, uint32_t slot) const {
    if (row >= p_->table.rows) fail("row id out of range");
    return p_->data_of(row, slot);
}

std::unique_ptr<Reader> open_file_at(const char * path, uint64_t base_offset, table_desc table,
                                     uint64_t cache_bytes, bool direct, std::string * error) {
    std::string err;
    source_v1 src = file_source_at(path, base_offset, table, direct, &err);
    if (!src.read) {
        if (error) *error = err;
        return nullptr;
    }
    try {
        auto reader = std::make_unique<Reader>(table, src, cache_bytes);
        if (error) error->clear();
        return reader;
    } catch (const std::exception & e) {
        if (error) *error = e.what();
        return nullptr;
    }
}

std::unique_ptr<Reader> open_file(const char * path, table_desc table, uint64_t cache_bytes, bool direct,
                                  std::string * error) {
    return open_file_at(path, 0, table, cache_bytes, direct, error);
}

std::unique_ptr<Reader> open_sharded_files(const std::vector<std::string> & paths, table_desc table,
                                           uint64_t cache_bytes, bool direct, std::string * error) {
    std::string err;
    source_v1 src = sharded_file_source(paths, table, direct, &err);
    if (!src.read) {
        if (error) *error = err;
        return nullptr;
    }
    try {
        auto reader = std::make_unique<Reader>(table, src, cache_bytes);
        if (error) error->clear();
        return reader;
    } catch (const std::exception & e) {
        if (error) *error = e.what();
        return nullptr;
    }
}

}  // namespace maya::side
