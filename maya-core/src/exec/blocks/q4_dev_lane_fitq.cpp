// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
//
// q4_dev_lane_fitq.cpp - FITQ routed experts on the host, in the arithmetic of the GPU's fast path
// (q4_dev_lane_fitq.h). The integer products come from the CPU lane's strip kernels (cpu/q4_cpu_kernels.h
// fitq_strip_fn: every ISA level gives the same int32 sums); the float steps around them are written here in the
// order the device kernels use, with one rounding per operation.

#include "q4_dev_lane_fitq.h"

#include "cpu/q4_cpu.h"
#include "q4_exact.h"
#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_numa.h"
#include "q4_os.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
#    include <intrin.h>
#endif

namespace {

std::string num(int64_t v) {
    return std::to_string((long long) v);
}

bool pow2(int32_t v) {
    return v > 0 && (v & (v - 1)) == 0;
}

// 1 / sqrt(block) for a power of two, as gpu/q4k_fitq_canon.h's q4k_fitq_inv_sqrt_pow2 builds it: 1 (even log2) or
// 1/sqrt(2) = 0x3f3504f3 (odd log2) with the exponent lowered, so no library sqrt decides a bit.
float inv_sqrt_pow2(int32_t block) {
    int32_t p = 0;
    for (int32_t b = block; b > 1; b >>= 1) {
        ++p;
    }
    const uint32_t base = (p & 1) ? 0x3f3504f3u : 0x3f800000u;
    const uint32_t bits = base - ((uint32_t) (p >> 1) << 23);
    float          out  = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// The Walsh-Hadamard butterflies over consecutive blocks of `block` values, strides 1, 2, 4, ... in that order (the
// order of every device path: each value is the same tree of additions and subtractions whatever runs them).
void fwht_blocks_scalar(float * s, int32_t n, int32_t block) {
    for (int32_t b0 = 0; b0 + block <= n; b0 += block) {
        float * const v = s + b0;
        for (int32_t h = 1; h < block; h <<= 1) {
            for (int32_t i0 = 0; i0 < block; i0 += 2 * h) {
                float * const lo = v + i0;
                float * const hi = v + i0 + h;
                for (int32_t j = 0; j < h; ++j) {
                    const float u = lo[j];
                    const float w = hi[j];
                    lo[j]         = u + w;
                    hi[j]         = u - w;
                }
            }
        }
    }
}

void fwht_blocks(const q4::cpu::lane & ln, float * s, int32_t n, int32_t block) {
    if (ln.k.fitq_fwht != nullptr) {
        ln.k.fitq_fwht(s, n, block);
    } else {
        fwht_blocks_scalar(s, n, block);
    }
}

bool sign_bit(const uint32_t * signs, int64_t i) {
    return ((signs[i >> 5] >> (i & 31)) & 1u) != 0;
}

int32_t clamp_i8(float v) {
    int32_t q = (int32_t) std::rint(v);
    if (q < -127) {
        q = -127;
    } else if (q > 127) {
        q = 127;
    }
    return q;
}

// step 1 of the header: s is K floats of scratch
void quant_row(const q4::cpu::lane & ln, const q4_fitq_slice_desc & d, const float * x, int32_t K, float * s,
               int8_t * q, float & scale, int32_t & xsum) {
    const int32_t rot = d.rot_in > 1 ? d.rot_in : 1;
    for (int32_t i = 0; i < K; ++i) {
        float v = x[d.in_perm != nullptr ? d.in_perm[i] : i];
        if (rot > 1 && d.in_signs != nullptr && sign_bit(d.in_signs, i)) {
            v = -v;
        }
        s[i] = v;
    }
    if (rot > 1) {
        fwht_blocks(ln, s, K, rot);
        const float inv_sqrt = inv_sqrt_pow2(rot);
        for (int32_t i = 0; i < K; ++i) {
            s[i] = s[i] * inv_sqrt;
        }
    }
    float amax = 0.0f;
    for (int32_t i = 0; i < K; ++i) {
        const float a = std::fabs(s[i]);
        if (a > amax) {
            amax = a;
        }
    }
    scale             = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int32_t sum = 0;
    if (ln.k.fitq_quant_a8 != nullptr) {
        ln.k.fitq_quant_a8(s, K, inv_s, q, &sum);
    } else {
        for (int32_t i = 0; i < K; ++i) {
            const int32_t qi = clamp_i8(s[i] * inv_s);
            q[i]             = (int8_t) qi;
            sum += qi;
        }
    }
    xsum = sum;
}

int32_t block_rows(const q4_fitq_slice_desc & d) {
    return d.rot_out > 16 ? d.rot_out : 16;
}

// the stored row of logical row log_r (a multiple of 16): the row map moves whole blocks of row_block rows
int32_t raw_row_of(const q4_fitq_slice_desc & d, int32_t log_r) {
    const int32_t log_blk = d.row_block > 0 ? (log_r / d.row_block) : 0;
    const int32_t raw_blk = d.rows_map != nullptr ? d.rows_map[log_blk] : log_blk;
    return d.row_block > 0 ? (raw_blk * d.row_block + (log_r - log_blk * d.row_block)) : log_r;
}

// Step 2 of the header for the 16-row strips [s0, s1) of one matrix and nt input rows (a_q: nt rows of K int8,
// xsum: one per row): acc[strip][t][16] = sum_c w[r][c] * q_t[c], exact.
void strip_sums(const q4::cpu::lane & ln, const q4_lane_fitq_mat & m, int32_t s0, int32_t s1, const int8_t * a_q,
                const int32_t * xsum, int32_t nt, int32_t * acc) {
    const q4_fitq_slice_desc & d        = m.d;
    const int32_t              K        = m.n_in;
    const bool                 is_plain = d.code < 0;
    const uint64_t row_str = is_plain ? (uint64_t) K * 16ull
                                      : (uint64_t) (K / 16) * (uint64_t) q4::fitq_code_spec(d.code)->W * 4ull;
    for (int32_t ls = s0; ls < s1; ++ls) {
        const int32_t   raw_row = raw_row_of(d, ls * 16);
        const uint8_t * strip   = m.base + d.off_streams + (uint64_t) (raw_row / 16) * row_str;
        q4::cpu::fitq_strip(ln, d.code, strip, K, a_q, xsum, nt, acc + (size_t) ls * (size_t) nt * 16);
    }
}

// Step 3 of the header for the output rows [log_r0, log_r0 + block_rows) of one matrix: the strips' sums become
// floats, the block is rotated back and signed. y[t] is where input row t's output row starts; yb is scratch.
void finish_block(const q4::cpu::lane & ln, const q4_lane_fitq_mat & m, int32_t log_r0, const int32_t * acc,
                  const float * scale, const int32_t * xsum, int32_t nt, float * const * y, std::vector<float> & yb) {
    const q4_fitq_slice_desc & d         = m.d;
    const int32_t              blk       = block_rows(d);
    const bool                 is_plain  = d.code < 0;
    const int32_t              raw_r0    = raw_row_of(d, log_r0);
    const uint16_t * const     s_row     = reinterpret_cast<const uint16_t *>(m.base + d.off_s_row);
    const float                centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float                unit      = is_plain ? 1.0f : d.unit;
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(m.base + d.off_out_signs) : nullptr;
    const float inv_sqrt = d.rot_out > 1 ? inv_sqrt_pow2(d.rot_out) : 1.0f;
    yb.resize((size_t) blk);
    for (int32_t t = 0; t < nt; ++t) {
        const float   us   = unit * scale[t];
        const float   bias = centre_s8 * (float) xsum[t];
        const int32_t off  = 128 * xsum[t];
        for (int32_t r_off = 0; r_off < blk; r_off += 16) {
            const int32_t * a = acc + ((size_t) ((log_r0 + r_off) / 16) * (size_t) nt + (size_t) t) * 16;
            float sr[16];
            if (ln.k.fitq_fp16_scale != nullptr) {
                ln.k.fitq_fp16_scale(s_row + raw_r0 + r_off, sr, 16, us);
            } else {
                for (int32_t rr = 0; rr < 16; ++rr) {
                    sr[rr] = us * q4::fp16_to_fp32(s_row[raw_r0 + r_off + rr]);
                }
            }
            for (int32_t rr = 0; rr < 16; ++rr) {
                yb[(size_t) (r_off + rr)] = ((float) (a[rr] - off) - bias) * sr[rr];
            }
        }
        float * const o = yb.data();
        if (d.rot_out > 1) {
            fwht_blocks(ln, o, blk, d.rot_out);
            for (int32_t r = 0; r < blk; ++r) {
                float v = o[r] * inv_sqrt;
                if (out_signs != nullptr && sign_bit(out_signs, (int64_t) raw_r0 + r)) {
                    v = -v;
                }
                o[r] = v;
            }
        }
        std::memcpy(y[t] + log_r0, o, (size_t) blk * sizeof(float));
    }
}

// The slots of one expert, and its buffers for the step.
struct job {
    const q4_lane_fitq_slot * first = nullptr;  // the expert's matrices
    std::vector<int32_t>      slot;             // indices into the caller's slots
    std::vector<int8_t>       xq, aq;           // [nt][K] gate_up's rounded inputs, [nt][n_ff] down's
    std::vector<float>        xs, as;           // [nt] their scales
    std::vector<int32_t>      xm, am;           // [nt] their sums
    std::vector<int32_t>      gacc, dacc;       // [rows / 16][nt][16] the strips' sums of gate_up, of down
    std::vector<float>        gu, act;          // [nt][2 n_ff] gate | up, [nt][n_ff]
    std::vector<float *>      gu_rows, d_rows;  // [nt]
    std::vector<float>        yb, s;            // per-job rotation and quantization scratch, kept at high water
};

struct item {
    int32_t job, s0, s1;
};

struct done_row {
    const float *    x;
    const uint32_t * signs;
    const int32_t *  perm;
    int32_t          K, rot;
    const int8_t *   q;
    float            scale;
    int32_t          sum;
};

// One pointer is captured by each pool lambda. The context itself lives on the calling thread's stack and is not
// accessed after its pool run returns.
struct fitq_work_ctx {
    const q4::cpu::lane *     ln;
    const q4_lane_fitq_slot * slots;
    std::vector<job> *        jobs;
    std::vector<item> *       items;
};

// Strips of one matrix an item takes: as many as fit the level-1 data cache of a core (a strip's 16 rows of n_in
// weights are decoded and summed where they lie), so that a burst is many short items and a thread the system took
// away holds back little. A system that does not say its cache size gets the smallest item there is, one strip. The
// result does not depend on it (the sums are integers).
int32_t strips_per_item(const q4_lane_fitq_mat & m) {
    static const int64_t l1d       = (int64_t) q4::os::l1d_cache_bytes();
    const int64_t        per_strip = (int64_t) m.n_in * 16;
    return (int32_t) std::max<int64_t>(1, l1d / std::max<int64_t>(per_strip, 1));
}

void for_all(q4_lane_pool * pool, int64_t n, const std::function<void(int64_t)> & fn) {
    if (pool != nullptr && pool->size() > 1 && n > 1) {
        pool->run(n, fn);
    } else {
        for (int64_t i = 0; i < n; ++i) {
            fn(i);
        }
    }
}

void cpu_relax() {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// q4_lane_pool

struct q4_lane_pool::impl {
    using clk = std::chrono::steady_clock;
    using fn_t = std::function<void(int64_t)>;

    // A job is published in three steps: its function and count go into ring[g & 3], `word` becomes (g << 32) | 0,
    // then `gen` becomes g. A thread claims index i of job g by moving `word` from (g << 32) | i to (g << 32) | i + 1,
    // which only succeeds while g is the open job and i is unclaimed; run() returns after every index is done, so the
    // function a successful claim calls is alive. No lock is taken on this path.
    struct slot {
        std::atomic<const fn_t *> fn{nullptr};
        std::atomic<int64_t>      n{0};
    };
    std::vector<std::thread> threads;
    slot                     ring[4];
    std::atomic<uint64_t>    word{0};
    std::atomic<uint32_t>    gen{0};
    std::atomic<int64_t>     done{0};      // indices of the open job finished
    std::atomic<int64_t>     look_ns{0};   // how long a worker keeps looking for a job before it sleeps
    std::atomic<int>         active{0};    // workers below this index take work (set_active)
    std::atomic<bool>        stop{false};
    std::mutex               mu;           // sleeping and waking only
    std::condition_variable  cv;
    int                      asleep = 0;   // under mu
    std::mutex               err_mu;
    std::exception_ptr       err;
    clk::time_point          last_end = clk::now();
    int64_t                  gaps[16] = {};  // the gaps before the last jobs, ns (0: none yet, or a pause)
    uint32_t                 n_runs   = 0;

    void take(uint32_t g) {
        const fn_t * const f = ring[g & 3].fn.load(std::memory_order_acquire);
        const int64_t      n = ring[g & 3].n.load(std::memory_order_acquire);
        for (;;) {
            uint64_t w = word.load(std::memory_order_acquire);
            if ((uint32_t) (w >> 32) != g) {
                return;  // another job is open
            }
            const int64_t i = (int64_t) (w & 0xffffffffull);
            if (i >= n) {
                return;
            }
            if (!word.compare_exchange_weak(w, w + 1, std::memory_order_acq_rel)) {
                continue;
            }
            try {
                (*f)(i);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!err) {
                    err = std::current_exception();
                }
            }
            done.fetch_add(1, std::memory_order_release);
        }
    }

    void worker(int index) {
        uint32_t seen = 0;
        for (;;) {
            const auto    t0   = clk::now();
            const int64_t look = look_ns.load(std::memory_order_relaxed);
            int           spin = 0;
            while (gen.load(std::memory_order_acquire) == seen && !stop.load(std::memory_order_relaxed)) {
                if ((++spin & 63) == 0 &&
                    std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now() - t0).count() >= look) {
                    std::unique_lock<std::mutex> lk(mu);
                    ++asleep;
                    cv.wait(lk, [&] { return stop.load() || gen.load(std::memory_order_acquire) != seen; });
                    --asleep;
                    break;
                }
                cpu_relax();
            }
            if (stop.load(std::memory_order_relaxed)) {
                return;
            }
            seen = gen.load(std::memory_order_acquire);
            if (index < active.load(std::memory_order_relaxed)) {
                take(seen);
            }
        }
    }
};

q4_lane_pool::q4_lane_pool(int n_threads) : p_(new impl) {
    const int n = n_threads > 0 ? n_threads : std::max(1, q4::physical_core_count());
    // One worker a physical core, each kept on its core (q4_numa.h; MAYA_Q4_NUMA=off leaves them to the system): a
    // burst is too short for the system to move a worker back to a free core, and with fewer workers taking work
    // (set_active) the first ones share a socket and its cache. The calling thread is the engine's own and stays
    // where it is.
    q4::numa::plan where;
    if (q4::numa::mode_from_env() != q4::numa::mode::off) {
        where = q4::numa::make_plan(n, q4::numa::mode::cores);
    }
    try {
        for (int i = 1; i < n; ++i) {
            q4::os::cpu_list cpus;
            if ((size_t) i < where.cpus.size()) {
                cpus = where.cpus[(size_t) i];
            }
            p_->threads.emplace_back([this, i, cpus] {
                if (!cpus.empty()) {
                    q4::os::set_thread_affinity(cpus);
                }
                p_->worker(i);
            });
        }
    } catch (...) {  // the system gave fewer threads: the pool is what it got
    }
    p_->active.store((int) p_->threads.size() + 1);
}

q4_lane_pool::~q4_lane_pool() {
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->stop.store(true);
    }
    p_->cv.notify_all();
    for (std::thread & t : p_->threads) {
        t.join();
    }
}

int q4_lane_pool::size() const {
    return p_->active.load(std::memory_order_relaxed);
}

int q4_lane_pool::max_size() const {
    return (int) p_->threads.size() + 1;
}

void q4_lane_pool::set_active(int n) {
    p_->active.store(std::max(1, std::min(n, max_size())), std::memory_order_relaxed);
}

void q4_lane_pool::run(int64_t n, const std::function<void(int64_t)> & fn) {
    if (n <= 0) {
        return;
    }
    impl & p = *p_;
    using clk = impl::clk;
    const auto    t_start = clk::now();
    const int64_t gap     = std::chrono::duration_cast<std::chrono::nanoseconds>(t_start - p.last_end).count();
    const uint32_t g      = p.gen.load(std::memory_order_relaxed) + 1;
    p.ring[g & 3].fn.store(&fn, std::memory_order_release);
    p.ring[g & 3].n.store(n, std::memory_order_release);
    p.done.store(0, std::memory_order_release);
    p.word.store((uint64_t) g << 32, std::memory_order_release);
    bool wake;
    {
        std::lock_guard<std::mutex> lk(p.mu);  // (a worker about to sleep sees the new job or is woken)
        p.gen.store(g, std::memory_order_release);
        wake = p.asleep > 0;
    }
    if (wake) {
        p.cv.notify_all();
    }
    p.take(g);
    while (p.done.load(std::memory_order_acquire) < n) {
        cpu_relax();
    }
    // A worker keeps looking for the next job for twice the longest gap seen before the last few jobs: a decode step
    // sends a few jobs a layer, close together, then the next layer's a little later, and the workers must still be
    // looking then. A gap of a different order (the answer ended, a prompt is being read on the device: tens of
    // milliseconds and more) is a pause, not part of the rhythm: it is left out, and once the last jobs' gaps have
    // aged out of the window the workers sleep at once.
    const int64_t k_pause_ns          = 50 * 1000 * 1000;
    p.gaps[p.n_runs % 16]             = (p.n_runs > 0 && gap < k_pause_ns) ? gap : 0;
    p.n_runs                         += 1;
    int64_t longest                   = 0;
    for (const int64_t v : p.gaps) {
        longest = std::max(longest, v);
    }
    p.look_ns.store(2 * longest, std::memory_order_relaxed);
    p.last_end = clk::now();
    std::exception_ptr e;
    {
        std::lock_guard<std::mutex> lk(p.err_mu);
        e     = p.err;
        p.err = nullptr;
    }
    if (e) {
        std::rethrow_exception(e);
    }
}

std::string q4_lane_fitq_check(const q4_lane_fitq_mat & m) {
    const q4_fitq_slice_desc & d = m.d;
    if (m.base == nullptr) {
        return "no host span";
    }
    if (m.n_in <= 0 || m.n_out <= 0 || (m.n_in & 15) != 0 || (m.n_out & 15) != 0) {
        return num(m.n_out) + " rows of " + num(m.n_in) + " values is not whole 16x16 tiles";
    }
    if (d.code < -1 || d.code >= q4::FITQ_N_CODES) {
        return "code " + num(d.code) + " is not a FITQ code";
    }
    const int32_t ri = d.rot_in > 1 ? d.rot_in : 1;
    const int32_t ro = d.rot_out > 1 ? d.rot_out : 1;
    if (!pow2(ri) || m.n_in % ri != 0) {
        return "input rotation " + num(ri) + " does not divide " + num(m.n_in);
    }
    if (ri > 1 && d.in_signs == nullptr) {
        return "an input rotation without its signs";
    }
    if (!pow2(ro) || (ro > 1 && ro < 16) || m.n_out % block_rows(d) != 0) {
        return "output rotation " + num(ro) + " over " + num(m.n_out) + " rows";
    }
    if (d.rows_map != nullptr && (d.row_block <= 0 || d.row_block % block_rows(d) != 0)) {
        return "a row map in blocks of " + num(d.row_block);
    }
    return std::string();
}

std::string q4_lane_fitq_kernels() {
    return q4::cpu::lane_name(q4::cpu::default_lane());
}

void q4_lane_fitq_quant(const q4_fitq_slice_desc & d, const float * x, int32_t K, int8_t * q, float & scale,
                        int32_t & xsum) {
    std::vector<float> s((size_t) K);
    quant_row(q4::cpu::default_lane(), d, x, K, s.data(), q, scale, xsum);
}

void q4_lane_fitq_slots(const q4_lane_fitq_slot * slots, int32_t n, q4_lane_pool * pool) {
    if (n <= 0) {
        return;
    }
    if (slots == nullptr) {
        throw q4::error("q4_dev_lane_fitq: no slots");
    }
    // The calling thread owns all of these vectors. In particular, jobs is never shrunk: a layer with fewer active
    // experts leaves its job objects and all of their inner allocations available to the next layer. Only n_jobs entries
    // participate in this call. The references are bound before any pool lambda, so workers never access TLS.
    thread_local std::vector<job>      jobs_tls;
    thread_local std::vector<item>     items_tls;
    thread_local std::vector<done_row> seen_rows_tls;
    thread_local std::vector<float>    scratch_tls;
    std::vector<job> &                 jobs      = jobs_tls;
    std::vector<item> &                items     = items_tls;
    std::vector<done_row> &            seen_rows = seen_rows_tls;
    std::vector<float> &               scratch   = scratch_tls;
    int32_t                            n_jobs    = 0;
    items.clear();
    seen_rows.clear();

    // The experts of the step, each with its slots.
    for (int32_t i = 0; i < n; ++i) {
        const q4_lane_fitq_slot & s = slots[i];
        if (s.x == nullptr || s.d == nullptr) {
            throw q4::error("q4_dev_lane_fitq: a null input or output row");
        }
        for (const q4_lane_fitq_mat * m : {&s.gate_up, &s.down}) {
            const std::string why = q4_lane_fitq_check(*m);
            if (!why.empty()) {
                throw q4::error("q4_dev_lane_fitq: " + std::string(m == &s.gate_up ? "gate_up" : "down") + ": " + why);
            }
        }
        if (s.gate_up.n_out != 2 * s.down.n_in || s.gate_up.n_in != s.down.n_out) {
            throw q4::error("q4_dev_lane_fitq: gate_up is " + num(s.gate_up.n_out) + " rows of " + num(s.gate_up.n_in) +
                            ", down " + num(s.down.n_out) + " rows of " + num(s.down.n_in));
        }
        job * j = nullptr;
        for (int32_t ji = 0; ji < n_jobs; ++ji) {
            job & c = jobs[(size_t) ji];
            if (c.first->gate_up.base == s.gate_up.base && c.first->down.base == s.down.base) {
                j = &c;
                break;
            }
        }
        if (j == nullptr) {
            if ((size_t) n_jobs == jobs.size()) {
                jobs.emplace_back();
            }
            j = &jobs[(size_t) n_jobs];
            ++n_jobs;
            j->first = &s;
            j->slot.clear();
        }
        j->slot.push_back(i);
    }
    const q4::cpu::lane & ln = q4::cpu::default_lane();

    // Every pool lambda captures this one pointer. The lambda therefore needs only one pointer of capture storage and
    // stays within libstdc++'s std::function small buffer optimization.
    fitq_work_ctx         work{&ln, slots, &jobs, &items};
    const fitq_work_ctx * ctx = &work;

    // gate_up's rounded inputs. Slots that share an input row and its signs (the tokens of a step whose experts
    // share gate_up's input rotation) are rounded once.
    for (int32_t ji = 0; ji < n_jobs; ++ji) {
        job &                    j  = jobs[(size_t) ji];
        const q4_lane_fitq_mat & gu = j.first->gate_up;
        const int32_t            nt = (int32_t) j.slot.size();
        const int32_t            K  = gu.n_in;
        j.xq.resize((size_t) nt * (size_t) K);
        j.xs.resize((size_t) nt);
        j.xm.resize((size_t) nt);
        j.gu.resize((size_t) nt * (size_t) gu.n_out);
        j.gacc.resize((size_t) (gu.n_out / 16) * (size_t) nt * 16);
        j.gu_rows.resize((size_t) nt);
    }
    for (int32_t ji = 0; ji < n_jobs; ++ji) {
        job &                    j  = jobs[(size_t) ji];
        const q4_lane_fitq_mat & gu = j.first->gate_up;
        const int32_t            K  = gu.n_in;
        for (size_t t = 0; t < j.slot.size(); ++t) {
            const float * x  = slots[j.slot[t]].x;
            int8_t *      q  = j.xq.data() + t * (size_t) K;
            j.gu_rows[t]     = j.gu.data() + t * (size_t) gu.n_out;
            const done_row * hit = nullptr;
            for (const done_row & r : seen_rows) {
                if (r.x == x && r.signs == gu.d.in_signs && r.perm == gu.d.in_perm && r.K == K &&
                    r.rot == gu.d.rot_in) {
                    hit = &r;
                    break;
                }
            }
            if (hit != nullptr) {
                std::memcpy(q, hit->q, (size_t) K);
                j.xs[t] = hit->scale;
                j.xm[t] = hit->sum;
                continue;
            }
            if (scratch.size() < (size_t) K) {
                scratch.resize((size_t) K);
            }
            quant_row(ln, gu.d, x, K, scratch.data(), q, j.xs[t], j.xm[t]);
            seen_rows.push_back({x, gu.d.in_signs, gu.d.in_perm, K, gu.d.rot_in, q, j.xs[t], j.xm[t]});
        }
    }

    // The integer products, in short items over every active expert's strips.
    for (int32_t ji = 0; ji < n_jobs; ++ji) {
        const q4_lane_fitq_mat & gu  = jobs[(size_t) ji].first->gate_up;
        const int32_t            per = strips_per_item(gu), ns = gu.n_out / 16;
        for (int32_t s0 = 0; s0 < ns; s0 += per) {
            items.push_back({ji, s0, std::min(ns, s0 + per)});
        }
    }
    for_all(pool, (int64_t) items.size(), [ctx](int64_t i) {
        const item & it = (*ctx->items)[(size_t) i];
        job &        j  = (*ctx->jobs)[(size_t) it.job];
        strip_sums(*ctx->ln, j.first->gate_up, it.s0, it.s1, j.xq.data(), j.xm.data(), (int32_t) j.slot.size(),
                   j.gacc.data());
    });

    // gate | up as floats, a_i = silu(gate_i) * up_i, and down's rounded inputs with the expert's own signs.
    for_all(pool, (int64_t) n_jobs, [ctx](int64_t ji) {
        job &                    j   = (*ctx->jobs)[(size_t) ji];
        const q4_lane_fitq_mat & gu  = j.first->gate_up;
        const q4_lane_fitq_mat & dn  = j.first->down;
        const int32_t            nt  = (int32_t) j.slot.size();
        const int32_t            nff = dn.n_in;
        for (int32_t r0 = 0; r0 < gu.n_out; r0 += block_rows(gu.d)) {
            finish_block(*ctx->ln, gu, r0, j.gacc.data(), j.xs.data(), j.xm.data(), nt, j.gu_rows.data(), j.yb);
        }
        j.act.resize((size_t) nt * (size_t) nff);
        j.aq.resize((size_t) nt * (size_t) nff);
        j.as.resize((size_t) nt);
        j.am.resize((size_t) nt);
        j.dacc.resize((size_t) (dn.n_out / 16) * (size_t) nt * 16);
        j.d_rows.resize((size_t) nt);
        if (j.s.size() < (size_t) nff) {
            j.s.resize((size_t) nff);
        }
        for (int32_t t = 0; t < nt; ++t) {
            const float * g  = j.gu_rows[(size_t) t];
            float *       a  = j.act.data() + (size_t) t * (size_t) nff;
            const int32_t nv = nff & ~7;
            if (ctx->ln->k.fitq_swiglu8 != nullptr) {
                ctx->ln->k.fitq_swiglu8(g, g + nff, a, nv);
                for (int32_t i = nv; i < nff; ++i) {
                    a[i] = q4x_silu(g[i]) * g[nff + i];
                }
            } else {
                for (int32_t i = 0; i < nff; ++i) {
                    a[i] = q4x_silu(g[i]) * g[nff + i];
                }
            }
            quant_row(*ctx->ln, dn.d, a, nff, j.s.data(), j.aq.data() + (size_t) t * (size_t) nff, j.as[(size_t) t],
                      j.am[(size_t) t]);
            j.d_rows[(size_t) t] = ctx->slots[j.slot[(size_t) t]].d;
        }
    });
    items.clear();
    for (int32_t ji = 0; ji < n_jobs; ++ji) {
        const q4_lane_fitq_mat & dn  = jobs[(size_t) ji].first->down;
        const int32_t            per = strips_per_item(dn), ns = dn.n_out / 16;
        for (int32_t s0 = 0; s0 < ns; s0 += per) {
            items.push_back({ji, s0, std::min(ns, s0 + per)});
        }
    }
    for_all(pool, (int64_t) items.size(), [ctx](int64_t i) {
        const item & it = (*ctx->items)[(size_t) i];
        job &        j  = (*ctx->jobs)[(size_t) it.job];
        strip_sums(*ctx->ln, j.first->down, it.s0, it.s1, j.aq.data(), j.am.data(), (int32_t) j.slot.size(),
                   j.dacc.data());
    });
    for_all(pool, (int64_t) n_jobs, [ctx](int64_t ji) {
        job &                    j  = (*ctx->jobs)[(size_t) ji];
        const q4_lane_fitq_mat & dn = j.first->down;
        for (int32_t r0 = 0; r0 < dn.n_out; r0 += block_rows(dn.d)) {
            finish_block(*ctx->ln, dn, r0, j.dacc.data(), j.as.data(), j.am.data(), (int32_t) j.slot.size(),
                         j.d_rows.data(), j.yb);
        }
    });
}
