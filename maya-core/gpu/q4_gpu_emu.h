// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4_gpu_emu.h - runs the Maya-Core GPU kernels (maya-core/gpu/*.cu) as plain C++ on the CPU, for parity tests on
// machines without a GPU. Compile a kernel file as C++ with -DQ4_GPU_EMU (and optionally -DQ4_EMU_WARP=16 or 64; the
// default is 32): q4_gpu.h then includes this header instead of the CUDA or HIP runtime. Linux / macOS with GCC or
// Clang, C++17, -pthread. Windows with MSVC uses C++20 atomics and native fibers.
//
// Model (docs/maya-core/GPU_DESIGN.md, section 7):
//   - A launch runs its blocks one after the other. The threads of a block run as fibers on the calling thread
//     (default: fast, the same interleaving every run) or as real threads (Q4_EMU_THREADS=1, and the default under
//     AddressSanitizer / ThreadSanitizer, which then see every access of the kernel, shared-memory races included).
//   - __shared__ is `static`: one copy, which is exactly right while one block runs at a time (launches are
//     serialised). Kernel bodies take their memory from Q4_DYNAMIC_SMEM (the rules of q4_gpu.h); static __shared__
//     is there for test kernels only. Dynamic shared memory is filled with 0xff bytes (a NaN for floats) before every
//     block, so a read of a slot nobody wrote shows up.
//   - __syncthreads() is a barrier of the whole block. A shuffle or ballot is two barriers of its warp (write, read).
//     A warp of 16 lanes stands for an Intel sub-group of 16: the same kernel body then runs at the widths of all three
//     vendors (16, 32, 64), and the canonical reductions must give the same bits at each.
//   - The kernel rules of q4_gpu.h are checked: a lane that returns, or reaches __syncthreads(), while lanes of its
//     warp wait in a shuffle; a __syncthreads() after a thread of the block returned; a deadlock (every thread waits
//     and no barrier can complete); blocks that are not 1-D multiples of 64 threads; more than 48 KiB of dynamic
//     shared memory. A violation fails the launch: hipGetLastError() returns hipErrorLaunchFailure (or
//     hipErrorInvalidConfiguration) and q4emu::last_message() says what happened.
//   - The runtime: memory, copies, streams and events as synchronous calls; several devices (Q4_EMU_DEVICES=N) that
//     share the host's memory, each with Q4_EMU_MEM_MB MiB (default 4096; hipMalloc fails past it); graphs by stream
//     capture (recorded, then replayed by hipGraphLaunch). See "the runtime subset" below.
//   - Not modelled: timing, memory spaces (device pointers are host pointers), concurrent streams (every call is
//     synchronous), two shuffles in complementary branches matched with each other.

#pragma once

#if !defined(Q4_GPU_EMU)
#    error "q4_gpu_emu.h is the CPU emulation of q4_gpu.h; include q4_gpu.h with -DQ4_GPU_EMU"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__linux__) || defined(__APPLE__)) && !defined(Q4_EMU_USE_UCONTEXT)
#    define Q4_EMU_FAST_FIBERS 1
#elif defined(_WIN32)
#    define Q4_EMU_FAST_FIBERS 0
#    include <windows.h>
#else
#    define Q4_EMU_FAST_FIBERS 0
#    include <ucontext.h>  // the fibers (POSIX)
#endif

#if !defined(Q4_EMU_WARP)
#    define Q4_EMU_WARP 32
#endif
static_assert(Q4_EMU_WARP == 16 || Q4_EMU_WARP == 32 || Q4_EMU_WARP == 64, "Q4_EMU_WARP must be 16, 32 or 64");

// ----------------------------------------------------------------------------------------------------------------
// the CUDA/HIP language subset

#define __global__
#define __device__
#define __host__
#if defined(_MSC_VER)
#    define __restrict__ __restrict
#endif
#define __forceinline__ inline
#define __launch_bounds__(...)  // Q4_LAUNCH_BOUNDS(NT): the launch checks the block size instead (64 .. 512 threads)
#define __shared__ static
#define __constant__

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

struct uint3 {
    unsigned x = 0, y = 0, z = 0;
};

inline thread_local uint3 threadIdx;
inline thread_local uint3 blockIdx;
inline thread_local dim3  blockDim;
inline thread_local dim3  gridDim;
constexpr int             warpSize = Q4_EMU_WARP;

// vector types (16-byte loads)
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) int2 { int x, y; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline int4   make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
inline uint2  make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline uint4  make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }

// device math that <cmath> does not have
inline float rsqrtf(float x) {
    return 1.0f / std::sqrt(x);
}

// ----------------------------------------------------------------------------------------------------------------
// the block engine: the threads of one block, their barriers, the rule checks

namespace q4emu {

inline thread_local int processors = 1;

struct kernel_abort {};  // thrown inside kernel code once a launch has failed; caught where the thread started

enum : int { ST_RUN = 0, ST_WAIT_BLOCK = 1, ST_WAIT_WARP = 2, ST_DONE = 3 };

// Two ways to run the threads of a block:
//   fibers  (default): ucontext fibers on the calling thread, switched at every barrier in thread order. Fast and
//                      repeatable (the same interleaving every run).
//   threads (Q4_EMU_THREADS=1, and the default in a build with AddressSanitizer or ThreadSanitizer): one std::thread
//                      per GPU thread, interleaved by the OS, so the sanitizers see every access of the kernel.
inline bool use_threads() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    constexpr bool sanitized = true;
#elif defined(__has_feature)
#    if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    constexpr bool sanitized = true;
#    else
    constexpr bool sanitized = false;
#    endif
#else
    constexpr bool sanitized = false;
#endif
    static const bool v = [] {
        const char * e = std::getenv("Q4_EMU_THREADS");
        return e != nullptr && *e != '\0' ? std::atoi(e) != 0 : sanitized;
    }();
    return v;
}

struct block_engine;
inline thread_local block_engine *                tl_engine = nullptr;
inline thread_local unsigned char *               tl_dsmem  = nullptr;
inline thread_local const std::function<void()> * tl_body   = nullptr;  // fibers: the kernel with its arguments

struct block_engine {
    bool                      threads = false;
    std::mutex                m;   // threads mode only (fibers all run on one OS thread)
    std::condition_variable   cv;  // threads mode only
    unsigned                  nt = 0, nw = 0;
    unsigned                  running = 0, n_done = 0;
    unsigned                  blk_arrived = 0;
    uint64_t                  blk_gen     = 0;
    std::vector<unsigned>     w_arrived, w_done;
    std::vector<uint64_t>     w_gen;
    std::vector<int>          state;
    std::vector<const char *> where;
    std::vector<uint64_t>     xbuf;  // one shuffle slot per thread
    bool                      failed = false;
    std::string               message;
    unsigned                  end_arrived = 0;  // threads mode: the end-of-block rendezvous
    uint64_t                  block_seq   = 0;
#if Q4_EMU_FAST_FIBERS
    void *                    sched_sp = nullptr;  // fibers mode: scheduler and per-thread stacks (zero-syscall switch)
    std::vector<void *>       fsp;
    std::vector<char>         finished;

    static __attribute__((noinline, naked)) void swap_ctx(void **, void *) {
        __asm__ volatile(
            "pushq %rbp\n\t"
            "pushq %rbx\n\t"
            "pushq %r12\n\t"
            "pushq %r13\n\t"
            "pushq %r14\n\t"
            "pushq %r15\n\t"
            "movq  %rsp, (%rdi)\n\t"
            "movq  %rsi, %rsp\n\t"
            "popq  %r15\n\t"
            "popq  %r14\n\t"
            "popq  %r13\n\t"
            "popq  %r12\n\t"
            "popq  %rbx\n\t"
            "popq  %rbp\n\t"
            "ret\n\t");
    }
#else
#if defined(_WIN32)
    void *sched = nullptr;
    // A returning Windows fiber ends its thread. Park each lane on the
    // scheduler instead, then reuse its stack across blocks and launches.
    static void WINAPI lane_main(void *) {
        for (;;) {
            fiber_main();
            SwitchToFiber(tl_engine->sched);
        }
    }
    struct lanes {
        std::vector<void *> slots;
        ~lanes() {
            for (void *slot : slots) DeleteFiber(slot);
        }
    };
#else
    ucontext_t                sched{};          // fibers mode: the scheduler, and one context per thread
    std::vector<ucontext_t>   fctx;
#endif
    std::vector<char>         finished;
#endif
    unsigned                  current = 0;

    // the engine lock: the mutex in threads mode, nothing in fibers mode
    struct guard {
        std::unique_lock<std::mutex> lk;
        explicit guard(block_engine & e) : lk(e.m, std::defer_lock) {
            if (e.threads) {
                lk.lock();
            }
        }
    };

    template <class Pred>
    void wait(guard & g, Pred done) {
        if (threads) {
            cv.wait(g.lk, done);
            return;
        }
        while (!done()) {
#if Q4_EMU_FAST_FIBERS
            swap_ctx(&fsp[current], sched_sp);  // back to the scheduler, which resumes us once we can go on
#elif defined(_WIN32)
            SwitchToFiber(sched);
#else
            swapcontext(&fctx[current], &sched);  // back to the scheduler, which resumes us once we can go on
#endif
        }
    }

    void wake() {
        if (threads) {
            cv.notify_all();
        }
    }

    void reset_block() {
        running = nt;
        n_done = blk_arrived = 0;
        std::fill(w_arrived.begin(), w_arrived.end(), 0u);
        std::fill(w_done.begin(), w_done.end(), 0u);
        std::fill(state.begin(), state.end(), (int) ST_RUN);
        std::fill(where.begin(), where.end(), nullptr);
    }

    void init(unsigned n, bool use_os_threads) {
        threads = use_os_threads;
        nt      = n;
        nw      = n / Q4_EMU_WARP;
        w_arrived.assign(nw, 0);
        w_done.assign(nw, 0);
        w_gen.assign(nw, 0);
        state.assign(nt, ST_RUN);
        where.assign(nt, nullptr);
        xbuf.assign(nt, 0);
        if (!threads) {
#if Q4_EMU_FAST_FIBERS
            fsp.resize(nt);
#elif !defined(_WIN32)
            fctx.resize(nt);
#endif
            finished.resize(nt);
        }
        reset_block();
    }

    // the engine lock is held
    void set_failed(const std::string & why) {
        if (!failed) {
            failed  = true;
            message = "block (" + std::to_string(blockIdx.x) + "," + std::to_string(blockIdx.y) + "," +
                      std::to_string(blockIdx.z) + "), thread " + std::to_string(threadIdx.x) + ": " + why;
        }
        wake();
    }

    [[noreturn]] void fail(const std::string & why) {
        set_failed(why);
        throw kernel_abort{};
    }

    // the engine lock is held, the calling thread is about to wait: if no thread runs, nothing can complete a barrier
    void check_deadlock() {
        if (running != 0) {
            return;
        }
        std::string s = "deadlock: every thread of the block waits;";
        for (unsigned t = 0; t < nt && s.size() < 400; ++t) {
            if (state[t] == ST_WAIT_BLOCK || state[t] == ST_WAIT_WARP) {
                s += " thread " + std::to_string(t) + " in " + (where[t] ? where[t] : "?") + ";";
            }
        }
        fail(s);
    }

    void syncthreads() {
        guard          g(*this);
        const unsigned t = threadIdx.x, w = t / Q4_EMU_WARP;
        if (failed) {
            throw kernel_abort{};
        }
        if (n_done != 0) {
            fail("__syncthreads() after a thread of the block returned (a barrier in divergent code)");
        }
        if (w_arrived[w] != 0) {
            fail("__syncthreads() while lanes of the same warp wait in a shuffle (lane-divergent shuffle)");
        }
        if (++blk_arrived == nt) {
            blk_arrived = 0;
            ++blk_gen;
            for (unsigned i = 0; i < nt; ++i) {
                if (state[i] == ST_WAIT_BLOCK) {
                    state[i] = ST_RUN;
                    ++running;
                }
            }
            wake();
            return;
        }
        state[t] = ST_WAIT_BLOCK;
        where[t] = "__syncthreads";
        --running;
        check_deadlock();
        const uint64_t gen = blk_gen;
        wait(g, [&] { return blk_gen != gen || failed; });
        if (failed) {
            throw kernel_abort{};
        }
    }

    void warp_sync(const char * what) {
        guard          g(*this);
        const unsigned t = threadIdx.x, w = t / Q4_EMU_WARP;
        if (failed) {
            throw kernel_abort{};
        }
        if (w_done[w] != 0) {
            fail(std::string(what) + " after a lane of the warp returned (a shuffle in lane-divergent code)");
        }
        for (unsigned i = w * Q4_EMU_WARP; i < (w + 1) * Q4_EMU_WARP; ++i) {
            if (state[i] == ST_WAIT_BLOCK) {
                fail(std::string(what) + " while lanes of the same warp wait in __syncthreads() (lane-divergent code)");
            }
        }
        if (++w_arrived[w] == (unsigned) Q4_EMU_WARP) {
            w_arrived[w] = 0;
            ++w_gen[w];
            for (unsigned i = w * Q4_EMU_WARP; i < (w + 1) * Q4_EMU_WARP; ++i) {
                if (state[i] == ST_WAIT_WARP) {
                    state[i] = ST_RUN;
                    ++running;
                }
            }
            wake();
            return;
        }
        state[t] = ST_WAIT_WARP;
        where[t] = what;
        --running;
        check_deadlock();
        const uint64_t gen = w_gen[w];
        wait(g, [&] { return w_gen[w] != gen || failed; });
        if (failed) {
            throw kernel_abort{};
        }
    }

    // a thread finished the kernel body (or was aborted) for this block
    void thread_done() {
        guard          g(*this);
        const unsigned t = threadIdx.x, w = t / Q4_EMU_WARP;
        state[t] = ST_DONE;
        --running;
        ++n_done;
        ++w_done[w];
        if (!failed && w_arrived[w] != 0) {
            set_failed("a lane returned while other lanes of its warp wait in a shuffle (lane-divergent shuffle)");
        } else if (!failed && blk_arrived != 0) {
            set_failed("a thread returned while others wait in __syncthreads() (a barrier in divergent code)");
        } else if (!failed && running == 0 && n_done != nt) {
            set_failed("deadlock: the last running thread returned while others wait");
        }
        wake();
    }

    unsigned char *local = nullptr;
    size_t local_size = 0;
    void reset_local(std::vector<unsigned char> &storage) {
        for (int i = 0; i < 16; ++i) {
            if (local[-1-i] != 0xa5 || local[local_size+i] != 0xa5) {
                set_failed("local memory guard changed");
                break;
            }
        }
        std::fill(storage.begin(), storage.end(), (unsigned char) 0xa5);
        std::fill_n(local, local_size, (unsigned char) 0xff);
    }

    // threads mode: every thread calls this after its kernel body; the last one prepares the next block
    void end_block(std::vector<unsigned char> & dsmem) {
        guard          g(*this);
        const uint64_t seq = block_seq;
        if (++end_arrived == nt) {
            end_arrived = 0;
            reset_block();
            reset_local(dsmem);
            ++block_seq;
            wake();
            return;
        }
        wait(g, [&] { return block_seq != seq; });
    }

    // fibers mode: run one block to the end
    static void fiber_main() {
        block_engine & e = *tl_engine;
        try {
            (*tl_body)();
        } catch (const kernel_abort &) {
        }
        e.thread_done();
#if Q4_EMU_FAST_FIBERS
        swap_ctx(&e.fsp[e.current], e.sched_sp);
        __builtin_unreachable();
#endif
    }  // returns to the scheduler (through swap_ctx or uc_link)

#if Q4_EMU_FAST_FIBERS
    void run_block_fibers(std::vector<std::unique_ptr<char[]>> & stacks, size_t stack_size) {
        for (unsigned t = 0; t < nt; ++t) {
            uintptr_t  top = (reinterpret_cast<uintptr_t>(stacks[t].get()) + stack_size) & ~uintptr_t(15);
            uint64_t * sp  = reinterpret_cast<uint64_t *>(top);
            *--sp          = 0;  // SysV ABI: 16-byte aligned before call -> rsp % 16 == 8 at fiber_main entry
            *--sp          = reinterpret_cast<uintptr_t>(&block_engine::fiber_main);
            *--sp          = 0;  // rbp
            *--sp          = 0;  // rbx
            *--sp          = 0;  // r12
            *--sp          = 0;  // r13
            *--sp          = 0;  // r14
            *--sp          = 0;  // r15
            fsp[t]         = sp;
        }
        std::fill(finished.begin(), finished.end(), (char) 0);
        unsigned n_fin = 0;
        while (n_fin < nt) {
            bool ran = false;
            for (unsigned t = 0; t < nt; ++t) {
                if (finished[t] || (state[t] != ST_RUN && !failed)) {
                    continue;
                }
                current   = t;
                threadIdx = uint3{t, 0, 0};
                swap_ctx(&sched_sp, fsp[t]);
                ran = true;
                if (state[t] == ST_DONE) {
                    finished[t] = 1;
                    ++n_fin;
                }
            }
            if (!ran && !failed) {
                set_failed("deadlock: no thread can run");  // the waiting threads check this first; defensive
            }
        }
    }
#else
    // getcontext() "returns twice" for the compiler; here it never does (each context is re-entered through
    // makecontext's entry point, not through getcontext), so GCC's -Wclobbered is a false alarm
#if defined(__GNUC__) && !defined(__clang__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wclobbered"
#endif
    void run_block_fibers(std::vector<std::unique_ptr<char[]>> & stacks, size_t stack_size) {
#if defined(_WIN32)
        (void) stacks;
        static thread_local lanes pool;
        while (pool.slots.size() < nt) {
            auto *slot = CreateFiberEx(0, stack_size, FIBER_FLAG_FLOAT_SWITCH, lane_main, nullptr);
            if (!slot) return set_failed("cannot allocate lane fiber");
            pool.slots.push_back(slot);
        }
        const bool converted = !IsThreadAFiber();
        sched = converted ? ConvertThreadToFiberEx(nullptr, FIBER_FLAG_FLOAT_SWITCH) : GetCurrentFiber();
        if (!sched) return set_failed("cannot create scheduler fiber");
#else
        for (unsigned t = 0; t < nt; ++t) {
            getcontext(&fctx[t]);
            fctx[t].uc_stack.ss_sp   = stacks[t].get();
            fctx[t].uc_stack.ss_size = stack_size;
            fctx[t].uc_link          = &sched;
            makecontext(&fctx[t], &block_engine::fiber_main, 0);
        }
#endif
        std::fill(finished.begin(), finished.end(), (char) 0);
        unsigned n_fin = 0;
        while (n_fin < nt) {
            bool ran = false;
            for (unsigned t = 0; t < nt; ++t) {
                if (finished[t] || (state[t] != ST_RUN && !failed)) {
                    continue;
                }
                current   = t;
                threadIdx = uint3{t, 0, 0};
#if defined(_WIN32)
                SwitchToFiber(pool.slots[t]);
#else
                swapcontext(&sched, &fctx[t]);
#endif
                ran = true;
                if (state[t] == ST_DONE) {
                    finished[t] = 1;
                    ++n_fin;
                }
            }
            if (!ran && !failed) {
                set_failed("deadlock: no thread can run");  // the waiting threads check this first; defensive
            }
        }
#if defined(_WIN32)
        if (converted && !ConvertFiberToThread()) set_failed("cannot restore scheduler thread");
#endif
    }
#if defined(__GNUC__) && !defined(__clang__)
#    pragma GCC diagnostic pop
#endif
#endif
};

inline std::mutex & launch_mutex() {
    static std::mutex m;
    return m;
}

inline std::string & last_message_ref() {
    static std::string s;
    return s;
}

// what went wrong in the last failed launch ("" if nothing did)
inline std::string last_message() {
    std::lock_guard<std::mutex> lk(launch_mutex());
    return last_message_ref();
}

inline void * dyn_smem() {
    return tl_dsmem;
}

// fibers mode: stacks reused from launch to launch (Q4_EMU_STACK_KB, default 256 KiB per GPU thread)
inline size_t fiber_stack_size() {
    static const size_t v = [] {
        const char * e = std::getenv("Q4_EMU_STACK_KB");
        const long   k = e != nullptr ? std::atol(e) : 0;
        return (size_t) (k >= 64 ? k : 256) * 1024;
    }();
    return v;
}

inline std::vector<std::unique_ptr<char[]>> & fiber_stacks(unsigned n) {
    static std::vector<std::unique_ptr<char[]>> stacks;  // used under launch_mutex()
    while (stacks.size() < n) {
        stacks.emplace_back(new char[fiber_stack_size()]);
    }
    return stacks;
}

}  // namespace q4emu

inline void __syncthreads() {
    q4emu::tl_engine->syncthreads();
}

inline void __threadfence() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline void __threadfence_block() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// ----------------------------------------------------------------------------------------------------------------
// shuffles and ballots (the HIP spelling, which is what q4_gpu.h calls in the emulation)

namespace q4emu {

template <class T>
T exchange(T v, unsigned src_thread, const char * what) {
    static_assert(sizeof(T) <= 8, "shuffle of a type wider than 8 bytes");
    block_engine & e = *tl_engine;
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(T));
    e.xbuf[threadIdx.x] = bits;
    e.warp_sync(what);
    const uint64_t r = e.xbuf[src_thread];
    e.warp_sync(what);
    T out;
    std::memcpy(&out, &r, sizeof(T));
    return out;
}

inline unsigned warp_base() {
    return threadIdx.x / Q4_EMU_WARP * Q4_EMU_WARP;
}

}  // namespace q4emu

template <class T>
T __shfl_xor(T v, int mask, int width = warpSize) {
    const int lane = (int) (threadIdx.x % Q4_EMU_WARP);
    int       src  = lane ^ mask;
    if (src / width > lane / width || src >= Q4_EMU_WARP) {
        src = lane;  // a later group of `width` lanes: the lane keeps its own value (as CUDA and HIP do)
    }
    return q4emu::exchange(v, q4emu::warp_base() + (unsigned) src, "__shfl_xor");
}

template <class T>
T __shfl(T v, int src, int width = warpSize) {
    const int lane = (int) (threadIdx.x % Q4_EMU_WARP);
    const int s    = lane / width * width + ((src % width) + width) % width;
    return q4emu::exchange(v, q4emu::warp_base() + (unsigned) s, "__shfl");
}

inline uint64_t __ballot(int p) {
    q4emu::block_engine & e = *q4emu::tl_engine;
    e.xbuf[threadIdx.x]     = p ? 1u : 0u;
    e.warp_sync("__ballot");
    uint64_t       m    = 0;
    const unsigned base = q4emu::warp_base();
    for (unsigned i = 0; i < (unsigned) Q4_EMU_WARP; ++i) {
        m |= (e.xbuf[base + i] ? 1ull : 0ull) << i;
    }
    e.warp_sync("__ballot");
    return m;
}

// ----------------------------------------------------------------------------------------------------------------
// atomics (integer counters; float atomics exist for completeness, the kernel rules keep them off the logits path)

#if defined(_MSC_VER)
template <class T> T atomicAdd(T *p, T v) { return std::atomic_ref<T>(*p).fetch_add(v); }
template <class T> T atomicMax(T *p, T v) {
    std::atomic_ref<T> a(*p);
    T old = a.load();
    while (old < v && !a.compare_exchange_weak(old, v)) {}
    return old;
}
template <class T> T atomicMin(T *p, T v) {
    std::atomic_ref<T> a(*p);
    T old = a.load();
    while (v < old && !a.compare_exchange_weak(old, v)) {}
    return old;
}
template <class T> T atomicCAS(T *p, T compare, T v) {
    std::atomic_ref<T>(*p).compare_exchange_strong(compare, v);
    return compare;
}
template <class T> T atomicExch(T *p, T v) { return std::atomic_ref<T>(*p).exchange(v); }
#elif defined(__GNUC__) || defined(__clang__)
template <class T>
T atomicAdd(T * p, T v) {
    if constexpr (std::is_integral<T>::value) {
        return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
    } else {
        T old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
        T want = old + v;
        while (!__atomic_compare_exchange(p, &old, &want, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            want = old + v;
        }
        return old;
    }
}

template <class T>
T atomicMax(T * p, T v) {
    T old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    while (old < v && !__atomic_compare_exchange_n(p, &old, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
    }
    return old;
}

template <class T>
T atomicMin(T * p, T v) {
    T old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    while (v < old && !__atomic_compare_exchange_n(p, &old, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
    }
    return old;
}

template <class T>
T atomicCAS(T * p, T compare, T v) {
    __atomic_compare_exchange_n(p, &compare, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return compare;
}

template <class T>
T atomicExch(T * p, T v) {
    return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST);
}

#else
#    error "q4_gpu_emu.h builds with GCC or Clang only"
#endif  // GCC / Clang atomics

// ----------------------------------------------------------------------------------------------------------------
// the runtime subset (hip* names: q4_gpu.h maps Q4G(x) to hip##x in the emulation)
//
// Every call is synchronous: a launch or an async copy has finished when it returns (except while its stream is
// being captured into a graph, below). Several devices can be emulated (Q4_EMU_DEVICES=N, default 1, at most 16):
// they share the host's memory, hipSetDevice selects the calling thread's current device, and peer access is
// always possible. Each device has Q4_EMU_MEM_MB MiB of memory (default 4096): hipMalloc fails with
// hipErrorOutOfMemory past it, and hipMemGetInfo reports what is left. Graphs: hipStreamBeginCapture on a stream
// records its launches, async copies, memsets and event records instead of running them; hipGraphLaunch runs the
// recorded work in order (with the argument values captured, as a CUDA/HIP graph does).

enum hipError_t : int {
    hipSuccess                       = 0,
    hipErrorInvalidValue             = 1,
    hipErrorOutOfMemory              = 2,
    hipErrorInvalidConfiguration     = 9,
    hipErrorInvalidDevice            = 101,
    hipErrorInvalidHandle            = 400,
    hipErrorNotReady                 = 600,
    hipErrorPeerAccessAlreadyEnabled = 704,
    hipErrorPeerAccessNotEnabled     = 705,
    hipErrorLaunchFailure            = 719,
    hipErrorStreamCaptureUnsupported = 900,
    hipErrorStreamCaptureInvalidated = 901,
    hipErrorIllegalState             = 401,
};

enum hipMemcpyKind : int {
    hipMemcpyHostToHost     = 0,
    hipMemcpyHostToDevice   = 1,
    hipMemcpyDeviceToHost   = 2,
    hipMemcpyDeviceToDevice = 3,
    hipMemcpyDefault        = 4,
};

enum hipStreamCaptureMode : int {
    hipStreamCaptureModeGlobal      = 0,
    hipStreamCaptureModeThreadLocal = 1,
    hipStreamCaptureModeRelaxed     = 2,
};

enum hipStreamCaptureStatus : int {
    hipStreamCaptureStatusNone        = 0,
    hipStreamCaptureStatusActive      = 1,
    hipStreamCaptureStatusInvalidated = 2,
};

#define hipHostMallocDefault       0x0u
#define hipHostMallocPortable      0x1u
#define hipHostMallocMapped        0x2u
#define hipHostMallocWriteCombined 0x4u
#define hipHostRegisterDefault     0x0u
#define hipHostRegisterPortable    0x1u
#define hipHostRegisterMapped      0x2u
#define hipStreamDefault           0x0u
#define hipStreamNonBlocking       0x1u
#define hipEventDefault            0x0u
#define hipEventBlockingSync       0x1u
#define hipEventDisableTiming      0x2u

struct q4emu_stream_ {
    int                                  device  = 0;
    unsigned                             flags   = 0;
    std::vector<std::function<void()>> * capture = nullptr;  // the graph being captured, while capturing
};

struct q4emu_event_ {
    double   ms    = 0;
    unsigned flags = 0;
};

struct q4emu_graph_ {
    std::vector<std::function<void()>> nodes;
};

struct q4emu_graph_exec_ {
    std::vector<std::function<void()>> nodes;
};

using hipStream_t    = q4emu_stream_ *;
using hipEvent_t     = q4emu_event_ *;
using hipGraph_t     = q4emu_graph_ *;
using hipGraphExec_t = q4emu_graph_exec_ *;
using hipGraphNode_t = void *;

struct hipDeviceProp_t {
    char   name[256];
    char   gcnArchName[256];
    int    warpSize;
    int    multiProcessorCount;
    size_t sharedMemPerBlock;
    size_t totalGlobalMem;
    int    integrated;
    int    major, minor;
    int    maxThreadsPerBlock;
    int    canMapHostMemory;
    int    pciBusID, pciDeviceID, pciDomainID;
};

namespace q4emu {

inline hipError_t & last_error() {
    thread_local hipError_t e = hipSuccess;
    return e;
}

inline hipError_t set_error(hipError_t e) {
    if (e != hipSuccess) {
        last_error() = e;
    }
    return e;
}

constexpr int max_devices = 16;

inline int n_devices() {
    static const int n = [] {
        const char * e = std::getenv("Q4_EMU_DEVICES");
        const int    v = e != nullptr && *e != '\0' ? std::atoi(e) : 1;
        return v < 1 ? 1 : v > max_devices ? max_devices : v;
    }();
    return n;
}

inline size_t device_mem() {
    static const size_t v = [] {
        const char * e  = std::getenv("Q4_EMU_MEM_MB");
        const long   mb = e != nullptr ? std::atol(e) : 0;
        return (size_t) (mb > 0 ? mb : 4096) << 20;
    }();
    return v;
}

inline thread_local int tl_device = 0;

// device allocations: pointer -> (device, bytes), and the bytes in use per device
struct mem_book {
    std::mutex                                       m;
    std::vector<std::tuple<void *, int, size_t>>     blocks;
    size_t                                           used[max_devices] = {};
};

inline mem_book & book() {
    static mem_book b;
    return b;
}

// the stream's capture, if it is being captured (the null stream is never captured)
inline std::vector<std::function<void()>> * capture_of(hipStream_t s) {
    return s != nullptr ? s->capture : nullptr;
}

}  // namespace q4emu

inline const char * hipGetErrorName(hipError_t e) {
    switch (e) {
        case hipSuccess: return "hipSuccess";
        case hipErrorInvalidValue: return "hipErrorInvalidValue";
        case hipErrorOutOfMemory: return "hipErrorOutOfMemory";
        case hipErrorInvalidConfiguration: return "hipErrorInvalidConfiguration";
        case hipErrorInvalidDevice: return "hipErrorInvalidDevice";
        case hipErrorInvalidHandle: return "hipErrorInvalidHandle";
        case hipErrorIllegalState: return "hipErrorIllegalState";
        case hipErrorNotReady: return "hipErrorNotReady";
        case hipErrorPeerAccessAlreadyEnabled: return "hipErrorPeerAccessAlreadyEnabled";
        case hipErrorPeerAccessNotEnabled: return "hipErrorPeerAccessNotEnabled";
        case hipErrorLaunchFailure: return "hipErrorLaunchFailure";
        case hipErrorStreamCaptureUnsupported: return "hipErrorStreamCaptureUnsupported";
        case hipErrorStreamCaptureInvalidated: return "hipErrorStreamCaptureInvalidated";
    }
    return "hipErrorUnknown";
}

inline const char * hipGetErrorString(hipError_t e) {
    switch (e) {
        case hipSuccess: return "no error";
        case hipErrorInvalidValue: return "invalid argument";
        case hipErrorOutOfMemory: return "out of memory";
        case hipErrorInvalidConfiguration: return "invalid configuration argument (q4emu: see q4emu::last_message())";
        case hipErrorInvalidDevice: return "invalid device ordinal";
        case hipErrorInvalidHandle: return "invalid resource handle";
        case hipErrorIllegalState: return "operation not permitted in this state";
        case hipErrorNotReady: return "device not ready";
        case hipErrorPeerAccessAlreadyEnabled: return "peer access is already enabled";
        case hipErrorPeerAccessNotEnabled: return "peer access has not been enabled";
        case hipErrorLaunchFailure: return "kernel failed (q4emu: see q4emu::last_message())";
        case hipErrorStreamCaptureUnsupported: return "operation not permitted when stream is capturing";
        case hipErrorStreamCaptureInvalidated: return "operation failed due to a previous error during capture";
    }
    return "unknown error";
}

inline hipError_t hipGetLastError() {
    const hipError_t e   = q4emu::last_error();
    q4emu::last_error() = hipSuccess;
    return e;
}

inline hipError_t hipPeekAtLastError() {
    return q4emu::last_error();
}

// devices

inline hipError_t hipGetDeviceCount(int * n) {
    *n = q4emu::n_devices();
    return hipSuccess;
}

inline hipError_t hipSetDevice(int d) {
    if (d < 0 || d >= q4emu::n_devices()) {
        return q4emu::set_error(hipErrorInvalidDevice);
    }
    q4emu::tl_device = d;
    return hipSuccess;
}

inline hipError_t hipGetDevice(int * d) {
    *d = q4emu::tl_device;
    return hipSuccess;
}

inline hipError_t hipGetDeviceProperties(hipDeviceProp_t * p, int d) {
    if (d < 0 || d >= q4emu::n_devices()) {
        return q4emu::set_error(hipErrorInvalidDevice);
    }
    *p = hipDeviceProp_t{};
    std::snprintf(p->name, sizeof(p->name), "q4emu %d (CPU emulation, warp %d)", d, Q4_EMU_WARP);
    std::snprintf(p->gcnArchName, sizeof(p->gcnArchName), "emu%d", Q4_EMU_WARP);
    p->warpSize            = Q4_EMU_WARP;
    p->multiProcessorCount = q4emu::processors;
    p->sharedMemPerBlock   = 65536;
    p->totalGlobalMem      = q4emu::device_mem();
    p->integrated          = 1;
    p->maxThreadsPerBlock  = 1024;
    p->canMapHostMemory    = 1;
    p->pciBusID            = d;
    return hipSuccess;
}

inline hipError_t hipDeviceSynchronize() {
    return q4emu::last_error();
}

inline hipError_t hipDeviceCanAccessPeer(int * can, int d, int peer) {
    const int n = q4emu::n_devices();
    if (d < 0 || d >= n || peer < 0 || peer >= n) {
        return q4emu::set_error(hipErrorInvalidDevice);
    }
    *can = d != peer ? 1 : 0;
    return hipSuccess;
}

inline hipError_t hipDeviceEnablePeerAccess(int peer, unsigned) {
    const bool ok = peer >= 0 && peer < q4emu::n_devices() && peer != q4emu::tl_device;
    return ok ? hipSuccess : q4emu::set_error(hipErrorInvalidDevice);
}
inline hipError_t hipDeviceDisablePeerAccess(int peer) {
    const bool ok = peer >= 0 && peer < q4emu::n_devices() && peer != q4emu::tl_device;
    return ok ? hipSuccess : q4emu::set_error(hipErrorInvalidDevice);
}

// memory: device pointers are host pointers

// 256-byte aligned like device memory, and exactly n bytes, so that AddressSanitizer sees an access past the end
inline hipError_t hipMalloc(void ** p, size_t n) {
    *p                   = nullptr;
    q4emu::mem_book & b  = q4emu::book();
    const int         d  = q4emu::tl_device;
    {
        std::lock_guard<std::mutex> lk(b.m);
        if (b.used[d] + n > q4emu::device_mem()) {
            return q4emu::set_error(hipErrorOutOfMemory);
        }
        *p = ::operator new(n ? n : 1, std::align_val_t{256}, std::nothrow);
        if (!*p) {
            return q4emu::set_error(hipErrorOutOfMemory);
        }
        b.used[d] += n;
        b.blocks.emplace_back(*p, d, n);
    }
    return hipSuccess;
}

inline hipError_t hipFree(void * p) {
    if (p == nullptr) {
        return hipSuccess;
    }
    q4emu::mem_book & b = q4emu::book();
    {
        std::lock_guard<std::mutex> lk(b.m);
        for (size_t i = 0; i < b.blocks.size(); ++i) {
            if (std::get<0>(b.blocks[i]) == p) {
                b.used[std::get<1>(b.blocks[i])] -= std::get<2>(b.blocks[i]);
                b.blocks[i] = b.blocks.back();
                b.blocks.pop_back();
                ::operator delete(p, std::align_val_t{256});
                return hipSuccess;
            }
        }
    }
    return q4emu::set_error(hipErrorInvalidValue);
}

inline hipError_t hipMemGetInfo(size_t * free_bytes, size_t * total_bytes) {
    q4emu::mem_book &           b = q4emu::book();
    std::lock_guard<std::mutex> lk(b.m);
    *total_bytes = q4emu::device_mem();
    *free_bytes  = *total_bytes - b.used[q4emu::tl_device];
    return hipSuccess;
}

// pinned host memory (not counted as device memory); mapped memory is its own device pointer
inline hipError_t hipHostMalloc(void ** p, size_t n, unsigned) {
    *p = ::operator new(n ? n : 1, std::align_val_t{256}, std::nothrow);
    if (!*p) {
        return q4emu::set_error(hipErrorOutOfMemory);
    }
    return hipSuccess;
}

inline hipError_t hipHostFree(void * p) {
    ::operator delete(p, std::align_val_t{256});
    return hipSuccess;
}

inline hipError_t hipHostGetDevicePointer(void ** d, void * h, unsigned) {
    *d = h;
    return hipSuccess;
}

inline hipError_t hipHostRegister(void *, size_t, unsigned) {
    return hipSuccess;
}

inline hipError_t hipHostUnregister(void *) {
    return hipSuccess;
}

// copies and fills: synchronous, or recorded while the stream is captured

inline hipError_t hipMemcpy(void * d, const void * s, size_t n, hipMemcpyKind) {
    if (n) {
        std::memmove(d, s, n);
    }
    return hipSuccess;
}

inline hipError_t hipMemcpyAsync(void * d, const void * s, size_t n, hipMemcpyKind k, hipStream_t st) {
    if (auto * c = q4emu::capture_of(st)) {
        c->push_back([d, s, n] {
            if (n) {
                std::memmove(d, s, n);
            }
        });
        return hipSuccess;
    }
    return hipMemcpy(d, s, n, k);
}

inline hipError_t hipMemcpyPeer(void * d, int, const void * s, int, size_t n) {
    return hipMemcpy(d, s, n, hipMemcpyDeviceToDevice);
}

inline hipError_t hipMemcpyPeerAsync(void * d, int, const void * s, int, size_t n, hipStream_t st) {
    return hipMemcpyAsync(d, s, n, hipMemcpyDeviceToDevice, st);
}

inline hipError_t hipMemset(void * d, int v, size_t n) {
    std::memset(d, v, n);
    return hipSuccess;
}

inline hipError_t hipMemsetAsync(void * d, int v, size_t n, hipStream_t st) {
    if (auto * c = q4emu::capture_of(st)) {
        c->push_back([d, v, n] { std::memset(d, v, n); });
        return hipSuccess;
    }
    return hipMemset(d, v, n);
}

// streams

inline hipError_t hipStreamCreateWithFlags(hipStream_t * s, unsigned flags) {
    *s           = new q4emu_stream_();
    (*s)->device = q4emu::tl_device;
    (*s)->flags  = flags;
    return hipSuccess;
}

inline hipError_t hipStreamCreate(hipStream_t * s) {
    return hipStreamCreateWithFlags(s, hipStreamDefault);
}

inline hipError_t hipStreamDestroy(hipStream_t s) {
    if (s != nullptr) {
        delete s->capture;
    }
    delete s;
    return hipSuccess;
}

inline hipError_t hipStreamSynchronize(hipStream_t s) {
    if (q4emu::capture_of(s)) {
        return q4emu::set_error(hipErrorStreamCaptureUnsupported);
    }
    return q4emu::last_error();
}

// work is finished when it is issued (polling a stream or an event never waits)
inline hipError_t hipStreamQuery(hipStream_t s) {
    if (q4emu::capture_of(s)) {
        return q4emu::set_error(hipErrorStreamCaptureUnsupported);
    }
    return hipSuccess;
}

inline hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) {
    return hipSuccess;
}

// events

inline hipError_t hipEventCreateWithFlags(hipEvent_t * e, unsigned flags) {
    *e          = new q4emu_event_();
    (*e)->flags = flags;
    return hipSuccess;
}

// The subset of hipFuncAttributes the engine reads (q4g_check_kernel of q4_gpu.h): every kernel runs the largest
// work-group the kernel rules allow, with the strictest target's group-local memory.
struct hipFuncAttributes {
    int    maxThreadsPerBlock;
    int    numRegs;
    size_t sharedSizeBytes;
    size_t localSizeBytes;
    int    maxDynamicSharedSizeBytes;
};

inline hipError_t hipFuncGetAttributes(hipFuncAttributes * a, const void * kernel) {
    if (kernel == nullptr) {
        return q4emu::set_error(hipErrorInvalidValue);
    }
    *a                           = hipFuncAttributes{};
    a->maxThreadsPerBlock        = 512;  // Q4_NT_MAX
    a->maxDynamicSharedSizeBytes = 48 * 1024;
    return hipSuccess;
}

inline hipError_t hipEventCreate(hipEvent_t * e) {
    return hipEventCreateWithFlags(e, hipEventDefault);
}

inline hipError_t hipEventDestroy(hipEvent_t e) {
    delete e;
    return hipSuccess;
}

inline hipError_t hipEventRecord(hipEvent_t e, hipStream_t s = nullptr) {
    auto now = [e] {
        e->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    if (auto * c = q4emu::capture_of(s)) {
        c->push_back(now);
        return hipSuccess;
    }
    now();
    return hipSuccess;
}

inline hipError_t hipEventQuery(hipEvent_t) {
    return hipSuccess;
}

inline hipError_t hipEventSynchronize(hipEvent_t) {
    return hipSuccess;
}

inline hipError_t hipEventElapsedTime(float * ms, hipEvent_t a, hipEvent_t b) {
    if ((a->flags | b->flags) & hipEventDisableTiming) {
        return q4emu::set_error(hipErrorInvalidHandle);
    }
    *ms = (float) (b->ms - a->ms);
    return hipSuccess;
}

// graphs: stream capture records, the launch replays

inline hipError_t hipStreamBeginCapture(hipStream_t s, hipStreamCaptureMode) {
    if (s == nullptr || s->capture != nullptr) {
        return q4emu::set_error(s == nullptr ? hipErrorStreamCaptureUnsupported : hipErrorIllegalState);
    }
    s->capture = new std::vector<std::function<void()>>();
    return hipSuccess;
}

inline hipError_t hipStreamEndCapture(hipStream_t s, hipGraph_t * g) {
    if (s == nullptr || s->capture == nullptr) {
        return q4emu::set_error(hipErrorIllegalState);
    }
    *g          = new q4emu_graph_{ std::move(*s->capture) };
    delete s->capture;
    s->capture = nullptr;
    return hipSuccess;
}

inline hipError_t hipStreamIsCapturing(hipStream_t s, hipStreamCaptureStatus * st) {
    *st = q4emu::capture_of(s) ? hipStreamCaptureStatusActive : hipStreamCaptureStatusNone;
    return hipSuccess;
}

inline hipError_t hipGraphInstantiate(hipGraphExec_t * x, hipGraph_t g, hipGraphNode_t *, char *, size_t) {
    *x = new q4emu_graph_exec_{ g->nodes };
    return hipSuccess;
}

inline hipError_t hipGraphLaunch(hipGraphExec_t x, hipStream_t s) {
    if (auto * c = q4emu::capture_of(s)) {  // a graph launched into a capture becomes part of it
        c->insert(c->end(), x->nodes.begin(), x->nodes.end());
        return hipSuccess;
    }
    for (const auto & node : x->nodes) {
        node();
    }
    return q4emu::last_error();
}

inline hipError_t hipGraphExecDestroy(hipGraphExec_t x) {
    delete x;
    return hipSuccess;
}

inline hipError_t hipGraphDestroy(hipGraph_t g) {
    delete g;
    return hipSuccess;
}

// ----------------------------------------------------------------------------------------------------------------
// launches

namespace q4emu {

constexpr size_t   max_dynamic_smem  = 48 * 1024;  // the CUDA default without an opt-in; the strictest target
constexpr unsigned max_block_threads = 512;        // Q4_NT_MAX of q4_gpu.h (rule R4)

template <class... KArgs, class... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, hipStream_t stream, Args &&... args) {
    if (auto * c = capture_of(stream)) {  // captured: run when the graph is launched, with these argument values
        std::tuple<std::decay_t<KArgs>...> targs(std::forward<Args>(args)...);
        c->push_back([kernel, grid, block, smem, targs] {
            std::apply([&](const auto &... a) { launch(kernel, grid, block, smem, nullptr, a...); }, targs);
        });
        return;
    }
    std::lock_guard<std::mutex> launch_lock(launch_mutex());
    auto bad = [&](const std::string & why) {
        last_message_ref() = why;
        set_error(hipErrorInvalidConfiguration);
    };
    if (block.y != 1 || block.z != 1 || block.x == 0 || block.x % 64 != 0 || block.x > max_block_threads) {
        return bad("block (" + std::to_string(block.x) + "," + std::to_string(block.y) + "," +
                   std::to_string(block.z) +
                   "): the kernel rules want 1-D blocks of 64 to 512 threads (Q4_NT_MAX), a multiple of 64");
    }
    if (grid.x == 0 || grid.y == 0 || grid.z == 0 || grid.y > 65535 || grid.z > 65535) {
        return bad("grid out of range");
    }
    if (smem > max_dynamic_smem) {
        return bad("dynamic shared memory " + std::to_string(smem) + " bytes > 48 KiB");
    }
    std::tuple<std::decay_t<KArgs>...> targs(std::forward<Args>(args)...);
    const std::function<void()>        body = [&] { std::apply(kernel, targs); };
    std::vector<unsigned char>         dsmem(smem + 48, (unsigned char) 0xa5);
    unsigned char * const              dsmem_aligned =
        reinterpret_cast<unsigned char *>((reinterpret_cast<uintptr_t>(dsmem.data()) + 31) & ~(uintptr_t) 15);
    block_engine eng;
    eng.local = dsmem_aligned;
    eng.local_size = smem;
    std::fill_n(eng.local, smem, (unsigned char) 0xff);
    eng.init(block.x, use_threads());
    const uint64_t n_blocks = (uint64_t) grid.x * grid.y * grid.z;
    auto block_index = [&](uint64_t b) {
        return uint3{(unsigned) (b % grid.x), (unsigned) (b / grid.x % grid.y),
                     (unsigned) (b / ((uint64_t) grid.x * grid.y))};
    };

    if (eng.threads) {
        auto worker = [&](unsigned tid) {
            tl_engine = &eng;
            tl_dsmem  = dsmem_aligned;
            threadIdx = uint3{tid, 0, 0};
            blockDim  = block;
            gridDim   = grid;
            for (uint64_t b = 0; b < n_blocks; ++b) {
                blockIdx = block_index(b);
                try {
                    body();
                } catch (const kernel_abort &) {
                }
                eng.thread_done();
                eng.end_block(dsmem);
                std::lock_guard<std::mutex> lk(eng.m);
                if (eng.failed) {
                    break;  // every thread sees the flag after the same end-of-block rendezvous
                }
            }
            tl_engine = nullptr;
            tl_dsmem  = nullptr;
        };
        std::vector<std::thread> pool;
        pool.reserve(block.x);
        for (unsigned t = 0; t < block.x; ++t) {
            pool.emplace_back(worker, t);
        }
        for (auto & th : pool) {
            th.join();
        }
    } else {
#if defined(_WIN32)
        std::vector<std::unique_ptr<char[]>> stacks;
#else
        auto & stacks = fiber_stacks(block.x);
#endif
        tl_engine     = &eng;
        tl_dsmem      = dsmem_aligned;
        tl_body       = &body;
        blockDim      = block;
        gridDim       = grid;
        for (uint64_t b = 0; b < n_blocks && !eng.failed; ++b) {
            blockIdx = block_index(b);
            eng.reset_block();
            eng.run_block_fibers(stacks, fiber_stack_size());
            eng.reset_local(dsmem);
        }
        tl_engine = nullptr;
        tl_dsmem  = nullptr;
        tl_body   = nullptr;
        threadIdx = blockIdx = uint3{};
    }
    if (eng.failed) {
        last_message_ref() = eng.message;
        set_error(hipErrorLaunchFailure);
    }
}

}  // namespace q4emu

#define hipLaunchKernelGGL(kernel, grid, block, smem, stream, ...) \
    q4emu::launch((kernel), dim3(grid), dim3(block), (size_t) (smem), (stream), __VA_ARGS__)

#define HIP_DYNAMIC_SHARED(type, name) type * name = reinterpret_cast<type *>(q4emu::dyn_smem())
