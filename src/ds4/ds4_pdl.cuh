// src/ds4/ds4_pdl.cuh - programmatic dependent launch (compute capability 9.0 on): a kernel launched with pdl_launch
// may be put on the device while the kernel before it in its stream still runs - its blocks wait in pdl_wait() until
// that kernel has ended and its writes are visible - so the launch's own latency hides behind the previous kernel
// instead of sitting between the two.  Every kernel pdl_launch starts calls pdl_wait() before it touches memory a
// kernel before it wrote or reads; pdl_trigger() (right after the wait) lets the next one be put on the device in turn.
// One kernel at most waits behind a running one.  A kernel that waits for a flag another stream, device or the host
// sets triggers only once that wait is over (or not at all): the blocks of the kernel behind it would otherwise sit on
// the multiprocessors while it spins, and the kernel that sets its flag on another stream of the same device could
// find none free - a deadlock (the prompt path's all-reduces).  Elsewhere (older GPUs, HIP, DS4_PDL=0): a plain
// launch, and the two calls do nothing.  The arithmetic is untouched: the same kernels in the same order.
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace maya::ds4 {

__device__ __forceinline__ void pdl_wait() {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

/// Whether the current device takes programmatic launches: compute capability 9.0 or later, unless DS4_PDL=0.
/// (MAYA_DS4_IQ_ONLY: ds4_iq.cu built into another engine without the rest of maya-ds4 - maya-mm3 and its tests: their
/// launches as before)
#if defined(MAYA_DS4_IQ_ONLY)
inline bool pdl_on() { return false; }
#else
bool pdl_on();
#endif

#if !defined(MAYA_DS4_IQ_ONLY)
// MAYA_DS4_GRAPHS=1 (opt-in, off by default): a decode window's whole submission sequence - every kernel, copy and
// event of forward_serial's span - captured once per (conversation, shape) bucket into a CUDA graph and replayed as
// one cudaGraphLaunch, the per-launch host cost and its load sensitivity gone (docs/SETTINGS.md).  The window's
// varying parameters (RoPE positions, the routing mailbox's ring slot and sequence, the sparse attention's row
// counts, the indexer's lengths) are re-fed every replay by re-running the same host path with the launches
// suppressed - the fill pass, below: every launch journals its parameters as the kernel takes them, the same code
// recomputing the window's values, so nothing is ever re-derived elsewhere.  A capture matches its journal's entries
// to the graph's kernel nodes by their parameters (a site the hooks do not cover leaves an orphan node and disarms);
// a fill then re-feeds the dynamic sites' nodes (cudaGraphExecKernelNodeSetParams) and requires every static site to
// journal the values the capture saw - any drift, and graphs disarm for the run.  The same kernels in the same order
// with the same values: the replay's outputs are the eager path's, bit for bit.  Nothing here runs in the default
// build's default mode: the hooks cost one thread-local read a launch.
namespace graphs {

enum class Mode : int { kEager = 0, kCapture, kFill };

// the hooks' thread state: the model sets the mode (and the journal the hooks append to) around a window's traversal
inline thread_local Mode t_mode = Mode::kEager;
inline thread_local void* t_journal = nullptr;   // Journal* (ds4_kernels.cu); untyped: this header stays lean
inline thread_local bool t_dyn = false;          // a dynamic site's wrapper is on the stack (Dyn, below)

constexpr int kMaxArgs = 24;   // the most parameters a journaled kernel takes (route_publish_kernel's 18)

// one journaled launch: its kernel, grid, block, shared memory, and its parameters as the kernel takes them (their
// bytes at a journal's arena offset).  ds4_model.cu owns the journals and reads the entries back; ds4_kernels.cu
// fills them (note, below).  The kernel is its function pointer (cudaKernelNodeParams::func's own type): the launch
// sites' template instantiations convert to it, as every kernelParams user converts theirs
struct Entry {
    void (*k)() = nullptr;      // the kernel (a launch site's function, its template instantiation)
    dim3 grid{}, block{};
    size_t smem = 0;
    int n = 0;                 // its parameters
    unsigned short sz[kMaxArgs] = {};
    bool dyn = false;          // a dynamic site's (Dyn): its node is re-fed every replay
    uint32_t at = 0;           // its parameters' bytes, at the journal's arena offset
};

struct Journal {
    std::vector<Entry> e;
    std::vector<unsigned char> a;
    bool bad = false;   // a launch the journal cannot hold: the capture disarms (never silently wrong)
    void clear() {
        e.clear();
        a.clear();
        bad = false;
    }
};

/// Journals one launch (its kernel, grid, block, shared memory and its parameters as the kernel takes them, P...) and
/// tells whether the launch is suppressed: true only in a fill pass - the graph replays it - ; a capture journals and
/// lets the launch through into the stream capture.  ds4_kernels.cu.
bool note(void (*kernel)(), dim3 grid, dim3 block, size_t smem, int n, const unsigned short* sizes,
          void* const* vals);

/// A dynamic site's wrapper scope: the launches it makes are journaled as dynamic (their nodes re-fed every replay).
/// Everything whose parameters carry the window's position, its ring-slot and sequence, a row count or a length; the
/// rest stay unmarked and must journal the same values every replay of the bucket (the fill checks, and disarms).
struct Dyn {
    bool save;
    Dyn() : save(t_dyn) {
        if (t_mode != Mode::kEager) t_dyn = true;
    }
    ~Dyn() { t_dyn = save; }
};

namespace detail {
// the offsets of the staging slots: argument i's own 32-aligned slot, its size rounded up, the buffer 32-aligned
template <typename... P, size_t... I>
constexpr auto slot_offsets(std::index_sequence<I...>) {
    const size_t s[] = {((sizeof(P) + 31) / 32 * 32)...};
    std::array<size_t, sizeof...(I)> o{};
    size_t acc = 0;
    for (size_t i = 0; i < sizeof...(I); ++i) {
        o[i] = acc;
        acc += s[i];
    }
    return std::make_pair(o, acc);   // (offsets, total bytes)
}
// one argument into its slot: the kernel's own view of it, the bytes the driver copies from - padding and unset
// tails included, whatever they carry (the kernels read only what their counts say, so those bytes are inert).  A
// capture launches from these very bytes and journals them: the node it bakes and the journal's entry agree by
// construction, whatever the caller's objects carried
template <size_t, typename P, typename A>
inline void* stage(void* slot, A&& a) {
    const P v = (P) std::forward<A>(a);
    std::memcpy(slot, &v, sizeof(P));
    return slot;
}
// every argument staged, then the journal and (a capture) the launch from the same bytes
template <typename... P, size_t... I, typename... A>
inline bool staged(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, std::index_sequence<I...>,
                   A&&... args) {
    constexpr auto kOff = slot_offsets<P...>(std::index_sequence<I...>{});
    alignas(32) unsigned char buf[kOff.second + 32];
    void* vp[] = {stage<I, P>(buf + kOff.first[I], std::forward<A>(args))...};
    const unsigned short sz[] = {(unsigned short) sizeof(P)...};
    if (note(reinterpret_cast<void (*)()>(kernel), grid, block, smem, (int) sizeof...(P), sz, vp))
        return true;   // (the fill suppresses the launch: the graph replays it)
    // a capture: the launch itself from the staged bytes, so the node the capture bakes holds exactly what the
    // journal took (on a compute-capability 9.0 device this plain launch drops the eager path's PDL attribute:
    // a scheduling property, never the arithmetic)
    (void) cudaLaunchKernel(reinterpret_cast<const void*>(kernel), grid, block, (void**) vp, smem, s);
    return true;
}
}  // namespace detail

template <typename... P, typename... A>
inline bool hook(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A&&... args) {
    // true: the launch is done - a fill suppressed it, a capture launched it from the staged bytes; false: eager
    if constexpr (sizeof...(P) > 0) {
        return detail::staged<P...>(kernel, grid, block, smem, s, std::index_sequence_for<P...>{},
                                    std::forward<A>(args)...);
    } else if (note(reinterpret_cast<void (*)()>(kernel), grid, block, smem, 0, nullptr, nullptr))
        return true;
    (void) s;
    return false;
}

}  // namespace graphs
#endif  // !MAYA_DS4_IQ_ONLY

template <typename... P, typename... A>
inline void pdl_launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A&&... args) {
#if !defined(MAYA_DS4_IQ_ONLY)
    if (graphs::t_mode != graphs::Mode::kEager && graphs::hook(kernel, grid, block, smem, s, args...)) return;
#endif
#if !defined(MAYA_USE_HIP)
    if (pdl_on()) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = s;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, std::forward<A>(args)...);
        return;
    }
#endif
    kernel<<<grid, block, smem, s>>>(std::forward<A>(args)...);
}

#if !defined(MAYA_DS4_IQ_ONLY)
/// pdl_launch for a plain launch site (the kernel without pdl_wait / pdl_trigger: launching it with the PDL attribute
/// would be wrong): the same graphs hook, the same launch.  An error left to the site's own check, as its plain
/// launch left it.
template <typename... P, typename... A>
inline void raw_launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A&&... args) {
    if (graphs::t_mode != graphs::Mode::kEager && graphs::hook(kernel, grid, block, smem, s, args...)) return;
    kernel<<<grid, block, smem, s>>>(std::forward<A>(args)...);
}
#endif  // !MAYA_DS4_IQ_ONLY

}  // namespace maya::ds4

// a block's barrier after shared values set by its first threads and read by all, where nothing else stands between
// (sparse_attn_packed_kernel's m_run_s / den_s for a row of no candidates): on Intel the other warps otherwise read
// shared memory before those threads write it (measured: NaN in kv pack's "empty rows" case, 7 of 20 runs).  CUDA and
// HIP: nothing, as before.
#if defined(MAYA_USE_SYCL)
#define DS4_INIT_SYNC() __syncthreads()
#else
#define DS4_INIT_SYNC() ((void) 0)
#endif

// xfer_put_kernel's fence before its block count (a TP 2 all-reduce's put into host-mapped rows): CUDA and HIP every
// thread's own system fence, as before; on Intel the block's barrier first and one system fence by its first thread,
// which orders the block's stores (the barrier) and pushes them out (the fence) - every thread's own was one system
// fence each of 256 a block. A trial: TP 2's puts took 0.40 ms each under MAYA_SYCL_PROF=2
#if defined(MAYA_USE_SYCL)
#define DS4_PUT_FENCE() do { __syncthreads(); if (threadIdx.x == 0) __threadfence_system(); } while (0)
#else
#define DS4_PUT_FENCE() __threadfence_system()
#endif
