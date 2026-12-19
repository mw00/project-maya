// Project Maya - qwen4moe
//
// metal/q4m_ctx.mm - the Metal device context (metal/q4m_ctx.h; docs/qwen4moe/GPU_DESIGN.md 3.2, 3.8, 5.7): the
// device and its checks, the kernel library, memory by GPU and CPU address, the two queues, copies, fills, events and
// the launch of one kernel. Objective-C++ with ARC.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "q4m_ctx.h"

#include "q4_gguf.h"  // q4::error
#include "q4m_args.h"
#include "q4m_structs.h"

#include <IOKit/IOKitLib.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace {

[[noreturn]] void ctx_fail(const std::string & what) {
    throw q4::error("metal: " + what);
}

std::string ns_err(NSError * e) {
    return e != nil ? std::string(e.localizedDescription.UTF8String) : std::string("unknown error");
}

// One allocation: the buffer, its GPU address (what kernels hold) and its CPU address (contents).
struct mem_block {
    id<MTLBuffer> buf;
    uint64_t      gpu  = 0;
    uint8_t *     cpu  = nullptr;
    size_t        n    = 0;
    q4_mem        kind = q4_mem::device;
};

// The GPU cores of the first AGX accelerator in the I/O registry (Metal does not report them); 0 when not found.
int gpu_cores() {
    int           cores = 0;
    io_iterator_t it    = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) != KERN_SUCCESS) {
        return 0;
    }
    for (io_object_t s = IOIteratorNext(it); s != 0 && cores == 0; s = IOIteratorNext(it)) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(s, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (v != nullptr) {
            if (CFGetTypeID(v) == CFNumberGetTypeID()) {
                CFNumberGetValue((CFNumberRef) v, kCFNumberIntType, &cores);
            }
            CFRelease(v);
        }
        IOObjectRelease(s);
    }
    IOObjectRelease(it);
    return cores;
}

// "apple9" for the newest Apple family the device supports (Apple7 at least: the constructor checks)
std::string family_name(id<MTLDevice> d) {
    if ([d supportsFamily:MTLGPUFamilyApple10]) {
        return "apple10";
    }
    if ([d supportsFamily:MTLGPUFamilyApple9]) {
        return "apple9";
    }
    if ([d supportsFamily:MTLGPUFamilyApple8]) {
        return "apple8";
    }
    return "apple7";
}

std::string library_source() {
    if (const char * path = std::getenv("MAYA_Q4_METAL_SRC"); path != nullptr && *path != '\0') {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            ctx_fail(std::string("MAYA_Q4_METAL_SRC: cannot read ") + path);
        }
        return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    return q4m_kernels_src;
}

// Metal Shading Language 4.1 by its value, so the file builds with the macOS 26 SDK too (GitHub's macos-latest
// runners), which lacks MTLLanguageVersion4_1; the constructor refuses macOS before 27 at run time.
constexpr MTLLanguageVersion k_msl_4_1 = (MTLLanguageVersion) ((4 << 16) + 1);
#if defined(__MAC_27_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_27_0
static_assert(k_msl_4_1 == MTLLanguageVersion4_1, "MTLLanguageVersion4_1 is (4 << 16) + 1");
#endif

constexpr size_t k_stage_bytes = (size_t) 16 << 20;  // the staging ring of pageable uploads
constexpr size_t k_args_bytes  = (size_t) 4 << 20;   // the ring of argument structs above setBytes' 4 KiB
constexpr size_t k_set_bytes   = 4096;               // setBytes' limit
// A queue's work goes to the GPU in pieces, so the GPU starts while the host encodes the rest of a step: the open
// command buffer is committed at the first barrier after MAYA_Q4M_COMMIT dispatches (default k_piece_first; 0: one
// command buffer until the queue drains, as before) once the queue has drained, and each later piece takes
// k_piece_grow times the dispatches of the one before (up to k_piece_max). A fence orders a piece before the command
// buffer after it, in the barrier's place: a wait for the queue's shared event there costs the GPU tens of
// microseconds a command buffer.
constexpr uint32_t k_piece_first = 16;
constexpr uint32_t k_piece_grow  = 4;
constexpr uint32_t k_piece_max   = 1024;

// MAYA_Q4M_COMMIT, read once at the context's start: the first piece's dispatches, 0 for none
uint32_t piece_first_env() {
    const char * e = std::getenv("MAYA_Q4M_COMMIT");
    if (e == nullptr || *e == '\0') {
        return k_piece_first;
    }
    char *              end = nullptr;
    const unsigned long n   = std::strtoul(e, &end, 10);
    if (*end != '\0' || *e == '-' || n > (1ul << 20)) {
        ctx_fail(std::string("MAYA_Q4M_COMMIT=") + e + ": a whole number of dispatches up to 1048576 is needed " +
                 "(0: one command buffer a step)");
    }
    return (uint32_t) n;
}

}  // namespace

struct q4m_ops_base::impl {
    id<MTLDevice>        dev;
    id<MTLLibrary>       lib;
    id<MTLResidencySet>  resident;
    q4_dev_info          di;
    uint64_t             n_launches = 0, n_barriers = 0;
    uint32_t             piece_first = 0;  // MAYA_Q4M_COMMIT
    // MAYA_Q4M_BARRIERS=0: a barrier between every two launches, whatever they name (q4m_ctx.h, "Order"); read once,
    // when the backend starts
    bool serial = [] {
        const char * e = std::getenv("MAYA_Q4M_BARRIERS");
        return e != nullptr && *e != '\0' && std::atoi(e) == 0;
    }();
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso;

    // Q4_PROF=1 (as on SYCL): every dispatch in a command buffer of its own, waited for, and its GPU time added to its
    // kernel's line; the table is printed when the context ends. Slow: for finding where a step's time goes.
    bool prof = [] {
        const char * e = std::getenv("Q4_PROF");
        return e != nullptr && std::atoi(e) != 0;
    }();
    struct prof_line {
        double   s     = 0.0;
        uint64_t calls = 0;
    };
    std::unordered_map<std::string, prof_line> prof_by;
    // Q4_PROF=2: the host's side only (the work runs as without it): seconds in launch (encoding), in waits for the
    // GPU (drains), and the command buffers committed
    bool     prof_host = [] {
        const char * e = std::getenv("Q4_PROF");
        return e != nullptr && std::atoi(e) == 2;
    }();
    double   host_launch_s = 0.0, host_wait_s = 0.0;
    uint64_t n_commits = 0, n_drains = 0;

    // map_host on (MAYA_Q4M_NOCOPY unset or not 0)
    bool map_on = [] {
        const char * e = std::getenv("MAYA_Q4M_NOCOPY");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();

    // allocations by GPU address and by CPU address (pinned memory is passed around by its CPU address); a buffer of
    // map_host is kept by the GPU address map_host returned, with the bytes asked for (its own buffer is whole pages)
    std::map<uint64_t, mem_block> by_gpu;
    std::map<uint64_t, uint64_t>  cpu_to_gpu;
    bool                          resident_dirty = false;

    struct queue_state {
        id<MTLCommandQueue>          q;
        id<MTLSharedEvent>           ev;            // each committed command buffer signals the next value
        uint64_t                     committed = 0;  // the value the last committed command buffer signals
        id<MTLCommandBuffer>         cb;            // open command buffer, or nil
        id<MTLComputeCommandEncoder> enc;           // open encoder on cb, or nil
        id<MTLCommandBuffer>         last;          // the last committed one
        std::vector<id<MTLCommandBuffer>> unchecked;  // committed before last and not yet checked for an error
        id<MTLFence>                 fence;         // updated at the end of a piece, waited for after it
        bool                         after_piece = false;  // last is a piece: ev does not cover it yet
        uint32_t                     n_open = 0;    // dispatches encoded on cb
        uint32_t                     piece  = 0;    // the dispatches cb takes before it is committed
        std::vector<std::pair<id<MTLSharedEvent>, uint64_t>> waits;  // to encode at the start of the next one
        std::vector<std::pair<id<MTLSharedEvent>, uint64_t>> cb_waits;  // the other queue's values cb waits for
        mem_block                    args;          // the ring of large argument structs
        size_t                       args_pos = 0;
        // the launches encoded since the last barrier (or since the encoder began): the ranges they named, whether
        // one of them writes, whether one named nothing
        std::vector<q4m_access::span> pend;
        bool                          pend_write   = false;
        bool                          pend_all     = false;
        bool                          pend_weights = false;  // one of them reads weight rows it does not name
    };
    queue_state qs[q4_n_queues];

    mem_block stage;  // pinned ring of pageable uploads (shared by both queues)
    size_t    stage_pos = 0;

    struct event_rec {
        int      queue = 0;
        uint64_t value = 0;
    };
    std::unordered_map<int, event_rec> events;
    int                                next_event = 1;

    // the first failed command buffer, reported by the next call that checks; set on the host thread and by the
    // command buffers' completion handlers (a Metal thread), so under err_mu
    std::mutex  err_mu;
    std::string async_error;

    queue_state & q(const q4_launch & l) {
        if (l.dev != 0) {
            ctx_fail("device " + std::to_string(l.dev) + ": a Mac has one GPU (device 0)");
        }
        if (l.queue < 0 || l.queue >= q4_n_queues) {
            ctx_fail("queue " + std::to_string(l.queue) + " out of range");
        }
        return qs[l.queue];
    }

    void note_error(const std::string & e) {
        std::lock_guard<std::mutex> g(err_mu);
        if (async_error.empty()) {
            async_error = e;
        }
    }

    void check_async() {
        std::string e;
        {
            std::lock_guard<std::mutex> g(err_mu);
            e.swap(async_error);
        }
        if (!e.empty()) {
            ctx_fail(e);
        }
    }

    void commit_residency() {
        if (resident_dirty) {
            [resident commit];
            [resident requestResidency];
            resident_dirty = false;
        }
    }

    mem_block make_block(size_t n, q4_mem kind) {
        mem_block b;
        b.buf = [dev newBufferWithLength:n
                                  options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (b.buf == nil) {
            return b;
        }
        b.gpu  = b.buf.gpuAddress;
        b.cpu  = static_cast<uint8_t *>(b.buf.contents);
        b.n    = n;
        b.kind = kind;
        [resident addAllocation:b.buf];
        resident_dirty = true;
        return b;
    }

    // The allocation holding GPU address a (any byte of it), or nullptr.
    const mem_block * find_gpu(uint64_t a) const {
        auto it = by_gpu.upper_bound(a);
        if (it == by_gpu.begin()) {
            return nullptr;
        }
        --it;
        return a < it->first + it->second.n ? &it->second : nullptr;
    }
    // The pinned allocation holding CPU address a, or nullptr.
    const mem_block * find_cpu(uint64_t a) const {
        auto it = cpu_to_gpu.upper_bound(a);
        if (it == cpu_to_gpu.begin()) {
            return nullptr;
        }
        --it;
        const mem_block & b = by_gpu.at(it->second);
        return a < it->first + b.n ? &b : nullptr;
    }

    // Where p is, for a copy or a fill: the GPU address of device or pinned memory, else pageable host memory.
    struct where {
        const mem_block * blk = nullptr;
        uint64_t          gpu = 0;  // the GPU address of p (blk != nullptr)
        uint8_t *         cpu = nullptr;  // the CPU address of p
    };
    where locate(const void * p) const {
        const uint64_t a = (uint64_t) (uintptr_t) p;
        where          w;
        if (const mem_block * b = find_gpu(a); b != nullptr && b->kind == q4_mem::device) {
            w.blk = b;
            w.gpu = a;
            w.cpu = b->cpu + (a - b->gpu);
        } else if (const mem_block * c = find_cpu(a); c != nullptr) {
            w.blk = c;
            w.cpu = const_cast<uint8_t *>(static_cast<const uint8_t *>(p));
            w.gpu = c->gpu + (uint64_t) (w.cpu - c->cpu);
        } else {
            w.cpu = const_cast<uint8_t *>(static_cast<const uint8_t *>(p));
        }
        return w;
    }

    id<MTLComputeCommandEncoder> encoder(queue_state & s) {
        commit_residency();
        bool wait_fence = false;
        if (s.cb == nil) {
            s.cb = [s.q commandBufferWithUnretainedReferences];
            if (s.cb == nil) {
                ctx_fail("no command buffer");
            }
            // the queue's order: after the command buffer before this one (untracked buffers order nothing by
            // themselves; a piece by the fence, any other by the event), and after the events event_wait asked for
            if (s.after_piece) {
                wait_fence    = true;
                s.after_piece = false;
            } else if (s.committed > 0) {
                [s.cb encodeWaitForEvent:s.ev value:s.committed];
            }
            for (auto & w : s.waits) {
                [s.cb encodeWaitForEvent:w.first value:w.second];
            }
            s.cb_waits.swap(s.waits);
            s.waits.clear();
        }
        if (s.enc == nil) {
            s.enc = [s.cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (s.enc == nil) {
                ctx_fail("no compute encoder");
            }
            if (wait_fence) {
                [s.enc waitForFence:s.fence];
            }
        }
        return s.enc;
    }

    // Commit the open command buffer (signalling the queue's next event value); returns that value (or the last one).
    uint64_t commit(queue_state & s) {
        if (s.cb == nil) {
            // waits with no work after them still order what comes later, and a piece needs the event's next value
            // after it: encode them now
            if (!s.waits.empty() || s.after_piece) {
                encoder(s);
            } else {
                return s.committed;
            }
        }
        if (s.enc != nil) {
            [s.enc endEncoding];
            s.enc = nil;
        }
        pend_clear(s);  // the next command buffer starts after this one ends (its event wait)
        const uint64_t v = s.committed + 1;
        [s.cb encodeSignalEvent:s.ev value:v];
        // The other queue's values this command buffer waits for are waited for here, on the host, before it is
        // committed, so no command buffer waits for the other queue on the GPU: macOS's GPU watchdog fails one that
        // does when the wait is long (kIOGPUCommandBufferCallbackErrorTimeout; measured on the M4 Max: a wait for one
        // command buffer of 6.7 s fails, of 3.5 s passes), and the copy queue's PLE upload of a prompt step waits for
        // the whole step before it (about 7 s at 512 tokens: the second step of a 2,000-token prompt failed).
        // Every value event_wait names was committed by event_record, so it comes (a failed command buffer sets it).
        if (host_waits) {
            for (auto & w : s.cb_waits) {
                wait_value(w.first, w.second);
            }
        }
        s.cb_waits.clear();
        // A failed command buffer (the GPU watchdog's timeout, a fault) signals nothing: its error is noted, and the
        // value is set from here, so the queue's next command buffers and event_done's callers (q4_dev_wait) go on
        // and the next check reports the error, where they would otherwise wait for the value for ever.
        id<MTLSharedEvent> ev   = s.ev;
        impl *             self = this;
        [s.cb addCompletedHandler:^(id<MTLCommandBuffer> cb) {
          if (cb.status == MTLCommandBufferStatusError) {
              self->note_error("a command buffer failed: " + ns_err(cb.error));
              if (ev.signaledValue < v) {
                  ev.signaledValue = v;
              }
          }
        }];
        [s.cb commit];
        committed_cb(s);
        s.committed = v;
        return v;
    }

    // MAYA_Q4M_PREFILL_FIX=0: a command buffer waits for another queue's event on the GPU only (commit), as before
    // the fix, for measuring it against the other Metal changes; read once, at the start
    bool host_waits = [] {
        const char * e = std::getenv("MAYA_Q4M_PREFILL_FIX");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();

    // the host waits until ev reaches v: polled, first busily, then with sleeps (the GPU's work runs meanwhile)
    static void wait_value(id<MTLSharedEvent> ev, uint64_t v) {
        const auto t0 = std::chrono::steady_clock::now();
        while (ev.signaledValue < v) {
            const auto dt = std::chrono::steady_clock::now() - t0;
            if (dt > std::chrono::microseconds(50)) {
                std::this_thread::sleep_for(dt < std::chrono::milliseconds(2) ? std::chrono::microseconds(20)
                                                                               : std::chrono::microseconds(200));
            }
        }
    }

    // Commit the open command buffer as a piece of the work: no event value, the fence orders what follows it.
    void commit_piece(queue_state & s) {
        [s.enc updateFence:s.fence];
        [s.enc endEncoding];
        s.enc = nil;
        pend_clear(s);  // the next command buffer starts after this one ends (its fence wait)
        // the other queue's values it waits for: on the host, as in commit
        if (host_waits) {
            for (auto & w : s.cb_waits) {
                wait_value(w.first, w.second);
            }
        }
        s.cb_waits.clear();
        // A failed piece: its error is noted and the value of the commit after it (the first to signal one) is set,
        // as in commit, in case the command buffers after it wait on its fence for ever.
        id<MTLSharedEvent> ev   = s.ev;
        const uint64_t     v    = s.committed + 1;
        impl *             self = this;
        [s.cb addCompletedHandler:^(id<MTLCommandBuffer> cb) {
          if (cb.status == MTLCommandBufferStatusError) {
              self->note_error("a command buffer failed: " + ns_err(cb.error));
              if (ev.signaledValue < v) {
                  ev.signaledValue = v;
              }
          }
        }];
        [s.cb commit];
        committed_cb(s);
        s.after_piece = true;
    }

    void committed_cb(queue_state & s) {
        ++n_commits;
        if (s.last != nil) {
            s.unchecked.push_back(s.last);
            if (s.unchecked.size() >= 64) {  // a queue that has not drained for long: check the finished ones now
                size_t k = 0;
                while (k < s.unchecked.size() && s.unchecked[k].status >= MTLCommandBufferStatusCompleted) {
                    check_cb(s.unchecked[k++]);
                }
                s.unchecked.erase(s.unchecked.begin(), s.unchecked.begin() + (std::ptrdiff_t) k);
            }
        }
        s.last   = s.cb;
        s.cb     = nil;
        s.n_open = 0;
    }

    void check_cb(id<MTLCommandBuffer> cb) {
        if (cb != nil && cb.status == MTLCommandBufferStatusError) {
            note_error("a command buffer failed: " + ns_err(cb.error));
        }
    }

    void drain(queue_state & s) {
        commit(s);
        if (s.last != nil) {
            const auto t0 = std::chrono::steady_clock::now();
            [s.last waitUntilCompleted];
            host_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++n_drains;
            for (id<MTLCommandBuffer> c : s.unchecked) {  // before last on the queue: finished, or about to be
                [c waitUntilCompleted];
                check_cb(c);
            }
            s.unchecked.clear();
            check_cb(s.last);
            s.last = nil;
        }
        s.piece    = piece_first;  // the GPU is idle: the next step's first piece starts it soon
        s.args_pos = 0;
        check_async();
    }

    void drain_all() {
        for (auto & s : qs) {
            drain(s);
        }
        stage_pos = 0;
    }

    id<MTLComputePipelineState> pipeline(const char * name, int nt) {
        auto it = pso.find(name);
        if (it == pso.end()) {
            id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (f == nil) {
                ctx_fail(std::string("the kernel library has no kernel ") + name);
            }
            NSError *                   err = nil;
            id<MTLComputePipelineState> ps  = [dev newComputePipelineStateWithFunction:f error:&err];
            if (ps == nil) {
                ctx_fail(std::string("pipeline ") + name + ": " + ns_err(err));
            }
            if (ps.threadExecutionWidth != 32) {
                ctx_fail(std::string("pipeline ") + name + ": SIMD width " + std::to_string(ps.threadExecutionWidth) +
                         ", the kernels are built for 32");
            }
            it = pso.emplace(name, ps).first;
        }
        if ((NSUInteger) nt > it->second.maxTotalThreadsPerThreadgroup) {
            ctx_fail(std::string("kernel ") + name + ": " + std::to_string(nt) + " threads per work-group, the pipeline " +
                     "takes " + std::to_string(it->second.maxTotalThreadsPerThreadgroup) + " (rule R4)");
        }
        return it->second;
    }

    static void pend_clear(queue_state & s) {
        s.pend.clear();
        s.pend_write   = false;
        s.pend_all     = false;
        s.pend_weights = false;
    }

    // Whether a launch touching acc (nullptr: memory it does not name) must wait for the launches since the last
    // barrier: it reads what one of them writes, or writes what one of them reads or writes (q4m_ctx.h, "Order").
    static bool must_wait(const queue_state & s, const q4m_access * acc) {
        if (s.pend_all) {
            return true;
        }
        if (acc == nullptr || acc->unnamed) {
            return !s.pend.empty();
        }
        if ((acc->reads_weights && s.pend_write) || (acc->writes_weights && s.pend_weights)) {
            return true;
        }
        for (int i = 0; i < acc->n; ++i) {
            const q4m_access::span & a = acc->s[i];
            for (const q4m_access::span & p : s.pend) {
                if (a.lo < p.hi && p.lo < a.hi && (a.write || p.write)) {
                    return true;
                }
            }
        }
        return false;
    }

    void pend_add(queue_state & s, const q4m_access * acc) {
        if (serial || acc == nullptr || acc->unnamed) {
            s.pend_all = true;
            return;
        }
        for (int i = 0; i < acc->n; ++i) {
            s.pend.push_back(acc->s[i]);
            s.pend_write = s.pend_write || acc->s[i].write;
        }
        s.pend_weights = s.pend_weights || acc->reads_weights;
    }

    void dispatch(queue_state & s, const char * name, q4m_grid g, int nt, size_t lds, const void * args,
                  size_t args_bytes, const q4m_access * acc) {
        if (g.x == 0 || g.y == 0 || g.z == 0) {
            return;
        }
        if (lds > di.lds_max) {
            ctx_fail(std::string("kernel ") + name + ": " + std::to_string(lds) + " bytes of group-local memory, the " +
                     "device has " + std::to_string(di.lds_max));
        }
        id<MTLComputePipelineState> ps = pipeline(name, nt);
        // A piece: once the open command buffer holds its dispatches, it is committed where this launch needs a
        // barrier (the fence after the piece orders it as the barrier would), so the GPU runs it while the host
        // encodes the next, and launches that may overlap stay in one encoder.
        if (piece_first != 0 && s.cb != nil && s.enc != nil && s.n_open >= s.piece && must_wait(s, acc)) {
            commit_piece(s);
            s.piece = std::max(piece_first, std::min(s.piece * k_piece_grow, k_piece_max));
        }
        id<MTLComputeCommandEncoder> enc = encoder(s);
        [enc setComputePipelineState:ps];
        if (args_bytes <= k_set_bytes) {
            [enc setBytes:args length:args_bytes atIndex:0];
        } else {
            const size_t need = (args_bytes + 255) & ~(size_t) 255;
            if (s.args.buf == nil) {
                s.args = make_block(k_args_bytes, q4_mem::host_pinned);
                if (s.args.buf == nil) {
                    ctx_fail("no memory for the argument ring");
                }
                commit_residency();
            }
            if (need > k_args_bytes) {
                ctx_fail(std::string("kernel ") + name + ": an argument struct of " + std::to_string(args_bytes) +
                         " bytes");
            }
            if (s.args_pos + need > k_args_bytes) {  // the ring is full: the queue's work reads it, wait for it
                drain(s);
                enc = encoder(s);
                [enc setComputePipelineState:ps];
            }
            std::memcpy(s.args.cpu + s.args_pos, args, args_bytes);
            [enc setBuffer:s.args.buf offset:s.args_pos atIndex:0];
            s.args_pos += need;
        }
        if (lds > 0) {
            [enc setThreadgroupMemoryLength:(lds + 15) & ~(size_t) 15 atIndex:0];
        }
        if (must_wait(s, acc)) {  // (after the ring's drain above, which ends the launches before it)
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            ++n_barriers;
            pend_clear(s);
        }
        [enc dispatchThreadgroups:MTLSizeMake(g.x, g.y, g.z) threadsPerThreadgroup:MTLSizeMake((NSUInteger) nt, 1, 1)];
        pend_add(s, acc);
        ++n_launches;
        if (prof && !prof_host) {
            id<MTLCommandBuffer> cb = s.cb;
            drain(s);
            std::string key = name;  // copies and fills by size class
            if (std::strcmp(name, "q4m_copy") == 0 || std::strcmp(name, "q4m_fill") == 0) {
                const uint64_t n = std::strcmp(name, "q4m_copy") == 0
                                       ? static_cast<const q4m_copy_args *>(args)->n
                                       : static_cast<const q4m_fill_args *>(args)->n;
                key += n < (1u << 10) ? " < 1 KiB" : n < (1u << 20) ? " < 1 MiB" : n < (16u << 20) ? " < 16 MiB" : " >= 16 MiB";
            }
            prof_line & pl = prof_by[key];
            pl.s += cb.GPUEndTime - cb.GPUStartTime;
            ++pl.calls;
        }
        if (s.cb != nil) {
            ++s.n_open;
        }
    }

    void prof_print() {
        if (prof_host) {
            std::fprintf(stderr, "prof host: %llu launches, %llu barriers, %.1f ms encoding them, %llu command "
                                 "buffers, %llu drains waiting %.1f ms\n", (unsigned long long) n_launches,
                         (unsigned long long) n_barriers, host_launch_s * 1e3, (unsigned long long) n_commits,
                         (unsigned long long) n_drains, host_wait_s * 1e3);
            return;
        }
        if (!prof || prof_by.empty()) {
            return;
        }
        std::vector<std::pair<std::string, prof_line>> v(prof_by.begin(), prof_by.end());
        std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second.s > b.second.s; });
        double tot = 0.0;
        for (const auto & e : v) {
            tot += e.second.s;
        }
        std::fprintf(stderr, "prof: %.1f ms of GPU time in %zu kernels\n", tot * 1e3, v.size());
        for (const auto & e : v) {
            std::fprintf(stderr, "  %-28s %9.2f ms %5.1f%% %8llu calls %8.1f us/call\n", e.first.c_str(), e.second.s * 1e3,
                         100.0 * e.second.s / (tot > 0 ? tot : 1), (unsigned long long) e.second.calls,
                         e.second.s * 1e6 / (double) e.second.calls);
        }
    }

    // a copy or fill kernel over n bytes: enough work-groups for the GPU, each thread looping
    static q4m_grid bytes_grid(uint64_t n) {
        const uint64_t chunks = (n + 15) / 16;
        const uint64_t groups = std::min<uint64_t>((chunks + q4m_bytes_nt - 1) / q4m_bytes_nt, 4096);
        return q4m_grid{ (unsigned) std::max<uint64_t>(groups, 1), 1, 1 };
    }
    void copy_kernel(queue_state & s, uint64_t dst_gpu, uint64_t src_gpu, uint64_t n) {
        q4m_copy_args a;
        a.dst = reinterpret_cast<uint8_t *>(dst_gpu);
        a.src = reinterpret_cast<const uint8_t *>(src_gpu);
        a.n   = n;
        q4m_access acc;
        acc.rd(a.src, n).wr(a.dst, n);
        acc.writes_weights = true;
        dispatch(s, "q4m_copy", bytes_grid(n), q4m_bytes_nt, 0, &a, sizeof a, &acc);
    }

    void init_library() {
        const std::string    src = library_source();
        MTLCompileOptions * opt = [MTLCompileOptions new];
        opt.languageVersion                = k_msl_4_1;
        opt.mathMode                       = MTLMathModeSafe;
        opt.mathFloatingPointFunctions     = MTLMathFloatingPointFunctionsPrecise;
        NSError * err                      = nil;
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opt error:&err];
        if (lib == nil) {
            ctx_fail("the kernel library does not compile: " + ns_err(err));
        }
    }

    // the argument structs' layout under the Metal compiler against the host's (metal/q4m_structs.h)
    void check_layouts() {
        static const char * const names[] = {
#define Q4M_NAME(S) #S,
            Q4M_STRUCTS(Q4M_NAME)
#undef Q4M_NAME
        };
        static const uint32_t host[] = {
#define Q4M_HOST(S) (uint32_t) sizeof(S), (uint32_t) alignof(S),
            Q4M_STRUCTS(Q4M_HOST)
#undef Q4M_HOST
        };
        constexpr size_t n = sizeof host / sizeof host[0];
        mem_block        out = make_block(n * sizeof(uint32_t), q4_mem::host_pinned);
        if (out.buf == nil) {
            ctx_fail("no memory for the layout check");
        }
        commit_residency();
        id<MTLComputePipelineState> ps = pipeline("q4m_sizes", 1);
        id<MTLCommandBuffer>         cb  = [qs[0].q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ps];
        [enc setBuffer:out.buf offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            ctx_fail("the layout check did not run: " + ns_err(cb.error));
        }
        const uint32_t * m = reinterpret_cast<const uint32_t *>(out.cpu);
        std::string      bad;
        for (size_t i = 0; i < n; i += 2) {
            if (m[i] != host[i] || m[i + 1] != host[i + 1]) {
                bad += std::string(bad.empty() ? "" : ", ") + names[i / 2] + " (host " + std::to_string(host[i]) +
                       "/" + std::to_string(host[i + 1]) + ", Metal " + std::to_string(m[i]) + "/" +
                       std::to_string(m[i + 1]) + ")";
            }
        }
        [resident removeAllocation:out.buf];
        resident_dirty = true;
        if (!bad.empty()) {
            ctx_fail("argument structs laid out differently by the host and the Metal compiler: " + bad);
        }
    }
};

q4m_ops_base::q4m_ops_base(const std::vector<int> & devices) : p_(new impl) {
    for (int d : devices) {
        if (d != 0) {
            ctx_fail("device " + std::to_string(d) + ": a Mac has one GPU (device 0)");
        }
    }
    @autoreleasepool {
        if (@available(macOS 27.0, *)) {
        } else {
            ctx_fail("the qwen4moe Metal backend needs macOS 27 (Metal Shading Language 4.1)");
        }
        impl & m = *p_;
        m.dev    = MTLCreateSystemDefaultDevice();
        if (m.dev == nil) {
            ctx_fail("no Metal device");
        }
        if (![m.dev supportsFamily:MTLGPUFamilyApple7]) {
            ctx_fail(std::string("the GPU (") + m.dev.name.UTF8String +
                     ") is not of family Apple7: the backend needs an M1 or newer");
        }
        MTLResidencySetDescriptor * rd = [MTLResidencySetDescriptor new];
        rd.label                       = @"q4m";
        NSError * err                  = nil;
        m.resident                     = [m.dev newResidencySetWithDescriptor:rd error:&err];
        if (m.resident == nil) {
            ctx_fail("residency set: " + ns_err(err));
        }
        m.piece_first = piece_first_env();
        for (auto & s : m.qs) {
            s.piece = m.piece_first;
            s.q     = [m.dev newCommandQueue];
            s.ev    = [m.dev newSharedEvent];
            s.fence = [m.dev newFence];
            if (s.q == nil || s.ev == nil || s.fence == nil) {
                ctx_fail("no command queue");
            }
            [s.q addResidencySet:m.resident];
        }

        q4_dev_info & di = m.di;
        di.index         = 0;
        di.backend       = "metal";
        di.name          = m.dev.name.UTF8String;
        di.arch          = family_name(m.dev);
        di.warp          = 32;
        di.n_cu          = gpu_cores();
        di.mem_total     = m.dev.recommendedMaxWorkingSetSize;
        di.mem_free      = di.mem_total;
        di.max_alloc     = m.dev.maxBufferLength;
        di.integrated    = true;  // unified memory: the device's memory is the host's
        di.graphs        = false;  // eager steps (6.3: indirect command buffers later)
        di.lds_max       = m.dev.maxThreadgroupMemoryLength;
        di.smem_per_sm   = di.lds_max;
        di.smem_optin    = di.lds_max;
        q4_gpu_caps & c  = di.caps;
        c.n_cu = c.hw_n_cu = di.n_cu;
        c.lanes_per_cu     = 128;  // an Apple GPU core: four SIMD groups of 32 lanes
        c.warp             = 32;
        c.smem_per_block = c.smem_per_sm = c.smem_optin = di.lds_max;
        di.caps = q4_gpu_caps_finalize(c);

        m.init_library();
        m.check_layouts();
    }
}

q4m_ops_base::~q4m_ops_base() {
    @autoreleasepool {
        try {
            p_->drain_all();
        } catch (...) {
        }
        p_->prof_print();
    }
}

int q4m_ops_base::n_devices() const {
    return 1;
}

q4_dev_info q4m_ops_base::info(int dev) const {
    if (dev != 0) {
        ctx_fail("device " + std::to_string(dev) + ": a Mac has one GPU (device 0)");
    }
    q4_dev_info    di   = p_->di;
    const uint64_t used = p_->dev.currentAllocatedSize;
    di.mem_free         = used < di.mem_total ? di.mem_total - used : 0;
    return di;
}

void * q4m_ops_base::alloc(int dev, size_t bytes, q4_mem kind) {
    if (dev != 0) {
        ctx_fail("device " + std::to_string(dev) + ": a Mac has one GPU (device 0)");
    }
    if (kind == q4_mem::host_mapped) {
        ctx_fail("host_mapped memory is not offered on Metal (unified memory: the device's memory is the host's)");
    }
    if (bytes > p_->di.max_alloc) {
        ctx_fail("allocation of " + std::to_string(bytes) + " bytes passes the device's largest buffer (" +
                 std::to_string(p_->di.max_alloc) + ")");
    }
    @autoreleasepool {
        mem_block b = p_->make_block(bytes ? bytes : 1, kind);
        if (b.buf == nil) {
            ctx_fail("out of memory: " + std::to_string(bytes) + " bytes of " +
                     (kind == q4_mem::device ? "device" : "pinned") + " memory (" + p_->di.name + ")");
        }
        p_->by_gpu.emplace(b.gpu, b);
        if (kind == q4_mem::host_pinned) {
            p_->cpu_to_gpu.emplace((uint64_t) (uintptr_t) b.cpu, b.gpu);
            return b.cpu;
        }
        return reinterpret_cast<void *>(b.gpu);
    }
}

void q4m_ops_base::release(int dev, void * p, q4_mem kind) {
    if (p == nullptr) {
        return;
    }
    if (dev != 0) {
        ctx_fail("device " + std::to_string(dev) + ": a Mac has one GPU (device 0)");
    }
    @autoreleasepool {
        // work queued before that may still use p finishes first (q4_dev.h)
        p_->drain_all();
        uint64_t gpu = 0;
        if (kind == q4_mem::host_pinned) {
            auto it = p_->cpu_to_gpu.find((uint64_t) (uintptr_t) p);
            if (it == p_->cpu_to_gpu.end()) {
                ctx_fail("release: not a pinned allocation");
            }
            gpu = it->second;
            p_->cpu_to_gpu.erase(it);
        } else {
            gpu = (uint64_t) (uintptr_t) p;
        }
        auto it = p_->by_gpu.find(gpu);
        if (it == p_->by_gpu.end()) {
            ctx_fail("release: not an allocation of this context");
        }
        [p_->resident removeAllocation:it->second.buf];
        p_->resident_dirty = true;
        p_->by_gpu.erase(it);
        p_->commit_residency();
    }
}

void * q4m_ops_base::map_host(int dev, const void * p, size_t n) {
    if (dev != 0) {
        ctx_fail("device " + std::to_string(dev) + ": a Mac has one GPU (device 0)");
    }
    if (!p_->map_on || p == nullptr || n == 0) {
        return nullptr;
    }
    // the whole pages around the bytes: newBufferWithBytesNoCopy takes a page-aligned start and length, and the
    // mapping holds those pages
    const uintptr_t page = (uintptr_t) getpagesize();
    const uintptr_t a    = (uintptr_t) p;
    const uintptr_t base = a & ~(page - 1);
    const uintptr_t end  = (a + n + page - 1) & ~(page - 1);
    if (end - base > p_->di.max_alloc) {
        return nullptr;
    }
    @autoreleasepool {
        mem_block b;
        b.buf = [p_->dev newBufferWithBytesNoCopy:reinterpret_cast<void *>(base)
                                           length:(NSUInteger) (end - base)
                                          options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                      deallocator:nil];
        if (b.buf == nil) {
            return nullptr;
        }
        b.gpu  = b.buf.gpuAddress + (uint64_t) (a - base);
        b.cpu  = static_cast<uint8_t *>(b.buf.contents) + (a - base);
        b.n    = n;
        b.kind = q4_mem::device;
        [p_->resident addAllocation:b.buf];
        p_->resident_dirty = true;
        p_->by_gpu.emplace(b.gpu, b);
        return reinterpret_cast<void *>(b.gpu);
    }
}

void q4m_ops_base::copy(const q4_launch & l, void * dst, const void * src, size_t n) {
    if (n == 0) {
        return;
    }
    @autoreleasepool {
        impl::queue_state & s = p_->q(l);
        const impl::where   d = p_->locate(dst);
        const impl::where   r = p_->locate(src);
        if (d.blk != nullptr && r.blk != nullptr) {  // device and pinned memory: a kernel on the queue
            p_->copy_kernel(s, d.gpu, r.gpu, n);
        } else if (d.blk != nullptr) {  // from pageable memory: through the staging ring, or directly once drained
            if (p_->stage.buf == nil) {
                p_->stage = p_->make_block(k_stage_bytes, q4_mem::host_pinned);
                if (p_->stage.buf == nil) {
                    ctx_fail("no memory for the staging ring");
                }
            }
            const size_t need = (n + 255) & ~(size_t) 255;
            if (need > k_stage_bytes) {
                p_->drain(s);
                std::memcpy(d.cpu, src, n);
            } else {
                if (p_->stage_pos + need > k_stage_bytes) {
                    p_->drain_all();  // both queues may still read the ring
                }
                std::memcpy(p_->stage.cpu + p_->stage_pos, src, n);
                p_->copy_kernel(s, d.gpu, p_->stage.gpu + p_->stage_pos, n);
                p_->stage_pos += need;
            }
        } else if (r.blk != nullptr) {  // to pageable memory: synchronous
            p_->drain(s);
            std::memcpy(dst, r.cpu, n);
        } else {
            std::memcpy(dst, src, n);
        }
        p_->check_async();
    }
}

void q4m_ops_base::copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) {
    (void) dst;
    (void) src;
    (void) n;
    ctx_fail("copy_peer from device " + std::to_string(src_dev) + " to " + std::to_string(dst_dev) +
             ": a Mac has one GPU");
}

void q4m_ops_base::fill(const q4_launch & l, void * dst, int byte, size_t n) {
    if (n == 0) {
        return;
    }
    @autoreleasepool {
        impl::queue_state & s = p_->q(l);
        const impl::where   d = p_->locate(dst);
        if (d.blk != nullptr) {
            q4m_fill_args a;
            a.dst  = reinterpret_cast<uint8_t *>(d.gpu);
            a.n    = n;
            a.byte = (uint32_t) (byte & 0xff);
            q4m_access acc;
            acc.wr(a.dst, n);
            acc.writes_weights = true;
            p_->dispatch(s, "q4m_fill", impl::bytes_grid(n), q4m_bytes_nt, 0, &a, sizeof a, &acc);
        } else {
            p_->drain(s);
            std::memset(dst, byte, n);
        }
        p_->check_async();
    }
}

int q4m_ops_base::event_record(const q4_launch & l) {
    @autoreleasepool {
        impl::queue_state & s = p_->q(l);
        const uint64_t      v = p_->commit(s);
        const int           h = p_->next_event++;
        p_->events[h]         = impl::event_rec{ l.queue, v };
        p_->check_async();
        return h;
    }
}

void q4m_ops_base::event_wait(const q4_launch & l, int ev) {
    impl::queue_state & s  = p_->q(l);
    auto                it = p_->events.find(ev);
    if (it == p_->events.end()) {
        ctx_fail("event_wait: unknown event " + std::to_string(ev));
    }
    if (it->second.queue == l.queue) {
        return;  // a queue runs in order: everything before the event is before what follows on it
    }
    @autoreleasepool {
        if (s.cb != nil) {  // the wait goes between this queue's work so far and what follows
            p_->commit(s);
        }
        s.waits.emplace_back(p_->qs[it->second.queue].ev, it->second.value);
    }
}

bool q4m_ops_base::event_done(int ev) {
    auto it = p_->events.find(ev);
    if (it == p_->events.end()) {
        ctx_fail("event_done: unknown event " + std::to_string(ev));
    }
    impl::queue_state & s    = p_->qs[it->second.queue];
    const bool          done = s.ev.signaledValue >= it->second.value;
    if (done && s.last != nil && s.last.status >= MTLCommandBufferStatusCompleted) {
        p_->check_cb(s.last);
    }
    p_->check_async();
    return done;
}

void q4m_ops_base::event_free(int ev) {
    p_->events.erase(ev);
}

void q4m_ops_base::sync(const q4_launch & l) {
    @autoreleasepool {
        p_->drain(p_->q(l));
    }
}

void q4m_ops_base::graph_begin(const q4_launch & l) {
    (void) l;
    ctx_fail("graphs are not offered on Metal (info().graphs is false: the steps run eagerly)");
}

int q4m_ops_base::graph_end(const q4_launch & l) {
    (void) l;
    ctx_fail("graphs are not offered on Metal");
}

void q4m_ops_base::graph_launch(const q4_launch & l, int graph) {
    (void) l;
    (void) graph;
    ctx_fail("graphs are not offered on Metal");
}

void q4m_ops_base::graph_free(int graph) {
    (void) graph;
}

void q4m_ops_base::launch(const q4_launch & l, const char * name, q4m_grid grid, int nt, size_t lds, const void * args,
                          size_t args_bytes, const q4m_access * acc) {
    const auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        p_->dispatch(p_->q(l), name, grid, nt, lds, args, args_bytes, acc);
    }
    p_->host_launch_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

bool q4m_ops_base::has_kernel(const char * name) const {
    if (p_->pso.count(name) != 0) {
        return true;
    }
    @autoreleasepool {
        return [p_->lib.functionNames containsObject:[NSString stringWithUTF8String:name]];
    }
}

void * q4m_ops_base::host_view(const void * p) const {
    const impl::where w = p_->locate(p);
    return w.blk != nullptr ? w.cpu : nullptr;
}

uint64_t q4m_ops_base::launches() const {
    return p_->n_launches;
}

uint64_t q4m_ops_base::barriers() const {
    return p_->n_barriers;
}

bool q4m_ops_base::barrier_each() const {
    return p_->serial;
}

int q4m_ops_base::live_events() const {
    return (int) p_->events.size();
}

std::vector<q4_dev_info> q4m_probe_devices() {
    std::vector<q4_dev_info> out;
    @autoreleasepool {
        if (@available(macOS 27.0, *)) {
        } else {
            return out;
        }
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (d == nil || ![d supportsFamily:MTLGPUFamilyApple7]) {
            return out;
        }
        q4_dev_info di;
        di.index      = 0;
        di.backend    = "metal";
        di.name       = d.name.UTF8String;
        di.arch       = family_name(d);
        di.warp       = 32;
        di.n_cu       = gpu_cores();
        di.mem_total  = d.recommendedMaxWorkingSetSize;
        const uint64_t used = d.currentAllocatedSize;
        di.mem_free   = used < di.mem_total ? di.mem_total - used : 0;
        di.max_alloc  = d.maxBufferLength;
        di.integrated = true;
        di.lds_max    = d.maxThreadgroupMemoryLength;
        out.push_back(std::move(di));
    }
    return out;
}
