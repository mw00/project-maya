#include "maya/core/remote_experts.hpp"

#include "maya/kernels/cpu/expert_layout.hpp"
#include "maya/kernels/iq_kernels.hpp"
#include "maya/kernels/quantize_act.hpp"
#include "maya/kernels/s2_expert_grouped.hpp"
#include "maya/kernels/glm_batch.hpp"
#include "maya/prefill/moe_mmq.hpp"
#if defined(MAYA_USE_HIP)
#include "maya/kernels/glm_hip_down.hpp"
#endif
#if defined(MAYA_USE_HIP) && defined(MAYA_HIP_PREFILL_FUSED)
#include "maya/prefill/moe_fused_rdna4.hpp"
#include "maya/prefill/moe_rdna_f16.hpp"
#endif
#if defined(MAYA_USE_HIP) && defined(MAYA_HIP_PREFILL_DOT)
#include "maya/prefill/moe_dot_gcn.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#ifdef __linux__
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <thread>
extern char** environ;
#endif

namespace maya::core {
namespace glmpf {   // glm_prefill_dsa.cu (B14.1: the glm-dsa clamp after MMQ's quantizer, HIP only)
void mmq_clamp(bool on, void* xq, int64_t rows, int64_t cols, int type, cudaStream_t s);
// glm_prefill.cu: the linked helper's prompt call profiled (MAYA_GLM_PF_PROF 2: the card's clock stamped on its stream)
void pf_stamp(unsigned long long* p, int i, cudaStream_t s);
// glm_prefill.cu: the prompt path's EXL3 lane (a BLAS handle on a stream; one expert's rows)
void* x3_blas_open(cudaStream_t s);
void x3_blas_close(void* blas);
void x3_expert_rows(void* blas, cudaStream_t s, uint16_t* w16, int64_t w16_elems, const uint8_t* blob,
                    const maya::kernels::exl3::ExpertLayout& lay, int E, int nff, float limit, const float* x,
                    const int* row_tok, int nrows, float* out);
}
namespace {
constexpr int64_t H = maya::kernels::cpu::H;
constexpr int64_t FF = maya::kernels::cpu::FF;
constexpr int64_t CAP = maya::kernels::cpu::MAXT * 10;

// Small enough to copy as one pinned buffer per layer. The kernels read the
// individual arrays through pointers into the same device allocation.
struct RemoteMeta {
    unsigned long long ptr[CAP];
    int32_t start[CAP + 1];
    int32_t dst[CAP];
    int32_t tok[CAP];
    int32_t count;
};

struct DeviceScope {
    int previous = -1;
    bool ok = false;
    cudaError_t status = cudaSuccess;
    const char* failed_step = nullptr;
    explicit DeviceScope(int device) {
        status = cudaGetDevice(&previous);
        if (status != cudaSuccess) {
            previous = -1;
            failed_step = "cudaGetDevice";
            return;
        }
        status = cudaSetDevice(device);
        if (status != cudaSuccess) {
            failed_step = "cudaSetDevice";
            return;
        }
        ok = true;
    }
    ~DeviceScope() { if (previous >= 0) cudaSetDevice(previous); }
    std::string error(int device) const {
        return std::string("CUDA") + std::to_string(device) + " experts: " +
               (failed_step ? failed_step : "device switch") +
               "(" + std::to_string(device) + ") failed: " + cudaGetErrorString(status) +
               " (CUDA error " + std::to_string((int) status) + ")";
    }
};

// GlmExpertHelper::pending_ held for one use of the helper's stream and buffers (a call from enqueue to wait, or a
// replace): released at scope exit only when the stream is known to be idle - nothing was queued (idle from the
// start), or a cudaStreamSynchronize returned cudaSuccess.  Otherwise it stays set (the stream may still read the slots
// or write the caller's buffer): no enqueue or replace runs until close() has synchronized the stream.  keep: the
// claim outlives the scope (a queued call, until its wait).
struct Claim {
    std::atomic<bool>& flag;
    bool idle = true, keep = false;
    ~Claim() {
        if (idle && !keep) flag.store(false, std::memory_order_release);
    }
};

bool check(cudaError_t result, const char* what, std::string& err, int device) {
    if (result == cudaSuccess) return true;
    err = "CUDA" + std::to_string(device) + " experts: " + what + ": " + cudaGetErrorString(result);
    return false;
}
} // namespace

// (nothing may leave a destructor: caught here, so GCC 14+ emits no __cxa_call_terminate for it - a build whose
// link finds an older libstdc++ first, as CUDA 12.0 with GCC 13 as nvcc's host compiler beside a GCC 15 default,
// lacked that symbol)
GlmExpertHelper::~GlmExpertHelper() {
    try {
        close();
    } catch (...) {
    }
}

// MAYA_GLM_HELPER_WARM (auto / 1 / 0): while window calls keep arriving, a side stream runs keep_busy (one wave that
// only counts) so the helper GPU does not drop its clocks in the gaps between a layer's calls - a Radeon 8065S idles
// about half of a paired verify window, and its calls then start on a clock that is still ramping.  It stops by itself
// 20 ms after the last window call.  No result changes: the side stream touches no buffer of any call.
namespace {
struct HelperWarm {
    std::atomic<long long> until_ns{0};
    std::atomic<int> state{0};   // 0 not started, 1 running, 2 asked to stop, 3 stopped
    std::atomic<bool> asleep{false};
    std::mutex mu;
    std::condition_variable cv;
    static long long now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    // -1 auto (default): window calls are timed with it off, on, off, on (kPhase calls each, the first kSkip of a
    // phase left out) and it stays on only when the calls are at least 2 % faster with it; 0 off; 1 on; 2 = A/B, this
    // thread busy without the GPU
    static int mode() {
        static const int m = [] {
            const char* v = std::getenv("MAYA_GLM_HELPER_WARM");
#if defined(MAYA_USE_HIP)
            return v == nullptr ? 1 : v[0] == 'a' ? -1 : std::atoi(v);
#else
            return v == nullptr || v[0] == 'a' ? -1 : std::atoi(v);
#endif
        }();
        return m;
    }
    static constexpr int kPhase = 512, kSkip = 96;
    int calls = 0, choice = -1;
    double sum_ms[2] = {0.0, 0.0}, sum_ex[2] = {0.0, 0.0};
    bool wanted() const { return mode() > 0 || (mode() < 0 && (choice < 0 ? (calls / kPhase) % 2 == 1 : choice == 1)); }
    void sample(double ms, int experts) {
        if (mode() >= 0 || choice >= 0 || experts <= 0) return;
        const int on = (calls / kPhase) % 2;
        if (calls % kPhase >= kSkip) sum_ms[on] += ms, sum_ex[on] += (double) experts;
        if (++calls < 4 * kPhase) return;
        const double off_us = sum_ms[0] / sum_ex[0] * 1e3, on_us = sum_ms[1] / sum_ex[1] * 1e3;
        choice = on_us < 0.98 * off_us ? 1 : 0;
        std::fprintf(stderr, "glm helper: window calls measured with the GPU left to idle between them %.1f us an "
                             "expert-token, kept busy %.1f us -> %s (MAYA_GLM_HELPER_WARM=1 / 0 force)\n",
                     off_us, on_us, choice ? "kept busy while window calls arrive" : "left to idle");
    }
    void touch(int device) {
        if (!wanted()) return;
        until_ns.store(now_ns() + 20000000ll);
        int s0 = 0;
        if (state.compare_exchange_strong(s0, 1)) std::thread([this, device] { run(device); }).detach();
        else if (asleep.load()) cv.notify_one();
    }
    void run(int device) {
        namespace gf = maya::kernels::glmf;
        cudaStream_t st = nullptr;
        unsigned* sink = nullptr;
        if (cudaSetDevice(device) != cudaSuccess || cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
            cudaMalloc((void**) &sink, 64) != cudaSuccess) {
            (void) cudaGetLastError();
            state.store(3);
            return;
        }
        unsigned n = 20000;
        unsigned long long launches = 0;
        while (state.load(std::memory_order_relaxed) == 1) {
            if (now_ns() >= until_ns.load(std::memory_order_relaxed)) {
                // (nothing to keep warm: asleep until the next window call - no polling beside a prompt's work)
                std::unique_lock<std::mutex> lk(mu);
                asleep.store(true);
                // (a call that came in between sees asleep or is seen here: one of the two orders always holds)
                if (now_ns() >= until_ns.load()) cv.wait_for(lk, std::chrono::milliseconds(100));
                asleep.store(false);
                continue;
            }
            const long long t0 = now_ns();
            if (mode() == 2) {   // (A/B: this thread busy, the GPU left alone)
                while (now_ns() - t0 < 300000ll) {}
                ++launches;
                continue;
            }
            gf::keep_busy(n, sink, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) break;
            const double us = (double) (now_ns() - t0) * 1e-3;
            // (aim at ~300 us a launch: short enough to stop quickly, long enough that launches are not the load)
            if (++launches <= 64 && us > 1.0) n = (unsigned) std::min(4.0e6, std::max(2000.0, (double) n * 300.0 / us));
        }
        std::fprintf(stderr, "glm helper: keep-warm side stream ran %llu launches (MAYA_GLM_HELPER_WARM)\n", launches);
        cudaFree(sink);
        cudaStreamDestroy(st);
        state.store(3);
    }
    void stop() {
        int s1 = 1;
        if (!state.compare_exchange_strong(s1, 2)) return;
        for (int i = 0; i < 2000 && state.load() != 3; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
};
HelperWarm g_warm;
}  // namespace

bool GlmExpertHelper::open(int device, int n_embd, int n_ff,
                           const std::vector<std::pair<void*, size_t>>& regions, std::string& err, bool exl3,
                           int lead_device) {
    close();
    lead_device_ = lead_device;
    if (device == kLinkDevice) {
        return open_link(n_embd, n_ff, regions, err, exl3);
    }
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    int integrated = 0;
    if (!check(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device), "integrated memory", err, device))
        return false;
    if (n_embd <= 0 || n_embd > 8192 || n_embd % 32 || n_ff <= 0 || n_ff % 32) {
        err = "GLM expert helper: unsupported expert dimensions";
        return false;
    }
    device_ = device;
    integrated_ = integrated != 0;
    n_embd_ = n_embd;
    n_ff_ = n_ff;
    if (integrated_) for (const auto& [host, bytes] : regions) {
        void* mapped = hlink::device_view(host);   // (a link helper's imported tier: its own GPU address)
        if (mapped == nullptr && !check(cudaHostGetDevicePointer(&mapped, host, 0), "map RAM tier", err, device))
            return false;
        regions_.push_back({(const uint8_t*) host, (uint8_t*) mapped, bytes});
    }
    const size_t need = 2 * (size_t) n_embd * sizeof(float) + (size_t) (n_embd + 8 * n_ff) / 32 * 36 + 1024;
    if (!check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "helper stream", err, device) ||
        !check(cudaMalloc((void**) &arena_, need), "helper scratch", err, device)) return false;
    // EXL3: the stream's kernel scratch now (the first launch would make it), before reserve() sizes the cache
    if (exl3 && !maya::kernels::exl3::prepare(stream_)) {
        err = "CUDA" + std::to_string(device) + " experts: the EXL3 kernels' scratch did not allocate";
        return false;
    }
    uint8_t* at = arena_;
    const auto take = [&](size_t bytes) {
        void* p = at;
        at += (bytes + 63u) & ~(size_t) 63u;
        return p;
    };
    x_ = (float*) take((size_t) n_embd * sizeof(float));
    out_ = (float*) take((size_t) n_embd * sizeof(float));
    xq_ = take((size_t) n_embd / 32 * 36);
    hq_ = take((size_t) 8 * n_ff / 32 * 36);
    plan_.plan_ptr = (unsigned long long*) take(8 * sizeof(unsigned long long));
    plan_.plan_w = (float*) take(8 * sizeof(float));
    plan_.cpu_flag = (int*) take(64);
    if (!check(cudaMemset(plan_.cpu_flag, 0, 64), "helper flags", err, device)) return false;
    // zero-copy on an integrated helper (the Qwen helper's MAYA_REMOTE_ZEROCOPY pattern): its device reads the host's
    // memory as its own, so the input, the plan and the result stay in one mapped pinned block
    const char* zc = std::getenv("MAYA_GLM_HELPER_ZEROCOPY");
    if (integrated_ && !(zc != nullptr && zc[0] == '0')) {
        const size_t xb = (size_t) n_embd * sizeof(float);
        void* block = nullptr;
        if (!check(cudaHostAlloc(&block, 2 * xb + 8 * sizeof(unsigned long long) + 8 * sizeof(float),
                                 cudaHostAllocPortable | cudaHostAllocMapped), "helper zero-copy block", err, device))
            return false;
        zc_host_ = (uint8_t*) block;
        x_h_ = (float*) zc_host_;
        out_h_ = (float*) (zc_host_ + xb);
        plan_ptr_h_ = (unsigned long long*) (zc_host_ + 2 * xb);
        plan_w_h_ = (float*) (zc_host_ + 2 * xb + 8 * sizeof(unsigned long long));
        uint8_t* z = nullptr;
        if (!check(cudaHostGetDevicePointer((void**) &z, block, 0), "helper zero-copy mapping", err, device)) return false;
        x_z_ = (float*) z;
        out_z_ = (float*) (z + xb);
        zplan_ = plan_;
        zplan_.plan_ptr = (unsigned long long*) (z + 2 * xb);
        zplan_.plan_w = (float*) (z + 2 * xb + 8 * sizeof(unsigned long long));
        zero_copy_ = true;
    }
#if defined(MAYA_USE_HIP)
    // the window call (win_run; glm_helper_link.hpp kComputeWin): kWinTokens tokens' rows and plans in mapped pinned
    // memory, their quants in device memory.  Not made (no window call: a call a token, as before) when either
    // allocation fails, without the zero-copy path, or with MAYA_GLM_HELPER_WIN=0
    if (const char* hw = std::getenv("MAYA_GLM_HELPER_WIN"); zero_copy_ && !(hw != nullptr && hw[0] == '0')) {
        const size_t WT = (size_t) hlink::kWinTokens, xb = (size_t) n_embd * sizeof(float);
        const size_t zb = WT * (2 * xb + 8 * sizeof(unsigned long long) + 8 * sizeof(float));
        const size_t qb = WT * ((size_t) (n_embd + 8 * n_ff) / 32 * 36);
        void *blk = nullptr, *z = nullptr, *q = nullptr;
        if (cudaHostAlloc(&blk, zb, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&z, blk, 0) == cudaSuccess && cudaMalloc(&q, qb) == cudaSuccess) {
            win_h_ = (uint8_t*) blk;
            win_z_ = (uint8_t*) z;
            win_q_ = (uint8_t*) q;
        } else {
            (void) cudaGetLastError();
            if (blk != nullptr) cudaFreeHost(blk);
            if (q != nullptr) cudaFree(q);
        }
    }
    // In-process integrated HIP helper prompt exchange: allows lead GPU (e.g., RX 7900 XTX) and integrated helper
    // (e.g., Gorgon Halo) to run staggered half-chunk prompt overlap without spawning a separate helper process.
    if (integrated_ && lead_device_ >= 0 && lead_device_ != device_) {
        const char* pv = std::getenv("MAYA_GLM_LINK_PROMPT");
        const char* tv = std::getenv("MAYA_GLM_LINK_PF_TOKENS");
        const int cap = tv != nullptr ? std::atoi(tv) : 16384;
        if (!(pv != nullptr && std::strcmp(pv, "0") == 0) && cap > 0) {
            const size_t xb = hlink::pf_exchange_bytes((size_t) cap, (size_t) n_embd, hlink::PfRows::F32);
            void *ph = nullptr, *dh = nullptr, *dl = nullptr;
            bool mapped_ok = false;
            if (cudaHostAlloc(&ph, xb, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer(&dh, ph, 0) == cudaSuccess) {
                DeviceScope lead_scope(lead_device_);
                if (lead_scope.ok && cudaHostGetDevicePointer(&dl, ph, 0) == cudaSuccess) mapped_ok = true;
            }
            if (mapped_ok) {
                pf_ = (uint8_t*) ph;
                pf_dev_ = (uint8_t*) dh;
                pf_lead_dev_ = (uint8_t*) dl;
                pf_lay_ = hlink::PfLayout((size_t) cap, (size_t) n_embd, hlink::PfRows::F32);   // (an in-process exchange: 32-bit rows)
                pf_bytes_ = xb;
                pf_cap_ = cap;
                pf_local_ = true;
                std::fprintf(stderr, "glm helper: in-process prompt exchange %.2f GiB (chunks up to %d tokens): "
                                     "CUDA%d computes its own experts' prompt rows\n",
                             xb / 1073741824.0, cap, device_);
            } else {
                (void) cudaGetLastError();
                if (ph != nullptr) cudaFreeHost(ph);
            }
        }
    }
#endif
    prof_ = std::getenv("MAYA_GLM_PROF") != nullptr;
    for (auto& e : ev_)
        if (prof_ && !check(cudaEventCreate(&e), "helper profile event", err, device)) return false;
    return true;
}

bool GlmExpertHelper::reserve(int keys, size_t requested_bytes, std::string& err) {
    if (link_) {
        ctl_->op = hlink::kReserve;
        ctl_->a = keys;
        ctl_->b = (int64_t) requested_bytes;
        if (!link_post(err) || !link_wait(err)) return false;
        slots_.assign((size_t) keys, {});
        owned_.assign((size_t) keys, 0);
        // (a discrete helper holds its experts in its own VRAM: what it could reserve, not what was asked)
        capacity_ = integrated_ ? requested_bytes : std::min(requested_bytes, (size_t) std::max<int64_t>(0, ctl_->b));
        return true;
    }
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    slots_.assign((size_t) keys, {});
    owned_.assign((size_t) keys, 0);
    capacity_ = requested_bytes;
    if (!integrated_) {
        size_t free = 0, total = 0;
        if (!check(cudaMemGetInfo(&free, &total), "helper capacity", err, device_)) return false;
        const size_t headroom = (512ull << 20) + prompt_hold_;   // PR #578's automatic VRAM budget, and with 16-bit rows what the prompt path takes more
        capacity_ = std::min(capacity_, free > headroom ? free - headroom : 0);
        capacity_ &= ~(size_t) 255;
        if (capacity_ && !check(cudaMalloc((void**) &pool_, capacity_), "helper cache", err, device_)) return false;
    }
    return true;
}

bool GlmExpertHelper::insert(int key, const uint8_t* host, size_t bytes, size_t stride, std::string& err) {
    if (key < 0 || (size_t) key >= slots_.size() || owns(key) || bytes > stride || stride > available()) {
        err = "GLM expert helper: invalid cache insertion"; return false;
    }
    Slot s{const_cast<uint8_t*>(host), nullptr, bytes};
    if (link_) {
        // the bytes travel through the stage when they are not in the shared tier (an expert the RAM tier does not
        // hold, read into the lead's stage: as replace() below, and for a helper program that maps no tier); then
        // nothing of the lead's points at them afterwards.
        // 2, no replacement's value: a lead built before this change leaves the field as its last replacement set it
        const bool shared = link_tier_ && hlink::in_shared(host, bytes);
        if (!shared && bytes > hlink::kStage) { err = "GLM expert helper link: expert larger than the stage"; return false; }
        if (!shared) std::memcpy(ctl_->stage, host, bytes);
        ctl_->op = hlink::kInsert;
        ctl_->a = key;
        ctl_->b = (int64_t) bytes;
        ctl_->c = (int64_t) stride;
        ctl_->d = shared ? 0 : 2;
        ctl_->host = (uint64_t) (uintptr_t) host;
        if (!link_post(err) || !link_wait(err)) return false;
        slots_[(size_t) key] = {shared ? const_cast<uint8_t*>(host) : nullptr, nullptr, bytes};
        owned_[(size_t) key] = 1;
        used_ += stride;
        return true;
    }
    if (integrated_) {
        for (const auto& r : regions_) {
            const uintptr_t offset = (uintptr_t) host - (uintptr_t) r.host;
            if ((uintptr_t) host >= (uintptr_t) r.host && offset <= r.bytes && bytes <= r.bytes - offset) {
                s.device = r.mapped + offset; break;
            }
        }
        if (!s.device) { err = "GLM expert helper: expert outside the mapped RAM tier"; return false; }
    } else {
        DeviceScope scope(device_);
        if (!scope.ok) { err = scope.error(device_); return false; }
        s.device = pool_ + used_;
        if (!check(cudaMemcpyAsync(s.device, host, bytes, cudaMemcpyHostToDevice, stream_), "cache upload", err, device_) ||
            !check(cudaStreamSynchronize(stream_), "cache upload finish", err, device_)) return false;
    }
    slots_[(size_t) key] = s;
    owned_[(size_t) key] = 1;
    used_ += stride;
    return true;
}

bool GlmExpertHelper::replace(int out, int in, const uint8_t* host, std::string& err) {
    // (the slots a pending call reads, and the helper's stream: wait first; held until this copy has landed)
    bool free_now = false;
    if (!pending_.compare_exchange_strong(free_now, true, std::memory_order_acq_rel)) {
        err = "GLM expert helper: cache replacement while a call is pending"; return false;
    }
    Claim claim{pending_};
    if (out < 0 || (size_t) out >= slots_.size() || in < 0 || (size_t) in >= slots_.size() || !owns(out) || owns(in)) {
        err = "GLM expert helper: invalid cache replacement"; return false;
    }
    Slot s = slots_[(size_t) out];
    if (link_) {
        // the helper program swaps its own slots; the bytes travel only when the helper does not map this tier, or
        // they are not in it
        bool shared = false;
        if (link_tier_) {
            for (const auto& b : hlink::blocks()) {
                const uintptr_t off = (uintptr_t) host - (uintptr_t) b.base;
                if ((uintptr_t) host >= (uintptr_t) b.base && off <= b.bytes && s.bytes <= b.bytes - off) { shared = true; break; }
            }
        }
        if (!shared && s.bytes > hlink::kStage) { err = "GLM expert helper link: expert larger than the stage"; return false; }
        if (!shared) std::memcpy(ctl_->stage, host, s.bytes);
        ctl_->op = hlink::kReplace;
        ctl_->a = out;
        ctl_->b = in;
        ctl_->d = shared ? 0 : 1;
        ctl_->host = (uint64_t) (uintptr_t) host;
        if (!link_post(err) || !link_wait(err)) return false;
        slots_[(size_t) in] = {const_cast<uint8_t*>(host), nullptr, s.bytes};
        slots_[(size_t) out] = {};
        owned_[(size_t) out] = 0;
        owned_[(size_t) in] = 1;
        return true;
    }
    if (integrated_) {
        uint8_t* mapped = nullptr;
        for (const auto& r : regions_) {
            const uintptr_t offset = (uintptr_t) host - (uintptr_t) r.host;
            if ((uintptr_t) host >= (uintptr_t) r.host && offset <= r.bytes && s.bytes <= r.bytes - offset) {
                mapped = r.mapped + offset; break;
            }
        }
        // Already in shared RAM: exchange ownership, not bytes. The old expert
        // stays in the host tier, including in --glm-ram-resident mode.
        if (mapped) s = {const_cast<uint8_t*>(host), mapped, s.bytes};
        else std::memcpy(s.host, host, s.bytes);   // a disk-only candidate uses the existing slot
    }
    else {
        DeviceScope scope(device_);
        if (!scope.ok) { err = scope.error(device_); return false; }
        if (!check(cudaMemcpyAsync(s.device, host, s.bytes, cudaMemcpyHostToDevice, stream_), "cache replace", err, device_))
            return false;
        claim.idle = false;
        const cudaError_t done = cudaStreamSynchronize(stream_);
        claim.idle = done == cudaSuccess;
        if (!check(done, "cache replace finish", err, device_)) return false;
    }
    slots_[(size_t) in] = s;
    slots_[(size_t) out] = {};
    owned_[(size_t) out] = 0;
    owned_[(size_t) in] = 1;
    return true;
}

bool GlmExpertHelper::fetch(const int* keys, int n, uint8_t* const* dst, std::string& err) {
    if (!link_ || !holds_by_key()) {
        err = "GLM expert helper link: this helper program does not serve a fetch (rebuild maya-glm-helper from this tree)";
        return false;
    }
    if (n <= 0 || n > hlink::kFetchMax) {
        err = "GLM expert helper link: a fetch of " + std::to_string(n) + " experts";
        return false;
    }
    size_t at = 4096;   // (the stage's first page: the call's header)
    for (int i = 0; i < n; ++i) {
        const int key = keys[i];
        if (key < 0 || (size_t) key >= slots_.size() || !owns(key)) {
            err = "GLM expert helper link: a fetch asked for an expert the helper does not hold (" + std::to_string(key) + ")";
            return false;
        }
        at += (slots_[(size_t) key].bytes + 255) & ~(size_t) 255;
    }
    if (at > hlink::kStage) {
        err = "GLM expert helper link: a fetch of " + std::to_string(n) + " experts (" + std::to_string(at) +
             " bytes) is larger than the stage";
        return false;
    }
    // (the stage is one, and the helper is one: nothing else holds either while the bytes travel)
    bool free_now = false;
    if (!pending_.compare_exchange_strong(free_now, true, std::memory_order_acq_rel)) {
        err = "GLM expert helper: fetch while a call is pending"; return false;
    }
    Claim claim{pending_};
    auto* fc = (hlink::FetchCall*) ctl_->stage;
    fc->n = n;
    at = 4096;
    for (int i = 0; i < n; ++i) {
        fc->keys[i] = keys[i];
        fc->off[i] = at;
        at += (slots_[(size_t) keys[i]].bytes + 255) & ~(size_t) 255;
    }
    ctl_->op = hlink::kFetch;
    if (!link_post(err) || !link_wait(err)) return false;
    for (int i = 0; i < n; ++i) std::memcpy(dst[i], ctl_->stage + fc->off[i], slots_[(size_t) keys[i]].bytes);
    return true;
}

const uint8_t* GlmExpertHelper::held(int key, size_t& bytes, std::string& err) const {
    if (key < 0 || (size_t) key >= slots_.size() || !owns(key)) {
        err = "GLM expert helper: it holds no expert " + std::to_string(key);
        return nullptr;
    }
    bytes = slots_[(size_t) key].bytes;
    return slots_[(size_t) key].device != nullptr ? slots_[(size_t) key].device : slots_[(size_t) key].host;
}

// PR #578: complement the primary cache, replacing a cold helper expert only
// with a hotter unowned expert of the SAME layer. Pending primary admissions
// are included in `primary` by the caller before this idle-boundary operation.
std::vector<GlmExpertHelper::Swap> GlmExpertHelper::swaps(const std::vector<uint32_t>& usage,
        const std::vector<int>& primary, int ne, int max_swaps) const {
    std::vector<Swap> result;
    for (size_t base = 0; base < owned_.size(); base += ne) {
        std::vector<std::pair<uint32_t, int>> candidates, victims;
        uint32_t primary_cold = UINT32_MAX;
        for (int e = 0; e < ne; ++e) {
            const int key = (int) base + e;
            if (primary[(size_t) key] >= 0) primary_cold = std::min(primary_cold, usage[(size_t) key]);
            if (owns(key)) victims.emplace_back(usage[(size_t) key], key);
            else if (primary[(size_t) key] < 0 && usage[(size_t) key] >= 2) candidates.emplace_back(usage[(size_t) key], key);
        }
        std::sort(candidates.begin(), candidates.end(), [](auto a, auto b) { return a.first > b.first; });
        std::sort(victims.begin(), victims.end());
        for (size_t i = 0; i < std::min(candidates.size(), victims.size()); ++i) {
            if (victims[i].first > primary_cold || candidates[i].first < victims[i].first + 2u) break;
            result.push_back({candidates[i].first - victims[i].first, candidates[i].second, victims[i].second});
        }
    }
    std::sort(result.begin(), result.end(), [](auto a, auto b) { return a.gain > b.gain; });
    if ((int) result.size() > max_swaps) result.resize((size_t) max_swaps);
    return result;
}

bool GlmExpertHelper::compute(int gu_type, int d_type, size_t down_off, float limit, int ne,
                              const int* keys, const float* weights, const float* x,
                              float* out, std::string& err) {
    return start(nullptr, gu_type, d_type, down_off, limit, ne, keys, weights, x, out, err) && finish(err, false);
}

bool GlmExpertHelper::compute_exl3(const maya::kernels::exl3::ExpertLayout& lay, float limit, int ne,
                                   const int* keys, const float* weights, const float* x,
                                   float* out, std::string& err) {
    return start(&lay, 0, 0, 0, limit, ne, keys, weights, x, out, err) && finish(err, false);
}

bool GlmExpertHelper::enqueue(int gu_type, int d_type, size_t down_off, float limit, int ne,
                              const int* keys, const float* weights, const float* x,
                              float* out, std::string& err) {
    return start(nullptr, gu_type, d_type, down_off, limit, ne, keys, weights, x, out, err);
}

bool GlmExpertHelper::enqueue_exl3(const maya::kernels::exl3::ExpertLayout& lay, float limit, int ne,
                                   const int* keys, const float* weights, const float* x,
                                   float* out, std::string& err) {
    return start(&lay, 0, 0, 0, limit, ne, keys, weights, x, out, err);
}

bool GlmExpertHelper::wait(std::string& err) { return finish(err, true); }

// ---- a verify window's layer in one call (glm_helper_link.hpp kComputeWin) ----

// lead side: the header and the input rows into the control block's stage, then the request.  The call holds
// pending_ until win_wait (as enqueue / wait: no replace and no other call beside it).
bool GlmExpertHelper::win_post(int gu_type, int d_type, size_t down_off, float limit, int T, const int* ne,
                               const int* keys, const float* w, const float* const* x, std::string& err) {
    bool free_now = false;
    if (!pending_.compare_exchange_strong(free_now, true, std::memory_order_acq_rel)) {
        err = "GLM expert helper: a call before this one was not waited for, or a cache replacement runs";
        return false;
    }
    Claim claim{pending_};
    if (win_cap() <= 0 || T < 1 || T > win_cap()) {
        err = "GLM expert helper: no window call for this layer";
        return false;
    }
    win_t0_ = std::chrono::steady_clock::now();
    if (!link_) {
#if defined(MAYA_USE_HIP)
        namespace gf = maya::kernels::glmf;
        const int E = n_embd_;
        constexpr int WT = hlink::kWinTokens;
        int k = 1, experts = 0, distinct = 0;
        size_t bytes = 0;
        bool twice = false;
        const size_t xb = (size_t) E * sizeof(float);
        const size_t xqb = (size_t) E / 32 * 36, hqb = (size_t) 8 * n_ff_ / 32 * 36;
        const size_t o_out = (size_t) WT * xb, o_ptr = 2 * (size_t) WT * xb,
                     o_w = o_ptr + (size_t) WT * 8 * sizeof(unsigned long long);
        auto* ph = (unsigned long long*) (win_h_ + o_ptr);
        auto* wh = (float*) (win_h_ + o_w);
        for (int t = 0; t < T; ++t) {
            if (ne[t] < 0 || ne[t] > 8) {
                err = "GLM expert helper: a window token's route width";
                return false;
            }
            win_pend_ne_[t] = ne[t];
            k = std::max(k, ne[t]);
            for (int i = 0; i < 8; ++i) {
                ph[8 * t + i] = 0ull;
                wh[8 * t + i] = 0.0f;
                if (i >= ne[t]) continue;
                const int key = keys[8 * t + i];
                if (key < 0 || (size_t) key >= slots_.size() || !owns(key)) {
                    err = "GLM expert helper: expert not owned by helper";
                    return false;
                }
                ph[8 * t + i] = (unsigned long long) slots_[(size_t) key].device;
                wh[8 * t + i] = w[8 * t + i];
                bool seen = false;
                for (int j = 0; j < 8 * t + i && !seen; ++j) seen = ph[j] == ph[8 * t + i];
                for (int j = 8 * t; j < 8 * t + i; ++j) twice = twice || ph[j] == ph[8 * t + i];
                if (!seen) bytes += slots_[(size_t) key].bytes, ++distinct;
                ++experts;
            }
            if (ne[t] > 0) std::memcpy(win_h_ + (size_t) t * xb, x[t], xb);
        }
        if (!peer_ready()) g_warm.touch(device_);
        DeviceScope scope(device_);
        if (!scope.ok) { err = scope.error(device_); return false; }
        for (int t = 0; t < T; ++t)
            if (ne[t] > 0)
                gf::quantize_q8_1((const float*) (win_z_ + (size_t) t * xb), win_q_ + (size_t) t * xqb, E, stream_);
        gf::MoeDev mm = plan_;
        mm.plan_ptr = (unsigned long long*) (win_z_ + o_ptr);
        mm.plan_w = (float*) (win_z_ + o_w);
        mm.mt_T = T;
        mm.mt_xq_s = (unsigned int) (xqb / 36);
        mm.mt_hq_s = (unsigned int) (hqb / 36);
        mm.mt_sh_hq_s = 0;
        mm.mt_out_s = (unsigned int) E;
        mm.mt_cpu_s = 0;
        static const int once_env = [] {
            const char* v = std::getenv("MAYA_GLM_WIN_ONCE");
            return v == nullptr ? 0 : v[0] == 'a' ? -1 : std::atoi(v) != 0 ? 1 : 0;
        }();
        const bool once_can = !twice && distinct < experts && T < (int) (sizeof(win_once_) / sizeof(win_once_[0])) &&
                              gf::win_dedup_shape(gu_type, d_type, T, k);
        const int way = !once_can ? 0 : once_env >= 0 ? once_env : 0;
        mm.mt_dedup = way;
        win_pend_launched_ = gf::moe_experts_multi(gu_type, d_type, mm, k, E, n_ff_, limit, down_off, win_q_,
                                                   win_q_ + (size_t) WT * xqb, nullptr, 0, nullptr, 0, nullptr,
                                                   (float*) (win_z_ + o_out), stream_);
        win_pend_T_ = T;
        win_pend_experts_ = experts;
        win_pend_distinct_ = distinct;
        win_pend_bytes_ = bytes;
        win_pend_way_ = way;
        if (!win_pend_launched_) {
            (void) cudaStreamSynchronize(stream_);
            err = "GLM expert helper: the window kernels do not take these expert types";
            return false;
        }
        claim.keep = true;
        return true;
#else
        err = "GLM expert helper: no in-process window call in this build";
        return false;
#endif
    }
    auto* c = (hlink::WinCall*) ctl_->stage;
    float* xr = (float*) (ctl_->stage + hlink::win_x_off());
    int k = 1, experts = 0;
    for (int t = 0; t < T; ++t) {
        if (ne[t] < 0 || ne[t] > 8) {
            err = "GLM expert helper link: a window token's route width";
            return false;
        }
        c->ne[t] = ne[t];
        for (int i = 0; i < ne[t]; ++i) {
            const int key = keys[8 * t + i];
            if (key < 0 || (size_t) key >= slots_.size() || !owns(key)) {
                err = "GLM expert helper: expert not owned by helper";
                return false;
            }
            c->keys[t][i] = key;
            c->w[t][i] = w[8 * t + i];
        }
        if (ne[t] > 0) std::memcpy(xr + (size_t) t * hlink::kMaxEmbd, x[t], (size_t) n_embd_ * sizeof(float));
        k = std::max(k, ne[t]);
        experts += ne[t];
    }
    c->T = T;
    c->k = k;
    c->gpu_ms = 0.0;
    ctl_->op = hlink::kComputeWin;
    ctl_->gu_type = gu_type;
    ctl_->d_type = d_type;
    ctl_->down_off = down_off;
    ctl_->limit = limit;
    if (!link_post(err)) return false;
    if (prof_) {
        win_post_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - win_t0_).count();
        ++win_calls_;
        win_tokens_ += (unsigned long long) T;
        win_experts_ += (unsigned long long) experts;
    }
    claim.keep = true;   // (win_wait releases it)
    return true;
}

bool GlmExpertHelper::win_wait(int T, const int* ne, float* const* out, std::string& err) {
    if (!pending_.load(std::memory_order_acquire)) {
        err = "GLM expert helper: nothing to wait for";
        return false;
    }
    Claim claim{pending_, false};   // (win_post's: released once the helper program answered)
    if (!link_) {
        DeviceScope scope(device_);
        if (!scope.ok) {
            claim.idle = cudaStreamSynchronize(stream_) == cudaSuccess;
            err = scope.error(device_);
            return false;
        }
        const cudaError_t done = cudaStreamSynchronize(stream_);
        claim.idle = done == cudaSuccess;
        if (!check(done, "helper window finish", err, device_)) return false;
        const size_t xb = (size_t) n_embd_ * sizeof(float);
        const size_t o_out = (size_t) hlink::kWinTokens * xb;
        for (int t = 0; t < T; ++t)
            if (ne[t] > 0) std::memcpy(out[t], win_h_ + o_out + (size_t) t * xb, xb);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - win_t0_).count();
        g_warm.sample(ms, win_pend_experts_);
        if (prof_) {
            if (win_pend_way_) ++win_once_calls_;
            win_ms_ += ms;
            ++win_calls_;
            win_tokens_ += (unsigned long long) T;
            win_experts_ += (unsigned long long) win_pend_experts_;
            win_distinct_ += (unsigned long long) win_pend_distinct_;
            win_bytes_ += (unsigned long long) win_pend_bytes_;
        }
        return true;
    }
    const bool ok = link_wait(err);
    claim.idle = ok;   // (a lost helper program keeps the claim: nothing more goes to it)
    if (!ok) return false;
    const float* orow = (const float*) (ctl_->stage + hlink::win_out_off());
    for (int t = 0; t < T; ++t)
        if (ne[t] > 0) std::memcpy(out[t], orow + (size_t) t * hlink::kMaxEmbd, (size_t) n_embd_ * sizeof(float));
    if (prof_) win_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - win_t0_).count();
    return true;
}

// helper program: the tokens' plans and rows into the mapped block, every token's activation quant, then the token
// path's kernels for all the tokens in one gate/up and one down launch (moe_experts_multi: token t's blocks read its
// own plan and rows - compute()'s arithmetic for it; a plan narrower than c.k ends in null entries, which the gate/up
// skips and the down adds as +0 after the token's own terms, the same bits).  x / out: the call's rows, one every
// hlink::kMaxEmbd floats.  MAYA_GLM_HELPER_WIN_CHECK=1: each token once more through compute() and compared bit for
// bit (a mismatch fails the call).
bool GlmExpertHelper::win_run(int gu_type, int d_type, size_t down_off, float limit, const hlink::WinCall& c,
                              const float* x, float* out, std::string& err) {
#if defined(MAYA_USE_HIP)
    namespace gf = maya::kernels::glmf;
    const int T = c.T, E = n_embd_;
    constexpr int WT = hlink::kWinTokens;
    if (win_z_ == nullptr || device_ < 0 || T < 1 || T > WT || c.k < 1 || c.k > 8 || !gf::moe_supported(gu_type) ||
        !gf::moe_supported(d_type)) {
        err = "GLM expert helper: no window call here, or unsupported expert types or route width";
        return false;
    }
    {
    bool free_now = false;
    if (!pending_.compare_exchange_strong(free_now, true, std::memory_order_acq_rel)) {
        err = "GLM expert helper: a call before this one was not waited for, or a cache replacement runs";
        return false;
    }
    Claim claim{pending_};
    const size_t xb = (size_t) E * sizeof(float);
    const size_t xqb = (size_t) E / 32 * 36, hqb = (size_t) 8 * n_ff_ / 32 * 36;
    const size_t o_out = (size_t) WT * xb, o_ptr = 2 * (size_t) WT * xb, o_w = o_ptr + (size_t) WT * 8 * sizeof(unsigned long long);
    auto* ph = (unsigned long long*) (win_h_ + o_ptr);
    auto* wh = (float*) (win_h_ + o_w);
    size_t bytes = 0;
    int experts = 0, distinct = 0;
    bool twice = false;   // a token's plan names an expert twice (never from a route): no unpack-once launch
    for (int t = 0; t < T; ++t) {
        if (c.ne[t] < 0 || c.ne[t] > c.k) {
            err = "GLM expert helper: a window token's route width";
            return false;
        }
        for (int i = 0; i < 8; ++i) {
            ph[8 * t + i] = 0ull;
            wh[8 * t + i] = 0.0f;
            if (i >= c.ne[t]) continue;
            const int key = c.keys[t][i];
            if (key < 0 || (size_t) key >= slots_.size() || !owns(key)) {
                err = "GLM expert helper: expert not owned by helper";
                return false;
            }
            ph[8 * t + i] = (unsigned long long) slots_[(size_t) key].device;
            wh[8 * t + i] = c.w[t][i];
            bool seen = false;
            for (int j = 0; j < 8 * t + i && !seen; ++j) seen = ph[j] == ph[8 * t + i];
            for (int j = 8 * t; j < 8 * t + i; ++j) twice = twice || ph[j] == ph[8 * t + i];
            if (!seen) bytes += slots_[(size_t) key].bytes, ++distinct;
            ++experts;
        }
        if (c.ne[t] > 0) std::memcpy(win_h_ + (size_t) t * xb, x + (size_t) t * hlink::kMaxEmbd, xb);
    }
    if (!peer_ready()) g_warm.touch(device_);
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < T; ++t)
        if (c.ne[t] > 0)
            gf::quantize_q8_1((const float*) (win_z_ + (size_t) t * xb), win_q_ + (size_t) t * xqb, E, stream_);
    gf::MoeDev mm = plan_;   // (its flags: kWinTokens zero words - no CPU part for any token)
    mm.plan_ptr = (unsigned long long*) (win_z_ + o_ptr);
    mm.plan_w = (float*) (win_z_ + o_w);
    mm.mt_T = T;
    mm.mt_xq_s = (unsigned int) (xqb / 36);
    mm.mt_hq_s = (unsigned int) (hqb / 36);
    mm.mt_sh_hq_s = 0;
    mm.mt_out_s = (unsigned int) E;
    mm.mt_cpu_s = 0;
    // MAYA_GLM_WIN_ONCE=1: an expert several tokens routed is unpacked once for all of them (the same bits per token).
    // auto: this window size's calls that share an expert run both ways in turn, the faster stays.  Off by default: on
    // a Radeon 8065S it only wins when most experts are shared (a 3-token window measured 40.0 us an expert-token
    // against 36.2)
    static const int once_env = [] {
        const char* v = std::getenv("MAYA_GLM_WIN_ONCE");
        return v == nullptr ? 0 : v[0] == 'a' ? -1 : std::atoi(v) != 0 ? 1 : 0;
    }();
    const bool once_can = !twice && distinct < experts && T < (int) (sizeof(win_once_) / sizeof(win_once_[0])) &&
                          gf::win_dedup_shape(gu_type, d_type, T, c.k);
    WinOnce* wo = once_can && once_env < 0 && win_once_[T].choice < 0 ? &win_once_[T] : nullptr;
    const int way = !once_can ? 0 : once_env >= 0 ? once_env : wo != nullptr ? (wo->n[0] > wo->n[1] ? 1 : 0)
                                                                            : win_once_[T].choice;
    mm.mt_dedup = way;
    const bool launched = gf::moe_experts_multi(gu_type, d_type, mm, c.k, E, n_ff_, limit, down_off, win_q_,
                                                win_q_ + (size_t) WT * xqb, nullptr, 0, nullptr, 0, nullptr,
                                                (float*) (win_z_ + o_out), stream_);
    const cudaError_t done = cudaStreamSynchronize(stream_);
    claim.idle = done == cudaSuccess;
    if (!check(done, "helper window finish", err, device_)) return false;
    if (!launched) {
        err = "GLM expert helper: the window kernels do not take these expert types";
        return false;
    }
    if (wo != nullptr) {
        constexpr int kBlk = 32, kBlocks = 6;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const int b = wo->n[way] / kBlk;
        wo->blk_ms[way][b] += ms;
        wo->blk_ex[way][b] += (double) experts;
        ++wo->n[way];
        if (wo->n[0] >= kBlk * kBlocks && wo->n[1] >= kBlk * kBlocks) {
            double per[2];
            for (int v = 0; v < 2; ++v) {   // (the slowest block dropped: a stall is not the kernels)
                double sm = 0.0, se = 0.0, worst = -1.0;
                int wb = 0;
                for (int i = 0; i < kBlocks; ++i) {
                    const double r = wo->blk_ms[v][i] / wo->blk_ex[v][i];
                    if (r > worst) worst = r, wb = i;
                }
                for (int i = 0; i < kBlocks; ++i)
                    if (i != wb) sm += wo->blk_ms[v][i], se += wo->blk_ex[v][i];
                per[v] = sm / se;
            }
            wo->choice = per[1] < per[0] ? 1 : 0;
            std::fprintf(stderr, "glm helper: a window layer's shared experts measured (%d tokens) - unpacked per token "
                                 "%.1f us an expert-token, once %.1f us -> %s (MAYA_GLM_WIN_ONCE=1 / 0 force)\n",
                         T, per[0] * 1e3, per[1] * 1e3, wo->choice ? "once" : "per token");
        }
    }
    g_warm.sample(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), experts);
    for (int t = 0; t < T; ++t)
        if (c.ne[t] > 0) std::memcpy(out + (size_t) t * hlink::kMaxEmbd, win_h_ + o_out + (size_t) t * xb, xb);
    if (prof_) {
        if (way) ++win_once_calls_;
        win_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++win_calls_;
        win_tokens_ += (unsigned long long) T;
        win_experts_ += (unsigned long long) experts;
        win_distinct_ += (unsigned long long) distinct;
        win_bytes_ += (unsigned long long) bytes;
    }
    }
    static const bool self_check = [] {
        const char* v = std::getenv("MAYA_GLM_HELPER_WIN_CHECK");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (self_check) {
        static unsigned long long checked = 0, bad = 0;
        std::vector<float> one((size_t) E);
        for (int t = 0; t < T; ++t) {
            if (c.ne[t] <= 0) continue;
            if (!compute(gu_type, d_type, down_off, limit, c.ne[t], c.keys[t], c.w[t], x + (size_t) t * hlink::kMaxEmbd,
                         one.data(), err)) return false;
            ++checked;
            if (std::memcmp(one.data(), out + (size_t) t * hlink::kMaxEmbd, (size_t) E * sizeof(float)) != 0) ++bad;
        }
        if (bad != 0) {
            err = "GLM expert helper: a window call's token differs from its own call (" + std::to_string(bad) + " of " +
                  std::to_string(checked) + " so far)";
            return false;
        }
        if ((checked & (checked - 1)) == 0 || checked % 20000 < (unsigned long long) T)
            std::fprintf(stderr, "glm helper window check: %llu tokens equal their own calls bit for bit\n", checked);
    }
    return true;
#else
    (void) gu_type, (void) d_type, (void) down_off, (void) limit, (void) c, (void) x, (void) out;
    err = "GLM expert helper: no window call in this build";
    return false;
#endif
}

// The first half of a call - xl: an EXL3 pack's layout (compute_exl3), null: native GGUF experts of gu_type / d_type
// (compute): the input and the plan up, the kernels, and the result's copy into out, all on the helper's stream.  The
// call holds pending_ from here to its wait (Claim), so no replace or other call overlaps it.  A failure after anything
// was queued waits for the stream (nothing may land in out later; on the helper's device, current here) and leaves
// nothing pending - unless that wait failed too (the claim then stays until close()).
bool GlmExpertHelper::start(const maya::kernels::exl3::ExpertLayout* xl, int gu_type, int d_type, size_t down_off,
                            float limit, int ne, const int* keys, const float* weights, const float* x,
                            float* out, std::string& err) {
    namespace gf = maya::kernels::glmf;
    namespace x3 = maya::kernels::exl3;
    bool free_now = false;
    if (!pending_.compare_exchange_strong(free_now, true, std::memory_order_acq_rel)) {
        err = "GLM expert helper: a call before this one was not waited for, or a cache replacement runs";
        return false;
    }
    Claim claim{pending_};
    if (device_ < 0 || ne < 1 || ne > 8 ||
        (xl == nullptr && (!gf::moe_supported(gu_type) || !gf::moe_supported(d_type)))) {
        err = "GLM expert helper: unsupported expert types or route width";
        return false;
    }
    unsigned long long ptr[8] = {};
    for (int i = 0; i < ne; ++i) {
        if (keys[i] < 0 || (size_t) keys[i] >= slots_.size() || !owns(keys[i])) {
            err = "GLM expert helper: expert not owned by helper"; return false;
        }
        ptr[i] = (unsigned long long) slots_[(size_t) keys[i]].device;
    }
    size_t bytes = 0;
    for (int i = 0; i < ne; ++i) bytes += slots_[(size_t) keys[i]].bytes;
    if (link_) {
        const auto t0 = std::chrono::steady_clock::now();
        ctl_->op = xl != nullptr ? hlink::kComputeX3 : hlink::kCompute;
        if (xl != nullptr) {   // (an EXL3 pack: the layer's blob layout with the call)
            for (int r = 0; r < 3; ++r) {
                ctl_->x3_suh[r] = xl->suh[r];
                ctl_->x3_svh[r] = xl->svh[r];
                ctl_->x3_trellis[r] = xl->trellis[r];
                ctl_->x3_k2[r] = xl->k2[r];
                ctl_->x3_gg[r] = xl->gg_type[r];
            }
            ctl_->x3_cb = xl->cb;
            ctl_->x3_fmt = xl->fmt;
        }
        ctl_->ne = ne;
        ctl_->gu_type = gu_type;
        ctl_->d_type = d_type;
        ctl_->down_off = down_off;
        ctl_->limit = limit;
        for (int i = 0; i < ne; ++i) ctl_->keys[i] = keys[i], ctl_->w[i] = weights[i];
        std::memcpy(ctl_->x, x, (size_t) n_embd_ * sizeof(float));
        if (!link_post(err)) return false;
        pend_ = {};
        pend_.ne = ne;
        pend_.bytes = bytes;
        pend_.out = out;
        pend_.t0 = t0;
        pend_.t1 = std::chrono::steady_clock::now();
        claim.keep = true;
        return true;
    }
    if (integrated_ && !peer_ready()) g_warm.touch(device_);
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const auto t0 = std::chrono::steady_clock::now();
    // (EXL3: the family's launch failures only print and count - DS4_HELPER's check, around this call's kernels)
    const int x3_errors = xl != nullptr ? x3::launch_errors() : 0;
    const auto failed = [&] {   // (err is set)
        claim.idle = cudaStreamSynchronize(stream_) == cudaSuccess;
        return false;
    };
    if (prof_ && !check(cudaEventRecord(ev_[0], stream_), "helper profile event", err, device_)) return failed();
    if (zero_copy_) {
        std::memcpy(x_h_, x, (size_t) n_embd_ * sizeof(float));
        std::memcpy(plan_ptr_h_, ptr, (size_t) ne * sizeof(ptr[0]));
        std::memcpy(plan_w_h_, weights, (size_t) ne * sizeof(float));
    } else if (!check(cudaMemcpyAsync(x_, x, (size_t) n_embd_ * sizeof(float), cudaMemcpyHostToDevice, stream_),
                      "helper input", err, device_) ||
               !check(cudaMemcpyAsync(plan_.plan_ptr, ptr, (size_t) ne * sizeof(ptr[0]), cudaMemcpyHostToDevice, stream_),
                      "helper pointers", err, device_) ||
               !check(cudaMemcpyAsync(plan_.plan_w, weights, (size_t) ne * sizeof(float), cudaMemcpyHostToDevice, stream_),
                      "helper weights", err, device_)) return failed();
    const gf::MoeDev& plan = zero_copy_ ? zplan_ : plan_;
    if (prof_ && !check(cudaEventRecord(ev_[1], stream_), "helper profile event", err, device_)) return failed();
    if (xl != nullptr) {
        // EXL3: gate/up/swiglu and down over the F32 input (no quantize: its stage times 0), the weighted sum in plan
        // order - the trunk's own decode call (glm_fast_path.cu's fast_moe_experts) without the CPU part and the
        // shared expert; h in the stream's scratch
        x3::MoeArgs xa;
        xa.plan_ptr = plan.plan_ptr;
        xa.plan_w = plan.plan_w;
        xa.lay = *xl;
        xa.k = ne;
        xa.n_embd = n_embd_;
        xa.n_ff = n_ff_;
        xa.limit = limit;
        if (prof_ && !check(cudaEventRecord(ev_[2], stream_), "helper profile event", err, device_)) return failed();
        x3::moe_gate_up(xa, zero_copy_ ? x_z_ : x_, nullptr, stream_);
        if (prof_ && !check(cudaEventRecord(ev_[3], stream_), "helper profile event", err, device_)) return failed();
        x3::moe_down(xa, nullptr, nullptr, zero_copy_ ? out_z_ : out_, stream_);
    } else {
        gf::quantize_q8_1(zero_copy_ ? x_z_ : x_, xq_, n_embd_, stream_);
        if (prof_ && !check(cudaEventRecord(ev_[2], stream_), "helper profile event", err, device_)) return failed();
        gf::moe_gate_up(gu_type, plan, ne, n_embd_, n_ff_, limit, xq_, hq_, nullptr, 0, nullptr, 0, nullptr, stream_);
        if (prof_ && !check(cudaEventRecord(ev_[3], stream_), "helper profile event", err, device_)) return failed();
        gf::moe_down(d_type, plan, ne, n_embd_, n_ff_, down_off, hq_, nullptr, zero_copy_ ? out_z_ : out_, stream_);
    }
    if (prof_ && !check(cudaEventRecord(ev_[4], stream_), "helper profile event", err, device_)) return failed();
    if (!zero_copy_ && !check(cudaMemcpyAsync(out, out_, (size_t) n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                              "helper result", err, device_)) return failed();
    if (prof_ && !check(cudaEventRecord(ev_[5], stream_), "helper profile event", err, device_)) return failed();
    pend_ = Pending{xl != nullptr, x3_errors, ne, bytes, out, t0, std::chrono::steady_clock::now()};
    claim.keep = true;   // (finish() releases it)
    return true;
}

// The second half: wait for the stream, then the EXL3 launch check, the zero-copy result's copy and the profile.
// split: a caller's own wait (enqueue / wait) - the time between the two halves counts apart (the caller's work
// beside the helper), not as waiting.  The call's claim on pending_ is released on the way out, only once the stream
// has been synchronized: nothing is pending afterwards, whatever the outcome - unless no synchronize succeeded (the
// claim then stays until close(), and out may still be written).
bool GlmExpertHelper::finish(std::string& err, bool split) {
    namespace x3 = maya::kernels::exl3;
    if (!pending_.load(std::memory_order_acquire)) {
        err = "GLM expert helper: nothing to wait for";
        return false;
    }
    Claim claim{pending_, false};   // (this call's, taken in start(): released when the stream is idle)
    const Pending p = pend_;
    if (link_) {
        const auto tw = split ? std::chrono::steady_clock::now() : p.t1;
        const bool ok = link_wait(err);
        claim.idle = ok;   // (a lost helper program keeps the claim: nothing more goes to it)
        if (!ok) return false;
        std::memcpy(p.out, ctl_->out, (size_t) n_embd_ * sizeof(float));
        if (prof_) {
            const auto t3 = std::chrono::steady_clock::now();
            enqueue_ms_ += std::chrono::duration<double, std::milli>(p.t1 - p.t0).count();
            wait_ms_ += std::chrono::duration<double, std::milli>(t3 - tw).count();
            ++calls_;
            experts_ += (unsigned long long) p.ne;
            bytes_ += (unsigned long long) p.bytes;
            if (split) {
                ++split_calls_;
                beside_ms_ += std::chrono::duration<double, std::milli>(tw - p.t1).count();
            }
            const auto sec = std::chrono::duration_cast<std::chrono::seconds>(t3.time_since_epoch()).count();
            if (sec != prof_sec_ && sec_calls_ > 0) {
                std::fprintf(stderr, "glm helper link sec %d %lld: %llu calls, block %.3f ms a call, wait %.3f\n", child_,
                             (long long) prof_sec_, sec_calls_, sec_block_ms_ / (double) sec_calls_,
                             sec_wait_ms_ / (double) sec_calls_);
                sec_calls_ = 0, sec_block_ms_ = sec_wait_ms_ = 0;
            }
            prof_sec_ = (unsigned long long) sec;
            ++sec_calls_;
            sec_block_ms_ += std::chrono::duration<double, std::milli>(p.t1 - p.t0).count();
            sec_wait_ms_ += std::chrono::duration<double, std::milli>(t3 - tw).count();
        }
        return true;
    }
    DeviceScope scope(device_);
    if (!scope.ok) {
        // The helper's device could not be made current, yet nothing of this call may land in out (or read a slot)
        // once the caller has seen it fail: synchronize the stream from the device that is current.  A stream belongs
        // to the device (context) it was made on, and synchronizing it waits on that context whichever is current -
        // the multi-device rules restrict kernel launches and cudaEventRecord to the stream's device, not waits (cf.
        // cudaEventSynchronize / cudaStreamWaitEvent across devices; cuStreamSynchronize takes no context).  Should
        // that wait fail all the same, the claim stays: no enqueue or replace touches the stream until close().
        claim.idle = cudaStreamSynchronize(stream_) == cudaSuccess;
        err = scope.error(device_);
        return false;
    }
    const auto tw = split ? std::chrono::steady_clock::now() : p.t1;
    const cudaError_t done = cudaStreamSynchronize(stream_);
    claim.idle = done == cudaSuccess;
    if (!check(done, "helper finish", err, device_)) return false;
    if (p.exl3 && x3::launch_errors() != p.x3_errors) {
        err = "CUDA" + std::to_string(device_) + " experts: the helper's EXL3 kernels did not run (exl3 launch errors " +
              std::to_string(p.x3_errors) + " -> " + std::to_string(x3::launch_errors()) + ")";
        return false;
    }
    const auto t2 = std::chrono::steady_clock::now();
    if (zero_copy_) std::memcpy(p.out, out_h_, (size_t) n_embd_ * sizeof(float));   // (the result's copy, on the host)
    const auto t3 = std::chrono::steady_clock::now();
    last_gpu_ms_ = -1.0;
    if (prof_) {
        float ms[5] = {};
        for (int k = 0; k < 5; ++k)
            if (!check(cudaEventElapsedTime(&ms[k], ev_[k], ev_[k + 1]), "helper profile timing", err, device_)) return false;
        last_gpu_ms_ = 0.0;
        for (int k = 0; k < 5; ++k) stage_ms_[k] += ms[k], last_gpu_ms_ += ms[k];
        enqueue_ms_ += std::chrono::duration<double, std::milli>(p.t1 - p.t0).count();
        wait_ms_ += std::chrono::duration<double, std::milli>(t2 - tw).count();
        out_ms_ += std::chrono::duration<double, std::milli>(t3 - t2).count();
        ++calls_;
        experts_ += (unsigned long long) p.ne;
        bytes_ += (unsigned long long) p.bytes;
        if (split) {
            ++split_calls_;
            beside_ms_ += std::chrono::duration<double, std::milli>(tw - p.t1).count();
        }
    }
    return true;
}

void GlmExpertHelper::peer_sync() {
    if (!peer_in_flight_ || peer_stream_ == nullptr || device_ < 0) return;
    DeviceScope scope(device_);
    if (scope.ok) (void) cudaStreamSynchronize(peer_stream_);
    peer_in_flight_ = false;
}

void GlmExpertHelper::peer_abort() {
    if (peer_mb_host_ != nullptr) {
        std::atomic_thread_fence(std::memory_order_release);
        peer_mb_host_->abort_flag = 1u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

void GlmExpertHelper::peer_close() {
    if (peer_mb_host_ == nullptr && peer_stream_ == nullptr) return;
    peer_abort();
    if (device_ >= 0) {
        DeviceScope scope(device_);
        if (scope.ok) {
            if (peer_stream_ != nullptr) (void) cudaStreamSynchronize(peer_stream_);
            for (int t = 0; t <= maya::kernels::glm_hip_mb::kMaxTok; ++t) peer_graph_[t] = CapturedGraph{};
            peer_draft_graph_ = CapturedGraph{};
            if (peer_base_seq_d_ != nullptr) cudaFree(peer_base_seq_d_);
            if (peer_plan_ptr_d_ != nullptr) cudaFree(peer_plan_ptr_d_);
            if (peer_plan_w_d_ != nullptr) cudaFree(peer_plan_w_d_);
            if (peer_xq_d_ != nullptr) cudaFree(peer_xq_d_);
            if (peer_hq_d_ != nullptr) cudaFree(peer_hq_d_);
            if (peer_out_d_ != nullptr) cudaFree(peer_out_d_);
            if (peer_skip_d_ != nullptr) cudaFree(peer_skip_d_);
            if (peer_stream_ != nullptr) cudaStreamDestroy(peer_stream_);
        }
    }
    if (peer_mb_host_ != nullptr) cudaFreeHost(peer_mb_host_);
    peer_mb_host_ = peer_mb_lead_ = peer_mb_hlp_ = nullptr;
    peer_stream_ = nullptr;
    peer_base_seq_d_ = nullptr;
    peer_plan_ptr_d_ = nullptr;
    peer_plan_w_d_ = nullptr;
    peer_xq_d_ = nullptr;
    peer_hq_d_ = nullptr;
    peer_out_d_ = nullptr;
    peer_skip_d_ = nullptr;
    peer_draft_ready_ = false;
    peer_layers_.clear();
    peer_graph_failed_ = false;
    peer_in_flight_ = false;
}

bool GlmExpertHelper::peer_open(int lead_dev, const std::vector<maya::kernels::glm_hip_mb::PeerLayerDesc>& layers,
                                std::string& err) {
#if defined(MAYA_USE_HIP)
    namespace mb = maya::kernels::glm_hip_mb;
    peer_close();
    if (!mb::enabled() || link_ || !integrated_ || device_ < 0 || lead_dev < 0 || lead_dev == device_ ||
        layers.empty() || n_embd_ <= 0 || n_embd_ > maya::kernels::glmf::kMaxEmbd) {
        return false;
    }
    static_assert(sizeof(maya::kernels::glmf::CpuAnswer) % sizeof(float) == 0, "CpuAnswer stride");
    void* host_p = nullptr;
    if (hipHostMalloc(&host_p, sizeof(mb::PeerMailbox),
                      hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    std::memset(host_p, 0, sizeof(mb::PeerMailbox));
    peer_mb_host_ = (mb::PeerMailbox*) host_p;

    {
        DeviceScope ls(lead_dev);
        void* lp = nullptr;
        if (!ls.ok || cudaHostGetDevicePointer(&lp, host_p, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            peer_close();
            return false;
        }
        peer_mb_lead_ = (mb::PeerMailbox*) lp;
    }

    DeviceScope hs(device_);
    void* hp = nullptr;
    const size_t xq_bytes = (size_t) (n_embd_ / 32) * 36;
    const size_t hq_bytes = (size_t) 8 * (size_t) (n_ff_ / 32) * 36;
    if (!hs.ok || cudaHostGetDevicePointer(&hp, host_p, 0) != cudaSuccess ||
        cudaStreamCreateWithFlags(&peer_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc((void**) &peer_base_seq_d_, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void**) &peer_plan_ptr_d_, (size_t) mb::kMaxTok * 8 * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc((void**) &peer_plan_w_d_, (size_t) mb::kMaxTok * 8 * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &peer_xq_d_, (size_t) mb::kMaxTok * xq_bytes) != cudaSuccess ||
        cudaMalloc((void**) &peer_hq_d_, (size_t) mb::kMaxTok * hq_bytes) != cudaSuccess ||
        cudaMalloc((void**) &peer_out_d_, (size_t) mb::kMaxTok * (size_t) n_embd_ * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &peer_skip_d_, sizeof(int)) != cudaSuccess) {
        (void) cudaGetLastError();
        peer_close();
        return false;
    }
    peer_mb_hlp_ = (mb::PeerMailbox*) hp;
    peer_layers_ = layers;
    std::fprintf(stderr, "glm helper: direct GPU-to-GPU coherent peer mailbox active on CUDA%d (%zu MoE layers, "
                         "%.0f KB, MAYA_GLM_PEER_MB=0: off)\n",
                 device_, peer_layers_.size(), (double) sizeof(mb::PeerMailbox) / 1024.0);
    return true;
#else
    (void) lead_dev;
    (void) layers;
    (void) err;
    return false;
#endif
}

bool GlmExpertHelper::peer_launch(int T, uint32_t base_seq, std::string& err) {
#if defined(MAYA_USE_HIP)
    namespace mb = maya::kernels::glm_hip_mb;
    namespace gf = maya::kernels::glmf;
    if (!peer_ready() || T < 1 || T > mb::kMaxTok) {
        err = "glm helper peer_launch: invalid state or T";
        return false;
    }
    DeviceScope hs(device_);
    if (!hs.ok) {
        err = hs.error(device_);
        return false;
    }
    const int xq_bytes = (n_embd_ / 32) * 36;
    const size_t hq_bytes = (size_t) 8 * (size_t) (n_ff_ / 32) * 36;
    const auto enqueue_body = [&]() -> bool {
        gf::set_skip(peer_skip_d_);
        gf::MoeDev mm = plan_;
        mm.plan_ptr = (unsigned long long*) peer_plan_ptr_d_;
        mm.plan_w = peer_plan_w_d_;
        mm.skip = peer_skip_d_;
        mm.mt_T = T;
        mm.mt_xq_s = (unsigned int) (xq_bytes / 36);
        mm.mt_hq_s = (unsigned int) (hq_bytes / 36);
        mm.mt_sh_hq_s = 0;
        mm.mt_out_s = (unsigned int) n_embd_;
        mm.mt_cpu_s = 0;
        mm.mt_dedup = 0;
        for (int idx = 0; idx < (int) peer_layers_.size(); ++idx) {
            const auto& L = peer_layers_[(size_t) idx];
            mb::launch_wait_setup(peer_mb_hlp_, peer_base_seq_d_, idx, T, xq_bytes,
                                  peer_plan_ptr_d_, peer_plan_w_d_, peer_xq_d_, peer_skip_d_, peer_stream_);
            if (T == 1) {
                if (!maya::kernels::glm_hip_down::moe_gate_up_dedup(L.gu_type, mm, 8, n_embd_, L.n_ff, L.limit,
                                                                    peer_xq_d_, peer_hq_d_, peer_stream_))
                    gf::moe_gate_up(L.gu_type, mm, 8, n_embd_, L.n_ff, L.limit, peer_xq_d_, peer_hq_d_,
                                    nullptr, 0, nullptr, 0, nullptr, peer_stream_);
                if (!maya::kernels::glm_hip_down::moe_down(L.d_type, mm, 8, n_embd_, L.n_ff, L.down_off,
                                                           peer_hq_d_, nullptr, peer_out_d_, peer_stream_))
                    gf::moe_down(L.d_type, mm, 8, n_embd_, L.n_ff, L.down_off, peer_hq_d_, nullptr,
                                 peer_out_d_, peer_stream_);
            } else {
                const bool can_dedup = maya::kernels::glm_hip_down::supported(L.d_type, n_embd_, L.n_ff) &&
                                       maya::kernels::glm_hip_down::moe_gate_up_dedup(
                                           L.gu_type, mm, 8, n_embd_, L.n_ff, L.limit, peer_xq_d_, peer_hq_d_, peer_stream_);
                if (can_dedup) {
                    maya::kernels::glm_hip_down::moe_down_multi(L.d_type, mm, 8, n_embd_, L.n_ff, L.down_off,
                                                                peer_hq_d_, nullptr, peer_out_d_, peer_stream_);
                } else if (!gf::moe_experts_multi(L.gu_type, L.d_type, mm, 8, n_embd_, L.n_ff, L.limit, L.down_off,
                                                  peer_xq_d_, peer_hq_d_, nullptr, 0, nullptr, 0, nullptr,
                                                  peer_out_d_, peer_stream_)) {
                    gf::set_skip(nullptr);
                    err = "glm helper peer_launch: moe_experts_multi unsupported types";
                    return false;
                }
            }
            mb::launch_signal_done(peer_mb_hlp_, peer_base_seq_d_, idx, T, peer_out_d_, n_embd_, peer_stream_);
        }
        gf::set_skip(nullptr);
        return true;
    };

    if (!peer_graph_failed_ && !peer_graph_[T].valid()) {
        std::string gerr;
        if (peer_graph_[T].begin(peer_stream_, gerr) && enqueue_body() && peer_graph_[T].end(peer_stream_, gerr)) {
            std::fprintf(stderr, "glm helper: captured 42-layer peer HIP graph for T=%d (%zu nodes)\n",
                         T, peer_graph_[T].nodes());
        } else {
            (void) cudaGetLastError();
            peer_graph_[T] = CapturedGraph{};
            peer_graph_failed_ = true;
            std::fprintf(stderr, "glm helper: peer HIP graph capture failed for T=%d (%s) - using direct launches\n",
                         T, gerr.c_str());
        }
    }

    if (peer_mb_host_->abort_flag != 0u) {
        (void) cudaStreamSynchronize(peer_stream_);
        peer_mb_host_->abort_flag = 0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    mb::launch_set_base(peer_base_seq_d_, base_seq, peer_stream_);
    peer_in_flight_ = true;
    if (!peer_graph_failed_ && peer_graph_[T].valid()) {
        return peer_graph_[T].launch(peer_stream_, err);
    }
    return enqueue_body();
#else
    (void) T;
    (void) base_seq;
    (void) err;
    return false;
#endif
}

void GlmExpertHelper::peer_open_draft(const maya::kernels::glm_hip_mb::PeerLayerDesc& draft_layer) {
    if (peer_mb_host_ == nullptr || draft_layer.n_ff <= 0 || draft_layer.n_ff > n_ff_) return;
    peer_draft_layer_ = draft_layer;
    peer_draft_ready_ = true;
}

bool GlmExpertHelper::peer_launch_draft(uint32_t seq, std::string& err) {
#if defined(MAYA_USE_HIP)
    namespace mb = maya::kernels::glm_hip_mb;
    namespace gf = maya::kernels::glmf;
    if (!peer_draft_ready()) {
        err = "glm helper peer_launch_draft: not ready";
        return false;
    }
    DeviceScope hs(device_);
    if (!hs.ok) {
        err = hs.error(device_);
        return false;
    }
    const int xq_bytes = (n_embd_ / 32) * 36;
    const size_t hq_bytes = (size_t) 8 * (size_t) (n_ff_ / 32) * 36;
    const auto& L = peer_draft_layer_;
    const auto enqueue_body = [&]() -> bool {
        gf::set_skip(peer_skip_d_);
        gf::MoeDev mm = plan_;
        mm.plan_ptr = (unsigned long long*) peer_plan_ptr_d_;
        mm.plan_w = peer_plan_w_d_;
        mm.skip = peer_skip_d_;
        mm.mt_T = 1;
        mm.mt_xq_s = (unsigned int) (xq_bytes / 36);
        mm.mt_hq_s = (unsigned int) (hq_bytes / 36);
        mm.mt_sh_hq_s = 0;
        mm.mt_out_s = (unsigned int) n_embd_;
        mm.mt_cpu_s = 0;
        mm.mt_dedup = 0;
        mb::launch_wait_setup(peer_mb_hlp_, peer_base_seq_d_, 0, 1, xq_bytes,
                              peer_plan_ptr_d_, peer_plan_w_d_, peer_xq_d_, peer_skip_d_, peer_stream_);
        if (!maya::kernels::glm_hip_down::moe_gate_up_dedup(L.gu_type, mm, 8, n_embd_, L.n_ff, L.limit,
                                                            peer_xq_d_, peer_hq_d_, peer_stream_))
            gf::moe_gate_up(L.gu_type, mm, 8, n_embd_, L.n_ff, L.limit, peer_xq_d_, peer_hq_d_,
                            nullptr, 0, nullptr, 0, nullptr, peer_stream_);
        if (!maya::kernels::glm_hip_down::moe_down(L.d_type, mm, 8, n_embd_, L.n_ff, L.down_off,
                                                   peer_hq_d_, nullptr, peer_out_d_, peer_stream_))
            gf::moe_down(L.d_type, mm, 8, n_embd_, L.n_ff, L.down_off, peer_hq_d_, nullptr,
                         peer_out_d_, peer_stream_);
        mb::launch_signal_done(peer_mb_hlp_, peer_base_seq_d_, 0, 1, peer_out_d_, n_embd_, peer_stream_);
        gf::set_skip(nullptr);
        return true;
    };
    if (!peer_graph_failed_ && !peer_draft_graph_.valid()) {
        std::string gerr;
        if (peer_draft_graph_.begin(peer_stream_, gerr) && enqueue_body() && peer_draft_graph_.end(peer_stream_, gerr)) {
            std::fprintf(stderr, "glm helper: captured 1-layer draft peer HIP graph (%zu nodes)\n",
                         peer_draft_graph_.nodes());
        } else {
            (void) cudaGetLastError();
            peer_draft_graph_ = CapturedGraph{};
        }
    }
    if (peer_mb_host_->abort_flag != 0u) {
        (void) cudaStreamSynchronize(peer_stream_);
        peer_mb_host_->abort_flag = 0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    mb::launch_set_base(peer_base_seq_d_, seq, peer_stream_);
    peer_in_flight_ = true;
    if (!peer_graph_failed_ && peer_draft_graph_.valid()) {
        return peer_draft_graph_.launch(peer_stream_, err);
    }
    return enqueue_body();
#else
    (void) seq;
    (void) err;
    return false;
#endif
}

void GlmExpertHelper::close() {
    peer_close();
    pf_worker_stop();
    g_warm.stop();
    if (device_ < 0) return;
    if (link_) {
        if (prof_ && win_calls_ > 0)
            std::fprintf(stderr, "glm helper link prof: %llu window calls, %.2f tokens and %.2f experts a call: host "
                                 "%.3f ms a call (post %.3f, the rest waiting and the rows' copies)\n", win_calls_,
                         (double) win_tokens_ / (double) win_calls_, (double) win_experts_ / (double) win_calls_,
                         win_ms_ / (double) win_calls_, win_post_ms_ / (double) win_calls_);
        win_calls_ = win_tokens_ = win_experts_ = win_distinct_ = win_bytes_ = 0;
        win_ms_ = win_post_ms_ = 0;
        if (prof_ && calls_ > 0)
            std::fprintf(stderr, "glm helper link prof: %llu calls, %.2f experts a call: host %.3f ms a call (post %.3f, "
                                 "wait %.3f), %llu split calls, %.3f ms a split call between the halves\n", calls_,
                         (double) experts_ / (double) calls_, (enqueue_ms_ + wait_ms_) / (double) calls_,
                         enqueue_ms_ / (double) calls_, wait_ms_ / (double) calls_, split_calls_,
                         split_calls_ ? beside_ms_ / (double) split_calls_ : 0.0);
        close_link();
        calls_ = experts_ = bytes_ = split_calls_ = 0;
        enqueue_ms_ = wait_ms_ = out_ms_ = beside_ms_ = 0;
        sec_calls_ = 0, sec_block_ms_ = sec_wait_ms_ = 0;
        pending_.store(false, std::memory_order_release);
        pend_ = {};
        device_ = -1;
        capacity_ = used_ = 0;
        slots_.clear();
        owned_.clear();
        return;
    }
    {   // the helper program's prompt scratch
        DeviceScope scope(device_);
        if (stream_ != nullptr && pf_scratch_ != nullptr) cudaStreamSynchronize(stream_);
        if (pf_scratch_ != nullptr) cudaFree(pf_scratch_);
        if (pf_bnd_h_ != nullptr) cudaFreeHost(pf_bnd_h_);
        if (pf_fx_ != nullptr) cudaFree(pf_fx_);
        if (pf_staged_ != nullptr) cudaFree(pf_staged_);
        if (pf_out_vram_ != nullptr) cudaFree(pf_out_vram_);
        if (pf_off_h_ != nullptr) cudaFreeHost(pf_off_h_);
        pf_fx_ = nullptr;
        pf_out_vram_ = nullptr;
        pf_out_vram_T_ = 0;
        pf_off_h_ = pf_off_d_ = nullptr;
        pf_fx_T_ = 0;
        delete (maya::prefill::mmq::Context*) pf_mq_;
        pf_scratch_ = nullptr;
        pf_bnd_h_ = pf_bnd_d_ = nullptr;
        pf_mq_ = nullptr;
        pf_scratch_bytes_ = 0;
        pf_win_ = 0;
        pf_staged_ = nullptr;
        pf_staged_bytes_ = 0;
        pf_staged_slots_ = 0;
        if (pf_local_ && pf_ != nullptr) cudaFreeHost(pf_);
        pf_ = pf_dev_ = pf_lead_dev_ = nullptr;
        pf_local_ = false;
        pf_rows_ = hlink::PfRows::F32;
        pf_bytes_ = 0;
        pf_cap_ = 0;
        lead_device_ = -1;
    }
    if (prof_ && calls_ > 0) {
        const double n = (double) calls_, kernels_ms = stage_ms_[2] + stage_ms_[3];
        std::fprintf(stderr, "glm helper prof CUDA%d: %llu calls, %.2f experts a call, zero-copy %s: host %.3f ms a call "
                             "(enqueue %.3f, wait %.3f, result copy %.3f); GPU copy-in %.3f, quantize %.3f, gate_up %.3f, down "
                             "%.3f, copy-out %.3f ms a call; the experts' bytes over gate_up + down at %.1f GB/s\n",
                     device_, calls_, (double) experts_ / n, zero_copy_ ? "on" : "off", (enqueue_ms_ + wait_ms_ + out_ms_) / n,
                     enqueue_ms_ / n, wait_ms_ / n, out_ms_ / n, stage_ms_[0] / n, stage_ms_[1] / n, stage_ms_[2] / n,
                     stage_ms_[3] / n, stage_ms_[4] / n, kernels_ms > 0.0 ? (double) bytes_ / (kernels_ms * 1e6) : 0.0);
        if (win_calls_ > 0)
            std::fprintf(stderr, "glm helper prof CUDA%d: %llu window calls, %.2f tokens and %.2f experts a call (%.2f "
                                 "distinct): %.3f ms a call on the GPU's stream; the distinct experts' bytes at %.1f GB/s\n",
                         device_, win_calls_, (double) win_tokens_ / (double) win_calls_,
                         (double) win_experts_ / (double) win_calls_, (double) win_distinct_ / (double) win_calls_,
                         win_ms_ / (double) win_calls_, win_ms_ > 0.0 ? (double) win_bytes_ / (win_ms_ * 1e6) : 0.0);
        if (win_once_calls_ > 0)
            std::fprintf(stderr, "glm helper prof CUDA%d: %llu of the window calls unpacked their shared experts once\n",
                         device_, win_once_calls_);
        if (split_calls_ > 0)   // (enqueue / wait: the caller's own work ran between the two halves)
            std::fprintf(stderr, "glm helper prof CUDA%d: %llu of the calls split (enqueue, the caller's work, wait): %.3f ms "
                                 "a split call between the two halves\n",
                         device_, split_calls_, beside_ms_ / (double) split_calls_);
    }
    DeviceScope scope(device_);
    if (scope.ok) {
        if (stream_) cudaStreamSynchronize(stream_);
        if (arena_) cudaFree(arena_);
        if (pool_) cudaFree(pool_);
        if (stream_) cudaStreamDestroy(stream_);
        for (auto& e : ev_)
            if (e) cudaEventDestroy(e);
        if (zc_host_) cudaFreeHost(zc_host_);
        if (win_h_) cudaFreeHost(win_h_);
        if (win_q_) cudaFree(win_q_);
        if (pf_out_stage_) cudaFree(pf_out_stage_);
    }
    win_h_ = win_z_ = win_q_ = nullptr;
    pf_out_stage_ = nullptr;
    pf_out_bytes_ = 0;
    win_calls_ = win_tokens_ = win_experts_ = win_distinct_ = win_bytes_ = 0;
    win_ms_ = win_post_ms_ = 0;
    zero_copy_ = prof_ = false;
    zc_host_ = nullptr;
    x_h_ = out_h_ = x_z_ = out_z_ = plan_w_h_ = nullptr;
    plan_ptr_h_ = nullptr;
    zplan_ = {};
    for (auto& e : ev_) e = nullptr;
    calls_ = experts_ = bytes_ = split_calls_ = 0;
    enqueue_ms_ = wait_ms_ = out_ms_ = beside_ms_ = 0;
    last_gpu_ms_ = -1.0;
    pending_.store(false, std::memory_order_release);
    pend_ = {};
    for (auto& v : stage_ms_) v = 0;
    device_ = -1;
    arena_ = nullptr;
    pool_ = nullptr;
    capacity_ = used_ = 0;
    stream_ = nullptr;
    regions_.clear();
    slots_.clear();
    owned_.clear();
    plan_ = {};
}

// ---------------------------------------------------------------- the helper in a second program (Linux)
bool GlmExpertHelper::open_link(int n_embd, int n_ff, const std::vector<std::pair<void*, size_t>>& regions,
                                std::string& err, bool exl3) {
#ifdef __linux__
    if (n_embd <= 0 || n_embd > hlink::kMaxEmbd || n_ff <= 0) {
        err = "GLM expert helper link: unsupported dimensions";
        return false;
    }
    const char* exe = std::getenv("MAYA_GLM_HELPER_EXE");
    if (exe == nullptr || exe[0] == '\0') {
        err = "GLM expert helper link: MAYA_GLM_HELPER_EXE names no helper program (maya-glm-helper of a HIP build)";
        return false;
    }
    // every region must lie in a shared block (the RAM tier the link allocated): the helper reads them in place
    const auto& blocks = hlink::blocks();
    std::vector<int> used(blocks.size(), 0);
    for (const auto& [host, bytes] : regions) {
        bool in = false;
        for (size_t i = 0; i < blocks.size() && !in; ++i) {
            const uintptr_t off = (uintptr_t) host - (uintptr_t) blocks[i].base;
            if ((uintptr_t) host >= (uintptr_t) blocks[i].base && off <= blocks[i].bytes && bytes <= blocks[i].bytes - off)
                in = true, used[i] = 1;
        }
        if (!in) {
            err = "GLM expert helper link: a RAM-tier region outside the shared memory";
            return false;
        }
    }
    ctl_ = hlink::ctl_alloc(ctl_fd_);
    link_tier_ = !regions.empty();   // (none: a helper planned before the tier exists - its bytes travel through the stage)
    if (ctl_ == nullptr) {
        err = "GLM expert helper link: the control block did not allocate";
        return false;
    }
    std::vector<std::string> args = {exe, "--ctl", std::to_string(ctl_fd_)};
    double gb = 0;
    for (size_t i = 0; i < used.size(); ++i)
        if (used[i]) {
            args.push_back("--region");
            args.push_back(std::to_string(blocks[i].fd) + ":" + std::to_string(blocks[i].bytes) + ":" +
                           std::to_string((uintptr_t) blocks[i].base));
            gb += blocks[i].bytes / 1073741824.0;
        }
    // the prompt exchange (MAYA_GLM_LINK_PROMPT=0: none - prompts then stream the experts the lead lacks, as before):
    // MAYA_GLM_LINK_PF_TOKENS chunk tokens at most (default 32768; a longer chunk's layers stream as before).  Only
    // its file is made here, and the helper program inherits the fd; its pages are taken once the helper's kOpen answer
    // says it reads it (kOpen's request, ctl c: bit 0 for an integrated helper, bit 1 for a discrete one - only
    // MAYA_GLM_HELPER_PROMPT=helper; bit 2: its x and out in 16-bit rows, MAYA_GLM_LINK_PF_ROWS16, which the helper
    // answers kCapRows16): one nobody reads is 1 GiB of pinned RAM for nothing.
    int pf_ask = 0;
    {
        const char* pv = std::getenv("MAYA_GLM_LINK_PROMPT");
        const char* tv = std::getenv("MAYA_GLM_LINK_PF_TOKENS");
        const int cap = tv != nullptr ? std::atoi(tv) : 32768;
        if (!(pv != nullptr && std::strcmp(pv, "0") == 0) && cap > 0) {
            pf_rows_ = hlink::pf_rows16_on() ? hlink::PfRows::F16 : hlink::PfRows::F32;
            pf_lay_ = hlink::PfLayout((size_t) cap, (size_t) n_embd, pf_rows_);
            pf_bytes_ = hlink::pf_exchange_bytes((size_t) cap, (size_t) n_embd, pf_rows_);   // (slot 0, or slots 1 + 2)
            pf_cap_ = cap;
            pf_fd_ = hlink::xchg_create(pf_bytes_);
            if (pf_fd_ >= 0) {
                pf_ask = 1 | (hlink::prompt() == hlink::Prompt::Helper ? 2 : 0) | (pf_rows16() ? 4 : 0);
                args.push_back("--xchg");
                args.push_back(std::to_string(pf_fd_) + ":" + std::to_string(pf_bytes_) + ":" + std::to_string(cap));
            }
        }
    }
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    pid_t pid = -1;
    if (posix_spawn(&pid, exe, nullptr, nullptr, argv.data(), environ) != 0) {
        err = std::string("GLM expert helper link: could not start ") + exe;
        close_link();
        return false;
    }
    child_ = (int) pid;
    link_ = true;
    device_ = kLinkDevice;
    integrated_ = true;   // (it reads the shared RAM tier in place: the integrated helper's ownership rules)
    n_embd_ = n_embd;
    n_ff_ = n_ff;
    prof_ = std::getenv("MAYA_GLM_PROF") != nullptr;
    std::fprintf(stderr, "glm helper link: started %s (pid %d) over %.2f GB of shared RAM tier\n", exe, child_, gb);
    // its registration of the shared tier takes a while (tens of GB): wait for ready, or its end
    for (;;) {
        if (__atomic_load_n(&ctl_->ready, __ATOMIC_ACQUIRE) != 0) break;
        int st = 0;
        if (waitpid(child_, &st, WNOHANG) == child_) {
            child_ = -1;
            err = "GLM expert helper link: the helper program ended while starting";
            close();
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ctl_->op = hlink::kOpen;
    ctl_->a = n_embd;
    ctl_->b = n_ff;
    ctl_->c = pf_ask;
    ctl_->x3_on = exl3 ? 1 : 0;
    // (the link's layout stamp, glm_helper_link.hpp layout_stamp(): this tree's goes with the request, the helper
    // program's comes back in its answer)
    ctl_->stamp_ans = 0;
    ctl_->stamp_req = hlink::kLayoutStamp;
    if (!link_post(err) || !link_wait(err)) {
        close();
        return false;
    }
    // Before any other field of the answer is read: a helper program built from another tree lays this block, a call's
    // fields or the exchange out otherwise (a prompt's expert keys at another offset in the 16-bit exchange was the
    // first bench of one unit), and cannot answer the stamp.
    if (ctl_->stamp_ans != hlink::kLayoutStamp) {
        char why[512];
        std::snprintf(why, sizeof why,
                      "GLM expert helper link: the helper program does not answer the link's layout stamp %.16llx - it answers "
                      "%.16llx: built from another tree - rebuild maya-glm-helper from this tree (%s)",
                      (unsigned long long) hlink::kLayoutStamp, (unsigned long long) ctl_->stamp_ans, exe);
        err = why;
        close();
        return false;
    }
    std::fprintf(stderr, "glm helper link: ready (pid %d)\n", child_);
    std::fflush(stderr);
    // A DISCRETE helper GPU (a Radeon card beside the lead, not an APU's graphics): it cannot read the shared RAM tier
    // in place, it keeps its experts in its own VRAM (kReserve answers how much) - the in-process second card's
    // ownership rules.  A prompt takes such an expert as MAYA_GLM_HELPER_PROMPT says (glm_helper_link.hpp): by default
    // it stages the expert into the lead's GPU as before, and the prompt exchange is off; "helper" keeps it, the
    // helper computing its own experts' rows from its VRAM (each by key: kCapOwn).
    const hlink::Prompt mode = hlink::prompt();
    if (hlink::staged_on() && mode != hlink::Prompt::Helper) {
        err = "GLM expert helper link: MAYA_GLM_HELPER_STAGED=1 is for MAYA_GLM_HELPER_PROMPT=helper";
        close();
        return false;
    }
    if (ctl_->d == 0) {
        integrated_ = false;
        if (mode != hlink::Prompt::Ram && !(ctl_->caps & hlink::kCapOwn)) {
            err = std::string("GLM expert helper link: MAYA_GLM_HELPER_PROMPT=") + hlink::prompt_name(mode) +
                 " needs a helper program that takes an expert by key - rebuild maya-glm-helper from this tree (" + exe + ")";
            close();
            return false;
        }
        if (mode == hlink::Prompt::Helper) {
            if (ctl_->c == 0) {
                err = "GLM expert helper link: MAYA_GLM_HELPER_PROMPT=helper needs the prompt exchange (MAYA_GLM_LINK_PROMPT is 0, "
                      "its file did not make, or the helper program could not map it)";
                close();
                return false;
            }
            std::fprintf(stderr, "glm helper link: a discrete helper GPU - its experts go to its VRAM, and a prompt's rows go "
                                 "there for them (MAYA_GLM_HELPER_PROMPT=helper)\n");
            if (pf_rows16() && !(ctl_->caps & hlink::kCapRows16)) {
                err = std::string("GLM expert helper link: MAYA_GLM_LINK_PF_ROWS16=1: the helper program does not take the ") +
                     "exchange's rows in 16-bit (one built before it, or one with EXL3 prompt products) - rebuild " +
                     "maya-glm-helper from this tree, or unset the setting (" + exe + ")";
                close();
                return false;
            }
            if (hlink::staged_on() && !(ctl_->caps & hlink::kCapStaged)) {
                err = std::string("GLM expert helper link: MAYA_GLM_HELPER_STAGED=1 needs a helper program with a slot for a "
                             "prompt expert read from the tier - rebuild maya-glm-helper from this tree (") +
                      exe + ")";
                close();
                return false;
            }
            if (hlink::staged_on() && (ctl_->caps & hlink::kCapStaged))
                std::fprintf(stderr, "glm helper link: a prompt's RAM-tier experts are read by the helper from the tier and "
                                     "computed there (MAYA_GLM_HELPER_STAGED=1)\n");
        } else {
            if (pf_ask != 0) std::fprintf(stderr, "glm helper link: a discrete helper GPU - its experts go to its VRAM, prompts "
                                                   "stream as before\n");
            pf_cap_ = 0;
        }
    } else if (mode != hlink::Prompt::Ram) {
        std::fprintf(stderr, "glm helper link: an integrated helper - MAYA_GLM_HELPER_PROMPT=%s is not for it (the tier is "
                             "its own memory): ignored\n", hlink::prompt_name(mode));
    }
    // the exchange as this GPU reads it (out is added into the FFN in place; x and the plan are copied down into it).
    // The answer's c: 1, the helper mapped it; 0, it has none - not asked for its kind of GPU, or it could not - and
    // prompts stream as before
    if (ctl_->c == 0) pf_cap_ = 0;
    if (pf_cap_ > 0) pf_ = (uint8_t*) hlink::xchg_map(pf_fd_, pf_bytes_);
    if (pf_ == nullptr) {
        pf_cap_ = 0;
    } else {
        void* dp = nullptr;
        if (cudaHostRegister(pf_, pf_bytes_, cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&dp, pf_, 0) == cudaSuccess) {
            pf_registered_ = true;
            pf_dev_ = (uint8_t*) dp;
            std::fprintf(stderr, "glm helper link: prompt exchange %.2f GB (chunks up to %d tokens%s): the helper computes "
                                 "its own experts' prompt rows\n", pf_bytes_ / 1073741824.0, pf_cap_,
                         pf_rows16() ? ", its x and out in 16-bit rows, MAYA_GLM_LINK_PF_ROWS16=1" : "");
        } else {
            (void) cudaGetLastError();
            std::fprintf(stderr, "glm helper link: prompt exchange %.2f GB (chunks up to %d tokens%s): it did not register "
                                 "with this GPU - its rows come over in copies (a runtime that takes no existing memory, as "
                                 "the SYCL port's)\n", pf_bytes_ / 1073741824.0, pf_cap_,
                         pf_rows16() ? ", its x and out in 16-bit rows, MAYA_GLM_LINK_PF_ROWS16=1" : "");
        }
    }
    // (the helper has the exchange and this GPU could not map it: "helper" would read the pack where it promised the
    // helper's own rows - the start says so instead)
    if (!integrated_ && mode == hlink::Prompt::Helper && pf_cap_ == 0) {
        err = "GLM expert helper link: MAYA_GLM_HELPER_PROMPT=helper needs the prompt exchange on this GPU too - its pages "
              "did not map here";
        close();
        return false;
    }
    // (the helper program closed its own fd at kOpen; the pages of an unmapped file were never taken)
    if (pf_ == nullptr && pf_fd_ >= 0) {
        ::close(pf_fd_);
        pf_fd_ = -1;
    }
    return true;
#else
    (void) n_embd;
    (void) n_ff;
    (void) regions;
    (void) exl3;
    err = "GLM expert helper link: Linux only";
    return false;
#endif
}

bool GlmExpertHelper::link_post(std::string& err) {
    if (ctl_ == nullptr || child_ < 0) {
        err = "GLM expert helper link: the helper program is gone";
        return false;
    }
    ctl_->req.store(++seq_, std::memory_order_release);
    return true;
}

bool GlmExpertHelper::link_wait(std::string& err) {
#ifdef __linux__
    if (ctl_ == nullptr) {
        err = "GLM expert helper link: not open";
        return false;
    }
    for (uint64_t spin = 0;; ++spin) {
        if (ctl_->rep.load(std::memory_order_acquire) == seq_) break;
        if ((spin & 0xffff) == 0xffff) {
            int st = 0;
            if (child_ < 0 || waitpid(child_, &st, WNOHANG) == child_) {
                child_ = -1;
                err = "GLM expert helper link: the helper program ended";
                return false;
            }
            if (spin > (1ull << 22)) std::this_thread::yield();
        }
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }
    if (ctl_->status != 0) {
        ctl_->err[sizeof ctl_->err - 1] = '\0';
        err = std::string("GLM expert helper link: ") + ctl_->err;
        return false;
    }
    return true;
#else
    err = "GLM expert helper link: Linux only";
    return false;
#endif
}

void GlmExpertHelper::close_link_prompt() {
#ifdef __linux__
    if (pf_registered_) cudaHostUnregister(pf_);
    if (pf_ != nullptr) munmap(pf_, pf_bytes_);
    if (pf_fd_ >= 0) ::close(pf_fd_);
#endif
    pf_ = pf_dev_ = nullptr;
    pf_bytes_ = 0;
    pf_cap_ = 0;
    pf_fd_ = -1;
    pf_registered_ = false;
}

void GlmExpertHelper::close_link() {
#ifdef __linux__
    if (ctl_ != nullptr && child_ >= 0) {
        ctl_->op = hlink::kQuit;
        ctl_->req.store(++seq_, std::memory_order_release);
        for (int i = 0; i < 250; ++i) {   // (5 s, then it is stopped)
            int st = 0;
            if (waitpid(child_, &st, WNOHANG) == child_) {
                child_ = -1;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (child_ >= 0) {
            kill(child_, SIGKILL);
            int st = 0;
            waitpid(child_, &st, 0);
            child_ = -1;
        }
    }
    if (ctl_ != nullptr) munmap(ctl_, sizeof(hlink::Ctl));
    if (ctl_fd_ >= 0) ::close(ctl_fd_);
#endif
    close_link_prompt();
    ctl_ = nullptr;
    ctl_fd_ = -1;
    child_ = -1;
    link_ = false;
    link_tier_ = false;
    integrated_ = false;
}

RemoteExperts::~RemoteExperts() { close(); }

bool RemoteExperts::preflight(int device, double& free_gib, std::string& err, bool allow_dev0) {
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < (allow_dev0 ? 0 : 1) || device >= count) {
        err = "CUDA" + std::to_string(device) + " experts: CUDA device is not visible";
        return false;
    }
    // The layer waits for this GPU on the CPU pool's critical path: spin instead of sleeping, whose wake-up
    // costs more than a small expert batch takes (measured: ~0.3 ms per round trip on Windows).  Only possible
    // before the device's context exists, so first thing; MAYA_REMOTE_SPIN=0 keeps the driver's default.
#if !defined(MAYA_USE_HIP)
    const char* spin = std::getenv("MAYA_REMOTE_SPIN");
    if (!(spin && spin[0] == '0')) cudaInitDevice(device, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);
    cudaGetLastError();
#endif
    // HIP has no cudaInitDevice equivalent; retain its default scheduling policy.
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "preflight free memory", err, device)) return false;
    free_gib = (double) free_bytes / 1073741824.0;
    return true;
}

void RemoteExperts::close() {
    if (device_ < 0) return;
    DeviceScope scope(device_);
    if (scope.ok) {
        if (stream_) cudaStreamSynchronize(stream_);
        cache_.close();
        if (d_x_) cudaFree(d_x_);
        if (d_out_) cudaFree(d_out_);
        if (d_q8_) cudaFree(d_q8_);
        if (d_scales_) cudaFree(d_scales_);
        if (d_scratch_) cudaFree(d_scratch_);
        if (d_meta_) cudaFree(d_meta_);
        if (h_x_) cudaFreeHost(h_x_);
        if (h_out_) cudaFreeHost(h_out_);
        if (h_meta_) cudaFreeHost(h_meta_);
        if (stream_) cudaStreamDestroy(stream_);
    }
    device_ = -1;
    stream_ = nullptr;
    h_x_ = h_out_ = d_x_ = d_out_ = nullptr;
    h_meta_ = d_meta_ = nullptr;
    d_q8_ = nullptr;
    d_scales_ = nullptr;
    d_scratch_ = nullptr;
    d_start_ = d_dst_ = d_tok_ = d_count_ = nullptr;
    d_ptr_ = nullptr;
    original_row_.clear();
    layers_present_.clear();
}

bool RemoteExperts::open(int device, int slots, int64_t layers, int64_t experts,
                         const std::vector<std::pair<int32_t, int32_t>>& ranked,
                         const ExpertCache& primary, ExpertSource& source,
                         std::vector<uint8_t>& claimed, std::string& err) {
    close();
    int count = 0;
    if (!check(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err, device)) return false;
    if (device < 1 || device >= count || slots <= 0 || ranked.empty() ||
        layers <= 0 || experts <= 0 || claimed.size() != (size_t) layers * (size_t) experts) {
        err = "CUDA" + std::to_string(device) + " experts: need the device, ranked experts and positive slot count";
        return false;
    }
    DeviceScope scope(device);
    if (!scope.ok) { err = scope.error(device); return false; }
    device_ = device;
    n_expert_ = experts;
    const auto& lay = maya::kernels::cpu::expert_layout();
    std::vector<std::pair<int32_t, int32_t>> selected;
    selected.reserve((size_t) slots);
    std::vector<uint8_t> picked(claimed.size(), 0);
    for (const auto& pair : ranked) {
        if (pair.first < 0 || pair.first >= layers || pair.second < 0 || pair.second >= experts) continue;
        const size_t index = (size_t) pair.first * (size_t) experts + (size_t) pair.second;
        if (primary.slot_of(pair.first, pair.second) < 0 && !claimed[index] && !picked[index]) {
            selected.push_back(pair);
            picked[index] = 1;
            if ((int) selected.size() >= slots) break;
        }
    }
    if (selected.empty()) { err = "CUDA" + std::to_string(device) + " experts: no unclaimed experts remain"; close(); return false; }
    std::vector<int64_t> sizes;
    if (lay.native) {
        sizes.reserve(selected.size());
        for (const auto& pair : selected) sizes.push_back((int64_t) lay.blob_bytes(pair.first));
    }
    size_t free_bytes = 0, total_bytes = 0;
    if (!check(cudaMemGetInfo(&free_bytes, &total_bytes), "free memory", err, device)) { close(); return false; }
    uint64_t needed = 0;
    for (const auto& pair : selected)
        needed += lay.native ? (lay.blob_bytes(pair.first) + 255) / 256 * 256 : lay.max_blob;
    // Leave room for the CUDA context, staging and later driver allocations, especially under WDDM.
    if (needed + (512ull << 20) > free_bytes) {
        err = "CUDA" + std::to_string(device) + " experts: slots leave less than 512 MiB free; reduce --expert-cache-device" + std::to_string(device);
        close(); return false;
    }
    const bool cache_ok = lay.native ? cache_.open_sized(sizes, layers, experts, err)
                                     : cache_.open((int64_t) selected.size(), layers, experts,
                                                   (int64_t) lay.max_blob, err);
    if (!cache_ok) { err = "CUDA" + std::to_string(device) + " experts: " + err; close(); return false; }
    for (const auto& pair : selected) {
        const int32_t slot = cache_.admit(pair.first, pair.second);
        const uint8_t* blob = source.blob(pair.first, pair.second);
        if (slot < 0 || !blob || !cache_.fill_slot_blocking(slot, blob, err, (int64_t) lay.blob_bytes(pair.first))) {
            err = "CUDA" + std::to_string(device) + " experts: " +
                  (err.empty() ? "cache fill failed" : err);
            close(); return false;
        }
    }
    const auto& first = selected.front();
    if (!cache_.verify_slot(cache_.slot_of(first.first, first.second), source.blob(first.first, first.second),
                            err, (int64_t) lay.blob_bytes(first.first))) {
        err = "CUDA" + std::to_string(device) + " experts: " + err;
        close(); return false;
    }

    const size_t scratch = std::max<size_t>(
        (size_t) maya::kernels::moe_hit_grouped_scratch_bytes(CAP, H, FF),
        maya::kernels::native_expert_scratch_bytes(CAP, FF));
    const bool allocated =
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err, device) &&
        check(cudaHostAlloc((void**) &h_x_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err, device) &&
        check(cudaHostAlloc((void**) &h_out_, (size_t) CAP * H * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err, device) &&
        check(cudaHostAlloc(&h_meta_, sizeof(RemoteMeta), cudaHostAllocPortable), "metadata staging", err, device) &&
        check(cudaMalloc((void**) &d_x_, (size_t) CAP * H * sizeof(float)), "input", err, device) &&
        check(cudaMalloc((void**) &d_out_, (size_t) CAP * H * sizeof(float)), "result", err, device) &&
        check(cudaMalloc((void**) &d_q8_, (size_t) CAP * (H / 32) * 36), "activation", err, device) &&
        check(cudaMalloc((void**) &d_scales_, (size_t) CAP * (H / 32) * sizeof(float)), "activation scales", err, device) &&
        check(cudaMalloc(&d_scratch_, scratch), "scratch", err, device) &&
        check(cudaMalloc(&d_meta_, sizeof(RemoteMeta)), "group metadata", err, device);
    if (!allocated) { close(); return false; }
    // Zero-copy: the helper reads its input from, and writes its compact rows into, the pinned host buffers
    // directly - two copies fewer per layer, each of which is a PCIe round trip.  MAYA_REMOTE_ZEROCOPY=0 copies.
    const char* zc = std::getenv("MAYA_REMOTE_ZEROCOPY");
    zero_copy_ = !(zc && zc[0] == '0') &&
                 cudaHostGetDevicePointer((void**) &z_x_, h_x_, 0) == cudaSuccess &&
                 cudaHostGetDevicePointer((void**) &z_out_, h_out_, 0) == cudaSuccess;
    cudaGetLastError();
    auto* meta = (RemoteMeta*) d_meta_;
    d_ptr_ = meta->ptr;
    d_start_ = meta->start;
    d_dst_ = meta->dst;
    d_tok_ = meta->tok;
    d_count_ = &meta->count;
    owned_.resize(CAP);
    layers_present_.assign((size_t) layers, 0);
    group_of_.resize(CAP);
    group_id_.reserve(CAP);
    ptr_.reserve(CAP);
    start_.reserve(CAP + 1);
    dst_.reserve(CAP);
    tok_.reserve(CAP);
    original_row_.reserve(CAP);
    computed_ = 0;
    launched_layers_ = 0;
    returned_bytes_ = full_row_bytes_ = 0;
    for (const auto& pair : selected) {
        layers_present_[(size_t) pair.first] = 1;
        claimed[(size_t) pair.first * (size_t) experts + (size_t) pair.second] = 1;
    }
    return true;
}

bool RemoteExperts::begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
                          int64_t k, const int32_t* kind, const int32_t* primary_res,
                          std::string& err) {
    // cumulative host time in here (staging and launches), reported per request by the driver
    struct Timer { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Timer() { acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); } } timer{ms_begin_};
    const int64_t n = n_tok * k;
    if (n <= 0 || n > CAP || n_tok > maya::kernels::cpu::MAXT || k != 10 || layer < 0 ||
        (size_t) layer >= layers_present_.size() || device_ < 0) {
        err = "CUDA" + std::to_string(device_) + " experts: invalid layer, routing width or window size";
        return false;
    }
    std::fill(owned_.begin(), owned_.begin() + n, 0);
    group_id_.clear(); ptr_.clear(); start_.clear(); dst_.clear(); tok_.clear(); original_row_.clear();
    if (!layers_present_[(size_t) layer]) return true;
    std::fill(group_of_.begin(), group_of_.begin() + n, -1);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if ((kind && kind[i] != -1) || e < 0 || e >= n_expert_ ||
            (primary_res && primary_res[(size_t) layer * (size_t) n_expert_ + (size_t) e] >= 0)) continue;
        const int32_t slot = cache_.slot_of(layer, e);
        if (slot < 0) continue;
        owned_[(size_t) i] = 1;
        int32_t group = -1;
        for (size_t g = 0; g < group_id_.size(); ++g)
            if (group_id_[g] == e) { group = (int32_t) g; break; }
        if (group < 0) {
            group = (int32_t) group_id_.size();
            group_id_.push_back(e);
            ptr_.push_back((unsigned long long) cache_.device_slot(slot));
        }
        group_of_[(size_t) i] = group;
        ++computed_;
    }
    if (group_id_.empty()) return true;
    for (size_t g = 0; g < group_id_.size(); ++g) {
        start_.push_back((int32_t) dst_.size());
        for (int64_t i = 0; i < n; ++i) if (group_of_[(size_t) i] == (int32_t) g) {
            // The grouped kernels read the activation from `tok`, so their
            // output row can instead be packed densely for the USB4 return.
            original_row_.push_back((int32_t) i);
            dst_.push_back((int32_t) dst_.size());
            tok_.push_back((int32_t) (i / k));
        }
    }
    start_.push_back((int32_t) dst_.size());
    // Private pinned buffers survive until this GPU has consumed them. The CPU
    // pool can write other output rows without a cross-device race.
    std::memcpy(h_x_, x, (size_t) n_tok * H * sizeof(float));
    auto* meta = (RemoteMeta*) h_meta_;
    std::memcpy(meta->ptr, ptr_.data(), ptr_.size() * sizeof(ptr_[0]));
    std::memcpy(meta->start, start_.data(), start_.size() * sizeof(start_[0]));
    std::memcpy(meta->dst, dst_.data(), dst_.size() * sizeof(dst_[0]));
    std::memcpy(meta->tok, tok_.data(), tok_.size() * sizeof(tok_[0]));
    meta->count = (int32_t) group_id_.size();
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    groups_ = (int32_t) group_id_.size();
    const cudaStream_t s = stream_;
    const bool staged =
        (zero_copy_ || check(cudaMemcpyAsync(d_x_, h_x_, (size_t) n_tok * H * sizeof(float), cudaMemcpyHostToDevice, s), "copy input", err, device_)) &&
        check(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(RemoteMeta), cudaMemcpyHostToDevice, s), "copy group metadata", err, device_);
    if (!staged) return false;
    const auto& lay = maya::kernels::cpu::expert_layout();
    if (lay.native) {
        maya::kernels::quantize_q8_1_rows(zero_copy_ ? z_x_ : d_x_, n_tok, H, d_q8_, s);
        const auto& fmt = lay.fmt[(size_t) layer];
        auto L = maya::kernels::native_expert_layout(fmt.gu_type, fmt.u_type, fmt.d_type, fmt.n_embd, fmt.n_ff);
        if (!maya::kernels::native_expert_grouped(L, d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                               groups_, (int64_t) dst_.size(), d_q8_, d_scratch_, zero_copy_ ? z_out_ : d_out_, s)) {
            err = "CUDA" + std::to_string(device_) + " experts: no device kernel for layer " + std::to_string(layer) +
                  "'s expert types";   // glm-dsa B3.5: was std::exit in the kernel
            return false;
        }
    } else {
        maya::kernels::quantize_q8_0_scaled(zero_copy_ ? z_x_ : d_x_, d_q8_, d_scales_, n_tok * H, s);
        maya::kernels::moe_grouped_s2(d_ptr_, d_start_, d_count_, d_dst_, d_tok_,
                                        groups_, (int64_t) dst_.size(), d_q8_, d_scales_, d_scratch_, zero_copy_ ? z_out_ : d_out_, s);
    }
    const uint64_t compact_bytes = (uint64_t) dst_.size() * H * sizeof(float);
    if (!zero_copy_ && !check(cudaMemcpyAsync(h_out_, d_out_, (size_t) compact_bytes, cudaMemcpyDeviceToHost, s),
               "copy results", err, device_)) return false;
    ++launched_layers_;
    returned_bytes_ += compact_bytes;
    full_row_bytes_ += (uint64_t) n * H * sizeof(float);
    return true;
}

bool RemoteExperts::finish(float* out, std::string& err) {
    if (group_id_.empty()) return true;
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const auto w0 = std::chrono::steady_clock::now();
    if (!check(cudaStreamSynchronize(stream_), "finish", err, device_)) return false;
    ms_wait_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
    for (size_t i = 0; i < original_row_.size(); ++i)
        std::memcpy(out + (size_t) original_row_[i] * H, h_out_ + i * H, (size_t) H * sizeof(float));
    return true;
}

// ---- the linked helper's prompt exchange (glm_helper_link.hpp PfLayout) ----

void GlmExpertHelper::pf_worker_loop() {
    for (;;) {
        PfLocalJob job;
        {
            std::unique_lock<std::mutex> lk(pf_mtx_);
            pf_cv_.wait(lk, [this] { return pf_thr_stop_ || pf_job_pending_; });
            if (pf_thr_stop_) return;
            job = std::move(pf_job_);
            pf_job_pending_ = false;
        }
        std::string jerr;
        double ms = 0.0;
        const bool ok = pf_run_local(job.gu_type, job.d_type, job.down_off, job.limit, job.dsa, job.T, job.K, job.n,
                                     job.rows, job.r0, job.blobs.data(), jerr, job.slot, &ms);
        {
            std::lock_guard<std::mutex> lk(pf_mtx_);
            pf_job_ok_ = ok;
            pf_job_err_ = std::move(jerr);
            pf_local_ms_ = ms;
            pf_job_done_ = true;
        }
        pf_cv_.notify_one();
    }
}

void GlmExpertHelper::pf_worker_stop() {
    if (!pf_thr_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(pf_mtx_);
        pf_thr_stop_ = true;
    }
    pf_cv_.notify_one();
    pf_thr_.join();
    pf_thr_stop_ = false;
    pf_job_pending_ = false;
    pf_job_done_ = false;
}

bool GlmExpertHelper::pf_post(int gu_type, int d_type, size_t down_off, float limit, bool dsa, int T, int K, int n,
                              int rows, int r0, std::string& err, int slot,
                              const maya::kernels::exl3::ExpertLayout* xl, hlink::PfForm form) {
    if (pf_local_) {
        if (xl != nullptr) {
            err = "GLM expert helper: in-process EXL3 prompt exchange not enabled";
            return false;
        }
        if (pf_cap_ <= 0 || T > (slot > 0 ? pf_slot_cap() : pf_cap_) || slot < 0 || slot > 2 || K > hlink::kPfMaxK ||
            n > hlink::kPfMaxExperts) {
            err = "GLM expert helper: invalid in-process prompt call";
            return false;
        }
        if (!pf_thr_.joinable()) {
            pf_thr_stop_ = false;
            pf_thr_ = std::thread([this] { pf_worker_loop(); });
        }
        PfLocalJob job;
        job.gu_type = gu_type;
        job.d_type = d_type;
        job.down_off = down_off;
        job.limit = limit;
        job.dsa = dsa;
        job.T = T;
        job.K = K;
        job.n = n;
        job.rows = rows;
        job.r0 = r0;
        job.slot = slot;
        job.blobs.resize((size_t) n);
        const uint64_t* ptrs = pf_ptrs(slot);
        for (int i = 0; i < n; ++i) job.blobs[(size_t) i] = (const uint8_t*) (uintptr_t) ptrs[i];
        {
            std::lock_guard<std::mutex> lk(pf_mtx_);
            if (pf_job_pending_ || pf_job_done_) {
                err = "GLM expert helper: previous in-process prompt call was not waited for";
                return false;
            }
            pf_job_ = std::move(job);
            pf_job_pending_ = true;
            pf_job_done_ = false;
        }
        pf_cv_.notify_one();
        return true;
    }
    if (!link_ || ctl_ == nullptr || pf_cap_ <= 0 || T > (slot > 0 ? pf_slot_cap() : pf_cap_) || slot < 0 || slot > 2 || K > hlink::kPfMaxK || n > hlink::kPfMaxExperts) {
        err = "GLM expert helper link: no prompt exchange for this layer";
        return false;
    }
    if (form != hlink::PfForm::Addresses && !holds_by_key()) {
        err = "GLM expert helper link: this helper program does not take a prompt expert by key (rebuild maya-glm-helper from this tree)";
        return false;
    }
    if (form == hlink::PfForm::KeysAndAddresses && !pf_staged()) {
        err = "GLM expert helper link: this helper program does not read a prompt expert from the tier (rebuild maya-glm-helper from this tree)";
        return false;
    }
    ctl_->d = (int64_t) form;   // (PfForm: keys are expert keys, not lead addresses; or keys and addresses)
    ctl_->op = xl != nullptr ? hlink::kPromptX3 : hlink::kPrompt;
    if (xl != nullptr) {   // (an EXL3 pack: the layer's blob layout with the call)
        for (int r = 0; r < 3; ++r) {
            ctl_->x3_suh[r] = xl->suh[r];
            ctl_->x3_svh[r] = xl->svh[r];
            ctl_->x3_trellis[r] = xl->trellis[r];
            ctl_->x3_k2[r] = xl->k2[r];
            ctl_->x3_gg[r] = xl->gg_type[r];
        }
        ctl_->x3_cb = xl->cb;
        ctl_->x3_fmt = xl->fmt;
    }
    ctl_->gu_type = gu_type;
    ctl_->d_type = d_type;
    ctl_->down_off = down_off;
    ctl_->limit = limit;
    ctl_->pf_T = T;
    ctl_->pf_K = K;
    ctl_->pf_n = n;
    ctl_->pf_rows = rows;
    ctl_->pf_r0 = r0;
    ctl_->pf_dsa = dsa ? 1 : 0;
    ctl_->pf_slot = slot;   // (the exchange slot: glm_helper_link.hpp pf_slot_layout)
    ctl_->pf_gpu_ms = 0.0;
    return link_post(err);
}

bool GlmExpertHelper::pf_wait(std::string& err, double* helper_ms) {
    if (pf_local_) {
        std::unique_lock<std::mutex> lk(pf_mtx_);
        pf_cv_.wait(lk, [this] { return pf_job_done_; });
        pf_job_done_ = false;
        if (helper_ms != nullptr) *helper_ms = pf_local_ms_;
        if (!pf_job_ok_) {
            err = pf_job_err_;
            return false;
        }
        return true;
    }
    if (!link_wait(err)) return false;
    if (helper_ms != nullptr) *helper_ms = ctl_->pf_gpu_ms;
    return true;
}

bool GlmExpertHelper::pf_run_local(int gu_type, int d_type, size_t down_off, float limit, bool dsa, int T, int K, int n,
                                   int rows, int r0, const uint8_t* const* blobs, std::string& err, int slot,
                                   double* helper_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = pf_run(gu_type, d_type, down_off, limit, dsa, T, K, n, rows, r0, blobs, err, slot);
    if (helper_ms != nullptr)
        *helper_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return ok;
}

const float* GlmExpertHelper::pf_out_rows(int slot, size_t bytes, cudaStream_t s) {
    if (pf_dev_ != nullptr) return (const float*) pf_at(slot, &hlink::PfLayout::out, pf_dev_);
    if (pf_out_bytes_ < bytes) {
        if (pf_out_stage_ != nullptr) cudaFree(pf_out_stage_);
        pf_out_stage_ = nullptr;
        pf_out_bytes_ = 0;
        if (cudaMalloc((void**) &pf_out_stage_, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        pf_out_bytes_ = bytes;
    }
    if (cudaMemcpyAsync(pf_out_stage_, pf_out(slot), bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) return nullptr;
    return (const float*) pf_out_stage_;
}

bool GlmExpertHelper::pf_attach(uint8_t* host, size_t bytes, int cap_tokens, hlink::PfRows rows, std::string& err) {
    // (a discrete card's prompts name each expert by key and read the copy it holds in its VRAM: glm_helper_link.hpp kCapOwn)
    if (device_ < 0 || cap_tokens <= 0) {
        err = "GLM expert helper: the prompt exchange needs an open helper";
        return false;
    }
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    void* dp = hlink::device_view(host);
    if (dp == nullptr && !check(cudaHostGetDevicePointer(&dp, host, 0), "map the prompt exchange", err, device_))
        return false;
    pf_rows_ = rows;
    pf_lay_ = hlink::PfLayout((size_t) cap_tokens, (size_t) n_embd_, rows);
    if (hlink::pf_exchange_bytes((size_t) cap_tokens, (size_t) n_embd_, rows) > bytes) {
        err = "GLM expert helper: the prompt exchange is smaller than its layout";
        return false;
    }
    pf_ = host;
    pf_dev_ = (uint8_t*) dp;
    pf_cap_ = cap_tokens;
    return true;
}

// the helper's prompt product for a layer's expert types: 1 the fused kernel (gate/up and down), 2 MMQ's gate/up and the
// fused down, 0 MMQ, -1 none.  pf_type_bits: a type's part of that for kOpen's answer (hlink::Ctl::pf_types).
static bool pf_fused_here(int n_embd, int n_ff) {
#if defined(MAYA_USE_HIP)
#include "maya/kernels/glm_hip_down.hpp"
#endif
#if defined(MAYA_USE_HIP) && defined(MAYA_HIP_PREFILL_FUSED)
    static const bool env = [] {
        const char* v = std::getenv("MAYA_GLM_LINK_PF_FUSED");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return env && n_embd == 4096 && n_ff == 2048 && maya::prefill::rdna4::shape_ok(n_embd, n_ff) && maya::prefill::rdna4::available();
#else
    (void) n_embd; (void) n_ff;
    return false;
#endif
}

int GlmExpertHelper::pf_type_bits(int t) const {
    namespace mmq = maya::prefill::mmq;
    int bits = mmq::built() && mmq::supported(t) ? hlink::kPfMmq : 0;
#if defined(MAYA_USE_HIP)
#include "maya/kernels/glm_hip_down.hpp"
#endif
#if defined(MAYA_USE_HIP) && defined(MAYA_HIP_PREFILL_FUSED)
    constexpr int kAny = 16;   // (IQ2_XXS: the fused kernel takes it on either side)
    if (pf_fused_here(n_embd_, n_ff_)) {
        if (maya::prefill::rdna4::supported(t, kAny)) bits |= hlink::kPfFusedGu;
        if (maya::prefill::rdna4::supported(kAny, t)) bits |= hlink::kPfFusedDown;
    }
#endif
    return bits;
}

int GlmExpertHelper::pf_mode(int gu_type, int d_type) const {
    return hlink::pf_pair_mode(pf_type_bits(gu_type), pf_type_bits(d_type));
}

// The scratch a prompt's tier experts are read into (MAYA_GLM_HELPER_STAGED, pf_run's staged): a slot a stream, each
// as large as any expert's larger matrix - the gate/up pair at the densest product's 34 bytes to 32 weights - made at
// kOpen, before the expert cache is sized: a card short of VRAM answers with fewer slots or without the ability, and
// the lead stages those experts as before.
bool GlmExpertHelper::pf_staged_alloc(std::string& err) {
#if defined(MAYA_USE_HIP)
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const size_t one = (((size_t) 2 * (size_t) n_ff_ * (size_t) n_embd_ * 34 / 32) + 255) & ~(size_t) 255;
    for (int slots = 4; slots >= 1; slots >>= 1) {
        if (cudaMalloc(&pf_staged_, one * (size_t) slots) == cudaSuccess) {
            pf_staged_bytes_ = one;
            pf_staged_slots_ = slots;
            std::fprintf(stderr, "maya-glm-helper: a prompt's tier experts are read into %d slot%s of %.0f MB\n", slots,
                         slots > 1 ? "s" : "", one / 1048576.0);
            return true;
        }
        (void) cudaGetLastError();
    }
    err = "GLM expert helper: no VRAM for a prompt expert read from the tier (" + std::to_string(one >> 20) + " MiB a slot)";
    return false;
#else
    (void) err;
    return false;
#endif
}

// A prompt's window (pf_run): its rows, and the VRAM its scratch takes - pf_run sizes the scratch by them, and the
// helper program asks for the rows at kOpen, before the expert cache is sized, for pf_rows16_need.
int GlmExpertHelper::pf_window_rows() const {
    const char* wv = std::getenv("MAYA_GLM_LINK_PF_WIN");
    const int w = wv != nullptr ? std::atoi(wv) : (pf_local_ ? 24576 : 8192);
    return (std::max(w, 256) + 255) & ~255;
}

size_t GlmExpertHelper::pf_scratch_need(int W) const {
#if defined(MAYA_USE_HIP)
    namespace mmq = maya::prefill::mmq;
    const int E = n_embd_, nff = n_ff_;
    const auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    return al(mmq::q8_bytes(W, E)) + al((size_t) W * 2 * nff * sizeof(float)) + al(mmq::q8_bytes(W, nff)) +
           al((size_t) W * E * sizeof(float)) + al(((size_t) W + mmq::IDS_PAD) * sizeof(int32_t)) +
           (pf_rows16() ? al((size_t) W * E * sizeof(float)) : 0);
#else
    (void) W;
    return 0;
#endif
}

// With 16-bit rows the prompt path takes more VRAM than with 32: the window's x widened to floats in the scratch, and
// the sum's float buffer - both at the first prompt call, after the expert cache has taken the VRAM it found free.
// On an MI50 whose cache was 31 GiB they found no room, and the first prompt failed for its memory.  The helper program
// asks this at kOpen, and the cache's headroom grows by it (set_prompt_hold): the cache gives up the difference.
size_t GlmExpertHelper::pf_rows16_need() const {
    if (!pf_rows16()) return 0;
    const auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    return al((size_t) pf_window_rows() * (size_t) n_embd_ * sizeof(float)) +
           (size_t) std::max(pf_cap_, 1) * (size_t) n_embd_ * sizeof(float);
}

namespace {
// MAYA_GLM_PF_PROF (measure only, 2): a stamp is the card's clock, read by a kernel on a call's stream after each of
// its stages and printed for a call held a second or more - the stage a held call is held in
constexpr int kPfStamps = 4 + 8 * 5;

double pf_steady_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// a moment of the steady clock (milliseconds) as HH:MM:SS.mmm in UTC
void pf_utc_ms(double steady_ms, char* out, size_t n) {
    const auto when = std::chrono::system_clock::now() + std::chrono::duration_cast<std::chrono::system_clock::duration>(
                                             std::chrono::duration<double, std::milli>(steady_ms - pf_steady_ms()));
    const std::time_t ws = std::chrono::system_clock::to_time_t(when);
    std::tm tm;
    gmtime_r(&ws, &tm);
    char hms[12];
    std::strftime(hms, sizeof hms, "%H:%M:%S", &tm);
    std::snprintf(out, n, "%s.%03lld", hms,
                  (long long) (std::chrono::duration_cast<std::chrono::milliseconds>(when.time_since_epoch()).count() % 1000));
}

int pf_prof_level() {
    static const int v = [] {
        const char* e = std::getenv("MAYA_GLM_PF_PROF");
        return e == nullptr ? 0 : std::atoi(e);
    }();
    return v;
}
}  // namespace

bool GlmExpertHelper::pf_run(int gu_type, int d_type, size_t down_off, float limit, bool dsa, int T, int K, int n,
                             int rows, int r0, const uint8_t* const* blobs, std::string& err, int slot,
                             const uint8_t* const* staged) {
#if defined(MAYA_USE_HIP)
    namespace mmq = maya::prefill::mmq;
    namespace gb = maya::kernels::glmb;
    if (pf_ == nullptr || T <= 0 || slot < 0 || slot > 2 || T > (slot > 0 ? pf_slot_cap() : pf_cap_) || K <= 0 || K > hlink::kPfMaxK || n < 0 || n > hlink::kPfMaxExperts ||
        rows < 0 || rows > T * K || r0 < 0) {
        err = "GLM expert helper: invalid prompt call";
        return false;
    }
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const int E = n_embd_, nff = n_ff_;
    const int fmode = pf_mode(gu_type, d_type);   // (-1: no product here covers the layer's types)
    if (fmode < 0) {
        err = "GLM expert helper: this build's prompt products do not cover the layer's expert types";
        return false;
    }
    const auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    // the scratch for a window of W rows (MAYA_GLM_LINK_PF_WIN, default 8192): q8 x, gate/up, q8 h, the rows' out
    if (pf_win_ == 0) {
        const int W = pf_window_rows();
        const size_t need = pf_scratch_need(W);
        if (!check(cudaMalloc(&pf_scratch_, need), "prompt scratch", err, device_)) return false;
        pf_scratch_bytes_ = need;
        void* bh = nullptr;
        void* bd = nullptr;
        if (!check(cudaHostAlloc(&bh, (size_t) 2 * (hlink::kPfMaxExperts + 8192) * sizeof(int32_t),
                                 cudaHostAllocPortable | cudaHostAllocMapped), "prompt bounds", err, device_) ||
            !check(cudaHostGetDevicePointer(&bd, bh, 0), "prompt bounds mapping", err, device_)) return false;
        pf_bnd_h_ = (int32_t*) bh;
        pf_bnd_d_ = (int32_t*) bd;
        pf_mq_ = new mmq::Context();
        pf_win_ = W;
        uint8_t* p = (uint8_t*) pf_scratch_;
        p += al(mmq::q8_bytes(W, E)) + al((size_t) W * 2 * nff * sizeof(float)) + al(mmq::q8_bytes(W, nff)) +
             al((size_t) W * E * sizeof(float));
        mmq::iota((int32_t*) p, (int64_t) W + mmq::IDS_PAD, stream_);
        std::fprintf(stderr, "maya-glm-helper: prompt windows of %d rows (%.0f MB scratch)\n", W, need / 1048576.0);
    }
    const int W = pf_win_;
    uint8_t* p = (uint8_t*) pf_scratch_;
    void* Xq = p;                 p += al(mmq::q8_bytes(W, E));
    float* GU = (float*) p;       p += al((size_t) W * 2 * nff * sizeof(float));
    void* Hq = p;                 p += al(mmq::q8_bytes(W, nff));
    float* OUTP = (float*) p;     p += al((size_t) W * E * sizeof(float));
    const int32_t* iota = (const int32_t*) p;
    // each expert's blob as this GPU reads it: a discrete card's - the copy it holds in its VRAM, named by key; an
    // APU's - the registered shared tier, in place
    std::vector<const uint8_t*> dev_of((size_t) n, nullptr);
    for (int j = 0; j < n; ++j) {
        if (blobs[j] == nullptr) continue;
        if (!integrated_) {
            dev_of[(size_t) j] = blobs[j];
            continue;
        }
        for (const auto& r : regions_) {
            const uintptr_t off = (uintptr_t) blobs[j] - (uintptr_t) r.host;
            if (blobs[j] != nullptr && (uintptr_t) blobs[j] >= (uintptr_t) r.host && off < r.bytes) {
                dev_of[(size_t) j] = r.mapped + off;
                break;
            }
        }
    }
    const int32_t* cnts = pf_cnts(slot);
    const float* x_d = (const float*) pf_at(slot, &hlink::PfLayout::x, pf_dev_);
    float* out_d = (float*) pf_at(slot, &hlink::PfLayout::out, pf_dev_);
    const int32_t* pos_d = (const int32_t*) pf_at(slot, &hlink::PfLayout::pos, pf_dev_);
    const float* rw_d = (const float*) pf_at(slot, &hlink::PfLayout::rw, pf_dev_);
    const int32_t* rtok_d = (const int32_t*) pf_at(slot, &hlink::PfLayout::rtok, pf_dev_);
    static unsigned long long* pf_st = nullptr;
    static unsigned long long pf_st_h[kPfStamps];
    static double pf_tick_ms = 0.0, pf_tick0_ms = 0.0;   // (a card's clock: its milliseconds, and the host's clock at its zero)
    if (pf_prof_level() >= 2 && pf_st == nullptr) {
        void* p = nullptr;
        if (cudaMalloc(&p, sizeof pf_st_h) == cudaSuccess) pf_st = (unsigned long long*) p;
        unsigned long long h[3] = {};
        if (pf_st != nullptr) {
            glmpf::pf_stamp(pf_st, 0, stream_);   // (the kernel's first launch pays its load: not timed)
            if (cudaStreamSynchronize(stream_) == cudaSuccess) {
                const double t0 = pf_steady_ms();
                glmpf::pf_stamp(pf_st, 1, stream_);
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                glmpf::pf_stamp(pf_st, 2, stream_);
                if (cudaStreamSynchronize(stream_) == cudaSuccess &&
                    cudaMemcpy(h, pf_st, sizeof h, cudaMemcpyDeviceToHost) == cudaSuccess && h[2] > h[1]) {
                    pf_tick_ms = (pf_steady_ms() - t0) / (double) (h[2] - h[1]);
                    pf_tick0_ms = t0 - (double) h[1] * pf_tick_ms;
                }
            }
        }
    }
    const auto pf_stamp = [&](int i) {
        if (pf_tick_ms > 0.0) glmpf::pf_stamp(pf_st, i, stream_);
    };
    pf_stamp(0);
    float* x32 = nullptr;
    if (pf_rows16()) {   // (the products read x by token: the chunk's 16-bit rows widened once, on the call's stream)
        const int64_t nv = (int64_t) T * E;
        x32 = (float*) (pf_scratch_ + pf_scratch_bytes_ - al((size_t) W * E * sizeof(float)));
        gb::f16_to_f32(x_d, x32, nv, stream_);
    }
    pf_stamp(1);
    int64_t sum = 0;
    // a prompt expert the call names by its tier address (PfForm::KeysAndAddresses): its bytes are this process's
    // mapping of the lead's tier, read into a scratch slot on the stream that runs each of its products
    int n_staged = 0;
    for (int j = 0; j < n; ++j) {
        const bool by_addr = staged != nullptr && staged[(size_t) j] != nullptr;
        if (cnts[j] < 0 || (dev_of[(size_t) j] == nullptr && !by_addr)) {
            err = integrated_ ? "GLM expert helper: a prompt expert outside the shared RAM tier"
                              : "GLM expert helper: a prompt expert it does not hold";
            return false;
        }
        if (by_addr && dev_of[(size_t) j] != nullptr) {
            err = "GLM expert helper: a prompt expert named by key and by address";
            return false;
        }
        n_staged += by_addr;
        sum += cnts[j];
    }
    if (sum != rows) {
        err = "GLM expert helper: the prompt experts' rows do not add up";
        return false;
    }
    const int errs0 = mmq::launch_errors();
    auto& mq = *(mmq::Context*) pf_mq_;
    cudaStream_t s = stream_;
    // MAYA_GLM_PF_STREAMS (default 1, at most 4): a window's products round-robin over that many streams.  A product
    // of 9 rows or more is 32 blocks, and one stream runs a window's one after another while the card's other compute
    // units wait; each writes its own rows of GU or of the sum, so their order among themselves is free.
    struct Sides { int device = -1; bool ok = false; cudaStream_t s[3] = {}; cudaEvent_t go = nullptr, done[3] = {}; };
    static Sides sides;
    static const int pf_streams = [] {
        const char* v = std::getenv("MAYA_GLM_PF_STREAMS");
        return v == nullptr ? 1 : std::max(1, std::min(4, std::atoi(v)));
    }();
    if (pf_streams > 1 && !sides.ok && sides.device != device_) {
        sides.device = device_;
        sides.ok = cudaEventCreate(&sides.go) == cudaSuccess;
        for (int i = 0; i < pf_streams - 1 && sides.ok; ++i)
            sides.ok = cudaStreamCreateWithFlags(&sides.s[i], cudaStreamNonBlocking) == cudaSuccess &&
                       cudaEventCreate(&sides.done[i]) == cudaSuccess;
        if (!sides.ok)   // (the call runs on the one stream as before)
            std::fprintf(stderr, "GLM expert helper: the side streams were not made (%s): one stream\n",
                         cudaGetErrorString(cudaGetLastError()));
    }
    const int ns = std::min(sides.ok ? pf_streams : 1, n_staged > 0 ? std::max(1, pf_staged_slots_) : 4);
    cudaStream_t st[4] = {s, s, s, s};   // (the main stream first)
    for (int i = 1; i < ns; ++i) st[i] = sides.s[i - 1];
    const auto fan_out = [&] {   // the main stream's quantize, made for the other streams before their products
        if (ns == 1) return;
        cudaEventRecord(sides.go, s);
        for (int i = 1; i < ns; ++i) cudaStreamWaitEvent(st[i], sides.go, 0);
    };
    const auto fan_in = [&] {   // (and their products' ends, waited for by it before the SwiGLU or its synchronize)
        if (ns == 1) return;
        for (int i = 1; i < ns; ++i) cudaEventRecord(sides.done[i - 1], st[i]);
        for (int i = 1; i < ns; ++i) cudaStreamWaitEvent(s, sides.done[i - 1], 0);
    };
    // MAYA_GLM_PF_PROF (measure only): 1 prints a block's sums every 64 calls; 2 prints a line a call as well
    static const int pf_prof = pf_prof_level();
    static double pp_enq = 0.0, pp_wait = 0.0;
    static long long pp_calls = 0, pp_hn[8] = {0}, pp_hr[8] = {0}, pp_tier_copies = 0, pp_tier_bytes = 0;
    long long tier_copies = 0, tier_bytes = 0;
    const auto pp_t0 = std::chrono::steady_clock::now();
    if (pf_prof)
        for (int q = 0; q < n; ++q) {
            const int c = cnts[q];
            const int k = c <= 0 ? 0 : c <= 4 ? 1 : c <= 8 ? 2 : c <= 16 ? 3 : c <= 32 ? 4 : c <= 64 ? 5 : c <= 128 ? 6 : 7;
            ++pp_hn[k];
            pp_hr[k] += c;
        }
    float* out_acc = out_d;
    if (pf_local_ || pf_rows16()) {
        const int cap = std::max(pf_cap_ / 2, T);
        if (pf_out_vram_ == nullptr || pf_out_vram_T_ < cap) {
            if (pf_out_vram_ != nullptr) {
                cudaStreamSynchronize(s);
                cudaFree(pf_out_vram_);
                pf_out_vram_ = nullptr;
            }
            if (!check(cudaMalloc((void**) &pf_out_vram_, (size_t) cap * (size_t) E * sizeof(float)),
                       "prompt local out", err, device_))
                return false;
            pf_out_vram_T_ = cap;
        }
        out_acc = pf_out_vram_;
    }
    cudaMemsetAsync(out_acc, 0, (size_t) T * E * sizeof(float), s);
    pf_stamp(2);
    const size_t gu_bytes = mmq::matrix_bytes(gu_type, 2 * (int64_t) nff, E);
    const size_t dn_bytes = mmq::matrix_bytes(d_type, E, nff);
    if (n_staged > 0 && (pf_staged_ == nullptr || gu_bytes > pf_staged_bytes_ || dn_bytes > pf_staged_bytes_)) {
        err = "GLM expert helper: no slot holds a prompt expert read from the tier";
        return false;
    }
    const int NB = hlink::kPfMaxExperts + 8192;   // (the bounds table's pieces between two waits)
    struct Piece { int j, lo, hi, b; };
    // THE FUSED EXPERT KERNEL (the Radeons it is built for, the expert shapes and types it covers - pf_mode): a
    // window's experts in one launch a product instead of two MMQ launches an expert - a short chunk's lightly routed
    // experts cost the launches more than their rows - and the IQ1_M matrices MMQ has no product for.  The experts
    // are read in place through their offsets (Geometry::offs), the chunk's input is rounded once.  Mode 2: MMQ's
    // gate/up (a type the fused kernel does not decode), its H rounded for the fused down.
    // MAYA_GLM_LINK_PF_FUSED=0: MMQ as before.
    const bool fused = fmode > 0 && n > 0 && rows > 0;
    if (fused && n_staged > 0) {   // (the fused kernel reads an expert in place through its offsets)
        err = "GLM expert helper: prompt experts read from the tier go through MMQ (MAYA_GLM_LINK_PF_FUSED=0)";
        return false;
    }
#if defined(MAYA_USE_HIP) && defined(MAYA_HIP_PREFILL_DOT)
    // THE DOT PRODUCT OF THE MI50 HELPERS (MAYA_GLM_PF_DOT; IQ2_S, IQ3_S and IQ3_XXS): a window's experts in one launch a
    // product, its tile list in the kernel's parameters, against MMQ's launches of 9 to 32 blocks an expert.  A window with
    // an expert read from the tier keeps MMQ's launches, and so does a window the product refuses.
    namespace gcn = maya::prefill::gcn;
    const bool dot = !fused && gcn::supported(gu_type) && gcn::supported(d_type);
    const auto held = [&](const std::vector<Piece>& ps) {   // no expert of the window is read from the tier
        for (const auto& pc : ps)
            if (staged != nullptr && staged[(size_t) pc.j] != nullptr) return false;
        return true;
    };
    std::vector<gcn::Expert> dot_ex;
#endif
#if defined(MAYA_HIP_PREFILL_FUSED)
    namespace rf = maya::prefill::rdna4;
    namespace rf16 = maya::prefill::rdna_f16;
    const bool use_f16_moe = fused && fmode == 1 && E == 4096 && nff == 2048 && rf16::supported(gu_type, d_type);
    uint8_t* Xa = nullptr;
    uint8_t* Ha = nullptr;
    int* tiles = nullptr;
    int32_t* cum_h = nullptr;
    const int32_t* cum_d = nullptr;
    const uint8_t* wb = nullptr;
    int cq = 0;
    if (fused) {
        const int cap = std::max(pf_cap_, T);
        const size_t xa_stride = std::max(rf::act_bytes(cap, E), (size_t) cap * (size_t) E * sizeof(uint16_t));
        const size_t ha_stride = std::max(rf::act_bytes(W, nff), (size_t) W * (size_t) nff * sizeof(uint16_t));
        if (pf_fx_ == nullptr || pf_fx_T_ < cap) {
            if (pf_fx_ != nullptr) {
                cudaStreamSynchronize(s);
                cudaFree(pf_fx_);
                pf_fx_ = nullptr;
            }
            const size_t need = al(xa_stride) + al(ha_stride) +
                                al((size_t) 4 * ((size_t) (W + 63) / 64 + 512 + 8) * sizeof(int));
            if (!check(cudaMalloc(&pf_fx_, need), "prompt scratch (fused)", err, device_)) return false;
            pf_fx_T_ = cap;
            std::fprintf(stderr, "maya-glm-helper: prompt experts through %s (%.0f MB more scratch; "
                                 "MAYA_GLM_LINK_PF_FUSED=0: MMQ)\n",
                         use_f16_moe ? "the RDNA FP16 WMMA kernel" : "the fused int8 kernel", need / 1048576.0);
        }
        if (pf_off_h_ == nullptr) {
            void* oh = nullptr;
            void* od = nullptr;
            if (!check(cudaHostAlloc(&oh, (size_t) NB * sizeof(uint64_t) + (size_t) 2 * NB * sizeof(int32_t),
                                     cudaHostAllocPortable | cudaHostAllocMapped), "prompt offsets", err, device_) ||
                !check(cudaHostGetDevicePointer(&od, oh, 0), "prompt offsets mapping", err, device_)) return false;
            pf_off_h_ = (uint64_t*) oh;
            pf_off_d_ = (uint64_t*) od;
        }
        Xa = (uint8_t*) pf_fx_;
        Ha = Xa + al(std::max(rf::act_bytes(pf_fx_T_, E), (size_t) pf_fx_T_ * (size_t) E * sizeof(uint16_t)));
        tiles = (int*) (Ha + al(ha_stride));
        cum_h = (int32_t*) (pf_off_h_ + NB);
        cum_d = (const int32_t*) (pf_off_d_ + NB);
        wb = dev_of[0];
        for (int q = 1; q < n; ++q) wb = std::min(wb, dev_of[(size_t) q]);
        if (fmode == 1) {
            if (use_f16_moe) {
                if (pf_local_ || pf_rows16())
                    cudaMemcpyAsync(Xa, x_d, (size_t) T * (size_t) E * sizeof(uint16_t), cudaMemcpyDeviceToDevice, s);
                else
                    gb::f32_to_f16(x_d, (uint16_t*) Xa, (int64_t) T * E, s);
            } else if (pf_x_quant()) {
                cudaMemcpyAsync(Xa, x_d, rf::act_bytes(T, E), cudaMemcpyDeviceToDevice, s);
            } else {
                rf::quantize(x32 != nullptr ? x32 : x_d, T, E, Xa, s);
            }
        }
    }
    // a window's pieces in launches of at most 512 experts (a group's rows, H and out start at its first piece)
    const auto fused_run = [&](const std::vector<Piece>& ps, int a, bool gate_up) {
        for (size_t i0 = 0; i0 < ps.size(); i0 += 512) {
            const size_t i1 = std::min(ps.size(), i0 + 512);
            const int np = (int) (i1 - i0), lo = ps[i0].lo;
            for (size_t i = i0; i < i1; ++i) {
                cum_h[cq + (int) (i - i0)] = ps[i].lo;
                pf_off_h_[ps[i].b] = (uint64_t) (dev_of[(size_t) ps[i].j] - wb);
            }
            cum_h[cq + np] = ps[i1 - 1].hi;
            rf::Geometry geo{gu_type, d_type, gu_bytes / (size_t) (2 * nff), dn_bytes / (size_t) E, gu_bytes / 2,
                             down_off, limit};
            if (E != 4096 || nff != 2048) geo.n_embd = E, geo.n_ff = nff;
            geo.offs = pf_off_d_ + ps[i0].b;
            if (gate_up && use_f16_moe)
                rf16::experts(wb, 0, geo, np, cum_d + cq, cum_h + cq, tiles, (const uint16_t*) Xa, rtok_d + a + lo,
                              (uint16_t*) Ha, OUTP + (size_t) lo * E, s);
            else if (gate_up)
                rf::experts(wb, 0, geo, np, cum_d + cq, cum_h + cq, tiles, Xa, rtok_d + a + lo, Ha,
                            OUTP + (size_t) lo * E, s);
            else
                rf::experts_down(wb, 0, geo, np, cum_d + cq, cum_h + cq, tiles, Ha + rf::act_bytes(lo, nff),
                                 OUTP + (size_t) lo * E, s);
            cq += np + 1;
        }
    };
#endif
    (void) fused;
    uint8_t* tier_slot[4] = {};   // (a stream's slot: an expert's matrix, read from the tier right before its product)
    for (int i = 0; i < ns; ++i) tier_slot[i] = (uint8_t*) pf_staged_ + (size_t) i * pf_staged_bytes_;
    std::vector<Piece> ps;
    int bp = 0, j = 0, jr = 0, pf_w = 0;
    for (int a = 0; a < rows;) {
        const int b = std::min(rows, a + W), nr = b - a;
        const int pf_sb = 4 + 5 * std::min(pf_w++, 7);
        ps.clear();
        for (int at = a; at < b;) {
            const int take = std::min(cnts[j] - jr, b - at);
            if (take > 0) {
                pf_bnd_h_[2 * bp] = at - a;
                pf_bnd_h_[2 * bp + 1] = at - a + take;
                ps.push_back({j, at - a, at - a + take, bp++});
            }
            at += take;
            jr += take;
            if (jr == cnts[j]) { ++j; jr = 0; }
        }
#if defined(MAYA_HIP_PREFILL_FUSED)
        if (fused && fmode == 1) {
            fused_run(ps, a, true);
            gb::moe_combine_add(OUTP, r0 + a, r0 + a, r0 + b, pos_d, rw_d, T, K, E, out_acc, s);
            pf_stamp(pf_sb + 4);
            a = b;
            if (bp + n + 2 > NB) {   // (the tables are reused from their start)
                if (!check(cudaStreamSynchronize(s), "prompt window", err, device_)) return false;
                bp = 0;
                cq = 0;
            }
            continue;
        }
#endif
        mmq::quantize(x32 != nullptr ? x32 : x_d, rtok_d + a, Xq, gu_type, E, E, nr, s);
        glmpf::mmq_clamp(dsa, Xq, nr, E, gu_type, s);
        pf_stamp(pf_sb);
        bool done = false;
#if defined(MAYA_USE_HIP) && defined(MAYA_HIP_PREFILL_DOT)
        if (dot && held(ps)) {
            dot_ex.clear();
            for (const auto& pc : ps) dot_ex.push_back({dev_of[(size_t) pc.j], pc.lo, pc.hi});
            done = gcn::product(gu_type, dot_ex.data(), (int) dot_ex.size(), Xq, nr, 2 * (int64_t) nff, E, GU, 2 * (int64_t) nff, s);
        }
#endif
        if (!done) {
            int pi = 0;
            fan_out();
            for (const auto& pc : ps) {
                const int si = pi % ns;
                const uint8_t* tier = staged != nullptr ? staged[(size_t) pc.j] : nullptr;
                if (tier != nullptr) {
                    cudaMemcpyAsync(tier_slot[si], tier, gu_bytes, cudaMemcpyHostToDevice, st[si]);
                    ++tier_copies;
                    tier_bytes += (long long) gu_bytes;
                }
                mmq::Product P;
                P.w = tier != nullptr ? tier_slot[si] : dev_of[(size_t) pc.j];
                P.type = gu_type;
                P.w_rows = 2 * (int64_t) nff;
                P.w_cols = E;
                P.expert_bytes = gu_bytes;
                P.n = 1;
                P.xq = Xq;
                P.bounds = pf_bnd_d_ + 2 * pc.b;
                P.ids = iota;
                P.total_rows = nr;
                P.max_rows = pc.hi - pc.lo;
                P.dst = GU;
                P.ld_dst = 2 * (int64_t) nff;
                mq.run(P, st[si]);
                ++pi;
            }
            fan_in();
        }
        pf_stamp(pf_sb + 1);
        gb::swiglu_rows(GU, GU, nr, nff, limit, s, 2 * nff);
#if defined(MAYA_HIP_PREFILL_FUSED)
        if (fused) {   // (mode 2: H rounded as the fused gate/up writes it, the down in one launch)
            rf::quantize_rows(GU, 2 * (int64_t) nff, iota, nr, nff, Ha, s);
            fused_run(ps, a, false);
        }
#endif
        if (!fused) mmq::quantize(GU, nullptr, Hq, d_type, nff, 2 * (int64_t) nff, nr, s);
        if (!fused) glmpf::mmq_clamp(dsa, Hq, nr, nff, d_type, s);
        pf_stamp(pf_sb + 2);
        done = false;
#if defined(MAYA_USE_HIP) && defined(MAYA_HIP_PREFILL_DOT)
        if (dot && held(ps)) {
            dot_ex.clear();
            for (const auto& pc : ps) dot_ex.push_back({dev_of[(size_t) pc.j] + down_off, pc.lo, pc.hi});
            done = gcn::product(d_type, dot_ex.data(), (int) dot_ex.size(), Hq, nr, E, nff, OUTP, E, s);
        }
#endif
        if (!done) {
            int pi = 0;
            fan_out();
            for (const auto& pc : ps) {
                if (fused) break;
                const int si = pi % ns;
                const uint8_t* tier = staged != nullptr ? staged[(size_t) pc.j] : nullptr;
                if (tier != nullptr) {
                    cudaMemcpyAsync(tier_slot[si], tier + down_off, dn_bytes, cudaMemcpyHostToDevice, st[si]);
                    ++tier_copies;
                    tier_bytes += (long long) dn_bytes;
                }
                mmq::Product D;
                D.w = (tier != nullptr ? tier_slot[si] : dev_of[(size_t) pc.j]) + down_off;
                D.type = d_type;
                D.w_rows = E;
                D.w_cols = nff;
                D.expert_bytes = dn_bytes;
                D.n = 1;
                D.xq = Hq;
                D.bounds = pf_bnd_d_ + 2 * pc.b;
                D.ids = iota;
                D.total_rows = nr;
                D.max_rows = pc.hi - pc.lo;
                D.dst = OUTP;
                D.ld_dst = E;
                mq.run(D, st[si]);
                ++pi;
            }
            fan_in();
        }
        pf_stamp(pf_sb + 3);
        gb::moe_combine_add(OUTP, r0 + a, r0 + a, r0 + b, pos_d, rw_d, T, K, E, out_acc, s);
        pf_stamp(pf_sb + 4);
        a = b;
        if (2 * (bp + n + 2) > 2 * (hlink::kPfMaxExperts + 8192)) {   // (the bounds table is reused from its start)
            if (!check(cudaStreamSynchronize(s), "prompt window", err, device_)) return false;
            bp = 0;
#if defined(MAYA_HIP_PREFILL_FUSED)
            cq = 0;
#endif
        }
    }
    if (pf_local_ || pf_rows16()) {
        if (pf_out_fp16())
            gb::f32_to_f16(out_acc, (uint16_t*) out_d, (int64_t) T * E, s);
        else
            cudaMemcpyAsync(out_d, out_acc, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToDevice, s);
    }
    pf_stamp(3);
    const auto pp_t1 = std::chrono::steady_clock::now();
    if (!check(cudaStreamSynchronize(s), "prompt layer", err, device_)) return false;
    if (pf_prof) {
        const double enq_ms = std::chrono::duration<double, std::milli>(pp_t1 - pp_t0).count();
        const double wait_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pp_t1).count();
        const double call_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pp_t0).count();
        pp_enq += enq_ms;
        pp_wait += wait_ms;
        pp_tier_copies += tier_copies;
        pp_tier_bytes += tier_bytes;
        // (a prompt's big calls, and every call held for a second or more: its own line, what it was given and its times)
        if (pf_prof >= 2 || T >= 4096 || wait_ms >= 1000.0) {
            const auto wn = std::chrono::system_clock::now();
            const std::time_t ws = std::chrono::system_clock::to_time_t(wn);
            std::tm tm;
            gmtime_r(&ws, &tm);
            char at[16];
            std::strftime(at, sizeof at, "%H:%M:%S", &tm);
            std::fprintf(stderr,
                         "maya-glm-helper pf prof call %s.%03d (UTC): T %d, %d experts (%d from the tier: %lld copies, %.2f GB), "
                         "%d rows, the call %.0f ms (its enqueue %.1f, the wait for its last stream %.0f)\n",
                         at, (int) (std::chrono::duration_cast<std::chrono::milliseconds>(wn.time_since_epoch()).count() % 1000),
                         T, n, n_staged, tier_copies, (double) tier_bytes / 1e9, rows, call_ms, enq_ms, wait_ms);
        }
        // (a call held a second or more: the card's clock after each of its stages, and when its first kernel ran)
        if (pf_st != nullptr && pf_tick_ms > 0.0 && call_ms >= 1000.0 &&
            cudaMemcpy(pf_st_h, pf_st, sizeof pf_st_h, cudaMemcpyDeviceToHost) == cudaSuccess) {
            const unsigned long long first = pf_st_h[0], last = pf_st_h[3];
            const unsigned long long nw = (unsigned long long) std::max(0, std::min(pf_w, 8));
            const auto ms = [&](unsigned long long a, unsigned long long b) { return (double) (b - a) * pf_tick_ms; };
            char at0[16];
            pf_utc_ms(pf_tick0_ms + (double) first * pf_tick_ms, at0, sizeof at0);
            std::fprintf(stderr, "maya-glm-helper pf prof stamps %s (UTC): the widen %.0f", at0, ms(first, pf_st_h[1]));
            unsigned long long at = pf_st_h[2];
            for (unsigned long long k = 0; k < nw; ++k) {
                const unsigned long long* w = pf_st_h + 4 + 5 * k;
                std::fprintf(stderr, " | window %llu: its x %.0f, gate/up %.0f, its h %.0f, down %.0f, combine %.0f", k + 1,
                             ms(at, w[0]), ms(w[0], w[1]), ms(w[1], w[2]), ms(w[2], w[3]), ms(w[3], w[4]));
                at = w[4];
            }
            std::fprintf(stderr, " | the out %.0f ms (the stamps' span %.0f of the call's %.0f; its enqueue %.0f)\n", ms(at, last),
                         ms(first, last), call_ms, enq_ms);
        }
        if (++pp_calls % 64 == 0) {
            std::fprintf(stderr, "maya-glm-helper pf prof: %lld calls (T %d), enqueue %.0f ms, wait %.0f ms, from the tier "
                                 "%lld copies %.2f GB | experts/rows by "
                                 "rows 0: %lld | 1-4: %lld/%lld | 5-8: %lld/%lld | 9-16: %lld/%lld | 17-32: %lld/%lld | "
                                 "33-64: %lld/%lld | 65-128: %lld/%lld | more: %lld/%lld\n",
                         pp_calls, T, pp_enq, pp_wait, pp_tier_copies, (double) pp_tier_bytes / 1e9, pp_hn[0], pp_hn[1],
                         pp_hr[1], pp_hn[2], pp_hr[2], pp_hn[3], pp_hr[3], pp_hn[4], pp_hr[4], pp_hn[5], pp_hr[5],
                         pp_hn[6], pp_hr[6], pp_hn[7], pp_hr[7]);
            pp_enq = pp_wait = 0.0;
            pp_tier_copies = pp_tier_bytes = 0;
            for (int q = 0; q < 8; ++q) pp_hn[q] = pp_hr[q] = 0;
        }
    }
    if (mmq::launch_errors() != errs0) {
        err = "GLM expert helper: MMQ refused a prompt product";
        return false;
    }
    return true;
#else
    (void) gu_type; (void) d_type; (void) down_off; (void) limit; (void) dsa; (void) T; (void) K; (void) n;
    (void) rows; (void) r0; (void) blobs; (void) slot; (void) staged;
    err = "GLM expert helper: prompt products need the helper program of a HIP build";
    return false;
#endif
}

// The same layer for an EXL3 pack's experts: MMQ does not read their trellis, so each expert's rows go through the
// prompt path's EXL3 lane (glmpf::x3_expert_rows: the weights decoded once, FP16 GEMMs), a window of rows at a time,
// and the window's weighted rows are added into out as pf_run does.
bool GlmExpertHelper::pf_run_x3(const maya::kernels::exl3::ExpertLayout& lay, float limit, int T, int K, int n,
                                int rows, int r0, const uint8_t* const* blobs, std::string& err, int slot) {
#if defined(MAYA_USE_HIP)
    namespace gb = maya::kernels::glmb;
    namespace x3 = maya::kernels::exl3;
    if (pf_rows16()) {
        err = "GLM expert helper: the 16-bit exchange's rows are for MMQ's and the dot product's prompt products, not an "
              "EXL3 layer's";
        return false;
    }
    if (pf_ == nullptr || T <= 0 || slot < 0 || slot > 2 || T > (slot > 0 ? pf_slot_cap() : pf_cap_) || K <= 0 || K > hlink::kPfMaxK || n < 0 || n > hlink::kPfMaxExperts ||
        rows < 0 || rows > T * K || r0 < 0) {
        err = "GLM expert helper: invalid prompt call";
        return false;
    }
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const int E = n_embd_, nff = n_ff_;
    if (2 * nff != E) {   // (the lane keeps an expert's gate/up in its own output rows)
        err = "GLM expert helper: EXL3 prompt products need n_embd = 2 x the experts' width";
        return false;
    }
    const auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    // the scratch: the decoded gate/up (or down) in FP16 and the inputs of up to w16_rows rows of one expert, and the
    // window's output rows (MAYA_GLM_LINK_PF_WIN rows, default 8192)
    const int64_t w16_rows = 2048;
    const int64_t w16_elems = (int64_t) 2 * nff * E + 2 * w16_rows * E;
    if (pf_x3_win_ == 0 && !pf_x3_init(err)) return false;
    const int W = pf_x3_win_;
    uint16_t* w16 = (uint16_t*) pf_x3_scratch_;
    float* OUTP = (float*) ((uint8_t*) pf_x3_scratch_ + al((size_t) w16_elems * sizeof(uint16_t)));
    // each expert's blob as this GPU reads it (the registered shared tier, in place)
    std::vector<const uint8_t*> dev_of((size_t) n, nullptr);
    for (int j = 0; j < n; ++j)
        for (const auto& r : regions_) {
            const uintptr_t off = (uintptr_t) blobs[j] - (uintptr_t) r.host;
            if (blobs[j] != nullptr && (uintptr_t) blobs[j] >= (uintptr_t) r.host && off < r.bytes) {
                dev_of[(size_t) j] = r.mapped + off;
                break;
            }
        }
    const int32_t* cnts = pf_cnts(slot);
    const float* x_d = (const float*) pf_at(slot, &hlink::PfLayout::x, pf_dev_);
    float* out_d = (float*) pf_at(slot, &hlink::PfLayout::out, pf_dev_);
    const int32_t* pos_d = (const int32_t*) pf_at(slot, &hlink::PfLayout::pos, pf_dev_);
    const float* rw_d = (const float*) pf_at(slot, &hlink::PfLayout::rw, pf_dev_);
    const int32_t* rtok_d = (const int32_t*) pf_at(slot, &hlink::PfLayout::rtok, pf_dev_);
    int64_t sum = 0;
    for (int j = 0; j < n; ++j) {
        if (cnts[j] < 0 || dev_of[(size_t) j] == nullptr) {
            err = "GLM expert helper: a prompt expert outside the shared RAM tier";
            return false;
        }
        sum += cnts[j];
    }
    if (sum != rows) {
        err = "GLM expert helper: the prompt experts' rows do not add up";
        return false;
    }
    const int errs0 = x3::launch_errors();
    cudaStream_t s = stream_;
    float* out_acc = out_d;
    if (pf_local_) {
        const int cap = std::max(pf_cap_ / 2, T);
        if (pf_out_vram_ == nullptr || pf_out_vram_T_ < cap) {
            if (pf_out_vram_ != nullptr) {
                cudaStreamSynchronize(s);
                cudaFree(pf_out_vram_);
                pf_out_vram_ = nullptr;
            }
            if (!check(cudaMalloc((void**) &pf_out_vram_, (size_t) cap * (size_t) E * sizeof(float)),
                       "prompt local out", err, device_))
                return false;
            pf_out_vram_T_ = cap;
        }
        out_acc = pf_out_vram_;
    }
    cudaMemsetAsync(out_acc, 0, (size_t) T * E * sizeof(float), s);
    int j = 0, jr = 0;
    for (int a = 0; a < rows;) {
        const int b = std::min(rows, a + W);
        for (int at = a; at < b;) {
            // (an expert's rows in pieces of at most w16_rows: the lane's scratch holds that many inputs)
            const int take = std::min({cnts[j] - jr, b - at, (int) w16_rows});
            if (take > 0)
                glmpf::x3_expert_rows(pf_x3_blas_, s, w16, w16_elems, dev_of[(size_t) j], lay, E, nff, limit, x_d,
                                      rtok_d + at, take, OUTP + (size_t) (at - a) * E);
            at += take;
            jr += take;
            if (jr == cnts[j]) { ++j; jr = 0; }
        }
        gb::moe_combine_add(OUTP, r0 + a, r0 + a, r0 + b, pos_d, rw_d, T, K, E, out_d, s);
        a = b;
    }
    if (!check(cudaStreamSynchronize(s), "EXL3 prompt layer", err, device_)) return false;
    if (x3::launch_errors() != errs0) {
        err = "GLM expert helper: an EXL3 prompt kernel did not run";
        return false;
    }
    return true;
#else
    (void) lay; (void) limit; (void) T; (void) K; (void) n; (void) rows; (void) r0; (void) blobs; (void) slot;
    err = "GLM expert helper: prompt products need the helper program of a HIP build";
    return false;
#endif
}

bool GlmExpertHelper::pf_x3_init(std::string& err) {
#if defined(MAYA_USE_HIP)
    if (pf_x3_win_ != 0) return true;
    DeviceScope scope(device_);
    if (!scope.ok) { err = scope.error(device_); return false; }
    const int E = n_embd_, nff = n_ff_;
    const auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    const int64_t w16_rows = 2048;   // (pf_run_x3's: an expert's rows in pieces of at most this many)
    const int64_t w16_elems = (int64_t) 2 * nff * E + 2 * w16_rows * E;
    {
        const char* wv = std::getenv("MAYA_GLM_LINK_PF_WIN");
        int W = wv != nullptr ? std::atoi(wv) : 8192;
        W = (std::max(W, 256) + 255) & ~255;
        const size_t need = al((size_t) w16_elems * sizeof(uint16_t)) + al((size_t) W * E * sizeof(float));
        if (!check(cudaMalloc(&pf_x3_scratch_, need), "EXL3 prompt scratch", err, device_)) return false;
        pf_x3_blas_ = glmpf::x3_blas_open(stream_);
        if (pf_x3_blas_ == nullptr) {
            err = "GLM expert helper: no BLAS handle for the EXL3 prompt products";
            return false;
        }
        pf_x3_win_ = W;
        std::fprintf(stderr, "maya-glm-helper: EXL3 prompt windows of %d rows (%.0f MB scratch)\n", W, need / 1048576.0);
    }
    return true;
#else
    err = "GLM expert helper: prompt products need the helper program of a HIP build";
    return false;
#endif
}

} // namespace maya::core
