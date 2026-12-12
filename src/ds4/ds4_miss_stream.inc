// DS4_MISS_STREAM (maya-ds4, off by default).  First the CPU-only deterministic split of a request's CPU-lane
// experts between the CPU lane and the streaming GPU links (tests/ds4_miss_stream_test.cpp); below, under
// DS4_MISS_STREAM_SIDECAR, the GPU side ds4_model.cu includes.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace ds4_miss_stream {

struct SplitEntry {
    int rows;
    bool eligible;
};

// Entries must represent distinct experts. -1 means CPU; nonnegative values
// index gpu_ms. Ineligible entries still count toward CPU work. Ties preserve
// input and link order.
// fixed_ms (a link each; none: 0): what a link's job costs before its first
// expert, whatever it holds - its first expert finishes at fixed + gpu, each
// further one gpu later. A link whose first expert would not finish before the
// CPU lane's rest takes none.
inline std::vector<int> split(const std::vector<SplitEntry>& entries,
                              const std::vector<double>& gpu_ms,
                              double cpu_ms, int minimum, bool force,
                              const std::vector<double>& fixed_ms = {}) {
    std::vector<int> result(entries.size(), -1);
    if (gpu_ms.empty() || !(cpu_ms > 0.0)) return result;
    for (double ms : gpu_ms) if (!(ms > 0.0)) return result;
    std::vector<size_t> order;
    double cpu = 0.0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        if (e.rows <= 0) continue;
        cpu += cpu_ms * (0.65 + 0.35 * e.rows);
        if (e.eligible) order.push_back(i);
    }
    if (!force && (int) order.size() < minimum) return result;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return entries[a].rows > entries[b].rows;
    });
    std::vector<double> finish(gpu_ms.size(), 0.0);
    std::vector<char> used(gpu_ms.size(), 0);
    // (when link j would have one more expert done: its fixed cost first, once)
    auto next = [&](size_t j) {
        const double f = !used[j] && j < fixed_ms.size() && fixed_ms[j] > 0.0 ? fixed_ms[j] : 0.0;
        return finish[j] + f + gpu_ms[j];
    };
    for (size_t i : order) {
        size_t best = 0;
        for (size_t j = 1; j < gpu_ms.size(); ++j)
            if (next(j) < next(best)) best = j;
        if (!force && !(next(best) < cpu)) break;
        result[i] = (int) best;
        finish[best] = next(best);
        used[best] = 1;
        cpu -= cpu_ms * (0.65 + 0.35 * entries[i].rows);
    }
    return result;
}

} // namespace ds4_miss_stream

// ---- the GPU sidecar (ds4_model.cu only: DS4_MISS_STREAM_SIDECAR, after the kernels' headers).  One helper GPU takes
// some of a request's CPU-lane experts: each copied from its pinned RAM copy into one of two VRAM slots on a copy
// stream and computed from there on a compute stream by gg::win_experts (a window of one group), the slots in turn.
// Everything the worker thread touches is owned by State (a shared_ptr the thread holds) or copied into the job, so
// a worker left behind a GPU that does not answer never reads the engine's own memory after the engine is gone.
#ifdef DS4_MISS_STREAM_SIDECAR
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace ds4_miss_stream {

// an expert's rows at most, so a request's: gg::win_experts' in a pass (ds4_gguf.cu kMaxEnt) - a request of more
// stays on the CPU lane
constexpr int kRows = maya::ds4::kWin < 32 ? maya::ds4::kWin : 32;
// a job's rows at most: each of its experts' rows after one another (a row once for each expert that serves it)
constexpr int kJobX = kRows * maya::ds4::kPicks;
constexpr int kMaxExps = maya::ds4::kWin * maya::ds4::kPicks;   // a request's distinct experts at most
constexpr int kJobRows = kRows;
// transient weight slots a link has at most (DS4_MISS_STREAM_SLOTS; fewer where the GPU's free VRAM is short)
constexpr int kMaxRing = 8;

struct Meta {   // one expert's tables for win_experts (a token's plan row is 8 entries whatever k is)
    unsigned long long plan_ptr[kRows * 8];
    unsigned long long grp_ptr[2];
    float plan_w[kRows * 8];
    int grp_start[2];
    int n_groups[2];
    int grp_ent[kRows];
};

struct ExpItem {
    const uint8_t* src[3];   // its three matrices in the pinned RAM copy
    int n_tok;
    int tok[kRows];
    float w[kRows];
    int off = 0;   // its first row in the job's buffers (hx, dx, dout, hout): row off + n is its token tok[n]
};

struct Job {
    int T = 0, dim = 0, ff = 0;
    int rows = 0;   // its experts' rows together, one after another (ExpItem::off)
    float limit = 0.0f;
    bool dry = false;   // (the self-test's) every launch and copy, but no group: no block reads a weight
    maya::kernels::exl3::ExpertLayout lay;
    size_t role_bytes[3] = {0, 0, 0};
    std::vector<ExpItem> exps;
};

struct State {
    int dev_id = -1, helper_idx = -1;
    cudaStream_t h2d_st = nullptr, comp_st = nullptr;
    // ev_h2d: an expert's weights are in (recorded and waited for expert by expert: a wait takes the record made
    // before it); ev_comp[b]: the last expert that read transient slot b is done; ev_x: the job's rows and tables in
    cudaEvent_t ev_h2d[kMaxRing] = {}, ev_comp[kMaxRing] = {}, ev_x = nullptr, ev_done = nullptr;
    // the transient slots, ring_n of them: an expert's weights go into the next one in turn, so the copy engine
    // runs that many experts ahead of the kernels before it has to wait for a slot
    uint8_t* wbuf[kMaxRing] = {};
    int ring_n = 0;
    size_t buf_bytes = 0;
    float *dx = nullptr, *dh = nullptr, *dpart = nullptr, *dout = nullptr;
    Meta* dmeta = nullptr;   // device [kMaxExps]: an expert of a job its own tables, never another's
    float *hx = nullptr, *hout = nullptr;   // pinned: the request's rows in, the sums out
    Meta* hmeta = nullptr;                  // pinned [kMaxExps]: an expert's own, so no copy reads one being written
    std::mutex mu;
    std::condition_variable cv;
    bool quit = false;      // (mu)
    unsigned submit = 0;    // (mu) the last job asked for
    std::atomic<unsigned> done{0};   // the last job answered
    std::atomic<bool> ok{false};     // ... cleanly
    std::atomic<bool> busy{false};   // sticky: a job that did not end cleanly - no more jobs, nothing freed
    // where the worker is in its job (the service thread says it when a job does not answer): kStage*, the expert
    // it was at, and the CUDA error a failed job ended with (0: none, or a launch refused by the kernels' own checks)
    std::atomic<int> stage{0}, stage_exp{0}, cuda_err{0};
    Job job;   // the service thread writes it before submit, the worker reads it until done
    std::atomic<uint64_t> stat_layers{0}, stat_gpu_exp{0}, stat_cpu_exp{0}, stat_fallbacks{0};
    std::atomic<uint64_t> stat_job_ns{0};   // the worker's time in its jobs, from taking one to its end on the device
};

enum { kStageIdle = 0, kStageX, kStageWeights, kStageTables, kStageKernels, kStageSums, kStageWait, kStageEnded };
inline const char* stage_name(int s) {
    static const char* const names[] = {"idle", "its rows' copy", "an expert's weights' copy", "an expert's tables' copy",
                                        "an expert's kernels' launch", "the sums' copy back", "waiting for the device",
                                        "ended"};
    return s >= 0 && s <= kStageEnded ? names[s] : "?";
}

// (the engine's thread, the worker joined) everything made by open
inline void release(State& S) {
    int cur = 0;
    cudaGetDevice(&cur);
    if (cudaSetDevice(S.dev_id) == cudaSuccess) {
        for (uint8_t* p : S.wbuf)
            if (p != nullptr) cudaFree(p);
        for (void* p : {(void*) S.dx, (void*) S.dh, (void*) S.dpart, (void*) S.dout, (void*) S.dmeta})
            if (p != nullptr) cudaFree(p);
        for (void* p : {(void*) S.hx, (void*) S.hout, (void*) S.hmeta})
            if (p != nullptr) cudaFreeHost(p);
        for (cudaEvent_t e : S.ev_h2d)
            if (e != nullptr) cudaEventDestroy(e);
        for (cudaEvent_t e : S.ev_comp)
            if (e != nullptr) cudaEventDestroy(e);
        for (cudaEvent_t e : {S.ev_x, S.ev_done})
            if (e != nullptr) cudaEventDestroy(e);
        if (S.h2d_st != nullptr) cudaStreamDestroy(S.h2d_st);
        if (S.comp_st != nullptr) cudaStreamDestroy(S.comp_st);
    }
    cudaSetDevice(cur);
}

// (the load thread, before the worker) the streams, the kernels' scratch for the compute stream, the buffers.
// Transient slots: two, then up to `ring` while the GPU keeps `headroom` bytes free after each (what is opened
// after this, and the kernels' own needs, are not taken from: fewer slots is slower, not wrong)
inline std::shared_ptr<State> open(int dev_id, int helper_idx, size_t buf_bytes, int dim, int ff, std::string& why,
                                   int ring = 2, size_t headroom = 0) {
    auto S = std::make_shared<State>();
    S->dev_id = dev_id;
    S->helper_idx = helper_idx;
    S->buf_bytes = buf_bytes;
    int cur = 0;
    cudaGetDevice(&cur);
    bool ok = cudaSetDevice(dev_id) == cudaSuccess;
    auto dev = [&](size_t b) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, (b + 255) & ~(size_t) 255) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        return p;
    };
    auto host = [&](size_t b) -> void* {
        void* p = nullptr;
        if (!ok || cudaHostAlloc(&p, b, cudaHostAllocPortable) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        return p;
    };
    ok = ok && cudaStreamCreateWithFlags(&S->h2d_st, cudaStreamNonBlocking) == cudaSuccess &&
         cudaStreamCreateWithFlags(&S->comp_st, cudaStreamNonBlocking) == cudaSuccess &&
         maya::ds4::gguf::prepare(S->comp_st);
    for (int b = 0; b < kMaxRing; ++b)
        ok = ok && cudaEventCreateWithFlags(&S->ev_h2d[b], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&S->ev_comp[b], cudaEventDisableTiming) == cudaSuccess;
    ok = ok && cudaEventCreateWithFlags(&S->ev_x, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&S->ev_done, cudaEventDisableTiming) == cudaSuccess;
    // (x and the sums: a job's rows; h and the parts: one expert's rows, 8 entries a row as win_experts numbers them)
    const size_t xb = (size_t) kJobX * (size_t) dim * 4, hb = (size_t) kRows * 8 * (size_t) ff * 4,
                 pb = (size_t) kRows * 8 * (size_t) dim * 4;
    for (int b = 0; b < 2; ++b) S->wbuf[b] = (uint8_t*) dev(buf_bytes);
    S->ring_n = 2;
    S->dmeta = (Meta*) dev((size_t) kMaxExps * sizeof(Meta));
    S->dx = (float*) dev(xb);
    S->dh = (float*) dev(hb);
    S->dpart = (float*) dev(pb);
    S->dout = (float*) dev(xb);
    S->hx = (float*) host(xb);
    S->hout = (float*) host(xb);
    S->hmeta = (Meta*) host((size_t) kMaxExps * sizeof(Meta));
    // (rows no pick uses are quantized with the rest: never left as they came)
    ok = ok && cudaMemset(S->dx, 0, xb) == cudaSuccess && cudaMemset(S->dh, 0, hb) == cudaSuccess &&
         cudaMemset(S->dpart, 0, pb) == cudaSuccess && cudaMemset(S->dout, 0, xb) == cudaSuccess;
    if (ok) std::memset(S->hx, 0, xb);
    // (the slots past two, last: only out of what is free beyond the headroom - one that does not fit ends them)
    while (ok && S->ring_n < ring && S->ring_n < kMaxRing) {
        size_t fr = 0, tot = 0;
        void* p = nullptr;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < ((buf_bytes + 255) & ~(size_t) 255) + headroom ||
            cudaMalloc(&p, (buf_bytes + 255) & ~(size_t) 255) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        S->wbuf[S->ring_n++] = (uint8_t*) p;
    }
    if (!ok) {
        why = std::string("CUDA") + std::to_string(dev_id) + ": its streams, scratch or buffers (" +
              cudaGetErrorString(cudaGetLastError()) + ")";
        cudaSetDevice(cur);
        release(*S);
        return nullptr;
    }
    cudaSetDevice(cur);
    return S;
}

// win_experts' arguments for the job's expert i (its tables on the device): one expert (k 1) on its own T rows -
// x's and dout's rows from `off` - and nothing else: no other row is rounded, launched for or summed
inline maya::kernels::exl3::WinArgs win_args(const State& S, int i, const maya::kernels::exl3::ExpertLayout& lay,
                                             int T, int off, int dim, int ff, float limit) {
    maya::kernels::exl3::WinArgs wa;
    wa.grp_ptr = S.dmeta[i].grp_ptr;
    wa.grp_start = S.dmeta[i].grp_start;
    wa.grp_ent = S.dmeta[i].grp_ent;
    wa.n_groups = S.dmeta[i].n_groups;
    wa.plan_ptr = S.dmeta[i].plan_ptr;
    wa.plan_w = S.dmeta[i].plan_w;
    wa.x = S.dx + (size_t) off * (size_t) dim;
    wa.x_stride = (size_t) dim;
    wa.h = S.dh;
    wa.part = S.dpart;
    wa.out = S.dout + (size_t) off * (size_t) dim;
    wa.out_stride = (size_t) dim;
    wa.lay = lay;
    wa.T = T;
    wa.k = 1;
    wa.n_embd = dim;
    wa.n_ff = ff;
    wa.limit = limit;
    return wa;
}

// (the load thread, before the worker starts and before any kernel waits on this GPU) everything run() can launch
// for experts of this layout, launched once: with CUDA's lazy module loading a kernel's first launch loads its code
// under the context's lock, which waits for every kernel running on the GPU - and the helper's take kernel runs
// until the service thread answers, which waits for this job: neither would end.  No group (n_groups 0), so every
// expert block returns at once.  Every row count an expert can have, 1 .. kRows, not a sample of them: which kernel
// a launch is, is chosen on the host from the rows (ds4_gguf.cu's launch_groups: 1, 4, 8, 16 entries a pass; ds4_iq.cu's
// gu_ne / dn_ne: 1, 2, 3, 4, 5, 6, 8, 16 - the low-bit types' 2, 3, 5 and 6 were first launched in a job once), the
// layout's types and the device, and nothing a job has that this has not.  The copies and the events on their own
// streams too.  false: a launch did not go in - the link is not used
inline bool warm(State& S, const maya::kernels::exl3::ExpertLayout& lay, int dim, int ff, float limit) {
    int cur = 0;
    cudaGetDevice(&cur);
    bool ok = cudaSetDevice(S.dev_id) == cudaSuccess;
    const int e0 = maya::ds4::gguf::launch_errors();
    const size_t D = (size_t) dim;
    Meta& m = S.hmeta[0];
    std::memset(&m, 0, sizeof(Meta));
    m.grp_ptr[0] = (unsigned long long) (uintptr_t) S.wbuf[0];
    ok = ok && cudaMemsetAsync(S.wbuf[0], 0, S.buf_bytes, S.comp_st) == cudaSuccess &&
         cudaMemcpyAsync(S.dx, S.hx, D * 4, cudaMemcpyHostToDevice, S.h2d_st) == cudaSuccess &&
         cudaMemcpyAsync(S.dmeta, &m, sizeof(Meta), cudaMemcpyHostToDevice, S.h2d_st) == cudaSuccess &&
         cudaEventRecord(S.ev_x, S.h2d_st) == cudaSuccess &&
         cudaStreamWaitEvent(S.comp_st, S.ev_x, 0) == cudaSuccess &&
         cudaMemcpyAsync(S.wbuf[1], &m, sizeof(Meta), cudaMemcpyHostToDevice, S.h2d_st) == cudaSuccess &&
         cudaEventRecord(S.ev_h2d[0], S.h2d_st) == cudaSuccess &&
         cudaStreamWaitEvent(S.comp_st, S.ev_h2d[0], 0) == cudaSuccess;
    for (int T = 1; ok && T <= kRows; ++T) {
        ok = cudaMemsetAsync(S.dout, 0, (size_t) T * D * 4, S.comp_st) == cudaSuccess &&
             maya::ds4::gguf::win_experts(win_args(S, 0, lay, T, 0, dim, ff, limit), S.comp_st);
    }
    ok = ok && cudaEventRecord(S.ev_comp[0], S.comp_st) == cudaSuccess &&
         cudaMemcpyAsync(S.hout, S.dout, D * 4, cudaMemcpyDeviceToHost, S.comp_st) == cudaSuccess &&
         cudaEventRecord(S.ev_done, S.comp_st) == cudaSuccess;
    // (whatever went in ends before anything is judged or reused)
    const bool ended = cudaStreamSynchronize(S.h2d_st) == cudaSuccess && cudaStreamSynchronize(S.comp_st) == cudaSuccess;
    ok = ok && ended && cudaGetLastError() == cudaSuccess && maya::ds4::gguf::launch_errors() == e0;
    if (ended) {   // (as open left them)
        const size_t xb = (size_t) kJobX * D * 4;
        ok = cudaMemset(S.dx, 0, xb) == cudaSuccess && cudaMemset(S.dout, 0, xb) == cudaSuccess && ok;
    }
    if (!ok) (void) cudaGetLastError();
    cudaSetDevice(cur);
    return ok;
}

// (the worker) the job's launches, all of them, then its end waited for.  false: something failed or was left
// half-queued - the caller stops streaming for good
inline bool run(State& S) {
    const Job& j = S.job;
    const size_t D = (size_t) j.dim, xb = (size_t) j.rows * D * 4;
    const int e0 = maya::ds4::gguf::launch_errors();
    bool ok = j.rows >= 1 && j.rows <= kJobX && j.exps.size() <= (size_t) kMaxExps;
    for (const ExpItem& ex : j.exps)
        ok = ok && ex.n_tok >= 1 && ex.n_tok <= kRows && ex.off >= 0 && ex.off + ex.n_tok <= j.rows;
    S.cuda_err.store(0, std::memory_order_relaxed);
    S.stage_exp.store(0, std::memory_order_relaxed);
    // every expert's tables first, on the host: where its weights will be (the next transient slot in turn) is
    // known before anything is copied
    S.stage.store(kStageTables, std::memory_order_relaxed);
    const size_t ne = ok ? j.exps.size() : 0;
    int8_t slot[kMaxExps];   // by expert: its transient slot
    int nt = 0;
    for (size_t i = 0; i < ne; ++i) {
        const ExpItem& ex = j.exps[i];
        slot[i] = (int8_t) (nt++ % S.ring_n);
        Meta& m = S.hmeta[i];
        std::memset(&m, 0, sizeof(Meta));
        const unsigned long long blob = (unsigned long long) (uintptr_t) S.wbuf[slot[i]];
        for (int n = 0; n < ex.n_tok; ++n) {   // (its own rows, 0 .. n_tok: row n is the job's row off + n)
            m.plan_ptr[n * 8] = blob;
            m.plan_w[n * 8] = ex.w[n];
            m.grp_ent[n] = n << 3;
        }
        m.grp_ptr[0] = blob;
        m.grp_start[1] = ex.n_tok;
        m.n_groups[0] = j.dry ? 0 : 1;
    }
    // the copy engine's stream, back to back, whatever the kernels' stream is doing: the job's rows and all its
    // tables, then expert after expert's weights; the kernels' stream takes each as it lands
    S.stage.store(kStageX, std::memory_order_relaxed);
    ok = ok && cudaMemcpyAsync(S.dx, S.hx, xb, cudaMemcpyHostToDevice, S.h2d_st) == cudaSuccess &&
         cudaMemcpyAsync(S.dmeta, S.hmeta, ne * sizeof(Meta), cudaMemcpyHostToDevice, S.h2d_st) == cudaSuccess &&
         cudaEventRecord(S.ev_x, S.h2d_st) == cudaSuccess && cudaStreamWaitEvent(S.comp_st, S.ev_x, 0) == cudaSuccess;
    nt = 0;
    for (size_t i = 0; ok && i < ne; ++i) {
        const ExpItem& ex = j.exps[i];
        const int b = slot[i], ev = (int) (i % (size_t) kMaxRing);
        S.stage_exp.store((int) i, std::memory_order_relaxed);
        S.stage.store(kStageWeights, std::memory_order_relaxed);
        // (slot b again, the ring once round: only when the expert that read it last is done - ev_comp[b],
        //  recorded after each expert in slot b)
        if (nt >= S.ring_n) ok = cudaStreamWaitEvent(S.h2d_st, S.ev_comp[b], 0) == cudaSuccess;
        for (int r = 0; r < 3 && ok; ++r)
            ok = cudaMemcpyAsync(S.wbuf[b] + j.lay.trellis[r], ex.src[r], j.role_bytes[r], cudaMemcpyHostToDevice,
                                 S.h2d_st) == cudaSuccess;
        ok = ok && cudaEventRecord(S.ev_h2d[ev], S.h2d_st) == cudaSuccess &&
             cudaStreamWaitEvent(S.comp_st, S.ev_h2d[ev], 0) == cudaSuccess;
        ++nt;
        S.stage.store(kStageKernels, std::memory_order_relaxed);
        if (ok) {
            // one group of the expert's rows, and those rows only: each one's weighted part into its own row of dout
            // (every row of the expert's is written; the service thread adds the rows of a token)
            ok = maya::ds4::gguf::win_experts(win_args(S, (int) i, j.lay, ex.n_tok, ex.off, j.dim, j.ff, j.limit),
                                              S.comp_st);
        }
        ok = ok && cudaEventRecord(S.ev_comp[b], S.comp_st) == cudaSuccess;
    }
    if (ok) S.stage.store(kStageSums, std::memory_order_relaxed);
    ok = ok && cudaMemcpyAsync(S.hout, S.dout, xb, cudaMemcpyDeviceToHost, S.comp_st) == cudaSuccess &&
         cudaEventRecord(S.ev_done, S.comp_st) == cudaSuccess;
    const cudaError_t le = cudaGetLastError();   // (read once: it clears)
    ok = ok && le == cudaSuccess && maya::ds4::gguf::launch_errors() == e0;
    if (!ok) {   // (the stage stays where it failed)
        S.cuda_err.store((int) le, std::memory_order_relaxed);
        return false;
    }
    S.stage.store(kStageWait, std::memory_order_relaxed);
    const cudaError_t se = cudaEventSynchronize(S.ev_done);
    if (se != cudaSuccess) {
        S.cuda_err.store((int) se, std::memory_order_relaxed);
        (void) cudaGetLastError();
        return false;
    }
    S.stage.store(kStageEnded, std::memory_order_relaxed);
    return true;
}

inline void worker(std::shared_ptr<State> S) {
    const bool dev_ok = cudaSetDevice(S->dev_id) == cudaSuccess;
    unsigned seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(S->mu);
            S->cv.wait(lk, [&] { return S->quit || S->submit != seen; });
            if (S->submit == seen) return;   // (the end: after what was asked)
            seen = S->submit;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = dev_ok && run(*S);
        S->stat_job_ns.fetch_add(
            (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
            std::memory_order_relaxed);
        S->ok.store(ok, std::memory_order_relaxed);
        S->done.store(seen, std::memory_order_release);
    }
}

// (the service thread, S.job written) the job to the worker: its number, which done takes once it is answered
inline unsigned submit(State& S) {
    unsigned seq;
    {
        std::lock_guard<std::mutex> lk(S.mu);
        seq = ++S.submit;
    }
    S.cv.notify_one();
    return seq;
}

// ---- maya-ds4 --miss-stream-selftest <CUDA id> (-cold: without the load's launches): the sidecar's jobs beside a
// kernel that does not end, on one GPU, no model.  A kernel spins on its own stream until the host says so - as a
// helper's take kernel does until the service thread answers - while jobs of one expert go through the worker: every
// expert type the device kernels take, every row count 1 .. kRows.  A job must end while that kernel still runs.
// With the load's launches (warm) none may be late whatever CUDA_MODULE_LOADING is; without them, under lazy
// loading, each first launch waits for the spinning kernel - the 5 s timeouts' cause, shown.  The jobs launch as the
// engine's do but compute nothing (Job::dry: no group), so no weights or tables are needed.  0: none late
__global__ void selftest_spin_kernel(const unsigned* flag, unsigned long long bound) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    unsigned long long t0 = 0ULL, t = 0ULL;
#if defined(__CUDA_ARCH__)
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
#endif
    for (;;) {
        if (*(volatile const unsigned*) flag != 0u) return;
#if defined(__CUDA_ARCH__)
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));   // (ns: it ends by itself after `bound`)
#else
        ++t;
#endif
        if (t - t0 > bound) return;
    }
}

inline int selftest(int dev, bool do_warm, int dim, int ff, int wait_ms, int max_late) {
    namespace gg = maya::ds4::gguf;
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); };
    const char* ml = std::getenv("CUDA_MODULE_LOADING");
    cudaDeviceProp pr{};
    if (cudaSetDevice(dev) != cudaSuccess || cudaGetDeviceProperties(&pr, dev) != cudaSuccess) {
        std::fprintf(stderr, "miss-stream selftest: no CUDA%d\n", dev);
        return 2;
    }
    struct Kind {
        maya::kernels::exl3::ExpertLayout lay;
        size_t bytes[3] = {0, 0, 0};
        int type = 0;
    };
    std::vector<Kind> kinds;
    size_t maxb = 0;
    for (int ty : {gg::kTypeMXFP4, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29}) {   // (ggml's ids: Q8_0, the K and IQ types)
        if (!gg::expert_type_ok(ty)) continue;
        Kind k;
        k.type = ty;
        size_t off = 0;
        bool ok = true;
        for (int r = 0; r < 3; ++r) {   // (gate, up [ff][dim], down [dim][ff]: as the engine lays a GGUF's expert out)
            const int n = r < 2 ? ff : dim, kk = r < 2 ? dim : ff;
            k.bytes[r] = (size_t) n * gg::type_row_bytes(ty, kk);
            ok = ok && k.bytes[r] > 0;
            k.lay.trellis[r] = k.lay.suh[r] = k.lay.svh[r] = off;
            k.lay.gg_type[r] = ty;
            off += (k.bytes[r] + 255) & ~(size_t) 255;
        }
        if (!ok) continue;
        k.lay.fmt = gg::kFmtMXFP4;
        maxb = std::max(maxb, off);
        kinds.push_back(k);
    }
    std::string why;
    const char* sl = std::getenv("MAYA_DS4_MISS_STREAM_SLOTS");
    if (sl == nullptr) sl = std::getenv("DS4_MISS_STREAM_SLOTS");
    const int ring = sl != nullptr ? std::min(std::max(std::atoi(sl), 2), kMaxRing) : 6;
    std::shared_ptr<State> S = kinds.empty() ? nullptr : open(dev, 0, maxb, dim, ff, why, ring, (size_t) 256 << 20);
    void *zsrc = nullptr, *fl = nullptr;
    cudaStream_t spin_st = nullptr;
    if (S == nullptr || cudaHostAlloc(&zsrc, maxb, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&fl, 4096, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaStreamCreateWithFlags(&spin_st, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "miss-stream selftest: CUDA%d: %s\n", dev, why.empty() ? "its buffers" : why.c_str());
        return 2;
    }
    std::memset(zsrc, 0, maxb);
    volatile unsigned* flag = (volatile unsigned*) fl;
    const float limit = 10.0f;
    // (the spinning kernel's own first launch, and the load's launches when asked: nothing runs yet)
    *flag = 1u;
    selftest_spin_kernel<<<1, 32, 0, spin_st>>>((const unsigned*) fl, 0ULL);
    bool ok = cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(spin_st) == cudaSuccess;
    const auto tw = clk::now();
    for (size_t k = 0; ok && do_warm && k < kinds.size(); ++k) ok = warm(*S, kinds[k].lay, dim, ff, limit);
    const double warm_ms = ms_since(tw);
    if (!ok) {
        std::fprintf(stderr, "miss-stream selftest: CUDA%d: the first launches did not go in\n", dev);
        return 2;
    }
    std::fprintf(stderr, "miss-stream selftest: CUDA%d (%s, sm_%d%d), CUDA_MODULE_LOADING=%s, %zu expert types x %d row "
                         "counts and a job of %d experts each (%d transient slots of %.1f MiB), dim %d ff %d, %s\n",
                 dev, pr.name, pr.major, pr.minor, ml != nullptr ? ml : "(unset)", kinds.size(), kRows,
                 2 * S->ring_n + 3, S->ring_n, (double) maxb / 1048576.0, dim, ff,
                 do_warm ? "after the load's launches" : "WITHOUT the load's launches (cold)");
    if (do_warm) std::fprintf(stderr, "miss-stream selftest: the load's launches took %.0f ms\n", warm_ms);
    auto arm = [&] {
        *flag = 0u;
        selftest_spin_kernel<<<1, 32, 0, spin_st>>>((const unsigned*) fl, 60000000000ULL);
        return cudaGetLastError() == cudaSuccess;
    };
    auto disarm = [&] {
        *flag = 1u;
        return cudaStreamSynchronize(spin_st) == cudaSuccess;
    };
    std::thread th(worker, S);
    int jobs = 0, late = 0, failed = 0;
    double worst = 0.0;
    bool stuck = false;
    ok = arm();
    for (size_t k = 0; ok && !stuck && failed == 0 && late < max_late && k < kinds.size(); ++k)
        for (int c = 1; ok && !stuck && failed == 0 && late < max_late && c <= kRows + 1; ++c) {
            // (an expert of every row count; last, more experts than twice the slots: the ring goes round)
            const int T = c <= kRows ? c : 2, nx = c <= kRows ? 1 : 2 * S->ring_n + 3;
            Job& j = S->job;
            j.exps.clear();
            for (int x = 0; x < nx; ++x) {
                ExpItem ex;
                for (int r = 0; r < 3; ++r) ex.src[r] = (const uint8_t*) zsrc + kinds[k].lay.trellis[r];
                ex.n_tok = T;
                ex.off = x * T;
                for (int n = 0; n < T; ++n) ex.tok[n] = n, ex.w[n] = 1.0f;
                j.exps.push_back(ex);
            }
            j.T = T;
            j.rows = nx * T;
            j.dim = dim;
            j.ff = ff;
            j.limit = limit;
            j.lay = kinds[k].lay;
            j.dry = true;
            for (int r = 0; r < 3; ++r) j.role_bytes[r] = kinds[k].bytes[r];
            const auto t0 = clk::now();
            const unsigned seq = submit(*S);
            auto ended = [&] { return S->done.load(std::memory_order_acquire) == seq; };
            while (!ended() && ms_since(t0) < (double) wait_ms) std::this_thread::sleep_for(std::chrono::microseconds(50));
            ++jobs;
            if (!ended()) {   // (beside the running kernel it does not end: the kernel let go, then it must)
                ++late;
                std::fprintf(stderr, "miss-stream selftest: LATE: %s, %d rows: not ended in %d ms beside a running kernel, at "
                                     "%s\n",
                             gg::type_name(kinds[k].type), T, wait_ms, stage_name(S->stage.load()));
                if (nx > 1) std::fprintf(stderr, "miss-stream selftest:       (the job of %d experts)\n", nx);
                disarm();
                const auto t1 = clk::now();
                while (!ended() && ms_since(t1) < 20000.0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                stuck = !ended();
                if (!stuck) std::fprintf(stderr, "miss-stream selftest:       ... ended %.0f ms after that kernel did\n",
                                         ms_since(t1));
                ok = stuck || arm();
            } else if (!S->ok.load()) {
                ++failed;
                const int ce = S->cuda_err.load();
                std::fprintf(stderr, "miss-stream selftest: FAILED: %s, %d rows: the job failed at %s%s%s\n",
                             gg::type_name(kinds[k].type), T, stage_name(S->stage.load()), ce != 0 ? ": " : "",
                             ce != 0 ? cudaGetErrorString((cudaError_t) ce) : "");
            } else
                worst = std::max(worst, ms_since(t0));
        }
    std::fprintf(stderr, "miss-stream selftest: %d jobs beside a running kernel: %d late%s, %d failed, the slowest clean one "
                         "%.2f ms - %s\n",
                 jobs, late, late >= max_late ? " (stopped there)" : "", failed, worst,
                 !ok || stuck ? "BROKEN" : late == 0 && failed == 0 ? "PASS" : "FAIL");
    if (stuck) std::_Exit(3);   // (its worker is still in a CUDA call: nothing to join)
    disarm();
    {
        std::lock_guard<std::mutex> lk(S->mu);
        S->quit = true;
    }
    S->cv.notify_all();
    th.join();
    release(*S);
    cudaFreeHost(zsrc);
    cudaFreeHost(fl);
    cudaStreamDestroy(spin_st);
    return !ok ? 2 : late == 0 && failed == 0 ? 0 : 1;
}

} // namespace ds4_miss_stream
#endif   // DS4_MISS_STREAM_SIDECAR
