// src/core/glm_tp.cu - GLM tensor parallel (MAYA_GLM_TP=N, opt-in): the members, the host all-reduce, the cuts.
//
// The members are Glm5Models on GPUs of one kind.  Each loads EVERY layer with a slice of it: heads [h0, h1) of the
// KDA mixer (q/k/v rows, conv channels, gates, beta, the recurrent state) and of the MLA mixer (q_b rows, k_b/v_b
// heads), the output projections' matching columns, FFN width [f0, f1) of each layer's routed experts, shared expert
// and dense FFN (gate/up rows, down columns), and a copy of the rest (the hyper-connections, the router, the MLA
// latent and the DSA indexer, the norms).  Member 0 drives: a token is queued on every member at once by one thread a
// member, each member's mixer part and FFN part (n_embd floats) go to pinned host memory with a flag, the driver's
// thread adds them IN MEMBER ORDER and releases the sum, which every member reads back into the same buffer - so the
// members' residual copies stay identical bit for bit and every run gives the same tokens.  Member 0 also holds the
// head.  This version: GLM-5.3-Flash GGUF packs, every expert slice in VRAM, the token path only (prompts too).
#include "glm_fast_state.hpp"
#include "glm_residual.hpp"
#include "maya/core/glm_model.hpp"
#include "maya/kernels/glm_fast.hpp"
#include "maya/kernels/glm_v100.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <vector>
#ifdef __linux__
#include <fcntl.h>   // posix_fadvise (the MAYA_GLM_TP_SLICE_READ=2 load's sweep)
#endif

namespace maya::core {

namespace {
constexpr size_t kLine = 16;   // flags 64 bytes apart (unsigned)
inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void cpu_relax() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

// a member's part (n4 float4s) into the host's slot, then its flag = v once every value is out
__global__ void tp_publish_kernel(const float4* __restrict__ src, float4* dst, int n4, unsigned* flag, unsigned v) {
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile unsigned*) flag = v;
        __threadfence_system();
    }
}
// once the host's fin flag reaches v (wrapping compare; given up after ~2^37 cycles), the sum into dst
__global__ void tp_pull_kernel(const unsigned* fin, unsigned v, float* __restrict__ dst, const float* src, int n) {
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        while ((int) (*(const volatile unsigned*) fin - v) < 0)
            if (clock64() - t0 > (1ll << 37)) break;
    }
    __syncthreads();
    const volatile float* s = src;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = s[i];
}
}  // namespace

// The host side of a group: the mapped slots and flags, the members' enqueue threads, the counters.
struct GlmTpGroup {
    int n = 0;
    size_t E = 0, stride = 0;
    float* part = nullptr;      // n x stride (mapped, pinned)
    float* sum = nullptr;       // stride
    unsigned* flags = nullptr;  // n x kLine
    unsigned* fin = nullptr;    // kLine
    unsigned seq = 0;
    bool broken = false;
    std::atomic<int> fails{0};
    // the crew: one thread a member, each running job(i) per token
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::function<void(int)> job;
    unsigned gen = 0;
    int left = 0;
    bool quit = false;
    // MAYA_GLM_TP_PROF: per token, the driver's wait for the members' parts and its sums
    bool prof = false;
    double t_tok = 0, t_wait = 0, t_sum = 0, t_last = 0;
    uint64_t n_tok = 0, n_ar = 0;
    // Volta direct GPU-to-GPU P2P all-reduce + sharded head gather (sm_70 only, tested at load)
    bool p2p_on = false;
    bool shard_head = false;
    bool pf_ar_f32 = false;
    int pf_slice_cap = 0;
    std::vector<int> devs;
    float* p2p_recv[8] = {};
    unsigned* p2p_flag[8] = {};
    unsigned* p2p_seq[8] = {};
    void* pf_rs[8] = {};
    void* pf_ag[8] = {};
    void* pf_src[8] = {};
    unsigned* pf_flag[8] = {};
    unsigned* pf_seq[8] = {};
    unsigned pf_host_seq[8] = {};
    cudaEvent_t ev_head[8] = {};

    bool init_p2p(const std::vector<int>& dev_list) {
        if (const char* v = getenv("MAYA_GLM_TP_P2P"); v != nullptr && std::atoi(v) == 0) return false;
        if (!maya::kernels::glm_v100::compiled() || (int) dev_list.size() != n || n < 2 || n > 8) return false;
        for (int d : dev_list)
            if (!maya::kernels::glm_v100::is_sm70_device(d)) return false;
        devs = dev_list;
        // Enable bidirectional peer access on every directed pair.
        for (int i = 0; i < n; ++i) {
            cudaSetDevice(devs[(size_t) i]);
            for (int j = 0; j < n; ++j) {
                if (i == j) continue;
                int can = 0;
                if (cudaDeviceCanAccessPeer(&can, devs[(size_t) i], devs[(size_t) j]) != cudaSuccess || !can) {
                    destroy_p2p();
                    return false;
                }
                const cudaError_t e = cudaDeviceEnablePeerAccess(devs[(size_t) j], 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                    (void) cudaGetLastError();
                    destroy_p2p();
                    return false;
                }
                (void) cudaGetLastError();
            }
        }
        pf_ar_f32 = getenv("MAYA_GLM_TP_PF_AR_F32") != nullptr && std::atoi(getenv("MAYA_GLM_TP_PF_AR_F32")) != 0;
        pf_slice_cap = (4096 + n - 1) / n;  // covers up to T=4096 chunks
        const size_t pf_elem_bytes = pf_ar_f32 ? sizeof(float) : sizeof(uint16_t);
        const size_t pf_buf_bytes = (size_t) 2 * (size_t) n * (size_t) pf_slice_cap * E * pf_elem_bytes;
        const size_t pf_src_bytes = pf_ar_f32 ? 0 : (size_t) 4096 * E * sizeof(uint16_t);
        for (int i = 0; i < n; ++i) {
            cudaSetDevice(devs[(size_t) i]);
            if (cudaMalloc(&p2p_recv[i], sizeof(float) * 4 * (size_t) n * stride) != cudaSuccess ||
                cudaMalloc(&p2p_flag[i], sizeof(unsigned) * 4 * (size_t) n * kLine) != cudaSuccess ||
                cudaMalloc(&p2p_seq[i], sizeof(unsigned)) != cudaSuccess ||
                cudaMalloc(&pf_rs[i], pf_buf_bytes) != cudaSuccess ||
                cudaMalloc(&pf_ag[i], pf_buf_bytes) != cudaSuccess ||
                (pf_src_bytes > 0 && cudaMalloc(&pf_src[i], pf_src_bytes) != cudaSuccess) ||
                cudaMalloc(&pf_flag[i], sizeof(unsigned) * 4 * (size_t) n * kLine) != cudaSuccess ||
                cudaMalloc(&pf_seq[i], sizeof(unsigned)) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_head[i], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                destroy_p2p();
                return false;
            }
            pf_host_seq[i] = 0;
            cudaMemset(p2p_recv[i], 0, sizeof(float) * 4 * (size_t) n * stride);
            cudaMemset(p2p_flag[i], 0, sizeof(unsigned) * 4 * (size_t) n * kLine);
            cudaMemset(p2p_seq[i], 0, sizeof(unsigned));
            cudaMemset(pf_flag[i], 0, sizeof(unsigned) * 4 * (size_t) n * kLine);
            cudaMemset(pf_seq[i], 0, sizeof(unsigned));
            cudaDeviceSynchronize();
        }
        // Startup P2P integrity check: 8 consecutive all-reduces wrapping all 4 ring slots twice.
        std::vector<float*> tbuf((size_t) n, nullptr);
        std::vector<cudaStream_t> tst((size_t) n, nullptr);
        bool ok = true;
        for (int i = 0; i < n && ok; ++i) {
            cudaSetDevice(devs[(size_t) i]);
            if (cudaMalloc(&tbuf[(size_t) i], sizeof(float) * E) != cudaSuccess ||
                cudaStreamCreateWithFlags(&tst[(size_t) i], cudaStreamNonBlocking) != cudaSuccess) {
                ok = false;
            }
        }
        if (ok) {
            std::vector<float> h(E);
            double t_ar = 0.0;
            for (int it = 0; it < 8 && ok; ++it) {
                for (int i = 0; i < n; ++i) {
                    for (size_t k = 0; k < E; ++k) h[k] = (float) (i + 1) * 100.0f + (float) it * 7.0f + (float) (k & 255) * 0.25f;
                    cudaSetDevice(devs[(size_t) i]);
                    cudaMemcpy(tbuf[(size_t) i], h.data(), sizeof(float) * E, cudaMemcpyHostToDevice);
                }
                const double ta = now_s();
                for (int i = 0; i < n; ++i) {
                    cudaSetDevice(devs[(size_t) i]);
                    maya::kernels::glm_v100::TpArDesc desc = make_ar_desc(i);
                    if (!maya::kernels::glm_v100::tp_ar_f32(desc, tbuf[(size_t) i], tst[(size_t) i])) ok = false;
                }
                for (int i = 0; i < n; ++i) {
                    cudaSetDevice(devs[(size_t) i]);
                    if (cudaStreamSynchronize(tst[(size_t) i]) != cudaSuccess) ok = false;
                }
                t_ar += now_s() - ta;
                if (ok) {
                    for (int i = 0; i < n && ok; ++i) {
                        cudaSetDevice(devs[(size_t) i]);
                        cudaMemcpy(h.data(), tbuf[(size_t) i], sizeof(float) * E, cudaMemcpyDeviceToHost);
                        for (size_t k = 0; k < E; ++k) {
                            float exp_v = 0.0f;
                            for (int r = 0; r < n; ++r)
                                exp_v += (float) (r + 1) * 100.0f + (float) it * 7.0f + (float) (k & 255) * 0.25f;
                            if (h[k] != exp_v) { ok = false; break; }
                        }
                    }
                }
            }
            if (ok && t_ar > 0.5) {
                std::fprintf(stderr, "glm tp: Volta P2P self-test too slow (%.1f ms for 8 passes) - falling back\n", t_ar * 1e3);
                ok = false;
            }
        }
        for (int i = 0; i < n; ++i) {
            cudaSetDevice(devs[(size_t) i]);
            if (tbuf[(size_t) i]) cudaFree(tbuf[(size_t) i]);
            if (tst[(size_t) i]) cudaStreamDestroy(tst[(size_t) i]);
            if (ok) {
                cudaMemset(p2p_flag[i], 0, sizeof(unsigned) * 4 * (size_t) n * kLine);
                cudaMemset(p2p_seq[i], 0, sizeof(unsigned));
                cudaDeviceSynchronize();
            }
        }
        cudaSetDevice(devs[0]);
        if (!ok) {
            std::fprintf(stderr, "glm tp: Volta P2P all-reduce self-test failed - falling back to host all-reduce\n");
            destroy_p2p();
            return false;
        }
        p2p_on = true;
        shard_head = getenv("MAYA_GLM_TP_SHARD_HEAD") == nullptr || std::atoi(getenv("MAYA_GLM_TP_SHARD_HEAD")) != 0;
        std::fprintf(stderr, "glm tp: Volta P2P all-reduce verified (8/8 ring passes, %s prefill AR, %s head)\n",
                     pf_ar_f32 ? "F32" : "BF16", shard_head ? "sharded" : "rank-0");
        return true;
    }

    maya::kernels::glm_v100::TpArDesc make_ar_desc(int rank) const {
        maya::kernels::glm_v100::TpArDesc d{};
        for (int i = 0; i < n; ++i) {
            d.peer_recv[i] = p2p_recv[i];
            d.peer_flag[i] = p2p_flag[i];
        }
        d.d_seq = p2p_seq[rank];
        d.rank = rank;
        d.n = n;
        d.n_elem = (int) E;
        d.stride = (int) stride;
        return d;
    }

    maya::kernels::glm_v100::TpArRowsDesc make_pf_ar_desc(int rank) {
        maya::kernels::glm_v100::TpArRowsDesc d{};
        for (int i = 0; i < n; ++i) {
            d.peer_rs[i] = pf_rs[i];
            d.peer_ag[i] = pf_ag[i];
            d.peer_flag[i] = pf_flag[i];
            d.peer_dev[i] = devs[(size_t) i];
        }
        d.local_src = pf_src[rank];
        d.d_seq = pf_seq[rank];
        d.rank = rank;
        d.n = n;
        d.E = (int) E;
        d.slice_cap = pf_slice_cap;
        d.slot = (int) (pf_host_seq[rank]++ & 1u);
        d.use_f32 = pf_ar_f32;
        return d;
    }

    void destroy_p2p() {
        for (int i = 0; i < (int) devs.size() && i < 8; ++i) {
            cudaSetDevice(devs[(size_t) i]);
            if (p2p_recv[i]) cudaFree(p2p_recv[i]);
            if (p2p_flag[i]) cudaFree(p2p_flag[i]);
            if (p2p_seq[i]) cudaFree(p2p_seq[i]);
            if (pf_rs[i]) cudaFree(pf_rs[i]);
            if (pf_ag[i]) cudaFree(pf_ag[i]);
            if (pf_src[i]) cudaFree(pf_src[i]);
            if (pf_flag[i]) cudaFree(pf_flag[i]);
            if (pf_seq[i]) cudaFree(pf_seq[i]);
            if (ev_head[i]) cudaEventDestroy(ev_head[i]);
            p2p_recv[i] = nullptr;
            p2p_flag[i] = p2p_seq[i] = pf_flag[i] = pf_seq[i] = nullptr;
            pf_rs[i] = pf_ag[i] = pf_src[i] = nullptr;
            ev_head[i] = nullptr;
        }
        p2p_on = false;
        shard_head = false;
    }

    bool init(int n_members, size_t n_embd, std::string& err) {
        n = n_members;
        E = n_embd;
        stride = (E + 63) & ~(size_t) 63;
        const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
        if (cudaHostAlloc((void**) &part, sizeof(float) * stride * (size_t) n, fl) != cudaSuccess ||
            cudaHostAlloc((void**) &sum, sizeof(float) * stride, fl) != cudaSuccess ||
            cudaHostAlloc((void**) &flags, sizeof(unsigned) * kLine * (size_t) n, fl) != cudaSuccess ||
            cudaHostAlloc((void**) &fin, sizeof(unsigned) * kLine, fl) != cudaSuccess) {
            err = "glm tp: the host all-reduce buffers did not allocate";
            return false;
        }
        std::memset(part, 0, sizeof(float) * stride * (size_t) n);
        std::memset(sum, 0, sizeof(float) * stride);
        std::memset(flags, 0, sizeof(unsigned) * kLine * (size_t) n);
        std::memset(fin, 0, sizeof(unsigned) * kLine);
        prof = getenv("MAYA_GLM_TP_PROF") != nullptr;
        for (int i = 0; i < n; ++i)
            th.emplace_back([this, i] {
                unsigned seen = 0;
                std::unique_lock<std::mutex> lk(mu);
                for (;;) {
                    cv.wait(lk, [&] { return quit || gen != seen; });
                    if (quit) return;
                    seen = gen;
                    const std::function<void(int)> f = job;
                    lk.unlock();
                    f(i);
                    lk.lock();
                    if (--left == 0) done_cv.notify_all();
                }
            });
        return true;
    }
    void start(const std::function<void(int)>& f) {
        std::lock_guard<std::mutex> lk(mu);
        job = f;
        left = n;
        ++gen;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return left == 0; });
    }
    // the driver's side of one all-reduce: every member's part (in member order), their sum, fin = v.  false: a member
    // failed or nothing came for a minute - every member's wait is let go (its later kernels then run on garbage, the
    // group is broken and refuses further tokens)
    bool reduce(unsigned v) {
        const double t0 = prof ? now_s() : 0.0;
        const double give_up = now_s() + 60.0;
        for (int j = 0; j < n; ++j) {
            const volatile unsigned* f = flags + (size_t) j * kLine;
            for (long spin = 0; (int) (*f - v) < 0; ++spin) {
                cpu_relax();
                if ((spin & 0xfff) == 0xfff && (fails.load() > 0 || now_s() > give_up)) {
                    *(volatile unsigned*) fin = v + 0x40000000u;
                    broken = true;
                    return false;
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const double t1 = prof ? now_s() : 0.0;
        for (size_t i = 0; i < E; ++i) {
            float s = part[i];
            for (int j = 1; j < n; ++j) s += part[(size_t) j * stride + i];
            sum[i] = s;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile unsigned*) fin = v;
        if (prof) {
            const double t2 = now_s();
            t_wait += t1 - t0;
            t_sum += t2 - t1;
            ++n_ar;
        }
        return true;
    }
    void destroy() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
            cv.notify_all();
        }
        for (auto& t : th) t.join();
        th.clear();
        destroy_p2p();
        for (void* p : {(void*) part, (void*) sum, (void*) flags, (void*) fin})
            if (p != nullptr) cudaFreeHost(p);
        part = sum = nullptr;
        flags = fin = nullptr;
    }
};

bool Glm5Model::tp_p2p_on() const { return tpg_ != nullptr && tpg_->p2p_on; }

// ---------------------------------------------------------------- the cuts
Glm5Model::TpCut Glm5Model::tp_cut(const std::string& n) const {
    TpCut c;
    if (!tp_on()) return c;
    if (n == "output_norm.weight") {
        if (!tp_.head) c.mode = 3;
        return c;
    }
    if (n == "output.weight") {
        if (!tp_.head) c.mode = 3;
        else if (tp_.v1 > tp_.v0 && (tp_.v0 > 0 || tp_.v1 < g_.n_vocab)) {
            c.mode = 1;
            c.a0 = tp_.v0;
            c.a1 = tp_.v1;
        }
        return c;
    }
    if (n.rfind("blk.", 0) != 0) return c;
    const int il = std::atoi(n.c_str() + 4);
    if (il < 0 || il >= g_.n_layers || il >= (int) tp_.f0.size()) return c;
    const std::string s = n.substr(n.find('.', 4) + 1);
    const int64_t h0 = tp_.h0, h1 = tp_.h1, f0 = tp_.f0[(size_t) il], f1 = tp_.f1[(size_t) il];
    const auto rows = [&](int64_t a, int64_t b) { c.mode = 1, c.a0 = a, c.a1 = b; };
    const auto cols = [&](int64_t a, int64_t b) { c.mode = 2, c.a0 = a, c.a1 = b; };
    if (s == "ffn_gate.weight" || s == "ffn_up.weight" || s == "ffn_gate_shexp.weight" || s == "ffn_up_shexp.weight")
        rows(f0, f1);
    else if (s == "ffn_down.weight" || s == "ffn_down_shexp.weight")
        cols(f0, f1);
    else if (g_.is_recr(il)) {   // KDA: heads of kda_head_dim channels
        const int64_t D = g_.kda_head_dim;
        if (s == "attn_q.weight" || s == "attn_k.weight" || s == "attn_v.weight" || s == "ssm_f_b.weight" ||
            s == "ssm_g_b.weight" || s.rfind("ssm_conv1d_", 0) == 0)
            rows(h0 * D, h1 * D);
        else if (s == "ssm_dt.bias")
            cols(h0 * D, h1 * D);
        else if (s == "ssm_beta.weight")
            rows(h0, h1);
        else if (s == "ssm_a")
            cols(h0, h1);
        else if (s == "attn_output.weight")
            cols(h0 * D, h1 * D);
    } else {   // MLA: q_b's heads of qk_nope rows, k_b / v_b one block a head (their last dimension), out's columns
        if (s == "attn_q_b.weight")
            rows(h0 * g_.qk_nope, h1 * g_.qk_nope);
        else if (s == "attn_k_b.weight" || s == "attn_v_b.weight")
            rows(h0, h1);
        else if (s == "attn_output.weight")
            cols(h0 * g_.v_head, h1 * g_.v_head);
    }
    return c;
}

void glmfast::tp_down_extract(const uint8_t* src, uint8_t* dst, const Glm5Model::FastState::Layer& Ly, int n_embd) {
    const size_t o = Ly.f0 > 0 ? gf::row_bytes(Ly.d_type, Ly.f0) : 0;
    for (int r = 0; r < n_embd; ++r)
        std::memmove(dst + (size_t) r * Ly.d_row, src + (size_t) r * Ly.src_d_row + o, Ly.d_row);
}

void glmfast::tp_compact(uint8_t* b, const Glm5Model::FastState::Layer& Ly, int n_embd) {
    if (Ly.ff <= 0) return;
    const size_t gu_row = Ly.gu_bytes / (size_t) Ly.ff;
    std::memmove(b, b + (size_t) Ly.f0 * gu_row, Ly.gu_bytes);
    std::memmove(b + Ly.gu_bytes, b + Ly.src_gu + (size_t) Ly.f0 * gu_row, Ly.gu_bytes);
    tp_down_extract(b + 2 * Ly.src_gu, b + Ly.down_off, Ly, n_embd);
}

int glmfast::tp_gate_up_ranges(const Glm5Model::FastState::Layer& Ly, TpSliceRange out[2]) {
    if (Ly.ff <= 0) return 0;
    const uint64_t src = (uint64_t) Ly.f0 * (Ly.gu_bytes / (size_t) Ly.ff);   // rows [f0, f0 + ff), contiguous
    out[0] = TpSliceRange{src, Ly.gu_bytes, 0};
    out[1] = TpSliceRange{src, Ly.gu_bytes, Ly.gu_bytes};
    return 2;
}

int glmfast::tp_slice_mode() {
    static const int v = [] {
        const char* e = getenv("MAYA_GLM_TP_SLICE_READ");
        if (e == nullptr) return 0;
#ifdef __linux__   // the buffered down reads need posix_fadvise discipline; elsewhere 2 runs 1's shape
        return std::min(2, std::max(0, std::atoi(e)));
#else
        return std::atoi(e) != 0 ? 1 : 0;
#endif
    }();
    return v;
}

bool glmfast::tp_slice_reads() { return tp_slice_mode() != 0; }

// MAYA_GLM_TP_SLICE_READ=2's warm-up batch counters (fast_warm reads through them): one counter per file-order
// batch, bumped by every member when its reads for that batch are done; the nth bump is the member that may
// drop the batch's staged down spans from the page cache. Nobody waits on anybody - a rendezvous that blocked
// would couple the four loads and could starve the workers' pool (the shape the read-floor plan rejected).
namespace {
std::mutex g_warm_mu;
std::unique_ptr<std::atomic<int>[]> g_warm_cnt;
size_t g_warm_n = 0;
}  // namespace

void glmfast::tp_warm_batches(size_t nb) {
    std::lock_guard<std::mutex> lk(g_warm_mu);
    if (g_warm_cnt != nullptr) return;   // the first member allocates; they all counted the same jobs
    g_warm_cnt.reset(new std::atomic<int>[nb == 0 ? 1 : nb]);
    for (size_t i = 0; i < (nb == 0 ? 1 : nb); ++i) g_warm_cnt[i].store(0);
    g_warm_n = nb;
}

bool glmfast::tp_warm_batch_last(size_t bi, int n) {
    if (g_warm_cnt == nullptr || bi >= g_warm_n) return false;   // diverged lists: the load's final sweep evicts
    return g_warm_cnt[bi].fetch_add(1, std::memory_order_acq_rel) == n - 1;
}

void glmfast::tp_warm_reset() {
    std::lock_guard<std::mutex> lk(g_warm_mu);
    g_warm_cnt.reset();
    g_warm_n = 0;
}

// ---------------------------------------------------------------- the plan
// Heads: equal shares in units an output projection's quant blocks allow (the last members take the odd ones - member 0
// holds the head).  FFN width per layer: equal shares of the down projection's blocks; where they do not divide, the
// short shares go to the members holding the most bytes so far (the head counted), so the experts spread evenly.
bool Glm5Model::tp_plan(const std::string& pack_dir, int n, std::vector<TpSlice>& out, std::string& err,
                        bool shard_head, double* max_member_bytes) {
    const Glm5Geometry& g = g_;
    if (g.arch == GlmArch::GlmDsa || !g.mhc()) {
        err = "glm tp: tensor parallel covers GLM-5.3-Flash for now (not this architecture)";
        return false;
    }
    if (g.n_shared != 1) {
        err = "glm tp: one shared expert expected, the model has " + std::to_string(g.n_shared);
        return false;
    }
    if (std::ifstream(pack_dir + "/exl3.txt").good()) {
        err = "glm tp: EXL3 packs are not covered yet (GGUF packs only)";
        return false;
    }
    // every tensor's ggml type from the model's shards - the column cuts must fall on its quant blocks (the index's
    // native rows carry a fixed "8 0 32" marker, not the tensor's type: a Q6_K attn_output read as Q8_0 got cut
    // mid-block)
    std::map<std::string, int> qtype;
    {
        Glm5Geometry gtmp;
        std::vector<std::pair<std::string, int>> types;
        if (!glm_pack_geometry_full(pack_dir, gtmp, err, &types)) return false;
        for (const auto& t : types) qtype[t.first] = t.second;
    }
    const auto bw_of = [&](const std::string& name) -> int64_t {
        const auto it = qtype.find(name);
        return it == qtype.end() ? 1 : (int64_t) ggml_blck_size((ggml_type) it->second);
    };
    // the experts' types per layer (native_experts.txt)
    std::vector<int> gu_t((size_t) g.n_layers, -1), d_t((size_t) g.n_layers, -1);
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        while (std::getline(ne, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int il = -1, gu = -1, dt = -1;
            ss >> il >> gu >> dt;
            if (il >= 0 && il < g.n_layers) gu_t[(size_t) il] = gu, d_t[(size_t) il] = dt;
        }
    }
    // heads
    int64_t uh = 1;
    for (int il = 0; il < g.n_layers; ++il) {
        const int64_t hcols = g.is_recr(il) ? g.kda_head_dim : g.v_head;
        const int64_t bw = bw_of("blk." + std::to_string(il) + ".attn_output.weight");
        uh = std::lcm(uh, bw / std::gcd(bw, hcols));
    }
    if (g.n_head % uh != 0 || g.n_head / uh < n) {
        err = "glm tp: " + std::to_string(g.n_head) + " heads do not split over " + std::to_string(n) + " GPUs";
        return false;
    }
    out.assign((size_t) n, TpSlice{});
    {
        const int64_t U = g.n_head / uh, base = U / n, extra = U % n;
        int64_t at = 0;
        for (int m = 0; m < n; ++m) {
            const int64_t u = base + (m >= n - extra ? 1 : 0);
            out[(size_t) m].rank = m;
            out[(size_t) m].n = n;
            out[(size_t) m].h0 = (int) (at * uh);
            out[(size_t) m].h1 = (int) ((at + u) * uh);
            out[(size_t) m].head = shard_head || m == 0;
            out[(size_t) m].v0 = 0;
            out[(size_t) m].v1 = 0;
            out[(size_t) m].f0.assign((size_t) g.n_layers, 0);
            out[(size_t) m].f1.assign((size_t) g.n_layers, 0);
            at += u;
        }
    }
    // FFN widths, balanced by bytes
    std::vector<double> bytes((size_t) n, 0.0);
    {
        const auto it = qtype.find("output.weight");
        const double head_row_b = it == qtype.end() ? 2.0 * g.n_embd
                                                    : (double) ggml_row_size((ggml_type) it->second, g.n_embd);
        if (shard_head) {
            constexpr int64_t uv = 16;
            const int64_t vb = (g.n_vocab + uv - 1) / uv;
            const int64_t base = vb / n, extra = vb % n;
            int64_t vat = 0;
            for (int m = 0; m < n; ++m) {
                const int64_t cnt = base + (m < extra ? 1 : 0);
                const int64_t v0 = vat * uv;
                const int64_t v1 = std::min<int64_t>(g.n_vocab, (vat + cnt) * uv);
                out[(size_t) m].v0 = (int) v0;
                out[(size_t) m].v1 = (int) v1;
                bytes[(size_t) m] += head_row_b * (double) (v1 - v0);
                vat += cnt;
            }
        } else {
            bytes[0] += head_row_b * (double) g.n_vocab;
        }
    }
    for (int il = 0; il < g.n_layers; ++il) {
        const bool moe = il >= g.dense_lead;
        const std::string P = "blk." + std::to_string(il) + ".";
        const int64_t width = moe ? g.n_ff_exp : g.n_ff_dense;
        int64_t uf = moe ? bw_of(P + "ffn_down_shexp.weight") : bw_of(P + "ffn_down.weight");
        double unit_bytes = 0;   // the bytes one unit of width costs over the layer's experts (the planner's weight)
        if (moe) {
            if (d_t[(size_t) il] < 0) {
                err = "glm tp: no native experts for layer " + std::to_string(il);
                return false;
            }
            uf = std::lcm(uf, (int64_t) ggml_blck_size((ggml_type) d_t[(size_t) il]));
            unit_bytes = (double) g.n_expert *
                         ((double) 2 * uf * ggml_row_size((ggml_type) gu_t[(size_t) il], g.n_embd) +
                          (double) g.n_embd * ggml_row_size((ggml_type) d_t[(size_t) il], uf));
        } else {
            unit_bytes = 3.0 * uf * g.n_embd;
        }
        if (width % uf != 0 || width / uf < n) {
            err = "glm tp: layer " + std::to_string(il) + "'s FFN width " + std::to_string(width) +
                  " does not split over " + std::to_string(n) + " GPUs";
            return false;
        }
        const int64_t B = width / uf, base = B / n, extra = B % n;
        std::vector<int> order((size_t) n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bytes[(size_t) a] > bytes[(size_t) b]; });
        std::vector<int64_t> units((size_t) n, base);
        for (int k = n - (int) extra; k < n; ++k) units[(size_t) order[(size_t) k]] += 1;
        int64_t at = 0;
        for (int m = 0; m < n; ++m) {
            out[(size_t) m].f0[(size_t) il] = (int) (at * uf);
            out[(size_t) m].f1[(size_t) il] = (int) ((at + units[(size_t) m]) * uf);
            at += units[(size_t) m];
            bytes[(size_t) m] += unit_bytes * (double) units[(size_t) m];
        }
    }
    std::string sh;
    double max_b = 0.0;
    for (int m = 0; m < n; ++m) {
        max_b = std::max(max_b, bytes[(size_t) m]);
        char b[96];
        std::snprintf(b, sizeof b, "%s%d heads, %.1f GB of experts%s", m ? "; " : "", out[(size_t) m].h1 - out[(size_t) m].h0,
                      bytes[(size_t) m] / 1e9, m == 0 ? " + the head" : "");
        sh += b;
    }
    if (max_member_bytes != nullptr) *max_member_bytes = max_b;
    else std::fprintf(stderr, "glm tp: %d members - %s\n", n, sh.c_str());
    return true;
}

bool Glm5Model::tp_plan_fits(const std::string& pack_dir, int64_t max_ctx, const std::vector<int>& devs,
                             bool& p2p_ok, bool& fits) {
    p2p_ok = false;
    fits = false;
    const int n = (int) devs.size();
    if (n < 2 || n > 8) return false;
    // Check bidirectional P2P capability across every ordered pair.
    bool all_p2p = true;
    for (int i = 0; i < n && all_p2p; ++i) {
        for (int j = 0; j < n && all_p2p; ++j) {
            if (i == j) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, devs[(size_t) i], devs[(size_t) j]) != cudaSuccess || !can)
                all_p2p = false;
        }
    }
    (void) cudaGetLastError();
    p2p_ok = all_p2p;
    if (!p2p_ok) return false;
    std::string perr;
    Glm5Geometry gtmp;
    if (!glm_pack_geometry_full(pack_dir, gtmp, perr)) return false;
    const Glm5Geometry saved = g_;
    g_ = gtmp;
    std::vector<TpSlice> plan;
    double max_exp_b = 0.0;
    const bool plan_ok = tp_plan(pack_dir, n, plan, perr, true, &max_exp_b);
    g_ = saved;
    if (!plan_ok) return false;
    size_t min_free = ~(size_t) 0;
    int cur = 0;
    (void) cudaGetDevice(&cur);
    for (int d : devs) {
        size_t fr = 0, tot = 0;
        if (cudaSetDevice(d) != cudaSuccess || cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaSetDevice(cur);
            return false;
        }
        min_free = std::min(min_free, fr);
    }
    (void) cudaSetDevice(cur);
    // Fixed per-GPU overhead on top of experts + sharded head: sharded/replicated dense (~2.8 GB for n=3),
    // INT8 KV + KDA state (~0.38 GB @ 32K), activations + P2P buffers + CUDA context (~0.7 GB), plus 256 MB margin.
    const double fixed_b = 3.2e9 + (double) std::max<int64_t>(max_ctx, 0) * 12500.0 + 256e6;
    fits = (max_exp_b + fixed_b) <= (double) min_free;
    return fits;
}

// ---------------------------------------------------------------- the load
bool Glm5Model::load_pack_tp(const std::string& pack_dir, int64_t max_ctx, const std::vector<int>& devs,
                             std::string& err) {
    const int n = (int) devs.size();
    if (n < 2 || n > 8) {
        err = "glm tp: 2 to 8 GPUs (MAYA_GLM_TP)";
        return false;
    }
    cudaDeviceProp p0{};
    if (cudaGetDeviceProperties(&p0, devs[0]) != cudaSuccess) {
        err = "glm tp: CUDA" + std::to_string(devs[0]) + " not found";
        return false;
    }
    for (int m = 1; m < n; ++m) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, devs[(size_t) m]) != cudaSuccess || std::strcmp(p.name, p0.name) != 0 ||
            p.major != p0.major || p.minor != p0.minor) {
            err = "glm tp: the members must be GPUs of one kind (CUDA" + std::to_string(devs[0]) + " " + p0.name +
                  ", CUDA" + std::to_string(devs[(size_t) m]) + " " + (p.name[0] ? p.name : "?") + ")";
            return false;
        }
    }
    for (const char* off : {"MAYA_GLM_EXPERT_HELPER", "MAYA_GLM_DFLASH"})
        if (const char* v = getenv(off); v != nullptr && v[0] != '\0') {
            err = std::string("glm tp: ") + off + " is not covered by tensor parallel yet";
            return false;
        }
    // GLM-5.3-Flash's geometry is read by load_pack, after this point: the plan needs it first
    if (!glm_pack_geometry_full(pack_dir, g_, err)) return false;
    auto* G = new GlmTpGroup();
    if (!G->init(n, (size_t) g_.n_embd, err)) {
        G->destroy();
        delete G;
        return false;
    }
    G->init_p2p(devs);
    std::vector<TpSlice> plan;
    if (!tp_plan(pack_dir, n, plan, err, G->shard_head)) {
        G->destroy();
        delete G;
        return false;
    }
    tpg_ = G;
    const double t0 = now_s();
    std::vector<Glm5Model*> members((size_t) n, this);
    for (int m = 1; m < n; ++m) {
        tp_peers_.emplace_back(new Glm5Model());
        members[(size_t) m] = tp_peers_.back().get();
        members[(size_t) m]->profile_path_ = profile_path_;
    }
    for (int m = 0; m < n; ++m) {
        members[(size_t) m]->tp_ = plan[(size_t) m];
        members[(size_t) m]->tpg_ = G;
    }
    const bool par_load = getenv("MAYA_GLM_PARALLEL_LOAD") == nullptr || std::atoi(getenv("MAYA_GLM_PARALLEL_LOAD")) != 0;
    std::vector<std::string> lerrs((size_t) n);
    std::vector<char> lok((size_t) n, 0);
    glmfast::tp_warm_reset();   // a reload reuses the process: the batch counters start empty for this load
    if (par_load) {
        std::vector<std::thread> lth;
        for (int m = 0; m < n; ++m) {
            lth.emplace_back([&, m] {
                lok[(size_t) m] = members[(size_t) m]->load_pack(pack_dir, max_ctx, lerrs[(size_t) m], devs[(size_t) m], 0, 0);
            });
        }
        for (auto& t : lth) t.join();
    } else {
        for (int m = 0; m < n; ++m)
            lok[(size_t) m] = members[(size_t) m]->load_pack(pack_dir, max_ctx, lerrs[(size_t) m], devs[(size_t) m], 0, 0);
    }
    for (int m = 0; m < n; ++m) {
        if (!lok[(size_t) m]) {
            err = "glm tp: member " + std::to_string(m) + " (CUDA" + std::to_string(devs[(size_t) m]) + "): " + lerrs[(size_t) m];
            return false;
        }
        if (members[(size_t) m]->fast_ == nullptr) {
            err = "glm tp: the fast path is needed (unset MAYA_GLM_SLOW)";
            return false;
        }
    }
    cudaSetDevice(devs[0]);
#ifdef __linux__
    if (glmfast::tp_slice_mode() >= 2) {   // mode 2's catch-all: every member is done reading, so whatever the
        for (const Shard& s : pack_shards_)   // warm-up left cached (a straggler's batches, readahead past the
            if (s.fd >= 0) posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);   // spans) goes now; the shards' pages
    }                                                                        // never serve the decode (O_DIRECT)
#endif
    if (const int slm = glmfast::tp_slice_mode())
        std::fprintf(stderr, "glm tp: expert slice reads on (gate/up byte ranges, down %s, MAYA_GLM_TP_SLICE_READ)\n",
                     slm >= 2 ? "whole through the page cache, evicted per batch" : "whole + extract");
    std::fprintf(stderr, "glm tp: %d members loaded in %.0f s (CUDA%d", n, now_s() - t0, devs[0]);
    for (int m = 1; m < n; ++m) std::fprintf(stderr, ", CUDA%d", devs[(size_t) m]);
    std::fprintf(stderr, ") - %s, %s\n",
                 G->p2p_on ? "Volta P2P all-reduce + graphs + batched prefill" : "host all-reduce, token path for prompts",
                 G->shard_head ? "sharded head" : "rank-0 head");
    return true;
}

void Glm5Model::tp_destroy() {
    if (tpg_ == nullptr) return;
    if (tp_.rank == 0 && tp_.n > 1) {
        tpg_->destroy();
        tp_peers_.clear();
        delete tpg_;
    }
    tpg_ = nullptr;
}

// ---------------------------------------------------------------- a token
void Glm5Model::tp_all_reduce(float* buf, cudaStream_t s) {
    GlmTpGroup* G = tpg_;
    if (G->p2p_on) {
        const auto desc = G->make_ar_desc(tp_.rank);
        if (!maya::kernels::glm_v100::tp_ar_f32(desc, buf, s)) {
            std::fprintf(stderr, "glm tp: rank %d Volta P2P all-reduce launch failed\n", tp_.rank);
            G->broken = true;
        }
        return;
    }
    const unsigned v = ++tp_seq_;
    const int E = (int) G->E;
    tp_publish_kernel<<<1, 256, 0, s>>>((const float4*) buf, (float4*) (G->part + (size_t) tp_.rank * G->stride), E / 4,
                                        G->flags + (size_t) tp_.rank * kLine, v);
    tp_pull_kernel<<<4, 256, 0, s>>>(G->fin, v, buf, G->sum, E);
}

void Glm5Model::tp_all_reduce_rows(float* buf, int T, cudaStream_t s) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr || !G->p2p_on || T <= 0) return;
    const auto desc = G->make_pf_ar_desc(tp_.rank);
    (void) maya::kernels::glm_v100::tp_ar_rows(desc, buf, T, s);
}

void Glm5Model::tp_run_parallel(const std::function<void(int)>& fn) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr) return;
    G->start(fn);
    G->wait();
}

bool Glm5Model::fast_token_tp(int32_t token, std::string& err) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr || G->broken) {
        err = "glm tp: the group failed earlier - restart the engine";
        return false;
    }
    const Glm5Geometry& g = g_;
    const int64_t p = pos_++;
    std::vector<Glm5Model*> M{this};
    for (auto& m : tp_peers_) M.push_back(m.get());
    const int n = (int) M.size();
    for (Glm5Model* m : M) {
        cudaSetDevice(m->dev_);
        if (!m->fast_boundary(err)) return false;
    }
    cudaSetDevice(dev_);
    // the embedding row (host-dequantized, as one GPU does) -> every member's pinned row
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm fast: no embedding dequantizer";
        return false;
    }
    tt->to_float(pack_emb_src_ + (size_t) token * ggml_row_size((ggml_type) pack_emb_type_, g.n_embd), fast_->emb_h,
                 g.n_embd);
    if (const float* img = image_row(p)) std::memcpy(fast_->emb_h, img, (size_t) g.n_embd * sizeof(float));
    for (int m = 1; m < n; ++m) {
        std::memcpy(M[(size_t) m]->fast_->emb_h, fast_->emb_h, (size_t) g.n_embd * sizeof(float));
        M[(size_t) m]->pos_ = p;
    }
    const double t0 = G->prof ? now_s() : 0.0;
    std::vector<std::string> errs((size_t) n);
    G->fails.store(0);
    const bool sh_head = G->p2p_on && G->shard_head;
    G->start([&](int i) {
        Glm5Model* m = M[(size_t) i];
        FastState* F = m->fast_;
        cudaSetDevice(m->dev_);
        cudaMemcpyAsync(F->emb, F->emb_h, (size_t) g.n_embd * sizeof(float), cudaMemcpyHostToDevice, F->cs);
        glmres::res_embed(m->g_, F->emb, m->state_, F->cs);
        bool ok = m->fast_layers(p, false, errs[(size_t) i]);
        if (ok && m->tp_.head) {
            glmres::res_head(m->g_, m->state_, m->w_.at("output_norm.weight"), F->head_x, F->head_xq, F->cs);
            const WSlot& ow = m->ws_map_.at("output.weight");
            const int n_out = sh_head ? (m->tp_.v1 - m->tp_.v0) : g.n_vocab;
            gf::MvJob o = {ow.q, F->head_xq, F->head_x, m->sc_ + m->sc_logits, nullptr, 1.0f, ow.type, g.n_embd,
                           n_out};
            if (ow.type == 0) o.w = ow.f32;
            if (!gf::mv(&o, 1, F->cs)) {
                errs[(size_t) i] = "glm fast: output head (type " + std::to_string(ow.type) + ")";
                ok = false;
            } else if (sh_head) {
                if (i > 0) {
                    cudaMemcpyPeerAsync(M[0]->sc_ + M[0]->sc_logits + m->tp_.v0, M[0]->dev_, m->sc_ + m->sc_logits,
                                        m->dev_, (size_t) n_out * sizeof(float), F->cs);
                    cudaEventRecord(G->ev_head[i], F->cs);
                }
            } else {
                gf::argmax(m->sc_ + m->sc_logits, g.n_vocab, F->tok, F->cs);
                cudaMemcpyAsync(F->tok_h, F->tok, sizeof(int), cudaMemcpyDeviceToHost, F->cs);
                cudaEventRecord(F->ev_done, F->cs);
            }
        }
        if (!ok) G->fails.fetch_add(1);
    });
    // the all-reduces: host loop only when P2P AR is off (with Volta P2P AR, GPUs sync directly with 0 host spin)
    bool ok = true;
    const int n_ar = 2 * (l1_ - l0_);
    if (!G->p2p_on) {
        for (int k = 0; k < n_ar && ok; ++k) ok = G->reduce(++G->seq);
    }
    G->wait();
    for (int i = 0; i < n; ++i)
        if (!errs[(size_t) i].empty()) {
            err = "glm tp: member " + std::to_string(i) + ": " + errs[(size_t) i];
            G->broken = true;
            return false;
        }
    if (!ok) {
        err = "glm tp: a member's part did not come within a minute";
        return false;
    }
    FastState* FT = fast_;
    cudaSetDevice(dev_);
    if (sh_head) {
        for (int m = 1; m < n; ++m) cudaStreamWaitEvent(FT->cs, G->ev_head[m], 0);
        gf::argmax(sc_ + sc_logits, g.n_vocab, FT->tok, FT->cs);
        cudaMemcpyAsync(FT->tok_h, FT->tok, sizeof(int), cudaMemcpyDeviceToHost, FT->cs);
        cudaEventRecord(FT->ev_done, FT->cs);
    }
    cudaError_t done;
    while ((done = cudaEventQuery(FT->ev_done)) == cudaErrorNotReady) std::this_thread::yield();
    if (!glmfast::cuda_ok(done, "glm tp token completion", err)) return false;
    for (Glm5Model* m : M) {
        cudaSetDevice(m->dev_);
        if (!m->fast_->route_ok(err)) return false;
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("glm tp: CUDA") + std::to_string(m->dev_) + ": " + cudaGetErrorString(e);
            return false;
        }
    }
    cudaSetDevice(dev_);
    if (gf::launch_errors() > 0) {
        err = "glm fast: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    for (int m = 1; m < n; ++m) M[(size_t) m]->pos_ = pos_;
    last_tok_ = FT->tok_h[0];
    for (Glm5Model* m : M)
        if (m->fast_ && m->fast_->prof_on) {
            cudaSetDevice(m->dev_);
            m->fast_->collect();
        }
    cudaSetDevice(dev_);
    if (G->prof) {
        G->t_tok += now_s() - t0;
        if (++G->n_tok % 64 == 0) {
            std::fprintf(stderr, "glm tp: %llu tokens - %.2f ms a token, %.1f us waited a sync, %.1f us a sum "
                                 "(%d syncs a token)\n", (unsigned long long) G->n_tok, G->t_tok / 64 * 1e3,
                         G->t_wait / std::max<uint64_t>(1, G->n_ar) * 1e6, G->t_sum / std::max<uint64_t>(1, G->n_ar) * 1e6,
                         n_ar);
            G->t_tok = G->t_wait = G->t_sum = 0;
            G->n_ar = 0;
        }
    }
    return true;
}

}  // namespace maya::core
