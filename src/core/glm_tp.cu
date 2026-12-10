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
#include "maya/core/glm_phase_time.hpp"   // A121: per-member load marks
#include "maya/platform/env_switch.hpp"   // A285: MAYA_GLM_TP_MTP
#include "glm_residual.hpp"
#include "maya/core/glm_model.hpp"
#include "maya/kernels/glm_fast.hpp"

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
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <vector>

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

// A340: the output head's vocabulary rows over the members.  Every member computes a block of whole quant rows and
// its rows' argmax pair; the driver joins the pairs.  MAYA_GLM_TP_HEAD=0 is the A/B arm (the whole head on member 0).
inline bool tp_head_split_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_TP_HEAD");
        return v == nullptr || v[0] == '\0' || atoi(v) != 0;
    }();
    return on;
}

// the pick over the members' (index, value bits) pairs: the highest value wins, a tie the lower index - the rule of
// argmax_kernel and argmax_join_kernel; a member's index is its own block's, so its first vocabulary row is added
inline int tp_head_pick(const int* const* pair, const int* slice0, int n) {
    int rank = -1, idx = 0x7fffffff;
    float best = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (pair[i] == nullptr || pair[i][0] == 0x7fffffff) continue;   // (that member found no finite value)
        float v;
        std::memcpy(&v, &pair[i][1], sizeof v);
        if (rank < 0 || v > best) {
            best = v;
            rank = i;
            idx = slice0[i] + pair[i][0];
        }
    }
    return idx;
}

// A372: the logit dump at the SPLIT head's pick site.  Each member holds its own block [hv0, hv1) of the vocabulary
// rows, so the rows cannot go into ONE file in call order (three members write at once, each a different block).  So
// one slice file per member, <path>.r<rank>: a record per token, int32 off, int32 nv, then nv float32 (off = the
// block's first vocabulary row).  logit_merge.py joins the slices into the whole-row file the unsplit path writes
// (int32 n_vocab, int32 0, then T rows of n_vocab float32), which harness/glm/oracle.sh and a345_cmp.py already read.
// A test's: the read back is slow, and nothing happens unless MAYA_GLM_DUMP_LOGITS is set.
inline const char* logit_dump_path() {
    static const char* const p = std::getenv("MAYA_GLM_DUMP_LOGITS");
    return p != nullptr && p[0] != '\0' ? p : nullptr;
}

inline void dump_logits_slice(int rank, int32_t off, const float* d, int T, int nv, cudaStream_t s) {
    const char* base = logit_dump_path();
    if (base == nullptr || rank < 0 || rank >= 8 || T < 1 || nv < 1 || d == nullptr) return;
    static std::mutex mu;
    static std::FILE* f[8] = {nullptr};
    {
        std::lock_guard<std::mutex> lk(mu);
        if (f[rank] == nullptr) {
            const std::string n = std::string(base) + ".r" + std::to_string(rank);
            f[rank] = std::fopen(n.c_str(), "wb");
            if (f[rank] == nullptr) {
                std::fprintf(stderr, "glm tp: MAYA_GLM_DUMP_LOGITS: cannot write %s\n", n.c_str());
                return;
            }
        }
    }
    std::vector<float> rows((size_t) T * (size_t) nv);
    if (cudaStreamSynchronize(s) != cudaSuccess ||
        cudaMemcpy(rows.data(), d, rows.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "glm tp: MAYA_GLM_DUMP_LOGITS: a slice row could not be read back\n");
        return;
    }
    const int32_t hdr[2] = {(int32_t) off, (int32_t) nv};
    std::lock_guard<std::mutex> lk(mu);
    for (int t = 0; t < T; ++t) {
        std::fwrite(hdr, sizeof hdr, 1, f[rank]);
        std::fwrite(rows.data() + (size_t) t * nv, sizeof(float), (size_t) nv, f[rank]);
    }
    std::fflush(f[rank]);
}

// A333: the flag lines a member's publish may use (one a block of the fused round kernel, block 0 for the pair)
constexpr int kTpBlocks = 4;
// A333: the round kernel's switch - MAYA_GLM_TP_FUSED=0 restores the publish/pull pair (the A/B arm)
inline bool tp_fused_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_TP_FUSED");
        return v == nullptr || v[0] == '\0' || atoi(v) != 0;
    }();
    return on;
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
// A333: the same collective in ONE dispatch - every block publishes its own slice of the part and sets its own
// flag line, then waits for the driver's fin and pulls its own slice of the sum.  The pair of kernels costs a
// kernel exit plus a dispatch a collective (~12 us of the 14.65 us a collective measured on the empty box);
// the fences, the copy and the flag write are 3.1 us, the driver's sum 3.35 us.  Same values, same order:
// the part's bytes are the same and the sum still runs on the driver, so the result is bit-identical.
__global__ void tp_round_kernel(const float4* __restrict__ src, float4* dstp, int n4, unsigned* flag,
                                const unsigned* fin, unsigned v, float* __restrict__ dst, const float* srcs, int n) {
    const int nb = gridDim.x, b = blockIdx.x;
    for (int i = b * blockDim.x + threadIdx.x; i < n4; i += blockDim.x * nb) dstp[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile unsigned*) (flag + (size_t) b * kLine) = v;
        __threadfence_system();
        const long long t0 = clock64();
        while ((int) (*(const volatile unsigned*) fin - v) < 0)
            if (clock64() - t0 > (1ll << 37)) break;
    }
    __syncthreads();
    const volatile float* s = srcs;
    for (int i = b * blockDim.x + threadIdx.x; i < n; i += blockDim.x * nb) dst[i] = s[i];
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
    double t_tok = 0, t_wait = 0, t_sum = 0, t_last = 0, t_head = 0;   // A340: t_head = the driver's wait for the head
    uint64_t n_tok = 0, n_ar = 0;

    bool init(int n_members, size_t n_embd, std::string& err) {
        n = n_members;
        E = n_embd;
        // A285: the window's collectives carry T * n_embd floats (T rows), so every slot holds a window's worth
        const size_t widest = n_embd * (size_t) Glm5Model::kWinMax;
        stride = (widest + 63) & ~(size_t) 63;
        const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
        if (cudaHostAlloc((void**) &part, sizeof(float) * stride * (size_t) n, fl) != cudaSuccess ||
            cudaHostAlloc((void**) &sum, sizeof(float) * stride, fl) != cudaSuccess ||
            cudaHostAlloc((void**) &flags, sizeof(unsigned) * kLine * kTpBlocks * (size_t) n, fl) != cudaSuccess ||
            cudaHostAlloc((void**) &fin, sizeof(unsigned) * kLine, fl) != cudaSuccess) {
            err = "glm tp: the host all-reduce buffers did not allocate";
            return false;
        }
        std::memset(part, 0, sizeof(float) * stride * (size_t) n);
        std::memset(sum, 0, sizeof(float) * stride);
        std::memset(flags, 0, sizeof(unsigned) * kLine * kTpBlocks * (size_t) n);
        std::memset(fin, 0, sizeof(unsigned) * kLine);
        prof = getenv("MAYA_GLM_TP_PROF") != nullptr;
        // A333: one line that names the running collective path (the arm is verified on this line, rule 0e)
        std::fprintf(stderr, "glm tp: collective path %s (%d flag lines a member)\n",
                     tp_fused_on() ? "fused round kernel, 4 blocks" : "publish/pull pair",
                     tp_fused_on() ? kTpBlocks : 1);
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
    bool reduce(unsigned v, int n_fl = 0) {   // n_fl: floats to sum (0: the token path's n_embd)
        if (n_fl <= 0) n_fl = (int) E;
        const double t0 = prof ? now_s() : 0.0;
        const double give_up = now_s() + 60.0;
        const int nb = tp_fused_on() ? kTpBlocks : 1;
        for (int j = 0; j < n; ++j) {
            for (int b = 0; b < nb; ++b) {
                const volatile unsigned* f = flags + ((size_t) j * kTpBlocks + b) * kLine;
                for (long spin = 0; (int) (*f - v) < 0; ++spin) {
                    cpu_relax();
                    if ((spin & 0xfff) == 0xfff && (fails.load() > 0 || now_s() > give_up)) {
                        *(volatile unsigned*) fin = v + 0x40000000u;
                        broken = true;
                        return false;
                    }
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const double t1 = prof ? now_s() : 0.0;
        // A276: the same sum four elements at a time.  The per-element order (part0 + part1 + ...) is
        // untouched, so the result is bit-identical; only the loop is four times shorter, which is
        // where the 8.1 us a collective (A268) go.  part and sum are page-aligned host allocations
        // (cudaHostAlloc, :108-114) and `stride` is a multiple of 64 floats (:98), so the float4
        // loads are aligned; a scalar tail covers n_fl % 4 != 0.
        int i = 0;
        for (; i + 4 <= n_fl; i += 4) {
            float4 s = *reinterpret_cast<const float4*>(part + i);
            for (int j = 1; j < n; ++j) {
                const float4 o = *reinterpret_cast<const float4*>(part + (size_t) j * stride + i);
                s.x += o.x;
                s.y += o.y;
                s.z += o.z;
                s.w += o.w;
            }
            *reinterpret_cast<float4*>(sum + i) = s;
        }
        for (; i < n_fl; ++i) {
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
        for (void* p : {(void*) part, (void*) sum, (void*) flags, (void*) fin})
            if (p != nullptr) cudaFreeHost(p);
        part = sum = nullptr;
        flags = fin = nullptr;
    }
};

// ---------------------------------------------------------------- the cuts
Glm5Model::TpCut Glm5Model::tp_cut(const std::string& n) const {
    TpCut c;
    if (!tp_on()) return c;
    if (n == "output.weight") {
        // A340: the head's rows (the vocabulary) over the members.  Member 0 keeps the WHOLE tensor - the drafter and
        // the NextN draft read it whole (glm_dflash.cu:1741, glm_mtp.cu:226) - and computes its own first block, so
        // its cut stays the whole tensor and its n_out is [hv0, hv1) = [0, hv1).
        if (tp_.head) return c;
        if (!tp_head_split_on() || tp_.hv1 <= tp_.hv0) {
            c.mode = 3;
            return c;
        }
        c.mode = 1;
        c.a0 = tp_.hv0;
        c.a1 = tp_.hv1;
        return c;
    }
    if (n == "output_norm.weight") {
        // A340: every member's head_prep reads the norm (16 KiB a member); with the split off: member 0's, as before
        if (!tp_head_split_on() && !tp_.head) c.mode = 3;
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

// A340: does this member run its own block of the head?  (tp_plan's vocabulary split, the switch, and its slot - a
// member without the tensor runs nothing and the join skips its pair)
bool Glm5Model::tp_head_split() const {
    return tp_on() && tp_head_split_on() && tp_.hv1 > tp_.hv0 && ws_map_.find("output.weight") != ws_map_.end();
}

// A340: the head split's pair buffer (argmax_pair's index + value bits), device and pinned host copy, grown on use
bool Glm5Model::tp_head_pair(int n_ints, std::string& err) {
    if (hp_pair_d_ != nullptr && hp_pair_h_ != nullptr && hp_pair_n_ >= n_ints) return true;
    if (hp_pair_d_ != nullptr) cudaFree(hp_pair_d_);
    if (hp_pair_h_ != nullptr) cudaFreeHost(hp_pair_h_);
    hp_pair_d_ = nullptr;
    hp_pair_h_ = nullptr;
    if (cudaMalloc((void**) &hp_pair_d_, (size_t) n_ints * sizeof(int)) != cudaSuccess ||
        cudaHostAlloc((void**) &hp_pair_h_, (size_t) n_ints * sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
        if (hp_pair_d_ != nullptr) cudaFree(hp_pair_d_);
        hp_pair_d_ = nullptr;
        hp_pair_h_ = nullptr;
        err = "glm tp: the head split's pair buffer";
        return false;
    }
    hp_pair_n_ = n_ints;
    return true;
}

void glmfast::tp_compact(uint8_t* b, const Glm5Model::FastState::Layer& Ly, int n_embd) {
    if (Ly.ff <= 0) return;
    const size_t gu_row = Ly.gu_bytes / (size_t) Ly.ff;
    std::memmove(b, b + (size_t) Ly.f0 * gu_row, Ly.gu_bytes);
    std::memmove(b + Ly.gu_bytes, b + Ly.src_gu + (size_t) Ly.f0 * gu_row, Ly.gu_bytes);
    const size_t o = Ly.f0 > 0 ? gf::row_bytes(Ly.d_type, Ly.f0) : 0;
    for (int r = 0; r < n_embd; ++r)
        std::memmove(b + Ly.down_off + (size_t) r * Ly.d_row, b + 2 * Ly.src_gu + (size_t) r * Ly.src_d_row + o, Ly.d_row);
}

// ---------------------------------------------------------------- the plan
// Heads: equal shares in units an output projection's quant blocks allow (the last members take the odd ones - member 0
// holds the head).  FFN width per layer: equal shares of the down projection's blocks; where they do not divide, the
// short shares go to the members holding the most bytes so far (the head counted), so the experts spread evenly.
bool Glm5Model::tp_plan(const std::string& pack_dir, int n, std::vector<TpSlice>& out, std::string& err) {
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
            out[(size_t) m].head = m == 0;
            out[(size_t) m].f0.assign((size_t) g.n_layers, 0);
            out[(size_t) m].f1.assign((size_t) g.n_layers, 0);
            at += u;
        }
    }
    // A340: the head's vocabulary rows over the members, in whole quant rows (the last members take the odd blocks,
    // as the heads above).  Member 0 computes its first block out of the whole tensor it keeps; the others load only
    // their block.  The byte balance below is left exactly as it was (member 0 still charged the whole head): the
    // FFN split must not move with this change, or the arm would differ in two places at once.
    {
        const int64_t bwh = std::max<int64_t>(1, bw_of("output.weight"));
        if (g.n_vocab % bwh != 0 || g.n_vocab / bwh < n) {
            err = "glm tp: " + std::to_string((long long) g.n_vocab) + " vocabulary rows do not split over " +
                  std::to_string(n) + " GPUs in blocks of " + std::to_string((long long) bwh);
            return false;
        }
        const int64_t nb = g.n_vocab / bwh, base = nb / n, extra = nb % n;
        int64_t at = 0;
        for (int m = 0; m < n; ++m) {
            const int64_t u = base + (m >= n - extra ? 1 : 0);
            out[(size_t) m].hv0 = (int) (at * bwh);
            out[(size_t) m].hv1 = (int) ((at + u) * bwh);
            at += u;
        }
    }
    // FFN widths, balanced by bytes
    std::vector<double> bytes((size_t) n, 0.0);
    {
        const auto it = qtype.find("output.weight");
        bytes[0] += it == qtype.end() ? 2.0 * g.n_vocab * g.n_embd
                                      : (double) ggml_row_size((ggml_type) it->second, g.n_embd) * g.n_vocab;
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
    for (int m = 0; m < n; ++m) {
        char b[96];
        std::snprintf(b, sizeof b, "%s%d heads, %.1f GB of experts%s", m ? "; " : "", out[(size_t) m].h1 - out[(size_t) m].h0,
                      bytes[(size_t) m] / 1e9, m == 0 ? " + the head" : "");
        sh += b;
    }
    std::fprintf(stderr, "glm tp: %d members - %s\n", n, sh.c_str());
    return true;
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
    // A293: DFlash2 drafts under tensor parallel too.  The drafter is a model of its own on the head's device
    // (member 0), its drafts are verified by the T-row window (window_tp, glm_tp.cu, A285) with one head and one
    // decision on member 0.  Only the expert helper still has no TP path.
    for (const char* off : {"MAYA_GLM_EXPERT_HELPER"})
        if (const char* v = getenv(off); v != nullptr && v[0] != '\0') {
            err = std::string("glm tp: ") + off + " is not covered by tensor parallel yet";
            return false;
        }
    // GLM-5.3-Flash's geometry is read by load_pack, after this point: the plan needs it first
    if (!glm_pack_geometry_full(pack_dir, g_, err)) return false;
    std::vector<TpSlice> plan;
    if (!tp_plan(pack_dir, n, plan, err)) return false;
    auto* G = new GlmTpGroup();
    if (!G->init(n, (size_t) g_.n_embd, err)) {
        G->destroy();
        delete G;
        return false;
    }
    tpg_ = G;
    const double t0 = now_s();
    // A121: MAYA_GLM_TP_PARALLEL (unset/1) loads the members at once, on the path the layer split takes
    // (load_pack_split): one thread a member. SplitLoad keeps the two steps that may not run at once in
    // member order - the process-global RAM-tier budget (fast_setup's static total/remaining,
    // glm_fast_path.cu:1963) is planned in member order and pinned in member order. =0: the old
    // one-after-another loop (the A/B arm). Members and slices are the same either way.
    const char* tpp = getenv("MAYA_GLM_TP_PARALLEL");
    const bool tp_parallel = tpp == nullptr || std::atoi(tpp) != 0;
    std::vector<Glm5Model*> parts((size_t) n, this);
    for (int m = 1; m < n; ++m) {
        tp_peers_.emplace_back(new Glm5Model());
        tp_peers_.back()->profile_path_ = profile_path_;
        parts[(size_t) m] = tp_peers_.back().get();
    }
    for (int m = 0; m < n; ++m) {
        parts[(size_t) m]->tp_ = plan[(size_t) m];
        parts[(size_t) m]->tpg_ = G;
        // A293: the drafter's path reaches every member - it sets dflash_on_, and that is what reserves the verify
        // window's buffers on each member before its expert pool is sized (fast_setup).  Loaded it is on member 0
        // only (glm_model.cu's dflash_load gate: tp_.head).
        parts[(size_t) m]->dflash_path_ = dflash_path_;
    }
    std::vector<std::string> errs((size_t) n);
    std::vector<char> ok((size_t) n, 0);
    if (tp_parallel) {
        SplitLoad sl(n);
        std::vector<std::thread> th;
        for (int m = 0; m < n; ++m) {
            Glm5Model* M = parts[(size_t) m];
            M->n_parts_ = n;
            M->part_ = m;
            M->split_load_ = &sl;
            M->defer_lane_ = true;
            th.emplace_back([&, m, M] {
                MAYA_PHASE("tp: member load start", devs[(size_t) m]);
                ok[(size_t) m] = M->load_pack(pack_dir, max_ctx, errs[(size_t) m], devs[(size_t) m], 0, 0);
                MAYA_PHASE("tp: member load done", devs[(size_t) m]);
                sl.pass(m);        // (a member that stopped early lets the others on, as in load_pack_split)
                sl.pass_pin(m);
                sl.pass_warm(m);
            });
        }
        for (auto& t : th) t.join();
        for (int m = 0; m < n; ++m) {
            parts[(size_t) m]->split_load_ = nullptr;
            parts[(size_t) m]->defer_lane_ = false;
        }
    } else {
        for (int m = 0; m < n; ++m) {
            MAYA_PHASE("tp: member load start", devs[(size_t) m]);
            ok[(size_t) m] = parts[(size_t) m]->load_pack(pack_dir, max_ctx, errs[(size_t) m], devs[(size_t) m], 0, 0);
            MAYA_PHASE("tp: member load done", devs[(size_t) m]);
        }
    }
    for (int m = 0; m < n; ++m) {
        if (!ok[(size_t) m]) {
            err = "glm tp: member " + std::to_string(m) + " (CUDA" + std::to_string(devs[(size_t) m]) + "): " +
                  errs[(size_t) m];
            return false;
        }
        if (parts[(size_t) m]->fast_ == nullptr) {
            err = "glm tp: the fast path is needed (unset MAYA_GLM_SLOW)";
            return false;
        }
    }
    MAYA_PHASE("tp: all members loaded", devs[0]);
    if (tp_parallel)   // the members' CPU lanes start once the load is done (as load_pack_split's finish)
        for (int m = 0; m < n; ++m)
            if (!parts[(size_t) m]->fast_setup_finish(err)) return false;

    std::fprintf(stderr, "glm tp: %d members loaded in %.0f s (CUDA%d", n, now_s() - t0, devs[0]);
    for (int m = 1; m < n; ++m) std::fprintf(stderr, ", CUDA%d", devs[(size_t) m]);
    std::fprintf(stderr, ") - host all-reduce, the token path for prompts, no drafting yet\n");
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
void Glm5Model::tp_all_reduce(float* buf, cudaStream_t s) { tp_all_reduce_n(buf, (int) (tpg_ != nullptr ? tpg_->E : 0), s); }

// A285: the same collective over `n` floats - the verify window's T rows of one layer half.  Same two kernels, same
// flag words, same member order in the driver's sum: the members' copies stay bit-identical, as the token path's.
void Glm5Model::tp_all_reduce_n(float* buf, int n_fl, cudaStream_t s) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr || n_fl <= 0) return;
    const unsigned v = ++tp_seq_;
    unsigned* const fl = G->flags + (size_t) tp_.rank * kTpBlocks * kLine;
    if (tp_fused_on()) {   // A333: one dispatch a collective (publish a block, wait, pull a block)
        tp_round_kernel<<<kTpBlocks, 256, 0, s>>>((const float4*) buf, (float4*) (G->part + (size_t) tp_.rank * G->stride),
                                                  n_fl / 4, fl, G->fin, v, buf, G->sum, n_fl);
    } else {
        tp_publish_kernel<<<1, 256, 0, s>>>((const float4*) buf, (float4*) (G->part + (size_t) tp_.rank * G->stride),
                                            n_fl / 4, fl, v);
        tp_pull_kernel<<<4, 256, 0, s>>>(G->fin, v, buf, G->sum, n_fl);
    }
}

bool Glm5Model::tp_mtp_switch() { return maya::platform::env_switch("MAYA_GLM_TP_MTP"); }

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
    G->start([&](int i) {
        Glm5Model* m = M[(size_t) i];
        FastState* F = m->fast_;
        cudaSetDevice(m->dev_);
        cudaMemcpyAsync(F->emb, F->emb_h, (size_t) g.n_embd * sizeof(float), cudaMemcpyHostToDevice, F->cs);
        glmres::res_embed(m->g_, F->emb, m->state_, F->cs);
        // A285: the one-GPU MTP decode's NextN cache entry p - 1 (the head member's only, queued before this token's
        // layers there: the fill reads head_x, which res_head overwrites below).  A no-op unless the previous token
        // left its hidden state in head_x (mtp_hx_pos_ == p - 1).
        if (m->mtp_dec_ && !m->mtp_fill_prev(token, p, errs[(size_t) i])) {
            G->fails.fetch_add(1);
            return;
        }
        bool ok = m->fast_layers(p, false, errs[(size_t) i]);
        // A340: the head's block on EVERY member (its own vocabulary rows of output.weight); the pick is joined on the
        // driver below.  Before, the whole 520 MB ran on member 0 while the other two stood.  Member 0 also runs the
        // first block out of the whole tensor it keeps for the drafter, and keeps the NextN hidden state.
        const bool hs = ok && m->tp_head_split();
        if (ok && (hs || m->tp_.head)) {
            glmres::res_head(m->g_, m->state_, m->w_.at("output_norm.weight"), F->head_x, F->head_xq, F->cs);
            const int nv = hs ? m->tp_.hv1 - m->tp_.hv0 : (int) g.n_vocab;
            const WSlot& ow = m->ws_map_.at("output.weight");
            gf::MvJob o = {ow.q, F->head_xq, F->head_x, m->sc_ + m->sc_logits, nullptr, 1.0f, ow.type, g.n_embd, nv};
            if (ow.type == 0) o.w = ow.f32;
            if (!gf::mv(&o, 1, F->cs)) {
                errs[(size_t) i] = "glm fast: output head (type " + std::to_string(ow.type) + ")";
                ok = false;
            } else if (hs) {
                // A372: this member's block of the row, as its own slice file (<path>.r<rank>); the pick over the
                // members is the join, logit_merge.py rebuilds the whole row from the slices
                dump_logits_slice(m->tp_.rank, m->tp_.hv0, m->sc_ + m->sc_logits, 1, nv, F->cs);
                if (!m->tp_head_pair(2, errs[(size_t) i])) {
                    ok = false;
                } else {
                    gf::argmax_pair(m->sc_ + m->sc_logits, nv, m->hp_pair_d_, F->cs);
                    cudaMemcpyAsync(m->hp_pair_h_, m->hp_pair_d_, 2 * sizeof(int), cudaMemcpyDeviceToHost, F->cs);
                    cudaEventRecord(F->ev_done, F->cs);
                }
            } else {
                // A345/A372: the unsplit head's whole row, as pick_tokens dumps it - the control arm of the slice merge
                dump_logits(m->sc_ + m->sc_logits, 1, F->cs);
                gf::argmax(m->sc_ + m->sc_logits, g.n_vocab, F->tok, F->cs);
                cudaMemcpyAsync(F->tok_h, F->tok, sizeof(int), cudaMemcpyDeviceToHost, F->cs);
                cudaEventRecord(F->ev_done, F->cs);
            }
            if (ok && m->tp_.head) m->mtp_hx_pos_ = p;   // A285: head_x holds this token's trunk hidden state
        }
        if (!ok) G->fails.fetch_add(1);
    });
    // the all-reduces, in the order every member makes them: the mixer's and the FFN's of each layer
    bool ok = true;
    const int n_ar = 2 * (l1_ - l0_);
    for (int k = 0; k < n_ar && ok; ++k) ok = G->reduce(++G->seq);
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
    // A340: every member's head block done (each recorded its pair on its own stream), then the pick over the members
    const double th0 = G->prof ? now_s() : 0.0;
    for (int i = 0; i < n; ++i) {
        cudaSetDevice(M[(size_t) i]->dev_);
        cudaError_t d;
        while ((d = cudaEventQuery(M[(size_t) i]->fast_->ev_done)) == cudaErrorNotReady) std::this_thread::yield();
        if (!glmfast::cuda_ok(d, "glm tp token completion", err)) return false;
    }
    cudaSetDevice(dev_);
    for (Glm5Model* m : M) {
        cudaSetDevice(m->dev_);
        if (!m->fast_->route_ok(err)) return false;
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("glm tp: CUDA") + std::to_string(m->dev_) + ": " + cudaGetErrorString(e);
            return false;
        }
    }
    bool join = tp_head_split_on();   // A340: the pick over the members' pairs (switch off: member 0's argmax, already out)
    for (int i = 0; i < n && i < 8; ++i) join = join && M[(size_t) i]->hp_pair_h_ != nullptr;
    if (join) {
        const int* pr[8];
        int sl0[8];
        for (int i = 0; i < n && i < 8; ++i) {
            pr[i] = M[(size_t) i]->hp_pair_h_;
            sl0[i] = M[(size_t) i]->tp_.hv0;
        }
        const int tok = tp_head_pick(pr, sl0, n < 8 ? n : 8);
        FT->tok_h[0] = tok;
        cudaMemcpy(FT->tok, &tok, sizeof(int), cudaMemcpyHostToDevice);   // (one int, synchronous: the stack's lifetime)
    }
    if (G->prof) G->t_head += now_s() - th0;
    cudaSetDevice(dev_);
    if (gf::launch_errors() > 0) {
        err = "glm fast: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    // A338: MAYA_GLM_PROF per token, per member.  fast_layers marks each member's own stream; without
    // this call pn never resets and ptokens stays 0 under TP3 - the whole "glm fast prof" block is missing
    // (72 TP3 runs in maya-current.log, not one block).  The stream sync closes the last event first.
    for (Glm5Model* m : M) {
        FastState* Fm = m->fast_;
        if (!Fm->prof_on) continue;
        cudaSetDevice(m->dev_);
        cudaStreamSynchronize(Fm->cs);
        Fm->collect();
    }
    cudaSetDevice(dev_);
    for (int m = 1; m < n; ++m) M[(size_t) m]->pos_ = pos_;
    last_tok_ = FT->tok_h[0];
    if (G->prof) {
        G->t_tok += now_s() - t0;
        if (++G->n_tok % 64 == 0) {
            std::fprintf(stderr, "glm tp: %llu tokens - %.2f ms a token, %.1f us waited a sync, %.1f us a sum, "
                                 "%.1f us head (%d syncs a token)\n", (unsigned long long) G->n_tok, G->t_tok / 64 * 1e3,
                         G->t_wait / std::max<uint64_t>(1, G->n_ar) * 1e6, G->t_sum / std::max<uint64_t>(1, G->n_ar) * 1e6,
                         G->t_head / 64 * 1e6, n_ar);
            G->t_tok = G->t_wait = G->t_sum = G->t_head = 0;
            G->n_ar = 0;
        }
    }
    return true;
}

// ---------------------------------------------------------------- the verify window over the group (A285)
// The one-GPU window (glm_window.cu, window()) runs the parts of a split one after another.  A tensor-parallel group
// is not a split: every member holds EVERY layer with a slice of it (heads, FFN width), so all members run the same T
// rows at once and the two halves of each layer are summed over the group - the mixer part before the FFN half reads
// it, the FFN part before the next layer does.  That is the same order the token path makes its collectives in
// (fast_layers, 2 a layer), so the driver counts 2 * (l1_ - l0_) of them, with T * n_embd floats each.
// Numerically the members' rows stay identical bit for bit (the driver sums the parts in member order, as for a
// token), so the head and the picks on member 0 see exactly what the token path would compute for each row.
bool Glm5Model::window_tp(const int32_t* tokens, int T, int32_t* out, std::string& err,
                          const maya::kernels::SamplerParams* sp) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr || G->broken) {
        err = "glm tp: the group failed earlier - restart the engine";
        return false;
    }
    FastState* F = fast_;
    if (F == nullptr || T < 1 || T > kWinMax) {
        err = "glm window: needs the fast path and 1.." + std::to_string(kWinMax) + " tokens";
        return false;
    }
    const Glm5Geometry& g = g_;
    const int E = (int) g.n_embd;
    const size_t hcE = (size_t) g.hc * (size_t) E;
    const int64_t p0 = pos_;
    if (p0 + T > max_ctx_) {
        err = "glm window: past the context";
        return false;
    }
    std::vector<Glm5Model*> M{this};
    for (auto& m : tp_peers_) M.push_back(m.get());
    const int n = (int) M.size();
    // every member: the window's buffers, the boundary, the recurrent states saved (window_commit restores them)
    for (Glm5Model* m : M) {
        cudaSetDevice(m->dev_);
        cudaStreamSynchronize(m->fast_->cs);
        if (!m->win_alloc(kWinMax, err)) return false;
        if (!m->fast_boundary(err)) return false;
        if (T > 1 && !m->spec_kda_copy(false)) {
            err = "glm window: the recurrent-state backup did not allocate";
            return false;
        }
        auto& Wm = m->fast_->win;
        Wm.p0 = p0;
        Wm.T = T;
        Wm.piped = false;
        Wm.per_token = false;
        Wm.stagger_now = false;   // (a staggered window's order has 2 collectives a group and a layer - not this count)
        if (Wm.scr != nullptr) {
            cudaMemsetAsync(Wm.scr, 0, 4 * sizeof(unsigned int), m->fast_->cs);
            if (Wm.scr_h != nullptr) {
                Wm.scr_h[8] = 0xF0u | (0x0Fu << 8);
                Wm.scr_h[9] = 0x0Fu | (0xF0u << 8);
                cudaMemcpyAsync(Wm.scr + 8, Wm.scr_h + 8, 2 * sizeof(unsigned int), cudaMemcpyHostToDevice, m->fast_->cs);
            }
        }
    }
    // A556: window()'s host checkpoints, which this path never had - MAYA_GLM_WIN_PROF printed nothing under TP3,
    // although fast_window_layers' mark() recorded the per-member event series all along (it only grew, unharvested:
    // window() harvests it and window() is never reached over a group, glm_window.cu:1188)
    static const bool hprof = getenv("MAYA_GLM_WIN_PROF") != nullptr;
    using hclk = std::chrono::steady_clock;
    auto h0 = hclk::now();
    const auto hlap = [&](double& acc) {
        if (!hprof) return;
        const auto t = hclk::now();
        acc += std::chrono::duration<double, std::milli>(t - h0).count();
        h0 = t;
    };
    auto& WH = fast_->win;
    // the embedded rows: dequantized once on the host, then each member's own copy (identical rows everywhere)
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm window: no embedding dequantizer";
        return false;
    }
    for (int t = 0; t < T; ++t) {
        float* row = F->win.emb_h + (size_t) t * E;
        tt->to_float(pack_emb_src_ + (size_t) tokens[t] * ggml_row_size((ggml_type) pack_emb_type_, E), row, E);
        if (const float* img = image_row(p0 + t)) std::memcpy(row, img, (size_t) E * sizeof(float));
    }
    const int n_ar = 2 * (l1_ - l0_);
    const int n_fl = T * E;
    std::vector<std::string> errs((size_t) n);
    for (int attempt = 0;; ++attempt) {
        for (int i = 0; i < n; ++i) {
            Glm5Model* m = M[(size_t) i];
            cudaSetDevice(m->dev_);
            auto& Wm = m->fast_->win;
            // the rows were dequantized ONCE into member 0's pinned buffer - each member needs its own copy of them
            // (A285: the first run handed every member its own UNINITIALIZED emb_h -> garbage embeddings, a wrong first
            // row and a NaN at the first MoE layer's router)
            if (Wm.emb_h != F->win.emb_h) std::memcpy(Wm.emb_h, F->win.emb_h, (size_t) T * E * sizeof(float));
            cudaMemcpyAsync(Wm.emb, Wm.emb_h, (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, m->fast_->cs);
            for (int t = 0; t < T; ++t)
                gf::embed_streams(Wm.emb + (size_t) t * E, Wm.R[0] + (size_t) t * hcE, E, m->fast_->cs);
        }
        hlap(WH.h_setup);   // A556: alloc + boundary + kda backup + emb dequant/copy
        G->fails.store(0);
        errs.assign((size_t) n, std::string());
        // the members' layers at once; the driver sums the halves in the order every member makes them
        G->start([&](int i) {
            Glm5Model* m = M[(size_t) i];
            cudaSetDevice(m->dev_);
            if (!m->fast_window_layers(p0, T, errs[(size_t) i])) G->fails.fetch_add(1);
        });
        bool ok = true;
        for (int k = 0; k < n_ar && ok; ++k) ok = G->reduce(++G->seq, n_fl);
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
        hlap(WH.h_wait);   // A556: start + 90 collectives + the members' join = the GPUs
        // A340: the head's block on every member (MAYA_GLM_TP_HEAD, tp_plan's vocabulary split), the picks joined on
        // the driver; member 0 alone when the split is off, when the sampler draws, or when the logits are dumped -
        // all three want the whole row, and member 0 still holds the whole tensor for the drafter
        FastState* FT = fast_;
        auto& WT = FT->win;
        const int nm = (int) M.size();
        const bool sampled = sp != nullptr && (!sp->greedy || sp->penalty_last_n > 0);
        static const bool dump_on = getenv("MAYA_GLM_DUMP_LOGITS") != nullptr;
        const bool hs = tp_head_split_on() && !sampled;   // A372: the dump no longer forces the unsplit head
        bool hsv = hs;   // every member must hold its block, or the join would miss rows
        for (Glm5Model* m : M) hsv = hsv && m->ws_map_.count("output.weight") > 0;
        for (Glm5Model* m : M) {
            if (!hsv && !m->tp_.head) continue;   // unsplit: member 0's job alone, as before
            cudaSetDevice(m->dev_);
            FastState* Fm = m->fast_;
            auto& Wm = Fm->win;
            const int nv = hsv ? m->tp_.hv1 - m->tp_.hv0 : (int) g.n_vocab;
            for (int t = 0; t < T; ++t)
                gf::head_prep(Wm.R[Wm.out] + (size_t) t * hcE, m->w_.at("output_norm.weight"), g.norm_eps, E,
                              Wm.head_x + (size_t) t * E, (uint8_t*) Wm.head_xq + (size_t) t * Wm.xq_s, Fm->cs);
            const WSlot& owm = m->ws_map_.at("output.weight");
            gf::MvJob om = {owm.q, Wm.head_xq, Wm.head_x, Wm.logits, nullptr, 1.0f, owm.type, E, nv};
            if (owm.type == 0) om.w = owm.f32;
            om.ncol = T;
            om.xq_cstride = (int64_t) Wm.xq_s;
            om.xf_cstride = E;
            om.y_cstride = nv;
            if (!gf::mv(&om, 1, Fm->cs)) {
                err = "glm window: output head (type " + std::to_string(owm.type) + ")";
                return false;
            }
            if (hsv) {
                // A372: this member's block of each of the T rows, as its own slice file (merge: logit_merge.py)
                if (dump_on) dump_logits_slice(m->tp_.rank, m->tp_.hv0, Wm.logits, T, nv, Fm->cs);
                if (!m->tp_head_pair(2 * T, err)) return false;
                for (int t = 0; t < T; ++t)
                    gf::argmax_pair(Wm.logits + (size_t) t * nv, nv, m->hp_pair_d_ + 2 * t, Fm->cs);
                cudaMemcpyAsync(m->hp_pair_h_, m->hp_pair_d_, (size_t) T * 2 * sizeof(int), cudaMemcpyDeviceToHost, Fm->cs);
            }
        }
        if (hsv) {
            const int* pr[8];
            int sl0[8];
            for (int i = 0; i < nm && i < 8; ++i) {
                cudaSetDevice(M[(size_t) i]->dev_);
                cudaStreamSynchronize(M[(size_t) i]->fast_->cs);   // its T pairs are out
                pr[i] = M[(size_t) i]->hp_pair_h_;
                sl0[i] = M[(size_t) i]->tp_.hv0;
            }
            cudaSetDevice(dev_);
            for (int t = 0; t < T; ++t) {
                const int* p[8];
                for (int i = 0; i < nm && i < 8; ++i) p[i] = pr[i] + 2 * t;
                WT.tok_h[t] = tp_head_pick(p, sl0, nm < 8 ? nm : 8);
            }
            cudaMemcpyAsync(WT.tok, WT.tok_h, (size_t) T * sizeof(int), cudaMemcpyHostToDevice, FT->cs);
        } else if (sampled) {
            cudaSetDevice(dev_);
            pick_tokens(WT.logits, T, *sp, tokens, 0, WT.tok, FT->cs);
            cudaMemcpyAsync(WT.tok_h, WT.tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, FT->cs);
        } else {
            cudaSetDevice(dev_);
            dump_logits(WT.logits, T, FT->cs);
            for (int t = 0; t < T; ++t) gf::argmax(WT.logits + (size_t) t * g.n_vocab, g.n_vocab, WT.tok + t, FT->cs);
            cudaMemcpyAsync(WT.tok_h, WT.tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, FT->cs);
        }
        // every member done; a clash of the batched MoE's scratch slots: the window runs again token by token
        bool clash = false;
        for (Glm5Model* m : M) {
            cudaSetDevice(m->dev_);
            auto& Wm = m->fast_->win;
            if (Wm.scr != nullptr && Wm.scr_h != nullptr)
                cudaMemcpyAsync(Wm.scr_h, Wm.scr + 1, 3 * sizeof(unsigned int), cudaMemcpyDeviceToHost, m->fast_->cs);
            cudaStreamSynchronize(m->fast_->cs);
            if (Wm.scr_h != nullptr && ((Wm.scr_h[0] | Wm.scr_h[2]) & 0x80000000u) != 0u) clash = true;
        }
        hlap(WH.h_after);   // A556: head (T rows, one batched mv) + argmax/pick + the clash readback
        if (clash && attempt == 0) {
            for (Glm5Model* m : M) {
                cudaSetDevice(m->dev_);
                m->spec_kda_copy(true);
                m->fast_->win.per_token = true;
                if (m->fast_->win.scr != nullptr)
                    cudaMemsetAsync(m->fast_->win.scr, 0, 4 * sizeof(unsigned int), m->fast_->cs);
            }
            cudaSetDevice(dev_);
            continue;
        }
        break;
    }
    cudaSetDevice(dev_);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("glm window: ") + cudaGetErrorString(e);
        return false;
    }
    // A556: the per-member event series that fast_window_layers' mark() records, harvested the way window() does it
    // (glm_window.cu:1423-1429).  Before, only window() harvested and window() is never reached over a group, so with
    // MAYA_GLM_WIN_PROF=1 the series of every member grew for the whole run and the report stayed empty.
    if (hprof) {
        for (Glm5Model* m : M) {
            cudaSetDevice(m->dev_);
            auto& Wm = m->fast_->win;
            if (Wm.ev_n == 0) continue;
            for (size_t i = 1; i < Wm.ev_n; ++i) {
                float a = 0.0f;
                if (cudaEventElapsedTime(&a, Wm.ev[i - 1], Wm.ev[i]) == cudaSuccess) Wm.ev_ms[Wm.ev_name[i]] += a;
            }
            Wm.ev_n = 0;
            ++Wm.n_prof;
        }
        cudaSetDevice(dev_);
        ++WH.h_n;
    }
    for (int t = 0; t < T; ++t) out[t] = fast_->win.tok_h[t];
    for (Glm5Model* m : M) m->pos_ = p0 + T;
    last_tok_ = out[T - 1];
    return true;
}

// A285: window_commit over the group - each member replays the kept rows through its own heads (the KDA state is
// sliced, so the replay reads that member's own projections and needs no collective)
bool Glm5Model::tp_window_commit(int n_keep, std::string& err) {
    FastState* F = fast_;
    if (F == nullptr || F->win.T < 1 || n_keep < 1 || n_keep > F->win.T) {
        err = "glm window: commit of " + std::to_string(n_keep) + " without a window of as many tokens";
        return false;
    }
    const int T = F->win.T;
    const int64_t p0 = F->win.p0;
    std::vector<Glm5Model*> M{this};
    for (auto& m : tp_peers_) M.push_back(m.get());
    for (Glm5Model* m : M) {
        if (n_keep < T) m->win_commit_part(n_keep);
        m->pos_ = p0 + n_keep;
        m->fast_->win.T = 0;
    }
    cudaSetDevice(dev_);
    for (Glm5Model* m : M) {
        cudaSetDevice(m->dev_);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("glm window commit: ") + cudaGetErrorString(e) + " (member " + std::to_string(m->tp_.rank) + ")";
            return false;
        }
    }
    cudaSetDevice(dev_);
    return true;
}

}  // namespace maya::core
