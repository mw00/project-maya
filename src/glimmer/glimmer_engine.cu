#include <cstdlib>
// engine/src/glimmer/glimmer_engine.cu - Muse-Glimmer 1.5 GGUF + DFlash-2 CUDA engine

#include "glimmer_engine.hpp"
#include "strata/kernels/cvec.hpp"
#include "glimmer_kernels.cuh"
#include "glimmer_attn70.cuh"
#include "glimmer_v70.hpp"
#include "glimmer_draft.hpp"
#include "glimmer_tc16.cuh"
#include "glimmer_vision.hpp"
#include "glimmer_prefill70.cuh"
#include "glimmer_embed.cuh"
#include "glimmer_slots.hpp"
#include "nc_kernels.cuh"

#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cublas_v2.h>
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <thread>

namespace strata::glimmer {

namespace {

// A picture file's name with its size and time, so that a file that was written again is another picture.
std::string image_key(const std::string& path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    const auto time = std::filesystem::last_write_time(path, ec);
    return path + "|" + std::to_string(size) + "|" + std::to_string(time.time_since_epoch().count());
}

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct VmmBuffer {
    int dev = 0;
    CUdeviceptr base = 0;
    size_t reserved_bytes = 0;
    size_t mapped_bytes = 0;
    size_t gran = 0;
    std::vector<CUmemGenericAllocationHandle> handles;

    bool init(int device, size_t max_bytes, size_t initial_bytes) {
        dev = device;
        cuInit(0);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
            return false;
        }
        reserved_bytes = ((max_bytes + gran - 1) / gran) * gran;
        if (cuMemAddressReserve(&base, reserved_bytes, gran, 0, 0) != CUDA_SUCCESS) {
            base = 0;
            reserved_bytes = 0;
            return false;
        }
        return ensure_mapped(initial_bytes);
    }

    bool ensure_mapped(size_t needed_bytes) {
        if (!base) return false;
        size_t target = ((needed_bytes + gran - 1) / gran) * gran;
        if (target > reserved_bytes) target = reserved_bytes;
        if (target <= mapped_bytes) return true;
        const size_t add = target - mapped_bytes;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        CUmemGenericAllocationHandle h{};
        if (cuMemCreate(&h, add, &prop, 0) != CUDA_SUCCESS) return false;
        if (cuMemMap(base + mapped_bytes, add, 0, h, 0) != CUDA_SUCCESS) {
            cuMemRelease(h);
            return false;
        }
        CUmemAccessDesc desc{};
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = dev;
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess(base + mapped_bytes, add, &desc, 1) != CUDA_SUCCESS) {
            cuMemUnmap(base + mapped_bytes, add);
            cuMemRelease(h);
            return false;
        }
        handles.push_back(h);
        mapped_bytes = target;
        return true;
    }

    void release() {
        if (!base) return;
        if (mapped_bytes > 0) cuMemUnmap(base, mapped_bytes);
        for (auto h : handles) cuMemRelease(h);
        handles.clear();
        cuMemAddressFree(base, reserved_bytes);
        base = 0;
        reserved_bytes = 0;
        mapped_bytes = 0;
    }
};

struct DeviceWorkspace {
    int dev = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;

    float* res = nullptr;       // [max_t, H]
    float* x_norm = nullptr;    // [max_t, H]
    float* q = nullptr;         // [max_t, 4096]
    float* k = nullptr;         // [max_t, 1024] (max of target 256 and draft 1024)
    float* v = nullptr;         // [max_t, 1024]
    float* attn_gate = nullptr; // [max_t, 4096]
    float* attn_out = nullptr;  // [max_t, 4096]
    float* branch = nullptr;    // [max_t, H]
    float* ffn_g = nullptr;     // [max_t, I]
    float* ffn_u = nullptr;     // [max_t, I]
    float* ffn_act = nullptr;   // [max_t, I]
    float* logits = nullptr;    // [max_draft_t, V]
    int32_t* argmax_ids = nullptr; // [max_draft_t]
    kernels::DraftCand* topn = nullptr; // [max_draft_t, kTopN]
    float* topn_z = nullptr;    // [max_draft_t]
    int* d_pos = nullptr;       // [1] device position for CUDA Graph capture

    void* q8_1 = nullptr;       // [max_t, max(I, 5*H) / 32 * 36]
    __half* x_f16 = nullptr;    // [max_t, I]
    // draft trees (one GPU, q8_0 or fp16 K/V): each verify row's depth and ancestors, the accepted path, the layers' caches
    int* d_row_depth = nullptr;
    uint32_t* d_row_mask = nullptr;
    int* d_path = nullptr;
    int* d_win = nullptr;
    void** d_ck = nullptr;
    void** d_cv = nullptr;
    float* fd_part_o = nullptr;     // flash decode partials [kMaxDraft, n_head, kSplits, head_dim]
    float2* fd_part_ml = nullptr;   // [kMaxDraft, n_head, kSplits] (max, sum)
    bool nc_f16_valid = false;  // x_f16 holds the current input as f16 (Volta prefill)
    bool f16_perm_valid = false; // x_f16 holds the current input as f16 in v70::to_f16_perm order (packed Q4_K blocks)
    void* pf_scratch = nullptr; // dense_i8_tc_prefill scratch
    uint8_t* nc_act_img = nullptr;
    __nv_bfloat16* nc_deq_scratch = nullptr;
    size_t nc_deq_elems = 0;
    bool q8_1_valid = false;
    bool nc_img_valid = false;
    bool pf_q8_valid = false;
    bool nc_bf16_valid = false;
    bool nc_fp8_valid = false;

    // DFlash-2 tap & scratch buffers (only on tail device when draft enabled)
    float* taps = nullptr;      // [max_t, 5 * H]
    float* df_ctx = nullptr;    // [max_t, H]
    float* df_delta = nullptr;  // [16, 1664]
    float* df_prep = nullptr;   // [16, H]
    float* df_x = nullptr;      // [16, H]
    float* df_norm = nullptr;   // [16, H]
    float* df_gate = nullptr;   // [15, 256]
    float* df_scores = nullptr; // [15, 256]
    kernels::DraftCand* df_cands = nullptr; // [15, 16]
    int32_t* df_ids = nullptr;  // [16]
    int* df_d_kv_len = nullptr; // [1] total KV len for non-causal draft attention

    // KV caches per layer on this device
    std::vector<__half*> cache_k;
    std::vector<__half*> cache_v;
    std::vector<int8_t*> cache_k8;
    std::vector<int8_t*> cache_v8;
    std::vector<VmmBuffer> vmm_k;
    std::vector<VmmBuffer> vmm_v;
    std::vector<__half*> df_cache_k;
    std::vector<__half*> df_cache_v;

    size_t alloc_bytes = 0;
    size_t kv_bytes = 0;      // (of alloc_bytes: the target's K/V caches)
    size_t df_bytes = 0;      // (of alloc_bytes: the drafter's buffers and K/V cache)

    template <typename T>
    T* alloc(size_t count) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        T* p = nullptr;
        const size_t bytes = count * sizeof(T);
        GLIMMER_CUDA_CHECK(cudaMalloc(&p, bytes));
        alloc_bytes += bytes;
        ptrs_.push_back(p);
        return p;
    }

    void free_all() {
        cudaSetDevice(dev);
        for (auto& b : vmm_k) b.release();
        for (auto& b : vmm_v) b.release();
        vmm_k.clear();
        vmm_v.clear();
        for (void* p : ptrs_) cudaFree(p);
        ptrs_.clear();
        if (lt) { cublasLtDestroy(lt); lt = nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }

private:
    std::vector<void*> ptrs_;
};

inline bool is_iq_type(int gt) {
    return gt == 16 || gt == 17 || gt == 18 || gt == 19 || gt == 21 || gt == 22 || gt == 23;
}

inline cudaDataType_t ggml_to_cuda_dtype(int gt) {
    if (gt == 0) return CUDA_R_32F;
    if (gt == 1) return CUDA_R_16F;
    if (gt == 30) return CUDA_R_16BF;
    throw std::runtime_error("Unsupported float matrix type for cuBLAS: " + std::to_string(gt));
}

struct Cand { int id; float p; };

// Draw from candidates sorted by p = (logit - max) / temperature, descending. z: the softmax sum they are normalized by
// (0: the candidates' own sum, for a list that is complete). complete = false returns -1 when the min-p / top-p cut lies
// beyond the list.
int32_t sample_sorted(std::vector<Cand>& cands, double z, bool complete, const SampleOptions& opts, std::mt19937_64& rng) {
    double sum = 0.0;
    for (auto& c : cands) {
        c.p = std::exp(c.p);
        sum += c.p;
    }
    const double inv_sum = 1.0 / (z > 0.0 ? z : sum);
    for (auto& c : cands) c.p = static_cast<float>(c.p * inv_sum);

    bool cut = complete;
    if (opts.min_p > 0.0f && !cands.empty()) {
        const float thresh = opts.min_p * cands[0].p;
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].p >= thresh) ++keep;
        cut = cut || keep < cands.size();
        cands.resize(keep);
    }
    if (opts.top_p < 1.0f && !cands.empty()) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].p;
            if (cum >= opts.top_p) { ++keep; cut = true; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
    }

    if (!cut) return -1;

    double final_sum = 0.0;
    for (const auto& c : cands) final_sum += c.p;
    std::uniform_real_distribution<double> dist(0.0, final_sum);
    double r = dist(rng);
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += c.p;
        if (acc >= r) return c.id;
    }
    return cands.back().id;
}


int32_t sample_from_logits(const float* logits, int vocab, const SampleOptions& opts, std::mt19937_64& rng) {
    if (opts.temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    std::vector<Cand> cands;
    cands.reserve(opts.top_k > 0 ? std::min(opts.top_k, vocab) : 256);

    float max_l = logits[0];
    for (int i = 1; i < vocab; ++i) max_l = std::max(max_l, logits[i]);

    const float inv_t = 1.0f / opts.temperature;
    for (int i = 0; i < vocab; ++i) {
        cands.push_back({i, (logits[i] - max_l) * inv_t});
    }
    if (opts.top_k > 0 && opts.top_k < vocab) {
        std::nth_element(cands.begin(), cands.begin() + opts.top_k, cands.end(),
                         [](const Cand& a, const Cand& b) { return a.p > b.p; });
        cands.resize(opts.top_k);
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });

    return sample_sorted(cands, 0.0, true, opts, rng);
}

} // namespace

// The int8 tensor-core GEMMs (tc16::*, dense_i8_tc_mmvq) and the flash prefill attention kernels
// (k_gqa_flash_tc_prefill*) use sm_80 mma instructions; below sm_80 their bodies compile empty and
// write nothing, so those GPUs take the MMVQ GEMVs and the per-row attention kernels instead.
static bool glimmer_sm80() {
    static const bool v = [] {
        int dev = 0; cudaGetDevice(&dev);
        return strata::nemochonk::nc_device_sm_version(dev) >= 80;
    }();
    return v;
}

// Volta and Turing (sm_70..sm_7x) take the wmma flash prefill for q8_0 and fp16 K/V; GLIMMER_WMMA70=0 turns it off.
// Split-K flash decode for q8_0 K/V rows T <= kMaxDraft (GLIMMER_FLASH_DECODE=0: the per-head kernel).
static bool glimmer_flash_decode() {
    static const bool v = [] {
        const char* env = std::getenv("GLIMMER_FLASH_DECODE");
        return env == nullptr || env[0] != '0';
    }();
    return v;
}

static bool glimmer_wmma70() {
    static const bool v = [] {
        const char* env = std::getenv("GLIMMER_WMMA70");
        if (env && env[0] == '0') return false;
        int dev = 0; cudaGetDevice(&dev);
        const int sm = strata::nemochonk::nc_device_sm_version(dev);
        if (sm < 70 || sm >= 80) return false;
        cudaFuncSetAttribute(kernels::k_prefill_attention70<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kernels::prefill70::kSmemBytes);
        cudaFuncSetAttribute(kernels::k_prefill_attention70<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kernels::prefill70::kSmemBytes);
        return true;
    }();
    return v;
}

// Split-K tensor-core attention for verify rows and the drafter (GLIMMER_SPLIT70=0: the previous kernels).
static bool glimmer_split70() {
    static const bool v = [] {
        const char* env = std::getenv("GLIMMER_SPLIT70");
        if ((env && env[0] == '0') || !glimmer_wmma70()) return false;
        const auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
        return cudaFuncSetAttribute(kernels::k_split_attention70<true, 8, 16, true>, attr, kernels::split70::smem_bytes(8)) == cudaSuccess &&
               cudaFuncSetAttribute(kernels::k_split_attention70<false, 8, 16, true>, attr, kernels::split70::smem_bytes(8)) == cudaSuccess &&
               cudaFuncSetAttribute(kernels::k_split_attention70<false, 4, 4, false>, attr, kernels::split70::smem_bytes(4)) == cudaSuccess;
    }();
    return v;
}

struct GlimmerEngine::Impl {
    GlimmerModelData model;
    int max_ctx = 4096;
    KvMode kv_mode = KvMode::Fp16;
    bool elastic = false;
    int kv_init_tokens = 4096;
    int kv_mapped_tokens = 0;
    std::string mmproj_path;
    bool mmproj_keep_ram = true;
    std::unique_ptr<GlimmerVision> vision;
    // Prompt rows a pass takes (GLIMMER_CHUNK, up to the sliding-window rings' slack). A pass unpacks the weights once.
    int max_chunk = 2048;
    // Up to this many rows, Q4_K tiles are multiplied without unpacking them (GLIMMER_WIDE, 0 = off).
    int wide_rows = 256;
    static constexpr int kMaxDraft = 16;

    DeviceWorkspace ws[2];
    std::vector<float> h_emb;
    std::vector<float> h_logits;
    std::vector<int32_t> h_ids;
    std::vector<int32_t> cached_prompt;
    // One past the highest position written since the cache was last filled from 0 (rejected draft rows included): a
    // sliding-window ring still holds the kSwaRingSlack + window positions below it.
    int64_t ring_high = 0;
    int live_prompt = 0;     // of cached_prompt, the last request's prompt
    SlotStore slots;
    // Can a pass start at `pos` on the cached rows below it? Its first row needs positions pos - window + 1 and up.
    bool ring_holds(int64_t pos) const { return ring_holds(pos, ring_high); }
    bool ring_holds(int64_t pos, int64_t high) const {
        const int win = std::max(model.cfg.sliding_window, model.df_cfg.enabled ? model.df_cfg.sliding_window : 0);
        if (win <= 0) return true;
        const int ring = kernels::swa_ring(win);
        return high <= ring || pos + 1 - win >= high - ring;
    }
    float* h_stage_res = nullptr;
    // Page-locked rows of prompt chunks, two in turn: one is filled while the card still reads or works on the other.
    struct Stage { float* p = nullptr; cudaEvent_t sent = nullptr; } stage[2];
    int stage_next = 0;
    // The token embedding table on card 0, when it fits (place_embeddings); else rows are unpacked by the CPU and sent.
    uint8_t* d_embd = nullptr;
    int32_t* d_embd_ids = nullptr;
    float* h_stage_xnorm = nullptr;
    bool p2p_ok = false;
    cudaEvent_t ev_tap = nullptr;
    cudaGraphExec_t graph_t1 = nullptr;
    bool graph_t1_tried = false;
    cudaGraphExec_t graph_tv[kMaxDraft + 1] = {};   // one CUDA graph per verify-block size (2..kMaxDraft rows)
    bool graph_tv_tried[kMaxDraft + 1] = {};
    // Rows a DFlash verify block takes (GLIMMER_DRAFT_ROWS, 2..16; the anchor and rows-1 drafts): the drafter writes
    // a 16-token block in one pass, the target verifies only its first rows.
    int verify_rows = 16;
    static bool env_on(const char* n, bool def) { const char* v = std::getenv(n); return v ? v[0] != '0' : def; }
    static float env_f(const char* n, float def) { const char* v = std::getenv(n); return v ? static_cast<float>(std::atof(v)) : def; }
    const bool opt_fuse = env_on("GLIMMER_FUSE", true);        // epilogues that write the next matrices' input
    const bool opt_tree = env_on("GLIMMER_TREE", true);        // draft trees instead of chains
    const int copy_min = static_cast<int>(env_f("GLIMMER_COPY", 4));   // shortest match to copy from the text; 0: never
    const float tree_tau = env_f("GLIMMER_TREE_TAU", 0.3f), tree_keep = env_f("GLIMMER_TREE_KEEP", 0.9f);
    CopyDrafter copier;
    std::vector<float> h_scores;
    std::vector<kernels::DraftCand> h_cands;
    bool tree_ok() const { return ws[0].d_row_depth != nullptr; }
    // The shape of the next block of up to kMaxDraft rows (null: a chain).
    void set_block_shape(const DraftBlock* b) {
        auto& w = ws[0];
        if (!w.d_row_depth) return;
        DraftBlock c;
        if (!b) {
            for (int i = 0; i < kMaxDraft; ++i) c.add(0, i - 1);
            b = &c;
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.d_row_depth, b->depth, sizeof(int32_t) * kMaxDraft, cudaMemcpyHostToDevice, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.d_row_mask, b->mask, sizeof(uint32_t) * kMaxDraft, cudaMemcpyHostToDevice, w.stream));
    }
    // Move an accepted tree path to the block's first rows (K/V of every layer, and the drafter's taps).
    void compact_path(const int* path, int n) {
        const auto& cfg = model.cfg;
        auto& w = ws[0];
        const int stride = kv_mode == KvMode::Q8_0 ? kernels::kv8_stride(cfg.n_kv, cfg.head_dim) : cfg.n_kv * cfg.head_dim * 2;
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.d_path, path, sizeof(int) * n, cudaMemcpyHostToDevice, w.stream));
        kernels::k_compact_kv<<<cfg.n_layers, 128, 0, w.stream>>>(w.d_ck, w.d_cv, w.d_win, w.d_pos, w.d_path, n, stride);
        const int row4 = 5 * cfg.n_embd / 4;
        kernels::k_compact_rows<<<(row4 + 255) / 256, 256, 0, w.stream>>>(reinterpret_cast<float4*>(w.taps), w.d_path, n, row4);
    }
    cudaGraphExec_t graph_draft = nullptr;
    bool graph_draft_tried = false;

    Impl(const std::string& target_gguf, const std::string& draft_gguf, int gpus, int max_context,
         KvMode kv, bool use_elastic, int init_tokens, const std::string& mmproj, bool mmproj_ram)
        : max_ctx(std::max(64, max_context)), kv_mode(kv), elastic(use_elastic),
          kv_init_tokens(std::max(256, std::min(max_ctx, init_tokens))),
          mmproj_path(mmproj), mmproj_keep_ram(mmproj_ram) {
        if (!mmproj_path.empty()) {
            vision = std::make_unique<GlimmerVision>();
            std::string verr;
            if (!vision->load(mmproj_path, verr)) {
                throw std::runtime_error("Failed to load --mmproj: " + verr);
            }
        }
        model.load(target_gguf, draft_gguf, gpus);
        if (const char* e = std::getenv("GLIMMER_DRAFT_ROWS")) verify_rows = std::max(2, std::min(kMaxDraft, std::atoi(e)));
        if (model.df_cfg.enabled) std::fprintf(stderr, "[glimmer] DFlash verify block: %d rows\n", verify_rows);

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        max_chunk = glimmer_wmma70() ? 4096 : 2048;
        if (const char* v = std::getenv("GLIMMER_CHUNK")) max_chunk = std::max(256, std::min(kernels::kSwaRingSlack, std::atoi(v)));
        max_chunk = std::min(max_chunk, std::max(256, max_ctx));
        if (const char* v = std::getenv("GLIMMER_WIDE")) wide_rows = std::atoi(v);

        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int max_k = std::max(I, cfg.n_embd * 5);

        if (model.num_gpus == 2) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, 0, 1);
            cudaDeviceCanAccessPeer(&can10, 1, 0);
            if (can01 && can10) {
                cudaSetDevice(0);
                cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                cudaSetDevice(1);
                cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                p2p_ok = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                         (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
            }
            cudaSetDevice(0);
            GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&ev_tap, cudaEventDisableTiming));
            GLIMMER_CUDA_CHECK(cudaHostAlloc(&h_stage_res, static_cast<size_t>(max_chunk) * H * sizeof(float), cudaHostAllocPortable));
            GLIMMER_CUDA_CHECK(cudaHostAlloc(&h_stage_xnorm, static_cast<size_t>(max_chunk) * H * sizeof(float), cudaHostAllocPortable));
        }

        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            w.dev = d;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
            if (cublasCreate(&w.cublas) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasCreate failed");
            }
            cublasSetStream(w.cublas, w.stream);
            if (cublasLtCreate(&w.lt) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasLtCreate failed");
            }
            w.lt_ws = w.alloc<uint8_t>(32 * 1024 * 1024);

            w.d_pos     = w.alloc<int>(1);

            w.res       = w.alloc<float>(static_cast<size_t>(max_chunk) * H);
            w.x_norm    = w.alloc<float>(static_cast<size_t>(max_chunk) * H);
            w.q         = w.alloc<float>(static_cast<size_t>(max_chunk) * cfg.n_head * cfg.head_dim);
            w.k         = w.alloc<float>(static_cast<size_t>(max_chunk) * 1024);
            w.v         = w.alloc<float>(static_cast<size_t>(max_chunk) * 1024);
            w.attn_gate = w.alloc<float>(static_cast<size_t>(max_chunk) * cfg.n_head * cfg.head_dim);
            w.attn_out  = w.alloc<float>(static_cast<size_t>(max_chunk) * cfg.n_head * cfg.head_dim);
            w.fd_part_o  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * cfg.n_head * kernels::fdec::kSplits * cfg.head_dim);
            w.fd_part_ml = w.alloc<float2>(static_cast<size_t>(kMaxDraft) * cfg.n_head * kernels::fdec::kSplits);
            w.branch    = w.alloc<float>(static_cast<size_t>(max_chunk) * H);
            w.ffn_g     = w.alloc<float>(static_cast<size_t>(max_chunk) * I);
            w.ffn_u     = w.alloc<float>(static_cast<size_t>(max_chunk) * I);
            w.ffn_act   = w.alloc<float>(static_cast<size_t>(max_chunk) * I);

            const size_t q8_blocks = static_cast<size_t>(max_chunk) * (max_k / 32);
            w.q8_1      = w.alloc<uint8_t>(q8_blocks * 36);
            w.x_f16     = w.alloc<__half>(static_cast<size_t>(max_chunk) * max_k);
            const size_t pf_sc = strata::kernels::dense_i8_tc_prefill_scratch_bytes(max_chunk, max_k);
            if (pf_sc > 0) w.pf_scratch = w.alloc<uint8_t>(pf_sc);
            w.nc_act_img = w.alloc<uint8_t>(static_cast<size_t>(max_chunk) * strata::nemochonk::nc_act_img_col_bytes(max_k));
            w.nc_deq_elems = 2 * (static_cast<size_t>(I) * H + static_cast<size_t>(max_chunk) * max_k);  // fp32-cuBLAS path (no bf16 TC, e.g. Volta) needs 2*(N*K+M*K) bf16 elems; covers TC/f16 paths too
            w.nc_deq_scratch = w.alloc<__nv_bfloat16>(w.nc_deq_elems);

            // KV cache for layers owned by this device
            const size_t kv_bytes0 = w.alloc_bytes;
            w.cache_k.resize(cfg.n_layers, nullptr);
            w.cache_v.resize(cfg.n_layers, nullptr);
            w.cache_k8.resize(cfg.n_layers, nullptr);
            w.cache_v8.resize(cfg.n_layers, nullptr);
            w.vmm_k.resize(cfg.n_layers);
            w.vmm_v.resize(cfg.n_layers);
            const size_t row_bytes = (kv_mode == KvMode::Q8_0)
                                         ? static_cast<size_t>(kernels::kv8_stride(cfg.n_kv, cfg.head_dim))
                                     : (kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0)
                                         ? static_cast<size_t>(kernels::kvq_stride(cfg.n_kv, cfg.head_dim, kv_mode == KvMode::Q5_0))
                                         : static_cast<size_t>(cfg.n_kv) * cfg.head_dim * sizeof(__half);
            for (int l = 0; l < cfg.n_layers; ++l) {
                if (model.layers[l].device != d) continue;
                const bool is_full = (cfg.sw_pattern[l] == 0);
                const int cap = is_full ? max_ctx : std::min(max_ctx, kernels::swa_ring(cfg.sliding_window));
                const size_t total_bytes = static_cast<size_t>(cap) * row_bytes;
                if (elastic && is_full) {
                    const size_t init_bytes = static_cast<size_t>(std::min(cap, kv_init_tokens)) * row_bytes;
                    if (!w.vmm_k[l].init(d, total_bytes, init_bytes) ||
                        !w.vmm_v[l].init(d, total_bytes, init_bytes)) {
                        throw std::runtime_error("CUDA VMM elastic KV allocation failed on layer " + std::to_string(l));
                    }
                    w.alloc_bytes += w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
                    void* pk = reinterpret_cast<void*>(w.vmm_k[l].base);
                    void* pv = reinterpret_cast<void*>(w.vmm_v[l].base);
                    if (kv_mode == KvMode::Fp16) {
                        w.cache_k[l] = static_cast<__half*>(pk);
                        w.cache_v[l] = static_cast<__half*>(pv);
                    } else {
                        w.cache_k8[l] = static_cast<int8_t*>(pk);
                        w.cache_v8[l] = static_cast<int8_t*>(pv);
                    }
                } else if (kv_mode == KvMode::Q8_0 || kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0) {
                    w.cache_k8[l] = w.alloc<int8_t>(total_bytes);
                    w.cache_v8[l] = w.alloc<int8_t>(total_bytes);
                } else {
                    const size_t elems = static_cast<size_t>(cap) * cfg.n_kv * cfg.head_dim;
                    w.cache_k[l] = w.alloc<__half>(elems);
                    w.cache_v[l] = w.alloc<__half>(elems);
                }
            }
            w.kv_bytes = w.alloc_bytes - kv_bytes0;
            if (elastic) kv_mapped_tokens = std::min(max_ctx, kv_init_tokens);

            if (d == model.num_gpus - 1) {
                w.logits     = w.alloc<float>(static_cast<size_t>(kMaxDraft) * cfg.vocab_size);
                w.argmax_ids = w.alloc<int32_t>(kMaxDraft);
                w.topn       = w.alloc<kernels::DraftCand>(static_cast<size_t>(kMaxDraft) * kernels::kTopN);
                w.topn_z     = w.alloc<float>(kMaxDraft);
                if (model.df_cfg.enabled) {
                    const size_t df_bytes0 = w.alloc_bytes;
                    const auto& dc = model.df_cfg;
                    w.taps     = w.alloc<float>(static_cast<size_t>(max_chunk) * 5 * H);
                    w.df_ctx   = w.alloc<float>(static_cast<size_t>(max_chunk) * H);
                    w.df_delta = w.alloc<float>(static_cast<size_t>(kMaxDraft) * 1664);
                    w.df_prep  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * H);
                    w.df_x     = w.alloc<float>(static_cast<size_t>(kMaxDraft) * H);
                    w.df_norm  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * H);
                    w.df_gate  = w.alloc<float>(15 * dc.selector_rank);
                    w.df_scores = w.alloc<float>(15 * 256);
                    w.df_cands = w.alloc<kernels::DraftCand>(15 * 16);
                    w.df_ids   = w.alloc<int32_t>(kMaxDraft);
                    w.df_d_kv_len = w.alloc<int>(1);
                    w.df_cache_k.resize(dc.n_layers, nullptr);
                    w.df_cache_v.resize(dc.n_layers, nullptr);
                    const int dcap = std::min(max_ctx, kernels::swa_ring(dc.sliding_window));
                    for (int l = 0; l < dc.n_layers; ++l) {
                        const size_t elems = static_cast<size_t>(dcap) * dc.n_kv * dc.head_dim;
                        w.df_cache_k[l] = w.alloc<__half>(elems);
                        w.df_cache_v[l] = w.alloc<__half>(elems);
                    }
                    if (opt_tree && model.num_gpus == 1 && glimmer_split70() && (kv_mode == KvMode::Q8_0 || kv_mode == KvMode::Fp16)) {
                        std::vector<void*> ck(cfg.n_layers), cv(cfg.n_layers);
                        std::vector<int> win(cfg.n_layers);
                        for (int l = 0; l < cfg.n_layers; ++l) {
                            ck[l] = kv_mode == KvMode::Q8_0 ? static_cast<void*>(w.cache_k8[l]) : static_cast<void*>(w.cache_k[l]);
                            cv[l] = kv_mode == KvMode::Q8_0 ? static_cast<void*>(w.cache_v8[l]) : static_cast<void*>(w.cache_v[l]);
                            win[l] = cfg.sw_pattern[l] != 0 ? std::min(max_ctx, cfg.sliding_window) : 0;
                        }
                        w.d_ck = w.alloc<void*>(cfg.n_layers);
                        w.d_cv = w.alloc<void*>(cfg.n_layers);
                        w.d_win = w.alloc<int>(cfg.n_layers);
                        w.d_path = w.alloc<int>(kMaxDraft);
                        w.d_row_mask = w.alloc<uint32_t>(kMaxDraft);
                        w.d_row_depth = w.alloc<int>(kMaxDraft);
                        GLIMMER_CUDA_CHECK(cudaMemcpy(w.d_ck, ck.data(), sizeof(void*) * ck.size(), cudaMemcpyHostToDevice));
                        GLIMMER_CUDA_CHECK(cudaMemcpy(w.d_cv, cv.data(), sizeof(void*) * cv.size(), cudaMemcpyHostToDevice));
                        GLIMMER_CUDA_CHECK(cudaMemcpy(w.d_win, win.data(), sizeof(int) * win.size(), cudaMemcpyHostToDevice));
                    }
                    w.df_bytes = w.alloc_bytes - df_bytes0;
                }
            }
        }

        h_emb.resize(static_cast<size_t>(kMaxDraft) * H);
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        for (auto& b : stage) {
            GLIMMER_CUDA_CHECK(cudaHostAlloc(&b.p, static_cast<size_t>(max_chunk) * H * sizeof(float), cudaHostAllocDefault));
            GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&b.sent, cudaEventDisableTiming));
        }
        h_logits.resize(cfg.vocab_size);
        h_ids.resize(kMaxDraft);
        if (vision) place_vision();
        place_embeddings();
        if (SlotStore::wanted()) {
            slots.start(spare_vram(SlotStore::keep_free(vision && vision->on_gpu())));
            ws[0].alloc_bytes += slots.card_bytes();
            ws[0].kv_bytes += slots.card_bytes();
        }
    }

    // The memory of the cache rows below n (a ring: all it has written).
    std::vector<SlotStore::Piece> cache_pieces(int64_t n, int64_t high) {
        std::vector<SlotStore::Piece> out;
        const auto& cfg = model.cfg;
        const size_t kv = static_cast<size_t>(cfg.n_kv) * cfg.head_dim;
        const size_t row = kv_mode == KvMode::Q8_0   ? static_cast<size_t>(kernels::kv8_stride(cfg.n_kv, cfg.head_dim))
                           : kv_mode == KvMode::Fp16 ? kv * sizeof(__half)
                                                     : static_cast<size_t>(kernels::kvq_stride(cfg.n_kv, cfg.head_dim, kv_mode == KvMode::Q5_0));
        auto add = [&](void* p, int64_t rows, size_t bytes, int d) {
            out.push_back({static_cast<uint8_t*>(p), static_cast<size_t>(rows) * bytes, d, ws[d].stream});
        };
        for (int l = 0; l < cfg.n_layers; ++l) {
            const int d = model.layers[l].device;
            const bool ring = cfg.sw_pattern[l] != 0;
            const int64_t rows = ring ? std::min<int64_t>(high, std::min(max_ctx, kernels::swa_ring(cfg.sliding_window))) : n;
            const bool f16 = kv_mode == KvMode::Fp16;
            add(f16 ? static_cast<void*>(ws[d].cache_k[l]) : ws[d].cache_k8[l], rows, row, d);
            add(f16 ? static_cast<void*>(ws[d].cache_v[l]) : ws[d].cache_v8[l], rows, row, d);
        }
        if (model.df_cfg.enabled) {
            const auto& dc = model.df_cfg;
            const int d = model.num_gpus - 1;
            const int64_t rows = std::min<int64_t>(high, std::min(max_ctx, kernels::swa_ring(dc.sliding_window)));
            const size_t bytes = static_cast<size_t>(dc.n_kv) * dc.head_dim * sizeof(__half);
            for (int l = 0; l < dc.n_layers; ++l) {
                add(ws[d].df_cache_k[l], rows, bytes, d);
                add(ws[d].df_cache_v[l], rows, bytes, d);
            }
        }
        return out;
    }

    static int shared_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int lim) {
        lim = std::min(lim, static_cast<int>(std::min(a.size(), b.size())));
        return static_cast<int>(std::mismatch(a.begin(), a.begin() + lim, b.begin()).first - a.begin());
    }

    // Before a request with these ids: set the conversation in the caches aside if the request belongs to another one, and
    // bring back the kept one that it continues the furthest. cached_prompt and ring_high then tell what the caches hold.
    void switch_conversation(const std::vector<int32_t>& ids, bool cvec) {
        const double t0 = now_sec();
        const bool cvec_now = strata::kernels::cvec_enabled();
        const int lim = static_cast<int>(ids.size()) - 1;
        // The same conversation when the last prompt is in this one, but for the template's last tokens: the next turn
        // often repeats the answer without its reasoning.
        constexpr int kTail = 16;
        const int live = cvec == cvec_now ? shared_prefix(cached_prompt, ids, lim) : 0;
        if (cvec == cvec_now && live > 0 && live >= std::max(live_prompt - kTail, live_prompt / 2) && ring_holds(live)) return;

        SlotStore::Slot* best = nullptr;
        int at = ring_holds(live) ? live : 0;
        for (auto& s : slots.slots()) {
            if (s.cvec != cvec) continue;
            const int n = shared_prefix(s.tokens, ids, lim);
            if (n >= at + SlotStore::kMinTokens && ring_holds(n, s.ring_high)) { best = &s; at = n; }
        }
        const int n_live = static_cast<int>(cached_prompt.size());
        bool kept = false;
        if (n_live >= SlotStore::kMinTokens) {
            SlotStore::Slot s;
            s.tokens = cached_prompt;
            s.prompt_len = live_prompt;
            s.ring_high = ring_high;
            s.cvec = cvec_now;
            kept = slots.put(std::move(s), cache_pieces(n_live, ring_high), best);
        }
        if (cvec != cvec_now) cached_prompt.clear();   // of no use to this request
        const double t1 = now_sec();
        if (best) {
            cached_prompt.clear();               // until the rows are all there
            std::vector<size_t> full;
            for (const auto& p : cache_pieces(static_cast<int64_t>(best->tokens.size()), best->ring_high)) full.push_back(p.bytes);
            slots.load(*best, cache_pieces(at, best->ring_high), full);
            ring_high = best->ring_high;
            live_prompt = std::min(best->prompt_len, at);
            cached_prompt.assign(best->tokens.begin(), best->tokens.begin() + at);
            if (at >= best->prompt_len - kTail) slots.drop(best);   // it goes on in the caches; else only its start is shared
            else slots.touch(best);
        }
        if (kept || best)
            std::fprintf(stderr, "[glimmer] conversation switch: %d tokens set aside (%.0f ms), %d taken back (%.0f ms), %zu kept\n",
                         kept ? n_live : 0, (t1 - t0) * 1000.0, best ? at : 0, (now_sec() - t1) * 1000.0, slots.slots().size());
    }

    // Card 0 memory that is free now and not promised to a cache that still grows, less a margin.
    size_t spare_vram(size_t margin) {
        size_t avail = 0, total = 0;
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemGetInfo(&avail, &total));
        for (const auto& b : ws[0].vmm_k) margin += b.reserved_bytes - b.mapped_bytes;
        for (const auto& b : ws[0].vmm_v) margin += b.reserved_bytes - b.mapped_bytes;
        return avail > margin ? avail - margin : 0;
    }

    // GLIMMER_EMBD=cpu keeps the table in system memory.
    void place_embeddings() {
        const auto& t = model.tok_embd;
        const char* want = std::getenv("GLIMMER_EMBD");
        const char* why = nullptr;
        if (want && std::string(want) == "cpu") why = "GLIMMER_EMBD=cpu";
        else if (!kernels::embed_type_ok(t.ggml_type) || t.n_embd % 256 != 0) why = "no GPU reader for its format";
        else if (spare_vram(size_t(1) << 30) < t.data.size()) why = "not enough free GPU memory";
        if (!why) {
            d_embd_ids = ws[0].alloc<int32_t>(max_chunk);
            d_embd = ws[0].alloc<uint8_t>(t.data.size());
            GLIMMER_CUDA_CHECK(cudaMemcpy(d_embd, t.data.data(), t.data.size(), cudaMemcpyHostToDevice));
        }
        std::fprintf(stderr, "[glimmer] token embeddings (%.0f MiB) on the %s%s%s\n", t.data.size() / 1048576.0, why ? "CPU" : "GPU", why ? " - " : "", why ? why : "");
    }

    void embed_on_gpu(const int32_t* ids, int T, float* dst, bool rms_norm) {
        const auto& t = model.tok_embd;
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(d_embd_ids, ids, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, ws[0].stream));
        kernels::k_embed_rows<<<T, 256, 0, ws[0].stream>>>(d_embd, t.ggml_type, t.row_bytes, t.vocab_size, d_embd_ids, dst, t.n_embd,
                                                           rms_norm ? model.cfg.rms_eps : -1.0f);
    }

    // The image encoder goes on card 0 when the model, its caches at their full size and a margin leave it room; GLIMMER_VISION
    // =cpu or =gpu (no margin) decides otherwise.
    void place_vision() {
        const char* want = std::getenv("GLIMMER_VISION");
        const bool cpu = want && std::string(want) == "cpu", gpu = want && std::string(want) == "gpu";
        std::string why = "GLIMMER_VISION=cpu";
        const bool on = !cpu && vision->use_gpu(spare_vram(gpu ? 0 : size_t(1) << 30), model.cfg.rms_eps, why);
        std::fprintf(stderr, "[glimmer] image encoder on the %s%s%s, up to %d tokens a picture: %s\n", on ? "GPU" : "CPU",
                     on ? "" : " - ", on ? "" : why.c_str(), vision->max_tokens(), mmproj_path.c_str());
    }

    ~Impl() {
        if (graph_t1) { cudaSetDevice(0); cudaGraphExecDestroy(graph_t1); graph_t1 = nullptr; }
        for (auto& g : graph_tv) if (g) { cudaSetDevice(0); cudaGraphExecDestroy(g); g = nullptr; }
        if (graph_draft) { cudaSetDevice(model.draft_device); cudaGraphExecDestroy(graph_draft); graph_draft = nullptr; }
        if (ev_tap) { cudaSetDevice(0); cudaEventDestroy(ev_tap); ev_tap = nullptr; }
        for (auto& b : stage) { if (b.p) cudaFreeHost(b.p); if (b.sent) cudaEventDestroy(b.sent); }
        if (h_stage_res) cudaFreeHost(h_stage_res);
        if (h_stage_xnorm) cudaFreeHost(h_stage_xnorm);
        for (int d = 0; d < model.num_gpus; ++d) ws[d].free_all();
    }

    bool wide_ok(int nseg, const GpuMatrix* const* mats, int T) const {
        if (T > wide_rows) return false;
        for (int i = 0; i < nseg; ++i) if (!mats[i]->packed_q4k()) return false;
        return true;
    }

    // Matrices in 16-row tiles (glimmer_v70.hpp, glimmer_tiles70.hpp) that share the input x: one launch a format for a token
    // or a block of up to 16 rows, a dequant and a cuBLAS GEMM each for a prompt chunk. The caller has cleared the *_valid
    // flags for a new x.
    void project_packed(DeviceWorkspace& w, int nseg, const GpuMatrix* const* mats, float* const* ys, const float* x_f32, int T) {
        const int K = mats[0]->n_in;
        if (T > kMaxDraft && wide_ok(nseg, mats, T)) {
            const void* wp[4];
            int ns[4];
            for (int i = 0; i < nseg; ++i) { wp[i] = mats[i]->d_ptr; ns[i] = mats[i]->n_out; }
            if (!w.f16_perm_valid) {
                v70::to_f16_perm(x_f32, w.x_f16, T * K, w.stream);
                w.nc_f16_valid = false;
                w.f16_perm_valid = true;
            }
            v70::q4k_wide(nseg, wp, ys, ns, w.x_f16, K, T, w.stream);
            return;
        }
        if (T <= kMaxDraft) {
            unsigned done = 0;
            for (int i = 0; i < nseg; ++i) {
                if (done >> i & 1u) continue;
                const void* wp[4];
                float* y[4];
                int ns[4], n = 0;
                for (int j = i; j < nseg; ++j) {
                    if (mats[j]->tiles != mats[i]->tiles) continue;
                    wp[n] = mats[j]->d_ptr;
                    y[n] = ys[j];
                    ns[n++] = mats[j]->n_out;
                    done |= 1u << j;
                }
                if (T == 1 && mats[i]->packed_q4k()) {
                    if (!w.q8_1_valid) {
                        strata::kernels::native_quantize_q8_1(x_f32, w.q8_1, K, 1, w.stream);
                        w.q8_1_valid = true;
                    }
                    v70::q4k_vec(n, wp, y, ns, w.q8_1, K, w.stream);
                    continue;
                }
                if (!w.f16_perm_valid) {
                    v70::to_f16_perm(x_f32, w.x_f16, T * K, w.stream);
                    w.nc_f16_valid = false;
                    w.f16_perm_valid = true;
                }
                if (mats[i]->packed_q4k()) v70::q4k_block(n, wp, y, ns, w.x_f16, K, T, w.stream);
                else tiles70::block(mats[i]->tiles, n, wp, y, ns, w.x_f16, K, T, w.stream);
            }
            return;
        }
        if (!w.nc_f16_valid) {
            kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
            w.nc_f16_valid = true;
            w.f16_perm_valid = false;
        }
        auto* a = reinterpret_cast<__half*>(w.nc_deq_scratch);
        for (int i = 0; i < nseg; ++i) {
            const int N = mats[i]->n_out;
            if (static_cast<size_t>(N) * K > w.nc_deq_elems) throw std::runtime_error("packed weights: dequant scratch too small");
            const bool q4k = mats[i]->packed_q4k();
            if (q4k) v70::q4k_dequant_f16(mats[i]->d_ptr, a, K, N, w.stream);
            else tiles70::dequant_f16(mats[i]->tiles, mats[i]->d_ptr, a, K, N, w.stream);
            const float alpha = q4k ? 1.0f : 1.0f / tiles70::kDequantScale, beta = 0.0f;
            const auto st = cublasGemmEx(w.cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha, a, CUDA_R_16F, K,
                                         w.x_f16, CUDA_R_16F, K, &beta, ys[i], CUDA_R_32F, N,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("packed weights: cublasGemmEx failed");
        }
    }

    // x_f16 holds the next input in the tile kernels' order; every other form of the last input is stale.
    static void perm_ready(DeviceWorkspace& w) {
        w.q8_1_valid = w.nc_img_valid = w.pf_q8_valid = w.nc_bf16_valid = w.nc_fp8_valid = w.nc_f16_valid = false;
        w.f16_perm_valid = true;
    }

    // Matrices that share x together, when all of them are packed (T <= 16, or as wide_ok says). False: nothing done.
    template <int M>
    bool project_shared(DeviceWorkspace& w, const GpuMatrix* const (&mats)[M], float* const (&ys)[M], const float* x_f32, int T, bool ready = false) {
        static_assert(M <= 4);
        if (T > kMaxDraft && !wide_ok(M, mats, T)) return false;
        for (int i = 0; i < M; ++i)
            if (!mats[i]->packed || mats[i]->n_in != mats[0]->n_in) return false;
        if (ready) perm_ready(w);
        else w.q8_1_valid = w.f16_perm_valid = false;
        project_packed(w, M, mats, ys, x_f32, T);
        return true;
    }

    void project(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                 int T, bool reuse_q8_1 = false) {
        if (!reuse_q8_1) {
            w.q8_1_valid = false;
            w.nc_img_valid = false;
            w.pf_q8_valid = false;
            w.nc_bf16_valid = false;
            w.nc_fp8_valid = false;
            w.nc_f16_valid = false; w.f16_perm_valid = false;
        }
        const int K = mat.n_in;
        const int N = mat.n_out;
        if (mat.packed) {
            const GpuMatrix* m = &mat;
            project_packed(w, 1, &m, &y_f32, x_f32, T);
            return;
        }
        if (mat.ggml_type == 0 || mat.ggml_type == 1 || mat.ggml_type == 30) {
            // F32 / F16 / BF16 via cuBLAS
            w.nc_f16_valid = false; w.f16_perm_valid = false;   // the conversions below reuse x_f16
            w.nc_bf16_valid = false;
            const float alpha = 1.0f, beta = 0.0f;
            const void* a_ptr = mat.d_ptr;
            const void* b_ptr = x_f32;
            cudaDataType_t dt_a = ggml_to_cuda_dtype(mat.ggml_type);
            cudaDataType_t dt_b = CUDA_R_32F;
            if (mat.ggml_type == 1) {
                kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                b_ptr = w.x_f16;
                dt_b = CUDA_R_16F;
            } else if (mat.ggml_type == 30) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(
                    x_f32, reinterpret_cast<__nv_bfloat16*>(w.x_f16), T * K);
                b_ptr = w.x_f16;
                dt_b = CUDA_R_16BF;
            }
            auto st = cublasGemmEx(w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, T, K, &alpha,
                         a_ptr, dt_a, K,
                         b_ptr, dt_b, K,
                         &beta, y_f32, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasGemmEx failed status=" + std::to_string(int(st)) +
                                         " type=" + std::to_string(mat.ggml_type) +
                                         " N=" + std::to_string(N) + " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            return;
        }

        auto quantize_q8_chunks = [&](int n_cols) {
            const size_t col_bytes = strata::kernels::native_q8_1_bytes(K, 1);
            for (int t0 = 0; t0 < n_cols; t0 += 8) {
                const int nt = std::min(8, n_cols - t0);
                strata::kernels::native_quantize_q8_1(
                    x_f32 + static_cast<size_t>(t0) * K,
                    static_cast<uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes,
                    K, nt, w.stream);
            }
        };

        // The int8 tensor-core kernels below (tc16::*, dense_i8_tc_mmvq) are compiled for sm_80+ only: on
        // older GPUs their bodies are empty and y is never written, so 4-16 row batches use the MMVQ path.
        if (glimmer_sm80() && T >= 4 && T <= 16 && (mat.ggml_type == 22 || strata::kernels::dense_i8_tc_type_ok(mat.ggml_type))) {
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
            }
            if (mat.ggml_type == 12 &&
                tc16::launch_tc16_q4k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (mat.ggml_type == 13 &&
                tc16::launch_tc16_q5k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (mat.ggml_type == 22 &&
                tc16::launch_tc16_iq2s(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if ((mat.ggml_type == 18 || mat.ggml_type == 21) &&
                tc16::launch_tc16_iq3(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (strata::kernels::dense_i8_tc_type_ok(mat.ggml_type) &&
                strata::kernels::dense_i8_tc_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
        }

        // Prefill T > 16: BF16-TC dequant+cuBLAS is faster than dense_i8_tc_prefill_from_q8 (203ms vs 241ms on 5080)
#ifdef STRATA_RTX30_CUDA
        static const bool force_int8_pf = (std::getenv("GLIMMER_INT8_PREFILL") != nullptr);
        if (force_int8_pf && T > 16 && strata::kernels::dense_i8_tc_type_ok(mat.ggml_type)) {
            const size_t sc_bytes = strata::kernels::dense_i8_tc_prefill_scratch_bytes(
                max_chunk, std::max(model.cfg.n_ff, model.cfg.n_embd * 5));
            if (!w.pf_q8_valid) {
                kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                if (strata::kernels::dense_i8_tc_prefill_quantize_x(
                        reinterpret_cast<const uint16_t*>(w.x_f16), T, K, w.pf_scratch, sc_bytes, w.stream) ==
                    strata::kernels::DenseI8PrefillStatus::Submitted) {
                    w.pf_q8_valid = true;
                }
            }
            if (w.pf_q8_valid) {
                const auto st = strata::kernels::dense_i8_tc_prefill_from_q8(
                    w.pf_scratch, mat.ggml_type, mat.d_ptr, y_f32, T, N, K, N, 0.0f, w.stream);
                if (st == strata::kernels::DenseI8PrefillStatus::Submitted) return;
            }
        }
#endif  // STRATA_RTX30_CUDA (int8 TC prefill is sm_80+; Volta uses the bf16 path)

        if (T > 16) {
            strata::nemochonk::NcQuantType nc_qt = strata::nemochonk::NcQuantType::UNKNOWN;
            if (strata::nemochonk::nc_qtype_from_gguf(mat.ggml_type, nc_qt) &&
                nc_qt != strata::nemochonk::NcQuantType::UNKNOWN) {
                static const bool use_bf16_pf = [] {
                    if (std::getenv("GLIMMER_BF16_PREFILL") != nullptr) return true;
                    int dev = 0; cudaGetDevice(&dev);
                    return !strata::nemochonk::nc_device_has_bf16_tc(dev);  // no FP8 TC below sm80
                }();
                const bool fp8_deq_ok = (mat.ggml_type == 8 || mat.ggml_type == 11 || mat.ggml_type == 12 ||
                                         mat.ggml_type == 13 || mat.ggml_type == 14 || mat.ggml_type == 17 ||
                                         mat.ggml_type == 18 || mat.ggml_type == 21 || mat.ggml_type == 22);
                if (!use_bf16_pf && fp8_deq_ok && (K & 15) == 0 && (N & 15) == 0 &&
                    static_cast<size_t>(N) * K <= w.nc_deq_elems * 2) {
                    auto* a_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w.x_f16);
                    auto* w_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w.nc_deq_scratch);
                    if (!w.nc_fp8_valid) {
                        tc16::k_f32_to_fp8<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, a_fp8, T * K);
                        w.nc_fp8_valid = true;
                    }
                    strata::nemochonk::nc_dequant_to_fp8(nc_qt, static_cast<const uint8_t*>(mat.d_ptr), w_fp8,
                                                         static_cast<int64_t>(N) * K, w.stream);
                    if (tc16::fp8_lt_gemm(w.lt, w.lt_ws, 32 * 1024 * 1024, w_fp8, a_fp8, y_f32, T, N, K, w.stream)) {
                        return;
                    }
                }
                if (static_cast<size_t>(N) * K <= w.nc_deq_elems) {
                    auto* nc_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
                    strata::nemochonk::NcLinearWeight nc_w;
                    nc_w.qtype = nc_qt;
                    nc_w.raw   = static_cast<uint8_t*>(mat.d_ptr);
                    nc_w.N     = N;
                    nc_w.K     = K;
                    if (!glimmer_sm80()) {
                        // Volta / Turing: f16 activations converted once for every matrix that shares this input.
                        if (!w.nc_f16_valid) {
                            kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                            w.nc_f16_valid = true; w.f16_perm_valid = false;
                        }
                        if (strata::nemochonk::nc_kquant_linear_f16a(
                                w.cublas, w.x_f16, nc_w, y_f32, T, reinterpret_cast<__half*>(w.nc_deq_scratch),
                                w.nc_deq_elems, w.stream)) {
                            return;
                        }
                        w.nc_f16_valid = false; w.f16_perm_valid = false;   // x_f16 is shared: the bf16 path below overwrites it
                    }
                    if (!w.nc_bf16_valid) {
                        kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, nc_bf16, T * K);
                        w.nc_bf16_valid = true;
                    }
                    strata::nemochonk::nc_kquant_linear_f32(
                        w.cublas, nc_bf16, nullptr, nc_w, y_f32, T,
                        w.nc_deq_scratch, w.nc_act_img, w.stream, w.nc_deq_elems);
                    return;
                }
            }
        }

        // Decode / verify T <= 16: strata_kernels (8-col MMVQ) for supported IQ/native types
        const bool native_ok = (mat.ggml_type == 2 || mat.ggml_type == 6 || mat.ggml_type == 8 ||
                                mat.ggml_type == 11 || mat.ggml_type == 12 || mat.ggml_type == 13 ||
                                mat.ggml_type == 14 || mat.ggml_type == 19 || mat.ggml_type == 23 ||
                                is_iq_type(mat.ggml_type));
        if (mat.ggml_type == 12 && T >= 2 && T <= 16 && strata::kernels::native_q4_k_v70_fused_enabled()) {
            // Volta verify / short blocks on the fp16 tensor cores: f16 activations converted once per input.
            if (!w.nc_f16_valid) {
                kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                w.nc_f16_valid = true; w.f16_perm_valid = false;
            }
            if (strata::kernels::native_q4_k_v70_tc(mat.d_ptr, w.x_f16, y_f32, K, N, T, w.stream)) return;
            w.nc_f16_valid = false; w.f16_perm_valid = false;
        }
        if (native_ok && T <= 8) {
            if (!w.q8_1_valid) {
                strata::kernels::native_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
            }
            if (is_iq_type(mat.ggml_type)) {
                strata::kernels::iq_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream);
                return;
            }
            if (T == 1) {
                static const bool glm_il = [] {   // GLIMMER_MMVQ_IL=1 to opt in; measured slower than native_mmvq on Volta
                    const char* v = std::getenv("GLIMMER_MMVQ_IL");
                    return v != nullptr && v[0] != '0';
                }();
                if (glm_il && strata::kernels::native_mmvq_il_supported(mat.ggml_type, 1, N)) {
                    strata::kernels::native_mmvq_il(mat.ggml_type, mat.d_ptr, w.q8_1, w.q8_1,
                                                    y_f32, K, N, 1, w.stream);
                    return;
                }
            }
            strata::kernels::native_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream);
            return;
        }
        if (native_ok && T <= 16) {
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
            }
            const size_t col_bytes = strata::kernels::native_q8_1_bytes(K, 1);
            for (int t0 = 0; t0 < T; t0 += 8) {
                const int nt = std::min(8, T - t0);
                const void* qt = static_cast<const uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes;
                float* yt = y_f32 + static_cast<size_t>(t0) * N;
                if (is_iq_type(mat.ggml_type)) {
                    strata::kernels::iq_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
                } else {
                    strata::kernels::native_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
                }
            }
            return;
        }

        // Nemochonk roofline DP4A fallback for all remaining GGUF types (IQ1_S/M, IQ2_XXS/XS, Q2_K, Q4_1, Q5_1, MXFP4)
        strata::nemochonk::NcQuantType nc_qt = strata::nemochonk::NcQuantType::UNKNOWN;
        if (strata::nemochonk::nc_qtype_from_gguf(mat.ggml_type, nc_qt) &&
            nc_qt != strata::nemochonk::NcQuantType::UNKNOWN) {
            auto* nc_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
            strata::nemochonk::NcLinearWeight nc_w;
            nc_w.qtype = nc_qt;
            nc_w.raw   = static_cast<uint8_t*>(mat.d_ptr);
            nc_w.N     = N;
            nc_w.K     = K;
            if (!w.nc_img_valid) {
                w.nc_f16_valid = false; w.f16_perm_valid = false;   // x_f16 now holds the bf16 image
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, nc_bf16, T * K);
                const size_t col_bytes = strata::nemochonk::nc_act_img_col_bytes(K);
                for (int t0 = 0; t0 < T; t0 += 6) {
                    const int nt = std::min(6, T - t0);
                    strata::nemochonk::nc_quant_bf16_to_act_img(
                        nc_bf16 + static_cast<size_t>(t0) * K,
                        w.nc_act_img + static_cast<size_t>(t0) * col_bytes,
                        nt, K, w.stream);
                }
                w.nc_img_valid = true;
            }
            const size_t col_bytes = strata::nemochonk::nc_act_img_col_bytes(K);
            for (int t0 = 0; t0 < T; t0 += 6) {
                const int nt = std::min(6, T - t0);
                strata::nemochonk::nc_kquant_linear_f32(
                    w.cublas,
                    nc_bf16 + static_cast<size_t>(t0) * K,
                    w.nc_act_img + static_cast<size_t>(t0) * col_bytes,
                    nc_w,
                    y_f32 + static_cast<size_t>(t0) * N,
                    nt, w.nc_deq_scratch, w.nc_act_img, w.stream, w.nc_deq_elems);
            }
            return;
        }

        // Slice by 8 tokens (STRATA_VERIFY_MAX_T) fallback
        if (!w.q8_1_valid) {
            quantize_q8_chunks(T);
            w.q8_1_valid = true;
        }
        const size_t col_bytes = strata::kernels::native_q8_1_bytes(K, 1);
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = std::min(8, T - t0);
            const void* qt = static_cast<const uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes;
            float* yt = y_f32 + static_cast<size_t>(t0) * N;
            if (is_iq_type(mat.ggml_type)) {
                strata::kernels::iq_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
            } else {
                strata::kernels::native_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
            }
        }
    }

    // Draft-verify rows (T = 2..16) on Volta: rows share the K/V tiles, scores and values on the tensor cores.
    // gated: also apply the attention gate and leave the result in x_f16, in the tile kernels' order.
    bool split_attention70(DeviceWorkspace& w, const void* ck, const void* cv, bool q8, int T, int sw_win, float scale, bool gated) {
        const auto& cfg = model.cfg;
        if (T < 2 || T > kMaxDraft || cfg.n_head != 32 || cfg.n_kv != 2 || cfg.head_dim != 128 || !glimmer_split70()) return false;
        const int groups = (T + 7) / 8, splits = 40 / groups;   // 80 blocks: one an SM (96 KB of shared memory each)
        const dim3 grid(groups, cfg.n_kv, splits);
        constexpr int kSmem = kernels::split70::smem_bytes(8);
        if (q8) {
            kernels::k_split_attention70<true, 8, 16, true><<<grid, 256, kSmem, w.stream>>>(
                w.q, ck, cv, w.fd_part_o, w.fd_part_ml, w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, scale, splits, w.d_row_depth, w.d_row_mask);
        } else {
            kernels::k_split_attention70<false, 8, 16, true><<<grid, 256, kSmem, w.stream>>>(
                w.q, ck, cv, w.fd_part_o, w.fd_part_ml, w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, scale, splits, w.d_row_depth, w.d_row_mask);
        }
        kernels::k_flash_decode_combine<<<dim3(cfg.n_head, T), kernels::fdec::kDim, 0, w.stream>>>(
            w.fd_part_o, w.fd_part_ml, w.attn_out, cfg.n_head, splits, gated ? w.attn_gate : nullptr, gated ? w.x_f16 : nullptr);
        return true;
    }

    void forward_target_body(int T, bool compute_logits, bool capture_taps) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim = cfg.n_head * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        kernels::k_rmsnorm<<<T, 256, 0, ws[0].stream>>>(
            ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, H, cfg.rms_eps);

        // Tap layer indices (0-based): dflash.target_layers are 1-based [2, 14, 26, 38, 50] -> post-layer 1, 13, 25, 37, 49
        int tap_idx = 0;
        bool x_ready = false;   // x_f16 already holds x_norm for the tile kernels

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const int d = lw.device;
            auto& w = ws[d];

            if (model.num_gpus == 2 && l == model.split_layer) {
                // Pipeline transfer via pinned host staging (safe under Windows WDDM peer=0)
                const size_t bytes = static_cast<size_t>(T) * H * sizeof(float);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_stage_res, ws[0].res, bytes, cudaMemcpyDeviceToHost, ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_stage_xnorm, ws[0].x_norm, bytes, cudaMemcpyDeviceToHost, ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, h_stage_res, bytes, cudaMemcpyHostToDevice, ws[1].stream));
                kernels::k_rmsnorm<<<T, 256, 0, ws[1].stream>>>(
                    ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, H, cfg.rms_eps);
            } else {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            }

            // Q, K, V, Gate (reuse x_norm quantization)
            bool qkvg_done = project_shared<4>(w, {&lw.wq, &lw.wgate, &lw.wk, &lw.wv}, {w.q, w.attn_gate, w.k, w.v}, w.x_norm, T, x_ready);
            if (!qkvg_done && T == 1 && !lw.wq.packed && !lw.wk.packed && !lw.wv.packed && !lw.wgate.packed && lw.wq.ggml_type == 12 && lw.wk.ggml_type == 12 && lw.wv.ggml_type == 12 &&
                lw.wgate.ggml_type == 12 && lw.wk.n_in == H && lw.wv.n_in == H && lw.wgate.n_in == H &&
                strata::kernels::native_q4_k_v70_fused_enabled()) {
                // Volta decode: the four projections of x_norm in one launch.
                strata::kernels::native_quantize_q8_1(w.x_norm, w.q8_1, H, 1, w.stream);
                w.q8_1_valid = true;
                const void* ws4[4] = {lw.wq.d_ptr, lw.wgate.d_ptr, lw.wk.d_ptr, lw.wv.d_ptr};
                float* ys4[4] = {w.q, w.attn_gate, w.k, w.v};
                const int ns4[4] = {lw.wq.n_out, lw.wgate.n_out, lw.wk.n_out, lw.wv.n_out};
                qkvg_done = strata::kernels::native_q4_k_mmvq_v70_multi(4, ws4, ys4, ns4, w.q8_1, H, w.stream);
            }
            if (!qkvg_done) {
                project(w, lw.wq, w.x_norm, w.q, T, false);
                project(w, lw.wk, w.x_norm, w.k, T, true);
                project(w, lw.wv, w.x_norm, w.v, T, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
            }

            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const bool fuse = opt_fuse && T >= 2 && T <= kMaxDraft;   // epilogues write the next matrices' fp16 input
            const bool fuse_wo = fuse && lw.wo.packed;
            bool attn_done = false;
            const int sw_win = use_rope ? std::min(max_ctx, cfg.sliding_window) : 0;
            if (kv_mode == KvMode::Q8_0) {
                kernels::k_qk_norm_rope_kv8<<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k8[l], w.cache_v8[l], w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, sw_win, true,
                    T <= kMaxDraft ? w.d_row_depth : nullptr);

                if (glimmer_wmma70() && T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    kernels::k_prefill_attention70<true><<<dim3((T + kernels::prefill70::kWarps - 1) / kernels::prefill70::kWarps, cfg.n_kv),
                                                         kernels::prefill70::kWarps * 32, kernels::prefill70::kSmemBytes, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, attn_scale);
                } else if (glimmer_sm80() && T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    kernels::k_gqa_flash_tc_prefill_q8<<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
                } else if ((attn_done = split_attention70(w, w.cache_k8[l], w.cache_v8[l], true, T, sw_win, attn_scale, fuse_wo))) {
                } else if (glimmer_flash_decode() && T <= kMaxDraft && cfg.n_head == cfg.n_kv * kernels::fdec::kHeads &&
                           cfg.head_dim == kernels::fdec::kDim) {
                    // 64 key splits for one row; verify blocks have T rows of parallelism already.
                    const int splits = std::max(4, kernels::fdec::kSplits / T);
                    kernels::k_flash_decode_q8_part<<<dim3(cfg.n_kv, splits, T), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.fd_part_o, w.fd_part_ml, w.d_pos,
                        cfg.n_head, cfg.n_kv, sw_win, attn_scale, splits);
                    kernels::k_flash_decode_combine<<<dim3(cfg.n_head, T), kernels::fdec::kDim, 0, w.stream>>>(
                        w.fd_part_o, w.fd_part_ml, w.attn_out, cfg.n_head, splits);
                } else {
                    kernels::k_gqa_attention_q8_w<<<dim3(cfg.n_head, T), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale);
                }
            } else if (kv_mode == KvMode::Q5_0) {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                kernels::k_qk_norm_rope_kvq<true><<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr, ck, cv, w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, sw_win);
                if (glimmer_sm80() && T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    kernels::k_gqa_flash_tc_prefill_kvq<true><<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
                } else {
                    kernels::k_gqa_attention_kvq_w<true><<<dim3(cfg.n_head, T), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale);
                }
            } else if (kv_mode == KvMode::Q4_0) {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                kernels::k_qk_norm_rope_kvq<false><<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr, ck, cv, w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, sw_win);
                if (glimmer_sm80() && T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    kernels::k_gqa_flash_tc_prefill_kvq<false><<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
                } else {
                    kernels::k_gqa_attention_kvq_w<false><<<dim3(cfg.n_head, T), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale);
                }
            } else {
                kernels::k_qk_norm_rope_kv<<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, sw_win, true,
                    T <= kMaxDraft ? w.d_row_depth : nullptr);

                if (glimmer_wmma70() && T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    kernels::k_prefill_attention70<false><<<dim3((T + kernels::prefill70::kWarps - 1) / kernels::prefill70::kWarps, cfg.n_kv),
                                                         kernels::prefill70::kWarps * 32, kernels::prefill70::kSmemBytes, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, sw_win, attn_scale);
                } else if (glimmer_sm80() && T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    kernels::k_gqa_flash_tc_prefill<<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
                } else if (!(attn_done = split_attention70(w, w.cache_k[l], w.cache_v[l], false, T, sw_win, attn_scale, fuse_wo))) {
                    kernels::k_gqa_attention<<<dim3(cfg.n_head, T), 32, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale);
                }
            }

            if (fuse_wo && attn_done) {
                perm_ready(w);
                project(w, lw.wo, w.attn_out, w.branch, T, true);
            } else {
                kernels::k_attn_gate<<<(T * q_dim + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, T * q_dim);
                project(w, lw.wo, w.attn_out, w.branch, T, false);
            }

            kernels::k_residual_rmsnorm<<<T, 1024, 0, w.stream>>>(
                w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm, H, cfg.rms_eps, fuse ? w.x_f16 : nullptr);

            // FFN: gate, up, SwiGLU, down
            bool ffn_done = false, down_ready = false;
            if (T == 1 && lw.wffn_gate.packed_q4k() && lw.wffn_up.packed_q4k()) {
                strata::kernels::native_quantize_q8_1(w.x_norm, w.q8_1, H, 1, w.stream);
                w.q8_1_valid = true;
                v70::q4k_vec_swiglu(lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr, w.q8_1, w.ffn_act, H, I, w.stream);
                ffn_done = true;
            } else if (project_shared<2>(w, {&lw.wffn_gate, &lw.wffn_up}, {w.ffn_g, w.ffn_u}, w.x_norm, T, fuse)) {
                if (fuse && lw.wffn_down.packed) {
                    kernels::k_swiglu_f16_perm<<<(T * I / 4 + 255) / 256, 256, 0, w.stream>>>(w.ffn_g, w.ffn_u, w.x_f16, T * I);
                    down_ready = true;
                } else {
                    kernels::k_swiglu<<<(T * I + 255) / 256, 256, 0, w.stream>>>(w.ffn_g, w.ffn_u, w.ffn_act, T * I);
                }
                ffn_done = true;
            }
            if (!ffn_done && T == 1 && !lw.wffn_gate.packed && !lw.wffn_up.packed && lw.wffn_gate.ggml_type == 12 && lw.wffn_up.ggml_type == 12 &&
                lw.wffn_gate.n_out == I && lw.wffn_up.n_out == I &&
                strata::kernels::native_q4_k_v70_fused_enabled()) {
                // Volta decode: gate and up in one launch, the SwiGLU product written by its epilogue.
                strata::kernels::native_quantize_q8_1(w.x_norm, w.q8_1, H, 1, w.stream);
                w.q8_1_valid = true;
                ffn_done = strata::kernels::native_q4_k_mmvq_v70_swiglu(
                    lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr, w.q8_1, w.ffn_act, H, I, w.stream);
            }
            if (!ffn_done) {
                project(w, lw.wffn_gate, w.x_norm, w.ffn_g, T, false);
                project(w, lw.wffn_up, w.x_norm, w.ffn_u, T, true);
                kernels::k_swiglu<<<(T * I + 255) / 256, 256, 0, w.stream>>>(w.ffn_g, w.ffn_u, w.ffn_act, T * I);
            }
            if (down_ready) perm_ready(w);
            project(w, lw.wffn_down, w.ffn_act, w.branch, T, down_ready);

            const bool last = (l == cfg.n_layers - 1);
            const bool cross = (model.num_gpus == 2 && l + 1 == model.split_layer);
            const float* next_w = last ? model.output_norm.d_ptr
                                       : (cross ? lw.post_ffw_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr);
            kernels::k_residual_rmsnorm<<<T, 1024, 0, w.stream>>>(
                w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm, H, cfg.rms_eps, fuse ? w.x_f16 : nullptr);
            x_ready = fuse && !cross && !strata::kernels::cvec().covers(l);
            if (strata::kernels::cvec().covers(l)) {   // --control-vector-scaled: the layer's output, then the next input again
                strata::kernels::cvec_apply(w.res, l, T, H, nullptr, 0, nullptr, 0, false, w.stream);
                kernels::k_rmsnorm<<<T, 256, 0, w.stream>>>(w.res, next_w, w.x_norm, H, cfg.rms_eps);
            }

            if (capture_taps && model.df_cfg.enabled &&
                tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                (l + 1) == model.df_cfg.target_layers[tap_idx]) {
                auto& tw = ws[model.draft_device];
                if (d == model.draft_device) {
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + tap_idx * H, 5ULL * H * sizeof(float),
                        w.res, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), T,
                        cudaMemcpyDeviceToDevice, w.stream));
                } else {
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap, w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_tap, 0));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + tap_idx * H, 5ULL * H * sizeof(float),
                        w.res, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), T,
                        cudaMemcpyDefault, tw.stream));
                }
                ++tap_idx;
            }
        }

        if (compute_logits) {
            const int td = model.num_gpus - 1;
            auto& w = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            const bool all_logits = (capture_taps && T <= kMaxDraft);
            const int logit_rows = all_logits ? T : 1;
            const float* logit_x = w.x_norm + (all_logits ? 0 : static_cast<size_t>(T - 1) * H);
            project(w, model.output_weight, logit_x, w.logits, logit_rows, false);
            kernels::k_softcap_scale<<<(logit_rows * cfg.vocab_size + 255) / 256, 256, 0, w.stream>>>(
                w.logits, logit_rows * cfg.vocab_size, cfg.logit_scale, cfg.logit_softcap);
        }
    }

    void forward_target_embeddings(const float* emb_f32, int T, int pos0, bool compute_logits, bool capture_taps) {
        if (T >= 2 && T <= kMaxDraft) set_block_shape(nullptr);
        ring_high = std::max<int64_t>(ring_high, static_cast<int64_t>(pos0) + T);
        const int H = model.cfg.n_embd;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, emb_f32,
                                           static_cast<size_t>(T) * H * sizeof(float),
                                           cudaMemcpyHostToDevice, ws[0].stream));
        forward_target_body(T, compute_logits, capture_taps);
    }

    // Pictures of the running request (ImageSpan positions), and the last encoded ones, oldest first.
    std::vector<ImageSpan> spans;
    std::vector<std::pair<std::string, std::shared_ptr<VisionImageResult>>> images;

    std::shared_ptr<VisionImageResult> encoded(const std::string& path) {
        const std::string key = image_key(path);
        auto it = std::find_if(images.begin(), images.end(), [&](const auto& e) { return e.first == key; });
        if (it != images.end()) {
            std::rotate(it, it + 1, images.end());
            return images.back().second;
        }
        auto fresh = std::make_shared<VisionImageResult>();
        std::string err;
        if (!vision || !vision->encode_image_file(path, *fresh, err)) throw std::runtime_error(vision ? err : "no_mmproj");
        if (fresh->proj_dim != model.cfg.n_embd) throw std::runtime_error("the mmproj file is for another model (its rows have " + std::to_string(fresh->proj_dim) + " values)");
        if (images.size() >= 8) images.erase(images.begin());
        images.emplace_back(key, fresh);
        return fresh;
    }

    // The input rows of a prompt chunk: a token's normed embedding, or (id < 0) the row of the picture at that position.
    // With the table on the card only the pictures' rows are written here.
    void prompt_rows(const int32_t* ids, int T, int pos0, float* dst) {
        const size_t H = static_cast<size_t>(model.cfg.n_embd);
        for (int i = 0; i < T;) {
            int e = i;
            if (ids[i] >= 0) {
                while (e < T && ids[e] >= 0) ++e;
                if (d_embd) { i = e; continue; }
                const int n = e - i, per = std::max(64, (n + 7) / 8);
                std::vector<std::thread> pool;
                for (int a = per; a < n; a += per)
                    pool.emplace_back([&, a, i] { model.dequant_embeddings_to_f32(ids + i + a, std::min(per, n - a), dst + (static_cast<size_t>(i) + a) * H); });
                model.dequant_embeddings_to_f32(ids + i, std::min(per, n), dst + static_cast<size_t>(i) * H);
                for (auto& t : pool) t.join();
            } else {
                const int p = pos0 + i;
                const auto s = std::find_if(spans.begin(), spans.end(), [&](const ImageSpan& s) { return p >= s.pos && p < s.pos + s.rows; });
                if (s == spans.end()) throw std::runtime_error("an image row without its image");
                const auto img = encoded(s->path);
                if (img->n_tokens != s->rows) throw std::runtime_error("the image changed while it was read");
                e = std::min(T, s->pos + s->rows - pos0);
                std::memcpy(dst + static_cast<size_t>(i) * H, img->emb.data() + static_cast<size_t>(p - s->pos) * H, static_cast<size_t>(e - i) * H * sizeof(float));
            }
            i = e;
        }
    }

    void forward_target(const int32_t* token_ids, int T, int pos0, bool compute_logits, bool capture_taps,
                        const DraftBlock* shape = nullptr) {
        if (T >= 2 && T <= kMaxDraft) set_block_shape(shape);
        ring_high = std::max<int64_t>(ring_high, static_cast<int64_t>(pos0) + T);
        const int H = model.cfg.n_embd;
        float* emb = h_emb.data();
        Stage* st = nullptr;
        const bool pictures = std::any_of(token_ids, token_ids + T, [](int32_t t) { return t < 0; });
        if (pictures || (T > kMaxDraft && !d_embd)) {
            st = &stage[stage_next];
            stage_next ^= 1;
            GLIMMER_CUDA_CHECK(cudaEventSynchronize(st->sent));
            emb = st->p;
            prompt_rows(token_ids, T, pos0, emb);
        } else if (!d_embd) {
            model.dequant_embeddings_to_f32(token_ids, T, emb);
        }
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        if (d_embd) embed_on_gpu(token_ids, T, ws[0].res, true);
        for (int a = 0; a < T && (st || !d_embd);) {         // the rows made on the host: all, or the pictures' runs
            int b = a;
            if (d_embd) {
                while (a < T && token_ids[a] >= 0) ++a;
                for (b = a; b < T && token_ids[b] < 0;) ++b;
            } else {
                b = T;
            }
            if (b > a) GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res + static_cast<size_t>(a) * H, emb + static_cast<size_t>(a) * H,
                                                          static_cast<size_t>(b - a) * H * sizeof(float), cudaMemcpyHostToDevice, ws[0].stream));
            a = b;
        }
        if (st) GLIMMER_CUDA_CHECK(cudaEventRecord(st->sent, ws[0].stream));

        if (model.num_gpus == 1 && T == 1 && compute_logits && !capture_taps) {
            if (!graph_t1_tried) {
                graph_t1_tried = true;
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(ws[0].stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    forward_target_body(1, true, false);
                    if (cudaStreamEndCapture(ws[0].stream, &g) == cudaSuccess && g) {
                        cudaGraphInstantiate(&graph_t1, g, nullptr, nullptr, 0);
                        cudaGraphDestroy(g);
                    }
                }
                if (graph_t1) {
                    GLIMMER_CUDA_CHECK(cudaGraphLaunch(graph_t1, ws[0].stream));
                    return;
                }
            } else if (graph_t1) {
                GLIMMER_CUDA_CHECK(cudaGraphLaunch(graph_t1, ws[0].stream));
                return;
            }
        }
        if (model.num_gpus == 1 && T >= 2 && T <= kMaxDraft && compute_logits && capture_taps) {
            cudaGraphExec_t& gx = graph_tv[T];
            if (!graph_tv_tried[T]) {
                graph_tv_tried[T] = true;
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(ws[0].stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    forward_target_body(T, true, true);
                    if (cudaStreamEndCapture(ws[0].stream, &g) == cudaSuccess && g) {
                        cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0);
                        cudaGraphDestroy(g);
                    }
                }
            }
            if (gx) {
                GLIMMER_CUDA_CHECK(cudaGraphLaunch(gx, ws[0].stream));
                return;
            }
        }
        forward_target_body(T, compute_logits, capture_taps);
    }

    void ensure_kv_mapped(int needed_tokens) {
        if (!elastic || needed_tokens <= kv_mapped_tokens) return;
        const auto& cfg = model.cfg;
        const size_t row_bytes = (kv_mode == KvMode::Q8_0)
                                     ? static_cast<size_t>(kernels::kv8_stride(cfg.n_kv, cfg.head_dim))
                                 : (kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0)
                                     ? static_cast<size_t>(kernels::kvq_stride(cfg.n_kv, cfg.head_dim, kv_mode == KvMode::Q5_0))
                                     : static_cast<size_t>(cfg.n_kv) * cfg.head_dim * sizeof(__half);
        const int target_tokens = std::min(max_ctx, needed_tokens);
        const size_t need_bytes = static_cast<size_t>(target_tokens) * row_bytes;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            const size_t prev = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            if (!w.vmm_k[l].ensure_mapped(need_bytes) || !w.vmm_v[l].ensure_mapped(need_bytes)) {
                throw std::runtime_error("CUDA VMM elastic KV grow failed on layer " + std::to_string(l));
            }
            const size_t now = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            w.alloc_bytes += (now - prev);
        }
        kv_mapped_tokens = target_tokens;
    }

    int32_t next_token(int row_idx, const SampleOptions& opts, std::mt19937_64& rng) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if (opts.temperature <= 0.0f) {
            kernels::k_argmax<<<1, 256, 0, w.stream>>>(
                w.logits + static_cast<size_t>(row_idx) * model.cfg.vocab_size, w.argmax_ids, model.cfg.vocab_size);
            int32_t tok = 0;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(&tok, w.argmax_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            return tok;
        }
        int32_t tok = 0;
        sample_rows(row_idx, 1, nullptr, opts, rng, &tok);
        return tok;
    }

    // Sample rows [row0, row0 + count) with temperature, top-k, min-p and top-p, in row order and with one draw a row, as
    // sample_from_logits does. tree: only the rows on the path that the sampled tokens take through the draft.
    // The GPU hands over each row's kTopN best logits; a row whose cut lies beyond them is sampled from all its logits.
    void sample_rows(int row0, int count, const DraftBlock* tree, const SampleOptions& opts, std::mt19937_64& rng, int32_t* out) {
        auto& w = ws[model.num_gpus - 1];
        const int vocab = model.cfg.vocab_size;
        const float inv_temp = 1.0f / opts.temperature;
        const float* logits = w.logits + static_cast<size_t>(row0) * vocab;
        const bool has_k = opts.top_k > 0 && opts.top_k < vocab;
        if (!has_k && opts.top_p >= 1.0f) {   // plain temperature (and min-p): the draw itself runs on the GPU
            kernels::k_sample_logits<<<count, 256, 0, w.stream>>>(logits, w.argmax_ids, vocab, inv_temp, opts.min_p, rng());
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(out, w.argmax_ids, count * sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            return;
        }
        constexpr int kN = kernels::kTopN;
        const bool use_list = !has_k || opts.top_k <= kN;
        kernels::DraftCand top[kMaxDraft * kN];
        float z[kMaxDraft] = {};
        if (use_list) {
            kernels::k_topn<<<count, 256, 0, w.stream>>>(logits, w.topn, w.topn_z, vocab, inv_temp, !has_k);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(top, w.topn, sizeof(kernels::DraftCand) * kN * count, cudaMemcpyDeviceToHost, w.stream));
            if (!has_k) GLIMMER_CUDA_CHECK(cudaMemcpyAsync(z, w.topn_z, sizeof(float) * count, cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        }
        std::vector<Cand> cands;
        for (int i = 0; i >= 0 && i < count;) {
            int32_t tok = -1;
            if (use_list) {
                const kernels::DraftCand* c = top + static_cast<size_t>(i) * kN;
                const int n = has_k ? opts.top_k : kN;
                cands.resize(n);
                for (int k = 0; k < n; ++k) cands[k] = {c[k].id, (c[k].score - c[0].score) * inv_temp};
                tok = sample_sorted(cands, has_k ? 0.0 : z[i], has_k, opts, rng);
            }
            if (tok < 0) {
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), logits + static_cast<size_t>(i) * vocab,
                                                   static_cast<size_t>(vocab) * sizeof(float), cudaMemcpyDeviceToHost, w.stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
                tok = sample_from_logits(h_logits.data(), vocab, opts, rng);
            }
            out[i] = tok;
            i = tree ? tree->child(i, tok) : i + 1;
        }
    }

    std::vector<int32_t> verify_tokens_greedy(int count) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        kernels::k_argmax<<<count, 256, 0, w.stream>>>(w.logits, w.argmax_ids, model.cfg.vocab_size);
        std::vector<int32_t> out(count);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(out.data(), w.argmax_ids, count * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return out;
    }

    // The sampled token of each verify row on the accepted path (-1 for the others).
    std::vector<int32_t> verify_tokens_sampled(int count, const DraftBlock& block, const SampleOptions& opts,
                                               std::mt19937_64& rng) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.num_gpus - 1));
        std::vector<int32_t> out(count, -1);
        sample_rows(0, count, &block, opts, rng, out.data());
        return out;
    }

    void ingest_draft_taps(int T, int df_pos0) {
        if (!model.df_cfg.enabled || T <= 0) return;
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        project(w, model.df_fc, w.taps, w.df_ctx, T, false);
        kernels::k_rmsnorm<<<T, 256, 0, w.stream>>>(
            w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, dc.n_embd, dc.rms_eps);

        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos0);
        const int dsw = std::min(max_ctx, dc.sliding_window);
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.wk, w.df_ctx, w.k, T, false);
            project(w, dl.wv, w.df_ctx, w.v, T, T <= 8);
            // Append K (with k_norm + RoPE) and V to draft KV cache (q=nullptr skips dummy Q head work)
            kernels::k_qk_norm_rope_kv<<<dim3(dc.n_kv, T), dc.head_dim / 2, 0, w.stream>>>(
                nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dsw, false);
        }
    }

    std::vector<int32_t> draft_propose(int32_t anchor_id, int df_pos, bool want_scores = false) {
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int M = dc.block_size; // 16
        ring_high = std::max<int64_t>(ring_high, static_cast<int64_t>(df_pos) + M);   // the block's own K/V rows
        const int H = dc.n_embd;
        const int I = dc.n_ff;
        const int dsw = std::min(max_ctx, dc.sliding_window);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        std::vector<int32_t> in_ids(M, dc.mask_id);
        in_ids[0] = anchor_id;
        if (d_embd && model.draft_device == 0) {
            embed_on_gpu(in_ids.data(), M, w.df_x, false);
        } else {
            model.dequant_embeddings_to_f32(in_ids.data(), M, h_emb.data(), false);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_x, h_emb.data(),
                                               static_cast<size_t>(M) * H * sizeof(float),
                                               cudaMemcpyHostToDevice, w.stream));
        }

        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos);
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_kv_len, df_pos + M);

        auto draft_propose_body = [&]() {
            for (int l = 0; l < dc.n_layers; ++l) {
                const auto& dl = model.df_layers[l];
                kernels::k_rmsnorm<<<M, 256, 0, w.stream>>>(w.df_x, dl.attn_norm.d_ptr, w.df_norm, H, dc.rms_eps);
                project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, M, false);
                kernels::k_dflash_conv<<<(M * H + 255) / 256, 256, 0, w.stream>>>(
                    w.df_norm, w.df_delta, dl.attn_conv_base.d_ptr, w.df_prep, M, H, 0);

                project(w, dl.wq, w.df_prep, w.q, M, false);
                project(w, dl.wk, w.df_prep, w.k, M, true);
                project(w, dl.wv, w.df_prep, w.v, M, true);

                kernels::k_qk_norm_rope_kv<<<dim3(dc.n_head + dc.n_kv, M), dc.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                    w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                    dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dsw, false);

                if (M <= kMaxDraft && dc.n_head == 32 && dc.n_kv == 8 && dc.head_dim == 128 && glimmer_split70()) {
                    constexpr int kSp = 8;
                    kernels::k_split_attention70<false, 4, 4, false><<<dim3((M + 15) / 16, dc.n_kv, kSp), 128,
                                                                      kernels::split70::smem_bytes(4), w.stream>>>(
                        w.q, w.df_cache_k[l], w.df_cache_v[l], w.fd_part_o, w.fd_part_ml, w.df_d_kv_len, M,
                        dc.n_head, dc.n_kv, dsw, attn_scale, kSp);
                    kernels::k_flash_decode_combine<<<dim3(dc.n_head, M), kernels::fdec::kDim, 0, w.stream>>>(
                        w.fd_part_o, w.fd_part_ml, w.attn_out, dc.n_head, kSp);
                } else {
                    kernels::k_gqa_attention<<<dim3(dc.n_head, M), 32, 0, w.stream>>>(
                        w.q, w.df_cache_k[l], w.df_cache_v[l], w.attn_out,
                        w.df_d_kv_len, dc.n_head, dc.n_kv, dc.head_dim, dsw, false, attn_scale);
                }

                project(w, dl.wo, w.attn_out, w.branch, M, false);
                kernels::k_dflash_conv<<<(M * H + 255) / 256, 256, 0, w.stream>>>(
                    w.branch, w.df_delta, dl.attn_conv_base.d_ptr, w.df_prep, M, H, 1);
                kernels::k_add<<<(M * H + 255) / 256, 256, 0, w.stream>>>(w.df_x, w.df_prep, M * H);

                // FFN
                kernels::k_rmsnorm<<<M, 256, 0, w.stream>>>(w.df_x, dl.ffn_norm.d_ptr, w.df_norm, H, dc.rms_eps);
                project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, M, false);
                kernels::k_dflash_conv<<<(M * H + 255) / 256, 256, 0, w.stream>>>(
                    w.df_norm, w.df_delta, dl.ffn_conv_base.d_ptr, w.df_prep, M, H, 0);

                project(w, dl.wffn_gate, w.df_prep, w.ffn_g, M, false);
                project(w, dl.wffn_up, w.df_prep, w.ffn_u, M, true);
                kernels::k_swiglu<<<(M * I + 255) / 256, 256, 0, w.stream>>>(w.ffn_g, w.ffn_u, w.ffn_act, M * I);
                project(w, dl.wffn_down, w.ffn_act, w.branch, M, false);

                kernels::k_dflash_conv<<<(M * H + 255) / 256, 256, 0, w.stream>>>(
                    w.branch, w.df_delta, dl.ffn_conv_base.d_ptr, w.df_prep, M, H, 1);
                kernels::k_add<<<(M * H + 255) / 256, 256, 0, w.stream>>>(w.df_x, w.df_prep, M * H);
            }

            // Norm rows 1..15 with DFlash-2's output_norm and score against target output_weight
            kernels::k_rmsnorm<<<15, 256, 0, w.stream>>>(
                w.df_x + H, model.df_output_norm.d_ptr, w.df_norm, H, cfg.rms_eps);
            project(w, model.output_weight, w.df_norm, w.logits, 15, false);
            kernels::k_softcap_scale<<<(15 * cfg.vocab_size + 255) / 256, 256, 0, w.stream>>>(
                w.logits, 15 * cfg.vocab_size, cfg.logit_scale, cfg.logit_softcap);

            kernels::k_topk16<<<15, 256, 0, w.stream>>>(w.logits, w.df_cands, cfg.vocab_size);
            project(w, model.df_sel_hidden, w.df_norm, w.df_gate, 15, false);
        };

        if (!graph_draft_tried) {
            graph_draft_tried = true;
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(w.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                draft_propose_body();
                if (cudaStreamEndCapture(w.stream, &g) == cudaSuccess && g) {
                    cudaGraphInstantiate(&graph_draft, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                }
            }
            if (graph_draft) {
                GLIMMER_CUDA_CHECK(cudaGraphLaunch(graph_draft, w.stream));
            } else {
                draft_propose_body();
            }
        } else if (graph_draft) {
            GLIMMER_CUDA_CHECK(cudaGraphLaunch(graph_draft, w.stream));
        } else {
            draft_propose_body();
        }
        kernels::k_dflash_pairs<<<dim3(32, 15), 256, 0, w.stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
            reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
            w.df_cands, w.df_gate, w.df_scores, anchor_id, dc.selector_rank);
        kernels::k_dflash_choose<<<1, 32, 0, w.stream>>>(w.df_cands, w.df_scores, w.df_ids, anchor_id);

        if (want_scores) {
            h_scores.resize(15 * 256);
            h_cands.resize(15 * 16);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_scores.data(), w.df_scores, sizeof(float) * h_scores.size(), cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_cands.data(), w.df_cands, sizeof(kernels::DraftCand) * h_cands.size(), cudaMemcpyDeviceToHost, w.stream));
        }
        std::vector<int32_t> out(M);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(out.data(), w.df_ids, M * sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return out;
    }
};

GlimmerEngine::GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                             int gpus, int max_context, KvMode kv_mode,
                             bool elastic, int kv_init_tokens,
                             const std::string& mmproj_path, bool mmproj_keep_ram)
    : impl_(std::make_unique<Impl>(target_gguf, draft_gguf, gpus, max_context, kv_mode,
                                   elastic, kv_init_tokens, mmproj_path, mmproj_keep_ram)) {}

GlimmerEngine::~GlimmerEngine() = default;

const GlimmerConfig& GlimmerEngine::config() const { return impl_->model.cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->model.df_cfg; }
size_t GlimmerEngine::device_bytes(int dev) const {
    return impl_->model.vram_bytes[dev] + impl_->ws[dev].alloc_bytes;
}
GlimmerEngine::VramParts GlimmerEngine::vram_parts(int dev) const {
    const auto& m = impl_->model;
    const auto& w = impl_->ws[dev];
    VramParts p;
    p.drafter = m.draft_bytes[dev] + w.df_bytes;
    p.weights = m.vram_bytes[dev] - m.draft_bytes[dev];
    p.kv = w.kv_bytes;
    p.act = w.alloc_bytes - w.kv_bytes - w.df_bytes;
    p.first_layer = dev == 0 ? 0 : m.split_layer;
    p.last_layer = (dev == m.num_gpus - 1 ? m.cfg.n_layers : m.split_layer) - 1;
    return p;
}
std::string GlimmerEngine::load_control_vectors(const CvecOptions& o) {
    const int L = impl_->model.cfg.n_layers, N = impl_->model.cfg.n_embd;
    std::vector<float> data(static_cast<size_t>(L) * N, 0.0f);
    std::vector<bool> have(static_cast<size_t>(L), false);
    for (const auto& [path, scale] : o.files) {
        const strata::GgufFile f(path);
        const auto* arch = f.get("general.architecture");
        if (arch == nullptr || arch->s != "controlvector") throw std::runtime_error(path + ": not a control vector GGUF");
        const auto* hint = f.get("controlvector.model_hint");
        if (hint != nullptr && hint->s != "muse-glimmer")
            std::fprintf(stderr, "[glimmer] %s was made for '%s', not muse-glimmer\n", path.c_str(), hint->s.c_str());
        int found = 0;
        for (const strata::TensorInfo& t : f.tensors()) {
            if (t.name.rfind("direction.", 0) != 0) continue;
            const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
            if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
            if (static_cast<int>(t.type) != 0 || t.elements() != static_cast<uint64_t>(N))
                throw std::runtime_error(path + ": " + t.name + " must be " + std::to_string(N) + " f32");
            std::vector<float> src(static_cast<size_t>(N));
            std::memcpy(src.data(), f.tensor_data(t), src.size() * sizeof(float));
            for (int j = 0; j < N; ++j) {
                if (!std::isfinite(src[j])) throw std::runtime_error(path + ": " + t.name + " has a value that is not finite");
                data[static_cast<size_t>(l) * N + j] += scale * src[j];
            }
            have[static_cast<size_t>(l)] = true;
            ++found;
        }
        if (found == 0) throw std::runtime_error(path + ": no direction.<layer> tensors");
    }
    const int first = std::max(1, o.first), last = (o.last <= 0 || o.last >= L) ? L - 1 : o.last;
    std::vector<float> dir(data.size(), 0.0f), s(static_cast<size_t>(L), 0.0f);
    int steered = 0;
    for (int l = first; l <= last; ++l) {
        if (!have[static_cast<size_t>(l)]) continue;
        const float* d = data.data() + static_cast<size_t>(l) * N;
        double nrm = 0.0;
        for (int j = 0; j < N; ++j) nrm += static_cast<double>(d[j]) * d[j];
        nrm = std::sqrt(nrm);
        if (nrm <= 0.0) continue;
        s[static_cast<size_t>(l)] = o.project ? static_cast<float>(nrm) : 1.0f;
        for (int j = 0; j < N; ++j) dir[static_cast<size_t>(l) * N + j] = o.project ? static_cast<float>(d[j] / nrm) : d[j];
        ++steered;
    }
    if (steered == 0) throw std::runtime_error("the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last));
    std::string err;
    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    if (!strata::kernels::cvec_upload(dir, s, o.project ? 0 : 1, first, last, N, 1, err)) throw std::runtime_error(err);
    for (int d = 1; d < impl_->model.num_gpus; ++d) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(d));
        if (!strata::kernels::cvec_replicate(err)) throw std::runtime_error(err);
    }
    GLIMMER_CUDA_CHECK(cudaSetDevice(0));
    impl_->cached_prompt.clear();
    std::fprintf(stderr, "[glimmer] control vector: %s, layers %d..%d (%d steered)\n", o.project ? "project" : "add", first, last, steered);
    return std::string(o.project ? "project:" : "add:") + std::to_string(first) + "-" + std::to_string(last);
}

void GlimmerEngine::set_cvec(bool on) {
    if (!strata::kernels::cvec().loaded() || strata::kernels::cvec_enabled() == on) return;
    strata::kernels::cvec_set_enabled(on);
    impl_->cached_prompt.clear();   // its K/V rows were computed with the other setting
}

int GlimmerEngine::max_image_tokens() const {
    if (!impl_->vision || !impl_->vision->loaded()) return 0;
    return impl_->vision->max_tokens();
}

bool GlimmerEngine::vision_on_gpu() const { return impl_->vision && impl_->vision->on_gpu(); }

bool GlimmerEngine::has_mmproj() const { return !impl_->mmproj_path.empty(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->mmproj_path; }

bool GlimmerEngine::append_image(const std::string& path, std::vector<int32_t>& ids, std::vector<ImageSpan>& spans, int pos0, std::string& err) const {
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    ImageSpan s;
    s.path = path;
    s.pos = pos0 + static_cast<int>(ids.size());
    if (!impl_->vision->image_tokens(path, s.rows, err)) return false;
    // Ids for the picture's rows, below 0 and made of its content's name, so that the prompt cache compares pictures as it
    // compares text. Four hashes in turn: 120 bits over any four rows.
    const std::string key = image_key(path);
    uint32_t h[4];
    for (uint32_t k = 0; k < 4; ++k) {
        uint64_t x = 0xcbf29ce484222325ULL + 0x9e3779b97f4a7c15ULL * k;
        for (unsigned char c : key) x = (x ^ c) * 0x100000001b3ULL;
        x = (x ^ (x >> 31)) * 0xbf58476d1ce4e5b9ULL;
        h[k] = static_cast<uint32_t>(x >> 34);
    }
    for (int i = 0; i < s.rows; ++i) ids.push_back(-1 - static_cast<int32_t>(h[i & 3]));
    spans.push_back(std::move(s));
    return true;
}

bool GlimmerEngine::encode_and_ingest_image(const std::string& image_path, int pos0,
                                            int& out_tokens, std::string& err) {
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    std::shared_ptr<VisionImageResult> img;
    try {
        img = impl_->encoded(image_path);
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
    const VisionImageResult& res = *img;
    if (pos0 + res.n_tokens > impl_->max_ctx) {
        err = "the image does not fit in the context";
        return false;
    }
    ingest_embeddings(res.emb.data(), res.n_tokens, pos0);
    out_tokens = res.n_tokens;
    return true;
}

void GlimmerEngine::prefill_tokens(const int32_t* token_ids, int T, int pos0) {
    if (T <= 0 || !token_ids) return;
    if (pos0 + T > impl_->max_ctx) {
        throw std::runtime_error("prefill_tokens exceeds max_context");
    }
    impl_->cached_prompt.clear();
    impl_->ensure_kv_mapped(pos0 + T);
    for (int off = 0; off < T; off += impl_->max_chunk) {
        const int chunk = std::min(impl_->max_chunk, T - off);
        impl_->forward_target(token_ids + off, chunk, pos0 + off, false, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
    }
}

void GlimmerEngine::ingest_embeddings(const float* emb_f32, int T, int pos0) {
    if (T <= 0 || !emb_f32) return;
    if (pos0 + T > impl_->max_ctx) {
        throw std::runtime_error("ingest_embeddings exceeds max_context");
    }
    impl_->cached_prompt.clear();
    impl_->ensure_kv_mapped(pos0 + T);
    for (int off = 0; off < T; off += impl_->max_chunk) {
        const int chunk = std::min(impl_->max_chunk, T - off);
        impl_->forward_target_embeddings(
            emb_f32 + static_cast<size_t>(off) * impl_->model.cfg.n_embd,
            chunk, pos0 + off, false, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
    }
}

std::vector<int32_t> GlimmerEngine::generate(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override, const std::vector<ImageSpan>& images,
    const std::function<void(int, int, int, double)>& on_prompt) {

    const double t_start = now_sec();
    const auto& cfg = impl_->model.cfg;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    const int start_pos = (pos0_override >= 0) ? pos0_override : 0;
    if (n_prompt <= 0 || start_pos + n_prompt + max_tokens > impl_->max_ctx) {
        throw std::runtime_error("Prompt + max_tokens exceeds max_context");
    }
    impl_->ensure_kv_mapped(start_pos + n_prompt + max_tokens);
    double swap_s = 0.0;
    if (impl_->slots.on() && reuse_prefix && pos0_override < 0) {
        const bool cv = strata::kernels::cvec().loaded() ? opts.cvec : strata::kernels::cvec_enabled();
        impl_->switch_conversation(prompt_ids, cv);
        swap_s = now_sec() - t_start;
        if (strata::kernels::cvec().loaded()) strata::kernels::cvec_set_enabled(opts.cvec);   // the caches match it now, or are not used
    }
    set_cvec(opts.cvec);
    impl_->spans = images;

    int cached = 0;
    if (pos0_override < 0 && reuse_prefix && !impl_->cached_prompt.empty()) {
        const int lim = std::min(n_prompt - 1, static_cast<int>(impl_->cached_prompt.size()));
        while (cached < lim && impl_->cached_prompt[cached] == prompt_ids[cached]) ++cached;
        // Rows that left the sliding-window rings cannot be read again: start over from 0.
        if (!impl_->ring_holds(cached)) cached = 0;
    }
    if (pos0_override < 0) {
        impl_->cached_prompt.clear();   // set again when this request ends; an exception on the way leaves no stale prefix
        impl_->live_prompt = n_prompt;
        if (cached == 0) impl_->ring_high = 0;
    }

    stats = RunStats{};
    stats.swap_s = swap_s;
    stats.prompt_tokens = n_prompt;
    stats.cached_tokens = cached;
    const double t_setup_done = now_sec();
    stats.setup_s = t_setup_done - t_start;

    // Prefill remaining prompt tokens in chunks of max_chunk (computing logits only on the last token)
    const bool use_dflash = impl_->model.df_cfg.enabled;
    const bool prof = (std::getenv("GLIMMER_PROFILE") != nullptr);
    const int draft_win = use_dflash ? impl_->model.df_cfg.sliding_window : 0;
    const int draft_keep = draft_win > 0 && draft_win < impl_->max_ctx ? kernels::swa_ring(draft_win) : impl_->max_ctx;
    double prof_pp_target_s = 0.0, prof_pp_taps_s = 0.0;
    int pos = (pos0_override >= 0) ? pos0_override : cached;
    int last_T = 0;
    if (on_prompt) on_prompt(cached, n_prompt, cached, 0.0);
    for (int off = (pos0_override >= 0 ? 0 : cached); off < n_prompt; off += impl_->max_chunk) {
        const int chunk = std::min(impl_->max_chunk, n_prompt - off);
        last_T = chunk;
        const bool is_last = (off + chunk == n_prompt);
        // The drafter reads a window only: rows that will have left its ring by the prompt's end are not worth writing.
        const bool taps = use_dflash && pos + chunk > start_pos + n_prompt - draft_keep;
        const double tp0 = prof ? now_sec() : 0.0;
        impl_->forward_target(prompt_ids.data() + off, chunk, pos, is_last, taps);
        if (prof) {
            cudaSetDevice(impl_->model.num_gpus - 1);
            cudaStreamSynchronize(impl_->ws[impl_->model.num_gpus - 1].stream);
        }
        const double tp1 = prof ? now_sec() : 0.0;
        if (taps) impl_->ingest_draft_taps(chunk, pos);
        if (prof && taps) {
            cudaSetDevice(impl_->model.draft_device);
            cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
        }
        const double tp2 = prof ? now_sec() : 0.0;
        prof_pp_target_s += (tp1 - tp0);
        prof_pp_taps_s += (tp2 - tp1);
        pos += chunk;
        if (on_prompt) {
            // The kernels are only queued so far: wait for them, or the position reported would run ahead of the GPU.
            cudaSetDevice(impl_->model.num_gpus - 1);
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(impl_->ws[impl_->model.num_gpus - 1].stream));
            on_prompt(off + chunk, n_prompt, cached, (now_sec() - t_setup_done) * 1000.0);
        }
    }

    std::mt19937_64 rng(opts.seed ? opts.seed : 42ULL);
    const int last_logit_row = (use_dflash && last_T > 0 && last_T <= Impl::kMaxDraft) ? (last_T - 1) : 0;
    int32_t tok = impl_->next_token(last_logit_row, opts, rng);

    const double t_pp_done = now_sec();
    stats.pp_s = t_pp_done - t_setup_done;
    if (prof) {
        std::fprintf(stderr, "[PROFILE] pp_target=%.2fms pp_taps=%.2fms pp_total=%.2fms\n",
                     prof_pp_target_s * 1000.0, prof_pp_taps_s * 1000.0, stats.pp_s * 1000.0);
    }

    std::vector<int32_t> generated;
    generated.reserve(max_tokens);
    generated.push_back(tok);
    stats.rounds = 1;

    if (on_delta && !on_delta({tok})) {
        if (pos0_override < 0) impl_->cached_prompt = prompt_ids;   // tok itself has no K/V row yet
        stats.generated_tokens = static_cast<int>(generated.size());
        stats.wall_s = now_sec() - t_start;
        return generated;
    }

    const double t_dec_start = now_sec();
    double prof_draft_s = 0.0, prof_target_s = 0.0, prof_taps_s = 0.0;
    if (use_dflash) {
        const int B = std::max(2, std::min(impl_->verify_rows, impl_->model.df_cfg.block_size));
        const bool tree = impl_->tree_ok();
        std::vector<int32_t> draft_ids;
        int32_t cand_ids[15 * 16];
        if (impl_->copy_min > 0) {
            impl_->copier.reset(prompt_ids);
            impl_->copier.push(tok);
        }
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos + B <= impl_->max_ctx) {
            const double t0 = prof ? now_sec() : 0.0;
            DraftBlock block;
            int copied = 0;
            if (impl_->copy_min > 0) copied = impl_->copier.propose(B, impl_->copy_min, draft_ids);
            if (copied) {
                block.chain(draft_ids, B);
            } else {
                draft_ids = impl_->draft_propose(tok, pos, tree);
                if (tree) {
                    for (int i = 0; i < 15 * 16; ++i) cand_ids[i] = impl_->h_cands[i].id;
                    build_tree(block, tok, cand_ids, impl_->h_scores.data(), B, impl_->tree_tau, impl_->tree_keep);
                } else {
                    block.chain(draft_ids, B);
                }
            }
            const double t1 = prof ? now_sec() : 0.0;
            impl_->forward_target(block.ids, B, pos, true, true, &block);
            auto verified = (opts.temperature <= 0.0f)
                                ? impl_->verify_tokens_greedy(B)
                                : impl_->verify_tokens_sampled(B, block, opts, rng);
            const double t2 = prof ? now_sec() : 0.0;

            int path[DraftBlock::kMax] = {0}, accepted = 0;
            for (int c = 0; (c = block.child(c, verified[c])) >= 0;) path[++accepted] = c;
            if (path[accepted] != accepted) impl_->compact_path(path, accepted + 1);
            const int commit_n = accepted + 1; // draft[1..accepted] + verified[accepted]
            impl_->ingest_draft_taps(commit_n, pos);
            if (prof) {
                cudaSetDevice(impl_->model.draft_device);
                cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
                const double t3 = now_sec();
                prof_draft_s += (t1 - t0);
                prof_target_s += (t2 - t1);
                prof_taps_s += (t3 - t2);
            }
            pos += commit_n;

            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                int32_t t = verified[path[i]];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                }
                if (impl_->copy_min > 0) impl_->copier.push(t);
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else {
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id) {
            impl_->forward_target(&tok, 1, pos, true, false);
            ++pos;
            tok = impl_->next_token(0, opts, rng);
            generated.push_back(tok);
            ++stats.rounds;
            if (on_delta && !on_delta({tok})) break;
        }
    }
    const double t_end = now_sec();
    stats.decode_s = t_end - t_dec_start;
    stats.wall_s = t_end - t_start;
    stats.generated_tokens = static_cast<int>(generated.size());
    stats.tok_s = (stats.generated_tokens > 1 && stats.decode_s > 0.0)
                      ? static_cast<double>(stats.generated_tokens - 1) / stats.decode_s
                      : 0.0;

    if (prof && stats.rounds > 1) {
        const int r = stats.rounds - 1;
        std::fprintf(stderr, "[PROFILE] rounds=%d avg_draft=%.2fms avg_target_t16=%.2fms avg_taps=%.2fms\n",
                     r, prof_draft_s * 1000.0 / r, prof_target_s * 1000.0 / r, prof_taps_s * 1000.0 / r);
    }

    if (pos0_override < 0) {   // after an image the positions are not those of these ids
        impl_->cached_prompt = prompt_ids;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
    }
    return generated;
}

} // namespace strata::glimmer
