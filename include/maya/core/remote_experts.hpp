#pragma once

#include "maya/core/expert_cache.hpp"
#include "maya/core/expert_source.hpp"
#include "maya/core/glm_helper_link.hpp"
#include "maya/core/graph.hpp"
#include "maya/kernels/exl3.hpp"
#include "maya/kernels/glm_fast.hpp"
#include "maya/kernels/glm_hip_mailbox.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace maya::core {

/// GLM helper-owned experts. UMA aliases pinned RAM; discrete helpers cache in
/// their own VRAM. Neither backend changes the legacy Qwen RemoteExperts path.
class GlmExpertHelper {
public:
    GlmExpertHelper() = default;
    ~GlmExpertHelper();
    GlmExpertHelper(const GlmExpertHelper&) = delete;
    GlmExpertHelper& operator=(const GlmExpertHelper&) = delete;
    /// exl3: the experts are an EXL3 pack's (compute_exl3): the helper stream's EXL3 scratch is made here, before
    /// reserve() measures the free VRAM
    bool open(int device, int n_embd, int n_ff,
              const std::vector<std::pair<void*, size_t>>& regions, std::string& err, bool exl3 = false,
              int lead_device = -1);
    bool reserve(int keys, size_t requested_bytes, std::string& err);
    bool insert(int key, const uint8_t* host, size_t bytes, size_t stride, std::string& err);
    bool replace(int out, int in, const uint8_t* host, std::string& err);
    struct Swap { uint32_t gain; int in, out; };
    std::vector<Swap> swaps(const std::vector<uint32_t>& usage, const std::vector<int>& primary,
                            int experts_per_layer, int max_swaps) const;
    const std::vector<uint8_t>& owners() const { return owned_; }
    bool owns(int key) const { return !owned_.empty() && owned_[(size_t) key] != 0; }
    bool integrated() const { return integrated_; }
    bool zero_copy() const { return zero_copy_; }   // the selected call path (an integrated helper's default)
    bool profiling() const { return prof_; }         // MAYA_GLM_PROF read at open
    size_t available() const { return capacity_ - used_; }
    size_t used() const { return used_; }
    bool compute(int gu_type, int d_type, size_t down_off, float limit, int ne,
                 const int* keys, const float* weights, const float* x,
                 float* out, std::string& err);
    /// The same for an EXL3 pack's experts (lay: their layer's blob layout; open(..., exl3 = true)): the F32 input
    /// through exl3::moe_gate_up / moe_down on the helper's device - its decode kernels are exl3.cu's choice for it
    /// (MAYA_GLM_EXL3_DECODE<n>).  A launch that failed there (exl3::launch_errors) fails the call.
    bool compute_exl3(const maya::kernels::exl3::ExpertLayout& lay, float limit, int ne,
                      const int* keys, const float* weights, const float* x,
                      float* out, std::string& err);
    /// compute / compute_exl3 in two halves, for a caller with work of its own meanwhile (MAYA_GLM_HELPER_OVERLAP):
    /// enqueue copies the input and the plan up and queues the kernels and the result's copy into out - out must stay
    /// untouched until wait returns (mapped pinned memory: the copy runs while the caller works) - and wait finishes
    /// the call (the stream, the EXL3 launch check, the profile).  One call at a time: wait before the next enqueue
    /// and before replace() - each refuses while a call or a replacement holds the helper (pending()).  A failed
    /// enqueue leaves nothing to wait for; a failed wait leaves out undefined.  The hold ends only once the helper's
    /// stream has been synchronized: if even that fails it stays until close().
    bool enqueue(int gu_type, int d_type, size_t down_off, float limit, int ne,
                 const int* keys, const float* weights, const float* x,
                 float* out, std::string& err);
    bool enqueue_exl3(const maya::kernels::exl3::ExpertLayout& lay, float limit, int ne,
                      const int* keys, const float* weights, const float* x,
                      float* out, std::string& err);
    bool wait(std::string& err);
    /// A verify window's layer in one call (a linked helper whose program has it - glm_helper_link.hpp kComputeWin):
    /// T tokens (<= win_cap()), token t with ne[t] experts (0: none), its keys and weights at keys / w + 8 t in its
    /// route's order, its input row x[t].  win_post sends the call, win_wait waits for it and copies each token's
    /// sum into out[t] (tokens with ne[t] == 0: left alone) - compute()'s result for that token, bit for bit (the
    /// same kernels; every token's arithmetic its own).  One call at a time, as enqueue / wait.
    int win_cap() const {
        if (link_) return ctl_ != nullptr && (ctl_->caps & hlink::kCapWin) ? hlink::kWinTokens : 0;
        return win_z_ != nullptr ? hlink::kWinTokens : 0;
    }
    /// (kCapOwn: this helper program takes an expert by key - a prompt's and a fetch's)
    bool holds_by_key() const { return link_ && ctl_ != nullptr && (ctl_->caps & hlink::kCapOwn) != 0; }
    /// (kCapStaged and MAYA_GLM_HELPER_STAGED=1: a prompt's RAM-tier experts, the ones the lead would stage onto its
    /// GPU, go to the helper instead - each named in the call by its tier address)
    bool pf_staged() const {
        return hlink::staged_on() && link_ && ctl_ != nullptr && (ctl_->caps & hlink::kCapStaged) != 0;
    }
    bool win_post(int gu_type, int d_type, size_t down_off, float limit, int T, const int* ne, const int* keys,
                  const float* w, const float* const* x, std::string& err);
    bool win_wait(int T, const int* ne, float* const* out, std::string& err);
    /// helper program: whether this device has the window call (an integrated AMD device's zero-copy path), and the
    /// call itself over the header and rows the lead wrote (gpu_ms: with MAYA_GLM_PROF, the launches' time)
    bool win_ready() const { return win_z_ != nullptr; }
    bool win_run(int gu_type, int d_type, size_t down_off, float limit, const hlink::WinCall& c, const float* x,
                 float* out, std::string& err);
    bool pending() const { return pending_.load(std::memory_order_acquire); }
    /// the last waited call's GPU time (its stages' events, ms) with MAYA_GLM_PROF, else -1
    double last_gpu_ms() const { return last_gpu_ms_; }
    void close();
    int device() const { return device_; }
    /// MAYA_GLM_EXPERT_HELPER=link: the helper in a second program (glm_helper_link.hpp) - the device number the
    /// lead passes to open() for it, and whether this helper is one
    static constexpr int kLinkDevice = 99;
    bool linked() const { return link_; }

    /// The prompt exchange of a linked helper (glm_helper_link.hpp PfLayout): a prompt chunk's MoE layer computes the
    /// experts the helper owns there - only the chunk's rows cross, never an expert.  Lead side: pf_cap() tokens a
    /// chunk at most (0: none), the exchange's arrays in this process (pf_out_dev: out as this GPU reads it),
    /// pf_post sends the layer (keys/cnts/rtok/pos/rw/x filled), pf_wait waits for out.  pf_post's form (PfForm): the
    /// experts by address, by key, or by either - an address with kStagedAddr set is read by the helper from the tier
    /// for this call.
    int pf_cap() const { return pf_cap_; }
    bool pf_ready() const { return (link_ || pf_local_) && pf_cap_ > 0; }
    bool pf_local() const { return pf_local_; }
    /// MAYA_GLM_LINK_PF_ROWS16: the exchange's x and out are 16-bit rows - the lead asked at kOpen (Ctl::c bit 2), the
    /// helper answered kCapRows16, and a lead that asked and got no answer stopped with a line.  Both sides.
    bool pf_rows16() const { return pf_rows_ == hlink::PfRows::F16; }
    bool pf_out_fp16() const {
        if (!pf_local_) return pf_rows16();
        static const bool on = [] {
            const char* v = std::getenv("MAYA_GLM_PF_OUT_FP16");
            return v == nullptr || std::atoi(v) != 0;
        }();
        return on;
    }
    bool pf_x_quant() const {
        if (!pf_local_) return false;
        static const bool on = [] {
            const char* v = std::getenv("MAYA_GLM_PF_X_QUANT");
            return v == nullptr || std::atoi(v) != 0;
        }();
        return on;
    }
    bool in_tier(const void* p, size_t bytes) const {
        if (link_) return hlink::in_shared(p, bytes);
        for (const auto& r : regions_) {
            const uintptr_t off = (uintptr_t) p - (uintptr_t) r.host;
            if ((uintptr_t) p >= (uintptr_t) r.host && off <= r.bytes && bytes <= r.bytes - off) return true;
        }
        return false;
    }
    bool pf_pair_ok(int gu, int d) const {   // (the helper has a prompt product for a layer of these expert types)
        if (pf_local_) return pf_mode(gu, d) >= 0;
        return link_ && ctl_ != nullptr && gu >= 0 && gu < 64 && d >= 0 && d < 64 &&
               hlink::pf_pair_mode(ctl_->pf_types[gu], ctl_->pf_types[d]) >= 0;
    }
    int pf_type_bits(int t) const;                  // helper side: kOpen's answer for a type
    int pf_mode(int gu_type, int d_type) const;     // helper side: hlink::pf_pair_mode of the two
    /// (an EXL3 pack) whether the linked helper's prompt products cover EXL3 experts (kOpen's answer)
    bool pf_x3_ok() const { return link_ && ctl_ != nullptr && ctl_->x3_pf != 0; }
    bool pf_type_ok(int t) const { return link_ && ctl_ != nullptr && t >= 0 && t < 64 && ctl_->pf_types[t] != 0; }
    // slot 0: the whole exchange (chunks up to pf_cap() tokens); slots 1 / 2: two halves of up to pf_slot_cap() tokens
    // each (glm_helper_link.hpp pf_slot_layout), for the staggered prompt pipeline's two chunk halves
    int pf_slot_cap() const { return pf_cap_ / 2; }
    float* pf_x(int slot = 0) const { return (float*) pf_at(slot, &hlink::PfLayout::x, pf_); }
    const float* pf_out(int slot = 0) const { return (const float*) pf_at(slot, &hlink::PfLayout::out, pf_); }
    const float* pf_out_dev(int slot = 0) const {
        return (const float*) pf_at(slot, &hlink::PfLayout::out, pf_local_ ? pf_lead_dev_ : pf_dev_);
    }
    /// Lead side after a call: the helper's weighted sum - the exchange's out rows of slot, bytes of them - as this
    /// GPU reads it, on stream s: the exchange's own rows where its runtime mapped it for the GPU (pf_out_dev), else
    /// a copy into this GPU's memory made on s first (a runtime that registers no existing memory: the SYCL port's
    /// lead).  nullptr when that copy did not go.
    const float* pf_out_rows(int slot, size_t bytes, cudaStream_t s);
    int32_t* pf_pos(int slot = 0) const { return (int32_t*) pf_at(slot, &hlink::PfLayout::pos, pf_); }
    float* pf_rw(int slot = 0) const { return (float*) pf_at(slot, &hlink::PfLayout::rw, pf_); }
    int32_t* pf_rtok(int slot = 0) const { return (int32_t*) pf_at(slot, &hlink::PfLayout::rtok, pf_); }
    uint64_t* pf_ptrs(int slot = 0) const { return (uint64_t*) pf_at(slot, &hlink::PfLayout::keys, pf_); }   // (lead addresses)
    int32_t* pf_cnts(int slot = 0) const { return (int32_t*) pf_at(slot, &hlink::PfLayout::cnts, pf_); }
    bool pf_post(int gu_type, int d_type, size_t down_off, float limit, bool dsa, int T, int K, int n, int rows, int r0,
                 std::string& err, int slot = 0,
                 const maya::kernels::exl3::ExpertLayout* xl = nullptr, hlink::PfForm form = hlink::PfForm::Addresses);
    bool pf_wait(std::string& err, double* helper_ms = nullptr);
    bool pf_run_local(int gu_type, int d_type, size_t down_off, float limit, bool dsa, int T, int K, int n, int rows,
                      int r0, const uint8_t* const* blobs, std::string& err, int slot = 0,
                      double* helper_ms = nullptr);
    /// Lead side (kFetch, kCapOwn): the bytes of the n experts the helper owns (keys), each copied into dst[i] - out of
    /// the helper's VRAM into the call's stage, then a host copy - for a prompt that takes a helper-owned expert no host
    /// tier holds.  One call at a time, as replace().
    bool fetch(const int* keys, int n, uint8_t* const* dst, std::string& err);
    /// Helper program: the bytes of expert `key` as this helper holds them, at the address its GPU reads them at (a
    /// discrete card's VRAM copy, an APU's mapped tier), their size in bytes - nullptr, and why in err, when it holds
    /// no such expert (a prompt by key, a fetch).
    const uint8_t* held(int key, size_t& bytes, std::string& err) const;
    /// Helper side (the helper program): the exchange mapped here (registered with this GPU), then one layer's call.
    /// rows: the form its x and out were laid out in (PfRows::F16 with MAYA_GLM_LINK_PF_ROWS16 on the lead).
    bool pf_attach(uint8_t* host, size_t bytes, int cap_tokens, hlink::PfRows rows, std::string& err);
    /// blobs: the n experts' blobs in this process (the helper program translated the lead's addresses); any expert
    /// of the shared tier, owned for decode or not (an APU reads it in place).  The lead's pf_post(PfForm::Keys)
    /// names each expert by its key instead, and the helper program passes the bytes it holds itself (kCapOwn).
    /// staged: the same n experts' bytes in the LEAD's tier for the ones the call names by address (PfForm::
    /// KeysAndAddresses: MAYA_GLM_HELPER_STAGED) - nullptr for an expert named by key; a discrete card reads each into
    /// its scratch (pf_staged_alloc), a matrix on the stream that runs its product.
    bool pf_run(int gu_type, int d_type, size_t down_off, float limit, bool dsa, int T, int K, int n, int rows, int r0,
                const uint8_t* const* blobs, std::string& err, int slot = 0, const uint8_t* const* staged = nullptr);
    /// helper program (a HIP build, a discrete card): the scratch a prompt's tier experts are read into - a slot a
    /// stream, each large enough for any expert's larger matrix - made at kOpen, before its expert cache is sized;
    /// false, and why in err, when the card could not hold one slot
    bool pf_staged_alloc(std::string& err);
    int pf_staged_slots() const { return pf_staged_slots_; }
    /// the rows of a prompt's window (MAYA_GLM_LINK_PF_WIN, default 8192; 24576 in-process) and the VRAM its scratch
    /// takes (q8 x, gate/up, q8 h, the rows' out, the bounds' indices, and with 16-bit rows the widened x)
    int pf_window_rows() const;
    size_t pf_scratch_need(int rows) const;
    /// with 16-bit rows, what the prompt path takes in VRAM beyond the 32-bit form's (the widened x, the sum's float
    /// buffer); 0 with 32-bit rows.  The helper program hands it to set_prompt_hold before the expert cache is sized
    size_t pf_rows16_need() const;
    void set_prompt_hold(size_t bytes) { prompt_hold_ = bytes; }
    /// helper program: the same for an EXL3 pack's experts (lay: the layer's blob layout) - each expert's rows
    /// through the prompt path's EXL3 lane (the weights decoded once, FP16 GEMMs)
    bool pf_run_x3(const maya::kernels::exl3::ExpertLayout& lay, float limit, int T, int K, int n, int rows,
                   int r0, const uint8_t* const* blobs, std::string& err, int slot = 0);
    /// helper program: pf_run_x3's scratch and BLAS handle made now (kOpen of an EXL3 pack) rather than at the first
    /// prompt call - the first prompt then waits on no allocation
    bool pf_x3_init(std::string& err);

    /// Direct GPU-to-GPU coherent peer mailbox + 42-layer peer HIP graph (HIP integrated helper only).
    bool peer_open(int lead_dev, const std::vector<maya::kernels::glm_hip_mb::PeerLayerDesc>& layers, std::string& err);
    void peer_open_draft(const maya::kernels::glm_hip_mb::PeerLayerDesc& draft_layer);
    bool peer_launch(int T, uint32_t base_seq, std::string& err);
    bool peer_launch_draft(uint32_t seq, std::string& err);
    void peer_sync();
    void peer_abort();
    bool peer_ready() const { return peer_mb_host_ != nullptr && !peer_layers_.empty(); }
    bool peer_draft_ready() const { return peer_mb_host_ != nullptr && peer_draft_ready_; }
    int peer_layer_count() const { return (int) peer_layers_.size(); }
    maya::kernels::glm_hip_mb::PeerMailbox* peer_mb_host() const { return peer_mb_host_; }
    maya::kernels::glm_hip_mb::PeerMailbox* peer_mb_lead() const { return peer_mb_lead_; }
    void fill_dev_ptrs(std::vector<unsigned long long>& out) const {
        out.assign(slots_.size(), 0ull);
        for (size_t k = 0; k < slots_.size(); ++k)
            if (owned_[k] != 0) out[k] = (unsigned long long) slots_[k].device;
    }

private:
    bool start(const maya::kernels::exl3::ExpertLayout* xl, int gu_type, int d_type, size_t down_off, float limit,
               int ne, const int* keys, const float* weights, const float* x, float* out, std::string& err);
    bool finish(std::string& err, bool split);
    // the call enqueued and not yet waited for
    struct Pending {
        bool exl3 = false;
        int x3_errors = 0, ne = 0;
        size_t bytes = 0;
        float* out = nullptr;
        std::chrono::steady_clock::time_point t0{}, t1{};   // the enqueue's start and end
    };
    Pending pend_;
    // the linked helper (a second program): its control block, its process, the last request's sequence
    bool link_ = false;
    bool link_tier_ = false;   // the helper program maps this process's tier (the regions open_link handed it): it reads an expert there by address
    hlink::Ctl* ctl_ = nullptr;
    int ctl_fd_ = -1, child_ = -1;
    uint32_t seq_ = 0;
    bool open_link(int n_embd, int n_ff, const std::vector<std::pair<void*, size_t>>& regions, std::string& err,
                   bool exl3 = false);
    bool link_post(std::string& err);            // sends the request the control block holds
    bool link_wait(std::string& err);            // waits for its answer (status 0) or the program's end
    void close_link_prompt();
    void close_link();
    // the prompt exchange: its host mapping (pf_), as this process's GPU sees it (pf_dev_), its layout and fd
    uint8_t* pf_ = nullptr;
    uint8_t* pf_at(int slot, size_t hlink::PfLayout::*field, uint8_t* base) const {
        size_t b = 0;
        const hlink::PfLayout L = hlink::pf_slot_layout((size_t) pf_cap_, (size_t) n_embd_, slot, &b, pf_rows_);
        return base + b + L.*field;
    }
    uint8_t* pf_dev_ = nullptr;
    uint8_t* pf_lead_dev_ = nullptr;
    bool pf_local_ = false;
    int lead_device_ = -1;
    uint8_t* pf_out_stage_ = nullptr;   // pf_out_rows' copy of the out rows, for a GPU its runtime did not map the exchange for
    size_t pf_out_bytes_ = 0;
    hlink::PfLayout pf_lay_{0, 0, hlink::PfRows::F32};
    hlink::PfRows pf_rows_ = hlink::PfRows::F32;
    size_t pf_bytes_ = 0;
    int pf_cap_ = 0, pf_fd_ = -1;
    bool pf_registered_ = false;
    // in-process async window call state
    int win_pend_T_ = 0, win_pend_experts_ = 0, win_pend_distinct_ = 0, win_pend_way_ = 0;
    size_t win_pend_bytes_ = 0;
    int win_pend_ne_[hlink::kWinTokens] = {};
    bool win_pend_launched_ = false;
    // in-process async prompt call state (persistent worker thread so lead + helper overlap cleanly)
    struct PfLocalJob {
        int gu_type = 0, d_type = 0;
        size_t down_off = 0;
        float limit = 0.0f;
        bool dsa = false;
        int T = 0, K = 0, n = 0, rows = 0, r0 = 0, slot = 0;
        std::vector<const uint8_t*> blobs;
    };
    std::mutex pf_mtx_;
    std::condition_variable pf_cv_;
    std::thread pf_thr_;
    PfLocalJob pf_job_;
    bool pf_thr_stop_ = false;
    bool pf_job_pending_ = false;
    bool pf_job_done_ = false;
    bool pf_job_ok_ = true;
    std::string pf_job_err_;
    double pf_local_ms_ = 0.0;
    void pf_worker_loop();
    void pf_worker_stop();
    // helper side: the prompt scratch (rows a window at most), the window bounds (mapped), the MMQ context
    void* pf_scratch_ = nullptr;
    size_t pf_scratch_bytes_ = 0;
    size_t prompt_hold_ = 0;   // (added to the cache's headroom: pf_rows16_need)
    int pf_win_ = 0;
    int32_t* pf_bnd_h_ = nullptr;
    int32_t* pf_bnd_d_ = nullptr;
    void* pf_mq_ = nullptr;
    // ... and a prompt expert's read from the mapped tier (MAYA_GLM_HELPER_STAGED): a slot a stream, a matrix copied
    // into it on that stream right before its product
    void* pf_staged_ = nullptr;
    size_t pf_staged_bytes_ = 0;
    int pf_staged_slots_ = 0;
    // ... and the fused expert kernel's (pf_run): the chunk's rounded input, a window's rounded H and its tiles; the
    // experts' places in the shared tier (mapped, beside the bounds)
    void* pf_fx_ = nullptr;
    int pf_fx_T_ = 0;
    float* pf_out_vram_ = nullptr;
    int pf_out_vram_T_ = 0;
    uint64_t* pf_off_h_ = nullptr;
    uint64_t* pf_off_d_ = nullptr;
    void* pf_x3_blas_ = nullptr;      // (pf_run_x3) its BLAS handle, FP16 scratch and rows window
    void* pf_x3_scratch_ = nullptr;
    int pf_x3_win_ = 0;
    std::atomic<bool> pending_{false};   // a call (enqueue .. wait) or a replace holds the stream and the buffers
    double last_gpu_ms_ = -1.0;
    struct Region { const uint8_t* host; uint8_t* mapped; size_t bytes; };
    std::vector<Region> regions_;
    struct Slot { uint8_t* host = nullptr; uint8_t* device = nullptr; size_t bytes = 0; };
    std::vector<Slot> slots_;
    std::vector<uint8_t> owned_;
    bool integrated_ = false;
    uint8_t* pool_ = nullptr;
    size_t capacity_ = 0, used_ = 0;
    int device_ = -1, n_embd_ = 0, n_ff_ = 0;
    cudaStream_t stream_ = nullptr;
    uint8_t* arena_ = nullptr;
    float *x_ = nullptr, *out_ = nullptr;
    void *xq_ = nullptr, *hq_ = nullptr;
    maya::kernels::glmf::MoeDev plan_;
    // an integrated (UMA) helper: the input, the plan and the result in mapped pinned memory the kernels use in place
    // - four copies fewer a call (MAYA_GLM_HELPER_ZEROCOPY=0: the copies)
    bool zero_copy_ = false;
    uint8_t* zc_host_ = nullptr;      // [x | out | plan pointers | plan weights], host side
    float *x_h_ = nullptr, *out_h_ = nullptr;
    unsigned long long* plan_ptr_h_ = nullptr;
    float* plan_w_h_ = nullptr;
    float *x_z_ = nullptr, *out_z_ = nullptr;   // the same, as the helper's device sees them
    maya::kernels::glmf::MoeDev zplan_;
    // the window call (win_run): kWinTokens tokens' [x | out | plan pointers | plan weights] in mapped pinned memory
    // (host side, and as the device sees it), their activation and h quants in device memory
    uint8_t* win_h_ = nullptr;
    uint8_t* win_z_ = nullptr;
    uint8_t* win_q_ = nullptr;
    unsigned long long win_calls_ = 0, win_tokens_ = 0, win_experts_ = 0, win_distinct_ = 0, win_bytes_ = 0;
    // win_run's shared experts unpacked once (MoeDev::mt_dedup; MAYA_GLM_WIN_ONCE auto / 1 / 0): per window size, the
    // calls with a shared expert are timed both ways in turn and the faster way stays - the same bits either way
    struct WinOnce {
        int choice = -1;                 // -1 measuring, 0 per token, 1 once
        int n[2] = {0, 0};               // calls measured per way
        double blk_ms[2][8] = {};        // ... their time and expert-tokens, in blocks of 32 calls
        double blk_ex[2][8] = {};
    };
    WinOnce win_once_[5];
    int win_once_mode_ = -1;
    unsigned long long win_once_calls_ = 0;
    double win_ms_ = 0, win_post_ms_ = 0;
    std::chrono::steady_clock::time_point win_t0_{};
    // Direct GPU-to-GPU coherent peer mailbox + per-T 42-layer peer HIP graphs
    maya::kernels::glm_hip_mb::PeerMailbox* peer_mb_host_ = nullptr;
    maya::kernels::glm_hip_mb::PeerMailbox* peer_mb_lead_ = nullptr;
    maya::kernels::glm_hip_mb::PeerMailbox* peer_mb_hlp_ = nullptr;
    cudaStream_t peer_stream_ = nullptr;
    uint32_t* peer_base_seq_d_ = nullptr;
    uint64_t* peer_plan_ptr_d_ = nullptr;
    float* peer_plan_w_d_ = nullptr;
    uint8_t* peer_xq_d_ = nullptr;
    uint8_t* peer_hq_d_ = nullptr;
    float* peer_out_d_ = nullptr;
    int* peer_skip_d_ = nullptr;
    std::vector<maya::kernels::glm_hip_mb::PeerLayerDesc> peer_layers_;
    maya::kernels::glm_hip_mb::PeerLayerDesc peer_draft_layer_{};
    bool peer_draft_ready_ = false;
    CapturedGraph peer_graph_[maya::kernels::glm_hip_mb::kMaxTok + 1];
    CapturedGraph peer_draft_graph_;
    bool peer_graph_failed_ = false;
    bool peer_in_flight_ = false;
    void peer_close();

    // MAYA_GLM_PROF: each call's host time and its stages' GPU time, summed; printed when the helper closes
    bool prof_ = false;
    cudaEvent_t ev_[6] = {};
    unsigned long long calls_ = 0, experts_ = 0, bytes_ = 0, split_calls_ = 0;
    double enqueue_ms_ = 0, wait_ms_ = 0, out_ms_ = 0, stage_ms_[5] = {};   // (out: the zero-copy result's host copy)
    double beside_ms_ = 0;   // split calls: the time between enqueue's end and wait's start (the caller's own work)
    // MAYA_GLM_PROF, a linked helper: the calls of each second of the steady clock, one line a second when it ends
    unsigned long long prof_sec_ = 0, sec_calls_ = 0;
    double sec_block_ms_ = 0, sec_wait_ms_ = 0;
};

/// A static, profile-filled expert tier on another CUDA device. CUDA0 keeps all
/// dense weights and state; results return through the existing pinned CPU rows.
class RemoteExperts {
public:
    RemoteExperts() = default;
    ~RemoteExperts();
    RemoteExperts(const RemoteExperts&) = delete;
    RemoteExperts& operator=(const RemoteExperts&) = delete;

    /// Initialise the device before the host expert arena registers
    /// tens of GiB of portable mapped memory with CUDA.
    static bool preflight(int device, double& free_gib, std::string& err, bool allow_dev0 = false);
    bool open(int device, int slots, int64_t layers, int64_t experts,
              const std::vector<std::pair<int32_t, int32_t>>& ranked,
              const ExpertCache& primary, ExpertSource& source,
              std::vector<uint8_t>& claimed, std::string& err);
    void close();

    /// `kind` is the primary verifier's classification (-1 = CPU candidate),
    /// or null on the one-token path. Entries already served on CUDA0 are excluded.
    bool begin(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok,
               int64_t k, const int32_t* kind, const int32_t* primary_res,
               std::string& err);
    bool owns(int64_t index) const { return owned_[(size_t) index] != 0; }
    bool finish(float* out, std::string& err);
    int64_t resident() const { return cache_.resident(); }
    int64_t computed() const { return computed_; }
    int64_t launched_layers() const { return launched_layers_; }
    double gib() const { return cache_.gib(); }
    uint64_t returned_bytes() const { return returned_bytes_; }
    uint64_t full_row_bytes() const { return full_row_bytes_; }
    /// host time spent in begin() (staging + launches) and in finish() (waiting for this GPU), cumulative
    double ms_begin() const { return ms_begin_; }
    double ms_wait() const { return ms_wait_; }

private:
    int device_ = -1;
    int64_t n_expert_ = 0;
    int32_t groups_ = 0;
    int64_t computed_ = 0;
    int64_t launched_layers_ = 0;
    uint64_t returned_bytes_ = 0;
    uint64_t full_row_bytes_ = 0;
    double ms_begin_ = 0, ms_wait_ = 0;
    ExpertCache cache_;
    cudaStream_t stream_ = nullptr;
    float* h_x_ = nullptr;
    float* h_out_ = nullptr;
    void* h_meta_ = nullptr;
    float* d_x_ = nullptr;
    float* z_x_ = nullptr;     ///< h_x_ as the helper GPU sees it (zero-copy: no input copy per layer)
    float* z_out_ = nullptr;   ///< h_out_ as the helper GPU sees it (zero-copy: no result copy)
    bool zero_copy_ = false;
    float* d_out_ = nullptr;
    uint8_t* d_q8_ = nullptr;
    float* d_scales_ = nullptr;
    void* d_scratch_ = nullptr;
    void* d_meta_ = nullptr;  ///< one contiguous upload of grouped indices, instead of five small copies
    int32_t* d_start_ = nullptr;
    int32_t* d_dst_ = nullptr;
    int32_t* d_tok_ = nullptr;
    int32_t* d_count_ = nullptr;
    unsigned long long* d_ptr_ = nullptr;
    std::vector<uint8_t> owned_;
    std::vector<uint8_t> layers_present_;
    std::vector<int32_t> group_of_, group_id_;
    std::vector<int32_t> start_, dst_, tok_, original_row_;
    std::vector<unsigned long long> ptr_;
};

} // namespace maya::core
