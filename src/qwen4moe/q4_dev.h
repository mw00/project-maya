// Project Maya - qwen4moe
//
// q4_dev.h - the device-neutral face of the GPU backends (docs/qwen4moe/GPU_DESIGN.md, sections 3.1, 3.2, 3.8 and
// 3.10). The schedule of a step (q4_dev_forward.cpp) is written once, against q4_dev_ops: devices, memory, copies,
// events and graphs, plus one method per kernel family of the design's section 4, each taking that family's argument
// struct (src/qwen4moe/gpu/q4a_*.h). The CUDA/HIP implementation is gpu/q4g_backend.cu over the device contexts of
// gpu/q4g_ctx.h (q4g_ops_base implements every method here except the kernel families); the SYCL one is
// sycl/q4s_backend.cpp over sycl/q4s_ctx.h (q4s_ops_base); the Metal one metal/q4m_backend.cpp over metal/q4m_ctx.h
// (q4m_ops_base). Every method is declared up front, so the work packages of
// the design's section 8 add kernel bodies and launchers without editing this header.
//
// Host code only: no CUDA, HIP or SYCL type appears here, and the argument structs are only named, so the file builds
// with the host compiler in q4_core as well as in every GPU compilation that includes it.

#pragma once

#include "q4_kv_config.h"
#include "q4_backend.h"   // q4::backend, q4::model, q4::error
#include "q4_gpu_caps.h"  // q4_gpu_caps, MAYA_Q4_GPU_SCALE, MAYA_Q4_GPU_N_SM_OVERRIDE

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// The argument structs of the kernel families (plain structs, design 4.0 and 4.14), defined by their packages:
struct q4a_mm;      // gpu/q4a_mm.h (G2): GEMV, GEMM, and the decoders' test launcher (decode_rows)
struct q4a_norm;    // gpu/q4a_norm.h (G5): RMSNorm and its variants, RoPE inside the norm
struct q4a_rope;    // gpu/q4a_norm.h (G5): a rotation without a norm (name chosen by G1; G5 defines it)
struct q4a_elem;    // gpu/q4a_norm.h (G5): elementwise kernels (swiglu, ...) (name chosen by G1; G5 defines it)
struct q4a_steer;   // gpu/q4a_norm.h: the refusal-direction projection of a residual write (--ablate)
struct q4a_hc;      // gpu/q4a_hc.h (G6)
struct q4a_router;  // gpu/q4a_moe.h (G7), fixed in design 4.7
struct q4a_moe;     // gpu/q4a_moe.h (G7)
struct q4a_attn;    // gpu/q4a_attn.h (G8): attention, merge
struct q4a_attn_prep;  // gpu/q4a_attn.h (G8): attention prep
struct q4a_qsa;     // gpu/q4a_attn.h (G8): indexer pools, scores, top-k
struct q4a_gdn;     // gpu/q4a_gdn.h (G9)
struct q4a_ple;     // gpu/q4a_ple.h (G10)
struct q4a_head;    // gpu/q4a_head.h (G11): embedding, MTP input, draft pick
struct q4a_selftest;  // gpu/q4a_selftest.h (G0): the self-test kernels of the portability layer

// Where an allocation lives.
enum class q4_mem : uint8_t {
    device,       // device memory
    host_pinned,  // page-locked host memory (step records, logits slots, upload staging)
    host_mapped,  // host memory the device reads directly (an integrated GPU's weights that do not fit, the RAM tier)
    host_registered,  // CUDA device alias of a registered host allocation, for streaming KV only
};

// What the host knows about one device. The fields up to dot_i8 are the design's (3.1); the ones after are G1's.
struct q4_dev_info {
    int         index = 0;
    std::string backend, name, arch;  // "cuda" / "hip" / "sycl" / "metal" / "emu"; "sm_70", "gfx1151", "bmg_g21",
                                      // "apple9", "emu32"
    std::string pci;                  // "0000:01:00.0" when reported by runtime, else empty
    int         warp = 32, n_cu = 0;  // the sub-group width the kernels were built for (checked by the probe)
    uint64_t    mem_total = 0, mem_free = 0, max_alloc = 0;  // max_alloc: 4 GiB on Arc A, 2 GiB when not reported
    bool        integrated = false;                          // APU: host memory is device memory (sun)
    bool        mma_f16 = false, mma_bf16 = false, dot_i8 = false;  // what the fast paths may use
    bool        graphs  = false;  // graph_begin / graph_end / graph_launch work; otherwise steps run eagerly (6.3)
    uint64_t    lds_max = 0;      // group-local memory a work-group may use, bytes
    int         cc          = 0;  // CUDA compute capability major * 10 + minor (0 off CUDA)
    uint64_t    smem_per_sm = 0;  // max shared memory per SM / CU, bytes
    uint64_t    smem_optin  = 0;  // max opt-in shared memory per work-group, bytes
    uint64_t    l2_bytes    = 0;  // L2 / LLC / MALL cache size, bytes (0 when unknown)
    double      measured_bw_gbps = 0.0;  // measured streaming read bandwidth in GB/s (heterogeneous multi-GPU; 0 when unmeasured)
    uint32_t    clock_khz        = 0;    // core boost clock in kHz (0 when unknown)
    q4_gpu_caps caps{};           // unified device capabilities and scaling switches
};

// The queue a call is ordered on: each device has two, in-order (CUDA/HIP streams, SYCL in-order queues).
enum : int {
    q4_queue_compute = 0,  // the step: record copy, kernels, logits copy
    q4_queue_copy    = 1,  // weight uploads and expert-tier copies
    q4_n_queues      = 2,
};

struct q4_launch {
    int dev   = 0;
    int queue = 0;  // q4_queue_compute or q4_queue_copy
};

// Every operation of a GPU backend. A device error throws q4::error naming the call, the code and (for a kernel
// family) the family. Copies, fills, kernels, event records and waits are asynchronous and ordered within their queue;
// the host learns that they are done through an event (event_done, q4_dev_wait). One thread drives an object.
class q4_dev_ops {
  public:
    virtual ~q4_dev_ops() = default;

    // ---- devices
    virtual int         n_devices() const = 0;
    virtual q4_dev_info info(int dev) const = 0;

    // ---- memory (throws q4::error when the device is out of memory or bytes passes info().max_alloc)
    virtual void * alloc(int dev, size_t bytes, q4_mem kind)  = 0;
    // nullptr: nothing. Work queued before the call that still uses p finishes first (CUDA and HIP free memory only
    // then; the SYCL context waits for every queue).
    virtual void   release(int dev, void * p, q4_mem kind)    = 0;

    // Original allocation for DMA to a registered mapping, whose GPU alias can differ.
    virtual void * mapped_host_base(void * mapping) const { return mapping; }

    // ---- copies, any direction between device, pinned and mapped memory. A copy from or to pageable host memory
    // (any host address that alloc did not return) is synchronous: when it returns, the source may be reused and the
    // destination holds the bytes.
    virtual void copy(const q4_launch & l, void * dst, const void * src, size_t n) = 0;
    // Between two devices: after the work queued so far on the source device's compute queue, by peer access when
    // the pair has it, else staged through host memory; the destination device's compute queue waits for the copy
    // (an event inside the call), so the work queued there afterwards sees the bytes. Not while either compute queue
    // is being captured into a graph (throws q4::error): a split step copies between its devices' graphs.
    virtual void copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) = 0;
    // memset (seq_clear zeroes a state); into pageable host memory: synchronous, as copy
    virtual void fill(const q4_launch & l, void * dst, int byte, size_t n) = 0;

    // ---- events: small integer handles, valid until event_free
    virtual int  event_record(const q4_launch & l)          = 0;  // done when everything queued before it is done
    virtual void event_wait(const q4_launch & l, int ev)    = 0;  // the queue waits for ev (device-side wait)
    virtual bool event_done(int ev)                          = 0;  // host poll, never blocks
    virtual void event_free(int ev)                          = 0;  // an unknown handle is ignored
    virtual void sync(const q4_launch & l)                   = 0;  // the host waits until the queue is empty

    // ---- graphs (info().graphs): capture the calls queued on l between begin and end, replay them later
    virtual void graph_begin(const q4_launch & l)            = 0;
    virtual int  graph_end(const q4_launch & l)              = 0;
    virtual void graph_launch(const q4_launch & l, int graph) = 0;
    virtual void graph_free(int graph)                       = 0;  // an unknown handle is ignored

    // ---- kernel families (design section 4; Q4_DEV_FAMILIES below lists them with their argument structs)
    virtual void mm(const q4_launch & l, const q4a_mm & a)             = 0;  // 4.2, 4.3: GEMV (T <= 8) or GEMM
    virtual void quant_q8(const q4_launch & l, const q4a_mm & a)       = 0;  // 4.2: int8 blocks of x (q4k_gemv_q8)
    virtual void norm(const q4_launch & l, const q4a_norm & a)         = 0;  // 4.4 (with the RoPE of 4.5)
    virtual void rope(const q4_launch & l, const q4a_rope & a)         = 0;  // 4.5
    virtual void elem(const q4_launch & l, const q4a_elem & a)         = 0;  // G5: swiglu and other elementwise ops
    virtual void steer(const q4_launch & l, const q4a_steer & a)       = 0;  // --ablate: y -= s (y . dir) dir per row
    virtual void hc_up_mix(const q4_launch & l, const q4a_hc & a)      = 0;  // 4.6 step 3
    virtual void hc_combine(const q4_launch & l, const q4a_hc & a)     = 0;  // 4.6
    virtual void router(const q4_launch & l, const q4a_router & a)     = 0;  // 4.7
    virtual void moe_count(const q4_launch & l, const q4a_moe & a)     = 0;  // 4.7 prefill: tokens per expert
    virtual void moe_scan(const q4_launch & l, const q4a_moe & a)      = 0;  // 4.7 prefill: offsets and tiles
    virtual void moe_fill(const q4_launch & l, const q4a_moe & a)      = 0;  // 4.7 prefill: slot lists
    virtual void moe_up(const q4_launch & l, const q4a_moe & a)        = 0;  // 4.7
    virtual void moe_down(const q4_launch & l, const q4a_moe & a)      = 0;  // 4.7
    virtual void attn_prep(const q4_launch & l, const q4a_attn_prep & a) = 0;  // 4.8.2
    virtual void qsa_pool(const q4_launch & l, const q4a_qsa & a)      = 0;  // 4.8.3
    virtual void qsa_score(const q4_launch & l, const q4a_qsa & a)     = 0;  // 4.8.5
    virtual void qsa_topk(const q4_launch & l, const q4a_qsa & a)      = 0;  // 4.8.6
    virtual void attn(const q4_launch & l, const q4a_attn & a)         = 0;  // 4.8.7
    virtual void attn_merge(const q4_launch & l, const q4a_attn & a)   = 0;  // 4.8.7
    virtual void gdn_conv(const q4_launch & l, const q4a_gdn & a)      = 0;  // 4.9
    virtual void gdn_prep(const q4_launch & l, const q4a_gdn & a)      = 0;  // 4.9
    virtual void gdn_scan(const q4_launch & l, const q4a_gdn & a)      = 0;  // 4.9
    virtual void gdn_wy(const q4_launch & l, const q4a_gdn & a)        = 0;  // 4.9 (fast prefill)
    virtual void gdn_out(const q4_launch & l, const q4a_gdn & a)       = 0;  // 4.9
    virtual void ple_gate(const q4_launch & l, const q4a_ple & a)      = 0;  // 4.10
    virtual void ple_conv(const q4_launch & l, const q4a_ple & a)      = 0;  // 4.10
    virtual void embed(const q4_launch & l, const q4a_head & a)        = 0;  // 4.13: token rows, hc copies
    virtual void mtp_in(const q4_launch & l, const q4a_head & a)       = 0;  // 4.11
    virtual void draft_pick(const q4_launch & l, const q4a_head & a)   = 0;  // 4.11
    // Optional HIP multi-GPU fast path: exact IEEE FP32 argmax + finite check over `n_rows` logit rows (`n_vocab`
    // floats each), writing int32 token IDs (-1 if any float in that row is NaN or +/-inf) to `out_dev`.
    virtual bool argmax_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t n_vocab,
                             void * scratch, int32_t * out_dev) {
        (void) l;
        (void) logits;
        (void) n_rows;
        (void) n_vocab;
        (void) scratch;
        (void) out_dev;
        return false;
    }
    // Optional: the top k (1 .. Q4A_ROW_K) of each of `n_rows` logits rows (`n_vocab` floats each) by (logit
    // descending, id ascending), as q4a_top entries at out_dev[r * (Q4A_ROW_K + 1) + j], j < k; entry Q4A_ROW_K of a
    // row holds v = 1 when the row has a NaN or an infinity, else 0. scratch: q4k_row_top_scratch_bytes(n_rows),
    // out_dev: q4k_row_top_out_bytes(n_rows). false: not offered (the caller copies the rows instead).
    virtual bool top_rows(const q4_launch & l, const float * logits, int32_t n_rows, int32_t n_vocab, int32_t k,
                          void * scratch, void * out_dev) {
        (void) l;
        (void) logits;
        (void) n_rows;
        (void) n_vocab;
        (void) k;
        (void) scratch;
        (void) out_dev;
        return false;
    }
    virtual void decode_rows(const q4_launch & l, const q4a_mm & a)    = 0;  // 4.1 (tests): whole rows of a.w into a.y
    virtual void selftest(const q4_launch & l, const q4a_selftest & a) = 0;  // G0 (tests): gpu/q4k_selftest.h
};

// The kernel families of q4_dev_ops with their argument structs, for code that must name every one of them (a test
// double that stubs them, a forwarding wrapper): #define X(name, arg) ..., then Q4_DEV_FAMILIES(X). A class that
// implements q4_dev_ops through this list cannot be instantiated if the list misses a family.
#define Q4_DEV_FAMILIES(X) \
    X(mm, q4a_mm)          \
    X(quant_q8, q4a_mm)    \
    X(norm, q4a_norm)      \
    X(rope, q4a_rope)      \
    X(elem, q4a_elem)      \
    X(steer, q4a_steer)    \
    X(hc_up_mix, q4a_hc)   \
    X(hc_combine, q4a_hc)  \
    X(router, q4a_router)  \
    X(moe_count, q4a_moe)  \
    X(moe_scan, q4a_moe)   \
    X(moe_fill, q4a_moe)   \
    X(moe_up, q4a_moe)     \
    X(moe_down, q4a_moe)   \
    X(attn_prep, q4a_attn_prep) \
    X(qsa_pool, q4a_qsa)   \
    X(qsa_score, q4a_qsa)  \
    X(qsa_topk, q4a_qsa)   \
    X(attn, q4a_attn)      \
    X(attn_merge, q4a_attn) \
    X(gdn_conv, q4a_gdn)   \
    X(gdn_prep, q4a_gdn)   \
    X(gdn_scan, q4a_gdn)   \
    X(gdn_wy, q4a_gdn)     \
    X(gdn_out, q4a_gdn)    \
    X(ple_gate, q4a_ple)   \
    X(ple_conv, q4a_ple)   \
    X(embed, q4a_head)     \
    X(mtp_in, q4a_head)    \
    X(draft_pick, q4a_head) \
    X(decode_rows, q4a_mm) \
    X(selftest, q4a_selftest)

// The host's wait for an event (design 3.8): spin about 50 us, yield between polls up to 2 ms, then sleep about
// 250 us between polls (on Windows through a high-resolution waitable timer, since Sleep() rounds up to the 15.6 ms
// timer tick), so no two polls are more than about a millisecond apart (HIP on Windows releases queued launches only
// when the host queries). q4_dev_step.cpp.
void q4_dev_wait(q4_dev_ops & ops, int ev);

// A bump allocator over chunks from q4_dev_ops::alloc (design 3.2): the persistent arena (KV pages, state slots,
// restore points: taken once, at start) and the per-step scratch arena (reset at every step). After reset() the same
// sequence of take() calls returns the same addresses, so a captured graph sees stable buffers. A request larger than
// the chunk size gets a chunk of its own. One thread uses an arena.
class q4_arena {
  public:
    q4_arena(q4_dev_ops & ops, int dev, q4_mem kind, uint64_t chunk_bytes = 256ull << 20) :
        ops_(ops), dev_(dev), kind_(kind), chunk_bytes_(chunk_bytes) {
        if (chunk_bytes_ == 0) {
            throw q4::error("q4_arena: the chunk size must be above zero");
        }
    }

    // Never throws: after a device fault (a sticky CUDA error, an asynchronous SYCL one) release reports the fault
    // again, and the chunks are then left to the runtime's teardown.
    ~q4_arena() {
        for (chunk & c : chunks_) {
            try {
                ops_.release(dev_, c.p, kind_);
            } catch (...) {
            }
        }
    }

    q4_arena(const q4_arena &)             = delete;
    q4_arena & operator=(const q4_arena &) = delete;

    // `bytes` at an address aligned to `align` (a power of two, at most 4096); never nullptr (throws q4::error)
    void * take(uint64_t bytes, uint64_t align = 256) {
        if (align == 0 || (align & (align - 1)) != 0 || align > 4096) {
            throw q4::error("q4_arena: the alignment must be a power of two up to 4096");
        }
        const uint64_t want = bytes == 0 ? 1 : bytes;
        for (; cur_ < chunks_.size(); ++cur_) {
            chunk &        c    = chunks_[cur_];
            const uint64_t base = (uint64_t) (uintptr_t) c.p;  // aligned as an address, as a new chunk is below
            const uint64_t off  = ((base + c.used + align - 1) & ~(align - 1)) - base;
            if (off <= c.size && want <= c.size - off) {
                c.used = off + want;
                return c.p + off;
            }
        }
        // a new chunk: room for the request at any alignment of the chunk's base
        const uint64_t size = want + align > chunk_bytes_ ? want + align : chunk_bytes_;
        chunk          c;
        c.p    = static_cast<uint8_t *>(ops_.alloc(dev_, (size_t) size, kind_));
        c.size = size;
        const uint64_t off = ((uint64_t) (uintptr_t) c.p + align - 1) / align * align - (uint64_t) (uintptr_t) c.p;
        c.used = off + want;
        chunks_.push_back(c);
        cur_ = chunks_.size() - 1;
        return c.p + off;
    }

    // every chunk empty again (kept)
    void reset() {
        for (chunk & c : chunks_) {
            c.used = 0;
        }
        cur_ = 0;
    }

    uint64_t used() const {  // bytes handed out since the last reset, alignment padding included
        uint64_t n = 0;
        for (const chunk & c : chunks_) {
            n += c.used;
        }
        return n;
    }

    uint64_t reserved() const {  // bytes the chunks hold
        uint64_t n = 0;
        for (const chunk & c : chunks_) {
            n += c.size;
        }
        return n;
    }

    size_t n_chunks() const { return chunks_.size(); }

  private:
    struct chunk {
        uint8_t * p    = nullptr;
        uint64_t  size = 0, used = 0;
    };

    q4_dev_ops &       ops_;
    int                dev_;
    q4_mem             kind_;
    uint64_t           chunk_bytes_;
    std::vector<chunk> chunks_;
    size_t             cur_ = 0;
};

namespace q4 {

// The GPU backend's options (design 3.10). q4_backend.h has only make_cpu_backend; these are declared here until its
// owner adds them there.
struct gpu_backend_options {
    std::vector<int>   devices;                       // empty: every device of the built backend
    std::vector<float> split;                         // layer split proportions per device (empty: by free memory)
    std::vector<int>   layer_counts;                  // exact layer count per device (empty: auto or split)
    int64_t            n_ctx        = 4096;           // inputs a sequence may hold
    int32_t            n_seq_max    = 4;
    uint32_t           n_ubatch     = 512;            // inputs per step at most
    std::string        kv_type      = "f16";          // "f16", "q8", "f32"
    bool               mtp          = false;          // MTP block alongside (draft())
    bool               repeatable   = false;          // canonical paths only (5.3)
    int                prefill      = -1;             // batched prompt steps (4.7): -1 = with the fast paths, off
                                                      // with --repeatable; 0 / 1 forces it (MAYA_Q4_GPU_PREFILL)
    bool               graphs       = true;           // capture decode steps (6.3)
    uint64_t           vram_reserve = 512ull << 20;   // bytes left free per device
    std::vector<uint64_t> vram_reserve_each;        // empty: vram_reserve on every device; else one per device, in device order
    uint64_t           ram_experts  = 0;              // bytes of RAM for the expert tier (0: what the plan needs)
    int                lane_threads  = 0;             // CPU lane threads (0: hardware threads - 1)
    int64_t            ple_cache_mb  = -1;            // PLE row cache (4.10): -1 = min(512, RAM/16) MiB, 0 = none
    int32_t            verify_window = 8;             // max inputs for device-side verify window (0: off)
    // The calibration store (q4_cal.h) for what the backend measures on this PC at its start, and the model's and
    // the engine's parts of a record's key there. An empty cal_file: measured at every start, kept nowhere.
    std::string        cal_file, cal_model, cal_engine;
    int32_t kv_resident = 0; // positive: mapped KV with a bounded cache per slot and layer
    bool kv_prefetch = true;
    bool kv_host_register = false;
    bool kv_host_dma = false;
    std::optional<kv_config> kv_override;             // resolved pair and tail when explicitly selected
    bool               cal_remeasure = false;         // measure again what the store has
    bool per_slot_verify = false; // reserve a rollback window per sequence for interleaved verification
    // Cross-vendor two-GPU remote helper (q4_rhelper.h). `rhelper`: this lead publishes its VRAM expert mask in
    // the shared region NAME and dispatches the experts outside its VRAM to the helper process serving the same
    // name (--rhelper-serve). Cold mode (rhelper_mode 0): the helper loads the complement of the lead's VRAM
    // experts. Hot mode (1) is not built yet and is refused at start. Empty names: no helper.
    std::string        rhelper, rhelper_serve;
    bool               rhelper_verity = false; // explicit experimental GGUF opt-in; never enables verity
    int                rhelper_mode    = 0;   // 0 cold, 1 hot (not built)
    int                experts_ram_pct = -1;  // -1: MAYA_Q4_GPU_EXPERTS_RAM as usual; >= 0 overrides it (the
                                              // helper's lead and the helper itself run with no RAM expert tier)
    int                experts_vram_pct = -1; // -1: MAYA_Q4_GPU_EXPERTS_VRAM as usual; the rhelper serve runs 100
                                              // (its complement-first hot order + the entry zeroing decide the set)
    // The routed experts' hot order for the memory plan (q4w_options::hot's shape: expert x = il * n_expert + e,
    // hottest first). Empty: as usual (a MAYA_Q4_EXPERT_PROFILE or by index). The rhelper serve passes the
    // lead's complement first, so the plan's VRAM tier takes exactly the experts the lead lacks.
    std::vector<uint32_t> expert_hot;
};

// The GPU backend over the model (design 3.10): defined by whichever of q4_gpu (CUDA, HIP), q4_sycl or q4_metal is
// linked; Q4_WITH_CUDA, Q4_WITH_HIP, Q4_WITH_SYCL or Q4_WITH_METAL tells the program which. The model must outlive the backend. Throws
// q4::error when no device can run it.
std::unique_ptr<backend> make_gpu_backend(const model & m, const gpu_backend_options & opt);

// The helper side of the cross-vendor two-GPU remote helper (q4_rhelper.h): serves the model's routed experts
// that the lead's VRAM does not hold (the complement of the lead_vram_mask the lead publishes in the shared
// region `shm_name`), one MoE job at a time, until the lead quits. Runs on the helper process's own GPU; the
// model is read from the mapped file and only the held experts' bytes are uploaded. Returns cleanly (exit 0)
// on the lead's quit; throws (after marking the region dead) when the helper cannot serve the lead.
void run_gpu_rhelper_serve(const model & m, const gpu_backend_options & opt, const std::string & shm_name);

// Its two halves (proposed; G12 defines them): the q4_dev_ops of the linked GPU library, and the device-neutral
// backend over any q4_dev_ops (q4_dev_backend.cpp), which tests run over the CPU emulation's.
std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options & opt);
std::vector<q4_dev_info>    probe_gpu_devices();
std::unique_ptr<backend>    make_dev_backend(const model & m, const gpu_backend_options & opt,
                                             std::unique_ptr<q4_dev_ops> ops);

}  // namespace q4
