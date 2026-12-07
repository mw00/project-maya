// Project Maya - qwen4moe
//
// q4_dev.h - the device-neutral face of the GPU backends (docs/qwen4moe/GPU_DESIGN.md, sections 3.1, 3.2, 3.8 and
// 3.10). The schedule of a step (q4_dev_forward.cpp) is written once, against q4_dev_ops: devices, memory, copies,
// events and graphs, plus one method per kernel family of the design's section 4, each taking that family's argument
// struct (src/qwen4moe/gpu/q4a_*.h). The CUDA/HIP implementation is gpu/q4g_backend.cu over the device contexts of
// gpu/q4g_ctx.h (q4g_ops_base implements every method here except the kernel families); the SYCL one is
// sycl/q4s_backend.cpp over sycl/q4s_ctx.h (q4s_ops_base). Every method is declared up front, so the work packages of
// the design's section 8 add kernel bodies and launchers without editing this header.
//
// Host code only: no CUDA, HIP or SYCL type appears here, and the argument structs are only named, so the file builds
// with the host compiler in q4_core as well as in every GPU compilation that includes it.

#pragma once

#include "q4_backend.h"  // q4::backend, q4::model, q4::error

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// The argument structs of the kernel families (plain structs, design 4.0 and 4.14), defined by their packages:
struct q4_wdesc;    // gpu/q4a_mm.h: weight matrix descriptor
struct q4a_mm;      // gpu/q4a_mm.h (G2): GEMV, GEMM, and the decoders' test launcher (decode_rows)
struct q4a_mm_gm;   // gpu/q4a_mm.h: one matrix of mm_group
struct q4a_route;   // gpu/q4a_moe.h: the exact router (route)
struct q4a_route_merge;
struct q4a_moe_exl3;  // gpu/q4a_moe_exl3.h: fast fused EXL3 MoE + router (repeatable off)
struct q4a_moe_exl3_prefill;  // gpu/q4a_moe_exl3.h: batched Tensor-Core EXL3 MoE prefill
struct q4a_norm;    // gpu/q4a_norm.h (G5): RMSNorm and its variants, RoPE inside the norm
struct q4a_rope;    // gpu/q4a_norm.h (G5): a rotation without a norm (name chosen by G1; G5 defines it)
struct q4a_elem;    // gpu/q4a_norm.h (G5): elementwise kernels (swiglu, ...) (name chosen by G1; G5 defines it)
struct q4a_steer;   // gpu/q4a_norm.h: the refusal-direction projection of a residual write (--ablate)
struct q4a_hc;      // gpu/q4a_hc.h (G6)
struct q4a_hc_repack;
struct q4a_hc_fused;
struct q4a_router;  // gpu/q4a_moe.h (G7), fixed in design 4.7
struct q4a_moe;     // gpu/q4a_moe.h (G7)
struct q4a_attn;    // gpu/q4a_attn.h (G8): attention, merge
struct q4a_attn_prep;  // gpu/q4a_attn.h (G8): attention prep
struct q4a_qsa;     // gpu/q4a_attn.h (G8): indexer pools, scores, top-k
struct q4a_qsa_pool;
struct q4a_qsa_sel;
struct q4a_gdn;     // gpu/q4a_gdn.h (G9)
struct q4a_gdn_fast;
struct q4a_ple;     // gpu/q4a_ple.h (G10)
struct q4a_head;    // gpu/q4a_head.h (G11): embedding, MTP input, draft pick
struct q4_step;     // q4_dev_step.h: device step header
struct q4a_tp_ar2 {
    float *         local    = nullptr;  // [n_floats] device buffer to AllReduce in place
    float *         data     = nullptr;  // host-mapped [2 banks][2 ranks][stride]
    uint32_t *      flags    = nullptr;  // host-mapped [2 banks][2 ranks]
    const q4_step * step     = nullptr;  // device q4_step header (reads tp_ar_base)
    uint32_t        site     = 0;        // 0-based AllReduce site index within this step
    int32_t         rank     = 0;        // 0 or 1
    int32_t         n_floats = 0;        // T * E (multiple of 4)
    uint32_t        stride   = 0;        // floats per (bank, rank) slot (>= n_floats)
};
struct q4a_selftest;  // gpu/q4a_selftest.h (G0): the self-test kernels of the portability layer

// Where an allocation lives.
enum class q4_mem : uint8_t {
    device,       // device memory
    host_pinned,  // page-locked host memory (step records, logits slots, upload staging)
    host_mapped,  // host memory the device reads directly (an integrated GPU's weights that do not fit, the RAM tier)
};

// What the host knows about one device. The fields up to dot_i8 are the design's (3.1); the ones after are G1's.
struct q4_dev_info {
    int         index = 0;
    std::string backend, name, arch;  // "cuda" / "hip" / "sycl" / "emu"; "sm_70", "gfx1151", "bmg_g21", "emu32"
    std::string pci;                  // "0000:bb:dd.0" when known (for Monitor GPU map)
    int         warp = 32, n_cu = 0;  // the sub-group width the kernels were built for (checked by the probe)
    uint64_t    mem_total = 0, mem_free = 0, max_alloc = 0;  // max_alloc: 4 GiB on Arc A, 2 GiB when not reported
    bool        integrated = false;                          // APU: host memory is device memory (sun)
    bool        mma_f16 = false, mma_bf16 = false, dot_i8 = false;  // what the fast paths may use
    bool        graphs  = false;  // graph_begin / graph_end / graph_launch work; otherwise steps run eagerly (6.3)
    uint64_t    lds_max = 0;      // group-local memory a work-group may use, bytes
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

    // ---- copies, any direction between device, pinned and mapped memory. A copy from or to pageable host memory
    // (any host address that alloc did not return) is synchronous: when it returns, the source may be reused and the
    // destination holds the bytes.
    virtual void copy(const q4_launch & l, void * dst, const void * src, size_t n) = 0;
    // Between two devices: after the work queued so far on the source device's compute queue, by peer access when
    // the pair has it, else staged through host memory; the destination device's compute queue waits for the copy
    // (an event inside the call), so the work queued there afterwards sees the bytes. Not while either compute queue
    // is being captured into a graph (throws q4::error): a split step copies between its devices' graphs.
    virtual void copy_peer(int dst_dev, void * dst, int src_dev, const void * src, size_t n) = 0;
    // The same from the source device's queue src (its copy queue: the compute queue goes on meanwhile; the caller
    // makes src wait for what the copy reads); the default takes the compute queue.
    virtual void copy_peer_on(const q4_launch & src, int dst_dev, void * dst, const void * p, size_t n) {
        copy_peer(dst_dev, dst, src.dev, p, n);
    }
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
    virtual void decode_rows(const q4_launch & l, const q4a_mm & a)    = 0;  // 4.1 (tests): whole rows of a.w into a.y
    virtual void selftest(const q4_launch & l, const q4a_selftest & a) = 0;  // G0 (tests): gpu/q4k_selftest.h

    // ---- optional: EXL3 matrices of one shape at once (an MoE layer's experts, gpu/q4k_exl3.h): mats (device
    // memory, n_mat entries, each of T <= 8 columns, max_T the largest) with base's shape, type, codebook, x, ldx,
    // ldy and epilogue (base.T, cols, y unused); each matrix's result is mm's of that matrix, bit for bit
    virtual bool mm_group_built() const { return false; }
    // whether mm honours q4a_mm::w_hi (two matrices of one type and width in one canonical GEMV)
    virtual bool mm_split_built() const { return false; }
    // n_dev: the count in device memory (the router's), n_mat its bound; nullptr: n_mat
    virtual void mm_group(const q4_launch & l, const q4a_mm & base, const q4a_mm_gm * mats, int32_t n_mat,
                          int32_t max_T, const int32_t * n_dev = nullptr) {
        (void) l, (void) base, (void) mats, (void) n_mat, (void) max_T, (void) n_dev;
        throw q4::error("mm_group: not built by this backend");
    }
    // ---- optional: the exact router of a step of at most 8 inputs and its expert tables (gpu/q4k_route.h), and the
    // merge of a helper device's expert output rows
    virtual bool route_built() const { return false; }
    virtual void route(const q4_launch & l, const q4a_route & a) {
        (void) l, (void) a;
        throw q4::error("route: not built by this backend");
    }
    virtual void route_merge(const q4_launch & l, const q4a_route_merge & a) {
        (void) l, (void) a;
        throw q4::error("route_merge: not built by this backend");
    }
    // ---- optional: fused gated-residual hyper-connections (gpu/q4k_hc.h, repeatable off)
    virtual bool hc_fused_built() const { return false; }
    virtual void hc_repack_up(const q4_launch & l, const q4a_hc_repack & a) {
        (void) l, (void) a;
        throw q4::error("hc_repack_up: not built by this backend");
    }
    virtual void hc_fused(const q4_launch & l, const q4a_hc_fused & a) {
        (void) l, (void) a;
        throw q4::error("hc_fused: not built by this backend");
    }
    // ---- optional: fast EXL3 MUL1 (K <= 4) single/multi-matrix product (gpu/q4k_exl3.h, repeatable off)
    virtual bool exl3_fast_built() const { return false; }
    virtual void exl3_mm_multi(const q4_launch & l, const float * x, int32_t ldx, int32_t T, const q4_wdesc * ws,
                               float * const * ys, const int32_t * ldys, int32_t n_mat) {
        (void) l, (void) x, (void) ldx, (void) T, (void) ws, (void) ys, (void) ldys, (void) n_mat;
        throw q4::error("exl3_mm_multi: not built by this backend");
    }
    // ---- optional: fast fused EXL3 MUL1 MoE + router pipeline (gpu/q4k_moe_exl3.h, repeatable off)
    virtual bool moe_exl3_fast_built() const { return false; }
    virtual void moe_exl3_fast(const q4_launch & l, const q4a_moe_exl3 & a) {
        (void) l, (void) a;
        throw q4::error("moe_exl3_fast: not built by this backend");
    }
    virtual bool moe_exl3_prefill_built() const { return false; }
    virtual void moe_exl3_prefill(const q4_launch & l, const q4a_moe_exl3_prefill & a) {
        (void) l, (void) a;
        throw q4::error("moe_exl3_prefill: not built by this backend");
    }
    // ---- optional: fast fused GDN decode/verify pipeline (gpu/q4k_gdn.h, repeatable off)
    virtual bool gdn_fast_built() const { return false; }
    virtual void gdn_fast(const q4_launch & l, const q4a_gdn_fast & a) {
        (void) l, (void) a;
        throw q4::error("gdn_fast: not built by this backend");
    }
    virtual void gdn_scan_fast(const q4_launch & l, const q4a_gdn & a) {
        (void) l, (void) a;
        throw q4::error("gdn_scan_fast: not built by this backend");
    }
    // ---- optional: fast split-KV attention + graph-ready attn_prep and QSA (gpu/q4k_attn.h, gpu/q4k_qsa.h)
    virtual bool attn_fast_built() const { return false; }
    virtual void attn_prep_v2(const q4_launch & l, const q4a_attn_prep & a) {
        (void) l, (void) a;
        throw q4::error("attn_prep_v2: not built by this backend");
    }
    virtual void qsa_pool_v2(const q4_launch & l, const q4a_qsa_pool & a, int32_t pools_cap) {
        (void) l, (void) a, (void) pools_cap;
        throw q4::error("qsa_pool_v2: not built by this backend");
    }
    virtual void qsa_select_v2(const q4_launch & l, const q4a_qsa_sel & a, int32_t max_pools, int32_t ta) {
        (void) l, (void) a, (void) max_pools, (void) ta;
        throw q4::error("qsa_select_v2: not built by this backend");
    }
    virtual void attn_fast(const q4_launch & l, const q4a_attn & a) {
        (void) l, (void) a;
        throw q4::error("attn_fast: not built by this backend");
    }
    virtual bool attn_prefill_built() const { return false; }
    virtual void attn_prefill(const q4_launch & l, const q4a_attn & a) {
        (void) l, (void) a;
        throw q4::error("attn_prefill: not built by this backend");
    }
    // ---- optional: graph-ready PLE (G10) and Head / MTP / Draft Pick (G11) kernels
    virtual bool ple_built() const { return false; }
    virtual bool head_built() const { return false; }
    virtual void greedy_pick(const q4_launch & l, const q4a_head & a) {
        (void) l, (void) a;
        throw q4::error("greedy_pick: not built by this backend");
    }
    // ---- optional: graph-capturable zero-copy host-mapped 2-rank AllReduce (CUDA PHB/NUMA)
    virtual bool tp_ar2_built() const { return false; }
    virtual void tp_ar2(const q4_launch & l, const q4a_tp_ar2 & a) {
        (void) l, (void) a;
        throw q4::error("tp_ar2: not built by this backend");
    }
    // Incremented whenever internal device scratch buffers (x3_*, q8_*) reallocate; lets callers invalidate graphs.
    virtual uint64_t scratch_gen() const { return 0; }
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
    uint64_t           ram_experts  = 0;              // bytes of RAM for the expert tier (0: what the plan needs)
    int                lane_threads  = 0;             // CPU lane threads (0: hardware threads - 1)
    int64_t            ple_cache_mb  = -1;            // PLE row cache (4.10): -1 = min(512, RAM/16) MiB, 0 = none
    int32_t            verify_window = 8;             // max inputs for device-side verify window (0: off)
    std::string        kv_streaming  = "auto";        // "off", "on", "auto" (sliding VRAM window + pinned RAM pages)
    int64_t            kv_resident   = 0;             // positions kept in VRAM per sequence when streaming (0: default)
    bool               direct_io     = false;         // O_DIRECT / FILE_FLAG_NO_BUFFERING for drive-tier expert reads
    int32_t            adapt_every   = 32;            // hot-cache promotion interval in decode inputs (0: off)
    int32_t            adapt_swaps   = 8;             // max expert swaps into VRAM per adaptation cycle
    float              pcie_share    = 1.0f;          // fraction of non-VRAM experts fetched via PCIe (rest on CPU lane)
    int                tp            = 1;             // tensor parallel world size (1: off; >1: shard across tp GPUs)
    std::string        profile;                       // expert hotness profile path (read on start if present, written on exit)
};

// The GPU backend over the model (design 3.10): defined by whichever of q4_gpu (CUDA, HIP) or q4_sycl is linked;
// Q4_WITH_CUDA, Q4_WITH_HIP or Q4_WITH_SYCL tells the program which. The model must outlive the backend. Throws
// q4::error when no device can run it.
std::unique_ptr<backend> make_gpu_backend(const model & m, const gpu_backend_options & opt);

// Its two halves (proposed; G12 defines them): the q4_dev_ops of the linked GPU library, and the device-neutral
// backend over any q4_dev_ops (q4_dev_backend.cpp), which tests run over the CPU emulation's.
std::unique_ptr<q4_dev_ops> make_gpu_dev_ops(const gpu_backend_options & opt);
std::unique_ptr<backend>    make_dev_backend(const model & m, const gpu_backend_options & opt,
                                             std::unique_ptr<q4_dev_ops> ops);

}  // namespace q4
