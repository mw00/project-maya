// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_box_index.cu - Unified Cache Phase 2.5 (H12) CUDA / HIP / Q4_GPU_EMU implementation:
//   - GpuBoxIndex parallel upper-bound scorer + 2-stage top-K union + neighbor expansion
//   - AsyncColdKvPrefetcher double-buffered pinned-RAM + async H2D copy-stream pipeline
//   - DS4 MLA compressed latent (c_KV + k_pe) cold-page pack/unfold launchers

#include "q4g_box_index.h"
#include "q4k_box_index.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_box_score_entry(const q4a_box_score a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_box_score_blocks<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_box_topk_part_entry(const q4a_box_topk_part a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_box_topk_part<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_box_topk_merge_entry(const q4a_box_topk_merge a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_box_topk_merge<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_box_expand_entry(const q4a_box_expand a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_box_expand_mask<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_mla_cold_pack_entry(const q4a_mla_cold_page a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mla_cold_pack<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_mla_cold_unfold_entry(const q4a_mla_cold_page a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mla_cold_unfold<NT>(q4_item(), lds, a);
}

}  // namespace

namespace maya::kv {

void q4g_box_index_check() {
    q4g_check_kernel(&q4g_box_score_entry<q4k_box_score_nt>, q4k_box_score_nt, "q4g_box_score<256>");
    q4g_check_kernel(&q4g_box_topk_part_entry<q4k_box_topk_nt>, q4k_box_topk_nt, "q4g_box_topk_part<256>");
    q4g_check_kernel(&q4g_box_topk_merge_entry<q4k_box_topk_nt>, q4k_box_topk_nt, "q4g_box_topk_merge<256>");
    q4g_check_kernel(&q4g_box_expand_entry<q4k_box_topk_nt>, q4k_box_topk_nt, "q4g_box_expand<256>");
    q4g_check_kernel(&q4g_mla_cold_pack_entry<q4k_mla_cold_nt>, q4k_mla_cold_nt, "q4g_mla_cold_pack<256>");
    q4g_check_kernel(&q4g_mla_cold_unfold_entry<q4k_mla_cold_nt>, q4k_mla_cold_nt, "q4g_mla_cold_unfold<256>");
}

// ------------------------------------------------------------------------------------------------
// GpuBoxIndex
// ------------------------------------------------------------------------------------------------

struct GpuBoxIndex::Impl {
    int            dev         = 0;
    BoxIndexConfig cfg{};
    uint32_t       max_blocks  = 0;
    uint32_t       max_q_heads = 0;
    uint32_t       n_blocks    = 0;
    uint32_t       max_words   = 0;

    q4g_stream_t   stream      = nullptr;
    int8_t *       d_lo        = nullptr;
    int8_t *       d_hi        = nullptr;
    uint16_t *     d_scales    = nullptr;
    float *        d_scores    = nullptr;
    float *        d_part_vals = nullptr;
    uint32_t *     d_part_ids  = nullptr;
    uint32_t *     d_sel_bits  = nullptr;
    uint32_t *     d_exp_bits  = nullptr;
    uint32_t *     h_exp_bits  = nullptr;  // pinned host readback buffer for tiny bitmask (8 KiB at 1M!)

    void release() noexcept {
        (void) Q4G(SetDevice)(dev);
        if (stream)      { (void) Q4G(StreamSynchronize)(stream); (void) Q4G(StreamDestroy)(stream); stream = nullptr; }
        if (d_lo)        { (void) Q4G(Free)(d_lo); d_lo = nullptr; }
        if (d_hi)        { (void) Q4G(Free)(d_hi); d_hi = nullptr; }
        if (d_scales)    { (void) Q4G(Free)(d_scales); d_scales = nullptr; }
        if (d_scores)    { (void) Q4G(Free)(d_scores); d_scores = nullptr; }
        if (d_part_vals) { (void) Q4G(Free)(d_part_vals); d_part_vals = nullptr; }
        if (d_part_ids)  { (void) Q4G(Free)(d_part_ids); d_part_ids = nullptr; }
        if (d_sel_bits)  { (void) Q4G(Free)(d_sel_bits); d_sel_bits = nullptr; }
        if (d_exp_bits)  { (void) Q4G(Free)(d_exp_bits); d_exp_bits = nullptr; }
        if (h_exp_bits)  { (void) q4g_free_host(h_exp_bits); h_exp_bits = nullptr; }
        (void) Q4G(GetLastError)();
    }
};

GpuBoxIndex::GpuBoxIndex(int device_id, const BoxIndexConfig &cfg, uint32_t max_blocks, uint32_t max_q_heads)
    : p_(std::make_unique<Impl>()) {
    if (cfg.n_kv_heads == 0u || cfg.head_dim == 0u || max_blocks == 0u || max_q_heads == 0u) {
        throw std::invalid_argument("GpuBoxIndex: invalid zero dimension");
    }
    p_->dev         = device_id;
    p_->cfg         = cfg;
    p_->max_blocks  = max_blocks;
    p_->max_q_heads = max_q_heads;
    p_->max_words   = (max_blocks + 31u) >> 5;

    try {
        Q4G_CHECK(Q4G(SetDevice)(device_id));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&p_->stream, Q4G(StreamNonBlocking)));
        const size_t q_bytes     = (size_t) max_blocks * (size_t) cfg.n_kv_heads * (size_t) cfg.head_dim;
        const size_t sc_bytes    = (size_t) max_blocks * (size_t) cfg.n_kv_heads * sizeof(uint16_t);
        const size_t score_bytes = (size_t) max_q_heads * (size_t) max_blocks * sizeof(float);
        const size_t part_elems  = (size_t) max_q_heads * (size_t) q4k_box_topk_chunks * (size_t) q4k_box_topk_max_k;
        const size_t mask_bytes  = (size_t) p_->max_words * sizeof(uint32_t);

        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&p_->d_lo), q_bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&p_->d_hi), q_bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&p_->d_scales), sc_bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&p_->d_scores), score_bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&p_->d_part_vals), part_elems * sizeof(float)));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&p_->d_part_ids), part_elems * sizeof(uint32_t)));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&p_->d_sel_bits), mask_bytes));
        Q4G_CHECK(Q4G(Malloc)(reinterpret_cast<void **>(&p_->d_exp_bits), mask_bytes));
        Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&p_->h_exp_bits), mask_bytes));
    } catch (...) {
        p_->release();
        throw;
    }
}

GpuBoxIndex::~GpuBoxIndex() {
    if (p_) p_->release();
}

void GpuBoxIndex::upload_from(const BoxIndex &cpu_index) {
    if (cpu_index.config().n_kv_heads != p_->cfg.n_kv_heads ||
        cpu_index.config().head_dim != p_->cfg.head_dim) {
        throw std::invalid_argument("GpuBoxIndex::upload_from: BoxIndex config mismatch");
    }
    const uint32_t nb = cpu_index.n_blocks();
    if (nb > p_->max_blocks) {
        throw std::invalid_argument("GpuBoxIndex::upload_from: cpu_index.n_blocks() exceeds max_blocks");
    }
    p_->n_blocks = nb;
    if (nb == 0u) return;

    const size_t q_bytes  = (size_t) nb * (size_t) p_->cfg.n_kv_heads * (size_t) p_->cfg.head_dim;
    const size_t sc_bytes = (size_t) nb * (size_t) p_->cfg.n_kv_heads * sizeof(uint16_t);
    std::vector<uint16_t> h_sc((size_t) nb * (size_t) p_->cfg.n_kv_heads);
    for (uint32_t b = 0; b < nb; ++b) {
        for (uint32_t kvh = 0; kvh < p_->cfg.n_kv_heads; ++kvh) {
            h_sc[(size_t) b * (size_t) p_->cfg.n_kv_heads + (size_t) kvh] = cpu_index.block_scale_f16(kvh, b);
        }
    }
    Q4G_CHECK(Q4G(SetDevice)(p_->dev));
    Q4G_CHECK(Q4G(MemcpyAsync)(p_->d_lo, cpu_index.block_lo(0u, 0u), q_bytes, Q4G(MemcpyHostToDevice), p_->stream));
    Q4G_CHECK(Q4G(MemcpyAsync)(p_->d_hi, cpu_index.block_hi(0u, 0u), q_bytes, Q4G(MemcpyHostToDevice), p_->stream));
    Q4G_CHECK(Q4G(MemcpyAsync)(p_->d_scales, h_sc.data(), sc_bytes, Q4G(MemcpyHostToDevice), p_->stream));
    Q4G_CHECK(Q4G(StreamSynchronize)(p_->stream));
}

void GpuBoxIndex::score_blocks_gpu(const float *d_q, uint32_t n_q_heads, void *stream) {
    if (p_->n_blocks == 0u) return;
    if (n_q_heads == 0u || n_q_heads > p_->max_q_heads || (n_q_heads % p_->cfg.n_kv_heads) != 0u) {
        throw std::invalid_argument("GpuBoxIndex::score_blocks_gpu: invalid n_q_heads");
    }
    Q4G_CHECK(Q4G(SetDevice)(p_->dev));
    q4g_stream_t s = stream ? reinterpret_cast<q4g_stream_t>(stream) : p_->stream;
    q4a_box_score a{};
    a.q          = d_q;
    a.lo_q       = p_->d_lo;
    a.hi_q       = p_->d_hi;
    a.scale_f16  = p_->d_scales;
    a.out_scores = p_->d_scores;
    a.n_blocks   = p_->n_blocks;
    a.n_q_heads  = n_q_heads;
    a.n_kv_heads = p_->cfg.n_kv_heads;
    a.head_dim   = p_->cfg.head_dim;

    const unsigned gx = (unsigned) ((p_->n_blocks + (uint32_t) q4k_box_score_nt - 1u) / (uint32_t) q4k_box_score_nt);
    void (*k)(const q4a_box_score) = &q4g_box_score_entry<q4k_box_score_nt>;
    Q4_LAUNCH(k, dim3(gx, (unsigned) n_q_heads, 1u), dim3((unsigned) q4k_box_score_nt),
              q4a_box_score_lds(p_->cfg.head_dim), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void GpuBoxIndex::copy_scores_to_host(uint32_t n_q_heads, std::vector<float> &out_scores) const {
    if (n_q_heads > p_->max_q_heads) {
        throw std::invalid_argument("GpuBoxIndex::copy_scores_to_host: n_q_heads exceeds max_q_heads");
    }
    out_scores.resize((size_t) n_q_heads * (size_t) p_->n_blocks);
    if (out_scores.empty()) return;
    Q4G_CHECK(Q4G(SetDevice)(p_->dev));
    Q4G_CHECK(Q4G(StreamSynchronize)(p_->stream));
    Q4G_CHECK(Q4G(Memcpy)(out_scores.data(), p_->d_scores, out_scores.size() * sizeof(float), Q4G(MemcpyDeviceToHost)));
}

void GpuBoxIndex::select_blocks_gpu(const float *d_q, const BoxQueryParams &params,
                                    std::vector<uint32_t> &out_block_ids, void *stream) {
    out_block_ids.clear();
    if (p_->n_blocks == 0u) return;
    const uint32_t top_k = std::min<uint32_t>(std::max<uint32_t>(1u, params.top_k_blocks),
                                              std::min<uint32_t>(p_->n_blocks, (uint32_t) q4k_box_topk_max_k));
    Q4G_CHECK(Q4G(SetDevice)(p_->dev));
    q4g_stream_t s = stream ? reinterpret_cast<q4g_stream_t>(stream) : p_->stream;

    // 1. Score all blocks in parallel across query heads.
    score_blocks_gpu(d_q, params.n_q_heads, reinterpret_cast<void *>(s));

    // 2. Zero union bitmask & run 2-stage parallel per-head top-K + union.
    const uint32_t n_words    = (p_->n_blocks + 31u) >> 5;
    const size_t   mask_bytes = (size_t) n_words * sizeof(uint32_t);
    Q4G_CHECK(Q4G(MemsetAsync)(p_->d_sel_bits, 0, mask_bytes, s));

    const uint32_t n_chunks = std::min<uint32_t>((uint32_t) q4k_box_topk_chunks,
                                                 std::max<uint32_t>(1u, (p_->n_blocks + 255u) / 256u));

    q4a_box_topk_part pa{};
    pa.scores    = p_->d_scores;
    pa.part_vals = p_->d_part_vals;
    pa.part_ids  = p_->d_part_ids;
    pa.n_blocks  = p_->n_blocks;
    pa.n_q_heads = params.n_q_heads;
    pa.top_k     = top_k;
    pa.n_chunks  = n_chunks;
    void (*kp)(const q4a_box_topk_part) = &q4g_box_topk_part_entry<q4k_box_topk_nt>;
    Q4_LAUNCH(kp, dim3((unsigned) n_chunks, (unsigned) params.n_q_heads, 1u),
              dim3((unsigned) q4k_box_topk_nt), q4a_box_topk_part_lds(), s, pa);
    Q4G_CHECK(Q4G(GetLastError)());

    q4a_box_topk_merge ma{};
    ma.part_vals = p_->d_part_vals;
    ma.part_ids  = p_->d_part_ids;
    ma.sel_bits  = p_->d_sel_bits;
    ma.n_blocks  = p_->n_blocks;
    ma.n_q_heads = params.n_q_heads;
    ma.top_k     = top_k;
    ma.n_chunks  = n_chunks;
    void (*km)(const q4a_box_topk_merge) = &q4g_box_topk_merge_entry<q4k_box_topk_nt>;
    Q4_LAUNCH(km, dim3((unsigned) params.n_q_heads, 1u, 1u),
              dim3((unsigned) q4k_box_topk_nt), q4a_box_topk_part_lds(), s, ma);
    Q4G_CHECK(Q4G(GetLastError)());

    // 3. Expand [-neighbor_radius..+neighbor_radius] + pin sink & local blocks on GPU.
    q4a_box_expand ea{};
    ea.sel_bits     = p_->d_sel_bits;
    ea.exp_bits     = p_->d_exp_bits;
    ea.n_blocks     = p_->n_blocks;
    ea.neighbor_rad = params.neighbor_radius;
    ea.sink_blocks  = params.sink_blocks;
    ea.local_blocks = params.local_blocks;
    const unsigned ex_gx = (unsigned) ((n_words + (uint32_t) q4k_box_topk_nt - 1u) / (uint32_t) q4k_box_topk_nt);
    void (*ke)(const q4a_box_expand) = &q4g_box_expand_entry<q4k_box_topk_nt>;
    Q4_LAUNCH(ke, dim3(ex_gx, 1u, 1u), dim3((unsigned) q4k_box_topk_nt), 0, s, ea);
    Q4G_CHECK(Q4G(GetLastError)());

    // 4. Copy tiny bitmask (only 8 KiB at 1M tokens!) to pinned host memory and unpack sorted unique IDs.
    Q4G_CHECK(Q4G(MemcpyAsync)(p_->h_exp_bits, p_->d_exp_bits, mask_bytes, Q4G(MemcpyDeviceToHost), s));
    Q4G_CHECK(Q4G(StreamSynchronize)(s));

    for (uint32_t w = 0; w < n_words; ++w) {
        uint32_t m = p_->h_exp_bits[w];
        while (m != 0u) {
            uint32_t bit = 0u;
            uint32_t tmp = m & (~m + 1u);
            while (tmp > 1u) { tmp >>= 1; ++bit; }
            const uint32_t bid = (w << 5) + bit;
            if (bid < p_->n_blocks) {
                out_block_ids.push_back(bid);
            }
            m &= (m - 1u);
        }
    }
    if (params.max_blocks > 0u && out_block_ids.size() > params.max_blocks) {
        out_block_ids.resize(params.max_blocks);
    }
}

uint32_t GpuBoxIndex::n_blocks() const { return p_->n_blocks; }
int      GpuBoxIndex::device_id() const { return p_->dev; }

// ------------------------------------------------------------------------------------------------
// AsyncColdKvPrefetcher (Double-Buffered Pinned-RAM + Async Copy-Stream DMA)
// ------------------------------------------------------------------------------------------------

struct AsyncColdKvPrefetcher::Impl {
    int           dev             = 0;
    size_t        max_batch_bytes = 0;
    int           next_slot       = 0;
    q4g_stream_t  copy_stream     = nullptr;
    uint8_t *     h_slab[2]       = {nullptr, nullptr};
    void *        d_slab[2]       = {nullptr, nullptr};
    q4g_event_t   ev[2]           = {nullptr, nullptr};
    bool          in_flight[2]    = {false, false};
    PrefetchStats stats{};

    void release() noexcept {
        (void) Q4G(SetDevice)(dev);
        if (copy_stream) { (void) Q4G(StreamSynchronize)(copy_stream); (void) Q4G(StreamDestroy)(copy_stream); copy_stream = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (ev[s])     { (void) Q4G(EventDestroy)(ev[s]); ev[s] = nullptr; }
            if (d_slab[s]) { (void) Q4G(Free)(d_slab[s]); d_slab[s] = nullptr; }
            if (h_slab[s]) { (void) q4g_free_host(h_slab[s]); h_slab[s] = nullptr; }
        }
        (void) Q4G(GetLastError)();
    }
};

AsyncColdKvPrefetcher::AsyncColdKvPrefetcher(int device_id, size_t max_batch_bytes)
    : p_(std::make_unique<Impl>()) {
    if (max_batch_bytes == 0u) {
        throw std::invalid_argument("AsyncColdKvPrefetcher: max_batch_bytes must be > 0");
    }
    p_->dev             = device_id;
    p_->max_batch_bytes = max_batch_bytes;
    try {
        Q4G_CHECK(Q4G(SetDevice)(device_id));
        Q4G_CHECK(Q4G(StreamCreateWithFlags)(&p_->copy_stream, Q4G(StreamNonBlocking)));
        for (int s = 0; s < 2; ++s) {
            Q4G_CHECK(q4g_malloc_host(reinterpret_cast<void **>(&p_->h_slab[s]), max_batch_bytes));
            Q4G_CHECK(Q4G(Malloc)(&p_->d_slab[s], max_batch_bytes));
            Q4G_CHECK(Q4G(EventCreateWithFlags)(&p_->ev[s], Q4G(EventDisableTiming)));
        }
    } catch (...) {
        p_->release();
        throw;
    }
}

AsyncColdKvPrefetcher::~AsyncColdKvPrefetcher() {
    if (p_) p_->release();
}

PrefetchTicket AsyncColdKvPrefetcher::prefetch_async(ColdKvStore &store, const uint32_t *block_ids, uint32_t count) {
    const size_t bytes = (size_t) count * store.block_payload_bytes();
    if (bytes > p_->max_batch_bytes) {
        throw std::invalid_argument("AsyncColdKvPrefetcher: batch exceeds max_batch_bytes");
    }
    const int slot = p_->next_slot;
    p_->next_slot ^= 1;

    Q4G_CHECK(Q4G(SetDevice)(p_->dev));
    if (p_->in_flight[slot]) {
        Q4G_CHECK(Q4G(EventSynchronize)(p_->ev[slot]));
        p_->in_flight[slot] = false;
    }

    if (count > 0u) {
        store.read_blocks(block_ids, count, p_->h_slab[slot]);
        Q4G_CHECK(Q4G(MemcpyAsync)(p_->d_slab[slot], p_->h_slab[slot], bytes,
                                   Q4G(MemcpyHostToDevice), p_->copy_stream));
        Q4G_CHECK(Q4G(EventRecord)(p_->ev[slot], p_->copy_stream));
        p_->in_flight[slot] = true;
    }

    p_->stats.prefetches++;
    p_->stats.blocks_prefetched += count;
    p_->stats.bytes_dma_h2d     += bytes;

    PrefetchTicket t{};
    t.slot          = slot;
    t.d_ptr         = p_->d_slab[slot];
    t.n_blocks      = count;
    t.payload_bytes = bytes;
    return t;
}

void AsyncColdKvPrefetcher::wait_on_stream(const PrefetchTicket &ticket, void *compute_stream) {
    if (ticket.slot < 0 || ticket.slot > 1 || !p_->in_flight[ticket.slot]) return;
    Q4G_CHECK(Q4G(SetDevice)(p_->dev));
    Q4G_CHECK(Q4G(StreamWaitEvent)(reinterpret_cast<q4g_stream_t>(compute_stream), p_->ev[ticket.slot], 0));
}

void AsyncColdKvPrefetcher::sync_ticket(const PrefetchTicket &ticket) {
    if (ticket.slot < 0 || ticket.slot > 1 || !p_->in_flight[ticket.slot]) return;
    Q4G_CHECK(Q4G(SetDevice)(p_->dev));
    Q4G_CHECK(Q4G(EventSynchronize)(p_->ev[ticket.slot]));
    p_->in_flight[ticket.slot] = false;
}

void AsyncColdKvPrefetcher::sync_all() {
    Q4G_CHECK(Q4G(SetDevice)(p_->dev));
    Q4G_CHECK(Q4G(StreamSynchronize)(p_->copy_stream));
    p_->in_flight[0] = false;
    p_->in_flight[1] = false;
}

PrefetchStats AsyncColdKvPrefetcher::stats() const { return p_->stats; }
size_t        AsyncColdKvPrefetcher::pinned_slab_bytes() const { return 2u * p_->max_batch_bytes; }

// ------------------------------------------------------------------------------------------------
// DS4 MLA Compressed Latent (c_KV + k_pe) Cold-Page Launchers
// ------------------------------------------------------------------------------------------------

size_t mla_cold_token_bytes(uint32_t rank, uint32_t rope_dim, uint32_t format) {
    return q4k_mla_cold_token_bytes(rank, rope_dim, format);
}

void mla_cold_page_pack(int device_id, void *stream,
                        const float *d_ckv, const float *d_kpe, uint8_t *d_page,
                        uint32_t n_tokens, uint32_t rank, uint32_t rope_dim, uint32_t format) {
    if (n_tokens == 0u) return;
    if (format == 2u) {
        if ((rank & 15u) != 0u) throw std::invalid_argument("mla_cold_page_pack: rank must be multiple of 16 for MLA_FP4");
    } else if ((rank & 31u) != 0u) {
        throw std::invalid_argument("mla_cold_page_pack: rank must be multiple of 32");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_mla_cold_page a{};
    a.src_ckv  = d_ckv;
    a.src_kpe  = d_kpe;
    a.dst_page = d_page;
    a.n_tokens = n_tokens;
    a.rank     = rank;
    a.rope_dim = rope_dim;
    a.format   = format;
    void (*k)(const q4a_mla_cold_page) = &q4g_mla_cold_pack_entry<q4k_mla_cold_nt>;
    Q4_LAUNCH(k, dim3((unsigned) n_tokens, 1u, 1u), dim3((unsigned) q4k_mla_cold_nt), 0,
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void mla_cold_page_unfold(int device_id, void *stream,
                          const uint8_t *d_page, float *d_ckv, float *d_kpe,
                          uint32_t n_tokens, uint32_t rank, uint32_t rope_dim, uint32_t format) {
    if (n_tokens == 0u) return;
    if (format == 2u) {
        if ((rank & 15u) != 0u) throw std::invalid_argument("mla_cold_page_unfold: rank must be multiple of 16 for MLA_FP4");
    } else if ((rank & 31u) != 0u) {
        throw std::invalid_argument("mla_cold_page_unfold: rank must be multiple of 32");
    }
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4a_mla_cold_page a{};
    a.src_page = d_page;
    a.dst_ckv  = d_ckv;
    a.dst_kpe  = d_kpe;
    a.n_tokens = n_tokens;
    a.rank     = rank;
    a.rope_dim = rope_dim;
    a.format   = format;
    void (*k)(const q4a_mla_cold_page) = &q4g_mla_cold_unfold_entry<q4k_mla_cold_nt>;
    Q4_LAUNCH(k, dim3((unsigned) n_tokens, 1u, 1u), dim3((unsigned) q4k_mla_cold_nt), 0,
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void *h12_dev_alloc(int device_id, size_t bytes) {
    void *p = nullptr;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Malloc)(&p, bytes ? bytes : 1u));
    return p;
}

void h12_dev_free(int device_id, void *ptr) {
    if (ptr == nullptr) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Free)(ptr));
}

void h12_h2d(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyHostToDevice)));
    Q4G_CHECK(Q4G(StreamSynchronize)(nullptr));
}

void h12_d2h(int device_id, void *dst, const void *src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyDeviceToHost)));
}

void h12_dev_sync(int device_id) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(DeviceSynchronize)());
}

}  // namespace maya::kv
