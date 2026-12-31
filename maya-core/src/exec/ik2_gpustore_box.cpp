// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// ik2_gpustore_box.cpp - Clean-room implementation of H26 live runtime helpers:
//   - ColdKvDmaPrefetcher (double-buffered pinned-RAM + async q4_queue_copy DMA)
//   - BoxColdAttentionPager (live BoxIndex + ColdKvStore spill/prefetch)
//   - MlaFp4ColdPager + MAYA_KV_MLA_FP4 (NVFP4 latent + FP16 k_pe) pack/unfold
#include "src/exec/ik2_gpustore_box.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace maya::kv {
namespace {

constexpr size_t kStageAlign = 4096u;

size_t align_up_4k(size_t n) {
    return ((n + kStageAlign - 1u) / kStageAlign) * kStageAlign;
}

uint16_t host_f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return static_cast<uint16_t>(s | 0x7e00u);
    if (a >= 0x477ff000u) return static_cast<uint16_t>(s | 0x7c00u);
    if (a < 0x38800000u) {
        float af = 0.0f;
        std::memcpy(&af, &a, sizeof(af));
        const float r  = af * 16777216.0f;
        const float fl = std::floor(r);
        const float df = r - fl;
        uint32_t    q  = static_cast<uint32_t>(fl);
        if (df > 0.5f || (df == 0.5f && (q & 1u) != 0u)) ++q;
        return static_cast<uint16_t>(s | q);
    }
    const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
    return static_cast<uint16_t>(s | (r >> 13));
}

float host_f16_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    uint32_t       m = h & 0x3ffu;
    uint32_t       out_u = 0;
    if (e == 0x1fu) {
        out_u = s | 0x7f800000u | (m << 13) | (m ? 0x400000u : 0u);
    } else if (e == 0u) {
        if (m == 0u) {
            out_u = s;
        } else {
            int ex = -1;
            do {
                m <<= 1;
                ++ex;
            } while ((m & 0x400u) == 0u);
            out_u = s | (static_cast<uint32_t>(112 - ex) << 23) | ((m & 0x3ffu) << 13);
        }
    } else {
        out_u = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &out_u, sizeof(out));
    return out;
}

}  // namespace

// -----------------------------------------------------------------------------
// DS4 MLA_FP4 (NVFP4 latent + FP16 k_pe) host codecs
// -----------------------------------------------------------------------------

size_t mla_fp4_cold_row_bytes(uint32_t latent_dim, uint32_t rope_dim) {
    if (latent_dim == 0u || (latent_dim & 15u) != 0u) return 0u;
    return maya_kv_row_bytes(MAYA_KV_MLA_FP4, latent_dim) + static_cast<size_t>(rope_dim) * 2u;
}

int mla_fp4_pack_row_host(uint32_t latent_dim, uint32_t rope_dim,
                          const float *ckv, const float *kpe, uint8_t *dst) {
    if (latent_dim == 0u || (latent_dim & 15u) != 0u || !ckv || !dst) return -1;
    if (rope_dim > 0u && !kpe) return -1;
    const size_t lat_bytes = maya_kv_row_bytes(MAYA_KV_MLA_FP4, latent_dim);
    if (lat_bytes == 0u) return -1;
    if (maya_kv_encode_ref(MAYA_KV_MLA_FP4, latent_dim, ckv, dst, 0u) != 0) return -1;
    uint8_t *kpe_dst = dst + lat_bytes;
    for (uint32_t i = 0; i < rope_dim; ++i) {
        const uint16_t h       = host_f32_to_f16(kpe[i]);
        kpe_dst[2u * i]        = static_cast<uint8_t>(h & 0xffu);
        kpe_dst[2u * i + 1u]   = static_cast<uint8_t>((h >> 8) & 0xffu);
    }
    return 0;
}

int mla_fp4_unfold_row_host(uint32_t latent_dim, uint32_t rope_dim,
                            const uint8_t *src, float *ckv, float *kpe) {
    if (latent_dim == 0u || (latent_dim & 15u) != 0u || !src || !ckv) return -1;
    if (rope_dim > 0u && !kpe) return -1;
    const size_t lat_bytes = maya_kv_row_bytes(MAYA_KV_MLA_FP4, latent_dim);
    if (lat_bytes == 0u) return -1;
    if (maya_kv_decode_ref(MAYA_KV_MLA_FP4, latent_dim, src, ckv, 0u) != 0) return -1;
    const uint8_t *kpe_src = src + lat_bytes;
    for (uint32_t i = 0; i < rope_dim; ++i) {
        const uint16_t h = static_cast<uint16_t>(kpe_src[2u * i]) |
                           (static_cast<uint16_t>(kpe_src[2u * i + 1u]) << 8);
        kpe[i] = host_f16_to_f32(h);
    }
    return 0;
}

int mla_fp4_pack_combined_row_host(uint32_t total_dim, uint32_t rope_dim,
                                   const float *row, uint8_t *dst) {
    if (total_dim <= rope_dim || !row || !dst) return -1;
    const uint32_t lat = total_dim - rope_dim;
    return mla_fp4_pack_row_host(lat, rope_dim, row, rope_dim > 0u ? (row + lat) : nullptr, dst);
}

int mla_fp4_unfold_combined_row_host(uint32_t total_dim, uint32_t rope_dim,
                                     const uint8_t *src, float *row) {
    if (total_dim <= rope_dim || !src || !row) return -1;
    const uint32_t lat = total_dim - rope_dim;
    return mla_fp4_unfold_row_host(lat, rope_dim, src, row, rope_dim > 0u ? (row + lat) : nullptr);
}

void decode_gpu_store_rows_f32(q4_dev_ops &ops, const q4_launch &launch,
                               const GpuStore &store, uint32_t row_begin, uint32_t row_count,
                               std::vector<float> &out_f32, uint32_t mla_rope_dim) {
    out_f32.clear();
    if (row_count == 0u) return;
    const uint32_t elems = store.row_elems();
    const size_t   rb    = store.row_bytes();
    out_f32.resize(static_cast<size_t>(row_count) * elems);
    if (store.format() == MAYA_KV_F32) {
        store.download_row_range(ops, launch, row_begin, row_count, reinterpret_cast<uint8_t *>(out_f32.data()));
        return;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(row_count) * rb);
    store.download_row_range(ops, launch, row_begin, row_count, raw.data());
    for (uint32_t r = 0; r < row_count; ++r) {
        const uint8_t *sr = raw.data() + static_cast<size_t>(r) * rb;
        float         *dr = out_f32.data() + static_cast<size_t>(r) * elems;
        if (store.format() == MAYA_KV_MLA_FP4 && mla_rope_dim > 0u && mla_rope_dim < elems &&
            rb == mla_fp4_cold_row_bytes(elems - mla_rope_dim, mla_rope_dim)) {
            if (mla_fp4_unfold_combined_row_host(elems, mla_rope_dim, sr, dr) != 0) {
                throw std::runtime_error("decode_gpu_store_rows_f32: MLA_FP4 unfold failed");
            }
        } else {
            if (GpuStore::decode_row_host(store.format(), elems, sr, dr) != 0) {
                throw std::runtime_error("decode_gpu_store_rows_f32: decode_row_host failed");
            }
        }
    }
}

// -----------------------------------------------------------------------------
// ColdKvDmaPrefetcher (double-buffered pinned-RAM + async q4_queue_copy)
// -----------------------------------------------------------------------------

ColdKvDmaPrefetcher::~ColdKvDmaPrefetcher() {
    release(ops_, dev_);
}

ColdKvDmaPrefetcher::ColdKvDmaPrefetcher(ColdKvDmaPrefetcher &&o) noexcept
    : ops_(o.ops_),
      dev_(o.dev_),
      slot_bytes_(o.slot_bytes_),
      cursor_(o.cursor_),
      stats_(o.stats_) {
    slots_[0] = o.slots_[0];
    slots_[1] = o.slots_[1];
    o.ops_        = nullptr;
    o.slot_bytes_ = 0u;
    o.cursor_     = 0;
    o.slots_[0]   = Slot{};
    o.slots_[1]   = Slot{};
}

ColdKvDmaPrefetcher &ColdKvDmaPrefetcher::operator=(ColdKvDmaPrefetcher &&o) noexcept {
    if (this != &o) {
        release(ops_, dev_);
        ops_        = o.ops_;
        dev_        = o.dev_;
        slot_bytes_ = o.slot_bytes_;
        cursor_     = o.cursor_;
        slots_[0]   = o.slots_[0];
        slots_[1]   = o.slots_[1];
        stats_      = o.stats_;
        o.ops_        = nullptr;
        o.slot_bytes_ = 0u;
        o.cursor_     = 0;
        o.slots_[0]   = Slot{};
        o.slots_[1]   = Slot{};
    }
    return *this;
}

void ColdKvDmaPrefetcher::ensure_capacity(q4_dev_ops &ops, int dev, size_t min_bytes,
                                          const AllocHook &on_alloc, const FreeHook &on_free) {
    const size_t need = align_up_4k(std::max<size_t>(min_bytes, kStageAlign));
    if (slot_bytes_ >= need && slots_[0].host_pinned != nullptr && slots_[0].dev_stage != nullptr) {
        return;
    }
    if (ops_ != nullptr && slot_bytes_ > 0u) {
        flush(*ops_);
        release(ops_, dev_, on_free);
    }
    ops_ = &ops;
    dev_ = dev;
    size_t target = std::max<size_t>(need, slot_bytes_ * 2u);
    target        = align_up_4k(target);
    try {
        for (int s = 0; s < 2; ++s) {
            slots_[s].host_pinned = static_cast<uint8_t *>(ops.alloc(dev, target, q4_mem::host_pinned));
            if (on_alloc) on_alloc(target, q4_mem::host_pinned);
            slots_[s].dev_stage = ops.alloc(dev, target, q4_mem::device);
            if (on_alloc) on_alloc(target, q4_mem::device);
            slots_[s].ev = 0;
        }
    } catch (...) {
        release(&ops, dev, on_free);
        throw;
    }
    slot_bytes_         = target;
    stats_.pinned_bytes = 2u * target;
    stats_.device_bytes = 2u * target;
}

uint8_t *ColdKvDmaPrefetcher::acquire_host_slot(q4_dev_ops &ops, int dev, size_t min_bytes, int &slot_out,
                                                const AllocHook &on_alloc, const FreeHook &on_free) {
    ensure_capacity(ops, dev, min_bytes, on_alloc, on_free);
    const int s = cursor_;
    cursor_ ^= 1;
    if (slots_[s].ev != 0) {
        if (!ops.event_done(slots_[s].ev)) {
            q4_dev_wait(ops, slots_[s].ev);
            ++stats_.slot_waits;
        }
        ops.event_free(slots_[s].ev);
        slots_[s].ev = 0;
    }
    slot_out = s;
    return slots_[s].host_pinned;
}

DmaPrefetchTicket ColdKvDmaPrefetcher::submit_acquired_slot(q4_dev_ops &ops, int slot, size_t nbytes,
                                                            uint32_t block_count,
                                                            const q4_launch &compute_launch) {
    if (slot < 0 || slot > 1 || nbytes > slot_bytes_) {
        throw std::runtime_error("ColdKvDmaPrefetcher: invalid slot or payload exceeds capacity");
    }
    if (nbytes > 0u) {
        q4_launch copy_l = compute_launch;
        copy_l.queue     = q4_queue_copy;
        ops.copy(copy_l, slots_[slot].dev_stage, slots_[slot].host_pinned, nbytes);
        slots_[slot].ev = ops.event_record(copy_l);
        ops.event_wait(compute_launch, slots_[slot].ev);
    }
    ++stats_.prefetches;
    stats_.blocks_prefetched += block_count;
    stats_.bytes_dma_h2d     += nbytes;
    DmaPrefetchTicket t{};
    t.slot          = slot;
    t.dev_ptr       = slots_[slot].dev_stage;
    t.block_count   = block_count;
    t.payload_bytes = nbytes;
    return t;
}

DmaPrefetchTicket ColdKvDmaPrefetcher::prefetch_blocks_async(q4_dev_ops &ops, int dev, ColdKvStore &store,
                                                             const uint32_t *block_ids, uint32_t block_count,
                                                             const q4_launch &compute_launch,
                                                             const AllocHook &on_alloc, const FreeHook &on_free) {
    const size_t nbytes = static_cast<size_t>(block_count) * store.block_payload_bytes();
    int          slot   = 0;
    uint8_t     *hp     = acquire_host_slot(ops, dev, nbytes, slot, on_alloc, on_free);
    if (block_count > 0u) {
        store.read_blocks(block_ids, block_count, hp);
    }
    return submit_acquired_slot(ops, slot, nbytes, block_count, compute_launch);
}

DmaPrefetchTicket ColdKvDmaPrefetcher::stage_bytes_async(q4_dev_ops &ops, int dev, const uint8_t *src_host,
                                                         size_t nbytes, uint32_t block_count,
                                                         const q4_launch &compute_launch,
                                                         const AllocHook &on_alloc, const FreeHook &on_free) {
    int      slot = 0;
    uint8_t *hp   = acquire_host_slot(ops, dev, nbytes, slot, on_alloc, on_free);
    if (nbytes > 0u && src_host != nullptr) {
        std::memcpy(hp, src_host, nbytes);
    }
    return submit_acquired_slot(ops, slot, nbytes, block_count, compute_launch);
}

void ColdKvDmaPrefetcher::flush(q4_dev_ops &ops) {
    for (int s = 0; s < 2; ++s) {
        if (slots_[s].ev != 0) {
            if (!ops.event_done(slots_[s].ev)) {
                q4_dev_wait(ops, slots_[s].ev);
                ++stats_.slot_waits;
            }
            ops.event_free(slots_[s].ev);
            slots_[s].ev = 0;
        }
    }
}

void ColdKvDmaPrefetcher::release(q4_dev_ops *ops, int dev, const FreeHook &on_free) noexcept {
    q4_dev_ops *use_ops = ops ? ops : ops_;
    const int   use_dev = ops ? dev : dev_;
    if (use_ops != nullptr) {
        for (int s = 0; s < 2; ++s) {
            if (slots_[s].ev != 0) {
                try { q4_dev_wait(*use_ops, slots_[s].ev); } catch (...) {}
                try { use_ops->event_free(slots_[s].ev); } catch (...) {}
                slots_[s].ev = 0;
            }
            if (slots_[s].dev_stage != nullptr) {
                try { use_ops->release(use_dev, slots_[s].dev_stage, q4_mem::device); } catch (...) {}
                if (on_free) on_free(q4_mem::device);
                slots_[s].dev_stage = nullptr;
            }
            if (slots_[s].host_pinned != nullptr) {
                try { use_ops->release(use_dev, slots_[s].host_pinned, q4_mem::host_pinned); } catch (...) {}
                if (on_free) on_free(q4_mem::host_pinned);
                slots_[s].host_pinned = nullptr;
            }
        }
    }
    ops_                = nullptr;
    slot_bytes_         = 0u;
    cursor_             = 0;
    stats_.pinned_bytes = 0u;
    stats_.device_bytes = 0u;
}

// -----------------------------------------------------------------------------
// BoxColdAttentionPager (live BoxIndex + ColdKvStore spill/prefetch)
// -----------------------------------------------------------------------------

void BoxColdAttentionPager::configure(uint32_t n_kv_heads, uint32_t head_dim, uint32_t block_size,
                                      const BoxQueryParams &query_params, uint32_t cold_trigger_tokens) {
    BoxIndexConfig cfg{};
    cfg.n_kv_heads       = n_kv_heads;
    cfg.head_dim         = head_dim;
    cfg.block_size       = std::max<uint32_t>(1u, block_size);
    cfg.refresh_interval = 1u;
    index_               = std::make_unique<BoxIndex>(cfg);
    query_params_        = query_params;
    block_size_          = cfg.block_size;
    cold_trigger_tokens_ = cold_trigger_tokens;
    spilled_blocks_      = 0u;
}

void BoxColdAttentionPager::on_kv_appended(q4_dev_ops &ops, const q4_launch &launch,
                                           GpuStore &k_store, GpuStore &v_store,
                                           uint32_t pos0, uint32_t count) {
    if (!index_ || count == 0u) return;
    if (pos0 < index_->n_tokens()) {
        // Rewind if caller overwrote an earlier suffix.
        index_->truncate(pos0);
        const uint32_t keep_blk = pos0 / block_size_;
        if (spilled_blocks_ > keep_blk) {
            spilled_blocks_ = keep_blk;
            k_store.truncate_cold_blocks(keep_blk);
            v_store.truncate_cold_blocks(keep_blk);
        }
    }
    if (pos0 != index_->n_tokens()) return;

    std::vector<float> k_f32;
    decode_gpu_store_rows_f32(ops, launch, k_store, pos0, count, k_f32);
    index_->append_tokens(pos0, count, k_f32.data());

    // Spill any newly completed full blocks to ColdKvStore when attached with matching block_rows.
    if (k_store.has_cold_spill() && v_store.has_cold_spill() &&
        k_store.cold_store()->block_rows() == block_size_ &&
        v_store.cold_store()->block_rows() == block_size_) {
        const uint32_t full_blocks = index_->n_tokens() / block_size_;
        if (full_blocks > spilled_blocks_) {
            const uint32_t n_new = full_blocks - spilled_blocks_;
            const uint32_t r0    = spilled_blocks_ * block_size_;
            k_store.spill_blocks_to_cold(ops, launch, r0, spilled_blocks_, n_new);
            v_store.spill_blocks_to_cold(ops, launch, r0, spilled_blocks_, n_new);
            spilled_blocks_ = full_blocks;
        }
    }
}

BoxSparseDispatch BoxColdAttentionPager::prepare_attention(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                                           GpuStore &k_store, GpuStore &v_store,
                                                           const float *d_q, uint32_t n_q_heads, uint32_t seq_len,
                                                           ColdKvDmaPrefetcher &k_prefetcher,
                                                           ColdKvDmaPrefetcher &v_prefetcher,
                                                           std::vector<int32_t> &sel_pos_host_out,
                                                           const ColdKvDmaPrefetcher::AllocHook &on_alloc,
                                                           const ColdKvDmaPrefetcher::FreeHook &on_free) {
    BoxSparseDispatch out{};
    sel_pos_host_out.clear();
    if (!index_ || index_->n_blocks() == 0u || seq_len == 0u || d_q == nullptr) return out;
    if (seq_len <= cold_trigger_tokens_) return out;

    const uint32_t D = index_->config().head_dim;
    std::vector<float> q_host(static_cast<size_t>(n_q_heads) * D);
    ops.copy(launch, q_host.data(), d_q, q_host.size() * sizeof(float));
    ops.sync(launch);

    BoxQueryParams qp = query_params_;
    qp.n_q_heads      = n_q_heads;
    const BoxSelection sel = index_->select_blocks(q_host.data(), qp);
    if (sel.block_ids.empty()) return out;

    const bool use_cold_dma = k_store.has_cold_spill() && v_store.has_cold_spill() && spilled_blocks_ > 0u &&
                              k_store.cold_store()->block_rows() == block_size_ &&
                              v_store.cold_store()->block_rows() == block_size_;

    if (!use_cold_dma) {
        sel_pos_host_out.reserve(sel.block_ids.size() * block_size_);
        for (uint32_t bid : sel.block_ids) {
            const uint32_t t0 = bid * block_size_;
            const uint32_t t1 = std::min(seq_len, t0 + block_size_);
            for (uint32_t t = t0; t < t1; ++t) {
                sel_pos_host_out.push_back(static_cast<int32_t>(t));
            }
        }
        out.active    = !sel_pos_host_out.empty();
        out.k_dev     = out.active ? k_store.kernel_ptr(ops) : nullptr;
        out.v_dev     = out.active ? v_store.kernel_ptr(ops) : nullptr;
        out.sel_count = static_cast<int32_t>(sel_pos_host_out.size());
        out.packed    = false;
        return out;
    }

    // Partition selected blocks into cold-archived full blocks and optional trailing partial block.
    std::vector<uint32_t> cold_ids;
    std::vector<uint32_t> tail_ids;
    cold_ids.reserve(sel.block_ids.size());
    for (uint32_t bid : sel.block_ids) {
        if (bid < spilled_blocks_) cold_ids.push_back(bid);
        else tail_ids.push_back(bid);
    }

    const size_t rb           = k_store.row_bytes();
    const size_t blk_bytes    = static_cast<size_t>(block_size_) * rb;
    uint32_t     tail_rows    = 0u;
    for (uint32_t bid : tail_ids) {
        const uint32_t t0 = bid * block_size_;
        if (t0 < seq_len) tail_rows += std::min(seq_len - t0, block_size_);
    }
    const size_t cold_bytes  = cold_ids.size() * blk_bytes;
    const size_t total_bytes = cold_bytes + static_cast<size_t>(tail_rows) * rb;
    if (total_bytes == 0u) return out;

    // Acquire ping-pong pinned host slabs for K and V, read cold blocks directly into them,
    // append any trailing partial block rows, and launch async H2D DMA on q4_queue_copy.
    int      k_slot = 0, v_slot = 0;
    uint8_t *k_hp   = k_prefetcher.acquire_host_slot(ops, dev, total_bytes, k_slot, on_alloc, on_free);
    uint8_t *v_hp   = v_prefetcher.acquire_host_slot(ops, dev, total_bytes, v_slot, on_alloc, on_free);

    if (!cold_ids.empty()) {
        k_store.cold_store()->read_blocks(cold_ids.data(), static_cast<uint32_t>(cold_ids.size()), k_hp);
        v_store.cold_store()->read_blocks(cold_ids.data(), static_cast<uint32_t>(cold_ids.size()), v_hp);
    }
    size_t tail_off = cold_bytes;
    for (uint32_t bid : tail_ids) {
        const uint32_t t0 = bid * block_size_;
        if (t0 >= seq_len) continue;
        const uint32_t cnt = std::min(seq_len - t0, block_size_);
        k_store.download_row_range(ops, launch, t0, cnt, k_hp + tail_off);
        v_store.download_row_range(ops, launch, t0, cnt, v_hp + tail_off);
        tail_off += static_cast<size_t>(cnt) * rb;
    }

    const uint32_t n_blk = static_cast<uint32_t>(cold_ids.size() + tail_ids.size());
    const auto     kt    = k_prefetcher.submit_acquired_slot(ops, k_slot, total_bytes, n_blk, launch);
    const auto     vt    = v_prefetcher.submit_acquired_slot(ops, v_slot, total_bytes, n_blk, launch);
    ++prefetch_ops_;
    prefetch_bytes_ += 2u * total_bytes;

    sel_pos_host_out.reserve(cold_ids.size() * block_size_ + tail_rows);
    for (uint32_t bid : cold_ids) {
        const uint32_t t0 = bid * block_size_;
        for (uint32_t r = 0; r < block_size_; ++r) {
            sel_pos_host_out.push_back(static_cast<int32_t>(t0 + r));
        }
    }
    for (uint32_t bid : tail_ids) {
        const uint32_t t0 = bid * block_size_;
        if (t0 >= seq_len) continue;
        const uint32_t cnt = std::min(seq_len - t0, block_size_);
        for (uint32_t r = 0; r < cnt; ++r) {
            sel_pos_host_out.push_back(static_cast<int32_t>(t0 + r));
        }
    }

    out.active    = !sel_pos_host_out.empty();
    out.k_dev     = kt.dev_ptr;
    out.v_dev     = vt.dev_ptr;
    out.sel_count = static_cast<int32_t>(sel_pos_host_out.size());
    out.packed    = true;
    return out;
}

void BoxColdAttentionPager::rewind(uint32_t new_token_count, GpuStore *k_store, GpuStore *v_store) {
    if (index_ && new_token_count < index_->n_tokens()) {
        index_->truncate(new_token_count);
    }
    const uint32_t keep_blk = (block_size_ > 0u) ? (new_token_count / block_size_) : 0u;
    if (spilled_blocks_ > keep_blk) {
        spilled_blocks_ = keep_blk;
        if (k_store) k_store->truncate_cold_blocks(keep_blk);
        if (v_store) v_store->truncate_cold_blocks(keep_blk);
    }
}

void BoxColdAttentionPager::clear() {
    if (index_) index_->clear();
    spilled_blocks_ = 0u;
}

BoxPagerStats BoxColdAttentionPager::stats() const {
    BoxPagerStats s{};
    if (index_) {
        const auto bs     = index_->stats();
        s.total_tokens    = bs.total_tokens;
        s.total_blocks    = bs.total_blocks;
        s.queries         = bs.queries;
        s.blocks_selected = bs.blocks_selected;
    }
    s.spilled_blocks = spilled_blocks_;
    s.prefetch_ops   = prefetch_ops_;
    s.prefetch_bytes = prefetch_bytes_;
    return s;
}

// -----------------------------------------------------------------------------
// MlaFp4ColdPager (DS4 MAYA_KV_MLA_FP4 cold-page pack/spill/reload/unfold)
// -----------------------------------------------------------------------------

struct MlaFp4ColdPager::PinnedWarmCtx {
    q4_dev_ops *ops = nullptr;
    int         dev = 0;

    static void *alloc_cb(size_t bytes, void *ctx) {
        auto *c = static_cast<PinnedWarmCtx *>(ctx);
        return c->ops->alloc(c->dev, bytes, q4_mem::host_mapped);
    }
    static void free_cb(void *ptr, void *ctx) {
        auto *c = static_cast<PinnedWarmCtx *>(ctx);
        c->ops->release(c->dev, ptr, q4_mem::host_mapped);
    }
};

MlaFp4ColdPager::MlaFp4ColdPager() = default;

MlaFp4ColdPager::~MlaFp4ColdPager() {
    release();
}

MlaFp4ColdPager::MlaFp4ColdPager(MlaFp4ColdPager &&) noexcept = default;
MlaFp4ColdPager &MlaFp4ColdPager::operator=(MlaFp4ColdPager &&) noexcept = default;

void MlaFp4ColdPager::configure(uint32_t total_dim, uint32_t rope_dim, const GpuStore::ColdSpillConfig &cfg,
                                q4_dev_ops *ops, int dev) {
    release();
    if (total_dim <= rope_dim || ((total_dim - rope_dim) & 15u) != 0u) {
        throw std::runtime_error("MlaFp4ColdPager: (total_dim - rope_dim) must be a positive multiple of 16");
    }
    const size_t cold_rb = mla_fp4_cold_row_bytes(total_dim - rope_dim, rope_dim);
    ColdKvConfig ccfg{};
    ccfg.path                    = cfg.path;
    ccfg.row_bytes               = cold_rb;
    ccfg.block_rows              = std::max<uint32_t>(1u, cfg.block_rows);
    ccfg.warm_cache_bytes        = cfg.warm_cache_bytes;
    ccfg.direct_io               = cfg.direct_io;
    ccfg.require_direct_io       = cfg.require_direct_io;
    ccfg.max_coalesce_gap_blocks = cfg.max_coalesce_gap_blocks;
    ccfg.max_coalesce_span_bytes = cfg.max_coalesce_span_bytes;
    ccfg.remove_on_close         = cfg.remove_on_close;
    ccfg.storage_probe           = cfg.storage_probe;

    if (ops != nullptr && cfg.warm_cache_bytes > 0u) {
        warm_ctx_       = std::make_unique<PinnedWarmCtx>(PinnedWarmCtx{ops, dev});
        ccfg.alloc_warm = &PinnedWarmCtx::alloc_cb;
        ccfg.free_warm  = &PinnedWarmCtx::free_cb;
        ccfg.alloc_ctx  = warm_ctx_.get();
    }

    try {
        cold_ = std::make_unique<ColdKvStore>(ccfg);
    } catch (...) {
        warm_ctx_.reset();
        throw;
    }
    total_dim_      = total_dim;
    rope_dim_       = rope_dim;
    spilled_blocks_ = 0u;
}

void MlaFp4ColdPager::spill_ready_blocks(q4_dev_ops &ops, const q4_launch &launch,
                                         const GpuStore &ckv_store, uint32_t total_rows) {
    if (!cold_ || total_rows == 0u || !ckv_store.raw_ptr()) return;
    const uint32_t br          = cold_->block_rows();
    const uint32_t full_blocks = total_rows / br;
    if (full_blocks <= spilled_blocks_) return;

    const uint32_t n_blocks  = full_blocks - spilled_blocks_;
    const uint32_t row_begin = spilled_blocks_ * br;
    const uint32_t n_rows    = n_blocks * br;
    const size_t   cold_rb   = cold_->row_bytes();

    std::vector<uint8_t> packed(static_cast<size_t>(n_rows) * cold_rb);
    if (ckv_store.format() == MAYA_KV_MLA_FP4 && ckv_store.row_bytes() == cold_rb) {
        // Hot store is already packed MLA_FP4: copy directly without re-quantizing.
        ckv_store.download_row_range(ops, launch, row_begin, n_rows, packed.data());
    } else {
        std::vector<float> rows_f32;
        decode_gpu_store_rows_f32(ops, launch, ckv_store, row_begin, n_rows, rows_f32, rope_dim_);
        for (uint32_t r = 0; r < n_rows; ++r) {
            if (mla_fp4_pack_combined_row_host(total_dim_, rope_dim_,
                                               rows_f32.data() + static_cast<size_t>(r) * total_dim_,
                                               packed.data() + static_cast<size_t>(r) * cold_rb) != 0) {
                throw std::runtime_error("MlaFp4ColdPager: MLA_FP4 pack failed");
            }
        }
    }
    cold_->write_blocks(spilled_blocks_, n_blocks, packed.data());
    spilled_blocks_ = full_blocks;
    pages_spilled_ += n_blocks;
}

DmaPrefetchTicket MlaFp4ColdPager::reload_selected_rows_async(q4_dev_ops &ops, int dev, const q4_launch &launch,
                                                              const GpuStore &ckv_store,
                                                              const int32_t *sel_rows, uint32_t sel_count,
                                                              ColdKvDmaPrefetcher &prefetcher,
                                                              const ColdKvDmaPrefetcher::AllocHook &on_alloc,
                                                              const ColdKvDmaPrefetcher::FreeHook &on_free) {
    DmaPrefetchTicket empty{};
    if (!cold_ || sel_count == 0u || !sel_rows) return empty;

    const uint32_t br      = cold_->block_rows();
    const size_t   cold_rb = cold_->row_bytes();
    const size_t   hot_rb  = ckv_store.row_bytes();

    // Collect unique sorted cold block IDs needed for the selected rows.
    std::vector<uint32_t> unique_blks;
    unique_blks.reserve(sel_count);
    for (uint32_t i = 0; i < sel_count; ++i) {
        if (sel_rows[i] < 0) continue;
        const uint32_t bid = static_cast<uint32_t>(sel_rows[i]) / br;
        if (bid < spilled_blocks_) unique_blks.push_back(bid);
    }
    std::sort(unique_blks.begin(), unique_blks.end());
    unique_blks.erase(std::unique(unique_blks.begin(), unique_blks.end()), unique_blks.end());

    std::vector<uint8_t> cold_buf(unique_blks.size() * cold_->block_payload_bytes());
    std::unordered_map<uint32_t, size_t> blk_pos;
    blk_pos.reserve(unique_blks.size() * 2u);
    if (!unique_blks.empty()) {
        cold_->read_blocks(unique_blks.data(), static_cast<uint32_t>(unique_blks.size()), cold_buf.data());
        pages_reloaded_ += unique_blks.size();
        for (size_t i = 0; i < unique_blks.size(); ++i) {
            blk_pos[unique_blks[i]] = i;
        }
    }

    const size_t total_bytes = static_cast<size_t>(sel_count) * hot_rb;
    int          slot        = 0;
    uint8_t     *hp          = prefetcher.acquire_host_slot(ops, dev, total_bytes, slot, on_alloc, on_free);
    std::memset(hp, 0, total_bytes);

    std::vector<float> tmp_f32(total_dim_);
    for (uint32_t i = 0; i < sel_count; ++i) {
        const int32_t r_id = sel_rows[i];
        if (r_id < 0) continue;
        const uint32_t ur  = static_cast<uint32_t>(r_id);
        const uint32_t bid = ur / br;
        const uint32_t sub = ur % br;
        uint8_t       *dst = hp + static_cast<size_t>(i) * hot_rb;

        auto it = blk_pos.find(bid);
        if (it != blk_pos.end()) {
            const uint8_t *src = cold_buf.data() + it->second * cold_->block_payload_bytes() +
                                 static_cast<size_t>(sub) * cold_rb;
            if (ckv_store.format() == MAYA_KV_MLA_FP4 && hot_rb == cold_rb) {
                std::memcpy(dst, src, cold_rb);
            } else {
                if (mla_fp4_unfold_combined_row_host(total_dim_, rope_dim_, src, tmp_f32.data()) != 0) {
                    throw std::runtime_error("MlaFp4ColdPager: unfold failed");
                }
                if (GpuStore::encode_row_host(ckv_store.format(), total_dim_, tmp_f32.data(), dst) != 0) {
                    throw std::runtime_error("MlaFp4ColdPager: hot re-encode failed");
                }
            }
        } else if (ckv_store.raw_ptr() && ur < ckv_store.capacity()) {
            ckv_store.download_row_range(ops, launch, ur, 1u, dst);
        }
    }

    return prefetcher.submit_acquired_slot(ops, slot, total_bytes,
                                           static_cast<uint32_t>(unique_blks.size()), launch);
}

void MlaFp4ColdPager::truncate_rows(uint32_t new_row_count) {
    if (!cold_) return;
    const uint32_t keep_blk = new_row_count / cold_->block_rows();
    if (spilled_blocks_ > keep_blk) {
        spilled_blocks_ = keep_blk;
        cold_->truncate_blocks(keep_blk);
    }
}

void MlaFp4ColdPager::clear() {
    spilled_blocks_ = 0u;
    if (cold_) cold_->truncate_blocks(0u);
}

void MlaFp4ColdPager::release() noexcept {
    spilled_blocks_ = 0u;
    cold_.reset();
    warm_ctx_.reset();
}

MlaFp4PagerStats MlaFp4ColdPager::stats() const {
    MlaFp4PagerStats s{};
    s.pages_spilled  = pages_spilled_;
    s.pages_reloaded = pages_reloaded_;
    if (cold_) {
        const auto cs      = cold_->stats();
        s.disk_write_bytes = cs.disk_write_bytes;
        s.warm_hits        = cs.warm_hits;
        s.warm_misses      = cs.warm_misses;
        s.direct_io_active = cs.direct_io_active;
    }
    return s;
}

}  // namespace maya::kv
