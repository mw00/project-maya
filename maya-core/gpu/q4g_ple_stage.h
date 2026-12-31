// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4g_ple_stage.h - double-buffered asynchronous H2D staging helper for direct-I/O PLE / side-table rows.
//
// Reads requested rows from a maya::side::Reader (O_DIRECT + bounded LRU cache, zero full-table RAM copy) into
// page-locked host staging memory (q4_mem::host_pinned), launches asynchronous H2D DMA on q4_queue_copy, and
// synchronises q4_queue_compute with a device event so compute kernels observe the staged rows without stalling
// the host. Supports both:
//   - stage_decoded_async: host-decoded FP32 rows -> async H2D -> dst_dev
//   - stage_raw_async:     raw encoded rows -> async H2D -> dst_raw_dev (followed by GPU q4g_side_decode)

#pragma once

#include "../include/maya/side_table.h"
#include "../q4_dev.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

class q4g_ple_stager {
  public:
    struct stats_t {
        uint64_t batches_staged = 0;
        uint64_t rows_staged    = 0;
        uint64_t bytes_h2d      = 0;
        uint64_t slot_waits     = 0;
    };

    q4g_ple_stager(q4_dev_ops & ops, int dev, size_t max_rows, size_t max_row_bytes, size_t n_slots = 2) :
        ops_(ops), dev_(dev), max_rows_(max_rows), max_row_bytes_(max_row_bytes) {
        if (max_rows == 0 || max_row_bytes == 0 || n_slots == 0) {
            throw q4::error("ple_stager: max_rows, max_row_bytes, and n_slots must be positive");
        }
        slot_bytes_ = max_rows_ * max_row_bytes_;
        slots_.resize(n_slots);
        try {
            for (slot & s : slots_) {
                s.host_pinned = static_cast<uint8_t *>(ops_.alloc(dev_, slot_bytes_, q4_mem::host_pinned));
                s.ev          = -1;
                s.comp_ev     = -1;
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~q4g_ple_stager() { cleanup(); }

    q4g_ple_stager(const q4g_ple_stager &)             = delete;
    q4g_ple_stager & operator=(const q4g_ple_stager &) = delete;

    // Gathers decoded FP32 rows via reader into a pinned ring slot, copies asynchronously H2D on q4_queue_copy,
    // and orders compute_launch after the DMA via a device event.
    void stage_decoded_async(maya::side::Reader & reader, const uint32_t * row_ids, size_t n_rows, float * dst_dev,
                             const q4_launch & compute_launch, bool prefetch = true) {
        if (n_rows == 0) {
            return;
        }
        if (row_ids == nullptr || dst_dev == nullptr) {
            throw q4::error("ple_stager: missing row_ids or dst_dev");
        }
        const size_t row_f32_bytes = (size_t) reader.table().values * sizeof(float);
        const size_t total_bytes   = n_rows * row_f32_bytes;
        if (total_bytes > slot_bytes_) {
            throw q4::error("ple_stager: decoded batch exceeds pinned staging capacity");
        }
        if (compute_launch.dev != dev_) {
            throw q4::error("ple_stager: launch device mismatch");
        }

        slot & s = acquire_slot();
        reader.gather(row_ids, n_rows, reinterpret_cast<float *>(s.host_pinned), prefetch);
        submit_copy(s, dst_dev, total_bytes, n_rows, compute_launch);
    }

    // Pins raw encoded rows via reader, packs raw bytes into a pinned ring slot, unpins immediately, copies
    // asynchronously H2D on q4_queue_copy, and orders compute_launch after the DMA via a device event.
    void stage_raw_async(maya::side::Reader & reader, const uint32_t * row_ids, size_t n_rows, uint8_t * dst_raw_dev,
                         const q4_launch & compute_launch, bool prefetch = true) {
        if (n_rows == 0) {
            return;
        }
        if (row_ids == nullptr || dst_raw_dev == nullptr) {
            throw q4::error("ple_stager: missing row_ids or dst_raw_dev");
        }
        const size_t enc_bytes   = (size_t) reader.table().encoded;
        const size_t total_bytes = n_rows * enc_bytes;
        if (total_bytes > slot_bytes_) {
            throw q4::error("ple_stager: raw batch exceeds pinned staging capacity");
        }
        if (compute_launch.dev != dev_) {
            throw q4::error("ple_stager: launch device mismatch");
        }

        slot & s = acquire_slot();
        reader.read_raw(row_ids, n_rows, s.host_pinned, prefetch);
        submit_copy(s, dst_raw_dev, total_bytes, n_rows, compute_launch);
    }

    // Two-phase raw staging: acquire pinned slot on main thread, fill via CPU O_DIRECT reader on worker thread,
    // then submit async H2D DMA on main thread right before the first consuming GPU layer.
    uint8_t * acquire_raw_slot(size_t total_bytes, const q4_launch & compute_launch, size_t * out_slot_idx) {
        if (total_bytes > slot_bytes_) {
            throw q4::error("ple_stager: raw batch exceeds pinned staging capacity");
        }
        if (compute_launch.dev != dev_) {
            throw q4::error("ple_stager: launch device mismatch");
        }
        const size_t idx = cursor_;
        slot & s = acquire_slot();
        if (out_slot_idx) *out_slot_idx = idx;
        return s.host_pinned;
    }

    void submit_raw_slot(size_t slot_idx, void * dst_raw_dev, size_t total_bytes, size_t n_rows,
                         const q4_launch & compute_launch) {
        if (slot_idx >= slots_.size()) {
            throw q4::error("ple_stager: invalid raw slot index");
        }
        submit_copy(slots_[slot_idx], dst_raw_dev, total_bytes, n_rows, compute_launch);
    }

    void submit_raw_slice(size_t slot_idx, size_t byte_off, void * dst_raw_dev, size_t bytes, size_t n_rows,
                          const q4_launch & compute_launch, bool finish_slot) {
        if (slot_idx >= slots_.size()) {
            throw q4::error("ple_stager: invalid raw slot index");
        }
        slot & s = slots_[slot_idx];
        ops_.copy(compute_launch, dst_raw_dev, s.host_pinned + byte_off, bytes);
        if (finish_slot) {
            s.ev = ops_.event_record(compute_launch);
        }
        ++stats_.batches_staged;
        stats_.rows_staged += n_rows;
        stats_.bytes_h2d += bytes;
    }

    // Waits for all pending H2D DMA transfers in the ring.
    void flush() {
        for (slot & s : slots_) {
            if (s.ev >= 0) {
                if (!ops_.event_done(s.ev)) {
                    q4_dev_wait(ops_, s.ev);
                    ++stats_.slot_waits;
                }
                ops_.event_free(s.ev);
                s.ev = -1;
            }
            if (s.comp_ev >= 0) {
                ops_.event_free(s.comp_ev);
                s.comp_ev = -1;
            }
        }
    }

    stats_t stats() const { return stats_; }
    size_t  slot_bytes() const { return slot_bytes_; }
    size_t  n_slots() const { return slots_.size(); }

  private:
    struct slot {
        uint8_t * host_pinned = nullptr;
        int       ev          = -1;
        int       comp_ev     = -1;
    };

    slot & acquire_slot() {
        slot & s = slots_[cursor_];
        cursor_  = (cursor_ + 1u) % slots_.size();
        if (s.ev >= 0) {
            if (!ops_.event_done(s.ev)) {
                q4_dev_wait(ops_, s.ev);
                ++stats_.slot_waits;
            }
            ops_.event_free(s.ev);
            s.ev = -1;
        }
        if (s.comp_ev >= 0) {
            ops_.event_free(s.comp_ev);
            s.comp_ev = -1;
        }
        return s;
    }

    void submit_copy(slot & s, void * dst_dev, size_t bytes, size_t n_rows, const q4_launch & compute_launch) {
        q4_launch copy_l = compute_launch;
        copy_l.queue     = q4_queue_copy;
        // Order copy_l after prior compute kernels on compute_launch so consecutive
        // prefill chunks never overwrite dst_dev while compute is still reading it.
        // Keep comp_ev alive on the slot until s.ev completes on copy_l so neither
        // HIP nor CUDA can recycle the event handle while copy_l still references it.
        s.comp_ev = ops_.event_record(compute_launch);
        ops_.event_wait(copy_l, s.comp_ev);
        ops_.copy(copy_l, dst_dev, s.host_pinned, bytes);
        s.ev = ops_.event_record(copy_l);
        ops_.event_wait(compute_launch, s.ev);
        ++stats_.batches_staged;
        stats_.rows_staged += n_rows;
        stats_.bytes_h2d += bytes;
    }

    void cleanup() {
        for (slot & s : slots_) {
            if (s.ev >= 0) {
                try {
                    q4_dev_wait(ops_, s.ev);
                } catch (...) {
                }
                try {
                    ops_.event_free(s.ev);
                } catch (...) {
                }
                s.ev = -1;
            }
            if (s.comp_ev >= 0) {
                try {
                    ops_.event_free(s.comp_ev);
                } catch (...) {
                }
                s.comp_ev = -1;
            }
            if (s.host_pinned != nullptr) {
                try {
                    ops_.release(dev_, s.host_pinned, q4_mem::host_pinned);
                } catch (...) {
                }
                s.host_pinned = nullptr;
            }
        }
        slots_.clear();
    }

    q4_dev_ops &          ops_;
    int                   dev_           = 0;
    size_t                max_rows_      = 0;
    size_t                max_row_bytes_ = 0;
    size_t                slot_bytes_    = 0;
    size_t                cursor_        = 0;
    std::vector<slot>     slots_;
    std::vector<uint32_t> pin_slots_;
    stats_t               stats_{};
};
