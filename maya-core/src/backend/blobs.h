// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/blobs.md
#pragma once
#include "q4_dev.h"

namespace q4 {
// Setup is serial. Once published, handles are stable for the whole context.
// Load and lookup may allocate. Submission only reads the stored entries.
template<class Module, class Function>
struct blob_store {
    struct image {
        int dev;
        uint64_t max_local;
        Module native;
    };
    struct entry {
        uint32_t module;
        size_t bytes;
        Function native;
    };
    std::vector<image> images;
    std::vector<entry> entries;

    image &lookup(uint32_t id, const char *name, size_t bytes) {
        if (!id || id > images.size() || !name || !*name || !bytes || bytes > 4096)
            throw q4::error("invalid blob lookup");
        return images[id - 1];
    }

    const Function &check(const q4_launch &l, uint32_t fn, uint32_t grid, uint32_t block,
                          const void *args, size_t bytes, uint32_t lds) const {
        if (!fn || fn > entries.size()) throw q4::error("invalid blob function");
        const auto &f = entries[fn - 1];
        const auto &m = images[f.module - 1];
        if (m.dev != l.dev || l.queue != q4_queue_compute || !grid || !block || block > 1024 ||
            !args || bytes != f.bytes || lds > m.max_local)
            throw q4::error("invalid blob launch");
        return f.native;
    }
};
} // namespace q4
