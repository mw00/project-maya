// include/maya/kernels/qsa.hpp - a QSA layer's geometry and the layout of its per-token step buffer.
#pragma once

#include <cstdint>

namespace maya::kernels {

/// Geometry of one QSA layer.
struct QsaShapes {
    int64_t n_head = 0;     ///< query heads (24).  n_head must be a multiple of n_head_kv
    int64_t n_head_kv = 0;  ///< key/value heads (2).  The q -> kv map is `q / (n_head/n_head_kv)`, NOT `q % kv`
    int64_t head_dim = 0;   ///< 256, and must be a multiple of 4
    int64_t n_rot = 0;      ///< 64 rotated dims of head_dim (and of idx_dim), NEOX pairs
    int64_t idx_n_head = 0; ///< indexer query heads (4)
    int64_t idx_dim = 0;    ///< indexer key width (128)
    int64_t idx_block = 0;  ///< r = 4: the indexer pools one key per 4 cells
    int64_t idx_top_k = 0;  ///< 2048 cells of selection budget
    int64_t page_size = 0;  ///< KV page granule in CELLS; 1 is a legal unpaged configuration
};

/// The per-token values a capturable QSA kernel reads: `step` is (kStepCount,) int32 in DEVICE memory.
enum QsaStep : int {
    kStepPos = 0,     ///< the new cell's sequence position
    kStepNKv = 1,     ///< pos + 1: how many cells are in the cache
    kStepNBid = 2,    ///< n_kv / idx_block: how many blocks have COMPLETED
    kStepWidth = 3,   ///< min(n_kv, idx_top_k + idx_block - 1): how many cells the selection returns
    kStepCount = 4,
};

}  // namespace maya::kernels
