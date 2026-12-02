// src/ling/ling_kv_reuse.hpp - keeping a long prompt's expanded MLA keys / values between its chunks.
//
// The prompt's MLA attention expands the latent cache into per-head keys (K_nope = W_kb lat) and values (V = W_vb lat)
// one tile of kTile positions at a time, and did so again for every chunk of the prompt: a 200K prompt in 2048-token
// chunks expanded its first tiles about a hundred times.  A full tile's expansion depends only on the latent rows of its
// positions (written once, never changed while the prompt is read) and the layer's weights, and is the same GEMM (same
// shape, same aligned output) whether it is written to the chunk's scratch or to this store, so a tile kept here and
// read by later chunks is the same bits as one expanded again.
//
// The store lives only while one prompt is read (allocated at its start, freed at its end), in VRAM that the start plan
// left free: free VRAM less the plan's reserve, the prompt's own transient allocations and a share of the card kept
// for the driver and the BLAS library.  Where that is too small for one tile a layer, nothing is kept and every chunk
// expands as before.  The earliest tiles are kept first: they are read by the most chunks.
//
// Optional precision (LING_EXPANDED_KV=fp8|q8|nvfp4|rk4v4): K_nope and V are stored compressed, then decoded into
// the same FP16 scratch tile before cuBLAS.  The attention kernels and their arithmetic are unchanged; only the kept
// copy is smaller.  f16 (the default) keeps today's exact bytes.
//
// Host code only, no CUDA: tests/ling_unit_test.cpp runs it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ling::kv_reuse {

constexpr int kTile = 1024;   // the prompt attention's key tile (BK) - only full tiles are kept
constexpr int kF16 = 0;       // K_nope / V as FP16 (the original layout)
constexpr int kFp8 = 1;       // K_nope / V as FP8 E4M3 + one FP32 scale a row
constexpr int kQ8 = 2;        // Q8_0-like: 32 int8 codes + one FP16 scale a group of 32
constexpr int kNvFp4 = 3;     // NVFP4: 16 E2M1 codes + one E4M3 scale a group of 16
constexpr int kRk4v4 = 4;     // rotated Lloyd-Max 4-bit: 64 codes + one FP16 scale a group of 64

/// Bytes of one K_nope or V row for a format.  Zero means the format cannot represent `cols`
/// (the group sizes must divide it; kv_reuse_begin falls back to f16 when this happens).
inline size_t row_bytes(int fmt, int cols) {
    if (cols <= 0) return 0;
    switch (fmt) {
    case kF16: return (size_t) cols * 2u;
    case kFp8: return (size_t) cols;
    case kQ8: return (cols % 32 == 0) ? (size_t) (cols / 32) * 34u : 0u;
    case kNvFp4: return (cols % 16 == 0) ? (size_t) (cols / 16) * 9u : 0u;
    case kRk4v4: return (cols == 128) ? 68u : 0u;   // the H128 codec is fixed at D=128
    default: return 0;
    }
}

inline bool supported(int fmt, int qk_nope, int v_head) {
    return row_bytes(fmt, qk_nope) != 0 && row_bytes(fmt, v_head) != 0;
}

struct Layout {
    size_t k_off = 0;    // K_nope [H][kTile][qk_nope]
    size_t v_off = 0;    // V      [H][kTile][v_head]
    size_t ks_off = 0;   // K scale [H][kTile] floats (FP8 only)
    size_t vs_off = 0;   // V scale [H][kTile] floats (FP8 only)
    size_t bytes = 0;    // whole kept tile, including any padding
};

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

/// Bytes and offsets of one kept tile.  FP8 keeps its row scales in separate arrays (256-byte
/// aligned); Q8/NVFP4/rk4v4 embed their scales in each row, so ks_off/vs_off stay zero.
inline Layout layout(int n_head, int qk_nope, int v_head, int fmt = kF16) {
    Layout l;
    const size_t rows = (size_t) n_head * (size_t) kTile;
    const size_t kr = row_bytes(fmt, qk_nope), vr = row_bytes(fmt, v_head);
    if (kr == 0 || vr == 0) return l;
    const size_t k_bytes = rows * kr;
    const size_t v_bytes = rows * vr;
    l.k_off = 0;
    l.v_off = align256(k_bytes);
    if (fmt == kFp8) {
        l.ks_off = align256(l.v_off + v_bytes);
        l.vs_off = l.ks_off + rows * sizeof(float);
        l.bytes = align256(l.vs_off + rows * sizeof(float));
    } else {
        l.bytes = align256(l.v_off + v_bytes);
    }
    return l;
}

/// Bytes of one kept tile (FP16 by default, matching the original layout exactly).
inline size_t tile_bytes(int n_head, int qk_nope, int v_head, int fmt = kF16) {
    return layout(n_head, qk_nope, v_head, fmt).bytes;
}

struct Plan {
    int tiles_per_layer = 0;   // tiles kept for each MLA layer of this GPU (0 = nothing kept)
    size_t bytes = 0;          // the store's size
};

/// How many tiles to keep a layer on one GPU for a prompt of n tokens from pos0, read in chunks of `chunk`.
/// free_b: the GPU's free VRAM now; keep_b: VRAM that must stay free (plan reserve + the prompt's own allocations);
/// total_b: the card's memory (1/32 of it is left for the driver / BLAS workspaces); cap_b: optional total store cap
/// (SIZE_MAX = no cap).  `fmt` selects the kept tile's layout.
inline Plan plan(int n_mla_layers, int n_head, int qk_nope, int v_head, int pos0, int n, int chunk, size_t free_b,
                 size_t keep_b, size_t total_b, size_t cap_b = std::numeric_limits<size_t>::max(), int fmt = kF16) {
    Plan p;
    if (n_mla_layers <= 0 || n <= 0 || chunk <= 0) return p;
    if (n <= chunk) return p;   // one chunk: no tile is read twice
    // A kept tile is read again by a later chunk only if it was full before the last chunk started
    const int64_t last_chunk_start = (int64_t) pos0 + (int64_t) ((n - 1) / chunk) * (int64_t) chunk;
    const int64_t useful = last_chunk_start / kTile;
    if (useful <= 0) return p;
    const size_t headroom = total_b / 32u;
    const size_t need_keep = keep_b + headroom;
    if (free_b <= need_keep) return p;
    const size_t tb = tile_bytes(n_head, qk_nope, v_head, fmt);
    if (tb == 0) return p;
    size_t budget = free_b - need_keep;
    if (cap_b != std::numeric_limits<size_t>::max()) budget = std::min(budget, cap_b);
    const size_t per_layer = budget / (size_t) n_mla_layers;
    const int64_t fit = (int64_t) (per_layer / tb);
    p.tiles_per_layer = (int) std::min<int64_t>(useful, fit);
    if (p.tiles_per_layer <= 0) {
        p.tiles_per_layer = 0;
        return p;
    }
    p.bytes = (size_t) p.tiles_per_layer * tb * (size_t) n_mla_layers;
    return p;
}

}  // namespace ling::kv_reuse
