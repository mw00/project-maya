// include/strata/prefill/gdn_chunk_layout.hpp - shared-memory layout arithmetic for the FP32 GDN chunk scan.
#pragma once

#include <cstddef>

namespace strata::prefill {

enum class GdnKktLayout { Padded, Swizzled };

/// CUDA Turing has a 64 KiB opt-in block limit; its padded KKT tiles need 66,048 B.
constexpr GdnKktLayout gdn_kkt_cuda_layout(int compute_capability) {
    return compute_capability == 75 ? GdnKktLayout::Swizzled : GdnKktLayout::Padded;
}

constexpr std::size_t gdn_kkt_smem_bytes(int state_size, GdnKktLayout layout) {
    return 2u * 64u * (std::size_t) (state_size + (layout == GdnKktLayout::Padded ? 1 : 0)) * sizeof(float);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_GDN_CHUNK_HD __host__ __device__
#else
#define STRATA_GDN_CHUNK_HD
#endif

template<GdnKktLayout Layout>
STRATA_GDN_CHUNK_HD constexpr int gdn_kkt_index(int row, int col, int state_size) {
    const int stride = state_size + (Layout == GdnKktLayout::Padded ? 1 : 0);
    const int in_row = Layout == GdnKktLayout::Swizzled ? (col ^ (row & 31)) : col;
    return row * stride + in_row;
}

#undef STRATA_GDN_CHUNK_HD

} // namespace strata::prefill
