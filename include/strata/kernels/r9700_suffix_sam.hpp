// include/strata/kernels/r9700_suffix_sam.hpp - R9700 (gfx1201) GPU-resident 128K multi-order
// (16/12/8/5/3/2-gram) recency-ring hash-chain suffix index with multi-branch continuation output.
//
// Strictly opt-in under STRATA_R9700_Q4=1 on Radeon AI PRO R9700 (gfx1201, >=30 GiB, 32 WGP).
// Provides:
//   - < 1.5 ms full 128K (131,072-token) prompt ingest across all 6 n-gram orders
//   - < 20 us HIP-Graph-capturable incremental decode ingest & root/batched prefix queries
//   - Exact longest-suffix matching (up to 64 tokens) + up to 3 distinct continuation branches
//     (next_tok, source_pos, count, last_pos, cont_toks[28]) per query.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels {

struct R9700GpuSamBranch {
    static constexpr int kMaxCont = 28;
    int32_t  next_tok   = -1;
    uint32_t source_pos = 0;
    uint32_t count      = 0;
    uint32_t last_pos   = 0;
    int32_t  cont_len   = 0;
    int32_t  cont_toks[kMaxCont] = {};
};

struct R9700GpuSamResult {
    static constexpr int kMaxBranches = 3;
    int32_t  match_len           = 0;
    uint32_t occ_count           = 0;
    uint32_t most_recent_end_pos = 0;
    int32_t  n_branches          = 0;
    R9700GpuSamBranch branches[kMaxBranches];
};

struct R9700GpuSuffixSam {
    static constexpr int kNumOrders    = 6;
    static constexpr int kBuckets      = 131072;   // 1 << 17 buckets per order
    static constexpr int kBucketMask   = kBuckets - 1;
    static constexpr int kDefaultCap   = 135168;   // 128K prompt + 4K output
    static constexpr int kMaxMatch     = 64;
    static constexpr int kMaxBatchQ    = 16;
    static constexpr int kMaxExtra     = 16;

    int32_t* d_ring     = nullptr;  // [ring_cap] token history
    int32_t* d_head     = nullptr;  // [kNumOrders * kBuckets] hash-chain heads (-1 = empty)
    int32_t* d_latest   = nullptr;  // [kNumOrders * kBuckets] exact atomicMax recency head (-1 = empty)
    int32_t* d_prev     = nullptr;  // [kNumOrders * ring_cap] hash-chain prev pointers (-1 = end)
    int32_t* d_ring_len = nullptr;  // [1] device-resident ring length
    int32_t* d_stage    = nullptr;  // [64] device-side host-ingest staging buffer
    int32_t* h_stage    = nullptr;  // [64] pinned host staging buffer (zero-stall async DMA)
    R9700GpuSamResult* d_res = nullptr;  // [kMaxBatchQ] device output results
    int ring_cap = 0;
    int ring_len = 0;

    bool init(int max_ctx, cudaStream_t s);
    void reset(cudaStream_t s);
    void destroy();

    /// Bulk host prompt ingest (wave-chunked parallel GPU kernel across 16/12/8/5/3/2-gram orders).
    void ingest_host(const int32_t* h_toks, int n, cudaStream_t s);

    /// Small incremental host ingest (n <= 64, reads/updates *d_ring_len on device).
    void ingest_host_dyn(const int32_t* h_toks, int n, cudaStream_t s);

    /// Bulk device token ingest.
    void ingest_dev(const int32_t* d_toks, int n, cudaStream_t s);

    /// 100% HIP/CUDA-Graph capturable incremental ingest of `*d_keep` (<= max_n) committed tokens.
    void ingest_dev_keep(const int32_t* d_toks, const int32_t* d_keep, int max_n, cudaStream_t s);

    /// Query longest suffix + top-3 continuation branches at current ring tail on device (HIP-Graph safe).
    void query_root_dev(int min_match, int max_cont, R9700GpuSamResult* d_out, cudaStream_t s);

    /// Batched query for `n_queries` (<= kMaxBatchQ) speculative prefix extensions in ONE GPU launch.
    /// Query q extends ring tail with d_extra[q * extra_stride .. q * extra_stride + d_extra_len[q] - 1].
    void query_batch_dev(int n_queries,
                         const int32_t* d_extra,
                         const int32_t* d_extra_len,
                         int extra_stride,
                         int min_match,
                         int max_cont,
                         R9700GpuSamResult* d_out,
                         cudaStream_t s);

    /// Synchronous host convenience wrapper for root query.
    bool query_root_host(int min_match, int max_cont, R9700GpuSamResult& h_out, cudaStream_t s);
};

}  // namespace strata::kernels
