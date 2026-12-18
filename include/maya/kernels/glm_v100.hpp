// include/maya/kernels/glm_v100.hpp - dedicated Volta (sm_70) kernels for GLM-5.3-Flash.
//
// Compiled ONLY when sm_70 is in CMAKE_CUDA_ARCHITECTURES (with CUDA_ARCHITECTURES "70"); all other builds
// (RTX sm_75+, CUDA 13+, HIP, SYCL) link glm_v100_stub.cpp so non-Volta binaries have zero added device code.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::kernels::glmf {
struct MvJob;
struct KdaPrepArgs;
}  // namespace maya::kernels::glmf

namespace maya::kernels::glm_v100 {

/// True when this binary was linked with the sm_70 Volta kernel TU (false on stubs / HIP / SYCL / CUDA 13+).
bool compiled() noexcept;

/// True when CUDA device `dev` is Volta (compute capability 7.0) and this binary includes the Volta kernels.
bool is_sm70_device(int dev) noexcept;

/// True when device `dev` (sm_70) has the dynamic shared memory attributes configured for Volta grouped WMMA.
bool gemm_iq_f16_grouped_supported(int dev) noexcept;

/// Volta FP16 tensor-core grouped expert GEMM for IQ2_XXS (16), IQ3_XXS (18), and IQ2_S (22).
/// When h_bounds is provided, compacts non-empty tiles into 4 exact per-expert row buckets
/// (<=16: BM16, 17..32: BM32, 33..64: BM64, >64: BM64xMT4) with zero wasted thread blocks.
/// Returns false without launching if unsupported.
bool gemm_iq_f16_grouped(int ggml_type, const void* W, size_t expert_bytes, int n_out, int K, const void* X, int ldx,
                         const int32_t* bounds, int n_experts, int max_rows, float* Y, int ldy, void* stream,
                         int avg_rows = 0, const int32_t* h_bounds = nullptr);

/// Volta FP16 tensor-core sparse MLA prompt attention (kv_lora == 512, n_head % 16 == 0, FP16 high+low split).
bool mla_attn_wmma(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max,
                   int n_head, int kv_lora, float scale, int T, float* ctx, void* stream, bool lat_q8);

/// Volta 8-token tiled warp-shuffle KDA prompt recurrence (same FP32 math as kda_rec_split, 1 barrier per 8 tokens).
bool kda_rec_split(float* q, float* k, float* v, float* g1_raw, const float* dt_bias, const float* ssm_a,
                   float lower_bound, const float* beta_raw, float* state, const float* g2_raw, const float* norm_w,
                   float eps, int n_head, int T, void* out16, void* stream);

/// Volta BF16 -> FP16 weight conversion and head-packed F32 -> FP16 activation packing for FP16-TC MLA GEMMs.
bool bf16_to_f16(const uint16_t* src, uint16_t* dst, int64_t n, void* stream);
bool pack_heads_f16(const float* src, uint16_t* dst, int T, int n_head, int D, void* stream);

/// Volta sm_70 decode kernels (bit-identical math to glm_fast.cu; return false to fall back).
bool mv_q6_k(const glmf::MvJob* jobs, int n, const int* skip, void* stream);
bool mvc_q6_k(const glmf::MvJob* jobs, int n, int nc, const int* skip, void* stream);
bool kda_prep(const glmf::KdaPrepArgs& a, void* stream);

/// Volta sm_70 direct GPU-to-GPU P2P all-reduce descriptors and launchers (deterministic rank order 0..n-1).
struct TpArDesc {
    float* peer_recv[8] = {};      // per rank p: [4 slots][n ranks][stride] floats on GPU p
    unsigned* peer_flag[8] = {};   // per rank p: [4 slots][n ranks][16] unsigned on GPU p (64B stride)
    unsigned* d_seq = nullptr;     // local device sequence counter (graph-capturable: no changing host args)
    int rank = 0;
    int n = 0;
    int n_elem = 0;                // must be multiple of 4
    int stride = 0;                // floats per rank slot (multiple of 4)
};

struct TpArRowsDesc {
    void* peer_rs[8] = {};         // per rank p: [2 slots][n ranks][slice_cap * E] (uint16_t bf16 or float)
    void* peer_ag[8] = {};         // per rank p: [2 slots][n ranks][slice_cap * E] (uint16_t bf16 or float)
    void* local_src = nullptr;     // local GPU pack buffer [4096 * E] uint16_t (for BF16 DMA RS)
    unsigned* peer_flag[8] = {};   // per rank p: [4 slots][n ranks][16] unsigned on GPU p
    unsigned* d_seq = nullptr;     // local device call counter (incremented per barrier)
    int peer_dev[8] = {};          // CUDA device id per rank (for cudaMemcpyPeerAsync ring DMA)
    int rank = 0;
    int n = 0;
    int E = 0;                     // row width (multiple of 8)
    int slice_cap = 0;             // max rows per rank slice
    int slot = 0;                  // double-buffer slot (0 or 1, host-tracked in lockstep across ranks)
    bool use_f32 = false;          // false: BF16 2-stage RS+AG (default, 2x PCIe speed, full F32 range); true: F32
};

bool tp_ar_f32(const TpArDesc& d, float* buf, void* stream);
bool tp_ar_rows(const TpArRowsDesc& d, float* buf, int T, void* stream);

}  // namespace maya::kernels::glm_v100
