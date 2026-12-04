// src/prefill/moe_mmq.cu - see include/maya/prefill/moe_mmq.hpp.  llama.cpp's MMQ (ggml-cuda, MIT) is compiled
// from the pinned llama.cpp checkout the build already takes ggml from; src/prefill/ggml_cuda_host.cu supplies the
// few host symbols of ggml-cuda.cu it references.
#include "maya/prefill/moe_mmq.hpp"
#include "maya/core/qwen_variant.hpp"
#include "maya/prefill/failure.hpp"

#include "common.cuh"
#include "convert.cuh"
#include "mmq.cuh"
#include "quantize.cuh"

#include <atomic>   // glm-dsa B15.2: the refused products' count
#include <cstdio>
#include <cstdlib>

namespace maya::prefill::mmq {
namespace {

// A failed launch (an allocation, most of the time) ends this request, not the process: the reason is thrown and
// the caller turns it into an error for the request (include/maya/prefill/failure.hpp).
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill mmq: %s: %s\n", what, cudaGetErrorString(e));
        maya::prefill::fail(std::string("prefill mmq: ") + what + ": " + cudaGetErrorString(e));
    }
}

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

__global__ void copy16_kernel(const uint4* __restrict__ a, int64_t na, const uint4* __restrict__ b, int64_t nb,
                              uint4* __restrict__ ab_dst, const uint4* __restrict__ c, int64_t nc, uint4* __restrict__ c_dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < na) ab_dst[i] = a[i];
    else if (i < na + nb) ab_dst[i] = b[i - na];
    else if (i < na + nb + nc) c_dst[i - na - nb] = c[i - na - nb];
}
__global__ void copy1_kernel(const uint8_t* __restrict__ a, int64_t na, const uint8_t* __restrict__ b, int64_t nb,
                             uint8_t* __restrict__ ab_dst, const uint8_t* __restrict__ c, int64_t nc, uint8_t* __restrict__ c_dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < na) ab_dst[i] = a[i];
    else if (i < na + nb) ab_dst[i] = b[i - na];
    else if (i < na + nb + nc) c_dst[i - na - nb] = c[i - na - nb];
}

// Strata blob, from the compiled geometry: gate/up codes [2*FF][N/4 B, rows g0,u0,g1,u1,...], down codes
// [N][FF/4 B], gate/up scales [2*FF][N/64] f16, down scales [N][FF/64] f16 (the layout of prefill/kernels.cu's
// blob_dequant_kernel).  A GGUF Q2_0 block is {f16 d; 16 code bytes} with the same 2-bit codes in the same order,
// so a block is a scale and a 16-byte run of codes.
__global__ void maya_q2_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu, uint16_t* __restrict__ dn) {
    constexpr size_t N = (size_t) qwen_geom::n_embd, FF = (size_t) qwen_geom::n_ff;
    constexpr size_t ROW_GU = N / 4, ROW_D = FF / 4;         // code bytes per row
    constexpr int B_GU = (int) (N / 64), B_D = (int) (FF / 64);   // blocks per row
    constexpr size_t O_D_CODES = 2 * FF * ROW_GU;
    constexpr size_t O_GU_SC = O_D_CODES + N * ROW_D;
    constexpr size_t O_D_SC = O_GU_SC + 2 * FF * B_GU * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one GGUF block
    const int64_t n_gu = (int64_t) 2 * FF * B_GU, n_d = (int64_t) N * B_D;
    const uint8_t* codes;
    const uint16_t* scale;
    uint16_t* out;
    if (i < n_gu) {
        const int64_t row = i / B_GU, b = i % B_GU;
        codes = blob + row * ROW_GU + b * 16;
        scale = (const uint16_t*) (blob + O_GU_SC) + row * B_GU + b;
        out = gu + i * 9;
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / B_D, b = j % B_D;
        codes = blob + O_D_CODES + row * ROW_D + b * 16;
        scale = (const uint16_t*) (blob + O_D_SC) + row * B_D + b;
        out = dn + j * 9;
    } else {
        return;
    }
    const uint4 q = *(const uint4*) codes;
    const uint16_t* qh = (const uint16_t*) &q;
    out[0] = *scale;
#pragma unroll
    for (int k = 0; k < 8; ++k) out[1 + k] = qh[k];
}

__global__ void swiglu_kernel(const float* __restrict__ gu, float* __restrict__ h, int64_t rows, int64_t n_ff,
                              bool interleaved) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i % n_ff;
    const float* row = gu + r * 2 * n_ff;
    const float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
    h[i] = g / (1.0f + __expf(-g)) * u;
}

__global__ void iota_kernel(int32_t* dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (int32_t) i;
}

unsigned blocks(int64_t n) { return (unsigned) ((n + 255) / 256); }

}  // namespace

bool built() { return true; }

bool supported(int t) {
    switch ((ggml_type) t) {
        case GGML_TYPE_Q2_0: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q8_0:   // the draft layer's dense matrices (E-9)
        case GGML_TYPE_IQ1_S:  // GLM-5.3-Flash's IQ1_S experts
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
            return true;   // (the Maya quants' candidates; IQ1_M has no MMQ)
        default:
            return false;
    }
}

size_t matrix_bytes(int t, int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (cols / ggml_blck_size((ggml_type) t)) * ggml_type_size((ggml_type) t);
}

size_t q8_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) pad512(cols) * sizeof(block_q8_1_mmq) / (4 * QK8_1) + 128 * sizeof(block_q8_1_mmq);
}

size_t q8_block_bytes() { return sizeof(block_q8_1_mmq); }

void quantize(const float* x, const int32_t* ids, void* xq, int t, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0) return;
    quantize_mmq_q8_1_cuda(x, ids, xq, (ggml_type) t, cols, ld, rows * ld, rows * ld, pad512(cols), rows, 1, 1,
                           (cudaStream_t) stream);
    ck(cudaGetLastError(), "quantize");
}

Context::Context() {
    int dev = 0;
    cudaGetDevice(&dev);
    ctx_ = new ggml_backend_cuda_context(dev);
}
Context::~Context() { delete (ggml_backend_cuda_context*) ctx_; }

namespace {

void dispatch(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s) {
    switch (a.type_x) {
        case GGML_TYPE_Q2_0: mul_mat_q_case<GGML_TYPE_Q2_0>(ctx, a, s); break;
        case GGML_TYPE_IQ2_XXS: mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, a, s); break;
        case GGML_TYPE_IQ2_XS: mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, a, s); break;
        case GGML_TYPE_IQ2_S: mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, a, s); break;
        case GGML_TYPE_IQ3_XXS: mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, a, s); break;
        case GGML_TYPE_IQ3_S: mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, a, s); break;
        case GGML_TYPE_IQ4_NL: mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, a, s); break;
        case GGML_TYPE_IQ4_XS: mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, a, s); break;
        case GGML_TYPE_Q8_0: mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, a, s); break;
        case GGML_TYPE_IQ1_S: mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, a, s); break;
        case GGML_TYPE_Q5_0: mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, a, s); break;   // (the Qwen path only: prefill.cpp)
        case GGML_TYPE_Q2_K: mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, a, s); break;
        case GGML_TYPE_Q3_K: mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, a, s); break;
        case GGML_TYPE_Q4_K: mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, a, s); break;
        case GGML_TYPE_Q5_K: mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, a, s); break;
        case GGML_TYPE_Q6_K: mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, a, s); break;
        default:
            std::fprintf(stderr, "prefill mmq: type %d is not covered\n", (int) a.type_x);
            std::exit(1);
    }
    ck(cudaGetLastError(), "mul_mat_q");
}

}  // namespace

// glm-dsa B15.2: MMQ finds expert e at w + e * (expert_bytes / type size) WHOLE blocks (stride_channel_x), so a
// stride that is not a whole number of blocks would be truncated and every expert after the first parsed off its
// block boundaries.  stride_refused() refuses such a product without a launch and counts it (launch_errors(): the
// GLM prompt path fails on it).  Every Maya caller's stride is whole blocks, so this never fires on Flash.
static std::atomic<int> g_refused{0};
int launch_errors() { return g_refused.load(std::memory_order_relaxed); }
static bool stride_refused(const Product& p) {
    const ggml_type t = (ggml_type) p.type;
    if (!supported(p.type) || p.expert_bytes % ggml_type_size(t) == 0) return false;
    if (g_refused.fetch_add(1, std::memory_order_relaxed) < 8)
        std::fprintf(stderr, "prefill mmq: type %d: expert stride %zu B is not whole %zu-B blocks (refused)\n", (int) t,
                     p.expert_bytes, ggml_type_size(t));
    return true;
}

void Context::run(const Product& p, void* stream) {
    if (p.n <= 0 || p.max_rows <= 0) return;
    if (stride_refused(p)) return;   // glm-dsa B15.2
    const ggml_type t = (ggml_type) p.type;
    const int64_t qk = ggml_blck_size(t), bpr = p.w_cols / qk;
    const mmq_args a = {(const char*) p.w, t, (const int*) p.xq, p.ids, p.bounds, p.dst, nullptr,
                        p.w_cols, p.w_rows, p.total_rows, bpr, p.total_rows, p.ld_dst,
                        p.n, p.n, (int64_t) (p.expert_bytes / ggml_type_size(t)), 0, 0,
                        1, 1, 0, 0, 0,
                        p.max_rows, p.max_rows};
    dispatch(*(ggml_backend_cuda_context*) ctx_, a, (cudaStream_t) stream);
}

// MAYA_MMQ_GLU: the build compiles MMQ from a copy of ggml-cuda with third_party/ggml/mmq-fused-swiglu.patch
bool glu_supported(int t, int64_t n_ff) {
#if defined(MAYA_MMQ_GLU)
    if (!ggml_cuda_mmq_fusion_supported((ggml_type) t) || n_ff <= 0 || n_ff % 128 != 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    return turing_mma_available(ggml_cuda_info().devices[dev].cc);
#else
    (void) t;
    (void) n_ff;
    return false;
#endif
}

void Context::run_glu(const Product& p, float limit, void* stream) {
#if defined(MAYA_MMQ_GLU)
    if (p.n <= 0 || p.max_rows <= 0) return;
    if (stride_refused(p)) return;   // glm-dsa B15.2
    const ggml_type t = (ggml_type) p.type;
    const int64_t qk = ggml_blck_size(t), bpr = p.w_cols / qk, n_ff = p.w_rows / 2;
    // x the up rows, x_gate the gate rows of each expert's matrix; the output has n_ff rows
    mmq_args a = {(const char*) p.w + (size_t) n_ff * (size_t) bpr * ggml_type_size(t), t, (const int*) p.xq, p.ids,
                  p.bounds, p.dst, nullptr,
                  p.w_cols, n_ff, p.total_rows, bpr, p.total_rows, p.ld_dst,
                  p.n, p.n, (int64_t) (p.expert_bytes / ggml_type_size(t)), 0, 0,
                  1, 1, 0, 0, 0,
                  p.max_rows, p.max_rows};
    a.x_gate = (const char*) p.w;
    a.glu_limit = limit;
    dispatch(*(ggml_backend_cuda_context*) ctx_, a, (cudaStream_t) stream);
#else
    (void) p;
    (void) limit;
    (void) stream;
    std::fprintf(stderr, "prefill mmq: this build has no fused gate/up product\n");
    std::exit(1);
#endif
}

void gather_native(const void* gate, const void* up, size_t gu_half_bytes, const void* down, size_t d_bytes,
                   void* gu_dst, void* d_dst, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const bool a16 = ((uintptr_t) gate | (uintptr_t) up | (uintptr_t) down | (uintptr_t) gu_dst | (uintptr_t) d_dst |
                      gu_half_bytes | d_bytes) % 16 == 0;
    if (a16) {
        const int64_t na = (int64_t) gu_half_bytes / 16, nc = (int64_t) d_bytes / 16;
        copy16_kernel<<<blocks(2 * na + nc), 256, 0, s>>>((const uint4*) gate, na, (const uint4*) up, na, (uint4*) gu_dst,
                                                          (const uint4*) down, nc, (uint4*) d_dst);
    } else {
        const int64_t na = (int64_t) gu_half_bytes, nc = (int64_t) d_bytes;
        copy1_kernel<<<blocks(2 * na + nc), 256, 0, s>>>((const uint8_t*) gate, na, (const uint8_t*) up, na,
                                                         (uint8_t*) gu_dst, (const uint8_t*) down, nc, (uint8_t*) d_dst);
    }
    ck(cudaGetLastError(), "gather_native");
}

void gather_strata_q2(const uint8_t* blob, void* gu_dst, void* d_dst, void* stream) {
    const int64_t n_gu = (int64_t) 2 * qwen_geom::n_ff * (qwen_geom::n_embd / 64);
    const int64_t n_d = (int64_t) qwen_geom::n_embd * (qwen_geom::n_ff / 64);
    maya_q2_kernel<<<blocks(n_gu + n_d), 256, 0, (cudaStream_t) stream>>>(blob, (uint16_t*) gu_dst,
                                                                           (uint16_t*) d_dst);
    ck(cudaGetLastError(), "gather_strata_q2");
}

void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved, void* stream) {
    if (rows <= 0) return;
    swiglu_kernel<<<blocks(rows * n_ff), 256, 0, (cudaStream_t) stream>>>(gu, h, rows, n_ff, interleaved);
    ck(cudaGetLastError(), "swiglu");
}

void iota(int32_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    iota_kernel<<<blocks(n), 256, 0, (cudaStream_t) stream>>>(dst, n);
    ck(cudaGetLastError(), "iota");
}

bool to_f16_supported(int t) { return ggml_get_to_fp16_cuda((ggml_type) t) != nullptr; }

#if !defined(GGML_USE_HIP)
namespace {

// IQ2_XXS / IQ2_S -> FP16 for the prompt's FP16 expert path (MAYA_GLM_PREFILL_BLAS): ggml's dequantize_iq2_xxs /
// dequantize_iq2_s arithmetic value for value (bit-identical output), as 256-thread blocks with one 16-byte store a
// thread, the grid table in shared memory and a grid-stride loop that loads it once a block. ggml's 32-thread blocks
// of 2-byte stores move ~425 GB/s on a CMP 170HX; these ~930. Opt-in, MAYA_PREFILL_FAST_DEQUANT=1 (unset or 0:
// ggml's) until a same-tokens check on every card family has passed (a V100 run gave other tokens). HIP keeps ggml's.
__global__ void __launch_bounds__(256) iq2_xxs_f16_kernel(const block_iq2_xxs* __restrict__ x, half* __restrict__ y,
                                                          int64_t nsb) {
    __shared__ uint64_t g[256];
    g[threadIdx.x] = iq2xxs_grid[threadIdx.x];
    __syncthreads();
    // 32 threads a superblock; thread gi writes values [8 gi, 8 gi + 8): ggml's ib = gi / 4, il = gi % 4
    for (int64_t t = blockIdx.x * 256LL + threadIdx.x; (t >> 5) < nsb; t += (int64_t) gridDim.x * 256) {
        const int64_t sb = t >> 5;
        const int gi = (int) (t & 31), ib = gi >> 2, il = gi & 3;
        const uint16_t* q2 = x[sb].qs + 4 * ib;
        const uint8_t idx = ((const uint8_t*) q2)[il];
        const uint32_t aux32 = q2[2] | ((uint32_t) q2[3] << 16);
        const float d = (float) x[sb].d * (0.5f + (aux32 >> 28)) * 0.25f;
        const uint32_t s7 = (aux32 >> (7 * il)) & 127;
        const uint32_t signs = s7 | ((__popc(s7) & 1u) << 7);   // = ksigns_iq2xs[s7]
        const uint8_t* gr = (const uint8_t*) &g[idx];
        __align__(16) half v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __float2half(d * gr[j] * (signs & (1u << j) ? -1.f : 1.f));
        *(uint4*) (y + sb * QK_K + 8 * gi) = *(const uint4*) v;
    }
}

__global__ void __launch_bounds__(256) iq2_s_f16_kernel(const block_iq2_s* __restrict__ x, half* __restrict__ y,
                                                        int64_t nsb) {
    __shared__ uint64_t g[1024];
    for (int i = threadIdx.x; i < 1024; i += 256) g[i] = iq2s_grid[i];
    __syncthreads();
    for (int64_t t = blockIdx.x * 256LL + threadIdx.x; (t >> 5) < nsb; t += (int64_t) gridDim.x * 256) {
        const int64_t sb = t >> 5;
        const int gi = (int) (t & 31), ib = gi >> 2, il = gi & 3;
        const block_iq2_s* b = x + sb;
        const int idx = b->qs[4 * ib + il] | ((b->qh[ib] << (8 - 2 * il)) & 0x300);
        const float d = (float) b->d * (0.5f + ((b->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
        const uint8_t signs = b->qs[QK_K / 8 + 4 * ib + il];
        const uint8_t* gr = (const uint8_t*) &g[idx];
        __align__(16) half v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __float2half(d * gr[j] * (signs & (1u << j) ? -1.f : 1.f));
        *(uint4*) (y + sb * QK_K + 8 * gi) = *(const uint4*) v;
    }
}

bool iq2_to_f16(int t, const void* w, half* dst, int64_t n, cudaStream_t s) {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_PREFILL_FAST_DEQUANT");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (!on || (t != GGML_TYPE_IQ2_XXS && t != GGML_TYPE_IQ2_S) || n % QK_K != 0) return false;
    static int sms[GGML_CUDA_MAX_DEVICES] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return false;
    if (sms[dev] == 0 && cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return false;
    const int64_t nsb = n / QK_K;
    const unsigned blocks = (unsigned) std::min<int64_t>((nsb * 32 + 255) / 256, (int64_t) sms[dev] * 8);
    if (t == GGML_TYPE_IQ2_XXS) iq2_xxs_f16_kernel<<<blocks, 256, 0, s>>>((const block_iq2_xxs*) w, dst, nsb);
    else iq2_s_f16_kernel<<<blocks, 256, 0, s>>>((const block_iq2_s*) w, dst, nsb);
    return true;
}

}  // namespace
#endif

bool to_f16(int t, const void* w, uint16_t* dst, int64_t n, void* stream) {
#if !defined(GGML_USE_HIP)
    if (iq2_to_f16(t, w, (half*) dst, n, (cudaStream_t) stream)) {
        ck(cudaGetLastError(), "to_f16");
        return true;
    }
#endif
    const to_fp16_cuda_t f = ggml_get_to_fp16_cuda((ggml_type) t);
    if (f == nullptr) return false;
    f(w, (half*) dst, n, (cudaStream_t) stream);
    ck(cudaGetLastError(), "to_f16");
    return true;
}

extern "C" void maya_mmq_pool_slab(int dev, void* base, size_t bytes);   // src/prefill/ggml_cuda_host.cu's pool

void pool_slab(int dev, void* base, size_t bytes) { maya_mmq_pool_slab(dev, base, bytes); }

}  // namespace maya::prefill::mmq
