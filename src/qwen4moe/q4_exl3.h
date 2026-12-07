// Project Maya - qwen4moe
//
// q4_exl3.h - EXL3 weights (exllamav3's trellis format) on the CPU, and an EXL3 model directory read as the GGUF it
// stands for (docs/qwen4moe/EXL3.md).
//
// Specification: exllamav3 (MIT, Copyright (c) 2025 turboderp) - the tile bitstream, the codebooks and the Hadamard
// transforms of exllamav3/modules/quant/exl3.py and exllamav3_ext/quant/{codebook,exl3_dq}.cuh, and the n-gram rings
// of exllamav3/modules/quant/exl3_lib/ngram_codec.py, as docs/qwen4moe/EXL3.md states them in our words. The code is
// written for this engine.
//
// An EXL3 matrix of n_in inputs and n_out outputs (both multiples of 128) is
//     y = H( H(x * suh) . Wq ) * svh
// with Wq [n_in][n_out] the decoded trellis, H the orthonormal 128-point Walsh-Hadamard transform applied to every
// block of 128 values, and suh / svh FP16 vectors. Its gguf_tensor has type T_EXL3_BASE + K (K bits a weight), ne[0]
// = n_in, ne[1] = n_out, ne[2] = slices (experts), data = the slices' trellises back to back, and x3 = its side data.
#pragma once

#include "q4_gguf.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

// The per-tensor side data of an EXL3 matrix (or of an n-gram ring table).
struct exl3_side {
    int              K  = 0;        // bits a weight
    int              cb = 2;        // codebook: 0 3INST, 1 MCG, 2 MUL1
    const uint16_t * suh = nullptr; // FP16 [slices][n_in]
    const uint16_t * svh = nullptr; // FP16 [slices][n_out]
    // n-gram ring tables (T_EXL3_RING): the per-head bias rows and the head each row range belongs to
    const uint16_t * head_bias = nullptr;  // FP16 [n_heads][dim]
    std::vector<uint64_t> head_offsets;    // first row of each head
    // per-expert safetensors file index and byte offset for O_DIRECT drive-tier reads (stacked routed experts)
    std::vector<uint32_t> expert_part;
    std::vector<uint64_t> expert_file_off;
};

// The tile layout (docs/qwen4moe/EXL3.md 2): bytes of one 16 x 16 tile, and of a whole matrix slice.
inline uint64_t exl3_tile_bytes(int K) { return 32u * (uint64_t) K; }
inline uint64_t exl3_slice_bytes(int K, int64_t n_in, int64_t n_out) {
    return (uint64_t) (n_in / 16) * (uint64_t) (n_out / 16) * exl3_tile_bytes(K);
}

// The 65536 values of a codebook (FP16 values held as floats), built once.
const float * exl3_codebook(int cb);

// One tile: its 256 values in row-major order (row = input within the tile, column = output), as floats.
void exl3_decode_tile(const uint8_t * tile, int K, const float * codebook, float * out256);

// The orthonormal 128-point Walsh-Hadamard transform (Sylvester order) of x, in place.
void exl3_had128(float * x);

// y[t * ys + o] = the matrix applied to x[t * xs + i], for T inputs; slice: which slice (expert) of a 3-D tensor.
// n_threads > 1 spreads the output tiles over that many threads. simd: the CPU's vector lane for the products - 0 the
// scalar path, 1 AVX2, 2 AVX-512, -1 the best this CPU runs (a lane it cannot run falls back to the one below).
void exl3_matmul(const gguf_tensor & w, int64_t slice, const float * x, int64_t xs, int64_t T, float * y, int64_t ys,
                 int n_threads = 1, int simd = -1);
int exl3_simd_best();  // the lane simd = -1 takes on this CPU

// The same with the output tile columns spread by par(n, fn), which runs fn(a, b) over [0, n) in parts (a thread pool's
// parallel_for): the input and output transforms run on the calling thread.
void exl3_matmul_parts(const gguf_tensor & w, int64_t slice, const float * x, int64_t xs, int64_t T, float * y,
                       int64_t ys,
                       const std::function<void(int64_t, const std::function<void(int64_t, int64_t)> &)> & par,
                       int simd = -1);

// A batch of independent products run as one parallel job (the experts of a layer): each product's input transform,
// then the tile columns of all of them spread together by par, then each output transform. The same results as
// exl3_matmul_parts product by product.
struct exl3_job {
    const gguf_tensor * w = nullptr;
    int64_t             slice = 0;
    const float *       x  = nullptr;
    int64_t             xs = 0, T = 0;
    float *             y  = nullptr;
    int64_t             ys = 0;
};
void exl3_matmul_batch(const std::vector<exl3_job> & jobs,
                       const std::function<void(int64_t, const std::function<void(int64_t, int64_t)> &)> & par,
                       int simd = -1);

// Fused single-expert K=4 MUL1 MoE block on AVX-512 reading pre-resident trellis pointers directly (pinned RAM).
// Returns false if AVX-512 is unavailable on this CPU/build.
bool exl3_moe_expert_k4_mul1(const uint8_t * gate_tr, const uint16_t * gate_suh, const uint16_t * gate_svh,
                             const uint8_t * up_tr, const uint16_t * up_suh, const uint16_t * up_svh,
                             const uint8_t * down_tr, const uint16_t * down_suh, const uint16_t * down_svh,
                             int64_t n_embd, int64_t n_ff, int64_t T, const float * h_x, const int32_t * tok_ids,
                             const float * wts, uint16_t * out_f16);

// Fine-grained column-strip K=4 MUL1 wrappers for multi-core hybrid MoE prefill (AVX-512):
void exl3_in_gather_k4(const float * h_x, const int32_t * tok_ids, const uint16_t * suh, int64_t n_in, int64_t T,
                       float * xh);
void exl3_k4_mul1_strip_out(const uint8_t * trellis, const uint16_t * svh, int64_t n_in, int64_t n_out,
                            const float * xh, int64_t T, int64_t nb0, int64_t nb1, float * y_out);
void exl3_swiglu_in_k4(const float * g_in, const float * u_in, const uint16_t * down_suh, int64_t n_ff, int64_t T,
                       float * xh_down);
void exl3_k4_mul1_down_strip_f16(const uint8_t * trellis, const uint16_t * svh, int64_t n_in, int64_t n_out,
                                 const float * xh, int64_t T, int64_t nb0, int64_t nb1, const float * wts,
                                 uint16_t * out_f16);

// Zero-allocation tile/chunk K=4 MUL1 wrappers for low-latency CPU RPC MoE decode (AVX-512):
void exl3_in_chunk128_k4(const float * x128, const uint16_t * suh128, float * xh128);
void exl3_k4_mul1_raw(const uint8_t * trellis, int64_t n_in, int64_t n_out, const float * xh, int64_t T, int64_t nb0,
                      int64_t nb1, float * yr);
void exl3_gu_swiglu_chunk128_k4(const float * yr_g128, const uint16_t * g_svh128, const float * yr_u128,
                                const uint16_t * u_svh128, const uint16_t * d_suh128, float * xh_d128);
void exl3_down_out_chunk128_k4(const float * yr_d128, const uint16_t * d_svh128, float wt, bool first, float * out128);

// The full matrix of one slice as FP32 [n_out][n_in] (rows of outputs, as a GGUF matrix), for tests and small tensors.
void exl3_dequantize(const gguf_tensor & w, int64_t slice, float * out);

// One n-gram ring row (T_EXL3_RING) decoded into out[dim]: codebook(state) * scale + the head's bias.
void exl3_ring_row(const gguf_tensor & t, uint64_t row, float * out);

// An EXL3 model directory read as a qwen4exp GGUF (gguf_model_file::open_exl3 holds the result)
struct exl3_model {
    std::string              dir;
    std::vector<std::string> paths;  // the safetensors files
    std::vector<gguf_kv>     kvs;
    std::vector<gguf_tensor> tensors;
    std::vector<std::string> notes;
    uint64_t                 file_bytes = 0, data_bytes = 0;
    std::shared_ptr<void>    keep;   // the mappings and buffers the tensors point into
};
exl3_model exl3_read_dir(const std::string & path);  // throws q4::error

// True when path is an EXL3 model directory (or its config.json): a config.json whose quantization_config names
// quant_method "exl3". Never throws.
bool is_exl3_model(const std::string & path);

}  // namespace q4
