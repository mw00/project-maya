// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// The vision tower's blocks and merger on a GPU (a local addition to plan 4.9): q4_vision.cpp prepares a picture on the
// CPU as before (the resize, the normalised pixels, the F16-rounded im2col rows, the resized position embeddings and the
// rotary tables, all in merge order), and a GPU runner computes the rest - the patch embedding, the 27 blocks and the
// merger - with the same operations: the weights (F32, F16 or BF16) go to the device in chunks of rows as stored, every
// matmul is the engine's own GEMM (gpu/q4g_vision.cu: the FP22 tensor-core GEMM where the device has one, else the
// canonical q4g_gemm), LayerNorm and softmax use the canonical float sums, the softmax's exp is q4x_expf, and GELU reads
// the same F16 table. The products are summed in the GEMM's order rather than the CPU tower's eight lanes, so the rows
// agree with the CPU tower's within the tolerances in test_vision.cpp, not bit for bit.
//
// No GPU header here: q4_core (the CPU tower) calls the runner through a function pointer that the GPU build registers
// at start (register_vision_gpu in gpu/q4g_vision.cu, called from q4_main.cpp). A build without a GPU, a weight type
// other than F32/F16/BF16 or too little free VRAM makes the runner say no, and the CPU tower runs as before.

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace q4 {

// a 2-D weight in place: n_out rows of n_in values of `type` (T_F32, T_F16 or T_BF16; rows contiguous)
struct vision_gpu_mat {
    const uint8_t * data  = nullptr;
    uint32_t        type  = 0;
    int64_t         n_in  = 0;
    int64_t         n_out = 0;
};

// one block: the small vectors already decoded to FP32 by the CPU tower (nullptr: absent)
struct vision_gpu_layer {
    const float *  ln1_w = nullptr, *ln1_b = nullptr, *qkv_b = nullptr, *o_b = nullptr;
    const float *  ln2_w = nullptr, *ln2_b = nullptr, *up_b = nullptr, *down_b = nullptr;
    vision_gpu_mat qkv, o, up, down;
};

struct vision_gpu_model {
    int64_t E = 0, F = 0, n_head = 0, d_head = 0, K = 0;  // ViT width, FFN width, heads, head width, 3 * patch^2
    float   eps = 1e-6f;

    const float * patch_w0 = nullptr;  // E rows of K (FP32)
    const float * patch_w1 = nullptr;
    const float * patch_b  = nullptr;  // E
    const float * pre_ln_w = nullptr, *pre_ln_b = nullptr;    // optional
    const float * post_ln_w = nullptr, *post_ln_b = nullptr;  // optional (the merger's LayerNorm)

    std::vector<vision_gpu_layer> layers;
    vision_gpu_mat                mm0, mm2;
    const float *                 mm0_b = nullptr, *mm2_b = nullptr;

    const uint16_t * gelu_table = nullptr;  // ggml's F16 GELU table (65536 entries); nullptr: the formula in FP32
    bool round_bf16 = false;  // a BF16 matrix's activations rounded to BF16 first (ggml's CPU matmul, ggml_rounding)
};

// one encode: N patches (merge order), R = N / 4 rows out
struct vision_gpu_job {
    int64_t       N     = 0;
    int64_t       R     = 0;
    const float * cols0 = nullptr;  // N rows of K: the first temporal kernel's im2col rows (F16-rounded when ggml's)
    const float * cols1 = nullptr;  // the second's (the same rows for a still picture)
    const float * pe    = nullptr;  // N rows of E: the position embeddings for this patch grid
    const float * rope  = nullptr;  // N rows of d_head: (cos, sin) pairs, as vision_rope_cache writes them
    float *       out   = nullptr;  // R rows of mm2.n_out
    const std::function<bool()> * cancel = nullptr;  // stop between transformer blocks; synchronous lifetime
    uint64_t      keep_free = 512ull << 20;  // VRAM the encode must leave free (the engine's reserve, --reserve-gb)
};

struct vision_gpu_report {
    bool        stopped = false;  // caller must propagate cancellation, not retry on the CPU
    std::string device;    // e.g. "NVIDIA GeForce RTX 3090"
    std::string gemm;      // the matmul path: "fp22" (the tensor-core GEMM) or "canonical" (q4g_gemm)
    uint64_t    vram = 0;  // the device bytes it took (freed again before it returned)
};

// true: job.out holds the rows. false: err says why; retry on CPU unless rep.stopped is true.
// A stopped encode must propagate cancellation without CPU retry.
using vision_gpu_fn = bool (*)(const vision_gpu_model & m, const vision_gpu_job & job, int device, std::string & err,
                               vision_gpu_report & rep);

// The runner the GPU build registered (nullptr: none). Set once at start, before any tower is built.
void          set_vision_gpu(vision_gpu_fn fn);
vision_gpu_fn vision_gpu();

// gpu/q4g_vision.cu: sets the runner (defined in CUDA/HIP builds and emulation;
// q4_main.cpp registers it on CUDA and HIP).
void register_vision_gpu();

}  // namespace q4
