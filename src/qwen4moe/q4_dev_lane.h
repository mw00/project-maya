// Project Maya - qwen4moe
//
// q4_dev_lane.h - the CPU lane of the GPU backend (docs/qwen4moe/GPU_DESIGN.md, section 6.2 "Expert tiers and the CPU
// lane"; the canonical orders of 5.3 and the exact functions of 5.4; row G12 of section 8 keeps q4_dev_lane.cpp).
//
// A GPU backend holds only what fits in VRAM. At an MoE layer an expert the GPUs do not hold is computed here, on the
// host, in the arithmetic of the canonical GPU kernels: the same 16 FMA chains and the same 16-lane tree per dot
// (q4c_dot16), the same decoders (q4::dequantize_row, bit-exact with gpu/q4k_decode.h) and our own silu (q4x_silu).
// Its down-projection rows d_r therefore have the same bits as q4k_moe_down computes for the same slot, and the layer
// output does not depend on which side computed an expert (the --repeatable promise).
//
// One expert of one layer, over T inputs x[t][0 .. n_embd) that the router sent to it (MoE structure of llama.cpp PR
// #33626, commit c1ba741d, MIT - build_moe_ffn; design 4.7):
//
//   a_i = silu(gate_i . x) * (up_i . x)                        i < n_ff,  merged: rows i and n_ff + i of gate_up
//   d_r = down_r . a                                           r < n_embd
//
// where every dot is the canonical dot of 5.3 over the row decoded from its GGUF blocks (5.4: "q4::dequantize_row and
// q4c_dot16 for gate, up and down, q4x_silu between"), and no per-tensor scale is applied: q4_wdesc::scale is the
// F8_E4M3 weight scale that the GEMV path applies after its dot (q4k_mm_store), but the routed-expert kernels do not
// apply one (q4k_moe), so a descriptor whose scale is not 1 is refused instead of computed to different bits. Nothing
// sets it on a routed expert today: q4_dev_weights attaches no per-tensor scale to an expert tensor, and the files'
// F8_E4M3 table (per_layer_token_embd) carries its scale separately. When q4k_moe applies the scale (4.7), this lane
// multiplies by it after the same dots and the refusal goes. The weighting by the router's weight and the sum over the
// slots in slot order stay on the GPU (q4k_moe_down); this lane writes the d rows into the `lane` buffer that kernel
// reads.
//
// Rows are independent: one thread computes one output row completely, so the number of threads (any pool, or none)
// cannot change a single bit. Nothing is reduced across threads.
//
// Host code (q4_core), C++17. No device type appears here; q4_wdesc is the plan's descriptor (q4_dev_weights.h).

#pragma once

#include "gpu/q4a_mm.h"  // q4_wdesc

#include <cstdint>
#include <memory>
#include <string>

namespace q4 {
class model;
class thread_pool;
}

struct q4w_layer;

// The routed experts of one MoE layer, as the plan holds them (q4w_layer::gate_up_exps, gate_exps, up_exps,
// down_exps): 3-D descriptors, expert e at data + e * expert_stride, or descriptors already offset by the caller
// (expert_stride == 0, the id is then not used to find the rows).
struct q4_lane_layer {
    q4_wdesc gate_up;   // merged: rows [0, n_ff) gate, rows [n_ff, 2 n_ff) up
    q4_wdesc gate;      // separate, when the file keeps them apart
    q4_wdesc up;
    q4_wdesc down;      // n_embd rows of n_ff values
    int32_t  n_ff = 0;  // the expert FFN width (hparams::n_ff_exp of the layer)
};

// One non-VRAM expert scheduled onto the hybrid CPU compute lane during a GPU MoE layer step.
struct q4_lane_job {
    int32_t         expert  = 0;
    const int32_t * slots   = nullptr;  // slot indices s = t * k0 + j routed to this expert
    int32_t         n_slots = 0;        // number of entries in slots[]
    int32_t         out_pos = 0;        // first compact output row in out[total_slots][n_embd]
    // Host-readable pointers to this expert's weights (pinned RAM tier or drive-ring slot).
    const uint8_t * gate_up = nullptr;
    const uint8_t * gate    = nullptr;
    const uint8_t * up      = nullptr;
    const uint8_t * down    = nullptr;
};

// Empty when the layer can serve one expert of its routed FFN, else why not: no complete pair of gate/up rows, no
// down rows, a width or a shape that disagrees with n_ff, n_in or n_ff not a whole number of blocks of the type, a
// row_bytes other than q4::row_bytes(type, n_in), a type q4::dequantize_row cannot read, a q4_wdesc::scale other than
// 1 (the routed-expert kernels apply no per-tensor scale). `n_expert` above zero turns on the expert-stride checks (a
// stride that does not hold one expert, a stride beside an expert table); the id itself is bounded by
// q4_lane_expert_rows, which has it. q4_lane_expert_rows runs it on every call and throws q4::error with this text
// (prefixed with "q4_dev_lane: " once).
std::string q4_lane_check(const q4_lane_layer & l, int32_t n_expert = 0);

// d[t * ds + r] = expert `expert`'s FFN over x[t * xs ...] (n_embd values), for t < T and r < n_embd. `T` may be 1
// (decode) or the step's inputs (prefill); the lane buffer of q4k_moe_down gives ds = k * n_embd and writes slot j's
// rows there. `n_expert` above zero bounds the id (expert < n_expert), so a router id cannot read past the tensor.
// The rows are independent and each is one canonical dot: the result does not depend on the pool or on the thread
// count. Throws q4::error as q4_lane_check does, and for a null x or d, a negative T or expert id, an id not below
// n_expert, or a stride (xs, ds) narrower than an n_embd row. T = 0 does nothing.
void q4_lane_expert_rows(const q4_lane_layer & l, int32_t expert, const float * x, int64_t xs, int32_t T, float * d,
                         int64_t ds, q4::thread_pool * pool = nullptr, int32_t n_expert = 0);

// True when the hybrid CPU compute lane can evaluate routed experts for layer `il` of model `m` (GGUF quantized/float
// types in both exact and fast modes; FITQ and EXL3 when `allow_approx` is true).
bool q4_lane_layer_supported(const q4::model & m, int il, bool allow_approx);

// Evaluates `n_jobs` routed experts concurrently on `pool` for layer `il` of model `m`:
//   - x_cur: [T][n_embd] layer inputs on host; slot s uses token row (s / k0)
//   - out:   optional [total_slots][n_embd] compact output rows written at out[(job.out_pos + q) * n_embd + r]
//   - fast:  true -> AVX-512/AVX2 SIMD (GGUF) or parallel SIMD FITQ / EXL3;
//            false -> canonical bit-exact q4_lane_expert_rows (GGUF) or deterministic FITQ / EXL3.
//   - fitq_imma: true when FITQ weights in `jobs` are repacked into IMMA warp-tile layout.
//   - slot_wts / y_accum: optional [T * k0] routing weights and [T][n_embd] host buffer; when both are non-null
//     (and fitq_imma is true), accumulates weighted expert outputs directly into y_accum[tok][0..n_embd-1] (zeroing
//     tokens with no CPU experts), allowing `out` to be nullptr and avoiding slot scatter on the device.
void q4_lane_run_jobs(const q4::model & m, int il, const q4w_layer & L_host, const q4_lane_job * jobs, size_t n_jobs,
                      const float * x_cur, int32_t T, int32_t k0, float * out, q4::thread_pool * pool, bool fast,
                      bool fitq_imma = false, const float * slot_wts = nullptr, float * y_accum = nullptr);

// POD descriptor for dispatching q4_lane_run_jobs asynchronously onto q4_lane_async with zero heap allocation.
struct q4_lane_task {
    const q4::model *   m         = nullptr;
    int                 il        = 0;
    const q4w_layer *   L_host    = nullptr;
    const q4_lane_job * jobs      = nullptr;
    size_t              n_jobs    = 0;
    const float *       x_cur     = nullptr;
    int32_t             T         = 0;
    int32_t             k0        = 0;
    float *             out       = nullptr;
    q4::thread_pool *   pool      = nullptr;
    bool                fast      = false;
    bool                fitq_imma = false;
    const float *       slot_wts  = nullptr;
    float *             y_accum   = nullptr;
};

// Persistent low-latency host driver thread that overlaps q4_lane_run_jobs() with GPU MoE submission & execution.
// Spins briefly between layers for sub-microsecond wakeup, then parks cleanly on a condition variable when idle.
class q4_lane_async {
  public:
    explicit q4_lane_async(int pin_cpu = -1);
    ~q4_lane_async();
    q4_lane_async(const q4_lane_async &)             = delete;
    q4_lane_async & operator=(const q4_lane_async &) = delete;

    void start(const q4_lane_task & task);
    void wait();
    void wait_nothrow() noexcept;

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};
