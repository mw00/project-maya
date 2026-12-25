// Project Maya - qwen4moe
//
// test_moe.cpp - the MoE kernels (docs/qwen4moe/GPU_DESIGN.md 4.7, row G7 of section 8):
//   moe_router_ties     the router against its CPU twin (q4c_moe.h) bit for bit on selections and weights, with
//                       planted exact ties in the logits (the total order: probability descending, index ascending);
//                       the probabilities in U(8) and the weights in U(8) against a reference that sums in double with
//                       the platform's exp; the selections in class S: a step is flagged when the reference's k-th and
//                       (k + 1)-th probabilities are within 1e-5 relative, and a flagged step may swap exactly those;
//   moe_router_groups   group-limited routing (n_groups > 1): the group scores (the two best probabilities of a
//                       group), the mask, the planted ties between groups and inside them, the same classes;
//   moe_experts         q4k_moe_up and q4k_moe_down against the twins bit for bit over fourteen weight types
//                       (all_types_for_moe: F32, F16, BF16, Q8_0, Q4_0, MXFP4, IQ4_XS, Q4_K, Q5_K, Q6_K - the
//                       families the tiny models and the row chain use - and IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, the
//                       expert types of the real UD-IQ1_S file; the other decoders of 3.4 are the decode package's
//                       cases), odd sizes, k_il < k0, T = 1 .. 8, one slot and many, a down type other than the
//                       gate/up type (the real file's pairs: IQ1_S with IQ2_XXS or Q4_K, IQ1_M with IQ2_XS);
//   moe_prefill         the prefill dispatch (count, scan, fill) checks its own invariants (every slot once, in the
//                       expert's bucket, the tile list covers them), and the tiled prefill path of 65 inputs gives
//                       the bits of the decode path run one input per launch and eight per launch;
//   moe_lane            lane parity: experts split between the device and the CPU lane give the all-device bits,
//                       on the decode path and on the prefill path;
//   moe_real            the tiny models (the four in F32 and the quantised copies) through q4::ref_engine with a dump
//                       callback: the router on the dumped logits (probabilities U(8), selections S, weights U(8), the
//                       shared gate U(8)), the shared expert and the routed experts from the dumped inputs; then the
//                       whole layer on the device (ffn_device: G3's GEMV for the router logits, the shared gate and
//                       the shared expert, G5's swiglu, the router, the routed experts) from the layer's input, as one
//                       prefill step and (the F32 models) as one decode step per input: the two bit for bit, the twin
//                       chain bit for bit, selections S and ffn_out N(1e-6) against the dumps;
//   moe_bench           with Q4T_BENCH=1 (hardware): the time of one layer at the real model's shapes, T 1 and 8;
//   moe_a35_shapes      the sections at the real model's sizes (n_embd 2048, n_ff 512, k 8, the router at ne 2048):
//                       the kernels B against the twins at k_il 1 and at k_il 8, and the kernels' own out at k 8 in
//                       N(1e-6) against a double-precision evaluation, the measured value printed so the bar is
//                       justified (4.0);
//   moe_refusals        the argument checks: shapes, strides, missing buffers, a non-decodable type, mixed expert
//                       types, the dispatch's tile capacity and grid and the router's LDS.
//
// One source for every backend: built as the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W),
// and included by tests/qwen4moe/sycl/test_moe_sycl.cpp for SYCL. Run from the repository root (or set Q4_TINY_DIR);
// a missing tiny model fails, unless Q4_TINY_OPTIONAL=1 (then it is skipped with a note).
//
// moe_real needs q4::ref_engine (Q4T_HAVE_REF, as test_gemv's reference case) and ffn_device (Q4T_FFN_DEVICE); both
// harnesses link the reference and the CPU lane's kernels it calls, so every build of the emulation and the CUDA/HIP
// builds run it. Under SYCL ffn_device is built only with -DQ4T_SYCL_FFN_DEVICE (below); without it moe_real and
// moe_bench are not compiled there. Under ASan moe_real alone takes over an hour: that run filters it out (the
// harness passes the case names after `--`, see tools/qwen4/gpu_emu_tests.sh).

#include "gpu/q4k_moe.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it
#include "gpu/q4k_elem.h"
#include "gpu/q4k_gemv.h"

// the MoE launchers, and G3's GEMV and G5's elementwise launchers for the router logits and the shared expert (4.7:
// the whole layer of ffn_device, used by moe_real and moe_bench). Under SYCL only with -DQ4T_SYCL_FFN_DEVICE: on the
// OpenCL CPU device the program is compiled at its first launch, and the GEMV's instances would make that the bulk of
// the run (beyond the emulation script's 1800 s limit at sub-group 32).
#if defined(Q4_GPU_SYCL)
#    include "../../../src/qwen4moe/sycl/q4s_moe.cpp"
#    if defined(Q4T_SYCL_FFN_DEVICE)
#        include "../../../src/qwen4moe/sycl/q4s_gemv.cpp"
#        include "../../../src/qwen4moe/sycl/q4s_elem.cpp"
#        define Q4T_FFN_DEVICE 1
#    endif
#elif defined(Q4_TEST_METAL)  // tests/qwen4moe/metal/test_moe_metal.cpp: the Metal launchers
#    include "metal/q4t_metal.h"
#    define Q4T_FFN_DEVICE 1
#else
#    include "../../../src/qwen4moe/gpu/q4g_moe.cu"
#    include "../../../src/qwen4moe/gpu/q4g_gemv.cu"
#    include "../../../src/qwen4moe/gpu/q4g_elem.cu"
#    define Q4T_FFN_DEVICE 1
#endif

#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_test_util.h"
#include "q4c_moe.h"

#if defined(Q4T_HAVE_REF)
#    include "q4_dev_weights.h"
#    include "q4_ref.h"
#endif

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

// A device buffer that can be (re)filled after construction (q4t::dev_buf has no move assignment).
template <class T> struct dbuf {
    std::unique_ptr<::q4t::dev_buf<T>> own;
    T *                              p = nullptr;
    size_t                           n = 0;

    dbuf() = default;
    explicit dbuf(const std::vector<T> & v) { set(v); }
    explicit dbuf(size_t count) { set(count); }

    void set(const std::vector<T> & v) {
        own.reset(new ::q4t::dev_buf<T>(v));
        p = own->p;
        n = own->n;
    }

    void set(size_t count) {
        own.reset(new ::q4t::dev_buf<T>(count));
        p = own->p;
        n = own->n;
    }

    std::vector<T> download() const { return own->download(); }
    void           upload(const std::vector<T> & v) { own->upload(v); }
    void           fill_bytes(int byte) { own->fill_bytes(byte); }
};

// ----------------------------------------------------------------------------------------------------------------
// the backend: one launcher call, synchronous

void router_launch(const q4a_router & a) {
#if defined(Q4_GPU_SYCL)
    q4s_router(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_router((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void up_launch(const q4a_moe & a) {
#if defined(Q4_GPU_SYCL)
    q4s_moe_up(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_moe_up((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void down_launch(const q4a_moe & a) {
#if defined(Q4_GPU_SYCL)
    q4s_moe_down(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_moe_down((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void dispatch_launch(const q4a_moe & a) {
#if defined(Q4_GPU_SYCL)
    q4s_moe_count(q4t::queue(), a);
    q4s_moe_scan(q4t::queue(), a);
    q4s_moe_fill(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_moe_count((q4g_stream_t) 0, a);
    q4g_moe_scan((q4g_stream_t) 0, a);
    q4g_moe_fill((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void prefill_launch(const q4a_moe & a) {
#if defined(Q4_GPU_SYCL)
    q4s_moe_up_slots(q4t::queue(), a);
    q4s_moe_down_slots(q4t::queue(), a);
    q4s_moe_combine(q4t::queue(), a);
    q4t::queue().wait_and_throw();
#else
    q4g_moe_up_slots((q4g_stream_t) 0, a);
    q4g_moe_down_slots((q4g_stream_t) 0, a);
    q4g_moe_combine((q4g_stream_t) 0, a);
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}



// ----------------------------------------------------------------------------------------------------------------
// weights on the device

// A matrix the tests upload: `n_expert` blocks of n_out rows, or a table whose absent experts are nullptr.
struct dev_matrix {
    std::unique_ptr<dbuf<uint8_t>>        bytes;
    std::unique_ptr<dbuf<const uint8_t *>> table;
    uint64_t                                      row_bytes = 0;
    uint64_t                                      stride    = 0;
    uint32_t                                      type      = 0;
    int32_t                                       n_in      = 0;
    int32_t                                       n_out     = 0;

    void upload(const uint8_t * src, uint32_t ty, int32_t in, int32_t out, int32_t ne,
                const std::vector<int32_t> & absent) {
        type      = ty;
        n_in      = in;
        n_out     = out;
        row_bytes = q4::row_bytes(ty, in);
        stride    = row_bytes * (uint64_t) out;
        const size_t n = (size_t) ((uint64_t) ne * stride);
        bytes.reset(new dbuf<uint8_t>(n));
        q4t::dev_copy(bytes->p, src, n);
        if (absent.empty()) {
            table.reset();
            return;
        }
        std::vector<const uint8_t *> tab((size_t) ne);
        for (int32_t e = 0; e < ne; ++e) {
            tab[(size_t) e] = bytes->p + (uint64_t) e * stride;
        }
        for (int32_t e : absent) {
            tab[(size_t) e] = nullptr;
        }
        table.reset(new dbuf<const uint8_t *>(tab));
    }

    q4_wdesc desc() const {
        q4_wdesc w;
        w.data          = bytes ? bytes->p : nullptr;
        w.experts       = table ? (const uint8_t * const *) table->p : nullptr;
        w.row_bytes     = row_bytes;
        w.expert_stride = stride;
        w.type          = type;
        w.n_in          = n_in;
        w.n_out         = n_out;
        return w;
    }

};

// random floats in [lo, hi) with a few exact repeats, so the router sees planted ties
void fill_random(q4t::rng & r, std::vector<float> & v, float lo = -1.0f, float hi = 1.0f, int repeats = 0) {
    for (auto & x : v) {
        const float u = (float) (r.u32() >> 8) / 16777216.0f;
        x             = lo + (hi - lo) * u;
    }
    for (int k = 0; k < repeats && v.size() >= 2; ++k) {
        const size_t a = r.u32() % v.size();
        const size_t b = r.u32() % v.size();
        v[b]           = v[a];
    }
}

// random weight bytes of a type; quantised types keep their block scales in a sane range so the dots stay finite
std::vector<uint8_t> make_weight(q4t::rng & r, uint32_t type, int64_t n_in, int32_t n_out) {
    const uint64_t bytes = q4::row_bytes(type, n_in) * (uint64_t) n_out;
    std::vector<uint8_t> b((size_t) bytes);
    if (q4::quant_can_quantize(type)) {
        std::vector<float> row((size_t) n_in);
        for (int32_t o = 0; o < n_out; ++o) {
            fill_random(r, row, -0.125f, 0.125f);
            q4::quantize_row(type, row.data(), b.data() + (uint64_t) o * q4::row_bytes(type, n_in), n_in);
        }
        return b;
    }
    for (auto & x : b) {
        x = (uint8_t) r.u32();
    }
    const q4::type_info * ti  = q4::get_type_info(type);
    const size_t          nb  = b.size() / (size_t) ti->bytes;
    // the block scales, at the offsets the format puts them (as tests/qwen4moe/gpu/test_decode.cpp does)
    switch (type) {
        case q4::T_Q4_K:
        case q4::T_Q5_K:
            for (size_t k = 0; k < nb; ++k) {
                b[k * (size_t) ti->bytes + 0] = 0x00;  // d = 2^-6
                b[k * (size_t) ti->bytes + 1] = 0x2c;
                b[k * (size_t) ti->bytes + 2] = 0x00;  // dmin = 2^-8
                b[k * (size_t) ti->bytes + 3] = 0x2c;
            }
            break;
        case q4::T_Q6_K:
        case q4::T_Q2_K:
        case q4::T_Q3_K:
        case q4::T_Q4_0:
        case q4::T_Q5_0:
        case q4::T_Q8_0:
        case q4::T_IQ4_NL:
        case q4::T_IQ4_XS: {
            const int off = type == q4::T_Q6_K ? 208 : type == q4::T_Q2_K ? 80 : type == q4::T_Q3_K ? 108 : 0;
            for (size_t k = 0; k < nb; ++k) {
                b[k * (size_t) ti->bytes + (size_t) off + 0] = 0x00;
                b[k * (size_t) ti->bytes + (size_t) off + 1] = 0x2c;
            }
            break;
        }
        case q4::T_MXFP4:
            for (size_t k = 0; k < nb; ++k) {
                b[k * (size_t) ti->bytes] = 127;  // E8M0: 2^-1
            }
            break;
        case q4::T_NVFP4:
            for (size_t k = 0; k < nb; ++k) {
                for (size_t j = 0; j < 4; ++j) {
                    b[k * (size_t) ti->bytes + j] = 0x40;  // UE4M3: 2^0, halved by the decoder
                }
            }
            break;
        default:
            break;
    }
    if (type == q4::T_IQ2_XXS || type == q4::T_IQ2_XS || type == q4::T_IQ2_S || type == q4::T_IQ3_XXS ||
        type == q4::T_IQ3_S || type == q4::T_IQ1_S) {
        for (size_t k = 0; k < nb; ++k) {
            b[k * (size_t) ti->bytes + 0] = 0x00;  // their FP16 scale is the first field too
            b[k * (size_t) ti->bytes + 1] = 0x2c;
        }
    }
    if (type == q4::T_IQ1_M) {
        // the FP16 scale (0x2c00 = 2^-4) is the top nibbles of the four 16-bit scale words at 48 .. 55
        const uint16_t h = 0x2c00;
        for (size_t k = 0; k < nb; ++k) {
            uint8_t * blk = b.data() + k * (size_t) ti->bytes;
            for (int q = 0; q < 4; ++q) {
                blk[48 + 2 * q + 1] = (uint8_t) ((blk[48 + 2 * q + 1] & 0x0f) | (((h >> (4 * q)) & 15) << 4));
            }
        }
    }
    return b;
}

// ----------------------------------------------------------------------------------------------------------------
// one synthetic MoE layer: host data, the device buffers, both paths

struct layer {
    // shapes
    int32_t  T = 0, n_embd = 0, n_ff = 0, ne = 0, k0 = 0, k_il = 0, ng = 0, ngu = 0;
    uint32_t type = q4::T_F32;
    uint32_t dtype = UINT32_MAX;  // the down type, when it differs from the gate/up type (UINT32_MAX: type)
    bool     merged = true;

    // router
    std::vector<float>   logits, sg_logit;
    std::vector<int32_t> sel;
    std::vector<float>   wts, sg, probs;

    // weights (host bytes)
    std::vector<uint8_t> gu_b, gate_b, up_b, down_b;

    // activations
    std::vector<float> cur, sh, act, lane, out;

    // the CPU twin's results
    std::vector<float> ref_act, ref_lane, ref_out;
};

uint32_t down_type(const layer & l) { return l.dtype == UINT32_MAX ? l.type : l.dtype; }

// randomness for the router's logits: a normal-ish spread with planted exact repeats
void make_logits(q4t::rng & r, layer & l, int ties) {
    l.logits.assign((size_t) ((int64_t) l.T * l.ne), 0.0f);
    for (int32_t t = 0; t < l.T; ++t) {
        std::vector<float> row((size_t) l.ne);
        fill_random(r, row, -2.0f, 2.0f, ties);
        std::copy(row.begin(), row.end(), l.logits.begin() + (int64_t) t * l.ne);
    }
    l.sg_logit.assign((size_t) l.T, 0.0f);
    fill_random(r, l.sg_logit, -1.5f, 1.5f);
}

void allocate(layer & l) {
    l.cur.assign((size_t) ((int64_t) l.T * l.n_embd), 0.0f);
    l.sh.assign((size_t) ((int64_t) l.T * l.n_embd), 0.0f);
    l.act.assign((size_t) ((int64_t) l.T * l.k0 * l.n_ff), 0.0f);
    l.lane.assign((size_t) ((int64_t) l.T * l.k0 * l.n_embd), 0.0f);
    l.out.assign((size_t) ((int64_t) l.T * l.n_embd), 0.0f);
}

// the device side of one synthetic layer
struct device_layer {
    dev_matrix gu, gate, up, down;
    dbuf<float> cur, sh, act, lane, out, wts, sg, logits, sg_logit;
    dbuf<int32_t> sel, counts, tiles, bucket;
    dbuf<int32_t> n_tiles_used;
    std::vector<int32_t> tiles_host;

    void build(const layer & l, const std::vector<int32_t> & absent) {
        const size_t ne = (size_t) l.ne;
        if (l.merged) {
            gu.upload(l.gu_b.data(), l.type, l.n_embd, 2 * l.n_ff, l.ne, absent);
        } else {
            gate.upload(l.gate_b.data(), l.type, l.n_embd, l.n_ff, l.ne, absent);
            up.upload(l.up_b.data(), l.type, l.n_embd, l.n_ff, l.ne, absent);
        }
        down.upload(l.down_b.data(), down_type(l), l.n_ff, l.n_embd, l.ne, absent);
        logits.set(l.logits);
        sg_logit.set(l.sg_logit);
        cur.set(l.cur);
        sh.set(l.sh);
        act.set(l.act);
        lane.set(l.lane);
        out.set(l.out);
        wts.set(std::vector<float>((size_t) ((int64_t) l.T * l.k0), 0.0f));
        sg.set(std::vector<float>((size_t) l.T, 0.0f));
        sel.set(std::vector<int32_t>((size_t) ((int64_t) l.T * l.k0), 0));
        counts.set(std::vector<int32_t>(ne, 0));
        bucket.set(std::vector<int32_t>((size_t) ((int64_t) l.T * l.k0), 0));
        const int32_t cap = q4a_moe_tile_cap(l.T, l.k_il, l.ne);
        tiles.set(std::vector<int32_t>((size_t) cap * 3, 0));
        tiles_host.assign((size_t) cap * 3, 0);
        n_tiles_used.set(std::vector<int32_t>(1, 0));
    }

    // the routing a host-side twin decided (sel, wts): the expert kernels read it
    void routing(const layer & l) {
        sel.set(l.sel);
        wts.set(l.wts);
    }

    q4a_router router(const layer & l) {
        q4a_router a;
        a.logits     = logits.p;
        a.ld         = l.ne;
        a.sg_logit   = sg_logit.p;
        a.T          = l.T;
        a.ne         = l.ne;
        a.k0         = l.k0;
        a.n_groups   = l.ng;
        a.n_group_used = l.ngu;
        a.sel        = sel.p;
        a.wts        = wts.p;
        a.sg         = sg.p;
        a.counts     = nullptr;
        a.k_il       = l.k_il;
        return a;
    }

    q4a_moe moe(const layer & l) {
        q4a_moe a;
        a.gate_up = l.merged ? gu.desc() : q4_wdesc{};
        a.gate    = l.merged ? q4_wdesc{} : gate.desc();
        a.up      = l.merged ? q4_wdesc{} : up.desc();
        a.down    = down.desc();
        a.cur     = cur.p;
        a.ldx     = l.n_embd;
        a.T       = l.T;
        a.sel     = sel.p;
        a.lsel    = l.k0;
        a.k0      = l.k0;
        a.k_il    = l.k_il;
        a.wts     = wts.p;
        a.lwt     = l.k0;
        a.act     = act.p;
        a.lda     = l.n_ff;
        a.lane    = lane.p;
        a.ldlane  = l.n_embd;
        a.sh      = sh.p;
        a.ldh     = l.n_embd;
        a.out     = out.p;
        a.ldo     = l.n_embd;
        a.n_ff    = l.n_ff;
        a.n_embd  = l.n_embd;
        a.n_expert = l.ne;
        a.counts  = counts.p;
        a.tiles   = tiles.p;
        a.n_tiles = (int32_t) (tiles.n / 3);
        a.bucket  = bucket.p;
        a.n_tiles_used = n_tiles_used.p;
        a.zero_counts  = 1;
        return a;
    }
};

// the twin's views of a synthetic layer's weights: the merged gate/up or separate gate and up, the down type
void twin_mats(const layer & l, const std::vector<uint8_t> & gu_b, const std::vector<uint8_t> & gate_b,
               const std::vector<uint8_t> & up_b, const std::vector<uint8_t> & down_b, q4c_wmat & gu,
               q4c_wmat & gate, q4c_wmat & up, q4c_wmat & down) {
    const uint64_t rb = q4::row_bytes(l.type, l.n_embd);
    const uint64_t rd = q4::row_bytes(down_type(l), l.n_ff);
    gu = gate = up = down = q4c_wmat{};
    gu.data = gu_b.data(); gu.type = l.type; gu.n_in = l.n_embd; gu.n_out = 2 * l.n_ff; gu.row_bytes = rb;
    gu.expert_stride = rb * (uint64_t) (2 * l.n_ff);
    if (!l.merged) {
        gate.data = gate_b.data(); gate.type = l.type; gate.n_in = l.n_embd; gate.n_out = l.n_ff;
        gate.row_bytes = rb; gate.expert_stride = rb * (uint64_t) l.n_ff;
        up = gate; up.data = up_b.data();
        gu = q4c_wmat{};
    }
    down.data = down_b.data(); down.type = down_type(l); down.n_in = l.n_ff; down.n_out = l.n_embd;
    down.row_bytes = rd; down.expert_stride = rd * (uint64_t) l.n_embd;
}

// the CPU twin's routed pass over a synthetic layer; `absent` experts come from the lane (q4c_moe_lane)
void twin_ffn(const layer & l, const std::vector<int32_t> & absent, const std::vector<uint8_t> & gu_b,
              const std::vector<uint8_t> & gate_b, const std::vector<uint8_t> & up_b,
              const std::vector<uint8_t> & down_b, std::vector<float> & act, std::vector<float> & lane,
              std::vector<float> & out, bool fill_lane = false) {
    q4c_wmat gu, gate, up, down;
    twin_mats(l, gu_b, gate_b, up_b, down_b, gu, gate, up, down);
    if (!absent.empty()) {
        down.experts = nullptr;  // one data block, all experts present: residency is decided by `absent`
    }
    // with absent experts the twin must not read their rows: mask by skipping through a residency test
    const bool was_absent = !absent.empty();
    if (was_absent) {
        // build a residency predicate by handing the twin a table
        static thread_local std::vector<const uint8_t *> tab;
        tab.assign((size_t) l.ne, nullptr);
        for (int32_t e = 0; e < l.ne; ++e) {
            tab[(size_t) e] = down.data + (uint64_t) e * down.expert_stride;
        }
        for (int32_t e : absent) {
            tab[(size_t) e] = nullptr;
        }
        // the residence predicate only: every expert's bytes are in one block here, so the twin reads data + e * stride
        // for the experts it computes and skips the others (the kernels' residency test is the down table's)
        down.live = tab.data();
    }
    act.assign((size_t) ((int64_t) l.T * l.k0 * l.n_ff), 0.0f);
    lane.assign((size_t) ((int64_t) l.T * l.k0 * l.n_embd), 0.0f);
    out.assign((size_t) ((int64_t) l.T * l.n_embd), 0.0f);
    if (!absent.empty()) {
        q4c_moe_lane(gu, gate, up, down, l.cur.data(), l.T, l.n_embd, l.n_embd, l.n_ff, l.sel.data(), l.k0, l.k0,
                     l.k_il, act.data(), l.n_ff, lane.data(), l.n_embd);
    }
    q4c_moe_ffn(gu, gate, up, down, l.cur.data(), l.T, l.n_embd, l.n_embd, l.n_ff, l.sel.data(), l.k0, l.k0, l.k_il,
                l.wts.data(), l.k0, l.sh.data(), l.n_embd, out.data(), l.n_embd, act.data(), l.n_ff, lane.data(),
                l.n_embd, fill_lane);
}

std::vector<uint32_t> all_types_for_moe() {
    return { q4::T_F32, q4::T_F16, q4::T_BF16, q4::T_Q8_0, q4::T_Q4_0, q4::T_Q4_K, q4::T_Q5_K,
             q4::T_Q6_K, q4::T_IQ4_XS, q4::T_MXFP4, q4::T_IQ1_S, q4::T_IQ1_M, q4::T_IQ2_XXS, q4::T_IQ2_XS };
}

// the values per block of a type: a row must hold a whole number of them
int32_t block_of(uint32_t type) { return (int32_t) q4::get_type_info(type)->block; }

int32_t round_to_block(int32_t n, int32_t bs) { return bs <= 1 ? n : (n + bs - 1) / bs * bs; }

// ne experts, each with its own bytes: a 3-D tensor's blocks, expert after expert
std::vector<uint8_t> make_experts(q4t::rng & r, uint32_t type, int64_t n_in, int32_t n_out, int32_t ne) {
    const uint64_t       eb = q4::row_bytes(type, n_in) * (uint64_t) n_out;
    std::vector<uint8_t> all((size_t) (eb * (uint64_t) ne));
    for (int32_t e = 0; e < ne; ++e) {
        const std::vector<uint8_t> one = make_weight(r, type, n_in, n_out);
        std::memcpy(all.data() + (size_t) eb * (size_t) e, one.data(), one.size());
    }
    return all;
}

// ne copies of one expert's bytes (for a refusal case, where the values do not matter)
std::vector<uint8_t> repeat_experts(const std::vector<uint8_t> & one, int32_t ne) {
    std::vector<uint8_t> all(one.size() * (size_t) ne);
    for (int32_t e = 0; e < ne; ++e) {
        std::memcpy(all.data() + (size_t) e * one.size(), one.data(), one.size());
    }
    return all;
}

// a layer's expert weights: the gate/up type, the down type (UINT32_MAX: the same) and merged or separate gate/up
struct wmix {
    uint32_t ty     = q4::T_F32;
    uint32_t dty    = UINT32_MAX;
    bool     merged = true;
};

std::string wmix_name(const wmix & m) {
    std::string s = q4::type_name(m.ty);
    if (m.dty != UINT32_MAX) {
        s += std::string(" gate/up, ") + q4::type_name(m.dty) + " down";
    }
    return s + (m.merged ? "" : " separate");
}

// the values per block a layer's rows must hold a whole number of
int32_t wmix_block(const wmix & m) { return std::max(block_of(m.ty), m.dty == UINT32_MAX ? 1 : block_of(m.dty)); }

// the expert bytes of a layer whose shapes and types are set (merged: gate/up then down, as before the mixed types)
void make_layer_experts(q4t::rng & r, layer & l) {
    if (l.merged) {
        l.gu_b = make_experts(r, l.type, l.n_embd, 2 * l.n_ff, l.ne);
    } else {
        l.gate_b = make_experts(r, l.type, l.n_embd, l.n_ff, l.ne);
        l.up_b   = make_experts(r, l.type, l.n_embd, l.n_ff, l.ne);
    }
    l.down_b = make_experts(r, down_type(l), l.n_ff, l.n_embd, l.ne);
}

// ----------------------------------------------------------------------------------------------------------------
#if defined(Q4T_FFN_DEVICE)

// one whole MoE layer on the device, as the backend schedules it (4.7): the router logits and the shared expert's
// gate logit by G3's GEMV, the router, the shared expert by G3's GEMV and G5's swiglu with the epilogue q4_epi_col on
// its down product (y = v * sg[t]), then the routed experts (decode: q4k_moe_up and q4k_moe_down per launch of at most
// 8 inputs; prefill: the dispatch, the slot kernels and the combine). The GEMV takes at most 8 columns: a longer step
// runs it per 8 columns (a column's result does not depend on the others). Everything is queued; dev_wait() waits.

#if defined(Q4_GPU_SYCL)
#    define Q4T_Q(fn, a) q4s_##fn(q4t::queue(), a)
#else
#    define Q4T_Q(fn, a) q4g_##fn((q4g_stream_t) 0, a)
#endif

void dev_wait() {
#if defined(Q4_GPU_SYCL)
    q4t::queue().wait_and_throw();
#else
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

struct ffn_weights {
    q4_wdesc gate_inp, sh_gate_inp, gate_sh, up_sh, down_sh, gate_up, gate, up, down;
    int32_t  n_embd = 0, n_ff = 0, n_sh = 0, ne = 0, k0 = 0, k_il = 0, n_groups = 0, n_group_used = 0;
};

void gemv_queue(const q4_wdesc & w, const float * x, int32_t ldx, float * y, int32_t ldy, int32_t T,
                int32_t epi = q4_epi_none, const float * col_scale = nullptr) {
    for (int32_t t0 = 0; t0 < T; t0 += 8) {
        q4a_mm m{};
        m.w         = w;
        m.x         = x + (int64_t) t0 * ldx;
        m.ldx       = ldx;
        m.y         = y + (int64_t) t0 * ldy;
        m.ldy       = ldy;
        m.T         = std::min<int32_t>(8, T - t0);
        m.epi       = epi;
        m.col_scale = col_scale != nullptr ? col_scale + t0 : nullptr;
        Q4T_Q(gemv, m);
    }
}

struct ffn_device {
    dbuf<float>   cur, logits, sg_logit, wts, sg, u, g, a_sh, sh, act, lane, out;
    dbuf<int32_t> sel, counts, tiles, bucket, n_used;

    void alloc(const ffn_weights & w, int32_t t_cap) {
        const size_t T = (size_t) t_cap, slots = T * (size_t) w.k0;
        for (dbuf<float> * b : { &cur, &sh, &out }) {
            b->set(std::vector<float>(T * (size_t) w.n_embd, 0.0f));
        }
        for (dbuf<float> * b : { &u, &g, &a_sh }) {
            b->set(std::vector<float>(T * (size_t) w.n_sh, 0.0f));
        }
        logits.set(std::vector<float>(T * (size_t) w.ne, 0.0f));
        sg_logit.set(std::vector<float>(T, 0.0f));
        sg.set(std::vector<float>(T, 0.0f));
        wts.set(std::vector<float>(slots, 0.0f));
        act.set(std::vector<float>(slots * (size_t) w.n_ff, 0.0f));
        lane.set(std::vector<float>(slots * (size_t) w.n_embd, 0.0f));
        sel.set(std::vector<int32_t>(slots, 0));
        bucket.set(std::vector<int32_t>(slots, 0));
        counts.set(std::vector<int32_t>((size_t) w.ne, 0));
        tiles.set(std::vector<int32_t>((size_t) q4a_moe_tile_cap(t_cap, w.k_il, w.ne) * 3, 0));
        n_used.set(std::vector<int32_t>(1, 0));
    }

    // the routed experts' arguments for inputs t0 .. t0 + n - 1
    q4a_moe moe(const ffn_weights & w, int32_t t0, int32_t n) {
        q4a_moe a;
        a.gate_up = w.gate_up; a.gate = w.gate; a.up = w.up; a.down = w.down;
        a.cur = cur.p + (int64_t) t0 * w.n_embd; a.ldx = w.n_embd; a.T = n;
        a.sel = sel.p + (int64_t) t0 * w.k0; a.lsel = w.k0; a.k0 = w.k0; a.k_il = w.k_il;
        a.wts = wts.p + (int64_t) t0 * w.k0; a.lwt = w.k0;
        a.act = act.p + (int64_t) t0 * w.k0 * w.n_ff; a.lda = w.n_ff;
        a.lane = lane.p + (int64_t) t0 * w.k0 * w.n_embd; a.ldlane = w.n_embd;
        a.sh = sh.p + (int64_t) t0 * w.n_embd; a.ldh = w.n_embd;
        a.out = out.p + (int64_t) t0 * w.n_embd; a.ldo = w.n_embd;
        a.n_ff = w.n_ff; a.n_embd = w.n_embd; a.n_expert = w.ne;
        a.counts = counts.p; a.tiles = tiles.p; a.n_tiles = q4a_moe_tile_cap(n, w.k_il, w.ne);
        a.bucket = bucket.p; a.n_tiles_used = n_used.p; a.zero_counts = 1;
        return a;
    }

    // the router and its two GEMVs for inputs t0 .. t0 + n - 1
    void router(const ffn_weights & w, int32_t t0, int32_t n) {
        const float * x = cur.p + (int64_t) t0 * w.n_embd;
        gemv_queue(w.gate_inp, x, w.n_embd, logits.p + (int64_t) t0 * w.ne, w.ne, n);
        gemv_queue(w.sh_gate_inp, x, w.n_embd, sg_logit.p + t0, 1, n);
        q4a_router r;
        r.logits = logits.p + (int64_t) t0 * w.ne; r.ld = w.ne; r.sg_logit = sg_logit.p + t0;
        r.T = n; r.ne = w.ne; r.k0 = w.k0; r.n_groups = w.n_groups; r.n_group_used = w.n_group_used;
        r.sel = sel.p + (int64_t) t0 * w.k0; r.wts = wts.p + (int64_t) t0 * w.k0; r.sg = sg.p + t0; r.k_il = w.k_il;
        Q4T_Q(router, r);
    }

    // the shared expert for inputs t0 .. t0 + n - 1 (needs the router's sg)
    void shared(const ffn_weights & w, int32_t t0, int32_t n) {
        const float * x = cur.p + (int64_t) t0 * w.n_embd;
        float *       up = u.p + (int64_t) t0 * w.n_sh, * gp = g.p + (int64_t) t0 * w.n_sh;
        float *       ap = a_sh.p + (int64_t) t0 * w.n_sh;
        gemv_queue(w.up_sh, x, w.n_embd, up, w.n_sh, n);
        gemv_queue(w.gate_sh, x, w.n_embd, gp, w.n_sh, n);
        q4a_elem e;
        e.op = q4_elem_swiglu; e.a = gp; e.lda = w.n_sh; e.b = up; e.ldb = w.n_sh; e.y = ap; e.ldy = w.n_sh;
        e.rows = n; e.n = w.n_sh;
        Q4T_Q(elem, e);
        gemv_queue(w.down_sh, ap, w.n_sh, sh.p + (int64_t) t0 * w.n_embd, w.n_embd, n, q4_epi_col, sg.p + t0);
    }

    // the routed experts for inputs t0 .. t0 + n - 1 (needs sel, wts and sh)
    void routed(const ffn_weights & w, int32_t t0, int32_t n, bool prefill) {
        if (prefill) {
            const q4a_moe a = moe(w, t0, n);
            Q4T_Q(moe_count, a);
            Q4T_Q(moe_scan, a);
            Q4T_Q(moe_fill, a);
            Q4T_Q(moe_up_slots, a);
            Q4T_Q(moe_down_slots, a);
            Q4T_Q(moe_combine, a);
            return;
        }
        for (int32_t s = t0; s < t0 + n; s += 8) {
            const q4a_moe a = moe(w, s, std::min<int32_t>(8, t0 + n - s));
            Q4T_Q(moe_up, a);
            Q4T_Q(moe_down, a);
        }
    }

    // one step: the whole layer for inputs t0 .. t0 + n - 1
    void step(const ffn_weights & w, int32_t t0, int32_t n, bool prefill) {
        router(w, t0, n);
        shared(w, t0, n);
        routed(w, t0, n, prefill);
    }
};

// a weight on the device: n_expert blocks (n_expert 1: a 2-D weight, expert_stride 0)
q4_wdesc upload_weight(std::vector<std::unique_ptr<dev_matrix>> & keep, const uint8_t * src, uint32_t type,
                       int32_t n_in, int32_t n_out, int32_t n_expert) {
    keep.emplace_back(new dev_matrix);
    keep.back()->upload(src, type, n_in, n_out, n_expert, {});
    q4_wdesc d = keep.back()->desc();
    if (n_expert == 1) {
        d.expert_stride = 0;
    }
    return d;
}
#endif  // Q4T_FFN_DEVICE

// ----------------------------------------------------------------------------------------------------------------
// class S for selections: the same sets, a flagged step may swap experts within 1e-5 relative of the k-th

bool same_set(const std::vector<int32_t> & a, const std::vector<int32_t> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    std::vector<int32_t> x = a, y = b;
    std::sort(x.begin(), x.end());
    std::sort(y.begin(), y.end());
    return x == y;
}

bool check_sel_S(const std::string & what, const std::vector<int32_t> & got, const std::vector<int32_t> & want,
                 const std::vector<float> & probs, int T, int ne, int k0, double tie_rel = 1e-5) {
    int    bad = 0, flagged = 0, first = -1;
    double worst = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> g(k0), w(k0);
        for (int j = 0; j < k0; ++j) {
            g[(size_t) j] = got[(int64_t) t * k0 + j];
            w[(size_t) j] = want[(int64_t) t * k0 + j];
        }
        if (same_set(g, w)) {
            continue;
        }
        // the reference's probabilities, sorted descending: p_k is the k0-th. With group-limited routing the caller
        // passes the masked row (the experts of a dropped group at -infinity): the boundary is the k0-th masked
        // probability, and a pick from a dropped group is never inside the window
        std::vector<float> p(probs.begin() + (int64_t) t * ne, probs.begin() + (int64_t) (t + 1) * ne);
        std::vector<float> s = p;
        std::sort(s.begin(), s.end(), [](float a, float b) { return a > b; });
        const double pk     = s[(size_t) (k0 - 1)];
        const double window = tie_rel * std::fabs(pk);
        // the symmetric difference of the two multisets, by value: only experts within the window of p_k may take
        // part in a swap, so the k0 top entries that both sides agree on are left out of this comparison. A repeated
        // expert leaves both sizes at k0 but shows up here (one extra copy against the boundary expert the kernel
        // did not pick), and a duplicate of a top expert is far outside the window.
        std::vector<char>    used(k0, 0);
        std::vector<int32_t> diff;
        for (int j = 0; j < k0; ++j) {
            int m = 0;
            while (m < k0 && (used[(size_t) m] != 0 || w[(size_t) m] != g[(size_t) j])) {
                ++m;
            }
            if (m < k0) {
                used[(size_t) m] = 1;  // this copy of the expert is common to both sides
            } else {
                diff.push_back(g[(size_t) j]);
            }
        }
        for (int j = 0; j < k0; ++j) {
            if (used[(size_t) j] == 0) {
                diff.push_back(w[(size_t) j]);
            }
        }
        bool ok = true;
        for (int32_t e : diff) {
            const double dv = std::fabs((double) p[(size_t) e] - pk);
            worst           = std::max(worst, window > 0 ? dv / window : (dv == 0 ? 0.0 : INFINITY));
            ok              = ok && !(dv > window);
        }
        if (ok) {
            ++flagged;
        } else {
            if (first < 0) {
                first = t;
            }
            ++bad;
        }
    }
    char d[160];
    std::snprintf(d, sizeof d, "%d of %d steps differ, %d inside the 1e-5 window (first at %d, worst %.3f windows)",
                  bad, T, flagged, first, worst);
    return q4t::record(what, "S", (double) bad, 0.0, bad == 0, d);
}

// ----------------------------------------------------------------------------------------------------------------
// the router: synthetic logits with planted ties

void router_case(const std::string & what, int32_t T, int32_t ne, int32_t k0, int32_t k_il, int32_t ng, int32_t ngu,
                 int ties, uint64_t seed) {
    q4t::rng    r(seed);
    layer       l;
    l.T    = T;
    l.ne   = ne;
    l.k0   = k0;
    l.k_il = k_il;
    l.ng   = ng;
    l.ngu  = ngu;
    make_logits(r, l, ties);

    dbuf<float>   logits(l.logits), sg_logit(l.sg_logit);
    dbuf<int32_t> sel((size_t) ((int64_t) T * k0));
    dbuf<float>   wts((size_t) ((int64_t) T * k0)), sg((size_t) T);
    q4a_router            a;
    a.logits       = logits.p;
    a.ld           = ne;
    a.sg_logit     = sg_logit.p;
    a.T            = T;
    a.ne           = ne;
    a.k0           = k0;
    a.n_groups     = ng;
    a.n_group_used = ngu;
    a.sel          = sel.p;
    a.wts          = wts.p;
    a.sg           = sg.p;
    a.k_il         = k_il;
    router_launch(a);

    const std::vector<int32_t> got_sel = sel.download();
    const std::vector<float>   got_wts = wts.download();
    const std::vector<float>   got_sg  = sg.download();

    // the twin of the kernels (bit for bit) and the reference (double sums, std::exp, sorted picks)
    q4c_router_in in;
    in.logits      = l.logits.data();
    in.ld          = ne;
    in.sg_logit    = l.sg_logit.data();
    in.T           = T;
    in.ne          = ne;
    in.k0          = k0;
    in.k_il        = k_il;
    in.n_groups    = ng;
    in.n_group_used = ngu;
    std::vector<int32_t> twin_sel;
    std::vector<float>   twin_wts, twin_sg, twin_probs;
    q4c_moe_router(in, 256, twin_sel, twin_wts, twin_sg, &twin_probs);
    q4c_router_ref ref;
    q4c_moe_router_ref(in, ref);

    q4t::check_ints(what + ": selections = the twin (total order)", got_sel.data(), twin_sel.data(), got_sel.size());
    q4t::check_bits(what + ": weights = the twin", got_wts, twin_wts);
    q4t::check_ints(what + ": sigmoid gate = the twin", got_sg.data(), twin_sg.data(), got_sg.size());
    q4t::check_U(what + ": probabilities U(8) against the double reference", twin_probs.data(), ref.probs.data(),
                 ref.probs.size(), 8.0);
    q4t::check_U(what + ": weights U(8) against the double reference", got_wts.data(), ref.wts.data(),
                 got_wts.size(), 8.0);
    q4t::check_U(what + ": sigmoid gate U(8)", got_sg.data(), ref.sg.data(), got_sg.size(), 8.0);
    // the reference's own selection (sorted) in class S, on the masked probabilities (= probs without groups)
    check_sel_S(what + ": selections S against the sorted reference", got_sel, ref.sel, ref.pmask, T, ne, k0);
}

Q4T_CASE(moe_router_ties) {
    router_case("router ne 8 k2", 4, 8, 2, 2, 0, 0, 3, 0x9e01);
    router_case("router ne 16 k4", 5, 16, 4, 4, 0, 0, 6, 0x9e02);
    router_case("router ne 64 k8", 3, 64, 8, 8, 0, 0, 12, 0x9e03);
    router_case("router ne 256 k8", 2, 256, 8, 8, 0, 0, 20, 0x9e04);
    router_case("router ne 256 k4 k_il 2", 3, 256, 4, 2, 0, 0, 8, 0x9e05);
    router_case("router ne 12 k1", 2, 12, 1, 1, 0, 0, 2, 0x9e06);
    // identical logits everywhere: every probability ties, the order is the index
    {
        layer l;
        l.T = 3; l.ne = 16; l.k0 = 4; l.k_il = 4;
        l.logits.assign((size_t) (3 * 16), 0.5f);
        l.sg_logit.assign(3, 0.0f);
        dbuf<float>   logits(l.logits), sg_logit(l.sg_logit);
        dbuf<int32_t> sel((size_t) (3 * 4));
        dbuf<float>   wts((size_t) (3 * 4)), sg(3);
        q4a_router            a;
        a.logits = logits.p; a.ld = 16; a.sg_logit = sg_logit.p; a.T = 3; a.ne = 16; a.k0 = 4; a.n_groups = 0;
        a.n_group_used = 0; a.sel = sel.p; a.wts = wts.p; a.sg = sg.p; a.k_il = 4;
        router_launch(a);
        const std::vector<int32_t> got = sel.download();
        bool                       ok  = true;
        for (int t = 0; t < 3; ++t) {
            for (int j = 0; j < 4; ++j) {
                ok = ok && got[(size_t) (t * 4 + j)] == j;
            }
        }
        Q4T_CHECK(ok, "all-tied logits: the selection must be experts 0, 1, 2, 3");
        const std::vector<float> w = wts.download();
        for (float x : w) {
            Q4T_CHECK(std::fabs(x - 0.25f) < 1e-7f, "all-tied weights must be 1/4, got %.9g", (double) x);
        }
    }
}

Q4T_CASE(moe_router_groups) {
    router_case("router groups ne 16 g4 u2 k4", 4, 16, 4, 4, 4, 2, 8, 0x9f01);
    router_case("router groups ne 64 g8 u3 k8", 3, 64, 8, 8, 8, 3, 16, 0x9f02);
    router_case("router groups ne 32 g2 u1 k4", 4, 32, 4, 4, 2, 1, 10, 0x9f03);
    // planted ties between group scores: two groups with the same two best probabilities
    {
        const int32_t ne = 16, ng = 4, k0 = 4;
        layer         l;
        l.T = 2; l.ne = ne; l.k0 = k0; l.k_il = k0; l.ng = ng; l.ngu = 2;
        l.logits.assign((size_t) (2 * ne), -3.0f);
        // groups 0 and 3 hold the same top pair, group 1 the next, group 2 the lowest
        for (int t = 0; t < 2; ++t) {
            float * row = l.logits.data() + t * ne;
            row[0] = 2.0f; row[1] = 1.5f;   // group 0
            row[4] = 1.0f; row[5] = 0.75f;  // group 1
            row[8] = -1.0f; row[9] = -1.2f; // group 2
            row[12] = 2.0f; row[13] = 1.5f; // group 3: a tie with group 0
        }
        l.sg_logit.assign((size_t) l.T, 0.25f);
        dbuf<float>   logits(l.logits), sg_logit(l.sg_logit);
        dbuf<int32_t> sel((size_t) ((int64_t) l.T * k0));
        dbuf<float>   wts((size_t) ((int64_t) l.T * k0)), sg((size_t) l.T);
        q4a_router            a;
        a.logits = logits.p; a.ld = ne; a.sg_logit = sg_logit.p; a.T = l.T; a.ne = ne; a.k0 = k0;
        a.n_groups = ng; a.n_group_used = 2; a.sel = sel.p; a.wts = wts.p; a.sg = sg.p; a.k_il = k0;
        router_launch(a);
        const std::vector<int32_t> got = sel.download();
        // groups 0 and 3 tie for the second kept place: both stay (the rank counts the groups that beat a group,
        // so a tie inside the top n_group_used keeps both), and the top-k0 then walks the probabilities in the total
        // order: 2.0 at 0 and 12 (the lower index first), then 1.5 at 1 and 13
        const std::vector<int32_t> want = { 0, 12, 1, 13, 0, 12, 1, 13 };
        Q4T_CHECK(got == want, "group tie: the masked top-k must follow the total order (got %d %d %d %d)",
                  (int) got[0], (int) got[1], (int) got[2], (int) got[3]);
        // a tie at the boundary: groups 1 and 3 tie for the last kept place; the lower index keeps it, and the
        // experts of group 3 (equal probabilities to group 1's) are masked
        for (int t = 0; t < 2; ++t) {
            float * row = l.logits.data() + t * ne;
            row[12] = 1.0f; row[13] = 0.75f; row[14] = -3.0f; row[15] = -3.0f;
        }
        logits.upload(l.logits);
        router_launch(a);
        const std::vector<int32_t> got2  = sel.download();
        const std::vector<int32_t> want2 = { 0, 1, 4, 5, 0, 1, 4, 5 };
        Q4T_CHECK(got2 == want2, "group tie at the boundary: the lower group index is kept (got %d %d %d %d)",
                  (int) got2[0], (int) got2[1], (int) got2[2], (int) got2[3]);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the routed experts against the twins

void experts_case(const std::string & what, uint32_t type, bool merged, int32_t T, int32_t n_embd, int32_t n_ff,
                  int32_t ne, int32_t k0, int32_t k_il, uint64_t seed, uint32_t dtype = UINT32_MAX) {
    q4t::rng    r(seed);
    const int32_t bs = std::max(block_of(type), dtype == UINT32_MAX ? 1 : block_of(dtype));
    n_embd           = round_to_block(n_embd, bs);
    n_ff             = round_to_block(n_ff, bs);
    layer l;
    l.T = T; l.n_embd = n_embd; l.n_ff = n_ff; l.ne = ne; l.k0 = k0; l.k_il = k_il;
    l.type = type; l.dtype = dtype; l.merged = merged;
    make_logits(r, l, 0);
    l.gu_b   = make_experts(r, type, n_embd, merged ? 2 * n_ff : n_ff, ne);
    if (!merged) {
        l.gate_b = make_experts(r, type, n_embd, n_ff, ne);
        l.up_b   = make_experts(r, type, n_embd, n_ff, ne);
    }
    l.down_b = make_experts(r, dtype == UINT32_MAX ? type : dtype, n_ff, n_embd, ne);
    allocate(l);
    fill_random(r, l.cur, -1.0f, 1.0f);
    fill_random(r, l.sh, -0.5f, 0.5f);
    // the routing: sel from the twin, so the expert kernels see a valid selection
    q4c_router_in in;
    in.logits = l.logits.data(); in.ld = ne; in.sg_logit = l.sg_logit.data(); in.T = T; in.ne = ne; in.k0 = k0;
    in.k_il = k_il; in.n_groups = 0; in.n_group_used = 0;
    std::vector<float> sg;
    q4c_moe_router(in, 256, l.sel, l.wts, sg, nullptr);

    device_layer d;
    d.build(l, {});
    d.routing(l);
    q4a_moe a = d.moe(l);
    up_launch(a);
    down_launch(a);
    const std::vector<float> got_act = d.act.download();
    const std::vector<float> got_out = d.out.download();

    std::vector<float> ref_act, ref_lane, ref_out;
    twin_ffn(l, {}, l.gu_b, l.gate_b, l.up_b, l.down_b, ref_act, ref_lane, ref_out);
    q4t::check_bits(what + ": act = the twin", got_act, ref_act);
    q4t::check_bits(what + ": out = the twin", got_out, ref_out);
}

Q4T_CASE(moe_experts) {
    for (uint32_t ty : all_types_for_moe()) {
        char nm[32];
        std::snprintf(nm, sizeof nm, "0x%x", (unsigned) ty);
        experts_case(std::string("experts ") + q4::type_name(ty) + " merged T4", ty, true, 4, 96, 48, 8, 2, 2,
                     0x1000 + ty);
        experts_case(std::string("experts ") + q4::type_name(ty) + " separate T1", ty, false, 1, 64, 32, 4, 2, 2,
                     0x2000 + ty);
    }
    // odd sizes, more slots than a 16-group, k_il < k0, T up to 8
    experts_case("experts f32 ne 32 k8 k_il 5 T8", q4::T_F32, true, 8, 128, 96, 32, 8, 5, 0x3001);
    experts_case("experts q4_k k1 T1", q4::T_Q4_K, true, 1, 64, 32, 2, 1, 1, 0x3002);
    experts_case("experts q8_0 n_ff 16", q4::T_Q8_0, false, 3, 64, 16, 4, 2, 2, 0x3003);
    experts_case("experts f16 n_ff 1", q4::T_F16, true, 2, 32, 1, 2, 2, 2, 0x3004);
    experts_case("experts f32 n_embd 17", q4::T_F32, true, 2, 17, 33, 2, 2, 2, 0x3005);
    // a down type other than the gate/up type, as quantised files write them (Q3_K_M: Q3_K with Q4_K; Q4_K_M: Q4_K
    // with Q6_K; UD-IQ1_S: separate IQ1_S or IQ1_M gate/up with IQ2_XXS, IQ2_XS or Q4_K down): each kernel decodes
    // its own tensor's type
    experts_case("experts q3_k gate/up, q4_k down, separate T3", q4::T_Q3_K, false, 3, 256, 256, 8, 4, 4, 0x3006,
                 q4::T_Q4_K);
    experts_case("experts q4_k gate/up, q6_k down, merged T8", q4::T_Q4_K, true, 8, 256, 256, 16, 8, 8, 0x3007,
                 q4::T_Q6_K);
    experts_case("experts f16 gate/up, q8_0 down, merged T2", q4::T_F16, true, 2, 64, 96, 4, 2, 2, 0x3008, q4::T_Q8_0);
    experts_case("experts iq1_s gate/up, iq2_xxs down, separate T3", q4::T_IQ1_S, false, 3, 256, 256, 8, 4, 4, 0x3009,
                 q4::T_IQ2_XXS);
    experts_case("experts iq1_m gate/up, iq2_xs down, separate T4 k8 k_il 6", q4::T_IQ1_M, false, 4, 256, 256, 8, 8, 6,
                 0x300a, q4::T_IQ2_XS);
    experts_case("experts iq1_s gate/up, q4_k down, separate T1", q4::T_IQ1_S, false, 1, 256, 256, 8, 2, 2, 0x300b,
                 q4::T_Q4_K);
    // Q6_K at dot lengths of 512 values and more (segments of 32: the Metal backend's Q6_K decode kernels,
    // metal/q4m_moe.metal): the real model's shapes, and rows of three blocks (630 bytes) with k_il < k0 and T 3
    experts_case("experts q6_k separate T1 k8 n_embd 2048 n_ff 512", q4::T_Q6_K, false, 1, 2048, 512, 16, 8, 8, 0x3010);
    experts_case("experts q6_k merged T3 k8 k_il 6 n_embd 768 n_ff 768", q4::T_Q6_K, true, 3, 768, 768, 12, 8, 6,
                 0x3011);
}

// ----------------------------------------------------------------------------------------------------------------
// prefill: the dispatch's invariants, and the tiled path against the decode path for every token

Q4T_CASE(moe_prefill) {
    // the dispatch's own invariants at a size where an expert's list is cut into tiles of 64
    {
        q4t::rng      r(0x4f01);
        const int32_t ne = 4, k0 = 4, T = 80;
        layer         l;
        l.T = T; l.n_embd = 16; l.n_ff = 16; l.ne = ne; l.k0 = k0; l.k_il = k0; l.type = q4::T_F32;
        l.merged = true;
        make_logits(r, l, 0);
        l.gu_b   = make_experts(r, l.type, l.n_embd, 2 * l.n_ff, ne);
        l.down_b = make_experts(r, l.type, l.n_ff, l.n_embd, ne);
        allocate(l);
        fill_random(r, l.cur, -1.0f, 1.0f);
        fill_random(r, l.sh, -0.5f, 0.5f);
        // a routing where one expert takes most slots: 80 tokens x 4 slots over 4 experts
        l.sel.assign((size_t) ((int64_t) T * k0), 0);
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t j = 0; j < k0; ++j) {
                l.sel[(int64_t) t * k0 + j] = (j == 0) ? 0 : (1 + (t + j) % 3);
            }
        }
        l.wts.assign((size_t) ((int64_t) T * k0), 0.25f);
        device_layer d;
        d.build(l, {});
        d.routing(l);
        // the router fills counts[] itself when the field is set (4.7): the same counts as q4k_moe_count
        {
            q4a_router r = d.router(l);
            r.counts     = d.counts.p;
            d.counts.fill_bytes(0);
            router_launch(r);
            const std::vector<int32_t> rc = d.counts.download();
            const std::vector<int32_t> rsel = d.sel.download();
            std::vector<int32_t>       want((size_t) ne, 0);
            for (int32_t t = 0; t < T; ++t) {
                for (int32_t j = 0; j < k0; ++j) {
                    ++want[(size_t) rsel[(int64_t) t * k0 + j]];
                }
            }
            Q4T_CHECK(rc == want, "the router's counts must equal the slots it chose");
        }
        d.routing(l);  // the dispatch below works on the test's own routing, not the router's picks
        q4a_moe a = d.moe(l);
        dispatch_launch(a);
        const std::vector<int32_t> bucket = d.bucket.download();
        const std::vector<int32_t> tiles  = d.tiles.download();
        const int32_t              used   = d.n_tiles_used.download()[0];
        // expert 0 has 80 slots: two tiles, 64 then 16
        int32_t e0_tiles = 0, e0_cols = 0, max_cols = 0;
        for (int32_t n = 0; n < used; ++n) {
            Q4T_CHECK(tiles[(size_t) n * 3 + 2] <= 64, "a tile has %d columns", (int) tiles[(size_t) n * 3 + 2]);
            max_cols = std::max(max_cols, tiles[(size_t) n * 3 + 2]);
            if (tiles[(size_t) n * 3 + 0] == 0) {
                ++e0_tiles;
                e0_cols += tiles[(size_t) n * 3 + 2];
            }
        }
        Q4T_CHECK(e0_tiles == 2 && e0_cols == 80, "expert 0: %d tiles, %d columns (want 2 tiles of 64 and 16)",
                  (int) e0_tiles, (int) e0_cols);
        Q4T_CHECK(max_cols == 64, "the largest tile has %d columns (want 64)", (int) max_cols);
        std::vector<int32_t> seen((size_t) ((int64_t) T * k0), 0);
        int32_t              bad = 0, last_e = -1, filled = 0;
        for (int32_t n = 0; n < used; ++n) {
            const int32_t e = tiles[(size_t) n * 3 + 0];
            bad += e < last_e;  // the bucket is grouped by expert, in ascending order
            last_e = e;
            for (int32_t k = 0; k < tiles[(size_t) n * 3 + 2]; ++k) {
                const int32_t slot = bucket[(size_t) (tiles[(size_t) n * 3 + 1] + k)];
                const int32_t t    = slot / k0;
                bad += l.sel[(int64_t) t * k0 + (slot - t * k0)] != e;
                ++seen[(size_t) slot];
                ++filled;
            }
        }
        for (int32_t v : seen) {
            bad += v != 1;
        }
        Q4T_CHECK(bad == 0, "the bucket must hold every slot once, under its own expert, experts ascending");
        Q4T_CHECK(filled == T * k0, "%d of %d slots dispatched", (int) filled, (int) (T * k0));
        Q4T_CHECK(used <= q4a_moe_tile_cap(T, k0, ne), "%d tiles", (int) used);
    }
    // the tiled path against the decode path, token by token
    // (the real UD-IQ1_S file's pairs too: separate IQ1_S gate/up with IQ2_XXS down, IQ1_M with IQ2_XS; their rows
    // are 256 values wide, so they run 9 inputs over 8 experts: the slot kernels' type path, and 8 + 1 per launch,
    // in a time the ASan run can afford - the tiles of 64 are the F32 and Q8_0 entries' part)
    for (const wmix & mx : { wmix{ q4::T_F32, UINT32_MAX, true }, wmix{ q4::T_Q8_0, UINT32_MAX, true },
                             wmix{ q4::T_IQ1_S, q4::T_IQ2_XXS, false }, wmix{ q4::T_IQ1_M, q4::T_IQ2_XS, false } }) {
        const uint32_t ty    = mx.ty;
        const bool     small = mx.dty != UINT32_MAX;
        q4t::rng       r(0x4100 + ty);
        const int32_t  bs = wmix_block(mx);
        layer          l;
        l.T = small ? 9 : 65; l.n_embd = round_to_block(128, bs); l.n_ff = round_to_block(96, bs);
        l.ne = small ? 8 : 16; l.k0 = 4;
        l.k_il = 3; l.type = ty; l.dtype = mx.dty; l.merged = mx.merged;  // k_il < k0: the slots the reference sums
        make_logits(r, l, 4);
        make_layer_experts(r, l);
        allocate(l);
        fill_random(r, l.cur, -1.0f, 1.0f);
        fill_random(r, l.sh, -0.5f, 0.5f);
        q4c_router_in in;
        in.logits = l.logits.data(); in.ld = l.ne; in.sg_logit = l.sg_logit.data(); in.T = l.T; in.ne = l.ne;
        in.k0 = l.k0; in.k_il = l.k_il; in.n_groups = 0; in.n_group_used = 0;
        std::vector<float> sg;
        q4c_moe_router(in, 256, l.sel, l.wts, sg, nullptr);

        const std::string what = "prefill " + wmix_name(mx) + " ne " + std::to_string(l.ne);

        device_layer d;
        d.build(l, {});
        d.routing(l);
        q4a_moe a = d.moe(l);
        dispatch_launch(a);
        const std::vector<int32_t> bucket = d.bucket.download();
        const std::vector<int32_t> tiles  = d.tiles.download();
        const int32_t              used   = d.n_tiles_used.download()[0];
        {
            std::vector<int32_t> seen((size_t) ((int64_t) l.T * l.k0), 0);
            int32_t              bad = 0, filled = 0;
            for (int32_t n = 0; n < used; ++n) {
                for (int32_t k = 0; k < tiles[(size_t) n * 3 + 2]; ++k) {
                    const int32_t slot = bucket[(size_t) (tiles[(size_t) n * 3 + 1] + k)];
                    const int32_t t    = slot / l.k0;
                    bad += l.sel[(int64_t) t * l.k0 + (slot - t * l.k0)] != tiles[(size_t) n * 3 + 0];
                    ++seen[(size_t) slot];
                    ++filled;
                }
            }
            for (size_t s = 0; s < seen.size(); ++s) {
                bad += seen[s] != ((int32_t) (s % (size_t) l.k0) < l.k_il ? 1 : 0);  // slots j >= k_il: never
            }
            Q4T_CHECK(bad == 0, "%s: the bucket must hold every summed slot once, under its own expert",
                      what.c_str());
            Q4T_CHECK(filled == l.T * l.k_il, "%s: %d of %d slots dispatched", what.c_str(), (int) filled,
                      (int) (l.T * l.k_il));
        }

        prefill_launch(a);
        const std::vector<float> pre_act  = d.act.download();
        const std::vector<float> pre_lane = d.lane.download();
        const std::vector<float> pre_out  = d.out.download();

        std::vector<float> ref_act, ref_lane, ref_out;
        twin_ffn(l, {}, l.gu_b, l.gate_b, l.up_b, l.down_b, ref_act, ref_lane, ref_out, true);
        q4t::check_bits(what + ": act = the twin", pre_act, ref_act);
        q4t::check_bits(what + ": lane (d rows) = the twin", pre_lane, ref_lane);
        q4t::check_bits(what + ": out = the twin", pre_out, ref_out);

        // decode: the same T tokens one per launch (a step of one input each), then at most 8 per launch
        for (int32_t step : { 1, 8 }) {
            if (step == 1 && ty != q4::T_F32) {
                continue;  // one input per launch: F32 only (the emulation's time); the step is type-independent
            }
            device_layer dd;
            dd.build(l, {});
            dd.routing(l);
            q4a_moe b = dd.moe(l);
            for (int32_t t0 = 0; t0 < l.T; t0 += step) {
                const int32_t n = std::min<int32_t>(step, l.T - t0);
                q4a_moe       c = b;
                c.T            = n;
                c.cur          = b.cur + (int64_t) t0 * l.n_embd;
                c.sel          = b.sel + (int64_t) t0 * l.k0;
                c.wts          = b.wts + (int64_t) t0 * l.k0;
                c.act          = b.act + (int64_t) t0 * l.k0 * l.n_ff;
                c.lane         = b.lane + (int64_t) t0 * l.k0 * l.n_embd;
                c.sh           = b.sh + (int64_t) t0 * l.n_embd;
                c.out          = b.out + (int64_t) t0 * l.n_embd;
                up_launch(c);
                down_launch(c);
            }
            const std::vector<float> dec_out = dd.out.download();
            q4t::check_bits(what + ": prefill of " + std::to_string(l.T) + " = decode " + std::to_string(step) +
                                " per launch",
                            pre_out, dec_out);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// lane parity: experts split between the device and the CPU lane

Q4T_CASE(moe_lane) {
    // (the real UD-IQ1_S file's pairs too: separate IQ1_S gate/up with IQ2_XXS down, IQ1_M with IQ2_XS)
    for (const wmix & mx : { wmix{ q4::T_F32, UINT32_MAX, true }, wmix{ q4::T_Q8_0, UINT32_MAX, true },
                             wmix{ q4::T_Q4_K, UINT32_MAX, true }, wmix{ q4::T_IQ1_S, q4::T_IQ2_XXS, false },
                             wmix{ q4::T_IQ1_M, q4::T_IQ2_XS, false } }) {
        const uint32_t ty = mx.ty;
        q4t::rng       r(0x5000 + ty);
        const int32_t  bs = wmix_block(mx);
        layer          l;
        l.T = 3; l.n_embd = round_to_block(96, bs); l.n_ff = round_to_block(64, bs); l.ne = 8; l.k0 = 2; l.k_il = 2;
        l.type = ty; l.dtype = mx.dty; l.merged = mx.merged;
        make_logits(r, l, 2);
        make_layer_experts(r, l);
        allocate(l);
        fill_random(r, l.cur, -1.0f, 1.0f);
        fill_random(r, l.sh, -0.5f, 0.5f);
        q4c_router_in in;
        in.logits = l.logits.data(); in.ld = l.ne; in.sg_logit = l.sg_logit.data(); in.T = l.T; in.ne = l.ne;
        in.k0 = l.k0; in.k_il = l.k_il; in.n_groups = 0; in.n_group_used = 0;
        std::vector<float> sg;
        q4c_moe_router(in, 256, l.sel, l.wts, sg, nullptr);

        const std::string what = "lane parity " + wmix_name(mx);

        // (a) every expert on the device
        device_layer a_dev;
        a_dev.build(l, {});
        a_dev.routing(l);
        q4a_moe a = a_dev.moe(l);
        up_launch(a);
        down_launch(a);
        const std::vector<float> all_dev = a_dev.out.download();

        // (b) half of the experts on the CPU lane; the lane's rows come from q4c_moe_lane
        std::vector<int32_t> absent;
        for (int32_t e = 0; e < l.ne; e += 2) {
            absent.push_back(e);
        }
        device_layer b_dev;
        b_dev.build(l, absent);
        b_dev.routing(l);
        q4a_moe b = b_dev.moe(l);
        std::vector<float> lane_host((size_t) ((int64_t) l.T * l.k0 * l.n_embd), 0.0f);
        std::vector<uint8_t> gu_b(l.gu_b), gate_b(l.gate_b), up_b(l.up_b), down_b(l.down_b);
        // the CPU lane computes act and lane for the absent experts on the host, then both go to the device
        {
            q4c_wmat gu, gate, up, down;
            twin_mats(l, gu_b, gate_b, up_b, down_b, gu, gate, up, down);
            std::vector<const uint8_t *> tab((size_t) l.ne, nullptr);
            for (int32_t e = 0; e < l.ne; ++e) {
                tab[(size_t) e] = down.data + (uint64_t) e * down.expert_stride;
            }
            for (int32_t e : absent) {
                tab[(size_t) e] = nullptr;
            }
            down.live = tab.data();
            std::vector<float> act_host((size_t) ((int64_t) l.T * l.k0 * l.n_ff), 0.0f);
            q4c_moe_lane(gu, gate, up, down, l.cur.data(), l.T, l.n_embd, l.n_embd, l.n_ff, l.sel.data(), l.k0, l.k0,
                         l.k_il, act_host.data(), l.n_ff, lane_host.data(), l.n_embd);
            q4t::dev_copy(b_dev.act.p, act_host.data(), act_host.size() * sizeof(float));
        }
        q4t::dev_copy(b_dev.lane.p, lane_host.data(), lane_host.size() * sizeof(float));
        up_launch(b);
        down_launch(b);
        const std::vector<float> split = b_dev.out.download();
        q4t::check_bits(what + ": an expert on the CPU lane gives the device's bits", split, all_dev);
        // (c) the prefill path with the same split: the slot kernels skip the absent experts, whose d rows the CPU
        // lane wrote into the lane buffer, and the combine reads every slot from it
        device_layer c_dev;
        c_dev.build(l, absent);
        c_dev.routing(l);
        q4t::dev_copy(c_dev.lane.p, lane_host.data(), lane_host.size() * sizeof(float));
        q4a_moe c = c_dev.moe(l);
        dispatch_launch(c);
        prefill_launch(c);
        const std::vector<float> split_pre = c_dev.out.download();
        q4t::check_bits(what + ": the prefill path with experts on the CPU lane gives the device's bits", split_pre,
                        all_dev);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the tiny models against the reference's dumps

#if defined(Q4T_HAVE_REF) && defined(Q4T_FFN_DEVICE)

// one micro-batch of a model's first and last MoE layers through both paths; full: also the prefill path on the
// twin's routing with its intermediates against the dumps, and the device layer as decode steps of one input
void real_model_case(const std::string & variant, const std::vector<int32_t> & tokens, bool full) {
    std::unique_ptr<q4::model> m = q4t::load_tiny(variant);
    if (!m) {
        const char * opt = std::getenv("Q4_TINY_OPTIONAL");
        if (opt && *opt == '1') {
            q4t::note("  (%s: skipped, no such tiny model)\n", variant.c_str());
            return;
        }
        Q4T_CHECK(false, "%s: the tiny model is missing (tools/qwen4/make_tiny_gguf.py, or Q4_TINY_OPTIONAL=1)",
                  variant.c_str());
        return;
    }
    q4::ref_engine e(*m);
    q4t::dump_capture cap;
    cap.attach(e);
    const int32_t seq = e.seq_new();
    e.forward_tokens(seq, tokens);
    q4t::dump_capture::detach(e);

    q4w_plan plan = q4w_make_plan(*m);
    const q4::hparams & hp = m->hp();

    // the first and the last MoE layer of this visit (the emulation's cost grows with the number of launches, and
    // the arithmetic of every layer is the same)
    std::vector<uint32_t> layers = { 0 };
    if (hp.n_layer > 1) {
        layers.push_back(hp.n_layer - 1);
    }
    for (uint32_t il : layers) {
        const q4t::dump_tensor * dl = cap.find("ffn_moe_logits", (int) il, 0, 0);
        if (dl == nullptr) {
            continue;
        }
        const q4t::dump_tensor & d_logits = *dl;
        const q4t::dump_tensor & d_cur    = cap.at("hc_mixed", (int) il, 1, 0);
        const q4t::dump_tensor & d_topk   = cap.at("ffn_moe_topk", (int) il, 0, 0);
        const q4t::dump_tensor & d_wts    = cap.at("ffn_moe_weights_norm", (int) il, 0, 0);
        const q4t::dump_tensor & d_sg     = cap.at("shared_expert_gate_sigmoid", (int) il, 0, 0);
        const q4t::dump_tensor & d_out    = cap.at("ffn_out", (int) il, 0, 0);
        const q4t::dump_tensor & d_moe    = cap.at("ffn_moe_out", (int) il, 0, 0);
        const q4t::dump_tensor & d_swiglu = cap.at("ffn_moe_swiglu", (int) il, 0, 0);
        const q4t::dump_tensor & d_down   = cap.at("ffn_moe_down", (int) il, 0, 0);
        const q4t::dump_tensor & d_probs  = cap.at("ffn_moe_probs", (int) il, 0, 0);
        const q4t::dump_tensor & d_shexp  = cap.at("ffn_shexp_gated", (int) il, 0, 0);

        const int32_t T    = (int32_t) d_logits.ne[1];
        const int32_t ne   = (int32_t) d_logits.ne[0];
        const int32_t k0   = (int32_t) d_topk.ne[0];
        const q4w_layer & L = plan.host.layers[il];
        const int32_t n_ff = L.n_ff;
        const int32_t n_embd = (int32_t) hp.n_embd;
        const int32_t n_sh = L.up_sh.n_out;
        Q4T_CHECK(T == (int32_t) d_cur.ne[1] && (int32_t) d_cur.ne[0] == n_embd, "%s layer %u: cur shape",
                  variant.c_str(), il);
        std::string what = variant + " layer " + std::to_string(il);

        // the router on the dumped logits (isolating it from the GEMV)
        {
            dbuf<float>   logits(d_logits.data), sg_logit((size_t) T);
            dbuf<int32_t> sel((size_t) ((int64_t) T * k0));
            dbuf<float>   wts((size_t) ((int64_t) T * k0)), sg((size_t) T);
            const float *         sg_logit_host = nullptr;
            const q4t::dump_tensor * d_sglogit  = cap.find("shared_expert_gate", (int) il, 0, 0);
            std::vector<float>    sg_fallback((size_t) T, 0.0f);
            if (d_sglogit != nullptr) {
                sg_logit_host = d_sglogit->data.data();
            } else {
                sg_logit_host = sg_fallback.data();
            }
            q4t::dev_copy(sg_logit.p, sg_logit_host, (size_t) T * sizeof(float));
            q4a_router a;
            a.logits = logits.p; a.ld = ne; a.sg_logit = sg_logit.p; a.T = T; a.ne = ne; a.k0 = k0;
            a.n_groups = (int32_t) hp.n_expert_groups; a.n_group_used = (int32_t) hp.n_group_used;
            a.sel = sel.p; a.wts = wts.p; a.sg = sg.p; a.k_il = (int32_t) std::min<uint32_t>(k0, hp.n_expert_used[il]);
            router_launch(a);
            const std::vector<int32_t> got_sel = sel.download();
            const std::vector<float>   got_wts = wts.download();
            const std::vector<float>   got_sg  = sg.download();

            std::vector<int32_t> want_sel((size_t) ((int64_t) T * k0));
            for (size_t i = 0; i < want_sel.size(); ++i) {
                want_sel[i] = (int32_t) d_topk.data[i];
            }
            check_sel_S(what + ": selections S", got_sel, want_sel, d_probs.data, T, ne, k0);
            q4t::check_U(what + ": weights U(8)", got_wts.data(), d_wts.data.data(), got_wts.size(), 8.0);
            q4t::check_U(what + ": shared gate U(8)", got_sg.data(), d_sg.data.data(), got_sg.size(), 8.0);
            // the softmax itself: the twin's probabilities (the kernel's p, bit for bit) against the dump
            std::vector<float> twin_probs((size_t) ((int64_t) T * ne));
            for (int32_t t = 0; t < T; ++t) {
                q4c_moe_probs(d_logits.data.data() + (int64_t) t * ne, ne, twin_probs.data() + (int64_t) t * ne, 256);
            }
            q4t::check_U(what + ": probabilities U(8)", twin_probs.data(), d_probs.data.data(), twin_probs.size(), 8.0);
        }
        // the shared expert and the routed experts on the same inputs, through the prefill path
        {
            layer        l;
            l.T = T; l.n_embd = n_embd; l.n_ff = n_ff; l.ne = ne; l.k0 = k0;
            l.k_il = (int32_t) std::min<uint32_t>(k0, hp.n_expert_used[il]);
            l.type = L.down_exps.type;
            l.merged = L.gate_up_exps.data != nullptr;
            allocate(l);
            l.cur.assign((size_t) ((int64_t) T * n_embd), 0.0f);
            // the dumps are [ne][T] and [n_embd][hc][T]; take the transposes
            for (int32_t t = 0; t < T; ++t) {
                std::copy(d_cur.data.begin() + (int64_t) t * n_embd, d_cur.data.begin() + (int64_t) (t + 1) * n_embd,
                          l.cur.begin() + (int64_t) t * n_embd);
            }
            l.logits = d_logits.data;
            l.sg_logit.assign((size_t) T, 0.0f);
            {
                const q4t::dump_tensor * d_sglogit = cap.find("shared_expert_gate", (int) il, 0, 0);
                if (d_sglogit != nullptr) {
                    l.sg_logit = d_sglogit->data;
                }
            }
            q4c_router_in in;
            in.logits = l.logits.data(); in.ld = ne; in.sg_logit = l.sg_logit.data(); in.T = T; in.ne = ne;
            in.k0 = k0; in.k_il = l.k_il; in.n_groups = (int32_t) hp.n_expert_groups;
            in.n_group_used = (int32_t) hp.n_group_used;
            std::vector<float> sg;
            q4c_moe_router(in, 256, l.sel, l.wts, sg, nullptr);

            // the shared expert on the CPU canonical code (the GPU backend runs it on G3 and G5)
            std::vector<float> sh_host((size_t) ((int64_t) T * n_embd), 0.0f);
            q4c_moe_shared(q4c_moe_wmat(L.gate_sh), q4c_moe_wmat(L.up_sh), q4c_moe_wmat(L.down_sh), l.cur.data(), T,
                           n_embd, n_embd, n_sh, sg.data(), sh_host.data(), n_embd);
            q4t::check_N(what + ": shared expert", sh_host.data(), d_shexp.data.data(),
                         (size_t) ((int64_t) T * n_embd), 1e-6);
            l.sh = sh_host;

            // the F32 models: the prefill path on the twin's routing, its intermediates against the dumps
            if (full) {
                // the routed weights to the device
                dev_matrix gu_m, gate_m, up_m, down_m;
                if (l.merged) {
                    gu_m.upload(L.gate_up_exps.data, L.gate_up_exps.type, (int32_t) L.gate_up_exps.n_in,
                                (int32_t) L.gate_up_exps.n_out, ne, {});
                } else {
                    gate_m.upload(L.gate_exps.data, L.gate_exps.type, (int32_t) L.gate_exps.n_in,
                                  (int32_t) L.gate_exps.n_out, ne, {});
                    up_m.upload(L.up_exps.data, L.up_exps.type, (int32_t) L.up_exps.n_in, (int32_t) L.up_exps.n_out, ne,
                                {});
                }
                down_m.upload(L.down_exps.data, L.down_exps.type, (int32_t) L.down_exps.n_in,
                              (int32_t) L.down_exps.n_out, ne, {});
    
                dbuf<float>   cur(l.cur), sh(l.sh), act(l.act), lane(l.lane), out(l.out);
                dbuf<float>   wts(l.wts), sgv(sg);
                dbuf<int32_t> sel(l.sel), counts((size_t) ne), bucket((size_t) ((int64_t) T * k0));
                dbuf<int32_t> n_used((size_t) 1);
                const int32_t         cap_t = q4a_moe_tile_cap(T, l.k_il, ne);
                dbuf<int32_t> tiles((size_t) cap_t * 3);
    
                q4a_moe a;
                a.gate_up = l.merged ? gu_m.desc() : q4_wdesc{};
                a.gate    = l.merged ? q4_wdesc{} : gate_m.desc();
                a.up      = l.merged ? q4_wdesc{} : up_m.desc();
                a.down    = down_m.desc();
                a.cur     = cur.p;
                a.ldx     = n_embd;
                a.T       = T;
                a.sel     = sel.p;
                a.lsel    = k0;
                a.k0      = k0;
                a.k_il    = l.k_il;
                a.wts     = wts.p;
                a.lwt     = k0;
                a.act     = act.p;
                a.lda     = n_ff;
                a.lane    = lane.p;
                a.ldlane  = n_embd;
                a.sh      = sh.p;
                a.ldh     = n_embd;
                a.out     = out.p;
                a.ldo     = n_embd;
                a.n_ff    = n_ff;
                a.n_embd  = n_embd;
                a.n_expert = ne;
                a.counts  = counts.p;
                a.tiles   = tiles.p;
                a.n_tiles = cap_t;
                a.bucket  = bucket.p;
                a.n_tiles_used = n_used.p;
                a.zero_counts  = 1;
                dispatch_launch(a);
                prefill_launch(a);
                const std::vector<float> got_act = act.download();
                const std::vector<float> got_lane = lane.download();
                const std::vector<float> got_out = out.download();
                q4t::check_N(what + ": ffn_moe_swiglu", got_act.data(), d_swiglu.data.data(),
                             (size_t) ((int64_t) T * k0 * n_ff), 1e-6);
                q4t::check_N(what + ": ffn_moe_down", got_lane.data(), d_down.data.data(),
                             (size_t) ((int64_t) T * k0 * n_embd), 1e-6);
                q4t::check_N(what + ": ffn_out N(1e-6)", got_out.data(), d_out.data.data(),
                             (size_t) ((int64_t) T * n_embd), 1e-6);
                // the routed sum alone: the same launch with a zero shared expert
                {
                    std::vector<float> zero((size_t) ((int64_t) T * n_embd), 0.0f);
                    dbuf<float> zsh(zero);
                    q4a_moe            b = a;
                    b.sh = zsh.p;
                    down_launch(b);  // decode: it combines in the same slot order
                    const std::vector<float> moe = out.download();
                    q4t::check_N(what + ": ffn_moe_out", moe.data(), d_moe.data.data(),
                                 (size_t) ((int64_t) T * n_embd), 1e-6);
                }
            }
            // the whole layer on the device (ffn_device: G3's GEMV, G5's swiglu, the router, the routed experts), from
            // the layer's input: one prefill step of T inputs, then T decode steps of one input; against each other
            // and the twin chain bit for bit, and in the classes of 4.7 against the reference's dumps
            if (L.shexp_gate_inp.data == nullptr || L.gate_sh.data == nullptr) {
                q4t::note("  (%s: no gated shared expert, the device layer is skipped)\n", what.c_str());
                continue;
            }
            std::vector<std::unique_ptr<dev_matrix>> keep;
            ffn_weights w;
            w.n_embd = n_embd; w.n_ff = n_ff; w.n_sh = n_sh; w.ne = ne; w.k0 = k0; w.k_il = l.k_il;
            w.n_groups = (int32_t) hp.n_expert_groups; w.n_group_used = (int32_t) hp.n_group_used;
            auto up_w = [&](const q4_wdesc & h, int32_t n_expert) {
                return upload_weight(keep, h.data, h.type, h.n_in, h.n_out, n_expert);
            };
            w.gate_inp    = up_w(L.gate_inp, 1);
            w.sh_gate_inp = up_w(L.shexp_gate_inp, 1);
            w.gate_sh     = up_w(L.gate_sh, 1);
            w.up_sh       = up_w(L.up_sh, 1);
            w.down_sh     = up_w(L.down_sh, 1);
            if (l.merged) {
                w.gate_up = up_w(L.gate_up_exps, ne);
            } else {
                w.gate = up_w(L.gate_exps, ne);
                w.up   = up_w(L.up_exps, ne);
            }
            w.down = up_w(L.down_exps, ne);
            ffn_device pre_d;
            pre_d.alloc(w, T);
            pre_d.cur.upload(l.cur);
            pre_d.step(w, 0, T, true);
            dev_wait();
            const std::vector<float>   pre  = pre_d.out.download();
            const std::vector<int32_t> dsel = pre_d.sel.download();
            if (full) {
                ffn_device dec_d;
                dec_d.alloc(w, T);
                dec_d.cur.upload(l.cur);
                for (int32_t t = 0; t < T; ++t) {
                    dec_d.step(w, t, 1, false);
                }
                dev_wait();
                q4t::check_bits(what + ": device layer, a prefill step of " + std::to_string(T) + " = " +
                                    std::to_string(T) + " decode steps of one",
                                pre, dec_d.out.download());
            }
            // the twin chain: the logits and the gate logit by q4c_gemv_row, the router, the shared expert, the experts
            std::vector<float> tl((size_t) ((int64_t) T * ne)), tsgl((size_t) T);
            const q4c_wmat     gi = q4c_moe_wmat(L.gate_inp), sgi = q4c_moe_wmat(L.shexp_gate_inp);
            for (int32_t t = 0; t < T; ++t) {
                const float * x = l.cur.data() + (int64_t) t * n_embd;
                for (int32_t i = 0; i < ne; ++i) {
                    tl[(size_t) ((int64_t) t * ne + i)] = q4c_gemv_row(gi.type, q4c_moe_row(gi, 0, i), x, n_embd);
                }
                tsgl[(size_t) t] = q4c_gemv_row(sgi.type, q4c_moe_row(sgi, 0, 0), x, n_embd);
            }
            q4c_router_in tin = in;
            tin.logits   = tl.data();
            tin.sg_logit = tsgl.data();
            std::vector<int32_t> tsel;
            std::vector<float>   twts, tsg;
            q4c_moe_router(tin, 256, tsel, twts, tsg, nullptr);
            std::vector<float> tsh((size_t) ((int64_t) T * n_embd), 0.0f);
            q4c_moe_shared(q4c_moe_wmat(L.gate_sh), q4c_moe_wmat(L.up_sh), q4c_moe_wmat(L.down_sh), l.cur.data(), T,
                           n_embd, n_embd, n_sh, tsg.data(), tsh.data(), n_embd);
            std::vector<float> tact((size_t) ((int64_t) T * k0 * n_ff), 0.0f);
            std::vector<float> tlane((size_t) ((int64_t) T * k0 * n_embd), 0.0f);
            std::vector<float> tout((size_t) ((int64_t) T * n_embd), 0.0f);
            q4c_moe_ffn(q4c_moe_wmat(L.gate_up_exps), q4c_moe_wmat(L.gate_exps), q4c_moe_wmat(L.up_exps),
                        q4c_moe_wmat(L.down_exps), l.cur.data(), T, n_embd, n_embd, n_ff, tsel.data(), k0, k0,
                        l.k_il, twts.data(), k0, tsh.data(), n_embd, tout.data(), n_embd, tact.data(), n_ff,
                        tlane.data(), n_embd, false);
            q4t::check_ints(what + ": device layer selections = the twin chain", dsel.data(), tsel.data(), dsel.size());
            q4t::check_bits(what + ": device layer out = the twin chain", pre, tout);
            // against the reference: selections S; a flagged step continues with the reference's selection and
            // weights (the forced-selection mode of plan section 5), then ffn_out N(1e-6)
            std::vector<int32_t> want_sel((size_t) ((int64_t) T * k0));
            for (size_t i = 0; i < want_sel.size(); ++i) {
                want_sel[i] = (int32_t) d_topk.data[i];
            }
            check_sel_S(what + ": device layer selections S", dsel, want_sel, d_probs.data, T, ne, k0);
            bool forced = false;
            for (int32_t t = 0; t < T; ++t) {
                forced = forced || !same_set(std::vector<int32_t>(dsel.begin() + (int64_t) t * k0,
                                                                  dsel.begin() + (int64_t) (t + 1) * k0),
                                             std::vector<int32_t>(want_sel.begin() + (int64_t) t * k0,
                                                                  want_sel.begin() + (int64_t) (t + 1) * k0));
            }
            std::vector<float> got = pre;
            if (forced) {
                q4t::note("  (%s: a flagged selection, ffn_out with the reference's selection)\n", what.c_str());
                pre_d.sel.upload(want_sel);
                pre_d.wts.upload(d_wts.data);
                pre_d.routed(w, 0, T, false);
                dev_wait();
                got = pre_d.out.download();
            }
            q4t::check_N(what + ": device layer ffn_out N(1e-6)", got.data(), d_out.data.data(),
                         (size_t) ((int64_t) T * n_embd), 1e-6);
        }
    }
}

Q4T_CASE(moe_real) {
    std::vector<int32_t> tokens;
    for (int i = 0; i < 12; ++i) {
        tokens.push_back((int32_t) (17 + i * 13));
    }
    // the four loadable models in F32, and the quantised copies (7.3): their expert tensors mix types (Q3_K_M: Q3_K
    // gate/up with Q4_K down; Q4_K_M: Q6_K down in some layers; the -mix file: a Q5_K layer)
    for (const char * v : { "full", "sparse", "wide", "conv", "conv-Q4_K_M-mix", "wide-Q8_0", "wide-Q4_0", "wide-Q4_1",
                            "wide-Q5_0", "wide-Q5_1", "wide-Q2_K", "wide-Q3_K_M", "wide-Q4_K_M", "wide-Q5_K_M",
                            "wide-Q6_K", "wide-IQ4_NL", "wide-IQ4_XS", "wide-MXFP4_MOE", "wide-BF16", "wide-F16" }) {
        real_model_case(v, tokens, std::strchr(v, '-') == nullptr);  // the quantised copies: the device layer
    }
}

#endif  // Q4T_HAVE_REF && Q4T_FFN_DEVICE

// ----------------------------------------------------------------------------------------------------------------
// the real model's sizes

Q4T_CASE(moe_a35_shapes) {
    // the router at the real model's size: 256 experts, 8 used, and the 2048-value logits of a wide file
    router_case("a35 router ne 2048 k8", 2, 2048, 8, 8, 0, 0, 40, 0x7001);
    router_case("a35 router ne 256 k8", 2, 256, 8, 8, 0, 0, 20, 0x7002);
    router_case("a35 router ne 256 k8 groups 2x1", 2, 256, 8, 8, 2, 1, 20, 0x7003);
    for (uint32_t ty : { q4::T_F16, q4::T_Q4_K }) {
        q4t::rng      r(0x7100 + ty);
        const int32_t bs = block_of(ty);
        const std::string what = std::string("a35 ") + q4::type_name(ty);
        // (a) the kernel at the real dot lengths (n_embd 2048, n_ff 512), one slot: bit for bit with the twin
        {
            layer l;
            l.T = 1; l.n_embd = round_to_block(2048, bs); l.n_ff = round_to_block(512, bs); l.ne = 16; l.k0 = 8;
            l.k_il = 1; l.type = ty; l.merged = true;
            make_logits(r, l, 0);
            l.gu_b   = make_experts(r, ty, l.n_embd, 2 * l.n_ff, l.ne);
            l.down_b = make_experts(r, ty, l.n_ff, l.n_embd, l.ne);
            allocate(l);
            fill_random(r, l.cur, -1.0f, 1.0f);
            fill_random(r, l.sh, 0.0f, 1.0f);
            q4c_router_in in;
            in.logits = l.logits.data(); in.ld = l.ne; in.sg_logit = l.sg_logit.data(); in.T = l.T; in.ne = l.ne;
            in.k0 = l.k0; in.k_il = l.k_il; in.n_groups = 0; in.n_group_used = 0;
            std::vector<float> sg;
            q4c_moe_router(in, 256, l.sel, l.wts, sg, nullptr);
            device_layer d;
            d.build(l, {});
            d.routing(l);
            q4a_moe a = d.moe(l);
            up_launch(a);
            down_launch(a);
            const std::vector<float> got_out = d.out.download();
            std::vector<float> ref_act, ref_lane, ref_out;
            twin_ffn(l, {}, l.gu_b, l.gate_b, l.up_b, l.down_b, ref_act, ref_lane, ref_out);
            q4t::check_bits(what + ": out = the twin at n_embd 2048, n_ff 512", got_out, ref_out);
        }
        // (b) the bar at the real combine (8 slots): the twin (the kernel's bits) against a double evaluation
        {
            layer l;
            l.T = 1; l.n_embd = round_to_block(2048, bs); l.n_ff = round_to_block(512, bs); l.ne = 16; l.k0 = 8;
            l.k_il = 8; l.type = ty; l.merged = true;
            make_logits(r, l, 0);
            l.gu_b   = make_experts(r, ty, l.n_embd, 2 * l.n_ff, l.ne);
            l.down_b = make_experts(r, ty, l.n_ff, l.n_embd, l.ne);
            allocate(l);
            fill_random(r, l.cur, -1.0f, 1.0f);
            fill_random(r, l.sh, 0.0f, 1.0f);
            q4c_router_in in;
            in.logits = l.logits.data(); in.ld = l.ne; in.sg_logit = l.sg_logit.data(); in.T = l.T; in.ne = l.ne;
            in.k0 = l.k0; in.k_il = l.k_il; in.n_groups = 0; in.n_group_used = 0;
            std::vector<float> sg;
            q4c_moe_router(in, 256, l.sel, l.wts, sg, nullptr);
            std::vector<float> ref_act, ref_lane, ref_out;
            twin_ffn(l, {}, l.gu_b, l.gate_b, l.up_b, l.down_b, ref_act, ref_lane, ref_out);
            // the kernels themselves at this shape and k_il 8, against the same double evaluation
            device_layer d;
            d.build(l, {});
            d.routing(l);
            q4a_moe a = d.moe(l);
            up_launch(a);
            down_launch(a);
            const std::vector<float> got_out = d.out.download();

            std::vector<double> dbl((size_t) ((int64_t) l.T * l.n_embd), 0.0);
            std::vector<float>  dblf((size_t) ((int64_t) l.T * l.n_embd), 0.0f);
            std::vector<float>  row((size_t) l.n_ff);
            const uint64_t      rd = q4::row_bytes(l.type, l.n_ff);
            for (int32_t t = 0; t < l.T; ++t) {
                for (int32_t i = 0; i < l.n_embd; ++i) {
                    double y = 0.0;
                    for (int32_t j = 0; j < l.k_il; ++j) {
                        const int32_t slot = t * l.k0 + j;
                        const uint8_t * dr = l.down_b.data() +
                                             (uint64_t) l.sel[(int64_t) t * l.k0 + j] * rd *
                                                 (uint64_t) l.n_embd +
                                             (uint64_t) i * rd;
                        q4::dequantize_row(l.type, dr, row.data(), l.n_ff);
                        double d = 0.0;
                        for (int32_t k = 0; k < l.n_ff; ++k) {
                            d += (double) row[(size_t) k] * (double) ref_act[(size_t) slot * l.n_ff + k];
                        }
                        y += (double) l.wts[(int64_t) t * l.k0 + j] * d;
                    }
                    dbl[(size_t) (t * l.n_embd + i)] = y + (double) l.sh[(int64_t) t * l.n_embd + i];
                }
            }
            for (size_t i = 0; i < dbl.size(); ++i) {
                dblf[i] = (float) dbl[i];
            }
            q4t::check_N(what + ": out at k 8 against a double evaluation", ref_out.data(), dblf.data(), dblf.size(),
                         1e-6);
            q4t::check_N(what + ": the kernels' out at k 8 against a double evaluation", got_out.data(), dblf.data(),
                         dblf.size(), 1e-6);
            q4t::check_bits(what + ": out at k 8 = the twin", got_out, ref_out);
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
#if defined(Q4T_FFN_DEVICE)

// the time of one MoE layer at the real model's shapes (n_embd 2048, 256 experts, top 8, n_ff 512, a shared expert of
// 512), eager launches, only with Q4T_BENCH=1 (on hardware). The router and the shared gate are F32 (as the real
// files); two weight mixes: Q4_K_M-like and the real UD-IQ1_S file's. One random expert repeated 256 times (the time
// does not depend on the values; every expert has its own bytes).

Q4T_CASE(moe_bench) {
    const char * b = std::getenv("Q4T_BENCH");
    if (!b || std::atoi(b) == 0) {
        q4t::note("  (skipped: Q4T_BENCH=1 runs it)\n");
        return;
    }
    const int32_t n_embd = 2048, ne = 256, k0 = 8, n_ff = 512, n_sh = 512;
    struct mix {
        const char * name;
        uint32_t     gu, down, sh;
    };
    for (const mix & m : { mix{ "Q4_K/Q6_K", q4::T_Q4_K, q4::T_Q6_K, q4::T_Q4_K },
                           mix{ "IQ1_S/IQ2_XXS", q4::T_IQ1_S, q4::T_IQ2_XXS, q4::T_Q5_K } }) {
        q4t::rng                                 r(0xbe00 + m.gu);
        std::vector<std::unique_ptr<dev_matrix>> keep;
        ffn_weights                              w;
        w.n_embd = n_embd; w.n_ff = n_ff; w.n_sh = n_sh; w.ne = ne; w.k0 = k0; w.k_il = k0;
        const std::vector<uint8_t> gi  = make_weight(r, q4::T_F32, n_embd, ne);
        const std::vector<uint8_t> sgi = make_weight(r, q4::T_F32, n_embd, 1);
        const std::vector<uint8_t> gsh = make_weight(r, m.sh, n_embd, n_sh);
        const std::vector<uint8_t> ush = make_weight(r, m.sh, n_embd, n_sh);
        const std::vector<uint8_t> dsh = make_weight(r, m.sh, n_sh, n_embd);
        const std::vector<uint8_t> gu  = repeat_experts(make_weight(r, m.gu, n_embd, 2 * n_ff), ne);
        const std::vector<uint8_t> dn  = repeat_experts(make_weight(r, m.down, n_ff, n_embd), ne);
        w.gate_inp    = upload_weight(keep, gi.data(), q4::T_F32, n_embd, ne, 1);
        w.sh_gate_inp = upload_weight(keep, sgi.data(), q4::T_F32, n_embd, 1, 1);
        w.gate_sh     = upload_weight(keep, gsh.data(), m.sh, n_embd, n_sh, 1);
        w.up_sh       = upload_weight(keep, ush.data(), m.sh, n_embd, n_sh, 1);
        w.down_sh     = upload_weight(keep, dsh.data(), m.sh, n_sh, n_embd, 1);
        w.gate_up     = upload_weight(keep, gu.data(), m.gu, n_embd, 2 * n_ff, ne);
        w.down        = upload_weight(keep, dn.data(), m.down, n_ff, n_embd, ne);
        const double expert_bytes = (double) (gu.size() + dn.size()) / ne;
        ffn_device   d;
        d.alloc(w, 8);
        std::vector<float> x((size_t) (8 * n_embd));
        fill_random(r, x, -1.0f, 1.0f);
        d.cur.upload(x);
        for (int32_t T : { 1, 8 }) {
            d.step(w, 0, T, false);
            dev_wait();
            const std::vector<int32_t> s = d.sel.download();
            std::vector<int32_t>       distinct(s.begin(), s.begin() + (int64_t) T * k0);
            std::sort(distinct.begin(), distinct.end());
            distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
            auto time = [&](const char * what, double bytes, const std::function<void()> & f) {
                f();
                dev_wait();
                const int  reps = 200;
                const auto t0   = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) {
                    f();
                }
                dev_wait();
                const double ms = q4t::seconds_since(t0) * 1e3 / reps;
                std::printf("  bench %-13s T %d %-34s %8.4f ms", m.name, T, what, ms);
                if (bytes > 0) {
                    std::printf("  %6.1f GB/s", bytes / (ms * 1e-3) / 1e9);
                }
                std::printf("\n");
            };
            const double routed = expert_bytes * (double) distinct.size();
            const double shared = (double) (gsh.size() + ush.size() + dsh.size());
            const double router = (double) (gi.size() + sgi.size());
            time("layer, decode path", routed + shared + router, [&] { d.step(w, 0, T, false); });
            time("router (2 GEMV + router)", router, [&] { d.router(w, 0, T); });
            time("shared expert (3 GEMV + swiglu)", shared, [&] { d.shared(w, 0, T); });
            time("  router logits GEMV", (double) gi.size(),
                 [&] { gemv_queue(w.gate_inp, d.cur.p, n_embd, d.logits.p, ne, T); });
            time("  router kernel", 0.0, [&] {
                q4a_router rr;
                rr.logits = d.logits.p; rr.ld = ne; rr.sg_logit = d.sg_logit.p; rr.T = T; rr.ne = ne; rr.k0 = k0;
                rr.sel = d.sel.p; rr.wts = d.wts.p; rr.sg = d.sg.p; rr.k_il = k0;
                Q4T_Q(router, rr);
            });
            time("routed experts (up + down)", routed, [&] { d.routed(w, 0, T, false); });
            time("  routed up", routed * (double) gu.size() / (double) (gu.size() + dn.size()),
                 [&] { Q4T_Q(moe_up, d.moe(w, 0, T)); });
            time("  routed down", routed * (double) dn.size() / (double) (gu.size() + dn.size()),
                 [&] { Q4T_Q(moe_down, d.moe(w, 0, T)); });
            time("layer, prefill path", routed + shared + router, [&] { d.step(w, 0, T, true); });
            std::printf("  bench %-13s T %d: %d distinct experts, %.2f MB of weights per layer\n", m.name, T,
                        (int) distinct.size(), (routed + shared + router) / 1e6);
        }
    }
}
#endif  // Q4T_FFN_DEVICE

// ----------------------------------------------------------------------------------------------------------------
// the argument checks

Q4T_CASE(moe_refusals) {
    q4t::rng r(0x8001);
    layer    l;
    l.T = 4; l.n_embd = 64; l.n_ff = 32; l.ne = 4; l.k0 = 2; l.k_il = 2; l.type = q4::T_F32; l.merged = true;
    make_logits(r, l, 0);
    l.gu_b   = repeat_experts(make_weight(r, q4::T_F32, l.n_embd, 2 * l.n_ff), l.ne);
    l.down_b = repeat_experts(make_weight(r, q4::T_F32, l.n_ff, l.n_embd), l.ne);
    allocate(l);
    device_layer d;
    d.build(l, {});

    auto throws = [](const char * what, auto && fn) {
        bool threw = false;
        try {
            fn();
        } catch (const q4::error &) {
            threw = true;
        } catch (const std::exception &) {
            threw = true;
        }
        Q4T_CHECK(threw, "%s must be refused", what);
    };

    {
        q4a_router a = d.router(l);
        a.k0         = l.ne + 1;
        throws("router k0 > ne", [&] { router_launch(a); });
        q4a_router b = d.router(l);
        b.ld         = l.ne - 1;
        throws("router ld < ne", [&] { router_launch(b); });
        q4a_router c = d.router(l);
        c.ne         = 20000;  // more than the LDS of a launch
        c.ld         = c.ne;   // a full row, so the LDS check is the one that must refuse it
        c.k0         = 2;
        throws("router ne beyond the LDS", [&] { router_launch(c); });
        q4a_router g = d.router(l);
        g.n_groups   = 3;  // 4 is not a multiple of 3
        throws("router n_groups does not divide ne", [&] { router_launch(g); });
        q4a_router g2 = d.router(l);
        g2.n_groups   = 2;
        g2.n_group_used = 3;
        throws("router n_group_used > n_groups", [&] { router_launch(g2); });
        q4a_router g3 = d.router(l);
        g3.n_groups       = 2;  // two groups of two experts
        g3.n_group_used   = 1;  // one kept group holds two experts, fewer than the three below
        g3.k0             = 3;
        throws("router the kept groups hold fewer than k0 experts", [&] { router_launch(g3); });
    }
    {
        q4a_moe a = d.moe(l);
        a.k0      = l.ne + 1;
        throws("moe k0 > n_expert", [&] { up_launch(a); });
        q4a_moe b = d.moe(l);
        b.lda     = l.n_ff - 1;
        throws("moe lda < n_ff", [&] { down_launch(b); });
        q4a_moe c = d.moe(l);  // separate gate (F32) and up (F16): one kernel computes both rows, so one type
        c.gate         = c.gate_up;
        c.gate.n_out   = l.n_ff;
        c.up           = c.gate;
        c.up.type      = q4::T_F16;
        c.up.row_bytes = q4::row_bytes(q4::T_F16, l.n_embd);
        c.gate_up      = q4_wdesc{};
        throws("moe separate gate and up of two types", [&] { up_launch(c); });
        q4a_moe m = d.moe(l);
        m.down.type = 9999;  // 9999 decodes nothing: q4a_moe_weight_ok refuses it (Q4_WTYPES covers every type
                             // q4d_block_of decodes, so the launchers' switch default stays unreachable here)
        throws("moe an unknown weight type", [&] { up_launch(m); });
        q4a_moe t = d.moe(l);
        t.n_tiles = 1;
        throws("dispatch with too few tiles", [&] { dispatch_launch(t); });
        q4a_moe s = d.moe(l);
        s.counts  = nullptr;
        throws("dispatch without counts", [&] { dispatch_launch(s); });
    }
    // the slot kernels' grid y holds T * k_il columns: a larger step is refused (the caller splits it)
    {
        q4a_moe a = d.moe(l);
        a.T       = 40000;
        a.n_tiles = q4a_moe_tile_cap(a.T, a.k_il, a.n_expert);
        throws("dispatch T * k_il above 65535", [&] { dispatch_launch(a); });
        a.T = 70000;
        throws("moe T above 65535", [&] { down_launch(a); });
    }
    // a 3-D weight with no data and no table
    {
        q4a_moe a = d.moe(l);
        a.down.data    = nullptr;
        a.down.experts = nullptr;
        a.down.expert_stride = 0;
        throws("a weight with neither data nor a table", [&] { up_launch(a); });
    }
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "moe");
}
