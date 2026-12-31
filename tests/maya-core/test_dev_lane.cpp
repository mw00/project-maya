// Project Maya - qwen4moe
//
// test_dev_lane.cpp - the GPU backend's CPU lane (maya-core/q4_dev_lane.h; docs/maya-core/GPU_DESIGN.md sections
// 6.2, 5.3 and 5.4; row G12 of section 8). The lane computes the d rows of a routed expert that no GPU holds, and the
// property it must have is that the MoE layer output does not depend on which side computed the expert: its rows are
// the same bits the canonical GPU kernels give. The twin below is that kernel path written out from the design, and
// nothing else: row i of the gate and of the up matrix through q4c_gemv_row (q4::dequantize_row then the canonical
// q4c_dot16), q4x_silu between the two products, then the down row the same way. It decodes row by row and runs on one
// thread, so it shares no buffer, no blocking and no thread with the lane.
//
//   goldens    every type of the real files that has a decoder (the stored blocks of tests/maya-core/quant_goldens.bin:
//              Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, Q4_0, Q4_1, Q5_0,
//              Q5_1, Q2_K, Q3_K, IQ4_NL, MXFP4, NVFP4, F8_E4M3): the merged gate_up form and the separate gate/up
//              form, T = 1 and 2, expert 0 and expert 1 of a 3-D store: B against the twin, and the two forms against
//              each other
//   tiny       the routed experts of the tiny models on disk (the merged and the separate layouts, F32 and BF16), and
//              the quantised copies of q4tiny-wide when they are there (--quantize): every expert, T = 1 and 2
//   threads    one layer through pools of 1, 2, 3, 5, 8 and up to 16 threads and with no pool: all the same bits, and
//              those bits are the twin's
//   strides    x and d rows further apart than a row is wide (the lane buffer's [T][k][E] layout): the padding is
//              never written, the rows are the twin's
//   scale      q4_wdesc::scale (the F8_E4M3 weight scale) is refused on every matrix, and the message names it: the
//              routed-expert kernels apply no per-tensor scale, so the lane must not compute one either
//   refuse     the shapes, scales and types q4_lane_check rejects, the expert id its bound rejects, and the null and
//              negative arguments of the call
//
// q4_canon.h and q4_exact.h are the whole arithmetic of both sides: no C library transcendental, no double. Run from
// the repository root (or set Q4_TINY_DIR / Q4_GOLDENS).

#include "gpu/q4_test_util.h"

#include "q4_canon.h"
#include "q4_dev_lane.h"
#include "q4_exact.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

// The cases that read data from disk (goldens, tiny) and how many found some: main returns CTest's skip code (77) when
// one of them was asked for and none had data, instead of failing over a file nobody generated.
int g_data_cases = 0, g_data_found = 0;

// ----------------------------------------------------------------------------------------------------------------
// the canonical twin of the GPU MoE path for one expert

// d[t * ds + r] = the expert's down row r dotted with act, act_i = silu(gate_i . x) * (up_i . x)
void twin(const q4_lane_layer & l, int32_t expert, const float * x, int64_t xs, int32_t T, float * d, int64_t ds) {
    const bool merged = l.gate_up.data != nullptr;
    auto       base   = [expert](const q4_wdesc & w) {
        return w.expert_stride != 0 ? w.data + (uint64_t) expert * w.expert_stride : w.data;
    };
    const q4_wdesc & G  = merged ? l.gate_up : l.gate;
    const q4_wdesc & U  = merged ? l.gate_up : l.up;
    const uint8_t *  gb = base(G);
    const uint8_t *  ub = base(U);
    const uint8_t *  db = base(l.down);
    const uint64_t   gr = q4::row_bytes(G.type, G.n_in);
    const uint64_t   ur = q4::row_bytes(U.type, U.n_in);
    const uint64_t   dr = q4::row_bytes(l.down.type, l.down.n_in);
    const int64_t    nff = l.n_ff;
    const int64_t    n   = l.down.n_out;

    std::vector<float> act((size_t) nff);
    for (int32_t t = 0; t < T; ++t) {
        const float * xt = x + (int64_t) t * xs;
        for (int64_t i = 0; i < nff; ++i) {
            const float g = q4c_gemv_row(G.type, gb + (uint64_t) i * gr, xt, G.n_in);
            const float u = q4c_gemv_row(U.type, ub + (uint64_t) (merged ? i + nff : i) * ur, xt, U.n_in);
            act[(size_t) i] = q4x_silu(g) * u;
        }
        for (int64_t r = 0; r < n; ++r) {
            d[(int64_t) t * ds + r] = q4c_gemv_row(l.down.type, db + (uint64_t) r * dr, act.data(), l.down.n_in);
        }
    }
}

// the lane and the twin over T inputs; the padding of d past n_embd must stay at the sentinel
bool check_same(const std::string & what, const q4_lane_layer & l, int32_t expert, const float * x, int64_t xs,
                int32_t T, int64_t ds, q4::thread_pool * pool = nullptr) {
    const float        sentinel = -731.0f;
    const int64_t      n        = l.down.n_out;
    std::vector<float> got((size_t) T * (size_t) ds, sentinel), want((size_t) T * (size_t) ds, sentinel);
    q4_lane_expert_rows(l, expert, x, xs, T, got.data(), ds, pool);
    twin(l, expert, x, xs, T, want.data(), ds);
    bool ok = q4t::check_bits(what, got, want);
    int  pad = 0;
    for (int32_t t = 0; t < T; ++t) {
        for (int64_t r = n; r < ds; ++r) {
            pad += q4x_u32(got[(int64_t) t * ds + r]) != q4x_u32(sentinel) ? 1 : 0;
        }
    }
    ok = q4t::record(what + ", padding untouched", "B", (double) pad, 0.0, pad == 0) && ok;
    return ok;
}

// ----------------------------------------------------------------------------------------------------------------
// stored weights

// One matrix as the file stores it: n_out rows of n_in values of `type`, `ne` experts one after the other (a 3-D
// expert tensor, expert e at e * n_out * row_bytes), or a 2-D one (`strided = false`).
struct store {
    std::vector<uint8_t> b;
    uint32_t             type   = 0;
    int32_t              n_in   = 0, n_out = 0, ne = 1;
    uint64_t             rb     = 0, stride = 0;
    float                scale  = 1.0f;
    bool                 strided = true;

    store() = default;
    store(uint32_t t, int32_t nin, int32_t nout, int32_t experts = 1) :
        type(t), n_in(nin), n_out(nout), ne(experts) {
        rb     = q4::row_bytes(t, nin);
        stride = rb * (uint64_t) nout;
        b.assign((size_t) (stride * (uint64_t) experts), 0);
    }

    uint8_t *       row(int32_t e, int32_t r) { return b.data() + (uint64_t) e * stride + (uint64_t) r * rb; }
    const uint8_t * row(int32_t e, int32_t r) const { return b.data() + (uint64_t) e * stride + (uint64_t) r * rb; }

    q4_wdesc desc() const {
        q4_wdesc w;
        w.data          = b.data();
        w.row_bytes     = rb;
        w.expert_stride = strided && ne > 1 ? stride : 0;
        w.type          = type;
        w.n_in          = n_in;
        w.n_out         = n_out;
        w.scale         = scale;
        return w;
    }
};

// the rows quantised from normal deviates
void fill_random(store & s, q4t::rng & r) {
    std::vector<float> v((size_t) s.n_in);
    for (int32_t e = 0; e < s.ne; ++e) {
        for (int32_t i = 0; i < s.n_out; ++i) {
            for (auto & f : v) {
                f = r.normal();
            }
            q4::quantize_row(s.type, v.data(), s.row(e, i), s.n_in);
        }
    }
}

// two experts of one layer, the merged gate_up form and the separate gate/up form, from one kind of weights
struct layer_pair {
    store gate_up, gate, up, down;

    layer_pair(uint32_t type, int32_t n_embd, int32_t n_ff, int32_t ne = 2) :
        gate_up(type, n_embd, 2 * n_ff, ne), gate(type, n_embd, n_ff, ne), up(type, n_embd, n_ff, ne),
        down(type, n_ff, n_embd, ne) {
        for (int32_t e = 0; e < ne; ++e) {
            for (int32_t i = 0; i < n_ff; ++i) {
                std::memcpy(gate_up.row(e, i), gate.row(e, i), (size_t) gate.rb);
                std::memcpy(gate_up.row(e, n_ff + i), up.row(e, i), (size_t) up.rb);
            }
        }
    }

    q4_lane_layer merged() const {
        q4_lane_layer l;
        l.gate_up = gate_up.desc();
        l.down    = down.desc();
        l.n_ff    = gate.n_out;
        return l;
    }
    q4_lane_layer separate() const {
        q4_lane_layer l;
        l.gate = gate.desc();
        l.up   = up.desc();
        l.down = down.desc();
        l.n_ff = gate.n_out;
        return l;
    }
};

// ----------------------------------------------------------------------------------------------------------------
// quant_goldens.bin: the stored blocks of every type of the real files (tools/qwen4/make_quant_goldens.cpp, its
// header lines 16-25)

uint32_t rd32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

uint64_t rd64(const uint8_t * p) {
    return (uint64_t) rd32(p) | ((uint64_t) rd32(p + 4) << 32);
}

struct golden {
    uint32_t             type = 0, n = 0;
    std::vector<uint8_t> in;  // the row bytes of n values
    int64_t              blocks() const { return (int64_t) n / q4::get_type_info(type)->block; }
};

// the kind 1 records with a decoder: their stored blocks, or for the enumerated ones (every code 0 .. n-1 of a 1- or
// 2-byte type: F16, BF16, F8_E4M3) the bytes those codes make
std::vector<golden> load_goldens(const std::string & path, int * skipped) {
    std::vector<golden> gs;
    std::ifstream       f(path, std::ios::binary);
    if (!f.good()) {
        return gs;
    }
    const std::vector<uint8_t> file((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (file.size() < 16 || std::memcmp(file.data(), "Q4QG", 4) != 0 || rd32(file.data() + 4) != 1) {
        return gs;
    }
    const uint32_t count = rd32(file.data() + 8);
    size_t         pos   = 16;
    for (uint32_t i = 0; i < count && pos + 32 <= file.size(); ++i) {
        const uint8_t * h     = file.data() + pos;
        const uint32_t  kind  = rd32(h), type = rd32(h + 4), flags = rd32(h + 8), n = rd32(h + 12);
        const uint32_t  nfull = rd32(h + 16), chunk = rd32(h + 20);
        const uint64_t  bytes = rd64(h + 24);
        const uint8_t * pl    = h + 32;
        pos += 32 + (size_t) bytes;
        if (kind != 1 || !q4::quant_can_dequantize(type) || q4::get_type_info(type) == nullptr) {
            ++*skipped;  // a quantize or a conversion record, or a type without a decoder
            continue;
        }
        const int64_t  n_hash   = ((int64_t) n + (int64_t) chunk - 1) / (int64_t) chunk;
        const uint64_t in_bytes = (flags & 1) != 0 ? 0 : q4::row_bytes(type, n);
        if (chunk == 0 || bytes != in_bytes + 8 * (uint64_t) n_hash + 4 * (uint64_t) nfull) {
            ++*skipped;
            continue;
        }
        golden g;
        g.type = type;
        g.n    = n;
        if ((flags & 1) != 0) {  // the codes 0 .. n-1 of the type, little endian, as the record's user builds them
            const int64_t es = q4::get_type_info(type)->bytes;
            g.in.resize((size_t) n * (size_t) es);
            for (uint32_t c = 0; c < n; ++c) {
                for (int64_t k = 0; k < es; ++k) {
                    g.in[(size_t) c * (size_t) es + (size_t) k] = (uint8_t) ((uint64_t) c >> (8 * k));
                }
            }
        } else {
            g.in.assign(pl, pl + in_bytes);
        }
        gs.push_back(std::move(g));
    }
    return gs;
}

// row r of a matrix of `rb`-byte rows, out of the record's blocks: block aligned, and moving with r so that the rows
// of a matrix are not all the same blocks
const uint8_t * golden_row(const golden & g, uint64_t rb, int64_t r) {
    const int64_t bb    = q4::get_type_info(g.type)->bytes;
    const int64_t k     = (int64_t) (rb / (uint64_t) bb);
    const int64_t n     = g.blocks();
    const int64_t start = (r * k) % (n - k + 1);
    return g.in.data() + start * bb;
}

// ----------------------------------------------------------------------------------------------------------------
// cases

const char * tname(uint32_t t) {
    return q4::type_name(t);
}

// every decoder type of the real files, merged and separate, two experts, T = 1 and 2
Q4T_CASE(goldens) {
    ++g_data_cases;
    const char *      env  = std::getenv("Q4_GOLDENS");
    const std::string path = env && *env ? env : "tests/maya-core/quant_goldens.bin";
    if (!std::ifstream(path).good()) {
        q4t::note("  (skipped: no %s; make it with tools/qwen4/make_quant_goldens.cpp)\n", path.c_str());
        return;
    }
    int               skipped = 0;
    const std::vector<golden> gs = load_goldens(path, &skipped);
    Q4T_CHECK(gs.size() >= 20, "%s: %zu stored types with a decoder (make it with tools/qwen4/make_quant_goldens.cpp)",
              path.c_str(), gs.size());
    ++g_data_found;
    q4t::note("  %zu stored types with a decoder, %d records skipped (enumerated or without one)\n", gs.size(), skipped);

    q4t::rng           r(0x51d3a7ull);
    std::vector<float> x((size_t) 3 * 512);
    for (auto & v : x) {
        v = r.normal() * 0.5f;
    }
    std::vector<float> out_merged, out_separate;
    int                types = 0;
    for (const golden & g : gs) {
        const int64_t block = q4::get_type_info(g.type)->block;
        // rows of about 64 values, and at least one whole block: 32-value types get 64, 256-value types 256
        const int64_t per    = std::max<int64_t>(1, 64 / block);
        const int64_t nb     = g.blocks();
        const int32_t n_embd = (int32_t) (per * block);
        const int32_t n_ff   = n_embd;
        if (nb < 2 * per) {
            continue;  // a record too short for two rows of the type
        }
        layer_pair L(g.type, n_embd, n_ff, 2);
        for (int32_t e = 0; e < 2; ++e) {
            for (int32_t i = 0; i < n_ff; ++i) {
                std::memcpy(L.gate.row(e, i), golden_row(g, L.gate.rb, i + 5 * e), (size_t) L.gate.rb);
                std::memcpy(L.up.row(e, i), golden_row(g, L.up.rb, i + 7 + 5 * e), (size_t) L.up.rb);
                std::memcpy(L.gate_up.row(e, i), L.gate.row(e, i), (size_t) L.gate.rb);
                std::memcpy(L.gate_up.row(e, n_ff + i), L.up.row(e, i), (size_t) L.up.rb);
            }
            for (int32_t i = 0; i < n_embd; ++i) {
                std::memcpy(L.down.row(e, i), golden_row(g, L.down.rb, i + 3 + 5 * e), (size_t) L.down.rb);
            }
        }
        const q4_lane_layer lm = L.merged(), ls = L.separate();
        const std::string   t  = tname(g.type);
        check_same("goldens " + t + " merged, T = 1", lm, 0, x.data(), n_embd, 1, n_embd);
        check_same("goldens " + t + " separate, T = 2", ls, 1, x.data(), n_embd, 2, n_embd);
        // the two layouts carry the same weights: the same bits
        out_merged.resize((size_t) 2 * (size_t) n_embd);
        out_separate.resize((size_t) 2 * (size_t) n_embd);
        q4_lane_expert_rows(lm, 1, x.data(), n_embd, 2, out_merged.data(), n_embd);
        q4_lane_expert_rows(ls, 1, x.data(), n_embd, 2, out_separate.data(), n_embd);
        q4t::check_bits("goldens " + t + " merged = separate", out_merged, out_separate);
        ++types;
    }
    Q4T_CHECK(types >= 20, "only %d types were run", types);
}

// the routed experts of the tiny models on disk, every expert; false when the file is not there (a note, not a failure)
bool tiny_model(const std::string & variant, int max_experts) {
    std::unique_ptr<q4::model> m;
    try {
        m = q4t::load_tiny(variant);  // nullptr, with a note, when the model was never generated
    } catch (const std::exception & ex) {
        Q4T_CHECK(false, "%s: %s", variant.c_str(), ex.what());
        return false;
    }
    if (!m) {
        return false;
    }
    const q4::hparams & hp = m->hp();
    q4t::rng           r(0x9e3779b9ull + (uint64_t) variant.size());
    std::vector<float> x((size_t) 2 * hp.n_embd);
    for (auto & v : x) {
        v = r.normal() * 0.5f;
    }
    int layers = 0, experts = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        const q4::layer_tensors & L = m->w().layers[il];
        if (!L.ffn_down_exps || hp.n_ff_exp[il] == 0) {
            continue;  // a dense layer
        }
        // the plan's host descriptors (q4_dev_weights.cpp: a 3-D expert tensor, expert e at e * n_out * row_bytes)
        auto view = [](const q4::gguf_tensor * t) {
            q4_wdesc w;
            w.data          = t->data;
            w.row_bytes     = q4::row_bytes(t->type, t->ne[0]);
            w.expert_stride = q4::row_bytes(t->type, t->ne[0]) * (uint64_t) t->ne[1];
            w.type          = t->type;
            w.n_in          = (int32_t) t->ne[0];
            w.n_out         = (int32_t) t->ne[1];
            return w;
        };
        q4_lane_layer l;
        l.n_ff = (int32_t) hp.n_ff_exp[il];
        if (L.ffn_gate_up_exps) {
            l.gate_up = view(L.ffn_gate_up_exps);
        } else {
            if (!L.ffn_gate_exps || !L.ffn_up_exps) {
                Q4T_CHECK(false, "%s layer %u: no gate/up expert tensor", variant.c_str(), il);
                continue;
            }
            l.gate = view(L.ffn_gate_exps);
            l.up   = view(L.ffn_up_exps);
        }
        l.down = view(L.ffn_down_exps);
        // the plan's descriptors must be what this lane takes: check once per layer, then run the experts
        const std::string why = q4_lane_check(l, (int32_t) hp.n_expert);
        Q4T_CHECK(why.empty(), "%s layer %u: %s", variant.c_str(), il, why.c_str());
        const int n_e = std::min<int32_t>((int32_t) hp.n_expert, max_experts > 0 ? max_experts : 1 << 30);
        for (int32_t e = 0; e < n_e; ++e) {
            const std::string what = variant + " layer " + std::to_string(il) + " expert " + std::to_string(e);
            check_same(what + ", T = 1", l, e, x.data(), hp.n_embd, 1, hp.n_embd);
            check_same(what + ", T = 2", l, e, x.data(), hp.n_embd, 2, hp.n_embd);
            ++experts;
        }
        ++layers;
    }
    Q4T_CHECK(layers > 0, "%s: no MoE layer", variant.c_str());
    q4t::note("  %s: %d layers, %d experts\n", variant.c_str(), layers, experts);
    return true;
}

Q4T_CASE(tiny) {
    ++g_data_cases;
    static const char * const k_variants[] = { "full", "split", "sparse", "wide", "conv", "fp8" };
    for (const char * v : k_variants) {
        if (tiny_model(v, 0)) {  // every expert of every layer
            ++g_data_found;
        }
    }
    // the quantised copies of q4tiny-wide and of q4tiny-conv (tools/qwen4/make_tiny_gguf.py --quantize): the real
    // files' block types on a real model's tensors, the mixed recipe closest to a UD-Q4_K_M download among them.
    // Absent: not a failure (the goldens cover every type), but said.
    static const char * const k_quants[] = { "wide-Q8_0",   "wide-Q4_0",   "wide-Q4_1",   "wide-Q5_0",
                                             "wide-Q5_1",   "wide-Q2_K",   "wide-Q3_K_M", "wide-Q4_K_M",
                                             "wide-Q5_K_M", "wide-Q6_K",   "wide-IQ4_NL", "wide-IQ4_XS",
                                             "wide-MXFP4_MOE", "wide-F16", "wide-BF16",   "conv-Q8_0",
                                             "conv-Q4_K_M", "conv-Q6_K",  "conv-IQ4_XS", "conv-Q4_K_M-mix" };
    int                       present = 0;
    for (const char * q : k_quants) {
        const std::string path = q4t::tiny_dir() + "/q4tiny-" + q + ".gguf";
        if (!std::ifstream(path).good()) {
            continue;
        }
        tiny_model(q, 2);
        ++present;
    }
    q4t::note("  %d of %zu quantised copies on disk\n", present, sizeof k_quants / sizeof k_quants[0]);
}

// one layer, every thread count: the same bits, and the twin's
Q4T_CASE(threads) {
    q4t::rng          r(77);
    layer_pair        L(q4::T_Q8_0, 96, 64, 2);   // 32-value blocks: 96 and 64 are whole blocks
    layer_pair        L2(q4::T_Q5_1, 128, 96, 2);
    std::vector<float> x((size_t) 7 * 96), x2((size_t) 7 * 128);
    for (auto & v : x) {
        v = r.normal() * 0.5f;
    }
    for (auto & v : x2) {
        v = r.normal() * 0.5f;
    }
    struct plan {
        const layer_pair * L;
        const float *      x;
        int32_t            n_embd, T;
    } const plans[] = { { &L, x.data(), 96, 7 }, { &L2, x2.data(), 128, 7 } };

    std::vector<int> sizes = { 1, 2, 3, 5, 8 };
    const int        hw    = (int) std::thread::hardware_concurrency();
    if (hw > 8) {
        sizes.push_back(std::min(hw, 16));
    }
    for (const plan & p : plans) {
        const q4_lane_layer lm = p.L->merged(), ls = p.L->separate();
        const std::string   t  = tname(p.L->gate.type);
        for (const q4_lane_layer * l : { &lm, &ls }) {
            const std::string form = l == &lm ? "merged" : "separate";
            std::vector<float> one((size_t) p.T * (size_t) p.n_embd);
            q4_lane_expert_rows(*l, 0, p.x, p.n_embd, p.T, one.data(), p.n_embd, nullptr);
            std::vector<float> want((size_t) p.T * (size_t) p.n_embd);
            twin(*l, 0, p.x, p.n_embd, p.T, want.data(), p.n_embd);
            q4t::check_bits(t + " " + form + " expert 0 no pool = the twin", one, want);
            // expert 1 with no pool is the reference for every thread count
            std::vector<float> base1((size_t) p.T * (size_t) p.n_embd);
            q4_lane_expert_rows(*l, 1, p.x, p.n_embd, p.T, base1.data(), p.n_embd, nullptr);
            std::vector<float> want1((size_t) p.T * (size_t) p.n_embd);
            twin(*l, 1, p.x, p.n_embd, p.T, want1.data(), p.n_embd);
            q4t::check_bits(t + " " + form + " expert 1 no pool = the twin", base1, want1);
            for (int n : sizes) {
                q4::thread_pool pool(n);
                std::vector<float> got((size_t) p.T * (size_t) p.n_embd);
                q4_lane_expert_rows(*l, 1, p.x, p.n_embd, p.T, got.data(), p.n_embd, &pool);
                q4t::check_bits(t + " " + form + " " + std::to_string(n) + " threads = no pool", got, base1);
            }
        }
    }
}

// the lane buffer's layout: d rows k * n_embd apart, x rows wider than a row
Q4T_CASE(strides) {
    q4t::rng           r(101);
    layer_pair         L(q4::T_Q8_0, 128, 96, 2);  // n_embd 128 (down rows have 96 values), n_ff 96
    const q4_lane_layer lm = L.merged();
    const int64_t      xs = 128 + 5, ds = (int64_t) 3 * 128;  // three slots per token, as q4k_moe_down reads them
    std::vector<float> x((size_t) 4 * (size_t) xs);
    for (auto & v : x) {
        v = r.normal() * 0.5f;
    }
    // the twin reads a packed copy of the same inputs
    std::vector<float> packed((size_t) 4 * 128);
    for (int t = 0; t < 4; ++t) {
        std::memcpy(packed.data() + (size_t) t * 128, x.data() + (size_t) t * xs, 128 * sizeof(float));
    }
    const float        sentinel = -731.0f;
    std::vector<float> got((size_t) 4 * (size_t) ds, sentinel);
    q4_lane_expert_rows(lm, 1, x.data(), xs, 4, got.data(), ds);
    // only slot 0 of each token is written; slots 1 and 2 keep the sentinel
    std::vector<float> want((size_t) 4 * (size_t) ds, sentinel);
    twin(lm, 1, packed.data(), 128, 4, want.data(), ds);
    q4t::check_bits("strides: wider x rows, d rows 3 n_embd apart", got, want);
    int touched = 0;
    for (int t = 0; t < 4; ++t) {
        for (int64_t i = 128; i < ds; ++i) {
            touched += q4x_u32(got[(int64_t) t * ds + i]) != q4x_u32(sentinel) ? 1 : 0;
        }
    }
    q4t::record("strides: other slots untouched", "B", (double) touched, 0.0, touched == 0);
    // one token at a time = the four at once
    std::vector<float> per((size_t) ds * 4, sentinel);
    for (int t = 0; t < 4; ++t) {
        q4_lane_expert_rows(lm, 1, x.data() + (size_t) t * xs, xs, 1, per.data() + (size_t) t * ds, ds);
    }
    q4t::check_bits("strides: token by token = four at once", per, got);
}

// q4_wdesc::scale (an F8_E4M3 tensor's per-tensor scale): the routed-expert kernels apply none, so the lane refuses
// it - on each matrix by itself, so a lane that looked at the wrong descriptor (the gate's scale for the up rows, or
// none at all) fails, and with three distinct factors, so a lane that used one matrix's scale for another also fails.
Q4T_CASE(scale) {
    q4t::rng   r(313);
    layer_pair L(q4::T_Q8_0, 64, 32, 2);  // n_embd 64, n_ff 32; the type of the blocks is not what the scale refuses
    fill_random(L.gate, r);
    fill_random(L.up, r);
    fill_random(L.down, r);
    // the merged rows from the separate ones (the factor a matrix carries is what the case varies, not its weights)
    for (int32_t e = 0; e < 2; ++e) {
        for (int32_t i = 0; i < L.gate.n_out; ++i) {
            std::memcpy(L.gate_up.row(e, i), L.gate.row(e, i), (size_t) L.gate.rb);
            std::memcpy(L.gate_up.row(e, L.gate.n_out + i), L.up.row(e, i), (size_t) L.up.rb);
        }
    }
    std::vector<float> x((size_t) 2 * 64), d((size_t) 2 * 64);
    for (auto & v : x) {
        v = r.normal() * 0.5f;
    }

    // the layer with `what`'s scale set, checked and run: both must refuse it and name that matrix
    auto refuses = [&](const std::string & what, q4_lane_layer l, int32_t expert, float s) {
        const std::string tag = what + " scale " + std::to_string(s);
        const std::string why = q4_lane_check(l, 2);
        Q4T_CHECK(!why.empty(), "%s: q4_lane_check accepted it", tag.c_str());
        Q4T_CHECK(why.find(what) != std::string::npos, "%s: \"%s\" does not name %s", tag.c_str(), why.c_str(),
                  what.c_str());
        bool threw = false;
        try {
            q4_lane_expert_rows(l, expert, x.data(), 64, 2, d.data(), 64, nullptr, 2);
        } catch (const q4::error & ex) {
            const std::string msg = ex.what();
            threw = msg.find("q4_dev_lane: q4_dev_lane: ") != 0 && msg.find(what) != std::string::npos;
            Q4T_CHECK(msg.find(what) != std::string::npos, "%s: \"%s\" does not name %s", tag.c_str(), msg.c_str(),
                      what.c_str());
        }
        Q4T_CHECK(threw, "%s: no q4::error naming it in the call (check said \"%s\")", tag.c_str(), why.c_str());
    };

    // merged: gate_up carries three factors of its own (gate and up rows), then the down rows
    for (float s : { 0.375f, 0.5f, 1.25f }) {
        q4_lane_layer l = L.merged();
        l.gate_up.scale = s;
        refuses("gate_up", l, 0, s);
        l               = L.merged();
        l.down.scale    = s;
        refuses("down", l, 1, s);
    }
    // separate: gate, up and down, each with its own factor (the up rows are not the gate's, the down not the up's)
    q4_lane_layer l = L.separate();
    l.gate.scale    = 0.375f;
    refuses("gate", l, 0, 0.375f);
    l            = L.separate();
    l.up.scale   = 0.5f;
    refuses("up", l, 0, 0.5f);
    l             = L.separate();
    l.down.scale  = 1.25f;
    refuses("down", l, 1, 1.25f);

    // and the same layer with the scales back at 1 runs (the untouched descriptors of the same stores)
    const q4_lane_layer fine = L.separate();
    check_same("scale 1: gate, up and down", fine, 1, x.data(), 64, 2, 64);
}

// the shapes, scales and types the lane refuses, the expert id its bound rejects, and the null and negative arguments
Q4T_CASE(refuse) {
    q4t::rng   r(9);
    layer_pair L(q4::T_Q8_0, 64, 32, 2);  // n_embd 64, n_ff 32 (two 32-value blocks each)
    fill_random(L.gate_up, r);
    std::vector<float> x(128), d(128);
    const q4_lane_layer good = L.merged();

    auto refused = [&](const std::string & what, const q4_lane_layer & l, int32_t expert, const float * xp,
                       int32_t T, float * dp) {
        const std::string why = q4_lane_check(l, 2);
        Q4T_CHECK(!why.empty(), "%s: q4_lane_check accepted it", what.c_str());
        bool threw = false;
        try {
            q4_lane_expert_rows(l, expert, xp, 64, T, dp, 64, nullptr);
        } catch (const q4::error & ex) {
            threw = true;
            const std::string msg = ex.what();
            Q4T_CHECK(msg.find("q4_dev_lane") != std::string::npos, "%s: %s", what.c_str(), msg.c_str());
            Q4T_CHECK(msg.find("q4_dev_lane: q4_dev_lane: ") != 0, "%s: the prefix is doubled: %s", what.c_str(),
                      msg.c_str());
        }
        Q4T_CHECK(threw, "%s: no q4::error (check said \"%s\")", what.c_str(), why.c_str());
    };

    Q4T_CHECK(q4_lane_check(good, 2).empty(), "the good layer was refused: %s", q4_lane_check(good, 2).c_str());

    q4_lane_layer l = good;
    l.down.data     = nullptr;
    refused("no down rows", l, 0, x.data(), 1, d.data());

    l           = good;
    l.n_ff      = 47;  // the descriptors no longer match n_ff
    refused("n_ff 47", l, 0, x.data(), 1, d.data());

    l           = good;
    l.gate_up   = L.gate.desc();  // a separate gate passed as the merged form: n_out is n_ff, not 2 n_ff
    refused("merged rows are n_ff", l, 0, x.data(), 1, d.data());

    l           = good;
    l.down      = L.gate_up.desc();  // 96 rows, but n_embd is the down's n_out: the widths swap
    refused("down/gate_up swapped", l, 0, x.data(), 1, d.data());

    l                 = good;
    l.gate_up.row_bytes = L.gate_up.rb + 32;  // a stride that is not the type's row
    l.down              = L.down.desc();
    refused("row_bytes too wide", l, 0, x.data(), 1, d.data());

    l               = good;
    l.gate_up.type  = q4::T_I8;  // a type with no decoder
    refused("I8 weights", l, 0, x.data(), 1, d.data());

    l                  = good;
    l.gate_up.n_in     = 63;  // not a whole number of blocks of Q8_0
    refused("n_in 63", l, 0, x.data(), 1, d.data());

    l                    = good;
    l.gate_up.expert_stride = L.gate_up.stride / 2;  // below one expert's bytes
    refused("expert_stride too small", l, 1, x.data(), 1, d.data());

    const std::vector<const uint8_t *> table(2, L.gate_up.b.data());  // an expert table beside a stride
    l                 = good;
    l.gate_up.experts = table.data();
    refused("a table and a stride", l, 0, x.data(), 1, d.data());

    // the arguments, with a layer that is fine
    bool threw = false;
    try {
        q4_lane_expert_rows(good, 0, nullptr, 64, 1, d.data(), 64, nullptr);
    } catch (const q4::error &) {
        threw = true;
    }
    Q4T_CHECK(threw, "a null x was accepted");
    threw = false;
    try {
        q4_lane_expert_rows(good, 0, x.data(), 64, -1, d.data(), 64, nullptr);
    } catch (const q4::error &) {
        threw = true;
    }
    Q4T_CHECK(threw, "T = -1 was accepted");
    threw = false;
    try {
        q4_lane_expert_rows(good, 0, x.data(), 64, 1, nullptr, 64, nullptr);
    } catch (const q4::error &) {
        threw = true;
    }
    Q4T_CHECK(threw, "a null d was accepted");
    threw = false;
    try {
        q4_lane_expert_rows(good, -1, x.data(), 64, 1, d.data(), 64, nullptr);
    } catch (const q4::error &) {
        threw = true;
    }
    Q4T_CHECK(threw, "expert -1 was accepted");
    // the id bound of the call: G12 passes the layer's n_expert, so a router id cannot read past the tensor
    threw = false;
    try {
        q4_lane_expert_rows(good, 2, x.data(), 64, 1, d.data(), 64, nullptr, 2);  // expert 2 of two
    } catch (const q4::error &) {
        threw = true;
    }
    Q4T_CHECK(threw, "expert 2 of n_expert 2 was accepted");
    q4_lane_expert_rows(good, 1, x.data(), 64, 1, d.data(), 64, nullptr, 2);  // the last expert is inside the bound
    threw = false;
    try {
        q4_lane_expert_rows(good, 0, x.data(), 64, 1, d.data(), 32, nullptr);  // rows closer than one is wide
    } catch (const q4::error &) {
        threw = true;
    }
    Q4T_CHECK(threw, "ds below n_embd was accepted");
    threw = false;
    try {
        q4_lane_expert_rows(good, 0, x.data(), 63, 1, d.data(), 64, nullptr);
    } catch (const q4::error &) {
        threw = true;
    }
    Q4T_CHECK(threw, "xs below n_embd was accepted");
    // T = 0 is nothing to do, not an error
    q4_lane_expert_rows(good, 0, x.data(), 64, 0, d.data(), 64, nullptr);
    // and the expert id of a 2-D descriptor (expert_stride == 0) is not used to find the rows
    store flat = L.gate_up, fdown = L.down;
    flat.strided  = false;
    fdown.strided = false;
    q4_lane_layer l2 = good;
    l2.gate_up       = flat.desc();
    l2.down          = fdown.desc();
    Q4T_CHECK(q4_lane_check(l2, 2).empty(), "a 2-D merged gate_up was refused");
    check_same("a 2-D descriptor (expert_stride 0), expert 5 ignored", l2, 5, x.data(), 64, 1, 64);
}

}  // namespace

int main(int argc, char ** argv) {
    const int rc = q4t::run(argc, argv, "dev_lane");
    if (rc == 0 && g_data_cases > 0 && g_data_found == 0) {
        std::printf("dev_lane: no goldens and no tiny model on disk: skipped\n");
        return 77;  // CTest's skip code (cmake/maya-core.cmake: SKIP_RETURN_CODE 77)
    }
    return rc;
}
