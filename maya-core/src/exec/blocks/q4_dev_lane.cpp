// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4_dev_lane.cpp - the CPU lane of the GPU backend (q4_dev_lane.h; docs/maya-core/GPU_DESIGN.md sections 6.2, 5.3 and
// 5.4). The routed experts a GPU backend does not hold run here, with the canonical arithmetic of the GPU kernels:
// each output is one q4c_dot16 over a row decoded by q4::dequantize_row, and the activation between the two products
// is q4x_silu. No per-tensor scale is applied, because the routed-expert kernels (q4k_moe) apply none: a descriptor
// whose q4_wdesc::scale is not 1 is refused rather than computed to other bits. Each output row is one thread's work
// and nothing is summed across threads, so any pool, or none, gives the same bits.

#include "q4_dev_lane.h"

#include "q4_canon.h"
#include "q4_exact.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {

// the widest row or expert FFN this lane takes, in values (a descriptor whose shapes were never checked)
constexpr int64_t k_max_width = INT64_C(1) << 24;

std::string num(int64_t v) {
    return std::to_string((long long) v);
}

// One weight row, decoded once into a thread's own buffer and dotted with each of T activation rows. The row is
// decoded by q4::dequantize_row (bit-exact with the GPU decoders, gpu/q4k_decode.h) and reduced by q4c_dot16 (the 16
// FMA chains and the 16-lane tree of 5.3), so the value is the one gpu/q4k_gemv.h and gpu/q4k_moe.h compute for it.
struct row_dots {
    std::vector<float> w;  // this thread's decode buffer, grown to the widest row it met

    // y[t] = row . x[t * xs ...], for t < T
    void run(uint32_t type, const uint8_t * row, int64_t k, const float * x, int64_t xs, int32_t T, float * y) {
        if ((int64_t) w.size() < k) {
            w.resize((size_t) k);
        }
        q4::dequantize_row(type, row, w.data(), k);
        for (int32_t t = 0; t < T; ++t) {
            y[t] = q4c_dot16(w.data(), x + (int64_t) t * xs, k);
        }
    }
};

// The rows of one matrix of one expert: the tensor's base (already the expert's slice) and its row layout.
struct matrix {
    const uint8_t * data      = nullptr;
    uint64_t        row_bytes = 0;
    uint32_t        type      = 0;
    int32_t         n_in      = 0, n_out = 0;

    const uint8_t * row(int32_t r) const { return data + (uint64_t) r * row_bytes; }
};

// Throws q4::error unless w serves n_out rows of n_in values, in the blocks of its type: the shape part of
// q4_lane_check. The message is not prefixed (q4_lane_check returns it, q4_lane_expert_rows prefixes it once).
void check_desc(const q4_wdesc & w, int32_t n_in, int32_t n_out, const char * what, int32_t n_expert) {
    // No per-tensor scale: the routed-expert kernels (q4k_moe) do not apply q4_wdesc::scale, while the GEMV path
    // applies it to an F8_E4M3 weight (q4k_mm_store). Nothing sets it on a routed expert today (q4_dev_weights attaches
    // no scale to an expert tensor, and the F8_E4M3 tensor of the files is the PLE table, whose scale the plan carries
    // separately); until q4k_moe applies it too, the lane refuses rather than compute other bits than the GPU.
    if (w.scale != 1.0f) {
        throw q4::error(std::string(what) + ": q4_wdesc::scale " + std::to_string(w.scale) +
                        " is not applied by the routed-expert kernels (q4k_moe)");
    }
    if (!q4::quant_can_dequantize(w.type) || q4::get_type_info(w.type) == nullptr) {
        throw q4::error(std::string(what) + ": type " + std::to_string(w.type) + " has no decoder");
    }
    if (w.n_in != n_in || w.n_out != n_out) {
        throw q4::error(std::string(what) + " is " + num(w.n_out) + " rows of " + num(w.n_in) + " values, wanted " +
                        num(n_out) + " of " + num(n_in));
    }
    // q4::row_bytes throws for a width that is not a whole number of blocks of the type
    const uint64_t want = q4::row_bytes(w.type, n_in);
    if (w.row_bytes != 0 && w.row_bytes != want) {
        throw q4::error(std::string(what) + ": row_bytes " + num((int64_t) w.row_bytes) + ", wanted " +
                        num((int64_t) want) + " for " + num(n_in) + " values of type " + std::to_string(w.type));
    }
    if (n_expert > 0 && w.expert_stride != 0) {
        if (w.experts != nullptr) {
            throw q4::error(std::string(what) + " has both a stride and an expert table");
        }
        if (w.expert_stride < want * (uint64_t) n_out) {
            throw q4::error(std::string(what) + ": expert_stride " + num((int64_t) w.expert_stride) +
                            " is below one expert's " + num((int64_t) (want * (uint64_t) n_out)) + " bytes");
        }
    }
}

matrix to_matrix(const q4_wdesc & w) {
    matrix m;
    m.data      = w.data;
    m.row_bytes = w.row_bytes != 0 ? w.row_bytes : q4::row_bytes(w.type, w.n_in);
    m.type      = w.type;
    m.n_in      = w.n_in;
    m.n_out     = w.n_out;
    return m;
}

}  // namespace

std::string q4_lane_check(const q4_lane_layer & l, int32_t n_expert) {
    if (l.n_ff <= 0) {
        return "the expert FFN width is " + num(l.n_ff);
    }
    if (l.down.data == nullptr) {
        return "no down rows";
    }
    const bool merged = l.gate_up.data != nullptr;
    if (!merged && (l.gate.data == nullptr || l.up.data == nullptr)) {
        return "no gate/up rows (merged gate_up, or both gate and up)";
    }
    const int64_t n_embd = l.down.n_out;
    if (n_embd <= 0) {
        return "the down matrix has " + num(n_embd) + " rows, so no output width";
    }
    if (n_embd > k_max_width || l.n_ff > k_max_width) {
        return "a width above " + num(k_max_width);
    }
    try {
        if (merged) {
            if (l.gate_up.n_out != 2 * l.n_ff) {
                return "merged gate_up has " + num(l.gate_up.n_out) + " rows, wanted 2 n_ff = " +
                       num(2 * (int64_t) l.n_ff);
            }
            check_desc(l.gate_up, (int32_t) n_embd, 2 * l.n_ff, "gate_up", n_expert);
        } else {
            check_desc(l.gate, (int32_t) n_embd, l.n_ff, "gate", n_expert);
            check_desc(l.up, (int32_t) n_embd, l.n_ff, "up", n_expert);
            if (l.gate.expert_stride != l.up.expert_stride) {
                return "gate and up stride their experts differently";
            }
        }
        check_desc(l.down, l.n_ff, (int32_t) n_embd, "down", n_expert);
    } catch (const q4::error & ex) {
        return ex.what();
    }
    return std::string();
}

void q4_lane_expert_rows(const q4_lane_layer & l, int32_t expert, const float * x, int64_t xs, int32_t T, float * d,
                         int64_t ds, q4::thread_pool * pool, int32_t n_expert) {
    // 1: the expert-stride checks too (they need a bound above zero), or the caller's own bound
    const std::string why = q4_lane_check(l, n_expert > 0 ? n_expert : 1);
    if (!why.empty()) {
        throw q4::error("q4_dev_lane: " + why);
    }
    if (T < 0) {
        throw q4::error("q4_dev_lane: T is " + num(T));
    }
    if (T == 0) {
        return;
    }
    if (x == nullptr || d == nullptr) {
        throw q4::error("q4_dev_lane: a null input or output");
    }
    if (expert < 0) {
        throw q4::error("q4_dev_lane: expert id " + num(expert));
    }
    if (n_expert > 0 && expert >= n_expert) {
        throw q4::error("q4_dev_lane: expert id " + num(expert) + " is not below n_expert " + num(n_expert));
    }
    if (ds < l.down.n_out) {
        throw q4::error("q4_dev_lane: the output rows are " + num(ds) + " values apart, " + num(l.down.n_out) +
                        " wide");
    }
    if (xs < l.down.n_out) {
        throw q4::error("q4_dev_lane: the input rows are " + num(xs) + " values apart, " + num(l.down.n_out) +
                        " wide");
    }

    // The expert's three matrices: a 3-D descriptor is sliced here (expert e at data + e * expert_stride), or the
    // caller already offset it (expert_stride == 0).
    auto at_expert = [expert](const q4_wdesc & w, q4_wdesc & into) -> const q4_wdesc & {
        if (w.expert_stride == 0) {
            return w;
        }
        into      = w;
        into.data = w.data + (uint64_t) expert * w.expert_stride;
        return into;
    };
    const bool      merged = l.gate_up.data != nullptr;
    q4_wdesc        gv, uv, dv;
    const q4_wdesc & W       = at_expert(merged ? l.gate_up : l.gate, gv);  // gate rows (merged: rows [0, n_ff))
    const q4_wdesc & U       = merged ? W : at_expert(l.up, uv);           // up rows (merged: rows [n_ff, 2 n_ff))
    const q4_wdesc & D       = at_expert(l.down, dv);
    const int64_t    n_embd  = D.n_out;
    const int64_t    n_ff    = l.n_ff;
    const int32_t    up_base = merged ? l.n_ff : 0;  // where an expert's up rows start in U
    const matrix     gm      = to_matrix(W);
    const matrix     um      = merged ? gm : to_matrix(U);
    const matrix     dm      = to_matrix(D);

    // The activation rows a[t][i] = silu(gate_i . x_t) * (up_i . x_t), one thread per column i. A column is written
    // only by its thread, and silu and the dots do not depend on the depth of a column, so the pool changes nothing.
    std::vector<float> act((size_t) T * (size_t) n_ff);
    auto               up_rows = [&](int64_t b, int64_t e) {
        row_dots           rd;
        std::vector<float> g((size_t) T), u((size_t) T);
        for (int64_t i = b; i < e; ++i) {
            rd.run(gm.type, gm.row((int32_t) i), gm.n_in, x, xs, T, g.data());
            rd.run(um.type, um.row((int32_t) (i + up_base)), um.n_in, x, xs, T, u.data());
            for (int32_t t = 0; t < T; ++t) {
                act[(size_t) t * (size_t) n_ff + (size_t) i] = q4x_silu(g[(size_t) t]) * u[(size_t) t];
            }
        }
    };
    if (pool != nullptr && pool->size() > 1) {
        pool->parallel_for(n_ff, up_rows, 1);
    } else {
        up_rows(0, n_ff);
    }

    // The down projection d[t][r] = down_r . a_t, one thread per output row r.
    auto down_rows = [&](int64_t b, int64_t e) {
        row_dots           rd;
        std::vector<float> v((size_t) T);
        for (int64_t r = b; r < e; ++r) {
            rd.run(dm.type, dm.row((int32_t) r), dm.n_in, act.data(), n_ff, T, v.data());
            for (int32_t t = 0; t < T; ++t) {
                d[(int64_t) t * ds + r] = v[(size_t) t];
            }
        }
    };
    if (pool != nullptr && pool->size() > 1) {
        pool->parallel_for(n_embd, down_rows, 1);
    } else {
        down_rows(0, n_embd);
    }
}
