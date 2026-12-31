// Project Maya - qwen4moe
//
// test_pfil.cpp - the batched prompt path's grouped expert GEMM (gpu/q4k_pfil.h, gpu/q4g_pfil.cu; docs/maya-core/
// GPU_DESIGN.md 4.3, 4.7): one launch per tile list, the weights decoded once per 64-column tile.
//   types      every routed-expert weight type of the real UD-IQ1_S file and of the other quant families' experts
//              (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, Q4_K, Q6_K, Q8_0; F16 as the element case), against the
//              canonical grouped GEMM (gpu/q4g_gemm.cu) over the same tiles: class F(2e-3) (N), and nothing outside
//              the columns and rows
//   tiles      the dispatch's edge shapes: one expert holding every column, an expert with no column at all (it has no
//              tile and is never read), tiles of 1, 17 and 64 columns, a partial last row block
//   cols       the gather / scatter: column t reads x row cols[t] and writes y row cols[t] (a rotation of the slot
//              ids), so the same slot's row is the same whatever tile it lands in
//   epilogues  alpha (q4_epi_scale) and the shared expert's column scale (q4_epi_col), against the canonical launch
//   launcher   the checks of q4a_check_pf_gemm (a missing tile list, T, ldy) before anything is queued
//
// One source for every backend: the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W) and a GPU
// (nvcc -x cu / hipcc). Run from the repository root. Under AddressSanitizer / Q4_TEST_LIGHT=1 the type sweep shrinks
// to three types (every launch is thousands of OS threads under the emulation's sanitizer build).
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - build_moe_ffn's per-expert matmuls.

#include "gpu/q4k_pfil.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    if !defined(Q4T_LINKED_LAUNCHERS)
#        include "../../../maya-core/sycl/q4s_gemm.cpp"
#        include "../../../maya-core/sycl/q4s_pfil.cpp"
#    else
#        include "gpu/q4k_gemm.h"
#    endif
#else
#    include "../../../maya-core/gpu/q4g_gemm.cu"
#    include "../../../maya-core/gpu/q4g_pfil.cu"
#endif

#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_test_util.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using q4t::check_N;
using q4t::fail_msg;

void sync_dev() {
#if defined(Q4_GPU_SYCL)
    q4t::queue().wait_and_throw();
#else
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void canonical(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_gemm(q4t::queue(), a);
#else
    q4g_gemm((q4g_stream_t) 0, a);
#endif
    sync_dev();
}

void grouped(const q4a_mm & a) {
#if defined(Q4_GPU_SYCL)
    q4s_pf_gemm(q4t::queue(), a);
#else
    q4g_pf_gemm((q4g_stream_t) 0, a);
#endif
    sync_dev();
}

bool light() {
#if defined(__SANITIZE_ADDRESS__)
    return true;
#else
    const char * e = std::getenv("Q4_TEST_LIGHT");
    return e && std::strcmp(e, "1") == 0;
#endif
}

std::vector<uint32_t> types() {
    // the real UD-IQ1_S file: IQ1_S (blocks 0-23), IQ1_M (24-31), IQ2_XXS (32-39) for gate/up and IQ2_XXS / IQ2_XS for
    // down; the other quant families' experts are Q4_K / Q5_K / Q6_K / Q8_0. F16 is the element case.
    std::vector<uint32_t> v = {q4::T_IQ1_S, q4::T_IQ1_M, q4::T_IQ2_XXS, q4::T_IQ2_XS, q4::T_IQ2_S,
                               q4::T_Q4_K,   q4::T_Q6_K,   q4::T_Q8_0,    q4::T_F16};
    if (light()) {
        return {q4::T_IQ1_S, q4::T_Q4_K, q4::T_F16};
    }
    return v;
}

int block_of(uint32_t t) {
    int qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    return qk;
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}

// a random FP16 scale of moderate size (2^-8 .. 2^-4, either sign), as test_gemm's sane_weight
uint16_t sane_f16(q4t::rng & r) {
    return (uint16_t) (((r.u32() & 1u) << 15) | ((uint32_t) (7 + r.range(0, 3)) << 10) | (r.u32() & 0x3ffu));
}

std::vector<int> f16_fields(uint32_t t) {
    switch (t) {
        case q4::T_Q4_1: case q4::T_Q5_1: case q4::T_Q4_K: case q4::T_Q5_K: return {0, 2};
        case q4::T_Q2_K: return {80, 82};
        case q4::T_Q3_K: return {108};
        case q4::T_Q6_K: return {208};
        case q4::T_Q4_0: case q4::T_Q5_0: case q4::T_Q8_0: case q4::T_IQ4_NL: case q4::T_IQ2_XXS: case q4::T_IQ2_XS:
        case q4::T_IQ2_S: case q4::T_IQ3_XXS: case q4::T_IQ3_S: case q4::T_IQ1_S: case q4::T_IQ4_XS: return {0};
        default: return {};
    }
}

// n_experts experts of n_out rows x n_in values (random codes, finite scales)
std::vector<uint8_t> sane_experts(q4t::rng & r, uint32_t t, int64_t n_in, int64_t n_out, int64_t n_experts) {
    const uint64_t       rb = q4::row_bytes(t, n_in);
    std::vector<uint8_t> b((size_t) (rb * (uint64_t) n_out * (uint64_t) n_experts));
    const int            qk = block_of(t);
    if (qk == 1) {
        for (size_t i = 0; i < b.size() / 2; ++i) {
            put16(b.data() + 2 * i, q4::fp32_to_fp16(r.normal() * 0.1f));
        }
        return b;
    }
    for (auto & x : b) {
        x = (uint8_t) r.u32();
    }
    int bytes = 0;
    q4d_block_of(t, bytes, bytes);
    for (size_t k = 0; k < b.size() / (size_t) bytes; ++k) {
        uint8_t * blk = b.data() + k * (size_t) bytes;
        for (int off : f16_fields(t)) {
            put16(blk + off, sane_f16(r));
        }
        if (t == q4::T_IQ1_M) {  // the FP16 scale is the top nibbles of the four 16-bit words at 48 .. 55
            const uint16_t h = sane_f16(r);
            for (int q = 0; q < 4; ++q) {
                blk[48 + 2 * q + 1] = (uint8_t) ((blk[48 + 2 * q + 1] & 0x0f) | (((h >> (4 * q)) & 15) << 4));
            }
        }
    }
    return b;
}

// the dispatch of a chunk: n_slots slots over n_expert experts with the given counts (slot s is input s / k0), cut
// into tiles of at most 64 columns in ascending expert order (the layout q4k_moe_scan makes)
struct dispatch {
    std::vector<int32_t> counts, tiles, bucket;
    int32_t              n_tiles = 0;
};

dispatch make_dispatch(const std::vector<int32_t> & counts, std::vector<int32_t> order) {
    dispatch d;
    d.counts = counts;
    int32_t off = 0, n = 0;
    const int32_t cap = (int32_t) ((order.size() + 63) / 64) + (int32_t) counts.size();
    d.tiles.assign((size_t) cap * 3, -1);
    d.bucket.assign(order.size(), 0);
    std::vector<int32_t> cur((size_t) counts.size(), 0);
    for (size_t e = 0; e < counts.size(); ++e) {
        for (int c = 0; c < counts[e]; c += 64) {
            d.tiles[3 * (size_t) n + 0] = (int32_t) e;
            d.tiles[3 * (size_t) n + 1] = off + c;
            d.tiles[3 * (size_t) n + 2] = counts[e] - c < 64 ? counts[e] - c : 64;
            ++n;
        }
        for (int c = 0; c < counts[e]; ++c) {
            d.bucket[(size_t) (off + c)] = order[(size_t) (off + c)];
        }
        off += counts[e];
    }
    d.n_tiles = n;
    return d;
}

// the slot list of a chunk of `n_slots` slots with k0 slots per input, grouped by expert: the bucket holds the slot
// ids (in a rotated order, so that the tiles do not line up with the inputs), and y/x row cols[t] = bucket[t]
std::vector<int32_t> slot_order(int32_t n_slots, int32_t k0) {
    std::vector<int32_t> o((size_t) n_slots);
    int64_t step = 7;
    while (n_slots > 1) {
        int64_t a = step, b = n_slots;
        while (b != 0) {
            const int64_t t = a % b;
            a               = b;
            b               = t;
        }
        if (a == 1) {
            break;
        }
        step += 2;
    }
    for (int32_t i = 0; i < n_slots; ++i) {
        o[(size_t) i] = (int32_t) (((int64_t) i * step + 3) % n_slots);  // always a permutation (gcd(step, n_slots) = 1)
    }
    (void) k0;
    return o;
}

// one comparison: the canonical grouped launch and the F16 grouped body over the same tiles, bytes in, and nothing
// written outside the launch's columns and rows
void compare_case(const char * what, uint32_t t, int32_t n_in, int32_t n_out, int32_t n_expert,
                  const std::vector<int32_t> & counts, int32_t k0, int32_t epi = q4_epi_none, float alpha = 1.0f) {
    q4t::rng r(0x9e3779b9u ^ (uint32_t) t ^ ((uint32_t) n_out << 8));
    // the slots of the chunk: counts[] of them, and the columns are those slots
    int32_t n_slots = 0;
    for (int32_t c : counts) {
        n_slots += c;
    }
    const int32_t T = n_slots;  // one packed column per slot
    std::vector<int32_t> order = slot_order(T, k0);
    const dispatch       d     = make_dispatch(counts, order);
    auto                 wb    = sane_experts(r, t, n_in, n_out, n_expert);
    const uint64_t       rb    = q4::row_bytes(t, n_in);
    const uint64_t       es    = rb * (uint64_t) n_out;

    // x and y: [T][n_in] and [T][n_out] with the slot's row at cols[t] = bucket[t], rows past the chunk's left out
    const int32_t ld = n_in + 8;  // a row stride past the data, so a write past a row shows
    std::vector<float> x((size_t) (T * ld) + 64 * 8), y((size_t) (T * ld * 4) + 64 * 8), yc;
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.5f * r.normal();
    }
    const float sentinel = 1234.5f;
    for (auto & v : y) {
        v = sentinel;
    }
    yc = y;

    void * const dw = q4t::dev_malloc_bytes(wb.size());
    void * const dx = q4t::dev_malloc_bytes(x.size() * sizeof(float));
    void * const dy = q4t::dev_malloc_bytes(y.size() * sizeof(float));
    void * const dt = q4t::dev_malloc_bytes((size_t) 3 * (size_t) d.n_tiles * sizeof(int32_t));
    void * const db = q4t::dev_malloc_bytes((size_t) T * sizeof(int32_t));
    q4t::dev_copy(dw, wb.data(), wb.size());
    q4t::dev_copy(dx, x.data(), x.size() * sizeof(float));
    q4t::dev_copy(dt, d.tiles.data(), (size_t) 3 * (size_t) d.n_tiles * sizeof(int32_t));
    q4t::dev_copy(db, d.bucket.data(), (size_t) T * sizeof(int32_t));

    q4_wdesc w{};
    w.data          = static_cast<const uint8_t *>(dw);
    w.row_bytes     = rb;
    w.expert_stride = es;
    w.type          = t;
    w.n_in          = n_in;
    w.n_out         = n_out;
    q4a_mm a{};
    a.w       = w;
    a.x       = static_cast<const float *>(dx);
    a.ldx     = ld;
    a.y       = static_cast<float *>(dy);
    a.ldy     = ld;
    a.T       = T;
    a.epi     = epi;
    a.alpha   = alpha;
    a.tiles       = static_cast<const int32_t *>(dt);
    a.n_tiles     = d.n_tiles;
    a.cols        = static_cast<const int32_t *>(db);
    a.max_experts = n_expert;
    void * dcs = nullptr;  // the shared expert's column scale (freed with the rest)
    if (epi == q4_epi_col) {  // the shared expert's gate, one float per launch column
        std::vector<float> cs((size_t) T);
        for (int32_t i = 0; i < T; ++i) {
            cs[(size_t) i] = 0.25f + 0.5f * std::fabs(r.normal());
        }
        dcs = q4t::dev_malloc_bytes(cs.size() * sizeof(float));
        q4t::dev_copy(dcs, cs.data(), cs.size() * sizeof(float));
        a.col_scale = static_cast<const float *>(dcs);
    }
    canonical(a);
    q4t::dev_copy(yc.data(), dy, yc.size() * sizeof(float));
    q4t::dev_copy(dy, y.data(), y.size() * sizeof(float));  // the sentinel pattern again
    grouped(a);
    q4t::dev_copy(y.data(), dy, y.size() * sizeof(float));

    // the rows the launch writes are the chunk's slots (cols), the columns of each tile
    std::vector<float> ref((size_t) (T * ld) + 64 * 8), got = y;
    std::vector<char>  used((size_t) (T * ld) + 64 * 8, 0);
    for (int32_t j = 0; j < d.n_tiles; ++j) {
        for (int32_t c = 0; c < d.tiles[3 * (size_t) j + 2]; ++c) {
            const int32_t col = d.tiles[3 * (size_t) j + 1] + c;
            const int32_t row = d.bucket[(size_t) col];
            for (int32_t i = 0; i < n_out; ++i) {
                used[(size_t) ((int64_t) row * ld + i)] = 1;
            }
        }
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        if (used[i]) {
            ref[i] = yc[i];
        } else {
            ref[i] = sentinel;  // nothing else may be written: the canonical launch leaves it too
            if (got[i] != sentinel) {
                fail_msg(__FILE__, __LINE__, "%s: write outside the launch's columns and rows at %zu", what, i);
                break;
            }
        }
    }
    check_N(what, got.data(), ref.data(), ref.size(), 2e-3);
    if (dcs != nullptr) {
        q4t::dev_free_bytes(dcs);
    }
    q4t::dev_free_bytes(dw);
    q4t::dev_free_bytes(dx);
    q4t::dev_free_bytes(dy);
    q4t::dev_free_bytes(dt);
    q4t::dev_free_bytes(db);
}

Q4T_CASE(types) {
    // the real expert GEMM: n_embd 2048 -> 2 * n_ff (2048) of gate | up, and down n_ff 1024 -> n_embd 2048; 256
    // experts, 8 slots per input. The shapes here are the tiny models' (a few blocks of 256 values).
    for (uint32_t t : types()) {
        char what[128];
        std::snprintf(what, sizeof what, "gate/up %s", q4::type_name(t));
        compare_case(what, t, 512, 96, 4, {21, 0, 19, 22}, 4);
        std::snprintf(what, sizeof what, "down %s", q4::type_name(t));
        compare_case(what, t, 512, 40, 4, {17, 33, 0, 12}, 8);
    }
}

Q4T_CASE(tiles) {
    // one expert holding every column (one tile of 64 and a partial one), an expert with no column at all, tiles of 1
    // and 17 columns, and a last row block past n_out
    compare_case("one expert, 62 columns", q4::T_IQ1_S, 512, 96, 2, {62, 0}, 1);
    compare_case("one column", q4::T_IQ1_S, 512, 96, 2, {1, 0}, 1);
    compare_case("17 and 5 columns", q4::T_IQ2_XXS, 512, 96, 3, {17, 5, 0}, 1);
    compare_case("two full tiles", q4::T_Q4_K, 512, 96, 2, {64, 64}, 1);
    compare_case("a partial last row block", q4::T_Q6_K, 512, 33, 2, {7, 9}, 1);
}

Q4T_CASE(cols) {
    // the slot ids are a rotation of the packed columns: the rows are the slots' (cols), not the columns'
    compare_case("rotated slot ids", q4::T_IQ2_XXS, 512, 96, 4, {13, 11, 0, 16}, 4);
    compare_case("rotated slot ids, 8 slots per input", q4::T_Q8_0, 512, 64, 5, {9, 8, 7, 6, 5}, 8);
}

Q4T_CASE(epilogues) {
    compare_case("alpha 0.5", q4::T_IQ1_S, 512, 96, 3, {12, 9, 0}, 4, q4_epi_scale, 0.5f);
    compare_case("the shared expert's column scale", q4::T_Q4_K, 512, 96, 3, {12, 9, 0}, 4, q4_epi_col);
}

Q4T_CASE(launcher) {
    // a missing tile list, a bad T and a short ldy: refused before anything is queued
    q4_wdesc w{};
    w.data      = reinterpret_cast<const uint8_t *>(uintptr_t(0x1000));
    w.row_bytes = q4::row_bytes(q4::T_Q4_K, 512);
    w.type      = q4::T_Q4_K;
    w.n_in      = 512;
    w.n_out     = 64;
    float  x[8] = {}, y[8] = {};
    int32_t tiles[3] = {0, 0, 1}, cols[1] = {0};
    q4a_mm a{};
    a.w       = w;
    a.x       = x;
    a.ldx     = 512;
    a.y       = y;
    a.ldy     = 64;
    a.T       = 1;
    a.tiles       = tiles;
    a.cols        = cols;
    a.n_tiles     = 1;
    a.max_experts = 1;
    bool caught = false;
    try {
        q4a_check_pf_gemm(a, "pf");
    } catch (const std::exception &) {
        caught = true;
    }
    if (caught) {
        fail_msg(__FILE__, __LINE__, "launcher: a good launch was refused");
    }
    a.tiles = nullptr;
    caught  = false;
    try {
        q4a_check_pf_gemm(a, "pf");
    } catch (const std::exception &) {
        caught = true;
    }
    if (!caught) {
        fail_msg(__FILE__, __LINE__, "launcher: a missing tile list was not refused");
    }
    a.tiles = tiles;
    a.ldy   = 8;
    caught  = false;
    try {
        q4a_check_pf_gemm(a, "pf");
    } catch (const std::exception &) {
        caught = true;
    }
    if (!caught) {
        fail_msg(__FILE__, __LINE__, "launcher: a short ldy was not refused");
    }
    std::printf("  launcher: three refusals as expected\n");
}

}  // namespace

int main(int argc, char ** argv) {
    return q4t::run(argc, argv, "test_pfil");
}
