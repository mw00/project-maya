// Project Maya - qwen4moe
//
// test_fitq.cpp - the FITQ products on the GPU (gpu/q4k_fitq.h, gpu/q4g_fitq.cu; docs/qwen4moe/FITQ.md) against the
// CPU's (q4::fitq_matmul, tests/qwen4moe/test_fitq.cpp checks it against the format):
//   gemv       T = 1 to 8 for every code type and plain8, with and without the rotations, a row-block map and an input
//              permutation, the inputs in one slice and split over several (ks): FP32 throughout, 2e-5 of max |y|;
//              the same launch twice gives the same bits
//   gemm       T = 9, 17 and 70 (the prompt GEMM: q - its integer centre exact in F16, the columns at a power-of-two
//              scale as two F16 parts, hi + lo), with a column gather: 2e-5 of max |y|, as the GEMV
//   grouped    a layer's routed experts in one launch (each expert its own code and unit; shared and per-expert input
//              signs): the matrix units' form (tiles of up to 64 columns) and the GEMV form (tiles of up to 8, one and
//              three input slices): 2e-5 of max |y|
//   refusals   the launcher's checks
//
// Built as the CPU emulation at widths 16, 32 and 64 (cmake/qwen4moe.cmake), or for a GPU with nvcc -x cu.
#include "gpu/q4k_fitq.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#include "../../../src/qwen4moe/gpu/q4g_fitq.cu"

#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_test_util.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

uint16_t f32_to_f16_bits(float x) {  // round to nearest even (normal range: the test's scales)
    uint32_t b;
    std::memcpy(&b, &x, 4);
    const uint32_t s = (b >> 16) & 0x8000u;
    const int      e = (int) ((b >> 23) & 255u) - 127 + 15;
    const uint32_t m = b & 0x7fffffu;
    if (e <= 0 || e >= 31) {
        return (uint16_t) s;
    }
    uint32_t       h   = s | ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        ++h;
    }
    return (uint16_t) h;
}

size_t a16(size_t n) { return (n + 15) / 16 * 16; }

// One record laid out as a span (s_row, out_signs, payload: the offsets every record of a shape shares), with the CPU
// view of the same bytes.
struct span_rec {
    std::vector<uint8_t>  span;
    std::vector<uint32_t> in_signs;  // kept apart, as the plan keeps them resident (one vector or one per expert)
    q4::fitq_mat          m;
    q4_fitq_slice         sl;
};

span_rec make_span(q4t::rng & r, int code, int N, int K, int rot_in, int rot_out) {
    span_rec x;
    const int W     = code >= 0 ? q4::fitq_codes()[code].W : 0;
    const size_t p0 = 0, p1 = a16(2 * (size_t) N), p2 = p1 + a16(4 * (size_t) ((N + 31) / 32));
    const size_t pay = code >= 0 ? 4 * (size_t) (N / 16) * (size_t) (K / 16) * (size_t) W : (size_t) N * (size_t) K;
    x.span.assign(p2 + pay, 0);
    uint16_t * s_row = reinterpret_cast<uint16_t *>(x.span.data() + p0);
    for (int n = 0; n < N; ++n) {
        s_row[n] = f32_to_f16_bits(r.uniform(0.002f, 0.02f));
    }
    uint32_t * osg = reinterpret_cast<uint32_t *>(x.span.data() + p1);
    for (int i = 0; i < (N + 31) / 32; ++i) {
        osg[i] = rot_out > 1 ? r.u32() : 0u;
    }
    if (code >= 0) {
        uint32_t * w = reinterpret_cast<uint32_t *>(x.span.data() + p2);
        for (size_t i = 0; i < pay / 4; ++i) {
            w[i] = r.u32();
        }
    } else {
        for (size_t i = 0; i < pay; ++i) {
            x.span[p2 + i] = (uint8_t) (r.u32() & 255u);
        }
    }
    x.in_signs.resize((size_t) ((K + 31) / 32));
    for (auto & s : x.in_signs) {
        s = rot_in > 1 ? r.u32() : 0u;
    }
    float unit = 0.0f;
    if (code >= 0) {
        uint32_t ub;
        const float u0 = 0.03f + 0.1f * r.uniform(0.0f, 1.0f);
        std::memcpy(&ub, &u0, 4);
        ub &= 0xffffe000u;  // exact in fp32 with room to spare
        std::memcpy(&unit, &ub, 4);
    }
    x.m.code      = code;
    x.m.unit      = unit;
    x.m.N         = N;
    x.m.K         = K;
    x.m.rot_in    = rot_in;
    x.m.rot_out   = rot_out;
    x.m.streams   = code >= 0 ? reinterpret_cast<const uint32_t *>(x.span.data() + p2) : nullptr;
    x.m.u8        = code >= 0 ? nullptr : x.span.data() + p2;
    x.m.s_row     = s_row;
    x.m.out_signs = rot_out > 1 ? osg : nullptr;
    x.m.in_signs  = rot_in > 1 ? x.in_signs.data() : nullptr;
    x.m.span       = x.span.data();
    x.m.span_bytes = x.span.size();
    x.sl.code          = code;
    x.sl.unit          = unit;
    x.sl.N             = N;
    x.sl.K             = K;
    x.sl.rot_in        = rot_in;
    x.sl.rot_out       = rot_out;
    x.sl.off_s_row     = (uint32_t) p0;
    x.sl.off_out_signs = (uint32_t) p1;
    x.sl.off_payload   = (uint32_t) p2;
    x.sl.span_bytes    = x.span.size();
    return x;
}

void sync_dev() { Q4G_CHECK(Q4G(DeviceSynchronize)()); }

// one product through the launcher (ks <= 0: the launcher's own split for 8 compute units)
void gpu_mm(const q4a_mm & a, int ks) {
    if (ks <= 0) {
        ks = q4g_fitq_slices(a, 8);
    }
    uint64_t nx = 0, np = 0;
    q4g_fitq_scratch(a, ks, &nx, &np);
    std::vector<float> xh((size_t) nx + 1), part((size_t) np + 1);
    q4g_fitq_mm((q4g_stream_t) 0, a, ks, xh.data(), np > 0 ? part.data() : nullptr);
    sync_dev();
}

// the worst |got - want| / max |want| over T columns of n rows (rows at y + t * ld)
double rel_err(const float * got, const float * want, int T, int n, int ld) {
    double mx = 0.0, err = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < n; ++i) {
            mx  = std::max(mx, std::fabs((double) want[(size_t) t * ld + i]));
            err = std::max(err, std::fabs((double) got[(size_t) t * ld + i] - (double) want[(size_t) t * ld + i]));
        }
    }
    return mx > 0.0 ? err / mx : err;
}

struct one_mat {
    span_rec        rec;
    q4::fitq_side   side;
    q4::gguf_tensor t;
    q4_fitq_desc    desc;
    q4_wdesc        w;
};

std::unique_ptr<one_mat> make_mat(q4t::rng & r, int code, int N, int K, int rot_in, int rot_out, bool remap) {
    std::unique_ptr<one_mat> o(new one_mat);
    o->rec = make_span(r, code, N, K, rot_in, rot_out);
    o->side.mats.push_back(o->rec.m);
    if (remap) {
        for (int b = N / 128 - 1; b >= 0; --b) {
            o->side.rows_map.push_back(b);
        }
        o->side.in_perm.resize((size_t) K);
        for (int i = 0; i < K; ++i) {
            o->side.in_perm[(size_t) i] = (int32_t) (((int64_t) i * 7 + 3) % K);
        }
    }
    o->t.name   = "test.weight";
    o->t.n_dims = 2;
    o->t.ne[0]  = K;
    o->t.ne[1]  = N;
    o->t.type   = q4::T_FITQ;
    o->t.data   = o->rec.span.data();
    o->t.nbytes = o->rec.span.size();
    o->t.fq     = &o->side;
    o->desc.slices   = &o->rec.sl;
    o->desc.n_slices = 1;
    o->desc.in_signs = rot_in > 1 ? o->rec.in_signs.data() : nullptr;
    o->desc.n_signs  = 1;
    o->desc.rows_map = o->side.rows_map.empty() ? nullptr : o->side.rows_map.data();
    o->desc.in_perm  = o->side.in_perm.empty() ? nullptr : o->side.in_perm.data();
    o->w.data     = o->rec.span.data();
    o->w.type     = q4::T_FITQ;
    o->w.n_in     = K;
    o->w.n_out    = N;
    o->w.fq       = &o->desc;
    o->w.fq_slice = 0;
    return o;
}

}  // namespace

Q4T_CASE(gemv) {
    q4t::rng r(0xf17c1001u);
    struct shape {
        int  N, K, rot_in, rot_out;
        bool remap;
    };
    const shape shapes[] = {{128, 256, 1, 1, false}, {256, 512, 512, 128, true}, {256, 1024, 128, 64, false}};
    double      worst    = 0.0;
    for (int code = -1; code < q4::fitq_code_count(); ++code) {
        for (const shape & sh : shapes) {
            auto o = make_mat(r, code, sh.N, sh.K, sh.rot_in, sh.rot_out, sh.remap);
            for (int T : {1, 3, 8}) {
                for (int ks : {1, 4}) {
                    std::vector<float> x = q4t::uniform_vec(r, (size_t) T * sh.K);
                    std::vector<float> want((size_t) T * sh.N), got((size_t) T * sh.N, 0.0f), again = got;
                    q4::fitq_matmul(o->t, 0, x.data(), sh.K, T, want.data(), sh.N);
                    q4a_mm a{};
                    a.w   = o->w;
                    a.x   = x.data();
                    a.ldx = sh.K;
                    a.y   = got.data();
                    a.ldy = sh.N;
                    a.T   = T;
                    gpu_mm(a, ks);
                    const double e = rel_err(got.data(), want.data(), T, sh.N, sh.N);
                    worst          = std::max(worst, e);
                    Q4T_CHECK(e <= 2e-5, "gemv code %d N %d K %d rot %d/%d T %d ks %d: %.3g", code, sh.N, sh.K,
                              sh.rot_in, sh.rot_out, T, ks, e);
                    a.y = again.data();
                    gpu_mm(a, ks);
                    Q4T_CHECK(std::memcmp(got.data(), again.data(), got.size() * 4) == 0,
                              "gemv code %d T %d ks %d: two launches differ", code, T, ks);
                }
            }
        }
    }
    q4t::record("FITQ GEMV vs fitq_matmul", "rel", worst, 2e-5, worst <= 2e-5);
}

Q4T_CASE(gemm) {
    q4t::rng r(0xf17c1002u);
    double   worst = 0.0;
    for (int code : {-1, 0, 3, 4, 6}) {
        auto o = make_mat(r, code, 256, 512, 512, 128, code == 4);
        for (int T : {9, 17, 70}) {
            const int          rows = T + 5;  // a gather: column t reads x row cols[t] and writes y row cols[t]
            std::vector<float> x = q4t::uniform_vec(r, (size_t) rows * 512);
            std::vector<int>   cols((size_t) T);
            for (int t = 0; t < T; ++t) {
                cols[(size_t) t] = (t * 5 + 2) % rows;
            }
            std::vector<int32_t> c32(cols.begin(), cols.end());
            std::vector<float>   want((size_t) rows * 256, 0.0f), got((size_t) rows * 256, 0.0f);
            for (int t = 0; t < T; ++t) {
                q4::fitq_matmul(o->t, 0, x.data() + (size_t) cols[(size_t) t] * 512, 512, 1,
                                want.data() + (size_t) cols[(size_t) t] * 256, 256);
            }
            q4a_mm a{};
            a.w    = o->w;
            a.x    = x.data();
            a.ldx  = 512;
            a.y    = got.data();
            a.ldy  = 256;
            a.T    = T;
            a.cols = c32.data();
            gpu_mm(a, 1);
            const double e = rel_err(got.data(), want.data(), rows, 256, 256);
            worst          = std::max(worst, e);
            Q4T_CHECK(e <= 2e-5, "gemm code %d T %d: %.3g", code, T, e);
        }
    }
    q4t::record("FITQ GEMM (F16 hi + lo staging) vs fitq_matmul", "rel", worst, 2e-5, worst <= 2e-5);
}

Q4T_CASE(grouped) {
    q4t::rng r(0xf17c1003u);
    double   worst = 0.0;
    for (int form = 0; form < 6; ++form) {
        const bool shared_signs = form % 2 == 0;
        const int  tw           = form < 2 ? 64 : 8;          // tile width: 64 the GEMM form, 8 the GEMV form
        const int  ks           = form < 4 ? 1 : 3;           // the GEMV form's input slices
        const int                   E = 5, N = 256, K = 512, rot_in = 512, rot_out = 128;
        const int                   codes[E] = {4, 3, 6, 4, 5};
        std::vector<span_rec>       recs;
        q4::fitq_side               side;
        std::vector<q4_fitq_slice>  slices;
        std::vector<const uint8_t *> table;
        std::vector<int32_t>        dcodes;
        std::vector<float>          units;
        std::vector<uint32_t>       signs;
        for (int e = 0; e < E; ++e) {
            recs.push_back(make_span(r, codes[e], N, K, rot_in, rot_out));
        }
        for (int e = 0; e < E; ++e) {
            if (shared_signs) {  // one vector for every expert (gate_up's input group)
                recs[(size_t) e].in_signs = recs[0].in_signs;
                recs[(size_t) e].m.in_signs = recs[(size_t) e].in_signs.data();
            }
            side.mats.push_back(recs[(size_t) e].m);
            slices.push_back(recs[(size_t) e].sl);
            table.push_back(recs[(size_t) e].span.data());
            dcodes.push_back(codes[e]);
            units.push_back(recs[(size_t) e].sl.unit);
            if (!shared_signs || e == 0) {
                signs.insert(signs.end(), recs[(size_t) e].in_signs.begin(), recs[(size_t) e].in_signs.end());
            }
        }
        q4::gguf_tensor t;
        t.name   = "test.ffn_exps.weight";
        t.n_dims = 3;
        t.ne[0]  = K;
        t.ne[1]  = N;
        t.ne[2]  = E;
        t.type   = q4::T_FITQ;
        t.data   = recs[0].span.data();
        t.fq     = &side;
        q4_fitq_desc d;
        d.slices   = slices.data();
        d.n_slices = E;
        d.in_signs = signs.data();
        d.n_signs  = shared_signs ? 1 : E;
        d.codes    = dcodes.data();
        d.units    = units.data();
        // 150 slots over 40 tokens: expert e takes the slots whose (slot * 7) % E is e; tiles of up to 64 columns
        const int          n_tok = 40, k0 = 4, n_cols = n_tok * k0;
        std::vector<float> x = q4t::uniform_vec(r, (size_t) n_cols * K);
        std::vector<int32_t> cols, cexp, tiles;
        for (int e = 0; e < E; ++e) {
            const int b0 = (int) cols.size();
            for (int s = 0; s < n_cols; ++s) {
                if ((s * 7) % E == e) {
                    cols.push_back(s);
                    cexp.push_back(e);
                }
            }
            for (int b = b0; b < (int) cols.size(); b += tw) {
                tiles.push_back(e);
                tiles.push_back(b);
                tiles.push_back(std::min(tw, (int) cols.size() - b));
            }
        }
        std::vector<float> want((size_t) n_cols * N, 0.0f), got((size_t) n_cols * N, 0.0f);
        for (size_t p = 0; p < cols.size(); ++p) {
            q4::fitq_matmul(t, cexp[p], x.data() + (size_t) cols[p] * K, K, 1, want.data() + (size_t) cols[p] * N, N);
        }
        q4a_mm a{};
        a.w.experts    = table.data();
        a.w.type       = q4::T_FITQ;
        a.w.n_in       = K;
        a.w.n_out      = N;
        a.w.fq         = &d;
        a.x            = x.data();
        a.ldx          = K;
        a.y            = got.data();
        a.ldy          = N;
        a.T            = (int32_t) cols.size();
        a.cols         = cols.data();
        a.tiles        = tiles.data();
        a.n_tiles      = (int32_t) (tiles.size() / 3);
        a.col_expert   = cexp.data();
        a.tile_max     = tw;
        gpu_mm(a, ks);
        const double e = rel_err(got.data(), want.data(), n_cols, N, N);
        worst          = std::max(worst, e);
        Q4T_CHECK(e <= 2e-5, "grouped (tiles %d, ks %d, signs %s): %.3g", tw, ks, shared_signs ? "shared" : "per expert",
                  e);
    }
    q4t::record("FITQ grouped expert product vs fitq_matmul", "rel", worst, 2e-5, worst <= 2e-5);
}

// the K-split (q4g_fitq_slices) of a device's share is the whole's: a part of a split matrix (ks_rows: its whole
// matrix's rows) and a device's grouped experts (ks_tiles: the step's tiles over every device) choose what the whole
// matrix and the whole step would, so each row sums in the order one device gives it (tensor and expert parallel)
Q4T_CASE(ks_of_the_whole) {
    for (int cu : {8, 36, 82}) {
        for (int K : {512, 2048}) {
            for (int rows : {256, 1024, 4096}) {
                q4a_mm whole{};
                whole.w.n_in  = K;
                whole.w.n_out = rows;
                q4a_mm part   = whole;
                part.w.n_out  = rows / 2;
                part.w.ks_rows = rows;
                Q4T_CHECK(q4g_fitq_slices(part, cu) == q4g_fitq_slices(whole, cu),
                          "a half of %d rows (K %d, %d CUs): ks %d, the whole's %d", rows, K, cu,
                          q4g_fitq_slices(part, cu), q4g_fitq_slices(whole, cu));
            }
            static const int32_t tiles[3] = {0, 0, 1};
            q4a_mm g{};
            g.w.n_in    = K;
            g.w.n_out   = 512;
            g.tiles     = tiles;
            g.n_tiles   = 8;
            q4a_mm share = g;
            share.n_tiles  = 3;
            share.ks_tiles = 8;
            Q4T_CHECK(q4g_fitq_slices(share, cu) == q4g_fitq_slices(g, cu),
                      "3 of 8 tiles (K %d, %d CUs): ks %d, the step's %d", K, cu, q4g_fitq_slices(share, cu),
                      q4g_fitq_slices(g, cu));
        }
    }
}

Q4T_CASE(refusals) {
    q4t::rng r(0xf17c1004u);
    auto     o = make_mat(r, 4, 256, 256, 1, 1, false);
    std::vector<float> x(256), y(256);
    q4a_mm a{};
    a.w   = o->w;
    a.x   = x.data();
    a.ldx = 256;
    a.y   = y.data();
    a.ldy = 256;
    a.T   = 1;
    bool threw = false;
    try {
        a.w.n_out = 200;  // not whole blocks of 128 rows
        gpu_mm(a, 1);
    } catch (const q4::error &) {
        threw = true;
    }
    Q4T_CHECK(threw, "a view of 200 rows was not refused");
    a.w.n_out = 256;
    threw     = false;
    try {
        a.w.fq_slice = 3;  // a slice the descriptor does not have
        gpu_mm(a, 1);
    } catch (const q4::error &) {
        threw = true;
    }
    Q4T_CHECK(threw, "slice 3 of a one-slice matrix was not refused");
}

int main(int argc, char ** argv) { return q4t::run(argc, argv, "test_fitq (gpu)"); }
