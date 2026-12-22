// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// tests/qwen4moe/gpu/test_vision_gpu.cpp - the vision tower's GPU runner (gpu/q4g_vision.cu) under the CPU emulation.
// A small synthetic tower (random weights; F32, F16 and BF16 matrices; with and without ggml's roundings; with and
// without the optional vectors) goes through the runner and through a direct CPU reference written here, and:
//   compare   the rows agree with the reference within the float-noise bars of tests/qwen4moe/test_vision.cpp
//   repeat    the same job twice gives the same bytes
//   hash      an FNV-1a hash of one fixed case's rows is printed; every sub-group width (w16, w32, w64) must print the
//             same value (the canonical path's bits do not depend on the width)
//   refuse    a weight type the runner does not read, and a reserve larger than the device, make it say no with a
//             reason (the CPU tower then runs)
// Built by the generic rule of cmake/qwen4moe.cmake (q4_gpu_test_vision_gpu_w<W>, linked against q4_gpu_emu_w<W>:
// "vision_gpu" is in the list of linked tests there). Emulation only. Usage: run from the repository root.
//

#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_vision_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

using vecf = std::vector<float>;

struct rng {
    uint64_t s;

    float next() {  // uniform in [-1, 1)
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return ((float) ((s >> 40) & 0xFFFFFFu) / 16777216.0f - 0.5f) * 2.0f;
    }
};

// a matrix as stored (bytes) and as the GEMM sees it (vals: the stored values decoded to float)
struct mat {
    std::vector<uint8_t> bytes;
    vecf                 vals;
    int64_t              n_in = 0, n_out = 0;
    uint32_t             type = 0;

    q4::vision_gpu_mat view() const {
        q4::vision_gpu_mat m;
        m.data  = bytes.data();
        m.type  = type;
        m.n_in  = n_in;
        m.n_out = n_out;
        return m;
    }
};

mat make_mat(rng & r, uint32_t type, int64_t n_in, int64_t n_out, float scale) {
    mat m;
    m.type  = type;
    m.n_in  = n_in;
    m.n_out = n_out;
    m.vals.resize((size_t) (n_in * n_out));
    const size_t es = type == q4::T_F32 ? 4 : 2;
    m.bytes.resize(m.vals.size() * es);
    for (size_t i = 0; i < m.vals.size(); ++i) {
        const float v = r.next() * scale;
        if (type == q4::T_F32) {
            m.vals[i] = v;
            std::memcpy(m.bytes.data() + 4 * i, &v, 4);
        } else {
            const uint16_t h = type == q4::T_F16 ? q4::fp32_to_fp16(v) : q4::fp32_to_bf16(v);
            m.vals[i]        = type == q4::T_F16 ? q4::fp16_to_fp32(h) : q4::bf16_to_fp32(h);
            std::memcpy(m.bytes.data() + 2 * i, &h, 2);
        }
    }
    return m;
}

vecf make_vec(rng & r, int64_t n, float scale, float base = 0.0f) {
    vecf v((size_t) n);
    for (float & x : v) {
        x = base + r.next() * scale;
    }
    return v;
}

const float * ptr(const vecf & v) {
    return v.empty() ? nullptr : v.data();
}

// --- the reference: the CPU tower's operations, sums in double ------------------------------------------------------

// y (T rows of n_out) = x (T rows of n_in) times the rows of w; x rounded to BF16 first for a BF16 w when asked
void ref_lin(const mat & w, const float * x, int64_t T, float * y, bool round_bf16) {
    vecf xr(x, x + T * w.n_in);
    if (round_bf16 && w.type == q4::T_BF16) {
        for (float & v : xr) {
            v = q4::bf16_to_fp32(q4::fp32_to_bf16(v));
        }
    }
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t o = 0; o < w.n_out; ++o) {
            double s = 0.0;
            for (int64_t k = 0; k < w.n_in; ++k) {
                s += (double) xr[(size_t) (t * w.n_in + k)] * (double) w.vals[(size_t) (o * w.n_in + k)];
            }
            y[t * w.n_out + o] = (float) s;
        }
    }
}

void ref_bias(float * y, int64_t T, int64_t n, const vecf & b) {
    if (b.empty()) {
        return;
    }
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t i = 0; i < n; ++i) {
            y[t * n + i] = y[t * n + i] + b[(size_t) i];
        }
    }
}

void ref_ln(const float * x, float * y, int64_t T, int64_t n, float eps, const vecf & w, const vecf & b) {
    for (int64_t t = 0; t < T; ++t) {
        const float * xr = x + t * n;
        float *       yr = y + t * n;
        double        s  = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            s += xr[i];
        }
        const float mean = (float) s / (float) n;
        double      q    = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const float d = xr[i] - mean;
            q += (double) (d * d);
        }
        const float scale = 1.0f / std::sqrt((float) (q / (double) n) + eps);
        for (int64_t i = 0; i < n; ++i) {
            float v = (xr[i] - mean) * scale;
            if (!w.empty()) {
                v = v * w[(size_t) i];
            }
            if (!b.empty()) {
                v = v + b[(size_t) i];
            }
            yr[i] = v;
        }
    }
}

float ref_gelu(float x, const std::vector<uint16_t> * table) {
    if (table != nullptr) {
        if (x <= -10.0f) {
            return 0.0f;
        }
        return x < 10.0f ? q4::fp16_to_fp32((*table)[q4::fp32_to_fp16(x)]) : x;
    }
    const double z = 0.7978845608028654 * x * (1.0 + 0.044715 * (double) x * x);
    return (float) (0.5 * x * (1.0 + std::tanh(z)));
}

// --- the tower --------------------------------------------------------------------------------------------------------

struct tlayer {
    vecf ln1_w, ln1_b, qkv_b, o_b, ln2_w, ln2_b, up_b, down_b;
    mat  qkv, o, up, down;
};

struct tower {
    int64_t                E = 32, H = 2, D = 16, F = 64, K = 12, Hm = 128, O = 48;
    float                  eps = 1e-6f;
    vecf                   pw0, pw1, pb, pre_w, pre_b, post_w, post_b, mm0_b, mm2_b;
    std::vector<tlayer>    layers;
    mat                    mm0, mm2;
    std::vector<uint16_t>  table;  // empty: the formula
    bool                   round_bf16 = false;
};

std::vector<uint16_t> make_table() {  // any F16 table works: the runner and the reference read the same one
    std::vector<uint16_t> t(65536);
    for (uint32_t i = 0; i < 65536; ++i) {
        const float x = q4::fp16_to_fp32((uint16_t) i);
        t[i]          = q4::fp32_to_fp16(std::isfinite(x) ? ref_gelu(x, nullptr) : x);
    }
    return t;
}

tower make_tower(uint64_t seed, uint32_t wtype, bool rounding, bool all_vectors, int n_layer = 2) {
    rng   r{ seed };
    tower T;
    T.round_bf16 = rounding;
    if (rounding) {
        T.table = make_table();
    }
    const float ws = 0.25f;
    T.pw0          = make_vec(r, T.E * T.K, ws);
    T.pw1          = make_vec(r, T.E * T.K, ws);
    T.pb           = make_vec(r, T.E, 0.1f);
    if (all_vectors) {
        T.pre_w  = make_vec(r, T.E, 0.1f, 1.0f);
        T.pre_b  = make_vec(r, T.E, 0.1f);
        T.post_w = make_vec(r, T.E, 0.1f, 1.0f);
        T.post_b = make_vec(r, T.E, 0.1f);
        T.mm0_b  = make_vec(r, T.Hm, 0.1f);
        T.mm2_b  = make_vec(r, T.O, 0.1f);
    }
    for (int il = 0; il < n_layer; ++il) {
        tlayer L;
        L.ln1_w = make_vec(r, T.E, 0.1f, 1.0f);
        L.ln1_b = make_vec(r, T.E, 0.1f);
        L.ln2_w = make_vec(r, T.E, 0.1f, 1.0f);
        L.ln2_b = make_vec(r, T.E, 0.1f);
        L.qkv_b = make_vec(r, 3 * T.E, 0.1f);
        L.o_b   = make_vec(r, T.E, 0.1f);
        if (all_vectors) {
            L.up_b   = make_vec(r, T.F, 0.1f);
            L.down_b = make_vec(r, T.E, 0.1f);
        }
        L.qkv  = make_mat(r, wtype, T.E, 3 * T.E, ws);
        L.o    = make_mat(r, wtype, T.E, T.E, ws);
        L.up   = make_mat(r, wtype, T.E, T.F, ws);
        L.down = make_mat(r, wtype, T.F, T.E, ws);
        T.layers.push_back(L);
    }
    T.mm0 = make_mat(r, wtype, 4 * T.E, T.Hm, 0.1f);
    T.mm2 = make_mat(r, wtype, T.Hm, T.O, 0.1f);
    return T;
}

q4::vision_gpu_model model_of(const tower & T) {
    q4::vision_gpu_model m;
    m.E         = T.E;
    m.F         = T.F;
    m.n_head    = T.H;
    m.d_head    = T.D;
    m.K         = T.K;
    m.eps       = T.eps;
    m.patch_w0  = T.pw0.data();
    m.patch_w1  = T.pw1.data();
    m.patch_b   = T.pb.data();
    m.pre_ln_w  = ptr(T.pre_w);
    m.pre_ln_b  = ptr(T.pre_b);
    m.post_ln_w = ptr(T.post_w);
    m.post_ln_b = ptr(T.post_b);
    for (const tlayer & L : T.layers) {
        q4::vision_gpu_layer G;
        G.ln1_w  = ptr(L.ln1_w);
        G.ln1_b  = ptr(L.ln1_b);
        G.qkv_b  = ptr(L.qkv_b);
        G.o_b    = ptr(L.o_b);
        G.ln2_w  = ptr(L.ln2_w);
        G.ln2_b  = ptr(L.ln2_b);
        G.up_b   = ptr(L.up_b);
        G.down_b = ptr(L.down_b);
        G.qkv    = L.qkv.view();
        G.o      = L.o.view();
        G.up     = L.up.view();
        G.down   = L.down.view();
        m.layers.push_back(G);
    }
    m.mm0        = T.mm0.view();
    m.mm2        = T.mm2.view();
    m.mm0_b      = ptr(T.mm0_b);
    m.mm2_b      = ptr(T.mm2_b);
    m.gelu_table = T.table.empty() ? nullptr : T.table.data();
    m.round_bf16 = T.round_bf16;
    return m;
}

struct inputs {
    int64_t N = 0;
    vecf    cols0, cols1, pe, rope;
};

inputs make_inputs(uint64_t seed, const tower & T, int64_t N, bool frames) {
    rng    r{ seed };
    inputs in;
    in.N     = N;
    in.cols0 = make_vec(r, N * T.K, 1.0f);
    in.cols1 = frames ? make_vec(r, N * T.K, 1.0f) : in.cols0;
    in.pe    = make_vec(r, N * T.E, 0.2f);
    in.rope.resize((size_t) (N * T.D));
    for (int64_t t = 0; t < N; ++t) {
        for (int64_t i = 0; i < T.D / 2; ++i) {
            const double a                         = 3.0 * r.next();
            in.rope[(size_t) (t * T.D + 2 * i)]     = (float) std::cos(a);
            in.rope[(size_t) (t * T.D + 2 * i + 1)] = (float) std::sin(a);
        }
    }
    return in;
}

// the whole tower on the CPU: R = N / 4 rows of O
vecf ref_tower(const tower & T, const inputs & in) {
    const int64_t N = in.N, R = N / 4, E = T.E, D = T.D, H = T.H, F = T.F;
    vecf          cur((size_t) (N * E)), tmp((size_t) (N * E)), ln((size_t) (N * E)), att((size_t) (N * E));
    for (int64_t t = 0; t < N; ++t) {
        for (int64_t e = 0; e < E; ++e) {
            double a = 0.0, b = 0.0;
            for (int64_t k = 0; k < T.K; ++k) {
                a += (double) in.cols0[(size_t) (t * T.K + k)] * T.pw0[(size_t) (e * T.K + k)];
                b += (double) in.cols1[(size_t) (t * T.K + k)] * T.pw1[(size_t) (e * T.K + k)];
            }
            cur[(size_t) (t * E + e)] = (((float) a + (float) b) + T.pb[(size_t) e]) + in.pe[(size_t) (t * E + e)];
        }
    }
    if (!T.pre_w.empty() || !T.pre_b.empty()) {
        ref_ln(cur.data(), cur.data(), N, E, T.eps, T.pre_w, T.pre_b);
    }
    const float scale = 1.0f / std::sqrt((float) D);
    vecf        qkv((size_t) (N * 3 * E)), hid((size_t) (N * F)), p((size_t) N);
    for (const tlayer & L : T.layers) {
        ref_ln(cur.data(), ln.data(), N, E, T.eps, L.ln1_w, L.ln1_b);
        ref_lin(L.qkv, ln.data(), N, qkv.data(), T.round_bf16);
        ref_bias(qkv.data(), N, 3 * E, L.qkv_b);
        for (int64_t t = 0; t < N; ++t) {
            for (int64_t part = 0; part < 2; ++part) {
                for (int64_t h = 0; h < H; ++h) {
                    float * x = qkv.data() + t * 3 * E + part * E + h * D;
                    for (int64_t i = 0; i < D / 2; ++i) {
                        const float c = in.rope[(size_t) (t * D + 2 * i)], s = in.rope[(size_t) (t * D + 2 * i + 1)];
                        const float x0 = x[i], x1 = x[i + D / 2];
                        x[i]           = x0 * c - x1 * s;
                        x[i + D / 2]   = x0 * s + x1 * c;
                    }
                }
            }
        }
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t q = 0; q < N; ++q) {
                double mx = -1e300;
                for (int64_t k = 0; k < N; ++k) {
                    double s = 0.0;
                    for (int64_t d = 0; d < D; ++d) {
                        s += (double) qkv[(size_t) (q * 3 * E + h * D + d)] * qkv[(size_t) (k * 3 * E + E + h * D + d)];
                    }
                    p[(size_t) k] = (float) s * scale;
                    mx            = std::max(mx, (double) p[(size_t) k]);
                }
                double sum = 0.0;
                for (int64_t k = 0; k < N; ++k) {
                    p[(size_t) k] = (float) std::exp((double) p[(size_t) k] - mx);
                    sum += p[(size_t) k];
                }
                for (int64_t d = 0; d < D; ++d) {
                    double o = 0.0;
                    for (int64_t k = 0; k < N; ++k) {
                        o += (double) (p[(size_t) k] / (float) sum) * qkv[(size_t) (k * 3 * E + 2 * E + h * D + d)];
                    }
                    att[(size_t) (q * E + h * D + d)] = (float) o;
                }
            }
        }
        ref_lin(L.o, att.data(), N, tmp.data(), T.round_bf16);
        ref_bias(tmp.data(), N, E, L.o_b);
        for (size_t i = 0; i < cur.size(); ++i) {
            cur[i] = tmp[i] + cur[i];
        }
        ref_ln(cur.data(), ln.data(), N, E, T.eps, L.ln2_w, L.ln2_b);
        ref_lin(L.up, ln.data(), N, hid.data(), T.round_bf16);
        ref_bias(hid.data(), N, F, L.up_b);
        for (float & v : hid) {
            v = ref_gelu(v, T.table.empty() ? nullptr : &T.table);
        }
        ref_lin(L.down, hid.data(), N, tmp.data(), T.round_bf16);
        ref_bias(tmp.data(), N, E, L.down_b);
        for (size_t i = 0; i < cur.size(); ++i) {
            cur[i] = cur[i] + tmp[i];
        }
    }
    if (!T.post_w.empty() || !T.post_b.empty()) {
        ref_ln(cur.data(), cur.data(), N, E, T.eps, T.post_w, T.post_b);
    }
    vecf mh((size_t) (R * T.Hm)), out((size_t) (R * T.O));
    ref_lin(T.mm0, cur.data(), R, mh.data(), T.round_bf16);
    ref_bias(mh.data(), R, T.Hm, T.mm0_b);
    for (float & v : mh) {
        v = ref_gelu(v, T.table.empty() ? nullptr : &T.table);
    }
    ref_lin(T.mm2, mh.data(), R, out.data(), T.round_bf16);
    ref_bias(out.data(), R, T.O, T.mm2_b);
    return out;
}

bool run_gpu(const tower & T, const inputs & in, vecf & out, std::string & err, q4::vision_gpu_report & rep,
             uint64_t keep_free = 0) {
    const q4::vision_gpu_model m = model_of(T);
    q4::vision_gpu_job         job;
    job.N         = in.N;
    job.R         = in.N / 4;
    job.cols0     = in.cols0.data();
    job.cols1     = in.cols1.data();
    job.pe        = in.pe.data();
    job.rope      = in.rope.data();
    out.assign((size_t) (job.R * T.O), 0.0f);
    job.out       = out.data();
    job.keep_free = keep_free;
    return q4::vision_gpu()(m, job, -1, err, rep);
}

double rel_err(const vecf & ref, const vecf & got) {
    double mx = 0.0, md = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            return 1e30;
        }
        mx = std::max(mx, (double) std::fabs(ref[i]));
        md = std::max(md, (double) std::fabs((double) ref[i] - got[i]));
    }
    return md / (mx + 1e-30);
}

uint64_t fnv1a(const vecf & v) {
    uint64_t h = 1469598103934665603ull;
    const auto * b = reinterpret_cast<const uint8_t *>(v.data());
    for (size_t i = 0; i < v.size() * sizeof(float); ++i) {
        h = (h ^ b[i]) * 1099511628211ull;
    }
    return h;
}

}  // namespace

int main() {
    q4::register_vision_gpu();
    CHECK(q4::vision_gpu() != nullptr);
    if (q4::vision_gpu() == nullptr) {
        return 1;
    }
    int cases = 0;
    for (const uint32_t wt : { q4::T_F32, q4::T_F16, q4::T_BF16 }) {
        for (const bool rounding : { false, true }) {
            for (const bool all_vectors : { false, true }) {
                for (const int64_t N : { (int64_t) 16, (int64_t) 64, (int64_t) 144 }) {
                    const tower  T  = make_tower(11 + wt, wt, rounding, all_vectors);
                    const inputs in = make_inputs(23 + (uint64_t) N, T, N, N == 64);
                    const vecf   rf = ref_tower(T, in);
                    vecf         a, b;
                    std::string  err;
                    q4::vision_gpu_report rep;
                    const bool ok = run_gpu(T, in, a, err, rep);
                    CHECK(ok);
                    if (!ok) {
                        std::fprintf(stderr, "runner said no: %s\n", err.c_str());
                        continue;
                    }
                    CHECK(rep.gemm == "canonical");  // the emulation has no tensor cores
                    const double bar = !rounding ? 1e-4 : (wt == q4::T_BF16 ? 2e-2 : 2e-3);
                    const double d   = rel_err(rf, a);
                    if (!(d < bar)) {
                        std::fprintf(stderr, "FAIL wtype %u rounding %d vectors %d N %lld: rel %.3g (bar %.0e)\n",
                                     (unsigned) wt, (int) rounding, (int) all_vectors, (long long) N, d, bar);
                        ++g_fail;
                    }
                    CHECK(run_gpu(T, in, b, err, rep));
                    CHECK(a == b);  // the same bytes again
                    ++cases;
                }
            }
        }
    }
    // the hash every width must print alike
    {
        const tower  T  = make_tower(7, q4::T_F16, true, true);
        const inputs in = make_inputs(9, T, 144, true);
        vecf         a;
        std::string  err;
        q4::vision_gpu_report rep;
        CHECK(run_gpu(T, in, a, err, rep));
        std::printf("vision_gpu: hash %016llx (must be the same at every sub-group width)\n",
                    (unsigned long long) fnv1a(a));
    }
    // refusals: a reserve larger than the device, and a weight type the runner does not read
    {
        const tower  T  = make_tower(5, q4::T_F32, false, true);
        const inputs in = make_inputs(6, T, 16, false);
        vecf         a;
        std::string  err;
        q4::vision_gpu_report rep;
        CHECK(!run_gpu(T, in, a, err, rep, UINT64_MAX));
        CHECK(err.find("too little free VRAM") != std::string::npos);
        tower bad = T;
        bad.layers[0].qkv.type = q4::T_Q8_0;
        err.clear();
        CHECK(!run_gpu(bad, in, a, err, rep));
        CHECK(err.find("weight type") != std::string::npos);
    }
    // A STOP between blocks must abort, not silently finish or trigger CPU retry.
    {
        const tower T = make_tower(5, q4::T_F32, false, true);
        const inputs in = make_inputs(6, T, 16, false);
        const auto m = model_of(T);
        vecf out((size_t) (in.N / 4 * T.O), -123.0f);
        int checks = 0;
        std::function<bool()> stop = [&]() { return ++checks >= 2; };
        q4::vision_gpu_job job;
        job.N = in.N; job.R = in.N / 4;
        job.cols0 = in.cols0.data(); job.cols1 = in.cols1.data();
        job.pe = in.pe.data(); job.rope = in.rope.data(); job.out = out.data();
        job.cancel = &stop;
        std::string err;
        q4::vision_gpu_report report;
        CHECK(!q4::vision_gpu()(m, job, -1, err, report));
        CHECK(report.stopped && checks == 2);
        CHECK(std::all_of(out.begin(), out.end(), [](float x) { return x == -123.0f; }));
    }
    std::printf("vision_gpu: %d cases\n", cases);
    if (g_fail != 0) {
        std::fprintf(stderr, "test_vision_gpu: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_vision_gpu: all checks passed\n");
    return 0;
}
