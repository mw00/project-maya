// tests/hy4_rows_test.cu - the gate of --parallel N's packed step (several requests' rows in ONE token window): is row t
// of a window the same, bit for bit, as that row run alone, whatever the other rows are?  The other rows here are drawn
// on their own (other requests: other inputs, other experts), not the next tokens of the same text.
//
// What hy4_experts_test shows already, and is not repeated here: ds4_iq's dense GEMV (iq::mv) a column alone against a
// window's 4 / 16 (mv_columns, mv_windows, mv_heads_windows), the one-column forms on against off (mv1_forms), the routed
// experts on the GPU in the token form (a plan) against the window form (grouped entries), Maya's types.
// What this test adds, at EVERY width 1 to 16 (a packed step takes any) and with few experts (rows of other requests
// share them):
//   1. the CPU lane (hy4::cpu_experts): a window's tokens in one call against each token alone, the expert types of
//      Maya's sizes, 1 to 16 tokens, few experts (so that rows of different requests share an expert)
//   2. the token path's kernels that work row by row: q8_rows, rmsnorm, moe_sum, engram_rows, gemv_f32w, gemv_bf16w
//   3. the routed experts on the GPU (window form against each token in the token form), the types of Maya's sizes
//   4. the dense GEMV (iq::mv), every width against each column alone
// Every output bit is compared.  Prints the count of differing values per case and fails on any.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../src/ds4/ds4_iq.cuh"
#include "../src/hy4/hy4_kernels.cuh"
#include "../src/hy4/hy4_lane.hpp"

namespace iq = maya::ds4::gguf::iq;

namespace {

int fails = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++fails;                                                              \
        }                                                                         \
    } while (0)
#define CU(x) CHECK((x) == cudaSuccess)

uint16_t f2h(float f) {
    __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
// (as hy4_experts_test: ggml's Q8_0 reference, and random K / IQ blocks with small scales)
void quant_q8_0(const float* x, int k, uint8_t* out) {
    for (int b = 0; b < k / 32; ++b) {
        float am = 0;
        for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[b * 32 + i]));
        const float d = am / 127.0f, id = d ? 1.0f / d : 0.0f;
        const uint16_t dh = f2h(d);
        std::memcpy(out + b * 34, &dh, 2);
        for (int i = 0; i < 32; ++i) out[b * 34 + 2 + i] = (uint8_t) (int8_t) std::lround(x[b * 32 + i] * id);
    }
}
void random_row(int type, int k, uint8_t* out, std::mt19937& rng) {
    if (type == iq::kQ8_0) {
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<float> x((size_t) k);
        for (float& v : x) v = nd(rng);
        quant_q8_0(x.data(), k, out);
        return;
    }
    const int bb = iq::block_bytes(type);
    std::uniform_int_distribution<int> byte(0, 255);
    for (int b = 0; b < k / 256; ++b) {
        uint8_t* p = out + (size_t) b * bb;
        for (int i = 0; i < bb; ++i) p[i] = (uint8_t) byte(rng);
        const uint16_t d = f2h(0.002f), dm = f2h(0.001f);
        if (type == iq::kQ4_K || type == iq::kQ5_K) {
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
        } else if (type == iq::kQ6_K) {
            std::memcpy(p + bb - 2, &d, 2);
        } else {
            std::memcpy(p, &d, 2);
        }
    }
}
size_t differ(const float* a, const float* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, 4) != 0;
    return d;
}
size_t finite(const float* a, size_t n) {
    size_t f = 0;
    for (size_t i = 0; i < n; ++i) f += std::isfinite(a[i]) && a[i] != 0.0f;
    return f;
}

// 1. the CPU lane: a window of T tokens (each its own random row and nu random experts of n_exp) in one call, against
//    each token alone (T 1).  Few experts, so that tokens share them as rows of different requests would
void lane_case(int tg, int td, int T, int threads, std::mt19937& rng) {
    const int E = 1024, F = 512, n_exp = 12, nu = 6;
    const size_t gr = iq::row_bytes(tg, E), dr = iq::row_bytes(td, F);
    std::vector<uint8_t> hg((size_t) n_exp * F * gr), hu(hg.size()), hd((size_t) n_exp * E * dr);
    for (int r = 0; r < n_exp * F; ++r) {
        random_row(tg, E, hg.data() + (size_t) r * gr, rng);
        random_row(tg, E, hu.data() + (size_t) r * gr, rng);
    }
    for (int r = 0; r < n_exp * E; ++r) random_row(td, F, hd.data() + (size_t) r * dr, rng);
    hy4::CpuExperts cx;
    std::string err;
    if (!cx.init(tg, td, E, F, err)) {
        std::printf("  CPU lane %s/%s: not on this CPU (%s), skipped\n", iq::name(tg), iq::name(td), err.c_str());
        return;
    }
    cx.gate = hg.data();
    cx.up = hu.data();
    cx.down = hd.data();
    cx.g_stride = (size_t) F * gr;
    cx.d_stride = (size_t) E * dr;
    cx.limit = 7.0f;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> uw(0.05f, 0.4f);
    std::vector<float> x((size_t) T * E);
    for (float& v : x) v = nd(rng);
    std::vector<hy4::CpuEntry> all;
    std::vector<std::vector<hy4::CpuEntry>> own((size_t) T);
    for (int t = 0; t < T; ++t) {
        std::vector<int> ids(n_exp);
        for (int e = 0; e < n_exp; ++e) ids[(size_t) e] = e;
        std::shuffle(ids.begin(), ids.end(), rng);
        for (int j = 0; j < nu; ++j) {
            const float w = uw(rng);
            all.push_back({t, ids[(size_t) j], w});
            own[(size_t) t].push_back({0, ids[(size_t) j], w});
        }
    }
    static hy4::Lane* lanes[64] = {};
    if (!lanes[threads]) lanes[threads] = new hy4::Lane(threads);
    hy4::Lane& lane = *lanes[threads];
    std::vector<float> win((size_t) T * E), one((size_t) E);
    hy4::cpu_experts(lane, cx, all, x.data(), T, win.data());
    size_t diff = 0, fin = finite(win.data(), win.size());
    for (int t = 0; t < T; ++t) {
        hy4::cpu_experts(lane, cx, own[(size_t) t], x.data() + (size_t) t * E, 1, one.data());
        diff += differ(win.data() + (size_t) t * E, one.data(), (size_t) E);
    }
    std::printf("  CPU lane %s/%s, %2d tokens, %d threads: %zu of %zu values differ from each token alone (%zu nonzero)\n",
                iq::name(tg), iq::name(td), T, lane.threads() + 1, diff, win.size(), fin);
    CHECK(diff == 0);
    CHECK(fin > win.size() / 2);   // (a case of zeros would show nothing)
    if (tg == iq::kIQ2_XXS && T == 8 && threads == 7) {   // planted fault: token 0 alone with one bit of its input flipped
        std::vector<float> x0(x.begin(), x.begin() + E);
        uint32_t u;
        std::memcpy(&u, &x0[3], 4);
        u ^= 1u << 20;
        std::memcpy(&x0[3], &u, 4);
        hy4::cpu_experts(lane, cx, own[0], x0.data(), 1, one.data());
        const size_t d = differ(win.data(), one.data(), (size_t) E);
        std::printf("  planted fault, CPU lane, one input bit flipped (row 0): %zu of %d values differ - %s\n", d, E,
                    d > 0 ? "found" : "NOT FOUND");
        CHECK(d > 0);
    }
}

// 3. the routed experts on the GPU: a window of T tokens (the window form: grouped entries) against each token alone
//    (the token form: a plan), few experts so that the tokens share them, every T up to 16
void experts_case(int tg, int td, int T, std::mt19937& rng) {
    const int E = 1024, F = 512, n_exp = 12, nu = 8;
    const float limit = 10.0f;
    const size_t gb = iq::row_bytes(tg, E) * F, db = iq::row_bytes(td, F) * E;
    auto al = [](size_t b) { return (b + 255) / 256 * 256; };
    const size_t tr[3] = {0, al(gb), 2 * al(gb)}, blob = al(2 * al(gb) + db);
    std::vector<uint8_t> host(blob * n_exp);
    for (int e = 0; e < n_exp; ++e)
        for (int role = 0; role < 3; ++role) {
            const int type = role < 2 ? tg : td, k = role < 2 ? E : F, n = role < 2 ? F : E;
            for (int r = 0; r < n; ++r)
                random_row(type, k, host.data() + (size_t) e * blob + tr[role] + (size_t) r * iq::row_bytes(type, k), rng);
        }
    std::vector<float> x((size_t) T * E), w((size_t) T * nu);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    for (float& v : x) v = nx(rng);
    std::vector<int> ids((size_t) T * nu);
    for (int t = 0; t < T; ++t) {
        std::vector<int> p(n_exp);
        for (int e = 0; e < n_exp; ++e) p[(size_t) e] = e;
        std::shuffle(p.begin(), p.end(), rng);
        for (int j = 0; j < nu; ++j) ids[(size_t) t * nu + j] = p[(size_t) j], w[(size_t) t * nu + j] = 0.1f + 0.05f * j;
    }
    cudaStream_t s;
    CU(cudaStreamCreate(&s));
    uint8_t* dw;
    float *dx, *dh, *dpart, *dw_, *dout, *dd, *dd2, *dhd;
    int8_t *dq, *dq2, *dhq;
    int* dids;
    unsigned long long *plan, *gp;
    int *gs, *ge, *ng;
    CU(cudaMalloc(&dw, host.size()));
    CU(cudaMalloc(&dx, sizeof(float) * T * E));
    CU(cudaMalloc(&dh, sizeof(float) * 16 * T * F));
    CU(cudaMalloc(&dpart, sizeof(float) * 16 * T * E));
    CU(cudaMalloc(&dw_, sizeof(float) * T * nu));
    CU(cudaMalloc(&dout, sizeof(float) * T * E));
    CU(cudaMalloc(&dq, T * E));
    CU(cudaMalloc(&dq2, 2 * T * E));
    CU(cudaMalloc(&dhq, 16 * T * F));
    CU(cudaMalloc(&dd, sizeof(float) * T * E / 32));
    CU(cudaMalloc(&dd2, sizeof(float) * 2 * T * E / 32));
    CU(cudaMalloc(&dhd, sizeof(float) * 16 * T * F / 32));
    CU(cudaMalloc(&dids, sizeof(int) * T * nu));
    CU(cudaMalloc(&plan, sizeof(unsigned long long) * 16));
    CU(cudaMalloc(&gp, sizeof(unsigned long long) * (16 * T + 1)));
    CU(cudaMalloc(&gs, sizeof(int) * (16 * T + 2)));
    CU(cudaMalloc(&ge, sizeof(int) * 16 * T));
    CU(cudaMalloc(&ng, sizeof(int)));
    CU(cudaMemcpy(dw, host.data(), host.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dx, x.data(), sizeof(float) * T * E, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dids, ids.data(), sizeof(int) * T * nu, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dw_, w.data(), sizeof(float) * T * nu, cudaMemcpyHostToDevice));
    hy4::k::q8_rows(dx, E, T, E, dq, dd, s);
    iq::Args a;
    a.tr[0] = tr[0];
    a.tr[1] = tr[1];
    a.tr[2] = tr[2];
    a.n_embd = E;
    a.n_ff = F;
    a.limit = limit;
    a.h = dh;
    a.part = dpart;
    a.tg = tg;
    a.td = td;
    a.act = iq::kActSwiglu;
    // the window (as the engine's routed_token: T 1 the plan form)
    {
        iq::Args b = a;
        if (T == 1) {
            hy4::k::plan_experts(dids, nu, dw, blob, plan, s);
            b.plan_ptr = plan;
            b.xq = dq;
            b.xd = dd;
            CHECK(iq::gate_up(b, nu, 1, s));
            hy4::k::q8_rows(dh, F, nu, F, dhq, dhd, s);
        } else {
            hy4::k::dup_rows_q8(dq, dd, T, E, dq2, dd2, s);
            hy4::k::group_experts(dids, T, nu, n_exp, dw, blob, gp, gs, ge, ng, s);
            b.grp_ptr = gp;
            b.grp_start = gs;
            b.grp_ent = ge;
            b.n_groups = ng;
            b.xq = dq2;
            b.xd = dd2;
            CHECK(iq::gate_up(b, std::min(nu * T, n_exp), T, s));
            hy4::k::q8_rows(dh, F, 16 * T, F, dhq, dhd, s);
        }
        b.hq = dhq;
        b.hd = dhd;
        CHECK(iq::down(b, T == 1 ? nu : std::min(nu * T, n_exp), T == 1 ? 1 : T, s));
        hy4::k::moe_sum(dpart, T, nu, E, dw_, dout, s);   // (its bool: whether it wrote int8 rows too, none asked here)
    }
    std::vector<float> win((size_t) T * E), one((size_t) E);
    CU(cudaMemcpy(win.data(), dout, sizeof(float) * T * E, cudaMemcpyDeviceToHost));
    // token t alone through the token form: its picks (device), its int8 input row, into `one`
    auto alone = [&](const int* d_ids, const int8_t* xq, const float* xd, int t) {
        iq::Args b = a;
        hy4::k::plan_experts(d_ids, nu, dw, blob, plan, s);
        b.plan_ptr = plan;
        b.xq = xq;
        b.xd = xd;
        CHECK(iq::gate_up(b, nu, 1, s));
        hy4::k::q8_rows(dh, F, nu, F, dhq, dhd, s);
        b.hq = dhq;
        b.hd = dhd;
        CHECK(iq::down(b, nu, 1, s));
        hy4::k::moe_sum(dpart, 1, nu, E, dw_ + (size_t) t * nu, dout, s);
        CU(cudaMemcpy(one.data(), dout, sizeof(float) * E, cudaMemcpyDeviceToHost));
    };
    size_t diff = 0;
    for (int t = 0; t < T; ++t) {
        alone(dids + (size_t) t * nu, dq + (size_t) t * E, dd + (size_t) t * E / 32, t);
        diff += differ(win.data() + (size_t) t * E, one.data(), (size_t) E);
    }
    std::printf("  GPU experts %s/%s, %2d tokens: %zu of %zu values differ from each token alone (%zu nonzero)\n",
                iq::name(tg), iq::name(td), T, diff, win.size(), finite(win.data(), win.size()));
    CHECK(diff == 0);
    CHECK(finite(win.data(), win.size()) > win.size() / 2);
    // Planted faults (once, IQ2_XXS at 4 tokens): the comparison above must SEE a row that is not its own.  Each one has
    // to give differing values, else the test cannot fail and says nothing
    if (tg == iq::kIQ2_XXS && T == 4) {
        auto planted = [&](const char* what, int t) {
            const size_t d = differ(win.data() + (size_t) t * E, one.data(), (size_t) E);
            std::printf("  planted fault, %s (row %d): %zu of %d values differ - %s\n", what, t, d, E,
                        d > 0 ? "found" : "NOT FOUND");
            CHECK(d > 0);
        };
        // (1) row 1 alone with one expert swapped for one it did not pick
        {
            std::vector<int> sw(ids.begin() + nu, ids.begin() + 2 * nu);
            for (int e = 0; e < n_exp; ++e)
                if (std::find(sw.begin(), sw.end(), e) == sw.end()) {
                    sw[(size_t) nu - 1] = e;
                    break;
                }
            int* d_sw;
            CU(cudaMalloc(&d_sw, sizeof(int) * nu));
            CU(cudaMemcpy(d_sw, sw.data(), sizeof(int) * nu, cudaMemcpyHostToDevice));
            alone(d_sw, dq + (size_t) E, dd + (size_t) E / 32, 1);
            planted("one expert swapped", 1);
            cudaFree(d_sw);
        }
        // (2) row 2 alone with one bit of its int8 input flipped (value 5, lowest bit)
        {
            int8_t* d_q;
            CU(cudaMalloc(&d_q, E));
            CU(cudaMemcpy(d_q, dq + (size_t) 2 * E, E, cudaMemcpyDeviceToDevice));
            int8_t v;
            CU(cudaMemcpy(&v, d_q + 5, 1, cudaMemcpyDeviceToHost));
            v = (int8_t) (v ^ 1);
            CU(cudaMemcpy(d_q + 5, &v, 1, cudaMemcpyHostToDevice));
            alone(dids + (size_t) 2 * nu, d_q, dd + (size_t) 2 * E / 32, 2);
            planted("one input bit flipped", 2);
            cudaFree(d_q);
        }
        // (3) row 3 by another kernel: the same experts on the CPU lane (its own int8 rows of x: other bits, rel ~1e-2)
        {
            hy4::CpuExperts cx;
            std::string err;
            if (cx.init(tg, td, E, F, err)) {
                cx.gate = host.data() + tr[0];
                cx.up = host.data() + tr[1];
                cx.down = host.data() + tr[2];
                cx.step = blob;
                cx.limit = limit;
                std::vector<hy4::CpuEntry> ent;
                for (int j = 0; j < nu; ++j) ent.push_back({0, ids[(size_t) 3 * nu + j], w[(size_t) 3 * nu + j]});
                static hy4::Lane lane(7);
                hy4::cpu_experts(lane, cx, ent, x.data() + (size_t) 3 * E, 1, one.data());
                planted("the row by another kernel (the CPU lane)", 3);
            } else {
                std::printf("  planted fault, another kernel: no CPU lane here (%s), skipped\n", err.c_str());
            }
        }
    }
    for (void* p : {(void*) dw, (void*) dx, (void*) dh, (void*) dpart, (void*) dw_, (void*) dout, (void*) dd, (void*) dd2,
                    (void*) dhd, (void*) dq, (void*) dq2, (void*) dhq, (void*) dids, (void*) plan, (void*) gp, (void*) gs,
                    (void*) ge, (void*) ng})
        cudaFree(p);
    cudaStreamDestroy(s);
}

// 4. the dense GEMV (iq::mv, the engine's mm on the token path): T columns, each its own input, against each alone
void dense_case(int type, int T, std::mt19937& rng) {
    const int K = 2048, N = 1024;
    const size_t rb = iq::row_bytes(type, K);
    std::vector<uint8_t> hw((size_t) N * rb);
    for (int r = 0; r < N; ++r) random_row(type, K, hw.data() + (size_t) r * rb, rng);
    std::vector<float> x((size_t) T * K);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    for (float& v : x) v = nx(rng);
    uint8_t* dw;
    float *dx, *dy, *dd;
    int8_t* dq;
    CU(cudaMalloc(&dw, hw.size()));
    CU(cudaMalloc(&dx, sizeof(float) * T * K));
    CU(cudaMalloc(&dy, sizeof(float) * T * N));
    CU(cudaMalloc(&dq, T * K));
    CU(cudaMalloc(&dd, sizeof(float) * T * K / 32));
    CU(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dx, x.data(), sizeof(float) * T * K, cudaMemcpyHostToDevice));
    hy4::k::q8_rows(dx, K, T, K, dq, dd, nullptr);
    auto run = [&](int c0, int nc) {
        iq::MvJob j;
        j.w = dw;
        j.ld = rb;
        j.type = type;
        j.k = K;
        j.n = N;
        j.ncol = nc;
        j.xq = dq + (size_t) c0 * K;
        j.xd = dd + (size_t) c0 * K / 32;
        j.y = dy;
        j.ycs = N;
        CHECK(iq::mv(&j, 1, nullptr));
    };
    std::vector<float> win((size_t) T * N), one((size_t) N);
    run(0, T);
    CU(cudaMemcpy(win.data(), dy, sizeof(float) * T * N, cudaMemcpyDeviceToHost));
    size_t diff = 0;
    for (int t = 0; t < T; ++t) {
        run(t, 1);
        CU(cudaMemcpy(one.data(), dy, sizeof(float) * N, cudaMemcpyDeviceToHost));
        diff += differ(win.data() + (size_t) t * N, one.data(), (size_t) N);
    }
    std::printf("  dense GEMV %-8s %2d columns: %zu of %zu values differ from each column alone (%zu nonzero)\n",
                iq::name(type), T, diff, win.size(), finite(win.data(), win.size()));
    CHECK(diff == 0);
    CHECK(finite(win.data(), win.size()) > win.size() / 2);
    for (void* p : {(void*) dw, (void*) dx, (void*) dy, (void*) dq, (void*) dd}) cudaFree(p);
}

// 5. mm_heads on the token path (hy4_model.cu, the v_b heads): with T 1 the engine times both forms and keeps the faster
//    (mv_heads in one launch, or mv's jobs 8 heads a launch), with T > 1 it takes the jobs.  A request alone (T 1) may
//    so take mv_heads and the same request in a Rows the jobs: each column of the jobs at T against the column alone
//    through mv_heads AND through the jobs
void heads_case(int type, int T, std::mt19937& rng) {
    const int H = 16, K = 512, N = 256;
    const size_t rb = iq::row_bytes(type, K);
    std::vector<uint8_t> hw((size_t) H * N * rb);
    for (int r = 0; r < H * N; ++r) random_row(type, K, hw.data() + (size_t) r * rb, rng);
    std::vector<float> x((size_t) T * H * K);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    for (float& v : x) v = nx(rng);
    uint8_t* dw;
    float *dx, *dy, *dd;
    int8_t* dq;
    CU(cudaMalloc(&dw, hw.size()));
    CU(cudaMalloc(&dx, sizeof(float) * x.size()));
    CU(cudaMalloc(&dy, sizeof(float) * T * H * N));
    CU(cudaMalloc(&dq, (size_t) T * H * K));
    CU(cudaMalloc(&dd, sizeof(float) * T * H * K / 32));
    CU(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dx, x.data(), sizeof(float) * x.size(), cudaMemcpyHostToDevice));
    // (as mm_heads: x [T][H][K] -> int8 rows head by head, row h T + t; y[t][h][N]: ldyt H N, ldyh N)
    auto jobs = [&](const float* xs, int nc) {
        hy4::k::q8_heads(xs, (size_t) H * K, K, nc, H, K, dq, dd, nullptr);
        std::vector<iq::MvJob> js((size_t) H);
        for (int h = 0; h < H; ++h) {
            iq::MvJob& j = js[(size_t) h];
            j.w = dw + (size_t) h * N * rb;
            j.ld = rb;
            j.type = type;
            j.k = K;
            j.n = N;
            j.ncol = nc;
            j.xq = dq + (size_t) h * nc * K;
            j.xd = dd + (size_t) h * nc * K / 32;
            j.y = dy + (size_t) h * N;
            j.ycs = (size_t) H * N;
        }
        CHECK(iq::mv(js.data(), H, nullptr));
    };
    auto one = [&](const float* xs) {
        hy4::k::q8_heads(xs, (size_t) H * K, K, 1, H, K, dq, dd, nullptr);
        iq::MvJob j;
        j.w = dw;
        j.ld = rb;
        j.type = type;
        j.k = K;
        j.n = N;
        j.ncol = 1;
        j.xq = dq;
        j.xd = dd;
        j.y = dy;
        j.ycs = (size_t) H * N;
        CHECK(iq::mv_heads(j, H, (size_t) N * rb, (size_t) K, (size_t) K / 32, (size_t) N, nullptr));
    };
    std::vector<float> win((size_t) T * H * N), a1((size_t) H * N);
    jobs(dx, T);
    CU(cudaMemcpy(win.data(), dy, sizeof(float) * win.size(), cudaMemcpyDeviceToHost));
    size_t d_heads = 0, d_jobs = 0;
    for (int t = 0; t < T; ++t) {
        one(dx + (size_t) t * H * K);
        CU(cudaMemcpy(a1.data(), dy, sizeof(float) * a1.size(), cudaMemcpyDeviceToHost));
        d_heads += differ(win.data() + (size_t) t * H * N, a1.data(), a1.size());
        jobs(dx + (size_t) t * H * K, 1);
        CU(cudaMemcpy(a1.data(), dy, sizeof(float) * a1.size(), cudaMemcpyDeviceToHost));
        d_jobs += differ(win.data() + (size_t) t * H * N, a1.data(), a1.size());
    }
    std::printf("  heads %-8s %2d columns (jobs): %zu / %zu of %zu values differ from each column alone through mv_heads / "
                "the jobs (%zu nonzero)\n", iq::name(type), T, d_heads, d_jobs, win.size(),
                finite(win.data(), win.size()));
    CHECK(d_heads == 0 && d_jobs == 0);
    CHECK(finite(win.data(), win.size()) > win.size() / 2);
    for (void* p : {(void*) dw, (void*) dx, (void*) dy, (void*) dq, (void*) dd}) cudaFree(p);
}

// 2. the row kernels: rows [0, T) in one launch against each row alone
template <typename Run>
void rows_case(const char* what, int T, size_t in_n, size_t out_n, Run run, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t) T * in_n);
    for (float& v : hx) v = nd(rng);
    float *dx, *dy;
    CU(cudaMalloc(&dx, sizeof(float) * hx.size()));
    CU(cudaMalloc(&dy, sizeof(float) * T * out_n));
    CU(cudaMemcpy(dx, hx.data(), sizeof(float) * hx.size(), cudaMemcpyHostToDevice));
    std::vector<float> win((size_t) T * out_n), one(out_n);
    CU(cudaMemset(dy, 0, sizeof(float) * T * out_n));
    run(dx, T, dy);
    CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(win.data(), dy, sizeof(float) * win.size(), cudaMemcpyDeviceToHost));
    size_t diff = 0;
    for (int t = 0; t < T; ++t) {
        CU(cudaMemset(dy, 0, sizeof(float) * out_n));
        run(dx + (size_t) t * in_n, 1, dy);
        CU(cudaDeviceSynchronize());
        CU(cudaMemcpy(one.data(), dy, sizeof(float) * out_n, cudaMemcpyDeviceToHost));
        diff += differ(win.data() + (size_t) t * out_n, one.data(), out_n);
    }
    std::printf("  %-34s %2d rows: %zu of %zu values differ from each row alone (%zu nonzero)\n", what, T, diff, win.size(),
                finite(win.data(), win.size()));
    CHECK(diff == 0);
    CHECK(finite(win.data(), win.size()) > win.size() / 2);
    cudaFree(dx);
    cudaFree(dy);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // (its lines whole beside a failure on stderr)
    std::mt19937 rng(11);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        std::printf("hy4_rows_test: no GPU, skipped\n");
        return 0;
    }
    cudaStream_t s = nullptr;
    // 1. the CPU lane, the expert types of Maya's sizes (gate = up, and the Q6_K down of the K-quants)
    const int lt[][2] = {{iq::kIQ2_XXS, iq::kIQ2_XXS}, {iq::kIQ3_XXS, iq::kIQ3_XXS}, {iq::kIQ4_XS, iq::kIQ4_XS},
                         {iq::kQ4_K, iq::kQ6_K}, {iq::kQ5_K, iq::kQ5_K}, {iq::kQ8_0, iq::kQ8_0}};
    for (const auto& tt : lt)
        for (int T : {2, 3, 5, 8, 9, 16}) lane_case(tt[0], tt[1], T, 7, rng);
    for (int T : {4, 16}) lane_case(iq::kIQ2_XXS, iq::kIQ2_XXS, T, 15, rng);   // (the engine's 16 lane threads)
    // 3. the GPU experts, every width of a window; 4. the dense GEMV, every width
    {
        const int et[][2] = {{iq::kIQ2_XXS, iq::kIQ2_XXS}, {iq::kIQ3_XXS, iq::kIQ3_XXS}, {iq::kIQ4_XS, iq::kIQ4_XS},
                             {iq::kQ4_K, iq::kQ6_K}, {iq::kQ5_K, iq::kQ5_K}, {iq::kQ8_0, iq::kQ8_0}};
        for (const auto& tt : et)
            for (int T = 1; T <= 16; ++T) experts_case(tt[0], tt[1], T, rng);
        for (int ty : {iq::kQ8_0, iq::kQ6_K, iq::kQ4_K, iq::kQ5_K, iq::kIQ2_XXS, iq::kIQ3_XXS, iq::kIQ4_XS})
            if (iq::mv_supported(ty))
                for (int T = 1; T <= 16; ++T) dense_case(ty, T, rng);
        for (int ty : {iq::kQ8_0, iq::kQ6_K})
            for (int T = 1; T <= 16; ++T) heads_case(ty, T, rng);
    }
    // 2. the row kernels
    const int K = 1024, N = 384;
    int8_t* q;
    float *qd, *w, *lk;
    CU(cudaMalloc(&q, (size_t) 16 * K));
    CU(cudaMalloc(&qd, sizeof(float) * 16 * K / 32));
    CU(cudaMalloc(&w, sizeof(float) * K * N));
    CU(cudaMalloc(&lk, sizeof(float) * 4096));
    {
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<float> hw((size_t) K * N);
        for (float& v : hw) v = nd(rng);
        CU(cudaMemcpy(w, hw.data(), sizeof(float) * hw.size(), cudaMemcpyHostToDevice));
        std::vector<float> hl(4096);
        for (float& v : hl) v = 1.0f + nd(rng);
        CU(cudaMemcpy(lk, hl.data(), sizeof(float) * hl.size(), cudaMemcpyHostToDevice));
    }
    uint16_t* wb;
    CU(cudaMalloc(&wb, sizeof(uint16_t) * K * N));
    {
        std::vector<float> hw((size_t) K * N);
        CU(cudaMemcpy(hw.data(), w, sizeof(float) * hw.size(), cudaMemcpyDeviceToHost));
        std::vector<uint16_t> hb(hw.size());
        for (size_t i = 0; i < hw.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &hw[i], 4);
            hb[i] = (uint16_t) (u >> 16);
        }
        CU(cudaMemcpy(wb, hb.data(), sizeof(uint16_t) * hb.size(), cudaMemcpyHostToDevice));
    }
    for (int T : {2, 3, 8, 16}) {
        // q8_rows: the int8 rows and their scales, as floats for the comparison
        rows_case("q8_rows (int8 values and scales)", T, K, K + K / 32, [&](const float* x, int n, float* y) {
            hy4::k::q8_rows(x, K, n, K, q, qd, s);
            std::vector<int8_t> hq((size_t) n * K);
            std::vector<float> hd((size_t) n * K / 32), hy((size_t) n * (K + K / 32));
            cudaMemcpyAsync(hq.data(), q, hq.size(), cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(hd.data(), qd, sizeof(float) * hd.size(), cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            for (int r = 0; r < n; ++r) {
                for (int i = 0; i < K; ++i) hy[(size_t) r * (K + K / 32) + i] = hq[(size_t) r * K + i];
                for (int i = 0; i < K / 32; ++i) hy[(size_t) r * (K + K / 32) + K + i] = hd[(size_t) r * K / 32 + i];
            }
            cudaMemcpy(y, hy.data(), sizeof(float) * hy.size(), cudaMemcpyHostToDevice);
        }, rng);
        // the experts' input (routed_token): T 1 q8_rows of the latent, T > 1 q8_rows_dup (each row twice): rows 2 t and
        // 2 t + 1 of the window against q8_rows of row t alone
        {
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> hx((size_t) T * K);
            for (float& v : hx) v = nd(rng);
            float *dx, *d2, *d1;
            int8_t *q2, *q1;
            CU(cudaMalloc(&dx, sizeof(float) * hx.size()));
            CU(cudaMalloc(&d2, sizeof(float) * 2 * T * K / 32));
            CU(cudaMalloc(&d1, sizeof(float) * K / 32));
            CU(cudaMalloc(&q2, (size_t) 2 * T * K));
            CU(cudaMalloc(&q1, (size_t) K));
            CU(cudaMemcpy(dx, hx.data(), sizeof(float) * hx.size(), cudaMemcpyHostToDevice));
            hy4::k::q8_rows_dup(dx, K, T, K, q2, d2, s);
            std::vector<int8_t> wq((size_t) 2 * T * K), oq((size_t) K);
            std::vector<float> wd((size_t) 2 * T * K / 32), od((size_t) K / 32);
            CU(cudaMemcpy(wq.data(), q2, wq.size(), cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(wd.data(), d2, sizeof(float) * wd.size(), cudaMemcpyDeviceToHost));
            size_t diff = 0;
            for (int t = 0; t < T; ++t) {
                hy4::k::q8_rows(dx + (size_t) t * K, K, 1, K, q1, d1, s);
                CU(cudaMemcpy(oq.data(), q1, oq.size(), cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(od.data(), d1, sizeof(float) * od.size(), cudaMemcpyDeviceToHost));
                for (int c = 0; c < 2; ++c) {
                    const size_t r = (size_t) 2 * t + c;
                    for (int i = 0; i < K; ++i) diff += wq[r * K + i] != oq[(size_t) i];
                    diff += differ(wd.data() + r * K / 32, od.data(), (size_t) K / 32);
                }
            }
            std::printf("  %-34s %2d rows: %zu of %zu values differ from q8_rows of each row alone\n",
                        "q8_rows_dup (experts' input)", T, diff, (size_t) 2 * T * (K + K / 32));
            CHECK(diff == 0);
            for (void* p : {(void*) dx, (void*) d2, (void*) d1, (void*) q2, (void*) q1}) cudaFree(p);
        }
        rows_case("rmsnorm", T, K, K, [&](const float* x, int n, float* y) {
            hy4::k::rmsnorm(x, K, n, K, lk, 1e-6f, y, K, s);   // (its bool: whether it wrote int8 rows too)
        }, rng);
        rows_case("gemv_f32w", T, K, N, [&](const float* x, int n, float* y) {
            hy4::k::gemv_f32w(w, K, K, N, x, K, n, y, N, 1.0f, s);
        }, rng);
        rows_case("gemv_bf16w", T, K, N, [&](const float* x, int n, float* y) {
            hy4::k::gemv_bf16w(wb, K, K, N, x, K, n, y, N, 1.0f, s);
        }, rng);
        // moe_sum: a token's 16 partial rows (the window form) and its weights (the first 6 used, as in the engine's
        // n_used, the rest weight 0)
        rows_case("moe_sum", T, 16 * 256 + 16, 256, [&](const float* x, int n, float* y) {
            // (x: per token 16 partial rows of 256, then its 16 weights - laid out per token, so a token's block is whole)
            float *part, *wt;
            cudaMalloc(&part, sizeof(float) * n * 16 * 256);
            cudaMalloc(&wt, sizeof(float) * n * 6);
            for (int t = 0; t < n; ++t) {
                cudaMemcpyAsync(part + (size_t) t * 16 * 256, x + (size_t) t * (16 * 256 + 16), sizeof(float) * 16 * 256,
                                cudaMemcpyDeviceToDevice, s);
                cudaMemcpyAsync(wt + (size_t) t * 6, x + (size_t) t * (16 * 256 + 16) + 16 * 256, sizeof(float) * 6,
                                cudaMemcpyDeviceToDevice, s);
            }
            hy4::k::moe_sum(part, n, 6, 256, wt, y, s);   // (its bool: whether it wrote int8 rows too, none asked here)
            cudaStreamSynchronize(s);
            cudaFree(part);
            cudaFree(wt);
        }, rng);
        // engram_rows: F8 E4M3 rows [T][cols][dim] (random bytes but NaN codes), valid 1
        rows_case("engram_rows", T, 4 * 64, 4 * 64, [&](const float* x, int n, float* y) {
            uint8_t* r8;
            float* valid;
            cudaMalloc(&r8, (size_t) n * 4 * 64);
            cudaMalloc(&valid, sizeof(float) * n);
            std::vector<float> hx((size_t) n * 4 * 64);
            cudaMemcpy(hx.data(), x, sizeof(float) * hx.size(), cudaMemcpyDeviceToHost);
            std::vector<uint8_t> hr(hx.size());
            for (size_t i = 0; i < hr.size(); ++i) {   // (a code from the row's own values: the same bytes alone and in the window)
                uint8_t b = (uint8_t) ((int) std::lround(std::fabs(hx[i]) * 40.0f) & 0x7e);
                if (hx[i] < 0) b |= 0x80;
                hr[i] = b;
            }
            cudaMemcpy(r8, hr.data(), hr.size(), cudaMemcpyHostToDevice);
            std::vector<float> hv((size_t) n, 1.0f);
            cudaMemcpy(valid, hv.data(), sizeof(float) * n, cudaMemcpyHostToDevice);
            hy4::k::engram_rows(r8, valid, n, 4, 64, lk, 1e-6f, y, s);
            cudaStreamSynchronize(s);
            cudaFree(r8);
            cudaFree(valid);
        }, rng);
    }
    CHECK(hy4::k::errors() == 0);
    std::printf("hy4_rows_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
