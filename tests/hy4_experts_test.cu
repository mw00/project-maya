// tests/hy4_experts_test.cu - maya-hy4's routed experts on ds4_iq's kernels (no model): random experts in the types
// Hy4-flash's GGUF and its MTP block take (Q4_K gate / up with Q6_K or Q4_K down - the Q4_K_M quant's; Q8_0 for all
// three - the BF16 MTP experts as maya-hy4 rounds them), run through the token form (a plan), the window form (grouped
// entries, two input rows a token) and the prompt form (the sets), each against the same expert computed matrix by
// matrix with the GEMVs (iq::mv) and the clamped SwiGLU on the host - and the three forms against each other; then the
// CPU lane (src/hy4/hy4_lane: the experts that are not in VRAM, from host memory) against the same reference.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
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
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);     \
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

// ggml's quantize_row_q8_0_ref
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
// a Q4_K / Q6_K row: random bytes with small scales (any bit pattern is a valid block; the kernels decode them as
// ggml does - the comparison is between two of Maya's decodes, both checked against ggml elsewhere)
void random_k(int type, int k, uint8_t* out, std::mt19937& rng) {
    const int bb = iq::block_bytes(type);
    std::uniform_int_distribution<int> byte(0, 255);
    for (int b = 0; b < k / 256; ++b) {
        uint8_t* p = out + b * bb;
        for (int i = 0; i < bb; ++i) p[i] = (uint8_t) byte(rng);
        const uint16_t d = f2h(0.002f), dm = f2h(0.001f);
        if (type == iq::kQ4_K || type == iq::kQ5_K) {
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
        } else if (type == iq::kQ6_K) {   // d at the end
            std::memcpy(p + bb - 2, &d, 2);
        } else {   // (the IQ types: the block's scale first, every other byte a valid code)
            std::memcpy(p, &d, 2);
        }
    }
}

struct Expert {
    std::vector<uint8_t> blob;   // gate | up | down, 256-aligned
    size_t tr[3];
};

float silu(float x) { return x / (1.0f + std::exp(-x)); }

// (lane false: the GPU forms alone - the draws added for the forms' bits, the CPU lane's tolerance is not their test)
void run_case(int tg, int td, int n_exp, int T, std::mt19937& rng, int F = 1536, bool lane = true) {
    const int E = 1536, nu = 4;
    const float limit = 10.0f;
    const size_t gb = iq::row_bytes(tg, E) * F, db = iq::row_bytes(td, F) * E;
    auto al = [](size_t b) { return (b + 255) / 256 * 256; };
    const size_t tr[3] = {0, al(gb), 2 * al(gb)}, blob = al(2 * al(gb) + db);
    std::vector<uint8_t> host(blob * n_exp);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    for (int e = 0; e < n_exp; ++e) {
        uint8_t* b = host.data() + (size_t) e * blob;
        for (int role = 0; role < 3; ++role) {
            const int type = role < 2 ? tg : td, k = role < 2 ? E : F, n = role < 2 ? F : E;
            for (int r = 0; r < n; ++r) {
                uint8_t* row = b + tr[role] + (size_t) r * iq::row_bytes(type, k);
                if (type == iq::kQ8_0) {
                    std::vector<float> w(k);
                    for (float& v : w) v = nd(rng);
                    quant_q8_0(w.data(), k, row);
                } else {
                    random_k(type, k, row, rng);
                }
            }
        }
    }
    uint8_t* dw;
    CU(cudaMalloc(&dw, host.size()));
    CU(cudaMemcpy(dw, host.data(), host.size(), cudaMemcpyHostToDevice));
    // the tokens' inputs and picks
    std::vector<float> x((size_t) T * E);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    for (float& v : x) v = nx(rng);
    std::vector<int> ids((size_t) T * nu);
    std::vector<float> w((size_t) T * nu);
    std::uniform_int_distribution<int> pick(0, n_exp - 1);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < nu; ++j) {
            int e;
            bool dup;
            do {
                e = pick(rng);
                dup = false;
                for (int q = 0; q < j; ++q) dup |= ids[(size_t) t * nu + q] == e;
            } while (dup);
            ids[(size_t) t * nu + j] = e;
            w[(size_t) t * nu + j] = 0.25f + 0.1f * j;
        }
    cudaStream_t s;
    CU(cudaStreamCreate(&s));
    float *dx, *dh, *dpart, *dy, *dw_, *dout, *dref;
    int8_t *dq, *dq2, *dhq;
    float *dd, *dd2, *dhd;
    int* dids;
    CU(cudaMalloc(&dx, sizeof(float) * T * E));
    CU(cudaMalloc(&dh, sizeof(float) * 16 * T * F));
    CU(cudaMalloc(&dpart, sizeof(float) * 16 * T * E));
    CU(cudaMalloc(&dy, sizeof(float) * 16 * T * E));
    CU(cudaMalloc(&dw_, sizeof(float) * T * nu));
    CU(cudaMalloc(&dout, sizeof(float) * T * E));
    CU(cudaMalloc(&dref, sizeof(float) * T * E));
    CU(cudaMalloc(&dq, T * E));
    CU(cudaMalloc(&dq2, 2 * T * E));
    CU(cudaMalloc(&dhq, 16 * T * F));
    CU(cudaMalloc(&dd, sizeof(float) * T * E / 32));
    CU(cudaMalloc(&dd2, sizeof(float) * 2 * T * E / 32));
    CU(cudaMalloc(&dhd, sizeof(float) * 16 * T * F / 32));
    CU(cudaMalloc(&dids, sizeof(int) * T * nu));
    CU(cudaMemcpy(dx, x.data(), sizeof(float) * T * E, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dids, ids.data(), sizeof(int) * T * nu, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dw_, w.data(), sizeof(float) * T * nu, cudaMemcpyHostToDevice));
    hy4::k::q8_rows(dx, E, T, E, dq, dd, s);

    // the reference: every pick's matrices one GEMV at a time, the SwiGLU on the host
    std::vector<float> ref((size_t) T * E, 0.0f);
    {
        float *g1, *u1, *y1;
        int8_t* hq1;
        float* hd1;
        CU(cudaMalloc(&g1, sizeof(float) * F));
        CU(cudaMalloc(&u1, sizeof(float) * F));
        CU(cudaMalloc(&y1, sizeof(float) * E));
        CU(cudaMalloc(&hq1, F));
        CU(cudaMalloc(&hd1, sizeof(float) * F / 32));
        std::vector<float> hg(F), hu(F), hh(F), hy(E);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < nu; ++j) {
                const uint8_t* b = dw + (size_t) ids[(size_t) t * nu + j] * blob;
                iq::MvJob jg, ju;
                jg.w = b + tr[0];
                ju.w = b + tr[1];
                jg.ld = ju.ld = iq::row_bytes(tg, E);
                jg.type = ju.type = tg;
                jg.k = ju.k = E;
                jg.n = ju.n = F;
                jg.xq = ju.xq = dq + (size_t) t * E;
                jg.xd = ju.xd = dd + (size_t) t * E / 32;
                jg.y = g1;
                ju.y = u1;
                iq::MvJob jj[2] = {jg, ju};
                CHECK(iq::mv(jj, 2, s));
                CU(cudaMemcpyAsync(hg.data(), g1, sizeof(float) * F, cudaMemcpyDeviceToHost, s));
                CU(cudaMemcpyAsync(hu.data(), u1, sizeof(float) * F, cudaMemcpyDeviceToHost, s));
                CU(cudaStreamSynchronize(s));
                for (int i = 0; i < F; ++i) {
                    const float gg = std::min(hg[i], limit), uu = std::max(-limit, std::min(hu[i], limit));
                    hh[i] = silu(gg) * uu;
                }
                CU(cudaMemcpy(g1, hh.data(), sizeof(float) * F, cudaMemcpyHostToDevice));
                hy4::k::q8_rows(g1, F, 1, F, hq1, hd1, s);
                iq::MvJob jd;
                jd.w = b + tr[2];
                jd.ld = iq::row_bytes(td, F);
                jd.type = td;
                jd.k = F;
                jd.n = E;
                jd.xq = hq1;
                jd.xd = hd1;
                jd.y = y1;
                CHECK(iq::mv(&jd, 1, s));
                CU(cudaMemcpyAsync(hy.data(), y1, sizeof(float) * E, cudaMemcpyDeviceToHost, s));
                CU(cudaStreamSynchronize(s));
                for (int i = 0; i < E; ++i) ref[(size_t) t * E + i] += w[(size_t) t * nu + j] * hy[i];
            }
        cudaFree(g1);
        cudaFree(u1);
        cudaFree(y1);
        cudaFree(hq1);
        cudaFree(hd1);
    }
    auto rel = [&](const std::vector<float>& a) {
        double d2 = 0, r2 = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            d2 += (double) (a[i] - ref[i]) * (a[i] - ref[i]);
            r2 += (double) ref[i] * ref[i];
        }
        return std::sqrt(d2 / std::max(r2, 1e-30));
    };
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
    std::vector<float> out((size_t) T * E);
    // the token / window forms (up to 16 tokens)
    if (T <= 16) {
        if (T == 1) {
            unsigned long long* plan;
            CU(cudaMalloc(&plan, sizeof(unsigned long long) * 16));
            hy4::k::plan_experts(dids, nu, dw, blob, plan, s);
            a.plan_ptr = plan;
            a.xq = dq;
            a.xd = dd;
            CHECK(iq::gate_up(a, nu, 1, s));
            hy4::k::q8_rows(dh, F, nu, F, dhq, dhd, s);
            a.hq = dhq;
            a.hd = dhd;
            CHECK(iq::down(a, nu, 1, s));
            hy4::k::moe_sum(dpart, 1, nu, E, dw_, dout, s);
            cudaFree(plan);
        } else {
            unsigned long long* gp;
            int *gs, *ge, *ng;
            CU(cudaMalloc(&gp, sizeof(unsigned long long) * (16 * T + 1)));
            CU(cudaMalloc(&gs, sizeof(int) * (16 * T + 2)));
            CU(cudaMalloc(&ge, sizeof(int) * 16 * T));
            CU(cudaMalloc(&ng, sizeof(int)));
            hy4::k::dup_rows_q8(dq, dd, T, E, dq2, dd2, s);
            hy4::k::group_experts(dids, T, nu, n_exp, dw, blob, gp, gs, ge, ng, s);
            a.grp_ptr = gp;
            a.grp_start = gs;
            a.grp_ent = ge;
            a.n_groups = ng;
            a.xq = dq2;
            a.xd = dd2;
            const int groups = std::min(nu * T, n_exp);
            CHECK(iq::gate_up(a, groups, T, s));
            hy4::k::q8_rows(dh, F, 16 * T, F, dhq, dhd, s);
            a.hq = dhq;
            a.hd = dhd;
            CHECK(iq::down(a, groups, T, s));
            hy4::k::moe_sum(dpart, T, nu, E, dw_, dout, s);
            // (PR #1280: windows of > 8 tokens split experts with > 8 entries into groups of at most 8 - must be bit-identical)
            if (T > 8) {
                std::vector<float> uncap((size_t) T * E), cap8((size_t) T * E);
                CU(cudaMemcpy(uncap.data(), dout, sizeof(float) * T * E, cudaMemcpyDeviceToHost));
                const bool capped = hy4::k::group_experts(dids, T, nu, n_exp, dw, blob, gp, gs, ge, ng, s,
                                                          nullptr, nullptr, nullptr, nullptr, 8);
                CHECK(capped);
                const int cgroups = std::min(nu * T, n_exp + nu * T / 9);
                CHECK(iq::gate_up(a, cgroups, 8, s));
                hy4::k::q8_rows(dh, F, 16 * T, F, dhq, dhd, s);
                a.hq = dhq;
                a.hd = dhd;
                CHECK(iq::down(a, cgroups, 8, s));
                hy4::k::moe_sum(dpart, T, nu, E, dw_, dout, s);
                CU(cudaMemcpy(cap8.data(), dout, sizeof(float) * T * E, cudaMemcpyDeviceToHost));
                int cdiff = 0;
                for (size_t i = 0; i < uncap.size(); ++i) cdiff += std::memcmp(&uncap[i], &cap8[i], 4) != 0;
                std::printf("  group_experts cap=8 vs uncapped, types %s/%s, %d tokens: %d of %zu values differ\n",
                            iq::name(tg), iq::name(td), T, cdiff, uncap.size());
                CHECK(cdiff == 0);
            }
            cudaFree(gp);
            cudaFree(gs);
            cudaFree(ge);
            cudaFree(ng);
            // every token alone through the token form: the same bits as its row of the window's (drafting relies on
            // it: a verify window's rows must be the rows the tokens get one at a time)
            {
                std::vector<float> win((size_t) T * E), one((size_t) E);
                CU(cudaMemcpy(win.data(), dout, sizeof(float) * T * E, cudaMemcpyDeviceToHost));
                unsigned long long* plan;
                float* d1;
                CU(cudaMalloc(&plan, sizeof(unsigned long long) * 16));
                CU(cudaMalloc(&d1, sizeof(float) * E));
                int diff = 0;
                double worst = 0;
                for (int t = 0; t < T; ++t) {
                    iq::Args b = a;
                    b.grp_ptr = nullptr;
                    b.grp_start = nullptr;
                    b.grp_ent = nullptr;
                    b.n_groups = nullptr;
                    hy4::k::plan_experts(dids + (size_t) t * nu, nu, dw, blob, plan, s);
                    b.plan_ptr = plan;
                    b.xq = dq + (size_t) t * E;
                    b.xd = dd + (size_t) t * E / 32;
                    CHECK(iq::gate_up(b, nu, 1, s));
                    hy4::k::q8_rows(dh, F, nu, F, dhq, dhd, s);
                    b.hq = dhq;
                    b.hd = dhd;
                    CHECK(iq::down(b, nu, 1, s));
                    hy4::k::moe_sum(dpart, 1, nu, E, dw_ + (size_t) t * nu, d1, s);
                    CU(cudaMemcpy(one.data(), d1, sizeof(float) * E, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < E; ++i)
                        if (std::memcmp(&win[(size_t) t * E + i], &one[(size_t) i], 4) != 0) {
                            ++diff;
                            worst = std::max(worst, (double) std::fabs(win[(size_t) t * E + i] - one[(size_t) i]) /
                                                        std::max(1e-30, (double) std::fabs(one[(size_t) i])));
                        }
                }
                std::printf("  token form vs window form, types %s/%s, %d tokens: %d of %d values differ (worst rel %.1e)\n",
                            iq::name(tg), iq::name(td), T, diff, T * E, worst);
                CHECK(diff == 0);
                cudaFree(plan);
                cudaFree(d1);
            }
        }
        CU(cudaMemcpy(out.data(), dout, sizeof(float) * T * E, cudaMemcpyDeviceToHost));
        const double r = rel(out);
        uint32_t hsh = 2166136261u;   // (the bits' FNV-1a: two builds' sums side by side)
        for (size_t i = 0; i < out.size() * 4; ++i) hsh = (hsh ^ ((const uint8_t*) out.data())[i]) * 16777619u;
        std::printf("  token/window form, types %s/%s, %d tokens: rel %.2e bits %08x\n", iq::name(tg), iq::name(td), T, r,
                    hsh);
        CHECK(r < 2e-3);
    }
    // the prompt form: the sets over every expert's sorted rows
    {
        int *bounds, *tok, *row_of;
        uint16_t* h16;
        CU(cudaMalloc(&bounds, sizeof(int) * (n_exp + 1)));
        CU(cudaMalloc(&tok, sizeof(int) * T * nu));
        CU(cudaMalloc(&row_of, sizeof(int) * T * nu));
        CU(cudaMalloc(&h16, sizeof(uint16_t) * T * nu * F));
        hy4::k::moe_sort(dids, T, nu, n_exp, bounds, tok, row_of, s);
        std::vector<int> hb((size_t) n_exp + 1);
        CU(cudaMemcpyAsync(hb.data(), bounds, sizeof(int) * (n_exp + 1), cudaMemcpyDeviceToHost, s));
        CU(cudaStreamSynchronize(s));
        int mr = 0;
        for (int e = 0; e < n_exp; ++e) mr = std::max(mr, hb[(size_t) e + 1] - hb[(size_t) e]);
        iq::SetArgs sa;
        sa.wbase = dw;
        sa.stride = blob;
        sa.tr[0] = tr[0];
        sa.tr[1] = tr[1];
        sa.tr[2] = tr[2];
        sa.bounds = bounds;
        sa.max_rows = mr;
        sa.n_exp = n_exp;
        sa.n_embd = E;
        sa.n_ff = F;
        sa.limit = limit;
        sa.xf = dx;
        sa.idx = tok;
        sa.ldx = E;
        sa.h = h16;
        sa.ldo = F;
        sa.tg = tg;
        sa.td = td;
        CHECK(iq::set_gate_up(sa, s));
        iq::SetArgs sd = sa;
        sd.xf = nullptr;
        sd.idx = nullptr;
        sd.xh = h16;
        sd.ldx = F;
        sd.h = nullptr;
        sd.y = dy;
        sd.ldo = E;
        CHECK(iq::set_down(sd, s));
        hy4::k::moe_combine(dy, row_of, dw_, T, nu, E, dout, s);
        CU(cudaMemcpy(out.data(), dout, sizeof(float) * T * E, cudaMemcpyDeviceToHost));
        const double r = rel(out);
        std::printf("  prompt form, types %s/%s, %d tokens (%d rows an expert at most): rel %.2e\n", iq::name(tg),
                    iq::name(td), T, mr, r);
        // (F32 inputs and F16 h on the tiles: not the token form's int8 sums; random IQ4_XS blocks come out at 1.15e-2
        // on an RTX 3050 (sm_86), under 1e-2 on a V100 - IQ4_XS / Q5_K get the room, the other types stay at 1e-2)
        CHECK(r < (tg == iq::kIQ4_XS || tg == iq::kQ5_K ? 2e-2 : 1e-2));
        cudaFree(bounds);
        cudaFree(tok);
        cudaFree(row_of);
        cudaFree(h16);
    }
    // the CPU lane: the same experts from host memory (each role's rows back to back, as a GGUF stacks them)
    if (lane) {
        std::vector<uint8_t> hg((size_t) n_exp * gb), hu((size_t) n_exp * gb), hd((size_t) n_exp * db);
        for (int e = 0; e < n_exp; ++e) {
            const uint8_t* b = host.data() + (size_t) e * blob;
            std::memcpy(hg.data() + (size_t) e * gb, b + tr[0], gb);
            std::memcpy(hu.data() + (size_t) e * gb, b + tr[1], gb);
            std::memcpy(hd.data() + (size_t) e * db, b + tr[2], db);
        }
        hy4::CpuExperts cx;
        std::string err;
        CHECK(cx.init(tg, td, E, F, err));
        cx.gate = hg.data();
        cx.up = hu.data();
        cx.down = hd.data();
        cx.limit = limit;
        std::vector<hy4::CpuEntry> ent;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < nu; ++j) ent.push_back({t, ids[(size_t) t * nu + j], w[(size_t) t * nu + j]});
        static hy4::Lane lane(7);
        hy4::cpu_experts(lane, cx, ent, x.data(), T, out.data());
        const double r = rel(out);
        std::printf("  CPU lane, types %s/%s, %d tokens: rel %.2e\n", iq::name(tg), iq::name(td), T, r);
        // ggml-cpu's activations for the K-quants are Q8_K - a scale a 256 values, the device's a 32 - rounded twice (x,
        // then h): ~1.5% on these Gaussian rows; Q8_0's are Q8_0 (a scale a 32, as the device's)
        // (the lane's own rounding of the activations: random IQ4_XS / Q5_K blocks come out at 3.1e-2 .. 3.4e-2, the
        // other types under 2.5e-2)
        CHECK(r < (tg == iq::kQ8_0 ? 5e-3 : tg == iq::kIQ4_XS || tg == iq::kQ5_K ? 4e-2 : 3e-2));
    }
    CHECK(hy4::k::errors() == 0);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dh);
    cudaFree(dpart);
    cudaFree(dy);
    cudaFree(dw_);
    cudaFree(dout);
    cudaFree(dref);
    cudaFree(dq);
    cudaFree(dq2);
    cudaFree(dhq);
    cudaFree(dd);
    cudaFree(dd2);
    cudaFree(dhd);
    cudaFree(dids);
    cudaStreamDestroy(s);
}

}  // namespace

// ds4_iq's dense GEMV (iq::mv): a column alone and as one of a window's 4 / 16 - the same bits (the verify windows
// of the drafts rely on it)
void mv_columns(int type, std::mt19937& rng) {
    const int k = 3072, n = 1536;
    const size_t rb = iq::row_bytes(type, k);
    std::vector<uint8_t> w(rb * n);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& b : w) b = (uint8_t) byte(rng);
    // (sane scales: each block's leading half-precision scale small)
    const int bb = iq::block_bytes(type), bv = iq::block_values(type);
    for (size_t r = 0; r < (size_t) n; ++r)
        for (int b = 0; b < k / bv; ++b) {
            uint8_t* p = w.data() + r * rb + (size_t) b * bb;
            if (type == iq::kQ8_0) {
                p[0] = 0x00;
                p[1] = 0x20;
            } else if (type == iq::kQ6_K) {
                p[bb - 2] = 0x00;
                p[bb - 1] = 0x20;
            } else if (type == iq::kQ4_K || type == iq::kQ5_K) {
                // (d and dmin with full mantissas: powers of two would make the minimum term's products exact, and
                //  every rounding order the same bits)
                p[0] = 0x55;
                p[1] = 0x21;
                p[2] = 0x33;
                p[3] = 0x11;
            } else {
                p[0] = 0x00;
                p[1] = 0x20;
                p[2] = 0x00;
                p[3] = 0x10;
            }
        }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) 16 * k);
    for (int i = 0; i < k; ++i) x[(size_t) i] = nd(rng);
    for (int c = 1; c < 16; ++c)
        for (int i = 0; i < k; ++i) x[(size_t) c * k + i] = c % 2 ? nd(rng) : x[(size_t) i];   // (column 0 again at even c)
    uint8_t* dw;
    float *dx, *dy, *dd;
    int8_t* dq;
    CU(cudaMalloc(&dw, w.size()));
    CU(cudaMalloc(&dx, x.size() * 4));
    CU(cudaMalloc(&dy, (size_t) 16 * n * 4));
    CU(cudaMalloc(&dq, x.size()));
    CU(cudaMalloc(&dd, x.size() / 32 * 4));
    CU(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    cudaStream_t s = nullptr;
    std::vector<float> y1((size_t) n);
    for (int nc : {1, 4, 16}) {
        hy4::k::q8_rows(dx, k, nc, k, dq, dd, s);
        iq::MvJob j;
        j.w = dw;
        j.ld = rb;
        j.type = type;
        j.k = k;
        j.n = n;
        j.ncol = nc;
        j.xq = dq;
        j.xd = dd;
        j.y = dy;
        j.ycs = n;
        CHECK(iq::mv(&j, 1, s));
        std::vector<float> y((size_t) nc * n);
        CU(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        if (nc == 1) {
            y1 = y;
            uint32_t hsh = 2166136261u;
            for (size_t i = 0; i < y.size() * 4; ++i) hsh = (hsh ^ ((const uint8_t*) y.data())[i]) * 16777619u;
            std::printf("  mv %s: one column, bits %08x\n", iq::name(type), hsh);
            continue;
        }
        int diff = 0;
        for (int c = 0; c < nc; c += 2)
            for (int r = 0; r < n; ++r) diff += std::memcmp(&y[(size_t) c * n + r], &y1[(size_t) r], 4) != 0;
        std::printf("  mv %s: column 0 alone vs in %d columns: %d of %d values differ\n", iq::name(type), nc, diff,
                    n * ((nc + 1) / 2));
        CHECK(diff == 0);
    }
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dq);
    cudaFree(dd);
}

// mv_heads's short-row form (MAYA_IQ_MV_RW: heads of at most 16 sub-blocks a row, 2 or 4 rows a warp) against its
// one-row-a-warp form: the same bits, in the types and row lengths Hy4's attention heads take (and a row count that
// leaves the one-row form)
void mv_heads_rows(int type, std::mt19937& rng) {
    const int H = 4;
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int k : {192, 256, 512}) {
        if (k % iq::block_values(type)) continue;
        for (int n : {64, 66, 65}) {
            const size_t rb = iq::row_bytes(type, k);
            std::vector<uint8_t> w(rb * n * H);
            for (auto& b : w) b = (uint8_t) byte(rng);
            const int bb = iq::block_bytes(type), bv = iq::block_values(type);
            for (size_t r = 0; r < (size_t) n * H; ++r)
                for (int b = 0; b < k / bv; ++b) {   // (sane scales: each block's half-precision scale small)
                    uint8_t* p = w.data() + r * rb + (size_t) b * bb;
                    if (type == iq::kQ6_K) {
                        p[bb - 2] = 0x00;
                        p[bb - 1] = 0x20;
                    } else {
                        p[0] = 0x00;
                        p[1] = 0x20;
                    }
                }
            std::vector<float> x((size_t) H * 16 * k);
            for (auto& v : x) v = nd(rng);
            uint8_t* dw;
            float *dx, *dy, *dd;
            int8_t* dq;
            CU(cudaMalloc(&dw, w.size()));
            CU(cudaMalloc(&dx, x.size() * 4));
            CU(cudaMalloc(&dy, (size_t) H * 16 * n * 4));
            CU(cudaMalloc(&dq, x.size()));
            CU(cudaMalloc(&dd, x.size() / 32 * 4));
            CU(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            cudaStream_t s = nullptr;
            for (int nc : {1, 4, 16}) {
                hy4::k::q8_rows(dx, k, nc * H, k, dq, dd, s);
                iq::MvJob j;
                j.w = dw;
                j.ld = rb;
                j.type = type;
                j.k = k;
                j.n = n;
                j.ncol = nc;
                j.xq = dq;
                j.xd = dd;
                j.y = dy;
                j.ycs = n;
                std::vector<float> y[2];
                for (int on = 0; on < 2; ++on) {
                    iq::set_mv_rows(on);
                    CU(cudaMemset(dy, 0xff, (size_t) H * nc * n * 4));
                    CHECK(iq::mv_heads(j, H, (size_t) n * rb, (size_t) nc * k, (size_t) nc * k / 32, (size_t) nc * n,
                                       s));
                    y[on].resize((size_t) H * nc * n);
                    CU(cudaMemcpy(y[on].data(), dy, y[on].size() * 4, cudaMemcpyDeviceToHost));
                }
                iq::set_mv_rows(-1);
                int diff = 0;
                for (size_t i = 0; i < y[0].size(); ++i) diff += std::memcmp(&y[0][i], &y[1][i], 4) != 0;
                std::printf("  mv_heads %s k %d n %d, %2d columns: rows packed vs one a warp: %d of %zu values differ\n",
                            iq::name(type), k, n, nc, diff, y[0].size());
                CHECK(diff == 0);
            }
            cudaFree(dw);
            cudaFree(dx);
            cudaFree(dy);
            cudaFree(dq);
            cudaFree(dd);
        }
    }
}

#if defined(MAYA_IQ_TC_WIDE_FORMS) && !defined(MAYA_USE_HIP)
// MAYA_IQ_TC_WIDE: the prompt sets' gate / up and down, the wide loads on vs off, every output bit; the matrices on 8
// bytes (the wide form takes them) and 4 bytes past it (it must leave them to the loads as before)
void tc_wide_forms(std::mt19937& rng) {
    int dev = 0, major = 0, minor = 0;
    CU(cudaGetDevice(&dev));
    CU(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CU(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    const std::vector<int> rows = {70, 40, 17, 64, 100};   // (an expert's rows: all past the light kernels', one block and two)
    const int n_exp = (int) rows.size();
    std::vector<int> bounds(1, 0);
    for (int r : rows) bounds.push_back(bounds.back() + r);
    const int N = bounds.back();
    struct Shape {
        int type, E, F, off, sets;   // (sets: how many of the two the wide form takes)
    } shapes[] = {{iq::kIQ2_XXS, 1536, 1536, 0, 2}, {iq::kIQ3_XXS, 1536, 1536, 0, 2}, {iq::kIQ2_XXS, 512, 256, 0, 2},
                  {iq::kIQ2_XXS, 256, 512, 0, 2},   {iq::kIQ3_XXS, 512, 256, 0, 1},   {iq::kIQ3_XXS, 256, 512, 0, 1},
                  {iq::kIQ2_XXS, 512, 512, 4, 0},   {iq::kIQ3_XXS, 512, 512, 4, 0}};
    // (IQ3_XXS's rows of 256 values are 98 bytes, no multiple of 4: that set keeps the loads as before)
    std::uniform_real_distribution<float> sc(0.0005f, 0.004f);
    auto fill = [&](int type, int k, uint8_t* row) {   // (random_k with a scale of its own a block)
        random_k(type, k, row, rng);
        for (int b = 0; b < k / iq::block_values(type); ++b) {
            const uint16_t d = f2h(sc(rng));
            std::memcpy(row + (size_t) b * iq::block_bytes(type), &d, 2);
        }
    };
    cudaStream_t s;
    CU(cudaStreamCreate(&s));
    for (const Shape& z : shapes) {
        const size_t rg = iq::row_bytes(z.type, z.E), rd = iq::row_bytes(z.type, z.F), gb = rg * z.F, db = rd * z.E;
        const size_t blob = (2 * gb + db + 7) / 8 * 8;
        std::vector<uint8_t> host(blob * n_exp);
        for (int e = 0; e < n_exp; ++e) {
            uint8_t* b = host.data() + (size_t) e * blob;
            for (int r = 0; r < 2 * z.F; ++r) fill(z.type, z.E, b + (size_t) r * rg);
            for (int r = 0; r < z.E; ++r) fill(z.type, z.F, b + 2 * gb + (size_t) r * rd);
        }
        std::vector<float> x((size_t) N * z.E);
        std::normal_distribution<float> nx(0.0f, 1.0f);
        for (float& v : x) v = nx(rng);
        std::vector<int> idx((size_t) N);
        for (int i = 0; i < N; ++i) idx[(size_t) i] = (i * 7) % N;
        uint8_t* dw;
        float *dx, *dy;
        uint16_t* dh;
        int *db_, *di;
        CU(cudaMalloc(&dw, host.size() + 8));
        CU(cudaMalloc(&dx, sizeof(float) * x.size()));
        CU(cudaMalloc(&dy, sizeof(float) * N * z.E));
        CU(cudaMalloc(&dh, sizeof(uint16_t) * N * z.F));
        CU(cudaMalloc(&db_, sizeof(int) * bounds.size()));
        CU(cudaMalloc(&di, sizeof(int) * N));
        CU(cudaMemcpy(dw + z.off, host.data(), host.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dx, x.data(), sizeof(float) * x.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(db_, bounds.data(), sizeof(int) * bounds.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(di, idx.data(), sizeof(int) * N, cudaMemcpyHostToDevice));
        std::vector<uint16_t> h[2];
        std::vector<float> y[2];
        long long sets[2];
        for (int on = 0; on < 2; ++on) {
            iq::set_tc_wide(on);
            const long long before = iq::tc_wide_sets();
            CU(cudaMemset(dh, 0xff, sizeof(uint16_t) * N * z.F));
            CU(cudaMemset(dy, 0xff, sizeof(float) * N * z.E));
            iq::SetArgs a;
            a.wbase = dw + z.off;
            a.stride = blob;
            a.tr[0] = 0;
            a.tr[1] = gb;
            a.tr[2] = 2 * gb;
            a.bounds = db_;
            a.max_rows = 100;
            a.n_exp = n_exp;
            a.n_embd = z.E;
            a.n_ff = z.F;
            a.limit = 10.0f;
            a.xf = dx;
            a.idx = di;
            a.ldx = z.E;
            a.h = dh;
            a.ldo = z.F;
            a.tg = a.td = z.type;
            CHECK(iq::set_gate_up(a, s));
            iq::SetArgs d = a;
            d.xf = nullptr;
            d.idx = nullptr;
            d.xh = dh;
            d.ldx = z.F;
            d.h = nullptr;
            d.y = dy;
            d.ldo = z.E;
            CHECK(iq::set_down(d, s));
            CU(cudaStreamSynchronize(s));
            h[on].resize((size_t) N * z.F);
            y[on].resize((size_t) N * z.E);
            CU(cudaMemcpy(h[on].data(), dh, sizeof(uint16_t) * h[on].size(), cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(y[on].data(), dy, sizeof(float) * y[on].size(), cudaMemcpyDeviceToHost));
            sets[on] = iq::tc_wide_sets() - before;
        }
        iq::set_tc_wide(-1);
        size_t diff = 0, zero = 0;
        for (size_t i = 0; i < h[0].size(); ++i) diff += h[0][i] != h[1][i];
        for (size_t i = 0; i < y[0].size(); ++i) {
            diff += std::memcmp(&y[0][i], &y[1][i], 4) != 0;
            zero += y[0][i] == 0.0f || !std::isfinite(y[0][i]);
        }
        std::printf("  prompt sets, %s %d x %d, %d bytes past 8: MAYA_IQ_TC_WIDE on vs off: %zu of %zu values differ, %lld sets "
                    "on the wide loads\n", iq::name(z.type), z.E, z.F, z.off, diff, h[0].size() + y[0].size(), sets[1]);
        CHECK(diff == 0);
        CHECK(zero < y[0].size() / 100);   // (real sums, not a buffer nothing wrote)
        CHECK(sets[0] == 0);
        CHECK(sets[1] <= z.sets);
        if (major == 8 && minor == 6 && std::getenv("DS4_IQ_TC_RM") == nullptr) CHECK(sets[1] == z.sets);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(dy);
        cudaFree(dh);
        cudaFree(db_);
        cudaFree(di);
    }
    cudaStreamDestroy(s);
}
#endif

#if defined(MAYA_IQ_NE23_FORMS) && !defined(MAYA_USE_HIP)
// MAYA_IQ_NE23: a window of 2 and of 3 tokens, the kernels for up to 2 / 3 entries an expert on vs off, every bit of h
// and of the down's rows: every mix of experts with 1, 2 and 3 entries that fits 16 picks a token
void ne23_forms(std::mt19937& rng) {
    constexpr int E = 1536, NB = 48, R = 48;   // (the types' real width; experts; entries of 3 tokens)
    cudaStream_t s;
    CU(cudaStreamCreate(&s));
    for (int type : {iq::kIQ2_XXS, iq::kIQ3_XXS}) {
        const size_t rb = iq::row_bytes(type, E), mb = rb * E, blob = 3 * mb;
        std::vector<uint8_t> host(blob * NB);
        for (size_t r = 0; r < host.size() / rb; ++r) random_k(type, E, host.data() + r * rb, rng);
        std::vector<int8_t> q(2 * R * E);
        std::vector<float> d(2 * R * E / 32);
        for (auto& v : q) v = (int8_t) ((int) (rng() % 255) - 127);
        for (auto& v : d) v = 1e-5f * (float) (rng() % 1000 + 1);
        uint8_t* dw;
        int8_t* dq;
        float *dd, *out;   // (out: h, then part)
        unsigned long long* gp;
        int* gi;   // (the groups' starts, their entries, their count)
        CU(cudaMalloc(&dw, host.size()));
        CU(cudaMalloc(&dq, q.size()));
        CU(cudaMalloc(&dd, d.size() * 4));
        CU(cudaMalloc(&out, 2 * R * E * 4));
        CU(cudaMalloc(&gp, 8 * NB));
        CU(cudaMalloc(&gi, 4 * 128));
        CU(cudaMemcpy(dw, host.data(), host.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dd, d.data(), d.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float> y[2] = {std::vector<float>(2 * R * E), std::vector<float>(2 * R * E)};
        int mixes = 0, differ = 0, silent = 0;
        long long runs[2] = {};   // (launches on the kernels for 2 / 3 entries, off and on)
        for (int T : {2, 3})
            for (int c = 0; c <= (T == 3 ? 16 : 0); ++c)
                for (int b = 0; 2 * b + 3 * c <= 16 * T; ++b)
                    for (int a1 = b + c == 0 ? 1 : 0; a1 + 2 * b + 3 * c <= 16 * T; ++a1) {
                        std::vector<unsigned long long> p;
                        std::vector<int> idx(128, 0);
                        int used[3] = {}, n = 0, at = 0;
                        bool fits = true;
                        for (int g = 0; g < a1 + b + c; ++g) {   // (an expert's entries: the tokens with the most picks left)
                            const int k = g < c ? 3 : g < c + b ? 2 : 1;
                            bool took[3] = {};
                            for (int i = 0; i < k; ++i) {
                                int t = -1;
                                for (int j = 0; j < T; ++j)
                                    if (!took[j] && (t < 0 || used[j] < used[t])) t = j;
                                took[t] = true;
                                fits = fits && used[t] < 16;
                                idx[64 + at++] = t * 16 + used[t]++ % 16;
                            }
                            p.push_back((unsigned long long) (dw + (size_t) ((g * 7 + mixes) % NB) * blob));
                            idx[++n] = at;
                        }
                        if (!fits) continue;
                        idx[127] = n;
                        CU(cudaMemcpy(gp, p.data(), 8 * p.size(), cudaMemcpyHostToDevice));
                        CU(cudaMemcpy(gi, idx.data(), 4 * 128, cudaMemcpyHostToDevice));
                        iq::Args a;
                        a.grp_ptr = gp;
                        a.grp_start = gi;
                        a.grp_ent = gi + 64;
                        a.n_groups = gi + 127;
                        a.tr[0] = 0;
                        a.tr[1] = mb;
                        a.tr[2] = 2 * mb;
                        a.n_embd = a.n_ff = E;
                        a.limit = 10.0f;
                        a.tg = a.td = type;
                        a.act = iq::kActSwiglu;
                        a.xq = dq;
                        a.xd = dd;
                        a.hq = dq + R * E;
                        a.hd = dd + R * E / 32;
                        a.h = out;
                        a.part = out + R * E;
                        for (int on = 0; on < 2; ++on) {
                            iq::set_ne23(on);
                            const long long before = iq::ne23_runs();
                            CU(cudaMemset(out, 0xff, 2 * R * E * 4));
                            CHECK(iq::gate_up(a, 16 * T, T, s) && iq::down(a, 16 * T, T, s));
                            runs[on] += iq::ne23_runs() - before;
                            CU(cudaStreamSynchronize(s));
                            CU(cudaMemcpy(y[on].data(), out, 2 * R * E * 4, cudaMemcpyDeviceToHost));
                        }
                        ++mixes;
                        differ += std::memcmp(y[0].data(), y[1].data(), 2 * R * E * 4) != 0;
                        silent += !std::isfinite(y[1][0]) || !std::isfinite(y[1][R * E]);   // (nothing written)
                    }
        iq::set_ne23(-1);
        std::printf("  windows of 2 and 3 tokens, %s: MAYA_IQ_NE23 on vs off: other bits in %d of %d mixes of entries, "
                    "%lld launches on its kernels\n", iq::name(type), differ, mixes, runs[1]);
        CHECK(mixes > 1000 && differ == 0 && silent == 0 && runs[0] == 0 && runs[1] == 2LL * mixes);
        cudaFree(dw);
        cudaFree(dq);
        cudaFree(dd);
        cudaFree(out);
        cudaFree(gp);
        cudaFree(gi);
    }
    cudaStreamDestroy(s);
}
#endif

#if defined(MAYA_IQ_MV1_FORMS) && !defined(MAYA_USE_HIP)
// MAYA_IQ_MV1: one column's GEMVs, the forms on vs off, every output bit: the matrices through mv (one job and two), the
// short heads through mv_heads, the matrix at offsets 0, 2, 4 and 6 from an 8-byte boundary (mv takes the Q8_0 form at 0
// and 4 alone, the short heads at all four)
void mv1_forms(std::mt19937& rng) {
    struct Shape {
        int type, k, n, H, jobs;
    } shapes[] = {{iq::kQ6_K, 16384, 3072, 1, 1}, {iq::kQ6_K, 3072, 8192, 1, 1}, {iq::kQ6_K, 3072, 8192, 1, 2},
                  {iq::kQ6_K, 1024, 16384, 1, 1}, {iq::kQ6_K, 3072, 3073, 1, 1}, {iq::kQ6_K, 3072, 1024, 1, 1},
                  {iq::kQ8_0, 1536, 3072, 1, 1},  {iq::kQ8_0, 3072, 1536, 1, 1}, {iq::kQ8_0, 3072, 1536, 1, 2},
                  {iq::kQ8_0, 1536, 15360, 1, 1}, {iq::kQ8_0, 192, 512, 64, 1},  {iq::kQ8_0, 192, 512, 32, 1},
                  {iq::kQ8_0, 512, 256, 64, 1},   {iq::kQ6_K, 512, 256, 64, 1}};
    std::uniform_int_distribution<int> byte(0, 255), q(-127, 127);
    std::uniform_real_distribution<float> sc(1e-3f, 1.0f);
    for (const Shape& z : shapes) {
        const int bb = iq::block_bytes(z.type), bv = iq::block_values(z.type), rows = z.n * z.H * z.jobs;
        const size_t ld = (size_t) z.k / bv * bb, nx = (size_t) z.k * z.H;
        std::vector<uint8_t> w(ld * rows);
        for (auto& b : w) b = (uint8_t) byte(rng);
        for (size_t i = 0; i < w.size() / bb; ++i) {   // (each block's half-precision scale: small, of either sign)
            uint8_t* p = w.data() + i * bb + (z.type == iq::kQ6_K ? bb - 2 : 0);
            p[0] = (uint8_t) byte(rng);
            p[1] = (uint8_t) ((byte(rng) & 0x83) | 0x10);
        }
        std::vector<int8_t> hq(nx);
        for (auto& v : hq) v = (int8_t) q(rng);
        std::vector<float> hd(nx / 32);
        for (auto& v : hd) v = sc(rng);
        uint8_t* dw;
        int8_t* dq;
        float *dd, *dy;
        CU(cudaMalloc(&dw, w.size() + 16));
        CU(cudaMalloc(&dq, nx));
        CU(cudaMalloc(&dd, hd.size() * 4));
        CU(cudaMalloc(&dy, (size_t) rows * 4));
        CU(cudaMemcpy(dq, hq.data(), nx, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dd, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice));
        int diff = 0;
        for (int at = 0; at < 8; at += 2) {
            CU(cudaMemcpy(dw + at, w.data(), w.size(), cudaMemcpyHostToDevice));
            std::vector<uint32_t> y[2];
            for (int on = 0; on < 2; ++on) {
                iq::set_mv1(on);
                CU(cudaMemset(dy, 0xff, (size_t) rows * 4));
                iq::MvJob j[2];
                for (int i = 0; i < z.jobs; ++i) {
                    j[i].w = dw + at + ld * z.n * i;
                    j[i].ld = ld;
                    j[i].type = z.type;
                    j[i].k = z.k;
                    j[i].n = z.n;
                    j[i].xq = dq;
                    j[i].xd = dd;
                    j[i].y = dy + (size_t) z.n * i;
                    j[i].ycs = (size_t) z.n;
                }
                CHECK(z.H > 1 ? iq::mv_heads(j[0], z.H, ld * z.n, (size_t) z.k, (size_t) z.k / 32, (size_t) z.n, nullptr)
                              : iq::mv(j, z.jobs, nullptr));
                y[on].resize((size_t) rows);
                CU(cudaMemcpy(y[on].data(), dy, (size_t) rows * 4, cudaMemcpyDeviceToHost));
            }
            for (size_t i = 0; i < y[0].size(); ++i) diff += y[0][i] != y[1][i];
        }
        iq::set_mv1(-1);
        std::printf("  one column, %s k %d n %d, %d heads, %d jobs: MAYA_IQ_MV1 on vs off: %d of %d values differ\n",
                    iq::name(z.type), z.k, z.n, z.H, z.jobs, diff, 4 * rows);
        CHECK(diff == 0);
        cudaFree(dw);
        cudaFree(dq);
        cudaFree(dd);
        cudaFree(dy);
    }
}
#endif

// The types of Maya-XS and Maya-M that Maya-S has at other places: Maya-XS's DFly2 drafter and layer 0's FFN in Q6_K,
// Maya-M's attention and head in Q8_0, at their real widths.  A window's columns (1 to 8) against each column alone
// (MAYA_IQ_MV1 off): the same bits, one matrix and two of one input (gate and up).  Forms against each other, not against
// a reference of the host: a fault common to all of them is not seen here
void mv_windows(std::mt19937& rng) {
    struct Shape {
        int type, k, n, jobs;
    } shapes[] = {{iq::kQ6_K, 3072, 9216, 2},  {iq::kQ6_K, 9216, 3072, 1}, {iq::kQ6_K, 6144, 3072, 2},
                  {iq::kQ6_K, 3072, 3072, 1},  {iq::kQ6_K, 8192, 3072, 1}, {iq::kQ6_K, 1024, 8192, 1},
                  {iq::kQ6_K, 3072, 13824, 2}, {iq::kQ6_K, 13824, 3072, 1},
                  {iq::kQ8_0, 16384, 3072, 1}, {iq::kQ8_0, 1024, 16384, 1}, {iq::kQ8_0, 3072, 16384, 1},
                  {iq::kQ8_0, 3072, 120832, 1}};
    constexpr int NC = 8;
    std::uniform_int_distribution<int> byte(0, 255), q(-127, 127);
    std::uniform_real_distribution<float> sc(1e-3f, 1.0f);
    for (const Shape& z : shapes) {
        const int bb = iq::block_bytes(z.type), rows = z.n * z.jobs;
        const size_t ld = iq::row_bytes(z.type, z.k), nx = (size_t) z.k * NC;
        std::vector<uint8_t> w(ld * rows);
        for (auto& b : w) b = (uint8_t) byte(rng);
        for (size_t i = 0; i < w.size() / bb; ++i)   // (each block's half-precision scale: small, of either sign)
            w[i * bb + (z.type == iq::kQ6_K ? bb - 1 : 1)] = (uint8_t) ((byte(rng) & 0x83) | 0x10);
        std::vector<int8_t> hq(nx);
        for (auto& v : hq) v = (int8_t) q(rng);
        std::vector<float> hd(nx / 32);
        for (auto& v : hd) v = sc(rng);
        uint8_t* dw;
        int8_t* dq;
        float *dd, *dy;
        CU(cudaMalloc(&dw, w.size()));
        CU(cudaMalloc(&dq, nx));
        CU(cudaMalloc(&dd, hd.size() * 4));
        CU(cudaMalloc(&dy, (size_t) rows * NC * 4));
        CU(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dq, hq.data(), nx, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dd, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice));
        auto run = [&](int c0, int nc) {   // (columns c0 .. c0 + nc - 1: column c of job i at c rows + i n)
            CU(cudaMemset(dy, 0xff, (size_t) rows * NC * 4));
            iq::MvJob j[2];
            for (int i = 0; i < z.jobs; ++i) {
                j[i].w = dw + ld * z.n * i;
                j[i].ld = ld;
                j[i].type = z.type;
                j[i].k = z.k;
                j[i].n = z.n;
                j[i].ncol = nc;
                j[i].xq = dq + (size_t) c0 * z.k;
                j[i].xd = dd + (size_t) c0 * z.k / 32;
                j[i].y = dy + (size_t) z.n * i;
                j[i].ycs = (size_t) rows;
            }
            CHECK(iq::mv(j, z.jobs, nullptr));
            std::vector<uint32_t> y((size_t) rows * nc);
            CU(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            return y;
        };
        std::vector<std::vector<uint32_t>> one;
#if defined(MAYA_IQ_MV1_FORMS) && !defined(MAYA_USE_HIP)
        iq::set_mv1(0);
#endif
        for (int c = 0; c < NC; ++c) one.push_back(run(c, 1));
#if defined(MAYA_IQ_MV1_FORMS) && !defined(MAYA_USE_HIP)
        iq::set_mv1(-1);
#endif
        size_t diff = 0, bad = 0, n = 0;
        for (int nc = 1; nc <= NC; ++nc) {
            const std::vector<uint32_t> y = run(0, nc);
            for (size_t i = 0; i < y.size(); ++i, ++n) {
                diff += y[i] != one[i / rows][i % rows];
                bad += (y[i] & 0x7f800000u) == 0x7f800000u;   // (nothing written, or no number)
            }
        }
        std::printf("  mv %s k %d n %d, %d jobs: windows of 1 to %d columns vs each alone: %zu of %zu values differ\n",
                    iq::name(z.type), z.k, z.n, z.jobs, NC, diff, n);
        CHECK(diff == 0 && bad == 0);
        cudaFree(dw);
        cudaFree(dq);
        cudaFree(dd);
        cudaFree(dy);
    }
}

// HY4_LAT16: a prompt set's gate / up given its rows in F16 too (made by k::to_f16, as the engine does) against the F32
// rows alone, every bit of h, in the expert types of Maya's sizes; and once with other values in the F16 rows, which must
// change h where the tensor-core tiles read them
void lat16_sets(std::mt19937& rng) {
    const std::vector<int> rows = {70, 40, 17, 3, 100};   // (an expert's rows: the light kernels', one tile and two)
    const int E = 1536, n_exp = (int) rows.size();
    std::vector<int> bounds(1, 0);
    for (int r : rows) bounds.push_back(bounds.back() + r);
    const int N = bounds.back();
    for (int type : {iq::kIQ2_XXS, iq::kIQ3_XXS, iq::kIQ4_XS}) {
        const size_t rb = iq::row_bytes(type, E), gb = rb * E, blob = (3 * gb + 255) / 256 * 256;
        std::vector<uint8_t> host(blob * n_exp);
        for (int e = 0; e < n_exp; ++e)
            for (int r = 0; r < 3 * E; ++r) random_k(type, E, host.data() + (size_t) e * blob + (size_t) r * rb, rng);
        std::vector<float> x((size_t) N * E);
        std::normal_distribution<float> nx(0.0f, 1.0f);
        for (float& v : x) v = nx(rng);
        std::vector<int> idx((size_t) N);
        for (int i = 0; i < N; ++i) idx[(size_t) i] = (i * 7) % N;
        uint8_t* dw;
        float* dx;
        uint16_t *dx16, *dh;
        int *db, *di;
        CU(cudaMalloc(&dw, host.size()));
        CU(cudaMalloc(&dx, 4 * x.size()));
        CU(cudaMalloc(&dx16, 2 * x.size()));
        CU(cudaMalloc(&dh, 2 * x.size()));
        CU(cudaMalloc(&db, 4 * bounds.size()));
        CU(cudaMalloc(&di, 4 * idx.size()));
        CU(cudaMemcpy(dw, host.data(), host.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dx, x.data(), 4 * x.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(db, bounds.data(), 4 * bounds.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(di, idx.data(), 4 * idx.size(), cudaMemcpyHostToDevice));
        std::vector<uint16_t> h[3];
        for (int on = 0; on < 3; ++on) {   // (F32 alone, the same rows in F16, other values in F16)
            if (on == 1) hy4::k::to_f16(dx, E, N, E, dx16, E, nullptr);
            if (on == 2) CU(cudaMemset(dx16, 0x3c, 2 * x.size()));
            CU(cudaMemset(dh, 0xff, 2 * x.size()));
            iq::SetArgs a;
            a.wbase = dw;
            a.stride = blob;
            a.tr[1] = gb;
            a.tr[2] = 2 * gb;
            a.bounds = db;
            a.max_rows = 100;
            a.n_exp = n_exp;
            a.n_embd = a.n_ff = a.ldx = a.ldo = E;
            a.limit = 10.0f;
            a.xf = dx;
            a.xh = on ? dx16 : nullptr;
            a.idx = di;
            a.h = dh;
            a.tg = a.td = type;
            CHECK(iq::set_gate_up(a, nullptr));
            h[on].resize(x.size());
            CU(cudaMemcpy(h[on].data(), dh, 2 * x.size(), cudaMemcpyDeviceToHost));
        }
        size_t diff = 0, bad = 0, read = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            diff += h[0][i] != h[1][i];
            read += h[0][i] != h[2][i];
            bad += (h[1][i] & 0x7c00u) == 0x7c00u;
        }
        std::printf("  prompt sets, gate / up %s: the rows in F16 (HY4_LAT16) vs F32: %zu of %zu values differ (other "
                    "values in them: %zu)\n", iq::name(type), diff, x.size(), read);
        CHECK(diff == 0 && bad == 0);
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)   // (the Intel build has no such tiles, and reports major 8)
        int dev = 0, major = 0;
        CU(cudaGetDevice(&dev));
        CU(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        const char* no = std::getenv("MAYA_DS4_NO_TC");
        if (major >= 7 && !(no != nullptr && no[0] == '1')) CHECK(read > 0);   // (the tensor-core tiles read the F16 rows)
#endif
        for (void* p : {(void*) dw, (void*) dx, (void*) dx16, (void*) dh, (void*) db, (void*) di}) cudaFree(p);
    }
}

// HY4_Q4X: the CPU lane's experts re-coded at 4 bits against the file's IQ2_XXS rows, every bit of the sums - no copy,
// every second expert's and all, calls of 1 to 80 tokens (no GPU needed; Maya-XS alone has them: one IQ3_XXS layer on the
// lane turns them off)
void q4x_copies(std::mt19937& rng) {
    const int E = 1536, n_exp = 24, nu = 16;
    const size_t rb = iq::row_bytes(iq::kIQ2_XXS, E), mb = rb * E;
    std::uniform_real_distribution<float> sc(0.0005f, 0.004f);
    std::vector<uint8_t> w[3];
    for (auto& m : w) {
        m.resize(mb * n_exp);
        for (int r = 0; r < E * n_exp; ++r) random_k(iq::kIQ2_XXS, E, m.data() + (size_t) r * rb, rng);
        for (size_t at = 0; at < m.size(); at += iq::block_bytes(iq::kIQ2_XXS)) {   // (a scale of its own a block)
            const uint16_t d = f2h(sc(rng));
            std::memcpy(m.data() + at, &d, 2);
        }
    }
    hy4::CpuExperts cx;
    std::string err;
    CHECK(cx.init(iq::kIQ2_XXS, iq::kIQ2_XXS, E, E, err));
    cx.gate = w[0].data();
    cx.up = w[1].data();
    cx.down = w[2].data();
    cx.limit = 10.0f;
    if (!cx.q4x_can()) {
        // (the engine does without them in three cases: the third is a fault)
        const char* e = std::getenv("DS4_IQ_Q4X");
        const bool off = e != nullptr && std::atoi(e) == 0;
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
        const bool avx2 = __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0;
#else
        const bool avx2 = false;   // (not asked here)
#endif
        std::printf("  CPU lane, 4-bit copies: skipped, %s\n",
                    off ? "DS4_IQ_Q4X=0" : avx2 ? "their rows failed their own check" : "no AVX2 and FMA known");
        CHECK(off || !avx2);
        return;
    }
    hy4::Lane lane(std::max(1, std::min(32, hy4::Lane::cpus() / 2)) - 1);   // (the CPUs this process may use)
    const int was = hy4::lane_count().q4x_mode.load();
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> ref;
    const int Ts[] = {1, 2, 3, 5, 16, 80};
    std::vector<std::vector<float>> xs;
    std::vector<std::vector<hy4::CpuEntry>> es;
    for (int T : Ts) {
        std::vector<float> x((size_t) T * E);
        for (float& v : x) v = nd(rng);
        std::vector<hy4::CpuEntry> ent;
        for (int t = 0; t < T; ++t)
            for (int j = 0, e = (int) (rng() % n_exp); j < nu; ++j, e = (e + 1 + 4 * (int) (j == 7)) % n_exp)
                ent.push_back({t, e, 0.01f * (float) (1 + rng() % 20)});
        xs.push_back(x);
        es.push_back(ent);
    }
    for (int made = 0; made < 3; ++made) {
        if (made == 1) cx.q4x = std::make_shared<hy4::Q4xSet>(n_exp);
        for (int e = made == 1 ? 0 : 1; made > 0 && e < n_exp; e += 2) CHECK(cx.q4x_make(e));
        hy4::lane_count().q4x_mode.store(1);
        size_t diff = 0, n = 0;
        long long ents = 0;
        for (const auto& e : es) ents += (long long) e.size();
        const long long before = hy4::lane_count().q4x.load();
        for (size_t i = 0; i < xs.size(); ++i) {
            std::vector<float> out(xs[i].size(), NAN);
            hy4::cpu_experts(lane, cx, es[i], xs[i].data(), Ts[i], out.data());
            if (made == 0) ref.push_back(out);
            for (size_t k = 0; k < out.size(); ++k, ++n)
                diff += std::memcmp(&out[k], &ref[i][k], 4) != 0 || !std::isfinite(out[k]);
        }
        const long long on = hy4::lane_count().q4x.load() - before;
        std::printf("  CPU lane, %s 4-bit copies (HY4_Q4X), %d threads in %d lists: %zu of %zu values differ, %lld experts' "
                    "runs on copies\n", made == 0 ? "no" : made == 1 ? "half the" : "all", lane.threads() + 1, lane.slots(),
                    diff, n, on);
        CHECK(diff == 0 && (made == 0 ? on == 0 : made == 1 ? on > 0 && on < ents : on == ents));
    }
    hy4::lane_count().q4x_mode.store(was);
}

// The v_b heads of a full attention layer at their real size (64 of 512 x 256, 32 with a lookup layer), Q8_0 as in Maya-M
// and Q6_K as in Maya-S: a window's columns (2 to 8) against each column alone (MAYA_IQ_MV1 off), the same bits
void mv_heads_windows(std::mt19937& rng) {
    constexpr int NC = 8, K = 512, N = 256;
    std::uniform_int_distribution<int> byte(0, 255), q(-127, 127);
    std::uniform_real_distribution<float> sc(1e-3f, 1.0f);
    for (int type : {iq::kQ8_0, iq::kQ6_K})
        for (int H : {64, 32}) {
            const int bb = iq::block_bytes(type);
            const size_t rb = iq::row_bytes(type, K), nx = (size_t) H * NC * K, ny = (size_t) H * NC * N;
            std::vector<uint8_t> w(rb * N * H);
            for (auto& b : w) b = (uint8_t) byte(rng);
            for (size_t i = 0; i < w.size() / bb; ++i)   // (each block's half-precision scale: small, of either sign)
                w[i * bb + (type == iq::kQ6_K ? bb - 1 : 1)] = (uint8_t) ((byte(rng) & 0x83) | 0x10);
            std::vector<int8_t> hq(nx);
            for (auto& v : hq) v = (int8_t) q(rng);
            std::vector<float> hd(nx / 32);
            for (auto& v : hd) v = sc(rng);
            uint8_t* dw;
            int8_t* dq;
            float *dd, *dy;
            CU(cudaMalloc(&dw, w.size()));
            CU(cudaMalloc(&dq, nx));
            CU(cudaMalloc(&dd, hd.size() * 4));
            CU(cudaMalloc(&dy, ny * 4));
            CU(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dq, hq.data(), nx, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(dd, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice));
            auto run = [&](int c0, int nc) {   // (head h's column c: inputs at (h NC + c) K, sums at (h nc + c) N)
                CU(cudaMemset(dy, 0xff, ny * 4));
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
                CHECK(iq::mv_heads(j, H, rb * N, (size_t) NC * K, (size_t) NC * K / 32, (size_t) nc * N, nullptr));
                std::vector<uint32_t> y((size_t) H * nc * N);
                CU(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
                return y;
            };
            std::vector<std::vector<uint32_t>> one;
#if defined(MAYA_IQ_MV1_FORMS) && !defined(MAYA_USE_HIP)
            iq::set_mv1(0);
#endif
            for (int c = 0; c < NC; ++c) one.push_back(run(c, 1));
#if defined(MAYA_IQ_MV1_FORMS) && !defined(MAYA_USE_HIP)
            iq::set_mv1(-1);
#endif
            size_t diff = 0, bad = 0, n = 0;
            for (int nc = 1; nc <= NC; ++nc) {
                const std::vector<uint32_t> y = run(0, nc);
                for (int h = 0; h < H; ++h)
                    for (int c = 0; c < nc; ++c)
                        for (int r = 0; r < N; ++r, ++n) {
                            const uint32_t v = y[((size_t) h * nc + c) * N + r];
                            diff += v != one[(size_t) c][(size_t) h * N + r];
                            bad += (v & 0x7f800000u) == 0x7f800000u;   // (nothing written, or no number)
                        }
            }
            std::printf("  mv_heads %s, %d heads of %d x %d: windows of 1 to %d columns vs each alone: %zu of %zu values "
                        "differ\n", iq::name(type), H, K, N, NC, diff, n);
            CHECK(diff == 0 && bad == 0);
            cudaFree(dw);
            cudaFree(dq);
            cudaFree(dd);
            cudaFree(dy);
        }
}

// HY4_LANE_SPLIT: the CPU lane with a list of rows a core against one list for all, every bit of the sums, in the expert
// types of Maya's sizes, calls of 1 to 16 tokens (longer ones keep the one list)
void lane_split(std::mt19937& rng) {
#if defined(__linux__)
    const int E = 1536, n_exp = 24, nu = 16, threads = std::max(1, std::min(32, hy4::Lane::cpus() / 2)) - 1;
    const char* e0 = std::getenv("HY4_LANE_SPLIT");
    const std::string was = e0 != nullptr ? e0 : "";
    setenv("HY4_LANE_SPLIT", "0", 1);
    hy4::Lane one(threads);
    setenv("HY4_LANE_SPLIT", "1", 1);
    hy4::Lane split(threads);
    if (e0 != nullptr) setenv("HY4_LANE_SPLIT", was.c_str(), 1);
    else unsetenv("HY4_LANE_SPLIT");
    if (split.slots() < 2) {
        std::printf("  CPU lane, HY4_LANE_SPLIT: no list a core with %d threads here, skipped\n", threads + 1);
        return;
    }
    CHECK(one.slots() == 1);
    std::uniform_real_distribution<float> sc(0.0005f, 0.004f);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int type : {iq::kIQ2_XXS, iq::kIQ3_XXS, iq::kIQ4_XS}) {
        const size_t rb = iq::row_bytes(type, E);
        std::vector<uint8_t> w[3];
        for (auto& m : w) {
            m.resize(rb * E * n_exp);
            for (int r = 0; r < E * n_exp; ++r) random_k(type, E, m.data() + (size_t) r * rb, rng);
            for (size_t at = 0; at < m.size(); at += iq::block_bytes(type)) {   // (a scale of its own a block)
                const uint16_t d = f2h(sc(rng));
                std::memcpy(m.data() + at, &d, 2);
            }
        }
        hy4::CpuExperts cx;
        std::string err;
        CHECK(cx.init(type, type, E, E, err));
        cx.gate = w[0].data();
        cx.up = w[1].data();
        cx.down = w[2].data();
        cx.limit = 10.0f;
        size_t diff = 0, n = 0;
        for (int T : {1, 2, 3, 5, 8, 16}) {
            std::vector<float> x((size_t) T * E), a(x.size(), NAN), b(x.size(), NAN);
            for (float& v : x) v = nd(rng);
            std::vector<hy4::CpuEntry> ent;
            for (int t = 0; t < T; ++t)
                for (int j = 0, e = (int) (rng() % n_exp); j < nu; ++j, e = (e + 1 + 4 * (int) (j == 7)) % n_exp)
                    ent.push_back({t, e, 0.01f * (float) (1 + rng() % 20)});
            hy4::cpu_experts(one, cx, ent, x.data(), T, a.data());
            // (the lane's buffers outlive a call: one with other inputs between the two, or rows the split leaves out
            //  would still hold the right sums)
            std::vector<float> z(x.size(), 1.0f), zo(x.size());
            hy4::cpu_experts(one, cx, ent, z.data(), T, zo.data());
            hy4::cpu_experts(split, cx, ent, x.data(), T, b.data());
            for (size_t k = 0; k < a.size(); ++k, ++n)
                diff += std::memcmp(&a[k], &b[k], 4) != 0 || !std::isfinite(a[k]);
        }
        std::printf("  CPU lane, %s, %d threads: %d lists (HY4_LANE_SPLIT) vs one: %zu of %zu values differ\n",
                    iq::name(type), threads + 1, split.slots(), diff, n);
        CHECK(diff == 0);
    }
#endif
}

// HY4_MV_BENCH=1: mv_heads's time a launch, rows packed (MAYA_IQ_MV_RW) vs one a warp, in turns, at Hy4's attention
// head shapes (k_b: k = nope, n = kv_lora; v_b: k = kv_lora, n = v_mla; a tensor-parallel member's heads), with the
// two forms' outputs compared.  HY4_MV_BENCH_SHAPES="type:k:n:H ..." (type 8 = Q8_0, 6 = Q6_K) replaces the shapes
void mv_heads_bench() {
    struct Shape {
        int type, k, n, H;
    };
    std::vector<Shape> shapes;
    if (const char* e = std::getenv("HY4_MV_BENCH_SHAPES")) {
        std::string all(e);
        size_t at = 0;
        while (at < all.size()) {
            size_t sp = all.find(' ', at);
            if (sp == std::string::npos) sp = all.size();
            int ty = 0, k = 0, n = 0, H = 0;
            if (std::sscanf(all.substr(at, sp - at).c_str(), "%d:%d:%d:%d", &ty, &k, &n, &H) == 4)
                shapes.push_back({ty == 6 ? iq::kQ6_K : iq::kQ8_0, k, n, H});
            at = sp + 1;
        }
    } else {
        for (int ty : {iq::kQ8_0, iq::kQ6_K})
            for (const std::pair<int, int> kn : {std::pair<int, int>{192, 512}, std::pair<int, int>{512, 128},
                                                 std::pair<int, int>{512, 192}, std::pair<int, int>{512, 256}})
                shapes.push_back({ty, kn.first, kn.second, 32});
    }
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    cudaStream_t s = nullptr;
    const int reps = 400, rounds = 10;
    std::printf("mv_heads bench: us a launch, median of %d rounds of %d launches, the two forms in turns\n", rounds, reps);
    double sum_off = 0, sum_on = 0;
    for (const Shape& sh : shapes) {
        const int k = sh.k, n = sh.n, H = sh.H, type = sh.type;
        if (k % iq::block_values(type)) continue;
        const size_t rb = iq::row_bytes(type, k);
        std::vector<uint8_t> w(rb * n * H);
        for (auto& b : w) b = (uint8_t) byte(rng);
        const int bb = iq::block_bytes(type), bv = iq::block_values(type);
        for (size_t r = 0; r < (size_t) n * H; ++r)
            for (int b = 0; b < k / bv; ++b) {
                uint8_t* p = w.data() + r * rb + (size_t) b * bb;
                if (type == iq::kQ6_K) {
                    p[bb - 2] = 0x00;
                    p[bb - 1] = 0x20;
                } else {
                    p[0] = 0x00;
                    p[1] = 0x20;
                }
            }
        std::vector<float> x((size_t) H * 16 * k);
        for (auto& v : x) v = nd(rng);
        uint8_t* dw;
        float *dx, *dy, *dd;
        int8_t* dq;
        CU(cudaMalloc(&dw, w.size()));
        CU(cudaMalloc(&dx, x.size() * 4));
        CU(cudaMalloc(&dy, (size_t) H * 16 * n * 4));
        CU(cudaMalloc(&dq, x.size()));
        CU(cudaMalloc(&dd, x.size() / 32 * 4));
        CU(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        for (int nc : {1, 2, 3, 4, 5, 8}) {
            hy4::k::q8_rows(dx, k, nc * H, k, dq, dd, s);
            iq::MvJob j;
            j.w = dw;
            j.ld = rb;
            j.type = type;
            j.k = k;
            j.n = n;
            j.ncol = nc;
            j.xq = dq;
            j.xd = dd;
            j.y = dy;
            j.ycs = n;
            auto launch = [&] {
                return iq::mv_heads(j, H, (size_t) n * rb, (size_t) nc * k, (size_t) nc * k / 32, (size_t) nc * n, s);
            };
            std::vector<float> y[2];
            std::vector<double> t[2];
            for (int r = 0; r < rounds; ++r)
                for (int i = 0; i < 2; ++i) {
                    const int on = (r & 1) ? 1 - i : i;
                    iq::set_mv_rows(on);
                    for (int q = 0; q < 20; ++q) CHECK(launch());
                    CU(cudaEventRecord(e0, s));
                    for (int q = 0; q < reps; ++q) launch();
                    CU(cudaEventRecord(e1, s));
                    CU(cudaEventSynchronize(e1));
                    float ms = 0;
                    CU(cudaEventElapsedTime(&ms, e0, e1));
                    t[on].push_back(1000.0 * ms / reps);
                    if (r == 0) {
                        y[on].resize((size_t) H * nc * n);
                        CU(cudaMemcpy(y[on].data(), dy, y[on].size() * 4, cudaMemcpyDeviceToHost));
                    }
                }
            iq::set_mv_rows(-1);
            int diff = 0;
            for (size_t i = 0; i < y[0].size(); ++i) diff += std::memcmp(&y[0][i], &y[1][i], 4) != 0;
            CHECK(diff == 0);
            for (auto& v : t) std::sort(v.begin(), v.end());
            const double a = t[0][rounds / 2], b = t[1][rounds / 2];
            int wins = 0;
            for (int r = 0; r < rounds; ++r) wins += t[1][r] < t[0][r];
            sum_off += a;
            sum_on += b;
            std::printf("  mv_heads %s k %3d n %3d H %2d, %d col: one a warp %6.2f us, packed %6.2f us, %+5.1f%% "
                        "(sorted rounds faster %d of %d), outputs differ %d\n",
                        iq::name(type), k, n, H, nc, a, b, 100.0 * (a - b) / a, wins, rounds, diff);
        }
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(dy);
        cudaFree(dq);
        cudaFree(dd);
    }
    std::printf("mv_heads bench: all shapes summed, one a warp %.1f us, packed %.1f us, %+.1f%%\n", sum_off, sum_on,
                100.0 * (sum_off - sum_on) / sum_off);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

// The CPU lane's waits by system and environment (no GPU needed): the measured set on every system, HY4_LANE_WAITS=0
// for the plain one, each variable alone for its own.
void lane_waits_cases() {
    using Env = std::map<std::string, std::string>;
    auto waits = [](bool windows, const Env& env) {
        return hy4::lane_waits(windows, [&env](const char* k) -> const char* {
            const auto it = env.find(k);
            return it == env.end() ? nullptr : it->second.c_str();
        });
    };
    hy4::LaneWaits w = waits(true, {});
    CHECK(w.spin_measured && w.spin_us == 3000 && w.ev_poll_us == 2000 && w.pin_caller);
    w = waits(false, {});
    CHECK(w.spin_measured && w.spin_us == 3000 && w.ev_poll_us == 2000 && w.pin_caller);
    w = waits(false, {{"HY4_LANE_WAITS", "0"}});
    CHECK(!w.spin_measured && w.spin_us == 3000 && w.ev_poll_us == 0 && !w.pin_caller);
    w = waits(false, {{"HY4_LANE_WAITS", "1"}});
    CHECK(w.spin_measured && w.spin_us == 3000 && w.ev_poll_us == 2000 && w.pin_caller);
    w = waits(true, {{"HY4_LANE_WAITS", "0"}});
    CHECK(!w.spin_measured && w.spin_us == 3000 && w.ev_poll_us == 0 && !w.pin_caller);
    w = waits(true, {{"HY4_LANE_SPIN_US", "0"}, {"HY4_EV_POLL_US", "0"}, {"HY4_LANE_PIN_CALLER", "0"}});
    CHECK(!w.spin_measured && w.spin_us == 0 && w.ev_poll_us == 0 && !w.pin_caller);
    w = waits(false, {{"HY4_LANE_WAITS", "0"}, {"HY4_LANE_SPIN_US", "500"}, {"HY4_EV_POLL_US", "750"},
                      {"HY4_LANE_PIN_CALLER", "1"}});
    CHECK(!w.spin_measured && w.spin_us == 500 && w.ev_poll_us == 750 && w.pin_caller);
    w = waits(false, {{"HY4_LANE_WAITS", "1"}, {"HY4_EV_POLL_US", "-5"}});
    CHECK(w.spin_measured && w.ev_poll_us == 0 && w.pin_caller);
    std::printf("  CPU lane's waits by system and environment: %s\n", fails ? "FAILED" : "ok");
}

int main() {
    lane_waits_cases();
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        if (fails) return 1;
        std::printf("hy4_experts_test: no GPU, skipped\n");
        return 0;
    }
    if (std::getenv("HY4_MV_BENCH")) {
        mv_heads_bench();
        std::printf("hy4_experts_test (mv_heads bench): %s\n", fails ? "FAILED" : "ok");
        return fails ? 1 : 0;
    }
    std::mt19937 rng(7);
    // HY4_EXPERTS_K=N: the K-quants' forms alone, N draws (two builds' bits side by side: the minimum term's rounding)
    if (const char* e = std::getenv("HY4_EXPERTS_K")) {
        for (int rep = 0; rep < std::atoi(e); ++rep)
            for (int ty : {iq::kQ4_K, iq::kQ5_K}) {
                for (int F : {512, 1536}) run_case(ty, iq::kQ6_K, 24, 1, rng, F, false);
                run_case(ty, ty, 24, 1, rng, 512, false);
                run_case(ty, ty, 24, 3, rng, 512, false);
                std::mt19937 rng2(7 + rep);
                mv_columns(ty, rng2);
            }
        std::printf("hy4_experts_test (K-quants): %s\n", fails ? "FAILED" : "ok");
        return fails ? 1 : 0;
    }
    const int types[3][2] = {{iq::kQ4_K, iq::kQ6_K}, {iq::kQ4_K, iq::kQ4_K}, {iq::kQ8_0, iq::kQ8_0}};
    for (const auto& tt : types) {
        CHECK(iq::expert_supported(tt[0]) && iq::expert_supported(tt[1]));
        for (int T : {1, 5, 16, 80}) run_case(tt[0], tt[1], 24, T, rng);
        {
            std::mt19937 rng2(7);   // (its own draws: the cases after it keep theirs)
            mv_columns(tt[0], rng2);
        }
        // a tensor-parallel slice's widths (a member's one block, a helper's two)
        for (int F : {256, 512})
            if (F % iq::block_values(tt[1]) == 0)
                for (int T : {1, 5}) run_case(tt[0], tt[1], 24, T, rng, F);
    }
    // attention heads' short rows (Q8_0, Q6_K): packed a few a warp or one a warp, the same bits
    std::printf("  mv_heads short rows packed on this GPU (MAYA_IQ_MV_RW, default on with gfx1100): %s\n",
                iq::mv_rows_on() ? "on" : "off");
    for (int ty : {iq::kQ8_0, iq::kQ6_K}) {
        std::mt19937 rng2(7);
        mv_heads_rows(ty, rng2);
    }
#if defined(MAYA_IQ_MV1_FORMS) && !defined(MAYA_USE_HIP)
    {
        std::mt19937 rng2(7);   // (its own draws: the cases after it keep theirs)
        mv1_forms(rng2);
    }
#endif
#if defined(MAYA_IQ_TC_WIDE_FORMS) && !defined(MAYA_USE_HIP)
    {
        std::mt19937 rng2(7);   // (its own draws: the cases after it keep theirs)
        tc_wide_forms(rng2);
    }
#endif
#if defined(MAYA_IQ_NE23_FORMS) && !defined(MAYA_USE_HIP)
    {
        std::mt19937 rng2(7);   // (its own draws: the cases after it keep theirs)
        ne23_forms(rng2);
    }
#endif
    {
        std::mt19937 rng2(7);   // (its own draws: the cases after it keep theirs)
        mv_windows(rng2);
        lat16_sets(rng2);
        q4x_copies(rng2);
        mv_heads_windows(rng2);
        lane_split(rng2);
    }
    // the lower-bit types (gate = up = down a layer): the same three forms
    for (int ty : {iq::kIQ2_XXS, iq::kIQ2_S, iq::kIQ3_XXS, iq::kIQ4_XS, iq::kQ5_K}) {
        CHECK(iq::expert_supported(ty));
        for (int T : {1, 5, 16, 80}) run_case(ty, ty, 24, T, rng);
        std::mt19937 rng2(7);
        mv_columns(ty, rng2);
    }
    // the verify windows' sizes (a token and 1 .. 3 drafts), the types of Maya's sizes
    for (int ty : {iq::kIQ2_XXS, iq::kIQ3_XXS, iq::kIQ4_XS, iq::kQ4_K, iq::kQ5_K, iq::kQ8_0})
        for (int T : {2, 3, 4}) run_case(ty, ty, 24, T, rng, 512, false);
    // (the K-quants' minimum term in the gate / up alone, the down's type without one: a few draws of the token form)
    for (int rep = 0; rep < 4; ++rep)
        for (int ty : {iq::kQ4_K, iq::kQ5_K}) {
            run_case(ty, iq::kQ6_K, 24, 1, rng, 512, false);
            run_case(ty, iq::kQ6_K, 24, 3, rng, 512, false);
        }
    std::printf("hy4_experts_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
