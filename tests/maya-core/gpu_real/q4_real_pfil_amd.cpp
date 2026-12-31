// Project Maya - qwen4moe
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - build_moe_ffn's per-expert matmuls.
//
// tests/maya-core/gpu_real/q4_real_pfil_amd.cpp - the AMD (HIP, wave32 RDNA) matrix-unit body of the batched prompt
// path's grouped expert GEMM (gpu/q4k_pfil_amd.h) at the real expert shapes: the canonical grouped GEMM
// (gpu/q4g_gemm.cu) as the reference, the F16 grouped body (gpu/q4k_pfil.h) and the matrix-unit body over the same
// tiles, and class F(2e-3) of docs/maya-core/GPU_DESIGN.md 4.0 against the canonical path. Also: the body's bit
// identity run to run, and the difference between the two fast bodies.
//
// Not a CTest: built by the lane's run script (hipcc against the tree, the two bodies through their launchers).
//
// usage: q4_real_pfil_amd [--experts N] [--slots-per-expert N] [--iters N]
//   default: the real gate/up and down shapes of Qwen4-35B-A3B (n_in 2048 -> n_out 512 of gate/up, n_in 512 ->
//   n_out 2048 of down), 64 experts, 16 slots each (a 512-token chunk's share), and every type the real UD-IQ1_S
//   file holds for the experts (IQ1_S, IQ2_XXS) plus the ones the other quant families use (Q4_K, Q5_K, Q6_K, Q8_0).

#include "gpu/q4k_pfil.h"

#include <hip/hip_runtime.h>

#include "q4_quant.h"

// G4's activation-column scales (gpu/q4g_gemm.cu; no header declares it)
void q4g_csx(q4g_stream_t s, const q4a_mm & a);

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void ck(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "q4_real_pfil_amd: %s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}

uint32_t g_seed = 0x9e3779b9u;
uint32_t rnd() {
    g_seed ^= g_seed << 13, g_seed ^= g_seed >> 17, g_seed ^= g_seed << 5;
    return g_seed;
}

// a random FP16 scale of moderate size (2^-7 .. 2^-3), as test_pfil's sane_f16
uint16_t sane_f16() {
    return (uint16_t) (((rnd() & 1u) << 15) | ((uint32_t) (7 + rnd() % 3u) << 10) | (rnd() & 0x3ffu));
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

// n_experts experts of n_out rows x n_in values: random codes, finite scales
std::vector<uint8_t> sane_experts(uint32_t t, int64_t n_in, int64_t n_out, int64_t n_expert) {
    const uint64_t       rb = q4::row_bytes(t, n_in);
    std::vector<uint8_t> b((size_t) (rb * (uint64_t) n_out * (uint64_t) n_expert));
    int                  qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    if (qk == 1) {
        for (size_t i = 0; i < b.size() / 2; ++i) {
            put16(b.data() + 2 * i, q4::fp32_to_fp16((float) (int32_t) (rnd() % 2001) / 1000.0f - 1.0f));
        }
        return b;
    }
    for (auto & x : b) {
        x = (uint8_t) rnd();
    }
    for (size_t k = 0; k < b.size() / (size_t) bytes; ++k) {
        uint8_t * blk = b.data() + k * (size_t) bytes;
        for (int off : f16_fields(t)) {
            put16(blk + off, sane_f16());
        }
    }
    return b;
}

struct result {
    double worst = 0.0;  // max |y - y_ref| / max |y_ref|
    double l2    = 0.0;  // ||y - y_ref|| / ||y_ref||
};

result compare(const std::vector<float> & y, const std::vector<float> & ref, size_t n) {
    result r;
    double nr = 0.0, nd = 0.0, mr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) y[i] - (double) ref[i];
        nr += (double) ref[i] * (double) ref[i];
        nd += d * d;
        mr = std::fmax(mr, std::fabs((double) ref[i]));
        r.worst = std::fmax(r.worst, std::fabs(d));
    }
    r.worst = mr > 0.0 ? r.worst / mr : 0.0;
    r.l2    = nr > 0.0 ? std::sqrt(nd / nr) : 0.0;
    return r;
}

// one shape over one type: the canonical grouped GEMM, the F16 body and the matrix-unit body, over the same tiles
static int g_time = 0;  // (--time N: the device time of N launches of each body, after the checks)

bool one(const char * name, uint32_t t, int64_t n_in, int64_t n_out, int n_exp, int n_slot) {
    const int32_t n_slots = (int32_t) (n_exp * n_slot);
    const uint64_t rb      = q4::row_bytes(t, n_in);
    const uint64_t es      = rb * (uint64_t) n_out;
    auto           wb      = sane_experts(t, n_in, n_out, n_exp);

    // the dispatch: one tile per expert, n_slot columns each (the scan's layout for an even split)
    std::vector<int32_t> tiles;
    for (int e = 0; e < n_exp; ++e) {
        for (int c = 0; c < n_slot; c += 64) {
            tiles.push_back(e);
            tiles.push_back(e * n_slot + c);
            tiles.push_back(n_slot - c < 64 ? n_slot - c : 64);
        }
    }
    const int32_t n_tiles = (int32_t) (tiles.size() / 3);
    std::vector<int32_t> bucket((size_t) n_slots);
    for (int32_t i = 0; i < n_slots; ++i) {
        bucket[(size_t) i] = (int32_t) (((int64_t) i * 7 + 3) % n_slots);  // a rotation of the slot ids
    }

    const int32_t      ld = (int32_t) n_in;
    std::vector<float> x((size_t) n_slots * (size_t) ld), y((size_t) n_slots * (size_t) n_out);
    for (auto & v : x) {
        v = (float) (int32_t) (rnd() % 2001) / 1000.0f - 1.0f;
    }

    void * dw = nullptr, *dx = nullptr, *dy = nullptr, *dt = nullptr, *db = nullptr;
    ck(hipMalloc(&dw, wb.size()), "malloc w");
    ck(hipMalloc(&dx, x.size() * sizeof(float)), "malloc x");
    ck(hipMalloc(&dy, y.size() * sizeof(float)), "malloc y");
    ck(hipMalloc(&dt, tiles.size() * sizeof(int32_t)), "malloc tiles");
    ck(hipMalloc(&db, bucket.size() * sizeof(int32_t)), "malloc bucket");
    ck(hipMemcpy(dw, wb.data(), wb.size(), hipMemcpyHostToDevice), "copy w");
    ck(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice), "copy x");
    ck(hipMemcpy(dt, tiles.data(), tiles.size() * sizeof(int32_t), hipMemcpyHostToDevice), "copy tiles");
    ck(hipMemcpy(db, bucket.data(), bucket.size() * sizeof(int32_t), hipMemcpyHostToDevice), "copy bucket");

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
    a.ldy     = (int32_t) n_out;
    a.T       = n_slots;
    a.tiles       = static_cast<const int32_t *>(dt);
    a.n_tiles     = n_tiles;
    a.cols        = static_cast<const int32_t *>(db);
    a.max_experts = n_exp;

    std::vector<float> yc(y.size()), yf(y.size()), yf2(y.size());
    q4g_gemm((q4g_stream_t) 0, a);
    ck(hipDeviceSynchronize(), "sync");
    ck(hipMemcpy(yc.data(), dy, y.size() * sizeof(float), hipMemcpyDeviceToHost), "copy yc");

    // the fast grouped body the environment picks (the matrix-unit body by default, the F16 body with
    // MAYA_Q4_GPU_PF=f16), twice: the second launch's bits must be the first's
    q4g_pf_gemm((q4g_stream_t) 0, a);
    ck(hipDeviceSynchronize(), "sync");
    ck(hipMemcpy(yf.data(), dy, y.size() * sizeof(float), hipMemcpyDeviceToHost), "copy yf");
    q4g_pf_gemm((q4g_stream_t) 0, a);
    ck(hipDeviceSynchronize(), "sync");
    ck(hipMemcpy(yf2.data(), dy, y.size() * sizeof(float), hipMemcpyDeviceToHost), "copy yf2");

    // the same launch with the caller's column scales (q4g_csx above the body, the backend's fast path): the same bits
    void * dcx = nullptr;
    ck(hipMalloc(&dcx, (size_t) a.T * sizeof(float)), "malloc csx");
    q4a_mm cx  = a;
    q4a_mm qcx = a;
    cx.csx     = static_cast<float *>(dcx);
    qcx.y      = static_cast<float *>(dcx);
    qcx.ldy    = 1;
    std::vector<float> yf3(y.size());
    q4g_csx((q4g_stream_t) 0, qcx);
    q4g_pf_gemm((q4g_stream_t) 0, cx);
    ck(hipDeviceSynchronize(), "sync");
    ck(hipMemcpy(yf3.data(), dy, yf3.size() * sizeof(float), hipMemcpyDeviceToHost), "copy yf3");

    const result r   = compare(yf, yc, yc.size());
    const result r2  = compare(yf2, yf, yf.size());
    const result r3  = compare(yf3, yf, yf.size());
    std::printf("%-9s %-8s n_in %4lld -> n_out %4lld, %3d tiles   max %.3g, L2 %.3g, run to run %.3g, csx %.3g\n",
                q4::type_name(t), name, (long long) n_in, (long long) n_out, (int) n_tiles, r.worst, r.l2, r2.worst, r3.worst);
    if (g_time > 0) {  // the device time of one launch of each body, and the bytes a launch reads at best
        hipEvent_t e[2];
        ck(hipEventCreate(&e[0]), "event");
        ck(hipEventCreate(&e[1]), "event");
        for (int which = 0; which < 2; ++which) {
            q4g_stream_t st = (q4g_stream_t) 0;
            (which == 0 ? q4g_pf_gemm : q4g_gemm)(st, a);
            ck(hipDeviceSynchronize(), "sync");
            ck(hipEventRecord(e[0], (hipStream_t) st), "record");
            for (int i = 0; i < g_time; ++i) {
                (which == 0 ? q4g_pf_gemm : q4g_gemm)(st, a);
            }
            ck(hipEventRecord(e[1], (hipStream_t) st), "record");
            ck(hipEventSynchronize(e[1]), "sync");
            float ms = 0.0f;
            ck(hipEventElapsedTime(&ms, e[0], e[1]), "elapsed");
            const double us = 1e3 * (double) ms / (double) g_time;
            const double gb = (double) es * (double) n_exp / us / 1e3;  // the experts' rows once
            std::printf("  %-4s %9.1f us/launch  %6.1f GB/s (weights once)\n", which == 0 ? "mma" : "canon", us, gb);
        }
        ck(hipEventDestroy(e[0]), "destroy");
        ck(hipEventDestroy(e[1]), "destroy");
    }
    ck(hipFree(dcx), "free");
    const bool ok = r.worst <= 2e-3 && r.l2 <= 2e-3 && r2.worst == 0.0 && r3.worst == 0.0;
    ck(hipFree(dw), "free");
    ck(hipFree(dx), "free");
    ck(hipFree(dy), "free");
    ck(hipFree(dt), "free");
    ck(hipFree(db), "free");
    return ok;
}

}  // namespace

int main(int argc, char ** argv) {
    int n_exp = 64, n_slot = 16;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--time") == 0 && i + 1 < argc) {
            g_time = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--experts") == 0 && i + 1 < argc) {
            n_exp = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--slots-per-expert") == 0 && i + 1 < argc) {
            n_slot = std::atoi(argv[++i]);
        }
    }
    const uint32_t types[] = {q4::T_IQ1_S, q4::T_IQ2_XXS, q4::T_Q4_K, q4::T_Q5_K, q4::T_Q6_K, q4::T_Q8_0};
    int            fails   = 0, n = 0;
    std::printf("q4_real_pfil_amd: MAYA_Q4_GPU_PF=%s\n", std::getenv("MAYA_Q4_GPU_PF") != nullptr
                                                            ? std::getenv("MAYA_Q4_GPU_PF")
                                                            : "(default: the matrix-unit body where the device runs one)");
    for (uint32_t t : types) {
        ++n;
        if (!one("gate/up", t, 2048, 512, n_exp, n_slot)) {
            ++fails;
        }
        ++n;
        if (!one("down", t, 512, 2048, n_exp, n_slot)) {
            ++fails;
        }
    }
    std::printf("q4_real_pfil_amd: %d checks, %d failed (bar F(2e-3), bit identity run to run)\n", n, fails);
    return fails == 0 ? 0 : 1;
}
